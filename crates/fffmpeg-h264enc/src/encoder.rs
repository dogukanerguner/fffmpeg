//! The encoder object: picture scheduling, reference management, packet output.
use crate::bits::write_nal;
use crate::cabac::CabacEncoder;
use crate::config::{Params, RateControl};
use crate::deblock::Deblock;
use crate::frame::{Picture, Recon};
use crate::headers::{self, SliceHeader};
use crate::mbenc::{FrameEnc, MbEnc, SLICE_B, SLICE_I, SLICE_P};
use crate::slice;
use crate::state::*;
use crate::transform::quant_tables;
use fffmpeg_core::h26x::AvcConfig;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat, Rational,
    Result, VideoFrame,
};
use fffmpeg_h264dsp::Dsp;
use std::collections::{BTreeMap, VecDeque};
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;

/// A picture waiting to be coded.
struct InFrame {
    pic: Picture,
    display: i64,
    pts: i64,
    duration: i64,
}

/// Compares the encoder's reconstruction with what the native decoder makes of the packets.
struct Verifier {
    dec: fffmpeg_h264::H264Decoder,
    recon: BTreeMap<i64, Vec<u8>>,
    next: i64,
}

pub struct H264Encoder {
    p: Params,
    params: CodecParameters,
    st: MbState,
    dsp: Dsp,
    cabac: CabacEncoder,
    qp_mb: Vec<u8>,
    queue: VecDeque<InFrame>,
    next_display: i64,
    /// Presentation timestamps of all pictures not yet used as a decode timestamp, display order.
    pts_fifo: VecDeque<i64>,
    packets_out: u64,
    first_pts: Option<i64>,
    frame_duration: i64,
    next_pts: i64,
    dpb: Vec<Arc<Recon>>,
    pool: Vec<Recon>,
    frame_num: u32,
    idr_pic_id: u32,
    last_idr_display: i64,
    headers: Vec<u8>,
    out: VecDeque<Packet>,
    eof: bool,
    dump: Option<std::fs::File>,
    verifier: Option<Verifier>,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(H264Encoder::new(cfg)?))
}

impl H264Encoder {
    pub fn new(cfg: &EncoderConfig) -> Result<H264Encoder> {
        let p = Params::from_config(cfg)?;
        let mut headers = Vec::new();
        write_nal(&mut headers, true, true, 3, 7, &headers::sps(&p));
        write_nal(&mut headers, true, true, 3, 8, &headers::pps(&p));
        let avc = AvcConfig::from_annexb(&headers).ok_or_else(|| Error::invalid("libfffh264: bad parameter sets"))?;
        let mut params = CodecParameters::video(CodecId::H264, p.width, p.height, PixelFormat::Yuv420p);
        params.frame_rate = p.fps;
        params.sar = cfg.params.sar;
        params.color = cfg.params.color;
        params.profile = Some(p.profile.idc() as i32);
        params.level = Some(p.level_idc as i32);
        params.bit_rate = match p.rc {
            RateControl::Abr(b) => b,
            _ => 0,
        };
        params.extradata = if p.annexb { avc.to_annexb() } else { avc.to_avcc_full() };
        let frame_duration = rescale(1, Rational::new(p.fps.den, p.fps.num), p.time_base).max(1);
        let dump = match &p.dump_recon {
            Some(path) => Some(std::fs::File::create(path)?),
            None => None,
        };
        let verifier = if p.verify {
            let mut dp = params.clone();
            dp.extradata = avc.to_annexb();
            Some(Verifier { dec: fffmpeg_h264::H264Decoder::with_threads(&dp, 1)?, recon: BTreeMap::new(), next: 0 })
        } else {
            None
        };
        Ok(H264Encoder {
            st: MbState::new(p.mb_w, p.mb_h),
            dsp: Dsp::best(),
            cabac: CabacEncoder::new(),
            qp_mb: vec![26; p.mb_w * p.mb_h],
            queue: VecDeque::new(),
            next_display: 0,
            pts_fifo: VecDeque::new(),
            packets_out: 0,
            first_pts: None,
            frame_duration,
            next_pts: 0,
            dpb: Vec::new(),
            pool: Vec::new(),
            frame_num: 0,
            idr_pic_id: 0,
            last_idr_display: 0,
            headers,
            out: VecDeque::new(),
            eof: false,
            dump,
            verifier,
            params,
            p,
        })
    }

    fn load(&self, v: &VideoFrame) -> Result<Picture> {
        let p = &self.p;
        if v.format != PixelFormat::Yuv420p {
            return Err(Error::unsupported(format!("libfffh264: frame is {}, expected yuv420p", v.format)));
        }
        if v.width != p.width || v.height != p.height {
            return Err(Error::arg(format!(
                "libfffh264: encoder was opened for {}x{} but received a {}x{} frame",
                p.width, p.height, v.width, v.height
            )));
        }
        if v.planes.len() < 3 {
            return Err(Error::invalid("libfffh264: video frame has too few planes"));
        }
        for (i, pl) in v.planes.iter().take(3).enumerate() {
            let (w, h) = if i == 0 { (p.width, p.height) } else { (p.width / 2, p.height / 2) };
            if pl.stride < w || pl.data.len() < pl.stride * (h - 1) + w {
                return Err(Error::invalid(format!("libfffh264: video frame plane {i} is smaller than the picture")));
            }
        }
        let mut pic = Picture::new(p.mb_w, p.mb_h, 0);
        pic.y.load(&v.planes[0].data, v.planes[0].stride, p.width, p.height);
        pic.u.load(&v.planes[1].data, v.planes[1].stride, p.width / 2, p.height / 2);
        pic.v.load(&v.planes[2].data, v.planes[2].stride, p.width / 2, p.height / 2);
        Ok(pic)
    }

    fn take_recon(&mut self) -> Recon {
        self.pool.pop().unwrap_or_else(|| Recon::new(self.p.mb_w, self.p.mb_h))
    }

    /// Code the pictures that are ready. With `flush`, everything that is queued.
    fn process(&mut self, flush: bool) -> Result<()> {
        loop {
            let Some(first) = self.queue.front() else { return Ok(()) };
            let key_due = |display: i64, last_idr: i64| display == 0 || display - last_idr >= self.p.keyint as i64;
            if key_due(first.display, self.last_idr_display) {
                let f = self.queue.pop_front().unwrap();
                self.encode(f, SLICE_I, true)?;
                continue;
            }
            // A run of B pictures followed by a P picture; the run may not cross a key picture.
            let mut nb = self.p.bframes;
            if self.queue.len() < nb + 1 {
                if !flush {
                    return Ok(());
                }
                nb = self.queue.len() - 1;
            }
            for k in 1..=nb {
                if key_due(self.queue[k].display, self.last_idr_display) {
                    nb = k - 1;
                    break;
                }
            }
            let anchor = self.queue.remove(nb).unwrap();
            self.encode(anchor, SLICE_P, false)?;
            for _ in 0..nb {
                let b = self.queue.pop_front().unwrap();
                self.encode(b, SLICE_B, false)?;
            }
        }
    }

    fn frame_qp(&self, slice_type: u8) -> i32 {
        let base = match self.p.rc {
            RateControl::Cqp(q) => q as f32,
            RateControl::Crf(c) => c,
            RateControl::Abr(_) => 26.0,
        };
        let q = match slice_type {
            SLICE_I => base - 6.0 * self.p.ip_factor.log2(),
            SLICE_B => base + 6.0 * self.p.pb_factor.log2(),
            _ => base,
        };
        (q.round() as i32).clamp(self.p.qmin, self.p.qmax)
    }

    fn encode(&mut self, inp: InFrame, slice_type: u8, idr: bool) -> Result<()> {
        let is_ref = slice_type != SLICE_B;
        if idr {
            for r in self.dpb.drain(..) {
                if let Ok(r) = Arc::try_unwrap(r) {
                    self.pool.push(r);
                }
            }
            self.frame_num = 0;
            self.last_idr_display = inp.display;
        }
        let mut rec = self.take_recon();
        let poc = 2 * (inp.display - self.last_idr_display) as i32;
        rec.poc = poc;
        rec.frame_num = self.frame_num;
        rec.display = inp.display;
        rec.is_idr = idr;

        // ---- reference lists
        let mut l0: Vec<Arc<Recon>> = Vec::new();
        let mut l1: Vec<Arc<Recon>> = Vec::new();
        match slice_type {
            SLICE_P => {
                l0 = self.dpb.iter().rev().cloned().collect();
                l0.truncate(self.p.refs);
            }
            SLICE_B => {
                l0 = self.dpb.iter().filter(|r| r.poc < poc).cloned().collect();
                l0.sort_by_key(|r| std::cmp::Reverse(r.poc));
                l1 = self.dpb.iter().filter(|r| r.poc > poc).cloned().collect();
                l1.sort_by_key(|r| r.poc);
                l0.truncate(self.p.refs);
                l1.truncate(1);
                if l0.is_empty() || l1.is_empty() {
                    return Err(Error::invalid("libfffh264: internal error: B picture without references"));
                }
            }
            _ => {}
        }
        let qp = self.frame_qp(slice_type);
        self.qp_mb.fill(qp as u8);
        let hdr = SliceHeader {
            slice_type,
            idr,
            is_ref,
            frame_num: self.frame_num,
            idr_pic_id: self.idr_pic_id,
            poc_lsb: poc as u32,
            num_ref: [l0.len().max(1) as u32, l1.len().max(1) as u32],
            qp,
            cabac_init_idc: 0,
        };
        {
            let fe = FrameEnc {
                p: &self.p,
                st: &self.st,
                slice_type,
                src: &inp.pic,
                rec: &rec,
                refs: [l0.iter().map(|r| &**r).collect(), l1.iter().map(|r| &**r).collect()],
                qp_mb: &self.qp_mb,
                dsp: self.dsp,
                qt: quant_tables(),
            };
            let mut mb = MbEnc::new(&fe);
            for mby in 0..self.p.mb_h {
                for mbx in 0..self.p.mb_w {
                    mb.encode_mb(mbx, mby);
                }
            }
        }
        let qp_sum = slice::resolve_qp(&self.st, qp);
        rec.avg_qp = qp_sum as f32 / (self.p.mb_w * self.p.mb_h) as f32;
        let rbsp = slice::write_slice(&self.p, &self.st, &hdr, &mut self.cabac);

        // ---- packet
        let annexb = self.p.annexb;
        let mut data = Vec::with_capacity(rbsp.len() + rbsp.len() / 100 + 64);
        if self.p.aud {
            let pic_type = match slice_type {
                SLICE_I => 0u8,
                SLICE_P => 1,
                _ => 2,
            };
            write_nal(&mut data, annexb, true, 0, 9, &[(pic_type << 5) | 0x10]);
        }
        if idr && annexb {
            data.extend_from_slice(&self.headers);
        }
        let ref_idc = match slice_type {
            SLICE_I => 3,
            SLICE_P => 2,
            _ => 0,
        };
        let first_nal = data.is_empty();
        write_nal(&mut data, annexb, first_nal, ref_idc, if idr { 5 } else { 1 }, &rbsp);

        // ---- in-loop filter and reference storage
        let ref_ids: [Vec<i32>; 2] =
            [l0.iter().map(|r| r.display as i32).collect(), l1.iter().map(|r| r.display as i32).collect()];
        drop((l0, l1));
        if self.p.deblock {
            let db = Deblock {
                st: &self.st,
                rec: &rec,
                dsp: self.dsp,
                alpha_off: self.p.deblock_alpha * 2,
                beta_off: self.p.deblock_beta * 2,
                chroma_qp_offset: self.p.chroma_qp_offset,
                ref_ids,
            };
            for mby in 0..self.p.mb_h {
                for mbx in 0..self.p.mb_w {
                    db.filter_mb(mbx, mby);
                }
            }
        }
        if self.dump.is_some() || self.verifier.is_some() {
            let (w, h) = (self.p.width, self.p.height);
            let mut yuv = Vec::with_capacity(w * h * 3 / 2);
            rec.luma[0].store(&mut yuv, w, h);
            rec.u.store(&mut yuv, w / 2, h / 2);
            rec.v.store(&mut yuv, w / 2, h / 2);
            if let Some(f) = &mut self.dump {
                f.seek(SeekFrom::Start(inp.display as u64 * yuv.len() as u64))?;
                f.write_all(&yuv)?;
            }
            if let Some(v) = &mut self.verifier {
                v.recon.insert(inp.display, yuv);
            }
        }
        if is_ref {
            rec.extend_borders();
            let (a, b) = rec.hpel_range();
            rec.hpel_rows(a, b);
            if self.p.bframes > 0 {
                let g = self.st.g;
                for y in 0..g.mb_h * 4 {
                    for x in 0..g.mb_w * 4 {
                        rec.col.mv[y * g.mb_w * 4 + x] = self.st.mv[0].get(g.b4(x, y));
                    }
                }
                for y in 0..g.mb_h * 2 {
                    for x in 0..g.mb_w * 2 {
                        rec.col.ref_idx[y * g.mb_w * 2 + x] = self.st.refi[0].get(g.b8(x, y));
                    }
                }
            }
            self.dpb.push(Arc::new(rec));
            while self.dpb.len() > headers::dpb_frames(&self.p) as usize {
                let old = self.dpb.remove(0);
                if let Ok(r) = Arc::try_unwrap(old) {
                    self.pool.push(r);
                }
            }
            self.frame_num = (self.frame_num + 1) & ((1 << self.p.log2_max_frame_num()) - 1);
        } else {
            self.pool.push(rec);
        }
        if idr {
            self.idr_pic_id = (self.idr_pic_id + 1) & 0xffff;
        }

        // ---- timestamps
        let delay = headers::reorder_frames(&self.p) as u64;
        let first = *self.first_pts.get_or_insert(inp.pts);
        let dts = if self.packets_out < delay {
            first - (delay - self.packets_out) as i64 * self.frame_duration
        } else {
            self.pts_fifo.pop_front().unwrap_or(inp.pts)
        };
        self.packets_out += 1;
        let mut pkt = Packet::new(0, data);
        pkt.pts = Some(inp.pts);
        pkt.dts = Some(dts.min(inp.pts));
        pkt.duration = inp.duration;
        pkt.time_base = self.p.time_base;
        pkt.key = idr;
        if self.verifier.is_some() {
            self.verify(&pkt, false)?;
        }
        self.out.push_back(pkt);
        Ok(())
    }

    fn verify(&mut self, pkt: &Packet, flush: bool) -> Result<()> {
        let Some(v) = &mut self.verifier else { return Ok(()) };
        if flush {
            v.dec.flush()?;
        } else {
            let mut p = pkt.clone();
            if !self.p.annexb {
                // The decoder was opened with Annex B parameter sets.
                p.data = fffmpeg_core::h26x::length_prefixed_to_annexb(&p.data, 4)?;
                if p.key {
                    let mut d = self.headers.clone();
                    d.extend_from_slice(&p.data);
                    p.data = d;
                }
            }
            v.dec.send_packet(&p)?;
        }
        loop {
            match v.dec.receive_frame() {
                Ok(Frame::Video(f)) => {
                    let n = v.next;
                    v.next += 1;
                    let Some(want) = v.recon.remove(&n) else {
                        return Err(Error::invalid(format!("libfffh264 verify: decoder produced unexpected frame {n}")));
                    };
                    let got = f.to_packed_bytes();
                    if got != want {
                        let (w, h) = (self.p.width, self.p.height);
                        let pos = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                        let (plane, x, y) = if pos < w * h {
                            (0, pos % w, pos / w)
                        } else {
                            let q = (pos - w * h) % (w * h / 4);
                            (1 + (pos - w * h) / (w * h / 4), q % (w / 2), q / (w / 2))
                        };
                        return Err(Error::invalid(format!(
                            "libfffh264 verify: frame {n} differs from the encoder's reconstruction: plane {plane} at ({x}, {y}), macroblock ({}, {}): decoded {} vs encoder {}",
                            if plane == 0 { x / 16 } else { x / 8 },
                            if plane == 0 { y / 16 } else { y / 8 },
                            got[pos],
                            want[pos]
                        )));
                    }
                }
                Ok(_) => {}
                Err(Error::Again) | Err(Error::Eof) => break,
                Err(e) => return Err(Error::invalid(format!("libfffh264 verify: the decoder rejected the stream: {e}"))),
            }
        }
        if flush && !v.recon.is_empty() {
            return Err(Error::invalid(format!("libfffh264 verify: {} frames were never decoded", v.recon.len())));
        }
        Ok(())
    }
}

impl Encoder for H264Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("libfffh264: expected a video frame"));
        };
        let pic = self.load(v)?;
        let valid_tb = v.time_base.num > 0 && v.time_base.den > 0;
        let pts = match v.pts {
            Some(p) if valid_tb => rescale(p, v.time_base, self.p.time_base),
            Some(p) => p,
            None => self.next_pts,
        };
        let duration = if v.duration > 0 && valid_tb {
            rescale(v.duration, v.time_base, self.p.time_base).max(1)
        } else {
            self.frame_duration
        };
        self.next_pts = pts.saturating_add(duration);
        self.pts_fifo.push_back(pts);
        self.queue.push_back(InFrame { pic, display: self.next_display, pts, duration });
        self.next_display += 1;
        self.process(false)
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.eof {
            self.process(true)?;
            self.eof = true;
            if self.verifier.is_some() {
                let dummy = Packet::new(0, Vec::new());
                self.verify(&dummy, true)?;
            }
        }
        Ok(())
    }
}
