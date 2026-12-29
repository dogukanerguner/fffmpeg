//! H.264 software decoder: Cisco OpenH264 behind the FFFmpeg [`Decoder`] trait.
//!
//! OpenH264 decodes Constrained Baseline, Main and High profile streams (8-bit 4:2:0,
//! progressive). Anything else is rejected with a precise `Error::Unsupported` as soon
//! as its SPS is seen (see [`Sps::openh264_unsupported_reason`]).
//!
//! ## Timestamps and B-frames
//!
//! OpenH264 reorders pictures into presentation order itself, but its safe API gives
//! no way to attach a timestamp to an access unit. Because the pictures come out in
//! presentation order, timestamps are recovered with the classic technique: every
//! packet that carries a picture contributes its pts to a sorted set, and every
//! decoded picture takes the smallest pts still pending.
use crate::h264_sps::{parse_sps, Sps};
use fffmpeg_core::h26x::{annexb_nals, is_mp4_extradata, length_prefixed_to_annexb, AvcConfig};
use fffmpeg_core::{
    CodecParameters, ColorInfo, Decoder, Error, Frame, Options, Packet, PictureType, PixelFormat, Plane, Rational,
    Result, VideoFrame,
};
use openh264::decoder::{DecodeOptions, DecodedYUV, Decoder as OhDecoder, DecoderConfig, Flush};
use openh264::formats::YUVSource;
use std::collections::{BTreeMap, VecDeque};

/// The largest number of timestamps that may wait for a picture. H.264 allows at most
/// 16 frames of reordering; anything beyond that is a picture the decoder swallowed.
const MAX_PENDING: usize = 64;

#[derive(Clone, Copy)]
struct Pending {
    /// `false` when the packet had neither pts nor dts and the key is a guess.
    has_pts: bool,
    duration: i64,
    key: bool,
    time_base: Rational,
}

pub struct H264Decoder {
    dec: OhDecoder,
    /// `Some(n)`: packets are length-prefixed with `n` byte lengths (MP4 form).
    nal_length_size: Option<usize>,
    /// Annex B parameter sets from the extradata, fed before the first packet.
    header: Vec<u8>,
    need_header: bool,
    /// Sorted by (pts, arrival order).
    pending: BTreeMap<(i64, u64), Pending>,
    seq: u64,
    /// Where the next packet without any timestamp is assumed to be.
    next_guess: i64,
    out: VecDeque<VideoFrame>,
    time_base: Rational,
    sar: Rational,
    color: ColorInfo,
    /// At least one picture has been produced since the last (re)start.
    synced: bool,
    eof: bool,
    scratch: Vec<u8>,
}

fn oh_err(e: openh264::Error) -> Error {
    Error::invalid(format!("libopenh264: {e}"))
}

fn new_native() -> Result<OhDecoder> {
    // `NoFlush`: let OpenH264 hold pictures back until they are next in presentation
    // order (B-frames); the remaining ones are collected at end of stream.
    let config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
    OhDecoder::with_api_config(openh264::OpenH264API::from_source(), config)
        .map_err(|e| Error::unsupported(format!("libopenh264: cannot create decoder: {e}")))
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let mut d = H264Decoder {
        dec: new_native()?,
        nal_length_size: None,
        header: Vec::new(),
        need_header: false,
        pending: BTreeMap::new(),
        seq: 0,
        next_guess: 0,
        out: VecDeque::new(),
        time_base: Rational::MICROS,
        sar: params.sar,
        color: params.color,
        synced: false,
        eof: false,
        scratch: Vec::new(),
    };
    let extra = &params.extradata;
    if is_mp4_extradata(extra) {
        let cfg = AvcConfig::parse(extra)?;
        d.nal_length_size = Some(cfg.nal_length_size);
        d.header = cfg.to_annexb();
    } else if !extra.is_empty() {
        d.header = extra.clone();
    }
    d.need_header = !d.header.is_empty();
    // Reject undecodable streams up front when the container already told us.
    let header = std::mem::take(&mut d.header);
    let checked = d.inspect(&header);
    d.header = header;
    checked?;
    Ok(Box::new(d))
}

/// What an access unit contains.
struct AuInfo {
    has_picture: bool,
    idr: bool,
}

impl H264Decoder {
    /// Look at the NAL units of an Annex B buffer: note parameter sets, find slices.
    fn inspect(&mut self, annexb: &[u8]) -> Result<AuInfo> {
        let mut info = AuInfo { has_picture: false, idr: false };
        for nal in annexb_nals(annexb) {
            let Some(&h) = nal.first() else { continue };
            match h & 0x1f {
                1 => info.has_picture = true,
                5 => {
                    info.has_picture = true;
                    info.idr = true;
                }
                // Data partitioning (Extended profile) is not implemented by OpenH264.
                2..=4 => {
                    return Err(Error::unsupported(
                        "libopenh264: H.264 data partitioning (Extended profile) is not supported",
                    ))
                }
                7 => {
                    if let Ok(sps) = parse_sps(nal) {
                        self.note_sps(&sps)?;
                    }
                }
                _ => {}
            }
        }
        Ok(info)
    }

    fn note_sps(&mut self, sps: &Sps) -> Result<()> {
        if let Some(reason) = sps.openh264_unsupported_reason() {
            return Err(Error::unsupported(format!("libopenh264 cannot decode H.264 {reason}")));
        }
        if sps.sar.num > 0 && sps.sar.den > 0 && sps.sar != Rational::new(1, 1) {
            self.sar = sps.sar;
        }
        if sps.color != ColorInfo::UNSPECIFIED {
            // Keep container supplied values for whatever the bitstream leaves open.
            let mut c = sps.color;
            if c.matrix == fffmpeg_core::ColorMatrix::Unspecified {
                c.matrix = self.color.matrix;
            }
            if c.primaries == 2 {
                c.primaries = self.color.primaries;
            }
            if c.transfer == 2 {
                c.transfer = self.color.transfer;
            }
            self.color = c;
        }
        Ok(())
    }

    fn take_pending(&mut self) -> Option<((i64, u64), Pending)> {
        self.pending.pop_first()
    }

    fn emit(&mut self, mut frame: VideoFrame) {
        match self.take_pending() {
            Some(((pts, _), p)) => {
                frame.pts = p.has_pts.then_some(pts);
                frame.duration = p.duration;
                frame.time_base = p.time_base;
                frame.key = p.key;
                frame.pict_type = if p.key { PictureType::I } else { PictureType::Unknown };
            }
            None => {
                frame.pts = None;
                frame.time_base = self.time_base;
                frame.key = false;
            }
        }
        frame.sar = self.sar;
        frame.color = self.color;
        self.synced = true;
        self.out.push_back(frame);
    }
}

/// Copy a decoded picture out of OpenH264's buffers (tight strides, cropped size).
fn copy_picture(yuv: &DecodedYUV<'_>) -> Result<VideoFrame> {
    let (w, h) = yuv.dimensions();
    let (sy, su, sv) = yuv.strides();
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        return Err(Error::invalid("libopenh264: decoder returned a picture with an invalid size"));
    }
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let copy = |src: &[u8], stride: usize, pw: usize, ph: usize| -> Result<Plane> {
        if stride < pw || src.len() < stride * (ph - 1) + pw {
            return Err(Error::invalid("libopenh264: decoder returned a short picture buffer"));
        }
        let mut data = Vec::with_capacity(pw * ph);
        if stride == pw {
            data.extend_from_slice(&src[..pw * ph]);
        } else {
            for row in src.chunks(stride).take(ph) {
                data.extend_from_slice(&row[..pw]);
            }
        }
        Ok(Plane { data: data.into(), stride: pw })
    };
    let planes = vec![copy(yuv.y(), sy, w, h)?, copy(yuv.u(), su, cw, ch)?, copy(yuv.v(), sv, cw, ch)?];
    let mut f = VideoFrame::new(PixelFormat::Gray8, 0, 0);
    f.format = PixelFormat::Yuv420p;
    f.width = w;
    f.height = h;
    f.planes = planes;
    Ok(f)
}

impl Decoder for H264Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        self.eof = false;
        if packet.time_base.den != 0 && packet.time_base.num != 0 {
            self.time_base = packet.time_base;
        }
        let mut buf = std::mem::take(&mut self.scratch);
        buf.clear();
        if self.need_header {
            buf.extend_from_slice(&self.header);
        }
        let header_len = buf.len();
        match self.nal_length_size {
            Some(n) => buf.extend_from_slice(&length_prefixed_to_annexb(&packet.data, n)?),
            None => buf.extend_from_slice(&packet.data),
        }
        let info = match self.inspect(&buf[header_len..]) {
            Ok(i) => i,
            Err(e) => {
                self.scratch = buf;
                return Err(e);
            }
        };
        if buf.len() > i32::MAX as usize {
            self.scratch = buf;
            return Err(Error::invalid("H.264 packet too large"));
        }

        let key = if info.has_picture {
            let (ts, has_pts) = match packet.pts.or(packet.dts) {
                Some(t) => (t, true),
                None => (self.next_guess, false),
            };
            self.next_guess = ts.saturating_add(packet.duration.max(1));
            let key = (ts, self.seq);
            self.seq += 1;
            self.pending
                .insert(key, Pending { has_pts, duration: packet.duration, key: info.idr, time_base: self.time_base });
            Some(key)
        } else {
            None
        };

        let result = self.dec.decode_with_options(&buf, DecodeOptions::new().flush_after_decode(Flush::NoFlush));
        let outcome = match result {
            Ok(Some(yuv)) => copy_picture(&yuv).map(Some),
            Ok(None) => Ok(None),
            Err(e) => Err(oh_err(e)),
        };
        self.scratch = buf;
        match outcome {
            Ok(picture) => {
                self.need_header = false;
                if let Some(frame) = picture {
                    self.emit(frame);
                }
                // A picture the decoder silently dropped must not shift every later pts.
                while self.pending.len() > MAX_PENDING {
                    self.pending.pop_first();
                }
                Ok(())
            }
            Err(e) => {
                if let Some(k) = key {
                    self.pending.remove(&k);
                }
                if self.synced {
                    Err(e)
                } else {
                    // Before the first decodable picture (e.g. after a seek that did not
                    // land on an IDR) undecodable access units are simply skipped.
                    Ok(())
                }
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.out.pop_front() {
            Some(f) => Ok(Frame::Video(f)),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        self.eof = true;
        let mut frames = Vec::new();
        match self.dec.flush_remaining() {
            Ok(list) => {
                for yuv in &list {
                    frames.push(copy_picture(yuv)?);
                }
            }
            // Nothing was ever decoded: there is nothing to flush.
            Err(_) if !self.synced => {}
            Err(e) => return Err(oh_err(e)),
        }
        for f in frames {
            self.emit(f);
        }
        self.pending.clear();
        Ok(())
    }

    fn reset(&mut self) {
        // OpenH264 has no "discard everything" call; a fresh decoder is cheap.
        if let Ok(d) = new_native() {
            self.dec = d;
        }
        self.pending.clear();
        self.out.clear();
        self.need_header = !self.header.is_empty();
        self.synced = false;
        self.eof = false;
    }
}
