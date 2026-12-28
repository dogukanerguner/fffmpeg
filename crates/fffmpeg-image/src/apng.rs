//! Animated PNG container.
//!
//! Demuxer: every animation frame becomes one packet holding a complete PNG file
//! (signature, IHDR with the frame's size, the shared ancillary chunks, the frame's
//! `fcTL`, `IDAT` data, `IEND`); the `apng` decoder composes them onto the canvas.
//! Muxer: takes complete PNG files (from the `png` / `apng` encoders or from the
//! demuxer) and writes one animation.
use crate::png::{self, put_chunk, Fctl, Header, SIG};
use crate::util::check_dims;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData,
    Rational, Result, Stream,
};

struct Chunk<'a> {
    ty: [u8; 4],
    body: &'a [u8],
}

/// Iterate over well-formed chunks (stops at the first truncated one).
fn chunks(d: &[u8]) -> impl Iterator<Item = Chunk<'_>> {
    let mut pos = 8;
    std::iter::from_fn(move || {
        let head = d.get(pos..pos + 8)?;
        let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let body = d.get(pos + 8..pos.checked_add(8)?.checked_add(len)?)?;
        d.get(pos + 8 + len..pos + 12 + len)?;
        pos += 12 + len;
        Some(Chunk { ty: [head[4], head[5], head[6], head[7]], body })
    })
}

pub(crate) fn probe(p: &ProbeData) -> u32 {
    if p.buf.len() < 8 || p.buf[..8] != SIG {
        return 0;
    }
    for c in chunks(p.buf) {
        match &c.ty {
            b"acTL" => return 100,
            b"IDAT" | b"IEND" => return 0,
            _ => {}
        }
    }
    0
}

struct FrameDesc {
    data: Vec<u8>,
    pts: i64,
    duration: i64,
    key: bool,
}

struct ApngDemuxer {
    frames: Vec<FrameDesc>,
    next: usize,
    streams: Vec<Stream>,
    metadata: Metadata,
}

const TB: Rational = Rational { num: 1, den: 100_000 };

pub(crate) fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let d = input.read_to_end()?;
    if d.len() < 8 || d[..8] != SIG {
        return Err(Error::invalid("apng: bad PNG signature"));
    }
    let mut hdr: Option<(Header, [u8; 13])> = None;
    let mut shared: Vec<u8> = Vec::new();
    let mut plays = 0u32;
    // (fcTL body, data chunks)
    let mut cur: Option<(&[u8], Vec<u8>)> = None;
    let mut done: Vec<(&[u8], Vec<u8>)> = Vec::new();
    let mut default_image: Vec<u8> = Vec::new();
    let mut seen_idat = false;
    for c in chunks(&d) {
        match &c.ty {
            b"IHDR" => {
                let h = Header::parse(c.body)?;
                let mut raw = [0u8; 13];
                raw.copy_from_slice(&c.body[..13]);
                hdr = Some((h, raw));
            }
            b"acTL" => {
                if c.body.len() >= 8 {
                    plays = u32::from_be_bytes([c.body[4], c.body[5], c.body[6], c.body[7]]);
                }
            }
            b"fcTL" => {
                if let Some(f) = cur.take() {
                    if !f.1.is_empty() {
                        done.push(f);
                    }
                }
                cur = Some((c.body, Vec::new()));
            }
            b"IDAT" => {
                seen_idat = true;
                match &mut cur {
                    Some((_, data)) => put_chunk(data, b"IDAT", c.body),
                    None => put_chunk(&mut default_image, b"IDAT", c.body),
                }
            }
            b"fdAT" => {
                if let (Some((_, data)), true) = (&mut cur, c.body.len() >= 4) {
                    put_chunk(data, b"IDAT", &c.body[4..]);
                }
            }
            b"IEND" => break,
            _ => {
                if !seen_idat && hdr.is_some() {
                    put_chunk(&mut shared, &c.ty, c.body);
                }
            }
        }
    }
    if let Some(f) = cur.take() {
        if !f.1.is_empty() {
            done.push(f);
        }
    }
    let (h, raw_ihdr) = hdr.ok_or_else(|| Error::invalid("apng: missing IHDR"))?;
    let mut frames = Vec::with_capacity(done.len().max(1));
    let mut pts = 0i64;
    let build = |ihdr: &[u8; 13], fctl: Option<&[u8]>, data: &[u8]| {
        let mut out = Vec::with_capacity(data.len() + shared.len() + 128);
        out.extend_from_slice(&SIG);
        put_chunk(&mut out, b"IHDR", ihdr);
        out.extend_from_slice(&shared);
        if let Some(f) = fctl {
            put_chunk(&mut out, b"fcTL", f);
        }
        out.extend_from_slice(data);
        put_chunk(&mut out, b"IEND", &[]);
        out
    };
    for (i, (fb, data)) in done.iter().enumerate() {
        let Some(f) = Fctl::parse(fb) else { continue };
        if check_dims(f.width, f.height).is_err() || f.x + f.width > h.width || f.y + f.height > h.height {
            return Err(Error::invalid("apng: frame outside the canvas"));
        }
        let mut ihdr = raw_ihdr;
        ihdr[..4].copy_from_slice(&(f.width as u32).to_be_bytes());
        ihdr[4..8].copy_from_slice(&(f.height as u32).to_be_bytes());
        let den = if f.delay_den == 0 { 100 } else { f.delay_den as i64 };
        let mut duration = rescale(f.delay_num as i64, Rational::new(1, den), TB);
        if duration <= 0 {
            // "as fast as possible": browsers use 10 ms
            duration = 1000;
        }
        let full = f.x == 0 && f.y == 0 && f.width == h.width && f.height == h.height;
        frames.push(FrameDesc {
            data: build(&ihdr, Some(fb), data),
            pts,
            duration,
            key: i == 0 || (full && f.blend == 0),
        });
        pts += duration;
    }
    if frames.is_empty() {
        // Not animated after all: serve the plain image as a single frame.
        if default_image.is_empty() {
            return Err(Error::invalid("apng: no image data"));
        }
        frames.push(FrameDesc { data: build(&raw_ihdr, None, &default_image), pts: 0, duration: 10_000, key: true });
        pts = 10_000;
    }
    let mut params = CodecParameters::video(CodecId::Apng, h.width, h.height, fffmpeg_core::PixelFormat::Rgba);
    params.frame_rate = if frames.iter().all(|f| f.duration == frames[0].duration) {
        Rational::new(TB.den, frames[0].duration).reduced()
    } else {
        Rational::new(TB.den * frames.len() as i64, pts.max(1)).reduced()
    };
    let mut st = Stream::new(0, params, TB);
    st.start_time = Some(0);
    st.duration = Some(pts);
    st.nb_frames = Some(frames.len() as u64);
    let mut metadata = Metadata::new();
    metadata.set("plays", plays.to_string());
    Ok(Box::new(ApngDemuxer { frames, next: 0, streams: vec![st], metadata }))
}

impl Demuxer for ApngDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let Some(f) = self.frames.get(self.next) else { return Err(Error::Eof) };
        self.next += 1;
        Ok(Packet {
            stream_index: 0,
            data: f.data.clone(),
            pts: Some(f.pts),
            dts: Some(f.pts),
            duration: f.duration,
            time_base: TB,
            key: f.key,
            pos: None,
            ..Default::default()
        })
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let target = rescale(ts_us, Rational::MICROS, TB);
        let mut best = 0;
        for (i, f) in self.frames.iter().enumerate() {
            if f.pts > target {
                break;
            }
            if f.key {
                best = i;
            }
        }
        self.next = best;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------------

struct ApngMuxer {
    out: Output,
    plays: u32,
    final_delay: Option<i64>,
    /// The whole file is assembled in memory: `acTL` needs the frame count up front.
    buf: Vec<u8>,
    actl_pos: usize,
    ihdr: Option<[u8; 13]>,
    seq: u32,
    frames: u32,
    pending: Option<(Vec<u8>, Option<i64>, i64)>,
    last_delay: i64,
}

pub(crate) fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let plays = opts.get_parsed::<i64>("plays")?.unwrap_or(1).clamp(0, u32::MAX as i64) as u32;
    let final_delay = match opts.get("final_delay") {
        Some(s) => Some(
            Rational::parse(s.trim())
                .filter(|r| r.num >= 0 && r.den > 0)
                .map(|r| r.num * 1_000_000 / r.den)
                .ok_or_else(|| Error::arg("apng: invalid final_delay"))?,
        ),
        None => None,
    };
    Ok(Box::new(ApngMuxer {
        out,
        plays,
        final_delay,
        buf: Vec::new(),
        actl_pos: 0,
        ihdr: None,
        seq: 0,
        frames: 0,
        pending: None,
        last_delay: 0,
    }))
}

impl ApngMuxer {
    /// Append one frame; `delay_us` is its display time.
    fn add_frame(&mut self, data: &[u8], delay_us: i64) -> Result<()> {
        let parsed = png::parse(data, false)?;
        let mut raw_ihdr = [0u8; 13];
        let mut head_chunks = Vec::new();
        for c in chunks(data) {
            match &c.ty {
                b"IHDR" => raw_ihdr.copy_from_slice(&c.body[..13]),
                b"IDAT" | b"IEND" => break,
                b"acTL" | b"fcTL" => {}
                _ => put_chunk(&mut head_chunks, &c.ty, c.body),
            }
        }
        let fctl = parsed.fctl;
        let first = self.ihdr.is_none();
        if first {
            // Canvas size: the first frame's own size unless it is a sub-frame at an offset.
            let (cw, ch) = match fctl {
                Some(f) => (f.x + parsed.hdr.width, f.y + parsed.hdr.height),
                None => (parsed.hdr.width, parsed.hdr.height),
            };
            let mut canvas_ihdr = raw_ihdr;
            canvas_ihdr[..4].copy_from_slice(&(cw as u32).to_be_bytes());
            canvas_ihdr[4..8].copy_from_slice(&(ch as u32).to_be_bytes());
            self.buf.extend_from_slice(&SIG);
            put_chunk(&mut self.buf, b"IHDR", &canvas_ihdr);
            self.buf.extend_from_slice(&head_chunks);
            self.actl_pos = self.buf.len();
            let mut actl = [0u8; 8];
            actl[4..].copy_from_slice(&self.plays.to_be_bytes());
            put_chunk(&mut self.buf, b"acTL", &actl);
            self.ihdr = Some(canvas_ihdr);
        }
        let canvas = self.ihdr.unwrap();
        if raw_ihdr[8..] != canvas[8..] {
            return Err(Error::invalid("apng muxer: all frames must share bit depth and colour type"));
        }
        let cw = u32::from_be_bytes([canvas[0], canvas[1], canvas[2], canvas[3]]) as usize;
        let ch = u32::from_be_bytes([canvas[4], canvas[5], canvas[6], canvas[7]]) as usize;
        let (x, y, dispose, blend) = fctl.map_or((0, 0, 0, 0), |f| (f.x, f.y, f.dispose, f.blend));
        if x + parsed.hdr.width > cw || y + parsed.hdr.height > ch {
            return Err(Error::invalid("apng muxer: frame does not fit the canvas of the first frame"));
        }
        // Delay as a fraction of a second: milliseconds, or whole seconds for very long frames.
        let ms = (delay_us + 500) / 1000;
        let (num, den): (u16, u16) = if ms <= 65535 {
            (ms.max((delay_us > 0) as i64) as u16, 1000)
        } else {
            (((delay_us + 500_000) / 1_000_000).min(65535) as u16, 1)
        };
        // in lowest terms, as ffmpeg writes it (1/25, not 40/1000)
        let (num, den) = {
            let (mut a, mut b) = (num.max(1), den);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            (num / a, den / a)
        };
        let mut f = [0u8; 26];
        f[..4].copy_from_slice(&self.seq.to_be_bytes());
        self.seq += 1;
        f[4..8].copy_from_slice(&(parsed.hdr.width as u32).to_be_bytes());
        f[8..12].copy_from_slice(&(parsed.hdr.height as u32).to_be_bytes());
        f[12..16].copy_from_slice(&(x as u32).to_be_bytes());
        f[16..20].copy_from_slice(&(y as u32).to_be_bytes());
        f[20..22].copy_from_slice(&num.to_be_bytes());
        f[22..24].copy_from_slice(&den.to_be_bytes());
        f[24] = dispose;
        f[25] = blend;
        put_chunk(&mut self.buf, b"fcTL", &f);
        for idat in &parsed.idat {
            if first {
                put_chunk(&mut self.buf, b"IDAT", idat);
            } else {
                let mut body = Vec::with_capacity(idat.len() + 4);
                body.extend_from_slice(&self.seq.to_be_bytes());
                self.seq += 1;
                body.extend_from_slice(idat);
                put_chunk(&mut self.buf, b"fdAT", &body);
            }
        }
        self.frames += 1;
        Ok(())
    }
}

impl Muxer for ApngMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || !matches!(streams[0].params.codec_id, CodecId::Apng | CodecId::Png) {
            return Err(Error::arg("apng muxer: exactly one apng / png video stream is required"));
        }
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        let from = if packet.time_base.is_valid() { packet.time_base } else { Rational::MICROS };
        let pts = packet.pts_or_dts().map(|t| rescale(t, from, Rational::MICROS));
        let dur = rescale(packet.duration, from, Rational::MICROS);
        if let Some((data, ppts, pdur)) = self.pending.take() {
            let delay = match (ppts, pts) {
                (Some(a), Some(b)) if b > a => b - a,
                _ => pdur,
            };
            self.last_delay = delay;
            self.add_frame(&data, delay)?;
        }
        self.pending = Some((packet.data.clone(), pts, dur));
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        if let Some((data, _, pdur)) = self.pending.take() {
            let delay = self.final_delay.unwrap_or(if pdur > 0 { pdur } else { self.last_delay });
            self.add_frame(&data, delay)?;
        }
        if self.frames == 0 {
            return Err(Error::invalid("apng muxer: no frames written"));
        }
        // Patch the frame count (and its CRC) into acTL.
        let mut actl = [0u8; 8];
        actl[..4].copy_from_slice(&self.frames.to_be_bytes());
        actl[4..].copy_from_slice(&self.plays.to_be_bytes());
        let mut chunk = Vec::with_capacity(20);
        put_chunk(&mut chunk, b"acTL", &actl);
        self.buf[self.actl_pos..self.actl_pos + 20].copy_from_slice(&chunk);
        put_chunk(&mut self.buf, b"IEND", &[]);
        self.out.write(&self.buf)?;
        self.buf = Vec::new();
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use fffmpeg_core::{Decoder, PixelFormat, VideoFrame};

    fn frames(n: usize, fmt: PixelFormat) -> Vec<VideoFrame> {
        (0..n)
            .map(|i| {
                let mut f = test_frame(fmt, 48, 36);
                let stride = f.planes[0].stride;
                for y in 4..12 {
                    f.planes[0].data[y * stride + 8 + i * 4..y * stride + 40 + i * 4].fill(200 - i as u8 * 30);
                }
                f
            })
            .collect()
    }

    fn mux(fr: &[VideoFrame]) -> Vec<u8> {
        let mut m = ApngMuxer {
            out: Output::memory(),
            plays: 0,
            final_delay: None,
            buf: Vec::new(),
            actl_pos: 0,
            ihdr: None,
            seq: 0,
            frames: 0,
            pending: None,
            last_delay: 0,
        };
        let mut enc = png::ApngEncoder::new(Default::default());
        for (i, f) in fr.iter().enumerate() {
            let mut p = Packet::new(0, enc.encode(f).unwrap());
            p.time_base = Rational::new(1, 20);
            p.pts = Some(i as i64);
            p.duration = 1;
            m.write_packet(&p).unwrap();
        }
        m.write_trailer().unwrap();
        m.out.into_memory().unwrap()
    }

    fn demux_decode(file: &[u8]) -> (Vec<Packet>, Vec<VideoFrame>) {
        let mut d = open(Input::from_memory(file.to_vec(), "a.apng"), &Options::new()).unwrap();
        let mut dec: Box<dyn Decoder> = png::make_apng_decoder(&d.streams()[0].params, &Options::new()).unwrap();
        let (mut pk, mut fr) = (Vec::new(), Vec::new());
        while let Ok(p) = d.read_packet() {
            dec.send_packet(&p).unwrap();
            while let Ok(f) = dec.receive_frame() {
                fr.push(f.into_video().unwrap());
            }
            pk.push(p);
        }
        (pk, fr)
    }

    #[test]
    fn mux_demux_roundtrip() {
        for fmt in [PixelFormat::Rgba, PixelFormat::Rgb24, PixelFormat::Pal8] {
            let src = frames(4, fmt);
            let file = mux(&src);
            assert_eq!(probe(&ProbeData { buf: &file, filename: "x.png" }), 100);
            let (pk, fr) = demux_decode(&file);
            assert_eq!(fr.len(), 4);
            for (i, (f, s)) in fr.iter().zip(&src).enumerate() {
                let want = fffmpeg_core::pixconv::convert(s, PixelFormat::Rgba).unwrap().to_packed_bytes();
                assert_bytes!(f.to_packed_bytes(), want, "{fmt} frame {i}");
                assert_eq!(pk[i].pts, Some(i as i64 * 5000));
                assert_eq!(pk[i].duration, 5000);
            }
            // stream copy keeps working
            let mut m = ApngMuxer {
                out: Output::memory(),
                plays: 0,
                final_delay: None,
                buf: Vec::new(),
                actl_pos: 0,
                ihdr: None,
                seq: 0,
                frames: 0,
                pending: None,
                last_delay: 0,
            };
            for p in &pk {
                m.write_packet(p).unwrap();
            }
            m.write_trailer().unwrap();
            let (_, fr2) = demux_decode(&m.out.into_memory().unwrap());
            assert_eq!(fr2.len(), 4);
            for (a, b) in fr.iter().zip(&fr2) {
                assert_bytes!(a.to_packed_bytes(), b.to_packed_bytes());
            }
        }
        // a plain PNG is not an APNG
        let plain = png::encode(&test_frame(PixelFormat::Rgb24, 8, 8), &Default::default()).unwrap();
        assert_eq!(probe(&ProbeData { buf: &plain, filename: "x.png" }), 0);
    }

    #[test]
    fn only_the_changed_rectangle_is_written() {
        for (fmt, bpp) in [(PixelFormat::Rgb24, 3), (PixelFormat::Rgba64le, 8), (PixelFormat::Gray8, 1)] {
            let base = test_frame(fmt, 40, 30);
            let stride = base.planes[0].stride;
            let mut dot = base.clone();
            dot.planes[0].data[7 * stride + 5 * bpp] ^= 1;
            dot.planes[0].data[20 * stride + 11 * bpp + bpp - 1] ^= 1;
            let mut enc = png::ApngEncoder::new(Default::default());
            let mut area = |f: &VideoFrame| {
                let data = enc.encode(f).unwrap();
                let p = png::parse(&data, false).unwrap();
                p.fctl.map(|c| (c.x, c.y, p.hdr.width, p.hdr.height, c.dispose, c.blend))
            };
            assert_eq!(area(&base), None);
            assert_eq!(area(&dot), Some((5, 7, 7, 14, 0, 0)), "{fmt}");
            assert_eq!(area(&dot), Some((0, 0, 1, 1, 0, 0)));
            // another size starts anew
            assert_eq!(area(&test_frame(fmt, 41, 30)), None);
        }
    }

    #[test]
    fn garbage_is_safe() {
        let file = mux(&frames(3, PixelFormat::Rgba));
        for n in (0..file.len()).step_by(5) {
            if let Ok(mut d) = open(Input::from_memory(file[..n].to_vec(), "a"), &Options::new()) {
                let mut dec = png::make_apng_decoder(&d.streams()[0].params, &Options::new()).unwrap();
                while let Ok(p) = d.read_packet() {
                    let _ = dec.send_packet(&p);
                }
            }
        }
    }

    #[test]
    fn interop() {
        let Some(dir) = TempDir::new("apng") else { return };
        // ffmpeg -> ours (ffmpeg's encoder produces sub-frames, blend-over and dispose ops)
        for (name, fmt) in [("rgba", "rgba"), ("rgb24", "rgb24"), ("pal8", "pal8"), ("gray", "gray")] {
            let path = dir.file(&format!("ff_{name}.apng"));
            assert!(ffmpeg_run(&[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=96x64:r=10:alpha=180",
                "-frames:v",
                "6",
                "-pix_fmt",
                fmt,
                "-plays",
                "0",
                "-f",
                "apng",
                &path
            ]));
            let file = std::fs::read(&path).unwrap();
            let (_, ours) = demux_decode(&file);
            let raw = ffmpeg_decode_all(&path, "rgba").unwrap();
            let mut got = Vec::new();
            for f in &ours {
                got.extend_from_slice(&f.to_packed_bytes());
            }
            assert_eq!(got.len(), raw.len(), "{name}: frame count");
            assert_bytes!(got, raw, "{name}");
        }
        // ours -> ffmpeg
        let src = frames(5, PixelFormat::Rgba);
        let path = dir.file("ours.apng");
        std::fs::write(&path, mux(&src)).unwrap();
        let raw = ffmpeg_decode_all(&path, "rgba").expect("ffmpeg failed on our apng");
        let mut want = Vec::new();
        for f in &src {
            want.extend_from_slice(&f.to_packed_bytes());
        }
        assert_bytes!(raw, want, "ffmpeg decodes our apng differently");
        let fps = ffprobe_field(&path, "stream=avg_frame_rate");
        assert!(fps.contains("20/1"), "{fps}");
    }
}
