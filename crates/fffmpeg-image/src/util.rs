//! Shared plumbing: generic one-image-per-packet decoder / encoder wrappers.
use fffmpeg_core::pixconv;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Packet, PictureType, PixelFormat,
    Rational, Result, VideoFrame,
};
use std::collections::VecDeque;

pub(crate) type DecodeFn = fn(&[u8]) -> Result<VideoFrame>;

/// Decoder for intra-only image codecs: one packet in, one frame out.
pub(crate) struct ImageDecoder {
    f: DecodeFn,
    out: VecDeque<Frame>,
    eof: bool,
}

impl ImageDecoder {
    pub(crate) fn boxed(f: DecodeFn) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(ImageDecoder { f, out: VecDeque::new(), eof: false }))
    }
}

/// Copy packet timing onto a decoded picture.
pub(crate) fn stamp(frame: &mut VideoFrame, p: &Packet) {
    frame.pts = p.pts.or(p.dts);
    frame.duration = p.duration;
    frame.time_base = p.time_base;
    frame.key = true;
    frame.pict_type = PictureType::I;
}

impl Decoder for ImageDecoder {
    fn send_packet(&mut self, p: &Packet) -> Result<()> {
        if p.data.is_empty() {
            return Ok(());
        }
        let mut f = (self.f)(&p.data)?;
        stamp(&mut f, p);
        self.out.push_back(Frame::Video(f));
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<Frame> {
        match self.out.pop_front() {
            Some(f) => Ok(f),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        self.eof = true;
        Ok(())
    }
    fn reset(&mut self) {
        self.out.clear();
        self.eof = false;
    }
}

/// Choose the accepted format closest to `src`.
pub(crate) fn pick_format(src: PixelFormat, accepted: &[PixelFormat]) -> PixelFormat {
    if accepted.contains(&src) || accepted.is_empty() {
        return src;
    }
    let sd = src.desc();
    let src_gray = src.is_gray();
    let score = |f: &PixelFormat| -> i32 {
        let d = f.desc();
        let mut s = 0;
        if matches!(f, PixelFormat::Pal8 | PixelFormat::MonoBlack | PixelFormat::MonoWhite) {
            s -= 100;
        }
        if d.alpha == sd.alpha {
            s += 8;
        } else if d.alpha {
            s += 4; // keeping alpha we do not need is better than dropping alpha we have
        }
        if f.is_gray() == src_gray {
            s += 6;
        } else if !f.is_gray() {
            s += 2;
        }
        if (d.depth > 8) == (sd.depth > 8) {
            s += 2;
        }
        s
    };
    let mut best = accepted[0];
    let mut best_s = i32::MIN;
    for f in accepted {
        let s = score(f);
        if s > best_s {
            best = *f;
            best_s = s;
        }
    }
    best
}

pub(crate) type EncodeFn = Box<dyn FnMut(&VideoFrame) -> Result<Vec<u8>> + Send>;

/// Encoder for intra-only image codecs: one frame in, one packet (a complete file) out.
pub(crate) struct ImageEncoder {
    params: CodecParameters,
    time_base: Rational,
    accepted: &'static [PixelFormat],
    f: EncodeFn,
    out: VecDeque<Packet>,
    eof: bool,
    count: i64,
}

impl ImageEncoder {
    pub(crate) fn boxed(
        id: CodecId,
        cfg: &EncoderConfig,
        accepted: &'static [PixelFormat],
        f: EncodeFn,
    ) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(ImageEncoder {
            params: encoder_params(id, cfg, accepted),
            time_base: cfg.time_base,
            accepted,
            f,
            out: VecDeque::new(),
            eof: false,
            count: 0,
        }))
    }
}

pub(crate) fn encoder_params(id: CodecId, cfg: &EncoderConfig, accepted: &[PixelFormat]) -> CodecParameters {
    let mut params = cfg.params.clone();
    params.codec_id = id;
    params.media_type = id.media_type();
    params.extradata.clear();
    params.codec_tag = 0;
    params.pix_fmt =
        Some(pick_format(params.pix_fmt.unwrap_or(accepted.first().copied().unwrap_or(PixelFormat::Rgb24)), accepted));
    params
}

/// Convert a frame to one of the accepted formats when needed.
pub(crate) fn conform<'a>(
    frame: &'a VideoFrame,
    accepted: &[PixelFormat],
    tmp: &'a mut Option<VideoFrame>,
) -> Result<&'a VideoFrame> {
    if frame.width == 0 || frame.height == 0 {
        return Err(Error::invalid("empty picture"));
    }
    if accepted.contains(&frame.format) {
        return Ok(frame);
    }
    *tmp = Some(pixconv::convert(frame, pick_format(frame.format, accepted))?);
    Ok(tmp.as_ref().unwrap())
}

/// Timestamps for the packet produced from `frame`.
pub(crate) fn packet_for(
    frame: &VideoFrame,
    data: Vec<u8>,
    tb: Rational,
    frame_rate: Rational,
    count: &mut i64,
) -> Packet {
    let pts = match frame.pts {
        Some(p) if frame.time_base.is_valid() && tb.is_valid() => rescale(p, frame.time_base, tb),
        Some(p) => p,
        None => *count,
    };
    let duration = if frame.duration > 0 && frame.time_base.is_valid() && tb.is_valid() {
        rescale(frame.duration, frame.time_base, tb).max(1)
    } else if frame_rate.is_valid() && frame_rate.num > 0 && tb.is_valid() {
        rescale(1, frame_rate.inv(), tb).max(1)
    } else {
        1
    };
    *count += 1;
    Packet {
        stream_index: 0,
        data,
        pts: Some(pts),
        dts: Some(pts),
        duration,
        time_base: tb,
        key: true,
        pos: None,
        ..Default::default()
    }
}

impl Encoder for ImageEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::invalid("image encoders need video frames"));
        };
        let mut tmp = None;
        let v = conform(v, self.accepted, &mut tmp)?;
        let data = (self.f)(v)?;
        let p = packet_for(v, data, self.time_base, self.params.frame_rate, &mut self.count);
        self.out.push_back(p);
        Ok(())
    }
    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        self.eof = true;
        Ok(())
    }
}

/// Bounds-checked little reader over a byte slice.
pub(crate) struct Rd<'a> {
    pub d: &'a [u8],
    pub p: usize,
}

impl<'a> Rd<'a> {
    pub(crate) fn new(d: &'a [u8]) -> Rd<'a> {
        Rd { d, p: 0 }
    }
    pub(crate) fn left(&self) -> usize {
        self.d.len().saturating_sub(self.p)
    }
    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.left() < n {
            return Err(Error::invalid("truncated image data"));
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    pub(crate) fn u16le(&mut self) -> Result<u16> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    pub(crate) fn u32le(&mut self) -> Result<u32> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub(crate) fn skip(&mut self, n: usize) -> Result<()> {
        self.bytes(n).map(|_| ())
    }
}

/// Largest picture we are willing to allocate (pixels).
pub(crate) const MAX_PIXELS: usize = 1 << 29;

pub(crate) fn check_dims(w: usize, h: usize) -> Result<()> {
    if w == 0 || h == 0 || w > 1 << 24 || h > 1 << 24 || w.checked_mul(h).map_or(true, |n| n > MAX_PIXELS) {
        return Err(Error::invalid(format!("invalid image size {w}x{h}")));
    }
    Ok(())
}

/// Set an opaque gray ramp palette on a Pal8 frame.
pub(crate) fn put_palette(frame: &mut VideoFrame, pal: &[[u8; 4]]) {
    let p = &mut frame.planes[1].data;
    for (i, e) in p.chunks_exact_mut(4).enumerate() {
        match pal.get(i) {
            Some(c) => e.copy_from_slice(c),
            None => e.copy_from_slice(&[0, 0, 0, 255]),
        }
    }
}
