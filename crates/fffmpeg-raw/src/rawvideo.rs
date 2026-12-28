//! The `rawvideo` codec and the headerless `rawvideo` container.
use fffmpeg_core::rational::rescale;
use fffmpeg_core::traits::{Decoder, Demuxer, Encoder, EncoderConfig, Muxer};
use fffmpeg_core::{
    CodecId, CodecParameters, ColorInfo, ColorMatrix, ColorRange, Error, Frame, Input, Metadata, Options, Output,
    Packet, PixelFormat, Rational, Result, Stream, VideoFrame,
};
use std::collections::VecDeque;

pub struct RawDecoder {
    params: CodecParameters,
    fmt: PixelFormat,
    queue: VecDeque<Frame>,
    eof: bool,
}

/// `-color_range` / `-colorspace` given for a headerless input describe its samples
/// (ffmpeg applies them as decoder options); values that are not understood change
/// nothing here.
fn apply_color_options(color: &mut ColorInfo, opts: &Options) {
    if let Some(r) = opts.get("color_range").and_then(ColorRange::parse) {
        if r != ColorRange::Unspecified {
            color.range = r;
        }
    }
    if let Some(m) = opts.get("colorspace").and_then(ColorMatrix::parse) {
        if m != ColorMatrix::Unspecified {
            color.matrix = m;
        }
    }
}

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let fmt = params.pix_fmt.ok_or_else(|| Error::invalid("rawvideo: pixel format unknown"))?;
    if params.width == 0 || params.height == 0 {
        return Err(Error::invalid("rawvideo: picture size unknown"));
    }
    let mut params = params.clone();
    apply_color_options(&mut params.color, opts);
    Ok(Box::new(RawDecoder { params, fmt, queue: VecDeque::new(), eof: false }))
}

impl Decoder for RawDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if !packet.rest.is_empty() {
            return self.send_packet_owned(packet.clone());
        }
        let mut f = VideoFrame::from_packed_bytes(self.fmt, self.params.width, self.params.height, &packet.data)?;
        f.pts = packet.pts.or(packet.dts);
        f.time_base = packet.time_base;
        f.duration = packet.duration;
        f.key = true;
        f.color = self.params.color;
        f.sar = self.params.sar;
        self.queue.push_back(Frame::Video(f));
        Ok(())
    }
    fn send_packet_owned(&mut self, mut packet: Packet) -> Result<()> {
        let (pts, time_base, duration) = (packet.pts.or(packet.dts), packet.time_base, packet.duration);
        let data = std::mem::take(&mut packet.data);
        let (w, h) = (self.params.width, self.params.height);
        let mut f = if packet.rest.is_empty() {
            VideoFrame::from_packed_vec(self.fmt, w, h, data)?
        } else {
            let mut planes = std::mem::take(&mut packet.rest);
            planes.insert(0, data);
            VideoFrame::from_plane_vecs(self.fmt, w, h, planes)?
        };
        f.pts = pts;
        f.time_base = time_base;
        f.duration = duration;
        f.key = true;
        f.color = self.params.color;
        f.sar = self.params.sar;
        self.queue.push_back(Frame::Video(f));
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<Frame> {
        match self.queue.pop_front() {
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
        self.queue.clear();
        self.eof = false;
    }
}

pub struct RawEncoder {
    params: CodecParameters,
    time_base: Rational,
    queue: VecDeque<Packet>,
    eof: bool,
    next_pts: i64,
    /// Emit packets without the picture bytes (set for the null muxer).
    discard: bool,
    /// Leave the planes in buffers of their own (`Packet::rest`).
    split: bool,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let mut params = cfg.params.clone();
    params.codec_id = CodecId::RawVideo;
    let fmt = params.pix_fmt.ok_or_else(|| Error::arg("rawvideo encoder: pixel format not set"))?;
    if params.frame_rate.is_valid() {
        params.bit_rate =
            (fmt.image_size(params.width, params.height) as f64 * 8.0 * params.frame_rate.as_f64()) as u64;
    }
    let discard = cfg.options.get("discard").is_some_and(|v| v != "0");
    let split = cfg.options.get("split").is_some_and(|v| v != "0");
    Ok(Box::new(RawEncoder {
        params,
        time_base: cfg.time_base,
        queue: VecDeque::new(),
        eof: false,
        next_pts: 0,
        discard,
        split,
    }))
}

impl Encoder for RawEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(f) = frame else {
            return Err(Error::invalid("rawvideo encoder: expected video"));
        };
        // (`-noautoscale`: pictures of another size make packets of another size)
        if Some(f.format) != self.params.pix_fmt {
            return Err(Error::invalid("rawvideo encoder: frame does not match the configured format"));
        }
        let pts = f.pts.map(|p| rescale(p, f.time_base, self.time_base)).unwrap_or(self.next_pts);
        let dur = if f.duration > 0 { rescale(f.duration, f.time_base, self.time_base).max(1) } else { 1 };
        self.next_pts = pts + dur;
        let mut p = Packet::new(0, if self.discard { Vec::new() } else { f.to_packed_bytes() });
        p.pts = Some(pts);
        p.dts = Some(pts);
        p.duration = dur;
        p.time_base = self.time_base;
        p.key = true;
        self.queue.push_back(p);
        Ok(())
    }
    fn send_frame_owned(&mut self, frame: Frame) -> Result<()> {
        let Frame::Video(f) = frame else {
            return Err(Error::invalid("rawvideo encoder: expected video"));
        };
        // (`-noautoscale`: pictures of another size make packets of another size)
        if Some(f.format) != self.params.pix_fmt {
            return Err(Error::invalid("rawvideo encoder: frame does not match the configured format"));
        }
        let pts = f.pts.map(|p| rescale(p, f.time_base, self.time_base)).unwrap_or(self.next_pts);
        let dur = if f.duration > 0 { rescale(f.duration, f.time_base, self.time_base).max(1) } else { 1 };
        self.next_pts = pts + dur;
        // `discard`: only timestamps are wanted (null output), the picture is dropped here.
        let mut p = Packet::new(0, Vec::new());
        if self.split && !self.discard {
            match f.into_plane_vecs() {
                Ok(mut planes) => {
                    p.data = planes.remove(0);
                    p.rest = planes;
                }
                Err(f) => p.data = f.into_packed_bytes(),
            }
        } else if !self.discard {
            p.data = f.into_packed_bytes();
        }
        p.pts = Some(pts);
        p.dts = Some(pts);
        p.duration = dur;
        p.time_base = self.time_base;
        p.key = true;
        self.queue.push_back(p);
        Ok(())
    }
    fn receive_packet(&mut self) -> Result<Packet> {
        match self.queue.pop_front() {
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

/// Parse `WxH` or a named size (`hd720`, `vga`, ...).
pub fn parse_size(s: &str) -> Option<(usize, usize)> {
    let named = match s {
        "sqcif" => (128, 96),
        "qcif" => (176, 144),
        "cif" => (352, 288),
        "4cif" => (704, 576),
        "qqvga" => (160, 120),
        "qvga" => (320, 240),
        "vga" => (640, 480),
        "svga" => (800, 600),
        "xga" => (1024, 768),
        "uxga" => (1600, 1200),
        "sxga" => (1280, 1024),
        "wvga" => (852, 480),
        "wxga" => (1366, 768),
        "ntsc" => (720, 480),
        "pal" => (720, 576),
        "hd480" => (852, 480),
        "nhd" => (640, 360),
        "qhd" => (960, 540),
        "hd720" => (1280, 720),
        "hd1080" => (1920, 1080),
        "2k" => (2048, 1080),
        "2kflat" => (1998, 1080),
        "2kscope" => (2048, 858),
        "4k" => (4096, 2160),
        "uhd2160" | "4kuhd" => (3840, 2160),
        "uhd4320" | "8k" => (7680, 4320),
        _ => (0, 0),
    };
    if named.0 > 0 {
        return Some(named);
    }
    let (w, h) = s.split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    if w == 0 || h == 0 {
        return None;
    }
    Some((w, h))
}

/// The next picture of `size` bytes as a packet: in one piece, or with a buffer for every
/// plane of the sizes `planes`.
pub(crate) fn read_picture(input: &mut Input, size: usize, planes: &[usize]) -> Result<Packet> {
    if planes.len() < 2 {
        return Ok(Packet::new(0, input.read_vec(size)?));
    }
    let mut rest = input.read_vecs(planes)?;
    let mut p = Packet::new(0, rest.remove(0));
    p.rest = rest;
    Ok(p)
}

/// The sizes of the planes of the pictures of a raw video stream; empty if they do not
/// make up the picture.
pub(crate) fn plane_sizes(p: &CodecParameters) -> Vec<usize> {
    let Some(f) = p.pix_fmt else { return Vec::new() };
    let size = |i| f.plane_row_bytes(i, p.width) * f.plane_height(i, p.height);
    let sizes: Vec<usize> = (0..f.desc().planes as usize).map(size).collect();
    if sizes.iter().sum::<usize>() == f.image_size(p.width, p.height) {
        sizes
    } else {
        Vec::new()
    }
}

pub struct RawDemuxer {
    input: Input,
    streams: Vec<Stream>,
    meta: Metadata,
    frame_size: usize,
    /// Not empty after `split_planes`.
    planes: Vec<usize>,
    n: i64,
}

pub fn open(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    let size = opts
        .get("video_size")
        .or(opts.get("s"))
        .ok_or_else(|| Error::arg("rawvideo input needs -video_size WxH (or -s)"))?;
    let (w, h) = parse_size(size).ok_or_else(|| Error::arg(format!("invalid video size '{size}'")))?;
    let fmt_name = opts.get("pixel_format").or(opts.get("pix_fmt")).unwrap_or("yuv420p");
    let (fmt, full) =
        PixelFormat::parse(fmt_name).ok_or_else(|| Error::arg(format!("unknown pixel format '{fmt_name}'")))?;
    let rate_s = opts.get("framerate").or(opts.get("r")).unwrap_or("25");
    let rate = Rational::parse(rate_s).filter(|r| r.is_valid()).ok_or_else(|| Error::arg("invalid frame rate"))?;
    let mut params = CodecParameters::video(CodecId::RawVideo, w, h, fmt);
    params.frame_rate = rate;
    // Headerless video says nothing about its pixel shape: unknown, as ffmpeg has it (an
    // encoder then writes no aspect ratio instead of an explicit 1:1).
    params.sar = Rational::new(0, 1);
    if full {
        params.color.range = ColorRange::Full;
    }
    apply_color_options(&mut params.color, opts);
    let frame_size = fmt.image_size(w, h);
    params.bit_rate = (frame_size as f64 * 8.0 * rate.as_f64()) as u64;
    let mut st = Stream::new(0, params, rate.inv());
    if let Some(total) = input.size() {
        let frames = total / frame_size.max(1) as u64;
        st.nb_frames = Some(frames);
        st.duration = Some(frames as i64);
    }
    st.start_time = Some(0);
    Ok(Box::new(RawDemuxer { input, streams: vec![st], meta: Metadata::new(), frame_size, planes: Vec::new(), n: 0 }))
}

impl Demuxer for RawDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.meta
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let pos = self.input.tell();
        let mut p = read_picture(&mut self.input, self.frame_size, &self.planes)?;
        p.pts = Some(self.n);
        p.dts = Some(self.n);
        p.duration = 1;
        p.time_base = self.streams[0].time_base;
        p.key = true;
        p.pos = Some(pos);
        self.n += 1;
        Ok(p)
    }
    fn split_planes(&mut self) {
        self.planes = plane_sizes(&self.streams[0].params);
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let tb = self.streams[0].time_base;
        let n = fffmpeg_core::rational::rescale_floor(ts_us, Rational::MICROS, tb).max(0);
        self.input.seek(n as u64 * self.frame_size as u64)?;
        self.n = n;
        Ok(())
    }
}

/// Write a raw picture with something in front of it.
pub(crate) fn write_picture(out: &mut Output, head: &[u8], packet: &Packet) -> Result<()> {
    let mut pieces = vec![head, &packet.data];
    pieces.extend(packet.rest.iter().map(|p| &p[..]));
    out.write_pieces(&pieces)
}

pub struct RawMuxer {
    out: Output,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(RawMuxer { out }))
}

impl Muxer for RawMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 {
            return Err(Error::arg("the rawvideo muxer takes exactly one stream"));
        }
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        write_picture(&mut self.out, b"", packet)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}
