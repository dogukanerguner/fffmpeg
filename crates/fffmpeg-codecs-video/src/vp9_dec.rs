//! VP9 decoder: the pure-Rust `filmcraft-vp9` crate behind the FFFmpeg [`Decoder`]
//! trait.
//!
//! One packet is one VP9 frame or superframe, as stored in WebM / MP4 / IVF. All
//! four profiles are handled: 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 bits (4:4:0 has
//! no FFFmpeg pixel format and is reported as unsupported). Hidden frames produce no
//! picture, `show_existing_frame` repeats one, and pictures come out at the frame
//! size with the pts of the packet that showed them.
//!
//! Options: `threads` (0 / absent = all cores, 1 = fully synchronous), `max_pixels`.
use crate::util::{copy_rows, opt_num};
use fffmpeg_core::{
    CodecParameters, ColorInfo, ColorMatrix, ColorRange, Decoder, Error, Frame, Options, Packet, PictureType,
    PixelFormat, Rational, Result, VideoFrame,
};
use filmcraft_vp9::{Decoder as Vp9, Error as Vp9Error, Picture, Plane as Vp9Plane};
use std::collections::{BTreeMap, VecDeque};

const DEFAULT_MAX_PIXELS: u64 = 1 << 28;
/// Frame threading keeps a few pictures in flight; anything older than this many
/// packets can no longer be waiting for its timing.
const MAX_PENDING: usize = 256;

#[derive(Clone, Copy)]
struct Timing {
    pts: Option<i64>,
    duration: i64,
    time_base: Rational,
}

pub struct Vp9Decoder {
    dec: Vp9,
    threads: usize,
    max_pixels: u64,
    color: ColorInfo,
    sar: Rational,
    time_base: Rational,
    /// Packet sequence number (handed to the decoder as its "pts") → real timing.
    timing: BTreeMap<i64, Timing>,
    seq: i64,
    synced: bool,
    out: VecDeque<VideoFrame>,
    eof: bool,
}

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let max_pixels = opt_num::<u64>(opts, &["max_pixels"])?.unwrap_or(DEFAULT_MAX_PIXELS).max(1);
    let threads = match opt_num::<usize>(opts, &["threads"])?.unwrap_or(0) {
        0 => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        n => n,
    }
    .min(64);
    Ok(Box::new(Vp9Decoder {
        dec: Vp9::with_threads(threads),
        threads,
        max_pixels,
        color: params.color,
        sar: params.sar,
        time_base: Rational::new(0, 1),
        timing: BTreeMap::new(),
        seq: 0,
        synced: false,
        out: VecDeque::new(),
        eof: false,
    }))
}

/// VP9 `color_space` (section 7.2.2 of the bitstream specification) as a matrix.
/// SMPTE 240 and sRGB have no FFFmpeg equivalent and stay unspecified.
fn matrix(color_space: u8) -> ColorMatrix {
    match color_space {
        1 => ColorMatrix::Bt601,
        3 => ColorMatrix::Smpte170m,
        2 => ColorMatrix::Bt709,
        5 => ColorMatrix::Bt2020,
        _ => ColorMatrix::Unspecified,
    }
}

impl Vp9Decoder {
    fn convert(&self, pic: &Picture) -> Result<VideoFrame> {
        let (w, h) = (pic.width as usize, pic.height as usize);
        if w == 0 || h == 0 {
            return Err(Error::invalid("vp9: empty picture"));
        }
        let format = match (pic.subsampling_x, pic.subsampling_y, pic.bit_depth) {
            (true, true, 8) => PixelFormat::Yuv420p,
            (true, true, 10) => PixelFormat::Yuv420p10le,
            (true, true, 12) => PixelFormat::Yuv420p12le,
            (true, false, 8) => PixelFormat::Yuv422p,
            (true, false, 10) => PixelFormat::Yuv422p10le,
            (true, false, 12) => PixelFormat::Yuv422p12le,
            (false, false, 8) => PixelFormat::Yuv444p,
            (false, false, 10) => PixelFormat::Yuv444p10le,
            (false, false, 12) => PixelFormat::Yuv444p12le,
            (false, true, _) => return Err(Error::unsupported("vp9: 4:4:0 chroma subsampling has no pixel format")),
            (_, _, d) => return Err(Error::unsupported(format!("vp9: unsupported bit depth {d}"))),
        };
        let mut f = VideoFrame::new(format, w, h);
        let mut scratch = Vec::new();
        for (i, (src, stride)) in
            [(&pic.y, pic.y_stride), (&pic.u, pic.uv_stride), (&pic.v, pic.uv_stride)].into_iter().enumerate()
        {
            let rows = format.plane_height(i, h);
            let row_bytes = format.plane_row_bytes(i, w);
            match src {
                Vp9Plane::U8(v) => copy_rows(&mut f.planes[i], v, stride, rows, row_bytes)?,
                Vp9Plane::U16(v) => {
                    let samples = row_bytes / 2;
                    let need = stride.checked_mul(rows.saturating_sub(1)).and_then(|n| n.checked_add(samples));
                    if stride < samples || need.map_or(true, |n| v.len() < n) {
                        return Err(Error::invalid("vp9: decoder returned a short plane"));
                    }
                    scratch.clear();
                    scratch.reserve(rows * row_bytes);
                    for r in 0..rows {
                        for s in &v[r * stride..r * stride + samples] {
                            scratch.extend_from_slice(&s.to_le_bytes());
                        }
                    }
                    copy_rows(&mut f.planes[i], &scratch, row_bytes, rows, row_bytes)?;
                }
            }
        }
        f.key = pic.key;
        f.pict_type = if pic.key || pic.intra_only { PictureType::I } else { PictureType::P };
        f.sar = self.sar;
        f.color = self.color;
        f.color.range = if pic.color.full_range { ColorRange::Full } else { ColorRange::Limited };
        if pic.color.color_space != 0 {
            f.color.matrix = matrix(pic.color.color_space);
        }
        Ok(f)
    }

    fn emit(&mut self, pics: Vec<Picture>) -> Result<()> {
        for pic in pics {
            let mut f = self.convert(&pic)?;
            // Pictures leave in decode order, so older entries are finished too.
            let t = self.timing.get(&pic.pts).copied();
            self.timing = self.timing.split_off(&pic.pts.saturating_add(1));
            if let Some(t) = t {
                f.pts = t.pts;
                f.duration = t.duration;
                f.time_base = t.time_base;
            } else {
                f.time_base = self.time_base;
            }
            self.out.push_back(f);
        }
        Ok(())
    }
}

impl Decoder for Vp9Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        self.eof = false;
        if let Some(info) = filmcraft_vp9::keyframe_info(&packet.data) {
            if u64::from(info.width) * u64::from(info.height) > self.max_pixels {
                return Err(Error::unsupported(format!("vp9: {}x{} exceeds max_pixels", info.width, info.height)));
            }
            self.synced = true;
        }
        if packet.time_base.num != 0 && packet.time_base.den != 0 {
            self.time_base = packet.time_base;
        }
        let seq = self.seq;
        self.seq += 1;
        while self.timing.len() >= MAX_PENDING {
            self.timing.pop_first();
        }
        self.timing.insert(
            seq,
            Timing { pts: packet.pts.or(packet.dts), duration: packet.duration, time_base: self.time_base },
        );
        match self.dec.decode(&packet.data, seq) {
            Ok(pics) => self.emit(pics),
            // Decoding started in the middle of a group of pictures (seek): wait for
            // the next key frame without complaining.
            Err(Vp9Error::MissingReference(_)) if !self.synced => {
                self.timing.remove(&seq);
                Ok(())
            }
            Err(Vp9Error::Unsupported(what)) => Err(Error::unsupported(format!("vp9: {what}"))),
            Err(e) => Err(Error::invalid(format!("vp9: {e}"))),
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
        let rest = self.dec.flush();
        self.eof = true;
        self.emit(rest)
    }

    fn reset(&mut self) {
        // A new decoder (not `reset()`): this also drops pictures still in flight.
        let _ = self.dec.flush();
        self.dec = Vp9::with_threads(self.threads);
        self.timing.clear();
        self.out.clear();
        self.synced = false;
        self.eof = false;
    }
}
