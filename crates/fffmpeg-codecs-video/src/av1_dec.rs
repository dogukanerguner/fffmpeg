//! AV1 decoder: rav1d (the Rust port of dav1d) behind the FFFmpeg [`Decoder`] trait.
//!
//! rav1d's public interface *is* the dav1d C ABI (`dav1d_open`, `dav1d_send_data`,
//! `dav1d_get_picture`, …, exported as `pub unsafe extern "C"` Rust functions), so
//! this module is one of the few places in FFFmpeg that needs `unsafe`. No C code is
//! involved: the calls go straight into Rust (plus hand-written assembly kernels).
//!
//! * Output: `yuv420p` / `yuv422p` / `yuv444p` at 8 bits, the `…10le` / `…12le`
//!   variants for high bit depth, `gray8` for 8-bit monochrome (high bit depth
//!   monochrome is delivered as 4:2:0 with neutral chroma).
//! * Timestamps travel through the decoder with each temporal unit
//!   (`Dav1dDataProps::timestamp`), so frame threading and hidden frames cannot
//!   disturb them.
//! * `av1C` extradata: its `configOBUs` are fed before the first packet when that
//!   packet does not carry a sequence header itself.
//! * Packets may or may not contain temporal delimiters.
//!
//! Options: `threads` (0 = auto), `frame_delay` (frame threading depth, 0 = auto,
//! 1 = lowest latency), `low_delay` (same as `frame_delay=1`), `film_grain`
//! (apply film grain synthesis, default on), `max_pixels` (frame size limit),
//! `operating_point`, `all_layers`.
#![allow(unsafe_code)]
use crate::h264_sps::matrix_from_code;
use crate::obu;
use crate::util::opt_num;
use fffmpeg_core::{
    CodecParameters, ColorInfo, ColorRange, Decoder, Error, Frame, Hdr, Mastering, Options, Packet, PictureType,
    PixelFormat, Plane, Rational, Result, Samples, VideoFrame,
};
use rav1d::include::dav1d::data::Dav1dData;
use rav1d::include::dav1d::dav1d::{Dav1dContext, Dav1dSettings};
use rav1d::include::dav1d::headers::{
    DAV1D_FRAME_TYPE_INTRA, DAV1D_FRAME_TYPE_KEY, DAV1D_PIXEL_LAYOUT_I400, DAV1D_PIXEL_LAYOUT_I420,
    DAV1D_PIXEL_LAYOUT_I422, DAV1D_PIXEL_LAYOUT_I444,
};
use rav1d::include::dav1d::picture::Dav1dPicture;
use rav1d::src::lib::{
    dav1d_close, dav1d_data_create, dav1d_data_unref, dav1d_default_settings, dav1d_flush, dav1d_get_picture,
    dav1d_open, dav1d_picture_unref, dav1d_send_data,
};
use std::collections::VecDeque;
use std::mem::MaybeUninit;
use std::os::raw::c_int;
use std::ptr::NonNull;
use std::sync::Arc;

/// `DAV1D_ERR(EAGAIN)`.
const AGAIN: c_int = -libc::EAGAIN;
/// Marks "no timestamp" inside the decoder.
const NO_PTS: i64 = i64::MIN;
/// Largest picture accepted by default (pixels): 16384 x 16384.
const DEFAULT_MAX_PIXELS: u32 = 1 << 28;

/// Pictures decoded at the same time, if there are as many threads. Left to itself the library
/// takes the square root of the number of threads: two pictures for four threads. Up to full
/// HD those do not keep the threads busy; larger ones have enough rows for all, and each
/// takes a lot of memory. (Camera video in 1080p with ten threads on an Apple M chip: 1.6 s and 150
/// MB with six, 1.9 s and 134 MB with five, 2.2 s and 117 MB with four; eight are no faster.)
const IN_FLIGHT: c_int = 6;
const IN_FLIGHT_PIXELS: usize = 1920 * 1088;
/// The same when an encoder follows that takes longer (option `encoder_follows`). The command is
/// as fast with these as with six then, and takes 45 to 50 MB less in 1080p. With so much to
/// decode that the encoder waits it would take a quarter longer: `HEAVY`.
const IN_FLIGHT_ENCODER: c_int = 3;
/// How much that is, in bits per pixel.
const HEAVY: f64 = 0.1;

/// Owner of a rav1d decoder context.
struct Context(Option<Dav1dContext>);

// SAFETY: the handle is an `Arc` of rav1d's context, which is built for concurrent
// use by its own worker threads; the API contract only forbids concurrent calls on
// the same context, which `&mut self` rules out.
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: `self.0` is either `None` or a context from `dav1d_open` that has
        // not been closed; `dav1d_close` takes it and leaves `None`.
        unsafe { dav1d_close(Some(NonNull::from(&mut self.0))) };
    }
}

/// A `Dav1dPicture` that is unreferenced on drop.
struct Picture(Dav1dPicture);

// SAFETY: the picture consists of counted references to buffers and headers that rav1d
// itself shares between its threads; here it is only read, and let go of by its last owner.
unsafe impl Send for Picture {}
// SAFETY: as above.
unsafe impl Sync for Picture {}

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid picture structure (possibly empty).
        unsafe { dav1d_picture_unref(Some(NonNull::from(&mut self.0))) };
    }
}

pub struct Av1Decoder {
    ctx: Context,
    /// `configOBUs` from the extradata.
    config: Vec<u8>,
    need_config: bool,
    time_base: Rational,
    /// Stream level values used when the bitstream leaves them unspecified.
    stream_color: ColorInfo,
    sar: Rational,
    out: VecDeque<VideoFrame>,
    eof: bool,
}

/// What the container says of the bit rate, if it does.
fn bits_per_pixel(p: &CodecParameters) -> Option<f64> {
    let samples = (p.width * p.height) as f64 * p.frame_rate.as_f64();
    (p.bit_rate > 0 && samples > 0.0).then(|| p.bit_rate as f64 / samples)
}

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let threads = opt_num::<c_int>(opts, &["threads"])?.unwrap_or(0).clamp(0, 256);
    let mut frame_delay =
        opt_num::<c_int>(opts, &["frame_delay", "max_frame_delay", "framedelay"])?.unwrap_or(0).clamp(0, 256);
    if opts.get_bool("low_delay", false) {
        frame_delay = 1;
    }
    if frame_delay == 0 && params.width * params.height <= IN_FLIGHT_PIXELS {
        let threads = match threads {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()) as c_int,
            n => n,
        };
        // (0, the choice of the library, where it is as good)
        if threads <= IN_FLIGHT * IN_FLIGHT {
            let light = opts.get_bool("encoder_follows", false) && bits_per_pixel(params).is_some_and(|b| b < HEAVY);
            frame_delay = threads.min(if light { IN_FLIGHT_ENCODER } else { IN_FLIGHT });
        }
    }
    let max_pixels = opt_num::<u64>(opts, &["max_pixels"])?.unwrap_or(DEFAULT_MAX_PIXELS as u64);

    let mut settings = MaybeUninit::<Dav1dSettings>::uninit();
    // SAFETY: `dav1d_default_settings` fully initialises the structure it is given.
    let mut settings = unsafe {
        dav1d_default_settings(NonNull::new_unchecked(settings.as_mut_ptr()));
        settings.assume_init()
    };
    settings.n_threads = threads;
    settings.max_frame_delay = frame_delay;
    settings.apply_grain = opts.get_bool("film_grain", opts.get_bool("filmgrain", true)) as c_int;
    settings.operating_point = opt_num::<c_int>(opts, &["operating_point", "oppoint"])?.unwrap_or(0).clamp(0, 31);
    // Like ffmpeg: only the highest spatial layer of the operating point.
    settings.all_layers = opts.get_bool("all_layers", false) as c_int;
    settings.frame_size_limit = max_pixels.min(u32::MAX as u64) as u32;
    // Silence the default logger (it prints to stderr); errors are reported through
    // `Result`s instead.
    // SAFETY: `Dav1dLogger` is two nullable pointers (`cookie`, `callback`); all-zero
    // is its documented "no logging" value. The old value owns nothing.
    unsafe { std::ptr::write_bytes(&mut settings.logger, 0, 1) };

    let mut ctx = Context(None);
    // SAFETY: both pointers reference live, properly initialised values.
    let rc = unsafe { dav1d_open(Some(NonNull::from(&mut ctx.0)), Some(NonNull::from(&mut settings))) };
    if rc.0 != 0 || ctx.0.is_none() {
        return Err(Error::unsupported(format!("rav1d: cannot open decoder (error {})", rc.0)));
    }
    let config = obu::config_obus(&params.extradata).to_vec();
    Ok(Box::new(Av1Decoder {
        ctx,
        need_config: !config.is_empty(),
        config,
        time_base: Rational::MICROS,
        stream_color: params.color,
        sar: params.sar,
        out: VecDeque::new(),
        eof: false,
    }))
}

impl Av1Decoder {
    fn handle(&self) -> Result<Dav1dContext> {
        self.ctx.0.ok_or_else(|| Error::invalid("rav1d: decoder is closed"))
    }

    /// Ask the decoder for one picture. `Ok(false)` = nothing available right now.
    fn pull(&mut self) -> Result<bool> {
        let ctx = self.handle()?;
        let mut pic = Picture(Dav1dPicture::default());
        // SAFETY: `ctx` is open; `pic.0` is a valid structure to write the result to.
        let rc = unsafe { dav1d_get_picture(Some(ctx), Some(NonNull::from(&mut pic.0))) };
        if rc.0 == AGAIN {
            return Ok(false);
        }
        if rc.0 != 0 {
            return Err(Error::invalid(format!("rav1d: decoding failed (error {})", rc.0)));
        }
        let frame = self.convert(&Arc::new(pic))?;
        self.out.push_back(frame);
        Ok(true)
    }

    /// The picture as a frame. Its planes are lent where the rows follow each other without
    /// gaps, otherwise copied.
    fn convert(&self, picture: &Arc<Picture>) -> Result<VideoFrame> {
        let pic = &picture.0;
        let (w, h) = (pic.p.w, pic.p.h);
        if w <= 0 || h <= 0 || w > 65536 || h > 65536 {
            return Err(Error::invalid("rav1d: picture with an invalid size"));
        }
        let (w, h) = (w as usize, h as usize);
        let bpc = pic.p.bpc;
        let layout = pic.p.layout;
        let wide = bpc > 8;
        let format = match (layout, bpc) {
            (DAV1D_PIXEL_LAYOUT_I400, 8) => PixelFormat::Gray8,
            (DAV1D_PIXEL_LAYOUT_I400, 10) | (DAV1D_PIXEL_LAYOUT_I420, 10) => PixelFormat::Yuv420p10le,
            (DAV1D_PIXEL_LAYOUT_I400, 12) | (DAV1D_PIXEL_LAYOUT_I420, 12) => PixelFormat::Yuv420p12le,
            (DAV1D_PIXEL_LAYOUT_I420, 8) => PixelFormat::Yuv420p,
            (DAV1D_PIXEL_LAYOUT_I422, 8) => PixelFormat::Yuv422p,
            (DAV1D_PIXEL_LAYOUT_I422, 10) => PixelFormat::Yuv422p10le,
            (DAV1D_PIXEL_LAYOUT_I422, 12) => PixelFormat::Yuv422p12le,
            (DAV1D_PIXEL_LAYOUT_I444, 8) => PixelFormat::Yuv444p,
            (DAV1D_PIXEL_LAYOUT_I444, 10) => PixelFormat::Yuv444p10le,
            (DAV1D_PIXEL_LAYOUT_I444, 12) => PixelFormat::Yuv444p12le,
            _ => return Err(Error::unsupported(format!("rav1d: unsupported picture layout {layout} at {bpc} bits"))),
        };
        let mut frame = VideoFrame::new(format, 0, 0);
        (frame.width, frame.height) = (w, h);
        let coded_planes = if layout == DAV1D_PIXEL_LAYOUT_I400 { 1 } else { 3 };
        for (i, plane) in frame.planes.iter_mut().enumerate() {
            if i >= coded_planes {
                // Monochrome delivered as 4:2:0: neutral chroma.
                let mid = (1u16 << (bpc - 1)).to_le_bytes();
                plane.stride = format.plane_row_bytes(i, w);
                plane.data = mid.repeat(plane.stride * format.plane_height(i, h) / 2).into();
                continue;
            }
            let rows = format.plane_height(i, h);
            let row_bytes = format.plane_row_bytes(i, w);
            let stride = pic.stride[usize::from(i > 0)];
            let Some(base) = pic.data[i] else {
                return Err(Error::invalid("rav1d: picture without pixel data"));
            };
            if stride < row_bytes as isize {
                return Err(Error::invalid("rav1d: picture stride is smaller than a row"));
            }
            plane.stride = row_bytes;
            if stride == row_bytes as isize && !(wide && cfg!(target_endian = "big")) {
                // SAFETY: a dav1d picture plane has `rows` rows, `stride` bytes apart; they are
                // finished, and stay as they are while the picture is referenced.
                plane.data = unsafe { Samples::lent(base.as_ptr().cast::<u8>(), rows * row_bytes, picture.clone()) };
                continue;
            }
            plane.data = vec![0; rows * row_bytes].into();
            copy_plane(plane, base.as_ptr().cast::<u8>(), stride, rows, row_bytes);
            if wide && cfg!(target_endian = "big") {
                // rav1d stores native-endian 16 bit samples; the pixel formats are LE.
                for px in plane.data.chunks_exact_mut(2) {
                    px.swap(0, 1);
                }
            }
        }

        frame.pts = (pic.m.timestamp != NO_PTS).then_some(pic.m.timestamp);
        frame.duration = pic.m.duration.max(0);
        frame.time_base = self.time_base;
        frame.sar = self.sar;
        frame.key = false;
        frame.pict_type = PictureType::Unknown;
        // SAFETY: `frame_hdr` / `seq_hdr` point into reference counted headers that
        // the picture keeps alive for as long as it is referenced.
        if let Some(fh) = pic.frame_hdr.map(|p| unsafe { p.as_ref() }) {
            frame.key = fh.frame_type == DAV1D_FRAME_TYPE_KEY;
            frame.pict_type = match fh.frame_type {
                DAV1D_FRAME_TYPE_KEY | DAV1D_FRAME_TYPE_INTRA => PictureType::I,
                _ => PictureType::P,
            };
        }
        let mut color = self.stream_color;
        // SAFETY: see above.
        if let Some(sh) = pic.seq_hdr.map(|p| unsafe { p.as_ref() }) {
            color.range = if sh.color_range != 0 { ColorRange::Full } else { ColorRange::Limited };
            let m = matrix_from_code(sh.mtrx);
            if sh.mtrx != 2 {
                color.matrix = m;
            }
            if sh.pri != 2 && sh.pri <= 255 {
                color.primaries = sh.pri as u8;
            }
            if sh.trc != 2 && sh.trc <= 255 {
                color.transfer = sh.trc as u8;
            }
        }
        frame.color = color;
        // SAFETY: as above, for the metadata of the picture.
        let (light, screen) =
            unsafe { (pic.content_light.map(|p| p.as_ref()), pic.mastering_display.map(|p| p.as_ref())) };
        if light.is_some() || screen.is_some() {
            // (16 bits behind the point for colours; 8 and 14 for light)
            let xy = |p: [u16; 2]| {
                let part = |v: u16| ((v as u64 * 50000 + (1 << 15)) >> 16) as u16;
                (part(p[0]), part(p[1]))
            };
            let lum = |v: u32, bits: u32| ((v as u64 * 10000 + (1 << (bits - 1))) >> bits).min(u32::MAX as u64) as u32;
            frame.hdr = Some(Arc::new(Hdr {
                mastering: screen.map(|s| Mastering {
                    primaries: [xy(s.primaries[1]), xy(s.primaries[2]), xy(s.primaries[0])],
                    white: xy(s.white_point),
                    max: lum(s.max_luminance, 8),
                    min: lum(s.min_luminance, 14),
                }),
                light: light.map(|l| (l.max_content_light_level, l.max_frame_average_light_level)),
                dovi: None,
            }));
        }
        Ok(frame)
    }
}

/// Copy `rows` rows of `row_bytes` bytes out of a decoder owned plane.
fn copy_plane(dst: &mut Plane, base: *const u8, stride: isize, rows: usize, row_bytes: usize) {
    for (y, out) in dst.data.chunks_exact_mut(dst.stride).take(rows).enumerate() {
        // SAFETY: a dav1d picture plane has `rows` rows, `stride` bytes apart, each
        // holding at least `row_bytes` readable bytes (`stride >= row_bytes` was
        // checked by the caller), and it stays alive while the picture is referenced.
        let src = unsafe { std::slice::from_raw_parts(base.offset(y as isize * stride), row_bytes) };
        out[..row_bytes].copy_from_slice(src);
    }
}

impl Decoder for Av1Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        let ctx = self.handle()?;
        self.eof = false;
        if packet.time_base.num != 0 && packet.time_base.den != 0 {
            self.time_base = packet.time_base;
        }
        // Feed the sequence header from the container when the stream starts without one.
        let prefix: &[u8] = if self.need_config {
            self.need_config = false;
            let has_seq = obu::split_obus(&packet.data)
                .map(|l| l.iter().any(|o| o.obu_type == obu::OBU_SEQUENCE_HEADER))
                .unwrap_or(true);
            if has_seq {
                &[]
            } else {
                &self.config
            }
        } else {
            &[]
        };
        let size = prefix.len() + packet.data.len();

        let mut data = Dav1dData::default();
        // SAFETY: `data` is a valid structure for `dav1d_data_create` to fill in.
        let buf = unsafe { dav1d_data_create(Some(NonNull::from(&mut data)), size) };
        if buf.is_null() {
            return Err(Error::invalid("rav1d: cannot allocate the input buffer"));
        }
        // SAFETY: `dav1d_data_create` returned a writable buffer of `size` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(prefix.as_ptr(), buf, prefix.len());
            std::ptr::copy_nonoverlapping(packet.data.as_ptr(), buf.add(prefix.len()), packet.data.len());
        }
        data.m.timestamp = packet.pts.or(packet.dts).unwrap_or(NO_PTS);
        data.m.duration = packet.duration;

        let mut result = Ok(());
        // The canonical dav1d loop: offer the data, collect at most one picture, and
        // repeat until the decoder has taken everything. `EAGAIN` from `send_data`
        // means "collect pictures first"; the following `get_picture` call consumes
        // pending input even when it has no picture to hand out yet.
        let mut stalls = 0;
        loop {
            // SAFETY: `ctx` is open and `data` is a valid `Dav1dData`.
            let rc = unsafe { dav1d_send_data(Some(ctx), Some(NonNull::from(&mut data))) };
            if rc.0 != 0 && rc.0 != AGAIN {
                result = Err(Error::invalid(format!("rav1d: invalid AV1 data (error {})", rc.0)));
                break;
            }
            let accepted = rc.0 == 0;
            match self.pull() {
                Ok(got) => {
                    stalls = if accepted || got { 0 } else { stalls + 1 };
                    if stalls > 8 {
                        result = Err(Error::invalid("rav1d: decoder accepts no data and produces no picture"));
                        break;
                    }
                }
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
            if data.sz == 0 {
                break;
            }
        }
        if data.sz != 0 {
            // SAFETY: `data` still owns its buffer; release it.
            unsafe { dav1d_data_unref(Some(NonNull::from(&mut data))) };
        }
        result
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
        // Without new data `dav1d_get_picture` drains the frame threads.
        while self.pull()? {}
        Ok(())
    }

    fn reset(&mut self) {
        if let Some(ctx) = self.ctx.0 {
            // SAFETY: `ctx` is an open context.
            unsafe { dav1d_flush(ctx) };
        }
        self.out.clear();
        self.eof = false;
        self.need_config = !self.config.is_empty();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_of_a_pixel() {
        let mut p = CodecParameters::video(fffmpeg_core::CodecId::Av1, 1920, 1080, PixelFormat::Yuv420p);
        p.frame_rate = Rational::new(25, 1);
        assert_eq!(bits_per_pixel(&p), None);
        p.bit_rate = 5_184_000;
        assert!(bits_per_pixel(&p).is_some_and(|b| (b - 0.1).abs() < 1e-9));
        p.frame_rate = Rational::new(0, 1);
        assert_eq!(bits_per_pixel(&p), None);
    }
}
