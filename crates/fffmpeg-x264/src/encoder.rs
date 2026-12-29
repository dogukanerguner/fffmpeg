//! The `libx264` encoder: pictures in, packets out. What the options mean for the library
//! is in [`crate::params`].
use crate::ffi;
use crate::params::{configure, csp_of, switched_on, top_field_first, Params};
use fffmpeg_core::force_key::ForcedKeys;
use fffmpeg_core::h26x::{parse_h264_sps, AvcConfig};
use fffmpeg_core::rate_wish::RateWish;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat, Rational, Result,
    VideoFrame,
};
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::Mutex;

pub const PIX_FMTS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
    PixelFormat::Nv12,
    PixelFormat::Yuv420p10le,
    PixelFormat::Yuv422p10le,
    PixelFormat::Yuv444p10le,
    PixelFormat::Gray8,
    PixelFormat::Gray10le,
];

// ---------------------------------------------------------------------------------
// Library log
// ---------------------------------------------------------------------------------

/// The most recent error line the library logged: x264 reports *why* it refused to
/// open only through its log.
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

/// Warnings already shown.
static WARNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub(crate) fn warn_once(line: String) {
    let fresh = WARNED.lock().map_or(true, |mut seen| {
        let fresh = seen.len() < 64 && !seen.contains(&line);
        if fresh {
            seen.push(line.clone());
        }
        fresh
    });
    if fresh {
        eprintln!("{line}");
    }
}

pub(crate) unsafe extern "C" fn log_callback(
    _private: *mut c_void,
    level: c_int,
    fmt: *const c_char,
    args: ffi::VaList,
) {
    if level > ffi::X264_LOG_WARNING || level < ffi::X264_LOG_ERROR || fmt.is_null() {
        return;
    }
    #[cfg(unix)]
    let text = {
        let mut buf = [0 as c_char; 1024];
        // SAFETY: `buf` is writable for `buf.len()` bytes; `fmt` / `args` come straight
        // from the library's own printf-style call. vsnprintf always NUL-terminates.
        unsafe { ffi::vsnprintf(buf.as_mut_ptr(), buf.len(), fmt, args) };
        // SAFETY: NUL-terminated by vsnprintf (the buffer started zeroed as well).
        unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
    };
    #[cfg(not(unix))]
    let text = {
        let _ = args;
        // SAFETY: `fmt` is a NUL-terminated string owned by the library.
        unsafe { CStr::from_ptr(fmt) }.to_string_lossy().into_owned()
    };
    let text = text.trim();
    if text.is_empty() {
        return;
    }
    if level == ffi::X264_LOG_ERROR {
        if let Ok(mut last) = LAST_ERROR.lock() {
            last.clear();
            last.push_str(text);
        }
    } else {
        // Each distinct warning once per process: with chunk-parallel encoding there
        // are many encoder instances saying the same thing.
        warn_once(format!("[libx264] {text}"));
    }
}

fn take_last_error() -> String {
    LAST_ERROR.lock().map(|mut s| std::mem::take(&mut *s)).unwrap_or_default()
}

/// The frame rate to assume: the declared one, else the inverse of the time base when
/// that is a plausible frame rate, else 25 fps.
fn frame_rate_of(cfg: &EncoderConfig) -> Rational {
    let fr = cfg.params.frame_rate;
    if fr.num > 0 && fr.den > 0 {
        return fr.reduced();
    }
    let tb = cfg.time_base;
    if tb.num > 0 && tb.den > 0 {
        let fps = tb.den as f64 / tb.num as f64;
        if (1.0..=240.0).contains(&fps) {
            return Rational::new(tb.den, tb.num).reduced();
        }
    }
    Rational::new(25, 1)
}

// ---------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------

/// Owns the library handle.
struct Handle(*mut ffi::x264_t);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle came from `x264_encoder_open` and is closed exactly once.
        unsafe { ffi::x264_encoder_close(self.0) };
    }
}

struct Stamp {
    /// Presentation time in the encoder time base (what the library sees).
    enc_pts: i64,
    /// Presentation time and duration in the packet time base.
    pts: i64,
    duration: i64,
}

pub struct X264Encoder {
    handle: Handle,
    /// What the library was told last.
    x264_params: Params,
    /// The order of the fields if the user set it.
    top_first: Option<bool>,
    params: CodecParameters,
    format: PixelFormat,
    csp: c_int,
    planes: usize,
    width: usize,
    height: usize,
    /// Time base of the packets (the caller's).
    time_base: Rational,
    /// Time base the library works in.
    enc_tb: Rational,
    frame_duration: i64,
    next_pts: i64,
    last_enc_pts: Option<i64>,
    last_dts: Option<i64>,
    /// Timestamps of the pictures still inside the library.
    stamps: VecDeque<Stamp>,
    /// The SEI with the encoder settings, which goes in front of the first packet when
    /// the parameter sets live in extradata (as ffmpeg does).
    pending_sei: Vec<u8>,
    /// The network may want fewer bits than `rates`: bitrate, maxrate and bufsize in kbit.
    wish: RateWish,
    rates: [c_int; 3],
    forced: ForcedKeys,
    /// Picture type of a forced keyframe (`forced-idr`).
    forced_type: c_int,
    out: VecDeque<Packet>,
    /// Scratch for planes that cannot be handed to the library in place.
    scratch: [Vec<u8>; 3],
    flushing: bool,
}

// SAFETY: the library handle is not tied to the creating thread; the encoder is only
// ever used through `&mut self`, so there is no concurrent access.
unsafe impl Send for X264Encoder {}

/// The NAL units of one library call.
///
/// # Safety
/// `nal` / `count` must come from a successful `x264_encoder_headers` /
/// `x264_encoder_encode`, and the slice must not be used after the next library call.
unsafe fn nal_units<'a>(nal: *const ffi::x264_nal_t, count: c_int) -> &'a [ffi::x264_nal_t] {
    if nal.is_null() || count <= 0 {
        &[]
    } else {
        // SAFETY: the library returned `count` units at `nal`.
        unsafe { std::slice::from_raw_parts(nal, count as usize) }
    }
}

/// The bytes of one unit, start code or length prefix included.
///
/// # Safety
/// As for [`nal_units`].
unsafe fn payload(nal: &ffi::x264_nal_t) -> &[u8] {
    if nal.p_payload.is_null() || nal.i_payload <= 0 {
        &[]
    } else {
        // SAFETY: the library guarantees `i_payload` readable bytes at `p_payload`.
        unsafe { std::slice::from_raw_parts(nal.p_payload, nal.i_payload as usize) }
    }
}

/// The unit without its start code / length prefix.
fn nal_body(bytes: &[u8], annexb: bool, long_startcode: bool) -> &[u8] {
    let skip = if annexb && !long_startcode { 3 } else { 4 };
    bytes.get(skip..).unwrap_or(&[])
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let fmt = cfg.params.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
    let (csp, depth, planes) = csp_of(fmt)?;
    let fps = frame_rate_of(cfg);
    let time_base =
        if cfg.time_base.num > 0 && cfg.time_base.den > 0 { cfg.time_base } else { Rational::new(fps.den, fps.num) };
    // The library works in the clock of the packets, as with ffmpeg: its decode times are
    // presentation times of earlier pictures, which another clock would only blur.
    let fits = |v: i64| u32::try_from(v).is_ok();
    let exact = time_base.reduced();
    let enc_tb = if fits(exact.num) && fits(exact.den) { exact } else { Rational::new(fps.den, fps.num) };

    let (mut x264_params, live) = configure(cfg, fmt, fps, enc_tb)?;
    let annexb = x264_params.0.b_annexb != 0;
    take_last_error();
    // SAFETY: a fully initialised parameter set; the library copies it.
    let ptr = unsafe { ffi::x264_encoder_open(&mut *x264_params.0) };
    if ptr.is_null() {
        let reason = take_last_error();
        return Err(Error::arg(format!(
            "libx264: cannot open the encoder for {}x{} {fmt}{}{reason}",
            cfg.params.width,
            cfg.params.height,
            if reason.is_empty() { "" } else { ": " }
        )));
    }
    let handle = Handle(ptr);
    let bit_rate = if x264_params.0.rc.i_rc_method == ffi::X264_RC_ABR {
        u64::try_from(x264_params.0.rc.i_bitrate).unwrap_or(0) * 1000
    } else {
        0
    };

    // ---- stream headers ----
    let mut nal: *mut ffi::x264_nal_t = std::ptr::null_mut();
    let mut count: c_int = 0;
    // SAFETY: a valid handle; the out-pointers receive library-owned memory that stays
    // valid until the next call on the handle.
    let size = unsafe { ffi::x264_encoder_headers(handle.0, &mut nal, &mut count) };
    if size < 0 {
        return Err(Error::invalid("libx264: cannot produce the stream headers"));
    }
    let mut avc = AvcConfig { nal_length_size: 4, ..Default::default() };
    let mut sei = Vec::new();
    // SAFETY: `nal` / `count` come from the successful call above and are only used here.
    for unit in unsafe { nal_units(nal, count) } {
        // SAFETY: as above.
        let bytes = unsafe { payload(unit) };
        let body = nal_body(bytes, annexb, unit.b_long_startcode != 0);
        match unit.i_type {
            ffi::NAL_SPS => avc.sps.push(body.to_vec()),
            ffi::NAL_PPS => avc.pps.push(body.to_vec()),
            ffi::NAL_SEI if cfg.global_header => sei.extend_from_slice(bytes),
            _ => {}
        }
    }
    let Some(sps) = avc.sps.first().filter(|s| s.len() >= 4) else {
        return Err(Error::invalid("libx264: the encoder produced no SPS"));
    };
    if avc.pps.is_empty() {
        return Err(Error::invalid("libx264: the encoder produced no PPS"));
    }
    (avc.profile, avc.compat, avc.level) = (sps[1], sps[2], sps[3]);

    let mut params = CodecParameters::video(CodecId::H264, cfg.params.width, cfg.params.height, fmt);
    params.frame_rate = fps;
    params.sar = cfg.params.sar;
    params.color = cfg.params.color;
    params.bit_rate = bit_rate;
    if let Ok(info) = parse_h264_sps(sps) {
        params.profile = Some(i32::from(info.profile));
        params.level = Some(i32::from(info.level));
    }
    // MP4 form (avcC + length prefixed NALs) for containers that want global headers,
    // otherwise Annex B with the parameter sets repeated in front of every keyframe.
    params.extradata = if cfg.global_header { avc.to_avcc_full() } else { avc.to_annexb() };

    let mut encoder = X264Encoder {
        handle,
        x264_params,
        top_first: top_field_first(&cfg.options)?,
        params,
        format: fmt,
        csp: if depth > 8 { csp | ffi::X264_CSP_HIGH_DEPTH } else { csp },
        planes,
        width: cfg.params.width,
        height: cfg.params.height,
        time_base,
        enc_tb,
        frame_duration: rescale(1, Rational::new(fps.den, fps.num), time_base).max(1),
        next_pts: 0,
        last_enc_pts: None,
        last_dts: None,
        stamps: VecDeque::new(),
        pending_sei: sei,
        wish: RateWish::new(&cfg.options, 0),
        rates: [0; 3],
        forced: ForcedKeys::parse(&cfg.options, "libx264")?,
        forced_type: if switched_on(&cfg.options, "forced-idr")? {
            ffi::X264_TYPE_IDR
        } else {
            ffi::X264_TYPE_KEYFRAME
        },
        out: VecDeque::new(),
        scratch: [Vec::new(), Vec::new(), Vec::new()],
        flushing: false,
    };
    if live.apply(&mut encoder.x264_params.0) {
        encoder.reconfigure()?;
    }
    // What can be changed later: only a rate that answers to a buffer.
    let p = &encoder.x264_params.0;
    let rates = [p.rc.i_bitrate, p.rc.i_vbv_max_bitrate, p.rc.i_vbv_buffer_size];
    let full = match p.rc.i_rc_method {
        _ if p.i_nal_hrd != 0 || rates[1] <= 0 || rates[2] <= 0 => 0,
        ffi::X264_RC_ABR => bit_rate,
        ffi::X264_RC_CRF => u64::try_from(rates[1]).unwrap_or(0) * 1000,
        _ => 0,
    };
    (encoder.rates, encoder.wish) = (rates, RateWish::new(&cfg.options, full));
    Ok(Box::new(encoder))
}

/// A plane as the library wants it: a pointer to rows `stride` bytes apart. Planes
/// whose stride does not fit, or whose 16-bit samples are misaligned, are repacked
/// into `scratch`.
fn plane_view(
    frame: &VideoFrame,
    index: usize,
    scratch: &mut Vec<u8>,
    width: usize,
    height: usize,
) -> Result<(*mut u8, c_int)> {
    let fmt = frame.format;
    let bytes = fmt.bytes_per_sample();
    let row_bytes = fmt.plane_row_bytes(index, width);
    let rows = fmt.plane_height(index, height);
    let plane = frame.planes.get(index).ok_or_else(|| Error::invalid("video frame has too few planes"))?;
    let stride = plane.stride;
    if rows == 0 || row_bytes == 0 || stride < row_bytes || plane.data.len() < stride * (rows - 1) + row_bytes {
        return Err(Error::invalid(format!("video frame plane {index} is smaller than the picture")));
    }
    if let Ok(s) = c_int::try_from(stride) {
        if stride % bytes == 0 && plane.data.as_ptr().align_offset(bytes) == 0 {
            // The library only reads through this pointer.
            return Ok((plane.data.as_ptr().cast_mut(), s));
        }
    }
    scratch.clear();
    scratch.reserve(row_bytes * rows);
    for y in 0..rows {
        scratch.extend_from_slice(&plane.data[y * stride..y * stride + row_bytes]);
    }
    Ok((scratch.as_mut_ptr(), row_bytes as c_int))
}

impl X264Encoder {
    /// `(pts, duration)` of `frame` in the packet time base.
    fn stamp(&mut self, frame: &VideoFrame) -> (i64, i64) {
        let valid_tb = frame.time_base.num > 0 && frame.time_base.den > 0;
        let pts = match frame.pts {
            Some(p) if valid_tb => rescale(p, frame.time_base, self.time_base),
            Some(p) => p,
            None => self.next_pts,
        };
        let duration = if frame.duration > 0 && valid_tb {
            rescale(frame.duration, frame.time_base, self.time_base).max(1)
        } else {
            self.frame_duration
        };
        self.next_pts = pts.saturating_add(duration);
        (pts, duration)
    }

    /// Go on with this part of the bitrate.
    fn set_rate(&mut self, part: f64) {
        let [rate, most, buffer] = self.rates.map(|r| ((r as f64 * part) as c_int).max(1));
        let rc = &mut self.x264_params.0.rc;
        if rc.i_rc_method == ffi::X264_RC_ABR {
            rc.i_bitrate = rate;
        }
        (rc.i_vbv_max_bitrate, rc.i_vbv_buffer_size) = (most, buffer);
        if let Err(e) = self.reconfigure() {
            warn_once(format!("[libx264] the bitrate cannot be changed: {e}"));
        }
    }

    /// Tell the library about changed parameters; they apply from the next picture on.
    fn reconfigure(&mut self) -> Result<()> {
        // SAFETY: a valid handle and an initialised parameter set, which the library copies.
        if unsafe { ffi::x264_encoder_reconfig(self.handle.0, &mut *self.x264_params.0) } < 0 {
            let reason = take_last_error();
            return Err(Error::arg(format!("libx264: the library refuses the changed parameters: {reason}")));
        }
        Ok(())
    }

    /// One `x264_encoder_encode` call: with a picture, or without one to drain.
    fn encode(&mut self, pic: Option<&mut ffi::x264_picture_t>) -> Result<()> {
        let mut nal: *mut ffi::x264_nal_t = std::ptr::null_mut();
        let mut count: c_int = 0;
        // SAFETY: all-zero is a valid `x264_picture_t`; the library fills it in.
        let mut pic_out = unsafe { std::mem::zeroed::<ffi::x264_picture_t>() };
        let pic_in = pic.map_or(std::ptr::null_mut(), |p| p as *mut ffi::x264_picture_t);
        // SAFETY: a valid handle; `pic_in` is null or a fully initialised picture whose
        // plane pointers are readable for the whole picture until the call returns (the
        // library copies the picture); the out-pointers receive library-owned memory
        // that stays valid until the next call on the handle.
        let size = unsafe { ffi::x264_encoder_encode(self.handle.0, &mut nal, &mut count, pic_in, &mut pic_out) };
        if size < 0 {
            let reason = take_last_error();
            return Err(Error::invalid(format!(
                "libx264: encoding failed{}{reason}",
                if reason.is_empty() { "" } else { ": " }
            )));
        }
        if size == 0 || count <= 0 {
            return Ok(());
        }
        let mut data = Vec::with_capacity(self.pending_sei.len() + size as usize);
        data.append(&mut self.pending_sei);
        // SAFETY: `nal` / `count` come from the successful call above; the units are
        // copied out before the handle is used again.
        for unit in unsafe { nal_units(nal, count) } {
            // SAFETY: as above.
            data.extend_from_slice(unsafe { payload(unit) });
        }

        let at = self.stamps.iter().position(|s| s.enc_pts == pic_out.i_pts).ok_or_else(|| {
            Error::invalid(format!("libx264: packet refers to a picture that was never sent (pts {})", pic_out.i_pts))
        })?;
        let stamp = self.stamps.remove(at).expect("position is in range");
        // The library's decode times are in the encoder time base; they start below zero
        // by the reordering delay, exactly like ffmpeg's.
        let mut dts = rescale(pic_out.i_dts, self.enc_tb, self.time_base).min(stamp.pts);
        if let Some(last) = self.last_dts {
            dts = dts.max(last + 1).min(stamp.pts.max(last + 1));
        }
        self.last_dts = Some(dts);
        let mut p = Packet::new(0, data);
        p.pts = Some(stamp.pts);
        p.dts = Some(dts);
        p.duration = stamp.duration;
        p.time_base = self.time_base;
        p.key = pic_out.b_keyframe != 0;
        self.out.push_back(p);
        Ok(())
    }
}

impl Encoder for X264Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("libx264: expected a video frame"));
        };
        if self.flushing {
            return Err(Error::arg("libx264: frame sent after flush"));
        }
        if v.format != self.format {
            return Err(Error::unsupported(format!(
                "libx264: frame is {}, encoder was opened for {}",
                v.format, self.format
            )));
        }
        if v.width != self.width || v.height != self.height {
            return Err(Error::arg(format!(
                "libx264: encoder was opened for {}x{} but received a {}x{} frame",
                self.width, self.height, v.width, v.height
            )));
        }
        // Which field comes first is a property of the pictures; unmarked ones count as
        // bottom field first, as in ffmpeg's streams.
        let top_first = c_int::from(self.top_first.unwrap_or(v.field == 1));
        if self.x264_params.0.b_interlaced != 0 && self.x264_params.0.b_tff != top_first {
            self.x264_params.0.b_tff = top_first;
            self.reconfigure()?;
        }
        let (pts, duration) = self.stamp(v);
        // (the library needs the times strictly increasing)
        let mut enc_pts = rescale(pts, self.time_base, self.enc_tb);
        if let Some(last) = self.last_enc_pts {
            enc_pts = enc_pts.max(last + 1);
        }
        self.last_enc_pts = Some(enc_pts);

        // SAFETY: all-zero is a valid `x264_picture_t`; `x264_picture_init` then sets
        // the library's defaults.
        let mut pic = unsafe { std::mem::zeroed::<ffi::x264_picture_t>() };
        // SAFETY: a writable picture structure.
        unsafe { ffi::x264_picture_init(&mut pic) };
        pic.img.i_csp = self.csp;
        pic.img.i_plane = self.planes as c_int;
        let (width, height, planes) = (self.width, self.height, self.planes);
        for (i, scratch) in self.scratch.iter_mut().enumerate().take(planes) {
            let (ptr, stride) = plane_view(v, i, scratch, width, height)?;
            pic.img.plane[i] = ptr;
            pic.img.i_stride[i] = stride;
        }
        pic.i_pts = enc_pts;
        pic.i_type = if self.forced.wants_key(enc_pts, self.enc_tb) { self.forced_type } else { ffi::X264_TYPE_AUTO };
        if let Some(part) = self.wish.changed() {
            self.set_rate(part);
        }
        self.stamps.push_back(Stamp { enc_pts, pts, duration });
        self.encode(Some(&mut pic))
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.out.pop_front() {
                return Ok(p);
            }
            if !self.flushing {
                return Err(Error::Again);
            }
            // SAFETY: a valid handle.
            if unsafe { ffi::x264_encoder_delayed_frames(self.handle.0) } <= 0 {
                return Err(Error::Eof);
            }
            self.encode(None)?;
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.flushing = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes and offsets of the mirrored structures on 64-bit targets, as a C compiler
    /// lays out `x264.h` (builds 164 / 165).
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn layout_matches_the_header() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<ffi::x264_param_t>(), 1024);
        assert_eq!(size_of::<ffi::x264_picture_t>(), 240);
        assert_eq!(size_of::<ffi::x264_nal_t>(), 40);
        assert_eq!(size_of::<ffi::x264_level_t>(), 32);
        assert_eq!(offset_of!(ffi::x264_param_t, pf_log), 512);
        assert_eq!(offset_of!(ffi::x264_param_t, analyse), 544);
        assert_eq!(offset_of!(ffi::x264_param_t, rc), 656);
        assert_eq!(offset_of!(ffi::x264_param_t, b_aud), 896);
        assert_eq!(offset_of!(ffi::x264_param_t, i_timebase_den), 932);
        assert_eq!(offset_of!(ffi::x264_param_t, opaque), 1016);
        assert_eq!(offset_of!(ffi::x264_picture_t, img), 40);
        assert_eq!(offset_of!(ffi::x264_picture_t, opaque), 232);
    }
}
