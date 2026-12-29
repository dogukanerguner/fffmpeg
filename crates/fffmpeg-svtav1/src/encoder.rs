//! The `libsvtav1` encoder.
use crate::ffi;
use crate::obu;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorMatrix, ColorRange, Encoder, EncoderConfig, Error, Frame, Options, Packet,
    PixelFormat, Rational, Result, VideoFrame,
};
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Mutex, Once};

pub const PIX_FMTS: &[PixelFormat] = &[PixelFormat::Yuv420p, PixelFormat::Yuv420p10le];

// ---------------------------------------------------------------------------------
// Library log
// ---------------------------------------------------------------------------------

/// The most recent error line the library logged: SVT-AV1 reports *why* a
/// configuration was rejected only through its log.
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

/// Warnings already shown.
static WARNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

unsafe extern "C" fn log_callback(
    _context: *mut c_void,
    level: c_int,
    tag: *const c_char,
    fmt: *const c_char,
    args: ffi::VaList,
) {
    if level > ffi::SVT_AV1_LOG_WARN || fmt.is_null() {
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
    let tag = if tag.is_null() {
        String::new()
    } else {
        // SAFETY: a non-null tag is a NUL-terminated string owned by the library.
        unsafe { CStr::from_ptr(tag) }.to_string_lossy().into_owned()
    };
    if level <= ffi::SVT_AV1_LOG_ERROR {
        if let Ok(mut last) = LAST_ERROR.lock() {
            last.clear();
            last.push_str(text);
        }
    } else {
        // Each distinct warning once per process: with chunk-parallel encoding there
        // are many encoder instances saying the same thing.
        let line = format!("[libsvtav1] {tag}{}{text}", if tag.is_empty() { "" } else { ": " });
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
}

fn install_log_callback() {
    static ONCE: Once = Once::new();
    // SAFETY: the callback is a plain function that stays valid for the whole program.
    ONCE.call_once(|| unsafe { ffi::svt_av1_set_log_callback(Some(log_callback), std::ptr::null_mut()) });
}

fn take_last_error() -> String {
    LAST_ERROR.lock().map(|mut s| std::mem::take(&mut *s)).unwrap_or_default()
}

/// Turn a library status into an error that says what failed and, when the library
/// logged a reason, why.
fn lib_error(what: &str, code: ffi::EbErrorType) -> Error {
    let reason = take_last_error();
    let detail = if reason.is_empty() { format!("error 0x{:08x}", code as u32) } else { reason };
    Error::arg(format!("libsvtav1: {what}: {detail}"))
}

pub fn library_version() -> String {
    // SAFETY: returns a pointer to a static NUL-terminated string (or null).
    let p = unsafe { ffi::svt_av1_get_version() };
    if p.is_null() {
        return String::new();
    }
    // SAFETY: non-null, NUL-terminated, static.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

// ---------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------

/// Starting and tearing down an encoder touch tables all encoders of the process share:
/// one at a time.
fn setup_lock() -> std::sync::MutexGuard<'static, ()> {
    static SETUP: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SETUP.lock().unwrap_or_else(|e| e.into_inner())
}

/// SVT-AV1 (4.1.0 to 4.3.0 at least) sometimes loses count of a reference picture at the end
/// of a stream, however long the application waits. macOS ends a process that frees a
/// semaphore whose count is short ("Semaphore object deallocated while in use"), which
/// happens in 0.4 to 0.9 % of short encodes on an overloaded machine, with a plain C program
/// too. The threads are stopped there as everywhere, but the memory of an encoder that ran
/// stays allocated until the process ends.
const KEEP_HANDLE: bool = cfg!(target_vendor = "apple");

/// Owns the library handle; tears the encoder down on drop.
struct Handle {
    ptr: *mut ffi::EbComponentType,
    initialized: bool,
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `svt_av1_enc_init_handle` and is released exactly once;
        // `svt_av1_enc_deinit` is only called after a successful `svt_av1_enc_init`.
        let _setup = setup_lock();
        unsafe {
            if self.initialized {
                // On an error the library has not told its threads to stop, and freeing the
                // handle would wait for them for ever.
                let stopped = ffi::svt_av1_enc_deinit(self.ptr) == ffi::EB_ERROR_NONE;
                if !stopped || KEEP_HANDLE {
                    return;
                }
            }
            ffi::svt_av1_enc_deinit_handle(self.ptr);
        }
    }
}

/// The opaque configuration blob plus the string setter.
struct Config(Box<ffi::ConfigStorage>);

impl Config {
    fn set(&mut self, name: &str, value: &str) -> Result<()> {
        let bad = || Error::arg(format!("libsvtav1: invalid parameter '{name}={value}'"));
        let c_name = CString::new(name).map_err(|_| bad())?;
        let c_value = CString::new(value).map_err(|_| bad())?;
        take_last_error();
        // SAFETY: the blob was filled in by `svt_av1_enc_init_handle`; both strings are
        // NUL-terminated and outlive the call.
        let err = unsafe { ffi::svt_av1_enc_parse_parameter(&mut *self.0, c_name.as_ptr(), c_value.as_ptr()) };
        if err != ffi::EB_ERROR_NONE {
            let reason = take_last_error();
            return Err(Error::arg(format!(
                "libsvtav1: invalid parameter '{name}={value}'{}{reason}",
                if reason.is_empty() { "" } else { ": " }
            )));
        }
        Ok(())
    }
}

fn opt<'a>(opts: &'a Options, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|n| opts.get(n)).map(str::trim).filter(|v| !v.is_empty())
}

fn opt_num<T: std::str::FromStr>(opts: &Options, names: &[&str]) -> Result<Option<T>> {
    match opt(opts, names) {
        None => Ok(None),
        Some(v) => v
            .parse::<T>()
            .map(Some)
            .map_err(|_| Error::arg(format!("libsvtav1: invalid value '{v}' for option '{}'", names[0]))),
    }
}

fn opt_bitrate(opts: &Options, names: &[&str]) -> Result<Option<u64>> {
    match opt(opts, names) {
        None => Ok(None),
        Some(v) => parse_size(v)
            .map(Some)
            .ok_or_else(|| Error::arg(format!("libsvtav1: invalid bitrate '{v}' for option '{}'", names[0]))),
    }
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

/// kbit/s as the library's string API wants it (at least 1).
fn kbps(bits_per_second: u64) -> String {
    ((bits_per_second + 500) / 1000).clamp(1, 100_000).to_string()
}

fn matrix_code(m: ColorMatrix) -> Option<u8> {
    match m {
        ColorMatrix::Bt709 => Some(1),
        ColorMatrix::Bt601 => Some(5),
        ColorMatrix::Smpte170m => Some(6),
        ColorMatrix::Bt2020 => Some(9),
        ColorMatrix::Unspecified => None,
    }
}

/// Fill the configuration from the encoder config.
fn configure(config: &mut Config, cfg: &EncoderConfig, fmt: PixelFormat, fps: Rational) -> Result<()> {
    let o = &cfg.options;
    let (width, height) = (cfg.params.width, cfg.params.height);
    let depth = match fmt {
        PixelFormat::Yuv420p => 8,
        PixelFormat::Yuv420p10le => 10,
        _ => {
            return Err(Error::unsupported(format!(
                "libsvtav1: pixel format {fmt} is not supported (yuv420p, yuv420p10le)"
            )))
        }
    };
    if width == 0 || height == 0 || width > 16384 || height > 8704 {
        return Err(Error::arg(format!("libsvtav1: picture size {width}x{height} is out of range (up to 16384x8704)")));
    }
    if fps.num > i64::from(u32::MAX) || fps.den > i64::from(u32::MAX) {
        return Err(Error::arg(format!("libsvtav1: frame rate {}/{} is out of range", fps.num, fps.den)));
    }
    config.set("width", &width.to_string())?;
    config.set("height", &height.to_string())?;
    config.set("fps-num", &fps.num.to_string())?;
    config.set("fps-denom", &fps.den.to_string())?;
    config.set("input-depth", &depth.to_string())?;

    let color = cfg.params.color;
    if !matches!(color.primaries, 0 | 2) {
        config.set("color-primaries", &color.primaries.to_string())?;
    }
    if !matches!(color.transfer, 0 | 2) {
        config.set("transfer-characteristics", &color.transfer.to_string())?;
    }
    if let Some(code) = matrix_code(color.matrix) {
        config.set("matrix-coefficients", &code.to_string())?;
    }
    if color.range == ColorRange::Full {
        config.set("color-range", "1")?;
    }

    // ---- speed ----
    if let Some(preset) = opt_num::<i32>(o, &["preset"])? {
        if !(-2..=13).contains(&preset) {
            return Err(Error::arg(format!("libsvtav1: preset must be within -2..13 (got {preset})")));
        }
        // -2 is ffmpeg's "leave it to the library".
        if preset != -2 {
            config.set("preset", &preset.to_string())?;
        }
    }

    // ---- quality / rate ----
    let crf = opt(o, &["crf"]);
    let qp = opt(o, &["qp"]);
    let bit_rate = cfg.params.bit_rate;
    let max_rate = opt_bitrate(o, &["maxrate", "rc_max_rate"])?.unwrap_or(0);
    if let Some(crf) = crf {
        config.set("crf", crf)?;
        if max_rate > 0 {
            config.set("mbr", &kbps(max_rate))?;
        }
    } else if let Some(qp) = qp {
        config.set("rc", "0")?;
        config.set("qp", qp)?;
        config.set("aq-mode", "0")?;
    } else if bit_rate > 0 {
        let cbr = max_rate > 0 && max_rate == bit_rate;
        config.set("rc", if cbr { "2" } else { "1" })?;
        if cbr {
            // The library only does CBR with the low-delay prediction structure.
            config.set("pred-struct", "1")?;
        }
        config.set("tbr", &kbps(bit_rate))?;
        if let Some(q) = opt(o, &["qmin"]) {
            config.set("min-qp", q)?;
        }
        if let Some(q) = opt(o, &["qmax"]) {
            config.set("max-qp", q)?;
        }
    }

    // ---- GOP ----
    if let Some(g) = opt_num::<i64>(o, &["g", "keyint"])? {
        if g > 0 {
            config.set("keyint", &g.to_string())?;
        }
    }

    // ---- threads ----
    let threads = match opt_num::<usize>(o, &["threads"])? {
        Some(n) => n,
        None => cfg.threads,
    };
    if threads > 0 {
        config.set("lp", &threads.to_string())?;
    }

    // ---- verbatim library parameters, last so that they win ----
    if let Some(list) = opt(o, &["svtav1-params", "svtav1_params"]) {
        for item in list.split(':').map(str::trim).filter(|s| !s.is_empty()) {
            let (key, value) = item
                .split_once('=')
                .ok_or_else(|| Error::arg(format!("libsvtav1: svtav1-params entry '{item}' is not key=value")))?;
            config.set(key.trim(), value.trim())?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------

struct Stamp {
    index: i64,
    pts: i64,
    duration: i64,
}

pub struct SvtAv1Encoder {
    handle: Handle,
    params: CodecParameters,
    format: PixelFormat,
    width: usize,
    height: usize,
    time_base: Rational,
    frame_duration: i64,
    next_pts: i64,
    /// Number of pictures handed to the library; doubles as the library-side pts.
    sent: i64,
    /// Timestamps of the pictures still inside the library, in send order.
    stamps: VecDeque<Stamp>,
    /// Presentation times in send order; one is consumed per packet as its decode time.
    dts_queue: VecDeque<i64>,
    /// MP4 / Matroska packet form (no temporal delimiters).
    container_form: bool,
    out: VecDeque<Packet>,
    /// Scratch for planes that cannot be handed to the library in place.
    scratch: [Vec<u8>; 3],
    flushing: bool,
    /// Nothing more comes out: the stream ended or failed.
    done: bool,
    /// The library handed out its end-of-stream packet.
    ended: bool,
}

// SAFETY: the library handle is not tied to the creating thread; the encoder is only
// ever used through `&mut self`, so there is no concurrent access.
unsafe impl Send for SvtAv1Encoder {}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    install_log_callback();
    let fmt = cfg.params.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
    let fps = frame_rate_of(cfg);
    let time_base =
        if cfg.time_base.num > 0 && cfg.time_base.den > 0 { cfg.time_base } else { Rational::new(fps.den, fps.num) };

    let mut config = Config(Box::new(ffi::ConfigStorage([0; 8192])));
    let mut ptr: *mut ffi::EbComponentType = std::ptr::null_mut();
    // SAFETY: `ptr` receives the new handle; the blob is larger than the library's
    // configuration structure, which the call fills with defaults.
    let setup = setup_lock();
    let err = unsafe { ffi::svt_av1_enc_init_handle(&mut ptr, &mut *config.0) };
    drop(setup);
    if err != ffi::EB_ERROR_NONE || ptr.is_null() {
        return Err(lib_error("cannot create an encoder", err));
    }
    let mut handle = Handle { ptr, initialized: false };

    configure(&mut config, cfg, fmt, fps)?;

    take_last_error();
    // SAFETY: valid handle and a fully initialised configuration (copied by the library).
    let err = unsafe { ffi::svt_av1_enc_set_parameter(handle.ptr, &mut *config.0) };
    if err != ffi::EB_ERROR_NONE {
        return Err(lib_error(
            &format!("configuration rejected for {}x{} {fmt}", cfg.params.width, cfg.params.height),
            err,
        ));
    }
    let setup = setup_lock();
    // SAFETY: valid, configured handle.
    let err = unsafe { ffi::svt_av1_enc_init(handle.ptr) };
    drop(setup);
    // The library needs `svt_av1_enc_deinit` even after a failed init to free what it
    // allocated so far.
    handle.initialized = true;
    if err != ffi::EB_ERROR_NONE {
        return Err(lib_error("cannot start the encoder", err));
    }

    let mut params = CodecParameters::video(CodecId::Av1, cfg.params.width, cfg.params.height, fmt);
    params.frame_rate = fps;
    params.sar = cfg.params.sar;
    params.color = cfg.params.color;
    params.bit_rate = cfg.params.bit_rate;
    params.profile = Some(0);
    if cfg.global_header {
        params.extradata = stream_header(&handle)?;
    }
    Ok(Box::new(SvtAv1Encoder {
        handle,
        params,
        format: fmt,
        width: cfg.params.width,
        height: cfg.params.height,
        time_base,
        frame_duration: rescale(1, Rational::new(fps.den, fps.num), time_base).max(1),
        next_pts: 0,
        sent: 0,
        stamps: VecDeque::new(),
        dts_queue: VecDeque::new(),
        container_form: cfg.global_header,
        out: VecDeque::new(),
        scratch: [Vec::new(), Vec::new(), Vec::new()],
        flushing: false,
        done: false,
        ended: false,
    }))
}

/// Ask the library for the sequence header and wrap it in an `av1C` record.
fn stream_header(handle: &Handle) -> Result<Vec<u8>> {
    let mut hdr: *mut ffi::EbBufferHeaderType = std::ptr::null_mut();
    // SAFETY: valid initialised handle; `hdr` receives a library-owned buffer header.
    let err = unsafe { ffi::svt_av1_enc_stream_header(handle.ptr, &mut hdr) };
    if err != ffi::EB_ERROR_NONE || hdr.is_null() {
        return Err(lib_error("cannot produce the stream header", err));
    }
    // SAFETY: on success the header points at `n_filled_len` readable bytes until it
    // is released below.
    let record = unsafe {
        let h = &*hdr;
        if h.p_buffer.is_null() || h.n_filled_len == 0 {
            Err(Error::invalid("libsvtav1: empty stream header"))
        } else {
            obu::build_av1c(std::slice::from_raw_parts(h.p_buffer, h.n_filled_len as usize))
        }
    };
    // SAFETY: releases the header obtained above, exactly once.
    unsafe { ffi::svt_av1_enc_stream_header_release(hdr) };
    record
}

impl SvtAv1Encoder {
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

    /// Fetch one packet from the library. `Ok(false)`: nothing available right now
    /// (only when `wait` is false) or the stream has ended.
    fn pull(&mut self, wait: bool) -> Result<bool> {
        let mut hdr: *mut ffi::EbBufferHeaderType = std::ptr::null_mut();
        // SAFETY: valid initialised handle; `hdr` receives a library-owned packet.
        let err = unsafe { ffi::svt_av1_enc_get_packet(self.handle.ptr, &mut hdr, u8::from(wait)) };
        if err == ffi::EB_NO_ERROR_EMPTY_QUEUE {
            return Ok(false);
        }
        if err != ffi::EB_ERROR_NONE || hdr.is_null() {
            self.done = true;
            return Err(lib_error("encoding failed", err));
        }
        // SAFETY: a returned packet stays valid (header and `n_filled_len` bytes at
        // `p_buffer`) until `svt_av1_enc_release_out_buffer`.
        let (flags, pts, pic_type, data) = unsafe {
            let h = &*hdr;
            let bytes: &[u8] = if h.p_buffer.is_null() || h.n_filled_len == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(h.p_buffer, h.n_filled_len as usize)
            };
            let data = if bytes.is_empty() {
                Ok(Vec::new())
            } else if self.container_form {
                obu::without_temporal_delimiters(bytes)
            } else {
                Ok(bytes.to_vec())
            };
            (h.flags, h.pts, h.pic_type, data)
        };
        // SAFETY: releases the packet obtained above, exactly once.
        unsafe { ffi::svt_av1_enc_release_out_buffer(&mut hdr) };

        if flags & ffi::EB_BUFFERFLAG_EOS != 0 {
            self.ended = true;
            self.done = true;
        }
        if flags & ffi::EB_BUFFERFLAG_ERROR_MASK != 0 {
            self.done = true;
            return Err(lib_error("encoding failed", (flags & ffi::EB_BUFFERFLAG_ERROR_MASK) as i32));
        }
        let data = data?;
        if data.is_empty() {
            // The end-of-stream marker carries no picture.
            return Ok(!self.done);
        }
        // One shown frame per packet. They normally come out in presentation order, but the
        // library does not promise it, so the picture is looked up instead of assumed.
        let Some(at) = self.stamps.iter().position(|s| s.index == pts) else {
            return Err(Error::invalid(format!(
                "libsvtav1: packet refers to a picture that was never sent (packet {pts}, {} sent, {} pending from {:?})",
                self.sent,
                self.stamps.len(),
                self.stamps.front().map(|s| s.index)
            )));
        };
        let stamp = self.stamps.remove(at).expect("position is in range");
        // Decode timestamps follow send order, so they never exceed the presentation time.
        let dts = self.dts_queue.pop_front().unwrap_or(stamp.pts).min(stamp.pts);
        let mut p = Packet::new(0, data);
        p.pts = Some(stamp.pts);
        p.dts = Some(dts);
        p.duration = stamp.duration;
        p.time_base = self.time_base;
        p.key = pic_type == ffi::EB_AV1_KEY_PICTURE;
        self.out.push_back(p);
        Ok(true)
    }
}

/// A plane as the library wants it: a pointer to `rows` rows of `stride` bytes.
/// Planes whose buffer is tighter than that (a short last row, which `Plane` allows)
/// or whose stride is not a whole number of samples are repacked into `scratch`.
fn plane_view<'a>(
    frame: &'a VideoFrame,
    index: usize,
    scratch: &'a mut Vec<u8>,
    width: usize,
    height: usize,
) -> Result<(*const u8, u32, usize)> {
    let fmt = frame.format;
    let bytes = fmt.bytes_per_sample();
    let row_bytes = fmt.plane_row_bytes(index, width);
    let rows = fmt.plane_height(index, height);
    let plane = frame.planes.get(index).ok_or_else(|| Error::invalid("video frame has too few planes"))?;
    let stride = plane.stride;
    if rows == 0 || row_bytes == 0 || stride < row_bytes || plane.data.len() < stride * (rows - 1) + row_bytes {
        return Err(Error::invalid(format!("video frame plane {index} is smaller than the picture")));
    }
    if plane.data.len() >= stride * rows && stride % bytes == 0 && plane.data.as_ptr().align_offset(bytes) == 0 {
        let stride_samples = u32::try_from(stride / bytes).map_err(|_| Error::invalid("plane stride too large"))?;
        return Ok((plane.data.as_ptr(), stride_samples, row_bytes * rows));
    }
    scratch.clear();
    scratch.reserve(row_bytes * rows);
    for y in 0..rows {
        scratch.extend_from_slice(&plane.data[y * stride..y * stride + row_bytes]);
    }
    Ok((scratch.as_ptr(), (row_bytes / bytes) as u32, row_bytes * rows))
}

fn blank_header() -> ffi::InputHeader {
    ffi::InputHeader {
        header: ffi::EbBufferHeaderType {
            size: std::mem::size_of::<ffi::EbBufferHeaderType>() as u32,
            p_buffer: std::ptr::null_mut(),
            n_filled_len: 0,
            n_alloc_len: 0,
            p_app_private: std::ptr::null_mut(),
            wrapper_ptr: std::ptr::null_mut(),
            n_tick_count: 0,
            dts: 0,
            pts: 0,
            temporal_layer_index: 0,
            qp: 0,
            avg_qp: 0,
            pic_type: ffi::EB_AV1_INVALID_PICTURE,
            luma_sse: 0,
            cr_sse: 0,
            cb_sse: 0,
            flags: 0,
            luma_ssim: 0.0,
            cr_ssim: 0.0,
            cb_ssim: 0.0,
            metadata: std::ptr::null_mut(),
        },
        _slack: [0; 16],
    }
}

impl Drop for SvtAv1Encoder {
    /// Let the library finish the pictures it still holds: `svt_av1_enc_deinit` frees
    /// buffers its threads are working on, which crashed now and then when an encoder was
    /// dropped in the middle of a stream.
    ///
    /// This also holds after an error: only the end-of-stream packet says that the library is
    /// finished, not `done`.
    fn drop(&mut self) {
        if self.sent == 0 || self.ended || (!self.flushing && self.flush().is_err()) {
            return;
        }
        while !self.ended {
            let mut hdr: *mut ffi::EbBufferHeaderType = std::ptr::null_mut();
            // SAFETY: valid initialised handle that was sent the end of the stream, so the call
            // returns; a returned packet is read before it is released, exactly once.
            unsafe {
                let err = ffi::svt_av1_enc_get_packet(self.handle.ptr, &mut hdr, 1);
                if hdr.is_null() {
                    return;
                }
                self.ended = (*hdr).flags & ffi::EB_BUFFERFLAG_EOS != 0;
                ffi::svt_av1_enc_release_out_buffer(&mut hdr);
                if err != ffi::EB_ERROR_NONE {
                    return;
                }
            }
        }
    }
}

impl Encoder for SvtAv1Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("libsvtav1: expected a video frame"));
        };
        if self.flushing {
            return Err(Error::arg("libsvtav1: frame sent after flush"));
        }
        if v.format != self.format {
            return Err(Error::unsupported(format!(
                "libsvtav1: frame is {}, encoder was opened for {}",
                v.format, self.format
            )));
        }
        if v.width != self.width || v.height != self.height {
            return Err(Error::arg(format!(
                "libsvtav1: encoder was opened for {}x{} but received a {}x{} frame",
                self.width, self.height, v.width, v.height
            )));
        }
        let (pts, duration) = self.stamp(v);

        let [s0, s1, s2] = &mut self.scratch;
        let (luma, y_stride, y_len) = plane_view(v, 0, s0, self.width, self.height)?;
        let (cb, cb_stride, cb_len) = plane_view(v, 1, s1, self.width, self.height)?;
        let (cr, cr_stride, cr_len) = plane_view(v, 2, s2, self.width, self.height)?;
        let mut picture = ffi::EbSvtIOFormat { luma, cb, cr, y_stride, cr_stride, cb_stride };
        let mut input = blank_header();
        let total = (y_len + cb_len + cr_len) as u32;
        input.header.p_buffer = (&mut picture as *mut ffi::EbSvtIOFormat).cast();
        input.header.n_filled_len = total;
        input.header.n_alloc_len = total;
        input.header.pts = self.sent;
        // SAFETY: the header and the picture description live until the call returns,
        // and every plane pointer is readable for `stride * rows` bytes (checked by
        // `plane_view`). The library copies the picture before returning and never
        // writes through these pointers.
        let err = unsafe { ffi::svt_av1_enc_send_picture(self.handle.ptr, &mut input.header) };
        if err != ffi::EB_ERROR_NONE {
            return Err(lib_error("cannot queue the picture", err));
        }
        self.stamps.push_back(Stamp { index: self.sent, pts, duration });
        self.dts_queue.push_back(pts);
        self.sent += 1;
        while self.pull(false)? {}
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.out.pop_front() {
                return Ok(p);
            }
            if !self.flushing {
                return Err(Error::Again);
            }
            if self.done {
                return Err(Error::Eof);
            }
            // After the end-of-stream marker the library is asked to block until the
            // next packet is ready.
            self.pull(true)?;
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.flushing {
            return Ok(());
        }
        self.flushing = true;
        if self.sent == 0 {
            // Nothing for the library to finish.
            self.done = true;
            return Ok(());
        }
        let mut eos = blank_header();
        eos.header.flags = ffi::EB_BUFFERFLAG_EOS;
        // SAFETY: an end-of-stream header without a picture, valid for the call.
        let err = unsafe { ffi::svt_av1_enc_send_picture(self.handle.ptr, &mut eos.header) };
        if err != ffi::EB_ERROR_NONE {
            self.done = true;
            return Err(lib_error("cannot signal the end of the stream", err));
        }
        Ok(())
    }
}
