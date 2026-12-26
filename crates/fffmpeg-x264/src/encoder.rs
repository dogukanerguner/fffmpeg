//! The `libx264` encoder.
//!
//! [`configure`] follows `X264_init()` of ffmpeg's `libavcodec/libx264.c` statement by
//! statement, in the same order, so that the library ends up with exactly the
//! parameters ffmpeg would give it for the same command line.
use crate::ffi;
use fffmpeg_core::h26x::{parse_h264_sps, AvcConfig};
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorMatrix, ColorRange, Encoder, EncoderConfig, Error, Frame, Options, Packet,
    PixelFormat, Rational, Result, VideoFrame,
};
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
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
];

// ---------------------------------------------------------------------------------
// Library log
// ---------------------------------------------------------------------------------

/// The most recent error line the library logged: x264 reports *why* it refused to
/// open only through its log.
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

/// Warnings already shown.
static WARNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn warn_once(line: String) {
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

unsafe extern "C" fn log_callback(_private: *mut c_void, level: c_int, fmt: *const c_char, args: ffi::VaList) {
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

// ---------------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------------

/// `x264_param_t` plus the string setter; releases what `x264_param_parse` allocated.
struct Params(Box<ffi::x264_param_t>);

impl Drop for Params {
    fn drop(&mut self) {
        // SAFETY: the structure was initialised by `x264_param_default*`; cleanup only
        // frees strings the library itself allocated in it.
        unsafe { ffi::x264_param_cleanup(&mut *self.0) };
    }
}

fn cstring(what: &str, s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::arg(format!("libx264: invalid {what} '{s}'")))
}

impl Params {
    /// `x264_param_default_preset`, which starts from `x264_param_default`.
    fn new(preset: &str, tune: Option<&str>) -> Result<Params> {
        // SAFETY: plain C data (integers, floats, nullable pointers and nullable
        // function pointers): all-zero is a valid value, and the library overwrites it.
        let mut p = Params(Box::new(unsafe { std::mem::zeroed::<ffi::x264_param_t>() }));
        // SAFETY: a writable `x264_param_t`.
        unsafe { ffi::x264_param_default(&mut *p.0) };
        p.check_layout()?;
        let c_preset = cstring("preset", preset)?;
        let c_tune = tune.map(|t| cstring("tune", t)).transpose()?;
        // SAFETY: NUL-terminated strings that outlive the call; a null tune is allowed.
        let err = unsafe {
            ffi::x264_param_default_preset(
                &mut *p.0,
                c_preset.as_ptr(),
                c_tune.as_ref().map_or(std::ptr::null(), |t| t.as_ptr()),
            )
        };
        if err < 0 {
            return Err(Error::arg(format!(
                "libx264: error setting preset/tune {preset}/{} (presets: ultrafast superfast veryfast faster fast \
                 medium slow slower veryslow placebo; tunes: film animation grain stillimage psnr ssim fastdecode \
                 zerolatency)",
                tune.unwrap_or("(none)")
            )));
        }
        Ok(p)
    }

    /// The mirror of `x264_param_t` is hand-written: before trusting it, make sure the
    /// library's documented defaults show up where the mirror expects them.
    fn check_layout(&self) -> Result<()> {
        let p = &*self.0;
        let ok = p.i_keyint_max == 250
            && p.i_bframe == 3
            && p.i_frame_reference == 3
            && p.rc.i_rc_method == ffi::X264_RC_CRF
            && p.rc.f_rf_constant == 23.0
            && p.rc.i_qp_max > 50
            && p.analyse.i_me_range == 16
            && p.b_repeat_headers == 1
            && p.b_annexb == 1
            && p.b_vfr_input == 1
            && (p.i_fps_num, p.i_fps_den) == (25, 1)
            && (p.i_timebase_num, p.i_timebase_den) == (0, 0)
            && p.i_slice_count == 0;
        if ok {
            Ok(())
        } else {
            Err(Error::unsupported(
                "libx264: the linked library does not have the parameter layout this build was made for",
            ))
        }
    }

    /// `x264_param_parse`. `Err` carries the library's status code.
    fn try_parse(&mut self, name: &str, value: &str) -> std::result::Result<(), c_int> {
        let (Ok(c_name), Ok(c_value)) = (CString::new(name), CString::new(value)) else {
            return Err(ffi::X264_PARAM_BAD_VALUE);
        };
        // SAFETY: an initialised parameter set; both strings are NUL-terminated and
        // outlive the call (the library copies what it keeps).
        let err = unsafe { ffi::x264_param_parse(&mut *self.0, c_name.as_ptr(), c_value.as_ptr()) };
        if err < 0 {
            Err(err)
        } else {
            Ok(())
        }
    }

    /// ffmpeg's `PARSE_X264_OPT`: a failure is an error.
    fn parse(&mut self, name: &str, value: &str) -> Result<()> {
        self.try_parse(name, value)
            .map_err(|_| Error::arg(format!("libx264: error parsing option '{name}' with value '{value}'")))
    }
}

fn opt<'a>(opts: &'a Options, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|n| opts.get(n)).map(str::trim).filter(|v| !v.is_empty())
}

fn bad(name: &str, v: &str) -> Error {
    Error::arg(format!("libx264: invalid value '{v}' for option '{name}'"))
}

/// An integer option; `None` when absent or negative (ffmpeg's "-1 = leave alone").
fn opt_int(opts: &Options, names: &[&str]) -> Result<Option<c_int>> {
    match opt(opts, names) {
        None => Ok(None),
        Some(v) => v.parse::<c_int>().map(|n| (n >= 0).then_some(n)).map_err(|_| bad(names[0], v)),
    }
}

/// An integer option where negative values are meaningful.
fn opt_signed(opts: &Options, names: &[&str]) -> Result<Option<c_int>> {
    match opt(opts, names) {
        None => Ok(None),
        Some(v) => v.parse::<c_int>().map(Some).map_err(|_| bad(names[0], v)),
    }
}

/// A float option; `None` when absent or negative.
fn opt_float(opts: &Options, names: &[&str]) -> Result<Option<f32>> {
    match opt(opts, names) {
        None => Ok(None),
        // ffmpeg reads the value as a double and stores it in a float.
        Some(v) => v.parse::<f64>().map(|n| (n >= 0.0).then_some(n as f32)).map_err(|_| bad(names[0], v)),
    }
}

/// A boolean option (`1`/`0`/`true`/`false`/...); `None` when absent or `-1` / `auto`.
fn opt_bool(opts: &Options, names: &[&str]) -> Result<Option<c_int>> {
    match opt(opts, names) {
        None => Ok(None),
        Some(v) => match v.to_ascii_lowercase().as_str() {
            "1" | "true" | "y" | "yes" | "on" | "enable" | "enabled" => Ok(Some(1)),
            "0" | "false" | "n" | "no" | "off" | "disable" | "disabled" => Ok(Some(0)),
            "-1" | "auto" => Ok(None),
            _ => Err(bad(names[0], v)),
        },
    }
}

/// An integer option that also has named values.
fn opt_named(opts: &Options, names: &[&str], table: &[(&str, c_int)]) -> Result<Option<c_int>> {
    match opt(opts, names) {
        None => Ok(None),
        Some(v) => {
            if let Some((_, n)) = table.iter().find(|(name, _)| name.eq_ignore_ascii_case(v)) {
                return Ok(Some(*n));
            }
            v.parse::<c_int>().map(|n| (n >= 0).then_some(n)).map_err(|_| bad(names[0], v))
        }
    }
}

/// A bit rate / size option (`2M`, `500k`); absent = 0.
fn opt_rate(opts: &Options, names: &[&str]) -> Result<u64> {
    match opt(opts, names) {
        None => Ok(0),
        Some(v) => parse_size(v).ok_or_else(|| bad(names[0], v)),
    }
}

/// ffmpeg's codec flags that matter here, starting from libx264's default `+cgop`.
struct Flags {
    closed_gop: bool,
    interlaced_dct: bool,
    psnr: bool,
}

fn parse_flags(opts: &Options) -> Flags {
    let mut f = Flags { closed_gop: true, interlaced_dct: false, psnr: false };
    let Some(text) = opt(opts, &["flags"]) else {
        return f;
    };
    // `-flags +a-b` edits the defaults, `-flags a` replaces them.
    if !text.starts_with(['+', '-']) {
        f = Flags { closed_gop: false, interlaced_dct: false, psnr: false };
    }
    let mut on = true;
    let mut name = String::new();
    let mut apply = |name: &str, on: bool| match name {
        "cgop" => f.closed_gop = on,
        "ildct" => f.interlaced_dct = on,
        "psnr" => f.psnr = on,
        _ => {}
    };
    for ch in text.chars() {
        if ch == '+' || ch == '-' {
            apply(&name, on);
            name.clear();
            on = ch == '+';
        } else {
            name.push(ch);
        }
    }
    apply(&name, on);
    f
}

/// libavutil's `av_reduce`: the best approximation of `num/den` with both terms ≤ `max`.
fn av_reduce(num: i64, den: i64, max: i64) -> (i64, i64) {
    fn gcd(a: i64, b: i64) -> i64 {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    let (mut num, mut den) = (num.abs(), den.abs());
    let g = gcd(num, den);
    if g != 0 {
        num /= g;
        den /= g;
    }
    let (mut a0, mut a1) = ((0i64, 1i64), (1i64, 0i64));
    if num <= max && den <= max {
        a1 = (num, den);
        den = 0;
    }
    while den != 0 {
        let mut x = num / den;
        let next_den = num - den * x;
        let a2n = x * a1.0 + a0.0;
        let a2d = x * a1.1 + a0.1;
        if a2n > max || a2d > max {
            if a1.0 != 0 {
                x = (max - a0.0) / a1.0;
            }
            if a1.1 != 0 {
                x = x.min((max - a0.1) / a1.1);
            }
            if den * (2 * x * a1.1 + a0.1) > num * a1.1 {
                a1 = (x * a1.0 + a0.0, x * a1.1 + a0.1);
            }
            break;
        }
        a0 = a1;
        a1 = (a2n, a2d);
        num = den;
        den = next_den;
    }
    a1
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

fn matrix_code(m: ColorMatrix) -> Option<c_int> {
    match m {
        ColorMatrix::Bt709 => Some(1),
        ColorMatrix::Bt601 => Some(5),
        ColorMatrix::Smpte170m => Some(6),
        ColorMatrix::Bt2020 => Some(9),
        ColorMatrix::Unspecified => None,
    }
}

/// `(colour space, bit depth, planes)` of a pixel format.
fn csp_of(fmt: PixelFormat) -> Result<(c_int, c_int, usize)> {
    Ok(match fmt {
        PixelFormat::Yuv420p => (ffi::X264_CSP_I420, 8, 3),
        PixelFormat::Yuv422p => (ffi::X264_CSP_I422, 8, 3),
        PixelFormat::Yuv444p => (ffi::X264_CSP_I444, 8, 3),
        PixelFormat::Nv12 => (ffi::X264_CSP_NV12, 8, 2),
        PixelFormat::Yuv420p10le => (ffi::X264_CSP_I420, 10, 3),
        PixelFormat::Yuv422p10le => (ffi::X264_CSP_I422, 10, 3),
        PixelFormat::Yuv444p10le => (ffi::X264_CSP_I444, 10, 3),
        PixelFormat::Gray8 => (ffi::X264_CSP_I400, 8, 1),
        _ => {
            return Err(Error::unsupported(format!(
                "libx264: pixel format {fmt} is not supported (yuv420p, yuv422p, yuv444p, nv12, gray and the \
                 10-bit yuv formats)"
            )))
        }
    })
}

/// Fill the parameter set the way ffmpeg's `X264_init()` does. `enc_tb` is the time
/// base the pictures are stamped in (ffmpeg: the encoder time base, `1 / frame rate`).
fn configure(cfg: &EncoderConfig, fmt: PixelFormat, fps: Rational, enc_tb: Rational) -> Result<Params> {
    let o = &cfg.options;
    let (width, height) = (cfg.params.width, cfg.params.height);
    let (csp, depth, _) = csp_of(fmt)?;
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(Error::arg(format!("libx264: picture size {width}x{height} is out of range")));
    }
    let to_u32 = |v: i64, what: &str| {
        u32::try_from(v).ok().filter(|v| *v > 0).ok_or_else(|| Error::arg(format!("libx264: {what} is out of range")))
    };
    let flags = parse_flags(o);
    // `-pass 1` writes the statistics of this encode, `-pass 2` reads them, `-pass 3` both.
    let pass = match opt_int(o, &["pass"])? {
        None => 0,
        Some(p @ 1..=3) => p,
        Some(_) => return Err(Error::arg("libx264: -pass must be between 1 and 3")),
    };

    let mut params = Params::new(opt(o, &["preset"]).unwrap_or("medium"), opt(o, &["tune"]))?;
    {
        let p = &mut *params.0;
        p.pf_log = Some(log_callback);
        p.p_log_private = std::ptr::null_mut();
        p.i_log_level = ffi::X264_LOG_WARNING;
        p.i_csp = csp;
        p.i_bitdepth = depth;
    }
    if let Some(v) = opt(o, &["wpredp"]) {
        params.parse("weightp", v)?;
    }

    // ---- rate control ----
    let bit_rate = cfg.params.bit_rate;
    let max_rate = opt_rate(o, &["maxrate", "rc_max_rate"])?;
    let buf_size = opt_rate(o, &["bufsize", "rc_buffer_size"])?;
    if bit_rate / 1000 > i32::MAX as u64 || max_rate / 1000 > i32::MAX as u64 || buf_size / 1000 > i32::MAX as u64 {
        return Err(Error::arg("libx264: bit rate, maxrate and bufsize above 2147483647k are not supported"));
    }
    {
        let p = &mut *params.0;
        if bit_rate > 0 {
            p.rc.i_bitrate = (bit_rate / 1000) as c_int;
            p.rc.i_rc_method = ffi::X264_RC_ABR;
        }
        p.rc.i_vbv_buffer_size = (buf_size / 1000) as c_int;
        p.rc.i_vbv_max_bitrate = (max_rate / 1000) as c_int;
        p.rc.b_stat_write = pass & 1;
        if pass & 2 != 0 {
            // the second pass follows the statistics, not -crf / -qp
            p.rc.b_stat_read = 1;
        } else {
            if let Some(crf) = opt_float(o, &["crf"])? {
                p.rc.i_rc_method = ffi::X264_RC_CRF;
                p.rc.f_rf_constant = crf;
            } else if let Some(qp) = opt_int(o, &["qp"])? {
                p.rc.i_rc_method = ffi::X264_RC_CQP;
                p.rc.i_qp_constant = qp;
            }
            if let Some(v) = opt_float(o, &["crf_max"])? {
                p.rc.f_rf_constant_max = v;
            }
        }
        let occupancy = opt_rate(o, &["rc_init_occupancy"]).unwrap_or(0);
        if buf_size > 0 && occupancy > 0 && occupancy <= buf_size {
            p.rc.f_vbv_buffer_init = occupancy as f32 / buf_size as f32;
        }
    }
    if let Some(v) = opt(o, &["level"]) {
        params.parse("level", v)?;
    }
    {
        let p = &mut *params.0;
        if let Some(v) = opt(o, &["i_qfactor"]) {
            let f = v.parse::<f32>().map_err(|_| bad("i_qfactor", v))?;
            if f > 0.0 {
                p.rc.f_ip_factor = (1.0 / f64::from(f).abs()) as f32;
            }
        }
        if let Some(f) = opt_float(o, &["b_qfactor"])? {
            if f > 0.0 {
                p.rc.f_pb_factor = f;
            }
        }
        if let Some(v) = opt_signed(o, &["chromaoffset"])? {
            if v != 0 {
                p.analyse.i_chroma_qp_offset = v;
            }
        }
        if let Some(v) = opt_int(o, &["g"])? {
            p.i_keyint_max = v;
        }
        if let Some(v) = opt_int(o, &["bf"])? {
            p.i_bframe = v;
        }
        if let Some(v) = opt_int(o, &["sc_threshold"])? {
            p.i_scenecut_threshold = v;
        }
        if let Some(v) = opt_int(o, &["qmin"])? {
            p.rc.i_qp_min = v;
        }
        if let Some(v) = opt_int(o, &["qmax"])? {
            p.rc.i_qp_max = v;
        }
        if let Some(v) = opt_int(o, &["qdiff"])? {
            p.rc.i_qp_step = v;
        }
        if let Some(v) = opt_float(o, &["qblur"])? {
            p.rc.f_qblur = v;
        }
        if let Some(v) = opt_float(o, &["qcomp"])? {
            p.rc.f_qcompress = v;
        }
        if let Some(v) = opt_int(o, &["refs"])? {
            p.i_frame_reference = v;
        } else if p.i_level_idc > 0 {
            // With a level but no explicit reference count, ffmpeg keeps the count
            // within what the level's decoded picture buffer holds.
            let mbn = (width.div_ceil(16) * height.div_ceil(16)) as i64;
            // SAFETY: `x264_levels` is a static table terminated by `level_idc == 0`;
            // the walk stops at the terminator.
            unsafe {
                let mut level = std::ptr::addr_of!(ffi::x264_levels).cast::<ffi::x264_level_t>();
                while (*level).level_idc != 0 {
                    if c_int::from((*level).level_idc) == p.i_level_idc {
                        let fit = i64::from((*level).dpb) / mbn;
                        p.i_frame_reference = fit.clamp(1, i64::from(p.i_frame_reference.max(1))) as c_int;
                    }
                    level = level.add(1);
                }
            }
        }
        if let Some(v) = opt_int(o, &["trellis"])? {
            p.analyse.i_trellis = v;
        }
        if let Some(v) = opt_int(o, &["me_range"])? {
            p.analyse.i_me_range = v;
        }
        if let Some(v) = opt_int(o, &["noise_reduction"])? {
            p.analyse.i_noise_reduction = v;
        }
        if let Some(v) = opt_int(o, &["subq"])? {
            p.analyse.i_subpel_refine = v;
        }
        if let Some(v) = opt_int(o, &["keyint_min"])? {
            p.i_keyint_min = v;
        }
        if let Some(v) = opt_named(o, &["cmp"], &[("chroma", 256)])? {
            p.analyse.b_chroma_me = v & 256;
        }
        const AQ: &[(&str, c_int)] = &[("none", 0), ("variance", 1), ("autovariance", 2), ("autovariance-biased", 3)];
        if let Some(v) = opt_named(o, &["aq-mode", "aq_mode"], AQ)? {
            p.rc.i_aq_mode = v;
        }
        if let Some(v) = opt_float(o, &["aq-strength", "aq_strength"])? {
            p.rc.f_aq_strength = v;
        }
    }
    for (names, key) in
        [(&["psy-rd", "psy_rd"][..], "psy-rd"), (&["deblock"][..], "deblock"), (&["partitions"][..], "partitions")]
    {
        if let Some(v) = opt(o, names) {
            params.parse(key, v)?;
        }
    }
    {
        let p = &mut *params.0;
        if let Some(v) = opt_bool(o, &["psy"])? {
            p.analyse.b_psy = v;
        }
        if let Some(v) = opt_int(o, &["rc-lookahead", "rc_lookahead"])? {
            p.rc.i_lookahead = v;
        }
        if let Some(v) = opt_named(o, &["weightp"], &[("none", 0), ("simple", 1), ("smart", 2)])? {
            p.analyse.i_weighted_pred = v;
        }
        if let Some(v) = opt_bool(o, &["weightb"])? {
            p.analyse.b_weighted_bipred = v;
        }
        if let Some(v) = opt_float(o, &["cplxblur"])? {
            p.rc.f_complexity_blur = v;
        }
        if let Some(v) = opt_bool(o, &["ssim"])? {
            p.analyse.b_ssim = v;
        }
        if let Some(v) = opt_bool(o, &["intra-refresh", "intra_refresh"])? {
            p.b_intra_refresh = v;
        }
        if let Some(v) = opt_bool(o, &["bluray-compat", "bluray_compat"])? {
            p.b_bluray_compat = v;
            p.b_vfr_input = 0;
        }
        if let Some(v) = opt_int(o, &["avcintra-class", "avcintra_class"])? {
            p.i_avcintra_class = v;
            if v > 200 {
                p.i_avcintra_flavor = 1; // Sony XAVC, the only flavour with classes 300 / 480
            }
        }
        if let Some(v) = opt_signed(o, &["b-bias", "b_bias"])? {
            p.i_bframe_bias = v;
        }
        if let Some(v) = opt_named(o, &["b-pyramid", "b_pyramid"], &[("none", 0), ("strict", 1), ("normal", 2)])? {
            p.i_bframe_pyramid = v;
        }
        if let Some(v) = opt_bool(o, &["mixed-refs", "mixed_refs"])? {
            p.analyse.b_mixed_references = v;
        }
        if let Some(v) = opt_bool(o, &["8x8dct"])? {
            p.analyse.b_transform_8x8 = v;
        }
        if let Some(v) = opt_bool(o, &["fast-pskip", "fast_pskip"])? {
            p.analyse.b_fast_pskip = v;
        }
        if let Some(v) = opt_bool(o, &["aud"])? {
            p.b_aud = v;
        }
        if let Some(v) = opt_bool(o, &["mbtree"])? {
            p.rc.b_mb_tree = v;
        }
        const DIRECT: &[(&str, c_int)] = &[("none", 0), ("spatial", 1), ("temporal", 2), ("auto", 3)];
        if let Some(v) = opt_named(o, &["direct-pred", "direct_pred"], DIRECT)? {
            p.analyse.i_direct_mv_pred = v;
        }
        if let Some(v) = opt_int(o, &["slice-max-size", "slice_max_size"])? {
            p.i_slice_max_size = v;
        }
        if let Some(v) = opt_named(o, &["nal-hrd", "nal_hrd"], &[("none", 0), ("vbr", 1), ("cbr", 2)])? {
            p.i_nal_hrd = v;
        }
        const ME: &[(&str, c_int)] = &[("dia", 0), ("hex", 1), ("umh", 2), ("esa", 3), ("tesa", 4)];
        if let Some(v) = opt_named(o, &["motion-est", "motion_est", "me_method"], ME)? {
            p.analyse.i_me_method = v;
        }
        const CODER: &[(&str, c_int)] = &[("default", -1), ("cavlc", 0), ("cabac", 1), ("vlc", 0), ("ac", 1)];
        if let Some(v) = opt_named(o, &["coder"], CODER)? {
            if v >= 0 {
                p.b_cabac = v;
            }
        }
        if let Some(v) = opt_int(o, &["b_strategy"])? {
            p.i_bframe_adaptive = v;
        }
    }
    if let Some(profile) = opt(o, &["profile"]) {
        let c_profile = cstring("profile", profile)?;
        // SAFETY: an initialised parameter set and a NUL-terminated string.
        if unsafe { ffi::x264_param_apply_profile(&mut *params.0, c_profile.as_ptr()) } < 0 {
            let reason = take_last_error();
            return Err(Error::arg(format!(
                "libx264: error setting profile {profile}{}{reason} (profiles: baseline main high high10 high422 \
                 high444)",
                if reason.is_empty() { "" } else { ": " }
            )));
        }
    }

    {
        let p = &mut *params.0;
        p.i_width = width as c_int;
        p.i_height = height as c_int;
        let sar = cfg.params.sar;
        let (sw, sh) = if sar.num > 0 && sar.den > 0 { av_reduce(sar.num, sar.den, 4096) } else { (0, 1) };
        p.vui.i_sar_width = sw as c_int;
        p.vui.i_sar_height = sh as c_int;
        p.i_timebase_num = to_u32(enc_tb.num, "time base")?;
        p.i_timebase_den = to_u32(enc_tb.den, "time base")?;
        p.i_fps_num = to_u32(fps.num, "frame rate")?;
        p.i_fps_den = to_u32(fps.den, "frame rate")?;
        p.analyse.b_psnr = c_int::from(flags.psnr);
        // 0 = x264 decides from the core count and the picture height, as with ffmpeg.
        let threads = match opt(o, &["threads"]) {
            Some("auto") | None => cfg.threads,
            Some(v) => v.parse::<usize>().map_err(|_| bad("threads", v))?,
        };
        p.i_threads = c_int::try_from(threads).map_err(|_| Error::arg("libx264: too many threads"))?;
        match opt(o, &["thread_type"]) {
            Some("slice") | Some("2") => p.b_sliced_threads = 1,
            Some("frame") | Some("1") | Some("frame+slice") | Some("slice+frame") | Some("3") => p.b_sliced_threads = 0,
            _ => {}
        }
        p.b_interlaced = c_int::from(flags.interlaced_dct);
        p.b_open_gop = c_int::from(!flags.closed_gop);
        p.i_slice_count = opt_int(o, &["slices"])?.unwrap_or(0);

        let color = cfg.params.color;
        match color.range {
            ColorRange::Full => p.vui.b_fullrange = 1,
            ColorRange::Limited => p.vui.b_fullrange = 0,
            ColorRange::Unspecified => {}
        }
        // ffmpeg's filter graph labels gray pictures as full range (only "regular" YUV
        // formats carry a range of their own), so that is what its libx264 signals.
        if csp == ffi::X264_CSP_I400 {
            p.vui.b_fullrange = 1;
        }
        if let Some(code) = matrix_code(color.matrix) {
            p.vui.i_colmatrix = code;
        }
        if !matches!(color.primaries, 0 | 2) {
            p.vui.i_colorprim = c_int::from(color.primaries);
        }
        if !matches!(color.transfer, 0 | 2) {
            p.vui.i_transfer = c_int::from(color.transfer);
        }
        const CHROMA_LOC: &[(&str, c_int)] =
            &[("left", 1), ("center", 2), ("topleft", 3), ("top", 4), ("bottomleft", 5), ("bottom", 6)];
        if let Some(v) = opt_named(o, &["chroma_sample_location"], CHROMA_LOC)? {
            if v > 0 {
                p.vui.i_chroma_loc = v - 1;
            }
        }
        if cfg.global_header {
            p.b_repeat_headers = 0;
        }
    }

    // ---- verbatim library parameters, last so that they win ----
    if let Some(list) = opt(o, &["x264opts"]) {
        for item in list.split(':').filter(|s| !s.is_empty()) {
            let (key, value) = item.split_once('=').unwrap_or((item, "1"));
            params.try_parse(key, value).map_err(|code| {
                if code == ffi::X264_PARAM_BAD_NAME {
                    Error::arg(format!("libx264: bad option '{key}': '{value}'"))
                } else {
                    Error::arg(format!("libx264: bad value for '{key}': '{value}'"))
                }
            })?;
        }
    }
    if pass != 0 || opt(o, &["stats"]).is_some() {
        // ffmpeg names the file `<passlogfile>-<stream>.log` (the front end fills in `stats`)
        params.parse("stats", opt(o, &["stats"]).unwrap_or("ffmpeg2pass-0.log"))?;
    }
    if opt(o, &["fastfirstpass"]) != Some("0") {
        // does something for a first pass only: the cheaper settings x264 uses there
        // SAFETY: the parameter block is valid and exclusively ours.
        unsafe { ffi::x264_param_apply_fastfirstpass(&mut *params.0) };
    }
    if let Some(list) = opt(o, &["x264-params", "x264_params"]) {
        for item in list.split(':').filter(|s| !s.is_empty()) {
            let Some((key, value)) = item.split_once('=') else {
                return Err(Error::arg(format!("libx264: x264-params entry '{item}' is not key=value")));
            };
            // Like ffmpeg: a parameter the library rejects is reported and skipped.
            if params.try_parse(key, value).is_err() {
                warn_once(format!("[libx264] Error parsing option '{key} = {value}'."));
            }
        }
    }

    // The packet form belongs to the container, whatever the option strings said:
    // length-prefixed NAL units next to an `avcC` record, or Annex B.
    params.0.b_annexb = c_int::from(!cfg.global_header);
    Ok(params)
}

// ---------------------------------------------------------------------------------
// Forced keyframes
// ---------------------------------------------------------------------------------

/// ffmpeg's `-force_key_frames`: a list of times, or `expr:` evaluated per picture with
/// `n`, `n_forced`, `prev_forced_n`, `prev_forced_t` and `t`.
enum ForcedKeys {
    None,
    /// Sorted times in microseconds and the next one to honour.
    Times(Vec<i64>, usize),
    Expr {
        expr: fffmpeg_core::expr::Expr,
        n: f64,
        n_forced: f64,
        prev_forced_n: f64,
        prev_forced_t: f64,
        first_pts: Option<i64>,
    },
}

impl ForcedKeys {
    fn parse(opts: &Options) -> Result<ForcedKeys> {
        let Some(spec) = opt(opts, &["force_key_frames"]) else {
            return Ok(ForcedKeys::None);
        };
        if let Some(text) = spec.strip_prefix("expr:") {
            let expr = fffmpeg_core::expr::Expr::parse(text, &["n", "n_forced", "prev_forced_n", "prev_forced_t", "t"])
                .map_err(|e| Error::arg(format!("libx264: invalid force_key_frames expression '{text}': {e}")))?;
            return Ok(ForcedKeys::Expr {
                expr,
                n: 0.0,
                n_forced: 0.0,
                prev_forced_n: f64::NAN,
                prev_forced_t: f64::NAN,
                first_pts: None,
            });
        }
        let mut times = Vec::new();
        for item in spec.split(',') {
            let t = fffmpeg_core::rational::parse_time(item).ok_or_else(|| {
                Error::unsupported(format!(
                    "libx264: force_key_frames entry '{item}' is not a time (lists of times and expr: are supported)"
                ))
            })?;
            times.push(t);
        }
        times.sort_unstable();
        Ok(ForcedKeys::Times(times, 0))
    }

    /// Is the picture stamped `pts` (in `tb`) to be a keyframe?
    fn wants_key(&mut self, pts: i64, tb: Rational) -> bool {
        match self {
            ForcedKeys::None => false,
            ForcedKeys::Times(times, next) => {
                let due = times.get(*next).is_some_and(|t| {
                    i128::from(pts) * i128::from(tb.num) * 1_000_000 >= i128::from(*t) * i128::from(tb.den)
                });
                if due {
                    *next += 1;
                }
                due
            }
            ForcedKeys::Expr { expr, n, n_forced, prev_forced_n, prev_forced_t, first_pts } => {
                let t = (pts - *first_pts.get_or_insert(pts)) as f64 * tb.as_f64();
                let hit = expr.eval(&[*n, *n_forced, *prev_forced_n, *prev_forced_t, t]) != 0.0;
                if hit {
                    *prev_forced_n = *n;
                    *prev_forced_t = t;
                    *n_forced += 1.0;
                }
                *n += 1.0;
                hit
            }
        }
    }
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
    params: CodecParameters,
    format: PixelFormat,
    csp: c_int,
    planes: usize,
    width: usize,
    height: usize,
    /// Time base of the packets (the caller's).
    time_base: Rational,
    /// Time base the library works in: `1 / frame rate`, like ffmpeg's encoder time base.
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
    let enc_tb = Rational::new(fps.den, fps.num);
    let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 { cfg.time_base } else { enc_tb };

    let mut x264_params = configure(cfg, fmt, fps, enc_tb)?;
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
    drop(x264_params);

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

    Ok(Box::new(X264Encoder {
        handle,
        params,
        format: fmt,
        csp: if depth > 8 { csp | ffi::X264_CSP_HIGH_DEPTH } else { csp },
        planes,
        width: cfg.params.width,
        height: cfg.params.height,
        time_base,
        enc_tb,
        frame_duration: rescale(1, enc_tb, time_base).max(1),
        next_pts: 0,
        last_enc_pts: None,
        last_dts: None,
        stamps: VecDeque::new(),
        pending_sei: sei,
        forced: ForcedKeys::parse(&cfg.options)?,
        forced_type: if opt_bool(&cfg.options, &["forced-idr", "forced_idr"])? == Some(1) {
            ffi::X264_TYPE_IDR
        } else {
            ffi::X264_TYPE_KEYFRAME
        },
        out: VecDeque::new(),
        scratch: [Vec::new(), Vec::new(), Vec::new()],
        flushing: false,
    }))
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
        let (pts, duration) = self.stamp(v);
        // What ffmpeg hands the library: the presentation time in units of one frame
        // period. The library needs it strictly increasing.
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

    #[test]
    fn reduce_matches_libavutil() {
        assert_eq!(av_reduce(1, 1, 4096), (1, 1));
        assert_eq!(av_reduce(40, 33, 4096), (40, 33));
        assert_eq!(av_reduce(64, 48, 4096), (4, 3));
        assert_eq!(av_reduce(0, 1, 4096), (0, 1));
        // Too large for 4096: what libavutil's av_reduce returns.
        assert_eq!(av_reduce(100_000, 99_999, 4096), (1, 1));
        assert_eq!(av_reduce(8192, 5, 4096), (3277, 2));
        assert_eq!(av_reduce(12345, 6789, 4096), (2473, 1360));
        assert_eq!(av_reduce(4097, 4096, 4096), (4096, 4095));
        assert_eq!(av_reduce(1, 5000, 4096), (1, 4096));
        assert_eq!(av_reduce(30000, 1001, 4096), (2997, 100));
    }

    #[test]
    fn flags_edit_or_replace_the_defaults() {
        let mut o = Options::new();
        assert!(parse_flags(&o).closed_gop);
        o.set("flags", "-cgop+ildct");
        let f = parse_flags(&o);
        assert!(!f.closed_gop && f.interlaced_dct && !f.psnr);
        o.set("flags", "+psnr");
        let f = parse_flags(&o);
        assert!(f.closed_gop && f.psnr);
        o.set("flags", "ildct");
        let f = parse_flags(&o);
        assert!(!f.closed_gop && f.interlaced_dct);
    }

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

    #[test]
    fn library_defaults_are_where_the_mirror_expects_them() {
        Params::new("medium", None).expect("default parameters");
        assert!(Params::new("no-such-preset", None).is_err());
    }
}
