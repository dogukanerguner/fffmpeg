//! From options to `x264_param_t`.
//!
//! Every value goes in through the library's own interface: `x264_param_default_preset`
//! for the preset and the tune, `x264_param_parse` for one parameter at a time,
//! `x264_param_apply_fastfirstpass` and `x264_param_apply_profile` for what they are named
//! after. The tables below say which option sets which parameter, in the order in which
//! `x264.h` groups the parameters. They come from three sources: `x264.h` with
//! `x264 --fullhelp`, the libx264 chapter of ffmpeg's documentation together with
//! `ffmpeg -h encoder=libx264` (names, ranges and named values of the options), and the
//! output of ffmpeg: x264 writes its whole parameter set as text into an SEI of every
//! stream, so what a command line sets can be read there. `tests/x264_params.rs` of the
//! `fffmpeg` crate repeats that comparison for a matrix of command lines.
use crate::ffi;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{ColorMatrix, ColorRange, EncoderConfig, Error, Options, PixelFormat, Rational, Result};
use std::ffi::{c_int, CString};

// ---------------------------------------------------------------------------------
// The parameter set
// ---------------------------------------------------------------------------------

/// `x264_param_t` plus the string setter; releases what `x264_param_parse` allocated.
pub(crate) struct Params(pub(crate) Box<ffi::x264_param_t>);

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
    pub(crate) fn new(preset: &str, tune: Option<&str>) -> Result<Params> {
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
    fn try_set(&mut self, name: &str, value: &str) -> std::result::Result<(), c_int> {
        let (Ok(c_name), Ok(c_value)) = (CString::new(name), CString::new(value)) else {
            return Err(ffi::X264_PARAM_BAD_VALUE);
        };
        // SAFETY: an initialised parameter set; both strings are NUL-terminated and
        // outlive the call (the library copies what it keeps).
        match unsafe { ffi::x264_param_parse(&mut *self.0, c_name.as_ptr(), c_value.as_ptr()) } {
            0.. => Ok(()),
            err => Err(err),
        }
    }

    /// Set one parameter by name; a refusal by the library is an error.
    fn set(&mut self, name: &str, value: impl ToString) -> Result<()> {
        let value = value.to_string();
        self.try_set(name, &value)
            .map_err(|_| Error::arg(format!("libx264: the library refuses '{value}' as value of '{name}'")))
    }

    /// Set the parameters of a table from the options that are present.
    fn set_all(&mut self, opts: &Options, table: &[Setting]) -> Result<()> {
        for s in table {
            if let Some(value) = s.kind.read(opts, s.option)? {
                self.set(s.parameter, value)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------

/// How the text of an option turns into the value of a parameter. A number below zero
/// means "leave it as the preset has it" wherever it is allowed at all.
enum Kind {
    /// A whole number between `-1` and the limit.
    Count(c_int),
    /// A whole number; everything below zero counts as "not given".
    Whole,
    /// A whole number of either sign.
    Signed,
    /// A real number, from -1 up.
    Real,
    /// A real number; everything below zero counts as "not given".
    AnyReal,
    /// `0` / `1` and their names.
    Switch,
    /// A whole number between `-1` and the limit that may be given by name.
    Named(&'static [(&'static str, c_int)], c_int),
    /// Handed on as it is.
    Text,
}

/// `option` (the name on the command line) sets `parameter` (x264's name).
struct Setting {
    option: &'static str,
    parameter: &'static str,
    kind: Kind,
}

const fn setting(option: &'static str, parameter: &'static str, kind: Kind) -> Setting {
    Setting { option, parameter, kind }
}

/// Any number the options accept.
const ANY: c_int = c_int::MAX;

/// Bitstream parameters: references, GOP structure, entropy coding, loop filter.
const BITSTREAM: &[Setting] = &[
    setting("refs", "ref", Kind::Whole),
    setting("g", "keyint", Kind::Whole),
    setting("sc_threshold", "scenecut", Kind::Whole),
    setting("intra-refresh", "intra-refresh", Kind::Switch),
    setting("bf", "bframes", Kind::Count(ANY)),
    setting("b_strategy", "b-adapt", Kind::Count(2)),
    setting("b-bias", "b-bias", Kind::Signed),
    setting("b-pyramid", "b-pyramid", Kind::Named(&[("none", 0), ("strict", 1), ("normal", 2)], ANY)),
    setting("avcintra-class", "avcintra-class", Kind::Count(480)),
    setting("deblock", "deblock", Kind::Text),
    setting("coder", "cabac", Kind::Named(&[("default", -1), ("vlc", 0), ("cavlc", 0), ("ac", 1), ("cabac", 1)], 1)),
];

/// Encoder analyser parameters.
const ANALYSIS: &[Setting] = &[
    setting("partitions", "partitions", Kind::Text),
    setting("8x8dct", "8x8dct", Kind::Switch),
    setting("weightb", "weightb", Kind::Switch),
    setting("direct-pred", "direct", Kind::Named(&[("none", 0), ("spatial", 1), ("temporal", 2), ("auto", 3)], ANY)),
    setting("chromaoffset", "chroma-qp-offset", Kind::Signed),
    setting("me_range", "merange", Kind::Whole),
    setting("subq", "subme", Kind::Whole),
    setting("mixed-refs", "mixed-refs", Kind::Switch),
    setting("trellis", "trellis", Kind::Whole),
    setting("fast-pskip", "fast-pskip", Kind::Switch),
    setting("noise_reduction", "nr", Kind::Whole),
    setting("psy", "psy", Kind::Switch),
    setting("psy-rd", "psy-rd", Kind::Text),
    setting("ssim", "ssim", Kind::Switch),
];

/// Rate control parameters that do not depend on the method.
const RATE_CONTROL: &[Setting] = &[
    setting("qmin", "qpmin", Kind::Count(69)),
    setting("qmax", "qpmax", Kind::Count(1024)),
    setting("qdiff", "qpstep", Kind::Whole),
    setting(
        "aq-mode",
        "aq-mode",
        Kind::Named(&[("none", 0), ("variance", 1), ("autovariance", 2), ("autovariance-biased", 3)], ANY),
    ),
    setting("aq-strength", "aq-strength", Kind::Real),
    setting("mbtree", "mbtree", Kind::Switch),
    setting("rc-lookahead", "rc-lookahead", Kind::Count(ANY)),
    setting("qcomp", "qcomp", Kind::AnyReal),
    setting("qblur", "qblur", Kind::Real),
    setting("cplxblur", "cplxblur", Kind::Real),
    setting("stats", "stats", Kind::Text),
];

/// Muxing and slicing parameters.
const PACKAGING: &[Setting] =
    &[setting("aud", "aud", Kind::Switch), setting("slice-max-size", "slice-max-size", Kind::Count(ANY))];

const MOTION_SEARCH: Kind = Kind::Named(&[("dia", 0), ("hex", 1), ("umh", 2), ("esa", 3), ("tesa", 4)], 4);

const WEIGHTED_P: Kind = Kind::Named(&[("none", 0), ("simple", 1), ("smart", 2)], ANY);
const HRD: Kind = Kind::Named(&[("none", 0), ("vbr", 1), ("cbr", 2)], ANY);

/// The options whose numbers x264 wants by name.
const BY_NAME: &[(&str, &[&str])] = &[
    ("b-pyramid", &["none", "strict", "normal"]),
    ("direct-pred", &["none", "spatial", "temporal", "auto"]),
    ("nal-hrd", &["none", "vbr", "cbr"]),
    ("me_method", &["dia", "hex", "umh", "esa", "tesa"]),
    ("motion-est", &["dia", "hex", "umh", "esa", "tesa"]),
];

fn bad(name: &str, v: &str) -> Error {
    Error::arg(format!("libx264: invalid value '{v}' for option '{name}'"))
}

/// The text of an option without the blanks around it; an empty one counts as absent.
fn text<'a>(opts: &'a Options, name: &str) -> Option<&'a str> {
    opts.get(name).map(str::trim).filter(|v| !v.is_empty())
}

fn real(name: &str, v: &str) -> Result<f64> {
    v.parse::<f64>().ok().filter(|n| n.is_finite()).ok_or_else(|| bad(name, v))
}

/// A whole number; a fraction is rounded.
fn whole(name: &str, v: &str) -> Result<c_int> {
    let n = real(name, v)?.round_ties_even();
    if (f64::from(c_int::MIN)..=f64::from(c_int::MAX)).contains(&n) {
        Ok(n as c_int)
    } else {
        Err(bad(name, v))
    }
}

/// `n`, unless it is negative, which stands for "not given".
fn given(n: c_int) -> Option<c_int> {
    (n >= 0).then_some(n)
}

impl Kind {
    /// The number an option stands for; `None` when it is absent or leaves the choice to
    /// the preset.
    fn number(&self, opts: &Options, name: &str) -> Result<Option<c_int>> {
        let Some(v) = text(opts, name) else {
            return Ok(None);
        };
        let up_to = |n: c_int, max: c_int| if (-1..=max).contains(&n) { Ok(given(n)) } else { Err(bad(name, v)) };
        match self {
            Kind::Count(max) => up_to(whole(name, v)?, *max),
            Kind::Named(names, max) => match names.iter().find(|(n, _)| *n == v) {
                Some(&(_, n)) => Ok(given(n)),
                None => up_to(whole(name, v)?, *max),
            },
            Kind::Signed => whole(name, v).map(Some),
            Kind::Switch => match v.to_ascii_lowercase().as_str() {
                "1" | "true" | "y" | "yes" | "on" | "enable" | "enabled" => Ok(Some(1)),
                "0" | "false" | "n" | "no" | "off" | "disable" | "disabled" => Ok(Some(0)),
                "-1" | "auto" => Ok(None),
                _ => Err(bad(name, v)),
            },
            Kind::Whole | Kind::Real | Kind::AnyReal | Kind::Text => whole(name, v).map(given),
        }
    }

    /// The value for `x264_param_parse`.
    fn read(&self, opts: &Options, name: &str) -> Result<Option<String>> {
        match self {
            Kind::Text => Ok(opts.get(name).map(str::to_string)),
            Kind::Real | Kind::AnyReal => {
                let n = real_option(opts, name)?;
                if matches!(self, Kind::Real) && n.is_some_and(|n| n < -1.0) {
                    return Err(bad(name, opts.get(name).unwrap_or_default()));
                }
                Ok(n.filter(|n| *n >= 0.0).map(|n| n.to_string()))
            }
            _ => Ok(self.number(opts, name)?.map(|n| match BY_NAME.iter().find(|(option, _)| *option == name) {
                // (numbers past the last name mean the last one)
                Some((_, names)) => names[(n as usize).min(names.len() - 1)].to_string(),
                None => n.to_string(),
            })),
        }
    }
}

fn real_option(opts: &Options, name: &str) -> Result<Option<f32>> {
    text(opts, name).map(|v| real(name, v).map(|n| n as f32)).transpose()
}

/// `-top`: the order of the fields, whatever the pictures say.
pub(crate) fn top_field_first(opts: &Options) -> Result<Option<bool>> {
    Ok(Kind::Count(ANY).number(opts, "top")?.map(|n| n != 0))
}

/// Is the switch `name` given and on?
pub(crate) fn switched_on(opts: &Options, name: &str) -> Result<bool> {
    Ok(Kind::Switch.number(opts, name)? == Some(1))
}

/// A bit rate or size (`2M`, `500k`) in kbit, the unit of x264; 0 when absent.
fn kbit(opts: &Options, name: &str) -> Result<c_int> {
    match text(opts, name) {
        None => Ok(0),
        Some(v) => parse_size(v).and_then(|bits| c_int::try_from(bits / 1000).ok()).ok_or_else(|| bad(name, v)),
    }
}

/// Which of the `names` a list like `+a-b` switches on: with a sign in front it edits
/// `defaults`, without one it replaces them.
fn flag_set<const N: usize>(list: &str, names: [&str; N], defaults: [bool; N]) -> [bool; N] {
    let mut state = if list.starts_with(['+', '-']) { defaults } else { [false; N] };
    let mut rest = list;
    while !rest.is_empty() {
        let on = !rest.starts_with('-');
        rest = rest.strip_prefix(['+', '-']).unwrap_or(rest);
        let (name, tail) = rest.split_at(rest.find(['+', '-']).unwrap_or(rest.len()));
        for (slot, _) in state.iter_mut().zip(names).filter(|(_, n)| *n == name.trim()) {
            *slot = on;
        }
        rest = tail;
    }
    state
}

/// `-cmp`: is colour part of the motion search? The names stand for numbers that add up,
/// `chroma` for 256.
fn compares_chroma(v: &str) -> Result<bool> {
    const METRICS: [&str; 14] =
        ["sad", "sse", "satd", "dct", "psnr", "bit", "rd", "zero", "vsad", "vsse", "nsse", "w53", "w97", "dctmax"];
    let mut chroma = false;
    for part in v.split('+').map(str::trim).filter(|p| !p.is_empty()) {
        chroma |= match part {
            "chroma" => true,
            p if METRICS.contains(&p) => false,
            p => whole("cmp", p)? & 256 != 0,
        };
    }
    Ok(chroma)
}

// ---------------------------------------------------------------------------------
// Lists of x264's own parameters
// ---------------------------------------------------------------------------------

/// `x264opts`: `name=value` separated by `:`; a missing or empty value means 1.
fn set_from_x264opts(p: &mut Params, list: &str) -> Result<()> {
    for entry in list.split(':') {
        let (name, value) = match entry.split_once('=') {
            None => (entry, "1"),
            Some((name, "")) => (name, "1"),
            Some(both) => both,
        };
        p.try_set(name, value).map_err(|e| {
            Error::arg(if e == ffi::X264_PARAM_BAD_NAME {
                format!("libx264: x264opts: x264 has no parameter '{name}' (value '{value}')")
            } else {
                format!("libx264: x264opts: x264 does not take '{value}' for '{name}'")
            })
        })?;
    }
    Ok(())
}

/// The text up to one of `ends`, and what follows it. `\` takes the next character as it
/// is, `'...'` everything between the quotes; blanks around the text do not count.
fn token(s: &str, end: char) -> (String, &str) {
    let mut out = String::new();
    // Up to here `out` ends in something that is not a removable blank.
    let mut solid = 0;
    let mut chars = s.char_indices();
    let mut quoted = false;
    while let Some((at, c)) = chars.next() {
        match c {
            '\'' => {
                quoted = !quoted;
                solid = out.len();
            }
            '\\' if !quoted => {
                out.extend(chars.next().map(|(_, c)| c));
                solid = out.len();
            }
            c if c == end && !quoted => {
                out.truncate(solid);
                return (out, &s[at..]);
            }
            c if c.is_ascii_whitespace() && !quoted => {
                if !out.is_empty() {
                    out.push(c);
                }
            }
            c => {
                out.push(c);
                solid = out.len();
            }
        }
    }
    out.truncate(solid);
    (out, "")
}

/// `x264-params`: `name=value` pairs separated by `:`, with quoting. A list that is not
/// made of such pairs is an error.
fn pairs(list: &str) -> Result<Vec<(String, String)>> {
    let mut found = Vec::new();
    let mut rest = list;
    while !rest.is_empty() {
        let (name, tail) = token(rest, '=');
        let (value, tail) = token(tail.strip_prefix('=').unwrap_or(""), ':');
        if name.is_empty() || value.is_empty() {
            return Err(Error::arg(format!("libx264: x264-params '{list}' is not a list of name=value pairs")));
        }
        found.push((name, value));
        rest = tail.strip_prefix(':').unwrap_or(tail);
    }
    Ok(found)
}

// ---------------------------------------------------------------------------------
// Pictures
// ---------------------------------------------------------------------------------

/// `(colour space, bit depth, planes)` of a pixel format.
pub(crate) fn csp_of(fmt: PixelFormat) -> Result<(c_int, c_int, usize)> {
    Ok(match fmt {
        PixelFormat::Yuv420p => (ffi::X264_CSP_I420, 8, 3),
        PixelFormat::Yuv422p => (ffi::X264_CSP_I422, 8, 3),
        PixelFormat::Yuv444p => (ffi::X264_CSP_I444, 8, 3),
        PixelFormat::Nv12 => (ffi::X264_CSP_NV12, 8, 2),
        PixelFormat::Yuv420p10le => (ffi::X264_CSP_I420, 10, 3),
        PixelFormat::Yuv422p10le => (ffi::X264_CSP_I422, 10, 3),
        PixelFormat::Yuv444p10le => (ffi::X264_CSP_I444, 10, 3),
        PixelFormat::Gray8 => (ffi::X264_CSP_I400, 8, 1),
        PixelFormat::Gray10le => (ffi::X264_CSP_I400, 10, 1),
        _ => {
            return Err(Error::unsupported(format!(
                "libx264: pixel format {fmt} is not supported (yuv420p, yuv422p, yuv444p, nv12, gray and the \
                 10-bit yuv and gray formats)"
            )))
        }
    })
}

/// `matrix_coefficients` of H.264, table E-5.
fn matrix_code(m: ColorMatrix) -> c_int {
    match m {
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Unspecified => 2,
        ColorMatrix::Bt601 => 5,
        ColorMatrix::Smpte170m => 6,
        ColorMatrix::Bt2020 => 9,
    }
}

/// The largest term of the sample aspect ratio in the headers made when the encoder opens.
const SAR_LIMIT: i64 = 4096;

/// The fraction closest to `num / den` whose terms do not exceed `limit`; among equally
/// close ones that with the smallest denominator.
fn closest_fraction(num: i64, den: i64, limit: i64) -> (i64, i64) {
    let (num, den) = (i128::from(num), i128::from(den));
    let limit = i128::from(limit);
    let mut best = (0, 1);
    // |n/d - num/den| = |n * den - num * d| / (d * den), and `den` is common to all.
    let miss = |(n, d): (i128, i128)| (n * den - num * d).abs();
    for d in 1..=limit {
        let n = ((2 * num * d + den) / (2 * den)).min(limit);
        if miss((n, d)) * best.1 < miss(best) * d {
            best = (n, d);
        }
    }
    (best.0 as i64, best.1 as i64)
}

/// What an option says about a parameter that x264 can change while it runs. When a list
/// of x264's own parameters disagrees with the option, ffmpeg's streams open with the
/// value of the list (it is in the headers) and are coded with the value of the option;
/// so do ours.
#[derive(Default)]
pub(crate) struct Live {
    crf: Option<f32>,
    crf_max: Option<f32>,
    /// `(maxrate, bufsize)` in kbit, if both are given.
    vbv: Option<(c_int, c_int)>,
    /// Sample aspect ratio, width first.
    sar: Option<(c_int, c_int)>,
}

impl Live {
    /// Put the values into `p`; `true` if that changed anything.
    pub(crate) fn apply(&self, p: &mut ffi::x264_param_t) -> bool {
        fn put<T: PartialEq>(slot: &mut T, value: Option<T>) -> bool {
            value.is_some_and(|v| {
                *slot != v && {
                    *slot = v;
                    true
                }
            })
        }
        let crf = self.crf.filter(|_| p.rc.i_rc_method == ffi::X264_RC_CRF);
        let changes = [
            put(&mut p.rc.f_rf_constant, crf),
            put(&mut p.rc.f_rf_constant_max, self.crf_max),
            put(&mut p.rc.i_vbv_max_bitrate, self.vbv.map(|v| v.0)),
            put(&mut p.rc.i_vbv_buffer_size, self.vbv.map(|v| v.1)),
            put(&mut p.vui.i_sar_width, self.sar.map(|v| v.0)),
            put(&mut p.vui.i_sar_height, self.sar.map(|v| v.1)),
        ];
        changes.contains(&true)
    }
}

// ---------------------------------------------------------------------------------
// The whole
// ---------------------------------------------------------------------------------

/// The parameters for `cfg`, and what to change once the encoder is open. `time_base` is
/// the clock of the pictures' time stamps.
pub(crate) fn configure(
    cfg: &EncoderConfig,
    fmt: PixelFormat,
    fps: Rational,
    time_base: Rational,
) -> Result<(Params, Live)> {
    let opts = &cfg.options;
    let mut live = Live::default();
    let mut p = Params::new(opts.get("preset").unwrap_or("medium"), opts.get("tune"))?;
    let [closed_gop, interlaced, psnr] =
        flag_set(text(opts, "flags").unwrap_or("+"), ["cgop", "ildct", "psnr"], [true, false, false]);

    p.0.pf_log = Some(crate::encoder::log_callback);
    threads(&mut p, cfg)?;
    video(&mut p, &mut live, cfg, fmt)?;

    p.set_all(opts, BITSTREAM)?;
    // (by name, x264 would raise the longest interval to the shortest)
    if let Some(n) = Kind::Whole.number(opts, "keyint_min")? {
        p.0.i_keyint_min = n;
    }
    if Kind::Whole.number(opts, "refs")?.is_none() && opts.contains("level") {
        let most = pictures_of_level(p.0.i_level_idc, cfg.params.width, cfg.params.height);
        p.0.i_frame_reference = p.0.i_frame_reference.min(most.unwrap_or(c_int::MAX));
    }
    // The larger AVC-Intra classes exist in Sony's flavour only.
    if p.0.i_avcintra_class > 200 {
        p.set("avcintra-flavor", "sony")?;
    }
    if !closed_gop {
        p.set("open-gop", 1)?;
    }
    if interlaced {
        p.set("interlaced", 1)?;
    }
    // One option for x264's Blu-ray mode and the constant frame rate it needs.
    if let Some(on) = Kind::Switch.number(opts, "bluray-compat")? {
        p.set("bluray-compat", on)?;
        p.set("force-cfr", 1)?;
    }

    p.set_all(opts, ANALYSIS)?;
    match WEIGHTED_P.number(opts, "weightp")? {
        Some(mode) => p.set("weightp", mode)?,
        None => {
            if let Some(mode) = opts.get("wpredp") {
                p.set("weightp", mode)?;
            }
        }
    }
    if let Some(v) = text(opts, "cmp") {
        p.set("chroma-me", c_int::from(compares_chroma(v)?))?;
    }
    if psnr {
        p.set("psnr", 1)?;
    }

    rate_control(&mut p, &mut live, cfg)?;

    p.set_all(opts, PACKAGING)?;
    if let Some(v) = text(opts, "slices") {
        match whole("slices", v)? {
            0 => {}
            n if n > 0 => p.set("slices", n)?,
            _ => return Err(bad("slices", v)),
        }
    }
    p.0.b_repeat_headers = c_int::from(!cfg.global_header);
    clock(&mut p, fps, time_base)?;

    // The order `x264.h` prescribes: single parameters, then the first pass, then the
    // profile. The motion search is the one choice ffmpeg keeps in a first pass.
    if Kind::Switch.number(opts, "fastfirstpass")? != Some(0) {
        // SAFETY: an initialised parameter set.
        unsafe { ffi::x264_param_apply_fastfirstpass(&mut *p.0) };
    }
    // Two names for one option: the later one counts.
    if let Some((name, _)) = opts.iter().filter(|(k, _)| matches!(*k, "me_method" | "motion-est")).last() {
        if let Some(search) = MOTION_SEARCH.read(opts, name)? {
            p.set("me", search)?;
        }
    }
    if let Some(profile) = opts.get("profile") {
        let name = cstring("profile", profile)?;
        // SAFETY: an initialised parameter set and a NUL-terminated string.
        if unsafe { ffi::x264_param_apply_profile(&mut *p.0, name.as_ptr()) } < 0 {
            return Err(Error::arg(format!(
                "libx264: profile '{profile}' does not exist or does not allow {fmt} (profiles: baseline main high \
                 high10 high422 high444)"
            )));
        }
    }

    // x264's own names come last and are not bound by the profile.
    if let Some(list) = opts.get("x264opts") {
        set_from_x264opts(&mut p, list)?;
    }
    if let Some(list) = opts.get("x264-params") {
        for (name, value) in pairs(list)? {
            if p.try_set(&name, &value).is_err() {
                crate::encoder::warn_once(format!("[libx264] x264-params: x264 does not take '{name}={value}'"));
            }
        }
    }
    // How the units are framed is up to the container.
    p.0.b_annexb = c_int::from(!cfg.global_header);
    Ok((p, live))
}

/// How many decoded pictures of this size a level has room for, at least one. A preset
/// asks for more reference pictures than a level the user names may allow.
fn pictures_of_level(level_idc: c_int, width: usize, height: usize) -> Option<c_int> {
    let mut level = std::ptr::addr_of!(ffi::x264_levels).cast::<ffi::x264_level_t>();
    let macroblocks = c_int::try_from(width.div_ceil(16) * height.div_ceil(16)).ok()?.max(1);
    loop {
        // SAFETY: the library's table ends with an entry whose `level_idc` is 0, and the
        // loop does not go past it.
        let entry = unsafe { &*level };
        match c_int::from(entry.level_idc) {
            0 => return None,
            idc if idc == level_idc => return Some((entry.dpb / macroblocks).max(1)),
            // SAFETY: not the last entry, so there is another one.
            _ => level = unsafe { level.add(1) },
        }
    }
}

fn threads(p: &mut Params, cfg: &EncoderConfig) -> Result<()> {
    // 0 leaves the number to x264, which looks at the cores and the picture height.
    p.0.i_threads = match text(&cfg.options, "threads") {
        None | Some("auto") => c_int::try_from(cfg.threads).unwrap_or(0),
        Some(v) => given(whole("threads", v)?).ok_or_else(|| bad("threads", v))?,
    };
    if let Some(v) = text(&cfg.options, "thread_type") {
        let [frame, slice] = match v.parse::<u32>() {
            Ok(bits) => [bits & 1 != 0, bits & 2 != 0],
            Err(_) => {
                if let Some(other) = v.split(['+', '-']).find(|n| !matches!(n.trim(), "" | "frame" | "slice")) {
                    return Err(bad("thread_type", other));
                }
                flag_set(v, ["frame", "slice"], [true, true])
            }
        };
        if frame || slice {
            p.set("sliced-threads", c_int::from(!frame))?;
        }
    }
    Ok(())
}

/// Video properties and what the VUI says about them.
fn video(p: &mut Params, live: &mut Live, cfg: &EncoderConfig, fmt: PixelFormat) -> Result<()> {
    let (csp, depth, _) = csp_of(fmt)?;
    let size = |n: usize| {
        c_int::try_from(n).map_err(|_| {
            Error::arg(format!("libx264: a picture of {}x{} is too large", cfg.params.width, cfg.params.height))
        })
    };
    p.0.i_width = size(cfg.params.width)?;
    p.0.i_height = size(cfg.params.height)?;
    p.0.i_csp = if depth > 8 { csp | ffi::X264_CSP_HIGH_DEPTH } else { csp };
    p.0.i_bitdepth = depth;
    if let Some(level) = cfg.options.get("level") {
        p.set("level", level)?;
    }
    if let Some(mode) = HRD.read(&cfg.options, "nal-hrd")? {
        p.set("nal-hrd", mode)?;
    }

    let sar = cfg.params.sar;
    if sar.num > 0 && sar.den > 0 {
        let (w, h) = closest_fraction(sar.num, sar.den, SAR_LIMIT);
        if w > 0 {
            (p.0.vui.i_sar_width, p.0.vui.i_sar_height) = (w as c_int, h as c_int);
        }
        let exact = sar.reduced();
        if let (Ok(w), Ok(h)) = (c_int::try_from(exact.num), c_int::try_from(exact.den)) {
            live.sar = Some((w, h));
        }
    }
    if let Some(m) = cfg.params.hdr.mastering {
        let [(green_x, green_y), (blue_x, blue_y), (red_x, red_y)] = m.primaries.map(|(x, y)| (x.into(), y.into()));
        p.0.mastering_display = ffi::MasteringDisplay {
            b_mastering_display: 1,
            i_green_x: green_x,
            i_green_y: green_y,
            i_blue_x: blue_x,
            i_blue_y: blue_y,
            i_red_x: red_x,
            i_red_y: red_y,
            i_white_x: m.white.0.into(),
            i_white_y: m.white.1.into(),
            i_display_max: m.max.into(),
            i_display_min: m.min.into(),
        };
    }
    if let Some((most, mean)) = cfg.params.hdr.light {
        p.0.content_light_level = ffi::ContentLightLevel { b_cll: 1, i_max_cll: most.into(), i_max_fall: mean.into() };
    }
    let color = cfg.params.color;
    let gray = matches!(fmt, PixelFormat::Gray8 | PixelFormat::Gray10le);
    p.0.vui.b_fullrange = c_int::from(gray || color.range == ColorRange::Full);
    p.0.vui.i_colorprim = c_int::from(color.primaries);
    p.0.vui.i_transfer = c_int::from(color.transfer);
    p.0.vui.i_colmatrix = matrix_code(color.matrix);
    // ffmpeg counts from 1 (0: unknown), H.264 from 0.
    const LOCATIONS: Kind = Kind::Named(
        &[
            ("unknown", 0),
            ("unspecified", 0),
            ("left", 1),
            ("center", 2),
            ("topleft", 3),
            ("top", 4),
            ("bottomleft", 5),
            ("bottom", 6),
        ],
        6,
    );
    if let Some(n) = LOCATIONS.number(&cfg.options, "chroma_sample_location")?.filter(|n| *n > 0) {
        p.0.vui.i_chroma_loc = n - 1;
    }
    Ok(())
}

fn rate_control(p: &mut Params, live: &mut Live, cfg: &EncoderConfig) -> Result<()> {
    let opts = &cfg.options;
    let quality = |name: &str| match real_option(opts, name)? {
        Some(v) if v < -1.0 => Err(bad(name, opts.get(name).unwrap_or_default())),
        v => Ok(v.filter(|v| *v >= 0.0)),
    };
    live.crf = quality("crf")?;
    live.crf_max = quality("crf_max")?;
    let qp = Kind::Count(ANY).number(opts, "qp")?;
    // One method: quality before quantizer before bit rate.
    if let Some(crf) = live.crf {
        p.set("crf", crf)?;
    } else if let Some(qp) = qp {
        p.set("qp", qp)?;
    } else if cfg.params.bit_rate > 0 {
        let rate = c_int::try_from(cfg.params.bit_rate / 1000)
            .map_err(|_| Error::arg(format!("libx264: a bit rate of {} is too high", cfg.params.bit_rate)))?;
        p.set("bitrate", rate)?;
    }
    if let Some(limit) = live.crf_max {
        p.set("crf-max", limit)?;
    }

    let (rate, buffer) = (kbit(opts, "maxrate")?, kbit(opts, "bufsize")?);
    if rate > 0 {
        p.set("vbv-maxrate", rate)?;
    }
    if buffer > 0 {
        p.set("vbv-bufsize", buffer)?;
        // Part of the buffer; "nothing" stands for three quarters, and more than the
        // buffer holds is left alone.
        if text(opts, "rc_init_occupancy").is_some() {
            let bits = parse_size(opts.get("rc_init_occupancy").unwrap_or_default());
            match kbit(opts, "rc_init_occupancy")? {
                _ if bits == Some(0) => p.set("vbv-init", 0.75)?,
                full if full <= buffer => p.set("vbv-init", full as f32 / buffer as f32)?,
                _ => {}
            }
        }
    }
    if rate > 0 && buffer > 0 {
        live.vbv = Some((rate, buffer));
    }

    // The quantizer step to I and B pictures: x264 divides by the one ffmpeg multiplies with.
    if let Some(f) = real_option(opts, "i_qfactor")?.filter(|f| *f > 0.0) {
        p.set("ipratio", 1.0 / f)?;
    }
    if let Some(f) = real_option(opts, "b_qfactor")?.filter(|f| *f > 0.0) {
        p.set("pbratio", f)?;
    }
    p.set_all(opts, RATE_CONTROL)?;
    if let Some(pass) = Kind::Whole.number(opts, "pass")?.filter(|n| *n > 0) {
        p.set("pass", pass)?;
    }
    Ok(())
}

/// Frame rate, and the clock of the time stamps.
fn clock(p: &mut Params, fps: Rational, time_base: Rational) -> Result<()> {
    let term = |n: i64| u32::try_from(n).map_err(|_| Error::arg("libx264: frame rate or time base out of range"));
    (p.0.i_fps_num, p.0.i_fps_den) = (term(fps.num)?, term(fps.den)?);
    (p.0.i_timebase_num, p.0.i_timebase_den) = (term(time_base.num)?, term(time_base.den)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_aspect_ratios_are_the_closest_that_fit() {
        for (num, den, want) in [
            (1, 1, (1, 1)),
            (40, 33, (40, 33)),
            (64, 48, (4, 3)),
            (4096, 4095, (4096, 4095)),
            // What ffmpeg writes into the first headers of a stream for these ratios.
            (4097, 4096, (4096, 4095)),
            (5000, 4999, (4096, 4095)),
            (12345, 6789, (2473, 1360)),
            (10007, 9973, (883, 880)),
            (65535, 65534, (1, 1)),
            (100_000, 99_999, (1, 1)),
            (30000, 1001, (2997, 100)),
            (7919, 7907, (660, 659)),
            (6151, 4093, (4011, 2669)),
            (123_456, 7891, (485, 31)),
            (5003, 4001, (3575, 2859)),
            (99_991, 31_337, (2157, 676)),
        ] {
            assert_eq!(closest_fraction(num, den, SAR_LIMIT), want, "{num}/{den}");
        }
    }

    #[test]
    fn flags_edit_or_replace_the_defaults() {
        let flags = |list| flag_set(list, ["cgop", "ildct", "psnr"], [true, false, false]);
        assert_eq!(flags("+"), [true, false, false]);
        assert_eq!(flags("-cgop+ildct"), [false, true, false]);
        assert_eq!(flags("+psnr"), [true, false, true]);
        assert_eq!(flags("ildct"), [false, true, false]);
        assert_eq!(flags("cgop+psnr-cgop"), [false, false, true]);
    }

    #[test]
    fn lists_of_pairs_are_taken_apart() {
        let list = |s| pairs(s).map(|l| l.into_iter().map(|(k, v)| format!("{k}|{v}")).collect::<Vec<_>>()).ok();
        let some = |l: &[&str]| Some(l.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(list(""), some(&[]));
        assert_eq!(list("ref=5:bframes=1:"), some(&["ref|5", "bframes|1"]));
        assert_eq!(list("ref = 5 : bframes= 1 "), some(&["ref|5", "bframes|1"]));
        assert_eq!(list("deblock=1\\:2:me='a : b'"), some(&["deblock|1:2", "me|a : b"]));
        assert_eq!(list("a=b=c"), some(&["a|b=c"]));
        assert_eq!(list(":ref=2"), some(&[":ref|2"]));
        for refused in ["mbtree", "ref=5:mbtree", "ref=", "me=umh:=5", ":::", "ref=5::", "'ref=5'"] {
            assert_eq!(list(refused), None, "{refused}");
        }
    }

    #[test]
    fn numbers_below_zero_leave_the_choice_to_the_preset() {
        let mut o = Options::new();
        let mut read = |kind: Kind, v: &str| {
            o.set("x", v);
            kind.read(&o, "x").map_err(|_| ())
        };
        assert_eq!(read(Kind::Whole, "-5"), Ok(None));
        assert_eq!(read(Kind::Count(9), "-1"), Ok(None));
        assert_eq!(read(Kind::Count(9), "-5"), Err(()));
        assert_eq!(read(Kind::Count(9), "10"), Err(()));
        assert_eq!(read(Kind::Whole, "2.7"), Ok(Some("3".into())));
        assert_eq!(read(Kind::Signed, "-3"), Ok(Some("-3".into())));
        assert_eq!(read(Kind::Real, "-0.5"), Ok(None));
        assert_eq!(read(Kind::Real, "-5"), Err(()));
        assert_eq!(read(Kind::AnyReal, "-5"), Ok(None));
        assert_eq!(read(Kind::AnyReal, "23.456"), Ok(Some("23.456".into())));
        assert_eq!(read(Kind::Switch, "auto"), Ok(None));
        assert_eq!(read(Kind::Switch, "maybe"), Err(()));
        assert_eq!(read(WEIGHTED_P, "smart"), Ok(Some("2".into())));
        assert_eq!(read(Kind::Whole, "abc"), Err(()));
    }

    #[test]
    fn levels_have_room_for_so_many_pictures() {
        assert_eq!(pictures_of_level(31, 1920, 1080), Some(2));
        assert_eq!(pictures_of_level(40, 1920, 1080), Some(4));
        assert_eq!(pictures_of_level(30, 722, 578), Some(4));
        assert_eq!(pictures_of_level(10, 1920, 1080), Some(1));
        assert_eq!(pictures_of_level(99, 1920, 1080), None);
    }

    #[test]
    fn chroma_is_one_bit_of_the_comparison() {
        for (v, want) in [("chroma", true), ("sad", false), ("sad+chroma", true), ("257", true), ("2", false)] {
            assert_eq!(compares_chroma(v).expect(v), want, "{v}");
        }
        assert!(compares_chroma("foo").is_err());
    }

    #[test]
    fn library_defaults_are_where_the_mirror_expects_them() {
        Params::new("medium", None).expect("default parameters");
        assert!(Params::new("no-such-preset", None).is_err());
    }
}
