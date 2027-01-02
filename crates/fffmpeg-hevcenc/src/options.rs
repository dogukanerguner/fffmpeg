//! The options of the encoder: the names, meanings and errors they have with ffmpeg's `libx265`, those of
//! `-x265-params` included. (Found out by running it.)
use crate::config::{Buffer, Params, Rate};
use crate::hash;
use crate::headers::{Hrd, Stream, Vui};
use crate::search::Effort;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::pixfmt::{ColorMatrix, ColorRange};
use fffmpeg_core::{EncoderConfig, Error, Mastering, Options, PixelFormat, Rational, Result};

pub const PRESETS: [&str; 10] =
    ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"];

#[derive(Clone, Debug)]
pub struct Asked {
    pub params: Params,
    pub stream: Stream,
    pub effort: Effort,
    /// Start codes; or sizes, for containers that have the parameter sets in their headers.
    pub annexb: bool,
    pub lossless: bool,
    /// Noise is texture as well.
    pub keep_noise: bool,
    pub hash: Option<hash::Kind>,
    /// Tell decoders about the buffer, and when pictures leave it.
    pub hrd: bool,
    /// Parameter sets before every key picture.
    pub repeat: bool,
    /// Access unit delimiters.
    pub aud: bool,
    pub mastering: Option<Mastering>,
    /// Most light of a sample, and most of a picture in the mean.
    pub light: Option<(u16, u16)>,
    /// Transfer for decoders that only know what the VUI says otherwise.
    pub preferred_transfer: Option<u8>,
    /// How much texture is preferred to smoothness, in decisions and in quantisation, if it was said.
    /// On the scale of x265, whose default for the first is 2; see [`Asked::texture`].
    pub psy: [Option<f32>; 2],
    /// Bit 0: write statistics, bit 1: read them.
    pub pass: u8,
    pub stats: String,
    /// 0: as many as there are processors.
    pub threads: usize,
}

impl Asked {
    /// How much texture counts, for [`crate::frame::Tune`]. (Measured so that as much is left as x265 leaves at
    /// the same size, where little costs bits; 1 of the second is ours by default, as `slower` of x265 has it.)
    pub fn texture(&self) -> [f32; 2] {
        [0.4 * self.psy[0].unwrap_or(2.0), 2.5 * self.psy[1].unwrap_or(1.0).min(10.0)]
    }
}

/// An argument ffmpeg itself refuses.
fn bad(what: String) -> Error {
    Error::arg(format!("libfffh265: {what}"))
}
/// What only opening the encoder brings to light (another exit status).
fn refused(what: String) -> Error {
    Error::invalid(format!("libfffh265: {what}"))
}

/// Says something once per process (some callers open an encoder several times).
pub fn warn_once(line: String) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 64 && !seen.contains(&line) {
        eprintln!("{line}");
        seen.push(line);
    }
}

fn opt<'a>(o: &'a Options, name: &str) -> Option<&'a str> {
    o.get(name).map(str::trim).filter(|v| !v.is_empty())
}
fn num(o: &Options, name: &str) -> Result<Option<f64>> {
    let Some(v) = opt(o, name) else { return Ok(None) };
    let n = v.parse::<f64>().ok().filter(|n| n.is_finite());
    let n = n.ok_or_else(|| bad(format!("invalid value '{v}' for option '{name}'")))?;
    let least = match name {
        "crf" | "qp" | "refs" | "g" | "bf" | "keyint_min" | "qmin" | "qmax" => -1.0,
        "threads" => 0.0,
        _ => f64::MIN,
    };
    if n < least {
        // (the command line gives this an exit status of its own)
        return Err(bad(format!("value {v} for option '{name}' is out of range [{least} - {}]", i32::MAX)));
    }
    Ok(Some(n))
}
fn size(o: &Options, name: &str) -> Result<Option<f64>> {
    let Some(v) = opt(o, name) else { return Ok(None) };
    let n = parse_size(v).ok_or_else(|| bad(format!("invalid value '{v}' for option '{name}'")))?;
    Ok(Some(n as f64).filter(|n| *n > 0.0))
}
fn flag(o: &Options, name: &str) -> Result<Option<bool>> {
    let Some(v) = opt(o, name) else { return Ok(None) };
    match truth(v) {
        _ if matches!(v, "-1" | "auto") => Ok(None),
        Some(b) => Ok(Some(b)),
        None => Err(bad(format!("invalid value '{v}' for option '{name}'"))),
    }
}
fn truth(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" | "y" => Some(true),
        "0" | "false" | "no" | "off" | "n" => Some(false),
        _ => None,
    }
}

/// Parameters of x265 that ask for a way of working or for something that is not here.
const NO_EFFECT: &str = " allow-non-conformance analysis-load analysis-load-reuse-level analysis-reuse-file \
    analysis-reuse-level analysis-reuse-mode analysis-save analysis-save-reuse-level analyze-src-pics aq-motion asm \
    atc-sei b-adapt b-intra b-pyramid bframe-bias const-vbv constrained-intra copy-pic crf-max crf-min csv csv-log-level ctu-info \
    cu-lossless cu-stats dhdr10-info dhdr10-opt dynamic-rd dynamic-refine early-skip early-skip-level eob eos fades fast-intra \
    fgs field film-grain force-flush frame-dup frame-threads gop-lookahead hdr-opt hdr10-opt hevc-aq \
    high-tier hist-scenecut hist-threshold hme hme-range hme-search idr-recovery-sei info intra-refresh \
    lambda-file limit-modes limit-refs limit-sao limit-tu log log-file log-file-level log-level log2-max-poc-lsb \
    lookahead-slices lookahead-threads lowpass-dct max-ausize-factor me max-luma min-luma \
    multi-pass-opt-analysis multi-pass-opt-distortion multi-pass-opt-rps nr-inter nr-intra opt-cu-delta-qp \
    opt-qp-pps opt-ref-list-length-pps overscan pic-struct pme pmode pools psnr qblur cplxblur \
    qp-adaptation-range qpstep radl rc-grain rd rd-refine rdoq rdoq-level rdpenalty refine-analysis-type \
    refine-ctu-distortion refine-inter refine-intra refine-mv refine-mv-type rskip rskip-edge-threshold \
    sao-non-deblock sbrc scale-factor scenecut-aware-qp scenecut-bias selective-sao single-sei slices \
    slow-firstpass splitrd-skip ssim ssim-rd strict-cbr subme svt temporal-layers total-frames tskip-fast uhd-bd \
    vbv-end vbv-end-fr-adj vbv-live-multi-pass video-signal-type-preset vui-hrd-info vui-timing-info weightb wpp \
    zonefile zones ";

/// What x265 takes for parameters that have no effect here.
const RANGES: [(&str, f64, f64, &str); 14] = [
    ("rd", 1.0, 6.0, "RD Level is out of range"),
    ("subme", 0.0, 7.0, "subme must be less than or equal to X265_MAX_SUBPEL_LEVEL (7)"),
    ("me", 0.0, 5.0, "Search method is not supported value (0:DIA 1:HEX 2:UMH 3:HM 4:SEA 5:FULL)"),
    ("hash", 0.0, 3.0, "Invalid hash option. Decoded Picture Hash SEI 0: disabled, 1: MD5, 2: CRC, 3: Checksum"),
    ("frame-threads", 0.0, 15.0, "frameNumThreads (--frame-threads) must be [0 .. X265_MAX_FRAME_THREADS)"),
    ("b-adapt", 0.0, 2.0, "Valid adaptive b scheduling values 0 - none, 1 - fast, 2 - full"),
    ("lookahead-slices", 0.0, 16.0, "Lookahead slices must between 0 and 16"),
    ("limit-refs", 0.0, 3.0, "limitReferences must be 0, 1, 2 or 3"),
    ("limit-tu", 0.0, 4.0, "Invalid limit-tu option, limit-TU must be between 0 and 4"),
    ("nr-intra", 0.0, 2000.0, "Valid noise reduction range 0 - 2000"),
    ("nr-inter", 0.0, 2000.0, "Valid noise reduction range 0 - 2000"),
    ("rskip", 0.0, 2.0, "Invalid Recursion skip mode. Valid modes 0,1,2"),
    ("chromaloc", 0.0, 5.0, "Chroma Sample Location Type Top Field must be 0-5"),
    ("merange", 0.0, 32767.0, "Search Range must be less than 32768"),
];

/// Parses `key=value:key=value`, where a backslash takes the meaning from what follows it. ffmpeg does so
/// while it reads its command line.
fn pairs(text: &str) -> Result<Vec<(String, String)>> {
    let wrong = || bad(format!("Error setting option x265-params to value {text}."));
    let mut out = Vec::new();
    let (mut key, mut word, mut escaped) = (None, String::new(), false);
    let mut rest = text.chars().chain([':']).peekable();
    while let Some(c) = rest.next() {
        match c {
            c if escaped => {
                word.push(c);
                escaped = false;
            }
            '\\' => escaped = true,
            '=' if key.is_none() => key = Some(std::mem::take(&mut word)),
            // (a name goes on to the next '=', as in ffmpeg: `deblock=1:1:sao=0` has an option `1:sao`, which is unknown)
            ':' if key.is_none() && !word.is_empty() && rest.peek().is_some() => word.push(c),
            ':' => {
                let value = std::mem::take(&mut word).trim().to_string();
                match key.take().map(|k: String| k.trim().to_string()) {
                    Some(k) if !k.is_empty() && !value.is_empty() => out.push((k, value)),
                    None if value.is_empty() => {}
                    _ => return Err(wrong()),
                }
            }
            c => word.push(c),
        }
    }
    Ok(out)
}

/// Values of x265's parameters are read like this: what does not parse is reported, and then the option
/// stays as it is (x265 takes 0).
struct Value<'a>(&'a str, &'a str);

impl Value<'_> {
    fn complain(&self) {
        warn_once(format!("[libfffh265] Invalid value for {}: {}.", self.0, self.1));
    }
    /// The number the text begins with.
    fn number(&self) -> Option<f64> {
        let v = self.1;
        if let Ok(n) = v.parse::<f64>() {
            return Some(n).filter(|n| n.is_finite());
        }
        self.complain();
        let end = v.find(|c: char| !c.is_ascii_digit() && !matches!(c, '.' | '-' | '+')).unwrap_or(v.len());
        v[..end].parse().ok()
    }
    fn set<T>(&self, to: &mut T, f: impl Fn(f64) -> T) {
        if let Some(n) = self.number() {
            *to = f(n);
        }
    }
    fn truth(&self) -> bool {
        truth(self.1).unwrap_or_else(|| {
            self.complain();
            false
        })
    }
    /// A name from a list, or its number there.
    fn name(&self, names: &[(&str, u8)]) -> Option<u8> {
        let of = |n: u8| names.iter().any(|(_, k)| *k == n).then_some(n);
        let found = names.iter().find(|(n, _)| *n == self.1).map(|(_, k)| *k);
        let found = found.or_else(|| self.1.parse().ok().and_then(of));
        if found.is_none() {
            self.complain();
        }
        found
    }
}

const PRIMARIES: [(&str, u8); 11] = [
    ("bt709", 1),
    ("unknown", 2),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("film", 8),
    ("bt2020", 9),
    ("smpte428", 10),
    ("smpte431", 11),
    ("smpte432", 12),
];
const TRANSFERS: [(&str, u8); 17] = [
    ("bt709", 1),
    ("unknown", 2),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("linear", 8),
    ("log100", 9),
    ("log316", 10),
    ("iec61966-2-4", 11),
    ("bt1361e", 12),
    ("iec61966-2-1", 13),
    ("bt2020-10", 14),
    ("bt2020-12", 15),
    ("smpte2084", 16),
    ("smpte428", 17),
    ("arib-std-b67", 18),
];
const MATRICES: [(&str, u8); 14] = [
    ("gbr", 0),
    ("bt709", 1),
    ("unknown", 2),
    ("fcc", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("ycgco", 8),
    ("bt2020nc", 9),
    ("bt2020c", 10),
    ("smpte2085", 11),
    ("chroma-derived-nc", 12),
    ("chroma-derived-c", 13),
    ("ictcp", 14),
];
const VIDEO_FORMATS: [(&str, u8); 6] =
    [("component", 0), ("pal", 1), ("ntsc", 2), ("secam", 3), ("mac", 4), ("unknown", 5)];

/// Width and height of a sample by `aspect_ratio_idc`.
const SHAPES: [(u16, u16); 16] = [
    (1, 1),
    (12, 11),
    (10, 11),
    (16, 11),
    (40, 33),
    (24, 11),
    (20, 11),
    (32, 11),
    (80, 33),
    (18, 11),
    (15, 11),
    (64, 33),
    (160, 99),
    (4, 3),
    (3, 2),
    (2, 1),
];

/// `G(x,y)B(x,y)R(x,y)WP(x,y)L(most,least)`
fn mastering(text: &str) -> Option<Mastering> {
    let mut rest = text;
    let mut pair = |name: &str| -> Option<[u32; 2]> {
        let (inner, more) = rest.strip_prefix(name)?.strip_prefix('(')?.split_once(')')?;
        rest = more;
        let (a, b) = inner.split_once(',')?;
        Some([a.trim().parse().ok()?, b.trim().parse().ok()?])
    };
    let points = [pair("G")?, pair("B")?, pair("R")?, pair("WP")?];
    let luminance = pair("L")?;
    let small = |p: [u32; 2]| Some((p[0].try_into().ok()?, p[1].try_into().ok()?));
    Some(Mastering {
        primaries: [small(points[0])?, small(points[1])?, small(points[2])?],
        white: small(points[3])?,
        max: luminance[0],
        min: luminance[1],
    })
}

/// Bits per second that a level (ten times its number) allows in the main and in the high tier.
fn level_rate(level: u32) -> Option<(f64, f64)> {
    Some(match level {
        10 => (128e3, 128e3),
        20 => (1.5e6, 1.5e6),
        21 => (3e6, 3e6),
        30 => (6e6, 6e6),
        31 => (1e7, 1e7),
        40 => (1.2e7, 3e7),
        41 => (2e7, 5e7),
        50 => (2.5e7, 1e8),
        51 => (4e7, 1.6e8),
        52 | 60 => (6e7, 2.4e8),
        61 => (1.2e8, 4.8e8),
        62 => (2.4e8, 8e8),
        _ => return None,
    })
}
/// Samples of a picture that a level allows.
fn level_size(level: u32) -> usize {
    match level {
        10 => 36864,
        20 => 122880,
        21 => 245760,
        30 => 552960,
        31 => 983040,
        40 | 41 => 2228224,
        50..=52 => 8912896,
        _ => 35651584,
    }
}

/// What the options say that cannot go straight to where it belongs.
struct Given {
    crf: Option<f32>,
    qp: Option<i32>,
    bitrate: Option<f64>,
    maxrate: f64,
    bufsize: f64,
    start: f64,
    min_keyint: Option<usize>,
    bframes: i64,
    refs: i64,
    lookahead: i64,
    ctu: u32,
    min_cu: u32,
    max_tu: u32,
    qg: Option<u32>,
    level: u32,
    high_tier: bool,
    ip: f32,
    pb: f32,
    aq_mode: u32,
    closed: bool,
    filler: bool,
}

/// The format and depth of samples, and whether there is an encoder for them.
pub(crate) fn samples(f: Option<PixelFormat>) -> Result<(u8, u32, (u32, u32))> {
    Ok(match f {
        None | Some(PixelFormat::Yuv420p) => (1, 8, (1, 1)),
        Some(PixelFormat::Yuv420p10le) => (1, 10, (1, 1)),
        Some(PixelFormat::Yuv420p12le) => (1, 12, (1, 1)),
        Some(PixelFormat::Yuv422p) => (2, 8, (1, 0)),
        Some(PixelFormat::Yuv422p10le) => (2, 10, (1, 0)),
        Some(PixelFormat::Yuv422p12le) => (2, 12, (1, 0)),
        Some(PixelFormat::Yuv444p) => (3, 8, (0, 0)),
        Some(PixelFormat::Yuv444p10le) => (3, 10, (0, 0)),
        Some(PixelFormat::Yuv444p12le) => (3, 12, (0, 0)),
        Some(PixelFormat::Gray8) => (0, 8, (0, 0)),
        Some(PixelFormat::Gray10le) => (0, 10, (0, 0)),
        Some(PixelFormat::Gray12le) => (0, 12, (0, 0)),
        Some(f) => {
            return Err(Error::unsupported(format!(
                "libfffh265: pixel format {f} is not supported (only planar YUV and gray of 8, 10 or 12 bits); \
                 add -pix_fmt yuv420p"
            )))
        }
    })
}

/// How much is tried at a preset.
pub fn effort(preset: usize) -> Effort {
    let m = Effort::MEDIUM;
    let n = preset.min(9);
    // (from `slow` on more of the same search gains next to nothing: other things are tried instead)
    let slow = n > 5;
    Effort {
        max_merge: [3, 3, 3, 3, 3, 5, 5, 5, 5, 5][n],
        merges: [2, 2, 2, 2, 2, 2, 2, 3, 4, 5][n],
        tries: [1, 1, 1, 1, 1, 1, 2, 5, 6, 8][n],
        halves: [7, 7, 6, 5, 5, 3, 3, 3, 3, 3][n],
        quarters: [7, 7, 7, 7, 7, 7, 5, 4, 4, 4][n],
        intra: match n {
            0 | 1 => [1, 1, 1, 1],
            2..=6 => m.intra,
            _ => [5, 5, 4, 3],
        },
        chroma: match n {
            0 | 1 => 1,
            2..=5 => m.chroma,
            _ => 5,
        },
        intra_quarters: n > 0,
        intra_inter: if slow { 2.0 } else { m.intra_inter },
        near: if slow { 1.3 } else { m.near },
        both: match n {
            0 | 1 => 0,
            2..=5 => m.both,
            _ => 3,
        },
        same_refs: !slow && m.same_refs,
        finer_refs: if slow { 1.3 } else { m.finer_refs },
        worth: match n {
            0 => [0.85, 0.99, 0.85, 0.7, 0.74, 0.1, 0.9, 0.2],
            1 => [0.93, 0.97, 0.9, 0.6, 0.5, 0.08, 0.8, 0.1],
            2 => [0.9, 0.95, 0.93, 0.7, 0.4, 0.05, 0.85, 0.1],
            _ => m.worth.map(|p| {
                // (the odds have to be better by so much)
                let odds = p / (1.0 - p) * [16.0, 6.0, 3.5, 2.5, 2.0, 1.0, 0.5, 0.25, 0.1, 0.0][n];
                odds / (1.0 + odds)
            }),
        },
        plain: n == 9,
        heavy: match n {
            0 => 0.5,
            1..=4 => 0.25,
            5 => m.heavy,
            _ => f64::MAX,
        },
        calm: match n {
            2 => [0.02, 0.04],
            3 => [0.015, 0.03],
            4 => [0.03, 0.06],
            5 => [0.015, 0.04],
            _ => m.calm,
        },
        means: if n < 3 { 0.0 } else { m.means },
        quarters_near: if slow { 1.5 } else { m.quarters_near },
        both_near: if slow { 1.3 } else { m.both_near },
        stripes: if n < 4 { 32 } else { 128 },
        corners: n > 2,
        ..m
    }
}

/// Everything from the options of ffmpeg and of x265.
pub fn parse(cfg: &EncoderConfig) -> Result<Asked> {
    let (width, height) = (cfg.params.width, cfg.params.height);
    if width == 0 || height == 0 {
        return Err(bad("picture size is not set".into()));
    }
    let (format, depth, shift) = samples(cfg.params.pix_fmt)?;
    let uneven = [width % (1 << shift.0) != 0, height % (1 << shift.1) != 0];
    if uneven != [false, false] {
        // (ffmpeg looks at the size first)
        if width < 16 || height < 16 {
            return Err(bad(format!("Image size is too small ({width}x{height}).")));
        }
        let side = if uneven[0] { "width" } else { "height" };
        return Err(refused(format!("Picture {side} must be an integer multiple of the specified chroma subsampling")));
    }
    if width > 8192 || height > 8192 {
        return Err(Error::unsupported(format!("libfffh265: {width}x{height} is larger than 8192x8192")));
    }
    let o = &cfg.options;
    let more = pairs(opt(o, "x265-params").unwrap_or(""))?;

    // ---- preset and tune
    let (preset, tune) = (opt(o, "preset"), opt(o, "tune"));
    let unknown = || {
        let name = |v: Option<&str>| v.unwrap_or("(null)").to_string();
        bad(format!("Error setting preset/tune {}/{}.", name(preset), name(tune)))
    };
    let number = |p: &str| p.parse::<usize>().ok().filter(|n| *n < 10);
    let level = match preset {
        None => 5,
        Some(p) => PRESETS.iter().position(|n| *n == p).or_else(|| number(p)).ok_or_else(unknown)?,
    };
    let rate = cfg.params.frame_rate;
    let tb = cfg.time_base;
    let fps = if rate.num > 0 && rate.den > 0 {
        rate.reduced()
    } else if tb.num > 0 && tb.den > 0 && (1.0..=240.0).contains(&(tb.den as f64 / tb.num as f64)) {
        Rational::new(tb.den, tb.num).reduced()
    } else {
        Rational::new(25, 1)
    };
    let mut p = Params { fps: fps.as_f64(), depth, ..Params::preset(width, height, level) };
    let effort = effort(level);
    let mut psy = [None; 2];
    let mut g = Given {
        crf: None,
        qp: None,
        bitrate: None,
        maxrate: 0.0,
        bufsize: 0.0,
        start: 0.75,
        min_keyint: None,
        bframes: p.group as i64 - 1,
        refs: p.refs as i64,
        lookahead: -1,
        ctu: if level < 2 { 32 } else { 64 },
        min_cu: if level == 0 { 16 } else { 8 },
        max_tu: 32,
        qg: None,
        level: 0,
        high_tier: true,
        ip: 1.4,
        pb: 1.3,
        aq_mode: 2,
        closed: opt(o, "flags").is_some_and(|f| f.contains("+cgop") || f == "cgop"),
        filler: false,
    };
    let mut s = Stream {
        width,
        height,
        format,
        depth,
        level: 0,
        high_tier: false,
        rate: p.fps,
        max_bits: 0.0,
        pictures: 1,
        reorder: 0,
        log2_ctb: 6,
        // (more gains nothing at any preset, and flat shapes with hard edges got several times larger)
        depth_inter: 1,
        depth_intra: 1,
        amp: effort.quarters < 7,
        sao: level > 0,
        temporal_mvp: true,
        strong_smoothing: true,
        sign_hiding: level > 0,
        transform_skip: true,
        weighted: true,
        adaptive_qp: true,
        qp_depth: 0,
        chroma_qp: [0; 2],
        deblock: true,
        lossless: false,
        sets: Vec::new(),
        ids: [0; 3],
        room: (0, 0),
        least: (0, 0),
        profile: None,
        layers: (1, true),
        deblock_offsets: (0, 0),
        vui: vui(cfg, fps),
    };
    let mut zero_latency = false;
    match tune {
        None | Some("film") if tune.is_none() => {}
        Some("psnr") => {
            (psy, p.aq) = ([Some(0.0); 2], false);
        }
        Some("ssim") => psy = [Some(0.0); 2],
        Some("grain") => {
            // (every picture as good as the next: grain that comes and goes is seen)
            (psy, s.sao) = ([Some(4.0); 2], false);
            (g.ip, g.pb, p.tree) = (1.1, 1.0, false);
            (p.aq, p.steady) = (false, [0.0; 3]);
        }
        Some("fastdecode" | "fast-decode") => (s.deblock, s.sao, p.weights) = (false, false, false),
        Some("zerolatency" | "zero-latency") => zero_latency = true,
        Some("animation") => {
            (psy, p.aq_strength, s.deblock_offsets) = ([Some(0.4); 2], 0.4, (1, 1));
            g.bframes = g.bframes.max(6);
        }
        _ => return Err(unknown()),
    }
    if zero_latency {
        (g.bframes, g.lookahead, p.tree, p.scenecut) = (0, 0, false, 0.0);
    }

    // (only ours: what is asked for stands)
    let usual = std::mem::replace(&mut g.bframes, i64::MIN);

    // ---- what ffmpeg itself understands
    g.crf = num(o, "crf")?.filter(|v| *v >= 0.0).map(|v| v as f32);
    g.qp = num(o, "qp")?.filter(|v| *v >= 0.0).map(|v| v as i32);
    g.bitrate = match opt(o, "b") {
        Some(_) => size(o, "b")?,
        None => Some(cfg.params.bit_rate as f64).filter(|b| *b > 0.0),
    };
    (g.maxrate, g.bufsize) = (size(o, "maxrate")?.unwrap_or(0.0), size(o, "bufsize")?.unwrap_or(0.0));
    if let Some(v) = size(o, "rc_init_occupancy")?.filter(|_| g.bufsize > 0.0) {
        g.start = (v / g.bufsize).min(1.0);
    }
    if let Some(v) = num(o, "g")?.filter(|v| *v >= 0.0) {
        p.keyint = v as usize;
    }
    g.min_keyint = num(o, "keyint_min")?.filter(|v| *v >= 0.0).map(|v| v as usize);
    if let Some(v) = num(o, "bf")?.filter(|v| *v >= 0.0) {
        g.bframes = v as i64;
    }
    if let Some(v) = num(o, "refs")?.filter(|v| *v >= 0.0) {
        g.refs = v as i64;
    }
    for (name, to) in [("qmin", &mut p.qmin), ("qmax", &mut p.qmax), ("qcomp", &mut p.qcomp)] {
        if let Some(v) = num(o, name)?.filter(|v| *v >= 0.0) {
            *to = v as f32;
        }
    }
    for (name, to) in [("i_qfactor", &mut g.ip), ("b_qfactor", &mut g.pb)] {
        if let Some(v) = num(o, name)?.filter(|v| *v > 0.0) {
            *to = v as f32;
        }
    }
    // (key pictures that are asked for are always IDR)
    for name in ["forced-idr", "a53cc", "udu_sei"] {
        flag(o, name)?;
    }
    let mut asked = Asked {
        annexb: !cfg.global_header,
        repeat: !cfg.global_header,
        lossless: false,
        hash: None,
        hrd: false,
        aud: false,
        mastering: None,
        light: None,
        preferred_transfer: None,
        pass: num(o, "pass")?.unwrap_or(0.0) as u8 & 3,
        stats: opt(o, "x265-stats").or(opt(o, "stats")).unwrap_or("x265_2pass.log").to_string(),
        threads: match opt(o, "threads") {
            None | Some("auto") => cfg.threads,
            Some(_) => num(o, "threads")?.unwrap_or(0.0) as usize,
        },
        params: p,
        stream: s,
        effort,
        keep_noise: tune == Some("grain"),
        psy,
    };
    if let Some(v) = opt(o, "profile") {
        profile(v, &mut asked.params, format, depth)?;
    }
    // ffmpeg hands over the mode that its own options ask for; a later one in `x265-params` counts
    if g.crf.is_some() {
        (g.qp, g.bitrate) = (None, None);
    } else if g.qp.is_some() {
        g.bitrate = None;
    }

    // ---- x265's own
    for (key, value) in &more {
        parameter(key, value, &mut asked, &mut g);
    }
    // (the last of each counts)
    for (name, least, most, what) in RANGES {
        let value = more.iter().rev().find(|(k, _)| k == name).and_then(|(_, v)| v.parse::<f64>().ok());
        if value.is_some_and(|v| !(least..=most).contains(&v)) {
            return Err(refused(what.into()));
        }
    }
    for (key, value) in &more {
        match key.as_str() {
            "sar" if value.parse::<u32>().is_ok_and(|v| v > 16 && v != 255) => {
                return Err(refused("Sample Aspect Ratio must be 0-16 or 255".into()));
            }
            "fps" if value.parse::<f64>().is_err() && !value.contains('/') => {
                return Err(refused("Frame rate numerator and denominator must be specified".into()));
            }
            _ => {}
        }
    }
    if g.bframes == i64::MIN {
        g.bframes = if g.lookahead > 3 { usual.min(g.lookahead - 1) } else { usual };
    }
    let mut asked = settle(asked, g)?;
    // (whoever asks for it wants it tried everywhere)
    asked.effort.plain &= asked.stream.transform_skip;
    beside(o, &mut asked.stream)?;
    if asked.params.reorder() == 0 || (asked.stream.room.0 > 0 && asked.stream.room.1 == 0) {
        // (ffmpeg's readers take a stream with B slices for one that reorders, and make up times of decoding)
        asked.params.past_b = false;
    }
    Ok(asked)
}

/// What a stream has to say that goes into one with another encoder's (`-c:v smart`): numbers that
/// are free there, and the same words about the buffers, the level and the colours.
fn beside(o: &Options, s: &mut Stream) -> Result<()> {
    let list = |name: &str| -> Result<Option<Vec<u32>>> {
        let Some(v) = opt(o, name) else { return Ok(None) };
        let all: Option<Vec<u32>> = v.split(':').map(|n| n.parse().ok()).collect();
        all.map(Some).ok_or_else(|| bad(format!("invalid value '{v}' for option '{name}'")))
    };
    for (i, (name, most)) in [("vps-id", 15), ("sps-id", 15), ("pps-id", 63)].into_iter().enumerate() {
        match list(name)?.as_deref() {
            None => {}
            Some([n]) if *n <= most => s.ids[i] = *n as u8,
            Some(_) => return Err(bad(format!("'{name}' goes from 0 to {most}"))),
        }
    }
    match list("buffer-room")?.as_deref() {
        None => {}
        Some([kept, late]) if (1..=16).contains(kept) && late < kept => s.room = (*kept as usize, *late as usize),
        Some(_) => return Err(bad("'buffer-room' is pictures:reorder, up to 16:15".into())),
    }
    match list("coded-size")?.as_deref() {
        None => {}
        Some([w, h]) if *w as usize <= s.width + 64 && *h as usize <= s.height + 64 => {
            s.least = (*w as usize, *h as usize);
        }
        Some(_) => return Err(bad("'coded-size' is width:height, up to 64 more than is seen".into())),
    }
    match list("temporal-room")?.as_deref() {
        None => {}
        Some([n @ 1..=7, nested]) => s.layers = (*n as u8, *nested != 0 || *n == 1),
        Some(_) => return Err(bad("'temporal-room' is layers:nested, up to 7:1".into())),
    }
    // the twelve bytes of `general_profile_space` to `general_level_idc`, without any limit that would go with them
    if let Some(all) = list("profile-tier-level")? {
        let bytes: Vec<u8> = all.iter().filter_map(|b| u8::try_from(*b).ok()).collect();
        let bytes = <[u8; 12]>::try_from(bytes).map_err(|_| bad("'profile-tier-level' is twelve bytes".into()))?;
        s.profile = Some(bytes);
    }
    // video_format:full_range[:primaries:transfer:matrix], as the VUI has them; 0: nothing is said
    match list("vui-signal")?.as_deref() {
        None => {}
        Some([0]) => (s.vui.video_format, s.vui.full_range, s.vui.colour) = (5, None, None),
        Some([f, r, rest @ ..]) if *f < 8 && matches!(rest.len(), 0 | 3) && rest.iter().all(|c| *c < 256) => {
            (s.vui.video_format, s.vui.full_range) = (*f as u8, Some(*r != 0));
            s.vui.colour = rest.first().map(|_| (rest[0] as u8, rest[1] as u8, rest[2] as u8));
        }
        Some(_) => return Err(bad("'vui-signal' is format:range or format:range:primaries:transfer:matrix".into())),
    }
    if let Some([at]) = list("vui-chroma-loc")?.as_deref() {
        s.vui.chroma_loc = Some(*at as u8).filter(|n| *n <= 5);
    }
    Ok(())
}

/// A stream is of the profile its samples need; names that do not go with them, or are none, are refused.
fn profile(name: &str, p: &mut Params, format: u8, depth: u32) -> Result<()> {
    const NAMES: &str = " main main10 main12 mainstillpicture msp main-intra main10-intra main12-intra \
        main422-10 main422-10-intra main422-12 main422-12-intra main444-8 main444-10 main444-12 \
        main444-intra main444-10-intra main444-12-intra main444-stillpicture main444-16-intra \
        main444-16-stillpicture ";
    let fits = match name {
        "main" | "main-intra" | "mainstillpicture" | "msp" => depth == 8 && format == 1,
        "main10" | "main10-intra" => depth <= 10 && format <= 1,
        _ => true,
    };
    if !NAMES.contains(&format!(" {name} ")) || !fits {
        return Err(bad(format!("Invalid or incompatible profile set: {name}.")));
    }
    if name.contains("intra") || name.contains("still") || name == "msp" {
        p.keyint = 1;
    }
    Ok(())
}

fn vui(cfg: &EncoderConfig, fps: Rational) -> Vui {
    let (o, color) = (&cfg.options, cfg.params.color);
    let mut matrix = match color.matrix {
        ColorMatrix::Unspecified => 2,
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Bt601 => 5,
        ColorMatrix::Smpte170m => 6,
        ColorMatrix::Bt2020 => 9,
    };
    if let Some(m) = opt(o, "colorspace").and_then(ColorMatrix::parse) {
        matrix = match m {
            ColorMatrix::Unspecified => matrix,
            ColorMatrix::Bt709 => 1,
            ColorMatrix::Bt601 => 5,
            ColorMatrix::Smpte170m => 6,
            ColorMatrix::Bt2020 => 9,
        };
    }
    let code = |name: &str, list: &[(&str, u8)], other: u8| {
        opt(o, name).and_then(|v| list.iter().find(|(n, _)| *n == v)).map_or(other, |(_, k)| *k)
    };
    let (primaries, transfer) =
        (code("color_primaries", &PRIMARIES, color.primaries), code("color_trc", &TRANSFERS, color.transfer));
    let range = opt(o, "color_range").and_then(ColorRange::parse).unwrap_or(color.range);
    let sar = cfg.params.sar;
    let shape = |r: Rational| Some((u16::try_from(r.num).ok()?, u16::try_from(r.den).ok()?));
    Vui {
        sar: Some(sar).filter(|s| s.num > 0 && s.den > 0).and_then(|s| shape(s.reduced())),
        video_format: 5,
        full_range: match range {
            ColorRange::Full => Some(true),
            ColorRange::Limited => Some(false),
            ColorRange::Unspecified => None,
        },
        colour: [primaries, transfer, matrix].iter().any(|c| *c != 2).then_some((primaries, transfer, matrix)),
        chroma_loc: None,
        timing: u32::try_from(fps.den).ok().zip(u32::try_from(fps.num).ok()),
        fields: None,
        hrd: None,
    }
}

/// One of `-x265-params`.
fn parameter(key: &str, value: &str, a: &mut Asked, g: &mut Given) {
    let v = Value(key, value);
    let (p, s, e) = (&mut a.params, &mut a.stream, &mut a.effort);
    // `no-name` is the opposite of `name`
    let (key, on) = match key.strip_prefix("no-") {
        Some(k) if !v.truth() => (k, Some(true)),
        Some(k) => (k, Some(false)),
        None => (key, None),
    };
    let truth = || on.unwrap_or_else(|| v.truth());
    let colour = |s: &mut Stream, list: &[(&str, u8)], f: fn(&mut (u8, u8, u8)) -> &mut u8| {
        if let Some(n) = v.name(list) {
            let mut c = s.vui.colour.unwrap_or((2, 2, 2));
            *f(&mut c) = n;
            s.vui.colour = (c != (2, 2, 2)).then_some(c);
        }
    };
    match key {
        "crf" => {
            v.set(&mut g.crf, |n| Some(n as f32));
            (g.qp, g.bitrate) = (None, None);
        }
        "qp" => {
            v.set(&mut g.qp, |n| Some(n as i32));
            (g.crf, g.bitrate) = (None, None);
        }
        "bitrate" => {
            v.set(&mut g.bitrate, |n| Some(n * 1000.0));
            (g.crf, g.qp) = (None, None);
        }
        "vbv-maxrate" => {
            v.set(&mut g.maxrate, |n| n * 1000.0);
            g.start = 0.9;
        }
        "vbv-bufsize" => {
            v.set(&mut g.bufsize, |n| n * 1000.0);
            g.start = 0.9;
        }
        // (kbit, or a part of the buffer)
        "vbv-init" => v.set(&mut g.start, |n| n),
        "strict-cbr" => g.filler = truth(),
        "qcomp" => v.set(&mut p.qcomp, |n| n as f32),
        "ipratio" => v.set(&mut g.ip, |n| n as f32),
        "pbratio" => v.set(&mut g.pb, |n| n as f32),
        "qpmin" => v.set(&mut p.qmin, |n| n as f32),
        "qpmax" => v.set(&mut p.qmax, |n| n as f32),
        "keyint" => v.set(&mut p.keyint, |n| if n < 0.0 { usize::MAX >> 2 } else { n as usize }),
        "min-keyint" => v.set(&mut g.min_keyint, |n| (n > 0.0).then_some(n as usize)),
        "scenecut" if on == Some(false) => p.scenecut = 0.0,
        "scenecut" => match truth_word(value) {
            Some(false) => p.scenecut = 0.0,
            Some(true) => {}
            None => v.set(&mut p.scenecut, |n| n as f32),
        },
        "open-gop" => g.closed = !truth(),
        "bframes" => v.set(&mut g.bframes, |n| n as i64),
        "b-adapt" if value == "0" => p.adapt = false,
        "b-pyramid" if on == Some(false) || value == "0" => p.pyramid = false,
        "ref" => v.set(&mut g.refs, |n| n as i64),
        "rc-lookahead" => v.set(&mut g.lookahead, |n| n as i64),
        "aq-mode" => v.set(&mut g.aq_mode, |n| n.clamp(0.0, 100.0) as u32),
        "aq-strength" => v.set(&mut p.aq_strength, |n| n as f32),
        "cutree" => p.tree = truth(),
        "mcstf" => p.steady = if truth() { [1.0, 0.0, 0.0] } else { [0.0; 3] },
        "qg-size" => v.set(&mut g.qg, |n| Some(n as u32)),
        "cbqpoffs" => v.set(&mut s.chroma_qp[0], |n| n as i8),
        "crqpoffs" => v.set(&mut s.chroma_qp[1], |n| n as i8),
        "weightp" => (p.weights, s.weighted) = (truth(), truth()),
        "psy-rd" if on == Some(false) => a.psy[0] = Some(0.0),
        "psy-rd" => v.set(&mut a.psy[0], |n| Some(n as f32)),
        "psy-rdoq" => v.set(&mut a.psy[1], |n| Some(n as f32)),
        "ctu" => v.set(&mut g.ctu, |n| n as u32),
        "min-cu-size" => v.set(&mut g.min_cu, |n| n as u32),
        "max-tu-size" => {
            v.set(&mut g.max_tu, |n| n as u32);
            if g.max_tu < 32.min(g.ctu) {
                warn_once("[libfffh265] x265 parameter 'max-tu-size' has no effect with this encoder.".into());
            }
        }
        "tu-intra-depth" => v.set(&mut s.depth_intra, |n| n as u32),
        "tu-inter-depth" => v.set(&mut s.depth_inter, |n| n as u32),
        "rect" => e.halves = if truth() { 3 } else { 7 },
        "amp" => e.quarters = if truth() { 4 } else { 7 },
        "merange" => v.set(&mut e.range, |n| n.clamp(4.0, 1024.0) as i32),
        "max-merge" => v.set(&mut e.max_merge, |n| n.max(0.0) as usize),
        "lossless" => a.lossless = truth(),
        "hash" => v.set(&mut a.hash, |n| match n as i32 {
            1 => Some(hash::Kind::Md5),
            2 => Some(hash::Kind::Crc),
            3 => Some(hash::Kind::Sum),
            _ => None,
        }),
        "hrd" => a.hrd = truth(),
        "interlace" | "interlaceMode" => match value {
            "tff" | "1" => s.vui.fields = Some(true),
            "bff" | "2" => s.vui.fields = Some(false),
            "prog" | "0" | "false" => s.vui.fields = None,
            _ => v.complain(),
        },
        "temporal-mvp" => s.temporal_mvp = truth(),
        "strong-intra-smoothing" => s.strong_smoothing = truth(),
        "signhide" => s.sign_hiding = truth(),
        "tskip" => (s.transform_skip, e.plain) = (truth(), truth()),
        "sao" => s.sao = truth(),
        "deblock" if on == Some(false) => s.deblock = false,
        "deblock" => {
            // tC, beta; one number for both; or on and off
            let mut n = value.split([',', ':']).map(|n| n.trim().parse::<i32>());
            match (n.next(), n.next(), n.next()) {
                (Some(Ok(tc)), Some(Ok(beta)), None) => s.deblock_offsets = (beta as i8, tc as i8),
                (Some(Ok(both)), None, None) => s.deblock_offsets = (both as i8, both as i8),
                _ => match truth_word(value) {
                    Some(on) => s.deblock = on,
                    None => v.complain(),
                },
            }
        }
        "aud" => a.aud = truth(),
        "repeat-headers" => a.repeat = truth(),
        "annexb" => a.annexb = truth(),
        "level" | "level-idc" => {
            // (4.1 or 41)
            v.set(&mut g.level, |n| if value.contains('.') { (n * 10.0).round() as u32 } else { n as u32 });
            if g.level < 10 {
                g.level *= 10;
            }
        }
        "high-tier" => g.high_tier = truth(),
        "fps" => {
            let of = |t: &str| {
                let (n, d) = t.split_once('/').unwrap_or((t, "1"));
                let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
                Some(n / d).filter(|f| f.is_finite() && *f > 0.0)
            };
            match of(value) {
                Some(f) => (p.fps, s.rate) = (f, f),
                None => v.complain(),
            }
        }
        "pass" => v.set(&mut a.pass, |n| match n as i32 {
            1 => 1,
            2 => 2,
            // (x265 reads and writes with both)
            3 | 4 => 3,
            _ => 0,
        }),
        "stats" => a.stats = value.to_string(),
        "range" => match value {
            "full" => s.vui.full_range = Some(true),
            "limited" => s.vui.full_range = Some(false),
            _ => v.complain(),
        },
        "colorprim" => colour(s, &PRIMARIES, |c| &mut c.0),
        "transfer" => colour(s, &TRANSFERS, |c| &mut c.1),
        "colormatrix" => colour(s, &MATRICES, |c| &mut c.2),
        "chromaloc" => v.set(&mut s.vui.chroma_loc, |n| (0.0..=5.0).contains(&n).then_some(n as u8)),
        "videoformat" => {
            if let Some(n) = v.name(&VIDEO_FORMATS) {
                s.vui.video_format = n;
            }
        }
        "sar" => match value.split_once(':').map(|(a, b)| (a.parse(), b.parse())) {
            Some((Ok(a), Ok(b))) if a > 0 && b > 0 => s.vui.sar = Some((a, b)),
            _ => match value.parse::<usize>() {
                Ok(n) if (1..=16).contains(&n) => s.vui.sar = Some(SHAPES[n - 1]),
                _ => v.complain(),
            },
        },
        // (what it says is in the two after it)
        "hdr10" | "hdr" => {}
        "max-cll" => {
            let parse = |t: &str| t.trim().parse::<u16>().ok();
            match value.split_once(',').map(|(a, b)| (parse(a), parse(b))) {
                Some((Some(a_), Some(b))) => a.light = Some((a_, b)),
                _ => {
                    v.complain();
                    a.light = parse(value).map(|n| (n, 0));
                }
            }
        }
        "master-display" => {
            a.mastering = mastering(value);
            if a.mastering.is_none() {
                warn_once("[libfffh265] unable to parse mastering display color volume info".into());
            }
        }
        "atc-sei" => v.set(&mut a.preferred_transfer, |n| (0.0..=255.0).contains(&n).then_some(n as u8)),
        "input-res" | "b-adapt" | "b-pyramid" => {}
        k if NO_EFFECT.contains(&format!(" {k} ")) => {
            // (names of a way to work, not of what comes out, are passed over)
            const QUIET: &str = " log-level log pools frame-threads wpp asm info pmode pme copy-pic lookahead-slices \
                lookahead-threads high-tier psnr ssim csv total-frames uhd-bd vui-timing-info vui-hrd-info ";
            let off = matches!(value, "0" | "false" | "none" | "-1" | "auto") || on.is_some();
            if !off && !QUIET.contains(&format!(" {k} ")) {
                warn_once(format!("[libfffh265] x265 parameter '{k}' has no effect with this encoder."));
            }
        }
        _ => warn_once(format!("[libfffh265] Unknown option: {}.", v.0)),
    }
}

/// Only what is a word, as numbers mean something else.
fn truth_word(v: &str) -> Option<bool> {
    truth(v).filter(|_| v.parse::<f64>().is_err())
}

/// The quantiser whose lambda goes with the bits of differences that are not transformed.
const LOSSLESS_QP: i32 = 10;

/// Checks what x265 checks when it is opened, and puts the rest where it belongs.
fn settle(mut a: Asked, mut g: Given) -> Result<Asked> {
    let (p, s, psy) = (&mut a.params, &mut a.stream, a.psy);
    let must = |ok: bool, what: &str| if ok { Ok(()) } else { Err(refused(what.into())) };
    let most_bits = -6.0 * (s.depth as f32 - 8.0);

    must(matches!(g.ctu, 16 | 32 | 64), "max cu size must be 16, 32, or 64")?;
    must(
        matches!(g.min_cu, 8 | 16 | 32) && g.min_cu <= g.ctu,
        "min cu size must be 8, 16 or 32, and no larger than ctu",
    )?;
    must(matches!(g.max_tu, 4 | 8 | 16 | 32), "max tu size must be 4, 8, 16, or 32")?;
    must((1..=4).contains(&s.depth_intra), "tu-intra-depth must be between 1 and 4")?;
    must((1..=4).contains(&s.depth_inter), "tu-inter-depth must be between 1 and 4")?;
    must((0..=16).contains(&g.bframes), "max consecutive bframe count must be between 0 and 16")?;
    must(g.refs >= 1, "maxNumReferences must be 1 or greater.")?;
    must(g.refs <= 16, "maxNumReferences must be 16 or smaller.")?;
    must((0.0..=69.0).contains(&p.qmax), "qpmax exceeds supported range (0 to 69)")?;
    must(g.lookahead < 256, "Lookahead depth must be less than 256")?;
    must(
        g.lookahead < 0 || g.bframes == 0 || p.keyint <= 1 || g.lookahead > g.bframes,
        "Lookahead depth must be greater than the max consecutive bframe count",
    )?;
    must(g.aq_mode <= 4, "Aq-Mode is out of range")?;
    must((0.0..=3.0).contains(&p.aq_strength), "Aq-Strength is out of range")?;
    must((0.5..=1.0).contains(&p.qcomp), "qCompress must be between 0.5 and 1.0")?;
    must(psy[0].is_none_or(|v| (0.0..=5.0).contains(&v)), "Psy-rd strength must be between 0 and 5.0")?;
    must(psy[1].is_none_or(|v| (0.0..=50.0).contains(&v)), "Psy-rdoq strength must be between 0 and 50.0")?;
    must((1..=5).contains(&a.effort.max_merge), "MaxNumMergeCand must be between 1 and 5.")?;
    must(p.scenecut >= 0.0, "scenecutThreshold must be greater than 0")?;
    for (c, v) in [("Cb", s.chroma_qp[0]), ("Cr", s.chroma_qp[1])] {
        must((-12..=12).contains(&v), &format!("Chroma {c} QP Offset must be between -12 and 12"))?;
    }
    let (beta, tc) = s.deblock_offsets;
    must((-6..=6).contains(&tc), "deblocking filter tC offset must be in the range of -6 to +6")?;
    must((-6..=6).contains(&beta), "deblocking filter Beta offset must be in the range of -6 to +6")?;
    if let Some(q) = g.crf {
        must((most_bits..=51.0).contains(&q), "Valid quality based range: -qpBDOffsetY to 51")?;
    }
    if let Some(q) = g.qp {
        must((most_bits as i32..=51).contains(&q), "QP exceeds supported range (-QpBDOffsety to 51)")?;
    }

    // ---- level
    if g.level > 0 {
        let Some((main, high)) = level_rate(g.level) else {
            return Err(refused(format!("specified level {} does not exist", g.level)));
        };
        let (cw, ch) = s.coded();
        let most = level_size(g.level);
        must(
            cw * ch <= most && cw.max(ch).pow(2) <= 8 * most,
            "picture dimensions are out of range for specified level",
        )?;
        (s.level, s.high_tier) = ((g.level * 3) as u8, g.high_tier && g.level >= 40);
        let limit = if s.high_tier { high } else { main };
        // (as x265: without a buffer nothing would hold it to the level)
        g.maxrate = if g.maxrate > 0.0 { g.maxrate.min(limit) } else { limit };
        g.bufsize = if g.bufsize > 0.0 { g.bufsize.min(limit) } else { limit };
    }

    // ---- rate
    p.rate = match (g.crf, g.qp, g.bitrate) {
        (Some(q), ..) => Rate::Crf(q),
        (_, Some(q), _) => Rate::Qp(q),
        (_, _, Some(b)) if b > 0.0 => Rate::Average(b),
        _ => Rate::Crf(28.0),
    };
    let constant = matches!(p.rate, Rate::Qp(_));
    if g.maxrate > 0.0 && g.bufsize > 0.0 && !constant {
        // (kbit, or a part)
        let start = if g.start > 1.0 { g.start * 1000.0 / g.bufsize } else { g.start };
        if let Rate::Average(b) = &mut p.rate {
            *b = b.min(g.maxrate);
        }
        p.buffer = Some(Buffer { size: g.bufsize, rate: g.maxrate, start: start.clamp(0.0, 1.0) });
        s.max_bits = g.maxrate;
    } else if g.maxrate > 0.0 && !constant {
        warn_once("[libfffh265] VBV maxrate specified, but no bufsize, ignored".into());
    } else if g.bufsize > 0.0 && !constant {
        warn_once("[libfffh265] VBV bufsize set but maxrate unspecified, ignored".into());
    }
    p.filler = g.filler && p.buffer.is_some();
    if constant {
        (p.aq, p.tree) = (false, false);
    }
    p.aq &= g.aq_mode > 0 && p.aq_strength > 0.0;
    if a.pass & 2 != 0 {
        must(matches!(p.rate, Rate::Average(_)) || a.pass & 1 != 0, "Constant rate-factor is incompatible with 2pass")?;
    }
    (p.qmin, p.qmax) = (p.qmin.max(most_bits).min(51.0), p.qmax.min(69.0));
    p.qmax = p.qmax.max(p.qmin);
    // (ours are tuned for the defaults of 1.4 and 1.3; others move them)
    let step = |ratio: f32, usual: f32| 6.0 * crate::fmath::log2((ratio / usual).clamp(0.01, 100.0) as f64) as f32;
    p.intra_qp -= step(g.ip, 1.4);
    let pb = step(g.pb, 1.3);
    p.layer_qp.iter_mut().for_each(|q| *q = (*q + pb).max(0.0));

    // ---- groups of pictures
    if p.keyint <= 1 {
        (p.keyint, g.bframes, g.lookahead, p.tree, p.scenecut, g.refs) = (1, 0, 0, false, 0.0, 1);
    }
    p.group = (g.bframes as usize + 1).min(16);
    p.open_gop = !g.closed;
    p.min_keyint = g.min_keyint.unwrap_or(if p.keyint > 250 { 25 } else { p.keyint / 10 }).clamp(1, p.keyint);
    if g.lookahead >= 0 {
        p.lookahead = g.lookahead as usize;
    }
    if p.lookahead == 0 {
        p.tree = false;
    }
    p.behind = (p.lookahead / 4).min(8);
    let asked_for = g.refs as usize > p.refs;
    // (with the picture that is coded there are 16; x265 takes one less only without loss, where no level counts)
    p.refs = (g.refs as usize).min(if a.lossless { 15 } else { 16 });
    p.pictures = pictures(s.coded(), g.level, p, asked_for);
    must(p.pictures > p.refs, "the level does not allow as many reference pictures")?;
    (s.pictures, s.reorder) = (p.pictures, p.reorder());

    // ---- blocks
    s.log2_ctb = g.ctu.ilog2();
    p.ctb = g.ctu as usize;
    // (`min-cu-size` and `max-tu-size` only spare x265 work)
    a.effort.merges = a.effort.merges.min(a.effort.max_merge);
    s.amp &= a.effort.quarters < 7;
    if a.lossless {
        // the quantiser only weighs the length of motion against errors of prediction; nothing else may
        // change a sample
        (p.rate, p.buffer, p.filler) = (Rate::Qp(LOSSLESS_QP), None, false);
        (p.aq, p.tree, p.steady) = (false, false, [0.0; 3]);
        (s.lossless, s.deblock, s.sao, s.sign_hiding, s.transform_skip) = (true, false, false, false, false);
        s.max_bits = 0.0;
        // (when something is worth a try was learned from coding with loss)
        a.effort.worth = [-1.0; crate::guess::KINDS];
        (a.effort.near, a.effort.intra_inter) = (1.3, f64::MAX);
        (a.effort.heavy, a.effort.quarters_near) = (f64::MAX, 9.0);
    }
    if let Some(b) = p.buffer.filter(|_| a.hrd && s.vui.timing.is_some()) {
        s.vui.hrd = Some(Hrd::new(b.rate, b.size));
    } else if a.hrd {
        warn_once("[libfffh265] hrd needs vbv-bufsize and vbv-maxrate, ignored".into());
    }
    // (areas with a quantiser of their own: our default is finer than x265's)
    let area = g.qg.unwrap_or(16).clamp(8, g.ctu).ilog2();
    (s.adaptive_qp, s.qp_depth) = (p.aq || p.tree || p.buffer.is_some(), s.log2_ctb - area);
    s.weighted &= p.weights;
    Ok(a)
}

/// How many pictures decoders hold: what references and the pyramid need, as far as the level allows; without
/// one, as far as the lowest for the size does, unless `more` references were asked for than are usual.
fn pictures((w, h): (usize, usize), level: u32, p: &Params, more: bool) -> usize {
    let size = w * h;
    let most = [10u32, 20, 21, 30, 31, 40, 50, 60]
        .into_iter()
        .filter(|l| level == 0 || *l == level - level % 10 || *l == level)
        .map(level_size)
        .find(|m| size <= *m && w.max(h).pow(2) <= 8 * *m)
        .unwrap_or(usize::MAX);
    let allowed = match size {
        _ if more && level == 0 => 16,
        s if s <= most / 4 => 16,
        s if s <= most / 2 => 12,
        s if s <= most / 4 * 3 => 8,
        _ => 6,
    };
    // the anchors, the pictures of the pyramid that are referred to, and the one that is coded
    (p.refs + p.reorder().max(1)).max(if p.group > 1 { 4 } else { 2 }).min(allowed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::{CodecId, CodecParameters};

    fn config(options: &[(&str, &str)]) -> EncoderConfig {
        let mut c = CodecParameters::video(CodecId::Hevc, 640, 360, PixelFormat::Yuv420p);
        c.frame_rate = Rational::new(25, 1);
        let mut cfg = EncoderConfig::new(c, Rational::new(1, 25));
        for (k, v) in options {
            cfg.options.set(*k, *v);
        }
        cfg
    }
    fn ask(options: &[(&str, &str)]) -> Result<Asked> {
        parse(&config(options))
    }
    fn x265(text: &str) -> Result<Asked> {
        ask(&[("x265-params", text)])
    }

    #[test]
    fn rates() {
        let rate = |o: &[(&str, &str)]| ask(o).unwrap().params.rate;
        assert_eq!(rate(&[]), Rate::Crf(28.0));
        assert_eq!(rate(&[("crf", "20.5"), ("b", "1M")]), Rate::Crf(20.5));
        assert_eq!(rate(&[("crf", "-1")]), Rate::Crf(28.0));
        assert_eq!(rate(&[("qp", "20")]), Rate::Qp(20));
        assert_eq!(rate(&[("qp", "20"), ("crf", "30")]), Rate::Crf(30.0));
        assert_eq!(rate(&[("b", "500k")]), Rate::Average(5e5));
        assert_eq!(rate(&[("crf", "20"), ("x265-params", "bitrate=400")]), Rate::Average(4e5));
        assert_eq!(rate(&[("x265-params", "crf=18:crf=22")]), Rate::Crf(22.0));
        let b = ask(&[("maxrate", "600k"), ("bufsize", "1M")]).unwrap().params.buffer.unwrap();
        assert_eq!((b.size, b.rate, b.start), (1e6, 6e5, 0.75));
        let b = x265("vbv-init=500:vbv-maxrate=600:vbv-bufsize=1000:vbv-init=500").unwrap().params.buffer.unwrap();
        assert_eq!((b.size, b.rate, b.start), (1e6, 6e5, 0.5));
        assert!(ask(&[("maxrate", "600k")]).unwrap().params.buffer.is_none());
        let a = x265("level-idc=4.1").unwrap();
        assert_eq!((a.params.buffer.unwrap().rate, a.stream.level, a.stream.high_tier), (5e7, 123, true));
    }

    #[test]
    fn errors_as_ffmpeg() {
        // 234: what ffmpeg itself refuses
        for (k, v) in [
            ("preset", "bad"),
            ("preset", "10"),
            ("tune", "film"),
            ("tune", "ssim,psnr"),
            ("profile", "high"),
            ("profile", "1"),
            ("x265-params", "crf"),
            ("x265-params", "crf="),
            ("x265-params", "deblock=-2:-2"),
            ("x265-params", "sar=4:3"),
        ] {
            assert!(matches!(ask(&[(k, v)]), Err(Error::InvalidArgument(_))), "{k} {v}");
        }
        // 183: what x265 does
        for v in "crf=52 qp=52 bframes=17 bframes=-1 ref=17 ref=0 rc-lookahead=300 rc-lookahead=2 aq-mode=5 \
            aq-strength=4 psy-rd=6 qcomp=1.5 cbqpoffs=13 ctu=8 ctu=48 max-merge=7 deblock=7,7 level-idc=1 \
            level-idc=9.9 scenecut=-1 pass=2"
            .split_whitespace()
        {
            assert!(matches!(x265(v), Err(Error::InvalidData(_))), "{v}");
        }
        for v in "nonsense=1 crf=abc CRF=20 me=bad sao=abc master-display=bad max-cll=1000 colorprim=bad range=pc \
            hrd=1 zones=bad"
            .split_whitespace()
        {
            assert!(x265(v).is_ok(), "{v}");
        }
        assert!(ask(&[("preset", "5"), ("tune", "grain"), ("profile", "main")]).is_ok());
        // a name goes as far as the next '=', whatever is in it; only the last one needs a value
        let odd = x265("deblock=1:1:sao=0").unwrap().stream;
        assert!(odd.sao && odd.deblock_offsets == (1, 1), "{:?}", odd.deblock_offsets);
    }

    #[test]
    fn groups_of_pictures() {
        let p = |t: &str| x265(t).unwrap().params;
        assert_eq!((p("keyint=30").keyint, p("keyint=30").min_keyint), (30, 3));
        assert_eq!((p("bframes=0").group, p("bframes=3").group, p("bframes=16").group), (1, 4, 16));
        // our own number of B pictures gives way to a short lookahead, one that is asked for does not
        let fast = |v: &str| ask(&[("preset", "superfast"), ("x265-params", v)]);
        assert_eq!(fast("rc-lookahead=5").unwrap().params.group, 5);
        assert!(matches!(fast("rc-lookahead=5:bframes=5"), Err(Error::InvalidData(_))));
        let i = p("keyint=1");
        assert_eq!((i.keyint, i.group, i.tree, i.lookahead), (1, 1, false, 0));
        assert!(p("open-gop=1").open_gop && !p("no-open-gop=1").open_gop && !p("open-gop=0").open_gop);
        assert!(!ask(&[("flags", "+cgop")]).unwrap().params.open_gop);
        assert_eq!((p("no-scenecut=1").scenecut, p("scenecut=60").scenecut), (0.0, 60.0));
        assert!(p("keyint=-1").keyint > 1 << 40);
        let z = ask(&[("tune", "zerolatency")]).unwrap().params;
        assert_eq!((z.group, z.lookahead, z.reorder()), (1, 0, 0));
        // (real P slices, or ffmpeg makes up times of decoding for MPEG-TS)
        assert!(!z.past_b);
        assert_eq!((p("ref=16:lossless=1").refs, p("ref=16:lossless=1").pictures), (15, 16));
        assert!(matches!(x265("ref=16"), Err(Error::InvalidData(_))));
        // what decoders must hold follows the references, as far as the level goes
        assert!(p("ref=5").pictures >= 7 && p("ref=1").pictures < p("ref=3").pictures);
    }

    #[test]
    fn what_the_stream_says() {
        let s = |t: &str| x265(t).unwrap().stream;
        let v =
            s("colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:chromaloc=2:videoformat=pal").vui;
        assert_eq!((v.colour, v.full_range, v.chroma_loc, v.video_format), (Some((9, 16, 9)), Some(false), Some(2), 1));
        assert_eq!(s(r"sar=4\:3").vui.sar, Some((4, 3)));
        assert_eq!(s("sar=14").vui.sar, Some((4, 3)));
        assert_eq!(s("deblock=1,-2").deblock_offsets, (-2, 1));
        assert_eq!((s("deblock=1").deblock_offsets, s("no-deblock=1").deblock), ((1, 1), false));
        assert_eq!((s("ctu=32:qg-size=32").log2_ctb, s("ctu=32:qg-size=32").qp_depth), (5, 0));
        let a = x265(
            "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400",
        )
        .unwrap();
        let m = a.mastering.unwrap();
        assert_eq!((m.primaries[0], m.white, m.max, m.min), ((13250, 34500), (15635, 16450), 10000000, 1));
        assert_eq!(a.light, Some((1000, 400)));
        assert!(ask(&[]).unwrap().annexb);
    }
}
