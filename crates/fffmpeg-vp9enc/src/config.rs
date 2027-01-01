//! The options of the encoder: the names and the meaning they have with ffmpeg's `libvpx-vp9`.
use crate::engine::{step_of, Config, RateControl, Tune};
use crate::search::Effort;
use fffmpeg_core::pixfmt::{ColorMatrix, ColorRange};
use fffmpeg_core::{EncoderConfig, Error, Options, PixelFormat, Rational, Result};
use fffmpeg_vp9::header::tile_cols_range;

fn bad(what: String) -> Error {
    Error::arg(format!("libfffvp9: {what}"))
}

fn opt<'a>(o: &'a Options, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|n| o.get(n)).map(str::trim).filter(|v| !v.is_empty())
}

/// A number, which must be in a range; ffmpeg's -1 stands for not given.
fn num(o: &Options, names: &[&str], range: std::ops::RangeInclusive<f64>) -> Result<Option<f64>> {
    let Some(v) = opt(o, names) else { return Ok(None) };
    let n: f64 = v.parse().map_err(|_| bad(format!("invalid value '{v}' for option '{}'", names[0])))?;
    if n == -1.0 && !range.contains(&n) {
        return Ok(None);
    }
    if !range.contains(&n) {
        return Err(out_of_range(names[0], v, *range.start(), *range.end()));
    }
    Ok(Some(n))
}

/// (The command line gives this an exit status of its own.)
fn out_of_range(name: &str, v: &str, least: f64, most: f64) -> Error {
    bad(format!("value {v} for option '{name}' is out of range [{least} - {most}]"))
}

const INT: f64 = i32::MAX as f64;

/// Names that stand for numbers.
const WORDS: [(&str, &str); 12] = [
    ("tune", "psnr"),
    ("tune", "ssim"),
    ("arnr-type", "backward"),
    ("arnr-type", "forward"),
    ("arnr-type", "centered"),
    ("aq-mode", "none"),
    ("aq-mode", "variance"),
    ("aq-mode", "complexity"),
    ("aq-mode", "cyclic"),
    ("aq-mode", "equator360"),
    ("tune-content", "screen"),
    ("tune-content", "film"),
];

/// What ffmpeg accepts for numbers, also of options that have no effect here.
const RANGES: [(&str, f64, f64); 33] = [
    ("lag-in-frames", -1.0, INT),
    ("rc_lookahead", 0.0, 25.0),
    ("arnr-maxframes", -1.0, INT),
    ("arnr-strength", -1.0, INT),
    ("arnr-type", -1.0, INT),
    ("arnr_max_frames", 0.0, 15.0),
    ("arnr_strength", 0.0, 6.0),
    ("arnr_type", 1.0, 3.0),
    ("tune", -1.0, INT),
    ("max-intra-rate", -1.0, INT),
    ("crf", -1.0, 63.0),
    ("static-thresh", 0.0, INT),
    ("noise-sensitivity", 0.0, 4.0),
    ("undershoot-pct", -1.0, 100.0),
    ("overshoot-pct", -1.0, 1000.0),
    ("auto-alt-ref", -1.0, 6.0),
    ("cpu-used", -8.0, 8.0),
    ("speed", -16.0, 16.0),
    ("lossless", -1.0, 1.0),
    ("tile-columns", -1.0, 6.0),
    ("tile-rows", -1.0, 2.0),
    ("aq-mode", -1.0, 4.0),
    ("level", -1.0, 6.2),
    ("tune-content", -1.0, 2.0),
    ("corpus-complexity", -1.0, 10000.0),
    ("min-gf-interval", -1.0, INT),
    ("sharpness", -1.0, 7.0),
    ("qmin", -1.0, 69.0),
    ("qmax", -1.0, 1024.0),
    ("b", 0.0, i64::MAX as f64),
    ("maxrate", 0.0, INT),
    ("threads", 0.0, INT),
    ("slices", 0.0, INT),
];

fn flag(o: &Options, names: &[&str]) -> Result<Option<bool>> {
    Ok(match opt(o, names).map(str::to_ascii_lowercase).as_deref() {
        None | Some("-1" | "auto") => None,
        Some("1" | "true" | "yes" | "on" | "y") => Some(true),
        Some("0" | "false" | "no" | "off" | "n") => Some(false),
        Some(v) => return Err(bad(format!("invalid value '{v}' for option '{}'", names[0]))),
    })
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

/// Options of libvpx for what this encoder does not have, with the values that ask for nothing.
const NO_EFFECT: [(&str, &[&str]); 30] = [
    ("arnr-maxframes", &[]),
    ("arnr-strength", &[]),
    ("arnr-type", &[]),
    ("arnr_max_frames", &[]),
    ("arnr_strength", &[]),
    ("arnr_type", &[]),
    ("tune", &["psnr"]),
    ("max-intra-rate", &["0"]),
    ("static-thresh", &["0"]),
    ("drop-threshold", &["0"]),
    ("noise-sensitivity", &["0"]),
    ("undershoot-pct", &[]),
    ("overshoot-pct", &[]),
    ("ts-parameters", &[]),
    ("frame-parallel", &["0", "false"]),
    ("aq-mode", &["0", "none"]),
    ("level", &[]),
    ("tune-content", &["0", "default"]),
    ("corpus-complexity", &["0"]),
    ("enable-tpl", &[]),
    ("min-gf-interval", &["0"]),
    ("vp8flags", &["0"]),
    ("qmin", &["0"]),
    ("qmax", &["63"]),
    ("maxrate", &["0"]),
    ("minrate", &["0"]),
    ("bufsize", &["0"]),
    ("rc_init_occupancy", &["0"]),
    ("slices", &["0"]),
    ("skip_threshold", &["0"]),
];

/// What the caller asked for beyond [`Config`].
pub struct Asked {
    pub config: Config,
    pub alpha: bool,
    /// 1 or 2, with the name of the file between the passes.
    pub pass: Option<(u8, String)>,
}

/// The threads to use when the caller does not say.
fn auto_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)
}

pub fn parse(cfg: &EncoderConfig) -> Result<Asked> {
    let (width, height) = (cfg.params.width, cfg.params.height);
    if width == 0 || height == 0 {
        return Err(bad("picture size is not set".into()));
    }
    if width > 16384 || height > 16384 {
        return Err(Error::unsupported(format!("libfffvp9: {width}x{height} is larger than 16384x16384")));
    }
    let (bit_depth, alpha) = match cfg.params.pix_fmt {
        None | Some(PixelFormat::Yuv420p) => (8, false),
        Some(PixelFormat::Yuva420p) => (8, true),
        Some(PixelFormat::Yuv420p10le) => (10, false),
        Some(f) => {
            return Err(Error::unsupported(format!(
                "libfffvp9: pixel format {f} is not supported (only yuv420p, yuva420p and yuv420p10le); add -pix_fmt yuv420p"
            )))
        }
    };
    let o = &cfg.options;
    for (name, least, most) in RANGES {
        let Some(v) = opt(o, &[name]) else { continue };
        match v.parse::<f64>() {
            Ok(n) if !(least..=most).contains(&n) => return Err(out_of_range(name, v, least, most)),
            // (beyond what libvpx takes, though not ffmpeg)
            Ok(n) if name.starts_with("qm") && n > 63.0 => {
                return Err(bad(format!("{v} for option '{name}' is more than 63")));
            }
            Err(_) if v.starts_with(|c: char| c.is_ascii_alphabetic()) && !WORDS.contains(&(name, v)) => {
                if !["auto", "default", "min", "max"].contains(&v) {
                    return Err(bad(format!("invalid value '{v}' for option '{name}'")));
                }
            }
            _ => {}
        }
    }
    for name in ["bufsize", "rc_init_occupancy"] {
        if opt(o, &[name]).is_some_and(|v| v.starts_with('-')) {
            return Err(bad(format!("negative value for option '{name}'")));
        }
    }
    for name in ["frame-parallel", "enable-tpl"] {
        flag(o, &[name])?;
    }
    for (name, nothing) in NO_EFFECT {
        if opt(o, &[name]).is_some_and(|v| v != "-1" && v != "auto" && !nothing.contains(&v)) {
            warn_once(format!("[libfffvp9] Option '{name}' has no effect with this encoder."));
        }
    }

    // ---- how much time to spend
    let mut deadline = opt(o, &["deadline", "quality"]).unwrap_or("good").to_ascii_lowercase();
    if let Ok(us) = deadline.parse::<i64>() {
        // as libvpx reads microseconds
        deadline = if us == 0 {
            "best"
        } else if us == 1 {
            "realtime"
        } else {
            "good"
        }
        .to_string();
    }
    let mut speed = num(o, &["cpu-used", "speed"], -16.0..=16.0)?.or(match opt(o, &["cpu-used", "speed"]) {
        Some("-1") => Some(1.0),
        _ => None,
    });
    speed = speed.map(f64::abs);
    let speed = match deadline.as_str() {
        "best" => 0,
        "good" => speed.unwrap_or(1.0) as usize,
        // the fast settings of libvpx begin at 5
        "realtime" => (speed.unwrap_or(1.0) as usize).max(5),
        other => return Err(bad(format!("unknown deadline '{other}' (best, good, realtime)"))),
    };

    // ---- quality
    let lossless = flag(o, &["lossless"])?.unwrap_or(false);
    let crf = num(o, &["crf"], 0.0..=63.0)?;
    let bit_rate = match opt(o, &["b"]) {
        Some(v) => fffmpeg_core::options::parse_size(v).ok_or_else(|| bad(format!("invalid bitrate '{v}'")))?,
        None => cfg.params.bit_rate,
    };
    let fps = {
        let (r, tb) = (cfg.params.frame_rate, cfg.time_base);
        if r.num > 0 && r.den > 0 {
            r
        } else if tb.num > 0 && tb.den > 0 && (1.0..=240.0).contains(&(tb.den as f64 / tb.num as f64)) {
            Rational::new(tb.den, tb.num)
        } else {
            Rational::new(25, 1)
        }
    };
    let rate = match (crf, bit_rate) {
        _ if lossless => RateControl::Lossless,
        (Some(q), 0) => RateControl::Quality(step_of(q)),
        (q, b) if b > 0 => {
            RateControl::Bitrate { bits: b as f64 * fps.den as f64 / fps.num as f64, finest: step_of(q.unwrap_or(0.0)) }
        }
        // as ffmpeg
        _ => RateControl::Quality(step_of(32.0)),
    };

    // ---- groups of pictures
    let gop = match num(o, &["g"], -1e10..=1e10)?.filter(|g| *g >= 0.0) {
        Some(g) => g as usize,
        // the most libvpx has by itself
        None => 128,
    };
    let lag = num(o, &["lag-in-frames", "rc_lookahead"], -1.0..=INT)?.filter(|v| *v >= 0.0).unwrap_or(25.0) as usize;
    if lag > 25 {
        // (an error of libvpx, not one of the range)
        return Err(bad(format!("{lag} pictures of look-ahead are more than 25")));
    }
    let reorder = flag_or_count(o, "auto-alt-ref")?.unwrap_or(true) && deadline != "realtime";
    let resilient = match opt(o, &["error-resilient"]) {
        None | Some("0") => false,
        Some(v) if v.parse::<f64>().is_ok() => true,
        Some(v) if v.split(['+', '-']).all(|f| matches!(f, "" | "default" | "partitions")) => true,
        Some(v) => return Err(bad(format!("invalid value '{v}' for option 'error-resilient'"))),
    };

    // ---- tiles: the numbers are logarithms, and less than asked for if the picture is too narrow
    let (least, most) = tile_cols_range(width.div_ceil(8));
    let tile_cols = num(o, &["tile-columns"], 0.0..=6.0)?.unwrap_or(6.0) as u8;
    let tile_rows = num(o, &["tile-rows"], 0.0..=2.0)?.unwrap_or(0.0) as u8;

    let row_mt = flag(o, &["row-mt"])?;
    let _ = row_mt; // rows of superblocks are always coded side by side; the stream does not change
    let threads = match opt(o, &["threads"]) {
        None | Some("auto" | "0") => cfg.threads,
        Some(v) => v.parse().map_err(|_| bad(format!("invalid value '{v}' for option 'threads'")))?,
    };
    let threads = if threads == 0 { auto_threads() } else { threads.min(64) };

    // ---- colour
    let mut color = cfg.params.color;
    if let Some(v) = opt(o, &["colorspace"]) {
        color.matrix = ColorMatrix::parse(v).ok_or_else(|| bad(format!("unknown colorspace '{v}'")))?;
    }
    if let Some(v) = opt(o, &["color_range"]) {
        color.range = ColorRange::parse(v).ok_or_else(|| bad(format!("unknown color_range '{v}'")))?;
    }
    let space = match color.matrix {
        ColorMatrix::Unspecified => 0,
        ColorMatrix::Bt601 => 1,
        ColorMatrix::Bt709 => 2,
        ColorMatrix::Smpte170m => 3,
        ColorMatrix::Bt2020 => 5,
    };
    let sharpness = num(o, &["sharpness"], 0.0..=7.0)?.unwrap_or(0.0) as u8;

    let pass = match num(o, &["pass"], -1e10..=1e10)?.unwrap_or(0.0) as i64 as u8 & 3 {
        0 => None,
        n => {
            let name = opt(o, &["stats"]).unwrap_or("ffmpeg2pass-0.log");
            Some((n, name.to_string()))
        }
    };
    Ok(Asked {
        config: Config {
            width,
            height,
            bit_depth,
            threads,
            rate,
            gop,
            lag,
            reorder,
            color: (space, color.range == ColorRange::Full),
            // the statistics of a first pass do not need the best of streams
            effort: if matches!(pass, Some((1, _))) {
                Effort::of(speed.max(4), reorder)
            } else {
                Effort::of(speed, reorder)
            },
            tile_cols_log2: tile_cols.clamp(least, most),
            tile_rows_log2: tile_rows,
            error_resilient: resilient,
            sharpness,
            scene_cuts: true,
            fps: fps.num as f64 / fps.den as f64,
            tune: Tune::default(),
        },
        alpha,
        pass,
    })
}

/// `auto-alt-ref` counts the layers of alternate references: 0 none.
fn flag_or_count(o: &Options, name: &str) -> Result<Option<bool>> {
    Ok(num(o, &[name], 0.0..=6.0)?.map(|n| n > 0.0))
}
