//! `drawtext` text expansion: `%{pts}`, `%{n}`, `%{localtime}`, `%{eif:...}` ..., `%%`,
//! backslash escapes and line breaks; plus the hand-written `strftime` subset and
//! timecode formatting it needs.
//!
//! The option value has usually been unescaped once by the filter argument parser, so
//! both `%{pts\:hms}` and `%{pts:hms}` are accepted.
use fffmpeg_core::{Error, Result};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

/// Per-frame values the expansion functions can use.
pub struct ExpandCtx<'a> {
    /// Frame number (already including `start_number`).
    pub n: i64,
    /// Presentation time in seconds (`NAN` when unknown).
    pub t: f64,
    /// `I`, `P`, `B` or `?`.
    pub pict_type: char,
    /// Wall clock in seconds since the Unix epoch.
    pub now: f64,
    /// Evaluates an expression with the frame's variables.
    pub eval: &'a dyn Fn(&str) -> Result<f64>,
}

/// Seconds since the Unix epoch.
pub fn wall_clock() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Offset of local time from UTC in seconds. std has no time zone support, so this asks
/// the system's `date +%z` once; UTC when that is unavailable.
pub fn local_offset() -> i64 {
    static OFF: OnceLock<i64> = OnceLock::new();
    *OFF.get_or_init(|| {
        let out = std::process::Command::new("date").arg("+%z").stdin(std::process::Stdio::null()).output();
        let Ok(out) = out else { return 0 };
        parse_utc_offset(String::from_utf8_lossy(&out.stdout).trim()).unwrap_or(0)
    })
}

/// Parse `+HHMM` / `-HHMM`.
pub fn parse_utc_offset(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 5 || !(b[0] == b'+' || b[0] == b'-') || !b[1..].iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let h = s[1..3].parse::<i64>().ok()?;
    let m = s[3..5].parse::<i64>().ok()?;
    let v = h * 3600 + m * 60;
    Some(if b[0] == b'-' { -v } else { v })
}

/// A broken-down calendar time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Civil {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub min: u32,
    pub sec: u32,
    /// 0 = Sunday.
    pub weekday: u32,
    /// 1-based day of the year.
    pub yday: u32,
    pub micros: u32,
    pub utc_offset: i64,
}

/// Break `secs` since the epoch (plus `utc_offset`) into calendar fields.
pub fn civil(secs: f64, utc_offset: i64) -> Civil {
    let secs = if secs.is_finite() { secs } else { 0.0 };
    let whole = secs.floor();
    let micros = ((secs - whole) * 1e6) as u32;
    let total = (whole as i64).saturating_add(utc_offset).clamp(-62_000_000_000_000, 62_000_000_000_000);
    let days = total.div_euclid(86400);
    let rem = total.rem_euclid(86400);
    // Days since 1970-01-01 → year/month/day (proleptic Gregorian).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    const CUM: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let yday = CUM[(month - 1) as usize] + day + if leap && month > 2 { 1 } else { 0 };
    Civil {
        year,
        month,
        day,
        hour: (rem / 3600) as u32,
        min: (rem % 3600 / 60) as u32,
        sec: (rem % 60) as u32,
        weekday: (days + 4).rem_euclid(7) as u32,
        yday,
        micros,
        utc_offset,
    }
}

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

/// A `strftime` subset: `%Y %y %C %m %d %e %H %I %M %S %p %b %h %B %a %A %j %u %w %T %R
/// %D %F %z %Z %s %N %n %t %%` (C locale).
pub fn strftime(fmt: &str, c: &Civil) -> String {
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(ch) = it.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let Some(f) = it.next() else {
            out.push('%');
            break;
        };
        let h12 = if c.hour % 12 == 0 { 12 } else { c.hour % 12 };
        match f {
            'Y' => out.push_str(&c.year.to_string()),
            'y' => out.push_str(&format!("{:02}", c.year.rem_euclid(100))),
            'C' => out.push_str(&format!("{:02}", c.year.div_euclid(100))),
            'm' => out.push_str(&format!("{:02}", c.month)),
            'd' => out.push_str(&format!("{:02}", c.day)),
            'e' => out.push_str(&format!("{:2}", c.day)),
            'H' => out.push_str(&format!("{:02}", c.hour)),
            'I' => out.push_str(&format!("{h12:02}")),
            'M' => out.push_str(&format!("{:02}", c.min)),
            'S' => out.push_str(&format!("{:02}", c.sec)),
            'p' => out.push_str(if c.hour < 12 { "AM" } else { "PM" }),
            'b' | 'h' => out.push_str(&MONTHS[(c.month - 1) as usize][..3]),
            'B' => out.push_str(MONTHS[(c.month - 1) as usize]),
            'a' => out.push_str(&DAYS[c.weekday as usize][..3]),
            'A' => out.push_str(DAYS[c.weekday as usize]),
            'j' => out.push_str(&format!("{:03}", c.yday)),
            'u' => out.push_str(&(if c.weekday == 0 { 7 } else { c.weekday }).to_string()),
            'w' => out.push_str(&c.weekday.to_string()),
            'T' => out.push_str(&format!("{:02}:{:02}:{:02}", c.hour, c.min, c.sec)),
            'R' => out.push_str(&format!("{:02}:{:02}", c.hour, c.min)),
            'D' => out.push_str(&format!("{:02}/{:02}/{:02}", c.month, c.day, c.year.rem_euclid(100))),
            'F' => out.push_str(&format!("{}-{:02}-{:02}", c.year, c.month, c.day)),
            'z' | 'Z' => {
                let o = c.utc_offset;
                if f == 'Z' && o == 0 {
                    out.push_str("UTC");
                } else {
                    out.push_str(&format!(
                        "{}{:02}{:02}",
                        if o < 0 { '-' } else { '+' },
                        o.abs() / 3600,
                        o.abs() % 3600 / 60
                    ));
                }
            }
            's' => {
                // Seconds since the epoch of the instant this represents.
                let days = days_from_civil(c.year, c.month, c.day);
                let s = days * 86400 + c.hour as i64 * 3600 + c.min as i64 * 60 + c.sec as i64 - c.utc_offset;
                out.push_str(&s.to_string());
            }
            'N' => out.push_str(&format!("{:06}", c.micros)),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            '%' => out.push('%'),
            other => {
                out.push('%');
                out.push(other);
            }
        }
    }
    out
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `[-]HH:MM:SS.mmm`.
pub fn format_hms(t: f64, wrap_24h: bool) -> String {
    if !t.is_finite() {
        return "nan".into();
    }
    let mut ms = (t * 1000.0).round() as i64;
    let sign = if ms < 0 { "-" } else { "" };
    ms = ms.abs();
    let mut h = ms / 3_600_000;
    if wrap_24h {
        h %= 24;
    }
    format!("{sign}{:02}:{:02}:{:02}.{:03}", h, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// Parse a duration argument (`1.5`, `00:01:02.5`, `-3`).
fn parse_offset(s: &str) -> Result<f64> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(0.0);
    }
    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }
    fffmpeg_core::rational::parse_time(s)
        .map(|us| us as f64 / 1e6)
        .ok_or_else(|| Error::arg(format!("drawtext: invalid time offset '{s}'")))
}

/// SMPTE timecode: `HH:MM:SS:FF` start, counted at `fps` frames per second
/// (`;` or `.` before the frames selects drop-frame for 30000/1001 and 60000/1001).
#[derive(Clone, Debug, PartialEq)]
pub struct Timecode {
    start: i64,
    fps: i64,
    drop: bool,
    wrap_24h: bool,
}

impl Timecode {
    pub fn parse(s: &str, rate: f64, wrap_24h: bool) -> Result<Timecode> {
        let bad = || Error::arg(format!("drawtext: invalid timecode '{s}' (expected hh:mm:ss[:;.]ff)"));
        let b = s.trim();
        if b.len() < 11 || !b.is_ascii() {
            return Err(bad());
        }
        let num = |r: std::ops::Range<usize>| b.get(r).and_then(|x| x.parse::<i64>().ok()).ok_or_else(bad);
        let (hh, mm, ss) = (num(0..2)?, num(3..5)?, num(6..8)?);
        let sep = b.as_bytes()[8];
        let ff = b[9..].parse::<i64>().map_err(|_| bad())?;
        if b.as_bytes()[2] != b':' || b.as_bytes()[5] != b':' || !matches!(sep, b':' | b';' | b'.') {
            return Err(bad());
        }
        if !rate.is_finite() || rate <= 0.0 {
            return Err(Error::arg("drawtext: timecode needs a positive 'rate'"));
        }
        let fps = rate.round().max(1.0) as i64;
        let drop = sep != b':' && (fps == 30 || fps == 60) && (rate - fps as f64).abs() > 1e-3;
        if mm > 59 || ss > 59 || ff >= fps {
            return Err(bad());
        }
        let mut start = ((hh * 60 + mm) * 60 + ss) * fps + ff;
        if drop {
            let d = fps / 15; // frames dropped per minute
            let minutes = hh * 60 + mm;
            start -= d * (minutes - minutes / 10);
        }
        Ok(Timecode { start, fps, drop, wrap_24h })
    }

    /// The timecode of frame `n` (0-based).
    pub fn format(&self, n: i64) -> String {
        let fps = self.fps;
        let mut f = self.start.saturating_add(n).max(0);
        if self.drop {
            let d = fps / 15;
            let per_min = fps * 60 - d;
            let per_10 = fps * 600 - d * 9;
            let tens = f / per_10;
            let rem = f % per_10;
            f += d * 9 * tens;
            if rem >= fps * 60 {
                f += d * ((rem - fps * 60) / per_min + 1);
            }
        }
        let (ff, s) = (f % fps, f / fps);
        let mut h = s / 3600;
        if self.wrap_24h {
            h %= 24;
        }
        format!("{:02}:{:02}:{:02}{}{:02}", h, s / 60 % 60, s % 60, if self.drop { ';' } else { ':' }, ff)
    }
}

/// Split the inside of `%{...}` into the function name and its arguments.
fn split_args(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut it = body.chars();
    let mut depth = 0usize;
    while let Some(c) = it.next() {
        match c {
            // `\:` is how the separator looks when the option value kept its escapes.
            '\\' => match it.next() {
                Some(':') if depth == 0 => out.push(std::mem::take(&mut cur)),
                Some(n) => cur.push(n),
                None => {}
            },
            '(' => {
                depth += 1;
                cur.push(c);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(c);
            }
            ':' if depth == 0 => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn call(args: &[String], ctx: &ExpandCtx) -> Result<String> {
    let name = args[0].trim();
    let arg = |i: usize| args.get(i).map(|s| s.as_str());
    let need = |min: usize, max: usize| -> Result<()> {
        let n = args.len() - 1;
        if n < min || n > max {
            return Err(Error::arg(format!("drawtext: %{{{name}}} takes {min} to {max} arguments, got {n}")));
        }
        Ok(())
    };
    match name {
        "n" | "frame_num" => {
            need(0, 0)?;
            Ok(ctx.n.to_string())
        }
        "pts" => {
            if !matches!(arg(1).map(str::trim), Some("gmtime") | Some("localtime")) {
                need(0, 3)?;
            }
            let fmt = arg(1).map(str::trim).filter(|s| !s.is_empty()).unwrap_or("flt");
            match fmt {
                "flt" => {
                    let t = ctx.t + parse_offset(arg(2).unwrap_or(""))?;
                    Ok(if t.is_nan() { "nan".into() } else { format!("{t:.6}") })
                }
                "hms" => {
                    let t = ctx.t + parse_offset(arg(2).unwrap_or(""))?;
                    let wrap = match arg(3).map(str::trim) {
                        None | Some("") => false,
                        Some("24HH") => true,
                        Some(o) => return Err(Error::arg(format!("drawtext: invalid %{{pts}} argument '{o}'"))),
                    };
                    Ok(format_hms(t, wrap))
                }
                "gmtime" | "localtime" => {
                    let t = ctx.t + parse_offset(arg(2).unwrap_or(""))?;
                    if t.is_nan() {
                        return Ok("nan".into());
                    }
                    let off = if fmt == "localtime" { local_offset() } else { 0 };
                    let f = if args.len() > 3 { args[3..].join(":") } else { "%Y-%m-%d %H:%M:%S".to_string() };
                    Ok(strftime(&f, &civil(t, off)))
                }
                o => Err(Error::arg(format!("drawtext: invalid %{{pts}} format '{o}'"))),
            }
        }
        "localtime" | "gmtime" => {
            // The format may contain ':' (`%H:%M`), which the splitter cut apart: rejoin.
            let off = if name == "localtime" { local_offset() } else { 0 };
            let fmt = if args.len() > 1 { args[1..].join(":") } else { "%Y-%m-%d %H:%M:%S".to_string() };
            Ok(strftime(&fmt, &civil(ctx.now, off)))
        }
        "expr" | "e" => {
            need(1, 1)?;
            let v = (ctx.eval)(&args[1])?;
            Ok(format!("{v:.6}"))
        }
        "eif" | "expr_int_format" => {
            need(2, 3)?;
            let v = (ctx.eval)(&args[1])?;
            if v.is_nan() {
                return Err(Error::arg(format!("drawtext: expression '{}' is not a number", args[1])));
            }
            let width = match arg(3) {
                Some(w) => w
                    .trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|w| *w <= 64)
                    .ok_or_else(|| Error::arg(format!("drawtext: invalid %{{eif}} width '{w}'")))?,
                None => 0,
            };
            let i = v.clamp(i32::MIN as f64, i32::MAX as f64) as i32;
            Ok(match args[2].trim() {
                "d" => format!("{i:0width$}"),
                "u" => format!("{:0width$}", i as u32),
                "x" => format!("{:0width$x}", i as u32),
                "X" => format!("{:0width$X}", i as u32),
                o => {
                    return Err(Error::arg(format!("drawtext: invalid %{{eif}} format '{o}' (expected d, u, x or X)")))
                }
            })
        }
        "pict_type" => {
            need(0, 0)?;
            Ok(ctx.pict_type.to_string())
        }
        // No frame side data / metadata in this pipeline: expands to the default (or nothing).
        "metadata" => {
            need(1, 2)?;
            Ok(arg(2).unwrap_or("").to_string())
        }
        other => Err(Error::arg(format!("drawtext: unknown text expansion function '%{{{other}}}'"))),
    }
}

/// Expand `text` for one frame.
pub fn expand(text: &str, ctx: &ExpandCtx) -> Result<String> {
    let mut out = String::with_capacity(text.len() + 16);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '\\' => {
                match chars.get(i + 1) {
                    Some('n') => out.push('\n'),
                    Some(n) => out.push(*n),
                    None => {}
                }
                i += 2;
            }
            '%' if chars.get(i + 1) == Some(&'%') => {
                out.push('%');
                i += 2;
            }
            '%' if chars.get(i + 1) == Some(&'{') => {
                let start = i + 2;
                let mut j = start;
                let mut depth = 1;
                while j < chars.len() {
                    match chars[j] {
                        '\\' => j += 1,
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                if j >= chars.len() {
                    return Err(Error::arg("drawtext: unterminated %{} expansion"));
                }
                let body: String = chars[start..j].iter().collect();
                out.push_str(&call(&split_args(&body), ctx)?);
                i = j + 1;
            }
            '\r' => i += 1,
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    Ok(out)
}

/// With `expansion=none` only line breaks are interpreted.
pub fn plain(text: &str) -> String {
    text.replace('\r', "")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_eval(s: &str) -> Result<f64> {
        fffmpeg_core::expr::eval_str(s, &[("n", 7.0), ("t", 3.5)])
    }

    fn ex(text: &str) -> String {
        let ctx = ExpandCtx { n: 7, t: 3725.0625, pict_type: 'I', now: 86400.0 * 365.0 + 3661.0, eval: &ctx_eval };
        expand(text, &ctx).unwrap()
    }

    #[test]
    fn functions() {
        assert_eq!(ex("frame %{n}"), "frame 7");
        assert_eq!(ex("%{frame_num}"), "7");
        assert_eq!(ex("%{pts}"), "3725.062500");
        assert_eq!(ex("%{pts:hms}"), "01:02:05.063");
        assert_eq!(ex("%{pts\\:hms}"), "01:02:05.063");
        assert_eq!(ex("%{pts:flt}"), "3725.062500");
        assert_eq!(ex("%{pts:hms:-3725.0625}"), "00:00:00.000");
        assert_eq!(ex("%{pts:hms:86400:24HH}"), "01:02:05.063");
        assert_eq!(ex("%{pts:hms:86400}"), "25:02:05.063");
        assert_eq!(ex("%{pts:flt:0.5}"), "3725.562500");
        assert_eq!(ex("%{pts:gmtime:0:%H-%M-%S}"), "01-02-05");
        assert_eq!(ex("%{eif:n*2:d}"), "14");
        assert_eq!(ex("%{eif\\:n*2\\:d\\:5}"), "00014");
        assert_eq!(ex("%{eif:255:x}"), "ff");
        assert_eq!(ex("%{eif:255:X:4}"), "00FF");
        assert_eq!(ex("%{eif:-1:u}"), "4294967295");
        assert_eq!(ex("%{eif:max(n,3):d}"), "7");
        assert_eq!(ex("%{expr:t/2}"), "1.750000");
        assert_eq!(ex("%{e:1+1}"), "2.000000");
        assert_eq!(ex("%{pict_type}"), "I");
        assert_eq!(ex("[%{metadata:lavfi.x}]"), "[]");
        assert_eq!(ex("[%{metadata:lavfi.x:none}]"), "[none]");
        assert_eq!(ex("%{gmtime}"), "1971-01-01 01:01:01");
        assert_eq!(ex("%{gmtime:%Y/%m/%d %a %b %j}"), "1971/01/01 Fri Jan 001");
        assert_eq!(ex("%{gmtime:%H:%M:%S}"), "01:01:01");
        assert_eq!(ex("%{pts:gmtime:0:%H:%M}"), "01:02");
        assert_eq!(ex("%{localtime}").len(), 19);
    }

    #[test]
    fn escapes_and_newlines() {
        assert_eq!(ex("100%%"), "100%");
        assert_eq!(ex("50% off"), "50% off");
        assert_eq!(ex("a\\nb"), "a\nb");
        assert_eq!(ex("a\nb\r\nc"), "a\nb\nc");
        assert_eq!(ex("a\\\\b \\% \\{x\\}"), "a\\b % {x}");
        assert_eq!(ex("trailing\\"), "trailing");
        assert_eq!(ex(""), "");
        assert_eq!(ex("ğüşıöç %{n} ĞÜŞİÖÇ"), "ğüşıöç 7 ĞÜŞİÖÇ");
        assert_eq!(plain("%{n}\r\nx"), "%{n}\nx");
    }

    #[test]
    fn errors() {
        let ctx = ExpandCtx { n: 0, t: f64::NAN, pict_type: '?', now: 0.0, eval: &ctx_eval };
        assert!(expand("%{nosuch}", &ctx).is_err());
        assert!(expand("%{pts", &ctx).is_err());
        assert!(expand("%{eif:n}", &ctx).is_err());
        assert!(expand("%{eif:n:q}", &ctx).is_err());
        assert!(expand("%{eif:foo+:d}", &ctx).is_err());
        assert!(expand("%{pts:bogus}", &ctx).is_err());
        assert!(expand("%{n:1}", &ctx).is_err());
        assert_eq!(expand("%{pts}", &ctx).unwrap(), "nan");
        assert_eq!(expand("%{pts:hms}", &ctx).unwrap(), "nan");
    }

    #[test]
    fn calendar() {
        let c = civil(0.0, 0);
        assert_eq!((c.year, c.month, c.day, c.hour, c.weekday, c.yday), (1970, 1, 1, 0, 4, 1));
        // 2024-02-29 12:34:56 UTC (leap day), a Thursday.
        let c = civil(1_709_210_096.25, 0);
        assert_eq!((c.year, c.month, c.day, c.hour, c.min, c.sec), (2024, 2, 29, 12, 34, 56));
        assert_eq!((c.weekday, c.yday, c.micros), (4, 60, 250_000));
        assert_eq!(strftime("%Y-%m-%d %H:%M:%S", &c), "2024-02-29 12:34:56");
        assert_eq!(
            strftime("%y %b %B %a %A %e %j %I %p %T %R %D %F %%", &c),
            "24 Feb February Thu Thursday 29 060 12 PM 12:34:56 12:34 02/29/24 2024-02-29 %"
        );
        assert_eq!(strftime("%s %z %Z %Q", &c), "1709210096 +0000 UTC %Q");
        // With a +03:00 offset (Istanbul) the date rolls over.
        let c = civil(1_709_247_600.0, 3 * 3600); // 2024-02-29 23:00 UTC
        assert_eq!(strftime("%F %T %z", &c), "2024-03-01 02:00:00 +0300");
        assert_eq!(strftime("%s", &c), "1709247600");
        // Before the epoch and far away.
        let c = civil(-1.0, 0);
        assert_eq!(strftime("%F %T", &c), "1969-12-31 23:59:59");
        assert_eq!(civil(253_402_300_799.0, 0).year, 9999);
        let _ = civil(f64::NAN, 0);
        let _ = civil(1e300, 0);
        assert_eq!(parse_utc_offset("+0300"), Some(10800));
        assert_eq!(parse_utc_offset("-0930"), Some(-34200));
        assert_eq!(parse_utc_offset("UTC"), None);
    }

    #[test]
    fn hms_and_timecode() {
        assert_eq!(format_hms(0.0, false), "00:00:00.000");
        assert_eq!(format_hms(-1.5, false), "-00:00:01.500");
        assert_eq!(format_hms(359999.9996, false), "100:00:00.000");
        let tc = Timecode::parse("00:00:00:00", 25.0, false).unwrap();
        assert_eq!(tc.format(0), "00:00:00:00");
        assert_eq!(tc.format(24), "00:00:00:24");
        assert_eq!(tc.format(25), "00:00:01:00");
        assert_eq!(tc.format(25 * 3600 + 26), "01:00:01:01");
        let tc = Timecode::parse("01:59:59:24", 25.0, false).unwrap();
        assert_eq!(tc.format(1), "02:00:00:00");
        // Drop-frame 29.97: frame numbers 0 and 1 are skipped each minute except every tenth.
        let tc = Timecode::parse("00:00:00;00", 30000.0 / 1001.0, false).unwrap();
        assert_eq!(tc.format(1799), "00:00:59;29");
        assert_eq!(tc.format(1800), "00:01:00;02");
        assert_eq!(tc.format(17982), "00:10:00;00");
        assert_eq!(tc.format(107892), "01:00:00;00");
        let tc = Timecode::parse("00:01:00;02", 30000.0 / 1001.0, false).unwrap();
        assert_eq!(tc.format(0), "00:01:00;02");
        let tc = Timecode::parse("23:59:59:24", 25.0, true).unwrap();
        assert_eq!(tc.format(1), "00:00:00:00");
        assert!(Timecode::parse("garbage", 25.0, false).is_err());
        assert!(Timecode::parse("00:00:00:30", 25.0, false).is_err());
        assert!(Timecode::parse("00:00:00:00", 0.0, false).is_err());
    }
}
