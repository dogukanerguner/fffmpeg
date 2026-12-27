//! Minimal leveled logging to stderr (ffmpeg-style `-loglevel`).
use std::sync::atomic::{AtomicU8, Ordering};

pub const QUIET: u8 = 0;
pub const FATAL: u8 = 1;
pub const ERROR: u8 = 2;
pub const WARNING: u8 = 3;
pub const INFO: u8 = 4;
pub const VERBOSE: u8 = 5;
pub const DEBUG: u8 = 6;

static LEVEL: AtomicU8 = AtomicU8::new(INFO);

pub fn set_level(l: u8) {
    LEVEL.store(l, Ordering::Relaxed);
    fffmpeg_core::flog::set_level(l);
}
pub fn level() -> u8 {
    LEVEL.load(Ordering::Relaxed)
}
pub fn enabled(l: u8) -> bool {
    fffmpeg_core::flog::enabled(l)
}

static SHOW_LEVEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `-loglevel level+...`: every line starts with its level in brackets.
pub fn set_show_level(on: bool) {
    SHOW_LEVEL.store(on, Ordering::Relaxed);
}

/// What goes in front of a message of level `l` (`[error] ` with the `level` flag).
pub fn prefix(l: u8) -> &'static str {
    if !SHOW_LEVEL.load(Ordering::Relaxed) {
        return "";
    }
    match l {
        0 | 1 => "[fatal] ",
        ERROR => "[error] ",
        WARNING => "[warning] ",
        INFO => "[info] ",
        VERBOSE => "[verbose] ",
        _ => "[debug] ",
    }
}

/// The lines ffmpeg prints as fatal rather than as errors.
const FATAL_LINES: [&str; 7] = [
    "Error splitting the argument list",
    "Error parsing global options",
    "Error opening input files",
    "Error opening output files",
    "Error selecting an encoder",
    "One of -r/-fpsmax was specified",
    "At least one output file must be specified",
];

/// Print a (possibly multi-line) message at a level.
pub fn emit(l: u8, text: &str) {
    for line in text.lines() {
        // ffmpeg puts the level behind the context: `[in#0 @ 0x…] [error] message`
        let (context, rest) = match line.split_once("] ").filter(|(c, _)| c.starts_with('[') && c.contains(" @ 0x")) {
            Some((c, rest)) => (Some(c), rest),
            None => (None, line),
        };
        let l = if l == ERROR && FATAL_LINES.iter().any(|f| rest.starts_with(f)) { FATAL } else { l };
        if !enabled(l) {
            continue;
        }
        match context {
            Some(c) => fffmpeg_core::flog::out(l, &format!("{c}] {}{rest}\n", prefix(l))),
            None => fffmpeg_core::flog::out(l, &format!("{}{line}\n", prefix(l))),
        }
    }
}

/// One message with the prefix of its level (what the `log_*!` macros print).
pub fn line(l: u8, text: std::fmt::Arguments) {
    fffmpeg_core::flog::out(l, &format!("{}{text}\n", prefix(l)));
}

/// Text that is printed as it stands (banners, stream descriptions, progress).
pub fn raw(l: u8, text: &str) {
    fffmpeg_core::flog::out(l, text);
}

/// Start the report `-report` or the environment variable `FFREPORT` asks for:
/// `file=NAME:level=N`, where `%p` in the name is the program and `%t` the time; `\\:` is
/// a colon. `args`: the command line, which the report begins with.
pub fn start_report(option: bool, program: &str, args: &[String]) -> Result<(), String> {
    let env = std::env::var("FFREPORT").ok();
    if !option && env.is_none() {
        return Ok(());
    }
    let mut name = String::from("%p-%t.log");
    let mut level = 48;
    for (k, v) in report_options(env.as_deref().unwrap_or("")) {
        match k.as_str() {
            "file" => name = v,
            "level" => level = v.trim().parse().map_err(|_| "Invalid report file level".to_string())?,
            _ => {}
        }
    }
    let stamp = fffmpeg_core::timefmt::strftime_now("%Y%m%d-%H%M%S");
    let mut path = String::new();
    let mut it = name.chars();
    while let Some(c) = it.next() {
        match (c, if c == '%' { it.next() } else { None }) {
            ('%', Some('p')) => path.push_str(program),
            ('%', Some('t')) => path.push_str(&stamp),
            ('%', Some('%')) => path.push('%'),
            ('%', _) => {}
            _ => path.push(c),
        }
    }
    let file = std::fs::File::create(&path).map_err(|e| {
        format!("Failed to open report \"{path}\": {}", {
            let t = e.to_string();
            t.split(" (os error").next().unwrap_or("").to_string()
        })
    })?;
    let internal = match level {
        i32::MIN..=8 => FATAL,
        9..=16 => ERROR,
        17..=24 => WARNING,
        25..=32 => INFO,
        33..=40 => VERBOSE,
        _ => DEBUG,
    };
    fffmpeg_core::flog::set_report(file, internal);
    let quote = |a: &String| {
        let plain = |b: u8| b.is_ascii_alphanumeric() || b"+-./:_".contains(&b);
        if !a.is_empty() && a.bytes().all(plain) {
            a.clone()
        } else {
            format!("\"{}\"", a.replace('\\', "\\\\").replace('"', "\\\"").replace('$', "\\$").replace('`', "\\`"))
        }
    };
    let line: Vec<String> =
        std::env::args().take(1).chain(fffmpeg_core::redact::arguments(args)).map(|a| quote(&a)).collect();
    let started = fffmpeg_core::timefmt::strftime_now("%Y-%m-%d at %H:%M:%S");
    raw(
        INFO,
        &format!(
            "{program} started on {started}\nReport written to \"{path}\"\nLog level: {level}\nCommand line:\n{}\n",
            line.join(" ")
        ),
    );
    Ok(())
}

/// `key=value` pairs separated by colons; a backslash keeps the next character as it is.
fn report_options(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut it = s.chars();
    let mut end = |cur: &mut String| {
        if let Some((k, v)) = std::mem::take(cur).split_once('=') {
            out.push((k.to_string(), v.to_string()));
        }
    };
    while let Some(c) = it.next() {
        match c {
            '\\' => cur.extend(it.next()),
            ':' => end(&mut cur),
            _ => cur.push(c),
        }
    }
    end(&mut cur);
    out
}

/// A `-loglevel` value: flags (`repeat`, `level`, `time`, `datetime`, each optionally
/// with `+` or `-` in front) followed by a level name or number, e.g. `repeat+level+info`,
/// `+level` (keeps the current level) or `-8`.
pub struct LevelSpec {
    pub level: Option<u8>,
    pub show_level: bool,
}

pub fn parse_spec(s: &str) -> Option<LevelSpec> {
    let mut out = LevelSpec { level: None, show_level: false };
    let mut rest = s;
    loop {
        let (sign, body) = match rest.as_bytes().first() {
            Some(b'+') => ('+', &rest[1..]),
            Some(b'-') if rest[1..].starts_with(|c: char| c.is_ascii_alphabetic()) => ('-', &rest[1..]),
            _ => (' ', rest),
        };
        let end = body.find(['+', '-']).filter(|&i| i > 0).unwrap_or(body.len());
        let word = &body[..end];
        match word {
            "repeat" | "time" | "datetime" => {}
            "level" => out.show_level = sign != '-',
            "" if sign != ' ' => return None,
            "" => return Some(out),
            _ => {
                if sign == ' ' || sign == '+' {
                    out.level = Some(level_by_name(body)?);
                    return Some(out);
                }
                return None;
            }
        }
        rest = &body[end..];
        if rest.is_empty() {
            return Some(out);
        }
    }
}

/// The level of a `-loglevel` value (flags are accepted and skipped; see [`parse_spec`]).
pub fn parse_level(s: &str) -> Option<u8> {
    parse_spec(s).map(|spec| spec.level.unwrap_or_else(level))
}

/// `quiet`, `panic`, `fatal`, `error`, `warning`, `info`, `verbose`, `debug`, `trace` or a number.
fn level_by_name(s: &str) -> Option<u8> {
    Some(match s {
        "quiet" => QUIET,
        "panic" | "fatal" => 1,
        "error" => ERROR,
        "warning" => WARNING,
        "info" => INFO,
        "verbose" => VERBOSE,
        "debug" | "trace" => DEBUG,
        n => {
            let v: i32 = n.parse().ok()?;
            match v {
                i32::MIN..=-1 => QUIET,
                0..=8 => 1,
                9..=16 => ERROR,
                17..=24 => WARNING,
                25..=32 => INFO,
                33..=40 => VERBOSE,
                _ => DEBUG,
            }
        }
    })
}

#[macro_export]
macro_rules! log_error {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::ERROR) { $crate::log::line($crate::log::ERROR, format_args!($($a)*)); } };
}
#[macro_export]
macro_rules! log_warn {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::WARNING) { $crate::log::line($crate::log::WARNING, format_args!($($a)*)); } };
}
#[macro_export]
macro_rules! log_info {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::INFO) { $crate::log::line($crate::log::INFO, format_args!($($a)*)); } };
}
#[macro_export]
macro_rules! log_verbose {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::VERBOSE) { $crate::log::line($crate::log::VERBOSE, format_args!($($a)*)); } };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loglevel_values() {
        assert_eq!(parse_level("error"), Some(ERROR));
        assert_eq!(parse_level("16"), Some(ERROR));
        assert_eq!(parse_level("-8"), Some(QUIET));
        assert_eq!(parse_level("repeat+level+verbose"), Some(VERBOSE));
        assert_eq!(parse_level("level+warning"), Some(WARNING));
        assert!(parse_spec("level+warning").unwrap().show_level);
        assert!(parse_spec("+level").unwrap().level.is_none());
        assert!(parse_spec("nosuch").is_none());
        assert!(parse_spec("level+nosuch").is_none());
    }
}
