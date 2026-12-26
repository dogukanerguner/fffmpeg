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
    level() >= l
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
            Some(c) => eprintln!("{c}] {}{rest}", prefix(l)),
            None => eprintln!("{}{line}", prefix(l)),
        }
    }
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
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::ERROR) { eprintln!("{}{}", $crate::log::prefix($crate::log::ERROR), format_args!($($a)*)); } };
}
#[macro_export]
macro_rules! log_warn {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::WARNING) { eprintln!("{}{}", $crate::log::prefix($crate::log::WARNING), format_args!($($a)*)); } };
}
#[macro_export]
macro_rules! log_info {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::INFO) { eprintln!("{}{}", $crate::log::prefix($crate::log::INFO), format_args!($($a)*)); } };
}
#[macro_export]
macro_rules! log_verbose {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::VERBOSE) { eprintln!($($a)*); } };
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
