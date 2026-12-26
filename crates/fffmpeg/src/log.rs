//! Minimal leveled logging to stderr (ffmpeg-style `-loglevel`).
use std::sync::atomic::{AtomicU8, Ordering};

pub const QUIET: u8 = 0;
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

/// Parse `quiet`, `panic`, `fatal`, `error`, `warning`, `info`, `verbose`, `debug`, `trace` or a number.
pub fn parse_level(s: &str) -> Option<u8> {
    let s = s.rsplit('+').next().unwrap_or(s);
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
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::ERROR) { eprintln!($($a)*); } };
}
#[macro_export]
macro_rules! log_warn {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::WARNING) { eprintln!($($a)*); } };
}
#[macro_export]
macro_rules! log_info {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::INFO) { eprintln!($($a)*); } };
}
#[macro_export]
macro_rules! log_verbose {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::VERBOSE) { eprintln!($($a)*); } };
}
