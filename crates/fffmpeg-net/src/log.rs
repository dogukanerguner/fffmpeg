//! Warning sink. The front end installs its leveled logger; the default writes to stderr.
use std::sync::RwLock;

/// ffmpeg-style levels: 3 = warning, 4 = info, 5 = verbose.
pub type LogFn = fn(level: u8, msg: &str);

fn default_log(level: u8, msg: &str) {
    if level <= 3 {
        eprintln!("{}", fffmpeg_core::redact::redact(msg));
    }
}

static LOGGER: RwLock<LogFn> = RwLock::new(default_log);

pub fn set_logger(f: LogFn) {
    *LOGGER.write().unwrap_or_else(|e| e.into_inner()) = f;
}

pub(crate) fn emit(level: u8, msg: &str) {
    let f = *LOGGER.read().unwrap_or_else(|e| e.into_inner());
    f(level, msg);
}

macro_rules! warning {
    ($($a:tt)*) => { $crate::log::emit(3, &format!($($a)*)) };
}
macro_rules! verbose {
    ($($a:tt)*) => { $crate::log::emit(5, &format!($($a)*)) };
}
pub(crate) use {verbose, warning};
