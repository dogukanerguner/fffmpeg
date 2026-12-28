//! Log lines of filters: the level (`-loglevel`) and the name of the filter instance
//! that is running on this thread, so a filter prints `[Parsed_silencedetect_0 @ 0x…]`
//! exactly like ffmpeg without knowing where it sits in a graph.
use std::cell::RefCell;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

pub const QUIET: u8 = 0;
pub const ERROR: u8 = 2;
pub const WARNING: u8 = 3;
pub const INFO: u8 = 4;
pub const VERBOSE: u8 = 5;
pub const DEBUG: u8 = 6;

static LEVEL: AtomicU8 = AtomicU8::new(INFO);
/// The level of the report file, 0 without one.
static REPORT_LEVEL: AtomicU8 = AtomicU8::new(0);
static REPORT: Mutex<Option<std::fs::File>> = Mutex::new(None);

/// `-report` / `FFREPORT`: from here on every line up to `level` goes to `file` as well,
/// whatever `-loglevel` lets through to standard error.
pub fn set_report(file: std::fs::File, level: u8) {
    *REPORT.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
    REPORT_LEVEL.store(level, Ordering::Relaxed);
}

/// Is a report being written?
pub fn reporting() -> bool {
    REPORT_LEVEL.load(Ordering::Relaxed) > 0
}

/// Write `text`, a message of level `l`, to standard error and to the report, as far as
/// each of them takes that level. Stream keys and passwords do not get through.
pub fn out(l: u8, text: &str) {
    let text = &*crate::redact::redact(text);
    if level() >= l {
        eprint!("{text}");
    }
    if REPORT_LEVEL.load(Ordering::Relaxed) >= l.max(1) {
        if let Some(f) = REPORT.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // progress lines overwrite each other on a terminal; a file has line ends
            let _ = f.write_all(text.replace('\r', "\n").as_bytes());
        }
    }
}

pub fn set_level(l: u8) {
    LEVEL.store(l, Ordering::Relaxed);
}
pub fn level() -> u8 {
    LEVEL.load(Ordering::Relaxed)
}
#[inline]
pub fn enabled(l: u8) -> bool {
    level() >= l || REPORT_LEVEL.load(Ordering::Relaxed) >= l.max(1)
}

thread_local! {
    static CONTEXT: RefCell<Option<Arc<str>>> = const { RefCell::new(None) };
}

/// Set (or clear) the log prefix of the filter that runs next on this thread, e.g.
/// `Parsed_showinfo_1 @ 0x600000c0c000`. Returns the previous one.
pub fn set_context(ctx: Option<Arc<str>>) -> Option<Arc<str>> {
    CONTEXT.with(|c| std::mem::replace(&mut *c.borrow_mut(), ctx))
}

/// The prefix for a line of filter `name`: the running instance's, or `name @ 0x0`
/// outside a graph.
pub fn prefix(name: &str) -> String {
    CONTEXT.with(|c| match &*c.borrow() {
        Some(p) => p.to_string(),
        None => format!("{name} @ 0x0"),
    })
}

/// Print `[<instance> @ 0x…] <line>` for every line of `text` at `level`.
pub fn log(level: u8, name: &str, text: &str) {
    if !enabled(level) {
        return;
    }
    let p = prefix(name);
    let mut out = String::new();
    for l in text.lines() {
        out.push('[');
        out.push_str(&p);
        out.push_str("] ");
        out.push_str(l);
        out.push('\n');
    }
    self::out(level, &out);
}

/// A block of lines at `info` level with one prefix in front of all.
pub fn info_block(name: &str, text: &str) {
    if enabled(INFO) {
        self::out(INFO, &format!("[{}] {text}\n", prefix(name)));
    }
}

/// A line at `info` level.
pub fn info(name: &str, text: &str) {
    log(INFO, name, text)
}
pub fn warning(name: &str, text: &str) {
    log(WARNING, name, text)
}
pub fn verbose(name: &str, text: &str) {
    log(VERBOSE, name, text)
}

static PARTIAL_INPUT: AtomicBool = AtomicBool::new(false);

/// The input is only the beginning of a stream (fffprobe looks at the first bytes of a
/// pipe): that it ends early is no damage.
pub fn set_partial_input(on: bool) {
    PARTIAL_INPUT.store(on, Ordering::Relaxed);
}

/// Damage in a file that is read or decoded around it: `[mjpeg @ 0x…] text` at `error`
/// level, which is how scripts find broken files (`ffmpeg -v error -i file -f null -`).
/// `name` is ffmpeg's name of the demuxer or decoder.
pub fn damage(name: &str, text: &str) {
    if enabled(ERROR) && !PARTIAL_INPUT.load(Ordering::Relaxed) {
        let ptr = 0x6000_0100_0000u64 + ((std::process::id() as u64 & 0xfff) << 16);
        out(ERROR, &format!("[{name} @ {ptr:#x}] {text}\n"));
    }
}

/// A pointer-like value for instance `index` of a graph, formatted like ffmpeg's `%p`.
pub fn instance_prefix(filter: &str, index: usize, parsed: bool) -> Arc<str> {
    let ptr = 0x6000_0000_0000u64 + 0x1c0 * (index as u64 + 1) + ((std::process::id() as u64 & 0xfff) << 16);
    if parsed {
        format!("Parsed_{filter}_{index} @ {ptr:#x}").into()
    } else {
        format!("{filter} @ {ptr:#x}").into()
    }
}
