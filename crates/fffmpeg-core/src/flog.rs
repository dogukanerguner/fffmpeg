//! Log lines of filters: the level (`-loglevel`) and the name of the filter instance
//! that is running on this thread, so a filter prints `[Parsed_silencedetect_0 @ 0x…]`
//! exactly like ffmpeg without knowing where it sits in a graph.
use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

pub const QUIET: u8 = 0;
pub const ERROR: u8 = 2;
pub const WARNING: u8 = 3;
pub const INFO: u8 = 4;
pub const VERBOSE: u8 = 5;
pub const DEBUG: u8 = 6;

static LEVEL: AtomicU8 = AtomicU8::new(INFO);

pub fn set_level(l: u8) {
    LEVEL.store(l, Ordering::Relaxed);
}
pub fn level() -> u8 {
    LEVEL.load(Ordering::Relaxed)
}
#[inline]
pub fn enabled(l: u8) -> bool {
    level() >= l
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
    eprint!("{out}");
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

/// A pointer-like value for instance `index` of a graph, formatted like ffmpeg's `%p`.
pub fn instance_prefix(filter: &str, index: usize, parsed: bool) -> Arc<str> {
    let ptr = 0x6000_0000_0000u64 + 0x1c0 * (index as u64 + 1) + ((std::process::id() as u64 & 0xfff) << 16);
    if parsed {
        format!("Parsed_{filter}_{index} @ {ptr:#x}").into()
    } else {
        format!("{filter} @ {ptr:#x}").into()
    }
}
