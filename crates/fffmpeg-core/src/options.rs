//! Ordered string dictionaries: used for codec/format options and for metadata.
use crate::error::{Error, Result};
use std::str::FromStr;

/// An ordered key/value dictionary (keys are case-sensitive for options).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options(pub Vec<(String, String)>);

/// Metadata tags (title, artist, ...). Lookup is case-insensitive.
pub type Metadata = Options;

/// Is `name` switched on in an ffmpeg flags value (`+genpts+discardcorrupt`, `nobuffer`,
/// `+a-b`)? The last mention wins.
pub fn flag_enabled(flags: &str, name: &str) -> bool {
    let mut on = false;
    let mut sign = '+';
    let mut cur = String::new();
    for c in flags.chars().chain(std::iter::once('+')) {
        if c == '+' || c == '-' {
            if cur.trim() == name {
                on = sign == '+';
            }
            cur.clear();
            sign = c;
        } else {
            cur.push(c);
        }
    }
    on
}

/// Which of the options given on a command line were looked at by anybody.
///
/// A component reads the options it knows and ignores the rest, so nobody notices an
/// option that no component knows. The command line hands its option names to
/// [`watch`]; every lookup of one of them is recorded, and [`unread`] returns the names
/// nobody asked for, which the caller reports instead of dropping them silently.
mod usage {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static NAMES: Mutex<Vec<(String, bool)>> = Mutex::new(Vec::new());

    pub fn watch(names: &[String]) {
        let mut g = NAMES.lock().unwrap();
        *g = names.iter().map(|n| (n.clone(), false)).collect();
        ACTIVE.store(!g.is_empty(), Ordering::Relaxed);
    }

    thread_local! {
        /// The keys looked at while [`record`] runs on this thread.
        static RECORD: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
    }

    /// Run `f` and return the names of all options it looked at on this thread; `None` in
    /// place of the names when it walked a whole dictionary.
    pub fn record<T>(f: impl FnOnce() -> T) -> (T, Option<Vec<String>>) {
        RECORD.with(|r| *r.borrow_mut() = Some(Vec::new()));
        let out = f();
        (out, RECORD.with(|r| r.borrow_mut().take()))
    }

    #[inline]
    pub fn read(key: &str) {
        RECORD.with(|r| {
            if let Some(v) = r.borrow_mut().as_mut() {
                v.push(key.to_string());
            }
        });
        if ACTIVE.load(Ordering::Relaxed) {
            mark(|name| name == key);
        }
    }

    #[inline]
    pub fn read_all(keys: &[(String, String)]) {
        RECORD.with(|r| *r.borrow_mut() = None);
        if ACTIVE.load(Ordering::Relaxed) {
            mark(|name| keys.iter().any(|(k, _)| k == name));
        }
    }

    #[cold]
    fn mark(hit: impl Fn(&str) -> bool) {
        let mut g = NAMES.lock().unwrap();
        for (name, seen) in g.iter_mut() {
            if !*seen && hit(name) {
                *seen = true;
            }
        }
        if g.iter().all(|(_, seen)| *seen) {
            ACTIVE.store(false, Ordering::Relaxed);
        }
    }

    pub fn unread() -> Vec<String> {
        NAMES.lock().unwrap().iter().filter(|(_, seen)| !*seen).map(|(n, _)| n.clone()).collect()
    }
}

pub use usage::{record as record_options, unread as unread_options, watch as watch_options};

impl Options {
    pub fn new() -> Self {
        Options(Vec::new())
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        // whoever walks the whole dictionary may use any of it
        usage::read_all(&self.0);
        self.0.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }
    /// Case-sensitive lookup.
    pub fn get(&self, key: &str) -> Option<&str> {
        usage::read(key);
        self.0.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    /// Case-insensitive lookup (metadata).
    pub fn get_ci(&self, key: &str) -> Option<&str> {
        self.0.iter().rev().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v.as_str())
    }
    pub fn contains(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
    /// Insert or replace. An empty value removes the key (ffmpeg semantics for metadata).
    pub fn set(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        let value = value.into();
        if let Some(e) = self.0.iter_mut().find(|(k, _)| k.eq_ignore_ascii_case(&key)) {
            e.1 = value;
        } else {
            self.0.push((key, value));
        }
    }
    /// Set a tag the way ffmpeg's dictionaries do, order included: an entry whose key differs
    /// at most in case is dropped, the last entry takes its place, and the new entry (with
    /// the new spelling) goes to the end.
    pub fn set_last(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        if let Some(i) = self.0.iter().position(|(k, _)| k.eq_ignore_ascii_case(&key)) {
            self.0.swap_remove(i);
        }
        self.0.push((key, value.into()));
    }
    /// Set as ffmpeg's dictionary does: an existing entry is taken out, the last entry
    /// moves into its place, and the new value goes to the end. Output metadata is built
    /// with this so that tags come out in the order ffmpeg writes them.
    pub fn set_reordering(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        self.swap_remove(&key);
        self.0.push((key, value.into()));
    }
    /// Remove as ffmpeg's dictionary does: the last entry moves into the freed place.
    pub fn swap_remove(&mut self, key: &str) -> Option<String> {
        let i = self.0.iter().position(|(k, _)| k.eq_ignore_ascii_case(key))?;
        Some(self.0.swap_remove(i).1)
    }
    pub fn remove(&mut self, key: &str) -> Option<String> {
        usage::read(key);
        let i = self.0.iter().position(|(k, _)| k.eq_ignore_ascii_case(key))?;
        Some(self.0.remove(i).1)
    }
    /// Typed lookup. `Ok(None)` when absent, `Err` when present but unparsable.
    pub fn get_parsed<T: FromStr>(&self, key: &str) -> Result<Option<T>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .trim()
                .parse::<T>()
                .map(Some)
                .map_err(|_| Error::arg(format!("invalid value '{v}' for option '{key}'"))),
        }
    }
    pub fn get_or<T: FromStr>(&self, key: &str, default: T) -> T {
        self.get(key).and_then(|v| v.trim().parse().ok()).unwrap_or(default)
    }
    /// Boolean option: "1", "true", "yes", "on" are true.
    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        match self.get(key) {
            None => default,
            Some(v) => matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on" | "y"),
        }
    }
    /// Merge `other` into self (other wins).
    pub fn extend(&mut self, other: &Options) {
        for (k, v) in &other.0 {
            self.set(k.clone(), v.clone());
        }
    }
    /// Parse `k=v:k2=v2` (separator configurable). `\` escapes the next char, single quotes quote.
    pub fn parse(s: &str, pair_sep: char) -> Options {
        let mut out = Options::new();
        for part in split_escaped(s, pair_sep) {
            if part.is_empty() {
                continue;
            }
            match part.split_once('=') {
                Some((k, v)) => out.0.push((k.trim().to_string(), unescape(v))),
                None => out.0.push((part.trim().to_string(), String::new())),
            }
        }
        out
    }
}

/// Parse a bitrate / size like `128k`, `2M`, `1.5M`, `96000`.
pub fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let s = s.strip_suffix('B').or_else(|| s.strip_suffix('b')).unwrap_or(s);
    let (num, mul) = if let Some(r) = s.strip_suffix("Ki") {
        (r, 1024.0)
    } else if let Some(r) = s.strip_suffix("Mi") {
        (r, 1024.0 * 1024.0)
    } else if let Some(r) = s.strip_suffix("Gi") {
        (r, 1024.0 * 1024.0 * 1024.0)
    } else if let Some(r) = s.strip_suffix(['k', 'K']) {
        (r, 1e3)
    } else if let Some(r) = s.strip_suffix('M') {
        (r, 1e6)
    } else if let Some(r) = s.strip_suffix('G') {
        (r, 1e9)
    } else {
        (s, 1.0)
    };
    let v: f64 = num.parse().ok()?;
    if v < 0.0 {
        return None;
    }
    Some((v * mul).round() as u64)
}

/// Split on `sep`, honouring `\` escapes and single quotes. Escapes are preserved in the pieces.
pub fn split_escaped(s: &str, sep: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        if c == '\\' && !quoted {
            cur.push(c);
            if let Some(n) = chars.next() {
                cur.push(n);
            }
        } else if c == '\'' {
            quoted = !quoted;
            cur.push(c);
        } else if c == sep && !quoted {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    out.push(cur);
    out
}

/// Remove `\` escapes and single quotes.
pub fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.trim().chars();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        if c == '\\' && !quoted {
            if let Some(n) = chars.next() {
                out.push(n);
            }
        } else if c == '\'' {
            quoted = !quoted;
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn set_last_orders_like_av_dict_set() {
        let mut m = super::Options::new();
        for (k, v) in [("title", "t"), ("encoder", "a"), ("MAJOR_BRAND", "isom"), ("ARTIST", "x")] {
            m.set_last(k, v);
        }
        m.set_last("ENCODER", "b");
        let keys: Vec<&str> = m.iter().map(|(k, _)| k).collect();
        assert_eq!(keys, ["title", "ARTIST", "MAJOR_BRAND", "ENCODER"]);
        assert_eq!(m.get_ci("encoder"), Some("b"));
    }

    use super::*;
    #[test]
    fn flags() {
        assert!(flag_enabled("+discardcorrupt", "discardcorrupt"));
        assert!(flag_enabled("discardcorrupt", "discardcorrupt"));
        assert!(flag_enabled("+genpts+discardcorrupt+nobuffer", "discardcorrupt"));
        assert!(!flag_enabled("+genpts", "discardcorrupt"));
        assert!(!flag_enabled("+discardcorrupt-discardcorrupt", "discardcorrupt"));
        assert!(!flag_enabled("", "x"));
    }
    #[test]
    fn parse_opts() {
        let o = Options::parse("w=640:h=480:expr='a:b'", ':');
        assert_eq!(o.get("w"), Some("640"));
        assert_eq!(o.get("expr"), Some("a:b"));
        assert_eq!(parse_size("128k"), Some(128_000));
        assert_eq!(parse_size("1.5M"), Some(1_500_000));
    }
}
