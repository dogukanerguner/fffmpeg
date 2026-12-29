//! The `fifo` muxer: an output on a thread of its own behind a queue, which can be opened
//! again when it fails (`-f fifo -fifo_format flv -attempt_recovery 1 rtmp://...`).
//!
//! Three ways lead here: `-f fifo`, an output of `tee` with `use_fifo=1`, and `-reconnect 1`
//! on a live output (`rtmp://`), which is short for the settings a live stream wants.
use super::{create_inner, dict, duration_us, inner_format};
use fffmpeg_core::io::interrupted;
use fffmpeg_core::traits::Chapter;
use fffmpeg_core::{
    rescale, Error, FormatDesc, MediaType, Metadata, Muxer, Options, Output, Packet, Rational, Result, Stream,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Waits look this often whether the program is to stop.
const SLICE: Duration = Duration::from_millis(100);
/// A connection that lasted less than this was no recovery: the count goes on.
const STABLE: Duration = Duration::from_secs(5);
/// So often in a row a server may turn us down in a way that could pass, before it has ever
/// taken the stream.
const UNCERTAIN_REFUSALS: u32 = 5;
/// So often it may say a clear no once it has taken the stream: it may be starting up.
const LATE_REFUSALS: u32 = 3;
/// With recovery a network output gives up on a silent peer after this, in microseconds.
const STALL_US: &str = "10000000";

/// The options of the muxer itself; everything else goes to the output.
const OWN: [&str; 16] = [
    "fifo_format",
    "format_opts",
    "queue_size",
    "drop_pkts_on_overflow",
    "restart_with_keyframe",
    "attempt_recovery",
    "max_recovery_attempts",
    "recovery_wait_time",
    "recovery_wait_streamtime",
    "recover_any_error",
    "timeshift",
    "reconnect",
    "reconnect_delay_max",
    "reconnect_max_retries",
    "use_fifo",
    "fifo_options",
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wait {
    Fixed(Duration),
    /// 1, 2, 4 ... seconds up to this.
    Doubling(Duration),
}

#[derive(Clone, Debug, PartialEq)]
struct Config {
    queue_size: usize,
    drop_on_overflow: bool,
    restart_with_keyframe: bool,
    recover: bool,
    any_error: bool,
    /// 0: no limit.
    max_attempts: u32,
    wait: Wait,
    stream_time: bool,
    /// `-reconnect 1`: stop when the server does not want the stream.
    heed_refusals: bool,
}

/// What an error says about trying again.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Refusal {
    /// Nothing: the network failed, or nobody is there.
    No,
    /// The server hung up on us, or the name is taken: a wrong key, or a passing state.
    Perhaps,
    /// Wrong credentials, no such application.
    Clear,
}

impl Refusal {
    /// `early`: the output was open, but not for long.
    fn of(e: &Error, early: bool) -> Refusal {
        use std::io::ErrorKind::*;
        let Error::Io(e) = e else { return Refusal::No };
        match e.kind() {
            PermissionDenied => Refusal::Clear,
            ResourceBusy | ConnectionAborted => Refusal::Perhaps,
            // (the server closed the connection)
            BrokenPipe if early => Refusal::Perhaps,
            _ => Refusal::No,
        }
    }

    /// How many in a row are too many. `proven`: the server has taken the stream before.
    fn limit(self, proven: bool) -> Option<u32> {
        match (self, proven) {
            (Refusal::Clear, false) => Some(1),
            (Refusal::Clear, true) => Some(LATE_REFUSALS),
            (Refusal::Perhaps, false) => Some(UNCERTAIN_REFUSALS),
            _ => None,
        }
    }
}

fn is_live(format: &str, url: &str) -> bool {
    let scheme = url.split_once("://").map(|(s, _)| s.to_ascii_lowercase());
    matches!(scheme.as_deref(), Some("rtmp" | "rtmps" | "srt" | "rtsp" | "rtsps" | "icecast")) || format == "whip"
}

/// An SRT output that waits for its receiver: whoever calls may leave again.
fn is_served(url: &str, opts: &Options) -> bool {
    let query = url.split_once('?').map_or("", |(_, q)| q);
    let mode = query.split('&').filter_map(|p| p.strip_prefix("mode=")).next_back().or(opts.get("mode"));
    url.starts_with("srt:") && matches!(mode, Some("listener" | "1"))
}

/// `-reconnect 1` on an output that is a live stream.
pub(crate) fn wants_reconnect(format: &str, url: &str, opts: &Options) -> Result<bool> {
    Ok(is_live(format, url) && flag(opts, "reconnect", false)?)
}

fn invalid(key: &str, v: &str) -> Error {
    Error::arg(format!("fifo: invalid value '{v}' for option '{key}'"))
}

fn flag(opts: &Options, key: &str, default: bool) -> Result<bool> {
    match opts.get(key).map(str::trim) {
        None => Ok(default),
        Some("1" | "true" | "yes" | "on" | "y" | "enable" | "enabled") => Ok(true),
        Some("0" | "false" | "no" | "off" | "n" | "disable" | "disabled") => Ok(false),
        Some(v) => Err(invalid(key, v)),
    }
}

fn number(opts: &Options, key: &str, least: u32) -> Result<Option<u32>> {
    opts.get(key).map(|v| v.trim().parse().ok().filter(|n| *n >= least).ok_or_else(|| invalid(key, v))).transpose()
}

fn duration(opts: &Options, key: &str) -> Result<Option<Duration>> {
    opts.get(key)
        .map(|v| {
            duration_us(v)
                .and_then(|us| u64::try_from(us).ok())
                .map(Duration::from_micros)
                .ok_or_else(|| invalid(key, v))
        })
        .transpose()
}

impl Config {
    fn parse(opts: &Options, live: bool) -> Result<Config> {
        if duration(opts, "timeshift")?.is_some_and(|d| !d.is_zero()) {
            return Err(Error::unsupported("fifo: the option 'timeshift' is not supported"));
        }
        let wait = match (duration(opts, "recovery_wait_time")?, live) {
            (Some(d), _) => Wait::Fixed(d),
            (None, true) => {
                Wait::Doubling(Duration::from_secs(number(opts, "reconnect_delay_max", 0)?.unwrap_or(120) as u64))
            }
            (None, false) => Wait::Fixed(Duration::from_secs(5)),
        };
        let retries = if live { number(opts, "reconnect_max_retries", 0)? } else { None };
        let c = Config {
            queue_size: number(opts, "queue_size", 1)?.unwrap_or(if live { 500 } else { 60 }) as usize,
            drop_on_overflow: flag(opts, "drop_pkts_on_overflow", live)?,
            restart_with_keyframe: flag(opts, "restart_with_keyframe", live)?,
            recover: flag(opts, "attempt_recovery", live)?,
            any_error: flag(opts, "recover_any_error", live)?,
            max_attempts: number(opts, "max_recovery_attempts", 0)?.or(retries).unwrap_or(0),
            wait,
            stream_time: flag(opts, "recovery_wait_streamtime", false)?,
            heed_refusals: live,
        };
        if c.stream_time && !c.drop_on_overflow {
            return Err(Error::arg(
                "fifo: recovery_wait_streamtime can be turned on only when drop_pkts_on_overflow is also turned on",
            ));
        }
        Ok(c)
    }

    /// How long to wait before attempt `n` (counted from 0).
    fn delay(&self, n: u32) -> Duration {
        match (n, self.wait) {
            (0, _) => Duration::ZERO,
            (_, Wait::Fixed(d)) => d,
            (n, Wait::Doubling(max)) => Duration::from_secs(1 << (n - 1).min(16)).min(max),
        }
    }

    fn recoverable(&self, e: &Error) -> bool {
        let own_fault = match e {
            Error::Io(e) => e.kind() == std::io::ErrorKind::InvalidInput,
            _ => true,
        };
        self.recover && !interrupted() && (self.any_error || !own_fault)
    }
}

enum Item {
    Packet(Packet),
    Firsts(Vec<(usize, i64)>),
}

#[derive(Default)]
struct Queue {
    items: VecDeque<Item>,
    /// Nothing more will come.
    closed: bool,
    /// The queue was emptied because it was full.
    overflowed: bool,
    /// The thread is gone.
    done: bool,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wait for a change, but not for long.
    fn wait<'a>(&self, q: MutexGuard<'a, Queue>, limit: Duration) -> MutexGuard<'a, Queue> {
        self.changed.wait_timeout(q, limit).unwrap_or_else(|e| e.into_inner()).0
    }
}

/// Says that the thread ended, however it did.
struct Farewell(Arc<Shared>);
impl Drop for Farewell {
    fn drop(&mut self) {
        self.0.lock().done = true;
        self.0.changed.notify_all();
    }
}

/// An output, and what counts its bytes.
type Opened = (Box<dyn Muxer>, Option<Arc<AtomicU64>>);

/// What it takes to open the output, any number of times.
struct Target {
    desc: &'static FormatDesc,
    url: String,
    options: Options,
    streams: Vec<Stream>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
}

impl Target {
    fn open(&self, out: Option<Output>) -> Result<Opened> {
        let (mut m, meter) = if self.desc.no_file && out.is_none() {
            (create_inner(self.desc, &self.url, &self.options)?, None)
        } else {
            let mut out = match out {
                Some(o) => o,
                None => Output::create_with(&self.url, &self.options)?,
            };
            let meter = out.meter();
            (super::create_on(self.desc, out, &self.options)?, Some(meter))
        };
        if !self.chapters.is_empty() {
            m.set_chapters(&self.chapters);
        }
        m.write_header(&self.streams, &self.metadata)?;
        Ok((m, meter))
    }
}

struct Worker {
    target: Target,
    config: Config,
    shared: Arc<Shared>,
    size: Arc<AtomicU64>,
    /// Bytes written before the current connection.
    before: u64,
    out: Option<Opened>,
    opened: Instant,
    attempts: u32,
    /// Refusals in a row.
    refusals: u32,
    /// A connection has lasted.
    proven: bool,
    next: Instant,
    /// With `recovery_wait_streamtime`: the time of the first packet since the last failure.
    stream_start: Option<i64>,
    until_key: bool,
    last: Option<Error>,
}

fn say(level: u8, text: std::fmt::Arguments) {
    crate::log::emit(level, &format!("{} {text}", crate::fail::ctx("fifo")));
}

impl Worker {
    /// The output failed with `e`. An error if that is final.
    fn failed(&mut self, e: Error) -> Result<()> {
        let mut early = false;
        if let Some((m, meter)) = self.out.take() {
            self.before += meter.map_or(0, |m| m.load(Ordering::Relaxed));
            drop(m);
            early = self.opened.elapsed() < STABLE;
            if !early {
                self.attempts = 0;
                self.refusals = 0;
                self.proven = true;
            }
        }
        if !self.config.recoverable(&e) {
            return Err(e);
        }
        if self.config.heed_refusals {
            let refusal = Refusal::of(&e, early);
            self.refusals = if refusal == Refusal::No { 0 } else { self.refusals + 1 };
            if refusal.limit(self.proven).is_some_and(|n| self.refusals >= n) {
                let times = match self.refusals {
                    1 => String::new(),
                    n => format!(" ({n} times in a row)"),
                };
                say(
                    crate::log::ERROR,
                    format_args!(
                        "The server does not take the stream{times}, giving up. Check the URL, the stream key and \
                         the credentials."
                    ),
                );
                return Err(e);
            }
        }
        if self.config.max_attempts > 0 && self.attempts >= self.config.max_attempts {
            say(
                crate::log::ERROR,
                format_args!("Maximal number of {} recovery attempts reached.", self.config.max_attempts),
            );
            return Err(e);
        }
        let delay = self.config.delay(self.attempts);
        let when = match delay.as_secs_f32() {
            0.0 => String::new(),
            s => format!(" in {s} s"),
        };
        let text = e.to_string();
        let text = text.strip_prefix("I/O error: ").unwrap_or(&text);
        say(crate::log::WARNING, format_args!("{text}; trying again{when}"));
        self.next = Instant::now() + delay;
        self.stream_start = None;
        self.last = Some(e);
        Ok(())
    }

    fn open(&mut self) -> Result<()> {
        match self.target.open(None) {
            Ok(o) => {
                self.out = Some(o);
                self.opened = Instant::now();
                if self.last.take().is_some() {
                    self.until_key = self.config.restart_with_keyframe;
                    say(crate::log::WARNING, format_args!("Recovery successful"));
                }
                Ok(())
            }
            Err(e) => self.failed(e),
        }
    }

    /// Between two attempts. False: the end.
    fn pause(&mut self, holding: bool) -> bool {
        loop {
            if interrupted() {
                return false;
            }
            let stream_time = self.config.stream_time && self.attempts > 0;
            let left = self.next.saturating_duration_since(Instant::now());
            if left.is_zero() && !stream_time {
                return true;
            }
            let shared = self.shared.clone();
            let mut q = shared.lock();
            if self.config.drop_on_overflow {
                // a live stream does not wait
                for item in q.items.drain(..) {
                    let Item::Packet(p) = item else { continue };
                    let Some(t) = p.dts_or_pts().map(|t| rescale(t, p.time_base, Rational::MICROS)) else { continue };
                    let start = *self.stream_start.get_or_insert(t);
                    if stream_time && t - start >= self.config.delay(self.attempts).as_micros() as i64 {
                        return true;
                    }
                }
                if q.closed {
                    return false;
                }
            } else if q.closed && q.items.is_empty() && !holding {
                return false;
            }
            drop(shared.wait(q, if stream_time { SLICE } else { left.min(SLICE) }));
        }
    }

    fn wanted(&mut self, p: &Packet) -> bool {
        if self.until_key {
            let video = |s: &Stream| s.media_type() == MediaType::Video && !s.disposition.attached_pic;
            let any = self.target.streams.iter().any(video);
            if any && !(p.key && self.target.streams.get(p.stream_index).is_some_and(video)) {
                return false;
            }
            self.until_key = false;
        }
        true
    }

    fn run(mut self) -> Result<()> {
        let shared = self.shared.clone();
        let _farewell = Farewell(shared.clone());
        // what was being written when the output failed
        let mut again: Option<Item> = None;
        self.open()?;
        loop {
            if self.out.is_none() {
                if !self.pause(again.is_some()) {
                    // the end of a stream that nobody receives
                    return match self.last.take() {
                        Some(e) if !interrupted() => Err(e),
                        _ => Ok(()),
                    };
                }
                self.attempts += 1;
                self.open()?;
                continue;
            }
            let item = match again.take() {
                Some(i) => Some(i),
                None => {
                    let mut q = shared.lock();
                    if q.items.is_empty() && !q.closed {
                        drop(q);
                        if let Some(Err(e)) = self.out.as_mut().map(|(m, _)| m.idle()) {
                            self.failed(e)?;
                            continue;
                        }
                        q = shared.lock();
                    }
                    while q.items.is_empty() && !q.closed {
                        q = shared.wait(q, SLICE);
                    }
                    if std::mem::take(&mut q.overflowed) {
                        self.until_key |= self.config.restart_with_keyframe;
                    }
                    let item = q.items.pop_front();
                    drop(q);
                    shared.changed.notify_all();
                    item
                }
            };
            if let Some(Item::Packet(p)) = &item {
                if !self.wanted(p) {
                    continue;
                }
            }
            let Some((muxer, meter)) = self.out.as_mut() else { continue };
            let r = match &item {
                Some(Item::Packet(p)) => muxer.write_packet(p),
                Some(Item::Firsts(f)) => {
                    muxer.first_timestamps(f);
                    Ok(())
                }
                None => return muxer.write_trailer(),
            };
            if let Some(m) = meter {
                self.size.store(self.before + m.load(Ordering::Relaxed), Ordering::Relaxed);
            }
            if let Err(e) = r {
                if !self.config.drop_on_overflow {
                    again = item;
                }
                self.failed(e)?;
            }
        }
    }
}

pub struct FifoMuxer {
    config: Config,
    target: Option<Target>,
    shared: Arc<Shared>,
    size: Arc<AtomicU64>,
    thread: Option<std::thread::JoinHandle<Result<()>>>,
    time_bases: Vec<Option<Rational>>,
    dropped: u64,
}

impl FifoMuxer {
    /// `desc`: the format behind the queue. `live`: with the settings of `-reconnect 1`.
    pub(crate) fn new(desc: &'static FormatDesc, url: &str, opts: &Options, live: bool) -> Result<FifoMuxer> {
        let mut config = Config::parse(opts, live)?;
        config.heed_refusals &= !is_served(url, opts);
        let mut options = Options::new();
        for (k, v) in opts.iter().filter(|(k, _)| !OWN.contains(k)) {
            options.set(k, v);
        }
        for (k, v) in dict(opts.get("format_opts")).iter() {
            options.set(k, v);
        }
        if config.recover && is_live(desc.name, url) && !options.contains("rw_timeout") {
            // a server that is gone without a word must be noticed
            options.set("rw_timeout", STALL_US);
        }
        let target = Target {
            desc,
            url: url.to_string(),
            options,
            streams: Vec::new(),
            metadata: Metadata::new(),
            chapters: Vec::new(),
        };
        Ok(FifoMuxer {
            config,
            target: Some(target),
            shared: Default::default(),
            size: Default::default(),
            thread: None,
            time_bases: Vec::new(),
            dropped: 0,
        })
    }

    /// Counts the bytes written, all connections together.
    pub(crate) fn meter(&self) -> Arc<AtomicU64> {
        self.size.clone()
    }

    fn push(&mut self, item: Item) -> Result<()> {
        let shared = self.shared.clone();
        let mut q = shared.lock();
        while q.items.len() >= self.config.queue_size && !q.done {
            if self.config.drop_on_overflow {
                if self.dropped == 0 {
                    say(crate::log::WARNING, format_args!("The queue is full, dropping packets"));
                }
                self.dropped += q.items.len() as u64;
                q.items.clear();
                q.overflowed = true;
            } else {
                q = shared.wait(q, SLICE);
            }
        }
        if q.done {
            drop(q);
            return self.join();
        }
        q.items.push_back(item);
        drop(q);
        shared.changed.notify_all();
        Ok(())
    }

    /// The verdict of the thread; nothing (more) once that is known.
    fn join(&mut self) -> Result<()> {
        match self.thread.take().map(|t| t.join()) {
            None => Ok(()),
            Some(Ok(r)) => r,
            Some(Err(_)) => Err(Error::invalid("fifo: the output thread failed")),
        }
    }
}

impl Drop for FifoMuxer {
    fn drop(&mut self) {
        // given up in the middle: the thread must not wait for more
        let mut q = self.shared.lock();
        q.closed = true;
        drop(q);
        self.shared.changed.notify_all();
    }
}

/// `-f fifo` where the engine does not look behind the name itself (an output of `tee`).
pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let desc = inner_format(opts.get("fifo_format"), out.name())?;
    if desc.name == "fifo" {
        return Err(Error::arg("fifo: the format behind the queue cannot be fifo"));
    }
    Ok(Box::new(FifoMuxer::new(desc, out.name(), opts, false)?))
}

impl Muxer for FifoMuxer {
    fn set_chapters(&mut self, chapters: &[Chapter]) {
        if let Some(t) = &mut self.target {
            t.chapters = chapters.to_vec();
        }
    }

    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let Some(mut target) = self.target.take() else { return Ok(()) };
        target.streams = streams.to_vec();
        target.metadata = metadata.clone();
        if !target.desc.no_file {
            // Into the void first: what the format cannot take is an error now, and the
            // clocks of its streams are known.
            let (m, _) = target.open(Some(Output::null(&target.url)))?;
            self.time_bases = (0..streams.len()).map(|i| m.time_base(i)).collect();
        }
        let now = Instant::now();
        let worker = Worker {
            target,
            config: self.config.clone(),
            shared: self.shared.clone(),
            size: self.size.clone(),
            before: 0,
            out: None,
            opened: now,
            attempts: 0,
            refusals: 0,
            proven: false,
            next: now,
            stream_start: None,
            until_key: false,
            last: None,
        };
        let thread = std::thread::Builder::new().name("fifo".into()).spawn(move || worker.run())?;
        self.thread = Some(thread);
        Ok(())
    }

    fn first_timestamps(&mut self, firsts: &[(usize, i64)]) {
        // (an error comes back with the next packet)
        self.shared.lock().items.push_back(Item::Firsts(firsts.to_vec()));
    }

    fn time_base(&self, stream: usize) -> Option<Rational> {
        self.time_bases.get(stream).copied().flatten()
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        self.push(Item::Packet(packet.clone()))
    }

    fn write_trailer(&mut self) -> Result<()> {
        self.shared.lock().closed = true;
        self.shared.changed.notify_all();
        if self.dropped > 0 {
            say(crate::log::WARNING, format_args!("{} packets were dropped from the full queue", self.dropped));
        }
        self.join()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(pairs: &[(&str, &str)]) -> Options {
        let mut o = Options::new();
        for (k, v) in pairs {
            o.set(*k, *v);
        }
        o
    }

    #[test]
    fn settings() {
        // ffmpeg's defaults
        let c = Config::parse(&Options::new(), false).unwrap();
        assert_eq!((c.queue_size, c.drop_on_overflow, c.recover, c.max_attempts), (60, false, false, 0));
        assert_eq!(c.wait, Wait::Fixed(Duration::from_secs(5)));
        // -reconnect 1
        let c = Config::parse(&opts(&[("reconnect_delay_max", "5"), ("reconnect_max_retries", "9")]), true).unwrap();
        assert!(c.drop_on_overflow && c.restart_with_keyframe && c.recover && c.any_error);
        assert_eq!(c.max_attempts, 9);
        let waits: Vec<u64> = (0..6).map(|n| c.delay(n).as_secs()).collect();
        assert_eq!(waits, [0, 1, 2, 4, 5, 5]);
        // the explicit options win
        let c = Config::parse(&opts(&[("recovery_wait_time", "0.5"), ("drop_pkts_on_overflow", "0")]), true).unwrap();
        assert_eq!((c.delay(3), c.drop_on_overflow), (Duration::from_millis(500), false));
        for bad in
            [("queue_size", "0"), ("attempt_recovery", "maybe"), ("recovery_wait_time", "-1"), ("timeshift", "2")]
        {
            assert!(Config::parse(&opts(&[bad]), false).is_err(), "{bad:?}");
        }
        assert!(Config::parse(&opts(&[("recovery_wait_streamtime", "1")]), false).is_err());
        // what the RTMP protocol reports, and what the network does
        use std::io::ErrorKind::*;
        let of = |k: std::io::ErrorKind, early| Refusal::of(&Error::Io(k.into()), early);
        assert_eq!(of(PermissionDenied, false).limit(false), Some(1));
        assert_eq!(of(PermissionDenied, false).limit(true), Some(LATE_REFUSALS));
        for (kind, early) in [(ConnectionAborted, false), (ResourceBusy, false), (BrokenPipe, true)] {
            assert_eq!(of(kind, early).limit(false), Some(UNCERTAIN_REFUSALS));
            assert_eq!(of(kind, early).limit(true), None);
        }
        for kind in [ConnectionRefused, ConnectionReset, TimedOut, BrokenPipe, Other, HostUnreachable] {
            assert_eq!(of(kind, false).limit(false), None);
        }
        assert!(wants_reconnect("flv", "rtmp://h/a/b", &opts(&[("reconnect", "1")])).unwrap());
        assert!(!wants_reconnect("flv", "rtmp://h/a/b", &Options::new()).unwrap());
        assert!(wants_reconnect("flv", "srt://h:9", &opts(&[("reconnect", "1")])).unwrap());
        assert!(is_served("srt://:9?latency=1&mode=listener", &Options::new()));
        assert!(is_served("srt://:9", &opts(&[("mode", "listener")])));
        assert!(!is_served("srt://h:9?mode=caller", &opts(&[("mode", "listener")])));
        assert!(wants_reconnect("whip", "https://h/a", &opts(&[("reconnect", "1")])).unwrap());
        assert!(!wants_reconnect("mp4", "https://h/a", &opts(&[("reconnect", "1")])).unwrap());
        assert!(!wants_reconnect("mp4", "out.flv", &opts(&[("reconnect", "1")])).unwrap());
    }
}
