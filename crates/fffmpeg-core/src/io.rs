//! Buffered byte I/O used by demuxers and muxers.
//!
//! [`Input`] is a buffered reader that works on files, memory and non-seekable
//! streams (stdin / pipes). [`Output`] is the matching writer.
use crate::error::{Error, Result};
use crate::options::Options;
use std::fs::File;
use std::io::{self, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;

enum Source {
    File(File),
    Mem(Cursor<Vec<u8>>),
    Stream(Box<dyn Read + Send + Sync>),
    /// A seekable reader that is not a local file (HTTP with range requests, ...).
    Seekable(Box<dyn ReadSeek>),
    Null,
}

/// A seekable byte source provided by a protocol handler.
pub trait ReadSeek: Read + Seek + Send + Sync {}
impl<T: Read + Seek + Send + Sync> ReadSeek for T {}

/// Opens a URL of a registered scheme. The options carry protocol settings
/// (`rw_timeout`, `user_agent`, `headers`, ...); unknown keys must be ignored.
pub type ProtocolOpenFn = fn(url: &str, options: &Options) -> Result<Input>;

static PROTOCOLS: RwLock<Vec<(&'static str, ProtocolOpenFn)>> = RwLock::new(Vec::new());

/// Register a handler for `scheme://` URLs (`http`, `https`, ...). Later registrations win.
pub fn register_protocol(scheme: &'static str, open: ProtocolOpenFn) {
    let mut g = PROTOCOLS.write().unwrap_or_else(|e| e.into_inner());
    g.retain(|(s, _)| *s != scheme);
    g.push((scheme, open));
}

/// The schemes that have a registered handler.
pub fn registered_protocols() -> Vec<&'static str> {
    PROTOCOLS.read().unwrap_or_else(|e| e.into_inner()).iter().map(|(s, _)| *s).collect()
}

/// The scheme of a URL (`https` for `https://host/x`), lower-cased. `None` for plain paths.
pub fn url_scheme(url: &str) -> Option<String> {
    let (scheme, _) = url.split_once("://")?;
    let ok = !scheme.is_empty()
        && scheme.as_bytes()[0].is_ascii_alphabetic()
        && scheme.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
    ok.then(|| scheme.to_ascii_lowercase())
}

/// Opens an output URL of a registered scheme. The options carry protocol settings
/// (`listen`, `timeout`, `send_buffer_size`, ...); unknown keys must be ignored.
pub type OutputOpenFn = fn(url: &str, options: &Options) -> Result<Output>;

static OUTPUT_PROTOCOLS: RwLock<Vec<(&'static str, OutputOpenFn)>> = RwLock::new(Vec::new());

/// Register a handler for writing to `scheme://` URLs (`tcp`, `unix`, ...). Later registrations win.
pub fn register_output_protocol(scheme: &'static str, open: OutputOpenFn) {
    let mut g = OUTPUT_PROTOCOLS.write().unwrap_or_else(|e| e.into_inner());
    g.retain(|(s, _)| *s != scheme);
    g.push((scheme, open));
}

/// The schemes that have a registered output handler.
pub fn registered_output_protocols() -> Vec<&'static str> {
    OUTPUT_PROTOCOLS.read().unwrap_or_else(|e| e.into_inner()).iter().map(|(s, _)| *s).collect()
}

/// Schemes that are also recognised without `//` (`unix:/tmp/sock`, `tcp:host:port`), as
/// ffmpeg does. The list is closed so that Windows drive letters and odd file names are
/// never mistaken for a protocol.
const COLON_SCHEMES: &[&str] = &["unix", "tcp", "concat"];

/// The protocol that serves `url`: the scheme of `scheme://...`, or one of the few schemes
/// that work without the slashes (`unix:path`). `None` for plain paths and `file:`.
pub fn protocol_of(url: &str) -> Option<String> {
    if let Some(s) = url_scheme(url) {
        return (s != "file").then_some(s);
    }
    let (scheme, _) = url.split_once(':')?;
    COLON_SCHEMES.iter().find(|s| s.eq_ignore_ascii_case(scheme)).map(|s| s.to_string())
}

/// Is this a URL served by a network protocol (anything with a scheme other than `file`)?
pub fn is_network_url(url: &str) -> bool {
    url_scheme(url).is_some_and(|s| s != "file")
}

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// The user asked the program to stop (Ctrl-C): protocols stop waiting for a peer. Input
/// that is being waited for ends; output that was begun is finished.
pub fn interrupt() {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

/// Was [`interrupt`] called?
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

/// Buffered, optionally seekable byte source.
pub struct Input {
    src: Source,
    buf: Vec<u8>,
    /// Read cursor inside `buf`.
    rpos: usize,
    /// End of valid data inside `buf`.
    wend: usize,
    /// Stream offset of `buf[0]`.
    buf_pos: u64,
    seekable: bool,
    size: Option<u64>,
    name: String,
    at_eof: bool,
}

const IN_BUF: usize = 128 * 1024;
/// From this size on [`Output::write_pieces`] goes around the buffer.
const OUT_DIRECT: usize = 256 * 1024;

/// The part of `url` after `scheme:` (ASCII case-insensitive), when it has that scheme.
fn strip_scheme<'a>(url: &'a str, scheme: &str) -> Option<&'a str> {
    let (head, rest) = url.split_once(':')?;
    head.eq_ignore_ascii_case(scheme).then_some(rest)
}

/// The `concat:` protocol: the bytes of several inputs, one after the other, as one input
/// (`concat:a.ts|b.ts`). Seekable when every part is.
struct ConcatReader {
    /// (input, offset of its first byte in the whole, size)
    parts: Vec<(Input, u64, u64)>,
    pos: u64,
    total: u64,
}

impl Read for ConcatReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            let pos = self.pos;
            let Some((input, start, _)) = self.parts.iter_mut().find(|(_, start, size)| pos < start + size) else {
                return Ok(0);
            };
            if input.tell() != pos - *start {
                input.seek(pos - *start).map_err(to_io)?;
            }
            let n = Input::read(input, buf).map_err(to_io)?;
            if n == 0 && !buf.is_empty() {
                // A part shorter than announced (it shrank): continue with the next one.
                let end = self.parts.iter().map(|(_, s, z)| s + z).find(|e| *e > pos).unwrap_or(self.total);
                self.pos = end;
                continue;
            }
            self.pos += n as u64;
            return Ok(n);
        }
    }
}

impl Seek for ConcatReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(p) => p as i128,
            SeekFrom::Current(d) => self.pos as i128 + d as i128,
            SeekFrom::End(d) => self.total as i128 + d as i128,
        };
        if target < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "negative seek"));
        }
        self.pos = target as u64;
        Ok(self.pos)
    }
}

/// The parts of a `concat:` URL that cannot seek: read one after the other.
struct ChainReader {
    parts: std::collections::VecDeque<Input>,
}

impl Read for ChainReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while let Some(front) = self.parts.front_mut() {
            let n = Input::read(front, buf).map_err(to_io)?;
            if n > 0 || buf.is_empty() {
                return Ok(n);
            }
            self.parts.pop_front();
        }
        Ok(0)
    }
}

fn open_concat(url: &str, list: &str, options: &Options) -> Result<Input> {
    let names: Vec<&str> = list.split('|').filter(|n| !n.is_empty()).collect();
    if names.is_empty() {
        return Err(Error::arg(format!("{url}: the concat protocol needs at least one input")));
    }
    let mut inputs = Vec::with_capacity(names.len());
    for name in names {
        if strip_scheme(name, "concat").is_some() {
            return Err(Error::arg(format!("{url}: concat inputs cannot be nested")));
        }
        inputs.push(Input::open_with(name, options)?);
    }
    if inputs.iter().all(|i| i.is_seekable() && i.size().is_some()) {
        let mut parts = Vec::with_capacity(inputs.len());
        let mut total = 0u64;
        for i in inputs {
            let size = i.size().unwrap_or(0);
            parts.push((i, total, size));
            total += size;
        }
        Ok(Input::from_seekable(Box::new(ConcatReader { parts, pos: 0, total }), Some(total), url))
    } else {
        Ok(Input::from_reader(Box::new(ChainReader { parts: inputs.into() }), url))
    }
}

/// Is this URL the standard input / output pipe?
pub fn is_pipe_url(url: &str) -> bool {
    matches!(url, "-" | "pipe:" | "fd:" | "pipe:0" | "pipe:1" | "/dev/stdin" | "/dev/stdout")
}

/// Is this URL a byte stream rather than a named local file: the standard pipes, or a URL
/// of a protocol (`tcp://`, `unix:`, `http://`, ...)? Formats that work on file names
/// (image sequences) leave such URLs to their piped counterparts.
pub fn is_stream_url(url: &str) -> bool {
    is_pipe_url(url) || protocol_of(url).is_some()
}

impl Input {
    fn with_source(src: Source, seekable: bool, size: Option<u64>, name: String) -> Input {
        Input { src, buf: vec![0u8; IN_BUF], rpos: 0, wend: 0, buf_pos: 0, seekable, size, name, at_eof: false }
    }

    /// Open a file, stdin for `-` / `pipe:0`, or a URL of a registered protocol.
    pub fn open(url: &str) -> Result<Input> {
        Input::open_with(url, &Options::new())
    }

    /// Like [`Input::open`], passing protocol options (`rw_timeout`, `user_agent`, ...) to
    /// the protocol handler. Local files ignore them.
    pub fn open_with(url: &str, options: &Options) -> Result<Input> {
        if is_pipe_url(url) {
            return Ok(Input::from_reader(Box::new(io::stdin()), if url == "-" { "fd:" } else { "pipe:0" }));
        }
        if let Some(list) = strip_scheme(url, "concat") {
            return open_concat(url, list, options);
        }
        if let Some(scheme) = protocol_of(url) {
            let handler = {
                let g = PROTOCOLS.read().unwrap_or_else(|e| e.into_inner());
                g.iter().find(|(s, _)| *s == scheme).map(|(_, f)| *f)
            };
            return match handler {
                Some(open) => open(url, options),
                None => Err(Error::not_found(format!("{url}: the '{scheme}' protocol is not available in this build"))),
            };
        }
        let path = url.strip_prefix("file://").or_else(|| url.strip_prefix("file:")).unwrap_or(url);
        let f = File::open(path).map_err(|e| Error::Io(io::Error::new(e.kind(), format!("{path}: {e}"))))?;
        let meta = f.metadata()?;
        let regular = meta.is_file();
        Ok(Input::with_source(Source::File(f), regular, regular.then_some(meta.len()), url.to_string()))
    }

    pub fn from_memory(data: Vec<u8>, name: &str) -> Input {
        let size = data.len() as u64;
        Input::with_source(Source::Mem(Cursor::new(data)), true, Some(size), name.to_string())
    }

    /// Wrap a seekable reader that is not a local file. `size` is the total length when known.
    pub fn from_seekable(r: Box<dyn ReadSeek>, size: Option<u64>, name: &str) -> Input {
        Input::with_source(Source::Seekable(r), true, size, name.to_string())
    }

    /// Wrap a non-seekable stream.
    pub fn from_reader(r: Box<dyn Read + Send + Sync>, name: &str) -> Input {
        Input::with_source(Source::Stream(r), false, None, name.to_string())
    }

    /// An input with no bytes: for demuxers that do not read a single file (lavfi, image sequences).
    pub fn null(name: &str) -> Input {
        Input::with_source(Source::Null, false, Some(0), name.to_string())
    }

    /// The URL / file name this input was opened with.
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn is_seekable(&self) -> bool {
        self.seekable
    }
    /// Total size in bytes, when known.
    pub fn size(&self) -> Option<u64> {
        self.size
    }
    /// Current read position.
    pub fn tell(&self) -> u64 {
        self.buf_pos + self.rpos as u64
    }
    /// Bytes left until the end, when the size is known.
    pub fn remaining(&self) -> Option<u64> {
        self.size.map(|s| s.saturating_sub(self.tell()))
    }

    fn raw_read(&mut self, out_start: usize) -> io::Result<usize> {
        let dst = &mut self.buf[out_start..];
        loop {
            let r = match &mut self.src {
                Source::File(f) => f.read(dst),
                Source::Mem(c) => c.read(dst),
                Source::Stream(s) => s.read(dst),
                Source::Seekable(s) => s.read(dst),
                Source::Null => Ok(0),
            };
            match r {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(self.stream_error(e)),
                other => return other,
            }
        }
    }

    /// Give the errors of a raw stream (socket, pipe) a readable form: an expired receive
    /// timeout arrives as `WouldBlock` or `TimedOut` with a platform-specific text.
    fn stream_error(&self, e: io::Error) -> io::Error {
        if !matches!(self.src, Source::Stream(_)) {
            return e;
        }
        match e.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => {
                io::Error::new(io::ErrorKind::TimedOut, format!("{}: timed out waiting for data", self.name))
            }
            io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted => {
                io::Error::new(e.kind(), format!("{}: connection reset by peer", self.name))
            }
            _ => e,
        }
    }

    /// Make sure at least `n` bytes are buffered (fewer only at EOF). Returns the available count.
    fn fill(&mut self, n: usize) -> Result<usize> {
        let avail = self.wend - self.rpos;
        if avail >= n {
            return Ok(avail);
        }
        // compact
        if self.rpos > 0 {
            self.buf.copy_within(self.rpos..self.wend, 0);
            self.buf_pos += self.rpos as u64;
            self.wend -= self.rpos;
            self.rpos = 0;
        }
        if self.buf.len() < n {
            self.buf.resize(n.next_power_of_two().max(IN_BUF), 0);
        }
        while self.wend < n && !self.at_eof {
            let got = self.raw_read(self.wend)?;
            if got == 0 {
                self.at_eof = true;
                break;
            }
            self.wend += got;
        }
        Ok(self.wend - self.rpos)
    }

    /// Look at the next `n` bytes without consuming them. Shorter at EOF.
    pub fn peek(&mut self, n: usize) -> Result<&[u8]> {
        let avail = self.fill(n)?;
        let n = n.min(avail);
        Ok(&self.buf[self.rpos..self.rpos + n])
    }

    /// The bytes already buffered ahead of the read position (no I/O).
    pub fn buffered(&self) -> &[u8] {
        &self.buf[self.rpos..self.wend]
    }

    /// True when no more bytes can be read.
    pub fn is_eof(&mut self) -> bool {
        matches!(self.peek(1), Ok(b) if b.is_empty())
    }

    /// Read up to `out.len()` bytes; 0 means EOF.
    pub fn read(&mut self, out: &mut [u8]) -> Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let avail = self.wend - self.rpos;
        if avail == 0 {
            // Large reads bypass the buffer.
            if out.len() >= IN_BUF && !self.at_eof {
                self.buf_pos += self.rpos as u64;
                self.rpos = 0;
                self.wend = 0;
                let r = loop {
                    let r = match &mut self.src {
                        Source::File(f) => f.read(out),
                        Source::Mem(c) => c.read(out),
                        Source::Stream(s) => s.read(out),
                        Source::Seekable(s) => s.read(out),
                        Source::Null => Ok(0),
                    };
                    match r {
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(self.stream_error(e).into()),
                        Ok(n) => break n,
                    }
                };
                if r == 0 {
                    self.at_eof = true;
                }
                self.buf_pos += r as u64;
                return Ok(r);
            }
            if self.fill(1)? == 0 {
                return Ok(0);
            }
        }
        let avail = self.wend - self.rpos;
        let n = avail.min(out.len());
        out[..n].copy_from_slice(&self.buf[self.rpos..self.rpos + n]);
        self.rpos += n;
        Ok(n)
    }

    /// Fill `out` completely or fail with [`Error::Eof`].
    pub fn read_exact(&mut self, out: &mut [u8]) -> Result<()> {
        let mut done = 0;
        while done < out.len() {
            let n = self.read(&mut out[done..])?;
            if n == 0 {
                return Err(Error::Eof);
            }
            done += n;
        }
        Ok(())
    }

    /// Read a payload that consists of pieces of the given sizes, each into a vector of its
    /// own ([`Error::Eof`] if it is cut short). From a file that is one system call and no
    /// copy besides the kernel's.
    pub fn read_vecs(&mut self, sizes: &[usize]) -> Result<Vec<Vec<u8>>> {
        let total = sizes.iter().try_fold(0usize, |a, n| a.checked_add(*n)).unwrap_or(usize::MAX);
        if self.remaining().is_some_and(|rem| self.seekable && total as u64 > rem) {
            return Err(Error::Eof);
        }
        let buffered = self.wend - self.rpos;
        let direct = matches!(self.src, Source::File(_)) && !self.at_eof && total.saturating_sub(buffered) >= IN_BUF;
        if !direct {
            return sizes.iter().map(|n| self.read_vec(*n)).collect();
        }
        let mut out = Vec::with_capacity(sizes.len());
        for n in sizes {
            let mut v = Vec::new();
            v.try_reserve_exact(*n).map_err(|_| Error::invalid("allocation too large"))?;
            // SAFETY: the capacity is there and `u8` has no invalid values; the vectors are
            // only handed out when all of their bytes have been read.
            #[allow(clippy::uninit_vec)]
            unsafe {
                v.set_len(*n)
            };
            out.push(v);
        }
        // what is buffered first
        let mut skip = 0;
        for v in out.iter_mut() {
            let take = (self.wend - self.rpos).min(v.len());
            v[..take].copy_from_slice(&self.buf[self.rpos..self.rpos + take]);
            self.rpos += take;
            skip += take;
        }
        self.buf_pos += self.rpos as u64;
        (self.rpos, self.wend) = (0, 0);
        let mut slices: Vec<io::IoSliceMut<'_>> = out.iter_mut().map(|v| io::IoSliceMut::new(v)).collect();
        let mut left = &mut slices[..];
        io::IoSliceMut::advance_slices(&mut left, skip);
        while !left.is_empty() {
            let Source::File(f) = &mut self.src else { unreachable!() };
            match f.read_vectored(left) {
                Ok(0) => {
                    self.at_eof = true;
                    return Err(Error::Eof);
                }
                Ok(n) => {
                    self.buf_pos += n as u64;
                    io::IoSliceMut::advance_slices(&mut left, n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(self.stream_error(e).into()),
            }
        }
        drop(slices);
        Ok(out)
    }

    /// Read exactly `n` bytes into a new vector ([`Error::Eof`] if short).
    pub fn read_vec(&mut self, n: usize) -> Result<Vec<u8>> {
        // Guard against absurd allocations from corrupt size fields.
        if let Some(rem) = self.remaining() {
            if self.seekable && n as u64 > rem {
                return Err(Error::Eof);
            }
        }
        let mut v = Vec::new();
        v.try_reserve_exact(n).map_err(|_| Error::invalid("allocation too large"))?;
        // What is already buffered first, then straight from the source into the vector's
        // spare capacity: large payloads (raw video) are neither zeroed nor copied twice.
        let take = (self.wend - self.rpos).min(n);
        v.extend_from_slice(&self.buf[self.rpos..self.rpos + take]);
        self.rpos += take;
        if n - v.len() >= IN_BUF && !self.at_eof {
            self.buf_pos += self.rpos as u64;
            self.rpos = 0;
            self.wend = 0;
            let want = (n - v.len()) as u64;
            let got = match &mut self.src {
                Source::File(f) => f.take(want).read_to_end(&mut v),
                Source::Mem(c) => c.take(want).read_to_end(&mut v),
                Source::Stream(s) => s.take(want).read_to_end(&mut v),
                Source::Seekable(s) => s.take(want).read_to_end(&mut v),
                Source::Null => Ok(0),
            };
            // A failed read leaves what it did deliver in `v`; the stream position is lost
            // with the error, which ends the input.
            let got = got.map_err(|e| self.stream_error(e))? as u64;
            self.buf_pos += got;
            if got < want {
                self.at_eof = true;
                return Err(Error::Eof);
            }
            return Ok(v);
        }
        let done = v.len();
        v.resize(n, 0);
        self.read_exact(&mut v[done..])?;
        Ok(v)
    }

    /// Read up to `n` bytes (shorter at EOF).
    pub fn read_up_to(&mut self, n: usize) -> Result<Vec<u8>> {
        // Neither zeroed first nor, for what is as long as an audio packet of many
        // channels, copied through the buffer: what is buffered, then the source
        // straight into the vector.
        const DIRECT: usize = 32 * 1024;
        let mut v = Vec::new();
        v.try_reserve_exact(n).map_err(|_| Error::invalid("allocation too large"))?;
        while v.len() < n {
            let want = n - v.len();
            let avail = self.wend - self.rpos;
            if avail > 0 {
                let take = avail.min(want);
                v.extend_from_slice(&self.buf[self.rpos..self.rpos + take]);
                self.rpos += take;
            } else if want >= DIRECT && !self.at_eof {
                self.buf_pos += self.rpos as u64;
                self.rpos = 0;
                self.wend = 0;
                let before = v.len();
                let r = match &mut self.src {
                    Source::File(f) => f.take(want as u64).read_to_end(&mut v),
                    Source::Mem(c) => c.take(want as u64).read_to_end(&mut v),
                    Source::Stream(s) => s.take(want as u64).read_to_end(&mut v),
                    Source::Seekable(s) => s.take(want as u64).read_to_end(&mut v),
                    Source::Null => Ok(0),
                };
                // what a failed read did deliver is in `v` and counts for the position
                self.buf_pos += (v.len() - before) as u64;
                r.map_err(|e| self.stream_error(e))?;
                if v.len() < n {
                    self.at_eof = true;
                    break;
                }
            } else if self.fill(1)? == 0 {
                break;
            }
        }
        Ok(v)
    }

    pub fn read_to_end(&mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut tmp = vec![0u8; IN_BUF];
        loop {
            let n = self.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&tmp[..n]);
        }
        Ok(out)
    }

    /// Read bytes up to and including `delim` (at most `max` bytes). Empty at EOF.
    pub fn read_until(&mut self, delim: u8, max: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        while out.len() < max {
            if self.rpos == self.wend && self.fill(1)? == 0 {
                break;
            }
            let chunk = &self.buf[self.rpos..self.wend];
            let limit = chunk.len().min(max - out.len());
            match chunk[..limit].iter().position(|&b| b == delim) {
                Some(i) => {
                    out.extend_from_slice(&chunk[..=i]);
                    self.rpos += i + 1;
                    break;
                }
                None => {
                    out.extend_from_slice(&chunk[..limit]);
                    self.rpos += limit;
                }
            }
        }
        Ok(out)
    }

    /// Read a text line without the trailing `\n` / `\r\n`. `None` at EOF.
    pub fn read_line(&mut self) -> Result<Option<String>> {
        let mut raw = self.read_until(b'\n', 1 << 20)?;
        if raw.is_empty() {
            return Ok(None);
        }
        if raw.last() == Some(&b'\n') {
            raw.pop();
        }
        if raw.last() == Some(&b'\r') {
            raw.pop();
        }
        Ok(Some(String::from_utf8_lossy(&raw).into_owned()))
    }

    /// Skip `n` bytes forward.
    pub fn skip(&mut self, n: u64) -> Result<()> {
        let avail = (self.wend - self.rpos) as u64;
        if n <= avail {
            self.rpos += n as usize;
            return Ok(());
        }
        if self.seekable {
            return self.seek(self.tell() + n);
        }
        let mut left = n - avail;
        self.rpos = self.wend;
        while left > 0 {
            let got = self.fill(1)?;
            if got == 0 {
                return Err(Error::Eof);
            }
            let take = (got as u64).min(left) as usize;
            self.rpos += take;
            left -= take as u64;
        }
        Ok(())
    }

    /// Seek to an absolute position. Non-seekable inputs only support positions
    /// still inside the buffer, or forward skips.
    pub fn seek(&mut self, pos: u64) -> Result<()> {
        let buf_end = self.buf_pos + self.wend as u64;
        if pos >= self.buf_pos && pos <= buf_end {
            self.rpos = (pos - self.buf_pos) as usize;
            return Ok(());
        }
        if !self.seekable {
            if pos > buf_end {
                return self.skip(pos - self.tell());
            }
            return Err(Error::unsupported(format!("cannot seek backwards in non-seekable input '{}'", self.name)));
        }
        match &mut self.src {
            Source::File(f) => {
                f.seek(SeekFrom::Start(pos))?;
            }
            Source::Mem(c) => {
                c.seek(SeekFrom::Start(pos))?;
            }
            Source::Seekable(s) => {
                s.seek(SeekFrom::Start(pos))?;
            }
            _ => return Err(Error::unsupported("seek")),
        }
        self.buf_pos = pos;
        self.rpos = 0;
        self.wend = 0;
        self.at_eof = false;
        Ok(())
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8> {
        if self.rpos < self.wend {
            let b = self.buf[self.rpos];
            self.rpos += 1;
            return Ok(b);
        }
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }
    #[inline]
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        if self.wend - self.rpos >= N {
            let mut a = [0u8; N];
            a.copy_from_slice(&self.buf[self.rpos..self.rpos + N]);
            self.rpos += N;
            return Ok(a);
        }
        let mut a = [0u8; N];
        self.read_exact(&mut a)?;
        Ok(a)
    }
    pub fn read_tag(&mut self) -> Result<[u8; 4]> {
        self.arr::<4>()
    }
    pub fn read_u16be(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.arr()?))
    }
    pub fn read_u16le(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    pub fn read_i16be(&mut self) -> Result<i16> {
        Ok(i16::from_be_bytes(self.arr()?))
    }
    pub fn read_i16le(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.arr()?))
    }
    pub fn read_u24be(&mut self) -> Result<u32> {
        let a: [u8; 3] = self.arr()?;
        Ok(u32::from_be_bytes([0, a[0], a[1], a[2]]))
    }
    pub fn read_u24le(&mut self) -> Result<u32> {
        let a: [u8; 3] = self.arr()?;
        Ok(u32::from_le_bytes([a[0], a[1], a[2], 0]))
    }
    pub fn read_u32be(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.arr()?))
    }
    pub fn read_u32le(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    pub fn read_i32be(&mut self) -> Result<i32> {
        Ok(i32::from_be_bytes(self.arr()?))
    }
    pub fn read_i32le(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.arr()?))
    }
    pub fn read_u64be(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.arr()?))
    }
    pub fn read_u64le(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    pub fn read_i64be(&mut self) -> Result<i64> {
        Ok(i64::from_be_bytes(self.arr()?))
    }
    pub fn read_i64le(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.arr()?))
    }
    pub fn read_f32be(&mut self) -> Result<f32> {
        Ok(f32::from_be_bytes(self.arr()?))
    }
    pub fn read_f32le(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.arr()?))
    }
    pub fn read_f64be(&mut self) -> Result<f64> {
        Ok(f64::from_be_bytes(self.arr()?))
    }
    pub fn read_f64le(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.arr()?))
    }
}

impl Read for Input {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        Input::read(self, buf).map_err(to_io)
    }
}

impl Seek for Input {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(p) => p as i128,
            SeekFrom::Current(d) => self.tell() as i128 + d as i128,
            SeekFrom::End(d) => match self.size {
                Some(s) => s as i128 + d as i128,
                None => return Err(io::Error::new(io::ErrorKind::Unsupported, "size unknown")),
            },
        };
        if target < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "negative seek"));
        }
        Input::seek(self, target as u64).map_err(to_io)?;
        Ok(self.tell())
    }
}

fn to_io(e: Error) -> io::Error {
    match e {
        Error::Io(e) => e,
        Error::Eof => io::Error::new(io::ErrorKind::UnexpectedEof, "eof"),
        other => io::Error::new(io::ErrorKind::Other, other.to_string()),
    }
}

enum Sink {
    File(BufWriter<File>),
    /// A buffer that a [`Flusher`] can empty.
    Shared(SharedSink),
    Mem(Cursor<Vec<u8>>),
    Stream(Box<dyn Write + Send>),
    Null,
}

/// What a buffer that is shared with a [`Flusher`] writes to.
enum Below {
    File(File),
    Stream(Box<dyn Write + Send>),
}

impl Write for Below {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        match self {
            Below::File(f) => f.write(data),
            Below::Stream(s) => s.write(data),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Below::File(f) => f.flush(),
            Below::Stream(s) => s.flush(),
        }
    }
}

/// The buffer, and whether anything was written since it was last emptied.
struct Held {
    to: BufWriter<Below>,
    fresh: bool,
}

impl Held {
    fn write(&mut self, data: &[u8]) -> io::Result<()> {
        self.fresh = true;
        self.to.write_all(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.fresh = false;
        self.to.flush()
    }
}

type SharedSink = std::sync::Arc<std::sync::Mutex<Held>>;

fn sink(s: &SharedSink) -> std::sync::MutexGuard<'_, Held> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}

/// Hands on what an [`Output`] has buffered, for whoever knows that nothing more is there for
/// now, but does not hold the output itself.
#[derive(Clone)]
pub struct Flusher(SharedSink);

impl Flusher {
    pub fn flush(&self) -> Result<()> {
        let mut s = sink(&self.0);
        if s.fresh {
            s.flush()?;
        }
        Ok(())
    }
}

/// Buffered, optionally seekable byte sink.
pub struct Output {
    sink: Sink,
    pos: u64,
    /// Highest position written so far.
    end: u64,
    seekable: bool,
    name: String,
    /// Told how long the output is, see [`Output::meter`].
    meter: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
}

fn shared(size: usize, below: Below) -> Sink {
    Sink::Shared(std::sync::Arc::new(std::sync::Mutex::new(Held {
        to: BufWriter::with_capacity(size, below),
        fresh: false,
    })))
}

impl Output {
    /// Create (truncate) a file, use stdout for `-` / `pipe:1`, or open a URL of a registered
    /// output protocol.
    pub fn create(url: &str) -> Result<Output> {
        Output::create_with(url, &Options::new())
    }

    /// Like [`Output::create`], passing protocol options (`listen`, `timeout`, ...) to the
    /// protocol handler. Local files ignore them.
    pub fn create_with(url: &str, options: &Options) -> Result<Output> {
        if url == "pipe:2" {
            // `-progress pipe:2`: the standard error stream, unbuffered like ffmpeg's
            return Ok(Output::from_writer(Box::new(io::stderr()), "pipe:2"));
        }
        if let Some(scheme) = protocol_of(url) {
            let handler = {
                let g = OUTPUT_PROTOCOLS.read().unwrap_or_else(|e| e.into_inner());
                g.iter().find(|(s, _)| *s == scheme).map(|(_, f)| *f)
            };
            return match handler {
                Some(open) => open(url, options),
                None => Err(Error::not_found(format!(
                    "{url}: the '{scheme}' protocol is not available for output in this build"
                ))),
            };
        }
        if is_pipe_url(url) {
            return Ok(Output::buffered(Box::new(io::stdout()), 256 * 1024, "pipe:1"));
        }
        let path = url.strip_prefix("file:").unwrap_or(url);
        let f = File::create(path).map_err(|e| Error::Io(io::Error::new(e.kind(), format!("{path}: {e}"))))?;
        let seekable = f.metadata().map(|m| m.is_file()).unwrap_or(false);
        // (somebody reads at the other end of a pipe that has a name)
        let sink = match seekable {
            true => Sink::File(BufWriter::with_capacity(1 << 20, f)),
            false => shared(256 * 1024, Below::File(f)),
        };
        Ok(Output { sink, pos: 0, end: 0, seekable, name: url.to_string(), meter: None })
    }

    /// In-memory output; retrieve the bytes with [`Output::into_memory`].
    pub fn memory() -> Output {
        Output {
            sink: Sink::Mem(Cursor::new(Vec::new())),
            pos: 0,
            end: 0,
            seekable: true,
            name: "memory".into(),
            meter: None,
        }
    }

    /// Writes to `w` in blocks of up to `size` bytes (0: `w` gathers them itself), and what is there when a [`Flusher`] says so.
    pub fn buffered(w: Box<dyn Write + Send>, size: usize, name: &str) -> Output {
        let sink = shared(size, Below::Stream(w));
        Output { sink, pos: 0, end: 0, seekable: false, name: name.to_string(), meter: None }
    }

    /// The means to empty the buffer from elsewhere. `None`: the output does not collect data, or
    /// is a file, whose readers can wait; with `files` that has one, too.
    pub fn flusher(&mut self, files: bool) -> Option<Flusher> {
        if files && matches!(self.sink, Sink::File(_)) {
            let Sink::File(f) = std::mem::replace(&mut self.sink, Sink::Null) else { unreachable!() };
            // (nothing has been written yet, or it goes out here)
            let size = f.capacity();
            self.sink = match f.into_inner() {
                Ok(f) => shared(size, Below::File(f)),
                Err(e) => Sink::File(e.into_inner()),
            };
        }
        match &self.sink {
            Sink::Shared(s) => Some(Flusher(s.clone())),
            _ => None,
        }
    }

    pub fn from_writer(w: Box<dyn Write + Send>, name: &str) -> Output {
        Output { sink: Sink::Stream(w), pos: 0, end: 0, seekable: false, name: name.to_string(), meter: None }
    }

    /// Discards everything. For muxers that manage their own files (image sequences, HLS).
    pub fn null(name: &str) -> Output {
        Output { sink: Sink::Null, pos: 0, end: 0, seekable: false, name: name.to_string(), meter: None }
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn is_seekable(&self) -> bool {
        self.seekable
    }
    /// Was this made by [`Output::null`] (nothing is written anywhere)?
    pub fn is_null(&self) -> bool {
        matches!(self.sink, Sink::Null)
    }
    /// Current write position.
    pub fn tell(&self) -> u64 {
        self.pos
    }
    /// Total bytes in the output so far (highest position written).
    pub fn len(&self) -> u64 {
        self.end
    }
    /// A counter that follows [`Output::len`], for whoever is not the one that writes.
    pub fn meter(&mut self) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        self.meter.get_or_insert_with(Default::default).clone()
    }
    pub fn is_empty(&self) -> bool {
        self.end == 0
    }

    pub fn write(&mut self, data: &[u8]) -> Result<()> {
        match &mut self.sink {
            Sink::File(f) => f.write_all(data)?,
            Sink::Shared(s) => sink(s).write(data)?,
            Sink::Mem(c) => c.write_all(data)?,
            Sink::Stream(s) => s.write_all(data)?,
            Sink::Null => {}
        }
        self.advance(data.len());
        Ok(())
    }

    /// `n` more bytes have been written.
    fn advance(&mut self, n: usize) {
        self.pos += n as u64;
        if self.pos > self.end {
            self.end = self.pos;
            if let Some(m) = &self.meter {
                m.store(self.end, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// [`Output::write`] of several pieces that follow each other. Long ones go to a file in
    /// one system call, without a copy into the buffer.
    pub fn write_pieces(&mut self, pieces: &[&[u8]]) -> Result<()> {
        let total: usize = pieces.iter().map(|p| p.len()).sum();
        let Sink::File(f) = &mut self.sink else { return pieces.iter().try_for_each(|p| self.write(p)) };
        if total < OUT_DIRECT {
            return pieces.iter().try_for_each(|p| self.write(p));
        }
        f.flush()?;
        let mut slices: Vec<io::IoSlice<'_>> = pieces.iter().map(|p| io::IoSlice::new(p)).collect();
        let mut left = &mut slices[..];
        io::IoSlice::advance_slices(&mut left, 0);
        while !left.is_empty() {
            match f.get_mut().write_vectored(left) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero).into()),
                Ok(n) => io::IoSlice::advance_slices(&mut left, n),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
        self.advance(total);
        Ok(())
    }

    /// Seek to an absolute position (seekable outputs only).
    pub fn seek(&mut self, pos: u64) -> Result<()> {
        if pos == self.pos {
            return Ok(());
        }
        match &mut self.sink {
            Sink::File(f) if self.seekable => {
                f.seek(SeekFrom::Start(pos))?;
            }
            Sink::Shared(s) if self.seekable => {
                let mut s = sink(s);
                s.flush()?;
                if let Below::File(f) = s.to.get_mut() {
                    f.seek(SeekFrom::Start(pos))?;
                }
            }
            Sink::Mem(c) => {
                c.seek(SeekFrom::Start(pos))?;
            }
            _ => return Err(Error::unsupported(format!("output '{}' is not seekable", self.name))),
        }
        self.pos = pos;
        Ok(())
    }

    /// Seek to the end of everything written so far.
    pub fn seek_end(&mut self) -> Result<()> {
        self.seek(self.end)
    }

    pub fn flush(&mut self) -> Result<()> {
        match &mut self.sink {
            Sink::File(f) => f.flush()?,
            Sink::Shared(s) => sink(s).flush()?,
            Sink::Mem(_) | Sink::Null => {}
            Sink::Stream(s) => s.flush()?,
        }
        Ok(())
    }

    /// For [`Output::memory`] outputs: the written bytes.
    pub fn into_memory(self) -> Option<Vec<u8>> {
        match self.sink {
            Sink::Mem(c) => Some(c.into_inner()),
            _ => None,
        }
    }

    pub fn put_u8(&mut self, v: u8) -> Result<()> {
        self.write(&[v])
    }
    pub fn put_tag(&mut self, t: &[u8; 4]) -> Result<()> {
        self.write(t)
    }
    pub fn put_u16be(&mut self, v: u16) -> Result<()> {
        self.write(&v.to_be_bytes())
    }
    pub fn put_u16le(&mut self, v: u16) -> Result<()> {
        self.write(&v.to_le_bytes())
    }
    pub fn put_u24be(&mut self, v: u32) -> Result<()> {
        self.write(&v.to_be_bytes()[1..])
    }
    pub fn put_u24le(&mut self, v: u32) -> Result<()> {
        self.write(&v.to_le_bytes()[..3])
    }
    pub fn put_u32be(&mut self, v: u32) -> Result<()> {
        self.write(&v.to_be_bytes())
    }
    pub fn put_u32le(&mut self, v: u32) -> Result<()> {
        self.write(&v.to_le_bytes())
    }
    pub fn put_u64be(&mut self, v: u64) -> Result<()> {
        self.write(&v.to_be_bytes())
    }
    pub fn put_u64le(&mut self, v: u64) -> Result<()> {
        self.write(&v.to_le_bytes())
    }
}

impl Write for Output {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        Output::write(self, buf).map_err(to_io)?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Output::flush(self).map_err(to_io)
    }
}

impl Seek for Output {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(p) => p as i128,
            SeekFrom::Current(d) => self.pos as i128 + d as i128,
            SeekFrom::End(d) => self.end as i128 + d as i128,
        };
        if target < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "negative seek"));
        }
        Output::seek(self, target as u64).map_err(to_io)?;
        Ok(self.pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn input_basics() {
        let data: Vec<u8> = (0..=255u8).cycle().take(300_000).collect();
        let mut i = Input::from_memory(data.clone(), "mem");
        assert_eq!(i.peek(4).unwrap(), &[0, 1, 2, 3]);
        assert_eq!(i.read_u32be().unwrap(), 0x00010203);
        i.skip(200_000).unwrap();
        assert_eq!(i.tell(), 200_004);
        assert_eq!(i.read_u8().unwrap(), data[200_004]);
        i.seek(10).unwrap();
        assert_eq!(i.read_u16le().unwrap(), 0x0b0a);
        i.seek(299_999).unwrap();
        assert_eq!(i.read_u8().unwrap(), data[299_999]);
        assert!(i.read_u8().unwrap_err().is_eof());
    }
    #[test]
    fn a_flusher_empties_the_buffer() {
        #[derive(Clone, Default)]
        struct Seen(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl Write for Seen {
            fn write(&mut self, d: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(d);
                Ok(d.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let seen = Seen::default();
        let mut o = Output::buffered(Box::new(seen.clone()), 100, "t");
        let f = o.flusher(false).unwrap();
        o.write(b"abc").unwrap();
        assert!(seen.0.lock().unwrap().is_empty());
        f.flush().unwrap();
        assert_eq!(&seen.0.lock().unwrap()[..], b"abc");
        assert_eq!(o.tell(), 3);
        assert!(Output::memory().flusher(true).is_none());
    }

    #[test]
    fn a_file_with_a_flusher() {
        let p = std::env::temp_dir().join(format!("fff-flusher-{}", std::process::id()));
        let mut o = Output::create(&p.to_string_lossy()).unwrap();
        assert!(o.flusher(false).is_none());
        let f = o.flusher(true).unwrap();
        o.write(b"0123456789").unwrap();
        f.flush().unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"0123456789");
        o.seek(2).unwrap();
        o.write(b"xy").unwrap();
        o.seek_end().unwrap();
        o.write(b"!").unwrap();
        drop((o, f));
        assert_eq!(std::fs::read(&p).unwrap(), b"01xy456789!");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn reads_of_up_to_a_length() {
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7 + i / 251) as u8).collect();
        // a reader that hands out a few bytes at a time, as a pipe may
        struct Slow(std::io::Cursor<Vec<u8>>);
        impl Read for Slow {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                let n = out.len().min(40_000);
                self.0.read(&mut out[..n])
            }
        }
        for stream in [false, true] {
            let mut i = if stream {
                Input::from_reader(Box::new(Slow(std::io::Cursor::new(data.clone()))), "t")
            } else {
                Input::from_memory(data.clone(), "t")
            };
            let mut at = 0;
            // short, through the buffer, straight from the source, and past the end
            for n in [10, 5000, 98_304, 1, 40_000, 131_072, 100_000] {
                let got = i.read_up_to(n).unwrap();
                let want = &data[at..(at + n).min(data.len())];
                assert!(got == want, "{n} bytes at {at}, stream {stream}");
                at += got.len();
                assert_eq!(i.tell(), at as u64);
            }
            assert_eq!(at, data.len());
            assert!(i.read_up_to(10).unwrap().is_empty());
        }
    }

    #[test]
    fn non_seekable() {
        let data: Vec<u8> = (0..=255u8).cycle().take(300_000).collect();
        let mut i = Input::from_reader(Box::new(Cursor::new(data.clone())), "pipe");
        assert_eq!(i.peek(16).unwrap().len(), 16);
        i.seek(4).unwrap();
        assert_eq!(i.read_u8().unwrap(), 4);
        i.seek(250_000).unwrap();
        assert_eq!(i.read_u8().unwrap(), data[250_000]);
        assert!(i.seek(0).is_err());
    }
    #[test]
    fn pieces_are_written_in_order() {
        let path = std::env::temp_dir().join(format!("fffmpeg-write-pieces-{}", std::process::id()));
        let long = vec![7u8; 400_000];
        let mut o = Output::create(path.to_str().unwrap()).unwrap();
        o.write(b"head").unwrap();
        o.write_pieces(&[b"", b"ab", &long, b"cd"]).unwrap();
        o.write_pieces(&[b"e", b"f"]).unwrap();
        assert_eq!((o.tell(), o.len()), (400_010, 400_010));
        o.flush().unwrap();
        assert!(std::fs::read(&path).unwrap() == [b"headab", &long[..], b"cdef"].concat());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn pieces_are_read_like_the_whole() {
        let data: Vec<u8> = (0..1_000_000u32).map(|i| (i ^ i >> 9) as u8).collect();
        let path = std::env::temp_dir().join(format!("fffmpeg-read-vecs-{}", std::process::id()));
        std::fs::write(&path, &data).unwrap();
        for sizes in [[600_000, 150_000, 150_000], [10, 0, 5], [200_000, 7, 300_000]] {
            for from in [0usize, 6, 99_000] {
                let mut i = Input::open(path.to_str().unwrap()).unwrap();
                i.read_vec(from).unwrap();
                let v = i.read_vecs(&sizes).unwrap();
                assert_eq!(v.iter().map(Vec::len).collect::<Vec<_>>(), sizes);
                let n: usize = sizes.iter().sum();
                assert!(v.concat() == data[from..from + n], "{sizes:?} from {from}");
                assert_eq!(i.tell(), (from + n) as u64);
                assert!(i.read_vec(9).unwrap() == data[from + n..from + n + 9]);
                assert!(matches!(i.read_vecs(&[900_000, 200_000]), Err(Error::Eof)));
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn concat_protocol() {
        let dir = std::env::temp_dir().join(format!("fffmpeg-core-concat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a.bin"), dir.join("b.bin"));
        std::fs::write(&a, b"hello ").unwrap();
        std::fs::write(&b, b"world").unwrap();
        let url = format!("concat:{}|{}", a.display(), b.display());
        let mut i = Input::open(&url).unwrap();
        assert!(i.is_seekable());
        assert_eq!(i.size(), Some(11));
        assert_eq!(i.read_to_end().unwrap(), b"hello world");
        i.seek(4).unwrap();
        assert_eq!(i.read_vec(4).unwrap(), b"o wo");
        assert!(Input::open("concat:").is_err());
        assert!(Input::open(&format!("concat:{}|/nonexistent/x", a.display())).is_err());
        assert_eq!(protocol_of("concat:a.ts|b.ts").as_deref(), Some("concat"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn protocols_of_urls() {
        assert_eq!(protocol_of("tcp://127.0.0.1:9?listen").as_deref(), Some("tcp"));
        assert_eq!(protocol_of("TCP://h:9").as_deref(), Some("tcp"));
        assert_eq!(protocol_of("tcp:h:9").as_deref(), Some("tcp"));
        assert_eq!(protocol_of("unix:/tmp/s.sock").as_deref(), Some("unix"));
        assert_eq!(protocol_of("unix:///tmp/s.sock").as_deref(), Some("unix"));
        assert_eq!(protocol_of("https://example.com/a.mp4").as_deref(), Some("https"));
        // Plain paths, file: URLs, drive letters and unknown prefixes are not protocols.
        for path in ["a.mp4", "/tmp/a:b.mp4", "file:a.mp4", "file:///a.mp4", "C:\\v\\a.mp4", "c:/v/a.mp4", "http:a"] {
            assert_eq!(protocol_of(path), None, "{path}");
        }
        assert!(is_stream_url("-") && is_stream_url("pipe:0") && is_stream_url("unix:/x") && !is_stream_url("x.png"));
        // No handler: a clear error instead of creating a file named like the URL.
        let err = Output::create("nosuchproto://host/x").err().unwrap();
        assert!(matches!(err, Error::NotFound(_)), "{err}");
    }
    #[test]
    fn output_mem() {
        let mut o = Output::memory();
        o.put_u32be(0).unwrap();
        o.write(b"abcd").unwrap();
        o.seek(0).unwrap();
        o.put_u32be(8).unwrap();
        o.seek_end().unwrap();
        o.put_u8(1).unwrap();
        assert_eq!(o.into_memory().unwrap(), vec![0, 0, 0, 8, b'a', b'b', b'c', b'd', 1]);
    }
}
