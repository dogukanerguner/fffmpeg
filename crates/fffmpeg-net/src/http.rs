//! HTTP / HTTPS input: a seekable, reconnecting reader built on range requests.
//!
//! Option names and semantics follow ffmpeg's `http` protocol:
//!
//! | option | meaning |
//! |---|---|
//! | `rw_timeout` (`timeout`) | socket connect / read / write timeout in microseconds |
//! | `user_agent` | `User-Agent` header (default `fffmpeg/<version>`) |
//! | `headers` | extra request headers, `\r\n` separated |
//! | `referer` | `Referer` header |
//! | `cookies` | newline separated `Set-Cookie` style lines (`name=value; path=/; domain=example.com`) |
//! | `reconnect` | 1: reconnect on any read error including timeouts; 0: never; unset: up to 3 attempts on dropped connections |
//! | `reconnect_streamed` | also reconnect resources that do not support range requests |
//! | `reconnect_delay_max` | give up when the next back-off delay would exceed this many seconds (default 120) |
//! | `reconnect_max_retries` | upper bound on reconnection attempts per failure |
//! | `http_persistent` | 0 sends `Connection: close` (default 1: keep-alive) |
//! | `seekable` | -1 auto (default), 0 never use range requests for seeking, 1 assume they work |
//! | `http_proxy` | `http://host:port` proxy (the `http_proxy` / `no_proxy` environment variables are honoured for non-local hosts) |
use crate::base64;
use crate::log::{verbose, warning};
use crate::transport::{RawResponse, Transport, TransportConfig};
use crate::url::{host_of, path_of, split_userinfo};
use fffmpeg_core::{Error, Input, Options, Result};
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::Arc;
use std::time::Duration;

/// Forward seeks up to this distance read and discard instead of opening a new request.
const SKIP_AHEAD: u64 = 512 * 1024;
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Debug, PartialEq)]
struct Cookie {
    pair: String,
    domain: Option<String>,
    path: Option<String>,
}

/// Protocol settings parsed from the input options.
#[derive(Clone, Debug)]
pub struct HttpOptions {
    pub rw_timeout: Option<Duration>,
    pub user_agent: String,
    pub headers: Vec<(String, String)>,
    pub referer: Option<String>,
    cookies: Vec<Cookie>,
    /// `None`: default policy (bounded retries on dropped connections only).
    pub reconnect: Option<bool>,
    pub reconnect_streamed: bool,
    pub reconnect_delay_max: Duration,
    pub reconnect_max_retries: Option<u32>,
    pub persistent: bool,
    pub seekable: Option<bool>,
    pub proxy: Option<String>,
    /// `tls_verify`, `ca_file`; `None`: verify against the bundled roots.
    pub tls: Option<Arc<rustls::ClientConfig>>,
}

impl Default for HttpOptions {
    fn default() -> Self {
        HttpOptions {
            rw_timeout: None,
            user_agent: default_user_agent(),
            headers: Vec::new(),
            referer: None,
            cookies: Vec::new(),
            reconnect: None,
            reconnect_streamed: false,
            reconnect_delay_max: Duration::from_secs(120),
            reconnect_max_retries: None,
            persistent: true,
            seekable: None,
            proxy: None,
            tls: None,
        }
    }
}

/// The default `User-Agent`: the tool name and version, nothing about the host or user.
pub fn default_user_agent() -> String {
    format!("fffmpeg/{}", env!("CARGO_PKG_VERSION"))
}

fn parse_headers(s: &str) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    // Shells rarely produce real CR LF; accept the two-character escapes as well.
    let s = s.replace("\\r\\n", "\n").replace("\\n", "\n");
    for line in s.split(['\r', '\n']) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(Error::arg(format!(
                "invalid header line '{line}' in option 'headers' (expected 'Name: value')"
            )));
        };
        let k = k.trim();
        if k.is_empty() || !k.bytes().all(|b| b.is_ascii_graphic() && b != b':') {
            return Err(Error::arg(format!("invalid header name '{k}' in option 'headers'")));
        }
        out.push((k.to_string(), v.trim().to_string()));
    }
    Ok(out)
}

fn parse_cookies(s: &str) -> Vec<Cookie> {
    let mut out = Vec::new();
    for line in s.replace("\\n", "\n").split(['\r', '\n']) {
        let mut parts = line.split(';').map(str::trim).filter(|p| !p.is_empty());
        let Some(pair) = parts.next().filter(|p| p.contains('=')) else { continue };
        let mut c = Cookie { pair: pair.to_string(), domain: None, path: None };
        for attr in parts {
            if let Some((k, v)) = attr.split_once('=') {
                match k.trim().to_ascii_lowercase().as_str() {
                    "domain" => c.domain = Some(v.trim().trim_start_matches('.').to_ascii_lowercase()),
                    "path" => c.path = Some(v.trim().to_string()),
                    _ => {}
                }
            }
        }
        out.push(c);
    }
    out
}

fn tri_state(o: &Options, key: &str) -> Result<Option<bool>> {
    Ok(match o.get_parsed::<i64>(key) {
        Ok(None) => None,
        Ok(Some(v)) if v < 0 => None,
        Ok(Some(v)) => Some(v != 0),
        Err(_) => Some(o.get_bool(key, false)),
    })
}

impl HttpOptions {
    pub fn from_options(o: &Options) -> Result<HttpOptions> {
        let mut h = HttpOptions::default();
        let micros = |key: &str| -> Result<Option<Duration>> {
            Ok(o.get_parsed::<i64>(key)?.filter(|v| *v > 0).map(|v| Duration::from_micros(v as u64)))
        };
        h.rw_timeout = match micros("rw_timeout")? {
            Some(t) => Some(t),
            None => micros("timeout")?,
        };
        if let Some(ua) = o.get("user_agent").or_else(|| o.get("user-agent")) {
            h.user_agent = ua.to_string();
        }
        if let Some(s) = o.get("headers") {
            h.headers = parse_headers(s)?;
        }
        h.referer = o.get("referer").filter(|s| !s.is_empty()).map(str::to_string);
        if let Some(s) = o.get("cookies") {
            h.cookies = parse_cookies(s);
        }
        h.reconnect = tri_state(o, "reconnect")?;
        h.reconnect_streamed = o.get_bool("reconnect_streamed", false);
        if let Some(s) = o.get_parsed::<f64>("reconnect_delay_max")? {
            h.reconnect_delay_max = Duration::from_secs_f64(s.clamp(0.0, 4294.0));
        }
        h.reconnect_max_retries = o.get_parsed::<i64>("reconnect_max_retries")?.filter(|v| *v >= 0).map(|v| v as u32);
        h.persistent = o.get_bool("http_persistent", true);
        h.seekable = match tri_state(o, "seekable")? {
            Some(v) => Some(v),
            None => tri_state(o, "http_seekable")?,
        };
        h.proxy = o.get("http_proxy").filter(|s| !s.is_empty()).map(str::to_string);
        if ["tls_verify", "verify", "ca_file", "cafile"].iter().any(|k| o.get(k).is_some()) {
            h.tls = Some(crate::tls::client(o)?);
        }
        Ok(h)
    }

    fn cookie_header(&self, url: &str) -> Option<String> {
        if self.cookies.is_empty() {
            return None;
        }
        let host = host_of(url);
        let path = path_of(url);
        let list: Vec<&str> = self
            .cookies
            .iter()
            .filter(|c| c.domain.as_deref().is_none_or(|d| host == d || host.ends_with(&format!(".{d}"))))
            .filter(|c| c.path.as_deref().is_none_or(|p| path.starts_with(p)))
            .map(|c| c.pair.as_str())
            .collect();
        (!list.is_empty()).then(|| list.join("; "))
    }
}

fn percent_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let hex = |c: u8| (c as char).to_digit(16).map(|v| v as u8);
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h << 4 | l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

/// One HTTP response with its body positioned at `start` of the resource.
pub struct Response {
    pub status: u16,
    /// The URL after redirects.
    pub final_url: String,
    /// Offset of the first body byte within the resource.
    pub start: u64,
    /// Total size of the resource, when the server told us.
    pub total: Option<u64>,
    /// Number of body bytes that will follow, when known.
    pub body_len: Option<u64>,
    /// The server honoured the range request or advertises `Accept-Ranges: bytes`.
    pub ranges: bool,
    pub body: Box<dyn Read + Send + Sync>,
}

/// A connection pool plus request settings. Cheap to clone; clones share connections.
#[derive(Clone)]
pub struct HttpClient {
    transport: Arc<Transport>,
    opts: Arc<HttpOptions>,
}

fn is_timeout(kind: io::ErrorKind) -> bool {
    matches!(kind, io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock)
}

fn connection_error(url: &str, e: io::Error) -> io::Error {
    let kind = if is_timeout(e.kind()) { io::ErrorKind::TimedOut } else { e.kind() };
    let what = if is_timeout(e.kind()) { "connection timed out" } else { "connection failed" };
    io::Error::new(kind, format!("{}: {what}: {e}", split_userinfo(url).0))
}

fn status_error(url: &str, code: u16, text: &str) -> io::Error {
    let kind = match code {
        404 | 410 => io::ErrorKind::NotFound,
        401 | 403 => io::ErrorKind::PermissionDenied,
        _ => io::ErrorKind::Other,
    };
    let text = if text.is_empty() { String::new() } else { format!(" {text}") };
    io::Error::new(kind, format!("{url}: server returned HTTP {code}{text}"))
}

/// Has the server answered with this status?
pub(crate) fn is_status(e: &io::Error, code: u16) -> bool {
    e.to_string().contains(&format!("server returned HTTP {code}"))
}

/// Was this error produced by an HTTP status (as opposed to the transport)?
fn is_status_error(e: &io::Error) -> bool {
    e.to_string().contains("server returned HTTP")
}

impl HttpClient {
    pub fn new(opts: HttpOptions) -> Result<HttpClient> {
        if let Some(p) = &opts.proxy {
            if !p.starts_with("http://") {
                return Err(Error::arg(format!(
                    "invalid value '{p}' for option 'http_proxy' (expected http://host:port)"
                )));
            }
        }
        let transport = Transport::new(TransportConfig {
            io_timeout: opts.rw_timeout,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            user_agent: opts.user_agent.clone(),
            keep_alive: opts.persistent,
            proxy: opts.proxy.clone(),
            tls: opts.tls.clone(),
        });
        Ok(HttpClient { transport: Arc::new(transport), opts: Arc::new(opts) })
    }

    pub fn from_options(o: &Options) -> Result<HttpClient> {
        HttpClient::new(HttpOptions::from_options(o)?)
    }

    pub fn options(&self) -> &HttpOptions {
        &self.opts
    }

    /// The headers the options ask for, in a request for `u` that began at host `origin`.
    fn request_headers(&self, u: &str, origin: &str) -> Vec<(String, String)> {
        let o = &*self.opts;
        let (clean, userinfo) = split_userinfo(u);
        let mut h: Vec<(String, String)> = Vec::new();
        if let Some(r) = &o.referer {
            h.push(("Referer".into(), r.clone()));
        }
        if let Some(c) = o.cookie_header(&clean) {
            h.push(("Cookie".into(), c));
        }
        if let Some(info) = userinfo {
            h.push(("Authorization".into(), format!("Basic {}", base64(&percent_decode(&info)))));
        }
        for (k, v) in &o.headers {
            // Credentials given as raw headers stay with the host they were given for.
            let secret = k.eq_ignore_ascii_case("authorization") || k.eq_ignore_ascii_case("cookie");
            if secret && host_of(u) != origin {
                continue;
            }
            h.push((k.clone(), v.clone()));
        }
        h
    }

    /// Send `body` as a file (`PUT` or `POST`), or ask to remove one (`DELETE`, no body).
    /// Any answer but a 2xx status is an error.
    pub fn send(&self, url: &str, method: &str, body: Option<&[u8]>) -> io::Result<()> {
        let mut resp = self.request(url, &host_of(url), method, &[], body)?;
        // read it, for the connection to be used again
        let _ = io::copy(&mut (&mut resp.body).take(64 * 1024), &mut io::sink());
        Ok(())
    }

    /// Begin a file whose size nobody knows yet.
    pub fn upload(&self, url: &str, method: &str) -> io::Result<BodyWriter> {
        let headers = self.request_headers(url, &host_of(url));
        let up = self.transport.upload(url, method, &headers).map_err(|e| connection_error(url, e))?;
        Ok(BodyWriter { client: self.clone(), url: url.to_string(), up: Some(up) })
    }

    /// The same with headers of its own, and with what the server has to say. `origin`: the
    /// host that may see the credentials of the options.
    pub(crate) fn request(
        &self,
        url: &str,
        origin: &str,
        method: &str,
        more: &[(&str, &str)],
        body: Option<&[u8]>,
    ) -> io::Result<RawResponse> {
        let mut at = url.to_string();
        for _ in 0..8 {
            let mut headers = self.request_headers(&at, origin);
            headers.extend(more.iter().map(|(k, v)| (k.to_string(), v.to_string())));
            let resp = self.transport.send(&at, method, &headers, body).map_err(|e| connection_error(url, e))?;
            match (resp.status, resp.header("location")) {
                (307 | 308, Some(to)) => at = crate::url::resolve(&at, to),
                (200..=299, _) => return Ok(resp),
                (code, _) => return Err(status_error(&split_userinfo(url).0, code, &resp.reason)),
            }
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, format!("{url}: too many redirects")))
    }

    /// Send a GET request. `range` is `(first byte, length)`; `None` requests the whole
    /// resource with `Range: bytes=0-` so that the server reveals whether it supports ranges.
    pub fn get(&self, url: &str, range: Option<(u64, Option<u64>)>) -> io::Result<Response> {
        let o = &*self.opts;
        let (start, len) = range.unwrap_or((0, None));
        let use_range = o.seekable != Some(false) || start > 0 || len.is_some();
        let range_spec = use_range.then(|| match len {
            Some(n) => format!("bytes={}-{}", start, start + n.max(1) - 1),
            None => format!("bytes={start}-"),
        });
        let origin = host_of(url);
        let headers_for = |u: &str| -> Vec<(String, String)> {
            let range = range_spec.iter().map(|r| ("Range".to_string(), r.clone()));
            range.chain(self.request_headers(u, &origin)).collect()
        };
        let resp = self.transport.get(url, &headers_for).map_err(|e| connection_error(url, e))?;
        let status = resp.status;
        let final_url = resp.url.clone();
        let content_length = resp.header("content-length").and_then(|v| v.trim().parse::<u64>().ok());
        if status == 416 {
            // Past the end: an empty body positioned at `start`.
            let total = resp
                .header("content-range")
                .and_then(|v| v.rsplit('/').next())
                .and_then(|t| t.trim().parse::<u64>().ok());
            return Ok(Response {
                status,
                final_url,
                start,
                total,
                body_len: Some(0),
                ranges: true,
                body: Box::new(io::empty()),
            });
        }
        if status != 200 && status != 206 {
            return Err(status_error(url, status, &resp.reason));
        }
        let accept_ranges = resp.header("accept-ranges").is_some_and(|v| v.to_ascii_lowercase().contains("bytes"));
        let (body_start, total, ranges) = if status == 206 {
            // Content-Range: bytes first-last/total
            let cr = resp.header("content-range").unwrap_or("").to_string();
            let spec = cr.trim().strip_prefix("bytes").map(str::trim).unwrap_or("");
            let (span, total) = spec.split_once('/').unwrap_or((spec, "*"));
            let first = span.split('-').next().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(start);
            (first, total.trim().parse::<u64>().ok(), true)
        } else {
            (0, content_length, accept_ranges && content_length.is_some())
        };
        Ok(Response {
            status,
            final_url,
            start: body_start,
            total,
            body_len: content_length,
            ranges,
            body: Box::new(resp.body),
        })
    }

    /// Download a small resource completely (playlists, keys). Fails when it exceeds `limit` bytes.
    pub fn get_all(&self, url: &str, limit: usize) -> io::Result<(Vec<u8>, String)> {
        let mut r = self.open(url, None)?;
        let mut out = Vec::new();
        let mut tmp = [0u8; 16 * 1024];
        loop {
            let n = r.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&tmp[..n]);
            if out.len() > limit {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{url}: larger than {limit} bytes")));
            }
        }
        Ok((out, r.final_url().to_string()))
    }

    /// Open a resource (or the byte range `(offset, length)` of it) for reading. The first
    /// request is sent right away so that errors surface here.
    pub fn open(&self, url: &str, window: Option<(u64, u64)>) -> io::Result<HttpReader> {
        let mut r = HttpReader {
            client: self.clone(),
            url: url.to_string(),
            final_url: url.to_string(),
            base: window.map_or(0, |w| w.0),
            size: window.map(|w| w.1),
            windowed: window.is_some(),
            pos: 0,
            seekable: false,
            body: None,
            body_pos: 0,
            opened: false,
            barren: 0,
            failed: None,
        };
        r.connect_with_retry(None)?;
        Ok(r)
    }
}

/// A `Read + Seek` view of an HTTP resource.
///
/// Seeking opens a new range request (short forward seeks read and discard). A connection
/// that drops mid-body is re-established at the current offset.
pub struct HttpReader {
    client: HttpClient,
    url: String,
    final_url: String,
    /// Offset of the window inside the resource (byte range segments), 0 otherwise.
    base: u64,
    /// Size of the window / resource, when known.
    size: Option<u64>,
    windowed: bool,
    /// Read position inside the window.
    pos: u64,
    seekable: bool,
    body: Option<Box<dyn Read + Send + Sync>>,
    /// Window position of the next byte `body` yields.
    body_pos: u64,
    opened: bool,
    /// Reconnections since the last byte was received.
    barren: u32,
    /// A read error that ended this stream: repeated for every further read (a caller that
    /// reads again must not get a silent reconnection) until the next seek.
    failed: Option<(io::ErrorKind, String)>,
}

impl HttpReader {
    pub fn final_url(&self) -> &str {
        &self.final_url
    }
    pub fn size(&self) -> Option<u64> {
        self.size
    }
    /// Can this reader seek with range requests?
    pub fn is_seekable(&self) -> bool {
        self.seekable
    }

    /// Open a request so that the body is positioned at `self.pos`.
    fn connect(&mut self) -> io::Result<()> {
        self.body = None;
        let start = self.base + self.pos;
        let range = if self.windowed {
            let left = self.size.unwrap_or(0).saturating_sub(self.pos);
            if left == 0 {
                self.body = Some(Box::new(io::empty()));
                self.body_pos = self.pos;
                return Ok(());
            }
            Some((start, Some(left)))
        } else if start > 0 {
            Some((start, None))
        } else {
            None
        };
        let resp = self.client.get(&self.url, range)?;
        if !self.opened {
            self.final_url = resp.final_url.clone();
        }
        if resp.status == 416 {
            // The requested range starts at or past the end of the resource.
            let end = resp.total.map(|t| t.saturating_sub(self.base));
            self.size = Some(match (end, self.windowed) {
                (Some(t), false) => t,
                (Some(t), true) => t.min(self.size.unwrap_or(t)),
                (None, _) => self.pos,
            });
            self.body = Some(Box::new(io::empty()));
            self.body_pos = self.pos;
            return Ok(());
        }
        if let Some(t) = resp.total.map(|t| t.saturating_sub(self.base)) {
            // A window never extends past the end of the resource.
            self.size = Some(if self.windowed { t.min(self.size.unwrap_or(t)) } else { t });
        }
        let forced = self.client.opts.seekable;
        if !self.opened {
            self.seekable = forced.unwrap_or(resp.ranges);
            self.opened = true;
        }
        let mut body = resp.body;
        if resp.start > start {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: server answered with a range starting at {} instead of {start}", self.url, resp.start),
            ));
        }
        if resp.start < start {
            // The server ignored the range request: no random access; skip to the position.
            self.seekable = false;
            let live = resp.total.is_none() && resp.body_len.is_none();
            if live {
                if !self.client.opts.reconnect_streamed {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!("{}: the server does not support range requests; cannot resume at byte {start} (use -reconnect_streamed 1 to continue a live stream)", self.url),
                    ));
                }
                // A live stream continues from wherever the server is now.
            } else {
                let mut left = start - resp.start;
                let mut tmp = vec![0u8; 64 * 1024];
                while left > 0 {
                    let want = left.min(tmp.len() as u64) as usize;
                    let n = body.read(&mut tmp[..want])?;
                    if n == 0 {
                        break;
                    }
                    left -= n as u64;
                }
            }
        }
        if self.windowed {
            // Never read past the window even when the server sent the whole resource.
            let left = self.size.unwrap_or(0).saturating_sub(self.pos);
            body = Box::new(body.take(left));
        }
        self.body = Some(body);
        self.body_pos = self.pos;
        Ok(())
    }

    /// `connect`, retrying according to the reconnect options. `first` is the error that made
    /// a reconnection necessary. The very first request of a resource is only retried when
    /// `reconnect` is explicitly enabled.
    fn connect_with_retry(&mut self, first: Option<io::Error>) -> io::Result<()> {
        let o = self.client.opts.clone();
        let initial = !self.opened;
        let explicit = o.reconnect == Some(true);
        let max_attempts = match (o.reconnect, initial) {
            (Some(false), _) => 0,
            (Some(true), _) => o.reconnect_max_retries.unwrap_or(u32::MAX),
            (None, true) => 0,
            (None, false) => o.reconnect_max_retries.unwrap_or(3),
        };
        let mut last = match first {
            Some(e) => e,
            None => match self.connect() {
                Ok(()) => return Ok(()),
                Err(e) => e,
            },
        };
        let mut delay = Duration::ZERO;
        let mut attempt = 0u32;
        loop {
            let timeout = is_timeout(last.kind());
            // Without an explicit -reconnect 1 a timeout is final (that is what rw_timeout is
            // for) and so is a definite answer from the server.
            let retryable = !is_status_error(&last)
                && last.kind() != io::ErrorKind::Unsupported
                && last.kind() != io::ErrorKind::InvalidData
                && (explicit || !timeout);
            if !retryable || attempt >= max_attempts || delay > o.reconnect_delay_max {
                return Err(last);
            }
            if !self.seekable && self.pos > 0 && !o.reconnect_streamed && self.size.is_none() {
                return Err(last);
            }
            attempt += 1;
            warning!(
                "{}: {last}; reconnecting at byte {} in {:.0} s (attempt {attempt})",
                self.url,
                self.base + self.pos,
                delay.as_secs_f64()
            );
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            delay = Duration::from_secs(1) + delay * 2;
            match self.connect() {
                Ok(()) => return Ok(()),
                Err(e) => last = e,
            }
        }
    }
}

impl Read for HttpReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if let Some((kind, msg)) = &self.failed {
            return Err(io::Error::new(*kind, msg.clone()));
        }
        let r = self.read_inner(buf);
        if let Err(e) = &r {
            self.failed = Some((e.kind(), e.to_string()));
        }
        r
    }
}

impl HttpReader {
    fn read_inner(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            if self.size.is_some_and(|s| self.pos >= s) {
                return Ok(0);
            }
            if self.body.is_none() {
                self.connect_with_retry(None)?;
            }
            // Catch up after a short forward seek.
            if self.body_pos < self.pos {
                let mut left = self.pos - self.body_pos;
                let mut tmp = vec![0u8; 64 * 1024];
                let body = self.body.as_mut().unwrap();
                while left > 0 {
                    let want = left.min(tmp.len() as u64) as usize;
                    match body.read(&mut tmp[..want]) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => left -= n as u64,
                    }
                }
                if left > 0 {
                    self.body = None;
                    continue;
                }
                self.body_pos = self.pos;
            }
            let want = match self.size {
                Some(s) => buf.len().min((s - self.pos).min(usize::MAX as u64) as usize),
                None => buf.len(),
            };
            let err = match self.body.as_mut().unwrap().read(&mut buf[..want]) {
                Ok(0) => match self.size {
                    Some(s) if self.pos < s => io::Error::new(
                        io::ErrorKind::ConnectionAborted,
                        format!("connection closed after {} of {s} bytes", self.pos),
                    ),
                    _ => {
                        // Unknown length: this is the end of the resource.
                        self.size = Some(self.pos);
                        return Ok(0);
                    }
                },
                Ok(n) => {
                    self.pos += n as u64;
                    self.body_pos = self.pos;
                    self.barren = 0;
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    if is_timeout(e.kind()) {
                        let t =
                            self.client.opts.rw_timeout.map_or(String::new(), |t| {
                                format!(" (no data for {:.3} s, rw_timeout)", t.as_secs_f64())
                            });
                        io::Error::new(io::ErrorKind::TimedOut, format!("read timed out{t}"))
                    } else {
                        e
                    }
                }
            };
            self.body = None;
            // `UnexpectedEof` would be taken for a clean end of file further up.
            let kind =
                if err.kind() == io::ErrorKind::UnexpectedEof { io::ErrorKind::ConnectionAborted } else { err.kind() };
            let wrapped = io::Error::new(kind, format!("{}: {err}", self.url));
            // Reconnections that succeed but deliver nothing must not go on forever.
            self.barren += 1;
            if self.barren > self.client.opts.reconnect_max_retries.unwrap_or(3).max(1) {
                return Err(wrapped);
            }
            self.connect_with_retry(Some(wrapped))?;
        }
    }
}

impl Seek for HttpReader {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let target = match to {
            SeekFrom::Start(p) => p as i128,
            SeekFrom::Current(d) => self.pos as i128 + d as i128,
            SeekFrom::End(d) => match self.size {
                Some(s) => s as i128 + d as i128,
                None => {
                    return Err(io::Error::new(io::ErrorKind::Unsupported, "cannot seek from the end: size unknown"))
                }
            },
        };
        if target < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "seek before the start"));
        }
        let target = target as u64;
        if target == self.pos {
            return Ok(target);
        }
        self.failed = None;
        let reuse = self.body.is_some() && target >= self.body_pos && target - self.body_pos <= SKIP_AHEAD;
        if !reuse {
            if !self.seekable && target < self.body_pos {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("{}: the server does not support range requests; cannot seek backwards", self.url),
                ));
            }
            if self.seekable {
                verbose!("{}: seeking to byte {}", self.url, self.base + target);
                self.body = None;
            }
            // A non-seekable resource skips forward by reading (handled in `read`).
        }
        self.pos = target;
        Ok(target)
    }
}

/// Protocol handler for [`fffmpeg_core::Input::open_with`].
pub fn open_input(url: &str, options: &Options) -> Result<Input> {
    let client = HttpClient::from_options(options)?;
    let reader = client.open(url, None).map_err(Error::Io)?;
    let size = reader.size();
    if reader.is_seekable() && size.is_some() {
        Ok(Input::from_seekable(Box::new(reader), size, url))
    } else {
        Ok(Input::from_reader(Box::new(reader), url))
    }
}

/// `http(s)://` output: one request whose body is the file, sent as it is made. The method
/// is `POST` unless `-method` says otherwise, as in ffmpeg.
pub fn open_output(url: &str, options: &Options) -> Result<fffmpeg_core::Output> {
    let client = HttpClient::from_options(options)?;
    let method = upload_method(options, "POST")?;
    let w = client.upload(url, &method)?;
    Ok(fffmpeg_core::Output::buffered(Box::new(w), 32 * 1024, url))
}

/// The `-method` option.
pub fn upload_method(options: &Options, default: &str) -> Result<String> {
    let m = options.get("method").filter(|m| !m.is_empty()).unwrap_or(default);
    if !m.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err(Error::arg(format!("invalid value '{m}' for option 'method'")));
    }
    Ok(m.to_string())
}

/// The body of a request, sent as it is made: each write goes out at once.
pub struct BodyWriter {
    client: HttpClient,
    url: String,
    up: Option<crate::transport::Upload>,
}

impl BodyWriter {
    /// End it, and hear what the server says.
    pub fn finish(&mut self) -> io::Result<()> {
        let Some(up) = self.up.take() else { return Ok(()) };
        let resp = self.client.transport.finish_upload(up, &self.url).map_err(|e| connection_error(&self.url, e))?;
        match resp.status {
            200..=299 => Ok(()),
            code => Err(status_error(&split_userinfo(&self.url).0, code, &resp.reason)),
        }
    }
}

impl io::Write for BodyWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let Some(up) = self.up.as_mut() else {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the upload has ended"));
        };
        match up.write(data) {
            Ok(()) => Ok(data.len()),
            // the server may have said why it hung up
            Err(e) => Err(self.finish().err().unwrap_or(e)),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for BodyWriter {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            crate::log::warning!("{e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_parsing() {
        let mut o = Options::new();
        o.set("rw_timeout", "2500000");
        o.set("user_agent", "TestAgent/1.0");
        o.set("headers", "X-A: 1\r\nX-B: two words\r\n");
        o.set("referer", "http://ref/");
        o.set("reconnect", "1");
        o.set("reconnect_delay_max", "4");
        o.set("seekable", "0");
        o.set("http_persistent", "0");
        let h = HttpOptions::from_options(&o).unwrap();
        assert_eq!(h.rw_timeout, Some(Duration::from_micros(2_500_000)));
        assert_eq!(h.user_agent, "TestAgent/1.0");
        assert_eq!(h.headers, vec![("X-A".into(), "1".into()), ("X-B".into(), "two words".into())]);
        assert_eq!(h.referer.as_deref(), Some("http://ref/"));
        assert_eq!(h.reconnect, Some(true));
        assert_eq!(h.reconnect_delay_max, Duration::from_secs(4));
        assert_eq!(h.seekable, Some(false));
        assert!(!h.persistent);

        let d = HttpOptions::from_options(&Options::new()).unwrap();
        assert_eq!(d.rw_timeout, None);
        assert!(d.user_agent.starts_with("fffmpeg/"));
        assert_eq!((d.reconnect, d.seekable, d.persistent), (None, None, true));

        let mut o = Options::new();
        o.set("timeout", "1000000");
        o.set("seekable", "-1");
        let h = HttpOptions::from_options(&o).unwrap();
        assert_eq!(h.rw_timeout, Some(Duration::from_secs(1)));
        assert_eq!(h.seekable, None);

        let mut o = Options::new();
        o.set("headers", "no colon here");
        assert!(HttpOptions::from_options(&o).is_err());
        let mut o = Options::new();
        o.set("headers", "X-A: 1\\r\\nX-B: 2\\r\\n");
        assert_eq!(HttpOptions::from_options(&o).unwrap().headers.len(), 2);
    }

    #[test]
    fn cookies_match_domain_and_path() {
        let mut o = Options::new();
        o.set("cookies", "a=1; path=/live; domain=.example.com;\nb=2; path=/\nc=3; domain=other.org");
        let h = HttpOptions::from_options(&o).unwrap();
        assert_eq!(h.cookie_header("http://cdn.example.com/live/x.m3u8").as_deref(), Some("a=1; b=2"));
        assert_eq!(h.cookie_header("http://example.com/vod/x.m3u8").as_deref(), Some("b=2"));
        assert_eq!(h.cookie_header("http://other.org/").as_deref(), Some("b=2; c=3"));
        assert_eq!(HttpOptions::default().cookie_header("http://x/"), None);
    }

    #[test]
    fn base64_and_percent() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"user:pass"), "dXNlcjpwYXNz");
        assert_eq!(percent_decode("a%40b%zz%4"), b"a@b%zz%4");
        assert_eq!(percent_decode("%41%4a"), b"AJ");
    }
}
