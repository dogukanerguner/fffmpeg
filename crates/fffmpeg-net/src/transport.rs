//! A small blocking HTTP/1.1 transport: one request, one response, over plain TCP or TLS
//! (rustls), with a keep-alive connection pool, redirects and chunked bodies.
//!
//! Every socket operation — connecting, the TLS handshake, sending the request, waiting for
//! the response head and each read of the body — is bounded by the same socket timeout
//! (`rw_timeout`), on fresh and on reused connections alike.
use crate::url::resolve;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MAX_HEAD: usize = 64 * 1024;
const MAX_REDIRECTS: u32 = 8;
const MAX_IDLE: usize = 8;

/// Settings of the transport.
#[derive(Clone, Debug)]
pub struct TransportConfig {
    /// Socket connect / read / write timeout. `None`: no read / write timeout.
    pub io_timeout: Option<Duration>,
    /// Connect timeout used when `io_timeout` is not set.
    pub connect_timeout: Duration,
    pub user_agent: String,
    pub keep_alive: bool,
    /// `http://host:port` proxy.
    pub proxy: Option<String>,
    /// Verification settings for `https`.
    pub tls: Option<Arc<rustls::ClientConfig>>,
}

enum Sock {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

impl Read for Sock {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Sock::Plain(s) => s.read(buf),
            Sock::Tls(s) => match s.read(buf) {
                // A peer that closes without close_notify: treat like a closed TCP stream.
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(0),
                r => r,
            },
        }
    }
}

impl Write for Sock {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Sock::Plain(s) => s.write(buf),
            Sock::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Sock::Plain(s) => s.flush(),
            Sock::Tls(s) => s.flush(),
        }
    }
}

/// A connection with a read buffer (the response head and body share it).
struct Conn {
    sock: Sock,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
    /// `scheme://host:port` this connection serves (pool key).
    key: String,
    reused: bool,
}

impl Conn {
    fn fill(&mut self) -> io::Result<usize> {
        if self.pos == self.end {
            self.pos = 0;
            self.end = 0;
        }
        if self.end == self.buf.len() {
            if self.pos > 0 {
                self.buf.copy_within(self.pos..self.end, 0);
                self.end -= self.pos;
                self.pos = 0;
            } else {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP response head too large"));
            }
        }
        loop {
            match self.sock.read(&mut self.buf[self.end..]) {
                Ok(n) => {
                    self.end += n;
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// Read one CRLF terminated line (without the terminator).
    fn read_line(&mut self) -> io::Result<String> {
        let mut scanned = 0;
        loop {
            if let Some(i) = self.buf[self.pos + scanned..self.end].iter().position(|b| *b == b'\n') {
                let line_end = self.pos + scanned + i;
                let mut line = &self.buf[self.pos..line_end];
                if line.last() == Some(&b'\r') {
                    line = &line[..line.len() - 1];
                }
                let s = String::from_utf8_lossy(line).into_owned();
                self.pos = line_end + 1;
                return Ok(s);
            }
            scanned = self.end - self.pos;
            if scanned > MAX_HEAD {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP header line too long"));
            }
            if self.fill()? == 0 {
                return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "connection closed by the server"));
            }
        }
    }

    fn read_body(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.end {
            let n = out.len().min(self.end - self.pos);
            out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        loop {
            match self.sock.read(out) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                r => return r,
            }
        }
    }
}

#[derive(Default)]
struct Pool {
    idle: Mutex<Vec<Conn>>,
}

impl Pool {
    fn take(&self, key: &str) -> Option<Conn> {
        let mut g = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let i = g.iter().rposition(|c| c.key == key)?;
        Some(g.remove(i))
    }
    fn put(&self, mut conn: Conn) {
        conn.reused = true;
        let mut g = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() >= MAX_IDLE {
            g.remove(0);
        }
        g.push(conn);
    }
}

enum Framing {
    /// `Content-Length`: bytes left.
    Length(u64),
    /// Chunked: bytes left in the current chunk; `None` before the next size line.
    Chunked(Option<u64>),
    /// Until the connection closes.
    Close,
    Done,
}

/// The body of a response. When it has been read completely the connection goes back to
/// the pool; dropping it early closes the connection.
pub struct Body {
    conn: Option<Conn>,
    framing: Framing,
    pool: Arc<Pool>,
    keep: bool,
}

impl Body {
    fn finish(&mut self) {
        self.framing = Framing::Done;
        if let Some(c) = self.conn.take() {
            if self.keep {
                self.pool.put(c);
            }
        }
    }
}

fn truncated() -> io::Error {
    io::Error::new(io::ErrorKind::ConnectionAborted, "connection closed before the end of the response body")
}

impl Read for Body {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            let Some(conn) = self.conn.as_mut() else { return Ok(0) };
            match &mut self.framing {
                Framing::Done => return Ok(0),
                Framing::Length(0) => {
                    self.finish();
                    return Ok(0);
                }
                Framing::Length(left) => {
                    let want = out.len().min((*left).min(usize::MAX as u64) as usize);
                    let n = conn.read_body(&mut out[..want])?;
                    if n == 0 {
                        self.conn = None;
                        return Err(truncated());
                    }
                    *left -= n as u64;
                    if *left == 0 {
                        self.finish();
                    }
                    return Ok(n);
                }
                Framing::Close => {
                    let n = conn.read_body(out)?;
                    if n == 0 {
                        self.conn = None;
                        self.framing = Framing::Done;
                    }
                    return Ok(n);
                }
                Framing::Chunked(state) => match *state {
                    None => {
                        let line = match conn.read_line() {
                            Ok(l) => l,
                            Err(e) => {
                                self.conn = None;
                                return Err(e);
                            }
                        };
                        let hex = line.split(';').next().unwrap_or("").trim();
                        if hex.is_empty() {
                            // The CRLF that ends the previous chunk.
                            continue;
                        }
                        let size = u64::from_str_radix(hex, 16).map_err(|_| {
                            io::Error::new(io::ErrorKind::InvalidData, format!("bad chunk size '{hex}'"))
                        })?;
                        if size == 0 {
                            // Trailers, up to the empty line.
                            loop {
                                match conn.read_line() {
                                    Ok(l) if l.is_empty() => break,
                                    Ok(_) => {}
                                    Err(_) => {
                                        self.keep = false;
                                        break;
                                    }
                                }
                            }
                            self.finish();
                            return Ok(0);
                        }
                        *state = Some(size);
                    }
                    Some(left) => {
                        let want = out.len().min(left.min(usize::MAX as u64) as usize);
                        let n = conn.read_body(&mut out[..want])?;
                        if n == 0 {
                            self.conn = None;
                            return Err(truncated());
                        }
                        *state = if left == n as u64 { None } else { Some(left - n as u64) };
                        return Ok(n);
                    }
                },
            }
        }
    }
}

pub struct RawResponse {
    pub status: u16,
    pub reason: String,
    /// Header names are lower-cased.
    pub headers: Vec<(String, String)>,
    /// The URL that produced this response (after redirects).
    pub url: String,
    pub body: Body,
}

impl RawResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

/// A request body on its way.
pub struct Upload {
    conn: Option<Conn>,
}

impl Upload {
    pub fn write(&mut self, data: &[u8]) -> io::Result<()> {
        let conn = self.conn.as_mut().ok_or(io::ErrorKind::NotConnected)?;
        if data.is_empty() {
            return Ok(()); // an empty chunk would end the body
        }
        let mut chunk = format!("{:x}\r\n", data.len()).into_bytes();
        chunk.extend_from_slice(data);
        chunk.extend_from_slice(b"\r\n");
        conn.sock.write_all(&chunk)?;
        conn.sock.flush()
    }
}

struct Target {
    tls: bool,
    host: String,
    port: u16,
    /// Path and query, never empty.
    path: String,
    /// `host[:port]` for the Host header.
    host_header: String,
}

fn parse_url(url: &str) -> io::Result<Target> {
    let bad = || io::Error::new(io::ErrorKind::InvalidInput, format!("{url}: not a valid http(s) URL"));
    let (scheme, rest) = url.split_once("://").ok_or_else(bad)?;
    let tls = match scheme.to_ascii_lowercase().as_str() {
        "http" => false,
        "https" => true,
        _ => return Err(bad()),
    };
    let rest = rest.split('#').next().unwrap_or(rest);
    let split = rest.find(['/', '?']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(split);
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    let path = match tail {
        "" => "/".to_string(),
        t if t.starts_with('?') => format!("/{t}"),
        t => t.to_string(),
    };
    let default_port = if tls { 443 } else { 80 };
    let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
        let (h, after) = v6.split_once(']').ok_or_else(bad)?;
        let port = match after.strip_prefix(':') {
            Some(p) => p.parse().map_err(|_| bad())?,
            None => default_port,
        };
        (h.to_string(), port)
    } else {
        match authority.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse().map_err(|_| bad())?),
            None => (authority.to_string(), default_port),
        }
    };
    if host.is_empty() {
        return Err(bad());
    }
    let bracketed = if host.contains(':') { format!("[{host}]") } else { host.clone() };
    let host_header = if port == default_port { bracketed } else { format!("{bracketed}:{port}") };
    // Spaces and control characters cannot go on the request line.
    let path = path
        .bytes()
        .map(|b| if b <= b' ' || b >= 0x7F { format!("%{b:02X}") } else { (b as char).to_string() })
        .collect();
    Ok(Target { tls, host, port, path, host_header })
}

/// The transport: a connection pool plus its settings.
pub struct Transport {
    cfg: TransportConfig,
    pool: Arc<Pool>,
}

fn is_local(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host.starts_with("127.") || host == "::1"
}

impl Transport {
    pub fn new(mut cfg: TransportConfig) -> Transport {
        if cfg.proxy.is_none() {
            // Like ffmpeg, honour the environment; never for the local machine.
            cfg.proxy = std::env::var("http_proxy").ok().filter(|p| !p.is_empty()).map(|p| format!("env:{p}"));
        }
        Transport { cfg, pool: Arc::new(Pool::default()) }
    }

    fn proxy_for(&self, t: &Target) -> Option<String> {
        let p = self.cfg.proxy.as_deref()?;
        match p.strip_prefix("env:") {
            Some(env) => {
                if is_local(&t.host) {
                    return None;
                }
                let no_proxy = std::env::var("no_proxy").unwrap_or_default();
                let skip = no_proxy.split(',').map(str::trim).filter(|s| !s.is_empty()).any(|s| {
                    s == "*"
                        || t.host.eq_ignore_ascii_case(s)
                        || t.host.ends_with(&format!(".{}", s.trim_start_matches('.')))
                });
                (!skip).then(|| env.to_string())
            }
            None => Some(p.to_string()),
        }
    }

    fn tcp(&self, host: &str, port: u16) -> io::Result<TcpStream> {
        let timeout = self.cfg.io_timeout.unwrap_or(self.cfg.connect_timeout);
        let addrs: Vec<_> = (host, port)
            .to_socket_addrs()
            .map_err(|e| io::Error::new(e.kind(), format!("failed to resolve host '{host}': {e}")))?
            .collect();
        let mut last = io::Error::new(io::ErrorKind::NotFound, format!("host '{host}' has no address"));
        for a in addrs {
            match TcpStream::connect_timeout(&a, timeout) {
                Ok(s) => {
                    s.set_read_timeout(self.cfg.io_timeout)?;
                    s.set_write_timeout(self.cfg.io_timeout)?;
                    let _ = s.set_nodelay(true);
                    return Ok(s);
                }
                Err(e) => {
                    let kind = if e.kind() == io::ErrorKind::WouldBlock { io::ErrorKind::TimedOut } else { e.kind() };
                    last = io::Error::new(kind, format!("failed to connect to {a}: {e}"));
                }
            }
        }
        Err(last)
    }

    fn connect(&self, t: &Target, key: &str) -> io::Result<Conn> {
        let proxy = self.proxy_for(t);
        let mut tcp = match &proxy {
            Some(p) => {
                let full = if p.contains("://") { p.clone() } else { format!("http://{p}") };
                let pt = parse_url(&full)?;
                self.tcp(&pt.host, pt.port)?
            }
            None => self.tcp(&t.host, t.port)?,
        };
        if proxy.is_some() && t.tls {
            // Tunnel through the proxy.
            write!(tcp, "CONNECT {0}:{1} HTTP/1.1\r\nHost: {0}:{1}\r\n\r\n", t.host, t.port)?;
            let mut head = Vec::new();
            let mut b = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                if tcp.read(&mut b)? == 0 || head.len() > MAX_HEAD {
                    return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "proxy closed the connection"));
                }
                head.push(b[0]);
            }
            let line = String::from_utf8_lossy(&head);
            if line.split_whitespace().nth(1) != Some("200") {
                let first = line.lines().next().unwrap_or("").to_string();
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionRefused,
                    format!("proxy refused the tunnel: {first}"),
                ));
            }
        }
        let sock = if t.tls {
            let conn =
                crate::tls::client_session(self.cfg.tls.clone().unwrap_or_else(crate::tls::default_client), &t.host)?;
            Sock::Tls(Box::new(rustls::StreamOwned::new(conn, tcp)))
        } else {
            Sock::Plain(tcp)
        };
        Ok(Conn { sock, buf: vec![0u8; 16 * 1024], pos: 0, end: 0, key: key.to_string(), reused: false })
    }

    /// The request line and headers. `length`: the size of the body that follows.
    fn head(&self, t: &Target, method: &str, headers: &[(String, String)], length: Option<u64>) -> io::Result<String> {
        let via_proxy = !t.tls && self.proxy_for(t).is_some();
        let mut req = String::with_capacity(512);
        if via_proxy {
            req.push_str(&format!("{method} http://{}{} HTTP/1.1\r\n", t.host_header, t.path));
        } else {
            req.push_str(&format!("{method} {} HTTP/1.1\r\n", t.path));
        }
        req.push_str(&format!("Host: {}\r\n", t.host_header));
        let has = |name: &str| headers.iter().any(|(k, _)| k.eq_ignore_ascii_case(name));
        if !has("user-agent") {
            req.push_str(&format!("User-Agent: {}\r\n", self.cfg.user_agent));
        }
        if !has("accept") {
            req.push_str("Accept: */*\r\n");
        }
        if !has("connection") {
            req.push_str(if self.cfg.keep_alive { "Connection: keep-alive\r\n" } else { "Connection: close\r\n" });
        }
        for (k, v) in headers {
            // Header injection through option values is not possible: CR / LF never get here
            // (the option parser splits on them), but make sure.
            if k.contains(['\r', '\n']) || v.contains(['\r', '\n']) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "line break in a header value"));
            }
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if let Some(n) = length {
            req.push_str(&format!("Content-Length: {n}\r\n"));
        }
        req.push_str("\r\n");
        Ok(req)
    }

    /// One request / response exchange on `conn`. `Ok(None)`: a reused connection turned
    /// out to be dead before any byte of the response arrived (the caller retries).
    fn exchange(
        &self,
        mut conn: Conn,
        t: &Target,
        url: &str,
        method: &str,
        headers: &[(String, String)],
        body: Option<&[u8]>,
    ) -> io::Result<Option<RawResponse>> {
        let req = self.head(t, method, headers, body.map(|b| b.len() as u64))?;
        let reused = conn.reused;
        let stale = |e: &io::Error| {
            reused
                && matches!(
                    e.kind(),
                    io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::BrokenPipe
                        | io::ErrorKind::NotConnected
                        | io::ErrorKind::UnexpectedEof
                )
        };
        let sent = conn
            .sock
            .write_all(req.as_bytes())
            .and_then(|_| conn.sock.write_all(body.unwrap_or(&[])))
            .and_then(|_| conn.sock.flush());
        if let Err(e) = sent {
            if stale(&e) {
                return Ok(None);
            }
            // A server that does not want the body answers and hangs up: that answer says more.
            if body.is_none() || conn.fill().unwrap_or(0) == 0 {
                return Err(e);
            }
        }
        self.response(conn, url).map(Some).or_else(|e| if stale(&e) { Ok(None) } else { Err(e) })
    }

    /// Read a response's status line and headers.
    fn response(&self, mut conn: Conn, url: &str) -> io::Result<RawResponse> {
        // Status line (skipping 1xx interim responses).
        let (status, reason, headers, version) = loop {
            let line = conn.read_line()?;
            let mut parts = line.splitn(3, ' ');
            let version = parts.next().unwrap_or("");
            let status: u16 = parts.next().and_then(|s| s.parse().ok()).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{url}: not an HTTP response: '{}'", line.chars().take(60).collect::<String>()),
                )
            })?;
            if !version.starts_with("HTTP/") {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{url}: not an HTTP response")));
            }
            let reason = parts.next().unwrap_or("").trim().to_string();
            let mut headers = Vec::new();
            let mut size = 0;
            loop {
                let l = conn.read_line()?;
                if l.is_empty() {
                    break;
                }
                size += l.len();
                if size > MAX_HEAD {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP response head too large"));
                }
                if let Some((k, v)) = l.split_once(':') {
                    headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
                }
            }
            if !(100..200).contains(&status) {
                break (status, reason, headers, version.to_string());
            }
        };
        let get = |name: &str| headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str());
        if let Some(enc) = get("content-encoding").filter(|e| !e.eq_ignore_ascii_case("identity")) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("{url}: unsupported Content-Encoding '{enc}'"),
            ));
        }
        let chunked = get("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
        let length = get("content-length").and_then(|v| v.trim().parse::<u64>().ok());
        let framing = if status == 204 || status == 304 {
            Framing::Length(0)
        } else if chunked {
            Framing::Chunked(None)
        } else if let Some(n) = length {
            Framing::Length(n)
        } else {
            Framing::Close
        };
        let conn_hdr = get("connection").unwrap_or("").to_ascii_lowercase();
        let keep = self.cfg.keep_alive
            && !matches!(framing, Framing::Close)
            && !conn_hdr.contains("close")
            && (version != "HTTP/1.0" || conn_hdr.contains("keep-alive"));
        let mut body = Body { conn: Some(conn), framing, pool: self.pool.clone(), keep };
        if matches!(body.framing, Framing::Length(0)) {
            body.finish();
        }
        Ok(RawResponse { status, reason, headers, url: url.to_string(), body })
    }

    /// One request without following redirects.
    pub fn send(
        &self,
        url: &str,
        method: &str,
        headers: &[(String, String)],
        body: Option<&[u8]>,
    ) -> io::Result<RawResponse> {
        let t = parse_url(url)?;
        let key = format!("{}://{}:{}", if t.tls { "https" } else { "http" }, t.host, t.port);
        if self.cfg.keep_alive {
            while let Some(conn) = self.pool.take(&key) {
                if let Some(r) = self.exchange(conn, &t, url, method, headers, body)? {
                    return Ok(r);
                }
            }
        }
        let conn = self.connect(&t, &key)?;
        match self.exchange(conn, &t, url, method, headers, body)? {
            Some(r) => Ok(r),
            None => Err(io::Error::new(io::ErrorKind::ConnectionAborted, "connection closed by the server")),
        }
    }

    /// Begin a request whose body is not known yet; it goes out in chunks.
    pub fn upload(&self, url: &str, method: &str, headers: &[(String, String)]) -> io::Result<Upload> {
        let t = parse_url(url)?;
        let mut headers = headers.to_vec();
        headers.push(("Transfer-Encoding".into(), "chunked".into()));
        headers.push(("Connection".into(), "close".into()));
        let head = self.head(&t, method, &headers, None)?;
        let mut conn = self.connect(&t, "")?;
        conn.sock.write_all(head.as_bytes())?;
        conn.sock.flush()?;
        Ok(Upload { conn: Some(conn) })
    }

    /// The server's answer to an upload that ended (or that it cut short).
    pub fn finish_upload(&self, mut up: Upload, url: &str) -> io::Result<RawResponse> {
        let mut conn = up.conn.take().ok_or(io::ErrorKind::NotConnected)?;
        let sent = conn.sock.write_all(b"0\r\n\r\n").and_then(|_| conn.sock.flush());
        match (self.response(conn, url), sent) {
            (Ok(r), _) => Ok(r),
            (Err(_), Err(e)) | (Err(e), Ok(())) => Err(e),
        }
    }

    /// GET `url`, following redirects. `headers_for` supplies the request headers for each
    /// URL of the chain (cookies and credentials depend on the host).
    pub fn get(&self, url: &str, headers_for: &dyn Fn(&str) -> Vec<(String, String)>) -> io::Result<RawResponse> {
        let mut current = url.to_string();
        for _ in 0..=MAX_REDIRECTS {
            let mut resp = self.send(&current, "GET", &headers_for(&current), None)?;
            if !matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                return Ok(resp);
            }
            let Some(location) = resp.header("location").map(str::to_string) else { return Ok(resp) };
            // Drain a small body so that the connection can be reused.
            let mut sink = [0u8; 4096];
            let mut drained = 0;
            while drained < 64 * 1024 {
                match resp.body.read(&mut sink) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => drained += n,
                }
            }
            drop(resp);
            let next = resolve(&current, &location);
            if !matches!(crate::url::url_scheme(&next).as_deref(), Some("http") | Some("https")) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{current}: redirect to unsupported URL '{location}'"),
                ));
            }
            current = next;
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, format!("{url}: too many redirects")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_parsing() {
        let t = parse_url("http://example.com/a/b?c=d#frag").unwrap();
        assert_eq!((t.tls, t.host.as_str(), t.port, t.path.as_str()), (false, "example.com", 80, "/a/b?c=d"));
        assert_eq!(t.host_header, "example.com");
        let t = parse_url("https://user:pw@Example.com:8443").unwrap();
        assert_eq!((t.tls, t.host.as_str(), t.port, t.path.as_str()), (true, "Example.com", 8443, "/"));
        assert_eq!(t.host_header, "Example.com:8443");
        let t = parse_url("http://[::1]:8080/x y").unwrap();
        assert_eq!((t.host.as_str(), t.port, t.path.as_str()), ("::1", 8080, "/x%20y"));
        assert_eq!(t.host_header, "[::1]:8080");
        let t = parse_url("http://h?q=1").unwrap();
        assert_eq!(t.path, "/?q=1");
        assert!(parse_url("ftp://h/x").is_err());
        assert!(parse_url("http:///x").is_err());
        assert!(parse_url("http://h:notaport/").is_err());
    }
}
