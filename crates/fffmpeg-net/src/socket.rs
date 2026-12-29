//! The `tcp://` and `unix://` protocols, for input and output, as byte streams that cannot
//! seek (like a pipe).
//!
//! ```text
//! tcp://host:port                 connect
//! tcp://host:port?listen          wait for one connection (also ?listen=1)
//! tcp://[::1]:port                IPv6 literal
//! unix:///path/to/socket          connect; with -listen 1 wait for one connection
//! unix:/path/to/socket            the same
//! ```
//!
//! TCP options, on the command line (`-listen 1`) or in the URL query (`?listen=1&timeout=...`,
//! the query wins):
//!
//! | option | meaning |
//! |---|---|
//! | `listen` | 1: bind, accept one connection and use it |
//! | `timeout` | connect / read / write timeout in microseconds |
//! | `rw_timeout` | read / write timeout in microseconds (`timeout` wins) |
//! | `listen_timeout` | how long to wait for the connection in listen mode, in milliseconds (default: forever) |
//! | `recv_buffer_size`, `send_buffer_size` | `SO_RCVBUF` / `SO_SNDBUF` in bytes |
//! | `tcp_nodelay` | 1: set `TCP_NODELAY` |
//! | `local_addr`, `local_port` | bind the connecting socket to this address first |
//!
//! Unix socket options (the path is everything after `unix:`; there is no query):
//! `listen`, `timeout` (connect / accept timeout in **milliseconds**, as in ffmpeg),
//! `rw_timeout`, and as an extension `recv_buffer_size` / `send_buffer_size`.
//!
//! Reads go straight from the socket into the caller's buffer: the reader handed to
//! [`Input`] is the plain `std` socket, so a raw video demuxer that asks for one frame gets
//! it in a few large `recv` calls with no copy in between.
use crate::log::{verbose, warning};
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{Error, Input, Options, Output, Result};
#[cfg(unix)]
use socket2::SockAddr;
use socket2::{Domain, Protocol, Socket, Type};
use std::io::{self, Write};
use std::net::{SocketAddr, ToSocketAddrs};
use std::time::{Duration, Instant};

/// ffmpeg's default for establishing a TCP connection.
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Socket buffer asked for when the user names none, on systems where the default is small.
/// See [`default_buffer`].
const BIG_BUFFER: usize = 4 << 20;

/// Small writes are gathered up to this size before they are sent.
const WRITE_BUF: usize = 64 * 1024;
/// ... but never held back longer than this once more data is written (see [`SocketWriter`]).
const WRITE_LINGER: Duration = Duration::from_millis(2);

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SocketOptions {
    pub listen: bool,
    /// Read / write timeout (`None`: wait forever).
    pub rw_timeout: Option<Duration>,
    /// Connect timeout (`None`: wait as long as the system does).
    pub open_timeout: Option<Duration>,
    /// Accept timeout in listen mode (`None`: wait forever).
    pub listen_timeout: Option<Duration>,
    pub recv_buffer_size: Option<usize>,
    pub send_buffer_size: Option<usize>,
    pub tcp_nodelay: bool,
    pub local_addr: Option<String>,
    pub local_port: Option<u16>,
}

fn bad(url: &str, what: impl std::fmt::Display) -> Error {
    Error::arg(format!("{url}: {what}"))
}

fn int_opt(url: &str, key: &str, v: &str) -> Result<i64> {
    let v = v.trim();
    v.parse::<i64>()
        .ok()
        .or_else(|| parse_size(v).map(|x| x as i64))
        .ok_or_else(|| bad(url, format!("invalid value '{v}' for option '{key}'")))
}

/// `listen` in a URL query may come without a value (`?listen`), which enables it.
fn flag_opt(url: &str, key: &str, v: &str) -> Result<bool> {
    match v.trim() {
        "" | "true" | "yes" | "on" => Ok(true),
        "false" | "no" | "off" => Ok(false),
        other => Ok(int_opt(url, key, other)? != 0),
    }
}

fn positive(v: i64) -> Option<u64> {
    (v > 0).then_some(v as u64)
}

impl SocketOptions {
    /// Options of the `tcp` protocol: the dictionary first, then the URL query on top.
    pub fn tcp(url: &str, query: &str, options: &Options) -> Result<SocketOptions> {
        let mut pairs: Vec<(String, String)> = options.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        // `rw_timeout` first, so that `timeout` overrides it wherever the two come from.
        pairs.sort_by_key(|(k, _)| k != "rw_timeout");
        let from_query = pairs.len();
        for part in query.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = part.split_once('=').unwrap_or((part, ""));
            pairs.push((k.to_string(), v.to_string()));
        }
        let mut o = SocketOptions { open_timeout: Some(DEFAULT_CONNECT_TIMEOUT), ..SocketOptions::default() };
        for (i, (k, v)) in pairs.iter().enumerate() {
            let in_query = i >= from_query;
            match k.as_str() {
                "listen" => o.listen = flag_opt(url, k, v)?,
                "rw_timeout" => o.rw_timeout = positive(int_opt(url, k, v)?).map(Duration::from_micros),
                "timeout" => {
                    if let Some(us) = positive(int_opt(url, k, v)?) {
                        o.rw_timeout = Some(Duration::from_micros(us));
                        o.open_timeout = Some(Duration::from_micros(us));
                    }
                }
                "listen_timeout" => o.listen_timeout = positive(int_opt(url, k, v)?).map(Duration::from_millis),
                "recv_buffer_size" => o.recv_buffer_size = positive(int_opt(url, k, v)?).map(|v| v as usize),
                "send_buffer_size" => o.send_buffer_size = positive(int_opt(url, k, v)?).map(|v| v as usize),
                "tcp_nodelay" => o.tcp_nodelay = flag_opt(url, k, v)?,
                "local_addr" => o.local_addr = Some(v.clone()).filter(|s| !s.is_empty()),
                "local_port" => {
                    o.local_port =
                        Some(v.trim().parse::<u16>().map_err(|_| bad(url, format!("invalid local_port '{v}'")))?)
                }
                "tcp_mss" | "tcp_keepalive" => verbose!("{url}: option '{k}' is accepted but has no effect"),
                // The dictionary also carries demuxer / muxer options; only a query names
                // options that must be ours.
                _ if in_query => warning!("{url}: unknown tcp option '{k}' ignored"),
                _ => {}
            }
        }
        Ok(o)
    }

    /// Options of the `unix` protocol.
    pub fn unix(url: &str, options: &Options) -> Result<SocketOptions> {
        let mut o = SocketOptions::default();
        for (k, v) in options.iter() {
            match k {
                "listen" => o.listen = flag_opt(url, k, v)?,
                "rw_timeout" => o.rw_timeout = positive(int_opt(url, k, v)?).map(Duration::from_micros),
                "timeout" => {
                    let t = positive(int_opt(url, k, v)?).map(Duration::from_millis);
                    o.open_timeout = t;
                    o.listen_timeout = t;
                }
                "recv_buffer_size" => o.recv_buffer_size = positive(int_opt(url, k, v)?).map(|v| v as usize),
                "send_buffer_size" => o.send_buffer_size = positive(int_opt(url, k, v)?).map(|v| v as usize),
                "type" if !matches!(v, "stream" | "1") => {
                    return Err(Error::unsupported(format!(
                        "{url}: unix socket type '{v}' is not supported (only stream)"
                    )))
                }
                _ => {}
            }
        }
        Ok(o)
    }
}

/// `tcp://host:port?query` split into host, port and query. The host may be empty (listen on
/// every address) or a bracketed IPv6 literal.
pub fn split_tcp_url(url: &str) -> Result<(String, u16, &str)> {
    let rest = strip_scheme(url, "tcp").ok_or_else(|| bad(url, "not a tcp URL"))?;
    let rest = rest.strip_prefix("//").unwrap_or(rest);
    let (addr, query) = rest.split_once('?').unwrap_or((rest, ""));
    let addr = addr.split(['/', '#']).next().unwrap_or(addr);
    let (host, port) = if let Some(v6) = addr.strip_prefix('[') {
        let (host, after) = v6.split_once(']').ok_or_else(|| bad(url, "missing ']' in the address"))?;
        (host, after.strip_prefix(':'))
    } else {
        match addr.rsplit_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (addr, None),
        }
    };
    let port = port
        .filter(|p| !p.is_empty())
        .ok_or_else(|| bad(url, "a port is required (tcp://host:port)"))?
        .parse::<u16>()
        .ok()
        .filter(|p| *p != 0)
        .ok_or_else(|| bad(url, "invalid port"))?;
    Ok((host.to_string(), port, query))
}

fn strip_scheme<'a>(url: &'a str, scheme: &str) -> Option<&'a str> {
    let (s, rest) = url.split_once(':')?;
    s.eq_ignore_ascii_case(scheme).then_some(rest)
}

fn io_error(url: &str, what: &str, e: io::Error) -> Error {
    Error::Io(io::Error::new(e.kind(), format!("{url}: {what}: {e}")))
}

fn timed_out(url: &str, what: &str) -> Error {
    Error::Io(io::Error::new(io::ErrorKind::TimedOut, format!("{url}: {what}")))
}

/// The buffer to ask for when the user gave none. `None` leaves the system default.
///
/// On Apple systems the defaults are small — 128 KiB for TCP, 8 KiB for a Unix socket — and
/// a frame of raw video then costs a system call and a wake-up of the peer every few
/// kilobytes. Linux sizes TCP buffers by itself (up to several megabytes), and an explicit
/// request would turn that off and clamp to the much smaller `net.core.rmem_max`; Windows
/// tunes its receive window too. Those are left alone.
fn default_buffer() -> Option<usize> {
    cfg!(target_vendor = "apple").then_some(BIG_BUFFER)
}

/// Apply the buffer sizes. A value the system refuses is halved until it fits (a default) or
/// reported (an explicit request).
fn set_buffers(url: &str, sock: &Socket, o: &SocketOptions) {
    type Setter = fn(&Socket, usize) -> io::Result<()>;
    let fallback = default_buffer();
    let wanted: [(Option<usize>, Setter, &str); 2] = [
        (o.recv_buffer_size, |s, n| s.set_recv_buffer_size(n), "recv_buffer_size"),
        (o.send_buffer_size, |s, n| s.set_send_buffer_size(n), "send_buffer_size"),
    ];
    for (explicit, set, name) in wanted {
        match explicit {
            Some(n) => {
                if let Err(e) = set(sock, n) {
                    warning!("{url}: could not set {name} to {n}: {e}");
                }
            }
            None => {
                let mut n = fallback.unwrap_or(0);
                while n >= 256 * 1024 && set(sock, n).is_err() {
                    n /= 2;
                }
            }
        }
    }
}

fn set_timeouts(url: &str, sock: &Socket, o: &SocketOptions) -> Result<()> {
    sock.set_read_timeout(o.rw_timeout).map_err(|e| io_error(url, "could not set the read timeout", e))?;
    sock.set_write_timeout(o.rw_timeout).map_err(|e| io_error(url, "could not set the write timeout", e))
}

/// Wait for one connection on a listening socket. The wait polls a non-blocking socket,
/// which works the same on every platform and keeps the timeout exact enough.
fn accept_one(url: &str, listener: &Socket, timeout: Option<Duration>) -> Result<Socket> {
    listener.set_nonblocking(true).map_err(|e| io_error(url, "listen failed", e))?;
    let start = Instant::now();
    loop {
        match listener.accept() {
            Ok((sock, _)) => {
                // Whether the accepted socket inherits the non-blocking mode depends on the system.
                sock.set_nonblocking(false).map_err(|e| io_error(url, "accept failed", e))?;
                return Ok(sock);
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted) => {}
            // A connection that was reset before we picked it up: wait for the next one.
            Err(e) if e.kind() == io::ErrorKind::ConnectionAborted => continue,
            Err(e) => return Err(io_error(url, "accept failed", e)),
        }
        let waited = start.elapsed();
        if timeout.is_some_and(|t| waited >= t) {
            return Err(timed_out(url, "no connection arrived within listen_timeout"));
        }
        // Quick at first (a sender started together with us connects within milliseconds).
        let nap =
            if waited < Duration::from_millis(100) { Duration::from_micros(250) } else { Duration::from_millis(5) };
        std::thread::sleep(timeout.map_or(nap, |t| nap.min(t.saturating_sub(waited)).max(Duration::from_micros(50))));
    }
}

fn resolve(url: &str, host: &str, port: u16) -> Result<Vec<SocketAddr>> {
    let host = if host.is_empty() { "0.0.0.0" } else { host };
    let addrs: Vec<SocketAddr> =
        (host, port).to_socket_addrs().map_err(|e| io_error(url, "could not resolve the host", e))?.collect();
    if addrs.is_empty() {
        return Err(Error::Io(io::Error::new(io::ErrorKind::NotFound, format!("{url}: no address for '{host}'"))));
    }
    Ok(addrs)
}

fn new_tcp_socket(url: &str, addr: &SocketAddr, o: &SocketOptions) -> Result<Socket> {
    let sock = Socket::new(Domain::for_address(*addr), Type::STREAM, Some(Protocol::TCP))
        .map_err(|e| io_error(url, "could not create a socket", e))?;
    // Before connect / listen: the window scale is negotiated in the handshake.
    set_buffers(url, &sock, o);
    Ok(sock)
}

/// The verdict of a connect with a timeout. A peer that accepts, sends a little and closes
/// right away (a short stream from a fast sender) can make the wait report a hang-up before
/// it reports the connection; with no socket error pending that is an established
/// connection whose data is waiting to be read, not a failure.
fn connected(sock: &Socket, r: io::Result<()>) -> io::Result<()> {
    match r {
        Err(e) if e.raw_os_error().is_none() && e.kind() != io::ErrorKind::TimedOut => match sock.take_error() {
            Ok(None) => Ok(()),
            Ok(Some(pending)) | Err(pending) => Err(pending),
        },
        other => other,
    }
}

/// Open the TCP connection described by `url`: connect, or bind and accept one peer.
pub fn open_tcp(url: &str, options: &Options) -> Result<Socket> {
    let (host, port, query) = split_tcp_url(url)?;
    let o = SocketOptions::tcp(url, query, options)?;
    let addrs = resolve(url, &host, port)?;
    let sock = if o.listen {
        let addr = addrs[0];
        let listener = new_tcp_socket(url, &addr, &o)?;
        // Restarting right after a previous run must not fail with "address in use". (On
        // Windows the option means something else: it would let two programs share the port.)
        #[cfg(not(windows))]
        listener.set_reuse_address(true).map_err(|e| io_error(url, "could not set SO_REUSEADDR", e))?;
        listener.bind(&addr.into()).map_err(|e| io_error(url, "could not bind", e))?;
        listener.listen(1).map_err(|e| io_error(url, "listen failed", e))?;
        verbose!("{url}: waiting for a connection on {addr}");
        accept_one(url, &listener, o.listen_timeout)?
    } else {
        let mut last = None;
        let mut found = None;
        for addr in &addrs {
            let sock = new_tcp_socket(url, addr, &o)?;
            if o.local_addr.is_some() || o.local_port.is_some() {
                let ip = match &o.local_addr {
                    Some(a) => a.parse().map_err(|_| bad(url, format!("invalid local_addr '{a}'")))?,
                    None if addr.is_ipv4() => std::net::Ipv4Addr::UNSPECIFIED.into(),
                    None => std::net::Ipv6Addr::UNSPECIFIED.into(),
                };
                let local = SocketAddr::new(ip, o.local_port.unwrap_or(0));
                sock.bind(&local.into()).map_err(|e| io_error(url, "could not bind the local address", e))?;
            }
            let r = match o.open_timeout {
                Some(t) => connected(&sock, sock.connect_timeout(&(*addr).into(), t)),
                None => sock.connect(&(*addr).into()),
            };
            match r {
                Ok(()) => {
                    found = Some(sock);
                    break;
                }
                Err(e) => last = Some(e),
            }
        }
        match (found, last) {
            (Some(s), _) => s,
            (None, Some(e)) if matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) => {
                return Err(timed_out(url, "connection timed out"))
            }
            (None, Some(e)) => return Err(io_error(url, "connection failed", e)),
            (None, None) => unreachable!("resolve() returns at least one address"),
        }
    };
    if o.tcp_nodelay {
        if let Err(e) = sock.set_tcp_nodelay(true) {
            warning!("{url}: could not set TCP_NODELAY: {e}");
        }
    }
    set_timeouts(url, &sock, &o)?;
    Ok(sock)
}

/// The file system path of a `unix:` URL: everything after the scheme, as ffmpeg takes it
/// (`unix:///tmp/x` is the path `///tmp/x`).
pub fn unix_path(url: &str) -> Result<&str> {
    let path = strip_scheme(url, "unix").ok_or_else(|| bad(url, "not a unix socket URL"))?;
    if path.is_empty() {
        return Err(bad(url, "a socket path is required (unix:/path/to/socket)"));
    }
    Ok(path)
}

/// Open the Unix domain stream socket described by `url`.
#[cfg(unix)]
pub fn open_unix(url: &str, options: &Options) -> Result<Socket> {
    let path = unix_path(url)?;
    let o = SocketOptions::unix(url, options)?;
    let addr = SockAddr::unix(path).map_err(|e| io_error(url, "invalid socket path", e))?;
    let new_socket = || -> Result<Socket> {
        let s =
            Socket::new(Domain::UNIX, Type::STREAM, None).map_err(|e| io_error(url, "could not create a socket", e))?;
        set_buffers(url, &s, &o);
        Ok(s)
    };
    let sock = if o.listen {
        let listener = new_socket()?;
        listener.bind(&addr).map_err(|e| io_error(url, "could not bind", e))?;
        // From here on the socket file is ours; it goes away with the listening socket.
        let accepted = listener.listen(1).map_err(|e| io_error(url, "listen failed", e)).and_then(|()| {
            verbose!("{url}: waiting for a connection");
            accept_one(url, &listener, o.listen_timeout)
        });
        drop(listener);
        let _ = std::fs::remove_file(path);
        let sock = accepted?;
        // The buffers of a Unix socket are per socket, not inherited from the listener.
        set_buffers(url, &sock, &o);
        sock
    } else {
        let sock = new_socket()?;
        connect_unix(url, &sock, &addr, o.open_timeout)?;
        sock
    };
    set_timeouts(url, &sock, &o)?;
    Ok(sock)
}

/// Connecting to a Unix socket is immediate unless the listener's backlog is full; only then
/// does the timeout matter, and it is honoured by retrying.
#[cfg(unix)]
fn connect_unix(url: &str, sock: &Socket, addr: &SockAddr, timeout: Option<Duration>) -> Result<()> {
    let Some(timeout) = timeout else {
        return sock.connect(addr).map_err(|e| io_error(url, "connection failed", e));
    };
    sock.set_nonblocking(true).map_err(|e| io_error(url, "connection failed", e))?;
    let start = Instant::now();
    loop {
        match sock.connect(addr) {
            Ok(()) => break,
            Err(e) if e.raw_os_error() == Some(EISCONN) => break,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted) => {
                if start.elapsed() >= timeout {
                    return Err(timed_out(url, "connection timed out"));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(e) => return Err(io_error(url, "connection failed", e)),
        }
    }
    sock.set_nonblocking(false).map_err(|e| io_error(url, "connection failed", e))
}

/// `EISCONN`: 106 on Linux and Android, 56 on the BSD family (macOS included).
#[cfg(unix)]
const EISCONN: i32 = if cfg!(any(target_os = "linux", target_os = "android")) { 106 } else { 56 };

#[cfg(not(unix))]
fn no_unix(url: &str) -> Error {
    Error::unsupported(format!("{url}: unix sockets are not supported on this platform"))
}

/// The receiving half as a reader for [`Input`]. It must be the `std` socket itself: `std`
/// reads into uninitialised buffers only for its own types, and a wrapper would make every
/// frame-sized read zero its buffer first.
fn tcp_reader(sock: Socket) -> Box<dyn io::Read + Send + Sync> {
    Box::new(std::net::TcpStream::from(sock))
}

/// `tcp://` input for [`fffmpeg_core::Input::open_with`].
pub fn open_tcp_input(url: &str, options: &Options) -> Result<Input> {
    Ok(Input::from_reader(tcp_reader(open_tcp(url, options)?), url))
}

/// `tcp://` output for [`fffmpeg_core::Output::create_with`].
pub fn open_tcp_output(url: &str, options: &Options) -> Result<Output> {
    Ok(Output::buffered(Box::new(SocketWriter::new(open_tcp(url, options)?, url)), 0, url))
}

/// `unix:` input.
pub fn open_unix_input(url: &str, options: &Options) -> Result<Input> {
    #[cfg(unix)]
    {
        let sock = std::os::unix::net::UnixStream::from(std::os::fd::OwnedFd::from(open_unix(url, options)?));
        Ok(Input::from_reader(Box::new(sock), url))
    }
    #[cfg(not(unix))]
    {
        let _ = options;
        Err(no_unix(url))
    }
}

/// `unix:` output.
pub fn open_unix_output(url: &str, options: &Options) -> Result<Output> {
    #[cfg(unix)]
    {
        Ok(Output::buffered(Box::new(SocketWriter::new(open_unix(url, options)?, url)), 0, url))
    }
    #[cfg(not(unix))]
    {
        let _ = options;
        Err(no_unix(url))
    }
}

/// The sending half. Large writes (raw frames) go to the socket as they are; small ones
/// (container headers, 188-byte transport packets) are gathered, and sent once
/// [`WRITE_BUF`] bytes are waiting or the oldest of them has waited [`WRITE_LINGER`] when
/// the next write arrives, or when the caller says that nothing follows for now (`flush`).
pub struct SocketWriter {
    sock: Socket,
    buf: Vec<u8>,
    /// When the first byte now in `buf` was written.
    since: Option<Instant>,
    name: String,
}

impl SocketWriter {
    pub fn new(sock: Socket, name: &str) -> SocketWriter {
        SocketWriter { sock, buf: Vec::with_capacity(WRITE_BUF), since: None, name: name.to_string() }
    }

    fn error(&self, e: io::Error) -> io::Error {
        let what = match e.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => {
                return io::Error::new(io::ErrorKind::TimedOut, format!("{}: timed out sending data", self.name))
            }
            io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted => {
                "the peer closed the connection".to_string()
            }
            _ => e.to_string(),
        };
        io::Error::new(e.kind(), format!("{}: {what}", self.name))
    }

    fn send(&mut self, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            match (&self.sock).write(data) {
                Ok(0) => return Err(self.error(io::ErrorKind::WriteZero.into())),
                Ok(n) => data = &data[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(self.error(e)),
            }
        }
        Ok(())
    }

    fn send_buffered(&mut self) -> io::Result<()> {
        self.since = None;
        if self.buf.is_empty() {
            return Ok(());
        }
        let buf = std::mem::take(&mut self.buf);
        let r = self.send(&buf);
        self.buf = buf;
        self.buf.clear();
        r
    }
}

impl Write for SocketWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.len() + data.len() > WRITE_BUF {
            self.send_buffered()?;
        }
        if data.len() >= WRITE_BUF {
            self.send(data)?;
            return Ok(data.len());
        }
        self.buf.extend_from_slice(data);
        match self.since {
            Some(t) if t.elapsed() >= WRITE_LINGER => self.send_buffered()?,
            Some(_) => {}
            None => self.since = Some(Instant::now()),
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.send_buffered()
    }
}

impl Drop for SocketWriter {
    fn drop(&mut self) {
        let _ = self.send_buffered();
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
    fn tcp_urls() {
        assert_eq!(split_tcp_url("tcp://127.0.0.1:9000").unwrap(), ("127.0.0.1".to_string(), 9000, ""));
        assert_eq!(split_tcp_url("tcp://host:1?listen").unwrap(), ("host".to_string(), 1, "listen"));
        assert_eq!(split_tcp_url("tcp://[::1]:80?listen=1&timeout=5").unwrap().0, "::1");
        assert_eq!(split_tcp_url("tcp://[::1]:80?listen=1&timeout=5").unwrap().2, "listen=1&timeout=5");
        assert_eq!(split_tcp_url("tcp://:9000?listen").unwrap(), (String::new(), 9000, "listen"));
        assert_eq!(split_tcp_url("TCP:localhost:7").unwrap(), ("localhost".to_string(), 7, ""));
        assert_eq!(split_tcp_url("tcp://h:5/ignored?listen").unwrap(), ("h".to_string(), 5, "listen"));
        for bad in ["tcp://host", "tcp://host:", "tcp://host:x", "tcp://host:0", "tcp://[::1:80", "tcp://[::1]"] {
            assert!(split_tcp_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn tcp_options() {
        let u = "tcp://h:1";
        let d = SocketOptions::tcp(u, "", &Options::new()).unwrap();
        assert!(!d.listen && d.rw_timeout.is_none() && d.listen_timeout.is_none());
        assert_eq!(d.open_timeout, Some(DEFAULT_CONNECT_TIMEOUT));

        let o = SocketOptions::tcp(u, "listen", &Options::new()).unwrap();
        assert!(o.listen);
        assert!(SocketOptions::tcp(u, "listen=1", &Options::new()).unwrap().listen);
        assert!(!SocketOptions::tcp(u, "listen=0", &opts(&[("listen", "1")])).unwrap().listen);

        let o = SocketOptions::tcp(
            u,
            "timeout=250000&listen_timeout=1500&recv_buffer_size=1048576&tcp_nodelay=1",
            &opts(&[("send_buffer_size", "2M"), ("video_size", "4x4"), ("rw_timeout", "9000000")]),
        )
        .unwrap();
        assert_eq!(o.rw_timeout, Some(Duration::from_millis(250)));
        assert_eq!(o.open_timeout, Some(Duration::from_millis(250)));
        assert_eq!(o.listen_timeout, Some(Duration::from_millis(1500)));
        assert_eq!(o.recv_buffer_size, Some(1 << 20));
        assert_eq!(o.send_buffer_size, Some(2_000_000));
        assert!(o.tcp_nodelay);

        // rw_timeout alone leaves the connect timeout at its default; timeout wins over it
        // whatever the order.
        let o = SocketOptions::tcp(u, "", &opts(&[("rw_timeout", "3000000")])).unwrap();
        assert_eq!((o.rw_timeout, o.open_timeout), (Some(Duration::from_secs(3)), Some(DEFAULT_CONNECT_TIMEOUT)));
        let o = SocketOptions::tcp(u, "", &opts(&[("timeout", "1000000"), ("rw_timeout", "3000000")])).unwrap();
        assert_eq!(o.rw_timeout, Some(Duration::from_secs(1)));
        // -1 and 0 mean "no timeout".
        let o = SocketOptions::tcp(u, "timeout=-1&listen_timeout=-1", &Options::new()).unwrap();
        assert_eq!((o.rw_timeout, o.listen_timeout), (None, None));

        assert!(SocketOptions::tcp(u, "timeout=soon", &Options::new()).is_err());
        assert!(SocketOptions::tcp(u, "local_port=99999", &Options::new()).is_err());
    }

    #[test]
    fn unix_options_and_paths() {
        assert_eq!(unix_path("unix:/tmp/a.sock").unwrap(), "/tmp/a.sock");
        assert_eq!(unix_path("unix:///tmp/a.sock").unwrap(), "///tmp/a.sock");
        assert_eq!(unix_path("unix:rel.sock?x=1").unwrap(), "rel.sock?x=1");
        assert!(unix_path("unix:").is_err());
        let o = SocketOptions::unix("unix:/x", &opts(&[("listen", "1"), ("timeout", "300")])).unwrap();
        assert!(o.listen);
        assert_eq!(o.listen_timeout, Some(Duration::from_millis(300)));
        assert_eq!(o.open_timeout, Some(Duration::from_millis(300)));
        assert!(SocketOptions::unix("unix:/x", &opts(&[("type", "datagram")])).is_err());
    }
}
