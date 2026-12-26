//! The connection under RTMP: TCP or TLS, connecting or accepting one peer, with waits
//! that end at a timeout or when the program is asked to stop.
use super::options::RtmpOptions;
use crate::log::verbose;
use fffmpeg_core::io::interrupted;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// How long one connection attempt may take when no timeout is given (as ffmpeg's tcp).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// A blocked call returns this often to look at the clock and at the stop request. On
/// Windows a socket must not be used on after a timed-out call, so there a wait lasts
/// until the timeout the user gave.
const SLICE: Option<Duration> = if cfg!(unix) { Some(Duration::from_millis(200)) } else { None };

/// Once the program was asked to stop, a peer that takes no data is given up after this.
const LAST_WORDS: Duration = Duration::from_secs(5);

enum Sock {
    Plain(TcpStream),
    #[cfg(feature = "http")]
    Client(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
    #[cfg(feature = "http")]
    Server(Box<rustls::StreamOwned<rustls::ServerConnection, TcpStream>>),
}

impl Sock {
    fn tcp(&self) -> &TcpStream {
        match self {
            Sock::Plain(s) => s,
            #[cfg(feature = "http")]
            Sock::Client(s) => &s.sock,
            #[cfg(feature = "http")]
            Sock::Server(s) => &s.sock,
        }
    }
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Sock::Plain(s) => s.read(buf),
            #[cfg(feature = "http")]
            Sock::Client(s) => s.read(buf),
            #[cfg(feature = "http")]
            Sock::Server(s) => s.read(buf),
        }
    }
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Sock::Plain(s) => s.write(buf),
            #[cfg(feature = "http")]
            Sock::Client(s) => s.write(buf),
            #[cfg(feature = "http")]
            Sock::Server(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Sock::Plain(_) => Ok(()),
            #[cfg(feature = "http")]
            Sock::Client(s) => s.flush(),
            #[cfg(feature = "http")]
            Sock::Server(s) => s.flush(),
        }
    }
}

fn would_block(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
}

pub struct Link {
    sock: Sock,
    timeout: Option<Duration>,
    /// The timeout set on the socket, where a wait is one call.
    read_limit: Option<Duration>,
    /// Bytes received.
    pub received: u64,
}

/// `what: cause`, keeping the kind (the exit status is made from it).
pub fn context(what: impl std::fmt::Display, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("{what}: {e}"))
}

fn stopped() -> io::Error {
    io::Error::new(io::ErrorKind::Other, "stopped while waiting for the connection")
}

fn resolve(host: &str, port: u16) -> io::Result<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| {
            // The resolver's errors have no useful kind; ffmpeg reports an I/O error.
            io::Error::new(io::ErrorKind::Other, format!("failed to resolve host '{host}': {e}"))
        })?
        .collect();
    if addrs.is_empty() {
        return Err(io::Error::new(io::ErrorKind::Other, format!("host '{host}' has no address")));
    }
    Ok(addrs)
}

impl Link {
    fn new(tcp: TcpStream, o: &RtmpOptions) -> io::Result<Link> {
        // Every message is handed over in one piece, so nothing is gained by holding back
        // small segments.
        let _ = tcp.set_nodelay(o.tcp_nodelay.unwrap_or(true));
        let slice = match (SLICE, o.rw_timeout) {
            (Some(s), Some(t)) => Some(s.min(t)),
            (s, t) => s.or(t),
        };
        tcp.set_read_timeout(slice)?;
        tcp.set_write_timeout(slice)?;
        Ok(Link { sock: Sock::Plain(tcp), timeout: o.rw_timeout, read_limit: slice, received: 0 })
    }

    pub fn connect(o: &RtmpOptions, host: &str, port: u16, tls: bool) -> io::Result<Link> {
        let limit = o.rw_timeout.unwrap_or(CONNECT_TIMEOUT);
        let mut last = None;
        for addr in resolve(host, port)? {
            verbose!("connecting to {addr}");
            match TcpStream::connect_timeout(&addr, limit) {
                Ok(tcp) => {
                    let link = Link::new(tcp, o)?;
                    return if tls { link.client_tls(o, host) } else { Ok(link) };
                }
                Err(e) if would_block(&e) => {
                    last = Some(io::Error::new(io::ErrorKind::TimedOut, format!("connection to {addr} timed out")))
                }
                Err(e) => last = Some(context(format_args!("connection to {addr} failed"), e)),
            }
        }
        Err(last.unwrap_or_else(|| io::ErrorKind::NotFound.into()))
    }

    /// Wait for one peer. Later connections are refused.
    pub fn accept(o: &RtmpOptions, host: &str, port: u16, tls: bool) -> io::Result<Link> {
        // Before the wait, so that a missing certificate is not found out only then.
        #[cfg(feature = "http")]
        let config = match tls {
            true => Some(crate::tls::server("rtmps", &o.tls).map_err(super::to_io)?),
            false => None,
        };
        let addrs = resolve(if host.is_empty() { "0.0.0.0" } else { host }, port)?;
        let listener =
            TcpListener::bind(&addrs[..]).map_err(|e| context(format_args!("cannot listen on port {port}"), e))?;
        listener.set_nonblocking(true)?;
        verbose!("waiting for a connection on {}", listener.local_addr()?);
        let start = Instant::now();
        let tcp = loop {
            match listener.accept() {
                Ok((s, from)) => {
                    verbose!("connection from {from}");
                    // Whether the mode is inherited depends on the system.
                    s.set_nonblocking(false)?;
                    break s;
                }
                Err(e)
                    if would_block(&e)
                        || matches!(e.kind(), io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted) => {}
                Err(e) => return Err(context("accept failed", e)),
            }
            if interrupted() {
                return Err(stopped());
            }
            if o.listen_timeout.is_some_and(|t| start.elapsed() >= t) {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "nobody connected in time"));
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        drop(listener);
        let link = Link::new(tcp, o)?;
        #[cfg(feature = "http")]
        if let Some(config) = config {
            let conn = rustls::ServerConnection::new(config)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("TLS setup failed: {e}")))?;
            let Sock::Plain(tcp) = link.sock else { unreachable!("a new link is plain") };
            let sock = Sock::Server(Box::new(rustls::StreamOwned::new(conn, tcp)));
            return Ok(Link { sock, ..link });
        }
        #[cfg(not(feature = "http"))]
        if tls {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "TLS is not available in this build"));
        }
        Ok(link)
    }

    #[cfg(feature = "http")]
    fn client_tls(self, o: &RtmpOptions, host: &str) -> io::Result<Link> {
        let config = crate::tls::client(&o.tls).map_err(super::to_io)?;
        let conn = crate::tls::client_session(config, host)?;
        let Link { sock: Sock::Plain(tcp), timeout, read_limit, received } = self else {
            unreachable!("a new link is plain")
        };
        let mut tls = rustls::StreamOwned::new(conn, tcp);
        let start = Instant::now();
        let limit = timeout.unwrap_or(super::SETUP_TIMEOUT);
        while tls.conn.is_handshaking() {
            match tls.conn.complete_io(&mut tls.sock) {
                Ok(_) => {}
                Err(e) if would_block(&e) && start.elapsed() < limit && !interrupted() => {}
                Err(e) if would_block(&e) => {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "the TLS handshake timed out"))
                }
                Err(e) => return Err(context("TLS handshake failed", e)),
            }
        }
        Ok(Link { sock: Sock::Client(Box::new(tls)), timeout, read_limit, received })
    }

    #[cfg(not(feature = "http"))]
    fn client_tls(self, _: &RtmpOptions, _: &str) -> io::Result<Link> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "TLS is not available in this build"))
    }

    /// The timeout the user gave.
    pub fn timeout(&self) -> Option<Duration> {
        self.timeout
    }

    /// Read what there is, waiting for the first byte until `limit`. 0: the peer closed
    /// the connection, or the program is to stop.
    pub fn read(&mut self, buf: &mut [u8], limit: Option<Duration>) -> io::Result<usize> {
        let start = Instant::now();
        if SLICE.is_none() && limit != self.read_limit {
            // (zero is not a valid timeout)
            self.sock.tcp().set_read_timeout(limit.map(|t| t.max(Duration::from_millis(1))))?;
            self.read_limit = limit;
        }
        loop {
            match self.sock.read(buf) {
                Ok(n) => {
                    self.received += n as u64;
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                // TLS without a closing message: like the end of a TCP stream.
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(0),
                Err(e) if would_block(&e) => {
                    if interrupted() {
                        return Ok(0);
                    }
                    if SLICE.is_none() || limit.is_some_and(|t| start.elapsed() >= t) {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "timed out waiting for data"));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Read without waiting. `None`: nothing there.
    pub fn poll(&mut self, buf: &mut [u8]) -> io::Result<Option<usize>> {
        self.sock.tcp().set_nonblocking(true)?;
        let r = loop {
            match self.sock.read(buf) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                r => break r,
            }
        };
        self.sock.tcp().set_nonblocking(false)?;
        match r {
            Ok(n) => {
                self.received += n as u64;
                Ok(Some(n))
            }
            Err(e) if would_block(&e) => Ok(None),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(Some(0)),
            Err(e) => Err(e),
        }
    }

    /// Send everything. The time limit counts from the last byte the peer took.
    pub fn write_all(&mut self, mut data: &[u8]) -> io::Result<()> {
        let mut since = Instant::now();
        let mut flushing = false;
        loop {
            let r = if data.is_empty() {
                flushing = true;
                self.sock.flush().map(|()| 0)
            } else {
                self.sock.write(data)
            };
            match r {
                Ok(_) if flushing => return Ok(()),
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => {
                    data = &data[n..];
                    since = Instant::now();
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if would_block(&e) => {
                    let limit = if interrupted() { Some(LAST_WORDS) } else { self.timeout };
                    if SLICE.is_none() || limit.is_some_and(|t| since.elapsed() >= t) {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "timed out sending data"));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// End the connection so that the peer gets everything: say that no more data comes,
    /// then read until it closes too. (Closing with unread data waiting makes the system
    /// reset the connection, which can destroy what the peer has not read yet.)
    pub fn close(&mut self, limit: Duration) {
        match &mut self.sock {
            Sock::Plain(_) => {}
            #[cfg(feature = "http")]
            Sock::Client(s) => {
                s.conn.send_close_notify();
                let _ = s.flush();
            }
            #[cfg(feature = "http")]
            Sock::Server(s) => {
                s.conn.send_close_notify();
                let _ = s.flush();
            }
        }
        let tcp = self.sock.tcp();
        if tcp.shutdown(std::net::Shutdown::Write).is_err() {
            return;
        }
        let _ = tcp.set_read_timeout(Some(Duration::from_millis(100)));
        let start = Instant::now();
        let mut sink = [0u8; 4096];
        let mut tcp = tcp;
        while start.elapsed() < limit {
            match tcp.read(&mut sink) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) if would_block(&e) || e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
    }
}
