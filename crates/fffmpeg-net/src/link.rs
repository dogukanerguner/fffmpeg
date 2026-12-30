//! The connection under RTMP and RTSP: TCP or TLS, connecting or accepting one peer, with
//! waits that end at a timeout or when the program is asked to stop.
use crate::log::verbose;
use fffmpeg_core::io::interrupted;
use fffmpeg_core::Options;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// How long one connection attempt may take when no timeout is given (as ffmpeg's tcp).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// A blocked call returns this often to look at the clock and at the stop request.
const SLICE: Duration = Duration::from_millis(200);

/// How long setting up a TLS connection may take when no timeout is given.
const SETUP_TIMEOUT: Duration = Duration::from_secs(15);

/// Once the program was asked to stop, a peer that takes no data is given up after this.
const LAST_WORDS: Duration = Duration::from_secs(5);

/// What a connection is made with.
#[derive(Clone, Debug, Default)]
pub struct LinkOptions {
    /// Limit for connecting and for every wait on the connection.
    pub rw_timeout: Option<Duration>,
    /// How long to wait for the peer in listen mode.
    pub listen_timeout: Option<Duration>,
    /// Unset: on.
    pub tcp_nodelay: Option<bool>,
    /// For the TLS configuration.
    pub tls: Options,
}

/// A TCP socket whose calls return `WouldBlock` after at most a [`SLICE`].
///
/// Not with the timeouts of the socket on Windows: a call that ended with one leaves the
/// socket in a state that is not specified, and the system may still hold the buffer. There
/// the socket never waits, and the waiting is done here.
struct Tcp {
    s: TcpStream,
    /// False: do not wait at all.
    wait: bool,
}

impl Tcp {
    fn new(s: TcpStream) -> io::Result<Tcp> {
        if cfg!(windows) {
            s.set_nonblocking(true)?;
        } else {
            s.set_read_timeout(Some(SLICE))?;
            s.set_write_timeout(Some(SLICE))?;
        }
        Ok(Tcp { s, wait: true })
    }

    fn set_wait(&mut self, wait: bool) -> io::Result<()> {
        self.wait = wait;
        if cfg!(windows) {
            return Ok(());
        }
        self.s.set_nonblocking(!wait)
    }

    fn patiently<T>(&mut self, mut call: impl FnMut(&mut TcpStream) -> io::Result<T>) -> io::Result<T> {
        let start = Instant::now();
        loop {
            match call(&mut self.s) {
                Err(e)
                    if cfg!(windows)
                        && self.wait
                        && e.kind() == io::ErrorKind::WouldBlock
                        && start.elapsed() < SLICE =>
                {
                    std::thread::sleep(Duration::from_millis(1))
                }
                r => return r,
            }
        }
    }
}

impl Read for Tcp {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.patiently(|s| s.read(buf))
    }
}

impl Write for Tcp {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.patiently(|s| s.write(buf))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

enum Sock {
    Plain(Tcp),
    #[cfg(feature = "http")]
    Client(Box<rustls::StreamOwned<rustls::ClientConnection, Tcp>>),
    #[cfg(feature = "http")]
    Server(Box<rustls::StreamOwned<rustls::ServerConnection, Tcp>>),
}

impl Sock {
    fn tcp(&mut self) -> &mut Tcp {
        match self {
            Sock::Plain(s) => s,
            #[cfg(feature = "http")]
            Sock::Client(s) => &mut s.sock,
            #[cfg(feature = "http")]
            Sock::Server(s) => &mut s.sock,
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
    /// Bytes received.
    pub received: u64,
}

/// `what: cause`, keeping the kind (the exit status is made from it).
pub fn context(what: impl std::fmt::Display, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("{what}: {e}"))
}

fn stopped() -> io::Error {
    io::Error::other("stopped while waiting for the connection")
}

fn resolve(host: &str, port: u16) -> io::Result<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| {
            // The resolver's errors have no useful kind; ffmpeg reports an I/O error.
            io::Error::other(format!("failed to resolve host '{host}': {e}"))
        })?
        .collect();
    if addrs.is_empty() {
        return Err(io::Error::other(format!("host '{host}' has no address")));
    }
    Ok(addrs)
}

fn nobody() -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, "nobody connected in time")
}

/// A port on which peers may connect.
pub struct Listener {
    tcp: TcpListener,
    options: LinkOptions,
    #[cfg(feature = "http")]
    config: Option<std::sync::Arc<rustls::ServerConfig>>,
}

impl Listener {
    pub fn open(o: &LinkOptions, host: &str, port: u16, tls: bool) -> io::Result<Listener> {
        #[cfg(not(feature = "http"))]
        if tls {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "TLS is not available in this build"));
        }
        // Before the wait, so that a missing certificate is not found out only then.
        #[cfg(feature = "http")]
        let config = match tls {
            true => Some(crate::tls::server("rtmps", &o.tls).map_err(crate::to_io)?),
            false => None,
        };
        let addrs = resolve(if host.is_empty() { "0.0.0.0" } else { host }, port)?;
        let tcp =
            TcpListener::bind(&addrs[..]).map_err(|e| context(format_args!("cannot listen on port {port}"), e))?;
        tcp.set_nonblocking(true)?;
        verbose!("waiting for a connection on {}", tcp.local_addr()?);
        Ok(Listener {
            tcp,
            options: o.clone(),
            #[cfg(feature = "http")]
            config,
        })
    }

    /// Who has connected, without waiting.
    pub fn next(&self) -> io::Result<Option<Link>> {
        let tcp = match self.tcp.accept() {
            Ok((s, from)) => {
                verbose!("connection from {from}");
                // Whether the mode is inherited depends on the system.
                s.set_nonblocking(false)?;
                s
            }
            Err(e)
                if would_block(&e)
                    || matches!(e.kind(), io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted) =>
            {
                return Ok(None)
            }
            Err(e) => return Err(context("accept failed", e)),
        };
        let link = Link::new(tcp, &self.options)?;
        #[cfg(feature = "http")]
        if let Some(config) = &self.config {
            let conn = rustls::ServerConnection::new(config.clone())
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("TLS setup failed: {e}")))?;
            let Sock::Plain(tcp) = link.sock else { unreachable!("a new link is plain") };
            let sock = Sock::Server(Box::new(rustls::StreamOwned::new(conn, tcp)));
            return Ok(Some(Link { sock, ..link }));
        }
        Ok(Some(link))
    }
}

impl Link {
    fn new(tcp: TcpStream, o: &LinkOptions) -> io::Result<Link> {
        // Every message is handed over in one piece, so nothing is gained by holding back
        // small segments.
        let _ = tcp.set_nodelay(o.tcp_nodelay.unwrap_or(true));
        Ok(Link { sock: Sock::Plain(Tcp::new(tcp)?), timeout: o.rw_timeout, received: 0 })
    }

    pub fn connect(o: &LinkOptions, host: &str, port: u16, tls: bool) -> io::Result<Link> {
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
    pub fn accept(o: &LinkOptions, host: &str, port: u16, tls: bool) -> io::Result<Link> {
        let listener = Listener::open(o, host, port, tls)?;
        let start = Instant::now();
        loop {
            if let Some(link) = listener.next()? {
                return Ok(link);
            }
            if interrupted() {
                return Err(stopped());
            }
            if o.listen_timeout.is_some_and(|t| start.elapsed() >= t) {
                return Err(nobody());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[cfg(feature = "http")]
    fn client_tls(self, o: &LinkOptions, host: &str) -> io::Result<Link> {
        let config = crate::tls::client(&o.tls).map_err(crate::to_io)?;
        let conn = crate::tls::client_session(config, host)?;
        let Link { sock: Sock::Plain(tcp), timeout, received } = self else { unreachable!("a new link is plain") };
        let mut tls = rustls::StreamOwned::new(conn, tcp);
        let start = Instant::now();
        let limit = timeout.unwrap_or(SETUP_TIMEOUT);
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
        Ok(Link { sock: Sock::Client(Box::new(tls)), timeout, received })
    }

    #[cfg(not(feature = "http"))]
    fn client_tls(self, _: &LinkOptions, _: &str) -> io::Result<Link> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "TLS is not available in this build"))
    }

    pub fn peer(&mut self) -> io::Result<std::net::SocketAddr> {
        self.sock.tcp().s.peer_addr()
    }

    /// Our own address of the connection.
    pub fn local(&mut self) -> io::Result<std::net::SocketAddr> {
        self.sock.tcp().s.local_addr()
    }

    /// The timeout the user gave.
    pub fn timeout(&self) -> Option<Duration> {
        self.timeout
    }

    /// Read what there is, waiting for the first byte until `limit`. 0: the peer closed
    /// the connection, or the program is to stop.
    pub fn read(&mut self, buf: &mut [u8], limit: Option<Duration>) -> io::Result<usize> {
        let start = Instant::now();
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
                    if limit.is_some_and(|t| start.elapsed() >= t) {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "timed out waiting for data"));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Read without waiting. `None`: nothing there.
    pub fn poll(&mut self, buf: &mut [u8]) -> io::Result<Option<usize>> {
        self.sock.tcp().set_wait(false)?;
        let r = loop {
            match self.sock.read(buf) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                r => break r,
            }
        };
        self.sock.tcp().set_wait(true)?;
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
                    if limit.is_some_and(|t| since.elapsed() >= t) {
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
        if tcp.s.shutdown(std::net::Shutdown::Write).is_err() {
            return;
        }
        let start = Instant::now();
        let mut sink = [0u8; 4096];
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
