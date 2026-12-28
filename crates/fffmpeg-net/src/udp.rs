//! The `udp://` protocol: MPEG-TS (or any byte stream) in datagrams, unicast or multicast.
//!
//! ```text
//! udp://host:port                 output: send to host; input: receive on host:port
//! udp://@:port, udp://:port       input: receive on every address
//! udp://239.1.1.1:port            multicast: join the group, or send to it
//! ```
//!
//! Options, on the command line or in the URL query (which wins):
//!
//! | option | meaning |
//! |---|---|
//! | `pkt_size` | largest datagram sent (default 1472; whole 188 byte packets, 1316, for MPEG-TS) |
//! | `localaddr`, `localport` | the address (also: the multicast interface) and port to bind |
//! | `reuse` | 1: allow others to bind the same port (always so for multicast) |
//! | `ttl` | multicast time to live (default 16) |
//! | `broadcast` | 1: allow sending to a broadcast address |
//! | `buffer_size` | socket buffer in bytes (default: 384 KiB for input) |
//! | `fifo_size` | receive queue in units of 188 bytes (default 28672) |
//! | `timeout`, `rw_timeout` | input: end after this many microseconds of silence (an error when nothing ever came) |
//!
//! UDP loses data when the receiver does not keep up. Receiving runs in a thread of its own,
//! so that only a queue that is full loses any; that is said once.
use crate::log::{verbose, warning};
use fffmpeg_core::io::interrupted;
use fffmpeg_core::{Error, Input, Options, Output, Result};
use socket2::{Domain, Protocol, Socket, Type};
use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const TS_PACKET: usize = 188;
/// What fits an Ethernet frame: the default size, and the one for transport streams.
const PACKET: usize = 1472;
/// A datagram that is not full is held back no longer than this once more data comes.
const LINGER: Duration = Duration::from_millis(20);

#[derive(Debug, PartialEq)]
struct UdpOptions {
    host: String,
    port: u16,
    pkt_size: Option<usize>,
    local_addr: Option<IpAddr>,
    local_port: u16,
    reuse: bool,
    ttl: u32,
    broadcast: bool,
    buffer_size: Option<usize>,
    fifo: usize,
    timeout: Option<Duration>,
}

fn parse(url: &str, options: &Options) -> Result<UdpOptions> {
    let bad = |what: String| Error::arg(format!("{url}: {what}"));
    let rest = url.split_once(':').map_or("", |(_, r)| r);
    let rest = rest.strip_prefix("//").unwrap_or(rest);
    let (addr, query) = rest.split_once('?').unwrap_or((rest, ""));
    let addr = addr.split('/').next().unwrap_or(addr);
    let addr = addr.strip_prefix('@').unwrap_or(addr);
    let (host, port) = addr.rsplit_once(':').ok_or_else(|| bad("a port is required (udp://host:port)".into()))?;
    let port: u16 = port.parse().ok().filter(|p| *p != 0).ok_or_else(|| bad("invalid port".into()))?;
    let host = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
    let mut o = UdpOptions {
        host: host.to_string(),
        port,
        pkt_size: None,
        local_addr: None,
        local_port: 0,
        reuse: false,
        ttl: 16,
        broadcast: false,
        buffer_size: None,
        fifo: 7 * 4096 * TS_PACKET,
        timeout: None,
    };
    let given = options.iter().map(|(k, v)| (k, v, false));
    let in_url = query.split('&').filter(|p| !p.is_empty()).map(|p| {
        let (k, v) = p.split_once('=').unwrap_or((p, "1"));
        (k, v, true)
    });
    for (k, v, in_url) in given.chain(in_url) {
        let number = || v.trim().parse::<u64>().map_err(|_| bad(format!("invalid value '{v}' for option '{k}'")));
        let flag = || !matches!(v, "0" | "false" | "no" | "off");
        match k {
            "pkt_size" => o.pkt_size = Some(number()?.clamp(1, 65_507) as usize),
            "localaddr" | "local_addr" => {
                o.local_addr = Some(v.parse().map_err(|_| bad(format!("invalid address '{v}' for option '{k}'")))?)
            }
            "localport" | "local_port" => {
                o.local_port = u16::try_from(number()?).map_err(|_| bad(format!("invalid port '{v}'")))?
            }
            "reuse" | "reuse_socket" => o.reuse = flag(),
            "ttl" => o.ttl = number()?.min(255) as u32,
            "broadcast" => o.broadcast = flag(),
            "buffer_size" => o.buffer_size = Some(number()? as usize).filter(|n| *n > 0),
            "fifo_size" => o.fifo = (number()? as usize).saturating_mul(TS_PACKET).max(65_536),
            "timeout" | "rw_timeout" => o.timeout = Some(number()?).filter(|n| *n > 0).map(Duration::from_micros),
            // a full queue never ends the input here
            "overrun_nonfatal" => {}
            // (the dictionary also has the options of the format)
            _ if in_url => warning!("{url}: unknown udp option '{k}' ignored"),
            _ => {}
        }
    }
    Ok(o)
}

pub(crate) fn io_error(url: &str, what: &str, e: io::Error) -> Error {
    Error::Io(io::Error::new(e.kind(), format!("{url}: {what}: {e}")))
}

pub(crate) fn resolve(url: &str, host: &str, port: u16) -> Result<SocketAddr> {
    let mut all =
        (host, port).to_socket_addrs().map_err(|e| io_error(url, "could not resolve the host", e))?.collect::<Vec<_>>();
    // IPv4 first: `localhost` means 127.0.0.1 to most senders and receivers
    all.sort_by_key(|a| !a.is_ipv4());
    all.first().copied().ok_or_else(|| Error::arg(format!("{url}: no address for '{host}'")))
}

pub(crate) fn socket(url: &str, addr: &SocketAddr) -> Result<Socket> {
    Socket::new(Domain::for_address(*addr), Type::DGRAM, Some(Protocol::UDP))
        .map_err(|e| io_error(url, "could not create a socket", e))
}

pub(crate) fn bind(url: &str, s: &Socket, addr: SocketAddr, reuse: bool) -> Result<()> {
    if reuse {
        s.set_reuse_address(true).map_err(|e| io_error(url, "could not set SO_REUSEADDR", e))?;
        #[cfg(all(unix, not(any(target_os = "solaris", target_os = "illumos"))))]
        let _ = s.set_reuse_port(true);
    }
    s.bind(&addr.into()).map_err(|e| io_error(url, &format!("could not bind {addr}"), e))
}

pub fn open_output(url: &str, options: &Options) -> Result<Output> {
    let o = parse(url, options)?;
    if o.host.is_empty() {
        return Err(Error::arg(format!("{url}: a host to send to is required")));
    }
    let to = resolve(url, &o.host, o.port)?;
    let s = socket(url, &to)?;
    if o.local_addr.is_some() || o.local_port != 0 {
        let any = if to.is_ipv4() { IpAddr::from([0u8; 4]) } else { IpAddr::from([0u8; 16]) };
        bind(url, &s, SocketAddr::new(o.local_addr.unwrap_or(any), o.local_port), o.reuse)?;
    }
    if let Some(n) = o.buffer_size {
        let _ = s.set_send_buffer_size(n);
    }
    s.set_broadcast(o.broadcast).map_err(|e| io_error(url, "could not set the broadcast mode", e))?;
    to_group(url, &s, to.ip(), o.ttl, o.local_addr)?;
    // Not connected: a receiver that is not there yet would make sending fail.
    let w = Sender { socket: s.into(), to, size: o.pkt_size, buf: Vec::with_capacity(PACKET), since: Instant::now() };
    Ok(Output::from_writer(Box::new(w), url))
}

/// What sending to a multicast group takes; nothing for other addresses.
pub(crate) fn to_group(url: &str, s: &Socket, to: IpAddr, ttl: u32, local: Option<IpAddr>) -> Result<()> {
    let set = |what: &str, r: io::Result<()>| r.map_err(|e| io_error(url, &format!("could not set the {what}"), e));
    match (to, local) {
        (to, _) if !to.is_multicast() => {}
        (IpAddr::V4(_), from) => {
            set("ttl", s.set_multicast_ttl_v4(ttl))?;
            if let Some(IpAddr::V4(i)) = from {
                set("multicast interface", s.set_multicast_if_v4(&i))?;
            }
        }
        (IpAddr::V6(_), _) => set("ttl", s.set_multicast_hops_v6(ttl))?,
    }
    Ok(())
}

/// Cuts the stream into datagrams.
struct Sender {
    socket: UdpSocket,
    to: SocketAddr,
    /// `pkt_size`; otherwise the size follows the data.
    size: Option<usize>,
    buf: Vec<u8>,
    /// When the oldest byte of `buf` came.
    since: Instant,
}

/// One datagram, whether somebody is there for it or not.
pub(crate) fn send(socket: &UdpSocket, d: &[u8], to: SocketAddr) -> io::Result<()> {
    loop {
        match socket.send_to(d, to) {
            Ok(_) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            // The queue of the network interface is full (BSD systems do not wait).
            Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.raw_os_error() == Some(55) && cfg!(unix) => {
                std::thread::sleep(Duration::from_micros(500))
            }
            // "nobody listens there": not a reason to stop
            Err(e) if matches!(e.kind(), io::ErrorKind::ConnectionRefused | io::ErrorKind::ConnectionReset) => {
                return Ok(())
            }
            Err(e) => return Err(e),
        }
    }
}

impl Sender {
    fn send(&self, d: &[u8]) -> io::Result<()> {
        send(&self.socket, d, self.to)
    }
    fn size(&self) -> usize {
        match self.size {
            Some(n) => n,
            None if self.buf.first() == Some(&0x47) => PACKET / TS_PACKET * TS_PACKET,
            None => PACKET,
        }
    }
    fn send_all(&mut self) -> io::Result<()> {
        let buf = std::mem::take(&mut self.buf);
        let r = if buf.is_empty() { Ok(()) } else { self.send(&buf) };
        self.buf = buf;
        self.buf.clear();
        r
    }
}

impl Write for Sender {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.is_empty() {
            self.since = Instant::now();
        }
        self.buf.extend_from_slice(data);
        let size = self.size();
        let full = self.buf.len() / size * size;
        for d in self.buf[..full].chunks(size) {
            self.send(d)?;
        }
        if full > 0 {
            self.buf.drain(..full);
            self.since = Instant::now();
        } else if self.since.elapsed() > LINGER {
            self.send_all()?;
        }
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.send_all()
    }
}

impl Drop for Sender {
    fn drop(&mut self) {
        let _ = self.send_all();
    }
}

pub fn open_input(url: &str, options: &Options) -> Result<Input> {
    let o = parse(url, options)?;
    let addr = resolve(url, if o.host.is_empty() { "0.0.0.0" } else { &o.host }, o.port)?;
    let s = socket(url, &addr)?;
    let group = addr.ip().is_multicast();
    // Windows cannot bind a group address.
    let any = if addr.is_ipv4() { IpAddr::from([0u8; 4]) } else { IpAddr::from([0u8; 16]) };
    let at = match (group, o.local_addr) {
        (true, _) if cfg!(windows) => any,
        (true, _) => addr.ip(),
        (false, Some(local)) => local,
        // `udp://sender:port` as people write it: the address is not ours, any will do
        (false, None) if UdpSocket::bind((addr.ip(), 0)).is_err() => any,
        (false, None) => addr.ip(),
    };
    let mut size = o.buffer_size.unwrap_or(384 * 1024);
    while s.set_recv_buffer_size(size).is_err() && size > 65_536 {
        size /= 2;
    }
    bind(url, &s, SocketAddr::new(at, o.port), o.reuse || group)?;
    if group {
        let r = match (addr.ip(), o.local_addr) {
            (IpAddr::V4(g), Some(IpAddr::V4(i))) => s.join_multicast_v4(&g, &i),
            (IpAddr::V4(g), _) => s.join_multicast_v4(&g, &Ipv4Addr::UNSPECIFIED),
            (IpAddr::V6(g), _) => s.join_multicast_v6(&g, 0),
        };
        r.map_err(|e| io_error(url, "could not join the multicast group", e))?;
    }
    verbose!("{url}: receiving on {at}, port {}", o.port);
    let socket: UdpSocket = s.into();
    set_wait(&socket, LOOK).map_err(|e| io_error(url, "could not set the read timeout", e))?;
    let shared = Arc::new(Shared::default());
    let (queue, name) = (shared.clone(), url.to_string());
    std::thread::Builder::new()
        .name("udp".into())
        .spawn(move || collect(&socket, &queue, o.fifo, &name))
        .map_err(Error::Io)?;
    let r = Receiver { shared, timeout: o.timeout, url: url.to_string(), received: false };
    Ok(Input::from_reader(Box::new(r), url))
}

/// A thread that receives looks this often whether it is still wanted.
const LOOK: Duration = Duration::from_millis(200);

/// How long [`receive`] waits. Not with the timeout of the socket on Windows: there a call can
/// return at its end although the system still holds the buffer (error 997, "Overlapped I/O
/// operation is in progress") and writes to it later. A socket that never waits has no such
/// operations.
pub(crate) fn set_wait(s: &UdpSocket, time: Duration) -> io::Result<()> {
    if cfg!(windows) {
        s.set_nonblocking(true)
    } else {
        s.set_read_timeout(Some(time))
    }
}

/// The next datagram, if there is one within `time`, which [`set_wait`] knows.
pub(crate) fn receive(s: &UdpSocket, buf: &mut [u8], time: Duration) -> io::Result<(usize, SocketAddr)> {
    let start = Instant::now();
    loop {
        match s.recv_from(buf) {
            Err(e) if cfg!(windows) && e.kind() == io::ErrorKind::WouldBlock && start.elapsed() < time => {
                std::thread::sleep(Duration::from_millis(1))
            }
            r => return r,
        }
    }
}

#[derive(Default)]
struct Queue {
    data: VecDeque<u8>,
    error: Option<io::Error>,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    arrived: Condvar,
    closed: AtomicBool,
}

fn collect(socket: &UdpSocket, shared: &Shared, limit: usize, url: &str) {
    let mut buf = vec![0u8; 65_536];
    let mut told = false;
    while !shared.closed.load(Ordering::Relaxed) {
        let r = receive(socket, &mut buf, LOOK);
        let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        match r {
            Ok((n, _)) if q.data.len() + n > limit => {
                if !std::mem::replace(&mut told, true) {
                    warning!("{url}: the receive queue is full, data is lost (-fifo_size makes it larger)");
                }
            }
            Ok((n, _)) => q.data.extend(&buf[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                        | io::ErrorKind::ConnectionReset
                ) => {}
            Err(e) => {
                q.error = Some(e);
                shared.arrived.notify_all();
                return;
            }
        }
        shared.arrived.notify_all();
    }
}

struct Receiver {
    shared: Arc<Shared>,
    timeout: Option<Duration>,
    url: String,
    received: bool,
}

impl Read for Receiver {
    /// Waits for data; the input ends when the program is asked to stop.
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let start = Instant::now();
        let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if !q.data.is_empty() || out.is_empty() {
                self.received |= !q.data.is_empty();
                return q.data.read(out);
            }
            if let Some(e) = q.error.take() {
                return Err(e);
            }
            if interrupted() {
                return Ok(0);
            }
            if self.timeout.is_some_and(|t| start.elapsed() >= t) {
                if self.received {
                    // the sender stopped: what came is a complete recording
                    warning!("{}: nothing came for {:?}, ending", self.url, start.elapsed());
                    return Ok(0);
                }
                return Err(io::Error::new(io::ErrorKind::TimedOut, format!("{}: nothing was received", self.url)));
            }
            let nap = Duration::from_millis(100).min(self.timeout.unwrap_or(Duration::MAX));
            q = self.shared.arrived.wait_timeout(q, nap).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

impl Drop for Receiver {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::Relaxed);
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
    fn urls_and_options() {
        let o = parse("udp://@:5000?pkt_size=1316&reuse", &opts(&[("pkt_size", "9"), ("ttl", "3")])).unwrap();
        assert_eq!((o.host.as_str(), o.port, o.pkt_size, o.reuse, o.ttl), ("", 5000, Some(1316), true, 3));
        let o = parse("udp://[ff02::1]:99", &opts(&[("timeout", "2000000")])).unwrap();
        assert_eq!((o.host.as_str(), o.timeout), ("ff02::1", Some(Duration::from_secs(2))));
        for bad in ["udp://host", "udp://host:0", "udp://host:x", "udp://h:1?pkt_size=many"] {
            assert!(parse(bad, &opts(&[])).is_err(), "{bad}");
        }
    }

    #[test]
    fn datagram_sizes() {
        let rx = UdpSocket::bind("127.0.0.1:0").unwrap();
        rx.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let url = format!("udp://{}", rx.local_addr().unwrap());
        let sizes = |fill: u8, options: &Options| {
            let mut out = open_output(&url, options).unwrap();
            out.write(&vec![fill; 3000]).unwrap();
            drop(out);
            let mut sizes = Vec::new();
            let mut b = [0u8; 4000];
            while sizes.iter().sum::<usize>() < 3000 {
                sizes.push(rx.recv(&mut b).unwrap());
            }
            sizes
        };
        assert_eq!(sizes(0x47, &opts(&[])), [1316, 1316, 368]);
        assert_eq!(sizes(0x00, &opts(&[])), [1472, 1472, 56]);
        assert_eq!(sizes(0x47, &opts(&[("pkt_size", "2000")])), [2000, 1000]);
    }

    #[test]
    fn receives_what_is_sent_and_gives_up_in_silence() {
        let port = UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let url = format!("udp://127.0.0.1:{port}");
        let mut input = open_input(&url, &opts(&[("timeout", "500000")])).unwrap();
        let data: Vec<u8> = (0..20_000u32).map(|i| ((i * 31) >> 3) as u8).collect();
        let mut out = open_output(&url, &opts(&[])).unwrap();
        out.write(&data).unwrap();
        drop(out);
        let mut got = vec![0u8; data.len()];
        input.read_exact(&mut got).unwrap();
        assert!(got == data);
        assert!(input.read_exact(&mut got).is_err());
    }
}
