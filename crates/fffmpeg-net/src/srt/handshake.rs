//! Making a connection as a caller or as a listener (draft-sharabayko-srt-01, sections 3.2.1
//! and 4.3.1).
use super::crypto::{hmac, random, KeyError, Keys};
use super::options::{shown, Mode, SrtOptions};
use super::packet::{self, be32, control, Control, Packet};
use crate::log::{verbose, warning};
use fffmpeg_core::io::interrupted;
use socket2::{Domain, Protocol, Socket, Type};
use std::io;
use std::net::{IpAddr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::time::{Duration, Instant};

/// What we say we are: the features of this version without the optional ones.
const VERSION: u32 = 0x01_05_00;
/// Older peers shake hands in another way.
const OLDEST: u32 = 0x01_03_00;
const MAGIC: u16 = 0x4a17;
const INDUCTION: u32 = 1;
const CONCLUSION: u32 = 0xffff_ffff;
/// A handshake is repeated this often until it is answered.
const REPEAT: Duration = Duration::from_millis(250);

mod extension {
    pub const HSREQ: u16 = 1;
    pub const HSRSP: u16 = 2;
    pub const KMREQ: u16 = 3;
    pub const KMRSP: u16 = 4;
    pub const STREAM_ID: u16 = 5;
    pub const CONGESTION: u16 = 6;
    pub const FILTER: u16 = 7;
    pub const GROUP: u16 = 8;
}

pub mod flag {
    pub const TLPKTDROP: u32 = 0x08;
    pub const PERIODICNAK: u32 = 0x10;
    pub const STREAM: u32 = 0x40;
    /// Timestamps both ways, the key and the retransmission bits.
    pub const ALWAYS: u32 = 0x01 | 0x02 | 0x04 | 0x20;
}

mod reject {
    pub const ROGUE: u32 = 1004;
    pub const VERSION: u32 = 1008;
    pub const BADSECRET: u32 = 1010;
    pub const UNSECURE: u32 = 1011;
    pub const MESSAGEAPI: u32 = 1012;
    pub const CONGESTION: u32 = 1013;
    pub const FILTER: u32 = 1014;
    pub const GROUP: u32 = 1015;
}

/// Instead of the keys, a KMRSP can hold one word that says what is wrong.
const KM_NOSECRET: u32 = 3;
const KM_BADSECRET: u32 = 4;

#[derive(Debug, PartialEq)]
struct Handshake {
    version: u32,
    encryption: u16,
    extension: u16,
    isn: u32,
    mtu: u32,
    window: u32,
    kind: u32,
    id: u32,
    cookie: u32,
    extensions: Vec<(u16, Vec<u8>)>,
}

impl Handshake {
    fn new(kind: u32, id: u32, o: &SrtOptions) -> Handshake {
        Handshake {
            version: 5,
            encryption: 0,
            extension: 0,
            isn: 0,
            mtu: o.mss as u32,
            window: o.window as u32,
            kind,
            id,
            cookie: 0,
            extensions: Vec::new(),
        }
    }

    fn write(&self, peer: &SocketAddr) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        let mut word = |w: u32| out.extend_from_slice(&w.to_be_bytes());
        word(self.version);
        word((self.encryption as u32) << 16 | self.extension as u32);
        [self.isn, self.mtu, self.window, self.kind, self.id, self.cookie].into_iter().for_each(&mut word);
        match peer.ip() {
            IpAddr::V4(a) => [u32::from_le_bytes(a.octets()), 0, 0, 0].map(&mut word),
            IpAddr::V6(a) => {
                let o = a.octets();
                [0, 4, 8, 12].map(|i| word(u32::from_le_bytes([o[i], o[i + 1], o[i + 2], o[i + 3]])))
            }
        };
        for (kind, body) in &self.extensions {
            let words = body.len().div_ceil(4);
            out.extend_from_slice(&kind.to_be_bytes());
            out.extend_from_slice(&(words as u16).to_be_bytes());
            out.extend_from_slice(body);
            out.resize(out.len().next_multiple_of(4), 0);
        }
        out
    }

    fn read(b: &[u8]) -> Option<Handshake> {
        let mut rest = b.get(48..)?;
        let mut extensions = Vec::new();
        let w = |i: usize| be32(b, i * 4);
        while w(0) >= 5 && rest.len() >= 4 {
            let kind = (be32(rest, 0) >> 16) as u16;
            let len = (be32(rest, 0) & 0xffff) as usize * 4;
            extensions.push((kind, rest.get(4..4 + len)?.to_vec()));
            rest = &rest[4 + len..];
        }
        Some(Handshake {
            version: w(0),
            encryption: (w(1) >> 16) as u16,
            extension: w(1) as u16,
            isn: w(2),
            mtu: w(3),
            window: w(4),
            kind: w(5),
            id: w(6),
            cookie: w(7),
            extensions,
        })
    }

    fn get(&self, kind: u16) -> Option<&[u8]> {
        self.extensions.iter().find(|(k, _)| *k == kind).map(|(_, b)| &b[..])
    }
}

/// Texts travel as words with the bytes the other way round.
fn swap_words(text: &[u8]) -> Vec<u8> {
    let mut b = text.to_vec();
    b.resize(b.len().next_multiple_of(4), 0);
    b.chunks_exact_mut(4).for_each(|w| w.reverse());
    b
}

fn read_text(body: &[u8]) -> String {
    let b = swap_words(body);
    let end = b.iter().rposition(|c| *c != 0).map_or(0, |i| i + 1);
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// The version, the flags and the two delays of a HSREQ or HSRSP.
fn hello(o: &SrtOptions, receive: Duration, send: Duration) -> Vec<u8> {
    let mut flags = flag::ALWAYS;
    if o.drop_late {
        flags |= flag::TLPKTDROP;
    }
    if o.periodic_nak {
        flags |= flag::PERIODICNAK;
    }
    let ms = |d: Duration| d.as_millis().min(0xffff) as u32;
    [VERSION, flags, ms(receive) << 16 | ms(send)].iter().flat_map(|w| w.to_be_bytes()).collect()
}

struct Hello {
    version: u32,
    flags: u32,
    receive: Duration,
    send: Duration,
}

impl Hello {
    fn read(b: &[u8]) -> Option<Hello> {
        let ms = |v: u32| Duration::from_millis(v as u64 & 0xffff);
        let delays = be32(b, 8);
        (b.len() >= 12).then(|| Hello {
            version: be32(b, 0),
            flags: be32(b, 4),
            receive: ms(delays >> 16),
            send: ms(delays),
        })
    }
}

/// A connection that has just been made.
pub struct Connected {
    pub socket: UdpSocket,
    pub peer: SocketAddr,
    /// Zero of our timestamps.
    pub start: Instant,
    pub own_id: u32,
    pub peer_id: u32,
    pub send_isn: u32,
    pub receive_isn: u32,
    /// When the packet with this timestamp was sent, as far as we can tell.
    pub peer_time: (Instant, u32),
    pub rcv_latency: Duration,
    pub peer_latency: Duration,
    pub keys: Option<Keys>,
    pub peer_window: u32,
    pub peer_flags: u32,
    /// The listener's last word, for a caller that asks again.
    pub answer: Option<Vec<u8>>,
}

fn refused(name: &str, code: u32) -> io::Error {
    use io::ErrorKind::*;
    // `PermissionDenied` will not get better by trying again, `ResourceBusy` may.
    let (kind, why) = match code {
        // (the only answer of some servers, also to a wrong passphrase)
        1002 => (ResourceBusy, "refused by the application (check the stream id and the passphrase)"),
        1003 | 1005 => (ResourceBusy, "it is busy"),
        1007 => (ResourceBusy, "it is closing"),
        1008 => (PermissionDenied, "it wants a newer version of SRT"),
        1010 => (PermissionDenied, "wrong passphrase"),
        1011 => (PermissionDenied, "one side has a passphrase and the other has none"),
        1012 => (PermissionDenied, "it uses the buffer mode"),
        1013 => (PermissionDenied, "it uses another congestion control (file mode)"),
        1014 => (PermissionDenied, "it wants a packet filter"),
        1015 => (PermissionDenied, "it wants a connection group"),
        // The codes for access control follow HTTP.
        1400 | 2400 => (PermissionDenied, "the stream id is not understood"),
        1401 | 2401 => (PermissionDenied, "not authorised (stream id)"),
        1403 | 2403 => (PermissionDenied, "forbidden (stream id)"),
        1404 | 2404 => (PermissionDenied, "no such stream"),
        1409 | 2409 => (ResourceBusy, "the stream is in use"),
        _ => (ResourceBusy, "no reason that we know"),
    };
    io::Error::new(kind, format!("{name}: the peer refused the connection: {why} (code {code})"))
}

fn error(name: &str, what: &str, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("{name}: {what}: {e}"))
}

fn socket(name: &str, o: &SrtOptions, addr: &SocketAddr) -> io::Result<Socket> {
    let s = Socket::new(Domain::for_address(*addr), Type::DGRAM, Some(Protocol::UDP))
        .map_err(|e| error(name, "could not create a socket", e))?;
    // A burst must not get lost before it is read.
    let mut size = o.recv_buffer.unwrap_or(4 << 20);
    while s.set_recv_buffer_size(size).is_err() && size > 65_536 {
        size /= 2;
    }
    if let Some(n) = o.send_buffer {
        let _ = s.set_send_buffer_size(n);
    }
    if addr.is_ipv4() {
        if let Some(t) = o.tos {
            let _ = s.set_tos_v4(t);
        }
        if let Some(t) = o.ttl {
            let _ = s.set_ttl_v4(t);
        }
    }
    Ok(s)
}

fn random_u32() -> io::Result<u32> {
    random().map(u32::from_le_bytes)
}

pub fn establish(url: &str, o: &SrtOptions) -> io::Result<Option<Connected>> {
    let name = shown(url);
    let host = if o.host.is_empty() { "0.0.0.0" } else { &o.host };
    let mut all: Vec<SocketAddr> =
        (host, o.port).to_socket_addrs().map_err(|e| error(name, "could not resolve the host", e))?.collect();
    // IPv4 first: `localhost` means 127.0.0.1 to most peers
    all.sort_by_key(|a| !a.is_ipv4());
    let addr = *all.first().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{name}: no address")))?;
    match o.mode {
        Mode::Caller => call(name, o, addr),
        Mode::Listener => listen(name, o, addr),
    }
}

fn silent(e: &io::Error) -> bool {
    use io::ErrorKind::*;
    // (nobody listens there yet: the caller asks again until its time is over)
    matches!(e.kind(), WouldBlock | TimedOut | Interrupted | ConnectionReset | ConnectionRefused)
}

/// The handshake in a packet for `own_id`, or in a request for a connection (0).
fn incoming(b: &[u8]) -> Option<(Control<'_>, Handshake)> {
    match packet::parse(b)? {
        Packet::Control(c) if c.kind == control::HANDSHAKE => {
            let h = Handshake::read(c.body)?;
            Some((c, h))
        }
        _ => None,
    }
}

fn call(name: &str, o: &SrtOptions, addr: SocketAddr) -> io::Result<Option<Connected>> {
    let s = socket(name, o, &addr)?;
    s.connect(&addr.into()).map_err(|e| error(name, "could not set the peer", e))?;
    let s: UdpSocket = s.into();
    s.set_read_timeout(Some(Duration::from_millis(50)))?;
    let start = Instant::now();
    let own_id = random_u32()? >> 2 | 1;
    let isn = random_u32()? >> 1;
    let mut buf = [0u8; 2048];
    let mut unreachable = false;
    // One question until it is answered.
    let mut ask = |h: &Handshake, to: u32| -> io::Result<Option<(Handshake, Instant, u32)>> {
        let body = h.write(&addr);
        let mut next = Instant::now();
        loop {
            if interrupted() {
                return Ok(None);
            }
            if start.elapsed() >= o.connect_timeout {
                let why = if unreachable { "nobody listens there" } else { "no answer" };
                let text = format!("{name}: could not connect within {:?}: {why}", o.connect_timeout);
                return Err(io::Error::new(io::ErrorKind::TimedOut, text));
            }
            if Instant::now() >= next {
                let time = start.elapsed().as_micros() as u32;
                match s.send(&packet::control(control::HANDSHAKE, 0, 0, time, to, &body)) {
                    Err(e) if !silent(&e) => return Err(error(name, "could not send", e)),
                    _ => next = Instant::now() + REPEAT,
                }
            }
            let n = match s.recv(&mut buf) {
                Ok(n) => n,
                Err(e) if silent(&e) => {
                    unreachable |= e.kind() == io::ErrorKind::ConnectionRefused;
                    if e.kind() == io::ErrorKind::ConnectionRefused {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    continue;
                }
                Err(e) => return Err(error(name, "could not receive", e)),
            };
            let Some((c, answer)) = incoming(&buf[..n]).filter(|(c, _)| c.to == own_id) else { continue };
            if (1000..0xffff_0000).contains(&answer.kind) {
                return Err(refused(name, answer.kind));
            }
            if answer.kind == h.kind {
                return Ok(Some((answer, Instant::now(), c.time)));
            }
        }
    };

    let mut first = Handshake::new(INDUCTION, own_id, o);
    (first.version, first.extension, first.isn) = (4, 2, isn);
    let Some((induction, ..)) = ask(&first, 0)? else { return Ok(None) };
    if induction.version != 5 || induction.extension != MAGIC {
        let text = format!("{name}: the peer speaks an old version of SRT (before 1.3) or UDT, which is not supported");
        return Err(io::Error::new(io::ErrorKind::Unsupported, text));
    }

    let mut second = Handshake::new(CONCLUSION, own_id, o);
    (second.isn, second.cookie, second.extension) = (isn, induction.cookie, 1);
    second.extensions.push((extension::HSREQ, hello(o, o.rcv_latency, o.peer_latency)));
    let mut keys = None;
    if let Some(p) = &o.passphrase {
        let advertised = match induction.encryption {
            n @ 2..=4 => n as usize * 8,
            _ => 16,
        };
        let k = Keys::generate(o.key_len.unwrap_or(advertised))?;
        second.encryption = (k.key_len() / 8) as u16;
        second.extension |= 2;
        second.extensions.push((extension::KMREQ, k.message(p)));
        keys = Some(k);
    }
    if !o.stream_id.is_empty() {
        second.extension |= 4;
        second.extensions.push((extension::STREAM_ID, swap_words(o.stream_id.as_bytes())));
    }
    let Some((h, at, time)) = ask(&second, 0)? else { return Ok(None) };
    let Some(hello) = h.get(extension::HSRSP).and_then(Hello::read) else {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{name}: the peer's handshake is incomplete")));
    };
    if hello.version < o.min_version {
        return Err(refused(name, reject::VERSION));
    }
    if hello.flags & flag::STREAM != 0 {
        return Err(refused(name, reject::MESSAGEAPI));
    }
    let answer = h.get(extension::KMRSP);
    let trouble = match (keys.is_some(), answer) {
        (true, Some(a)) if a.len() > 4 => None,
        (true, Some(a)) if be32(a, 0) == KM_BADSECRET => Some(reject::BADSECRET),
        (true, _) => Some(reject::UNSECURE),
        (false, Some(a)) if !a.is_empty() => Some(reject::UNSECURE),
        (false, _) => None,
    };
    if let Some(code) = trouble {
        if o.enforced_encryption {
            // It believes to be connected.
            let time = start.elapsed().as_micros() as u32;
            let _ = s.send(&packet::control(control::SHUTDOWN, 0, 0, time, h.id, &[]));
            return Err(refused(name, code));
        }
        warning!("{name}: connected, but the peer cannot read what we send ({})", refused(name, code));
    }
    Ok(Some(Connected {
        socket: s,
        peer: addr,
        start,
        own_id,
        peer_id: h.id,
        send_isn: isn,
        receive_isn: h.isn,
        peer_time: (at, time),
        rcv_latency: o.rcv_latency.max(hello.send),
        peer_latency: o.peer_latency.max(hello.receive),
        keys,
        peer_window: h.window,
        peer_flags: hello.flags,
        answer: None,
    }))
}

/// What a listener makes of a caller's conclusion: its answer, or why not.
struct Terms {
    hello: Hello,
    rcv_latency: Duration,
    peer_latency: Duration,
    keys: Option<Keys>,
    extensions: Vec<(u16, Vec<u8>)>,
}

fn agree(name: &str, o: &SrtOptions, h: &Handshake) -> Result<Terms, u32> {
    let hello = h.get(extension::HSREQ).and_then(Hello::read).ok_or(reject::ROGUE)?;
    if hello.version < o.min_version.max(OLDEST) {
        return Err(reject::VERSION);
    }
    if hello.flags & flag::STREAM != 0 {
        return Err(reject::MESSAGEAPI);
    }
    if h.get(extension::CONGESTION).is_some_and(|b| !matches!(read_text(b).as_str(), "" | "live")) {
        return Err(reject::CONGESTION);
    }
    if h.get(extension::FILTER).is_some_and(|b| !read_text(b).is_empty()) {
        return Err(reject::FILTER);
    }
    if h.get(extension::GROUP).is_some() {
        return Err(reject::GROUP);
    }
    if h.get(extension::STREAM_ID).is_some() {
        // (a stream id can hold a password)
        verbose!("{name}: the caller sent a stream id, which a listener does not use");
    }
    let rcv_latency = o.rcv_latency.max(hello.send);
    let peer_latency = o.peer_latency.max(hello.receive);
    let mut keys = None;
    let mut km = None;
    match (h.get(extension::KMREQ), &o.passphrase) {
        (None, None) => {}
        (Some(m), Some(p)) => {
            let mut k = Keys::default();
            match k.read(m, p) {
                Ok(()) => (keys, km) = (Some(k), Some(m.to_vec())),
                Err(_) if o.enforced_encryption => return Err(reject::BADSECRET),
                Err(e) => {
                    let state = if e == KeyError::WrongPassphrase { KM_BADSECRET } else { KM_NOSECRET };
                    km = Some(state.to_be_bytes().to_vec());
                }
            }
        }
        _ if o.enforced_encryption => return Err(reject::UNSECURE),
        (Some(_), None) => km = Some(KM_NOSECRET.to_be_bytes().to_vec()),
        (None, Some(_)) => {}
    }
    let mut extensions = vec![(extension::HSRSP, self::hello(o, rcv_latency, peer_latency))];
    extensions.extend(km.map(|k| (extension::KMRSP, k)));
    Ok(Terms { hello, rcv_latency, peer_latency, keys, extensions })
}

fn listen(name: &str, o: &SrtOptions, addr: SocketAddr) -> io::Result<Option<Connected>> {
    let s = socket(name, o, &addr)?;
    s.bind(&addr.into()).map_err(|e| error(name, &format!("could not listen on {addr}"), e))?;
    let s: UdpSocket = s.into();
    s.set_read_timeout(Some(Duration::from_millis(100)))?;
    verbose!("{name}: waiting for a caller");
    let start = Instant::now();
    let own_id = random_u32()? >> 2 | 1;
    let secret = random::<20>()?;
    let mut buf = [0u8; 2048];
    loop {
        if interrupted() {
            return Ok(None);
        }
        if o.listen_timeout.is_some_and(|t| start.elapsed() >= t) {
            return Err(io::Error::new(io::ErrorKind::TimedOut, format!("{name}: nobody called in time")));
        }
        let (n, from) = match s.recv_from(&mut buf) {
            Ok(r) => r,
            Err(e) if silent(&e) => continue,
            Err(e) => return Err(error(name, "could not receive", e)),
        };
        let Some((c, h)) = incoming(&buf[..n]).filter(|(c, _)| c.to == 0 || c.to == own_id) else { continue };
        // The cookie proves that the caller gets what is sent to its address.
        let cookie = |minutes: u64| be32(&hmac(&secret, format!("{from} {minutes}").as_bytes()), 0);
        let minutes = start.elapsed().as_secs() / 60;
        let time = start.elapsed().as_micros() as u32;
        let caller = h.id;
        let send = |h: &Handshake| {
            let p = packet::control(control::HANDSHAKE, 0, 0, time, caller, &h.write(&from));
            s.send_to(&p, from).map(|_| p)
        };
        let mut reply = Handshake::new(h.kind, own_id, o);
        reply.isn = h.isn;
        if h.kind == INDUCTION {
            reply.cookie = cookie(minutes);
            reply.extension = MAGIC;
            reply.encryption = o.key_len.filter(|_| o.passphrase.is_some()).unwrap_or(0) as u16 / 8;
            let _ = send(&reply);
            continue;
        }
        let known = [minutes, minutes.saturating_sub(1)].into_iter().any(|m| cookie(m) == h.cookie);
        if h.kind != CONCLUSION || !known {
            continue;
        }
        let terms = if h.version == 5 { agree(name, o, &h) } else { Err(reject::VERSION) };
        let terms = match terms {
            Ok(t) => t,
            Err(code) => {
                warning!("{name}: turned down a caller from {from}: {}", refused(name, code));
                reply.kind = code;
                let _ = send(&reply);
                continue;
            }
        };
        reply.encryption = h.encryption;
        reply.extension = if terms.extensions.len() > 1 { 3 } else { 1 };
        reply.extensions = terms.extensions;
        let answer = send(&reply).map_err(|e| error(name, "could not answer", e))?;
        s.connect(from).map_err(|e| error(name, "could not set the peer", e))?;
        return Ok(Some(Connected {
            peer: from,
            start,
            own_id,
            peer_id: h.id,
            send_isn: h.isn,
            receive_isn: h.isn,
            peer_time: (Instant::now(), c.time),
            rcv_latency: terms.rcv_latency,
            peer_latency: terms.peer_latency,
            keys: terms.keys,
            peer_window: h.window,
            peer_flags: terms.hello.flags,
            answer: Some(answer),
            socket: s,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::Options;

    fn options(query: &str) -> SrtOptions {
        SrtOptions::parse(&format!("srt://127.0.0.1:9?{query}"), &Options::new()).unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn handshakes_there_and_back() {
        let mut h = Handshake::new(CONCLUSION, 77, &options(""));
        (h.isn, h.cookie, h.extension) = (5, 6, 5);
        h.extensions.push((extension::HSREQ, hello(&options(""), Duration::from_millis(120), Duration::ZERO)));
        h.extensions.push((extension::STREAM_ID, swap_words(b"live/x")));
        let b = h.write(&"10.0.0.1:5".parse().unwrap());
        assert_eq!(b.len(), 48 + 4 + 12 + 4 + 8);
        // the example of the specification: words the other way round
        assert_eq!(&b[b.len() - 8..], b"evil\0\0x/");
        assert_eq!(Handshake::read(&b).as_ref(), Some(&h));
        assert_eq!(read_text(h.get(extension::STREAM_ID).unwrap()), "live/x");
        for cut in [0, 47, b.len() - 1] {
            assert_eq!(Handshake::read(&b[..cut]), None);
        }
    }

    /// Nothing that arrives may stop the program.
    #[test]
    fn damaged_handshakes() {
        let o = options("passphrase=0123456789");
        let mut h = Handshake::new(CONCLUSION, 77, &o);
        h.extensions.push((extension::HSREQ, hello(&o, o.rcv_latency, o.peer_latency)));
        h.extensions.push((extension::KMREQ, Keys::generate(16).unwrap().message("0123456789")));
        h.extensions.push((extension::STREAM_ID, swap_words(b"live/x")));
        let good = packet::control(control::HANDSHAKE, 0, 0, 0, 0, &h.write(&"10.0.0.1:5".parse().unwrap()));
        let mut x = 1u32;
        let mut random = |n: usize| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as usize % n
        };
        for _ in 0..20_000 {
            let mut b = good[..good.len() - random(3) * random(good.len() / 3)].to_vec();
            for _ in 0..1 + random(4) {
                let at = random(b.len());
                b[at] = random(256) as u8;
            }
            if let Some((_, h)) = incoming(&b) {
                // (making a key from a passphrase takes long)
                if h.get(extension::KMREQ)
                    .is_none_or(|m| m.len() < 16 || m[8..14] != [2, 0, 2, 0, 0, 0] || random(50) == 0)
                {
                    let _ = agree("", &o, &h);
                }
            }
            let _ = packet::parse(&b[random(b.len())..]);
            packet::read_losses(&b);
        }
    }

    #[test]
    fn terms_of_a_listener() {
        let ask = |caller: &str, change: &dyn Fn(&mut Handshake)| {
            let o = options(caller);
            let mut h = Handshake::new(CONCLUSION, 1, &o);
            h.extensions.push((extension::HSREQ, hello(&o, o.rcv_latency, o.peer_latency)));
            if let Some(p) = &o.passphrase {
                h.extensions.push((extension::KMREQ, Keys::generate(16).unwrap().message(p)));
            }
            change(&mut h);
            h
        };
        let plain = |_: &mut Handshake| {};
        let t = agree("", &options("latency=300000"), &ask("rcvlatency=50000&peerlatency=400000", &plain));
        let t = t.unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((t.rcv_latency.as_millis(), t.peer_latency.as_millis()), (400, 300));
        assert!(t.keys.is_none() && t.extensions.len() == 1);

        let code = |listener: &str, h: Handshake| agree("", &options(listener), &h).err();
        let (a, b) = ("passphrase=0123456789", "passphrase=9876543210");
        assert_eq!(code(a, ask(a, &plain)), None);
        assert_eq!(code(a, ask(b, &plain)), Some(reject::BADSECRET));
        assert_eq!(code(a, ask("", &plain)), Some(reject::UNSECURE));
        assert_eq!(code("", ask(a, &plain)), Some(reject::UNSECURE));
        assert_eq!(code("enforced_encryption=0", ask(a, &plain)), None);
        assert_eq!(code("minversion=0x020000", ask("", &plain)), Some(reject::VERSION));
        for (kind, text, want) in [
            (extension::CONGESTION, "file", Some(reject::CONGESTION)),
            (extension::CONGESTION, "live", None),
            (extension::FILTER, "fec,cols:10", Some(reject::FILTER)),
            (extension::GROUP, "12345678", Some(reject::GROUP)),
        ] {
            let h = ask("", &|h| h.extensions.push((kind, swap_words(text.as_bytes()))));
            assert_eq!(code("", h), want, "{text}");
        }
        assert_eq!(code("", ask("", &|h| h.extensions.clear())), Some(reject::ROGUE));
    }
}
