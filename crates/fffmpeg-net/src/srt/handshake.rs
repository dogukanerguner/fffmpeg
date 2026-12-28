//! Making a connection as a caller, as a listener or by rendezvous (draft-sharabayko-srt-01,
//! sections 3.2.1 and 4.3).
use super::crypto::{hmac, random, KeyError, Keys};
use super::options::{shown, Crypto, Mode, SrtOptions};
use super::packet::{self, be32, control, Control, Packet};
use crate::log::{verbose, warning};
use fffmpeg_core::io::interrupted;
use socket2::{Domain, Protocol, Socket, Type};
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::time::{Duration, Instant};

/// What we say we are: the features of this version without the optional ones. (libsrt 1.5.4
/// cannot read the AES-GCM packets of a peer that claims to be older.)
const VERSION: u32 = 0x01_05_04;
/// Older peers shake hands in another way.
const OLDEST: u32 = 0x01_03_00;
const MAGIC: u16 = 0x4a17;
const INDUCTION: u32 = 1;
pub const CONCLUSION: u32 = 0xffff_ffff;
const WAVEAHAND: u32 = 0;
const AGREEMENT: u32 = 0xffff_fffe;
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
    pub const BACKLOG: u32 = 1005;
    pub const VERSION: u32 = 1008;
    pub const BADSECRET: u32 = 1010;
    pub const UNSECURE: u32 = 1011;
    pub const MESSAGEAPI: u32 = 1012;
    pub const CONGESTION: u32 = 1013;
    pub const FILTER: u32 = 1014;
    pub const GROUP: u32 = 1015;
    pub const CRYPTO: u32 = 1017;
}

/// Instead of the keys, a KMRSP can hold one word that says what is wrong.
const KM_NOSECRET: u32 = 3;
const KM_BADSECRET: u32 = 4;
const KM_BADCRYPTO: u32 = 5;

/// Kind and contents.
type Extensions = Vec<(u16, Vec<u8>)>;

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
    extensions: Extensions,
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
    (0..text.len().next_multiple_of(4)).map(|i| text.get(i ^ 3).copied().unwrap_or(0)).collect()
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
    pub peer: SocketAddr,
    /// `None`: the socket is connected to the peer.
    pub to: Option<SocketAddr>,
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
    /// The last word of the handshake, for a peer that asks again.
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
        1017 => (PermissionDenied, "the two sides want different ciphers (cryptomode)"),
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

/// The first connection, the socket, and what takes more callers.
type Established = (Connected, UdpSocket, Option<Listener>);

/// `None`: the program was asked to stop.
pub fn establish(url: &str, o: &SrtOptions) -> io::Result<Option<Established>> {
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
        Mode::Rendezvous => meet(name, o, addr),
    }
}

fn silent(e: &io::Error) -> bool {
    use io::ErrorKind::*;
    // (nobody listens there yet: the caller asks again until its time is over)
    matches!(e.kind(), WouldBlock | TimedOut | Interrupted | ConnectionReset | ConnectionRefused)
        // Windows' other word for a timeout, after a packet that found nobody ("I/O pending")
        || cfg!(windows) && e.raw_os_error() == Some(997)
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

/// The extensions of a request, and the keys in them if there is a passphrase.
fn request(o: &SrtOptions, advertised: u16) -> io::Result<(Extensions, Option<Keys>)> {
    let mut extensions = vec![(extension::HSREQ, hello(o, o.rcv_latency, o.peer_latency))];
    let Some(p) = &o.passphrase else { return Ok((extensions, None)) };
    let advertised = match advertised {
        n @ 2..=4 => n as usize * 8,
        _ => 16,
    };
    let k = Keys::generate(o.key_len.unwrap_or(advertised), o.crypto == Some(Crypto::Gcm))?;
    extensions.push((extension::KMREQ, k.message(p)));
    Ok((extensions, Some(k)))
}

/// Look at the answer to our request (HSRSP, KMRSP). An error is final.
fn accept(name: &str, o: &SrtOptions, h: &Handshake, encrypted: bool) -> io::Result<Hello> {
    let Some(hello) = h.get(extension::HSRSP).and_then(Hello::read) else {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{name}: the peer's handshake is incomplete")));
    };
    if hello.version < o.min_version {
        return Err(refused(name, reject::VERSION));
    }
    if hello.flags & flag::STREAM != 0 {
        return Err(refused(name, reject::MESSAGEAPI));
    }
    let trouble = match (encrypted, h.get(extension::KMRSP)) {
        (true, Some(a)) if a.len() > 4 => None,
        (true, Some(a)) if be32(a, 0) == KM_BADSECRET => Some(reject::BADSECRET),
        (true, Some(a)) if be32(a, 0) == KM_BADCRYPTO => Some(reject::CRYPTO),
        (true, _) => Some(reject::UNSECURE),
        (false, Some(a)) if !a.is_empty() => Some(reject::UNSECURE),
        (false, _) => None,
    };
    if let Some(code) = trouble {
        if o.enforced_encryption {
            return Err(refused(name, code));
        }
        warning!("{name}: connected, but the peer cannot read what we send ({})", refused(name, code));
    }
    Ok(hello)
}

fn too_late(name: &str, limit: Duration, unreachable: bool) -> io::Error {
    let why = if unreachable { "nobody listens there" } else { "no answer" };
    io::Error::new(io::ErrorKind::TimedOut, format!("{name}: could not connect within {limit:?}: {why}"))
}

fn too_old(name: &str) -> io::Error {
    let text = format!("{name}: the peer speaks an old version of SRT (before 1.3) or UDT, which is not supported");
    io::Error::new(io::ErrorKind::Unsupported, text)
}

fn call(name: &str, o: &SrtOptions, addr: SocketAddr) -> io::Result<Option<Established>> {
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
                return Err(too_late(name, o.connect_timeout, unreachable));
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
        return Err(too_old(name));
    }

    let mut second = Handshake::new(CONCLUSION, own_id, o);
    (second.isn, second.cookie, second.extension) = (isn, induction.cookie, 1);
    let keys;
    (second.extensions, keys) = request(o, induction.encryption)?;
    if let Some(k) = &keys {
        second.encryption = (k.key_len() / 8) as u16;
        second.extension |= 2;
    }
    if !o.stream_id.is_empty() {
        second.extension |= 4;
        second.extensions.push((extension::STREAM_ID, swap_words(o.stream_id.as_bytes())));
    }
    let Some((h, at, time)) = ask(&second, 0)? else { return Ok(None) };
    let hello = accept(name, o, &h, keys.is_some()).inspect_err(|_| {
        // It believes to be connected.
        let time = start.elapsed().as_micros() as u32;
        let _ = s.send(&packet::control(control::SHUTDOWN, 0, 0, time, h.id, &[]));
    })?;
    let c = Connected {
        peer: addr,
        to: None,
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
    };
    Ok(Some((c, s, None)))
}

/// What a listener makes of a caller's conclusion: its answer, or why not.
struct Terms {
    hello: Hello,
    rcv_latency: Duration,
    peer_latency: Duration,
    keys: Option<Keys>,
    extensions: Extensions,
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
                Ok(()) if o.crypto.is_some_and(|c| (c == Crypto::Gcm) != k.gcm) => return Err(reject::CRYPTO),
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

/// The end that waits. It keeps nothing about callers it has not accepted.
pub struct Listener {
    name: String,
    options: SrtOptions,
    start: Instant,
    id: u32,
    secret: [u8; 20],
}

impl Listener {
    fn new(name: &str, o: &SrtOptions) -> io::Result<Listener> {
        let id = random_u32()? >> 2 | 1;
        Ok(Listener { name: name.into(), options: o.clone(), start: Instant::now(), id, secret: random()? })
    }

    /// Look at a datagram that belongs to no connection and answer it. Returns a new
    /// connection, unless there is no room (`full`).
    pub fn hear(&self, s: &UdpSocket, b: &[u8], from: SocketAddr, full: bool) -> io::Result<Option<Connected>> {
        let (name, o) = (&self.name[..], &self.options);
        let Some((c, h)) = incoming(b).filter(|(c, _)| c.to == 0 || c.to == self.id) else { return Ok(None) };
        // The cookie proves that the caller gets what is sent to its address.
        let cookie = |minutes: u64| be32(&hmac(&self.secret, format!("{from} {minutes}").as_bytes()), 0);
        let minutes = self.start.elapsed().as_secs() / 60;
        let send = |h_: &Handshake, start: Instant| {
            let time = start.elapsed().as_micros() as u32;
            let p = packet::control(control::HANDSHAKE, 0, 0, time, h.id, &h_.write(&from));
            s.send_to(&p, from).map(|_| p)
        };
        let mut reply = Handshake::new(h.kind, self.id, o);
        reply.isn = h.isn;
        if h.kind == INDUCTION {
            reply.cookie = cookie(minutes);
            reply.extension = MAGIC;
            reply.encryption = o.key_len.filter(|_| o.passphrase.is_some()).unwrap_or(0) as u16 / 8;
            let _ = send(&reply, self.start);
            return Ok(None);
        }
        let known = [minutes, minutes.saturating_sub(1)].into_iter().any(|m| cookie(m) == h.cookie);
        if h.kind != CONCLUSION || !known {
            return Ok(None);
        }
        let terms = match h.version {
            _ if full => Err(reject::BACKLOG),
            5 => agree(name, o, &h),
            _ => Err(reject::VERSION),
        };
        let terms = match terms {
            Ok(t) => t,
            Err(code) => {
                warning!("{name}: turned down a caller from {from}: {}", refused(name, code));
                reply.kind = code;
                let _ = send(&reply, self.start);
                return Ok(None);
            }
        };
        let (start, own_id) = (Instant::now(), random_u32()? >> 2 | 1);
        reply.id = own_id;
        reply.encryption = h.encryption;
        reply.extension = if terms.extensions.len() > 1 { 3 } else { 1 };
        reply.extensions = terms.extensions;
        let answer = send(&reply, start).map_err(|e| error(name, "could not answer", e))?;
        Ok(Some(Connected {
            peer: from,
            to: Some(from),
            start,
            own_id,
            peer_id: h.id,
            send_isn: h.isn,
            receive_isn: h.isn,
            peer_time: (start, c.time),
            rcv_latency: terms.rcv_latency,
            peer_latency: terms.peer_latency,
            keys: terms.keys,
            peer_window: h.window,
            peer_flags: terms.hello.flags,
            answer: Some(answer),
        }))
    }
}

fn listen(name: &str, o: &SrtOptions, addr: SocketAddr) -> io::Result<Option<Established>> {
    let s = socket(name, o, &addr)?;
    if let (true, Some(only)) = (addr.is_ipv6(), o.ipv6_only) {
        s.set_only_v6(only).map_err(|e| error(name, "ipv6only", e))?;
    }
    s.bind(&addr.into()).map_err(|e| error(name, &format!("could not listen on {addr}"), e))?;
    let s: UdpSocket = s.into();
    s.set_read_timeout(Some(Duration::from_millis(100)))?;
    verbose!("{name}: waiting for a caller");
    let door = Listener::new(name, o)?;
    let mut buf = [0u8; 2048];
    loop {
        if interrupted() {
            return Ok(None);
        }
        if o.listen_timeout.is_some_and(|t| door.start.elapsed() >= t) {
            return Err(io::Error::new(io::ErrorKind::TimedOut, format!("{name}: nobody called in time")));
        }
        let (n, from) = match s.recv_from(&mut buf) {
            Ok(r) => r,
            Err(e) if silent(&e) => continue,
            Err(e) => return Err(error(name, "could not receive", e)),
        };
        let Some(mut c) = door.hear(&s, &buf[..n], from, false)? else { continue };
        if o.max_callers > 1 {
            return Ok(Some((c, s, Some(door))));
        }
        s.connect(from).map_err(|e| error(name, "could not set the peer", e))?;
        c.to = None;
        return Ok(Some((c, s, None)));
    }
}

/// A rendezvous: both ends call each other, from the port that the other one calls. The
/// greater of two random numbers decides who makes the request and who answers it.
fn meet(name: &str, o: &SrtOptions, addr: SocketAddr) -> io::Result<Option<Established>> {
    let any = if addr.is_ipv4() { Ipv4Addr::UNSPECIFIED.into() } else { Ipv6Addr::UNSPECIFIED.into() };
    let local = SocketAddr::new(o.local_addr.unwrap_or(any), o.local_port.unwrap_or(addr.port()));
    let s = socket(name, o, &addr)?;
    s.bind(&local.into()).map_err(|e| error(name, &format!("could not use {local}"), e))?;
    s.connect(&addr.into()).map_err(|e| error(name, "could not set the peer", e))?;
    let s: UdpSocket = s.into();
    s.set_read_timeout(Some(Duration::from_millis(20)))?;
    if !o.stream_id.is_empty() {
        warning!("{name}: a rendezvous has no stream id, it is not sent");
    }
    let (start, limit) = (Instant::now(), o.connect_timeout * 10);
    let (own_id, isn, cookie) = (random_u32()? >> 2 | 1, random_u32()? >> 1, random_u32()?);
    let send = |h: &Handshake, to: u32| -> io::Result<Vec<u8>> {
        let time = start.elapsed().as_micros() as u32;
        let p = packet::control(control::HANDSHAKE, 0, 0, time, to, &h.write(&addr));
        match s.send(&p) {
            Err(e) if !silent(&e) => Err(error(name, "could not send", e)),
            _ => Ok(p),
        }
    };
    let mut ours = Handshake::new(WAVEAHAND, own_id, o);
    (ours.isn, ours.cookie) = (isn, cookie);
    ours.encryption = o.key_len.filter(|_| o.passphrase.is_some()).unwrap_or(0) as u16 / 8;
    // Once the peer is known: its id, and whether we make the request.
    let mut peer: Option<(u32, bool)> = None;
    let mut keys = None;
    // What we have agreed to, until the peer shows that it knows.
    let mut agreed: Option<(Connected, Vec<u8>)> = None;
    let mut next = start;
    let mut buf = [0u8; 2048];
    loop {
        if interrupted() {
            return Ok(None);
        }
        let now = Instant::now();
        if now.saturating_duration_since(start) >= limit {
            return Err(too_late(name, limit, false));
        }
        if now >= next {
            let p = send(&ours, peer.map_or(0, |p| p.0))?;
            if let Some((_, answer)) = &mut agreed {
                *answer = p;
            }
            next = now + REPEAT;
        }
        let n = match s.recv(&mut buf) {
            Ok(n) => n,
            Err(e) if silent(&e) => continue,
            Err(e) => return Err(error(name, "could not receive", e)),
        };
        let Some((c, h)) = incoming(&buf[..n]) else {
            // Anything else for us comes from a peer that is connected.
            match agreed.take() {
                Some((mut c, answer)) if be32(&buf[..n], 12) == own_id => {
                    c.answer = Some(answer);
                    return Ok(Some((c, s, None)));
                }
                a => agreed = a,
            }
            continue;
        };
        let at = Instant::now();
        if (1000..0xffff_0000).contains(&h.kind) {
            return Err(refused(name, h.kind));
        }
        if h.version != 5 {
            return Err(too_old(name));
        }
        // (our own words come back: the address is our own)
        if h.cookie == cookie && h.kind != AGREEMENT {
            continue;
        }
        let (_, asks) = match peer {
            Some(p) if p.0 == h.id => p,
            // It may have been started again.
            _ if h.kind == AGREEMENT => continue,
            _ => {
                let asks = cookie.wrapping_sub(h.cookie) >> 31 == 0;
                (agreed, keys, ours.extension) = (None, None, 0);
                ours.extensions.clear();
                if asks {
                    (ours.extensions, keys) = request(o, h.encryption)?;
                    ours.extension = ours.extensions.len() as u16 * 2 - 1;
                    ours.encryption = keys.as_ref().map_or(0, |k: &Keys| k.key_len() as u16 / 8);
                }
                ours.kind = CONCLUSION;
                *peer.insert((h.id, asks))
            }
        };
        let connected = |rcv_latency, peer_latency, keys, peer_flags| Connected {
            peer: addr,
            to: None,
            start,
            own_id,
            peer_id: h.id,
            send_isn: isn,
            receive_isn: h.isn,
            peer_time: (at, c.time),
            rcv_latency,
            peer_latency,
            keys,
            peer_window: h.window,
            peer_flags,
            answer: None,
        };
        match h.kind {
            CONCLUSION if asks && h.get(extension::HSRSP).is_some() => {
                let hello = accept(name, o, &h, keys.is_some()).inspect_err(|_| {
                    let time = start.elapsed().as_micros() as u32;
                    let _ = s.send(&packet::control(control::SHUTDOWN, 0, 0, time, h.id, &[]));
                })?;
                ours.kind = AGREEMENT;
                (ours.extension, ours.extensions) = (0, Vec::new());
                let answer = send(&ours, h.id)?;
                let latency = (o.rcv_latency.max(hello.send), o.peer_latency.max(hello.receive));
                let c = connected(latency.0, latency.1, keys, hello.flags);
                return Ok(Some((Connected { answer: Some(answer), ..c }, s, None)));
            }
            CONCLUSION if !asks && agreed.is_none() && h.get(extension::HSREQ).is_some() => {
                let terms = match agree(name, o, &h) {
                    Ok(t) => t,
                    Err(code) => {
                        ours.kind = code;
                        send(&ours, h.id)?;
                        return Err(refused(name, code));
                    }
                };
                ours.encryption = h.encryption;
                ours.extension = if terms.extensions.len() > 1 { 3 } else { 1 };
                ours.extensions = terms.extensions;
                let c = connected(terms.rcv_latency, terms.peer_latency, terms.keys, terms.hello.flags);
                agreed = Some((c, Vec::new()));
            }
            AGREEMENT => {
                if let Some((c, answer)) = agreed {
                    return Ok(Some((Connected { answer: Some(answer), ..c }, s, None)));
                }
                continue;
            }
            _ => {}
        }
        // Answer at once, but not faster and faster.
        next = next.min(at + Duration::from_millis(5));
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
        h.extensions.push((extension::KMREQ, Keys::generate(16, false).unwrap().message("0123456789")));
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
                h.extensions.push((extension::KMREQ, Keys::generate(16, false).unwrap().message(p)));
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
        let gcm = "passphrase=0123456789&cryptomode=gcm";
        let gcm_ask = |h: &mut Handshake| {
            h.extensions[1].1 = Keys::generate(16, true).unwrap().message("0123456789");
        };
        assert_eq!(code(gcm, ask(a, &plain)), Some(reject::CRYPTO));
        assert_eq!(code("passphrase=0123456789&cryptomode=ctr", ask(a, &gcm_ask)), Some(reject::CRYPTO));
        assert_eq!((code(gcm, ask(a, &gcm_ask)), code(a, ask(a, &gcm_ask))), (None, None));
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
