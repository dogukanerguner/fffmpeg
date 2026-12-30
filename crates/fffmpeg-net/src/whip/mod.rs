//! `-f whip`: a live stream to a WebRTC server, with less than a second to its viewers
//! (WHIP, RFC 9725). H.264 without B pictures and Opus.
//!
//! | option | meaning |
//! |---|---|
//! | `authorization` | the token of the server (`Authorization: Bearer ...`) |
//! | `handshake_timeout` | milliseconds until the media must flow after the server's answer, default 10000 |
//! | `pkt_size` | largest packet, default 1200 |
//! | `rtp_history` | so many packets of each stream can be sent again, 64 to 2048, default 512 |
//! | `whip_flags` | `dtls_active`: begin the handshake ourselves, whatever the server says; `dtls_actpass`: the server chooses. Otherwise the first, and the second if the server refuses. `rtx`: send lost packets again in a stream of their own (RFC 4588) |
//! | `cert_file`, `key_file` | the certificate for DTLS (PEM, P-256), default: a new one each time |
//! | `ts_buffer_size` | of the socket, in bytes |
//! | `ice_server` | TURN servers, separated by spaces, for networks that let no UDP through to the server: `turn:user:password@host:port`, with `?transport=tcp` by TCP, `turns:` by TLS. Those that the server names (`Link`) are used without it |
//! | `ice_transport_policy` | `all`, or `relay`: only through a TURN server |
//!
//! and those of `https://` (`headers`, `tls_verify`, `ca_file`, `timeout`, ...).
//!
//! One UDP port does everything. ICE is the part of a caller who talks to a server that is
//! reachable: no STUN servers, and TURN servers (RFC 8656) only where they are named. When the server loses something (NACK) it is
//! sent again; when it wants a key picture (PLI) the encoder makes one, and with `-c copy`
//! the next one has to do.
mod cert;
mod crypto;
mod fit;
mod ice;
mod offer;
mod play;
mod rate;
mod receive;
mod session;
pub(crate) mod srtp;
mod through;
mod turn;

pub use play::demuxer;

use crate::http::HttpClient;
use crate::log::{verbose, warning};
use crate::rtsp::pack::Packer;
use crate::rtsp::send::{Clock, Flags, Sending};
use crate::url;
use fffmpeg_core::{
    force_key, rate_wish, redact, CodecId, Error, Metadata, Muxer, Options, Output, Packet, Rational, Result, Stream,
};
use ice::{Login, Out};
use session::{Ends, Extras, Session, EXTRAS};
use std::io::{self, Read};
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use through::Through;
use turn::Place;

/// How long the thread sleeps on the socket at most, and so how late a timer may be.
const TICK: Duration = Duration::from_millis(10);
/// At the end, for what is still missing at the server.
const LINGER: Duration = Duration::from_millis(200);
/// So many packets go out at once, then there is a pause of a millisecond.
const BURST: usize = 16;
const AUDIO: u8 = 111;
const VIDEO: u8 = 106;
const AGAIN: u8 = 107;

struct Settings {
    limit: Duration,
    size: usize,
    history: usize,
    /// Whether we begin the handshake; `None`: if the server lets us.
    active: Option<bool>,
    /// Offer a stream of its own for what is sent again. MediaMTX (pion) passes on fewer pictures
    /// with it (10 % lost at 4 Mbit/s: 62 % of them, not 75), so that it has to be asked for.
    rtx: bool,
    buffer: usize,
    certificate: Option<dimpl::DtlsCertificate>,
    /// RTP time of time 0.
    base: Option<u32>,
    servers: Vec<Place>,
    /// Only through them.
    relay: bool,
}

impl Settings {
    fn parse(options: &Options) -> Result<Settings> {
        let number = |key: &str, default: usize, least: usize, most: usize| -> Result<usize> {
            let Some(v) = options.get(key) else { return Ok(default) };
            let n = v.trim().parse().ok().filter(|n| (least..=most).contains(n));
            n.ok_or_else(|| Error::arg(format!("whip: invalid value '{v}' for option '{key}' ({least} to {most})")))
        };
        let (mut active, mut rtx) = (None, false);
        for f in options.get("whip_flags").unwrap_or("").split(['+', '|']).filter(|f| !f.is_empty() && *f != "0") {
            match f {
                "dtls_active" => active = Some(true),
                "dtls_actpass" => active = Some(false),
                "rtx" => rtx = true,
                other => return Err(Error::Unsupported(format!("whip: the flag '{other}' of -whip_flags"))),
            }
        }
        let certificate = match (options.get("cert_file"), options.get("key_file")) {
            (None, None) => None,
            (Some(c), Some(k)) => {
                let certificate = crate::tls::certificates(c)?.swap_remove(0).to_vec();
                let private_key = crate::tls::private_key(k)?.secret_der().to_vec();
                if cert::key_pair(&private_key).is_none() || cert::public_key(&certificate).is_none() {
                    return Err(Error::arg("whip: -cert_file and -key_file must be for the curve P-256 (PKCS#8)"));
                }
                Some(dimpl::DtlsCertificate { certificate, private_key })
            }
            _ => return Err(Error::arg("whip: -cert_file and -key_file belong together")),
        };
        let mut servers = Vec::new();
        for s in options.get("ice_server").unwrap_or("").split_whitespace() {
            // (without the value, which has a password in it)
            let bad = || Error::arg("whip: -ice_server must be like turn:user:password@host:3478?transport=udp");
            servers.push(Place::parse(s).ok_or_else(bad)?);
        }
        servers.iter().filter(|s| !s.password.is_empty()).for_each(|s| redact::secret(&s.password));
        let relay = match options.get("ice_transport_policy") {
            None | Some("all") => false,
            Some("relay") => true,
            Some(_) => return Err(Error::arg("whip: -ice_transport_policy is all or relay")),
        };
        Ok(Settings {
            servers,
            relay,
            limit: Duration::from_millis(number("handshake_timeout", 10_000, 1, 3_600_000)? as u64),
            size: number("pkt_size", 1200, 200, 65_000)?,
            history: number("rtp_history", 512, 64, 2048)?,
            active,
            rtx,
            buffer: number("ts_buffer_size", 1 << 20, 0, 1 << 30)?.max(65_536),
            certificate,
            base: Flags::parse(options)?.base,
        })
    }
}

/// One socket for both families where the system allows it.
struct Port {
    socket: UdpSocket,
    six: bool,
}

impl Port {
    fn open(buffer: usize) -> io::Result<Port> {
        use socket2::{Domain, Protocol, SockAddr, Socket, Type};
        let six = || -> io::Result<UdpSocket> {
            let s = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP))?;
            s.set_only_v6(false)?;
            s.bind(&SockAddr::from(SocketAddr::from((Ipv6Addr::UNSPECIFIED, 0))))?;
            Ok(s.into())
        };
        let (socket, six) = match six() {
            Ok(s) => (s, true),
            Err(_) => (UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?, false),
        };
        // On Windows a socket must not be used any more after a call on it has timed out.
        if cfg!(windows) {
            socket.set_nonblocking(true)?;
        } else {
            socket.set_read_timeout(Some(TICK))?;
        }
        let (r, mut size) = (socket2::SockRef::from(&socket), buffer);
        while r.set_send_buffer_size(size).is_err() && size > 65_536 {
            size /= 2;
        }
        Ok(Port { socket, six })
    }

    fn send(&self, all: &[(SocketAddr, Vec<u8>)]) {
        for (i, (to, data)) in all.iter().enumerate() {
            // A key picture is a burst that not every buffer on the way has room for.
            if i > 0 && i % BURST == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            let to = match (to, self.six) {
                (SocketAddr::V4(a), true) => SocketAddr::from((a.ip().to_ipv6_mapped(), a.port())),
                _ => *to,
            };
            // What does not go out is lost like what is lost on the way: the server asks for
            // it again, and if nothing arrives any more, the checks notice it.
            for _ in 0..5 {
                match self.socket.send_to(data, to) {
                    // (macOS: the queue of the interface is full; Windows: the buffer is)
                    Err(e)
                        if e.raw_os_error() == Some(55) && cfg!(target_vendor = "apple")
                            || e.kind() == io::ErrorKind::WouldBlock =>
                    {
                        std::thread::sleep(Duration::from_millis(1))
                    }
                    _ => break,
                }
            }
        }
    }

    fn receive(&self, buf: &mut [u8]) -> Option<(usize, SocketAddr)> {
        match self.socket.recv_from(buf) {
            Ok((n, a)) => Some((n, SocketAddr::new(a.ip().to_canonical(), a.port()))),
            Err(e) => {
                // (on Windows also that somebody could not be reached)
                let waited = matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) && !cfg!(windows);
                if !waited && e.kind() != io::ErrorKind::Interrupted {
                    std::thread::sleep(Duration::from_millis(1));
                }
                None
            }
        }
    }
}

struct Shared {
    port: Port,
    through: Vec<Arc<Through>>,
    /// Only through them.
    relay: bool,
    session: Mutex<Session>,
    changed: Condvar,
    /// The handshake is over, and our last message of it is on its way.
    open: AtomicBool,
    stop: AtomicBool,
}

impl Shared {
    fn session(&self) -> MutexGuard<'_, Session> {
        self.session.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn send(&self, all: &[(SocketAddr, Vec<u8>)]) {
        if self.through.is_empty() {
            return self.port.send(all);
        }
        for one in all {
            if !self.through.iter().any(|t| t.send(&self.port, one.0, &one.1)) {
                self.port.send(std::slice::from_ref(one));
            }
        }
    }

    /// The thread that listens.
    fn listen(&self) {
        let mut buf = vec![0; 65_536];
        let mut out = Out::new();
        while !self.stop.load(Ordering::Relaxed) {
            let mut got = self.port.receive(&mut buf).map(|(n, from)| (from, &buf[..n]));
            if let Some((from, data)) = got {
                let now = Instant::now();
                got = match self.through.iter().find_map(|t| t.input(from, data, now)) {
                    Some(inner) => inner,
                    None => got.filter(|_| !self.relay),
                };
            }
            for t in &self.through {
                t.poll(&self.port, Instant::now(), |from, data| {
                    self.session().input(from, data, Instant::now(), &mut out);
                });
            }
            let mut s = self.session();
            match got {
                Some((from, data)) => s.input(from, data, Instant::now(), &mut out),
                None => s.poll(Instant::now(), &mut out),
            }
            let (ready, over) = (s.is_ready(), s.failure().is_some());
            drop(s);
            self.send(&out);
            out.clear();
            // Not before that: media that overtake our last message find a server without keys.
            // (with the lock, or whoever is about to wait does not hear it)
            if ready && !self.open.load(Ordering::Relaxed) || over {
                let _s = self.session();
                self.open.store(ready, Ordering::Relaxed);
                self.changed.notify_all();
            }
        }
    }
}

struct Connection {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    client: HttpClient,
    /// What the server calls this session, and the host that knows our token.
    resource: Option<String>,
    origin: String,
}

impl Connection {
    fn end(&mut self) {
        if self.thread.is_some() && self.shared.session().failure().is_none() {
            std::thread::sleep(LINGER);
        }
        if let Some(r) = self.resource.take() {
            if let Err(e) = self.client.request(&r, &self.origin, "DELETE", &[], None) {
                verbose!("whip: could not end the session: {e}");
            }
        }
        let mut out = Out::new();
        let resent = {
            let mut s = self.shared.session();
            s.close(&mut out);
            s.resent
        };
        self.shared.send(&out);
        self.shared.through.iter().for_each(|t| t.close(&self.shared.port));
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
            verbose!("whip: {resent} packets were sent again");
        }
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.end();
    }
}

struct Whip {
    url: String,
    options: Options,
    settings: Settings,
    connection: Option<Connection>,
    tracks: Vec<Sending>,
    clock: Clock,
    wanted: Arc<AtomicBool>,
    wish: Arc<rate_wish::Shared>,
    video: Option<usize>,
    last: Option<i64>,
    /// The next packet does not go out before.
    due: Option<Instant>,
}

/// The options for HTTP: with the token, if there is one.
fn login(url: &str, options: &Options) -> Result<Options> {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return Err(Error::arg("whip: the URL of the server begins with https:// or http://"));
    }
    // Some servers have the key in the URL. Whatever looks like one is not shown.
    url.split(['/', '?', '&', '=']).skip(3).filter(|w| w.len() >= 20).for_each(redact::secret);
    let mut http = options.clone();
    if let Some(token) = options.get("authorization").filter(|t| !t.is_empty()) {
        redact::secret(token);
        if token.contains(char::is_control) {
            return Err(Error::arg("whip: the token contains characters that are not allowed"));
        }
        let more = http.get("headers").unwrap_or("").trim_end().to_string();
        http.set("headers", format!("{more}\r\nAuthorization: Bearer {token}\r\n").trim_start());
    }
    Ok(http)
}

/// `-f whip`
pub fn muxer(out: Output, options: &Options) -> Result<Box<dyn Muxer>> {
    let url = out.name().to_string();
    let http = login(&url, options)?;
    let wanted = options.get(force_key::REQUESTS).map(force_key::requests).unwrap_or_default();
    Ok(Box::new(Whip {
        url,
        settings: Settings::parse(options)?,
        options: http,
        connection: None,
        tracks: Vec::new(),
        clock: Clock::default(),
        wanted,
        wish: options.get(force_key::REQUESTS).map(rate_wish::shared).unwrap_or_default(),
        video: None,
        last: None,
        due: None,
    }))
}

fn trouble(kind: io::ErrorKind, what: impl std::fmt::Display) -> Error {
    io::Error::new(kind, format!("whip: {what}")).into()
}

fn track(s: &Stream, o: &Settings, cname: &str) -> Result<(Sending, offer::Track)> {
    let video = match s.params.codec_id {
        CodecId::H264 => true,
        CodecId::Opus => false,
        other => {
            return Err(Error::Unsupported(format!(
                "whip: {} (WebRTC takes H.264 and Opus here: -c:v libx264 -c:a libopus)",
                other.name()
            )))
        }
    };
    let payload = if video { VIDEO } else { AUDIO };
    let packer = Packer::new(&s.params, payload, true, o.size - srtp::OVERHEAD - EXTRAS, Flags::default())?;
    let (map, format, feedback): (_, _, &[&str]) = if video {
        let [a, b, c] = packer.profile().unwrap_or([0x42, 0xe0, 0x1f]);
        let format = format!("level-asymmetry-allowed=1;packetization-mode=1;profile-level-id={a:02x}{b:02x}{c:02x}");
        ("H264/90000", format, &["nack", "nack pli", "ccm fir", "transport-cc", "goog-remb"])
    } else {
        let two = (s.params.channels == 2) as u8;
        (
            "opus/48000/2",
            format!("minptime=10;useinbandfec=1;stereo={two};sprop-stereo={two}"),
            &["nack", "transport-cc"],
        )
    };
    let sending = Sending::new(packer, Flags { base: o.base, ..Flags::default() }, cname);
    let ssrc = Some((sending.ssrc, u32::from_be_bytes(ice::random())));
    let formats =
        vec![offer::Format { payload, map: map.into(), parameters: format, again: (video && o.rtx).then_some(AGAIN) }];
    Ok((sending, offer::Track { video, formats, feedback, ssrc }))
}

/// Our own address on the way to the server.
fn local_address(target: &str) -> Option<std::net::IpAddr> {
    let (host, port) = target.rsplit_once(':').and_then(|(h, p)| Some((h, p.parse::<u16>().ok()?)))?;
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let to = crate::udp::resolve("whip", host, port).ok()?;
    let towards = |to: SocketAddr| {
        let any: SocketAddr =
            if to.is_ipv4() { (Ipv4Addr::UNSPECIFIED, 0).into() } else { (Ipv6Addr::UNSPECIFIED, 0).into() };
        let s = UdpSocket::bind(any).ok()?;
        s.connect(to).ok()?;
        s.local_addr().ok().map(|a| a.ip().to_canonical())
    };
    // 127.0.0.1 must not be a candidate (RFC 8445, 5.1.1.1): a server on this machine gets
    // the address that the world would see. (Nothing is sent to that example address.)
    towards(to)
        .filter(|a| !a.is_loopback())
        .or_else(|| towards((Ipv4Addr::new(192, 0, 2, 1), 9).into()))
        .filter(|a| !a.is_loopback() && !a.is_unspecified())
}

/// `host:port` of a URL.
fn authority(u: &str) -> String {
    let (clean, _) = url::split_userinfo(u);
    let (scheme, rest) = clean.split_once("://").unwrap_or(("", &clean));
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    let has_port = host.rsplit_once(':').is_some_and(|(_, p)| p.parse::<u16>().is_ok());
    match has_port {
        true => host.to_string(),
        false => format!("{host}:{}", if scheme == "https" { 443 } else { 80 }),
    }
}

/// Who the encoder of a stream listens to.
#[derive(Default)]
struct Wishes {
    key: Arc<AtomicBool>,
    rate: Arc<rate_wish::Shared>,
}

/// What the server has said to an offer.
struct Answer {
    text: String,
    sections: Vec<offer::Section>,
}

impl Connection {
    /// Offer the streams, or ask for them. `check`: whether the answer will do, and what is to be
    /// done with the session before anything arrives.
    fn open(
        url: &str,
        options: &Options,
        o: &Settings,
        (cname, offered): (&str, &[offer::Track]),
        wishes: Wishes,
        check: impl FnOnce(&Answer, &mut Session) -> Result<()>,
    ) -> Result<Connection> {
        let certificate = match &o.certificate {
            Some(c) => c.clone(),
            None => cert::generate().ok_or_else(|| trouble(io::ErrorKind::Other, "could not make a certificate"))?,
        };
        let port = Port::open(o.buffer).map_err(|e| trouble(e.kind(), format!("no UDP port: {e}")))?;
        let number = port.socket.local_addr()?.port();
        let hosts: Vec<SocketAddr> = local_address(&authority(url))
            .filter(|ip| (ip.is_ipv4() || port.six) && !o.relay)
            .map(|ip| SocketAddr::new(ip, number))
            .into_iter()
            .collect();
        let login = Login::new();
        let client = HttpClient::from_options(options)?;
        let origin = url::host_of(url);
        let kind = [("Content-Type", "application/sdp"), ("Accept", "application/sdp")];
        // Whoever begins the handshake sends its first message again in time when it gets lost. Some
        // servers wait for a second with that. (RFC 9725, 4.4.4: those that do not want it say so.)
        let text = |active: bool| {
            offer::Offer {
                tracks: offered,
                login: &login,
                fingerprint: &cert::fingerprint("sha-256", &certificate.certificate).unwrap_or_default(),
                setup: if active { "active" } else { "actpass" },
                cname,
                hosts: &hosts,
                more: !o.servers.is_empty(),
            }
            .write()
        };
        let ask = |active| client.request(url, &origin, "POST", &kind, Some(text(active).as_bytes()));
        let mut r = match ask(o.active != Some(false)) {
            Err(e) if o.active.is_none() && [400, 406, 422, 500].iter().any(|c| crate::http::is_status(&e, *c)) => {
                verbose!("whip: {e}; once more, and the server may begin the handshake");
                ask(false)?
            }
            r => r?,
        };
        let etag = r.header("etag").map(str::to_string);
        // Whoever names servers here also says how to log in there (RFC 9725, 4.6).
        let mut servers = o.servers.clone();
        if servers.is_empty() {
            servers = r.headers.iter().filter(|h| h.0 == "link").flat_map(|h| Place::from_link(&h.1)).collect();
            servers.iter().filter(|s| !s.password.is_empty()).for_each(|s| redact::secret(&s.password));
        }
        let resource = r.header("location").map(|l| url::resolve(&r.url, l));
        let mut answer = String::new();
        let read = (&mut r.body).take(1 << 20).read_to_string(&mut answer);
        // From here on the server has a session that must be ended whatever happens.
        let a = offer::parse(&answer);
        let through = Through::open(&servers, &a.candidates, options, Instant::now());
        let names: Vec<_> = through.iter().flat_map(|t| t.aliases()).collect();
        let direct = a.candidates.iter().filter(|c| (c.is_ipv4() || port.six) && !o.relay).copied();
        let ends = Ends {
            own: login.clone(),
            peer: a.login.clone(),
            candidates: direct.chain(names.iter().map(|n| n.0)).collect(),
            fingerprints: a.fingerprints.clone(),
            // `passive` is what waits. (An answer must not be `actpass`; who says so waits, too.)
            client: a.setup != "active",
        };
        let mut session = Session::new(ends, certificate, o.history, wishes.key, Instant::now())
            .map_err(|e| trouble(io::ErrorKind::Other, format!("DTLS: {e}")))?;
        session.follow(wishes.rate);
        session.call(names);
        let shared = Arc::new(Shared {
            port,
            through,
            relay: o.relay,
            session: Mutex::new(session),
            changed: Condvar::new(),
            open: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        if resource.is_none() {
            warning!("whip: the server gives its session no name (Location): it cannot be ended properly");
        }
        let mut c = Connection { shared, thread: None, client, resource, origin };
        read.map_err(|e| trouble(e.kind(), format!("the answer of the server cannot be read: {e}")))?;
        let bad = |what: &str| Err(trouble(io::ErrorKind::InvalidData, what));
        if a.login.name.is_empty() || a.login.password.is_empty() || a.fingerprints.is_empty() {
            return bad("the server does not answer with a session description of WebRTC");
        }
        if !a.fingerprints.iter().any(|(h, _)| cert::fingerprint(h, &[]).is_some()) {
            return bad("the server's fingerprint is made with a hash that is unknown or too weak");
        }
        if a.sections.len() != offered.len() {
            return bad("the server's answer does not fit the offer");
        }
        if o.relay && c.shared.through.is_empty() {
            return Err(Error::arg("whip: -ice_transport_policy relay needs a TURN server: -ice_server"));
        }
        let a = (Answer { text: answer, sections: a.sections }, a.candidates, a.setup);
        check(&a.0, &mut c.shared.session())?;
        verbose!("whip: {} at {:?}, setup:{}", if c.resource.is_some() { "session" } else { "server" }, a.1, a.2);

        let (begun, shared) = (Instant::now(), c.shared.clone());
        c.thread = Some(std::thread::Builder::new().name("whip".into()).spawn(move || shared.listen())?);
        let mut told: Vec<SocketAddr> = Vec::new();
        let mut s = c.shared.session();
        loop {
            if let Some(why) = s.failure() {
                let e = trouble(io::ErrorKind::Other, why);
                drop(s);
                return Err(e);
            }
            if c.shared.open.load(Ordering::Relaxed) {
                break;
            }
            let left = o.limit.saturating_sub(begun.elapsed());
            if left.is_zero() {
                let e = trouble(
                    io::ErrorKind::TimedOut,
                    format!("{} within {} ms{}", s.stage(), o.limit.as_millis(), c.trouble()),
                );
                drop(s);
                return Err(e);
            }
            if c.shared.through.is_empty() {
                s = c.shared.changed.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
                continue;
            }
            s = c.shared.changed.wait_timeout(s, left.min(TICK)).unwrap_or_else(|e| e.into_inner()).0;
            let new = c.shared.through.iter().filter_map(|t| t.own()).find(|a| !told.contains(a));
            if let Some(new) = new.filter(|_| !s.is_ready()) {
                drop(s);
                told.push(new);
                c.trickle(&login, offered, new, etag.as_deref());
                s = c.shared.session();
            }
            if o.relay && c.shared.through.iter().all(|t| t.trouble().is_some()) {
                drop(s);
                return Err(trouble(io::ErrorKind::Other, format!("no way to the server{}", c.trouble())));
            }
        }
        if let Some(t) = s.way().and_then(|w| c.shared.through.iter().find(|t| t.aliases().iter().any(|a| a.0 == w))) {
            verbose!("whip: the way goes through {}", t.name());
        }
        drop(s);
        verbose!("whip: connected after {} ms", begun.elapsed().as_millis());
        Ok(c)
    }
}

impl Connection {
    /// Tell the server about one more address of ours (RFC 9725, 4.3.1). Not all of them want to
    /// hear it, and it goes without: they see where our checks come from.
    fn trickle(&self, login: &Login, offered: &[offer::Track], own: SocketAddr, etag: Option<&str>) {
        let Some(r) = &self.resource else { return };
        let text = offer::fragment(login, offered, own);
        let mut kind = vec![("Content-Type", "application/trickle-ice-sdpfrag")];
        kind.extend(etag.map(|e| ("If-Match", e)));
        match self.client.request(r, &self.origin, "PATCH", &kind, Some(text.as_bytes())) {
            Ok(_) => verbose!("whip: the server knows about {own}"),
            Err(e) => verbose!("whip: the server does not take another candidate: {e}"),
        }
    }

    /// What is wrong with the TURN servers.
    fn trouble(&self) -> String {
        self.shared.through.iter().filter_map(|t| t.trouble()).map(|t| format!("; {t}")).collect()
    }
}

impl Whip {
    fn connect(&mut self, streams: &[Stream]) -> Result<Connection> {
        let o = &self.settings;
        let cname = format!("{:016x}", u64::from_be_bytes(ice::random()));
        let (tracks, offered): (Vec<_>, Vec<_>) = streams
            .iter()
            // (the tag of SRTP and the extensions are part of the packet)
            .map(|s| track(s, o, &cname))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        if offered.is_empty() || [true, false].iter().any(|v| offered.iter().filter(|t| t.video == *v).count() > 1) {
            return Err(Error::Unsupported("whip: other than one picture and one sound".into()));
        }
        self.tracks = tracks;
        let wishes = Wishes { key: self.wanted.clone(), rate: self.wish.clone() };
        Connection::open(&self.url, &self.options, o, (&cname, &offered), wishes, |a, session| {
            agree(&offered, a, session)
        })
    }
}

/// The server takes what is offered, and says how.
fn agree(offered: &[offer::Track], a: &Answer, session: &mut Session) -> Result<()> {
    let mut extras = Vec::new();
    for (t, s) in offered.iter().zip(&a.sections) {
        let (Some(f), Some((ssrc, again))) = (t.formats.first(), t.ssrc) else { continue };
        if !s.accepted || !s.payloads.contains(&f.payload) {
            let hint = if t.video && !f.parameters.contains("id=42") { "; -profile:v baseline may help" } else { "" };
            let what = format!("the server does not take {} ({}){hint}", f.map, f.parameters);
            return Err(trouble(io::ErrorKind::Other, what));
        }
        extras.push(Extras {
            ssrc,
            again: s.again(f.payload).filter(|_| f.again.is_some()).map(|p| (p, again)),
            numbers: s.extension(offer::NUMBERS),
            time: s.extension(offer::TIME),
        });
    }
    verbose!(
        "whip: lost packets go {}, {}",
        if extras.iter().any(|e| e.again.is_some()) { "into a stream of their own" } else { "out as they were" },
        match extras.iter().any(|e| e.numbers.is_some()) {
            true => "the server reports what arrives",
            false => "the server does not report when packets arrive",
        }
    );
    session.agree(extras);
    Ok(())
}

impl Muxer for Whip {
    fn write_header(&mut self, streams: &[Stream], _: &Metadata) -> Result<()> {
        self.video = streams.iter().position(|s| s.params.codec_id == CodecId::H264);
        self.connection = Some(self.connect(streams)?);
        Ok(())
    }

    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let Some(c) = &mut self.connection else { return Ok(()) };
        let video = self.video == Some(p.stream_index);
        if video {
            // Browsers show a picture when it comes, whatever its time.
            if self.last.is_some_and(|l| p.pts.is_some_and(|t| t < l)) {
                return Err(Error::Unsupported("whip: B pictures, which WebRTC does not have: -bf 0".into()));
            }
            self.last = p.pts.or(self.last);
        }
        let Some(sending) = self.tracks.get_mut(p.stream_index) else { return Ok(()) };
        let mut out = Out::new();
        let mut s = c.shared.session();
        if let Some(why) = s.failure() {
            return Err(trouble(io::ErrorKind::BrokenPipe, why));
        }
        if video {
            let kind = match p.key {
                true => fit::Kind::Key,
                false if sending.packer.is_free(p) => fit::Kind::Free,
                false => fit::Kind::Needed,
            };
            if !s.takes(p.data.len(), kind, Instant::now()) {
                return Ok(());
            }
        }
        if video && p.key {
            s.key_sent(Instant::now());
        }
        sending.write(p, &mut self.clock, &mut |report, b| {
            s.send(report, b, Instant::now(), &mut out);
            Ok(())
        })?;
        let pause = s.pause();
        drop(s);
        let Some(pause) = pause else {
            c.shared.send(&out);
            return Ok(());
        };
        for one in &out {
            let now = Instant::now();
            let due = self.due.filter(|d| *d > now).unwrap_or(now);
            std::thread::sleep(due - now);
            self.due = Some(due + pause);
            c.shared.send(std::slice::from_ref(one));
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        self.connection = None;
        self.wish.limit.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn time_base(&self, stream: usize) -> Option<Rational> {
        let t = self.tracks.get(stream)?;
        Some(Rational::new(1, t.packer.clock as i64))
    }
}

#[cfg(test)]
mod tests;
