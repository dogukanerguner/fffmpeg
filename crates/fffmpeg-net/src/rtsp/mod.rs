//! RTSP and RTP. Here: RTSP input, `rtsp://` and `rtsps://` (RFC 2326), the way cameras and media servers offer
//! their streams.
//!
//! | option | meaning |
//! |---|---|
//! | `rtsp_transport` | `udp`, `tcp` (through the control connection) or both, `udp+tcp`; default: UDP, then TCP if the server refuses it or nothing arrives; `udp_multicast`; `http`, `https`: all through an HTTP connection |
//! | `rtsp_flags` | `prefer_tcp`: TCP first; `listen`: wait for a sender (ANNOUNCE and RECORD); with a name and a password in the URL it has to know them |
//! | `listen_timeout` | wait for it so many seconds; implies `listen` |
//! | `allowed_media_types` | `video`, `audio`: only these |
//! | `timeout`, `rw_timeout` | limit in microseconds for connecting and for every wait |
//! | `max_delay` | how long a missing datagram is waited for, in microseconds (default 100000) |
//! | `reorder_queue_size` | how many datagrams may wait behind a missing one (default 500) |
//! | `buffer_size` | receive buffer of the UDP sockets in bytes (default 1 MiB) |
//! | `min_port`, `max_port` | the local UDP ports to choose from (default 5000 to 65000) |
//! | `user_agent` | what we call ourselves |
//!
//! H.264, H.265, AAC (also as MP4A-LATM), Opus and G.711. Streams of other kinds are left out with a warning.
//! Not here: SRTP.
//!
//! The same without a server is in `session.rs` (`rtp://` and `.sdp`), sending in `out.rs`, serving players
//! in `serve.rs`.
mod client;
mod keys;
mod latm;
mod listen;
mod out;
pub(crate) mod pack;
mod payload;
pub(crate) mod rtp;
pub(crate) mod sdp;
pub(crate) mod send;
mod serve;
mod session;

pub use out::{open_ts_output, refuse_output, rtp_muxer, rtsp_muxer};
pub use sdp::join as join_descriptions;
pub(crate) use session::open_fed;
pub use session::{open_rtp, open_sdp, probe_rtp, probe_sdp};

use crate::link::LinkOptions;
use crate::log::{verbose, warning};
use client::{Client, Url};
use fffmpeg_core::io::{interrupted, url_scheme};
use fffmpeg_core::{
    CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Packet, ProbeData, Rational, Result, Stream,
};
use keys::Keys;
use payload::{Payload, Unit};
use std::collections::VecDeque;
use std::io;
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Fills in what the headers of a video codec say: size, frame rate, profile. The parsers
/// for that are not part of this crate.
pub type Describe = fn(&mut CodecParameters);

/// Without any data over UDP for this time, TCP is tried.
const PATIENCE: Duration = Duration::from_secs(5);
/// How long the start of a stream is looked at for what the description does not say.
const LOOK: Duration = Duration::from_secs(5);
/// Pictures needed for an estimate of the frame rate.
const PICTURES: usize = 12;
/// How long the first reports of the sender are waited for: they say how the streams belong
/// together, and later they would move a stream that is already running.
const REPORT_SOON: Duration = Duration::from_millis(1500);
const REPORTS: Duration = Duration::from_secs(5);
/// Silence after which another sender may take over.
const AGAIN: Duration = Duration::from_millis(300);
/// Datagrams that wait for a slow reader.
const QUEUE: usize = 16_384;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Lower {
    Udp,
    Tcp,
    Multicast,
}

#[derive(Clone)]
pub(crate) struct Options {
    link: LinkOptions,
    agent: String,
    /// What to try, in this order.
    lower: Vec<Lower>,
    max_delay: Duration,
    queue: usize,
    buffer: usize,
    ports: (u16, u16),
    /// Through HTTP, or HTTPS.
    tunnel: Option<bool>,
    /// Wait for a sender instead of asking a server.
    listen: bool,
    /// Kinds of streams that are left out.
    unwanted: Vec<&'static str>,
}

fn random() -> u32 {
    let mut b = [0; 4];
    // (only for names and numbers that should differ, not for secrets)
    let _ = getrandom::fill(&mut b);
    u32::from_ne_bytes(b)
}

impl Options {
    fn parse(options: &fffmpeg_core::Options, tls: bool) -> Result<Options> {
        let number = |key: &str| -> Result<Option<i64>> {
            let Some(v) = options.get(key) else { return Ok(None) };
            v.trim().parse().map(Some).map_err(|_| Error::arg(format!("rtsp: invalid value '{v}' for option '{key}'")))
        };
        let time = |key: &str| Ok::<_, Error>(number(key)?.filter(|t| *t > 0).map(|t| Duration::from_micros(t as u64)));
        // (`stimeout` is what `timeout` was called until ffmpeg 5)
        let limit = match (time("timeout")?, time("stimeout")?) {
            (None, None) => time("rw_timeout")?,
            (a, b) => a.or(b),
        };
        let unsupported = |what: String| Err(Error::Unsupported(format!("rtsp: {what}")));
        let flags = |key: &str| {
            let v = options.get(key).unwrap_or("").to_string();
            v.split(['+', '|', ',']).filter(|f| !f.is_empty() && *f != "0").map(str::to_string).collect::<Vec<_>>()
        };
        let (mut prefer_tcp, mut listen) = (false, false);
        for f in flags("rtsp_flags") {
            match f.as_str() {
                "prefer_tcp" => prefer_tcp = true,
                "listen" => listen = true,
                // (data from elsewhere never counts here)
                "filter_src" => {}
                other => return unsupported(format!("the flag '{other}' of -rtsp_flags")),
            }
        }
        // In seconds, and it implies listening.
        let listen_timeout = number("listen_timeout")?.filter(|t| *t >= 0).map(|t| Duration::from_secs(t as u64));
        listen |= listen_timeout.is_some();
        let mut unwanted = Vec::new();
        if options.get("allowed_media_types").is_some() {
            let wanted = flags("allowed_media_types");
            if let Some(w) = wanted.iter().find(|w| !["video", "audio", "data", "subtitle"].contains(&w.as_str())) {
                return Err(Error::arg(format!("rtsp: unknown media type '{w}' in -allowed_media_types")));
            }
            unwanted = ["video", "audio"].into_iter().filter(|k| !wanted.iter().any(|w| w == k)).collect();
        }
        let (mut lower, mut tunnel) = (Vec::new(), None);
        for t in flags("rtsp_transport") {
            match t.as_str() {
                "udp" => lower.push(Lower::Udp),
                "tcp" => lower.push(Lower::Tcp),
                "udp_multicast" => lower.push(Lower::Multicast),
                "http" => tunnel = Some(false),
                "https" => tunnel = Some(true),
                other => return Err(Error::arg(format!("rtsp: unknown transport '{other}'"))),
            }
        }
        if tls && !lower.is_empty() && !lower.contains(&Lower::Tcp) {
            return unsupported("UDP with rtsps:// (it needs SRTP)".into());
        }
        if tunnel.is_some() && (listen || !lower.is_empty()) {
            return Err(Error::arg("rtsp: the HTTP tunnel goes with no other transport, and not with listening"));
        }
        if tls || tunnel.is_some() {
            // Not outside of the encrypted connection, or of the tunnel.
            lower = vec![Lower::Tcp];
        } else if lower.is_empty() {
            lower = vec![Lower::Udp, Lower::Tcp];
        }
        // In ffmpeg's order: UDP, TCP, multicast.
        lower.sort_by_key(|l| match l {
            Lower::Udp => 1,
            Lower::Tcp => 2 * !prefer_tcp as u8,
            Lower::Multicast => 3,
        });
        lower.dedup();
        let port = |key: &str, default: u16| Ok::<_, Error>(number(key)?.map_or(default, |n| n.clamp(1, 65535) as u16));
        let ports = (port("min_port", 5000)?, port("max_port", 65000)?);
        if ports.0 >= ports.1 {
            return Err(Error::arg("rtsp: min_port must be below max_port"));
        }
        let agent = options.get("user_agent").unwrap_or(concat!("fffmpeg/", env!("CARGO_PKG_VERSION")));
        Ok(Options {
            link: LinkOptions { rw_timeout: limit, listen_timeout, tls: options.clone(), ..Default::default() },
            agent: agent.replace(['\r', '\n'], " "),
            lower,
            max_delay: time("max_delay")?.unwrap_or(Duration::from_millis(100)),
            queue: number("reorder_queue_size")?.filter(|n| *n > 0).map_or(500, |n| n as usize),
            buffer: number("buffer_size")?.filter(|n| *n > 0).map_or(1 << 20, |n| n as usize),
            ports,
            tunnel,
            listen,
            unwanted,
        })
    }
}

/// The two UDP sockets of a stream: media and reports.
struct Pair {
    media: Arc<UdpSocket>,
    reports: Arc<UdpSocket>,
    /// Where the server receives, once it has said so.
    to: Option<(SocketAddr, SocketAddr)>,
}

impl Pair {
    /// Where a description says that the data comes to: a port of ours, or a group.
    /// `local`: the address of the interface.
    fn at(to: IpAddr, ports: (u16, u16), local: Option<IpAddr>, o: &Options) -> io::Result<Pair> {
        let open = |port: u16, buffer: usize| -> io::Result<UdpSocket> {
            let what = |e| crate::link::context(format_args!("cannot receive on {to}, port {port}"), e);
            let s = if to.is_multicast() {
                group(to, port, local).map_err(what)?
            } else {
                // (an address that is not ours is that of the sender)
                let own = local.filter(|l| l.is_ipv4() == to.is_ipv4()).or(to.is_loopback().then_some(to));
                UdpSocket::bind((own.unwrap_or(any(to)), port)).map_err(what)?
            };
            prepare(&s, buffer)?;
            Ok(s)
        };
        Ok(Pair { media: Arc::new(open(ports.0, o.buffer)?), reports: Arc::new(open(ports.1, 65_536)?), to: None })
    }
}

/// A socket that has joined a multicast group.
fn group(to: IpAddr, port: u16, local: Option<IpAddr>) -> io::Result<UdpSocket> {
    use socket2::{Domain, Protocol, Socket, Type};
    let domain = if to.is_ipv4() { Domain::IPV4 } else { Domain::IPV6 };
    let s = Socket::new(domain, Type::DGRAM, Some(Protocol::UDP))?;
    s.set_reuse_address(true)?;
    #[cfg(all(unix, not(any(target_os = "solaris", target_os = "illumos"))))]
    let _ = s.set_reuse_port(true);
    // (Windows cannot bind the address of a group)
    let at = if cfg!(windows) { any(to) } else { to };
    s.bind(&SocketAddr::new(at, port).into())?;
    match (to, local) {
        (IpAddr::V4(g), Some(IpAddr::V4(l))) => s.join_multicast_v4(&g, &l)?,
        (IpAddr::V4(g), _) => s.join_multicast_v4(&g, &std::net::Ipv4Addr::UNSPECIFIED)?,
        (IpAddr::V6(g), _) => s.join_multicast_v6(&g, 0)?,
    }
    Ok(s.into())
}

fn any(like: IpAddr) -> IpAddr {
    if like.is_ipv4() {
        [0, 0, 0, 0].into()
    } else {
        [0u16; 8].into()
    }
}

fn bind(ip: IpAddr, port: u16, buffer: usize) -> io::Result<UdpSocket> {
    let s = UdpSocket::bind((any(ip), port))?;
    prepare(&s, buffer)?;
    Ok(s)
}

fn prepare(s: &UdpSocket, buffer: usize) -> io::Result<()> {
    s.set_nonblocking(true)?;
    let (r, mut size) = (socket2::SockRef::from(s), buffer);
    while r.set_recv_buffer_size(size).is_err() && size > 65_536 {
        size /= 2;
    }
    Ok(())
}

/// Neighbouring ports, the first one even.
fn bind_pair(ip: IpAddr, o: &Options) -> io::Result<Pair> {
    let first = o.ports.0 as u32 + o.ports.0 as u32 % 2;
    let count = (o.ports.1 as u32).saturating_sub(first).div_ceil(2).max(1);
    let start = random() % count;
    let mut last = io::Error::from(io::ErrorKind::AddrInUse);
    for i in 0..count.min(2000) {
        let port = (first + (start + i) % count * 2) as u16;
        match bind(ip, port, o.buffer).and_then(|a| Ok((a, bind(ip, port + 1, 65_536)?))) {
            Ok((a, b)) => return Ok(Pair { media: Arc::new(a), reports: Arc::new(b), to: None }),
            Err(e) => last = e,
        }
    }
    Err(crate::link::context("no free pair of UDP ports", last))
}

/// Takes the datagrams from the system as fast as they come.
struct Pump {
    data: Receiver<(u8, Vec<u8>)>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Pump {
    /// Channels are numbered like the interleaved ones: twice the number of the stream, plus
    /// one for reports. Only what comes from `from` counts; empty: from anywhere.
    /// `keys`: of the streams that are encrypted.
    fn start(pairs: &[&Pair], from: Vec<IpAddr>, mut keys: Vec<Option<Keys>>) -> io::Result<Pump> {
        keys.resize_with(pairs.len(), || None);
        let sockets: Vec<Arc<UdpSocket>> = pairs.iter().flat_map(|p| [p.media.clone(), p.reports.clone()]).collect();
        let stop = Arc::new(AtomicBool::new(false));
        let (send, data) = std::sync::mpsc::sync_channel(QUEUE);
        let stopped = stop.clone();
        let thread = std::thread::Builder::new()
            .name("rtsp".into())
            .spawn(move || pump(&sockets, &from, &mut keys, &send, &stopped))?;
        Ok(Pump { data, stop, thread: Some(thread) })
    }
}

fn pump(
    sockets: &[Arc<UdpSocket>],
    from: &[IpAddr],
    keys: &mut [Option<Keys>],
    send: &SyncSender<(u8, Vec<u8>)>,
    stop: &AtomicBool,
) {
    let mut strange = false;
    let mut buf = vec![0; 65536];
    let mut full = false;
    while !stop.load(Ordering::Relaxed) {
        let mut idle = true;
        for (i, s) in sockets.iter().enumerate() {
            // (some at a time, so that no stream starves the others)
            for _ in 0..64 {
                // Errors: nothing there, or the other side was not ready for something we
                // sent. Neither ends anything.
                let Ok((n, a)) = s.recv_from(&mut buf) else { break };
                idle = false;
                if !from.is_empty() && !from.contains(&a.ip().to_canonical()) {
                    continue;
                }
                let data = match &mut keys[i / 2] {
                    None => buf[..n].to_vec(),
                    Some(k) => {
                        // (both may come to the same port)
                        let report = i % 2 == 1 || buf.get(1).is_some_and(|t| (200..=207).contains(t));
                        let Some(plain) = k.open(report, &buf[..n]) else {
                            if !std::mem::replace(&mut strange, true) {
                                warning!("srtp: packets that do not fit the key, or came twice, are left out");
                            }
                            continue;
                        };
                        plain
                    }
                };
                if send.try_send((i as u8, data)).is_err() && !full {
                    full = true;
                    warning!("rtsp: reading is too slow, data is lost");
                }
            }
        }
        if idle {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for Pump {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Sends a report.
type Back = Box<dyn Fn(&[u8]) + Send + Sync>;

struct Track {
    payload: Payload,
    /// The payload type of the description; others (comfort noise, repairs) are left out.
    kind: u8,
    clock: u32,
    channels: (u8, u8),
    pair: Option<Pair>,
    order: rtp::Order,
    ssrc: u32,
    /// When something came from this source.
    heard: Option<Instant>,
    /// What the server said about the beginning (`RTP-Info`).
    start: Option<u32>,
    /// RTP time that counts as 0, and the last time seen, counted from there.
    zero: Option<u32>,
    last: i64,
    /// Added to all times, in units of the clock.
    shift: i64,
    report: Option<(rtp::SenderReport, Instant)>,
    synced: bool,
    /// The last report did not fit.
    astray: bool,
    bye: bool,
    /// Parameter sets of the description, for pictures without their own.
    headers: Vec<u8>,
    hevc: bool,
    dts: Option<i64>,
}

impl Track {
    fn new(
        m: &sdp::Media,
        payload: Payload,
        p: &CodecParameters,
        channels: (u8, u8),
        pair: Option<Pair>,
        o: &Options,
    ) -> Track {
        Track {
            payload,
            kind: m.payload,
            clock: m.clock,
            channels,
            order: match pair {
                Some(_) => rtp::Order::new(o.max_delay, o.queue),
                None => rtp::Order::new(Duration::ZERO, 1),
            },
            pair,
            ssrc: 0,
            heard: None,
            start: None,
            zero: None,
            last: 0,
            shift: 0,
            report: None,
            synced: false,
            astray: false,
            bye: false,
            headers: if p.media_type == MediaType::Video { p.extradata.clone() } else { Vec::new() },
            hevc: p.codec_id == fffmpeg_core::CodecId::Hevc,
            dts: None,
        }
    }
}

/// All that ends when the connection does.
struct Live {
    /// The connection to a server; none for streams that just arrive.
    client: Option<Client>,
    /// Longest silence.
    limit: Option<Duration>,
    pump: Option<Pump>,
    tracks: Vec<Track>,
    /// The first packet arrived at this time.
    first: Option<Instant>,
    playing: Instant,
    reported: Instant,
    own: u32,
    units: Vec<Unit>,
    ready: VecDeque<Packet>,
    heard: Instant,
    over: bool,
    /// Comes after the packets that are ready.
    failed: Option<Error>,
    /// The first packets have been handed out.
    running: bool,
    /// Where our reports go, if there is neither a server nor sockets of our own.
    back: Option<Back>,
}

/// Seconds between two NTP times.
fn ntp_seconds(a: u64, b: u64) -> f64 {
    a.wrapping_sub(b) as i64 as f64 / 4_294_967_296.0
}

/// A control URL of the description. (Servers and clients agree on appending it, not on the
/// rules for relative URLs.)
fn control_url(base: &str, control: Option<&str>) -> String {
    match control {
        None | Some("" | "*") => base.to_string(),
        Some(c) if matches!(url_scheme(c).as_deref(), Some("rtsp" | "rtsps")) => c.to_string(),
        Some(c) if base.ends_with('/') || c.starts_with('/') && !base.contains("://") => format!("{base}{c}"),
        Some(c) => format!("{base}/{}", c.trim_start_matches('/')),
    }
}

fn transport_field<'a>(transport: &'a str, name: &str) -> Option<&'a str> {
    transport
        .split(';')
        .find_map(|f| f.trim().split_once('=').filter(|(k, _)| k.eq_ignore_ascii_case(name)))
        .map(|(_, v)| v.trim())
}

fn number_pair(text: &str) -> Option<(u16, u16)> {
    let (a, b) = text.split_once('-').unwrap_or((text, ""));
    let a = a.trim().parse().ok()?;
    Some((a, b.trim().parse().ok().or_else(|| a.checked_add(1))?))
}

/// The first of the ways a client can receive or send (`Transport` of its SETUP) that is allowed here.
/// (By multicast only a server can send: `allowed` of a listener does not have it.)
fn choose<'a>(wishes: &'a str, allowed: &[Lower]) -> Option<(Lower, &'a str)> {
    wishes.split(',').map(str::trim).find_map(|w| {
        let group = w.split(';').any(|f| f.trim().eq_ignore_ascii_case("multicast"));
        let lower = match w.contains("/TCP") {
            true => Lower::Tcp,
            false if group => Lower::Multicast,
            false => Lower::Udp,
        };
        let has_ports = lower != Lower::Udp || transport_field(w, "client_port").and_then(number_pair).is_some();
        let known = w.to_ascii_uppercase().starts_with("RTP/AVP") && !(group && lower == Lower::Tcp);
        (known && has_ports && allowed.contains(&lower)).then_some((lower, w))
    })
}

fn failed(what: &str, a: &client::Answer) -> Error {
    let kind = match a.status {
        403 => io::ErrorKind::PermissionDenied,
        404 | 454 => io::ErrorKind::NotFound,
        _ => io::ErrorKind::Other,
    };
    io::Error::new(kind, format!("rtsp: {what} failed: {} {}", a.status, a.reason)).into()
}

/// The description of the stream, following redirections.
fn describe(mut url: Url, o: &Options) -> Result<(Client, sdp::Session, String)> {
    for _ in 0..6 {
        let mut c = Client::connect(url.clone(), o)?;
        c.options()?;
        let uri = url.plain.clone();
        let a = c.request("DESCRIBE", &uri, &[("Accept", "application/sdp".into())])?;
        if (300..400).contains(&a.status) {
            let to = a.header("Location").ok_or_else(|| failed("DESCRIBE", &a))?;
            let mut next = Url::parse(&crate::url::resolve(&uri, to))?;
            // The password is for the server that it was given for.
            if (&next.host, next.port, next.tls) == (&url.host, url.port, url.tls) {
                next.login = next.login.or(url.login);
            }
            verbose!("rtsp: redirected to {}", next.plain);
            url = next;
            continue;
        }
        if a.status != 200 {
            return Err(failed("DESCRIBE", &a));
        }
        let base = a.header("Content-Base").or(a.header("Content-Location")).map(str::trim).unwrap_or(&uri);
        let base = if base.starts_with("rtsp") { base.to_string() } else { uri.clone() };
        let session = sdp::parse(&String::from_utf8_lossy(&a.body));
        return Ok((c, session, base));
    }
    Err(Error::invalid("rtsp: too many redirections"))
}

/// Why a transport did not work: is it worth trying the next one?
enum Refused {
    Transport,
    For(Error),
}

impl<E: Into<Error>> From<E> for Refused {
    fn from(e: E) -> Refused {
        Refused::For(e.into())
    }
}

struct Opened {
    live: Live,
    params: Vec<CodecParameters>,
    title: String,
}

fn play(url: &Url, o: &Options, lower: Lower) -> std::result::Result<Opened, Refused> {
    let (mut client, session, base) = describe(url.clone(), o)?;
    client.control = control_url(&base, session.control.as_deref());
    let server = client.link.peer()?.ip().to_canonical();
    let (mut tracks, mut params, mut from) = (Vec::new(), Vec::new(), vec![server]);
    let mut starts = Vec::new();
    let mut from_anywhere = false;
    for m in &session.media {
        if o.unwanted.contains(&m.kind.as_str()) {
            continue;
        }
        let (payload, p) = match Payload::new(m) {
            Ok(r) => r,
            Err(e) => {
                warning!("{e} is left out");
                continue;
            }
        };
        let n = tracks.len() as u8 * 2;
        if n >= 250 {
            break;
        }
        let mut pair = None;
        let wish = match lower {
            Lower::Tcp => format!("RTP/AVP/TCP;unicast;interleaved={n}-{}", n + 1),
            Lower::Multicast => "RTP/AVP;multicast".to_string(),
            Lower::Udp => {
                let p = pair.insert(bind_pair(server, o)?);
                let port = p.media.local_addr()?.port();
                format!("RTP/AVP;unicast;client_port={port}-{}", port + 1)
            }
        };
        let uri = control_url(&base, m.control.as_deref());
        let a = client.request("SETUP", &uri, &[("Transport", wish)])?;
        if a.status == 461 {
            return Err(Refused::Transport);
        }
        if a.status != 200 {
            return Err(failed("SETUP", &a).into());
        }
        let t = a.header("Transport").unwrap_or("").to_string();
        let mut channels = (n, n + 1);
        if lower == Lower::Multicast {
            // The server says where: the group is ours to join.
            let group = transport_field(&t, "destination").and_then(|d| d.parse::<IpAddr>().ok());
            let group = group.or(m.address).or(session.address).filter(|g| g.is_multicast());
            let ports = transport_field(&t, "port").and_then(number_pair);
            let (Some(group), Some(ports)) = (group, ports) else {
                return Err(Error::invalid(format!("rtsp: the server names no group: '{t}'")).into());
            };
            verbose!("rtsp: stream {} comes to {group}, port {}", n / 2, ports.0);
            // (on the network where the server is)
            let own = client.link.local()?.ip().to_canonical();
            let p = pair.insert(Pair::at(group, ports, Some(own), o)?);
            if let (true, IpAddr::V4(g)) = (own.is_loopback(), group) {
                // It is this machine: servers may send into the network and not to themselves.
                for s in [&p.media, &p.reports] {
                    let _ = s.join_multicast_v4(&g, &std::net::Ipv4Addr::UNSPECIFIED);
                }
            }
            // It sends to a group from any of its addresses, not only from the one we know.
            if transport_field(&t, "source").and_then(|s| s.parse::<IpAddr>().ok()).is_none_or(|s| s.is_unspecified()) {
                from_anywhere = true;
            }
        }
        match &mut pair {
            None => {
                if let Some((a, b)) = transport_field(&t, "interleaved").and_then(number_pair) {
                    channels = (a.min(255) as u8, b.min(255) as u8);
                }
            }
            Some(p) => {
                let source = transport_field(&t, "source").and_then(|s| s.parse::<IpAddr>().ok());
                let ip = source.filter(|s| !s.is_unspecified()).unwrap_or(server);
                if !from.contains(&ip.to_canonical()) {
                    from.push(ip.to_canonical());
                }
                let answer = transport_field(&t, "server_port").and_then(number_pair);
                if let (Some((a, b)), Lower::Udp) = (answer, lower) {
                    let to = (SocketAddr::new(ip, a), SocketAddr::new(ip, b));
                    // Opens the way back through a router: an empty RTP and an empty RTCP packet.
                    let _ = p.media.send_to(&[0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], to.0);
                    let _ = p.reports.send_to(&[0x80, 201, 0, 1, 0, 0, 0, 0], to.1);
                    p.to = Some(to);
                }
            }
        }
        starts.push(uri);
        tracks.push(Track::new(m, payload, &p, channels, pair, o));
        params.push(p);
    }
    if tracks.is_empty() {
        return Err(Error::Unsupported("rtsp: the server offers no stream that we can read".into()).into());
    }
    let pump = match lower {
        Lower::Tcp => None,
        Lower::Udp | Lower::Multicast => {
            // (what arrives by UDP is numbered by our sockets, whatever the server says)
            let pairs: Vec<&Pair> = tracks.iter().filter_map(|t| t.pair.as_ref()).collect();
            Some(Pump::start(&pairs, if from_anywhere { Vec::new() } else { from }, Vec::new())?)
        }
    };
    let uri = client.control.clone();
    let a = client.request("PLAY", &uri, &[("Range", "npt=0.000-".into())])?;
    if a.status != 200 {
        return Err(failed("PLAY", &a).into());
    }
    // `url=...;seq=1;rtptime=2, url=...`
    let info: Vec<&str> = a.header("RTP-Info").map(|i| i.split(',').collect()).unwrap_or_default();
    for (i, t) in tracks.iter_mut().enumerate() {
        let ours = info.iter().find(|e| {
            transport_field(e, "url").is_some_and(|u| starts[i].ends_with(u.trim_matches('"')) || u == starts[i])
        });
        // (without URLs that we know: in the order of the streams)
        let e = ours.or_else(|| info.get(i).filter(|_| info.len() == starts.len()));
        t.start = e.and_then(|e| transport_field(e, "rtptime")).and_then(|t| t.parse().ok());
    }
    verbose!("rtsp: playing {} streams over {lower:?}", tracks.len());
    let live = Live::new(Some(client), pump, tracks, o.link.rw_timeout);
    Ok(Opened { live, params, title: session.name })
}

impl Live {
    fn new(client: Option<Client>, pump: Option<Pump>, tracks: Vec<Track>, limit: Option<Duration>) -> Live {
        let now = Instant::now();
        Live {
            client,
            limit,
            pump,
            tracks,
            first: None,
            playing: now,
            reported: now,
            own: random(),
            units: Vec::new(),
            ready: VecDeque::new(),
            heard: now,
            over: false,
            failed: None,
            running: false,
            back: None,
        }
    }

    /// Wait a moment for data and take it in. False: there will be no more.
    fn step(&mut self) -> Result<bool> {
        let now = Instant::now();
        if self.over || interrupted() {
            return Ok(false);
        }
        if let Some(c) = &mut self.client {
            c.keep_alive()?;
        }
        if now.duration_since(self.reported) >= REPORTS {
            self.reported = now;
            self.report(now)?;
        }
        // Shorter if something waits for a gap to be filled.
        let waiting = self.tracks.iter().any(|t| t.order.is_waiting());
        let wait = Duration::from_millis(if waiting { 5 } else { 100 });
        let got = match &self.pump {
            None => match self.client.as_mut().map_or(Ok(None), |c| c.data(Some(wait))) {
                Ok(d) => d,
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
                Err(e) => return Err(e.into()),
            },
            Some(p) => {
                match p.data.recv_timeout(wait) {
                    Ok((c, d)) => {
                        // Twice the number of the stream here, the channel of the track there.
                        let t = &self.tracks[c as usize / 2];
                        Some((if c % 2 == 0 { t.channels.0 } else { t.channels.1 }, d))
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        // Nothing to do: a look at the control connection.
                        match self.client.as_mut().map_or(Ok(None), |c| c.data(None)) {
                            Ok(_) => None,
                            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
                            Err(e) => return Err(e.into()),
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => return Ok(false),
                }
            }
        };
        let now = Instant::now();
        if let Some((channel, data)) = got {
            self.heard = now;
            self.take(channel, data, now);
        } else if self.limit.is_some_and(|t| now.duration_since(self.heard) >= t) {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "rtsp: timed out waiting for data").into());
        } else if self.tracks.iter().all(|t| t.bye) && now.duration_since(self.heard) > Duration::from_secs(1) {
            return Ok(false);
        }
        for i in 0..self.tracks.len() {
            self.drain(i, now);
        }
        Ok(true)
    }

    fn take(&mut self, channel: u8, data: Vec<u8>, now: Instant) {
        // Reports may come with the media (RFC 5761).
        let mixed = data.get(1).is_some_and(|k| (200..=207).contains(k));
        let channel = match self.tracks.iter().find(|t| t.channels.0 == channel) {
            Some(t) if mixed => t.channels.1,
            _ => channel,
        };
        if let Some(i) = self.tracks.iter().position(|t| t.channels.0 == channel) {
            let bare = self.client.is_none();
            let t = &mut self.tracks[i];
            let Some((h, _)) = rtp::parse(&data) else { return };
            if h.payload != t.kind {
                return;
            }
            if h.ssrc != t.ssrc && t.heard.is_some() && bare {
                // Another sender on this port: not while the first one still sends.
                if t.heard.is_some_and(|h| now.duration_since(h) < AGAIN) {
                    return;
                }
                verbose!("rtp: stream {i} has started again");
                t.order.restart();
                // its times go on where the ones before ended
                let silent = t.heard.map_or(0.0, |h| now.duration_since(h).as_secs_f64());
                let at = t.last + (silent * t.clock as f64) as i64;
                (t.zero, t.last) = (Some(h.time.wrapping_sub(at as u32)), at);
                (t.report, t.synced, t.astray) = (None, false, false);
            }
            (t.ssrc, t.bye, t.heard) = (h.ssrc, false, Some(now));
            t.order.push(h.seq, data, now);
        } else if let Some(i) = self.tracks.iter().position(|t| t.channels.1 == channel) {
            let (report, bye) = rtp::parse_rtcp(&data);
            self.tracks[i].bye |= bye;
            if let Some(r) = report {
                self.tracks[i].report = Some((r, now));
                self.sync(i);
            }
        }
    }

    /// Bring a stream in line with the first one, once both servers' clocks are known.
    fn sync(&mut self, changed: usize) {
        let place = |t: &Track| {
            // the time (NTP) at which the count of this track is 0
            let (r, _) = t.report?;
            let at = r.time.wrapping_sub(t.zero?) as i32 as i64;
            // (times far from the last one wrap differently)
            let at = at + ((t.last - at) as f64 / 4_294_967_296.0).round() as i64 * (1 << 32);
            Some((r.ntp, at as f64 / t.clock as f64))
        };
        let main = self.main();
        let Some((ntp, at)) = place(&self.tracks[main]) else { return };
        let base = at + self.tracks[main].shift as f64 / self.tracks[main].clock as f64;
        for i in 0..self.tracks.len() {
            if i == main || (changed != main && changed != i) {
                continue;
            }
            let Some((n, a)) = place(&self.tracks[i]) else { continue };
            let t = &mut self.tracks[i];
            let shift = base + ntp_seconds(n, ntp) - a;
            let off = shift - t.shift as f64 / t.clock as f64;
            // Small differences are the inaccuracy of the reports, and not worth a hole in a
            // stream that runs already; an absurd one is a server whose streams have different
            // clocks. After the first report, two in a row have to say so.
            let far = off.abs() >= if self.running { 0.04 } else { 0.001 } && off.abs() < 30.0;
            if far && t.synced && !std::mem::replace(&mut t.astray, true) {
                continue;
            }
            t.astray = false;
            if far {
                let after = self.playing.elapsed().as_secs_f64();
                verbose!("rtsp: stream {i} moved by {:.1} ms after {after:.1} s", off * 1000.0);
                t.shift = (shift * t.clock as f64).round() as i64;
            }
            t.synced = true;
        }
    }

    fn all_synced(&self) -> bool {
        let main = self.main();
        self.tracks.iter().enumerate().all(|(i, t)| i == main || t.synced)
    }

    /// The stream that the others follow: the first picture stream, or the first one.
    fn main(&self) -> usize {
        self.tracks.iter().position(|t| t.clock == 90_000).unwrap_or(0)
    }

    fn drain(&mut self, i: usize, now: Instant) {
        while let Some((data, gap)) = self.tracks[i].order.pop(now) {
            let Some((h, at)) = rtp::parse(&data) else { continue };
            let new = self.tracks[i].zero.is_none();
            let t = &mut self.tracks[i];
            let zero = match t.zero {
                Some(z) => z,
                None => {
                    // The time the server gave, if it is near; or when it came, compared with
                    // the first packet of all.
                    let first = *self.first.get_or_insert(now);
                    let near = |s: &u32| (h.time.wrapping_sub(*s) as i32 as i64).abs() < 10 * t.clock as i64;
                    let late = now.duration_since(first).as_secs_f64() * t.clock as f64;
                    let z = t.start.filter(near).unwrap_or_else(|| h.time.wrapping_sub(late as u32));
                    t.last = h.time.wrapping_sub(z) as i32 as i64;
                    *t.zero.insert(z)
                }
            };
            if new {
                // (a report may have come before)
                self.sync(i);
            }
            let t = &mut self.tracks[i];
            // The time counts on over the end of its 32 bits.
            t.last += h.time.wrapping_sub(zero).wrapping_sub(t.last as u32) as i32 as i64;
            t.payload.push(&data[at], h.marker, t.last, gap, &mut self.units);
            for mut u in self.units.drain(..) {
                // Only the type of a NAL unit is compared.
                let mask = if t.hevc { 0x7e } else { 0x1f };
                let own = t.headers.get(4).map(|h| h & mask);
                let has_own =
                    || fffmpeg_core::h26x::annexb_nals(&u.data).iter().any(|n| n.first().map(|h| h & mask) == own);
                if u.key && !t.headers.is_empty() && !has_own() {
                    u.data.splice(0..0, t.headers.iter().copied());
                }
                self.ready.push_back(Packet {
                    stream_index: i,
                    data: u.data,
                    // (the shift is added when it is handed out: until then a report may change it)
                    pts: Some(u.time),
                    duration: u.duration,
                    time_base: Rational::new(1, t.clock as i64),
                    key: u.key,
                    ..Default::default()
                });
            }
        }
    }

    /// What we received, for the server.
    fn report(&mut self, now: Instant) -> io::Result<()> {
        for t in &mut self.tracks {
            let last = t.report.map(|(r, at)| (r.ntp, at));
            let r = rtp::receiver_report(self.own, t.ssrc, &mut t.order, last, now);
            if let Some(back) = &self.back {
                back(&r);
                continue;
            }
            match &t.pair {
                None => {
                    if let Some(c) = &mut self.client {
                        c.send_data(t.channels.1, &r)?;
                    }
                }
                Some(p) => {
                    if let Some((_, to)) = p.to {
                        let _ = p.reports.send_to(&r, to);
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        let lost: u64 = self.tracks.iter().map(|t| t.order.lost).sum();
        let all: u64 = self.tracks.iter().map(|t| t.order.received).sum();
        verbose!("rtsp: {all} packets received, {lost} lost");
        self.pump = None;
        self.back = None;
        if let Some(c) = &mut self.client {
            c.teardown();
        }
    }
}

struct Rtsp {
    live: Live,
    streams: Vec<Stream>,
    metadata: Metadata,
}

pub fn probe(p: &ProbeData) -> u32 {
    if matches!(url_scheme(p.filename).as_deref(), Some("rtsp" | "rtsps")) {
        100
    } else {
        0
    }
}

/// A usual frame rate close to what was measured.
fn usual_rate(rate: f64) -> Option<Rational> {
    let near = |v: f64| (rate / v - 1.0).abs() < 0.004;
    let whole = rate.round();
    // (30000/1001 and 30 differ by 0.1 %: the nearer one)
    let ntsc = whole * 1000.0 / 1001.0;
    if whole < 1.0 || whole > 1000.0 {
        return None;
    }
    if [24.0, 30.0, 60.0, 120.0].contains(&whole) && (rate - ntsc).abs() < (rate - whole).abs() && near(ntsc) {
        return Some(Rational::new(whole as i64 * 1000, 1001));
    }
    near(whole).then(|| Rational::new(whole as i64, 1))
}

pub fn open(input: Input, options: &fffmpeg_core::Options, describe: Describe) -> Result<Box<dyn Demuxer>> {
    let url = Url::parse(input.name())?;
    let o = Options::parse(options, url.tls)?;
    let mut opened = None;
    if o.listen {
        opened = Some(listen::accept(url.clone(), &o)?);
    }
    for (n, &lower) in o.lower.iter().enumerate().filter(|_| !o.listen) {
        let last = n + 1 == o.lower.len();
        let mut r = match play(&url, &o, lower) {
            Ok(r) => r,
            Err(Refused::Transport) if !last => {
                verbose!("rtsp: the server does not offer {lower:?}");
                continue;
            }
            Err(Refused::Transport) => {
                return Err(Error::Unsupported("rtsp: the server does not offer the transport".into()))
            }
            Err(Refused::For(e)) => return Err(e),
        };
        // UDP that does not get through is only noticed by its absence.
        if !last {
            while r.live.first.is_none() && r.live.playing.elapsed() < PATIENCE && r.live.step()? {}
            if r.live.first.is_none() && !interrupted() {
                warning!("rtsp: nothing arrives over {lower:?}, trying {:?}", o.lower[n + 1]);
                continue;
            }
        }
        opened = Some(r);
        break;
    }
    let Some(Opened { mut live, mut params, title }) = opened else {
        return Err(Error::invalid("rtsp: no transport works"));
    };
    look(&mut live, &mut params, describe)?;
    let mut metadata = Metadata::new();
    if !title.is_empty() && title != "-" {
        metadata.set("title", title);
    }
    Ok(demuxer(live, params, metadata))
}

fn demuxer(live: Live, params: Vec<CodecParameters>, metadata: Metadata) -> Box<dyn Demuxer> {
    let streams = params
        .into_iter()
        .zip(&live.tracks)
        .enumerate()
        .map(|(i, (p, t))| {
            let mut s = Stream::new(i, p, Rational::new(1, t.clock as i64));
            let times = live.ready.iter().filter(|p| p.stream_index == i).filter_map(|p| p.pts);
            s.start_time = times.min().map(|v| v + t.shift);
            s
        })
        .collect();
    Box::new(Rtsp { live, streams, metadata })
}

/// Read the beginning until all is known that a decoder or a muxer asks for. Nothing of it
/// is lost.
fn look(live: &mut Live, params: &mut [CodecParameters], describe: Describe) -> Result<()> {
    let start = Instant::now();
    params.iter_mut().filter(|p| p.media_type == MediaType::Video).for_each(describe);
    let mut seen = 0;
    loop {
        for p in live.ready.iter().skip(seen) {
            let c = &mut params[p.stream_index];
            if c.media_type == MediaType::Video && c.width == 0 && p.key {
                c.extradata = p.data.clone();
                describe(c);
                if c.width > 0 {
                    live.tracks[p.stream_index].headers = parameter_sets(c, &p.data);
                    c.extradata = live.tracks[p.stream_index].headers.clone();
                } else {
                    c.extradata.clear();
                }
            }
        }
        seen = live.ready.len();
        // The clocks of all streams, if they come soon.
        let mut missing = start.elapsed() < REPORT_SOON && (live.first.is_none() || !live.all_synced());
        for (i, c) in params.iter_mut().enumerate() {
            if c.media_type != MediaType::Video {
                live.tracks[i].payload.learned(c);
                missing |= c.codec_id == fffmpeg_core::CodecId::Aac && c.extradata.is_empty();
                continue;
            }
            missing |= c.width == 0;
            if !c.frame_rate.is_valid() || c.frame_rate.num == 0 {
                let mut times: Vec<i64> =
                    live.ready.iter().filter(|p| p.stream_index == i).filter_map(|p| p.pts).collect();
                if times.len() < PICTURES {
                    missing = true;
                    continue;
                }
                times.sort_unstable();
                // The median step: a lost picture does not count.
                let mut steps: Vec<i64> = times.windows(2).map(|w| w[1] - w[0]).filter(|s| *s > 0).collect();
                steps.sort_unstable();
                if let Some(&s) = steps.get(steps.len() / 2) {
                    let rate = live.tracks[i].clock as f64 / s as f64;
                    c.frame_rate = usual_rate(rate).unwrap_or_else(|| Rational::new(live.tracks[i].clock as i64, s));
                }
            }
        }
        if !missing || start.elapsed() >= LOOK {
            break;
        }
        match live.step() {
            Ok(true) => {}
            Ok(false) => break,
            // What has arrived is handed out first.
            Err(e) if !live.ready.is_empty() => {
                live.failed = Some(e);
                break;
            }
            Err(e) => return Err(e),
        }
    }
    for (i, _) in params.iter().enumerate().filter(|(_, c)| c.media_type == MediaType::Video && c.width == 0) {
        warning!("rtsp: neither the description nor the first seconds of stream {i} have the headers of the video");
    }
    Ok(())
}

/// The parameter sets at the beginning of a picture.
fn parameter_sets(p: &CodecParameters, picture: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for n in fffmpeg_core::h26x::annexb_nals(picture) {
        let is_one = match (p.codec_id, n.first()) {
            (fffmpeg_core::CodecId::H264, Some(h)) => matches!(h & 31, 7 | 8),
            (_, Some(h)) => (32..=34).contains(&(h >> 1 & 63)),
            _ => false,
        };
        if is_one {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(n);
        }
    }
    out
}

impl Demuxer for Rtsp {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn duration(&self) -> Option<i64> {
        None
    }
    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(mut p) = self.live.ready.pop_front() {
                self.live.running = true;
                let t = &mut self.live.tracks[p.stream_index];
                p.pts = p.pts.map(|v| v + t.shift);
                if self.streams[p.stream_index].media_type() == MediaType::Audio {
                    // (a stream that was moved back does not run backwards)
                    let at = p.pts.unwrap_or(0).max(t.dts.map_or(i64::MIN, |d| d + 1));
                    (p.pts, p.dts, t.dts) = (Some(at), Some(at), Some(at));
                }
                return Ok(p);
            }
            if let Some(e) = self.live.failed.take() {
                return Err(e);
            }
            if !self.live.step()? {
                self.live.over = true;
                return Err(Error::Eof);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls() {
        let c = |b, c| control_url(b, Some(c));
        assert_eq!(c("rtsp://h/live", "trackID=1"), "rtsp://h/live/trackID=1");
        assert_eq!(c("rtsp://h/live/", "trackID=1"), "rtsp://h/live/trackID=1");
        assert_eq!(c("rtsp://h/live?ch=1", "track1"), "rtsp://h/live?ch=1/track1");
        assert_eq!(c("rtsp://h/live/", "rtsp://h/other"), "rtsp://h/other");
        assert_eq!(c("rtsp://h/live/", "*"), "rtsp://h/live/");
        assert_eq!(control_url("rtsp://h/live", None), "rtsp://h/live");
    }

    #[test]
    fn options() {
        let get = |pairs: &[(&str, &str)], tls| {
            let mut o = fffmpeg_core::Options::new();
            pairs.iter().for_each(|(k, v)| o.set(*k, *v));
            Options::parse(&o, tls).map(|o| o.lower)
        };
        use Lower::*;
        assert_eq!(get(&[], false).unwrap(), [Udp, Tcp]);
        assert_eq!(get(&[("rtsp_flags", "prefer_tcp")], false).unwrap(), [Tcp, Udp]);
        assert_eq!(get(&[("rtsp_transport", "tcp")], false).unwrap(), [Tcp]);
        assert_eq!(get(&[("rtsp_transport", "tcp+udp")], false).unwrap(), [Udp, Tcp]);
        assert_eq!(get(&[], true).unwrap(), [Tcp]);
        assert_eq!(get(&[("rtsp_transport", "udp_multicast")], false).unwrap(), [Multicast]);
        assert_eq!(get(&[("rtsp_transport", "http")], false).unwrap(), [Tcp]);
        assert_eq!(get(&[("allowed_media_types", "video")], false).unwrap(), [Udp, Tcp]);
        let wish = |t, lower: &[Lower]| choose(t, lower).map(|(l, _)| l);
        let group = "RTP/AVP/UDP;multicast, RTP/AVP/TCP;unicast;interleaved=0-1";
        assert_eq!(wish(group, &[Udp, Tcp]), Some(Tcp));
        assert_eq!(wish(group, &[Tcp, Multicast]), Some(Multicast));
        assert_eq!(wish("RTP/AVP;multicast;client_port=1-2", &[Udp, Tcp]), None);
        assert_eq!(wish("RTP/AVP;unicast;client_port=1-2", &[Udp, Multicast]), Some(Udp));
        assert_eq!(wish("RTP/AVP;unicast;client_port=1-2", &[Multicast]), None);
        for bad in [
            [("rtsp_transport", "carrier_pigeon")],
            [("rtsp_transport", "http+tcp")],
            [("rtsp_flags", "satip_raw")],
            [("allowed_media_types", "smell")],
            [("max_delay", "x")],
        ] {
            assert!(get(&bad, false).is_err());
        }
        assert!(get(&[("rtsp_transport", "udp")], true).is_err());
    }

    #[test]
    fn transports() {
        let both = [Lower::Udp, Lower::Tcp];
        let c = |w, allowed: &[Lower]| choose(w, allowed).map(|(l, w)| (l, w.len()));
        assert_eq!(c("RTP/AVP;unicast;client_port=5000-5001", &both), Some((Lower::Udp, 37)));
        let two = "RTP/AVP;multicast;client_port=1-2, RTP/AVP/TCP;unicast;interleaved=0-1";
        assert_eq!(c(two, &both), Some((Lower::Tcp, 35)));
        assert_eq!(c(two, &both[..1]), None);
        for bad in ["", "RTP/AVP;unicast", "RTP/SAVP/TCP;unicast", ",,", "client_port=1-2"] {
            assert_eq!(c(bad, &both), None, "{bad}");
        }
    }

    #[test]
    fn rates() {
        let r = |v: f64| usual_rate(v).map(|r| (r.num, r.den));
        assert_eq!(r(90000.0 / 3003.0), Some((30000, 1001)));
        assert_eq!((r(90000.0 / 3000.0), r(25.02), r(12.5)), (Some((30, 1)), Some((25, 1)), None));
    }
}
