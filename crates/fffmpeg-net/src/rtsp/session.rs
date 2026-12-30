//! RTP without a server: `rtp://` addresses, and session descriptions in a file (`.sdp`).
//!
//! | option | meaning |
//! |---|---|
//! | `listen_timeout`, `timeout` | end after this silence: seconds, or microseconds (default 10 s; 0: never) |
//! | `localaddr` | the interface for multicast, or the address to receive on |
//! | `reorder_queue_size`, `max_delay`, `buffer_size`, `allowed_media_types` | as for RTSP |
use super::keys::{self, Keys};
use super::payload::Payload;
use super::{demuxer, look, rtp, sdp, Back, Describe, Live, Options, Pair, Pump, Track};
use crate::log::{verbose, warning};
use fffmpeg_core::io::{interrupted, url_scheme};
use fffmpeg_core::{Demuxer, Error, Input, Metadata, ProbeData, Result};
use std::io::{self, Read};
use std::net::{IpAddr, ToSocketAddrs};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

/// Without a limit of the user's: longer than any server needs for the first picture.
const SILENCE: Duration = Duration::from_secs(30);

/// A description is a page of text.
const LARGEST: u64 = 1 << 20;

pub fn probe_sdp(p: &ProbeData) -> u32 {
    let head = String::from_utf8_lossy(&p.buf[..p.buf.len().min(4096)]);
    let mut lines = head.lines();
    let first = lines.next().is_some_and(|l| l.trim_end() == "v=0");
    match first && lines.any(|l| l.starts_with("m=")) {
        true => 100,
        // (some leave out what they think is of no use)
        false if head.starts_with("m=") && head.contains(" RTP/AVP") => 50,
        false => 0,
    }
}

pub fn probe_rtp(p: &ProbeData) -> u32 {
    if matches!(url_scheme(p.filename).as_deref(), Some("rtp" | "srtp")) {
        100
    } else {
        0
    }
}

fn limit(options: &fffmpeg_core::Options, o: &Options) -> Result<Option<Duration>> {
    let Some(v) = options.get("listen_timeout") else {
        return Ok(o.link.rw_timeout.or(Some(Duration::from_secs(10))));
    };
    let s: f64 =
        v.trim().parse().map_err(|_| Error::arg(format!("rtp: invalid value '{v}' for option 'listen_timeout'")))?;
    Ok(Duration::try_from_secs_f64(s).ok().filter(|t| !t.is_zero()))
}

/// Is `filter_src` among the flags? Others there are not known here.
fn filtered(options: &fffmpeg_core::Options, key: &str) -> Result<bool> {
    let mut found = false;
    for f in options.get(key).unwrap_or("").split(['+', '|']).filter(|f| !f.is_empty() && *f != "0") {
        match f {
            "filter_src" => found = true,
            other => return Err(Error::Unsupported(format!("rtp: the flag '{other}' of -{key}"))),
        }
    }
    Ok(found)
}

fn local(options: &fffmpeg_core::Options) -> Result<Option<IpAddr>> {
    let Some(v) = options.get("localaddr") else { return Ok(None) };
    v.parse().map(Some).map_err(|_| Error::arg(format!("rtp: invalid address '{v}' for option 'localaddr'")))
}

/// Wait for the first packet.
fn first(live: &mut Live) -> Result<()> {
    while live.first.is_none() {
        if !live.step()? {
            return Err(Error::Io(io::Error::new(io::ErrorKind::UnexpectedEof, "rtp: nothing arrived")));
        }
    }
    Ok(())
}

pub fn open_sdp(mut input: Input, options: &fffmpeg_core::Options, describe: Describe) -> Result<Box<dyn Demuxer>> {
    let mut o = Options::parse(options, false)?;
    // (here it is not about a connection)
    o.link.rw_timeout = limit(options, &o)?;
    let filtered = filtered(options, "sdp_flags")?;
    let local = local(options)?;
    let mut text = Vec::new();
    Read::by_ref(&mut input).take(LARGEST).read_to_end(&mut text)?;
    drop(input);
    let session = sdp::parse(&String::from_utf8_lossy(&text));
    let (mut tracks, mut params, mut from) = (Vec::new(), Vec::new(), Vec::new());
    let mut keys = Vec::new();
    for m in &session.media {
        if o.unwanted.contains(&m.kind.as_str()) || tracks.len() > 100 {
            continue;
        }
        let (payload, p) = match Payload::new(m) {
            Ok(r) => r,
            Err(e) => {
                warning!("{e} is left out");
                continue;
            }
        };
        let key = match keys::of_media(m) {
            Ok(k) => k,
            Err(e) => {
                warning!("{e}: a stream is left out");
                continue;
            }
        };
        let to = m.address.or(session.address).unwrap_or([127, 0, 0, 1].into());
        if m.port == 0 {
            warning!("rtp: a stream without a port is left out");
            continue;
        }
        let ports = (m.port, m.report_port.unwrap_or(m.port.wrapping_add(1).max(1)));
        // (the same port for both: reports are told by their type)
        let ports = if ports.0 == ports.1 { (ports.0, 0) } else { ports };
        let pair = Pair::at(to, ports, local, &o)?;
        if filtered {
            from.extend(if m.sources.is_empty() { &session.sources } else { &m.sources });
        }
        let n = tracks.len() as u8 * 2;
        tracks.push(Track::new(m, payload, &p, (n, n + 1), Some(pair), &o));
        params.push(p);
        keys.push(key);
    }
    if tracks.is_empty() {
        return Err(Error::invalid("rtp: the description has no stream that we can read"));
    }
    verbose!("rtp: waiting for {} streams", tracks.len());
    open(tracks, params, (from, keys), session.name, &o, describe)
}

/// Streams that come by another way than sockets of ours: `data` has twice the number of a stream
/// and its packet, or one more and a report; `back` takes our reports, and is dropped at the end.
pub(crate) fn open_fed(
    media: &[sdp::Media],
    data: Receiver<(u8, Vec<u8>)>,
    back: Back,
    options: &fffmpeg_core::Options,
    describe: Describe,
) -> Result<Box<dyn Demuxer>> {
    let mut o = Options::parse(options, false)?;
    // (what is asked for again takes its time)
    if options.get("max_delay").is_none() {
        o.max_delay = Duration::from_millis(400);
    }
    let (mut tracks, mut params) = (Vec::new(), Vec::new());
    for m in media {
        let (payload, p) = Payload::new(m)?;
        let n = tracks.len() as u8 * 2;
        let mut t = Track::new(m, payload, &p, (n, n + 1), None, &o);
        t.order = super::rtp::Order::new(o.max_delay, o.queue);
        tracks.push(t);
        params.push(p);
    }
    let pump = Pump { data, stop: Default::default(), thread: None };
    let mut live = Live::new(None, Some(pump), tracks, o.link.rw_timeout.or(Some(SILENCE)));
    live.back = Some(back);
    first(&mut live)?;
    look(&mut live, &mut params, describe)?;
    Ok(demuxer(live, params, Metadata::new()))
}

fn open(
    tracks: Vec<Track>,
    mut params: Vec<fffmpeg_core::CodecParameters>,
    (from, keys): (Vec<IpAddr>, Vec<Option<Keys>>),
    title: String,
    o: &Options,
    describe: Describe,
) -> Result<Box<dyn Demuxer>> {
    let pairs: Vec<&Pair> = tracks.iter().filter_map(|t| t.pair.as_ref()).collect();
    let pump = Pump::start(&pairs, from, keys)?;
    let mut live = Live::new(None, Some(pump), tracks, o.link.rw_timeout);
    first(&mut live)?;
    look(&mut live, &mut params, describe)?;
    let mut metadata = Metadata::new();
    if !matches!(title.as_str(), "" | "-" | "No Name") {
        metadata.set("title", title);
    }
    Ok(demuxer(live, params, metadata))
}

/// Opens the demuxer for MPEG-TS, which is not part of this crate.
pub type OpenTs = fn(Input, &fffmpeg_core::Options) -> Result<Box<dyn Demuxer>>;

/// `rtp://address:port`: only for what has a fixed payload type, as the packets do not say
/// more.
pub fn open_rtp(
    input: Input,
    options: &fffmpeg_core::Options,
    describe: Describe,
    ts: OpenTs,
) -> Result<Box<dyn Demuxer>> {
    let url = input.name().to_string();
    let a = super::out::Address::parse(&url, options)?;
    let keys = keys::of_url(&url, options, "in")?;
    let mut options = options.clone();
    for (k, v) in &a.query {
        options.set(k.as_str(), v.as_str());
    }
    let mut o = Options::parse(&options, false)?;
    o.link.rw_timeout = limit(&options, &o)?;
    let only_from = filtered(&options, "rtp_flags")?;
    let to = match a.host.as_str() {
        "" => IpAddr::from([0, 0, 0, 0]),
        host => {
            let mut all: Vec<IpAddr> = (host, a.port)
                .to_socket_addrs()
                .map_err(|e| crate::udp::io_error(&url, "could not resolve the host", e))?
                .map(|a| a.ip())
                .collect();
            all.sort_by_key(|a| !a.is_ipv4());
            *all.first().ok_or_else(|| Error::arg(format!("{url}: no address for '{host}'")))?
        }
    };
    // An address that is not ours is the one of the sender: the data comes to all of ours.
    let from = if only_from && !to.is_multicast() && !to.is_unspecified() { vec![to] } else { Vec::new() };
    let pair = Pair::at(to, (a.local_port.unwrap_or(a.port), a.report_port()), a.local, &o)?;
    let pump = Pump::start(&[&pair], from, vec![keys])?;
    // The first packet says what it is.
    let start = Instant::now();
    let (h, packet) = loop {
        match pump.data.recv_timeout(Duration::from_millis(100)) {
            Ok((0, d)) => {
                if let Some((h, _)) = rtp::parse(&d).filter(|_| !(200..=207).contains(&d[1])) {
                    break (h, d);
                }
            }
            _ if interrupted() => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "rtp: stopped").into()),
            _ if o.link.rw_timeout.is_some_and(|t| start.elapsed() >= t) => {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "rtp: timed out waiting for data").into())
            }
            _ => {}
        }
    };
    let Some((name, clock, channels)) = sdp::fixed(h.payload) else {
        return Err(Error::invalid(format!(
            "payload type {} says nothing about what it is: rtp:// needs the session description of the sender \
             (-sdp_file there), and that file as the input",
            h.payload
        )));
    };
    verbose!("rtp: payload type {}, {name}", h.payload);
    if name == "MP2T" {
        let mut order = rtp::Order::new(o.max_delay, o.queue);
        order.push(h.seq, packet, Instant::now());
        let r =
            Ts { pump, _pair: pair, order, left: Vec::new(), at: 0, limit: o.link.rw_timeout, heard: Instant::now() };
        return ts(Input::from_reader(Box::new(Reader(std::sync::Mutex::new(r))), &url), &options);
    }
    let m = sdp::Media {
        kind: "audio".into(),
        payload: h.payload,
        encoding: name.into(),
        clock,
        channels,
        ..Default::default()
    };
    let (payload, p) = Payload::new(&m)?;
    let mut track = Track::new(&m, payload, &p, (0, 1), Some(pair), &o);
    track.order.push(h.seq, packet, Instant::now());
    (track.ssrc, track.heard) = (h.ssrc, Some(Instant::now()));
    let mut live = Live::new(None, Some(pump), vec![track], o.link.rw_timeout);
    let mut params = vec![p];
    first(&mut live)?;
    look(&mut live, &mut params, describe)?;
    Ok(demuxer(live, params, Metadata::new()))
}

/// A transport stream (RFC 2250) without its packets.
struct Ts {
    pump: Pump,
    /// (keeps the sockets)
    _pair: Pair,
    order: rtp::Order,
    left: Vec<u8>,
    at: usize,
    limit: Option<Duration>,
    heard: Instant,
}

impl Ts {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            if self.at < self.left.len() {
                let n = buf.len().min(self.left.len() - self.at);
                buf[..n].copy_from_slice(&self.left[self.at..self.at + n]);
                self.at += n;
                return Ok(n);
            }
            if let Some((p, _)) = self.order.pop(Instant::now()) {
                if let Some((_, at)) = rtp::parse(&p) {
                    (self.left, self.at) = (p[at].to_vec(), 0);
                }
                continue;
            }
            if interrupted() {
                return Ok(0);
            }
            let wait = Duration::from_millis(if self.order.is_waiting() { 5 } else { 100 });
            match self.pump.data.recv_timeout(wait) {
                Ok((0, d)) => {
                    self.heard = Instant::now();
                    if let Some((h, _)) = rtp::parse(&d).filter(|(h, _)| h.payload == 33) {
                        self.order.push(h.seq, d, self.heard);
                    }
                }
                // the sender says goodbye
                Ok((_, d)) if rtp::parse_rtcp(&d).1 && !self.order.is_waiting() => return Ok(0),
                Ok(_) => {}
                Err(_) if self.limit.is_some_and(|t| self.heard.elapsed() >= t) => {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "rtp: timed out waiting for data"))
                }
                Err(_) => {}
            }
        }
    }
}

/// (the queue of a thread cannot be shared, and an input has to be)
struct Reader(std::sync::Mutex<Ts>);

impl Read for Reader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.get_mut().unwrap_or_else(|e| e.into_inner()).read(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes() {
        let p =
            |buf: &[u8], filename| (probe_sdp(&ProbeData { buf, filename }), probe_rtp(&ProbeData { buf, filename }));
        assert_eq!(p(b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\nm=audio 5004 RTP/AVP 0\r\n", "x"), (100, 0));
        assert_eq!(p(b"m=audio 5004 RTP/AVP 0\n", "x"), (50, 0));
        assert_eq!((p(b"v=0\nrest", "x"), p(b"", "rtp://h:1")), ((0, 0), (0, 100)));
    }
}
