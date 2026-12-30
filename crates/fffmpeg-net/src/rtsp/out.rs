//! Sending: `rtp://` (one stream per output), and to an RTSP server (ANNOUNCE and RECORD).
//! With `-rtsp_flags listen` it is the server (`serve.rs`).
//!
//! | option | meaning |
//! |---|---|
//! | `pkt_size` | largest RTP packet (default 1472, what fits an Ethernet frame) |
//! | `rtpflags` | `skip_rtcp`, `h264_mode0`, `send_bye`, `latm` |
//! | `payload_type`, `ssrc`, `seq` | numbers in the packets (`rtp`) |
//! | `rtp_timestamp` | RTP time of time 0 (default: random; ffmpeg has no such option) |
//! | `ttl` | for multicast (`rtp`, default 16) |
//! | `rtcp_port`, `local_rtpport`, `local_rtcpport`, `localaddr`, `buffer_size` | ports and socket (`rtp`) |
//! | `rtsp_transport`, `min_port`, `max_port`, `timeout`, `user_agent`, `tls_verify`, ... | as for the input (`rtsp`) |
//!
//! Options of `rtp` may stand in the query of the URL, too (`?rtcpport=...&ttl=...`).
use super::client::{interleaved, Client, Url};
use super::keys::{self, Keys};
use super::pack::Packer;
use super::send::{Clock, Flags, Sending};
use super::serve::{Serve, Wish};
use super::{bind_pair, control_url, failed, number_pair, sdp, transport_field, Lower, Options, Pair};
use crate::log::{verbose, warning};
use crate::udp;
use fffmpeg_core::{Error, MediaType, Metadata, Muxer, Output, Packet, Rational, Result, Stream};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

/// `rtp://host:port?key=value`
pub struct Address {
    pub host: String,
    pub port: u16,
    pub local: Option<IpAddr>,
    pub local_port: Option<u16>,
    local_report_port: Option<u16>,
    reports: Option<u16>,
    ttl: u32,
    size: Option<usize>,
    buffer: Option<usize>,
    /// The rest of the query.
    pub query: Vec<(String, String)>,
}

impl Address {
    pub fn parse(url: &str, options: &fffmpeg_core::Options) -> Result<Address> {
        let bad = |what: String| Error::arg(format!("{url}: {what}"));
        let rest = url.split_once("://").map_or("", |(_, r)| r);
        let (addr, query) = rest.split_once('?').unwrap_or((rest, ""));
        let addr = addr.split('/').next().unwrap_or(addr);
        let addr = addr.rsplit_once('@').map_or(addr, |(_, a)| a);
        let (host, port) = addr.rsplit_once(':').ok_or_else(|| bad("a port is required (rtp://host:port)".into()))?;
        let port: u16 = port.parse().ok().filter(|p| *p != 0).ok_or_else(|| bad("invalid port".into()))?;
        let host = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
        let mut a = Address {
            host: host.to_string(),
            port,
            local: None,
            local_port: None,
            local_report_port: None,
            reports: None,
            ttl: 16,
            size: None,
            buffer: None,
            query: Vec::new(),
        };
        let given = options.iter().map(|(k, v)| (k, v, false));
        let in_url = query.split('&').filter(|p| !p.is_empty()).map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, "1"));
            (k, v, true)
        });
        for (k, v, in_url) in given.chain(in_url) {
            // (-1 stands for the default)
            let number = |max: u32| -> Result<Option<u32>> {
                let n: Option<i64> = v.trim().parse().ok().filter(|n| (-1..=max as i64).contains(n));
                n.map(|n| u32::try_from(n).ok()).ok_or_else(|| bad(format!("invalid value '{v}' for option '{k}'")))
            };
            let a_port = || Ok::<_, Error>(number(65_535)?.filter(|p| *p > 0).map(|p| p as u16));
            match k {
                "rtcpport" | "rtcp_port" => a.reports = a_port()?,
                "localrtpport" | "local_rtpport" | "localport" => a.local_port = a_port()?,
                "localrtcpport" | "local_rtcpport" => a.local_report_port = a_port()?,
                "ttl" => a.ttl = number(255)?.unwrap_or(16),
                "pkt_size" => a.size = number(65_000)?.filter(|n| *n > 0).map(|n| n as usize),
                "buffer_size" => a.buffer = number(i32::MAX as u32)?.filter(|n| *n > 0).map(|n| n as usize),
                "localaddr" => {
                    a.local = Some(v.parse().map_err(|_| bad(format!("invalid address '{v}' for option '{k}'")))?)
                }
                // (no message with the URL, which has the key)
                _ if k.starts_with("srtp_") && in_url => {
                    return Err(Error::arg(format!("rtp: '{k}' has to be an option, not a part of the URL")))
                }
                "timeout" | "listen_timeout" | "reorder_queue_size" | "max_delay" if in_url => {
                    a.query.push((k.to_string(), v.to_string()))
                }
                _ if in_url => warning!("{url}: unknown rtp option '{k}' ignored"),
                _ => {}
            }
        }
        Ok(a)
    }

    /// Where reports go: the port after the one of the media.
    pub fn report_port(&self) -> u16 {
        self.reports.unwrap_or(self.port.checked_add(1).unwrap_or(self.port - 1))
    }
}

/// The way of `rtp://`.
struct Way {
    media: UdpSocket,
    reports: UdpSocket,
    to: SocketAddr,
    report_to: SocketAddr,
    /// Without what encryption adds.
    size: usize,
    keys: Option<Keys>,
}

impl Way {
    fn open(url: &str, options: &fffmpeg_core::Options) -> Result<Way> {
        let a = Address::parse(url, options)?;
        let keys = keys::of_url(url, options, "out")?;
        if a.host.is_empty() {
            return Err(Error::arg(format!("{url}: a host to send to is required")));
        }
        let to = udp::resolve(url, &a.host, a.port)?;
        let local = a.local.unwrap_or(super::any(to.ip()));
        let open = |port: Option<u16>| -> Result<UdpSocket> {
            let s = udp::socket(url, &to)?;
            udp::bind(url, &s, SocketAddr::new(local, port.unwrap_or(0)), false)?;
            if let Some(n) = a.buffer {
                let _ = s.set_send_buffer_size(n);
            }
            udp::to_group(url, &s, to.ip(), a.ttl, a.local)?;
            Ok(s.into())
        };
        Ok(Way {
            media: open(a.local_port)?,
            reports: open(a.local_report_port.or(a.local_port.and_then(|p| p.checked_add(1))))?,
            to,
            report_to: SocketAddr::new(to.ip(), a.report_port()),
            size: a.size.unwrap_or(packet_size(to.ip())).saturating_sub(if keys.is_some() {
                keys::OVERHEAD
            } else {
                0
            }),
            keys,
        })
    }

    fn send(&mut self, report: bool, b: &[u8]) -> Result<()> {
        let sealed = self.keys.as_mut().map(|k| k.protect(report, b));
        let b = sealed.as_deref().unwrap_or(b);
        match report {
            true => udp::send(&self.reports, b, self.report_to)?,
            false => udp::send(&self.media, b, self.to)?,
        }
        Ok(())
    }
}

/// What fits an Ethernet frame.
pub fn packet_size(to: IpAddr) -> usize {
    if to.is_ipv6() {
        1452
    } else {
        1472
    }
}

pub fn own_name() -> String {
    format!("{:08x}@fffmpeg", super::random())
}

struct Rtp {
    url: String,
    options: fffmpeg_core::Options,
    open: Option<(Way, Sending)>,
    clock: Clock,
    description: Option<String>,
    /// `None`: sound, which does not wait.
    hold: Option<Hold>,
}

fn is_address(url: &str) -> Result<()> {
    let scheme = url.split_once("://").map_or("", |(s, _)| s).to_ascii_lowercase();
    match scheme == "rtp" || scheme == "srtp" {
        true => Ok(()),
        false => Err(Error::arg(format!("{url}: RTP is sent to an address, rtp://host:port"))),
    }
}

/// `-f rtp`
pub fn rtp_muxer(out: Output, options: &fffmpeg_core::Options) -> Result<Box<dyn Muxer>> {
    let url = out.name().to_string();
    is_address(&url)?;
    Address::parse(&url, options)?;
    keys::of_url(&url, options, "out")?;
    Flags::parse(options)?;
    Ok(Box::new(Rtp {
        url,
        options: options.clone(),
        open: None,
        clock: Clock::default(),
        description: None,
        hold: None,
    }))
}

impl Muxer for Rtp {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let [s] = streams else {
            return Err(Error::arg("Only one stream supported in the RTP muxer"));
        };
        let way = Way::open(&self.url, &self.options)?;
        let flags = Flags::parse(&self.options)?;
        let given = match self.options.get("payload_type").map(|v| v.trim().parse::<i64>()) {
            None | Some(Ok(-1)) => None,
            Some(Ok(n @ 0..=127)) => Some(n as u8),
            _ => return Err(Error::arg("rtp: payload_type is a number from 0 to 127")),
        };
        let number = given.unwrap_or(if s.media_type() == MediaType::Video { 96 } else { 97 });
        let packer = Packer::new(&s.params, number, given.is_some(), way.size, flags)?;
        // Only what differs from the rule is written down.
        let mut more = String::new();
        if way.report_to.port() != way.to.port().wrapping_add(1) {
            more = format!("a=rtcp:{}\r\n", way.report_to.port());
        }
        more += &keys::describe(&self.options);
        let media = packer.describe(way.to.port(), &more);
        self.description = Some(sdp::write(metadata.get_ci("title").unwrap_or(""), Some(way.to.ip()), &media));
        let name = self.options.get("cname").map_or_else(own_name, str::to_string);
        self.hold = (s.media_type() == MediaType::Video).then(Hold::default);
        self.open = Some((way, Sending::new(packer, flags, &name).numbered(&self.options)?));
        Ok(())
    }

    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let Some((way, sending)) = &mut self.open else { return Ok(()) };
        let clock = &mut self.clock;
        let mut go = |p: &Packet| sending.write(p, clock, &mut |report, b| way.send(report, b));
        match &mut self.hold {
            Some(h) => h.alone(p, &mut go),
            None => go(p),
        }
    }

    fn write_trailer(&mut self) -> Result<()> {
        let Some((way, sending)) = &mut self.open else { return Ok(()) };
        for p in self.hold.take().map(|h| h.queue).unwrap_or_default() {
            sending.write(&p, &mut self.clock, &mut |report, b| way.send(report, b))?;
        }
        sending.end(&mut self.clock, &mut |report, b| way.send(report, b))
    }

    fn time_base(&self, _: usize) -> Option<Rational> {
        self.open.as_ref().map(|(_, s)| Rational::new(1, s.packer.clock as i64))
    }

    fn description(&self) -> Option<String> {
        self.description.clone()
    }
}

/// `rtp://` as the target of a stream of bytes.
pub fn refuse_output(url: &str, _: &fffmpeg_core::Options) -> Result<Output> {
    Err(Error::arg(format!("{url}: use -f rtp for one stream, or -f rtp_mpegts for a transport stream")))
}

/// Where the MPEG-TS muxer writes to for `-f rtp_mpegts`: whole packets, in RTP (RFC 2250).
pub fn open_ts_output(url: &str, options: &fffmpeg_core::Options) -> Result<Output> {
    is_address(url)?;
    let way = Way::open(url, options)?;
    let size = ((way.size.max(200) - 12) / 188).max(1) * 188;
    let w = TsWriter {
        way,
        size,
        buf: Vec::new(),
        seq: super::random() as u16,
        ssrc: super::random(),
        base: super::random(),
        start: Instant::now(),
        since: Instant::now(),
    };
    Ok(Output::buffered(Box::new(w), 0, url))
}

struct TsWriter {
    way: Way,
    size: usize,
    buf: Vec<u8>,
    seq: u16,
    ssrc: u32,
    base: u32,
    start: Instant,
    since: Instant,
}

impl TsWriter {
    fn send(&mut self, all: bool) -> io::Result<()> {
        while self.buf.len() >= self.size || all && !self.buf.is_empty() {
            let n = self.size.min(self.buf.len());
            let time = self.base.wrapping_add((self.start.elapsed().as_micros() * 9 / 100) as u32);
            let mut b = vec![0x80, 33];
            b.extend_from_slice(&self.seq.to_be_bytes());
            b.extend_from_slice(&time.to_be_bytes());
            b.extend_from_slice(&self.ssrc.to_be_bytes());
            b.extend(self.buf.drain(..n));
            self.seq = self.seq.wrapping_add(1);
            self.way.send(false, &b).map_err(crate::to_io)?;
            self.since = Instant::now();
        }
        Ok(())
    }
}

impl Write for TsWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.is_empty() {
            self.since = Instant::now();
        }
        self.buf.extend_from_slice(data);
        // A slow stream does not wait for a full packet.
        let late = self.since.elapsed() > Duration::from_millis(20) && self.buf.len().is_multiple_of(188);
        self.send(late)?;
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.send(true)
    }
}

impl Drop for TsWriter {
    fn drop(&mut self) {
        let _ = self.send(true);
    }
}

/// Holds pictures back until the sound of their time leaves, too.
///
/// Servers and receivers such as MediaMTX go by when packets arrive, not by the reports: they take
/// a key picture for one that is shown at once. With B pictures it is sent some pictures ahead of
/// its time, and whoever plays the stream from there hears the sound that much too late.
#[derive(Default)]
struct Hold {
    queue: VecDeque<Packet>,
    /// The most that a picture was sent ahead of its time so far, in seconds. 0: nothing is held.
    /// (The key picture alone is not enough: measured with MediaMTX. The picture after it, which
    /// shows how many B pictures there are, has come before the first one leaves.)
    lead: f64,
}

/// More than the reordering of pictures explains.
const LEAD: f64 = 1.0;
/// The sound may be this much behind before the pictures go without it.
const SILENT: f64 = 0.3;

impl Hold {
    fn at(p: &Packet) -> f64 {
        p.dts.or(p.pts).unwrap_or(0) as f64 * p.time_base.num as f64 / p.time_base.den.max(1) as f64
    }

    /// The same for pictures whose sound has an output of its own: that comes in step with them, so
    /// their own times tell how late it is. (GStreamer's `sdpdemux` goes by when packets arrive.)
    fn alone(&mut self, p: &Packet, go: &mut dyn FnMut(&Packet) -> Result<()>) -> Result<()> {
        self.ahead(p);
        if self.lead == 0.0 {
            return go(p);
        }
        self.queue.push_back(p.clone());
        let until = Hold::at(p) - self.lead + 0.0005;
        while let Some(q) = self.queue.pop_front_if(|q| Hold::at(q) <= until) {
            go(&q)?;
        }
        Ok(())
    }

    fn ahead(&mut self, p: &Packet) {
        if let (Some(pts), Some(dts)) = (p.pts, p.dts) {
            let l = (pts - dts) as f64 * p.time_base.num as f64 / p.time_base.den.max(1) as f64;
            if l <= LEAD {
                self.lead = self.lead.max(l);
            }
        }
    }

    /// What goes out now that `p` has come, in this order.
    fn next(&mut self, p: &Packet, video: bool, go: &mut dyn FnMut(&Packet) -> Result<()>) -> Result<()> {
        if video {
            self.ahead(p);
        }
        let lead = self.lead;
        if lead == 0.0 {
            return go(p);
        }
        // (half a millisecond for what the clocks round)
        let until = if video { Hold::at(p) - lead - SILENT } else { Hold::at(p) - lead + 0.0005 };
        if video {
            self.queue.push_back(p.clone());
        }
        while let Some(q) = self.queue.pop_front_if(|q| Hold::at(q) <= until) {
            go(&q)?;
        }
        if video {
            return Ok(());
        }
        go(p)
    }
}

/// The connection to a server that takes our streams.
struct Session {
    client: Client,
    tracks: Vec<(Sending, u8, Option<Pair>)>,
    looked: Instant,
    /// Packets for the control connection.
    frames: Vec<u8>,
}

struct Record {
    url: Url,
    options: Options,
    flags: Flags,
    size: Option<usize>,
    session: Option<Session>,
    clock: Clock,
    hold: Hold,
    /// The streams that others are held back for, and those that are.
    video: Vec<bool>,
}

/// `-f rtsp`
pub fn rtsp_muxer(out: Output, options: &fffmpeg_core::Options) -> Result<Box<dyn Muxer>> {
    let url = Url::parse(out.name())?;
    let o = Options::parse(options, url.tls)?;
    if o.lower.contains(&Lower::Multicast) && !o.listen {
        return Err(Error::Unsupported(
            "rtsp: sending to a server by multicast (players can be served so: -rtsp_flags listen)".into(),
        ));
    }
    let size = match options.get("pkt_size").map(|v| (v, v.trim().parse::<i64>())) {
        None | Some((_, Ok(-1))) => None,
        Some((_, Ok(n @ 100..=65_000))) => Some(n as usize),
        Some((v, _)) => return Err(Error::arg(format!("rtsp: invalid value '{v}' for option 'pkt_size'"))),
    };
    let flags = Flags::parse(options)?;
    if o.listen {
        let multicast = if o.lower.contains(&Lower::Multicast) { Some(Wish::parse(options)?) } else { None };
        return Ok(Box::new(Serve::new(url, o, flags, size, options, multicast)));
    }
    Ok(Box::new(Record {
        url,
        options: o,
        flags,
        size,
        session: None,
        clock: Clock::default(),
        hold: Hold::default(),
        video: Vec::new(),
    }))
}

/// All streams, and their part of the description. Each is called `streamid=` and its number.
pub fn packers(streams: &[Stream], size: usize, flags: Flags) -> Result<(Vec<Packer>, String)> {
    let (mut packers, mut media) = (Vec::new(), String::new());
    for (i, s) in streams.iter().enumerate() {
        let number = u8::try_from(96 + i).ok().filter(|n| *n < 128);
        let number = number.ok_or_else(|| Error::arg("rtsp: too many streams"))?;
        let p = Packer::new(&s.params, number, false, size, flags)?;
        media += &p.describe(0, &format!("a=control:streamid={i}\r\n"));
        packers.push(p);
    }
    Ok((packers, media))
}

impl Record {
    /// `None`: the server does not want this transport.
    fn begin(&self, streams: &[Stream], title: &str, lower: Lower) -> Result<Option<Session>> {
        let o = &self.options;
        let mut client = Client::connect(self.url.clone(), o)?;
        let server = client.link.peer()?.ip().to_canonical();
        let size = self.size.unwrap_or(packet_size(server));
        let (packers, media) = packers(streams, size, self.flags)?;
        client.options()?;
        let uri = self.url.plain.clone();
        let text = sdp::write(title, Some(server), &media);
        let a = client.request_with("ANNOUNCE", &uri, &[("Content-Type", "application/sdp".into())], &text)?;
        if a.status != 200 {
            return Err(failed("ANNOUNCE", &a));
        }
        let mut tracks = Vec::new();
        for (i, packer) in packers.into_iter().enumerate() {
            let n = i as u8 * 2;
            let (mut pair, mut channel) = (None, n);
            let wish = match lower {
                Lower::Udp => {
                    let p = pair.insert(bind_pair(server, o)?);
                    let port = p.media.local_addr()?.port();
                    format!("RTP/AVP/UDP;unicast;client_port={port}-{};mode=record", port + 1)
                }
                _ => format!("RTP/AVP/TCP;unicast;interleaved={n}-{};mode=record", n + 1),
            };
            let to = control_url(&uri, Some(&format!("streamid={i}")));
            let a = client.request("SETUP", &to, &[("Transport", wish)])?;
            if a.status == 461 {
                return Ok(None);
            }
            if a.status != 200 {
                return Err(failed("SETUP", &a));
            }
            let t = a.header("Transport").unwrap_or("").to_string();
            match &mut pair {
                None => {
                    if let Some((c, _)) = transport_field(&t, "interleaved").and_then(number_pair) {
                        channel = c.min(254) as u8;
                    }
                }
                Some(p) => {
                    let ip = transport_field(&t, "source").and_then(|s| s.parse::<IpAddr>().ok());
                    let ip = ip.filter(|s| !s.is_unspecified()).unwrap_or(server);
                    let ports = transport_field(&t, "server_port").and_then(number_pair);
                    let (a, b) = ports.ok_or_else(|| Error::invalid("rtsp: the server names no port to send to"))?;
                    p.to = Some((SocketAddr::new(ip, a), SocketAddr::new(ip, b)));
                }
            }
            tracks.push((Sending::new(packer, self.flags, &own_name()), channel, pair));
        }
        let a = client.request("RECORD", &uri, &[("Range", "npt=0.000-".into())])?;
        if a.status != 200 {
            return Err(failed("RECORD", &a));
        }
        verbose!("rtsp: sending {} streams over {lower:?}", tracks.len());
        Ok(Some(Session { client, tracks, looked: Instant::now(), frames: Vec::new() }))
    }
}

impl Session {
    /// What the server has to say: mostly nothing. An error if it has gone.
    fn look(&mut self) -> Result<()> {
        if self.looked.elapsed() < Duration::from_millis(100) {
            return Ok(());
        }
        self.looked = Instant::now();
        self.client.keep_alive()?;
        loop {
            match self.client.data(None) {
                Ok(Some(_)) => {}
                Ok(None) => return Ok(()),
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                    return Err(
                        io::Error::new(io::ErrorKind::BrokenPipe, "rtsp: the server closed the connection").into()
                    )
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    fn each(
        &mut self,
        i: usize,
        clock: &mut Clock,
        go: impl FnOnce(&mut Sending, &mut Clock, super::send::Send) -> Result<()>,
    ) -> Result<()> {
        let Some((sending, channel, pair)) = self.tracks.get_mut(i) else { return Ok(()) };
        let frames = &mut self.frames;
        go(sending, clock, &mut |report, b| {
            match pair {
                None => interleaved(*channel + report as u8, b, frames),
                Some(p) => {
                    if let Some((media, reports)) = p.to {
                        let (s, to) = if report { (&p.reports, reports) } else { (&p.media, media) };
                        udp::send(s, b, to)?;
                    }
                }
            }
            Ok(())
        })?;
        if !self.frames.is_empty() {
            self.client.send_frames(&self.frames)?;
            self.frames.clear();
        }
        Ok(())
    }
}

impl Muxer for Record {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let title = metadata.get_ci("title").unwrap_or("");
        self.video = streams.iter().map(|s| s.media_type() == MediaType::Video).collect();
        for &lower in &self.options.lower {
            if let Some(s) = self.begin(streams, title, lower)? {
                self.session = Some(s);
                return Ok(());
            }
            verbose!("rtsp: the server does not take {lower:?}");
        }
        Err(Error::Unsupported("rtsp: the server does not take the transport".into()))
    }

    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let Some(s) = &mut self.session else { return Ok(()) };
        s.look()?;
        let clock = &mut self.clock;
        let mut go = |p: &Packet| s.each(p.stream_index, clock, |sending, clock, send| sending.write(p, clock, send));
        match self.video.get(p.stream_index) {
            Some(&video) if self.video.contains(&!video) => self.hold.next(p, video, &mut go),
            _ => go(p),
        }
    }

    fn write_trailer(&mut self) -> Result<()> {
        let Some(mut s) = self.session.take() else { return Ok(()) };
        for p in std::mem::take(&mut self.hold.queue) {
            s.each(p.stream_index, &mut self.clock, |sending, clock, send| sending.write(&p, clock, send))?;
        }
        for i in 0..s.tracks.len() {
            s.each(i, &mut self.clock, |sending, clock, send| sending.end(clock, send))?;
        }
        s.client.teardown();
        Ok(())
    }

    fn time_base(&self, stream: usize) -> Option<Rational> {
        let (sending, ..) = self.session.as_ref()?.tracks.get(stream)?;
        Some(Rational::new(1, sending.packer.clock as i64))
    }
}

impl Drop for Record {
    fn drop(&mut self) {
        if let Some(s) = &mut self.session {
            s.client.teardown();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_wait_for_the_sound() {
        let make = |stream_index, pts, dts| Packet {
            stream_index,
            pts: Some(pts),
            dts: Some(dts),
            time_base: Rational::new(1, 1000),
            ..Default::default()
        };
        let order = |packets: &[Packet]| {
            let (mut h, mut out) = (Hold::default(), Vec::new());
            for p in packets {
                let mut go = |p: &Packet| {
                    out.push((p.stream_index, p.dts.unwrap()));
                    Ok(())
                };
                h.next(p, p.stream_index == 0, &mut go).unwrap();
            }
            (out, h.queue.len())
        };
        // the key picture is shown at 80: it leaves with the sound of that time
        let all: Vec<Packet> = (0..5).flat_map(|i| [make(0, i * 40 + 80, i * 40), make(1, i * 40, i * 40)]).collect();
        let want = vec![(1, 0), (1, 40), (0, 0), (1, 80), (0, 40), (1, 120), (0, 80), (1, 160)];
        assert_eq!(order(&all), (want, 2));
        // the sound ends: the pictures do not wait for ever
        let alone: Vec<Packet> = (0..20).map(|i| make(0, i * 40 + 80, i * 40)).collect();
        assert_eq!(order(&alone).0.last(), Some(&(0, 360)));
        // the second picture is further ahead: the first one waits for it, too
        let mut more = all.clone();
        more[2].pts = Some(160);
        assert_eq!(order(&more).0[..5], [(1, 0), (1, 40), (1, 80), (0, 0), (1, 120)]);
        // without B pictures nothing waits
        let plain: Vec<Packet> = (0..3).flat_map(|i| [make(0, i * 40, i * 40), make(1, i * 40, i * 40)]).collect();
        assert_eq!(order(&plain), (vec![(0, 0), (1, 0), (0, 40), (1, 40), (0, 80), (1, 80)], 0));
        // pictures without their sound: each when it is shown at the earliest
        let (mut h, mut out) = (Hold::default(), Vec::new());
        for i in 0..5 {
            let mut now = Vec::new();
            h.alone(&make(0, i * 40 + 80, i * 40), &mut |p| {
                now.push(p.dts.unwrap());
                Ok(())
            })
            .unwrap();
            out.push(now);
        }
        assert_eq!((out, h.queue.len()), (vec![vec![], vec![], vec![0], vec![40], vec![80]], 2));
    }

    #[test]
    fn addresses() {
        let o = fffmpeg_core::Options::new();
        let a = Address::parse("rtp://[ff02::1]:5004?ttl=3&rtcpport=6000&pkt_size=1200", &o).unwrap();
        assert_eq!((a.host.as_str(), a.port, a.report_port(), a.ttl, a.size), ("ff02::1", 5004, 6000, 3, Some(1200)));
        let a = Address::parse("rtp://@:65535?timeout=5&ttl=-1", &o).unwrap();
        assert_eq!((a.host.as_str(), a.report_port(), a.query.len(), a.ttl), ("", 65534, 1, 16));
        for bad in ["rtp://h", "rtp://h:0", "rtp://h:1?ttl=300", "rtp://h:1?srtp_out_suite=x", "rtp://h:1?localaddr=x"]
        {
            assert!(Address::parse(bad, &o).is_err(), "{bad}");
        }
    }
}
