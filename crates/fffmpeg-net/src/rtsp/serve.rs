//! `-f rtsp -rtsp_flags listen`: a server for players (DESCRIBE, SETUP and PLAY of RFC 2326).
//! It begins with the first of them (`listen_timeout`: so many seconds are waited for it) and
//! goes on whether somebody is there or not; more can come and go at any time.
//!
//! Every player has a thread and a queue of its own, so that a slow one does not hold up the
//! others or the source: when too much has collected, pictures are left out until the next key
//! picture. All see the same RTP packets, and begin with a key picture.
use super::client::{interleaved, Client, Guard, Request, Url};
use super::out::{own_name, packers, packet_size};
use super::send::{Clock, Flags, Sending};
use super::{bind_pair, choose, number_pair, sdp, transport_field, Lower, Options, Pair};
use crate::link::{Link, Listener};
use crate::log::{verbose, warning};
use fffmpeg_core::io::interrupted;
use fffmpeg_core::{force_key, Error, MediaType, Metadata, Muxer, Packet, Rational, Result, Stream};
use std::collections::VecDeque;
use std::io;
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// So many bytes may wait for one player.
const QUEUE: usize = 8 << 20;
/// Connections at the same time.
const MOST: usize = 200;
/// A player that takes no data, or says nothing before it plays, has gone after this.
const PATIENCE: Duration = Duration::from_secs(15);
/// The same when it gets its data by UDP, where only its reports and requests show it.
const SILENCE: Duration = Duration::from_secs(60);
/// At the end the queues are emptied for so long.
const LAST: Duration = Duration::from_secs(5);

/// Players that receive by multicast all get the same packets, sent once.
struct Group {
    to: IpAddr,
    ttl: u32,
    /// Of every stream: where it goes, and the socket for the packets and one for the reports.
    ways: Vec<(u16, [UdpSocket; 2])>,
    /// Stands for all of them; it plays while there are some.
    player: Arc<Player>,
    members: Mutex<usize>,
}

/// What the options say about multicast.
pub struct Wish {
    to: Option<IpAddr>,
    ttl: u32,
    interface: Option<IpAddr>,
}

impl Wish {
    pub fn parse(options: &fffmpeg_core::Options) -> Result<Wish> {
        let bad = |k: &str, v: &str| Error::arg(format!("rtsp: invalid value '{v}' for option '{k}'"));
        let address = |k: &str| -> Result<Option<IpAddr>> {
            options.get(k).map(|v| v.trim().parse().map_err(|_| bad(k, v))).transpose()
        };
        let to = address("multicast_address")?;
        if to.is_some_and(|t| !t.is_multicast()) {
            return Err(bad("multicast_address", options.get("multicast_address").unwrap_or("")));
        }
        let ttl = match options.get("ttl").map(|v| (v, v.trim().parse::<i64>())) {
            None | Some((_, Ok(-1))) => 16,
            Some((_, Ok(n @ 0..=255))) => n as u32,
            Some((v, _)) => return Err(bad("ttl", v)),
        };
        Ok(Wish { to, ttl, interface: address("localaddr")? })
    }
}

impl Group {
    /// `at`: where the server listens; that says which network it is, if it is one address.
    fn new(wish: &Wish, at: IpAddr, streams: usize, o: &Options) -> Result<Group> {
        // without a wish one of the addresses for use within an organization (RFC 2365, 4291)
        let r = super::random().to_be_bytes();
        let to = wish.to.unwrap_or(match at {
            IpAddr::V4(_) => [239, 255, r[0], r[1].clamp(1, 254)].into(),
            IpAddr::V6(_) => {
                let half = |a, b| u16::from_be_bytes([a, b]);
                [0xff18, 0, 0, 0, 0, 0, half(r[0], r[1]) | 0x8000, half(r[2], r[3])].into()
            }
        });
        let interface = wish.interface.or(Some(at).filter(|a| !a.is_unspecified() && a.is_ipv4() == to.is_ipv4()));
        // (the ports are free here, too, so that players on this machine can have them)
        let pairs = (0..streams).map(|_| bind_pair(to, o)).collect::<io::Result<Vec<_>>>()?;
        let (mut ports, mut ways) = (Vec::new(), Vec::new());
        for p in &pairs {
            ports.push(p.media.local_addr()?.port());
        }
        drop(pairs);
        for port in ports {
            // (from the same ports: MediaMTX as a player takes nothing else)
            let from = interface.unwrap_or(super::any(to));
            let open = |port: u16| -> Result<UdpSocket> {
                let s = crate::udp::socket("rtsp", &SocketAddr::new(to, port))?;
                crate::udp::bind("rtsp", &s, SocketAddr::new(from, port), true)?;
                crate::udp::to_group("rtsp", &s, to, wish.ttl, interface)?;
                Ok(s.into())
            };
            ways.push((port, [open(port)?, open(port + 1)?]));
        }
        Ok(Group { to, ttl: wish.ttl, ways, player: Arc::default(), members: Mutex::new(0) })
    }

    /// Sends what comes, until the source ends.
    fn run(&self) {
        let mut failed = false;
        loop {
            let mut q = lock(&self.player.queue);
            while q.items.is_empty() {
                if q.over || q.gone {
                    return;
                }
                q = self.player.more.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            let Some(item) = q.items.pop_front() else { continue };
            q.bytes -= item.bytes.min(q.bytes);
            drop(q);
            let Some((port, sockets)) = self.ways.get(item.track) else { continue };
            for (report, b) in &item.parts {
                let to = SocketAddr::new(self.to, port + *report as u16);
                if let Err(e) = crate::udp::send(&sockets[*report as usize], b, to) {
                    if !std::mem::replace(&mut failed, true) {
                        warning!("rtsp: cannot send to {to}: {e}");
                    }
                }
            }
        }
    }

    fn join(&self) {
        let mut n = lock(&self.members);
        *n += 1;
        lock(&self.player.queue).playing = true;
    }

    fn leave(&self) {
        let mut n = lock(&self.members);
        *n -= 1;
        if *n == 0 {
            let mut q = lock(&self.player.queue);
            (q.playing, q.begun, q.bytes) = (false, false, 0);
            q.items.clear();
        }
    }
}

/// What a packet of the source became.
struct Item {
    track: usize,
    bytes: usize,
    /// Reports (true) and media.
    parts: Vec<(bool, Vec<u8>)>,
}

#[derive(Default)]
struct Queue {
    items: VecDeque<Arc<Item>>,
    bytes: usize,
    playing: bool,
    /// It has had its first key picture.
    begun: bool,
    /// The source has ended.
    over: bool,
    /// The connection has ended.
    gone: bool,
    said: bool,
}

#[derive(Default)]
struct Player {
    queue: Mutex<Queue>,
    more: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Shared {
    url: Url,
    options: Options,
    /// Title and streams of the description.
    title: String,
    media: String,
    count: usize,
    ssrc: Vec<u32>,
    players: Mutex<Vec<Arc<Player>>>,
    /// Somebody plays.
    begun: Condvar,
    connections: AtomicUsize,
    stop: AtomicBool,
    /// Asks the encoder for a key picture.
    wanted: Arc<AtomicBool>,
    group: Option<Group>,
}

struct Running {
    shared: Arc<Shared>,
    group: Option<JoinHandle<()>>,
    thread: Option<JoinHandle<()>>,
    tracks: Vec<Sending>,
    /// The stream whose key pictures are the places to begin; none: anywhere.
    video: Option<usize>,
}

pub struct Serve {
    url: Url,
    options: Options,
    flags: Flags,
    size: Option<usize>,
    wanted: Arc<AtomicBool>,
    clock: Clock,
    multicast: Option<Wish>,
    running: Option<Running>,
}

impl Serve {
    pub fn new(
        url: Url,
        mut o: Options,
        flags: Flags,
        size: Option<usize>,
        all: &fffmpeg_core::Options,
        multicast: Option<Wish>,
    ) -> Serve {
        o.link.rw_timeout.get_or_insert(PATIENCE);
        let wanted = all.get(force_key::REQUESTS).map(force_key::requests).unwrap_or_default();
        // (over UDP nothing else tells a player that this is the end)
        let flags = Flags { send_bye: true, ..flags };
        Serve { url, options: o, flags, size, wanted, clock: Clock::default(), multicast, running: None }
    }
}

/// Of a URL: `/live` of `rtsp://host:554/live/?x=1`.
fn path(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let path = rest.find('/').map_or("", |i| &rest[i..]);
    path.split('?').next().unwrap_or("").trim_end_matches('/')
}

impl Shared {
    /// Takes whoever comes.
    fn listen(self: Arc<Shared>, listener: Listener) {
        let mut threads: Vec<JoinHandle<()>> = Vec::new();
        while !self.stop.load(Ordering::Relaxed) && !interrupted() {
            match listener.next() {
                Ok(Some(link)) => {
                    threads.retain(|t| !t.is_finished());
                    if self.connections.load(Ordering::Relaxed) >= MOST {
                        warning!("rtsp: too many players, one is turned away");
                        continue;
                    }
                    self.connections.fetch_add(1, Ordering::Relaxed);
                    let shared = self.clone();
                    let t = std::thread::Builder::new().name("rtsp player".into()).spawn(move || {
                        shared.attend(link);
                        shared.connections.fetch_sub(1, Ordering::Relaxed);
                    });
                    match t {
                        Ok(t) => threads.push(t),
                        Err(e) => {
                            self.connections.fetch_sub(1, Ordering::Relaxed);
                            warning!("rtsp: no thread for a player: {e}");
                        }
                    }
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
                Err(e) => {
                    warning!("rtsp: {e}");
                    std::thread::sleep(Duration::from_millis(200));
                }
            }
        }
        drop(listener);
        for t in threads {
            let _ = t.join();
        }
    }

    fn attend(&self, link: Link) {
        let player = Arc::new(Player::default());
        lock(&self.players).push(player.clone());
        let r = Visit::new(self, link, &player).and_then(|mut v| {
            let r = v.run();
            v.client.teardown();
            r
        });
        lock(&player.queue).gone = true;
        lock(&self.players).retain(|p| !Arc::ptr_eq(p, &player));
        match r {
            Ok(()) => verbose!("rtsp: a player has left"),
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => warning!("rtsp: a player was turned away: {e}"),
            Err(e) => verbose!("rtsp: a player has gone: {e}"),
        }
    }
}

/// Where the packets of a stream go to.
enum Way {
    Connection(u8),
    Ports(Pair),
    Group,
}

/// One connection.
struct Visit<'a> {
    shared: &'a Shared,
    player: &'a Player,
    client: Client,
    guard: Guard,
    peer: IpAddr,
    ways: Vec<Option<Way>>,
    /// When something came from there.
    heard: Instant,
    /// It counts among those the group sends for.
    member: bool,
}

impl Visit<'_> {
    /// What it receives by multicast is wanted by one more, or one less.
    fn member(&mut self, plays: bool) {
        let Some(g) = &self.shared.group else { return };
        if plays == self.member || plays && !self.ways.iter().flatten().any(|w| matches!(w, Way::Group)) {
            return;
        }
        self.member = plays;
        if plays {
            g.join();
        } else {
            g.leave();
        }
    }
}

impl Drop for Visit<'_> {
    fn drop(&mut self) {
        self.member(false);
    }
}

impl<'a> Visit<'a> {
    fn new(shared: &'a Shared, mut link: Link, player: &'a Player) -> io::Result<Visit<'a>> {
        let peer = link.peer()?.ip();
        Ok(Visit {
            client: Client::accepted(shared.url.clone(), link, &shared.options),
            guard: Guard::new(shared.url.login.clone())?,
            shared,
            player,
            peer,
            ways: (0..shared.count).map(|_| None).collect(),
            heard: Instant::now(),
            member: false,
        })
    }

    /// Until one side has enough.
    fn run(&mut self) -> io::Result<()> {
        let (mut frames, mut buf) = (Vec::new(), [0; 2048]);
        loop {
            while let Some(r) = self.client.request_within(None)? {
                self.heard = Instant::now();
                if self.guard.lets_in(&mut self.client, &r)? && !self.reply(&r)? {
                    return Ok(());
                }
            }
            if interrupted() {
                return Ok(());
            }
            let mut udp = false;
            for w in self.ways.iter().flatten() {
                udp |= matches!(w, Way::Group);
                if let Way::Ports(p) = w {
                    udp = true;
                    while let Ok((_, from)) = p.reports.recv_from(&mut buf) {
                        if from.ip().to_canonical() == self.peer.to_canonical() {
                            self.heard = Instant::now();
                        }
                    }
                }
            }
            let (items, playing, over) = {
                let mut q = lock(&self.player.queue);
                if q.items.is_empty() && !q.over {
                    // (requests are looked for that often)
                    q = self
                        .player
                        .more
                        .wait_timeout(q, Duration::from_millis(20))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                // (not all at once: the queue has to know what is still waiting)
                let n = q.items.len().min(64);
                let items: Vec<_> = q.items.drain(..n).collect();
                q.bytes -= items.iter().map(|i| i.bytes).sum::<usize>();
                (items, q.playing, q.over && q.items.is_empty())
            };
            for item in &items {
                let Some(Some(way)) = self.ways.get(item.track) else { continue };
                for (report, b) in &item.parts {
                    match way {
                        Way::Connection(channel) => interleaved(channel + *report as u8, b, &mut frames),
                        Way::Ports(p) => {
                            if let Some((media, reports)) = p.to {
                                let (s, to) = if *report { (&p.reports, reports) } else { (&p.media, media) };
                                crate::udp::send(s, b, to)?;
                            }
                        }
                        Way::Group => {}
                    }
                }
            }
            if !frames.is_empty() {
                self.client.send_frames(&frames)?;
                frames.clear();
            }
            if over {
                return Ok(());
            }
            // (over TCP a player that has gone is noticed by what cannot be sent)
            let limit = match (playing, udp || self.ways.iter().any(Option::is_some)) {
                (true, _) if !udp => None,
                (_, true) => Some(SILENCE),
                _ => Some(PATIENCE),
            };
            if limit.is_some_and(|l| self.heard.elapsed() > l) {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "nothing has been heard of it"));
            }
        }
    }

    /// False: it wants to go.
    fn reply(&mut self, r: &Request) -> io::Result<bool> {
        let c = &mut self.client;
        let ours = path(&self.shared.url.plain);
        let asked = path(&r.uri);
        let stream = asked.rsplit_once('/').filter(|(_, n)| n.starts_with("streamid="));
        // (with a query in the URL the name of the stream comes after it)
        let name =
            stream.map(|(_, n)| n).or(r.uri.rsplit_once('/').map(|(_, n)| n).filter(|n| n.starts_with("streamid=")));
        let place = stream.map_or(asked, |(p, _)| p).trim_end_matches('/');
        let methods = "OPTIONS, DESCRIBE, SETUP, PLAY, PAUSE, TEARDOWN, GET_PARAMETER";
        if place != ours && !ours.is_empty() && matches!(r.method.as_str(), "DESCRIBE" | "SETUP" | "PLAY") {
            c.reply(r, "404 Not Found", "")?;
            return Ok(true);
        }
        match r.method.as_str() {
            "OPTIONS" => c.reply(r, "200 OK", &format!("Public: {methods}\r\n"))?,
            "GET_PARAMETER" | "SET_PARAMETER" => c.reply(r, "200 OK", "")?,
            "DESCRIBE" => {
                let any = super::any(self.peer.to_canonical());
                let media = format!("a=control:*\r\na=range:npt=now-\r\n{}", self.shared.media);
                let text = sdp::write(&self.shared.title, Some(any), &media);
                let base = r.uri.trim_end_matches('/');
                let head = format!("Content-Base: {base}/\r\nContent-Type: application/sdp\r\n");
                c.reply_with(r, "200 OK", &head, &text)?;
            }
            "SETUP" => {
                let number = name.and_then(|n| n["streamid=".len()..].parse::<usize>().ok());
                let number = number.or((self.shared.count == 1).then_some(0)).filter(|n| *n < self.shared.count);
                let Some(i) = number else {
                    c.reply(r, "404 Not Found", "")?;
                    return Ok(true);
                };
                if lock(&self.player.queue).playing {
                    c.reply(r, "455 Method Not Valid in This State", "")?;
                    return Ok(true);
                }
                let wish = r.with.header("Transport").and_then(|t| choose(t, &self.shared.options.lower));
                let Some((lower, wish)) = wish else {
                    c.reply(r, "461 Unsupported Transport", "")?;
                    return Ok(true);
                };
                if c.session.is_none() {
                    let id = format!("{:08x}{:08x}", super::random(), super::random());
                    c.session = Some(format!("{id};timeout={}", SILENCE.as_secs()));
                }
                let ssrc = self.shared.ssrc[i];
                let (way, t) = if lower == Lower::Tcp {
                    let given = transport_field(wish, "interleaved").and_then(number_pair);
                    let a = given.map_or(i as u8 * 2, |(a, _)| a.min(254) as u8);
                    (Way::Connection(a), format!("RTP/AVP/TCP;unicast;interleaved={a}-{}", a + 1))
                } else if let (Lower::Multicast, Some(g)) = (lower, &self.shared.group) {
                    let port = g.ways[i].0;
                    let t = format!("RTP/AVP;multicast;destination={};port={port}-{};ttl={}", g.to, port + 1, g.ttl);
                    (Way::Group, t)
                } else {
                    // To where the request came from, and nowhere else.
                    let (a, b) = transport_field(wish, "client_port").and_then(number_pair).unwrap_or_default();
                    let mut p = bind_pair(self.peer, &self.shared.options)?;
                    p.to = Some((SocketAddr::new(self.peer, a), SocketAddr::new(self.peer, b)));
                    let own = p.media.local_addr()?.port();
                    let t = format!("RTP/AVP;unicast;client_port={a}-{b};server_port={own}-{}", own + 1);
                    (Way::Ports(p), t)
                };
                self.ways[i] = Some(way);
                c.reply(r, "200 OK", &format!("Transport: {t};ssrc={ssrc:08X}\r\n"))?;
            }
            "PLAY" if self.ways.iter().any(Option::is_some) => {
                c.reply(r, "200 OK", "Range: npt=now-\r\n")?;
                self.member(true);
                let mut q = lock(&self.player.queue);
                if !q.playing {
                    (q.playing, q.begun) = (true, false);
                    drop(q);
                    verbose!("rtsp: {} plays", self.peer.to_canonical());
                    self.shared.wanted.store(true, Ordering::Relaxed);
                    // (under the lock that is waited with, or it could be missed)
                    let _players = lock(&self.shared.players);
                    self.shared.begun.notify_all();
                }
            }
            "PAUSE" => {
                let mut q = lock(&self.player.queue);
                (q.playing, q.bytes) = (false, 0);
                q.items.clear();
                drop(q);
                c.reply(r, "200 OK", "")?;
                self.member(false);
            }
            "TEARDOWN" => {
                c.reply(r, "200 OK", "")?;
                return Ok(false);
            }
            "PLAY" => c.reply(r, "455 Method Not Valid in This State", "")?,
            _ => c.reply(r, "501 Not Implemented", &format!("Allow: {methods}\r\n"))?,
        }
        Ok(true)
    }
}

impl Running {
    /// Give it to everybody who plays. `key`: a new one can begin with it.
    fn hand_out(&self, item: Item, key: bool) {
        let item = Arc::new(item);
        for p in lock(&self.shared.players).iter() {
            let mut q = lock(&p.queue);
            if !q.playing || q.gone || !q.begun && !key {
                continue;
            }
            q.begun = true;
            if q.bytes + item.bytes > QUEUE && !q.items.is_empty() {
                if !std::mem::replace(&mut q.said, true) {
                    warning!("rtsp: a player is too slow, pictures are left out");
                }
                (q.begun, q.bytes) = (false, 0);
                q.items.clear();
                self.shared.wanted.store(true, Ordering::Relaxed);
                continue;
            }
            q.bytes += item.bytes;
            q.items.push_back(item.clone());
            drop(q);
            p.more.notify_one();
        }
    }

    fn stop(&mut self) {
        for p in lock(&self.shared.players).iter() {
            lock(&p.queue).over = true;
            p.more.notify_one();
        }
        let start = Instant::now();
        while start.elapsed() < LAST && !interrupted() && self.shared.connections.load(Ordering::Relaxed) > 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.group.take() {
            // (the source may end with an error, and what is left is of no use then)
            let _ = t.join();
        }
        // (whoever still writes to a player that takes nothing is left behind)
        if self.shared.connections.load(Ordering::Relaxed) == 0 {
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }
}

impl Muxer for Serve {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let o = &self.options;
        let six = self.url.host.contains(':');
        let any: IpAddr = if six { [0u16; 8].into() } else { [0; 4].into() };
        let (packers, media) = packers(streams, self.size.unwrap_or(packet_size(any)), self.flags)?;
        let tracks: Vec<_> = packers.into_iter().map(|p| Sending::new(p, self.flags, &own_name())).collect();
        let listener = Listener::open(&o.link, &self.url.host, self.url.port, self.url.tls)?;
        let at = self.url.host.parse().unwrap_or(any);
        let group = self.multicast.as_ref().map(|w| Group::new(w, at, streams.len(), o)).transpose()?;
        let shared = Arc::new(Shared {
            url: self.url.clone(),
            options: o.clone(),
            title: metadata.get_ci("title").unwrap_or("").to_string(),
            media,
            count: streams.len(),
            ssrc: tracks.iter().map(|t| t.ssrc).collect(),
            players: Mutex::default(),
            begun: Condvar::new(),
            connections: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            wanted: self.wanted.clone(),
            group,
        });
        let mut group = None;
        if let Some(g) = &shared.group {
            verbose!("rtsp: by multicast to {}", g.to);
            lock(&shared.players).push(g.player.clone());
            let shared = shared.clone();
            let run = move || shared.group.iter().for_each(Group::run);
            group = Some(std::thread::Builder::new().name("rtsp group".into()).spawn(run)?);
        }
        let there = shared.clone();
        let thread = std::thread::Builder::new().name("rtsp server".into()).spawn(move || there.listen(listener))?;
        let video = streams.iter().position(|s| s.media_type() == MediaType::Video);
        let shared = self.running.insert(Running { shared, group, thread: Some(thread), tracks, video }).shared.clone();
        // The first player.
        let start = Instant::now();
        let mut players = lock(&shared.players);
        while !players.iter().any(|p| lock(&p.queue).playing) {
            if interrupted() {
                return Err(io::Error::other("rtsp: stopped while waiting for a player").into());
            }
            if o.link.listen_timeout.is_some_and(|t| start.elapsed() >= t) {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "rtsp: nobody came to play in time").into());
            }
            let wait = shared.begun.wait_timeout(players, Duration::from_millis(100));
            players = wait.unwrap_or_else(|e| e.into_inner()).0;
        }
        Ok(())
    }

    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let Some(run) = &mut self.running else { return Ok(()) };
        let track = p.stream_index;
        if track >= run.tracks.len() {
            return Ok(());
        }
        let key = run.video.is_none_or(|v| v == track && p.key);
        let (mut some, mut new) = (false, false);
        for q in lock(&run.shared.players).iter() {
            let q = lock(&q.queue);
            some |= q.playing;
            new |= q.playing && !q.begun && key;
        }
        if !some {
            return Ok(());
        }
        if new {
            // How the streams belong together, before anything else.
            let at = p.dts.or(p.pts).map_or(0.0, |t| t as f64 * p.time_base.num as f64 / p.time_base.den as f64);
            for i in 0..run.tracks.len() {
                let mut parts = Vec::new();
                run.tracks[i].report_at(at, &mut self.clock, &mut |r, b| {
                    parts.push((r, b.to_vec()));
                    Ok(())
                })?;
                run.hand_out(Item { track: i, bytes: 100, parts }, true);
            }
        }
        let (mut parts, mut bytes) = (Vec::new(), 0);
        run.tracks[track].write(p, &mut self.clock, &mut |r, b| {
            bytes += b.len();
            parts.push((r, b.to_vec()));
            Ok(())
        })?;
        run.hand_out(Item { track, bytes, parts }, key);
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        let Some(mut run) = self.running.take() else { return Ok(()) };
        for i in 0..run.tracks.len() {
            let mut parts = Vec::new();
            run.tracks[i].end(&mut self.clock, &mut |r, b| {
                parts.push((r, b.to_vec()));
                Ok(())
            })?;
            run.hand_out(Item { track: i, bytes: 100, parts }, false);
        }
        run.stop();
        Ok(())
    }

    fn time_base(&self, stream: usize) -> Option<Rational> {
        Some(Rational::new(1, self.running.as_ref()?.tracks.get(stream)?.packer.clock as i64))
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        if let Some(run) = &mut self.running {
            run.stop();
        }
    }
}
