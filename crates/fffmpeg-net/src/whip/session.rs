//! What happens on the one UDP port of a WebRTC connection, without the port itself and
//! without a clock: ICE finds the way, DTLS agrees on keys, then SRTP goes out and the
//! server's wishes come in.
use super::fit::{Fit, Kind};
use super::ice::{Ice, Login, Out};
use super::rate::{self, Rate};
use super::receive::Receiver;
use super::srtp::{self, Context, Rollover};
use super::{cert, crypto};
use crate::log::{verbose, warning};
use dimpl::{Config, Dtls, DtlsCertificate, Output, SrtpProfile};
use fffmpeg_core::rate_wish;
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Datagrams of the handshake are no longer than this.
const HANDSHAKE_SIZE: usize = 1200;
/// A key picture is not asked of the encoder again within this time.
const KEY_PAUSE: Duration = Duration::from_secs(1);
/// Neither is a packet sent again, however many reports miss it.
const REPEAT_PAUSE: Duration = Duration::from_millis(15);

/// Nor more often than this.
const MOST_REPEATS: u32 = 5;
/// Copies of it are this far apart, because losses come in groups.
const COPY_PAUSE: Duration = Duration::from_millis(5);

/// Both ends of a connection, as the descriptions say.
pub struct Ends {
    pub own: Login,
    pub peer: Login,
    pub candidates: Vec<SocketAddr>,
    /// Hash and value, one of which the peer's certificate must have.
    pub fingerprints: Vec<(String, String)>,
    /// We begin the handshake of DTLS.
    pub client: bool,
}

/// What the server has agreed to for a stream, by its source.
#[derive(Clone, Copy, Default)]
pub struct Extras {
    pub ssrc: u32,
    /// Payload type and source of what is sent again (RFC 4588).
    pub again: Option<(u8, u32)>,
    /// The extensions of the header: a number, and the time at which it is sent.
    pub numbers: Option<u8>,
    pub time: Option<u8>,
}

/// So many bytes at most are added to a packet by all of these.
pub const EXTRAS: usize = 14;

struct Sent {
    seq: u16,
    /// As it was sent.
    data: Vec<u8>,
    /// As it came, if it can be sent again in a stream of its own.
    plain: Option<Vec<u8>>,
    again: Option<Instant>,
    /// How often that was.
    times: u32,
}

/// Enough for an ordinary packet with everything that is added to it.
const ROOM: usize = 1300;

/// One stream.
struct Track {
    /// Buffers for the history, made all at once and used again and again. Hundreds of small blocks
    /// that come and go between those of the pictures would keep the heap from using large ones
    /// again (1.9 MB more in an hour).
    spare: Vec<Vec<u8>>,
    ssrc: u32,
    rollover: Rollover,
    history: VecDeque<Sent>,
    extras: Extras,
    /// The number of the next packet of the stream of repetitions, and that one's counter.
    next: u16,
    again: Rollover,
    /// Packets that went out in it, and those of them that were asked for once more.
    by_other: (u32, u32),
    /// The server asks for everything again that comes there.
    is_deaf: bool,
}

/// What goes out and what of it is lost, second by second.
struct Traffic {
    since: Instant,
    sent: u32,
    lost: u32,
    /// Packets in a second.
    rate: f64,
    /// The part that is lost; falls slowly when it gets better.
    share: f64,
}

impl Traffic {
    fn poll(&mut self, now: Instant) {
        let time = now.saturating_duration_since(self.since).as_secs_f64();
        if time < 1.0 {
            return;
        }
        let share = (self.lost as f64 / self.sent.max(1) as f64).min(1.0);
        self.share = if share < self.share { (self.share * 0.8).max(share) } else { share };
        self.rate = self.sent as f64 / time;
        (self.since, self.sent, self.lost) = (now, 0, 0);
    }

    /// Whether it is worth while to do something about it.
    fn is_lossy(&self) -> bool {
        self.share >= 0.005
    }

    /// How often a lost packet is sent again at once: what repeats it may get lost, too, and
    /// some servers do not wait for a second try.
    fn copies(&self) -> u32 {
        1 + self.is_lossy() as u32 + (self.share >= 0.03) as u32
    }
}

/// The longest pause between two tries of the handshake at its beginning.
const RETRY: Duration = Duration::from_millis(400);
/// The last message of the handshake goes out again after these.
const LAST_WORDS: [u64; 4] = [40, 100, 200, 400];
/// For the clock of DTLS: the longest that it takes, and longer than anything that we wait for.
const FOREVER: Duration = Duration::from_secs(3650 * 86_400);

/// Something to send at `due`: they are in the order of their time.
fn later(all: &mut VecDeque<(Instant, SocketAddr, Vec<u8>)>, due: Instant, to: SocketAddr, data: Vec<u8>) {
    let at = all.partition_point(|(d, ..)| *d <= due);
    all.insert(at, (due, to, data));
}

pub struct Session {
    traffic: Traffic,
    /// Copies of lost packets that go out in a moment.
    later: VecDeque<(Instant, SocketAddr, Vec<u8>)>,
    ice: Ice,
    dtls: Dtls,
    client: bool,
    started: bool,
    due: Option<Instant>,
    /// How far the clock of DTLS is ahead, and when it did something the last time.
    ahead: Duration,
    tried: Instant,
    /// Where the last message of DTLS came from.
    caller: Option<SocketAddr>,
    fingerprints: Vec<(String, String)>,
    trusted: bool,
    keys: Option<(Context, Context)>,
    failed: Option<String>,
    tracks: Vec<Track>,
    keep: usize,
    /// Set when the server wants a key picture.
    wanted: Arc<AtomicBool>,
    /// It has asked, but the last one is too recent.
    asked: bool,
    last_key: Option<Instant>,
    pub resent: u64,
    extras: Vec<Extras>,
    /// If we are the ones who watch.
    receiver: Option<Receiver>,
    rate: Rate,
    /// Whether the server says anything about it.
    is_told: bool,
    /// The encoder's end, and what it was told last.
    wish: Arc<rate_wish::Shared>,
    said: u64,
    /// For streams that nobody can make smaller.
    fit: Fit,
    begun: Instant,
    buf: Vec<u8>,
    #[cfg(test)]
    pub material: Vec<u8>,
}

#[cfg(test)]
impl Session {
    /// Be the one that is called.
    pub fn obey(&mut self) {
        self.ice.obey();
    }
    /// Go without ICE.
    pub fn assume(&mut self, way: Option<SocketAddr>) {
        self.ice.assume(way);
    }
}

/// `packet` with the extensions that the server wants (RFC 8285, the short form).
fn extend(packet: &[u8], e: &Extras, rate: &mut Rate, time: Duration, now: Instant) -> Vec<u8> {
    let mut data = Vec::with_capacity(packet.len() + EXTRAS + srtp::OVERHEAD);
    data.extend_from_slice(&packet[..12]);
    if e.numbers.is_some() || e.time.is_some() {
        data[0] |= 0x10;
        let mut list = Vec::with_capacity(8);
        if let Some(id) = e.numbers {
            let n = rate.sent(packet.len() + 28 + 12 + srtp::OVERHEAD, now).to_be_bytes();
            list.extend([id << 4 | 1, n[0], n[1]]);
        }
        if let Some(id) = e.time {
            // seconds, of which 18 bits are the part behind the point
            let t = ((time.as_micros() << 18) / 1_000_000) as u32;
            let [_, a, b, c] = t.to_be_bytes();
            list.extend([id << 4 | 2, a, b, c]);
        }
        list.resize(list.len().next_multiple_of(4), 0);
        data.extend([0xbe, 0xde, 0, (list.len() / 4) as u8]);
        data.extend(list);
    }
    data.extend_from_slice(&packet[12..]);
    data
}

impl Session {
    /// What the answer of the server has brought.
    pub fn agree(&mut self, extras: Vec<Extras>) {
        self.extras = extras;
    }

    /// The encoder that can make fewer bits.
    pub fn follow(&mut self, wish: Arc<rate_wish::Shared>) {
        self.wish = wish;
    }

    pub fn receive(&mut self, r: Receiver) {
        self.receiver = Some(r);
    }

    /// Packets that came only after they were asked for.
    pub fn repaired(&self) -> u64 {
        self.receiver.as_ref().map_or(0, |r| r.repaired)
    }

    /// `keep`: so many packets of each stream can be sent again.
    pub fn new(
        ends: Ends,
        certificate: DtlsCertificate,
        keep: usize,
        wanted: Arc<AtomicBool>,
        now: Instant,
    ) -> Result<Session, dimpl::Error> {
        let config = Config::builder()
            .with_crypto_provider(crypto::provider())
            .srtp_profiles(&[SrtpProfile::AEAD_AES_128_GCM, SrtpProfile::AES128_CM_SHA1_80])
            .require_client_certificate(true)
            // (ICE has shown already that the address is the peer's)
            .use_server_cookie(false)
            .mtu(HANDSHAKE_SIZE)
            // The pauses double without an end, which `retry` does not wait for. When it is over is
            // up to whoever waits for it.
            .flight_start_rto(Duration::from_millis(100))
            .flight_retries(1000)
            .handshake_timeout(FOREVER)
            .build()?;
        let mut dtls = Dtls::new_12(Arc::new(config), certificate, now);
        dtls.set_active(ends.client);
        Ok(Session {
            traffic: Traffic { since: now, sent: 0, lost: 0, rate: 0.0, share: 0.0 },
            later: VecDeque::new(),
            ice: Ice::new(ends.own, ends.peer, &ends.candidates, now),
            dtls,
            client: ends.client,
            started: false,
            due: None,
            ahead: Duration::ZERO,
            tried: now,
            caller: None,
            fingerprints: ends.fingerprints,
            trusted: false,
            keys: None,
            failed: None,
            tracks: Vec::new(),
            keep,
            wanted,
            asked: false,
            last_key: None,
            resent: 0,
            extras: Vec::new(),
            receiver: None,
            rate: Rate::new(now),
            is_told: false,
            wish: Arc::default(),
            said: 0,
            fit: Fit::default(),
            begun: now,
            buf: vec![0; 4096],
            #[cfg(test)]
            material: Vec::new(),
        })
    }

    /// These candidates are reached through other servers.
    pub fn call(&mut self, names: Vec<(SocketAddr, SocketAddr)>) {
        self.ice.call(names);
    }

    /// The way that was chosen.
    pub fn way(&self) -> Option<SocketAddr> {
        self.ice.chosen()
    }

    /// Media can go out.
    pub fn is_ready(&self) -> bool {
        self.failed.is_none() && self.trusted && self.keys.is_some() && self.ice.chosen().is_some()
    }

    /// Why the connection is over, if it is.
    pub fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    fn fail(&mut self, why: impl Into<String>) {
        self.failed.get_or_insert(why.into());
        // (whoever reads from it sees the end)
        self.receiver = None;
    }

    /// What has not come about yet.
    pub fn stage(&self) -> String {
        if self.ice.chosen().is_some() {
            return String::from("the DTLS handshake did not finish");
        }
        match &self.ice.tried()[..] {
            [] => String::from("the server names no address that can be reached (UDP)"),
            all => {
                let all: Vec<String> = all.iter().map(|a| a.to_string()).collect();
                format!("no answer by UDP from {}", all.join(", "))
            }
        }
    }

    pub fn input(&mut self, from: SocketAddr, data: &[u8], now: Instant, out: &mut Out) {
        // (RFC 7983)
        match data.first() {
            Some(0..=3) => self.ice.input(from, data, now, out),
            Some(20..=63) if self.ice.is_known(from) && self.failed.is_none() => {
                self.caller = Some(from);
                self.start(now);
                if let Err(e) = self.dtls.handle_packet(data) {
                    self.fail(format!("DTLS: {e}"));
                }
                self.dtls_output(now, out);
            }
            // reports: their types, which are not the marker and a payload type (RFC 5761)
            Some(128..=191) if data.get(1).is_some_and(|t| (192..=223).contains(t)) => {
                let Some((_, theirs)) = &mut self.keys else { return };
                if let Some(report) = theirs.open_report(data) {
                    if let Some(r) = &mut self.receiver {
                        r.report(&report);
                    }
                    self.report(&report, now, out);
                }
            }
            Some(128..=191) if data.len() >= 12 => {
                let (Some((_, theirs)), Some(r)) = (&self.keys, &mut self.receiver) else { return };
                let ssrc = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
                let known = r.seen.len();
                match r.seen(ssrc).and_then(|seen| theirs.open(data, seen)) {
                    Some(p) => r.packet(p, now),
                    // (a source that nobody has vouched for does not count)
                    None => r.seen.truncate(known),
                }
            }
            _ => {}
        }
        self.poll(now, out);
    }

    fn start(&mut self, now: Instant) {
        if !self.started {
            self.started = true;
            if let Err(e) = self.dtls.handle_timeout(now + self.ahead) {
                self.fail(format!("DTLS: {e}"));
            }
        }
    }

    /// Do what the time asks for.
    pub fn poll(&mut self, now: Instant, out: &mut Out) {
        if self.failed.is_some() {
            return;
        }
        self.ice.poll(now, out);
        self.traffic.poll(now);
        self.ask_for_less();
        for r in self.receiver.as_mut().map(|r| r.wishes(now)).unwrap_or_default() {
            self.send(true, &r, now, out);
        }
        while self.later.front().is_some_and(|(due, ..)| *due <= now) {
            out.extend(self.later.pop_front().map(|(_, to, data)| (to, data)));
        }
        if self.asked && self.last_key.is_none_or(|k| now.saturating_duration_since(k) >= KEY_PAUSE) {
            self.asked = false;
            if !self.wanted.swap(true, Ordering::Relaxed) {
                verbose!("whip: the server asks for a key picture");
            }
        }
        if self.ice.is_gone(now) {
            self.fail("the server does not answer any more");
        }
        if self.ice.chosen().is_some() && self.client && !self.started {
            self.start(now);
            self.dtls_output(now, out);
        }
        self.retry(now, out);
    }

    /// Time for DTLS to do something? With losses its doubling pauses cost seconds (3.4 and 7.4 in
    /// 2 of 80 sessions with 10 % lost). It knows no clock but ours: that one is put forward.
    fn retry(&mut self, now: Instant, out: &mut Out) {
        let Some(due) = self.due.filter(|_| self.started) else { return };
        let left = due.saturating_duration_since(now + self.ahead);
        // (longer when nobody has answered for long)
        let most = RETRY.max(now.saturating_duration_since(self.begun) / 8);
        let is_late = !self.is_ready() && now.saturating_duration_since(self.tried) >= most && left < FOREVER / 10;
        if !left.is_zero() && !is_late {
            return;
        }
        self.ahead += left;
        self.tried = now;
        if let Err(e) = self.dtls.handle_timeout(now + self.ahead) {
            self.fail(format!("DTLS: {e}"));
        }
        self.dtls_output(now, out);
    }

    fn dtls_output(&mut self, now: Instant, out: &mut Out) {
        let (first, was_ready) = (out.len(), self.keys.is_some());
        self.dtls_messages(out);
        if out.len() > first {
            self.tried = now;
        }
        // Who has the last word does not hear whether it arrived, and until the other side asks,
        // a second or more is over. Copies of what did arrive are ignored there (as a replay).
        if !was_ready && self.keys.is_some() && !self.client {
            for (to, data) in &out[first..] {
                for ms in LAST_WORDS {
                    later(&mut self.later, now + Duration::from_millis(ms), *to, data.clone());
                }
            }
        }
    }

    fn dtls_messages(&mut self, out: &mut Out) {
        let to = self.ice.chosen().or(self.caller);
        loop {
            let mut trouble = None;
            match self.dtls.poll_output(&mut self.buf) {
                Output::Packet(p) => out.extend(to.map(|to| (to, p.to_vec()))),
                Output::BufferTooSmall { needed } => self.buf.resize(needed, 0),
                Output::Timeout(t) => {
                    self.due = Some(t);
                    return;
                }
                Output::PeerCert(der) => {
                    self.trusted = self.fingerprints.iter().any(|(hash, value)| {
                        cert::fingerprint(hash, der).is_some_and(|f| f.eq_ignore_ascii_case(value))
                    });
                    if !self.trusted {
                        trouble = Some(String::from("the certificate is not the one that the server has announced"));
                    }
                }
                Output::KeyingMaterial(keys, profile) => {
                    verbose!("whip: encrypted with {profile:?}");
                    #[cfg(test)]
                    self.material.extend_from_slice(&keys);
                    self.keys = Context::pair(profile, &keys, self.client);
                    self.ice.settle();
                    if self.keys.is_none() {
                        trouble = Some(format!("the server chose {profile:?}, which was not offered"));
                    }
                }
                Output::CloseNotify => trouble = Some(String::from("the server closed the connection")),
                _ => {}
            }
            if let Some(t) = trouble {
                self.fail(t);
            }
        }
    }

    /// `packet`: RTP, or a report of ours.
    pub fn send(&mut self, is_report: bool, packet: &[u8], now: Instant, out: &mut Out) {
        let (Some((ours, _)), Some(to)) = (&mut self.keys, self.ice.chosen()) else { return };
        if !self.trusted || self.failed.is_some() || packet.len() < 12 {
            return;
        }
        if is_report {
            let mut data = Vec::with_capacity(packet.len() + srtp::OVERHEAD);
            data.extend_from_slice(packet);
            ours.protect_report(&mut data);
            out.push((to, data));
            return;
        }
        let ssrc = u32::from_be_bytes([packet[8], packet[9], packet[10], packet[11]]);
        let i = self.tracks.iter().position(|t| t.ssrc == ssrc).unwrap_or_else(|| {
            self.tracks.push(Track {
                spare: (0..self.keep).map(|_| Vec::with_capacity(ROOM)).collect(),
                ssrc,
                rollover: Rollover::default(),
                history: VecDeque::with_capacity(self.keep),
                extras: self.extras.iter().find(|e| e.ssrc == ssrc).copied().unwrap_or_default(),
                next: u16::from_be_bytes(super::ice::random()) >> 1,
                again: Rollover::default(),
                by_other: (0, 0),
                is_deaf: false,
            });
            self.tracks.len() - 1
        });
        let t = &mut self.tracks[i];
        let mut data = extend(packet, &t.extras, &mut self.rate, now.saturating_duration_since(self.begun), now);
        ours.protect(&mut data, &mut t.rollover);
        if t.history.len() >= self.keep {
            t.spare.extend(t.history.pop_front().map(|s| s.data));
        }
        let mut kept = t.spare.pop().unwrap_or_default();
        kept.clear();
        kept.extend_from_slice(&data);
        let plain = t.extras.again.map(|_| packet.to_vec());
        let seq = u16::from_be_bytes([packet[2], packet[3]]);
        t.history.push_back(Sent { seq, data: kept, plain, again: None, times: 0 });
        out.push((to, data));
        self.traffic.sent += 1;
    }

    /// When packets get lost: the pause between two of them. A server that waits for a missing one
    /// until so many others have come (MediaMTX: 64) must not get those in one burst. (A quarter
    /// faster than the average: with half as much again fewer pictures came through.)
    pub fn pause(&self) -> Option<Duration> {
        if let Some(room) = self.room() {
            // (what may wait does so here, where it is not taken for a queue on the way)
            return Some(Duration::from_secs_f64((1200.0 * 8.0 / (room * 1.15)).min(0.05)));
        }
        let t = &self.traffic;
        (t.is_lossy() && t.rate > 1.0).then(|| Duration::from_secs_f64((1.0 / (t.rate * 1.25)).min(0.003)))
    }

    /// The limit for pictures, if there are too many bits and no encoder can make fewer.
    fn room(&self) -> Option<f64> {
        let nobody = self.wish.full.load(Ordering::Relaxed) == 0;
        self.rate.limit().filter(|_| nobody && self.rate.is_narrow()).map(|l| (l / 1.03 - 100_000.0).max(64_000.0))
    }

    /// Whether a picture goes out.
    pub fn takes(&mut self, size: usize, kind: Kind, now: Instant) -> bool {
        let room = self.room();
        let first = self.fit.missing.0 == 0;
        let takes = self.fit.takes(room, size, kind, now);
        if !takes && first {
            let (room, rate) = (room.unwrap_or(0.0) / 1000.0, self.fit.rate() / 1000.0);
            warning!(
                "whip: the network takes about {room:.0} kbit/s, the pictures have {rate:.0}: some are left out. \
                 (An encoder would make fewer bits: -c:v libx264 -b:v ...)"
            );
        }
        if room.is_none() && takes && self.fit.missing.0 > 0 {
            let (missing, all) = std::mem::take(&mut self.fit.missing);
            warning!("whip: every picture goes out again; {missing} of {all} were left out");
        }
        takes
    }

    /// A key picture goes out: whoever asked for one gets it.
    pub fn key_sent(&mut self, now: Instant) {
        self.last_key = Some(now);
        self.asked = false;
        self.wanted.store(false, Ordering::Relaxed);
    }

    /// Feedback (RFC 4585, RFC 5104) in a compound of reports.
    fn report(&mut self, mut b: &[u8], now: Instant, out: &mut Out) {
        while let [first, kind, h, l, ..] = *b {
            let len = (u16::from_be_bytes([h, l]) as usize + 1) * 4;
            let Some((one, rest)) = b.split_at_checked(len) else { return };
            b = rest;
            match (kind, first & 31) {
                (205, 1) if one.len() >= 12 => {
                    let ssrc = u32::from_be_bytes([one[8], one[9], one[10], one[11]]);
                    for lost in one[12..].as_chunks::<4>().0 {
                        let (seq, more) =
                            (u16::from_be_bytes([lost[0], lost[1]]), u16::from_be_bytes([lost[2], lost[3]]));
                        self.again(ssrc, seq, now, out);
                        for i in (0..16).filter(|i| more >> i & 1 != 0) {
                            self.again(ssrc, seq.wrapping_add(i + 1), now, out);
                        }
                    }
                }
                (205, 15) if one.len() >= 20 => {
                    if let Some(a) = rate::Arrivals::parse(&one[12..]) {
                        self.is_told = true;
                        self.rate.arrivals(&a, now);
                    }
                }
                (206, 15) if one.len() >= 20 && !self.is_told => {
                    if let Some(bits) = rate::remb(&one[12..]) {
                        self.rate.told(bits, now);
                    }
                }
                // PLI, FIR
                (206, 1 | 4) => self.asked = true,
                _ => {}
            }
        }
    }

    fn again(&mut self, ssrc: u32, seq: u16, now: Instant, out: &mut Out) {
        let Some(to) = self.ice.chosen() else { return };
        let Some(t) = self.tracks.iter_mut().find(|t| t.ssrc == ssrc) else { return };
        // (they are there without a gap)
        let Some(first) = t.history.front() else { return };
        let Some(p) = t.history.get_mut(seq.wrapping_sub(first.seq) as usize) else { return };
        if p.again.is_some_and(|a| now.saturating_duration_since(a) < REPEAT_PAUSE) || p.times >= MOST_REPEATS {
            return;
        }
        self.traffic.lost += p.again.is_none() as u32;
        (p.again, p.times) = (Some(now), p.times + 1);
        self.resent += 1;
        // Some servers (pion) do not notice what comes in the other stream when they make their lists.
        // They ask again, and then get it in the first one, by which it is off the list; after a few
        // of these all goes there at once.
        let is_second = p.plain.is_some() && p.times > 1 && !t.is_deaf;
        let copies = if is_second || self.rate.is_tight() { 1 } else { self.traffic.copies() };
        match p.times {
            _ if t.is_deaf || p.plain.is_none() => {}
            1 => t.by_other.0 += 1,
            2 => t.by_other.1 += 1,
            _ => {}
        }
        t.is_deaf |= t.by_other.1 >= 10 && t.by_other.1 * 2 > t.by_other.0;
        let again = t.extras.again.filter(|_| p.times == 1 && !t.is_deaf);
        let (Some((payload, ssrc)), Some(plain)) = (again, &p.plain) else {
            self.rate.sent_again(p.data.len() * copies as usize);
            out.push((to, p.data.clone()));
            for i in 1..copies {
                later(&mut self.later, now + COPY_PAUSE * i, to, p.data.clone());
            }
            return;
        };
        let Some((ours, _)) = &self.keys else { return };
        // RFC 4588, 4: the old number is in front of the contents
        let mut packet = plain.clone();
        packet.splice(12..12, seq.to_be_bytes());
        packet[1] = packet[1] & 0x80 | payload;
        packet[8..12].copy_from_slice(&ssrc.to_be_bytes());
        for i in 0..copies {
            let due = now + COPY_PAUSE * i;
            packet[2..4].copy_from_slice(&t.next.to_be_bytes());
            t.next = t.next.wrapping_add(1);
            let mut data = extend(&packet, &t.extras, &mut self.rate, due.saturating_duration_since(self.begun), due);
            ours.protect(&mut data, &mut t.again);
            match i {
                0 => out.push((to, data)),
                _ => later(&mut self.later, due, to, data),
            }
        }
    }

    /// Tell the encoder what the network can take.
    fn ask_for_less(&mut self) {
        let full = match self.wish.full.load(Ordering::Relaxed) {
            0 => self.fit.rate() as u64,
            n => n,
        };
        // (what else goes out: sound and repetitions)
        let limit = self.rate.limit().map(|l| (l / (1.03 + self.traffic.share)).max(64_000.0) as u64);
        let say = match limit {
            Some(l) if full > 0 && l >= full + full / 4 => {
                self.rate.release();
                0
            }
            l => l.unwrap_or(0),
        };
        if say == self.said {
            return;
        }
        self.wish.limit.store(say, Ordering::Relaxed);
        // (one line for each real change)
        if say == 0 || self.said == 0 || say.abs_diff(self.said) * 5 > self.said {
            let who = match self.wish.full.load(Ordering::Relaxed) {
                0 => "no encoder can make fewer bits",
                _ => "the encoder goes along",
            };
            match say {
                0 => verbose!("whip: the network takes everything again"),
                n => verbose!("whip: the network takes about {} kbit/s; {who}", n / 1000),
            }
            self.said = say;
        }
    }

    /// Say goodbye.
    pub fn close(&mut self, out: &mut Out) {
        if self.started && self.failed.is_none() && self.dtls.close().is_ok() {
            self.dtls_output(Instant::now(), out);
        }
        self.fail("closed");
    }
}

#[cfg(test)]
mod tests {
    use super::super::srtp::Received;
    use super::*;

    struct Side {
        s: Session,
        at: SocketAddr,
        got: Vec<Vec<u8>>,
        /// What it has sent and is still under way (from, to, data).
        way: Vec<(SocketAddr, SocketAddr, Vec<u8>)>,
    }

    /// Two of them on a table, `a` calling `b`; `client`: `a` begins the handshake.
    fn two(client: bool, wrong: bool) -> (Side, Side, Instant) {
        let now = Instant::now();
        let (a, b) = (Login::new(), Login::new());
        let (ca, cb) = (cert::generate().unwrap(), cert::generate().unwrap());
        let print = |c: &DtlsCertificate| {
            let c = if wrong { &b"another"[..] } else { &c.certificate };
            // (hashes that nobody knows are passed over)
            vec![
                ("md2".into(), "00".into()),
                ("SHA-256".into(), cert::fingerprint("sha-256", c).unwrap().to_lowercase()),
            ]
        };
        let (pa, pb): (SocketAddr, SocketAddr) = ("10.0.0.1:1000".parse().unwrap(), "10.0.0.2:2000".parse().unwrap());
        let side = |own: &Login, peer: &Login, candidates, fingerprints, client, c, at| Side {
            s: Session::new(
                Ends { own: own.clone(), peer: peer.clone(), candidates, fingerprints, client },
                c,
                70,
                Arc::default(),
                now,
            )
            .unwrap(),
            at,
            got: vec![],
            way: vec![],
        };
        let (fa, fb) = (print(&ca), print(&cb));
        let one = side(&a, &b, vec![pb], fb, client, ca, pa);
        let mut two = side(&b, &a, vec![], fa, !client, cb, pb);
        two.s.obey();
        (one, two, now)
    }

    /// Let `ms` pass; `lost`: whether the n-th datagram goes missing.
    fn run(a: &mut Side, b: &mut Side, from: &mut Instant, ms: u64, lost: &mut dyn FnMut() -> bool) {
        for _ in 0..ms / 10 {
            *from += Duration::from_millis(10);
            let way: Vec<_> = a.way.drain(..).chain(b.way.drain(..)).collect();
            for (of, to, data) in way {
                let side = if to == a.at { &mut *a } else { &mut *b };
                let mut out = Out::new();
                if lost() {
                    continue;
                }
                side.s.input(of, &data, *from, &mut out);
                side.got.push(data);
                let at = side.at;
                side.way.extend(out.into_iter().map(|(to, d)| (at, to, d)));
            }
            for side in [&mut *a, &mut *b] {
                let mut out = Out::new();
                side.s.poll(*from, &mut out);
                let at = side.at;
                side.way.extend(out.into_iter().map(|(to, d)| (at, to, d)));
            }
        }
    }

    #[test]
    fn both_roles() {
        for client in [true, false] {
            let (mut a, mut b, mut now) = two(client, false);
            run(&mut a, &mut b, &mut now, 1000, &mut || false);
            assert!(a.s.is_ready() && a.s.failure().is_none(), "client {client}: {}", a.s.stage());
            assert!(b.s.trusted && b.s.keys.is_some());
        }
    }

    /// The same table, but one of `k` datagrams is lost at random. The pauses of DTLS double, so
    /// that a minute has about ten tries: with one of three lost, 2 of 1000 have bad luck in all
    /// of them. (Its pauses are random, too: the same seed does not give the same run.)
    #[test]
    fn with_loss() {
        for client in [true, false] {
            for k in [10, 5, 3] {
                let (mut late, mut all) = (0, Vec::new());
                for seed in 1..21u32 {
                    let (mut a, mut b, mut now) = two(client, false);
                    let mut x = seed.wrapping_mul(0x9e37_79b9);
                    let mut lost = || {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        x % k == 0
                    };
                    let mut took = 0;
                    while !a.s.is_ready() && took < 10_000 {
                        run(&mut a, &mut b, &mut now, 100, &mut lost);
                        took += 100;
                    }
                    late += u32::from(!a.s.is_ready());
                    all.push(took);
                }
                assert!(late <= 2, "client {client}, 1 of {k} lost: {late} of 20 did not finish");
                all.sort();
                eprintln!("client {client}, 1 of {k} lost: {all:?}");
            }
        }
    }

    #[test]
    fn a_wrong_certificate() {
        for client in [true, false] {
            let (mut a, mut b, mut now) = two(client, true);
            run(&mut a, &mut b, &mut now, 1000, &mut || false);
            assert!(!a.s.is_ready() && a.s.failure().unwrap().contains("certificate"));
            let mut out = Out::new();
            a.s.send(false, &[0x80; 100], now, &mut out);
            assert!(out.is_empty(), "nothing goes to a stranger");
        }
    }

    #[test]
    fn wishes_of_the_server() {
        let (mut a, mut b, mut now) = two(false, false);
        run(&mut a, &mut b, &mut now, 1000, &mut || false);
        let packet =
            |seq: u16| [&[0x80, 106][..], &seq.to_be_bytes(), &[0, 0, 0, 1, 0, 0, 0, 7], &[seq as u8; 50]].concat();
        let mut sent = Out::new();
        // over the end of the numbers
        (0..100u16).for_each(|i| a.s.send(false, &packet(65_500u16.wrapping_add(i)), now, &mut sent));
        assert_eq!((sent.len(), sent[0].0, sent[0].1.len()), (100, b.at, 62 + 16));
        // lost: 65535 and 2; 65500 is too long ago, 200 was never there
        let mut nack = vec![0x81, 205, 0, 5, 0, 0, 0, 1, 0, 0, 0, 7];
        for (seq, more) in [(65_535u16, 1u16 << 2), (65_500, 0), (200, 0)] {
            nack.extend([seq.to_be_bytes(), more.to_be_bytes()].concat());
        }
        let pli = [0x81, 206, 0, 2, 0, 0, 0, 1, 0, 0, 0, 7];
        let both = [&nack[..], &pli].concat();
        let ask = |b: &mut Side, a: &mut Side, now| {
            let (mut out, mut back) = (Out::new(), Out::new());
            b.s.send(true, &both, now, &mut out);
            a.s.input(b.at, &out[0].1, now, &mut back);
            back.retain(|(_, d)| d[0] >= 128);
            back
        };
        let back = ask(&mut b, &mut a, now);
        assert_eq!(back, [sent[35].clone(), sent[38].clone()]);
        assert!(a.s.wanted.load(Ordering::Relaxed));
        a.s.key_sent(now);
        assert!(!a.s.wanted.load(Ordering::Relaxed));
        assert!(ask(&mut b, &mut a, now).is_empty(), "not twice at once");
        assert!(!a.s.wanted.load(Ordering::Relaxed), "one has just been sent");
        now += KEY_PAUSE;
        a.s.poll(now, &mut Out::new());
        assert!(a.s.wanted.swap(false, Ordering::Relaxed), "but it is not forgotten");
        // two of a hundred were lost: now they come twice, and the others with pauses
        assert!(a.s.pause().is_some_and(|p| p <= Duration::from_millis(3)));
        assert_eq!(ask(&mut b, &mut a, now).len(), 2);
        let mut copies = Out::new();
        a.s.poll(now + COPY_PAUSE, &mut copies);
        assert_eq!(copies.iter().filter(|(_, d)| d[0] == 0x80).collect::<Vec<_>>(), [&sent[35], &sent[38]]);
        assert!(a.s.wanted.load(Ordering::Relaxed));
        // it gets better
        (2..40).for_each(|i| a.s.traffic.poll(now + Duration::from_secs(i)));
        assert!(a.s.pause().is_none() && a.s.traffic.copies() == 1);
        // the end
        let mut out = Out::new();
        b.s.close(&mut out);
        for (_, d) in &out {
            a.s.input(b.at, d, now, &mut Out::new());
        }
        assert_eq!(a.s.failure(), Some("the server closed the connection"));
    }

    #[test]
    fn repetitions_in_a_stream_of_their_own() {
        let (mut a, mut b, mut now) = two(false, false);
        let wish = Arc::new(rate_wish::Shared::default());
        wish.full.store(4_000_000, Ordering::Relaxed);
        let extras = Extras { ssrc: 7, again: Some((107, 9)), numbers: Some(3), time: Some(2) };
        a.s.agree(vec![extras]);
        a.s.follow(wish.clone());
        run(&mut a, &mut b, &mut now, 1000, &mut || false);
        let theirs = |b: &Side, d: &[u8]| b.s.keys.as_ref().unwrap().1.open(d, &mut Received::default());
        let ask = |b: &mut Side, a: &mut Side, now, report: &[u8]| {
            let (mut out, mut back) = (Out::new(), Out::new());
            b.s.send(true, report, now, &mut out);
            a.s.input(b.at, &out[0].1, now, &mut back);
            back.retain(|(_, d)| d[0] >= 128);
            back
        };
        let mut sent = Out::new();
        for i in 0..200u8 {
            let packet = [&[0x80, 0x80 | 106, 0, i, 0, 0, 0, 1, 0, 0, 0, 7][..], &[i; 50]].concat();
            a.s.send(false, &packet, now, &mut sent);
        }
        let plain = theirs(&b, &sent[5].1).unwrap();
        assert_eq!((plain.len(), &plain[12..20]), (62 + 12, &[0xbe, 0xde, 0, 2, 0x31, 0, 5, 0x22][..]));
        assert_eq!((plain[23], &plain[24..]), (0, &[5; 50][..]));
        let nack = [0x81, 205, 0, 3, 0, 0, 0, 1, 0, 0, 0, 7, 0, 150, 0, 0];
        for round in 0..10 {
            let back = ask(&mut b, &mut a, now, &nack);
            now += REPEAT_PAUSE;
            if round >= MOST_REPEATS {
                assert!(back.is_empty(), "it is enough");
                continue;
            }
            let d = &back[0].1;
            if round > 0 {
                assert_eq!((back.len(), d), (1, &sent[150].1), "who asks again gets the packet itself");
                continue;
            }
            let plain = theirs(&b, d).unwrap();
            assert_eq!((plain[1], &plain[4..12]), (0x80 | 107, &[0, 0, 0, 1, 0, 0, 0, 9][..]));
            assert_eq!(&plain[24..], [&[0, 150][..], &[150; 50]].concat());
        }
        // half of them did not arrive: the encoder is told
        now += Duration::from_secs(1);
        let report = |first: u8, time: u8| {
            let mut r = vec![0x8f, 205, 0, 6, 0, 0, 0, 1, 0, 0, 0, 7, 0, first, 0, 28, 0, 0, time, 0];
            r.extend([0xaa, 0xaa, 0xaa, 0xaa]);
            r.extend([4; 14]);
            r.extend([0, 0]);
            r[3] = (r.len() / 4 - 1) as u8;
            r
        };
        for i in 0..7 {
            ask(&mut b, &mut a, now, &report(i * 28, 100 + i * 6));
            now += Duration::from_millis(400);
        }
        a.s.poll(now, &mut Out::new());
        let limit = wish.limit.load(Ordering::Relaxed);
        assert!((64_000..1_000_000).contains(&limit), "{limit}");
    }

    #[test]
    fn rubbish() {
        let (mut a, mut b, mut now) = two(true, false);
        run(&mut a, &mut b, &mut now, 1000, &mut || false);
        let all = std::mem::take(&mut a.got);
        for d in &all {
            for n in 0..d.len() {
                let mut d = d.clone();
                d[n] ^= 0x41;
                a.s.input(b.at, &d[..], now, &mut Out::new());
                a.s.input("10.9.9.9:9".parse().unwrap(), &d[..n], now, &mut Out::new());
            }
        }
        assert!(a.s.is_ready(), "{:?}", a.s.failed);
    }
}
