//! What happens on the one UDP port of a WebRTC connection, without the port itself and
//! without a clock: ICE finds the way, DTLS agrees on keys, then SRTP goes out and the
//! server's wishes come in.
use super::ice::{Ice, Login, Out};
use super::srtp::{Context, Rollover};
use super::{cert, crypto};
use crate::log::verbose;
use dimpl::{Config, Dtls, DtlsCertificate, Output, SrtpProfile};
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

struct Sent {
    seq: u16,
    data: Vec<u8>,
    again: Option<Instant>,
}

/// One stream.
struct Track {
    ssrc: u32,
    rollover: Rollover,
    history: VecDeque<Sent>,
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

pub struct Session {
    traffic: Traffic,
    /// Copies of lost packets that go out in a moment.
    later: VecDeque<(Instant, SocketAddr, Vec<u8>)>,
    ice: Ice,
    dtls: Dtls,
    client: bool,
    started: bool,
    due: Option<Instant>,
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

impl Session {
    /// `keep`: so many packets of each stream can be sent again.
    pub fn new(
        ends: Ends,
        certificate: DtlsCertificate,
        limit: Duration,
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
            // The pauses double. How often it is tried is up to `limit` alone: with the four times
            // that are usual, bad networks and slow servers were given up on early.
            .flight_start_rto(Duration::from_millis(100))
            .flight_retries(1000)
            .handshake_timeout(limit)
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
            buf: vec![0; 4096],
            #[cfg(test)]
            material: Vec::new(),
        })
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
                self.dtls_output(out);
            }
            // reports: their types, which are not the marker and a payload type (RFC 5761)
            Some(128..=191) if data.get(1).is_some_and(|t| (192..=223).contains(t)) => {
                let Some((_, theirs)) = &mut self.keys else { return };
                if let Some(report) = theirs.open_report(data) {
                    self.report(&report, now, out);
                }
            }
            _ => {}
        }
        self.poll(now, out);
    }

    fn start(&mut self, now: Instant) {
        if !self.started {
            self.started = true;
            if let Err(e) = self.dtls.handle_timeout(now) {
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
            self.dtls_output(out);
        }
        if self.started && self.due.is_some_and(|d| d <= now) {
            if let Err(e) = self.dtls.handle_timeout(now) {
                self.fail(format!("DTLS: {e}"));
            }
            self.dtls_output(out);
        }
    }

    fn dtls_output(&mut self, out: &mut Out) {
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
    pub fn send(&mut self, is_report: bool, packet: &[u8], out: &mut Out) {
        let (Some((ours, _)), Some(to)) = (&mut self.keys, self.ice.chosen()) else { return };
        if !self.trusted || self.failed.is_some() || packet.len() < 12 {
            return;
        }
        let mut data = Vec::with_capacity(packet.len() + super::srtp::OVERHEAD);
        data.extend_from_slice(packet);
        if is_report {
            ours.protect_report(&mut data);
            out.push((to, data));
            return;
        }
        let ssrc = u32::from_be_bytes([packet[8], packet[9], packet[10], packet[11]]);
        let i = self.tracks.iter().position(|t| t.ssrc == ssrc).unwrap_or_else(|| {
            self.tracks.push(Track { ssrc, rollover: Rollover::default(), history: VecDeque::new() });
            self.tracks.len() - 1
        });
        let t = &mut self.tracks[i];
        ours.protect(&mut data, &mut t.rollover);
        if t.history.len() >= self.keep {
            t.history.pop_front();
        }
        t.history.push_back(Sent { seq: u16::from_be_bytes([packet[2], packet[3]]), data: data.clone(), again: None });
        out.push((to, data));
        self.traffic.sent += 1;
    }

    /// When packets get lost: the pause between two of them. A server that waits for a missing one
    /// until so many others have come (MediaMTX: 64) must not get those in one burst. (A quarter
    /// faster than the average: with half as much again fewer pictures came through.)
    pub fn pause(&self) -> Option<Duration> {
        let t = &self.traffic;
        (t.is_lossy() && t.rate > 1.0).then(|| Duration::from_secs_f64((1.0 / (t.rate * 1.25)).min(0.003)))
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
        if p.again.is_none_or(|a| now.saturating_duration_since(a) >= REPEAT_PAUSE) {
            self.traffic.lost += p.again.is_none() as u32;
            p.again = Some(now);
            self.resent += 1;
            out.push((to, p.data.clone()));
            for i in 1..self.traffic.copies() {
                self.later.push_back((now + COPY_PAUSE * i, to, p.data.clone()));
            }
        }
    }

    /// Say goodbye.
    pub fn close(&mut self, out: &mut Out) {
        if self.started && self.failed.is_none() && self.dtls.close().is_ok() {
            self.dtls_output(out);
        }
        self.fail("closed");
    }
}

#[cfg(test)]
mod tests {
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
                Duration::from_secs(60),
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
                let mut late = 0;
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
                    while !a.s.is_ready() && took < 50_000 {
                        run(&mut a, &mut b, &mut now, 100, &mut lost);
                        took += 100;
                    }
                    late += u32::from(!a.s.is_ready());
                }
                assert!(late <= 2, "client {client}, 1 of {k} lost: {late} of 20 did not finish");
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
            a.s.send(false, &[0x80; 100], &mut out);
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
        (0..100u16).for_each(|i| a.s.send(false, &packet(65_500u16.wrapping_add(i)), &mut sent));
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
            b.s.send(true, &both, &mut out);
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
