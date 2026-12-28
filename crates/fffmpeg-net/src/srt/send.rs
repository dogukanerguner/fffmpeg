//! The sending half of a connection: packets are kept until the peer has them, sent again
//! when it asks, and given up when they would come too late.
use super::crypto::Keys;
use super::options::SrtOptions;
use super::packet::{self, control, seq_add, seq_diff};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Packets that wait for their first transmission; more, and the writer has to wait.
const WAITING: usize = 1024;
/// So much may be sent at once when the clock was not looked at for a while.
const BURST: Duration = Duration::from_millis(2);
/// What IP, UDP and SRT add to a payload.
const OVERHEAD: usize = 44;

struct Stored {
    /// The payload; from its first transmission on the whole packet, encrypted.
    packet: Vec<u8>,
    message: u32,
    /// When the program gave it to us; then its time stamp (`Sender::seal`).
    at: Instant,
    /// When it was sent last.
    sent: Option<Instant>,
    again: bool,
    /// Asked for by the peer (and not a guess of ours).
    resent: bool,
}

#[derive(Default, Debug, PartialEq)]
pub struct Totals {
    pub packets: u64,
    pub again: u64,
    pub dropped: u64,
}

pub struct Sender {
    peer_id: u32,
    start: Instant,
    /// The packets from `base` on: sent ones that are not acknowledged, then new ones.
    store: VecDeque<Stored>,
    base: u32,
    /// The number of sent ones.
    sent: usize,
    message: u32,
    own_window: usize,
    peer_window: usize,
    /// When the peer last confirmed something (or could have begun to).
    pub progress: Instant,
    /// So many packets may be kept (`sndbuf`).
    room: usize,
    pub keys: Option<Keys>,
    passphrase: String,
    encrypted: u64,
    refresh: u64,
    announce: u64,
    /// The next key is made (and announced), after so many packets with this one.
    prepared: bool,
    announced: u64,
    /// The first packet with this key.
    key_since: u32,
    /// The announcement of the next key until it is confirmed, and when it was sent.
    news: Option<(Vec<u8>, Instant)>,
    options: SrtOptions,
    next: Instant,
    rate: u64,
    measured: (Instant, u64),
    /// Older packets are given up.
    limit: Option<Duration>,
    /// A time stamp may be so much older than the transmission.
    backdated: Duration,
    pub totals: Totals,
}

impl Sender {
    pub fn new(
        o: &SrtOptions,
        c: (u32, u32, Instant),
        keys: Option<Keys>,
        (peer_window, peer_latency, peer_drops): (u32, Duration, bool),
        now: Instant,
    ) -> Sender {
        let (peer_id, isn, start) = c;
        let limit = o.send_drop_delay.filter(|_| o.drop_late && peer_drops);
        Sender {
            peer_id,
            start,
            store: VecDeque::new(),
            base: isn & 0x7fff_ffff,
            sent: 0,
            message: 1,
            own_window: o.window,
            peer_window: peer_window as usize,
            progress: now,
            room: o.send_window,
            keys,
            passphrase: o.passphrase.clone().unwrap_or_default(),
            encrypted: 0,
            refresh: o.key_refresh,
            announce: o.key_announce,
            prepared: false,
            announced: 0,
            key_since: isn & 0x7fff_ffff,
            news: None,
            options: o.clone(),
            next: now,
            rate: o.rate(0),
            measured: (now, 0),
            limit: limit.map(|d| (d + peer_latency).max(Duration::from_secs(1)) + Duration::from_millis(20)),
            backdated: peer_latency / 8,
            totals: Totals::default(),
        }
    }

    /// Room for more?
    pub fn ready(&self) -> bool {
        self.store.len() - self.sent < WAITING && self.store.len() < self.room
    }

    /// Everything has arrived (or was given up).
    pub fn idle(&self) -> bool {
        self.store.is_empty()
    }

    /// Take the payload of a packet.
    pub fn push(&mut self, payload: &[u8], now: Instant) {
        let message = self.message;
        self.message = match message + 1 {
            m if m >> 26 == 0 => m,
            _ => 1,
        };
        self.measured.1 += (payload.len() + OVERHEAD) as u64;
        self.store.push_back(Stored {
            packet: payload.to_vec(),
            message,
            at: now,
            sent: None,
            again: false,
            resent: false,
        });
    }

    /// Make the packet of a payload that is sent for the first time.
    fn seal(&mut self, i: usize, now: Instant) {
        let seq = seq_add(self.base, i as u32);
        let p = &mut self.store[i];
        // The peer hands it out a fixed time after its time stamp. If it had to wait here (for
        // room at the peer), that must not be taken from the time there is to send it again.
        p.at = p.at.max(now.checked_sub(self.backdated).unwrap_or(p.at));
        let time = p.at.saturating_duration_since(self.start).as_micros() as u32;
        let key = self.keys.as_ref().map_or(0, |k| k.active);
        p.packet = packet::data(seq, p.message, key, time, self.peer_id, &p.packet);
        if let Some(k) = &self.keys {
            k.seal(seq, &mut p.packet);
            self.encrypted += 1;
        }
    }

    /// Announce, change and forget keys.
    fn change_keys(&mut self, now: Instant) {
        let behind = seq_diff(self.key_since, self.base) > 0;
        let next = seq_add(self.base, self.sent as u32);
        let Some(k) = &mut self.keys else { return };
        if self.encrypted >= self.announce && !self.prepared {
            k.forget_old();
        }
        // The next key takes the place of the last one at the peer, who must not need that for
        // packets that are still to be sent (again): it would make rubbish of them.
        if self.encrypted + self.announce >= self.refresh && !self.prepared && !behind && k.prepare_next().is_ok() {
            let long_ago = now.checked_sub(Duration::from_secs(1)).unwrap_or(now);
            self.news = Some((k.message(&self.passphrase), long_ago));
            (self.prepared, self.announced) = (true, self.encrypted);
        }
        // A peer that has not confirmed the new key could not read it.
        let noticed = self.encrypted >= self.refresh.max(self.announced + self.announce);
        if self.prepared && noticed && self.news.is_none() {
            k.switch();
            (self.encrypted, self.prepared, self.key_since) = (0, false, next);
        }
    }

    pub fn key_confirmed(&mut self, answer: &[u8]) {
        if self.news.as_ref().is_some_and(|(m, _)| m == answer) {
            self.news = None;
        }
    }

    pub fn acknowledged(&mut self, seq: u32, window: Option<u32>, now: Instant) {
        let n = seq_diff(seq, self.base);
        if n < 0 || n as usize > self.sent {
            return;
        }
        if n > 0 {
            self.store.drain(..n as usize);
            self.sent -= n as usize;
            self.base = seq;
            self.progress = now;
        }
        self.peer_window = window.map_or(self.peer_window.saturating_sub(n as usize), |w| w as usize);
    }

    /// The peer misses these. Returns those that are gone.
    pub fn lost(&mut self, ranges: &[(u32, u32)], rtt: Duration, now: Instant) -> Vec<(u32, u32)> {
        let mut gone = Vec::new();
        for &(a, b) in ranges {
            let (first, last) = (seq_diff(a, self.base), seq_diff(b, self.base));
            if last < first {
                continue;
            }
            if first < 0 {
                gone.push((a, if last < 0 { b } else { seq_add(self.base, 0x7fff_ffff) }));
            }
            for i in first.max(0) as usize..((last + 1).max(0) as usize).min(self.sent) {
                let p = &mut self.store[i];
                // Asked for twice while the answer is on its way.
                let recent = p.resent && p.sent.is_some_and(|t| now.saturating_duration_since(t) < rtt);
                p.again |= !recent;
            }
        }
        gone
    }

    fn give_up(&mut self, now: Instant) {
        let Some(limit) = self.limit else { return };
        while self.sent > 0 && self.store.front().is_some_and(|p| now.saturating_duration_since(p.at) > limit) {
            self.store.pop_front();
            self.sent -= 1;
            self.base = seq_add(self.base, 1);
            self.totals.dropped += 1;
        }
    }

    /// The way to the peer is slower than the stream: forget what is older than it may be, as
    /// if it was lost.
    pub fn catch_up(&mut self, now: Instant) {
        let limit = self.limit.unwrap_or(Duration::from_secs(1));
        while self.store.front().is_some_and(|p| now.saturating_duration_since(p.at) > limit) {
            self.store.pop_front();
            self.totals.packets += (self.sent == 0) as u64;
            self.sent = self.sent.saturating_sub(1);
            self.base = seq_add(self.base, 1);
            self.totals.dropped += 1;
        }
    }

    /// Send what is due. `rto`: after this time an answer should have come.
    pub fn pump(&mut self, now: Instant, rto: Duration, send: &mut dyn FnMut(&[u8])) {
        self.change_keys(now);
        if let Some((message, at)) = &mut self.news {
            if now.saturating_duration_since(*at) >= rto {
                *at = now;
                let time = now.saturating_duration_since(self.start).as_micros() as u32;
                // 3: a key request
                send(&packet::control(control::USER, 3, 0, time, self.peer_id, message));
            }
        }
        self.give_up(now);
        let period = now.saturating_duration_since(self.measured.0);
        if period >= Duration::from_secs(1) {
            self.rate = self.options.rate((self.measured.1 as f64 / period.as_secs_f64()) as u64);
            self.measured = (now, 0);
        }
        // If the last packets are lost, the peer does not know that they exist.
        if let Some(last) = self.sent.checked_sub(1) {
            let quiet = |t: Instant| now.saturating_duration_since(t) > rto;
            if quiet(self.progress) && self.store[last].sent.is_some_and(quiet) {
                self.store[last].again = true;
            }
        }
        self.next = self.next.max(now.checked_sub(BURST).unwrap_or(now));
        let mut from = 0;
        while self.next <= now {
            let again = (from..self.sent).find(|i| self.store[*i].again);
            let i = match again {
                Some(i) => i,
                None => {
                    from = self.sent;
                    let window = self.own_window.min(self.peer_window).max(1);
                    if self.sent >= window || self.sent == self.store.len() {
                        break;
                    }
                    self.sent
                }
            };
            if i == self.sent {
                self.seal(i, now);
            }
            let p = &mut self.store[i];
            if p.sent.is_some() {
                packet::mark_retransmitted(&mut p.packet);
                self.totals.again += 1;
                (p.again, p.resent) = (false, true);
                from = i + 1;
            } else {
                if i == 0 {
                    self.progress = now;
                }
                self.sent += 1;
                self.totals.packets += 1;
            }
            p.sent = Some(now);
            send(&p.packet);
            let size = (p.packet.len() + 28) as u64;
            self.next += Duration::from_nanos(size * 1_000_000_000 / self.rate.max(1));
        }
    }

    /// Is there anything that only waits for its time?
    pub fn waiting(&self) -> bool {
        self.store.len() > self.sent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_waits_for_the_packets_of_the_one_it_replaces() {
        let url = "srt://h:1?passphrase=correct horse&kmrefreshrate=20&kmpreannounce=5";
        let o = SrtOptions::parse(url, &Default::default()).unwrap();
        let start = Instant::now();
        let keys = Keys::generate(16, false).unwrap();
        let mut s = Sender::new(&o, (1, 0, start), Some(keys), (8192, Duration::ZERO, false), start);
        let (mut key_of, mut announced) = (Vec::new(), 0);
        let mut run = |s: &mut Sender, n: usize, acknowledge: bool| {
            for _ in 0..n {
                let now = start + Duration::from_millis(10 * key_of.len() as u64);
                s.push(&[0; 100], now);
                s.pump(now, Duration::from_millis(50), &mut |p| match packet::parse(p) {
                    Some(packet::Packet::Data(d)) if d.seq as usize == key_of.len() => key_of.push(d.key),
                    Some(packet::Packet::Control(_)) => announced += 1,
                    _ => {}
                });
                if let Some((m, _)) = s.news.clone() {
                    s.key_confirmed(&m);
                }
                if acknowledge {
                    s.acknowledged(key_of.len() as u32, None, now);
                }
            }
            (key_of.last().copied(), announced)
        };
        // the first key replaces none
        let first = run(&mut s, 10, true).0;
        assert_eq!(run(&mut s, 13, false), (Some(3 - first.unwrap()), 1));
        // packet 10 is not there yet: no third key, however long it takes
        assert_eq!(run(&mut s, 100, false), (Some(3 - first.unwrap()), 1));
        assert_eq!(run(&mut s, 10, true), (first, 2));
    }

    #[test]
    fn waiting_for_room_takes_nothing_from_the_latency() {
        let o = SrtOptions::parse("srt://h:1", &Default::default()).unwrap();
        let start = Instant::now();
        // room for two packets
        let mut s = Sender::new(&o, (1, 0, start), None, (2, Duration::from_millis(800), true), start);
        let mut times = Vec::new();
        let mut pump = |s: &mut Sender, at: u64| {
            s.pump(start + Duration::from_millis(at), Duration::from_secs(9), &mut |p| {
                if let Some(packet::Packet::Data(d)) = packet::parse(p) {
                    times.push(d.time / 1000);
                }
            });
        };
        (0..4).for_each(|i| s.push(&[0; 100], start + Duration::from_millis(i)));
        pump(&mut s, 5);
        s.acknowledged(2, Some(2), start + Duration::from_millis(700));
        pump(&mut s, 700);
        // the first two keep the time when they were written, the others are at most 100 ms old
        assert_eq!(times, [0, 1, 600, 600]);
    }
}
