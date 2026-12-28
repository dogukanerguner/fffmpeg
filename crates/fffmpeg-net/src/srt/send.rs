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
    /// The whole packet, encrypted.
    packet: Vec<u8>,
    /// When the program gave it to us.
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
    payload: usize,
    /// Data that does not fill a packet yet, and since when it waits.
    partial: Vec<u8>,
    partial_since: Instant,
    /// The packets from `base` on: sent ones that are not acknowledged, then new ones.
    store: VecDeque<Stored>,
    base: u32,
    /// The number of sent ones.
    sent: usize,
    message: u32,
    own_window: usize,
    peer_window: usize,
    progress: Instant,
    pub keys: Option<Keys>,
    passphrase: String,
    encrypted: u64,
    refresh: u64,
    announce: u64,
    /// The announcement of the next key until it is confirmed, and when it was sent.
    news: Option<(Vec<u8>, Instant)>,
    options: SrtOptions,
    next: Instant,
    rate: u64,
    measured: (Instant, u64),
    /// Older packets are given up.
    limit: Option<Duration>,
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
            payload: o.payload,
            partial: Vec::with_capacity(o.payload),
            partial_since: now,
            store: VecDeque::new(),
            base: isn & 0x7fff_ffff,
            sent: 0,
            message: 1,
            own_window: o.window,
            peer_window: peer_window as usize,
            progress: now,
            keys,
            passphrase: o.passphrase.clone().unwrap_or_default(),
            encrypted: 0,
            refresh: o.key_refresh,
            announce: o.key_announce,
            news: None,
            options: o.clone(),
            next: now,
            rate: o.rate(0),
            measured: (now, 0),
            limit: limit.map(|d| (d + peer_latency).max(Duration::from_secs(1)) + Duration::from_millis(20)),
            totals: Totals::default(),
        }
    }

    /// Room for more?
    pub fn ready(&self) -> bool {
        self.store.len() - self.sent < WAITING
    }

    /// Everything has arrived (or was given up).
    pub fn idle(&self) -> bool {
        self.store.is_empty() && self.partial.is_empty()
    }

    /// Take data, up to what fills a packet.
    pub fn write(&mut self, data: &[u8], now: Instant) -> usize {
        if self.partial.is_empty() {
            self.partial_since = now;
        }
        let n = data.len().min(self.payload - self.partial.len());
        self.partial.extend_from_slice(&data[..n]);
        if self.partial.len() == self.payload {
            self.finish_packet(now);
        }
        n
    }

    /// What was written goes out, though the packet is not full.
    pub fn finish_packet(&mut self, now: Instant) {
        if self.partial.is_empty() {
            return;
        }
        let seq = seq_add(self.base, self.store.len() as u32);
        let time = now.saturating_duration_since(self.start).as_micros() as u32;
        let key = self.keys.as_ref().map_or(0, |k| k.active);
        let mut packet = packet::data(seq, self.message, key, time, self.peer_id, &self.partial);
        if let Some(k) = &self.keys {
            k.apply(key, seq, &mut packet[packet::HEADER..]);
            self.encrypted += 1;
        }
        self.message = match self.message + 1 {
            m if m >> 26 == 0 => m,
            _ => 1,
        };
        self.measured.1 += (self.partial.len() + OVERHEAD) as u64;
        self.partial.clear();
        self.store.push_back(Stored { packet, at: now, sent: None, again: false, resent: false });
    }

    /// Announce, change and forget keys.
    fn change_keys(&mut self, now: Instant) {
        let Some(k) = &mut self.keys else { return };
        if self.encrypted + self.announce == self.refresh && self.news.is_none() && k.prepare_next().is_ok() {
            let long_ago = now.checked_sub(Duration::from_secs(1)).unwrap_or(now);
            self.news = Some((k.message(&self.passphrase), long_ago));
            // (counted once)
            self.encrypted += 1;
        }
        // A peer that has not confirmed the new key could not read it.
        if self.encrypted > self.refresh && self.news.is_none() {
            k.switch();
            self.encrypted = 0;
        }
        if self.encrypted == self.announce {
            k.forget_old();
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

    /// Send what is due. `rto`: after this time an answer should have come.
    pub fn pump(&mut self, now: Instant, rto: Duration, send: &mut dyn FnMut(&[u8])) {
        if !self.partial.is_empty() && now.saturating_duration_since(self.partial_since) > Duration::from_millis(20) {
            self.finish_packet(now);
        }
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
