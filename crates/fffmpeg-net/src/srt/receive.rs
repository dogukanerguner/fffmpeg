//! The receiving half of a connection: packets are put in order, missing ones asked for, and
//! each is handed out a fixed time after it was sent (draft-sharabayko-srt-01, 4.5 to 4.8).
use super::crypto::Keys;
use super::options::SrtOptions;
use super::packet::{seq_add, seq_diff, Data};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

enum Slot {
    /// Not here: since when, and when it was asked for.
    Missing(Instant, Option<Instant>),
    /// The sender has given it up.
    Gone,
    /// When it was sent, on the peer's clock, and the flag of the key that it needs: in counter
    /// mode it is decrypted when it is handed out. The message with the key may come later.
    Here(i64, Vec<u8>, u8),
}

#[derive(Default, Debug, PartialEq)]
pub struct Totals {
    pub packets: u64,
    /// Never came, or came too late.
    pub lost: u64,
    pub again: u64,
    pub no_room: u64,
    pub unreadable: u64,
}

/// An acknowledgement: number, sequence number and free packets.
pub struct Ack {
    pub number: u32,
    pub seq: u32,
    pub free: u32,
}

/// Clock differences are averaged over so many round trips.
const DRIFT_SAMPLES: i64 = 1000;

pub struct Receiver {
    base: u32,
    slots: VecDeque<Slot>,
    room: usize,
    latency: i64,
    drop_late: bool,
    repeat: bool,
    /// Packets overtake each other: a gap is only reported after so many microseconds.
    patience: i64,
    /// With `lossmaxttl` it is counted in packets behind the gap instead: at most this many ...
    most_behind: Option<usize>,
    /// ... and as many as were seen so far.
    behind: usize,
    /// Gaps that were not reported yet.
    unreported: bool,
    start: Instant,
    /// Our time (microseconds from `start`) less the peer's.
    offset: i64,
    last_time: i64,
    drift: (i64, i64),
    pub keys: Option<Keys>,
    /// The last packets with the first and with the second key.
    last: [Option<u32>; 2],
    /// Round trip and its variance, in microseconds.
    pub rtt: i64,
    pub rtt_var: i64,
    measured: bool,
    first_rtt: i64,
    acks: VecDeque<(u32, u32, Instant)>,
    number: u32,
    /// What the peer knows we have.
    confirmed: u32,
    acked: (u32, u32, Option<Instant>),
    since_ack: u32,
    /// Bytes and packets of this second, and of the last.
    count: (Instant, u64, u64),
    pub rates: (u32, u32),
    pub totals: Totals,
}

impl Receiver {
    pub fn new(
        o: &SrtOptions,
        isn: u32,
        keys: Option<Keys>,
        latency: Duration,
        start: Instant,
        (at, time): (Instant, u32),
    ) -> Receiver {
        Receiver {
            base: isn & 0x7fff_ffff,
            slots: VecDeque::new(),
            room: o.window,
            latency: latency.as_micros() as i64,
            drop_late: o.drop_late,
            repeat: o.periodic_nak,
            patience: 0,
            most_behind: o.loss_max_ttl,
            behind: 0,
            unreported: false,
            start,
            offset: at.saturating_duration_since(start).as_micros() as i64 - time as i64,
            last_time: time as i64,
            drift: (0, 0),
            keys,
            last: [None; 2],
            rtt: 100_000,
            rtt_var: 50_000,
            measured: false,
            first_rtt: 0,
            acks: VecDeque::new(),
            number: 0,
            confirmed: isn & 0x7fff_ffff,
            acked: (isn & 0x7fff_ffff, u32::MAX, None),
            since_ack: 0,
            count: (at, 0, 0),
            rates: (0, 0),
            totals: Totals::default(),
        }
    }

    fn micros(&self, now: Instant) -> i64 {
        now.saturating_duration_since(self.start).as_micros() as i64
    }

    /// The 32 bits of a timestamp are the end of a longer one near the last.
    fn unwrap_time(&mut self, time: u32) -> i64 {
        let t = self.last_time + time.wrapping_sub(self.last_time as u32) as i32 as i64;
        self.last_time = self.last_time.max(t);
        t
    }

    /// Take a packet. Returns what must be asked for at once.
    pub fn data(&mut self, d: &Data, now: Instant) -> Option<(u32, u32)> {
        let at = seq_diff(d.seq, self.base);
        self.count.1 += d.payload.len() as u64;
        self.count.2 += 1;
        self.totals.again += d.retransmitted as u64;
        if at < 0 {
            return None;
        }
        let at = at as usize;
        if at >= self.room {
            self.totals.no_room += 1;
            return None;
        }
        let time = self.unwrap_time(d.time);
        if let Some(last) = (d.key as usize).checked_sub(1).and_then(|i| self.last.get_mut(i)) {
            *last = Some(last.filter(|l| seq_diff(*l, d.seq) > 0).unwrap_or(d.seq));
        }
        let mut payload = d.payload.to_vec();
        let mut key = d.key;
        if key != 0 && self.keys.as_ref().is_some_and(|k| k.gcm) {
            // (a changed packet: ask for it again, there may still be time)
            if !self.keys.as_ref().is_some_and(|k| k.open(key, d.seq, d.header, &mut payload)) {
                self.totals.unreadable += 1;
                return None;
            }
            key = 0;
        }
        let known = self.slots.len();
        let tolerant = if self.most_behind.is_some() { self.behind > 0 } else { self.patience > 0 };
        while self.slots.len() <= at {
            self.slots.push_back(Slot::Missing(now, (!tolerant).then_some(now)));
        }
        match self.slots[at] {
            Slot::Here(..) => return None,
            // It was not lost, only slower than the ones behind it.
            Slot::Missing(since, _) if at < known && !d.retransmitted => {
                let late = now.saturating_duration_since(since).as_micros() as i64 * 5 / 4;
                self.patience = self.patience.max(late).min(self.latency / 8);
                if let Some(most) = self.most_behind {
                    self.behind = self.behind.max(known - 1 - at).min(most);
                }
            }
            // (forgotten slowly)
            Slot::Missing(..) if at < known => self.patience -= (self.patience + 63) / 64,
            _ => {}
        }
        self.slots[at] = Slot::Here(time, payload, key);
        self.totals.packets += 1;
        self.since_ack += 1;
        if at > known && tolerant {
            self.unreported = true;
            return None;
        }
        (at > known).then(|| (seq_add(self.base, known as u32), seq_add(self.base, at as u32 - 1)))
    }

    /// The peer announces a key. False: we cannot read that.
    pub fn new_key(&mut self, message: &[u8], passphrase: &str) -> bool {
        self.keys.get_or_insert_with(Keys::default).read_next(message, passphrase, self.last).is_ok()
    }

    /// The sender does not have these any more.
    pub fn dropped(&mut self, first: u32, last: u32) {
        let (a, b) = (seq_diff(first, self.base).max(0), seq_diff(last, self.base));
        for i in a..=b.min(self.slots.len() as i32 - 1) {
            if let s @ Slot::Missing(..) = &mut self.slots[i as usize] {
                *s = Slot::Gone;
            }
        }
    }

    /// Hand out what is due (`all`: everything). Returns when to ask again.
    pub fn deliver(&mut self, now: Instant, all: bool, out: &mut dyn FnMut(&[u8])) -> Option<Instant> {
        let clock = self.micros(now);
        loop {
            let next = self.slots.iter().position(|s| matches!(s, Slot::Here(..)))?;
            let Slot::Here(time, ..) = self.slots[next] else { return None };
            let due = time + self.offset + self.latency;
            if due > clock && !all {
                return Some(self.start + Duration::from_micros(due.max(0) as u64));
            }
            let missing = self.slots.iter().take(next).any(|s| matches!(s, Slot::Missing(..)));
            if missing && !self.drop_late && !all {
                return None;
            }
            self.totals.lost += next as u64;
            self.slots.drain(..next);
            self.base = seq_add(self.base, next as u32 + 1);
            if let Some(Slot::Here(_, mut data, key)) = self.slots.pop_front() {
                let seq = seq_add(self.base, 0x7fff_ffff);
                if key != 0 && !self.keys.as_ref().is_some_and(|k| k.open(key, seq, &[], &mut data)) {
                    self.totals.unreadable += 1;
                    data.clear();
                }
                out(&data);
            }
        }
    }

    /// The first one that is not here.
    fn next_missing(&self) -> u32 {
        let n = self.slots.iter().position(|s| matches!(s, Slot::Missing(..))).unwrap_or(self.slots.len());
        seq_add(self.base, n as u32)
    }

    /// A full acknowledgement, if there is news or the last one may be lost.
    pub fn ack(&mut self, now: Instant) -> Option<Ack> {
        let period = now.saturating_duration_since(self.count.0);
        if period >= Duration::from_secs(1) {
            let per_second = |n: u64| (n as f64 / period.as_secs_f64()) as u32;
            self.rates = (per_second(self.count.2), per_second(self.count.1));
            self.count = (now, 0, 0);
        }
        let seq = self.next_missing();
        let free = (self.room - self.slots.len()) as u32;
        let (last, told, at) = self.acked;
        let more_room = told < self.room as u32 / 2 && free > told;
        let wait = Duration::from_micros((self.rtt + 4 * self.rtt_var) as u64);
        let unheard = seq != self.confirmed && at.is_none_or(|t| now.saturating_duration_since(t) > wait);
        if seq == last && !more_room && !unheard {
            return None;
        }
        self.acked = (seq, free, Some(now));
        self.since_ack = 0;
        self.number = self.number.wrapping_add(1).max(1);
        if self.acks.len() == 64 {
            self.acks.pop_front();
        }
        self.acks.push_back((self.number, seq, now));
        Some(Ack { number: self.number, seq, free })
    }

    /// Between two full ones, when much comes in.
    pub fn light_ack(&mut self) -> Option<u32> {
        (self.since_ack >= 64).then(|| {
            self.since_ack = 0;
            self.next_missing()
        })
    }

    /// The answer to a full acknowledgement: a round trip, and a look at the peer's clock.
    pub fn ackack(&mut self, number: u32, time: u32, now: Instant) {
        let Some(i) = self.acks.iter().position(|a| a.0 == number) else { return };
        let (_, seq, sent) = self.acks[i];
        self.acks.drain(..=i);
        self.confirmed = seq;
        let rtt = now.saturating_duration_since(sent).as_micros() as i64;
        if self.measured {
            self.rtt_var = (3 * self.rtt_var + (self.rtt - rtt).abs()) / 4;
            self.rtt = (7 * self.rtt + rtt) / 8;
        } else {
            (self.rtt, self.rtt_var, self.first_rtt, self.measured) = (rtt, rtt / 2, rtt, true);
        }
        let there = self.last_time + time.wrapping_sub(self.last_time as u32) as i32 as i64;
        // A longer way is not a slower clock.
        let sample = self.micros(now) - there - self.offset - (rtt - self.first_rtt) / 2;
        self.drift = (self.drift.0 + sample, self.drift.1 + 1);
        if self.drift.1 == DRIFT_SAMPLES {
            self.offset += self.drift.0 / DRIFT_SAMPLES;
            self.drift = (0, 0);
        }
    }

    pub fn has_unreported(&self) -> bool {
        self.unreported
    }

    /// What has to be asked for now: for the first time, or again after a while.
    pub fn overdue(&mut self, now: Instant) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = Vec::new();
        self.unreported = false;
        let patience = Duration::from_micros(self.patience as u64);
        let wait = Duration::from_micros((self.rtt + 4 * self.rtt_var).max(20_000) as u64);
        let last = self.slots.len().saturating_sub(1);
        for (i, s) in self.slots.iter_mut().enumerate() {
            let Slot::Missing(since, asked) = s else { continue };
            let due = match asked {
                Some(t) => self.repeat && now.saturating_duration_since(*t) >= wait,
                None => match self.most_behind {
                    // (nothing may follow for a long time)
                    Some(_) => last - i >= self.behind || now.saturating_duration_since(*since) >= wait,
                    None => now.saturating_duration_since(*since) >= patience,
                },
            };
            if !due {
                self.unreported |= asked.is_none();
                continue;
            }
            *asked = Some(now);
            let seq = seq_add(self.base, i as u32);
            match out.last_mut() {
                Some((_, b)) if seq_add(*b, 1) == seq => *b = seq,
                _ => out.push((seq, seq)),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::packet::{self, Packet};
    use super::*;

    /// A sender that takes a third key while packets with the first are still missing.
    #[test]
    fn packets_with_a_replaced_key() {
        for gcm in [false, true] {
            let o = SrtOptions::parse("srt://h:1?tlpktdrop=0", &Default::default()).unwrap();
            let now = Instant::now();
            let isn = 0x7fff_fffc;
            let mut keys = Keys::generate(16, gcm).unwrap();
            let mut ours = Keys::default();
            ours.read(&keys.message("correct horse"), "correct horse").unwrap();
            let mut r = Receiver::new(&o, isn, Some(ours), Duration::ZERO, now, (now, 0));
            let send = |keys: &Keys, n: u32| {
                let mut p = packet::data(seq_add(isn, n), n + 1, keys.active, 0, 1, &[n as u8; 50]);
                keys.seal(seq_add(isn, n), &mut p);
                p
            };
            let take = |r: &mut Receiver, p: &[u8]| match packet::parse(p) {
                Some(Packet::Data(d)) => drop(r.data(&d, now)),
                _ => panic!("no data"),
            };
            // three packets with each key; 1 and 2 are lost, and 7 (with the third key)
            let mut late = Vec::new();
            for n in 0..9 {
                if n > 0 && n % 3 == 0 {
                    keys.switch();
                }
                if n % 3 == 1 {
                    keys.prepare_next().unwrap();
                }
                let p = send(&keys, n);
                // (the message may come more than once; with GCM it has to come in time)
                if n == if gcm { 4 } else { 7 } || n == 1 {
                    (0..2).for_each(|_| assert!(r.new_key(&keys.message("correct horse"), "correct horse")));
                }
                if [1, 2, 7].contains(&n) {
                    late.push(p);
                } else {
                    take(&mut r, &p);
                }
            }
            late.iter().rev().for_each(|p| take(&mut r, p));
            let mut got = Vec::new();
            r.deliver(now, true, &mut |d| got.push(d.to_vec()));
            assert_eq!(got, (0..9).map(|n| vec![n; 50]).collect::<Vec<_>>(), "gcm {gcm}");
            assert_eq!(r.totals.unreadable, 0);
        }
    }
}
