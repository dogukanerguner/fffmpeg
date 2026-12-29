//! What is received: which stream a packet belongs to, and what is missing.
use super::srtp::Received;
use std::collections::VecDeque;
use std::sync::mpsc::SyncSender;
use std::time::{Duration, Instant};

/// A packet that is only late is not asked for.
const PATIENCE: Duration = Duration::from_millis(5);
/// Nor one again within this time. (Longer than most ways there and back.)
const AGAIN: Duration = Duration::from_millis(60);
/// So long it is of use; then only a key picture helps.
pub const USEFUL: Duration = Duration::from_millis(400);
const KEY_PAUSE: Duration = Duration::from_secs(1);
/// A hole larger than this is a sender that has started again.
const LARGEST: u16 = 1000;

struct Missing {
    seq: u16,
    since: Instant,
    asked: Option<Instant>,
}

/// One stream, as the server's answer has it.
pub struct Incoming {
    payload: u8,
    again: Option<u8>,
    video: bool,
    ssrc: Option<u32>,
    next: u16,
    missing: VecDeque<Missing>,
}

impl Incoming {
    pub fn new(payload: u8, again: Option<u8>, video: bool) -> Incoming {
        Incoming { payload, again, video, ssrc: None, next: 0, missing: VecDeque::new() }
    }
}

pub struct Receiver {
    streams: Vec<Incoming>,
    /// By source.
    pub seen: Vec<(u32, Received)>,
    /// Twice the number of the stream, and one more for reports.
    to: SyncSender<(u8, Vec<u8>)>,
    own: u32,
    key: Option<Instant>,
    wants_key: bool,
    /// Packets that came only after they were asked for.
    pub repaired: u64,
}

impl Receiver {
    pub fn new(streams: Vec<Incoming>, own: u32, to: SyncSender<(u8, Vec<u8>)>) -> Receiver {
        Receiver { streams, seen: Vec::new(), to, own, key: None, wants_key: true, repaired: 0 }
    }

    /// What has come from this source; `None`: too many of them.
    pub fn seen(&mut self, ssrc: u32) -> Option<&mut Received> {
        let i = self.seen.iter().position(|(s, _)| *s == ssrc).or_else(|| {
            (self.seen.len() < 16).then(|| {
                self.seen.push((ssrc, Received::default()));
                self.seen.len() - 1
            })
        })?;
        Some(&mut self.seen[i].1)
    }

    fn hand_out(&self, channel: usize, data: Vec<u8>) {
        // (whoever reads too slowly loses something, as with every other live stream)
        let _ = self.to.try_send((channel as u8, data));
    }

    /// A packet, decrypted.
    pub fn packet(&mut self, mut p: Vec<u8>, now: Instant) {
        let Some((h, body)) = crate::rtsp::rtp::parse(&p) else { return };
        if let Some(i) = self.streams.iter().position(|s| s.again == Some(h.payload)) {
            // RFC 4588: the old number is in front of the contents; empty ones only try the way
            let (Some(ssrc), true) = (self.streams[i].ssrc, body.len() > 2) else { return };
            p.truncate(body.end);
            p[0] &= !0x20;
            let old: Vec<u8> = p.drain(body.start..body.start + 2).collect();
            p[2..4].copy_from_slice(&old);
            p[1] = p[1] & 0x80 | self.streams[i].payload;
            p[8..12].copy_from_slice(&ssrc.to_be_bytes());
            self.arrived(i, u16::from_be_bytes([old[0], old[1]]), now);
            self.hand_out(i * 2, p);
        } else if let Some(i) = self.streams.iter().position(|s| s.payload == h.payload) {
            if self.streams[i].ssrc != Some(h.ssrc) {
                let s = &mut self.streams[i];
                (s.ssrc, s.next) = (Some(h.ssrc), h.seq);
                s.missing.clear();
            }
            self.arrived(i, h.seq, now);
            self.hand_out(i * 2, p);
        }
    }

    fn arrived(&mut self, i: usize, seq: u16, now: Instant) {
        let s = &mut self.streams[i];
        let ahead = seq.wrapping_sub(s.next);
        if ahead < LARGEST {
            let new = (0..ahead).map(|n| Missing { seq: s.next.wrapping_add(n), since: now, asked: None });
            s.missing.extend(new);
            s.next = seq.wrapping_add(1);
        } else if ahead < 0x8000 {
            s.missing.clear();
            s.next = seq.wrapping_add(1);
        } else if let Some(at) = s.missing.iter().position(|m| m.seq == seq) {
            self.repaired += s.missing.remove(at).is_some_and(|m| m.asked.is_some()) as u64;
        }
    }

    /// Reports of the server: they go to the streams that they are about.
    pub fn report(&mut self, r: &[u8]) {
        let (sender, bye) = crate::rtsp::rtp::parse_rtcp(r);
        for (i, s) in self.streams.iter().enumerate() {
            if bye || sender.is_some_and(|r| Some(r.ssrc) == s.ssrc) {
                self.hand_out(i * 2 + 1, r.to_vec());
            }
        }
    }

    /// What the server is to be asked for now.
    pub fn wishes(&mut self, now: Instant) -> Vec<Vec<u8>> {
        let mut all = Vec::new();
        let age = |t: Instant| now.saturating_duration_since(t);
        for s in &mut self.streams {
            let Some(ssrc) = s.ssrc else { continue };
            while s.missing.front().is_some_and(|m| age(m.since) > USEFUL) {
                s.missing.pop_front();
                self.wants_key |= s.video;
            }
            let mut list: Vec<(u16, u16)> = Vec::new();
            for m in &mut s.missing {
                if age(m.since) < PATIENCE || m.asked.is_some_and(|a| age(a) < AGAIN) {
                    continue;
                }
                m.asked = Some(now);
                match list.last_mut() {
                    Some((first, more)) if (1..=16).contains(&m.seq.wrapping_sub(*first)) => {
                        *more |= 1 << (m.seq.wrapping_sub(*first) - 1)
                    }
                    _ => list.push((m.seq, 0)),
                }
            }
            for part in list.chunks(64) {
                let mut r = vec![0x81, 205, 0, 2 + part.len() as u8];
                r.extend(self.own.to_be_bytes().iter().chain(&ssrc.to_be_bytes()));
                part.iter().for_each(|(a, b)| r.extend(a.to_be_bytes().iter().chain(&b.to_be_bytes())));
                all.push(r);
            }
            if s.video && self.wants_key && self.key.is_none_or(|k| age(k) >= KEY_PAUSE) {
                (self.wants_key, self.key) = (false, Some(now));
                let mut r = vec![0x81, 206, 0, 2];
                r.extend(self.own.to_be_bytes().iter().chain(&ssrc.to_be_bytes()));
                all.push(r);
            }
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holes() {
        let (to, got) = std::sync::mpsc::sync_channel(100);
        let mut r = Receiver::new(vec![Incoming::new(111, None, false), Incoming::new(96, Some(97), true)], 1, to);
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let packet = |kind: u8, seq: u16, ssrc: u8, body: &[u8]| {
            [&[0x80, kind][..], &seq.to_be_bytes(), &[0, 0, 0, 1, 0, 0, 0, ssrc], body].concat()
        };
        for seq in [65_530u16, 65_531, 65_534, 20, 19] {
            r.packet(packet(96, seq, 7, b"xyz"), at(0));
        }
        r.packet(packet(50, 1, 3, b"unknown"), at(0));
        // the key picture at the beginning, and what is not merely late
        assert_eq!(r.wishes(at(1)), [vec![0x81, 206, 0, 2, 0, 0, 0, 1, 0, 0, 0, 7]]);
        let nack = r.wishes(at(6));
        let first = [0x81, 205, 0, 4, 0, 0, 0, 1, 0, 0, 0, 7, 0xff, 0xfc, 0b1111_1111, 0b1111_1101, 0, 13, 0, 0b1_1111];
        assert_eq!(nack, [first.to_vec()]);
        assert!(r.wishes(at(20)).is_empty());
        // one comes in the other stream, with padding
        let mut again = packet(97 | 0x80, 5, 8, &[0xff, 0xfc, b'a', b'b', 0, 2]);
        again[0] |= 0x20;
        r.packet(again, at(30));
        assert_eq!(r.repaired, 1);
        let last = got.try_iter().last().unwrap();
        assert_eq!(last, (2, packet(96 | 0x80, 65_532, 7, b"ab")));
        assert_eq!(r.wishes(at(70))[0][12..14], 65_533u16.to_be_bytes());
        // too late: a new picture instead
        assert_eq!(r.wishes(at(1100)), [vec![0x81, 206, 0, 2, 0, 0, 0, 1, 0, 0, 0, 7]]);
        assert!(r.wishes(at(3000)).is_empty());
        // reports find their stream
        let mut report = vec![0x80, 200, 0, 6, 0, 0, 0, 7];
        report.resize(28, 0);
        r.report(&report);
        report[7] = 9;
        r.report(&report);
        assert_eq!(got.try_iter().map(|g| g.0).collect::<Vec<_>>(), [3]);
        // rubbish
        for n in 0..20 {
            r.packet(packet(97, 1, 8, b"abcdefgh")[..n].to_vec(), at(3000));
        }
    }
}
