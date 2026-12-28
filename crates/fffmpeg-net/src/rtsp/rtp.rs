//! RTP and RTCP packets (RFC 3550): headers, putting datagrams in order, and reports.
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Header {
    pub payload: u8,
    pub marker: bool,
    pub seq: u16,
    pub time: u32,
    pub ssrc: u32,
}

fn be32(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4).map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// The header of a packet, and where its payload is.
pub fn parse(b: &[u8]) -> Option<(Header, std::ops::Range<usize>)> {
    if b.len() < 12 || b[0] >> 6 != 2 {
        return None;
    }
    let mut at = 12 + (b[0] & 15) as usize * 4;
    if b[0] & 0x10 != 0 {
        at += 4 + u16::from_be_bytes([*b.get(at + 2)?, *b.get(at + 3)?]) as usize * 4;
    }
    let padding = if b[0] & 0x20 != 0 { *b.last()? as usize } else { 0 };
    let end = b.len().checked_sub(padding).filter(|e| *e >= at)?;
    let header = Header {
        payload: b[1] & 0x7f,
        marker: b[1] & 0x80 != 0,
        seq: u16::from_be_bytes([b[2], b[3]]),
        time: be32(b, 4),
        ssrc: be32(b, 8),
    };
    Some((header, at..end))
}

/// Puts packets in order. A gap is waited for until `delay` has passed or `size` packets
/// wait behind it.
pub struct Order {
    /// The number of the packet that comes next.
    next: Option<i64>,
    held: BTreeMap<i64, (Vec<u8>, Instant)>,
    delay: Duration,
    size: usize,
    pub lost: u64,
    pub received: u64,
    first: i64,
    /// (highest number, packets) at the last report.
    reported: (i64, u64),
}

impl Order {
    pub fn new(delay: Duration, size: usize) -> Order {
        Order {
            next: None,
            held: BTreeMap::new(),
            delay,
            size: size.max(1),
            lost: 0,
            received: 0,
            first: 0,
            reported: (0, 0),
        }
    }

    /// The next packet is the first one of another sender.
    pub fn restart(&mut self) {
        self.held.clear();
        self.next = None;
    }

    pub fn push(&mut self, seq: u16, packet: Vec<u8>, now: Instant) {
        let next = *self.next.get_or_insert_with(|| {
            self.first = seq as i64;
            self.reported = (seq as i64 - 1, self.received);
            seq as i64
        });
        let ahead = seq.wrapping_sub(next as u16) as i16 as i64;
        // Far off: the sender has started again.
        if !(-1000..=20_000).contains(&ahead) {
            self.held.clear();
            self.next = Some(seq as i64);
            (self.first, self.reported) = (seq as i64, (seq as i64 - 1, self.received));
        } else if ahead < 0 {
            return;
        }
        let n = if self.next == Some(seq as i64) { seq as i64 } else { next + ahead };
        if self.held.insert(n, (packet, now)).is_none() {
            self.received += 1;
        }
    }

    /// The next packet, if it is its turn, and whether some are missing before it.
    pub fn pop(&mut self, now: Instant) -> Option<(Vec<u8>, bool)> {
        let next = self.next?;
        let (&n, (_, since)) = self.held.first_key_value()?;
        let gap = n > next;
        if gap && self.held.len() < self.size && now.saturating_duration_since(*since) < self.delay {
            return None;
        }
        self.lost += (n - next) as u64;
        self.next = Some(n + 1);
        self.held.pop_first().map(|(_, (p, _))| (p, gap))
    }

    pub fn is_waiting(&self) -> bool {
        !self.held.is_empty()
    }

    /// The numbers of a report block: fraction lost since the last one, all lost, highest
    /// sequence number.
    pub fn report(&mut self) -> Option<(u8, u32, u32)> {
        let next = self.next?;
        let highest = self.held.last_key_value().map_or(next - 1, |(n, _)| *n);
        let expected = (highest - self.reported.0).max(0) as u64;
        let missing = expected.saturating_sub(self.received - self.reported.1);
        self.reported = (highest, self.received);
        let fraction = (missing * 256).checked_div(expected).unwrap_or(0).min(255) as u8;
        Some((fraction, self.lost.min(0x7f_ffff) as u32, highest as u32))
    }
}

/// What a sender says about its clock: NTP time and the RTP time at that moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SenderReport {
    pub ssrc: u32,
    pub ntp: u64,
    pub time: u32,
}

/// The parts of a compound RTCP packet that matter here: a sender report, a goodbye.
pub fn parse_rtcp(mut b: &[u8]) -> (Option<SenderReport>, bool) {
    let (mut report, mut bye) = (None, false);
    while b.len() >= 4 && b[0] >> 6 == 2 {
        let len = (u16::from_be_bytes([b[2], b[3]]) as usize + 1) * 4;
        let Some(p) = b.get(..len) else { break };
        match p[1] {
            200 if len >= 20 => {
                let ntp = (be32(p, 8) as u64) << 32 | be32(p, 12) as u64;
                report = Some(SenderReport { ssrc: be32(p, 4), ntp, time: be32(p, 16) });
            }
            203 => bye = true,
            _ => {}
        }
        b = &b[len..];
    }
    (report, bye)
}

/// A receiver report with a name, as every compound packet needs one.
pub fn receiver_report(own: u32, about: u32, order: &mut Order, last: Option<(u64, Instant)>, now: Instant) -> Vec<u8> {
    let mut out = Vec::with_capacity(56);
    match order.report() {
        Some((fraction, lost, highest)) => {
            out.extend_from_slice(&[0x81, 201, 0, 7]);
            out.extend_from_slice(&own.to_be_bytes());
            out.extend_from_slice(&about.to_be_bytes());
            out.extend_from_slice(&((fraction as u32) << 24 | lost).to_be_bytes());
            out.extend_from_slice(&highest.to_be_bytes());
            out.extend_from_slice(&[0; 4]); // jitter: not measured
            let (stamp, delay) = last.map_or((0, 0), |(ntp, at)| {
                let d = now.saturating_duration_since(at).as_secs_f64() * 65536.0;
                ((ntp >> 16) as u32, d as u32)
            });
            out.extend_from_slice(&stamp.to_be_bytes());
            out.extend_from_slice(&delay.to_be_bytes());
        }
        None => {
            out.extend_from_slice(&[0x80, 201, 0, 1]);
            out.extend_from_slice(&own.to_be_bytes());
        }
    }
    // SDES with a CNAME of 8 letters, the end marker and padding
    out.extend_from_slice(&[0x81, 202, 0, 4]);
    out.extend_from_slice(&own.to_be_bytes());
    out.extend_from_slice(&[1, 8]);
    out.extend_from_slice(format!("{own:08x}").as_bytes());
    out.extend_from_slice(&[0, 0]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers() {
        let mut b = vec![0xb1, 0xe0, 0x12, 0x34, 0, 0, 0, 9, 1, 2, 3, 4];
        b.extend_from_slice(&[9; 4]); // a contributing source
        b.extend_from_slice(&[0xbe, 0xde, 0, 1, 7, 7, 7, 7]); // an extension
        b.extend_from_slice(b"data");
        b.extend_from_slice(&[0, 2]); // padding
        let (h, at) = parse(&b).unwrap();
        assert_eq!(h, Header { payload: 96, marker: true, seq: 0x1234, time: 9, ssrc: 0x0102_0304 });
        assert_eq!(&b[at], b"data");
        for n in 0..b.len() {
            parse(&b[..n]);
        }
        let mut bad = b.clone();
        *bad.last_mut().unwrap() = 200;
        assert_eq!(parse(&bad), None);
    }

    #[test]
    fn order_and_gaps() {
        let t = Instant::now();
        let mut o = Order::new(Duration::from_millis(100), 4);
        let mut got = Vec::new();
        let mut take = |o: &mut Order, now| {
            while let Some((p, gap)) = o.pop(now) {
                got.push((p[0], gap));
            }
        };
        // swapped and doubled, across the wrap of the numbers
        for n in [65534u16, 0, 65535, 65535, 1] {
            o.push(n, vec![n as u8], t);
            take(&mut o, t);
        }
        // 2 is missing: waited for until its time is over
        o.push(3, vec![3], t);
        take(&mut o, t + Duration::from_millis(99));
        take(&mut o, t + Duration::from_millis(100));
        // too late
        o.push(2, vec![2], t);
        // 4 is missing: until enough wait behind it
        for n in 5..9 {
            o.push(n, vec![n as u8], t);
            take(&mut o, t);
        }
        // the sender starts again
        o.push(40_000, vec![77], t);
        take(&mut o, t);
        let want = [(254, false), (255, false), (0, false), (1, false), (3, true), (5, true), (6, false), (7, false)];
        assert_eq!(got[..8], want);
        assert_eq!(got[8..], [(8, false), (77, false)]);
        assert_eq!(o.lost, 2);
    }

    #[test]
    fn reports() {
        let mut p = vec![0x80, 200, 0, 6, 0, 0, 0, 5, 0, 0, 0, 1, 0x80, 0, 0, 0, 0, 0, 0, 7];
        p.extend_from_slice(&[0; 8]);
        p.extend_from_slice(&[0x81, 203, 0, 1, 0, 0, 0, 5]);
        assert_eq!(parse_rtcp(&p), (Some(SenderReport { ssrc: 5, ntp: 0x1_8000_0000, time: 7 }), true));
        for n in 0..p.len() {
            parse_rtcp(&p[..n]);
        }
        let now = Instant::now();
        let mut o = Order::new(Duration::ZERO, 1);
        for n in [10u16, 11, 13] {
            o.push(n, vec![0], now);
            while o.pop(now).is_some() {}
        }
        let r = receiver_report(1, 5, &mut o, None, now);
        // one of four is lost; both packets have the length that they say
        assert_eq!((r[12], &r[13..16], be32(&r, 16)), (64, &[0, 0, 1][..], 13));
        assert_eq!((r.len(), r[33]), (32 + 20, 202));
    }
}
