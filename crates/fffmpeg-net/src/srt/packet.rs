//! SRT packets on the wire (draft-sharabayko-srt-01, section 3).

pub const HEADER: usize = 16;

pub mod control {
    pub const HANDSHAKE: u16 = 0;
    pub const KEEPALIVE: u16 = 1;
    pub const ACK: u16 = 2;
    pub const NAK: u16 = 3;
    pub const SHUTDOWN: u16 = 5;
    pub const ACKACK: u16 = 6;
    pub const DROPREQ: u16 = 7;
    /// The subtype says what it is: a new key or the answer to one.
    pub const USER: u16 = 0x7fff;
}

/// A sequence number has 31 bits and wraps.
const SEQ_MASK: u32 = 0x7fff_ffff;

pub fn seq_add(seq: u32, n: u32) -> u32 {
    seq.wrapping_add(n) & SEQ_MASK
}

/// How far `a` is ahead of `b` (negative: behind).
pub fn seq_diff(a: u32, b: u32) -> i32 {
    ((a.wrapping_sub(b) << 1) as i32) >> 1
}

#[derive(Debug, PartialEq)]
pub struct Data<'a> {
    pub header: &'a [u8],
    pub seq: u32,
    /// Position in the message: 3 is a message in one packet.
    pub position: u8,
    /// 0: not encrypted, 1: with the even key, 2: with the odd key.
    pub key: u8,
    pub retransmitted: bool,
    pub time: u32,
    pub to: u32,
    pub payload: &'a [u8],
}

#[derive(Debug, PartialEq)]
pub struct Control<'a> {
    pub kind: u16,
    pub subtype: u16,
    pub info: u32,
    pub time: u32,
    pub to: u32,
    pub body: &'a [u8],
}

#[derive(Debug, PartialEq)]
pub enum Packet<'a> {
    Data(Data<'a>),
    Control(Control<'a>),
}

pub fn be32(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4).map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// All the whole words.
pub fn words(b: &[u8]) -> impl Iterator<Item = u32> + '_ {
    (0..b.len() / 4).map(|i| be32(b, i * 4))
}

pub fn parse(b: &[u8]) -> Option<Packet<'_>> {
    let body = b.get(HEADER..)?;
    let (first, second, time, to) = (be32(b, 0), be32(b, 4), be32(b, 8), be32(b, 12));
    Some(if first >> 31 == 0 {
        Packet::Data(Data {
            header: &b[..HEADER],
            seq: first,
            position: (second >> 30) as u8,
            key: (second >> 27) as u8 & 3,
            retransmitted: second >> 26 & 1 == 1,
            time,
            to,
            payload: body,
        })
    } else {
        let kind = (first >> 16) as u16 & 0x7fff;
        Packet::Control(Control { kind, subtype: first as u16, info: second, time, to, body })
    })
}

fn header(words: [u32; 4], room: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER + room);
    words.iter().for_each(|w| out.extend_from_slice(&w.to_be_bytes()));
    out
}

/// A message in one packet.
pub fn data(seq: u32, message: u32, key: u8, time: u32, to: u32, payload: &[u8]) -> Vec<u8> {
    // (without the order flag, like others in live mode: a tag of AES-GCM covers it)
    let second = 0b11 << 30 | (key as u32) << 27 | (message & 0x03ff_ffff);
    let mut out = header([seq & SEQ_MASK, second, time, to], payload.len());
    out.extend_from_slice(payload);
    out
}

pub fn mark_retransmitted(packet: &mut [u8]) {
    packet[4] |= 1 << 2;
}

pub fn control(kind: u16, subtype: u16, info: u32, time: u32, to: u32, body: &[u8]) -> Vec<u8> {
    let first = 1 << 31 | (kind as u32) << 16 | subtype as u32;
    let mut out = header([first, info, time, to], body.len().max(4));
    out.extend_from_slice(body);
    if body.is_empty() {
        // Senders have always padded the packets without contents.
        out.extend_from_slice(&[0; 4]);
    }
    out
}

/// The body of a NAK: single numbers, and ranges with the first bit of their start set.
pub fn write_losses(ranges: &[(u32, u32)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ranges.len() * 8);
    for &(a, b) in ranges {
        if a == b {
            out.extend_from_slice(&a.to_be_bytes());
        } else {
            out.extend_from_slice(&(a | 1 << 31).to_be_bytes());
            out.extend_from_slice(&b.to_be_bytes());
        }
    }
    out
}

pub fn read_losses(body: &[u8]) -> Vec<(u32, u32)> {
    let mut words = words(body);
    let mut out = Vec::new();
    while let Some(a) = words.next() {
        if a >> 31 == 0 {
            out.push((a, a));
        } else if let Some(b) = words.next() {
            out.push((a & SEQ_MASK, b & SEQ_MASK));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_numbers_wrap() {
        assert_eq!(seq_add(0x7fff_ffff, 2), 1);
        assert_eq!(seq_diff(1, 0x7fff_ffff), 2);
        assert_eq!(seq_diff(0x7fff_ffff, 1), -2);
        assert_eq!(seq_diff(5, 5), 0);
    }

    #[test]
    fn packets_there_and_back() {
        let mut b = data(7, 9, 2, 1000, 77, b"hello");
        assert_eq!(b[4] & 0xfc, 0b1101_0000);
        mark_retransmitted(&mut b);
        let Some(Packet::Data(d)) = parse(&b) else { panic!() };
        assert_eq!((d.seq, d.position, d.key, d.retransmitted, d.time, d.to), (7, 3, 2, true, 1000, 77));
        assert_eq!(d.payload, b"hello");
        let b = control(control::USER, 3, 5, 6, 7, b"abcd");
        let want = Control { kind: control::USER, subtype: 3, info: 5, time: 6, to: 7, body: b"abcd" };
        assert_eq!(parse(&b), Some(Packet::Control(want)));
        assert_eq!(parse(&b[..15]), None);
    }

    #[test]
    fn loss_lists() {
        let l = [(3, 3), (5, 9), (0x7fff_ffff, 1)];
        let b = write_losses(&l);
        assert_eq!(b.len(), 20);
        assert_eq!(read_losses(&b), l);
        assert_eq!(read_losses(&[0x80, 0, 0, 1]), []);
    }
}
