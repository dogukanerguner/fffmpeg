//! The part of ICE (RFC 8445) that a sender needs who knows where to call: checks from our
//! one address to the candidates of the server, answers to its checks, the choice of a way,
//! and later the question whether the server still wants to hear from us (RFC 7675). The
//! messages are STUN's (RFC 8489).
use super::srtp::same;
use ring::hmac;
use std::net::{IpAddr, SocketAddr};
use std::time::{Duration, Instant};

const COOKIE: u32 = 0x2112_a442;
const REQUEST: u16 = 1;
const SUCCESS: u16 = 0x101;
const REFUSED: u16 = 0x111;

const USERNAME: u16 = 6;
const INTEGRITY: u16 = 8;
const ERROR_CODE: u16 = 9;
const XOR_ADDRESS: u16 = 0x20;
const PRIORITY: u16 = 0x24;
const USE_CANDIDATE: u16 = 0x25;
const FINGERPRINT: u16 = 0x8028;
const CONTROLLED: u16 = 0x8029;
const CONTROLLING: u16 = 0x802a;

/// A check that got no answer is sent again after this, and then after twice as long, up to
/// `RARELY`.
const AGAIN: Duration = Duration::from_millis(100);
const RARELY: Duration = Duration::from_millis(400);
/// Between the questions once there is a way.
const CONSENT: Duration = Duration::from_secs(5);
/// Without an answer for so long the server is gone (RFC 7675, 5.1).
const GONE: Duration = Duration::from_secs(30);
/// More candidates than this are not looked at.
const MOST: usize = 32;

pub type Id = [u8; 12];

pub fn random<const N: usize>() -> [u8; N] {
    let mut b = [0; N];
    let _ = getrandom::fill(&mut b);
    b
}

fn crc32(b: &[u8]) -> u32 {
    !b.iter()
        .fold(!0u32, |c, b| (0..8).fold(c ^ *b as u32, |c, _| if c & 1 != 0 { c >> 1 ^ 0xedb8_8320 } else { c >> 1 }))
}

pub struct Writer(Vec<u8>);

impl Writer {
    pub fn new(kind: u16, id: &Id) -> Writer {
        let mut b = [kind.to_be_bytes(), [0; 2]].concat();
        b.extend_from_slice(&COOKIE.to_be_bytes());
        b.extend_from_slice(id);
        Writer(b)
    }

    pub fn put(&mut self, kind: u16, value: &[u8]) {
        self.0.extend_from_slice(&kind.to_be_bytes());
        self.0.extend_from_slice(&(value.len() as u16).to_be_bytes());
        self.0.extend_from_slice(value);
        self.0.resize(self.0.len().next_multiple_of(4), 0);
        self.length(0);
    }

    /// Say how long the message is, with `more` bytes to come.
    fn length(&mut self, more: usize) {
        let n = (self.0.len() - 20 + more) as u16;
        self.0[2..4].copy_from_slice(&n.to_be_bytes());
    }

    /// Without a signature.
    pub fn plain(self) -> Vec<u8> {
        self.0
    }

    /// Sign it. Both attributes at the end count what is in front of them, and themselves.
    pub fn done(mut self, password: &[u8]) -> Vec<u8> {
        self.length(24);
        let tag = sign(password, &self.0);
        self.put(INTEGRITY, tag.as_ref());
        self.length(8);
        let crc = crc32(&self.0) ^ 0x5354_554e;
        self.put(FINGERPRINT, &crc.to_be_bytes());
        self.0
    }
}

fn sign(password: &[u8], message: &[u8]) -> hmac::Tag {
    hmac::sign(&hmac::Key::new(hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY, password), message)
}

pub struct Message<'a> {
    pub kind: u16,
    pub id: Id,
    attributes: Vec<(u16, &'a [u8])>,
    /// The message up to its signature, and the signature.
    signed: Option<(&'a [u8], &'a [u8])>,
}

impl<'a> Message<'a> {
    pub fn parse(b: &'a [u8]) -> Option<Message<'a>> {
        let len = u16::from_be_bytes([*b.get(2)?, *b.get(3)?]) as usize;
        if b[0] & 0xc0 != 0 || b.len() != len + 20 || !len.is_multiple_of(4) || b[4..8] != COOKIE.to_be_bytes() {
            return None;
        }
        let mut m = Message {
            kind: u16::from_be_bytes([b[0], b[1]]),
            id: *b[8..].first_chunk()?,
            attributes: vec![],
            signed: None,
        };
        let mut at = 20;
        while at < b.len() {
            let kind = u16::from_be_bytes([b[at], b[at + 1]]);
            let n = u16::from_be_bytes([b[at + 2], b[at + 3]]) as usize;
            let value = b.get(at + 4..at + 4 + n)?;
            // What comes after the signature is not signed, and does not count.
            if m.signed.is_none() {
                match kind {
                    INTEGRITY => m.signed = Some((&b[..at], value)),
                    _ => m.attributes.push((kind, value)),
                }
            }
            at += 4 + n.next_multiple_of(4);
        }
        Some(m)
    }

    pub fn get(&self, kind: u16) -> Option<&'a [u8]> {
        self.attributes.iter().find(|(k, _)| *k == kind).map(|(_, v)| *v)
    }

    pub fn is_from(&self, password: &[u8]) -> bool {
        let Some((message, tag)) = self.signed else { return false };
        // (the length as it was when it was signed)
        let mut b = message.to_vec();
        b[2..4].copy_from_slice(&((message.len() - 20 + 24) as u16).to_be_bytes());
        same(sign(password, &b).as_ref(), tag)
    }
}

pub fn xor_address(a: SocketAddr, id: &Id) -> Vec<u8> {
    let port = (a.port() ^ (COOKIE >> 16) as u16).to_be_bytes();
    let mask = [&COOKIE.to_be_bytes()[..], id].concat();
    let (family, ip) = match a.ip().to_canonical() {
        IpAddr::V4(ip) => (1, ip.octets().to_vec()),
        IpAddr::V6(ip) => (2, ip.octets().to_vec()),
    };
    let ip = ip.iter().zip(mask).map(|(a, m)| a ^ m);
    [0, family, port[0], port[1]].into_iter().chain(ip).collect()
}

/// What [`xor_address`] has written.
pub fn address_of(b: &[u8], id: &Id) -> Option<SocketAddr> {
    let mask = [&COOKIE.to_be_bytes()[..], id].concat();
    let port = u16::from_be_bytes([*b.get(2)?, *b.get(3)?]) ^ (COOKIE >> 16) as u16;
    let ip: Vec<u8> = b[4..].iter().zip(mask).map(|(a, m)| a ^ m).collect();
    let ip = match b[1] {
        1 => IpAddr::from(*ip.first_chunk::<4>()?),
        2 => IpAddr::from(*ip.first_chunk::<16>()?),
        _ => return None,
    };
    Some(SocketAddr::new(ip, port))
}

/// `a=ice-ufrag` and `a=ice-pwd`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Login {
    pub name: String,
    pub password: String,
}

impl Login {
    pub fn new() -> Login {
        let text = |b: &[u8]| b.iter().map(|b| format!("{b:02x}")).collect();
        Login { name: text(&random::<4>()), password: text(&random::<16>()) }
    }
}

#[cfg(test)]
impl Ice {
    pub fn obey(&mut self) {
        self.controlling = false;
    }
    pub fn assume(&mut self, way: Option<SocketAddr>) {
        if let Some(w) = way {
            self.add(w, self.heard);
        }
        self.chosen = way;
    }
}

struct Way {
    to: SocketAddr,
    /// It has answered.
    works: bool,
    /// The other side wants this one.
    named: bool,
    sent: Vec<Id>,
    next: Instant,
    wait: Duration,
}

/// What goes out, and to whom.
pub type Out = Vec<(SocketAddr, Vec<u8>)>;

pub struct Ice {
    own: Login,
    peer: Login,
    controlling: bool,
    tie: [u8; 8],
    ways: Vec<Way>,
    chosen: Option<SocketAddr>,
    /// The other side sends there, too: it has understood which one it is.
    is_settled: bool,
    /// Names that addresses have only here, and the addresses.
    names: Vec<(SocketAddr, SocketAddr)>,
    /// Of the way that is chosen: the last answer.
    heard: Instant,
}

impl Ice {
    pub fn new(own: Login, peer: Login, candidates: &[SocketAddr], now: Instant) -> Ice {
        let mut ice = Ice {
            own,
            peer,
            controlling: true,
            tie: random(),
            ways: vec![],
            chosen: None,
            is_settled: false,
            names: vec![],
            heard: now,
        };
        candidates.iter().for_each(|c| ice.add(*c, now));
        ice
    }

    fn add(&mut self, to: SocketAddr, now: Instant) {
        if self.ways.len() < MOST && !self.ways.iter().any(|w| w.to == to) {
            // one after the other, 50 ms apart (Ta)
            let next = now + Duration::from_millis(50) * self.ways.len() as u32;
            self.ways.push(Way { to, works: false, named: false, sent: vec![], next, wait: AGAIN });
        }
    }

    /// These are other names for addresses that are reached in another way.
    pub fn call(&mut self, names: Vec<(SocketAddr, SocketAddr)>) {
        self.names = names;
    }

    fn real(&self, a: SocketAddr) -> Option<SocketAddr> {
        self.names.iter().find(|n| n.0 == a).map(|n| n.1)
    }

    pub fn settle(&mut self) {
        self.is_settled = true;
    }

    /// Between two checks of the way that is chosen. Until both sides use it, it is named again and
    /// again: the server may have heard that before it knew that the way works (pion), and then
    /// waited for the next time.
    fn pause(&self) -> Duration {
        if self.is_settled {
            CONSENT
        } else {
            AGAIN * 2
        }
    }

    /// Where to send, once there is a way that both sides have agreed on.
    pub fn chosen(&self) -> Option<SocketAddr> {
        self.chosen
    }

    /// The server has stopped answering.
    pub fn is_gone(&self, now: Instant) -> bool {
        self.chosen.is_some() && now.saturating_duration_since(self.heard) > GONE
    }

    /// Nobody has answered yet: where we have asked ourselves.
    pub fn tried(&self) -> Vec<SocketAddr> {
        self.ways.iter().map(|w| w.to).filter(|a| self.real(*a).is_none()).collect()
    }

    pub fn is_known(&self, from: SocketAddr) -> bool {
        self.ways.iter().any(|w| w.to == from)
    }

    /// Send the checks that are due.
    pub fn poll(&mut self, now: Instant, out: &mut Out) {
        let chosen = self.chosen;
        // Name one way: the first in the list that works.
        let named = self.ways.iter().position(|w| w.works);
        for i in 0..self.ways.len() {
            if self.ways[i].next > now || chosen.is_some_and(|c| c != self.ways[i].to) {
                continue;
            }
            let id = random();
            let mut m = Writer::new(REQUEST, &id);
            m.put(USERNAME, format!("{}:{}", self.peer.name, self.own.name).as_bytes());
            // of a peer-reflexive candidate (7.1.1): 110 << 24 | 65535 << 8 | 255
            m.put(PRIORITY, &0x6eff_ffffu32.to_be_bytes());
            m.put(if self.controlling { CONTROLLING } else { CONTROLLED }, &self.tie);
            if self.controlling && named == Some(i) {
                m.put(USE_CANDIDATE, &[]);
            }
            out.push((self.ways[i].to, m.done(self.peer.password.as_bytes())));
            let pause = self.pause();
            let w = &mut self.ways[i];
            if w.sent.len() >= 16 {
                w.sent.remove(0);
            }
            w.sent.push(id);
            match chosen {
                Some(_) => w.next = now + pause,
                None => {
                    w.next = now + w.wait;
                    w.wait = (w.wait * 2).min(RARELY);
                }
            }
        }
    }

    pub fn input(&mut self, from: SocketAddr, data: &[u8], now: Instant, out: &mut Out) {
        let Some(m) = Message::parse(data) else { return };
        match m.kind {
            REQUEST => {
                let to_us = m.get(USERNAME).is_some_and(|u| u.starts_with(format!("{}:", self.own.name).as_bytes()));
                if !to_us || !m.is_from(self.own.password.as_bytes()) {
                    return;
                }
                let mut a = Writer::new(SUCCESS, &m.id);
                a.put(XOR_ADDRESS, &xor_address(self.real(from).unwrap_or(from), &m.id));
                out.push((from, a.done(self.own.password.as_bytes())));
                self.add(from, now);
                if !self.controlling && m.get(USE_CANDIDATE).is_some() && self.chosen.is_none() {
                    if let Some(w) = self.ways.iter_mut().find(|w| w.to == from) {
                        w.named = true;
                        if w.works {
                            (self.chosen, self.heard) = (Some(from), now);
                        }
                    }
                }
            }
            SUCCESS | REFUSED => {
                let Some(i) = self.ways.iter().position(|w| w.to == from && w.sent.contains(&m.id)) else { return };
                if !m.is_from(self.peer.password.as_bytes()) {
                    return;
                }
                self.ways[i].sent.retain(|s| *s != m.id);
                if m.kind == REFUSED {
                    // 487: both sides want to have the last word (7.2.5.1)
                    if m.get(ERROR_CODE).is_some_and(|e| e.get(2..4) == Some(&[4, 87])) && self.chosen.is_none() {
                        self.controlling = !self.controlling;
                        self.ways[i].next = now;
                    }
                    return;
                }
                if self.chosen.is_some_and(|c| c == from) {
                    self.heard = now;
                    return;
                }
                let first = !self.ways.iter().any(|w| w.works);
                let was = std::mem::replace(&mut self.ways[i].works, true);
                if !self.controlling && self.ways[i].named && self.chosen.is_none() {
                    (self.chosen, self.heard) = (Some(from), now);
                    self.ways[i].next = now + self.pause();
                }
                if !self.controlling || self.chosen.is_some() {
                    return;
                }
                if first {
                    // once more at once, saying that this one it shall be
                    (self.ways[i].next, self.ways[i].wait) = (now, AGAIN);
                    self.ways[i].sent.clear();
                } else if was && self.ways.iter().position(|w| w.works) == Some(i) {
                    (self.chosen, self.heard) = (Some(from), now);
                    self.ways[i].next = now + self.pause();
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap()).collect()
    }

    /// RFC 5769, 2.1 to 2.3.
    #[test]
    fn vectors() {
        let password = "VOkJxbRl1RmTxUk/WvJxBt";
        let request = hex("000100582112a442b7e7a701bc34d686fa87dfae802200105354554e207465737420636c69656e74
             002400046e0001ff80290008932ff9b151263b36000600096576746a3a68367659202020
             000800149aeaa70cbfd8cb56781ef2b5b2d3f249c1b571a280280004e57a3bcf");
        let m = Message::parse(&request).unwrap();
        assert!(m.is_from(password.as_bytes()) && !m.is_from(b"x"));
        assert_eq!((m.kind, m.get(USERNAME)), (REQUEST, Some(&b"evtj:h6vY"[..])));
        assert_eq!(crc32(&request[..request.len() - 8]) ^ 0x5354_554e, 0xe57a_3bcf);
        let v4 = hex("0101003c2112a442b7e7a701bc34d686fa87dfae8022000b7465737420766563746f7220
             002000080001a147e112a643000800142b91f599fd9e90c38c7489f92af9ba53f06be7d780280004c07d4c96");
        let v6 = hex("010100482112a442b7e7a701bc34d686fa87dfae8022000b7465737420766563746f7220
             002000140002a1470113a9faa5d3f179bc25f4b5bed2b9d9
             00080014a382954e4be67bf11784c97c8292c275bfe3ed4180280004c8fb0b4c");
        for (b, a) in [(v4, "192.0.2.1:32853"), (v6, "[2001:db8:1234:5678:11:2233:4455:6677]:32853")] {
            let m = Message::parse(&b).unwrap();
            assert!(m.is_from(password.as_bytes()));
            assert_eq!(m.get(XOR_ADDRESS).unwrap(), xor_address(a.parse().unwrap(), &m.id));
            // damaged or cut
            for n in 0..b.len() {
                assert!(Message::parse(&b[..n]).is_none());
                let mut bad = b.clone();
                bad[n] ^= 0x10;
                assert!(
                    n >= b.len() - 8 || !Message::parse(&bad).is_some_and(|m| m.is_from(password.as_bytes())),
                    "{n}"
                );
            }
        }
    }

    #[test]
    fn own_messages() {
        let mut w = Writer::new(REQUEST, &[7; 12]);
        w.put(USERNAME, b"abc:d");
        let b = w.done(b"secret");
        let m = Message::parse(&b).unwrap();
        assert!(m.is_from(b"secret") && m.get(USERNAME) == Some(b"abc:d"));
        assert_eq!(b[b.len() - 4..], (crc32(&b[..b.len() - 8]) ^ 0x5354_554e).to_be_bytes());
    }

    /// Two agents, one of which has only been called; `lost`: which datagrams do not arrive.
    fn meet(peer_controls: bool, lost: impl Fn(usize) -> bool) -> Option<Duration> {
        let (a, b) = (Login::new(), Login::new());
        let (at_a, at_b): (SocketAddr, SocketAddr) = ("10.0.0.1:1".parse().unwrap(), "10.0.0.2:2".parse().unwrap());
        let nowhere: SocketAddr = "10.0.0.3:3".parse().unwrap();
        let start = Instant::now();
        let mut one = Ice::new(a.clone(), b.clone(), &[nowhere, at_b], start);
        let mut two = Ice::new(b, a, &[], start);
        two.controlling = peer_controls;
        let mut n = 0;
        for ms in (0..8000).step_by(5) {
            let now = start + Duration::from_millis(ms);
            for side in 0..2 {
                let mut out = Out::new();
                let me = if side == 0 { &mut one } else { &mut two };
                me.poll(now, &mut out);
                while let Some((to, m)) = out.pop() {
                    n += 1;
                    if lost(n) {
                        continue;
                    }
                    let mut answers = Out::new();
                    match to {
                        t if t == at_a => one.input(at_b, &m, now, &mut answers),
                        t if t == at_b => two.input(at_a, &m, now, &mut answers),
                        _ => {}
                    }
                    for (to, m) in answers {
                        n += 1;
                        if !lost(n) {
                            let other = if to == at_a { &mut one } else { &mut two };
                            other.input(if to == at_a { at_b } else { at_a }, &m, now, &mut Out::new());
                        }
                    }
                }
            }
            if one.chosen == Some(at_b) {
                return Some(Duration::from_millis(ms));
            }
        }
        None
    }

    #[test]
    fn a_way_is_found() {
        let quick = meet(false, |_| false).unwrap();
        assert!(quick < Duration::from_millis(200), "{quick:?}");
        for k in 3..6 {
            // (not every k-th: that could always be the answer)
            let slow = meet(false, |n| (n as u32).wrapping_mul(0x9e37_79b9) >> 16 & 0xff < 256 / k).unwrap();
            assert!(slow < Duration::from_secs(5), "one of {k} lost: {slow:?}");
        }
        assert!(meet(false, |_| true).is_none());
    }

    #[test]
    fn consent_ends() {
        let start = Instant::now();
        let to = "10.0.0.2:2".parse().unwrap();
        let mut i = Ice::new(Login::new(), Login::new(), &[to], start);
        i.chosen = Some(to);
        assert!(!i.is_gone(start + GONE) && i.is_gone(start + GONE * 2));
        let mut out = Out::new();
        i.poll(start + CONSENT, &mut out);
        i.poll(start + CONSENT, &mut out);
        assert_eq!(out.len(), 1);
        // a stranger's answer changes nothing
        let mut w = Writer::new(SUCCESS, &i.ways[0].sent[0]);
        w.put(XOR_ADDRESS, &xor_address(to, &[0; 12]));
        let forged = w.done(b"guess");
        i.input(to, &forged, start + GONE * 2, &mut out);
        assert!(i.is_gone(start + GONE * 2));
    }
}
