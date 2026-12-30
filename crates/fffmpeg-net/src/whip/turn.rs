//! A way through a TURN server (RFC 8656), for networks that let no UDP out to the media server:
//! an address at that server, from which it passes everything on. To the rest of the session each
//! candidate of the peer that is reached like that is an address of its own ([`Relay::aliases`]),
//! so that ICE can try it beside the direct one.
use super::ice::{address_of, random, xor_address, Id, Message, Writer};
use crate::md5::md5;
use std::net::{Ipv4Addr, SocketAddr};
use std::time::{Duration, Instant};

const ALLOCATE: u16 = 3;
const REFRESH: u16 = 4;
const BIND: u16 = 9;
const SUCCESS: u16 = 0x100;
const REFUSED: u16 = 0x110;

const USERNAME: u16 = 6;
const ERROR_CODE: u16 = 9;
const CHANNEL: u16 = 0xc;
const LIFETIME: u16 = 0xd;
const PEER: u16 = 0x12;
const REALM: u16 = 0x14;
const NONCE: u16 = 0x15;
const RELAYED: u16 = 0x16;
const TRANSPORT: u16 = 0x19;

/// A question without an answer comes again after this, then after twice as long, up to a second.
const AGAIN: Duration = Duration::from_millis(200);
/// Then it is given up.
const TRIES: u32 = 12;
/// A permission lasts for five minutes, and is renewed with the channel.
const RENEW: Duration = Duration::from_secs(4 * 60);
/// Channels have these numbers, and so many at most.
const FIRST: u16 = 0x4000;
const MOST: usize = 8;
/// The address of the aliases.
pub const NOBODY: Ipv4Addr = Ipv4Addr::new(240, 0, 0, 1);

/// Where the server is, and who we are there.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub host: String,
    pub port: u16,
    /// By TCP, with or without TLS.
    pub tcp: bool,
    pub tls: bool,
    pub user: String,
    pub password: String,
}

impl Place {
    /// `turn:host:port?transport=tcp` (RFC 7065), also with `user:password@`.
    pub fn parse(url: &str) -> Option<Place> {
        let (scheme, rest) = url.trim().split_once(':')?;
        let tls = match scheme.to_ascii_lowercase().as_str() {
            "turn" => false,
            "turns" => true,
            _ => return None,
        };
        let (rest, query) = rest.split_once('?').unwrap_or((rest, ""));
        let rest = rest.trim_start_matches('/');
        let (login, at) = rest.rsplit_once('@').map_or((None, rest), |(l, a)| (Some(l), a));
        let (user, password) = login.map_or(("", ""), |l| l.split_once(':').unwrap_or((l, "")));
        let number = at.rsplit_once(':').filter(|(h, _)| !h.contains(':') || h.ends_with(']'));
        let (host, port) = match number {
            Some((h, p)) => (h, p.parse().ok()?),
            None => (at, if tls { 5349 } else { 3478 }),
        };
        let host = host.trim_start_matches('[').trim_end_matches(']').to_string();
        let text = crate::url::percent_decoded;
        (!host.is_empty()).then(|| Place {
            host,
            port,
            tcp: tls || query.split('&').any(|q| q.eq_ignore_ascii_case("transport=tcp")),
            tls,
            user: text(user),
            password: text(password),
        })
    }

    /// From a header `Link: <turn:…>; rel="ice-server"; username="…"; credential="…"` (RFC 9725).
    pub fn from_link(value: &str) -> Vec<Place> {
        let mut all = Vec::new();
        let mut rest = value;
        while let Some((_, r)) = rest.split_once('<') {
            let Some((url, mut r)) = r.split_once('>') else { break };
            let (mut ours, mut user, mut password) = (false, String::new(), String::new());
            while let Some(p) = r.trim_start().strip_prefix(';') {
                let (name, after) = p.split_once('=').unwrap_or((p, ""));
                let after = after.trim_start();
                let (text, next) = match after.strip_prefix('"') {
                    Some(q) => quoted(q),
                    None => {
                        let end = after.find([';', ',']).unwrap_or(after.len());
                        (after[..end].trim().to_string(), &after[end..])
                    }
                };
                match name.trim().to_ascii_lowercase().as_str() {
                    "rel" => ours = text.split_whitespace().any(|w| w == "ice-server"),
                    "username" => user = text,
                    "credential" => password = text,
                    _ => {}
                }
                r = next;
            }
            rest = r;
            all.extend(Place::parse(url).filter(|_| ours).map(|p| Place { user, password, ..p }));
        }
        all
    }
}

/// The text up to the closing quote, and what follows it.
fn quoted(q: &str) -> (String, &str) {
    let (mut text, mut chars) = (String::new(), q.char_indices());
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return (text, &q[i + 1..]),
            '\\' => text.extend(chars.next().map(|c| c.1)),
            c => text.push(c),
        }
    }
    (text, "")
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum What {
    Allocate,
    Refresh,
    /// This one of the peers.
    Bind(usize),
}

struct Question {
    what: What,
    id: Id,
    message: Vec<u8>,
    next: Instant,
    tries: u32,
    /// It has been asked again because of the nonce.
    renewed: u32,
}

struct Peer {
    real: SocketAddr,
    works: bool,
    renew: Instant,
}

/// What the server knows us by (RFC 8489, 9.2).
#[derive(Default)]
struct Login {
    realm: Vec<u8>,
    nonce: Vec<u8>,
    key: Vec<u8>,
}

pub struct Relay {
    /// The number of its first alias.
    first: usize,
    user: String,
    password: String,
    login: Login,
    questions: Vec<Question>,
    peers: Vec<Peer>,
    /// Our address there.
    own: Option<SocketAddr>,
    renew: Instant,
    failed: Option<String>,
    /// Messages have to be a multiple of four bytes long (in a stream).
    pub is_stream: bool,
}

/// What goes to the server.
pub type Out = Vec<Vec<u8>>;

impl Relay {
    pub fn new(place: &Place, number: usize, peers: &[SocketAddr], now: Instant) -> Relay {
        let peers = peers.iter().take(MOST).map(|p| Peer { real: *p, works: false, renew: now }).collect();
        let mut r = Relay {
            first: number * MOST,
            user: place.user.clone(),
            password: place.password.clone(),
            login: Login::default(),
            questions: Vec::new(),
            peers,
            own: None,
            renew: now + RENEW,
            failed: None,
            is_stream: place.tcp,
        };
        r.ask(What::Allocate, 0, now);
        r
    }

    /// By this name the rest of the session calls what is behind the server: addresses that
    /// nobody has (240.0.0.0/4).
    fn alias(&self, i: usize) -> SocketAddr {
        (NOBODY, (self.first + i) as u16 + 1).into()
    }

    fn number(&self, alias: SocketAddr) -> Option<usize> {
        (0..self.peers.len()).find(|i| self.alias(*i) == alias)
    }

    pub fn is_ours(&self, alias: SocketAddr) -> bool {
        self.number(alias).is_some()
    }

    pub fn fail(&mut self, why: String) {
        self.failed.get_or_insert(why);
    }

    /// The candidates of the peer with the names they get here.
    pub fn aliases(&self) -> Vec<(SocketAddr, SocketAddr)> {
        self.peers.iter().enumerate().map(|(i, p)| (self.alias(i), p.real)).collect()
    }

    /// Our address there, once the server has given us one.
    pub fn own(&self) -> Option<SocketAddr> {
        self.own
    }

    pub fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    fn ask(&mut self, what: What, renewed: u32, now: Instant) {
        let id = random();
        let mut m = Writer::new(
            match what {
                What::Allocate => ALLOCATE,
                What::Refresh => REFRESH,
                What::Bind(_) => BIND,
            },
            &id,
        );
        match what {
            // (UDP between the server and the peer)
            What::Allocate => m.put(TRANSPORT, &[17, 0, 0, 0]),
            What::Refresh => m.put(LIFETIME, &600u32.to_be_bytes()),
            What::Bind(i) => {
                m.put(CHANNEL, &[&(FIRST + i as u16).to_be_bytes()[..], &[0, 0]].concat());
                m.put(PEER, &xor_address(self.peers[i].real, &id));
            }
        }
        let message = self.sign(m);
        self.questions.retain(|q| q.what != what);
        self.questions.push(Question { what, id, message, next: now, tries: 0, renewed });
    }

    fn sign(&self, mut m: Writer) -> Vec<u8> {
        if self.login.key.is_empty() {
            return m.plain();
        }
        m.put(USERNAME, self.user.as_bytes());
        m.put(REALM, &self.login.realm);
        m.put(NONCE, &self.login.nonce);
        m.done(&self.login.key)
    }

    pub fn poll(&mut self, now: Instant, out: &mut Out) {
        if self.failed.is_some() {
            return;
        }
        if self.own.is_some() {
            if self.renew <= now {
                self.renew = now + RENEW;
                self.ask(What::Refresh, 0, now);
            }
            for i in 0..self.peers.len() {
                if self.peers[i].renew <= now {
                    self.peers[i].renew = now + RENEW;
                    self.ask(What::Bind(i), 0, now);
                }
            }
        }
        for q in self.questions.iter_mut().filter(|q| q.next <= now) {
            q.next = now + (AGAIN * (1 << q.tries.min(3))).min(Duration::from_secs(1));
            q.tries += 1;
            if q.tries == 1 || !self.is_stream {
                out.push(q.message.clone());
            }
        }
        if let Some(i) = self.questions.iter().position(|q| q.tries > TRIES) {
            match self.questions.swap_remove(i).what {
                // (this one cannot be reached, others perhaps)
                What::Bind(_) => {}
                _ => self.failed = Some("the TURN server does not answer".into()),
            }
        }
    }

    /// To the peer called `alias`, if there is a channel already.
    pub fn wrap(&self, alias: SocketAddr, data: &[u8]) -> Option<Vec<u8>> {
        let i = self.number(alias)?;
        self.peers.get(i).filter(|p| p.works)?;
        let mut b = Vec::with_capacity(data.len() + 8);
        b.extend_from_slice(&(FIRST + i as u16).to_be_bytes());
        b.extend_from_slice(&(data.len() as u16).to_be_bytes());
        b.extend_from_slice(data);
        if self.is_stream {
            b.resize(b.len().next_multiple_of(4), 0);
        }
        Some(b)
    }

    /// A message of the server: what a peer has sent through it, if it is that.
    pub fn input<'a>(&mut self, data: &'a [u8], now: Instant) -> Option<(SocketAddr, &'a [u8])> {
        if let [a @ 0x40..=0x4f, b, h, l, rest @ ..] = data {
            let i = (u16::from_be_bytes([*a, *b]) - FIRST) as usize;
            let data = rest.get(..u16::from_be_bytes([*h, *l]) as usize)?;
            return self.peers.get(i).map(|_| (self.alias(i), data));
        }
        let m = Message::parse(data)?;
        let q = self.questions.iter().position(|q| q.id == m.id)?;
        let (what, renewed) = (self.questions[q].what, self.questions[q].renewed);
        let method = m.kind & !(SUCCESS | REFUSED);
        if method == m.kind {
            return None;
        }
        if m.kind & REFUSED == REFUSED {
            let code = m.get(ERROR_CODE).and_then(|e| Some(*e.get(2)? as u32 * 100 + *e.get(3)? as u32));
            let code = code.unwrap_or(0);
            let (realm, nonce) = (m.get(REALM), m.get(NONCE));
            // It wants to know who we are, or its nonce has got too old.
            let is_new = self.login.key.is_empty() && code == 401 || code == 438;
            if let (true, Some(nonce), true) = (is_new, nonce, renewed < 3) {
                self.login.nonce = nonce.to_vec();
                if let Some(realm) = realm {
                    self.login.realm = realm.to_vec();
                }
                let text = [self.user.as_bytes(), &self.login.realm, self.password.as_bytes()].join(&b':');
                self.login.key = md5(&text).to_vec();
                self.ask(what, renewed + 1, now);
                return None;
            }
            self.questions.swap_remove(q);
            if let What::Bind(i) = what {
                self.peers[i].works = false;
                return None;
            }
            self.failed = Some(match code {
                401 | 441 => "the TURN server does not accept user name and password".into(),
                486 | 508 => format!("the TURN server has no room for us ({code})"),
                _ => format!("the TURN server refuses ({code})"),
            });
            return None;
        }
        // (nobody else may hand out addresses)
        if !m.is_from(&self.login.key) {
            return None;
        }
        self.questions.swap_remove(q);
        match what {
            What::Allocate => {
                self.own = m.get(RELAYED).and_then(|a| address_of(a, &m.id));
                if self.own.is_none() {
                    self.failed = Some("the TURN server gives no address".into());
                }
            }
            What::Bind(i) => self.peers[i].works = true,
            What::Refresh => {}
        }
        if let Some(l) = m.get(LIFETIME).and_then(|l| l.first_chunk()) {
            let time = Duration::from_secs(u32::from_be_bytes(*l) as u64);
            self.renew = now + (time * 3 / 4).clamp(Duration::from_secs(10), RENEW);
        }
        None
    }

    /// Give the address back.
    pub fn close(&mut self, out: &mut Out) {
        if self.own.take().is_some() && self.failed.is_none() {
            let mut m = Writer::new(REFRESH, &random());
            m.put(LIFETIME, &[0; 4]);
            out.push(self.sign(m));
        }
        self.questions.clear();
        self.failed = Some("closed".into());
    }
}

/// How long the first message in a stream is; `None`: not all of its beginning is there.
pub fn length(b: &[u8]) -> Option<usize> {
    let n = u16::from_be_bytes([*b.get(2)?, *b.get(3)?]) as usize;
    Some(if b[0] & 0xc0 == 0x40 { (4 + n).next_multiple_of(4) } else { 20 + n })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places() {
        let p = Place::parse("turn:us%40er:pa%3Ass@turn.example.com:81?transport=tcp").unwrap();
        assert_eq!((&p.host[..], p.port, p.tcp, p.tls), ("turn.example.com", 81, true, false));
        assert_eq!((&p.user[..], &p.password[..]), ("us@er", "pa:ss"));
        let p = Place::parse("turns:[2001:db8::1]").unwrap();
        assert_eq!((&p.host[..], p.port, p.tcp, p.tls), ("2001:db8::1", 5349, true, true));
        assert!(
            Place::parse("stun:h").is_none() && Place::parse("turn:").is_none() && Place::parse("turn:h:x").is_none()
        );
        let link =
            "<stun:stun.example.net>; rel=\"ice-server\", <turn:a.example.net?transport=udp>; rel=\"ice-server\"; \
                    username=\"u,\\\"1\"; credential=\"p;2\"; credential-type=\"password\", <turn:b>; rel=other";
        let all = Place::from_link(link);
        assert_eq!(all.len(), 1);
        assert_eq!((&all[0].host[..], &all[0].user[..], &all[0].password[..]), ("a.example.net", "u,\"1", "p;2"));
        for bad in ["", "<", "<turn:x", "<turn:x>;", "<turn:x>; rel=\"ice-server"] {
            let _ = Place::from_link(bad);
        }
    }

    /// A server that asks for a password, gives an address, and passes on what comes by a channel.
    #[test]
    fn a_way_through() {
        let place = Place::parse("turn:user:secret@h").unwrap();
        let (mut now, peer) = (Instant::now(), SocketAddr::from(([192, 0, 2, 7], 5000)));
        let mut r = Relay::new(&place, 1, &[peer], now);
        let key = md5(b"user:here:secret");
        let ours = SocketAddr::from(([198, 51, 100, 1], 777));
        let mut nonce = b"first".to_vec();
        for round in 0..6 {
            let mut out = Out::new();
            r.poll(now, &mut out);
            for m in out {
                let m = Message::parse(&m).unwrap();
                if m.get(NONCE) != Some(&nonce[..]) {
                    let code = if m.get(NONCE).is_some() { 38 } else { 1 };
                    let mut a = Writer::new(m.kind | REFUSED, &m.id);
                    a.put(ERROR_CODE, &[0, 0, 4, code]);
                    a.put(REALM, b"here");
                    a.put(NONCE, &nonce);
                    r.input(&a.plain(), now);
                    continue;
                }
                assert!(m.is_from(&key) && m.get(USERNAME) == Some(b"user"));
                let mut a = Writer::new(m.kind | SUCCESS, &m.id);
                match m.kind {
                    ALLOCATE => {
                        a.put(RELAYED, &xor_address(ours, &m.id));
                        a.put(LIFETIME, &600u32.to_be_bytes());
                    }
                    BIND => {
                        assert_eq!(address_of(m.get(PEER).unwrap(), &m.id), Some(peer));
                        assert_eq!(m.get(CHANNEL), Some(&[0x40, 0, 0, 0][..]));
                    }
                    kind => panic!("{kind}"),
                }
                let a = a.done(if round == 1 { b"somebody else" } else { &key });
                r.input(&a, now);
                nonce = b"second".to_vec();
            }
            assert!(round > 1 || r.own().is_none(), "with the right signature only");
            now += Duration::from_secs(1);
        }
        assert_eq!((r.own(), r.failure()), (Some(ours), None));
        let alias = r.aliases()[0].0;
        assert!(r.is_ours(alias) && !r.is_ours(peer) && !Relay::new(&place, 0, &[peer], now).is_ours(alias));
        assert_eq!(r.wrap(alias, b"abc").unwrap(), [0x40, 0, 0, 3, b'a', b'b', b'c']);
        assert_eq!(r.input(&[0x40, 0, 0, 2, 1, 2], now), Some((alias, &[1, 2][..])));
        assert_eq!(r.input(&[0x40, 0, 0, 3, 1, 2], now), None);
        assert_eq!(r.input(&[0x40, 5, 0, 1, 1], now), None);
        // it is renewed in time, and given back
        let mut out = Out::new();
        r.poll(now + RENEW, &mut out);
        assert_eq!(out.len(), 2);
        out.clear();
        r.close(&mut out);
        assert_eq!(Message::parse(&out[0]).unwrap().get(LIFETIME), Some(&[0; 4][..]));
    }

    #[test]
    fn nobody_there() {
        let mut now = Instant::now();
        let mut r = Relay::new(&Place::parse("turn:h").unwrap(), 0, &[], now);
        while r.failure().is_none() {
            r.poll(now, &mut Out::new());
            now += Duration::from_millis(100);
        }
        assert!(r.failure().unwrap().contains("does not answer"));
        assert_eq!((length(&[0x40, 0, 0, 5]), length(&[1, 1, 0, 8]), length(&[0, 1, 0])), (Some(12), Some(28), None));
    }
}
