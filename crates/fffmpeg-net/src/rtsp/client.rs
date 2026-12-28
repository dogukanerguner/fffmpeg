//! The control connection (RFC 2326): requests, answers, authentication, and the media data
//! that comes in between.
use super::Options;
use crate::link::{context, Link};
use crate::log::verbose;
use crate::md5::md5;
use fffmpeg_core::io::url_scheme;
use fffmpeg_core::{Error, Result};
use std::collections::VecDeque;
use std::io;
use std::time::{Duration, Instant};

/// How long an answer may take when no timeout is given.
const ANSWER: Duration = Duration::from_secs(15);
/// No header or description is longer.
const LARGEST: usize = 1 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Url {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    /// Without user name and password: what requests are made for.
    pub plain: String,
    pub login: Option<(String, String)>,
}

fn percent_decoded(text: &str) -> String {
    let b = text.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        let code = (b[i] == b'%').then(|| text.get(i + 1..i + 3)).flatten();
        match code.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            Some(c) => {
                out.push(c);
                i += 3;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl Url {
    pub fn parse(url: &str) -> Result<Url> {
        let bad = |what: &str| Error::arg(format!("rtsp: {what}"));
        let tls = match url_scheme(url).as_deref() {
            Some("rtsp") => false,
            Some("rtsps") => true,
            _ => return Err(bad("the URL does not start with rtsp:// or rtsps://")),
        };
        let rest = &url[url.find("://").map_or(0, |i| i + 3)..];
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let (authority, path) = rest.split_at(end);
        // (a password may contain an `@`)
        let (login, address) = match authority.rsplit_once('@') {
            Some((l, a)) => {
                let (user, password) = l.split_once(':').unwrap_or((l, ""));
                let password = percent_decoded(password);
                fffmpeg_core::redact::secret(&password);
                (Some((percent_decoded(user), password)), a)
            }
            None => (None, authority),
        };
        let (host, port) = match address.strip_prefix('[') {
            Some(v6) => {
                let (host, rest) = v6.split_once(']').ok_or_else(|| bad("']' is missing in the URL"))?;
                (host, rest.strip_prefix(':'))
            }
            None => match address.rsplit_once(':') {
                Some((h, p)) => (h, Some(p)),
                None => (address, None),
            },
        };
        if host.is_empty() {
            return Err(bad("the URL names no host"));
        }
        let port = match port.filter(|p| !p.is_empty()) {
            Some(p) => p.parse().map_err(|_| bad("invalid port in the URL"))?,
            None if tls => 322,
            None => 554,
        };
        let plain = format!("{}://{address}{path}", if tls { "rtsps" } else { "rtsp" });
        if plain.contains(|c: char| c.is_control() || c == ' ') {
            return Err(bad("the URL contains characters that are not allowed"));
        }
        Ok(Url { tls, host: host.to_string(), port, plain, login })
    }
}

/// The names and values after the scheme in `WWW-Authenticate: Digest realm="x", ...`.
fn fields(text: &str) -> Vec<(String, String)> {
    let (mut out, mut rest) = (Vec::new(), text);
    while let Some((name, tail)) = rest.split_once('=') {
        let name = name.trim_matches(|c: char| c == ',' || c.is_whitespace()).to_ascii_lowercase();
        let tail = tail.trim_start();
        let (value, after) = match tail.strip_prefix('"') {
            Some(q) => q.split_once('"').unwrap_or((q, "")),
            None => tail.split_once(',').unwrap_or((tail, "")),
        };
        out.push((name, value.trim().to_string()));
        rest = after;
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

/// How a server wants to be told who we are.
#[derive(Clone, Debug, PartialEq)]
pub enum Challenge {
    Basic,
    Digest { realm: String, nonce: String, opaque: Option<String>, qop: bool },
}

impl Challenge {
    /// The best of the `WWW-Authenticate` headers.
    fn choose<'a>(headers: impl Iterator<Item = &'a str>) -> Option<Challenge> {
        let mut basic = None;
        for h in headers {
            let (scheme, rest) = h.trim().split_once(char::is_whitespace).unwrap_or((h.trim(), ""));
            if scheme.eq_ignore_ascii_case("basic") {
                basic = Some(Challenge::Basic);
            } else if scheme.eq_ignore_ascii_case("digest") {
                let f = fields(rest);
                let get = |n: &str| f.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone());
                if get("algorithm").is_some_and(|a| !a.eq_ignore_ascii_case("md5")) {
                    continue;
                }
                let qop = get("qop").is_some_and(|q| q.split(',').any(|q| q.trim().eq_ignore_ascii_case("auth")));
                let (realm, nonce) = (get("realm").unwrap_or_default(), get("nonce").unwrap_or_default());
                return Some(Challenge::Digest { realm, nonce, opaque: get("opaque"), qop });
            }
        }
        basic
    }

    fn answer(&self, (user, password): &(String, String), method: &str, uri: &str, count: u32, own: &str) -> String {
        match self {
            Challenge::Basic => format!("Basic {}", crate::base64(format!("{user}:{password}").as_bytes())),
            Challenge::Digest { realm, nonce, opaque, qop } => {
                let who = hex(&md5(format!("{user}:{realm}:{password}").as_bytes()));
                let what = hex(&md5(format!("{method}:{uri}").as_bytes()));
                let middle = if *qop { format!("{nonce}:{count:08x}:{own}:auth") } else { nonce.clone() };
                let response = hex(&md5(format!("{who}:{middle}:{what}").as_bytes()));
                let mut a = format!(
                    "Digest username=\"{user}\", realm=\"{realm}\", nonce=\"{nonce}\", uri=\"{uri}\", response=\"{response}\""
                );
                if *qop {
                    a += &format!(", qop=auth, nc={count:08x}, cnonce=\"{own}\"");
                }
                if let Some(o) = opaque {
                    a += &format!(", opaque=\"{o}\"");
                }
                a
            }
        }
    }
}

#[derive(Debug, Default)]
pub struct Answer {
    pub status: u32,
    pub reason: String,
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Answer {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

enum Message {
    /// Interleaved data and its channel.
    Data(u8, Vec<u8>),
    Answer(Answer),
    /// From the server; the `CSeq` of it.
    Request(String, String),
}

pub struct Client {
    pub url: Url,
    pub link: Link,
    buf: Vec<u8>,
    at: usize,
    challenge: Option<Challenge>,
    cseq: u32,
    count: u32,
    pub session: Option<String>,
    /// The server forgets the session after this time without a request.
    pub session_time: Duration,
    /// `GET_PARAMETER` is among the methods of the server.
    get_parameter: bool,
    agent: String,
    /// Data that came while an answer was waited for.
    pending: VecDeque<(u8, Vec<u8>)>,
    asked: Instant,
    /// The control URL of the whole session.
    pub control: String,
}

impl Client {
    pub fn connect(url: Url, o: &Options) -> Result<Client> {
        let link = Link::connect(&o.link, &url.host, url.port, url.tls)?;
        Ok(Client {
            control: url.plain.clone(),
            url,
            link,
            buf: Vec::new(),
            at: 0,
            challenge: None,
            cseq: 0,
            count: 0,
            session: None,
            session_time: Duration::from_secs(60),
            get_parameter: false,
            agent: o.agent.clone(),
            pending: VecDeque::new(),
            asked: Instant::now(),
        })
    }

    fn send(&mut self, method: &str, uri: &str, headers: &[(&str, String)]) -> io::Result<()> {
        self.cseq += 1;
        let mut r = format!("{method} {uri} RTSP/1.0\r\nCSeq: {}\r\nUser-Agent: {}\r\n", self.cseq, self.agent);
        for (k, v) in headers {
            r += &format!("{k}: {v}\r\n");
        }
        if let Some(s) = &self.session {
            r += &format!("Session: {s}\r\n");
        }
        if let (Some(c), Some(login)) = (&self.challenge, &self.url.login) {
            self.count += 1;
            let own = format!("{:08x}", super::random());
            r += &format!("Authorization: {}\r\n", c.answer(login, method, uri, self.count, &own));
        }
        r += "\r\n";
        verbose!("rtsp: {method} {uri}");
        self.asked = Instant::now();
        self.link.write_all(r.as_bytes())
    }

    /// A message that is complete in the buffer.
    fn parse(&mut self) -> io::Result<Option<Message>> {
        loop {
            let b = &self.buf[self.at..];
            match b.first() {
                None => return Ok(None),
                Some(b'$') => {
                    let [_, channel, h, l, rest @ ..] = b else { return Ok(None) };
                    let n = u16::from_be_bytes([*h, *l]) as usize;
                    let Some(data) = rest.get(..n) else { return Ok(None) };
                    let m = Message::Data(*channel, data.to_vec());
                    self.at += 4 + n;
                    return Ok(Some(m));
                }
                Some(c) if c.is_ascii_uppercase() => {}
                // (line ends between messages, or something broken)
                Some(_) => {
                    self.at += 1;
                    continue;
                }
            }
            let too_long = || io::Error::new(io::ErrorKind::InvalidData, "an answer of the server is too long");
            let Some(end) = b.windows(4).position(|w| w == b"\r\n\r\n") else {
                return if b.len() > LARGEST { Err(too_long()) } else { Ok(None) };
            };
            let head = String::from_utf8_lossy(&b[..end]).into_owned();
            let mut lines = head.split("\r\n");
            let first = lines.next().unwrap_or("");
            let mut a = Answer::default();
            for l in lines {
                if let Some((k, v)) = l.split_once(':') {
                    a.headers.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
            let length = a.header("Content-Length").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            if length > LARGEST {
                return Err(too_long());
            }
            let Some(body) = b.get(end + 4..end + 4 + length) else { return Ok(None) };
            a.body = body.to_vec();
            self.at += end + 4 + length;
            return Ok(Some(match first.strip_prefix("RTSP/") {
                Some(rest) => {
                    let mut w = rest.splitn(3, ' ');
                    a.status = w.nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                    a.reason = w.next().unwrap_or("").to_string();
                    Message::Answer(a)
                }
                None => {
                    let method = first.split(' ').next().unwrap_or("").to_string();
                    Message::Request(method, a.header("CSeq").unwrap_or("0").to_string())
                }
            }));
        }
    }

    /// Read more; `None` for the limit: do not wait. False: nothing came.
    fn fill(&mut self, wait: Option<Duration>) -> io::Result<bool> {
        self.buf.drain(..self.at);
        self.at = 0;
        let have = self.buf.len();
        self.buf.resize(have + 65536, 0);
        let r = match wait {
            Some(limit) => self.link.read(&mut self.buf[have..], Some(limit)).map(Some),
            None => self.link.poll(&mut self.buf[have..]),
        };
        self.buf.truncate(have + r.as_ref().ok().copied().flatten().unwrap_or(0));
        match r {
            Ok(Some(0)) => Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => Ok(n.is_some()),
            Err(e) => Err(e),
        }
    }

    fn refuse(&mut self, method: &str, cseq: &str) -> io::Result<()> {
        // (a server that asks whether we are there is told so)
        let status = if matches!(method, "OPTIONS" | "GET_PARAMETER") { "200 OK" } else { "501 Not Implemented" };
        self.link.write_all(format!("RTSP/1.0 {status}\r\nCSeq: {cseq}\r\n\r\n").as_bytes())
    }

    fn answer(&mut self) -> io::Result<Answer> {
        let limit = self.link.timeout().unwrap_or(ANSWER);
        let start = Instant::now();
        loop {
            match self.parse()? {
                Some(Message::Answer(a)) => {
                    // (100 Continue)
                    if a.status >= 200 {
                        return Ok(a);
                    }
                }
                Some(Message::Data(c, d)) => self.pending.push_back((c, d)),
                Some(Message::Request(method, cseq)) => self.refuse(&method, &cseq)?,
                None => {
                    let left = limit.saturating_sub(start.elapsed());
                    if left.is_zero() {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "the server does not answer"));
                    }
                    self.fill(Some(left)).map_err(|e| match e.kind() {
                        io::ErrorKind::UnexpectedEof => context("the server closed the connection", e),
                        _ => e,
                    })?;
                }
            }
        }
    }

    /// Ask, and once more with the password if the server wants one.
    pub fn request(&mut self, method: &str, uri: &str, headers: &[(&str, String)]) -> Result<Answer> {
        let mut tries = 0;
        loop {
            self.send(method, uri, headers)?;
            let a = self.answer()?;
            verbose!("rtsp: {} {}", a.status, a.reason);
            if let Some(s) = a.header("Session") {
                let mut parts = s.split(';');
                self.session = parts.next().map(|s| s.trim().to_string());
                let time = parts.find_map(|p| p.trim().strip_prefix("timeout=")?.trim().parse::<u64>().ok());
                if let Some(t) = time {
                    self.session_time = Duration::from_secs(t.clamp(2, 3600));
                }
            }
            if a.status != 401 {
                return Ok(a);
            }
            if self.url.login.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "the server asks for a user name and password",
                )
                .into());
            }
            let had = self.challenge.is_some();
            self.learn(&a);
            if self.challenge.is_none() && !had {
                return Err(Error::Unsupported("rtsp: the server wants an authentication we do not have".into()));
            }
            tries += 1;
            // (a second time: the nonce may have been too old)
            if tries > 1 + had as u32 || self.challenge.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "the server refuses the user name or password",
                )
                .into());
            }
        }
    }

    fn learn(&mut self, a: &Answer) {
        let headers = a.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("WWW-Authenticate"));
        self.challenge = Challenge::choose(headers.map(|(_, v)| v.as_str()));
        self.count = 0;
    }

    pub fn options(&mut self) -> Result<()> {
        let uri = self.url.plain.clone();
        let a = self.request("OPTIONS", &uri, &[])?;
        self.get_parameter =
            a.header("Public").is_some_and(|p| p.split(',').any(|m| m.trim().eq_ignore_ascii_case("GET_PARAMETER")));
        Ok(())
    }

    /// Tell the server from time to time that we are still there.
    pub fn keep_alive(&mut self) -> io::Result<()> {
        if self.asked.elapsed() >= self.session_time / 2 {
            let uri = self.control.clone();
            self.send(if self.get_parameter { "GET_PARAMETER" } else { "OPTIONS" }, &uri, &[])?;
        }
        Ok(())
    }

    /// The next interleaved data. With a limit it is waited for; without, only what there is
    /// is looked at. `None`: nothing came. An `UnexpectedEof` says that the server has gone.
    pub fn data(&mut self, wait: Option<Duration>) -> io::Result<Option<(u8, Vec<u8>)>> {
        if let Some(d) = self.pending.pop_front() {
            return Ok(Some(d));
        }
        let start = Instant::now();
        loop {
            match self.parse()? {
                Some(Message::Data(c, d)) => return Ok(Some((c, d))),
                Some(Message::Answer(a)) if a.status == 401 && self.url.login.is_some() => {
                    // (a new nonce for the next keep-alive, which is due at once)
                    self.learn(&a);
                    self.asked = Instant::now().checked_sub(self.session_time * 2 / 5).unwrap_or(self.asked);
                }
                Some(Message::Answer(_)) => {}
                Some(Message::Request(method, cseq)) => self.refuse(&method, &cseq)?,
                None => {
                    let left = wait.map(|w| w.saturating_sub(start.elapsed()));
                    if left.is_some_and(|l| l.is_zero()) {
                        return Ok(None);
                    }
                    match self.fill(left) {
                        Ok(true) => {}
                        Ok(false) => return Ok(None),
                        Err(e) if e.kind() == io::ErrorKind::TimedOut => return Ok(None),
                        Err(e) => return Err(e),
                    }
                }
            }
        }
    }

    pub fn send_data(&mut self, channel: u8, data: &[u8]) -> io::Result<()> {
        let mut b = vec![b'$', channel];
        b.extend_from_slice(&(data.len() as u16).to_be_bytes());
        b.extend_from_slice(data);
        self.link.write_all(&b)
    }

    /// Say goodbye, without insisting on an answer.
    pub fn teardown(&mut self) {
        if self.session.is_some() {
            let uri = self.control.clone();
            if self.send("TEARDOWN", &uri, &[]).is_ok() {
                self.link.close(Duration::from_millis(300));
            }
            self.session = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls() {
        let u = Url::parse("rtsp://me:p%40ss@w@[::1]:8554/live/a?x=1").unwrap();
        assert_eq!((u.host.as_str(), u.port, u.plain.as_str()), ("::1", 8554, "rtsp://[::1]:8554/live/a?x=1"));
        assert_eq!(u.login, Some(("me".into(), "p@ss@w".into())));
        let u = Url::parse("rtsps://cam/x").unwrap();
        assert_eq!((u.tls, u.port, u.login), (true, 322, None));
        for bad in ["rtsp://", "rtsp://:1/x", "rtsp://h:x/", "http://h/", "rtsp://h/a\r\nX: y", "rtsp://[::1/x"] {
            assert!(Url::parse(bad).is_err(), "{bad}");
        }
        assert_eq!(percent_decoded("a%2"), "a%2");
        assert_eq!(percent_decoded("%é%41"), "%éA");
    }

    /// The example of RFC 2617, 3.5, and the older form without `qop`.
    #[test]
    fn digest() {
        let h = "Digest realm=\"testrealm@host.com\", qop=\"auth,auth-int\", nonce=\"dcd98b7102dd2f0e8b11d0f600bfb0c093\", opaque=\"5ccc069c403ebaf9f0171e9517f40e41\"";
        let c = Challenge::choose(["Basic realm=\"x\"", h].into_iter()).unwrap();
        let login = ("Mufasa".to_string(), "Circle Of Life".to_string());
        let a = c.answer(&login, "GET", "/dir/index.html", 1, "0a4f113b");
        assert!(a.contains("response=\"6629fae49393a05397450978507c4ef1\""), "{a}");
        assert!(a.contains("nc=00000001") && a.contains("opaque=\"5ccc069c403ebaf9f0171e9517f40e41\""));
        let c = Challenge::choose(["digest realm=r,nonce=n"].into_iter()).unwrap();
        assert_eq!(c, Challenge::Digest { realm: "r".into(), nonce: "n".into(), opaque: None, qop: false });
        assert!(!c.answer(&login, "GET", "/", 1, "x").contains("qop"));
        let sha = "Digest realm=\"r\", nonce=\"n\", algorithm=SHA-256";
        assert_eq!(Challenge::choose([sha, "Basic realm=\"r\""].into_iter()), Some(Challenge::Basic));
        assert_eq!(Challenge::choose([sha].into_iter()), None);
        assert_eq!(Challenge::Basic.answer(&("a".into(), "b".into()), "", "", 0, ""), "Basic YTpi");
    }
}
