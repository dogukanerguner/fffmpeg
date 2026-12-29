//! The control connection (RFC 2326): requests, answers, authentication, and the media data
//! that comes in between.
use super::Options;
use crate::link::{context, Link};
use crate::log::verbose;
use crate::md5::md5;
use crate::sha256::sha256;
use crate::url::percent_decoded;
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
    /// The URL names the port.
    pub given_port: bool,
    /// Without user name and password: what requests are made for.
    pub plain: String,
    pub login: Option<(String, String)>,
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
        let given_port = port.is_some_and(|p| !p.is_empty());
        let port = match port.filter(|p| !p.is_empty()) {
            Some(p) => p.parse().map_err(|_| bad("invalid port in the URL"))?,
            None if tls => 322,
            None => 554,
        };
        let plain = format!("{}://{address}{path}", if tls { "rtsps" } else { "rtsp" });
        if plain.contains(|c: char| c.is_control() || c == ' ') {
            return Err(bad("the URL contains characters that are not allowed"));
        }
        Ok(Url { tls, host: host.to_string(), port, given_port, plain, login })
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
    Digest { realm: String, nonce: String, opaque: Option<String>, qop: bool, sha: bool },
}

impl Challenge {
    fn name(&self) -> &'static str {
        match self {
            Challenge::Basic => "Basic",
            Challenge::Digest { sha: false, .. } => "Digest, MD5",
            Challenge::Digest { sha: true, .. } => "Digest, SHA-256",
        }
    }

    /// The best of the `WWW-Authenticate` headers.
    fn choose<'a>(headers: impl Iterator<Item = &'a str>) -> Option<Challenge> {
        let mut found: Option<Challenge> = None;
        for h in headers {
            let (scheme, rest) = h.trim().split_once(char::is_whitespace).unwrap_or((h.trim(), ""));
            if scheme.eq_ignore_ascii_case("basic") {
                found = found.or(Some(Challenge::Basic));
            } else if scheme.eq_ignore_ascii_case("digest") {
                let f = fields(rest);
                let get = |n: &str| f.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone());
                let sha = match get("algorithm").map(|a| a.to_ascii_lowercase()).as_deref() {
                    None | Some("md5") => false,
                    Some("sha-256") => true,
                    // (SHA-512/256 and the session variants have not been seen)
                    Some(_) => continue,
                };
                let qop = get("qop").is_some_and(|q| q.split(',').any(|q| q.trim().eq_ignore_ascii_case("auth")));
                let (realm, nonce) = (get("realm").unwrap_or_default(), get("nonce").unwrap_or_default());
                // The strongest one of what is offered.
                if !matches!(found, Some(Challenge::Digest { sha: old, .. }) if old || !sha) {
                    found = Some(Challenge::Digest { realm, nonce, opaque: get("opaque"), qop, sha });
                }
            }
        }
        found
    }

    fn answer(&self, (user, password): &(String, String), method: &str, uri: &str, count: u32, own: &str) -> String {
        match self {
            Challenge::Basic => format!("Basic {}", crate::base64(format!("{user}:{password}").as_bytes())),
            Challenge::Digest { realm, nonce, opaque, qop, sha } => {
                let hash = |s: String| if *sha { hex(&sha256(s.as_bytes())) } else { hex(&md5(s.as_bytes())) };
                let who = hash(format!("{user}:{realm}:{password}"));
                let what = hash(format!("{method}:{uri}"));
                let middle = if *qop { format!("{nonce}:{count:08x}:{own}:auth") } else { nonce.clone() };
                let response = hash(format!("{who}:{middle}:{what}"));
                let mut a = format!(
                    "Digest username=\"{user}\", realm=\"{realm}\", nonce=\"{nonce}\", uri=\"{uri}\", response=\"{response}\""
                );
                if *sha {
                    a += ", algorithm=SHA-256";
                }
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

/// The serving side of it: who wants something has to know the name and the password. One for
/// every connection, so that an answer is of no use on another one.
pub struct Guard {
    login: Option<(String, String)>,
    challenge: Challenge,
    nonce: String,
    pub passed: bool,
    /// Wrong answers so far.
    wrong: u32,
}

const REALM: &str = "fffmpeg";

impl Guard {
    pub fn new(login: Option<(String, String)>) -> io::Result<Guard> {
        let mut b = [0; 16];
        getrandom::fill(&mut b).map_err(|e| io::Error::other(format!("no random numbers: {e}")))?;
        let nonce = hex(&b);
        // (MD5 because SHA-256 is not known to many; Basic would show the password to everybody)
        let challenge =
            Challenge::Digest { realm: REALM.into(), nonce: nonce.clone(), opaque: None, qop: false, sha: false };
        Ok(Guard { passed: login.is_none(), login, challenge, nonce, wrong: 0 })
    }

    /// Whether the request may be answered. If not, it has been: with an error when the
    /// other side has guessed often enough.
    pub fn lets_in(&mut self, c: &mut Client, r: &Request) -> io::Result<bool> {
        if self.passed || r.method == "OPTIONS" {
            return Ok(true);
        }
        let given = r.with.header("Authorization");
        if given.is_some_and(|a| self.is_right(a, r)) {
            self.passed = true;
            return Ok(true);
        }
        let ask = format!("WWW-Authenticate: Digest realm=\"{REALM}\", nonce=\"{}\"\r\n", self.nonce);
        c.reply(r, "401 Unauthorized", &ask)?;
        self.wrong += given.is_some() as u32;
        if self.wrong >= 3 {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "wrong user name or password"));
        }
        Ok(false)
    }

    fn is_right(&self, given: &str, r: &Request) -> bool {
        let Some(login) = &self.login else { return true };
        let Some((scheme, rest)) = given.trim().split_once(char::is_whitespace) else { return false };
        let f = fields(rest);
        let get = |n: &str| f.iter().find(|(k, _)| k == n).map_or("", |(_, v)| v.as_str());
        // (some name the session, not the stream in it)
        let uri = get("uri");
        if !scheme.eq_ignore_ascii_case("digest") || uri.is_empty() || !r.uri.starts_with(uri.trim_end_matches('/')) {
            return false;
        }
        let right = self.challenge.answer(login, &r.method, uri, 0, "");
        let right = fields(right.split_once(' ').map_or("", |(_, f)| f));
        let right = right.iter().find(|(k, _)| k == "response").map_or("", |(_, v)| v.as_str());
        let response = get("response").to_ascii_lowercase();
        // (in a time that does not say how much of it was right)
        let same =
            right.len() == response.len() && right.bytes().zip(response.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        same && get("username") == login.0 && get("nonce") == self.nonce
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

/// What the other side asks for.
pub struct Request {
    pub method: String,
    pub uri: String,
    /// Its headers and body.
    pub with: Answer,
}

enum Message {
    /// Interleaved data and its channel.
    Data(u8, Vec<u8>),
    Answer(Answer),
    Request(Request),
}

/// A packet as it goes through the control connection.
pub fn interleaved(channel: u8, data: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&[b'$', channel]);
    out.extend_from_slice(&(data.len() as u16).to_be_bytes());
    out.extend_from_slice(data);
}

pub struct Client {
    pub url: Url,
    pub link: Link,
    /// The other side is the client.
    serving: bool,
    /// The other half of an HTTP tunnel.
    post: Option<Link>,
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
        let Some(tls) = o.tunnel else {
            let link = Link::connect(&o.link, &url.host, url.port, url.tls)?;
            return Ok(Client::new(url, link, None, o));
        };
        // Through HTTP: what comes to us is the answer to a GET, what we send is the body of
        // a POST, in Base64. A cookie says that both belong together.
        let port = match (url.given_port, tls) {
            (true, _) => url.port,
            (false, true) => 443,
            (false, false) => 80,
        };
        let path = url.plain.find("://").and_then(|i| url.plain[i + 3..].split_once('/')).map_or("", |(_, p)| p);
        let cookie = format!("{:08x}{:08x}", super::random(), super::random());
        let common = format!("Host: {}:{port}\r\nUser-Agent: {}\r\nx-sessioncookie: {cookie}\r\n", url.host, o.agent);
        let none = "Pragma: no-cache\r\nCache-Control: no-cache\r\n\r\n";
        let mut link = Link::connect(&o.link, &url.host, port, tls)?;
        let get = format!("GET /{path} HTTP/1.0\r\n{common}Accept: application/x-rtsp-tunnelled\r\n{none}");
        link.write_all(get.as_bytes())?;
        let (mut head, limit) = (Vec::new(), o.link.rw_timeout.unwrap_or(ANSWER));
        let end = loop {
            if let Some(i) = head.windows(4).position(|w| w == b"\r\n\r\n") {
                break i;
            }
            let mut b = [0; 4096];
            let n = link.read(&mut b, Some(limit)).map_err(|e| context("no answer to the HTTP tunnel", e))?;
            if n == 0 || head.len() > 65_536 {
                return Err(Error::invalid("rtsp: the server does not answer the HTTP tunnel"));
            }
            head.extend_from_slice(&b[..n]);
        };
        let text = String::from_utf8_lossy(&head[..end]).into_owned();
        let first = text.lines().next().unwrap_or("").to_string();
        if first.split(' ').nth(1) != Some("200") || !first.starts_with("HTTP/") {
            return Err(io::Error::other(format!("rtsp: the server refuses the HTTP tunnel: {first}")).into());
        }
        let mut post = Link::connect(&o.link, &url.host, port, tls)?;
        // (the length is a formality of this scheme: the body has no end)
        let ask = format!(
            "POST /{path} HTTP/1.0\r\n{common}Content-Type: application/x-rtsp-tunnelled\r\nContent-Length: 32767\r\n{none}"
        );
        post.write_all(ask.as_bytes())?;
        verbose!("rtsp: through an HTTP tunnel on port {port}");
        let mut c = Client::new(url, link, Some(post), o);
        c.buf = head.split_off(end + 4);
        Ok(c)
    }

    /// The serving side of a connection.
    pub fn accepted(url: Url, link: Link, o: &Options) -> Client {
        Client { serving: true, ..Client::new(url, link, None, o) }
    }

    fn new(url: Url, link: Link, post: Option<Link>, o: &Options) -> Client {
        Client {
            control: url.plain.clone(),
            url,
            link,
            serving: false,
            post,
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
        }
    }

    fn send(&mut self, method: &str, uri: &str, headers: &[(&str, String)], body: &str) -> io::Result<()> {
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
        if !body.is_empty() {
            r += &format!("Content-Length: {}\r\n", body.len());
        }
        r += "\r\n";
        r += body;
        verbose!("rtsp: {method} {uri}");
        self.asked = Instant::now();
        self.put(r.as_bytes())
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
                    let mut w = first.split(' ').map(str::to_string);
                    let (method, uri) = (w.next().unwrap_or_default(), w.next().unwrap_or_default());
                    Message::Request(Request { method, uri, with: a })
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

    fn refuse(&mut self, r: &Request) -> io::Result<()> {
        let known = matches!(r.method.as_str(), "OPTIONS" | "GET_PARAMETER" | "SET_PARAMETER");
        if r.method == "TEARDOWN" {
            self.reply(r, "200 OK", "")?;
            self.session = None;
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.reply(r, if known { "200 OK" } else { "501 Not Implemented" }, "")
    }

    /// `headers`: whole lines.
    pub fn reply(&mut self, r: &Request, status: &str, headers: &str) -> io::Result<()> {
        self.reply_with(r, status, headers, "")
    }

    pub fn reply_with(&mut self, r: &Request, status: &str, headers: &str, body: &str) -> io::Result<()> {
        verbose!("rtsp: {} from the other side: {status}", r.method);
        let cseq = r.with.header("CSeq").unwrap_or("0");
        let session = self.session.as_ref().map(|s| format!("Session: {s}\r\n")).unwrap_or_default();
        let length = if body.is_empty() { String::new() } else { format!("Content-Length: {}\r\n", body.len()) };
        self.put(format!("RTSP/1.0 {status}\r\nCSeq: {cseq}\r\n{session}{headers}{length}\r\n{body}").as_bytes())
    }

    /// The next request, for the serving side.
    pub fn asked(&mut self) -> io::Result<Request> {
        let limit = self.link.timeout().unwrap_or(ANSWER);
        self.request_within(Some(limit))?
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "timed out waiting for a request"))
    }

    /// The same with a limit, or only what there is already. Data that comes in between
    /// (reports of a receiver) says no more than that the other side is there.
    pub fn request_within(&mut self, wait: Option<Duration>) -> io::Result<Option<Request>> {
        let start = Instant::now();
        loop {
            match self.parse()? {
                Some(Message::Request(r)) => return Ok(Some(r)),
                Some(_) => {}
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

    /// To the other side, through the tunnel if there is one.
    fn put(&mut self, data: &[u8]) -> io::Result<()> {
        match &mut self.post {
            Some(p) => p.write_all(crate::base64(data).as_bytes()),
            None => self.link.write_all(data),
        }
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
                Some(Message::Request(r)) => self.refuse(&r)?,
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
        self.request_with(method, uri, headers, "")
    }

    pub fn request_with(&mut self, method: &str, uri: &str, headers: &[(&str, String)], body: &str) -> Result<Answer> {
        let mut tries = 0;
        loop {
            self.send(method, uri, headers, body)?;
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
        if let Some(c) = &self.challenge {
            verbose!("rtsp: authentication: {}", c.name());
        }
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
        if !self.serving && self.asked.elapsed() >= self.session_time / 2 {
            let uri = self.control.clone();
            self.send(if self.get_parameter { "GET_PARAMETER" } else { "OPTIONS" }, &uri, &[], "")?;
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
                Some(Message::Request(r)) => self.refuse(&r)?,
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
        let mut b = Vec::with_capacity(data.len() + 4);
        interleaved(channel, data, &mut b);
        self.send_frames(&b)
    }

    /// Several of them at once.
    pub fn send_frames(&mut self, frames: &[u8]) -> io::Result<()> {
        self.put(frames)
    }

    /// Say goodbye, without insisting on an answer.
    pub fn teardown(&mut self) {
        if self.serving {
            self.link.close(Duration::from_millis(300));
        } else if self.session.is_some() {
            let uri = self.control.clone();
            if self.send("TEARDOWN", &uri, &[], "").is_ok() {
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
        assert_eq!(c, Challenge::Digest { realm: "r".into(), nonce: "n".into(), opaque: None, qop: false, sha: false });
        assert!(!c.answer(&login, "GET", "/", 1, "x").contains("qop"));
        let sha = "Digest realm=\"r\", nonce=\"n\", algorithm=SHA-256";
        for offers in [[sha, "Basic realm=\"r\""], ["Digest realm=r, nonce=n", sha], [sha, "Digest realm=r, nonce=n"]] {
            let c = Challenge::choose(offers.into_iter()).unwrap();
            assert!(matches!(c, Challenge::Digest { sha: true, .. }), "{offers:?}");
        }
        let other = "Digest realm=\"r\", nonce=\"n\", algorithm=SHA-512-256";
        assert_eq!(Challenge::choose([other].into_iter()), None);
        // the example of RFC 7616, 3.9.1
        let h = "Digest realm=\"http-auth@example.org\", qop=\"auth, auth-int\", algorithm=SHA-256, \
                 nonce=\"7ypf/xlj9XXwfDPEoM4URrv/xwf94BcCAzFZH4GiTo0v\", opaque=\"FQhe/qaU925kfnzjCev0ciny7QMkPqMAFRtzCUYo5tdS\"";
        let a = Challenge::choose([h].into_iter()).unwrap().answer(
            &("Mufasa".to_string(), "Circle of Life".to_string()),
            "GET",
            "/dir/index.html",
            1,
            "f2/wE4q74E6zIJEtWaHKaf5wv/H5QzzpXusqGemxURZJ",
        );
        assert!(a.contains("response=\"753927fa0e85d155564e2e272a28d1802ca10daf4496794697cf8db5856cb6c1\""), "{a}");
        assert_eq!(Challenge::Basic.answer(&("a".into(), "b".into()), "", "", 0, ""), "Basic YTpi");
    }

    #[test]
    fn guard() {
        let login = ("me".to_string(), "dummypassword".to_string());
        let g = Guard::new(Some(login.clone())).unwrap();
        let request =
            |method: &str, uri: &str| Request { method: method.into(), uri: uri.into(), with: Answer::default() };
        let r = request("SETUP", "rtsp://h/live/streamid=0");
        let answer = |login: &(String, String), method: &str, uri: &str| g.challenge.answer(login, method, uri, 1, "x");
        assert!(g.is_right(&answer(&login, "SETUP", "rtsp://h/live/streamid=0"), &r));
        assert!(g.is_right(&answer(&login, "SETUP", "rtsp://h/live/"), &r));
        assert!(!g.is_right(&answer(&login, "PLAY", "rtsp://h/live/streamid=0"), &r));
        assert!(!g.is_right(&answer(&login, "SETUP", "rtsp://h/other"), &r));
        assert!(!g.is_right(&answer(&("me".into(), "".into()), "SETUP", "rtsp://h/live"), &r));
        assert!(!g.is_right(&answer(&("you".into(), login.1.clone()), "SETUP", "rtsp://h/live"), &r));
        // the answer to another question
        let other = Guard::new(Some(login.clone())).unwrap();
        assert!(!other.is_right(&answer(&login, "SETUP", "rtsp://h/live"), &r));
        for bad in ["", "Digest", "Digest ", "Basic bWU6ZHVtbXlwYXNzd29yZA==", "Digest username=\"me\", uri=\"/\""] {
            assert!(!g.is_right(bad, &r), "{bad}");
        }
        assert!(Guard::new(None).unwrap().passed && !g.passed);
    }
}
