//! A small HTTP/1.1 server for the files of a live HLS output (`-hls_serve`). Low-Latency HLS needs one
//! that knows the playlists (RFC 8216bis, 6.2.5): a request for one that is not there yet is
//! answered when it is, and so is the one for the next part.
//!
//! It gives out what it was told of and nothing else: names are looked up in a list, never in a directory,
//! and what lies under a name has to be the file that was announced. Whoever asks is not trusted: see
//! [`Limits`] and [`request`].
mod request;

use request::{Incoming, Method, Request, Wanted, NOT_FOUND};
use std::collections::HashMap;
use std::fs::{File, Metadata};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// What those who ask may take of us.
#[derive(Clone, Copy)]
struct Limits {
    /// Connections at once. Each is a thread and up to two open files, of which macOS allows 256 to a
    /// program, and the output needs some.
    connections: usize,
    /// Those of one address (IPv6: of one /64 network), unless it is this machine: a proxy comes from there.
    of_one: usize,
    is_this_machine_free: bool,
    /// How long a connection may do nothing, and how long nobody may take what is sent.
    idle: Duration,
    /// How long a request may take to come in, from its first byte.
    request: Duration,
    /// The longest that a request for something to come is held.
    held: Duration,
    /// Besides `idle`, an answer may take a second for so many bytes.
    slowest: u64,
}

const LIMITS: Limits = Limits {
    connections: 100,
    of_one: 32,
    is_this_machine_free: true,
    idle: Duration::from_secs(30),
    request: Duration::from_secs(10),
    held: Duration::from_secs(30),
    slowest: 4096,
};

/// How far a media playlist is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Progress {
    /// The number of the segment that comes next, or is under way.
    pub segment: u64,
    /// The parts of it that are there.
    pub parts: u64,
    /// The longest segment, in seconds.
    pub target: u64,
    pub ended: bool,
}

struct Playlist {
    text: Vec<u8>,
    progress: Progress,
    /// The part that players may ask for before it is there.
    hint: Option<String>,
}

/// A file as it was when it was announced.
#[derive(Clone)]
struct Announced {
    path: PathBuf,
    identity: Option<(u64, u64)>,
}

impl Announced {
    fn open(&self) -> io::Result<File> {
        let other = || io::Error::new(ErrorKind::NotFound, "not the file that was written");
        // (looked at first: opening something else than a file could take for ever)
        if !std::fs::symlink_metadata(&self.path)?.is_file() {
            return Err(other());
        }
        let f = File::open(&self.path)?;
        let m = f.metadata()?;
        if !m.is_file() || identity(&m) != self.identity {
            return Err(other());
        }
        Ok(f)
    }
}

/// What stays the same of a file and is another in every other one, where the system tells.
#[cfg(unix)]
fn identity(m: &Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((m.dev(), m.ino()))
}

#[cfg(not(unix))]
fn identity(_: &Metadata) -> Option<(u64, u64)> {
    None
}

#[derive(Default)]
struct State {
    files: HashMap<String, Announced>,
    playlists: HashMap<String, Playlist>,
    connections: usize,
    /// How many of them each address has.
    from: HashMap<IpAddr, usize>,
    asked: Option<Instant>,
    over: bool,
}

struct Shared {
    limits: Limits,
    state: Mutex<State>,
    news: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wait for news, until `end`. False: that has come.
    fn wait<'a>(&self, s: MutexGuard<'a, State>, end: Instant) -> (MutexGuard<'a, State>, bool) {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return (s, false);
        }
        (self.news.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0, true)
    }
}

pub struct FileServer {
    shared: Arc<Shared>,
    address: SocketAddr,
}

impl FileServer {
    /// `address`: `host:port`, or `:port` for this machine only. Others can come in if it is told so
    /// (`0.0.0.0:port`, `[::]:port`).
    pub fn new(address: &str) -> io::Result<FileServer> {
        FileServer::with(address, LIMITS)
    }

    fn with(address: &str, limits: Limits) -> io::Result<FileServer> {
        let context = |e: io::Error| io::Error::new(e.kind(), format!("cannot serve at '{address}': {e}"));
        let full = if address.starts_with(':') { format!("127.0.0.1{address}") } else { address.to_string() };
        let listener =
            full.to_socket_addrs().and_then(|a| TcpListener::bind(&a.collect::<Vec<_>>()[..])).map_err(context)?;
        let address = listener.local_addr()?;
        let shared = Arc::new(Shared { limits, state: Mutex::default(), news: Condvar::new() });
        let s = shared.clone();
        std::thread::Builder::new().name("hls-serve".into()).spawn(move || accept(listener, s))?;
        Ok(FileServer { shared, address })
    }

    pub fn address(&self) -> SocketAddr {
        self.address
    }

    /// This file is there: the one that has this path now, not what may be put in its place.
    pub fn put(&self, name: &str, path: PathBuf) {
        let is_right = |m: &Metadata| m.is_file() && request::is_plain(name);
        let Some(m) = std::fs::symlink_metadata(&path).ok().filter(is_right) else {
            return self.remove(name);
        };
        self.shared.lock().files.insert(name.into(), Announced { path, identity: identity(&m) });
        self.shared.news.notify_all();
    }

    pub fn remove(&self, name: &str) {
        self.shared.lock().files.remove(name);
    }

    pub fn playlist(&self, name: &str, text: Vec<u8>, progress: Progress, hint: Option<String>) {
        self.shared.lock().playlists.insert(name.into(), Playlist { text, progress, hint });
        self.shared.news.notify_all();
    }
}

impl Drop for FileServer {
    /// Players that are still fetching get a moment for the rest.
    fn drop(&mut self) {
        let begin = Instant::now();
        let mut s = self.shared.lock();
        s.playlists.values_mut().for_each(|p| p.progress.ended = true);
        self.shared.news.notify_all();
        while s.connections > 0 && begin.elapsed() < Duration::from_secs(5) {
            let quiet = s.asked.is_none_or(|t| t.elapsed() > Duration::from_secs(1));
            if quiet && begin.elapsed() > Duration::from_secs(1) {
                break;
            }
            s = self.shared.wait(s, Instant::now() + Duration::from_millis(50)).0;
        }
        s.over = true;
        drop(s);
        self.shared.news.notify_all();
        // (the listener looks up when somebody calls)
        let mut to = self.address;
        if to.ip().is_unspecified() {
            to.set_ip(if to.is_ipv4() { Ipv4Addr::LOCALHOST.into() } else { Ipv6Addr::LOCALHOST.into() });
        }
        let _ = TcpStream::connect_timeout(&to, Duration::from_millis(200));
    }
}

/// Whom a connection counts for. None: this machine, if that is free.
fn payer(from: IpAddr, limits: &Limits) -> Option<IpAddr> {
    let from = from.to_canonical();
    if limits.is_this_machine_free && from.is_loopback() {
        return None;
    }
    Some(match from {
        IpAddr::V6(a) => Ipv6Addr::from_bits(a.to_bits() >> 64 << 64).into(),
        v4 => v4,
    })
}

/// A connection that is counted as long as it is there.
struct Place {
    shared: Arc<Shared>,
    payer: Option<IpAddr>,
}

impl Place {
    fn take(shared: &Arc<Shared>, from: IpAddr) -> Option<Place> {
        let payer = payer(from, &shared.limits);
        let mut s = shared.lock();
        let of_one = payer.map_or(0, |p| s.from.get(&p).copied().unwrap_or(0));
        if s.connections >= shared.limits.connections || of_one >= shared.limits.of_one {
            return None;
        }
        s.connections += 1;
        if let Some(p) = payer {
            s.from.insert(p, of_one + 1);
        }
        Some(Place { shared: shared.clone(), payer })
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let mut s = self.shared.lock();
        s.connections -= 1;
        let Some(p) = self.payer else { return };
        match s.from.get_mut(&p) {
            Some(n) if *n > 1 => *n -= 1,
            _ => drop(s.from.remove(&p)),
        }
    }
}

fn accept(listener: TcpListener, shared: Arc<Shared>) {
    loop {
        let c = listener.accept();
        if shared.lock().over {
            return;
        }
        let Ok((c, from)) = c else {
            // (too many open files: that passes)
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        let Some(place) = Place::take(&shared, from.ip()) else {
            // (without waiting for anything: it fits, or it does not matter)
            let _ = c.set_nonblocking(true);
            let _ = (&c).write(
                b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            continue;
        };
        let run = move || {
            let _ = connection(&c, &place.shared);
        };
        // (if there is no thread for it, connection and place are dropped)
        let _ = std::thread::Builder::new().stack_size(128 << 10).spawn(run);
    }
}

fn connection(c: &TcpStream, shared: &Shared) -> io::Result<()> {
    c.set_nodelay(true)?;
    let limits = &shared.limits;
    let mut incoming = Incoming::default();
    loop {
        let asked = incoming.next(&mut &*c, limits.idle, limits.request).and_then(|head| request::parse(&head));
        let r = match asked {
            Ok(r) => Ok(r),
            Err(None) => return Ok(()),
            Err(Some(status)) => Err(status),
        };
        shared.lock().asked = Some(Instant::now());
        // (after what we did not understand it is not clear where the next one begins)
        let stay = r.as_ref().is_ok_and(|r| r.stay);
        let is_head = r.as_ref().is_ok_and(|r| r.method == Method::Head);
        let mut answer = match r {
            Ok(Request { method: Method::Options, .. }) => Answer::status("204 No Content"),
            Ok(Request { wanted: Ok(w), range, .. }) => find(&w, range.as_deref(), shared),
            Ok(Request { wanted: Err(status), .. }) | Err(status) => Answer::status(status),
        };
        let mut text = format!(
            "HTTP/1.1 {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccept-Ranges: bytes\r\n\
             X-Content-Type-Options: nosniff\r\n{}",
            answer.status, answer.headers
        );
        if answer.status.starts_with("405") {
            text += "Allow: GET, HEAD, OPTIONS\r\n";
        }
        if !answer.status.starts_with("204") {
            text += &format!("Content-Length: {}\r\n", answer.length);
        }
        text += if stay { "\r\n" } else { "Connection: close\r\n\r\n" };
        if is_head {
            (answer.body, answer.length) = (Box::new(io::empty()), 0);
        }
        let end = Instant::now() + limits.idle + Duration::from_secs(answer.length / limits.slowest);
        send(c, text.as_bytes(), end, limits.idle)?;
        let mut data = vec![0; answer.length.min(64 << 10) as usize];
        let mut left = answer.length;
        while left > 0 {
            let most = left.min(data.len() as u64) as usize;
            match answer.body.read(&mut data[..most])? {
                // (the file has become shorter)
                0 => return Ok(()),
                n => {
                    send(c, &data[..n], end, limits.idle)?;
                    left -= n as u64;
                }
            }
        }
        if !stay {
            return part(c);
        }
    }
}

/// All of `data`, until `end`, and never waiting longer than `idle` for a piece of it to be taken.
fn send(mut c: &TcpStream, mut data: &[u8], end: Instant, idle: Duration) -> io::Result<()> {
    while !data.is_empty() {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(ErrorKind::TimedOut.into());
        }
        c.set_write_timeout(Some(left.min(idle).max(Duration::from_millis(1))))?;
        match c.write(data) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => data = &data[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The last answer is out. What is still coming in would make the system throw it away at the other
/// end, so take a little of that.
fn part(mut c: &TcpStream) -> io::Result<()> {
    c.shutdown(Shutdown::Write)?;
    c.set_read_timeout(Some(Duration::from_millis(200)))?;
    let (end, mut data) = (Instant::now() + Duration::from_secs(1), [0; 4096]);
    while Instant::now() < end && c.read(&mut data)? > 0 {}
    Ok(())
}

struct Answer {
    status: &'static str,
    headers: String,
    length: u64,
    body: Box<dyn Read>,
}

impl Answer {
    fn status(status: &'static str) -> Answer {
        Answer { status, headers: String::new(), length: 0, body: Box::new(io::empty()) }
    }

    fn playlist(text: Vec<u8>) -> Answer {
        let headers = "Content-Type: application/vnd.apple.mpegurl\r\nCache-Control: no-cache\r\n".into();
        Answer { status: "200 OK", headers, length: text.len() as u64, body: Box::new(io::Cursor::new(text)) }
    }

    fn file(file: &Announced, range: Option<&str>) -> io::Result<Answer> {
        let mut f = file.open()?;
        let size = f.metadata()?.len();
        let kind = match file.path.extension().and_then(|e| e.to_str()).unwrap_or("") {
            "m3u8" => {
                let mut text = Vec::new();
                f.read_to_end(&mut text)?;
                return Ok(Answer::playlist(text));
            }
            "ts" => "video/mp2t",
            "vtt" => "text/vtt",
            "m4a" => "audio/mp4",
            "aac" => "audio/aac",
            "m4s" | "mp4" | "m4v" | "cmfv" | "cmfa" => "video/mp4",
            _ => "application/octet-stream",
        };
        let headers = format!("Content-Type: {kind}\r\nCache-Control: max-age=60\r\n");
        let Some((from, to)) = range.and_then(|r| request::parse_range(r, size)) else {
            return Ok(Answer { status: "200 OK", headers, length: size, body: Box::new(f) });
        };
        if from > to {
            let headers = format!("Content-Range: bytes */{size}\r\n");
            return Ok(Answer { headers, ..Answer::status("416 Range Not Satisfiable") });
        }
        f.seek(SeekFrom::Start(from))?;
        let length = to - from + 1;
        let headers = format!("{headers}Content-Range: bytes {from}-{to}/{size}\r\n");
        Ok(Answer { status: "206 Partial Content", headers, length, body: Box::new(f) })
    }
}

fn find(wanted: &Wanted, range: Option<&str>, shared: &Shared) -> Answer {
    let Wanted { name, segment, part } = wanted;
    let (segment, part) = (*segment, *part);
    let mut s = shared.lock();
    let begin = Instant::now();
    if let Some(p) = s.playlists.get(name) {
        // (what lies further ahead than the next segment nobody can know of)
        if segment.is_some_and(|n| n > p.progress.segment.saturating_add(1)) && !p.progress.ended {
            return Answer::status("400 Bad Request");
        }
        // three times the longest segment, says the specification
        let end = begin + shared.limits.held.min(Duration::from_secs(p.progress.target.clamp(1, 3600) * 3));
        loop {
            let Some(p) = s.playlists.get(name) else { return Answer::status(NOT_FOUND) };
            let now = p.progress;
            let there = |n: u64| n < now.segment || n == now.segment && part.is_some_and(|k| k < now.parts);
            if now.ended || segment.is_none_or(there) {
                let mut text = p.text.clone();
                if !now.ended {
                    text.extend_from_slice(reports(&s, name).as_bytes());
                }
                return Answer::playlist(text);
            }
            let more;
            (s, more) = shared.wait(s, end);
            if !more {
                return Answer::status("503 Service Unavailable");
            }
        }
    }
    let end = begin + shared.limits.held;
    loop {
        if let Some(file) = s.files.get(name).cloned() {
            drop(s);
            let answer = Answer::file(&file, range).or_else(|_| {
                // (a file that takes the place of another is announced a moment later)
                std::thread::sleep(Duration::from_millis(50));
                let again = shared.lock().files.get(name).cloned();
                Answer::file(&again.ok_or(ErrorKind::NotFound)?, range)
            });
            return answer.unwrap_or_else(|_| Answer::status(NOT_FOUND));
        }
        let hinted = !s.over && s.playlists.values().any(|p| !p.progress.ended && p.hint.as_ref() == Some(name));
        let more;
        (s, more) = if hinted { shared.wait(s, end) } else { (s, false) };
        if !more {
            return Answer::status(NOT_FOUND);
        }
    }
}

/// How far the other playlists are, so that a player can change to one without asking first.
fn reports(s: &State, name: &str) -> String {
    let mut v: Vec<_> = s.playlists.iter().filter(|p| p.0 != name).collect();
    v.sort_by_key(|p| p.0);
    let mut text = String::new();
    for (other, p) in v {
        let Progress { segment, parts, .. } = p.progress;
        let uri: String = other
            .bytes()
            .map(|b| match b {
                b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z' | b'-' | b'_' | b'.' | b'~' | b'/' => (b as char).to_string(),
                b => format!("%{b:02X}"),
            })
            .collect();
        match (segment, parts) {
            (0, 0) => {}
            (n, 0) => text += &format!("#EXT-X-RENDITION-REPORT:URI=\"/{uri}\",LAST-MSN={}\n", n - 1),
            (n, k) => text += &format!("#EXT-X-RENDITION-REPORT:URI=\"/{uri}\",LAST-MSN={n},LAST-PART={}\n", k - 1),
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};

    fn ask(c: &mut BufReader<TcpStream>, line: &str) -> (String, Vec<u8>) {
        c.get_mut().write_all(format!("{line}\r\n\r\n").as_bytes()).unwrap();
        let (mut head, mut length) = (String::new(), 0);
        loop {
            let n = head.len();
            assert!(c.read_line(&mut head).unwrap() > 0, "{line}: {head}");
            if let Some(v) = head[n..].strip_prefix("Content-Length: ") {
                length = v.trim().parse().unwrap();
            }
            if &head[n..] == "\r\n" {
                break;
            }
        }
        let mut body = vec![0; if line.starts_with("HEAD") { 0 } else { length }];
        c.read_exact(&mut body).unwrap();
        (head, body)
    }

    #[test]
    fn waits_for_what_comes() {
        let server = FileServer::new("127.0.0.1:0").unwrap();
        let path = std::env::temp_dir().join(format!("fffmpeg-serve-{}.m4s", std::process::id()));
        std::fs::write(&path, b"0123456789").unwrap();
        let progress = |segment, parts| Progress { segment, parts, target: 2, ended: false };
        server.put("a b.m4s", path.clone());
        server.playlist("l.m3u8", b"one\n".into(), progress(4, 1), Some("next.m4s".into()));
        server.playlist("v/m.m3u8", b"other\n".into(), progress(4, 0), None);
        let port = server.address().port();
        let connect = move || BufReader::new(TcpStream::connect(("127.0.0.1", port)).unwrap());
        let mut c = connect();
        let mut get = |what: &str| ask(&mut c, &format!("GET {what} HTTP/1.1"));

        assert_eq!(get("/a%20b.m4s").1, b"0123456789");
        let (head, body) = get("/a%20b.m4s HTTP/1.1\r\nRange: bytes=2-4\r\nX: ");
        assert!(head.starts_with("HTTP/1.1 206") && head.contains("bytes 2-4/10") && body == b"234", "{head}");
        assert!(get("/a%20b.m4s HTTP/1.1\r\nRange: bytes=10-\r\nX: ").0.starts_with("HTTP/1.1 416"));
        for no in ["/Cargo.toml", "/../Cargo.toml", "/%2e%2e/Cargo.toml", "//etc/passwd", "/"] {
            assert!(get(no).0.starts_with("HTTP/1.1 404"), "{no}");
        }
        // what is there comes at once, with how far the other one is
        let one = b"one\n#EXT-X-RENDITION-REPORT:URI=\"/v/m.m3u8\",LAST-MSN=3\n";
        for q in ["", "?_HLS_msn=3", "?_HLS_msn=4&_HLS_part=0", "?_HLS_msn=2&_HLS_part=9"] {
            assert_eq!(get(&format!("/l.m3u8{q}")).1, one, "{q}");
        }
        for q in ["?_HLS_part=1", "?_HLS_msn=6", "?_HLS_msn=x"] {
            assert!(get(&format!("/l.m3u8{q}")).0.starts_with("HTTP/1.1 400"), "{q}");
        }
        assert!(ask(&mut connect(), "POST /l.m3u8 HTTP/1.1").0.starts_with("HTTP/1.1 405"));

        let later = |line: &'static str| {
            std::thread::spawn(move || {
                let begin = Instant::now();
                let r = ask(&mut connect(), line);
                (r.0, r.1, begin.elapsed())
            })
        };
        let list = later("GET /l.m3u8?_HLS_msn=4&_HLS_part=1 HTTP/1.1");
        let part = later("GET /next.m4s HTTP/1.1");
        std::thread::sleep(Duration::from_millis(300));
        assert!(!list.is_finished() && !part.is_finished());
        server.put("next.m4s", path.clone());
        server.playlist("l.m3u8", b"two\n".into(), progress(4, 2), Some("never.m4s".into()));
        let (_, body, took) = list.join().unwrap();
        assert!(body.starts_with(b"two\n") && took >= Duration::from_millis(250));
        assert_eq!(part.join().unwrap().1, b"0123456789");

        // a part that does not come after all, and one behind the end of its segment
        let (never, behind) = (later("GET /never.m4s HTTP/1.1"), later("GET /l.m3u8?_HLS_msn=4&_HLS_part=7 HTTP/1.1"));
        std::thread::sleep(Duration::from_millis(100));
        server.playlist("l.m3u8", b"three\n".into(), progress(5, 0), None);
        assert!(never.join().unwrap().0.starts_with("HTTP/1.1 404"));
        assert!(behind.join().unwrap().1.starts_with(b"three\n"));
        server.remove("next.m4s");
        assert!(ask(&mut connect(), "HEAD /next.m4s HTTP/1.1").0.starts_with("HTTP/1.1 404"));

        // the end answers those who wait
        let last = later("GET /l.m3u8?_HLS_msn=6 HTTP/1.1");
        std::thread::sleep(Duration::from_millis(100));
        drop(server);
        assert_eq!(last.join().unwrap().1, b"three\n");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn addresses() {
        for a in [":0", "localhost:0", "[::1]:0"] {
            // (not every machine has IPv6)
            let Ok(s) = FileServer::new(a) else { continue };
            let port = s.address().port();
            assert!(port > 0 && s.address().ip().is_loopback());
            drop(s);
            std::thread::sleep(Duration::from_millis(200));
            assert!(TcpListener::bind(("127.0.0.1", port)).is_ok(), "{a}");
        }
        assert!(FileServer::new("8080").err().unwrap().to_string().contains("cannot serve at '8080'"));
    }

    fn get(port: u16, target: &str) -> (String, Vec<u8>) {
        ask(&mut BufReader::new(TcpStream::connect(("127.0.0.1", port)).unwrap()), &format!("GET {target} HTTP/1.1"))
    }

    /// Only the files that were announced, as they were then.
    #[test]
    fn nothing_else() {
        let dir = std::env::temp_dir().join(format!("fffmpeg-serve-else-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("out/v")).unwrap();
        let out = dir.join("out");
        for (name, data) in
            [("secret", "secret"), ("out/a.ts", "aaaa"), ("out/other.ts", "other"), ("out/v/b.ts", "bbbb")]
        {
            std::fs::write(dir.join(name), data).unwrap();
        }
        let server = FileServer::new("127.0.0.1:0").unwrap();
        let port = server.address().port();
        server.put("a.ts", out.join("a.ts"));
        server.put("v/b.ts", out.join("v/b.ts"));
        // (names that lead out are not taken, wherever they come from, and neither are directories)
        server.put("../secret", dir.join("secret"));
        server.put("v", out.join("v"));
        assert_eq!(get(port, "/a.ts").1, b"aaaa");
        assert_eq!(get(port, "/v/b.ts").1, b"bbbb");
        let absolute = dir.join("secret").to_str().unwrap().replace('\\', "/");
        for no in [
            "/",
            "/v",
            "/v/",
            "/other.ts",
            "/A.TS",
            "/../secret",
            "/%2e%2e/secret",
            "/..%2fsecret",
            "/v/../a.ts",
            "/v/%2e%2e/a.ts",
            "/a.ts%00",
            "/a.ts%00.m3u8",
            "/..%5csecret",
            "/..\\secret",
            "/a.ts/",
            "//a.ts",
            "/./a.ts",
            "/a.ts.tmp",
            &format!("/{absolute}"),
            &absolute,
            "/~",
            "/proc/self/environ",
            "/%252e%252e/secret",
        ] {
            let (head, body) = get(port, no);
            assert!(head.starts_with("HTTP/1.1 404") && body.is_empty(), "{no}: {head}");
        }
        // another file under the name: not before it is announced
        std::fs::write(out.join("new"), "new").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let is_404 = |name: &str| get(port, name).0.starts_with("HTTP/1.1 404");
            std::fs::rename(out.join("new"), out.join("a.ts")).unwrap();
            assert!(is_404("/a.ts"));
            server.put("a.ts", out.join("a.ts"));
            assert_eq!(get(port, "/a.ts").1, b"new");
            // a link in its place, one that was there from the beginning, and one on the way
            std::fs::remove_file(out.join("a.ts")).unwrap();
            symlink(dir.join("secret"), out.join("a.ts")).unwrap();
            assert!(is_404("/a.ts"));
            server.put("a.ts", out.join("a.ts"));
            assert!(is_404("/a.ts"));
            std::fs::create_dir(dir.join("w")).unwrap();
            std::fs::write(dir.join("w/b.ts"), "secret").unwrap();
            std::fs::rename(out.join("v"), out.join("old")).unwrap();
            symlink(dir.join("w"), out.join("v")).unwrap();
            assert!(is_404("/v/b.ts"));
        }
        drop(server);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Those who come slowly, or with many connections, or take nothing.
    #[test]
    fn limits() {
        let ms = Duration::from_millis;
        let limits = Limits {
            connections: 6,
            of_one: 3,
            is_this_machine_free: false,
            idle: ms(1500),
            request: ms(600),
            held: ms(500),
            slowest: 1 << 40,
        };
        let path = std::env::temp_dir().join(format!("fffmpeg-serve-limits-{}.ts", std::process::id()));
        std::fs::write(&path, vec![7; 32 << 20]).unwrap();
        let server = FileServer::with("127.0.0.1:0", limits).unwrap();
        server.put("a.ts", path.clone());
        server.playlist(
            "l.m3u8",
            b"l\n".into(),
            Progress { segment: 1, parts: 0, target: 999, ended: false },
            Some("n.ts".into()),
        );
        let port = server.address().port();
        let connect = || TcpStream::connect(("127.0.0.1", port)).unwrap();
        let connections = || server.shared.lock().connections;
        let all_gone = || {
            let begin = Instant::now();
            while connections() > 0 {
                assert!(begin.elapsed() < Duration::from_secs(10));
                std::thread::sleep(ms(10));
            }
            assert!(server.shared.lock().from.is_empty());
        };
        let rest = |mut c: TcpStream| {
            let mut b = Vec::new();
            let _ = c.read_to_end(&mut b);
            String::from_utf8_lossy(&b).into_owned()
        };
        // a byte at a time: the time counts from the first
        let begin = Instant::now();
        let mut slow = connect();
        for b in b"GET /l.m3u8 HTTP/1.1\r\nA: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" {
            if slow.write_all(&[*b]).is_err() || begin.elapsed() > ms(900) {
                break;
            }
            std::thread::sleep(ms(25));
        }
        // (its answer may be lost, as it goes on sending)
        let text = rest(slow);
        assert!(text.is_empty() || text.starts_with("HTTP/1.1 408"), "{text}");
        // nothing at all
        assert_eq!(rest(connect()), "");
        // what does not come is not waited for longer than told
        for (what, status) in [("/l.m3u8?_HLS_msn=2", "503"), ("/n.ts", "404")] {
            let begin = Instant::now();
            assert!(get(port, what).0.contains(status), "{what}");
            assert!((ms(450)..Duration::from_secs(5)).contains(&begin.elapsed()));
        }
        // asks for much, and takes nothing
        let mut deaf = connect();
        deaf.write_all(b"GET /a.ts HTTP/1.1\r\n\r\n").unwrap();
        all_gone();
        // three from an address, and then more again
        let held: Vec<TcpStream> = (0..3).map(|_| connect()).collect();
        while connections() < 3 {
            std::thread::sleep(ms(5));
        }
        let more = rest(connect());
        assert!(more.is_empty() || more.starts_with("HTTP/1.1 503"), "{more}");
        assert_eq!(connections(), 3);
        drop((held, deaf));
        all_gone();
        assert_eq!(get(port, "/l.m3u8").1, b"l\n");
        // too long, and methods that change something
        for (what, status) in [
            (format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(5000)), "414"),
            (format!("GET /a HTTP/1.1\r\nA: {}\r\n\r\n", "a".repeat(20_000)), "431"),
            ("GET /../a HTTP/1.1\r\nContent-Length: 4\r\n\r\nabcd".into(), "404"),
            ("PUT /a.ts HTTP/1.1\r\nContent-Length: 4\r\n\r\nabcd".into(), "405"),
            ("DELETE /a.ts HTTP/1.1\r\n\r\n".into(), "405"),
            ("\x16\x03\x01\r\n\r\n".into(), "400"),
        ] {
            all_gone();
            let mut c = connect();
            c.write_all(what.as_bytes()).unwrap();
            let text = rest(c);
            assert!(text.starts_with(&format!("HTTP/1.1 {status}")) && text.contains("Connection: close"), "{text}");
        }
        drop(server);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn payers() {
        let is = |a: &str| payer(a.parse().unwrap(), &LIMITS).map(|p| p.to_string());
        assert_eq!((is("127.0.0.1"), is("::1"), is("::ffff:127.0.0.1")), (None, None, None));
        assert_eq!(is("::ffff:192.0.2.1").as_deref(), Some("192.0.2.1"));
        assert_eq!(is("2001:db8:1:2:3:4:5:6"), is("2001:db8:1:2::9"));
        assert_ne!(is("2001:db8:1:2::9"), is("2001:db8:1:3::9"));
    }
}
