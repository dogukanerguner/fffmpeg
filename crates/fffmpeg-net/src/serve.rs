//! A small HTTP/1.1 server for the files of a live HLS output (`-hls_serve`). Low-Latency HLS needs one
//! that knows the playlists (RFC 8216bis, 6.2.5): a request for one that is not there yet is
//! answered when it is, and so is the one for the next part.
//!
//! It gives out what it was told of and nothing else: names are looked up in a list, never in a directory.
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// More connections than this are not taken.
const CONNECTIONS: usize = 1000;
/// How long a connection may do nothing, and how long nobody may take what is sent.
const IDLE: Duration = Duration::from_secs(30);
/// More than this is no request.
const HEAD: u64 = 16 << 10;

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

#[derive(Default)]
struct State {
    files: HashMap<String, PathBuf>,
    playlists: HashMap<String, Playlist>,
    connections: usize,
    asked: Option<Instant>,
    over: bool,
}

#[derive(Default)]
struct Shared {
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
    /// `address`: `host:port`, or `:port` for all IPv4 addresses of this machine.
    pub fn new(address: &str) -> io::Result<FileServer> {
        let context = |e: io::Error| io::Error::new(e.kind(), format!("cannot serve at '{address}': {e}"));
        // (IPv4: what listens at [::] takes both only on some systems, and can be asked for)
        let full = if address.starts_with(':') { format!("0.0.0.0{address}") } else { address.to_string() };
        let listener =
            full.to_socket_addrs().and_then(|a| TcpListener::bind(&a.collect::<Vec<_>>()[..])).map_err(context)?;
        let address = listener.local_addr()?;
        let shared = Arc::new(Shared::default());
        let s = shared.clone();
        std::thread::Builder::new().name("hls-serve".into()).spawn(move || accept(listener, s))?;
        Ok(FileServer { shared, address })
    }

    pub fn port(&self) -> u16 {
        self.address.port()
    }

    /// This file is complete.
    pub fn put(&self, name: &str, path: PathBuf) {
        self.shared.lock().files.insert(name.into(), path);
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

fn accept(listener: TcpListener, shared: Arc<Shared>) {
    for c in listener.incoming() {
        let mut s = shared.lock();
        if s.over {
            return;
        }
        let Ok(c) = c else {
            // (too many open files: that passes)
            drop(s);
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        if s.connections >= CONNECTIONS {
            continue;
        }
        s.connections += 1;
        drop(s);
        let mine = shared.clone();
        let run = move || {
            let _ = connection(c, &mine);
            mine.lock().connections -= 1;
        };
        if std::thread::Builder::new().stack_size(128 << 10).spawn(run).is_err() {
            shared.lock().connections -= 1;
        }
    }
}

fn connection(c: TcpStream, shared: &Shared) -> io::Result<()> {
    c.set_read_timeout(Some(IDLE))?;
    c.set_write_timeout(Some(IDLE))?;
    c.set_nodelay(true)?;
    let mut out = c.try_clone()?;
    let mut input = BufReader::new(c);
    loop {
        let mut head = Vec::new();
        let mut left = (&mut input).take(HEAD);
        loop {
            let n = head.len();
            if left.read_until(b'\n', &mut head)? == 0 {
                return Ok(());
            }
            if matches!(&head[n..], b"\r\n" | b"\n") {
                break;
            }
        }
        let head = String::from_utf8_lossy(&head).into_owned();
        let mut lines = head.lines();
        let mut first = lines.next().unwrap_or("").split(' ');
        let (method, target, version) =
            (first.next().unwrap_or(""), first.next().unwrap_or(""), first.next().unwrap_or(""));
        let headers: Vec<(&str, &str)> = lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k, v.trim())).collect();
        let header = |name: &str| headers.iter().find(|h| h.0.eq_ignore_ascii_case(name)).map(|h| h.1);
        // (nothing that has a body is wanted here, and one would be taken for the next request)
        let stay = version == "HTTP/1.1"
            && !header("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"))
            && header("content-length").is_none_or(|v| v == "0")
            && header("transfer-encoding").is_none();
        shared.lock().asked = Some(Instant::now());
        let mut answer = match method {
            "GET" | "HEAD" => find(target, header("range"), shared),
            "OPTIONS" => Answer::status("204 No Content"),
            _ => Answer::status("405 Method Not Allowed"),
        };
        let mut text = format!(
            "HTTP/1.1 {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccept-Ranges: bytes\r\n{}",
            answer.status, answer.headers
        );
        if !answer.status.starts_with("204") {
            text += &format!("Content-Length: {}\r\n", answer.length);
        }
        text += if stay { "\r\n" } else { "Connection: close\r\n\r\n" };
        out.write_all(text.as_bytes())?;
        if method != "HEAD" {
            io::copy(&mut answer.body, &mut out)?;
        }
        if !stay {
            return Ok(());
        }
    }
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

    fn file(path: &PathBuf, range: Option<&str>) -> io::Result<Answer> {
        let mut f = std::fs::File::open(path)?;
        let size = f.metadata()?.len();
        let kind = match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
            "m3u8" => return std::fs::read(path).map(Answer::playlist),
            "ts" => "video/mp2t",
            "vtt" => "text/vtt",
            "m4a" => "audio/mp4",
            "aac" => "audio/aac",
            "m4s" | "mp4" | "m4v" | "cmfv" | "cmfa" => "video/mp4",
            _ => "application/octet-stream",
        };
        let headers = format!("Content-Type: {kind}\r\nCache-Control: max-age=60\r\n");
        let Some((from, to)) = range.and_then(|r| parse_range(r, size)) else {
            return Ok(Answer { status: "200 OK", headers, length: size, body: Box::new(f) });
        };
        if from > to {
            let headers = format!("Content-Range: bytes */{size}\r\n");
            return Ok(Answer { headers, ..Answer::status("416 Range Not Satisfiable") });
        }
        f.seek(SeekFrom::Start(from))?;
        let length = to - from + 1;
        let headers = format!("{headers}Content-Range: bytes {from}-{to}/{size}\r\n");
        Ok(Answer { status: "206 Partial Content", headers, length, body: Box::new(f.take(length)) })
    }
}

/// First and last byte; the first behind the last if there is nothing of it. None: to be ignored.
fn parse_range(r: &str, size: u64) -> Option<(u64, u64)> {
    let (a, b) = r.strip_prefix("bytes=")?.split_once('-')?;
    if a.is_empty() {
        let n: u64 = b.parse().ok()?;
        return Some(if n == 0 || size == 0 { (1, 0) } else { (size.saturating_sub(n), size - 1) });
    }
    let from: u64 = a.parse().ok()?;
    let to = if b.is_empty() { u64::MAX } else { b.parse().ok().filter(|to| *to >= from)? };
    Some(if from >= size { (1, 0) } else { (from, to.min(size - 1)) })
}

fn find(target: &str, range: Option<&str>, shared: &Shared) -> Answer {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let name = crate::url::percent_decoded(path.trim_start_matches('/'));
    let number = |key: &str| {
        let v = query.split('&').filter_map(|q| q.split_once('=')).find(|q| q.0 == key)?.1;
        Some(v.parse::<u64>())
    };
    let (segment, part) = match (number("_HLS_msn").transpose(), number("_HLS_part").transpose()) {
        (Ok(None), Ok(Some(_))) | (Err(_), _) | (_, Err(_)) => return Answer::status("400 Bad Request"),
        (Ok(s), Ok(p)) => (s, p),
    };
    let mut s = shared.lock();
    if let Some(p) = s.playlists.get(&name) {
        // (what lies further ahead than the next segment nobody can know of)
        if segment.is_some_and(|n| n > p.progress.segment + 1) && !p.progress.ended {
            return Answer::status("400 Bad Request");
        }
        let end = Instant::now() + Duration::from_secs(3 * p.progress.target.max(1));
        loop {
            let Some(p) = s.playlists.get(&name) else { return Answer::status("404 Not Found") };
            let now = p.progress;
            let there = |n: u64| n < now.segment || n == now.segment && part.is_some_and(|k| k < now.parts);
            if now.ended || segment.is_none_or(there) {
                let mut text = p.text.clone();
                if !now.ended {
                    text.extend_from_slice(reports(&s, &name).as_bytes());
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
    let end = Instant::now() + IDLE;
    loop {
        if let Some(path) = s.files.get(&name).cloned() {
            drop(s);
            return Answer::file(&path, range).unwrap_or_else(|_| Answer::status("404 Not Found"));
        }
        let hinted = !s.over && s.playlists.values().any(|p| !p.progress.ended && p.hint.as_ref() == Some(&name));
        let more;
        (s, more) = if hinted { shared.wait(s, end) } else { (s, false) };
        if !more {
            return Answer::status("404 Not Found");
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

    fn ask(c: &mut BufReader<TcpStream>, line: &str) -> (String, Vec<u8>) {
        c.get_mut().write_all(format!("{line}\r\n\r\n").as_bytes()).unwrap();
        let (mut head, mut length) = (String::new(), 0);
        loop {
            let n = head.len();
            c.read_line(&mut head).unwrap();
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
        let port = server.port();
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
            let port = s.port();
            assert!(port > 0);
            drop(s);
            std::thread::sleep(Duration::from_millis(200));
            assert!(TcpListener::bind(("127.0.0.1", port)).is_ok(), "{a}");
        }
        assert!(FileServer::new("8080").err().unwrap().to_string().contains("cannot serve at '8080'"));
    }

    #[test]
    fn ranges() {
        assert_eq!(parse_range("bytes=0-", 10), Some((0, 9)));
        assert_eq!(parse_range("bytes=3-100", 10), Some((3, 9)));
        assert_eq!(parse_range("bytes=-4", 10), Some((6, 9)));
        assert_eq!(parse_range("bytes=-0", 10), Some((1, 0)));
        assert_eq!(parse_range("bytes=5-4", 10), None);
        assert_eq!(parse_range("bytes=0-1,3-4", 10), None);
        assert_eq!(parse_range("lines=1-2", 10), None);
        assert_eq!(parse_range("bytes=0-", 0), Some((1, 0)));
    }
}
