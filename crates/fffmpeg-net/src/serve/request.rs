//! What a stranger sends to `-hls_serve`: read with limits on size and time, and taken apart without
//! trusting any number or name in it.
use std::io::{self, ErrorKind, Read};
use std::time::{Duration, Instant};

/// The first line, all headers together, and how many of them.
pub(super) const LINE: usize = 4 << 10;
pub(super) const HEAD: usize = 16 << 10;
const HEADERS: usize = 64;

#[derive(Debug, PartialEq)]
pub(super) enum Method {
    Get,
    Head,
    Options,
}

#[derive(Debug, PartialEq)]
pub(super) struct Request {
    pub method: Method,
    /// What it is about, or the status that says what is wrong with that.
    pub wanted: Result<Wanted, &'static str>,
    pub range: Option<String>,
    /// Whether the connection can go on after this.
    pub stay: bool,
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct Wanted {
    /// Without the first `/`, decoded, and never a way out of a directory.
    pub name: String,
    /// `_HLS_msn` and `_HLS_part`.
    pub segment: Option<u64>,
    pub part: Option<u64>,
}

/// Why there is no request: the status to answer with, if any.
pub(super) type Refused = Option<&'static str>;

const BAD: Refused = Some("400 Bad Request");
pub(super) const NOT_FOUND: &str = "404 Not Found";

/// The requests of one connection, as they come in.
#[derive(Default)]
pub(super) struct Incoming {
    data: Vec<u8>,
}

/// A connection whose reads can be given a time.
pub(super) trait Timed: Read {
    fn wait_at_most(&mut self, t: Duration) -> io::Result<()>;
}

impl Timed for &std::net::TcpStream {
    fn wait_at_most(&mut self, t: Duration) -> io::Result<()> {
        // (zero would be for ever)
        self.set_read_timeout(Some(t.max(Duration::from_millis(1))))
    }
}

impl Incoming {
    /// The next request up to its empty line. It has to begin within `idle`, and then be complete
    /// within `whole`, however it is cut into pieces.
    pub fn next(&mut self, from: &mut impl Timed, idle: Duration, whole: Duration) -> Result<Vec<u8>, Refused> {
        let mut end = Instant::now() + if self.data.is_empty() { idle } else { whole };
        let (mut has_begun, mut seen) = (!self.data.is_empty(), 0);
        let mut piece = [0; 2048];
        loop {
            // (empty lines before a request are to be ignored, RFC 9112, 2.2)
            if seen == 0 {
                let n = self.data.iter().take_while(|b| matches!(b, b'\r' | b'\n')).count();
                self.data.drain(..n);
            }
            while let Some(n) = self.data[seen..].iter().position(|b| *b == b'\n') {
                let line = &self.data[seen..seen + n];
                let first = seen == 0;
                seen += n + 1;
                if first && n > LINE {
                    return Err(Some("414 URI Too Long"));
                }
                if seen > HEAD {
                    break;
                }
                if matches!(line, b"" | b"\r") {
                    let rest = self.data.split_off(seen);
                    return Ok(std::mem::replace(&mut self.data, rest));
                }
            }
            if seen == 0 && self.data.len() > LINE {
                return Err(Some("414 URI Too Long"));
            }
            if self.data.len() > HEAD {
                return Err(Some("431 Request Header Fields Too Large"));
            }
            let left = end.saturating_duration_since(Instant::now());
            let late = if has_begun { Some("408 Request Timeout") } else { None };
            if left.is_zero() {
                return Err(late);
            }
            from.wait_at_most(left).map_err(|_| None)?;
            match from.read(&mut piece) {
                Ok(0) => return Err(None),
                Ok(n) => {
                    self.data.extend_from_slice(&piece[..n]);
                    if !has_begun {
                        has_begun = true;
                        end = Instant::now() + whole;
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => return Err(late),
                Err(_) => return Err(None),
            }
        }
    }
}

/// Take a request apart that ends with its empty line.
pub(super) fn parse(head: &[u8]) -> Result<Request, Refused> {
    let head = std::str::from_utf8(head).map_err(|_| BAD)?;
    if head.bytes().any(|b| b < 0x20 && !matches!(b, b'\r' | b'\n' | b'\t') || b == 0x7f) {
        return Err(BAD);
    }
    let mut lines = head.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l));
    let first = lines.next().unwrap_or("");
    let mut words = first.split(' ');
    let (Some(method), Some(target), Some(version), None) = (words.next(), words.next(), words.next(), words.next())
    else {
        return Err(BAD);
    };
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return Err(if version.starts_with("HTTP/") { Some("505 HTTP Version Not Supported") } else { BAD });
    }
    let (mut stay, mut range, mut count) = (version == "HTTP/1.1", None, 0);
    for l in lines.take_while(|l| !l.is_empty()) {
        count += 1;
        if count > HEADERS {
            return Err(Some("431 Request Header Fields Too Large"));
        }
        let (name, value) = l.split_once(':').ok_or(BAD)?;
        let value = value.trim_matches([' ', '\t']);
        // (a line that goes on, or a name with blanks: two servers could read that in two ways)
        if name.is_empty() || name.contains([' ', '\t']) || l.contains('\r') {
            return Err(BAD);
        }
        match name.to_ascii_lowercase().as_str() {
            "connection" => stay &= !value.split(',').any(|v| v.trim().eq_ignore_ascii_case("close")),
            // nothing that has a body is wanted here, and one would be taken for the next request
            "content-length" => stay &= value == "0",
            "transfer-encoding" | "upgrade" => stay = false,
            "range" => range = Some(value.to_string()),
            _ => {}
        }
    }
    let method = match method {
        "GET" => Method::Get,
        "HEAD" => Method::Head,
        "OPTIONS" => Method::Options,
        _ => return Err(Some("405 Method Not Allowed")),
    };
    let wanted = if method == Method::Options { Ok(Wanted::default()) } else { wanted(target) };
    Ok(Request { method, wanted, range, stay })
}

fn wanted(target: &str) -> Result<Wanted, &'static str> {
    const BAD: &str = "400 Bad Request";
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let name = path.strip_prefix('/').and_then(decoded).filter(|n| is_plain(n)).ok_or(NOT_FOUND)?;
    let mut w = Wanted { name, segment: None, part: None };
    for (key, value) in query.split('&').filter_map(|q| q.split_once('=')) {
        let to = match key {
            "_HLS_msn" => &mut w.segment,
            "_HLS_part" => &mut w.part,
            _ => continue,
        };
        *to = Some(digits(value).ok_or(BAD)?);
    }
    if w.part.is_some() && w.segment.is_none() {
        return Err(BAD);
    }
    Ok(w)
}

/// Whether this can be the name of a file below the playlist's directory: nothing that some system
/// would take for another place.
pub(super) fn is_plain(name: &str) -> bool {
    !name.contains(|c: char| c == '\\' || c.is_control())
        && name.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

/// `%20` and the like, once. None: not UTF-8, or a `%` with something else behind it.
fn decoded(text: &str) -> Option<String> {
    let mut out = Vec::with_capacity(text.len());
    let mut bytes = text.bytes();
    let hex = |b: &mut std::str::Bytes| b.next().and_then(|d| (d as char).to_digit(16));
    while let Some(b) = bytes.next() {
        out.push(if b == b'%' { (hex(&mut bytes)? * 16 + hex(&mut bytes)?) as u8 } else { b });
    }
    String::from_utf8(out).ok()
}

/// A number of nothing but digits; what is too large for us is as large as we can say.
fn digits(text: &str) -> Option<u64> {
    let is_number = !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    is_number.then(|| text.parse().unwrap_or(u64::MAX))
}

/// First and last byte; the first behind the last if there is nothing of it. None: to be ignored
/// (also several ranges at once: the whole file is a right answer to that).
pub(super) fn parse_range(r: &str, size: u64) -> Option<(u64, u64)> {
    let (a, b) = r.strip_prefix("bytes=")?.split_once('-')?;
    if a.is_empty() {
        let n = digits(b)?;
        return Some(if n == 0 || size == 0 { (1, 0) } else { (size.saturating_sub(n), size - 1) });
    }
    let from = digits(a)?;
    let to = if b.is_empty() { u64::MAX } else { digits(b).filter(|to| *to >= from)? };
    Some(if from >= size { (1, 0) } else { (from, to.min(size - 1)) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(line: &str) -> Refused {
        parse(format!("{line}\r\n\r\n").as_bytes()).err().unwrap_or_else(|| panic!("{line}"))
    }

    #[test]
    fn names() {
        let ask = |target: &str| parse(format!("GET {target} HTTP/1.1\r\n\r\n").as_bytes()).unwrap().wanted;
        let name = |target: &str| ask(target).map(|w| w.name);
        assert_eq!(name("/a%20b/c%2ets?x=1").unwrap(), "a b/c.ts");
        // (decoded once)
        assert_eq!(name("/%252e%252e").unwrap(), "%2e%2e");
        for no in [
            "/",
            "//",
            "//etc/passwd",
            "/../a",
            "/a/../b",
            "/%2e%2e/a",
            "/%2E%2E%2Fa",
            "/..%2fa",
            "/a/%2e%2e",
            "/./a",
            "/a//b",
            "/a/",
            "/a%00.ts",
            "/%00",
            "/..%5ca",
            "/a\\b",
            "/C:%5Ca",
            "/a%0d%0ab",
            "/%ff",
            "/%",
            "/%4",
            "/%+f",
            "/%zz",
            "a.ts",
            "http://h/a.ts",
            "*",
            "",
        ] {
            assert_eq!(name(no), Err(NOT_FOUND), "{no}");
        }
        for (query, is) in
            [("_HLS_msn=7&_HLS_part=2", (Some(7), Some(2))), ("_HLS_msn=99999999999999999999", (Some(u64::MAX), None))]
        {
            let r = ask(&format!("/l?{query}")).unwrap();
            assert_eq!((r.segment, r.part), is);
        }
        for q in ["_HLS_part=1", "_HLS_msn=", "_HLS_msn=-1", "_HLS_msn=+1", "_HLS_msn=1x"] {
            assert_eq!(ask(&format!("/l?{q}")), Err("400 Bad Request"), "{q}");
        }
    }

    #[test]
    fn refused() {
        for bad in [
            "",
            "GET",
            "GET /a",
            "GET  /a HTTP/1.1",
            "GET /a HTTP/1.1 x",
            "GET /a b HTTP/1.1",
            "GET /a FTP/1.1",
            "GET /a HTTP/1.1\r\nno colon",
            "GET /a HTTP/1.1\r\nA : b",
            "GET /a HTTP/1.1\r\nA: b\r\n more",
            "GET /a HTTP/1.1\r\n: b",
            "GET /a\0 HTTP/1.1",
            "GET /a HTTP/1.1\r\nA: b\rc: d",
        ] {
            assert_eq!(status(bad), BAD, "{bad:?}");
        }
        for m in ["POST", "PUT", "DELETE", "TRACE", "CONNECT", "PATCH", "PROPFIND", "get"] {
            assert_eq!(status(&format!("{m} /a HTTP/1.1")), Some("405 Method Not Allowed"));
        }
        assert_eq!(status("GET /a HTTP/2.0"), Some("505 HTTP Version Not Supported"));
        let many = |n| format!("GET /a HTTP/1.1{}", "\r\nA: b".repeat(n));
        assert!(parse(format!("{}\r\n\r\n", many(HEADERS)).as_bytes()).is_ok());
        assert_eq!(status(&many(HEADERS + 1)), Some("431 Request Header Fields Too Large"));
        for close in ["Connection: x, Close", "Content-Length: 5", "Transfer-Encoding: chunked"] {
            assert!(!parse(format!("GET /a HTTP/1.1\r\n{close}\r\n\r\n").as_bytes()).unwrap().stay, "{close}");
        }
    }

    #[test]
    fn ranges() {
        for (r, is) in [
            ("bytes=0-", Some((0, 9))),
            ("bytes=3-100", Some((3, 9))),
            ("bytes=3-99999999999999999999999", Some((3, 9))),
            ("bytes=99999999999999999999999-", Some((1, 0))),
            ("bytes=-4", Some((6, 9))),
            ("bytes=-99999999999999999999999", Some((0, 9))),
            ("bytes=-0", Some((1, 0))),
            ("bytes=5-4", None),
            ("bytes=0-1,3-4", None),
            ("bytes=0-,0-,0-", None),
            ("bytes=+1-+3", None),
            ("bytes=--1", None),
            ("bytes=-", None),
            ("bytes=", None),
            ("lines=1-2", None),
        ] {
            assert_eq!(parse_range(r, 10), is, "{r}");
        }
        assert_eq!(parse_range("bytes=0-", 0), Some((1, 0)));
        assert_eq!(parse_range("bytes=-1", 0), Some((1, 0)));
        assert_eq!(parse_range("bytes=0-18446744073709551615", u64::MAX), Some((0, u64::MAX - 1)));
    }

    /// Gives out what it has in pieces of `step` bytes, and takes no longer than told.
    struct Pieces<'a>(&'a [u8], usize);

    impl Read for Pieces<'_> {
        fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
            let n = self.1.min(self.0.len()).min(to.len());
            to[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    impl Timed for Pieces<'_> {
        fn wait_at_most(&mut self, _: Duration) -> io::Result<()> {
            Ok(())
        }
    }

    const LONG: Duration = Duration::from_secs(60);

    #[test]
    fn heads() {
        let all = b"\r\n\r\nGET /a HTTP/1.1\r\nA: b\r\n\r\nGET /b HTTP/1.1\n\nGET /c";
        for step in [1, 2, 7, 4096] {
            let (mut from, mut q) = (Pieces(all, step), Incoming::default());
            assert_eq!(q.next(&mut from, LONG, LONG).unwrap(), b"GET /a HTTP/1.1\r\nA: b\r\n\r\n");
            assert_eq!(q.next(&mut from, LONG, LONG).unwrap(), b"GET /b HTTP/1.1\n\n");
            assert_eq!(q.next(&mut from, LONG, LONG), Err(None));
        }
        let asked = |data: &[u8]| Incoming::default().next(&mut Pieces(data, 1000), LONG, LONG);
        let line = |n: usize| [b"GET /".to_vec(), vec![b'a'; n], b" HTTP/1.1\r\n\r\n".to_vec()].concat();
        assert!(asked(&line(LINE - 100)).is_ok());
        assert_eq!(asked(&line(LINE)), Err(Some("414 URI Too Long")));
        assert_eq!(asked(&vec![b'x'; 1 << 20]), Err(Some("414 URI Too Long")));
        let large = [b"GET /a HTTP/1.1\r\nA: ".to_vec(), vec![b'a'; 1 << 20]].concat();
        assert_eq!(asked(&large), Err(Some("431 Request Header Fields Too Large")));
        let lines = [b"GET /a HTTP/1.1\r\n".to_vec(), b"A: b\r\n".repeat(1 << 16)].concat();
        assert_eq!(asked(&lines), Err(Some("431 Request Header Fields Too Large")));
    }

    /// Requests that are nearly right, by chance: no panic, no name that leads elsewhere, no range outside of
    /// the file, and never more memory for them than their own size.
    #[test]
    fn fuzz() {
        const WORDS: [&str; 46] = [
            "GET ",
            "HEAD ",
            "OPTIONS ",
            "POST ",
            "/",
            "..",
            "%2e",
            "%2E%2e",
            "%",
            "%00",
            "\0",
            "\\",
            "%5c",
            "a.ts",
            "l.m3u8",
            "?",
            "&",
            "=",
            "_HLS_msn=",
            "_HLS_part=",
            " HTTP/1.1",
            " HTTP/1.0",
            " HTTP/9",
            "\r\n",
            "\n",
            "\r",
            "\r\n\r\n",
            "Range: ",
            "bytes=",
            "-",
            ",",
            "0",
            "9",
            "18446744073709551615",
            "18446744073709551616",
            "-1",
            "+",
            "Content-Length: ",
            "Transfer-Encoding: chunked",
            "Connection: ",
            "close",
            ":",
            " ",
            "\t",
            "é",
            "http://h",
        ];
        let mut x = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = move |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        };
        let (mut good, mut ranged) = (0, 0);
        for round in 0..200_000 {
            let mut data = match round % 4 {
                0 => Vec::new(),
                1 => b"GET /".to_vec(),
                2 => b"GET /a.ts HTTP/1.1\r\nRange: bytes=".to_vec(),
                _ => b"GET /v/l.m3u8?_HLS_msn=3&_HLS_part=1 HTTP/1.1\r\nHost: a\r\nRange: bytes=0-5\r\n\r\n".to_vec(),
            };
            for _ in 0..random(12) {
                data.extend_from_slice(WORDS[random(WORDS.len())].as_bytes());
            }
            for _ in 0..random(4) {
                let at = random(data.len() + 1);
                match random(3) {
                    0 => data.insert(at, random(256) as u8),
                    1 if at < data.len() => data[at] = random(256) as u8,
                    _ => data.truncate(at.max(8)),
                }
            }
            if round % 3 > 0 {
                data.extend_from_slice(b"\r\n\r\n");
            }
            let (mut from, mut q) = (Pieces(&data, 1 + random(64)), Incoming::default());
            while let Ok(head) = q.next(&mut from, LONG, LONG) {
                assert!(head.len() <= data.len() && q.data.capacity() <= 2 * data.len() + 4096);
                let Ok(r) = parse(&head) else { continue };
                good += 1;
                if let Ok(w) = &r.wanted {
                    assert!(r.method == Method::Options || is_plain(&w.name), "{w:?}");
                    assert!(w.name.len() <= head.len());
                }
                let size = [0, 1, 10, u64::MAX][random(4)];
                if let Some((from, to)) = r.range.and_then(|r| parse_range(&r, size)) {
                    assert!((from, to) == (1, 0) || from <= to && to < size);
                    ranged += 1;
                }
            }
        }
        assert!(good > 20_000 && ranged > 5_000, "{good} {ranged}");
    }
}
