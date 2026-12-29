//! `icecast://[user:password@]host[:port]/mountpoint` output: a source for an Icecast server.
//!
//! | option | meaning |
//! |---|---|
//! | `content_type` | default: by the ending of the mountpoint, or `audio/mpeg` |
//! | `password` | instead of the one in the URL; the user is `source` unless the URL says otherwise |
//! | `ice_name`, `ice_description`, `ice_genre`, `ice_url`, `ice_public` | what the server tells listeners |
//! | `legacy_icecast` | 1: the method `SOURCE`, for servers before 2.4 |
//! | `tls` | 1: encrypted, with the options of `https://` |
//! | `timeout`, `rw_timeout`, `user_agent` | as for the other protocols |
use crate::link::{Link, LinkOptions};
use crate::log::{verbose, warning};
use fffmpeg_core::{redact, Error, Options, Output, Result};
use std::io::{self, Write};
use std::time::{Duration, Instant};

const ANSWER: Duration = Duration::from_secs(15);
/// Collected before it is sent, unless it takes longer than this.
const BLOCK: usize = 1400;
const LINGER: Duration = Duration::from_millis(100);

struct Target {
    host: String,
    port: Option<u16>,
    mount: String,
    user: String,
    password: String,
}

fn parse(url: &str) -> Result<Target> {
    let bad = |what: &str| Error::arg(format!("icecast: {what}"));
    let rest = url.split_once("://").map_or("", |(_, r)| r);
    let (authority, mount) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    if mount.len() < 2 {
        return Err(bad("No mountpoint (path) specified!"));
    }
    if mount.contains(|c: char| c.is_control() || c == ' ') {
        return Err(bad("the mountpoint contains characters that are not allowed"));
    }
    let (login, address) = authority.rsplit_once('@').unwrap_or(("", authority));
    let (user, password) = login.split_once(':').unwrap_or((login, ""));
    let (host, port) = match address.strip_prefix('[').and_then(|a| a.split_once(']')) {
        Some((h, p)) => (h, p.strip_prefix(':')),
        None => address.rsplit_once(':').map_or((address, None), |(h, p)| (h, Some(p))),
    };
    if host.is_empty() || host.contains(char::is_control) {
        return Err(bad("the URL names no host"));
    }
    let port =
        port.filter(|p| !p.is_empty()).map(|p| p.parse().map_err(|_| bad("invalid port in the URL"))).transpose()?;
    let user = crate::url::percent_decoded(user);
    Ok(Target {
        host: host.to_string(),
        port,
        mount: mount.to_string(),
        user: if user.is_empty() { "source".into() } else { user },
        password: crate::url::percent_decoded(password),
    })
}

fn type_of(mount: &str) -> Option<&'static str> {
    Some(match fffmpeg_core::registry::extension_of(mount).as_str() {
        "mp3" => "audio/mpeg",
        "ogg" | "oga" | "ogv" | "opus" | "spx" => "application/ogg",
        "aac" => "audio/aac",
        "webm" => "video/webm",
        "mka" | "mkv" => "video/x-matroska",
        "flac" => "audio/flac",
        _ => return None,
    })
}

fn flag(options: &Options, key: &str) -> bool {
    matches!(options.get(key), Some("1" | "true" | "yes" | "on"))
}

pub fn open_output(url: &str, options: &Options) -> Result<Output> {
    let mut t = parse(url)?;
    if let Some(p) = options.get("password") {
        t.password = p.to_string();
    }
    redact::secret(&t.password);
    let tls = flag(options, "tls");
    let port = t.port.unwrap_or(if tls { 443 } else { 80 });
    let time = |key: &str| -> Result<Option<Duration>> {
        let Some(v) = options.get(key) else { return Ok(None) };
        let us: i64 =
            v.trim().parse().map_err(|_| Error::arg(format!("icecast: invalid value '{v}' for option '{key}'")))?;
        Ok((us > 0).then(|| Duration::from_micros(us as u64)))
    };
    let limit = time("timeout")?.or(time("rw_timeout")?);
    // One line each, whatever is in them.
    let clean = |v: &str| v.replace(['\r', '\n'], " ");
    let legacy = flag(options, "legacy_icecast");
    let given = options.get("content_type").filter(|c| !c.is_empty()).or(type_of(&t.mount));
    let content = clean(given.unwrap_or("audio/mpeg"));
    let agent = options.get("user_agent").unwrap_or(concat!("fffmpeg/", env!("CARGO_PKG_VERSION")));
    let host = if t.host.contains(':') { format!("[{}]", t.host) } else { t.host.clone() };
    let mut head = format!(
        "{} {} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: {}\r\nAccept: */*\r\nConnection: close\r\nContent-Type: {content}\r\n",
        if legacy { "SOURCE" } else { "PUT" },
        t.mount,
        clean(agent),
    );
    if !legacy {
        head += "Expect: 100-continue\r\n";
    }
    for (key, name) in [
        ("ice_name", "Ice-Name"),
        ("ice_description", "Ice-Description"),
        ("ice_url", "Ice-URL"),
        ("ice_genre", "Ice-Genre"),
    ] {
        if let Some(v) = options.get(key).filter(|v| !v.is_empty()) {
            head += &format!("{name}: {}\r\n", clean(v));
        }
    }
    head += &format!("Ice-Public: {}\r\n", flag(options, "ice_public") as u8);
    let login = crate::base64(format!("{}:{}", t.user, t.password).as_bytes());
    head += &format!("Authorization: Basic {login}\r\n\r\n");

    let o = LinkOptions { rw_timeout: limit, tls: options.clone(), ..Default::default() };
    let mut link = Link::connect(&o, &t.host, port, tls)?;
    link.write_all(head.as_bytes())?;
    answer(&mut link, limit.unwrap_or(ANSWER))?;
    verbose!("icecast: {} is ours, {content}", t.mount);
    let w = Source { link, buf: Vec::new(), since: Instant::now(), content, looked: false };
    Ok(Output::buffered(Box::new(w), 0, url))
}

/// The server lets us begin, or says why not.
fn answer(link: &mut Link, limit: Duration) -> io::Result<()> {
    let mut b = Vec::new();
    while !b.windows(4).any(|w| w == b"\r\n\r\n") {
        let mut part = [0; 4096];
        let n = link.read(&mut part, Some(limit)).map_err(|e| crate::link::context("icecast: no answer", e))?;
        if n == 0 || b.len() > 65_536 {
            return Err(io::Error::new(io::ErrorKind::ConnectionReset, "icecast: the server closed the connection"));
        }
        b.extend_from_slice(&part[..n]);
    }
    let text = String::from_utf8_lossy(&b);
    let line = text.lines().next().unwrap_or("");
    let status = line.split(' ').nth(1).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let kind = match status {
        100 | 200 => return Ok(()),
        401 => {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "icecast: the server refuses the user or password",
            ))
        }
        403 => io::ErrorKind::PermissionDenied,
        _ => io::ErrorKind::Other,
    };
    Err(io::Error::new(kind, format!("icecast: the server refuses the stream: {line}")))
}

struct Source {
    link: Link,
    buf: Vec<u8>,
    since: Instant,
    content: String,
    looked: bool,
}

impl Source {
    fn send(&mut self) -> io::Result<()> {
        if !self.looked && self.buf.len() >= 4 {
            self.looked = true;
            // A player that is told the wrong type stays silent, and nobody knows why.
            let is = match &self.buf[..4] {
                b"OggS" => "ogg",
                [0x1a, 0x45, 0xdf, 0xa3] => "video/webm",
                b"ID3\x03" | b"ID3\x04" => "mpeg",
                b"fLaC" => "flac",
                [0xff, b, ..] if b & 0xf6 == 0xf0 => "aac",
                _ => "",
            };
            let fits = self.content.contains(is) || is == "video/webm" && self.content.contains("matroska");
            if !fits {
                warning!("icecast: the stream is announced as {} but looks like {is}: see -content_type", self.content);
            }
        }
        let r = self.link.write_all(&self.buf);
        self.buf.clear();
        r
    }
}

impl Write for Source {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.is_empty() {
            self.since = Instant::now();
        }
        self.buf.extend_from_slice(data);
        if self.buf.len() >= BLOCK || self.since.elapsed() >= LINGER {
            self.send()?;
        }
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.send()
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        if self.send().is_ok() {
            self.link.close(Duration::from_millis(500));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets() {
        let t = parse("icecast://dj:p%40ss@[::1]:8000/live/a.ogg?x=1").unwrap();
        assert_eq!((t.host.as_str(), t.port, t.mount.as_str()), ("::1", Some(8000), "/live/a.ogg?x=1"));
        assert_eq!((t.user.as_str(), t.password.as_str(), type_of(&t.mount)), ("dj", "p@ss", Some("application/ogg")));
        let t = parse("icecast://:secret@h/live").unwrap();
        assert_eq!((t.user.as_str(), t.password.as_str(), t.port, type_of(&t.mount)), ("source", "secret", None, None));
        for bad in ["icecast://h:8000", "icecast://h:8000/", "icecast:///live", "icecast://h:x/live", "icecast://h/a b"]
        {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
