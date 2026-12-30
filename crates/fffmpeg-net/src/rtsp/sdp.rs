//! Session descriptions (RFC 8866), as far as RTSP servers use them.
use std::net::IpAddr;

/// One `m=` section.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Media {
    /// `video`, `audio`, `application`, ...
    pub kind: String,
    pub port: u16,
    /// The payload type: the first of the list.
    pub payload: u8,
    /// From `a=rtpmap`, in upper case; empty if there is none.
    pub encoding: String,
    pub clock: u32,
    pub channels: u16,
    /// The parameters of `a=fmtp`, names in lower case.
    pub fmtp: Vec<(String, String)>,
    pub control: Option<String>,
    pub frame_rate: Option<f64>,
    /// Where the stream is sent to, if this section says so itself.
    pub address: Option<IpAddr>,
    /// The port of the reports, if it is not the next one.
    pub report_port: Option<u16>,
    /// The only addresses it comes from (`a=source-filter`).
    pub sources: Vec<IpAddr>,
    /// Encrypted (`RTP/SAVP`).
    pub secure: bool,
    /// `a=crypto`: the suite, and the parameters of the key.
    pub crypto: Vec<(String, String)>,
}

impl Media {
    pub fn param(&self, name: &str) -> Option<&str> {
        self.fmtp.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    pub fn number(&self, name: &str) -> Option<u32> {
        self.param(name)?.trim().parse().ok()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Session {
    pub name: String,
    pub control: Option<String>,
    pub address: Option<IpAddr>,
    pub sources: Vec<IpAddr>,
    pub media: Vec<Media>,
}

/// What the fixed payload types of RFC 3551 stand for.
pub fn fixed(payload: u8) -> Option<(&'static str, u32, u16)> {
    Some(match payload {
        0 => ("PCMU", 8000, 1),
        8 => ("PCMA", 8000, 1),
        9 => ("G722", 8000, 1),
        10 => ("L16", 44100, 2),
        11 => ("L16", 44100, 1),
        14 => ("MPA", 90000, 0),
        26 => ("JPEG", 90000, 0),
        32 => ("MPV", 90000, 0),
        33 => ("MP2T", 90000, 0),
        _ => return None,
    })
}

/// `IN IP4 239.1.1.1/16`
fn address(value: &str) -> Option<IpAddr> {
    value.split_whitespace().nth(2)?.split('/').next()?.parse().ok()
}

/// `incl IN IP4 239.1.1.1 10.0.0.1 ...` (RFC 4570)
fn sources(value: &str) -> Vec<IpAddr> {
    match value.strip_prefix("incl") {
        Some(rest) => rest.split_whitespace().skip(3).filter_map(|a| a.parse().ok()).collect(),
        None => Vec::new(),
    }
}

/// The description of one stream in a session.
pub fn write(title: &str, to: Option<IpAddr>, media: &str) -> String {
    let family = if to.is_some_and(|a| a.is_ipv6()) { "IP6 ::1" } else { "IP4 127.0.0.1" };
    let title = title.replace(['\r', '\n'], " ");
    let title = if title.trim().is_empty() { "No Name" } else { title.trim() };
    let mut s = format!("v=0\r\no=- 0 0 IN {family}\r\ns={title}\r\n");
    if let Some(a) = to {
        // (IPv4 groups are written with their time to live)
        let ttl = if a.is_multicast() && a.is_ipv4() { "/16" } else { "" };
        s += &format!("c=IN {} {a}{ttl}\r\n", if a.is_ipv4() { "IP4" } else { "IP6" });
    }
    s + concat!("t=0 0\r\na=tool:fffmpeg ", env!("CARGO_PKG_VERSION"), "\r\n") + media
}

/// One description of what several outputs send, each of which has one of its own.
pub fn join(all: &[String]) -> String {
    let [first, _, ..] = all else { return all.concat() };
    let split = |s: &str| {
        let (head, media) = s.split_at(s.find("m=").unwrap_or(s.len()));
        let (to, head): (Vec<&str>, Vec<&str>) = head.split_inclusive('\n').partition(|l| l.starts_with("c="));
        (head.concat(), to.concat(), media.to_string())
    };
    let mut out = split(first).0;
    for s in all {
        let (_, to, media) = split(s);
        let (line, rest) = media.split_at(media.find('\n').map_or(media.len(), |i| i + 1));
        out += &format!("{line}{to}{rest}");
    }
    out
}

pub fn parse(text: &str) -> Session {
    let mut s = Session::default();
    for line in text.lines() {
        let Some((kind, value)) = line.trim_end().split_once('=') else { continue };
        match kind.trim_start() {
            "s" => s.name = value.trim().to_string(),
            "c" => match s.media.last_mut() {
                Some(m) => m.address = address(value),
                None => s.address = address(value),
            },
            "m" => {
                let mut w = value.split_whitespace();
                let mut m = Media { kind: w.next().unwrap_or("").to_string(), ..Default::default() };
                m.port = w.next().and_then(|p| p.split('/').next()?.parse().ok()).unwrap_or(0);
                m.secure = w.next().is_some_and(|p| p.contains("SAVP"));
                m.payload = w.next().and_then(|p| p.parse().ok()).unwrap_or(255);
                if let Some((name, clock, channels)) = fixed(m.payload) {
                    (m.encoding, m.clock, m.channels) = (name.into(), clock, channels);
                }
                s.media.push(m);
            }
            "a" => {
                let (name, value) = value.split_once(':').unwrap_or((value, ""));
                let value = value.trim();
                let Some(m) = s.media.last_mut() else {
                    match name {
                        "control" => s.control = Some(value.to_string()),
                        "source-filter" => s.sources = sources(value),
                        _ => {}
                    }
                    continue;
                };
                // `rtpmap` and `fmtp` say for which payload type they are
                let ours = || {
                    let (p, rest) = value.split_once(char::is_whitespace)?;
                    (p.parse() == Ok(m.payload)).then_some(rest.trim())
                };
                match name {
                    "rtcp" => m.report_port = value.split_whitespace().next().and_then(|p| p.parse().ok()),
                    "source-filter" => m.sources = sources(value),
                    "crypto" => {
                        let mut w = value.split_whitespace().skip(1).map(str::to_string);
                        if let (Some(suite), Some(key)) = (w.next(), w.next()) {
                            m.crypto.push((suite, key));
                        }
                    }
                    "control" => m.control = Some(value.to_string()),
                    "framerate" => m.frame_rate = value.parse().ok().filter(|r: &f64| *r > 0.0 && *r < 1000.0),
                    "rtpmap" => {
                        if let Some(v) = ours() {
                            let mut p = v.split('/');
                            m.encoding = p.next().unwrap_or("").trim().to_ascii_uppercase();
                            m.clock = p.next().and_then(|c| c.trim().parse().ok()).unwrap_or(0);
                            m.channels = p.next().and_then(|c| c.trim().parse().ok()).unwrap_or(0);
                        }
                    }
                    "fmtp" => {
                        if let Some(v) = ours() {
                            let pairs = v.split(';').filter(|p| !p.trim().is_empty());
                            m.fmtp = pairs
                                .map(|p| {
                                    let (k, v) = p.split_once('=').unwrap_or((p, ""));
                                    (k.trim().to_ascii_lowercase(), v.trim().to_string())
                                })
                                .collect();
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_camera() {
        let s = parse(
            "v=0\r\no=- 1 1 IN IP4 10.0.0.1\r\ns=Media Presentation\r\na=control:*\r\nm=video 0 RTP/AVP 96 97\r\n\
             a=rtpmap:97 other/90000\r\na=rtpmap:96 H264/90000\r\na=framerate:25.0\r\n\
             a=fmtp:96 packetization-mode=1; Profile-Level-Id=4D002A;sprop-parameter-sets=Z00AKp2oHgCJ+WbgICAgQA==,aO48gA==\r\n\
             a=control:trackID=1\r\nm=audio 0 RTP/AVP 8\r\na=control:trackID=2\r\n",
        );
        assert_eq!((s.control.as_deref(), s.media.len()), (Some("*"), 2));
        let v = &s.media[0];
        assert_eq!((v.encoding.as_str(), v.clock, v.payload, v.frame_rate), ("H264", 90000, 96, Some(25.0)));
        assert_eq!(v.param("sprop-parameter-sets"), Some("Z00AKp2oHgCJ+WbgICAgQA==,aO48gA=="));
        assert_eq!(v.param("profile-level-id"), Some("4D002A"));
        let a = &s.media[1];
        assert_eq!(
            (a.encoding.as_str(), a.clock, a.channels, a.control.as_deref()),
            ("PCMA", 8000, 1, Some("trackID=2"))
        );
        // nothing here may panic
        let s = parse(
            "v=0\nc=IN IP4 239.1.1.1/16\na=source-filter: incl IN IP4 * 10.0.0.5\nm=audio 5004 RTP/AVP 0\n\
             m=audio 5006/2 RTP/AVP 8\nc=IN IP6 ff02::1\na=rtcp:6000 IN IP4 1.2.3.4\n",
        );
        assert_eq!((s.address, &s.sources[..]), (Some([239, 1, 1, 1].into()), &[IpAddr::from([10, 0, 0, 5])][..]));
        assert_eq!((s.media[0].address, s.media[0].port), (None, 5004));
        assert_eq!((s.media[1].address, s.media[1].report_port), (Some("ff02::1".parse().unwrap()), Some(6000)));
        for bad in ["m=", "a=rtpmap:", "m=video\na=fmtp:96", "m=video x y z\na=rtpmap:255 /", "=", "a=:"] {
            parse(bad);
        }
    }

    #[test]
    fn several() {
        let v = write("A\r\nb", Some([127, 0, 0, 1].into()), "m=video 5000 RTP/AVP 96\r\na=x\r\n");
        assert!(v.contains("s=A  b\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n") && v.ends_with("a=x\r\n"), "{v}");
        assert_eq!(join(std::slice::from_ref(&v)), v);
        let a = write("", Some([239, 0, 0, 1].into()), "m=audio 5002 RTP/AVP 0\r\n");
        let both = parse(&join(&[v, a]));
        assert_eq!((both.address, both.name.as_str()), (None, "A  b"));
        let to: Vec<_> = both.media.iter().map(|m| (m.port, m.address.unwrap().to_string())).collect();
        assert_eq!(to, [(5000, "127.0.0.1".into()), (5002, "239.0.0.1".into())]);
    }
}
