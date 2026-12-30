//! The descriptions that are exchanged by HTTP: our offer and the server's answer
//! (RFC 9725; RFC 8829, RFC 8839, RFC 8842).
use super::ice::Login;
use std::net::{IpAddr, SocketAddr};

/// One way in which a stream can come.
pub struct Format {
    pub payload: u8,
    /// `opus/48000/2`
    pub map: String,
    pub parameters: String,
    /// The payload type of what is sent again (RFC 4588).
    pub again: Option<u8>,
}

/// A stream that is offered, or asked for.
pub struct Track {
    pub video: bool,
    pub formats: Vec<Format>,
    pub feedback: &'static [&'static str],
    /// Its source and that of what is sent again; none if we want to receive.
    pub ssrc: Option<(u32, u32)>,
}

/// Numbers for all packets of the connection, whose arrival the server reports.
pub const NUMBERS: &str = "http://www.ietf.org/id/draft-holmer-rmcat-transport-wide-cc-extensions-01";
/// The time at which a packet is sent; servers without the above guess from it what the network can take.
pub const TIME: &str = "http://www.webrtc.org/experiments/rtp-hdrext/abs-send-time";
const EXTENSIONS: [(u8, &str); 2] = [(2, TIME), (3, NUMBERS)];

pub struct Offer<'a> {
    pub tracks: &'a [Track],
    pub login: &'a Login,
    /// Of our certificate, SHA-256.
    pub fingerprint: &'a str,
    /// `a=setup`
    pub setup: &'a str,
    pub cname: &'a str,
    /// Where we can be reached, as far as we know.
    pub hosts: &'a [SocketAddr],
    /// More of them may follow.
    pub more: bool,
}

impl Offer<'_> {
    pub fn write(&self) -> String {
        let id = u64::from_be_bytes(super::ice::random()) >> 1;
        let group: String = (0..self.tracks.len()).map(|i| format!(" {i}")).collect();
        let mut s = format!(
            "v=0\r\no=- {id} 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=group:BUNDLE{group}\r\na=msid-semantic: WMS *\r\n"
        );
        for (i, t) in self.tracks.iter().enumerate() {
            let kind = if t.video { "video" } else { "audio" };
            let all: String =
                t.formats.iter().flat_map(|f| [Some(f.payload), f.again]).flatten().map(|p| format!(" {p}")).collect();
            s += &format!("m={kind} 9 UDP/TLS/RTP/SAVPF{all}\r\nc=IN IP4 0.0.0.0\r\na=rtcp:9 IN IP4 0.0.0.0\r\n");
            s += &format!("a=ice-ufrag:{}\r\na=ice-pwd:{}\r\n", self.login.name, self.login.password);
            s += &format!("a=fingerprint:sha-256 {}\r\na=setup:{}\r\n", self.fingerprint, self.setup);
            s += &format!("a=mid:{i}\r\na=rtcp-mux\r\na=rtcp-rsize\r\n");
            for f in &t.formats {
                let p = f.payload;
                s += &format!("a=rtpmap:{p} {}\r\n", f.map);
                if !f.parameters.is_empty() {
                    s += &format!("a=fmtp:{p} {}\r\n", f.parameters);
                }
                t.feedback.iter().for_each(|f| s += &format!("a=rtcp-fb:{p} {f}\r\n"));
                if let Some(again) = f.again {
                    s += &format!("a=rtpmap:{again} rtx/90000\r\na=fmtp:{again} apt={p}\r\n");
                }
            }
            if t.ssrc.is_some() {
                s += &format!("a=sendonly\r\na=msid:{} {kind}\r\n", self.cname);
                EXTENSIONS.iter().for_each(|(id, name)| s += &format!("a=extmap:{id} {name}\r\n"));
            } else {
                s += "a=recvonly\r\n";
            }
            let has_two = t.formats.iter().any(|f| f.again.is_some());
            if let Some((ssrc, again)) = t.ssrc.filter(|_| has_two) {
                s += &format!("a=ssrc-group:FID {ssrc} {again}\r\n");
            }
            for ssrc in t.ssrc.iter().flat_map(|(s, a)| [Some(s), has_two.then_some(a)]).flatten() {
                s += &format!("a=ssrc:{ssrc} cname:{c}\r\na=ssrc:{ssrc} msid:{c} {kind}\r\n", c = self.cname);
            }
            for (n, a) in self.hosts.iter().enumerate() {
                let priority = 126u32 << 24 | (65_535 - n as u32) << 8 | 255;
                s += &format!("a=candidate:{} 1 udp {priority} {} {} typ host\r\n", n + 1, a.ip(), a.port());
            }
            s += if self.more { "a=ice-options:trickle\r\n" } else { "a=end-of-candidates\r\n" };
        }
        s
    }
}

/// One more candidate, for `PATCH` (RFC 8840).
pub fn fragment(login: &Login, tracks: &[Track], own: SocketAddr) -> String {
    let group: String = (0..tracks.len()).map(|i| format!(" {i}")).collect();
    let kind = if tracks.first().is_some_and(|t| t.video) { "video" } else { "audio" };
    let payload = tracks.first().and_then(|t| t.formats.first()).map_or(0, |f| f.payload);
    // (of the kind `relay`: 0)
    format!(
        "a=ice-ufrag:{}\r\na=ice-pwd:{}\r\na=group:BUNDLE{group}\r\nm={kind} 9 UDP/TLS/RTP/SAVPF {payload}\r\na=mid:0\r\n\
         a=candidate:9 1 udp {} {} {} typ relay raddr 0.0.0.0 rport 9\r\n",
        login.name,
        login.password,
        65_535 << 8 | 255,
        own.ip(),
        own.port()
    )
}

#[derive(Debug, Default, PartialEq)]
pub struct Section {
    pub accepted: bool,
    pub payloads: Vec<u8>,
    /// `a=rtpmap`, `a=fmtp` and `a=extmap`: number and value.
    maps: Vec<(u8, String)>,
    formats: Vec<(u8, String)>,
    extensions: Vec<(u8, String)>,
}

impl Section {
    /// The payload type under which the server takes again what it has missed of another one.
    pub fn again(&self, payload: u8) -> Option<u8> {
        let is_rtx = |p: &u8| self.maps.iter().any(|(n, m)| n == p && m.to_ascii_lowercase().starts_with("rtx/"));
        let is_for = |v: &str| v.split(';').any(|w| w.trim().strip_prefix("apt=") == Some(&payload.to_string()));
        let mut all = self.formats.iter().filter(|(_, v)| is_for(v)).map(|(p, _)| *p);
        all.find(|p| self.payloads.contains(p) && is_rtx(p))
    }

    /// The number of an extension of the header, if the server wants it.
    pub fn extension(&self, name: &str) -> Option<u8> {
        self.extensions.iter().find(|(n, v)| (1..15).contains(n) && v == name).map(|(n, _)| *n)
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct Answer {
    pub sections: Vec<Section>,
    pub login: Login,
    pub fingerprints: Vec<(String, String)>,
    /// The server is active, so that we wait for its handshake.
    pub setup: String,
    /// The best one first.
    pub candidates: Vec<SocketAddr>,
}

/// `1 1 udp 2130706431 10.0.0.1 8189 typ host ...`: its priority and address. Names (mDNS),
/// TCP and separate ports for the reports are of no use here.
fn candidate(value: &str) -> Option<(u32, SocketAddr)> {
    let w: Vec<&str> = value.split_whitespace().collect();
    let [_, "1", protocol, priority, ip, port, "typ", _, ..] = w[..] else { return None };
    let ip: IpAddr = ip.parse().ok()?;
    let port = port.parse().ok().filter(|p| *p != 0)?;
    protocol.eq_ignore_ascii_case("udp").then_some((priority.parse().ok()?, SocketAddr::new(ip, port)))
}

pub fn parse(text: &str) -> Answer {
    let mut a = Answer::default();
    let mut candidates = Vec::new();
    for line in text.lines() {
        let Some((kind, value)) = line.trim().split_once('=') else { continue };
        if kind == "m" {
            let mut w = value.split_whitespace().skip(1);
            let accepted = w.next().is_some_and(|p| p != "0");
            let payloads = w.skip(1).filter_map(|p| p.parse().ok()).collect();
            a.sections.push(Section { accepted, payloads, ..Default::default() });
            continue;
        }
        let (name, value) = value.split_once(':').unwrap_or((value, ""));
        let value = value.trim();
        // What a section says about the connection is the same in all of them (BUNDLE); the
        // first one counts.
        let first = a.sections.len() <= 1;
        match name {
            _ if kind != "a" => {}
            "ice-ufrag" if a.login.name.is_empty() => a.login.name = value.to_string(),
            "ice-pwd" if a.login.password.is_empty() => a.login.password = value.to_string(),
            "setup" if a.setup.is_empty() => a.setup = value.to_ascii_lowercase(),
            "fingerprint" if first || a.fingerprints.is_empty() => {
                if let Some((hash, print)) = value.split_once(' ') {
                    a.fingerprints.push((hash.to_string(), print.trim().to_string()));
                }
            }
            "rtpmap" | "fmtp" | "extmap" => {
                let Some((n, v)) = value.split_once(' ') else { continue };
                // (`a=extmap:3/recvonly ...`)
                let Ok(n) = n.split('/').next().unwrap_or("").parse() else { continue };
                let Some(s) = a.sections.last_mut() else { continue };
                let list = match name {
                    "rtpmap" => &mut s.maps,
                    "fmtp" => &mut s.formats,
                    _ => &mut s.extensions,
                };
                list.push((n, v.split_whitespace().collect::<Vec<_>>().join(" ")));
            }
            "candidate" => candidates.extend(candidate(value)),
            "inactive" => {
                if let Some(s) = a.sections.last_mut() {
                    s.accepted = false;
                }
            }
            _ => {}
        }
    }
    candidates.sort_by_key(|(p, _)| std::cmp::Reverse(*p));
    for (_, c) in candidates {
        if !a.candidates.contains(&c) {
            a.candidates.push(c);
        }
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers() {
        let text = "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\na=fingerprint:sha-256 AA:BB\r\n\
            a=group:BUNDLE 0 1\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=setup:active\r\na=ice-ufrag:u\r\na=ice-pwd:p\r\n\
            a=candidate:1 1 udp 100 10.0.0.1 8189 typ host\r\na=candidate:1 2 udp 100 10.0.0.1 8190 typ host\r\n\
            a=candidate:2 1 UDP 200 2001:db8::1 8189 typ srflx raddr 0.0.0.0 rport 0\r\n\
            a=candidate:3 1 tcp 900 10.0.0.1 8189 typ host tcptype passive\r\n\
            a=candidate:4 1 udp 300 a-b.local 8189 typ host\r\na=recvonly\r\n\
            m=video 0 UDP/TLS/RTP/SAVPF 106 107\r\na=ice-ufrag:x\r\na=candidate:1 1 udp 100 10.0.0.1 8189 typ host\r\n";
        let a = parse(text);
        assert_eq!(a.login, Login { name: "u".into(), password: "p".into() });
        assert_eq!(a.candidates, ["[2001:db8::1]:8189".parse().unwrap(), "10.0.0.1:8189".parse().unwrap()]);
        assert_eq!((a.setup.as_str(), a.fingerprints.len()), ("active", 1));
        assert_eq!(a.sections.iter().map(|s| s.accepted).collect::<Vec<_>>(), [true, false]);
        assert_eq!(a.sections[1].payloads, [106, 107]);
        assert_eq!(parse("nonsense"), Answer::default());
    }

    #[test]
    fn offers() {
        let t = |video, payload| Track {
            video,
            formats: vec![Format {
                payload,
                map: "x/90000".into(),
                parameters: "a=1".into(),
                again: video.then_some(107),
            }],
            feedback: &["nack"],
            ssrc: Some((5, 6)),
        };
        let o = Offer {
            tracks: &[t(false, 111), t(true, 106)],
            login: &Login { name: "u".into(), password: "p".into() },
            fingerprint: "AA:BB",
            setup: "actpass",
            cname: "c",
            hosts: &["10.0.0.9:77".parse().unwrap()],
            more: false,
        };
        let text = o.write();
        assert!(text.contains("a=group:BUNDLE 0 1\r\n") && text.lines().all(|l| l.as_bytes()[1] == b'='));
        // an answer is written like an offer
        let a = parse(&text);
        assert_eq!((a.login, a.candidates), (o.login.clone(), o.hosts.to_vec()));
        assert_eq!(a.sections.iter().map(|s| s.payloads[0]).collect::<Vec<_>>(), [111, 106]);
        let (sound, picture) = (&a.sections[0], &a.sections[1]);
        assert_eq!((sound.again(111), picture.again(106), picture.again(107)), (None, Some(107), None));
        assert_eq!((sound.extension(NUMBERS), picture.extension(TIME)), (Some(3), Some(2)));
        assert!(text.contains("a=ssrc-group:FID 5 6\r\n") && picture.extension("urn:x").is_none());
        assert_eq!(parse("m=video 9 X 106 107\na=fmtp:107 apt=106\n").sections[0].again(106), None, "no rtpmap");
    }
}
