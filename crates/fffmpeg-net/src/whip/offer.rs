//! The descriptions that are exchanged by HTTP: our offer and the server's answer
//! (RFC 9725; RFC 8829, RFC 8839, RFC 8842).
use super::ice::Login;
use std::net::{IpAddr, SocketAddr};

/// A stream that is offered.
pub struct Track {
    pub video: bool,
    pub payload: u8,
    /// `opus/48000/2`
    pub map: String,
    pub format: String,
    pub feedback: &'static [&'static str],
    pub ssrc: u32,
}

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
}

impl Offer<'_> {
    pub fn write(&self) -> String {
        let id = u64::from_be_bytes(super::ice::random()) >> 1;
        let group: String = (0..self.tracks.len()).map(|i| format!(" {i}")).collect();
        let mut s = format!(
            "v=0\r\no=- {id} 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=group:BUNDLE{group}\r\na=msid-semantic: WMS *\r\n"
        );
        for (i, t) in self.tracks.iter().enumerate() {
            let (kind, p) = (if t.video { "video" } else { "audio" }, t.payload);
            s += &format!("m={kind} 9 UDP/TLS/RTP/SAVPF {p}\r\nc=IN IP4 0.0.0.0\r\na=rtcp:9 IN IP4 0.0.0.0\r\n");
            s += &format!("a=ice-ufrag:{}\r\na=ice-pwd:{}\r\n", self.login.name, self.login.password);
            s += &format!("a=fingerprint:sha-256 {}\r\na=setup:{}\r\n", self.fingerprint, self.setup);
            s += &format!("a=mid:{i}\r\na=sendonly\r\na=msid:{} {kind}\r\na=rtcp-mux\r\na=rtcp-rsize\r\n", self.cname);
            s += &format!("a=rtpmap:{p} {}\r\na=fmtp:{p} {}\r\n", t.map, t.format);
            for f in t.feedback {
                s += &format!("a=rtcp-fb:{p} {f}\r\n");
            }
            s += &format!("a=ssrc:{} cname:{c}\r\na=ssrc:{} msid:{c} {kind}\r\n", t.ssrc, t.ssrc, c = self.cname);
            for (n, a) in self.hosts.iter().enumerate() {
                let priority = 126u32 << 24 | (65_535 - n as u32) << 8 | 255;
                s += &format!("a=candidate:{} 1 udp {priority} {} {} typ host\r\n", n + 1, a.ip(), a.port());
            }
            s += "a=end-of-candidates\r\n";
        }
        s
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct Section {
    pub accepted: bool,
    pub payloads: Vec<u8>,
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
            a.sections.push(Section { accepted, payloads });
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
            payload,
            map: "x/90000".into(),
            format: "a=1".into(),
            feedback: &["nack"],
            ssrc: 5,
        };
        let o = Offer {
            tracks: &[t(false, 111), t(true, 106)],
            login: &Login { name: "u".into(), password: "p".into() },
            fingerprint: "AA:BB",
            setup: "actpass",
            cname: "c",
            hosts: &["10.0.0.9:77".parse().unwrap()],
        };
        let text = o.write();
        assert!(text.contains("a=group:BUNDLE 0 1\r\n") && text.lines().all(|l| l.as_bytes()[1] == b'='));
        // an answer is written like an offer
        let a = parse(&text);
        assert_eq!((a.login, a.candidates), (o.login.clone(), o.hosts.to_vec()));
        assert_eq!(a.sections.iter().map(|s| s.payloads[0]).collect::<Vec<_>>(), [111, 106]);
    }
}
