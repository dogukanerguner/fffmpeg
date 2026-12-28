//! Session descriptions (RFC 8866), as far as RTSP servers use them.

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
    pub media: Vec<Media>,
}

/// What the fixed payload types of RFC 3551 stand for.
fn fixed(payload: u8) -> Option<(&'static str, u32, u16)> {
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

pub fn parse(text: &str) -> Session {
    let mut s = Session::default();
    for line in text.lines() {
        let Some((kind, value)) = line.trim_end().split_once('=') else { continue };
        match kind.trim_start() {
            "s" => s.name = value.trim().to_string(),
            "m" => {
                let mut w = value.split_whitespace();
                let mut m = Media { kind: w.next().unwrap_or("").to_string(), ..Default::default() };
                m.port = w.next().and_then(|p| p.split('/').next()?.parse().ok()).unwrap_or(0);
                m.payload = w.nth(1).and_then(|p| p.parse().ok()).unwrap_or(255);
                if let Some((name, clock, channels)) = fixed(m.payload) {
                    (m.encoding, m.clock, m.channels) = (name.into(), clock, channels);
                }
                s.media.push(m);
            }
            "a" => {
                let (name, value) = value.split_once(':').unwrap_or((value, ""));
                let value = value.trim();
                let Some(m) = s.media.last_mut() else {
                    if name == "control" {
                        s.control = Some(value.to_string());
                    }
                    continue;
                };
                // `rtpmap` and `fmtp` say for which payload type they are
                let ours = || {
                    let (p, rest) = value.split_once(char::is_whitespace)?;
                    (p.parse() == Ok(m.payload)).then_some(rest.trim())
                };
                match name {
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
        for bad in ["m=", "a=rtpmap:", "m=video\na=fmtp:96", "m=video x y z\na=rtpmap:255 /", "=", "a=:"] {
            parse(bad);
        }
    }
}
