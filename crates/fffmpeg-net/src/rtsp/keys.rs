//! SRTP with keys that both sides know beforehand: of the options, as ffmpeg names them, or of a
//! session description (`a=crypto`, RFC 4568).
use super::sdp::Media;
use fffmpeg_core::{Error, Options, Result};

#[cfg(all(feature = "http", feature = "sockets"))]
mod with {
    use crate::whip::srtp::{Context, Received, Rollover};
    use dimpl::SrtpProfile;

    /// How often the numbers of a stream may have begun anew before we came: nobody tells us, and it
    /// is part of what is signed. (65536 packets are some minutes.)
    const TURNS: u32 = 1024;
    /// So many senders are kept in mind.
    const SOURCES: usize = 16;

    /// What was protected with one key.
    pub struct Keys {
        context: Context,
        sent: Rollover,
        seen: Vec<(u32, Received)>,
    }

    impl Keys {
        pub fn new(key: &[u8; 16], salt: &[u8; 14], short: bool) -> Option<Keys> {
            let mut context = Context::new(SrtpProfile::AES128_CM_SHA1_80, key, salt);
            if short {
                context.shorten();
            }
            Some(Keys { context, sent: Rollover::default(), seen: Vec::new() })
        }

        pub fn protect(&mut self, report: bool, b: &[u8]) -> Vec<u8> {
            let mut b = b.to_vec();
            match report {
                true => self.context.protect_report(&mut b),
                false => self.context.protect(&mut b, &mut self.sent),
            }
            b
        }

        pub fn open(&mut self, report: bool, b: &[u8]) -> Option<Vec<u8>> {
            if report {
                return self.context.open_report(b);
            }
            let ssrc = u32::from_be_bytes(*b.get(8..)?.first_chunk()?);
            if let Some((_, seen)) = self.seen.iter_mut().find(|s| s.0 == ssrc) {
                return self.context.open(b, seen);
            }
            for turns in 0..TURNS {
                let mut seen = Received::after(turns);
                if let Some(plain) = self.context.open(b, &mut seen) {
                    if self.seen.len() >= SOURCES {
                        self.seen.remove(0);
                    }
                    self.seen.push((ssrc, seen));
                    return Some(plain);
                }
            }
            None
        }
    }
}

/// A build without TLS has no ciphers.
#[cfg(not(all(feature = "http", feature = "sockets")))]
mod with {
    pub struct Keys;

    impl Keys {
        pub fn new(_: &[u8; 16], _: &[u8; 14], _: bool) -> Option<Keys> {
            None
        }
        pub fn protect(&mut self, _: bool, _: &[u8]) -> Vec<u8> {
            Vec::new()
        }
        pub fn open(&mut self, _: bool, _: &[u8]) -> Option<Vec<u8>> {
            None
        }
    }
}

pub use with::Keys;

/// What protection adds to a packet at most, or to a report.
pub const OVERHEAD: usize = 14;

/// `text`: key and salt in Base64. (No message says what it was.)
fn make(suite: &str, text: &str) -> Result<Keys> {
    let short = match suite {
        "AES_CM_128_HMAC_SHA1_80" | "SRTP_AES128_CM_HMAC_SHA1_80" => false,
        "AES_CM_128_HMAC_SHA1_32" | "SRTP_AES128_CM_HMAC_SHA1_32" => true,
        _ => return Err(Error::Unsupported(format!("srtp: the suite '{suite}'"))),
    };
    let bytes = super::payload::from_base64(text);
    let parts = bytes.split_first_chunk::<16>().and_then(|(k, s)| Some((k, <&[u8; 14]>::try_from(s).ok()?)));
    let (key, salt) = parts.ok_or_else(|| Error::arg("srtp: key and salt have to be 30 bytes in Base64"))?;
    Keys::new(key, salt, short).ok_or_else(|| Error::Unsupported("SRTP: this build has no encryption".into()))
}

/// `way`: `out` or `in`. The suite with the key, if they are given.
pub fn given<'a>(options: &'a Options, way: &str) -> Option<(&'a str, &'a str)> {
    let get = |what| options.get(&format!("srtp_{way}_{what}")).map(str::trim).filter(|v| !v.is_empty());
    match (get("suite"), get("params")) {
        (None, None) => None,
        (a, b) => Some((a.unwrap_or(""), b.unwrap_or(""))),
    }
}

/// The keys of a URL: `srtp://` has to have some, and `rtp://` none, so that nobody takes for
/// encrypted what is not.
pub fn of_url(url: &str, options: &Options, way: &str) -> Result<Option<Keys>> {
    let secure = url.to_ascii_lowercase().starts_with("srtp://");
    match (secure, given(options, way)) {
        (true, Some((suite, key))) if !suite.is_empty() && !key.is_empty() => make(suite, key).map(Some),
        (true, _) => Err(Error::arg(format!("{url}: -srtp_{way}_suite and -srtp_{way}_params are required"))),
        (false, Some(_)) => Err(Error::arg(format!("{url}: SRTP needs a URL that begins with srtp://"))),
        (false, None) => Ok(None),
    }
}

/// The line of a description that hands the key on.
pub fn describe(options: &Options) -> String {
    given(options, "out").map_or_else(String::new, |(suite, key)| format!("a=crypto:1 {suite} inline:{key}\r\n"))
}

/// The keys of a stream in a description. An error if it is encrypted in a way that we do not know.
pub fn of_media(m: &Media) -> Result<Option<Keys>> {
    let mut last = None;
    for (suite, params) in &m.crypto {
        // `inline:KEY|2^20|1:4`: the lifetime does not matter to us, but a number in every packet that
        // says which key it is would
        let key = params.split(';').next().and_then(|p| p.trim().strip_prefix("inline:")).unwrap_or("");
        let mut parts = key.split('|');
        let key = parts.next().unwrap_or("");
        if parts.any(|p| p.contains(':')) {
            last = Some(Error::Unsupported("srtp: keys with an MKI".into()));
            continue;
        }
        match make(suite, key) {
            Ok(k) => return Ok(Some(k)),
            Err(e) => last = Some(e),
        }
    }
    match last {
        Some(e) => Err(e),
        None if m.secure => Err(Error::Unsupported("srtp: a description without the key (a=crypto)".into())),
        None => Ok(None),
    }
}

#[cfg(all(test, feature = "http", feature = "sockets"))]
mod tests {
    use super::*;

    const KEY: &str = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwd";

    #[test]
    fn from_urls_and_descriptions() {
        let mut o = Options::new();
        assert!(of_url("srtp://h:1", &o, "out").is_err());
        assert!(of_url("rtp://h:1", &o, "out").unwrap().is_none());
        o.set("srtp_out_suite", "AES_CM_128_HMAC_SHA1_80");
        assert!(of_url("srtp://h:1", &o, "out").is_err());
        o.set("srtp_out_params", KEY);
        assert!(of_url("SRTP://h:1", &o, "out").unwrap().is_some());
        assert!(of_url("srtp://h:1", &o, "in").is_err());
        // (it would go out in the clear)
        assert!(of_url("rtp://h:1", &o, "out").is_err());
        let line = describe(&o);
        assert_eq!(line, format!("a=crypto:1 AES_CM_128_HMAC_SHA1_80 inline:{KEY}\r\n"));
        o.set("srtp_out_params", "c2VjcmV0");
        let e = of_url("srtp://h:1", &o, "out").err().unwrap().to_string();
        assert!(!e.contains("c2VjcmV0"), "{e}");
        let media = |protocol: &str, lines: &str| {
            let s = super::super::sdp::parse(&format!("v=0\nm=audio 5004 {protocol} 0\n{lines}"));
            of_media(&s.media[0]).map(|k| k.is_some())
        };
        assert!(media("RTP/AVP", &line).unwrap());
        assert!(!media("RTP/AVP", "").unwrap());
        assert!(media("RTP/SAVP", "").is_err());
        assert!(media("RTP/SAVP", &format!("a=crypto:1 F8_128_HMAC_SHA1_80 inline:{KEY}\n{line}")).unwrap());
        assert!(media("RTP/SAVP", &format!("a=crypto:1 AES_CM_128_HMAC_SHA1_32 inline:{KEY}|2^20\n")).unwrap());
        assert!(media("RTP/SAVP", &format!("a=crypto:1 AES_CM_128_HMAC_SHA1_32 inline:{KEY}|2^20|1:4\n")).is_err());
        assert!(media("RTP/SAVP", "a=crypto:\na=crypto:1\na=crypto:1 x\n").is_err());
    }

    #[test]
    fn there_and_back() {
        for (suite, tag) in [("AES_CM_128_HMAC_SHA1_80", 10), ("AES_CM_128_HMAC_SHA1_32", 4)] {
            let new = || make(suite, KEY).unwrap();
            let packet = |i: u32| {
                [&[0x80, 0][..], &(i as u16).to_be_bytes(), &[0; 4], &77u32.to_be_bytes(), &[i as u8; 50]].concat()
            };
            let (mut to, mut from, mut late) = (new(), new(), new());
            for i in 0..200_000 {
                let sealed = to.protect(false, &packet(i));
                assert_eq!(sealed.len(), 62 + tag);
                if i < 70_000 {
                    assert_eq!(from.open(false, &sealed), Some(packet(i)), "{i}");
                }
                // it came after the numbers had begun anew
                if i >= 199_000 {
                    assert_eq!(late.open(false, &sealed), Some(packet(i)), "{i}");
                }
            }
            let mut bad = to.protect(false, &packet(200_000));
            bad[20] ^= 1;
            assert_eq!((late.open(false, &bad), new().open(false, &bad)), (None, None));
            let report = [&[0x80, 200, 0, 6][..], &[7; 24]].concat();
            let sealed = to.protect(true, &report);
            // (reports have the long tag with either suite)
            assert_eq!((sealed.len(), late.open(true, &sealed)), (28 + OVERHEAD, Some(report)));
            for n in 0..20 {
                assert_eq!((late.open(false, &sealed[..n]), late.open(true, &sealed[..n])), (None, None));
            }
        }
    }
}
