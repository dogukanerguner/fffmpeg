//! SRT URLs and options, with ffmpeg's names, units and defaults.
use super::crypto::TAG;
use crate::log::warning;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{redact, Error, Options, Result};
use std::net::IpAddr;
use std::time::Duration;

/// The largest payload: an Ethernet frame less the headers of IP, UDP and SRT.
pub const MAX_PAYLOAD: usize = 1456;
/// Seven packets of a transport stream.
const TS_PAYLOAD: usize = 1316;
const HEADERS: usize = 44;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Caller,
    Listener,
    Rendezvous,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Crypto {
    Ctr,
    Gcm,
}

#[derive(Clone, PartialEq)]
pub struct SrtOptions {
    pub host: String,
    pub port: u16,
    pub mode: Mode,
    /// Where a rendezvous is; `None`: any address, the port of the peer.
    pub local_addr: Option<IpAddr>,
    pub local_port: Option<u16>,
    pub ipv6_only: Option<bool>,
    /// A listener that sends can have several.
    pub max_callers: usize,
    pub passphrase: Option<String>,
    /// Bytes; `None`: what the peer uses, or 16.
    pub key_len: Option<usize>,
    /// `None`: a listener takes what the caller has, others use the counter mode.
    pub crypto: Option<Crypto>,
    pub enforced_encryption: bool,
    pub stream_id: String,
    pub rcv_latency: Duration,
    pub peer_latency: Duration,
    pub connect_timeout: Duration,
    pub listen_timeout: Option<Duration>,
    pub rw_timeout: Option<Duration>,
    pub payload: usize,
    pub mss: usize,
    /// Packets that may be on their way.
    pub window: usize,
    /// Packets that may be kept until the peer has them (`sndbuf`).
    pub send_window: usize,
    /// Packets behind a gap before it is reported, at most; `None`: learned as a time.
    pub loss_max_ttl: Option<usize>,
    /// Bytes per second: 0 is relative to the input, `None` as fast as possible.
    pub max_bw: Option<u64>,
    pub input_bw: u64,
    pub overhead: u64,
    pub drop_late: bool,
    /// On top of the usual delay before the sender drops; `None`: it never drops.
    pub send_drop_delay: Option<Duration>,
    pub periodic_nak: bool,
    pub linger: Option<Duration>,
    /// Packets with one key, and how long before a change the next one is announced.
    pub key_refresh: u64,
    pub key_announce: u64,
    pub min_version: u32,
    pub tos: Option<u32>,
    pub ttl: Option<u32>,
    pub recv_buffer: Option<usize>,
    pub send_buffer: Option<usize>,
}

/// `%xx` and `+` in a value of the query.
fn unescape(v: &str) -> String {
    let b = v.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = v.get(i + 1..i + 3).filter(|_| b[i] == b'%').and_then(|h| u8::from_str_radix(h, 16).ok());
        out.push(hex.unwrap_or(if b[i] == b'+' { b' ' } else { b[i] }));
        i += if hex.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The URL without its query, for messages: the query may hold secrets.
pub fn shown(url: &str) -> &str {
    url.split('?').next().unwrap_or(url)
}

impl SrtOptions {
    pub fn parse(url: &str, options: &Options) -> Result<SrtOptions> {
        let name = shown(url);
        let bad = |what: String| Error::arg(format!("{name}: {what}"));
        let rest = url.split_once("://").map_or("", |(_, r)| r);
        let (addr, query) = rest.split_once('?').unwrap_or((rest, ""));
        let addr = addr.split('/').next().unwrap_or(addr);
        let addr = addr.strip_prefix('@').unwrap_or(addr);
        let (host, port) = addr.rsplit_once(':').ok_or_else(|| bad("a port is required (srt://host:port)".into()))?;
        let port: u16 = port.parse().ok().filter(|p| *p != 0).ok_or_else(|| bad("invalid port".into()))?;
        let host = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
        let mut o = SrtOptions {
            host: host.to_string(),
            port,
            mode: Mode::Caller,
            local_addr: None,
            local_port: None,
            ipv6_only: None,
            max_callers: 1,
            passphrase: None,
            key_len: None,
            crypto: None,
            enforced_encryption: true,
            stream_id: String::new(),
            rcv_latency: Duration::from_millis(120),
            peer_latency: Duration::ZERO,
            connect_timeout: Duration::from_secs(3),
            listen_timeout: None,
            rw_timeout: None,
            payload: TS_PAYLOAD,
            mss: 1500,
            window: 8192,
            send_window: 8192,
            loss_max_ttl: None,
            max_bw: None,
            input_bw: 0,
            overhead: 25,
            drop_late: true,
            send_drop_delay: Some(Duration::ZERO),
            periodic_nak: true,
            linger: None,
            key_refresh: 0x100_0000,
            key_announce: 0x1000,
            min_version: 0,
            tos: None,
            ttl: None,
            recv_buffer: None,
            send_buffer: None,
        };
        let given = options.iter().map(|(k, v)| (k, v.to_string(), false));
        let in_url = query.split('&').filter(|p| !p.is_empty()).map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, "1"));
            (k, unescape(v), true)
        });
        for (k, v, in_url) in given.chain(in_url) {
            o.set(k, v.trim(), in_url, name)?;
        }
        if o.host.is_empty() && o.mode != Mode::Listener {
            return Err(bad("a host to call is required (or mode=listener)".into()));
        }
        if o.max_callers > 1 && o.mode != Mode::Listener {
            return Err(bad("max_callers is for mode=listener".into()));
        }
        if o.payload + HEADERS > o.mss {
            return Err(bad(format!("payload_size {} does not fit packets of {} bytes (mss)", o.payload, o.mss)));
        }
        if o.passphrase.is_some() && o.payload + HEADERS + TAG > o.mss {
            match (o.crypto, o.mode) {
                (Some(Crypto::Gcm), _) => {
                    return Err(bad(format!(
                        "payload_size {} leaves no room for the tag of AES-GCM (16 bytes)",
                        o.payload
                    )))
                }
                // (the caller may want it)
                (None, Mode::Listener) => o.payload = o.mss - HEADERS - TAG,
                _ => {}
            }
        }
        o.key_announce = o.key_announce.min(o.key_refresh.saturating_sub(1) / 2);
        if let Some(p) = &o.passphrase {
            redact::secret(p);
        }
        if !o.stream_id.is_empty() {
            redact::secret(&o.stream_id);
        }
        Ok(o)
    }

    fn set(&mut self, k: &str, v: &str, in_url: bool, name: &str) -> Result<()> {
        let invalid = || Error::arg(format!("{name}: invalid value '{v}' for option '{k}'"));
        let int = || v.parse::<i64>().ok().or_else(|| parse_size(v).map(|n| n as i64)).ok_or_else(invalid);
        // negative: not set
        let some = || int().map(|n| u64::try_from(n).ok());
        let flag = || match v {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(invalid()),
        };
        let us = || some().map(|n| n.map(Duration::from_micros));
        let missing = |what: &str| Err(Error::unsupported(format!("{name}: {what} is not implemented for srt")));
        match k {
            "mode" => {
                self.mode = match v {
                    "caller" | "0" => Mode::Caller,
                    "listener" | "1" => Mode::Listener,
                    "rendezvous" | "2" => Mode::Rendezvous,
                    _ => return Err(invalid()),
                }
            }
            "passphrase" => {
                self.passphrase = match v.len() {
                    0 => None,
                    10..=79 => Some(v.to_string()),
                    // (without the text itself)
                    _ => return Err(Error::arg(format!("{name}: the passphrase must have 10 to 79 characters"))),
                }
            }
            "pbkeylen" => {
                self.key_len = match int()? {
                    0 => None,
                    n @ (16 | 24 | 32) => Some(n as usize),
                    _ => return Err(invalid()),
                }
            }
            "cryptomode" => {
                self.crypto = match v {
                    "auto" | "0" => None,
                    "ctr" | "1" => Some(Crypto::Ctr),
                    "gcm" | "2" => Some(Crypto::Gcm),
                    _ => return Err(invalid()),
                }
            }
            "max_callers" => {
                self.max_callers = int()?.try_into().ok().filter(|n| (1..=1000).contains(n)).ok_or_else(invalid)?
            }
            "localaddr" => self.local_addr = Some(v.parse().map_err(|_| invalid())?),
            "localport" => self.local_port = Some(v.parse().ok().filter(|p| *p != 0).ok_or_else(invalid)?),
            "ipv6only" => self.ipv6_only = some()?.map(|n| n != 0),
            "enforced_encryption" => self.enforced_encryption = flag()?,
            "streamid" | "srt_streamid" => {
                if v.len() > 512 {
                    return Err(Error::arg(format!("{name}: the stream id is longer than 512 characters")));
                }
                self.stream_id = v.to_string();
            }
            "latency" | "rcvlatency" | "peerlatency" => {
                if let Some(d) = us()? {
                    if d.as_millis() > 0xffff {
                        return Err(invalid());
                    }
                    if k != "peerlatency" {
                        self.rcv_latency = d;
                    }
                    if k != "rcvlatency" {
                        self.peer_latency = d;
                    }
                }
            }
            "connect_timeout" => self.connect_timeout = some()?.map_or(self.connect_timeout, Duration::from_millis),
            "listen_timeout" => self.listen_timeout = us()?,
            "timeout" | "rw_timeout" => self.rw_timeout = us()?.filter(|d| !d.is_zero()),
            "payload_size" | "pkt_size" => {
                if let Some(n) = some()?.filter(|n| *n > 0) {
                    self.payload = usize::try_from(n).ok().filter(|n| *n <= MAX_PAYLOAD).ok_or_else(invalid)?;
                }
            }
            "mss" => {
                if let Some(n) = some()? {
                    self.mss = usize::try_from(n).ok().filter(|n| (76..=1500).contains(n)).ok_or_else(invalid)?;
                }
            }
            "ffs" => {
                if let Some(n) = some()? {
                    self.window = (n as usize).clamp(32, 1 << 20);
                }
            }
            "rcvbuf" => {
                if let Some(n) = some()? {
                    self.window = (n as usize / (1500 - 28)).clamp(32, 1 << 20);
                }
            }
            "sndbuf" => {
                if let Some(n) = some()? {
                    self.send_window = (n as usize / (1500 - 28)).clamp(32, 1 << 20);
                }
            }
            "lossmaxttl" => self.loss_max_ttl = some()?.map(|n| n as usize),
            "maxbw" => self.max_bw = some()?,
            "inputbw" => self.input_bw = some()?.unwrap_or(0),
            "oheadbw" => self.overhead = some()?.unwrap_or(25).clamp(5, 100),
            "tlpktdrop" => self.drop_late = flag()?,
            "snddropdelay" => self.send_drop_delay = us()?,
            "nakreport" => self.periodic_nak = flag()?,
            "linger" => self.linger = some()?.map(Duration::from_secs),
            "kmrefreshrate" => self.key_refresh = some()?.filter(|n| *n > 0).unwrap_or(self.key_refresh),
            "kmpreannounce" => self.key_announce = some()?.filter(|n| *n > 0).unwrap_or(self.key_announce),
            "minversion" => {
                let hex = v.strip_prefix("0x").and_then(|h| u32::from_str_radix(h, 16).ok());
                self.min_version = hex.map_or_else(|| int().map(|n| n as u32), Ok)?;
            }
            "iptos" => self.tos = some()?.map(|n| n as u32 & 0xff),
            "ipttl" => self.ttl = some()?.map(|n| n.clamp(1, 255) as u32),
            "recv_buffer_size" => self.recv_buffer = some()?.map(|n| n as usize),
            "send_buffer_size" => self.send_buffer = some()?.map(|n| n as usize),
            "transtype" | "smoother" => match v {
                "live" | "0" => {}
                "file" | "1" => return missing("the file mode"),
                _ => return Err(invalid()),
            },
            "messageapi" if !flag()? => return missing("the buffer mode (messageapi=0)"),
            "tsbpd" if !flag()? => return missing("delivery without timestamps (tsbpd=0)"),
            "packetfilter" if !v.is_empty() => return missing("the packet filter (FEC)"),
            "messageapi" | "tsbpd" | "packetfilter" => {}
            _ if in_url => warning!("{name}: unknown srt option '{k}' ignored"),
            // (the dictionary also has the options of the format)
            _ => {}
        }
        Ok(())
    }

    /// Bytes per second that may be sent; `measured` is the rate of the input.
    pub fn rate(&self, measured: u64) -> u64 {
        // "infinite" is a gigabit for SRT
        const MOST: u64 = 125_000_000;
        match self.max_bw {
            None => MOST,
            Some(0) => {
                let input = if self.input_bw > 0 { self.input_bw } else { measured };
                match input {
                    0 => MOST,
                    n => (n * (100 + self.overhead) / 100).max(20_000),
                }
            }
            Some(n) => n,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(url: &str, pairs: &[(&str, &str)]) -> Result<SrtOptions> {
        let mut o = Options::new();
        for (k, v) in pairs {
            o.set(*k, *v);
        }
        SrtOptions::parse(url, &o)
    }

    #[test]
    fn urls_and_options() {
        let o = parse(
            "srt://host:9000?mode=listener&latency=200000&passphrase=a%20long+secret%21&pbkeylen=32",
            &[("mode", "caller"), ("connect_timeout", "500"), ("payload_size", "1456"), ("preset", "x")],
        )
        .unwrap();
        assert_eq!((o.host.as_str(), o.port, o.mode, o.key_len), ("host", 9000, Mode::Listener, Some(32)));
        assert_eq!(o.passphrase.as_deref(), Some("a long secret!"));
        assert_eq!((o.rcv_latency, o.peer_latency), (Duration::from_millis(200), Duration::from_millis(200)));
        // (room for the tag, if the caller wants AES-GCM)
        assert_eq!((o.connect_timeout, o.payload), (Duration::from_millis(500), 1440));
        let o = parse("srt://[::1]:9000?streamid=#!::r=a/b,m=publish", &[("latency", "-1")]).unwrap();
        assert_eq!((o.host.as_str(), o.stream_id.as_str()), ("::1", "#!::r=a/b,m=publish"));
        assert_eq!((o.rcv_latency, o.payload), (Duration::from_millis(120), 1316));
        assert!(parse("srt://:9000", &[("mode", "listener")]).unwrap().host.is_empty());
        for bad in [
            "srt://host",
            "srt://host:0",
            "srt://:9000",
            "srt://h:1?mode=x",
            "srt://:1?mode=rendezvous",
            "srt://h:1?max_callers=2",
            "srt://h:1?mode=listener&max_callers=0",
            "srt://h:1?cryptomode=3",
            "srt://h:1?cryptomode=2&passphrase=0123456789&payload_size=1450",
            "srt://h:1?transtype=file",
            "srt://h:1?passphrase=short",
            "srt://h:1?pbkeylen=17",
            "srt://h:1?latency=soon",
            "srt://h:1?payload_size=1457",
            "srt://h:1?mss=1000",
        ] {
            assert!(parse(bad, &[]).is_err(), "{bad}");
        }
        let e = parse("srt://h:1?passphrase=short", &[]).err().unwrap().to_string();
        assert!(!e.contains("=short"), "{e}");
    }

    #[test]
    fn rates() {
        let rate = |q: &str, measured| parse(&format!("srt://h:1?{q}"), &[]).unwrap().rate(measured);
        assert_eq!(rate("", 1), 125_000_000);
        assert_eq!(rate("maxbw=1000000", 1), 1_000_000);
        assert_eq!(rate("maxbw=0&inputbw=1000000", 1), 1_250_000);
        assert_eq!(rate("maxbw=0&oheadbw=50", 200_000), 300_000);
    }
}
