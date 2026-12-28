//! RTMP URLs and options, with ffmpeg's names and meanings.
use super::amf::Amf;
use crate::link::LinkOptions;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{Error, Options, Result};
use std::time::Duration;

/// `rtmp[s]://host[:port]/app/playpath`, taken apart.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub app: String,
    /// The stream name or key (a secret when publishing: never in messages).
    pub playpath: String,
    /// The `tcUrl` of the connect command.
    pub tcurl: String,
    /// User name and password, as they are written in the URL.
    pub user: Option<(String, String)>,
}

impl Target {
    /// For messages: everything but the stream key.
    pub fn shown(&self) -> String {
        let host = bracketed(&self.host);
        let scheme = if self.tls { "rtmps" } else { "rtmp" };
        format!("{scheme}://{host}:{}/{}", self.port, self.shown_app())
    }

    /// The application for messages. Without a stream name it may be the key itself.
    pub fn shown_app(&self) -> String {
        match (self.app.as_str(), self.playpath.as_str()) {
            ("", "") => String::new(),
            (_, "") => "***".to_string(),
            (app, _) => format!("{}/***", app.split('?').next().unwrap_or("")),
        }
    }
}

fn bracketed(host: &str) -> String {
    if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}

/// `-rtmp_live`: what to ask the server for when playing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Live {
    Any,
    Now,
    Recorded,
}

#[derive(Clone, Debug)]
pub struct RtmpOptions {
    pub target: Target,
    pub listen: bool,
    /// How long to wait for the peer in listen mode.
    pub listen_timeout: Option<Duration>,
    /// Limit for connecting and for every wait on the connection.
    pub rw_timeout: Option<Duration>,
    /// Unset: on.
    pub tcp_nodelay: Option<bool>,
    pub flashver: Option<String>,
    pub live: Live,
    pub buffer_ms: u32,
    pub page_url: Option<String>,
    pub swf_url: Option<String>,
    pub subscribe: Option<String>,
    /// `-rtmp_conn`: values that follow the connect command.
    pub conn: Vec<Amf>,
    /// `-rtmp_enhanced_codecs`: FourCCs named in the connect command.
    pub fourccs: Vec<String>,
    /// For the TLS configuration.
    pub tls: Options,
}

impl RtmpOptions {
    pub fn link(&self) -> LinkOptions {
        LinkOptions {
            rw_timeout: self.rw_timeout,
            listen_timeout: self.listen_timeout,
            tcp_nodelay: self.tcp_nodelay,
            tls: self.tls.clone(),
        }
    }
}

fn bad(what: impl std::fmt::Display) -> Error {
    Error::arg(format!("rtmp: {what}"))
}

fn int(options: &Options, key: &str) -> Result<Option<i64>> {
    let Some(v) = options.get(key).map(str::trim) else { return Ok(None) };
    v.parse()
        .ok()
        .or_else(|| parse_size(v).map(|x| x as i64))
        .map(Some)
        .ok_or_else(|| bad(format_args!("invalid value '{v}' for option '{key}'")))
}

fn text(options: &Options, key: &str) -> Option<String> {
    options.get(key).filter(|v| !v.is_empty()).map(str::to_string)
}

/// Split the path of an RTMP URL into application and stream name.
///
/// One element is the application. With two, the second one is the stream. With more, the
/// first two are the application (`app/instance`) and the rest is the stream, unless the
/// second element carries a stream type prefix (`mp4:dir/file`).
fn split_path(path: &str, app_given: bool) -> (String, String) {
    // A query may contain slashes; it belongs to what it follows.
    let query = path.find('?').unwrap_or(path.len());
    let Some(first) = path[..query].find('/') else {
        return if app_given { (String::new(), path.to_string()) } else { (path.to_string(), String::new()) };
    };
    if let Some(rest) = path.strip_prefix("ondemand/") {
        return ("ondemand".to_string(), rest.to_string());
    }
    let rest = &path[first + 1..query];
    let at = match (rest.find('/'), rest.find(':')) {
        (Some(slash), Some(colon)) if colon < slash => first,
        (Some(slash), _) => first + 1 + slash,
        (None, _) => first,
    };
    (path[..at].to_string(), path[at + 1..].to_string())
}

/// ffmpeg's names for files on a server: `x.flv` is the stream `x`, `x.mp4` and `x.f4v`
/// get the type prefix Flash servers want.
fn stream_name(name: String) -> String {
    let lower = name.to_ascii_lowercase();
    if name.contains(':') {
        name
    } else if lower.ends_with(".flv") {
        name[..name.len() - 4].to_string()
    } else if lower.ends_with(".mp4") || lower.ends_with(".f4v") {
        format!("mp4:{name}")
    } else {
        name
    }
}

pub fn parse_url(url: &str, options: &Options) -> Result<Target> {
    let (scheme, rest) = url.split_once("://").ok_or_else(|| bad("not an RTMP URL"))?;
    let tls = match scheme.to_ascii_lowercase().as_str() {
        "rtmp" => false,
        "rtmps" => true,
        _ => return Err(bad("not an RTMP URL")),
    };
    let (authority, path) = match rest.find(['/', '?']) {
        Some(i) => (&rest[..i], rest[i..].trim_start_matches('/')),
        None => (rest, ""),
    };
    let (user, authority) = match authority.rsplit_once('@') {
        Some((u, a)) => (Some(u.split_once(':').unwrap_or((u, ""))), a),
        None => (None, authority),
    };
    let user = user.map(|(name, password)| (name.to_string(), password.to_string()));
    let bad_port = || bad("invalid port in the URL");
    let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
        let (h, after) = v6.split_once(']').ok_or_else(|| bad("missing ']' in the address"))?;
        (h, after.strip_prefix(':'))
    } else {
        match authority.rsplit_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        }
    };
    let port = match port.filter(|p| !p.is_empty()) {
        Some(p) => p.parse::<u16>().ok().filter(|p| *p != 0).ok_or_else(bad_port)?,
        None if tls => 443,
        None => 1935,
    };
    let app = text(options, "rtmp_app");
    let (url_app, url_playpath) = split_path(path, app.is_some());
    let app = app.unwrap_or(url_app);
    let playpath = text(options, "rtmp_playpath").unwrap_or_else(|| stream_name(url_playpath));
    // servers repeat the name in their answers, with or without its query
    let (_, password) = user.as_ref().map_or(("", ""), |(n, p)| (n.as_str(), p.as_str()));
    for s in [playpath.as_str(), playpath.split('?').next().unwrap_or(""), password] {
        fffmpeg_core::redact::secret(s);
    }
    let tcurl = text(options, "rtmp_tcurl")
        .unwrap_or_else(|| format!("{}://{}:{port}/{app}", if tls { "rtmps" } else { "rtmp" }, bracketed(host)));
    Ok(Target { tls, host: host.to_string(), port, app, playpath, tcurl, user })
}

/// The value of `-rtmp_conn`: `B:1 S:text N:2 O:1 NS:name:text NN:name:3 O:0 Z:`. A type
/// letter with `N` in front is a named property of the object that is open.
fn parse_conn(s: &str) -> Result<Vec<Amf>> {
    /// An open object: the name it will have, and its members.
    type Open = (Option<String>, Vec<(String, Amf)>);
    let mut stack: Vec<Open> = Vec::new();
    let mut out = Vec::new();
    for item in s.split_whitespace() {
        let wrong = || bad(format_args!("rtmp_conn: cannot read '{item}'"));
        let (kind, rest) = item.split_once(':').ok_or_else(wrong)?;
        let (kind, name, value) = match kind.strip_prefix('N') {
            Some(k) if !k.is_empty() => {
                let (n, v) = rest.split_once(':').ok_or_else(wrong)?;
                (k, Some(n.to_string()), v)
            }
            _ => (kind, None, rest),
        };
        let v = match kind {
            "B" => Amf::Bool(!matches!(value, "0" | "FALSE" | "false")),
            "N" => Amf::Number(value.parse().map_err(|_| wrong())?),
            "S" => Amf::str(value),
            "Z" => Amf::Null,
            "O" if value == "1" => {
                stack.push((name, Vec::new()));
                continue;
            }
            "O" => {
                let (name, props) = stack.pop().ok_or_else(wrong)?;
                let object = Amf::Object(props);
                match (stack.last_mut(), name) {
                    (Some((_, p)), Some(n)) => p.push((n, object)),
                    (None, None) => out.push(object),
                    _ => return Err(wrong()),
                }
                continue;
            }
            _ => return Err(wrong()),
        };
        match (stack.last_mut(), name) {
            (Some((_, p)), Some(n)) => p.push((n, v)),
            (None, None) => out.push(v),
            _ => return Err(wrong()),
        }
    }
    if !stack.is_empty() {
        return Err(bad("rtmp_conn: an object is not closed (O:0)"));
    }
    Ok(out)
}

impl RtmpOptions {
    pub fn parse(url: &str, options: &Options) -> Result<RtmpOptions> {
        for k in ["rtmp_swfverify", "rtmp_swfhash", "rtmp_swfsize"] {
            if options.contains(k) {
                return Err(Error::unsupported(format!("rtmp: option '{k}' (SWF verification) is not supported")));
            }
        }
        let flag = |k: &str| int(options, k).map(|v| v.map(|v| v != 0));
        // ffmpeg: "Maximum timeout (in seconds) to wait for incoming connections. Implies listen."
        let wait = int(options, "timeout")?.filter(|t| *t >= 0);
        if let Some(t) = wait.filter(|t| *t >= 100_000) {
            crate::log::warning!(
                "rtmp: -timeout {t} means waiting {t} seconds for an incoming connection, as in ffmpeg; \
                 use -rw_timeout (microseconds) to limit network operations"
            );
        }
        let listen = flag("listen")?.or(flag("rtmp_listen")?).unwrap_or(false) || wait.is_some();
        let live = match options.get("rtmp_live") {
            None | Some("any" | "-2") => Live::Any,
            Some("live" | "-1") => Live::Now,
            Some("recorded") => Live::Recorded,
            Some(v) => match v.parse::<i64>() {
                Ok(n) if n >= 0 => Live::Recorded,
                Ok(_) => Live::Any,
                Err(_) => return Err(bad(format_args!("invalid value '{v}' for option 'rtmp_live'"))),
            },
        };
        let _ = int(options, "rtmp_flush_interval")?; // for RTMP over HTTP only
        let fourccs: Vec<String> = options
            .get("rtmp_enhanced_codecs")
            .unwrap_or("")
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if let Some(f) = fourccs.iter().find(|f| f.len() != 4) {
            return Err(bad(format_args!("rtmp_enhanced_codecs: '{f}' is not a FourCC (hvc1, av01, vp09, ...)")));
        }
        Ok(RtmpOptions {
            target: parse_url(url, options)?,
            listen,
            listen_timeout: wait.map(|s| Duration::from_secs(s as u64)),
            rw_timeout: int(options, "rw_timeout")?.filter(|t| *t > 0).map(|t| Duration::from_micros(t as u64)),
            tcp_nodelay: flag("tcp_nodelay")?,
            flashver: text(options, "rtmp_flashver"),
            live,
            buffer_ms: int(options, "rtmp_buffer")?.unwrap_or(3000).clamp(0, i32::MAX as i64) as u32,
            page_url: text(options, "rtmp_pageurl"),
            swf_url: text(options, "rtmp_swfurl"),
            subscribe: text(options, "rtmp_subscribe"),
            conn: parse_conn(options.get("rtmp_conn").unwrap_or(""))?,
            fourccs,
            tls: options.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(pairs: &[(&str, &str)]) -> Options {
        let mut o = Options::new();
        for (k, v) in pairs {
            o.set(*k, *v);
        }
        o
    }

    fn t(url: &str) -> (String, u16, String, String, String) {
        let t = parse_url(url, &Options::new()).unwrap();
        (t.host, t.port, t.app, t.playpath, t.tcurl)
    }

    #[test]
    fn urls() {
        let s = |a: &str, p: u16, b: &str, c: &str, d: &str| (a.into(), p, b.into(), c.into(), d.into());
        assert_eq!(
            t("rtmp://a.example.com/live2/KEY-1"),
            s("a.example.com", 1935, "live2", "KEY-1", "rtmp://a.example.com:1935/live2")
        );
        assert_eq!(t("rtmps://h/rtmp/K?s=1&a=b/c"), s("h", 443, "rtmp", "K?s=1&a=b/c", "rtmps://h:443/rtmp"));
        assert_eq!(t("RTMP://[::1]:19350/a/b/c/d"), s("::1", 19350, "a/b", "c/d", "rtmp://[::1]:19350/a/b"));
        assert_eq!(t("rtmp://h/vod/mp4:x/y.mp4"), s("h", 1935, "vod", "mp4:x/y.mp4", "rtmp://h:1935/vod"));
        assert_eq!(t("rtmp://h/a/b.mp4").3, "mp4:b.mp4");
        assert_eq!(t("rtmp://h/a/b/c.flv").3, "c");
        assert_eq!(t("rtmp://h/ondemand/x/y"), s("h", 1935, "ondemand", "x/y", "rtmp://h:1935/ondemand"));
        assert_eq!(t("rtmp://h/stream"), s("h", 1935, "stream", "", "rtmp://h:1935/stream"));
        assert_eq!(t("rtmp://h"), s("h", 1935, "", "", "rtmp://h:1935/"));
        for u in ["rtmp://h:0/a", "rtmp://h:99999/a", "rtmp://[::1/a", "http://h/a", "rtmp:h"] {
            assert!(parse_url(u, &Options::new()).is_err(), "{u}");
        }
        // options win over the URL
        let o = opts(&[("rtmp_app", "x/y"), ("rtmp_playpath", "k"), ("rtmp_tcurl", "rtmp://z/w")]);
        let r = parse_url("rtmp://h/a/b", &o).unwrap();
        assert_eq!((r.app.as_str(), r.playpath.as_str(), r.tcurl.as_str()), ("x/y", "k", "rtmp://z/w"));
        let r = parse_url("rtmp://h/key", &opts(&[("rtmp_app", "live")])).unwrap();
        assert_eq!((r.app.as_str(), r.playpath.as_str()), ("live", "key"));
        // user name and password go nowhere but into the authentication
        let r = parse_url("rtmp://joe:p%40:w@h:19/a/b", &Options::new()).unwrap();
        assert_eq!((r.host.as_str(), r.port, r.tcurl.as_str()), ("h", 19, "rtmp://h:19/a"));
        assert_eq!(r.user, Some(("joe".to_string(), "p%40:w".to_string())));
        assert_eq!(r.shown(), "rtmp://h:19/a/***");
        // the key is not shown
        assert_eq!(parse_url("rtmp://h/a/SECRET", &Options::new()).unwrap().shown(), "rtmp://h:1935/a/***");
        assert_eq!(parse_url("rtmp://h/SECRET", &Options::new()).unwrap().shown(), "rtmp://h:1935/***");
    }

    #[test]
    fn options() {
        let p = |pairs: &[(&str, &str)]| RtmpOptions::parse("rtmp://h/a/b", &opts(pairs));
        let d = p(&[]).unwrap();
        assert!(!d.listen && d.rw_timeout.is_none() && d.live == Live::Any && d.buffer_ms == 3000);
        assert!(p(&[("listen", "1")]).unwrap().listen && p(&[("rtmp_listen", "1")]).unwrap().listen);
        // as in ffmpeg, -timeout is about listening
        let o = p(&[("timeout", "7"), ("rw_timeout", "2500000")]).unwrap();
        assert!(o.listen);
        assert_eq!(o.listen_timeout, Some(Duration::from_secs(7)));
        assert_eq!(o.rw_timeout, Some(Duration::from_millis(2500)));
        assert!(!p(&[("timeout", "-1")]).unwrap().listen);
        assert_eq!(p(&[("rtmp_live", "live")]).unwrap().live, Live::Now);
        assert_eq!(p(&[("rtmp_live", "0")]).unwrap().live, Live::Recorded);
        assert_eq!(p(&[("rtmp_enhanced_codecs", "hvc1,av01")]).unwrap().fourccs, ["hvc1", "av01"]);
        for (k, v) in [
            ("rtmp_swfverify", "http://h/x.swf"),
            ("rtmp_live", "maybe"),
            ("rtmp_buffer", "x"),
            ("rtmp_enhanced_codecs", "hevc1"),
            ("rtmp_conn", "Q:1"),
            ("rtmp_conn", "O:1"),
            ("rtmp_conn", "NS:a:b"),
        ] {
            assert!(p(&[(k, v)]).is_err(), "{k} {v}");
        }
    }

    #[test]
    fn conn_values() {
        let v = parse_conn("B:1 S:auth O:1 NN:code:1.5 NS:flag:ok NO:in:1 NB:x:0 O:0 O:0 Z:").unwrap();
        assert_eq!(v[0], Amf::Bool(true));
        assert_eq!(v[1], Amf::str("auth"));
        assert_eq!(v[2].get("code"), Some(&Amf::Number(1.5)));
        assert_eq!(v[2].get("in").and_then(|o| o.get("x")), Some(&Amf::Bool(false)));
        assert_eq!(v[3], Amf::Null);
    }
}
