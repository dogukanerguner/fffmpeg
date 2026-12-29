//! Keeps secrets out of what is printed: the stream key of `rtmp://` URLs, user names and
//! passwords in any URL, the pass phrase and stream id of `srt://`.
use std::borrow::Cow;
use std::sync::RwLock;

const HIDDEN: &str = "***";
/// Values of a URL's query (or of an option list) that open doors.
const SECRET_KEYS: [&str; 8] = [
    "passphrase=",
    "streamid=",
    "srt_streamid=",
    "rtmp_playpath=",
    "rtmp_conn=",
    // (in the addresses of cameras)
    "password=",
    "passwd=",
    "pwd=",
];
/// Command line options with a secret for a value.
const SECRET_OPTIONS: [&str; 9] = [
    "ice_server",
    "password",
    "passphrase",
    "streamid",
    "srt_streamid",
    "rtmp_playpath",
    "rtmp_conn",
    "rtmp_subscribe",
    "authorization",
];

/// What is known to be secret, see [`secret`].
static KNOWN: RwLock<Vec<String>> = RwLock::new(Vec::new());
/// From this length on a secret is masked wherever it stands alone; a shorter one (`key`,
/// `test`) could be an ordinary word and is masked in messages about RTMP only.
const DISTINCT: usize = 8;

/// From now on `text` is masked in everything that is printed: a server may repeat a stream
/// key in its answers, without the URL around it.
pub fn secret(text: &str) {
    let mut known = KNOWN.write().unwrap_or_else(|e| e.into_inner());
    if !text.is_empty() && !known.iter().any(|k| k == text) {
        known.push(text.to_string());
        // (a key may contain another one)
        known.sort_by_key(|k| std::cmp::Reverse(k.len()));
    }
}

/// `text` without the words `secrets`.
fn hide_words<'a>(text: &'a str, secrets: &[String]) -> Cow<'a, str> {
    let mut text = Cow::Borrowed(text);
    let about_rtmp = text.contains("rtmp");
    for s in secrets.iter().filter(|s| s.len() >= DISTINCT || about_rtmp) {
        if !text.contains(s.as_str()) {
            continue;
        }
        let mut out = String::with_capacity(text.len());
        let mut rest = &text[..];
        while let Some(i) = rest.find(s.as_str()) {
            let (head, tail) = (&rest[..i], &rest[i + s.len()..]);
            let part_of_word = head.chars().next_back().is_some_and(char::is_alphanumeric)
                || tail.chars().next().is_some_and(char::is_alphanumeric);
            out.push_str(head);
            out.push_str(if part_of_word { s } else { HIDDEN });
            rest = tail;
        }
        out.push_str(rest);
        text = Cow::Owned(out);
    }
    text
}

/// Does a URL inside a message end here?
fn ends_url(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\'' | '"' | '|' | '`')
}

/// `text` with secrets replaced by `***`. Doing it twice changes nothing more.
pub fn redact(text: &str) -> Cow<'_, str> {
    let urls = redact_urls(text);
    let known = KNOWN.read().unwrap_or_else(|e| e.into_inner());
    match urls {
        _ if known.is_empty() => urls,
        Cow::Borrowed(t) => hide_words(t, &known),
        Cow::Owned(t) => Cow::Owned(hide_words(&t, &known).into_owned()),
    }
}

fn redact_urls(text: &str) -> Cow<'_, str> {
    if !text.contains("://") && !SECRET_KEYS.iter().any(|k| text.contains(k)) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("://") {
        let scheme_at = rest[..at].rfind(|c: char| !c.is_ascii_alphanumeric()).map_or(0, |i| {
            // (a character that is not alphanumeric, of whatever length)
            i + rest[i..].chars().next().map_or(1, char::len_utf8)
        });
        let scheme = rest[scheme_at..at].to_ascii_lowercase();
        out.push_str(&rest[..at + 3]);
        let tail = &rest[at + 3..];
        let end = tail.find(ends_url).unwrap_or(tail.len());
        // `<url>: message`
        let url = tail[..end].trim_end_matches([':', ',', ')', ';']);
        push_url(&mut out, url, scheme.starts_with("rtmp"));
        rest = &tail[url.len()..];
    }
    out.push_str(rest);
    for key in SECRET_KEYS {
        out = hide_values(out, key);
    }
    Cow::Owned(out)
}

/// A URL from behind its `://`.
fn push_url(out: &mut String, url: &str, rtmp: bool) {
    let (authority, path) = url.split_at(url.find(['/', '?']).unwrap_or(url.len()));
    match authority.rsplit_once('@') {
        Some((user, host)) if !user.is_empty() => {
            out.push_str(HIDDEN);
            out.push('@');
            out.push_str(host);
        }
        _ => out.push_str(authority),
    }
    if !rtmp {
        // a password may contain a slash, then the split above was too early
        match path.split('?').next().unwrap_or("").rsplit_once('@').filter(|_| authority.contains(':')) {
            Some((head, _)) if authority.rsplit_once(':').is_some_and(|(_, p)| p.parse::<u16>().is_err()) => {
                out.truncate(out.len() - authority.len());
                out.push_str(HIDDEN);
                out.push_str(&path[head.len()..]);
            }
            _ => out.push_str(path),
        }
        return;
    }
    // Everything behind the application is, or may contain, the key. A name alone may be
    // one too.
    let Some(app_and_key) = path.strip_prefix('/') else {
        out.push_str(if path.is_empty() { "" } else { "?***" });
        return;
    };
    out.push('/');
    match app_and_key.find(['/', '?']) {
        Some(i) => {
            out.push_str(&app_and_key[..=i]);
            if app_and_key.len() > i + 1 {
                out.push_str(HIDDEN);
            }
        }
        None if app_and_key.is_empty() => {}
        None => out.push_str(HIDDEN),
    }
}

fn hide_values(text: String, key: &str) -> String {
    if !text.contains(key) {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = &text[..];
    while let Some(i) = rest.find(key) {
        let (head, tail) = rest.split_at(i + key.len());
        out.push_str(head);
        out.push_str(HIDDEN);
        rest = &tail[tail.find(|c| ends_url(c) || c == '&').unwrap_or(tail.len())..];
    }
    out.push_str(rest);
    out
}

/// The arguments of a command line, for a log: URLs as above, and the values of options
/// that are secrets themselves.
pub fn arguments(args: &[String]) -> Vec<String> {
    let mut hide = false;
    args.iter()
        .map(|a| {
            let secret = std::mem::replace(&mut hide, false);
            let name = a.strip_prefix('-').map(|n| n.split(':').next().unwrap_or(n));
            hide = name.is_some_and(|n| SECRET_OPTIONS.contains(&n));
            if secret {
                HIDDEN.to_string()
            } else {
                // an argument is one URL whatever characters it has
                match a.split_once("://") {
                    Some((s, _)) if s.to_ascii_lowercase().starts_with("rtmp") => {
                        redact(&a.replace(ends_url, "_")).into_owned()
                    }
                    _ => redact(a).into_owned(),
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls() {
        for (text, shown) in [
            ("nothing here", "nothing here"),
            ("rtmp://a.rtmp.youtube.com/live2/abcd-efgh", "rtmp://a.rtmp.youtube.com/live2/***"),
            ("Output #0, flv, to 'rtmps://h:443/rtmp/FB-1?a=b&c=d':", "Output #0, flv, to 'rtmps://h:443/rtmp/***':"),
            ("rtmp://h/app/inst/key: Connection refused", "rtmp://h/app/***: Connection refused"),
            ("rtmp://h/key", "rtmp://h/***"),
            ("rtmp://h/app/", "rtmp://h/app/"),
            ("rtmp://h", "rtmp://h"),
            ("rtmp://h?x=secret", "rtmp://h?***"),
            ("rtmp://h/app?token=secret", "rtmp://h/app?***"),
            ("RTMP://user:pass@h/app/key", "RTMP://***@h/app/***"),
            ("[f=flv]rtmp://h/a/k1|[f=flv]rtmp://i/b/k2|x.mp4", "[f=flv]rtmp://h/a/***|[f=flv]rtmp://i/b/***|x.mp4"),
            ("http://h/a/b?c=d", "http://h/a/b?c=d"),
            ("https://u:p@h/a: 404", "https://***@h/a: 404"),
            ("https://u:p/w@h/a", "https://***@h/a"),
            (
                "srt://h:1?mode=caller&passphrase=secret12345&latency=1",
                "srt://h:1?mode=caller&passphrase=***&latency=1",
            ),
            ("srt://h:1?streamid=publish:x:user:pw", "srt://h:1?streamid=***"),
            ("rtsp://me:x@cam:554/a?user=me&password=x1&ch=1", "rtsp://***@cam:554/a?user=me&password=***&ch=1"),
            ("é://x rtmp://h/a/ключ é", "é://x rtmp://h/a/*** é"),
        ] {
            let r = redact(text);
            assert_eq!(r, shown);
            assert_eq!(redact(&r), shown, "a second time");
        }
    }

    #[test]
    fn known_secrets() {
        let k = ["abcd-efgh-1234".to_string(), "key".to_string()];
        let h = |t: &str| hide_words(t, &k).into_owned();
        assert_eq!(
            h("rtmp: received onStatus: abcd-efgh-1234 is now published"),
            "rtmp: received onStatus: *** is now published"
        );
        assert_eq!(h("Start: abcd-efgh-1234"), "Start: ***");
        assert_eq!(h("rtmp: 'key' refused, no keyframe"), "rtmp: '***' refused, no keyframe");
        assert_eq!(h("a key frame"), "a key frame");
    }

    #[test]
    fn command_lines() {
        let args: Vec<String> =
            ["-i", "a b.mp4", "-rtmp_playpath", "key", "-f", "flv", "rtmp://h/app/my 'key"].map(String::from).into();
        assert_eq!(
            arguments(&args),
            ["-i", "a b.mp4", "-rtmp_playpath", "***", "-f", "flv", "rtmp://h/app/***"].map(String::from)
        );
    }
}
