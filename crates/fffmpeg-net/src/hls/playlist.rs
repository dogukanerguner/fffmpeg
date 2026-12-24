//! M3U8 playlist parsing (RFC 8216): master and media playlists.
use crate::url::resolve;
use std::sync::Arc;

/// `#EXT-X-KEY` in effect for a segment.
#[derive(Clone, Debug, PartialEq)]
pub struct Key {
    /// `AES-128`, `SAMPLE-AES`, ... (`NONE` is represented by the absence of a key).
    pub method: String,
    /// Absolute key URL.
    pub uri: String,
    pub iv: Option<[u8; 16]>,
}

/// `#EXT-X-MAP`: the initialization section of fragmented MP4 segments.
#[derive(Clone, Debug, PartialEq)]
pub struct Map {
    pub uri: String,
    /// `(offset, length)`
    pub byterange: Option<(u64, u64)>,
    pub key: Option<Arc<Key>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// Absolute URL / path.
    pub uri: String,
    /// Seconds.
    pub duration: f64,
    /// `(offset, length)`
    pub byterange: Option<(u64, u64)>,
    pub key: Option<Arc<Key>>,
    pub map: Option<Arc<Map>>,
    /// `#EXT-X-DISCONTINUITY` precedes this segment.
    pub discontinuity: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MediaPlaylist {
    pub target_duration: f64,
    /// Media sequence number of `segments[0]`.
    pub media_sequence: u64,
    pub endlist: bool,
    /// `VOD` or `EVENT`, when declared.
    pub playlist_type: Option<String>,
    pub segments: Vec<Segment>,
}

impl MediaPlaylist {
    pub fn total_duration(&self) -> f64 {
        self.segments.iter().map(|s| s.duration).sum()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Variant {
    pub bandwidth: u64,
    pub uri: String,
    pub codecs: String,
    pub resolution: Option<(u32, u32)>,
    /// `AUDIO="group"` reference.
    pub audio: Option<String>,
    pub subtitles: Option<String>,
}

/// `#EXT-X-MEDIA`
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rendition {
    /// `AUDIO`, `VIDEO`, `SUBTITLES`, `CLOSED-CAPTIONS`
    pub kind: String,
    pub group_id: String,
    pub name: String,
    pub language: Option<String>,
    pub default: bool,
    pub autoselect: bool,
    /// Absolute URL; `None` when the rendition is muxed into the variant itself.
    pub uri: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MasterPlaylist {
    pub variants: Vec<Variant>,
    pub renditions: Vec<Rendition>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Playlist {
    Master(MasterPlaylist),
    Media(MediaPlaylist),
}

/// Split an attribute list (`A=1,B="x,y",C=0x1F`) into `(name, value)` with quotes removed.
pub fn parse_attributes(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && (b[i] == b',' || b[i].is_ascii_whitespace()) {
            i += 1;
        }
        let k0 = i;
        while i < b.len() && b[i] != b'=' && b[i] != b',' {
            i += 1;
        }
        let key = s[k0..i].trim().to_string();
        if i >= b.len() || b[i] == b',' {
            if !key.is_empty() {
                out.push((key, String::new()));
            }
            continue;
        }
        i += 1; // '='
        let value = if i < b.len() && b[i] == b'"' {
            i += 1;
            let v0 = i;
            while i < b.len() && b[i] != b'"' {
                i += 1;
            }
            let v = s[v0..i].to_string();
            i = (i + 1).min(b.len());
            v
        } else {
            let v0 = i;
            while i < b.len() && b[i] != b',' {
                i += 1;
            }
            s[v0..i].trim().to_string()
        };
        if !key.is_empty() {
            out.push((key, value));
        }
    }
    out
}

fn attr<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

fn parse_iv(s: &str) -> Option<[u8; 16]> {
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    if hex.is_empty() || hex.len() > 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let padded = format!("{hex:0>32}");
    let mut iv = [0u8; 16];
    for (i, o) in iv.iter_mut().enumerate() {
        *o = u8::from_str_radix(&padded[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(iv)
}

/// `<n>[@<o>]` → `(offset, length)`; a missing offset continues after `prev_end`.
fn parse_byterange(s: &str, prev_end: u64) -> Option<(u64, u64)> {
    let (n, o) = match s.split_once('@') {
        Some((n, o)) => (n, Some(o)),
        None => (s, None),
    };
    let len = n.trim().parse::<u64>().ok()?;
    let off = match o {
        Some(o) => o.trim().parse::<u64>().ok()?,
        None => prev_end,
    };
    Some((off, len))
}

/// Does this text look like an HLS playlist at all?
pub fn is_playlist(text: &str) -> bool {
    text.trim_start_matches('\u{feff}').trim_start().starts_with("#EXTM3U")
}

/// Parse a playlist. `base` is the URL or path it was loaded from (after redirects); every
/// URI in the result is resolved against it.
pub fn parse(text: &str, base: &str) -> Result<Playlist, String> {
    let text = text.trim_start_matches('\u{feff}');
    if !is_playlist(text) {
        return Err("not an HLS playlist (missing #EXTM3U)".into());
    }
    let mut master = MasterPlaylist::default();
    let mut media = MediaPlaylist::default();
    let mut is_master = false;
    let mut pending_variant: Option<Variant> = None;
    let mut dur: Option<f64> = None;
    let mut byterange: Option<(u64, u64)> = None;
    let mut prev_range_end = 0u64;
    let mut key: Option<Arc<Key>> = None;
    let mut map: Option<Arc<Map>> = None;
    let mut discontinuity = false;
    let mut media_tags = false;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(tag) = line.strip_prefix("#EXT") {
            let (name, value) = match tag.split_once(':') {
                Some((n, v)) => (n, v.trim()),
                None => (tag, ""),
            };
            match name {
                "INF" => {
                    let num = value.split(',').next().unwrap_or("").trim();
                    dur = Some(num.parse::<f64>().ok().filter(|d| d.is_finite() && *d >= 0.0).unwrap_or(0.0));
                    media_tags = true;
                }
                "-X-TARGETDURATION" => {
                    media.target_duration =
                        value.parse::<f64>().ok().filter(|d| d.is_finite() && *d > 0.0).unwrap_or(0.0);
                    media_tags = true;
                }
                "-X-MEDIA-SEQUENCE" => {
                    media.media_sequence = value.parse().unwrap_or(0);
                    media_tags = true;
                }
                "-X-ENDLIST" => {
                    media.endlist = true;
                    media_tags = true;
                }
                "-X-PLAYLIST-TYPE" => media.playlist_type = Some(value.to_ascii_uppercase()),
                "-X-DISCONTINUITY" => discontinuity = true,
                "-X-BYTERANGE" => byterange = parse_byterange(value, prev_range_end),
                "-X-KEY" => {
                    let a = parse_attributes(value);
                    let method = attr(&a, "METHOD").unwrap_or("NONE").to_ascii_uppercase();
                    key = if method == "NONE" {
                        None
                    } else {
                        Some(Arc::new(Key {
                            method,
                            uri: attr(&a, "URI").map(|u| resolve(base, u)).unwrap_or_default(),
                            iv: attr(&a, "IV").and_then(parse_iv),
                        }))
                    };
                }
                "-X-MAP" => {
                    let a = parse_attributes(value);
                    map = attr(&a, "URI").map(|u| {
                        Arc::new(Map {
                            uri: resolve(base, u),
                            byterange: attr(&a, "BYTERANGE").and_then(|r| parse_byterange(r, 0)),
                            key: key.clone(),
                        })
                    });
                }
                "-X-STREAM-INF" => {
                    is_master = true;
                    let a = parse_attributes(value);
                    let resolution = attr(&a, "RESOLUTION").and_then(|r| {
                        let (w, h) = r.split_once(['x', 'X'])?;
                        Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
                    });
                    pending_variant = Some(Variant {
                        bandwidth: attr(&a, "BANDWIDTH").and_then(|v| v.parse().ok()).unwrap_or(0),
                        uri: String::new(),
                        codecs: attr(&a, "CODECS").unwrap_or("").to_string(),
                        resolution,
                        audio: attr(&a, "AUDIO").map(str::to_string),
                        subtitles: attr(&a, "SUBTITLES").map(str::to_string),
                    });
                }
                "-X-MEDIA" => {
                    is_master = true;
                    let a = parse_attributes(value);
                    let yes = |n: &str| attr(&a, n).is_some_and(|v| v.eq_ignore_ascii_case("YES"));
                    master.renditions.push(Rendition {
                        kind: attr(&a, "TYPE").unwrap_or("").to_ascii_uppercase(),
                        group_id: attr(&a, "GROUP-ID").unwrap_or("").to_string(),
                        name: attr(&a, "NAME").unwrap_or("").to_string(),
                        language: attr(&a, "LANGUAGE").map(str::to_string),
                        default: yes("DEFAULT"),
                        autoselect: yes("AUTOSELECT"),
                        uri: attr(&a, "URI").filter(|u| !u.is_empty()).map(|u| resolve(base, u)),
                    });
                }
                _ => {}
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        // A URI line.
        if let Some(mut v) = pending_variant.take() {
            v.uri = resolve(base, line);
            master.variants.push(v);
            continue;
        }
        if let Some((off, len)) = byterange {
            prev_range_end = off + len;
        } else {
            prev_range_end = 0;
        }
        media.segments.push(Segment {
            uri: resolve(base, line),
            duration: dur.take().unwrap_or(0.0),
            byterange: byterange.take(),
            key: key.clone(),
            map: map.clone(),
            discontinuity: std::mem::take(&mut discontinuity),
        });
    }
    if is_master && !master.variants.is_empty() {
        return Ok(Playlist::Master(master));
    }
    if is_master && media.segments.is_empty() && !media_tags {
        return Err("the master playlist lists no variant streams".into());
    }
    Ok(Playlist::Media(media))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes() {
        let a =
            parse_attributes(r#"BANDWIDTH=1280000,CODECS="avc1.4d401f,mp4a.40.2",RESOLUTION=1280x720, AUDIO="aud""#);
        assert_eq!(attr(&a, "BANDWIDTH"), Some("1280000"));
        assert_eq!(attr(&a, "CODECS"), Some("avc1.4d401f,mp4a.40.2"));
        assert_eq!(attr(&a, "RESOLUTION"), Some("1280x720"));
        assert_eq!(attr(&a, "audio"), Some("aud"));
        assert_eq!(parse_attributes(""), vec![]);
        assert_eq!(parse_attributes("FLAG,K=V"), vec![("FLAG".into(), "".into()), ("K".into(), "V".into())]);
    }

    #[test]
    fn media_playlist() {
        let text = "#EXTM3U\n#EXT-X-VERSION:6\n#EXT-X-TARGETDURATION:4\n#EXT-X-MEDIA-SEQUENCE:17\n\
            #EXT-X-PLAYLIST-TYPE:VOD\n#EXT-X-MAP:URI=\"init.mp4\",BYTERANGE=\"720@0\"\n\
            #EXTINF:4.000,title, with comma\nseg17.m4s\n\
            #EXT-X-KEY:METHOD=AES-128,URI=\"https://keys.example/k1\",IV=0x000102030405060708090a0b0c0d0e0f\n\
            #EXT-X-DISCONTINUITY\n#EXTINF:3.5,\n#EXT-X-BYTERANGE:1000@200\nall.m4s\n\
            #EXTINF:2,\n#EXT-X-BYTERANGE:500\nall.m4s\n\
            #EXT-X-KEY:METHOD=NONE\n#EXTINF:1\r\n/abs/last.m4s?x=1\r\n#EXT-X-ENDLIST\n";
        let Playlist::Media(p) = parse(text, "http://h/dir/list.m3u8").unwrap() else { panic!("not media") };
        assert_eq!((p.target_duration, p.media_sequence, p.endlist), (4.0, 17, true));
        assert_eq!(p.playlist_type.as_deref(), Some("VOD"));
        assert_eq!(p.segments.len(), 4);
        assert_eq!(p.total_duration(), 10.5);
        let s = &p.segments;
        assert_eq!(s[0].uri, "http://h/dir/seg17.m4s");
        assert_eq!(s[0].duration, 4.0);
        assert!(s[0].key.is_none() && !s[0].discontinuity && s[0].byterange.is_none());
        let m = s[0].map.as_ref().unwrap();
        assert_eq!((m.uri.as_str(), m.byterange), ("http://h/dir/init.mp4", Some((0, 720))));
        let k = s[1].key.as_ref().unwrap();
        assert_eq!((k.method.as_str(), k.uri.as_str()), ("AES-128", "https://keys.example/k1"));
        assert_eq!(k.iv.unwrap()[..4], [0, 1, 2, 3]);
        assert_eq!(k.iv.unwrap()[15], 15);
        assert!(s[1].discontinuity);
        assert_eq!(s[1].byterange, Some((200, 1000)));
        assert_eq!(s[2].byterange, Some((1200, 500)));
        assert!(Arc::ptr_eq(s[1].key.as_ref().unwrap(), s[2].key.as_ref().unwrap()));
        assert!(s[3].key.is_none());
        assert_eq!(s[3].uri, "http://h/abs/last.m4s?x=1");
    }

    #[test]
    fn master_playlist() {
        let text = "#EXTM3U\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"English\",LANGUAGE=\"en\",DEFAULT=YES,AUTOSELECT=YES,URI=\"audio/en.m3u8\"\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"Muxed\",DEFAULT=NO\n\
            #EXT-X-STREAM-INF:BANDWIDTH=800000,RESOLUTION=640x360,CODECS=\"avc1.4d401e,mp4a.40.2\",AUDIO=\"aud\"\nlow/index.m3u8\n\
            #EXT-X-STREAM-INF:PROGRAM-ID=1,BANDWIDTH=2500000\n\n# comment\nhigh/index.m3u8\n";
        let Playlist::Master(m) = parse(text, "/data/master.m3u8").unwrap() else { panic!("not master") };
        assert_eq!(m.variants.len(), 2);
        assert_eq!(m.variants[0].uri, "/data/low/index.m3u8");
        assert_eq!(m.variants[0].resolution, Some((640, 360)));
        assert_eq!(m.variants[0].audio.as_deref(), Some("aud"));
        assert_eq!((m.variants[1].bandwidth, m.variants[1].uri.as_str()), (2_500_000, "/data/high/index.m3u8"));
        assert_eq!(m.renditions.len(), 2);
        assert_eq!(m.renditions[0].uri.as_deref(), Some("/data/audio/en.m3u8"));
        assert!(m.renditions[0].default && m.renditions[0].language.as_deref() == Some("en"));
        assert!(m.renditions[1].uri.is_none());
    }

    #[test]
    fn rejects_non_playlists_and_handles_bom() {
        assert!(parse("hello", "x").is_err());
        assert!(parse("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\n", "x").is_err());
        let Playlist::Media(p) = parse("\u{feff}#EXTM3U\n#EXTINF:1,\na.ts\n", "x").unwrap() else { panic!() };
        assert_eq!(p.segments.len(), 1);
        assert!(!p.endlist);
        assert_eq!(parse_iv("0x1"), Some([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));
        assert_eq!(parse_iv("12"), None);
    }
}
