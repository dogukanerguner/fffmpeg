//! LRC lyrics (`.lrc`): `[mm:ss.xx]text` lines behind `[key:value]` tags.
//!
//! Read as one `text` subtitle stream in microseconds, like ffmpeg: a line lasts until
//! the next one starts, a line with several time stamps is repeated, the `offset` tag
//! shifts every line. Written from any text subtitle codec (as SubRip text): the
//! container's tags first, then one line per text line.
use crate::subtitles::{convert_packet, decode_text, is_text_subtitle, load_text};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Output, Packet,
    ProbeData, Rational, Result, Stream,
};

/// Tag names of the file and the metadata keys they stand for.
const TAGS: [(&str, &str); 7] = [
    ("ti", "title"),
    ("ar", "artist"),
    ("al", "album"),
    ("au", "author"),
    ("by", "creator"),
    ("re", "encoder"),
    ("ve", "encoder_version"),
];

/// `[mm:ss.xx]` at the start of `s`: microseconds and the bytes used. The minutes are
/// not limited to two digits and the fraction may have any length.
fn parse_stamp(s: &str) -> Option<(i64, usize)> {
    let b = s.as_bytes();
    if b.first() != Some(&b'[') {
        return None;
    }
    let mut i = 1;
    let neg = b.get(i) == Some(&b'-');
    if neg {
        i += 1;
    }
    let digits = |i: &mut usize| -> Option<i64> {
        let start = *i;
        let mut v = 0i64;
        while let Some(d) = b.get(*i).filter(|c| c.is_ascii_digit()) {
            v = v.saturating_mul(10).saturating_add((d - b'0') as i64);
            *i += 1;
        }
        (*i > start).then_some(v)
    };
    let minutes = digits(&mut i)?;
    if b.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let seconds = digits(&mut i)?;
    let mut micros = 0i64;
    if b.get(i) == Some(&b'.') {
        i += 1;
        let mut scale = 100_000i64;
        while let Some(d) = b.get(i).filter(|c| c.is_ascii_digit()) {
            micros += (d - b'0') as i64 * scale;
            scale /= 10;
            i += 1;
        }
    }
    // anything else up to the bracket (a third field, blanks) is not part of the time
    let close = s[i..].find(']').filter(|rel| !s[i..i + rel].contains(['[', ',']));
    let used = match close {
        Some(rel) => i + rel + 1,
        None => i,
    };
    let t = minutes.saturating_mul(60).saturating_add(seconds).saturating_mul(1_000_000).saturating_add(micros);
    Some((if neg { -t } else { t }, used))
}

/// `[key:value]` making up a whole line.
fn parse_tag(line: &str) -> Option<(&str, &str)> {
    let inner = line.strip_prefix('[')?.strip_suffix(']')?;
    let (k, v) = inner.split_once(':')?;
    let k = k.trim();
    (!k.is_empty() && !k.contains(['[', ']']) && k.bytes().any(|c| c.is_ascii_alphabetic())).then_some((k, v.trim()))
}

pub fn probe(p: &ProbeData) -> u32 {
    let text = decode_text(&p.buf[..p.buf.len().min(4096)]);
    // The first line with anything on it is a time stamp or a tag.
    let Some(first) = text.lines().map(str::trim).find(|l| !l.is_empty()) else { return 0 };
    if parse_stamp(first).is_some_and(|(_, used)| first.as_bytes().get(used - 1) == Some(&b']')) {
        return 50;
    }
    match parse_tag(first) {
        Some((k, _)) if k.bytes().all(|c| c.is_ascii_lowercase()) && k.len() <= 8 => 50,
        _ => 0,
    }
}

struct LrcDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    /// (start in microseconds, text), sorted by start.
    lines: Vec<(i64, String)>,
    next: usize,
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let text = load_text(&mut input)?;
    let mut metadata = Metadata::new();
    let mut lines: Vec<(i64, String)> = Vec::new();
    let mut offset = 0i64;
    for raw in text.split('\n') {
        let line = raw.trim_end_matches('\r').trim_start();
        let mut rest = line;
        let mut stamps: Vec<i64> = Vec::new();
        while let Some((t, used)) = parse_stamp(rest) {
            stamps.push(t);
            rest = &rest[used..];
        }
        if stamps.is_empty() {
            // a tag, or something that is not a lyrics line at all
            if let Some((k, v)) = parse_tag(line.trim_end()) {
                if k.eq_ignore_ascii_case("offset") {
                    offset = v.parse::<i64>().unwrap_or(0);
                } else if !v.is_empty() {
                    let key = TAGS.iter().find(|(t, _)| *t == k).map_or(k, |(_, m)| *m);
                    metadata.set(key, v);
                }
            }
            continue;
        }
        if lines.len() + stamps.len() > 4_000_000 {
            return Err(Error::invalid("lrc: too many lines"));
        }
        let body = rest.trim_start();
        for t in stamps {
            lines.push((t, body.to_string()));
        }
    }
    if lines.is_empty() && metadata.is_empty() && !text.trim().is_empty() {
        return Err(Error::invalid("lrc: no lyrics found"));
    }
    // (ffmpeg takes the offset in the stream's own unit)
    for l in &mut lines {
        l.0 = l.0.saturating_sub(offset);
    }
    lines.sort_by_key(|l| l.0); // stable: the file's order for equal times
    let mut params = CodecParameters::new(CodecId::Text);
    params.media_type = MediaType::Subtitle;
    let mut st = Stream::new(0, params, Rational::MICROS);
    st.start_time = lines.first().map(|l| l.0);
    st.nb_frames = Some(lines.len() as u64);
    Ok(Box::new(LrcDemuxer { streams: vec![st], metadata, lines, next: 0 }))
}

impl Demuxer for LrcDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let (start, text) = self.lines.get(self.next).ok_or(Error::Eof)?;
        let mut p = Packet::new(0, text.as_bytes().to_vec());
        p.pts = Some(*start);
        p.dts = Some(*start);
        // a line is shown until the next one; the last has no known end
        p.duration = self.lines.get(self.next + 1).map_or(0, |n| (n.0 - start).max(0));
        p.time_base = Rational::MICROS;
        p.key = true;
        self.next += 1;
        Ok(p)
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        self.next = self.lines.iter().rposition(|l| l.0 <= ts_us).unwrap_or(0);
        Ok(())
    }
}

struct LrcMuxer {
    out: Output,
    codec: CodecId,
    count: u64,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(LrcMuxer { out, codec: CodecId::Subrip, count: 0 }))
}

/// `[mm:ss.xx]`, rounded to hundredths; the minutes grow past 59.
fn fmt_stamp(us: i64) -> String {
    let cs = (us.unsigned_abs() + 5_000) / 10_000;
    format!("[{}{:02}:{:02}.{:02}]", if us < 0 && cs > 0 { "-" } else { "" }, cs / 6000, (cs / 100) % 60, cs % 100)
}

impl Muxer for LrcMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || !is_text_subtitle(streams[0].params.codec_id) {
            return Err(Error::arg("lrc: exactly one text subtitle stream is required"));
        }
        self.codec = streams[0].params.codec_id;
        let mut head = String::new();
        for (k, v) in metadata.iter() {
            if k.is_empty() || v.is_empty() || k.contains(['[', ']', ':', '\n']) || v.contains('\n') {
                continue;
            }
            let lower = k.to_ascii_lowercase();
            let tag = TAGS.iter().find(|(_, m)| *m == lower).map_or(k, |(t, _)| *t);
            head.push_str(&format!("[{tag}:{v}]\n"));
        }
        // the writing program's version, when the program is named (not with -bitexact)
        if metadata.get_ci("encoder").is_some_and(|e| !e.is_empty()) && metadata.get_ci("encoder_version").is_none() {
            head.push_str(&format!("[ve:{}]\n", env!("CARGO_PKG_VERSION")));
        }
        head.push('\n');
        self.out.write(head.as_bytes())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let payload = convert_packet(self.codec, CodecId::Subrip, &packet.data, self.count)?;
        self.count += 1;
        let text = String::from_utf8_lossy(&payload);
        let text = text.trim_end_matches(['\r', '\n', '\0']);
        let us = packet.pts_or_dts().map_or(0, |t| rescale(t, packet.time_base, Rational::MICROS));
        let stamp = fmt_stamp(us);
        let mut s = String::with_capacity(text.len() + 16);
        // every line of the event carries the time
        for line in text.split('\n') {
            s.push_str(&stamp);
            s.push_str(line.trim_end_matches('\r'));
            s.push('\n');
        }
        self.out.write(s.as_bytes())
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SharedBuf;

    const SAMPLE: &str = "\u{feff}[ti:Song]\r\n[ar:Me]\r\n[offset:500]\r\n[length:01:10]\r\n\r\n[00:01.5]one\r\n\
        [00:03.25][00:07.00]two twice\r\n[01:02.123]<00:05.00>enh\r\n[xx:junk]\r\nplain\r\n[00:09.00]\r\n";

    #[test]
    fn read_like_ffmpeg() {
        assert_eq!(probe(&ProbeData { buf: SAMPLE.as_bytes(), filename: "x" }), 50);
        assert_eq!(probe(&ProbeData { buf: b"[00:01.00]a\n", filename: "x" }), 50);
        assert_eq!(probe(&ProbeData { buf: b"[Script Info]\nTitle: x\n", filename: "x" }), 0);
        assert_eq!(probe(&ProbeData { buf: b"hello\n[ti:x]\n[00:01.00]a\n", filename: "x" }), 0);
        let mut d = open(Input::from_memory(SAMPLE.as_bytes().to_vec(), "x.lrc"), &Options::new()).unwrap();
        assert_eq!(d.metadata().get("title"), Some("Song"));
        assert_eq!(d.metadata().get("artist"), Some("Me"));
        assert_eq!(d.metadata().get("length"), Some("01:10"));
        assert_eq!(d.metadata().get("xx"), Some("junk"));
        assert_eq!(d.metadata().get("offset"), None);
        assert_eq!(d.streams()[0].params.codec_id, CodecId::Text);
        assert_eq!(d.streams()[0].time_base, Rational::MICROS);
        let mut got = Vec::new();
        while let Ok(p) = d.read_packet() {
            got.push((p.pts.unwrap(), p.duration, String::from_utf8(p.data).unwrap()));
        }
        // (values of ffprobe -show_packets for the same file)
        assert_eq!(
            got,
            vec![
                (1_499_500, 1_750_000, "one".to_string()),
                (3_249_500, 3_750_000, "two twice".to_string()),
                (6_999_500, 2_000_000, "two twice".to_string()),
                (8_999_500, 53_123_000, String::new()),
                (62_122_500, 0, "<00:05.00>enh".to_string()),
            ]
        );
        d.seek(5_000_000).unwrap();
        assert_eq!(d.read_packet().unwrap().pts, Some(3_249_500));
    }

    #[test]
    fn stamps() {
        assert_eq!(parse_stamp("[0:3]short"), Some((3_000_000, 5)));
        assert_eq!(parse_stamp("[00:05:50]colon"), Some((5_000_000, 10)));
        assert_eq!(parse_stamp("[00:07.00 ]sp"), Some((7_000_000, 11)));
        assert_eq!(parse_stamp("[-00:00.50]x"), Some((-500_000, 11)));
        assert_eq!(parse_stamp("[ti:x]"), None);
        assert_eq!(parse_stamp("plain"), None);
        assert_eq!(fmt_stamp(500_000), "[00:00.50]");
        assert_eq!(fmt_stamp(-500_000), "[-00:00.50]");
        assert_eq!(fmt_stamp(3_600_500_000), "[60:00.50]");
        assert_eq!(fmt_stamp(1_235_000), "[00:01.24]");
        // rounding carries into the seconds
        assert_eq!(fmt_stamp(59_999_000), "[01:00.00]");
    }

    #[test]
    fn write_like_ffmpeg() {
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        let mut par = CodecParameters::new(CodecId::Subrip);
        par.media_type = MediaType::Subtitle;
        let st = Stream::new(0, par, Rational::MILLIS);
        let mut meta = Metadata::new();
        meta.set("title", "T");
        meta.set("creator", "BY");
        meta.set("foo", "bar");
        meta.set("encoder", "Prog 1.0");
        m.write_header(&[st], &meta).unwrap();
        for (t, text) in [(500, "Hello world"), (2000, "Second <i>line</i>\nwith a break")] {
            let mut p = Packet::new(0, text.as_bytes().to_vec());
            p.pts = Some(t);
            p.duration = 1000;
            p.time_base = Rational::MILLIS;
            m.write_packet(&p).unwrap();
        }
        m.write_trailer().unwrap();
        let text = String::from_utf8(buf.take()).unwrap();
        let version = env!("CARGO_PKG_VERSION");
        assert_eq!(
            text,
            format!(
                "[ti:T]\n[by:BY]\n[foo:bar]\n[re:Prog 1.0]\n[ve:{version}]\n\n[00:00.50]Hello world\n\
                 [00:02.00]Second <i>line</i>\n[00:02.00]with a break\n"
            )
        );
    }
}
