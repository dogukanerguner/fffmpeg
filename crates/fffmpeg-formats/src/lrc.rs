//! LRC lyrics files: `[mm:ss.xx]text` lines and `[tag:value]` headers.
use crate::subtitles::{convert_packet, is_text_subtitle, load_text, packet_times_ms, Cue, CueDemuxer};
use fffmpeg_core::{
    CodecId, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result, Stream,
};

/// Header tags that have a generic name: (LRC, generic).
const TAGS: &[(&str, &str)] = &[
    ("ti", "title"),
    ("al", "album"),
    ("ar", "artist"),
    ("au", "author"),
    ("by", "creator"),
    ("re", "encoder"),
    ("ve", "encoder_version"),
];

/// A leading `[mm:ss.xx]` time stamp: (milliseconds, bytes used).
fn parse_time(s: &str) -> Option<(i64, usize)> {
    let rest = s.strip_prefix('[')?;
    let close = rest.find(']')?;
    let body = &rest[..close];
    let (neg, body) = match body.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, body),
    };
    let (min, sec) = body.split_once(':')?;
    if min.is_empty() || !min.bytes().all(|b| b.is_ascii_digit()) || min.len() > 9 {
        return None;
    }
    let (whole, frac) = sec.split_once('.').unwrap_or((sec, ""));
    if whole.is_empty() || whole.len() > 9 || !whole.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if !frac.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut ms = min.parse::<i64>().ok()? * 60_000 + whole.parse::<i64>().ok()? * 1000;
    let digits: Vec<i64> = frac.bytes().take(3).map(|b| (b - b'0') as i64).collect();
    ms += digits.iter().zip([100, 10, 1]).map(|(d, w)| d * w).sum::<i64>();
    Some((if neg { -ms } else { ms }, close + 2))
}

pub fn probe(p: &ProbeData) -> u32 {
    let text = crate::subtitles::decode_text(&p.buf[..p.buf.len().min(4096)]);
    let mut timed = 0;
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()).take(40) {
        if parse_time(line).is_some() {
            timed += 1;
        } else if !(line.starts_with('[') && line.ends_with(']') && line.contains(':')) {
            return 0;
        }
    }
    if timed > 0 {
        50
    } else {
        0
    }
}

struct Lrc {
    demuxer: CueDemuxer,
    metadata: Metadata,
}

impl Demuxer for Lrc {
    fn streams(&self) -> &[Stream] {
        self.demuxer.streams()
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        self.demuxer.read_packet()
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        self.demuxer.seek(ts_us)
    }
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let text = load_text(&mut input)?;
    let mut metadata = Metadata::new();
    let mut cues = Vec::new();
    let mut offset = 0u64;
    for raw in text.split('\n') {
        let pos = offset;
        offset += raw.len() as u64 + 1;
        let mut line = raw.trim_end_matches('\r');
        // A line may carry several time stamps: the text is shown at each of them.
        let mut times = Vec::new();
        while let Some((ms, used)) = parse_time(line) {
            times.push(ms);
            line = &line[used..];
        }
        if times.is_empty() {
            let t = line.trim();
            if let Some((k, v)) = t.strip_prefix('[').and_then(|t| t.strip_suffix(']')).and_then(|t| t.split_once(':'))
            {
                let key = TAGS.iter().find(|(l, _)| *l == k).map_or(k, |(_, g)| g);
                metadata.set(key, v.trim());
            }
            continue;
        }
        for ms in times {
            cues.push(Cue { start: ms, end: ms, payload: line.as_bytes().to_vec(), pos });
        }
    }
    if cues.is_empty() && !text.trim().is_empty() && metadata.is_empty() {
        return Err(Error::invalid("lrc: no lyrics found"));
    }
    // A line stays until the next one; the last has no known end.
    cues.sort_by_key(|c| c.start);
    for i in 0..cues.len().saturating_sub(1) {
        cues[i].end = cues[i + 1].start;
    }
    Ok(Box::new(Lrc { demuxer: CueDemuxer::new(CodecId::Text, Vec::new(), cues), metadata }))
}

struct LrcMuxer {
    out: Output,
    codec: CodecId,
    index: u64,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(LrcMuxer { out, codec: CodecId::Subrip, index: 0 }))
}

fn fmt_time(ms: i64) -> String {
    let cs = ms.abs() / 10;
    format!("[{}{:02}:{:02}.{:02}]", if ms < 0 { "-" } else { "" }, cs / 6000, (cs / 100) % 60, cs % 100)
}

impl Muxer for LrcMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || !is_text_subtitle(streams[0].params.codec_id) {
            return Err(Error::arg("lrc: exactly one text subtitle stream is required"));
        }
        self.codec = streams[0].params.codec_id;
        let mut head = String::new();
        for (k, v) in metadata.iter() {
            let key = TAGS.iter().find(|(_, g)| g.eq_ignore_ascii_case(k)).map_or(k, |(l, _)| l);
            let value: String = v.chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
            head.push_str(&format!("[{key}:{value}]\n"));
        }
        head.push('\n');
        self.out.write(head.as_bytes())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let payload = convert_packet(self.codec, CodecId::Subrip, &packet.data, self.index)?;
        self.index += 1;
        let text = String::from_utf8_lossy(&payload);
        let (start, _) = packet_times_ms(packet);
        let stamp = fmt_time(start);
        let mut s = String::new();
        // Every line of a cue gets the cue's time.
        for line in text.trim_end_matches(['\r', '\n']).split('\n') {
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
    use fffmpeg_core::{CodecParameters, Rational};

    #[test]
    fn times() {
        assert_eq!(parse_time("[00:02.50]x"), Some((2500, 10)));
        assert_eq!(parse_time("[01:02.5]x"), Some((62_500, 9)));
        assert_eq!(parse_time("[-00:01.00]"), Some((-1000, 11)));
        assert_eq!(parse_time("[ti:Song]"), None);
        assert_eq!(fmt_time(2500), "[00:02.50]");
        assert_eq!(fmt_time(3_723_450), "[62:03.45]");
    }

    #[test]
    fn round_trip() {
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        let mut p = CodecParameters::new(CodecId::Subrip);
        p.media_type = fffmpeg_core::MediaType::Subtitle;
        let st = Stream::new(0, p, Rational::MILLIS);
        let mut md = Metadata::new();
        md.set("title", "Song");
        md.set("artist", "A");
        m.write_header(&[st], &md).unwrap();
        for (t, text) in [(500, "Hello"), (2000, "two\nlines")] {
            let mut pk = Packet::new(0, text.as_bytes().to_vec());
            pk.pts = Some(t);
            pk.duration = 1000;
            pk.time_base = Rational::MILLIS;
            m.write_packet(&pk).unwrap();
        }
        m.write_trailer().unwrap();
        let out = buf.take();
        let text = String::from_utf8(out.clone()).unwrap();
        assert_eq!(text, "[ti:Song]\n[ar:A]\n\n[00:00.50]Hello\n[00:02.00]two\n[00:02.00]lines\n");
        assert!(probe(&ProbeData { buf: &out, filename: "x.lrc" }) > 0);
        let mut d = open(Input::from_memory(out, "x.lrc"), &Options::new()).unwrap();
        assert_eq!(d.metadata().get("title"), Some("Song"));
        assert_eq!(d.streams()[0].params.codec_id, CodecId::Text);
        let p = d.read_packet().unwrap();
        assert_eq!((p.pts, p.data.as_slice()), (Some(500), &b"Hello"[..]));
        assert_eq!(d.read_packet().unwrap().pts, Some(2000));
        assert_eq!(d.read_packet().unwrap().data, b"lines");
        assert!(d.read_packet().is_err());
        assert_eq!(probe(&ProbeData { buf: b"1\n00:00:01,000 --> 00:00:02,000\nx\n", filename: "x" }), 0);
    }
}
