//! SubRip (`.srt`) subtitle files.
use crate::subtitles::{
    convert_packet, is_text_subtitle, load_text, packet_times_ms, parse_timing_line, Cue, CueDemuxer,
};
use fffmpeg_core::{
    CodecId, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result, Stream,
};

pub fn probe(p: &ProbeData) -> u32 {
    let text = crate::subtitles::decode_text(&p.buf[..p.buf.len().min(4096)]);
    // Optional numeric index line, then a timing line with a comma or dot fraction.
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let Some(first) = lines.next() else { return 0 };
    let timing = if first.chars().all(|c| c.is_ascii_digit()) { lines.next().unwrap_or("") } else { first };
    match parse_timing_line(timing) {
        // "00:00:01.000 --> ..." without hours would be WebVTT; SubRip always has three fields.
        Some(_) if timing.split("-->").next().is_some_and(|s| s.matches(':').count() == 2) => 90,
        _ => 0,
    }
}

/// Parse SubRip text into cues.
pub fn parse(text: &str) -> Vec<Cue> {
    let mut cues: Vec<Cue> = Vec::new();
    // (start, end, text lines, pos)
    let mut cur: Option<(i64, i64, Vec<&str>, u64)> = None;
    let finish = |cur: &mut Option<(i64, i64, Vec<&str>, u64)>, cues: &mut Vec<Cue>| {
        if let Some((start, end, mut lines, pos)) = cur.take() {
            while lines.last().is_some_and(|l| l.trim().is_empty()) {
                lines.pop();
            }
            if !lines.is_empty() {
                cues.push(Cue { start, end, payload: lines.join("\n").into_bytes(), pos });
            }
        }
    };
    let mut offset = 0u64;
    for line in text.split('\n') {
        let line_pos = offset;
        offset += line.len() as u64 + 1;
        if let Some((start, end, _settings)) = parse_timing_line(line) {
            // The line before a timing line is the cue index: it is not text of the previous cue.
            if let Some((_, _, lines, _)) = cur.as_mut() {
                if lines.last().is_some_and(|l| !l.is_empty() && l.trim().chars().all(|c| c.is_ascii_digit())) {
                    lines.pop();
                }
            }
            finish(&mut cur, &mut cues);
            cur = Some((start, end, Vec::new(), line_pos));
            continue;
        }
        match cur.as_mut() {
            Some((_, _, lines, _)) => {
                if line.trim().is_empty() && lines.is_empty() {
                    continue; // blank line right after the timing line
                }
                lines.push(line);
            }
            None => {} // index lines / junk before the first cue
        }
    }
    finish(&mut cur, &mut cues);
    // A blank line ends a cue: keep only the text before the first blank line, unless
    // more text follows that is not a cue index (tolerate blank lines inside a cue).
    for c in &mut cues {
        let text = String::from_utf8_lossy(&c.payload).into_owned();
        if let Some(i) = text.find("\n\n") {
            let tail = text[i..].trim();
            if tail.is_empty() || tail.chars().all(|ch| ch.is_ascii_digit()) {
                c.payload = text[..i].trim_end().as_bytes().to_vec();
            }
        }
    }
    cues
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let text = load_text(&mut input)?;
    let cues = parse(&text);
    if cues.is_empty() && !text.trim().is_empty() {
        return Err(Error::invalid("srt: no cues found"));
    }
    Ok(CueDemuxer::new(CodecId::Subrip, Vec::new(), cues).boxed())
}

fn fmt_time(ms: i64) -> String {
    let ms = ms.max(0);
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, (ms / 60_000) % 60, (ms / 1000) % 60, ms % 1000)
}

struct SrtMuxer {
    out: Output,
    codec: CodecId,
    index: u64,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(SrtMuxer { out, codec: CodecId::Subrip, index: 0 }))
}

impl Muxer for SrtMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || !is_text_subtitle(streams[0].params.codec_id) {
            return Err(Error::arg("srt: exactly one text subtitle stream is required"));
        }
        self.codec = streams[0].params.codec_id;
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let payload = convert_packet(self.codec, CodecId::Subrip, &packet.data, self.index)?;
        let text = String::from_utf8_lossy(&payload);
        let text = text.trim_end_matches(['\r', '\n']);
        if text.is_empty() {
            return Ok(());
        }
        self.index += 1;
        let (start, end) = packet_times_ms(packet);
        let s = format!("{}\n{} --> {}\n{}\n\n", self.index, fmt_time(start), fmt_time(end), text);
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

    const SAMPLE: &str = "\u{feff}1\r\n00:00:01,000 --> 00:00:02,500\r\nHello <i>world</i>\r\nsecond line\r\n\r\n2\r\n\
        00:00:03,000 --> 00:00:04,000 X1:100 X2:200\r\n{\\an8}Top text\r\n\r\n00:00:05,000 --> 00:00:06,000\r\n\
        no index here\r\n\r\n\r\n4\r\n00:01:05,123 --> 00:01:06,000\r\nlast\r\n5\r\n00:01:07.5 --> 00:01:08\r\nglued\r\n";

    #[test]
    fn parse_tolerant() {
        let mut d = open(Input::from_memory(SAMPLE.as_bytes().to_vec(), "x.srt"), &Options::new()).unwrap();
        let mut got = Vec::new();
        while let Ok(p) = d.read_packet() {
            got.push((p.pts.unwrap(), p.duration, String::from_utf8(p.data).unwrap()));
        }
        assert_eq!(
            got,
            vec![
                (1000, 1500, "Hello <i>world</i>\nsecond line".to_string()),
                (3000, 1000, "{\\an8}Top text".to_string()),
                (5000, 1000, "no index here".to_string()),
                (65123, 877, "last".to_string()),
                (67500, 500, "glued".to_string()),
            ]
        );
        assert_eq!(probe(&ProbeData { buf: SAMPLE.as_bytes(), filename: "x" }), 90);
        assert_eq!(probe(&ProbeData { buf: b"WEBVTT\n\n00:01.000 --> 00:02.000\nx", filename: "x" }), 0);
        d.seek(3_500_000).unwrap();
        assert_eq!(d.read_packet().unwrap().pts, Some(3000));
    }

    #[test]
    fn roundtrip() {
        let mut d = open(Input::from_memory(SAMPLE.as_bytes().to_vec(), "x.srt"), &Options::new()).unwrap();
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        crate::util::copy_packets(d.as_mut(), m.as_mut()).unwrap();
        let text = String::from_utf8(buf.take()).unwrap();
        assert!(text.starts_with("1\n00:00:01,000 --> 00:00:02,500\nHello <i>world</i>\nsecond line\n\n2\n"));
        let again = parse(&text);
        assert_eq!(again.len(), 5);
        assert_eq!(again[3].start, 65123);
        assert_eq!(again[4].payload, b"glued");
    }
}
