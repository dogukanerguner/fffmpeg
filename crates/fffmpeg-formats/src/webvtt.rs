//! WebVTT (`.vtt`) subtitle files.
use crate::subtitles::{
    convert_packet, is_text_subtitle, load_text, packet_times_ms, parse_timing_line, Cue, CueDemuxer,
};
use fffmpeg_core::{
    CodecId, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result, Stream, PROBE_MAX,
};

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(p.buf);
    match b.strip_prefix(b"WEBVTT") {
        Some(rest) if rest.is_empty() || matches!(rest[0], b' ' | b'\t' | b'\n' | b'\r') => PROBE_MAX,
        _ => 0,
    }
}

/// Parse WebVTT text into cues. Header, `NOTE`, `STYLE` and `REGION` blocks are skipped;
/// cue identifiers and cue settings are dropped.
pub fn parse(text: &str) -> Result<Vec<Cue>> {
    let mut lines = text.split('\n');
    match lines.next() {
        Some(l) if l.trim_start_matches('\u{feff}').starts_with("WEBVTT") => {}
        _ => return Err(Error::invalid("webvtt: missing WEBVTT signature")),
    }
    let mut cues = Vec::new();
    let mut offset = text.find('\n').map_or(text.len(), |i| i + 1) as u64;
    let mut block: Vec<&str> = Vec::new();
    let mut block_pos = offset;
    let mut first_block = true;
    let mut flush = |block: &mut Vec<&str>, pos: u64, first: &mut bool| {
        if block.is_empty() {
            return;
        }
        *first = false;
        // The timing line is the first or the second line of a cue block. Everything
        // else (the header, NOTE / STYLE / REGION and unknown blocks) is skipped, as
        // the specification demands.
        let timing_at = block.iter().take(2).position(|l| l.contains("-->"));
        let parsed = timing_at.and_then(|i| parse_timing_line(block[i]).map(|t| (i, t)));
        if let Some((i, (start, end, _settings))) = parsed {
            let payload = block[i + 1..].join("\n");
            let payload = payload.trim_end();
            if !payload.is_empty() {
                cues.push(Cue { start, end, payload: payload.as_bytes().to_vec(), pos });
            }
        }
        block.clear();
    };
    for line in lines {
        let pos = offset;
        offset += line.len() as u64 + 1;
        if line.trim().is_empty() {
            // like ffmpeg, a cue is positioned where reading it ended
            let _ = block_pos;
            flush(&mut block, offset.min(text.len() as u64), &mut first_block);
            // After the first blank line we are past the header in any case.
            first_block = false;
        } else {
            if block.is_empty() {
                block_pos = pos;
            }
            block.push(line);
        }
    }
    flush(&mut block, text.len() as u64, &mut first_block);
    Ok(cues)
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let text = load_text(&mut input)?;
    Ok(CueDemuxer::new(CodecId::WebVtt, Vec::new(), parse(&text)?).boxed())
}

fn fmt_time(ms: i64) -> String {
    let ms = ms.max(0);
    let (h, m, s, f) = (ms / 3_600_000, (ms / 60_000) % 60, (ms / 1000) % 60, ms % 1000);
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}.{f:03}")
    } else {
        format!("{m:02}:{s:02}.{f:03}")
    }
}

/// A subtitle as a cue block (with the blank line in front of it), and its times in milliseconds.
/// `None`: without text. `index` counts the cues.
pub fn cue(codec: CodecId, packet: &Packet, index: u64) -> Result<Option<(i64, i64, String)>> {
    let payload = convert_packet(codec, CodecId::WebVtt, &packet.data, index)?;
    let text = String::from_utf8_lossy(&payload);
    // A blank line would end the cue early.
    let text: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if text.is_empty() {
        return Ok(None);
    }
    let (start, end) = packet_times_ms(packet);
    Ok(Some((start, end, format!("\n{} --> {}\n{}\n", fmt_time(start), fmt_time(end), text.join("\n")))))
}

struct VttMuxer {
    out: Output,
    codec: CodecId,
    index: u64,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(VttMuxer { out, codec: CodecId::WebVtt, index: 0 }))
}

impl Muxer for VttMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || !is_text_subtitle(streams[0].params.codec_id) {
            return Err(Error::arg("webvtt: exactly one text subtitle stream is required"));
        }
        self.codec = streams[0].params.codec_id;
        self.out.write(b"WEBVTT\n")
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let Some((_, _, cue)) = cue(self.codec, packet, self.index)? else { return Ok(()) };
        self.index += 1;
        self.out.write(cue.as_bytes())
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SharedBuf;

    const SAMPLE: &str =
        "\u{feff}WEBVTT - title\r\nKind: captions\r\n\r\nNOTE a comment\r\nover lines\r\n\r\nSTYLE\r\n\
        ::cue { color: red }\r\n\r\nid1\r\n00:01.000 --> 00:02.500 align:start position:10%\r\nHello <i>world</i>\r\n\
        second line\r\n\r\n00:00:03.000 --> 00:00:04.000\r\n<v Bob>Hi &amp; bye</v>\r\n\r\nNOTE end\r\n\r\n\
        01:00:05.000 --> 01:00:06.000\r\nlast";

    #[test]
    fn parse_blocks() {
        let mut d = open(Input::from_memory(SAMPLE.as_bytes().to_vec(), "x.vtt"), &Options::new()).unwrap();
        let mut got = Vec::new();
        while let Ok(p) = d.read_packet() {
            got.push((p.pts.unwrap(), p.duration, String::from_utf8(p.data).unwrap()));
        }
        assert_eq!(
            got,
            vec![
                (1000, 1500, "Hello <i>world</i>\nsecond line".to_string()),
                (3000, 1000, "<v Bob>Hi &amp; bye</v>".to_string()),
                (3_605_000, 1000, "last".to_string()),
            ]
        );
        assert_eq!(probe(&ProbeData { buf: SAMPLE.as_bytes(), filename: "x" }), PROBE_MAX);
        assert_eq!(probe(&ProbeData { buf: b"WEBVTTX", filename: "x" }), 0);
        assert!(parse("1\n00:00:01,000 --> 00:00:02,000\nx\n").is_err());
    }

    #[test]
    fn roundtrip() {
        let mut d = open(Input::from_memory(SAMPLE.as_bytes().to_vec(), "x.vtt"), &Options::new()).unwrap();
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        crate::util::copy_packets(d.as_mut(), m.as_mut()).unwrap();
        let text = String::from_utf8(buf.take()).unwrap();
        assert_eq!(
            text,
            "WEBVTT\n\n00:01.000 --> 00:02.500\nHello <i>world</i>\nsecond line\n\n00:03.000 --> 00:04.000\n\
             <v Bob>Hi &amp; bye</v>\n\n01:00:05.000 --> 01:00:06.000\nlast\n"
        );
        assert_eq!(parse(&text).unwrap().len(), 3);
    }
}
