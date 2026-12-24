//! ASS / SSA (Advanced SubStation Alpha) subtitle files.
//!
//! Packets use the Matroska form `ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text`;
//! the script header (everything that is not a `Dialogue:` line) is the stream extradata.
use crate::subtitles::{
    convert_packet, default_ass_header, is_text_subtitle, load_text, packet_times_ms, Cue, CueDemuxer,
};
use fffmpeg_core::{
    CodecId, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result, Stream, PROBE_MAX,
};

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(p.buf);
    let head = &b[..b.len().min(64)];
    let head = String::from_utf8_lossy(head);
    if head.trim_start().to_ascii_lowercase().starts_with("[script info]") {
        PROBE_MAX
    } else {
        0
    }
}

/// Parse `H:MM:SS.cc` (ASS event time) into milliseconds.
fn parse_time(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, s) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let (ms, used) = crate::subtitles::parse_timestamp(s)?;
    if used != s.len() {
        return None;
    }
    Some(if neg { -ms } else { ms })
}

/// Split an ASS script into its header and its events.
pub fn parse(text: &str) -> (Vec<u8>, Vec<Cue>) {
    let mut header = String::new();
    let mut cues = Vec::new();
    let mut offset = 0u64;
    let mut lines = text.split('\n').peekable();
    while let Some(line) = lines.next() {
        let pos = offset;
        offset += line.len() as u64 + 1;
        let is_last = lines.peek().is_none();
        let event = line.strip_prefix("Dialogue:").and_then(|rest| {
            // Layer (or "Marked=N" in SSA), Start, End, then the remaining fields verbatim.
            let mut f = rest.trim_start().splitn(4, ',');
            let layer = f.next()?.trim();
            let start = parse_time(f.next()?)?;
            let end = parse_time(f.next()?)?;
            let tail = f.next()?;
            let layer: i64 = layer.parse().unwrap_or(0);
            Some((layer, start, end, tail))
        });
        match event {
            Some((layer, start, end, tail)) => {
                let payload = format!("{},{},{}", cues.len(), layer, tail.trim_end_matches(['\r', '\n']));
                cues.push(Cue { start, end, payload: payload.into_bytes(), pos });
            }
            None => {
                if is_last && line.is_empty() {
                    break; // the text ended with a newline
                }
                header.push_str(line.trim_start_matches('\u{feff}'));
                header.push('\n');
            }
        }
    }
    (header.into_bytes(), cues)
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let text = load_text(&mut input)?;
    let (header, cues) = parse(&text);
    if !String::from_utf8_lossy(&header).to_ascii_lowercase().contains("[script info]") && cues.is_empty() {
        return Err(Error::invalid("ass: not an ASS/SSA script"));
    }
    Ok(CueDemuxer::new(CodecId::Ass, header, cues).boxed())
}

fn fmt_time(ms: i64) -> String {
    let cs = (ms.max(0) + 5) / 10;
    format!("{}:{:02}:{:02}.{:02}", cs / 360_000, (cs / 6000) % 60, (cs / 100) % 60, cs % 100)
}

struct AssMuxer {
    out: Output,
    codec: CodecId,
    index: u64,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(AssMuxer { out, codec: CodecId::Ass, index: 0 }))
}

impl Muxer for AssMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || !is_text_subtitle(streams[0].params.codec_id) {
            return Err(Error::arg("ass: exactly one text subtitle stream is required"));
        }
        self.codec = streams[0].params.codec_id;
        let extradata = &streams[0].params.extradata;
        let mut header = if self.codec == CodecId::Ass && !extradata.is_empty() {
            String::from_utf8_lossy(extradata).into_owned()
        } else {
            String::from_utf8_lossy(&default_ass_header()).into_owned()
        };
        // Matroska stores the header without a trailing NUL / newline guarantee.
        header = header.trim_end_matches('\0').to_string();
        if !header.ends_with('\n') {
            header.push('\n');
        }
        if !header.to_ascii_lowercase().contains("[events]") {
            header.push_str(
                "\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
            );
        }
        self.out.write(header.as_bytes())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let payload = convert_packet(self.codec, CodecId::Ass, &packet.data, self.index)?;
        self.index += 1;
        let text = String::from_utf8_lossy(&payload);
        let text = text.trim_end_matches(['\r', '\n', '\0']);
        // ReadOrder,Layer,rest...
        let mut f = text.splitn(3, ',');
        let (Some(_read_order), Some(layer), Some(rest)) = (f.next(), f.next(), f.next()) else {
            return Err(Error::invalid("ass: malformed event packet"));
        };
        let (start, end) = packet_times_ms(packet);
        let line =
            format!("Dialogue: {},{},{},{}\n", layer.trim(), fmt_time(start), fmt_time(end), rest.replace('\n', "\\N"));
        self.out.write(line.as_bytes())
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SharedBuf;

    fn sample() -> String {
        let mut s = String::from_utf8(default_ass_header()).unwrap();
        s.push_str("Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,Hello {\\i1}world{\\i0}\\Nsecond, line\n");
        s.push_str("Comment: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,ignored\n");
        s.push_str("Dialogue: Marked=0,1:01:05.12,1:01:06.00,Alt,Bob,1,2,3,fx,last\n");
        s
    }

    #[test]
    fn parse_and_roundtrip() {
        let text = sample();
        let crlf = text.replace('\n', "\r\n");
        let mut d = open(Input::from_memory(crlf.into_bytes(), "x.ass"), &Options::new()).unwrap();
        let st = d.streams()[0].clone();
        assert_eq!(st.params.codec_id, CodecId::Ass);
        let header = String::from_utf8(st.params.extradata.clone()).unwrap();
        assert!(header.starts_with("[Script Info]\n"));
        assert!(header.ends_with("Effect, Text\nComment: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,ignored\n"));
        let a = d.read_packet().unwrap();
        assert_eq!((a.pts, a.duration), (Some(1000), 1500));
        assert_eq!(a.data, b"0,0,Default,,0,0,0,,Hello {\\i1}world{\\i0}\\Nsecond, line");
        let b = d.read_packet().unwrap();
        assert_eq!((b.pts, b.duration), (Some(3_665_120), 880));
        assert_eq!(b.data, b"1,0,Alt,Bob,1,2,3,fx,last");
        assert!(d.read_packet().is_err());

        let mut d = open(Input::from_memory(text.clone().into_bytes(), "x.ass"), &Options::new()).unwrap();
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        crate::util::copy_packets(d.as_mut(), m.as_mut()).unwrap();
        let out = String::from_utf8(buf.take()).unwrap();
        assert!(out.ends_with(
            "Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,Hello {\\i1}world{\\i0}\\Nsecond, line\n\
             Dialogue: 0,1:01:05.12,1:01:06.00,Alt,Bob,1,2,3,fx,last\n"
        ));
        assert_eq!(parse(&out).1.len(), 2);
        assert_eq!(probe(&ProbeData { buf: text.as_bytes(), filename: "x" }), PROBE_MAX);
    }

    #[test]
    fn srt_into_ass() {
        let srt = "1\n00:00:01,000 --> 00:00:02,000\n<i>hi</i>\nthere\n";
        let mut d = crate::srt::open(Input::from_memory(srt.as_bytes().to_vec(), "x.srt"), &Options::new()).unwrap();
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        crate::util::copy_packets(d.as_mut(), m.as_mut()).unwrap();
        let out = String::from_utf8(buf.take()).unwrap();
        assert!(out.contains("[Events]\nFormat: Layer"));
        assert!(out.ends_with("Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\i1}hi{\\i0}\\Nthere\n"));
    }
}
