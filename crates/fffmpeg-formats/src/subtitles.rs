//! Shared subtitle machinery: text loading, the cue list demuxer used by the SubRip /
//! WebVTT / ASS readers and the cue payload conversion between text subtitle codecs.
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Packet, Rational, Result, Stream,
};

/// Subtitle files larger than this are rejected.
const MAX_SUBTITLE_FILE: usize = 256 << 20;

/// Read a whole text file and decode it: UTF-8 (BOM tolerated), UTF-16 with BOM, or
/// Latin-1 as a last resort. Line endings are normalised to `\n`.
pub fn load_text(input: &mut Input) -> Result<String> {
    if input.size().is_some_and(|s| s > MAX_SUBTITLE_FILE as u64) {
        return Err(Error::invalid("subtitle file too large"));
    }
    let raw = input.read_to_end()?;
    if raw.len() > MAX_SUBTITLE_FILE {
        return Err(Error::invalid("subtitle file too large"));
    }
    Ok(decode_text(&raw))
}

/// See [`load_text`].
pub fn decode_text(raw: &[u8]) -> String {
    let text = if let Some(rest) = raw.strip_prefix(&[0xef, 0xbb, 0xbf]) {
        String::from_utf8_lossy(rest).into_owned()
    } else if raw.starts_with(&[0xff, 0xfe]) || raw.starts_with(&[0xfe, 0xff]) {
        let le = raw[0] == 0xff;
        let units: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) })
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        match std::str::from_utf8(raw) {
            Ok(s) => s.to_string(),
            Err(_) => raw.iter().map(|&b| b as char).collect(),
        }
    };
    if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text
    }
}

/// Parse `[H+:]MM:SS[.,]fff` (1 to 3 fraction digits, hours optional) into milliseconds.
/// Returns the value and the number of bytes consumed.
pub fn parse_timestamp(s: &str) -> Option<(i64, usize)> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut parts: Vec<i64> = Vec::with_capacity(3);
    loop {
        let start = i;
        let mut v = 0i64;
        while i < b.len() && b[i].is_ascii_digit() {
            v = v.checked_mul(10)?.checked_add((b[i] - b'0') as i64)?;
            i += 1;
        }
        if i == start || i - start > 9 {
            return None;
        }
        parts.push(v);
        if i < b.len() && b[i] == b':' && parts.len() < 3 {
            i += 1;
        } else {
            break;
        }
    }
    if parts.len() < 2 {
        return None;
    }
    let mut ms = 0i64;
    if i < b.len() && (b[i] == b'.' || b[i] == b',') && b.get(i + 1).is_some_and(|c| c.is_ascii_digit()) {
        i += 1;
        let mut digits = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            if digits < 3 {
                ms = ms * 10 + (b[i] - b'0') as i64;
                digits += 1;
            }
            i += 1;
        }
        while digits < 3 {
            ms *= 10;
            digits += 1;
        }
    }
    let (h, m, sec) = if parts.len() == 3 { (parts[0], parts[1], parts[2]) } else { (0, parts[0], parts[1]) };
    if m > 59 && parts.len() == 3 || sec > 59 {
        return None;
    }
    Some((h.checked_mul(3_600_000)? + m * 60_000 + sec * 1000 + ms, i))
}

/// Parse a `start --> end [settings]` line. Returns (start ms, end ms, rest of line).
pub fn parse_timing_line(line: &str) -> Option<(i64, i64, &str)> {
    let arrow = line.find("-->")?;
    let (start, used) = parse_timestamp(line[..arrow].trim())?;
    if used != line[..arrow].trim().len() {
        return None;
    }
    let rest = line[arrow + 3..].trim_start();
    let (end, used) = parse_timestamp(rest)?;
    Some((start, end, rest[used..].trim()))
}

/// One cue parsed from a subtitle file (times in milliseconds).
pub struct Cue {
    pub start: i64,
    pub end: i64,
    pub payload: Vec<u8>,
    /// Byte offset of the cue in the (decoded) file.
    pub pos: u64,
}

/// A demuxer over a fully parsed list of cues, sorted by start time. Time base 1/1000.
pub struct CueDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    cues: Vec<Cue>,
    next: usize,
}

impl CueDemuxer {
    pub fn new(codec: CodecId, extradata: Vec<u8>, mut cues: Vec<Cue>) -> CueDemuxer {
        cues.sort_by_key(|c| c.start); // stable: keeps file order for equal start times
        let mut params = CodecParameters::new(codec);
        params.media_type = MediaType::Subtitle;
        params.extradata = extradata;
        let mut st = Stream::new(0, params, Rational::MILLIS);
        st.start_time = cues.first().map(|c| c.start);
        st.duration = cues.iter().map(|c| c.end.max(c.start)).max();
        st.nb_frames = Some(cues.len() as u64);
        CueDemuxer { streams: vec![st], metadata: Metadata::new(), cues, next: 0 }
    }
    pub fn boxed(self) -> Box<dyn Demuxer> {
        Box::new(self)
    }
}

impl Demuxer for CueDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let c = self.cues.get(self.next).ok_or(Error::Eof)?;
        self.next += 1;
        let mut p = Packet::new(0, c.payload.clone());
        p.pts = Some(c.start);
        p.dts = Some(c.start);
        p.duration = (c.end - c.start).max(0);
        p.time_base = Rational::MILLIS;
        p.key = true;
        p.pos = Some(c.pos);
        Ok(p)
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let target = rescale(ts_us, Rational::MICROS, Rational::MILLIS);
        // Like ffmpeg: the last cue that starts at or before the target (even when it is
        // over by then), or the first cue of the file.
        self.next = self.cues.iter().rposition(|c| c.start <= target).unwrap_or(0);
        Ok(())
    }
}

/// Timestamps of a packet in milliseconds: (start, end).
pub fn packet_times_ms(p: &Packet) -> (i64, i64) {
    let start = p.pts_or_dts().map_or(0, |t| rescale(t, p.time_base, Rational::MILLIS));
    let end = p.pts_or_dts().map_or(0, |t| rescale(t + p.duration.max(0), p.time_base, Rational::MILLIS));
    (start, end.max(start))
}

// ---------------------------------------------------------------------------------
// Cue payload conversion
// ---------------------------------------------------------------------------------

/// The header (`extradata`) used for ASS streams created from other subtitle codecs.
pub fn default_ass_header() -> Vec<u8> {
    "[Script Info]\n\
     ; Script generated by FFFmpeg\n\
     ScriptType: v4.00+\n\
     PlayResX: 384\n\
     PlayResY: 288\n\
     ScaledBorderAndShadow: yes\n\
     YCbCr Matrix: None\n\
     \n\
     [V4+ Styles]\n\
     Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, \
     Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, \
     MarginV, Encoding\n\
     Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n\
     \n\
     [Events]\n\
     Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        .as_bytes()
        .to_vec()
}

/// Is this one of the text subtitle codecs [`convert_packet`] understands?
pub fn is_text_subtitle(id: CodecId) -> bool {
    matches!(id, CodecId::Subrip | CodecId::WebVtt | CodecId::Ass | CodecId::MovText | CodecId::Text)
}

/// A piece of a cue in the neutral representation used for conversion.
#[derive(Debug, Clone, PartialEq)]
enum Piece {
    Text(String),
    Newline,
    Italic(bool),
    Bold(bool),
    Underline(bool),
    Strike(bool),
    /// RGB colour, `None` = back to the default.
    Color(Option<u32>),
    /// Numpad alignment 1..=9 (`{\an8}`).
    Align(u8),
}

fn push_text(out: &mut Vec<Piece>, s: &str) {
    if s.is_empty() {
        return;
    }
    if let Some(Piece::Text(t)) = out.last_mut() {
        t.push_str(s);
    } else {
        out.push(Piece::Text(s.to_string()));
    }
}

fn push_lines(out: &mut Vec<Piece>, s: &str) {
    for (i, line) in s.split('\n').enumerate() {
        if i > 0 {
            out.push(Piece::Newline);
        }
        push_text(out, line);
    }
}

fn parse_html_color(v: &str) -> Option<u32> {
    let v = v.trim().trim_matches(|c| c == '"' || c == '\'');
    if let Some(hex) = v.strip_prefix('#') {
        if hex.len() == 6 {
            return u32::from_str_radix(hex, 16).ok();
        }
        return None;
    }
    Some(match v.to_ascii_lowercase().as_str() {
        "white" => 0xffffff,
        "black" => 0x000000,
        "red" => 0xff0000,
        "green" => 0x008000,
        "lime" => 0x00ff00,
        "blue" => 0x0000ff,
        "yellow" => 0xffff00,
        "cyan" | "aqua" => 0x00ffff,
        "magenta" | "fuchsia" => 0xff00ff,
        "gray" | "grey" => 0x808080,
        "orange" => 0xffa500,
        _ => return None,
    })
}

/// Parse the override tags of one ASS `{...}` block.
fn parse_ass_overrides(block: &str, out: &mut Vec<Piece>) {
    for tag in block.split('\\').skip(1) {
        let tag = tag.trim();
        let flag = |name: &str| -> Option<bool> {
            let v = tag.strip_prefix(name)?;
            match v {
                "0" => Some(false),
                "" => Some(false),
                _ if v.chars().all(|c| c.is_ascii_digit()) => Some(true),
                _ => None,
            }
        };
        if let Some(v) = tag.strip_prefix("an") {
            if let Ok(n) = v.parse::<u8>() {
                if (1..=9).contains(&n) {
                    out.push(Piece::Align(n));
                }
            }
        } else if let Some(on) = flag("i") {
            out.push(Piece::Italic(on));
        } else if let Some(on) = flag("b") {
            out.push(Piece::Bold(on));
        } else if let Some(on) = flag("u") {
            out.push(Piece::Underline(on));
        } else if let Some(on) = flag("s") {
            out.push(Piece::Strike(on));
        } else if let Some(v) = tag.strip_prefix("1c").or_else(|| tag.strip_prefix('c')) {
            let hex = v.trim_start_matches("&H").trim_start_matches("&h").trim_end_matches('&');
            if hex.is_empty() {
                out.push(Piece::Color(None));
            } else if let Ok(bgr) = u32::from_str_radix(hex, 16) {
                let (b, g, r) = ((bgr >> 16) & 0xff, (bgr >> 8) & 0xff, bgr & 0xff);
                out.push(Piece::Color(Some((r << 16) | (g << 8) | b)));
            }
        } else if tag == "r" {
            out.extend([Piece::Italic(false), Piece::Bold(false), Piece::Underline(false), Piece::Color(None)]);
        }
    }
}

/// Parse the text field of an ASS event.
fn parse_ass_text(text: &str, out: &mut Vec<Piece>) {
    let mut rest = text;
    let mut buf = String::new();
    while let Some(c) = rest.chars().next() {
        if c == '{' {
            if let Some(end) = rest.find('}') {
                push_text(out, &std::mem::take(&mut buf));
                parse_ass_overrides(&rest[1..end], out);
                rest = &rest[end + 1..];
                continue;
            }
        }
        if c == '\\' {
            match rest[1..].chars().next() {
                Some('N') | Some('n') => {
                    push_text(out, &std::mem::take(&mut buf));
                    out.push(Piece::Newline);
                    rest = &rest[2..];
                    continue;
                }
                Some('h') => {
                    buf.push('\u{a0}');
                    rest = &rest[2..];
                    continue;
                }
                _ => {}
            }
        }
        buf.push(c);
        rest = &rest[c.len_utf8()..];
    }
    push_text(out, &buf);
}

/// Parse SubRip / WebVTT style markup. `webvtt` enables entity decoding and the WebVTT
/// only tags (voice, class, language, ruby, karaoke timestamps).
fn parse_markup(text: &str, webvtt: bool, out: &mut Vec<Piece>) {
    let mut rest = text;
    let mut buf = String::new();
    macro_rules! flush {
        () => {
            push_lines(out, &std::mem::take(&mut buf))
        };
    }
    while let Some(c) = rest.chars().next() {
        if c == '<' {
            if let Some(end) = rest.find('>') {
                let inner = &rest[1..end];
                let (closing, body) = match inner.strip_prefix('/') {
                    Some(b) => (true, b),
                    None => (false, inner),
                };
                let name_len = body.find(|ch: char| !ch.is_ascii_alphanumeric()).unwrap_or(body.len());
                let name = body[..name_len].to_ascii_lowercase();
                let attrs = &body[name_len..];
                let piece = match name.as_str() {
                    "i" | "em" => Some(vec![Piece::Italic(!closing)]),
                    "b" | "strong" => Some(vec![Piece::Bold(!closing)]),
                    "u" => Some(vec![Piece::Underline(!closing)]),
                    "s" | "strike" | "del" if !webvtt => Some(vec![Piece::Strike(!closing)]),
                    "font" if !webvtt => {
                        if closing {
                            Some(vec![Piece::Color(None)])
                        } else {
                            let lower = attrs.to_ascii_lowercase();
                            let color = lower.find("color").and_then(|i| {
                                let v = attrs[i + 5..].trim_start().strip_prefix('=')?.trim_start();
                                let end = if v.starts_with('"') || v.starts_with('\'') {
                                    v[1..].find(['"', '\'']).map(|e| e + 2).unwrap_or(v.len())
                                } else {
                                    v.find(char::is_whitespace).unwrap_or(v.len())
                                };
                                parse_html_color(&v[..end])
                            });
                            Some(color.map(|c| vec![Piece::Color(Some(c))]).unwrap_or_default())
                        }
                    }
                    "c" | "v" | "lang" | "ruby" | "rt" if webvtt => Some(Vec::new()),
                    _ => {
                        // WebVTT karaoke timestamp: <00:00:01.000>
                        if webvtt && !closing && parse_timestamp(inner).is_some_and(|(_, n)| n == inner.len()) {
                            Some(Vec::new())
                        } else {
                            None
                        }
                    }
                };
                if let Some(p) = piece {
                    flush!();
                    out.extend(p);
                    rest = &rest[end + 1..];
                    continue;
                }
            }
        } else if c == '{' && rest[1..].starts_with('\\') {
            // ASS override block embedded in SubRip text
            if let Some(end) = rest.find('}') {
                flush!();
                parse_ass_overrides(&rest[1..end], out);
                rest = &rest[end + 1..];
                continue;
            }
        } else if c == '&' && webvtt {
            let entities = [
                ("&amp;", "&"),
                ("&lt;", "<"),
                ("&gt;", ">"),
                ("&nbsp;", "\u{a0}"),
                ("&lrm;", "\u{200e}"),
                ("&rlm;", "\u{200f}"),
            ];
            if let Some((e, r)) = entities.iter().find(|(e, _)| rest.starts_with(e)) {
                buf.push_str(r);
                rest = &rest[e.len()..];
                continue;
            }
        }
        buf.push(c);
        rest = &rest[c.len_utf8()..];
    }
    flush!();
}

fn parse_payload(from: CodecId, payload: &[u8]) -> Result<Vec<Piece>> {
    let mut out = Vec::new();
    match from {
        CodecId::Subrip => parse_markup(&String::from_utf8_lossy(payload), false, &mut out),
        CodecId::WebVtt => parse_markup(&String::from_utf8_lossy(payload), true, &mut out),
        CodecId::Text => push_lines(&mut out, &String::from_utf8_lossy(payload).replace("\r\n", "\n")),
        CodecId::MovText => {
            if payload.len() >= 2 {
                let len = u16::from_be_bytes([payload[0], payload[1]]) as usize;
                let text = &payload[2..(2 + len).min(payload.len())];
                push_lines(&mut out, &String::from_utf8_lossy(text));
            }
        }
        CodecId::Ass => {
            let s = String::from_utf8_lossy(payload);
            // ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text
            let text = s.splitn(9, ',').nth(8).unwrap_or("");
            parse_ass_text(text.trim_end_matches(['\r', '\n']), &mut out);
        }
        other => return Err(Error::unsupported(format!("cannot convert subtitles from '{other}'"))),
    }
    // Trim trailing line breaks.
    while matches!(out.last(), Some(Piece::Newline)) {
        out.pop();
    }
    Ok(out)
}

fn render_tagged(pieces: &[Piece], webvtt: bool) -> String {
    let mut s = String::new();
    let mut font_open = false;
    for p in pieces {
        match p {
            Piece::Text(t) => {
                if webvtt {
                    for c in t.chars() {
                        match c {
                            '&' => s.push_str("&amp;"),
                            '<' => s.push_str("&lt;"),
                            '>' => s.push_str("&gt;"),
                            c => s.push(c),
                        }
                    }
                } else {
                    s.push_str(t);
                }
            }
            Piece::Newline => s.push('\n'),
            Piece::Italic(on) => s.push_str(if *on { "<i>" } else { "</i>" }),
            Piece::Bold(on) => s.push_str(if *on { "<b>" } else { "</b>" }),
            Piece::Underline(on) => s.push_str(if *on { "<u>" } else { "</u>" }),
            Piece::Strike(on) if !webvtt => s.push_str(if *on { "<s>" } else { "</s>" }),
            Piece::Color(c) if !webvtt => {
                if font_open {
                    s.push_str("</font>");
                    font_open = false;
                }
                if let Some(c) = c {
                    s.push_str(&format!("<font color=\"#{c:06x}\">"));
                    font_open = true;
                }
            }
            Piece::Align(n) if !webvtt => s.push_str(&format!("{{\\an{n}}}")),
            _ => {}
        }
    }
    if font_open {
        s.push_str("</font>");
    }
    s
}

fn render_plain(pieces: &[Piece]) -> String {
    let mut s = String::new();
    for p in pieces {
        match p {
            Piece::Text(t) => s.push_str(t),
            Piece::Newline => s.push('\n'),
            _ => {}
        }
    }
    s
}

fn render_ass(pieces: &[Piece]) -> String {
    let mut s = String::new();
    for p in pieces {
        match p {
            Piece::Text(t) => s.push_str(t),
            Piece::Newline => s.push_str("\\N"),
            Piece::Italic(on) => s.push_str(if *on { "{\\i1}" } else { "{\\i0}" }),
            Piece::Bold(on) => s.push_str(if *on { "{\\b1}" } else { "{\\b0}" }),
            Piece::Underline(on) => s.push_str(if *on { "{\\u1}" } else { "{\\u0}" }),
            Piece::Strike(on) => s.push_str(if *on { "{\\s1}" } else { "{\\s0}" }),
            Piece::Color(None) => s.push_str("{\\c}"),
            Piece::Color(Some(rgb)) => {
                let bgr = ((rgb & 0xff) << 16) | (rgb & 0xff00) | (rgb >> 16);
                s.push_str(&format!("{{\\c&H{bgr:X}&}}"));
            }
            Piece::Align(n) => s.push_str(&format!("{{\\an{n}}}")),
        }
    }
    s
}

/// Convert one cue payload between text subtitle codecs (`subrip`, `webvtt`, `ass`,
/// `mov_text`, `text`), translating the basic styling tags (`<i>`, `<b>`, `<u>`,
/// `{\i1}`, colours, `\N` ⇄ newline) and dropping what the target cannot express.
///
/// `read_order` is the running cue number, needed for ASS output (first field).
pub fn convert_packet(from: CodecId, to: CodecId, payload: &[u8], read_order: u64) -> Result<Vec<u8>> {
    if !is_text_subtitle(to) {
        return Err(Error::unsupported(format!("cannot convert subtitles to '{to}'")));
    }
    if from == to {
        return Ok(payload.to_vec());
    }
    let pieces = parse_payload(from, payload)?;
    Ok(match to {
        CodecId::Subrip => render_tagged(&pieces, false).into_bytes(),
        CodecId::WebVtt => render_tagged(&pieces, true).into_bytes(),
        CodecId::Text => render_plain(&pieces).into_bytes(),
        CodecId::MovText => {
            let mut text = render_plain(&pieces);
            let mut len = text.len().min(u16::MAX as usize);
            while !text.is_char_boundary(len) {
                len -= 1;
            }
            text.truncate(len);
            let mut out = Vec::with_capacity(len + 2);
            out.extend_from_slice(&(len as u16).to_be_bytes());
            out.extend_from_slice(text.as_bytes());
            out
        }
        _ => format!("{read_order},0,Default,,0,0,0,,{}", render_ass(&pieces)).into_bytes(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(from: CodecId, to: CodecId, s: &str) -> String {
        String::from_utf8(convert_packet(from, to, s.as_bytes(), 7).unwrap()).unwrap()
    }

    #[test]
    fn timestamps() {
        assert_eq!(parse_timestamp("00:00:01,000"), Some((1000, 12)));
        assert_eq!(parse_timestamp("01:02:03.5"), Some((3_723_500, 10)));
        assert_eq!(parse_timestamp("00:01.250"), Some((1250, 9)));
        assert_eq!(parse_timestamp("123:00:00.001"), Some((442_800_001, 13)));
        assert_eq!(parse_timestamp("abc"), None);
        assert_eq!(parse_timestamp("12"), None);
        assert_eq!(parse_timestamp("00:00:99.000"), None);
        let (s, e, rest) = parse_timing_line("00:00:01,000 --> 00:00:02,500  X1:1 Y1:2").unwrap();
        assert_eq!((s, e, rest), (1000, 2500, "X1:1 Y1:2"));
        assert!(parse_timing_line("1").is_none());
        assert!(parse_timing_line("a --> b").is_none());
    }

    #[test]
    fn decode() {
        assert_eq!(decode_text(b"\xef\xbb\xbfa\r\nb\rc"), "a\nb\nc");
        assert_eq!(decode_text(&[0xff, 0xfe, b'h', 0, b'i', 0]), "hi");
        assert_eq!(decode_text(&[0xfe, 0xff, 0, b'h', 0, b'i']), "hi");
        assert_eq!(decode_text(&[b'c', 0xe9]), "c\u{e9}");
    }

    #[test]
    fn srt_to_ass_and_back() {
        let ass = conv(CodecId::Subrip, CodecId::Ass, "Hello <i>world</i>\nsecond <b>line</b>");
        assert_eq!(ass, "7,0,Default,,0,0,0,,Hello {\\i1}world{\\i0}\\Nsecond {\\b1}line{\\b0}");
        assert_eq!(conv(CodecId::Ass, CodecId::Subrip, &ass), "Hello <i>world</i>\nsecond <b>line</b>");
        assert_eq!(
            conv(CodecId::Subrip, CodecId::Ass, "<font color=\"#ff0000\">red</font> {\\an8}top"),
            "7,0,Default,,0,0,0,,{\\c&HFF&}red{\\c} {\\an8}top"
        );
        assert_eq!(
            conv(CodecId::Ass, CodecId::Subrip, "0,0,Default,,0,0,0,,{\\c&HFF0000&}blue{\\c}, with comma"),
            "<font color=\"#0000ff\">blue</font>, with comma"
        );
    }

    #[test]
    fn to_plain() {
        assert_eq!(conv(CodecId::Subrip, CodecId::Text, "a <i>b</i> < c > d"), "a b < c > d");
        assert_eq!(conv(CodecId::Ass, CodecId::Text, "1,0,S,,0,0,0,,{\\pos(1,2)\\i1}x\\Ny\\hz"), "x\ny\u{a0}z");
        assert_eq!(
            conv(CodecId::WebVtt, CodecId::Text, "<v Bob>Hi &amp; <c.loud>bye</c></v><00:00:01.000>!"),
            "Hi & bye!"
        );
        let m = convert_packet(CodecId::Subrip, CodecId::MovText, b"<u>hey</u>", 0).unwrap();
        assert_eq!(m, [0, 3, b'h', b'e', b'y']);
        assert_eq!(conv(CodecId::MovText, CodecId::Subrip, "\0\x02ok trailing"), "ok");
        assert_eq!(convert_packet(CodecId::MovText, CodecId::Text, &[0, 50, b'a'], 0).unwrap(), b"a");
    }

    #[test]
    fn webvtt() {
        assert_eq!(
            conv(CodecId::Subrip, CodecId::WebVtt, "<i>a</i> & <font color=\"red\">b</font> 1<2"),
            "<i>a</i> &amp; b 1&lt;2"
        );
        assert_eq!(conv(CodecId::WebVtt, CodecId::Subrip, "<i.x>a</i> &lt;b&gt;"), "<i>a</i> <b>");
        assert_eq!(conv(CodecId::Text, CodecId::Ass, "a\nb"), "7,0,Default,,0,0,0,,a\\Nb");
        assert_eq!(conv(CodecId::Subrip, CodecId::Subrip, "<x>"), "<x>");
        assert!(convert_packet(CodecId::Subrip, CodecId::DvdSubtitle, b"", 0).is_err());
        assert!(convert_packet(CodecId::DvdSubtitle, CodecId::Subrip, b"", 0).is_err());
    }
}
