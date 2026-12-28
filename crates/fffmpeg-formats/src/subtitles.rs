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
    /// Back to the plain style (`{\r}`).
    Reset,
    /// RGB colour, `None` = back to the default.
    Color(Option<u32>),
    /// Font size and name, `None` = back to the default.
    Size(Option<u32>),
    Face(Option<String>),
    /// An ASS override block that only ASS can carry (`{\pos(1,2)}`).
    Raw(String),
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

/// `#rrggbb`, with or without the `#` and with an alpha that is not used, or a name.
fn parse_html_color(v: &str) -> Option<u32> {
    let hex = v.strip_prefix('#').unwrap_or(v);
    if let Some((_, rgb)) = fffmpeg_core::colors::NAMED_COLORS.iter().find(|(n, _)| n.eq_ignore_ascii_case(v)) {
        return Some(*rgb);
    }
    match hex.len() {
        6 => u32::from_str_radix(hex, 16).ok(),
        8 => u32::from_str_radix(hex, 16).ok().map(|c| c >> 8),
        _ => None,
    }
}

/// The value of an attribute in the text behind a tag's name.
fn html_attribute<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let lower = attrs.to_ascii_lowercase();
    let v = attrs[lower.find(name)? + name.len()..].trim_start().strip_prefix('=')?.trim_start();
    match v.chars().next() {
        Some(q @ ('"' | '\'')) => v[1..].split(q).next(),
        _ => v.split(char::is_whitespace).next(),
    }
    .filter(|v| !v.is_empty())
}

/// What a `<font>` tag sets.
#[derive(Default, Clone)]
struct Font {
    color: Option<u32>,
    size: Option<u32>,
    face: Option<String>,
}

/// Open or close a `<font>`: a closed one gives way to what the outer ones say.
fn font_tag(open: &mut Vec<Font>, attrs: Option<&str>, out: &mut Vec<Piece>) {
    match attrs {
        Some(attrs) => {
            let f = Font {
                color: html_attribute(attrs, "color").and_then(parse_html_color),
                size: html_attribute(attrs, "size").and_then(|v| v.parse().ok()),
                face: html_attribute(attrs, "face").map(str::to_string),
            };
            out.extend(f.color.map(|c| Piece::Color(Some(c))));
            out.extend(f.size.map(|n| Piece::Size(Some(n))));
            out.extend(f.face.clone().map(|n| Piece::Face(Some(n))));
            open.push(f);
        }
        None => {
            let Some(f) = open.pop() else { return };
            let outer = open.iter().rev();
            if f.size.is_some() {
                out.push(Piece::Size(outer.clone().find_map(|o| o.size)));
            }
            if f.color.is_some() {
                out.push(Piece::Color(outer.clone().find_map(|o| o.color)));
            }
            if f.face.is_some() {
                out.push(Piece::Face(outer.clone().find_map(|o| o.face.clone())));
            }
        }
    }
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
        } else if let Some(v) = tag.strip_prefix("fs").filter(|v| v.bytes().all(|c| c.is_ascii_digit())) {
            out.push(Piece::Size(v.parse().ok()));
        } else if let Some(v) = tag.strip_prefix("fn") {
            out.push(Piece::Face((!v.is_empty()).then(|| v.to_string())));
        } else if tag == "r" {
            out.push(Piece::Reset);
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
    let mut fonts: Vec<Font> = Vec::new();
    macro_rules! flush {
        () => {
            push_lines(out, &std::mem::take(&mut buf))
        };
    }
    while let Some(c) = rest.chars().next() {
        if c == '<' {
            if let Some(end) = rest[1..].find(['<', '>']).map(|e| e + 1).filter(|e| rest[*e..].starts_with('>')) {
                let inner = rest[1..end].trim_start();
                let (closing, body) = match inner.strip_prefix('/') {
                    Some(b) => (true, b),
                    None => (false, inner),
                };
                let name_len = body.find(|ch: char| !ch.is_ascii_alphanumeric()).unwrap_or(body.len());
                let name = body[..name_len].to_ascii_lowercase();
                let attrs = &body[name_len..];
                let piece = match name.as_str() {
                    _ if attrs.starts_with('/') && name != "br" => Some(Vec::new()),
                    "i" | "em" => Some(vec![Piece::Italic(!closing)]),
                    "b" | "strong" => Some(vec![Piece::Bold(!closing)]),
                    "u" => Some(vec![Piece::Underline(!closing)]),
                    "s" | "strike" | "del" if !webvtt => Some(vec![Piece::Strike(!closing)]),
                    "font" if !webvtt => {
                        let mut p = Vec::new();
                        font_tag(&mut fonts, (!closing).then_some(attrs), &mut p);
                        Some(p)
                    }
                    "br" if !webvtt => Some(vec![Piece::Newline]),
                    "c" | "v" | "lang" | "ruby" | "rt" if webvtt => Some(Vec::new()),
                    _ => {
                        // WebVTT karaoke timestamp: <00:00:01.000>
                        let stamp = || parse_timestamp(inner).is_some_and(|(_, n)| n == inner.len());
                        // ... and tags nobody knows, which are left out. A mail address in
                        // angle brackets is not a tag.
                        let end = attrs.is_empty() || attrs.starts_with(char::is_whitespace);
                        let end = end && !rest[1..].starts_with(' ');
                        if (!name.is_empty() && end) || (webvtt && !closing && stamp()) {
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
            // An ASS override block: of these an alignment is kept, and what takes
            // arguments; ffmpeg drops the others (styles have tags of their own).
            if let Some(end) = rest.find('}') {
                flush!();
                let block = &rest[2..end];
                match block.strip_prefix("an").map(str::parse) {
                    Some(Ok(n @ 1..=9)) => out.push(Piece::Align(n)),
                    _ if block.contains('(') => out.push(Piece::Raw(rest[..=end].to_string())),
                    _ => {}
                }
                rest = &rest[end + 1..];
                continue;
            }
        } else if !webvtt && rest.starts_with("\\N") {
            flush!();
            out.push(Piece::Newline);
            rest = &rest[2..];
            continue;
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

/// Text with style runs (`start`, `end` in characters, `face` as in `styl`).
struct Run {
    start: usize,
    end: usize,
    /// 1 bold, 2 italic, 4 underlined.
    face: u8,
    /// In points.
    size: u8,
}

/// The font size of the sample descriptions ffmpeg and we write.
const TX3G_SIZE: u8 = 16;

/// The style runs of a timed text sample (3GPP TS 26.245, 5.17.1.1): `boxes` is what
/// follows the text.
fn parse_styl(mut boxes: &[u8]) -> Vec<Run> {
    let mut runs = Vec::new();
    while boxes.len() >= 8 {
        let size = u32::from_be_bytes([boxes[0], boxes[1], boxes[2], boxes[3]]) as usize;
        let Some(body) = boxes.get(8..size) else { break };
        if &boxes[4..8] == b"styl" && body.len() >= 2 {
            for e in body[2..].chunks_exact(12).take(u16::from_be_bytes([body[0], body[1]]) as usize) {
                let at = |i: usize| u16::from_be_bytes([e[i], e[i + 1]]) as usize;
                if at(0) < at(2) {
                    runs.push(Run { start: at(0), end: at(2), face: e[6], size: e[7] });
                }
            }
        }
        boxes = &boxes[size..];
    }
    runs
}

fn push_styled(out: &mut Vec<Piece>, text: &str, runs: &[Run]) {
    let mut at = 0;
    let mut rest = text;
    // cut off the next characters up to position `to`
    let mut take = |to: usize, at: &mut usize| {
        let n = to.saturating_sub(*at);
        let cut = rest.char_indices().nth(n).map_or(rest.len(), |(i, _)| i);
        let (head, tail) = rest.split_at(cut);
        rest = tail;
        *at = (*at).max(to);
        head
    };
    for r in runs.iter().filter(|r| r.face & 7 != 0 || r.size != TX3G_SIZE) {
        if r.start < at {
            continue;
        }
        push_lines(out, take(r.start, &mut at));
        for (bit, piece) in [(1, Piece::Bold(true)), (2, Piece::Italic(true)), (4, Piece::Underline(true))] {
            if r.face & bit != 0 {
                out.push(piece);
            }
        }
        if r.size != TX3G_SIZE {
            out.push(Piece::Size(Some(r.size.into())));
        }
        push_lines(out, take(r.end, &mut at));
        out.push(Piece::Reset);
    }
    push_lines(out, take(usize::MAX, &mut at));
}

/// The `styl` box for the bold, italic, underlined and larger or smaller parts of a cue, if it has any.
fn render_styl(pieces: &[Piece]) -> Vec<u8> {
    let mut runs: Vec<Run> = Vec::new();
    let (mut face, mut size, mut at) = (0u8, TX3G_SIZE, 0usize);
    let set = |face: &mut u8, bit: u8, on: bool| *face = if on { *face | bit } else { *face & !bit };
    for p in pieces {
        let n = match p {
            Piece::Bold(on) => {
                set(&mut face, 1, *on);
                0
            }
            Piece::Italic(on) => {
                set(&mut face, 2, *on);
                0
            }
            Piece::Underline(on) => {
                set(&mut face, 4, *on);
                0
            }
            Piece::Size(n) => {
                size = n.map_or(TX3G_SIZE, |n| n.clamp(0, 255) as u8);
                0
            }
            Piece::Reset => {
                (face, size) = (0, TX3G_SIZE);
                0
            }
            Piece::Newline => 1,
            Piece::Text(t) => t.chars().count(),
            _ => 0,
        };
        if n > 0 && (face != 0 || size != TX3G_SIZE) {
            match runs.last_mut().filter(|r| r.end == at && (r.face, r.size) == (face, size)) {
                Some(r) => r.end += n,
                None => runs.push(Run { start: at, end: at + n, face, size }),
            }
        }
        at += n;
    }
    runs.retain(|r| r.end <= u16::MAX as usize);
    if runs.is_empty() {
        return Vec::new();
    }
    let mut b = Vec::with_capacity(10 + runs.len() * 12);
    b.extend_from_slice(&(10 + runs.len() as u32 * 12).to_be_bytes());
    b.extend_from_slice(b"styl");
    b.extend_from_slice(&(runs.len() as u16).to_be_bytes());
    for r in &runs {
        b.extend_from_slice(&(r.start as u16).to_be_bytes());
        b.extend_from_slice(&(r.end as u16).to_be_bytes());
        // font 1 in white, the defaults of the sample description
        b.extend_from_slice(&[0, 1, r.face, r.size, 255, 255, 255, 255]);
    }
    b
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
                let styles = parse_styl(payload.get(2 + len..).unwrap_or(&[]));
                push_styled(&mut out, &String::from_utf8_lossy(text), &styles);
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
    // The tags that are open. Closing one closes those opened after it, a tag that is not
    // open is not closed, and what is left open is closed at the end, as ffmpeg does it.
    let mut open: Vec<&str> = Vec::new();
    fn close(s: &mut String, open: &mut Vec<&str>, from: usize) {
        for t in open.drain(from..).rev() {
            s.push_str(&format!("</{t}>"));
        }
    }
    fn tag<'a>(s: &mut String, open: &mut Vec<&'a str>, name: &'a str, on: bool) {
        if on {
            s.push_str(&format!("<{name}>"));
            open.push(name);
        } else if let Some(i) = open.iter().rposition(|t| *t == name) {
            close(s, open, i);
        }
    }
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
            Piece::Italic(on) => tag(&mut s, &mut open, "i", *on),
            Piece::Bold(on) => tag(&mut s, &mut open, "b", *on),
            Piece::Underline(on) => tag(&mut s, &mut open, "u", *on),
            Piece::Strike(on) if !webvtt => tag(&mut s, &mut open, "s", *on),
            Piece::Color(Some(c)) if !webvtt => {
                s.push_str(&format!("<font color=\"#{c:06x}\">"));
                open.push("font");
            }
            Piece::Color(None) if !webvtt => tag(&mut s, &mut open, "font", false),
            Piece::Size(Some(n)) if !webvtt => {
                s.push_str(&format!("<font size=\"{n}\">"));
                open.push("font");
            }
            Piece::Face(Some(n)) if !webvtt => {
                s.push_str(&format!("<font face=\"{n}\">"));
                open.push("font");
            }
            Piece::Size(None) | Piece::Face(None) if !webvtt => tag(&mut s, &mut open, "font", false),
            Piece::Align(n) if !webvtt => s.push_str(&format!("{{\\an{n}}}")),
            Piece::Reset => close(&mut s, &mut open, 0),
            _ => {}
        }
    }
    close(&mut s, &mut open, 0);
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
            Piece::Reset => s.push_str("{\\r}"),
            Piece::Color(None) => s.push_str("{\\c}"),
            Piece::Color(Some(rgb)) => {
                let bgr = ((rgb & 0xff) << 16) | (rgb & 0xff00) | (rgb >> 16);
                s.push_str(&format!("{{\\c&H{bgr:X}&}}"));
            }
            Piece::Size(None) => s.push_str("{\\fs}"),
            Piece::Size(Some(n)) => s.push_str(&format!("{{\\fs{n}}}")),
            Piece::Face(n) => s.push_str(&format!("{{\\fn{}}}", n.as_deref().unwrap_or(""))),
            Piece::Raw(block) => s.push_str(block),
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
    reencode_packet(from, to, payload, read_order)
}

/// [`convert_packet`] for a stream that is decoded and encoded: SubRip and WebVTT are written
/// anew even when the codec stays (tags closed, unknown ones left out).
pub fn reencode_packet(from: CodecId, to: CodecId, payload: &[u8], read_order: u64) -> Result<Vec<u8>> {
    if !is_text_subtitle(to) {
        return Err(Error::unsupported(format!("cannot convert subtitles to '{to}'")));
    }
    if from == to && !matches!(to, CodecId::Subrip | CodecId::WebVtt) {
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
            out.extend_from_slice(&render_styl(&pieces));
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
        assert_eq!(m[..5], [0, 3, b'h', b'e', b'y']);
        // one style record: characters 0 to 3, font 1, underlined, 16 points, white
        assert_eq!(m[5..], *b"\0\0\0\x16styl\0\x01\0\0\0\x03\0\x01\x04\x10\xff\xff\xff\xff");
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
