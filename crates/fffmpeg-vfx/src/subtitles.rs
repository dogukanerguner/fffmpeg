//! `subtitles` and `ass`: burn text subtitles into the picture.
//!
//! SubRip (`.srt`), WebVTT (`.vtt`) and ASS/SSA scripts are parsed here; subtitle
//! streams inside media containers come through a loader that the application installs
//! with [`set_container_loader`] (this crate has no demuxers).
//!
//! This is not libass: the text is drawn with the `drawtext` glyph machinery (the
//! built-in stroke font, or a TrueType file found in `fontsdir`), with outline, shadow or
//! opaque box, colours, the nine alignments, margins, `\pos`, automatic line wrapping
//! and stacking of simultaneous cues. Supported overrides: `\an` / `\a`, `\pos`, `\c` /
//! `\1c`, `\b`, `\fs`, `\r`, `\N`, `\n`, `\h`, drawings (`\p`) are skipped; SubRip /
//! WebVTT markup: `<b>`, `<font color>`, entities. Italics, underline, rotation, karaoke,
//! animation (`\t`, `\move`, `\fad`) and per-character scaling are recognised and
//! ignored.
use crate::color::Rgba;
use crate::common::{check_known, opt, opt_bool, wrap, VideoFilter};
use crate::draw::blend::{self, Paint};
use crate::draw::font::Font;
use fffmpeg_core::rational::ts_to_secs;
use fffmpeg_core::{flog, Error, Filter, LinkInfo, Options, PixelFormat, Result, VideoFrame};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Style {
    pub name: String,
    pub font_name: String,
    pub font_size: f32,
    pub primary: Rgba,
    pub outline_colour: Rgba,
    pub back: Rgba,
    pub bold: bool,
    pub italic: bool,
    /// 1 = outline + shadow, 3 = opaque box.
    pub border_style: i32,
    pub outline: f32,
    pub shadow: f32,
    /// Numpad alignment (1..=9).
    pub alignment: u8,
    pub margin_l: i32,
    pub margin_r: i32,
    pub margin_v: i32,
}

impl Default for Style {
    /// The style ffmpeg gives to converted SubRip / WebVTT text.
    fn default() -> Style {
        Style {
            name: "Default".into(),
            font_name: "Arial".into(),
            font_size: 16.0,
            primary: Rgba { r: 255, g: 255, b: 255, a: 255 },
            outline_colour: Rgba { r: 0, g: 0, b: 0, a: 255 },
            back: Rgba { r: 0, g: 0, b: 0, a: 255 },
            bold: false,
            italic: false,
            border_style: 1,
            outline: 1.0,
            shadow: 0.0,
            alignment: 2,
            margin_l: 10,
            margin_r: 10,
            margin_v: 10,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    pub start_ms: i64,
    pub end_ms: i64,
    pub style: usize,
    /// Text with ASS override blocks and/or HTML-like markup.
    pub text: String,
    pub layer: i32,
    /// Per-cue margins (0 = the style's).
    pub margins: [i32; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Script {
    pub play_res: (i32, i32),
    pub styles: Vec<Style>,
    pub cues: Vec<Cue>,
}

impl Script {
    fn plain(cues: Vec<Cue>) -> Script {
        Script { play_res: (384, 288), styles: vec![Style::default()], cues }
    }
}

// ---------------------------------------------------------------------------------------
// Parsers
// ---------------------------------------------------------------------------------------

/// `HH:MM:SS,mmm`, `MM:SS.mmm`, `H:MM:SS.cc` → milliseconds.
pub fn parse_timestamp(s: &str) -> Option<i64> {
    let s = s.trim();
    let (main, frac) = match s.rfind([',', '.']) {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, ""),
    };
    let mut secs = 0i64;
    let parts: Vec<&str> = main.split(':').collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    for p in &parts {
        let v: i64 = p.trim().parse().ok()?;
        if !(0..1_000_000).contains(&v) {
            return None;
        }
        secs = secs * 60 + v;
    }
    let ms = if frac.is_empty() {
        0
    } else {
        let digits: String = frac.chars().take_while(|c| c.is_ascii_digit()).take(3).collect();
        if digits.is_empty() {
            return None;
        }
        let v: i64 = digits.parse().ok()?;
        v * 10i64.pow(3 - digits.len() as u32)
    };
    Some(secs * 1000 + ms)
}

fn timing_line(line: &str) -> Option<(i64, i64)> {
    let (a, b) = line.split_once("-->")?;
    let start = parse_timestamp(a)?;
    let end = parse_timestamp(b.split_whitespace().next()?)?;
    Some((start, end))
}

/// SubRip and WebVTT share the cue layout: optional identifier, timing line, text.
pub fn parse_srt(text: &str) -> Script {
    let mut cues = Vec::new();
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let mut i = 0;
    while i < lines.len() {
        let Some((start, end)) = timing_line(lines[i]) else {
            i += 1;
            continue;
        };
        i += 1;
        let mut body: Vec<&str> = Vec::new();
        while i < lines.len() && !lines[i].trim().is_empty() {
            // A cue without a blank line before the next one: stop at "N" + timing.
            if lines[i].trim().parse::<u64>().is_ok() && lines.get(i + 1).is_some_and(|l| timing_line(l).is_some()) {
                break;
            }
            if timing_line(lines[i]).is_some() {
                break;
            }
            body.push(lines[i]);
            i += 1;
        }
        if end > start && !body.is_empty() {
            cues.push(Cue { start_ms: start, end_ms: end, style: 0, text: body.join("\n"), layer: 0, margins: [0; 3] });
        }
    }
    Script::plain(cues)
}

/// `&HAABBGGRR`, `&HBBGGRR&`, a decimal number: ASS colours (alpha 0 = opaque).
pub fn parse_ass_colour(s: &str) -> Option<Rgba> {
    let t = s.trim().trim_matches('&').trim_end_matches('&');
    let v = if let Some(h) = t.strip_prefix(['H', 'h']) {
        u32::from_str_radix(h.trim_end_matches('&'), 16).ok()?
    } else if let Some(h) = t.strip_prefix("0x") {
        u32::from_str_radix(h, 16).ok()?
    } else {
        t.parse::<i64>().ok()? as u32
    };
    Some(Rgba {
        r: (v & 0xff) as u8,
        g: ((v >> 8) & 0xff) as u8,
        b: ((v >> 16) & 0xff) as u8,
        a: 255 - (v >> 24) as u8,
    })
}

fn set_style_field(st: &mut Style, key: &str, val: &str) {
    let val = val.trim();
    let num = || val.parse::<f32>().ok();
    match key.trim().to_ascii_lowercase().as_str() {
        "name" => st.name = val.to_string(),
        "fontname" => st.font_name = val.to_string(),
        "fontsize" => {
            if let Some(v) = num().filter(|v| *v > 0.0) {
                st.font_size = v
            }
        }
        "primarycolour" | "primarycolor" => {
            if let Some(c) = parse_ass_colour(val) {
                st.primary = c
            }
        }
        "outlinecolour" | "outlinecolor" | "tertiarycolour" => {
            if let Some(c) = parse_ass_colour(val) {
                st.outline_colour = c
            }
        }
        "backcolour" | "backcolor" => {
            if let Some(c) = parse_ass_colour(val) {
                st.back = c
            }
        }
        "bold" => st.bold = num().is_some_and(|v| v != 0.0),
        "italic" => st.italic = num().is_some_and(|v| v != 0.0),
        "borderstyle" => st.border_style = num().map_or(1, |v| v as i32),
        "outline" => st.outline = num().unwrap_or(0.0).clamp(0.0, 32.0),
        "shadow" => st.shadow = num().unwrap_or(0.0).clamp(0.0, 32.0),
        "alignment" => {
            if let Some(v) = num().map(|v| v as i32).filter(|v| (1..=9).contains(v)) {
                st.alignment = v as u8
            }
        }
        "marginl" => st.margin_l = num().map_or(0, |v| v as i32),
        "marginr" => st.margin_r = num().map_or(0, |v| v as i32),
        "marginv" => st.margin_v = num().map_or(0, |v| v as i32),
        _ => {}
    }
}

/// SSA (v4) alignment numbers → numpad.
fn legacy_alignment(a: i32) -> u8 {
    let h = match a & 3 {
        1 => 0,
        3 => 2,
        _ => 1,
    };
    let v = if a & 4 != 0 {
        6
    } else if a & 8 != 0 {
        3
    } else {
        0
    };
    (1 + h + v) as u8
}

fn ass_fields(line: &str, n: usize) -> Vec<&str> {
    line.splitn(n.max(1), ',').collect()
}

/// One `Dialogue:` payload in the order of `format` (lower-case field names).
fn ass_event(format: &[String], rest: &str, styles: &[Style], times: Option<(i64, i64)>) -> Option<Cue> {
    let f = ass_fields(rest, format.len());
    let get = |name: &str| format.iter().position(|x| x == name).and_then(|i| f.get(i)).map(|s| s.trim());
    let (start, end) = match times {
        Some(t) => t,
        None => (parse_timestamp(get("start")?)?, parse_timestamp(get("end")?)?),
    };
    let style_name = get("style").unwrap_or("Default").trim_start_matches('*');
    let style = styles.iter().position(|s| s.name.eq_ignore_ascii_case(style_name)).unwrap_or(0);
    let m = |n: &str| get(n).and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
    // The text is the last field and keeps its commas; do not trim its inner spaces.
    let text = format.iter().position(|x| x == "text").and_then(|i| f.get(i)).copied().unwrap_or("");
    if end <= start {
        return None;
    }
    Some(Cue {
        start_ms: start,
        end_ms: end,
        style,
        text: text.to_string(),
        layer: get("layer").and_then(|v| v.parse().ok()).unwrap_or(0),
        margins: [m("marginl"), m("marginr"), m("marginv")],
    })
}

const ASS_EVENT_FORMAT: &[&str] =
    &["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"];
/// Matroska block layout of an ASS event.
const ASS_MKV_FORMAT: &[&str] =
    &["readorder", "layer", "style", "name", "marginl", "marginr", "marginv", "effect", "text"];

/// The `[Script Info]` and style sections of an ASS / SSA script.
fn parse_ass_header(text: &str) -> (Script, Vec<String>) {
    let mut script = Script { play_res: (0, 0), styles: Vec::new(), cues: Vec::new() };
    let mut style_format: Vec<String> = Vec::new();
    let mut event_format: Vec<String> = ASS_EVENT_FORMAT.iter().map(|s| s.to_string()).collect();
    let mut section = String::new();
    let mut ssa = false;
    for line in text.lines() {
        let line = line.trim_end_matches('\r').trim_start_matches('\u{feff}');
        let t = line.trim();
        if t.starts_with('[') && t.ends_with(']') {
            section = t.to_ascii_lowercase();
            ssa = section == "[v4 styles]";
            continue;
        }
        let Some((key, val)) = t.split_once(':') else { continue };
        let key = key.trim().to_ascii_lowercase();
        let val = val.trim_start();
        match (section.as_str(), key.as_str()) {
            ("[script info]", "playresx") => script.play_res.0 = val.trim().parse().unwrap_or(0),
            ("[script info]", "playresy") => script.play_res.1 = val.trim().parse().unwrap_or(0),
            ("[v4+ styles]" | "[v4 styles]", "format") => {
                style_format = val.split(',').map(|s| s.trim().to_ascii_lowercase()).collect()
            }
            ("[v4+ styles]" | "[v4 styles]", "style") => {
                let mut st = Style { alignment: 2, ..Style::default() };
                let f: Vec<&str> = val.split(',').collect();
                let fmt: Vec<String> = if style_format.is_empty() {
                    "name,fontname,fontsize,primarycolour,secondarycolour,outlinecolour,backcolour,bold,italic,underline,strikeout,scalex,scaley,spacing,angle,borderstyle,outline,shadow,alignment,marginl,marginr,marginv,encoding"
                        .split(',')
                        .map(|s| s.to_string())
                        .collect()
                } else {
                    style_format.clone()
                };
                for (k, v) in fmt.iter().zip(f.iter()) {
                    if k == "alignment" && ssa {
                        st.alignment = legacy_alignment(v.trim().parse().unwrap_or(2));
                    } else {
                        set_style_field(&mut st, k, v);
                    }
                }
                script.styles.push(st);
            }
            ("[events]", "format") => event_format = val.split(',').map(|s| s.trim().to_ascii_lowercase()).collect(),
            _ => {}
        }
    }
    if script.styles.is_empty() {
        script.styles.push(Style::default());
    }
    // libass falls back to 384x288 (and derives one from the other at 4:3).
    script.play_res = match script.play_res {
        (0, 0) => (384, 288),
        (0, y) => (if y == 1024 { 1280 } else { y * 4 / 3 }, y),
        (x, 0) => (x, if x == 1280 { 1024 } else { x * 3 / 4 }),
        r => r,
    };
    (script, event_format)
}

pub fn parse_ass(text: &str) -> Script {
    let (mut script, format) = parse_ass_header(text);
    let mut in_events = false;
    for line in text.lines() {
        let t = line.trim_end_matches('\r').trim_start();
        if t.starts_with('[') {
            in_events = t.trim().eq_ignore_ascii_case("[events]");
            continue;
        }
        if !in_events {
            continue;
        }
        if let Some(rest) = t.strip_prefix("Dialogue:") {
            if let Some(c) = ass_event(&format, rest.trim_start(), &script.styles, None) {
                script.cues.push(c);
            }
        }
    }
    script
}

/// Parse a subtitle text file by its content (and name).
pub fn parse_text(name: &str, text: &str) -> Result<Script> {
    let text = text.trim_start_matches('\u{feff}');
    let lower = name.to_ascii_lowercase();
    let mut cut = text.len().min(4096);
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    let head = &text[..cut];
    if head.contains("[Script Info]") || head.contains("[V4+ Styles]") || head.contains("[Events]") {
        return Ok(parse_ass(text));
    }
    if head.trim_start().starts_with("WEBVTT") || text.contains("-->") {
        return Ok(parse_srt(text));
    }
    if lower.ends_with(".ass") || lower.ends_with(".ssa") {
        return Ok(parse_ass(text));
    }
    Err(Error::invalid(format!("{name}: no subtitles found (SubRip, WebVTT and ASS/SSA text is supported)")))
}

// ---------------------------------------------------------------------------------------
// Subtitle streams of media files
// ---------------------------------------------------------------------------------------

/// The packets of one subtitle stream, as a demuxer delivers them.
pub struct StreamCues {
    /// ffmpeg codec name: `subrip`, `ass`, `ssa`, `webvtt`, `mov_text`, `text`.
    pub codec: String,
    /// For `ass`: the script header.
    pub extradata: Vec<u8>,
    /// `(start ms, duration ms, payload)`.
    pub packets: Vec<(i64, i64, Vec<u8>)>,
}

/// Opens `path` and returns the `index`-th subtitle stream (`None` = the first one).
pub type ContainerLoader = fn(path: &str, index: Option<usize>) -> Result<StreamCues>;

static LOADER: OnceLock<ContainerLoader> = OnceLock::new();

/// Install the function that reads subtitle streams out of media containers.
pub fn set_container_loader(f: ContainerLoader) {
    let _ = LOADER.set(f);
}

/// Turn demuxed subtitle packets into a script.
pub fn script_from_stream(s: &StreamCues) -> Result<Script> {
    let text_of = |p: &[u8]| String::from_utf8_lossy(p).into_owned();
    match s.codec.as_str() {
        "ass" | "ssa" => {
            let (mut script, _) = parse_ass_header(&text_of(&s.extradata));
            let fmt: Vec<String> = ASS_MKV_FORMAT.iter().map(|x| x.to_string()).collect();
            for (start, dur, payload) in &s.packets {
                let line = text_of(payload);
                let line = line.trim_end_matches(['\r', '\n', '\0']);
                // Some files store whole "Dialogue:" lines.
                let cue = match line.strip_prefix("Dialogue:") {
                    Some(rest) => {
                        let f: Vec<String> = ASS_EVENT_FORMAT.iter().map(|x| x.to_string()).collect();
                        ass_event(&f, rest.trim_start(), &script.styles, Some((*start, start + dur)))
                    }
                    None => ass_event(&fmt, line, &script.styles, Some((*start, start + dur))),
                };
                script.cues.extend(cue);
            }
            Ok(script)
        }
        "subrip" | "srt" | "webvtt" | "text" | "mov_text" => {
            let mut cues = Vec::new();
            for (start, dur, payload) in &s.packets {
                let body: &[u8] = if s.codec == "mov_text" {
                    if payload.len() < 2 {
                        continue;
                    }
                    let n = u16::from_be_bytes([payload[0], payload[1]]) as usize;
                    &payload[2..(2 + n).min(payload.len())]
                } else {
                    payload
                };
                let text = text_of(body);
                let text = text.trim_end_matches(['\r', '\n', '\0']);
                if !text.is_empty() && *dur > 0 {
                    cues.push(Cue {
                        start_ms: *start,
                        end_ms: start + dur,
                        style: 0,
                        text: text.to_string(),
                        layer: 0,
                        margins: [0; 3],
                    });
                }
            }
            Ok(Script::plain(cues))
        }
        other => {
            Err(Error::unsupported(format!("subtitles: only text subtitles can be rendered (the stream is '{other}')")))
        }
    }
}

// ---------------------------------------------------------------------------------------
// Markup
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub text: String,
    pub colour: Option<Rgba>,
    pub bold: bool,
    pub size: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Markup {
    pub lines: Vec<Vec<Span>>,
    pub alignment: Option<u8>,
    pub pos: Option<(f32, f32)>,
}

fn html_colour(s: &str) -> Option<Rgba> {
    let s = s.trim().trim_matches(['"', '\'']);
    if let Some(h) = s.strip_prefix('#') {
        if h.len() == 6 {
            let v = u32::from_str_radix(h, 16).ok()?;
            return Some(Rgba { r: (v >> 16) as u8, g: (v >> 8) as u8, b: v as u8, a: 255 });
        }
        return None;
    }
    Rgba::parse(s).ok()
}

/// Split cue text into lines of uniformly formatted spans.
pub fn parse_markup(text: &str, style_bold: bool) -> Markup {
    let mut m = Markup::default();
    let mut line: Vec<Span> = Vec::new();
    let mut cur = String::new();
    let mut colour: Option<Rgba> = None;
    let mut bold = style_bold;
    let mut size: Option<f32> = None;
    let mut font_stack: Vec<Option<Rgba>> = Vec::new();
    let mut drawing = false;
    macro_rules! flush {
        () => {
            if !cur.is_empty() {
                line.push(Span { text: std::mem::take(&mut cur), colour, bold, size });
            }
        };
    }
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '{' => {
                let Some(end) = chars[i..].iter().position(|x| *x == '}') else {
                    cur.push(c);
                    i += 1;
                    continue;
                };
                let block: String = chars[i + 1..i + end].iter().collect();
                i += end + 1;
                if !block.contains('\\') {
                    continue; // a comment
                }
                flush!();
                for tag in block.split('\\').skip(1) {
                    let tag = tag.trim();
                    let arg = |p: &str| tag.strip_prefix(p).map(str::trim);
                    if let Some(a) = arg("an").and_then(|a| a.parse::<u8>().ok()) {
                        if (1..=9).contains(&a) && m.alignment.is_none() {
                            m.alignment = Some(a);
                        }
                    } else if let Some(p) = arg("pos") {
                        let p = p.trim_matches(['(', ')']);
                        if let Some((x, y)) = p.split_once(',') {
                            if let (Ok(x), Ok(y)) = (x.trim().parse(), y.trim().parse()) {
                                m.pos.get_or_insert((x, y));
                            }
                        }
                    } else if let Some(a) = arg("fs").filter(|a| a.chars().next().is_some_and(|c| c.is_ascii_digit())) {
                        size = a.parse::<f32>().ok().filter(|v| *v > 0.0);
                    } else if let Some(a) =
                        arg("1c").or_else(|| arg("c")).filter(|a| a.is_empty() || a.starts_with('&'))
                    {
                        colour = if a.is_empty() { None } else { parse_ass_colour(a) };
                    } else if let Some(a) = arg("b").filter(|a| a.chars().all(|c| c.is_ascii_digit()) && !a.is_empty())
                    {
                        bold = a != "0";
                    } else if let Some(a) = arg("p").filter(|a| a.chars().all(|c| c.is_ascii_digit()) && !a.is_empty())
                    {
                        drawing = a != "0";
                    } else if tag == "r" || (tag.starts_with('r') && !tag.starts_with("rnd")) && arg("r").is_some() {
                        colour = None;
                        bold = style_bold;
                        size = None;
                    } else if let Some(a) = arg("a").and_then(|a| a.parse::<i32>().ok()) {
                        if m.alignment.is_none() {
                            m.alignment = Some(legacy_alignment(a));
                        }
                    }
                }
            }
            '\\' if i + 1 < chars.len() && matches!(chars[i + 1], 'N' | 'n' | 'h') => {
                match chars[i + 1] {
                    'N' => {
                        flush!();
                        m.lines.push(std::mem::take(&mut line));
                    }
                    'n' => cur.push(' '),
                    _ => cur.push('\u{a0}'),
                }
                i += 2;
            }
            '\n' => {
                flush!();
                m.lines.push(std::mem::take(&mut line));
                i += 1;
            }
            '\r' => i += 1,
            '<' => {
                let Some(end) = chars[i..].iter().position(|x| *x == '>') else {
                    cur.push(c);
                    i += 1;
                    continue;
                };
                let tag: String = chars[i + 1..i + end].iter().collect();
                let lower = tag.trim().to_ascii_lowercase();
                let name: String =
                    lower.trim_start_matches('/').chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
                let known =
                    matches!(name.as_str(), "i" | "b" | "u" | "s" | "font" | "c" | "v" | "ruby" | "rt" | "lang")
                        || lower.chars().next().is_some_and(|c| c.is_ascii_digit());
                if !known {
                    cur.push(c);
                    i += 1;
                    continue;
                }
                i += end + 1;
                flush!();
                let closing = lower.starts_with('/');
                match name.as_str() {
                    "b" => bold = if closing { style_bold } else { true },
                    "font" if closing => colour = font_stack.pop().unwrap_or(None),
                    "font" => {
                        font_stack.push(colour);
                        if let Some(p) = lower.find("color") {
                            let rest = tag.trim()[p + 5..].trim_start().trim_start_matches('=').trim_start();
                            let val: String = if let Some(q) = rest.strip_prefix(['"', '\'']) {
                                q.chars().take_while(|c| *c != '"' && *c != '\'').collect()
                            } else {
                                rest.chars().take_while(|c| !c.is_whitespace()).collect()
                            };
                            if let Some(c) = html_colour(&val) {
                                colour = Some(c);
                            }
                        }
                    }
                    _ => {}
                }
            }
            '&' => {
                let rest: String = chars[i..chars.len().min(i + 8)].iter().collect();
                let ent = [("&amp;", '&'), ("&lt;", '<'), ("&gt;", '>'), ("&nbsp;", '\u{a0}'), ("&quot;", '"')];
                match ent.iter().find(|(e, _)| rest.starts_with(e)) {
                    Some((e, ch)) => {
                        if !drawing {
                            cur.push(*ch);
                        }
                        i += e.len();
                    }
                    None => {
                        if !drawing {
                            cur.push(c);
                        }
                        i += 1;
                    }
                }
            }
            _ => {
                if !drawing {
                    cur.push(c);
                }
                i += 1;
            }
        }
    }
    flush!();
    m.lines.push(line);
    // Trim empty lines at both ends.
    while m.lines.last().is_some_and(|l| l.iter().all(|s| s.text.trim().is_empty())) {
        m.lines.pop();
    }
    while m.lines.first().is_some_and(|l| l.iter().all(|s| s.text.trim().is_empty())) {
        m.lines.remove(0);
    }
    m
}

// ---------------------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------------------

pub struct Subtitles {
    script: Script,
    font: Font,
    original_size: Option<(i32, i32)>,
    /// Order in which simultaneous cues are placed.
    order: Vec<usize>,
}

fn apply_force_style(script: &mut Script, spec: &str) {
    for item in spec.split(',') {
        let Some((key, val)) = item.split_once('=') else { continue };
        let (target, field) = match key.split_once('.') {
            Some((s, f)) => (Some(s.trim()), f),
            None => (None, key),
        };
        for st in script.styles.iter_mut() {
            if target.map_or(true, |t| st.name.eq_ignore_ascii_case(t)) {
                set_style_field(st, field, val);
            }
        }
        match field.trim().to_ascii_lowercase().as_str() {
            "playresx" => script.play_res.0 = val.trim().parse().unwrap_or(script.play_res.0),
            "playresy" => script.play_res.1 = val.trim().parse().unwrap_or(script.play_res.1),
            _ => {}
        }
    }
}

/// A TrueType / OpenType file named like the style's font in `dir`.
fn font_from_dir(dir: &str, name: &str) -> Option<Font> {
    let want = name.to_ascii_lowercase().replace(' ', "");
    let mut first = None;
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
        if !matches!(ext.as_str(), "ttf" | "otf" | "ttc") {
            continue;
        }
        let stem =
            p.file_stem().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase().replace([' ', '-', '_'], "");
        if stem == want || stem.starts_with(&want) {
            if let Ok(f) = Font::from_file(&p.to_string_lossy()) {
                return Some(f);
            }
        }
        first.get_or_insert(p);
    }
    first.and_then(|p| Font::from_file(&p.to_string_lossy()).ok())
}

impl Subtitles {
    pub fn new(o: &Options, ass_only: bool) -> Result<Subtitles> {
        let name = if ass_only { "ass" } else { "subtitles" };
        check_known(
            name,
            o,
            &[
                "filename",
                "f",
                "original_size",
                "fontsdir",
                "alpha",
                "shaping",
                "charenc",
                "stream_index",
                "si",
                "force_style",
                "wrap_unicode",
            ],
        )?;
        let Some(path) = opt(o, &["filename", "f"]) else {
            flog::log(flog::ERROR, name, "No filename provided!");
            return Err(Error::arg(format!("{name}: a required option is missing (see the message above)")));
        };
        opt_bool(o, &["alpha"], false)?;
        if let Some(enc) = opt(o, &["charenc"]) {
            let e = enc.to_ascii_lowercase().replace(['-', '_'], "");
            if e != "utf8" {
                return Err(Error::unsupported(format!(
                    "{name}: charenc '{enc}' is not supported (only UTF-8 subtitles can be read)"
                )));
            }
        }
        let si = match opt(o, &["stream_index", "si"]) {
            Some(v) => {
                Some(v.trim().parse::<i64>().map_err(|_| Error::arg(format!("{name}: invalid stream_index '{v}'")))?)
            }
            None => None,
        };
        let data = std::fs::read(path).map_err(|e| Error::arg(format!("{name}: Unable to open {path}: {e}")))?;
        let looks_text = !data.iter().take(4096).any(|b| *b == 0)
            && std::str::from_utf8(&data[..data.len().min(1024)]).is_ok()
            || data.starts_with(&[0xef, 0xbb, 0xbf]);
        let lower = path.to_ascii_lowercase();
        let text_ext = [".srt", ".ass", ".ssa", ".vtt", ".txt"].iter().any(|e| lower.ends_with(e));
        let mut script = if looks_text || text_ext {
            if si.is_some_and(|i| i > 0) {
                return Err(Error::arg(format!("{name}: Unable to locate subtitle stream in {path}")));
            }
            let text = String::from_utf8_lossy(&data);
            if ass_only {
                parse_ass(text.trim_start_matches('\u{feff}'))
            } else {
                parse_text(path, &text)?
            }
        } else {
            let Some(loader) = LOADER.get() else {
                return Err(Error::unsupported(format!(
                    "{name}: {path} is not a subtitle text file, and no reader for subtitle streams of media files is installed"
                )));
            };
            let stream = loader(path, si.filter(|i| *i >= 0).map(|i| i as usize))?;
            script_from_stream(&stream)?
        };
        if let Some(fs) = opt(o, &["force_style"]) {
            apply_force_style(&mut script, fs);
        }
        let original_size = match opt(o, &["original_size"]) {
            Some(s) => {
                let (w, h) = s
                    .split_once(['x', 'X'])
                    .and_then(|(a, b)| Some((a.trim().parse::<i32>().ok()?, b.trim().parse::<i32>().ok()?)))
                    .filter(|(w, h)| *w > 0 && *h > 0)
                    .ok_or_else(|| Error::arg(format!("{name}: invalid original_size '{s}'")))?;
                Some((w, h))
            }
            None => None,
        };
        let font = opt(o, &["fontsdir"])
            .and_then(|d| font_from_dir(d, &script.styles[0].font_name))
            .unwrap_or_else(Font::builtin);
        let mut order: Vec<usize> = (0..script.cues.len()).collect();
        order.sort_by_key(|&i| (script.cues[i].layer, script.cues[i].start_ms, i));
        Ok(Subtitles { script, font, original_size, order })
    }

    pub fn script(&self) -> &Script {
        &self.script
    }

    fn draw(&mut self, frame: &mut VideoFrame, t_ms: i64) {
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let (rx, ry) = (self.script.play_res.0.max(1) as f32, self.script.play_res.1.max(1) as f32);
        // `original_size` is the size the script was made for: keep its aspect.
        let sy = fh / ry;
        let sx = match self.original_size {
            Some((ow, oh)) => sy * (fw / fh) / (ow as f32 / oh as f32),
            None => fw / rx,
        };
        // Vertical space already taken per class (bottom, middle, top).
        let mut used = [0i32; 3];
        for idx in 0..self.order.len() {
            let cue = &self.script.cues[self.order[idx]];
            if t_ms < cue.start_ms || t_ms >= cue.end_ms {
                continue;
            }
            let st = self.script.styles.get(cue.style).unwrap_or(&self.script.styles[0]).clone();
            let mk = parse_markup(&cue.text, st.bold);
            if mk.lines.is_empty() {
                continue;
            }
            let margins = [
                if cue.margins[0] != 0 { cue.margins[0] } else { st.margin_l },
                if cue.margins[1] != 0 { cue.margins[1] } else { st.margin_r },
                if cue.margins[2] != 0 { cue.margins[2] } else { st.margin_v },
            ];
            let (ml, mr, mv) = (
                (margins[0] as f32 * sx).round() as i32,
                (margins[1] as f32 * sx).round() as i32,
                (margins[2] as f32 * sy).round() as i32,
            );
            let base_size = (st.font_size * sy).clamp(4.0, 1024.0);
            let border = if st.outline > 0.0 { ((st.outline * sy).round() as u32).clamp(1, 48) } else { 0 };
            let shadow = (st.shadow * sy).round() as i32;
            let align = mk.alignment.unwrap_or(st.alignment).clamp(1, 9);
            let (halign, vclass) = ((align - 1) % 3, (align - 1) / 3);

            // Lay out: wrap each line to the usable width.
            struct G {
                ch: char,
                x: f32,
                size: f32,
                colour: Rgba,
                bold: bool,
            }
            struct Line {
                glyphs: Vec<G>,
                width: f32,
                height: i32,
                ascent: i32,
            }
            let avail = if mk.pos.is_some() { f32::MAX } else { (frame.width as i32 - ml - mr).max(32) as f32 };
            let mut lines: Vec<Line> = Vec::new();
            for spans in &mk.lines {
                // Flatten to characters with their format.
                let mut chars: Vec<(char, f32, Rgba, bool)> = Vec::new();
                for s in spans {
                    let size = s.size.map_or(base_size, |v| (v * sy).clamp(4.0, 1024.0));
                    for ch in s.text.chars() {
                        if !ch.is_control() {
                            chars.push((
                                ch,
                                size,
                                s.colour.map_or(st.primary, |c| Rgba { a: st.primary.a, ..c }),
                                s.bold,
                            ));
                        }
                    }
                }
                let mut start = 0;
                loop {
                    // Longest prefix that fits, broken at the last space.
                    let mut pen = 0.0f32;
                    let mut end = chars.len();
                    let mut last_space = None;
                    for (k, c) in chars.iter().enumerate().skip(start) {
                        let adv = self.font.glyph(c.0, c.1, 0).advance;
                        if pen + adv > avail && k > start {
                            end = last_space.map_or(k, |s: usize| s);
                            break;
                        }
                        if c.0 == ' ' {
                            last_space = Some(k);
                        }
                        pen += adv;
                    }
                    let mut l = Line { glyphs: Vec::new(), width: 0.0, height: 0, ascent: 0 };
                    let mut x = 0.0f32;
                    let mut max_size = base_size;
                    let seg = &chars[start..end];
                    let seg_trim_end = seg.iter().rposition(|c| c.0 != ' ').map_or(0, |p| p + 1);
                    for c in &seg[..seg_trim_end] {
                        let g = self.font.glyph(c.0, c.1, 0);
                        l.glyphs.push(G { ch: c.0, x, size: c.1, colour: c.2, bold: c.3 });
                        x += g.advance;
                        max_size = max_size.max(c.1);
                    }
                    let m = self.font.metrics(max_size);
                    l.width = x;
                    l.height = m.line_height.round().max(1.0) as i32;
                    l.ascent = m.ascent.round() as i32;
                    lines.push(l);
                    if end >= chars.len() {
                        break;
                    }
                    start = end;
                    while start < chars.len() && chars[start].0 == ' ' {
                        start += 1;
                    }
                    if start >= chars.len() {
                        break;
                    }
                }
            }
            let block_h: i32 = lines.iter().map(|l| l.height).sum();
            let block_w = lines.iter().map(|l| l.width).fold(0.0f32, f32::max).ceil() as i32;
            let (fw_i, fh_i) = (frame.width as i32, frame.height as i32);
            let (top, anchor_x) = match mk.pos {
                Some((px, py)) => {
                    let (ax, ay) = ((px * sx).round() as i32, (py * sy).round() as i32);
                    let top = match vclass {
                        0 => ay - block_h,
                        1 => ay - block_h / 2,
                        _ => ay,
                    };
                    (top, Some(ax))
                }
                None => {
                    let c = [0usize, 1, 2][vclass as usize];
                    let top = match vclass {
                        0 => fh_i - mv - block_h - used[c],
                        1 => (fh_i - block_h) / 2 + used[c],
                        _ => mv + used[c],
                    };
                    used[c] += block_h;
                    (top, None)
                }
            };
            // Opaque box behind the block.
            if st.border_style == 3 && block_w > 0 {
                let pad = border as i32 + 1;
                let bx = match (anchor_x, halign) {
                    (Some(ax), 0) => ax,
                    (Some(ax), 1) => ax - block_w / 2,
                    (Some(ax), _) => ax - block_w,
                    (None, 0) => ml,
                    (None, 1) => (fw_i - block_w) / 2 + (ml - mr) / 2,
                    (None, _) => fw_i - mr - block_w,
                };
                let paint = Paint::new(frame, st.outline_colour);
                blend::fill_rect(
                    frame,
                    &paint,
                    (bx - pad) as i64,
                    (top - pad) as i64,
                    (block_w + 2 * pad) as usize,
                    (block_h + 2 * pad) as usize,
                );
            }
            // Three passes so that no outline covers a neighbour's fill.
            let passes: &[u8] = if st.border_style == 3 { &[2] } else { &[0, 1, 2] };
            for &pass in passes {
                let mut y = top;
                for l in &lines {
                    let lw = l.width.round() as i32;
                    let x0 = match (anchor_x, halign) {
                        (Some(ax), 0) => ax,
                        (Some(ax), 1) => ax - lw / 2,
                        (Some(ax), _) => ax - lw,
                        (None, 0) => ml,
                        (None, 1) => (fw_i - lw) / 2 + (ml - mr) / 2,
                        (None, _) => fw_i - mr - lw,
                    };
                    let base = y + l.ascent;
                    for g in &l.glyphs {
                        let extra = u32::from(g.bold);
                        let (radius, colour, dx, dy) = match pass {
                            0 if shadow > 0 => (border + extra, st.back, shadow, shadow),
                            1 if border > 0 => (border + extra, st.outline_colour, 0, 0),
                            2 => (extra, g.colour, 0, 0),
                            _ => continue,
                        };
                        let gl = self.font.glyph(g.ch, g.size, radius);
                        if gl.w == 0 || gl.h == 0 {
                            continue;
                        }
                        let paint = Paint::new(frame, colour);
                        blend::blit_mask(
                            frame,
                            &paint,
                            (x0 + g.x.round() as i32 + gl.left + dx) as i64,
                            (base - gl.top + dy) as i64,
                            &gl.cov,
                            gl.w,
                            gl.h,
                        );
                    }
                    y += l.height;
                }
            }
        }
    }
}

impl VideoFilter for Subtitles {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(blend::supported_formats())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        Ok(input.clone())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if let Some(p) = frame.pts {
            let t_ms = (ts_to_secs(p, frame.time_base) * 1000.0).round() as i64;
            self.draw(&mut frame, t_ms);
        }
        out.push(frame);
        Ok(())
    }
}

pub fn register(reg: &mut fffmpeg_core::Registry) {
    fn make_subtitles(o: &Options) -> Result<Box<dyn Filter>> {
        Ok(wrap(Subtitles::new(o, false)?))
    }
    fn make_ass(o: &Options) -> Result<Box<dyn Filter>> {
        Ok(wrap(Subtitles::new(o, true)?))
    }
    crate::common::add(
        reg,
        "subtitles",
        "Render text subtitles onto input video using the built-in text renderer.",
        &["filename", "original_size", "fontsdir", "alpha", "charenc", "stream_index", "force_style"],
        make_subtitles,
    );
    crate::common::add(
        reg,
        "ass",
        "Render ASS subtitles onto input video using the built-in text renderer.",
        &["filename", "original_size", "fontsdir", "alpha", "shaping"],
        make_ass,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use fffmpeg_core::Rational;

    const SRT: &str = "1\n00:00:01,000 --> 00:00:02,500\nHello <b>world</b>\nsecond line\n\n2\n00:00:03,000 --> 00:00:04,000\n{\\an8}<font color=\"#ff0000\">Top</font> text\n";
    const ASS: &str = "[Script Info]\nPlayResX: 640\nPlayResY: 360\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Default,Arial,28,&H0000FFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,15,1\nStyle: Top,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,1,0,8,10,10,10,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello, {\\c&H0000FF&}red{\\r} world\\Nline two\nDialogue: 0,0:00:01.50,0:00:03.00,Top,,0,0,0,,{\\pos(320,100)}positioned\n";

    #[test]
    fn timestamps() {
        assert_eq!(parse_timestamp("00:00:01,000"), Some(1000));
        assert_eq!(parse_timestamp("01:02:03.5"), Some(3_723_500));
        assert_eq!(parse_timestamp("0:00:01.50"), Some(1500));
        assert_eq!(parse_timestamp("02:03.250"), Some(123_250));
        assert_eq!(parse_timestamp("x"), None);
    }

    #[test]
    fn srt_and_vtt() {
        let s = parse_srt(SRT);
        assert_eq!(s.cues.len(), 2);
        assert_eq!((s.cues[0].start_ms, s.cues[0].end_ms), (1000, 2500));
        assert_eq!(s.cues[0].text, "Hello <b>world</b>\nsecond line");
        let v =
            parse_text("x.vtt", "WEBVTT\n\nNOTE hi\n\nid1\n00:01.000 --> 00:02.000 align:start\n<v Bob>Hi &amp; bye\n")
                .unwrap();
        assert_eq!(v.cues.len(), 1);
        assert_eq!(v.cues[0].start_ms, 1000);
        let m = parse_markup(&v.cues[0].text, false);
        assert_eq!(m.lines[0][0].text, "Hi & bye");
        assert!(parse_text("x.bin", "nothing here").is_err());
        // A multi-byte character across the sniffing limit must not matter.
        let long = format!("{}é\n\n1\n00:00:01,000 --> 00:00:02,000\nx\n", "a".repeat(4095));
        assert_eq!(parse_text("x.srt", &long).unwrap().cues.len(), 1);
    }

    #[test]
    fn markup() {
        let m = parse_markup("{\\an8}<font color=\"#ff0000\">Top</font> text", false);
        assert_eq!(m.alignment, Some(8));
        assert_eq!(m.lines.len(), 1);
        assert_eq!(m.lines[0][0].colour, Some(Rgba { r: 255, g: 0, b: 0, a: 255 }));
        assert_eq!(m.lines[0][1].text, " text");
        assert_eq!(m.lines[0][1].colour, None);
        let m = parse_markup("a\\Nb{\\b1}c{\\pos(10,20)\\fs30}d{\\p1}m 0 0 l 1 1{\\p0}e <3", false);
        assert_eq!(m.lines.len(), 2);
        assert_eq!(m.pos, Some((10.0, 20.0)));
        assert!(m.lines[1][1].bold);
        assert_eq!(m.lines[1][2].size, Some(30.0));
        assert_eq!(m.lines[1].iter().map(|s| s.text.as_str()).collect::<String>(), "bcde <3");
        assert_eq!(parse_ass_colour("&H00FFFF&"), Some(Rgba { r: 255, g: 255, b: 0, a: 255 }));
        assert_eq!(parse_ass_colour("&H80000000"), Some(Rgba { r: 0, g: 0, b: 0, a: 127 }));
    }

    #[test]
    fn ass_script() {
        let s = parse_ass(ASS);
        assert_eq!(s.play_res, (640, 360));
        assert_eq!(s.styles.len(), 2);
        assert_eq!(s.styles[0].font_size, 28.0);
        assert_eq!(s.styles[0].primary, Rgba { r: 255, g: 255, b: 0, a: 255 });
        assert_eq!(s.styles[1].alignment, 8);
        assert!(s.styles[1].bold);
        assert_eq!(s.cues.len(), 2);
        assert_eq!(s.cues[0].text, "Hello, {\\c&H0000FF&}red{\\r} world\\Nline two");
        assert_eq!(s.cues[1].style, 1);
        // Matroska packets of the same script.
        let st = StreamCues {
            codec: "ass".into(),
            extradata: ASS.split("[Events]").next().unwrap().as_bytes().to_vec(),
            packets: vec![(1000, 1000, b"0,0,Top,,0,0,0,,Hi, there".to_vec())],
        };
        let s = script_from_stream(&st).unwrap();
        assert_eq!(s.cues[0].text, "Hi, there");
        assert_eq!((s.cues[0].style, s.cues[0].end_ms), (1, 2000));
        let st =
            StreamCues { codec: "mov_text".into(), extradata: vec![], packets: vec![(0, 500, b"\0\x02Hi".to_vec())] };
        assert_eq!(script_from_stream(&st).unwrap().cues[0].text, "Hi");
        let st = StreamCues { codec: "dvd_subtitle".into(), extradata: vec![], packets: vec![] };
        assert!(script_from_stream(&st).is_err());
    }

    fn render(file: &str, content: &str, extra: &str, t_ms: i64) -> (VideoFrame, VideoFrame) {
        let dir = TempDir::new("subs");
        let p = dir.path(file);
        std::fs::write(&p, content).unwrap();
        let mut f = solid(PixelFormat::Yuv420p, 320, 180, &[60, 128, 128]);
        f.pts = Some(t_ms);
        f.time_base = Rational::new(1, 1000);
        let args = format!("{}{extra}", arg_path(&p));
        let name = if file.ends_with(".ass") && extra.contains("ASSFILTER") { "ass" } else { "subtitles" };
        let out = run_ok(name, &args.replace(":ASSFILTER", ""), vec![f.clone()]);
        (f, out.into_iter().next().unwrap())
    }

    /// Bounding box `(x0, y0, x1, y1)` of the changed luma samples.
    fn changed(a: &VideoFrame, b: &VideoFrame) -> Option<(usize, usize, usize, usize)> {
        let mut bb: Option<(usize, usize, usize, usize)> = None;
        for y in 0..a.height {
            for x in 0..a.width {
                if a.planes[0].row(y)[x] != b.planes[0].row(y)[x] {
                    bb = Some(match bb {
                        None => (x, y, x, y),
                        Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
                    });
                }
            }
        }
        bb
    }

    #[test]
    fn cue_timing_and_placement() {
        // Before the first cue: untouched.
        let (a, b) = render("a.srt", SRT, "", 500);
        assert!(changed(&a, &b).is_none());
        // First cue: two lines, bottom centre.
        let (a, b) = render("a.srt", SRT, "", 1500);
        let (x0, y0, x1, y1) = changed(&a, &b).unwrap();
        assert!(y0 > 110 && y1 < 180 - 4, "{y0} {y1}");
        assert!((x0 + x1) / 2 > 140 && (x0 + x1) / 2 < 180, "{x0} {x1}");
        assert!(b.planes[0].data.iter().any(|v| *v > 220), "white text");
        assert!(b.planes[0].data.iter().any(|v| *v < 30), "black outline");
        // The end time is exclusive.
        let (a, b) = render("a.srt", SRT, "", 2500);
        assert!(changed(&a, &b).is_none());
        // Second cue: {\an8} puts it at the top, the font colour reaches the chroma.
        let (a, b) = render("a.srt", SRT, "", 3500);
        let (_, y0, _, y1) = changed(&a, &b).unwrap();
        assert!(y0 >= 4 && y1 < 60, "{y0} {y1}");
        assert!(b.planes[2].data.iter().any(|v| *v > 180), "red text");
    }

    #[test]
    fn force_style_and_ass() {
        let (a, plain) = render("a.srt", SRT, "", 1500);
        let (_, big) =
            render("a.srt", SRT, ":force_style='FontSize=30,PrimaryColour=&H00FFFF&,Alignment=6,MarginV=20'", 1500);
        let (p, q) = (changed(&a, &plain).unwrap(), changed(&a, &big).unwrap());
        assert!(q.3 - q.1 > p.3 - p.1, "bigger text is taller");
        assert!(q.0 > 100, "right aligned: {q:?}");
        assert!(q.1 > 40 && q.3 < 140, "vertically centred: {q:?}");
        // Yellow: low blue-difference chroma.
        assert!(big.planes[1].data.iter().any(|v| *v < 60));
        let (a, b) = render("b.ass", ASS, ":ASSFILTER", 1200);
        let bb = changed(&a, &b).unwrap();
        assert!(bb.3 > 140, "{bb:?}");
        let (a, b) = render("b.ass", ASS, "", 2500);
        let bb = changed(&a, &b).unwrap();
        // \pos(320,100) of 640x360 with alignment 8: the block hangs below y = 50.
        assert!(bb.1 >= 48 && bb.3 < 80 && (bb.0 + bb.2) / 2 > 150 && (bb.0 + bb.2) / 2 < 170, "{bb:?}");
    }

    #[test]
    fn errors() {
        let reg = registry();
        assert!(reg.make_filter("subtitles", "").is_err());
        assert!(reg.make_filter("subtitles", "/nonexistent/x.srt").is_err());
        let dir = TempDir::new("subs");
        let p = dir.path("a.srt");
        std::fs::write(&p, SRT).unwrap();
        assert!(reg.make_filter("subtitles", &format!("{}:charenc=latin1", arg_path(&p))).is_err());
        assert!(reg.make_filter("subtitles", &format!("{}:si=2", arg_path(&p))).is_err());
        assert!(reg.make_filter("subtitles", &format!("{}:charenc=UTF-8:si=0", arg_path(&p))).is_ok());
        // Long lines wrap instead of leaving the picture.
        let long = "1\n00:00:00,000 --> 00:00:05,000\nThis is a very long subtitle line that cannot possibly fit into a picture that is only three hundred and twenty pixels wide\n";
        let (a, b) = render("l.srt", long, "", 1000);
        let bb = changed(&a, &b).unwrap();
        assert!(bb.0 >= 4 && bb.2 < 316 && bb.3 - bb.1 > 18, "{bb:?}");
    }
}
