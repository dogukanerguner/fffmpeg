//! Stream information: the human readable dump printed by `fffmpeg` and the
//! structured output of `fffprobe` (default / json / csv / flat writers).
use crate::cli::{spec_matches, StreamIdent};
use fffmpeg_core::rational::{format_time, rescale};
use fffmpeg_core::registry::FormatDesc;
use fffmpeg_core::sample::channel_layout_name;
use fffmpeg_core::traits::Demuxer;
use fffmpeg_core::{ColorMatrix, ColorRange, MediaType, Metadata, Packet, Rational, Stream};
use std::fmt::Write as _;

fn fmt_rate(r: Rational) -> String {
    let v = r.as_f64();
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Average bit rate of a stream in bits per second (0 if unknown).
pub fn stream_bit_rate(s: &Stream) -> u64 {
    s.params.bit_rate
}

/// One line describing a stream, in the style of ffmpeg.
pub fn describe_stream(file: usize, s: &Stream) -> String {
    let p = &s.params;
    let mut line = format!("  Stream #{}:{}", file, s.index);
    if let Some(l) = s.language() {
        let _ = write!(line, "({l})");
    }
    let _ = write!(line, ": {}: {}", capitalize(p.media_type.name()), p.codec_id.name());
    if let Some(profile) = profile_name(s) {
        let _ = write!(line, " ({profile})");
    }
    match p.media_type {
        MediaType::Video => {
            if let Some(f) = p.pix_fmt {
                let _ = write!(line, ", {}", f.name());
                let mut extra = Vec::new();
                match p.color.range {
                    ColorRange::Limited => extra.push("tv"),
                    ColorRange::Full => extra.push("pc"),
                    ColorRange::Unspecified => {}
                }
                if p.color.matrix != ColorMatrix::Unspecified {
                    extra.push(p.color.matrix.name());
                }
                if !extra.is_empty() {
                    let _ = write!(line, "({})", extra.join(", "));
                }
            }
            if p.width > 0 {
                let _ = write!(line, ", {}x{}", p.width, p.height);
                if p.sar.is_valid() && p.height > 0 {
                    let dar = Rational::new(p.width as i64 * p.sar.num, p.height as i64 * p.sar.den).reduced();
                    let sar = p.sar.reduced();
                    let _ = write!(line, " [SAR {}:{} DAR {}:{}]", sar.num, sar.den, dar.num, dar.den);
                }
            }
            if p.bit_rate > 0 {
                let _ = write!(line, ", {} kb/s", p.bit_rate / 1000);
            }
            if p.frame_rate.is_valid() {
                let _ = write!(line, ", {} fps", fmt_rate(p.frame_rate));
            }
            if s.time_base.is_valid() {
                let _ = write!(line, ", {} tbn", fmt_tbn(s.time_base));
            }
        }
        MediaType::Audio => {
            if p.sample_rate > 0 {
                let _ = write!(line, ", {} Hz", p.sample_rate);
            }
            if p.channels > 0 {
                let _ = write!(line, ", {}", layout_name(p));
            }
            if let Some(f) = p.sample_fmt {
                let _ = write!(line, ", {}", f.name());
            }
            if p.bit_rate > 0 {
                let _ = write!(line, ", {} kb/s", p.bit_rate / 1000);
            }
        }
        _ => {}
    }
    let mut flags = Vec::new();
    if s.disposition.default {
        flags.push("default");
    }
    if s.disposition.forced {
        flags.push("forced");
    }
    if s.disposition.attached_pic {
        flags.push("attached pic");
    }
    for f in flags {
        let _ = write!(line, " ({f})");
    }
    line.push('\n');
    line
}

fn fmt_tbn(tb: Rational) -> String {
    let v = tb.inv().as_f64();
    if v >= 1000.0 && (v / 1000.0).fract() == 0.0 {
        format!("{}k", (v / 1000.0) as i64)
    } else {
        fmt_rate(tb.inv())
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

fn dump_metadata(out: &mut String, md: &Metadata, indent: &str) {
    if md.is_empty() {
        return;
    }
    let _ = writeln!(out, "{indent}Metadata:");
    for (k, v) in md.iter() {
        if k.eq_ignore_ascii_case("language") {
            continue;
        }
        let v1 = v.lines().next().unwrap_or("");
        let _ = writeln!(out, "{indent}  {k:<16}: {v1}");
    }
}

/// Start time of the container in microseconds.
pub fn container_start_us(d: &dyn Demuxer) -> Option<i64> {
    d.streams().iter().filter_map(|s| s.start_time.map(|t| rescale(t, s.time_base, Rational::MICROS))).min()
}

/// The `Input #0, ...` block.
pub fn dump_input(index: usize, url: &str, format: &FormatDesc, d: &dyn Demuxer) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Input #{index}, {}, from '{url}':", format.name);
    dump_metadata(&mut out, d.metadata(), "  ");
    let dur = d.duration();
    let start = container_start_us(d);
    let total_bitrate: u64 = d.streams().iter().map(|s| s.params.bit_rate).sum();
    let _ = writeln!(
        out,
        "  Duration: {}, start: {}, bitrate: {}",
        dur.map(format_time).unwrap_or_else(|| "N/A".into()),
        start.map(|s| format!("{:.6}", s as f64 / 1e6)).unwrap_or_else(|| "N/A".into()),
        if total_bitrate > 0 { format!("{} kb/s", total_bitrate / 1000) } else { "N/A".into() }
    );
    for (i, c) in d.chapters().iter().enumerate() {
        let _ = writeln!(
            out,
            "  Chapter #{index}:{i}: start {:.6}, end {:.6}{}",
            c.start_us as f64 / 1e6,
            c.end_us as f64 / 1e6,
            if c.title.is_empty() { String::new() } else { format!(" ({})", c.title) }
        );
    }
    for s in &refined_streams(url, format, d) {
        out.push_str(&describe_stream(index, s));
        let md: Metadata = s.metadata.clone();
        dump_metadata(&mut out, &md, "    ");
    }
    out
}

/// ffmpeg's profile number of E-AC-3 with Dolby Atmos.
const EAC3_PROFILE_ATMOS: i32 = 30;

/// Name of a stream's profile: AAC (MPEG-4 audio object type minus one), E-AC-3.
fn profile_name(s: &Stream) -> Option<&'static str> {
    use fffmpeg_core::CodecId;
    match (s.params.codec_id, s.params.profile?) {
        (CodecId::Aac, 0) => Some("Main"),
        (CodecId::Aac, 1) => Some("LC"),
        (CodecId::Aac, 2) => Some("SSR"),
        (CodecId::Aac, 3) => Some("LTP"),
        (CodecId::Aac, 4) => Some("HE-AAC"),
        (CodecId::Aac, 28) => Some("HE-AACv2"),
        (CodecId::Eac3, EAC3_PROFILE_ATMOS) => Some("Dolby Digital Plus + Dolby Atmos"),
        _ => None,
    }
}

/// Layout name of an audio stream: its channel mask when known, else by count.
fn layout_name(p: &fffmpeg_core::CodecParameters) -> String {
    if p.channel_mask != 0 && p.channel_mask.count_ones() == p.channels as u32 {
        fffmpeg_core::sample::channel_mask_layout_name(p.channel_mask)
    } else {
        channel_layout_name(p.channels)
    }
}

/// The streams of `d` with what only the first packets tell filled in: an AAC stream
/// that signals SBR / parametric stereo implicitly looks like plain AAC-LC at half the
/// sample rate until its first frame is read. For that the file is opened a second
/// time, so only regular files are examined.
pub fn refined_streams(url: &str, format: &FormatDesc, d: &dyn Demuxer) -> Vec<Stream> {
    use fffmpeg_core::CodecId;
    let mut streams = d.streams().to_vec();
    // codecs whose first packet says more than the container
    let wanted = |s: &Stream| match s.params.codec_id {
        CodecId::Aac => cfg!(feature = "aac"),
        CodecId::Ac3 | CodecId::Eac3 => cfg!(feature = "ac3"),
        _ => false,
    };
    let mut todo = streams.iter().filter(|s| wanted(s)).count();
    if todo == 0 || !std::path::Path::new(url).is_file() {
        return streams;
    }
    let options = fffmpeg_core::Options::new();
    let Ok((_, mut second)) = crate::pipeline::open_demuxer(crate::registry(), url, Some(format.name), &options) else {
        return streams;
    };
    let mut seen = vec![false; streams.len()];
    for _ in 0..2000 {
        if todo == 0 {
            break;
        }
        let packet = match second.read_packet() {
            Ok(p) => p,
            Err(fffmpeg_core::Error::Again) => continue,
            Err(_) => break,
        };
        let i = packet.stream_index;
        if i >= streams.len() || seen[i] || !wanted(&streams[i]) || packet.data.is_empty() {
            continue;
        }
        seen[i] = true;
        todo -= 1;
        #[cfg(feature = "aac")]
        if streams[i].params.codec_id == CodecId::Aac {
            if let Ok(info) = fffmpeg_aac::decoder::stream_info(&streams[i].params, &packet.data) {
                let p = &mut streams[i].params;
                p.profile = Some(info.profile);
                p.sample_rate = info.sample_rate;
                p.channels = info.channels;
            }
        }
        #[cfg(feature = "ac3")]
        if matches!(streams[i].params.codec_id, CodecId::Ac3 | CodecId::Eac3) {
            // the channel layout (5.1(side), 7.1 with a dependent substream), Atmos
            if let Some(info) = fffmpeg_ac3::decoder::stream_info(&packet.data) {
                let p = &mut streams[i].params;
                p.channels = info.channels as u16;
                p.channel_mask = info.channel_mask;
                p.sample_rate = info.sample_rate;
                if p.bit_rate == 0 || info.bit_rate as u64 > p.bit_rate {
                    p.bit_rate = info.bit_rate as u64;
                }
                if info.atmos {
                    p.profile = Some(EAC3_PROFILE_ATMOS);
                }
            }
        }
    }
    streams
}

// ---------------------------------------------------------------------------------------------
// fffprobe structured output
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Val {
    S(String),
    I(i64),
}

impl Val {
    fn text(&self) -> String {
        match self {
            Val::S(s) => s.clone(),
            Val::I(i) => i.to_string(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Section {
    pub name: &'static str,
    pub fields: Vec<(&'static str, Val)>,
    pub disposition: Vec<(&'static str, i64)>,
    pub tags: Vec<(String, String)>,
}

impl Section {
    fn new(name: &'static str) -> Section {
        Section { name, ..Default::default() }
    }
    fn s(&mut self, k: &'static str, v: impl Into<String>) {
        self.fields.push((k, Val::S(v.into())));
    }
    fn i(&mut self, k: &'static str, v: i64) {
        self.fields.push((k, Val::I(v)));
    }
}

fn ratio(r: Rational) -> String {
    format!("{}/{}", r.num, r.den)
}

fn secs(ts: i64, tb: Rational) -> String {
    format!("{:.6}", ts as f64 * tb.as_f64())
}

fn tag_string(tag: u32) -> String {
    let b = tag.to_le_bytes();
    if tag != 0 && b.iter().all(|c| c.is_ascii_graphic() || *c == b' ') {
        String::from_utf8_lossy(&b).into_owned()
    } else {
        format!("[{}][{}][{}][{}]", b[0], b[1], b[2], b[3])
    }
}

pub fn stream_section(s: &Stream) -> Section {
    let p = &s.params;
    let mut sec = Section::new("stream");
    sec.i("index", s.index as i64);
    sec.s("codec_name", p.codec_id.name());
    sec.s("codec_long_name", p.codec_id.long_name());
    if let Some(profile) = profile_name(s) {
        sec.s("profile", profile);
    }
    sec.s("codec_type", p.media_type.name());
    sec.s("codec_tag_string", tag_string(p.codec_tag));
    sec.s("codec_tag", format!("0x{:04x}", p.codec_tag));
    match p.media_type {
        MediaType::Video => {
            sec.i("width", p.width as i64);
            sec.i("height", p.height as i64);
            if p.sar.is_valid() && p.height > 0 {
                let sar = p.sar.reduced();
                let dar = Rational::new(p.width as i64 * sar.num, p.height as i64 * sar.den).reduced();
                sec.s("sample_aspect_ratio", format!("{}:{}", sar.num, sar.den));
                sec.s("display_aspect_ratio", format!("{}:{}", dar.num, dar.den));
            }
            if let Some(f) = p.pix_fmt {
                sec.s("pix_fmt", f.name());
            }
            if p.color.range != ColorRange::Unspecified {
                sec.s("color_range", p.color.range.name());
            }
            if p.color.matrix != ColorMatrix::Unspecified {
                sec.s("color_space", p.color.matrix.name());
            }
            if let Some(l) = p.level {
                sec.i("level", l as i64);
            }
        }
        MediaType::Audio => {
            if let Some(f) = p.sample_fmt {
                sec.s("sample_fmt", f.name());
            }
            sec.s("sample_rate", p.sample_rate.to_string());
            sec.i("channels", p.channels as i64);
            if p.channels > 0 {
                sec.s("channel_layout", layout_name(p));
            }
            sec.i("bits_per_sample", p.bits_per_sample as i64);
        }
        _ => {}
    }
    let rate = if p.frame_rate.is_valid() { p.frame_rate.reduced() } else { Rational::new(0, 0) };
    sec.s("r_frame_rate", ratio(rate));
    sec.s("avg_frame_rate", ratio(rate));
    sec.s("time_base", ratio(s.time_base));
    match s.start_time {
        Some(t) => {
            sec.i("start_pts", t);
            sec.s("start_time", secs(t, s.time_base));
        }
        None => {
            sec.s("start_pts", "N/A");
            sec.s("start_time", "N/A");
        }
    }
    match s.duration {
        Some(d) => {
            sec.i("duration_ts", d);
            sec.s("duration", secs(d, s.time_base));
        }
        None => {
            sec.s("duration_ts", "N/A");
            sec.s("duration", "N/A");
        }
    }
    sec.s("bit_rate", if p.bit_rate > 0 { p.bit_rate.to_string() } else { "N/A".into() });
    sec.s("nb_frames", s.nb_frames.map(|n| n.to_string()).unwrap_or_else(|| "N/A".into()));
    sec.i("extradata_size", p.extradata.len() as i64);
    sec.disposition = vec![
        ("default", s.disposition.default as i64),
        ("forced", s.disposition.forced as i64),
        ("attached_pic", s.disposition.attached_pic as i64),
    ];
    sec.tags = s.metadata.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    sec
}

pub fn format_section(url: &str, format: &FormatDesc, d: &dyn Demuxer) -> Section {
    let mut sec = Section::new("format");
    sec.s("filename", url);
    sec.i("nb_streams", d.streams().len() as i64);
    sec.s("format_name", format.name);
    sec.s("format_long_name", format.long_name);
    let start = container_start_us(d);
    sec.s("start_time", start.map(|s| format!("{:.6}", s as f64 / 1e6)).unwrap_or_else(|| "N/A".into()));
    let dur = d.duration();
    sec.s("duration", dur.map(|s| format!("{:.6}", s as f64 / 1e6)).unwrap_or_else(|| "N/A".into()));
    let size = std::fs::metadata(url.strip_prefix("file:").unwrap_or(url)).ok().map(|m| m.len());
    sec.s("size", size.map(|s| s.to_string()).unwrap_or_else(|| "N/A".into()));
    let br = match (size, dur) {
        (Some(s), Some(d)) if d > 0 => Some((s as f64 * 8.0 / (d as f64 / 1e6)) as u64),
        _ => None,
    };
    sec.s("bit_rate", br.map(|b| b.to_string()).unwrap_or_else(|| "N/A".into()));
    sec.tags = d.metadata().iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    sec
}

pub fn packet_section(p: &Packet, media: MediaType) -> Section {
    let mut sec = Section::new("packet");
    sec.s("codec_type", media.name());
    sec.i("stream_index", p.stream_index as i64);
    let ts = |sec: &mut Section, k: &'static str, kt: &'static str, v: Option<i64>| match v {
        Some(t) => {
            sec.i(k, t);
            sec.s(kt, secs(t, p.time_base));
        }
        None => {
            sec.s(k, "N/A");
            sec.s(kt, "N/A");
        }
    };
    ts(&mut sec, "pts", "pts_time", p.pts);
    ts(&mut sec, "dts", "dts_time", p.dts);
    ts(&mut sec, "duration", "duration_time", if p.duration > 0 { Some(p.duration) } else { None });
    sec.s("size", p.data.len().to_string());
    sec.s("pos", p.pos.map(|v| v.to_string()).unwrap_or_else(|| "N/A".into()));
    sec.s("flags", if p.key { "K__" } else { "___" });
    sec
}

/// `-show_entries` selection: section name → allowed keys (empty = everything).
#[derive(Clone, Debug, Default)]
pub struct Entries(pub Vec<(String, Vec<String>)>);

impl Entries {
    pub fn parse(s: &str) -> Entries {
        let mut e = Entries::default();
        for part in s.split(':') {
            let (name, keys) = match part.split_once('=') {
                Some((n, k)) => (n, k.split(',').filter(|x| !x.is_empty()).map(String::from).collect()),
                None => (part, Vec::new()),
            };
            if !name.is_empty() {
                e.0.push((name.to_string(), keys));
            }
        }
        e
    }
    fn keys(&self, section: &str) -> Option<&Vec<String>> {
        self.0.iter().find(|(n, _)| n == section).map(|(_, k)| k)
    }
    /// Is the section shown at all?
    pub fn has(&self, section: &str) -> bool {
        self.keys(section).is_some() || self.keys(&format!("{section}_tags")).is_some()
    }
    fn field_ok(&self, section: &str, key: &str) -> bool {
        match self.keys(section) {
            Some(k) => k.is_empty() || k.iter().any(|x| x == key),
            None => false,
        }
    }
    fn tag_ok(&self, section: &str, key: &str) -> bool {
        if let Some(k) = self.keys(&format!("{section}_tags")) {
            return k.is_empty() || k.iter().any(|x| x.eq_ignore_ascii_case(key));
        }
        matches!(self.keys(section), Some(k) if k.is_empty())
    }
    fn disposition_ok(&self, section: &str) -> bool {
        matches!(self.keys(section), Some(k) if k.is_empty())
    }
}

/// Apply a `-show_entries` selection to a section.
pub fn filter_section(mut sec: Section, entries: Option<&Entries>) -> Section {
    if let Some(e) = entries {
        let name = sec.name;
        sec.fields.retain(|(k, _)| e.field_ok(name, k));
        sec.tags.retain(|(k, _)| e.tag_ok(name, k));
        if !e.disposition_ok(name) {
            sec.disposition.clear();
        }
    }
    sec
}

/// Output writer options (`-of default=noprint_wrappers=1:nokey=1`, `json`, `csv=p=0`, `flat`).
#[derive(Clone, Debug)]
pub struct Writer {
    pub kind: String,
    pub noprint_wrappers: bool,
    pub nokey: bool,
    pub csv_print_section: bool,
    pub compact: bool,
}

impl Writer {
    pub fn parse(spec: &str) -> Writer {
        let (kind, opts) = match spec.split_once('=') {
            Some((k, o)) => (k, o),
            None => (spec, ""),
        };
        let mut w = Writer {
            kind: kind.to_string(),
            noprint_wrappers: false,
            nokey: false,
            csv_print_section: true,
            compact: false,
        };
        for kv in opts.split(':') {
            let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
            let on = v != "0";
            match k {
                "noprint_wrappers" | "nw" => w.noprint_wrappers = on,
                "nokey" | "nk" => w.nokey = on,
                "print_section" | "p" => w.csv_print_section = on,
                "compact" | "c" => w.compact = on,
                _ => {}
            }
        }
        w
    }
}

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o
}

fn json_section(sec: &Section, indent: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (k, v) in &sec.fields {
        parts.push(match v {
            Val::I(i) => format!("{indent}    \"{k}\": {i}"),
            Val::S(s) => format!("{indent}    \"{k}\": \"{}\"", json_escape(s)),
        });
    }
    if !sec.disposition.is_empty() {
        let d: Vec<String> = sec.disposition.iter().map(|(k, v)| format!("{indent}        \"{k}\": {v}")).collect();
        parts.push(format!("{indent}    \"disposition\": {{\n{}\n{indent}    }}", d.join(",\n")));
    }
    if !sec.tags.is_empty() {
        let t: Vec<String> = sec
            .tags
            .iter()
            .map(|(k, v)| format!("{indent}        \"{}\": \"{}\"", json_escape(k), json_escape(v)))
            .collect();
        parts.push(format!("{indent}    \"tags\": {{\n{}\n{indent}    }}", t.join(",\n")));
    }
    format!("{indent}{{\n{}\n{indent}}}", parts.join(",\n"))
}

/// Render sections with the chosen writer. Sections must be grouped by name.
pub fn render(sections: &[Section], w: &Writer) -> String {
    let mut out = String::new();
    match w.kind.as_str() {
        "json" => {
            out.push_str("{\n");
            let mut groups: Vec<String> = Vec::new();
            for (name, plural) in [("packet", "packets"), ("stream", "streams"), ("chapter", "chapters")] {
                let list: Vec<&Section> = sections.iter().filter(|s| s.name == name).collect();
                if list.is_empty() {
                    continue;
                }
                let items: Vec<String> = list.iter().map(|s| json_section(s, "        ")).collect();
                groups.push(format!("    \"{plural}\": [\n{}\n    ]", items.join(",\n")));
            }
            if let Some(f) = sections.iter().find(|s| s.name == "format") {
                groups.push(format!("    \"format\": {}", json_section(f, "    ").trim_start()));
            }
            out.push_str(&groups.join(",\n"));
            out.push_str("\n}\n");
        }
        "csv" | "compact" => {
            let sep = if w.kind == "csv" { "," } else { "|" };
            for s in sections {
                let mut cols: Vec<String> = Vec::new();
                if w.csv_print_section {
                    cols.push(s.name.to_string());
                }
                for (k, v) in &s.fields {
                    if w.kind == "compact" && !w.nokey {
                        cols.push(format!("{k}={}", v.text()));
                    } else {
                        let t = v.text();
                        cols.push(if t.contains(',') || t.contains('"') {
                            format!("\"{}\"", t.replace('"', "\"\""))
                        } else {
                            t
                        });
                    }
                }
                for (k, v) in &s.disposition {
                    cols.push(if w.kind == "compact" { format!("disposition:{k}={v}") } else { v.to_string() });
                }
                for (k, v) in &s.tags {
                    cols.push(if w.kind == "compact" { format!("tag:{k}={v}") } else { v.clone() });
                }
                let _ = writeln!(out, "{}", cols.join(sep));
            }
        }
        "flat" => {
            let mut counters: std::collections::HashMap<&str, usize> = Default::default();
            for s in sections {
                let prefix = if s.name == "format" {
                    "format".to_string()
                } else {
                    let c = counters.entry(s.name).or_insert(0);
                    let p = format!("{}s.{}.{}", s.name, s.name, *c);
                    *c += 1;
                    p
                };
                for (k, v) in &s.fields {
                    match v {
                        Val::I(i) => {
                            let _ = writeln!(out, "{prefix}.{k}={i}");
                        }
                        Val::S(t) => {
                            let _ = writeln!(out, "{prefix}.{k}=\"{}\"", t.replace('"', "\\\""));
                        }
                    }
                }
                for (k, v) in &s.disposition {
                    let _ = writeln!(out, "{prefix}.disposition.{k}={v}");
                }
                for (k, v) in &s.tags {
                    let _ = writeln!(out, "{prefix}.tags.{k}=\"{}\"", v.replace('"', "\\\""));
                }
            }
        }
        _ => {
            for s in sections {
                let upper = s.name.to_uppercase();
                if !w.noprint_wrappers {
                    let _ = writeln!(out, "[{upper}]");
                }
                for (k, v) in &s.fields {
                    if w.nokey {
                        let _ = writeln!(out, "{}", v.text());
                    } else {
                        let _ = writeln!(out, "{k}={}", v.text());
                    }
                }
                for (k, v) in &s.disposition {
                    if w.nokey {
                        let _ = writeln!(out, "{v}");
                    } else {
                        let _ = writeln!(out, "DISPOSITION:{k}={v}");
                    }
                }
                for (k, v) in &s.tags {
                    if w.nokey {
                        let _ = writeln!(out, "{v}");
                    } else {
                        let _ = writeln!(out, "TAG:{k}={v}");
                    }
                }
                if !w.noprint_wrappers {
                    let _ = writeln!(out, "[/{upper}]");
                }
            }
        }
    }
    out
}

/// Does `-select_streams` keep this stream?
pub fn stream_selected(select: Option<&str>, streams: &[Stream], idx: usize) -> bool {
    match select {
        None => true,
        Some(spec) => {
            let media = streams[idx].media_type();
            let type_index = streams[..idx].iter().filter(|s| s.media_type() == media).count();
            spec_matches(spec, StreamIdent { media, index: idx, type_index })
        }
    }
}
