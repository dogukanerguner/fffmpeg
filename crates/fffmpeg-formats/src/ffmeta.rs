//! `ffmetadata`: ffmpeg's plain-text dump of tags and chapters.
//!
//! ```text
//! ;FFMETADATA1
//! title=Some title
//! [STREAM]
//! language=eng
//! [CHAPTER]
//! TIMEBASE=1/1000
//! START=0
//! END=1500
//! title=Intro
//! ```
//!
//! `=`, `;`, `#`, `\` and a line break are escaped with a backslash; lines starting with
//! `;` or `#` are comments. The demuxer provides the global tags and the chapters and has
//! no streams; the tags of `[STREAM]` sections are parsed and dropped.
use fffmpeg_core::traits::Chapter;
use fffmpeg_core::{
    rescale, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Rational, Result, Stream,
};

const MAGIC: &str = ";FFMETADATA";
/// Largest file the demuxer reads (tags and chapters are tiny).
const MAX_SIZE: usize = 16 << 20;

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(p.buf);
    if b.starts_with(MAGIC.as_bytes()) && b.get(MAGIC.len()) == Some(&b'1') {
        100
    } else {
        0
    }
}

/// Split the text into logical lines: a backslash keeps the next character (also a line
/// break) in the line. The backslashes stay; [`unescape`] removes them later.
fn logical_lines(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                cur.push(c);
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            }
            '\n' => lines.push(std::mem::take(&mut cur)),
            '\r' if chars.clone().next() == Some('\n') => {}
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(n) = chars.next() {
                out.push(n);
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// `key=value` at the first `=` that is not escaped.
fn split_tag(line: &str) -> Option<(String, String)> {
    let mut escaped = false;
    for (i, c) in line.char_indices() {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '=' {
            return Some((unescape(&line[..i]), unescape(&line[i + 1..])));
        }
    }
    None
}

fn escape_into(out: &mut String, s: &str) {
    for c in s.chars() {
        if matches!(c, '=' | ';' | '#' | '\\' | '\n') {
            out.push('\\');
        }
        out.push(c);
    }
}

/// What a metadata file holds.
#[derive(Debug, Default, PartialEq)]
pub struct Parsed {
    pub metadata: Metadata,
    pub streams: Vec<Metadata>,
    pub chapters: Vec<Chapter>,
    /// Problems worth telling the user about (worded like ffmpeg's).
    pub warnings: Vec<String>,
}

enum Section {
    Global,
    Stream,
    Chapter,
}

pub fn parse(text: &str) -> Parsed {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let lines: Vec<String> =
        logical_lines(text).into_iter().filter(|l| !l.is_empty() && !l.starts_with([';', '#'])).collect();
    let mut out = Parsed::default();
    let mut section = Section::Global;
    let mut it = lines.iter().peekable();
    while let Some(line) = it.next() {
        if line.starts_with("[STREAM]") {
            out.streams.push(Metadata::new());
            section = Section::Stream;
            continue;
        }
        if line.starts_with("[CHAPTER]") {
            let mut tb = Rational::new(1, 1_000_000_000);
            if let Some(v) = it.peek().and_then(|l| l.strip_prefix("TIMEBASE=")) {
                let parsed = v.split_once('/').and_then(|(n, d)| {
                    let (n, d) = (n.trim().parse::<i64>().ok()?, d.trim().parse::<i64>().ok()?);
                    (n > 0 && d > 0).then_some(Rational::new(n, d))
                });
                match parsed {
                    Some(r) => tb = r,
                    None => out.warnings.push(format!("Invalid time base {v}.")),
                }
                it.next();
            }
            // START and END are expected in this order; another line in their place is dropped.
            let prev_end = out.chapters.last().map_or(0, |c| c.end_us);
            let mut stamp = |what: &str, key: &str, warnings: &mut Vec<String>| -> Option<i64> {
                let l = it.next()?;
                match l.strip_prefix(key).and_then(|v| v.trim().parse::<i64>().ok()) {
                    Some(v) => Some(rescale(v, tb, Rational::MICROS)),
                    None => {
                        warnings.push(format!("Expected chapter {what} timestamp, found {l}."));
                        None
                    }
                }
            };
            let start = stamp("start", "START=", &mut out.warnings).unwrap_or(prev_end);
            let end = stamp("end", "END=", &mut out.warnings).unwrap_or(start);
            out.chapters.push(Chapter { start_us: start, end_us: end, title: String::new() });
            section = Section::Chapter;
            continue;
        }
        let Some((key, value)) = split_tag(line) else { continue };
        match section {
            Section::Global => out.metadata.set(key, value),
            Section::Stream => {
                if let Some(m) = out.streams.last_mut() {
                    m.set(key, value);
                }
            }
            Section::Chapter => {
                if key == "title" {
                    if let Some(c) = out.chapters.last_mut() {
                        c.title = value;
                    }
                }
            }
        }
    }
    out
}

struct FfmetaDemuxer {
    metadata: Metadata,
    chapters: Vec<Chapter>,
}

impl Demuxer for FfmetaDemuxer {
    fn streams(&self) -> &[Stream] {
        &[]
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn duration(&self) -> Option<i64> {
        None
    }
    fn read_packet(&mut self) -> Result<Packet> {
        Err(Error::Eof)
    }
    fn chapters(&self) -> &[Chapter] {
        &self.chapters
    }
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let name = input.name().to_string();
    let mut data = Vec::new();
    let mut chunk = vec![0u8; 64 * 1024];
    loop {
        let n = input.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        data.extend_from_slice(&chunk[..n]);
        if data.len() > MAX_SIZE {
            return Err(Error::invalid(format!("{name}: metadata file is larger than {} MiB", MAX_SIZE >> 20)));
        }
    }
    let text = String::from_utf8_lossy(&data);
    let parsed = parse(&text);
    for w in &parsed.warnings {
        eprintln!("[ffmetadata] {w}");
    }
    Ok(Box::new(FfmetaDemuxer { metadata: parsed.metadata, chapters: parsed.chapters }))
}

struct FfmetaMuxer {
    out: Output,
    chapters: Vec<Chapter>,
    /// Chapter times are written in units of 1/`chapter_den` seconds.
    chapter_den: Option<i64>,
}

/// Serialize tags, per-stream tags and chapters.
pub fn serialize(metadata: &Metadata, streams: &[&Metadata], chapters: &[Chapter], chapter_den: Option<i64>) -> String {
    let mut s = String::from(MAGIC);
    s.push_str("1\n");
    let tags = |s: &mut String, m: &Metadata| {
        for (k, v) in m.iter() {
            escape_into(s, k);
            s.push('=');
            escape_into(s, v);
            s.push('\n');
        }
    };
    tags(&mut s, metadata);
    for m in streams {
        s.push_str("[STREAM]\n");
        tags(&mut s, m);
    }
    // Milliseconds (the unit of most containers) unless the caller knows the source's
    // unit; nanoseconds when a boundary is not a whole millisecond.
    let den = chapter_den.filter(|d| *d > 0).unwrap_or_else(|| {
        if chapters.iter().all(|c| c.start_us % 1000 == 0 && c.end_us % 1000 == 0) {
            1000
        } else {
            1_000_000_000
        }
    });
    let tb = Rational::new(1, den);
    for c in chapters {
        s.push_str(&format!(
            "[CHAPTER]\nTIMEBASE=1/{den}\nSTART={}\nEND={}\n",
            rescale(c.start_us, Rational::MICROS, tb),
            rescale(c.end_us, Rational::MICROS, tb)
        ));
        if !c.title.is_empty() {
            s.push_str("title=");
            escape_into(&mut s, &c.title);
            s.push('\n');
        }
    }
    s
}

impl Muxer for FfmetaMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let per_stream: Vec<&Metadata> = streams.iter().map(|s| &s.metadata).collect();
        let text = serialize(metadata, &per_stream, &self.chapters, self.chapter_den);
        self.out.write(text.as_bytes())
    }
    fn write_packet(&mut self, _packet: &Packet) -> Result<()> {
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }
}

/// Options: `chapter_timebase_den` (set by the pipeline from the container the chapters
/// come from: 1000 for most, 1000000000 for Matroska).
pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(FfmetaMuxer {
        out,
        chapters: Vec::new(),
        chapter_den: opts.get("chapter_timebase_den").and_then(|v| v.parse().ok()),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = ";FFMETADATA1\n# comment\ntitle=bike\\\\shed\n;another comment\nartist=FFmpeg troll team\n\n\
        multi=line one\\\nline two\n=emptykey\nnovalue\nesc\\=key=a\\=b\\;c\\#d\n[STREAM]\ntitle=stream one\n\
        [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\n#chapter ends at 0:01:00\nEND=60000\ntitle=chapter \\#1\n\
        [CHAPTER]\nSTART=60000000000\nEND=70000000000\ntitle=second\n[STREAM]\nlanguage=fra\n\
        [CHAPTER]\nTIMEBASE=1/10\nSTART=700\ntitle=noend\n";

    #[test]
    fn parses_like_ffmpeg() {
        let p = parse(SAMPLE);
        assert_eq!(p.metadata.get("title"), Some("bike\\shed"));
        assert_eq!(p.metadata.get("artist"), Some("FFmpeg troll team"));
        assert_eq!(p.metadata.get("multi"), Some("line one\nline two"));
        assert_eq!(p.metadata.get(""), Some("emptykey"));
        assert_eq!(p.metadata.get("esc=key"), Some("a=b;c#d"));
        assert_eq!(p.metadata.get("novalue"), None);
        assert_eq!(p.streams.len(), 2);
        assert_eq!(p.streams[1].get("language"), Some("fra"));
        assert_eq!(
            p.chapters,
            vec![
                Chapter { start_us: 0, end_us: 60_000_000, title: "chapter #1".into() },
                Chapter { start_us: 60_000_000, end_us: 70_000_000, title: "second".into() },
                Chapter { start_us: 70_000_000, end_us: 70_000_000, title: String::new() },
            ]
        );
        assert_eq!(p.warnings, vec!["Expected chapter end timestamp, found title=noend.".to_string()]);
    }

    #[test]
    fn round_trip_and_escaping() {
        let mut m = Metadata::new();
        m.set("title", "a=b;c#d\\e");
        m.set("comment", "line1\nline2");
        let mut sm = Metadata::new();
        sm.set("language", "eng");
        let chapters = vec![
            Chapter { start_us: 0, end_us: 1_500_000, title: "Intro".into() },
            Chapter { start_us: 1_500_000, end_us: 4_000_000, title: "Main".into() },
        ];
        let text = serialize(&m, &[&sm], &chapters, None);
        assert_eq!(
            text,
            ";FFMETADATA1\ntitle=a\\=b\\;c\\#d\\\\e\ncomment=line1\\\nline2\n[STREAM]\nlanguage=eng\n\
             [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1500\ntitle=Intro\n\
             [CHAPTER]\nTIMEBASE=1/1000\nSTART=1500\nEND=4000\ntitle=Main\n"
        );
        let p = parse(&text);
        assert_eq!(p.metadata, m);
        assert_eq!(p.streams, vec![sm]);
        assert_eq!(p.chapters, chapters);
        assert!(p.warnings.is_empty());
        assert!(serialize(&m, &[], &chapters, Some(1_000_000_000))
            .contains("TIMEBASE=1/1000000000\nSTART=0\nEND=1500000000\n"));
        // a boundary that is not a whole millisecond needs the finer unit
        let odd = vec![Chapter { start_us: 1, end_us: 2, title: String::new() }];
        assert!(serialize(&m, &[], &odd, None).contains("TIMEBASE=1/1000000000\nSTART=1000\nEND=2000\n"));
    }

    #[test]
    fn probing_and_garbage() {
        assert_eq!(probe(&ProbeData { buf: b";FFMETADATA1\ntitle=x\n", filename: "a.txt" }), 100);
        assert_eq!(probe(&ProbeData { buf: b";FFMETADATA2\n", filename: "a.txt" }), 0);
        assert_eq!(probe(&ProbeData { buf: b"", filename: "a.txt" }), 0);
        // never panics on junk
        let p = parse("[CHAPTER]\nTIMEBASE=0/0\nSTART=x\n[CHAPTER]\n\\");
        assert_eq!(p.chapters.len(), 1);
        let d = open(Input::from_memory(b";FFMETADATA1\ntitle=t\n".to_vec(), "m.txt"), &Options::new()).unwrap();
        assert!(d.streams().is_empty());
        assert_eq!(d.metadata().get("title"), Some("t"));
    }
}
