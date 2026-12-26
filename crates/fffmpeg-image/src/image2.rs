//! `image2`: single images, printf-style numbered sequences and glob patterns.
//!
//! The demuxer and muxer manage their own files (`FormatDesc::no_file`); the URL is
//! taken from `Input::name()` / `Output::name()`.
use crate::{bmp, gif, png, pnm, qoi, tga, tiff};
use fffmpeg_core::io::is_stream_url;
use fffmpeg_core::registry::extension_of;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorInfo, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Output,
    Packet, PixelFormat, ProbeData, Rational, Result, Stream,
};
use std::io::Read;
use std::path::Path;

/// Extensions the image2 format answers for (gif has its own format).
pub(crate) const EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "jpe", "jfif", "bmp", "dib", "ppm", "pgm", "pbm", "pam", "pnm", "qoi", "tga", "targa", "icb",
    "vda", "vst", "tif", "tiff", "webp",
];

/// Codec implied by a file extension (`pnm` needs sniffing and maps to `None`).
pub(crate) fn codec_for_ext(ext: &str) -> Option<CodecId> {
    Some(match ext {
        "png" => CodecId::Png,
        "jpg" | "jpeg" | "jpe" | "jfif" => CodecId::Mjpeg,
        "bmp" | "dib" => CodecId::Bmp,
        "ppm" => CodecId::Ppm,
        "pgm" => CodecId::Pgm,
        "pbm" => CodecId::Pbm,
        "pam" => CodecId::Pam,
        "qoi" => CodecId::Qoi,
        "tga" | "targa" | "icb" | "vda" | "vst" => CodecId::Tga,
        "tif" | "tiff" => CodecId::Tiff,
        "webp" => CodecId::WebP,
        "gif" => CodecId::Gif,
        _ => return None,
    })
}

/// Identify an image by its first bytes.
pub(crate) fn sniff(d: &[u8]) -> Option<CodecId> {
    if d.len() >= 8 && d[..8] == png::SIG {
        return Some(CodecId::Png);
    }
    if d.len() >= 3 && d[..3] == [0xFF, 0xD8, 0xFF] {
        return Some(CodecId::Mjpeg);
    }
    if d.len() >= 4 && &d[..4] == b"qoif" {
        return Some(CodecId::Qoi);
    }
    if gif::is_gif(d) {
        return Some(CodecId::Gif);
    }
    if d.len() >= 12 && &d[..4] == b"RIFF" && &d[8..12] == b"WEBP" {
        return Some(CodecId::WebP);
    }
    if d.len() >= 4 && (&d[..4] == b"II*\0" || &d[..4] == b"MM\0*") {
        return Some(CodecId::Tiff);
    }
    if d.len() >= 18 && &d[..2] == b"BM" {
        let dib = u32::from_le_bytes([d[14], d[15], d[16], d[17]]);
        if matches!(dib, 12 | 40 | 52 | 56 | 64 | 108 | 124) && d[6..10] == [0; 4] {
            return Some(CodecId::Bmp);
        }
    }
    if d.len() >= 3 && d[0] == b'P' && (b'1'..=b'7').contains(&d[1]) && d[2].is_ascii_whitespace() {
        return Some(match d[1] {
            b'1' | b'4' => CodecId::Pbm,
            b'2' | b'5' => CodecId::Pgm,
            b'3' | b'6' => CodecId::Ppm,
            _ => CodecId::Pam,
        });
    }
    None
}

/// Dimensions and chroma layout from a JPEG's frame header.
fn jpeg_info(d: &[u8]) -> Option<(usize, usize, Option<PixelFormat>)> {
    let mut p = 2;
    while p + 4 <= d.len() {
        if d[p] != 0xFF {
            p += 1;
            continue;
        }
        let m = d[p + 1];
        if m == 0xFF {
            p += 1;
            continue;
        }
        if m == 0xD8 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            p += 2;
            continue;
        }
        let len = u16::from_be_bytes([d[p + 2], d[p + 3]]) as usize;
        if (0xC0..=0xCF).contains(&m) && !matches!(m, 0xC4 | 0xC8 | 0xCC) {
            let s = d.get(p + 4..p + 4 + 6)?;
            let h = u16::from_be_bytes([s[1], s[2]]) as usize;
            let w = u16::from_be_bytes([s[3], s[4]]) as usize;
            let n = s[5] as usize;
            let comps = d.get(p + 10..p + 10 + n * 3);
            let fmt = match (n, comps) {
                (1, _) => Some(PixelFormat::Gray8),
                (3, Some(c)) => {
                    let (h0, v0) = (c[1] >> 4, c[1] & 15);
                    let (h1, v1) = (c[4] >> 4, c[4] & 15);
                    Some(match (h0 / h1.max(1), v0 / v1.max(1)) {
                        (1, 1) => PixelFormat::Yuv444p,
                        (2, 1) => PixelFormat::Yuv422p,
                        (1, 2) => PixelFormat::Yuv440p,
                        (4, 1) => PixelFormat::Yuv411p,
                        _ => PixelFormat::Yuv420p,
                    })
                }
                _ => None,
            };
            return (w > 0 && h > 0).then_some((w, h, fmt));
        }
        if m == 0xDA || m == 0xD9 {
            return None;
        }
        p += 2 + len.max(2);
    }
    None
}

fn webp_info(d: &[u8]) -> Option<(usize, usize, Option<PixelFormat>)> {
    let tag = d.get(12..16)?;
    let b = d.get(20..30)?;
    match tag {
        b"VP8 " if b[3..6] == [0x9d, 0x01, 0x2a] => {
            let w = (u16::from_le_bytes([b[6], b[7]]) & 0x3fff) as usize;
            let h = (u16::from_le_bytes([b[8], b[9]]) & 0x3fff) as usize;
            Some((w, h, Some(PixelFormat::Yuv420p)))
        }
        b"VP8L" if b[0] == 0x2f => {
            let v = u32::from_le_bytes([b[1], b[2], b[3], b[4]]);
            Some(((v & 0x3fff) as usize + 1, ((v >> 14) & 0x3fff) as usize + 1, None))
        }
        b"VP8X" => {
            let w = u32::from_le_bytes([b[4], b[5], b[6], 0]) as usize + 1;
            let h = u32::from_le_bytes([b[7], b[8], b[9], 0]) as usize + 1;
            Some((w, h, None))
        }
        _ => None,
    }
}

/// Width, height and (when it can be told) the decoded pixel format, from the head of a file.
pub(crate) fn header_info(id: CodecId, d: &[u8]) -> Option<(usize, usize, Option<PixelFormat>)> {
    let some = |(w, h, f): (usize, usize, PixelFormat)| (w, h, Some(f));
    match id {
        CodecId::Png | CodecId::Apng => png::probe_info(d).map(some),
        CodecId::Bmp => bmp::probe_info(d).map(some),
        CodecId::Gif => gif::probe_info(d).map(some),
        CodecId::Ppm | CodecId::Pgm | CodecId::Pbm | CodecId::Pam => pnm::probe_info(d).map(some),
        CodecId::Qoi => qoi::probe_info(d).map(some),
        CodecId::Tga => tga::probe_info(d).map(some),
        CodecId::Tiff => tiff::probe_info(d).map(some),
        CodecId::Mjpeg => jpeg_info(d),
        CodecId::WebP => webp_info(d),
        _ => None,
    }
}

/// Build the stream parameters for an image whose first bytes are `head`.
pub(crate) fn params_from_head(id: CodecId, head: &[u8]) -> CodecParameters {
    let mut p = CodecParameters::new(id);
    p.media_type = MediaType::Video;
    if let Some((w, h, fmt)) = header_info(id, head) {
        p.width = w;
        p.height = h;
        p.pix_fmt = fmt;
        if id == CodecId::Mjpeg {
            p.color = ColorInfo::full_range();
        }
    }
    p
}

// ---------------------------------------------------------------------------------
// Pattern handling
// ---------------------------------------------------------------------------------

/// Expand every `%d` / `%0Nd` of `pattern` with `n` (`%%` is a literal percent).
/// `None` when the pattern has no numeric conversion.
pub(crate) fn expand_pattern(pattern: &str, n: i64) -> Option<String> {
    let b = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len() + 8);
    let mut i = 0;
    let mut found = false;
    while i < b.len() {
        if b[i] != b'%' {
            // copy one UTF-8 character
            let ch_len = pattern[i..].chars().next().map_or(1, |c| c.len_utf8());
            out.push_str(&pattern[i..i + ch_len]);
            i += ch_len;
            continue;
        }
        if b.get(i + 1) == Some(&b'%') {
            out.push('%');
            i += 2;
            continue;
        }
        let mut j = i + 1;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j < b.len() && (b[j] == b'd' || b[j] == b'i') {
            let spec = &pattern[i + 1..j];
            let width: usize = spec.trim_start_matches('0').parse().unwrap_or(0).min(64);
            // ffmpeg pads with zeros whether or not the width is written with a leading 0
            out.push_str(&format!("{n:0width$}"));
            found = true;
            i = j + 1;
        } else {
            out.push('%');
            i += 1;
        }
    }
    found.then_some(out)
}

pub(crate) fn has_pattern(s: &str) -> bool {
    expand_pattern(s, 0).is_some()
}

fn glob_match(pat: &[char], name: &[char]) -> bool {
    let (mut p, mut n) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while n < name.len() {
        let mut matched = false;
        if p < pat.len() {
            match pat[p] {
                '*' => {
                    star = Some(p);
                    mark = n;
                    p += 1;
                    continue;
                }
                '?' => matched = true,
                '[' => {
                    if let Some(close) = pat[p + 1..].iter().position(|&c| c == ']').map(|i| i + p + 1) {
                        let mut set = &pat[p + 1..close];
                        let negate = matches!(set.first(), Some('!') | Some('^'));
                        if negate {
                            set = &set[1..];
                        }
                        let mut hit = false;
                        let mut k = 0;
                        while k < set.len() {
                            if k + 2 < set.len() && set[k + 1] == '-' {
                                hit |= set[k] <= name[n] && name[n] <= set[k + 2];
                                k += 3;
                            } else {
                                hit |= set[k] == name[n];
                                k += 1;
                            }
                        }
                        if hit != negate {
                            p = close;
                            matched = true;
                        }
                    } else {
                        matched = name[n] == '[';
                    }
                }
                '\\' if p + 1 < pat.len() => {
                    if pat[p + 1] == name[n] {
                        p += 1;
                        matched = true;
                    }
                }
                c => matched = c == name[n],
            }
        }
        if matched {
            p += 1;
            n += 1;
        } else if let Some(s) = star {
            p = s + 1;
            mark += 1;
            n = mark;
        } else {
            return false;
        }
    }
    while p < pat.len() && pat[p] == '*' {
        p += 1;
    }
    p == pat.len()
}

fn has_glob_chars(s: &str) -> bool {
    s.contains(['*', '?', '['])
}

/// Expand a glob pattern (wildcards allowed in every path component), sorted.
///
/// On Windows the backslash separates path components (as in `C:\\frames\\f_*.png`), so it
/// cannot escape a wildcard there; the results use forward slashes, which Windows accepts.
pub(crate) fn glob(pattern: &str) -> Vec<String> {
    let is_sep = |c: char| c == '/' || (cfg!(windows) && c == '\\');
    let absolute = pattern.starts_with(is_sep);
    // `\\\\server\\share\\...` keeps its double separator
    let unc = cfg!(windows) && pattern.chars().take_while(|c| is_sep(*c)).count() == 2;
    let comps: Vec<&str> = pattern.split(is_sep).filter(|c| !c.is_empty()).collect();
    let root = if unc {
        "//"
    } else if absolute {
        "/"
    } else {
        ""
    };
    let mut bases: Vec<String> = vec![root.to_string()];
    for (ci, comp) in comps.iter().enumerate() {
        let last = ci + 1 == comps.len();
        let mut next = Vec::new();
        for base in &bases {
            let join = |name: &str| {
                if base.is_empty() {
                    name.to_string()
                } else if base.ends_with('/') {
                    format!("{base}{name}")
                } else {
                    format!("{base}/{name}")
                }
            };
            if !has_glob_chars(comp) {
                let p = join(comp);
                if Path::new(&p).exists() {
                    next.push(p);
                }
                continue;
            }
            let pat: Vec<char> = comp.chars().collect();
            let dir = if base.is_empty() { "." } else { base.as_str() };
            let Ok(rd) = std::fs::read_dir(dir) else { continue };
            let mut names: Vec<String> =
                rd.filter_map(|e| e.ok()).filter_map(|e| e.file_name().into_string().ok()).collect();
            names.sort();
            for name in names {
                if name.starts_with('.') && !comp.starts_with('.') {
                    continue;
                }
                let chars: Vec<char> = name.chars().collect();
                if glob_match(&pat, &chars) {
                    let p = join(&name);
                    if last || Path::new(&p).is_dir() {
                        next.push(p);
                    }
                }
            }
        }
        bases = next;
    }
    bases.retain(|p| Path::new(p).is_file());
    bases.sort();
    bases
}

// ---------------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------------

enum Files {
    Single(String),
    Sequence { pattern: String, start: i64, count: u64 },
    List(Vec<String>),
}

impl Files {
    fn count(&self) -> u64 {
        match self {
            Files::Single(_) => 1,
            Files::Sequence { count, .. } => *count,
            Files::List(v) => v.len() as u64,
        }
    }
    fn path(&self, i: u64) -> Option<String> {
        match self {
            Files::Single(p) => (i == 0).then(|| p.clone()),
            Files::Sequence { pattern, start, .. } => expand_pattern(pattern, start + i as i64),
            Files::List(v) => v.get(i as usize).cloned(),
        }
    }
}

struct Image2Demuxer {
    files: Files,
    /// Next frame number (keeps counting across loops).
    index: u64,
    looping: bool,
    streams: Vec<Stream>,
    metadata: Metadata,
    time_base: Rational,
}

fn read_head(path: &str, n: usize) -> Result<Vec<u8>> {
    let f = std::fs::File::open(path).map_err(|e| Error::Io(std::io::Error::new(e.kind(), format!("{path}: {e}"))))?;
    let mut v = Vec::with_capacity(n.min(1 << 16));
    f.take(n as u64).read_to_end(&mut v)?;
    Ok(v)
}

fn parse_framerate(opts: &Options) -> Result<Rational> {
    match opts.get("framerate").or_else(|| opts.get("r")) {
        None => Ok(Rational::new(25, 1)),
        Some(s) => {
            let r = match s.trim() {
                "ntsc" => Some(Rational::new(30000, 1001)),
                "pal" => Some(Rational::new(25, 1)),
                "film" => Some(Rational::new(24, 1)),
                "ntsc-film" => Some(Rational::new(24000, 1001)),
                other => Rational::parse(other),
            };
            match r {
                Some(r) if r.num > 0 && r.den > 0 => Ok(r),
                _ => Err(Error::arg(format!("image2: invalid framerate '{s}'"))),
            }
        }
    }
}

pub(crate) fn open(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    let url = input.name().to_string();
    let url = url.strip_prefix("file:").unwrap_or(&url).to_string();
    if is_stream_url(&url) {
        return Err(Error::arg("image2 reads files; use -f image2pipe for piped images"));
    }
    let fps = parse_framerate(opts)?;
    let pattern_type = opts.get("pattern_type").unwrap_or("default");
    let exists = |p: &str| Path::new(p).is_file();
    let files = match pattern_type {
        "glob" => {
            let list = glob(&url);
            if list.is_empty() {
                return Err(Error::not_found(format!("image2: no files match the glob pattern '{url}'")));
            }
            Files::List(list)
        }
        "none" => Files::Single(url.clone()),
        "default" | "sequence" | "glob_sequence" => {
            if has_pattern(&url) && (pattern_type == "sequence" || !exists(&url)) {
                // The first file is looked for at `start_number` and the `start_number_range - 1`
                // numbers after it.
                let first = opts.get_parsed::<i64>("start_number")?.unwrap_or(0);
                let range = opts.get_parsed::<i64>("start_number_range")?.unwrap_or(5).clamp(1, 1 << 20);
                let start = (first..first.saturating_add(range))
                    .find(|&n| expand_pattern(&url, n).map_or(false, |p| exists(&p)))
                    .ok_or_else(|| {
                        Error::not_found(format!(
                            "image2: could not find a file for pattern '{url}' with index in the range {first}-{}",
                            first.saturating_add(range - 1)
                        ))
                    })?;
                let at = |i: u64| expand_pattern(&url, start + i as i64).map_or(false, |p| exists(&p));
                if !at(0) {
                    return Err(Error::not_found(format!(
                        "image2: {}: no such file",
                        expand_pattern(&url, start).unwrap_or_default()
                    )));
                }
                // Find the end of the contiguous run: gallop, then bisect.
                let mut lo = 0u64;
                let mut hi = 1u64;
                while at(hi) {
                    lo = hi;
                    hi *= 2;
                    if hi > 1 << 40 {
                        break;
                    }
                }
                while hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    if at(mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                Files::Sequence { pattern: url.clone(), start, count: lo + 1 }
            } else {
                Files::Single(url.clone())
            }
        }
        other => return Err(Error::arg(format!("image2: unknown pattern_type '{other}'"))),
    };
    let first = files.path(0).ok_or_else(|| Error::not_found("image2: empty sequence"))?;
    let head = read_head(&first, 256 * 1024)?;
    if head.is_empty() {
        return Err(Error::invalid(format!("image2: {first} is empty")));
    }
    let ext = extension_of(&first);
    let id = match opts.get("c:v").or_else(|| opts.get("vcodec")).and_then(CodecId::from_alias) {
        Some(id) => id,
        None => codec_for_ext(&ext)
            .or_else(|| sniff(&head))
            .ok_or_else(|| Error::invalid(format!("image2: cannot tell the image type of '{first}'")))?,
    };
    // A wrong extension is common; trust the content when it is unambiguous.
    let id = match sniff(&head) {
        Some(s) if s != id && id != CodecId::Tga => s,
        _ => id,
    };
    let mut params = params_from_head(id, &head);
    if params.pix_fmt.is_none() || params.width == 0 {
        // Header probe failed: decode the first picture with our own decoder if we have one.
        if let Some(dec) = crate::decode_fn(id) {
            let full = std::fs::read(&first)?;
            if let Ok(f) = dec(&full) {
                params.width = f.width;
                params.height = f.height;
                params.pix_fmt = Some(f.format);
            }
        }
    }
    params.frame_rate = fps;
    let looping = opts.get_bool("loop", false);
    let time_base = fps.inv();
    let mut st = Stream::new(0, params, time_base);
    st.start_time = Some(0);
    if !looping {
        st.duration = Some(files.count() as i64);
        st.nb_frames = Some(files.count());
    }
    Ok(Box::new(Image2Demuxer { files, index: 0, looping, streams: vec![st], metadata: Metadata::new(), time_base }))
}

impl Demuxer for Image2Demuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let count = self.files.count().max(1);
        let file_index = if self.looping {
            self.index % count
        } else if self.index >= count {
            return Err(Error::Eof);
        } else {
            self.index
        };
        let path = self.files.path(file_index).ok_or(Error::Eof)?;
        let data = match std::fs::read(&path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && self.index > 0 => return Err(Error::Eof),
            Err(e) => return Err(Error::Io(std::io::Error::new(e.kind(), format!("{path}: {e}")))),
        };
        let pts = self.index as i64;
        self.index += 1;
        Ok(Packet {
            stream_index: 0,
            data,
            pts: Some(pts),
            dts: Some(pts),
            duration: 1,
            time_base: self.time_base,
            key: true,
            pos: None,
            ..Default::default()
        })
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let frame = rescale(ts_us.max(0), Rational::MICROS, self.time_base).max(0) as u64;
        self.index = if self.looping { frame } else { frame.min(self.files.count().saturating_sub(1)) };
        Ok(())
    }
}

pub(crate) fn probe(p: &ProbeData) -> u32 {
    let name = p.filename.strip_prefix("file:").unwrap_or(p.filename);
    if is_stream_url(name) {
        return 0;
    }
    let ext = p.extension();
    let known_ext = EXTENSIONS.contains(&ext.as_str());
    if p.buf.is_empty() {
        // Nothing to sniff: a numbered pattern with an image extension is ours.
        return if known_ext && (has_pattern(name) || has_glob_chars(name)) { 99 } else { 0 };
    }
    match sniff(p.buf) {
        Some(CodecId::Gif) => 0,
        Some(CodecId::Png) => {
            // Animated PNGs belong to the apng demuxer.
            match png::parse(p.buf, true) {
                Ok(parsed) if parsed.animated => 0,
                _ => 95,
            }
        }
        Some(CodecId::Mjpeg) => {
            if known_ext || ext.is_empty() {
                95
            } else {
                // could be a raw MJPEG stream under another name
                30
            }
        }
        Some(CodecId::Ppm | CodecId::Pgm | CodecId::Pbm | CodecId::Pam) => {
            if pnm::Header::parse(p.buf).is_ok() {
                95
            } else {
                0
            }
        }
        Some(CodecId::WebP) => 90,
        Some(_) => 95,
        None => {
            if matches!(codec_for_ext(&ext), Some(CodecId::Tga)) && tga::probe_info(p.buf).is_some() {
                60
            } else {
                0
            }
        }
    }
}

pub(crate) fn guess_codec(filename: &str, media: MediaType) -> Option<CodecId> {
    if media != MediaType::Video {
        return None;
    }
    let ext = extension_of(filename);
    match ext.as_str() {
        "pnm" => Some(CodecId::Ppm),
        e => codec_for_ext(e),
    }
}

// ---------------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------------

/// Seconds east of UTC of the local time zone (asked from `date`, once; 0 when that fails).
fn local_utc_offset() -> i64 {
    static OFF: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        let out = std::process::Command::new("date").arg("+%z").stdin(std::process::Stdio::null()).output();
        let Ok(out) = out else { return 0 };
        let s = String::from_utf8_lossy(&out.stdout);
        let s = s.trim();
        let digits = s.get(1..).filter(|d| d.len() == 4 && d.bytes().all(|c| c.is_ascii_digit()));
        let Some(d) = digits else { return 0 };
        let v = d[..2].parse::<i64>().unwrap_or(0) * 3600 + d[2..].parse::<i64>().unwrap_or(0) * 60;
        if s.starts_with('-') {
            -v
        } else {
            v
        }
    })
}

/// Expand the date and time conversions of `strftime` that file names use (`%Y %y %m %d
/// %H %M %S %j %F %T %s %%`) for the Unix time `t` at `offset` seconds east of UTC;
/// anything else is kept as written.
pub(crate) fn strftime_name(template: &str, t: i64, offset: i64) -> String {
    let local = t + offset;
    let (days, secs) = (local.div_euclid(86400), local.rem_euclid(86400));
    // civil date from the day count (proleptic Gregorian calendar)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334][(month - 1) as usize];
    let yday = before + day + i64::from(leap && month > 2);
    let (h, m, sec) = (secs / 3600, secs / 60 % 60, secs % 60);
    let mut out = String::with_capacity(template.len() + 8);
    let mut chars = template.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&year.to_string()),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('H') => out.push_str(&format!("{h:02}")),
            Some('M') => out.push_str(&format!("{m:02}")),
            Some('S') => out.push_str(&format!("{sec:02}")),
            Some('j') => out.push_str(&format!("{yday:03}")),
            Some('F') => out.push_str(&format!("{year}-{month:02}-{day:02}")),
            Some('T') => out.push_str(&format!("{h:02}:{m:02}:{sec:02}")),
            Some('s') => out.push_str(&t.to_string()),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

struct Image2Muxer {
    pattern: String,
    patterned: bool,
    number: i64,
    update: bool,
    /// `-strftime 1`: the name is a `strftime` template of the local time of writing.
    strftime: bool,
    frame_pts: bool,
    /// The name is a `strftime` template, expanded with the local time of every write.
    strftime: bool,
    /// Write to a temporary file and rename it over the target.
    atomic: bool,
    /// `-framerate` / `-r` of the output, when given: the unit of `-frame_pts` numbers.
    rate_opt: Option<Rational>,
    /// The unit of `-frame_pts` numbers (one frame at the stream's frame rate).
    pts_unit: Option<Rational>,
    written: u64,
    video_stream: usize,
}

pub(crate) fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let url = out.name().to_string();
    let pattern = url.strip_prefix("file:").unwrap_or(&url).to_string();
    if is_stream_url(&pattern) {
        return Err(Error::arg("image2 writes files; use -f image2pipe to write images to a pipe"));
    }
    Ok(Box::new(Image2Muxer {
        patterned: has_pattern(&pattern),
        pattern,
        number: opts.get_parsed::<i64>("start_number")?.unwrap_or(1),
        update: opts.get_bool("update", false),
        strftime: opts.get_bool("strftime", false),
        frame_pts: opts.get_bool("frame_pts", false),
        strftime: opts.get_bool("strftime", false),
        atomic: opts.get_bool("atomic_writing", false),
        rate_opt: opts.get("framerate").and_then(Rational::parse).filter(|r| r.num > 0 && r.den > 0),
        pts_unit: None,
        written: 0,
        video_stream: 0,
    }))
}

impl Muxer for Image2Muxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        self.video_stream = streams
            .iter()
            .position(|s| s.params.is_video())
            .ok_or_else(|| Error::arg("image2 muxer: a video stream is required"))?;
        // ffmpeg numbers `-frame_pts` files in the encoder's time base, which for a
        // picture sequence is one frame at the output frame rate.
        let fr = streams[self.video_stream].params.frame_rate;
        self.pts_unit = self.rate_opt.or((fr.num > 0 && fr.den > 0).then_some(fr)).map(|r| r.inv());
        if !self.patterned && !self.update && !self.strftime {
            // a warning, as in ffmpeg: `-loglevel error` hides it
            fffmpeg_core::flog::warning(
                "image2",
                &format!(
                    "The specified filename '{}' does not contain an image sequence pattern or a pattern is \
                     invalid.\nUse a pattern such as %03d for an image sequence or use the -update option (with \
                     -frames:v 1 if needed) to write a single image.",
                    self.pattern
                ),
            );
        }
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.stream_index != self.video_stream || packet.data.is_empty() {
            return Ok(());
        }
        let path = if self.strftime {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            strftime_name(&self.pattern, now as i64, local_utc_offset())
        } else if self.update {
            self.pattern.clone()
        } else if self.strftime {
            crate::timefmt::strftime_now(&self.pattern)
        } else if self.patterned {
            let n = if self.frame_pts {
                match (packet.pts_or_dts(), self.pts_unit) {
                    (Some(t), Some(unit)) if packet.time_base.num > 0 && packet.time_base.den > 0 => {
                        rescale(t, packet.time_base, unit)
                    }
                    (Some(t), _) => t,
                    (None, _) => self.number,
                }
            } else {
                self.number
            };
            expand_pattern(&self.pattern, n).unwrap_or_else(|| self.pattern.clone())
        } else if self.written == 0 {
            self.pattern.clone()
        } else {
            return Err(Error::arg(
                "Cannot write more than one file with the same name. Are you missing the -update option or a \
                 sequence pattern?",
            ));
        };
        let io_err = |e: std::io::Error, p: &str| {
            Error::Io(std::io::Error::new(e.kind(), format!("Could not open file : {p}: {e}")))
        };
        if self.update || self.atomic {
            // Replace atomically so readers never see a half-written picture.
            let tmp = format!("{path}.tmp");
            std::fs::write(&tmp, &packet.data).map_err(|e| io_err(e, &tmp))?;
            std::fs::rename(&tmp, &path).map_err(|e| io_err(e, &path))?;
        } else {
            std::fs::write(&path, &packet.data).map_err(|e| io_err(e, &path))?;
        }
        self.number += 1;
        self.written += 1;
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn patterns() {
        assert_eq!(expand_pattern("f_%04d.png", 7).as_deref(), Some("f_0007.png"));
        // 2026-12-26 10:20:30 UTC, written two hours east of it
        let t = 1_798_280_430;
        assert_eq!(strftime_name("shot_%Y%m%d-%H%M%S_%j_%%.png", t, 7200), "shot_20261226-122030_360_%.png");
        assert_eq!(strftime_name("%F_%T_%s_%q.png", 86399, 0), "1970-01-01_23:59:59_86399_%q.png");
        assert_eq!(strftime_name("%y-%m-%d", 951_782_400, 0), "00-02-29");
        assert_eq!(expand_pattern("f_%d.png", 123).as_deref(), Some("f_123.png"));
        assert_eq!(expand_pattern("f_%3d.png", 5).as_deref(), Some("f_005.png"));
        assert_eq!(expand_pattern("a%d_b%02d.png", 4).as_deref(), Some("a4_b04.png"));
        assert_eq!(expand_pattern("100%%_%02d.jpg", 3).as_deref(), Some("100%_03.jpg"));
        assert_eq!(expand_pattern("plain.png", 3), None);
        assert_eq!(expand_pattern("odd%s.png", 3), None);
        assert_eq!(expand_pattern("ü_%02d.png", 1).as_deref(), Some("ü_01.png"));
        assert!(has_pattern("a%05d.bmp") && !has_pattern("a%%.bmp"));
    }

    #[test]
    fn glob_matching() {
        let m = |p: &str, n: &str| glob_match(&p.chars().collect::<Vec<_>>(), &n.chars().collect::<Vec<_>>());
        assert!(m("*.png", "a.png") && !m("*.png", "a.jpg"));
        assert!(m("f?_[0-9]*.p[np]g", "fx_12.png") && !m("f?_[0-9]*.png", "fx_a.png"));
        assert!(m("[!a]b", "cb") && !m("[!a]b", "ab"));
        assert!(m("a*b*c", "aXXbYYc") && !m("a*b*c", "aXXbYY"));
    }

    #[test]
    fn sniffing_and_ext() {
        assert_eq!(sniff(&png::SIG), Some(CodecId::Png));
        assert_eq!(sniff(b"P6\n1 1\n255\n..."), Some(CodecId::Ppm));
        assert_eq!(sniff(b"\xff\xd8\xff\xe0...."), Some(CodecId::Mjpeg));
        assert_eq!(sniff(b"RIFF\0\0\0\0WEBPVP8 "), Some(CodecId::WebP));
        assert_eq!(sniff(b"hello world, nothing here"), None);
        assert_eq!(codec_for_ext("jpeg"), Some(CodecId::Mjpeg));
        assert_eq!(guess_codec("out_%03d.TGA", MediaType::Video), Some(CodecId::Tga));
        assert_eq!(guess_codec("x.png", MediaType::Audio), None);
        assert_eq!(guess_codec("x.mp4", MediaType::Video), None);
    }

    fn write_seq(dir: &TempDir, n: usize, start: usize) -> Vec<Vec<u8>> {
        let mut m = create(Output::null(&dir.file("s_%03d.png")), &{
            let mut o = Options::new();
            o.set("start_number", start.to_string());
            o
        })
        .unwrap();
        let st = Stream::new(0, CodecParameters::video(CodecId::Png, 32, 24, PixelFormat::Rgb24), Rational::new(1, 25));
        m.write_header(&[st], &Metadata::new()).unwrap();
        let mut all = Vec::new();
        for i in 0..n {
            let mut f = test_frame(PixelFormat::Rgb24, 32, 24);
            f.planes[0].data[0] = i as u8;
            let data = png::encode(&f, &Default::default()).unwrap();
            let mut p = Packet::new(0, data.clone());
            p.pts = Some(i as i64);
            m.write_packet(&p).unwrap();
            all.push(data);
        }
        m.write_trailer().unwrap();
        all
    }

    #[test]
    fn sequence_mux_demux() {
        let dir = TempDir::plain("img2_seq");
        let all = write_seq(&dir, 7, 2);
        assert!(Path::new(&dir.file("s_002.png")).exists() && Path::new(&dir.file("s_008.png")).exists());
        let mut opts = Options::new();
        opts.set("framerate", "10");
        let mut d = open(Input::null(&dir.file("s_%03d.png")), &opts).unwrap();
        let st = &d.streams()[0];
        assert_eq!((st.params.codec_id, st.params.width, st.params.height), (CodecId::Png, 32, 24));
        assert_eq!(st.params.pix_fmt, Some(PixelFormat::Rgb24));
        assert_eq!(st.nb_frames, Some(7));
        assert_eq!(st.time_base, Rational::new(1, 10));
        assert_eq!(d.duration(), Some(700_000));
        for (i, want) in all.iter().enumerate() {
            let p = d.read_packet().unwrap();
            assert_eq!(p.pts, Some(i as i64));
            assert_bytes!(&p.data, want);
        }
        assert!(d.read_packet().unwrap_err().is_eof());
        d.seek(300_000).unwrap();
        assert_bytes!(d.read_packet().unwrap().data, all[3]);
        // explicit start number in the middle
        opts.set("start_number", "5");
        let mut d = open(Input::null(&dir.file("s_%03d.png")), &opts).unwrap();
        assert_eq!(d.streams()[0].nb_frames, Some(4));
        assert_bytes!(d.read_packet().unwrap().data, all[3]);
        // glob
        let mut opts = Options::new();
        opts.set("pattern_type", "glob");
        let mut d = open(Input::null(&dir.file("s_*.png")), &opts).unwrap();
        assert_eq!(d.streams()[0].nb_frames, Some(7));
        assert_bytes!(d.read_packet().unwrap().data, all[0]);
        assert!(open(Input::null(&dir.file("nope_*.png")), &opts).is_err());
        assert!(open(Input::null(&dir.file("nope_%d.png")), &Options::new()).is_err());
    }

    #[test]
    fn single_image_loop_and_update() {
        let dir = TempDir::plain("img2_single");
        let path = dir.file("one.bmp");
        let f = test_frame(PixelFormat::Bgr24, 20, 10);
        std::fs::write(&path, bmp::encode(&f).unwrap()).unwrap();
        let mut d = open(Input::null(&path), &Options::new()).unwrap();
        assert_eq!(d.streams()[0].params.codec_id, CodecId::Bmp);
        assert_eq!(d.streams()[0].params.pix_fmt, Some(PixelFormat::Bgr24));
        d.read_packet().unwrap();
        assert!(d.read_packet().unwrap_err().is_eof());
        let mut o = Options::new();
        o.set("loop", "1");
        let mut d = open(Input::null(&path), &o).unwrap();
        for i in 0..5 {
            assert_eq!(d.read_packet().unwrap().pts, Some(i));
        }
        // content sniffing beats a missing / wrong extension
        let odd = dir.file("picture.dat");
        std::fs::copy(&path, &odd).unwrap();
        assert_eq!(open(Input::null(&odd), &Options::new()).unwrap().streams()[0].params.codec_id, CodecId::Bmp);

        // muxer without a pattern writes only the first frame; -update overwrites
        let st = Stream::new(0, CodecParameters::video(CodecId::Ppm, 1, 1, PixelFormat::Rgb24), Rational::new(1, 25));
        let target = dir.file("out.ppm");
        let mut m = create(Output::null(&target), &Options::new()).unwrap();
        m.write_header(std::slice::from_ref(&st), &Metadata::new()).unwrap();
        m.write_packet(&Packet::new(0, b"first".to_vec())).unwrap();
        // like ffmpeg: the second picture for the same name is an error
        assert!(m.write_packet(&Packet::new(0, b"second".to_vec())).is_err());
        m.write_trailer().unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"first");
        let mut o = Options::new();
        o.set("update", "1");
        let mut m = create(Output::null(&target), &o).unwrap();
        m.write_header(std::slice::from_ref(&st), &Metadata::new()).unwrap();
        m.write_packet(&Packet::new(0, b"first".to_vec())).unwrap();
        m.write_packet(&Packet::new(0, b"second".to_vec())).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"second");
    }

    #[test]
    fn muxer_naming_options() {
        let dir = TempDir::plain("img2_names");
        let mut st =
            Stream::new(0, CodecParameters::video(CodecId::Ppm, 1, 1, PixelFormat::Rgb24), Rational::new(1, 12800));
        st.params.frame_rate = Rational::new(25, 1);
        let pkt = |pts: i64| {
            let mut p = Packet::new(0, format!("p{pts}").into_bytes());
            p.pts = Some(pts);
            p.time_base = Rational::new(1, 12800);
            p
        };
        // -frame_pts: numbers are the pts in units of one frame, -start_number is not used
        let mut o = Options::new();
        o.set("frame_pts", "1");
        o.set("start_number", "7");
        let mut m = create(Output::null(&dir.file("k_%d.ppm")), &o).unwrap();
        m.write_header(std::slice::from_ref(&st), &Metadata::new()).unwrap();
        for pts in [0, 12800, 25600] {
            m.write_packet(&pkt(pts)).unwrap();
        }
        for n in [0, 25, 50] {
            assert!(Path::new(&dir.file(&format!("k_{n}.ppm"))).is_file(), "k_{n}.ppm");
        }
        // -framerate (from -r) wins over the stream's rate
        o.set("framerate", "5");
        let mut m = create(Output::null(&dir.file("r_%d.ppm")), &o).unwrap();
        m.write_header(std::slice::from_ref(&st), &Metadata::new()).unwrap();
        m.write_packet(&pkt(12800)).unwrap();
        assert!(Path::new(&dir.file("r_5.ppm")).is_file());
        // -strftime: the template is expanded with the clock, %d is the day of the month,
        // and writing the same name again is fine
        let mut o = Options::new();
        o.set("strftime", "1");
        let mut m = create(Output::null(&dir.file("s_%Y_%%d.ppm")), &o).unwrap();
        m.write_header(std::slice::from_ref(&st), &Metadata::new()).unwrap();
        m.write_packet(&pkt(0)).unwrap();
        m.write_packet(&pkt(512)).unwrap();
        let year = crate::timefmt::strftime_now("%Y");
        assert_eq!(std::fs::read(dir.file(&format!("s_{year}_%d.ppm"))).unwrap(), b"p512");
        // -atomic_writing leaves no temporary file behind
        let mut o = Options::new();
        o.set("atomic_writing", "1");
        let mut m = create(Output::null(&dir.file("a%d.ppm")), &o).unwrap();
        m.write_header(std::slice::from_ref(&st), &Metadata::new()).unwrap();
        m.write_packet(&pkt(0)).unwrap();
        assert!(Path::new(&dir.file("a1.ppm")).is_file() && !Path::new(&dir.file("a1.ppm.tmp")).exists());
        // -update keeps the name as written, even with a pattern in it
        let mut o = Options::new();
        o.set("update", "1");
        let mut m = create(Output::null(&dir.file("u%d.ppm")), &o).unwrap();
        m.write_header(std::slice::from_ref(&st), &Metadata::new()).unwrap();
        m.write_packet(&pkt(0)).unwrap();
        assert!(Path::new(&dir.file("u%d.ppm")).is_file());
    }

    #[test]
    fn probing() {
        let pd = |buf: &'static [u8], filename: &'static str| ProbeData { buf, filename };
        assert!(probe(&pd(b"", "frames/f_%04d.png")) > 90);
        assert_eq!(probe(&pd(b"", "movie_%d.mp4")), 0);
        assert_eq!(probe(&pd(b"GIF89a\x01\0\x01\0\0\0\0", "x.gif")), 0);
        assert!(probe(&pd(b"P6\n2 2\n255\n............", "x.ppm")) > 90);
        assert!(probe(&pd(b"\xff\xd8\xff\xe0\0\x10JFIF", "x.jpg")) > 90);
        assert!(probe(&pd(b"\xff\xd8\xff\xe0\0\x10JFIF", "x.mjpeg")) < 50);
        assert_eq!(probe(&pd(b"\0\0\0\x20ftypisom", "x.mp4")), 0);
        assert_eq!(probe(&pd(b"\x89PNG\r\n\x1a\n", "-")), 0);
    }

    #[test]
    fn jpeg_and_webp_headers() {
        let Some(dir) = TempDir::new("img2_hdr") else { return };
        for (pf, want) in
            [("yuvj420p", PixelFormat::Yuv420p), ("yuvj444p", PixelFormat::Yuv444p), ("yuvj422p", PixelFormat::Yuv422p)]
        {
            let path = dir.file(&format!("{pf}.jpg"));
            assert!(ffmpeg_make(&["-pix_fmt", pf], &path, 98, 54));
            let d = open(Input::null(&path), &Options::new()).unwrap();
            let p = &d.streams()[0].params;
            assert_eq!((p.codec_id, p.width, p.height, p.pix_fmt), (CodecId::Mjpeg, 98, 54, Some(want)));
        }
    }
}
