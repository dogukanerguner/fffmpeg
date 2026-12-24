//! HLS (HTTP Live Streaming) output and local playlist input, plus the generic
//! `segment` muxer for MPEG-TS segments.
use crate::demux::{TsDemuxer, TS_TIME_BASE};
use crate::mux::TsWriter;
use fffmpeg_core::{
    rescale, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Output, Packet, ProbeData, Rational, Result,
    Stream,
};
use std::collections::VecDeque;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

fn strip_file_url(url: &str) -> &str {
    url.strip_prefix("file://").or_else(|| url.strip_prefix("file:")).unwrap_or(url)
}

/// Expand a printf style `%d` / `%05d` pattern (`%%` is a literal percent sign).
/// Returns `None` when the pattern has no integer conversion.
pub fn format_pattern(pattern: &str, n: u64) -> Option<String> {
    let mut out = String::with_capacity(pattern.len() + 8);
    let mut found = false;
    let b = pattern.as_bytes();
    let mut i = 0;
    let mut lit = 0;
    while i < b.len() {
        if b[i] == b'%' {
            if b.get(i + 1) == Some(&b'%') {
                out.push_str(&pattern[lit..i]);
                out.push('%');
                i += 2;
                lit = i;
                continue;
            }
            let mut j = i + 1;
            let zero = b.get(j) == Some(&b'0');
            let mut width = 0usize;
            while j < b.len() && b[j].is_ascii_digit() {
                width = (width * 10 + (b[j] - b'0') as usize).min(32);
                j += 1;
            }
            if matches!(b.get(j), Some(&b'd') | Some(&b'i') | Some(&b'u')) {
                out.push_str(&pattern[lit..i]);
                if zero {
                    out.push_str(&format!("{n:0width$}"));
                } else {
                    out.push_str(&format!("{n:width$}"));
                }
                found = true;
                i = j + 1;
                lit = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&pattern[lit..]);
    found.then_some(out)
}

// ---------------------------------------------------------------------------------
// Segmenting muxer (hls + segment)
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlaylistType {
    Live,
    Event,
    Vod,
}

struct Segment {
    uri: String,
    path: PathBuf,
    duration: f64,
    discontinuity: bool,
}

pub struct SegmentMuxer {
    name: &'static str,
    ts_opts: Options,
    playlist: Option<PathBuf>,
    pattern: String,
    base_url: String,
    seg_time: f64,
    list_size: usize,
    playlist_type: PlaylistType,
    delete_segments: bool,
    independent: bool,
    writer: Option<TsWriter>,
    out: Option<Output>,
    cur: Option<(String, PathBuf)>,
    segs: VecDeque<Segment>,
    expired: VecDeque<PathBuf>,
    media_seq: u64,
    next_index: u64,
    ref_stream: usize,
    has_video: bool,
    first_ts: Option<i64>,
    seg_start: i64,
    seg_packets: u64,
    ref_end: i64,
    any_end: i64,
    segments_done: u64,
    max_duration: f64,
    pending_discontinuity: bool,
}

/// `hls` muxer factory.
pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let url = strip_file_url(out.name()).to_string();
    if url.is_empty() || fffmpeg_core::io::is_pipe_url(&url) {
        return Err(Error::arg("hls: the output must be a playlist file name"));
    }
    let playlist = PathBuf::from(&url);
    let pattern = match opts.get("hls_segment_filename") {
        Some(p) => strip_file_url(p).to_string(),
        None => {
            let stem = playlist.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "out".into());
            let name = format!("{}%d.ts", stem.replace('%', "%%"));
            match playlist.parent() {
                Some(dir) if !dir.as_os_str().is_empty() => {
                    format!("{}/{}", dir.to_string_lossy().replace('%', "%%"), name)
                }
                _ => name,
            }
        }
    };
    if format_pattern(&pattern, 0).is_none() {
        return Err(Error::arg("hls: hls_segment_filename must contain a %d sequence number"));
    }
    if let Some(t) = opts.get("hls_segment_type") {
        if t != "mpegts" {
            return Err(Error::unsupported(format!("hls: segment type '{t}' is not supported (only mpegts)")));
        }
    }
    let flags = opts.get("hls_flags").unwrap_or("");
    let has_flag = |f: &str| flags.split(['+', '|', ',']).any(|x| x.trim() == f);
    let playlist_type = match opts.get("hls_playlist_type") {
        None | Some("") | Some("0") => PlaylistType::Live,
        Some("vod") | Some("2") => PlaylistType::Vod,
        Some("event") | Some("1") => PlaylistType::Event,
        Some(o) => return Err(Error::arg(format!("hls: unknown hls_playlist_type '{o}'"))),
    };
    let seg_time = parse_seconds(opts, "hls_time", 2.0)?;
    let mut list_size: usize = opts.get_parsed("hls_list_size")?.unwrap_or(5);
    if playlist_type != PlaylistType::Live {
        list_size = 0;
    }
    let start_number: u64 = opts.get_parsed("start_number")?.unwrap_or(0);
    let mut m = SegmentMuxer::new("hls", opts, Some(playlist), pattern, seg_time, list_size, start_number);
    m.base_url = opts.get("hls_base_url").unwrap_or("").to_string();
    m.playlist_type = playlist_type;
    m.delete_segments = has_flag("delete_segments");
    m.independent = has_flag("independent_segments");
    if has_flag("append_list") {
        m.load_existing();
    }
    Ok(Box::new(m))
}

/// `segment` muxer factory: `Output::name()` is the segment file name pattern.
pub fn create_segment(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let pattern = strip_file_url(out.name()).to_string();
    if format_pattern(&pattern, 0).is_none() {
        return Err(Error::arg("segment: the output file name must contain a %d sequence number (e.g. out%03d.ts)"));
    }
    let fmt =
        opts.get("segment_format").map(|s| s.to_string()).unwrap_or_else(
            || match fffmpeg_core::registry::extension_of(&pattern).as_str() {
                "ts" | "m2t" | "mts" => "mpegts".to_string(),
                other => other.to_string(),
            },
        );
    if fmt != "mpegts" {
        return Err(Error::unsupported(format!("segment: only MPEG-TS segments are supported (got format '{fmt}')")));
    }
    let seg_time = parse_seconds(opts, "segment_time", 2.0)?;
    let list_size: usize = opts.get_parsed("segment_list_size")?.unwrap_or(0);
    let start_number: u64 = opts.get_parsed("segment_start_number")?.unwrap_or(0);
    let playlist = opts.get("segment_list").map(|p| PathBuf::from(strip_file_url(p)));
    let m = SegmentMuxer::new("segment", opts, playlist, pattern, seg_time, list_size, start_number);
    Ok(Box::new(m))
}

fn parse_seconds(opts: &Options, key: &str, default: f64) -> Result<f64> {
    let Some(v) = opts.get(key) else { return Ok(default) };
    let secs = match v.trim().parse::<f64>() {
        Ok(f) => Some(f),
        Err(_) => fffmpeg_core::rational::parse_time(v).map(|us| us as f64 / 1e6),
    };
    match secs {
        Some(s) if s.is_finite() && s > 0.0 => Ok(s),
        _ => Err(Error::arg(format!("invalid value '{v}' for option '{key}'"))),
    }
}

impl SegmentMuxer {
    fn new(
        name: &'static str,
        opts: &Options,
        playlist: Option<PathBuf>,
        pattern: String,
        seg_time: f64,
        list_size: usize,
        start_number: u64,
    ) -> SegmentMuxer {
        SegmentMuxer {
            name,
            ts_opts: opts.clone(),
            playlist,
            pattern,
            base_url: String::new(),
            seg_time,
            list_size,
            playlist_type: PlaylistType::Live,
            delete_segments: false,
            independent: false,
            writer: None,
            out: None,
            cur: None,
            segs: VecDeque::new(),
            expired: VecDeque::new(),
            media_seq: start_number,
            next_index: start_number,
            ref_stream: 0,
            has_video: false,
            first_ts: None,
            seg_start: 0,
            seg_packets: 0,
            ref_end: i64::MIN,
            any_end: i64::MIN,
            segments_done: 0,
            max_duration: 0.0,
            pending_discontinuity: false,
        }
    }

    /// `append_list`: continue an existing playlist.
    fn load_existing(&mut self) {
        let Some(pl) = &self.playlist else { return };
        let Ok(text) = std::fs::read_to_string(pl) else { return };
        let dir = pl.parent().map(Path::to_path_buf).unwrap_or_default();
        let parsed = parse_playlist(&text);
        if parsed.segments.is_empty() {
            return;
        }
        self.media_seq = parsed.media_sequence;
        self.next_index = parsed.media_sequence + parsed.segments.len() as u64;
        for (uri, duration) in parsed.segments {
            let rel = uri.strip_prefix(self.base_url.as_str()).unwrap_or(&uri).to_string();
            self.max_duration = self.max_duration.max(duration);
            self.segs.push_back(Segment { path: dir.join(&rel), uri, duration, discontinuity: false });
        }
        self.pending_discontinuity = true;
    }

    fn open_segment(&mut self) -> Result<()> {
        let path = format_pattern(&self.pattern, self.next_index)
            .ok_or_else(|| Error::arg(format!("{}: bad segment file name pattern", self.name)))?;
        self.next_index += 1;
        let pbuf = PathBuf::from(&path);
        // URI relative to the playlist when the segment lives below the playlist's directory.
        let dir = self.playlist.as_ref().and_then(|p| p.parent()).map(Path::to_path_buf).unwrap_or_default();
        let rel = if dir.as_os_str().is_empty() {
            path.clone()
        } else {
            match pbuf.strip_prefix(&dir) {
                Ok(r) => r.to_string_lossy().into_owned(),
                Err(_) => path.clone(),
            }
        };
        self.out = Some(Output::create(&path)?);
        // With a base URL the playlist refers to the bare file name, like ffmpeg does.
        let uri = if self.base_url.is_empty() {
            rel
        } else {
            let base = pbuf.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or(rel);
            format!("{}{}", self.base_url, base)
        };
        self.cur = Some((uri, pbuf));
        self.seg_packets = 0;
        if let Some(w) = self.writer.as_mut() {
            w.request_tables();
        }
        Ok(())
    }

    fn close_segment(&mut self, end: i64, last: bool) -> Result<()> {
        let (Some(w), Some(out)) = (self.writer.as_mut(), self.out.as_mut()) else { return Ok(()) };
        w.flush(out)?;
        out.flush()?;
        self.out = None;
        let Some((uri, path)) = self.cur.take() else { return Ok(()) };
        let duration = ((end - self.seg_start).max(0)) as f64 / 90000.0;
        self.seg_start = end;
        self.segments_done += 1;
        if last && self.seg_packets == 0 && duration == 0.0 {
            // Nothing was written into the final segment.
            let _ = std::fs::remove_file(&path);
        } else {
            self.max_duration = self.max_duration.max(duration);
            let discontinuity = std::mem::take(&mut self.pending_discontinuity);
            self.segs.push_back(Segment { uri, path, duration, discontinuity });
        }
        while self.list_size > 0 && self.segs.len() > self.list_size {
            if let Some(old) = self.segs.pop_front() {
                self.media_seq += 1;
                if self.delete_segments {
                    self.expired.push_back(old.path);
                }
            }
        }
        // Keep one expired segment around for clients that still hold the previous playlist.
        while self.expired.len() > 1 {
            if let Some(p) = self.expired.pop_front() {
                let _ = std::fs::remove_file(p);
            }
        }
        self.write_playlist(last)
    }

    fn write_playlist(&self, ended: bool) -> Result<()> {
        let Some(pl) = &self.playlist else { return Ok(()) };
        let mut s = String::with_capacity(256 + self.segs.len() * 48);
        let version = if self.independent { 6 } else { 3 };
        let target = ((self.max_duration - 1e-9).ceil() as u64).max(1);
        s.push_str("#EXTM3U\n");
        s.push_str(&format!("#EXT-X-VERSION:{version}\n"));
        s.push_str(&format!("#EXT-X-TARGETDURATION:{target}\n"));
        s.push_str(&format!("#EXT-X-MEDIA-SEQUENCE:{}\n", self.media_seq));
        match self.playlist_type {
            PlaylistType::Vod => s.push_str("#EXT-X-PLAYLIST-TYPE:VOD\n"),
            PlaylistType::Event => s.push_str("#EXT-X-PLAYLIST-TYPE:EVENT\n"),
            PlaylistType::Live => {}
        }
        if self.independent {
            s.push_str("#EXT-X-INDEPENDENT-SEGMENTS\n");
        }
        for seg in &self.segs {
            if seg.discontinuity {
                s.push_str("#EXT-X-DISCONTINUITY\n");
            }
            s.push_str(&format!("#EXTINF:{:.6},\n{}\n", seg.duration, seg.uri));
        }
        if ended {
            s.push_str("#EXT-X-ENDLIST\n");
        }
        // Replace atomically so that clients never see a partial playlist.
        let mut tmp = pl.clone().into_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        std::fs::write(&tmp, s)?;
        if let Err(e) = std::fs::rename(&tmp, pl) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(())
    }
}

impl Muxer for SegmentMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        self.writer = Some(TsWriter::new(streams, metadata, &self.ts_opts)?);
        self.has_video = streams.iter().any(|s| s.media_type() == MediaType::Video && !s.disposition.attached_pic);
        self.ref_stream = streams
            .iter()
            .position(|s| s.media_type() == MediaType::Video && !s.disposition.attached_pic)
            .or_else(|| streams.iter().position(|s| s.media_type() == MediaType::Audio))
            .unwrap_or(0);
        self.open_segment()
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if self.writer.is_none() {
            return Err(Error::arg(format!("{}: write_packet before write_header", self.name)));
        }
        let tb = packet.time_base;
        if let Some(t) = packet.pts_or_dts().map(|t| rescale(t, tb, TS_TIME_BASE)) {
            let end = t + rescale(packet.duration, tb, TS_TIME_BASE).max(0);
            self.any_end = self.any_end.max(end);
            if packet.stream_index == self.ref_stream {
                let first = *self.first_ts.get_or_insert_with(|| {
                    self.seg_start = t;
                    t
                });
                let can_split = (!self.has_video || packet.key) && self.seg_packets > 0 && t > self.seg_start;
                // Cumulative target like ffmpeg, so that segment boundaries do not drift.
                let target = self.seg_time * (self.segments_done + 1) as f64 * 90000.0;
                if can_split && (t - first) as f64 >= target - 0.5 {
                    self.close_segment(t, false)?;
                    self.open_segment()?;
                }
                self.ref_end = self.ref_end.max(end);
            }
        }
        self.seg_packets += 1;
        match (self.writer.as_mut(), self.out.as_mut()) {
            (Some(w), Some(out)) => w.write_packet(packet, out),
            _ => Err(Error::arg(format!("{}: no open segment", self.name))),
        }
    }

    fn write_trailer(&mut self) -> Result<()> {
        if self.writer.is_none() {
            return Err(Error::arg(format!("{}: write_trailer before write_header", self.name)));
        }
        let mut end = if self.ref_end > self.seg_start { self.ref_end } else { self.any_end };
        if self.first_ts.is_none() {
            // The reference stream never produced a packet.
            end = self.seg_start;
        }
        self.close_segment(end.max(self.seg_start), true)
    }
}

// ---------------------------------------------------------------------------------
// Playlist parsing / demuxer
// ---------------------------------------------------------------------------------

#[derive(Default)]
struct Playlist {
    media_sequence: u64,
    /// `(uri, duration in seconds)`
    segments: Vec<(String, f64)>,
    /// `(bandwidth, uri)`
    variants: Vec<(u64, String)>,
    encrypted: bool,
    has_map: bool,
    byterange: bool,
}

fn parse_playlist(text: &str) -> Playlist {
    let mut p = Playlist::default();
    let mut dur = 0.0f64;
    let mut variant: Option<u64> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("#EXTINF:") {
            let num = rest.split(',').next().unwrap_or("").trim();
            dur = num.parse::<f64>().ok().filter(|d| d.is_finite() && *d >= 0.0).unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            p.media_sequence = rest.trim().parse().unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("#EXT-X-STREAM-INF:") {
            let bw = rest
                .split(',')
                .find_map(|kv| kv.trim().strip_prefix("BANDWIDTH="))
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
            variant = Some(bw);
        } else if let Some(rest) = line.strip_prefix("#EXT-X-KEY:") {
            if !rest.contains("METHOD=NONE") {
                p.encrypted = true;
            }
        } else if line.starts_with("#EXT-X-MAP:") {
            p.has_map = true;
        } else if line.starts_with("#EXT-X-BYTERANGE:") {
            p.byterange = true;
        } else if line.starts_with('#') {
            continue;
        } else if let Some(bw) = variant.take() {
            p.variants.push((bw, line.to_string()));
        } else {
            p.segments.push((line.to_string(), dur));
            dur = 0.0;
        }
    }
    p
}

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(p.buf);
    if !b.starts_with(b"#EXTM3U") {
        return 0;
    }
    let head = &b[..b.len().min(8192)];
    let has = |needle: &[u8]| head.windows(needle.len()).any(|w| w == needle);
    if has(b"#EXT-X-STREAM-INF:")
        || has(b"#EXT-X-TARGETDURATION:")
        || has(b"#EXT-X-MEDIA-SEQUENCE:")
        || has(b"#EXTINF:")
    {
        100
    } else {
        // A plain M3U list: only claim it by extension.
        0
    }
}

/// Reads a list of files as one continuous stream.
struct ChainReader {
    files: Vec<PathBuf>,
    next: usize,
    cur: Option<File>,
}

impl Read for ChainReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if let Some(f) = self.cur.as_mut() {
                let n = f.read(buf)?;
                if n > 0 || buf.is_empty() {
                    return Ok(n);
                }
                self.cur = None;
            }
            let Some(path) = self.files.get(self.next) else { return Ok(0) };
            self.next += 1;
            let f = File::open(path)
                .map_err(|e| std::io::Error::new(e.kind(), format!("HLS segment {}: {e}", path.display())))?;
            self.cur = Some(f);
        }
    }
}

fn resolve(base_dir: &Path, uri: &str) -> Result<PathBuf> {
    let uri = uri.split(['?', '#']).next().unwrap_or(uri);
    if let Some(rest) = uri.strip_prefix("file://").or_else(|| uri.strip_prefix("file:")) {
        return Ok(PathBuf::from(rest));
    }
    if uri.contains("://") {
        return Err(Error::unsupported(format!(
            "hls: network segments are not supported (only local playlists): {uri}"
        )));
    }
    let p = Path::new(uri);
    Ok(if p.is_absolute() { p.to_path_buf() } else { base_dir.join(p) })
}

pub struct HlsDemuxer {
    ts: TsDemuxer,
    name: String,
    files: Vec<PathBuf>,
    /// Start of each segment in seconds from the start of the playlist.
    starts: Vec<f64>,
}

pub fn open(mut input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    let name = input.name().to_string();
    let mut path = PathBuf::from(strip_file_url(&name));
    let mut data = input.read_up_to(4 << 20)?;
    if data.is_empty() {
        data = std::fs::read(&path)?;
    }
    drop(input);
    let mut pl = parse_playlist(&String::from_utf8_lossy(&data));
    // Master playlist: follow the highest bandwidth variant.
    let mut depth = 0;
    while pl.segments.is_empty() && !pl.variants.is_empty() {
        depth += 1;
        if depth > 4 {
            return Err(Error::invalid("hls: playlists nested too deeply"));
        }
        let (_, uri) = pl.variants.iter().max_by_key(|v| v.0).cloned().unwrap_or_default();
        let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        path = resolve(&dir, &uri)?;
        let text = std::fs::read(&path)
            .map_err(|e| Error::Io(std::io::Error::new(e.kind(), format!("{}: {e}", path.display()))))?;
        pl = parse_playlist(&String::from_utf8_lossy(&text));
    }
    if pl.segments.is_empty() {
        return Err(Error::invalid("hls: the playlist has no segments"));
    }
    if pl.encrypted {
        return Err(Error::unsupported("hls: encrypted segments are not supported"));
    }
    if pl.has_map {
        return Err(Error::unsupported("hls: fragmented MP4 segments (EXT-X-MAP) are not supported"));
    }
    if pl.byterange {
        return Err(Error::unsupported("hls: byte range segments are not supported"));
    }
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut files = Vec::with_capacity(pl.segments.len());
    let mut starts = Vec::with_capacity(pl.segments.len());
    let mut total = 0.0;
    for (uri, dur) in &pl.segments {
        files.push(resolve(&dir, uri)?);
        starts.push(total);
        total += dur;
    }
    let chain = ChainReader { files: files.clone(), next: 0, cur: None };
    let mut ts = TsDemuxer::new(Input::from_reader(Box::new(chain), &name), opts)?;
    if total > 0.0 {
        ts.forced_duration_us = Some((total * 1e6).round() as i64);
    }
    Ok(Box::new(HlsDemuxer { ts, name, files, starts }))
}

impl Demuxer for HlsDemuxer {
    fn streams(&self) -> &[Stream] {
        self.ts.streams()
    }
    fn metadata(&self) -> &Metadata {
        self.ts.metadata()
    }
    fn duration(&self) -> Option<i64> {
        self.ts.duration()
    }
    fn read_packet(&mut self) -> Result<Packet> {
        self.ts.read_packet()
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let start = self.ts.start_ts().unwrap_or(0);
        let start_us = rescale(start, TS_TIME_BASE, Rational::MICROS);
        let rel = (ts_us - start_us).max(0) as f64 / 1e6;
        // Last segment starting at or before the target.
        let k = self.starts.partition_point(|s| *s <= rel).saturating_sub(1);
        let chain = ChainReader { files: self.files[k..].to_vec(), next: 0, cur: None };
        let reference = start + (self.starts[k] * 90000.0) as i64;
        self.ts.replace_input(Input::from_reader(Box::new(chain), &self.name), reference);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns() {
        assert_eq!(format_pattern("out%d.ts", 7).as_deref(), Some("out7.ts"));
        assert_eq!(format_pattern("a/b%03d.ts", 7).as_deref(), Some("a/b007.ts"));
        assert_eq!(format_pattern("100%%_%5d.ts", 42).as_deref(), Some("100%_   42.ts"));
        assert_eq!(format_pattern("plain.ts", 1), None);
        assert_eq!(format_pattern("bad%s.ts", 1), None);
    }

    #[test]
    fn playlist_parsing() {
        let p = parse_playlist(
            "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:4\n#EXTINF:2.000000,\na4.ts\n#EXTINF:1.5,title\r\nb/a5.ts\n#EXT-X-ENDLIST\n",
        );
        assert_eq!(p.media_sequence, 4);
        assert_eq!(p.segments, vec![("a4.ts".to_string(), 2.0), ("b/a5.ts".to_string(), 1.5)]);
        let m = parse_playlist("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1000,RESOLUTION=1x1\nlow.m3u8\n#EXT-X-STREAM-INF:PROGRAM-ID=1,BANDWIDTH=5000\nhigh.m3u8\n");
        assert_eq!(m.variants, vec![(1000, "low.m3u8".to_string()), (5000, "high.m3u8".to_string())]);
        assert!(m.segments.is_empty());
        assert!(resolve(Path::new("/x"), "http://example.com/a.ts").is_err());
        assert_eq!(resolve(Path::new("/x"), "a.ts").unwrap(), PathBuf::from("/x/a.ts"));
    }

    #[test]
    fn probing() {
        assert_eq!(probe(&ProbeData { buf: b"#EXTM3U\n#EXT-X-TARGETDURATION:2\n", filename: "x" }), 100);
        assert_eq!(probe(&ProbeData { buf: b"#EXTM3U\nsong.mp3\n", filename: "x.m3u" }), 0);
        assert_eq!(probe(&ProbeData { buf: b"\x47\x40\x00", filename: "x" }), 0);
    }
}
