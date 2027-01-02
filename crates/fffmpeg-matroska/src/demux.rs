//! Matroska / WebM demuxer.
//!
//! The reader is a flat state machine over the element stream: the Segment and the
//! Clusters are "entered" (only their header is consumed) and every other element is
//! either parsed from memory (Info, Tracks, Cues, ...) or streamed (blocks). That makes
//! unknown-size Segments / Clusters (live streams) and non-seekable input work without
//! any special casing.
use crate::codec::{self, AudioHint, PayloadForm};
use crate::ebml::{self, get_float, get_string, get_uint, id, Elements, UNKNOWN_SIZE};
use fffmpeg_core::Orientation;
use fffmpeg_core::{
    Chapter, CodecId, CodecParameters, ColorInfo, ColorMatrix, ColorRange, Demuxer, Error, Input, MediaType, Metadata,
    Options, Packet, ProbeData, Rational, Result, Stream,
};
use std::collections::VecDeque;

/// Upper bound for master elements that are parsed from memory.
const MAX_MASTER: u64 = 1 << 28;
/// Upper bound for a single block (seekable input: also bounded by the file size).
const MAX_BLOCK: u64 = 1 << 30;
/// Upper bound for a single block read from a pipe, where a corrupt size cannot be
/// checked against anything.
const MAX_BLOCK_STREAMED: u64 = 1 << 27;
/// Cluster timestamps and codec delays are clamped to this many ticks so that
/// timestamp arithmetic cannot overflow on corrupt values.
const MAX_TICKS: u64 = 1 << 56;
/// Upper bound for one zlib-inflated frame.
const MAX_INFLATE: usize = 1 << 28;

/// Extract the EBML `DocType` from the first bytes of a file.
pub fn probe_doc_type(buf: &[u8]) -> Option<String> {
    if buf.len() < 5 || buf[..4] != [0x1A, 0x45, 0xDF, 0xA3] {
        return None;
    }
    let (size, sl) = ebml::parse_vint(&buf[4..])?;
    let body = &buf[4 + sl..];
    let body = &body[..body.len().min(size.min(4096) as usize)];
    Elements::new(body).find(|&(i, _)| i == id::DOC_TYPE).map(|(_, d)| get_string(d))
}

/// Content probe: 100 for `matroska` / `webm` documents.
pub fn probe(p: &ProbeData) -> u32 {
    if p.buf.len() < 4 || p.buf[..4] != [0x1A, 0x45, 0xDF, 0xA3] {
        return 0;
    }
    match probe_doc_type(p.buf).as_deref() {
        Some("matroska") | Some("webm") => 100,
        // EBML, but a truncated header or another document type
        Some(_) => 20,
        None => 50,
    }
}

pub fn open(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    Ok(Box::new(MatroskaDemuxer::open(input, opts)?))
}

#[derive(Clone, Debug)]
enum Encoding {
    /// Compression algorithm 3: the stripped bytes are prepended to every frame.
    HeaderStrip(Vec<u8>),
    /// Compression algorithm 0.
    Zlib,
}

#[derive(Clone, Debug)]
struct Track {
    number: u64,
    uid: u64,
    codec: CodecId,
    is_audio: bool,
    form: PayloadForm,
    /// Block timestamps are decode timestamps.
    ts_is_dts: bool,
    /// The codec reorders frames: the container only knows the pts.
    reorder: bool,
    default_duration_ns: u64,
    codec_delay_ticks: i64,
    encodings: Vec<Encoding>,
    sample_rate: u32,
    channels: u16,
    bits: u32,
    /// Codec extradata, kept only where packet durations are derived from it.
    extra: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct Cue {
    time: u64,
    track: u64,
    /// Cluster position relative to the Segment data start.
    cluster: u64,
}

/// Which packets behind a seek are delivered (subtitles always are).
#[derive(Clone, Copy, PartialEq)]
enum Resume {
    Now,
    /// From the first keyframe of any stream that is not before this time: the indexed one,
    /// unless other packets in front of it are as late.
    AtKey(i64),
    /// From the first keyframe of this stream.
    WithStream(usize),
    /// From the first packet that is not before this time, keyframe or not.
    At(i64),
}

struct RawBlock {
    track: usize,
    rel: i16,
    key: bool,
    first: Vec<u8>,
    more: Vec<Vec<u8>>,
    pos: u64,
    alpha: Option<Vec<u8>>,
}

/// The second picture of a frame, from the content of `BlockAdditions`.
fn alpha_of(additions: &[u8]) -> Option<Vec<u8>> {
    for (_, more) in Elements::new(additions).filter(|e| e.0 == id::BLOCK_MORE) {
        // (1 is what the identifier is if it is not given)
        let kind = Elements::new(more).find(|e| e.0 == id::BLOCK_ADD_ID).map_or(1, |e| get_uint(e.1));
        if kind == 1 {
            return Elements::new(more).find(|e| e.0 == id::BLOCK_ADDITIONAL).map(|e| e.1.to_vec());
        }
    }
    None
}

struct TagSet {
    track_uids: Vec<u64>,
    /// Targets something that is not exposed (chapter, edition, attachment).
    other_target: bool,
    tags: Vec<(String, String)>,
}

pub struct MatroskaDemuxer {
    input: Input,
    streams: Vec<Stream>,
    tracks: Vec<Track>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    doc_type: String,
    /// Nanoseconds per timestamp tick.
    scale: u64,
    time_base: Rational,
    duration_ticks: f64,
    segment_start: u64,
    first_cluster: Option<u64>,
    cluster_ts: u64,
    queue: VecDeque<Packet>,
    done: bool,
    have_info: bool,
    have_tracks: bool,
    /// Positions of level 1 elements that were already parsed.
    parsed: Vec<u64>,
    /// SeekHead targets (absolute positions) not yet visited.
    seek_targets: Vec<(u32, u64)>,
    cues_pos: Option<u64>,
    cues: Vec<Cue>,
    cues_loaded: bool,
    pending_tags: Vec<TagSet>,
    /// Attached files read from the header, until they are turned into streams.
    attachments: Vec<Attachment>,
    header_done: bool,
    /// Position of the cluster being read.
    cluster_pos: u64,
    /// After a seek: where reading resumes.
    resume: Resume,
}

/// The screen a video was made on; `None` if not all of it is said.
fn mastering(d: &[u8]) -> Option<fffmpeg_core::Mastering> {
    let mut all = [None; 10];
    for (id, v) in Elements::new(d) {
        if let Some(i) = id::MASTERING.iter().position(|m| *m == id) {
            all[i] = Some(get_float(v));
        }
    }
    let point = |i: usize| {
        let part = |v: f64| (v * 50000.0).round().clamp(0.0, 65535.0) as u16;
        Some((part(all[i]?), part(all[i + 1]?)))
    };
    let light = |i: usize| Some((all[i]? * 10000.0).round().clamp(0.0, u32::MAX as f64) as u32);
    Some(fffmpeg_core::Mastering {
        primaries: [point(2)?, point(4)?, point(0)?],
        white: point(6)?,
        max: light(8)?,
        min: light(9)?,
    })
}

impl MatroskaDemuxer {
    pub fn open(mut input: Input, _opts: &Options) -> Result<MatroskaDemuxer> {
        // ---- EBML header ----
        let first = ebml::read_id(&mut input).map_err(|e| match e {
            Error::Eof => Error::invalid("matroska: empty input"),
            e => e,
        })?;
        if first != id::EBML {
            return Err(Error::invalid("matroska: missing EBML header"));
        }
        let size = ebml::read_size(&mut input)?;
        if size == UNKNOWN_SIZE || size > 1 << 20 {
            return Err(Error::invalid("matroska: bad EBML header size"));
        }
        let head = input.read_vec(size as usize)?;
        let mut doc_type = String::from("matroska");
        for (eid, d) in Elements::new(&head) {
            match eid {
                id::DOC_TYPE => doc_type = get_string(d),
                id::EBML_MAX_ID_LENGTH if get_uint(d) > 4 => {
                    return Err(Error::unsupported("matroska: EBMLMaxIDLength larger than 4"));
                }
                id::EBML_MAX_SIZE_LENGTH if get_uint(d) > 8 => {
                    return Err(Error::unsupported("matroska: EBMLMaxSizeLength larger than 8"));
                }
                id::EBML_READ_VERSION if get_uint(d) > 1 => {
                    return Err(Error::unsupported("matroska: unsupported EBML version"));
                }
                _ => {}
            }
        }
        let mut d = MatroskaDemuxer {
            input,
            streams: Vec::new(),
            tracks: Vec::new(),
            metadata: Metadata::new(),
            chapters: Vec::new(),
            doc_type,
            scale: 1_000_000,
            time_base: Rational::MILLIS,
            duration_ticks: 0.0,
            segment_start: 0,
            first_cluster: None,
            cluster_ts: 0,
            queue: VecDeque::new(),
            done: false,
            have_info: false,
            have_tracks: false,
            parsed: Vec::new(),
            seek_targets: Vec::new(),
            cues_pos: None,
            cues: Vec::new(),
            cues_loaded: false,
            pending_tags: Vec::new(),
            attachments: Vec::new(),
            header_done: false,
            cluster_pos: 0,
            resume: Resume::Now,
        };
        d.read_header()?;
        d.find_start_times();
        d.look_at_pictures();
        Ok(d)
    }

    /// Read ahead (the packets stay queued) until every audio and video stream has shown
    /// its first packet: its timestamp is the stream's start time. A stream that stays
    /// silent that long (subtitles, mostly) starts where the file does, as in ffmpeg.
    fn find_start_times(&mut self) {
        const MAX_PACKETS: usize = 2000;
        const MAX_BYTES: usize = 32 << 20;
        let n = self.streams.len();
        let mut seen = vec![false; n];
        let mut checked = 0usize;
        let mut bytes = 0usize;
        let av = |s: &Stream| {
            matches!(s.params.media_type, MediaType::Audio | MediaType::Video) && !s.disposition.attached_pic
        };
        loop {
            for p in self.queue.iter().skip(checked) {
                bytes += p.data.len();
                let Some(st) = self.streams.get_mut(p.stream_index) else { continue };
                if st.disposition.attached_pic || seen[p.stream_index] {
                    continue;
                }
                if let Some(t) = p.pts.or(p.dts) {
                    seen[p.stream_index] = true;
                    // the priming samples are not heard: the stream starts behind them
                    let skip = match st.params.sample_rate {
                        0 => 0,
                        rate => {
                            let per_sample = Rational::new(1, rate as i64);
                            fffmpeg_core::rescale(st.params.initial_padding as i64, per_sample, st.time_base)
                        }
                    };
                    st.start_time = Some(fffmpeg_core::rescale(t, p.time_base, st.time_base) + skip);
                }
            }
            checked = self.queue.len();
            let waiting = self.streams.iter().enumerate().any(|(i, s)| av(s) && !seen[i]);
            if !waiting || self.done || checked >= MAX_PACKETS || bytes >= MAX_BYTES {
                break;
            }
            if self.step().is_err() {
                break;
            }
        }
        let first = self
            .streams
            .iter()
            .filter(|s| av(s))
            .filter_map(|s| s.start_time.map(|t| fffmpeg_core::rescale(t, s.time_base, Rational::MICROS)))
            .min();
        if let Some(first) = first {
            for s in &mut self.streams {
                if s.start_time.is_none() && !s.disposition.attached_pic && s.params.media_type != MediaType::Attachment
                {
                    s.start_time = Some(fffmpeg_core::rescale(first, Rational::MICROS, s.time_base));
                }
            }
        }
    }

    /// Look at the first pictures (the packets stay queued): for B pictures in MPEG-4
    /// streams, whose header is often wrong about them, and for the sequence header of
    /// MPEG-1 and MPEG-2, where the track has none.
    fn look_at_pictures(&mut self) {
        const PICTURES: usize = 18;
        let is_b = |data: &[u8]| {
            let at = data.windows(4).position(|w| w == [0, 0, 1, 0xb6]);
            at.and_then(|i| data.get(i + 4)).is_some_and(|b| b >> 6 == 2)
        };
        let mut seen = vec![0; self.streams.len()];
        let mut checked = 0;
        while (0..seen.len()).any(|i| {
            let p = &self.streams[i].params;
            match p.codec_id {
                CodecId::Mpeg4 => !p.b_pictures && seen[i] < PICTURES,
                CodecId::Mpeg1Video | CodecId::Mpeg2Video => p.extradata.is_empty() && seen[i] == 0,
                _ => false,
            }
        }) {
            for p in self.queue.iter().skip(checked) {
                let Some(s) = self.streams.get_mut(p.stream_index) else { continue };
                seen[p.stream_index] += 1;
                match s.params.codec_id {
                    CodecId::Mpeg4 => s.params.b_pictures |= is_b(&p.data),
                    CodecId::Mpeg1Video | CodecId::Mpeg2Video if s.params.extradata.is_empty() => {
                        s.params.extradata = sequence_header(&p.data).to_vec();
                    }
                    _ => {}
                }
            }
            checked = self.queue.len();
            if self.done || checked >= 2000 || self.step().is_err() {
                break;
            }
        }
    }

    /// One step of reading: an element is processed, damaged data is skipped, the end is
    /// noted in `done`.
    fn step(&mut self) -> Result<()> {
        let start = self.input.tell();
        match self.advance() {
            Ok(_) => {}
            Err(Error::Eof) => {
                // (at the regular end nothing of a next element was read)
                if self.input.tell() > start {
                    fffmpeg_core::flog::damage("matroska,webm", "File ended prematurely");
                }
                self.done = true;
            }
            Err(Error::InvalidData(_)) => {
                // Damaged data: continue with the next cluster.
                match self.resync() {
                    Ok(true) => {}
                    Ok(false) | Err(Error::Eof) => self.done = true,
                    Err(e) => return Err(e),
                }
            }
            Err(e) => return Err(e),
        }
        Ok(())
    }

    /// The EBML document type (`matroska` or `webm`).
    pub fn doc_type(&self) -> &str {
        &self.doc_type
    }

    fn read_header(&mut self) -> Result<()> {
        // Everything up to the first Cluster.
        let mut in_segment = false;
        loop {
            let pos = self.input.tell();
            let eid = match ebml::read_id(&mut self.input) {
                Ok(i) => i,
                Err(Error::Eof) => {
                    self.done = true;
                    break;
                }
                Err(e) => return Err(e),
            };
            let size = match ebml::read_size(&mut self.input) {
                Ok(s) => s,
                Err(Error::Eof) => {
                    self.done = true;
                    break;
                }
                Err(e) => return Err(e),
            };
            match eid {
                id::SEGMENT => {
                    in_segment = true;
                    self.segment_start = self.input.tell();
                }
                id::CLUSTER => {
                    if !in_segment {
                        return Err(Error::invalid("matroska: Cluster outside of a Segment"));
                    }
                    self.first_cluster = Some(pos);
                    self.cluster_ts = 0;
                    break;
                }
                _ if !in_segment => self.skip_element(size)?,
                _ => match self.level1(eid, size, pos) {
                    Ok(()) => {}
                    Err(Error::Eof) => {
                        self.done = true;
                        break;
                    }
                    Err(e) => return Err(e),
                },
            }
        }
        // Elements behind the clusters, located through the SeekHead.
        if self.input.is_seekable() && !self.seek_targets.is_empty() {
            let resume = self.input.tell();
            let mut guard = 0;
            while let Some((tid, tpos)) = self.seek_targets.pop() {
                guard += 1;
                if guard > 64 {
                    break;
                }
                if self.parsed.contains(&tpos) || self.input.size().is_some_and(|s| tpos >= s) {
                    continue;
                }
                let wanted = match tid {
                    id::INFO => !self.have_info,
                    id::TRACKS => !self.have_tracks,
                    id::TAGS | id::CHAPTERS | id::SEEK_HEAD | id::ATTACHMENTS => true,
                    _ => false,
                };
                if !wanted {
                    continue;
                }
                // A broken index must not make the file unreadable.
                let _ = self.visit(tid, tpos);
            }
            self.input.seek(resume)?;
        }
        if !self.have_tracks || self.streams.is_empty() {
            return Err(Error::invalid("matroska: no tracks found"));
        }
        self.finish_header();
        Ok(())
    }

    /// Parse the level 1 element `expect` located at absolute position `pos`.
    fn visit(&mut self, expect: u32, pos: u64) -> Result<()> {
        self.input.seek(pos)?;
        let eid = ebml::read_id(&mut self.input)?;
        let size = ebml::read_size(&mut self.input)?;
        if eid != expect {
            return Err(Error::invalid("matroska: SeekHead points to a different element"));
        }
        self.level1(eid, size, pos)
    }

    fn finish_header(&mut self) {
        let dur = self.duration_ticks;
        if dur > 0.0 && dur.is_finite() {
            for s in &mut self.streams {
                s.duration = Some(dur.round() as i64);
            }
        }
        let ms = if dur.is_finite() { dur.max(0.0) * self.scale as f64 / 1e6 } else { 0.0 };
        for s in self.streams.iter_mut().filter(|s| s.params.codec_id == CodecId::Tta) {
            let p = &mut s.params;
            let bits = if p.bits_per_sample != 0 { p.bits_per_sample as u16 } else { 16 };
            let samples = (ms * p.sample_rate as f64 / 1000.0) as u32;
            p.extradata = codec::tta_header(p.channels, bits, p.sample_rate, samples);
        }
        self.apply_tags();
        self.fix_chapter_ends();
        self.add_attachment_streams();
        self.header_done = true;
    }

    /// `Attachments`: the files are collected and become streams once the tracks are known.
    fn parse_attachments(&mut self, data: &[u8]) {
        for (eid, file) in Elements::new(data) {
            if eid != id::ATTACHED_FILE || self.attachments.len() >= 4096 {
                continue;
            }
            let mut a = Attachment::default();
            for (fid, d) in Elements::new(file) {
                match fid {
                    id::FILE_NAME => a.name = get_string(d),
                    id::FILE_MIME_TYPE => a.mime = get_string(d),
                    id::FILE_DESCRIPTION => a.description = get_string(d),
                    id::FILE_DATA => a.data = d.to_vec(),
                    _ => {}
                }
            }
            // ffmpeg ignores a file without a name, a type or data
            if !a.name.is_empty() && !a.mime.is_empty() && !a.data.is_empty() {
                self.attachments.push(a);
            }
        }
    }

    /// Attached files as streams, behind the tracks (as ffmpeg numbers them): a picture
    /// becomes a video stream with the `attached_pic` disposition and one packet, any
    /// other file an attachment stream whose extradata is the file.
    fn add_attachment_streams(&mut self) {
        for a in std::mem::take(&mut self.attachments) {
            let index = self.streams.len();
            let picture = match a.mime.as_str() {
                "image/png" => Some(CodecId::Png),
                "image/jpeg" | "image/jpg" => Some(CodecId::Mjpeg),
                "image/gif" => Some(CodecId::Gif),
                "image/bmp" | "image/x-ms-bmp" => Some(CodecId::Bmp),
                _ => None,
            };
            let mut st;
            if let Some(codec) = picture {
                let mut par = CodecParameters::new(codec);
                par.media_type = MediaType::Video;
                (par.width, par.height) = picture_size(codec, &a.data).unwrap_or((0, 0));
                st = Stream::new(index, par, Rational::new(1, 90_000));
                st.disposition.attached_pic = true;
                let mut p = Packet::new(index, a.data);
                p.pts = Some(0);
                p.dts = Some(0);
                p.time_base = st.time_base;
                p.key = true;
                self.queue.push_back(p);
            } else {
                let codec = match a.mime.as_str() {
                    "application/x-truetype-font"
                    | "application/x-font-ttf"
                    | "application/x-font"
                    | "font/ttf"
                    | "font/sfnt"
                    | "font/collection" => CodecId::Ttf,
                    "application/vnd.ms-opentype" | "application/x-font-opentype" | "font/otf" => CodecId::Otf,
                    "binary" | "application/octet-stream" => CodecId::BinData,
                    _ => CodecId::Unknown,
                };
                let mut par = CodecParameters::new(codec);
                par.media_type = MediaType::Attachment;
                par.extradata = a.data;
                st = Stream::new(index, par, Rational::new(1, 90_000));
            }
            st.metadata.set("filename", a.name);
            st.metadata.set("mimetype", a.mime);
            if !a.description.is_empty() {
                st.metadata.set("title", a.description);
            }
            self.streams.push(st);
        }
    }

    fn fix_chapter_ends(&mut self) {
        let total_us = (self.duration_ticks * self.scale as f64 / 1000.0).round() as i64;
        let n = self.chapters.len();
        for i in 0..n {
            if self.chapters[i].end_us < self.chapters[i].start_us {
                let next = if i + 1 < n { self.chapters[i + 1].start_us } else { total_us };
                self.chapters[i].end_us = next.max(self.chapters[i].start_us);
            }
        }
    }

    fn skip_element(&mut self, size: u64) -> Result<()> {
        if size == UNKNOWN_SIZE {
            return Err(Error::invalid("matroska: unknown-size element that cannot be skipped"));
        }
        if let Some(rem) = self.input.remaining() {
            if self.input.is_seekable() && size > rem {
                return Err(Error::Eof);
            }
        }
        self.input.skip(size)
    }

    fn read_master(&mut self, size: u64) -> Result<Vec<u8>> {
        if size == UNKNOWN_SIZE {
            return Err(Error::invalid("matroska: unknown-size metadata element"));
        }
        if size > MAX_MASTER {
            return Err(Error::invalid("matroska: metadata element too large"));
        }
        self.input.read_vec(size as usize)
    }

    /// Handle one level 1 element whose id and size were just read.
    fn level1(&mut self, eid: u32, size: u64, pos: u64) -> Result<()> {
        let known =
            matches!(eid, id::SEEK_HEAD | id::INFO | id::TRACKS | id::CUES | id::CHAPTERS | id::TAGS | id::ATTACHMENTS);
        if !known || self.parsed.contains(&pos) {
            return self.skip_element(size);
        }
        let skip = match eid {
            id::INFO => self.have_info,
            id::TRACKS => self.have_tracks,
            id::CUES => self.cues_loaded,
            _ => false,
        };
        if skip {
            return self.skip_element(size);
        }
        let data = self.read_master(size)?;
        self.parsed.push(pos);
        match eid {
            id::SEEK_HEAD => self.parse_seek_head(&data),
            id::INFO => self.parse_info(&data),
            id::TRACKS => self.parse_tracks(&data),
            id::CUES => self.parse_cues(&data),
            id::CHAPTERS => self.parse_chapters(&data),
            id::ATTACHMENTS => self.parse_attachments(&data),
            id::TAGS => {
                self.parse_tags(&data);
                if self.have_tracks && !self.streams.is_empty() {
                    self.apply_tags();
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn parse_seek_head(&mut self, data: &[u8]) {
        for (eid, seek) in Elements::new(data) {
            if eid != id::SEEK {
                continue;
            }
            let mut target = 0u32;
            let mut pos = None;
            for (sid, d) in Elements::new(seek) {
                match sid {
                    id::SEEK_ID if d.len() <= 4 => target = get_uint(d) as u32,
                    id::SEEK_POSITION => pos = Some(get_uint(d)),
                    _ => {}
                }
            }
            let Some(abs) = pos.and_then(|p| p.checked_add(self.segment_start)) else { continue };
            match target {
                id::CUES => self.cues_pos = Some(abs),
                id::INFO | id::TRACKS | id::TAGS | id::CHAPTERS | id::SEEK_HEAD | id::ATTACHMENTS
                    if self.seek_targets.len() < 64 =>
                {
                    self.seek_targets.push((target, abs));
                }
                _ => {}
            }
        }
    }

    fn parse_info(&mut self, data: &[u8]) {
        self.have_info = true;
        for (eid, d) in Elements::new(data) {
            match eid {
                id::TIMESTAMP_SCALE => {
                    let s = get_uint(d);
                    if s > 0 && s <= 1_000_000_000_000 {
                        self.scale = s;
                        self.time_base = Rational::new(s as i64, 1_000_000_000).reduced();
                    }
                }
                id::DURATION => self.duration_ticks = get_float(d),
                id::TITLE => self.metadata.set("title", get_string(d)),
                id::MUXING_APP => self.metadata.set("encoder", get_string(d)),
                id::DATE_UTC if d.len() == 8 => {
                    self.metadata.set("creation_time", codec::date_utc_to_string(ebml::get_sint(d)));
                }
                _ => {}
            }
        }
        // Tracks parsed before Info (unusual) carry the default time base.
        for s in &mut self.streams {
            s.time_base = self.time_base;
        }
    }

    fn parse_tracks(&mut self, data: &[u8]) {
        self.have_tracks = true;
        for (eid, entry) in Elements::new(data) {
            if eid == id::TRACK_ENTRY {
                self.parse_track(entry);
            }
        }
    }

    fn parse_track(&mut self, data: &[u8]) {
        let mut number = 0u64;
        let mut uid = 0u64;
        let mut ttype = 0u64;
        let mut codec_id = String::new();
        let mut alpha_mode = 0;
        let mut private: Vec<u8> = Vec::new();
        let mut default_duration = 0u64;
        let mut name = String::new();
        let mut language = String::from("eng");
        let mut language_bcp47 = String::new();
        let mut flag_default = true;
        let mut flag_forced = false;
        let mut flags = fffmpeg_core::Disposition::default();
        let mut codec_delay = 0u64;
        let (mut pw, mut ph, mut dw, mut dh, mut dunit) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut interlaced, mut fields) = (false, 0u64);
        let (mut roll, mut yaw) = (0.0f64, 0.0f64);
        let mut color = ColorInfo::UNSPECIFIED;
        let mut hdr = fffmpeg_core::Hdr::default();
        let mut raw_fourcc: Vec<u8> = Vec::new();
        let (mut sf, mut osf, mut channels, mut bits) = (8000.0f64, 0.0f64, 1u64, 0u64);
        let mut encodings: Vec<(u64, u64, Option<Encoding>)> = Vec::new(); // (order, scope, decoder)

        for (eid, d) in Elements::new(data) {
            match eid {
                id::TRACK_NUMBER => number = get_uint(d),
                id::TRACK_UID => uid = get_uint(d),
                id::TRACK_TYPE => ttype = get_uint(d),
                id::CODEC_ID => codec_id = get_string(d),
                id::CODEC_PRIVATE => private = d.to_vec(),
                id::DEFAULT_DURATION => default_duration = get_uint(d),
                id::NAME => name = get_string(d),
                id::LANGUAGE => language = get_string(d),
                id::LANGUAGE_BCP47 => language_bcp47 = get_string(d),
                id::FLAG_DEFAULT => flag_default = get_uint(d) != 0,
                id::FLAG_FORCED => flag_forced = get_uint(d) != 0,
                id::FLAG_HEARING_IMPAIRED => _ = flags.set("hearing_impaired", get_uint(d) != 0),
                id::FLAG_VISUAL_IMPAIRED => _ = flags.set("visual_impaired", get_uint(d) != 0),
                id::FLAG_TEXT_DESCRIPTIONS => _ = flags.set("descriptions", get_uint(d) != 0),
                id::FLAG_COMMENTARY => _ = flags.set("comment", get_uint(d) != 0),
                id::FLAG_ORIGINAL => _ = flags.set(if get_uint(d) != 0 { "original" } else { "dub" }, true),
                id::CODEC_DELAY => codec_delay = get_uint(d),
                id::BLOCK_ADDITION_MAPPING => {
                    let of = |id: u32| Elements::new(d).find(|e| e.0 == id).map(|e| e.1);
                    let kind = of(id::BLOCK_ADD_ID_TYPE).map_or(0, get_uint) as u32;
                    if [*b"dvcC", *b"dvvC", *b"dvwC"].map(u32::from_be_bytes).contains(&kind) {
                        let record = of(id::BLOCK_ADD_ID_EXTRA_DATA).and_then(|b| b.get(..5));
                        hdr.dovi = record.and_then(|b| b.try_into().ok());
                    }
                }
                id::VIDEO => {
                    for (vid, v) in Elements::new(d) {
                        match vid {
                            id::PIXEL_WIDTH => pw = get_uint(v),
                            id::PIXEL_HEIGHT => ph = get_uint(v),
                            id::FLAG_INTERLACED => interlaced = get_uint(v) == 1,
                            id::FIELD_ORDER => fields = get_uint(v),
                            id::DISPLAY_WIDTH => dw = get_uint(v),
                            id::DISPLAY_HEIGHT => dh = get_uint(v),
                            id::DISPLAY_UNIT => dunit = get_uint(v),
                            id::PROJECTION => {
                                for (pid, p) in Elements::new(v) {
                                    match pid {
                                        id::PROJECTION_POSE_ROLL => roll = get_float(p),
                                        id::PROJECTION_POSE_YAW => yaw = get_float(p),
                                        _ => {}
                                    }
                                }
                            }
                            id::ALPHA_MODE => alpha_mode = get_uint(v),
                            id::UNCOMPRESSED_FOURCC => raw_fourcc = v.to_vec(),
                            id::COLOUR => {
                                for (cid, c) in Elements::new(v) {
                                    let val = get_uint(c);
                                    match cid {
                                        id::MATRIX_COEFFICIENTS => {
                                            color.matrix = match val {
                                                1 => ColorMatrix::Bt709,
                                                5 => ColorMatrix::Bt601,
                                                6 => ColorMatrix::Smpte170m,
                                                9 | 10 => ColorMatrix::Bt2020,
                                                _ => ColorMatrix::Unspecified,
                                            }
                                        }
                                        id::RANGE => {
                                            color.range = match val {
                                                1 => ColorRange::Limited,
                                                2 => ColorRange::Full,
                                                _ => ColorRange::Unspecified,
                                            }
                                        }
                                        id::TRANSFER_CHARACTERISTICS if val < 256 => color.transfer = val as u8,
                                        id::PRIMARIES if val < 256 => color.primaries = val as u8,
                                        id::MAX_CLL => hdr.light.get_or_insert((0, 0)).0 = val.min(0xffff) as u16,
                                        id::MAX_FALL => hdr.light.get_or_insert((0, 0)).1 = val.min(0xffff) as u16,
                                        id::MASTERING_METADATA => hdr.mastering = mastering(c),
                                        _ => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                id::AUDIO => {
                    for (aid, a) in Elements::new(d) {
                        match aid {
                            id::SAMPLING_FREQUENCY => sf = get_float(a),
                            id::OUTPUT_SAMPLING_FREQUENCY => osf = get_float(a),
                            id::CHANNELS => channels = get_uint(a),
                            id::BIT_DEPTH => bits = get_uint(a),
                            _ => {}
                        }
                    }
                }
                id::CONTENT_ENCODINGS => {
                    for (cid, enc) in Elements::new(d) {
                        if cid != id::CONTENT_ENCODING {
                            continue;
                        }
                        let (mut order, mut scope, mut etype) = (0u64, 1u64, 0u64);
                        let mut algo = 0u64;
                        let mut settings: Vec<u8> = Vec::new();
                        for (e, v) in Elements::new(enc) {
                            match e {
                                id::CONTENT_ENCODING_ORDER => order = get_uint(v),
                                id::CONTENT_ENCODING_SCOPE => scope = get_uint(v),
                                id::CONTENT_ENCODING_TYPE => etype = get_uint(v),
                                id::CONTENT_ENCRYPTION => etype = 1,
                                id::CONTENT_COMPRESSION => {
                                    for (c, s) in Elements::new(v) {
                                        match c {
                                            id::CONTENT_COMP_ALGO => algo = get_uint(s),
                                            id::CONTENT_COMP_SETTINGS => settings = s.to_vec(),
                                            _ => {}
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        let dec = match (etype, algo) {
                            (0, 0) => Some(Encoding::Zlib),
                            (0, 3) => Some(Encoding::HeaderStrip(settings)),
                            _ => None, // encryption, bzlib, lzo1x
                        };
                        encodings.push((order, scope, dec));
                    }
                }
                _ => {}
            }
        }
        if number == 0 || self.tracks.iter().any(|t| t.number == number) || self.tracks.len() >= 4096 {
            return;
        }
        // Decoding undoes the encodings in descending order.
        encodings.sort_by_key(|e| std::cmp::Reverse(e.0));
        let mut frame_encodings = Vec::new();
        let mut undecodable = false;
        for (_, scope, dec) in &encodings {
            match dec {
                Some(e) => {
                    if scope & 2 != 0 {
                        match decode_one(e, std::mem::take(&mut private)) {
                            Ok(p) => private = p,
                            Err(_) => undecodable = true,
                        }
                    }
                    if scope & 1 != 0 {
                        frame_encodings.push(e.clone());
                    }
                }
                None => undecodable = true,
            }
        }

        let sample_rate = if sf.is_finite() && sf >= 1.0 { sf.round().min(u32::MAX as f64) as u32 } else { 8000 };
        let out_rate = if osf.is_finite() && osf >= 1.0 { osf.round().min(u32::MAX as f64) as u32 } else { 0 };
        let hint = AudioHint {
            sample_rate,
            out_sample_rate: out_rate,
            channels: channels.min(u16::MAX as u64) as u16,
            bits: bits.min(u32::MAX as u64) as u32,
        };
        let mut r = codec::resolve(&codec_id, &private, &hint, &raw_fourcc);
        if undecodable {
            r.codec = CodecId::Unknown;
            r.form = PayloadForm::Plain;
        }
        let media = match ttype {
            1 => MediaType::Video,
            2 => MediaType::Audio,
            0x11 => MediaType::Subtitle,
            _ => MediaType::Data,
        };
        let mut par = CodecParameters::new(r.codec);
        par.hdr = hdr;
        par.media_type = media;
        par.codec_tag = r.codec_tag;
        par.bit_rate = r.bit_rate;
        let mut track_rate = 0;
        let mut track_channels = 0;
        let mut track_bits = 0;
        match media {
            MediaType::Video => {
                par.width = if pw > 0 { pw.min(1 << 20) as usize } else { r.width };
                par.height = if ph > 0 { ph.min(1 << 20) as usize } else { r.height };
                par.pix_fmt = r.pix_fmt;
                par.color = color;
                par.bits_per_sample = r.bits;
                if interlaced && matches!(fields, 1 | 6 | 9 | 14) {
                    par.field_order = fields as u8;
                }
                if dunit == 0 || dunit == 3 {
                    let (w, h) = (par.width as i64, par.height as i64);
                    if dw > 0 && dh > 0 && w > 0 && h > 0 && dw < 1 << 24 && dh < 1 << 24 {
                        let sar = Rational::new(dw as i64 * h, dh as i64 * w).reduced();
                        if sar.num > 0 && sar.den > 0 {
                            par.sar = sar;
                        }
                    }
                }
                par.frame_rate = frame_rate_from_ns(default_duration);
            }
            MediaType::Audio => {
                par.sample_rate = if r.sample_rate > 0 {
                    r.sample_rate
                } else if out_rate > 0 {
                    out_rate
                } else {
                    sample_rate
                };
                if r.codec == CodecId::Opus {
                    par.sample_rate = 48000;
                }
                par.channels = if r.channels > 0 { r.channels } else { hint.channels };
                let lossless = r.codec.is_pcm()
                    || matches!(r.codec, CodecId::Flac | CodecId::Alac | CodecId::WavPack | CodecId::TrueHd);
                par.bits_per_sample = if r.bits > 0 {
                    r.bits
                } else if lossless {
                    hint.bits
                } else {
                    0
                };
                par.sample_fmt = r.sample_fmt;
                par.block_align = if r.block_align > 0 {
                    r.block_align
                } else if r.codec.is_pcm() {
                    par.channels as u32 * par.bits_per_sample.div_ceil(8)
                } else {
                    0
                };
                if codec_delay > 0 {
                    let pad = (codec_delay as u128 * par.sample_rate as u128 + 500_000_000) / 1_000_000_000;
                    par.initial_padding = pad.min(u32::MAX as u128) as u32;
                }
                track_rate = par.sample_rate;
                track_channels = par.channels;
                track_bits = par.bits_per_sample;
            }
            _ => {}
        }
        par.extradata = std::mem::take(&mut r.extradata);

        let index = self.streams.len();
        let mut st = Stream::new(index, par, self.time_base);
        st.id = number;
        let lang = if language_bcp47.is_empty() { language } else { language_bcp47 };
        if !lang.is_empty() && lang != "und" {
            st.metadata.set("language", lang);
        }
        if !name.is_empty() {
            st.metadata.set("title", name);
        }
        if alpha_mode != 0 {
            st.metadata.set("alpha_mode", alpha_mode.to_string());
        }
        // (a yaw other than half a turn belongs to pictures of a sphere)
        if yaw == 0.0 {
            Orientation::new(-roll, false).store(&mut st.metadata);
        } else if yaw.abs() == 180.0 {
            Orientation::new(roll, true).store(&mut st.metadata);
        }
        st.disposition = flags;
        st.disposition.default = flag_default;
        st.disposition.forced = flag_forced;

        let reorder = media == MediaType::Video
            && matches!(
                r.codec,
                CodecId::H264
                    | CodecId::Hevc
                    | CodecId::Vvc
                    | CodecId::Mpeg4
                    | CodecId::Mpeg2Video
                    | CodecId::Mpeg1Video
                    | CodecId::Vc1
            );
        let scale = self.scale.max(1);
        self.tracks.push(Track {
            number,
            uid,
            codec: r.codec,
            is_audio: media == MediaType::Audio,
            form: r.form,
            ts_is_dts: r.ts_is_dts,
            reorder,
            default_duration_ns: default_duration,
            codec_delay_ticks: (codec_delay.saturating_add(scale / 2) / scale).min(MAX_TICKS) as i64,
            encodings: frame_encodings,
            sample_rate: track_rate,
            channels: track_channels,
            bits: track_bits,
            extra: if matches!(r.codec, CodecId::Aac | CodecId::Alac) {
                st.params.extradata.clone()
            } else {
                Vec::new()
            },
        });
        self.streams.push(st);
    }

    fn parse_cues(&mut self, data: &[u8]) {
        self.cues_loaded = true;
        for (eid, point) in Elements::new(data) {
            if eid != id::CUE_POINT {
                continue;
            }
            let mut time = 0;
            for (pid, d) in Elements::new(point) {
                match pid {
                    id::CUE_TIME => time = get_uint(d),
                    id::CUE_TRACK_POSITIONS => {
                        let mut track = 0;
                        let mut cluster = None;
                        for (tid, t) in Elements::new(d) {
                            match tid {
                                id::CUE_TRACK => track = get_uint(t),
                                id::CUE_CLUSTER_POSITION => cluster = Some(get_uint(t)),
                                _ => {}
                            }
                        }
                        if let Some(cluster) = cluster {
                            self.cues.push(Cue { time, track, cluster });
                        }
                    }
                    _ => {}
                }
            }
        }
        self.cues.sort_by_key(|c| c.time);
    }

    fn parse_chapters(&mut self, data: &[u8]) {
        fn atom(data: &[u8], out: &mut Vec<Chapter>, depth: u32) {
            let mut start = None;
            let mut end = None;
            let mut title = String::new();
            let mut hidden = false;
            let mut nested: Vec<&[u8]> = Vec::new();
            for (eid, d) in Elements::new(data) {
                match eid {
                    id::CHAPTER_TIME_START => start = Some(get_uint(d)),
                    id::CHAPTER_TIME_END => end = Some(get_uint(d)),
                    id::CHAPTER_FLAG_HIDDEN => hidden = get_uint(d) != 0,
                    id::CHAPTER_DISPLAY if title.is_empty() => {
                        if let Some((_, s)) = Elements::new(d).find(|&(i, _)| i == id::CHAP_STRING) {
                            title = get_string(s);
                        }
                    }
                    id::CHAPTER_ATOM => nested.push(d),
                    _ => {}
                }
            }
            if let (Some(s), false) = (start, hidden) {
                if out.len() < 100_000 {
                    let to_us = |ns: u64| (ns / 1000).min(i64::MAX as u64) as i64;
                    out.push(Chapter { start_us: to_us(s), end_us: end.map_or(-1, to_us), title });
                }
            }
            if depth < 8 {
                for n in nested {
                    atom(n, out, depth + 1);
                }
            }
        }
        if !self.chapters.is_empty() {
            return;
        }
        let mut out = Vec::new();
        for (eid, edition) in Elements::new(data) {
            if eid != id::EDITION_ENTRY {
                continue;
            }
            for (aid, a) in Elements::new(edition) {
                if aid == id::CHAPTER_ATOM {
                    atom(a, &mut out, 0);
                }
            }
        }
        out.sort_by_key(|c| c.start_us);
        self.chapters = out;
        if self.header_done {
            self.fix_chapter_ends();
        }
    }

    fn parse_tags(&mut self, data: &[u8]) {
        fn simple(data: &[u8], prefix: &str, out: &mut Vec<(String, String)>, depth: u32) {
            let mut name = String::new();
            let mut value = None;
            let mut nested: Vec<&[u8]> = Vec::new();
            for (eid, d) in Elements::new(data) {
                match eid {
                    id::TAG_NAME => name = get_string(d),
                    id::TAG_STRING => value = Some(get_string(d)),
                    id::SIMPLE_TAG => nested.push(d),
                    _ => {}
                }
            }
            if name.is_empty() {
                return;
            }
            let name = match name.as_str() {
                "LEAD_PERFORMER" => String::from("performer"),
                "PART_NUMBER" => String::from("track"),
                // a mere tag: lower case `rotate` is how the streams carry a display matrix
                n if n.eq_ignore_ascii_case("rotate") => String::from("ROTATE"),
                _ => name,
            };
            let key = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
            if let Some(v) = value {
                if out.len() < 10_000 {
                    out.push((key.clone(), v));
                }
            }
            if depth < 8 {
                for n in nested {
                    simple(n, &key, out, depth + 1);
                }
            }
        }
        for (eid, tag) in Elements::new(data) {
            if eid != id::TAG || self.pending_tags.len() >= 10_000 {
                continue;
            }
            let mut set = TagSet { track_uids: Vec::new(), other_target: false, tags: Vec::new() };
            for (tid, d) in Elements::new(tag) {
                match tid {
                    id::TARGETS => {
                        for (t, v) in Elements::new(d) {
                            match t {
                                id::TAG_TRACK_UID if get_uint(v) != 0 => set.track_uids.push(get_uint(v)),
                                id::TAG_CHAPTER_UID | id::TAG_EDITION_UID | id::TAG_ATTACHMENT_UID
                                    if get_uint(v) != 0 =>
                                {
                                    set.other_target = true
                                }
                                _ => {}
                            }
                        }
                    }
                    id::SIMPLE_TAG => simple(d, "", &mut set.tags, 0),
                    _ => {}
                }
            }
            if !set.tags.is_empty() {
                self.pending_tags.push(set);
            }
        }
    }

    fn apply_tags(&mut self) {
        for set in std::mem::take(&mut self.pending_tags) {
            if !set.track_uids.is_empty() {
                for uid in &set.track_uids {
                    if let Some(i) = self.tracks.iter().position(|t| t.uid == *uid) {
                        for (k, v) in &set.tags {
                            self.streams[i].metadata.set_last(k.clone(), v.clone());
                        }
                    }
                }
            } else if !set.other_target {
                for (k, v) in set.tags {
                    self.metadata.set_last(k, v);
                }
            }
        }
    }

    // -----------------------------------------------------------------------------
    // Blocks
    // -----------------------------------------------------------------------------

    fn track_index(&self, number: u64) -> Option<usize> {
        // Track numbers are almost always 1..=n in order.
        let guess = number.wrapping_sub(1) as usize;
        if self.tracks.get(guess).is_some_and(|t| t.number == number) {
            return Some(guess);
        }
        self.tracks.iter().position(|t| t.number == number)
    }

    /// Read a (Simple)Block payload of `size` bytes.
    fn read_block(&mut self, size: u64, pos: u64, simple: bool) -> Result<Option<RawBlock>> {
        let max = if self.input.is_seekable() { MAX_BLOCK } else { MAX_BLOCK_STREAMED };
        if size == UNKNOWN_SIZE || size > max {
            return Err(Error::invalid("matroska: bad block size"));
        }
        if size < 4 {
            self.input.skip(size)?;
            return Ok(None);
        }
        let head = self.input.peek(size.min(11) as usize)?;
        let Some((number, nl)) = ebml::parse_vint(head) else {
            return Err(Error::invalid("matroska: bad block track number"));
        };
        if head.len() < nl + 3 {
            return if (head.len() as u64) < size.min(11) {
                Err(Error::Eof)
            } else {
                Err(Error::invalid("matroska: short block"))
            };
        }
        let rel = i16::from_be_bytes([head[nl], head[nl + 1]]);
        let flags = head[nl + 2];
        let consumed = nl + 3;
        self.input.skip(consumed as u64)?;
        let rest = (size - consumed as u64) as usize;
        let Some(track) = self.track_index(number) else {
            self.skip_element(rest as u64)?;
            return Ok(None);
        };
        let key = simple && flags & 0x80 != 0;
        let lacing = (flags >> 1) & 3;
        let data = self.input.read_vec(rest)?;
        if lacing == 0 {
            return Ok(Some(RawBlock { track, rel, key, first: data, more: Vec::new(), pos, alpha: None }));
        }
        let mut frames = split_laces(&data, lacing)?.into_iter();
        let first = frames.next().unwrap_or_default();
        Ok(Some(RawBlock { track, rel, key, first, more: frames.collect(), pos, alpha: None }))
    }

    fn read_uint(&mut self, size: u64) -> Result<u64> {
        if size > 8 {
            self.skip_element(size)?;
            return Ok(0);
        }
        let mut v = 0u64;
        for _ in 0..size {
            v = (v << 8) | self.input.read_u8()? as u64;
        }
        Ok(v)
    }

    fn read_block_group(&mut self, size: u64) -> Result<()> {
        if size == UNKNOWN_SIZE || size > MAX_BLOCK {
            return Err(Error::invalid("matroska: bad BlockGroup size"));
        }
        let end = self.input.tell() + size;
        let mut block: Option<RawBlock> = None;
        let mut duration = None;
        let mut has_ref = false;
        let mut discard = 0i64;
        let mut alpha = None;
        while self.input.tell() + 2 <= end {
            let eid = ebml::read_id(&mut self.input)?;
            let sz = ebml::read_size(&mut self.input)?;
            if sz == UNKNOWN_SIZE || sz > end - self.input.tell().min(end) {
                return Err(Error::invalid("matroska: BlockGroup child exceeds its parent"));
            }
            match eid {
                id::BLOCK => {
                    if let Some(prev) = block.take() {
                        self.emit(prev, None, true, 0);
                    }
                    let pos = self.input.tell();
                    block = self.read_block(sz, pos, false)?;
                }
                id::BLOCK_DURATION => duration = Some(self.read_uint(sz)?),
                id::DISCARD_PADDING if (1..=8).contains(&sz) => {
                    let mut b = [0u8; 8];
                    self.input.read_exact(&mut b[..sz as usize])?;
                    discard = ebml::get_sint(&b[..sz as usize]);
                }
                id::BLOCK_ADDITIONS => {
                    let mut body = vec![0; sz as usize];
                    self.input.read_exact(&mut body)?;
                    alpha = alpha_of(&body).or(alpha);
                }
                id::REFERENCE_BLOCK => {
                    has_ref = true;
                    self.input.skip(sz)?;
                }
                _ => self.input.skip(sz)?,
            }
        }
        let here = self.input.tell();
        if here < end {
            self.input.skip(end - here)?;
        }
        if let Some(mut b) = block {
            b.alpha = alpha;
            self.emit(b, duration, !has_ref, discard);
        }
        Ok(())
    }

    /// Turn a raw block into packets on the queue.
    /// `discard_ns` is the group's DiscardPadding (trailing samples to drop).
    fn emit(&mut self, mut block: RawBlock, block_duration: Option<u64>, group_key: bool, discard_ns: i64) {
        let t = &self.tracks[block.track];
        let scale = self.scale.max(1);
        let n = 1 + block.more.len();
        let key = block.key || group_key;
        let ts = self.cluster_ts as i64 + block.rel as i64 - t.codec_delay_ticks;
        let to_ticks = |ns: u64| (ns.saturating_add(scale / 2) / scale).min(MAX_TICKS) as i64;
        let fixed_ns = match block_duration {
            Some(d) => d.saturating_mul(scale) / n as u64,
            None => t.default_duration_ns,
        };
        let mut offset_ns = 0u64;
        let mut ts_known = true;
        let frames = std::iter::once(block.first).chain(block.more);
        for (i, frame) in frames.enumerate() {
            let mut data = frame;
            let mut ok = true;
            for e in &t.encodings {
                match decode_one(e, data) {
                    Ok(d) => data = d,
                    Err(_) => {
                        ok = false;
                        data = Vec::new();
                        break;
                    }
                }
            }
            if !ok {
                ts_known = false;
                continue;
            }
            match t.form {
                PayloadForm::Plain => {}
                PayloadForm::ProRes => {
                    if !codec::prores_has_atom(&data) {
                        let mut v = Vec::with_capacity(data.len() + 8);
                        v.extend_from_slice(&((data.len() as u32).wrapping_add(8)).to_be_bytes());
                        v.extend_from_slice(b"icpf");
                        v.extend_from_slice(&data);
                        data = v;
                    }
                }
                PayloadForm::WavPack { version } => match codec::wavpack_from_matroska(&data, version) {
                    Ok(v) => data = v,
                    Err(_) => {
                        ts_known = false;
                        continue;
                    }
                },
                PayloadForm::WebVtt => {
                    let off = codec::webvtt_payload_offset(&data);
                    data.drain(..off);
                }
            }
            let dur_ns = if fixed_ns > 0 {
                fixed_ns
            } else if t.is_audio {
                codec::audio_packet_ns(t.codec, &data, t.sample_rate, t.channels, t.bits, &t.extra)
            } else {
                0
            };
            let stamp = ts_known.then(|| ts + to_ticks(offset_ns));
            let duration = match (block_duration, n) {
                (Some(d), 1) => d.min(MAX_TICKS) as i64,
                (None, 1) if discard_ns > 0 => to_ticks(dur_ns.saturating_sub(discard_ns as u64)),
                _ => to_ticks(dur_ns),
            };
            if dur_ns > 0 {
                offset_ns = offset_ns.saturating_add(dur_ns);
            } else {
                ts_known = false;
            }
            let (pts, dts) = if !t.reorder {
                (stamp, stamp)
            } else if t.ts_is_dts {
                (None, stamp)
            } else {
                (stamp, None)
            };
            self.queue.push_back(Packet {
                stream_index: block.track,
                data,
                pts,
                dts,
                duration,
                time_base: self.time_base,
                key: key || (i > 0 && t.is_audio),
                pos: Some(block.pos),
                // DiscardPadding in samples: exact where the millisecond duration is not.
                discard_padding: if discard_ns > 0 && n == 1 && t.is_audio {
                    let rate = if t.codec == CodecId::Opus { 48_000 } else { t.sample_rate as u64 };
                    ((discard_ns as u128 * rate as u128 + 500_000_000) / 1_000_000_000).min(u32::MAX as u128) as u32
                } else {
                    0
                },
                alpha: block.alpha.take(),
                ..Default::default()
            });
        }
    }

    /// Scan forward for the next Cluster id and stop right in front of it.
    fn resync(&mut self) -> Result<bool> {
        const CLUSTER: [u8; 4] = [0x1F, 0x43, 0xB6, 0x75];
        loop {
            let buf = self.input.peek(64 * 1024)?;
            if buf.len() < 4 {
                return Ok(false);
            }
            if let Some(i) = buf.windows(4).position(|w| w == CLUSTER) {
                self.input.skip(i as u64)?;
                return Ok(true);
            }
            let n = buf.len() - 3;
            self.input.skip(n as u64)?;
        }
    }

    /// Process elements until at least one packet is queued. `Ok(false)` at the end.
    fn advance(&mut self) -> Result<bool> {
        let pos = self.input.tell();
        let eid = ebml::read_id(&mut self.input)?;
        let size = ebml::read_size(&mut self.input)?;
        match eid {
            id::SIMPLE_BLOCK => {
                // ffmpeg reports where the block's data starts
                let pos = self.input.tell();
                if let Some(b) = self.read_block(size, pos, true)? {
                    self.emit(b, None, false, 0);
                }
            }
            id::BLOCK_GROUP => self.read_block_group(size)?,
            id::TIMESTAMP => self.cluster_ts = self.read_uint(size)?.min(MAX_TICKS),
            id::CLUSTER => {
                self.cluster_ts = 0;
                self.cluster_pos = pos;
            }
            id::SEGMENT => {
                // a concatenated / restarted stream
                if self.first_cluster.is_none() {
                    self.segment_start = self.input.tell();
                }
            }
            id::EBML
            | id::VOID
            | id::CRC32
            | id::POSITION
            | id::PREV_SIZE
            | id::ENCRYPTED_BLOCK
            | id::SILENT_TRACKS => self.skip_element(size)?,
            // Attachments are streams: they only count before the first packet is out.
            id::ATTACHMENTS if self.header_done => self.skip_element(size)?,
            id::SEEK_HEAD | id::INFO | id::TRACKS => self.skip_element(size)?,
            id::CUES | id::CHAPTERS | id::TAGS | id::ATTACHMENTS => self.level1(eid, size, pos)?,
            _ => {
                // Unknown element: skip it when it looks sane, otherwise resynchronise.
                let beyond_end = self.input.is_seekable() && self.input.remaining().is_some_and(|r| size > r);
                if size == UNKNOWN_SIZE || beyond_end {
                    return Err(Error::invalid("matroska: implausible unknown element"));
                }
                self.skip_element(size)?;
            }
        }
        Ok(true)
    }

    // -----------------------------------------------------------------------------
    // Seeking
    // -----------------------------------------------------------------------------

    fn load_cues(&mut self) {
        if self.cues_loaded {
            return;
        }
        self.cues_loaded = true;
        if let Some(p) = self.cues_pos {
            self.cues_loaded = false;
            if self.visit(id::CUES, p).is_err() {
                self.cues.clear();
            }
            self.cues_loaded = true;
        }
    }

    /// Find the first cluster starting at or after `from` (and before `limit`):
    /// `(position, timestamp)`.
    fn cluster_after(&mut self, from: u64, limit: u64) -> Option<(u64, u64)> {
        self.input.seek(from).ok()?;
        loop {
            if !self.resync().ok()? {
                return None;
            }
            let pos = self.input.tell();
            if pos >= limit {
                return None;
            }
            // validate: size + a plausible first child
            let head = self.input.peek(32).ok()?.to_vec();
            let ok = (|| {
                let (_, sl) = ebml::parse_vint(head.get(4..)?)?;
                let mut p = 4 + sl;
                // look for the Timestamp within the first few children
                for _ in 0..4 {
                    let (cid, il) = ebml::parse_id(head.get(p..)?)?;
                    let (csz, cl) = ebml::parse_vint(head.get(p + il..)?)?;
                    let body = p + il + cl;
                    match cid {
                        id::TIMESTAMP => {
                            let d = head.get(body..body + (csz as usize).min(8))?;
                            return Some(get_uint(d).min(MAX_TICKS));
                        }
                        id::CRC32 | id::VOID | id::POSITION | id::PREV_SIZE => p = body + csz as usize,
                        id::SIMPLE_BLOCK | id::BLOCK_GROUP => return Some(0),
                        _ => return None,
                    }
                }
                None
            })();
            match ok {
                Some(ts) => return Some((pos, ts)),
                None => {
                    self.input.skip(1).ok()?;
                }
            }
        }
    }

    /// Last cluster whose timestamp is `<= target`, found by bisection.
    fn bisect_cluster(&mut self, target: u64) -> Option<(u64, u64)> {
        let first = self.first_cluster?;
        let end = self.input.size()?;
        let mut best = self.cluster_after(first, end)?;
        if best.1 > target {
            return Some(best);
        }
        let (mut lo, mut hi) = (best.0 + 1, end);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.cluster_after(mid, hi) {
                Some((p, ts)) if ts <= target => {
                    best = (p, ts);
                    lo = p + 1;
                }
                _ => hi = mid,
            }
        }
        Some(best)
    }

    /// Does the cluster at `pos` contain a keyframe of track `number` at or before `target`?
    fn cluster_has_key(&mut self, pos: u64, number: u64, target: u64) -> Result<bool> {
        self.input.seek(pos)?;
        ebml::read_id(&mut self.input)?;
        ebml::read_size(&mut self.input)?;
        let mut cluster_ts = 0i64;
        loop {
            let eid = match ebml::read_id(&mut self.input) {
                Ok(i) => i,
                Err(_) => return Ok(false),
            };
            let size = match ebml::read_size(&mut self.input) {
                Ok(s) if s != UNKNOWN_SIZE => s,
                _ => return Ok(false),
            };
            match eid {
                id::TIMESTAMP => cluster_ts = self.read_uint(size)?.min(MAX_TICKS) as i64,
                id::SIMPLE_BLOCK => {
                    let head = self.input.peek(size.min(11) as usize)?;
                    if let Some((n, nl)) = ebml::parse_vint(head) {
                        if head.len() >= nl + 3 && n == number && head[nl + 2] & 0x80 != 0 {
                            let rel = i16::from_be_bytes([head[nl], head[nl + 1]]) as i64;
                            if cluster_ts + rel <= target as i64 {
                                return Ok(true);
                            }
                        }
                    }
                    self.skip_element(size)?;
                }
                id::BLOCK_GROUP => {
                    let end = self.input.tell() + size;
                    let mut cand = None;
                    let mut has_ref = false;
                    while self.input.tell() + 2 <= end {
                        let cid = ebml::read_id(&mut self.input)?;
                        let csz = ebml::read_size(&mut self.input)?;
                        if csz == UNKNOWN_SIZE || csz > end.saturating_sub(self.input.tell()) {
                            return Ok(false);
                        }
                        match cid {
                            id::BLOCK => {
                                let head = self.input.peek(csz.min(11) as usize)?;
                                if let Some((n, nl)) = ebml::parse_vint(head) {
                                    if head.len() >= nl + 3 && n == number {
                                        cand = Some(i16::from_be_bytes([head[nl], head[nl + 1]]) as i64);
                                    }
                                }
                            }
                            id::REFERENCE_BLOCK => has_ref = true,
                            _ => {}
                        }
                        self.skip_element(csz)?;
                    }
                    if let (Some(rel), false) = (cand, has_ref) {
                        if cluster_ts + rel <= target as i64 {
                            return Ok(true);
                        }
                    }
                }
                id::VOID | id::CRC32 | id::POSITION | id::PREV_SIZE | id::ENCRYPTED_BLOCK | id::SILENT_TRACKS => {
                    self.skip_element(size)?
                }
                _ => return Ok(false), // next level 1 element
            }
        }
    }

    /// The entry of the index a seek to `target` ends at, as (cluster position, time): the
    /// last keyframe of the main stream not behind the target. Behind the last entry the
    /// keyframes are read off the file, as ffmpeg does.
    fn indexed_position(&mut self, target: u64) -> Option<(u64, u64)> {
        self.load_cues();
        let main = self
            .streams
            .iter()
            .position(|s| s.params.media_type == MediaType::Video && !s.disposition.attached_pic)
            .or_else(|| self.streams.iter().position(|s| s.params.media_type == MediaType::Audio))?;
        let number = self.tracks[main].number;
        let mut found = None;
        let mut behind = false;
        for c in self.cues.iter().filter(|c| c.track == number) {
            if c.time > target {
                behind = true;
                break;
            }
            found = Some((c.cluster.checked_add(self.segment_start)?, c.time));
        }
        let (mut pos, mut time) = found?;
        if pos >= self.input.size().unwrap_or(u64::MAX) {
            return None;
        }
        if !behind && time < target {
            self.input.seek(pos).ok()?;
            self.queue.clear();
            self.cluster_ts = 0;
            self.done = false;
            'scan: loop {
                while let Some(p) = self.queue.pop_front() {
                    let Some(t) = p.pts_or_dts().filter(|_| p.stream_index == main && p.key) else { continue };
                    if t > target as i64 {
                        break 'scan;
                    }
                    if t > time as i64 {
                        (pos, time) = (self.cluster_pos, t as u64);
                    }
                }
                if self.done || self.step().is_err() {
                    break;
                }
            }
        }
        Some((pos, time))
    }

    fn seek_position(&mut self, target: u64) -> Option<u64> {
        let video = self
            .streams
            .iter()
            .position(|s| s.params.media_type == MediaType::Video && !s.disposition.attached_pic)
            .map(|i| self.tracks[i].number);
        if video.is_none() {
            // Audio only: every cluster is a valid entry point, and cluster bisection is
            // usually finer than the index.
            if let Some((pos, _)) = self.bisect_cluster(target) {
                return Some(pos);
            }
        }
        self.load_cues();
        if !self.cues.is_empty() {
            let size = self.input.size().unwrap_or(u64::MAX);
            let pick = |cues: &[Cue], track: Option<u64>| -> Option<u64> {
                let mut best = None;
                let mut first = None;
                for c in cues.iter().filter(|c| track.is_none_or(|t| c.track == t)) {
                    if first.is_none() {
                        first = Some(c.cluster);
                    }
                    if c.time <= target {
                        best = Some(c.cluster);
                    } else {
                        break;
                    }
                }
                best.or(first)
            };
            let rel = pick(&self.cues, video).or_else(|| pick(&self.cues, None));
            if let Some(abs) = rel.and_then(|r| r.checked_add(self.segment_start)) {
                if abs < size {
                    return Some(abs);
                }
            }
        }
        // No usable index: bisect over the clusters, then walk back to a keyframe.
        let mut target = target;
        let (mut pos, mut ts) = self.bisect_cluster(target)?;
        if let Some(number) = video {
            let first = self.first_cluster.unwrap_or(pos);
            for _ in 0..256 {
                if pos <= first || self.cluster_has_key(pos, number, target).unwrap_or(false) {
                    break;
                }
                if ts == 0 {
                    pos = first;
                    break;
                }
                target = ts - 1;
                match self.bisect_cluster(target) {
                    Some((p, t)) if p < pos => {
                        pos = p;
                        ts = t;
                    }
                    _ => break,
                }
                // keyframes of earlier clusters are always before the original target
                target = u64::MAX >> 1;
            }
        }
        Some(pos)
    }
}

/// Undo one content encoding.
fn decode_one(e: &Encoding, data: Vec<u8>) -> Result<Vec<u8>> {
    match e {
        Encoding::HeaderStrip(prefix) => {
            if prefix.is_empty() {
                return Ok(data);
            }
            let mut v = Vec::with_capacity(prefix.len() + data.len());
            v.extend_from_slice(prefix);
            v.extend_from_slice(&data);
            Ok(v)
        }
        Encoding::Zlib => miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&data, MAX_INFLATE)
            .map_err(|_| Error::invalid("matroska: corrupt zlib compressed frame")),
    }
}

/// Split a laced block payload (starting at the frame count byte) into frames.
fn split_laces(data: &[u8], lacing: u8) -> Result<Vec<Vec<u8>>> {
    let bad = || Error::invalid("matroska: bad block lacing");
    let count = *data.first().ok_or_else(bad)? as usize + 1;
    let mut pos = 1usize;
    let mut sizes = Vec::with_capacity(count);
    match lacing {
        1 => {
            // Xiph
            for _ in 0..count - 1 {
                let mut s = 0usize;
                loop {
                    let b = *data.get(pos).ok_or_else(bad)?;
                    pos += 1;
                    s += b as usize;
                    if b != 255 {
                        break;
                    }
                }
                sizes.push(s);
            }
        }
        3 => {
            // EBML
            let mut prev = 0i64;
            for i in 0..count - 1 {
                let (v, l) = ebml::parse_vint(data.get(pos..).ok_or_else(bad)?).ok_or_else(bad)?;
                pos += l;
                let s = if i == 0 {
                    v as i64
                } else {
                    let bias = (1i64 << (7 * l - 1)) - 1;
                    prev + (v as i64 - bias)
                };
                if s < 0 {
                    return Err(bad());
                }
                sizes.push(s as usize);
                prev = s;
            }
        }
        _ => {
            // fixed size
            let total = data.len() - pos;
            if !total.is_multiple_of(count) {
                return Err(bad());
            }
            sizes.resize(count - 1, total / count);
        }
    }
    let used: usize = sizes.iter().try_fold(0usize, |a, &s| a.checked_add(s)).ok_or_else(bad)?;
    let total = data.len().checked_sub(pos).ok_or_else(bad)?;
    if used > total {
        return Err(bad());
    }
    sizes.push(total - used);
    let mut out = Vec::with_capacity(count);
    for s in sizes {
        out.push(data[pos..pos + s].to_vec());
        pos += s;
    }
    Ok(out)
}

/// Nominal frame rate from a `DefaultDuration` in nanoseconds.
fn frame_rate_from_ns(ns: u64) -> Rational {
    if ns == 0 || ns > 10_000_000_000 {
        return Rational::ZERO;
    }
    for base in [24i64, 25, 30, 48, 50, 60, 100, 120, 240, 15, 12, 10, 8, 6, 5, 20, 1, 2] {
        for (num, den) in [(base, 1i64), (base * 1000, 1001)] {
            let exact = (1_000_000_000i128 * den as i128 + num as i128 / 2) / num as i128;
            if (exact - ns as i128).abs() <= 1 {
                return Rational::new(num, den);
            }
        }
    }
    let r = Rational::new(1_000_000_000, ns as i64).reduced();
    if r.den <= 1_000_000 {
        r
    } else {
        Rational::from_f64(1e9 / ns as f64, 100_000)
    }
}

impl Demuxer for MatroskaDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }

    fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn duration(&self) -> Option<i64> {
        let d = self.duration_ticks;
        (d > 0.0 && d.is_finite()).then(|| (d * self.scale as f64 / 1000.0).round() as i64)
    }

    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.queue.pop_front() {
                if self.resume != Resume::Now && self.streams[p.stream_index].params.media_type != MediaType::Subtitle {
                    let go = match self.resume {
                        Resume::At(t) => p.pts_or_dts().is_none_or(|v| v >= t),
                        _ if !p.key => false,
                        Resume::AtKey(t) => p.pts_or_dts().is_none_or(|v| v >= t),
                        Resume::WithStream(i) => p.stream_index == i,
                        Resume::Now => true,
                    };
                    if !go {
                        continue;
                    }
                    self.resume = Resume::Now;
                }
                return Ok(p);
            }
            if self.done {
                return Err(Error::Eof);
            }
            self.step()?;
        }
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("matroska: cannot seek in a non-seekable input"));
        }
        let Some(first) = self.first_cluster else {
            return Ok(());
        };
        let scale = self.scale.max(1) as i128;
        let target = ((ts_us.max(0) as i128 * 1000 + scale / 2) / scale).min(i64::MAX as i128) as u64;
        // Frames in front of the first keyframe cannot be decoded after a seek.
        let video = self
            .streams
            .iter()
            .position(|s| s.params.media_type == MediaType::Video && !s.params.codec_id.is_intra_only());
        let by_video = video.map_or(Resume::Now, Resume::WithStream);
        let (pos, resume) = if target == 0 {
            (first, by_video)
        } else if let Some((cluster, time)) = self.indexed_position(target) {
            (cluster, Resume::AtKey(time as i64))
        } else {
            (self.seek_position(target).unwrap_or(first), by_video)
        };
        self.input.seek(pos)?;
        self.queue.clear();
        self.cluster_ts = 0;
        self.done = false;
        self.resume = resume;
        Ok(())
    }

    fn seek_any(&mut self, ts_us: i64) -> Result<()> {
        self.seek(ts_us)?;
        if ts_us > 0 && self.first_cluster.is_some() {
            let scale = self.scale.max(1) as i128;
            let target = ((ts_us as i128 * 1000 + scale / 2) / scale).min(i64::MAX as i128) as i64;
            self.resume = Resume::At(target);
        }
        Ok(())
    }

    fn chapters(&self) -> &[Chapter] {
        &self.chapters
    }
}

/// The sequence header of MPEG-1 or MPEG-2 at the beginning of a picture, with its extensions.
fn sequence_header(data: &[u8]) -> &[u8] {
    if !data.starts_with(&[0, 0, 1, 0xb3]) {
        return &[];
    }
    let next = |from: usize| data[from..].windows(4).position(|w| w[..3] == [0, 0, 1]).map(|i| from + i);
    let mut end = next(4);
    while let Some(i) = end.filter(|i| data[i + 3] == 0xb5) {
        end = next(i + 4);
    }
    end.map_or(&[], |i| &data[..i])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laces() {
        // Xiph: 3 frames of 2, 300, rest
        let mut d = vec![2u8, 2, 255, 45];
        d.extend_from_slice(&[1; 2]);
        d.extend_from_slice(&[2; 300]);
        d.extend_from_slice(&[3; 7]);
        let f = split_laces(&d, 1).unwrap();
        assert_eq!(f.iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 300, 7]);
        // EBML: sizes 800, 500 (delta -300), rest 4
        let mut d = vec![2u8, 0x43, 0x20, 0x5e, 0xd3];
        d.extend_from_slice(&[9; 1304]);
        let f = split_laces(&d, 3).unwrap();
        assert_eq!(f.iter().map(Vec::len).collect::<Vec<_>>(), vec![800, 500, 4]);
        // fixed
        let f = split_laces(&[3, 1, 2, 3, 4, 5, 6, 7, 8], 2).unwrap();
        assert_eq!(f, vec![vec![1, 2], vec![3, 4], vec![5, 6], vec![7, 8]]);
        assert!(split_laces(&[3, 1, 2, 3], 2).is_err());
        assert!(split_laces(&[5, 255, 255], 1).is_err());
        assert!(split_laces(&[1, 0x90, 1, 2], 3).is_err());
        assert!(split_laces(&[], 1).is_err());
    }

    #[test]
    fn frame_rates() {
        assert_eq!(frame_rate_from_ns(41_708_333), Rational::new(24000, 1001));
        assert_eq!(frame_rate_from_ns(33_366_667), Rational::new(30000, 1001));
        assert_eq!(frame_rate_from_ns(40_000_000), Rational::new(25, 1));
        assert_eq!(frame_rate_from_ns(16_666_666), Rational::new(60, 1));
        assert_eq!(frame_rate_from_ns(0), Rational::ZERO);
        let r = frame_rate_from_ns(33_000_000);
        assert_eq!((r.num, r.den), (1000, 33));
    }

    #[test]
    fn probing() {
        let mut b = Vec::new();
        ebml::put_master(&mut b, id::EBML, |m| {
            ebml::put_uint(m, id::EBML_VERSION, 1);
            ebml::put_string(m, id::DOC_TYPE, "webm");
        });
        assert_eq!(probe_doc_type(&b).as_deref(), Some("webm"));
        assert_eq!(probe(&ProbeData { buf: &b, filename: "x" }), 100);
        assert_eq!(probe(&ProbeData { buf: b"RIFF....WAVE", filename: "x.mkv" }), 0);
        assert_eq!(probe(&ProbeData { buf: &b[..4], filename: "x" }), 50);
    }

    #[test]
    fn garbage_is_rejected_without_panic() {
        assert!(MatroskaDemuxer::open(Input::from_memory(Vec::new(), "m"), &Options::new()).is_err());
        assert!(MatroskaDemuxer::open(Input::from_memory(vec![0x1A, 0x45, 0xDF, 0xA3], "m"), &Options::new()).is_err());
        let mut b = Vec::new();
        ebml::put_master(&mut b, id::EBML, |m| ebml::put_string(m, id::DOC_TYPE, "matroska"));
        b.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xff, 0x16, 0x54, 0xAE, 0x6B, 0x88, 1, 2, 3]);
        assert!(MatroskaDemuxer::open(Input::from_memory(b, "m"), &Options::new()).is_err());
    }
}

#[derive(Default)]
struct Attachment {
    name: String,
    mime: String,
    description: String,
    data: Vec<u8>,
}

/// Width and height of an attached PNG, JPEG, GIF or BMP, from its header.
fn picture_size(codec: CodecId, d: &[u8]) -> Option<(usize, usize)> {
    let be16 = |i: usize| d.get(i..i + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize);
    let le16 = |i: usize| d.get(i..i + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize);
    let be32 = |i: usize| d.get(i..i + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let le32 = |i: usize| d.get(i..i + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let ok = |w: usize, h: usize| (w > 0 && h > 0 && w <= 65_535 && h <= 65_535).then_some((w, h));
    match codec {
        CodecId::Png if d.starts_with(b"\x89PNG\r\n\x1a\n") => ok(be32(16)?, be32(20)?),
        CodecId::Gif if d.starts_with(b"GIF8") => ok(le16(6)?, le16(8)?),
        CodecId::Bmp if d.starts_with(b"BM") => ok(le32(18)?, le32(22)?),
        CodecId::Mjpeg if d.starts_with(&[0xff, 0xd8]) => {
            // walk the markers to the frame header
            let mut i = 2;
            while i + 9 <= d.len() {
                if d[i] != 0xff {
                    i += 1;
                    continue;
                }
                let m = d[i + 1];
                if m == 0xff || m == 0 || m == 1 || (0xd0..=0xd8).contains(&m) {
                    i += 2;
                    continue;
                }
                if (0xc0..=0xcf).contains(&m) && !matches!(m, 0xc4 | 0xc8 | 0xcc) {
                    return ok(be16(i + 7)?, be16(i + 5)?);
                }
                let len = be16(i + 2)?;
                if m == 0xda || len < 2 {
                    return None;
                }
                i += 2 + len;
            }
            None
        }
        _ => None,
    }
}
