//! Matroska / WebM muxer.
//!
//! Seekable output: `EBML | Segment { SeekHead, Info, Tracks, Chapters, Tags, Clusters,
//! Cues }` with the SeekHead, the Segment size, the durations and the Cues position
//! patched in the trailer. Non-seekable output ("live" mode): unknown-size Segment and
//! Clusters, written as the packets arrive, no Cues.
use crate::codec::{self, MuxCodec, MuxConv};
use crate::ebml::{self, id};
use fffmpeg_core::h26x;
use fffmpeg_core::{
    rescale, Chapter, CodecId, ColorMatrix, ColorRange, Error, MediaType, Metadata, Muxer, Options, Output, Packet,
    Rational, Result, Stream,
};
use fffmpeg_core::{Orientation, PaddingSource};
use std::borrow::Cow;

const SEEKHEAD_RESERVE: usize = 160;
/// Packets buffered at most while waiting for in-band codec headers.
const MAX_PENDING_PACKETS: usize = 2000;
const MAX_PENDING_BYTES: usize = 64 << 20;
const APP: &str = concat!("FFFmpeg ", env!("CARGO_PKG_VERSION"));

pub fn create_matroska(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(MatroskaMuxer::new(out, opts, false)?))
}

pub fn create_webm(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(MatroskaMuxer::new(out, opts, true)?))
}

struct MuxTrack {
    number: u64,
    uid: u64,
    media: MediaType,
    codec: CodecId,
    desc: MuxCodec,
    /// Added to every timestamp (Matroska block timestamps include the codec delay).
    codec_delay_ticks: i64,
    codec_delay_ns: u64,
    end_ticks: i64,
    next_ticks: i64,
    prev_ticks: Option<i64>,
    /// Fallback duration for packets without one (frame duration or last delta).
    fallback_dur: i64,
    /// Absolute file offset of the DURATION tag string.
    duration_tag_pos: Option<u64>,
    /// In-band header search was abandoned or finished.
    inband_done: bool,
    /// An attachment stream: an `AttachedFile`, not a track.
    attachment: bool,
}

struct CuePoint {
    time: u64,
    track: u64,
    cluster: u64,
    relative: Option<u64>,
    duration: Option<u64>,
}

pub struct MatroskaMuxer {
    out: Output,
    webm: bool,
    live: bool,
    /// Nanoseconds per tick.
    scale: u64,
    tb: Rational,
    cluster_time_limit: Option<i64>,
    cluster_size_limit: usize,
    reserve_index_space: usize,
    streams: Vec<Stream>,
    tracks: Vec<MuxTrack>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    has_video: bool,

    header_written: bool,
    pending: Vec<Packet>,
    pending_bytes: usize,

    segment_size_pos: u64,
    segment_start: u64,
    seekhead_pos: u64,
    info_pos: u64,
    tracks_pos: u64,
    chapters_pos: Option<u64>,
    tags_pos: Option<u64>,
    attachments_pos: Option<u64>,
    duration_pos: u64,
    reserve_pos: Option<u64>,

    cluster: Vec<u8>,
    cluster_open: bool,
    /// The latest audio packet, written when the next packet arrives.
    held_audio: Option<Packet>,
    cluster_ts: i64,
    cluster_pos: u64,
    /// Bytes of the open cluster already written (live mode).
    cluster_bytes: usize,
    cluster_has_video_cue: bool,
    cluster_has_audio_cue: bool,
    cues: Vec<CuePoint>,
    ts_shift: Option<i64>,
    max_end: i64,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn format_duration(ns: u64) -> String {
    let secs = ns / 1_000_000_000;
    format!("{:02}:{:02}:{:02}.{:09}", (secs / 3600).min(99), secs / 60 % 60, secs % 60, ns % 1_000_000_000)
}

fn tag_name(key: &str) -> String {
    // the names the specification has for them
    match key.to_ascii_lowercase().as_str() {
        "performer" => return "LEAD_PERFORMER".into(),
        "track" => return "PART_NUMBER".into(),
        _ => {}
    }
    key.chars().map(|c| if c == ' ' { '_' } else { c.to_ascii_uppercase() }).collect()
}

impl MatroskaMuxer {
    pub fn new(out: Output, opts: &Options, webm: bool) -> Result<MatroskaMuxer> {
        let live = !out.is_seekable() || opts.get_bool("live", false);
        let scale: u64 = opts.get_parsed("timestamp_scale")?.unwrap_or(1_000_000);
        if scale == 0 || scale > 1_000_000_000 {
            return Err(Error::arg("matroska: timestamp_scale must be within 1..=1000000000 ns"));
        }
        let limit_ms: Option<i64> = opts.get_parsed("cluster_time_limit")?;
        let cluster_time_limit = match limit_ms {
            Some(ms) if ms > 0 => Some(((ms as i128 * 1_000_000) / scale as i128).max(1) as i64),
            Some(_) => return Err(Error::arg("matroska: cluster_time_limit must be positive")),
            None => None,
        };
        let cluster_size_limit = match opts.get("cluster_size_limit") {
            Some(v) => fffmpeg_core::options::parse_size(v)
                .filter(|&s| s > 0)
                .ok_or_else(|| Error::arg("matroska: bad cluster_size_limit"))? as usize,
            None => 5 << 20,
        };
        let reserve_index_space = match opts.get("reserve_index_space") {
            Some(v) => fffmpeg_core::options::parse_size(v)
                .ok_or_else(|| Error::arg("matroska: bad reserve_index_space"))? as usize,
            None => 0,
        };
        if reserve_index_space == 1 || reserve_index_space > 1 << 28 {
            return Err(Error::arg("matroska: reserve_index_space must be 0 or within 2..=256M"));
        }
        Ok(MatroskaMuxer {
            out,
            webm,
            live,
            scale,
            tb: Rational::new(scale as i64, 1_000_000_000).reduced(),
            cluster_time_limit,
            cluster_size_limit,
            reserve_index_space,
            streams: Vec::new(),
            tracks: Vec::new(),
            metadata: Metadata::new(),
            chapters: Vec::new(),
            has_video: false,
            header_written: false,
            pending: Vec::new(),
            pending_bytes: 0,
            segment_size_pos: 0,
            segment_start: 0,
            seekhead_pos: 0,
            info_pos: 0,
            tracks_pos: 0,
            chapters_pos: None,
            tags_pos: None,
            attachments_pos: None,
            duration_pos: 0,
            reserve_pos: None,
            cluster: Vec::new(),
            cluster_open: false,
            held_audio: None,
            cluster_ts: 0,
            cluster_pos: 0,
            cluster_bytes: 0,
            cluster_has_video_cue: false,
            cluster_has_audio_cue: false,
            cues: Vec::new(),
            ts_shift: None,
            max_end: 0,
        })
    }

    /// Give the output back (after `write_trailer`), e.g. to fetch an in-memory file.
    pub fn into_output(self) -> Output {
        self.out
    }

    fn ns_to_ticks(&self, ns: u64) -> i64 {
        ((ns + self.scale / 2) / self.scale) as i64
    }

    // -----------------------------------------------------------------------------
    // Header
    // -----------------------------------------------------------------------------

    fn build_track_entry(&self, b: &mut Vec<u8>, i: usize) {
        let st = &self.streams[i];
        let tr = &self.tracks[i];
        let par = &st.params;
        let m = ebml::begin_master(b, id::TRACK_ENTRY);
        ebml::put_uint(b, id::TRACK_NUMBER, tr.number);
        ebml::put_uint(b, id::TRACK_UID, tr.uid);
        let ttype = match tr.media {
            MediaType::Video => 1,
            MediaType::Audio => 2,
            MediaType::Subtitle => 0x11,
            _ => 0x21,
        };
        ebml::put_uint(b, id::TRACK_TYPE, ttype);
        ebml::put_uint(b, id::FLAG_DEFAULT, st.disposition.default as u64);
        if st.disposition.forced {
            ebml::put_uint(b, id::FLAG_FORCED, 1);
        }
        if !self.webm {
            let d = &st.disposition;
            for (name, flag) in [
                ("hearing_impaired", id::FLAG_HEARING_IMPAIRED),
                ("visual_impaired", id::FLAG_VISUAL_IMPAIRED),
                ("comment", id::FLAG_COMMENTARY),
            ] {
                if d.has(name) {
                    ebml::put_uint(b, flag, 1);
                }
            }
            // a dub is what is explicitly not the original
            if d.has("original") != d.has("dub") {
                ebml::put_uint(b, id::FLAG_ORIGINAL, d.has("original") as u64);
            }
        }
        ebml::put_uint(b, id::FLAG_LACING, 0);
        if let Some(title) = st.metadata.get_ci("title").filter(|t| !t.is_empty()) {
            ebml::put_string(b, id::NAME, title);
        }
        let lang = st.metadata.get_ci("language").filter(|l| !l.is_empty()).unwrap_or("und");
        // Language carries ISO 639-2; anything else (BCP 47) goes to LanguageBCP47 with the
        // closest ISO 639-2 code next to it for older readers.
        let is_639_2 = lang.len() == 3 && lang.bytes().all(|c| c.is_ascii_lowercase());
        if is_639_2 {
            ebml::put_string(b, id::LANGUAGE, lang);
        } else {
            ebml::put_string(b, id::LANGUAGE, codec::iso639_2_for_bcp47(lang).unwrap_or("und"));
            if lang.is_ascii() {
                ebml::put_string(b, id::LANGUAGE_BCP47, lang);
            }
        }
        ebml::put_string(b, id::CODEC_ID, tr.desc.codec_id);
        if !tr.desc.private.is_empty() {
            ebml::put_binary(b, id::CODEC_PRIVATE, &tr.desc.private);
        }
        if tr.codec_delay_ns > 0 {
            ebml::put_uint(b, id::CODEC_DELAY, tr.codec_delay_ns);
        }
        if tr.codec == CodecId::Opus {
            ebml::put_uint(b, id::SEEK_PRE_ROLL, 80_000_000);
        }
        match tr.media {
            MediaType::Video => {
                let fr = par.frame_rate;
                if fr.num > 0 && fr.den > 0 {
                    let ns = (1_000_000_000i128 * fr.den as i128 + fr.num as i128 / 2) / fr.num as i128;
                    if ns > 0 && ns < 10_000_000_000 {
                        ebml::put_uint(b, id::DEFAULT_DURATION, ns as u64);
                    }
                }
                let v = ebml::begin_master(b, id::VIDEO);
                ebml::put_uint(b, id::PIXEL_WIDTH, par.width as u64);
                ebml::put_uint(b, id::PIXEL_HEIGHT, par.height as u64);
                if par.field_order != 0 {
                    ebml::put_uint(b, id::FLAG_INTERLACED, 1);
                    ebml::put_uint(b, id::FIELD_ORDER, u64::from(par.field_order));
                } else if known_progressive(par, st.metadata.get_ci("encoder")) {
                    ebml::put_uint(b, id::FLAG_INTERLACED, 2);
                }
                let sar = par.sar;
                // ffmpeg writes no display size when the display width rounds to the coded
                // width (scale=-2:200 of 640x360 has SAR 800:801 and is stored as square).
                let rounds_to_square = sar.den > 0
                    && (par.width as i128 * sar.num as i128 + sar.den as i128 / 2) / sar.den as i128
                        == par.width as i128;
                if sar.num > 0
                    && sar.den > 0
                    && sar.num != sar.den
                    && par.width > 0
                    && par.height > 0
                    && !rounds_to_square
                {
                    // Display size in pixels with the exact ratio: scale both dimensions by the
                    // smallest factor that makes the width integral (320x240 @ 4:3 -> 1280x720).
                    let wn = par.width as i128 * sar.num as i128;
                    let m =
                        sar.den as i128 / fffmpeg_core::rational::gcd((wn % sar.den as i128) as i64, sar.den) as i128;
                    if (1..=8).contains(&m) {
                        ebml::put_uint(
                            b,
                            id::DISPLAY_WIDTH,
                            (wn * m / sar.den as i128).clamp(1, u32::MAX as i128) as u64,
                        );
                        ebml::put_uint(b, id::DISPLAY_HEIGHT, par.height as u64 * m as u64);
                    } else if self.webm {
                        let dw = (wn + sar.den as i128 / 2) / sar.den as i128;
                        ebml::put_uint(b, id::DISPLAY_WIDTH, dw.clamp(1, u32::MAX as i128) as u64);
                        ebml::put_uint(b, id::DISPLAY_HEIGHT, par.height as u64);
                    } else {
                        // store the exact display aspect ratio instead
                        let dar = Rational::new(
                            (par.width as i64).saturating_mul(sar.num),
                            (par.height as i64).saturating_mul(sar.den),
                        )
                        .reduced();
                        ebml::put_uint(b, id::DISPLAY_WIDTH, dar.num.max(1) as u64);
                        ebml::put_uint(b, id::DISPLAY_HEIGHT, dar.den.max(1) as u64);
                        ebml::put_uint(b, id::DISPLAY_UNIT, 3);
                    }
                } else if !self.webm && (sar.num <= 0 || sar.den <= 0) {
                    // unknown, which is not the same as square
                    ebml::put_uint(b, id::DISPLAY_UNIT, 4);
                }
                // (other codecs have the transparency in their own pictures)
                let beside = matches!(tr.codec, CodecId::Vp8 | CodecId::Vp9)
                    && par.pix_fmt.is_some_and(|f| f.name() == "yuva420p");
                if beside || st.metadata.get_ci("alpha_mode") == Some("1") {
                    ebml::put_uint(b, id::ALPHA_MODE, 1);
                }
                // The rotation of the picture is counter-clockwise in -180..=180 here; a mirrored
                // one is seen from behind, where the direction is the other one.
                let turn = Orientation::of(&st.metadata);
                if !turn.is_upright() {
                    let roll = if turn.mirrored { turn.degrees } else { (360.0 - turn.degrees) % 360.0 };
                    let p = ebml::begin_master(b, id::PROJECTION);
                    if turn.mirrored {
                        ebml::put_float(b, id::PROJECTION_POSE_YAW, 180.0);
                    }
                    if roll != 0.0 {
                        ebml::put_float(b, id::PROJECTION_POSE_ROLL, if roll > 180.0 { roll - 360.0 } else { roll });
                    }
                    ebml::end_master(b, p);
                }
                if let Some(f) = tr.desc.uncompressed_fourcc {
                    ebml::put_binary(b, id::UNCOMPRESSED_FOURCC, &f);
                }
                let (c, hdr) = (par.color, par.hdr);
                let matrix = match c.matrix {
                    ColorMatrix::Bt709 => 1,
                    ColorMatrix::Bt601 => 5,
                    ColorMatrix::Smpte170m => 6,
                    ColorMatrix::Bt2020 => 9,
                    // (`gbr`)
                    ColorMatrix::Unspecified if par.pix_fmt.is_some_and(|f| f.is_rgb()) => 0,
                    ColorMatrix::Unspecified => 2,
                };
                let range = match c.range {
                    ColorRange::Limited => 1,
                    ColorRange::Full => 2,
                    ColorRange::Unspecified => 0,
                };
                if matrix != 2
                    || range != 0
                    || c.transfer != 2
                    || c.primaries != 2
                    || hdr.light.is_some()
                    || hdr.mastering.is_some()
                {
                    let cm = ebml::begin_master(b, id::COLOUR);
                    if matrix != 2 {
                        ebml::put_uint(b, id::MATRIX_COEFFICIENTS, matrix);
                    }
                    if range != 0 {
                        ebml::put_uint(b, id::RANGE, range);
                    }
                    if c.transfer != 2 {
                        ebml::put_uint(b, id::TRANSFER_CHARACTERISTICS, c.transfer as u64);
                    }
                    if c.primaries != 2 {
                        ebml::put_uint(b, id::PRIMARIES, c.primaries as u64);
                    }
                    if let Some((most, mean)) = hdr.light {
                        ebml::put_uint(b, id::MAX_CLL, most as u64);
                        ebml::put_uint(b, id::MAX_FALL, mean as u64);
                    }
                    if let Some(m) = hdr.mastering {
                        let [green, blue, red] = m.primaries;
                        let points = [red, green, blue, m.white];
                        let values = points
                            .iter()
                            .flat_map(|p| [p.0 as f64 / 50000.0, p.1 as f64 / 50000.0])
                            .chain([m.max as f64 / 10000.0, m.min as f64 / 10000.0]);
                        ebml::put_master(b, id::MASTERING_METADATA, |b| {
                            for (id, v) in id::MASTERING.into_iter().zip(values) {
                                ebml::put_float(b, id, v);
                            }
                        });
                    }
                    ebml::end_master(b, cm);
                }
                ebml::end_master(b, v);
                if let Some(d) = hdr.dovi.filter(|_| !self.webm) {
                    let kind = match d[2] >> 1 {
                        0..=7 => *b"dvcC",
                        8..=10 => *b"dvvC",
                        _ => *b"dvwC",
                    };
                    let mut record = d.to_vec();
                    record.resize(24, 0);
                    ebml::put_master(b, id::BLOCK_ADDITION_MAPPING, |b| {
                        ebml::put_string(b, id::BLOCK_ADD_ID_NAME, "Dolby Vision configuration");
                        ebml::put_uint(b, id::BLOCK_ADD_ID_TYPE, u32::from_be_bytes(kind) as u64);
                        ebml::put_binary(b, id::BLOCK_ADD_ID_EXTRA_DATA, &record);
                    });
                }
            }
            MediaType::Audio => {
                let a = ebml::begin_master(b, id::AUDIO);
                let rate = if par.sample_rate > 0 { par.sample_rate } else { 48000 };
                ebml::put_float(b, id::SAMPLING_FREQUENCY, rate as f64);
                ebml::put_uint(b, id::CHANNELS, par.channels.max(1) as u64);
                let bits = if tr.desc.bit_depth > 0 {
                    tr.desc.bit_depth
                } else if matches!(tr.codec, CodecId::Flac | CodecId::Alac | CodecId::TrueHd | CodecId::WavPack) {
                    par.bits_per_sample
                } else {
                    0
                };
                if bits > 0 {
                    ebml::put_uint(b, id::BIT_DEPTH, bits as u64);
                }
                ebml::end_master(b, a);
            }
            _ => {}
        }
        ebml::end_master(b, m);
    }

    fn build_tags(&mut self, b: &mut Vec<u8>, base: u64) -> bool {
        let mut body = Vec::new();
        let simple = |body: &mut Vec<u8>, k: &str, v: &str| {
            ebml::put_master(body, id::SIMPLE_TAG, |s| {
                ebml::put_string(s, id::TAG_NAME, &tag_name(k));
                ebml::put_string(s, id::TAG_STRING, v);
            });
        };
        // container level
        let skip_global = ["title", "creation_time", "duration", "encoding_tool"];
        let global: Vec<(&str, &str)> = self
            .metadata
            .iter()
            .filter(|(k, v)| !v.is_empty() && !k.is_empty() && !skip_global.iter().any(|s| k.eq_ignore_ascii_case(s)))
            .collect();
        if !global.is_empty() {
            let t = ebml::begin_master(&mut body, id::TAG);
            ebml::put_master(&mut body, id::TARGETS, |x| ebml::put_uint(x, id::TARGET_TYPE_VALUE, 50));
            for (k, v) in global {
                simple(&mut body, k, v);
            }
            ebml::end_master(&mut body, t);
        }
        // per track
        let skip_track = ["title", "language", "duration"];
        let mut duration_offsets: Vec<(usize, usize)> = Vec::new();
        for (i, st) in self.streams.iter().enumerate() {
            if self.tracks[i].attachment {
                continue;
            }
            let tags: Vec<(&str, &str)> = st
                .metadata
                .iter()
                .filter(|(k, v)| {
                    *k != "rotate"
                        && !v.is_empty()
                        && !k.is_empty()
                        && !skip_track.iter().any(|s| k.eq_ignore_ascii_case(s))
                })
                .collect();
            if tags.is_empty() && self.live {
                continue;
            }
            let t = ebml::begin_master(&mut body, id::TAG);
            ebml::put_master(&mut body, id::TARGETS, |x| {
                ebml::put_uint(x, id::TARGET_TYPE_VALUE, 50);
                ebml::put_uint(x, id::TAG_TRACK_UID, self.tracks[i].uid);
            });
            for (k, v) in tags {
                simple(&mut body, k, v);
            }
            if !self.live {
                // SimpleTag { TagName "DURATION", TagString <18 chars, patched in the trailer> }
                let placeholder = format_duration(0);
                let s = ebml::begin_master(&mut body, id::SIMPLE_TAG);
                ebml::put_string(&mut body, id::TAG_NAME, "DURATION");
                ebml::put_string(&mut body, id::TAG_STRING, &placeholder);
                duration_offsets.push((i, body.len() - placeholder.len()));
                ebml::end_master(&mut body, s);
            }
            ebml::end_master(&mut body, t);
        }
        if body.is_empty() {
            return false;
        }
        ebml::put_id(b, id::TAGS);
        ebml::put_size(b, body.len() as u64);
        let body_start = base + b.len() as u64;
        b.extend_from_slice(&body);
        for (i, off) in duration_offsets {
            self.tracks[i].duration_tag_pos = Some(body_start + off as u64);
        }
        true
    }

    fn emit_header(&mut self) -> Result<()> {
        let base = self.out.tell();
        let mut b: Vec<u8> = Vec::with_capacity(4096);
        ebml::put_master(&mut b, id::EBML, |h| {
            ebml::put_uint(h, id::EBML_VERSION, 1);
            ebml::put_uint(h, id::EBML_READ_VERSION, 1);
            ebml::put_uint(h, id::EBML_MAX_ID_LENGTH, 4);
            ebml::put_uint(h, id::EBML_MAX_SIZE_LENGTH, 8);
            ebml::put_string(h, id::DOC_TYPE, if self.webm { "webm" } else { "matroska" });
            ebml::put_uint(h, id::DOC_TYPE_VERSION, 4);
            ebml::put_uint(h, id::DOC_TYPE_READ_VERSION, 2);
        });
        ebml::put_id(&mut b, id::SEGMENT);
        self.segment_size_pos = base + b.len() as u64;
        ebml::put_unknown_size(&mut b);
        self.segment_start = base + b.len() as u64;
        if !self.live {
            self.seekhead_pos = base + b.len() as u64;
            ebml::put_void(&mut b, SEEKHEAD_RESERVE);
        }
        // ---- Info ----
        self.info_pos = base + b.len() as u64;
        let m = ebml::begin_master(&mut b, id::INFO);
        ebml::put_uint(&mut b, id::TIMESTAMP_SCALE, self.scale);
        if let Some(title) = self.metadata.get_ci("title").filter(|t| !t.is_empty()) {
            ebml::put_string(&mut b, id::TITLE, title);
        }
        ebml::put_string(&mut b, id::MUXING_APP, APP);
        ebml::put_string(&mut b, id::WRITING_APP, APP);
        if let Some(date) = self.metadata.get_ci("creation_time").and_then(codec::parse_date_utc) {
            ebml::put_id(&mut b, id::DATE_UTC);
            ebml::put_size(&mut b, 8);
            b.extend_from_slice(&date.to_be_bytes());
        }
        if !self.live {
            ebml::put_float(&mut b, id::DURATION, 0.0);
            self.duration_pos = base + b.len() as u64 - 8;
        }
        ebml::end_master(&mut b, m);
        // ---- Tracks ----
        self.tracks_pos = base + b.len() as u64;
        let m = ebml::begin_master(&mut b, id::TRACKS);
        for i in 0..self.tracks.len() {
            if !self.tracks[i].attachment {
                self.build_track_entry(&mut b, i);
            }
        }
        ebml::end_master(&mut b, m);
        // ---- Chapters ----
        if !self.chapters.is_empty() {
            self.chapters_pos = Some(base + b.len() as u64);
            let m = ebml::begin_master(&mut b, id::CHAPTERS);
            let e = ebml::begin_master(&mut b, id::EDITION_ENTRY);
            ebml::put_uint(&mut b, id::EDITION_FLAG_DEFAULT, 1);
            for (i, ch) in self.chapters.iter().enumerate() {
                let a = ebml::begin_master(&mut b, id::CHAPTER_ATOM);
                ebml::put_uint(&mut b, id::CHAPTER_UID, i as u64 + 1);
                ebml::put_uint(&mut b, id::CHAPTER_TIME_START, (ch.start_us.max(0) as u64).saturating_mul(1000));
                if ch.end_us >= ch.start_us {
                    ebml::put_uint(&mut b, id::CHAPTER_TIME_END, (ch.end_us.max(0) as u64).saturating_mul(1000));
                }
                if !ch.title.is_empty() {
                    ebml::put_master(&mut b, id::CHAPTER_DISPLAY, |d| {
                        ebml::put_string(d, id::CHAP_STRING, &ch.title);
                        ebml::put_string(d, id::CHAP_LANGUAGE, "und");
                    });
                }
                ebml::end_master(&mut b, a);
            }
            ebml::end_master(&mut b, e);
            ebml::end_master(&mut b, m);
        }
        // ---- Attachments ----
        if self.tracks.iter().any(|t| t.attachment) {
            self.attachments_pos = Some(base + b.len() as u64);
            let m = ebml::begin_master(&mut b, id::ATTACHMENTS);
            for (i, st) in self.streams.iter().enumerate() {
                if !self.tracks[i].attachment {
                    continue;
                }
                let f = ebml::begin_master(&mut b, id::ATTACHED_FILE);
                if let Some(t) = st.metadata.get_ci("title").filter(|t| !t.is_empty()) {
                    ebml::put_string(&mut b, id::FILE_DESCRIPTION, t);
                }
                ebml::put_string(&mut b, id::FILE_NAME, st.metadata.get_ci("filename").unwrap_or(""));
                ebml::put_string(&mut b, id::FILE_MIME_TYPE, attachment_mime(st).unwrap_or(""));
                ebml::put_binary(&mut b, id::FILE_DATA, &st.params.extradata);
                ebml::put_uint(&mut b, id::FILE_UID, self.tracks[i].uid);
                ebml::end_master(&mut b, f);
            }
            ebml::end_master(&mut b, m);
        }
        // ---- Tags ----
        let tags_at = base + b.len() as u64;
        if self.build_tags(&mut b, base) {
            self.tags_pos = Some(tags_at);
        }
        // ---- space for the Cues ----
        if !self.live && self.reserve_index_space >= 2 {
            self.reserve_pos = Some(base + b.len() as u64);
            ebml::put_void(&mut b, self.reserve_index_space);
        }
        self.out.write(&b)?;
        self.header_written = true;
        Ok(())
    }

    // -----------------------------------------------------------------------------
    // Clusters
    // -----------------------------------------------------------------------------

    fn close_cluster(&mut self) -> Result<()> {
        if !self.cluster_open {
            return Ok(());
        }
        self.cluster_open = false;
        if self.live {
            return self.out.flush();
        }
        let mut head = Vec::with_capacity(12);
        ebml::put_id(&mut head, id::CLUSTER);
        // fixed 4 / 8 byte size so the data offset is known when cues are recorded
        ebml::put_size_len(&mut head, self.cluster.len() as u64, 8);
        self.out.write(&head)?;
        self.out.write(&self.cluster)?;
        self.cluster.clear();
        Ok(())
    }

    fn open_cluster(&mut self, ts: i64) -> Result<()> {
        self.close_cluster()?;
        self.cluster_open = true;
        self.cluster_ts = ts;
        self.cluster_pos = self.out.tell();
        self.cluster_has_video_cue = false;
        self.cluster_has_audio_cue = false;
        self.cluster.clear();
        if self.live {
            let mut head = Vec::with_capacity(16);
            ebml::put_id(&mut head, id::CLUSTER);
            head.push(0xff); // unknown size
            ebml::put_uint(&mut head, id::TIMESTAMP, ts as u64);
            self.cluster_bytes = head.len() - 5;
            self.out.write(&head)?;
        } else {
            ebml::put_uint(&mut self.cluster, id::TIMESTAMP, ts as u64);
        }
        Ok(())
    }

    /// The block timestamp of a packet. As ffmpeg: the timestamp is rounded to ticks first
    /// (half away from zero), then the track's codec delay, itself in whole ticks, is added.
    fn packet_ticks(pkt: &Packet, tr: &MuxTrack, scale: u64, ts_shift: &mut Option<i64>) -> i64 {
        match pkt.pts.or(pkt.dts) {
            Some(t) => {
                let ptb = pkt.time_base;
                let raw = if ptb.num > 0 && ptb.den > 0 {
                    let den = ptb.den as i128 * scale as i128;
                    let num = t as i128 * ptb.num as i128 * 1_000_000_000;
                    let q = (num.abs() + den / 2) / den;
                    let q = if num < 0 { -q } else { q };
                    q.clamp(i64::MIN as i128 / 4, i64::MAX as i128 / 4) as i64 + tr.codec_delay_ticks
                } else {
                    t + tr.codec_delay_ticks
                };
                let shift = *ts_shift.get_or_insert(if raw < 0 { -raw } else { 0 });
                (raw + shift).max(0)
            }
            // no timestamp: continue right after the previous packet of the track
            None => tr.next_ticks,
        }
    }

    /// One packet in: the cluster it belongs to is decided now, but an audio packet is
    /// held back until the next packet arrives, so that (as in ffmpeg's files) the audio
    /// packet in front of a video keyframe opens the keyframe's cluster.
    fn mux_packet(&mut self, pkt: &Packet) -> Result<()> {
        let n_tracks = self.tracks.len();
        let Some(tr) = self.tracks.get(pkt.stream_index) else {
            return Err(Error::arg(format!(
                "matroska: packet for stream {} but only {n_tracks} streams were declared",
                pkt.stream_index
            )));
        };
        if tr.attachment {
            // the file is in the header already
            return Ok(());
        }
        let media = tr.media;
        if self.cluster_open {
            let ticks = Self::packet_ticks(pkt, tr, self.scale, &mut self.ts_shift);
            let is_video = media == MediaType::Video;
            let is_sub = media == MediaType::Subtitle;
            let intra_only = tr.codec.is_intra_only();
            let time_limit = self
                .cluster_time_limit
                .unwrap_or_else(|| self.ns_to_ticks(if self.has_video { 5_000_000_000 } else { 1_000_000_000 }));
            let elapsed = ticks - self.cluster_ts;
            let filled = if self.live { self.cluster_bytes } else { self.cluster.len() };
            let min_gop = self.ns_to_ticks(500_000_000);
            if (is_video && pkt.key && filled > 16 && (!intra_only || elapsed >= min_gop))
                || (!is_sub && elapsed >= time_limit)
                || filled + pkt.data.len() > self.cluster_size_limit && filled > 16
            {
                self.close_cluster()?;
            }
        }
        if let Some(held) = self.held_audio.take() {
            self.write_block(&held)?;
        }
        if media == MediaType::Audio {
            self.held_audio = Some(pkt.clone());
            Ok(())
        } else {
            self.write_block(pkt)
        }
    }

    fn write_block(&mut self, pkt: &Packet) -> Result<()> {
        let n_tracks = self.tracks.len();
        let Some(tr) = self.tracks.get_mut(pkt.stream_index) else {
            return Err(Error::arg(format!(
                "matroska: packet for stream {} but only {n_tracks} streams were declared",
                pkt.stream_index
            )));
        };
        let tb = self.tb;
        if tr.attachment {
            // the file is in the header already
            return Ok(());
        }
        let dur = if pkt.duration > 0 { rescale(pkt.duration, pkt.time_base, tb).clamp(0, i64::MAX / 4) } else { 0 };
        let ticks = Self::packet_ticks(pkt, tr, self.scale, &mut self.ts_shift);
        if pkt.duration > 0 || tr.codec.is_pcm() {
            // known, if only to be less than a tick
            tr.fallback_dur = 0;
        } else if tr.media != MediaType::Video {
            if let Some(prev) = tr.prev_ticks {
                tr.fallback_dur = (ticks - prev).max(0);
            }
        }
        let before = tr.prev_ticks.replace(ticks);
        let eff_dur = if dur > 0 { dur } else { tr.fallback_dur };
        tr.next_ticks = ticks + eff_dur;
        let end = ticks + eff_dur;
        tr.end_ticks = tr.end_ticks.max(end);
        self.max_end = self.max_end.max(end);

        // ---- payload in Matroska form ----
        let data: Cow<[u8]> = match tr.desc.conv {
            MuxConv::None => Cow::Borrowed(&pkt.data[..]),
            MuxConv::AnnexB => {
                if h26x::is_annexb(&pkt.data) {
                    Cow::Owned(h26x::annexb_to_length_prefixed(&pkt.data))
                } else {
                    Cow::Borrowed(&pkt.data[..])
                }
            }
            MuxConv::Av1 => match codec::av1_strip_temporal_delimiters(&pkt.data) {
                Some(v) => Cow::Owned(v),
                None => Cow::Borrowed(&pkt.data[..]),
            },
            MuxConv::ProRes => {
                if codec::prores_has_atom(&pkt.data) {
                    Cow::Borrowed(&pkt.data[8..])
                } else {
                    Cow::Borrowed(&pkt.data[..])
                }
            }
            MuxConv::WavPack => Cow::Owned(codec::wavpack_to_matroska(&pkt.data)?),
            MuxConv::WebVtt => {
                let mut v = Vec::with_capacity(pkt.data.len() + 2);
                v.extend_from_slice(b"\n\n");
                v.extend_from_slice(&pkt.data);
                Cow::Owned(v)
            }
        };

        let media = tr.media;
        let number = tr.number;
        // Audio packets whose duration differs from what a reader derives from the
        // bitstream get an explicit BlockDuration; clearly shortened ones (the trimmed
        // final frame) also a DiscardPadding.
        let mut group_dur = None;
        let mut discard_ns = None;
        if media == MediaType::Audio && dur > 0 {
            let par = &self.streams[pkt.stream_index].params;
            let nominal = codec::audio_packet_ns(
                tr.codec,
                &pkt.data,
                par.sample_rate,
                par.channels,
                par.bits_per_sample,
                &par.extradata,
            );
            if nominal > 0 {
                if dur != ((nominal + self.scale / 2) / self.scale) as i64 {
                    group_dur = Some(dur as u64);
                }
                // Only for codecs whose encoders conventionally trim the final frame.
                // (ffmpeg writes it where the packet carries discard side data: the MP3 and
                // Opus encoders and demuxers, not AAC and not an MP4 edit list.)
                let trims =
                    matches!(tr.codec, CodecId::Opus | CodecId::Mp3) && par.padding_source != PaddingSource::EditList;
                if !trims && tr.codec == CodecId::Aac {
                    group_dur = None;
                }
                let ptb = pkt.time_base;
                if trims && pkt.discard_padding > 0 {
                    // exact, from the source's own discard information
                    let rate = if tr.codec == CodecId::Opus { 48_000 } else { par.sample_rate.max(1) as u64 };
                    discard_ns = Some((pkt.discard_padding as u64 * 1_000_000_000 / rate) as i64);
                } else if trims && ptb.num > 0 && ptb.den > 0 {
                    let unit = 1_000_000_000i128 * ptb.num as i128 / ptb.den as i128;
                    let dur_ns = pkt.duration as i128 * 1_000_000_000 * ptb.num as i128 / ptb.den as i128;
                    let pad = nominal as i128 - dur_ns;
                    if pad > 0 && pad * 2 >= unit * 3 {
                        discard_ns = Some(pad as i64);
                    }
                }
            }
        }
        // Pictures that do not last as long as the track's frame rate says.
        if media == MediaType::Video && dur > 0 {
            let fr = self.streams[pkt.stream_index].params.frame_rate;
            if fr.num > 0 && fr.den > 0 {
                let ns = 1_000_000_000i128 * fr.den as i128 / fr.num as i128;
                let ticks = ns / self.scale as i128;
                if !(ticks..=ticks + 1).contains(&(dur as i128)) {
                    group_dur = Some(dur as u64);
                }
            }
        }
        let is_video = media == MediaType::Video;
        let is_sub = media == MediaType::Subtitle;
        let key = pkt.key || is_sub || (media == MediaType::Audio && tr.codec != CodecId::TrueHd);

        // ---- cluster boundaries (decided when the packet arrived) ----
        let elapsed = ticks - self.cluster_ts;
        let new_cluster = !self.cluster_open || !(-32768..=32767).contains(&elapsed);
        if new_cluster {
            self.open_cluster(ticks)?;
        }
        let rel = (ticks - self.cluster_ts) as i16;

        // ---- cues ----
        if !self.live {
            let add = if is_video {
                key && !std::mem::replace(&mut self.cluster_has_video_cue, true)
            } else if is_sub {
                true
            } else {
                !self.has_video && !std::mem::replace(&mut self.cluster_has_audio_cue, true)
            };
            if add {
                self.cues.push(CuePoint {
                    time: ticks as u64,
                    track: number,
                    cluster: self.cluster_pos - self.segment_start,
                    relative: Some(self.cluster.len() as u64),
                    duration: (is_sub && dur > 0).then_some(dur as u64),
                });
            }
        }

        // ---- the block ----
        let nl = if number < 127 { 1 } else { 2 };
        let block_size = (nl + 3 + data.len()) as u64;
        let mut head = [0u8; 40];
        let mut h = HeadBuf { buf: &mut head, len: 0 };
        let mut tail: Vec<u8> = Vec::new();
        if is_sub && dur > 0 {
            group_dur = Some(dur as u64);
        }
        let grouped = is_sub || group_dur.is_some() || discard_ns.is_some() || pkt.alpha.is_some();
        if grouped {
            if let Some(alpha) = &pkt.alpha {
                ebml::put_master(&mut tail, id::BLOCK_ADDITIONS, |b| {
                    ebml::put_master(b, id::BLOCK_MORE, |b| {
                        ebml::put_uint(b, id::BLOCK_ADD_ID, 1);
                        ebml::put_binary(b, id::BLOCK_ADDITIONAL, alpha);
                    });
                });
            }
            if let Some(d) = group_dur {
                ebml::put_uint(&mut tail, id::BLOCK_DURATION, d);
            }
            if media == MediaType::Video && !key {
                // (a group has no key flag: without a reference it is a key picture)
                ebml::put_sint(&mut tail, id::REFERENCE_BLOCK, before.map_or(-1, |b| b - ticks));
            }
            if let Some(d) = discard_ns {
                ebml::put_sint(&mut tail, id::DISCARD_PADDING, d);
            }
            let inner = 1 + ebml::size_len(block_size) as u64 + block_size + tail.len() as u64;
            h.push(id::BLOCK_GROUP as u8);
            h.size(inner);
            h.push(id::BLOCK as u8);
        } else {
            h.push(id::SIMPLE_BLOCK as u8);
        }
        h.size(block_size);
        if nl == 1 {
            h.push(0x80 | number as u8);
        } else {
            h.push(0x40 | (number >> 8) as u8);
            h.push(number as u8);
        }
        h.push((rel >> 8) as u8);
        h.push(rel as u8);
        h.push(if key && !grouped { 0x80 } else { 0 });
        let hl = h.len;
        if self.live {
            self.out.write(&head[..hl])?;
            self.out.write(&data)?;
            self.out.write(&tail)?;
            self.cluster_bytes += hl + data.len() + tail.len();
        } else {
            self.cluster.reserve(hl + data.len() + tail.len());
            self.cluster.extend_from_slice(&head[..hl]);
            self.cluster.extend_from_slice(&data);
            self.cluster.extend_from_slice(&tail);
        }
        Ok(())
    }

    /// Try to derive a missing `CodecPrivate` from a packet.
    fn sniff_inband(&mut self, pkt: &Packet) {
        let Some(tr) = self.tracks.get_mut(pkt.stream_index) else { return };
        if !tr.desc.needs_inband || tr.inband_done {
            return;
        }
        let found = match tr.codec {
            CodecId::H264 => {
                if !h26x::is_annexb(&pkt.data) {
                    tr.inband_done = true;
                    return;
                }
                codec::avcc_from_annexb(&pkt.data)
            }
            CodecId::Hevc => {
                if !h26x::is_annexb(&pkt.data) {
                    tr.inband_done = true;
                    return;
                }
                codec::hvcc_from_annexb(&pkt.data)
            }
            CodecId::Av1 => {
                let c = codec::av1c_from_obus(&pkt.data);
                if c.is_none() && pkt.key {
                    tr.inband_done = true;
                }
                c
            }
            _ => {
                tr.inband_done = true;
                None
            }
        };
        if let Some(p) = found {
            tr.desc.private = p;
            tr.inband_done = true;
        }
    }

    fn flush_pending(&mut self) -> Result<()> {
        if !self.header_written {
            self.emit_header()?;
        }
        for p in std::mem::take(&mut self.pending) {
            self.mux_packet(&p)?;
        }
        self.pending_bytes = 0;
        Ok(())
    }

    fn build_cues(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(self.cues.len() * 24);
        for c in &self.cues {
            ebml::put_master(&mut body, id::CUE_POINT, |p| {
                ebml::put_uint(p, id::CUE_TIME, c.time);
                ebml::put_master(p, id::CUE_TRACK_POSITIONS, |t| {
                    ebml::put_uint(t, id::CUE_TRACK, c.track);
                    ebml::put_uint(t, id::CUE_CLUSTER_POSITION, c.cluster);
                    if let Some(r) = c.relative {
                        ebml::put_uint(t, id::CUE_RELATIVE_POSITION, r);
                    }
                    if let Some(d) = c.duration {
                        ebml::put_uint(t, id::CUE_DURATION, d);
                    }
                });
            });
        }
        let mut out = Vec::with_capacity(body.len() + 12);
        ebml::put_binary(&mut out, id::CUES, &body);
        out
    }
}

/// Tiny stack buffer for block headers.
struct HeadBuf<'a> {
    buf: &'a mut [u8; 40],
    len: usize,
}

impl HeadBuf<'_> {
    fn push(&mut self, b: u8) {
        self.buf[self.len] = b;
        self.len += 1;
    }
    fn size(&mut self, size: u64) {
        let len = ebml::size_len(size);
        let v = size | (1u64 << (7 * len));
        for b in &v.to_be_bytes()[8 - len..] {
            self.push(*b);
        }
    }
}

impl Muxer for MatroskaMuxer {
    fn time_base(&self, _stream: usize) -> Option<Rational> {
        Some(self.tb)
    }
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if !self.tracks.is_empty() || self.header_written {
            return Err(Error::arg("matroska: write_header called twice"));
        }
        if streams.is_empty() {
            return Err(Error::arg("matroska: no streams"));
        }
        if streams.len() > 16_000 {
            return Err(Error::arg("matroska: too many streams"));
        }
        self.streams = streams.to_vec();
        self.metadata = metadata.clone();
        let mut number = 0u64;
        for (i, st) in streams.iter().enumerate() {
            let par = &st.params;
            let attachment = par.media_type == MediaType::Attachment;
            let desc = if attachment {
                // ffmpeg's conditions for an attachment
                if self.webm {
                    return Err(Error::unsupported("WebM cannot store attachments"));
                }
                if st.metadata.get_ci("filename").is_none_or(str::is_empty) {
                    return Err(Error::arg(format!("matroska: attachment stream {i} has no filename tag")));
                }
                if attachment_mime(st).is_none() {
                    return Err(Error::arg(format!(
                        "matroska: attachment stream {i} has no mimetype tag and it cannot be deduced from the codec id"
                    )));
                }
                codec::MuxCodec::attachment()
            } else {
                number += 1;
                codec::describe(par, self.webm)?
            };
            let mut codec_delay_ns = 0u64;
            if par.codec_id == CodecId::Opus {
                let mut pad = par.initial_padding as u64;
                if pad == 0 && desc.private.len() >= 12 {
                    pad = u16::from_le_bytes([desc.private[10], desc.private[11]]) as u64;
                }
                codec_delay_ns = (pad * 1_000_000_000 + 24_000) / 48_000;
            } else if par.media_type == MediaType::Audio
                && par.initial_padding > 0
                && par.sample_rate > 0
                // An MP4 edit list or an MP3 Xing header is not a codec delay: ffmpeg keeps
                // such priming as ordinary audio when it copies the stream.
                && par.padding_source == PaddingSource::Codec
            {
                let rate = par.sample_rate as u64;
                codec_delay_ns = (par.initial_padding as u64 * 1_000_000_000 + rate / 2) / rate;
            }
            self.tracks.push(MuxTrack {
                attachment,
                number,
                uid: splitmix64(i as u64 + 1) | 1,
                media: par.media_type,
                codec: par.codec_id,
                desc,
                codec_delay_ticks: self.ns_to_ticks(codec_delay_ns),
                codec_delay_ns,
                end_ticks: 0,
                next_ticks: 0,
                prev_ticks: None,
                fallback_dur: {
                    let fr = par.frame_rate;
                    if par.media_type == MediaType::Video && fr.num > 0 && fr.den > 0 {
                        rescale(1, Rational::new(fr.den, fr.num), self.tb).max(0)
                    } else {
                        0
                    }
                },
                duration_tag_pos: None,
                inband_done: false,
            });
        }
        self.has_video = self.tracks.iter().any(|t| t.media == MediaType::Video);
        if !self.tracks.iter().any(|t| t.desc.needs_inband) {
            self.emit_header()?;
        }
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if self.tracks.is_empty() {
            return Err(Error::arg("matroska: write_packet before write_header"));
        }
        if self.header_written {
            return self.mux_packet(packet);
        }
        // Still waiting for in-band parameter sets of some track.
        self.sniff_inband(packet);
        self.pending_bytes += packet.data.len();
        self.pending.push(packet.clone());
        let waiting = self.tracks.iter().any(|t| t.desc.needs_inband && !t.inband_done);
        if !waiting || self.pending.len() >= MAX_PENDING_PACKETS || self.pending_bytes >= MAX_PENDING_BYTES {
            self.flush_pending()?;
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        if self.tracks.is_empty() {
            return Err(Error::arg("matroska: write_trailer before write_header"));
        }
        self.flush_pending()?;
        if let Some(held) = self.held_audio.take() {
            self.write_block(&held)?;
        }
        self.close_cluster()?;
        if self.live {
            return self.out.flush();
        }
        // ---- Cues ----
        let mut cues_pos = None;
        if !self.cues.is_empty() {
            let cues = self.build_cues();
            let fits = self
                .reserve_pos
                .filter(|_| cues.len() == self.reserve_index_space || cues.len() + 2 <= self.reserve_index_space);
            match fits {
                Some(pos) => {
                    let mut b = cues;
                    let rest = self.reserve_index_space - b.len();
                    if rest >= 2 {
                        ebml::put_void(&mut b, rest);
                    }
                    self.out.seek(pos)?;
                    self.out.write(&b)?;
                    self.out.seek_end()?;
                    cues_pos = Some(pos);
                }
                None => {
                    cues_pos = Some(self.out.tell());
                    self.out.write(&cues)?;
                }
            }
        }
        let end = self.out.tell();
        // ---- Segment size ----
        let mut b = Vec::new();
        ebml::put_size_len(&mut b, end - self.segment_start, 8);
        self.out.seek(self.segment_size_pos)?;
        self.out.write(&b)?;
        // ---- SeekHead ----
        let mut body = Vec::new();
        let entries = [
            (id::INFO, Some(self.info_pos)),
            (id::TRACKS, Some(self.tracks_pos)),
            (id::CHAPTERS, self.chapters_pos),
            (id::ATTACHMENTS, self.attachments_pos),
            (id::TAGS, self.tags_pos),
            (id::CUES, cues_pos),
        ];
        for (eid, pos) in entries {
            if let Some(pos) = pos {
                ebml::put_master(&mut body, id::SEEK, |s| {
                    ebml::put_binary(s, id::SEEK_ID, &eid.to_be_bytes());
                    ebml::put_uint8(s, id::SEEK_POSITION, pos - self.segment_start);
                });
            }
        }
        let mut b = Vec::with_capacity(SEEKHEAD_RESERVE);
        ebml::put_binary(&mut b, id::SEEK_HEAD, &body);
        let rest = SEEKHEAD_RESERVE - b.len();
        ebml::put_void(&mut b, rest);
        self.out.seek(self.seekhead_pos)?;
        self.out.write(&b)?;
        // ---- durations ----
        self.out.seek(self.duration_pos)?;
        self.out.write(&(self.max_end as f64).to_be_bytes())?;
        for i in 0..self.tracks.len() {
            if let Some(pos) = self.tracks[i].duration_tag_pos {
                let ns = (self.tracks[i].end_ticks.max(0) as u64).saturating_mul(self.scale);
                let s = format_duration(ns);
                self.out.seek(pos)?;
                self.out.write(s.as_bytes())?;
            }
        }
        self.out.seek_end()?;
        self.out.flush()
    }

    /// Like ffmpeg: when a stream starts below what its track can express (zero, or minus
    /// its codec delay), the whole file moves by that much, in whole ticks.
    fn first_timestamps(&mut self, firsts: &[(usize, i64)]) {
        if self.ts_shift.is_some() {
            return;
        }
        let den = self.scale as i128;
        let lowest = firsts
            .iter()
            .filter_map(|&(i, us)| {
                let tr = self.tracks.get(i).filter(|t| !t.attachment)?;
                let num = us as i128 * 1000;
                let q = (num.abs() + den / 2) / den;
                let ticks = (if num < 0 { -q } else { q }).clamp(i64::MIN as i128 / 4, i64::MAX as i128 / 4) as i64;
                Some(ticks + tr.codec_delay_ticks)
            })
            .min();
        if let Some(l) = lowest {
            self.ts_shift = Some(if l < 0 { -l } else { 0 });
        }
    }

    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_format() {
        assert_eq!(format_duration(0), "00:00:00.000000000");
        assert_eq!(format_duration(3_723_004_005_006), "01:02:03.004005006");
        assert_eq!(format_duration(0).len(), 18);
        assert_eq!(tag_name("major brand"), "MAJOR_BRAND");
    }

    #[test]
    fn option_validation() {
        let mut o = Options::new();
        o.set("cluster_time_limit", "0");
        assert!(MatroskaMuxer::new(Output::memory(), &o, false).is_err());
        let mut o = Options::new();
        o.set("timestamp_scale", "0");
        assert!(MatroskaMuxer::new(Output::memory(), &o, false).is_err());
        let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), false).unwrap();
        assert!(m.write_packet(&Packet::new(0, vec![1])).is_err());
        assert!(m.write_trailer().is_err());
        assert!(m.write_header(&[], &Metadata::new()).is_err());
    }
}

/// Whether the stream is certainly progressive, which ffmpeg records as `FlagInterlaced = 2`
/// (ffprobe: `field_order=progressive`). Codecs that may carry fields say nothing unless
/// their headers rule it out.
fn known_progressive(par: &fffmpeg_core::CodecParameters, encoder: Option<&str>) -> bool {
    match par.codec_id {
        CodecId::H264 => {
            let sps = if fffmpeg_core::h26x::is_mp4_extradata(&par.extradata) {
                fffmpeg_core::h26x::AvcConfig::parse(&par.extradata).ok().and_then(|c| c.sps.into_iter().next())
            } else {
                fffmpeg_core::h26x::AvcConfig::from_annexb(&par.extradata).and_then(|c| c.sps.into_iter().next())
            };
            sps.and_then(|s| fffmpeg_core::h26x::parse_h264_sps(&s).ok()).is_some_and(|i| i.frame_mbs_only)
        }
        // encoded, not copied out of a container that says nothing
        CodecId::Mjpeg => encoder.is_some(),
        CodecId::Vp8
        | CodecId::Vp9
        | CodecId::Av1
        | CodecId::Hevc
        | CodecId::RawVideo
        | CodecId::Theora
        | CodecId::Ffv1 => true,
        _ => false,
    }
}

/// The MIME type of an attachment stream: its `mimetype` tag, else what the codec implies.
fn attachment_mime(st: &Stream) -> Option<&str> {
    if let Some(m) = st.metadata.get_ci("mimetype").filter(|m| !m.is_empty()) {
        return Some(m);
    }
    match st.params.codec_id {
        CodecId::Ttf => Some("application/x-truetype-font"),
        CodecId::Otf => Some("application/vnd.ms-opentype"),
        CodecId::BinData => Some("application/octet-stream"),
        _ => None,
    }
}
