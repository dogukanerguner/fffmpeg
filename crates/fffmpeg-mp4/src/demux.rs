//! ISO base media file format / QuickTime demuxer.
use crate::boxes::{boxes, find, Rd};
use crate::codec::{self, parse_asc, parse_esds};
use crate::heif;
use fffmpeg_core::rate::base_rate;
use fffmpeg_core::rational::Rational;
use fffmpeg_core::{
    rescale, Chapter, CodecId, CodecParameters, ColorInfo, ColorMatrix, ColorRange, Demuxer, Error, Input, Mastering,
    MediaType, Metadata, Options, Packet, PixelFormat, Result, SampleFormat, Stream, TileGrid,
};

/// Largest `moov` / `moof` box we are willing to load into memory.
const MAX_HEADER_BOX: u64 = 1 << 31;

#[derive(Clone, Copy, Debug)]
struct Sample {
    offset: u64,
    size: u32,
    duration: u32,
    dts: i64,
    cto: i32,
    key: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Trex {
    duration: u32,
    size: u32,
    flags: u32,
}

/// Demuxing state of one exposed track.
struct Track {
    track_id: u32,
    timescale: u32,
    samples: Vec<Sample>,
    cur: usize,
    /// Subtracted from raw media decode times (edit list start, ctts shift).
    time_offset: i64,
    /// Running raw decode time for fragments without tfdt.
    next_dts: i64,
    /// Fragments with negative composition offsets: added to every pts so that pts >= dts.
    frag_shift: i64,
    trex: Trex,
    is_audio: bool,
    is_wvtt: bool,
    /// Attached picture payload (cover art), emitted once.
    inline: Option<Vec<u8>>,
    /// Sum of sample sizes / durations (for bit rate and duration estimates).
    data_size: u64,
    total_duration: u64,
    nb_samples: u64,
    /// Samples the movie header itself describes (ffprobe's frame count).
    moov_samples: u64,
    /// The one sample duration of a constant rate track (0 = varying).
    constant_delta: u32,
    header_duration: u64,
    bitrate_known: bool,
    /// The timestamps a video track's edit plays, `[start, end)`; frames outside are decoded only.
    shown: Option<(i64, i64)>,
}

impl Track {
    fn pts(&self, s: &Sample) -> i64 {
        s.dts.saturating_add(s.cto as i64).saturating_add(self.frag_shift)
    }
}

/// The scheme of the roles in a track's `kind` boxes (ISO/IEC 23009-1, 5.8.5.5).
pub(crate) const DASH_ROLES: &str = "urn:mpeg:dash:role:2011";

/// The roles that stand for dispositions; writing a track, the first match is taken.
pub(crate) const ROLE_NAMES: &[(&str, &[&str])] = &[
    ("caption", &["hearing_impaired", "captions"]),
    ("commentary", &["comment"]),
    ("description", &["visual_impaired", "descriptions"]),
    ("dub", &["dub"]),
    ("forced-subtitle", &["forced"]),
];

/// Everything collected from one `trak` box before the index is built.
#[derive(Default)]
struct Trak {
    track_id: u32,
    enabled: bool,
    /// What the `kind` boxes of the track say.
    kinds: fffmpeg_core::Disposition,
    tk_width: u32,
    tk_height: u32,
    matrix: [i32; 9],
    handler: [u8; 4],
    handler_name: String,
    timescale: u32,
    duration: u64,
    language: String,
    elst: Vec<(u64, i64)>,
    chap_refs: Vec<u32>,
    tmcd_refs: Vec<u32>,
    /// `name` atom of the track's user data.
    name: String,
    creation_time: u64,
    stsd: Option<Entry>,
    stts: Vec<(u32, u32)>,
    ctts: Vec<(u32, i32)>,
    stsc: Vec<(u32, u32)>,
    sample_size: u32,
    sample_count: u32,
    sizes: Vec<u32>,
    chunk_offsets: Vec<u64>,
    stss: Option<Vec<u32>>,
}

/// A parsed sample description.
struct Entry {
    params: CodecParameters,
    samples_per_frame: u32,
    bytes_per_frame: u32,
    bitrate_known: bool,
    is_wvtt: bool,
    /// The vendor bytes of an audio / video description.
    vendor: Option<[u8; 4]>,
    /// Video: the compressor name.
    compressor: String,
    /// Time code description: (drop frame, frames per second).
    tmcd: Option<(bool, u32)>,
}

pub struct Mp4Demuxer {
    input: Input,
    streams: Vec<Stream>,
    tracks: Vec<Track>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    movie_timescale: u32,
    have_moov: bool,
    fragmented: bool,
    /// Where the next top level box starts.
    next_box: u64,
    scan_done: bool,
    is_qt: bool,
    ignore_editlist: bool,
    trex: Vec<(u32, Trex)>,
    cover: Option<(CodecId, Vec<u8>)>,
    /// The `meta` box of a file of still pictures.
    pictures: Option<Vec<u8>>,
    grids: Vec<TileGrid>,
    chapter_track: Option<(Vec<Sample>, u32)>,
    /// Time code tracks: (stream, drop frame, frames per second, ids of the track).
    timecode_tracks: Vec<(usize, bool, u32, Vec<u32>)>,
    /// Streams that name a time code track: (stream, track ids).
    timecode_refs: Vec<(usize, Vec<u32>)>,
    mehd_duration: u64,
}

pub fn probe(p: &fffmpeg_core::ProbeData) -> u32 {
    let b = p.buf;
    let mut pos = 0usize;
    let mut score = 0u32;
    for _ in 0..16 {
        if b.len() < pos + 8 {
            break;
        }
        let size = u32::from_be_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]) as u64;
        let tag = &b[pos + 4..pos + 8];
        let (size, hdr) = if size == 1 && b.len() >= pos + 16 {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[pos + 8..pos + 16]);
            (u64::from_be_bytes(a), 16)
        } else {
            (size, 8)
        };
        match tag {
            b"ftyp" | b"moov" | b"mdat" | b"moof" | b"styp" | b"sidx" => {
                if tag == b"ftyp" && (size < 16 || size > 4096) {
                    return score;
                }
                score = 100;
            }
            b"free" | b"wide" | b"skip" | b"pnot" | b"junk" | b"uuid" | b"prfl" | b"PICT" => {
                score = score.max(if pos == 0 { 30 } else { 50 });
            }
            _ => return score,
        }
        if score == 100 {
            return score;
        }
        if size < hdr {
            break;
        }
        pos = match pos.checked_add(size as usize) {
            Some(p) => p,
            None => break,
        };
    }
    score
}

pub fn open(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    Ok(Box::new(Mp4Demuxer::new(input, opts)?))
}

impl Mp4Demuxer {
    pub fn new(input: Input, opts: &Options) -> Result<Mp4Demuxer> {
        let mut d = Mp4Demuxer {
            input,
            streams: Vec::new(),
            tracks: Vec::new(),
            metadata: Metadata::new(),
            chapters: Vec::new(),
            movie_timescale: 1000,
            have_moov: false,
            fragmented: false,
            next_box: 0,
            scan_done: false,
            is_qt: false,
            ignore_editlist: opts.get_bool("ignore_editlist", false),
            trex: Vec::new(),
            cover: None,
            pictures: None,
            grids: Vec::new(),
            chapter_track: None,
            timecode_tracks: Vec::new(),
            timecode_refs: Vec::new(),
            mehd_duration: 0,
        };
        d.next_box = d.input.tell();
        while !d.have_moov && !d.scan_done {
            d.step()?;
            // (a sequence of pictures is a track; the still picture next to it is its cover)
            if d.pictures.is_some() && !matches!(d.metadata.get("major_brand"), Some("avis" | "hevc" | "msf1")) {
                break;
            }
        }
        if let (false, Some(meta)) = (d.have_moov, d.pictures.take()) {
            let pictures = heif::parse(&meta, |extents| d.read_extents(extents))?;
            d.add_pictures(pictures)?;
            d.scan_done = true;
            return Ok(d);
        }
        if !d.have_moov {
            return Err(Error::invalid("moov atom not found"));
        }
        if d.fragmented && d.input.is_seekable() {
            while !d.scan_done {
                if let Err(e) = d.step() {
                    // A damaged tail must not make the readable part unusable.
                    if d.tracks.iter().any(|t| !t.samples.is_empty()) {
                        d.scan_done = true;
                    } else {
                        return Err(e);
                    }
                }
            }
        }
        d.finish_streams();
        d.find_mpeg_layers();
        d.read_chapter_track();
        d.read_timecodes();
        // chpl only stores start times: the last chapter runs to the end of the file.
        let total = Demuxer::duration(&d).unwrap_or(0);
        if let Some(last) = d.chapters.last_mut() {
            if last.end_us <= last.start_us {
                last.end_us = total.max(last.start_us);
            }
        }
        Ok(d)
    }

    /// Process one top level box. Returns true when a `moof` was parsed.
    fn step(&mut self) -> Result<bool> {
        if self.scan_done {
            return Ok(false);
        }
        let pos = self.next_box;
        match self.input.seek(pos) {
            Ok(()) => {}
            // A failing source (network timeout, ...) is not the end of the file.
            Err(Error::Io(e)) => return Err(Error::Io(e)),
            Err(_) => {
                self.scan_done = true;
                return Ok(false);
            }
        }
        let hdr = self.input.peek(16)?.to_vec();
        if hdr.len() < 8 {
            self.scan_done = true;
            return Ok(false);
        }
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let tag = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let mut hlen = 8u64;
        // `None` = extends to the end of the file.
        let mut size = Some(size32);
        if size32 == 1 {
            if hdr.len() < 16 {
                self.scan_done = true;
                return Ok(false);
            }
            let mut a = [0u8; 8];
            a.copy_from_slice(&hdr[8..16]);
            size = Some(u64::from_be_bytes(a));
            hlen = 16;
        } else if size32 == 0 {
            size = self.input.size().map(|s| s.saturating_sub(pos));
        }
        if let Some(s) = size {
            if s < hlen {
                self.scan_done = true;
                return Ok(false);
            }
        }
        let end = size.and_then(|s| pos.checked_add(s));
        match end {
            Some(e) => self.next_box = e,
            None => self.scan_done = true,
        }
        let body_len = size.map(|s| s - hlen);
        match &tag {
            b"ftyp" | b"moov" | b"moof" | b"meta" => {
                self.input.skip(hlen)?;
                let body = match body_len {
                    Some(n) => {
                        if n > MAX_HEADER_BOX {
                            return Err(Error::invalid("header box too large"));
                        }
                        let v = self.input.read_up_to(n as usize)?;
                        if v.len() < n as usize {
                            self.scan_done = true;
                        }
                        v
                    }
                    None => self.input.read_to_end()?,
                };
                match &tag {
                    b"ftyp" => self.parse_ftyp(&body),
                    b"meta" => {
                        if self.pictures.is_none() && heif::is_pictures(&body) {
                            self.pictures = Some(body);
                        }
                    }
                    b"moov" => {
                        if !self.have_moov {
                            self.parse_moov(&body)?;
                            self.have_moov = true;
                        }
                    }
                    _ => {
                        if self.have_moov {
                            self.parse_moof(&body, pos);
                            if !self.input.is_seekable() {
                                self.skip_over_mdat()?;
                            }
                            return Ok(true);
                        }
                    }
                }
            }
            b"mdat" => {
                if !self.input.is_seekable() && !self.have_moov {
                    return Err(Error::unsupported("moov atom comes after mdat: this file needs a seekable input"));
                }
                if !self.input.is_seekable() && !self.fragmented {
                    // Non-fragmented stream: everything we need has been read.
                    self.scan_done = true;
                }
            }
            _ => {}
        }
        Ok(false)
    }

    /// Streaming input, right after a `moof`: the samples of the following `mdat` are read
    /// before the next call to [`Self::step`], and the stream cannot go back to the `mdat`
    /// header afterwards. Account for the box now so that scanning resumes behind it.
    fn skip_over_mdat(&mut self) -> Result<()> {
        let hdr = self.input.peek(16)?;
        if hdr.len() < 8 || &hdr[4..8] != b"mdat" {
            return Ok(());
        }
        let size = match u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) {
            0 => None,
            1 if hdr.len() >= 16 => {
                let mut a = [0u8; 8];
                a.copy_from_slice(&hdr[8..16]);
                Some(u64::from_be_bytes(a))
            }
            1 => None,
            n => Some(n as u64),
        };
        match size.and_then(|s| self.next_box.checked_add(s)) {
            Some(end) => self.next_box = end,
            // Extends to the end of the stream: nothing follows.
            None => self.scan_done = true,
        }
        Ok(())
    }

    fn parse_ftyp(&mut self, b: &[u8]) {
        if b.len() < 8 {
            return;
        }
        let clean = |t: &[u8]| String::from_utf8_lossy(t).into_owned();
        self.is_qt = &b[0..4] == b"qt  ";
        self.metadata.set("major_brand", clean(&b[0..4]));
        self.metadata.set("minor_version", u32::from_be_bytes([b[4], b[5], b[6], b[7]]).to_string());
        let mut compat = String::new();
        for c in b[8..].chunks_exact(4).take(64) {
            if c == b"qt  " {
                self.is_qt = true;
            }
            compat.push_str(&clean(c));
        }
        self.metadata.set("compatible_brands", compat);
    }

    // -----------------------------------------------------------------------------
    // moov
    // -----------------------------------------------------------------------------

    fn parse_moov(&mut self, moov: &[u8]) -> Result<()> {
        let no_ftyp = self.metadata.get("major_brand").is_none();
        if no_ftyp {
            self.is_qt = true;
        }
        let mut traks = Vec::new();
        let mut tags = Metadata::new();
        for (tag, body, _) in boxes(moov) {
            match &tag {
                b"mvhd" => {
                    let mut r = Rd::new(body);
                    if let Ok((v, _)) = r.full() {
                        let (ctime, ts) = if v == 1 {
                            let c = r.u64().unwrap_or(0);
                            let _ = r.skip(8);
                            (c, r.u32().unwrap_or(0))
                        } else {
                            let c = r.u32().unwrap_or(0) as u64;
                            let _ = r.skip(4);
                            (c, r.u32().unwrap_or(0))
                        };
                        self.movie_timescale = ts.max(1);
                        if let Some(t) = mac_time(ctime) {
                            tags.set("creation_time", t);
                        }
                    }
                }
                b"trak" => {
                    if traks.len() < 4096 {
                        traks.push(parse_trak(body, self.is_qt));
                    }
                }
                b"mvex" => {
                    self.fragmented = true;
                    for (t, b, _) in boxes(body) {
                        let mut r = Rd::new(b);
                        if &t == b"trex" && b.len() >= 24 {
                            let _ = r.skip(4);
                            let id = r.u32()?;
                            let _ = r.u32()?;
                            let trex = Trex { duration: r.u32()?, size: r.u32()?, flags: r.u32()? };
                            self.trex.push((id, trex));
                        } else if &t == b"mehd" {
                            if let Ok((v, _)) = r.full() {
                                self.mehd_duration =
                                    if v == 1 { r.u64().unwrap_or(0) } else { r.u32().unwrap_or(0) as u64 };
                            }
                        }
                    }
                }
                b"udta" => self.parse_udta(body, &mut tags),
                b"meta" => self.parse_meta(body, &mut tags),
                _ => {}
            }
        }
        for (k, v) in tags.iter() {
            self.metadata.set(k, v);
        }

        // A text track referenced through tref/chap holds the chapter titles. Like ffprobe,
        // show it as a data stream (and read the chapters from it).
        let chapter_ids: Vec<u32> = traks.iter().flat_map(|t| t.chap_refs.iter().copied()).collect();
        for mut trak in traks {
            let Some(entry) = trak.stsd.as_mut() else { continue };
            let chapters = chapter_ids.contains(&trak.track_id) && entry.params.media_type != MediaType::Video;
            if chapters {
                entry.params.codec_id = CodecId::BinData;
                entry.params.media_type = MediaType::Data;
                if self.chapter_track.is_none() {
                    let ts = trak.timescale.max(1);
                    let (samples, _, _) = build_index(&trak, 0, false)?;
                    self.chapter_track = Some((samples, ts));
                }
            }
            let before = self.tracks.len();
            self.add_track(trak)?;
            if chapters && self.tracks.len() > before {
                // The stream is listed, its samples are not read as packets: they are the
                // chapter titles (ffmpeg discards them the same way).
                if let Some(t) = self.tracks.last_mut() {
                    t.samples.clear();
                }
                if let Some(st) = self.streams.last_mut() {
                    st.start_time = st.start_time.or(Some(0));
                }
            }
        }
        if let Some((codec, data)) = self.cover.take() {
            let index = self.streams.len();
            let mut params = CodecParameters::new(codec);
            params.media_type = MediaType::Video;
            if let Some((w, h)) = image_dimensions(codec, &data) {
                params.width = w;
                params.height = h;
            }
            let mut st = Stream::new(index, params, Rational::new(1, 90000));
            st.id = 0;
            st.disposition.attached_pic = true;
            st.nb_frames = Some(1);
            st.start_time = Some(0);
            self.streams.push(st);
            self.tracks.push(Track {
                track_id: 0,
                timescale: 90000,
                samples: vec![Sample { offset: 0, size: data.len() as u32, duration: 0, dts: 0, cto: 0, key: true }],
                cur: 0,
                time_offset: 0,
                next_dts: 0,
                frag_shift: 0,
                trex: Trex::default(),
                is_audio: false,
                is_wvtt: false,
                inline: Some(data),
                data_size: 0,
                total_duration: 0,
                nb_samples: 1,
                moov_samples: 1,
                constant_delta: 0,
                header_duration: 0,
                bitrate_known: true,
                shown: None,
            });
        }
        Ok(())
    }

    fn add_track(&mut self, trak: Trak) -> Result<()> {
        let Some(entry) = trak.stsd.as_ref() else { return Ok(()) };
        let mut params = entry.params.clone();
        let timescale = trak.timescale.max(1);
        // Edit list: leading empty edits delay the track, the first real edit's
        // media time is where presentation starts.
        let mut time_offset = 0i64;
        let mut media_start = 0i64;
        let mut header_duration = trak.duration;
        // Presentation time (in media units) at which a single edit stops playing.
        let mut edit_end: Option<i64> = None;
        if !self.ignore_editlist {
            // Like ffmpeg, the presented duration is what the edit list plays.
            let played: u64 = trak.elst.iter().filter(|e| e.1 >= 0).fold(0u64, |a, e| a.saturating_add(e.0));
            let played = fffmpeg_core::rational::mul_div(
                played.min(i64::MAX as u64) as i64,
                timescale as i64,
                self.movie_timescale as i64,
            );
            if played > 0 {
                header_duration = played as u64;
                if trak.elst.iter().filter(|e| e.1 >= 0).count() == 1 {
                    let lead = trak.elst.first().filter(|e| e.1 < 0).map_or(0, |e| e.0);
                    let lead = fffmpeg_core::rational::mul_div(
                        lead.min(i64::MAX as u64) as i64,
                        timescale as i64,
                        self.movie_timescale as i64,
                    );
                    edit_end = Some(played.saturating_add(lead));
                }
            }
            let mut empty = 0u64;
            let mut seen_real = false;
            for (i, &(dur, mt)) in trak.elst.iter().enumerate() {
                if mt < 0 {
                    if i == 0 {
                        empty = dur;
                    }
                } else if !seen_real {
                    seen_real = true;
                    media_start = mt;
                }
            }
            let empty_ts = fffmpeg_core::rational::mul_div(
                empty.min(i64::MAX as u64) as i64,
                timescale as i64,
                self.movie_timescale as i64,
            );
            time_offset = media_start.saturating_sub(empty_ts);
        }
        let (samples, dts_shift, total_duration) =
            build_index(&trak, time_offset, entry.samples_per_frame > 1 || params.codec_id.is_pcm()).or_else(|e| {
                if self.fragmented {
                    Ok((Vec::new(), 0, 0))
                } else {
                    Err(e)
                }
            })?;
        let mut samples = samples;
        // What the edit plays of a video track. The first frame of it is shown at once, also
        // when the edit begins between two frames (ffmpeg's rule).
        let mut shown = None;
        if params.is_video() && !self.fragmented && header_duration > 0 {
            if let Some(end) = edit_end {
                let start = media_start.saturating_sub(time_offset);
                let pts = |s: &Sample| s.dts.saturating_add(s.cto as i64);
                if let Some(first) = samples.iter().map(pts).filter(|t| *t >= start).min() {
                    let late = first - start;
                    if late > 0 {
                        for s in &mut samples {
                            s.dts = s.dts.saturating_sub(late);
                        }
                    }
                    shown = Some((start, end));
                }
            }
        }
        if edit_end.is_some() && !self.fragmented && total_duration > 0 {
            header_duration = header_duration.min(total_duration);
        }
        if let (Some(end), false, false) = (edit_end, params.is_video(), self.fragmented) {
            // Like ffmpeg: audio / text past the end of the edit (encoder padding) is not delivered.
            if let Some(cut) = samples.iter().position(|s| s.dts.saturating_add(s.cto as i64) >= end) {
                if cut > 0 {
                    samples.truncate(cut);
                }
            }
        }
        if params.media_type == MediaType::Subtitle && !self.fragmented {
            // A trailing empty cue of zero length only terminates the previous one.
            if let Some(last) = samples.last() {
                if last.duration == 0 && last.size <= 2 && samples.len() > 1 {
                    samples.pop();
                }
            }
        }
        if params.is_audio() && media_start > 0 && params.sample_rate > 0 {
            params.initial_padding =
                fffmpeg_core::rational::mul_div(media_start, params.sample_rate as i64, timescale as i64)
                    .clamp(0, u32::MAX as i64) as u32;
            if params.codec_id != CodecId::Opus {
                params.padding_source = fffmpeg_core::PaddingSource::EditList;
            }
        }
        if params.is_video() {
            if params.width == 0 || params.height == 0 {
                params.width = (trak.tk_width >> 16) as usize;
                params.height = (trak.tk_height >> 16) as usize;
            }
        }
        let index = self.streams.len();
        let mut st = Stream::new(index, params, Rational::new(1, timescale as i64));
        st.id = trak.track_id as u64;
        st.disposition = trak.kinds;
        st.disposition.default = trak.enabled;
        if !trak.language.is_empty() {
            st.metadata.set("language", trak.language.clone());
        }
        if let Some(t) = mac_time(trak.creation_time) {
            st.metadata.set("creation_time", t);
        }
        if !trak.name.is_empty() {
            st.metadata.set("name", trak.name.clone());
        }
        if !trak.handler_name.is_empty() {
            st.metadata.set("handler_name", trak.handler_name.clone());
        }
        // (ffmpeg reports the vendor of QuickTime files only)
        if let Some(v) = entry.vendor.filter(|_| self.is_qt) {
            st.metadata.set("vendor_id", fourcc_text(v));
        }
        if !entry.compressor.is_empty() {
            st.metadata.set("encoder", entry.compressor.clone());
        }
        if let Some(tc) = entry.tmcd {
            self.timecode_tracks.push((index, tc.0, tc.1, Vec::new()));
        }
        if !trak.tmcd_refs.is_empty() {
            self.timecode_refs.push((index, trak.tmcd_refs.clone()));
        }
        if st.params.is_video() {
            fffmpeg_core::Orientation::from_matrix(&trak.matrix).store(&mut st.metadata);
        }
        let trex = self.trex.iter().find(|(id, _)| *id == trak.track_id).map(|(_, t)| *t).unwrap_or_default();
        let nb = if samples.is_empty() { 0 } else { trak.sample_count.max(1) as u64 };
        let data_size = samples.iter().map(|s| s.size as u64).sum();
        self.tracks.push(Track {
            track_id: trak.track_id,
            timescale,
            is_audio: st.params.is_audio(),
            is_wvtt: entry.is_wvtt,
            next_dts: total_duration as i64,
            frag_shift: 0,
            samples,
            cur: 0,
            time_offset: time_offset.saturating_add(dts_shift),
            trex,
            inline: None,
            data_size,
            total_duration,
            nb_samples: nb,
            moov_samples: nb,
            // ffmpeg's rule: one stts entry, or two when the second covers a single sample.
            constant_delta: match trak.stts.as_slice() {
                [(_, d)] | [(_, d), (1, _)] => *d,
                _ => 0,
            },
            header_duration,
            bitrate_known: entry.bitrate_known,
            shown,
        });
        self.streams.push(st);
        Ok(())
    }

    fn read_extents(&mut self, extents: &[(u64, Option<u64>)]) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        for &(at, n) in extents {
            self.input.seek(at)?;
            match n {
                Some(n) => data.extend(self.input.read_vec(n.min(1 << 32) as usize)?),
                None => data.extend(self.input.read_to_end()?),
            }
        }
        Ok(data)
    }

    /// Still pictures: every one is a stream of one packet.
    fn add_pictures(&mut self, pictures: heif::Pictures) -> Result<()> {
        if pictures.items.is_empty() {
            return Err(Error::unsupported("no picture in this file is of a known kind"));
        }
        for item in pictures.items {
            let mut params = CodecParameters::new(video_codec(&item.kind));
            params.media_type = MediaType::Video;
            params.codec_tag = fourcc_le(item.kind);
            params.width = item.width;
            params.height = item.height;
            params.frame_rate = Rational::new(1, 1);
            if let Some((h, v)) = item.sar.filter(|s| s.0 > 0 && s.1 > 0) {
                params.sar = Rational::new(h as i64, v as i64).reduced();
            }
            if let Some(c) = item.colr.as_deref().and_then(parse_colr) {
                params.color = c;
            }
            if let Some((_, c)) = item.config {
                params.extradata = c;
            }
            // (a picture in one piece is read when its turn comes)
            let (inline, at, size) = match (item.inline, &item.extents[..]) {
                (Some(d), _) => (Some(d), 0, 0),
                (None, &[(at, Some(n))]) => (None, at, n),
                (None, extents) => (Some(self.read_extents(extents)?), 0, 0),
            };
            let size = inline.as_ref().map_or(size, |d| d.len() as u64);
            let size = u32::try_from(size).map_err(|_| Error::invalid("heif: a picture too large"))?;
            let mut st = Stream::new(self.streams.len(), params, Rational::new(1, 1));
            st.id = item.id as u64;
            st.start_time = Some(0);
            st.nb_frames = Some(1);
            st.base_rate = Some(Rational::new(1, 1));
            st.crop = item.crop;
            st.disposition.default = item.primary;
            st.disposition.set("dependent", item.tile);
            item.orientation.store(&mut st.metadata);
            if !item.name.is_empty() {
                st.metadata.set("title", item.name);
            }
            st.attached = item.attached;
            self.streams.push(st);
            self.tracks.push(Track {
                track_id: item.id,
                timescale: 1,
                samples: vec![Sample { offset: at, size, duration: 1, dts: 0, cto: 0, key: true }],
                cur: 0,
                time_offset: 0,
                next_dts: 0,
                frag_shift: 0,
                trex: Trex::default(),
                is_audio: false,
                is_wvtt: false,
                inline,
                data_size: 0,
                total_duration: 0,
                nb_samples: 1,
                moov_samples: 1,
                constant_delta: 1,
                header_duration: 0,
                bitrate_known: true,
                shown: None,
            });
        }
        self.grids = pictures.grids;
        // (as ffmpeg has it: how bright the pictures are is said once, of the last stream)
        let grids = self.grids.iter().map(|g| g.attached.light);
        let light = self.streams.iter().map(|s| s.attached.light).chain(grids).flatten().next();
        self.streams.iter_mut().for_each(|s| s.attached.light = None);
        if let Some(s) = self.streams.last_mut() {
            s.attached.light = light;
        }
        Ok(())
    }

    /// Fill in durations, frame counts, rates once the index is complete.
    fn finish_streams(&mut self) {
        for (st, t) in self.streams.iter_mut().zip(self.tracks.iter()) {
            if t.inline.is_some() {
                continue;
            }
            let dur = if t.header_duration > 0 && !self.fragmented {
                t.header_duration
            } else {
                t.total_duration.max(t.header_duration)
            };
            if dur > 0 {
                st.duration = Some(dur.min(i64::MAX as u64) as i64);
            }
            // A fragmented file only declares what its movie header holds.
            let declared = if self.fragmented { t.moov_samples } else { t.nb_samples };
            if declared > 0 {
                st.nb_frames = Some(declared);
            }
            if let Some(min_pts) = t.samples.iter().take(32).map(|s| t.pts(s)).min() {
                st.start_time = Some(match t.shown {
                    Some((start, _)) => start,
                    None if t.is_audio => min_pts.max(0),
                    None => min_pts,
                });
            }
            if st.params.is_video() && t.constant_delta > 0 {
                let r = Rational::new(t.timescale as i64, t.constant_delta as i64).reduced();
                if r.num > 0 && r.den > 0 {
                    st.params.frame_rate = r;
                }
            } else if st.params.is_video() && t.total_duration > 0 && t.nb_samples > 0 {
                let r = Rational::new(
                    (t.nb_samples as i64).saturating_mul(t.timescale as i64),
                    t.total_duration.min(i64::MAX as u64) as i64,
                )
                .reduced();
                if r.num > 0 && r.den > 0 {
                    st.params.frame_rate = r;
                }
            }
            if st.params.is_video() && !self.fragmented {
                st.base_rate = base_rate(t.samples.iter().map(|s| s.dts), st.time_base);
            }
            if !t.bitrate_known && t.total_duration > 0 && t.data_size > 0 {
                st.params.bit_rate = ((t.data_size as u128 * 8 * t.timescale as u128) / t.total_duration as u128)
                    .min(u64::MAX as u128) as u64;
            }
        }
    }

    /// The first sample of a time code track is the frame number the movie starts at:
    /// shown as a `timecode` tag on the track and on the streams that refer to it.
    /// The object type in `esds` and the tag `.mp3` cover all layers of MPEG audio: ask the
    /// first frame.
    fn find_mpeg_layers(&mut self) {
        if !self.input.is_seekable() {
            return;
        }
        let back = self.input.tell();
        for (stream, track) in self.streams.iter_mut().zip(&self.tracks) {
            let (CodecId::Mp3, Some(s)) = (stream.params.codec_id, track.samples.first()) else { continue };
            if s.size < 4 || self.input.seek(s.offset).is_err() {
                continue;
            }
            let Ok(d) = self.input.read_vec(2) else { continue };
            if d[0] == 0xff && d[1] & 0xe0 == 0xe0 {
                match d[1] >> 1 & 3 {
                    2 => stream.params.codec_id = CodecId::Mp2,
                    3 => stream.params.codec_id = CodecId::Mp1,
                    _ => {}
                }
            }
        }
        let _ = self.input.seek(back);
    }

    fn read_timecodes(&mut self) {
        if self.timecode_tracks.is_empty() || !self.input.is_seekable() {
            return;
        }
        let back = self.input.tell();
        for (stream, drop, fps, _) in std::mem::take(&mut self.timecode_tracks) {
            let Some(s) = self.tracks.get(stream).and_then(|t| t.samples.first()).copied() else { continue };
            if s.size < 4 || fps == 0 || self.input.seek(s.offset).is_err() {
                continue;
            }
            let Ok(d) = self.input.read_vec(4) else { continue };
            let text = timecode_text(u32::from_be_bytes([d[0], d[1], d[2], d[3]]), fps, drop);
            let id = self.tracks[stream].track_id;
            self.streams[stream].metadata.set("timecode", text.clone());
            for (user, ids) in &self.timecode_refs {
                if ids.contains(&id) {
                    if let Some(st) = self.streams.get_mut(*user) {
                        st.metadata.set("timecode", text.clone());
                    }
                }
            }
        }
        let _ = self.input.seek(back);
    }

    fn read_chapter_track(&mut self) {
        let Some((samples, ts)) = self.chapter_track.take() else { return };
        if !self.input.is_seekable() {
            return;
        }
        // The track knows where chapters end; `chpl` only where they start.
        let mut list: Vec<Chapter> = Vec::new();
        let back = self.input.tell();
        let tb = Rational::new(1, ts as i64);
        for s in samples.iter().take(4096) {
            if s.size < 2 || s.size > 1 << 16 || self.input.seek(s.offset).is_err() {
                continue;
            }
            let Ok(d) = self.input.read_vec(s.size as usize) else { continue };
            let len = (u16::from_be_bytes([d[0], d[1]]) as usize).min(d.len() - 2);
            let raw = &d[2..2 + len];
            let title = if raw.starts_with(&[0xfe, 0xff]) {
                let u: Vec<u16> = raw[2..].chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
                String::from_utf16_lossy(&u)
            } else if raw.starts_with(&[0xff, 0xfe]) {
                let u: Vec<u16> = raw[2..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                String::from_utf16_lossy(&u)
            } else {
                String::from_utf8_lossy(raw).into_owned()
            };
            let start = s.dts.saturating_add(s.cto as i64);
            list.push(Chapter {
                start_us: rescale(start, tb, Rational::MICROS),
                end_us: rescale(start.saturating_add(s.duration as i64), tb, Rational::MICROS),
                title,
            });
        }
        if !list.is_empty() {
            self.chapters = list;
        }
        let _ = self.input.seek(back);
    }

    // -----------------------------------------------------------------------------
    // metadata
    // -----------------------------------------------------------------------------

    fn parse_udta(&mut self, udta: &[u8], tags: &mut Metadata) {
        for (tag, body, _) in boxes(udta) {
            match &tag {
                b"meta" => self.parse_meta(body, tags),
                b"chpl" => self.parse_chpl(body),
                _ if tag[0] == 0xa9 => {
                    let Some(key) = ilst_key(&tag) else { continue };
                    if body.len() >= 16 && &body[4..8] == b"data" {
                        if let Some(v) =
                            boxes(body).find(|(t, _, _)| t == b"data").and_then(|(_, b, _)| data_value(&tag, b))
                        {
                            tags.set(key, v);
                        }
                    } else if body.len() >= 4 {
                        let len = (u16::from_be_bytes([body[0], body[1]]) as usize).min(body.len() - 4);
                        let v = String::from_utf8_lossy(&body[4..4 + len]).trim_end_matches('\0').to_string();
                        if !v.is_empty() {
                            tags.set(key, v);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn parse_meta(&mut self, meta: &[u8], tags: &mut Metadata) {
        // ISO: full box. QuickTime: plain container. Detect by looking for a box header.
        let body = if meta.len() >= 8
            && meta[4..8].iter().all(|c| c.is_ascii_graphic() || *c == b' ')
            && meta[0..4] != [0u8; 4]
        {
            meta
        } else if meta.len() >= 4 {
            &meta[4..]
        } else {
            return;
        };
        let mut keys: Vec<String> = Vec::new();
        if let Some(k) = find(body, b"keys") {
            let mut r = Rd::new(k);
            let _ = r.skip(4);
            let n = r.u32().unwrap_or(0);
            for _ in 0..n.min(4096) {
                let Ok(size) = r.u32() else { break };
                let Ok(_ns) = r.tag() else { break };
                let Ok(name) = r.bytes((size as usize).saturating_sub(8)) else { break };
                keys.push(String::from_utf8_lossy(name).into_owned());
            }
        }
        let Some(ilst) = find(body, b"ilst") else { return };
        for (tag, item, _) in boxes(ilst) {
            if &tag == b"covr" {
                if self.cover.is_none() {
                    if let Some((_, d, _)) = boxes(item).find(|(t, _, _)| t == b"data") {
                        if d.len() > 8 {
                            let ty = u32::from_be_bytes([d[0], d[1], d[2], d[3]]) & 0xff_ffff;
                            let img = &d[8..];
                            let codec = match ty {
                                14 => Some(CodecId::Png),
                                27 => Some(CodecId::Bmp),
                                13 => Some(CodecId::Mjpeg),
                                _ if img.starts_with(&[0x89, b'P', b'N', b'G']) => Some(CodecId::Png),
                                _ if img.starts_with(&[0xff, 0xd8]) => Some(CodecId::Mjpeg),
                                _ => None,
                            };
                            if let Some(c) = codec {
                                self.cover = Some((c, img.to_vec()));
                            }
                        }
                    }
                }
                continue;
            }
            let mut key: Option<String> = None;
            let mut value: Option<String> = None;
            if &tag == b"----" {
                for (t, b, _) in boxes(item) {
                    match &t {
                        b"name" if b.len() >= 4 => key = Some(String::from_utf8_lossy(&b[4..]).into_owned()),
                        b"data" => value = data_value(&tag, b),
                        _ => {}
                    }
                }
            } else {
                let idx = u32::from_be_bytes(tag) as usize;
                key = if !keys.is_empty() && idx >= 1 && idx <= keys.len() {
                    let k = keys[idx - 1].as_str();
                    Some(k.strip_prefix("com.apple.quicktime.").unwrap_or(k).to_string())
                } else {
                    ilst_key(&tag).map(|s| s.to_string())
                };
                value = boxes(item).find(|(t, _, _)| t == b"data").and_then(|(_, b, _)| data_value(&tag, b));
            }
            if let (Some(k), Some(v)) = (key, value) {
                if !k.is_empty() && !v.is_empty() {
                    tags.set(k, v);
                }
            }
        }
    }

    fn parse_chpl(&mut self, b: &[u8]) {
        let mut r = Rd::new(b);
        let Ok((version, _)) = r.full() else { return };
        if version == 1 {
            let _ = r.skip(4);
        }
        let Ok(n) = r.u8() else { return };
        let mut list = Vec::new();
        for _ in 0..n {
            let Ok(start) = r.u64() else { break };
            let Ok(len) = r.u8() else { break };
            let Ok(t) = r.bytes(len as usize) else { break };
            list.push(Chapter {
                start_us: (start / 10).min(i64::MAX as u64) as i64,
                end_us: 0,
                title: String::from_utf8_lossy(t).into_owned(),
            });
        }
        for i in 0..list.len() {
            list[i].end_us = if i + 1 < list.len() { list[i + 1].start_us } else { list[i].start_us };
        }
        if !list.is_empty() {
            self.chapters = list;
        }
    }

    // -----------------------------------------------------------------------------
    // fragments
    // -----------------------------------------------------------------------------

    fn parse_moof(&mut self, moof: &[u8], moof_pos: u64) {
        // On a pipe nothing can be revisited: forget what has been delivered.
        if !self.input.is_seekable() && self.tracks.iter().all(|t| t.cur >= t.samples.len()) {
            for t in &mut self.tracks {
                if t.inline.is_none() {
                    t.samples.clear();
                    t.cur = 0;
                }
            }
        }
        let mut prev_end = moof_pos;
        let mut first = true;
        for (tag, traf, _) in boxes(moof) {
            if &tag != b"traf" {
                continue;
            }
            let Some(tfhd) = find(traf, b"tfhd") else { continue };
            let mut r = Rd::new(tfhd);
            let Ok((_, flags)) = r.full() else { continue };
            let Ok(id) = r.u32() else { continue };
            let Some(track) = self.tracks.iter_mut().find(|t| t.track_id == id && t.inline.is_none()) else { continue };
            let mut base = if flags & 0x20000 != 0 || first { moof_pos } else { prev_end };
            first = false;
            let mut def = track.trex;
            if flags & 0x1 != 0 {
                base = r.u64().unwrap_or(base);
            }
            if flags & 0x2 != 0 {
                let _ = r.u32();
            }
            if flags & 0x8 != 0 {
                def.duration = r.u32().unwrap_or(def.duration);
            }
            if flags & 0x10 != 0 {
                def.size = r.u32().unwrap_or(def.size);
            }
            if flags & 0x20 != 0 {
                def.flags = r.u32().unwrap_or(def.flags);
            }
            if let Some(tfdt) = find(traf, b"tfdt") {
                let mut r = Rd::new(tfdt);
                if let Ok((v, _)) = r.full() {
                    let t = if v == 1 { r.u64().ok() } else { r.u32().ok().map(|v| v as u64) };
                    if let Some(t) = t {
                        track.next_dts = t.min(i64::MAX as u64) as i64;
                    }
                }
            }
            let mut offset = base;
            for (t, trun, _) in boxes(traf) {
                if &t != b"trun" {
                    continue;
                }
                let mut r = Rd::new(trun);
                let Ok((_, tf)) = r.full() else { continue };
                let Ok(count) = r.u32() else { continue };
                if tf & 0x1 != 0 {
                    let Ok(off) = r.i32() else { continue };
                    offset = base.wrapping_add(off as i64 as u64);
                }
                let first_flags = if tf & 0x4 != 0 { r.u32().ok() } else { None };
                let per = [0x100u32, 0x200, 0x400, 0x800].iter().filter(|f| tf & **f != 0).count() * 4;
                let count = if per == 0 { count.min(1 << 20) as usize } else { (count as usize).min(r.left() / per) };
                if track.samples.try_reserve(count).is_err() {
                    break;
                }
                for i in 0..count {
                    let dur = if tf & 0x100 != 0 { r.u32().unwrap_or(0) } else { def.duration };
                    let size = if tf & 0x200 != 0 { r.u32().unwrap_or(0) } else { def.size };
                    let mut sf = if tf & 0x400 != 0 { r.u32().unwrap_or(0) } else { def.flags };
                    let cto = if tf & 0x800 != 0 { r.i32().unwrap_or(0) } else { 0 };
                    if i == 0 {
                        if let Some(f) = first_flags {
                            sf = f;
                        }
                    }
                    let key = track.is_audio || sf & 0x1_0000 == 0;
                    if cto < 0 {
                        track.frag_shift = track.frag_shift.max(-(cto as i64));
                    }
                    track.samples.push(Sample {
                        offset,
                        size,
                        duration: dur,
                        dts: track.next_dts.saturating_sub(track.time_offset),
                        cto,
                        key,
                    });
                    track.next_dts = track.next_dts.saturating_add(dur as i64);
                    offset = offset.wrapping_add(size as u64);
                    track.data_size += size as u64;
                    track.total_duration += dur as u64;
                    track.nb_samples += 1;
                }
            }
            prev_end = offset;
        }
    }

    // -----------------------------------------------------------------------------
    // reading
    // -----------------------------------------------------------------------------

    fn pick(&self) -> Option<usize> {
        let seekable = self.input.is_seekable();
        let mut best: Option<(usize, u64, i64)> = None;
        for (i, t) in self.tracks.iter().enumerate() {
            let Some(s) = t.samples.get(t.cur) else { continue };
            if t.inline.is_some() {
                return Some(i);
            }
            let dts = (s.dts as i128 * 1_000_000 / t.timescale as i128) as i64;
            let take = match best {
                None => true,
                Some((_, bpos, bdts)) => {
                    if !seekable {
                        s.offset < bpos
                    } else {
                        let diff = (bdts as i128 - dts as i128).abs();
                        (diff <= 1_000_000 && s.offset < bpos) || (diff > 1_000_000 && dts < bdts)
                    }
                }
            };
            if take {
                best = Some((i, s.offset, dts));
            }
        }
        best.map(|b| b.0)
    }
}

impl Demuxer for Mp4Demuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn chapters(&self) -> &[Chapter] {
        &self.chapters
    }
    fn tile_grids(&self) -> &[TileGrid] {
        &self.grids
    }
    fn duration(&self) -> Option<i64> {
        let us = |t: i64, s: &Stream| rescale(t, s.time_base, Rational::MICROS);
        let longest = self.streams.iter().filter_map(|s| s.duration.map(|d| us(d, s))).max();
        // From where the first picture or sound begins to where the last one ends, which is
        // longer than every stream where they begin apart.
        let span = {
            let timed = self
                .streams
                .iter()
                .filter(|s| matches!(s.media_type(), MediaType::Video | MediaType::Audio))
                .filter_map(|s| {
                    Some((us(s.start_time?, s), us(s.start_time?.saturating_add(s.duration.filter(|d| *d > 0)?), s)))
                });
            timed.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))).map(|(start, end)| end.saturating_sub(start))
        };
        let d = longest.max(span);
        match d {
            Some(d) if d > 0 => Some(d),
            _ if self.mehd_duration > 0 => Some(rescale(
                self.mehd_duration.min(i64::MAX as u64) as i64,
                Rational::new(1, self.movie_timescale as i64),
                Rational::MICROS,
            )),
            _ => None,
        }
    }

    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            let Some(ti) = self.pick() else {
                if self.fragmented && !self.scan_done {
                    self.step()?;
                    continue;
                }
                return Err(Error::Eof);
            };
            let t = &mut self.tracks[ti];
            let s = t.samples[t.cur];
            t.cur += 1;
            let tb = Rational::new(1, t.timescale as i64);
            let (mut data, pos) = if let Some(d) = &t.inline {
                (d.clone(), None)
            } else {
                self.input.seek(s.offset).map_err(|e| match e {
                    Error::Unsupported(_) => {
                        Error::unsupported("mp4: sample data is not in stream order; a seekable input is required")
                    }
                    e => e,
                })?;
                (self.input.read_vec(s.size as usize)?, Some(s.offset))
            };
            if t.is_wvtt {
                match wvtt_text(&data) {
                    Some(text) => data = text,
                    None => continue,
                }
            }
            return Ok(Packet {
                stream_index: ti,
                data,
                pts: Some(t.pts(&s)),
                dts: Some(s.dts),
                discard: t.shown.is_some_and(|(start, end)| t.pts(&s) < start || t.pts(&s) >= end),
                duration: s.duration as i64,
                time_base: tb,
                key: s.key,
                pos,
                ..Default::default()
            });
        }
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        self.seek_to(ts_us, false)
    }

    fn seek_any(&mut self, ts_us: i64) -> Result<()> {
        self.seek_to(ts_us, true)
    }
}

impl Mp4Demuxer {
    /// `any`: stay at the sample at the position, even if it is no key frame.
    fn seek_to(&mut self, ts_us: i64, any: bool) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("cannot seek in a non-seekable mp4 input"));
        }
        // Reference: first video track that has samples, else the first track with samples.
        let usable = |i: &usize| !self.tracks[*i].samples.is_empty() && self.tracks[*i].inline.is_none();
        let reference = (0..self.tracks.len())
            .filter(usable)
            .find(|i| self.streams[*i].params.is_video())
            .or_else(|| (0..self.tracks.len()).find(usable));
        let Some(ri) = reference else { return Ok(()) };
        let t = &self.tracks[ri];
        let target =
            fffmpeg_core::rational::rescale_floor(ts_us, Rational::MICROS, Rational::new(1, t.timescale as i64));
        // ffmpeg's `-seek2any` compares with decode times counted from the first sample
        let target = if any { target + t.samples[0].dts.min(0) } else { target };
        // Last sample whose dts <= target, then walk back to a key frame presented at or before the target.
        let mut i = t.samples.partition_point(|s| s.dts <= target).saturating_sub(1);
        // B-frames: a sample decoded slightly later may still be presented before the target; that
        // never moves the key frame choice forward, so walking back is enough.
        while !any && i > 0 && !(t.samples[i].key && t.pts(&t.samples[i]) <= target) {
            i -= 1;
        }
        if !any && !t.samples[i].key {
            if let Some(k) = t.samples.iter().position(|s| s.key) {
                i = k;
            }
        }
        let ref_us = rescale(t.samples[i].dts, Rational::new(1, t.timescale as i64), Rational::MICROS);
        for (ti, t) in self.tracks.iter_mut().enumerate() {
            if t.inline.is_some() {
                t.cur = t.samples.len();
                continue;
            }
            if ti == ri {
                t.cur = i;
                continue;
            }
            if t.samples.is_empty() {
                continue;
            }
            let target = rescale(ref_us, Rational::MICROS, Rational::new(1, t.timescale as i64));
            let mut j = t.samples.partition_point(|s| s.dts <= target).saturating_sub(1);
            while !any && j > 0 && !t.samples[j].key {
                j -= 1;
            }
            t.cur = j;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// trak parsing
// ---------------------------------------------------------------------------------

fn parse_trak(trak: &[u8], is_qt: bool) -> Trak {
    let mut t = Trak { timescale: 1, enabled: true, ..Default::default() };
    t.matrix = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000];
    for (tag, body, _) in boxes(trak) {
        match &tag {
            b"tkhd" => {
                let mut r = Rd::new(body);
                let Ok((v, flags)) = r.full() else { continue };
                t.enabled = flags & 1 != 0;
                let _ = r.skip(if v == 1 { 16 } else { 8 });
                t.track_id = r.u32().unwrap_or(0);
                let _ = r.skip(if v == 1 { 12 } else { 8 });
                let _ = r.skip(16);
                for m in t.matrix.iter_mut() {
                    if let Ok(x) = r.i32() {
                        *m = x;
                    }
                }
                t.tk_width = r.u32().unwrap_or(0);
                t.tk_height = r.u32().unwrap_or(0);
            }
            b"edts" => {
                if let Some(elst) = find(body, b"elst") {
                    let mut r = Rd::new(elst);
                    let Ok((v, _)) = r.full() else { continue };
                    let n = r.u32().unwrap_or(0);
                    for _ in 0..n.min(65536) {
                        let e = if v == 1 {
                            match (r.u64(), r.u64()) {
                                (Ok(d), Ok(m)) => (d, m as i64),
                                _ => break,
                            }
                        } else {
                            match (r.u32(), r.i32()) {
                                (Ok(d), Ok(m)) => (d as u64, m as i64),
                                _ => break,
                            }
                        };
                        if r.skip(4).is_err() {
                            break;
                        }
                        t.elst.push(e);
                    }
                }
            }
            b"tref" => {
                let ids = |b: &[u8]| -> Vec<u32> {
                    b.chunks_exact(4).take(16).map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]])).collect()
                };
                if let Some(chap) = find(body, b"chap") {
                    t.chap_refs = ids(chap);
                }
                if let Some(tmcd) = find(body, b"tmcd") {
                    t.tmcd_refs = ids(tmcd);
                }
            }
            b"udta" => {
                if let Some(name) = find(body, b"name") {
                    let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
                    t.name = String::from_utf8_lossy(&name[..end.min(1024)]).into_owned();
                }
                for kind in boxes(body).filter(|(ty, _, _)| ty == b"kind").filter_map(|(_, b, _)| b.get(4..)) {
                    let mut text = kind.split(|c| *c == 0);
                    if text.next() != Some(DASH_ROLES.as_bytes()) {
                        continue;
                    }
                    let role = text.next().unwrap_or_default();
                    for (_, flags) in ROLE_NAMES.iter().filter(|(r, _)| r.as_bytes() == role) {
                        for f in *flags {
                            t.kinds.set(f, true);
                        }
                    }
                }
            }
            b"mdia" => parse_mdia(body, &mut t, is_qt),
            _ => {}
        }
    }
    t
}

fn parse_mdia(mdia: &[u8], t: &mut Trak, is_qt: bool) {
    // hdlr must be known before stsd is interpreted.
    if let Some(h) = find(mdia, b"hdlr") {
        if h.len() >= 12 {
            t.handler = [h[8], h[9], h[10], h[11]];
            if h.len() > 24 {
                let mut name = &h[24..];
                // QuickTime stores a Pascal string, ISO a C string.
                if is_qt && !name.is_empty() && name[0] as usize == name.len() - 1 {
                    name = &name[1..];
                }
                let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
                t.handler_name = String::from_utf8_lossy(&name[..end]).into_owned();
            }
        }
    }
    for (tag, body, _) in boxes(mdia) {
        match &tag {
            b"mdhd" => {
                let mut r = Rd::new(body);
                let Ok((v, _)) = r.full() else { continue };
                if v == 1 {
                    t.creation_time = r.u64().unwrap_or(0);
                    let _ = r.skip(8);
                    t.timescale = r.u32().unwrap_or(1);
                    t.duration = r.u64().unwrap_or(0);
                    if t.duration == u64::MAX {
                        t.duration = 0;
                    }
                } else {
                    t.creation_time = r.u32().unwrap_or(0) as u64;
                    let _ = r.skip(4);
                    t.timescale = r.u32().unwrap_or(1);
                    let d = r.u32().unwrap_or(0);
                    t.duration = if d == u32::MAX { 0 } else { d as u64 };
                }
                // QuickTime's "unspecified" (0x7fff) is no language at all; the packed
                // ISO `und` is one, and ffprobe shows it.
                let code = r.u16().unwrap_or(0x7fff);
                t.language = match codec::language_from_code(code) {
                    // A Macintosh code without a name, or "unspecified".
                    l if l == "und" && code != 0x55c4 => String::new(),
                    l => l,
                };
            }
            b"minf" => {
                if let Some(stbl) = find(body, b"stbl") {
                    parse_stbl(stbl, t, is_qt);
                }
            }
            _ => {}
        }
    }
}

/// Read a table header: (version, flags, entry count clamped to what fits).
fn table<'a>(body: &'a [u8], entry: usize) -> Option<(Rd<'a>, u8, usize)> {
    let mut r = Rd::new(body);
    let (v, _) = r.full().ok()?;
    let n = r.u32().ok()? as usize;
    let n = n.min(r.left() / entry.max(1));
    Some((r, v, n))
}

fn parse_stbl(stbl: &[u8], t: &mut Trak, is_qt: bool) {
    for (tag, body, _) in boxes(stbl) {
        match &tag {
            b"stsd" => {
                let mut r = Rd::new(body);
                let Ok((version, _)) = r.full() else { continue };
                let _ = r.u32();
                for (fourcc, entry, _) in boxes(r.rest()) {
                    if let Some(e) = parse_sample_entry(&t.handler, fourcc, entry, is_qt, version) {
                        t.stsd = Some(e);
                        break;
                    }
                }
            }
            b"stts" => {
                if let Some((mut r, _, n)) = table(body, 8) {
                    t.stts = (0..n).map(|_| (r.u32().unwrap_or(0), r.u32().unwrap_or(0))).collect();
                }
            }
            b"ctts" => {
                if let Some((mut r, _, n)) = table(body, 8) {
                    t.ctts = (0..n).map(|_| (r.u32().unwrap_or(0), r.i32().unwrap_or(0))).collect();
                }
            }
            b"stsc" => {
                if let Some((mut r, _, n)) = table(body, 12) {
                    t.stsc = (0..n)
                        .map(|_| {
                            let e = (r.u32().unwrap_or(0), r.u32().unwrap_or(0));
                            let _ = r.u32();
                            e
                        })
                        .collect();
                }
            }
            b"stsz" => {
                let mut r = Rd::new(body);
                if r.skip(4).is_err() {
                    continue;
                }
                t.sample_size = r.u32().unwrap_or(0);
                t.sample_count = r.u32().unwrap_or(0);
                if t.sample_size == 0 {
                    let n = (t.sample_count as usize).min(r.left() / 4);
                    t.sample_count = n as u32;
                    t.sizes = (0..n).map(|_| r.u32().unwrap_or(0)).collect();
                }
            }
            b"stz2" => {
                let mut r = Rd::new(body);
                if r.skip(7).is_err() {
                    continue;
                }
                let field = r.u8().unwrap_or(8);
                let count = r.u32().unwrap_or(0) as usize;
                t.sample_size = 0;
                match field {
                    4 => {
                        let n = count.min(r.left() * 2);
                        let d = r.rest();
                        t.sizes = (0..n)
                            .map(|i| if i % 2 == 0 { (d[i / 2] >> 4) as u32 } else { (d[i / 2] & 15) as u32 })
                            .collect();
                    }
                    8 => {
                        let n = count.min(r.left());
                        t.sizes = (0..n).map(|_| r.u8().unwrap_or(0) as u32).collect();
                    }
                    16 => {
                        let n = count.min(r.left() / 2);
                        t.sizes = (0..n).map(|_| r.u16().unwrap_or(0) as u32).collect();
                    }
                    _ => {}
                }
                t.sample_count = t.sizes.len() as u32;
            }
            b"stco" => {
                if let Some((mut r, _, n)) = table(body, 4) {
                    t.chunk_offsets = (0..n).map(|_| r.u32().unwrap_or(0) as u64).collect();
                }
            }
            b"co64" => {
                if let Some((mut r, _, n)) = table(body, 8) {
                    t.chunk_offsets = (0..n).map(|_| r.u64().unwrap_or(0)).collect();
                }
            }
            b"stss" => {
                if let Some((mut r, _, n)) = table(body, 4) {
                    t.stss = Some((0..n).map(|_| r.u32().unwrap_or(0)).collect());
                }
            }
            _ => {}
        }
    }
}

/// Turn the sample tables into a flat index. Returns (samples, dts shift, total media duration).
fn build_index(t: &Trak, time_offset: i64, fixed_audio: bool) -> Result<(Vec<Sample>, i64, u64)> {
    let total_duration: u64 = t.stts.iter().fold(0u64, |a, &(c, d)| a.saturating_add(c as u64 * d as u64));
    if t.chunk_offsets.is_empty() || t.stsc.is_empty() {
        return Ok((Vec::new(), 0, total_duration));
    }
    let is_audio = t.stsd.as_ref().is_some_and(|e| e.params.is_audio());
    let entry = t.stsd.as_ref();
    // Negative composition offsets: shift decode times so that dts <= pts.
    let dts_shift = t.ctts.iter().map(|&(_, o)| -(o as i64)).max().unwrap_or(0).max(0);
    let base = 0i64.saturating_sub(time_offset).saturating_sub(dts_shift);
    let mut out: Vec<Sample> = Vec::new();
    let nchunks = t.chunk_offsets.len();

    // Uncompressed / fixed frame audio stored as one "sample" per PCM frame: deliver
    // packets of up to 1024 frames per chunk.
    if is_audio && t.stts.len() == 1 && t.stts[0].1 == 1 && t.sample_size > 0 {
        let Some(e) = entry else { return Ok((Vec::new(), 0, total_duration)) };
        let (spf, bpf) = if e.samples_per_frame > 1 && e.bytes_per_frame > 0 {
            (e.samples_per_frame as u64, e.bytes_per_frame as u64)
        } else if fixed_audio && e.params.block_align > 0 {
            (1, e.params.block_align as u64)
        } else {
            (1, t.sample_size as u64)
        };
        let mut dts = 0u64;
        let mut left_total = t.sample_count as u64;
        let mut si = 0usize;
        for (ci, &chunk_off) in t.chunk_offsets.iter().enumerate() {
            while si + 1 < t.stsc.len() && (t.stsc[si + 1].0 as usize) <= ci + 1 {
                si += 1;
            }
            let mut left = (t.stsc[si].1 as u64).min(left_total);
            left_total -= left;
            let mut off = chunk_off;
            while left > 0 {
                let n = if spf >= 160 {
                    spf
                } else if spf > 1 {
                    ((1024 / spf) * spf).min(left)
                } else {
                    left.min(1024)
                };
                let frames = n.div_ceil(spf);
                let size = frames.saturating_mul(bpf);
                if size > u32::MAX as u64 {
                    return Err(Error::invalid("audio chunk too large"));
                }
                out.push(Sample {
                    offset: off,
                    size: size as u32,
                    duration: n as u32,
                    dts: base.saturating_add(dts as i64),
                    cto: 0,
                    key: true,
                });
                off = off.saturating_add(size);
                dts += n;
                left -= n.min(left);
            }
            if left_total == 0 {
                break;
            }
        }
        return Ok((out, dts_shift, total_duration));
    }

    let count = t.sample_count as usize;
    out.try_reserve_exact(count.min(1 << 28)).map_err(|_| Error::invalid("sample table too large"))?;
    let mut stts_i = 0usize;
    let mut stts_left = t.stts.first().map_or(0, |e| e.0);
    let mut ctts_i = 0usize;
    let mut ctts_left = t.ctts.first().map_or(0, |e| e.0);
    let mut stss_i = 0usize;
    let mut dts = 0i64;
    let mut n = 0usize;
    let mut si = 0usize;
    'chunks: for ci in 0..nchunks {
        while si + 1 < t.stsc.len() && (t.stsc[si + 1].0 as usize) <= ci + 1 {
            si += 1;
        }
        let mut off = t.chunk_offsets[ci];
        for _ in 0..t.stsc[si].1 {
            if n >= count {
                break 'chunks;
            }
            let size = if t.sample_size > 0 { t.sample_size } else { t.sizes.get(n).copied().unwrap_or(0) };
            while stts_left == 0 && stts_i + 1 < t.stts.len() {
                stts_i += 1;
                stts_left = t.stts[stts_i].0;
            }
            let duration = if stts_left > 0 {
                stts_left -= 1;
                t.stts[stts_i].1
            } else {
                0
            };
            while ctts_left == 0 && ctts_i + 1 < t.ctts.len() {
                ctts_i += 1;
                ctts_left = t.ctts[ctts_i].0;
            }
            let cto = if ctts_left > 0 {
                ctts_left -= 1;
                t.ctts[ctts_i].1
            } else {
                0
            };
            let key = match &t.stss {
                None => true,
                Some(list) => {
                    while stss_i < list.len() && (list[stss_i] as usize) < n + 1 {
                        stss_i += 1;
                    }
                    stss_i < list.len() && list[stss_i] as usize == n + 1
                }
            };
            if out.len() == out.capacity() {
                out.try_reserve(1 << 16).map_err(|_| Error::invalid("sample table too large"))?;
            }
            out.push(Sample {
                offset: off,
                size,
                duration,
                dts: base.saturating_add(dts),
                cto: (cto as i64 + dts_shift).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                key,
            });
            // A broken duration (> 2^31) must not wreck later timestamps.
            dts = dts.saturating_add(if duration > i32::MAX as u32 { 1 } else { duration as i64 });
            off = off.saturating_add(size as u64);
            n += 1;
        }
    }
    Ok((out, dts_shift, total_duration))
}

// ---------------------------------------------------------------------------------
// sample entries
// ---------------------------------------------------------------------------------

fn fourcc_le(t: [u8; 4]) -> u32 {
    u32::from_le_bytes(t)
}

fn video_codec(fourcc: &[u8; 4]) -> CodecId {
    match fourcc {
        b"avc1" | b"avc3" | b"avc2" | b"avc4" | b"AVC1" | b"ai5p" | b"ai5q" | b"ai12" | b"ai13" | b"ai15" | b"ai16"
        | b"ai1p" | b"ai1q" => CodecId::H264,
        b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" => CodecId::Hevc,
        b"vvc1" | b"vvi1" => CodecId::Vvc,
        b"av01" | b"dav1" => CodecId::Av1,
        b"vp09" => CodecId::Vp9,
        b"vp08" => CodecId::Vp8,
        b"mp4v" | b"MP4V" | b"FMP4" | b"XVID" | b"DIVX" | b"xvid" | b"DX50" | b"3IV2" => CodecId::Mpeg4,
        b"jpeg" | b"mjpa" | b"mjpg" | b"MJPG" | b"AVDJ" | b"dmb1" | b"JPEG" => CodecId::Mjpeg,
        b"png " | b"MNG " => CodecId::Png,
        b"apcn" | b"apch" | b"apcs" | b"apco" | b"ap4h" | b"ap4x" => CodecId::ProRes,
        b"raw " | b"2vuy" | b"yuv2" | b"yuvs" | b"UYVY" | b"YUY2" => CodecId::RawVideo,
        b"s263" | b"h263" | b"H263" => CodecId::H263,
        b"mp1v" | b"m1v " | b"m1v1" | b"mpeg" => CodecId::Mpeg1Video,
        b"mp2v"
        | b"m2v1"
        | b"hdv1"
        | b"hdv2"
        | b"hdv3"
        | [b'x', b'd', b'v' | b'5', _]
        | b"mx5p"
        | b"mx5n"
        | b"mx3p"
        | b"mx3n"
        | b"mx4p"
        | b"mx4n" => CodecId::Mpeg2Video,
        b"dvc " | b"dvcp" | b"dvpp" | b"dv5n" | b"dv5p" | b"dvh2" | b"dvh3" | b"dvh5" | b"dvh6" | b"dvhp" | b"dvhq" => {
            CodecId::DvVideo
        }
        b"rle " => CodecId::Qtrle,
        b"cvid" => CodecId::Cinepak,
        b"AVdn" | b"AVdh" => CodecId::DnxHd,
        b"FFV1" => CodecId::Ffv1,
        b"gif " => CodecId::Gif,
        b"tiff" => CodecId::Tiff,
        b"tga " => CodecId::Tga,
        b"WRLE" => CodecId::Bmp,
        b"vc-1" => CodecId::Vc1,
        b"XiTh" => CodecId::Theora,
        _ => CodecId::Unknown,
    }
}

fn audio_codec(fourcc: &[u8; 4]) -> CodecId {
    match fourcc {
        b"mp4a" => CodecId::Aac,
        b".mp3" | b"mp3 " | [b'm', b's', 0, 0x55] => CodecId::Mp3,
        b".mp2" | [b'm', b's', 0, 0x50] => CodecId::Mp2,
        b".mp1" => CodecId::Mp1,
        b"alac" => CodecId::Alac,
        b"fLaC" => CodecId::Flac,
        b"Opus" => CodecId::Opus,
        b"ac-3" | b"sac3" => CodecId::Ac3,
        b"ec-3" => CodecId::Eac3,
        b"dtsc" | b"dtsh" | b"dtsl" | b"dtse" | b"DTS " => CodecId::Dts,
        b"mlpa" => CodecId::TrueHd,
        b"sowt" => CodecId::PcmS16le,
        b"twos" => CodecId::PcmS16be,
        b"raw " | b"NONE" => CodecId::PcmU8,
        b"in24" => CodecId::PcmS24be,
        b"in32" => CodecId::PcmS32be,
        b"fl32" => CodecId::PcmF32be,
        b"fl64" => CodecId::PcmF64be,
        b"lpcm" | b"ipcm" => CodecId::PcmS16be,
        b"fpcm" => CodecId::PcmF32be,
        b"ulaw" => CodecId::PcmMulaw,
        b"alaw" => CodecId::PcmAlaw,
        b"samr" => CodecId::AmrNb,
        b"sawb" => CodecId::AmrWb,
        b"ima4" => CodecId::AdpcmImaQt,
        b"agsm" => CodecId::Gsm,
        b"spex" => CodecId::Speex,
        [b'm', b's', 0, 0x11] => CodecId::AdpcmImaWav,
        [b'm', b's', 0, 0x02] => CodecId::AdpcmMs,
        _ => CodecId::Unknown,
    }
}

fn pcm_sample_format(id: CodecId) -> Option<SampleFormat> {
    use CodecId::*;
    Some(match id {
        PcmU8 => SampleFormat::U8,
        PcmS8 | PcmS16le | PcmS16be | PcmU16le | PcmU16be | PcmAlaw | PcmMulaw => SampleFormat::S16,
        PcmS24le | PcmS24be | PcmS32le | PcmS32be => SampleFormat::S32,
        PcmF32le | PcmF32be => SampleFormat::F32,
        PcmF64le | PcmF64be => SampleFormat::F64,
        _ => return None,
    })
}

fn parse_sample_entry(handler: &[u8; 4], fourcc: [u8; 4], body: &[u8], is_qt: bool, stsd_version: u8) -> Option<Entry> {
    match handler {
        b"vide" | b"pict" | b"auxv" => parse_video_entry(fourcc, body),
        b"soun" => parse_audio_entry(fourcc, body, is_qt, stsd_version),
        b"sbtl" | b"subt" | b"text" | b"subp" | b"clcp" => {
            let (codec, media) = match &fourcc {
                b"tx3g" | b"text" => (CodecId::MovText, MediaType::Subtitle),
                b"wvtt" => (CodecId::WebVtt, MediaType::Subtitle),
                b"mp4s" => (CodecId::DvdSubtitle, MediaType::Subtitle),
                _ => (CodecId::BinData, MediaType::Data),
            };
            let mut params = CodecParameters::new(codec);
            params.media_type = media;
            params.codec_tag = fourcc_le(fourcc);
            let mut bitrate_known = false;
            if codec == CodecId::MovText && body.len() > 8 {
                params.extradata = body[8..].to_vec();
                // A bit rate box may close the description.
                let n = body.len();
                if n >= 28 && &body[n - 16..n - 12] == b"btrt" {
                    params.bit_rate = u32::from_be_bytes([body[n - 4], body[n - 3], body[n - 2], body[n - 1]]) as u64;
                    bitrate_known = params.bit_rate > 0;
                }
            }
            if codec == CodecId::DvdSubtitle && body.len() > 8 {
                if let Some(esds) = find(&body[8..], b"esds") {
                    if let Ok(e) = parse_esds(esds) {
                        params.extradata = e.dsi;
                    }
                }
            }
            Some(Entry {
                params,
                samples_per_frame: 0,
                bytes_per_frame: 0,
                bitrate_known,
                is_wvtt: codec == CodecId::WebVtt,
                vendor: None,
                compressor: String::new(),
                tmcd: None,
            })
        }
        b"tmcd" => {
            let mut params = CodecParameters::new(CodecId::Timecode);
            params.codec_tag = fourcc_le(fourcc);
            // reserved(6) dref(2) reserved(4) flags(4) time scale(4) frame duration(4) fps(1)
            let tmcd = (body.len() >= 25).then(|| (body[15] & 1 != 0, body[24] as u32));
            Some(Entry {
                params,
                samples_per_frame: 0,
                bytes_per_frame: 0,
                bitrate_known: false,
                is_wvtt: false,
                vendor: None,
                compressor: String::new(),
                tmcd,
            })
        }
        _ => None,
    }
}

/// The numbers of a `colr` box (`None`: an ICC profile).
fn parse_colr(b: &[u8]) -> Option<ColorInfo> {
    let ty = b.get(..4).filter(|t| b.len() >= 10 && (*t == b"nclx" || *t == b"nclc"))?;
    let mut c = ColorInfo::UNSPECIFIED;
    c.primaries = u16::from_be_bytes([b[4], b[5]]).min(255) as u8;
    c.transfer = u16::from_be_bytes([b[6], b[7]]).min(255) as u8;
    c.matrix = match u16::from_be_bytes([b[8], b[9]]) {
        1 => ColorMatrix::Bt709,
        5 => ColorMatrix::Bt601,
        6 => ColorMatrix::Smpte170m,
        9 | 10 => ColorMatrix::Bt2020,
        _ => ColorMatrix::Unspecified,
    };
    if ty == b"nclx" && b.len() >= 11 {
        c.range = if b[10] & 0x80 != 0 { ColorRange::Full } else { ColorRange::Limited };
    }
    Some(c)
}

fn parse_video_entry(fourcc: [u8; 4], body: &[u8]) -> Option<Entry> {
    let mut r = Rd::new(body);
    r.skip(24).ok()?;
    let width = r.u16().ok()? as usize;
    let height = r.u16().ok()? as usize;
    r.skip(46).ok()?;
    let depth = r.u16().ok()?;
    r.skip(2).ok()?;
    let mut codec = video_codec(&fourcc);
    let mut p = CodecParameters::new(codec);
    p.media_type = MediaType::Video;
    p.width = width;
    p.height = height;
    p.codec_tag = fourcc_le(fourcc);
    let mut bitrate_known = false;
    for (tag, b, _) in boxes(r.rest()) {
        match &tag {
            b"avcC" | b"hvcC" | b"av1C" | b"vvcC" | b"glbl" => {
                p.extradata = if &tag == b"vvcC" && b.len() > 4 { b[4..].to_vec() } else { b.to_vec() };
                if &tag == b"avcC" && b.len() >= 4 {
                    p.profile = Some(b[1] as i32);
                    p.level = Some(b[3] as i32);
                }
            }
            b"esds" => {
                if let Ok(e) = parse_esds(b) {
                    let c = codec::codec_from_object_type(e.object_type);
                    if c != CodecId::Unknown && c.media_type() == MediaType::Video {
                        codec = c;
                    }
                    if e.avg_bitrate > 0 {
                        p.bit_rate = e.avg_bitrate as u64;
                        bitrate_known = true;
                    }
                    p.extradata = e.dsi;
                }
            }
            b"pasp" if b.len() >= 8 => {
                let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                let v = u32::from_be_bytes([b[4], b[5], b[6], b[7]]);
                if h > 0 && v > 0 {
                    p.sar = Rational::new(h as i64, v as i64).reduced();
                }
            }
            b"colr" => {
                if let Some(c) = parse_colr(b) {
                    p.color = c;
                }
            }
            b"btrt" if b.len() >= 12 => {
                let avg = u32::from_be_bytes([b[8], b[9], b[10], b[11]]);
                if avg > 0 {
                    p.bit_rate = avg as u64;
                    bitrate_known = true;
                }
            }
            b"mdcv" => p.hdr.mastering = Mastering::parse(b),
            b"clli" => _ = p.hdr.sei(144, b),
            b"dvcC" | b"dvvC" | b"dvwC" => p.hdr.dovi = b.get(..5).and_then(|b| b.try_into().ok()),
            _ => {}
        }
    }
    p.codec_id = codec;
    p.media_type = MediaType::Video;
    if codec == CodecId::RawVideo {
        p.pix_fmt = match (&fourcc, depth) {
            (b"2vuy", _) | (b"UYVY", _) => Some(PixelFormat::Uyvy422),
            (b"yuvs", _) | (b"YUY2", _) => Some(PixelFormat::Yuyv422),
            (b"raw ", 24) => Some(PixelFormat::Rgb24),
            (b"raw ", 32) => Some(PixelFormat::Argb),
            (b"raw ", 40) => Some(PixelFormat::Gray8),
            _ => None,
        };
        if &fourcc == b"yuv2" {
            // Signed chroma variant: no matching pixel format.
            p.codec_id = CodecId::Unknown;
        }
    }
    // Compressor name: a Pascal string in a 32 byte field.
    let compressor = body.get(42..74).map_or(String::new(), |c| {
        let n = (c[0] as usize).min(31);
        String::from_utf8_lossy(&c[1..1 + n]).trim_end_matches('\0').to_string()
    });
    Some(Entry {
        params: p,
        samples_per_frame: 0,
        bytes_per_frame: 0,
        bitrate_known,
        is_wvtt: false,
        vendor: body.get(12..16).map(|v| [v[0], v[1], v[2], v[3]]),
        compressor,
        tmcd: None,
    })
}

fn parse_audio_entry(fourcc: [u8; 4], body: &[u8], is_qt: bool, stsd_version: u8) -> Option<Entry> {
    let mut r = Rd::new(body);
    r.skip(8).ok()?;
    let version = r.u16().ok()?;
    r.skip(6).ok()?;
    let mut channels = r.u16().ok()? as u32;
    let mut bits = r.u16().ok()? as u32;
    let compression_id = r.i16().ok()?;
    r.skip(2).ok()?;
    let mut rate = r.u32().ok()? >> 16;
    let mut samples_per_frame = 0u32;
    let mut bytes_per_frame = 0u32;
    let mut lpcm_flags = None;
    let qt_ext = version > 0 && (is_qt || stsd_version == 0);
    if qt_ext && version == 1 {
        samples_per_frame = r.u32().ok()?;
        r.skip(4).ok()?;
        bytes_per_frame = r.u32().ok()?;
        r.skip(4).ok()?;
    } else if qt_ext && version == 2 {
        r.skip(4).ok()?;
        let b = r.bytes(8).ok()?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        let f = f64::from_be_bytes(a);
        if f.is_finite() && f >= 1.0 && f < 4e9 {
            rate = f as u32;
        }
        channels = r.u32().ok()?;
        r.skip(4).ok()?;
        bits = r.u32().ok()?;
        lpcm_flags = Some(r.u32().ok()?);
        bytes_per_frame = r.u32().ok()?;
        samples_per_frame = r.u32().ok()?;
    }
    let mut codec = audio_codec(&fourcc);
    let mut p = CodecParameters::new(codec);
    p.media_type = MediaType::Audio;
    p.codec_tag = fourcc_le(fourcc);
    let mut bitrate_known = false;
    let mut little_endian = false;
    let mut pcmc: Option<(bool, u8)> = None;
    // `wave` nests another level of boxes (QuickTime).
    let rest = r.rest();
    let mut pending: Vec<([u8; 4], &[u8])> = Vec::new();
    for (tag, b, _) in boxes(rest) {
        if &tag == b"wave" {
            pending.extend(boxes(b).map(|(t, b, _)| (t, b)));
        } else {
            pending.push((tag, b));
        }
    }
    for (tag, b) in pending {
        match &tag {
            b"esds" => {
                if let Ok(e) = parse_esds(b) {
                    let c = codec::codec_from_object_type(e.object_type);
                    if c != CodecId::Unknown && c.media_type() == MediaType::Audio {
                        codec = c;
                    }
                    if e.avg_bitrate > 0 {
                        p.bit_rate = e.avg_bitrate as u64;
                        bitrate_known = true;
                    }
                    if codec == CodecId::Aac || !matches!(codec, CodecId::Mp3 | CodecId::Mp2 | CodecId::Mp1) {
                        p.extradata = e.dsi;
                    }
                }
            }
            b"enda" if b.len() >= 2 => little_endian = b[1] == 1 || b[0] == 1,
            b"alac" if b.len() >= 28 => {
                let mut x = Vec::with_capacity(b.len() + 8);
                x.extend_from_slice(&((b.len() + 8) as u32).to_be_bytes());
                x.extend_from_slice(b"alac");
                x.extend_from_slice(b);
                if b.len() >= 28 {
                    // config: frameLength(4) compat(1) bitDepth(1) pb mb kb channels(1) maxRun(2) maxFrame(4) avgBitrate(4) rate(4)
                    let c = &b[4..];
                    bits = c[5] as u32;
                    channels = c[9] as u32;
                    rate = u32::from_be_bytes([c[20], c[21], c[22], c[23]]);
                    p.frame_size = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
                }
                p.extradata = x;
            }
            b"dfLa" if b.len() >= 42 => {
                let si = &b[8..42];
                p.extradata = si.to_vec();
                rate = (u32::from_be_bytes([0, si[10], si[11], si[12]])) >> 4;
                channels = ((si[12] >> 1) & 7) as u32 + 1;
                bits = (((si[12] & 1) << 4) | (si[13] >> 4)) as u32 + 1;
            }
            b"dOps" => {
                if let Ok(h) = codec::opus_head_from_dops(b) {
                    channels = b[1] as u32;
                    rate = 48000;
                    p.initial_padding = codec::opus_pre_skip(&h);
                    p.extradata = h;
                }
            }
            b"dac3" => {
                if let Some((sr, ch, br)) = codec::parse_dac3(b) {
                    rate = sr;
                    channels = ch as u32;
                    if br > 0 {
                        p.bit_rate = br as u64;
                        bitrate_known = true;
                    }
                }
            }
            b"dec3" => {
                if let Some((sr, ch, br)) = codec::parse_dec3(b) {
                    rate = sr;
                    channels = ch as u32;
                    if br > 0 {
                        p.bit_rate = br as u64;
                        bitrate_known = true;
                    }
                }
            }
            b"pcmC" if b.len() >= 6 => pcmc = Some((b[4] & 1 != 0, b[5])),
            b"btrt" if b.len() >= 12 => {
                let avg = u32::from_be_bytes([b[8], b[9], b[10], b[11]]);
                if avg > 0 {
                    p.bit_rate = avg as u64;
                    bitrate_known = true;
                }
            }
            b"glbl" => p.extradata = b.to_vec(),
            _ => {}
        }
    }
    // Resolve the PCM flavour.
    use CodecId::*;
    codec = match &fourcc {
        b"twos" if bits == 8 => PcmS8,
        b"sowt" if bits == 8 => PcmS8,
        b"raw " | b"NONE" if bits == 16 => PcmS16be,
        b"in24" if little_endian => PcmS24le,
        b"in32" if little_endian => PcmS32le,
        b"fl32" if little_endian => PcmF32le,
        b"fl64" if little_endian => PcmF64le,
        b"lpcm" => {
            let f = lpcm_flags.unwrap_or(0x6);
            let (float, be) = (f & 1 != 0, f & 2 != 0);
            match (float, bits, be) {
                (true, 64, true) => PcmF64be,
                (true, 64, false) => PcmF64le,
                (true, _, true) => PcmF32be,
                (true, _, false) => PcmF32le,
                (false, 8, _) => {
                    if f & 4 != 0 {
                        PcmS8
                    } else {
                        PcmU8
                    }
                }
                (false, 24, true) => PcmS24be,
                (false, 24, false) => PcmS24le,
                (false, 32, true) => PcmS32be,
                (false, 32, false) => PcmS32le,
                (false, _, true) => PcmS16be,
                (false, _, false) => PcmS16le,
            }
        }
        b"ipcm" => {
            let (le, size) = pcmc.unwrap_or((false, bits as u8));
            match (size, le) {
                (24, true) => PcmS24le,
                (24, false) => PcmS24be,
                (32, true) => PcmS32le,
                (32, false) => PcmS32be,
                (_, true) => PcmS16le,
                (_, false) => PcmS16be,
            }
        }
        b"fpcm" => {
            let (le, size) = pcmc.unwrap_or((false, 32));
            match (size, le) {
                (64, true) => PcmF64le,
                (64, false) => PcmF64be,
                (_, true) => PcmF32le,
                (_, false) => PcmF32be,
            }
        }
        _ => codec,
    };
    if codec == Aac && !p.extradata.is_empty() {
        if let Ok(asc) = parse_asc(&p.extradata) {
            let sr = if asc.ext_sample_rate > 0 { asc.ext_sample_rate } else { asc.sample_rate };
            if sr > 0 {
                rate = sr;
            }
            if asc.channels > 0 {
                channels = asc.channels as u32;
            }
            p.channel_mask = fffmpeg_core::h26x::AacPce::of_config(&p.extradata).map_or(0, |c| c.mask);
            p.profile = Some(asc.object_type as i32 - 1);
            p.frame_size = if asc.ext_sample_rate > asc.sample_rate { 2048 } else { 1024 };
        }
    }
    if codec == AdpcmImaQt && samples_per_frame == 0 {
        samples_per_frame = 64;
        bytes_per_frame = 34u32.saturating_mul(channels);
    }
    let _ = compression_id;
    p.codec_id = codec;
    p.media_type = MediaType::Audio;
    p.sample_rate = rate;
    p.channels = channels.min(255) as u16;
    if let Some(pb) = codec.pcm_bits() {
        p.bits_per_sample = pb;
        p.block_align = pb / 8 * channels.min(255);
        p.sample_fmt = pcm_sample_format(codec);
        if rate > 0 {
            p.bit_rate = rate as u64 * p.block_align as u64 * 8;
            bitrate_known = true;
        }
    } else {
        p.bits_per_sample = if matches!(codec, Flac | Alac) { bits } else { 0 };
    }
    Some(Entry {
        params: p,
        samples_per_frame,
        bytes_per_frame,
        bitrate_known,
        is_wvtt: false,
        vendor: body.get(12..16).map(|v| [v[0], v[1], v[2], v[3]]),
        compressor: String::new(),
        tmcd: None,
    })
}

// ---------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------

/// Cue text of a WebVTT sample (`vttc`/`payl` boxes); `None` for empty cues.
fn wvtt_text(sample: &[u8]) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    for (tag, body, _) in boxes(sample) {
        if &tag == b"vttc" {
            if let Some(p) = find(body, b"payl") {
                if !out.is_empty() {
                    out.push(b'\n');
                }
                out.extend_from_slice(p);
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Seconds since 1904-01-01 → ISO 8601.
/// Four bytes the way ffmpeg prints a fourcc: anything unusual as `[n]`.
fn fourcc_text(v: [u8; 4]) -> String {
    let mut s = String::new();
    for c in v {
        if c.is_ascii_alphanumeric() || matches!(c, b'.' | b' ' | b'-' | b'_') {
            s.push(c as char);
        } else {
            s.push_str(&format!("[{c}]"));
        }
    }
    s
}

/// A frame number as `HH:MM:SS:FF` (`;FF` for drop frame counting).
fn timecode_text(frame: u32, fps: u32, drop: bool) -> String {
    let mut n = frame as u64;
    let fps = fps.max(1) as u64;
    if drop && (fps == 30 || fps == 60) {
        // Two (four at 60) frame numbers are skipped every minute, except every tenth.
        let d = fps / 15;
        let per_10min = fps * 600 - d * 9;
        let per_min = fps * 60 - d;
        let (tens, rest) = (n / per_10min, n % per_10min);
        n += d * 9 * tens;
        if rest >= d {
            n += d * ((rest - d) / per_min);
        }
    }
    let (ff, secs) = (n % fps, n / fps);
    format!(
        "{:02}:{:02}:{:02}{}{:02}",
        (secs / 3600) % 24,
        (secs / 60) % 60,
        secs % 60,
        if drop { ';' } else { ':' },
        ff
    )
}

fn mac_time(t: u64) -> Option<String> {
    if t == 0 {
        return None;
    }
    // Some writers store Unix time directly.
    let unix = if t >= 2_082_844_800 { t - 2_082_844_800 } else { t } as i64;
    let days = unix.div_euclid(86400);
    let secs = unix.rem_euclid(86400);
    // civil from days (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    if !(1970..=9999).contains(&y) {
        return None;
    }
    Some(format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.000000Z", secs / 3600, secs / 60 % 60, secs % 60))
}

fn image_dimensions(codec: CodecId, d: &[u8]) -> Option<(usize, usize)> {
    match codec {
        CodecId::Png if d.len() >= 24 => Some((
            u32::from_be_bytes([d[16], d[17], d[18], d[19]]) as usize,
            u32::from_be_bytes([d[20], d[21], d[22], d[23]]) as usize,
        )),
        CodecId::Mjpeg => {
            let mut p = 2;
            while p + 9 < d.len() {
                if d[p] != 0xff {
                    p += 1;
                    continue;
                }
                let m = d[p + 1];
                if m == 0xff {
                    p += 1;
                    continue;
                }
                if (0xc0..=0xcf).contains(&m) && m != 0xc4 && m != 0xc8 && m != 0xcc {
                    return Some((
                        u16::from_be_bytes([d[p + 7], d[p + 8]]) as usize,
                        u16::from_be_bytes([d[p + 5], d[p + 6]]) as usize,
                    ));
                }
                if (0xd0..=0xd9).contains(&m) || m == 1 {
                    p += 2;
                    continue;
                }
                p += 2 + u16::from_be_bytes([d[p + 2], d[p + 3]]) as usize;
            }
            None
        }
        _ => None,
    }
}

/// iTunes / QuickTime atom → generic tag name (ffmpeg's names).
pub(crate) fn ilst_key(tag: &[u8; 4]) -> Option<&'static str> {
    Some(match tag {
        b"\xa9nam" => "title",
        b"\xa9ART" => "artist",
        b"aART" => "album_artist",
        b"\xa9alb" => "album",
        b"\xa9day" => "date",
        b"\xa9gen" | b"gnre" => "genre",
        b"\xa9cmt" => "comment",
        b"\xa9too" | b"\xa9swr" | b"\xa9enc" => "encoder",
        b"\xa9wrt" | b"\xa9com" => "composer",
        b"cprt" | b"\xa9cpy" => "copyright",
        b"desc" | b"\xa9des" => "description",
        b"ldes" => "synopsis",
        b"\xa9lyr" => "lyrics",
        b"\xa9grp" => "grouping",
        b"trkn" => "track",
        b"disk" => "disc",
        b"tmpo" => "tmpo",
        b"cpil" => "compilation",
        b"tvsh" => "show",
        b"tven" => "episode_id",
        b"tvnn" => "network",
        b"tves" => "episode_sort",
        b"tvsn" => "season_number",
        b"stik" => "media_type",
        b"hdvd" => "hd_video",
        b"pgap" => "gapless_playback",
        b"soal" => "sort_album",
        b"soar" => "sort_artist",
        b"sonm" => "sort_name",
        b"soaa" => "sort_album_artist",
        b"soco" => "sort_composer",
        b"\xa9mak" => "make",
        b"\xa9mod" => "model",
        b"\xa9xyz" => "location",
        b"\xa9inf" => "information",
        b"\xa9dir" => "director",
        b"\xa9prd" => "producer",
        b"\xa9prf" => "performers",
        b"\xa9src" => "original_source",
        b"\xa9fmt" => "original_format",
        b"\xa9wrn" => "warning",
        b"\xa9url" => "URL",
        b"\xa9key" => "keywords",
        _ => return None,
    })
}

const ID3_GENRES: [&str; 80] = [
    "Blues",
    "Classic Rock",
    "Country",
    "Dance",
    "Disco",
    "Funk",
    "Grunge",
    "Hip-Hop",
    "Jazz",
    "Metal",
    "New Age",
    "Oldies",
    "Other",
    "Pop",
    "R&B",
    "Rap",
    "Reggae",
    "Rock",
    "Techno",
    "Industrial",
    "Alternative",
    "Ska",
    "Death Metal",
    "Pranks",
    "Soundtrack",
    "Euro-Techno",
    "Ambient",
    "Trip-Hop",
    "Vocal",
    "Jazz+Funk",
    "Fusion",
    "Trance",
    "Classical",
    "Instrumental",
    "Acid",
    "House",
    "Game",
    "Sound Clip",
    "Gospel",
    "Noise",
    "AlternRock",
    "Bass",
    "Soul",
    "Punk",
    "Space",
    "Meditative",
    "Instrumental Pop",
    "Instrumental Rock",
    "Ethnic",
    "Gothic",
    "Darkwave",
    "Techno-Industrial",
    "Electronic",
    "Pop-Folk",
    "Eurodance",
    "Dream",
    "Southern Rock",
    "Comedy",
    "Cult",
    "Gangsta",
    "Top 40",
    "Christian Rap",
    "Pop/Funk",
    "Jungle",
    "Native American",
    "Cabaret",
    "New Wave",
    "Psychedelic",
    "Rave",
    "Showtunes",
    "Trailer",
    "Lo-Fi",
    "Tribal",
    "Acid Punk",
    "Acid Jazz",
    "Polka",
    "Retro",
    "Musical",
    "Rock & Roll",
    "Hard Rock",
];

/// Decode the payload of an ilst `data` box.
fn data_value(tag: &[u8; 4], d: &[u8]) -> Option<String> {
    if d.len() < 8 {
        return None;
    }
    let ty = u32::from_be_bytes([d[0], d[1], d[2], d[3]]) & 0xff_ffff;
    let v = &d[8..];
    let be_int = |v: &[u8]| v.iter().take(8).fold(0u64, |a, b| (a << 8) | *b as u64);
    match tag {
        b"trkn" | b"disk" if v.len() >= 4 => {
            let n = u16::from_be_bytes([v[2], v[3]]);
            let total = if v.len() >= 6 { u16::from_be_bytes([v[4], v[5]]) } else { 0 };
            Some(if total > 0 { format!("{n}/{total}") } else { n.to_string() })
        }
        b"gnre" if v.len() >= 2 => {
            let g = u16::from_be_bytes([v[0], v[1]]) as usize;
            ID3_GENRES.get(g.wrapping_sub(1)).map(|s| s.to_string())
        }
        _ => match ty {
            1 | 4 => Some(String::from_utf8_lossy(v).trim_end_matches('\0').to_string()),
            2 | 5 => {
                let u: Vec<u16> = v.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
                Some(String::from_utf16_lossy(&u))
            }
            21 | 22 if !v.is_empty() && v.len() <= 8 => Some(be_int(v).to_string()),
            0 if !v.is_empty() && v.len() <= 4 && tag[0] != 0xa9 && tag != b"----" => Some(be_int(v).to_string()),
            0 if std::str::from_utf8(v).is_ok() => Some(String::from_utf8_lossy(v).trim_end_matches('\0').to_string()),
            _ => None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(mac_time(2_082_844_800 + 86400).as_deref(), Some("1970-01-02T00:00:00.000000Z"));
        assert_eq!(mac_time(0), None);
    }

    #[test]
    fn ilst_values() {
        assert_eq!(data_value(b"trkn", &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 12, 0, 0]).as_deref(), Some("3/12"));
        assert_eq!(data_value(b"\xa9nam", b"\0\0\0\x01\0\0\0\0Hello").as_deref(), Some("Hello"));
        assert_eq!(data_value(b"gnre", &[0, 0, 0, 0, 0, 0, 0, 0, 0, 18]).as_deref(), Some("Rock"));
        assert_eq!(data_value(b"tmpo", &[0, 0, 0, 21, 0, 0, 0, 0, 0, 120]).as_deref(), Some("120"));
    }

    #[test]
    fn probing() {
        let p = |b: &[u8]| probe(&fffmpeg_core::ProbeData { buf: b, filename: "x" });
        assert_eq!(p(b"\0\0\0\x18ftypisom\0\0\x02\0isomiso2"), 100);
        assert_eq!(p(b"\0\0\0\x08wide\0\0\0\x10mdat12345678"), 100);
        assert_eq!(p(b"\0\0\0\x08free\0\0\0\x08moov"), 100);
        assert_eq!(p(b"RIFF\0\0\0\0WAVEfmt "), 0);
        assert_eq!(p(b""), 0);
    }
}
