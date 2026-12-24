//! The HLS demuxer (`.m3u8` input), for local files and HTTP(S).
//!
//! Each media playlist becomes one continuous byte stream ([`stream::SegmentStream`]) that
//! is handed to an ordinary container demuxer (MPEG-TS, fragmented MP4, ADTS, ...), chosen
//! by content. The variant with the highest `BANDWIDTH` is played; when it references an
//! alternate audio group whose default rendition has its own playlist, that playlist is
//! read as a second source and both are interleaved by timestamp.
pub mod crypto;
pub mod playlist;
pub mod stream;

use crate::log::{verbose, warning};
use crate::source::Loader;
use fffmpeg_core::registry::ProbeData;
use fffmpeg_core::traits::Demuxer;
use fffmpeg_core::{rescale, Error, Input, MediaType, Metadata, Options, Packet, Rational, Result, Stream};
use playlist::{MasterPlaylist, MediaPlaylist, Playlist};
use std::collections::VecDeque;
use stream::{load_playlist, start_sequence, HlsOptions, SegmentStream};

/// Opens the demuxer for the concatenated segments of one playlist. The input is not
/// seekable; its name is the URL of the first segment.
pub type SubOpener = fn(Input, &Options) -> Result<Box<dyn Demuxer>>;

/// A timestamp jump larger than this is treated as a discontinuity and smoothed out
/// (the same threshold as ffmpeg's `-dts_delta_threshold`).
const DISCONTINUITY_US: i64 = 10_000_000;
/// Packets read at open time, at most, to find the first timestamp of every stream.
const START_PROBE_PACKETS: usize = 500;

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
        0
    }
}

struct Track {
    url: String,
    /// The playlist as loaded at open time (seeking uses it; live reloads happen in the stream).
    pl: MediaPlaylist,
    /// Start of each segment in seconds from the start of the playlist.
    starts: Vec<f64>,
    demuxer: Box<dyn Demuxer>,
    /// Index of this track's first stream in the merged stream list.
    base: usize,
    count: usize,
    /// Packets read ahead while looking for the first timestamps (already processed).
    queue: VecDeque<Packet>,
    peeked: Option<Packet>,
    eof: bool,
    /// Correction applied to keep timestamps continuous across discontinuities.
    offset_us: i64,
    /// Where the next audio / video packet is expected.
    expect_us: Option<i64>,
    /// After a seek: drop video packets until a keyframe.
    wait_key: Vec<bool>,
}

pub struct HlsDemuxer {
    tracks: Vec<Track>,
    streams: Vec<Stream>,
    metadata: Metadata,
    duration_us: Option<i64>,
    start_us: i64,
    loader: Loader,
    options: Options,
    hls: HlsOptions,
    opener: SubOpener,
}

fn io(e: std::io::Error) -> Error {
    Error::Io(e)
}

fn hls_options(o: &Options) -> Result<HlsOptions> {
    let d = HlsOptions::default();
    Ok(HlsOptions {
        live_start_index: o.get_parsed::<i64>("live_start_index")?.unwrap_or(d.live_start_index),
        max_reload: o.get_parsed::<u32>("max_reload")?.unwrap_or(d.max_reload),
        seg_max_retry: o.get_parsed::<u32>("seg_max_retry")?.unwrap_or(d.seg_max_retry),
    })
}

fn open_sub(
    loader: &Loader,
    url: &str,
    pl: &MediaPlaylist,
    start_seq: u64,
    hls: &HlsOptions,
    options: &Options,
    opener: SubOpener,
) -> Result<Box<dyn Demuxer>> {
    let idx = start_seq.saturating_sub(pl.media_sequence) as usize;
    let name = pl.segments.get(idx).or(pl.segments.first()).map_or(url, |s| s.uri.as_str()).to_string();
    let stream = SegmentStream::new(loader.clone(), url, pl.clone(), start_seq, hls.clone());
    opener(Input::from_reader(Box::new(stream), &name), options)
}

/// Pick the variant to play: `hls_variant` (index in playlist order) or the highest bandwidth.
fn choose_variant(m: &MasterPlaylist, o: &Options) -> Result<usize> {
    if let Some(i) = o.get_parsed::<usize>("hls_variant")? {
        if i >= m.variants.len() {
            return Err(Error::arg(format!(
                "hls_variant {i} is out of range: the master playlist has {} variants",
                m.variants.len()
            )));
        }
        return Ok(i);
    }
    let mut best = 0;
    for (i, v) in m.variants.iter().enumerate() {
        if v.bandwidth > m.variants[best].bandwidth {
            best = i;
        }
    }
    Ok(best)
}

fn load_media(loader: &Loader, url: &str) -> Result<(MediaPlaylist, String)> {
    match load_playlist(loader, url).map_err(io)? {
        (Playlist::Media(m), final_url) => Ok((m, final_url)),
        (Playlist::Master(_), _) => {
            Err(Error::invalid(format!("{url}: expected a media playlist, found a master playlist")))
        }
    }
}

/// Open an HLS playlist. `input` only supplies the URL: the playlist is loaded through the
/// network / file loader so that redirects and options apply.
pub fn open(input: Input, options: &Options, opener: SubOpener) -> Result<Box<dyn Demuxer>> {
    let url = input.name().to_string();
    drop(input);
    let hls = hls_options(options)?;
    let loader = Loader::new(options)?;
    let (pl, final_url) = load_playlist(&loader, &url).map_err(io)?;
    let mut metadata = Metadata::new();
    // (playlist URL, playlist, language tag)
    let mut sources: Vec<(String, MediaPlaylist, Option<String>)> = Vec::new();
    match pl {
        Playlist::Media(m) => sources.push((final_url, m, None)),
        Playlist::Master(master) => {
            let vi = choose_variant(&master, options)?;
            let v = &master.variants[vi];
            verbose!(
                "hls: {} variants; playing #{vi} ({} bit/s{})",
                master.variants.len(),
                v.bandwidth,
                v.resolution.map_or(String::new(), |(w, h)| format!(", {w}x{h}"))
            );
            if v.bandwidth > 0 {
                metadata.set("variant_bitrate", v.bandwidth.to_string());
            }
            let (m, u) = load_media(&loader, &v.uri)?;
            sources.push((u, m, None));
            // Alternate audio: the default rendition of the variant's audio group, when it
            // lives in its own playlist.
            if let Some(group) = &v.audio {
                let mut group_r = master.renditions.iter().filter(|r| r.kind == "AUDIO" && &r.group_id == group);
                let all: Vec<_> = group_r.by_ref().collect();
                let chosen =
                    all.iter().find(|r| r.default).or_else(|| all.iter().find(|r| r.autoselect)).or(all.first());
                if let Some(r) = chosen {
                    if let Some(uri) = &r.uri {
                        if uri != &v.uri {
                            match load_media(&loader, uri) {
                                Ok((m, u)) => sources.push((u, m, r.language.clone())),
                                Err(e) => warning!(
                                    "hls: audio rendition '{}' could not be loaded ({e}); continuing without it",
                                    r.name
                                ),
                            }
                        }
                    }
                }
            }
        }
    }
    let mut tracks: Vec<Track> = Vec::new();
    let mut streams: Vec<Stream> = Vec::new();
    for (i, (u, m, lang)) in sources.into_iter().enumerate() {
        if m.segments.is_empty() {
            if i == 0 {
                return Err(Error::invalid(format!("{u}: the playlist has no segments")));
            }
            continue;
        }
        let seq = start_sequence(&m, &hls);
        let demuxer = match open_sub(&loader, &u, &m, seq, &hls, options, opener) {
            Ok(d) => d,
            Err(e) if i > 0 => {
                warning!("hls: audio rendition could not be opened ({e}); continuing without it");
                continue;
            }
            Err(e) => return Err(e),
        };
        let base = streams.len();
        let count = demuxer.streams().len();
        for s in demuxer.streams() {
            let mut s = s.clone();
            s.index += base;
            if let Some(l) = &lang {
                if s.language().is_none() {
                    s.metadata.set("language", l.clone());
                }
            }
            streams.push(s);
        }
        if i == 0 {
            for (k, v) in demuxer.metadata().iter() {
                metadata.set(k, v);
            }
        }
        let mut starts = Vec::with_capacity(m.segments.len());
        let mut t = 0.0;
        for s in &m.segments {
            starts.push(t);
            t += s.duration;
        }
        tracks.push(Track {
            url: u,
            pl: m,
            starts,
            demuxer,
            base,
            count,
            queue: VecDeque::new(),
            peeked: None,
            eof: false,
            offset_us: 0,
            expect_us: None,
            wait_key: vec![false; count],
        });
    }
    // Segment formats that are parsed as a stream (fragmented MP4) do not know where their
    // timeline starts: take it from the first packets. Players and `-t` / `-ss` depend on it.
    for t in tracks.iter_mut() {
        let timed = |s: &Stream| matches!(s.media_type(), MediaType::Video | MediaType::Audio);
        let mut missing: Vec<usize> =
            (t.base..t.base + t.count).filter(|i| timed(&streams[*i]) && streams[*i].start_time.is_none()).collect();
        while !missing.is_empty() && t.queue.len() < START_PROBE_PACKETS {
            match t.read(&streams) {
                Ok(p) => {
                    if let Some(ts) = p.pts_or_dts() {
                        if let Some(k) = missing.iter().position(|i| *i == p.stream_index) {
                            streams[p.stream_index].start_time =
                                Some(rescale(ts, p.time_base, streams[p.stream_index].time_base));
                            missing.swap_remove(k);
                        }
                    }
                    t.queue.push_back(p);
                }
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
    }
    if tracks.is_empty() || streams.is_empty() {
        return Err(Error::invalid(format!("{url}: no streams found in the HLS playlist")));
    }
    let vod = tracks.iter().all(|t| t.pl.endlist);
    let duration_us = vod.then(|| (tracks[0].pl.total_duration() * 1e6).round() as i64).filter(|d| *d > 0);
    for s in streams.iter_mut() {
        s.duration = duration_us.map(|d| rescale(d, Rational::MICROS, s.time_base));
        s.nb_frames = None;
    }
    let start_us = streams
        .iter()
        .filter(|s| matches!(s.media_type(), MediaType::Video | MediaType::Audio))
        .filter_map(|s| s.start_time.map(|v| rescale(v, s.time_base, Rational::MICROS)))
        .min()
        .unwrap_or(0);
    Ok(Box::new(HlsDemuxer {
        tracks,
        streams,
        metadata,
        duration_us,
        start_us,
        loader,
        options: options.clone(),
        hls,
        opener,
    }))
}

impl Track {
    /// The next packet of this track with merged stream indices and continuous timestamps.
    fn next(&mut self, streams: &[Stream]) -> Result<Packet> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => self.read(streams),
        }
    }

    fn read(&mut self, streams: &[Stream]) -> Result<Packet> {
        loop {
            let mut p = match self.demuxer.read_packet() {
                Ok(p) => p,
                Err(Error::Again) => continue,
                Err(e) => return Err(e),
            };
            if p.stream_index >= self.count {
                continue;
            }
            let local = p.stream_index;
            p.stream_index += self.base;
            let st = &streams[p.stream_index];
            if !p.time_base.is_valid() {
                p.time_base = st.time_base;
            }
            let media = st.media_type();
            if self.wait_key[local] {
                if media == MediaType::Video && !p.key {
                    continue;
                }
                self.wait_key[local] = false;
            }
            let timed = matches!(media, MediaType::Video | MediaType::Audio);
            if let Some(t) = p.dts_or_pts() {
                let mut t_us = rescale(t, p.time_base, Rational::MICROS) + self.offset_us;
                if timed {
                    if let Some(exp) = self.expect_us {
                        if (t_us - exp).abs() > DISCONTINUITY_US {
                            verbose!(
                                "hls: timestamp discontinuity of {:.3} s; adjusting to keep timestamps continuous",
                                (t_us - exp) as f64 / 1e6
                            );
                            self.offset_us += exp - t_us;
                            t_us = exp;
                        }
                    }
                    self.expect_us = Some(t_us + rescale(p.duration.max(0), p.time_base, Rational::MICROS));
                }
            }
            if self.offset_us != 0 {
                let d = rescale(self.offset_us, Rational::MICROS, p.time_base);
                p.pts = p.pts.map(|t| t + d);
                p.dts = p.dts.map(|t| t + d);
            }
            return Ok(p);
        }
    }
}

impl Demuxer for HlsDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn duration(&self) -> Option<i64> {
        self.duration_us
    }
    fn read_packet(&mut self) -> Result<Packet> {
        if self.tracks.len() == 1 {
            return self.tracks[0].next(&self.streams);
        }
        // Interleave the sources by decode timestamp.
        let mut best: Option<(usize, i64)> = None;
        for (i, t) in self.tracks.iter_mut().enumerate() {
            if t.peeked.is_none() && !t.eof {
                match t.next(&self.streams) {
                    Ok(p) => t.peeked = Some(p),
                    Err(Error::Eof) => t.eof = true,
                    Err(e) => return Err(e),
                }
            }
            if let Some(p) = &t.peeked {
                let ts = p.dts_or_pts().map_or(i64::MIN, |v| rescale(v, p.time_base, Rational::MICROS));
                if best.map_or(true, |(_, b)| ts < b) {
                    best = Some((i, ts));
                }
            }
        }
        match best {
            Some((i, _)) => Ok(self.tracks[i].peeked.take().unwrap()),
            None => Err(Error::Eof),
        }
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if self.duration_us.is_none() {
            return Err(Error::unsupported("cannot seek in a live HLS playlist"));
        }
        let rel = (ts_us - self.start_us).max(0) as f64 / 1e6;
        for t in self.tracks.iter_mut() {
            // Last segment starting at or before the target.
            let k = t.starts.partition_point(|s| *s <= rel).saturating_sub(1);
            let seq = t.pl.media_sequence + k as u64;
            let demuxer = open_sub(&self.loader, &t.url, &t.pl, seq, &self.hls, &self.options, self.opener)?;
            if demuxer.streams().len() != t.count {
                return Err(Error::invalid("hls: the stream layout changed between segments; cannot seek"));
            }
            t.demuxer = demuxer;
            t.queue.clear();
            t.peeked = None;
            t.eof = false;
            t.offset_us = 0;
            t.expect_us = Some(self.start_us + (t.starts[k] * 1e6) as i64);
            for (i, w) in t.wait_key.iter_mut().enumerate() {
                *w = self.streams[t.base + i].media_type() == MediaType::Video;
            }
        }
        Ok(())
    }
}
