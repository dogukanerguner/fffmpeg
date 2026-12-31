//! The `concat` demuxer: plays a list of files as one continuous input.
//!
//! ```text
//! ffconcat version 1.0
//! file 'part1.mp4'
//! file 'part2.mp4'
//! inpoint 2.5
//! outpoint 10
//! duration 7.5
//! ```
//! All files must have the same streams (same codecs, in the same order), exactly as
//! with ffmpeg. Relative paths are resolved against the directory of the list file.
use fffmpeg_core::h26x::{annexb_nals, hevc_sets, is_annexb, length_prefixed_nals, AvcConfig};
use fffmpeg_core::rational::parse_time;
use fffmpeg_core::registry::ProbeData;
use fffmpeg_core::traits::{Demuxer, Part};
use fffmpeg_core::{rescale, CodecId, Error, Input, MediaType, Metadata, Options, Packet, Rational, Result, Stream};
use std::path::Path;

struct Entry {
    path: String,
    duration_us: Option<i64>,
    inpoint_us: Option<i64>,
    outpoint_us: Option<i64>,
}

/// Parameter sets that go into the packets of an entry: the joined stream has one record, that
/// of the first file, and the sets of the others would be lost with their files.
struct InBand {
    hevc: bool,
    /// Bytes of the NAL unit lengths (0: start codes) in the file, and in the joined stream.
    from: usize,
    to: usize,
    sets: Vec<Vec<u8>>,
    /// The first keyframe of the entry has not been seen.
    fresh: bool,
}

/// NAL unit lengths and sets as `extradata` has them.
fn sets_of(codec: CodecId, extradata: &[u8]) -> Option<(usize, Vec<Vec<u8>>)> {
    if is_annexb(extradata) {
        return Some((0, annexb_nals(extradata).into_iter().map(<[u8]>::to_vec).collect()));
    }
    match codec {
        CodecId::H264 => {
            AvcConfig::parse(extradata).ok().map(|c| (c.nal_length_size, c.sps.into_iter().chain(c.pps).collect()))
        }
        CodecId::Hevc => hevc_sets(extradata),
        _ => None,
    }
    .or(extradata.is_empty().then(|| (0, Vec::new())))
}

impl InBand {
    /// `differ`: some file of the list has other sets than the first.
    fn new(first: &Stream, own: &Stream, differ: bool) -> Option<InBand> {
        let codec = own.params.codec_id;
        if first.params.codec_id != codec {
            return None;
        }
        let (to, _) = sets_of(codec, &first.params.extradata)?;
        let (from, sets) = sets_of(codec, &own.params.extradata)?;
        // ffmpeg puts the sets of every H.264 file with a record in the packets, and leaves HEVC alone:
        // there they are added only where something is wrong without them.
        let wanted = match codec {
            CodecId::H264 => from > 0,
            _ => differ,
        };
        (wanted || from != to).then_some(InBand { hevc: codec == CodecId::Hevc, from, to, sets, fresh: true })
    }

    fn convert(&mut self, p: &mut Packet) {
        let nals = match self.from {
            0 => annexb_nals(&p.data),
            n => match length_prefixed_nals(&p.data, n) {
                Ok(v) => v,
                Err(_) => return,
            },
        };
        let hevc = self.hevc;
        let kind = |n: &[u8]| if hevc { n[0] >> 1 & 0x3f } else { n[0] & 0x1f };
        let set = |k: u8| if hevc { (32..=34).contains(&k) } else { k == 7 || k == 8 };
        // An IDR picture (H.264), or one that decoding may start at (HEVC).
        let entry = |k: u8| if hevc { (16..=23).contains(&k) } else { k == 5 };
        let slice = |k: u8| if hevc { k < 32 } else { (1..=5).contains(&k) };
        let start = nals.iter().any(|n| entry(kind(n))) || self.fresh && p.key;
        let add = start && !nals.iter().any(|n| set(kind(n)));
        if !add && self.from == self.to {
            self.fresh &= !start;
            return;
        }
        // Right in front of the picture, as ffmpeg has it; but a buffering period needs its set (H.264
        // D.2.2), and HEVC wants them in front of every message.
        let at = nals.iter().position(|n| match kind(n) {
            6 if !hevc => n.get(1) == Some(&0),
            39 if hevc => true,
            k => slice(k),
        });
        let mut out = Vec::with_capacity(p.data.len() + 128);
        let mut put = |nal: &[u8]| {
            match self.to {
                0 => out.extend_from_slice(&[0, 0, 0, 1]),
                n => out.extend_from_slice(&(nal.len() as u32).to_be_bytes()[4 - n..]),
            }
            out.extend_from_slice(nal);
        };
        for (i, nal) in nals.iter().enumerate() {
            if add && Some(i) == at {
                self.sets.iter().for_each(|s| put(s));
            }
            put(nal);
        }
        self.fresh &= !start;
        p.data = out.into();
    }
}

struct Open {
    /// Per stream: what its packets need to go on in the joined stream.
    in_band: Vec<Option<InBand>>,
    demuxer: Box<dyn Demuxer>,
    /// Timestamp (µs, in the file's own timeline) that maps to the start of this entry.
    origin_us: i64,
    time_bases: Vec<Rational>,
    /// Largest packet end seen, relative to `origin_us`.
    seen_end_us: i64,
    /// Where the last picture ends, for exact cuts.
    shown_end_us: i64,
    /// Per stream: samples of encoder delay in front of its next packet.
    priming: Vec<u32>,
    /// Exact cuts: streams that have reached the end of the entry.
    done: Vec<bool>,
}

pub struct ConcatDemuxer {
    entries: Vec<Entry>,
    streams: Vec<Stream>,
    metadata: Metadata,
    options: Options,
    current: usize,
    open: Option<Open>,
    /// Start of the current entry on the output timeline.
    offset_us: i64,
    total_us: Option<i64>,
    /// Packets read ahead to learn where the streams start.
    ahead: std::collections::VecDeque<Packet>,
    /// The cuts are exact to the picture ([`Demuxer::parts`]).
    exact: bool,
    /// The files have different H.264 or HEVC parameter sets.
    differ: bool,
    /// Entry and shift of the packet read last.
    at: (usize, i64),
}

pub fn probe(p: &ProbeData) -> u32 {
    if p.buf.starts_with(b"ffconcat version") {
        100
    } else {
        0
    }
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    let mut out = String::new();
    let mut quoted = false;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match c {
            '\'' => quoted = !quoted,
            '\\' if !quoted => {
                if let Some(n) = chars.next() {
                    out.push(n);
                }
            }
            c => out.push(c),
        }
    }
    out
}

/// The file names of a list as they are written in it.
fn listed_names(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|l| l.trim().split_once(char::is_whitespace))
        .filter(|(key, _)| *key == "file")
        .map(|(_, value)| unquote(value))
        .collect()
}

/// ffmpeg's `safe_filename`: no absolute path, no `..`, no character a shell or a
/// protocol could read a meaning into.
fn safe_file_name(name: &str) -> bool {
    let mut start = true;
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            start = false;
        } else if start {
            return false;
        } else if c == '/' {
            start = true;
        } else if c != '.' {
            return false;
        }
    }
    true
}

fn parse_list(text: &str, base: &Path) -> Result<Vec<Entry>> {
    let mut entries: Vec<Entry> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("ffconcat") {
            continue;
        }
        let (key, value) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let time = |v: &str| {
            parse_time(v.trim()).ok_or_else(|| Error::invalid(format!("concat list line {}: bad time '{v}'", n + 1)))
        };
        let last = |entries: &mut Vec<Entry>| -> Result<usize> {
            if entries.is_empty() {
                Err(Error::invalid(format!("concat list line {}: '{key}' without a preceding 'file'", n + 1)))
            } else {
                Ok(entries.len() - 1)
            }
        };
        match key {
            "file" => {
                let name = unquote(value);
                if name.is_empty() {
                    return Err(Error::invalid(format!("concat list line {}: empty file name", n + 1)));
                }
                let p = Path::new(&name);
                let path = if p.is_absolute() || name.contains("://") {
                    name.clone()
                } else if fffmpeg_core::io::is_network_url(&base.to_string_lossy()) {
                    // A list fetched over the network: entries are relative to its URL.
                    format!("{}/{}", base.to_string_lossy().trim_end_matches('/'), name)
                } else {
                    base.join(p).to_string_lossy().into_owned()
                };
                entries.push(Entry { path, duration_us: None, inpoint_us: None, outpoint_us: None });
            }
            "duration" => {
                let i = last(&mut entries)?;
                entries[i].duration_us = Some(time(value)?);
            }
            "inpoint" => {
                let i = last(&mut entries)?;
                entries[i].inpoint_us = Some(time(value)?);
            }
            "outpoint" => {
                let i = last(&mut entries)?;
                entries[i].outpoint_us = Some(time(value)?);
            }
            // accepted and ignored
            "stream" | "exact_stream_id" | "file_packet_metadata" | "file_packet_meta" | "option" | "chapter" => {}
            other => return Err(Error::invalid(format!("concat list line {}: unknown directive '{other}'", n + 1))),
        }
    }
    if entries.is_empty() {
        return Err(Error::invalid("concat list contains no 'file' entries"));
    }
    Ok(entries)
}

impl ConcatDemuxer {
    fn open_entry(&self, i: usize) -> Result<Open> {
        let e = &self.entries[i];
        let (format, mut demuxer) = crate::pipeline::open_demuxer(crate::registry(), &e.path, None, &self.options)?;
        let start = crate::probe::container_start_us(demuxer.as_ref()).unwrap_or(0);
        let origin_us = match e.inpoint_us {
            Some(inp) => {
                // formats that seek by decode time: pictures shown there are decoded earlier
                let lead = match self.exact && !crate::timing::seeks_by_pts(format.name) {
                    true => crate::timing::SEEK_LEAD_US,
                    false => 0,
                };
                let _ = demuxer.seek(start + (inp - lead).max(0));
                start + inp
            }
            None => start,
        };
        let time_bases = demuxer.streams().iter().map(|s| s.time_base).collect();
        // The decoder of the joined stream skips the delay of the first file only.
        let priming = demuxer
            .streams()
            .iter()
            .map(|s| if i > 0 && e.inpoint_us.is_none() { s.params.initial_padding } else { 0 })
            .collect();
        let done = vec![false; demuxer.streams().len()];
        let in_band = demuxer
            .streams()
            .iter()
            .enumerate()
            .map(|(k, s)| InBand::new(self.streams.get(k).unwrap_or(s), s, self.differ))
            .collect();
        Ok(Open { in_band, demuxer, origin_us, time_bases, seen_end_us: 0, shown_end_us: 0, priming, done })
    }

    /// Length of entry `i` on the output timeline, if it can be known without reading it.
    fn planned_len(e: &Entry, d: &dyn Demuxer) -> Option<i64> {
        if let Some(d) = e.duration_us {
            return Some(d);
        }
        let inp = e.inpoint_us.unwrap_or(0);
        match (e.outpoint_us, d.duration()) {
            (Some(out), _) => Some((out - inp).max(0)),
            (None, Some(dur)) => Some((dur - inp).max(0)),
            _ => None,
        }
    }

    fn advance(&mut self) -> Result<()> {
        let open = self.open.take().ok_or(Error::Eof)?;
        let e = &self.entries[self.current];
        let mut len = Self::planned_len(e, open.demuxer.as_ref()).unwrap_or(open.seen_end_us);
        if self.exact && self.len_wanted(self.current).is_none() {
            // (a file may say it is shorter than its pictures are shown)
            len = len.max(open.shown_end_us);
        }
        self.offset_us += len;
        self.current += 1;
        if self.current >= self.entries.len() {
            return Err(Error::Eof);
        }
        let next = match self.open_entry(self.current) {
            Ok(next) => next,
            Err(e) => {
                // what has been read so far is kept: the input ends here, as with ffmpeg
                let c = crate::fail::ctx(&format!("in#{}/concat", 0));
                crate::log::emit(
                    crate::log::ERROR,
                    &format!("{c} Impossible to open '{}'", self.entries[self.current].path),
                );
                crate::log::emit(
                    crate::log::ERROR,
                    &format!("{c} Error during demuxing: {}", crate::fail::describe(&e).0),
                );
                return Err(Error::Eof);
            }
        };
        if next.demuxer.streams().len() < self.streams.len() {
            return Err(Error::invalid(format!(
                "{}: has {} streams but the first file has {}",
                self.entries[self.current].path,
                next.demuxer.streams().len(),
                self.streams.len()
            )));
        }
        for (a, b) in self.streams.iter().zip(next.demuxer.streams()) {
            if a.params.codec_id != b.params.codec_id {
                // ffmpeg reads on and leaves it to the decoder to complain
                crate::log::emit(
                    crate::log::WARNING,
                    &format!(
                        "{} {}: stream {} is {} but the first file has {} there; it will not decode",
                        crate::fail::ctx("concat"),
                        self.entries[self.current].path,
                        a.index,
                        b.params.codec_id,
                        a.params.codec_id
                    ),
                );
            }
        }
        self.open = Some(next);
        Ok(())
    }
}

pub fn open(input: Input, options: &Options) -> Result<Box<dyn Demuxer>> {
    let list = input.name().to_string();
    let piped = fffmpeg_core::io::is_pipe_url(&list);
    let text = if piped {
        // from a pipe only for those who allow it: the files it names are opened as well
        let allowed: Vec<&str> = options.get("protocol_whitelist").unwrap_or("").split(',').collect();
        if !(allowed.contains(&"file") && (allowed.contains(&"pipe") || allowed.contains(&"fd"))) {
            crate::log::emit(
                crate::log::ERROR,
                &format!(
                    "{} Protocol 'fd' not on whitelist 'crypto,data'! (use -protocol_whitelist file,pipe,fd)",
                    crate::fail::ctx("fd")
                ),
            );
            return Err(Error::arg(""));
        }
        String::from_utf8_lossy(&Input::open_with(&list, options)?.read_up_to(4 << 20)?).into_owned()
    } else if fffmpeg_core::io::is_network_url(&list) {
        String::from_utf8_lossy(&Input::open_with(&list, options)?.read_up_to(4 << 20)?).into_owned()
    } else {
        std::fs::read_to_string(&list).map_err(Error::Io)?
    };
    // For a URL this is everything up to the last '/', query string removed.
    let dir_of = if piped { "" } else { &list };
    let dir_of = dir_of.split(['?', '#']).next().unwrap_or(dir_of);
    let base = Path::new(dir_of).parent().map(Path::to_path_buf).unwrap_or_default();
    // `-safe 1` (ffmpeg's default): a list may only name files below its own directory,
    // spelled with letters, digits, `_`, `-`, and `.` inside a component.
    if options.get("safe").is_none_or(|v| v.trim() != "0") {
        for name in listed_names(&text) {
            if !safe_file_name(&name) {
                crate::log::emit(
                    crate::log::ERROR,
                    &format!("{} Unsafe file name '{name}'", crate::fail::ctx("concat")),
                );
                return Err(Error::Io(std::io::Error::from_raw_os_error(1)));
            }
        }
    }
    let entries = parse_list(&text, &base)?;
    let mut d = ConcatDemuxer {
        entries,
        streams: Vec::new(),
        metadata: Metadata::new(),
        options: options.clone(),
        current: 0,
        open: None,
        offset_us: 0,
        total_us: None,
        ahead: Default::default(),
        exact: false,
        differ: false,
        at: (0, 0),
    };
    // Total duration: needs every file's length. Opening is cheap for indexed containers.
    let mut total = Some(0i64);
    let mut first = None;
    for i in 0..d.entries.len() {
        match d.open_entry(i) {
            Ok(o) => {
                total = match (total, Self_::planned(&d.entries[i], o.demuxer.as_ref())) {
                    (Some(t), Some(l)) => Some(t + l),
                    _ => None,
                };
                if i == 0 {
                    first = Some(o);
                } else if let Some(f) = &first {
                    let record = |s: &Stream| match s.params.codec_id {
                        c @ (CodecId::H264 | CodecId::Hevc) => sets_of(c, &s.params.extradata),
                        _ => None,
                    };
                    let mut pairs = f.demuxer.streams().iter().zip(o.demuxer.streams());
                    d.differ |= pairs.any(|(a, b)| record(a) != record(b));
                }
            }
            Err(e) if i == 0 => return Err(e),
            Err(_) => total = None,
        }
        if total.is_none() && i > 0 {
            break;
        }
    }
    let mut first = first.unwrap();
    first.in_band = first.demuxer.streams().iter().map(|s| InBand::new(s, s, d.differ)).collect();
    // as in ffmpeg the joined file has no tags of its own; the streams keep theirs
    d.streams = first
        .demuxer
        .streams()
        .iter()
        .map(|s| {
            let mut s = s.clone();
            s.start_time = Some(0);
            // ffmpeg's concat demuxer carries no dispositions over
            s.disposition = Default::default();
            s.duration = total.map(|t| rescale(t, Rational::MICROS, s.time_base));
            s.nb_frames = None;
            if d.entries[0].inpoint_us.is_some_and(|t| t > 0) {
                // (the priming samples are not read at all)
                s.params.initial_padding = 0;
            }
            s
        })
        .collect();
    d.total_us = total;
    d.open = Some(first);
    // The streams start with their first packets, whatever these are for: the samples that
    // prime an audio decoder, the frames between a key frame and an `inpoint`.
    let timed = |s: &Stream| matches!(s.media_type(), MediaType::Video | MediaType::Audio);
    let mut waiting: Vec<bool> = d.streams.iter().map(timed).collect();
    while waiting.contains(&true) && d.ahead.len() < 500 {
        let Ok(p) = d.next_packet() else { break };
        if std::mem::take(&mut waiting[p.stream_index]) {
            d.streams[p.stream_index].start_time = p.pts.or(p.dts).or(Some(0));
        }
        d.ahead.push_back(p);
    }
    Ok(Box::new(d))
}

/// Small indirection so `open` can call the associated helper before `Self` exists.
struct Self_;
impl Self_ {
    fn planned(e: &Entry, d: &dyn Demuxer) -> Option<i64> {
        ConcatDemuxer::planned_len(e, d)
    }
}

impl Demuxer for ConcatDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn duration(&self) -> Option<i64> {
        self.total_us
    }
    fn read_packet(&mut self) -> Result<Packet> {
        match self.ahead.pop_front() {
            Some(p) => Ok(p),
            None => self.next_packet(),
        }
    }
    fn parts(&mut self) -> Result<Vec<Part>> {
        self.exact = true;
        let mut parts = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            let mut o = self.open_entry(i)?;
            if o.demuxer.streams().len() < self.streams.len() {
                return Err(Error::arg(format!(
                    "{}: has {} streams but the first file has {}",
                    e.path,
                    o.demuxer.streams().len(),
                    self.streams.len()
                )));
            }
            let video = |p: &Packet| {
                o.time_bases.get(p.stream_index).is_some()
                    && self.streams.get(p.stream_index).is_some_and(|s| s.media_type() == MediaType::Video)
            };
            let mut delay_us = None;
            for _ in 0..500 {
                match o.demuxer.read_packet() {
                    Ok(p) if video(&p) && p.key => {
                        let tb = if p.time_base.is_valid() { p.time_base } else { o.time_bases[p.stream_index] };
                        delay_us = p.pts.zip(p.dts).map(|(a, b)| rescale(a - b, tb, Rational::MICROS));
                        break;
                    }
                    Ok(_) | Err(Error::Again) => {}
                    Err(_) => break,
                }
            }
            parts.push(Part {
                name: e.path.clone(),
                streams: o.demuxer.streams().to_vec(),
                from_us: e.inpoint_us.map(|_| o.origin_us),
                until_us: self.len_wanted(i).map(|l| o.origin_us + l),
                delay_us,
            });
        }
        self.ahead.clear();
        self.open = Some(self.open_entry(0)?);
        (self.current, self.offset_us) = (0, 0);
        Ok(parts)
    }
    fn part(&self) -> (usize, i64) {
        self.at
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        self.ahead.clear();
        // Find the entry that contains ts (needs known lengths for all entries before it).
        let mut offset = 0i64;
        let mut target = self.entries.len() - 1;
        for i in 0..self.entries.len() {
            let o = self.open_entry(i)?;
            let len = ConcatDemuxer::planned_len(&self.entries[i], o.demuxer.as_ref())
                .ok_or_else(|| Error::unsupported("cannot seek in a concat list whose file durations are unknown"))?;
            if ts_us < offset + len || i == self.entries.len() - 1 {
                target = i;
                let mut o = o;
                o.demuxer.seek(o.origin_us + (ts_us - offset).max(0))?;
                self.open = Some(o);
                break;
            }
            offset += len;
        }
        self.current = target;
        self.offset_us = offset;
        Ok(())
    }
}

impl ConcatDemuxer {
    /// What the list asks for of entry `i`, from its start: up to the out point, or as long as
    /// its `duration` says if another entry follows.
    fn len_wanted(&self, i: usize) -> Option<i64> {
        let e = &self.entries[i];
        let duration = e.duration_us.filter(|_| i + 1 < self.entries.len());
        let out = e.outpoint_us.map(|o| (o - e.inpoint_us.unwrap_or(0)).max(0));
        match (out, duration) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The next packet for exact cuts. Pictures are cut by whoever asked for this: they come from
    /// the keyframe in front of the in point on, and end with the first that is decoded at the
    /// end. A packet of sound belongs to the entry in which its middle lies, so that there is
    /// neither a packet too many nor one too few where two entries meet.
    fn next_exact(&mut self) -> Result<Packet> {
        loop {
            let len = self.len_wanted(self.current);
            let Some(open) = self.open.as_mut() else { return Err(Error::Eof) };
            let e = &self.entries[self.current];
            match open.demuxer.read_packet() {
                Ok(mut p) => {
                    let si = p.stream_index;
                    if si >= self.streams.len() {
                        continue;
                    }
                    let tb = if p.time_base.is_valid() { p.time_base } else { open.time_bases[si] };
                    p.time_base = tb;
                    let rel = |t: i64| rescale(t, tb, Rational::MICROS) - open.origin_us;
                    let media = self.streams[si].media_type();
                    let half = rescale(p.duration.max(0), tb, Rational::MICROS) / 2;
                    let t = p.dts.or(p.pts).map(rel);
                    let shown = p.pts.map(rel);
                    if let (Some(t), Some(len)) = (t, len) {
                        let over = match media {
                            // (without a decoding time a later packet may be shown earlier)
                            MediaType::Video => t >= if p.dts.is_some() { len } else { len + 2_000_000 },
                            _ => t + half >= len,
                        };
                        if over {
                            open.done[si] = true;
                            let timed = |s: &Stream| matches!(s.media_type(), MediaType::Video | MediaType::Audio);
                            if self.streams.iter().zip(&open.done).all(|(s, d)| *d || !timed(s)) {
                                self.advance()?;
                            }
                            continue;
                        }
                    }
                    let first = self.current == 0 && e.inpoint_us.is_none();
                    if media != MediaType::Video && !first && t.is_some_and(|t| t + half < 0) {
                        continue;
                    }
                    let shift = self.offset_us - open.origin_us;
                    let d = rescale(shift, Rational::MICROS, tb);
                    p.pts = p.pts.map(|t| t + d);
                    p.dts = p.dts.map(|t| t + d);
                    if media != MediaType::Video {
                        p.rescale_ts(self.streams[si].time_base);
                    }
                    if let Some(t) = t {
                        open.seen_end_us = open.seen_end_us.max(t + 2 * half);
                    }
                    if let (MediaType::Video, Some(shown)) = (media, shown) {
                        open.shown_end_us = open.shown_end_us.max(shown + 2 * half);
                    }
                    self.at = (self.current, shift);
                    return Ok(p);
                }
                Err(Error::Again) => continue,
                Err(Error::Eof) => self.advance()?,
                Err(e) => return Err(e),
            }
        }
    }

    fn next_packet(&mut self) -> Result<Packet> {
        if self.exact {
            return self.next_exact();
        }
        loop {
            let Some(open) = self.open.as_mut() else { return Err(Error::Eof) };
            let e = &self.entries[self.current];
            match open.demuxer.read_packet() {
                Ok(mut p) => {
                    let si = p.stream_index;
                    if si >= self.streams.len() {
                        continue;
                    }
                    let src_tb = if p.time_base.is_valid() { p.time_base } else { open.time_bases[si] };
                    let dst_tb = self.streams[si].time_base;
                    let rel = |t: i64| rescale(t, src_tb, Rational::MICROS) - open.origin_us;
                    let ts = p.dts.or(p.pts).map(rel);
                    if let (Some(t), Some(out)) = (ts, e.outpoint_us) {
                        if t >= out - e.inpoint_us.unwrap_or(0) {
                            // Past the out point: this entry is finished once every stream got there;
                            // dropping the packet is enough because the next ones are later still.
                            if self.streams[si].params.codec_id.media_type()
                                == self.streams[0].params.codec_id.media_type()
                            {
                                match self.advance() {
                                    Ok(()) => continue,
                                    Err(e) => return Err(e),
                                }
                            }
                            continue;
                        }
                    }
                    let shift = self.offset_us - open.origin_us;
                    let conv = |t: i64| rescale(rescale(t, src_tb, Rational::MICROS) + shift, Rational::MICROS, dst_tb);
                    // Keep exact timestamps when no rescaling is involved.
                    let exact = src_tb == dst_tb;
                    let d = rescale(shift, Rational::MICROS, dst_tb);
                    p.pts = p.pts.map(|t| if exact { t + d } else { conv(t) });
                    p.dts = p.dts.map(|t| if exact { t + d } else { conv(t) });
                    if !exact {
                        p.duration = rescale(p.duration, src_tb, dst_tb);
                    }
                    p.time_base = dst_tb;
                    if let Some(skip) = open.priming.get_mut(si) {
                        p.skip_samples = std::mem::take(skip);
                    }
                    if let Some(Some(b)) = open.in_band.get_mut(si) {
                        b.convert(&mut p);
                    }
                    if let Some(t) = ts {
                        let end = t + rescale(p.duration.max(0), dst_tb, Rational::MICROS);
                        if end > open.seen_end_us {
                            open.seen_end_us = end;
                        }
                    }
                    return Ok(p);
                }
                Err(Error::Again) => continue,
                Err(Error::Eof) => self.advance()?,
                Err(e) => return Err(e),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_parsing() {
        let text = "ffconcat version 1.0\n# comment\nfile 'a b.mp4'\nduration 2.5\nfile /abs/c\\'d.mkv\ninpoint 1\noutpoint 00:00:03\n";
        let e = parse_list(text, Path::new("/base")).unwrap();
        assert_eq!(e.len(), 2);
        // (joined with the platform's separator: `/base\a b.mp4` on Windows)
        assert_eq!(e[0].path, Path::new("/base").join("a b.mp4").to_string_lossy());
        assert_eq!(e[0].duration_us, Some(2_500_000));
        assert_eq!(e[1].path, "/abs/c'd.mkv");
        assert_eq!((e[1].inpoint_us, e[1].outpoint_us), (Some(1_000_000), Some(3_000_000)));
        assert!(parse_list("duration 3\n", Path::new("")).is_err());
        assert!(parse_list("# nothing\n", Path::new("")).is_err());
        assert!(parse_list("bogus x\n", Path::new("")).is_err());
    }
}
