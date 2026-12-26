//! The `segment` muxer (`-f segment`, `-f ssegment` / `stream_segment`): cuts the output
//! into files of any other format, with ffmpeg's cut rules, options and list files.
use super::{
    basename, create_inner, dict, flags_of, frame_filename, inner_format, muxer_time_base, packet_in,
    parse_duration_us, strip_file_url, NegShift,
};
use fffmpeg_core::traits::Chapter;
use fffmpeg_core::{
    rescale, Error, FormatDesc, MediaType, Metadata, Muxer, Options, Output, Packet, Rational, Result, Stream,
};
use std::collections::VecDeque;
use std::io::Write;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ListType {
    Flat,
    Csv,
    M3u8,
    Ffconcat,
}

#[derive(Clone, Debug, Default)]
struct Entry {
    index: i64,
    start_time: f64,
    end_time: f64,
    /// Microseconds.
    start_pts: i64,
    filename: String,
    last_duration: i64,
}

enum Cut {
    Time(i64),
    Times(Vec<i64>),
    Frames(Vec<u64>),
}

pub struct SegmentMuxer {
    pattern: String,
    format_name: Option<String>,
    format_opts: Options,
    cut: Cut,
    time_delta: i64,
    clock: Option<ClockCut>,
    use_strftime: bool,
    reset_timestamps: bool,
    initial_offset: i64,
    write_empty: bool,
    break_non_keyframes: bool,
    reference: Option<String>,
    wrap: i64,
    list: Option<String>,
    list_type: ListType,
    list_size: usize,
    list_live: bool,
    list_cache: bool,
    entry_prefix: String,

    desc: Option<&'static FormatDesc>,
    streams: Vec<Stream>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    tbs: Vec<Rational>,
    /// The shift of the whole output, and the one inside each file.
    outer: Option<NegShift>,
    inner: Option<NegShift>,
    ref_stream: usize,
    /// Microseconds.
    ref_first_pts: Option<i64>,
    cur: Option<Box<dyn Muxer>>,
    segment_idx: i64,
    wrap_count: i64,
    segment_count: u64,
    segment_frame_count: u64,
    frame_count: u64,
    cut_pending: bool,
    entry: Entry,
    entries: VecDeque<Entry>,
    list_file: Option<std::fs::File>,
}

/// `-segment_atclocktime 1`: cut when the wall clock crosses a multiple of the segment time.
struct ClockCut {
    offset: i64,
    wrap_duration: i64,
    last_val: i64,
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let pattern = strip_file_url(out.name()).to_string();
    let time = parse_duration_us(opts, "segment_time")?;
    let times = opts.get("segment_times");
    let frames = opts.get("segment_frames");
    if (time.is_some() as u8) + (times.is_some() as u8) + (frames.is_some() as u8) > 1 {
        return Err(Error::arg(
            "segment: segment_time, segment_times, and segment_frames options are mutually exclusive, select just one of them",
        ));
    }
    let cut = if let Some(t) = times {
        let mut v = Vec::new();
        for part in t.split(',') {
            let us = super::duration_us(part).ok_or_else(|| {
                Error::arg(format!("segment: invalid time duration specification '{part}' for times list"))
            })?;
            if v.last().map_or(false, |l| *l > us) {
                return Err(Error::arg(format!(
                    "segment: specified time {:.6} is smaller than the last time {:.6}",
                    us as f64 / 1e6,
                    *v.last().unwrap() as f64 / 1e6
                )));
            }
            v.push(us);
        }
        Cut::Times(v)
    } else if let Some(f) = frames {
        let mut v: Vec<u64> = Vec::new();
        for part in f.split(',') {
            let n: u64 = part
                .trim()
                .parse()
                .map_err(|_| Error::arg(format!("segment: invalid argument '{part}', must be a positive integer")))?;
            if v.last().map_or(false, |l| *l > n) {
                return Err(Error::arg(format!(
                    "segment: specified frame {n} is smaller than the last frame {}",
                    v.last().unwrap()
                )));
            }
            v.push(n);
        }
        Cut::Frames(v)
    } else {
        let t = time.unwrap_or(2_000_000);
        if t <= 0 {
            return Err(Error::arg("segment: segment_time must be greater than zero"));
        }
        Cut::Time(t)
    };
    let clock = if opts.get_bool("segment_atclocktime", false) {
        let Cut::Time(t) = cut else {
            return Err(Error::arg("segment: segment_atclocktime needs segment_time"));
        };
        Some(ClockCut {
            offset: parse_duration_us(opts, "segment_clocktime_offset")?.unwrap_or(0),
            wrap_duration: parse_duration_us(opts, "segment_clocktime_wrap_duration")?.unwrap_or(i64::MAX).min(t),
            last_val: 0,
        })
    } else {
        None
    };
    for unsupported in ["segment_header_filename", "increment_tc"] {
        if opts.contains(unsupported) && opts.get(unsupported) != Some("0") {
            return Err(Error::unsupported(format!("segment: the option '{unsupported}' is not supported")));
        }
    }
    for must_be_on in ["individual_header_trailer", "write_header_trailer"] {
        if !opts.get_bool(must_be_on, true) {
            return Err(Error::unsupported(format!("segment: {must_be_on}=0 is not supported")));
        }
    }
    let list = opts.get("segment_list").map(|s| strip_file_url(s).to_string());
    let list_type = match opts.get("segment_list_type") {
        Some("flat") | Some("0") => ListType::Flat,
        Some("csv") | Some("ext") | Some("1") | Some("3") => ListType::Csv,
        Some("m3u8") | Some("hls") | Some("2") => ListType::M3u8,
        Some("ffconcat") | Some("4") => ListType::Ffconcat,
        Some(o) => return Err(Error::arg(format!("segment: unknown segment_list_type '{o}'"))),
        None => match list.as_deref().map(fffmpeg_core::registry::extension_of).as_deref() {
            Some("csv") | Some("ext") => ListType::Csv,
            Some("m3u8") => ListType::M3u8,
            Some("ffcat") | Some("ffconcat") => ListType::Ffconcat,
            _ => ListType::Flat,
        },
    };
    let list_flags = flags_of(opts.get("segment_list_flags"), &["cache"]);
    let mut format_opts = dict(opts.get("segment_format_options"));
    if let (Some(d), false) = (opts.get("muxdelay"), format_opts.contains("muxdelay")) {
        // the delay of the output is the delay of its segments
        format_opts.set("muxdelay", d);
    }
    let m = SegmentMuxer {
        pattern,
        format_name: opts.get("segment_format").map(|s| s.to_string()),
        format_opts,
        cut,
        time_delta: parse_duration_us(opts, "segment_time_delta")?.unwrap_or(0),
        clock,
        use_strftime: opts.get_bool("strftime", false),
        reset_timestamps: opts.get_bool("reset_timestamps", false),
        initial_offset: parse_duration_us(opts, "initial_offset")?.unwrap_or(0),
        write_empty: opts.get_bool("write_empty_segments", false),
        break_non_keyframes: opts.get_bool("break_non_keyframes", false),
        reference: opts.get("reference_stream").filter(|s| *s != "auto").map(|s| s.to_string()),
        wrap: opts.get_parsed::<i64>("segment_wrap")?.unwrap_or(0).max(0),
        list,
        list_type,
        list_size: opts.get_parsed::<usize>("segment_list_size")?.unwrap_or(0),
        list_live: list_flags.iter().any(|f| f == "live"),
        list_cache: list_flags.iter().any(|f| f == "cache"),
        entry_prefix: opts.get("segment_list_entry_prefix").unwrap_or("").to_string(),
        desc: None,
        streams: Vec::new(),
        metadata: Metadata::new(),
        chapters: Vec::new(),
        tbs: Vec::new(),
        outer: None,
        inner: None,
        ref_stream: 0,
        ref_first_pts: None,
        cur: None,
        segment_idx: opts.get_parsed::<i64>("segment_start_number")?.unwrap_or(0),
        wrap_count: 0,
        segment_count: 0,
        segment_frame_count: 0,
        frame_count: 0,
        cut_pending: false,
        entry: Entry::default(),
        entries: VecDeque::new(),
        list_file: None,
    };
    Ok(Box::new(m))
}

/// `"` quoting of the CSV list (only when the field needs it).
fn csv_escape(s: &str) -> String {
    if s.contains(['"', ',', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Backslash escaping of the ffconcat list.
fn concat_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        if matches!(c, '\'' | '\\' | ' ' | '\t' | '\n' | '\r') {
            o.push('\\');
        }
        o.push(c);
    }
    o
}

impl SegmentMuxer {
    fn pick_reference(&self, streams: &[Stream]) -> Result<usize> {
        if let Some(spec) = &self.reference {
            if let Ok(i) = spec.parse::<usize>() {
                if i < streams.len() {
                    return Ok(i);
                }
            }
            let (kind, n) = spec.split_once(':').unwrap_or((spec.as_str(), "0"));
            let media = match kind {
                "v" | "V" => Some(MediaType::Video),
                "a" => Some(MediaType::Audio),
                "s" => Some(MediaType::Subtitle),
                "d" => Some(MediaType::Data),
                _ => None,
            };
            if let (Some(media), Ok(n)) = (media, n.parse::<usize>()) {
                if let Some(s) = streams.iter().filter(|s| s.media_type() == media).nth(n) {
                    return Ok(s.index);
                }
            }
            return Err(Error::arg(format!("segment: invalid reference stream specifier '{spec}'")));
        }
        // the first stream of the "best" type: video (not a cover), audio, subtitle, data
        for media in [MediaType::Video, MediaType::Audio, MediaType::Subtitle, MediaType::Data, MediaType::Attachment] {
            if let Some(i) = streams
                .iter()
                .position(|s| s.media_type() == media && !(media == MediaType::Video && s.disposition.attached_pic))
            {
                return Ok(i);
            }
        }
        Ok(0)
    }

    fn segment_name(&self) -> Result<String> {
        let bad = || Error::arg(format!("segment: Invalid segment filename template '{}'", self.pattern));
        if self.use_strftime {
            return super::clock::strftime_now(&self.pattern).ok_or_else(bad);
        }
        frame_filename(&self.pattern, self.segment_idx).ok_or_else(bad)
    }

    fn segment_start(&mut self) -> Result<()> {
        let name = self.segment_name()?;
        let desc = self.desc.ok_or_else(|| Error::arg("segment: no format"))?;
        let mut m = create_inner(desc, &name, &self.format_opts)?;
        if !self.chapters.is_empty() {
            m.set_chapters(&self.chapters);
        }
        m.write_header(&self.streams, &self.metadata)?;
        self.cur = Some(m);
        if let Some(i) = self.inner.as_mut() {
            i.reset();
        }
        self.entry.filename = format!("{}{}", self.entry_prefix, basename(&name));
        self.segment_frame_count = 0;
        crate::log_verbose!("[segment] Opening '{name}' for writing");
        Ok(())
    }

    fn list_header(&self, s: &mut String) {
        match self.list_type {
            ListType::M3u8 => {
                let first = self.entries.front().map_or(self.entry.index, |e| e.index);
                let max = self.entries.iter().map(|e| e.end_time - e.start_time).fold(0.0f64, f64::max);
                s.push_str("#EXTM3U\n#EXT-X-VERSION:3\n");
                s.push_str(&format!("#EXT-X-MEDIA-SEQUENCE:{first}\n"));
                s.push_str(&format!("#EXT-X-ALLOW-CACHE:{}\n", if self.list_cache { "YES" } else { "NO" }));
                s.push_str(&format!("#EXT-X-TARGETDURATION:{}\n", max.ceil() as i64));
            }
            ListType::Ffconcat => s.push_str("ffconcat version 1.0\n"),
            _ => {}
        }
    }

    fn list_entry(&self, e: &Entry, s: &mut String) {
        match self.list_type {
            ListType::Flat => s.push_str(&format!("{}\n", e.filename)),
            ListType::Csv => {
                s.push_str(&format!("{},{:.6},{:.6}\n", csv_escape(&e.filename), e.start_time, e.end_time))
            }
            ListType::M3u8 => s.push_str(&format!("#EXTINF:{:.6},\n{}\n", e.end_time - e.start_time, e.filename)),
            ListType::Ffconcat => s.push_str(&format!("file {}\n", concat_escape(&e.filename))),
        }
    }

    fn write_list_file(&self, text: &str) -> Result<()> {
        let Some(path) = &self.list else { return Ok(()) };
        if self.list_live {
            let tmp = format!("{path}.tmp");
            std::fs::write(&tmp, text)?;
            std::fs::rename(&tmp, path)?;
        } else {
            std::fs::write(path, text)?;
        }
        Ok(())
    }

    fn segment_end(&mut self, last: bool) -> Result<()> {
        let Some(mut m) = self.cur.take() else { return Ok(()) };
        if let Some(i) = self.inner.as_mut() {
            for p in i.flush() {
                m.write_packet(&p)?;
            }
        }
        m.write_trailer()?;
        drop(m);
        if self.list.is_some() {
            if self.list_size > 0 || self.list_type == ListType::M3u8 {
                self.entries.push_back(self.entry.clone());
                while self.list_size > 0 && self.entries.len() > self.list_size {
                    self.entries.pop_front();
                }
                let mut s = String::new();
                self.list_header(&mut s);
                for e in &self.entries {
                    self.list_entry(e, &mut s);
                }
                if last && self.list_type == ListType::M3u8 {
                    s.push_str("#EXT-X-ENDLIST\n");
                }
                self.write_list_file(&s)?;
            } else if self.list_file.is_some() {
                let mut s = String::new();
                self.list_entry(&self.entry, &mut s);
                let f = self.list_file.as_mut().unwrap();
                f.write_all(s.as_bytes())?;
                f.flush()?;
            }
        }
        crate::log_verbose!("[segment] segment:'{}' count:{} ended", self.entry.filename, self.segment_count);
        self.segment_count += 1;
        Ok(())
    }

    /// The end of the current segment relative to the first reference packet, in
    /// microseconds, or the frame number at which it ends.
    fn target(&self) -> (i64, u64) {
        let n = self.segment_count as usize;
        match &self.cut {
            Cut::Times(t) => (t.get(n).copied().unwrap_or(i64::MAX), u64::MAX),
            Cut::Frames(f) => (i64::MAX, f.get(n).copied().unwrap_or(u64::MAX)),
            Cut::Time(t) => (t.saturating_mul(n as i64 + 1), u64::MAX),
        }
    }
}

/// `a` (in `tb` units) compared with `us` microseconds.
fn cmp_ts(a: i64, tb: Rational, us: i64) -> std::cmp::Ordering {
    (a as i128 * tb.num as i128 * 1_000_000).cmp(&(us as i128 * tb.den as i128))
}

impl Muxer for SegmentMuxer {
    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }

    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if !self.use_strftime && frame_filename(&self.pattern, 0).is_none() {
            return Err(Error::arg(format!("segment: Invalid segment filename template '{}'", self.pattern)));
        }
        let desc = inner_format(self.format_name.as_deref(), &self.pattern)?;
        if matches!(desc.name, "segment" | "tee") {
            return Err(Error::arg(format!("segment: the segment format cannot be '{}'", desc.name)));
        }
        for s in streams {
            if !desc.supports_codec(s.params.codec_id) {
                return Err(Error::arg(format!(
                    "segment: the '{}' format cannot store '{}' streams",
                    desc.name, s.params.codec_id
                )));
            }
        }
        self.desc = Some(desc);
        self.streams = streams.to_vec();
        for st in &mut self.streams {
            // nothing starts below zero in a segment: there is no priming to cut away
            st.params.initial_padding = 0;
        }
        self.metadata = metadata.clone();
        self.tbs = streams.iter().map(|s| muxer_time_base(desc.name, s)).collect();
        self.outer = Some(NegShift::new(&self.tbs, false, true));
        self.inner =
            Some(NegShift::new(&self.tbs, matches!(desc.name, "matroska" | "webm"), !super::is_mov_family(desc.name)));
        self.ref_stream = self.pick_reference(streams)?;
        self.entry.index = self.segment_idx;
        if let Some(path) = &self.list {
            if self.list_size == 0 && self.list_type != ListType::M3u8 {
                let mut f = std::fs::File::create(path)
                    .map_err(|e| Error::Io(std::io::Error::new(e.kind(), format!("{path}: {e}"))))?;
                let mut s = String::new();
                self.list_header(&mut s);
                f.write_all(s.as_bytes())?;
                self.list_file = Some(f);
            } else {
                let mut s = String::new();
                self.list_header(&mut s);
                self.write_list_file(&s)?;
            }
        }
        self.segment_start()
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let si = packet.stream_index;
        if self.cur.is_none() || si >= self.tbs.len() {
            return Err(Error::arg("segment: write_packet before write_header"));
        }
        let p = packet_in(packet, self.tbs[si]);
        let ready = self.outer.as_mut().map(|o| o.push(p)).unwrap_or_default();
        for p in ready {
            self.process(p)?;
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        let ready = self.outer.as_mut().map(|o| o.flush()).unwrap_or_default();
        for p in ready {
            self.process(p)?;
        }
        self.segment_end(true)?;
        self.list_file = None;
        Ok(())
    }
}

impl SegmentMuxer {
    /// One packet in the time base of the segment format, after the shift of the output.
    fn process(&mut self, mut packet: Packet) -> Result<()> {
        let si = packet.stream_index;
        let tb = self.tbs[si];
        let pts = packet.pts;
        let dur = packet.duration;
        let is_ref = si == self.ref_stream;
        if is_ref && self.ref_first_pts.is_none() {
            // (rounded to a microsecond: a first timestamp that rounds up delays every cut
            // to the next key frame, exactly as it does in ffmpeg)
            self.ref_first_pts = pts.map(|p| rescale(p, tb, Rational::MICROS));
        }
        if let (Some(c), true) = (self.clock.as_mut(), is_ref) {
            let Cut::Time(t) = self.cut else { unreachable!() };
            let wrapped = (super::clock::local_micros_of_day() + c.offset).rem_euclid(t);
            if wrapped < c.last_val && wrapped < c.wrap_duration {
                self.cut_pending = true;
            }
            c.last_val = wrapped;
        }
        loop {
            let (end_us, start_frame) = self.target();
            let by_time = match (pts, self.clock.is_some(), end_us) {
                (_, true, _) | (None, _, _) | (_, _, i64::MAX) => false,
                (Some(p), false, end) => {
                    let limit = self.ref_first_pts.unwrap_or(0).saturating_add(end) - self.time_delta;
                    cmp_ts(p, tb, limit) != std::cmp::Ordering::Less
                }
            };
            let cut = is_ref
                && (packet.key || self.break_non_keyframes)
                && (self.segment_frame_count > 0 || self.write_empty)
                && (self.cut_pending || self.frame_count >= start_frame || by_time);
            if !cut {
                break;
            }
            let pts_s = pts.unwrap_or(0) as f64 * (tb.num as f64 / tb.den as f64);
            if self.entry.last_duration == 0 {
                self.entry.end_time = pts_s;
            }
            self.segment_end(false)?;
            self.segment_idx += 1;
            if self.wrap > 0 && self.segment_idx % self.wrap == 0 {
                self.segment_idx %= self.wrap;
                self.wrap_count += 1;
            }
            self.entry.index = self.segment_idx + self.wrap_count * self.wrap;
            self.entry.start_time = pts_s;
            self.entry.start_pts = rescale(pts.unwrap_or(0), tb, Rational::MICROS);
            self.entry.end_time = pts_s;
            self.entry.last_duration = 0;
            self.segment_start()?;
            self.cut_pending = false;
            let again = self.write_empty && !matches!(self.cut, Cut::Frames(_)) && self.clock.is_none();
            if !again {
                break;
            }
        }
        if is_ref {
            if let Some(p) = pts {
                let end = (p + dur) as f64 * (tb.num as f64 / tb.den as f64);
                self.entry.end_time = self.entry.end_time.max(end);
            }
            self.entry.last_duration = dur;
        }
        let offset_us = self.initial_offset - if self.reset_timestamps { self.entry.start_pts } else { 0 };
        if offset_us != 0 {
            let off = rescale(offset_us, Rational::MICROS, tb);
            packet.pts = packet.pts.map(|t| t + off);
            packet.dts = packet.dts.map(|t| t + off);
        }
        let ready = self.inner.as_mut().map(|i| i.push(packet)).unwrap_or_default();
        let m = self.cur.as_mut().unwrap();
        for p in ready {
            m.write_packet(&p)?;
        }
        self.segment_frame_count += 1;
        if is_ref {
            self.frame_count += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escaping() {
        assert_eq!(csv_escape("a.ts"), "a.ts");
        assert_eq!(csv_escape("http://x/c,2.ts"), "\"http://x/c,2.ts\"");
        assert_eq!(csv_escape("a\"b"), "\"a\"\"b\"");
        assert_eq!(concat_escape("a b0.ts"), "a\\ b0.ts");
        assert_eq!(concat_escape("it's"), "it\\'s");
    }

    #[test]
    fn option_errors() {
        let mut o = Options::new();
        o.set("segment_time", "2");
        o.set("segment_times", "1,2");
        assert!(create(Output::null("a%d.ts"), &o).is_err());
        let mut o = Options::new();
        o.set("segment_times", "3,2");
        assert!(create(Output::null("a%d.ts"), &o).is_err());
        let mut o = Options::new();
        o.set("segment_list_type", "nope");
        assert!(create(Output::null("a%d.ts"), &o).is_err());
    }
}
