//! Muxers that write through other muxers: `segment` (any inner format), `hls`
//! (MPEG-TS or fragmented MP4 segments, media and master playlists), `dash` and `tee`.
//!
//! They live in the engine crate because they need the whole [`Registry`] to create the
//! inner muxers.
use fffmpeg_core::{
    rescale, CodecId, Error, FormatDesc, MediaType, Muxer, Options, Output, Packet, Rational, Registry, Result, Stream,
};

pub mod clock;
pub mod dash;
pub mod fifo;
pub mod fmp4;
pub mod hls;
mod place;
pub mod segment;
pub mod tee;

pub(crate) use hls::codec_string as hls_codec_string;

pub(crate) fn strip_file_url(url: &str) -> &str {
    url.strip_prefix("file://").or_else(|| url.strip_prefix("file:")).unwrap_or(url)
}

/// Where the last path component starts: behind the last `/`, on Windows behind the
/// last `\\` or drive colon as well (as ffmpeg's `av_basename` does there).
fn name_start(path: &str) -> usize {
    let separator = |c: char| c == '/' || (cfg!(windows) && (c == '\\' || c == ':'));
    path.rfind(separator).map_or(0, |i| i + 1)
}

/// The last path component.
pub(crate) fn basename(path: &str) -> &str {
    &path[name_start(path)..]
}

/// The directory part of a path including the trailing separator (empty when there is none).
pub(crate) fn dirname(path: &str) -> &str {
    &path[..name_start(path)]
}

/// Expand the single `%d` / `%0Nd` of a file name pattern the way ffmpeg does: the width
/// always pads with zeros, `%%` is a percent sign, and anything else (no number, two
/// numbers, another conversion) is an error (`None`).
pub(crate) fn frame_filename(pattern: &str, n: i64) -> Option<String> {
    expand_number(pattern, 'd', n, false)
}

/// Like [`frame_filename`] for another conversion letter (`%v` of HLS variants). With
/// `optional` a pattern without the conversion is returned unchanged.
pub(crate) fn expand_number(pattern: &str, letter: char, n: i64, optional: bool) -> Option<String> {
    let mut out = String::with_capacity(pattern.len() + 8);
    let mut found = false;
    let mut it = pattern.chars().peekable();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        if it.peek() == Some(&'%') {
            it.next();
            if optional {
                // left for a later pass
                out.push_str("%%");
            } else {
                out.push('%');
            }
            continue;
        }
        let mut width = 0usize;
        let mut spec = String::from("%");
        while let Some(d) = it.peek().and_then(|c| c.to_digit(10)) {
            width = (width * 10 + d as usize).min(64);
            spec.push(it.next().unwrap());
        }
        match it.peek() {
            Some(&l) if l == letter => {
                it.next();
                if found {
                    return None;
                }
                found = true;
                out.push_str(&format!("{n:0width$}"));
            }
            _ if optional => out.push_str(&spec),
            _ => return None,
        }
    }
    (found || optional).then_some(out)
}

/// A duration option: seconds (`2`, `0.5`) or `hh:mm:ss[.xxx]`, as microseconds.
pub(crate) fn parse_duration_us(opts: &Options, key: &str) -> Result<Option<i64>> {
    let Some(v) = opts.get(key) else { return Ok(None) };
    duration_us(v).map(Some).ok_or_else(|| Error::arg(format!("invalid value '{v}' for option '{key}'")))
}

pub(crate) fn duration_us(v: &str) -> Option<i64> {
    let v = v.trim();
    match v.parse::<f64>() {
        Ok(f) if f.is_finite() => Some((f * 1e6).round() as i64),
        _ => fffmpeg_core::rational::parse_time(v),
    }
}

/// `+a-b` / `a+b` flag lists.
pub(crate) fn flags_of(value: Option<&str>, defaults: &[&str]) -> Vec<String> {
    let mut set: Vec<String> = defaults.iter().map(|s| s.to_string()).collect();
    let Some(v) = value else { return set };
    let v = v.trim();
    if !v.starts_with(['+', '-']) {
        set.clear();
    }
    let mut add = true;
    let mut cur = String::new();
    let apply = |name: &str, add: bool, set: &mut Vec<String>| {
        if name.is_empty() {
            return;
        }
        set.retain(|s| s != name);
        if add {
            set.push(name.to_string());
        }
    };
    for c in v.chars() {
        match c {
            '+' | '-' | '|' | ',' => {
                apply(cur.trim(), add, &mut set);
                cur.clear();
                add = c != '-';
            }
            _ => cur.push(c),
        }
    }
    apply(cur.trim(), add, &mut set);
    set
}

/// `key=value:key2=value2` dictionaries (`-segment_format_options`, `-hls_ts_options`).
pub(crate) fn dict(value: Option<&str>) -> Options {
    let mut o = Options::new();
    let Some(v) = value else { return o };
    for part in fffmpeg_core::options::split_escaped(v, ':') {
        if let Some((k, val)) = part.split_once('=') {
            o.set(k.trim(), fffmpeg_core::options::unescape(val));
        }
    }
    o
}

/// The muxer for `format` (a `-f` name) or, without one, for the extension of `filename`.
pub(crate) fn inner_format(format: Option<&str>, filename: &str) -> Result<&'static FormatDesc> {
    let reg = crate::registry();
    match format {
        Some(name) => {
            reg.muxer_by_name(name).ok_or_else(|| Error::not_found(format!("unknown output format '{name}'")))
        }
        None => reg.muxer_for_filename(filename).ok_or_else(|| {
            Error::arg(format!("unable to choose an output format for '{filename}'; use a standard extension"))
        }),
    }
}

/// `e` with a message that says what was being done; the kind of the error (a missing
/// directory, an invalid argument ...) stays, the exit status depends on it.
pub(crate) fn with_context<E: Into<Error>>(msg: String, e: E) -> Error {
    match e.into() {
        Error::Io(io) => Error::Io(std::io::Error::new(io.kind(), msg)),
        Error::InvalidArgument(_) => Error::InvalidArgument(msg),
        Error::Unsupported(_) => Error::Unsupported(msg),
        Error::NotFound(_) => Error::NotFound(msg),
        _ => Error::InvalidData(msg),
    }
}

/// The MP4 flavours: they keep timestamps below zero (edit lists).
pub(crate) fn is_mov_family(name: &str) -> bool {
    matches!(name, "mp4" | "mov" | "ipod" | "3gp" | "3g2" | "f4v" | "ismv")
}

/// Create a muxer of `desc` writing to `path`.
pub(crate) fn create_inner(desc: &FormatDesc, path: &str, opts: &Options) -> Result<Box<dyn Muxer>> {
    let out = if desc.no_file { Output::null(path) } else { Output::create_with(path, opts)? };
    create_on(desc, out, opts)
}

/// The muxer of a format on an output, heeding `-flush_packets`: 1 hands every packet on at
/// once, 0 only full buffers. By default a pipe or a connection gets what there is whenever
/// nothing more comes, so that a reader is not kept waiting, and a file full buffers.
pub(crate) fn create_on(desc: &FormatDesc, mut out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let how = opts.get("flush_packets").map(str::trim).unwrap_or("-1");
    let how = how.parse::<i32>().map_err(|_| Error::arg(format!("invalid value '{how}' for -flush_packets")))?;
    let flusher = if how == 0 { None } else { out.flusher(how > 0) };
    let muxer = (desc.muxer.ok_or_else(|| Error::arg(format!("'{}' is not an output format", desc.name)))?)(out, opts)?;
    Ok(match flusher {
        Some(flusher) => Box::new(Prompt { muxer, flusher, always: how > 0 }),
        None => muxer,
    })
}

/// A muxer whose output does not keep what is written waiting.
struct Prompt {
    muxer: Box<dyn Muxer>,
    flusher: fffmpeg_core::io::Flusher,
    always: bool,
}

impl Muxer for Prompt {
    fn write_header(&mut self, streams: &[Stream], metadata: &fffmpeg_core::Metadata) -> Result<()> {
        self.muxer.write_header(streams, metadata)
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        self.muxer.write_packet(packet)?;
        if self.always {
            self.flusher.flush()?;
        }
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.muxer.write_trailer()
    }
    fn idle(&mut self) -> Result<()> {
        self.muxer.idle()?;
        self.flusher.flush()
    }
    fn set_chapters(&mut self, chapters: &[fffmpeg_core::traits::Chapter]) {
        self.muxer.set_chapters(chapters)
    }
    fn first_timestamps(&mut self, firsts: &[(usize, i64)]) {
        self.muxer.first_timestamps(firsts)
    }
    fn time_base(&self, stream: usize) -> Option<Rational> {
        self.muxer.time_base(stream)
    }
    fn description(&self) -> Option<String> {
        self.muxer.description()
    }
}

/// The time base an ffmpeg muxer of this name gives a stream: segment boundaries and the
/// times in segment lists are computed in it.
pub(crate) fn muxer_time_base(format: &str, st: &Stream) -> Rational {
    let audio_tb = |st: &Stream| {
        if st.params.sample_rate > 0 {
            Rational::new(1, st.params.sample_rate as i64)
        } else {
            st.time_base
        }
    };
    match format {
        "mpegts" => Rational::new(1, 90000),
        "matroska" | "webm" | "flv" => Rational::new(1, 1000),
        "mp4" | "mov" | "ipod" | "3gp" | "3g2" | "f4v" => match st.media_type() {
            MediaType::Audio => audio_tb(st),
            MediaType::Video => {
                let mut den = st.time_base.den.max(1);
                while den < 10000 {
                    den *= 2;
                }
                Rational::new(1, den)
            }
            _ => st.time_base,
        },
        "mp3" => Rational::new(1, 14_112_000),
        "ogg" | "opus" if st.params.codec_id == CodecId::Opus => Rational::new(1, 48000),
        "wav" | "flac" | "aiff" | "au" | "ogg" | "caf" | "w64" | "adts" if st.media_type() == MediaType::Audio => {
            audio_tb(st)
        }
        _ => st.time_base,
    }
}

/// `packet` with its timestamps in `tb`.
pub(crate) fn packet_in(packet: &Packet, tb: Rational) -> Packet {
    let mut p = packet.clone();
    if p.time_base != tb {
        p.pts = p.pts.map(|t| rescale(t, packet.time_base, tb));
        p.dts = p.dts.map(|t| rescale(t, packet.time_base, tb));
        p.duration = rescale(packet.duration, packet.time_base, tb);
        p.time_base = tb;
    }
    p
}

/// What a muxer does about timestamps below zero at its start: the first packets are
/// held until every stream has one, the smallest timestamp among them decides, and when
/// it is negative every stream is moved up by it (rounded up to a tick of its time base).
pub(crate) struct NegShift {
    tbs: Vec<Rational>,
    use_pts: bool,
    enabled: bool,
    seen: Vec<bool>,
    queue: Vec<Packet>,
    offsets: Option<Vec<i64>>,
}

impl NegShift {
    /// Packets beyond this are not held back for a stream that stays silent.
    const MAX_HELD: usize = 1024;

    pub(crate) fn new(tbs: &[Rational], use_pts: bool, enabled: bool) -> Self {
        NegShift { tbs: tbs.to_vec(), use_pts, enabled, seen: vec![false; tbs.len()], queue: Vec::new(), offsets: None }
    }

    /// Do not wait for packets of stream `i`.
    pub(crate) fn ignore(&mut self, i: usize) {
        if let Some(s) = self.seen.get_mut(i) {
            *s = true;
        }
    }

    /// Start over (a new file).
    pub(crate) fn reset(&mut self) {
        self.seen.iter_mut().for_each(|s| *s = false);
        self.queue.clear();
        self.offsets = None;
    }

    fn apply(&self, mut p: Packet) -> Packet {
        if let Some(off) = self.offsets.as_ref().and_then(|o| o.get(p.stream_index)).copied() {
            if off != 0 {
                p.pts = p.pts.map(|t| t + off);
                p.dts = p.dts.map(|t| t + off);
            }
        }
        p
    }

    fn decide(&mut self) -> Vec<Packet> {
        let mut min: Option<(i64, Rational)> = None;
        let mut first = vec![true; self.tbs.len()];
        for p in &self.queue {
            let Some(f) = first.get_mut(p.stream_index) else { continue };
            if !std::mem::replace(f, false) {
                continue;
            }
            let ts = if self.use_pts { p.pts.or(p.dts) } else { p.dts.or(p.pts) };
            let (Some(ts), Some(tb)) = (ts, self.tbs.get(p.stream_index).copied()) else { continue };
            let less = match min {
                None => true,
                Some((m, mtb)) => {
                    (ts as i128 * tb.num as i128 * mtb.den as i128) < (m as i128 * mtb.num as i128 * tb.den as i128)
                }
            };
            if less {
                min = Some((ts, tb));
            }
        }
        let mut offsets = vec![0i64; self.tbs.len()];
        if let Some((m, mtb)) = min.filter(|(m, _)| *m < 0 && self.enabled) {
            for (o, tb) in offsets.iter_mut().zip(&self.tbs) {
                let num = -(m as i128) * mtb.num as i128 * tb.den as i128;
                let den = (mtb.den as i128 * tb.num as i128).max(1);
                *o = ((num + den - 1).div_euclid(den)) as i64;
            }
        }
        self.offsets = Some(offsets);
        let held = std::mem::take(&mut self.queue);
        held.into_iter().map(|p| self.apply(p)).collect()
    }

    /// Take a packet (in the time base of its stream); what comes back is ready to write.
    pub(crate) fn push(&mut self, p: Packet) -> Vec<Packet> {
        if self.offsets.is_some() {
            return vec![self.apply(p)];
        }
        if let Some(s) = self.seen.get_mut(p.stream_index) {
            *s = true;
        }
        self.queue.push(p);
        if self.seen.iter().all(|s| *s) || self.queue.len() >= Self::MAX_HELD {
            return self.decide();
        }
        Vec::new()
    }

    /// The packets still held (the end of the file came before every stream showed up).
    pub(crate) fn flush(&mut self) -> Vec<Packet> {
        if self.offsets.is_some() {
            return Vec::new();
        }
        self.decide()
    }
}

/// `guess_codec` of the segmenting formats: the default codecs of the format the file
/// name selects (what `av_guess_codec` does for `segment`).
fn guess_by_filename(filename: &str, media: MediaType) -> Option<CodecId> {
    let reg = crate::registry();
    let name = filename.split('|').next().unwrap_or(filename);
    let desc = reg.muxer_for_filename(name).filter(|d| !matches!(d.name, "segment" | "tee"))?;
    if let Some(g) = desc.guess_codec {
        if let Some(id) = g(name, media) {
            return Some(id);
        }
    }
    let id = match media {
        MediaType::Video => desc.default_video,
        MediaType::Audio => desc.default_audio,
        MediaType::Subtitle => desc.default_subtitle,
        _ => CodecId::Unknown,
    };
    (id != CodecId::Unknown).then_some(id)
}

/// Replace the segmenting muxers of the format crates with the generic ones and add
/// `dash` and `tee`.
pub fn register(reg: &mut Registry) {
    reg.formats.retain(|f| !(f.name == "segment" && f.demuxer.is_none()));
    reg.add_format(FormatDesc {
        aliases: &["stream_segment", "ssegment"],
        muxer: Some(segment::create),
        no_file: true,
        global_header: true,
        guess_codec: Some(guess_by_filename),
        ..FormatDesc::new("segment", "segment")
    });
    match reg.formats.iter_mut().find(|f| f.name == "hls") {
        Some(f) => {
            f.muxer = Some(hls::create);
            f.codecs = &[];
            f.global_header = true;
            f.no_file = true;
            f.default_video = CodecId::H264;
            f.default_audio = CodecId::Aac;
            f.default_subtitle = CodecId::WebVtt;
        }
        None => reg.add_format(FormatDesc {
            aliases: &["applehttp"],
            extensions: &["m3u8"],
            muxer: Some(hls::create),
            default_video: CodecId::H264,
            default_audio: CodecId::Aac,
            default_subtitle: CodecId::WebVtt,
            no_file: true,
            global_header: true,
            ..FormatDesc::new("hls", "Apple HTTP Live Streaming")
        }),
    }
    reg.add_format(FormatDesc {
        extensions: &["mpd"],
        muxer: Some(dash::create),
        default_video: CodecId::H264,
        default_audio: CodecId::Aac,
        no_file: true,
        global_header: true,
        ..FormatDesc::new("dash", "DASH Muxer")
    });
    reg.add_format(FormatDesc {
        muxer: Some(fifo::create),
        no_file: true,
        ..FormatDesc::new("fifo", "FIFO queue pseudo-muxer")
    });
    reg.add_format(FormatDesc {
        muxer: Some(tee::create),
        no_file: true,
        global_header: true,
        guess_codec: Some(guess_by_filename),
        ..FormatDesc::new("tee", "Multiple muxer tee")
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns() {
        assert_eq!(frame_filename("out%d.ts", 7).as_deref(), Some("out7.ts"));
        assert_eq!(frame_filename("a/b%03d.ts", 7).as_deref(), Some("a/b007.ts"));
        // a width without a leading zero pads with zeros too, as av_get_frame_filename does
        assert_eq!(frame_filename("100%%_%5d.ts", 42).as_deref(), Some("100%_00042.ts"));
        assert_eq!(frame_filename("plain.ts", 1), None);
        assert_eq!(frame_filename("bad%s.ts", 1), None);
        assert_eq!(frame_filename("two%d_%d.ts", 1), None);
        assert_eq!(expand_number("v%v/seg%d.ts", 'v', 1, true).as_deref(), Some("v1/seg%d.ts"));
        assert_eq!(expand_number("seg%d.ts", 'v', 1, true).as_deref(), Some("seg%d.ts"));
    }

    #[test]
    fn flags_and_dicts() {
        assert_eq!(flags_of(Some("+live"), &["cache"]), vec!["cache", "live"]);
        assert_eq!(flags_of(Some("live"), &["cache"]), vec!["live"]);
        assert_eq!(flags_of(Some("-cache"), &["cache"]), Vec::<String>::new());
        assert_eq!(flags_of(Some("a+b"), &[]), vec!["a", "b"]);
        let d = dict(Some("movflags=+faststart:brand=mp42"));
        assert_eq!((d.get("movflags"), d.get("brand")), (Some("+faststart"), Some("mp42")));
        assert_eq!(duration_us("2"), Some(2_000_000));
        assert_eq!(duration_us("00:01:00.5"), Some(60_500_000));
    }

    fn pcm_packets(n: usize, first_pts: i64) -> (Stream, Vec<Packet>) {
        let mut params = fffmpeg_core::CodecParameters::new(CodecId::PcmS16le);
        params.sample_rate = 8000;
        params.channels = 1;
        let st = Stream::new(0, params, Rational::new(1, 8000));
        let packets = (0..n)
            .map(|i| {
                let mut p = Packet::new(0, vec![i as u8; 1600]);
                p.time_base = Rational::new(1, 8000);
                p.pts = Some(first_pts + i as i64 * 800);
                p.dts = p.pts;
                p.duration = 800;
                p.key = true;
                p
            })
            .collect();
        (st, packets)
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fffmpeg-segmux-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn negative_timestamps_move_up_once_every_stream_showed_up() {
        let tbs = [Rational::new(1, 90000), Rational::new(1, 48000)];
        let mut shift = NegShift::new(&tbs, false, true);
        let pkt = |si: usize, ts: i64| {
            let mut p = Packet::new(si, Vec::new());
            p.time_base = tbs[si];
            p.pts = Some(ts);
            p.dts = Some(ts);
            p
        };
        assert!(shift.push(pkt(0, 0)).is_empty());
        let out = shift.push(pkt(1, -1024));
        // 1024 / 48000 s is exactly 1920 ticks of 90 kHz
        assert_eq!(out.iter().map(|p| p.pts.unwrap()).collect::<Vec<_>>(), vec![1920, 0]);
        assert_eq!(shift.push(pkt(0, 3000))[0].pts, Some(4920));
        // nothing moves when nothing is negative, or when the format keeps negative times
        let mut keep = NegShift::new(&tbs, false, false);
        keep.ignore(0);
        assert_eq!(keep.push(pkt(1, -1024))[0].pts, Some(-1024));
        let mut none = NegShift::new(&tbs[..1], false, true);
        assert_eq!(none.push(pkt(0, 5))[0].pts, Some(5));
        // the end comes before the second stream: what is held is still written
        let mut short = NegShift::new(&tbs, false, true);
        assert!(short.push(pkt(0, -90)).is_empty());
        assert_eq!(short.flush()[0].pts, Some(0));
    }

    #[test]
    fn segment_muxer_cuts_and_lists() {
        let dir = temp_dir("segment");
        let pattern = dir.join("s%02d.wav");
        let list = dir.join("list.csv");
        let mut opts = Options::new();
        opts.set("segment_time", "1");
        opts.set("segment_list", list.to_str().unwrap());
        let desc = crate::registry().muxer_by_name("segment").expect("segment muxer");
        let mut m = create_inner(desc, pattern.to_str().unwrap(), &opts).unwrap();
        let (st, packets) = pcm_packets(25, 0);
        m.write_header(&[st], &fffmpeg_core::Metadata::new()).unwrap();
        for p in &packets {
            m.write_packet(p).unwrap();
        }
        m.write_trailer().unwrap();
        drop(m);
        let text = std::fs::read_to_string(&list).unwrap();
        assert_eq!(text, "s00.wav,0.000000,1.000000\ns01.wav,1.000000,2.000000\ns02.wav,2.000000,2.500000\n");
        assert_eq!(std::fs::metadata(dir.join("s00.wav")).unwrap().len(), 44 + 16000);
        assert_eq!(std::fs::metadata(dir.join("s02.wav")).unwrap().len(), 44 + 8000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn segment_muxer_rejects_bad_templates() {
        let desc = crate::registry().muxer_by_name("segment").expect("segment muxer");
        let (st, _) = pcm_packets(1, 0);
        for name in ["plain.wav", "two%d_%d.wav"] {
            let path = std::env::temp_dir().join(name);
            let mut m = create_inner(desc, path.to_str().unwrap(), &Options::new()).unwrap();
            assert!(m.write_header(&[st.clone()], &fffmpeg_core::Metadata::new()).is_err(), "{name}");
        }
    }

    #[test]
    fn tee_writes_every_output_and_survives_an_ignored_failure() {
        let dir = temp_dir("tee");
        // a backslash escapes the next character in the list of outputs, as with ffmpeg
        let d = dir.to_str().unwrap().replace('\\', "/");
        let spec = format!("{d}/a.wav|[f=wav]{d}/b.bin|[onfail=ignore]{d}/missing/c.wav");
        let desc = crate::registry().muxer_by_name("tee").expect("tee muxer");
        let mut m = create_inner(desc, &spec, &Options::new()).unwrap();
        let (st, packets) = pcm_packets(5, 0);
        m.write_header(&[st.clone()], &fffmpeg_core::Metadata::new()).unwrap();
        for p in &packets {
            m.write_packet(p).unwrap();
        }
        m.write_trailer().unwrap();
        drop(m);
        let a = std::fs::read(dir.join("a.wav")).unwrap();
        assert_eq!(a.len(), 44 + 8000);
        assert_eq!(a, std::fs::read(dir.join("b.bin")).unwrap());
        // without onfail=ignore the same failure ends everything
        let spec = format!("{d}/a.wav|{d}/missing/c.wav");
        let mut m = create_inner(desc, &spec, &Options::new()).unwrap();
        assert!(m.write_header(&[st], &fffmpeg_core::Metadata::new()).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
