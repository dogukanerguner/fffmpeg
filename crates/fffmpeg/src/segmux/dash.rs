//! The MPEG-DASH muxer: one fragmented MP4 representation per stream (initialization
//! segment + media segments, or one file per stream with `-single_file 1`) and the MPD
//! manifest, laid out like ffmpeg's `dash` muxer. With `-streaming 1` a segment goes out while it
//! is made, one picture after the other: a server that passes on what it has so far (`-ldash 1`)
//! brings it to the players a fraction of a second later.
use super::fmp4::{global_sidx, prft, FragWriter, STYP};
use super::hls_codec_string;
use super::place::{Growing, Place};
use super::{clock, dirname, flags_of, muxer_time_base, parse_duration_us, strip_file_url};
use fffmpeg_core::{rescale, Error, MediaType, Metadata, Muxer, Options, Output, Packet, Rational, Result, Stream};
use std::collections::VecDeque;

struct Seg {
    file: String,
    time: i64,
    duration: i64,
    start_pos: u64,
    range_length: u64,
    index_length: u64,
    n: i64,
}

/// The two bit rates of a stream in an HLS master playlist, over all its segments (RFC 8216bis, 4.4.6.2).
#[derive(Default)]
struct Rates {
    /// The segments at the end, as many as can count together: bytes and seconds.
    recent: VecDeque<(u64, f64)>,
    peak: f64,
    bytes: u64,
    seconds: f64,
}

impl Rates {
    /// The peak is the largest rate of any segments in a row that last half to one and a half times the
    /// target duration together. (So a short one at the end does not count for itself.)
    fn add(&mut self, bytes: u64, seconds: f64, target: f64) {
        if seconds <= 0.0 {
            return;
        }
        self.bytes += bytes;
        self.seconds += seconds;
        self.recent.push_back((bytes, seconds));
        let (mut b, mut t, mut used) = (0, 0.0, 0);
        for s in self.recent.iter().rev() {
            (b, t) = (b + s.0, t + s.1);
            if t > 1.5 * target {
                break;
            }
            used += 1;
            if t >= 0.5 * target {
                self.peak = self.peak.max(b as f64 * 8.0 / t);
            }
        }
        self.recent.drain(..self.recent.len() - used);
    }

    /// `BANDWIDTH` and `AVERAGE-BANDWIDTH`.
    fn get(&self) -> (u64, u64) {
        let average = if self.seconds > 0.0 { self.bytes as f64 * 8.0 / self.seconds } else { 0.0 };
        (self.peak.max(average).ceil() as u64, average.round() as u64)
    }
}

struct OutStream {
    media: MediaType,
    tb: Rational,
    writer: FragWriter,
    as_idx: usize,
    seg_duration: i64,
    /// The longest segment so far, in microseconds.
    last_duration: i64,
    init_name: String,
    init_written: bool,
    init_range: u64,
    single: Option<Output>,
    pos: u64,
    /// The segment so far, unless it goes out while it is made.
    data: Vec<u8>,
    growing: Option<(String, Growing)>,
    /// Its size.
    bytes: u64,
    /// The fragment so far: its packets, where it began, whether a decoder can start there.
    fragment: Option<(i64, bool)>,
    /// When its first packet came (microseconds since 1970), and its presentation time.
    came: (i64, i64),
    /// The same of the first fragment of all.
    reference: Option<(i64, i64)>,
    /// How long a packet is, in microseconds, and the longest group of pictures.
    frame_us: i64,
    gop_us: i64,
    last_key: Option<i64>,
    segments: Vec<Seg>,
    segment_index: i64,
    first_pts: Option<i64>,
    start_pts: Option<i64>,
    max_pts: Option<i64>,
    packets_written: u64,
    bit_rate: u64,
    /// Whether the encoder or the input named the bit rate.
    is_rate_declared: bool,
    /// What was written of the stream: its init segment and all segments, also those since removed.
    total_bytes: u64,
    rates: Rates,
    codecs: String,
    width: usize,
    height: usize,
    sar: Rational,
    frame_rate: Rational,
    sample_rate: u32,
    channels: u16,
}

impl OutStream {
    /// What the manifest calls `bandwidth`: a declared rate as it is, else the rate of the first
    /// segment while it goes on (names with `$Bandwidth$` keep that one), and at the end that of
    /// everything written.
    fn bandwidth(&self, last: bool) -> u64 {
        let ticks = self.max_pts.unwrap_or(0) - self.first_pts.unwrap_or(0);
        if self.is_rate_declared || !last || ticks <= 0 {
            return self.bit_rate;
        }
        bits_per_second(self.total_bytes, ticks, self.tb)
    }

    /// Unix time in microseconds of the first fragment, and its presentation time in microseconds.
    fn reference_us(&self) -> Option<(i64, i64)> {
        self.reference.map(|(at, pts)| (at, rescale(pts, self.tb, Rational::MICROS)))
    }
}

struct AdaptationSet {
    id: i64,
    media: MediaType,
    lang: Option<String>,
    descriptor: Option<String>,
    seg_duration: i64,
    streams: Vec<usize>,
}

pub struct DashMuxer {
    url: String,
    seg_duration: i64,
    window_size: usize,
    extra_window_size: usize,
    remove_at_exit: bool,
    use_template: bool,
    use_timeline: bool,
    single_file: bool,
    single_file_name: Option<String>,
    init_seg_name: String,
    media_seg_name: String,
    adaptation_sets: Option<String>,
    format_opts: Options,
    update_period: i64,
    utc_timing_url: Option<String>,
    /// `-frag_type every_frame`, `-streaming 1`
    every_frame: bool,
    /// `-frag_type duration`: the length in microseconds.
    fragment_us: i64,
    streaming: bool,
    ldash: bool,
    /// `-write_prft`: when each fragment was made is written into it.
    writes_prft: bool,
    global_sidx: bool,
    /// Microseconds.
    target_latency: i64,
    playback_rates: (Rational, Rational),
    profiles: String,
    place: Place,
    /// The manifest is there before the first segment is complete.
    is_announced: bool,
    /// `-hls_playlist 1`: the name of the master playlist.
    hls_master: Option<String>,
    /// Wall clock of the first packet, in seconds.
    start_unix: i64,
    streams: Vec<OutStream>,
    sets: Vec<AdaptationSet>,
    has_video: bool,
    title: Option<String>,
    last_duration: i64,
    total_duration: i64,
    max_segment_duration: i64,
    availability_start: Option<clock::LocalTime>,
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let url = strip_file_url(out.name()).to_string();
    if url.is_empty() || fffmpeg_core::io::is_pipe_url(&url) {
        return Err(Error::arg("dash: the output must be a manifest file name"));
    }
    let place = Place::new("dash", &[Some(&url)], opts)?;
    for unsupported in ["lhls", "index_correction"] {
        if opts.get_bool(unsupported, false) {
            return Err(Error::unsupported(format!("dash: the option '{unsupported}' is not supported")));
        }
    }
    match opts.get("dash_segment_type") {
        None | Some("auto") | Some("mp4") | Some("0") | Some("1") => {}
        Some(o) => return Err(Error::unsupported(format!("dash: segment type '{o}' is not supported (only mp4)"))),
    }
    let ldash = opts.get_bool("ldash", false);
    let mut streaming = opts.get_bool("streaming", false);
    if ldash && !streaming {
        crate::log_warn!("dash: Enabling streaming as LDash is enabled");
        streaming = true;
    }
    let mut fragment_us = 0;
    let every_frame = match opts.get("frag_type") {
        // pieces of a frame each is what streaming a segment while it grows is about
        None | Some("none" | "auto" | "0") => streaming,
        Some("every_frame" | "1") => true,
        Some("duration" | "2") => {
            fragment_us = parse_duration_us(opts, "frag_duration")?.unwrap_or(0);
            if fragment_us <= 0 {
                return Err(Error::arg("dash: -frag_type duration needs a -frag_duration"));
            }
            false
        }
        Some(v) => return Err(Error::unsupported(format!("dash: frag_type '{v}' is not supported"))),
    };
    let utc = opts.get("utc_timing_url").filter(|u| !u.is_empty());
    let writes_prft = opts.get_bool("write_prft", ldash);
    if writes_prft && (utc.is_none() || !streaming) {
        let why = if streaming { "utc_timing_url is not set" } else { "streaming is not enabled" };
        crate::log_warn!("dash: Producer Reference Time element option will be ignored as {why}");
    }
    let target_latency = parse_duration_us(opts, "target_latency")?.unwrap_or(0).max(0);
    if target_latency > 0 && !streaming {
        crate::log_warn!("dash: Target latency option will be ignored as streaming is not enabled");
    }
    let rate = |name: &str| -> Result<Rational> {
        let Some(v) = opts.get(name) else { return Ok(Rational::new(1000, 1000)) };
        let bad = || Error::arg(format!("dash: invalid value '{v}' for option '{name}' (0.5 to 1.5)"));
        let n = match v.split_once(['/', ':']) {
            Some((a, b)) => a.trim().parse::<f64>().ok().zip(b.trim().parse::<f64>().ok()).map(|(a, b)| a / b),
            None => v.trim().parse::<f64>().ok(),
        };
        let n = n.filter(|n| (0.5..=1.5).contains(n)).ok_or_else(bad)?;
        Ok(Rational::new((n * 1000.0).round() as i64, 1000))
    };
    let playback_rates = (rate("min_playback_rate")?, rate("max_playback_rate")?);
    if playback_rates.0.as_f64() > playback_rates.1.as_f64() {
        return Err(Error::arg("dash: the lowest playback rate is above the highest"));
    }
    let mut profiles = Vec::new();
    for (name, urn) in
        [("dash", "urn:mpeg:dash:profile:isoff-live:2011"), ("dvb_dash", "urn:dvb:dash:profile:dvb-dash:2014")]
    {
        if flags_of(opts.get("mpd_profile"), &["dash"]).iter().any(|f| f == name) {
            profiles.push(urn);
        }
    }
    if let Some(f) =
        flags_of(opts.get("mpd_profile"), &[]).iter().find(|f| !matches!(f.as_str(), "dash" | "dvb_dash" | "0"))
    {
        return Err(Error::arg(format!("dash: unknown mpd_profile value '{f}'")));
    }
    let seg_duration = parse_duration_us(opts, "seg_duration")?.unwrap_or(5_000_000);
    if seg_duration <= 0 {
        return Err(Error::arg("dash: seg_duration must be greater than zero"));
    }
    let single_file_name = opts.get("single_file_name").map(|s| s.to_string());
    let single_file = opts.get_bool("single_file", false) || single_file_name.is_some();
    if single_file && place.is_server() {
        return Err(Error::unsupported("dash: -single_file is not supported when writing to a server"));
    }
    let global_sidx = opts.get_bool("global_sidx", false);
    if global_sidx && (!single_file || streaming) {
        crate::log_warn!("dash: -global_sidx is ignored: it needs -single_file 1, and no -streaming 1");
    }
    Ok(Box::new(DashMuxer {
        url,
        seg_duration,
        window_size: opts.get_parsed::<usize>("window_size")?.unwrap_or(0),
        extra_window_size: opts.get_parsed::<usize>("extra_window_size")?.unwrap_or(5),
        remove_at_exit: opts.get_bool("remove_at_exit", false),
        use_template: opts.get_bool("use_template", true) && !single_file,
        use_timeline: opts.get_bool("use_timeline", true),
        single_file,
        single_file_name,
        init_seg_name: opts.get("init_seg_name").unwrap_or("init-stream$RepresentationID$.$ext$").to_string(),
        media_seg_name: opts
            .get("media_seg_name")
            .unwrap_or("chunk-stream$RepresentationID$-$Number%05d$.$ext$")
            .to_string(),
        adaptation_sets: opts.get("adaptation_sets").map(|s| s.to_string()),
        format_opts: super::dict(opts.get("format_options")),
        update_period: opts.get_parsed::<i64>("update_period")?.unwrap_or(0),
        utc_timing_url: opts.get("utc_timing_url").map(|s| s.to_string()),
        every_frame,
        fragment_us,
        streaming,
        ldash,
        writes_prft: writes_prft && streaming && utc.is_some(),
        global_sidx: global_sidx && single_file && !streaming,
        target_latency: if streaming { target_latency } else { 0 },
        playback_rates,
        profiles: profiles.join(","),
        place,
        is_announced: false,
        hls_master: opts
            .get_bool("hls_playlist", false)
            .then(|| opts.get("hls_master_name").unwrap_or("master.m3u8").to_string()),
        start_unix: 0,
        streams: Vec::new(),
        sets: Vec::new(),
        has_video: false,
        title: None,
        last_duration: 0,
        total_duration: 0,
        max_segment_duration: 0,
        availability_start: None,
    }))
}

fn bits_per_second(bytes: u64, ticks: i64, tb: Rational) -> u64 {
    (bytes as i128 * 8 * tb.den as i128 / (ticks as i128 * tb.num.max(1) as i128)) as u64
}

fn xml_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '\'' => o.push_str("&apos;"),
            '"' => o.push_str("&quot;"),
            c => o.push(c),
        }
    }
    o
}

/// `PT[nH][nM]s.fS` with one truncated decimal, from microseconds.
fn iso_duration(us: i64) -> String {
    let us = us.max(0);
    let mut seconds = us / 1_000_000;
    let fraction = (us % 1_000_000) / 100_000;
    let mut minutes = seconds / 60;
    let hours = minutes / 60;
    seconds %= 60;
    minutes %= 60;
    let mut s = String::from("PT");
    if hours > 0 {
        s.push_str(&format!("{hours}H"));
    }
    if hours > 0 || minutes > 0 {
        s.push_str(&format!("{minutes}M"));
    }
    s.push_str(&format!("{seconds}.{fraction}S"));
    s
}

/// `2026-12-30T06:04:54.417Z`
fn utc_stamp(t: &clock::LocalTime) -> String {
    let u = clock::broken_down(t.unix, t.micros, 0);
    format!("{}.{:03}Z", clock::strftime("%Y-%m-%dT%H:%M:%S", &u).unwrap_or_default(), t.micros / 1000)
}

/// Expand `$RepresentationID$`, `$Number$`, `$Bandwidth$`, `$Time$` (each with an
/// optional `%0Nd` width) and `$$`; anything else between dollars stays as it is.
fn fill_template(template: &str, rep_id: usize, number: i64, bit_rate: u64, time: i64) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(i) = rest.find('$') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let Some(j) = after.find('$') else {
            out.push_str(&rest[i..]);
            return out;
        };
        let ident = &after[..j];
        if ident.is_empty() {
            out.push('$');
            rest = &after[j + 1..];
            continue;
        }
        let (name, width) = match ident.split_once('%') {
            Some((n, f)) => {
                let digits = f.strip_suffix('d').unwrap_or("x");
                match digits.strip_prefix('0').unwrap_or(digits).parse::<usize>() {
                    Ok(w) if digits.bytes().all(|b| b.is_ascii_digit()) => (n, Some(w.min(64))),
                    _ if digits.is_empty() => (n, Some(0)),
                    _ => ("", None),
                }
            }
            None => (ident, Some(0)),
        };
        let value: Option<i64> = match name {
            "RepresentationID" => Some(rep_id as i64),
            "Number" => Some(number),
            "Bandwidth" => Some(bit_rate as i64),
            "Time" => Some(time),
            _ => None,
        };
        match (value, width) {
            (Some(v), Some(w)) => {
                out.push_str(&format!("{v:0w$}"));
                rest = &after[j + 1..];
            }
            _ => {
                // not an identifier: keep the dollar and go on after it
                out.push('$');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

impl DashMuxer {
    fn dir(&self) -> &str {
        dirname(&self.url)
    }

    fn parse_adaptation_sets(&mut self, streams: &[Stream]) -> Result<()> {
        let lang = |i: usize| streams[i].metadata.get_ci("language").map(|s| s.to_string());
        let Some(spec) = self.adaptation_sets.clone() else {
            // one adaptation set per stream
            for (i, st) in streams.iter().enumerate() {
                self.sets.push(AdaptationSet {
                    id: i as i64,
                    media: st.media_type(),
                    lang: lang(i),
                    descriptor: None,
                    seg_duration: 0,
                    streams: vec![i],
                });
            }
            return Ok(());
        };
        let mut used = vec![false; streams.len()];
        for chunk in spec.split(' ').filter(|s| !s.is_empty()) {
            let mut keys: Vec<(String, String)> = Vec::new();
            for item in chunk.split(',') {
                match item.split_once('=') {
                    Some((k, v)) => keys.push((k.to_string(), v.to_string())),
                    None => match keys.last_mut() {
                        Some(last) => {
                            last.1.push(',');
                            last.1.push_str(item);
                        }
                        None => return Err(Error::arg(format!("dash: \"{chunk}\" is not a valid adaptation set"))),
                    },
                }
            }
            let mut set = AdaptationSet {
                id: -1,
                media: MediaType::Data,
                lang: None,
                descriptor: None,
                seg_duration: 0,
                streams: Vec::new(),
            };
            for (k, v) in keys {
                match k.as_str() {
                    "id" => {
                        set.id = v.parse().map_err(|_| Error::arg(format!("dash: invalid adaptation set id '{v}'")))?
                    }
                    "seg_duration" => {
                        set.seg_duration = super::duration_us(&v)
                            .ok_or_else(|| Error::arg(format!("dash: invalid seg_duration '{v}'")))?
                    }
                    "descriptor" => set.descriptor = Some(v),
                    "streams" => {
                        for item in v.split(',') {
                            let picked: Vec<usize> =
                                match item {
                                    "v" => (0..streams.len())
                                        .filter(|&i| streams[i].media_type() == MediaType::Video)
                                        .collect(),
                                    "a" => (0..streams.len())
                                        .filter(|&i| streams[i].media_type() == MediaType::Audio)
                                        .collect(),
                                    n => vec![n.parse::<usize>().ok().filter(|i| *i < streams.len()).ok_or_else(
                                        || Error::arg(format!("dash: Selected stream \"{n}\" not found!")),
                                    )?],
                                };
                            for i in picked {
                                if used[i] {
                                    return Err(Error::arg(format!(
                                        "dash: Stream {i} is already assigned to an AdaptationSet!"
                                    )));
                                }
                                if set.streams.is_empty() {
                                    set.media = streams[i].media_type();
                                    set.lang = lang(i);
                                } else if set.media != streams[i].media_type() {
                                    return Err(Error::arg(
                                        "dash: Codec type of stream must match the codec type of the AdaptationSet",
                                    ));
                                }
                                used[i] = true;
                                set.streams.push(i);
                            }
                        }
                    }
                    other => {
                        return Err(Error::unsupported(format!(
                            "dash: the adaptation set key '{other}' is not supported"
                        )))
                    }
                }
            }
            if set.id != self.sets.len() as i64 && set.id >= 0 {
                // the ids count up from zero, in the order of the option
                return Err(Error::arg(format!("dash: \"{}\" is not a valid value for an AdaptationSet id", set.id)));
            }
            if set.id < 0 {
                return Err(Error::arg(format!("dash: \"{chunk}\" is not a valid adaptation set: it needs an id")));
            }
            if set.streams.is_empty() {
                return Err(Error::arg(format!("dash: the adaptation set {} has no streams", set.id)));
            }
            self.sets.push(set);
        }
        if let Some(i) = used.iter().position(|u| !u) {
            return Err(Error::arg(format!("dash: Stream {i} is not mapped to an AdaptationSet")));
        }
        Ok(())
    }

    fn ext(&self) -> &'static str {
        if self.single_file {
            "mp4"
        } else {
            "m4s"
        }
    }

    /// End the fragment of a stream. With `streaming` it goes out at once.
    fn cut(&mut self, i: usize) -> Result<()> {
        let dir = dirname(&self.url).to_string();
        let ext = self.ext();
        let os = &mut self.streams[i];
        let Some((_, starts)) = os.fragment.take() else { return Ok(()) };
        let mut data = os.writer.fragment(!self.streaming && !self.global_sidx, starts)?;
        if self.writes_prft {
            os.reference.get_or_insert(os.came);
            let mut all = prft(1, os.came.0, os.came.1.max(0) as u64);
            all.append(&mut data);
            data = all;
        }
        if !os.init_written {
            let init = os.writer.init_segment().unwrap_or(&[]).to_vec();
            let path = format!("{dir}{}", os.init_name);
            if self.single_file {
                let mut o = Output::create(&path)?;
                o.write(&init)?;
                os.init_range = init.len() as u64;
                os.pos = init.len() as u64;
                os.single = Some(o);
            } else {
                self.place.store(&path, &init, false)?;
            }
            os.total_bytes += init.len() as u64;
            os.init_written = true;
        }
        if let Some(o) = os.single.as_mut() {
            // inside one file a segment is `sidx` + `moof` + `mdat`, without `styp`
            o.write(&data)?;
            if self.streaming {
                o.flush()?;
            }
            os.bytes += data.len() as u64;
            return Ok(());
        }
        if os.bytes == 0 {
            data = [STYP, &data].concat();
        }
        os.bytes += data.len() as u64;
        if !self.streaming {
            os.data.append(&mut data);
            return Ok(());
        }
        if os.growing.is_none() {
            let media = self.media_seg_name.replace("$ext$", ext);
            let name = fill_template(&media, i, os.segment_index, os.bit_rate, os.start_pts.unwrap_or(0));
            let file = self.place.open(&format!("{dir}{name}"))?;
            os.growing = Some((name, file));
        }
        if let Some((_, file)) = os.growing.as_mut() {
            self.place.write(file, &data)?;
        }
        let is_ready = |o: &OutStream| o.init_written && o.bit_rate > 0;
        if self.ldash && !self.use_timeline && !self.is_announced && self.streams.iter().all(is_ready) {
            // players can begin with the segment that is under way
            self.is_announced = true;
            self.write_manifest(false)?;
        }
        Ok(())
    }

    /// Finish the segments of `stream` (and of the audio streams that follow it), or of
    /// every stream when `stream` is `None`.
    fn flush(&mut self, last: bool, stream: Option<usize>) -> Result<()> {
        let cur_index = stream.map(|s| self.streams[s].segment_index);
        let dir = self.dir().to_string();
        let ext = self.ext();
        let media_template = self.media_seg_name.replace("$ext$", ext);
        for i in 0..self.streams.len() {
            let has_video = self.has_video;
            let os = &self.streams[i];
            if os.packets_written == 0 {
                continue;
            }
            if let (Some(s), Some(cur)) = (stream, cur_index) {
                if i != s {
                    if os.media != MediaType::Audio {
                        continue;
                    }
                    if has_video && os.segment_index > cur {
                        continue;
                    }
                }
            }
            self.cut(i)?;
            let os = &mut self.streams[i];
            let start_pts = os.start_pts.unwrap_or(0);
            let max_pts = os.max_pts.unwrap_or(start_pts);
            let range_length = std::mem::take(&mut os.bytes);
            os.total_bytes += range_length;
            let (file, start_pos, index_length);
            if let Some(o) = os.single.as_mut() {
                o.flush()?;
                file = String::new();
                start_pos = os.pos;
                index_length = if self.streaming || self.global_sidx { 0 } else { 52.min(range_length) };
                os.pos += range_length;
            } else {
                (start_pos, index_length) = (0, 0);
                file = match os.growing.take() {
                    Some((name, f)) => {
                        self.place.finish(f)?;
                        name
                    }
                    None => {
                        let name = fill_template(&media_template, i, os.segment_index, os.bit_rate, start_pts);
                        self.place.store(&format!("{dir}{name}"), &std::mem::take(&mut os.data), true)?;
                        name
                    }
                };
            }
            let mut time = start_pts;
            let mut duration = max_pts - start_pts;
            os.last_duration = os.last_duration.max(rescale(duration, os.tb, Rational::MICROS));
            if os.bit_rate == 0 && duration > 0 {
                // the average bit rate of the first segment
                os.bit_rate = bits_per_second(range_length, duration, os.tb);
            }
            if time < 0 {
                // a negative start is cut away with an edit list
                duration += time;
                time = 0;
            }
            let target = (os.last_duration as f64 / 1e6).round_ties_even().max(1.0);
            os.rates.add(range_length, duration as f64 * os.tb.as_f64(), target);
            os.segments.push(Seg { file, time, duration, start_pos, range_length, index_length, n: os.segment_index });
            os.segment_index += 1;
            os.packets_written = 0;
        }
        if self.window_size > 0 || (last && self.remove_at_exit) {
            for os in &mut self.streams {
                let mut remove = os.segments.len().saturating_sub(self.window_size + self.extra_window_size);
                if last && self.remove_at_exit {
                    remove = os.segments.len();
                }
                for seg in os.segments.drain(..remove) {
                    if !seg.file.is_empty() {
                        self.place.remove(&format!("{dir}{}", seg.file));
                    }
                }
            }
        }
        self.write_manifest(last)?;
        match self.hls_master.clone() {
            Some(name) => self.write_playlists(&name, last),
            None => Ok(()),
        }
    }

    /// `-hls_playlist 1`: the same segments as HLS, a playlist per stream and one for all.
    fn write_playlists(&self, master: &str, last: bool) -> Result<()> {
        let dir = self.dir();
        let put = |name: &str, text: String| self.place.store(&format!("{dir}{name}"), text.as_bytes(), true);
        for (i, os) in self.streams.iter().enumerate() {
            let seconds = |n: i64| n as f64 * os.tb.as_f64();
            let from = if self.window_size > 0 { os.segments.len().saturating_sub(self.window_size) } else { 0 };
            let shown = &os.segments[from..];
            let Some(first) = shown.first() else { return Ok(()) };
            let longest = shown.iter().map(|s| seconds(s.duration)).fold(0.0, f64::max);
            let mut s = format!(
                "#EXTM3U\n#EXT-X-VERSION:6\n#EXT-X-TARGETDURATION:{}\n#EXT-X-MEDIA-SEQUENCE:{}\n#EXT-X-MAP:URI=\"{}\"",
                longest.round_ties_even() as i64,
                first.n,
                os.init_name
            );
            if self.single_file {
                s.push_str(&format!(",BYTERANGE=\"{}@0\"", os.init_range));
            }
            s.push('\n');
            for seg in shown {
                s.push_str(&format!("#EXTINF:{:.6},\n", seconds(seg.duration)));
                if self.single_file {
                    s.push_str(&format!("#EXT-X-BYTERANGE:{}@{}\n", seg.range_length, seg.start_pos));
                }
                let ms = self.start_unix * 1000 + (seconds(seg.time) * 1000.0).round() as i64;
                let t = clock::broken_down(ms / 1000, 0, clock::local_offset(ms / 1000));
                let stamp = clock::strftime("%Y-%m-%dT%H:%M:%S", &t).unwrap_or_default();
                let zone = clock::strftime("%z", &t).unwrap_or_default();
                s.push_str(&format!("#EXT-X-PROGRAM-DATE-TIME:{stamp}.{:03}{zone}\n", ms % 1000));
                s.push_str(if self.single_file { &os.init_name } else { &seg.file });
                s.push('\n');
            }
            if last {
                s.push_str("#EXT-X-ENDLIST\n");
            }
            put(&format!("media_{i}.m3u8"), s)?;
        }
        let mut s = String::from("#EXTM3U\n#EXT-X-VERSION:7\n");
        let of = |media| self.streams.iter().enumerate().filter(move |(_, o)| o.media == media);
        // (any of the sound can go with any of the pictures: the most of each)
        let mut sound: Option<((u64, u64), &str)> = None;
        if self.has_video {
            for (i, os) in of(MediaType::Audio) {
                s.push_str(&format!(
                    "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"group_A1\",NAME=\"audio_{i}\",DEFAULT={},CHANNELS=\"{}\",URI=\"media_{i}.m3u8\"\n",
                    if sound.is_none() { "YES" } else { "NO" },
                    os.channels
                ));
                let ((peak, average), so_far) = (os.rates.get(), sound.map_or((0, 0), |s| s.0));
                let most = (peak.max(so_far.0), average.max(so_far.1));
                sound = Some((most, sound.map_or(os.codecs.as_str(), |s| s.1)));
            }
        }
        for (i, os) in of(if self.has_video { MediaType::Video } else { MediaType::Audio }) {
            let ((peak, average), sound_rate) = (os.rates.get(), sound.map_or((0, 0), |s| s.0));
            s.push_str(&format!(
                "#EXT-X-STREAM-INF:BANDWIDTH={},AVERAGE-BANDWIDTH={}",
                peak + sound_rate.0,
                average + sound_rate.1
            ));
            if os.media == MediaType::Video {
                s.push_str(&format!(",RESOLUTION={}x{}", os.width, os.height));
            }
            let more = sound.map_or(String::new(), |s| format!(",{}", s.1));
            s.push_str(&format!(",CODECS=\"{}{more}\"", os.codecs));
            if sound.is_some() {
                s.push_str(",AUDIO=\"group_A1\"");
            }
            s.push_str(&format!("\nmedia_{i}.m3u8\n\n"));
        }
        put(master, s)
    }

    fn write_manifest(&self, last: bool) -> Result<()> {
        let mut s = String::with_capacity(4096);
        s.push_str("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
        s.push_str("<MPD xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\"\n");
        s.push_str("\txmlns=\"urn:mpeg:dash:schema:mpd:2011\"\n");
        s.push_str("\txmlns:xlink=\"http://www.w3.org/1999/xlink\"\n");
        s.push_str("\txsi:schemaLocation=\"urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd\"\n");
        s.push_str(&format!("\tprofiles=\"{}\"\n", self.profiles));
        s.push_str(&format!("\ttype=\"{}\"\n", if last { "static" } else { "dynamic" }));
        if last {
            s.push_str(&format!("\tmediaPresentationDuration=\"{}\"\n", iso_duration(self.total_duration)));
        } else {
            let mut update = self.last_duration / 1_000_000;
            if self.use_template && !self.use_timeline {
                update = 500;
            }
            if self.update_period > 0 {
                update = self.update_period;
            }
            s.push_str(&format!("\tminimumUpdatePeriod=\"PT{update}S\"\n"));
            if !self.ldash {
                s.push_str(&format!("\tsuggestedPresentationDelay=\"PT{}S\"\n", self.last_duration / 1_000_000));
            }
            if let Some(t) = &self.availability_start {
                s.push_str(&format!("\tavailabilityStartTime=\"{}\"\n", utc_stamp(t)));
            }
            s.push_str(&format!("\tpublishTime=\"{}\"\n", utc_stamp(&clock::now())));
            if self.window_size > 0 && self.use_template {
                s.push_str(&format!(
                    "\ttimeShiftBufferDepth=\"{}\"\n",
                    iso_duration(self.last_duration * self.window_size as i64)
                ));
            }
        }
        s.push_str(&format!("\tmaxSegmentDuration=\"{}\"\n", iso_duration(self.max_segment_duration)));
        let gop = self.streams.iter().map(|o| o.gop_us).max().unwrap_or(0);
        let buffer = if self.ldash { gop } else { self.last_duration * 2 };
        s.push_str(&format!("\tminBufferTime=\"{}\">\n", iso_duration(buffer)));
        s.push_str("\t<ProgramInformation>\n");
        if let Some(t) = &self.title {
            s.push_str(&format!("\t\t<Title>{}</Title>\n", xml_escape(t)));
        }
        s.push_str("\t</ProgramInformation>\n");
        s.push_str("\t<ServiceDescription id=\"0\">\n");
        if self.target_latency > 0 && !last {
            s.push_str(&format!("\t\t<Latency target=\"{}\" referenceId=\"0\"/>\n", self.target_latency / 1000));
        }
        let (least, most) = (self.playback_rates.0.as_f64(), self.playback_rates.1.as_f64());
        if least != 1.0 || most != 1.0 {
            s.push_str(&format!("\t\t<PlaybackRate min=\"{least:.2}\" max=\"{most:.2}\"/>\n"));
        }
        s.push_str("\t</ServiceDescription>\n");
        s.push_str("\t<Period id=\"0\" start=\"PT0.0S\">\n");
        for set in &self.sets {
            self.write_adaptation_set(&mut s, set, last);
        }
        s.push_str("\t</Period>\n");
        if let Some(u) = &self.utc_timing_url {
            s.push_str(&format!(
                "\t<UTCTiming schemeIdUri=\"urn:mpeg:dash:utc:http-xsdate:2014\" value=\"{}\"/>\n",
                xml_escape(u)
            ));
        }
        s.push_str("</MPD>\n");
        self.place.store(&self.url, s.as_bytes(), true)
    }

    fn write_adaptation_set(&self, s: &mut String, set: &AdaptationSet, last: bool) {
        let kind = if set.media == MediaType::Video { "video" } else { "audio" };
        s.push_str(&format!(
            "\t\t<AdaptationSet id=\"{}\" contentType=\"{kind}\" startWithSAP=\"1\" segmentAlignment=\"true\" bitstreamSwitching=\"true\"",
            set.id
        ));
        let reps: Vec<&OutStream> = set.streams.iter().map(|&i| &self.streams[i]).collect();
        let mut ambiguous_rate = false;
        if set.media == MediaType::Video {
            let mut max_rate = Rational::ZERO;
            let (mut max_w, mut max_h) = (0usize, 0usize);
            let mut par = Rational::ZERO;
            for (k, os) in reps.iter().enumerate() {
                let r = os.frame_rate;
                if r.num > 0 && r.den > 0 {
                    if k > 0 && max_rate.num > 0 && r.num * max_rate.den != max_rate.num * r.den {
                        ambiguous_rate = true;
                    }
                    if max_rate.num == 0 || r.num * max_rate.den > max_rate.num * r.den {
                        max_rate = r;
                    }
                }
                max_w = max_w.max(os.width);
                max_h = max_h.max(os.height);
                if par.num == 0 && os.width > 0 && os.height > 0 {
                    let sar = if os.sar.num > 0 && os.sar.den > 0 { os.sar } else { Rational::new(1, 1) };
                    let (n, d) = (os.width as i64 * sar.num, os.height as i64 * sar.den);
                    let g = fffmpeg_core::rational::gcd(n, d).max(1);
                    par = Rational::new(n / g, d / g);
                }
            }
            if !ambiguous_rate && max_rate.num > 0 {
                s.push_str(&format!(" frameRate=\"{}/{}\"", max_rate.num, max_rate.den));
            }
            s.push_str(&format!(" maxWidth=\"{max_w}\" maxHeight=\"{max_h}\""));
            if par.num > 0 {
                s.push_str(&format!(" par=\"{}:{}\"", par.num, par.den));
            }
        }
        if let Some(l) = &set.lang {
            s.push_str(&format!(" lang=\"{}\"", xml_escape(l)));
        }
        s.push_str(">\n");
        if let Some(d) = &set.descriptor {
            s.push_str(&format!("\t\t\t{d}\n"));
        }
        let is_low = self.ldash && !last;
        if is_low {
            let longest = reps.iter().map(|o| self.piece_us(o)).max().unwrap_or(0);
            s.push_str(&format!("\t\t\t<Resync dT=\"{longest}\" type=\"0\"/>\n"));
        }
        for &i in &set.streams {
            let os = &self.streams[i];
            let bandwidth = match os.bandwidth(last) {
                0 => String::new(),
                rate => format!(" bandwidth=\"{rate}\""),
            };
            if os.media == MediaType::Video {
                s.push_str(&format!(
                    "\t\t\t<Representation id=\"{i}\" mimeType=\"video/mp4\" codecs=\"{}\"{bandwidth} width=\"{}\" height=\"{}\"",
                    os.codecs, os.width, os.height
                ));
                if os.sar.num > 0 && os.sar.den > 0 {
                    s.push_str(&format!(" sar=\"{}:{}\"", os.sar.num, os.sar.den));
                }
                if ambiguous_rate && os.frame_rate.num > 0 && os.frame_rate.den > 0 {
                    s.push_str(&format!(" frameRate=\"{}/{}\"", os.frame_rate.num, os.frame_rate.den));
                }
                s.push_str(">\n");
            } else {
                s.push_str(&format!(
                    "\t\t\t<Representation id=\"{i}\" mimeType=\"audio/mp4\" codecs=\"{}\"{bandwidth} audioSamplingRate=\"{}\">\n",
                    os.codecs, os.sample_rate
                ));
                s.push_str(&format!(
                    "\t\t\t\t<AudioChannelConfiguration schemeIdUri=\"urn:mpeg:dash:23003:3:audio_channel_configuration:2011\" value=\"{}\" />\n",
                    os.channels
                ));
            }
            if let Some((at, pts)) = os.reference_us().filter(|_| !last && os.media == MediaType::Video) {
                let t = clock::broken_down(at.div_euclid(1_000_000), at.rem_euclid(1_000_000) as u32, 0);
                s.push_str(&format!(
                    "\t\t\t\t<ProducerReferenceTime id=\"0\" inband=\"true\" type=\"captured\" wallClockTime=\"{}\" presentationTime=\"{}\">\n\
                     \t\t\t\t\t<UTCTiming schemeIdUri=\"urn:mpeg:dash:utc:http-xsdate:2014\" value=\"{}\"/>\n\
                     \t\t\t\t</ProducerReferenceTime>\n",
                    utc_stamp(&t),
                    pts.max(0),
                    xml_escape(self.utc_timing_url.as_deref().unwrap_or(""))
                ));
            }
            if is_low && os.gop_us > 0 {
                s.push_str(&format!("\t\t\t\t<Resync dT=\"{}\" type=\"1\"/>\n", os.gop_us));
            }
            self.write_segments(s, i, os, last);
            s.push_str("\t\t\t</Representation>\n");
        }
        s.push_str("\t\t</AdaptationSet>\n");
    }

    /// How long the pieces are that a segment goes out in, in microseconds.
    fn piece_us(&self, os: &OutStream) -> i64 {
        if self.fragment_us > 0 {
            self.fragment_us
        } else {
            os.frame_us
        }
    }

    /// `-global_sidx 1`: the index goes in front of the segments, which move back.
    fn write_global_sidx(&mut self) -> Result<()> {
        let dir = self.dir().to_string();
        for os in &mut self.streams {
            let Some(mut o) = os.single.take() else { continue };
            o.flush()?;
            drop(o);
            let (path, tb) = (format!("{dir}{}", os.init_name), os.tb);
            let sizes: Vec<(u32, u32)> =
                os.segments.iter().map(|s| (s.range_length as u32, s.duration.max(0) as u32)).collect();
            let first = os.segments.first().map_or(0, |s| s.time.max(0)) as u64;
            let index = global_sidx(tb.den as u32, first, &sizes);
            let mut old = std::fs::File::open(&path)?;
            let tmp = format!("{path}.tmp");
            let mut new = std::fs::File::create(&tmp)?;
            use std::io::{Read, Write};
            std::io::copy(&mut (&mut old).take(os.init_range), &mut new)?;
            new.write_all(&index)?;
            std::io::copy(&mut old, &mut new)?;
            drop((old, new));
            std::fs::rename(&tmp, &path)?;
            os.init_range += index.len() as u64;
            for s in &mut os.segments {
                s.start_pos += index.len() as u64;
            }
        }
        Ok(())
    }

    fn write_segments(&self, s: &mut String, rep: usize, os: &OutStream, last: bool) {
        let start_index = if self.window_size > 0 { os.segments.len().saturating_sub(self.window_size) } else { 0 };
        let start_number = os.segments.get(start_index).map_or(1, |seg| seg.n);
        let ext = self.ext();
        if self.use_template {
            let timescale = if self.use_timeline { os.tb.den } else { 1_000_000 };
            s.push_str(&format!("\t\t\t\t<SegmentTemplate timescale=\"{timescale}\" "));
            if !self.use_timeline {
                s.push_str(&format!("duration=\"{}\" ", os.seg_duration));
                if self.streaming {
                    let early = (os.seg_duration - self.piece_us(os)).max(0) as f64 / 1e6;
                    s.push_str(&format!("availabilityTimeOffset=\"{early:.3}\" "));
                }
            }
            if self.streaming && !last {
                s.push_str("availabilityTimeComplete=\"false\" ");
            }
            s.push_str(&format!(
                "initialization=\"{}\" media=\"{}\" startNumber=\"{}\">\n",
                xml_escape(&self.init_seg_name.replace("$ext$", ext)),
                xml_escape(&self.media_seg_name.replace("$ext$", ext)),
                // (without a timeline the times follow from the numbers, counted from the first one of all)
                if self.use_timeline { start_number } else { 1 }
            ));
            if self.use_timeline {
                s.push_str("\t\t\t\t\t<SegmentTimeline>\n");
                let segs = &os.segments;
                let mut i = start_index;
                let mut cur_time = 0i64;
                while i < segs.len() {
                    let seg = &segs[i];
                    s.push_str("\t\t\t\t\t\t<S ");
                    if i == start_index || seg.time != cur_time {
                        cur_time = seg.time;
                        s.push_str(&format!("t=\"{cur_time}\" "));
                    }
                    s.push_str(&format!("d=\"{}\"", seg.duration));
                    let mut repeat = 0usize;
                    while i + repeat + 1 < segs.len()
                        && segs[i + repeat + 1].duration == seg.duration
                        && segs[i + repeat + 1].time == segs[i + repeat].time + segs[i + repeat].duration
                    {
                        repeat += 1;
                    }
                    if repeat > 0 {
                        s.push_str(&format!(" r=\"{repeat}\""));
                    }
                    s.push_str(" />\n");
                    i += 1 + repeat;
                    cur_time += (1 + repeat as i64) * seg.duration;
                }
                s.push_str("\t\t\t\t\t</SegmentTimeline>\n");
            }
            s.push_str("\t\t\t\t</SegmentTemplate>\n");
        } else if self.single_file {
            s.push_str(&format!("\t\t\t\t<BaseURL>{}</BaseURL>\n", xml_escape(&os.init_name)));
            s.push_str(&format!(
                "\t\t\t\t<SegmentList timescale=\"1000000\" duration=\"{}\" startNumber=\"{start_number}\">\n",
                os.seg_duration.min(os.last_duration)
            ));
            s.push_str(&format!("\t\t\t\t\t<Initialization range=\"0-{}\" />\n", os.init_range.saturating_sub(1)));
            for seg in &os.segments[start_index..] {
                s.push_str(&format!(
                    "\t\t\t\t\t<SegmentURL mediaRange=\"{}-{}\" ",
                    seg.start_pos,
                    (seg.start_pos + seg.range_length).saturating_sub(1)
                ));
                if seg.index_length > 0 {
                    s.push_str(&format!("indexRange=\"{}-{}\" ", seg.start_pos, seg.start_pos + seg.index_length - 1));
                }
                s.push_str("/>\n");
            }
            s.push_str("\t\t\t\t</SegmentList>\n");
        } else {
            s.push_str(&format!(
                "\t\t\t\t<SegmentList timescale=\"1000000\" duration=\"{}\" startNumber=\"{start_number}\">\n",
                os.seg_duration.min(os.last_duration)
            ));
            s.push_str(&format!("\t\t\t\t\t<Initialization sourceURL=\"{}\" />\n", xml_escape(&os.init_name)));
            for seg in &os.segments[start_index..] {
                s.push_str(&format!("\t\t\t\t\t<SegmentURL media=\"{}\" />\n", xml_escape(&seg.file)));
            }
            s.push_str("\t\t\t\t</SegmentList>\n");
        }
        let _ = rep;
    }
}

impl Muxer for DashMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        for st in streams {
            if !matches!(st.media_type(), MediaType::Video | MediaType::Audio) {
                return Err(Error::arg(format!(
                    "dash: only audio and video streams can be stored (stream #{} is {})",
                    st.index,
                    st.media_type().name()
                )));
            }
        }
        self.title = metadata.get_ci("title").map(|s| s.to_string());
        self.has_video = streams.iter().any(|s| s.media_type() == MediaType::Video);
        self.parse_adaptation_sets(streams)?;
        let base = {
            let name = super::basename(&self.url);
            match name.rfind('.') {
                Some(i) if i > 0 => name[..i].to_string(),
                _ => name.to_string(),
            }
        };
        let ext = self.ext();
        for (i, st) in streams.iter().enumerate() {
            let as_idx = self.sets.iter().position(|a| a.streams.contains(&i)).unwrap_or(0);
            let seg_duration = match self.sets[as_idx].seg_duration {
                0 => self.seg_duration,
                d => d,
            };
            self.max_segment_duration = self.max_segment_duration.max(seg_duration);
            let mut one = st.clone();
            one.index = 0;
            let codecs = hls_codec_string(st).ok_or_else(|| {
                Error::arg(format!(
                    "dash: the codec '{}' of stream #{i} cannot be stored in DASH segments",
                    st.params.codec_id
                ))
            })?;
            let bit_rate = st.params.bit_rate;
            let init_name = if self.single_file {
                match &self.single_file_name {
                    Some(t) => fill_template(&t.replace("$ext$", ext), i, 0, bit_rate, 0),
                    None => format!("{base}-stream{i}.{ext}"),
                }
            } else {
                fill_template(&self.init_seg_name.replace("$ext$", ext), i, 0, bit_rate, 0)
            };
            let mut writer = FragWriter::new(&[one], &Metadata::new(), &self.format_opts)?;
            writer.dash = self.global_sidx;
            self.streams.push(OutStream {
                media: st.media_type(),
                tb: muxer_time_base("mp4", st),
                writer,
                as_idx,
                seg_duration,
                last_duration: 0,
                init_name,
                init_written: false,
                init_range: 0,
                single: None,
                pos: 0,
                data: Vec::new(),
                growing: None,
                bytes: 0,
                fragment: None,
                came: (0, 0),
                reference: None,
                frame_us: 0,
                gop_us: 0,
                last_key: None,
                segments: Vec::new(),
                segment_index: 1,
                first_pts: None,
                start_pts: None,
                max_pts: None,
                packets_written: 0,
                bit_rate,
                is_rate_declared: bit_rate > 0,
                total_bytes: 0,
                rates: Rates::default(),
                codecs,
                width: st.params.width,
                height: st.params.height,
                sar: st.params.sar,
                frame_rate: st.params.frame_rate,
                sample_rate: st.params.sample_rate,
                channels: st.params.channels,
            });
        }
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let i = packet.stream_index;
        if i >= self.streams.len() {
            return Err(Error::arg("dash: write_packet before write_header"));
        }
        if self.availability_start.is_none() {
            self.availability_start = Some(clock::now());
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
            self.start_unix = now.map_or(0, |d| d.as_secs() as i64);
        }
        let (use_template, use_timeline, has_video) = (self.use_template, self.use_timeline, self.has_video);
        let os = &mut self.streams[i];
        let tb = os.tb;
        let Some(pts) = packet.pts_or_dts().map(|t| rescale(t, packet.time_base, tb)) else {
            return Err(Error::invalid("dash: a packet without a timestamp"));
        };
        let dur = rescale(packet.duration, packet.time_base, tb);
        let first = *os.first_pts.get_or_insert(pts);
        let key = packet.key || os.media == MediaType::Audio;
        let (elapsed, seg_end) = if use_template && !use_timeline {
            (pts - first, os.segment_index.saturating_mul(os.seg_duration))
        } else {
            (pts - os.start_pts.unwrap_or(pts), os.seg_duration)
        };
        let reached = (elapsed as i128 * tb.num as i128 * 1_000_000) >= (seg_end as i128 * tb.den as i128);
        if key && os.packets_written > 0 && reached {
            if !has_video || os.media == MediaType::Video {
                let start = os.start_pts.unwrap_or(pts);
                self.last_duration = rescale(pts - start, tb, Rational::MICROS);
                self.total_duration = rescale(pts - first, tb, Rational::MICROS);
            }
            self.flush(false, Some(i))?;
        }
        let os = &mut self.streams[i];
        if os.packets_written == 0 {
            // the next segment starts where the previous one ended, as in the MP4 track
            os.start_pts = Some(os.max_pts.unwrap_or(pts));
        }
        os.max_pts = Some(os.max_pts.map_or(pts + dur, |m| m.max(pts + dur)));
        os.packets_written += 1;
        os.frame_us = os.frame_us.max(rescale(dur, tb, Rational::MICROS));
        if key {
            if let Some(l) = os.last_key.replace(pts) {
                os.gop_us = os.gop_us.max(rescale(pts - l, tb, Rational::MICROS));
            }
        }
        let at = packet.dts.map_or(pts, |t| rescale(t, packet.time_base, tb));
        let long = self.fragment_us;
        let is_over = |from: i64| long > 0 && rescale(at - from, tb, Rational::MICROS) >= long;
        if os.fragment.is_some_and(|(from, _)| is_over(from)) {
            self.cut(i)?;
        }
        let os = &mut self.streams[i];
        if os.fragment.is_none() {
            os.fragment = Some((at, key));
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
            os.came = (now.map_or(0, |d| d.as_micros() as i64), pts);
        }
        if i == 0 {
            os.writer.write_packet(packet)?;
        } else {
            let mut p = packet.clone();
            p.stream_index = 0;
            os.writer.write_packet(&p)?;
        }
        if self.every_frame {
            self.cut(i)?;
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        if self.streams.is_empty() {
            return Err(Error::arg("dash: write_trailer before write_header"));
        }
        let os = &self.streams[0];
        if let (Some(max), Some(first), Some(start)) = (os.max_pts, os.first_pts, os.start_pts) {
            // without a finished segment so far, the only one tells the segment duration
            if self.last_duration == 0 {
                self.last_duration = rescale(max - start, os.tb, Rational::MICROS);
            }
            self.total_duration = rescale(max - first, os.tb, Rational::MICROS);
        }
        if self.global_sidx {
            // (the last segments belong into the index, and the manifest after it)
            self.flush(false, None)?;
            self.write_global_sidx()?;
        }
        self.flush(true, None)?;
        for os in &mut self.streams {
            os.single = None;
        }
        if self.remove_at_exit {
            let dir = self.dir().to_string();
            for os in &self.streams {
                self.place.remove(&format!("{dir}{}", os.init_name));
            }
            self.place.remove(&self.url);
        }
        let _ = self.streams.iter().map(|o| o.as_idx).max();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates() {
        assert_eq!(fill_template("init-stream$RepresentationID$.m4s", 1, 0, 0, 0), "init-stream1.m4s");
        assert_eq!(
            fill_template("chunk-stream$RepresentationID$-$Number%05d$.m4s", 0, 3, 0, 0),
            "chunk-stream0-00003.m4s"
        );
        assert_eq!(
            fill_template("a$$b-$Bandwidth$-$Number%03d$-$Time%09d$-$Foo$.m4s", 0, 2, 330668, 30720),
            "a$b-330668-002-000030720-$Foo$.m4s"
        );
        assert_eq!(fill_template("c_$RepresentationID$_$Time$.m4s", 1, 1, 0, -1024), "c_1_-1024.m4s");
        assert_eq!(fill_template("lonely$", 1, 1, 0, 0), "lonely$");
    }

    /// A live manifest without a timeline: the number of the first segment stays when the window moves,
    /// the pieces of a segment go out one by one, and what is announced early is how long it takes.
    #[test]
    fn low_latency() {
        let dir = std::env::temp_dir().join(format!("fffmpeg-ldash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let url = dir.join("o.mpd").to_str().unwrap().to_string();
        let mut o = Options::new();
        for (k, v) in [
            ("seg_duration", "1"),
            ("ldash", "1"),
            ("use_timeline", "0"),
            ("window_size", "2"),
            ("extra_window_size", "0"),
            ("utc_timing_url", "https://time.example/?a&b"),
            ("target_latency", "1.5"),
            ("min_playback_rate", "0.95"),
        ] {
            o.set(k, v);
        }
        let mut m = create(Output::null(&url), &o).unwrap();
        let mut p = fffmpeg_core::CodecParameters::new(fffmpeg_core::CodecId::Aac);
        (p.sample_rate, p.channels, p.bit_rate, p.extradata) = (48_000, 2, 64_000, vec![0x11, 0x90]);
        let st = Stream::new(0, p, Rational::new(1, 48_000));
        m.write_header(&[st], &Metadata::new()).unwrap();
        let first = dir.join("chunk-stream0-00001.m4s.tmp");
        for i in 0..240 {
            let time_base = Rational::new(1, 48_000);
            let pts = Some(i * 1024);
            m.write_packet(&Packet {
                data: vec![1; 50],
                pts,
                dts: pts,
                duration: 1024,
                key: true,
                time_base,
                ..Default::default()
            })
            .unwrap();
            if i == 1 {
                let text = std::fs::read_to_string(&url).unwrap();
                assert!(text.contains("availabilityTimeOffset=\"0.979\" availabilityTimeComplete=\"false\""), "{text}");
                let data = std::fs::read(&first).unwrap();
                assert_eq!(data.windows(4).filter(|w| w == b"prft").count(), 2);
                assert_eq!(data.windows(4).filter(|w| w == b"moof").count(), 2);
            }
        }
        let text = std::fs::read_to_string(&url).unwrap();
        for part in [
            "startNumber=\"1\"",
            "<Latency target=\"1500\" referenceId=\"0\"/>",
            "<PlaybackRate min=\"0.95\" max=\"1.00\"/>",
            "value=\"https://time.example/?a&amp;b\"",
            "type=\"dynamic\"",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
        assert!(!first.exists() && !dir.join("chunk-stream0-00001.m4s").exists());
        m.write_trailer().unwrap();
        assert!(dir.join("chunk-stream0-00006.m4s").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rates() {
        let of = |segments: &[(u64, f64)]| {
            let mut r = Rates::default();
            segments.iter().for_each(|&(bytes, seconds)| r.add(bytes, seconds, 2.0));
            r.get()
        };
        assert_eq!(of(&[]), (0, 0));
        assert_eq!(of(&[(1000, 2.0), (3000, 2.0), (2000, 2.0)]), (12_000, 8_000));
        // a short segment counts with its neighbours only: 0.5 s at 32000, or 2.5 s at 9600
        assert_eq!(of(&[(1000, 2.0), (2000, 0.5)]), (9_600, 9_600));
        assert_eq!(of(&[(1000, 2.0), (2000, 0.5), (1000, 2.0)]).0, 9_600);
        // three in a row that make up one: 0.9 + 0.9 + 0.9 s
        assert_eq!(of(&[(100, 0.9), (900, 0.9), (900, 0.9), (900, 0.9), (100, 2.0)]).0, 8_000);
        // nothing but a short one
        assert_eq!(of(&[(100, 0.1)]), (8_000, 8_000));
    }

    /// Without a declared bit rate the last manifest counts all that was written, the init segment too.
    #[test]
    fn bandwidth_at_the_end() {
        for declared in [0, 64_000] {
            let dir = std::env::temp_dir().join(format!("fffmpeg-dash-rate-{declared}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let url = dir.join("o.mpd").to_str().unwrap().to_string();
            let mut o = Options::new();
            o.set("seg_duration", "1");
            let mut m = create(Output::null(&url), &o).unwrap();
            let mut p = fffmpeg_core::CodecParameters::new(fffmpeg_core::CodecId::Aac);
            (p.sample_rate, p.channels, p.bit_rate, p.extradata) = (48_000, 2, declared, vec![0x11, 0x90]);
            let time_base = Rational::new(1, 48_000);
            m.write_header(&[Stream::new(0, p, time_base)], &Metadata::new()).unwrap();
            let rate = || {
                let text = std::fs::read_to_string(&url).unwrap();
                let (_, rest) = text.split_once("bandwidth=\"").unwrap();
                rest.split_once('"').unwrap().0.parse::<u64>().unwrap()
            };
            for i in 0..240 {
                let pts = Some(i * 1024);
                // (the packets grow, so that the first segment is not like the rest)
                let data = vec![1; 50 + i as usize];
                m.write_packet(&Packet {
                    data,
                    pts,
                    dts: pts,
                    duration: 1024,
                    key: true,
                    time_base,
                    ..Default::default()
                })
                .unwrap();
            }
            let size = |name: &str| std::fs::metadata(dir.join(name)).unwrap().len();
            let running = rate();
            m.write_trailer().unwrap();
            if declared > 0 {
                assert_eq!((running, rate()), (declared, declared));
            } else {
                let total: u64 = std::fs::read_dir(&dir)
                    .unwrap()
                    .map(|f| f.unwrap().file_name().into_string().unwrap())
                    .filter(|n| n.ends_with(".m4s"))
                    .map(|n| size(&n))
                    .sum();
                assert_eq!(rate(), total * 8 * 48_000 / (240 * 1024));
                assert!(running < rate(), "{running}");
            }
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn durations() {
        assert_eq!(iso_duration(10_000_000), "PT10.0S");
        assert_eq!(iso_duration(2_560_000), "PT2.5S");
        assert_eq!(iso_duration(75_990_000), "PT1M15.9S");
        assert_eq!(iso_duration(3_600_000_000), "PT1H0M0.0S");
        assert_eq!(xml_escape("a<b>&\"c'"), "a&lt;b&gt;&amp;&quot;c&apos;");
    }
}
