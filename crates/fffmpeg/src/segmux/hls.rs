//! The HLS muxer: MPEG-TS or fragmented MP4 segments, media playlists that follow
//! ffmpeg's `hls` muxer line by line, variant streams and the master playlist.
use super::fmp4::{FragWriter, STYP};
use super::place::{is_url, Place, Progress};
use super::{
    basename, clock, dict, dirname, flags_of, muxer_time_base, packet_in, parse_duration_us, strip_file_url, NegShift,
};
use fffmpeg_core::{
    rescale, CodecId, Error, MediaType, Metadata, Muxer, Options, Output, Packet, Rational, Result, Stream,
};
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PlaylistType {
    None,
    Event,
    Vod,
}

#[derive(Clone, Default, Debug)]
struct Flags {
    single_file: bool,
    temp_file: bool,
    delete_segments: bool,
    round_durations: bool,
    discont_start: bool,
    omit_endlist: bool,
    split_by_time: bool,
    append_list: bool,
    program_date_time: bool,
    sls_index: bool,
    sls_duration: bool,
    sls_size: bool,
    independent_segments: bool,
    periodic_rekey: bool,
    iframes_only: bool,
}

#[derive(Clone, Debug)]
struct KeyInfo {
    uri: String,
    key: [u8; 16],
    /// 32 hexadecimal digits, empty = derived from the first sequence number.
    iv: String,
}

/// One entry of `-cc_stream_map`: captions inside the pictures.
#[derive(Debug, PartialEq)]
struct Captions {
    group: String,
    instream_id: String,
    language: Option<String>,
}

struct Config {
    url: String,
    time: i64,
    init_time: i64,
    list_size: usize,
    delete_threshold: usize,
    allow_cache: Option<bool>,
    base_url: String,
    segment_filename: Option<String>,
    segment_opts: Options,
    fmp4: bool,
    init_filename: String,
    flags: Flags,
    strftime: bool,
    strftime_mkdir: bool,
    pl_type: PlaylistType,
    start_sequence: i64,
    var_stream_map: Option<String>,
    master_pl_name: Option<String>,
    key: Option<KeyInfo>,
    /// `-hls_key_info_file`, which `periodic_rekey` reads again for each segment.
    key_info_file: Option<String>,
    /// `-hls_segment_size`: segments share a file until it has so many bytes.
    segment_size: u64,
    /// `-hls_part_time`: segments also come in parts of so many microseconds (0: they do not).
    part_time: i64,
    init_resend: bool,
    /// The master playlist is written again after so many segments (0: only at the end).
    publish_rate: i64,
    captions: Vec<Captions>,
    subtitle_path: Option<String>,
    place: Place,
}

#[derive(Clone, Debug)]
struct Seg {
    /// As written in the playlist (without the base URL).
    filename: String,
    /// Where the file is, for `delete_segments` (empty for entries of an older run).
    path: String,
    duration: f64,
    discont: bool,
    pos: u64,
    size: u64,
    key_uri: String,
    iv: String,
    /// The subtitles of the same time.
    vtt: String,
    parts: Vec<Part>,
}

/// A piece of a segment that players get before the segment is complete.
#[derive(Clone, Debug)]
struct Part {
    path: String,
    duration: f64,
    /// It begins with a key picture.
    independent: bool,
}

enum Inner {
    #[cfg(feature = "mpegts")]
    Ts(fffmpeg_mpegts::TsWriter),
    Fmp4(FragWriter),
}

/// One variant stream: its own playlist, segments and (for fmp4) initialization segment.
struct Variant {
    playlist: String,
    seg_pattern: String,
    init_path: String,
    init_uri: String,
    /// Indices of this variant's streams in the muxer's stream list.
    streams: Vec<usize>,
    agroup: Option<String>,
    language: Option<String>,
    is_default: bool,
    has_video: bool,
    ref_stream: usize,
    tbs: Vec<Rational>,
    media: Vec<MediaType>,
    inner: Option<Inner>,
    out: Option<Output>,
    cur_path: String,
    cur_tmp: Option<String>,
    init_size: u64,
    init_written: bool,
    segments: VecDeque<Seg>,
    /// Newest first.
    old_segments: Vec<Seg>,
    sequence: i64,
    number: i64,
    recording_time: i64,
    start_pts: Option<i64>,
    start_pts_from_audio: bool,
    end_pts: Option<i64>,
    new_start: bool,
    duration: f64,
    dpp: f64,
    packets_written: u64,
    start_pos: u64,
    discontinuity: bool,
    initial_prog_date_time: f64,
    total_size: u64,
    total_duration: f64,
    max_bitrate: f64,
    iv: String,
    video_params: Option<(usize, usize)>,
    codecs: Option<String>,
    channels: u16,
    nominal_bitrate: u64,
    /// The file that the segments go into, with `-hls_segment_size`.
    file_number: i64,
    /// What encrypts now.
    key: Option<KeyInfo>,
    captions: Option<String>,
    subtitles: Option<Subtitles>,
    /// The parts of the segment under way, and what is in them.
    parts: Vec<Part>,
    data: Vec<u8>,
    /// The part under way: where it began and whether a decoder can start there.
    part: Option<(i64, bool)>,
    /// How long a part is at most, in seconds; 0 before there is one.
    part_target: f64,
    /// Where the last packet of the reference stream ends.
    last_end: i64,
}

/// The subtitles beside a variant: a playlist of WebVTT files that are as long as its segments.
struct Subtitles {
    playlist: String,
    pattern: String,
    group: Option<String>,
    codec: CodecId,
    /// Start and end in milliseconds, and the text.
    cues: Vec<(i64, i64, String)>,
    count: u64,
}

pub struct HlsMuxer {
    cfg: Config,
    variants: Vec<Variant>,
    /// Stream index → (variant, index inside the variant).
    map: Vec<Option<(usize, usize)>>,
    master_written: bool,
    has_default_key: bool,
    /// The shift of timestamps below zero, in the time bases of the segments.
    shift: Option<NegShift>,
}

fn flag_names() -> &'static [&'static str] {
    &[
        "single_file",
        "temp_file",
        "delete_segments",
        "round_durations",
        "discont_start",
        "omit_endlist",
        "split_by_time",
        "append_list",
        "program_date_time",
        "second_level_segment_index",
        "second_level_segment_duration",
        "second_level_segment_size",
        "periodic_rekey",
        "independent_segments",
        "iframes_only",
    ]
}

fn hex16(s: &str) -> Option<[u8; 16]> {
    let s = s.trim().trim_start_matches("0x").trim_start_matches("0X");
    if s.len() != 32 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 16];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

fn read_key_file(path: &str) -> Result<[u8; 16]> {
    let data = std::fs::read(path)
        .map_err(|e| Error::Io(std::io::Error::new(e.kind(), format!("hls: error opening key file {path}: {e}"))))?;
    if data.len() < 16 {
        return Err(Error::invalid(format!("hls: error reading key file {path}: it must hold 16 bytes")));
    }
    Ok(data[..16].try_into().unwrap())
}

fn load_key_info(path: &str) -> Result<KeyInfo> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::Io(std::io::Error::new(e.kind(), format!("hls: error opening key info file {path}: {e}")))
    })?;
    let mut lines = text.lines().map(|l| l.trim_end_matches('\r'));
    let uri = lines.next().unwrap_or("").to_string();
    let key_file = lines.next().unwrap_or("").to_string();
    let iv = lines.next().unwrap_or("").trim().to_string();
    if uri.is_empty() {
        return Err(Error::invalid(format!("hls: no key URI specified in key info file {path}")));
    }
    if key_file.is_empty() {
        return Err(Error::invalid(format!("hls: no key file specified in key info file {path}")));
    }
    if !iv.is_empty() && hex16(&iv).is_none() {
        return Err(Error::invalid(format!("hls: the IV in key info file {path} must be 32 hexadecimal digits")));
    }
    Ok(KeyInfo { uri, key: read_key_file(&key_file)?, iv })
}

#[cfg(feature = "hls")]
fn encrypt(data: &[u8], key: &[u8; 16], iv: &[u8; 16]) -> Result<Vec<u8>> {
    Ok(fffmpeg_net::hls::crypto::encrypt(data, key, iv))
}

#[cfg(not(feature = "hls"))]
fn encrypt(_data: &[u8], _key: &[u8; 16], _iv: &[u8; 16]) -> Result<Vec<u8>> {
    Err(Error::unsupported("hls: segment encryption needs the 'hls' feature of this build"))
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let url = strip_file_url(out.name()).to_string();
    if url.is_empty() || fffmpeg_core::io::is_pipe_url(&url) {
        return Err(Error::arg("hls: the output must be a playlist file name"));
    }
    let segment_filename = opts.get("hls_segment_filename").map(|s| strip_file_url(s).to_string());
    let mut place = Place::new("hls", &[Some(&url), segment_filename.as_ref()], opts)?;
    // (an addition of FFFmpeg: Low-Latency HLS needs a server that knows what comes next)
    if let Some(address) = opts.get("hls_serve").filter(|a| !a.is_empty()) {
        place.serve(address, &url)?;
    }
    let names = flags_of(opts.get("hls_flags"), &[]);
    if let Some(bad) = names.iter().find(|n| !flag_names().contains(&n.as_str())) {
        return Err(Error::arg(format!("hls: unknown hls_flags value '{bad}'")));
    }
    let has = |n: &str| names.iter().any(|x| x == n);
    let flags = Flags {
        single_file: has("single_file"),
        temp_file: has("temp_file"),
        delete_segments: has("delete_segments"),
        round_durations: has("round_durations"),
        discont_start: has("discont_start"),
        omit_endlist: has("omit_endlist"),
        split_by_time: has("split_by_time"),
        append_list: has("append_list"),
        program_date_time: has("program_date_time"),
        sls_index: has("second_level_segment_index"),
        sls_duration: has("second_level_segment_duration"),
        sls_size: has("second_level_segment_size"),
        independent_segments: has("independent_segments"),
        periodic_rekey: has("periodic_rekey"),
        iframes_only: has("iframes_only"),
    };
    if place.is_server() {
        // what needs to read a file back or to write into its middle
        let encrypts = opts.contains("hls_key_info_file") || opts.get_bool("hls_enc", false);
        for (on, name) in [
            (flags.single_file, "-hls_flags single_file"),
            (flags.append_list, "-hls_flags append_list"),
            (encrypts && !opts.contains("hls_key_info_file"), "-hls_enc (use -hls_key_info_file)"),
        ] {
            if on {
                return Err(Error::unsupported(format!("hls: {name} is not supported when writing to a server")));
            }
        }
    }
    let strftime = opts.get_bool("strftime", false);
    if !strftime {
        for (on, name) in [
            (flags.sls_index, "second_level_segment_index"),
            (flags.sls_duration, "second_level_segment_duration"),
            (flags.sls_size, "second_level_segment_size"),
        ] {
            if on {
                return Err(Error::arg(format!("hls: {name} hls_flag requires strftime to be true")));
            }
        }
    }
    let pl_type = match opts.get("hls_playlist_type") {
        None | Some("") | Some("0") => PlaylistType::None,
        Some("event") | Some("1") => PlaylistType::Event,
        Some("vod") | Some("2") => PlaylistType::Vod,
        Some(o) => return Err(Error::arg(format!("hls: unknown hls_playlist_type '{o}'"))),
    };
    let fmp4 = match opts.get("hls_segment_type") {
        None | Some("mpegts") | Some("0") => false,
        Some("fmp4") | Some("1") => true,
        Some(o) => return Err(Error::arg(format!("hls: unknown hls_segment_type '{o}'"))),
    };
    let time = parse_duration_us(opts, "hls_time")?.unwrap_or(2_000_000);
    if time <= 0 {
        return Err(Error::arg("hls: hls_time must be greater than zero"));
    }
    let mut list_size: usize = opts.get_parsed("hls_list_size")?.unwrap_or(5);
    if pl_type != PlaylistType::None {
        list_size = 0;
    }
    let now = clock::now();
    let start_sequence: i64 = match opts.get("hls_start_number_source") {
        None | Some("generic") | Some("0") => opts.get_parsed::<i64>("start_number")?.unwrap_or(0),
        Some("epoch") | Some("1") => now.unix,
        Some("epoch_us") | Some("3") => now.unix * 1_000_000 + now.micros as i64,
        Some("datetime") | Some("2") => clock::strftime("%Y%m%d%H%M%S", &now).and_then(|s| s.parse().ok()).unwrap_or(0),
        Some(o) => return Err(Error::arg(format!("hls: unknown hls_start_number_source '{o}'"))),
    };
    let mut key = None;
    if let Some(path) = opts.get("hls_key_info_file") {
        key = Some(load_key_info(strip_file_url(path))?);
    } else if opts.get_bool("hls_enc", false) {
        // ffmpeg takes the first 16 characters of -hls_enc_key and -hls_enc_iv as they are
        // (it does not read them as hexadecimal digits)
        let first16 = |name: &str, v: &str| -> Result<[u8; 16]> {
            let b = v.as_bytes();
            if b.len() < 16 {
                return Err(Error::arg(format!("hls: {name} must have at least 16 characters")));
            }
            let mut out = [0u8; 16];
            out.copy_from_slice(&b[..16]);
            Ok(out)
        };
        let key_bytes = match opts.get("hls_enc_key") {
            Some(k) => first16("hls_enc_key", k)?,
            None => {
                use std::io::Read;
                let mut b = [0u8; 16];
                std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).map_err(|_| {
                    Error::unsupported(
                        "hls: no random source for -hls_enc on this system; give the key with -hls_enc_key",
                    )
                })?;
                b
            }
        };
        // the key goes where its URL says, and next to the playlist without one
        let (key_file, uri) = match opts.get("hls_enc_key_url") {
            Some(u) if fffmpeg_core::io::protocol_of(u).is_some_and(|p| p != "file") => {
                return Err(Error::unsupported(format!(
                    "hls: writing the key to '{u}' is not supported (only local files)"
                )));
            }
            Some(u) => (strip_file_url(u).to_string(), u.to_string()),
            None => {
                let f = format!("{url}.key");
                let uri = basename(&f).to_string();
                (f, uri)
            }
        };
        std::fs::write(&key_file, key_bytes)
            .map_err(|e| super::with_context(format!("hls: Failed to open file '{key_file}': {e}"), e))?;
        // (whoever may watch needs it)
        place.put(&key_file);
        let iv = match opts.get("hls_enc_iv") {
            Some(v) => first16("hls_enc_iv", v)?.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            None => String::new(),
        };
        key = Some(KeyInfo { uri, key: key_bytes, iv });
    }
    let key_info_file =
        opts.get("hls_key_info_file").filter(|_| flags.periodic_rekey).map(|p| strip_file_url(p).to_string());
    // (an addition of FFFmpeg: Low-Latency HLS, RFC 8216bis, 4.4.4.9)
    let part_time = parse_duration_us(opts, "hls_part_time")?.unwrap_or(0).max(0);
    if part_time > 0 {
        if !fmp4 {
            return Err(Error::arg("hls: -hls_part_time needs -hls_segment_type fmp4"));
        }
        if flags.single_file || strftime {
            return Err(Error::unsupported("hls: -hls_part_time with single_file or -strftime is not supported"));
        }
        if part_time * 2 > time {
            return Err(Error::arg("hls: -hls_part_time must be at most half of -hls_time"));
        }
    }
    let segment_size: u64 = opts.get_parsed("hls_segment_size")?.unwrap_or(0);
    if segment_size > 0 {
        for (on, name) in [
            (fmp4, "fmp4 segments"),
            (key.is_some(), "encryption"),
            (place.is_server(), "an output to a server"),
            (strftime, "-strftime"),
        ] {
            if on {
                return Err(Error::unsupported(format!("hls: -hls_segment_size with {name} is not supported")));
            }
        }
    }
    if key.is_some() && fmp4 {
        return Err(Error::unsupported("hls: Encrypted fmp4 not yet supported"));
    }
    let mut segment_opts = dict(opts.get("hls_ts_options"));
    segment_opts.extend(&dict(opts.get("hls_segment_options")));
    if let (Some(d), false) = (opts.get("muxdelay"), segment_opts.contains("muxdelay")) {
        // the delay of the output is the delay of its segments
        segment_opts.set("muxdelay", d);
    }
    if !fmp4 {
        // tables only where a segment or a group of pictures starts, as ffmpeg writes them
        for period in ["pat_period", "sdt_period"] {
            if !segment_opts.contains(period) {
                segment_opts.set(period, "40000");
            }
        }
        // and the clock with every picture
        if !segment_opts.contains("pcr_period") {
            segment_opts.set("pcr_period", "0");
        }
    }
    let cfg = Config {
        url,
        time,
        init_time: parse_duration_us(opts, "hls_init_time")?.unwrap_or(0).max(0),
        list_size,
        delete_threshold: opts.get_parsed::<usize>("hls_delete_threshold")?.unwrap_or(1).max(1),
        allow_cache: match opts.get("hls_allow_cache") {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        },
        base_url: opts.get("hls_base_url").unwrap_or("").to_string(),
        segment_filename,
        segment_opts,
        fmp4,
        init_filename: opts.get("hls_fmp4_init_filename").unwrap_or("init.mp4").to_string(),
        flags,
        strftime,
        strftime_mkdir: opts.get_bool("strftime_mkdir", false),
        pl_type,
        start_sequence,
        var_stream_map: opts.get("var_stream_map").map(|s| s.to_string()),
        master_pl_name: opts.get("master_pl_name").map(|s| s.to_string()),
        key,
        key_info_file,
        segment_size,
        part_time,
        init_resend: opts.get_bool("hls_fmp4_init_resend", false),
        publish_rate: opts.get_parsed::<i64>("master_pl_publish_rate")?.unwrap_or(0).max(0),
        captions: opts.get("cc_stream_map").map(parse_cc_stream_map).transpose()?.unwrap_or_default(),
        subtitle_path: opts.get("hls_subtitle_path").map(|s| strip_file_url(s).to_string()),
        place,
    };
    Ok(Box::new(HlsMuxer {
        cfg,
        variants: Vec::new(),
        map: Vec::new(),
        master_written: false,
        has_default_key: false,
        shift: None,
    }))
}

/// One entry of `-var_stream_map`.
#[derive(Default, Debug, PartialEq)]
struct VarDef {
    streams: Vec<(MediaType, usize)>,
    agroup: Option<String>,
    name: Option<String>,
    language: Option<String>,
    default: Option<bool>,
    sgroup: Option<String>,
    ccgroup: Option<String>,
}

fn parse_var_stream_map(map: &str) -> Result<Vec<VarDef>> {
    let mut defs = Vec::new();
    for variant in map.split([' ', '\t']).filter(|s| !s.is_empty()) {
        let mut d = VarDef::default();
        for key in variant.split(',').filter(|s| !s.is_empty()) {
            let (k, v) = key
                .split_once(':')
                .ok_or_else(|| Error::arg(format!("hls: Invalid keyval {key} in var_stream_map")))?;
            match k {
                "v" | "a" | "s" => {
                    let n: usize = v
                        .parse()
                        .map_err(|_| Error::arg(format!("hls: Invalid stream number: '{key}' in var_stream_map")))?;
                    let media = match k {
                        "v" => MediaType::Video,
                        "a" => MediaType::Audio,
                        _ => MediaType::Subtitle,
                    };
                    d.streams.push((media, n));
                }
                "agroup" => d.agroup = Some(v.to_string()),
                "name" => d.name = Some(v.to_string()),
                "language" => d.language = Some(v.to_string()),
                "default" => d.default = Some(matches!(v.to_ascii_lowercase().as_str(), "yes" | "1" | "true")),
                "sgroup" => d.sgroup = Some(v.to_string()),
                "ccgroup" => d.ccgroup = Some(v.to_string()),
                _ => return Err(Error::arg(format!("hls: Invalid keyval {key} in var_stream_map"))),
            }
        }
        if d.streams.is_empty() {
            return Err(Error::arg(format!("hls: no streams in the variant definition '{variant}'")));
        }
        defs.push(d);
    }
    if defs.is_empty() {
        return Err(Error::arg("hls: empty var_stream_map"));
    }
    Ok(defs)
}

fn parse_cc_stream_map(map: &str) -> Result<Vec<Captions>> {
    let mut all = Vec::new();
    for entry in map.split([' ', '\t']).filter(|s| !s.is_empty()) {
        let (mut group, mut instream_id, mut language) = (String::new(), String::new(), None);
        for key in entry.split(',').filter(|s| !s.is_empty()) {
            match key.split_once(':') {
                Some(("ccgroup", v)) => group = v.to_string(),
                Some(("instreamid", v)) => instream_id = v.to_string(),
                Some(("language", v)) => language = Some(v.to_string()),
                _ => return Err(Error::arg(format!("hls: Invalid keyval {key} in cc_stream_map"))),
            }
        }
        if group.is_empty() || instream_id.is_empty() {
            return Err(Error::arg("hls: ccgroup or instreamid not specified in cc_stream_map"));
        }
        let number = |p: &str, most: u32| {
            instream_id.strip_prefix(p).and_then(|n| n.parse().ok()).is_some_and(|n: u32| (1..=most).contains(&n))
        };
        if !number("CC", 4) && !number("SERVICE", 63) {
            return Err(Error::arg(format!("hls: Invalid instream ID '{instream_id}' in cc_stream_map")));
        }
        all.push(Captions { group, instream_id, language });
    }
    Ok(all)
}

/// Replace `%v` with the variant's name or index.
fn expand_variant(pattern: &str, tag: &str) -> (String, bool) {
    match pattern.find("%v") {
        Some(_) => (pattern.replace("%v", tag), true),
        None => (pattern.to_string(), false),
    }
}

/// The codec name of the `CODECS` attribute, `None` when ffmpeg has none for the codec.
pub(crate) fn codec_string(st: &Stream) -> Option<String> {
    let p = &st.params;
    match p.codec_id {
        CodecId::H264 => {
            let e = &p.extradata;
            if e.len() >= 4 && e[0] == 1 {
                return Some(format!("avc1.{:02x}{:02x}{:02x}", e[1], e[2], e[3]));
            }
            if let Some(sps) = fffmpeg_core::h26x::annexb_nals(e).into_iter().find(|n| n.len() >= 4 && n[0] & 0x1F == 7)
            {
                return Some(format!("avc1.{:02x}{:02x}{:02x}", sps[1], sps[2], sps[3]));
            }
            match (p.profile, p.level) {
                (Some(pr), Some(l)) if pr > 0 && l > 0 => Some(format!("avc1.{:02x}00{:02x}", pr & 0xFF, l & 0xFF)),
                _ => Some("avc1".to_string()),
            }
        }
        CodecId::Hevc => Some("hvc1".to_string()),
        CodecId::Aac => {
            let object_type = fffmpeg_core::h26x::aac_parse_asc(&p.extradata).map(|a| a.0 as i32).unwrap_or(2);
            Some(format!("mp4a.40.{}", if object_type <= 0 { 2 } else { object_type }))
        }
        CodecId::Mp2 => Some("mp4a.40.33".to_string()),
        CodecId::Mp3 => Some("mp4a.40.34".to_string()),
        CodecId::Ac3 => Some("ac-3".to_string()),
        CodecId::Eac3 => Some("ec-3".to_string()),
        CodecId::Opus => Some("opus".to_string()),
        CodecId::Flac => Some("fLaC".to_string()),
        _ => None,
    }
}

fn mkdir_for(path: &str) -> Result<()> {
    let dir = dirname(path);
    if !dir.is_empty() && !is_url(path) {
        std::fs::create_dir_all(dir)?;
    }
    Ok(())
}

/// Expand the `%d` of a segment name; a name without one is an error unless `strftime`
/// already made it unique.
fn sequence_name(pattern: &str, n: i64, strftime: bool) -> Result<String> {
    if strftime {
        return Ok(pattern.to_string());
    }
    super::frame_filename(pattern, n).ok_or_else(|| {
        Error::arg(format!("hls: Invalid segment filename template '{pattern}' you can try to use -strftime 1 with it"))
    })
}

/// `second_level_segment_*`: fill `%[0N]d` / `%[0N]s` / `%[0N]t` of a name that went
/// through strftime.
fn second_level(name: &str, letter: char, value: i64) -> String {
    super::expand_number(name, letter, value, true).unwrap_or_else(|| name.to_string())
}

struct ParsedPlaylist {
    sequence: i64,
    segments: Vec<(String, f64, bool)>,
}

/// What `append_list` needs from an existing media playlist.
fn parse_playlist(text: &str) -> ParsedPlaylist {
    let mut p = ParsedPlaylist { sequence: 0, segments: Vec::new() };
    let mut dur = 0.0f64;
    let mut discont = false;
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            p.sequence = v.trim().parse().unwrap_or(0);
        } else if line.starts_with("#EXT-X-DISCONTINUITY") && !line.starts_with("#EXT-X-DISCONTINUITY-SEQUENCE") {
            discont = true;
        } else if let Some(v) = line.strip_prefix("#EXTINF:") {
            dur = v.split(',').next().unwrap_or("").trim().parse::<f64>().ok().filter(|d| d.is_finite()).unwrap_or(0.0);
        } else if line.is_empty() || line.starts_with('#') {
            continue;
        } else {
            p.segments.push((line.to_string(), dur, discont));
            dur = 0.0;
            discont = false;
        }
    }
    p
}

impl Variant {
    fn nb_entries(&self) -> i64 {
        self.segments.len() as i64
    }

    fn open_inner(&mut self, cfg: &Config, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let local: Vec<Stream> = self
            .streams
            .iter()
            .filter(|&&si| streams[si].media_type() != MediaType::Subtitle)
            .enumerate()
            .map(|(i, &si)| {
                let mut s = streams[si].clone();
                s.index = i;
                // timestamps are moved up to zero: there is no priming to cut away
                s.params.initial_padding = 0;
                s
            })
            .collect();
        if cfg.fmp4 {
            self.inner = Some(Inner::Fmp4(FragWriter::new(&local, metadata, &cfg.segment_opts)?));
            return Ok(());
        }
        #[cfg(feature = "mpegts")]
        {
            self.inner = Some(Inner::Ts(fffmpeg_mpegts::TsWriter::new(&local, metadata, &cfg.segment_opts)?));
            Ok(())
        }
        #[cfg(not(feature = "mpegts"))]
        Err(Error::unsupported(
            "hls: MPEG-TS segments need the 'mpegts' feature of this build (use -hls_segment_type fmp4)",
        ))
    }

    /// Start the next segment file.
    fn start_segment(&mut self, cfg: &Config) -> Result<()> {
        self.number += 1;
        self.new_start = true;
        let mut pattern = self.seg_pattern.clone();
        if cfg.strftime {
            pattern = clock::strftime_now(&pattern).ok_or_else(|| {
                Error::arg(format!("hls: Could not get segment filename with strftime from '{pattern}'"))
            })?;
            if cfg.flags.sls_index {
                pattern = second_level(&pattern, 'd', self.sequence);
            }
            if cfg.strftime_mkdir {
                mkdir_for(&pattern)?;
            }
        }
        let path = if cfg.flags.single_file {
            pattern
        } else if cfg.segment_size > 0 {
            sequence_name(&pattern, self.file_number, false)?
        } else {
            sequence_name(&pattern, self.sequence, cfg.strftime)?
        };
        if let Some(file) = &cfg.key_info_file {
            self.key = Some(load_key_info(file)?);
            self.iv.clear();
        }
        if let Some(k) = &self.key {
            if self.iv.is_empty() {
                self.iv = if k.iv.is_empty() { format!("{:032x}", self.sequence.max(0)) } else { k.iv.clone() };
            }
        }
        self.cur_path = path.clone();
        self.cur_tmp = None;
        if cfg.fmp4 {
            // written in one piece when the fragment is complete
            return Ok(());
        }
        if (cfg.flags.single_file || cfg.segment_size > 0) && self.out.is_some() {
            #[cfg(feature = "mpegts")]
            if let Some(Inner::Ts(w)) = self.inner.as_mut() {
                w.request_tables();
            }
            return Ok(());
        }
        let out = if self.key.is_some() || is_url(&path) {
            Output::memory()
        } else if cfg.flags.temp_file && !cfg.flags.single_file && cfg.segment_size == 0 {
            let tmp = format!("{path}.tmp");
            let o = Output::create(&tmp)
                .map_err(|e| super::with_context(format!("hls: Failed to open file '{tmp}': {e}"), e))?;
            self.cur_tmp = Some(tmp);
            o
        } else {
            Output::create(&path)
                .map_err(|e| super::with_context(format!("hls: Failed to open file '{path}': {e}"), e))?
        };
        self.out = Some(out);
        #[cfg(feature = "mpegts")]
        if let Some(Inner::Ts(w)) = self.inner.as_mut() {
            if self.number > 1 {
                w.request_tables();
            }
        }
        Ok(())
    }

    /// Complete the current segment's data and add it to the playlist. `until`: where the next
    /// one begins, in milliseconds.
    fn finish_segment(&mut self, cfg: &Config, duration: f64, until: Option<i64>) -> Result<()> {
        let mut path = self.cur_path.clone();
        let (pos, size);
        // the segment, when it is written in one piece
        let mut whole: Option<Vec<u8>> = None;
        match self.inner.as_mut() {
            #[cfg(feature = "mpegts")]
            Some(Inner::Ts(w)) => {
                let out = self.out.as_mut().ok_or_else(|| Error::arg("hls: no open segment"))?;
                w.flush(out)?;
                out.flush()?;
                let end = out.tell();
                if cfg.flags.single_file || cfg.segment_size > 0 {
                    pos = self.start_pos;
                    size = end - self.start_pos;
                    self.start_pos = end;
                    if cfg.segment_size > 0 && end >= cfg.segment_size {
                        // the next one begins a file
                        self.out = None;
                        self.start_pos = 0;
                        self.file_number += 1;
                    }
                } else {
                    pos = 0;
                    let out = self.out.take().unwrap();
                    if let Some(k) = &self.key {
                        let plain = out.into_memory().unwrap_or_default();
                        let iv = hex16(&self.iv).unwrap_or([0u8; 16]);
                        let data = encrypt(&plain, &k.key, &iv)?;
                        size = data.len() as u64;
                        whole = Some(data);
                    } else {
                        size = end;
                        if is_url(&path) {
                            whole = out.into_memory();
                        }
                    }
                }
            }
            Some(Inner::Fmp4(w)) if cfg.part_time > 0 => {
                let _ = w;
                let end = self.last_end.max(self.part.map_or(0, |p| p.0));
                self.end_part(cfg, end)?;
                pos = 0;
                let data = std::mem::take(&mut self.data);
                size = data.len() as u64;
                whole = Some(data);
            }
            Some(Inner::Fmp4(w)) => {
                let frag = w.flush()?;
                let init = w.init_segment().map(|b| b.to_vec());
                if cfg.flags.single_file {
                    if self.out.is_none() {
                        let mut o = Output::create(&path)
                            .map_err(|e| super::with_context(format!("hls: Failed to open file '{path}': {e}"), e))?;
                        let init = init.unwrap_or_default();
                        o.write(&init)?;
                        self.init_size = init.len() as u64;
                        self.init_written = true;
                        self.start_pos = o.tell();
                        self.out = Some(o);
                    }
                    let o = self.out.as_mut().unwrap();
                    o.write(&frag.data)?;
                    o.flush()?;
                    pos = self.start_pos;
                    size = frag.data.len() as u64;
                    self.start_pos = o.tell();
                } else {
                    if !self.init_written || cfg.init_resend {
                        if let Some(init) = init {
                            cfg.place.store(&self.init_path, &init, false)?;
                            self.init_written = true;
                        }
                    }
                    pos = 0;
                    size = frag.data.len() as u64;
                    whole = Some(frag.data);
                }
            }
            None => return Err(Error::arg("hls: write_packet before write_header")),
        }
        // second level names know the size and the duration only now
        if cfg.strftime && (cfg.flags.sls_size || cfg.flags.sls_duration) && !cfg.flags.single_file {
            let mut name = path.clone();
            if cfg.flags.sls_size {
                name = second_level(&name, 's', size as i64);
            }
            if cfg.flags.sls_duration {
                name = second_level(&name, 't', (duration * 1_000_000.0).round() as i64);
            }
            if name != path {
                if whole.is_none() {
                    let from = self.cur_tmp.take().unwrap_or_else(|| path.clone());
                    std::fs::rename(&from, &name)?;
                }
                path = name;
            }
        }
        if let Some(data) = whole {
            cfg.place.store(&path, &data, cfg.flags.temp_file)?;
        }
        if let Some(tmp) = self.cur_tmp.take_if(|_| self.out.is_none()) {
            std::fs::rename(&tmp, &path).map_err(|e| {
                Error::Io(std::io::Error::new(e.kind(), format!("hls: failed to rename file {tmp} to {path}: {e}")))
            })?;
        }
        let vtt = self.write_cues(cfg, until)?;
        cfg.place.put(&path);
        self.append_segment(cfg, &path, duration, pos, size, vtt);
        Ok(())
    }

    /// The part under way ends at `at` (in the time base of the reference stream).
    fn end_part(&mut self, cfg: &Config, at: i64) -> Result<()> {
        let Some((from, independent)) = self.part.take() else { return Ok(()) };
        let Some(Inner::Fmp4(w)) = self.inner.as_mut() else { return Ok(()) };
        let data = w.fragment(false, independent)?;
        if data.is_empty() {
            return Ok(());
        }
        if !self.init_written || cfg.init_resend && self.parts.is_empty() {
            cfg.place.store(&self.init_path, w.init_segment().unwrap_or(&[]), false)?;
            self.init_written = true;
        }
        let path = self.next_part();
        cfg.place.store(&path, &data, true)?;
        if self.data.is_empty() {
            self.data.extend_from_slice(STYP);
        }
        self.data.extend_from_slice(&data);
        let duration = (at - from) as f64 * self.tbs[self.ref_stream].as_f64();
        // A part takes whole pictures, and none but the last may be shorter than 85 % of what the playlist promises
        // (RFC 8216bis, 4.4.3.7): four pictures of film are less than that of 0.2 seconds.
        if self.part_target == 0.0 {
            let wanted = cfg.part_time as f64 / 1e6;
            self.part_target = if duration < 0.85 * wanted { duration } else { wanted };
        }
        self.parts.push(Part { path, duration, independent });
        Ok(())
    }

    /// The name of the part under way.
    fn next_part(&self) -> String {
        let stem = self.cur_path.strip_suffix(".m4s").unwrap_or(&self.cur_path);
        format!("{stem}.part{}.m4s", self.parts.len())
    }

    /// Players need parts only at the end of the playlist: this many segments show them.
    const PARTS_OF: usize = 3;

    fn append_segment(&mut self, cfg: &Config, path: &str, duration: f64, pos: u64, size: u64, vtt: String) {
        self.total_size += size;
        self.total_duration += duration;
        // the final, possibly very short segment does not count for the peak bit rate
        if duration > 0.5 {
            self.max_bitrate = self.max_bitrate.max(8.0 * size as f64 / duration);
        }
        let seg = Seg {
            filename: basename(path).to_string(),
            path: path.to_string(),
            duration,
            discont: std::mem::take(&mut self.discontinuity),
            pos,
            size,
            key_uri: self.key.as_ref().map(|k| k.uri.clone()).unwrap_or_default(),
            iv: self.iv.clone(),
            vtt,
            parts: std::mem::take(&mut self.parts),
        };
        self.segments.push_back(seg);
        // (somebody may still be fetching the parts that have just left the playlist)
        let old = self.segments.len().saturating_sub(2 * Self::PARTS_OF);
        for seg in self.segments.iter_mut().take(old) {
            for part in std::mem::take(&mut seg.parts) {
                cfg.place.remove(&part.path);
            }
        }
        if cfg.list_size > 0 && self.segments.len() > cfg.list_size {
            if let Some(old) = self.segments.pop_front() {
                self.initial_prog_date_time += old.duration;
                for part in &old.parts {
                    cfg.place.remove(&part.path);
                }
                self.old_segments.insert(0, old);
                if cfg.flags.delete_segments {
                    self.delete_old_segments(cfg);
                }
            }
        }
        self.sequence += 1;
    }

    /// `delete_segments`: keep at most `hls_delete_threshold` unreferenced segments, and
    /// none that ended more than one playlist duration ago.
    fn delete_old_segments(&mut self, cfg: &Config) {
        let mut playlist_duration: f64 = self.segments.iter().map(|s| s.duration).sum();
        let mut keep = 0usize;
        for (i, seg) in self.old_segments.iter().enumerate() {
            playlist_duration -= seg.duration;
            keep = i + 1;
            if playlist_duration <= -seg.duration || keep >= cfg.delete_threshold {
                break;
            }
        }
        for seg in self.old_segments.split_off(keep) {
            // (with -hls_segment_size others may still be in the same file)
            let is_used = cfg.segment_size > 0
                && (self.out.is_some() && self.cur_path == seg.path
                    || self.segments.iter().chain(&self.old_segments).any(|s| s.path == seg.path));
            if !seg.path.is_empty() && !cfg.flags.single_file && !is_used {
                cfg.place.remove(&seg.path);
            }
            if !seg.vtt.is_empty() {
                cfg.place.remove(&seg.vtt);
            }
        }
    }

    fn version(&self, cfg: &Config) -> u32 {
        let mut v = if cfg.flags.round_durations { 2 } else { 3 };
        if cfg.flags.single_file || cfg.segment_size > 0 || cfg.flags.iframes_only {
            v = v.max(4);
        }
        if cfg.flags.independent_segments {
            v = v.max(6);
        }
        if cfg.fmp4 {
            v = v.max(7);
        }
        v
    }

    fn write_playlist(&mut self, cfg: &Config, last: bool) -> Result<()> {
        let mut s = String::with_capacity(256 + self.segments.len() * 64);
        let sequence = cfg.start_sequence.max(self.sequence - self.nb_entries());
        let mut target = 0i64;
        for en in &self.segments {
            if target as f64 <= en.duration {
                target = en.duration.round_ties_even() as i64;
            }
        }
        let part_time = self.part_target;
        if cfg.part_time > 0 {
            // known from the start, and the same all the time
            target = target.max((cfg.time as f64 / 1e6).ceil() as i64);
        }
        s.push_str("#EXTM3U\n");
        s.push_str(&format!("#EXT-X-VERSION:{}\n", self.version(cfg)));
        if let Some(c) = cfg.allow_cache {
            s.push_str(&format!("#EXT-X-ALLOW-CACHE:{}\n", if c { "YES" } else { "NO" }));
        }
        s.push_str(&format!("#EXT-X-TARGETDURATION:{target}\n"));
        s.push_str(&format!("#EXT-X-MEDIA-SEQUENCE:{sequence}\n"));
        if cfg.part_time > 0 {
            // Three parts behind is what the specification recommends. But who cannot wait for the next playlist
            // at the server reads it again after a segment only (hls.js), and would run dry each time.
            let (block, more) = if cfg.place.serves() { ("CAN-BLOCK-RELOAD=YES,", 0.0) } else { ("", target as f64) };
            s.push_str(&format!("#EXT-X-SERVER-CONTROL:{block}PART-HOLD-BACK={:.5}\n", more + 3.0 * part_time));
            s.push_str(&format!("#EXT-X-PART-INF:PART-TARGET={part_time:.5}\n"));
        } else if cfg.place.serves() {
            s.push_str("#EXT-X-SERVER-CONTROL:CAN-BLOCK-RELOAD=YES\n");
        }
        match cfg.pl_type {
            PlaylistType::Event => s.push_str("#EXT-X-PLAYLIST-TYPE:EVENT\n"),
            PlaylistType::Vod => s.push_str("#EXT-X-PLAYLIST-TYPE:VOD\n"),
            PlaylistType::None => {}
        }
        if cfg.flags.iframes_only {
            s.push_str("#EXT-X-I-FRAMES-ONLY\n");
        }
        if cfg.flags.discont_start && sequence == cfg.start_sequence {
            s.push_str("#EXT-X-DISCONTINUITY\n");
        }
        if cfg.flags.independent_segments {
            s.push_str("#EXT-X-INDEPENDENT-SEGMENTS\n");
        }
        let mut key_uri = String::new();
        let mut iv = String::new();
        let mut map_written = false;
        let mut prog_date_time = self.initial_prog_date_time;
        let show_parts = |s: &mut String, parts: &[Part]| {
            for p in parts {
                let uri = format!("{}{}", cfg.base_url, basename(&p.path));
                let independent = if p.independent { ",INDEPENDENT=YES" } else { "" };
                s.push_str(&format!("#EXT-X-PART:DURATION={:.5},URI=\"{uri}\"{independent}\n", p.duration));
            }
        };
        let with_parts = self.segments.len().saturating_sub(Self::PARTS_OF);
        for (i, en) in self.segments.iter().enumerate() {
            if !en.key_uri.is_empty() && (en.key_uri != key_uri || en.iv != iv) {
                s.push_str(&format!("#EXT-X-KEY:METHOD=AES-128,URI=\"{}\"", en.key_uri));
                if !en.iv.is_empty() {
                    s.push_str(&format!(",IV=0x{}", en.iv));
                }
                s.push('\n');
                key_uri = en.key_uri.clone();
                iv = en.iv.clone();
            }
            if cfg.fmp4 && !map_written {
                map_written = true;
                if cfg.flags.single_file {
                    s.push_str(&format!("#EXT-X-MAP:URI=\"{}\",BYTERANGE=\"{}@0\"\n", en.filename, self.init_size));
                } else {
                    s.push_str(&format!("#EXT-X-MAP:URI=\"{}\"\n", self.init_uri));
                }
            }
            if en.discont {
                s.push_str("#EXT-X-DISCONTINUITY\n");
            }
            if i >= with_parts {
                show_parts(&mut s, &en.parts);
            }
            if cfg.flags.round_durations {
                s.push_str(&format!("#EXTINF:{},\n", en.duration.round_ties_even() as i64));
            } else {
                s.push_str(&format!("#EXTINF:{:.6},\n", en.duration));
            }
            if cfg.flags.single_file || cfg.segment_size > 0 {
                s.push_str(&format!("#EXT-X-BYTERANGE:{}@{}\n", en.size, en.pos));
            }
            // (players need it to know how far behind they are)
            if cfg.flags.program_date_time || cfg.part_time > 0 {
                let secs = prog_date_time.floor();
                let millis = ((prog_date_time - secs) * 1000.0).round() as i64;
                let (secs, millis) = if millis >= 1000 { (secs as i64 + 1, 0) } else { (secs as i64, millis) };
                let t = clock::broken_down(secs, 0, clock::local_offset(secs));
                let stamp = clock::strftime("%Y-%m-%dT%H:%M:%S", &t).unwrap_or_default();
                let zone = clock::strftime("%z", &t).unwrap_or_default();
                s.push_str(&format!("#EXT-X-PROGRAM-DATE-TIME:{stamp}.{millis:03}{zone}\n"));
                prog_date_time += en.duration;
            }
            s.push_str(&format!("{}{}\n", cfg.base_url, en.filename));
        }
        if !self.parts.is_empty() && !map_written {
            s.push_str(&format!("#EXT-X-MAP:URI=\"{}\"\n", self.init_uri));
        }
        show_parts(&mut s, &self.parts);
        let hint = (cfg.part_time > 0 && cfg.place.serves() && !last).then(|| self.next_part());
        if let Some(h) = &hint {
            s.push_str(&format!("#EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"{}{}\"\n", cfg.base_url, basename(h)));
        }
        if last && !cfg.flags.omit_endlist {
            s.push_str("#EXT-X-ENDLIST\n");
        }
        // Replace atomically so that clients never see a partial playlist.
        let at =
            Progress { segment: self.sequence, parts: self.parts.len(), target, ended: last, hint: hint.as_deref() };
        cfg.place.store_playlist(&self.playlist, &s, at)?;
        self.write_subtitle_playlist(cfg, last, target, sequence)
    }

    /// The subtitles that belong to the segment that ends at `until`, as a file; its name.
    fn write_cues(&mut self, cfg: &Config, until: Option<i64>) -> Result<String> {
        let mut head = String::from("WEBVTT\n");
        #[cfg(feature = "mpegts")]
        if let Some(Inner::Ts(w)) = &self.inner {
            // MPEG-TS does not begin at zero: players need to know where that is (RFC 8216, 3.5)
            if let Some(zero) = w.zero() {
                head += &format!("X-TIMESTAMP-MAP=MPEGTS:{},LOCAL:00:00:00.000\n", zero.rem_euclid(1 << 33));
            }
        }
        let sequence = self.sequence;
        let Some(t) = &mut self.subtitles else { return Ok(String::new()) };
        let path = sequence_name(&t.pattern, sequence, false)?;
        t.cues.sort_by_key(|c| c.0);
        for (start, _, text) in &t.cues {
            if until.is_none_or(|u| *start < u) {
                head += text;
            }
        }
        // (one that goes on into the next segment is in both)
        t.cues.retain(|c| until.is_some_and(|u| c.1 > u || c.0 >= u));
        cfg.place.store(&path, head.as_bytes(), cfg.flags.temp_file)?;
        Ok(path)
    }

    fn write_subtitle_playlist(&self, cfg: &Config, last: bool, target: i64, sequence: i64) -> Result<()> {
        let Some(t) = &self.subtitles else { return Ok(()) };
        let version = if cfg.flags.round_durations { 2 } else { 3 };
        let mut s = format!("#EXTM3U\n#EXT-X-VERSION:{version}\n");
        if let Some(c) = cfg.allow_cache {
            s.push_str(&format!("#EXT-X-ALLOW-CACHE:{}\n", if c { "YES" } else { "NO" }));
        }
        s.push_str(&format!("#EXT-X-TARGETDURATION:{target}\n#EXT-X-MEDIA-SEQUENCE:{sequence}\n"));
        match cfg.pl_type {
            PlaylistType::Event => s.push_str("#EXT-X-PLAYLIST-TYPE:EVENT\n"),
            PlaylistType::Vod => s.push_str("#EXT-X-PLAYLIST-TYPE:VOD\n"),
            PlaylistType::None => {}
        }
        for en in &self.segments {
            if en.discont {
                s.push_str("#EXT-X-DISCONTINUITY\n");
            }
            if cfg.flags.round_durations {
                s.push_str(&format!("#EXTINF:{},\n", en.duration.round_ties_even() as i64));
            } else {
                s.push_str(&format!("#EXTINF:{:.6},\n", en.duration));
            }
            s.push_str(&format!("{}{}\n", cfg.base_url, basename(&en.vtt)));
        }
        if last && !cfg.flags.omit_endlist {
            s.push_str("#EXT-X-ENDLIST\n");
        }
        let at = Progress { segment: self.sequence, parts: 0, target, ended: last, hint: None };
        cfg.place.store_playlist(&t.playlist, &s, at)
    }

    /// `append_list`: continue the playlist of an earlier run.
    fn load_existing(&mut self) {
        let Ok(text) = std::fs::read_to_string(&self.playlist) else { return };
        let parsed = parse_playlist(&text);
        if parsed.segments.is_empty() {
            return;
        }
        self.sequence = parsed.sequence;
        let dir = dirname(&self.playlist).to_string();
        for (uri, duration, discont) in parsed.segments {
            let name = basename(&uri).to_string();
            let path = if uri.contains("://") { String::new() } else { format!("{dir}{name}") };
            self.segments.push_back(Seg {
                filename: name,
                path,
                duration,
                discont,
                pos: 0,
                size: 0,
                key_uri: String::new(),
                iv: String::new(),
                vtt: String::new(),
                parts: Vec::new(),
            });
            self.sequence += 1;
        }
        self.discontinuity = true;
    }

    fn write_packet(&mut self, cfg: &Config, local: usize, pkt: &Packet) -> Result<bool> {
        let tb = self.tbs[local];
        let media = self.stream_media(local);
        if media == MediaType::Subtitle {
            #[cfg(feature = "formats")]
            if let Some(t) = &mut self.subtitles {
                if let Some(c) = fffmpeg_formats::webvtt::cue(t.codec, pkt, t.count)? {
                    t.count += 1;
                    t.cues.push(c);
                }
            }
            return Ok(false);
        }
        let pts = pkt.pts.map(|t| rescale(t, pkt.time_base, tb));
        let dur = rescale(pkt.duration, pkt.time_base, tb);
        let to_secs = |v: i64| v as f64 * tb.num as f64 / tb.den as f64;

        let mut end_us = self.recording_time.saturating_mul(self.number);
        if self.sequence - self.nb_entries() > cfg.start_sequence && cfg.init_time > 0 {
            let init_list_dur = cfg.init_time * self.nb_entries();
            let after = (self.sequence - cfg.start_sequence - self.nb_entries()) * cfg.time;
            self.recording_time = cfg.time;
            end_us = init_list_dur + after;
        }
        if self.start_pts.is_none() {
            if let Some(p) = pts {
                self.start_pts = Some(p);
                self.start_pts_from_audio = media == MediaType::Audio;
            }
        }
        if self.start_pts_from_audio && media == MediaType::Video {
            if let (Some(p), Some(start)) = (pts, self.start_pts) {
                // compared in the video stream's own time base, like ffmpeg does
                if start > p {
                    self.start_pts = Some(p);
                    self.start_pts_from_audio = false;
                }
            }
        }
        let (mut can_split, mut is_ref) = (true, true);
        if self.has_video {
            can_split = media == MediaType::Video && (pkt.key || cfg.flags.split_by_time);
            is_ref = media == MediaType::Video && local == self.ref_stream;
        }
        let Some(p) = pts else {
            self.packets_written += 1;
            self.feed(local, pkt)?;
            return Ok(false);
        };
        let first_ref = is_ref && self.end_pts.is_none();
        if first_ref {
            self.end_pts = Some(p);
        }
        can_split = can_split && self.end_pts.is_some_and(|e| p - e > 0);
        let mut cut = false;
        if self.packets_written > 0 && can_split {
            let rel = p - self.start_pts.unwrap_or(p);
            if (rel as i128 * tb.num as i128 * 1_000_000) >= (end_us as i128 * tb.den as i128) {
                // a finished segment lasts from its first reference packet to this one
                let duration = if is_ref { to_secs(p - self.end_pts.unwrap_or(p)) } else { self.duration };
                self.finish_segment(cfg, duration, Some((to_secs(p) * 1000.0).round() as i64))?;
                self.end_pts = Some(p);
                self.duration = 0.0;
                self.start_segment(cfg)?;
                self.write_playlist(cfg, false)?;
                cut = true;
            }
        }
        if is_ref {
            // the last segment has no packet after it: the durations of its packets add up
            if self.new_start {
                self.new_start = false;
                self.duration = 0.0;
                self.dpp = to_secs(dur);
            } else if dur != 0 {
                self.duration += to_secs(dur);
            } else {
                self.duration = to_secs(p - self.end_pts.unwrap_or(p));
            }
        }
        if is_ref && cfg.part_time > 0 {
            let at = pkt.dts.map_or(p, |t| rescale(t, pkt.time_base, tb));
            let is_full = |from: i64| rescale(at + dur - from, tb, Rational::MICROS) > cfg.part_time;
            if self.part.is_some_and(|(from, _)| is_full(from)) {
                self.end_part(cfg, at)?;
                self.write_playlist(cfg, false)?;
            }
            let independent = pkt.key || media == MediaType::Audio;
            self.part.get_or_insert((at, independent));
            self.last_end = at + dur;
        }
        self.packets_written += 1;
        self.feed(local, pkt)?;
        Ok(cut)
    }

    fn stream_media(&self, local: usize) -> MediaType {
        self.media[local]
    }

    fn feed(&mut self, local: usize, pkt: &Packet) -> Result<()> {
        let relabel;
        let pkt = if pkt.stream_index == local {
            pkt
        } else {
            let mut p = pkt.clone();
            p.stream_index = local;
            relabel = p;
            &relabel
        };
        match self.inner.as_mut() {
            #[cfg(feature = "mpegts")]
            Some(Inner::Ts(w)) => {
                let out = self.out.as_mut().ok_or_else(|| Error::arg("hls: no open segment"))?;
                w.write_packet(pkt, out)
            }
            Some(Inner::Fmp4(w)) => w.write_packet(pkt),
            None => Err(Error::arg("hls: write_packet before write_header")),
        }
    }
}

impl HlsMuxer {
    fn write_ready(&mut self, ready: Vec<Packet>) -> Result<()> {
        for p in ready {
            let Some((vi, local)) = self.map.get(p.stream_index).copied().flatten() else { continue };
            let cut = self.variants[vi].write_packet(&self.cfg, local, &p)?;
            let rate = self.cfg.publish_rate;
            if cut && (!self.master_written || rate > 0 && (self.variants[vi].number - 1) % rate == 0) {
                self.write_master(false)?;
            }
        }
        Ok(())
    }

    fn master_path(&self) -> Option<String> {
        let name = self.cfg.master_pl_name.as_ref()?;
        let dir = dirname(&self.cfg.url);
        let dir =
            if basename(dir.trim_end_matches('/')).contains("%v") { dirname(dir.trim_end_matches('/')) } else { dir };
        Some(format!("{dir}{name}"))
    }

    fn write_master(&mut self, last: bool) -> Result<()> {
        let Some(path) = self.master_path() else { return Ok(()) };
        let dir = dirname(&path).to_string();
        let rel = |p: &str| p.strip_prefix(dir.as_str()).unwrap_or(p).to_string();
        let version = self.variants.iter().map(|v| v.version(&self.cfg)).max().unwrap_or(3);
        let rates = |v: &Variant| -> (f64, f64) {
            if last && v.total_duration > 0.0 {
                (v.max_bitrate, 8.0 * v.total_size as f64 / v.total_duration)
            } else {
                let b = v.nominal_bitrate as f64;
                (b + (v.nominal_bitrate / 10) as f64, 0.0)
            }
        };
        let mut s = String::from("#EXTM3U\n");
        s.push_str(&format!("#EXT-X-VERSION:{version}\n"));
        let is_rendition = |v: &Variant| !v.has_video && v.agroup.is_some();
        for (i, v) in self.variants.iter().enumerate().filter(|(_, v)| is_rendition(v)) {
            let default = if self.has_default_key { v.is_default } else { true };
            s.push_str(&format!(
                "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"group_{}\",NAME=\"audio_{i}\",DEFAULT={},",
                v.agroup.as_deref().unwrap_or(""),
                if default { "YES" } else { "NO" }
            ));
            if let Some(l) = &v.language {
                s.push_str(&format!("LANGUAGE=\"{l}\","));
            }
            if v.channels > 0 {
                s.push_str(&format!("CHANNELS=\"{}\",", v.channels));
            }
            s.push_str(&format!("URI=\"{}\"\n", rel(&v.playlist)));
        }
        for (i, v) in self.variants.iter().enumerate() {
            let Some(t) = v.subtitles.as_ref().filter(|t| t.group.is_some()) else { continue };
            let default = if self.has_default_key { v.is_default } else { true };
            s.push_str(&format!(
                "#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"{}\",NAME=\"subtitle_{i}\",DEFAULT={},",
                t.group.as_deref().unwrap_or(""),
                if default { "YES" } else { "NO" }
            ));
            if let Some(l) = &v.language {
                s.push_str(&format!("LANGUAGE=\"{l}\","));
            }
            s.push_str(&format!("URI=\"{}\"\n", rel(&t.playlist)));
        }
        for c in &self.cfg.captions {
            s.push_str(&format!(
                "#EXT-X-MEDIA:TYPE=CLOSED-CAPTIONS,GROUP-ID=\"{}\",NAME=\"{}\"",
                c.group, c.instream_id
            ));
            if let Some(l) = &c.language {
                s.push_str(&format!(",LANGUAGE=\"{l}\""));
            }
            s.push_str(&format!(",INSTREAM-ID=\"{}\"\n", c.instream_id));
        }
        for v in self.variants.iter().filter(|v| !is_rendition(v)) {
            // (the audio group adds its codec, not its bit rate)
            let (bandwidth, average) = rates(v);
            let mut codecs = v.codecs.clone();
            if let Some(group) = &v.agroup {
                let mut best: Option<(f64, f64, &Variant)> = None;
                for a in self.variants.iter().filter(|a| is_rendition(a) && a.agroup.as_ref() == Some(group)) {
                    let (b, avg) = rates(a);
                    if best.as_ref().is_none_or(|x| b > x.0) {
                        best = Some((b, avg, a));
                    }
                }
                if let Some((_, _, a)) = best {
                    codecs = match (codecs, &a.codecs) {
                        (Some(c), Some(ac)) if !c.split(',').any(|x| x == ac) => Some(format!("{c},{ac}")),
                        (Some(c), Some(_)) => Some(c),
                        _ => None,
                    };
                }
            }
            s.push_str(&format!("#EXT-X-STREAM-INF:BANDWIDTH={}", bandwidth as i64));
            if average as i64 > 0 {
                s.push_str(&format!(",AVERAGE-BANDWIDTH={}", average as i64));
            }
            if let Some((w, h)) = v.video_params {
                s.push_str(&format!(",RESOLUTION={w}x{h}"));
            }
            if let Some(c) = codecs.filter(|c| !c.is_empty()) {
                s.push_str(&format!(",CODECS=\"{c}\""));
            }
            if let Some(g) = &v.agroup {
                s.push_str(&format!(",AUDIO=\"group_{g}\""));
            }
            if let Some(g) = &v.captions {
                s.push_str(&format!(",CLOSED-CAPTIONS=\"{g}\""));
            }
            if let Some(g) = v.subtitles.as_ref().and_then(|t| t.group.as_ref()) {
                s.push_str(&format!(",SUBTITLES=\"{g}\""));
            }
            s.push_str(&format!("\n{}\n\n", rel(&v.playlist)));
        }
        self.cfg.place.store(&path, s.as_bytes(), true)?;
        self.master_written = true;
        Ok(())
    }
}

impl Muxer for HlsMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let cfg = &self.cfg;
        let defs = match &cfg.var_stream_map {
            Some(m) => parse_var_stream_map(m)?,
            None => vec![VarDef { streams: Vec::new(), ..Default::default() }],
        };
        let n = defs.len();
        self.has_default_key = defs.iter().any(|d| d.default.is_some());
        self.map = vec![None; streams.len()];
        let ext = if cfg.fmp4 { ".m4s" } else { ".ts" };
        let now = clock::now();
        let mut variants = Vec::with_capacity(n);
        for (vi, def) in defs.iter().enumerate() {
            let tag = def.name.clone().unwrap_or_else(|| vi.to_string());
            let mut idx: Vec<usize> = if cfg.var_stream_map.is_none() {
                (0..streams.len()).collect()
            } else {
                let mut v = Vec::new();
                for (media, nth) in &def.streams {
                    let found = streams.iter().filter(|s| s.media_type() == *media).nth(*nth).ok_or_else(|| {
                        Error::arg(format!(
                            "hls: Unable to map stream at {}:{nth} of var_stream_map",
                            match media {
                                MediaType::Video => "v",
                                MediaType::Audio => "a",
                                _ => "s",
                            }
                        ))
                    })?;
                    if self.map[found.index].is_some() {
                        return Err(Error::arg(format!(
                            "hls: stream #{} is used by more than one variant of var_stream_map",
                            found.index
                        )));
                    }
                    v.push(found.index);
                }
                v
            };
            // (what goes into the segments comes first)
            idx.sort_by_key(|&i| streams[i].media_type() == MediaType::Subtitle);
            let texts: Vec<&Stream> =
                idx.iter().map(|&i| &streams[i]).filter(|s| s.media_type() == MediaType::Subtitle).collect();
            if texts.len() > 1 {
                return Err(Error::unsupported("hls: more than one subtitle stream beside a variant is not supported"));
            }
            if texts.len() == idx.len() {
                return Err(Error::arg("hls: subtitles need a stream of pictures or sound beside them"));
            }
            if let Some(g) = def.ccgroup.as_ref().filter(|g| !cfg.captions.iter().any(|c| &c.group == *g)) {
                return Err(Error::arg(format!("hls: the ccgroup '{g}' is not in cc_stream_map")));
            }
            if !texts.is_empty() && !cfg!(feature = "formats") {
                return Err(Error::unsupported("hls: subtitles need the 'formats' feature of this build"));
            }
            for (local, &si) in idx.iter().enumerate() {
                self.map[si] = Some((vi, local));
            }
            let (playlist, pl_has_v) = expand_variant(&cfg.url, &tag);
            if n > 1 && !pl_has_v {
                return Err(Error::arg(format!(
                    "hls: More than 1 variant streams are present, %v is expected either in the filename or in the sub-directory name of file {}",
                    cfg.url
                )));
            }
            if pl_has_v {
                mkdir_for(&playlist)?;
            }
            let stem = match playlist.rfind('.') {
                Some(i) if i > playlist.rfind('/').map_or(0, |s| s + 1) => &playlist[..i],
                _ => playlist.as_str(),
            };
            let seg_pattern = match &cfg.segment_filename {
                Some(p) => {
                    let (name, has_v) = expand_variant(p, &tag);
                    if n > 1 && !has_v {
                        return Err(Error::arg(format!(
                            "hls: More than 1 variant streams are present, %v is expected either in the filename or in the sub-directory name of file {p}"
                        )));
                    }
                    if has_v {
                        mkdir_for(&name)?;
                    }
                    name
                }
                None if cfg.flags.single_file => format!("{}{ext}", stem.replace('%', "%%")),
                None if cfg.strftime => format!("{}-%Y%m%d%H%M%S{ext}", stem.replace('%', "%%")),
                None => format!("{}%d{ext}", stem.replace('%', "%%")),
            };
            // the template of a plain name is checked up front, like ffmpeg does
            if !cfg.strftime && !cfg.flags.single_file {
                sequence_name(&seg_pattern, 0, false)?;
            }
            let (mut init_name, init_has_v) = expand_variant(&cfg.init_filename, &tag);
            if n > 1 && !init_has_v {
                init_name = match init_name.rfind('.') {
                    Some(i) => format!("{}_{vi}{}", &init_name[..i], &init_name[i..]),
                    None => format!("{init_name}_{vi}"),
                };
            }
            let init_path = format!("{}{init_name}", dirname(&playlist));
            let video = idx.iter().map(|&i| &streams[i]).find(|s| s.media_type() == MediaType::Video);
            let audio = idx.iter().map(|&i| &streams[i]).find(|s| s.media_type() == MediaType::Audio);
            let inner_name = if cfg.fmp4 { "mp4" } else { "mpegts" };
            let mut codecs: Option<Vec<String>> = Some(Vec::new());
            for &i in idx.iter().filter(|&&i| streams[i].media_type() != MediaType::Subtitle) {
                match (codec_string(&streams[i]), codecs.as_mut()) {
                    (Some(c), Some(list)) => {
                        if !list.contains(&c) {
                            list.push(c);
                        }
                    }
                    _ => codecs = None,
                }
            }
            let subtitles = match texts.first() {
                None => None,
                Some(t)
                    if !matches!(
                        t.params.codec_id,
                        CodecId::WebVtt | CodecId::Subrip | CodecId::Ass | CodecId::MovText | CodecId::Text
                    ) =>
                {
                    return Err(Error::arg(format!(
                        "hls: subtitles of the codec '{}' cannot become WebVTT",
                        t.params.codec_id
                    )));
                }
                Some(t) => {
                    let (path, has_v) = match &cfg.subtitle_path {
                        Some(p) => expand_variant(p, &tag),
                        None => (format!("{stem}_vtt.m3u8"), true),
                    };
                    if n > 1 && !has_v {
                        return Err(Error::arg(format!(
                            "hls: More than 1 variant streams are present, %v is expected either in the filename or in the sub-directory name of file {path}"
                        )));
                    }
                    let pattern = format!("{}%d.vtt", stem.replace('%', "%%"));
                    let group = def.sgroup.clone();
                    Some(Subtitles {
                        playlist: path,
                        pattern,
                        group,
                        codec: t.params.codec_id,
                        cues: Vec::new(),
                        count: 0,
                    })
                }
            };
            let mut v = Variant {
                file_number: 0,
                key: cfg.key.clone(),
                captions: def.ccgroup.clone(),
                subtitles,
                parts: Vec::new(),
                data: Vec::new(),
                part: None,
                part_target: 0.0,
                last_end: 0,
                playlist,
                seg_pattern,
                init_path,
                init_uri: init_name,
                agroup: def.agroup.clone(),
                language: def.language.clone(),
                is_default: def.default.unwrap_or(false),
                has_video: video.is_some(),
                ref_stream: idx.iter().position(|&i| streams[i].media_type() == MediaType::Video).unwrap_or(0),
                tbs: idx.iter().map(|&i| muxer_time_base(inner_name, &streams[i])).collect(),
                media: idx.iter().map(|&i| streams[i].media_type()).collect(),
                inner: None,
                out: None,
                cur_path: String::new(),
                cur_tmp: None,
                init_size: 0,
                init_written: false,
                segments: VecDeque::new(),
                old_segments: Vec::new(),
                sequence: cfg.start_sequence,
                number: 0,
                recording_time: if cfg.init_time > 0 && cfg.list_size > 0 { cfg.init_time } else { cfg.time },
                start_pts: None,
                start_pts_from_audio: false,
                end_pts: None,
                new_start: true,
                duration: 0.0,
                dpp: 0.0,
                packets_written: 0,
                start_pos: 0,
                discontinuity: false,
                initial_prog_date_time: now.unix as f64 + now.micros as f64 / 1e6,
                total_size: 0,
                total_duration: 0.0,
                max_bitrate: 0.0,
                iv: String::new(),
                video_params: video.map(|s| (s.params.width, s.params.height)),
                codecs: codecs.map(|c| c.join(",")),
                channels: audio.map_or(0, |s| s.params.channels),
                nominal_bitrate: idx.iter().map(|&i| streams[i].params.bit_rate).sum(),
                streams: idx,
            };
            v.open_inner(cfg, streams, metadata)?;
            if cfg.flags.append_list {
                v.load_existing();
            }
            v.start_segment(cfg)?;
            variants.push(v);
        }
        self.variants = variants;
        let tbs: Vec<Rational> = (0..streams.len())
            .map(|i| match self.map.get(i).copied().flatten() {
                Some((vi, local)) => self.variants[vi].tbs[local],
                None => streams[i].time_base,
            })
            .collect();
        let mut shift = NegShift::new(&tbs, false, true);
        for i in 0..streams.len() {
            if self.map.get(i).copied().flatten().is_none() || streams[i].media_type() == MediaType::Subtitle {
                shift.ignore(i);
            }
        }
        self.shift = Some(shift);
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let Some((vi, local)) = self.map.get(packet.stream_index).copied().flatten() else {
            return if self.variants.is_empty() {
                Err(Error::arg("hls: write_packet before write_header"))
            } else {
                Ok(())
            };
        };
        let p = packet_in(packet, self.variants[vi].tbs[local]);
        let ready = self.shift.as_mut().map(|s| s.push(p)).unwrap_or_default();
        self.write_ready(ready)
    }

    fn write_trailer(&mut self) -> Result<()> {
        if self.variants.is_empty() {
            return Err(Error::arg("hls: write_trailer before write_header"));
        }
        let ready = self.shift.as_mut().map(|s| s.flush()).unwrap_or_default();
        self.write_ready(ready)?;
        let cfg = &self.cfg;
        for v in &mut self.variants {
            if v.packets_written > 0 {
                let duration = v.duration + v.dpp;
                v.finish_segment(cfg, duration, None)?;
            } else if !cfg.fmp4 && !cfg.flags.single_file && !is_url(&v.cur_path) {
                // nothing was ever written: do not leave an empty segment behind
                v.out = None;
                let _ = std::fs::remove_file(v.cur_tmp.take().unwrap_or_else(|| v.cur_path.clone()));
            }
            v.out = None;
            v.write_playlist(cfg, true)?;
        }
        self.write_master(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn var_stream_map() {
        let d = parse_var_stream_map("v:0,a:0 v:1,a:1").unwrap();
        assert_eq!(d.len(), 2);
        assert_eq!(d[1].streams, vec![(MediaType::Video, 1), (MediaType::Audio, 1)]);
        let d = parse_var_stream_map("a:0,agroup:aud,name:en,language:eng,default:yes v:0,agroup:aud").unwrap();
        assert_eq!(d[0].agroup.as_deref(), Some("aud"));
        assert_eq!(d[0].name.as_deref(), Some("en"));
        assert_eq!(d[0].language.as_deref(), Some("eng"));
        assert_eq!(d[0].default, Some(true));
        assert!(parse_var_stream_map("x:0").is_err());
        assert!(parse_var_stream_map("v").is_err());
        assert!(parse_var_stream_map("agroup:a").is_err());
        assert_eq!(parse_var_stream_map("v:0,s:0,sgroup:x").unwrap()[0].sgroup.as_deref(), Some("x"));
        let c = parse_cc_stream_map("ccgroup:cc,instreamid:CC1,language:en ccgroup:cc,instreamid:SERVICE3").unwrap();
        assert_eq!((c.len(), c[0].language.as_deref(), c[1].instream_id.as_str()), (2, Some("en"), "SERVICE3"));
        for bad in ["ccgroup:cc", "ccgroup:cc,instreamid:CC5", "instreamid:CC1", "ccgroup"] {
            assert!(parse_cc_stream_map(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn names() {
        assert_eq!(expand_variant("v%v/seg%d.ts", "1"), ("v1/seg%d.ts".to_string(), true));
        assert_eq!(expand_variant("seg%d.ts", "1"), ("seg%d.ts".to_string(), false));
        assert_eq!(second_level("s_%04d_%08s_%013t.ts", 'd', 3), "s_0003_%08s_%013t.ts");
        assert_eq!(second_level("s_0003_%08s_%013t.ts", 's', 172020), "s_0003_00172020_%013t.ts");
        assert!(sequence_name("nopattern.ts", 0, false).is_err());
        assert_eq!(sequence_name("a%03d.ts", 7, false).unwrap(), "a007.ts");
    }

    #[test]
    fn playlist_parsing() {
        let p = parse_playlist(
            "#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:4\n#EXTINF:2.000000,\na4.ts\n#EXT-X-DISCONTINUITY\n#EXTINF:1.5,\r\nb/a5.ts\n#EXT-X-ENDLIST\n",
        );
        assert_eq!(p.sequence, 4);
        assert_eq!(p.segments, vec![("a4.ts".to_string(), 2.0, false), ("b/a5.ts".to_string(), 1.5, true)]);
    }

    fn packet(stream: usize, i: i64, key: bool) -> Packet {
        let time_base = Rational::new(1, 25);
        let mut data = vec![0, 0, 0, 1, if key { 0x65 } else { 0x41 }];
        data.resize(500, 7);
        Packet {
            data,
            pts: Some(i),
            dts: Some(i),
            duration: 1,
            key,
            time_base,
            stream_index: stream,
            ..Default::default()
        }
    }

    fn pictures() -> Stream {
        let mut p = fffmpeg_core::CodecParameters::new(CodecId::H264);
        (p.width, p.height) = (64, 64);
        p.extradata = vec![
            1, 0x42, 0xc0, 0x1e, 0xff, 0xe1, 0, 9, 0x67, 0x42, 0xc0, 0x1e, 0xda, 0x04, 0x21, 0x6c, 0x04, 1, 0, 4, 0x68,
            0xce, 0x3c, 0x80,
        ];
        Stream::new(0, p, Rational::new(1, 25))
    }

    /// Six seconds of pictures, a key picture each second, with these options; the directory.
    fn written(name: &str, options: &[(&str, &str)], subtitles: bool) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fffmpeg-hls-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut o = Options::new();
        options.iter().for_each(|(k, v)| o.set(*k, *v));
        let mut m = create(Output::null(dir.join("o.m3u8").to_str().unwrap()), &o).unwrap();
        let mut all = vec![pictures()];
        if subtitles {
            let p = fffmpeg_core::CodecParameters::new(CodecId::WebVtt);
            all.push(Stream::new(1, p, Rational::new(1, 1000)));
        }
        m.write_header(&all, &Metadata::new()).unwrap();
        for i in 0..150 {
            if subtitles && i % 25 == 20 {
                let time_base = Rational::new(1, 1000);
                let (pts, data) = (Some(i * 40), format!("At {i}").into_bytes());
                let p = Packet { data, pts, dts: pts, duration: 400, stream_index: 1, time_base, ..Default::default() };
                m.write_packet(&p).unwrap();
            }
            m.write_packet(&packet(0, i, i % 25 == 0)).unwrap();
        }
        m.write_trailer().unwrap();
        dir
    }

    #[test]
    fn segments_come_in_parts() {
        let o = [("hls_segment_type", "fmp4"), ("hls_time", "1"), ("hls_part_time", "0.2"), ("hls_list_size", "0")];
        let dir = written("parts", &o, false);
        let text = std::fs::read_to_string(dir.join("o.m3u8")).unwrap();
        assert!(text.contains("#EXT-X-SERVER-CONTROL:PART-HOLD-BACK=1.60000\n#EXT-X-PART-INF:PART-TARGET=0.20000\n"));
        // (those of the last three segments)
        assert_eq!(text.matches("#EXT-X-PART:DURATION=0.20000,").count(), 15, "{text}");
        assert_eq!(text.matches("INDEPENDENT=YES").count(), 3);
        let mut whole = STYP.to_vec();
        (0..5).for_each(|k| whole.extend(std::fs::read(dir.join(format!("o5.part{k}.m4s"))).unwrap()));
        assert_eq!(whole, std::fs::read(dir.join("o5.m4s")).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
        for bad in [("hls_segment_type", "mpegts"), ("hls_part_time", "0.6"), ("hls_flags", "single_file")] {
            let mut p = Options::new();
            o.iter().chain([&bad]).for_each(|(k, v)| p.set(*k, *v));
            assert!(create(Output::null("x.m3u8"), &p).is_err(), "{bad:?}");
        }
    }

    /// `-hls_serve`: a player that asks for the next part gets the playlist when that is there.
    #[cfg(feature = "network")]
    #[test]
    fn served_while_it_is_made() {
        use std::io::{Read, Write};
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let get = move |what: &str| {
            let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
            write!(c, "GET /{what} HTTP/1.0\r\n\r\n").unwrap();
            let mut b = Vec::new();
            c.read_to_end(&mut b).unwrap();
            b
        };
        let dir = std::env::temp_dir().join(format!("fffmpeg-hls-serve-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut o = Options::new();
        let address = format!("127.0.0.1:{port}");
        for (k, v) in
            [("hls_segment_type", "fmp4"), ("hls_time", "1"), ("hls_part_time", "0.2"), ("hls_serve", &address)]
        {
            o.set(k, v);
        }
        let mut m = create(Output::null(dir.join("o.m3u8").to_str().unwrap()), &o).unwrap();
        m.write_header(&[pictures()], &Metadata::new()).unwrap();
        // (a part is complete when the first picture of the next one comes)
        (0..36).for_each(|i| m.write_packet(&packet(0, i, i % 25 == 0)).unwrap());
        let text = String::from_utf8(get("o.m3u8?_HLS_msn=1&_HLS_part=1")).unwrap();
        assert!(text.contains("CAN-BLOCK-RELOAD=YES,PART-HOLD-BACK=0.60000\n"), "{text}");
        assert!(text.ends_with("#EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"o1.part2.m4s\"\n"), "{text}");
        let list = std::thread::spawn(move || get("o.m3u8?_HLS_msn=1&_HLS_part=2"));
        let part = std::thread::spawn(move || get("o1.part2.m4s"));
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!list.is_finished() && !part.is_finished());
        (36..42).for_each(|i| m.write_packet(&packet(0, i, false)).unwrap());
        assert!(String::from_utf8(list.join().unwrap()).unwrap().contains("o1.part2.m4s\"\n"));
        assert!(part.join().unwrap().ends_with(&std::fs::read(dir.join("o1.part2.m4s")).unwrap()));
        m.write_trailer().unwrap();
        assert!(get("o.m3u8?_HLS_msn=9").ends_with(b"#EXT-X-ENDLIST\n"));
        assert!(get("o1.m4s").ends_with(&std::fs::read(dir.join("o1.m4s")).unwrap()));
        drop(m);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `-hls_serve` with `-hls_enc`: the key that the playlist names is there, too, and what lay there before is not.
    #[cfg(all(feature = "network", feature = "mpegts"))]
    #[test]
    fn key_is_served() {
        use std::io::{Read, Write};
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let dir = std::env::temp_dir().join(format!("fffmpeg-hls-serve-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("older.ts"), "older").unwrap();
        let mut o = Options::new();
        for (k, v) in [("hls_enc", "1"), ("hls_enc_key", "0123456789abcdef"), ("hls_serve", &format!(":{port}"))] {
            o.set(k, v);
        }
        let m = create(Output::null(dir.join("o.m3u8").to_str().unwrap()), &o).unwrap();
        let get = |what: &str| {
            let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
            write!(c, "GET /{what} HTTP/1.0\r\n\r\n").unwrap();
            let mut b = Vec::new();
            c.read_to_end(&mut b).unwrap();
            b
        };
        assert!(get("o.m3u8.key").ends_with(b"\r\n\r\n0123456789abcdef"));
        assert!(get("older.ts").starts_with(b"HTTP/1.1 404"));
        drop(m);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(all(feature = "mpegts", feature = "formats"))]
    #[test]
    fn subtitles_beside_the_segments() {
        let dir = written("text", &[("hls_time", "2"), ("hls_list_size", "0")], true);
        let read = |n: &str| std::fs::read_to_string(dir.join(n)).unwrap();
        assert_eq!(read("o_vtt.m3u8"), read("o.m3u8").replace(".ts", ".vtt"));
        // 0.8 s to 1.2 s, and 1.8 s to 2.2 s, which is in both
        let first = "WEBVTT\nX-TIMESTAMP-MAP=MPEGTS:126000,LOCAL:00:00:00.000\n\n00:00.800 --> 00:01.200\nAt 20\n\n\
                     00:01.800 --> 00:02.200\nAt 45\n";
        assert_eq!(read("o0.vtt"), first);
        assert!(
            read("o1.vtt").contains("At 45") && read("o1.vtt").contains("At 95") && !read("o1.vtt").contains("At 20")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(feature = "mpegts")]
    #[test]
    fn segments_share_files() {
        let o = [
            ("hls_time", "1"),
            ("hls_segment_size", "30000"),
            ("hls_list_size", "2"),
            ("hls_flags", "delete_segments"),
        ];
        let dir = written("size", &o, false);
        let text = std::fs::read_to_string(dir.join("o.m3u8")).unwrap();
        assert!(text.contains("#EXT-X-VERSION:4\n") && text.contains("#EXT-X-MEDIA-SEQUENCE:4\n"), "{text}");
        // each piece lies in its file
        let lines: Vec<&str> = text.lines().collect();
        let mut pieces = 0;
        for w in lines.windows(2) {
            let Some(r) = w[0].strip_prefix("#EXT-X-BYTERANGE:") else { continue };
            let (n, at) = r.split_once('@').unwrap();
            let data = std::fs::read(dir.join(w[1])).unwrap();
            let (n, at): (usize, usize) = (n.parse().unwrap(), at.parse().unwrap());
            assert!(n % 188 == 0 && data[at] == 0x47 && at + n <= data.len(), "{text}");
            pieces += 1;
        }
        assert_eq!(pieces, 2);
        assert!(!dir.join("o0.ts").exists(), "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn keys() {
        assert_eq!(hex16("0123456789abcdef0123456789ABCDEF").map(|k| k[0]), Some(0x01));
        assert_eq!(hex16("0x00000000000000000000000000000010").map(|k| k[15]), Some(0x10));
        assert!(hex16("abc").is_none());
    }
}
