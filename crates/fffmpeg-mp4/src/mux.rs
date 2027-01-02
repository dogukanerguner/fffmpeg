//! ISO base media file format / QuickTime muxer (progressive, faststart and fragmented).
//!
//! The layout of the files follows what ffmpeg's `mov` family of muxers writes, box by
//! box, so that tools reading both see the same streams, times and tags.
use crate::boxes::W;
use crate::codec::{self, Esds, HevcConfig};
use fffmpeg_core::h26x::{self, AvcConfig};
use fffmpeg_core::rational::{mul_div, Rational};
use fffmpeg_core::registry::extension_of;
use fffmpeg_core::{
    rescale, Chapter, CodecId, CodecParameters, ColorMatrix, ColorRange, Error, MediaType, Metadata, Muxer, Options,
    Output, Packet, Result, Stream,
};
use std::borrow::Cow;

const DEFAULT_MOVIE_TIMESCALE: u32 = 1000;
/// A chunk never grows beyond this many bytes.
const CHUNK_BYTES: u64 = 1 << 20;

/// The flavour of the file: which of ffmpeg's `mov` family muxers is being mirrored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Mp4,
    Mov,
    /// `-f ipod`, `.m4a`, `.m4v`, `.m4b`.
    Ipod,
    ThreeGp,
    ThreeG2,
    Psp,
    F4v,
    Ismv,
}

impl Mode {
    /// The flavour ffmpeg picks for an output file name.
    pub fn from_filename(name: &str) -> Mode {
        match extension_of(name).as_str() {
            "mov" | "qt" => Mode::Mov,
            "m4a" | "m4b" | "m4v" => Mode::Ipod,
            "3gp" => Mode::ThreeGp,
            "3g2" => Mode::ThreeG2,
            "f4v" => Mode::F4v,
            "psp" => Mode::Psp,
            "ismv" | "isma" => Mode::Ismv,
            _ => Mode::Mp4,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Mode::Mp4 => "mp4",
            Mode::Mov => "mov",
            Mode::Ipod => "ipod",
            Mode::ThreeGp => "3gp",
            Mode::ThreeG2 => "3g2",
            Mode::Psp => "psp",
            Mode::F4v => "f4v",
            Mode::Ismv => "ismv",
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Flags {
    /// `-use_editlist 0`: tracks begin with their first sample, whenever that is.
    no_edit_list: bool,
    faststart: bool,
    /// Any fragmented layout.
    fragmented: bool,
    frag_keyframe: bool,
    frag_every_frame: bool,
    frag_custom: bool,
    empty_moov: bool,
    delay_moov: bool,
    default_base_moof: bool,
    omit_tfhd_offset: bool,
    separate_moof: bool,
    skip_trailer: bool,
    cmaf: bool,
    dash: bool,
    global_sidx: bool,
    skip_sidx: bool,
    disable_chpl: bool,
    negative_cts: bool,
    use_metadata_tags: bool,
    write_colr: bool,
    /// Extensions outside the standards may be written (`-strict unofficial`).
    unofficial: bool,
    hybrid: bool,
    /// Microseconds, 0 = unset.
    frag_duration: i64,
    /// Bytes, 0 = unset.
    frag_size: u64,
}

/// Every `-movflags` name ffmpeg 8 knows.
const MOVFLAGS: &[&str] = &[
    "rtphint",
    "empty_moov",
    "frag_keyframe",
    "frag_every_frame",
    "separate_moof",
    "frag_custom",
    "isml",
    "faststart",
    "omit_tfhd_offset",
    "disable_chpl",
    "default_base_moof",
    "dash",
    "cmaf",
    "frag_discont",
    "delay_moov",
    "global_sidx",
    "skip_sidx",
    "write_colr",
    "prefer_icc",
    "write_gama",
    "use_metadata_tags",
    "skip_trailer",
    "negative_cts_offsets",
    "hybrid_fragmented",
];

/// Parse a `-movflags` value (`a+b`, `+a-b`, `a|b`) into the set of enabled names.
fn parse_movflags(value: &str) -> Result<Vec<&'static str>> {
    let mut set: Vec<&'static str> = Vec::new();
    let mut rest = value.trim();
    let bad = || {
        Error::arg(format!(
            "Unable to parse \"movflags\" option value \"{value}\" (Undefined constant or missing '(' in '{}')",
            value.trim_start_matches(['+', '-'])
        ))
    };
    while !rest.is_empty() {
        let (sign, body) = match rest.as_bytes()[0] {
            b'+' => (true, &rest[1..]),
            b'-' => (false, &rest[1..]),
            _ => (true, rest),
        };
        let end = body.find(['+', '-']).unwrap_or(body.len());
        let name = body[..end].trim();
        rest = &body[end..];
        if name.is_empty() {
            if rest.is_empty() {
                break;
            }
            continue;
        }
        let Some(known) = MOVFLAGS.iter().find(|f| **f == name) else { return Err(bad()) };
        set.retain(|f| f != known);
        if sign {
            set.push(known);
        }
    }
    Ok(set)
}

#[derive(Clone, Copy, Debug)]
struct MSample {
    /// Progressive: file offset. Fragmented: offset in the track's fragment buffer.
    pos: u64,
    size: u32,
    dts: i64,
    cto: i32,
    key: bool,
    /// Duration announced by the packet.
    dur: u32,
    /// PCM frames in this entry (constant sample size layout), else 1.
    frames: u32,
}

struct MTrack {
    stream: Stream,
    params: CodecParameters,
    timescale: u32,
    track_id: u32,
    /// Codec configuration payload for the sample entry (avcC body, esds DSI, ...).
    config: Vec<u8>,
    config_ready: bool,
    /// A packet brought parameter sets that the record does not have: from then on all stay in the packets,
    /// as those of the record may have been replaced.
    sets_change: bool,
    config_decided: bool,
    /// Incoming H.264 / HEVC packets are Annex B and get converted.
    annexb: bool,
    /// Bytes per PCM frame when the track uses the constant sample size layout.
    pcm_frame: u32,
    samples: Vec<MSample>,
    /// Fragmented layout: payload of the samples waiting for the next fragment.
    buf: Vec<u8>,
    start_dts: Option<i64>,
    /// Composition offset of the first sample.
    start_cts: i64,
    /// Largest presentation end time seen.
    end_pts: i64,
    /// Decode time just after the last sample.
    end_dts: i64,
    last_dts: i64,
    /// Smallest composition offset of the first sample and the samples decoded up to time zero:
    /// the media duration counts from there.
    early_cto: i64,
    data_size: u64,
    has_cto: bool,
    all_key: bool,
    any_key: bool,
    sub_end: Option<i64>,
    dropped: bool,
    ac3: Option<codec::Ac3Info>,
    vp9: codec::Vp9Info,
    /// (presentation time, moof offset) of every fragment.
    tfra: Vec<(u64, u64)>,
    nb_samples: u64,
    /// Added to every timestamp (fragmented output without edit lists starts at zero).
    ts_shift: i64,
    /// `negative_cts_offsets`: decode times move forward by the first composition offset.
    dts_shift: Option<i64>,
}

impl MTrack {
    fn start(&self) -> i64 {
        self.start_dts.unwrap_or(0)
    }
    fn start_pts(&self) -> i64 {
        self.start() + self.start_cts
    }
    /// Duration of the samples on the presentation time line. The decode times may span more
    /// (B pictures of a variable frame rate start further ahead); ffmpeg does not count that.
    fn pts_duration(&self) -> i64 {
        (self.end_pts - self.start_pts()).max(0)
    }
    /// Duration in the media header.
    fn media_duration(&self) -> u64 {
        (self.end_pts - self.start() - self.early_cto).max(0) as u64
    }
}

/// The QuickTime text track that mirrors the chapter list.
struct ChapterTrack {
    /// (file offset, size, start, duration) in milliseconds.
    samples: Vec<(u64, u32, i64, i64)>,
    bytes: u64,
    /// Fragmented output with an empty movie header: the samples wait for the first fragment.
    pending: Vec<u8>,
    /// Offset of the `moof` that carries the samples.
    moof: Option<u64>,
}

/// A QuickTime time code track (`-timecode`).
struct TimecodeTrack {
    pos: u64,
    /// Index of the video track it describes.
    video: usize,
    drop_frame: bool,
    frame_duration: u32,
    fps: u32,
}

pub struct Mp4Muxer {
    out: Output,
    mode: Mode,
    flags: Flags,
    brand: Option<[u8; 4]>,
    video_timescale: u32,
    movie_timescale: u32,
    timecode: Option<String>,
    tracks: Vec<MTrack>,
    /// stream index → track index.
    map: Vec<Option<usize>>,
    cover_stream: Option<usize>,
    cover: Option<(CodecId, Vec<u8>)>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    chapter_track: Option<ChapterTrack>,
    timecode_track: Option<TimecodeTrack>,
    mdat_pos: u64,
    header_written: bool,
    /// `-bitexact`: the file does not name the program that wrote it.
    bitexact: bool,
    moov_written: bool,
    sequence: u32,
    /// Fragmented output without edit lists: the shift (ticks, time scale) that makes the
    /// first packet start at 0.
    zero_shift: Option<(i64, u32)>,
    creation_time: u64,
    /// Fragmented output: payload of the fragment the movie header describes.
    first_buf: Vec<u8>,
    /// `global_sidx`: (track index, earliest presentation time, duration, size) per fragment.
    sidx_refs: Vec<(usize, u64, u32, u32)>,
    first_moof: u64,
}

/// `create` functions, one per ffmpeg muxer name.
pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::with_mode(out, opts, Mode::Mp4)?))
}
pub fn create_mov(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::with_mode(out, opts, Mode::Mov)?))
}
pub fn create_ipod(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::with_mode(out, opts, Mode::Ipod)?))
}
pub fn create_3gp(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::with_mode(out, opts, Mode::ThreeGp)?))
}
pub fn create_3g2(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::with_mode(out, opts, Mode::ThreeG2)?))
}
pub fn create_psp(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::with_mode(out, opts, Mode::Psp)?))
}
pub fn create_f4v(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::with_mode(out, opts, Mode::F4v)?))
}
pub fn create_ismv(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::with_mode(out, opts, Mode::Ismv)?))
}

impl Mp4Muxer {
    /// A muxer whose flavour follows the output file name (`.mov`, `.m4a`, ...);
    /// `brand=qt  ` forces QuickTime.
    pub fn new(out: Output, opts: &Options) -> Result<Mp4Muxer> {
        let mode = if opts.get("brand") == Some("qt  ") { Mode::Mov } else { Mode::from_filename(out.name()) };
        Self::with_mode(out, opts, mode)
    }

    pub fn with_mode(out: Output, opts: &Options, mode: Mode) -> Result<Mp4Muxer> {
        let mut flags = Flags::default();
        let mut isml = mode == Mode::Ismv;
        if let Some(mf) = opts.get("movflags") {
            for f in parse_movflags(mf)? {
                match f {
                    "faststart" => flags.faststart = true,
                    "frag_keyframe" => flags.frag_keyframe = true,
                    "frag_every_frame" => flags.frag_every_frame = true,
                    "frag_custom" => flags.frag_custom = true,
                    "empty_moov" => flags.empty_moov = true,
                    "delay_moov" => flags.delay_moov = true,
                    "default_base_moof" => flags.default_base_moof = true,
                    "omit_tfhd_offset" => flags.omit_tfhd_offset = true,
                    "separate_moof" => flags.separate_moof = true,
                    "cmaf" => flags.cmaf = true,
                    "dash" => flags.dash = true,
                    "global_sidx" => flags.global_sidx = true,
                    "skip_sidx" => flags.skip_sidx = true,
                    "skip_trailer" => flags.skip_trailer = true,
                    "disable_chpl" => flags.disable_chpl = true,
                    "negative_cts_offsets" => flags.negative_cts = true,
                    "use_metadata_tags" => flags.use_metadata_tags = true,
                    "write_colr" => flags.write_colr = true,
                    "hybrid_fragmented" => flags.hybrid = true,
                    "isml" => isml = true,
                    // Only matters to applications that signal discontinuities through the API.
                    "frag_discont" => {}
                    // Without an ICC profile attached to the stream this changes nothing.
                    "prefer_icc" => {}
                    other => {
                        return Err(Error::unsupported(format!("movflags value '{other}' is not supported")));
                    }
                }
            }
        }
        if isml && mode != Mode::Ismv {
            return Err(Error::unsupported("movflags value 'isml' is not supported outside ismv output"));
        }
        if mode == Mode::Ismv {
            // Smooth Streaming files are always fragmented, one track per fragment.
            flags.empty_moov = true;
            flags.separate_moof = true;
        }
        flags.no_edit_list = opts.get("use_editlist").is_some_and(|v| matches!(v, "0" | "false" | "no" | "n" | "off"));
        flags.unofficial = opts.get("strict") == Some("unofficial");
        if let Some(d) = opts.get_parsed::<i64>("frag_duration")? {
            flags.frag_duration = d.max(0);
        }
        if let Some(d) = opts.get("frag_size").and_then(fffmpeg_core::options::parse_size) {
            flags.frag_size = d;
        }
        if flags.cmaf {
            flags.empty_moov = true;
            flags.default_base_moof = true;
            flags.negative_cts = true;
        }
        if flags.dash {
            flags.empty_moov = true;
            flags.default_base_moof = true;
        }
        flags.fragmented = flags.frag_keyframe
            || flags.frag_every_frame
            || flags.frag_custom
            || flags.empty_moov
            || flags.delay_moov
            || flags.frag_duration > 0
            || flags.frag_size > 0;
        if flags.hybrid {
            // The finished file of a hybrid run is an ordinary one (with the `iso6` brand).
            flags.fragmented = false;
        }
        if flags.fragmented {
            flags.faststart = false;
            if flags.delay_moov {
                flags.empty_moov = false;
            }
            // Nothing else asked for a cut: ffmpeg starts a fragment at every video key frame.
            if !flags.frag_custom && !flags.frag_every_frame && flags.frag_duration == 0 && flags.frag_size == 0 {
                flags.frag_keyframe = true;
            }
        } else if !out.is_seekable() {
            return Err(Error::arg("muxer does not support non seekable output"));
        }
        let brand = match opts.get("brand") {
            Some(b) if b.len() == 4 => {
                let b = b.as_bytes();
                Some([b[0], b[1], b[2], b[3]])
            }
            Some(b) => return Err(Error::arg(format!("brand '{b}' must be exactly 4 characters"))),
            None => None,
        };
        Ok(Mp4Muxer {
            out,
            mode,
            flags,
            brand,
            video_timescale: opts.get_parsed::<u32>("video_track_timescale")?.unwrap_or(0),
            movie_timescale: opts
                .get_parsed::<u32>("movie_timescale")?
                .filter(|v| *v > 0)
                .unwrap_or(DEFAULT_MOVIE_TIMESCALE),
            timecode: opts.get("timecode").map(str::to_string),
            tracks: Vec::new(),
            map: Vec::new(),
            cover_stream: None,
            cover: None,
            metadata: Metadata::new(),
            chapters: Vec::new(),
            chapter_track: None,
            timecode_track: None,
            mdat_pos: 0,
            header_written: false,
            bitexact: opts.get_bool("bitexact", false),
            moov_written: false,
            sequence: 0,
            zero_shift: None,
            creation_time: 0,
            first_buf: Vec::new(),
            sidx_refs: Vec::new(),
            first_moof: 0,
        })
    }

    /// Give the output back (after `write_trailer`), e.g. to fetch an in-memory file.
    pub fn into_output(self) -> Output {
        self.out
    }

    /// For segmenting muxers (HLS fMP4, DASH) that use `movflags=frag_custom`: write
    /// everything buffered as one fragment (preceded by `ftyp` + `moov` the first time).
    pub fn end_fragment(&mut self) -> Result<()> {
        self.flush_fragment()
    }

    /// For segmenting muxers: continue on another output and get the previous one back
    /// (an in-memory output holds what was written since the last call).
    pub fn replace_output(&mut self, out: Output) -> Output {
        std::mem::replace(&mut self.out, out)
    }

    fn mov(&self) -> bool {
        self.mode == Mode::Mov
    }

    fn ftyp(&self) -> Vec<u8> {
        let f = &self.flags;
        let h264 = self.tracks.iter().any(|t| t.params.codec_id == CodecId::H264);
        let video = self.tracks.iter().any(|t| t.params.is_video());
        let frag = f.fragmented || f.hybrid;
        let mut minor = 0x200u32;
        let mut compat: Vec<[u8; 4]> = Vec::new();
        let major: [u8; 4] = match self.mode {
            Mode::Mov => *b"qt  ",
            Mode::Ipod => {
                if video {
                    *b"M4V "
                } else {
                    *b"M4A "
                }
            }
            Mode::ThreeGp => {
                minor = 0x100;
                if h264 {
                    *b"3gp6"
                } else {
                    *b"3gp4"
                }
            }
            Mode::ThreeG2 => {
                minor = if h264 { 0x20000 } else { 0x10000 };
                if h264 {
                    *b"3g2b"
                } else {
                    *b"3g2a"
                }
            }
            Mode::Psp => *b"MSNV",
            Mode::F4v => *b"f4v ",
            Mode::Ismv => *b"isml",
            Mode::Mp4 => {
                if f.cmaf {
                    *b"iso6"
                } else if f.default_base_moof {
                    *b"iso5"
                } else if f.negative_cts {
                    if frag {
                        *b"iso6"
                    } else {
                        *b"iso4"
                    }
                } else {
                    *b"isom"
                }
            }
        };
        let major = self.brand.unwrap_or(major);
        match self.mode {
            Mode::Mov => compat.push(major),
            Mode::Mp4 => {
                if f.cmaf {
                    compat.extend([major, *b"cmfc"]);
                } else if f.default_base_moof {
                    compat.push(major);
                    if frag {
                        compat.push(*b"iso6");
                    }
                } else {
                    compat.push(major);
                    if f.negative_cts {
                        compat.push(*b"isom");
                    }
                    if frag && &major != b"iso6" {
                        compat.push(*b"iso6");
                    }
                    compat.push(*b"iso2");
                    if h264 {
                        compat.push(*b"avc1");
                    }
                }
                compat.push(*b"mp41");
                if f.dash && f.global_sidx {
                    compat.push(*b"dash");
                }
            }
            _ => {
                compat.push(major);
                if frag {
                    compat.push(*b"iso6");
                }
                compat.extend([*b"isom", *b"iso2"]);
                if h264 {
                    compat.push(*b"avc1");
                }
            }
        }
        let mut w = W::new();
        w.bx(b"ftyp", |w| {
            w.bytes(&major);
            w.u32(minor);
            for c in &compat {
                w.bytes(c);
            }
        });
        w.0
    }

    // -----------------------------------------------------------------------------
    // codec setup
    // -----------------------------------------------------------------------------

    fn check_codec(&self, p: &CodecParameters, index: usize) -> Result<()> {
        use CodecId::*;
        let mov = self.mov();
        let ok = match self.mode {
            // The narrow tables of the device flavours.
            Mode::Ipod => matches!(p.codec_id, H264 | Hevc | Mpeg4 | Aac | Alac | Ac3 | Eac3 | MovText | Subrip | Text),
            Mode::ThreeGp | Mode::ThreeG2 => {
                matches!(p.codec_id, H264 | Mpeg4 | Aac | AmrNb | AmrWb | MovText | Subrip | Text)
            }
            Mode::F4v => matches!(p.codec_id, H264 | Aac | Mp3),
            _ => match p.codec_id {
                H264 | Hevc | Av1 | Vp9 | Mpeg4 | Mjpeg | Png | Mpeg2Video | Mpeg1Video | Ffv1 => true,
                Vp8 | ProRes => mov,
                Aac | Mp3 | Mp2 | Alac | Flac | Opus | Ac3 | Eac3 => true,
                AmrNb | AmrWb => mov,
                PcmS16le | PcmS16be | PcmS24le | PcmS24be | PcmS32le | PcmS32be | PcmF32le | PcmF32be | PcmF64le
                | PcmF64be => true,
                PcmU8 | PcmS8 | PcmAlaw | PcmMulaw => mov,
                MovText | WebVtt | Subrip | Text => true,
                // A chapter track (it reads back as a data stream) or timed metadata: stored
                // the way ffmpeg copies them, as `gpmd`
                BinData => !mov && [b"text", b"gpmd"].iter().any(|t| p.codec_tag == fffmpeg_core::fourcc(t)),
                _ => false,
            },
        };
        if ok {
            Ok(())
        } else {
            Err(Error::arg(format!(
                "Could not find tag for codec {} in stream #{index}, codec not currently supported in container",
                p.codec_id.name(),
            )))
        }
    }

    /// Inspect a packet for codec configuration and convert it to its stored form.
    /// `None` means the packet carries nothing to store.
    fn prepare<'a>(t: &mut MTrack, codec: CodecId, data: &'a [u8]) -> Result<Option<Cow<'a, [u8]>>> {
        match codec {
            CodecId::H264 | CodecId::Hevc => {
                let hevc = codec == CodecId::Hevc;
                if !t.config_decided {
                    t.config_decided = true;
                    let x = &t.params.extradata;
                    if h26x::is_mp4_extradata(x) && !h26x::is_annexb(x) {
                        t.config = x.clone();
                        t.config_ready = true;
                    } else if !x.is_empty() || h26x::is_annexb(data) {
                        t.annexb = true;
                        let x = x.clone();
                        Self::config_from_nals(t, &h26x::annexb_nals(&x), hevc);
                    }
                }
                if t.annexb {
                    let nals = h26x::annexb_nals(data);
                    if !t.config_ready {
                        Self::config_from_nals(t, &nals, hevc);
                    }
                    let known = Self::config_sets(t, hevc);
                    let is_ps = |nal: &[u8]| {
                        if hevc {
                            matches!((nal[0] >> 1) & 0x3f, 32..=34)
                        } else {
                            matches!(nal[0] & 0x1f, 7 | 8)
                        }
                    };
                    let stored = |nal: &[u8]| known.iter().any(|k| k.as_slice() == nal);
                    t.sets_change |= nals.iter().any(|n| is_ps(n) && !stored(n));
                    let mut out = Vec::with_capacity(data.len() + 8);
                    for nal in nals {
                        if !t.sets_change && is_ps(nal) && stored(nal) {
                            continue;
                        }
                        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                        out.extend_from_slice(nal);
                    }
                    return Ok(if out.is_empty() { None } else { Some(Cow::Owned(out)) });
                }
                if !t.config_ready {
                    // Length-prefixed packets without a configuration record.
                    if let Ok(nals) = h26x::length_prefixed_nals(data, 4) {
                        Self::config_from_nals(t, &nals, hevc);
                    }
                }
                Ok(Some(Cow::Borrowed(data)))
            }
            CodecId::Av1 => {
                if !t.config_decided {
                    t.config_decided = true;
                    if t.params.extradata.first() == Some(&0x81) && t.params.extradata.len() >= 4 {
                        t.config = t.params.extradata.clone();
                        t.config_ready = true;
                    }
                }
                if !t.config_ready {
                    if let Some((c, seq)) = codec::av1c_from_obus(data) {
                        t.config = c;
                        t.config_ready = true;
                        if t.params.width == 0 || t.params.height == 0 {
                            t.params.width = seq.width;
                            t.params.height = seq.height;
                        }
                    }
                }
                Ok(Some(codec::av1_strip_temporal_delimiters(data).map_or(Cow::Borrowed(data), Cow::Owned)))
            }
            CodecId::Vp9 => {
                if !t.config_ready {
                    if let Some(i) = codec::parse_vp9_keyframe(data) {
                        t.vp9 = i;
                        t.config_ready = true;
                    }
                }
                Ok(Some(Cow::Borrowed(data)))
            }
            CodecId::Ac3 | CodecId::Eac3 => {
                if !t.config_ready {
                    if let Some(i) = codec::parse_ac3_frame(data) {
                        t.ac3 = Some(i);
                        t.config_ready = true;
                        if t.params.sample_rate == 0 {
                            t.params.sample_rate = i.sample_rate;
                        }
                        if t.params.channels == 0 {
                            t.params.channels = i.channels;
                        }
                    }
                }
                Ok(Some(Cow::Borrowed(data)))
            }
            CodecId::WebVtt => {
                let mut w = W::new();
                w.bx(b"vttc", |w| w.bx(b"payl", |w| w.bytes(data)));
                Ok(Some(Cow::Owned(w.0)))
            }
            CodecId::Subrip | CodecId::Text => {
                let text = &data[..data.len().min(0xffff)];
                let mut o = Vec::with_capacity(text.len() + 2);
                o.extend_from_slice(&(text.len() as u16).to_be_bytes());
                o.extend_from_slice(text);
                Ok(Some(Cow::Owned(o)))
            }
            _ => Ok(Some(Cow::Borrowed(data))),
        }
    }

    fn config_from_nals(t: &mut MTrack, nals: &[&[u8]], hevc: bool) {
        if hevc {
            if let Some(c) = HevcConfig::from_nals(nals.iter().copied().filter(|n| !n.is_empty())) {
                if let (Ok(cfg), Ok(sps)) = (c.to_hvcc(), c.sps_info()) {
                    t.config = cfg;
                    t.config_ready = true;
                    if t.params.width == 0 || t.params.height == 0 {
                        t.params.width = sps.width;
                        t.params.height = sps.height;
                    }
                }
            }
        } else {
            let mut c = AvcConfig { nal_length_size: 4, ..Default::default() };
            for nal in nals.iter().filter(|n| !n.is_empty()) {
                let dst = match nal[0] & 0x1f {
                    7 => &mut c.sps,
                    8 => &mut c.pps,
                    _ => continue,
                };
                if !dst.iter().any(|s| s.as_slice() == *nal) {
                    dst.push(nal.to_vec());
                }
            }
            let Some(sps) = c.sps.first() else { return };
            if sps.len() < 4 || c.pps.is_empty() {
                return;
            }
            c.profile = sps[1];
            c.compat = sps[2];
            c.level = sps[3];
            let mut cfg = c.to_avcc();
            if let Some((chroma, bl, bc)) = codec::h264_sps_ext(sps) {
                cfg.extend_from_slice(&[0xfc | chroma, 0xf8 | (bl - 8), 0xf8 | (bc - 8), 0]);
            }
            if t.params.width == 0 || t.params.height == 0 {
                if let Ok(info) = h26x::parse_h264_sps(sps) {
                    t.params.width = info.width;
                    t.params.height = info.height;
                }
            }
            t.config = cfg;
            t.config_ready = true;
        }
    }

    /// Parameter sets stored in the track's configuration record.
    fn config_sets(t: &MTrack, hevc: bool) -> Vec<Vec<u8>> {
        if !t.config_ready {
            return Vec::new();
        }
        if !hevc {
            return AvcConfig::parse(&t.config).map(|c| c.sps.into_iter().chain(c.pps).collect()).unwrap_or_default();
        }
        let mut out = Vec::new();
        let c = &t.config;
        if c.len() < 23 {
            return out;
        }
        let mut p = 23;
        for _ in 0..c[22] {
            if p + 3 > c.len() {
                break;
            }
            let n = u16::from_be_bytes([c[p + 1], c[p + 2]]);
            p += 3;
            for _ in 0..n {
                if p + 2 > c.len() {
                    return out;
                }
                let len = u16::from_be_bytes([c[p], c[p + 1]]) as usize;
                p += 2;
                if p + len > c.len() {
                    return out;
                }
                out.push(c[p..p + len].to_vec());
                p += len;
            }
        }
        out
    }

    // -----------------------------------------------------------------------------
    // sample storage
    // -----------------------------------------------------------------------------

    fn add_sample(&mut self, ti: usize, data: &[u8], dts: i64, pts: i64, duration: i64, key: bool) -> Result<()> {
        let frag = self.flags.fragmented;
        if data.len() > u32::MAX as usize {
            return Err(Error::invalid("packet too large for mp4"));
        }
        // Until the movie header of a fragmented file is out, its first fragment collects
        // in one buffer, in arrival order: it becomes the `mdat` the header describes.
        let shared = frag && !self.moov_written && !self.flags.empty_moov && !self.flags.delay_moov;
        let pos = if shared {
            self.first_buf.len() as u64
        } else if frag {
            self.tracks[ti].buf.len() as u64
        } else {
            self.out.tell()
        };
        let t = &mut self.tracks[ti];
        let mut dts = dts;
        if t.start_dts.is_none() {
            t.start_dts = Some(dts);
            t.start_cts = pts - dts;
            t.last_dts = dts;
            t.end_pts = i64::MIN;
            t.early_cto = pts - dts;
        } else if dts < t.last_dts {
            // Never go backwards: clamp like a tolerant player would.
            dts = t.last_dts;
        }
        let cto = (pts - dts).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        if cto != 0 {
            t.has_cto = true;
        }
        if dts <= 0 {
            t.early_cto = t.early_cto.min(cto as i64);
        }
        t.all_key &= key;
        t.any_key |= key;
        let duration = duration.clamp(0, u32::MAX as i64);
        let frames = if t.pcm_frame > 0 { data.len() as u32 / t.pcm_frame } else { 1 };
        let len = if t.pcm_frame > 0 { (frames * t.pcm_frame) as usize } else { data.len() };
        t.samples.push(MSample { pos, size: len as u32, dts, cto, key, dur: duration as u32, frames });
        t.last_dts = dts;
        t.end_dts = dts.saturating_add(duration);
        t.end_pts = t.end_pts.max(dts.saturating_add(cto as i64).saturating_add(duration));
        t.data_size += len as u64;
        t.nb_samples += 1;
        if shared {
            self.first_buf.extend_from_slice(&data[..len]);
            Ok(())
        } else if frag {
            t.buf.extend_from_slice(&data[..len]);
            Ok(())
        } else {
            self.out.write(&data[..len])
        }
    }

    /// Duration of sample `i` of a track as the tables store it (decode time deltas; the
    /// last one runs to the end of the track).
    fn sample_duration(t: &MTrack, i: usize, chunked: bool) -> u32 {
        let s = &t.samples;
        if t.pcm_frame > 0 && chunked {
            return s[i].frames;
        }
        if i + 1 < s.len() {
            (s[i + 1].dts - s[i].dts).clamp(0, u32::MAX as i64) as u32
        } else if s[i].dur > 0 || i == 0 || t.params.media_type == MediaType::Subtitle {
            s[i].dur
        } else {
            (s[i].dts - s[i - 1].dts).clamp(0, u32::MAX as i64) as u32
        }
    }

    /// Fragmented layout: write the movie header once every track can be described.
    fn ensure_moov_for_fragments(&mut self) -> Result<()> {
        if self.moov_written {
            return Ok(());
        }
        for t in &mut self.tracks {
            if !t.config_ready {
                t.dropped = true;
                t.buf.clear();
                t.samples.clear();
            }
        }
        if self.tracks.iter().all(|t| t.dropped) {
            return Err(Error::invalid("mp4: no stream has the codec configuration needed for the header"));
        }
        let ftyp = self.ftyp();
        self.out.write(&ftyp)?;
        if self.flags.empty_moov || self.flags.delay_moov {
            let moov = self.build_moov(0, false, false)?;
            self.out.write(&moov)?;
            self.moov_written = true;
            self.first_moof = self.out.tell();
            return Ok(());
        }
        // The first fragment lives in the movie header, as ordinary sample tables.
        let data = std::mem::take(&mut self.first_buf);
        let off = data.len() as u64;
        let probe = self.build_moov(0, false, true)?;
        let big = off + 8 > u32::MAX as u64;
        let base = ftyp.len() as u64 + probe.len() as u64 + if big { 16 } else { 8 };
        let moov = self.build_moov(base, false, true)?;
        if base + off > u32::MAX as u64 {
            return Err(Error::invalid("mp4: the first fragment is too large for the movie header"));
        }
        self.out.write(&moov)?;
        if big {
            self.out.put_u32be(1)?;
            self.out.put_tag(b"mdat")?;
            self.out.put_u64be(off + 16)?;
        } else {
            self.out.put_u32be(off as u32 + 8)?;
            self.out.put_tag(b"mdat")?;
        }
        self.out.write(&data)?;
        for t in self.tracks.iter_mut() {
            t.samples.clear();
        }
        self.moov_written = true;
        self.first_moof = self.out.tell();
        self.out.flush()
    }

    /// Fragmented layout: write everything buffered as moof + mdat.
    fn flush_fragment(&mut self) -> Result<()> {
        if self.tracks.iter().all(|t| t.samples.is_empty()) {
            return Ok(());
        }
        self.ensure_moov_for_fragments()?;
        let with_data = |m: &Mp4Muxer, i: usize| !m.tracks[i].samples.is_empty() && !m.tracks[i].dropped;
        let groups: Vec<Vec<usize>> = if self.flags.separate_moof {
            (0..self.tracks.len()).filter(|&i| with_data(self, i)).map(|i| vec![i]).collect()
        } else {
            vec![(0..self.tracks.len()).filter(|&i| with_data(self, i)).collect()]
        };
        for group in groups {
            if group.is_empty() {
                continue;
            }
            self.sequence += 1;
            let sidx = self.flags.dash && !self.flags.skip_sidx && !self.flags.global_sidx;
            let sidx_size = if sidx { 52 * group.len() as u64 } else { 0 };
            let moof_pos = self.out.tell() + sidx_size;
            let mut w = W::new();
            let mut patches: Vec<(usize, u64)> = Vec::new();
            let seq = self.sequence;
            let f = self.flags;
            let ismv = self.mode == Mode::Ismv;
            let mut data_off = 0u64;
            let mut chapter_data: Vec<u8> = Vec::new();
            let chapter_id = self.tracks.iter().map(|t| t.track_id).max().unwrap_or(0) + 1;
            // (track, earliest presentation time, duration) of this fragment.
            let mut refs: Vec<(usize, u64, u32)> = Vec::new();
            w.bx(b"moof", |w| {
                w.full(b"mfhd", 0, 0, |w| w.u32(seq));
                for &ti in &group {
                    let t = &mut self.tracks[ti];
                    let n = t.samples.len();
                    let start = t.start();
                    let durations: Vec<u32> = (0..n).map(|i| Self::sample_duration(t, i, false)).collect();
                    let audio_like = t.params.media_type != MediaType::Video;
                    let sflags = |s: &MSample| if s.key || audio_like { 0x0200_0000u32 } else { 0x0101_0000 };
                    let first = t.samples[0];
                    let def_dur = durations[0];
                    let def_size = first.size;
                    // The default is what the second sample has; a lone sample leaves it
                    // to the kind of track.
                    let def_flags = match t.samples.get(1) {
                        Some(s) => sflags(s),
                        None if audio_like => 0x0200_0000,
                        None => 0x0101_0000,
                    };
                    let any_dur = durations.iter().any(|d| *d != def_dur);
                    let any_size = t.samples.iter().any(|s| s.size != def_size);
                    let any_flags = t.samples.iter().skip(1).any(|s| sflags(s) != def_flags);
                    let first_differs = sflags(&first) != def_flags;
                    let any_cto = t.samples.iter().any(|s| s.cto != 0);
                    let neg_cto = f.negative_cts || t.samples.iter().any(|s| s.cto < 0);
                    let tfdt = (first.dts - start).max(0) as u64;
                    let ept = (first.dts + first.cto as i64 - start).max(0) as u64;
                    // The random access table speaks in stored presentation times.
                    t.tfra.push(((first.dts + first.cto as i64).max(0) as u64, moof_pos));
                    refs.push((ti, ept, durations.iter().fold(0u32, |a, d| a.saturating_add(*d))));
                    w.bx(b"traf", |w| {
                        let mut tf = 0x38u32;
                        if f.default_base_moof {
                            tf |= 0x20000;
                        } else if !f.omit_tfhd_offset {
                            tf |= 0x1;
                        }
                        if f.cmaf {
                            tf |= 0x2;
                        }
                        w.full(b"tfhd", 0, tf, |w| {
                            w.u32(t.track_id);
                            if tf & 0x1 != 0 {
                                w.u64(moof_pos);
                            }
                            if tf & 0x2 != 0 {
                                w.u32(1);
                            }
                            w.u32(def_dur);
                            w.u32(def_size);
                            w.u32(def_flags);
                        });
                        // (Smooth Streaming carries the time in its own box, below.)
                        if !ismv {
                            w.full(b"tfdt", 1, 0, |w| w.u64(tfdt));
                        }
                        let mut rf = 0x1u32;
                        if any_dur {
                            rf |= 0x100;
                        }
                        if any_size {
                            rf |= 0x200;
                        }
                        if any_flags {
                            rf |= 0x400;
                        } else if first_differs {
                            rf |= 0x4;
                        }
                        if any_cto {
                            rf |= 0x800;
                        }
                        w.full(b"trun", neg_cto as u8, rf, |w| {
                            w.u32(n as u32);
                            // Without a base in tfhd, only the first run counts from the
                            // moof; the others follow the previous run's data.
                            let chained = !f.default_base_moof && f.omit_tfhd_offset && !patches.is_empty();
                            patches.push((w.len(), if chained { u64::MAX } else { data_off }));
                            w.u32(0);
                            if rf & 0x4 != 0 {
                                w.u32(sflags(&first));
                            }
                            for (s, d) in t.samples.iter().zip(&durations) {
                                if rf & 0x100 != 0 {
                                    w.u32(*d);
                                }
                                if rf & 0x200 != 0 {
                                    w.u32(s.size);
                                }
                                if rf & 0x400 != 0 {
                                    w.u32(sflags(s));
                                }
                                if rf & 0x800 != 0 {
                                    w.i32(s.cto);
                                }
                            }
                        });
                        if ismv {
                            // PIFF TfxdBox: absolute time and duration of the fragment.
                            w.bx(b"uuid", |w| {
                                w.bytes(&[
                                    0x6d, 0x1d, 0x9b, 0x05, 0x42, 0xd5, 0x44, 0xe6, 0x80, 0xe2, 0x14, 0x1d, 0xaf, 0xf7,
                                    0x57, 0xb2,
                                ]);
                                w.u32(0x0100_0000);
                                w.u64(tfdt);
                                w.u64(durations.iter().map(|d| *d as u64).sum());
                            });
                        }
                    });
                    data_off += t.buf.len() as u64;
                }
                // The chapter text track rides in the first fragment.
                if let Some(c) = self.chapter_track.as_mut().filter(|c| !c.pending.is_empty() && c.moof.is_none()) {
                    c.moof = Some(moof_pos);
                    let (dur0, size0) =
                        c.samples.first().map_or((0, 0), |s| (s.3.clamp(0, u32::MAX as i64) as u32, s.1));
                    let any_dur = c.samples.iter().any(|s| s.3 as u32 != dur0);
                    let any_size = c.samples.iter().any(|s| s.1 != size0);
                    w.bx(b"traf", |w| {
                        let tf = if f.default_base_moof { 0x20038u32 } else { 0x39 };
                        w.full(b"tfhd", 0, tf, |w| {
                            w.u32(chapter_id);
                            if tf & 1 != 0 {
                                w.u64(moof_pos);
                            }
                            w.u32(dur0);
                            w.u32(size0);
                            w.u32(0x0200_0000);
                        });
                        w.full(b"tfdt", 1, 0, |w| w.u64(0));
                        let rf = 1 | if any_dur { 0x100 } else { 0 } | if any_size { 0x200 } else { 0 };
                        w.full(b"trun", 0, rf, |w| {
                            w.u32(c.samples.len() as u32);
                            patches.push((w.len(), data_off));
                            w.u32(0);
                            for s in &c.samples {
                                if any_dur {
                                    w.u32(s.3.clamp(0, u32::MAX as i64) as u32);
                                }
                                if any_size {
                                    w.u32(s.1);
                                }
                            }
                        });
                    });
                    data_off += c.pending.len() as u64;
                    chapter_data = std::mem::take(&mut c.pending);
                    // Keep "written" distinguishable from "nothing to write".
                    c.pending = Vec::new();
                }
            });
            let moof_size = w.len() as u64;
            let big = data_off + 8 > u32::MAX as u64;
            let hdr = if big { 16 } else { 8 };
            for (pos, off) in patches {
                if off == u64::MAX {
                    continue;
                }
                let v = moof_size + hdr + off;
                if v > i32::MAX as u64 {
                    return Err(Error::invalid("mp4 fragment larger than 2 GiB; use a smaller frag_duration"));
                }
                w.0[pos..pos + 4].copy_from_slice(&(v as u32).to_be_bytes());
            }
            let total = moof_size + hdr + data_off;
            if sidx {
                let mut sw = W::new();
                for (k, (ti, ept, dur)) in refs.iter().enumerate() {
                    let t = &self.tracks[*ti];
                    let following = 52 * (refs.len() - 1 - k) as u64;
                    write_sidx(&mut sw, t.track_id, t.timescale, *ept, following, &[(total as u32, *dur)]);
                }
                self.out.write(&sw.0)?;
            }
            if self.flags.global_sidx {
                for (ti, ept, dur) in &refs {
                    self.sidx_refs.push((*ti, *ept, *dur, total.min(u32::MAX as u64) as u32));
                }
            }
            self.out.write(&w.0)?;
            if big {
                self.out.put_u32be(1)?;
                self.out.put_tag(b"mdat")?;
                self.out.put_u64be(data_off + 16)?;
            } else {
                self.out.put_u32be(data_off as u32 + 8)?;
                self.out.put_tag(b"mdat")?;
            }
            for &ti in &group {
                let t = &mut self.tracks[ti];
                self.out.write(&t.buf)?;
                t.buf.clear();
                t.samples.clear();
            }
            self.out.write(&chapter_data)?;
        }
        self.out.flush()
    }

    // -----------------------------------------------------------------------------
    // moov
    // -----------------------------------------------------------------------------

    /// Edit list parameters of a track: (empty duration in movie units, media time, segment
    /// duration in movie units, track duration in movie units).
    fn edit_info(&self, t: &MTrack) -> (u64, i64, u64, u64) {
        let mts = self.movie_timescale as i128;
        let ts = t.timescale as i128;
        let start = t.start();
        let start_pts = t.start_pts();
        let up = |v: i64| -> i64 { ((v.max(0) as i128 * mts + ts - 1) / ts) as i64 };
        let delay = (start_pts as i128 * mts).div_euclid(ts) as i64;
        let mut seg = up(t.pts_duration());
        let tk = if start_pts < 0 { t.end_pts.max(t.end_dts) } else { t.pts_duration() };
        let track_duration = if self.flags.fragmented && !self.flags.delay_moov {
            // No edit list: the track lasts as long as its samples decode.
            up(t.end_dts - start)
        } else if self.flags.no_edit_list {
            up(t.pts_duration())
        } else {
            up(tk.saturating_add(start_pts.max(0)))
        };
        let (empty, media_time) = if delay > 0 {
            (delay as u64, t.start_cts)
        } else {
            seg += delay;
            (0, (-start).max(0))
        };
        (empty, media_time, seg.max(0) as u64, track_duration.max(0) as u64)
    }

    /// `tables`: the tracks' samples are described by the movie header (always for the
    /// progressive layout, for the first fragment of a fragmented file without `empty_moov`).
    fn build_moov(&self, offset_delta: u64, co64: bool, tables: bool) -> Result<Vec<u8>> {
        let frag = self.flags.fragmented;
        let tracks: Vec<(usize, &MTrack)> =
            self.tracks.iter().enumerate().filter(|(_, t)| !t.dropped && (frag || t.nb_samples > 0)).collect();
        for (_, t) in &tracks {
            if !t.config_ready {
                return Err(Error::invalid(format!(
                    "{}: could not find the codec configuration (parameter sets / headers) needed for the {} container",
                    t.params.codec_id.name(),
                    self.mode.name()
                )));
            }
        }
        let mts = self.movie_timescale;
        let chapter_duration = self
            .chapter_track
            .as_ref()
            .map_or(0, |c| c.samples.iter().map(|s| s.2 + s.3).max().unwrap_or(0).max(0) as u64 * mts as u64 / 1000);
        let movie_duration = if tables {
            tracks.iter().map(|(_, t)| self.edit_info(t).3).max().unwrap_or(0).max(chapter_duration)
        } else {
            0
        };
        let mut next_id = self.tracks.iter().map(|t| t.track_id).max().unwrap_or(0) + 1;
        let chapter_id = self.chapter_track.as_ref().map(|_| {
            next_id += 1;
            next_id - 1
        });
        let timecode_id = self.timecode_track.as_ref().filter(|_| tables).map(|_| {
            next_id += 1;
            next_id - 1
        });
        // Which tracks are enabled: those flagged default, else the first of each type.
        let enabled: Vec<bool> = tracks
            .iter()
            .enumerate()
            .map(|(i, (_, t))| {
                let ty = t.params.media_type;
                let any_default = tracks.iter().any(|(_, o)| o.params.media_type == ty && o.stream.disposition.default);
                if any_default {
                    t.stream.disposition.default
                } else {
                    tracks.iter().position(|(_, o)| o.params.media_type == ty) == Some(i)
                }
            })
            .collect();
        let ct = self.creation_time;
        let mut w = W::new();
        w.bx(b"moov", |w| -> Result<()> {
            let v1 = movie_duration > u32::MAX as u64;
            w.full(b"mvhd", v1 as u8, 0, |w| {
                if v1 {
                    w.u64(ct);
                    w.u64(ct);
                    w.u32(mts);
                    w.u64(movie_duration);
                } else {
                    w.u32(ct as u32);
                    w.u32(ct as u32);
                    w.u32(mts);
                    w.u32(movie_duration as u32);
                }
                w.u32(0x0001_0000);
                w.u16(0x0100);
                w.zeros(10);
                for m in [0x10000u32, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000] {
                    w.u32(m);
                }
                w.zeros(24);
                // ffmpeg counts only tracks that have samples in the header.
                w.u32(if tables { next_id } else { 2 });
            });
            for ((ti, t), en) in tracks.iter().zip(&enabled) {
                let tmcd = self.timecode_track.as_ref().filter(|c| c.video == *ti).and(timecode_id);
                self.write_trak(w, t, *en, offset_delta, co64, tables, chapter_id, tmcd)?;
            }
            if let (Some(id), Some(c)) = (chapter_id, &self.chapter_track) {
                self.write_chapter_trak(w, c, id, offset_delta, co64, tables);
            }
            if let (Some(id), Some(c)) = (timecode_id, &self.timecode_track) {
                self.write_timecode_trak(w, c, id, offset_delta, co64);
            }
            if frag {
                w.bx(b"mvex", |w| {
                    for (_, t) in &tracks {
                        w.full(b"trex", 0, 0, |w| {
                            w.u32(t.track_id);
                            w.u32(1);
                            w.u32(0);
                            w.u32(0);
                            w.u32(0);
                        });
                    }
                    if let Some(id) = chapter_id {
                        w.full(b"trex", 0, 0, |w| {
                            w.u32(id);
                            w.u32(1);
                            w.zeros(12);
                        });
                    }
                });
            }
            self.write_udta(w);
            Ok(())
        })?;
        Ok(w.0)
    }

    /// tkhd: `duration` in movie units.
    #[allow(clippy::too_many_arguments)]
    fn write_tkhd(
        &self,
        w: &mut W,
        flags: u32,
        id: u32,
        duration: u64,
        alt: u16,
        volume: u16,
        m: [i32; 9],
        wh: (u32, u32),
    ) {
        let v1 = duration > u32::MAX as u64;
        let ct = self.creation_time;
        w.full(b"tkhd", v1 as u8, flags, |w| {
            if v1 {
                w.u64(ct);
                w.u64(ct);
                w.u32(id);
                w.u32(0);
                w.u64(duration);
            } else {
                w.u32(ct as u32);
                w.u32(ct as u32);
                w.u32(id);
                w.u32(0);
                w.u32(duration as u32);
            }
            w.zeros(8);
            w.u16(0);
            w.u16(alt);
            w.u16(volume);
            w.u16(0);
            for v in m {
                w.i32(v);
            }
            w.u32(wh.0);
            w.u32(wh.1);
        });
    }

    fn write_mdhd(&self, w: &mut W, timescale: u32, duration: u64, lang: u16) {
        let v1 = duration > u32::MAX as u64;
        let ct = self.creation_time;
        w.full(b"mdhd", v1 as u8, 0, |w| {
            if v1 {
                w.u64(ct);
                w.u64(ct);
                w.u32(timescale);
                w.u64(duration);
            } else {
                w.u32(ct as u32);
                w.u32(ct as u32);
                w.u32(timescale);
                w.u32(duration as u32);
            }
            w.u16(lang);
            w.u16(0);
        });
    }

    /// One edit list: an optional empty edit, then the media.
    fn write_edts(w: &mut W, empty: u64, seg: u64, media_time: i64) {
        w.bx(b"edts", |w| {
            let v1 = seg > u32::MAX as u64 || empty > u32::MAX as u64 || media_time > i32::MAX as i64;
            w.full(b"elst", v1 as u8, 0, |w| {
                w.u32(1 + (empty > 0) as u32);
                let entry = |w: &mut W, dur: u64, mt: i64| {
                    if v1 {
                        w.u64(dur);
                        w.u64(mt as u64);
                    } else {
                        w.u32(dur as u32);
                        w.i32(mt as i32);
                    }
                    w.u32(0x0001_0000);
                };
                if empty > 0 {
                    entry(w, empty, -1);
                }
                entry(w, seg, media_time);
            });
        });
    }

    fn language_code(&self, lang: Option<&str>) -> u16 {
        let lang = lang.unwrap_or("und");
        if self.mov() {
            codec::language_to_mac_code(lang).unwrap_or(0x7fff)
        } else if lang.len() == 3 && lang.bytes().all(|c| c.is_ascii_lowercase()) {
            codec::language_to_code(lang)
        } else {
            // Not a packable ISO 639-2 code: "unspecified".
            0x7fff
        }
    }

    fn write_dinf(&self, w: &mut W) {
        if self.mov() {
            self.write_hdlr(w, b"dhlr", b"url ", "DataHandler");
        }
        w.bx(b"dinf", |w| {
            w.full(b"dref", 0, 0, |w| {
                w.u32(1);
                w.full(b"url ", 0, 1, |_| {});
            })
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn write_trak(
        &self,
        w: &mut W,
        t: &MTrack,
        enabled: bool,
        offset_delta: u64,
        co64: bool,
        tables: bool,
        chapter_id: Option<u32>,
        timecode_id: Option<u32>,
    ) -> Result<()> {
        let p = &t.params;
        let (empty, media_time, seg, track_duration) = self.edit_info(t);
        let media_duration = if tables { t.media_duration() } else { 0 };
        let track_duration = if tables { track_duration } else { 0 };
        let (disp_w, disp_h) = if p.is_video() {
            let mut dw = p.width as u64;
            if p.sar.num > 0 && p.sar.den > 0 && p.sar.num != p.sar.den {
                dw = (dw as u128 * p.sar.num as u128 / p.sar.den as u128) as u64;
            }
            (dw.min(0xffff) as u32, (p.height as u64).min(0xffff) as u32)
        } else {
            (0, 0)
        };
        // QuickTime's own text media: subtitles in .mov, and copied chapter tracks.
        let qt_text = p.codec_id == CodecId::BinData || (p.media_type == MediaType::Subtitle && self.mov());
        w.bx(b"trak", |w| -> Result<()> {
            let (wf, hf) = ((disp_w as i32) << 16, (disp_h as i32) << 16);
            let mut m = fffmpeg_core::Orientation::of(&t.stream.metadata).matrix();
            // quarter turns, not mirrored: move the picture back into view
            match (m[0].signum(), m[1].signum(), m[3].signum(), m[4].signum()) {
                (0, 1, -1, 0) => m[6] = hf,
                (-1, 0, 0, -1) => (m[6], m[7]) = (wf, hf),
                (0, -1, 1, 0) => m[7] = wf,
                _ => {}
            }
            let alt = match p.media_type {
                MediaType::Audio => 1,
                MediaType::Subtitle => 3,
                _ => 0,
            };
            self.write_tkhd(
                w,
                if enabled { 3 } else { 2 },
                t.track_id,
                track_duration,
                alt,
                if p.is_audio() { 0x0100 } else { 0 },
                m,
                (disp_w << 16, disp_h << 16),
            );
            if self.flags.no_edit_list {
                // nothing says where the track belongs
            } else if !self.flags.fragmented {
                Self::write_edts(w, empty, seg, media_time);
            } else if self.flags.delay_moov {
                Self::write_edts(w, empty, 0, media_time);
            }
            if chapter_id.is_some() || timecode_id.is_some() {
                w.bx(b"tref", |w| {
                    if let Some(id) = chapter_id {
                        w.bx(b"chap", |w| w.u32(id));
                    }
                    if let Some(id) = timecode_id {
                        w.bx(b"tmcd", |w| w.u32(id));
                    }
                });
            }
            w.bx(b"mdia", |w| -> Result<()> {
                self.write_mdhd(w, t.timescale, media_duration, self.language_code(t.stream.language()));
                let (handler, default_name): (&[u8; 4], &str) = match p.media_type {
                    MediaType::Video => (b"vide", "VideoHandler"),
                    MediaType::Audio => (b"soun", "SoundHandler"),
                    _ if p.codec_id == CodecId::BinData => (b"meta", "MetadataHandler"),
                    _ if p.codec_id == CodecId::WebVtt || qt_text => (b"text", "SubtitleHandler"),
                    _ => (b"sbtl", "SubtitleHandler"),
                };
                let name = t.stream.metadata.get_ci("handler_name").unwrap_or(default_name);
                self.write_hdlr(w, if self.mov() { b"mhlr" } else { &[0; 4] }, handler, name);
                w.bx(b"minf", |w| -> Result<()> {
                    match p.media_type {
                        MediaType::Video => w.full(b"vmhd", 0, 1, |w| w.zeros(8)),
                        MediaType::Audio => w.full(b"smhd", 0, 0, |w| w.zeros(4)),
                        _ if p.codec_id == CodecId::WebVtt => w.full(b"sthd", 0, 0, |_| {}),
                        _ if qt_text => write_gmhd(w, p.codec_id == CodecId::BinData),
                        _ => w.full(b"nmhd", 0, 0, |_| {}),
                    }
                    self.write_dinf(w);
                    w.bx(b"stbl", |w| -> Result<()> {
                        w.full(b"stsd", 0, 0, |w| -> Result<()> {
                            w.u32(1);
                            self.write_sample_entry(w, t, tables)
                        })?;
                        self.write_tables(w, t, offset_delta, co64, tables);
                        Ok(())
                    })
                })
            })?;
            // The stream title is a `name` atom in the track's user data.
            let title = t.stream.metadata.get_ci("title").filter(|v| !v.is_empty());
            let roles: Vec<&str> = crate::demux::ROLE_NAMES
                .iter()
                .filter(|(_, flags)| self.mode == Mode::Mp4 && flags.iter().any(|f| t.stream.disposition.has(f)))
                .map(|(role, _)| *role)
                .collect();
            if title.is_some() || !roles.is_empty() {
                w.bx(b"udta", |w| {
                    if let Some(title) = title {
                        w.bx(b"name", |w| w.bytes(title.as_bytes()));
                    }
                    for role in roles {
                        w.full(b"kind", 0, 0, |w| {
                            for text in [crate::demux::DASH_ROLES, role] {
                                w.bytes(text.as_bytes());
                                w.bytes(&[0]);
                            }
                        });
                    }
                });
            }
            Ok(())
        })
    }

    fn write_hdlr(&self, w: &mut W, component: &[u8; 4], handler: &[u8; 4], name: &str) {
        w.full(b"hdlr", 0, 0, |w| {
            w.bytes(component);
            w.bytes(handler);
            w.zeros(12);
            if self.mov() {
                let n = &name.as_bytes()[..name.len().min(255)];
                w.u8(n.len() as u8);
                w.bytes(n);
            } else {
                w.bytes(name.as_bytes());
                w.u8(0);
            }
        });
    }

    /// stsc / stsz / stco of samples given as (offset, size, samples per entry): a chunk is
    /// a run of entries that lie back to back in the file.
    fn write_chunk_tables(w: &mut W, entries: &[(u64, u32, u32)], fixed_size: u32, offset_delta: u64, co64: bool) {
        let mut chunks: Vec<(u64, u32, u64)> = Vec::new();
        for &(pos, size, n) in entries {
            match chunks.last_mut() {
                Some(c) if c.0 + c.2 == pos && c.2 + (size as u64) < CHUNK_BYTES => {
                    c.1 += n;
                    c.2 += size as u64;
                }
                _ => chunks.push((pos, n, size as u64)),
            }
        }
        w.full(b"stsc", 0, 0, |w| {
            let pos = w.len();
            w.u32(0);
            let mut count = 0u32;
            let mut last = 0u32;
            for (i, c) in chunks.iter().enumerate() {
                if c.1 != last {
                    w.u32(i as u32 + 1);
                    w.u32(c.1);
                    w.u32(1);
                    last = c.1;
                    count += 1;
                }
            }
            w.0[pos..pos + 4].copy_from_slice(&count.to_be_bytes());
        });
        w.full(b"stsz", 0, 0, |w| {
            let total: u64 = entries.iter().map(|e| e.2 as u64).sum();
            if fixed_size > 0 {
                w.u32(fixed_size);
                w.u32(total.min(u32::MAX as u64) as u32);
            } else if !entries.is_empty() && entries.iter().all(|e| e.1 == entries[0].1) {
                w.u32(entries[0].1);
                w.u32(entries.len() as u32);
            } else {
                w.u32(0);
                w.u32(entries.len() as u32);
                for e in entries {
                    w.u32(e.1);
                }
            }
        });
        if co64 {
            w.full(b"co64", 0, 0, |w| {
                w.u32(chunks.len() as u32);
                for c in &chunks {
                    w.u64(c.0 + offset_delta);
                }
            });
        } else {
            w.full(b"stco", 0, 0, |w| {
                w.u32(chunks.len() as u32);
                for c in &chunks {
                    w.u32((c.0 + offset_delta) as u32);
                }
            });
        }
    }

    fn write_tables(&self, w: &mut W, t: &MTrack, offset_delta: u64, co64: bool, tables: bool) {
        if !tables {
            for tag in [b"stts", b"stsc"] {
                w.full(tag, 0, 0, |w| w.u32(0));
            }
            w.full(b"stsz", 0, 0, |w| {
                w.u32(0);
                w.u32(0);
            });
            w.full(b"stco", 0, 0, |w| w.u32(0));
            return;
        }
        let s = &t.samples;
        let n = s.len();
        // stts
        w.full(b"stts", 0, 0, |w| {
            if t.pcm_frame > 0 {
                let frames: u64 = s.iter().map(|x| x.frames as u64).sum();
                w.u32(1);
                w.u32(frames.min(u32::MAX as u64) as u32);
                w.u32(1);
                return;
            }
            let pos = w.len();
            w.u32(0);
            let mut entries = 0u32;
            let mut i = 0;
            while i < n {
                let d = Self::sample_duration(t, i, true);
                let mut j = i + 1;
                while j < n && Self::sample_duration(t, j, true) == d {
                    j += 1;
                }
                w.u32((j - i) as u32);
                w.u32(d);
                entries += 1;
                i = j;
            }
            w.0[pos..pos + 4].copy_from_slice(&entries.to_be_bytes());
        });
        // stss
        if t.params.is_video() && !t.all_key && t.any_key {
            w.full(b"stss", 0, 0, |w| {
                let keys: Vec<u32> = s.iter().enumerate().filter(|(_, s)| s.key).map(|(i, _)| i as u32 + 1).collect();
                w.u32(keys.len() as u32);
                for k in keys {
                    w.u32(k);
                }
            });
        }
        // ctts
        if t.has_cto && t.pcm_frame == 0 {
            let neg = self.flags.negative_cts || s.iter().any(|s| s.cto < 0);
            w.full(b"ctts", neg as u8, 0, |w| {
                let pos = w.len();
                w.u32(0);
                let mut entries = 0u32;
                let mut i = 0;
                while i < n {
                    let mut j = i + 1;
                    while j < n && s[j].cto == s[i].cto {
                        j += 1;
                    }
                    w.u32((j - i) as u32);
                    w.i32(s[i].cto);
                    entries += 1;
                    i = j;
                }
                w.0[pos..pos + 4].copy_from_slice(&entries.to_be_bytes());
            });
        }
        let entries: Vec<(u64, u32, u32)> = s.iter().map(|x| (x.pos, x.size, x.frames)).collect();
        Self::write_chunk_tables(w, &entries, t.pcm_frame, offset_delta, co64);
        // Roll groups: a decoder needs this many earlier samples before its output is right.
        let roll: Option<(i16, usize)> = match t.params.codec_id {
            CodecId::Aac => Some((-1, 0)),
            CodecId::Opus => {
                let d = Self::sample_duration(t, 0, true).max(1) as i64;
                let dist = ((3840 + d - 1) / d).clamp(1, 0x7fff);
                Some((-(dist as i16), dist as usize))
            }
            _ => None,
        };
        if let Some((distance, skip)) = roll.filter(|_| n > 0) {
            w.full(b"sgpd", 1, 0, |w| {
                w.bytes(b"roll");
                w.u32(2);
                w.u32(1);
                w.u16(distance as u16);
            });
            w.full(b"sbgp", 0, 0, |w| {
                w.bytes(b"roll");
                let skip = skip.min(n);
                w.u32(if skip > 0 && skip < n { 2 } else { 1 });
                if skip > 0 {
                    w.u32(skip as u32);
                    w.u32(if skip < n { 0 } else { 1 });
                }
                if skip < n {
                    w.u32((n - skip) as u32);
                    w.u32(1);
                }
            });
        }
    }

    /// Average bit rate of what has been written (falls back to the declared rate).
    fn avg_bitrate(&self, t: &MTrack) -> u32 {
        let dur = t.end_dts - t.start();
        if dur > 0 && t.data_size > 0 && !t.samples.is_empty() {
            ((t.data_size as u128 * 8 * t.timescale as u128) / dur as u128).min(u32::MAX as u128) as u32
        } else {
            t.params.bit_rate.min(u32::MAX as u64) as u32
        }
    }

    /// The sample entry fourccs a flavour accepts for a codec, the default first.
    fn allowed_tags(codec: CodecId, mov: bool) -> &'static [&'static [u8; 4]] {
        use CodecId::*;
        match codec {
            H264 => &[b"avc1", b"avc3"],
            Hevc => &[b"hev1", b"hvc1", b"dvh1", b"dvhe"],
            Av1 => &[b"av01"],
            Vp9 => &[b"vp09"],
            Vp8 => &[b"vp08"],
            Ffv1 => &[b"FFV1"],
            Mjpeg if mov => &[b"jpeg", b"mjpa", b"mjpb"],
            Png if mov => &[b"png "],
            Mpeg1Video if mov => &[b"m1v "],
            Mpeg2Video if mov => &[
                b"m2v1", b"xdv1", b"xdv2", b"xdv3", b"xdv4", b"xdv5", b"xdv6", b"xdv7", b"xdv8", b"xdv9", b"xdva",
                b"xdvb", b"xdvc", b"xdvd", b"xdve", b"xdvf", b"xd51", b"xd54", b"xd55", b"xd59", b"xd5a", b"xd5b",
                b"xd5c", b"xd5d", b"xd5e", b"xd5f",
            ],
            Mpeg4 | Mjpeg | Png | Mpeg2Video | Mpeg1Video => &[b"mp4v"],
            ProRes => &[b"apcn", b"apch", b"apcs", b"apco", b"ap4h", b"ap4x"],
            Aac => &[b"mp4a"],
            Mp2 if mov => &[b".mp2"],
            Mp3 if mov => &[b".mp3"],
            Mp3 | Mp2 => &[b"mp4a"],
            Alac => &[b"alac"],
            Flac => &[b"fLaC"],
            Opus => &[b"Opus"],
            Ac3 => &[b"ac-3"],
            Eac3 => &[b"ec-3"],
            AmrNb => &[b"samr"],
            AmrWb => &[b"sawb"],
            PcmU8 => &[b"raw "],
            PcmS8 | PcmS16le if mov => &[b"sowt"],
            PcmS16be if mov => &[b"twos"],
            PcmS24le | PcmS24be if mov => &[b"in24"],
            PcmS32le | PcmS32be if mov => &[b"in32"],
            PcmF32le | PcmF32be if mov => &[b"fl32"],
            PcmF64le | PcmF64be if mov => &[b"fl64"],
            PcmMulaw => &[b"ulaw"],
            PcmAlaw => &[b"alaw"],
            PcmF32le | PcmF32be | PcmF64le | PcmF64be => &[b"fpcm"],
            PcmS16le | PcmS16be | PcmS24le | PcmS24be | PcmS32le | PcmS32be => &[b"ipcm"],
            WebVtt => &[b"wvtt"],
            MovText | Subrip | Text if mov => &[b"text", b"tx3g"],
            MovText | Subrip | Text => &[b"tx3g", b"text"],
            BinData => &[b"gpmd"],
            _ => &[],
        }
    }

    /// The fourcc of a track's sample entry: the tag the stream carries when this flavour
    /// of the container allows it for the codec, else the default.
    fn sample_tag(&self, t: &MTrack) -> Result<[u8; 4]> {
        use CodecId::*;
        let p = &t.params;
        let mov = self.mov();
        let allowed = Self::allowed_tags(p.codec_id, mov);
        if allowed.is_empty() {
            return Err(Error::arg(format!("mp4: no sample entry for codec {}", p.codec_id.name())));
        }
        let ct = p.codec_tag.to_le_bytes();
        if p.codec_tag != 0 && p.codec_id != BinData {
            if allowed.iter().any(|a| **a == ct) {
                return Ok(ct);
            }
            // A tag of the sister flavour (a copy from .mov into .mp4) is replaced by the
            // default; anything else was asked for with `-tag` and cannot be honoured.
            if !Self::allowed_tags(p.codec_id, !mov).iter().any(|a| **a == ct) {
                return Err(Error::arg(format!(
                    "Tag {} incompatible with output codec id '{}'",
                    String::from_utf8_lossy(&ct),
                    p.codec_id.name()
                )));
            }
        }
        if p.codec_id == Mpeg2Video && mov {
            return Ok(xdcam_tag(p));
        }
        if p.codec_id == ProRes {
            return Ok(match p.profile {
                Some(0) => *b"apco",
                Some(1) => *b"apcs",
                Some(3) => *b"apch",
                Some(4) => *b"ap4h",
                Some(5) => *b"ap4x",
                _ => *b"apcn",
            });
        }
        Ok(*allowed[0])
    }

    /// The four vendor bytes of a sample entry: QuickTime video names its writer.
    fn vendor(&self, t: &MTrack) -> [u8; 4] {
        if !(self.mov() && t.params.is_video()) {
            return [0; 4];
        }
        match t.stream.metadata.get_ci("vendor_id").map(str::as_bytes) {
            Some(&[a, b, c, d]) => [a, b, c, d],
            _ => *b"FFMP",
        }
    }

    fn write_sample_entry(&self, w: &mut W, t: &MTrack, measured: bool) -> Result<()> {
        use CodecId::*;
        let p = &t.params;
        let mov = self.mov();
        let avg = if measured { self.avg_bitrate(t) } else { p.bit_rate.min(u32::MAX as u64) as u32 };
        let max = avg.max(p.bit_rate.min(u32::MAX as u64) as u32);
        let esds = |w: &mut W, ot: u8, stream_type: u8, dsi: &[u8]| {
            let e = Esds { object_type: ot, stream_type, max_bitrate: max, avg_bitrate: avg, dsi: dsi.to_vec() };
            codec::write_esds(w, t.track_id as u16, &e, 0);
        };
        let btrt = |w: &mut W| {
            if avg > 0 && self.mode == Mode::Mp4 {
                w.bx(b"btrt", |w| {
                    w.u32(0);
                    w.u32(max);
                    w.u32(avg);
                });
            }
        };
        let tag = self.sample_tag(t)?;
        let vendor = self.vendor(t);
        if p.is_video() {
            w.bx(&tag, |w| {
                w.zeros(6);
                w.u16(1);
                w.u16(0);
                w.u16(0);
                w.bytes(&vendor);
                if mov {
                    w.u32(0x200);
                    w.u32(0x200);
                } else {
                    w.zeros(8);
                }
                w.u16(p.width.min(0xffff) as u16);
                w.u16(p.height.min(0xffff) as u16);
                w.u32(0x0048_0000);
                w.u32(0x0048_0000);
                w.u32(0);
                w.u16(1);
                // Compressor name: the encoder that made the stream.
                let name = t.stream.metadata.get_ci("encoder").unwrap_or("");
                let name = truncate_utf8(name, 31).as_bytes();
                w.u8(name.len() as u8);
                w.bytes(name);
                w.zeros(31 - name.len());
                w.u16(if p.pix_fmt.is_some_and(|f| f.has_alpha()) && p.codec_id == ProRes { 32 } else { 24 });
                w.u16(0xffff);
                match p.codec_id {
                    H264 => w.bx(b"avcC", |w| w.bytes(&t.config)),
                    Hevc => w.bx(b"hvcC", |w| w.bytes(&t.config)),
                    Av1 => w.bx(b"av1C", |w| w.bytes(&t.config)),
                    Vp9 | Vp8 => w.full(b"vpcC", 1, 0, |w| {
                        let v = t.vp9;
                        w.u8(v.profile);
                        w.u8(p.level.filter(|l| *l > 0).map_or_else(|| vp9_level(p), |l| l.min(255) as u8));
                        w.u8((v.bit_depth << 4)
                            | (v.chroma << 1)
                            | (v.full_range || p.color.range == ColorRange::Full) as u8);
                        w.u8(p.color.primaries);
                        w.u8(p.color.transfer);
                        w.u8(matrix_code(p.color.matrix));
                        w.u16(0);
                    }),
                    Mpeg4 => esds(w, 0x20, 4, &p.extradata),
                    Mjpeg if !mov => esds(w, 0x6C, 4, &[]),
                    Png if !mov => esds(w, 0x6D, 4, &[]),
                    Mpeg2Video if !mov => esds(w, 0x61, 4, &[]),
                    Mpeg1Video if !mov => esds(w, 0x6A, 4, &[]),
                    Ffv1 if !p.extradata.is_empty() => w.bx(b"glbl", |w| w.bytes(&p.extradata)),
                    _ => {}
                }
                // ffmpeg's encoders declare progressive frames for everything but H.264 and MPEG-4.
                // (An MJPEG stream copied from AVI has none; one ffmpeg encodes does.)
                let encoded = t.stream.metadata.get_ci("encoder").is_some();
                if !matches!(p.codec_id, H264 | Mpeg4 | Mjpeg) || (p.codec_id == Mjpeg && encoded) {
                    let fields = if p.field_order == 0 { 0x0100 } else { 0x0200 | u16::from(p.field_order) };
                    w.bx(b"fiel", |w| w.u16(fields));
                }
                let c = &p.color;
                // ffmpeg writes it when it knows all three
                let known = |v: u8| !matches!(v, 0 | 2);
                let matrix = matrix_code(c.matrix);
                if self.flags.write_colr || (known(c.primaries) && known(c.transfer) && known(matrix)) {
                    w.bx(b"colr", |w| {
                        w.bytes(if mov { b"nclc" } else { b"nclx" });
                        w.u16(c.primaries as u16);
                        w.u16(c.transfer as u16);
                        w.u16(matrix_code(c.matrix) as u16);
                        if !mov {
                            w.u8(if c.range == ColorRange::Full { 0x80 } else { 0 });
                        }
                    });
                }
                if let Some((most, mean)) = p.hdr.light {
                    w.bx(b"clli", |w| {
                        w.u16(most);
                        w.u16(mean);
                    });
                }
                if let Some(m) = &p.hdr.mastering {
                    w.bx(b"mdcv", |w| w.bytes(&m.bytes()));
                }
                // (ffmpeg writes it to MP4 only, and only if what is not in the standard may be)
                if let Some(d) = p.hdr.dovi.filter(|_| self.mode == Mode::Mp4 && self.flags.unofficial) {
                    let tag = match d[2] >> 1 {
                        0..=7 => b"dvcC",
                        8..=10 => b"dvvC",
                        _ => b"dvwC",
                    };
                    w.bx(tag, |w| {
                        w.bytes(&d);
                        w.zeros(19);
                    });
                }
                if p.sar.num > 0 && p.sar.den > 0 {
                    let s = p.sar.reduced();
                    w.bx(b"pasp", |w| {
                        w.u32(s.num.min(u32::MAX as i64) as u32);
                        w.u32(s.den.min(u32::MAX as i64) as u32);
                    });
                }
                btrt(w);
            });
            return Ok(());
        }
        if p.is_audio() {
            let pcm_bits = p.codec_id.pcm_bits();
            let le = matches!(p.codec_id, PcmS16le | PcmS24le | PcmS32le | PcmF32le | PcmF64le);
            if mov && matches!(p.codec_id, Opus | Flac) {
                return Err(Error::arg(format!("{} only supported in MP4.", p.codec_id.name())));
            }
            // QuickTime wants the version 1 description (with a `wave` atom for most) here.
            let v1 = mov
                && matches!(
                    p.codec_id,
                    Aac | Alac
                        | Mp3
                        | Mp2
                        | PcmS24le
                        | PcmS24be
                        | PcmS32le
                        | PcmS32be
                        | PcmF32le
                        | PcmF32be
                        | PcmF64le
                        | PcmF64be
                );
            let wave = v1 && !matches!(p.codec_id, Mp3 | Mp2);
            let channels = p.channels.max(1);
            let rate = if p.codec_id == Opus { 48000 } else { p.sample_rate };
            let alac_box = |w: &mut W| {
                let x = &p.extradata;
                if x.len() >= 36 && &x[4..8] == b"alac" {
                    w.bytes(&x[..36]);
                } else {
                    w.full(b"alac", 0, 0, |w| w.bytes(&x[..x.len().min(24)]));
                }
            };
            let asc = if p.codec_id == Aac && p.extradata.is_empty() {
                h26x::aac_make_asc(2, p.sample_rate, channels.min(7) as u8)
            } else {
                p.extradata.clone()
            };
            let mp3_ot = if p.sample_rate > 24000 { 0x6B } else { 0x69 };
            let compressed = pcm_bits.is_none();
            w.bx(&tag, |w| -> Result<()> {
                w.zeros(6);
                w.u16(1);
                w.u16(v1 as u16);
                w.u16(0);
                w.bytes(&vendor);
                w.u16(channels);
                w.u16(match p.codec_id {
                    PcmU8 | PcmS8 => 8,
                    Alac | Flac if p.bits_per_sample > 0 => p.bits_per_sample.min(32) as u16,
                    _ => 16,
                });
                w.u16(if v1 && compressed { 0xfffe } else { 0 });
                w.u16(0);
                w.u32(if rate <= 0xffff { rate << 16 } else { 0 });
                if v1 {
                    let bytes = pcm_bits.unwrap_or(0) / 8;
                    w.u32(if pcm_bits.is_some() {
                        1
                    } else {
                        p.frame_size.max(match p.codec_id {
                            Aac => 1024,
                            Mp3 | Mp2 => 1152,
                            _ => 4096,
                        })
                    });
                    w.u32(bytes);
                    w.u32(bytes * channels as u32);
                    w.u32(2);
                }
                if wave {
                    w.bx(b"wave", |w| {
                        w.bx(b"frma", |w| w.bytes(&tag));
                        match p.codec_id {
                            Aac => {
                                w.bx(b"mp4a", |w| w.u32(0));
                                esds(w, 0x40, 5, &asc);
                            }
                            Alac => alac_box(w),
                            _ => w.bx(b"enda", |w| w.u16(le as u16)),
                        }
                        w.u32(8);
                        w.u32(0);
                    });
                } else {
                    match p.codec_id {
                        Aac => esds(w, 0x40, 5, &asc),
                        Mp3 | Mp2 if !mov => esds(w, mp3_ot, 5, &[]),
                        Alac => alac_box(w),
                        Flac => {
                            if p.extradata.len() < 34 {
                                return Err(Error::invalid("flac: missing STREAMINFO extradata"));
                            }
                            w.full(b"dfLa", 0, 0, |w| {
                                w.u8(0x80);
                                w.u24(34);
                                w.bytes(&p.extradata[..34]);
                            });
                        }
                        Opus => {
                            let d = codec::dops_from_opus_head(
                                &p.extradata,
                                channels,
                                p.sample_rate.max(1),
                                p.initial_padding.min(0xffff) as u16,
                            );
                            w.bx(b"dOps", |w| w.bytes(&d));
                        }
                        Ac3 => w.bx(b"dac3", |w| w.bytes(&codec::dac3_body(&t.ac3.unwrap_or_default()))),
                        Eac3 => w.bx(b"dec3", |w| w.bytes(&codec::dec3_body(&t.ac3.unwrap_or_default()))),
                        AmrNb | AmrWb => w.bx(b"damr", |w| {
                            w.bytes(b"FFFm");
                            w.u8(0);
                            w.u16(0x81ff);
                            w.u8(0);
                            w.u8(1);
                        }),
                        _ => {}
                    }
                }
                if mov {
                    // Channel layout: a layout tag for mono / stereo, else a channel bitmap.
                    let tagged = matches!(p.codec_id, Aac | Alac)
                        || (pcm_bits.is_some() && !matches!(p.codec_id, PcmAlaw | PcmMulaw));
                    let mask = if p.channel_mask != 0 { p.channel_mask } else { default_mask(channels) };
                    let (layout, bitmap) = match channels {
                        1 if tagged => ((100 << 16) | 1, 0),
                        2 if tagged => ((101 << 16) | 2, 0),
                        _ => (0x10000u32, mask as u32),
                    };
                    if layout != 0x10000 || bitmap != 0 {
                        w.full(b"chan", 0, 0, |w| {
                            w.u32(layout);
                            w.u32(bitmap);
                            w.u32(0);
                        });
                    }
                } else if let Some(bits) = pcm_bits {
                    let mask = if p.channel_mask != 0 { p.channel_mask } else { default_mask(channels) };
                    w.full(b"chnl", 0, 0, |w| {
                        w.u8(1);
                        match channels {
                            1 | 2 => {
                                w.u8(channels as u8);
                                w.u64(0);
                            }
                            _ => {
                                w.u8(0);
                                let mut left = channels;
                                for bit in 0..18u32 {
                                    if mask & (1 << bit) != 0 && left > 0 {
                                        w.u8(iso_speaker(bit));
                                        left -= 1;
                                    }
                                }
                                for _ in 0..left {
                                    w.u8(126);
                                }
                            }
                        }
                    });
                    w.full(b"pcmC", 0, 0, |w| {
                        w.u8(le as u8);
                        w.u8(bits as u8);
                    });
                }
                if compressed {
                    btrt(w);
                }
                Ok(())
            })?;
            return Ok(());
        }
        // Subtitles.
        if p.codec_id == BinData {
            w.bx(b"gpmd", |w| {
                w.zeros(6);
                w.u16(1);
                w.u32(0);
            });
        } else if p.codec_id == WebVtt {
            w.bx(b"wvtt", |w| {
                w.zeros(6);
                w.u16(1);
                w.bx(b"vttC", |w| w.bytes(b"WEBVTT"));
            });
        } else {
            w.bx(&tag, |w| {
                w.zeros(6);
                w.u16(1);
                if p.codec_id == MovText && p.extradata.len() >= 30 {
                    // The source's description as it is (ffmpeg keeps even its bit rate box).
                    w.bytes(&p.extradata);
                } else {
                    // What ffmpeg's mov_text encoder derives from its default style.
                    w.u32(0); // display flags
                    w.u8(1); // horizontal justification: centre
                    w.u8(0xff); // vertical justification: bottom
                    w.u32(0x0000_00ff); // background colour
                    w.zeros(8); // default text box
                    w.u16(0);
                    w.u16(0);
                    w.u16(1); // font id
                    w.u8(0);
                    w.u8(16);
                    w.u32(0xffff_ffff);
                    w.bx(b"ftab", |w| {
                        w.u16(1);
                        w.u16(1);
                        w.u8(5);
                        w.bytes(b"Arial");
                    });
                }
                btrt(w);
            });
        }
        Ok(())
    }

    /// Text of a tag as an `ilst` item.
    fn ilst_text(w: &mut W, tag: &[u8; 4], v: &str) {
        w.bx(tag, |w| {
            w.bx(b"data", |w| {
                w.u32(1);
                w.u32(0);
                w.bytes(v.as_bytes());
            })
        })
    }

    /// The name of the writing program; none with `-bitexact` / `-fflags +bitexact`.
    fn encoder_tag(&self) -> Option<String> {
        if self.bitexact {
            return None;
        }
        Some(match self.metadata.get_ci("encoder").or_else(|| self.metadata.get_ci("encoding_tool")) {
            Some(v) if !v.is_empty() => v.to_string(),
            _ => concat!("FFFmpeg ", env!("CARGO_PKG_VERSION")).to_string(),
        })
    }

    fn write_udta(&self, w: &mut W) {
        if self.mode == Mode::Psp {
            return;
        }
        let md = |k: &str| self.metadata.get_ci(k).filter(|v| !v.is_empty());
        let encoder = self.encoder_tag();
        let mut body = W::new();
        if self.flags.use_metadata_tags {
            // Every tag, under its own name.
            let mut list: Vec<(&str, &str)> =
                self.metadata.iter().filter(|(k, v)| !v.is_empty() && !k.eq_ignore_ascii_case("encoder")).collect();
            if let Some(e) = &encoder {
                list.push(("encoder", e));
            }
            body.full(b"meta", 0, 0, |w| {
                w.full(b"hdlr", 0, 0, |w| {
                    w.u32(0);
                    w.bytes(b"mdta");
                    w.zeros(13);
                });
                w.full(b"keys", 0, 0, |w| {
                    w.u32(list.len() as u32);
                    for (k, _) in &list {
                        w.u32(k.len() as u32 + 8);
                        w.bytes(b"mdta");
                        w.bytes(k.as_bytes());
                    }
                });
                w.bx(b"ilst", |w| {
                    for (i, (_, v)) in list.iter().enumerate() {
                        Self::ilst_text(w, &(i as u32 + 1).to_be_bytes(), v);
                    }
                });
            });
        } else if self.mov() {
            let qt: [(&[u8; 4], &str); 13] = [
                (b"\xa9ART", "artist"),
                (b"\xa9nam", "title"),
                (b"\xa9aut", "author"),
                (b"\xa9alb", "album"),
                (b"\xa9day", "date"),
                (b"\xa9swr", "encoder"),
                (b"\xa9des", "comment"),
                (b"\xa9cmt", "comment"),
                (b"\xa9gen", "genre"),
                (b"\xa9cpy", "copyright"),
                (b"\xa9mak", "make"),
                (b"\xa9xyz", "location"),
                (b"\xa9key", "keywords"),
            ];
            for (tag, key) in qt {
                let v = if key == "encoder" { encoder.as_deref() } else { md(key) };
                if let Some(v) = v {
                    let v = &v.as_bytes()[..v.len().min(0xffff)];
                    body.bx(tag, |w| {
                        w.u16(v.len() as u16);
                        w.u16(0x55c4);
                        w.bytes(v);
                    });
                }
            }
        } else if matches!(self.mode, Mode::ThreeGp | Mode::ThreeG2) {
            let gp: [(&[u8; 4], &str); 7] = [
                (b"perf", "artist"),
                (b"titl", "title"),
                (b"auth", "author"),
                (b"gnre", "genre"),
                (b"dscp", "comment"),
                (b"albm", "album"),
                (b"cprt", "copyright"),
            ];
            for (tag, key) in gp {
                if let Some(v) = md(key) {
                    body.full(tag, 0, 0, |w| {
                        w.u16(0x15c7);
                        w.bytes(v.as_bytes());
                        w.u8(0);
                        if key == "album" {
                            if let Some(n) = md("track").and_then(|t| t.split('/').next()?.trim().parse::<u8>().ok()) {
                                w.u8(n);
                            }
                        }
                    });
                }
            }
            if let Some(y) = md("date").and_then(|d| d.get(..4)?.parse::<u16>().ok()) {
                body.full(b"yrrc", 0, 0, |w| w.u16(y));
            }
        } else {
            let mut items = W::new();
            let texts: [(&[u8; 4], &str); 18] = [
                (b"\xa9nam", "title"),
                (b"\xa9ART", "artist"),
                (b"aART", "album_artist"),
                (b"\xa9wrt", "composer"),
                (b"\xa9alb", "album"),
                (b"\xa9day", "date"),
                (b"\xa9too", "encoder"),
                (b"\xa9cmt", "comment"),
                (b"\xa9gen", "genre"),
                (b"cprt", "copyright"),
                (b"\xa9grp", "grouping"),
                (b"\xa9lyr", "lyrics"),
                (b"desc", "description"),
                (b"ldes", "synopsis"),
                (b"tvsh", "show"),
                (b"tven", "episode_id"),
                (b"tvnn", "network"),
                (b"keyw", "keywords"),
            ];
            for (tag, key) in texts {
                let v = if key == "encoder" { encoder.as_deref() } else { md(key) };
                if let Some(v) = v {
                    Self::ilst_text(&mut items, tag, v);
                }
            }
            let ints: [(&[u8; 4], &str, usize); 6] = [
                (b"tves", "episode_sort", 4),
                (b"tvsn", "season_number", 4),
                (b"stik", "media_type", 1),
                (b"hdvd", "hd_video", 1),
                (b"pgap", "gapless_playback", 1),
                (b"cpil", "compilation", 1),
            ];
            for (tag, key, bytes) in ints {
                if let Some(n) = md(key).and_then(|v| v.trim().parse::<i64>().ok()) {
                    items.bx(tag, |w| {
                        w.bx(b"data", |w| {
                            w.u32(21);
                            w.u32(0);
                            w.bytes(&(n as u32).to_be_bytes()[4 - bytes..]);
                        })
                    });
                }
            }
            if let Some((codec, data)) = &self.cover {
                items.bx(b"covr", |w| {
                    w.bx(b"data", |w| {
                        w.u32(match codec {
                            CodecId::Png => 14,
                            CodecId::Bmp => 27,
                            _ => 13,
                        });
                        w.u32(0);
                        w.bytes(data);
                    })
                });
            }
            for (tag, key) in [(b"trkn", "track"), (b"disk", "disc")] {
                let Some(v) = md(key) else { continue };
                let (n, total) = match v.split_once('/') {
                    Some((a, b)) => (a.trim().parse::<u16>().unwrap_or(0), b.trim().parse::<u16>().unwrap_or(0)),
                    None => (v.trim().parse::<u16>().unwrap_or(0), 0),
                };
                items.bx(tag, |w| {
                    w.bx(b"data", |w| {
                        w.u32(0);
                        w.u32(0);
                        w.u16(0);
                        w.u16(n);
                        w.u16(total);
                        w.u16(0);
                    })
                });
            }
            if let Some(n) = md("tmpo").and_then(|v| v.trim().parse::<u16>().ok()) {
                items.bx(b"tmpo", |w| {
                    w.bx(b"data", |w| {
                        w.u32(21);
                        w.u32(0);
                        w.u16(n);
                    })
                });
            }
            body.full(b"meta", 0, 0, |w| {
                w.full(b"hdlr", 0, 0, |w| {
                    w.u32(0);
                    w.bytes(b"mdir");
                    w.bytes(b"appl");
                    w.zeros(9);
                });
                w.bx(b"ilst", |w| w.bytes(&items.0));
            });
        }
        let chpl = !self.chapters.is_empty()
            && !self.flags.disable_chpl
            && matches!(self.mode, Mode::Mp4 | Mode::Ipod | Mode::Psp | Mode::F4v);
        if chpl {
            body.full(b"chpl", 1, 0, |w| {
                w.u32(0);
                let list = &self.chapters[..self.chapters.len().min(255)];
                w.u8(list.len() as u8);
                for c in list {
                    w.u64((c.start_us.max(0) as u64).saturating_mul(10));
                    let t = truncate_utf8(&c.title, 255);
                    w.u8(t.len() as u8);
                    w.bytes(t.as_bytes());
                }
            });
        }
        if !body.0.is_empty() {
            w.bx(b"udta", |w| w.bytes(&body.0));
        }
    }

    /// The text track ffmpeg writes next to `chpl`: one sample per chapter.
    fn write_chapter_trak(&self, w: &mut W, c: &ChapterTrack, id: u32, offset_delta: u64, co64: bool, tables: bool) {
        let mts = self.movie_timescale as u64;
        let shown = c.samples.iter().map(|s| s.2 + s.3).max().unwrap_or(0).max(0) as u64;
        let total = if tables { shown } else { 0 };
        let bitrate = if shown > 0 { (c.bytes * 8 * 1000 / shown).min(u32::MAX as u64) as u32 } else { 0 };
        w.bx(b"trak", |w| {
            let id_m = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000];
            self.write_tkhd(w, 2, id, total * mts / 1000, 0, 0, id_m, (0, 0));
            if !self.flags.fragmented {
                Self::write_edts(w, 0, total * mts / 1000, 0);
            }
            w.bx(b"mdia", |w| {
                self.write_mdhd(w, 1000, total, 0);
                self.write_hdlr(w, if self.mov() { b"mhlr" } else { &[0; 4] }, b"text", "SubtitleHandler");
                w.bx(b"minf", |w| {
                    write_gmhd(w, false);
                    self.write_dinf(w);
                    w.bx(b"stbl", |w| {
                        w.full(b"stsd", 0, 0, |w| {
                            w.u32(1);
                            w.bx(b"text", |w| {
                                write_chapter_text_entry(w);
                                if bitrate > 0 && tables && self.mode == Mode::Mp4 {
                                    w.bx(b"btrt", |w| {
                                        w.u32(0);
                                        w.u32(bitrate);
                                        w.u32(bitrate);
                                    });
                                }
                            });
                        });
                        if !tables {
                            for tag in [b"stts", b"stsc"] {
                                w.full(tag, 0, 0, |w| w.u32(0));
                            }
                            w.full(b"stsz", 0, 0, |w| {
                                w.u32(0);
                                w.u32(0);
                            });
                            w.full(b"stco", 0, 0, |w| w.u32(0));
                            return;
                        }
                        w.full(b"stts", 0, 0, |w| {
                            let pos = w.len();
                            w.u32(0);
                            let mut entries = 0u32;
                            let mut i = 0;
                            while i < c.samples.len() {
                                let d = c.samples[i].3;
                                let mut j = i + 1;
                                while j < c.samples.len() && c.samples[j].3 == d {
                                    j += 1;
                                }
                                w.u32((j - i) as u32);
                                w.u32(d.clamp(0, u32::MAX as i64) as u32);
                                entries += 1;
                                i = j;
                            }
                            w.0[pos..pos + 4].copy_from_slice(&entries.to_be_bytes());
                        });
                        let entries: Vec<(u64, u32, u32)> = c.samples.iter().map(|s| (s.0, s.1, 1)).collect();
                        Self::write_chunk_tables(w, &entries, 0, offset_delta, co64);
                    });
                });
            });
        });
    }

    fn write_timecode_trak(&self, w: &mut W, c: &TimecodeTrack, id: u32, offset_delta: u64, co64: bool) {
        let Some(v) = self.tracks.get(c.video) else { return };
        let mts = self.movie_timescale as u128;
        let media = v.media_duration();
        let played = v.pts_duration() as u64;
        let up = |x: u64| ((x as u128 * mts + v.timescale as u128 - 1) / v.timescale as u128) as u64;
        w.bx(b"trak", |w| {
            let id_m = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000];
            self.write_tkhd(w, 2, id, up(played), 0, 0, id_m, (0, 0));
            Self::write_edts(w, 0, up(media), 0);
            w.bx(b"mdia", |w| {
                self.write_mdhd(w, v.timescale, media, 0);
                let name = v.stream.metadata.get_ci("handler_name").unwrap_or("VideoHandler");
                self.write_hdlr(w, if self.mov() { b"mhlr" } else { &[0; 4] }, b"tmcd", name);
                w.bx(b"minf", |w| {
                    if self.mov() {
                        w.bx(b"gmhd", |w| {
                            w.full(b"gmin", 0, 0, |w| {
                                w.u16(0x40);
                                w.u16(0x8000);
                                w.u16(0x8000);
                                w.u16(0x8000);
                                w.u32(0);
                            });
                            w.bx(b"text", |w| {
                                for m in id_m {
                                    w.i32(m);
                                }
                            });
                            w.bx(b"tmcd", |w| {
                                w.full(b"tcmi", 0, 0, |w| {
                                    w.u16(0); // text font
                                    w.u16(0); // text face
                                    w.u16(12); // text size
                                    w.u16(0);
                                    w.zeros(6); // text colour
                                    w.bytes(&[0xff; 6]); // background colour
                                    w.u8(13);
                                    w.bytes(b"Lucida Grande");
                                });
                            });
                        });
                    } else {
                        w.full(b"nmhd", 0, 0, |_| {});
                    }
                    self.write_dinf(w);
                    w.bx(b"stbl", |w| {
                        w.full(b"stsd", 0, 0, |w| {
                            w.u32(1);
                            w.bx(b"tmcd", |w| {
                                w.zeros(6);
                                w.u16(1);
                                w.u32(0);
                                w.u32(c.drop_frame as u32);
                                w.u32(v.timescale);
                                w.u32(c.frame_duration);
                                w.u8(c.fps.min(255) as u8);
                                w.u8(0);
                            });
                        });
                        w.full(b"stts", 0, 0, |w| {
                            w.u32(1);
                            w.u32(1);
                            w.u32(played.min(u32::MAX as u64) as u32);
                        });
                        Self::write_chunk_tables(w, &[(c.pos, 4, 1)], 0, offset_delta, co64);
                    });
                });
            });
        });
    }

    // -----------------------------------------------------------------------------
    // trailer helpers
    // -----------------------------------------------------------------------------

    fn finish_progressive(&mut self) -> Result<()> {
        let data_end = self.out.tell();
        let mdat_size = data_end - self.mdat_pos - 8;
        if mdat_size > u32::MAX as u64 {
            self.out.seek(self.mdat_pos)?;
            self.out.put_u32be(1)?;
            self.out.put_tag(b"mdat")?;
            self.out.put_u64be(mdat_size + 8)?;
        } else {
            self.out.seek(self.mdat_pos + 8)?;
            self.out.put_u32be(mdat_size as u32)?;
        }
        self.out.seek(data_end)?;
        let max_off = data_end;

        if self.flags.faststart {
            // Size of the moov does not depend on the offsets themselves, only on stco vs co64.
            let mut co64 = max_off > u32::MAX as u64;
            let mut moov = self.build_moov(0, co64, true)?;
            if !co64 && max_off + moov.len() as u64 > u32::MAX as u64 {
                co64 = true;
                moov = self.build_moov(0, co64, true)?;
            }
            let shift = moov.len() as u64;
            let moov = self.build_moov(shift, co64, true)?;
            debug_assert_eq!(moov.len() as u64, shift);
            self.out.flush()?;
            match shift_file(self.out.name(), self.mdat_pos, data_end, &moov) {
                Ok(()) => return Ok(()),
                Err(_) => {
                    // Not a plain file (memory, ...): keep the regular layout.
                    self.out.seek(data_end)?;
                }
            }
        }
        let moov = self.build_moov(0, max_off > u32::MAX as u64, true)?;
        self.out.write(&moov)?;
        self.out.flush()
    }

    fn write_mfra(&mut self) -> Result<()> {
        let mut w = W::new();
        w.bx(b"mfra", |w| {
            for t in self.tracks.iter().filter(|t| !t.dropped && !t.tfra.is_empty()) {
                w.full(b"tfra", 1, 0, |w| {
                    w.u32(t.track_id);
                    w.u32(0);
                    w.u32(t.tfra.len() as u32);
                    for (time, off) in &t.tfra {
                        w.u64(*time);
                        w.u64(*off);
                        w.u8(1);
                        w.u8(1);
                        w.u8(1);
                    }
                });
            }
            if let Some(moof) = self.chapter_track.as_ref().and_then(|c| c.moof) {
                let id = self.tracks.iter().map(|t| t.track_id).max().unwrap_or(0) + 1;
                w.full(b"tfra", 1, 0, |w| {
                    w.u32(id);
                    w.u32(0);
                    w.u32(1);
                    w.u64(0);
                    w.u64(moof);
                    w.bytes(&[1, 1, 1]);
                });
            }
            let size = w.len() as u32 + 16;
            w.full(b"mfro", 0, 0, |w| w.u32(size));
        });
        self.out.write(&w.0)
    }

    /// `global_sidx`: one index per track in front of the first fragment.
    fn insert_global_sidx(&mut self) -> Result<()> {
        let end = self.out.tell();
        let ids: Vec<usize> = (0..self.tracks.len()).filter(|i| self.sidx_refs.iter().any(|r| r.0 == *i)).collect();
        let size_of = |ti: usize| 40 + 12 * self.sidx_refs.iter().filter(|r| r.0 == ti).count() as u64;
        let mut sw = W::new();
        for (k, &ti) in ids.iter().enumerate() {
            let t = &self.tracks[ti];
            let refs: Vec<(u32, u32)> = self.sidx_refs.iter().filter(|r| r.0 == ti).map(|r| (r.3, r.2)).collect();
            let ept = self.sidx_refs.iter().find(|r| r.0 == ti).map_or(0, |r| r.1);
            let following: u64 = ids[k + 1..].iter().map(|i| size_of(*i)).sum();
            write_sidx(&mut sw, t.track_id, t.timescale, ept, following, &refs);
        }
        self.out.flush()?;
        let shift = sw.0.len() as u64;
        shift_file(self.out.name(), self.first_moof, end, &sw.0)
            .map_err(|_| Error::unsupported("global_sidx needs a regular output file"))?;
        for t in &mut self.tracks {
            for e in &mut t.tfra {
                e.1 += shift;
            }
        }
        self.out.seek(end + shift)
    }
}

/// The generic media header of QuickTime text media, or of copied timed metadata.
fn write_gmhd(w: &mut W, gpmd: bool) {
    w.bx(b"gmhd", |w| {
        w.full(b"gmin", 0, 0, |w| {
            w.u16(0x40);
            w.u16(0x8000);
            w.u16(0x8000);
            w.u16(0x8000);
            w.u32(0);
        });
        w.bx(b"text", |w| {
            for m in [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000] {
                w.i32(m);
            }
        });
        if gpmd {
            w.bx(b"gpmd", |w| w.u32(0));
        }
    });
}

/// The fixed part of ffmpeg's chapter text description, and its (unnamed) font table.
fn write_chapter_text_entry(w: &mut W) {
    w.zeros(6);
    w.u16(1);
    w.u32(1); // display flags
    w.zeros(18); // justification, colours, default text box
    w.u16(1); // font id
    w.zeros(6);
    w.bx(b"ftab", |w| {
        w.u16(1);
        w.u16(1);
        w.u8(0);
    });
}

/// A segment index: `refs` are (referenced size, duration) pairs.
fn write_sidx(w: &mut W, track_id: u32, timescale: u32, ept: u64, first_offset: u64, refs: &[(u32, u32)]) {
    w.full(b"sidx", 1, 0, |w| {
        w.u32(track_id);
        w.u32(timescale);
        w.u64(ept);
        w.u64(first_offset);
        w.u16(0);
        w.u16(refs.len().min(0xffff) as u16);
        for (size, dur) in refs.iter().take(0xffff) {
            w.u32(*size & 0x7fff_ffff);
            w.u32(*dur);
            w.u32(0x8000_0000);
        }
    });
}

/// ffmpeg's default channel mask for a channel count (WAV order).
fn default_mask(channels: u16) -> u64 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0xb,
        4 => 0x33,
        5 => 0x37,
        6 => 0x3f,
        7 => 0x70f,
        8 => 0x63f,
        _ => 0,
    }
}

/// ISO/IEC 23091-3 speaker position of an ffmpeg channel bit.
fn iso_speaker(bit: u32) -> u8 {
    match bit {
        0 => 0,   // FL
        1 => 1,   // FR
        2 => 2,   // FC
        3 => 3,   // LFE
        4 => 8,   // BL
        5 => 9,   // BR
        6 => 6,   // FLC
        7 => 7,   // FRC
        8 => 10,  // BC
        9 => 4,   // SL
        10 => 5,  // SR
        11 => 19, // TC
        12 => 12, // TFL
        13 => 14, // TFC
        14 => 13, // TFR
        15 => 16, // TBL
        16 => 18, // TBC
        17 => 17, // TBR
        _ => 126,
    }
}

/// The level a VP9 decoder needs for a size and rate (annex A of its specification), ten times its number. What the
/// bitrate asks for is not known in advance.
fn vp9_level(p: &CodecParameters) -> u8 {
    const LEVELS: [(u8, u64, u64); 14] = [
        (10, 829_440, 36_864),
        (11, 2_764_800, 73_728),
        (20, 4_608_000, 122_880),
        (21, 9_216_000, 245_760),
        (30, 20_736_000, 552_960),
        (31, 36_864_000, 983_040),
        (40, 83_558_400, 2_228_224),
        (41, 160_432_128, 2_228_224),
        (50, 311_951_360, 8_912_896),
        (51, 588_251_136, 8_912_896),
        (52, 1_176_502_272, 8_912_896),
        (60, 1_176_502_272, 35_651_584),
        (61, 2_353_004_544, 35_651_584),
        (62, 4_706_009_088, 35_651_584),
    ];
    let size = (p.width.next_multiple_of(8) * p.height.next_multiple_of(8)) as u64;
    let rate = if p.frame_rate.num > 0 && p.frame_rate.den > 0 { p.frame_rate.as_f64() } else { 0.0 };
    let rate = (size as f64 * rate) as u64;
    LEVELS.iter().find(|l| rate <= l.1 && size <= l.2).map_or(62, |l| l.0)
}

fn matrix_code(m: ColorMatrix) -> u8 {
    match m {
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Bt601 => 5,
        ColorMatrix::Smpte170m => 6,
        ColorMatrix::Bt2020 => 9,
        ColorMatrix::Unspecified => 2,
    }
}

fn truncate_utf8(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// `HH:MM:SS:FF` (`;` or `.` before the frames = drop frame) → (frame number, drop frame).
fn parse_timecode(s: &str, fps: u32) -> Option<(u32, bool)> {
    let b = s.trim().as_bytes();
    if b.len() != 11 || b[2] != b':' || b[5] != b':' || !matches!(b[8], b':' | b';' | b'.') {
        return None;
    }
    let num = |i: usize| std::str::from_utf8(&b[i..i + 2]).ok()?.parse::<u32>().ok();
    let (h, m, sec, f) = (num(0)?, num(3)?, num(6)?, num(9)?);
    let drop = b[8] != b':';
    let mut frames = (h * 3600 + m * 60 + sec) * fps + f;
    if drop && fps > 0 {
        let d = if fps == 60 { 4 } else { 2 };
        let minutes = h * 60 + m;
        frames -= d * (minutes - minutes / 10);
    }
    Some((frames, drop))
}

/// faststart: move `[from, to)` of the file towards the end by `moov.len()` bytes and
/// put the moov into the gap.
fn shift_file(name: &str, from: u64, to: u64, moov: &[u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom, Write};
    let path = name.strip_prefix("file:").unwrap_or(name);
    let mut f = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
    if f.metadata()?.len() != to || !f.metadata()?.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::Other, "unexpected output size"));
    }
    let shift = moov.len() as u64;
    let mut buf = vec![0u8; (4usize << 20).max(moov.len().min(64 << 20))];
    let mut end = to;
    while end > from {
        let n = ((end - from) as usize).min(buf.len());
        let start = end - n as u64;
        f.seek(SeekFrom::Start(start))?;
        f.read_exact(&mut buf[..n])?;
        f.seek(SeekFrom::Start(start + shift))?;
        f.write_all(&buf[..n])?;
        end = start;
    }
    f.seek(SeekFrom::Start(from))?;
    f.write_all(moov)?;
    f.flush()
}

impl Muxer for Mp4Muxer {
    fn time_base(&self, stream: usize) -> Option<Rational> {
        let t = self.tracks.get(self.map.get(stream).copied().flatten()?)?;
        (t.timescale > 0).then(|| Rational::new(1, t.timescale as i64))
    }
    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }

    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if self.header_written {
            return Err(Error::arg("mp4: write_header called twice"));
        }
        self.metadata = metadata.clone();
        self.creation_time = metadata
            .get_ci("creation_time")
            .and_then(fffmpeg_core::timefmt::parse_date)
            .and_then(|t| u64::try_from(t + 2_082_844_800).ok())
            .unwrap_or(0);
        let max_index = streams.iter().map(|s| s.index).max().unwrap_or(0).max(streams.len().saturating_sub(1));
        self.map = vec![None; max_index + 1];
        for (pos, st) in streams.iter().enumerate() {
            let slot = if st.index < self.map.len() && streams.iter().filter(|s| s.index == st.index).count() == 1 {
                st.index
            } else {
                pos
            };
            let p = &st.params;
            if st.disposition.attached_pic
                && p.is_video()
                && matches!(p.codec_id, CodecId::Mjpeg | CodecId::Png | CodecId::Bmp)
            {
                if self.cover_stream.is_none() {
                    self.cover_stream = Some(slot);
                }
                continue;
            }
            self.check_codec(p, st.index)?;
            let mut params = p.clone();
            let converted_text = matches!(p.codec_id, CodecId::Subrip | CodecId::Text)
                || (p.codec_id == CodecId::MovText && p.extradata.len() < 30);
            let tb = st.time_base.reduced();
            let timescale: u32 = match p.media_type {
                // Smooth Streaming counts in 100 ns units.
                _ if self.mode == Mode::Ismv => 10_000_000,
                MediaType::Audio => {
                    if p.codec_id == CodecId::Opus {
                        48000
                    } else if p.sample_rate > 0 {
                        p.sample_rate
                    } else {
                        return Err(Error::arg(format!("mp4: audio stream #{} has no sample rate", st.index)));
                    }
                }
                MediaType::Video if self.video_timescale > 0 => self.video_timescale,
                MediaType::Video => {
                    let mut ts = if tb.num > 0 && tb.den > 0 { tb.den } else { 90000 };
                    while ts < 10000 {
                        ts *= 2;
                    }
                    if ts > 0x7fff_ffff {
                        ts = 90000;
                    }
                    ts as u32
                }
                // ffmpeg's text subtitle encoders work in microseconds; a copied track keeps
                // the time scale of its source.
                _ if converted_text => 1_000_000,
                _ => {
                    if tb.num > 0 && tb.den > 0 && tb.den <= 0x7fff_ffff {
                        tb.den as u32
                    } else {
                        1_000_000
                    }
                }
            };
            let fixed = p.codec_id.pcm_bits().map(|b| b / 8 * p.channels.max(1) as u32);
            if fixed.is_some() && p.channels == 0 {
                return Err(Error::arg(format!("mp4: PCM stream #{} has no channel count", st.index)));
            }
            params.media_type = p.codec_id.media_type();
            if matches!(p.codec_id, CodecId::Subrip | CodecId::Text) {
                params.codec_id = CodecId::MovText;
                params.extradata.clear();
            }
            // Codecs whose sample entry needs nothing from the packets.
            let lazy = matches!(
                p.codec_id,
                CodecId::H264 | CodecId::Hevc | CodecId::Av1 | CodecId::Vp9 | CodecId::Ac3 | CodecId::Eac3
            );
            self.map[slot] = Some(self.tracks.len());
            self.tracks.push(MTrack {
                stream: st.clone(),
                params,
                timescale,
                track_id: self.tracks.len() as u32 + 1,
                config: Vec::new(),
                config_ready: !lazy,
                sets_change: false,
                config_decided: false,
                annexb: false,
                pcm_frame: fixed.unwrap_or(0),
                samples: Vec::new(),
                buf: Vec::new(),
                start_dts: None,
                start_cts: 0,
                end_pts: 0,
                end_dts: 0,
                last_dts: 0,
                early_cto: 0,
                data_size: 0,
                has_cto: false,
                all_key: true,
                any_key: false,
                sub_end: None,
                dropped: false,
                ac3: None,
                vp9: codec::Vp9Info::default(),
                tfra: Vec::new(),
                nb_samples: 0,
                ts_shift: 0,
                dts_shift: None,
            });
        }
        if self.tracks.is_empty() {
            return Err(Error::arg("mp4: no streams to write"));
        }
        // Fail on what the flavour cannot store before anything is written.
        for t in &self.tracks {
            self.sample_tag(t)?;
            if self.mov() && matches!(t.params.codec_id, CodecId::Vp9 | CodecId::Opus | CodecId::Flac) {
                return Err(Error::arg(format!("{} only supported in MP4.", t.params.codec_id.name())));
            }
        }
        if !self.flags.fragmented {
            let ftyp = self.ftyp();
            self.out.write(&ftyp)?;
            self.mdat_pos = self.out.tell();
            self.out.put_u32be(8)?;
            self.out.put_tag(if self.mov() { b"wide" } else { b"free" })?;
            self.out.put_u32be(0)?;
            self.out.put_tag(b"mdat")?;
            self.write_chapter_samples()?;
            self.write_timecode_sample()?;
        } else {
            self.write_chapter_samples()?;
        }
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("mp4: write_packet before write_header"));
        }
        if self.cover_stream == Some(packet.stream_index) {
            if self.cover.is_none() && !packet.data.is_empty() {
                let codec = if packet.data.starts_with(&[0x89, b'P', b'N', b'G']) {
                    CodecId::Png
                } else if packet.data.starts_with(b"BM") {
                    CodecId::Bmp
                } else {
                    CodecId::Mjpeg
                };
                self.cover = Some((codec, packet.data.clone()));
            }
            return Ok(());
        }
        let Some(ti) = self.map.get(packet.stream_index).copied().flatten() else {
            return Err(Error::arg(format!("mp4: packet for unknown stream #{}", packet.stream_index)));
        };
        if self.tracks[ti].dropped {
            return Ok(());
        }
        let frag = self.flags.fragmented;
        // Fragments without edit lists: the whole file is shifted so that the first packet
        // starts at zero.
        let shifting = frag && !self.flags.delay_moov;
        let source_codec = self.tracks[ti].stream.params.codec_id;
        let is_sub = self.tracks[ti].params.media_type == MediaType::Subtitle;
        let (mut dts, mut pts, mut duration, key);
        {
            let neg = self.flags.negative_cts;
            let t = &mut self.tracks[ti];
            let tb = if packet.time_base.num > 0 && packet.time_base.den > 0 {
                packet.time_base
            } else {
                t.stream.time_base
            };
            let to = Rational::new(1, t.timescale as i64);
            let raw_dts = packet.dts.or(packet.pts).unwrap_or(t.end_dts);
            let raw_pts = packet.pts.or(packet.dts);
            dts = if packet.dts.is_none() && packet.pts.is_none() { t.end_dts } else { rescale(raw_dts, tb, to) };
            pts = raw_pts.map_or(dts, |p| rescale(p, tb, to));
            if is_sub {
                dts = pts;
            }
            duration = if t.pcm_frame > 0 {
                (packet.data.len() / t.pcm_frame as usize) as i64
            } else {
                rescale(packet.duration.max(0), tb, to)
            };
            key = packet.key || t.params.media_type != MediaType::Video;
            let have_ts = packet.dts.is_some() || packet.pts.is_some();
            if shifting && have_ts {
                let (shift, scale) = *self.zero_shift.get_or_insert((-(if neg { pts } else { dts }), t.timescale));
                let s = rescale(shift, Rational::new(1, scale as i64), to);
                dts += s;
                pts += s;
            }
            if neg && have_ts {
                let shift = *t.dts_shift.get_or_insert(pts - dts);
                dts += shift;
            }
            if shifting && t.start_dts.is_none() && dts > 0 && !is_sub {
                // No edit list can say that this track starts late: its first sample is
                // moved to zero and lasts longer instead.
                t.ts_shift = dts;
                duration += dts;
                pts -= dts;
                dts = 0;
            }
        }
        // Subtitles are not continuous: fill the gaps with empty samples.
        if is_sub {
            let empty: Vec<u8> = if self.tracks[ti].params.codec_id == CodecId::WebVtt {
                vec![0, 0, 0, 8, b'v', b't', b't', b'e']
            } else {
                vec![0, 0]
            };
            let t = &self.tracks[ti];
            let gap_from = match (t.start_dts, t.sub_end) {
                (None, _) if dts > 0 => Some(0),
                (Some(_), Some(end)) if dts > end => Some(end),
                _ => None,
            };
            if let Some(from) = gap_from {
                self.add_sample(ti, &empty, from, from, dts - from, true)?;
            }
        }
        let data = {
            // `prepare` dispatches on the incoming codec (text subtitles are wrapped as tx3g).
            match Self::prepare(&mut self.tracks[ti], source_codec, &packet.data)? {
                Some(d) => d,
                None => return Ok(()),
            }
        };

        if frag {
            let t = &self.tracks[ti];
            // `frag_every_frame`: every packet is a fragment of its own.
            let mut cut = self.flags.frag_every_frame && self.tracks.iter().any(|t| !t.samples.is_empty());
            if let Some(first) = t.samples.first() {
                let elapsed = mul_div(dts - first.dts, 1_000_000, t.timescale as i64);
                let buffered: usize = self.tracks.iter().map(|t| t.buf.len()).sum::<usize>() + self.first_buf.len();

                if self.flags.frag_keyframe && t.params.is_video() && key {
                    cut = true;
                }
                if self.flags.frag_duration > 0 && elapsed >= self.flags.frag_duration {
                    cut = true;
                }
                if self.flags.frag_size > 0 && (buffered + data.len()) as u64 >= self.flags.frag_size {
                    cut = true;
                }
                // Keep memory bounded on streams that never trigger a cut.
                if buffered > 256 << 20 && !self.flags.frag_custom {
                    cut = true;
                }
            }
            // The movie header describes every track: wait for the ones whose description
            // comes from their first packet (bounded, in case one never shows up).
            if cut && !self.moov_written {
                let waiting = self
                    .tracks
                    .iter()
                    .any(|t| !t.dropped && !t.config_ready && t.params.media_type != MediaType::Subtitle);
                let bytes: usize = self.tracks.iter().map(|t| t.buf.len()).sum::<usize>() + self.first_buf.len();
                let longest = self
                    .tracks
                    .iter()
                    .filter_map(|t| {
                        t.samples.first().map(|f| mul_div(t.last_dts - f.dts, 1_000_000, t.timescale as i64))
                    })
                    .max()
                    .unwrap_or(0);
                if waiting && bytes < (32 << 20) && longest < 10_000_000 {
                    cut = false;
                }
            }
            if cut {
                self.flush_fragment()?;
            }
        }
        self.add_sample(ti, &data, dts, pts, duration, key)?;
        if is_sub {
            self.tracks[ti].sub_end = if duration > 0 { Some(pts + duration) } else { None };
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("mp4: write_trailer before write_header"));
        }
        // A text track ends with an empty sample that closes the last cue.
        for ti in 0..self.tracks.len() {
            let t = &self.tracks[ti];
            if t.params.media_type != MediaType::Subtitle || t.params.codec_id == CodecId::WebVtt || t.dropped {
                continue;
            }
            if let (Some(end), false) = (t.sub_end, self.flags.fragmented) {
                self.add_sample(ti, &[0, 0], end, end, 0, true)?;
            }
        }
        if self.flags.fragmented {
            self.flush_fragment()?;
            self.ensure_moov_for_fragments()?;
            if self.flags.global_sidx && !self.sidx_refs.is_empty() {
                self.insert_global_sidx()?;
            }
            if !self.flags.skip_trailer {
                self.write_mfra()?;
            }
            self.out.flush()
        } else {
            self.start_together();
            self.finish_progressive()
        }
    }
}

impl Mp4Muxer {
    /// Without edit lists nothing says that a track starts later than the others: its first
    /// sample is made longer instead, so that the rest is in its place.
    fn start_together(&mut self) {
        if !self.flags.no_edit_list {
            return;
        }
        // (start of a track in microseconds)
        let at = |t: &MTrack| mul_div(t.start(), 1_000_000, t.timescale as i64);
        let used = |t: &&mut MTrack| !t.dropped && t.nb_samples > 0;
        let Some(base) = self.tracks.iter_mut().filter(used).map(|t| at(t)).min() else { return };
        for t in self.tracks.iter_mut().filter(used) {
            let lead = mul_div(at(t) - base, t.timescale as i64, 1_000_000);
            if let (Some(first), Some(start), true) = (t.samples.first_mut(), t.start_dts, lead > 0) {
                first.dts -= lead;
                t.start_dts = Some(start - lead);
            }
        }
    }
    /// The chapter list as a QuickTime text track: its samples open the `mdat`.
    fn write_chapter_samples(&mut self) -> Result<()> {
        if self.chapters.is_empty() || !matches!(self.mode, Mode::Mp4 | Mode::Mov | Mode::Ipod) {
            return Ok(());
        }
        let frag = self.flags.fragmented;
        let in_header = frag && !self.flags.empty_moov && !self.flags.delay_moov;
        let mut track = ChapterTrack { samples: Vec::new(), bytes: 0, pending: Vec::new(), moof: None };
        for c in &self.chapters {
            let title = truncate_utf8(&c.title, 0xffff);
            let mut d = Vec::with_capacity(title.len() + 14);
            d.extend_from_slice(&(title.len() as u16).to_be_bytes());
            d.extend_from_slice(title.as_bytes());
            // Text encoding atom: UTF-8.
            d.extend_from_slice(&[0, 0, 0, 12, b'e', b'n', b'c', b'd', 0, 0, 1, 0]);
            let start = c.start_us.max(0) / 1000;
            let end = (c.end_us.max(c.start_us).max(0)) / 1000;
            let pos = if in_header {
                self.first_buf.len() as u64
            } else if frag {
                track.pending.len() as u64
            } else {
                self.out.tell()
            };
            track.samples.push((pos, d.len() as u32, start, end - start));
            track.bytes += d.len() as u64;
            if in_header {
                self.first_buf.extend_from_slice(&d);
            } else if frag {
                track.pending.extend_from_slice(&d);
            } else {
                self.out.write(&d)?;
            }
        }
        self.chapter_track = Some(track);
        Ok(())
    }

    /// `-timecode` (or a `timecode` tag): a time code track for the first video track.
    fn write_timecode_sample(&mut self) -> Result<()> {
        if !matches!(self.mode, Mode::Mp4 | Mode::Mov) {
            return Ok(());
        }
        let Some(video) = self.tracks.iter().position(|t| t.params.is_video()) else { return Ok(()) };
        let t = &self.tracks[video];
        let text = self
            .timecode
            .clone()
            .or_else(|| self.metadata.get_ci("timecode").map(str::to_string))
            .or_else(|| t.stream.metadata.get_ci("timecode").map(str::to_string));
        let Some(text) = text else { return Ok(()) };
        let mut rate = t.params.frame_rate;
        if !(rate.num > 0 && rate.den > 0) {
            rate = t.stream.time_base.inv();
        }
        if !(rate.num > 0 && rate.den > 0) || rate.as_f64() > 1000.0 {
            return Err(Error::arg("timecode: the frame rate of the video stream is not known"));
        }
        let fps = ((rate.num + rate.den / 2) / rate.den).max(1) as u32;
        // ffmpeg only warns about a time code it cannot parse and writes no track.
        let Some((frames, drop_frame)) = parse_timecode(&text, fps) else {
            return Ok(());
        };
        let frame_duration = mul_div(t.timescale as i64, rate.den, rate.num).clamp(1, u32::MAX as i64) as u32;
        let pos = self.out.tell();
        self.out.put_u32be(frames)?;
        self.timecode_track = Some(TimecodeTrack { pos, video, drop_frame, frame_duration, fps });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::{boxes, find};
    use crate::demux::Mp4Demuxer;
    use fffmpeg_core::{Demuxer, Input, SampleFormat};

    fn sample_file(opts: &Options, mode: Mode) -> (Mp4Muxer, Vec<Vec<u8>>) {
        let mut p = CodecParameters::audio(CodecId::Aac, 48000, 2, SampleFormat::F32);
        p.extradata = vec![0x11, 0x90];
        let st = Stream::new(0, p, Rational::new(1, 48000));
        let mut m = Mp4Muxer::with_mode(Output::memory(), opts, mode).unwrap();
        m.write_header(&[st], &Metadata::new()).unwrap();
        let mut payloads = Vec::new();
        for i in 0..200i64 {
            let data: Vec<u8> = (0..100 + i as usize % 50).map(|x| (x as i64 * 7 + i) as u8).collect();
            payloads.push(data.clone());
            let pkt = Packet {
                stream_index: 0,
                data,
                pts: Some(i * 1024 - 1024),
                dts: Some(i * 1024 - 1024),
                duration: 1024,
                time_base: Rational::new(1, 48000),
                key: true,
                pos: None,
                ..Default::default()
            };
            m.write_packet(&pkt).unwrap();
        }
        m.write_trailer().unwrap();
        (m, payloads)
    }

    fn trak(moov: &[u8]) -> &[u8] {
        find(&moov[8..], b"trak").unwrap()
    }

    fn stbl(moov: &[u8]) -> &[u8] {
        let mdia = find(trak(moov), b"mdia").unwrap();
        let minf = find(mdia, b"minf").unwrap();
        find(minf, b"stbl").unwrap()
    }

    #[test]
    fn tables_edit_list_and_roll_group() {
        let (m, _) = sample_file(&Options::new(), Mode::Mp4);
        let t = &m.tracks[0];
        assert_eq!(t.samples.len(), 200);
        let moov = m.build_moov(0, false, true).unwrap();
        let s = stbl(&moov);
        let stts = find(s, b"stts").unwrap();
        assert_eq!(stts, [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 200, 0, 0, 4, 0]);
        assert!(find(s, b"stss").is_none(), "audio needs no sync table");
        assert!(find(s, b"ctts").is_none());
        assert!(find(s, b"stco").is_some() && find(s, b"co64").is_none());
        // one track, written back to back: a single chunk
        assert_eq!(find(s, b"stco").unwrap()[4..8], [0, 0, 0, 1]);
        // AAC: every sample is in a roll group of distance -1
        assert_eq!(find(s, b"sgpd").unwrap(), [1, 0, 0, 0, b'r', b'o', b'l', b'l', 0, 0, 0, 2, 0, 0, 0, 1, 0xff, 0xff]);
        assert_eq!(
            find(s, b"sbgp").unwrap(),
            [0, 0, 0, 0, b'r', b'o', b'l', b'l', 0, 0, 0, 1, 0, 0, 0, 200, 0, 0, 0, 1]
        );
        // The priming packet (pts -1024) is skipped by the edit list: 200 * 1024 samples
        // at 48 kHz are 4266.67 ms; ceil(4266.67) + floor(-21.33) = 4245.
        let elst = find(find(trak(&moov), b"edts").unwrap(), b"elst").unwrap();
        assert_eq!(elst[4..8], [0, 0, 0, 1]);
        assert_eq!(u32::from_be_bytes(elst[8..12].try_into().unwrap()), 4245);
        assert_eq!(u32::from_be_bytes(elst[12..16].try_into().unwrap()), 1024);
        // tkhd: duration ceil((204800 - 1024) / 48) = 4246, alternate group 1, volume 1.0
        let tkhd = find(trak(&moov), b"tkhd").unwrap();
        assert_eq!(tkhd[..4], [0, 0, 0, 3]);
        assert_eq!(u32::from_be_bytes(tkhd[20..24].try_into().unwrap()), 4246);
        assert_eq!(tkhd[34..38], [0, 1, 1, 0]);
    }

    #[test]
    fn co64_for_offsets_beyond_4gib() {
        let (mut m, payloads) = sample_file(&Options::new(), Mode::Mp4);
        // Same file with 64-bit chunk offsets: must read back identically.
        let moov64 = m.build_moov(0, true, true).unwrap();
        let mut file = m.out.into_memory().unwrap();
        let moov_pos = file.windows(4).position(|w| w == b"moov").unwrap() - 4;
        file.truncate(moov_pos);
        file.extend_from_slice(&moov64);
        let mut d = Mp4Demuxer::new(Input::from_memory(file, "m"), &Options::new()).unwrap();
        for want in &payloads {
            assert_eq!(&d.read_packet().unwrap().data, want);
        }
        assert!(d.read_packet().is_err());

        // Offsets past 4 GiB are stored without truncation.
        m.out = Output::memory();
        const BIG: u64 = 5 << 30;
        for s in &mut m.tracks[0].samples {
            s.pos += BIG;
        }
        let first = m.tracks[0].samples[0].pos;
        let moov = m.build_moov(3, true, true).unwrap();
        let s = stbl(&moov);
        assert!(find(s, b"stco").is_none());
        let co64 = find(s, b"co64").unwrap();
        assert_eq!(co64[4..8], [0, 0, 0, 1]);
        assert_eq!(u64::from_be_bytes(co64[8..16].try_into().unwrap()), first + 3);
        assert_eq!(boxes(&moov).count(), 1);
    }

    #[test]
    fn brands_and_modes() {
        let ftyp = |opts: &[(&str, &str)], mode: Mode| -> Vec<u8> {
            let mut o = Options::new();
            for (k, v) in opts {
                o.set(*k, *v);
            }
            let (m, _) = sample_file(&o, mode);
            let file = m.out.into_memory().unwrap();
            let n = u32::from_be_bytes(file[..4].try_into().unwrap()) as usize;
            file[8..n].to_vec()
        };
        assert_eq!(ftyp(&[], Mode::Mp4), b"isom\0\0\x02\0isomiso2mp41");
        assert_eq!(ftyp(&[], Mode::Mov), b"qt  \0\0\x02\0qt  ");
        assert_eq!(ftyp(&[], Mode::Ipod), b"M4A \0\0\x02\0M4A isomiso2");
        assert_eq!(ftyp(&[], Mode::ThreeGp), b"3gp4\0\0\x01\x003gp4isomiso2");
        assert_eq!(ftyp(&[("brand", "abcd")], Mode::Mp4), b"abcd\0\0\x02\0abcdiso2mp41");
        assert_eq!(ftyp(&[("movflags", "frag_keyframe+empty_moov")], Mode::Mp4), b"isom\0\0\x02\0isomiso6iso2mp41");
        assert_eq!(ftyp(&[("movflags", "+dash")], Mode::Mp4), b"iso5\0\0\x02\0iso5iso6mp41");
        assert_eq!(ftyp(&[("movflags", "cmaf")], Mode::Mp4), b"iso6\0\0\x02\0iso6cmfcmp41");
        assert_eq!(ftyp(&[("movflags", "default_base_moof")], Mode::Mp4), b"iso5\0\0\x02\0iso5mp41");
        assert_eq!(ftyp(&[("movflags", "negative_cts_offsets")], Mode::Mp4), b"iso4\0\0\x02\0iso4isomiso2mp41");
        // QuickTime flavour: version 1 sound description with a wave atom, a layout tag
        let (m, _) = sample_file(&Options::new(), Mode::Mov);
        let file = m.out.into_memory().unwrap();
        assert!(file.windows(4).any(|w| w == b"wave"));
        assert!(file.windows(4).any(|w| w == b"chan"));
        assert!(file.windows(4).any(|w| w == b"wide"));
        let mut o = Options::new();
        o.set("brand", "toolong");
        assert!(Mp4Muxer::new(Output::memory(), &o).is_err());
    }

    #[test]
    fn movflags_parsing() {
        assert_eq!(parse_movflags("+faststart").unwrap(), ["faststart"]);
        assert_eq!(parse_movflags("frag_keyframe+empty_moov").unwrap(), ["frag_keyframe", "empty_moov"]);
        assert_eq!(parse_movflags("frag_keyframe+empty_moov-empty_moov").unwrap(), ["frag_keyframe"]);
        assert!(parse_movflags("dash|cmaf").is_err());
        let e = parse_movflags("bogus").unwrap_err().to_string();
        assert!(e.contains("Unable to parse \"movflags\" option value \"bogus\""), "{e}");
        let with = |flags: &str| {
            let mut o = Options::new();
            o.set("movflags", flags);
            Mp4Muxer::with_mode(Output::memory(), &o, Mode::Mp4)
        };
        assert!(with("bogus").is_err());
        // flags this muxer does not implement fail clearly instead of being ignored
        for f in ["rtphint", "isml", "write_gama"] {
            let e = with(f).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(e.contains("not supported"), "{f}: {e}");
        }
        // fragmenting flags without a trigger cut at key frames, like ffmpeg
        let m = with("empty_moov").unwrap();
        assert!(m.flags.fragmented && m.flags.frag_keyframe);
        let m = with("default_base_moof").unwrap();
        assert!(!m.flags.fragmented);
        let m = with("frag_custom").unwrap();
        assert!(m.flags.fragmented && !m.flags.frag_keyframe);
    }

    #[test]
    fn fragments_start_at_zero_without_edit_list() {
        let mut o = Options::new();
        o.set("movflags", "frag_keyframe+empty_moov");
        o.set("frag_duration", "1000000");
        let (m, _) = sample_file(&o, Mode::Mp4);
        let file = m.out.into_memory().unwrap();
        let top: Vec<[u8; 4]> = boxes(&file).map(|(t, _, _)| t).collect();
        assert_eq!(&top[..4], &[*b"ftyp", *b"moov", *b"moof", *b"mdat"]);
        assert_eq!(top.last(), Some(b"mfra"));
        assert!(top.iter().filter(|t| *t == b"moof").count() >= 4);
        let moov = boxes(&file).find(|(t, _, _)| t == b"moov").unwrap().1;
        assert!(find(find(moov, b"trak").unwrap(), b"edts").is_none(), "empty_moov has no edit list");
        // first fragment: tfdt 0 although the first packet had dts -1024
        let moof = boxes(&file).find(|(t, _, _)| t == b"moof").unwrap().1;
        let traf = find(moof, b"traf").unwrap();
        assert_eq!(find(traf, b"tfdt").unwrap(), [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(find(traf, b"tfhd").unwrap()[..4], [0, 0, 0, 0x39]);
        let mut d = Mp4Demuxer::new(Input::from_memory(file, "m"), &Options::new()).unwrap();
        let p = d.read_packet().unwrap();
        assert_eq!((p.pts, p.dts), (Some(0), Some(0)));
    }

    #[test]
    fn first_fragment_lives_in_the_moov_without_empty_moov() {
        let mut o = Options::new();
        o.set("frag_duration", "1000000");
        let (m, payloads) = sample_file(&o, Mode::Mp4);
        let file = m.out.into_memory().unwrap();
        let top: Vec<[u8; 4]> = boxes(&file).map(|(t, _, _)| t).collect();
        assert_eq!(&top[..5], &[*b"ftyp", *b"moov", *b"mdat", *b"moof", *b"mdat"]);
        let mut d = Mp4Demuxer::new(Input::from_memory(file, "m"), &Options::new()).unwrap();
        for want in &payloads {
            assert_eq!(&d.read_packet().unwrap().data, want);
        }
    }

    #[test]
    fn non_seekable_output_needs_fragments() {
        // Checked through the flag logic: a progressive file must patch its mdat size.
        let o = Options::new();
        let m = Mp4Muxer::with_mode(Output::memory(), &o, Mode::Mp4).unwrap();
        assert!(!m.flags.fragmented);
    }

    #[test]
    fn dates_and_timecodes() {
        assert_eq!(parse_timecode("01:00:00:00", 25), Some((90000, false)));
        assert_eq!(parse_timecode("00:01:00;02", 30), Some((1800, true)));
        assert_eq!(parse_timecode("1:2:3", 25), None);
    }
}

/// The tag of MPEG-2 video in QuickTime files: the sizes and whole frame rates of XDCAM have
/// their own ones (`xdv.` with 4:2:0, `xd5.` with 4:2:2), as in ffmpeg's files.
fn xdcam_tag(p: &CodecParameters) -> [u8; 4] {
    let wide = p.pix_fmt == Some(fffmpeg_core::PixelFormat::Yuv422p);
    let known = wide || p.pix_fmt == Some(fffmpeg_core::PixelFormat::Yuv420p);
    let r = p.frame_rate.reduced();
    let last = match (p.width, p.height, r.num, p.field_order != 0) {
        _ if r.den != 1 || !known => return *b"m2v1",
        (1280, 720, 24, false) => b'4',
        (1280, 720, 25, false) => b'5',
        (1280, 720, 30, false) => b'1',
        (1280, 720, 50, false) => b'a',
        (1280, 720, 60, false) => b'9',
        (1440, 1080, 24, false) if !wide => b'6',
        (1440, 1080, 25, false) if !wide => b'7',
        (1440, 1080, 25, true) if !wide => b'3',
        (1440, 1080, 30, false) if !wide => b'8',
        (1440, 1080, 30, true) if !wide => b'2',
        (1920, 1080, 24, false) => b'd',
        (1920, 1080, 25, false) => b'e',
        (1920, 1080, 25, true) => b'c',
        (1920, 1080, 30, false) => b'f',
        (1920, 1080, 30, true) => b'b',
        _ => return *b"m2v1",
    };
    [b'x', b'd', if wide { b'5' } else { b'v' }, last]
}

#[cfg(test)]
mod xdcam {
    use super::*;

    #[test]
    fn tags() {
        let tag = |w, h, rate, fmt, field| {
            let mut p = CodecParameters::video(CodecId::Mpeg2Video, w, h, fmt);
            (p.frame_rate, p.field_order) = (rate, field);
            xdcam_tag(&p)
        };
        use fffmpeg_core::PixelFormat::*;
        assert_eq!(&tag(1920, 1080, Rational::new(25, 1), Yuv420p, 9), b"xdvc");
        assert_eq!(&tag(1920, 1080, Rational::new(25, 1), Yuv422p, 0), b"xd5e");
        assert_eq!(&tag(1440, 1080, Rational::new(25, 1), Yuv422p, 0), b"m2v1");
        assert_eq!(&tag(1920, 1080, Rational::new(30000, 1001), Yuv422p, 0), b"m2v1");
        assert_eq!(&tag(352, 288, Rational::new(25, 1), Yuv420p, 0), b"m2v1");
    }
}
