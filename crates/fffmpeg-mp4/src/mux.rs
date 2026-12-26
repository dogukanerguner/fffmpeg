//! ISO base media file format / QuickTime muxer (progressive, faststart and fragmented).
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
/// Chunk limits for the progressive layout.
const CHUNK_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Mp4,
    Mov,
    M4a,
    M4v,
    ThreeGp,
    ThreeG2,
    F4v,
    /// Smooth Streaming (`.ismv` / `.isma`): always fragmented.
    Ismv,
}

#[derive(Clone, Copy, Default, Debug)]
struct Flags {
    faststart: bool,
    fragmented: bool,
    frag_keyframe: bool,
    frag_every_frame: bool,
    /// The caller decides where fragments end (`Mp4Muxer::end_fragment`).
    frag_custom: bool,
    default_base_moof: bool,
    separate_moof: bool,
    skip_trailer: bool,
    cmaf: bool,
    dash: bool,
    disable_chpl: bool,
    /// Microseconds, 0 = unset.
    frag_duration: i64,
}

#[derive(Clone, Copy, Debug)]
struct MSample {
    size: u32,
    dts: i64,
    cto: i32,
    key: bool,
    /// Duration announced by the packet (used for the last sample of a run).
    pkt_duration: u32,
}

struct MTrack {
    stream: Stream,
    params: CodecParameters,
    timescale: u32,
    track_id: u32,
    /// Codec configuration payload for the sample entry (avcC body, esds DSI, ...).
    config: Vec<u8>,
    config_ready: bool,
    config_decided: bool,
    /// Incoming H.264 / HEVC packets are Annex B and get converted.
    annexb: bool,
    /// Bytes per PCM frame when the track uses the constant sample size layout.
    pcm_frame: u32,
    pcm_frames: u64,
    samples: Vec<MSample>,
    chunks: Vec<(u64, u32)>,
    buf: Vec<u8>,
    buf_samples: Vec<MSample>,
    buf_frames: u32,
    start_dts: Option<i64>,
    first_cto: i32,
    /// Decode time just after the last sample.
    end_dts: i64,
    last_dts: i64,
    data_size: u64,
    has_cto: bool,
    all_key: bool,
    sub_end: Option<i64>,
    dropped: bool,
    ac3: Option<codec::Ac3Info>,
    vp9: codec::Vp9Info,
    /// (decode time, moof offset) of fragments starting with a sync sample.
    tfra: Vec<(u64, u64)>,
    nb_samples: u64,
}

pub struct Mp4Muxer {
    out: Output,
    mode: Mode,
    flags: Flags,
    brand: Option<[u8; 4]>,
    video_timescale: u32,
    tracks: Vec<MTrack>,
    /// stream index → track index.
    map: Vec<Option<usize>>,
    cover_stream: Option<usize>,
    cover: Option<(CodecId, Vec<u8>)>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    mdat_pos: u64,
    header_written: bool,
    moov_written: bool,
    sequence: u32,
    has_video: bool,
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Mp4Muxer::new(out, opts)?))
}

/// Muxer factories for the `-f` names that select a flavour whatever the file is called.
macro_rules! flavour_factory {
    ($($fn_name:ident => $name:literal),* $(,)?) => {$(
        pub fn $fn_name(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
            Ok(Box::new(Mp4Muxer::with_flavour(out, opts, Some($name))?))
        }
    )*};
}
flavour_factory!(
    create_mov => "mov",
    create_ipod => "m4a",
    create_3gp => "3gp",
    create_3g2 => "3g2",
    create_f4v => "f4v",
    create_ismv => "ismv",
);

impl Mp4Muxer {
    pub fn new(out: Output, opts: &Options) -> Result<Mp4Muxer> {
        Mp4Muxer::with_flavour(out, opts, None)
    }

    /// `flavour` is the file type to write (`mov`, `m4a`, `3gp`, `ismv`, ...) when `-f`
    /// named one; otherwise the file extension decides.
    pub fn with_flavour(out: Output, opts: &Options, flavour: Option<&str>) -> Result<Mp4Muxer> {
        // The flavour follows the file extension; `brand=qt  ` forces QuickTime.
        let ext = extension_of(out.name());
        let mode = match flavour.unwrap_or(ext.as_str()) {
            _ if opts.get("brand") == Some("qt  ") => Mode::Mov,
            "mov" | "qt" => Mode::Mov,
            "m4a" | "m4b" => Mode::M4a,
            "m4v" => Mode::M4v,
            "3gp" => Mode::ThreeGp,
            "3g2" => Mode::ThreeG2,
            "f4v" => Mode::F4v,
            "ismv" | "isma" => Mode::Ismv,
            _ => Mode::Mp4,
        };
        let mut flags = Flags::default();
        if let Some(mf) = opts.get("movflags") {
            for f in mf.split(['+', ',', '|']).map(str::trim).filter(|f| !f.is_empty()) {
                match f {
                    "faststart" => flags.faststart = true,
                    "frag_keyframe" => {
                        flags.fragmented = true;
                        flags.frag_keyframe = true;
                    }
                    "frag_custom" => {
                        flags.fragmented = true;
                        flags.frag_custom = true;
                    }
                    "empty_moov" | "delay_moov" | "isml" | "frag_discont" => flags.fragmented = true,
                    "frag_every_frame" => {
                        flags.fragmented = true;
                        flags.frag_every_frame = true;
                    }
                    "default_base_moof" => {
                        flags.fragmented = true;
                        flags.default_base_moof = true;
                    }
                    "separate_moof" => {
                        flags.fragmented = true;
                        flags.separate_moof = true;
                    }
                    "cmaf" => {
                        flags.fragmented = true;
                        flags.default_base_moof = true;
                        flags.frag_keyframe = true;
                        flags.cmaf = true;
                    }
                    "dash" => {
                        flags.fragmented = true;
                        flags.default_base_moof = true;
                        flags.dash = true;
                    }
                    "skip_trailer" => flags.skip_trailer = true,
                    "disable_chpl" => flags.disable_chpl = true,
                    "negative_cts_offsets"
                    | "write_colr"
                    | "write_gama"
                    | "omit_tfhd_offset"
                    | "global_sidx"
                    | "skip_sidx"
                    | "use_metadata_tags"
                    | "prefer_icc"
                    | "rtphint" => {}
                    other => return Err(Error::arg(format!("unknown movflags value '{other}'"))),
                }
            }
        }
        if let Some(d) = opts.get_parsed::<i64>("frag_duration")? {
            if d > 0 {
                flags.frag_duration = d;
                flags.fragmented = true;
            }
        }
        if mode == Mode::Ismv && !flags.fragmented {
            // Smooth Streaming files are always fragmented.
            flags.fragmented = true;
            flags.frag_keyframe = true;
            flags.separate_moof = true;
        }
        if !out.is_seekable() && !out.is_null() && !flags.fragmented {
            // A progressive file has to go back and patch the size of its mdat box. Like
            // ffmpeg, refuse instead of silently writing a different kind of file.
            return Err(Error::arg("muxer does not support non seekable output"));
        }
        if flags.fragmented {
            flags.faststart = false;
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
            tracks: Vec::new(),
            map: Vec::new(),
            cover_stream: None,
            cover: None,
            metadata: Metadata::new(),
            chapters: Vec::new(),
            mdat_pos: 0,
            header_written: false,
            moov_written: false,
            sequence: 0,
            has_video: false,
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

    fn container_name(&self) -> &'static str {
        match self.mode {
            Mode::Mov => "mov",
            Mode::M4a => "m4a (mp4)",
            Mode::ThreeGp | Mode::ThreeG2 => "3gp",
            _ => "mp4",
        }
    }

    fn write_ftyp(&mut self) -> Result<()> {
        let frag = self.flags.fragmented;
        let (major, mut compat): ([u8; 4], Vec<&[u8; 4]>) = match self.mode {
            Mode::Mov => (*b"qt  ", vec![b"qt  "]),
            Mode::M4a => (*b"M4A ", vec![b"M4A ", b"isom", b"iso2"]),
            Mode::M4v => (*b"M4V ", vec![b"M4V ", b"isom", b"iso2", b"avc1", b"mp41"]),
            Mode::ThreeGp => (*b"3gp4", vec![b"3gp4", b"isom"]),
            Mode::ThreeG2 => (*b"3g2a", vec![b"3g2a", b"isom"]),
            Mode::F4v => (*b"f4v ", vec![b"f4v ", b"isom", b"iso2", b"avc1", b"mp41"]),
            Mode::Ismv => (*b"isml", vec![b"isml", b"piff"]),
            Mode::Mp4 => {
                if frag {
                    (*b"isom", vec![b"isom", b"iso6", b"iso2", b"avc1", b"mp41"])
                } else {
                    (*b"isom", vec![b"isom", b"iso2", b"avc1", b"mp41"])
                }
            }
        };
        if self.flags.cmaf {
            compat.push(b"cmfc");
        }
        if self.flags.dash {
            compat.push(b"dash");
        }
        let major = self.brand.unwrap_or(major);
        let mut w = W::new();
        w.bx(b"ftyp", |w| {
            w.bytes(&major);
            w.u32(0x200);
            if !compat.iter().any(|c| **c == major) {
                w.bytes(&major);
            }
            for c in &compat {
                w.bytes(*c);
            }
        });
        self.out.write(&w.0)
    }

    // -----------------------------------------------------------------------------
    // codec setup
    // -----------------------------------------------------------------------------

    fn check_codec(&self, p: &CodecParameters) -> Result<()> {
        use CodecId::*;
        let mov = self.mode == Mode::Mov;
        let ok = match p.codec_id {
            H264 | Hevc | Av1 | Vp9 | Vp8 | Mpeg4 | Mjpeg | Png | ProRes | Mpeg2Video | Mpeg1Video => true,
            Aac | Mp3 | Mp2 | Alac | Flac | Opus | Ac3 | Eac3 | AmrNb | AmrWb => true,
            PcmS16le | PcmS16be | PcmS24le | PcmS24be | PcmS32le | PcmS32be | PcmF32le | PcmF32be | PcmF64le
            | PcmF64be => true,
            PcmU8 | PcmS8 | PcmAlaw | PcmMulaw => mov,
            MovText | WebVtt | Subrip | Text => true,
            _ => false,
        };
        if ok {
            Ok(())
        } else {
            Err(Error::unsupported(format!(
                "codec '{}' is not supported in the {} container",
                p.codec_id.name(),
                self.container_name()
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
                    let mut out = Vec::with_capacity(data.len() + 8);
                    for nal in nals {
                        let is_ps =
                            if hevc { matches!((nal[0] >> 1) & 0x3f, 32..=34) } else { matches!(nal[0] & 0x1f, 7 | 8) };
                        if is_ps && known.iter().any(|k| k.as_slice() == nal) {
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
        let t = &mut self.tracks[ti];
        let mut dts = dts;
        if t.start_dts.is_none() {
            t.start_dts = Some(dts);
            t.first_cto = (pts - dts).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            t.last_dts = dts;
        } else if dts < t.last_dts {
            // Never go backwards: clamp like a tolerant player would.
            dts = t.last_dts;
        }
        let cto = (pts - dts).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        if cto != 0 {
            t.has_cto = true;
        }
        if !key {
            t.all_key = false;
        }
        if data.len() > u32::MAX as usize {
            return Err(Error::invalid("packet too large for mp4"));
        }
        let duration = duration.clamp(0, u32::MAX as i64);
        let s = MSample { size: data.len() as u32, dts, cto, key, pkt_duration: duration as u32 };
        t.last_dts = dts;
        t.end_dts = dts.saturating_add(duration);
        t.data_size += data.len() as u64;
        t.nb_samples += 1;
        if t.pcm_frame > 0 && !frag {
            let frames = (data.len() as u32) / t.pcm_frame;
            t.pcm_frames += frames as u64;
            t.buf_frames += frames;
            if t.buf_samples.is_empty() {
                t.buf_samples.push(s);
            }
            t.buf.extend_from_slice(&data[..(frames * t.pcm_frame) as usize]);
        } else {
            t.buf_samples.push(s);
            t.buf.extend_from_slice(data);
        }
        Ok(())
    }

    /// Progressive layout: write the buffered samples of a track as one chunk.
    fn flush_chunk(&mut self, ti: usize) -> Result<()> {
        let t = &mut self.tracks[ti];
        if t.buf_samples.is_empty() {
            return Ok(());
        }
        let n = if t.pcm_frame > 0 { t.buf_frames } else { t.buf_samples.len() as u32 };
        if n > 0 {
            t.chunks.push((self.out.tell(), n));
            self.out.write(&t.buf)?;
        }
        if t.pcm_frame == 0 {
            t.samples.append(&mut t.buf_samples);
        }
        t.buf_samples.clear();
        t.buf.clear();
        t.buf_frames = 0;
        Ok(())
    }

    fn ensure_moov_for_fragments(&mut self) -> Result<()> {
        if self.moov_written {
            return Ok(());
        }
        for t in &mut self.tracks {
            if !t.config_ready {
                t.dropped = true;
                t.buf.clear();
                t.buf_samples.clear();
            }
            if t.start_dts.is_none() {
                t.start_dts = Some(0);
            }
        }
        let moov = self.build_moov(0, false)?;
        self.out.write(&moov)?;
        self.moov_written = true;
        Ok(())
    }

    /// Fragmented layout: write everything buffered as moof + mdat.
    fn flush_fragment(&mut self) -> Result<()> {
        if self.tracks.iter().all(|t| t.buf_samples.is_empty()) {
            return Ok(());
        }
        self.ensure_moov_for_fragments()?;
        let groups: Vec<Vec<usize>> = if self.flags.separate_moof {
            (0..self.tracks.len()).filter(|&i| !self.tracks[i].buf_samples.is_empty()).map(|i| vec![i]).collect()
        } else {
            vec![(0..self.tracks.len()).filter(|&i| !self.tracks[i].buf_samples.is_empty()).collect()]
        };
        for group in groups {
            self.sequence += 1;
            let moof_pos = self.out.tell();
            let mut w = W::new();
            let mut patches: Vec<(usize, u64)> = Vec::new();
            let seq = self.sequence;
            let base_moof = self.flags.default_base_moof;
            let ismv = self.mode == Mode::Ismv;
            let mut data_off = 0u64;
            w.bx(b"moof", |w| {
                w.full(b"mfhd", 0, 0, |w| w.u32(seq));
                for &ti in &group {
                    let t = &mut self.tracks[ti];
                    let n = t.buf_samples.len();
                    let start = t.start_dts.unwrap_or(0);
                    let durations: Vec<u32> = (0..n)
                        .map(|i| {
                            if i + 1 < n {
                                (t.buf_samples[i + 1].dts - t.buf_samples[i].dts).clamp(0, u32::MAX as i64) as u32
                            } else if t.buf_samples[i].pkt_duration > 0 {
                                t.buf_samples[i].pkt_duration
                            } else if i > 0 {
                                (t.buf_samples[i].dts - t.buf_samples[i - 1].dts).clamp(0, u32::MAX as i64) as u32
                            } else {
                                0
                            }
                        })
                        .collect();
                    let audio_like = t.params.media_type != MediaType::Video;
                    let sflags = |s: &MSample| if s.key || audio_like { 0x0200_0000u32 } else { 0x0101_0000 };
                    let uniform_dur = durations.iter().all(|d| *d == durations[0]);
                    let uniform_size = t.buf_samples.iter().all(|s| s.size == t.buf_samples[0].size);
                    let rest_flags = if n > 1 { sflags(&t.buf_samples[1]) } else { sflags(&t.buf_samples[0]) };
                    let rest_uniform = t.buf_samples.iter().skip(1).all(|s| sflags(s) == rest_flags);
                    let first_differs = sflags(&t.buf_samples[0]) != rest_flags;
                    let any_cto = t.buf_samples.iter().any(|s| s.cto != 0);
                    let neg_cto = t.buf_samples.iter().any(|s| s.cto < 0);
                    let tfdt = (t.buf_samples[0].dts - start).max(0) as u64;
                    if t.buf_samples[0].key {
                        t.tfra.push((tfdt, moof_pos));
                    }
                    w.bx(b"traf", |w| {
                        let mut tf = 0x20u32;
                        tf |= if base_moof { 0x20000 } else { 0x1 };
                        if uniform_dur {
                            tf |= 0x8;
                        }
                        if uniform_size {
                            tf |= 0x10;
                        }
                        w.full(b"tfhd", 0, tf, |w| {
                            w.u32(t.track_id);
                            if !base_moof {
                                w.u64(moof_pos);
                            }
                            if uniform_dur {
                                w.u32(durations[0]);
                            }
                            if uniform_size {
                                w.u32(t.buf_samples[0].size);
                            }
                            w.u32(rest_flags);
                        });
                        if !ismv {
                            w.full(b"tfdt", 1, 0, |w| w.u64(tfdt));
                        }
                        let mut rf = 0x1u32;
                        if !uniform_dur {
                            rf |= 0x100;
                        }
                        if !uniform_size {
                            rf |= 0x200;
                        }
                        if !rest_uniform {
                            rf |= 0x400;
                        } else if first_differs {
                            rf |= 0x4;
                        }
                        if any_cto {
                            rf |= 0x800;
                        }
                        w.full(b"trun", neg_cto as u8, rf, |w| {
                            w.u32(n as u32);
                            patches.push((w.len(), data_off));
                            w.u32(0);
                            if rf & 0x4 != 0 {
                                w.u32(sflags(&t.buf_samples[0]));
                            }
                            for (s, d) in t.buf_samples.iter().zip(&durations) {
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
            });
            let moof_size = w.len() as u64;
            let big = data_off + 8 > u32::MAX as u64;
            let hdr = if big { 16 } else { 8 };
            for (pos, off) in patches {
                let v = moof_size + hdr + off;
                if v > i32::MAX as u64 {
                    return Err(Error::invalid("mp4 fragment larger than 2 GiB; use a smaller frag_duration"));
                }
                w.0[pos..pos + 4].copy_from_slice(&(v as u32).to_be_bytes());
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
                t.buf_samples.clear();
            }
        }
        self.out.flush()
    }

    // -----------------------------------------------------------------------------
    // moov
    // -----------------------------------------------------------------------------

    /// Movie time scale: 1000 like ffmpeg, unless a track starts late by an amount that
    /// 1/1000 s cannot express exactly; then a common multiple of those tracks' time
    /// scales keeps the start offsets (A/V sync) exact.
    fn movie_timescale(&self) -> u32 {
        let mut l: u64 = 1;
        for t in self.tracks.iter().filter(|t| !t.dropped) {
            let first_pts = t.start_dts.unwrap_or(0) + t.first_cto as i64;
            if first_pts > 0 && (first_pts as i128 * DEFAULT_MOVIE_TIMESCALE as i128) % t.timescale as i128 != 0 {
                let g = fffmpeg_core::rational::gcd(l as i64, t.timescale as i64).max(1) as u64;
                l = l / g * t.timescale as u64;
                if l > 1_000_000_000 {
                    return DEFAULT_MOVIE_TIMESCALE;
                }
            }
        }
        if l == 1 {
            DEFAULT_MOVIE_TIMESCALE
        } else {
            l as u32
        }
    }

    /// Edit list parameters of a track: (empty duration in movie units, media time, segment
    /// duration in movie units, track duration in movie units).
    fn edit_info(&self, t: &MTrack) -> (u64, i64, u64, u64) {
        let mts = self.movie_timescale();
        let start = t.start_dts.unwrap_or(0);
        let first_pts = start + t.first_cto as i64;
        let media_duration = (t.end_dts - start).max(0);
        let to_movie = |v: i64| -> u64 {
            let v = v.max(0) as i128;
            ((v * mts as i128 + t.timescale as i128 - 1) / t.timescale as i128) as u64
        };
        let mut media_time = t.first_cto as i64;
        let mut priming = 0i64;
        let mut empty = 0u64;
        if first_pts < 0 {
            priming = -first_pts;
        } else {
            empty = mul_div(first_pts, mts as i64, t.timescale as i64).max(0) as u64;
            if t.params.is_audio() && t.params.initial_padding > 0 && t.params.sample_rate > 0 {
                priming = mul_div(t.params.initial_padding as i64, t.timescale as i64, t.params.sample_rate as i64);
            }
        }
        media_time += priming;
        let seg = to_movie(media_duration - priming);
        (empty, media_time, seg, empty + seg)
    }

    fn build_moov(&self, offset_delta: u64, co64: bool) -> Result<Vec<u8>> {
        let frag = self.flags.fragmented;
        let tracks: Vec<&MTrack> = self.tracks.iter().filter(|t| !t.dropped && (frag || t.nb_samples > 0)).collect();
        for t in &tracks {
            if !t.config_ready {
                return Err(Error::invalid(format!(
                    "{}: could not find the codec configuration (parameter sets / headers) needed for the {} container",
                    t.params.codec_id.name(),
                    self.container_name()
                )));
            }
        }
        let movie_duration = if frag { 0 } else { tracks.iter().map(|t| self.edit_info(t).3).max().unwrap_or(0) };
        let mts = self.movie_timescale();
        let next_id = self.tracks.iter().map(|t| t.track_id).max().unwrap_or(0) + 1;
        // Which tracks are enabled: those flagged default, else the first of each type.
        let enabled: Vec<bool> = tracks
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let ty = t.params.media_type;
                let any_default = tracks.iter().any(|o| o.params.media_type == ty && o.stream.disposition.default);
                if any_default {
                    t.stream.disposition.default
                } else {
                    tracks.iter().position(|o| o.params.media_type == ty) == Some(i)
                }
            })
            .collect();
        let mut w = W::new();
        w.bx(b"moov", |w| -> Result<()> {
            let v1 = movie_duration > u32::MAX as u64;
            w.full(b"mvhd", v1 as u8, 0, |w| {
                if v1 {
                    w.u64(0);
                    w.u64(0);
                    w.u32(mts);
                    w.u64(movie_duration);
                } else {
                    w.u32(0);
                    w.u32(0);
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
                w.u32(next_id);
            });
            for (t, en) in tracks.iter().zip(&enabled) {
                self.write_trak(w, t, *en, offset_delta, co64)?;
            }
            if frag {
                w.bx(b"mvex", |w| {
                    for t in &tracks {
                        w.full(b"trex", 0, 0, |w| {
                            w.u32(t.track_id);
                            w.u32(1);
                            w.u32(0);
                            w.u32(0);
                            w.u32(0);
                        });
                    }
                });
            }
            self.write_udta(w);
            Ok(())
        })?;
        Ok(w.0)
    }

    fn write_trak(&self, w: &mut W, t: &MTrack, enabled: bool, offset_delta: u64, co64: bool) -> Result<()> {
        let frag = self.flags.fragmented;
        let p = &t.params;
        let (empty, media_time, seg, track_duration) = self.edit_info(t);
        let start = t.start_dts.unwrap_or(0);
        let media_duration = if frag { 0 } else { (t.end_dts - start).max(0) as u64 };
        let track_duration = if frag { 0 } else { track_duration };
        let rotate: i32 = t
            .stream
            .metadata
            .get_ci("rotate")
            .and_then(|v| v.trim().parse::<f64>().ok())
            .map_or(0, |v| v.round() as i32)
            .rem_euclid(360);
        let (disp_w, disp_h) = if p.is_video() {
            let mut dw = p.width as u64;
            if p.sar.num > 0 && p.sar.den > 0 && p.sar.num != p.sar.den {
                dw = (dw as u128 * p.sar.num as u128 / p.sar.den as u128) as u64;
            }
            (dw.min(0xffff) as u32, (p.height as u64).min(0xffff) as u32)
        } else {
            (0, 0)
        };
        w.bx(b"trak", |w| -> Result<()> {
            let v1 = track_duration > u32::MAX as u64;
            w.full(b"tkhd", v1 as u8, if enabled { 3 } else { 2 }, |w| {
                if v1 {
                    w.u64(0);
                    w.u64(0);
                    w.u32(t.track_id);
                    w.u32(0);
                    w.u64(track_duration);
                } else {
                    w.u32(0);
                    w.u32(0);
                    w.u32(t.track_id);
                    w.u32(0);
                    w.u32(track_duration as u32);
                }
                w.zeros(8);
                w.u16(0);
                w.u16(match p.media_type {
                    MediaType::Audio => 1,
                    MediaType::Subtitle => 2,
                    _ => 0,
                });
                w.u16(if p.is_audio() { 0x0100 } else { 0 });
                w.u16(0);
                let one = 0x10000i32;
                let (wf, hf) = ((disp_w as i32) << 16, (disp_h as i32) << 16);
                let m: [i32; 9] = match rotate {
                    90 => [0, one, 0, -one, 0, 0, hf, 0, 0x4000_0000],
                    180 => [-one, 0, 0, 0, -one, 0, wf, hf, 0x4000_0000],
                    270 => [0, -one, 0, one, 0, 0, 0, wf, 0x4000_0000],
                    _ => [one, 0, 0, 0, one, 0, 0, 0, 0x4000_0000],
                };
                for v in m {
                    w.i32(v);
                }
                w.u32(disp_w << 16);
                w.u32(disp_h << 16);
            });
            // (Smooth Streaming has no edit lists: the fragments carry absolute times.)
            if (empty > 0 || media_time != 0) && self.mode != Mode::Ismv {
                w.bx(b"edts", |w| {
                    let seg = if frag { 0 } else { seg };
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
            w.bx(b"mdia", |w| -> Result<()> {
                let v1 = media_duration > u32::MAX as u64;
                w.full(b"mdhd", v1 as u8, 0, |w| {
                    if v1 {
                        w.u64(0);
                        w.u64(0);
                        w.u32(t.timescale);
                        w.u64(media_duration);
                    } else {
                        w.u32(0);
                        w.u32(0);
                        w.u32(t.timescale);
                        w.u32(media_duration as u32);
                    }
                    // QuickTime has its own code for "unspecified".
                    w.u16(match t.stream.language() {
                        None | Some("und") if self.mode == Mode::Mov => 0x7fff,
                        lang => codec::language_to_code(lang.unwrap_or("und")),
                    });
                    w.u16(0);
                });
                let (handler, default_name): (&[u8; 4], &str) = match p.media_type {
                    MediaType::Video => (b"vide", "VideoHandler"),
                    MediaType::Audio => (b"soun", "SoundHandler"),
                    _ if p.codec_id == CodecId::WebVtt => (b"text", "SubtitleHandler"),
                    _ => (b"sbtl", "SubtitleHandler"),
                };
                let name = t.stream.metadata.get_ci("handler_name").unwrap_or(default_name);
                self.write_hdlr(w, if self.mode == Mode::Mov { b"mhlr" } else { &[0; 4] }, handler, name);
                w.bx(b"minf", |w| -> Result<()> {
                    match p.media_type {
                        MediaType::Video => w.full(b"vmhd", 0, 1, |w| w.zeros(8)),
                        MediaType::Audio => w.full(b"smhd", 0, 0, |w| w.zeros(4)),
                        _ if p.codec_id == CodecId::WebVtt => w.full(b"sthd", 0, 0, |_| {}),
                        _ => w.full(b"nmhd", 0, 0, |_| {}),
                    }
                    if self.mode == Mode::Mov {
                        self.write_hdlr(w, b"dhlr", b"url ", "DataHandler");
                    }
                    w.bx(b"dinf", |w| {
                        w.full(b"dref", 0, 0, |w| {
                            w.u32(1);
                            w.full(b"url ", 0, 1, |_| {});
                        })
                    });
                    w.bx(b"stbl", |w| -> Result<()> {
                        w.full(b"stsd", 0, 0, |w| -> Result<()> {
                            w.u32(1);
                            self.write_sample_entry(w, t)
                        })?;
                        self.write_tables(w, t, offset_delta, co64);
                        Ok(())
                    })
                })
            })
        })
    }

    fn write_hdlr(&self, w: &mut W, component: &[u8; 4], handler: &[u8; 4], name: &str) {
        w.full(b"hdlr", 0, 0, |w| {
            w.bytes(component);
            w.bytes(handler);
            w.zeros(12);
            if self.mode == Mode::Mov {
                let n = &name.as_bytes()[..name.len().min(255)];
                w.u8(n.len() as u8);
                w.bytes(n);
            } else {
                w.bytes(name.as_bytes());
                w.u8(0);
            }
        });
    }

    fn write_tables(&self, w: &mut W, t: &MTrack, offset_delta: u64, co64: bool) {
        if self.flags.fragmented {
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
                w.u32(1);
                w.u32(t.pcm_frames.min(u32::MAX as u64) as u32);
                w.u32(1);
                return;
            }
            let dur = |i: usize| -> u32 {
                if i + 1 < n {
                    (s[i + 1].dts - s[i].dts).clamp(0, u32::MAX as i64) as u32
                } else if s[i].pkt_duration > 0 || i == 0 {
                    s[i].pkt_duration
                } else {
                    (s[i].dts - s[i - 1].dts).clamp(0, u32::MAX as i64) as u32
                }
            };
            let pos = w.len();
            w.u32(0);
            let mut entries = 0u32;
            let mut i = 0;
            while i < n {
                let d = dur(i);
                let mut j = i + 1;
                while j < n && dur(j) == d {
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
        if t.params.is_video() && !t.all_key {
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
            let neg = s.iter().any(|s| s.cto < 0);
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
        // stsc
        w.full(b"stsc", 0, 0, |w| {
            let pos = w.len();
            w.u32(0);
            let mut entries = 0u32;
            let mut last = 0u32;
            for (i, c) in t.chunks.iter().enumerate() {
                if c.1 != last {
                    w.u32(i as u32 + 1);
                    w.u32(c.1);
                    w.u32(1);
                    last = c.1;
                    entries += 1;
                }
            }
            w.0[pos..pos + 4].copy_from_slice(&entries.to_be_bytes());
        });
        // stsz
        w.full(b"stsz", 0, 0, |w| {
            if t.pcm_frame > 0 {
                w.u32(t.pcm_frame);
                w.u32(t.pcm_frames.min(u32::MAX as u64) as u32);
            } else if n > 0 && s.iter().all(|x| x.size == s[0].size) {
                w.u32(s[0].size);
                w.u32(n as u32);
            } else {
                w.u32(0);
                w.u32(n as u32);
                for x in s {
                    w.u32(x.size);
                }
            }
        });
        // stco / co64
        if co64 {
            w.full(b"co64", 0, 0, |w| {
                w.u32(t.chunks.len() as u32);
                for c in &t.chunks {
                    w.u64(c.0 + offset_delta);
                }
            });
        } else {
            w.full(b"stco", 0, 0, |w| {
                w.u32(t.chunks.len() as u32);
                for c in &t.chunks {
                    w.u32((c.0 + offset_delta) as u32);
                }
            });
        }
    }

    /// Average bit rate of what has been written (falls back to the declared rate).
    fn avg_bitrate(&self, t: &MTrack) -> u32 {
        let dur = t.end_dts - t.start_dts.unwrap_or(0);
        if !self.flags.fragmented && dur > 0 && t.data_size > 0 {
            ((t.data_size as u128 * 8 * t.timescale as u128) / dur as u128).min(u32::MAX as u128) as u32
        } else {
            t.params.bit_rate.min(u32::MAX as u64) as u32
        }
    }

    fn write_sample_entry(&self, w: &mut W, t: &MTrack) -> Result<()> {
        use CodecId::*;
        let p = &t.params;
        let mov = self.mode == Mode::Mov;
        let avg = self.avg_bitrate(t);
        let esds = |w: &mut W, ot: u8, stream_type: u8, dsi: &[u8]| {
            let e = Esds { object_type: ot, stream_type, max_bitrate: avg, avg_bitrate: avg, dsi: dsi.to_vec() };
            codec::write_esds(w, t.track_id as u16, &e, 0);
        };
        let btrt = |w: &mut W| {
            if avg > 0 && !mov {
                w.bx(b"btrt", |w| {
                    w.u32(0);
                    w.u32(avg);
                    w.u32(avg);
                });
            }
        };
        if p.is_video() {
            let tag: [u8; 4] = match p.codec_id {
                H264 => *b"avc1",
                Hevc => {
                    let ct = p.codec_tag.to_le_bytes();
                    if &ct == b"hev1" && !t.annexb {
                        *b"hev1"
                    } else {
                        *b"hvc1"
                    }
                }
                Av1 => *b"av01",
                Vp9 => *b"vp09",
                Vp8 => *b"vp08",
                Mjpeg if mov => *b"jpeg",
                Png if mov => *b"png ",
                Mpeg4 | Mjpeg | Png | Mpeg2Video | Mpeg1Video => *b"mp4v",
                ProRes => {
                    let ct = p.codec_tag.to_le_bytes();
                    if matches!(&ct, b"apcn" | b"apch" | b"apcs" | b"apco" | b"ap4h" | b"ap4x") {
                        ct
                    } else {
                        match p.profile {
                            Some(0) => *b"apco",
                            Some(1) => *b"apcs",
                            Some(3) => *b"apch",
                            Some(4) => *b"ap4h",
                            Some(5) => *b"ap4x",
                            _ => *b"apcn",
                        }
                    }
                }
                _ => unreachable!("checked in write_header"),
            };
            w.bx(&tag, |w| {
                w.zeros(6);
                w.u16(1);
                w.zeros(16);
                w.u16(p.width.min(0xffff) as u16);
                w.u16(p.height.min(0xffff) as u16);
                w.u32(0x0048_0000);
                w.u32(0x0048_0000);
                w.u32(0);
                w.u16(1);
                w.zeros(32);
                w.u16(0x18);
                w.u16(0xffff);
                match p.codec_id {
                    H264 => w.bx(b"avcC", |w| w.bytes(&t.config)),
                    Hevc => w.bx(b"hvcC", |w| w.bytes(&t.config)),
                    Av1 => w.bx(b"av1C", |w| w.bytes(&t.config)),
                    Vp9 | Vp8 => w.full(b"vpcC", 1, 0, |w| {
                        let v = t.vp9;
                        w.u8(v.profile);
                        w.u8(p.level.map_or(10, |l| l.clamp(0, 255) as u8));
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
                    Mpeg2Video => esds(w, 0x61, 4, &p.extradata),
                    Mpeg1Video => esds(w, 0x6A, 4, &p.extradata),
                    _ => {}
                }
                let c = &p.color;
                if c.primaries != 2 || c.transfer != 2 || c.matrix != ColorMatrix::Unspecified {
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
                if p.sar.num > 0 && p.sar.den > 0 && p.sar.num != p.sar.den {
                    let s = p.sar.reduced();
                    w.bx(b"pasp", |w| {
                        w.u32(s.num.min(u32::MAX as i64) as u32);
                        w.u32(s.den.min(u32::MAX as i64) as u32);
                    });
                }
                if !matches!(p.codec_id, Mpeg4 | Mpeg2Video | Mpeg1Video) {
                    btrt(w);
                }
            });
            return Ok(());
        }
        if p.is_audio() {
            let pcm_bits = p.codec_id.pcm_bits();
            let le = matches!(p.codec_id, PcmS16le | PcmS24le | PcmS32le | PcmF32le | PcmF64le);
            let tag: [u8; 4] = match p.codec_id {
                Aac => *b"mp4a",
                Mp3 | Mp2 if mov => *b".mp3",
                Mp3 | Mp2 => *b"mp4a",
                Alac => *b"alac",
                Flac => *b"fLaC",
                Opus => *b"Opus",
                Ac3 => *b"ac-3",
                Eac3 => *b"ec-3",
                AmrNb => *b"samr",
                AmrWb => *b"sawb",
                PcmU8 => *b"raw ",
                PcmS8 | PcmS16le if mov => *b"sowt",
                PcmS16be if mov => *b"twos",
                PcmS24le | PcmS24be if mov => *b"in24",
                PcmS32le | PcmS32be if mov => *b"in32",
                PcmF32le | PcmF32be if mov => *b"fl32",
                PcmF64le | PcmF64be if mov => *b"fl64",
                PcmMulaw => *b"ulaw",
                PcmAlaw => *b"alaw",
                PcmF32le | PcmF32be | PcmF64le | PcmF64be => *b"fpcm",
                _ => *b"ipcm",
            };
            // QuickTime wants the version 1 description with a `wave` atom for these.
            let wave = mov
                && matches!(
                    p.codec_id,
                    Aac | Alac | PcmS24le | PcmS24be | PcmS32le | PcmS32be | PcmF32le | PcmF32be | PcmF64le | PcmF64be
                );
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
            w.bx(&tag, |w| -> Result<()> {
                w.zeros(6);
                w.u16(1);
                w.u16(wave as u16);
                w.zeros(6);
                w.u16(channels);
                w.u16(match p.codec_id {
                    PcmU8 | PcmS8 => 8,
                    _ if !mov && pcm_bits.is_some() => pcm_bits.unwrap_or(16) as u16,
                    Flac if p.bits_per_sample > 0 => p.bits_per_sample.min(32) as u16,
                    _ => 16,
                });
                w.u16(if wave && pcm_bits.is_none() { 0xfffe } else { 0 });
                w.u16(0);
                w.u32(if rate <= 0xffff { rate << 16 } else { 0 });
                if wave {
                    let bytes = pcm_bits.unwrap_or(0) / 8;
                    w.u32(if pcm_bits.is_some() {
                        1
                    } else {
                        p.frame_size.max(if p.codec_id == Aac { 1024 } else { 4096 })
                    });
                    w.u32(bytes);
                    w.u32(bytes * channels as u32);
                    w.u32(2);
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
                    return Ok(());
                }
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
                    _ if pcm_bits.is_some() && !mov => w.full(b"pcmC", 0, 0, |w| {
                        w.u8(le as u8);
                        w.u8(pcm_bits.unwrap_or(16) as u8);
                    }),
                    _ => {}
                }
                if pcm_bits.is_none() && !matches!(p.codec_id, Aac | Mp3 | Mp2) {
                    btrt(w);
                }
                Ok(())
            })?;
            return Ok(());
        }
        // Subtitles.
        if p.codec_id == WebVtt {
            w.bx(b"wvtt", |w| {
                w.zeros(6);
                w.u16(1);
                w.bx(b"vttC", |w| w.bytes(b"WEBVTT"));
            });
        } else {
            w.bx(b"tx3g", |w| {
                w.zeros(6);
                w.u16(1);
                if p.codec_id == MovText && p.extradata.len() >= 30 {
                    w.bytes(&p.extradata);
                } else {
                    w.u32(0); // display flags
                    w.u8(1); // horizontal justification: centre
                    w.u8(0xff); // vertical justification: bottom
                    w.u32(0); // background colour
                    w.zeros(8); // default text box
                    w.u16(0);
                    w.u16(0);
                    w.u16(1); // font id
                    w.u8(0);
                    w.u8(18);
                    w.u32(0xffff_ffff);
                    w.bx(b"ftab", |w| {
                        w.u16(1);
                        w.u16(1);
                        w.u8(5);
                        w.bytes(b"Serif");
                    });
                }
            });
        }
        Ok(())
    }

    fn write_udta(&self, w: &mut W) {
        let mut items = W::new();
        let text = |w: &mut W, tag: &[u8; 4], v: &str| {
            w.bx(tag, |w| {
                w.bx(b"data", |w| {
                    w.u32(1);
                    w.u32(0);
                    w.bytes(v.as_bytes());
                })
            })
        };
        let mut has_encoder = false;
        for (k, v) in self.metadata.iter() {
            let key = k.to_ascii_lowercase();
            if v.is_empty() {
                continue;
            }
            let tag: Option<&[u8; 4]> = match key.as_str() {
                "title" => Some(b"\xa9nam"),
                "artist" | "author" => Some(b"\xa9ART"),
                "album_artist" => Some(b"aART"),
                "album" => Some(b"\xa9alb"),
                "date" | "year" => Some(b"\xa9day"),
                "genre" => Some(b"\xa9gen"),
                "comment" => Some(b"\xa9cmt"),
                "encoder" | "encoding_tool" => Some(b"\xa9too"),
                "composer" => Some(b"\xa9wrt"),
                "copyright" => Some(b"cprt"),
                "description" => Some(b"desc"),
                "synopsis" => Some(b"ldes"),
                "lyrics" => Some(b"\xa9lyr"),
                "grouping" => Some(b"\xa9grp"),
                "show" => Some(b"tvsh"),
                "episode_id" => Some(b"tven"),
                "network" => Some(b"tvnn"),
                "sort_album" => Some(b"soal"),
                "sort_artist" => Some(b"soar"),
                "sort_name" => Some(b"sonm"),
                "sort_album_artist" => Some(b"soaa"),
                "sort_composer" => Some(b"soco"),
                _ => None,
            };
            match key.as_str() {
                "major_brand" | "minor_version" | "compatible_brands" | "creation_time" | "duration" | "rotate"
                | "handler_name" | "language" | "vendor_id" => continue,
                "track" | "disc" => {
                    let (n, total) = match v.split_once('/') {
                        Some((a, b)) => (a.trim().parse::<u16>().unwrap_or(0), b.trim().parse::<u16>().unwrap_or(0)),
                        None => (v.trim().parse::<u16>().unwrap_or(0), 0),
                    };
                    items.bx(if key == "track" { b"trkn" } else { b"disk" }, |w| {
                        w.bx(b"data", |w| {
                            w.u32(0);
                            w.u32(0);
                            w.u16(0);
                            w.u16(n);
                            w.u16(total);
                            if key == "track" {
                                w.u16(0);
                            }
                        })
                    });
                }
                "tmpo" | "compilation" | "media_type" | "hd_video" | "gapless_playback" | "season_number"
                | "episode_sort" => {
                    let Ok(n) = v.trim().parse::<u32>() else { continue };
                    let (tag, bytes): (&[u8; 4], usize) = match key.as_str() {
                        "tmpo" => (b"tmpo", 2),
                        "compilation" => (b"cpil", 1),
                        "media_type" => (b"stik", 1),
                        "hd_video" => (b"hdvd", 1),
                        "gapless_playback" => (b"pgap", 1),
                        "season_number" => (b"tvsn", 4),
                        _ => (b"tves", 4),
                    };
                    items.bx(tag, |w| {
                        w.bx(b"data", |w| {
                            w.u32(21);
                            w.u32(0);
                            w.bytes(&n.to_be_bytes()[4 - bytes..]);
                        })
                    });
                }
                _ => match tag {
                    Some(tag) => {
                        if tag == b"\xa9too" {
                            has_encoder = true;
                        }
                        text(&mut items, tag, v);
                    }
                    None => items.bx(b"----", |w| {
                        w.full(b"mean", 0, 0, |w| w.bytes(b"com.apple.iTunes"));
                        w.full(b"name", 0, 0, |w| w.bytes(k.as_bytes()));
                        w.bx(b"data", |w| {
                            w.u32(1);
                            w.u32(0);
                            w.bytes(v.as_bytes());
                        });
                    }),
                },
            }
        }
        if !has_encoder {
            text(&mut items, b"\xa9too", concat!("FFFmpeg ", env!("CARGO_PKG_VERSION")));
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
        w.bx(b"udta", |w| {
            w.full(b"meta", 0, 0, |w| {
                w.full(b"hdlr", 0, 0, |w| {
                    w.u32(0);
                    w.bytes(b"mdir");
                    w.bytes(b"appl");
                    w.zeros(9);
                });
                w.bx(b"ilst", |w| w.bytes(&items.0));
            });
            if !self.chapters.is_empty() && !self.flags.disable_chpl {
                w.full(b"chpl", 1, 0, |w| {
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
        });
    }

    // -----------------------------------------------------------------------------
    // trailer helpers
    // -----------------------------------------------------------------------------

    fn finish_progressive(&mut self) -> Result<()> {
        // Flush remaining chunks, earliest first.
        let mut order: Vec<usize> =
            (0..self.tracks.len()).filter(|&i| !self.tracks[i].buf_samples.is_empty()).collect();
        order.sort_by_key(|&i| {
            let t = &self.tracks[i];
            (t.buf_samples[0].dts as i128 * 1_000_000 / t.timescale as i128) as i64
        });
        for i in order {
            self.flush_chunk(i)?;
        }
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
        let max_off = self.tracks.iter().filter_map(|t| t.chunks.last().map(|c| c.0)).max().unwrap_or(0);

        if self.flags.faststart {
            // Size of the moov does not depend on the offsets themselves, only on stco vs co64.
            let mut co64 = max_off > u32::MAX as u64;
            let mut moov = self.build_moov(0, co64)?;
            if !co64 && max_off + moov.len() as u64 > u32::MAX as u64 {
                co64 = true;
                moov = self.build_moov(0, co64)?;
            }
            let shift = moov.len() as u64;
            let moov = self.build_moov(shift, co64)?;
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
        let moov = self.build_moov(0, max_off > u32::MAX as u64)?;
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
            let size = w.len() as u32 + 16;
            w.full(b"mfro", 0, 0, |w| w.u32(size));
        });
        self.out.write(&w.0)
    }
}

fn matrix_code(m: ColorMatrix) -> u8 {
    match m {
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Bt601 => 6,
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
    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }

    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if self.header_written {
            return Err(Error::arg("mp4: write_header called twice"));
        }
        self.metadata = metadata.clone();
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
            self.check_codec(p)?;
            let mut params = p.clone();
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
                _ => {
                    let tb = st.time_base.reduced();
                    let mut ts = if tb.num > 0 && tb.den > 0 { tb.den } else { 90000 };
                    while ts < 10000 {
                        ts *= 2;
                    }
                    if ts > 0x7fff_ffff {
                        ts = 90000;
                    }
                    ts as u32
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
            self.has_video |= p.is_video();
            self.map[slot] = Some(self.tracks.len());
            self.tracks.push(MTrack {
                stream: st.clone(),
                params,
                timescale,
                track_id: self.tracks.len() as u32 + 1,
                config: Vec::new(),
                config_ready: !lazy,
                config_decided: false,
                annexb: false,
                pcm_frame: fixed.unwrap_or(0),
                pcm_frames: 0,
                samples: Vec::new(),
                chunks: Vec::new(),
                buf: Vec::new(),
                buf_samples: Vec::new(),
                buf_frames: 0,
                start_dts: None,
                first_cto: 0,
                end_dts: 0,
                last_dts: 0,
                data_size: 0,
                has_cto: false,
                all_key: true,
                sub_end: None,
                dropped: false,
                ac3: None,
                vp9: codec::Vp9Info::default(),
                tfra: Vec::new(),
                nb_samples: 0,
            });
        }
        if self.tracks.is_empty() {
            return Err(Error::arg("mp4: no streams to write"));
        }
        self.write_ftyp()?;
        if !self.flags.fragmented {
            self.mdat_pos = self.out.tell();
            self.out.put_u32be(8)?;
            self.out.put_tag(b"free")?;
            self.out.put_u32be(0)?;
            self.out.put_tag(b"mdat")?;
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
        let source_codec = self.tracks[ti].stream.params.codec_id;
        let (dts, pts, duration, key);
        {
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
            duration = if t.pcm_frame > 0 {
                (packet.data.len() / t.pcm_frame as usize) as i64
            } else {
                rescale(packet.duration.max(0), tb, to)
            };
            key = packet.key || t.params.media_type != MediaType::Video;
        }
        // Subtitles are not continuous: fill the gaps with empty samples.
        let is_sub = self.tracks[ti].params.media_type == MediaType::Subtitle;
        let (dts, pts) = if is_sub { (pts, pts) } else { (dts, pts) };
        if is_sub {
            let empty: Vec<u8> = if self.tracks[ti].params.codec_id == CodecId::WebVtt {
                vec![0, 0, 0, 8, b'v', b't', b't', b'e']
            } else {
                vec![0, 0]
            };
            let t = &self.tracks[ti];
            let gap_from = match (t.start_dts, t.sub_end) {
                (None, _) if self.moov_written && dts > 0 => Some(0),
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
            let any_buffered = self.tracks.iter().any(|t| !t.buf_samples.is_empty());
            let mut cut = false;
            if any_buffered && !t.buf_samples.is_empty() {
                let elapsed = mul_div(dts - t.buf_samples[0].dts, 1_000_000, t.timescale as i64);
                if self.flags.frag_every_frame {
                    cut = true;
                }
                if self.flags.frag_keyframe && t.params.is_video() && key {
                    cut = true;
                }
                if self.flags.frag_duration > 0 && elapsed >= self.flags.frag_duration {
                    cut = true;
                }
                // Without video nothing would ever trigger a cut: default to one second.
                if !self.has_video && self.flags.frag_duration == 0 && !self.flags.frag_custom && elapsed >= 1_000_000 {
                    cut = true;
                }
                // Keep memory bounded on streams without key frames.
                if self.tracks.iter().map(|t| t.buf.len()).sum::<usize>() > 256 << 20 {
                    cut = true;
                }
            }
            // The moov carries every track's start offset: wait until each audio / video
            // track has shown up (bounded, in case one never does).
            if cut && !self.moov_written {
                let waiting = self
                    .tracks
                    .iter()
                    .any(|t| !t.dropped && t.start_dts.is_none() && t.params.media_type != MediaType::Subtitle);
                let bytes: usize = self.tracks.iter().map(|t| t.buf.len()).sum();
                let longest = self
                    .tracks
                    .iter()
                    .filter_map(|t| {
                        t.buf_samples.first().map(|f| mul_div(t.last_dts - f.dts, 1_000_000, t.timescale as i64))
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
        } else {
            let t = &self.tracks[ti];
            if let Some(first) = t.buf_samples.first() {
                let elapsed = dts - first.dts;
                if elapsed >= t.timescale as i64
                    || t.buf.len() + data.len() > CHUNK_BYTES
                    || t.buf_frames as u64 + 1024 >= u32::MAX as u64
                {
                    self.flush_chunk(ti)?;
                }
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
        if self.flags.fragmented {
            self.flush_fragment()?;
            self.ensure_moov_for_fragments()?;
            if !self.flags.skip_trailer {
                self.write_mfra()?;
            }
            self.out.flush()
        } else {
            self.finish_progressive()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::{boxes, find};
    use crate::demux::Mp4Demuxer;
    use fffmpeg_core::{Demuxer, Input, SampleFormat};

    fn sample_file(opts: &Options) -> (Mp4Muxer, Vec<Vec<u8>>) {
        let mut p = CodecParameters::audio(CodecId::Aac, 48000, 2, SampleFormat::F32);
        p.extradata = vec![0x11, 0x90];
        let st = Stream::new(0, p, Rational::new(1, 48000));
        let mut m = Mp4Muxer::new(Output::memory(), opts).unwrap();
        m.write_header(&[st], &Metadata::new()).unwrap();
        let mut payloads = Vec::new();
        for i in 0..200i64 {
            let data: Vec<u8> = (0..100 + i as usize % 50).map(|x| (x as i64 * 7 + i) as u8).collect();
            payloads.push(data.clone());
            let pkt = Packet {
                stream_index: 0,
                data,
                pts: Some(i * 1024),
                dts: Some(i * 1024),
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

    fn stbl(moov: &[u8]) -> &[u8] {
        let trak = find(&moov[8..], b"trak").unwrap();
        let mdia = find(trak, b"mdia").unwrap();
        let minf = find(mdia, b"minf").unwrap();
        find(minf, b"stbl").unwrap()
    }

    #[test]
    fn chunking_and_tables() {
        let (m, _) = sample_file(&Options::new());
        let t = &m.tracks[0];
        // 200 frames of 1024 samples at 48 kHz: one chunk per second of audio
        assert_eq!(t.samples.len(), 200);
        assert_eq!(t.chunks.len(), 5);
        assert_eq!(t.chunks.iter().map(|c| c.1).sum::<u32>(), 200);
        let moov = m.build_moov(0, false).unwrap();
        let s = stbl(&moov);
        let stts = find(s, b"stts").unwrap();
        assert_eq!(stts, [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 200, 0, 0, 4, 0]);
        assert!(find(s, b"stss").is_none(), "audio needs no sync table");
        assert!(find(s, b"ctts").is_none());
        assert!(find(s, b"stco").is_some() && find(s, b"co64").is_none());
    }

    #[test]
    fn co64_for_offsets_beyond_4gib() {
        let (mut m, payloads) = sample_file(&Options::new());
        // Same file with 64-bit chunk offsets: must read back identically.
        let moov64 = m.build_moov(0, true).unwrap();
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
        for c in &mut m.tracks[0].chunks {
            c.0 += BIG;
        }
        let first = m.tracks[0].chunks[0].0;
        let moov = m.build_moov(3, true).unwrap();
        let s = stbl(&moov);
        assert!(find(s, b"stco").is_none());
        let co64 = find(s, b"co64").unwrap();
        assert_eq!(co64[4..8], [0, 0, 0, 5]);
        assert_eq!(u64::from_be_bytes(co64[8..16].try_into().unwrap()), first + 3);
        assert_eq!(boxes(&moov).count(), 1);
    }

    #[test]
    fn brands_and_modes() {
        let mut o = Options::new();
        o.set("brand", "qt  ");
        let (m, _) = sample_file(&o);
        let file = m.out.into_memory().unwrap();
        assert_eq!(&file[4..12], b"ftypqt  ");
        // QuickTime flavour: version 1 sound description with a wave atom
        assert!(file.windows(4).any(|w| w == b"wave"));
        let mut o = Options::new();
        o.set("brand", "toolong");
        assert!(Mp4Muxer::new(Output::memory(), &o).is_err());
        let mut o = Options::new();
        o.set("movflags", "cmaf");
        let (m, _) = sample_file(&o);
        let file = m.out.into_memory().unwrap();
        assert!(file[..48].windows(4).any(|w| w == b"cmfc"));
        // audio only fragmented output is cut about once per second
        assert!(file.windows(4).filter(|w| *w == b"moof").count() >= 4);
    }
}
