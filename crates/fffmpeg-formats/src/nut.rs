//! NUT: a low overhead container that carries any codec with exact timestamps, which is why
//! `-f nut -` is the usual way to pipe streams between two processes.
//!
//! Written from the NUT specification (`nut.txt`). The muxer writes version 3 files: main
//! header, stream headers, info packets (tags, dispositions, chapters), frames grouped under
//! syncpoints and an index at the end. The demuxer reads everything the specification
//! describes for versions 2 to 4, including header elision and per-frame side data (skipped).
use crate::mpa::MpaHeader;
use crate::nalu::{H264Sps, HevcSps, HvccConfig, HEVC_NAL_SPS};
use fffmpeg_core::h26x::{self, AvcConfig};
use fffmpeg_core::traits::Chapter;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Output, Packet,
    PixelFormat, ProbeData, Rational, Result, SampleFormat, Stream, PROBE_MAX,
};
use std::collections::VecDeque;

const FILE_ID: &[u8; 25] = b"nut/multimedia container\0";
const MAIN_STARTCODE: u64 = 0x4E4D_7A56_1F5F_04AD;
const STREAM_STARTCODE: u64 = 0x4E53_1140_5BF2_F9DB;
const SYNCPOINT_STARTCODE: u64 = 0x4E4B_E4AD_EECA_4569;
const INDEX_STARTCODE: u64 = 0x4E58_DD67_2F23_E64E;
const INFO_STARTCODE: u64 = 0x4E49_AB68_B596_BA78;

const FLAG_KEY: u64 = 1;
const FLAG_CODED_PTS: u64 = 8;
const FLAG_STREAM_ID: u64 = 16;
const FLAG_SIZE_MSB: u64 = 32;
const FLAG_CHECKSUM: u64 = 64;
const FLAG_RESERVED: u64 = 128;
const FLAG_SM_DATA: u64 = 256;
const FLAG_HEADER_IDX: u64 = 1024;
const FLAG_MATCH_TIME: u64 = 2048;
const FLAG_CODED: u64 = 4096;
const FLAG_INVALID: u64 = 8192;

/// Largest distance between two startcodes the muxer leaves (the value ffmpeg writes too).
const MAX_DISTANCE: u64 = 32767;
const MSB_PTS_SHIFT: u32 = 14;
/// Frames larger than this are considered corrupt.
const MAX_FRAME: u64 = 1 << 30;
/// Header packets larger than this are considered corrupt.
const MAX_HEADER_PACKET: u64 = 16 << 20;

pub fn probe(p: &ProbeData) -> u32 {
    if p.buf.starts_with(FILE_ID) {
        return PROBE_MAX;
    }
    // A stream that starts in the middle: look for a main header startcode.
    let code = MAIN_STARTCODE.to_be_bytes();
    if p.buf.windows(8).take(64 * 1024).any(|w| w == code) {
        return PROBE_MAX;
    }
    0
}

// ---------------------------------------------------------------------------------
// Checksums and variable length numbers
// ---------------------------------------------------------------------------------

const fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000_0000 != 0 { (c << 1) ^ 0x04C1_1DB7 } else { c << 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

static CRC_TABLE: [u32; 256] = crc_table();

/// CRC-32 with the generator 0x04C11DB7, starting value 0, most significant bit first.
fn crc(data: &[u8]) -> u32 {
    data.iter().fold(0u32, |c, &b| (c << 8) ^ CRC_TABLE[((c >> 24) as u8 ^ b) as usize])
}

fn put_v(out: &mut Vec<u8>, v: u64) {
    let mut shift = 63;
    while shift > 0 && v >> shift == 0 {
        shift -= 7;
    }
    while shift > 0 {
        out.push(0x80 | ((v >> shift) & 0x7f) as u8);
        shift -= 7;
    }
    out.push((v & 0x7f) as u8);
}

fn put_s(out: &mut Vec<u8>, v: i64) {
    let u = if v > 0 { (v as u64) * 2 - 1 } else { v.unsigned_abs().wrapping_mul(2) };
    put_v(out, u);
}

fn put_vb(out: &mut Vec<u8>, data: &[u8]) {
    put_v(out, data.len() as u64);
    out.extend_from_slice(data);
}

/// A complete packet: startcode, forward pointer, payload and checksums.
fn packet(startcode: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 24);
    out.extend_from_slice(&startcode.to_be_bytes());
    let forward = payload.len() as u64 + 4;
    put_v(&mut out, forward);
    if forward > 4096 {
        let c = crc(&out);
        out.extend_from_slice(&c.to_be_bytes());
    }
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc(payload).to_be_bytes());
    out
}

/// Reader over a byte slice.
struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn new(b: &'a [u8]) -> Cur<'a> {
        Cur { b, p: 0 }
    }
    fn left(&self) -> usize {
        self.b.len() - self.p
    }
    fn v(&mut self) -> Result<u64> {
        let mut r = 0u64;
        for _ in 0..10 {
            let b = *self.b.get(self.p).ok_or_else(|| Error::invalid("nut: truncated number"))?;
            self.p += 1;
            r = (r << 7) | (b & 0x7f) as u64;
            if b & 0x80 == 0 {
                return Ok(r);
            }
        }
        Err(Error::invalid("nut: number too long"))
    }
    fn s(&mut self) -> Result<i64> {
        let t = self.v()?.wrapping_add(1);
        Ok(if t & 1 != 0 { -((t >> 1) as i64) } else { (t >> 1) as i64 })
    }
    fn vb(&mut self) -> Result<&'a [u8]> {
        let n = self.v()?;
        if n > self.left() as u64 {
            return Err(Error::invalid("nut: string runs past the end of its packet"));
        }
        let s = &self.b[self.p..self.p + n as usize];
        self.p += n as usize;
        Ok(s)
    }
}

// ---------------------------------------------------------------------------------
// Codec tags
// ---------------------------------------------------------------------------------

const fn tag(a: u8, b: u8, c: u8, d: u8) -> [u8; 4] {
    [a, b, c, d]
}

/// Raw video tags: (pixel format, tag).
const RAW_TAGS: &[(PixelFormat, [u8; 4])] = &[
    (PixelFormat::Yuv420p, *b"I420"),
    (PixelFormat::Yuv422p, *b"Y42B"),
    (PixelFormat::Yuv444p, *b"444P"),
    (PixelFormat::Yuv410p, *b"YUV9"),
    (PixelFormat::Yuv411p, *b"Y41B"),
    (PixelFormat::Yuv440p, *b"440P"),
    (PixelFormat::Yuva420p, tag(b'Y', b'4', 11, 8)),
    (PixelFormat::Yuva422p, tag(b'Y', b'4', 10, 8)),
    (PixelFormat::Yuva444p, tag(b'Y', b'4', 0, 8)),
    (PixelFormat::Yuv420p10le, tag(b'Y', b'3', 11, 10)),
    (PixelFormat::Yuv422p10le, tag(b'Y', b'3', 10, 10)),
    (PixelFormat::Yuv444p10le, tag(b'Y', b'3', 0, 10)),
    (PixelFormat::Yuv420p12le, tag(b'Y', b'3', 11, 12)),
    (PixelFormat::Yuv422p12le, tag(b'Y', b'3', 10, 12)),
    (PixelFormat::Yuv444p12le, tag(b'Y', b'3', 0, 12)),
    (PixelFormat::Yuv420p16le, tag(b'Y', b'3', 11, 16)),
    (PixelFormat::Yuv422p16le, tag(b'Y', b'3', 10, 16)),
    (PixelFormat::Yuv444p16le, tag(b'Y', b'3', 0, 16)),
    (PixelFormat::Yuva420p10le, tag(b'Y', b'4', 11, 10)),
    (PixelFormat::Yuva422p10le, tag(b'Y', b'4', 10, 10)),
    (PixelFormat::Yuva444p10le, tag(b'Y', b'4', 0, 10)),
    (PixelFormat::Yuva422p12le, tag(b'Y', b'4', 10, 12)),
    (PixelFormat::Yuva444p12le, tag(b'Y', b'4', 0, 12)),
    (PixelFormat::Nv12, *b"NV12"),
    (PixelFormat::Nv21, *b"NV21"),
    (PixelFormat::Yuyv422, *b"YUY2"),
    (PixelFormat::Uyvy422, *b"UYVY"),
    (PixelFormat::Gray8, *b"Y800"),
    (PixelFormat::Gray10le, tag(b'Y', b'1', 0, 10)),
    (PixelFormat::Gray12le, tag(b'Y', b'1', 0, 12)),
    (PixelFormat::Gray16le, tag(b'Y', b'1', 0, 16)),
    (PixelFormat::Ya8, tag(b'Y', b'2', 0, 8)),
    (PixelFormat::Rgb24, tag(b'R', b'G', b'B', 24)),
    (PixelFormat::Bgr24, tag(b'B', b'G', b'R', 24)),
    (PixelFormat::Rgba, *b"RGBA"),
    (PixelFormat::Bgra, *b"BGRA"),
    (PixelFormat::Argb, *b"ARGB"),
    (PixelFormat::Abgr, *b"ABGR"),
    (PixelFormat::Bgr0, tag(b'B', b'G', b'R', 0)),
    (PixelFormat::Rgb0, tag(b'R', b'G', b'B', 0)),
    (PixelFormat::Rgb48le, tag(b'R', b'G', b'B', 48)),
    (PixelFormat::Rgba64le, tag(b'R', b'B', b'A', 64)),
    (PixelFormat::Rgb8, tag(b'R', b'G', b'B', 8)),
    (PixelFormat::Bgr8, tag(b'B', b'G', b'R', 8)),
    (PixelFormat::Gbrp, tag(b'G', b'3', 0, 8)),
    (PixelFormat::Gbrap, tag(b'G', b'4', 0, 8)),
    (PixelFormat::Gbrp10le, tag(b'G', b'3', 0, 10)),
    (PixelFormat::Gbrap10le, tag(b'G', b'4', 0, 10)),
    (PixelFormat::Gbrp12le, tag(b'G', b'3', 0, 12)),
    (PixelFormat::Gbrap12le, tag(b'G', b'4', 0, 12)),
    (PixelFormat::Pal8, tag(b'P', b'A', b'L', 8)),
    (PixelFormat::MonoWhite, *b"B1W0"),
    (PixelFormat::MonoBlack, *b"B0W1"),
];

/// PCM tags that are not WAVE format tags: (codec, tag).
const PCM_TAGS: &[(CodecId, [u8; 4])] = &[
    (CodecId::PcmS16le, tag(b'P', b'S', b'D', 16)),
    (CodecId::PcmS16be, tag(16, b'D', b'S', b'P')),
    (CodecId::PcmU8, tag(b'P', b'U', b'D', 8)),
    (CodecId::PcmS8, tag(b'P', b'S', b'D', 8)),
    (CodecId::PcmS24le, tag(b'P', b'S', b'D', 24)),
    (CodecId::PcmS24be, tag(24, b'D', b'S', b'P')),
    (CodecId::PcmS32le, tag(b'P', b'S', b'D', 32)),
    (CodecId::PcmS32be, tag(32, b'D', b'S', b'P')),
    (CodecId::PcmF32le, tag(b'P', b'F', b'D', 32)),
    (CodecId::PcmF32be, tag(32, b'D', b'F', b'P')),
    (CodecId::PcmF64le, tag(b'P', b'F', b'D', 64)),
    (CodecId::PcmF64be, tag(64, b'D', b'F', b'P')),
    (CodecId::PcmU16le, tag(b'P', b'U', b'D', 16)),
    (CodecId::PcmU16be, tag(16, b'D', b'U', b'P')),
];

/// Tags of the other codecs that have their own NUT tag: (codec, tag).
const OTHER_TAGS: &[(CodecId, [u8; 4])] = &[
    (CodecId::Opus, *b"Opus"),
    (CodecId::WavPack, *b"wvpk"),
    (CodecId::Ass, *b"SSA\0"),
    (CodecId::MovText, *b"tx3g"),
    (CodecId::Text, *b"UTF8"),
    (CodecId::DvdSubtitle, *b"DVDS"),
    (CodecId::DvbSubtitle, *b"DVBS"),
];

/// What the muxer accepts. The first entries are the fallbacks when a build lacks the
/// encoders of ffmpeg's defaults for NUT (`mpeg4` + `mp3`).
pub const CODECS: &[CodecId] = &[
    CodecId::H264,
    CodecId::Mpeg4,
    CodecId::Hevc,
    CodecId::Vvc,
    CodecId::Av1,
    CodecId::Vp8,
    CodecId::Vp9,
    CodecId::Mjpeg,
    CodecId::Png,
    CodecId::RawVideo,
    CodecId::Mpeg1Video,
    CodecId::Mpeg2Video,
    CodecId::H263,
    CodecId::Flv1,
    CodecId::Theora,
    CodecId::ProRes,
    CodecId::DnxHd,
    CodecId::HuffYuv,
    CodecId::FfvHuff,
    CodecId::Ffv1,
    CodecId::UtVideo,
    CodecId::DvVideo,
    CodecId::Wmv3,
    CodecId::Vc1,
    CodecId::Cinepak,
    CodecId::Fffv,
    CodecId::Mp3,
    CodecId::Aac,
    CodecId::Mp2,
    CodecId::Ac3,
    CodecId::Eac3,
    CodecId::Dts,
    CodecId::Flac,
    CodecId::Opus,
    CodecId::Vorbis,
    CodecId::WavPack,
    CodecId::Wmav1,
    CodecId::Wmav2,
    CodecId::AdpcmMs,
    CodecId::AdpcmImaWav,
    CodecId::AdpcmG722,
    CodecId::PcmS16le,
    CodecId::PcmS16be,
    CodecId::PcmU8,
    CodecId::PcmS8,
    CodecId::PcmS24le,
    CodecId::PcmS24be,
    CodecId::PcmS32le,
    CodecId::PcmS32be,
    CodecId::PcmF32le,
    CodecId::PcmF32be,
    CodecId::PcmF64le,
    CodecId::PcmF64be,
    CodecId::PcmU16le,
    CodecId::PcmU16be,
    CodecId::PcmAlaw,
    CodecId::PcmMulaw,
    CodecId::Ass,
    CodecId::MovText,
    CodecId::Text,
    CodecId::DvdSubtitle,
    CodecId::DvbSubtitle,
];

/// The tag the muxer writes for a stream, `None` when NUT cannot name the codec.
fn fourcc_of(p: &CodecParameters) -> Option<[u8; 4]> {
    let id = p.codec_id;
    match id {
        CodecId::RawVideo => {
            let fmt = p.pix_fmt?;
            return RAW_TAGS.iter().find(|(f, _)| *f == fmt).map(|(_, t)| *t);
        }
        // Length-prefixed NAL units are announced with the MP4 sample entry names.
        CodecId::H264 if h26x::is_mp4_extradata(&p.extradata) => return Some(*b"avc1"),
        CodecId::Eac3 => return Some(0x2000u32.to_le_bytes()),
        _ => {}
    }
    if let Some((_, t)) = PCM_TAGS.iter().chain(OTHER_TAGS).find(|(c, _)| *c == id) {
        return Some(*t);
    }
    match p.media_type {
        MediaType::Video => crate::avi::video_tag(p),
        MediaType::Audio => crate::avi::audio_tag(id).map(|t| (t as u32).to_le_bytes()),
        _ => None,
    }
}

/// Codec (and raw pixel format) named by a tag.
fn codec_of(class: u64, fourcc: &[u8]) -> (CodecId, Option<PixelFormat>) {
    let mut t = [0u8; 4];
    let n = fourcc.len().min(4);
    t[..n].copy_from_slice(&fourcc[..n]);
    match class {
        0 => {
            if let Some((f, _)) = RAW_TAGS.iter().find(|(_, x)| *x == t) {
                return (CodecId::RawVideo, Some(*f));
            }
            (crate::avi::video_codec(t), None)
        }
        1 => {
            if let Some((c, _)) = PCM_TAGS.iter().chain(OTHER_TAGS).find(|(_, x)| *x == t) {
                return (*c, None);
            }
            if t[2] == 0 && t[3] == 0 {
                let wave = u16::from_le_bytes([t[0], t[1]]);
                // Uncompressed audio always has one of the PCM tags above.
                if wave != 1 && wave != 3 {
                    return (crate::avi::audio_codec(wave, 16), None);
                }
            }
            (CodecId::Unknown, None)
        }
        2 => (OTHER_TAGS.iter().find(|(_, x)| *x == t).map_or(CodecId::Unknown, |(c, _)| *c), None),
        _ => (CodecId::Unknown, None),
    }
}

/// Tag names that differ between NUT and the generic names: (NUT, generic).
const TAG_NAMES: &[(&str, &str)] = &[
    ("Author", "artist"),
    ("X-CreationTime", "date"),
    ("SourceFilename", "filename"),
    ("X-Language", "language"),
    ("X-Disposition", "disposition"),
    ("X-Replaces", "replaces"),
    ("X-Depends", "depends"),
    ("X-Uses", "uses"),
    ("X-UploaderName", "uploader"),
];

fn nut_tag_name(generic: &str) -> &str {
    TAG_NAMES.iter().find(|(_, g)| g.eq_ignore_ascii_case(generic)).map_or(generic, |(n, _)| n)
}

fn generic_tag_name(nut: &str) -> &str {
    TAG_NAMES.iter().find(|(n, _)| *n == nut).map_or(nut, |(_, g)| g)
}

/// How many frames a decoder holds back for reordering (`decode_delay`).
fn decode_delay(p: &CodecParameters) -> u64 {
    match p.codec_id {
        CodecId::H264 => {
            let sps = if h26x::is_mp4_extradata(&p.extradata) {
                AvcConfig::parse(&p.extradata).ok()
            } else {
                AvcConfig::from_annexb(&p.extradata)
            }
            .and_then(|c| c.sps.into_iter().next());
            sps.and_then(|s| H264Sps::parse(&s).ok()).map_or(0, |s| s.reorder_depth().min(16) as u64)
        }
        CodecId::Hevc => hevc_sps(&p.extradata).map_or(0, |s| s.num_reorder_pics.min(16) as u64),
        CodecId::Mpeg1Video | CodecId::Mpeg2Video => 1,
        CodecId::Mpeg4 => p.b_pictures.into(),
        _ => 0,
    }
}

fn hevc_sps(extradata: &[u8]) -> Option<HevcSps> {
    let nals: Vec<Vec<u8>> = match HvccConfig::parse(extradata) {
        Ok(c) => c.nals,
        Err(_) => h26x::annexb_nals(extradata).into_iter().map(|n| n.to_vec()).collect(),
    };
    nals.iter().find(|n| crate::nalu::hevc_nal_type(n) == HEVC_NAL_SPS).and_then(|n| HevcSps::parse(n).ok())
}

// ---------------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------------

struct MuxStream {
    tb: Rational,
    tb_id: usize,
    max_pts_distance: i64,
    last_pts: i64,
    /// Position of the syncpoint in front of the latest key frame of this stream.
    key_syncpoint: Option<u64>,
    last_was_key: bool,
    /// For every syncpoint interval: the pts of its first key frame (index entry `j + 1`
    /// describes the frames after syncpoint `j`).
    key_pts: Vec<Option<i64>>,
}

struct NutMuxer {
    out: Output,
    streams: Vec<MuxStream>,
    time_bases: Vec<Rational>,
    chapters: Vec<Chapter>,
    syncpoints: Vec<u64>,
    /// Largest pts written, with the index of its time base.
    max_pts: Option<(i64, usize)>,
    scratch: Vec<u8>,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(NutMuxer {
        out,
        streams: Vec::new(),
        time_bases: Vec::new(),
        chapters: Vec::new(),
        syncpoints: Vec::new(),
        max_pts: None,
        scratch: Vec::new(),
    }))
}

/// The time base of a stream: at least `1/48000` precision, as ffmpeg's NUT muxer picks it,
/// so that files made by both tools carry the same timestamps.
fn choose_time_base(tb: Rational) -> Rational {
    let mut q = if tb.num > 0 && tb.den > 0 { tb.reduced() } else { Rational::new(1, 1000) };
    for f in [2, 3, 5, 7, 11, 13] {
        while q.den / q.num < 48000 && q.num % f == 0 {
            q.num /= f;
        }
    }
    while q.den / q.num < 48000 && q.den < (1 << 24) {
        q.den <<= 1;
    }
    q
}

fn info_packet(stream_plus1: u64, chapter: Option<(i64, u64, u64)>, items: &[(String, String)]) -> Vec<u8> {
    let mut b = Vec::new();
    put_v(&mut b, stream_plus1);
    let (id, start, len) = chapter.unwrap_or((0, 0, 0));
    put_s(&mut b, id);
    put_v(&mut b, start);
    put_v(&mut b, len);
    put_v(&mut b, items.len() as u64);
    for (k, v) in items {
        put_vb(&mut b, k.as_bytes());
        put_s(&mut b, -1);
        put_vb(&mut b, v.as_bytes());
    }
    packet(INFO_STARTCODE, &b)
}

impl NutMuxer {
    fn time_base_id(&mut self, tb: Rational) -> usize {
        match self.time_bases.iter().position(|t| t.num == tb.num && t.den == tb.den) {
            Some(i) => i,
            None => {
                self.time_bases.push(tb);
                self.time_bases.len() - 1
            }
        }
    }

    fn main_header(&self, stream_count: usize) -> Vec<u8> {
        let mut b = Vec::new();
        put_v(&mut b, 3); // version
        put_v(&mut b, stream_count as u64);
        put_v(&mut b, MAX_DISTANCE);
        put_v(&mut b, self.time_bases.len() as u64);
        for tb in &self.time_bases {
            put_v(&mut b, tb.num as u64);
            put_v(&mut b, tb.den as u64);
        }
        // Frame code table. Code 0 and 255 are invalid, 'N' is skipped by the format, and
        // every other code means "all fields are coded in the frame header".
        for (flags, count) in [(FLAG_INVALID, 1u64), (FLAG_CODED, 253), (FLAG_INVALID, 1)] {
            put_v(&mut b, flags);
            put_v(&mut b, 6); // fields that follow
            put_s(&mut b, 0); // pts delta
            put_v(&mut b, 1); // size multiplier
            put_v(&mut b, 0); // stream
            put_v(&mut b, 0); // size lsb
            put_v(&mut b, 0); // reserved count
            put_v(&mut b, count);
        }
        put_v(&mut b, 0); // no elision headers
        packet(MAIN_STARTCODE, &b)
    }
}

impl Muxer for NutMuxer {
    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }

    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::arg("nut: no streams"));
        }
        let mut headers = Vec::new();
        let mut infos = Vec::new();
        let global: Vec<(String, String)> =
            metadata.iter().map(|(k, v)| (nut_tag_name(k).to_string(), v.to_string())).collect();
        if !global.is_empty() {
            infos.push(info_packet(0, None, &global));
        }
        for (i, s) in streams.iter().enumerate() {
            let p = &s.params;
            let fourcc = fourcc_of(p)
                .ok_or_else(|| Error::arg(format!("nut: no codec tag defined for stream {i} ({})", p.codec_id)))?;
            let tb = if p.media_type == MediaType::Audio && p.sample_rate > 0 {
                Rational::new(1, p.sample_rate as i64)
            } else {
                choose_time_base(s.time_base)
            };
            let tb_id = self.time_base_id(tb);
            let max_pts_distance = (tb.den / tb.num.max(1)).max(1);
            let class = match p.media_type {
                MediaType::Video => 0,
                MediaType::Audio => 1,
                MediaType::Subtitle => 2,
                _ => 3,
            };
            let mut b = Vec::new();
            put_v(&mut b, i as u64);
            put_v(&mut b, class);
            put_vb(&mut b, &fourcc);
            put_v(&mut b, tb_id as u64);
            put_v(&mut b, MSB_PTS_SHIFT as u64);
            put_v(&mut b, max_pts_distance as u64);
            put_v(&mut b, decode_delay(p));
            put_v(&mut b, 0); // stream flags
            put_vb(&mut b, &p.extradata);
            match class {
                0 => {
                    put_v(&mut b, p.width as u64);
                    put_v(&mut b, p.height as u64);
                    let sar = if p.sar.num > 0 && p.sar.den > 0 { p.sar.reduced() } else { Rational::new(1, 1) };
                    put_v(&mut b, sar.num as u64);
                    put_v(&mut b, sar.den as u64);
                    put_v(&mut b, 0); // colourspace type: unknown
                }
                1 => {
                    put_v(&mut b, p.sample_rate as u64);
                    put_v(&mut b, 1);
                    put_v(&mut b, p.channels as u64);
                }
                _ => {}
            }
            headers.push(packet(STREAM_STARTCODE, &b));

            let mut items: Vec<(String, String)> =
                s.metadata.iter().map(|(k, v)| (nut_tag_name(k).to_string(), v.to_string())).collect();
            // (the ones the format has a name for)
            for d in ["default", "dub", "original", "comment", "lyrics", "karaoke", "forced"] {
                if s.disposition.has(d) {
                    items.push(("Disposition".into(), d.into()));
                }
            }
            if class == 0 && p.frame_rate.num > 0 && p.frame_rate.den > 0 {
                let r = p.frame_rate.reduced();
                items.push(("r_frame_rate".into(), format!("{}/{}", r.num, r.den)));
            }
            if !items.is_empty() {
                infos.push(info_packet(i as u64 + 1, None, &items));
            }
            self.streams.push(MuxStream {
                tb,
                tb_id,
                max_pts_distance,
                last_pts: 0,
                key_syncpoint: None,
                last_was_key: false,
                key_pts: Vec::new(),
            });
        }
        if !self.chapters.is_empty() {
            let millis = self.chapters.iter().all(|c| c.start_us % 1000 == 0 && c.end_us % 1000 == 0);
            let tb = if millis { Rational::new(1, 1000) } else { Rational::MICROS };
            let id = self.time_base_id(tb);
            let count = self.time_bases.len() as u64;
            let chapters = self.chapters.clone();
            for (n, c) in chapters.iter().enumerate() {
                let start = rescale(c.start_us.max(0), Rational::MICROS, tb) as u64;
                let len = rescale((c.end_us - c.start_us).max(0), Rational::MICROS, tb) as u64;
                let items: Vec<(String, String)> =
                    if c.title.is_empty() { Vec::new() } else { vec![("title".into(), c.title.clone())] };
                infos.push(info_packet(0, Some((n as i64 + 1, start * count + id as u64, len)), &items));
            }
        }
        self.out.write(FILE_ID)?;
        let main = self.main_header(streams.len());
        self.out.write(&main)?;
        for h in headers.iter().chain(&infos) {
            self.out.write(h)?;
        }
        Ok(())
    }

    fn write_packet(&mut self, packet_in: &Packet) -> Result<()> {
        let si = packet_in.stream_index;
        let count = self.time_bases.len() as u64;
        let Some(st) = self.streams.get(si) else {
            return Err(Error::invalid("nut: packet for an unknown stream"));
        };
        let (tb, tb_id) = (st.tb, st.tb_id);
        let pts = packet_in
            .pts_or_dts()
            .map(|t| rescale(t, packet_in.time_base, tb))
            .ok_or_else(|| Error::invalid("nut: packet without a timestamp"))?;
        if pts < 0 {
            return Err(Error::invalid("nut: negative timestamps cannot be stored"));
        }
        let dts = packet_in.dts.map_or(pts, |t| rescale(t, packet_in.time_base, tb)).clamp(0, pts);
        let key = packet_in.key;
        let size = packet_in.data.len() as u64;
        let pos = self.out.tell();

        let need_syncpoint = match self.syncpoints.last() {
            None => true,
            Some(&last) => (key && !st.last_was_key) || pos + size + 30 - last >= MAX_DISTANCE,
        };
        if need_syncpoint {
            // The syncpoint from which every stream can be decoded: the earliest of the
            // syncpoints in front of each stream's latest key frame.
            let mut target = pos;
            for (i, s) in self.streams.iter().enumerate() {
                if i == si && key {
                    continue;
                }
                target = target.min(s.key_syncpoint.unwrap_or(pos));
            }
            let mut b = Vec::new();
            put_v(&mut b, dts as u64 * count + tb_id as u64);
            put_v(&mut b, (pos - target) >> 4);
            let sp = packet(SYNCPOINT_STARTCODE, &b);
            self.out.write(&sp)?;
            self.syncpoints.push(pos);
            // Every stream continues from the syncpoint's time.
            for s in self.streams.iter_mut() {
                s.last_pts = fffmpeg_core::rational::rescale_floor(dts, tb, s.tb);
                s.key_pts.resize(self.syncpoints.len() + 1, None);
            }
        }
        let sp_pos = *self.syncpoints.last().unwrap_or(&pos);
        let sp_count = self.syncpoints.len();
        let st = &mut self.streams[si];
        let mut flags = FLAG_STREAM_ID | FLAG_CODED_PTS | FLAG_SIZE_MSB;
        if key {
            flags |= FLAG_KEY;
        }
        if size > 2 * MAX_DISTANCE || (pts - st.last_pts).abs() > st.max_pts_distance {
            flags |= FLAG_CHECKSUM;
        }
        let b = &mut self.scratch;
        b.clear();
        b.push(1); // frame code
        put_v(b, flags);
        put_v(b, si as u64);
        put_v(b, pts as u64 + (1 << MSB_PTS_SHIFT));
        put_v(b, size);
        if flags & FLAG_CHECKSUM != 0 {
            let c = crc(b);
            b.extend_from_slice(&c.to_be_bytes());
        }
        self.out.write(b)?;
        self.out.write(&packet_in.data)?;

        st.last_pts = pts;
        st.last_was_key = key;
        if key {
            st.key_syncpoint = Some(sp_pos);
            if let Some(slot) = st.key_pts.get_mut(sp_count) {
                slot.get_or_insert(pts);
            }
        }
        let later = match self.max_pts {
            None => true,
            Some((m, id)) => rescale(pts, tb, Rational::MICROS) > rescale(m, self.time_bases[id], Rational::MICROS),
        };
        if later {
            self.max_pts = Some((pts, tb_id));
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        if let (Some((max_pts, id)), false) = (self.max_pts, self.syncpoints.is_empty()) {
            let count = self.time_bases.len() as u64;
            let n = self.syncpoints.len();
            let mut b = Vec::new();
            put_v(&mut b, max_pts as u64 * count + id as u64);
            put_v(&mut b, n as u64);
            let mut prev = 0;
            for &p in &self.syncpoints {
                put_v(&mut b, (p >> 4) - prev);
                prev = p >> 4;
            }
            for s in &self.streams {
                // Entry j says whether the stream has a key frame between syncpoints j-1 and
                // j, as a bit mask over groups of syncpoints, followed by the key frame times.
                let mut last = -1i64;
                let mut has = vec![None; n];
                for (j, slot) in has.iter_mut().enumerate().skip(1) {
                    if let Some(Some(p)) = s.key_pts.get(j) {
                        if *p > last {
                            *slot = Some(*p - last);
                            last = *p;
                        }
                    }
                }
                for group in has.chunks(32) {
                    let mut x = 1u64 << group.len();
                    for (k, h) in group.iter().enumerate() {
                        x |= (h.is_some() as u64) << k;
                    }
                    put_v(&mut b, x << 1);
                    for d in group.iter().flatten() {
                        put_v(&mut b, *d as u64);
                    }
                }
            }
            // The index ends with its own total length, so that it can be found from the end.
            let forward = b.len() as u64 + 8 + 4;
            let mut len_bytes = Vec::new();
            put_v(&mut len_bytes, forward);
            let total = 8 + len_bytes.len() as u64 + if forward > 4096 { 4 } else { 0 } + forward;
            b.extend_from_slice(&total.to_be_bytes());
            let p = packet(INDEX_STARTCODE, &b);
            self.out.write(&p)?;
        }
        self.out.flush()
    }
}

// ---------------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct FrameCode {
    flags: u64,
    stream: u64,
    size_mul: u64,
    size_lsb: u64,
    pts_delta: i64,
    reserved: u64,
    header_idx: u64,
}

struct DemuxStream {
    msb_pts_shift: u32,
    last_pts: i64,
    decode_delay: usize,
    /// The pts values of the frames a decoder would still hold, ascending.
    reorder: Vec<i64>,
    /// Packets of this stream in the queue that still wait for their dts.
    unresolved: usize,
    frame_duration: i64,
}

struct NutDemuxer {
    input: Input,
    streams: Vec<Stream>,
    state: Vec<DemuxStream>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    time_bases: Vec<Rational>,
    codes: Vec<FrameCode>,
    elision: Vec<Vec<u8>>,
    max_distance: u64,
    data_start: u64,
    duration_us: Option<i64>,
    queue: VecDeque<Packet>,
    eof: bool,
}

enum Item {
    Frame(Packet),
    /// (position, time in microseconds, back pointer in bytes)
    Syncpoint(u64, i64, u64),
    Other,
}

fn class_media(class: u64) -> MediaType {
    match class {
        0 => MediaType::Video,
        1 => MediaType::Audio,
        2 => MediaType::Subtitle,
        _ => MediaType::Data,
    }
}

/// Fill in what the codec configuration says about a stream.
fn finish_params(p: &mut CodecParameters) {
    let e = p.extradata.clone();
    match p.codec_id {
        CodecId::H264 => {
            let cfg = if h26x::is_mp4_extradata(&e) { AvcConfig::parse(&e).ok() } else { AvcConfig::from_annexb(&e) };
            if let Some(sps) = cfg.and_then(|c| c.sps.into_iter().next()) {
                if let Ok(info) = h26x::parse_h264_sps(&sps) {
                    p.profile = Some(info.profile as i32);
                    p.level = Some(info.level as i32);
                    if p.width == 0 || p.height == 0 {
                        p.width = info.width;
                        p.height = info.height;
                    }
                }
                p.pix_fmt = H264Sps::parse(&sps).ok().and_then(|s| s.pix_fmt());
            }
        }
        CodecId::Hevc => {
            if let Some(s) = hevc_sps(&e) {
                p.profile = Some(s.profile() as i32);
                p.level = Some(s.level() as i32);
                p.pix_fmt = s.pix_fmt();
                if p.width == 0 || p.height == 0 {
                    p.width = s.width;
                    p.height = s.height;
                }
            }
        }
        CodecId::Av1 => {
            if let Some((s, _)) = crate::av1::sequence_header_from_extradata(&e) {
                let (w, h) = (p.width, p.height);
                s.apply(p);
                if w > 0 && h > 0 {
                    p.width = w;
                    p.height = h;
                }
            }
        }
        CodecId::Vp8 | CodecId::Flv1 | CodecId::Mpeg1Video => p.pix_fmt = Some(PixelFormat::Yuv420p),
        CodecId::Aac => {
            p.frame_size = 1024;
            if let Ok((_, rate, ch)) = h26x::aac_parse_asc(&e) {
                // The stream header carries the output rate (it differs with SBR).
                if p.sample_rate == 0 {
                    p.sample_rate = rate;
                }
                if p.channels == 0 {
                    p.channels = ch as u16;
                }
            }
        }
        CodecId::Opus => {
            if e.len() >= 12 && e.starts_with(b"OpusHead") {
                p.initial_padding = u16::from_le_bytes([e[10], e[11]]) as u32;
            }
        }
        CodecId::Flac => {
            let info = if e.starts_with(b"fLaC") && e.len() >= 42 { e[8..42].to_vec() } else { e };
            if info.len() >= 18 {
                let v = u64::from_be_bytes([
                    info[10], info[11], info[12], info[13], info[14], info[15], info[16], info[17],
                ]);
                p.bits_per_sample = ((v >> 36) & 31) as u32 + 1;
            }
            p.extradata = info;
        }
        CodecId::Vorbis | CodecId::Theora => {
            // Headers stored as three 16 bit length prefixed blocks become Xiph lacing.
            if let Some(laced) = xiph_from_length_prefixed(&e) {
                p.extradata = laced;
            }
        }
        CodecId::Ac3 => p.frame_size = 1536,
        CodecId::Mp2 => p.frame_size = 1152,
        id => {
            if let Some(bits) = id.pcm_bits() {
                p.bits_per_sample = bits;
                p.block_align = bits / 8 * p.channels as u32;
                p.bit_rate = p.sample_rate as u64 * p.channels as u64 * bits as u64;
                p.sample_fmt = Some(match id {
                    CodecId::PcmU8 | CodecId::PcmS8 => SampleFormat::U8,
                    CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::F32,
                    CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::F64,
                    _ if bits > 16 => SampleFormat::S32,
                    _ => SampleFormat::S16,
                });
            }
        }
    }
}

fn xiph_from_length_prefixed(e: &[u8]) -> Option<Vec<u8>> {
    if e.first() == Some(&2) || e.len() < 6 {
        return None;
    }
    let mut parts = Vec::new();
    let mut p = 0;
    while p + 2 <= e.len() && parts.len() < 3 {
        let n = u16::from_be_bytes([e[p], e[p + 1]]) as usize;
        p += 2;
        parts.push(e.get(p..p + n)?);
        p += n;
    }
    if parts.len() != 3 || p != e.len() {
        return None;
    }
    let mut out = vec![2u8];
    for part in &parts[..2] {
        let mut n = part.len();
        while n >= 255 {
            out.push(255);
            n -= 255;
        }
        out.push(n as u8);
    }
    for part in parts {
        out.extend_from_slice(part);
    }
    Some(out)
}

/// Samples in one packet of a stream, 0 when it cannot be told without decoding.
fn audio_samples(p: &CodecParameters, data: &[u8]) -> i64 {
    if p.block_align > 0 && p.codec_id.is_pcm() {
        return (data.len() / p.block_align as usize) as i64;
    }
    match p.codec_id {
        CodecId::Mp3 | CodecId::Mp2 | CodecId::Mp1 => MpaHeader::parse(data).map_or(0, |h| h.samples as i64),
        CodecId::Opus => opus_samples(data),
        CodecId::AdpcmG722 => 2 * data.len() as i64,
        _ => p.frame_size as i64,
    }
}

/// Duration of an Opus packet at 48 kHz, from its TOC byte.
fn opus_samples(data: &[u8]) -> i64 {
    let Some(&toc) = data.first() else { return 0 };
    let config = toc >> 3;
    let frame = match config {
        0..=11 => [480, 960, 1920, 2880][(config & 3) as usize],
        12..=15 => [480, 960][(config & 1) as usize],
        _ => [120, 240, 480, 960][(config & 3) as usize],
    };
    let frames = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => data.get(1).map_or(0, |b| (b & 0x3f) as i64),
    };
    frame * frames
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    // Skip the file id; a stream cut out of the middle starts at any startcode.
    let head = input.peek(FILE_ID.len())?;
    if head == FILE_ID {
        input.skip(FILE_ID.len() as u64)?;
    }
    let mut d = NutDemuxer {
        input,
        streams: Vec::new(),
        state: Vec::new(),
        metadata: Metadata::new(),
        chapters: Vec::new(),
        time_bases: Vec::new(),
        codes: Vec::new(),
        elision: vec![Vec::new()],
        max_distance: MAX_DISTANCE,
        data_start: 0,
        duration_us: None,
        queue: VecDeque::new(),
        eof: false,
    };
    d.read_headers()?;
    d.data_start = d.input.tell();
    d.read_index();
    // Read ahead until every stream has shown its first packet: the start times.
    let mut seen = vec![false; d.streams.len()];
    let mut scanned = 0;
    while scanned < 256 && !seen.iter().all(|s| *s) {
        match d.next_item() {
            Ok(Item::Frame(p)) => {
                scanned += 1;
                let i = p.stream_index;
                if !seen[i] {
                    seen[i] = true;
                    d.streams[i].start_time = p.pts;
                }
                d.enqueue(p);
            }
            Ok(_) => {}
            Err(Error::Eof) => {
                d.eof = true;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(Box::new(d))
}

impl NutDemuxer {
    /// Find the next startcode at or after the current position. `Eof` when there is none.
    fn find_startcode(&mut self, wanted: Option<u64>) -> Result<u64> {
        loop {
            let buf = self.input.peek(64 * 1024)?;
            if buf.len() < 8 {
                return Err(Error::Eof);
            }
            let mut found = None;
            for i in 0..=buf.len() - 8 {
                if buf[i] != b'N' {
                    continue;
                }
                let code = u64::from_be_bytes([
                    buf[i],
                    buf[i + 1],
                    buf[i + 2],
                    buf[i + 3],
                    buf[i + 4],
                    buf[i + 5],
                    buf[i + 6],
                    buf[i + 7],
                ]);
                let known = matches!(
                    code,
                    MAIN_STARTCODE | STREAM_STARTCODE | SYNCPOINT_STARTCODE | INDEX_STARTCODE | INFO_STARTCODE
                );
                if known && wanted.is_none_or(|w| w == code) {
                    found = Some((i, code));
                    break;
                }
            }
            match found {
                Some((i, code)) => {
                    self.input.skip(i as u64)?;
                    return Ok(code);
                }
                None => {
                    let n = buf.len() - 7;
                    self.input.skip(n as u64)?;
                }
            }
        }
    }

    /// Read the packet at the current position (which is at a startcode): its payload
    /// without the trailing checksum.
    fn read_packet_body(&mut self) -> Result<Vec<u8>> {
        self.input.skip(8)?;
        let head = self.input.peek(16)?;
        let mut c = Cur::new(head);
        let forward = c.v()?;
        let used = c.p;
        self.input.skip(used as u64)?;
        if forward > 4096 {
            self.input.skip(4)?;
        }
        if !(4..=MAX_HEADER_PACKET).contains(&forward) {
            return Err(Error::invalid("nut: packet size out of range"));
        }
        let mut body = self.input.read_vec(forward as usize).map_err(|_| Error::invalid("nut: truncated packet"))?;
        body.truncate(forward as usize - 4);
        Ok(body)
    }

    fn read_headers(&mut self) -> Result<()> {
        if self.find_startcode(Some(MAIN_STARTCODE)).is_err() {
            return Err(Error::invalid("nut: no main header found"));
        }
        let body = self.read_packet_body()?;
        let stream_count = self.parse_main(&body)?;
        let mut pending: Vec<Option<(Stream, DemuxStream)>> = (0..stream_count).map(|_| None).collect();
        let mut infos: Vec<Vec<u8>> = Vec::new();
        loop {
            let code = match self.find_startcode(None) {
                Ok(c) => c,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            match code {
                SYNCPOINT_STARTCODE | INDEX_STARTCODE => break,
                STREAM_STARTCODE => {
                    let body = self.read_packet_body()?;
                    if let Some((id, s, st)) = self.parse_stream(&body)? {
                        if id < pending.len() && pending[id].is_none() {
                            pending[id] = Some((s, st));
                        }
                    }
                }
                INFO_STARTCODE => infos.push(self.read_packet_body()?),
                _ => {
                    // A repeated main header.
                    self.read_packet_body()?;
                }
            }
        }
        for (i, slot) in pending.into_iter().enumerate() {
            let (mut s, st) = slot.ok_or_else(|| Error::invalid(format!("nut: no header for stream {i}")))?;
            s.index = i;
            s.id = i as u64;
            self.streams.push(s);
            self.state.push(st);
        }
        for body in infos {
            // Damaged info packets only lose tags.
            let _ = self.parse_info(&body);
        }
        for (s, st) in self.streams.iter_mut().zip(self.state.iter_mut()) {
            let p = &mut s.params;
            if p.media_type == MediaType::Video && p.frame_rate.num > 0 && p.frame_rate.den > 0 {
                st.frame_duration = rescale(1, p.frame_rate.inv(), s.time_base);
            }
        }
        Ok(())
    }

    fn parse_main(&mut self, body: &[u8]) -> Result<usize> {
        let mut c = Cur::new(body);
        let version = c.v()?;
        if !(2..=4).contains(&version) {
            return Err(Error::unsupported(format!("nut: version {version} is not supported")));
        }
        if version > 3 {
            c.v()?; // minor version
        }
        let stream_count = c.v()?;
        if stream_count == 0 || stream_count > 4096 {
            return Err(Error::invalid("nut: invalid stream count"));
        }
        self.max_distance = c.v()?.min(65536);
        let tb_count = c.v()?;
        if tb_count == 0 || tb_count > 4096 {
            return Err(Error::invalid("nut: invalid time base count"));
        }
        self.time_bases.clear();
        for _ in 0..tb_count {
            let (num, den) = (c.v()?, c.v()?);
            if num == 0 || den == 0 || num > i32::MAX as u64 || den > i32::MAX as u64 {
                return Err(Error::invalid("nut: invalid time base"));
            }
            self.time_bases.push(Rational::new(num as i64, den as i64));
        }
        let mut codes = vec![FrameCode::default(); 256];
        let (mut pts, mut mul, mut stream, mut header_idx) = (0i64, 1u64, 0u64, 0u64);
        let mut i = 0usize;
        while i < 256 {
            let flags = c.v()?;
            let fields = c.v()?;
            if fields > 0 {
                pts = c.s()?;
            }
            if fields > 1 {
                mul = c.v()?;
            }
            if fields > 2 {
                stream = c.v()?;
            }
            let size = if fields > 3 { c.v()? } else { 0 };
            let reserved = if fields > 4 { c.v()? } else { 0 };
            let count = if fields > 5 { c.v()? } else { mul.wrapping_sub(size) };
            if fields > 6 {
                c.s()?; // match time delta
            }
            if fields > 7 {
                header_idx = c.v()?;
            }
            for _ in 8..fields.min(64) {
                c.v()?;
            }
            if count == 0 || count > 256 || i + count as usize > 256 + 1 || stream >= stream_count {
                return Err(Error::invalid("nut: invalid frame code table"));
            }
            if mul == 0 || mul > 16384 || size.checked_add(count).is_none_or(|e| e > mul + 256) {
                // `mul` only matters for valid codes, but a zero would divide nothing: keep sane.
                if flags & FLAG_INVALID == 0 {
                    return Err(Error::invalid("nut: invalid frame code table"));
                }
            }
            let mut j = 0;
            while j < count && i < 256 {
                if i == b'N' as usize {
                    codes[i].flags = FLAG_INVALID;
                    i += 1;
                    continue;
                }
                codes[i] = FrameCode {
                    flags,
                    stream,
                    size_mul: mul,
                    size_lsb: size + j,
                    pts_delta: pts,
                    reserved,
                    header_idx,
                };
                i += 1;
                j += 1;
            }
        }
        self.codes = codes;
        self.elision = vec![Vec::new()];
        if c.left() > 0 {
            let n = c.v()?;
            if n > 127 {
                return Err(Error::invalid("nut: too many elision headers"));
            }
            for _ in 0..n {
                self.elision.push(c.vb()?.to_vec());
            }
        }
        Ok(stream_count as usize)
    }

    fn parse_stream(&mut self, body: &[u8]) -> Result<Option<(usize, Stream, DemuxStream)>> {
        let mut c = Cur::new(body);
        let id = c.v()?;
        let class = c.v()?;
        let fourcc = c.vb()?;
        let tb_id = c.v()? as usize;
        let msb_pts_shift = c.v()?;
        c.v()?; // max pts distance
        let delay = c.v()?;
        c.v()?; // stream flags
        let extradata = c.vb()?.to_vec();
        if tb_id >= self.time_bases.len() || msb_pts_shift > 16 || delay > 1000 {
            return Err(Error::invalid("nut: invalid stream header"));
        }
        let (codec, pix_fmt) = codec_of(class, fourcc);
        let mut p = CodecParameters::new(codec);
        p.media_type = class_media(class);
        if fourcc.len() == 4 {
            p.codec_tag = u32::from_le_bytes([fourcc[0], fourcc[1], fourcc[2], fourcc[3]]);
        }
        p.extradata = extradata;
        match class {
            0 => {
                let (w, h, sw, sh) = (c.v()?, c.v()?, c.v()?, c.v()?);
                c.v()?; // colourspace type
                if w == 0 || h == 0 || w > 65535 || h > 65535 {
                    return Err(Error::invalid("nut: invalid picture size"));
                }
                p.width = w as usize;
                p.height = h as usize;
                if sw > 0 && sh > 0 && sw <= i32::MAX as u64 && sh <= i32::MAX as u64 {
                    p.sar = Rational::new(sw as i64, sh as i64);
                }
                p.pix_fmt = pix_fmt;
            }
            1 => {
                let (num, den, ch) = (c.v()?, c.v()?, c.v()?);
                if den == 0 || num / den == 0 || num / den > 10_000_000 || ch == 0 || ch > 255 {
                    return Err(Error::invalid("nut: invalid audio parameters"));
                }
                p.sample_rate = (num / den) as u32;
                p.channels = ch as u16;
            }
            _ => {}
        }
        finish_params(&mut p);
        let s = Stream::new(id as usize, p, self.time_bases[tb_id]);
        let st = DemuxStream {
            msb_pts_shift: msb_pts_shift as u32,
            last_pts: 0,
            decode_delay: delay as usize,
            reorder: Vec::new(),
            unresolved: 0,
            frame_duration: 0,
        };
        if id > 4096 {
            return Ok(None);
        }
        Ok(Some((id as usize, s, st)))
    }

    fn parse_info(&mut self, body: &[u8]) -> Result<()> {
        let mut c = Cur::new(body);
        let stream_plus1 = c.v()? as usize;
        let chapter_id = c.s()?;
        let start = c.v()?;
        let len = c.v()?;
        let count = c.v()?;
        let mut items: Vec<(String, String)> = Vec::new();
        for _ in 0..count.min(4096) {
            let name = String::from_utf8_lossy(c.vb()?).into_owned();
            let kind = c.s()?;
            let value = match kind {
                -1 => String::from_utf8_lossy(c.vb()?).into_owned(),
                -2 => {
                    c.vb()?;
                    c.vb()?;
                    continue;
                }
                -3 => c.s()?.to_string(),
                -4 => {
                    c.v()?;
                    continue;
                }
                k if k < -4 => format!("{}/{}", c.s()?, -k - 4),
                k => k.to_string(),
            };
            items.push((name, value));
        }
        if stream_plus1 == 0 && chapter_id > 0 {
            let n = self.time_bases.len() as u64;
            let tb = self.time_bases[(start % n) as usize];
            let start_us = rescale((start / n).min(i64::MAX as u64 / 2) as i64, tb, Rational::MICROS);
            let end_us = start_us.saturating_add(rescale(len.min(i64::MAX as u64 / 2) as i64, tb, Rational::MICROS));
            let title = items.iter().find(|(k, _)| k == "title").map(|(_, v)| v.clone()).unwrap_or_default();
            self.chapters.push(Chapter { start_us, end_us, title });
        } else if stream_plus1 == 0 {
            for (k, v) in items {
                self.metadata.set(generic_tag_name(&k), v);
            }
        } else if let Some(s) = self.streams.get_mut(stream_plus1 - 1) {
            for (k, v) in items {
                match k.as_str() {
                    "Disposition" => {
                        s.disposition.set(&v, true);
                    }
                    "r_frame_rate" => {
                        if let Some(r) = Rational::parse(&v).filter(|r| r.num > 0 && r.den > 0) {
                            s.params.frame_rate = r;
                        }
                    }
                    _ => s.metadata.set(generic_tag_name(&k), v),
                }
            }
        }
        Ok(())
    }

    /// The index at the end of a seekable file gives the time of the last frame.
    fn read_index(&mut self) {
        let Some(size) = self.input.size().filter(|s| self.input.is_seekable() && *s > self.data_start + 32) else {
            return;
        };
        let back = self.input.tell();
        let found = (|| -> Result<i64> {
            self.input.seek(size - 12)?;
            let len = self.input.read_u64be()?;
            if len < 24 || len > size - self.data_start {
                return Err(Error::invalid("nut: no index"));
            }
            self.input.seek(size - len)?;
            if self.input.read_u64be()? != INDEX_STARTCODE {
                return Err(Error::invalid("nut: no index"));
            }
            self.input.seek(size - len)?;
            let body = self.read_packet_body()?;
            let t = Cur::new(&body).v()?;
            let n = self.time_bases.len() as u64;
            Ok(rescale((t / n).min(i64::MAX as u64 / 2) as i64, self.time_bases[(t % n) as usize], Rational::MICROS))
        })();
        if let Ok(us) = found {
            self.duration_us = Some(us);
        }
        let _ = self.input.seek(back);
    }

    fn reset_timestamps(&mut self, t: u64) {
        let n = self.time_bases.len() as u64;
        let tb = self.time_bases[(t % n) as usize];
        let v = (t / n).min(i64::MAX as u64 / 2) as i64;
        for (s, st) in self.streams.iter().zip(self.state.iter_mut()) {
            st.last_pts = fffmpeg_core::rational::rescale_floor(v, tb, s.time_base);
        }
    }

    /// Read the next syncpoint, frame or other packet. `Eof` at the end.
    fn next_item(&mut self) -> Result<Item> {
        let pos = self.input.tell();
        let head = self.input.peek(8)?;
        if head.is_empty() {
            return Err(Error::Eof);
        }
        if head[0] == b'N' {
            if head.len() < 8 {
                return Err(Error::Eof);
            }
            let code = u64::from_be_bytes([head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7]]);
            return match code {
                SYNCPOINT_STARTCODE => {
                    let body = self.read_packet_body()?;
                    let mut c = Cur::new(&body);
                    let t = c.v()?;
                    let back = c.v()?.saturating_mul(16);
                    self.reset_timestamps(t);
                    let n = self.time_bases.len() as u64;
                    let us = rescale(
                        (t / n).min(i64::MAX as u64 / 2) as i64,
                        self.time_bases[(t % n) as usize],
                        Rational::MICROS,
                    );
                    Ok(Item::Syncpoint(pos, us, back))
                }
                MAIN_STARTCODE | STREAM_STARTCODE | INFO_STARTCODE | INDEX_STARTCODE => {
                    self.read_packet_body()?;
                    Ok(Item::Other)
                }
                _ => {
                    // Damaged data: continue at the next syncpoint.
                    self.input.skip(1)?;
                    self.find_startcode(Some(SYNCPOINT_STARTCODE))?;
                    Ok(Item::Other)
                }
            };
        }
        match self.read_frame(pos) {
            Ok(p) => Ok(Item::Frame(p)),
            Err(Error::Eof) => Err(Error::Eof),
            Err(Error::Io(e)) => Err(Error::Io(e)),
            Err(_) => {
                // Damaged frame: continue at the next syncpoint.
                if self.input.tell() == pos {
                    self.input.skip(1)?;
                }
                self.find_startcode(Some(SYNCPOINT_STARTCODE))?;
                Ok(Item::Other)
            }
        }
    }

    fn read_frame(&mut self, pos: u64) -> Result<Packet> {
        let head = self.input.peek(160)?;
        let mut c = Cur::new(head);
        let code = self.codes[head[0] as usize];
        c.p = 1;
        let mut flags = code.flags;
        if flags & FLAG_INVALID != 0 {
            return Err(Error::invalid("nut: invalid frame code"));
        }
        if flags & FLAG_CODED != 0 {
            flags ^= c.v()?;
        }
        let mut stream = code.stream;
        if flags & FLAG_STREAM_ID != 0 {
            stream = c.v()?;
        }
        let si = stream as usize;
        let Some(st) = self.state.get(si) else {
            return Err(Error::invalid("nut: frame of an unknown stream"));
        };
        let pts = if flags & FLAG_CODED_PTS != 0 {
            let coded = c.v()?;
            let limit = 1u64 << st.msb_pts_shift;
            if coded < limit {
                // Only the low bits are stored: the value nearest to the previous pts.
                let mask = limit as i64 - 1;
                let delta = st.last_pts.wrapping_sub(mask / 2);
                ((coded as i64).wrapping_sub(delta) & mask).wrapping_add(delta)
            } else {
                (coded - limit).min(i64::MAX as u64) as i64
            }
        } else {
            st.last_pts.wrapping_add(code.pts_delta)
        };
        let mut size = code.size_lsb;
        if flags & FLAG_SIZE_MSB != 0 {
            size = c.v()?.checked_mul(code.size_mul).and_then(|m| m.checked_add(size)).unwrap_or(u64::MAX);
        }
        if flags & FLAG_MATCH_TIME != 0 {
            c.s()?;
        }
        let mut header_idx = code.header_idx;
        if flags & FLAG_HEADER_IDX != 0 {
            header_idx = c.v()?;
        }
        let mut reserved = code.reserved;
        if flags & FLAG_RESERVED != 0 {
            reserved = c.v()?;
        }
        if reserved > 16 {
            return Err(Error::invalid("nut: too many reserved fields"));
        }
        for _ in 0..reserved {
            c.v()?;
        }
        if flags & FLAG_CHECKSUM != 0 {
            if c.left() < 4 {
                return Err(Error::invalid("nut: truncated frame header"));
            }
            c.p += 4;
        }
        if size > MAX_FRAME {
            return Err(Error::invalid("nut: frame size out of range"));
        }
        if size > 4096 {
            header_idx = 0;
        }
        let elided = self.elision.get(header_idx as usize).ok_or_else(|| Error::invalid("nut: bad header index"))?;
        let stored = size
            .checked_sub(elided.len() as u64)
            .ok_or_else(|| Error::invalid("nut: frame smaller than its elided header"))?;
        let header_len = c.p;
        self.input.skip(header_len as u64)?;
        let mut data = Vec::with_capacity(size as usize);
        data.extend_from_slice(elided);
        let body = self.input.read_vec(stored as usize).map_err(|e| match e {
            Error::Io(e) => Error::Io(e),
            _ => Error::Eof,
        })?;
        data.extend_from_slice(&body);
        if flags & FLAG_SM_DATA != 0 {
            // Side data and metadata blocks in front of the payload (version 4).
            let skip = skip_sm_data(&data).unwrap_or(0);
            data.drain(..skip.min(data.len()));
        }
        self.state[si].last_pts = pts;
        let s = &self.streams[si];
        let mut p = Packet::new(si, data);
        p.pts = Some(pts);
        p.key = flags & FLAG_KEY != 0 || s.params.media_type != MediaType::Video;
        p.pos = Some(pos);
        p.time_base = s.time_base;
        p.duration = match s.params.media_type {
            MediaType::Video => self.state[si].frame_duration,
            MediaType::Audio => {
                let n = audio_samples(&s.params, &p.data);
                if s.params.sample_rate > 0 {
                    rescale(n, Rational::new(1, s.params.sample_rate as i64), s.time_base)
                } else {
                    0
                }
            }
            _ => 0,
        };
        Ok(p)
    }

    /// Give a packet its dts (the specification derives it from the pts of the frames a
    /// decoder with `decode_delay` holds back) and queue it.
    fn enqueue(&mut self, mut p: Packet) {
        let si = p.stream_index;
        let st = &mut self.state[si];
        let pts = p.pts.unwrap_or(0);
        if st.decode_delay == 0 {
            p.dts = Some(pts);
            self.queue.push_back(p);
            return;
        }
        let at = st.reorder.partition_point(|v| *v <= pts);
        st.reorder.insert(at, pts);
        if st.reorder.len() <= st.decode_delay {
            st.unresolved += 1;
            self.queue.push_back(p);
            return;
        }
        let dts = st.reorder.remove(0);
        p.dts = Some(dts);
        if st.unresolved > 0 {
            // The first packets come before the reorder buffer is full: continue the
            // sequence backwards from the first known dts.
            let step = st.reorder.first().map_or(1, |next| (next - dts).max(1));
            let mut k = st.unresolved as i64;
            st.unresolved = 0;
            for q in self.queue.iter_mut().filter(|q| q.stream_index == si && q.dts.is_none()) {
                q.dts = Some(dts - k * step);
                k -= 1;
            }
        }
        self.queue.push_back(p);
    }

    fn clear_state(&mut self) {
        self.queue.clear();
        self.eof = false;
        for st in self.state.iter_mut() {
            st.reorder.clear();
            st.unresolved = 0;
            st.last_pts = 0;
        }
    }

    /// The first syncpoint at or after `from`: (position, time, back pointer).
    fn syncpoint_after(&mut self, from: u64) -> Result<(u64, i64, u64)> {
        self.input.seek(from)?;
        self.find_startcode(Some(SYNCPOINT_STARTCODE))?;
        match self.next_item()? {
            Item::Syncpoint(pos, us, back) => Ok((pos, us, back)),
            _ => Err(Error::Eof),
        }
    }
}

/// Length of the two side data blocks in front of a frame payload.
fn skip_sm_data(data: &[u8]) -> Result<usize> {
    let mut c = Cur::new(data);
    for _ in 0..2 {
        let count = c.v()?;
        for _ in 0..count.min(4096) {
            c.vb()?;
            match c.s()? {
                -1 => {
                    c.vb()?;
                }
                -2 => {
                    c.vb()?;
                    c.vb()?;
                }
                -3 => {
                    c.s()?;
                }
                -4 => {
                    c.v()?;
                }
                k if k < -4 => {
                    c.s()?;
                }
                _ => {}
            }
        }
    }
    Ok(c.p)
}

impl Demuxer for NutDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn chapters(&self) -> &[Chapter] {
        &self.chapters
    }
    fn duration(&self) -> Option<i64> {
        self.duration_us
    }

    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(front) = self.queue.front() {
                if front.dts.is_some() || self.eof {
                    let mut p = self.queue.pop_front().unwrap_or_default();
                    if p.dts.is_none() {
                        p.dts = p.pts;
                    }
                    return Ok(p);
                }
            } else if self.eof {
                return Err(Error::Eof);
            }
            match self.next_item() {
                Ok(Item::Frame(p)) => self.enqueue(p),
                Ok(_) => {}
                Err(Error::Eof) => self.eof = true,
                Err(e) => return Err(e),
            }
        }
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("nut: cannot seek in a non-seekable input"));
        }
        self.clear_state();
        let size = self.input.size().unwrap_or(self.data_start);
        // Bisect on syncpoint times, then walk to the last syncpoint at or before the target.
        let (mut lo, mut hi) = (self.data_start, size);
        while hi - lo > 4 * self.max_distance.max(4096) {
            let mid = lo + (hi - lo) / 2;
            match self.syncpoint_after(mid) {
                Ok((pos, us, _)) if us <= ts_us && pos < hi => lo = pos,
                _ => hi = mid,
            }
        }
        let mut best = match self.syncpoint_after(lo) {
            Ok(v) => v,
            Err(_) => {
                self.clear_state();
                return self.input.seek(self.data_start);
            }
        };
        loop {
            match self.syncpoint_after(best.0 + 8) {
                Ok(next) if next.1 <= ts_us && next.0 > best.0 => best = next,
                _ => break,
            }
        }
        // The back pointer leads to the syncpoint from which every stream has a key frame.
        let start = best.0.saturating_sub(best.2.saturating_add(15)).max(self.data_start);
        self.clear_state();
        self.input.seek(start)?;
        match self.find_startcode(Some(SYNCPOINT_STARTCODE)) {
            Ok(_) | Err(Error::Eof) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SharedBuf;

    #[test]
    fn numbers_round_trip() {
        for v in [0u64, 1, 127, 128, 16383, 16384, 1 << 32, u64::MAX >> 1] {
            let mut b = Vec::new();
            put_v(&mut b, v);
            assert_eq!(Cur::new(&b).v().unwrap(), v);
        }
        for v in [0i64, 1, -1, 2, -2, 1000, -1000, i64::MAX / 4, -(i64::MAX / 4)] {
            let mut b = Vec::new();
            put_s(&mut b, v);
            assert_eq!(Cur::new(&b).s().unwrap(), v);
        }
        // A packet followed by its checksum has a checksum of zero.
        let p = packet(SYNCPOINT_STARTCODE, &[1, 2, 3]);
        assert_eq!(crc(&p[9..]), 0);
    }

    fn sample_streams() -> Vec<Stream> {
        let mut v = CodecParameters::video(CodecId::RawVideo, 4, 2, PixelFormat::Rgb24);
        v.frame_rate = Rational::new(25, 1);
        let mut vs = Stream::new(0, v, Rational::new(1, 25));
        vs.metadata.set("language", "eng");
        vs.disposition.default = true;
        let mut a = CodecParameters::audio(CodecId::PcmS16le, 8000, 1, SampleFormat::S16);
        a.bits_per_sample = 16;
        let asx = Stream::new(1, a, Rational::new(1, 8000));
        vec![vs, asx]
    }

    fn mux_sample(frames: usize) -> Vec<u8> {
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        let mut md = Metadata::new();
        md.set("title", "T");
        md.set("artist", "A");
        m.set_chapters(&[Chapter { start_us: 0, end_us: 1_500_000, title: "Intro".into() }]);
        m.write_header(&sample_streams(), &md).unwrap();
        for i in 0..frames {
            let mut p = Packet::new(0, vec![i as u8; 24]);
            p.pts = Some(i as i64);
            p.dts = Some(i as i64);
            p.key = true;
            p.time_base = Rational::new(1, 25);
            m.write_packet(&p).unwrap();
            let mut p = Packet::new(1, vec![i as u8; 640]);
            p.pts = Some(i as i64 * 320);
            p.dts = p.pts;
            p.key = true;
            p.time_base = Rational::new(1, 8000);
            m.write_packet(&p).unwrap();
        }
        m.write_trailer().unwrap();
        buf.take()
    }

    #[test]
    fn round_trip() {
        let data = mux_sample(300);
        assert_eq!(probe(&ProbeData { buf: &data[..64], filename: "x" }), PROBE_MAX);
        let mut d = open(Input::from_memory(data, "x.nut"), &Options::new()).unwrap();
        assert_eq!(d.streams().len(), 2);
        let v = &d.streams()[0];
        assert_eq!((v.params.codec_id, v.params.pix_fmt), (CodecId::RawVideo, Some(PixelFormat::Rgb24)));
        assert_eq!((v.params.width, v.params.height), (4, 2));
        assert_eq!(v.params.frame_rate, Rational::new(25, 1));
        assert_eq!(v.language(), Some("eng"));
        assert!(v.disposition.default);
        let a = &d.streams()[1];
        assert_eq!((a.params.codec_id, a.params.sample_rate, a.params.channels), (CodecId::PcmS16le, 8000, 1));
        assert_eq!(d.metadata().get("artist"), Some("A"));
        assert_eq!(d.chapters(), &[Chapter { start_us: 0, end_us: 1_500_000, title: "Intro".into() }]);
        assert_eq!(d.duration(), Some(299 * 40_000));
        let (mut nv, mut na) = (0, 0);
        loop {
            match d.read_packet() {
                Ok(p) if p.stream_index == 0 => {
                    assert_eq!(p.data, vec![nv as u8; 24]);
                    assert_eq!(rescale(p.pts.unwrap(), p.time_base, Rational::new(1, 25)), nv);
                    assert!(p.key);
                    nv += 1;
                }
                Ok(p) => {
                    assert_eq!(p.pts, Some(na * 320));
                    assert_eq!(p.duration, 320);
                    na += 1;
                }
                Err(Error::Eof) => break,
                Err(e) => panic!("{e}"),
            }
        }
        assert_eq!((nv, na), (300, 300));
        // Seeking lands at or before the target.
        d.seek(6_000_000).unwrap();
        let p = d.read_packet().unwrap();
        let t = rescale(p.pts.unwrap(), p.time_base, Rational::MICROS);
        assert!(t <= 6_000_000 && t > 2_000_000, "{t}");
        d.seek(0).unwrap();
        assert_eq!(d.read_packet().unwrap().pts, Some(0));
    }

    /// The system ffprobe reads what the muxer writes, without complaints. Skipped when
    /// ffprobe is not installed.
    #[test]
    fn ffprobe_reads_our_files() {
        let found = std::process::Command::new("ffprobe").arg("-version").output();
        if !found.is_ok_and(|o| o.status.success()) {
            eprintln!("ffprobe not found: skipping");
            return;
        }
        let dir = std::env::temp_dir().join(format!("fffmpeg-nut-interop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.nut");
        std::fs::write(&path, mux_sample(300)).unwrap();
        let out = std::process::Command::new("ffprobe")
            .args(["-v", "warning", "-count_packets", "-show_entries"])
            .arg("stream=codec_name,nb_read_packets:format=duration:format_tags=title,artist")
            .args(["-of", "default=nw=1"])
            .arg(&path)
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let text = String::from_utf8_lossy(&out.stdout);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{err}");
        // (ffmpeg always notes that it guessed the channel layout of PCM in NUT.)
        let complaints: Vec<&str> = err.lines().filter(|l| !l.contains("Guessed Channel Layout")).collect();
        assert!(complaints.is_empty(), "{err}");
        for want in [
            "codec_name=rawvideo",
            "codec_name=pcm_s16le",
            "nb_read_packets=300",
            "duration=11.960000",
            "TAG:title=T",
            "TAG:artist=A",
        ] {
            assert!(text.contains(want), "missing {want} in:\n{text}");
        }
    }

    #[test]
    fn reordered_video_gets_dts() {
        let mut d = NutDemuxer {
            input: Input::from_memory(Vec::new(), "x"),
            streams: vec![Stream::new(0, CodecParameters::new(CodecId::H264), Rational::new(1, 25))],
            state: vec![DemuxStream {
                msb_pts_shift: 14,
                last_pts: 0,
                decode_delay: 2,
                reorder: Vec::new(),
                unresolved: 0,
                frame_duration: 1,
            }],
            metadata: Metadata::new(),
            chapters: Vec::new(),
            time_bases: vec![Rational::new(1, 25)],
            codes: Vec::new(),
            elision: vec![Vec::new()],
            max_distance: MAX_DISTANCE,
            data_start: 0,
            duration_us: None,
            queue: VecDeque::new(),
            eof: true,
        };
        for pts in [2i64, 5, 3, 4, 8, 6, 7] {
            let mut p = Packet::new(0, Vec::new());
            p.pts = Some(pts);
            d.enqueue(p);
        }
        let dts: Vec<i64> = d.queue.iter().map(|p| p.dts.unwrap()).collect();
        assert_eq!(dts, vec![0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn damaged_input_does_not_panic() {
        let data = mux_sample(40);
        for cut in [0, 10, 25, 30, 60, 100, 200, 400, data.len() / 2, data.len() - 5] {
            if let Ok(mut d) = open(Input::from_memory(data[..cut].to_vec(), "x.nut"), &Options::new()) {
                while d.read_packet().is_ok() {}
            }
        }
        let mut state = 12345u32;
        for _ in 0..200 {
            let mut bad = data.clone();
            for _ in 0..8 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let at = (state >> 8) as usize % bad.len();
                bad[at] = (state >> 24) as u8;
            }
            if let Ok(mut d) = open(Input::from_memory(bad, "x.nut"), &Options::new()) {
                let mut n = 0;
                while d.read_packet().is_ok() && n < 10_000 {
                    n += 1;
                }
                let _ = d.seek(500_000);
            }
        }
    }
}
