//! AVI (Audio Video Interleave): RIFF AVI 1.0 and OpenDML ("AVI 2.0") files.
//!
//! The demuxer reads the `movi` chunks in file order (or by index for files that are
//! not interleaved), understands `idx1` and OpenDML `indx` / `ix##` indexes, and brings
//! payloads into the conventions used throughout fffmpeg: raw DIB video is unpadded
//! and stored top-down, MPEG audio is re-framed to one frame per packet, and codecs
//! with B-frames get presentation timestamps from their bitstream.
//!
//! The muxer writes an AVI 1.0 file with an `idx1` index and switches to OpenDML
//! (`RIFF AVIX` segments with `ix##` chunks and a super index) once a segment would
//! exceed 1 GiB.
use crate::es::PtsGenerator;
use crate::flv::strip_adts;
use crate::mpa::MpaReframer;
use crate::nalu::{self, ToAnnexB};
use crate::util::{le16, le32, le64};
use fffmpeg_core::h26x;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Output, Packet,
    PixelFormat, ProbeData, Rational, Result, SampleFormat, Stream, PROBE_MAX,
};
use std::borrow::Cow;
use std::collections::VecDeque;

const AVIF_HASINDEX: u32 = 0x10;
const AVIF_ISINTERLEAVED: u32 = 0x100;
const AVIF_TRUSTCKTYPE: u32 = 0x800;
const AVIIF_KEYFRAME: u32 = 0x10;
/// Largest header list / index chunk kept in memory.
const MAX_HEADER: usize = 64 << 20;

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() >= 12 && &b[..4] == b"RIFF" && matches!(&b[8..12], b"AVI " | b"AVIX" | b"AVI\x19") {
        PROBE_MAX
    } else {
        0
    }
}

// ---------------------------------------------------------------------------------
// Codec tables
// ---------------------------------------------------------------------------------

/// Codec for a video FourCC (`biCompression` or the stream handler).
pub fn video_codec(tag: [u8; 4]) -> CodecId {
    let up = tag.map(|c| c.to_ascii_uppercase());
    match &up {
        b"H264" | b"X264" | b"AVC1" | b"DAVC" | b"VSSH" | b"SMV2" => CodecId::H264,
        b"HEVC" | b"H265" | b"HVC1" | b"HEV1" | b"X265" => CodecId::Hevc,
        b"VVC1" | b"H266" => CodecId::Vvc,
        b"XVID" | b"DIVX" | b"DX50" | b"FMP4" | b"MP4V" | b"DIVF" | b"3IV2" | b"M4S2" | b"MP4S" | b"XVIX" | b"RMP4"
        | b"SEDG" | b"FVFW" | b"DM4V" | b"BLZ0" | b"UMP4" | b"WV1F" | b"3IVD" => CodecId::Mpeg4,
        b"MJPG" | b"AVRN" | b"IJPG" | b"DMB1" | b"JPGL" | b"ACDV" | b"QIVG" | b"CJPG" | b"JPEG" => CodecId::Mjpeg,
        b"MPG1" | b"MPEG" | b"PIM1" | b"VCR2" => CodecId::Mpeg1Video,
        b"MPG2" | b"MMES" | b"EM2V" | b"LMP2" => CodecId::Mpeg2Video,
        b"VP80" => CodecId::Vp8,
        b"VP90" => CodecId::Vp9,
        b"AV01" => CodecId::Av1,
        b"DVSD" | b"DVHD" | b"DVSL" | b"DV25" | b"DV50" | b"DVC " | b"DVCP" | b"DVH1" | b"CDVC" => CodecId::DvVideo,
        b"HFYU" => CodecId::HuffYuv,
        b"FFVH" => CodecId::FfvHuff,
        b"FFV1" => CodecId::Ffv1,
        b"PNG " | b"MPNG" => CodecId::Png,
        b"WMV1" => CodecId::Wmv1,
        b"WMV2" => CodecId::Wmv2,
        b"MP42" | b"DIV2" => CodecId::Msmpeg4v2,
        b"MP43" | b"DIV3" | b"DIV4" | b"MPG3" => CodecId::Msmpeg4v3,
        b"WMV3" => CodecId::Wmv3,
        b"WVC1" | b"WMVA" => CodecId::Vc1,
        b"H263" | b"S263" | b"U263" | b"X263" | b"L263" | b"M263" | b"VIV1" => CodecId::H263,
        b"FLV1" => CodecId::Flv1,
        b"CVID" => CodecId::Cinepak,
        b"ULRG" | b"ULRA" | b"ULY0" | b"ULY2" | b"ULY4" | b"ULH0" | b"ULH2" | b"ULH4" => CodecId::UtVideo,
        b"APCH" | b"APCN" | b"APCS" | b"APCO" | b"AP4H" | b"AP4X" => CodecId::ProRes,
        b"AVDN" | b"AVDH" => CodecId::DnxHd,
        b"THEO" => CodecId::Theora,
        b"MRLE" | [1, 0, 0, 0] => CodecId::Msrle,
        b"FFFV" => CodecId::Fffv,
        _ => CodecId::Unknown,
    }
}

/// How raw video payloads are stored in the file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RawKind {
    /// Already in the tightly packed layout.
    AsIs,
    /// Windows DIB: rows padded to 32 bits, bottom-up unless the height is negative.
    Dib { bits: u16, bottom_up: bool, rgb565: bool },
    /// Planar YUV with the V plane in front of the U plane.
    SwapUv,
}

/// Pixel format and layout of uncompressed video.
pub(crate) fn raw_video_format(
    compression: [u8; 4],
    bits: u16,
    bottom_up: bool,
    extra: &[u8],
) -> Option<(PixelFormat, RawKind)> {
    let dib = |rgb565| RawKind::Dib { bits, bottom_up, rgb565 };
    let numeric = u32::from_le_bytes(compression);
    let up = compression.map(|c| c.to_ascii_uppercase());
    if numeric == 0 || numeric == 3 || matches!(&up, b"RAW " | b"DIB " | b"RGB ") {
        // BI_BITFIELDS: the green mask tells 5-6-5 from 5-5-5.
        let rgb565 = numeric == 3 && bits == 16 && le32(extra, 4) == 0x07e0;
        return Some(match bits {
            8 => (PixelFormat::Pal8, dib(false)),
            15 | 16 => (PixelFormat::Bgr24, dib(rgb565)),
            24 => (PixelFormat::Bgr24, dib(false)),
            32 => (PixelFormat::Bgra, dib(false)),
            _ => return None,
        });
    }
    Some(match &up {
        b"I420" | b"IYUV" => (PixelFormat::Yuv420p, RawKind::AsIs),
        b"YV12" => (PixelFormat::Yuv420p, RawKind::SwapUv),
        b"YUY2" | b"YUYV" | b"YUNV" => (PixelFormat::Yuyv422, RawKind::AsIs),
        b"UYVY" | b"UYNV" | b"HDYC" => (PixelFormat::Uyvy422, RawKind::AsIs),
        b"NV12" => (PixelFormat::Nv12, RawKind::AsIs),
        b"NV21" => (PixelFormat::Nv21, RawKind::AsIs),
        b"Y800" | b"GREY" | b"Y8  " => (PixelFormat::Gray8, RawKind::AsIs),
        b"Y42B" | b"I422" => (PixelFormat::Yuv422p, RawKind::AsIs),
        b"YV16" => (PixelFormat::Yuv422p, RawKind::SwapUv),
        b"444P" | b"I444" => (PixelFormat::Yuv444p, RawKind::AsIs),
        b"YV24" => (PixelFormat::Yuv444p, RawKind::SwapUv),
        _ => return None,
    })
}

/// Codec for a `WAVEFORMATEX` format tag.
pub fn audio_codec(tag: u16, bits: u16) -> CodecId {
    match tag {
        0x0001 => match bits {
            8 => CodecId::PcmU8,
            24 => CodecId::PcmS24le,
            32 => CodecId::PcmS32le,
            _ => CodecId::PcmS16le,
        },
        0x0003 => {
            if bits == 64 {
                CodecId::PcmF64le
            } else {
                CodecId::PcmF32le
            }
        }
        0x0006 => CodecId::PcmAlaw,
        0x0007 => CodecId::PcmMulaw,
        0x0002 => CodecId::AdpcmMs,
        0x0011 => CodecId::AdpcmImaWav,
        0x0045 => CodecId::AdpcmG726,
        0x028f => CodecId::AdpcmG722,
        0x0050 => CodecId::Mp2,
        0x0055 => CodecId::Mp3,
        0x00ff | 0x706d | 0x4143 | 0x1600 | 0x1610 | 0xa106 => CodecId::Aac,
        0x2000 => CodecId::Ac3,
        0x2001 => CodecId::Dts,
        0xf1ac => CodecId::Flac,
        0x566f | 0x674f | 0x6750 | 0x6751 | 0x676f | 0x6770 | 0x6771 => CodecId::Vorbis,
        0x0160 => CodecId::Wmav1,
        0x0161 => CodecId::Wmav2,
        0x0031 => CodecId::Gsm,
        0x0057 => CodecId::AmrNb,
        0x0058 => CodecId::AmrWb,
        0x704f => CodecId::Opus,
        _ => CodecId::Unknown,
    }
}

pub(crate) fn audio_tag(codec: CodecId) -> Option<u16> {
    Some(match codec {
        CodecId::PcmU8 | CodecId::PcmS16le | CodecId::PcmS24le | CodecId::PcmS32le => 0x0001,
        CodecId::PcmF32le | CodecId::PcmF64le => 0x0003,
        CodecId::PcmAlaw => 0x0006,
        CodecId::PcmMulaw => 0x0007,
        CodecId::AdpcmMs => 0x0002,
        CodecId::AdpcmImaWav => 0x0011,
        CodecId::AdpcmG722 => 0x028f,
        CodecId::Mp2 => 0x0050,
        CodecId::Mp3 => 0x0055,
        CodecId::Aac => 0x00ff,
        CodecId::Ac3 => 0x2000,
        CodecId::Dts => 0x2001,
        CodecId::Flac => 0xf1ac,
        CodecId::Vorbis => 0x566f,
        CodecId::Wmav1 => 0x0160,
        CodecId::Wmav2 => 0x0161,
        _ => return None,
    })
}

/// FourCC written for a compressed video codec.
pub(crate) fn video_tag(p: &CodecParameters) -> Option<[u8; 4]> {
    // Keep the tag of the source when it names the same codec (e.g. XVID, ULY2).
    let own = p.codec_tag.to_le_bytes();
    if p.codec_tag > 0xffff && video_codec(own) == p.codec_id {
        return Some(own);
    }
    Some(*match p.codec_id {
        CodecId::H264 => b"H264",
        CodecId::Hevc => b"HEVC",
        CodecId::Vvc => b"VVC1",
        CodecId::Mpeg4 => b"FMP4",
        CodecId::Mjpeg => b"MJPG",
        CodecId::Png => b"MPNG",
        CodecId::Mpeg1Video => b"mpg1",
        CodecId::Mpeg2Video => b"mpg2",
        CodecId::Vp8 => b"VP80",
        CodecId::Vp9 => b"VP90",
        CodecId::Av1 => b"AV01",
        CodecId::DvVideo => b"dvsd",
        CodecId::HuffYuv => b"HFYU",
        CodecId::FfvHuff => b"FFVH",
        CodecId::Ffv1 => b"FFV1",
        CodecId::Wmv1 => b"WMV1",
        CodecId::Wmv2 => b"WMV2",
        CodecId::Msmpeg4v2 => b"MP42",
        CodecId::Msmpeg4v3 => b"MP43",
        CodecId::Wmv3 => b"WMV3",
        CodecId::Vc1 => b"WVC1",
        CodecId::H263 => b"H263",
        CodecId::Flv1 => b"FLV1",
        CodecId::Cinepak => b"cvid",
        CodecId::UtVideo => b"ULY0",
        CodecId::ProRes => b"apch",
        CodecId::DnxHd => b"AVdn",
        CodecId::Theora => b"theo",
        CodecId::Fffv => b"FFFV",
        _ => return None,
    })
}

/// Codecs whose every frame is a key frame.
fn intra_only(codec: CodecId) -> bool {
    matches!(
        codec,
        CodecId::RawVideo
            | CodecId::Mjpeg
            | CodecId::Png
            | CodecId::DvVideo
            | CodecId::HuffYuv
            | CodecId::FfvHuff
            | CodecId::UtVideo
            | CodecId::ProRes
            | CodecId::DnxHd
            | CodecId::Bmp
            | CodecId::Tga
            | CodecId::Tiff
            | CodecId::Qoi
    )
}

/// Key frame guess from the payload, for files without an index.
fn sniff_key(codec: CodecId, data: &[u8], first: bool, av1_reduced: &mut bool) -> bool {
    match codec {
        c if intra_only(c) => true,
        CodecId::H264 | CodecId::Hevc => nalu::packet_is_key(codec, data, false, 4),
        CodecId::Vp8 | CodecId::Vp9 | CodecId::Av1 => crate::ivf::frame_is_key(codec, data, av1_reduced),
        CodecId::Mpeg4 => {
            // The coding type of the first VOP: 0 is an I-VOP.
            let mut from = 0;
            while let Some(sc) = crate::es::find_start_code(data, from) {
                match data.get(sc + 3) {
                    Some(0xb6) => return data.get(sc + 4).is_some_and(|b| b >> 6 == 0),
                    Some(_) => from = sc + 3,
                    None => break,
                }
            }
            false
        }
        CodecId::Mpeg1Video | CodecId::Mpeg2Video => {
            let mut from = 0;
            while let Some(sc) = crate::es::find_start_code(data, from) {
                match data.get(sc + 3) {
                    Some(0x00) => return data.get(sc + 5).is_some_and(|b| (b >> 3) & 7 == 1),
                    Some(_) => from = sc + 3,
                    None => break,
                }
            }
            false
        }
        _ => first,
    }
}

// ---------------------------------------------------------------------------------
// RIFF helpers
// ---------------------------------------------------------------------------------

/// Iterates over the chunks of an in-memory list. Bodies are cut at the end of the data.
struct Chunks<'a> {
    data: &'a [u8],
    pos: usize,
}

fn chunks(data: &[u8]) -> Chunks<'_> {
    Chunks { data, pos: 0 }
}

impl<'a> Iterator for Chunks<'a> {
    type Item = ([u8; 4], &'a [u8]);
    fn next(&mut self) -> Option<Self::Item> {
        let head = self.data.get(self.pos..self.pos.checked_add(8)?)?;
        let tag = [head[0], head[1], head[2], head[3]];
        let size = le32(head, 4) as usize;
        let start = self.pos + 8;
        let end = start.saturating_add(size).min(self.data.len());
        self.pos = end.saturating_add(size & 1);
        Some((tag, &self.data[start..end]))
    }
}

/// Stream number of a `##xx` data chunk id.
fn stream_number(tag: &[u8]) -> Option<usize> {
    if tag[0].is_ascii_digit()
        && tag[1].is_ascii_digit()
        && tag[2].is_ascii_alphanumeric()
        && tag[3].is_ascii_alphanumeric()
    {
        Some((tag[0] - b'0') as usize * 10 + (tag[1] - b'0') as usize)
    } else {
        None
    }
}

fn plausible_tag(tag: &[u8]) -> bool {
    tag.iter().all(|&c| (0x20..0x7f).contains(&c))
}

/// Unpack a DIB into tightly packed top-down rows (plus the palette for 8 bit images).
pub(crate) fn dib_to_packed(data: &[u8], w: usize, h: usize, kind: RawKind, palette: &[u8]) -> Option<Vec<u8>> {
    let RawKind::Dib { bits, bottom_up, rgb565 } = kind else { return None };
    let stride = (w * bits as usize).div_ceil(32) * 4;
    // Some writers leave out the padding of the last row.
    if w == 0 || h == 0 || data.len() + 4 <= stride * h {
        return None;
    }
    let out_bpp = match bits {
        8 => 1,
        32 => 4,
        _ => 3,
    };
    let row_bytes = w * out_bpp;
    let mut out = vec![0u8; row_bytes * h + if bits == 8 { 1024 } else { 0 }];
    for y in 0..h {
        let sy = if bottom_up { h - 1 - y } else { y };
        let row = &data[(sy * stride).min(data.len())..data.len().min((sy + 1) * stride)];
        let dst = &mut out[y * row_bytes..(y + 1) * row_bytes];
        if matches!(bits, 15 | 16) {
            for (px, d) in row.chunks_exact(2).zip(dst.chunks_exact_mut(3)) {
                let v = u16::from_le_bytes([px[0], px[1]]);
                let (r, g, b) = if rgb565 {
                    let (r, g, b) = ((v >> 11) as u8 & 31, (v >> 5) as u8 & 63, v as u8 & 31);
                    ((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2))
                } else {
                    let (r, g, b) = ((v >> 10) as u8 & 31, (v >> 5) as u8 & 31, v as u8 & 31);
                    ((r << 3) | (r >> 2), (g << 3) | (g >> 2), (b << 3) | (b >> 2))
                };
                d.copy_from_slice(&[b, g, r]);
            }
        } else {
            let n = row_bytes.min(row.len());
            dst[..n].copy_from_slice(&row[..n]);
        }
    }
    if bits == 8 && palette.len() == 1024 {
        out[row_bytes * h..].copy_from_slice(palette);
    }
    Some(out)
}

// ---------------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct IndexEntry {
    /// Position of the chunk header.
    pos: u64,
    size: u32,
    key: bool,
    /// Value of the stream counter in front of this chunk.
    cum: i64,
}

struct Track {
    media: MediaType,
    codec: CodecId,
    scale: u32,
    rate: u32,
    start: i64,
    /// `dwSampleSize`: non-zero for constant bit rate audio, where time advances with
    /// the number of bytes.
    sample_size: u32,
    /// Chunks of variable bit rate audio hold `ceil(len / block_align)` frames.
    block_align: u32,
    /// Frames (video, VBR audio) or bytes (CBR audio) read so far.
    cum: i64,
    index: Vec<IndexEntry>,
    /// Counter value behind the last indexed chunk.
    index_end: i64,
    /// Entries are in file order.
    index_sorted: bool,
    /// Next expected index entry.
    cursor: usize,
    /// Chunks in front of this position were left behind by a seek.
    resume_pos: u64,
    /// Super index entries: (offset, size).
    super_index: Vec<(u64, u32)>,
    /// A standard index stored directly in the stream header.
    inline_index: Vec<u8>,
    raw: RawKind,
    width: usize,
    height: usize,
    palette: Vec<u8>,
    reframer: Option<MpaReframer>,
    /// Timestamp of the next re-framed packet, in samples; `None` after a seek.
    reframe_ts: Option<i64>,
    sample_rate: u32,
    pts_gen: Option<PtsGenerator>,
    /// Chunks from one picture to the next: more than one where empty ones fill the time.
    period: i64,
    /// AAC with ADTS headers that are removed (decided on the first packet).
    adts: Option<bool>,
    frames_seen: u64,
    av1_reduced: bool,
    /// Parameters still have to be completed from the first packets.
    probing: bool,
}

impl Track {
    /// Stream time of a counter value, in the units of `scale / rate`.
    fn units(&self, cum: i64) -> i64 {
        self.start + if self.sample_size > 0 { cum / self.sample_size as i64 } else { cum }
    }
    fn chunk_tb(&self) -> Rational {
        Rational::new(self.scale as i64, self.rate as i64)
    }
    fn time_us(&self, cum: i64) -> i64 {
        rescale(self.units(cum), self.chunk_tb(), Rational::MICROS)
    }
    /// How far a chunk of `len` bytes advances the counter.
    fn advance(&self, len: usize) -> i64 {
        if self.media != MediaType::Audio {
            1
        } else if self.sample_size > 0 {
            len as i64
        } else if self.block_align > 0 {
            (len as i64 + self.block_align as i64 - 1) / self.block_align as i64
        } else {
            1
        }
    }
    fn add_index(&mut self, pos: u64, size: u32, key: bool) {
        if size > 0 {
            let key = key || self.media != MediaType::Video;
            self.index.push(IndexEntry { pos, size, key, cum: self.index_end });
        }
        self.index_end += self.advance(size as usize);
    }
    /// The key flag of the chunk at `pos`, when the index knows it.
    fn lookup(&mut self, pos: u64) -> Option<bool> {
        if let Some(e) = self.index.get(self.cursor) {
            if e.pos == pos {
                self.cursor += 1;
                return Some(e.key);
            }
        }
        if !self.index_sorted {
            return None;
        }
        let i = self.index.partition_point(|e| e.pos < pos);
        match self.index.get(i) {
            Some(e) if e.pos == pos => {
                self.cursor = i + 1;
                Some(e.key)
            }
            _ => None,
        }
    }
}

struct AviDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    tracks: Vec<Track>,
    /// Position of the first chunk inside the first `movi` list.
    movi_start: u64,
    duration_us: Option<i64>,
    out: VecDeque<Packet>,
    has_index: bool,
    /// Read through the index (file is not interleaved).
    indexed: bool,
    /// Stream parameters are final (the header scan is over).
    flushed: bool,
    at_end: bool,
}

struct MainHeader {
    us_per_frame: u32,
    total_frames: u32,
    width: u32,
    height: u32,
}

fn info_key(tag: &[u8; 4]) -> Option<&'static str> {
    Some(match tag {
        b"INAM" => "title",
        b"IART" => "artist",
        b"ICMT" => "comment",
        b"ICOP" => "copyright",
        b"ICRD" => "date",
        b"IGNR" => "genre",
        b"IPRD" => "album",
        b"IPRT" | b"ITRK" => "track",
        b"ILNG" => "language",
        b"ISFT" => "software",
        b"ITCH" => "encoded_by",
        b"ISBJ" => "subject",
        b"IKEY" => "keywords",
        b"ISRC" => "source",
        b"IENG" => "engineer",
        _ => return None,
    })
}

fn riff_string(body: &[u8]) -> String {
    let end = body.iter().position(|&c| c == 0).unwrap_or(body.len());
    String::from_utf8_lossy(&body[..end]).trim().to_string()
}

fn parse_info(list: &[u8], metadata: &mut Metadata) {
    for (tag, body) in chunks(list) {
        if let Some(key) = info_key(&tag) {
            let text = riff_string(body);
            if !text.is_empty() && metadata.get(key).is_none() {
                metadata.set(key, text);
            }
        }
    }
}

/// Parse one `strl` list into a track and its public stream description.
fn parse_strl(list: &[u8], index: usize, main: &MainHeader) -> Option<(Track, Stream)> {
    let mut strh: &[u8] = &[];
    let mut strf: &[u8] = &[];
    let mut strd: &[u8] = &[];
    let mut indx: &[u8] = &[];
    let mut vprp: &[u8] = &[];
    let mut name = String::new();
    for (tag, body) in chunks(list) {
        match &tag {
            b"strh" => strh = body,
            b"strf" => strf = body,
            b"strd" => strd = body,
            b"indx" => indx = body,
            b"vprp" => vprp = body,
            b"strn" => name = riff_string(body),
            _ => {}
        }
    }
    if strh.len() < 8 {
        return None;
    }
    let fcc_type = [strh[0], strh[1], strh[2], strh[3]];
    let handler = [strh[4], strh[5], strh[6], strh[7]];
    let mut scale = le32(strh, 20);
    let mut rate = le32(strh, 24);
    let start = le32(strh, 28) as i64;
    let length = le32(strh, 32);
    let mut sample_size = le32(strh, 44);
    let media = match &fcc_type {
        b"vids" => MediaType::Video,
        b"auds" => MediaType::Audio,
        b"txts" => MediaType::Subtitle,
        _ => MediaType::Data,
    };
    let mut params = CodecParameters::new(CodecId::Unknown);
    params.media_type = media;
    let mut track = Track {
        media,
        codec: CodecId::Unknown,
        scale: 1,
        rate: 1,
        start,
        sample_size: 0,
        block_align: 0,
        cum: 0,
        index: Vec::new(),
        index_end: 0,
        index_sorted: true,
        cursor: 0,
        resume_pos: 0,
        super_index: Vec::new(),
        inline_index: Vec::new(),
        raw: RawKind::AsIs,
        width: 0,
        height: 0,
        palette: Vec::new(),
        reframer: None,
        reframe_ts: None,
        sample_rate: 0,
        pts_gen: None,
        period: 1,
        adts: None,
        frames_seen: 0,
        av1_reduced: false,
        probing: false,
    };
    let mut time_base = None;
    match media {
        MediaType::Video => {
            let width = (le32(strf, 4) as i32).unsigned_abs().min(65535) as usize;
            let raw_height = le32(strf, 8) as i32;
            let height = raw_height.unsigned_abs().min(65535) as usize;
            let bits = le16(strf, 14);
            let compression = [
                strf.get(16).copied().unwrap_or(0),
                strf.get(17).copied().unwrap_or(0),
                strf.get(18).copied().unwrap_or(0),
                strf.get(19).copied().unwrap_or(0),
            ];
            let header_len = (le32(strf, 0) as usize).clamp(40, strf.len().max(40));
            let extra = strf.get(header_len..).unwrap_or(&[]);
            params.width = if width > 0 { width } else { main.width.min(65535) as usize };
            params.height = if height > 0 { height } else { main.height.min(65535) as usize };
            params.codec_tag = u32::from_le_bytes(compression);
            params.bits_per_sample = bits as u32;
            if let Some((pix, kind)) = raw_video_format(compression, bits, raw_height > 0, extra) {
                params.codec_id = CodecId::RawVideo;
                params.pix_fmt = Some(pix);
                track.raw = kind;
                if pix == PixelFormat::Pal8 {
                    // Palette entries are B, G, R, reserved.
                    let used = match le32(strf, 32) as usize {
                        0 => 256,
                        n => n.min(256),
                    };
                    let mut pal = vec![0u8; 1024];
                    for (i, e) in extra.chunks_exact(4).take(used).enumerate() {
                        pal[i * 4..i * 4 + 4].copy_from_slice(&[e[0], e[1], e[2], 0xff]);
                    }
                    track.palette = pal;
                }
            } else {
                let mut codec = video_codec(compression);
                if codec == CodecId::Unknown {
                    codec = video_codec(handler);
                }
                params.codec_id = codec;
                // Codec data may count as part of the header (ffmpeg's way).
                let extra =
                    if extra.len() <= 1 && header_len > 40 { strf.get(40..header_len).unwrap_or(extra) } else { extra };
                params.extradata =
                    if extra.is_empty() && strd.len() <= 1 << 20 { strd.to_vec() } else { extra.to_vec() };
                // A lone padding byte is not codec configuration.
                if params.extradata.len() == 1 {
                    params.extradata.clear();
                }
                if matches!(codec, CodecId::Mjpeg | CodecId::Png | CodecId::DvVideo) {
                    params.extradata.clear();
                }
            }
            if scale == 0 || rate == 0 {
                if main.us_per_frame > 0 {
                    scale = main.us_per_frame;
                    rate = 1_000_000;
                } else {
                    scale = 1;
                    rate = 25;
                }
            }
            sample_size = 0;
            params.frame_rate = Rational::new(rate as i64, scale as i64).reduced();
            // Display aspect ratio from the OpenDML video properties.
            let (ax, ay) = ((le32(vprp, 20) >> 16) as i64, (le32(vprp, 20) & 0xffff) as i64);
            if ax > 0 && ay > 0 && params.width > 0 && params.height > 0 {
                let sar = Rational::new(ax * params.height as i64, ay * params.width as i64).reduced();
                // Rounded ratios of square pixels stay square.
                let square = (sar.as_f64() - 1.0).abs() < 0.01;
                params.sar = if square { Rational::new(1, 1) } else { sar };
            }
            track.width = params.width;
            track.height = params.height;
            let mp4_form = params.extradata.first() == Some(&1);
            track.pts_gen = if mp4_form && matches!(params.codec_id, CodecId::H264 | CodecId::Hevc) {
                PtsGenerator::with_config(params.codec_id, &params.extradata)
            } else {
                PtsGenerator::new(params.codec_id)
            };
            track.probing = track.pts_gen.is_some();
        }
        MediaType::Audio => {
            let mut tag = le16(strf, 0);
            let channels = le16(strf, 2);
            let sample_rate = le32(strf, 4);
            let avg_bytes = le32(strf, 8);
            let block_align = le16(strf, 12) as u32;
            let bits = le16(strf, 14);
            let cb = le16(strf, 16) as usize;
            let mut extra = strf.get(18..).map_or(&[][..], |e| &e[..cb.min(e.len())]);
            if tag == 0xfffe && extra.len() >= 22 {
                // WAVE_FORMAT_EXTENSIBLE: the real tag is the first field of the sub format GUID.
                const BASE: [u8; 12] = [0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71];
                if extra[10..22] == BASE {
                    tag = le16(extra, 6);
                }
                extra = &extra[22..];
            }
            let codec = audio_codec(tag, bits);
            params.codec_id = codec;
            params.codec_tag = tag as u32;
            params.channels = channels;
            params.sample_rate = sample_rate;
            params.bit_rate = avg_bytes as u64 * 8;
            params.block_align = block_align;
            params.bits_per_sample = bits as u32;
            params.sample_fmt = match codec {
                CodecId::PcmU8 => Some(SampleFormat::U8),
                CodecId::PcmS16le | CodecId::PcmAlaw | CodecId::PcmMulaw => Some(SampleFormat::S16),
                CodecId::PcmS24le | CodecId::PcmS32le => Some(SampleFormat::S32),
                CodecId::PcmF32le => Some(SampleFormat::F32),
                CodecId::PcmF64le => Some(SampleFormat::F64),
                _ => None,
            };
            let is_pcm = params.sample_fmt.is_some();
            params.extradata = match codec {
                CodecId::Flac if extra.starts_with(b"fLaC") && extra.len() >= 42 => extra[8..42].to_vec(),
                CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3 => Vec::new(),
                _ if is_pcm => Vec::new(),
                _ => extra.to_vec(),
            };
            if codec == CodecId::Aac {
                params.frame_size = 1024;
                params.bits_per_sample = 0;
            }
            // The stream header and the format disagree sometimes: the format wins.
            if sample_size > 0 && block_align > 0 && sample_size != block_align {
                sample_size = block_align;
            }
            let mut dshow_align = block_align;
            // Frame based codecs with a meaningless block size: one frame per chunk.
            if matches!(codec, CodecId::Aac | CodecId::Flac | CodecId::Mp2) && dshow_align <= 4 {
                dshow_align = 0;
            }
            let frame_as_sample = matches!(
                (codec, block_align, sample_size),
                (CodecId::Aac, 1024, 1024) | (CodecId::Aac, 4096, 4096) | (CodecId::Mp3, 1152, 1152)
            );
            if frame_as_sample {
                dshow_align = 0;
                sample_size = 0;
            }
            if scale == 0 || rate == 0 {
                if sample_size > 0 && avg_bytes > 0 {
                    scale = sample_size;
                    rate = avg_bytes;
                } else {
                    scale = 1;
                    rate = sample_rate.max(1);
                }
            }
            track.block_align = dshow_align;
            track.sample_rate = sample_rate;
            if matches!(codec, CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3) && sample_rate > 0 {
                // Chunks hold arbitrary pieces of the stream: cut it into frames again.
                track.reframer = Some(MpaReframer::default());
                track.probing = true;
                time_base = Some(Rational::new(1, sample_rate as i64));
            }
            if codec == CodecId::Aac && params.extradata.is_empty() {
                track.probing = true;
            }
        }
        _ => {
            if scale == 0 || rate == 0 {
                scale = 1;
                rate = 25;
            }
            sample_size = 0;
        }
    }
    track.codec = params.codec_id;
    track.scale = scale;
    track.rate = rate;
    track.sample_size = sample_size;
    // OpenDML index in the stream header: a super index or a standard index.
    if indx.len() >= 24 {
        let entry_longs = le16(indx, 0) as usize;
        match indx[3] {
            0 if entry_longs >= 4 => {
                let n = le32(indx, 4) as usize;
                for e in indx[24..].chunks_exact(entry_longs * 4).take(n) {
                    let offset = le64(e, 0);
                    if offset > 0 {
                        track.super_index.push((offset, le32(e, 8)));
                    }
                }
            }
            1 => track.inline_index = indx.to_vec(),
            _ => {}
        }
    }
    let chunk_tb = Rational::new(scale as i64, rate as i64);
    let tb = time_base.unwrap_or_else(|| chunk_tb.reduced());
    let mut st = Stream::new(index, params, tb);
    st.start_time = Some(rescale(start, chunk_tb, tb));
    if length > 0 {
        st.duration = Some(rescale(length as i64, chunk_tb, tb));
        if media == MediaType::Video {
            st.nb_frames = Some(length as u64);
        }
    }
    if !name.is_empty() {
        st.metadata.set("title", name);
    }
    Some((track, st))
}

impl AviDemuxer {
    /// Read a chunk body of `size` bytes (shorter when the file is truncated) and
    /// the padding byte behind it.
    fn read_body(&mut self, size: u32) -> Result<Vec<u8>> {
        let mut n = size as usize;
        if let Some(rem) = self.input.remaining() {
            n = n.min(rem as usize);
        }
        let data = if n <= 4 << 20 || self.input.is_seekable() {
            self.input.read_vec(n)?
        } else {
            // The size cannot be verified on a pipe: grow with the data.
            let mut data = Vec::new();
            while data.len() < n {
                let part = self.input.read_up_to((n - data.len()).min(1 << 20))?;
                if part.is_empty() {
                    break;
                }
                data.extend_from_slice(&part);
            }
            data
        };
        if size & 1 == 1 {
            let _ = self.input.skip(1);
        }
        Ok(data)
    }

    fn skip_body(&mut self, size: u32) -> Result<()> {
        self.input.skip(size as u64 + (size & 1) as u64)
    }

    /// Search forward for something that looks like a chunk header.
    fn resync(&mut self) -> Result<()> {
        let mut scanned = 0usize;
        loop {
            let streams = self.tracks.len();
            let window = self.input.peek(1 << 16)?;
            if window.len() < 8 {
                return Err(Error::Eof);
            }
            let found = window.windows(4).position(|t| {
                matches!(t, b"LIST" | b"RIFF" | b"idx1")
                    || (matches!(&t[2..], b"dc" | b"db" | b"wb") && stream_number(t).is_some_and(|n| n < streams))
            });
            let step = found.unwrap_or(window.len() - 3);
            self.input.skip(step as u64)?;
            if found.is_some() {
                return Ok(());
            }
            scanned += step;
            if scanned > 4 << 20 {
                return Err(Error::invalid("avi: lost synchronisation"));
            }
        }
    }

    /// Advance to the next stream data chunk: (stream, type characters, header position, size).
    /// The input is left at the first byte of the chunk body.
    fn next_chunk(&mut self) -> Result<(usize, [u8; 2], u64, u32)> {
        loop {
            let pos = self.input.tell();
            let mut h = [0u8; 8];
            self.input.read_exact(&mut h)?;
            let size = le32(&h, 4);
            let tag = &h[..4];
            if tag == b"RIFF" {
                self.input.skip(4)?;
                continue;
            }
            if tag == b"LIST" {
                let mut t = [0u8; 4];
                self.input.read_exact(&mut t)?;
                if &t != b"movi" && &t != b"rec " {
                    self.skip_body(size.saturating_sub(4))?;
                }
                continue;
            }
            match stream_number(tag) {
                Some(n) if n < self.tracks.len() => return Ok((n, [h[2], h[3]], pos, size)),
                _ => {}
            }
            if plausible_tag(tag) && self.input.remaining().is_none_or(|rem| size as u64 <= rem) {
                self.skip_body(size)?;
                continue;
            }
            if self.input.is_seekable() {
                self.input.seek(pos + 1)?;
            }
            self.resync()?;
        }
    }

    /// Turn one chunk into packets (appended to `self.out`).
    fn deliver(&mut self, i: usize, mut data: Vec<u8>, pos: u64, key_hint: Option<bool>) {
        let scanning = !self.flushed;
        let t = &mut self.tracks[i];
        let st = &mut self.streams[i];
        let len = data.len();
        let ts = t.units(t.cum);
        let advance = t.advance(len);
        t.cum += advance;
        if len == 0 {
            return; // a dropped frame
        }
        let first = t.frames_seen == 0;
        t.frames_seen += 1;
        let tb = st.time_base;
        let push = |out: &mut VecDeque<Packet>, data: Vec<u8>, ts: i64, duration: i64, key: bool| {
            let mut p = Packet::new(i, data);
            p.time_base = tb;
            p.pts = Some(ts);
            p.dts = Some(ts);
            p.duration = duration;
            p.key = key;
            p.pos = Some(pos);
            out.push_back(p);
        };
        match t.media {
            MediaType::Video => {
                let key = key_hint.unwrap_or_else(|| sniff_key(t.codec, &data, first, &mut t.av1_reduced));
                match t.raw {
                    RawKind::AsIs => {}
                    RawKind::Dib { .. } => {
                        if let Some(packed) = dib_to_packed(&data, t.width, t.height, t.raw, &t.palette) {
                            data = packed;
                        }
                    }
                    RawKind::SwapUv => {
                        let luma = t.width * t.height;
                        if data.len() > luma {
                            let chroma = (data.len() - luma) / 2;
                            let (u, v) = data[luma..].split_at_mut(chroma);
                            u.swap_with_slice(&mut v[..chroma]);
                        }
                    }
                }
                if let Some(g) = t.pts_gen.as_mut() {
                    let mut p = Packet::new(i, data);
                    p.time_base = tb;
                    p.dts = Some(ts);
                    p.duration = t.period;
                    p.key = key;
                    p.pos = Some(pos);
                    g.keep_key = key_hint.is_some();
                    g.push(p);
                    while let Some(p) = g.pop() {
                        self.out.push_back(p);
                    }
                    if t.probing {
                        if let Some(info) = g.info() {
                            t.probing = false;
                            if scanning {
                                let p = &mut st.params;
                                if p.extradata.is_empty() {
                                    p.extradata = info.extradata.clone();
                                }
                                p.pix_fmt = info.pix_fmt;
                                p.profile = info.profile;
                                p.level = info.level;
                                if p.width == 0 || p.height == 0 {
                                    p.width = info.width;
                                    p.height = info.height;
                                }
                                if info.sar.0 > 0
                                    && info.sar.1 > 0
                                    && info.sar.0 != info.sar.1
                                    && p.sar.num == p.sar.den
                                {
                                    p.sar = Rational::new(info.sar.0 as i64, info.sar.1 as i64);
                                }
                            }
                        }
                    }
                } else {
                    push(&mut self.out, data, ts, 1, key);
                }
            }
            MediaType::Audio => {
                if let Some(r) = t.reframer.as_mut() {
                    let chunk_tb = Rational::new(t.scale as i64, t.rate as i64);
                    let mut next = t.reframe_ts.unwrap_or_else(|| rescale(ts, chunk_tb, tb));
                    r.push(&data);
                    while let Some((frame, h)) = r.next_frame() {
                        if t.probing {
                            t.probing = false;
                            if scanning {
                                st.params.codec_id = h.codec();
                                st.params.frame_size = h.samples;
                                st.params.channels = h.channels;
                                if st.params.bit_rate == 0 {
                                    st.params.bit_rate = h.bit_rate as u64;
                                }
                            }
                        }
                        // The frame header knows the real rate (MPEG-2 half rates).
                        let samples = rescale(h.samples as i64, Rational::new(1, h.sample_rate.max(1) as i64), tb);
                        push(&mut self.out, frame, next, samples, true);
                        next += samples;
                    }
                    t.reframe_ts = Some(next);
                    return;
                }
                if t.codec == CodecId::Aac {
                    if t.adts.is_none() {
                        let found = if st.params.extradata.is_empty() { strip_adts(&data) } else { None };
                        t.adts = Some(found.is_some());
                        t.probing = false;
                        if let (Some((asc, _)), true) = (found, scanning) {
                            if let Ok((_, rate, ch)) = h26x::aac_parse_asc(&asc) {
                                st.params.sample_rate = rate;
                                st.params.channels = ch as u16;
                            }
                            st.params.extradata = asc;
                        }
                    }
                    if t.adts == Some(true) {
                        if let Some((_, raw)) = strip_adts(&data) {
                            data = raw.to_vec();
                        }
                    }
                }
                let ss = t.sample_size as usize;
                if (2..32).contains(&ss) && len > 1024 * ss {
                    // Large constant bit rate chunks are handed out in 1024 sample pieces.
                    let mut ts = ts;
                    for piece in data.chunks(1024 * ss) {
                        let d = (piece.len() / ss) as i64;
                        push(&mut self.out, piece.to_vec(), ts, d, true);
                        ts += d;
                    }
                } else {
                    let duration = if ss > 0 { (len / ss) as i64 } else { advance };
                    push(&mut self.out, data, ts, duration, true);
                }
            }
            _ => push(&mut self.out, data, ts, 1, true),
        }
    }

    /// Read one chunk and queue its packets. `Eof` at the end of the file.
    fn read_next(&mut self) -> Result<()> {
        if self.indexed {
            // The stream that is furthest behind goes first.
            let mut best: Option<(usize, i64)> = None;
            for (i, t) in self.tracks.iter().enumerate() {
                if let Some(e) = t.index.get(t.cursor) {
                    let time = t.time_us(e.cum);
                    if best.is_none_or(|(_, b)| time < b) {
                        best = Some((i, time));
                    }
                }
            }
            let Some((i, _)) = best else { return Err(Error::Eof) };
            let e = self.tracks[i].index[self.tracks[i].cursor];
            self.tracks[i].cursor += 1;
            self.tracks[i].cum = e.cum;
            self.input.seek(e.pos)?;
            let mut h = [0u8; 8];
            self.input.read_exact(&mut h)?;
            // Trust the chunk header when it is the expected one.
            let size = if stream_number(&h[..4]) == Some(i) { le32(&h, 4) } else { e.size };
            let data = self.read_body(size)?;
            self.deliver(i, data, e.pos, Some(e.key));
            return Ok(());
        }
        let (i, kind, pos, size) = self.next_chunk()?;
        if &kind == b"pc" || &kind == b"ix" {
            // Palette changes and stray index chunks.
            return self.skip_body(size);
        }
        if pos < self.tracks[i].resume_pos {
            return self.skip_body(size);
        }
        let data = self.read_body(size)?;
        let key = self.tracks[i].lookup(pos);
        self.deliver(i, data, pos, key);
        Ok(())
    }

    /// Release what the re-framers and timestamp generators still hold.
    fn flush(&mut self) {
        for (i, t) in self.tracks.iter_mut().enumerate() {
            if let Some(g) = t.pts_gen.as_mut() {
                g.flush();
                while let Some(p) = g.pop() {
                    self.out.push_back(p);
                }
            }
            if let Some(r) = t.reframer.as_mut() {
                if let Some((frame, h)) = r.flush() {
                    let mut p = Packet::new(i, frame);
                    p.time_base = self.streams[i].time_base;
                    p.pts = t.reframe_ts;
                    p.dts = t.reframe_ts;
                    p.duration = h.samples as i64;
                    p.key = true;
                    self.out.push_back(p);
                }
            }
        }
    }

    fn parse_idx1(&mut self, idx: &[u8], movi_fourcc: u64) {
        let count = self.tracks.len();
        let valid = |e: &[u8]| stream_number(&e[..4]).filter(|&n| n < count && &e[2..4] != b"pc");
        // Offsets are relative to the `movi` tag, or absolute in some files.
        let first = idx.chunks_exact(16).filter(|e| valid(e).is_some()).map(|e| le32(e, 8) as u64).min();
        let base = match first {
            Some(off) if off >= movi_fourcc + 4 => 0,
            _ => movi_fourcc,
        };
        for e in idx.chunks_exact(16) {
            if let Some(n) = valid(e) {
                let key = le32(e, 4) & AVIIF_KEYFRAME != 0;
                self.tracks[n].add_index(base + le32(e, 8) as u64, le32(e, 12), key);
            }
        }
    }

    /// Parse an OpenDML standard index chunk body (`ix##`).
    fn parse_std_index(track: &mut Track, body: &[u8]) {
        let entry_longs = le16(body, 0) as usize;
        if body.len() < 24 || body[3] != 1 || entry_longs < 2 {
            return;
        }
        let n = le32(body, 4) as usize;
        let base = le64(body, 12);
        for e in body[24..].chunks_exact(entry_longs * 4).take(n) {
            let size = le32(e, 4);
            let pos = base.wrapping_add(le32(e, 0) as u64).wrapping_sub(8);
            track.add_index(pos, size & 0x7fff_ffff, size & 0x8000_0000 == 0);
        }
    }

    /// Load the OpenDML indexes. Returns whether any stream got entries.
    fn load_odml_index(&mut self) -> bool {
        let mut any = false;
        for i in 0..self.tracks.len() {
            let inline = std::mem::take(&mut self.tracks[i].inline_index);
            if !inline.is_empty() {
                Self::parse_std_index(&mut self.tracks[i], &inline);
            }
            let supers = std::mem::take(&mut self.tracks[i].super_index);
            for (offset, _) in supers {
                let body = (|| -> Result<Vec<u8>> {
                    self.input.seek(offset)?;
                    let mut h = [0u8; 8];
                    self.input.read_exact(&mut h)?;
                    let size = le32(&h, 4) as usize;
                    if &h[..2] != b"ix" && &h[2..4] != b"ix" || size > MAX_HEADER {
                        return Err(Error::invalid("avi: bad index chunk"));
                    }
                    self.input.read_vec(size)
                })();
                match body {
                    Ok(b) => Self::parse_std_index(&mut self.tracks[i], &b),
                    Err(_) => break, // a truncated file: keep what was found
                }
            }
            any |= !self.tracks[i].index.is_empty();
        }
        any
    }

    /// Build the index by walking over every chunk header of the file.
    fn scan_index(&mut self) -> Result<()> {
        let here = self.input.tell();
        self.input.seek(self.movi_start)?;
        for t in self.tracks.iter_mut() {
            t.index.clear();
            t.index_end = 0;
        }
        let mut reduced = false;
        loop {
            let (i, kind, pos, size) = match self.next_chunk() {
                Ok(c) => c,
                Err(Error::Eof) => break,
                Err(e) => {
                    let _ = self.input.seek(here);
                    return Err(e);
                }
            };
            if &kind != b"pc" && &kind != b"ix" {
                let t = &self.tracks[i];
                let key = if t.media == MediaType::Video && size > 0 && !intra_only(t.codec) {
                    let codec = t.codec;
                    let first = t.index.is_empty();
                    let head = self.input.peek((size as usize).min(4096))?;
                    sniff_key(codec, head, first, &mut reduced)
                } else {
                    true
                };
                self.tracks[i].add_index(pos, size, key);
            }
            if self.skip_body(size).is_err() {
                break;
            }
        }
        self.finish_index();
        self.input.seek(here)
    }

    fn finish_index(&mut self) {
        for t in self.tracks.iter_mut() {
            t.index_sorted = t.index.windows(2).all(|w| w[0].pos < w[1].pos);
            if t.media == MediaType::Video && !t.index.is_empty() && !t.index.iter().any(|e| e.key) {
                // An index without key frame flags: only intra codecs are safe to trust.
                let all = intra_only(t.codec);
                for (n, e) in t.index.iter_mut().enumerate() {
                    e.key = all || n == 0;
                }
            }
            t.cursor = 0;
            // (a stream may be written with a finer clock than its pictures have)
            let steps = t.index.windows(2).take(300).map(|w| w[1].cum - w[0].cum);
            if t.media == MediaType::Video {
                t.period = steps.min().unwrap_or(1).max(1);
            }
        }
        self.has_index = self.tracks.iter().any(|t| !t.index.is_empty());
    }

    /// Streams stored one after the other instead of interleaved?
    fn is_non_interleaved(&self) -> bool {
        let spans: Vec<(u64, u64)> = self
            .tracks
            .iter()
            .filter(|t| !t.index.is_empty())
            .map(|t| (t.index[0].pos, t.index[t.index.len() - 1].pos))
            .collect();
        if spans.len() < 2 {
            return false;
        }
        let last_start = spans.iter().map(|s| s.0).max().unwrap_or(0);
        let first_end = spans.iter().map(|s| s.1).min().unwrap_or(0);
        last_start > first_end
    }
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut head = [0u8; 12];
    input.read_exact(&mut head).map_err(|_| Error::invalid("avi: truncated header"))?;
    if &head[..4] != b"RIFF" || &head[8..11] != b"AVI" {
        return Err(Error::invalid("avi: missing RIFF AVI signature"));
    }
    let seekable = input.is_seekable();
    let mut metadata = Metadata::new();
    let mut tracks = Vec::new();
    let mut streams = Vec::new();
    let mut main = MainHeader { us_per_frame: 0, total_frames: 0, width: 0, height: 0 };
    let mut odml_frames = 0u32;
    let mut movi_fourcc: Option<u64> = None;
    let mut idx1: Vec<u8> = Vec::new();
    let read_capped = |input: &mut Input, size: u32| -> Result<Vec<u8>> {
        if size as usize > MAX_HEADER {
            return Err(Error::invalid("avi: header chunk too large"));
        }
        let mut n = size as usize;
        if let Some(rem) = input.remaining() {
            n = n.min(rem as usize);
        }
        let body = input.read_vec(n)?;
        if size & 1 == 1 {
            let _ = input.skip(1);
        }
        Ok(body)
    };
    loop {
        let mut h = [0u8; 8];
        match input.read_exact(&mut h) {
            Ok(()) => {}
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
        let size = le32(&h, 4);
        match &h[..4] {
            b"LIST" => {
                let mut kind = [0u8; 4];
                if input.read_exact(&mut kind).is_err() {
                    break;
                }
                let body_size = size.saturating_sub(4);
                match &kind {
                    b"hdrl" => {
                        let list = read_capped(&mut input, body_size)?;
                        for (tag, body) in chunks(&list) {
                            match &tag {
                                b"avih" => {
                                    main = MainHeader {
                                        us_per_frame: le32(body, 0),
                                        total_frames: le32(body, 16),
                                        width: le32(body, 32),
                                        height: le32(body, 36),
                                    };
                                }
                                b"LIST" if body.starts_with(b"strl") => {
                                    if tracks.len() >= 100 {
                                        return Err(Error::invalid("avi: too many streams"));
                                    }
                                    let Some((t, s)) = parse_strl(&body[4..], tracks.len(), &main) else {
                                        return Err(Error::invalid("avi: bad stream header"));
                                    };
                                    tracks.push(t);
                                    streams.push(s);
                                }
                                b"LIST" if body.starts_with(b"odml") => {
                                    for (t, b) in chunks(&body[4..]) {
                                        if &t == b"dmlh" {
                                            odml_frames = le32(b, 0);
                                        }
                                    }
                                }
                                b"LIST" if body.starts_with(b"INFO") => parse_info(&body[4..], &mut metadata),
                                _ => {}
                            }
                        }
                    }
                    b"INFO" => {
                        let list = read_capped(&mut input, body_size)?;
                        parse_info(&list, &mut metadata);
                    }
                    b"movi" => {
                        let fourcc_pos = input.tell() - 4;
                        movi_fourcc = Some(fourcc_pos);
                        // Look for the index behind the data when that is cheap.
                        let end = fourcc_pos + size as u64 + (size & 1) as u64;
                        let inside = input.size().is_some_and(|total| end < total);
                        if !(seekable && size >= 4 && inside && input.seek(end).is_ok()) {
                            break;
                        }
                    }
                    _ => {
                        if input.skip(body_size as u64 + (size & 1) as u64).is_err() {
                            break;
                        }
                    }
                }
            }
            b"idx1" if movi_fourcc.is_some() => match read_capped(&mut input, size) {
                Ok(body) => idx1 = body,
                Err(_) => break,
            },
            b"RIFF" => break, // an OpenDML continuation segment
            tag => {
                // Top level garbage ends the header search once the data was found.
                let bad = !plausible_tag(tag);
                if (bad && movi_fourcc.is_some()) || input.skip(size as u64 + (size & 1) as u64).is_err() {
                    break;
                }
                if bad {
                    return Err(Error::invalid("avi: damaged header"));
                }
            }
        }
    }
    if tracks.is_empty() {
        return Err(Error::invalid("avi: no stream headers found"));
    }
    let Some(movi_fourcc) = movi_fourcc else { return Err(Error::invalid("avi: no movi list found")) };
    let movi_start = movi_fourcc + 4;
    let mut d = AviDemuxer {
        input,
        streams,
        metadata,
        tracks,
        movi_start,
        duration_us: None,
        out: VecDeque::new(),
        has_index: false,
        indexed: false,
        flushed: false,
        at_end: false,
    };
    if seekable {
        if !d.load_odml_index() {
            d.parse_idx1(&idx1, movi_fourcc);
        }
        d.finish_index();
        d.indexed = d.is_non_interleaved();
        d.input.seek(movi_start)?;
    }
    // Durations: the stream headers, corrected by the index where it knows more
    // (OpenDML files count only the first segment in the legacy fields).
    let mut duration = 0i64;
    for (t, st) in d.tracks.iter().zip(d.streams.iter_mut()) {
        let chunk_tb = t.chunk_tb();
        let indexed = t.units(t.index_end) - t.start;
        let header = st.duration.map_or(0, |v| rescale(v, st.time_base, chunk_tb));
        let mut units = header.max(indexed);
        if t.media == MediaType::Video {
            units = units.max(odml_frames as i64);
            if units > 0 {
                st.nb_frames = Some(units as u64);
            }
        }
        if units > 0 {
            st.duration = Some(rescale(units, chunk_tb, st.time_base));
            duration = duration.max(rescale(t.start + units, chunk_tb, Rational::MICROS));
        }
    }
    if duration == 0 && main.us_per_frame > 0 {
        duration = main.total_frames as i64 * main.us_per_frame as i64;
    }
    d.duration_us = (duration > 0).then_some(duration);
    for (t, st) in d.tracks.iter().zip(d.streams.iter_mut()).filter(|(t, _)| t.period > 1) {
        let r = st.params.frame_rate;
        st.params.frame_rate = Rational::new(r.num, r.den * t.period).reduced();
    }
    // Read ahead until the parameters hidden in the bitstreams are known.
    let mut chunks_read = 0usize;
    while d.tracks.iter().any(|t| t.probing) && chunks_read < 400 {
        let bytes: usize = d.out.iter().map(|p| p.data.len()).sum();
        if bytes > 48 << 20 {
            break;
        }
        match d.read_next() {
            Ok(()) => chunks_read += 1,
            Err(_) => break,
        }
    }
    d.flushed = true; // parameters are final from here on
    for t in d.tracks.iter_mut() {
        t.probing = false;
    }
    Ok(Box::new(d))
}

impl Demuxer for AviDemuxer {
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
        loop {
            if let Some(p) = self.out.pop_front() {
                return Ok(p);
            }
            if self.at_end {
                return Err(Error::Eof);
            }
            match self.read_next() {
                Ok(()) => {}
                Err(Error::Eof) => {
                    self.at_end = true;
                    self.flush();
                }
                Err(e) => return Err(e),
            }
        }
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("avi: cannot seek in a non-seekable input"));
        }
        if !self.has_index {
            self.scan_index()?;
        }
        let reference = self
            .tracks
            .iter()
            .position(|t| t.media == MediaType::Video && !t.index.is_empty())
            .or_else(|| self.tracks.iter().position(|t| !t.index.is_empty()));
        self.out.clear();
        self.at_end = false;
        for t in self.tracks.iter_mut() {
            if let Some(g) = t.pts_gen.as_mut() {
                g.reset();
            }
            if let Some(r) = t.reframer.as_mut() {
                r.clear();
            }
            t.reframe_ts = None;
        }
        let Some(r) = reference else {
            for t in self.tracks.iter_mut() {
                t.cum = 0;
                t.cursor = 0;
                t.resume_pos = 0;
            }
            return self.input.seek(self.movi_start);
        };
        let tr = &self.tracks[r];
        // the position is rounded to the nearest chunk
        let half = tr.time_us(1) / 2;
        let after = tr.index.partition_point(|e| tr.time_us(e.cum) <= ts_us.saturating_add(half));
        let mut k = after.saturating_sub(1);
        while k > 0 && !tr.index[k].key {
            k -= 1;
        }
        let entry = tr.index[k];
        let time = tr.time_us(entry.cum);
        let mut from = entry.pos;
        for (i, t) in self.tracks.iter_mut().enumerate() {
            let c = if i == r {
                k
            } else if self.indexed || t.index_sorted {
                t.index.partition_point(|e| t.time_us(e.cum) <= time).saturating_sub(1)
            } else {
                t.index.partition_point(|e| e.pos < entry.pos)
            };
            t.cursor = c;
            t.cum = t.index.get(c).map_or(t.index_end, |e| e.cum);
            t.resume_pos = t.index.get(c).map_or(entry.pos, |e| e.pos);
            from = from.min(t.resume_pos);
        }
        self.input.seek(from)
    }
}

// ---------------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------------

/// Default size limit of one RIFF segment.
const DEFAULT_RIFF_SIZE: u64 = 1 << 30;
/// Entries reserved in each stream's super index.
const SUPER_INDEX_ENTRIES: usize = 256;
const ODML_PLACEHOLDER: usize = 260;

/// How uncompressed frames are written.
struct RawOut {
    /// Bits per pixel of the DIB, 0 when the payload is written unchanged.
    dib_bits: u16,
    bpp: usize,
    swap_rb: bool,
    w: usize,
    h: usize,
}

struct MuxTrack {
    media: MediaType,
    chunk_id: [u8; 4],
    to_annexb: Option<ToAnnexB>,
    raw: Option<RawOut>,
    strip_adts: bool,
    scale: u32,
    rate: u32,
    sample_size: u32,
    /// The duration of an audio frame is taken from the first packet.
    scale_pending: bool,
    sample_rate: u32,
    time_base: Rational,
    strh_pos: u64,
    strf_pos: u64,
    indx_pos: u64,
    palette_pos: Option<u64>,
    patch_byte_rate: bool,
    chunks: u64,
    bytes: u64,
    max_chunk: u32,
    /// Frame number of the first packet.
    origin: Option<i64>,
    /// Entries of the current RIFF segment: (offset of the data from `movi`, size and flag).
    riff_entries: Vec<(u32, u32)>,
    riff_start_ticks: u64,
    /// (position, size, duration) of the standard index chunks written so far.
    super_index: Vec<(u64, u32, u32)>,
    first_riff_chunks: u64,
}

impl MuxTrack {
    fn ticks(&self) -> u64 {
        if self.sample_size > 0 {
            self.bytes / self.sample_size as u64
        } else {
            self.chunks
        }
    }
}

struct AviMuxer {
    out: Output,
    tracks: Vec<MuxTrack>,
    max_riff: u64,
    riff_start: u64,
    /// Position of the `movi` tag of the current segment.
    movi_pos: u64,
    riff_index: u32,
    /// Legacy index of the first segment: (stream, key, offset, size).
    idx1: Vec<(u8, bool, u32, u32)>,
    avih_pos: u64,
    odml_pos: u64,
    header_written: bool,
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let max_riff = match opts.get("max_riff_size") {
        Some(v) => fffmpeg_core::options::parse_size(v)
            .filter(|n| (4096..=(1u64 << 31) - (16 << 20)).contains(n))
            .ok_or_else(|| Error::arg("avi: max_riff_size must be between 4096 and 2 GiB"))?,
        None => DEFAULT_RIFF_SIZE,
    };
    Ok(Box::new(AviMuxer {
        out,
        tracks: Vec::new(),
        max_riff,
        riff_start: 0,
        movi_pos: 0,
        riff_index: 0,
        idx1: Vec::new(),
        avih_pos: 0,
        odml_pos: 0,
        header_written: false,
    }))
}

fn put_chunk(buf: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
    buf.extend_from_slice(tag);
    buf.extend_from_slice(&(body.len() as u32).to_le_bytes());
    buf.extend_from_slice(body);
    if body.len() & 1 == 1 {
        buf.push(0);
    }
}

fn put32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

/// Bring a rate into 32 bits.
fn fit_rate(r: Rational) -> (u32, u32) {
    let mut r = r.reduced();
    while r.num > u32::MAX as i64 || r.den > u32::MAX as i64 {
        r = Rational::new((r.num >> 1).max(1), (r.den >> 1).max(1));
    }
    (r.num.max(1) as u32, r.den.max(1) as u32)
}

/// Samples per frame of codecs with a fixed frame duration (0 when unknown).
fn audio_frame_size(p: &CodecParameters) -> u32 {
    let ch = p.channels.max(1) as u32;
    match p.codec_id {
        CodecId::AdpcmMs if p.block_align > 7 * ch => (p.block_align - 7 * ch) * 2 / ch + 2,
        CodecId::AdpcmImaWav if p.block_align > 4 * ch => (p.block_align - 4 * ch) * 8 / (4 * ch) + 1,
        _ if p.frame_size > 0 => p.frame_size,
        CodecId::Mp3 => {
            if p.sample_rate >= 32000 {
                1152
            } else {
                576
            }
        }
        CodecId::Mp2 => 1152,
        CodecId::Mp1 => 384,
        CodecId::Aac => 1024,
        CodecId::Ac3 => 1536,
        _ => 0,
    }
}

fn pcm_bits(codec: CodecId) -> Option<u16> {
    Some(match codec {
        CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => 8,
        CodecId::PcmS16le => 16,
        CodecId::PcmS24le => 24,
        CodecId::PcmS32le | CodecId::PcmF32le => 32,
        CodecId::PcmF64le => 64,
        _ => return None,
    })
}

/// Rows of a packed image as a bottom-up DIB with rows padded to 32 bits.
fn packed_to_dib(data: &[u8], raw: &RawOut) -> Result<Vec<u8>> {
    let row = raw.w * raw.bpp;
    if data.len() < row * raw.h {
        return Err(Error::invalid("avi: raw video packet is smaller than one frame"));
    }
    let stride = (raw.w * raw.dib_bits as usize).div_ceil(32) * 4;
    let mut out = vec![0u8; stride * raw.h];
    for y in 0..raw.h {
        let src = &data[y * row..(y + 1) * row];
        let dst = &mut out[(raw.h - 1 - y) * stride..][..row];
        dst.copy_from_slice(src);
        if raw.swap_rb {
            for px in dst.chunks_exact_mut(raw.bpp) {
                px.swap(0, 2);
            }
        }
    }
    Ok(out)
}

impl AviMuxer {
    fn patch32(&mut self, pos: u64, v: u32) -> Result<()> {
        self.out.seek(pos)?;
        self.out.put_u32le(v)
    }

    /// Write the standard index chunks of the current segment (OpenDML).
    fn write_segment_indexes(&mut self) -> Result<()> {
        for i in 0..self.tracks.len() {
            let entries = std::mem::take(&mut self.tracks[i].riff_entries);
            if entries.is_empty() {
                continue;
            }
            let t = &self.tracks[i];
            let mut body = Vec::with_capacity(24 + entries.len() * 8);
            put16(&mut body, 2);
            body.extend_from_slice(&[0, 1]); // AVI_INDEX_OF_CHUNKS
            put32(&mut body, entries.len() as u32);
            body.extend_from_slice(&t.chunk_id);
            body.extend_from_slice(&self.movi_pos.to_le_bytes());
            put32(&mut body, 0);
            for (offset, size) in &entries {
                put32(&mut body, *offset);
                put32(&mut body, *size);
            }
            let pos = self.out.tell();
            let tag = [b'i', b'x', t.chunk_id[0], t.chunk_id[1]];
            let duration = (t.ticks() - t.riff_start_ticks).min(u32::MAX as u64) as u32;
            self.out.put_tag(&tag)?;
            self.out.put_u32le(body.len() as u32)?;
            self.out.write(&body)?;
            let t = &mut self.tracks[i];
            t.riff_start_ticks = t.ticks();
            if t.super_index.len() < SUPER_INDEX_ENTRIES {
                t.super_index.push((pos, body.len() as u32 + 8, duration));
            }
        }
        Ok(())
    }

    /// Finish the current RIFF segment. `odml` tells whether the file has (or gets)
    /// more than one segment.
    fn close_segment(&mut self, odml: bool) -> Result<()> {
        if odml {
            self.write_segment_indexes()?;
        }
        let movi_end = self.out.tell();
        if self.riff_index == 0 {
            let mut body = Vec::with_capacity(self.idx1.len() * 16);
            for &(stream, key, offset, size) in &self.idx1 {
                body.extend_from_slice(&self.tracks[stream as usize].chunk_id);
                put32(&mut body, if key { AVIIF_KEYFRAME } else { 0 });
                put32(&mut body, offset);
                put32(&mut body, size);
            }
            self.idx1 = Vec::new();
            self.out.put_tag(b"idx1")?;
            self.out.put_u32le(body.len() as u32)?;
            self.out.write(&body)?;
            for t in self.tracks.iter_mut() {
                t.first_riff_chunks = t.chunks;
            }
        }
        let end = self.out.tell();
        if self.out.is_seekable() {
            self.patch32(self.movi_pos - 4, (movi_end - self.movi_pos) as u32)?;
            self.patch32(self.riff_start + 4, (end - self.riff_start - 8) as u32)?;
            self.out.seek(end)?;
        }
        Ok(())
    }

    fn start_segment(&mut self) -> Result<()> {
        self.riff_index += 1;
        self.riff_start = self.out.tell();
        self.out.put_tag(b"RIFF")?;
        self.out.put_u32le(0)?;
        self.out.put_tag(b"AVIX")?;
        self.out.put_tag(b"LIST")?;
        self.out.put_u32le(4)?;
        self.movi_pos = self.out.tell();
        self.out.put_tag(b"movi")
    }

    fn write_chunk(&mut self, i: usize, data: &[u8], key: bool) -> Result<()> {
        if data.len() > (1 << 30) {
            return Err(Error::invalid("avi: packet too large"));
        }
        // Would this chunk (and the indexes behind it) overflow the segment?
        let entries: usize = self.tracks.iter().map(|t| t.riff_entries.len()).sum();
        let index_bytes = (self.idx1.len() * 16 + entries * 8 + self.tracks.len() * 40) as u64;
        let used = self.out.tell() - self.riff_start;
        if used + data.len() as u64 + 16 + index_bytes > self.max_riff && self.out.tell() > self.movi_pos + 4 {
            self.close_segment(true)?;
            self.start_segment()?;
        }
        let pos = self.out.tell();
        let t = &mut self.tracks[i];
        self.out.put_tag(&t.chunk_id)?;
        self.out.put_u32le(data.len() as u32)?;
        self.out.write(data)?;
        if data.len() & 1 == 1 {
            self.out.put_u8(0)?;
        }
        let offset = (pos - self.movi_pos) as u32;
        if self.riff_index == 0 {
            self.idx1.push((i as u8, key, offset, data.len() as u32));
        }
        t.riff_entries.push((offset + 8, data.len() as u32 | if key { 0 } else { 0x8000_0000 }));
        t.chunks += 1;
        t.bytes += data.len() as u64;
        t.max_chunk = t.max_chunk.max(data.len() as u32);
        Ok(())
    }
}

impl Muxer for AviMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if streams.is_empty() || streams.len() > 99 {
            return Err(Error::arg("avi: between 1 and 99 streams are supported"));
        }
        let start = self.out.tell();
        let mut hdrl = b"hdrl".to_vec();
        let video = streams.iter().find(|s| s.params.media_type == MediaType::Video);
        let mut avih = Vec::with_capacity(56);
        let us_per_frame = video.map_or(0, |s| {
            let r = if s.params.frame_rate.num > 0 && s.params.frame_rate.den > 0 {
                s.params.frame_rate
            } else {
                s.time_base.inv()
            };
            (1e6 / r.as_f64().max(1e-3)).round().min(u32::MAX as f64) as u32
        });
        let byte_rate: u64 = streams.iter().map(|s| s.params.bit_rate / 8).sum();
        put32(&mut avih, us_per_frame);
        put32(&mut avih, byte_rate.min(u32::MAX as u64) as u32);
        put32(&mut avih, 0);
        put32(&mut avih, AVIF_HASINDEX | AVIF_ISINTERLEAVED | AVIF_TRUSTCKTYPE);
        put32(&mut avih, 0); // total frames, patched
        put32(&mut avih, 0);
        put32(&mut avih, streams.len() as u32);
        put32(&mut avih, 1 << 20);
        put32(&mut avih, video.map_or(0, |s| s.params.width as u32));
        put32(&mut avih, video.map_or(0, |s| s.params.height as u32));
        avih.extend_from_slice(&[0; 16]);
        // Offsets below are relative to the `hdrl` tag, which sits at `start + 20`.
        let base = start + 20;
        self.avih_pos = base + hdrl.len() as u64 + 8;
        put_chunk(&mut hdrl, b"avih", &avih);

        for (n, s) in streams.iter().enumerate() {
            let p = &s.params;
            let digits = [b'0' + (n / 10) as u8, b'0' + (n % 10) as u8];
            let mut t = MuxTrack {
                media: p.media_type,
                chunk_id: [digits[0], digits[1], b'd', b'c'],
                to_annexb: None,
                raw: None,
                strip_adts: false,
                scale: 1,
                rate: 25,
                sample_size: 0,
                scale_pending: false,
                sample_rate: p.sample_rate,
                time_base: s.time_base,
                strh_pos: 0,
                strf_pos: 0,
                indx_pos: 0,
                palette_pos: None,
                patch_byte_rate: false,
                chunks: 0,
                bytes: 0,
                max_chunk: 0,
                origin: None,
                riff_entries: Vec::new(),
                riff_start_ticks: 0,
                super_index: Vec::new(),
                first_riff_chunks: 0,
            };
            let mut strf = Vec::new();
            let handler: [u8; 4];
            let mut fcc_type = *b"vids";
            let mut palette_rel = None;
            match p.media_type {
                MediaType::Video => {
                    if p.width == 0 || p.height == 0 || p.width > 65535 || p.height > 65535 {
                        return Err(Error::arg("avi: video stream without valid dimensions"));
                    }
                    let (w, h) = (p.width, p.height);
                    let fps =
                        if p.frame_rate.num > 0 && p.frame_rate.den > 0 { p.frame_rate } else { s.time_base.inv() };
                    if fps.num <= 0 || fps.den <= 0 {
                        return Err(Error::arg("avi: video stream without a frame rate"));
                    }
                    (t.rate, t.scale) = fit_rate(fps);
                    let mut extra: &[u8] = &[];
                    let (tag, bits, image_size, colors);
                    if p.codec_id == CodecId::RawVideo {
                        let pix = p.pix_fmt.ok_or_else(|| Error::arg("avi: raw video without a pixel format"))?;
                        let dib = |bits: u16, bpp: usize, swap_rb: bool| RawOut { dib_bits: bits, bpp, swap_rb, w, h };
                        let (fourcc, depth, raw): ([u8; 4], u16, Option<RawOut>) = match pix {
                            PixelFormat::Bgr24 => ([0; 4], 24, Some(dib(24, 3, false))),
                            PixelFormat::Rgb24 => ([0; 4], 24, Some(dib(24, 3, true))),
                            PixelFormat::Bgra => ([0; 4], 32, Some(dib(32, 4, false))),
                            PixelFormat::Rgba => ([0; 4], 32, Some(dib(32, 4, true))),
                            PixelFormat::Pal8 => ([0; 4], 8, Some(dib(8, 1, false))),
                            PixelFormat::Yuv420p => (*b"I420", 12, None),
                            PixelFormat::Yuyv422 => (*b"YUY2", 16, None),
                            PixelFormat::Uyvy422 => (*b"UYVY", 16, None),
                            PixelFormat::Nv12 => (*b"NV12", 12, None),
                            PixelFormat::Nv21 => (*b"NV21", 12, None),
                            PixelFormat::Gray8 => (*b"Y800", 8, None),
                            PixelFormat::Yuv422p => (*b"Y42B", 16, None),
                            PixelFormat::Yuv444p => (*b"444P", 24, None),
                            other => {
                                let name = other.name();
                                let hint = "use bgr24, bgra, yuv420p, yuyv422 or uyvy422";
                                return Err(Error::unsupported(format!(
                                    "avi: raw video in {name} is not supported ({hint})"
                                )));
                            }
                        };
                        tag = fourcc;
                        bits = depth;
                        image_size = match &raw {
                            Some(r) => (w * r.dib_bits as usize).div_ceil(32) * 4 * h,
                            None => pix.image_size(w, h),
                        };
                        colors = if pix == PixelFormat::Pal8 { 256 } else { 0 };
                        t.raw = Some(raw.unwrap_or(RawOut { dib_bits: 0, bpp: 0, swap_rb: false, w, h }));
                        if tag == [0; 4] {
                            t.chunk_id[2..].copy_from_slice(b"db");
                        }
                    } else {
                        tag = video_tag(p).ok_or_else(|| {
                            Error::unsupported(format!("avi: video codec '{}' is not supported", p.codec_id))
                        })?;
                        bits = 24;
                        image_size = w * h * 3;
                        colors = 0;
                        if matches!(p.codec_id, CodecId::H264 | CodecId::Hevc) {
                            t.to_annexb = Some(ToAnnexB::new(p.codec_id, &p.extradata)?);
                        } else if !matches!(p.codec_id, CodecId::Av1 | CodecId::Vp9) {
                            extra = &p.extradata;
                        }
                    }
                    handler = tag;
                    put32(&mut strf, 40 + extra.len() as u32);
                    put32(&mut strf, w as u32);
                    put32(&mut strf, h as u32);
                    put16(&mut strf, 1);
                    put16(&mut strf, bits);
                    strf.extend_from_slice(&tag);
                    put32(&mut strf, image_size.min(u32::MAX as usize) as u32);
                    put32(&mut strf, 0);
                    put32(&mut strf, 0);
                    put32(&mut strf, colors);
                    put32(&mut strf, 0);
                    if colors > 0 {
                        // Grey ramp until the palette of the first frame is known.
                        palette_rel = Some(strf.len());
                        for c in 0..=255u8 {
                            strf.extend_from_slice(&[c, c, c, 0]);
                        }
                    }
                    strf.extend_from_slice(extra);
                    if extra.len() % 2 != 0 {
                        strf.push(0);
                    }
                }
                MediaType::Audio => {
                    fcc_type = *b"auds";
                    handler = [1, 0, 0, 0];
                    t.chunk_id[2..].copy_from_slice(b"wb");
                    let tag = audio_tag(p.codec_id).ok_or_else(|| {
                        Error::unsupported(format!("avi: audio codec '{}' is not supported", p.codec_id))
                    })?;
                    if p.sample_rate == 0 || p.channels == 0 {
                        return Err(Error::arg("avi: audio stream without sample rate or channels"));
                    }
                    let ch = p.channels as u32;
                    let frame = audio_frame_size(p);
                    let mut extra: Cow<[u8]> = Cow::Borrowed(&[]);
                    let (block_align, bits): (u32, u16);
                    if let Some(depth) = pcm_bits(p.codec_id) {
                        block_align = ch * depth as u32 / 8;
                        bits = depth;
                        t.sample_size = block_align;
                        (t.scale, t.rate) = (1, p.sample_rate);
                    } else {
                        match p.codec_id {
                            CodecId::AdpcmMs | CodecId::AdpcmImaWav => {
                                if p.block_align == 0 || frame == 0 {
                                    return Err(Error::arg("avi: ADPCM needs a block size"));
                                }
                                block_align = p.block_align;
                                bits = 4;
                                t.sample_size = block_align;
                                extra = Cow::Borrowed(&p.extradata);
                            }
                            CodecId::Mp3 => {
                                block_align = frame;
                                bits = 0;
                                // MPEGLAYER3WAVEFORMAT
                                let mut e = Vec::new();
                                put16(&mut e, 1);
                                put32(&mut e, 2);
                                put16(&mut e, frame as u16);
                                put16(&mut e, 1);
                                put16(&mut e, 1393);
                                extra = Cow::Owned(e);
                            }
                            CodecId::Mp2 => {
                                // the bytes of a frame; a smaller number would make readers
                                // count more than one
                                block_align = match p.bit_rate {
                                    0 => frame,
                                    b => (144 * b).div_ceil(p.sample_rate.max(1) as u64) as u32,
                                };
                                bits = 0;
                                // MPEG1WAVEFORMAT
                                let mut e = Vec::new();
                                put16(&mut e, 2);
                                put32(&mut e, p.bit_rate.min(u32::MAX as u64) as u32);
                                put16(&mut e, if ch == 2 { 1 } else { 8 });
                                put16(&mut e, 0);
                                put16(&mut e, 1);
                                put16(&mut e, 16);
                                put32(&mut e, 0);
                                put32(&mut e, 0);
                                extra = Cow::Owned(e);
                            }
                            CodecId::Aac => {
                                block_align = 768 * ch;
                                bits = 16;
                                if p.extradata.is_empty() {
                                    t.strip_adts = true;
                                    extra = Cow::Owned(h26x::aac_make_asc(2, p.sample_rate, p.channels.min(7) as u8));
                                } else {
                                    extra = Cow::Borrowed(&p.extradata);
                                }
                            }
                            CodecId::Ac3 => {
                                block_align = 3840;
                                bits = 0;
                            }
                            _ => {
                                block_align = p.block_align.max(1);
                                bits = p.bits_per_sample.min(64) as u16;
                                extra = Cow::Borrowed(&p.extradata);
                            }
                        }
                        if frame > 0 {
                            (t.scale, t.rate) = fit_rate(Rational::new(frame as i64, p.sample_rate as i64));
                        } else {
                            // Not known yet: assume 1024 samples until the first packet tells.
                            t.scale_pending = true;
                            (t.scale, t.rate) = fit_rate(Rational::new(1024, p.sample_rate as i64));
                        }
                    }
                    if extra.len() > 0xffff {
                        return Err(Error::invalid("avi: audio extradata too large"));
                    }
                    let avg_bytes = if t.sample_size > 0 && pcm_bits(p.codec_id).is_some() {
                        p.sample_rate as u64 * block_align as u64
                    } else {
                        p.bit_rate / 8
                    };
                    t.patch_byte_rate = avg_bytes == 0;
                    put16(&mut strf, tag);
                    put16(&mut strf, p.channels);
                    put32(&mut strf, p.sample_rate);
                    put32(&mut strf, avg_bytes.min(u32::MAX as u64) as u32);
                    put16(&mut strf, block_align.min(0xffff) as u16);
                    put16(&mut strf, bits);
                    if tag != 1 {
                        put16(&mut strf, extra.len() as u16);
                        strf.extend_from_slice(&extra);
                    }
                }
                other => {
                    return Err(Error::unsupported(format!("avi: {} streams are not supported", other.name())));
                }
            }
            let mut strh = Vec::with_capacity(56);
            strh.extend_from_slice(&fcc_type);
            strh.extend_from_slice(&handler);
            put32(&mut strh, 0); // flags
            put32(&mut strh, 0); // priority, language
            put32(&mut strh, 0); // initial frames
            put32(&mut strh, t.scale);
            put32(&mut strh, t.rate);
            put32(&mut strh, 0); // start
            put32(&mut strh, 0); // length, patched
            put32(&mut strh, 1 << 20); // suggested buffer size, patched
            put32(&mut strh, 0xffff_ffff); // quality
            put32(&mut strh, t.sample_size);
            put16(&mut strh, 0);
            put16(&mut strh, 0);
            put16(&mut strh, if t.media == MediaType::Video { p.width as u16 } else { 0 });
            put16(&mut strh, if t.media == MediaType::Video { p.height as u16 } else { 0 });

            let mut strl = b"strl".to_vec();
            let strh_rel = strl.len() + 8;
            put_chunk(&mut strl, b"strh", &strh);
            let strf_rel = strl.len() + 8;
            put_chunk(&mut strl, b"strf", &strf);
            // Room for the OpenDML super index, an unused chunk in plain AVI files.
            let indx_rel = strl.len();
            let mut indx = vec![0u8; 24 + 16 * SUPER_INDEX_ENTRIES];
            indx[0] = 4;
            indx[8..12].copy_from_slice(&t.chunk_id);
            put_chunk(&mut strl, b"JUNK", &indx);
            if t.media == MediaType::Video && p.sar.num > 0 && p.sar.den > 0 && p.sar.num != p.sar.den {
                // Video properties carry the display aspect ratio.
                let dar = Rational::new(p.width as i64 * p.sar.num, p.height as i64 * p.sar.den).reduced();
                let mut dar = (dar.num, dar.den);
                while dar.0 > 0xffff || dar.1 > 0xffff {
                    dar = ((dar.0 >> 1).max(1), (dar.1 >> 1).max(1));
                }
                let (w, h) = (p.width as u32, p.height as u32);
                let mut v = Vec::with_capacity(68);
                let refresh = (t.rate as f64 / t.scale as f64).round() as u32;
                for value in [0, 0, refresh, w, h, ((dar.0 as u32) << 16) | dar.1 as u32, w, h, 1] {
                    put32(&mut v, value);
                }
                for value in [h, w, h, w, 0, 0, 0, 0] {
                    put32(&mut v, value);
                }
                put_chunk(&mut strl, b"vprp", &v);
            }
            let list_body = base + hdrl.len() as u64 + 8;
            t.strh_pos = list_body + strh_rel as u64;
            t.strf_pos = list_body + strf_rel as u64;
            t.indx_pos = list_body + indx_rel as u64;
            t.palette_pos = palette_rel.map(|r| t.strf_pos + r as u64);
            put_chunk(&mut hdrl, b"LIST", &strl);
            self.tracks.push(t);
        }
        self.odml_pos = base + hdrl.len() as u64;
        put_chunk(&mut hdrl, b"JUNK", &[0u8; ODML_PLACEHOLDER]);

        // INFO list
        let mut info = b"INFO".to_vec();
        // In the order of the chunk ids, like ffmpeg. ISFT is the muxing program, from the
        // `encoder` tag (absent with -bitexact).
        const INFO_TAGS: [(&[u8; 4], &str); 18] = [
            (b"IARL", "archival_location"),
            (b"IART", "artist"),
            (b"ICMT", "comment"),
            (b"ICOP", "copyright"),
            (b"ICRD", "date"),
            (b"IENG", "engineer"),
            (b"IGNR", "genre"),
            (b"IKEY", "keywords"),
            (b"ILNG", "language"),
            (b"IMED", "medium"),
            (b"INAM", "title"),
            (b"IPRD", "album"),
            (b"IPRT", "track"),
            (b"ISBJ", "subject"),
            (b"ISFT", "encoder"),
            (b"ISMP", "timecode"),
            (b"ISRC", "source"),
            (b"ITCH", "encoded_by"),
        ];
        for (tag, key) in INFO_TAGS {
            let Some(value) = metadata.get_ci(key).filter(|v| !v.is_empty() && v.len() <= 1 << 20) else { continue };
            let mut text = value.as_bytes().to_vec();
            text.push(0);
            put_chunk(&mut info, tag, &text);
        }

        self.riff_start = start;
        self.out.put_tag(b"RIFF")?;
        self.out.put_u32le(0)?;
        self.out.put_tag(b"AVI ")?;
        self.out.put_tag(b"LIST")?;
        self.out.put_u32le(hdrl.len() as u32)?;
        self.out.write(&hdrl)?;
        self.out.put_tag(b"LIST")?;
        self.out.put_u32le(info.len() as u32)?;
        self.out.write(&info)?;
        self.out.put_tag(b"LIST")?;
        self.out.put_u32le(4)?;
        self.movi_pos = self.out.tell();
        self.out.put_tag(b"movi")?;
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let i = packet.stream_index;
        let seekable = self.out.is_seekable();
        let Some(t) = self.tracks.get_mut(i) else {
            return Err(Error::arg("avi: packet for an undeclared stream"));
        };
        let tb = if packet.time_base.num > 0 && packet.time_base.den > 0 { packet.time_base } else { t.time_base };
        let mut payload: Cow<[u8]> = Cow::Borrowed(&packet.data);
        let mut palette: Option<(u64, Vec<u8>)> = None;
        if let Some(conv) = t.to_annexb.as_mut() {
            payload = Cow::Owned(conv.convert(&packet.data, packet.key)?);
        } else if let Some(raw) = &t.raw {
            if raw.dib_bits > 0 {
                payload = Cow::Owned(packed_to_dib(&packet.data, raw)?);
                if let Some(pos) = t.palette_pos.take() {
                    // The palette travels behind the indices of each frame.
                    if let Some(pal) = packet.data.get(raw.w * raw.h..raw.w * raw.h + 1024) {
                        let mut entries = pal.to_vec();
                        for e in entries.chunks_exact_mut(4) {
                            e[3] = 0;
                        }
                        palette = Some((pos, entries));
                    }
                }
            }
        } else if t.strip_adts {
            if let Some((_, raw)) = strip_adts(&packet.data) {
                payload = Cow::Owned(raw.to_vec());
            }
        }
        if payload.is_empty() {
            return Ok(());
        }
        let video = t.media == MediaType::Video;
        let mut skipped = 0;
        if video {
            if let Some(dts) = packet.dts_or_pts() {
                // Frames are counted, not timed: fill holes with empty (dropped) frames.
                let per_frame = Rational::new(t.scale as i64, t.rate as i64);
                let n = rescale(dts, tb, per_frame);
                let ten_seconds = rescale(10, Rational::new(1, 1), per_frame);
                let origin = *t.origin.get_or_insert(if (0..=ten_seconds).contains(&n) { 0 } else { n });
                let gap = n - origin - t.chunks as i64;
                if (1..=60_000).contains(&gap) {
                    skipped = gap;
                }
            }
        } else if t.scale_pending {
            t.scale_pending = false;
            let samples = rescale(packet.duration, tb, Rational::new(1, t.sample_rate.max(1) as i64));
            if samples > 0 {
                (t.scale, t.rate) = fit_rate(Rational::new(samples, t.sample_rate.max(1) as i64));
            }
        }
        let key = packet.key || !video;
        if let (Some((pos, entries)), true) = (palette, seekable) {
            let here = self.out.tell();
            self.out.seek(pos)?;
            self.out.write(&entries)?;
            self.out.seek(here)?;
        }
        for _ in 0..skipped {
            self.write_chunk(i, &[], false)?;
        }
        self.write_chunk(i, &payload, key)
    }

    fn write_trailer(&mut self) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("avi: write_header was not called"));
        }
        let odml = self.riff_index > 0;
        self.close_segment(odml)?;
        let end = self.out.tell();
        if self.out.is_seekable() {
            // Totals for the headers.
            let mut seconds = 0f64;
            let mut bytes = 0u64;
            for t in &self.tracks {
                seconds = seconds.max(t.ticks() as f64 * t.scale as f64 / t.rate as f64);
                bytes += t.bytes;
            }
            let video = self.tracks.iter().position(|t| t.media == MediaType::Video);
            let legacy_frames = match video {
                Some(v) => self.tracks[v].first_riff_chunks,
                None => self.tracks.iter().map(|t| t.first_riff_chunks).max().unwrap_or(0),
            };
            if seconds > 0.0 {
                self.patch32(self.avih_pos + 4, (bytes as f64 / seconds).min(u32::MAX as f64) as u32)?;
            }
            self.patch32(self.avih_pos + 16, legacy_frames.min(u32::MAX as u64) as u32)?;
            for i in 0..self.tracks.len() {
                let t = &self.tracks[i];
                let (strh, strf, indx) = (t.strh_pos, t.strf_pos, t.indx_pos);
                let (scale, rate, ticks, max_chunk) = (t.scale, t.rate, t.ticks(), t.max_chunk);
                let audio = t.media == MediaType::Audio;
                let chunk_id = t.chunk_id;
                let byte_rate = if t.patch_byte_rate && ticks > 0 {
                    Some((t.bytes as f64 * rate as f64 / (ticks as f64 * scale as f64)).min(u32::MAX as f64) as u32)
                } else {
                    None
                };
                let supers = t.super_index.clone();
                self.patch32(strh + 20, scale)?;
                self.patch32(strh + 24, rate)?;
                self.patch32(strh + 32, ticks.min(u32::MAX as u64) as u32)?;
                self.patch32(strh + 36, max_chunk)?;
                if let (true, Some(rate)) = (audio, byte_rate) {
                    self.patch32(strf + 8, rate)?;
                }
                if odml {
                    // The reserved chunk becomes the super index.
                    let mut body = Vec::with_capacity(24 + supers.len() * 16);
                    put16(&mut body, 4);
                    body.extend_from_slice(&[0, 0]); // AVI_INDEX_OF_INDEXES
                    put32(&mut body, supers.len() as u32);
                    body.extend_from_slice(&chunk_id);
                    body.extend_from_slice(&[0; 12]);
                    for (pos, size, duration) in supers {
                        body.extend_from_slice(&pos.to_le_bytes());
                        put32(&mut body, size);
                        put32(&mut body, duration);
                    }
                    self.out.seek(indx)?;
                    self.out.put_tag(b"indx")?;
                    self.out.seek(indx + 8)?;
                    self.out.write(&body)?;
                }
            }
            if odml {
                let total = match video {
                    Some(v) => self.tracks[v].chunks,
                    None => self.tracks.iter().map(|t| t.chunks).max().unwrap_or(0),
                };
                let mut body = b"odmldmlh".to_vec();
                put32(&mut body, ODML_PLACEHOLDER as u32 - 12);
                put32(&mut body, total.min(u32::MAX as u64) as u32);
                self.out.seek(self.odml_pos)?;
                self.out.put_tag(b"LIST")?;
                self.out.seek(self.odml_pos + 8)?;
                self.out.write(&body)?;
            }
            self.out.seek(end)?;
        }
        self.out.flush()
    }
}
