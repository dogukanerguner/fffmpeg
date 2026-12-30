//! Matroska codec id ⇄ [`CodecId`] mapping, `CodecPrivate` ⇄ `extradata` conversion and
//! the small bitstream helpers both directions need (hvcC / av1C building, frame
//! duration sniffing, WavPack and ProRes framing).
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x;
use fffmpeg_core::{CodecId, CodecParameters, Error, MediaType, PixelFormat, Result, SampleFormat};

/// Per-packet payload transformation between the Matroska block form and the FFFmpeg
/// packet convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadForm {
    /// Block payload == packet payload.
    Plain,
    /// Matroska omits the 8 byte `size` + `icpf` frame atom header.
    ProRes,
    /// Matroska stores WavPack blocks with a shortened header.
    WavPack { version: u16 },
    /// WebM (`D_WEBVTT/*`) stores `identifier \n settings \n payload`.
    WebVtt,
}

/// What a Matroska track turned out to be.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub codec: CodecId,
    pub extradata: Vec<u8>,
    pub codec_tag: u32,
    pub form: PayloadForm,
    /// Block timestamps are decode timestamps (VfW compatibility mode).
    pub ts_is_dts: bool,
    pub pix_fmt: Option<PixelFormat>,
    pub sample_fmt: Option<SampleFormat>,
    /// Overrides read from BITMAPINFOHEADER / WAVEFORMATEX (0 = keep track value).
    pub width: usize,
    pub height: usize,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits: u32,
    pub block_align: u32,
    pub bit_rate: u64,
}

impl Resolved {
    fn new(codec: CodecId) -> Resolved {
        Resolved {
            codec,
            extradata: Vec::new(),
            codec_tag: 0,
            form: PayloadForm::Plain,
            ts_is_dts: false,
            pix_fmt: None,
            sample_fmt: None,
            width: 0,
            height: 0,
            sample_rate: 0,
            channels: 0,
            bits: 0,
            block_align: 0,
            bit_rate: 0,
        }
    }
    fn with_private(codec: CodecId, private: &[u8]) -> Resolved {
        Resolved { extradata: private.to_vec(), ..Resolved::new(codec) }
    }
}

/// Audio properties of the track entry, needed to resolve some codec ids.
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioHint {
    pub sample_rate: u32,
    pub out_sample_rate: u32,
    pub channels: u16,
    pub bits: u32,
}

const FOURCCS: &[(&[u8; 4], CodecId)] = &[
    (b"H264", CodecId::H264),
    (b"h264", CodecId::H264),
    (b"X264", CodecId::H264),
    (b"x264", CodecId::H264),
    (b"avc1", CodecId::H264),
    (b"AVC1", CodecId::H264),
    (b"DAVC", CodecId::H264),
    (b"HEVC", CodecId::Hevc),
    (b"hevc", CodecId::Hevc),
    (b"H265", CodecId::Hevc),
    (b"h265", CodecId::Hevc),
    (b"X265", CodecId::Hevc),
    (b"x265", CodecId::Hevc),
    (b"hvc1", CodecId::Hevc),
    (b"hev1", CodecId::Hevc),
    (b"vvc1", CodecId::Vvc),
    (b"FMP4", CodecId::Mpeg4),
    (b"XVID", CodecId::Mpeg4),
    (b"xvid", CodecId::Mpeg4),
    (b"DIVX", CodecId::Mpeg4),
    (b"divx", CodecId::Mpeg4),
    (b"DX50", CodecId::Mpeg4),
    (b"MP4V", CodecId::Mpeg4),
    (b"mp4v", CodecId::Mpeg4),
    (b"M4S2", CodecId::Mpeg4),
    (b"3IV2", CodecId::Mpeg4),
    (b"FVFW", CodecId::Mpeg4),
    (b"MJPG", CodecId::Mjpeg),
    (b"mjpg", CodecId::Mjpeg),
    (b"jpeg", CodecId::Mjpeg),
    (b"JPEG", CodecId::Mjpeg),
    (b"VP80", CodecId::Vp8),
    (b"VP90", CodecId::Vp9),
    (b"AV01", CodecId::Av1),
    (b"mpg1", CodecId::Mpeg1Video),
    (b"MPG1", CodecId::Mpeg1Video),
    (b"mpg2", CodecId::Mpeg2Video),
    (b"MPG2", CodecId::Mpeg2Video),
    (b"MPEG", CodecId::Mpeg2Video),
    (b"FFV1", CodecId::Ffv1),
    (b"HFYU", CodecId::HuffYuv),
    (b"FFVH", CodecId::FfvHuff),
    (b"ULRG", CodecId::UtVideo),
    (b"ULRA", CodecId::UtVideo),
    (b"ULY0", CodecId::UtVideo),
    (b"ULY2", CodecId::UtVideo),
    (b"ULY4", CodecId::UtVideo),
    (b"ULH0", CodecId::UtVideo),
    (b"ULH2", CodecId::UtVideo),
    (b"ULH4", CodecId::UtVideo),
    (b"WMV1", CodecId::Wmv1),
    (b"WMV2", CodecId::Wmv2),
    (b"MP42", CodecId::Msmpeg4v2),
    (b"MP43", CodecId::Msmpeg4v3),
    (b"DIV3", CodecId::Msmpeg4v3),
    (b"WMV3", CodecId::Wmv3),
    (b"WVC1", CodecId::Vc1),
    (b"WMVA", CodecId::Vc1),
    (b"FLV1", CodecId::Flv1),
    (b"H263", CodecId::H263),
    (b"h263", CodecId::H263),
    (b"s263", CodecId::H263),
    (b"U263", CodecId::H263),
    (b"dvsd", CodecId::DvVideo),
    (b"dvhd", CodecId::DvVideo),
    (b"dvsl", CodecId::DvVideo),
    (b"dv25", CodecId::DvVideo),
    (b"dv50", CodecId::DvVideo),
    (b"dvc ", CodecId::DvVideo),
    (b"dvcp", CodecId::DvVideo),
    (b"cvid", CodecId::Cinepak),
    (b"mrle", CodecId::Msrle),
    (b"\x01\0\0\0", CodecId::Msrle),
    (b"rle ", CodecId::Qtrle),
    (b"apch", CodecId::ProRes),
    (b"apcn", CodecId::ProRes),
    (b"apcs", CodecId::ProRes),
    (b"apco", CodecId::ProRes),
    (b"ap4h", CodecId::ProRes),
    (b"ap4x", CodecId::ProRes),
    (b"AVdn", CodecId::DnxHd),
    (b"AVdh", CodecId::DnxHd),
    (b"theo", CodecId::Theora),
    (b"MPNG", CodecId::Png),
    (b"png ", CodecId::Png),
    (b"FFFV", CodecId::Fffv),
    (b"\0\0\0\0", CodecId::RawVideo),
];

fn codec_from_fourcc(fcc: &[u8; 4]) -> CodecId {
    FOURCCS.iter().find(|(f, _)| *f == fcc).map_or(CodecId::Unknown, |&(_, c)| c)
}

fn fourcc_for_codec(id: CodecId) -> Option<[u8; 4]> {
    FOURCCS.iter().find(|&&(_, c)| c == id).map(|&(f, _)| *f)
}

const WAV_TAGS: &[(u16, CodecId)] = &[
    (0x0002, CodecId::AdpcmMs),
    (0x0006, CodecId::PcmAlaw),
    (0x0007, CodecId::PcmMulaw),
    (0x0011, CodecId::AdpcmImaWav),
    (0x0031, CodecId::Gsm),
    (0x0045, CodecId::AdpcmG726),
    (0x028f, CodecId::AdpcmG722),
    (0x0050, CodecId::Mp2),
    (0x0055, CodecId::Mp3),
    (0x0057, CodecId::AmrNb),
    (0x0058, CodecId::AmrWb),
    (0x00ff, CodecId::Aac),
    (0x1610, CodecId::Aac),
    (0x706d, CodecId::Aac),
    (0x0160, CodecId::Wmav1),
    (0x0161, CodecId::Wmav2),
    (0x2000, CodecId::Ac3),
    (0x2001, CodecId::Dts),
    (0xa109, CodecId::Speex),
    (0xf1ac, CodecId::Flac),
];

fn pcm_le(bits: u32) -> (CodecId, Option<SampleFormat>) {
    match bits {
        8 => (CodecId::PcmU8, Some(SampleFormat::U8)),
        16 => (CodecId::PcmS16le, Some(SampleFormat::S16)),
        24 => (CodecId::PcmS24le, Some(SampleFormat::S32)),
        32 => (CodecId::PcmS32le, Some(SampleFormat::S32)),
        _ => (CodecId::Unknown, None),
    }
}

fn le16(d: &[u8], o: usize) -> u32 {
    u16::from_le_bytes([d[o], d[o + 1]]) as u32
}
fn le32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

/// Extract the 34 byte STREAMINFO body from a Matroska FLAC `CodecPrivate`.
fn flac_streaminfo(private: &[u8]) -> Vec<u8> {
    if private.len() >= 4 && &private[..4] == b"fLaC" {
        let mut i = 4;
        while i + 4 <= private.len() {
            let ty = private[i] & 0x7f;
            let last = private[i] & 0x80 != 0;
            let len = ((private[i + 1] as usize) << 16) | ((private[i + 2] as usize) << 8) | private[i + 3] as usize;
            i += 4;
            if i + len > private.len() {
                break;
            }
            if ty == 0 && len >= 34 {
                return private[i..i + 34].to_vec();
            }
            i += len;
            if last {
                break;
            }
        }
        Vec::new()
    } else if private.len() == 34 {
        private.to_vec()
    } else if private.len() == 38 && private[0] & 0x7f == 0 {
        private[4..].to_vec()
    } else {
        Vec::new()
    }
}

/// AudioSpecificConfig for the legacy `A_AAC/MPEG?/<profile>` ids.
fn synth_asc(codec_id: &str, hint: &AudioHint) -> Vec<u8> {
    let ot: u8 = if codec_id.contains("/MAIN") {
        1
    } else if codec_id.contains("/SSR") {
        3
    } else if codec_id.contains("/LTP") {
        4
    } else {
        2
    };
    let rate = if hint.sample_rate > 0 { hint.sample_rate } else { 44100 };
    let idx = h26x::AAC_SAMPLE_RATES.iter().position(|&r| r == rate).unwrap_or(4) as u8;
    let ch = hint.channels.min(7) as u8;
    let mut asc = vec![(ot << 3) | (idx >> 1), (idx << 7) | (ch << 3)];
    if codec_id.contains("SBR") {
        let out = if hint.out_sample_rate > 0 { hint.out_sample_rate } else { rate * 2 };
        let eidx = h26x::AAC_SAMPLE_RATES.iter().position(|&r| r == out).unwrap_or(idx as usize) as u8;
        // sync extension 0x2b7 (11 bits), object type 5 (5 bits), sbr present (1), rate index (4)
        asc.extend_from_slice(&[0x56, 0xe5, 0x80 | (eidx << 3)]);
    }
    asc
}

/// The header of a TTA file for a track without one: format, channels, bits per sample, sample
/// rate, number of samples and a CRC-32.
pub fn tta_header(channels: u16, bits: u16, rate: u32, samples: u32) -> Vec<u8> {
    let mut h = b"TTA1\x01\0".to_vec();
    h.extend_from_slice(&channels.to_le_bytes());
    h.extend_from_slice(&bits.to_le_bytes());
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&samples.to_le_bytes());
    let mut crc = u32::MAX;
    for b in &h {
        crc ^= *b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
        }
    }
    h.extend_from_slice(&(!crc).to_le_bytes());
    h
}

/// Resolve a track's `CodecID` + `CodecPrivate` into FFFmpeg terms.
pub fn resolve(codec_id: &str, private: &[u8], hint: &AudioHint, uncompressed_fourcc: &[u8]) -> Resolved {
    use CodecId::*;
    let p = private;
    match codec_id {
        // ---------------------------------------------------------------- video
        "V_MPEG4/ISO/AVC" => Resolved::with_private(H264, p),
        "V_MPEGH/ISO/HEVC" => Resolved::with_private(Hevc, p),
        "V_MPEGI/ISO/VVC" => Resolved::with_private(Vvc, p),
        "V_AV1" => Resolved::with_private(Av1, p),
        "V_VP8" => Resolved::new(Vp8),
        "V_VP9" => Resolved::new(Vp9),
        "V_MPEG4/ISO/ASP" | "V_MPEG4/ISO/SP" | "V_MPEG4/ISO/AP" => Resolved::with_private(Mpeg4, p),
        "V_MPEG2" => Resolved::with_private(Mpeg2Video, p),
        "V_MPEG1" => Resolved::with_private(Mpeg1Video, p),
        "V_THEORA" => Resolved::with_private(Theora, p),
        "V_MJPEG" => Resolved::new(Mjpeg),
        "V_FFV1" => Resolved::with_private(Ffv1, p),
        "V_PRORES" => {
            let mut r = Resolved::new(ProRes);
            r.form = PayloadForm::ProRes;
            if p.len() >= 4 {
                r.codec_tag = le32(p, 0);
            }
            r
        }
        "V_UNCOMPRESSED" => {
            let mut r = Resolved::new(RawVideo);
            if uncompressed_fourcc.len() == 4 {
                let f =
                    [uncompressed_fourcc[0], uncompressed_fourcc[1], uncompressed_fourcc[2], uncompressed_fourcc[3]];
                r.codec_tag = u32::from_le_bytes(f);
                r.pix_fmt = raw_fourcc_to_pix(&f);
            }
            r
        }
        "V_MS/VFW/FOURCC" => {
            if p.len() < 40 {
                return Resolved::new(Unknown);
            }
            let fcc = [p[16], p[17], p[18], p[19]];
            let mut r = Resolved::new(codec_from_fourcc(&fcc));
            r.codec_tag = u32::from_le_bytes(fcc);
            r.extradata = p[40..].to_vec();
            r.width = le32(p, 4) as usize;
            r.height = (le32(p, 8) as i32).unsigned_abs() as usize;
            r.bits = le16(p, 14);
            r.ts_is_dts = true;
            if r.codec == RawVideo {
                r.pix_fmt = match r.bits {
                    24 => Some(PixelFormat::Bgr24),
                    32 => Some(PixelFormat::Bgra),
                    8 => Some(PixelFormat::Pal8),
                    _ => None,
                };
            }
            r
        }
        "V_QUICKTIME" => {
            // CodecPrivate is a QuickTime sample description: size, fourcc, ...
            let mut r = Resolved::new(Unknown);
            if p.len() >= 8 {
                let fcc = [p[4], p[5], p[6], p[7]];
                r.codec = codec_from_fourcc(&fcc);
                r.codec_tag = u32::from_le_bytes(fcc);
            }
            r
        }
        // ---------------------------------------------------------------- audio
        "A_AAC" => {
            if p.is_empty() {
                Resolved { extradata: synth_asc(codec_id, hint), ..Resolved::new(Aac) }
            } else {
                Resolved::with_private(Aac, p)
            }
        }
        s if s.starts_with("A_AAC/") => {
            let asc = if p.len() >= 2 { p.to_vec() } else { synth_asc(codec_id, hint) };
            Resolved { extradata: asc, ..Resolved::new(Aac) }
        }
        "A_MPEG/L3" => Resolved::new(Mp3),
        "A_MPEG/L2" => Resolved::new(Mp2),
        "A_MPEG/L1" => Resolved::new(Mp1),
        "A_AC3" | "A_AC3/BSID9" | "A_AC3/BSID10" => Resolved::new(Ac3),
        "A_EAC3" => Resolved::new(Eac3),
        "A_DTS" | "A_DTS/EXPRESS" | "A_DTS/LOSSLESS" => Resolved::new(Dts),
        "A_TRUEHD" => Resolved::new(TrueHd),
        "A_VORBIS" => Resolved::with_private(Vorbis, p),
        "A_OPUS" => Resolved::with_private(Opus, p),
        "A_FLAC" => Resolved { extradata: flac_streaminfo(p), ..Resolved::new(Flac) },
        "A_ALAC" => {
            let mut r = Resolved::new(Alac);
            if p.len() >= 36 && &p[4..8] == b"alac" {
                r.extradata = p.to_vec();
            } else if !p.is_empty() {
                r.extradata = Vec::with_capacity(12 + p.len());
                r.extradata.extend_from_slice(&(12 + p.len() as u32).to_be_bytes());
                r.extradata.extend_from_slice(b"alac");
                r.extradata.extend_from_slice(&[0; 4]);
                r.extradata.extend_from_slice(p);
            }
            r
        }
        "A_PCM/INT/LIT" => {
            let (c, f) = pcm_le(hint.bits);
            Resolved { sample_fmt: f, ..Resolved::new(c) }
        }
        "A_PCM/INT/BIG" => {
            let (c, f) = match hint.bits {
                8 => (PcmS8, Some(SampleFormat::U8)),
                16 => (PcmS16be, Some(SampleFormat::S16)),
                24 => (PcmS24be, Some(SampleFormat::S32)),
                32 => (PcmS32be, Some(SampleFormat::S32)),
                _ => (Unknown, None),
            };
            Resolved { sample_fmt: f, ..Resolved::new(c) }
        }
        "A_PCM/FLOAT/IEEE" => match hint.bits {
            64 => Resolved { sample_fmt: Some(SampleFormat::F64), ..Resolved::new(PcmF64le) },
            _ => Resolved { sample_fmt: Some(SampleFormat::F32), ..Resolved::new(PcmF32le) },
        },
        "A_MS/ACM" => {
            if p.len() < 16 {
                return Resolved::new(Unknown);
            }
            let mut tag = le16(p, 0) as u16;
            let bits = le16(p, 14);
            let mut extra: &[u8] = if p.len() >= 18 {
                let cb = le16(p, 16) as usize;
                &p[18..(18 + cb).min(p.len())]
            } else {
                &[]
            };
            if tag == 0xfffe && extra.len() >= 22 {
                // WAVEFORMATEXTENSIBLE: the sub format GUID starts with the real tag
                tag = le16(extra, 6) as u16;
                extra = &extra[22..];
            }
            let (codec, fmt) = match tag {
                1 => pcm_le(bits),
                3 if bits == 64 => (PcmF64le, Some(SampleFormat::F64)),
                3 => (PcmF32le, Some(SampleFormat::F32)),
                t => (WAV_TAGS.iter().find(|&&(w, _)| w == t).map_or(Unknown, |&(_, c)| c), None),
            };
            let mut r = Resolved::new(codec);
            r.sample_fmt = fmt;
            r.codec_tag = tag as u32;
            r.channels = le16(p, 2) as u16;
            r.sample_rate = le32(p, 4);
            r.bit_rate = le32(p, 8) as u64 * 8;
            r.block_align = le16(p, 12);
            r.bits = bits;
            r.extradata = extra.to_vec();
            r
        }
        // (its header is made up from the track, see `tta_header`)
        "A_TTA1" => Resolved::new(Tta),
        "A_WAVPACK4" => {
            let version = if p.len() >= 2 { le16(p, 0) as u16 } else { 0x403 };
            Resolved { form: PayloadForm::WavPack { version }, extradata: p.to_vec(), ..Resolved::new(WavPack) }
        }
        // ---------------------------------------------------------------- subtitles
        "S_TEXT/UTF8" => Resolved::new(Subrip),
        "S_TEXT/ASCII" => Resolved::new(Text),
        "S_TEXT/ASS" | "S_TEXT/SSA" | "S_ASS" | "S_SSA" => Resolved::with_private(Ass, p),
        // RFC 9559 form: the block is the cue payload (settings live in BlockAdditions).
        "S_TEXT/WEBVTT" => Resolved::new(WebVtt),
        // WebM form: `identifier \n settings \n payload`.
        "D_WEBVTT/SUBTITLES" | "D_WEBVTT/CAPTIONS" | "D_WEBVTT/DESCRIPTIONS" | "D_WEBVTT/METADATA" => {
            Resolved { form: PayloadForm::WebVtt, ..Resolved::new(WebVtt) }
        }
        "S_VOBSUB" => Resolved::with_private(DvdSubtitle, p),
        "S_HDMV/PGS" => Resolved::new(HdmvPgs),
        "S_DVBSUB" => Resolved::with_private(DvbSubtitle, p),
        _ => Resolved::new(Unknown),
    }
}

fn raw_fourcc_to_pix(f: &[u8; 4]) -> Option<PixelFormat> {
    Some(match f {
        b"I420" | b"IYUV" => PixelFormat::Yuv420p,
        b"Y42B" => PixelFormat::Yuv422p,
        b"444P" => PixelFormat::Yuv444p,
        b"YUY2" | b"YUYV" => PixelFormat::Yuyv422,
        b"UYVY" => PixelFormat::Uyvy422,
        b"NV12" => PixelFormat::Nv12,
        b"NV21" => PixelFormat::Nv21,
        b"Y800" | b"GREY" => PixelFormat::Gray8,
        b"RGBA" => PixelFormat::Rgba,
        _ => return None,
    })
}

fn raw_pix_to_fourcc(p: PixelFormat) -> Option<[u8; 4]> {
    Some(*match p {
        PixelFormat::Yuv420p => b"I420",
        PixelFormat::Yuv422p => b"Y42B",
        // No 444P: ffmpeg refuses yuv444p (and rgb24, gbrp, ...) as V_UNCOMPRESSED.
        PixelFormat::Yuyv422 => b"YUY2",
        PixelFormat::Uyvy422 => b"UYVY",
        PixelFormat::Nv12 => b"NV12",
        PixelFormat::Nv21 => b"NV21",
        PixelFormat::Gray8 => b"Y800",
        PixelFormat::Rgba => b"RGBA",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------
// Muxing direction
// ---------------------------------------------------------------------------------

/// How the muxer must rewrite packet payloads of a track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuxConv {
    None,
    /// Annex B → 4 byte length-prefixed NAL units.
    AnnexB,
    /// Drop temporal delimiter OBUs.
    Av1,
    ProRes,
    WavPack,
    WebVtt,
}

/// The Matroska description of an output track.
#[derive(Clone, Debug)]
pub struct MuxCodec {
    pub codec_id: &'static str,
    pub private: Vec<u8>,
    pub conv: MuxConv,
    /// `CodecPrivate` must still be derived from the first packets.
    pub needs_inband: bool,
    pub uncompressed_fourcc: Option<[u8; 4]>,
    pub bit_depth: u32,
}

impl MuxCodec {
    /// Placeholder for an attachment stream (which is not a track).
    pub fn attachment() -> MuxCodec {
        MuxCodec {
            codec_id: "",
            private: Vec::new(),
            conv: MuxConv::None,
            needs_inband: false,
            uncompressed_fourcc: None,
            bit_depth: 0,
        }
    }
}

fn bitmapinfoheader(par: &CodecParameters, fcc: [u8; 4]) -> Vec<u8> {
    let mut o = Vec::with_capacity(40 + par.extradata.len());
    o.extend_from_slice(&(40 + par.extradata.len() as u32).to_le_bytes());
    o.extend_from_slice(&(par.width as u32).to_le_bytes());
    o.extend_from_slice(&(par.height as u32).to_le_bytes());
    o.extend_from_slice(&1u16.to_le_bytes());
    let bits: u16 = if par.bits_per_sample > 0 { par.bits_per_sample as u16 } else { 24 };
    o.extend_from_slice(&bits.to_le_bytes());
    o.extend_from_slice(&fcc);
    let image_size = par.width.saturating_mul(par.height).saturating_mul(3);
    o.extend_from_slice(&(image_size.min(u32::MAX as usize) as u32).to_le_bytes());
    o.extend_from_slice(&[0; 16]);
    o.extend_from_slice(&par.extradata);
    o
}

fn waveformatex(par: &CodecParameters, tag: u16) -> Vec<u8> {
    let mut o = Vec::with_capacity(18 + par.extradata.len());
    o.extend_from_slice(&tag.to_le_bytes());
    o.extend_from_slice(&par.channels.to_le_bytes());
    o.extend_from_slice(&par.sample_rate.to_le_bytes());
    let bits = if par.bits_per_sample > 0 { par.bits_per_sample } else { par.codec_id.pcm_bits().unwrap_or(0) };
    let block_align =
        if par.block_align > 0 { par.block_align } else { (par.channels as u32 * bits.div_ceil(8)).max(1) };
    let byte_rate = if par.bit_rate > 0 { (par.bit_rate / 8) as u32 } else { par.sample_rate * block_align };
    o.extend_from_slice(&byte_rate.to_le_bytes());
    o.extend_from_slice(&(block_align as u16).to_le_bytes());
    o.extend_from_slice(&(bits as u16).to_le_bytes());
    o.extend_from_slice(&(par.extradata.len().min(0xffff) as u16).to_le_bytes());
    o.extend_from_slice(&par.extradata);
    o
}

/// Convert "three length-prefixed headers" style Xiph extradata (16-bit BE lengths)
/// into the Matroska Xiph-laced layout. Returns the input unchanged if it already is.
fn xiph_private(extra: &[u8]) -> Vec<u8> {
    if extra.first() == Some(&2) || extra.len() < 6 {
        return extra.to_vec();
    }
    let mut parts = Vec::new();
    let mut i = 0;
    while i + 2 <= extra.len() && parts.len() < 3 {
        let len = u16::from_be_bytes([extra[i], extra[i + 1]]) as usize;
        i += 2;
        if i + len > extra.len() {
            return extra.to_vec();
        }
        parts.push(&extra[i..i + len]);
        i += len;
    }
    if parts.len() != 3 || i != extra.len() {
        return extra.to_vec();
    }
    let mut o = vec![2u8];
    for p in &parts[..2] {
        let mut l = p.len();
        while l >= 255 {
            o.push(255);
            l -= 255;
        }
        o.push(l as u8);
    }
    for p in parts {
        o.extend_from_slice(p);
    }
    o
}

fn opus_head(par: &CodecParameters) -> Vec<u8> {
    let mut o = Vec::with_capacity(19);
    o.extend_from_slice(b"OpusHead");
    o.push(1);
    o.push(par.channels.clamp(1, 2) as u8);
    o.extend_from_slice(&(par.initial_padding.min(0xffff) as u16).to_le_bytes());
    o.extend_from_slice(&(if par.sample_rate > 0 { par.sample_rate } else { 48000 }).to_le_bytes());
    o.extend_from_slice(&[0, 0, 0]);
    o
}

/// Describe `par` as a Matroska track. `webm` restricts the codec set.
pub fn describe(par: &CodecParameters, webm: bool) -> Result<MuxCodec> {
    use CodecId::*;
    let id = par.codec_id;
    if webm && !matches!(id, Vp8 | Vp9 | Av1 | Vorbis | Opus | WebVtt) {
        return Err(Error::unsupported(format!(
            "codec '{id}' is not allowed in WebM (only vp8, vp9, av1, vorbis, opus and webvtt are)"
        )));
    }
    let x = &par.extradata;
    let mut m = MuxCodec {
        codec_id: "",
        private: Vec::new(),
        conv: MuxConv::None,
        needs_inband: false,
        uncompressed_fourcc: None,
        bit_depth: 0,
    };
    let simple = |m: &mut MuxCodec, s: &'static str| m.codec_id = s;
    match id {
        H264 => {
            m.codec_id = "V_MPEG4/ISO/AVC";
            if h26x::is_mp4_extradata(x) {
                m.private = x.clone();
            } else {
                m.conv = MuxConv::AnnexB;
                match avcc_from_annexb(x) {
                    Some(c) => m.private = c,
                    None => m.needs_inband = true,
                }
            }
        }
        Hevc => {
            m.codec_id = "V_MPEGH/ISO/HEVC";
            if h26x::is_mp4_extradata(x) && x.len() >= 23 {
                m.private = x.clone();
            } else {
                m.conv = MuxConv::AnnexB;
                match hvcc_from_annexb(x) {
                    Some(c) => m.private = c,
                    None => m.needs_inband = true,
                }
            }
        }
        Vvc => {
            if x.is_empty() || h26x::is_annexb(x) {
                return Err(Error::unsupported("matroska: VVC needs a vvcC configuration record in extradata"));
            }
            m.codec_id = "V_MPEGI/ISO/VVC";
            m.private = x.clone();
        }
        Av1 => {
            m.codec_id = "V_AV1";
            m.conv = MuxConv::Av1;
            if x.first().is_some_and(|b| b & 0x80 != 0) && x.len() >= 4 {
                m.private = x.clone();
            } else {
                match av1c_from_obus(x) {
                    Some(c) => m.private = c,
                    None => m.needs_inband = true,
                }
            }
        }
        Vp8 => simple(&mut m, "V_VP8"),
        Vp9 => simple(&mut m, "V_VP9"),
        Mpeg4 => {
            m.codec_id = "V_MPEG4/ISO/ASP";
            m.private = x.clone();
        }
        Mpeg2Video => {
            m.codec_id = "V_MPEG2";
            m.private = x.clone();
        }
        Mpeg1Video => {
            m.codec_id = "V_MPEG1";
            m.private = x.clone();
        }
        Theora => {
            m.codec_id = "V_THEORA";
            m.private = xiph_private(x);
        }
        Mjpeg => simple(&mut m, "V_MJPEG"),
        Ffv1 => {
            m.codec_id = "V_FFV1";
            m.private = x.clone();
        }
        ProRes => {
            m.codec_id = "V_PRORES";
            m.conv = MuxConv::ProRes;
            let tag = if par.codec_tag != 0 { par.codec_tag.to_le_bytes() } else { *b"apch" };
            m.private = tag.to_vec();
        }
        RawVideo => {
            let fcc = par.pix_fmt.and_then(raw_pix_to_fourcc).ok_or_else(|| {
                Error::unsupported(
                    "matroska: rawvideo is only supported for yuv420p, yuv422p, yuyv422, uyvy422, nv12, nv21, gray and rgba",
                )
            })?;
            m.codec_id = "V_UNCOMPRESSED";
            m.uncompressed_fourcc = Some(fcc);
        }
        Aac => {
            m.codec_id = "A_AAC";
            m.private = if x.len() >= 2 {
                x.clone()
            } else {
                h26x::aac_make_asc(2, par.sample_rate, par.channels.min(7) as u8)
            };
        }
        Mp3 => simple(&mut m, "A_MPEG/L3"),
        Mp2 => simple(&mut m, "A_MPEG/L2"),
        Mp1 => simple(&mut m, "A_MPEG/L1"),
        Ac3 => simple(&mut m, "A_AC3"),
        Eac3 => simple(&mut m, "A_EAC3"),
        Dts => simple(&mut m, "A_DTS"),
        TrueHd => simple(&mut m, "A_TRUEHD"),
        Vorbis => {
            if x.is_empty() {
                return Err(Error::arg("matroska: vorbis needs its three headers in extradata"));
            }
            m.codec_id = "A_VORBIS";
            m.private = xiph_private(x);
        }
        Opus => {
            m.codec_id = "A_OPUS";
            m.private = if x.len() >= 19 && x.starts_with(b"OpusHead") { x.clone() } else { opus_head(par) };
        }
        Flac => {
            m.codec_id = "A_FLAC";
            if x.starts_with(b"fLaC") {
                m.private = x.clone();
            } else if x.len() == 34 {
                m.private = b"fLaC\x80\x00\x00\x22".to_vec();
                m.private.extend_from_slice(x);
            } else {
                return Err(Error::arg("matroska: flac needs the 34 byte STREAMINFO in extradata"));
            }
        }
        Alac => {
            m.codec_id = "A_ALAC";
            m.private = if x.len() >= 36 && &x[4..8] == b"alac" { x[12..].to_vec() } else { x.clone() };
        }
        Tta => {
            m.codec_id = "A_TTA1";
            m.bit_depth = if x.len() >= 10 { u16::from_le_bytes([x[8], x[9]]) as u32 } else { 16 };
        }
        WavPack => {
            m.codec_id = "A_WAVPACK4";
            m.conv = MuxConv::WavPack;
            m.private = if x.len() >= 2 { x[..2].to_vec() } else { vec![0x03, 0x04] };
        }
        PcmU8 | PcmS16le | PcmS24le | PcmS32le => {
            m.codec_id = "A_PCM/INT/LIT";
            m.bit_depth = id.pcm_bits().unwrap_or(0);
        }
        PcmS16be | PcmS24be | PcmS32be => {
            m.codec_id = "A_PCM/INT/BIG";
            m.bit_depth = id.pcm_bits().unwrap_or(0);
        }
        PcmF32le | PcmF64le => {
            m.codec_id = "A_PCM/FLOAT/IEEE";
            m.bit_depth = id.pcm_bits().unwrap_or(0);
        }
        Subrip | Text => simple(&mut m, "S_TEXT/UTF8"),
        Ass => {
            m.codec_id = "S_TEXT/ASS";
            m.private = x.clone();
        }
        WebVtt => {
            // The WebM form is the one players and ffmpeg understand, also inside Matroska.
            m.codec_id = "D_WEBVTT/SUBTITLES";
            m.conv = MuxConv::WebVtt;
        }
        DvdSubtitle => {
            m.codec_id = "S_VOBSUB";
            m.private = x.clone();
        }
        HdmvPgs => simple(&mut m, "S_HDMV/PGS"),
        DvbSubtitle => {
            m.codec_id = "S_DVBSUB";
            m.private = x.clone();
        }
        _ => match par.media_type {
            MediaType::Video => {
                let fcc = if par.codec_tag != 0 && codec_from_fourcc(&par.codec_tag.to_le_bytes()) == id {
                    Some(par.codec_tag.to_le_bytes())
                } else {
                    fourcc_for_codec(id)
                };
                let fcc = fcc.ok_or_else(|| Error::unsupported(format!("Video codec {id} is not supported.")))?;
                m.codec_id = "V_MS/VFW/FOURCC";
                m.private = bitmapinfoheader(par, fcc);
            }
            MediaType::Audio => {
                let tag = WAV_TAGS
                    .iter()
                    .find(|&&(_, c)| c == id)
                    .map(|&(t, _)| t)
                    .ok_or_else(|| Error::unsupported(format!("Audio codec {id} is not supported.")))?;
                m.codec_id = "A_MS/ACM";
                m.private = waveformatex(par, tag);
                m.bit_depth = par.bits_per_sample;
            }
            MediaType::Subtitle => {
                // (ffmpeg adds its own number of the codec)
                let number = if id == CodecId::MovText { " (94213)" } else { "" };
                return Err(Error::unsupported(format!("Subtitle codec {id}{number} is not supported.")));
            }
            _ => return Err(Error::unsupported(format!("Codec {id} is not supported."))),
        },
    }
    Ok(m)
}

// ---------------------------------------------------------------------------------
// H.264: avcC from Annex B parameter sets
// ---------------------------------------------------------------------------------

/// Build an `AVCDecoderConfigurationRecord` from the SPS / PPS NAL units found in
/// Annex B data, including the chroma format / bit depth trailer that the high
/// profiles require (ISO/IEC 14496-15 5.3.3.1.2).
pub fn avcc_from_annexb(data: &[u8]) -> Option<Vec<u8>> {
    let cfg = h26x::AvcConfig::from_annexb(data)?;
    let mut out = cfg.to_avcc();
    if matches!(cfg.profile, 100 | 110 | 122 | 144 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        let sps = cfg.sps.first()?;
        let rbsp = h26x::unescape_rbsp(sps.get(4..)?);
        let mut r = BitReader::new(&rbsp);
        let ext = (|| -> Result<(u32, u32, u32)> {
            r.read_ue()?; // seq_parameter_set_id
            let chroma = r.read_ue()?;
            if chroma == 3 {
                r.read_bit()?;
            }
            Ok((chroma, r.read_ue()?, r.read_ue()?))
        })();
        if let Ok((chroma, luma, chroma_depth)) = ext {
            if chroma <= 3 && luma <= 7 && chroma_depth <= 7 {
                out.extend_from_slice(&[0xfc | chroma as u8, 0xf8 | luma as u8, 0xf8 | chroma_depth as u8, 0]);
            }
        }
    }
    Some(out)
}

/// ISO 639-2 (bibliographic) code for the primary language subtag of a BCP 47 tag.
pub fn iso639_2_for_bcp47(tag: &str) -> Option<&'static str> {
    const MAP: &[(&str, &str)] = &[
        ("aa", "aar"),
        ("ab", "abk"),
        ("af", "afr"),
        ("ak", "aka"),
        ("sq", "alb"),
        ("am", "amh"),
        ("ar", "ara"),
        ("hy", "arm"),
        ("as", "asm"),
        ("az", "aze"),
        ("eu", "baq"),
        ("be", "bel"),
        ("bn", "ben"),
        ("bs", "bos"),
        ("br", "bre"),
        ("bg", "bul"),
        ("my", "bur"),
        ("ca", "cat"),
        ("zh", "chi"),
        ("hr", "hrv"),
        ("cs", "cze"),
        ("da", "dan"),
        ("nl", "dut"),
        ("en", "eng"),
        ("eo", "epo"),
        ("et", "est"),
        ("fi", "fin"),
        ("fr", "fre"),
        ("gl", "glg"),
        ("ka", "geo"),
        ("de", "ger"),
        ("el", "gre"),
        ("gu", "guj"),
        ("he", "heb"),
        ("hi", "hin"),
        ("hu", "hun"),
        ("is", "ice"),
        ("id", "ind"),
        ("ga", "gle"),
        ("it", "ita"),
        ("ja", "jpn"),
        ("kn", "kan"),
        ("kk", "kaz"),
        ("km", "khm"),
        ("ko", "kor"),
        ("ku", "kur"),
        ("lo", "lao"),
        ("la", "lat"),
        ("lv", "lav"),
        ("lt", "lit"),
        ("mk", "mac"),
        ("ms", "may"),
        ("ml", "mal"),
        ("mt", "mlt"),
        ("mr", "mar"),
        ("mn", "mon"),
        ("ne", "nep"),
        ("no", "nor"),
        ("nb", "nob"),
        ("nn", "nno"),
        ("fa", "per"),
        ("pl", "pol"),
        ("pt", "por"),
        ("pa", "pan"),
        ("ro", "rum"),
        ("ru", "rus"),
        ("sr", "srp"),
        ("sk", "slo"),
        ("sl", "slv"),
        ("es", "spa"),
        ("sw", "swa"),
        ("sv", "swe"),
        ("ta", "tam"),
        ("te", "tel"),
        ("th", "tha"),
        ("tl", "tgl"),
        ("tr", "tur"),
        ("uk", "ukr"),
        ("ur", "urd"),
        ("uz", "uzb"),
        ("vi", "vie"),
        ("cy", "wel"),
        ("yi", "yid"),
        ("zu", "zul"),
    ];
    let primary = tag.split(['-', '_']).next()?.to_ascii_lowercase();
    MAP.iter().find(|&&(a, _)| a == primary).map(|&(_, b)| b)
}

// ---------------------------------------------------------------------------------
// HEVC: hvcC from Annex B parameter sets
// ---------------------------------------------------------------------------------

/// Build an `HEVCDecoderConfigurationRecord` from the VPS / SPS / PPS NAL units found
/// in Annex B data. `None` when no usable SPS + PPS are present.
pub fn hvcc_from_annexb(data: &[u8]) -> Option<Vec<u8>> {
    let mut vps: Vec<&[u8]> = Vec::new();
    let mut sps: Vec<&[u8]> = Vec::new();
    let mut pps: Vec<&[u8]> = Vec::new();
    for nal in h26x::annexb_nals(data) {
        if nal.len() < 3 || nal.len() > 0xffff {
            continue;
        }
        let list = match (nal[0] >> 1) & 0x3f {
            32 => &mut vps,
            33 => &mut sps,
            34 => &mut pps,
            _ => continue,
        };
        if !list.contains(&nal) && list.len() < 64 {
            list.push(nal);
        }
    }
    let first_sps = *sps.first()?;
    if pps.is_empty() {
        return None;
    }
    let rbsp = h26x::unescape_rbsp(first_sps);
    if rbsp.len() < 16 {
        return None;
    }
    let max_sub_layers_minus1 = (rbsp[2] >> 1) & 7;
    let temporal_nested = rbsp[2] & 1;
    let ptl = &rbsp[3..15];
    // continue with a bit reader to reach chroma format and bit depths
    let mut r = BitReader::new(&rbsp[15..]);
    let (chroma, bdl, bdc) = (|| -> Result<(u32, u32, u32)> {
        let n = max_sub_layers_minus1 as usize;
        let mut profile_present = [false; 8];
        let mut level_present = [false; 8];
        for i in 0..n {
            profile_present[i] = r.read_bit()?;
            level_present[i] = r.read_bit()?;
        }
        if n > 0 {
            for _ in n..8 {
                r.read(2)?;
            }
        }
        for i in 0..n {
            if profile_present[i] {
                r.read_u64(44)?;
                r.read_u64(44)?;
            }
            if level_present[i] {
                r.read(8)?;
            }
        }
        r.read_ue()?; // sps_seq_parameter_set_id
        let chroma = r.read_ue()?;
        if chroma == 3 {
            r.read_bit()?;
        }
        r.read_ue()?; // width
        r.read_ue()?; // height
        if r.read_bit()? {
            for _ in 0..4 {
                r.read_ue()?;
            }
        }
        let bdl = r.read_ue()?;
        let bdc = r.read_ue()?;
        Ok((chroma, bdl, bdc))
    })()
    .ok()?;
    if chroma > 3 || bdl > 8 || bdc > 8 {
        return None;
    }
    let mut o = Vec::with_capacity(64 + data.len().min(4096));
    o.push(1);
    o.extend_from_slice(ptl); // profile space/tier/idc, compat flags, constraint flags, level
    o.extend_from_slice(&[0xf0, 0x00]); // min_spatial_segmentation_idc
    o.push(0xfc); // parallelismType
    o.push(0xfc | chroma as u8);
    o.push(0xf8 | bdl as u8);
    o.push(0xf8 | bdc as u8);
    o.extend_from_slice(&[0, 0]); // avgFrameRate
    o.push(((max_sub_layers_minus1 + 1) << 3) | (temporal_nested << 2) | 3);
    let arrays: [(u8, &Vec<&[u8]>); 3] = [(32, &vps), (33, &sps), (34, &pps)];
    o.push(arrays.iter().filter(|(_, l)| !l.is_empty()).count() as u8);
    for (ty, list) in arrays {
        if list.is_empty() {
            continue;
        }
        o.push(0x80 | ty);
        o.extend_from_slice(&(list.len() as u16).to_be_bytes());
        for n in list {
            o.extend_from_slice(&(n.len() as u16).to_be_bytes());
            o.extend_from_slice(n);
        }
    }
    Some(o)
}

// ---------------------------------------------------------------------------------
// AV1
// ---------------------------------------------------------------------------------

fn leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut v = 0u64;
    for (i, &b) in data.iter().enumerate().take(8) {
        v |= ((b & 0x7f) as u64) << (7 * i);
        if b & 0x80 == 0 {
            return Some((v as usize, i + 1));
        }
    }
    None
}

/// One OBU of a low-overhead AV1 stream: `(type, whole obu bytes, payload)`.
struct Obu<'a> {
    ty: u8,
    all: &'a [u8],
    payload: &'a [u8],
}

fn next_obu(data: &[u8]) -> Option<Obu<'_>> {
    let h = *data.first()?;
    if h & 0x80 != 0 {
        return None;
    }
    let ty = (h >> 3) & 0xf;
    let ext = (h >> 2) & 1 != 0;
    let has_size = (h >> 1) & 1 != 0;
    let mut pos = 1 + ext as usize;
    if data.len() < pos {
        return None;
    }
    let size = if has_size {
        let (s, l) = leb128(&data[pos..])?;
        pos += l;
        s
    } else {
        data.len() - pos
    };
    let end = pos.checked_add(size)?;
    if end > data.len() {
        return None;
    }
    Some(Obu { ty, all: &data[..end], payload: &data[pos..end] })
}

/// Remove temporal delimiter OBUs (Matroska blocks must not contain them).
/// Returns `None` when nothing has to change.
pub fn av1_strip_temporal_delimiters(data: &[u8]) -> Option<Vec<u8>> {
    let mut rest = data;
    let mut found = false;
    while let Some(o) = next_obu(rest) {
        if o.ty == 2 {
            found = true;
            break;
        }
        rest = &rest[o.all.len()..];
    }
    if !found {
        return None;
    }
    let mut out = Vec::with_capacity(data.len());
    let mut rest = data;
    while !rest.is_empty() {
        match next_obu(rest) {
            Some(o) => {
                if o.ty != 2 {
                    out.extend_from_slice(o.all);
                }
                rest = &rest[o.all.len()..];
            }
            None => {
                out.extend_from_slice(rest);
                break;
            }
        }
    }
    Some(out)
}

/// Build an `av1C` record from the sequence header OBU found in `data`.
pub fn av1c_from_obus(data: &[u8]) -> Option<Vec<u8>> {
    let mut rest = data;
    while let Some(o) = next_obu(rest) {
        if o.ty == 1 {
            let cfg = av1_parse_seq(o.payload).ok()?;
            let mut out = vec![0x81, cfg[0], cfg[1], 0];
            out.extend_from_slice(o.all);
            return Some(out);
        }
        rest = &rest[o.all.len()..];
    }
    None
}

/// Returns the av1C bytes 1 and 2 for a sequence header payload.
fn av1_parse_seq(p: &[u8]) -> Result<[u8; 2]> {
    let mut r = BitReader::new(p);
    let profile = r.read(3)?;
    r.read_bit()?; // still_picture
    let reduced = r.read_bit()?;
    let mut tier = 0;
    let level = if reduced {
        r.read(5)?
    } else {
        let mut decoder_model = false;
        let mut delay_len = 0;
        if r.read_bit()? {
            r.read(32)?;
            r.read(32)?;
            if r.read_bit()? {
                // uvlc
                let mut zeros = 0;
                while !r.read_bit()? {
                    zeros += 1;
                    if zeros > 32 {
                        return Err(Error::invalid("av1: bad uvlc"));
                    }
                }
                if (1..32).contains(&zeros) {
                    r.read(zeros)?;
                }
            }
            decoder_model = r.read_bit()?;
            if decoder_model {
                delay_len = r.read(5)? + 1;
                r.read(32)?;
                r.read(5)?;
                r.read(5)?;
            }
        }
        let display_delay = r.read_bit()?;
        let ops = r.read(5)? + 1;
        let mut l0 = 0;
        for i in 0..ops {
            r.read(12)?;
            let l = r.read(5)?;
            let t = if l > 7 { r.read(1)? } else { 0 };
            if decoder_model && r.read_bit()? {
                r.read_u64(delay_len)?;
                r.read_u64(delay_len)?;
                r.read_bit()?;
            }
            if display_delay && r.read_bit()? {
                r.read(4)?;
            }
            if i == 0 {
                l0 = l;
                tier = t;
            }
        }
        l0
    };
    let wb = r.read(4)? + 1;
    let hb = r.read(4)? + 1;
    r.read(wb)?;
    r.read(hb)?;
    if !reduced && r.read_bit()? {
        r.read(7)?;
    }
    r.read(3)?; // 128x128 superblock, filter intra, intra edge filter
    if !reduced {
        r.read(4)?; // interintra, masked, warped, dual filter
        let order_hint = r.read_bit()?;
        if order_hint {
            r.read(2)?;
        }
        let force_sct = if r.read_bit()? { 2 } else { r.read(1)? };
        if force_sct > 0 && !r.read_bit()? {
            r.read(1)?;
        }
        if order_hint {
            r.read(3)?;
        }
    }
    r.read(3)?; // superres, cdef, restoration
    let high_bitdepth = r.read(1)?;
    let twelve_bit = if profile == 2 && high_bitdepth == 1 { r.read(1)? } else { 0 };
    let mono = if profile == 1 { 0 } else { r.read(1)? };
    let (mut cp, mut tc, mut mc) = (2, 2, 2);
    if r.read_bit()? {
        cp = r.read(8)?;
        tc = r.read(8)?;
        mc = r.read(8)?;
    }
    let (subx, suby, mut csp) = (1, 1, 0);
    let (subx, suby) = if mono == 1 {
        r.read(1)?;
        (subx, suby)
    } else if cp == 1 && tc == 13 && mc == 0 {
        (0, 0)
    } else {
        r.read(1)?; // color_range
        let (sx, sy) = match profile {
            0 => (1, 1),
            1 => (0, 0),
            _ => {
                if twelve_bit == 1 {
                    let sx = r.read(1)?;
                    let sy = if sx == 1 { r.read(1)? } else { 0 };
                    (sx, sy)
                } else {
                    (1, 0)
                }
            }
        };
        if sx == 1 && sy == 1 {
            csp = r.read(2)?;
        }
        (sx, sy)
    };
    Ok([
        ((profile << 5) | level) as u8,
        ((tier << 7) | (high_bitdepth << 6) | (twelve_bit << 5) | (mono << 4) | (subx << 3) | (suby << 2) | csp) as u8,
    ])
}

// ---------------------------------------------------------------------------------
// WavPack / ProRes / WebVTT block forms
// ---------------------------------------------------------------------------------

/// Matroska WavPack block → complete WavPack block(s) with 32 byte headers.
pub fn wavpack_from_matroska(data: &[u8], version: u16) -> Result<Vec<u8>> {
    if data.len() < 12 {
        return Err(Error::invalid("matroska: short WavPack block"));
    }
    let samples = &data[0..4];
    let mut src = &data[4..];
    let mut out = Vec::with_capacity(data.len() + 32);
    let mut multiblock = None;
    while src.len() >= 8 {
        let flags = le32(src, 0);
        let crc = &src[4..8];
        let multi = *multiblock.get_or_insert(flags & 0x1800 != 0x1800);
        let (body, rest) = if multi {
            if src.len() < 12 {
                return Err(Error::invalid("matroska: truncated WavPack block"));
            }
            let sz = le32(src, 8) as usize;
            if sz > src.len() - 12 {
                return Err(Error::invalid("matroska: WavPack block size exceeds frame"));
            }
            (&src[12..12 + sz], &src[12 + sz..])
        } else {
            (&src[8..], &src[src.len()..])
        };
        out.extend_from_slice(b"wvpk");
        out.extend_from_slice(&(body.len() as u32 + 24).to_le_bytes());
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&[0, 0]); // track_no, index_no
        out.extend_from_slice(&[0; 8]); // total samples (not stored by Matroska), block index
        out.extend_from_slice(samples);
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(crc);
        out.extend_from_slice(body);
        src = rest;
    }
    Ok(out)
}

/// Complete WavPack block(s) → Matroska form.
pub fn wavpack_to_matroska(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    let mut src = data;
    let mut multiblock = None;
    while !src.is_empty() {
        if src.len() < 32 || &src[..4] != b"wvpk" {
            return Err(Error::invalid("matroska: WavPack packet does not start with a 'wvpk' block"));
        }
        let size = le32(src, 4) as usize;
        if size < 24 || size - 24 > src.len() - 32 {
            return Err(Error::invalid("matroska: bad WavPack block size"));
        }
        let flags = le32(src, 24);
        if multiblock.is_none() {
            out.extend_from_slice(&src[20..24]); // block samples
        }
        let multi = *multiblock.get_or_insert(flags & 0x1800 != 0x1800);
        out.extend_from_slice(&src[24..32]); // flags + crc
        let body = &src[32..32 + size - 24];
        if multi {
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        }
        out.extend_from_slice(body);
        src = &src[32 + size - 24..];
    }
    Ok(out)
}

/// Does this packet start with the ProRes frame atom header (`size`, `icpf`)?
pub fn prores_has_atom(data: &[u8]) -> bool {
    data.len() >= 8 && &data[4..8] == b"icpf"
}

/// Split a Matroska WebVTT block into `(identifier, settings, payload offset)`.
pub fn webvtt_payload_offset(data: &[u8]) -> usize {
    let mut pos = 0;
    for _ in 0..2 {
        match data[pos..].iter().position(|&b| b == b'\n') {
            Some(i) => pos += i + 1,
            None => return 0,
        }
    }
    pos
}

// ---------------------------------------------------------------------------------
// Frame duration sniffing (for laced audio without DefaultDuration)
// ---------------------------------------------------------------------------------

/// Core (non-SBR) sample rate signalled by an AudioSpecificConfig.
pub fn aac_core_rate(asc: &[u8]) -> Option<u32> {
    let mut r = BitReader::new(asc);
    if r.read(5).ok()? == 31 {
        r.read(6).ok()?;
    }
    let idx = r.read(4).ok()? as usize;
    if idx == 15 {
        return r.read(24).ok().filter(|&v| v > 0);
    }
    h26x::AAC_SAMPLE_RATES.get(idx).copied()
}

/// Duration of one audio packet in nanoseconds, derived from the bitstream when the
/// container does not say. 0 = unknown. `data` is the packet in FFFmpeg form.
pub fn audio_packet_ns(
    codec: CodecId,
    data: &[u8],
    sample_rate: u32,
    channels: u16,
    bits: u32,
    extradata: &[u8],
) -> u64 {
    let ns =
        |samples: u64, rate: u32| if rate > 0 { (samples * 1_000_000_000 + rate as u64 / 2) / rate as u64 } else { 0 };
    match codec {
        CodecId::Mp3 | CodecId::Mp2 | CodecId::Mp1 => {
            if data.len() < 4 || data[0] != 0xff || data[1] & 0xe0 != 0xe0 {
                return 0;
            }
            let ver = (data[1] >> 3) & 3; // 3 = MPEG1, 2 = MPEG2, 0 = MPEG2.5
            let layer = (data[1] >> 1) & 3; // 3 = I, 2 = II, 1 = III
            let sr_idx = (data[2] >> 2) & 3;
            if ver == 1 || layer == 0 || sr_idx == 3 {
                return 0;
            }
            let base = [44100u32, 48000, 32000][sr_idx as usize];
            let rate = match ver {
                3 => base,
                2 => base / 2,
                _ => base / 4,
            };
            let samples = match layer {
                3 => 384,
                2 => 1152,
                _ => {
                    if ver == 3 {
                        1152
                    } else {
                        576
                    }
                }
            };
            ns(samples, rate)
        }
        CodecId::Ac3 => ns(1536, sample_rate),
        CodecId::AdpcmG722 => ns(2 * data.len() as u64, sample_rate),
        CodecId::Eac3 => {
            if data.len() < 5 || data[0] != 0x0b || data[1] != 0x77 {
                return 0;
            }
            let fscod = data[4] >> 6;
            let blocks = if fscod == 3 { 6 } else { [1u64, 2, 3, 6][((data[4] >> 4) & 3) as usize] };
            ns(256 * blocks, sample_rate)
        }
        CodecId::Opus => {
            let Some(&toc) = data.first() else { return 0 };
            let cfg = toc >> 3;
            // frame size in units of 2.5 ms
            let size: u64 = match cfg {
                0..=11 => [4, 8, 16, 24][(cfg & 3) as usize],
                12..=15 => [4, 8][(cfg & 1) as usize],
                _ => [1, 2, 4, 8][(cfg & 3) as usize],
            };
            let frames: u64 = match toc & 3 {
                0 => 1,
                1 | 2 => 2,
                _ => data.get(1).map_or(0, |b| (b & 0x3f) as u64),
            };
            size * frames * 2_500_000
        }
        CodecId::Aac => {
            // frameLengthFlag of GASpecificConfig (plain AAC-LC only)
            let asc = extradata;
            let mut samples = 1024;
            if asc.len() >= 2 {
                let ot = asc[0] >> 3;
                let idx = ((asc[0] & 7) << 1) | (asc[1] >> 7);
                if ot == 2 && idx != 15 && asc[1] & 0x04 != 0 {
                    samples = 960;
                }
            }
            ns(samples, aac_core_rate(asc).unwrap_or(sample_rate))
        }
        CodecId::WavPack => {
            if data.len() < 32 || &data[..4] != b"wvpk" {
                return 0;
            }
            ns(le32(data, 20) as u64, sample_rate)
        }
        CodecId::Alac => {
            // frameLength of the magic cookie; the final packet may be shorter
            if extradata.len() < 36 {
                return 0;
            }
            let n = u32::from_be_bytes([extradata[12], extradata[13], extradata[14], extradata[15]]);
            if n == 0 || n > 1 << 20 {
                return 0;
            }
            ns(n as u64, sample_rate)
        }
        CodecId::Flac => {
            if data.len() < 6 || data[0] != 0xff || data[1] & 0xfc != 0xf8 {
                return 0;
            }
            let code = data[2] >> 4;
            let samples: u64 = match code {
                1 => 192,
                2..=5 => 576 << (code - 2),
                8..=15 => 256 << (code - 8),
                6 | 7 => {
                    // skip the UTF-8 style coded frame / sample number
                    let skip = match data[4].leading_ones() {
                        0 => 1,
                        n @ 2..=7 => n as usize,
                        _ => return 0,
                    };
                    let p = 4 + skip;
                    if code == 6 {
                        match data.get(p) {
                            Some(&b) => b as u64 + 1,
                            None => return 0,
                        }
                    } else {
                        match (data.get(p), data.get(p + 1)) {
                            (Some(&a), Some(&b)) => (((a as u64) << 8) | b as u64) + 1,
                            _ => return 0,
                        }
                    }
                }
                _ => return 0,
            };
            ns(samples, sample_rate)
        }
        c if c.is_pcm() => {
            let frame = channels as u64 * (bits.max(c.pcm_bits().unwrap_or(8)) as u64).div_ceil(8);
            (data.len() as u64).checked_div(frame).map_or(0, |samples| ns(samples, sample_rate))
        }
        _ => 0,
    }
}

// ---------------------------------------------------------------------------------
// Dates
// ---------------------------------------------------------------------------------

/// Nanoseconds between the Unix epoch and the Matroska epoch (2001-01-01T00:00:00Z).
const MKV_EPOCH_UNIX_SECS: i64 = 978_307_200;

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, d)
}

/// Matroska `DateUTC` (ns since 2001-01-01) → `YYYY-MM-DDTHH:MM:SS.ffffffZ`.
pub fn date_utc_to_string(ns: i64) -> String {
    let us = ns.div_euclid(1000) as i128 + MKV_EPOCH_UNIX_SECS as i128 * 1_000_000;
    let secs = us.div_euclid(1_000_000) as i64;
    let frac = us.rem_euclid(1_000_000) as i64;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{frac:06}Z", sod / 3600, sod / 60 % 60, sod % 60)
}

/// Parse `YYYY-MM-DD[T ]HH:MM:SS[.frac][Z]` (UTC) into a Matroska `DateUTC` value.
pub fn parse_date_utc(s: &str) -> Option<i64> {
    let s = s.trim().trim_end_matches(['Z', 'z']);
    let (date, time) = match s.split_once(['T', 't', ' ']) {
        Some((d, t)) => (d, t),
        None => (s, "00:00:00"),
    };
    let mut dp = date.splitn(3, '-');
    let y: i64 = dp.next()?.parse().ok()?;
    let mo: i64 = dp.next()?.parse().ok()?;
    let d: i64 = dp.next()?.parse().ok()?;
    let mut tp = time.splitn(3, ':');
    let h: i64 = tp.next()?.parse().ok()?;
    let mi: i64 = tp.next()?.parse().ok()?;
    let sec: f64 = tp.next().unwrap_or("0").parse().ok()?;
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || !(0..24).contains(&h) || !(0..60).contains(&mi) {
        return None;
    }
    if !(0.0..61.0).contains(&sec) || !(1..=9999).contains(&y) {
        return None;
    }
    let secs = days_from_civil(y, mo, d) * 86_400 + h * 3600 + mi * 60 - MKV_EPOCH_UNIX_SECS;
    Some(secs.checked_mul(1_000_000_000)? + (sec * 1e9).round() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(date_utc_to_string(0), "2001-01-01T00:00:00.000000Z");
        let ns = parse_date_utc("2024-02-29T12:34:56.500000Z").unwrap();
        assert_eq!(date_utc_to_string(ns), "2024-02-29T12:34:56.500000Z");
        let ns = parse_date_utc("1999-12-31 23:59:59").unwrap();
        assert!(ns < 0);
        assert_eq!(date_utc_to_string(ns), "1999-12-31T23:59:59.000000Z");
        assert!(parse_date_utc("garbage").is_none());
    }

    #[test]
    fn flac_private() {
        let mut p = b"fLaC\x80\x00\x00\x22".to_vec();
        p.extend((0..34).map(|i| i as u8));
        assert_eq!(flac_streaminfo(&p), (0..34).map(|i| i as u8).collect::<Vec<_>>());
        assert!(flac_streaminfo(b"fLaC\x80\xff\xff\xff").is_empty());
        let mut par = CodecParameters::new(CodecId::Flac);
        par.extradata = (0..34).collect();
        let m = describe(&par, false).unwrap();
        assert_eq!(m.private, p);
        assert!(describe(&par, true).is_err());
    }

    #[test]
    fn legacy_aac() {
        let hint = AudioHint { sample_rate: 24000, out_sample_rate: 48000, channels: 2, bits: 0 };
        let r = resolve("A_AAC/MPEG4/LC/SBR", &[], &hint, &[]);
        assert_eq!(r.codec, CodecId::Aac);
        assert_eq!(r.extradata, vec![0x13, 0x10, 0x56, 0xe5, 0x98]);
        let r =
            resolve("A_AAC/MPEG2/MAIN", &[], &AudioHint { sample_rate: 44100, channels: 2, ..Default::default() }, &[]);
        assert_eq!(r.extradata, vec![0x0a, 0x10]);
    }

    #[test]
    fn wavpack_roundtrip() {
        let mut blk = Vec::new();
        for (flags, body) in [(0x0800u32, &b"abcdef"[..]), (0x1000u32, &b"0123456789"[..])] {
            blk.extend_from_slice(b"wvpk");
            blk.extend_from_slice(&(body.len() as u32 + 24).to_le_bytes());
            blk.extend_from_slice(&0x410u16.to_le_bytes());
            blk.extend_from_slice(&[0, 0]);
            blk.extend_from_slice(&[0; 8]);
            blk.extend_from_slice(&4410u32.to_le_bytes());
            blk.extend_from_slice(&flags.to_le_bytes());
            blk.extend_from_slice(&0xdeadbeefu32.to_le_bytes());
            blk.extend_from_slice(body);
        }
        let m = wavpack_to_matroska(&blk).unwrap();
        assert_eq!(wavpack_from_matroska(&m, 0x410).unwrap(), blk);
        // single block
        let single = &blk[..38];
        let mut s = single.to_vec();
        s[24..28].copy_from_slice(&0x1800u32.to_le_bytes());
        let m = wavpack_to_matroska(&s).unwrap();
        assert_eq!(m.len(), 4 + 8 + 6);
        assert_eq!(wavpack_from_matroska(&m, 0x410).unwrap(), s);
        assert!(wavpack_from_matroska(&[1, 2, 3], 0x410).is_err());
        assert!(wavpack_to_matroska(b"wvpk\xff\xff\xff\xff").is_err());
    }

    #[test]
    fn durations() {
        // MPEG1 layer 3, 44.1 kHz
        assert_eq!(audio_packet_ns(CodecId::Mp3, &[0xff, 0xfb, 0x90, 0x00], 44100, 2, 0, &[]), 26_122_449);
        // Opus: config 31 (CELT FB 20 ms), one frame
        assert_eq!(audio_packet_ns(CodecId::Opus, &[0xf8], 48000, 2, 0, &[]), 20_000_000);
        assert_eq!(audio_packet_ns(CodecId::PcmS16le, &[0; 4800 * 4], 48000, 2, 16, &[]), 100_000_000);
        assert_eq!(audio_packet_ns(CodecId::Aac, &[0; 4], 48000, 2, 0, &[0x11, 0x90]), 21_333_333);
        // HE-AAC with explicit signalling: core rate 24 kHz, output 48 kHz
        assert_eq!(audio_packet_ns(CodecId::Aac, &[0; 4], 48000, 2, 0, &[0x2b, 0x11, 0x88]), 42_666_667);
        assert_eq!(audio_packet_ns(CodecId::Vorbis, &[0; 4], 48000, 2, 0, &[]), 0);
    }

    #[test]
    fn xiph_conversion() {
        let mut e = Vec::new();
        for part in [&[1u8; 30][..], &[3u8; 300][..], &[5u8; 10][..]] {
            e.extend_from_slice(&(part.len() as u16).to_be_bytes());
            e.extend_from_slice(part);
        }
        let p = xiph_private(&e);
        assert_eq!(&p[..4], &[2, 30, 255, 45]);
        assert_eq!(p.len(), 4 + 340);
        assert_eq!(xiph_private(&p), p);
    }

    #[test]
    fn webvtt_split() {
        assert_eq!(webvtt_payload_offset(b"id\nline:0\nHello\nWorld"), 10);
        assert_eq!(webvtt_payload_offset(b"\n\nHello"), 2);
        assert_eq!(webvtt_payload_offset(b"Hello"), 0);
    }
}
