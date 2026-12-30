//! RIFF/WAVE (`wav`, including RIFX, RF64 and BW64) and Sony Wave64 (`w64`).
use crate::adpcm;
use crate::common::{audio_stream, default_channel_mask, pcm_params, single_audio, text, Chunker};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData,
    Rational, Result, SampleFormat, Stream,
};

const TAG_PCM: u16 = 0x0001;
const TAG_MS_ADPCM: u16 = 0x0002;
const TAG_FLOAT: u16 = 0x0003;
const TAG_ALAW: u16 = 0x0006;
const TAG_MULAW: u16 = 0x0007;
const TAG_IMA_ADPCM: u16 = 0x0011;
const TAG_G722: u16 = 0x028F;
const TAG_MP2: u16 = 0x0050;
const TAG_MP3: u16 = 0x0055;
const TAG_AC3: u16 = 0x2000;
const TAG_EXTENSIBLE: u16 = 0xFFFE;

/// Tail of the `KSDATAFORMAT_SUBTYPE_*` GUIDs (after the 16-bit format tag and two zero bytes).
const GUID_TAIL: [u8; 12] = [0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71];

/// RIFF INFO chunk ids and the metadata keys they map to (first match wins when writing).
const INFO_TAGS: &[(&[u8; 4], &str)] = &[
    // In the order ffmpeg writes them (by chunk id).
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
    (b"ITRK", "track"),
    (b"ISBJ", "subject"),
    (b"ISFT", "encoder"),
    (b"ISMP", "timecode"),
    (b"ISRC", "source"),
    (b"ITCH", "encoded_by"),
];

// ---------------------------------------------------------------------------------
// WAVEFORMATEX
// ---------------------------------------------------------------------------------

/// A parsed `fmt ` chunk.
#[derive(Clone, Debug, Default)]
pub(crate) struct WaveFormat {
    pub tag: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub avg_bytes: u32,
    pub block_align: u16,
    pub bits: u16,
    /// Speaker mask of WAVE_FORMAT_EXTENSIBLE (0 when absent).
    pub channel_mask: u32,
    pub extra: Vec<u8>,
}

pub(crate) fn parse_fmt(d: &[u8], be: bool) -> Result<WaveFormat> {
    if d.len() < 14 {
        return Err(Error::invalid("wav: fmt chunk is too short"));
    }
    let r16 = |at: usize| {
        let b = [d[at], d[at + 1]];
        if be {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        }
    };
    let r32 = |at: usize| {
        let b = [d[at], d[at + 1], d[at + 2], d[at + 3]];
        if be {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        }
    };
    let mut f = WaveFormat {
        tag: r16(0),
        channels: r16(2),
        sample_rate: r32(4),
        avg_bytes: r32(8),
        block_align: r16(12),
        bits: if d.len() >= 16 { r16(14) } else { 8 },
        channel_mask: 0,
        extra: Vec::new(),
    };
    if d.len() >= 18 {
        let cb = r16(16) as usize;
        let rest = &d[18..];
        let mut extra = &rest[..cb.min(rest.len())];
        if f.tag == TAG_EXTENSIBLE && extra.len() >= 22 {
            // valid bits (2), channel mask (4), then the sub-format GUID, which starts
            // with the classic format tag.
            f.tag = u16::from_le_bytes([extra[6], extra[7]]);
            f.channel_mask = u32::from_le_bytes([extra[2], extra[3], extra[4], extra[5]]);
            extra = &extra[22..];
        }
        f.extra = extra.to_vec();
    }
    Ok(f)
}

pub(crate) fn fmt_to_params(f: &WaveFormat, be: bool) -> Result<CodecParameters> {
    if f.channels == 0 {
        return Err(Error::invalid("wav: zero channels"));
    }
    if f.sample_rate == 0 {
        return Err(Error::invalid("wav: zero sample rate"));
    }
    let ch = f.channels;
    let sr = f.sample_rate;
    let pcm = |le: CodecId, b: CodecId| pcm_params(if be { b } else { le }, sr, ch);
    let mut p = match f.tag {
        TAG_PCM => {
            let mut p = match f.bits.div_ceil(8) {
                1 => pcm_params(CodecId::PcmU8, sr, ch)?,
                2 => pcm(CodecId::PcmS16le, CodecId::PcmS16be)?,
                3 => pcm(CodecId::PcmS24le, CodecId::PcmS24be)?,
                4 => pcm(CodecId::PcmS32le, CodecId::PcmS32be)?,
                _ => return Err(Error::unsupported(format!("wav: {}-bit PCM", f.bits))),
            };
            p.bits_per_sample = f.bits as u32;
            p
        }
        TAG_FLOAT => match f.bits {
            32 => pcm(CodecId::PcmF32le, CodecId::PcmF32be)?,
            64 => pcm(CodecId::PcmF64le, CodecId::PcmF64be)?,
            _ => return Err(Error::unsupported(format!("wav: {}-bit float PCM", f.bits))),
        },
        TAG_ALAW => pcm_params(CodecId::PcmAlaw, sr, ch)?,
        TAG_MULAW => pcm_params(CodecId::PcmMulaw, sr, ch)?,
        TAG_G722 => crate::g722::params(sr),
        TAG_MS_ADPCM | TAG_IMA_ADPCM => {
            let id = if f.tag == TAG_MS_ADPCM { CodecId::AdpcmMs } else { CodecId::AdpcmImaWav };
            if f.bits != 4 && f.bits != 0 {
                return Err(Error::unsupported(format!("wav: {id} with {} bits per sample", f.bits)));
            }
            let spb = adpcm::block_samples(id, f.block_align as usize, ch as usize);
            if spb < 2 {
                return Err(Error::invalid(format!("wav: {id} block size {} is too small", f.block_align)));
            }
            let mut p = CodecParameters::audio(id, sr, ch, SampleFormat::S16);
            p.bits_per_sample = 4;
            p.block_align = f.block_align as u32;
            p.frame_size = spb as u32;
            p.bit_rate = sr as u64 * f.block_align as u64 * 8 / spb as u64;
            p.extradata = f.extra.clone();
            p
        }
        tag => {
            let id = match tag {
                TAG_MP2 => CodecId::Mp2,
                TAG_MP3 => CodecId::Mp3,
                0x00FF | 0x1600 | 0x1602 | 0x706D | 0x4143 | 0xA106 => CodecId::Aac,
                0x2000 => CodecId::Ac3,
                0x2001 => CodecId::Dts,
                0xF1AC => CodecId::Flac,
                0x0160 => CodecId::Wmav1,
                0x0161 => CodecId::Wmav2,
                0x0045 => CodecId::AdpcmG726,
                0xA109 => CodecId::Speex,
                _ => return Err(Error::unsupported(format!("wav: format tag 0x{tag:04x}"))),
            };
            let mut p = CodecParameters::new(id);
            p.sample_rate = sr;
            p.channels = ch;
            p.bits_per_sample = f.bits as u32;
            p.block_align = f.block_align as u32;
            p.bit_rate = f.avg_bytes as u64 * 8;
            if !matches!(id, CodecId::Mp2 | CodecId::Mp3 | CodecId::Ac3) {
                p.extradata = f.extra.clone();
            }
            p
        }
    };
    p.codec_tag = f.tag as u32;
    if f.channel_mask.count_ones() == ch as u32 {
        p.channel_mask = f.channel_mask as u64;
    }
    Ok(p)
}

/// What the muxers need to know about the stream they are writing.
struct MuxFormat {
    fmt: Vec<u8>,
    tag: u16,
    block_align: u64,
    block_samples: u64,
}

fn build_fmt(p: &CodecParameters) -> Result<MuxFormat> {
    use CodecId::*;
    let ch = p.channels as u32;
    let sr = p.sample_rate;
    let (tag, bits): (u16, u16) = match p.codec_id {
        PcmU8 => (TAG_PCM, 8),
        PcmS16le => (TAG_PCM, 16),
        PcmS24le => (TAG_PCM, 24),
        PcmS32le => (TAG_PCM, 32),
        PcmF32le => (TAG_FLOAT, 32),
        PcmF64le => (TAG_FLOAT, 64),
        PcmAlaw => (TAG_ALAW, 8),
        PcmMulaw => (TAG_MULAW, 8),
        AdpcmImaWav => (TAG_IMA_ADPCM, 4),
        AdpcmMs => (TAG_MS_ADPCM, 4),
        AdpcmG722 => (TAG_G722, 4),
        Mp3 => (TAG_MP3, 0),
        // copies only: the packets go in as they are
        Aac => (0x00FF, 32),
        Flac => (0xF1AC, if p.bits_per_sample > 0 { p.bits_per_sample as u16 } else { 16 }),
        Mp2 => (TAG_MP2, 0),
        Ac3 => (TAG_AC3, 16),
        id => return Err(Error::unsupported(format!("wav muxer: codec '{id}' is not supported"))),
    };
    let mut extra = Vec::new();
    let mut block_samples = 1u64;
    let (block_align, avg_bytes): (u32, u64) = match p.codec_id {
        AdpcmImaWav | AdpcmMs => {
            let ba = if p.block_align != 0 { p.block_align } else { adpcm::DEFAULT_BLOCK };
            let spb = adpcm::block_samples(p.codec_id, ba as usize, ch as usize) as u64;
            if spb < 2 || ba > 65535 {
                return Err(Error::arg(format!("wav muxer: invalid {} block size {ba}", p.codec_id)));
            }
            block_samples = spb;
            if p.codec_id == AdpcmMs {
                extra = if p.extradata.len() == 32 { p.extradata.clone() } else { adpcm::ms_extradata(spb as u32) };
            } else {
                extra.extend_from_slice(&(spb.min(65535) as u16).to_le_bytes());
            }
            (ba, sr as u64 * ba as u64 / spb)
        }
        // (ffmpeg writes a byte per sample as the rate, too)
        AdpcmG722 => {
            block_samples = 2;
            (1, sr as u64)
        }
        Mp3 => {
            let ba: u32 = if sr <= 28000 { 576 } else { 1152 };
            // MPEGLAYER3WAVEFORMAT: wID, fdwFlags, nBlockSize, nFramesPerBlock, nCodecDelay
            extra.extend_from_slice(&1u16.to_le_bytes());
            extra.extend_from_slice(&2u32.to_le_bytes());
            extra.extend_from_slice(&(ba as u16).to_le_bytes());
            extra.extend_from_slice(&1u16.to_le_bytes());
            extra.extend_from_slice(&1393u16.to_le_bytes());
            block_samples = 0;
            (ba, p.bit_rate / 8)
        }
        Aac | Flac => {
            extra = p.extradata.clone();
            block_samples = 0;
            let ba = match p.codec_id {
                Aac => 768 * ch,
                _ => ch * bits as u32 / 8,
            };
            (ba, p.bit_rate / 8)
        }
        Mp2 => {
            // MPEG1WAVEFORMAT: layer, bit rate, mode, mode extension, emphasis, flags, pts
            extra.extend_from_slice(&2u16.to_le_bytes());
            extra.extend_from_slice(&(p.bit_rate as u32).to_le_bytes());
            extra.extend_from_slice(&(if ch == 1 { 8u16 } else { 1 }).to_le_bytes());
            extra.extend_from_slice(&0u16.to_le_bytes());
            extra.extend_from_slice(&1u16.to_le_bytes());
            extra.extend_from_slice(&16u16.to_le_bytes());
            extra.extend_from_slice(&0u64.to_le_bytes());
            block_samples = 0;
            ((144 * p.bit_rate).div_ceil(sr.max(1) as u64) as u32, p.bit_rate / 8)
        }
        Ac3 => {
            block_samples = 0;
            (3840, p.bit_rate / 8)
        }
        _ => {
            let ba = ch * bits as u32 / 8;
            (ba, sr as u64 * ba as u64)
        }
    };
    if block_align > 65535 || ch > 65535 {
        return Err(Error::arg("wav muxer: too many channels"));
    }
    // WAVE_FORMAT_EXTENSIBLE exactly where ffmpeg uses it: more than two channels, a
    // layout that is not plain mono / stereo, more than 48 kHz, or integer PCM deeper
    // than 16 bits (float and the companded formats keep their plain tag otherwise).
    let waveformatex = matches!(tag, TAG_PCM | TAG_FLOAT | TAG_ALAW | TAG_MULAW | TAG_AC3);
    let mask = if p.channel_mask != 0 && p.channel_mask.count_ones() == ch && p.channel_mask <= u32::MAX as u64 {
        p.channel_mask as u32
    } else {
        default_channel_mask(ch as u16)
    };
    let odd_layout = match ch {
        1 => mask != 0x4,
        2 => mask != 0x3,
        _ => false,
    };
    let extensible = waveformatex && (ch > 2 || odd_layout || sr > 48000 || (tag == TAG_PCM && bits > 16));
    let mut f = Vec::with_capacity(40);
    f.extend_from_slice(&(if extensible { TAG_EXTENSIBLE } else { tag }).to_le_bytes());
    f.extend_from_slice(&(ch as u16).to_le_bytes());
    f.extend_from_slice(&sr.to_le_bytes());
    f.extend_from_slice(&(avg_bytes.min(u32::MAX as u64) as u32).to_le_bytes());
    f.extend_from_slice(&(block_align as u16).to_le_bytes());
    f.extend_from_slice(&bits.to_le_bytes());
    if extensible {
        f.extend_from_slice(&22u16.to_le_bytes());
        f.extend_from_slice(&bits.to_le_bytes());
        f.extend_from_slice(&mask.to_le_bytes());
        f.extend_from_slice(&tag.to_le_bytes());
        f.extend_from_slice(&[0, 0]);
        f.extend_from_slice(&GUID_TAIL);
    } else if tag != TAG_PCM {
        f.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        f.extend_from_slice(&extra);
        if f.len() % 2 == 1 {
            f.push(0);
        }
    }
    Ok(MuxFormat { fmt: f, tag, block_align: block_align as u64, block_samples })
}

// ---------------------------------------------------------------------------------
// Framing of MPEG audio and AC-3 inside WAV
// ---------------------------------------------------------------------------------

/// Parse the header of an AC-3 or MPEG audio frame: `(frame bytes, samples per frame)`.
fn frame_header(ac3: bool, h: &[u8]) -> Option<(usize, u32)> {
    if ac3 {
        ac3_frame(h)
    } else {
        mpeg_frame(h)
    }
}

fn ac3_frame(h: &[u8]) -> Option<(usize, u32)> {
    if h.len() < 5 || h[0] != 0x0B || h[1] != 0x77 {
        return None;
    }
    const KBPS: [usize; 19] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
    let code = (h[4] & 63) as usize;
    let kbps = *KBPS.get(code >> 1)?;
    let words = match h[4] >> 6 {
        0 => 2 * kbps,
        1 => kbps * 320 / 147 + (code & 1),
        2 => 3 * kbps,
        _ => return None,
    };
    Some((2 * words, 1536))
}

fn mpeg_frame(h: &[u8]) -> Option<(usize, u32)> {
    if h.len() < 4 || h[0] != 0xFF || h[1] & 0xE0 != 0xE0 {
        return None;
    }
    let ver = (h[1] >> 3) & 3; // 0 = 2.5, 2 = 2, 3 = 1
    let layer = 4 - ((h[1] >> 1) & 3); // 1..=3
    let br_idx = (h[2] >> 4) as usize;
    let sr_idx = ((h[2] >> 2) & 3) as usize;
    if ver == 1 || layer == 4 || br_idx == 0 || br_idx == 15 || sr_idx == 3 {
        return None;
    }
    const V1: [[u32; 14]; 3] = [
        [32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
        [32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
        [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    ];
    const V2: [[u32; 14]; 2] = [
        [32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
        [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ];
    let v1 = ver == 3;
    let kbps = if v1 { V1[layer as usize - 1][br_idx - 1] } else { V2[if layer == 1 { 0 } else { 1 }][br_idx - 1] };
    let sr = [44100u32, 48000, 32000][sr_idx]
        >> (if v1 {
            0
        } else if ver == 2 {
            1
        } else {
            2
        });
    let pad = ((h[2] >> 1) & 1) as u32;
    let (len, samples) = match layer {
        1 => ((12 * kbps * 1000 / sr + pad) * 4, 384),
        2 => (144 * kbps * 1000 / sr + pad, 1152),
        _ if v1 => (144 * kbps * 1000 / sr + pad, 1152),
        _ => (72 * kbps * 1000 / sr + pad, 576),
    };
    Some((len as usize, samples))
}

// ---------------------------------------------------------------------------------
// demuxer
// ---------------------------------------------------------------------------------

enum Mode {
    /// PCM frames / ADPCM blocks.
    Blocks,
    /// One frame of MPEG audio or AC-3 per packet; the value is the running sample count.
    Frames(i64),
    /// Opaque compressed bytes.
    Raw,
}

pub struct WavDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    ck: Chunker,
    mode: Mode,
}

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() < 12 || &b[8..12] != b"WAVE" {
        return 0;
    }
    match &b[..4] {
        b"RIFF" => 99,
        b"RIFX" | b"RF64" | b"BW64" => 100,
        _ => 0,
    }
}

fn parse_info(d: &[u8], be: bool, meta: &mut Metadata) {
    let mut at = 0;
    while at + 8 <= d.len() {
        let id = [d[at], d[at + 1], d[at + 2], d[at + 3]];
        let sz = [d[at + 4], d[at + 5], d[at + 6], d[at + 7]];
        let size = if be { u32::from_be_bytes(sz) } else { u32::from_le_bytes(sz) } as usize;
        at += 8;
        let end = at.saturating_add(size).min(d.len());
        let value = text(&d[at..end]);
        if !value.is_empty() {
            let key = match INFO_TAGS.iter().find(|(t, _)| **t == id) {
                Some((_, k)) => (*k).to_string(),
                None => String::from_utf8_lossy(&id).trim().to_string(),
            };
            if !key.is_empty() && meta.get_ci(&key).is_none() {
                meta.set(key, value);
            }
        }
        at = end + (size & 1);
    }
}

/// The broadcast extension chunk: fixed text fields, the time the recording began in samples
/// since midnight, a 64 byte UMID, 190 reserved bytes and free text about the coding history.
const BEXT_TEXT: [(&str, usize); 5] =
    [("comment", 256), ("encoded_by", 32), ("originator_reference", 32), ("date", 10), ("creation_time", 8)];
const BEXT_FIXED: usize = 602;

fn parse_bext(d: &[u8], be: bool, meta: &mut Metadata) {
    if d.len() < BEXT_FIXED {
        return;
    }
    let mut set = |key: &str, value: String| {
        if !value.is_empty() && meta.get_ci(key).is_none() {
            meta.set(key.to_string(), value);
        }
    };
    let mut at = 0;
    for (key, n) in BEXT_TEXT {
        set(key, text(&d[at..at + n]));
        at += n;
    }
    let word = |at: usize| {
        let b = [d[at], d[at + 1], d[at + 2], d[at + 3]];
        u64::from(if be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    };
    set("time_reference", (word(at) | word(at + 4) << 32).to_string());
    let version = if be { d[at + 9] } else { d[at + 8] };
    let umid = &d[at + 10..at + 74];
    if version >= 1 && umid.iter().any(|b| *b != 0) {
        // the basic form has 32 bytes, the extended one 64
        let n = if umid[32..].iter().all(|b| *b == 0) { 32 } else { 64 };
        let hex: String = umid[..n].iter().map(|b| format!("{b:02X}")).collect();
        set("umid", format!("0x{hex}"));
    }
    set("coding_history", text(&d[BEXT_FIXED..]));
}

fn build_bext(meta: &Metadata) -> Vec<u8> {
    let mut v = Vec::with_capacity(BEXT_FIXED);
    let keys = ["description", "originator", "originator_reference", "origination_date", "origination_time"];
    for (key, (_, n)) in keys.iter().zip(BEXT_TEXT) {
        let s = meta.get_ci(key).unwrap_or_default().as_bytes();
        let end = v.len() + n;
        v.extend_from_slice(&s[..s.len().min(n)]);
        v.resize(end, 0);
    }
    let time: u64 = meta.get_ci("time_reference").and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    v.extend_from_slice(&time.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    if let Some(hex) = meta.get_ci("umid").and_then(|s| s.strip_prefix("0x")).filter(|h| matches!(h.len(), 64 | 128)) {
        let digit = |b: u8| (b as char).to_digit(16);
        let bytes: Option<Vec<u8>> =
            hex.as_bytes().chunks(2).map(|c| Some((digit(c[0])? << 4 | digit(c[1])?) as u8)).collect();
        v.extend_from_slice(&bytes.unwrap_or_default());
    }
    v.resize(BEXT_FIXED, 0);
    if let Some(s) = meta.get_ci("coding_history") {
        v.extend_from_slice(s.as_bytes());
        v.push(0);
    }
    v
}

/// Build the demuxer once the format and the payload location are known.
fn finish_open(
    mut input: Input,
    fmt: &WaveFormat,
    be: bool,
    data_start: u64,
    mut data_end: Option<u64>,
    fact: u64,
    metadata: Metadata,
) -> Result<Box<dyn Demuxer>> {
    let params = fmt_to_params(fmt, be)?;
    // Clamp to the real file size; an unknown ("streaming") size means "to the end".
    match (data_end, input.size()) {
        (Some(e), Some(size)) if e > size => data_end = Some(size.max(data_start)),
        (None, Some(size)) => data_end = Some(size.max(data_start)),
        _ => {}
    }
    input.seek(data_start)?;
    let sr = params.sample_rate as u64;
    let mode = match params.codec_id {
        id if id.is_pcm() || matches!(id, CodecId::AdpcmImaWav | CodecId::AdpcmMs | CodecId::AdpcmG722) => Mode::Blocks,
        CodecId::Mp2 | CodecId::Mp3 | CodecId::Ac3 => Mode::Frames(0),
        _ => Mode::Raw,
    };
    let mut ck = Chunker::new(input, data_start, data_end, &params);
    ck.keep_tail = true;
    let total = match mode {
        Mode::Blocks => {
            let t = ck.total_samples();
            match t {
                // `fact` trims the padding of the last ADPCM block.
                Some(n) if ck.block_samples > 1 && fact > 0 && fact < n => Some(fact),
                // a cut file: ffmpeg rounds its size to whole sample frames
                Some(_) if ck.block_samples == 1 => {
                    let bytes = data_end.unwrap_or(data_start) - data_start;
                    Some((bytes + ck.block as u64 / 2) / ck.block as u64)
                }
                Some(n) => Some(n),
                None if fact > 0 && fact != 0xFFFF_FFFF => Some(fact),
                None => None,
            }
        }
        _ => {
            // Compressed payload: byte granular, packets of whole blocks: the largest power of
            // two of them that lasts a tenth of a second at most (without a rate about 4 KiB).
            let ba = ck.block;
            ck.block = 1;
            ck.packet_blocks = match params.bit_rate / 80 / ba as u64 {
                _ if params.bit_rate == 0 || ba == 1 => (4096 / ba).max(1) * ba,
                most => ba << most.clamp(1, 1 << 16).ilog2(),
            };
            if fact > 0 && fact != 0xFFFF_FFFF {
                Some(fact)
            } else {
                match (data_end, params.bit_rate) {
                    (Some(e), br) if br > 0 => Some(((e - data_start) as u128 * 8 * sr as u128 / br as u128) as u64),
                    _ => None,
                }
            }
        }
    };
    let stream = audio_stream(params, total);
    Ok(Box::new(WavDemuxer { streams: vec![stream], metadata, ck, mode }))
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let magic = input.read_tag()?;
    let be = &magic == b"RIFX";
    if !matches!(&magic, b"RIFF" | b"RIFX" | b"RF64" | b"BW64") {
        return Err(Error::invalid("wav: missing RIFF header"));
    }
    input.skip(4)?;
    if &input.read_tag()? != b"WAVE" {
        return Err(Error::invalid("wav: not a WAVE file"));
    }
    let r32 = |i: &mut Input| if be { i.read_u32be() } else { i.read_u32le() };

    let mut fmt: Option<WaveFormat> = None;
    let mut ds64_data: Option<u64> = None;
    let mut ds64_samples = 0u64;
    let mut fact = 0u64;
    let mut data: Option<(u64, Option<u64>)> = None;
    let mut metadata = Metadata::new();

    loop {
        let (id, size) = match (input.read_tag(), r32(&mut input)) {
            (Ok(id), Ok(size)) => (id, size as u64),
            _ => break,
        };
        let body = input.tell();
        let step: Result<()> = (|| {
            match &id {
                b"ds64" if size >= 24 => {
                    input.skip(8)?;
                    ds64_data = Some(input.read_u64le()?);
                    ds64_samples = input.read_u64le()?;
                }
                b"fmt " if fmt.is_none() => {
                    if size > 1 << 20 {
                        return Err(Error::invalid("wav: fmt chunk is too large"));
                    }
                    fmt = Some(parse_fmt(&input.read_vec(size as usize)?, be)?);
                }
                b"fact" if size >= 4 => fact = r32(&mut input)? as u64,
                b"bext" if (BEXT_FIXED as u64..=1 << 24).contains(&size) => {
                    parse_bext(&input.read_vec(size as usize)?, be, &mut metadata);
                }
                b"LIST" if (4..=1 << 24).contains(&size) => {
                    if &input.read_tag()? == b"INFO" {
                        let d = input.read_vec(size as usize - 4)?;
                        parse_info(&d, be, &mut metadata);
                    }
                }
                _ => {}
            }
            Ok(())
        })();
        if &id == b"data" && data.is_none() {
            let len = match size {
                0xFFFF_FFFF => ds64_data.filter(|&n| n != 0 && n != u64::MAX),
                0 => None,
                n => Some(n),
            };
            data = Some((body, len.map(|n| body.saturating_add(n))));
            // Look for chunks behind the audio (metadata, or a late fmt) when that is cheap.
            let after = len.map(|n| body.saturating_add(n).saturating_add(n & 1));
            match (after, input.size()) {
                (Some(a), Some(total)) if input.is_seekable() && a.saturating_add(8) <= total => {
                    if input.seek(a).is_err() {
                        break;
                    }
                    continue;
                }
                _ => break,
            }
        }
        if let Err(e) = step {
            if data.is_some() {
                break; // damaged trailing chunks do not matter
            }
            return Err(match e {
                Error::Eof => Error::invalid("wav: truncated header"),
                e => e,
            });
        }
        // Move to the next chunk (chunks are word aligned).
        let next = body.saturating_add(size).saturating_add(size & 1);
        if next < input.tell() || input.seek(next).is_err() {
            break;
        }
    }

    let fmt = fmt.ok_or_else(|| Error::invalid("wav: no fmt chunk"))?;
    let (start, end) = data.ok_or_else(|| Error::invalid("wav: no data chunk"))?;
    if fact == 0xFFFF_FFFF || (fact == 0 && ds64_samples != 0) {
        fact = if ds64_samples == u64::MAX { 0 } else { ds64_samples };
    }
    finish_open(input, &fmt, be, start, end, fact, metadata)
}

impl WavDemuxer {
    fn read_frame(&mut self, mut samples: i64) -> Result<Packet> {
        let ac3 = self.streams[0].params.codec_id == CodecId::Ac3;
        let ck = &mut self.ck;
        let mut skipped = 0u32;
        loop {
            let left = ck.end.map_or(u64::MAX, |e| e.saturating_sub(ck.pos));
            if left < 5 {
                return Err(Error::Eof);
            }
            let head = ck.input.peek(5)?;
            if head.len() < 5 {
                return Err(Error::Eof);
            }
            if let Some((len, n)) = frame_header(ac3, head) {
                let pos = ck.pos;
                let data = ck.read_bytes(len)?;
                ck.pos += data.len() as u64;
                let mut pkt = Packet::new(0, data);
                pkt.pts = Some(samples);
                pkt.dts = pkt.pts;
                pkt.duration = n as i64;
                pkt.time_base = ck.time_base;
                pkt.key = true;
                pkt.pos = Some(pos);
                samples += n as i64;
                self.mode = Mode::Frames(samples);
                return Ok(pkt);
            }
            ck.input.skip(1)?;
            ck.pos += 1;
            skipped += 1;
            if skipped > 1 << 20 {
                return Err(Error::invalid("wav: no audio frame found"));
            }
        }
    }
}

impl Demuxer for WavDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        match self.mode {
            Mode::Blocks => self.ck.read_packet(),
            Mode::Frames(samples) => self.read_frame(samples),
            Mode::Raw => {
                let offset = self.ck.pos - self.ck.start;
                let mut pkt = self.ck.read_packet()?;
                let p = &self.streams[0].params;
                let samples = |bytes: u64| (bytes as u128 * 8 * p.sample_rate as u128 / p.bit_rate as u128) as i64;
                pkt.duration = if p.bit_rate > 0 { samples(pkt.data.len() as u64) } else { 0 };
                // (every packet begins where the one before it ended, in whole samples)
                let whole = (self.ck.block * self.ck.packet_blocks) as u64;
                let time = |at: u64| (at / whole) as i64 * samples(whole) + samples(at % whole);
                pkt.pts = (p.bit_rate > 0).then(|| time(offset));
                pkt.dts = pkt.pts;
                Ok(pkt)
            }
        }
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.ck.input.is_seekable() {
            return Err(Error::unsupported("wav: input is not seekable"));
        }
        match self.mode {
            Mode::Blocks => self.ck.seek(ts_us),
            _ => {
                let p = &self.streams[0].params;
                if p.bit_rate == 0 {
                    return Err(Error::unsupported("wav: cannot seek without a bit rate"));
                }
                let ts = ts_us.max(0) as u64;
                let block = match self.mode {
                    Mode::Raw => u64::from(p.block_align.max(1)),
                    _ => self.ck.block as u64,
                };
                let mut off = (ts as u128 * p.bit_rate as u128 / 8_000_000) as u64 / block * block;
                if let Some(e) = self.ck.end.or(self.ck.input.size()) {
                    off = off.min(e.saturating_sub(self.ck.start));
                }
                let samples = (off as u128 * 8 * p.sample_rate as u128 / p.bit_rate as u128) as i64;
                self.ck.seek_abs(self.ck.start + off)?;
                if let Mode::Frames(_) = self.mode {
                    self.mode = Mode::Frames(samples);
                }
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// muxer
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Rf64 {
    Never,
    Auto,
    Always,
}

struct MuxState {
    fmt: MuxFormat,
    sample_rate: u32,
    fact_pos: Option<u64>,
    size_pos: u64,
    bytes: u64,
    duration: i64,
}

impl MuxState {
    fn samples(&self) -> u64 {
        match self.fmt.block_samples {
            1 => self.bytes / self.fmt.block_align.max(1),
            0 => self.duration.max(0) as u64,
            spb => {
                let full = self.bytes.div_ceil(self.fmt.block_align.max(1)) * spb;
                // packet durations know how much of the last block is padding
                if self.duration > 0 && (self.duration as u64) <= full && full - (self.duration as u64) < spb {
                    self.duration as u64
                } else {
                    full
                }
            }
        }
    }
    fn packet(&mut self, out: &mut Output, packet: &Packet) -> Result<()> {
        out.write(&packet.data)?;
        self.bytes += packet.data.len() as u64;
        self.duration += rescale(packet.duration, packet.time_base, Rational::new(1, self.sample_rate as i64));
        Ok(())
    }
}

pub struct WavMuxer {
    out: Output,
    rf64: Rf64,
    bext: bool,
    st: Option<MuxState>,
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let rf64 = match opts.get("rf64") {
        None | Some("never") | Some("0") => Rf64::Never,
        Some("auto") | Some("-1") => Rf64::Auto,
        Some("always") | Some("1") => Rf64::Always,
        Some(v) => return Err(Error::arg(format!("wav muxer: invalid value '{v}' for option 'rf64'"))),
    };
    let bext = match opts.get("write_bext") {
        None | Some("0" | "false" | "no" | "n" | "disable" | "disabled" | "off") => false,
        Some("1" | "true" | "yes" | "y" | "enable" | "enabled" | "on") => true,
        Some(v) => return Err(Error::arg(format!("wav muxer: invalid value '{v}' for option 'write_bext'"))),
    };
    Ok(Box::new(WavMuxer { out, rf64, bext, st: None }))
}

fn not_started() -> Error {
    Error::invalid("muxer: write_header was not called")
}

impl Muxer for WavMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let s = single_audio(streams, "wav")?;
        let fmt = build_fmt(&s.params)?;
        let out = &mut self.out;
        let seekable = out.is_seekable();
        out.put_tag(b"RIFF")?;
        out.put_u32le(0xFFFF_FFFF)?;
        out.put_tag(b"WAVE")?;
        if self.rf64 != Rf64::Never && seekable {
            // Room for a ds64 chunk, should the file outgrow 4 GiB.
            out.put_tag(b"JUNK")?;
            out.put_u32le(28)?;
            out.write(&[0u8; 28])?;
        }
        out.put_tag(b"fmt ")?;
        out.put_u32le(fmt.fmt.len() as u32)?;
        out.write(&fmt.fmt)?;
        let mut fact_pos = None;
        if fmt.tag != TAG_PCM && seekable {
            out.put_tag(b"fact")?;
            out.put_u32le(4)?;
            fact_pos = Some(out.tell());
            out.put_u32le(0)?;
        }
        if self.bext {
            let mut d = build_bext(metadata);
            out.put_tag(b"bext")?;
            out.put_u32le(d.len() as u32)?;
            if d.len() % 2 == 1 {
                d.push(0);
            }
            out.write(&d)?;
        }
        let mut info = Vec::new();
        let mut used: Vec<&str> = Vec::new();
        for (tag, key) in INFO_TAGS {
            let Some(v) = metadata.get_ci(key) else { continue };
            if v.is_empty() || used.contains(key) || v.len() > 1 << 20 {
                continue;
            }
            used.push(key);
            info.extend_from_slice(*tag);
            info.extend_from_slice(&(v.len() as u32 + 1).to_le_bytes());
            info.extend_from_slice(v.as_bytes());
            info.push(0);
            if info.len() % 2 == 1 {
                info.push(0);
            }
        }
        if !info.is_empty() {
            out.put_tag(b"LIST")?;
            out.put_u32le(info.len() as u32 + 4)?;
            out.put_tag(b"INFO")?;
            out.write(&info)?;
        }
        out.put_tag(b"data")?;
        let size_pos = out.tell();
        out.put_u32le(0xFFFF_FFFF)?;
        self.st = Some(MuxState { fmt, sample_rate: s.params.sample_rate, fact_pos, size_pos, bytes: 0, duration: 0 });
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        self.st.as_mut().ok_or_else(not_started)?.packet(&mut self.out, packet)
    }

    fn write_trailer(&mut self) -> Result<()> {
        let st = self.st.as_mut().ok_or_else(not_started)?;
        let out = &mut self.out;
        if st.bytes % 2 == 1 {
            out.put_u8(0)?;
        }
        if out.is_seekable() {
            let total = out.tell();
            let samples = st.samples();
            let big = total - 8 > u32::MAX as u64;
            let rf64 = self.rf64 == Rf64::Always || (self.rf64 == Rf64::Auto && big);
            if rf64 {
                out.seek(0)?;
                out.put_tag(b"RF64")?;
                out.put_u32le(0xFFFF_FFFF)?;
                out.seek(12)?;
                out.put_tag(b"ds64")?;
                out.put_u32le(28)?;
                out.put_u64le(total - 8)?;
                out.put_u64le(st.bytes)?;
                out.put_u64le(samples)?;
                out.put_u32le(0)?;
                if let Some(p) = st.fact_pos {
                    out.seek(p)?;
                    out.put_u32le(0xFFFF_FFFF)?;
                }
            } else {
                out.seek(4)?;
                out.put_u32le((total - 8).min(u32::MAX as u64) as u32)?;
                if let Some(p) = st.fact_pos {
                    out.seek(p)?;
                    out.put_u32le(samples.min(u32::MAX as u64) as u32)?;
                }
                out.seek(st.size_pos)?;
                out.put_u32le(st.bytes.min(u32::MAX as u64) as u32)?;
            }
            out.seek_end()?;
        }
        out.flush()
    }
}

// ---------------------------------------------------------------------------------
// Wave64
// ---------------------------------------------------------------------------------

const W64_TAIL_RIFF: [u8; 12] = [0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00];
const W64_TAIL: [u8; 12] = [0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A];
/// Sizes written while the real ones are unknown (they stay on non-seekable outputs).
const W64_UNKNOWN_RIFF: u64 = u64::MAX;
const W64_UNKNOWN_DATA: u64 = i64::MAX as u64;

fn w64_guid(tag: &[u8; 4]) -> [u8; 16] {
    let mut g = [0u8; 16];
    g[..4].copy_from_slice(tag);
    g[4..].copy_from_slice(if tag == b"riff" { &W64_TAIL_RIFF } else { &W64_TAIL });
    g
}

pub fn probe_w64(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() >= 40 && b[..16] == w64_guid(b"riff") && b[24..40] == w64_guid(b"wave") {
        100
    } else {
        0
    }
}

pub fn open_w64(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut g = [0u8; 16];
    input.read_exact(&mut g)?;
    if g != w64_guid(b"riff") {
        return Err(Error::invalid("w64: missing riff GUID"));
    }
    input.skip(8)?;
    input.read_exact(&mut g)?;
    if g != w64_guid(b"wave") {
        return Err(Error::invalid("w64: missing wave GUID"));
    }
    let mut fmt: Option<WaveFormat> = None;
    let mut fact = 0u64;
    loop {
        if input.read_exact(&mut g).is_err() {
            return Err(Error::invalid("w64: no data chunk"));
        }
        let size = input.read_u64le().map_err(|_| Error::invalid("w64: truncated chunk header"))?;
        let body = input.tell();
        let len = size.saturating_sub(24);
        if g == w64_guid(b"data") {
            let fmt = fmt.ok_or_else(|| Error::invalid("w64: data chunk before fmt chunk"))?;
            let end = (size >= 24 && size < 1 << 62).then(|| body.saturating_add(len));
            return finish_open(input, &fmt, false, body, end, fact, Metadata::new());
        }
        if size < 24 {
            return Err(Error::invalid("w64: invalid chunk size"));
        }
        if g == w64_guid(b"fmt ") {
            if len > 1 << 20 {
                return Err(Error::invalid("w64: fmt chunk is too large"));
            }
            fmt = Some(parse_fmt(&input.read_vec(len as usize)?, false)?);
        } else if g == w64_guid(b"fact") && len >= 8 {
            fact = input.read_u64le()?;
        }
        // chunks are aligned to 8 bytes
        let next = body.saturating_add(len.saturating_add(7) & !7);
        input.seek(next).map_err(|_| Error::invalid("w64: truncated file"))?;
    }
}

pub struct W64Muxer {
    out: Output,
    st: Option<MuxState>,
}

pub fn create_w64(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(W64Muxer { out, st: None }))
}

impl Muxer for W64Muxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        let s = single_audio(streams, "w64")?;
        let fmt = build_fmt(&s.params)?;
        let out = &mut self.out;
        out.write(&w64_guid(b"riff"))?;
        out.put_u64le(W64_UNKNOWN_RIFF)?;
        out.write(&w64_guid(b"wave"))?;
        out.write(&w64_guid(b"fmt "))?;
        out.put_u64le(24 + fmt.fmt.len() as u64)?;
        out.write(&fmt.fmt)?;
        let pad = (8 - fmt.fmt.len() % 8) % 8;
        out.write(&[0u8; 8][..pad])?;
        let mut fact_pos = None;
        if fmt.tag != TAG_PCM {
            out.write(&w64_guid(b"fact"))?;
            out.put_u64le(32)?;
            fact_pos = Some(out.tell());
            out.put_u64le(0)?;
        }
        out.write(&w64_guid(b"data"))?;
        let size_pos = out.tell();
        out.put_u64le(W64_UNKNOWN_DATA)?;
        self.st = Some(MuxState { fmt, sample_rate: s.params.sample_rate, fact_pos, size_pos, bytes: 0, duration: 0 });
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        self.st.as_mut().ok_or_else(not_started)?.packet(&mut self.out, packet)
    }
    fn write_trailer(&mut self) -> Result<()> {
        let st = self.st.as_mut().ok_or_else(not_started)?;
        let out = &mut self.out;
        let pad = ((8 - st.bytes % 8) % 8) as usize;
        out.write(&[0u8; 8][..pad])?;
        if out.is_seekable() {
            let total = out.tell();
            out.seek(16)?;
            out.put_u64le(total)?;
            if let Some(p) = st.fact_pos {
                out.seek(p)?;
                out.put_u64le(st.samples())?;
            }
            out.seek(st.size_pos)?;
            // like ffmpeg, the size of the data chunk counts its alignment padding
            out.put_u64le(24 + st.bytes + pad as u64)?;
            out.seek_end()?;
        }
        out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bext_there_and_back() {
        // the bytes ffmpeg writes for these tags
        let mut m = Metadata::new();
        for (k, v) in [
            ("description", "desc"),
            ("originator", "me"),
            ("originator_reference", "REF"),
            ("origination_date", "2024-01-02"),
            ("origination_time", "10:11:12"),
            ("time_reference", "1234567"),
            ("umid", "0x0102030405060708090A0B0C0D0E0F101112131415161718191A1B1C1D1E1F20"),
            ("coding_history", "A=PCM"),
        ] {
            m.set(k.to_string(), v.to_string());
        }
        let d = build_bext(&m);
        assert_eq!(d.len(), 608);
        assert_eq!(&d[320..346], b"2024-01-0210:11:12\x87\xd6\x12\0\0\0\0\0");
        assert_eq!((&d[346..350], &d[602..]), (&[1u8, 0, 1, 2][..], &b"A=PCM\0"[..]));
        let mut back = Metadata::new();
        parse_bext(&d, false, &mut back);
        for (k, v) in [
            ("comment", "desc"),
            ("encoded_by", "me"),
            ("originator_reference", "REF"),
            ("date", "2024-01-02"),
            ("creation_time", "10:11:12"),
            ("time_reference", "1234567"),
            ("umid", "0x0102030405060708090A0B0C0D0E0F101112131415161718191A1B1C1D1E1F20"),
            ("coding_history", "A=PCM"),
        ] {
            assert_eq!(back.get_ci(k), Some(v), "{k}");
        }
        // cut short: nothing is read, nothing panics
        for n in 0..d.len() {
            parse_bext(&d[..n], false, &mut Metadata::new());
        }
    }
}
