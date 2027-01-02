//! Elementary stream header parsers used for framing and probing.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::unescape_rbsp;
use fffmpeg_core::{Error, Rational, Result};

/// Find the next `00 00 01` start code at or after `from`. Returns the index of the first zero.
#[inline]
pub fn find_start_code(d: &[u8], from: usize) -> Option<usize> {
    let n = d.len();
    let mut i = from + 2;
    while i < n {
        let b = d[i];
        if b > 1 {
            i += 3;
        } else if b == 1 {
            if d[i - 1] == 0 && d[i - 2] == 0 {
                return Some(i - 2);
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    None
}

// ---------------------------------------------------------------------------------
// MPEG audio
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpaHeader {
    /// 1, 2 or 3.
    pub layer: u8,
    pub sample_rate: u32,
    pub channels: u16,
    /// Whole frame size in bytes including the header.
    pub frame_size: usize,
    pub samples: u32,
    pub bit_rate: u32,
}

/// Parse a 4 byte MPEG audio frame header. Free-format streams are not supported.
pub fn parse_mpa(h: &[u8]) -> Option<MpaHeader> {
    if h.len() < 4 || h[0] != 0xFF || h[1] & 0xE0 != 0xE0 {
        return None;
    }
    let ver = (h[1] >> 3) & 3; // 0 = 2.5, 2 = 2, 3 = 1
    let layer_bits = (h[1] >> 1) & 3;
    let br_idx = (h[2] >> 4) as usize;
    let sr_idx = ((h[2] >> 2) & 3) as usize;
    let pad = ((h[2] >> 1) & 1) as usize;
    if ver == 1 || layer_bits == 0 || br_idx == 0 || br_idx == 15 || sr_idx == 3 {
        return None;
    }
    let layer = 4 - layer_bits;
    const BR: [[u16; 15]; 5] = [
        [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
        [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ];
    let mpeg1 = ver == 3;
    let row = if mpeg1 {
        layer as usize - 1
    } else if layer == 1 {
        3
    } else {
        4
    };
    let bit_rate = BR[row][br_idx] as u32 * 1000;
    let base = [44100u32, 48000, 32000][sr_idx];
    let sample_rate = match ver {
        3 => base,
        2 => base / 2,
        _ => base / 4,
    };
    let (frame_size, samples) = match layer {
        1 => ((12 * bit_rate / sample_rate) as usize * 4 + pad * 4, 384),
        2 => ((144 * bit_rate / sample_rate) as usize + pad, 1152),
        _ => {
            if mpeg1 {
                ((144 * bit_rate / sample_rate) as usize + pad, 1152)
            } else {
                ((72 * bit_rate / sample_rate) as usize + pad, 576)
            }
        }
    };
    if frame_size < 4 {
        return None;
    }
    let channels = if h[3] >> 6 == 3 { 1 } else { 2 };
    Some(MpaHeader { layer, sample_rate, channels, frame_size, samples, bit_rate })
}

// ---------------------------------------------------------------------------------
// AAC ADTS
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdtsHeader {
    /// Audio object type (profile + 1).
    pub object_type: u8,
    pub sr_index: u8,
    pub sample_rate: u32,
    pub channel_config: u8,
    pub header_size: usize,
    pub frame_size: usize,
    /// Samples in the frame (1024 per raw data block).
    pub samples: u32,
}

pub fn parse_adts(h: &[u8]) -> Option<AdtsHeader> {
    if h.len() < 7 || h[0] != 0xFF || h[1] & 0xF6 != 0xF0 {
        return None;
    }
    let protection_absent = h[1] & 1 != 0;
    let sr_index = (h[2] >> 2) & 0xF;
    let sample_rate = *fffmpeg_core::h26x::AAC_SAMPLE_RATES.get(sr_index as usize)?;
    let channel_config = ((h[2] & 1) << 2) | (h[3] >> 6);
    let frame_size = (((h[3] & 3) as usize) << 11) | ((h[4] as usize) << 3) | (h[5] >> 5) as usize;
    let header_size = if protection_absent { 7 } else { 9 };
    if frame_size < header_size {
        return None;
    }
    let blocks = (h[6] & 3) as u32 + 1;
    Some(AdtsHeader {
        object_type: (h[2] >> 6) + 1,
        sr_index,
        sample_rate,
        channel_config,
        header_size,
        frame_size,
        samples: 1024 * blocks,
    })
}

/// Whether a packet is one AAC frame that has its header (no raw frame begins like one).
pub fn is_adts_frame(d: &[u8]) -> bool {
    parse_adts(d).is_some_and(|h| h.frame_size == d.len())
}

/// Build a 7 byte ADTS header for a raw AAC frame of `payload_len` bytes.
pub fn make_adts(object_type: u8, sr_index: u8, channel_config: u8, payload_len: usize) -> [u8; 7] {
    let len = payload_len + 7;
    let profile = object_type.clamp(1, 4) - 1;
    [
        0xFF,
        0xF1,
        (profile << 6) | ((sr_index & 0xF) << 2) | ((channel_config >> 2) & 1),
        ((channel_config & 3) << 6) | ((len >> 11) & 3) as u8,
        (len >> 3) as u8,
        (((len & 7) as u8) << 5) | 0x1F,
        0xFC,
    ]
}

// ---------------------------------------------------------------------------------
// AC-3 / E-AC-3
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ac3Header {
    pub eac3: bool,
    /// E-AC-3 dependent substream.
    pub dependent: bool,
    pub sample_rate: u32,
    pub channels: u16,
    pub frame_size: usize,
    pub samples: u32,
    pub bit_rate: u32,
}

/// Parse an AC-3 / E-AC-3 sync frame header (needs 6 bytes; 7 for exact AC-3 channel counts).
pub fn parse_ac3(h: &[u8]) -> Option<Ac3Header> {
    if h.len() < 6 || h[0] != 0x0B || h[1] != 0x77 {
        return None;
    }
    const ACMOD_CH: [u16; 8] = [2, 1, 2, 3, 3, 4, 4, 5];
    let bsid = h[5] >> 3;
    if bsid <= 10 {
        let fscod = (h[4] >> 6) as usize;
        let frmsizecod = (h[4] & 0x3F) as usize;
        if fscod == 3 || frmsizecod >= 38 {
            return None;
        }
        const BR: [u32; 19] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
        let br = BR[frmsizecod >> 1];
        let frame_size = match fscod {
            0 => br as usize * 4,
            1 => 2 * ((br as usize * 320) / 147 + (frmsizecod & 1)),
            _ => br as usize * 6,
        };
        let shift = bsid.max(8) - 8;
        let sample_rate = [48000u32, 44100, 32000][fscod] >> shift;
        let mut channels = 2;
        if h.len() >= 7 {
            let bits = ((h[6] as u16) << 8) | h.get(7).copied().unwrap_or(0) as u16;
            let acmod = (bits >> 13) as usize;
            let mut pos = 3;
            if acmod & 1 != 0 && acmod != 1 {
                pos += 2;
            }
            if acmod & 4 != 0 {
                pos += 2;
            }
            if acmod == 2 {
                pos += 2;
            }
            let lfe = (bits >> (15 - pos)) & 1;
            channels = ACMOD_CH[acmod] + lfe;
        }
        Some(Ac3Header {
            eac3: false,
            dependent: false,
            sample_rate,
            channels,
            frame_size,
            samples: 1536,
            bit_rate: (br * 1000) >> shift,
        })
    } else if bsid <= 16 {
        let strmtyp = h[2] >> 6;
        let frmsiz = (((h[2] & 7) as usize) << 8) | h[3] as usize;
        let frame_size = (frmsiz + 1) * 2;
        let fscod = (h[4] >> 6) as usize;
        let (sample_rate, blocks) = if fscod == 3 {
            let fscod2 = ((h[4] >> 4) & 3) as usize;
            if fscod2 == 3 {
                return None;
            }
            ([24000u32, 22050, 16000][fscod2], 6u32)
        } else {
            ([48000u32, 44100, 32000][fscod], [1u32, 2, 3, 6][((h[4] >> 4) & 3) as usize])
        };
        let acmod = ((h[4] >> 1) & 7) as usize;
        let lfe = (h[4] & 1) as u16;
        let samples = blocks * 256;
        Some(Ac3Header {
            eac3: true,
            dependent: strmtyp == 1,
            sample_rate,
            channels: ACMOD_CH[acmod] + lfe,
            frame_size,
            samples,
            bit_rate: (frame_size as u64 * 8 * sample_rate as u64 / samples as u64) as u32,
        })
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------
// DTS
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DtsHeader {
    pub sample_rate: u32,
    pub channels: u16,
    pub frame_size: usize,
    pub samples: u32,
}

/// Parse a DTS core frame header (16-bit big-endian form, sync `7F FE 80 01`). Needs 12 bytes.
pub fn parse_dts_core(h: &[u8]) -> Option<DtsHeader> {
    if h.len() < 12 || h[..4] != [0x7F, 0xFE, 0x80, 0x01] {
        return None;
    }
    let mut r = BitReader::new(&h[4..]);
    r.skip(1 + 5 + 1);
    let nblks = r.read(7).ok()?;
    let fsize = r.read(14).ok()? as usize + 1;
    let amode = r.read(6).ok()? as usize;
    let sfreq = r.read(4).ok()? as usize;
    r.skip(5 + 1 + 1 + 1 + 1 + 1 + 3 + 1 + 1);
    let lff = r.read(2).ok()?;
    const SR: [u32; 16] = [0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0, 12000, 24000, 48000, 96000, 192000];
    const CH: [u16; 16] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8];
    if SR[sfreq] == 0 || fsize < 96 || nblks < 5 {
        return None;
    }
    let channels = CH.get(amode).copied().unwrap_or(2) + (lff != 0) as u16;
    Some(DtsHeader { sample_rate: SR[sfreq], channels, frame_size: fsize, samples: (nblks + 1) * 32 })
}

/// Size of a DTS-HD extension substream frame (sync `64 58 20 25`). Needs 10 bytes.
pub fn parse_dts_exss_size(h: &[u8]) -> Option<usize> {
    if h.len() < 10 || h[..4] != [0x64, 0x58, 0x20, 0x25] {
        return None;
    }
    let mut r = BitReader::new(&h[4..]);
    r.skip(8 + 2);
    let wide = r.read_bit().ok()?;
    let (hbits, fbits) = if wide { (12, 20) } else { (8, 16) };
    r.skip(hbits);
    Some(r.read(fbits).ok()? as usize + 1)
}

// ---------------------------------------------------------------------------------
// Opus
// ---------------------------------------------------------------------------------

/// Number of 48 kHz samples in an Opus packet (from its TOC byte).
pub fn opus_packet_samples(p: &[u8]) -> u32 {
    let Some(&toc) = p.first() else { return 0 };
    let config = toc >> 3;
    let frame = match config {
        0..=11 => [480, 960, 1920, 2880][(config & 3) as usize],
        12..=15 => [480, 960][(config & 1) as usize],
        _ => [120, 240, 480, 960][(config & 3) as usize],
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => p.get(1).map_or(0, |b| (b & 0x3F) as u32),
    };
    frame * count
}

/// `OpusHead` for a DVB/MPEG-TS channel configuration code (1..=8, Vorbis channel order).
pub fn opus_head(channels: u8, pre_skip: u16) -> Vec<u8> {
    let ch = channels.clamp(1, 8);
    let mut h = b"OpusHead".to_vec();
    h.push(1);
    h.push(ch);
    h.extend_from_slice(&pre_skip.to_le_bytes());
    h.extend_from_slice(&48000u32.to_le_bytes());
    h.extend_from_slice(&0u16.to_le_bytes());
    if ch <= 2 {
        h.push(0);
    } else {
        const STREAMS: [(u8, u8); 8] = [(1, 0), (1, 1), (2, 1), (2, 2), (3, 2), (4, 2), (4, 3), (5, 3)];
        const MAP: [&[u8]; 8] = [
            &[0],
            &[0, 1],
            &[0, 2, 1],
            &[0, 1, 2, 3],
            &[0, 4, 1, 2, 3],
            &[0, 4, 1, 2, 3, 5],
            &[0, 4, 1, 2, 3, 5, 6],
            &[0, 6, 1, 2, 3, 4, 5, 7],
        ];
        let (s, c) = STREAMS[ch as usize - 1];
        h.push(1);
        h.push(s);
        h.push(c);
        h.extend_from_slice(MAP[ch as usize - 1]);
    }
    h
}

// ---------------------------------------------------------------------------------
// Video sequence headers
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VideoInfo {
    pub width: usize,
    pub height: usize,
    /// 0/1 when unknown.
    pub frame_rate: Rational,
    pub sar: (u32, u32),
    /// What an H.264 or H.265 stream says of its colours, if it does.
    pub color: Option<fffmpeg_core::ColorInfo>,
    /// As [`fffmpeg_core::CodecParameters::field_order`].
    pub field_order: u8,
    pub profile: Option<i32>,
    pub level: Option<i32>,
    pub chroma_format_idc: u32,
    pub bit_depth: u32,
    /// MPEG-1/2 only: a sequence extension follows (MPEG-2).
    pub mpeg2: bool,
    pub bit_rate: u64,
}

const SAR_TABLE: [(u32, u32); 17] = [
    (1, 1),
    (1, 1),
    (12, 11),
    (10, 11),
    (16, 11),
    (40, 33),
    (24, 11),
    (20, 11),
    (32, 11),
    (80, 33),
    (18, 11),
    (15, 11),
    (64, 33),
    (160, 99),
    (4, 3),
    (3, 2),
    (2, 1),
];

/// Parse an HEVC SPS NAL unit (with its 2 byte header).
pub fn parse_hevc_sps(nal: &[u8]) -> Result<VideoInfo> {
    if nal.len() < 6 {
        return Err(Error::invalid("HEVC SPS too short"));
    }
    let rbsp = unescape_rbsp(&nal[2..]);
    let mut r = BitReader::new(&rbsp);
    r.skip(4);
    let max_sub_layers = r.read(3)? as usize;
    r.skip(1);
    // profile_tier_level
    r.skip(3);
    let profile = r.read(5)? as i32;
    r.skip(32 + 4 + 43 + 1);
    let level = r.read(8)? as i32;
    let mut sub_profile = [false; 8];
    let mut sub_level = [false; 8];
    for i in 0..max_sub_layers {
        sub_profile[i] = r.read_bit()?;
        sub_level[i] = r.read_bit()?;
    }
    if max_sub_layers > 0 {
        for _ in max_sub_layers..8 {
            r.skip(2);
        }
    }
    for i in 0..max_sub_layers {
        if sub_profile[i] {
            r.skip(88);
        }
        if sub_level[i] {
            r.skip(8);
        }
    }
    r.read_ue()?; // sps id
    let chroma = r.read_ue()?;
    if chroma > 3 {
        return Err(Error::invalid("bad HEVC chroma_format_idc"));
    }
    let mut separate = false;
    if chroma == 3 {
        separate = r.read_bit()?;
    }
    let mut width = r.read_ue()? as usize;
    let mut height = r.read_ue()? as usize;
    if r.read_bit()? {
        let (l, rr, t, b) =
            (r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize);
        let (sw, sh) = if separate {
            (1, 1)
        } else {
            match chroma {
                1 => (2, 2),
                2 => (2, 1),
                _ => (1, 1),
            }
        };
        width = width.saturating_sub((l.saturating_add(rr)).saturating_mul(sw));
        height = height.saturating_sub((t.saturating_add(b)).saturating_mul(sh));
    }
    let bit_depth = r.read_ue()?.min(8) + 8;
    if width == 0 || height == 0 || width > 65535 || height > 65535 {
        return Err(Error::invalid("bad HEVC picture size"));
    }
    let mut info = VideoInfo {
        width,
        height,
        frame_rate: Rational::ZERO,
        sar: (1, 1),
        profile: Some(profile),
        level: Some(level),
        chroma_format_idc: chroma,
        bit_depth,
        ..Default::default()
    };
    // Everything below is only needed for the VUI: best effort.
    let _ = (|| -> Result<()> {
        r.read_ue()?; // bit depth chroma
        let log2_max_poc = r.read_ue()? + 4;
        if log2_max_poc > 16 {
            return Err(Error::invalid("poc"));
        }
        let ordering = r.read_bit()?;
        let first = if ordering { 0 } else { max_sub_layers };
        for _ in first..=max_sub_layers {
            r.read_ue()?;
            r.read_ue()?;
            r.read_ue()?;
        }
        for _ in 0..6 {
            r.read_ue()?;
        }
        if r.read_bit()? && r.read_bit()? {
            // scaling_list_data
            for size_id in 0..4u32 {
                let step = if size_id == 3 { 3 } else { 1 };
                let mut m = 0;
                while m < 6 {
                    if !r.read_bit()? {
                        r.read_ue()?;
                    } else {
                        let n = 64.min(1usize << (4 + (size_id << 1)));
                        if size_id > 1 {
                            r.read_se()?;
                        }
                        for _ in 0..n {
                            r.read_se()?;
                        }
                    }
                    m += step;
                }
            }
        }
        r.skip(2); // amp, sao
        if r.read_bit()? {
            r.skip(8);
            r.read_ue()?;
            r.read_ue()?;
            r.skip(1);
        }
        let num_st = r.read_ue()? as usize;
        if num_st > 64 {
            return Err(Error::invalid("rps"));
        }
        // Delta POC values of the previous set, negatives (closest first) then positives.
        let mut prev: Vec<i32> = Vec::new();
        for idx in 0..num_st {
            let mut cur: Vec<i32> = Vec::new();
            let inter = idx != 0 && r.read_bit()?;
            if inter {
                let sign = r.read_bit()?;
                let abs = r.read_ue()? as i32 + 1;
                let delta_rps = if sign { -abs } else { abs };
                for j in 0..=prev.len() {
                    let used = r.read_bit()?;
                    let use_delta = if used { true } else { r.read_bit()? };
                    if use_delta {
                        let d = if j < prev.len() { prev[j] + delta_rps } else { delta_rps };
                        if d != 0 {
                            cur.push(d);
                        }
                    }
                }
                let mut neg: Vec<i32> = cur.iter().copied().filter(|d| *d < 0).collect();
                let mut pos: Vec<i32> = cur.iter().copied().filter(|d| *d > 0).collect();
                neg.sort_unstable_by(|a, b| b.cmp(a));
                pos.sort_unstable();
                neg.extend(pos);
                cur = neg;
            } else {
                let nneg = r.read_ue()? as usize;
                let npos = r.read_ue()? as usize;
                if nneg > 16 || npos > 16 {
                    return Err(Error::invalid("rps"));
                }
                let mut d = 0i32;
                for _ in 0..nneg {
                    d -= r.read_ue()? as i32 + 1;
                    r.skip(1);
                    cur.push(d);
                }
                d = 0;
                for _ in 0..npos {
                    d += r.read_ue()? as i32 + 1;
                    r.skip(1);
                    cur.push(d);
                }
            }
            if cur.len() > 32 {
                return Err(Error::invalid("rps"));
            }
            prev = cur;
        }
        if r.read_bit()? {
            let n = r.read_ue()?;
            if n > 32 {
                return Err(Error::invalid("lt"));
            }
            for _ in 0..n {
                r.skip(log2_max_poc as usize + 1);
            }
        }
        r.skip(2);
        if !r.read_bit()? {
            return Ok(());
        }
        // VUI
        if r.read_bit()? {
            let idc = r.read(8)? as usize;
            if idc == 255 {
                let w = r.read(16)?;
                let h = r.read(16)?;
                if w > 0 && h > 0 {
                    info.sar = (w, h);
                }
            } else if idc < SAR_TABLE.len() {
                info.sar = SAR_TABLE[idc];
            }
        }
        if r.read_bit()? {
            r.skip(1);
        }
        if r.read_bit()? {
            r.skip(3);
            let full = r.read_bit()?;
            let codes = if r.read_bit()? { Some(r.read(24)?) } else { None };
            info.color = Some(fffmpeg_core::ColorInfo::of_signal(full, codes));
        }
        if r.read_bit()? {
            r.read_ue()?;
            r.read_ue()?;
        }
        r.skip(3);
        if r.read_bit()? {
            for _ in 0..4 {
                r.read_ue()?;
            }
        }
        if r.read_bit()? {
            let units = r.read(32)?;
            let scale = r.read(32)?;
            if units > 0 && scale > 0 && r.bits_left() > 0 {
                info.frame_rate = Rational::new(scale as i64, units as i64).reduced();
            }
        }
        Ok(())
    })();
    Ok(info)
}

/// The bit rate (bit/s) and the size of the decoder buffer (bytes) of a sequence header, if it
/// names a rate. `data` as for [`parse_mpeg12_sequence`].
pub fn mpeg12_limits(data: &[u8]) -> Option<(f64, usize)> {
    let mut r = BitReader::new(data);
    r.skip(32);
    let (mut rate, _, mut size) = (r.read(18).ok()?, r.read(1).ok()?, r.read(10).ok()? as usize);
    let unknown = rate == 0x3ffff;
    r.skip(1);
    for _ in 0..2 {
        if r.read_bit().ok()? {
            r.skip(64 * 8);
        }
    }
    r.align();
    let rest = r.remaining_bytes();
    if let Some(e) = find_start_code(rest, 0).and_then(|i| rest.get(i + 3..i + 10)) {
        if e[0] == 0xb5 && e[1] >> 4 == 1 {
            rate |= (u32::from(e[3] & 0x1f) << 7 | u32::from(e[4] >> 1)) << 18;
            size |= usize::from(e[5]) << 10;
        }
    }
    let known = rate != 0 && size != 0 && !(unknown && rate == 0x3ffff);
    known.then_some((f64::from(rate) * 400.0, size * 2048))
}

/// The order of the fields in the first picture of `data`, if it is an interlaced one:
/// 1 top field first, 6 bottom field first, else 0.
fn mpeg2_field_order(data: &[u8]) -> u8 {
    let mut at = 0;
    while let Some(i) = find_start_code(data, at) {
        match data.get(i + 3..i + 9) {
            Some([1..=0xaf, ..]) | None => break,
            Some([0xb5, id, _, _, flags, more]) if id >> 4 == 8 => {
                return match (more & 0x80 != 0, flags & 0x80 != 0) {
                    (true, _) => 0,
                    (_, true) => 1,
                    _ => 6,
                }
            }
            _ => at = i + 3,
        }
    }
    0
}

/// Parse an MPEG-1/2 sequence header. `data` starts right after the `00 00 01 B3` start code
/// and may extend into the following headers (to find the sequence extension).
pub fn parse_mpeg12_sequence(data: &[u8]) -> Result<VideoInfo> {
    let mut r = BitReader::new(data);
    let mut width = r.read(12)? as usize;
    let mut height = r.read(12)? as usize;
    let aspect = r.read(4)?;
    let frc = r.read(4)? as usize;
    let mut bit_rate = r.read(18)? as u64;
    r.skip(1 + 10 + 1);
    if r.read_bit()? {
        r.skip(64 * 8);
    }
    if r.read_bit()? {
        r.skip(64 * 8);
    }
    const RATES: [(i64, i64); 9] =
        [(0, 1), (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (50, 1), (60000, 1001), (60, 1)];
    let (mut fn_, mut fd) = RATES.get(frc).copied().unwrap_or((0, 1));
    let mut info = VideoInfo { sar: (1, 1), chroma_format_idc: 1, bit_depth: 8, ..Default::default() };
    // Sequence extension?
    r.align();
    let rest = r.remaining_bytes();
    if let Some(i) = find_start_code(rest, 0) {
        if rest.len() >= i + 10 && rest[i + 3] == 0xB5 && rest[i + 4] >> 4 == 1 {
            let mut e = BitReader::new(&rest[i + 4..]);
            e.skip(4);
            let pl = e.read(8)?;
            if e.read(1)? == 0 {
                info.field_order = mpeg2_field_order(&rest[i + 4..]);
            }
            info.chroma_format_idc = e.read(2)?;
            width |= (e.read(2)? as usize) << 12;
            height |= (e.read(2)? as usize) << 12;
            bit_rate |= (e.read(12)? as u64) << 18;
            e.skip(1 + 8 + 1);
            let n = e.read(2)? as i64;
            let d = e.read(5)? as i64;
            fn_ *= n + 1;
            fd *= d + 1;
            info.mpeg2 = true;
            info.profile = Some(((pl >> 4) & 7) as i32);
            info.level = Some((pl & 15) as i32);
        }
    }
    if width == 0 || height == 0 {
        return Err(Error::invalid("bad MPEG video size"));
    }
    info.width = width;
    info.height = height;
    info.frame_rate = Rational::new(fn_, fd).reduced();
    if bit_rate != 0x3FFFF && bit_rate != 0x3FFF_FFFF {
        info.bit_rate = bit_rate * 400;
    }
    // Sample aspect ratio: MPEG-2 codes a display aspect ratio, MPEG-1 a pel aspect ratio.
    if info.mpeg2 {
        let dar = match aspect {
            2 => Some((4u64, 3u64)),
            3 => Some((16, 9)),
            4 => Some((221, 100)),
            _ => None,
        };
        if let Some((dw, dh)) = dar {
            let n = dw * height as u64;
            let d = dh * width as u64;
            let g = fffmpeg_core::rational::gcd(n as i64, d as i64).max(1) as u64;
            info.sar = ((n / g) as u32, (d / g) as u32);
        }
    }
    Ok(info)
}

/// Parse an MPEG-4 part 2 video object layer header. `data` starts right after the
/// `00 00 01 2x` start code. Only rectangular layers are understood.
pub fn parse_mpeg4_vol(data: &[u8]) -> Result<VideoInfo> {
    let mut r = BitReader::new(data);
    r.skip(1 + 8);
    if r.read_bit()? {
        r.skip(4 + 3);
    }
    let mut info = VideoInfo { sar: (1, 1), chroma_format_idc: 1, bit_depth: 8, ..Default::default() };
    let ar = r.read(4)? as usize;
    if ar == 15 {
        let w = r.read(8)?;
        let h = r.read(8)?;
        if w > 0 && h > 0 {
            info.sar = (w, h);
        }
    } else if (1..=5).contains(&ar) {
        info.sar = SAR_TABLE[ar];
    }
    if r.read_bit()? {
        r.skip(3);
        if r.read_bit()? {
            r.skip(79);
        }
    }
    if r.read(2)? != 0 {
        return Err(Error::unsupported("non-rectangular MPEG-4 video object layer"));
    }
    r.skip(1);
    let res = r.read(16)?;
    r.skip(1);
    if r.read_bit()? {
        let bits = (32 - res.saturating_sub(1).leading_zeros()).max(1);
        let inc = r.read(bits)?;
        if inc > 0 && res > 0 {
            info.frame_rate = Rational::new(res as i64, inc as i64).reduced();
        }
    }
    r.skip(1);
    info.width = r.read(13)? as usize;
    r.skip(1);
    info.height = r.read(13)? as usize;
    if info.width == 0 || info.height == 0 {
        return Err(Error::invalid("bad MPEG-4 video size"));
    }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_codes() {
        let d = [9, 0, 0, 1, 5, 0, 0, 0, 1, 7, 0, 0];
        assert_eq!(find_start_code(&d, 0), Some(1));
        assert_eq!(find_start_code(&d, 2), Some(6));
        assert_eq!(find_start_code(&d, 7), None);
        assert_eq!(find_start_code(&[], 0), None);
        assert_eq!(find_start_code(&[0, 0, 1], 0), Some(0));
    }

    #[test]
    fn mpa() {
        // MPEG-1 layer 3, 128 kb/s, 44.1 kHz, stereo.
        let h = parse_mpa(&[0xFF, 0xFB, 0x90, 0x00]).unwrap();
        assert_eq!((h.layer, h.sample_rate, h.channels, h.frame_size, h.samples), (3, 44100, 2, 417, 1152));
        // MPEG-1 layer 2, 192 kb/s, 48 kHz.
        let h = parse_mpa(&[0xFF, 0xFD, 0xA4, 0x00]).unwrap();
        assert_eq!((h.layer, h.sample_rate, h.frame_size), (2, 48000, 576));
        assert!(parse_mpa(&[0xFF, 0xFB, 0xF0, 0x00]).is_none());
    }

    #[test]
    fn adts_roundtrip() {
        let h = make_adts(2, 4, 2, 300);
        let p = parse_adts(&h).unwrap();
        assert_eq!(
            (p.object_type, p.sample_rate, p.channel_config, p.frame_size, p.header_size),
            (2, 44100, 2, 307, 7)
        );
    }

    #[test]
    fn ac3() {
        // 48 kHz, 192 kb/s (frmsizecod 20), bsid 8, acmod 2 (stereo).
        let h = parse_ac3(&[0x0B, 0x77, 0, 0, 0x14, 0x40, 0x40, 0x00]).unwrap();
        assert_eq!((h.eac3, h.sample_rate, h.frame_size, h.channels), (false, 48000, 768, 2));
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    // The headers below were taken from streams produced by x265 and ffmpeg's encoders.
    #[test]
    fn hevc_sps() {
        let nal = hex("42010101600000030090000003000003003ca00a080f165959a4932bc05a020000030002000003003210");
        let i = parse_hevc_sps(&nal).unwrap();
        assert_eq!((i.width, i.height), (320, 240));
        assert_eq!(i.frame_rate, Rational::new(25, 1));
        assert_eq!((i.profile, i.level), (Some(1), Some(60)));
        assert_eq!((i.chroma_format_idc, i.bit_depth), (1, 8));
        // Truncated input fails cleanly or degrades to "no timing".
        for cut in 0..nal.len() {
            if let Ok(t) = parse_hevc_sps(&nal[..cut]) {
                assert_eq!((t.width, t.height), (320, 240));
            }
        }
    }

    #[test]
    fn mpeg_video_headers() {
        let i = parse_mpeg12_sequence(&hex("16012013ffffe018000001b5148a00010000000001b80008004000000100")).unwrap();
        assert_eq!((i.width, i.height, i.mpeg2), (352, 288, true));
        assert_eq!(i.frame_rate, Rational::new(25, 1));
        assert_eq!(i.chroma_format_idc, 1);
        // an interlaced picture, top field first, then bottom
        for (flags, order) in [("80", 1), ("00", 6)] {
            let s = format!("16012013ffffe018000001b51482000100000000010000080000000001b58ffff3{flags}000000000101");
            assert_eq!(parse_mpeg12_sequence(&hex(&s)).unwrap().field_order, order);
        }
        let i = parse_mpeg12_sequence(&hex("1400f013ffffe018000001b80008004000000100")).unwrap();
        assert_eq!((i.width, i.height, i.mpeg2), (320, 240, false));
        assert_eq!(i.frame_rate, Rational::new(25, 1));
        assert!(parse_mpeg12_sequence(&[0x14, 0x00]).is_err());
        let i = parse_mpeg4_vol(&hex("08d48d0800cd0a041e14103f")).unwrap();
        assert_eq!((i.width, i.height), (320, 240));
        assert!(parse_mpeg4_vol(&[0x08, 0xD4]).is_err());
    }

    #[test]
    fn dts_and_eac3() {
        let h = parse_dts_core(&hex("7ffe8001fc3c75b0b6c001380003ef7f")).unwrap();
        assert_eq!((h.sample_rate, h.channels, h.samples, h.frame_size), (48000, 2, 512, 1884));
        assert!(parse_dts_core(&hex("7ffe8001fc3c")).is_none());
        let h = parse_ac3(&hex("0b7700bf3287c000")).unwrap();
        assert!(h.eac3 && !h.dependent);
        assert_eq!((h.sample_rate, h.channels, h.frame_size, h.samples), (48000, 1, 384, 1536));
        // 64 58 20 25 | user 8 | index 2 | short header: 8 bit header size, 16 bit frame size
        assert_eq!(parse_dts_exss_size(&[0x64, 0x58, 0x20, 0x25, 0, 0x00, 0x00, 0x7F, 0xE0, 0x00]), Some(1024));
    }

    #[test]
    fn opus() {
        assert_eq!(opus_packet_samples(&[0xF8]), 960);
        assert_eq!(opus_head(2, 312).len(), 19);
        assert_eq!(opus_head(6, 0).len(), 21 + 6);
    }
}
