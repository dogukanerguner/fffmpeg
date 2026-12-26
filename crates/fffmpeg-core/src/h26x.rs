//! Helpers shared by containers that carry H.264 / H.265: Annex B ⇄ length-prefixed
//! conversion and `avcC` handling.
//!
//! Convention used throughout FFFmpeg (same as ffmpeg): when a stream's `extradata`
//! starts with the byte `1` the stream is in "MP4 form" (NAL units prefixed with a
//! big-endian length, parameter sets inside avcC/hvcC). Otherwise the packets are
//! Annex B (start codes) and the extradata, if any, is Annex B too.
use crate::error::{Error, Result};

/// Iterate over the NAL units of an Annex B buffer (start codes removed).
pub fn annexb_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let n = data.len();
    let mut i = 0;
    let mut start: Option<usize> = None;
    while i + 3 <= n {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            if let Some(s) = start {
                let mut e = i;
                // A 4-byte start code has one extra leading zero; also drop trailing zero padding.
                while e > s && data[e - 1] == 0 {
                    e -= 1;
                }
                if e > s {
                    nals.push(&data[s..e]);
                }
            }
            start = Some(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        let mut e = n;
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        if e > s {
            nals.push(&data[s..e]);
        }
    }
    nals
}

/// Does this buffer begin with an Annex B start code?
pub fn is_annexb(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

/// True when the extradata is an avcC / hvcC configuration record.
pub fn is_mp4_extradata(extradata: &[u8]) -> bool {
    extradata.len() >= 7 && extradata[0] == 1
}

/// Convert an Annex B access unit into 4-byte length-prefixed NAL units.
pub fn annexb_to_length_prefixed(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    for nal in annexb_nals(data) {
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

/// Iterate over length-prefixed NAL units.
pub fn length_prefixed_nals(data: &[u8], nal_length_size: usize) -> Result<Vec<&[u8]>> {
    let mut nals = Vec::new();
    let mut i = 0;
    let ls = nal_length_size.clamp(1, 4);
    while i + ls <= data.len() {
        let mut len = 0usize;
        for b in &data[i..i + ls] {
            len = (len << 8) | *b as usize;
        }
        i += ls;
        if i + len > data.len() {
            return Err(Error::invalid("NAL unit length exceeds packet size"));
        }
        if len > 0 {
            nals.push(&data[i..i + len]);
        }
        i += len;
    }
    Ok(nals)
}

/// Convert length-prefixed NAL units into Annex B (4-byte start codes).
pub fn length_prefixed_to_annexb(data: &[u8], nal_length_size: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() + 16);
    for nal in length_prefixed_nals(data, nal_length_size)? {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    Ok(out)
}

/// Parsed `AVCDecoderConfigurationRecord`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AvcConfig {
    pub profile: u8,
    pub compat: u8,
    pub level: u8,
    pub nal_length_size: usize,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
}

impl AvcConfig {
    pub fn parse(avcc: &[u8]) -> Result<AvcConfig> {
        if avcc.len() < 7 || avcc[0] != 1 {
            return Err(Error::invalid("not an avcC record"));
        }
        let mut c = AvcConfig {
            profile: avcc[1],
            compat: avcc[2],
            level: avcc[3],
            nal_length_size: (avcc[4] & 3) as usize + 1,
            ..Default::default()
        };
        let mut i = 5;
        let nsps = (avcc[i] & 0x1f) as usize;
        i += 1;
        let read_sets = |count: usize, i: &mut usize, dst: &mut Vec<Vec<u8>>| -> Result<()> {
            for _ in 0..count {
                if *i + 2 > avcc.len() {
                    return Err(Error::invalid("truncated avcC"));
                }
                let len = u16::from_be_bytes([avcc[*i], avcc[*i + 1]]) as usize;
                *i += 2;
                if *i + len > avcc.len() {
                    return Err(Error::invalid("truncated avcC"));
                }
                dst.push(avcc[*i..*i + len].to_vec());
                *i += len;
            }
            Ok(())
        };
        read_sets(nsps, &mut i, &mut c.sps)?;
        if i >= avcc.len() {
            return Ok(c);
        }
        let npps = avcc[i] as usize;
        i += 1;
        read_sets(npps, &mut i, &mut c.pps)?;
        Ok(c)
    }

    /// Build from the SPS / PPS NAL units found in Annex B data (extradata or a keyframe).
    pub fn from_annexb(data: &[u8]) -> Option<AvcConfig> {
        let mut c = AvcConfig { nal_length_size: 4, ..Default::default() };
        for nal in annexb_nals(data) {
            match nal[0] & 0x1f {
                7 => {
                    if !c.sps.iter().any(|s| s == nal) {
                        c.sps.push(nal.to_vec())
                    }
                }
                8 => {
                    if !c.pps.iter().any(|s| s == nal) {
                        c.pps.push(nal.to_vec())
                    }
                }
                _ => {}
            }
        }
        let sps = c.sps.first()?;
        if sps.len() < 4 || c.pps.is_empty() {
            return None;
        }
        c.profile = sps[1];
        c.compat = sps[2];
        c.level = sps[3];
        Some(c)
    }

    /// Serialise as an avcC record.
    pub fn to_avcc(&self) -> Vec<u8> {
        let mut o = vec![1, self.profile, self.compat, self.level, 0xfc | (self.nal_length_size.clamp(1, 4) as u8 - 1)];
        o.push(0xe0 | (self.sps.len().min(31) as u8));
        for s in self.sps.iter().take(31) {
            o.extend_from_slice(&(s.len() as u16).to_be_bytes());
            o.extend_from_slice(s);
        }
        o.push(self.pps.len().min(255) as u8);
        for p in self.pps.iter().take(255) {
            o.extend_from_slice(&(p.len() as u16).to_be_bytes());
            o.extend_from_slice(p);
        }
        o
    }

    /// Like [`to_avcc`](Self::to_avcc), plus the trailer ISO/IEC 14496-15 requires for the High
    /// profiles (chroma format and bit depths). Baseline / Main / Extended records are unchanged.
    pub fn to_avcc_full(&self) -> Vec<u8> {
        let mut o = self.to_avcc();
        if !matches!(self.profile, 66 | 77 | 88) {
            if let Some(info) = self.sps.first().and_then(|s| parse_h264_sps(s).ok()) {
                o.push(0xfc | (info.chroma_format_idc & 3));
                o.push(0xf8 | (info.bit_depth_luma.saturating_sub(8) & 7));
                o.push(0xf8 | (info.bit_depth_chroma.saturating_sub(8) & 7));
                o.push(0); // no SPS extensions
            }
        }
        o
    }

    /// SPS + PPS with start codes, for prepending to Annex B keyframes.
    pub fn to_annexb(&self) -> Vec<u8> {
        let mut o = Vec::new();
        for n in self.sps.iter().chain(self.pps.iter()) {
            o.extend_from_slice(&[0, 0, 0, 1]);
            o.extend_from_slice(n);
        }
        o
    }
}

/// Remove emulation prevention bytes (`00 00 03` → `00 00`) from a NAL payload.
pub fn unescape_rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
        out.push(b);
    }
    out
}

/// Does an Annex B / length-prefixed H.264 access unit contain an IDR slice?
pub fn h264_is_keyframe(data: &[u8], mp4_form: bool, nal_length_size: usize) -> bool {
    let nals =
        if mp4_form { length_prefixed_nals(data, nal_length_size).unwrap_or_default() } else { annexb_nals(data) };
    nals.iter().any(|n| !n.is_empty() && n[0] & 0x1f == 5)
}

/// Basic properties decoded from an H.264 SPS NAL unit (including its header byte).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct H264SpsInfo {
    pub profile: u8,
    pub level: u8,
    pub width: usize,
    pub height: usize,
    /// (num_units_in_tick, time_scale) when VUI timing is present.
    pub timing: Option<(u32, u32)>,
    pub sar: (u32, u32),
    /// 0 = monochrome, 1 = 4:2:0, 2 = 4:2:2, 3 = 4:4:4.
    pub chroma_format_idc: u8,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    /// `frame_mbs_only_flag`: every picture is a progressive frame (no field or MBAFF coding).
    pub frame_mbs_only: bool,
}

/// Parse the subset of an H.264 SPS needed by containers (dimensions, timing).
pub fn parse_h264_sps(nal: &[u8]) -> Result<H264SpsInfo> {
    use crate::bits::BitReader;
    if nal.len() < 4 {
        return Err(Error::invalid("SPS too short"));
    }
    let rbsp = unescape_rbsp(&nal[1..]);
    let mut r = BitReader::new(&rbsp);
    let profile = r.read(8)? as u8;
    r.skip(8);
    let level = r.read(8)? as u8;
    r.read_ue()?; // sps id
    let mut chroma_format_idc = 1;
    let mut separate_colour_plane = false;
    let (mut bit_depth_luma, mut bit_depth_chroma) = (8, 8);
    if matches!(profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        chroma_format_idc = r.read_ue()?;
        if chroma_format_idc == 3 {
            separate_colour_plane = r.read_bit()?;
        }
        bit_depth_luma = 8 + r.read_ue()?.min(8);
        bit_depth_chroma = 8 + r.read_ue()?.min(8);
        r.skip(1);
        if r.read_bit()? {
            // scaling matrices
            let count = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                if r.read_bit()? {
                    let size = if i < 6 { 16 } else { 64 };
                    let (mut last, mut next) = (8i32, 8i32);
                    for _ in 0..size {
                        if next != 0 {
                            let delta = r.read_se()?;
                            next = (last.wrapping_add(delta)).rem_euclid(256);
                        }
                        if next != 0 {
                            last = next;
                        }
                    }
                }
            }
        }
    }
    r.read_ue()?; // log2_max_frame_num
    let poc_type = r.read_ue()?;
    if poc_type == 0 {
        r.read_ue()?;
    } else if poc_type == 1 {
        r.skip(1);
        r.read_se()?;
        r.read_se()?;
        let n = r.read_ue()?;
        for _ in 0..n.min(255) {
            r.read_se()?;
        }
    }
    r.read_ue()?; // max_num_ref_frames
    r.skip(1);
    let mbs_w = r.read_ue()? as usize + 1;
    let map_h = r.read_ue()? as usize + 1;
    let frame_mbs_only = r.read_bit()?;
    if !frame_mbs_only {
        r.skip(1);
    }
    r.skip(1); // direct_8x8
    let mut width = mbs_w * 16;
    let mut height = map_h * 16 * if frame_mbs_only { 1 } else { 2 };
    if r.read_bit()? {
        let (l, rr, t, b) =
            (r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize);
        let (cx, cy) = if separate_colour_plane || chroma_format_idc == 0 {
            (1, if frame_mbs_only { 1 } else { 2 })
        } else {
            let sw = if chroma_format_idc == 3 { 1 } else { 2 };
            let sh = if chroma_format_idc == 1 { 2 } else { 1 };
            (sw, sh * if frame_mbs_only { 1 } else { 2 })
        };
        width = width.saturating_sub((l + rr) * cx);
        height = height.saturating_sub((t + b) * cy);
    }
    let mut info = H264SpsInfo {
        profile,
        level,
        width,
        height,
        timing: None,
        sar: (1, 1),
        chroma_format_idc: chroma_format_idc.min(3) as u8,
        bit_depth_luma: bit_depth_luma as u8,
        bit_depth_chroma: bit_depth_chroma as u8,
        frame_mbs_only,
    };
    // VUI (best effort)
    let vui = (|| -> Result<()> {
        if !r.read_bit()? {
            return Ok(());
        }
        if r.read_bit()? {
            let idc = r.read(8)?;
            const TABLE: [(u32, u32); 17] = [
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
            if idc == 255 {
                let w = r.read(16)?;
                let h = r.read(16)?;
                if w > 0 && h > 0 {
                    info.sar = (w, h);
                }
            } else if (idc as usize) < TABLE.len() {
                info.sar = TABLE[idc as usize];
            }
        }
        if r.read_bit()? {
            r.skip(1);
        }
        if r.read_bit()? {
            r.skip(4);
            if r.read_bit()? {
                r.skip(24);
            }
        }
        if r.read_bit()? {
            r.read_ue()?;
            r.read_ue()?;
        }
        if r.read_bit()? {
            let units = r.read(32)?;
            let scale = r.read(32)?;
            if units > 0 && scale > 0 {
                info.timing = Some((units, scale));
            }
        }
        Ok(())
    })();
    let _ = vui;
    Ok(info)
}

// ---------------------------------------------------------------------------------
// AAC helpers
// ---------------------------------------------------------------------------------

pub const AAC_SAMPLE_RATES: [u32; 13] =
    [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

/// Build a 2-byte AudioSpecificConfig. `object_type` 2 = AAC-LC.
pub fn aac_make_asc(object_type: u8, sample_rate: u32, channels: u8) -> Vec<u8> {
    let idx = AAC_SAMPLE_RATES.iter().position(|&r| r == sample_rate).unwrap_or(4) as u8;
    vec![(object_type << 3) | (idx >> 1), (idx << 7) | (channels << 3)]
}

/// Parse (object_type, sample_rate, channels) from an AudioSpecificConfig.
pub fn aac_parse_asc(asc: &[u8]) -> Result<(u8, u32, u8)> {
    use crate::bits::BitReader;
    let mut r = BitReader::new(asc);
    let mut ot = r.read(5)? as u8;
    if ot == 31 {
        ot = 32 + r.read(6)? as u8;
    }
    let idx = r.read(4)? as usize;
    let rate = if idx == 15 {
        r.read(24)?
    } else {
        *AAC_SAMPLE_RATES.get(idx).ok_or_else(|| Error::invalid("bad AAC sample rate index"))?
    };
    let ch = r.read(4)? as u8;
    let channels = match ch {
        7 => 8,
        c => c,
    };
    Ok((ot, rate, channels))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nal_split() {
        let d = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 9, 9];
        let n = annexb_nals(&d);
        assert_eq!(n.len(), 3);
        assert_eq!(n[0], &[0x67, 1, 2]);
        assert_eq!(n[1], &[0x68, 3]);
        assert_eq!(n[2], &[0x65, 9, 9]);
        let lp = annexb_to_length_prefixed(&d);
        let back = length_prefixed_to_annexb(&lp, 4).unwrap();
        assert_eq!(annexb_nals(&back), n);
        assert!(h264_is_keyframe(&d, false, 4));
    }
    #[test]
    fn asc() {
        let a = aac_make_asc(2, 44100, 2);
        assert_eq!(a, vec![0x12, 0x10]);
        assert_eq!(aac_parse_asc(&a).unwrap(), (2, 44100, 2));
    }
}
