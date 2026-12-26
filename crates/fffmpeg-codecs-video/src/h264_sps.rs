//! A complete-enough H.264 sequence parameter set parser (ITU-T H.264 §7.3.2.1.1 and
//! Annex E): everything the decoder bridge needs to describe the stream and to reject
//! what OpenH264 cannot decode *before* handing it bytes.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::unescape_rbsp;
use fffmpeg_core::{ColorInfo, ColorMatrix, ColorRange, Error, Rational, Result};

/// Properties decoded from one SPS NAL unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sps {
    pub profile_idc: u8,
    /// `constraint_set0_flag` .. `constraint_set5_flag` in bits 7..2.
    pub constraint_flags: u8,
    pub level_idc: u8,
    /// 0 = monochrome, 1 = 4:2:0, 2 = 4:2:2, 3 = 4:4:4.
    pub chroma_format_idc: u32,
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    /// `false` = the stream may contain field / MBAFF pictures (interlaced coding tools).
    pub frame_mbs_only: bool,
    pub max_num_ref_frames: u32,
    /// Cropped (display) size.
    pub width: usize,
    pub height: usize,
    pub sar: Rational,
    pub color: ColorInfo,
    /// `(num_units_in_tick, time_scale)` when VUI timing is present.
    pub timing: Option<(u32, u32)>,
    /// `max_num_reorder_frames` from the bitstream restriction, when present.
    pub max_num_reorder_frames: Option<u32>,
}

impl Sps {
    /// ffmpeg-style profile name.
    pub fn profile_name(&self) -> &'static str {
        let cs1 = self.constraint_flags & 0x40 != 0;
        let cs3 = self.constraint_flags & 0x10 != 0;
        match self.profile_idc {
            66 if cs1 => "Constrained Baseline",
            66 => "Baseline",
            77 => "Main",
            88 => "Extended",
            100 => "High",
            110 if cs3 => "High 10 Intra",
            110 => "High 10",
            122 if cs3 => "High 4:2:2 Intra",
            122 => "High 4:2:2",
            244 if cs3 => "High 4:4:4 Intra",
            244 => "High 4:4:4 Predictive",
            44 => "CAVLC 4:4:4 Intra",
            83 => "Scalable Baseline",
            86 => "Scalable High",
            118 => "Multiview High",
            128 => "Stereo High",
            _ => "unknown",
        }
    }

    /// Frame rate implied by the VUI timing (`time_scale / (2 * num_units_in_tick)`).
    pub fn frame_rate(&self) -> Option<Rational> {
        match self.timing {
            Some((tick, scale)) if tick > 0 && scale > 0 => {
                Some(Rational::new(scale as i64, 2 * tick as i64).reduced())
            }
            _ => None,
        }
    }

    /// Why OpenH264 cannot decode a stream using this SPS (`None` = it can).
    ///
    /// OpenH264 implements Constrained Baseline, Main and High: 8-bit 4:2:0 (or
    /// monochrome-free) progressive frames only. No FMO/ASO (full Baseline), no
    /// Extended profile, no interlace (PAFF/MBAFF), no High 10 / 4:2:2 / 4:4:4.
    pub fn openh264_unsupported_reason(&self) -> Option<String> {
        let name = self.profile_name();
        if self.bit_depth_luma != 8 || self.bit_depth_chroma != 8 {
            return Some(format!(
                "{name} profile with {}-bit samples (OpenH264 decodes 8-bit only)",
                self.bit_depth_luma.max(self.bit_depth_chroma)
            ));
        }
        if self.chroma_format_idc != 1 {
            let c = match self.chroma_format_idc {
                0 => "4:0:0 (monochrome)",
                2 => "4:2:2",
                _ => "4:4:4",
            };
            return Some(format!("{name} profile with {c} chroma (OpenH264 decodes 4:2:0 only)"));
        }
        if !self.frame_mbs_only {
            return Some(format!(
                "{name} profile with interlaced coding (PAFF/MBAFF; OpenH264 decodes progressive frames only)"
            ));
        }
        match self.profile_idc {
            66 | 77 | 100 => None,
            // Scalable profiles: OpenH264 decodes the AVC base layer only; let it try.
            83 | 86 => None,
            _ => Some(format!(
                "{name} profile (profile_idc {}; OpenH264 decodes Constrained Baseline, Main and High)",
                self.profile_idc
            )),
        }
    }
}

fn skip_scaling_list(r: &mut BitReader, size: usize) -> Result<()> {
    let (mut last, mut next) = (8i32, 8i32);
    for _ in 0..size {
        if next != 0 {
            let delta = r.read_se()?;
            next = last.wrapping_add(delta).rem_euclid(256);
        }
        if next != 0 {
            last = next;
        }
    }
    Ok(())
}

fn skip_hrd(r: &mut BitReader) -> Result<()> {
    let cpb_cnt = r.read_ue()?.saturating_add(1);
    if cpb_cnt > 32 {
        return Err(Error::invalid("H.264 SPS: bad cpb_cnt"));
    }
    r.read(8)?; // bit_rate_scale, cpb_size_scale
    for _ in 0..cpb_cnt {
        r.read_ue()?;
        r.read_ue()?;
        r.read_bit()?;
    }
    r.read(20)?; // 4 x 5 bit lengths
    Ok(())
}

const SAR_TABLE: [(i64, i64); 17] = [
    (0, 1),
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

/// Map an ISO/IEC 23091-2 matrix coefficients code to the core enum.
pub fn matrix_from_code(code: u32) -> ColorMatrix {
    match code {
        1 => ColorMatrix::Bt709,
        5 => ColorMatrix::Bt601,
        6 => ColorMatrix::Smpte170m,
        9 | 10 => ColorMatrix::Bt2020,
        _ => ColorMatrix::Unspecified,
    }
}

/// Inverse of [`matrix_from_code`] (2 = unspecified).
pub fn matrix_to_code(m: ColorMatrix) -> u8 {
    match m {
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Bt601 => 5,
        ColorMatrix::Smpte170m => 6,
        ColorMatrix::Bt2020 => 9,
        ColorMatrix::Unspecified => 2,
    }
}

/// Parse an SPS NAL unit (including its one byte NAL header).
pub fn parse_sps(nal: &[u8]) -> Result<Sps> {
    if nal.len() < 5 || nal[0] & 0x1f != 7 {
        return Err(Error::invalid("not an H.264 SPS NAL unit"));
    }
    let rbsp = unescape_rbsp(&nal[1..]);
    let mut r = BitReader::new(&rbsp);
    let profile_idc = r.read(8)? as u8;
    let constraint_flags = r.read(8)? as u8;
    let level_idc = r.read(8)? as u8;
    if r.read_ue()? > 31 {
        return Err(Error::invalid("H.264 SPS: bad seq_parameter_set_id"));
    }
    let mut chroma_format_idc = 1;
    let mut separate_colour_plane = false;
    let (mut bit_depth_luma, mut bit_depth_chroma) = (8, 8);
    if matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        chroma_format_idc = r.read_ue()?;
        if chroma_format_idc > 3 {
            return Err(Error::invalid("H.264 SPS: bad chroma_format_idc"));
        }
        if chroma_format_idc == 3 {
            separate_colour_plane = r.read_bit()?;
        }
        bit_depth_luma = r.read_ue()?.saturating_add(8);
        bit_depth_chroma = r.read_ue()?.saturating_add(8);
        if bit_depth_luma > 14 || bit_depth_chroma > 14 {
            return Err(Error::invalid("H.264 SPS: bad bit depth"));
        }
        r.read_bit()?; // qpprime_y_zero_transform_bypass_flag
        if r.read_bit()? {
            let count = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                if r.read_bit()? {
                    skip_scaling_list(&mut r, if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    r.read_ue()?; // log2_max_frame_num_minus4
    let poc_type = r.read_ue()?;
    match poc_type {
        0 => {
            r.read_ue()?;
        }
        1 => {
            r.read_bit()?;
            r.read_se()?;
            r.read_se()?;
            let n = r.read_ue()?;
            if n > 255 {
                return Err(Error::invalid("H.264 SPS: bad num_ref_frames_in_pic_order_cnt_cycle"));
            }
            for _ in 0..n {
                r.read_se()?;
            }
        }
        2 => {}
        _ => return Err(Error::invalid("H.264 SPS: bad pic_order_cnt_type")),
    }
    let max_num_ref_frames = r.read_ue()?;
    r.read_bit()?; // gaps_in_frame_num_value_allowed_flag
    let mbs_w = (r.read_ue()? as usize).saturating_add(1);
    let map_h = (r.read_ue()? as usize).saturating_add(1);
    if mbs_w > 1024 || map_h > 1024 {
        return Err(Error::invalid("H.264 SPS: picture size out of range"));
    }
    let frame_mbs_only = r.read_bit()?;
    if !frame_mbs_only {
        r.read_bit()?; // mb_adaptive_frame_field_flag
    }
    r.read_bit()?; // direct_8x8_inference_flag
    let field_mul = if frame_mbs_only { 1 } else { 2 };
    let mut width = mbs_w * 16;
    let mut height = map_h * 16 * field_mul;
    if r.read_bit()? {
        let l = r.read_ue()? as usize;
        let rr = r.read_ue()? as usize;
        let t = r.read_ue()? as usize;
        let b = r.read_ue()? as usize;
        let (cx, cy) = if separate_colour_plane || chroma_format_idc == 0 {
            (1, field_mul)
        } else {
            let sw = if chroma_format_idc == 3 { 1 } else { 2 };
            let sh = if chroma_format_idc == 1 { 2 } else { 1 };
            (sw, sh * field_mul)
        };
        let (cw, ch) = (l.saturating_add(rr).saturating_mul(cx), t.saturating_add(b).saturating_mul(cy));
        if cw >= width || ch >= height {
            return Err(Error::invalid("H.264 SPS: cropping exceeds the picture"));
        }
        width -= cw;
        height -= ch;
    }
    let mut sps = Sps {
        profile_idc,
        constraint_flags,
        level_idc,
        chroma_format_idc,
        bit_depth_luma,
        bit_depth_chroma,
        frame_mbs_only,
        max_num_ref_frames,
        width,
        height,
        sar: Rational::new(1, 1),
        color: ColorInfo::UNSPECIFIED,
        timing: None,
        max_num_reorder_frames: None,
    };
    // The VUI is optional information: a truncated one must not make the stream unusable.
    let _ = parse_vui(&mut r, &mut sps);
    Ok(sps)
}

fn parse_vui(r: &mut BitReader, sps: &mut Sps) -> Result<()> {
    if !r.read_bit()? {
        return Ok(());
    }
    if r.read_bit()? {
        let idc = r.read(8)? as usize;
        if idc == 255 {
            let w = r.read(16)? as i64;
            let h = r.read(16)? as i64;
            if w > 0 && h > 0 {
                sps.sar = Rational::new(w, h).reduced();
            }
        } else if idc > 0 && idc < SAR_TABLE.len() {
            sps.sar = Rational::new(SAR_TABLE[idc].0, SAR_TABLE[idc].1);
        }
    }
    if r.read_bit()? {
        r.read_bit()?; // overscan_appropriate_flag
    }
    if r.read_bit()? {
        r.read(3)?; // video_format
        sps.color.range = if r.read_bit()? { ColorRange::Full } else { ColorRange::Limited };
        if r.read_bit()? {
            sps.color.primaries = r.read(8)? as u8;
            sps.color.transfer = r.read(8)? as u8;
            sps.color.matrix = matrix_from_code(r.read(8)?);
        }
    }
    if r.read_bit()? {
        r.read_ue()?;
        r.read_ue()?;
    }
    if r.read_bit()? {
        let tick = r.read(32)?;
        let scale = r.read(32)?;
        r.read_bit()?; // fixed_frame_rate_flag
        if tick > 0 && scale > 0 {
            sps.timing = Some((tick, scale));
        }
    }
    let nal_hrd = r.read_bit()?;
    if nal_hrd {
        skip_hrd(r)?;
    }
    let vcl_hrd = r.read_bit()?;
    if vcl_hrd {
        skip_hrd(r)?;
    }
    if nal_hrd || vcl_hrd {
        r.read_bit()?; // low_delay_hrd_flag
    }
    r.read_bit()?; // pic_struct_present_flag
    if r.read_bit()? {
        r.read_bit()?; // motion_vectors_over_pic_boundaries_flag
        r.read_ue()?;
        r.read_ue()?;
        r.read_ue()?;
        r.read_ue()?;
        let reorder = r.read_ue()?;
        r.read_ue()?; // max_dec_frame_buffering
        if reorder <= 16 {
            sps.max_num_reorder_frames = Some(reorder);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // SPS written by x264 for 320x240 High, 4:2:0 8-bit, 25 fps, SAR 1:1.
    const X264_SPS: [u8; 25] = [
        0x67, 0x64, 0x00, 0x0d, 0xac, 0xd9, 0x41, 0x41, 0xfb, 0x01, 0x10, 0x00, 0x00, 0x03, 0x00, 0x10, 0x00, 0x00,
        0x03, 0x03, 0x20, 0xf1, 0x42, 0x99, 0x60,
    ];

    #[test]
    fn parses_x264_sps() {
        let sps = parse_sps(&X264_SPS).unwrap();
        assert_eq!(sps.profile_idc, 100);
        assert_eq!(sps.level_idc, 13);
        assert_eq!((sps.width, sps.height), (320, 240));
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!((sps.bit_depth_luma, sps.bit_depth_chroma), (8, 8));
        assert!(sps.frame_mbs_only);
        assert_eq!(sps.sar, Rational::new(1, 1));
        assert_eq!(sps.frame_rate(), Some(Rational::new(25, 1)));
        assert_eq!(sps.profile_name(), "High");
        assert!(sps.openh264_unsupported_reason().is_none());
    }

    #[test]
    fn rejects_garbage_without_panicking() {
        assert!(parse_sps(&[]).is_err());
        assert!(parse_sps(&[0x67, 0xff, 0xff]).is_err());
        assert!(parse_sps(&[0x68, 1, 2, 3, 4, 5]).is_err());
        // Every truncation of a valid SPS either parses or fails cleanly.
        for n in 0..X264_SPS.len() {
            let _ = parse_sps(&X264_SPS[..n]);
        }
        // Bit flips must never panic either.
        for i in 1..X264_SPS.len() {
            for bit in 0..8 {
                let mut v = X264_SPS.to_vec();
                v[i] ^= 1 << bit;
                let _ = parse_sps(&v);
            }
        }
    }

    #[test]
    fn reports_unsupported_profiles() {
        let mut sps = parse_sps(&X264_SPS).unwrap();
        sps.profile_idc = 110;
        sps.bit_depth_luma = 10;
        sps.bit_depth_chroma = 10;
        assert!(sps.openh264_unsupported_reason().unwrap().contains("10-bit"));
        let mut sps = parse_sps(&X264_SPS).unwrap();
        sps.profile_idc = 122;
        sps.chroma_format_idc = 2;
        assert!(sps.openh264_unsupported_reason().unwrap().contains("4:2:2"));
        let mut sps = parse_sps(&X264_SPS).unwrap();
        sps.frame_mbs_only = false;
        assert!(sps.openh264_unsupported_reason().unwrap().contains("interlaced"));
        let mut sps = parse_sps(&X264_SPS).unwrap();
        sps.profile_idc = 88;
        assert!(sps.openh264_unsupported_reason().unwrap().contains("Extended"));
    }
}
