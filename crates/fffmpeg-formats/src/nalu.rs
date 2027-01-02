//! H.264 / HEVC parameter set and slice header parsing, `hvcC` handling and the
//! Annex B ⇄ MP4-form conversions shared by the muxers in this crate.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::{self, annexb_nals, unescape_rbsp, AvcConfig};
use fffmpeg_core::{CodecId, ColorInfo, Error, PixelFormat, Result};

// ---------------------------------------------------------------------------------
// H.264
// ---------------------------------------------------------------------------------

/// The parts of an H.264 SPS needed for access unit splitting and picture ordering.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct H264Sps {
    pub id: u32,
    pub profile: u8,
    pub constraint_flags: u8,
    pub level: u8,
    pub chroma_format_idc: u32,
    pub separate_colour_plane: bool,
    pub bit_depth: u32,
    pub log2_max_frame_num: u32,
    pub poc_type: u32,
    pub log2_max_poc_lsb: u32,
    pub delta_pic_order_always_zero: bool,
    pub max_num_ref_frames: u32,
    pub frame_mbs_only: bool,
    pub width_mbs: u32,
    pub height_map_units: u32,
    /// (num_units_in_tick, time_scale)
    pub timing: Option<(u32, u32)>,
    /// `max_num_reorder_frames` from the VUI bitstream restriction, when present.
    pub num_reorder_frames: Option<u32>,
}

fn skip_h264_hrd(r: &mut BitReader) -> Result<()> {
    let count = r.read_ue()? + 1;
    if count > 32 {
        return Err(Error::invalid("bad cpb_cnt"));
    }
    r.read(8)?;
    for _ in 0..count {
        r.read_ue()?;
        r.read_ue()?;
        r.read(1)?;
    }
    r.read(20)?;
    Ok(())
}

impl H264Sps {
    /// Parse an SPS NAL unit (including its one byte header).
    pub fn parse(nal: &[u8]) -> Result<H264Sps> {
        if nal.len() < 5 {
            return Err(Error::invalid("SPS too short"));
        }
        let rbsp = unescape_rbsp(&nal[1..]);
        let mut r = BitReader::new(&rbsp);
        let mut s = H264Sps {
            profile: r.read(8)? as u8,
            constraint_flags: r.read(8)? as u8,
            level: r.read(8)? as u8,
            chroma_format_idc: 1,
            bit_depth: 8,
            ..Default::default()
        };
        s.id = r.read_ue()?;
        if s.id > 31 {
            return Err(Error::invalid("bad SPS id"));
        }
        if matches!(s.profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
            s.chroma_format_idc = r.read_ue()?;
            if s.chroma_format_idc > 3 {
                return Err(Error::invalid("bad chroma_format_idc"));
            }
            if s.chroma_format_idc == 3 {
                s.separate_colour_plane = r.read_bit()?;
            }
            s.bit_depth = r.read_ue()? + 8;
            r.read_ue()?;
            r.read(1)?;
            if r.read_bit()? {
                let count = if s.chroma_format_idc != 3 { 8 } else { 12 };
                for i in 0..count {
                    if r.read_bit()? {
                        let size = if i < 6 { 16 } else { 64 };
                        let (mut last, mut next) = (8i32, 8i32);
                        for _ in 0..size {
                            if next != 0 {
                                next = (last + r.read_se()?).rem_euclid(256);
                            }
                            if next != 0 {
                                last = next;
                            }
                        }
                    }
                }
            }
        }
        s.log2_max_frame_num = r.read_ue()? + 4;
        s.poc_type = r.read_ue()?;
        if s.log2_max_frame_num > 16 || s.poc_type > 2 {
            return Err(Error::invalid("bad SPS"));
        }
        if s.poc_type == 0 {
            s.log2_max_poc_lsb = r.read_ue()? + 4;
            if s.log2_max_poc_lsb > 16 {
                return Err(Error::invalid("bad SPS"));
            }
        } else if s.poc_type == 1 {
            s.delta_pic_order_always_zero = r.read_bit()?;
            r.read_se()?;
            r.read_se()?;
            let n = r.read_ue()?;
            if n > 255 {
                return Err(Error::invalid("bad SPS"));
            }
            for _ in 0..n {
                r.read_se()?;
            }
        }
        s.max_num_ref_frames = r.read_ue()?;
        r.read(1)?;
        s.width_mbs = r.read_ue()?.saturating_add(1);
        s.height_map_units = r.read_ue()?.saturating_add(1);
        s.frame_mbs_only = r.read_bit()?;
        if !s.frame_mbs_only {
            r.read(1)?;
        }
        r.read(1)?;
        if r.read_bit()? {
            for _ in 0..4 {
                r.read_ue()?;
            }
        }
        // VUI: best effort, the fields above are what matters.
        let mut vui = || -> Result<()> {
            if !r.read_bit()? {
                return Ok(());
            }
            if r.read_bit()? && r.read(8)? == 255 {
                r.read(32)?;
            }
            if r.read_bit()? {
                r.read(1)?;
            }
            if r.read_bit()? {
                r.read(4)?;
                if r.read_bit()? {
                    r.read(24)?;
                }
            }
            if r.read_bit()? {
                r.read_ue()?;
                r.read_ue()?;
            }
            if r.read_bit()? {
                let units = r.read(32)?;
                let scale = r.read(32)?;
                r.read(1)?;
                if units > 0 && scale > 0 {
                    s.timing = Some((units, scale));
                }
            }
            let nal_hrd = r.read_bit()?;
            if nal_hrd {
                skip_h264_hrd(&mut r)?;
            }
            let vcl_hrd = r.read_bit()?;
            if vcl_hrd {
                skip_h264_hrd(&mut r)?;
            }
            if nal_hrd || vcl_hrd {
                r.read(1)?;
            }
            r.read(1)?; // pic_struct_present_flag
            if r.read_bit()? {
                r.read(1)?;
                for _ in 0..4 {
                    r.read_ue()?;
                }
                let reorder = r.read_ue()?;
                let _max_dec = r.read_ue()?;
                if reorder <= 16 {
                    s.num_reorder_frames = Some(reorder);
                }
            }
            Ok(())
        };
        let _ = vui();
        Ok(s)
    }

    pub fn pix_fmt(&self) -> Option<PixelFormat> {
        use PixelFormat::*;
        Some(match (self.chroma_format_idc, self.bit_depth) {
            (0, 8) => Gray8,
            (1, 8) => Yuv420p,
            (2, 8) => Yuv422p,
            (3, 8) => Yuv444p,
            (1, 10) => Yuv420p10le,
            (2, 10) => Yuv422p10le,
            (3, 10) => Yuv444p10le,
            (1, 12) => Yuv420p12le,
            (2, 12) => Yuv422p12le,
            (3, 12) => Yuv444p12le,
            _ => return None,
        })
    }

    /// How many frames the decoder may have to hold back for output reordering.
    pub fn reorder_depth(&self) -> u32 {
        if let Some(n) = self.num_reorder_frames {
            return n;
        }
        if self.poc_type == 2 || self.profile == 66 {
            return 0;
        }
        // Intra-only profiles signalled through constraint_set3.
        if self.constraint_flags & 0x10 != 0 && matches!(self.profile, 44 | 86 | 100 | 110 | 122 | 244) {
            return 0;
        }
        // No restriction signalled: the DPB size of the level is the upper bound.
        let max_dpb_mbs: u64 = match self.level {
            0..=10 => 396,
            11 => 900,
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            _ => 696320,
        };
        let frame_mbs = self.width_mbs as u64 * self.height_map_units as u64 * if self.frame_mbs_only { 1 } else { 2 };
        (max_dpb_mbs / frame_mbs.max(1)).clamp(1, 16) as u32
    }
}

/// The parts of an H.264 PPS needed to read slice headers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct H264Pps {
    pub id: u32,
    pub sps_id: u32,
    pub bottom_field_pic_order_in_frame_present: bool,
}

impl H264Pps {
    pub fn parse(nal: &[u8]) -> Result<H264Pps> {
        if nal.len() < 2 {
            return Err(Error::invalid("PPS too short"));
        }
        let rbsp = unescape_rbsp(&nal[1..nal.len().min(64)]);
        let mut r = BitReader::new(&rbsp);
        let id = r.read_ue()?;
        let sps_id = r.read_ue()?;
        if id > 255 || sps_id > 31 {
            return Err(Error::invalid("bad PPS id"));
        }
        r.read(1)?;
        Ok(H264Pps { id, sps_id, bottom_field_pic_order_in_frame_present: r.read_bit()? })
    }
}

/// The start of an H.264 slice header.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct H264Slice {
    pub first_mb: u32,
    pub pps_id: u32,
    pub frame_num: u32,
    pub field_pic: bool,
    pub bottom_field: bool,
    pub idr: bool,
    pub ref_idc: u8,
    pub idr_pic_id: u32,
    pub poc_lsb: u32,
    pub delta_poc_bottom: i32,
    /// The SPS was known, so everything after `pps_id` is valid.
    pub complete: bool,
    pub poc_type: u32,
    pub log2_max_poc_lsb: u32,
}

/// Parse the beginning of a slice NAL unit (`nal` starts at the NAL header byte; a prefix
/// of the unit is enough). `lookup` resolves a PPS id to its PPS and SPS.
pub fn parse_h264_slice<'a>(
    nal: &[u8],
    lookup: impl Fn(u32) -> Option<(&'a H264Pps, &'a H264Sps)>,
) -> Result<H264Slice> {
    let hdr = *nal.first().ok_or(Error::Eof)?;
    let rbsp = unescape_rbsp(&nal[1..nal.len().min(64)]);
    let mut r = BitReader::new(&rbsp);
    let mut s =
        H264Slice { idr: hdr & 0x1f == 5, ref_idc: (hdr >> 5) & 3, first_mb: r.read_ue()?, ..Default::default() };
    r.read_ue()?; // slice_type
    s.pps_id = r.read_ue()?;
    let Some((pps, sps)) = lookup(s.pps_id) else { return Ok(s) };
    if sps.separate_colour_plane {
        r.read(2)?;
    }
    s.frame_num = r.read(sps.log2_max_frame_num)?;
    if !sps.frame_mbs_only {
        s.field_pic = r.read_bit()?;
        if s.field_pic {
            s.bottom_field = r.read_bit()?;
        }
    }
    if s.idr {
        s.idr_pic_id = r.read_ue()?;
    }
    s.poc_type = sps.poc_type;
    s.log2_max_poc_lsb = sps.log2_max_poc_lsb;
    if sps.poc_type == 0 {
        s.poc_lsb = r.read(sps.log2_max_poc_lsb)?;
        if pps.bottom_field_pic_order_in_frame_present && !s.field_pic {
            s.delta_poc_bottom = r.read_se()?;
        }
    }
    s.complete = true;
    Ok(s)
}

/// Does an SEI NAL unit carry a recovery point message?
pub fn h264_sei_has_recovery_point(nal: &[u8]) -> bool {
    let rbsp = unescape_rbsp(&nal[1.min(nal.len())..]);
    sei_has_payload(&rbsp, 6)
}

fn sei_has_payload(rbsp: &[u8], wanted: u32) -> bool {
    let mut i = 0;
    // The last byte is the RBSP trailing bits.
    while i + 2 < rbsp.len() {
        let mut ty = 0u32;
        while i < rbsp.len() && rbsp[i] == 0xff {
            ty += 255;
            i += 1;
        }
        let Some(&b) = rbsp.get(i) else { return false };
        ty += b as u32;
        i += 1;
        let mut size = 0usize;
        while i < rbsp.len() && rbsp[i] == 0xff {
            size += 255;
            i += 1;
        }
        let Some(&b) = rbsp.get(i) else { return false };
        size += b as usize;
        i += 1;
        if ty == wanted {
            return true;
        }
        i += size;
    }
    false
}

// ---------------------------------------------------------------------------------
// HEVC
// ---------------------------------------------------------------------------------

pub const HEVC_NAL_VPS: u8 = 32;
pub const HEVC_NAL_SPS: u8 = 33;
pub const HEVC_NAL_PPS: u8 = 34;
pub const HEVC_NAL_AUD: u8 = 35;
pub const HEVC_NAL_SEI_PREFIX: u8 = 39;

/// NAL unit type of an HEVC NAL (two byte header).
#[inline]
pub fn hevc_nal_type(nal: &[u8]) -> u8 {
    nal.first().map_or(63, |b| (b >> 1) & 0x3f)
}

/// Is this HEVC NAL type an IRAP picture (BLA, IDR, CRA)?
#[inline]
pub fn hevc_is_irap(t: u8) -> bool {
    (16..=23).contains(&t)
}

/// Parsed HEVC sequence parameter set (the container relevant subset).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HevcSps {
    pub id: u32,
    pub vps_id: u8,
    pub max_sub_layers: u8,
    pub temporal_id_nesting: bool,
    /// The 12 bytes of `general_profile_tier_level` as stored in `hvcC`.
    pub general_ptl: [u8; 12],
    pub chroma_format_idc: u32,
    pub separate_colour_plane: bool,
    /// Display size (conformance window applied).
    pub width: usize,
    pub height: usize,
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    pub log2_max_poc_lsb: u32,
    /// `sps_max_num_reorder_pics` of the highest sub-layer.
    pub num_reorder_pics: u32,
    pub sar: (u32, u32),
    /// (num_units_in_tick, time_scale) from the VUI.
    pub timing: Option<(u32, u32)>,
    /// What the stream says of its colours, if it does.
    pub color: Option<ColorInfo>,
}

/// Skip `profile_tier_level()`; returns the 12 general bytes when `profile_present`.
fn hevc_profile_tier_level(r: &mut BitReader, max_sub_layers_minus1: u32) -> Result<[u8; 12]> {
    let mut general = [0u8; 12];
    for b in general.iter_mut() {
        *b = r.read(8)? as u8;
    }
    let mut profile_present = [false; 8];
    let mut level_present = [false; 8];
    for i in 0..max_sub_layers_minus1 as usize {
        profile_present[i] = r.read_bit()?;
        level_present[i] = r.read_bit()?;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            r.read(2)?;
        }
    }
    for i in 0..max_sub_layers_minus1 as usize {
        if profile_present[i] {
            r.read(32)?;
            r.read(32)?;
            r.read(24)?;
        }
        if level_present[i] {
            r.read(8)?;
        }
    }
    Ok(general)
}

fn hevc_skip_scaling_list(r: &mut BitReader) -> Result<()> {
    for size_id in 0..4 {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0;
        while matrix_id < 6 {
            if !r.read_bit()? {
                r.read_ue()?;
            } else {
                let coef_num = 64.min(1 << (4 + (size_id << 1)));
                if size_id > 1 {
                    r.read_se()?;
                }
                for _ in 0..coef_num {
                    r.read_se()?;
                }
            }
            matrix_id += step;
        }
    }
    Ok(())
}

/// Parse one `st_ref_pic_set()`; returns its NumDeltaPocs. `prev` holds the counts of the
/// earlier sets (inter prediction refers to the previous one inside the SPS).
fn hevc_st_ref_pic_set(r: &mut BitReader, idx: usize, prev: &[u32]) -> Result<u32> {
    let inter = idx != 0 && r.read_bit()?;
    if inter {
        r.read(1)?; // delta_rps_sign
        r.read_ue()?; // abs_delta_rps_minus1
        let ref_count = prev[idx - 1];
        let mut n = 0;
        for _ in 0..=ref_count {
            let used = r.read_bit()?;
            let use_delta = if used { true } else { r.read_bit()? };
            if used || use_delta {
                n += 1;
            }
        }
        Ok(n)
    } else {
        let neg = r.read_ue()?;
        let pos = r.read_ue()?;
        if neg > 16 || pos > 16 {
            return Err(Error::invalid("bad st_ref_pic_set"));
        }
        for _ in 0..neg + pos {
            r.read_ue()?;
            r.read(1)?;
        }
        Ok(neg + pos)
    }
}

impl HevcSps {
    /// Parse an SPS NAL unit (including its two byte header).
    pub fn parse(nal: &[u8]) -> Result<HevcSps> {
        if nal.len() < 16 {
            return Err(Error::invalid("HEVC SPS too short"));
        }
        let rbsp = unescape_rbsp(&nal[2..]);
        let mut r = BitReader::new(&rbsp);
        let mut s = HevcSps { vps_id: r.read(4)? as u8, sar: (1, 1), ..Default::default() };
        let max_sub_layers_minus1 = r.read(3)?;
        if max_sub_layers_minus1 > 6 {
            return Err(Error::invalid("bad sps_max_sub_layers"));
        }
        s.max_sub_layers = max_sub_layers_minus1 as u8 + 1;
        s.temporal_id_nesting = r.read_bit()?;
        s.general_ptl = hevc_profile_tier_level(&mut r, max_sub_layers_minus1)?;
        s.id = r.read_ue()?;
        if s.id > 15 {
            return Err(Error::invalid("bad HEVC SPS id"));
        }
        s.chroma_format_idc = r.read_ue()?;
        if s.chroma_format_idc > 3 {
            return Err(Error::invalid("bad chroma_format_idc"));
        }
        if s.chroma_format_idc == 3 {
            s.separate_colour_plane = r.read_bit()?;
        }
        let width = r.read_ue()? as usize;
        let height = r.read_ue()? as usize;
        if width == 0 || height == 0 || width > 65536 || height > 65536 {
            return Err(Error::invalid("bad HEVC picture size"));
        }
        s.width = width;
        s.height = height;
        if r.read_bit()? {
            let (l, rr, t, b) =
                (r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize);
            let (sw, sh) = match (s.chroma_format_idc, s.separate_colour_plane) {
                (1, _) => (2, 2),
                (2, _) => (2, 1),
                _ => (1, 1),
            };
            let cw = l.saturating_add(rr).saturating_mul(sw);
            let ch = t.saturating_add(b).saturating_mul(sh);
            if cw < width && ch < height {
                s.width = width - cw;
                s.height = height - ch;
            }
        }
        s.bit_depth_luma = r.read_ue()?.saturating_add(8);
        s.bit_depth_chroma = r.read_ue()?.saturating_add(8);
        s.log2_max_poc_lsb = r.read_ue()?.saturating_add(4);
        if s.log2_max_poc_lsb > 16 || s.bit_depth_luma > 16 {
            return Err(Error::invalid("bad HEVC SPS"));
        }
        let ordering_present = r.read_bit()?;
        let first = if ordering_present { 0 } else { max_sub_layers_minus1 };
        for _ in first..=max_sub_layers_minus1 {
            r.read_ue()?;
            s.num_reorder_pics = r.read_ue()?.min(16);
            r.read_ue()?;
        }
        // Everything below is only needed for the VUI: failures are not fatal.
        let log2_max_poc_lsb = s.log2_max_poc_lsb;
        let mut tail = || -> Result<()> {
            for _ in 0..6 {
                r.read_ue()?;
            }
            if r.read_bit()? && r.read_bit()? {
                hevc_skip_scaling_list(&mut r)?;
            }
            r.read(2)?; // amp, sao
            if r.read_bit()? {
                r.read(8)?;
                r.read_ue()?;
                r.read_ue()?;
                r.read(1)?;
            }
            let num_sets = r.read_ue()? as usize;
            if num_sets > 64 {
                return Err(Error::invalid("bad num_short_term_ref_pic_sets"));
            }
            let mut counts: Vec<u32> = Vec::with_capacity(num_sets);
            for i in 0..num_sets {
                let n = hevc_st_ref_pic_set(&mut r, i, &counts)?;
                counts.push(n);
            }
            if r.read_bit()? {
                let n = r.read_ue()?;
                if n > 32 {
                    return Err(Error::invalid("bad num_long_term_ref_pics_sps"));
                }
                for _ in 0..n {
                    r.read(log2_max_poc_lsb)?;
                    r.read(1)?;
                }
            }
            r.read(2)?; // temporal mvp, strong intra smoothing
            if !r.read_bit()? {
                return Ok(());
            }
            // vui_parameters()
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
                    let (w, h) = (r.read(16)?, r.read(16)?);
                    if w > 0 && h > 0 {
                        s.sar = (w, h);
                    }
                } else if let Some(&v) = TABLE.get(idc as usize) {
                    s.sar = v;
                }
            }
            if r.read_bit()? {
                r.read(1)?;
            }
            if r.read_bit()? {
                r.read(3)?;
                let full = r.read_bit()?;
                let codes = if r.read_bit()? { Some(r.read(24)?) } else { None };
                s.color = Some(ColorInfo::of_signal(full, codes));
            }
            if r.read_bit()? {
                r.read_ue()?;
                r.read_ue()?;
            }
            r.read(3)?; // neutral chroma, field_seq, frame_field_info
            if r.read_bit()? {
                for _ in 0..4 {
                    r.read_ue()?;
                }
            }
            if r.read_bit()? {
                let units = r.read(32)?;
                let scale = r.read(32)?;
                if units > 0 && scale > 0 {
                    s.timing = Some((units, scale));
                }
            }
            Ok(())
        };
        let _ = tail();
        Ok(s)
    }

    pub fn profile(&self) -> u8 {
        self.general_ptl[0] & 0x1f
    }
    pub fn level(&self) -> u8 {
        self.general_ptl[11]
    }

    pub fn pix_fmt(&self) -> Option<PixelFormat> {
        use PixelFormat::*;
        Some(match (self.chroma_format_idc, self.bit_depth_luma) {
            (0, 8) => Gray8,
            (1, 8) => Yuv420p,
            (2, 8) => Yuv422p,
            (3, 8) => Yuv444p,
            (1, 10) => Yuv420p10le,
            (2, 10) => Yuv422p10le,
            (3, 10) => Yuv444p10le,
            (1, 12) => Yuv420p12le,
            (2, 12) => Yuv422p12le,
            (3, 12) => Yuv444p12le,
            _ => return None,
        })
    }
}

/// Timing information of an HEVC VPS: (num_units_in_tick, time_scale).
pub fn hevc_vps_timing(nal: &[u8]) -> Option<(u32, u32)> {
    if nal.len() < 8 {
        return None;
    }
    let rbsp = unescape_rbsp(&nal[2..]);
    let mut r = BitReader::new(&rbsp);
    let parse = |r: &mut BitReader| -> Result<Option<(u32, u32)>> {
        r.read(4)?;
        r.read(2)?;
        r.read(6)?;
        let max_sub_layers_minus1 = r.read(3)?;
        if max_sub_layers_minus1 > 6 {
            return Ok(None);
        }
        r.read(1)?;
        r.read(16)?;
        hevc_profile_tier_level(r, max_sub_layers_minus1)?;
        let ordering_present = r.read_bit()?;
        let first = if ordering_present { 0 } else { max_sub_layers_minus1 };
        for _ in first..=max_sub_layers_minus1 {
            r.read_ue()?;
            r.read_ue()?;
            r.read_ue()?;
        }
        let max_layer_id = r.read(6)?;
        let num_layer_sets = r.read_ue()?.saturating_add(1);
        if num_layer_sets > 1024 {
            return Ok(None);
        }
        for _ in 1..num_layer_sets {
            for _ in 0..=max_layer_id {
                r.read(1)?;
            }
        }
        if !r.read_bit()? {
            return Ok(None);
        }
        let units = r.read(32)?;
        let scale = r.read(32)?;
        Ok((units > 0 && scale > 0).then_some((units, scale)))
    };
    parse(&mut r).ok().flatten()
}

/// The parts of an HEVC PPS needed to read slice segment headers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HevcPps {
    pub id: u32,
    pub sps_id: u32,
    pub dependent_slice_segments_enabled: bool,
    pub output_flag_present: bool,
    pub num_extra_slice_header_bits: u32,
}

impl HevcPps {
    pub fn parse(nal: &[u8]) -> Result<HevcPps> {
        if nal.len() < 3 {
            return Err(Error::invalid("HEVC PPS too short"));
        }
        let rbsp = unescape_rbsp(&nal[2..nal.len().min(64)]);
        let mut r = BitReader::new(&rbsp);
        let id = r.read_ue()?;
        let sps_id = r.read_ue()?;
        if id > 63 || sps_id > 15 {
            return Err(Error::invalid("bad HEVC PPS id"));
        }
        Ok(HevcPps {
            id,
            sps_id,
            dependent_slice_segments_enabled: r.read_bit()?,
            output_flag_present: r.read_bit()?,
            num_extra_slice_header_bits: r.read(3)?,
        })
    }
}

/// `slice_pic_order_cnt_lsb` of the first slice segment of a picture (`nal` starts at
/// the NAL header; a prefix is enough). `None` when the parameter sets are unknown.
pub fn hevc_slice_poc_lsb<'a>(nal: &[u8], lookup: impl Fn(u32) -> Option<(&'a HevcPps, &'a HevcSps)>) -> Option<u32> {
    let t = hevc_nal_type(nal);
    let rbsp = unescape_rbsp(nal.get(2..nal.len().min(64))?);
    let mut r = BitReader::new(&rbsp);
    let parse = |r: &mut BitReader| -> Result<Option<u32>> {
        if !r.read_bit()? {
            return Ok(None); // not the first slice segment
        }
        if hevc_is_irap(t) {
            r.read(1)?;
        }
        let pps_id = r.read_ue()?;
        let Some((pps, sps)) = lookup(pps_id) else { return Ok(None) };
        r.read(pps.num_extra_slice_header_bits)?;
        r.read_ue()?; // slice_type
        if pps.output_flag_present {
            r.read(1)?;
        }
        if sps.separate_colour_plane {
            r.read(2)?;
        }
        if t == 19 || t == 20 {
            return Ok(Some(0));
        }
        Ok(Some(r.read(sps.log2_max_poc_lsb)?))
    };
    parse(&mut r).ok().flatten()
}

/// Parsed `HEVCDecoderConfigurationRecord`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HvccConfig {
    pub nal_length_size: usize,
    /// Parameter set NAL units in record order (VPS, SPS, PPS, SEI).
    pub nals: Vec<Vec<u8>>,
}

impl HvccConfig {
    pub fn parse(hvcc: &[u8]) -> Result<HvccConfig> {
        if hvcc.len() < 23 || hvcc[0] != 1 {
            return Err(Error::invalid("not an hvcC record"));
        }
        let mut c = HvccConfig { nal_length_size: (hvcc[21] & 3) as usize + 1, nals: Vec::new() };
        let arrays = hvcc[22] as usize;
        let mut i = 23;
        for _ in 0..arrays {
            let head = hvcc.get(i..i + 3).ok_or_else(|| Error::invalid("truncated hvcC"))?;
            let count = u16::from_be_bytes([head[1], head[2]]) as usize;
            i += 3;
            for _ in 0..count {
                let l = hvcc.get(i..i + 2).ok_or_else(|| Error::invalid("truncated hvcC"))?;
                let len = u16::from_be_bytes([l[0], l[1]]) as usize;
                i += 2;
                let nal = hvcc.get(i..i + len).ok_or_else(|| Error::invalid("truncated hvcC"))?;
                c.nals.push(nal.to_vec());
                i += len;
            }
        }
        Ok(c)
    }

    /// The parameter sets with start codes.
    pub fn to_annexb(&self) -> Vec<u8> {
        let mut o = Vec::new();
        for n in &self.nals {
            o.extend_from_slice(&[0, 0, 0, 1]);
            o.extend_from_slice(n);
        }
        o
    }
}

/// Build an `hvcC` record from the VPS / SPS / PPS found in Annex B data.
pub fn build_hvcc(annexb: &[u8]) -> Option<Vec<u8>> {
    let mut sets: [Vec<&[u8]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for nal in annexb_nals(annexb) {
        let t = hevc_nal_type(nal);
        if (HEVC_NAL_VPS..=HEVC_NAL_PPS).contains(&t) && nal.len() <= u16::MAX as usize {
            let list = &mut sets[(t - HEVC_NAL_VPS) as usize];
            if !list.contains(&nal) {
                list.push(nal);
            }
        }
    }
    let sps = HevcSps::parse(sets[1].first()?).ok()?;
    if sets[2].is_empty() {
        return None;
    }
    let mut o = Vec::with_capacity(64);
    o.push(1);
    o.extend_from_slice(&sps.general_ptl);
    o.extend_from_slice(&[0xf0, 0x00]); // min_spatial_segmentation_idc
    o.push(0xfc); // parallelismType
    o.push(0xfc | sps.chroma_format_idc as u8);
    o.push(0xf8 | (sps.bit_depth_luma.saturating_sub(8) as u8 & 7));
    o.push(0xf8 | (sps.bit_depth_chroma.saturating_sub(8) as u8 & 7));
    o.extend_from_slice(&[0, 0]); // avgFrameRate
    o.push(((sps.max_sub_layers & 7) << 3) | ((sps.temporal_id_nesting as u8) << 2) | 3);
    o.push(sets.iter().filter(|s| !s.is_empty()).count() as u8);
    for (i, list) in sets.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        o.push(0x80 | (HEVC_NAL_VPS + i as u8));
        o.extend_from_slice(&(list.len() as u16).to_be_bytes());
        for nal in list {
            o.extend_from_slice(&(nal.len() as u16).to_be_bytes());
            o.extend_from_slice(nal);
        }
    }
    Some(o)
}

// ---------------------------------------------------------------------------------
// Conversions used by muxers
// ---------------------------------------------------------------------------------

fn is_param_set(codec: CodecId, nal: &[u8]) -> bool {
    match codec {
        CodecId::H264 => nal.first().is_some_and(|b| matches!(b & 0x1f, 7 | 8)),
        _ => (HEVC_NAL_VPS..=HEVC_NAL_PPS).contains(&hevc_nal_type(nal)),
    }
}

fn is_sps(codec: CodecId, nal: &[u8]) -> bool {
    match codec {
        CodecId::H264 => nal.first().is_some_and(|b| b & 0x1f == 7),
        _ => hevc_nal_type(nal) == HEVC_NAL_SPS,
    }
}

fn is_key_nal(codec: CodecId, nal: &[u8]) -> bool {
    match codec {
        CodecId::H264 => nal.first().is_some_and(|b| b & 0x1f == 5),
        _ => hevc_is_irap(hevc_nal_type(nal)),
    }
}

/// Converts H.264 / HEVC packets of either form into Annex B, inserting the parameter
/// sets in front of key frames that do not carry them (what `h264_mp4toannexb` does).
pub struct ToAnnexB {
    codec: CodecId,
    mp4_form: bool,
    nal_length_size: usize,
    /// Parameter sets with start codes.
    params: Vec<u8>,
    first: bool,
}

impl ToAnnexB {
    pub fn new(codec: CodecId, extradata: &[u8]) -> Result<ToAnnexB> {
        let mut t = ToAnnexB { codec, mp4_form: false, nal_length_size: 4, params: Vec::new(), first: true };
        if h26x::is_mp4_extradata(extradata) {
            t.mp4_form = true;
            if codec == CodecId::H264 {
                let c = AvcConfig::parse(extradata)?;
                t.nal_length_size = c.nal_length_size;
                t.params = c.to_annexb();
            } else {
                let c = HvccConfig::parse(extradata)?;
                t.nal_length_size = c.nal_length_size;
                t.params = c.to_annexb();
            }
        } else if h26x::is_annexb(extradata) {
            t.params = extradata.to_vec();
        }
        Ok(t)
    }

    /// Is the source in MP4 (length-prefixed) form?
    pub fn is_mp4_form(&self) -> bool {
        self.mp4_form
    }

    /// Convert one packet. `key` is the packet's key frame flag.
    pub fn convert(&mut self, data: &[u8], key: bool) -> Result<Vec<u8>> {
        let first = std::mem::replace(&mut self.first, false);
        if self.mp4_form {
            let nals = h26x::length_prefixed_nals(data, self.nal_length_size)?;
            let has_sps = nals.iter().any(|n| is_sps(self.codec, n));
            let has_key = nals.iter().any(|n| is_key_nal(self.codec, n));
            let mut out = Vec::with_capacity(data.len() + self.params.len() + 16);
            if self.codec == CodecId::H264 {
                // Same layout as ffmpeg's h264_mp4toannexb: the parameter sets go right in
                // front of the first IDR slice, long start codes only for the first NAL
                // of the access unit and for parameter sets.
                let mut insert = !has_sps && (has_key || first);
                if insert && !has_key {
                    out.extend_from_slice(&self.params);
                    insert = false;
                }
                for (j, n) in nals.iter().enumerate() {
                    let t = n[0] & 0x1f;
                    let mut long = j == 0 || t == 7 || t == 8;
                    if insert && t == 5 {
                        out.extend_from_slice(&self.params);
                        insert = false;
                        long = false;
                    }
                    if long {
                        out.push(0);
                    }
                    out.extend_from_slice(&[0, 0, 1]);
                    out.extend_from_slice(n);
                }
                return Ok(out);
            }
            if (has_key || key || first) && !has_sps {
                out.extend_from_slice(&self.params);
            }
            for n in nals {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(n);
            }
            Ok(out)
        } else {
            // Already Annex B: only make sure the stream starts with its parameter sets.
            if first && !self.params.is_empty() && !annexb_nals(data).iter().any(|n| is_sps(self.codec, n)) {
                let mut out = Vec::with_capacity(data.len() + self.params.len());
                out.extend_from_slice(&self.params);
                out.extend_from_slice(data);
                return Ok(out);
            }
            Ok(data.to_vec())
        }
    }
}

/// Converts H.264 / HEVC packets of either form into MP4 form (4 byte NAL lengths) and
/// provides the matching `avcC` / `hvcC` record. Used by FLV.
pub struct ToMp4Form {
    codec: CodecId,
    source_mp4: bool,
    source_length_size: usize,
    config: Option<Vec<u8>>,
    annexb_params: Vec<u8>,
}

impl ToMp4Form {
    pub fn new(codec: CodecId, extradata: &[u8]) -> Result<ToMp4Form> {
        let mut t =
            ToMp4Form { codec, source_mp4: false, source_length_size: 4, config: None, annexb_params: Vec::new() };
        if h26x::is_mp4_extradata(extradata) {
            t.source_mp4 = true;
            t.source_length_size = if codec == CodecId::H264 {
                AvcConfig::parse(extradata)?.nal_length_size
            } else {
                HvccConfig::parse(extradata)?.nal_length_size
            };
            t.config = Some(extradata.to_vec());
        } else if !extradata.is_empty() {
            t.annexb_params = extradata.to_vec();
            t.config = t.build_config(extradata);
        }
        Ok(t)
    }

    fn build_config(&self, annexb: &[u8]) -> Option<Vec<u8>> {
        match self.codec {
            CodecId::H264 => AvcConfig::from_annexb(annexb).map(|c| c.to_avcc_full()),
            _ => build_hvcc(annexb),
        }
    }

    /// The configuration record, once known. For Annex B sources without extradata it
    /// becomes available after the first key frame went through [`ToMp4Form::convert`].
    pub fn config(&self) -> Option<&[u8]> {
        self.config.as_deref()
    }

    /// Convert one packet into 4 byte length-prefixed NAL units. Parameter sets are
    /// removed from Annex B input (they live in the configuration record).
    pub fn convert(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        if self.source_mp4 {
            if self.source_length_size == 4 {
                return Ok(data.to_vec());
            }
            let mut out = Vec::with_capacity(data.len() + 16);
            for n in h26x::length_prefixed_nals(data, self.source_length_size)? {
                out.extend_from_slice(&(n.len() as u32).to_be_bytes());
                out.extend_from_slice(n);
            }
            return Ok(out);
        }
        let nals = annexb_nals(data);
        if self.config.is_none() {
            let mut all = self.annexb_params.clone();
            all.extend_from_slice(data);
            self.config = self.build_config(&all);
        }
        let mut out = Vec::with_capacity(data.len() + 16);
        for n in nals {
            if is_param_set(self.codec, n) || n.len() > u32::MAX as usize {
                continue;
            }
            // Access unit delimiters are not stored in MP4 form either.
            let aud = match self.codec {
                CodecId::H264 => n[0] & 0x1f == 9,
                _ => hevc_nal_type(n) == HEVC_NAL_AUD,
            };
            if aud {
                continue;
            }
            out.extend_from_slice(&(n.len() as u32).to_be_bytes());
            out.extend_from_slice(n);
        }
        Ok(out)
    }
}

/// Does a packet (in the form given by `extradata`) contain a key picture?
pub fn packet_is_key(codec: CodecId, data: &[u8], mp4_form: bool, nal_length_size: usize) -> bool {
    let nals = if mp4_form {
        h26x::length_prefixed_nals(data, nal_length_size).unwrap_or_default()
    } else {
        annexb_nals(data)
    };
    nals.iter().any(|n| is_key_nal(codec, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    // SPS written by x264 for 320x240 High profile, 25 fps, two reorder frames.
    const SPS: [u8; 25] = [
        0x67, 0x64, 0x00, 0x0d, 0xac, 0xd9, 0x41, 0x41, 0xfb, 0x01, 0x10, 0x00, 0x00, 0x03, 0x00, 0x10, 0x00, 0x00,
        0x03, 0x03, 0x20, 0xf1, 0x42, 0x99, 0x60,
    ];

    #[test]
    fn h264_sps_fields() {
        let s = H264Sps::parse(&SPS).unwrap();
        assert_eq!(s.profile, 100);
        assert_eq!(s.level, 13);
        assert_eq!((s.width_mbs, s.height_map_units), (20, 15));
        assert!(s.frame_mbs_only);
        assert_eq!(s.poc_type, 0);
        assert_eq!(s.pix_fmt(), Some(PixelFormat::Yuv420p));
        assert_eq!(s.timing, Some((1, 50)));
        assert_eq!(s.num_reorder_frames, Some(2));
        assert_eq!(s.reorder_depth(), 2);
        assert!(H264Sps::parse(&SPS[..4]).is_err());
        // truncated / foreign data never panics
        for len in 0..SPS.len() {
            let _ = H264Sps::parse(&SPS[..len]);
            let _ = HevcSps::parse(&SPS[..len]);
            let _ = H264Pps::parse(&SPS[..len]);
            let _ = HevcPps::parse(&SPS[..len]);
            let _ = hevc_vps_timing(&SPS[..len]);
        }
    }

    #[test]
    fn sei_scan() {
        // payload type 6 (recovery point), size 1
        assert!(h264_sei_has_recovery_point(&[0x06, 0x06, 0x01, 0x80, 0x80]));
        assert!(!h264_sei_has_recovery_point(&[0x06, 0x05, 0x01, 0x80, 0x80]));
        assert!(!h264_sei_has_recovery_point(&[0x06]));
        assert!(!h264_sei_has_recovery_point(&[]));
    }

    #[test]
    fn annexb_conversions() {
        let sps = &SPS[..];
        let pps = [0x68u8, 0xeb, 0xe3, 0xcb, 0x22, 0xc0];
        let idr = [0x65u8, 0x88, 0x84, 0x00, 0x33];
        let avcc = AvcConfig {
            profile: 100,
            compat: 0,
            level: 13,
            nal_length_size: 4,
            sps: vec![sps.to_vec()],
            pps: vec![pps.to_vec()],
        }
        .to_avcc();
        let mut lp = Vec::new();
        lp.extend_from_slice(&(idr.len() as u32).to_be_bytes());
        lp.extend_from_slice(&idr);

        let mut to = ToAnnexB::new(CodecId::H264, &avcc).unwrap();
        assert!(to.is_mp4_form());
        let out = to.convert(&lp, true).unwrap();
        let nals = annexb_nals(&out);
        assert_eq!(nals, vec![sps, &pps[..], &idr[..]]);
        // SEI first: the parameter sets are inserted in front of the IDR slice
        let mut with_sei = vec![0u8, 0, 0, 3, 0x06, 0x05, 0x80];
        with_sei.extend_from_slice(&lp);
        let out2 = to.convert(&with_sei, true).unwrap();
        assert_eq!(annexb_nals(&out2), vec![&[0x06u8, 0x05, 0x80][..], sps, &pps[..], &idr[..]]);
        assert!(
            out2.starts_with(&[0, 0, 0, 1, 0x06])
                && out2.ends_with(&[
                    0x60, 0, 0, 0, 1, 0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00, 0x33
                ])
        );
        // a non-key packet gets no parameter sets
        let p = [0u8, 0, 0, 2, 0x41, 0x9a];
        assert_eq!(to.convert(&p, false).unwrap(), [0, 0, 0, 1, 0x41, 0x9a]);
        assert!(to.convert(&[0, 0, 0, 9, 1], false).is_err());

        // and back
        let mut back = ToMp4Form::new(CodecId::H264, &[]).unwrap();
        assert!(back.config().is_none());
        let lp2 = back.convert(&out).unwrap();
        assert_eq!(lp2, lp);
        // High profile: the record built from in-band parameter sets also carries the
        // chroma format / bit depth trailer (4:2:0, 8 bit, no SPS extensions).
        let mut full = avcc.to_vec();
        full.extend_from_slice(&[0xfd, 0xf8, 0xf8, 0]);
        assert_eq!(back.config().unwrap(), &full[..]);
        assert!(packet_is_key(CodecId::H264, &lp, true, 4));
        assert!(packet_is_key(CodecId::H264, &out, false, 4));
    }
}
