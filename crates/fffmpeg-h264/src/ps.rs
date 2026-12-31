//! Sequence and picture parameter sets (ITU-T H.264 clauses 7.3.2.1 and 7.3.2.2).
use crate::bits::BitReader;
use crate::tables::{
    norm8_class, DEFAULT_SCALING4, DEFAULT_SCALING8, LEVEL_MAX_DPB_MBS, NORM_ADJUST4, NORM_ADJUST8, ZIGZAG4, ZIGZAG8,
};
use fffmpeg_core::{ColorInfo, ColorMatrix, ColorRange, Error, Rational, Result};

/// Largest picture dimension accepted, in macroblocks (8192 pixels).
const MAX_MBS_DIM: u32 = 512;

/// Scaling lists in zig-zag order, as transmitted.
#[derive(Clone, PartialEq, Eq)]
pub struct ScalingLists {
    pub l4: [[u8; 16]; 6],
    /// Intra and inter lists of Y, then (4:4:4 only) of Cb and Cr.
    pub l8: [[u8; 64]; 6],
}

/// Quantiser steps the dequantisation tables have room for: 52, 6 for every bit of
/// depth above 8 (up to 14), and the 3 that chroma DC of 4:2:2 adds.
pub const QPS: usize = 92;

/// How the samples of a sequence are coded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Format {
    /// Bits per sample, of luma and chroma alike.
    pub depth: u8,
    /// `chroma_format_idc`: 0 monochrome, 1 4:2:0, 2 4:2:2, 3 4:4:4.
    pub chroma: u8,
    /// 4:4:4 with green, blue and red instead of luma and chroma.
    pub rgb: bool,
    /// Macroblocks with the lowest quantiser are lossless: their levels are the residual itself.
    pub bypass: bool,
}

impl Format {
    pub const YUV420P8: Format = Format { depth: 8, chroma: 1, rgb: false, bypass: false };

    /// Anything but 8-bit 4:2:0 without lossless macroblocks, the format with a decoding path of its own.
    pub fn ext(&self) -> bool {
        *self != Format::YUV420P8
    }

    /// A sample takes `1 << px` bytes.
    pub fn px(&self) -> u32 {
        (self.depth > 8) as u32
    }

    /// Eight (or four) samples of half the maximum.
    pub fn gray(&self) -> u64 {
        if self.depth > 8 {
            0x0001_0001_0001_0001 << (self.depth - 1)
        } else {
            0x8080_8080_8080_8080
        }
    }

    /// Offset between the QP of the syntax and the one of the dequantiser.
    pub fn qp_offset(&self) -> i32 {
        6 * (self.depth as i32 - 8)
    }

    /// Size of the chroma block of a macroblock as it is stored. Monochrome pictures get
    /// 4:2:0 planes without content, as in ffmpeg.
    pub fn mb_chroma(&self) -> (usize, usize) {
        match self.chroma {
            2 => (8, 16),
            3 => (16, 16),
            _ => (8, 8),
        }
    }
}

impl ScalingLists {
    pub fn flat() -> ScalingLists {
        ScalingLists { l4: [[16; 16]; 6], l8: [[16; 64]; 6] }
    }
}

#[derive(Clone, PartialEq)]
pub struct Sps {
    pub id: u8,
    pub profile_idc: u8,
    pub level_idc: u8,
    pub format: Format,
    pub scaling_present: bool,
    pub scaling: ScalingLists,
    pub log2_max_frame_num: u32,
    pub poc_type: u8,
    pub log2_max_poc_lsb: u32,
    pub delta_pic_order_always_zero: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom: i32,
    pub ref_frame_offsets: Vec<i32>,
    pub max_num_ref_frames: u32,
    pub gaps_allowed: bool,
    pub mb_width: usize,
    /// Height of a frame in macroblocks (also for field / MBAFF coding).
    pub mb_height: usize,
    /// Every picture is a frame of frame macroblocks (no field pictures, no MBAFF).
    pub frame_mbs_only: bool,
    /// Frames are coded with macroblock-adaptive frame/field decoding.
    pub mbaff: bool,
    pub direct_8x8_inference: bool,
    /// Cropping in luma samples: left, right, top, bottom.
    pub crop: [usize; 4],
    pub sar: Rational,
    pub color: ColorInfo,
    /// The same as it is written: `video_format`, `video_full_range_flag` and, if given, the
    /// codes of primaries, transfer and matrix.
    pub signal: Option<(u8, bool, Option<[u8; 3]>)>,
    /// A sample aspect ratio is given (`sar` is 1:1 otherwise).
    pub sar_present: bool,
    /// `chroma_sample_loc_type_top_field` and `..._bottom_field`.
    pub chroma_loc: Option<[u32; 2]>,
    pub bitstream_restriction: bool,
    pub num_reorder_frames: u32,
    pub max_dec_frame_buffering: u32,
    /// Bits in front of `vui_parameters_present_flag`, and of `bitstream_restriction_flag` if the
    /// set gets that far.
    pub vui_at: usize,
    pub restriction_at: Option<usize>,
}

impl Sps {
    pub fn width(&self) -> usize {
        self.mb_width * 16 - self.crop[0] - self.crop[1]
    }

    pub fn height(&self) -> usize {
        self.mb_height * 16 - self.crop[2] - self.crop[3]
    }

    /// Decoded picture buffer size in frames implied by the level (clause A.3.1).
    pub fn level_dpb_frames(&self) -> u32 {
        let mbs = (self.mb_width * self.mb_height) as u32;
        let max = LEVEL_MAX_DPB_MBS.iter().find(|l| l.0 == self.level_idc).map_or(696320, |l| l.1);
        (max / mbs.max(1)).clamp(1, 16)
    }
}

fn parse_scaling_list(br: &mut BitReader, out: &mut [u8], fallback: &[u8], default: &[u8]) {
    if br.read1() == 0 {
        out.copy_from_slice(fallback);
        return;
    }
    let (mut last, mut next) = (8i32, 8i32);
    for j in 0..out.len() {
        if next != 0 {
            let delta = br.se();
            next = last.wrapping_add(delta) & 0xff;
            if j == 0 && next == 0 {
                out.copy_from_slice(default);
                return;
            }
        }
        if next != 0 {
            last = next;
        }
        out[j] = last as u8;
    }
}

/// Parse `seq_scaling_matrix` / `pic_scaling_matrix`. `fallback` is the SPS level matrix
/// when parsing a PPS (fall-back rule set B), `None` for an SPS (rule set A).
/// `n8`: number of lists for 8x8 blocks in the stream (0, 2 or 6).
fn parse_scaling_matrix(br: &mut BitReader, n8: usize, fallback: Option<&ScalingLists>) -> ScalingLists {
    let mut s = ScalingLists::flat();
    let fb4 = |i: usize| match fallback {
        Some(f) => f.l4[i],
        None => DEFAULT_SCALING4[i / 3],
    };
    for i in 0..6 {
        let fb = if i % 3 == 0 { fb4(i) } else { s.l4[i - 1] };
        let mut out = [0u8; 16];
        parse_scaling_list(br, &mut out, &fb, &DEFAULT_SCALING4[i / 3]);
        s.l4[i] = out;
    }
    for i in 0..6 {
        let fb = match fallback {
            _ if i >= 2 => s.l8[i - 2],
            Some(f) => f.l8[i],
            None => DEFAULT_SCALING8[i],
        };
        if i < n8 {
            let mut out = [0u8; 64];
            parse_scaling_list(br, &mut out, &fb, &DEFAULT_SCALING8[i & 1]);
            s.l8[i] = out;
        } else {
            s.l8[i] = fb;
        }
    }
    s
}

static SAR_TABLE: [(u16, u16); 17] = [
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

fn skip_hrd(br: &mut BitReader) -> Result<()> {
    let cpb_cnt = br.ue().saturating_add(1);
    if cpb_cnt > 32 {
        return Err(Error::invalid("H.264 SPS: invalid cpb_cnt"));
    }
    br.skip(8);
    for _ in 0..cpb_cnt {
        br.ue();
        br.ue();
        br.skip(1);
    }
    br.skip(20);
    Ok(())
}

fn unsupported(what: &str) -> Error {
    Error::unsupported(format!("native H.264 decoder: {what} is not supported"))
}

/// Parse an SPS from its RBSP (NAL header removed, emulation prevention removed).
///
/// # Safety contract
/// `br` must have been created over a padded buffer (see [`BitReader::new`]).
pub fn parse_sps(br: &mut BitReader) -> Result<Sps> {
    let profile_idc = br.read(8) as u8;
    br.skip(8);
    let level_idc = br.read(8) as u8;
    let id = br.ue();
    if id > 31 {
        return Err(Error::invalid("H.264 SPS: invalid id"));
    }
    let mut scaling_present = false;
    let mut scaling = ScalingLists::flat();
    let mut format = Format::YUV420P8;
    if matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        let chroma_format_idc = br.ue();
        let separate_planes = chroma_format_idc == 3 && br.read1() != 0;
        let depth_luma = br.ue().saturating_add(8);
        let depth_chroma = br.ue().saturating_add(8);
        let bypass = br.read1();
        if chroma_format_idc > 3 || depth_luma > 14 || depth_chroma > 14 {
            return Err(Error::invalid("H.264 SPS: invalid sample format"));
        }
        if separate_planes {
            return Err(unsupported("4:4:4 with separately coded colour planes"));
        }
        if chroma_format_idc != 0 && depth_luma != depth_chroma {
            return Err(unsupported("a different bit depth of luma and chroma"));
        }
        if !matches!(depth_luma, 8 | 10 | 12) {
            return Err(unsupported("a bit depth other than 8, 10 or 12"));
        }
        format = Format { depth: depth_luma as u8, chroma: chroma_format_idc as u8, rgb: false, bypass: bypass != 0 };
        scaling_present = br.read1() != 0;
        if scaling_present {
            scaling = parse_scaling_matrix(br, if chroma_format_idc == 3 { 6 } else { 2 }, None);
        }
    }
    let log2_max_frame_num = br.ue().saturating_add(4);
    if log2_max_frame_num > 16 {
        return Err(Error::invalid("H.264 SPS: invalid log2_max_frame_num"));
    }
    let poc_type = br.ue();
    let mut log2_max_poc_lsb = 4;
    let mut delta_pic_order_always_zero = false;
    let (mut offset_for_non_ref_pic, mut offset_for_top_to_bottom) = (0, 0);
    let mut ref_frame_offsets = Vec::new();
    match poc_type {
        0 => {
            log2_max_poc_lsb = br.ue().saturating_add(4);
            if log2_max_poc_lsb > 16 {
                return Err(Error::invalid("H.264 SPS: invalid log2_max_pic_order_cnt_lsb"));
            }
        }
        1 => {
            delta_pic_order_always_zero = br.read1() != 0;
            offset_for_non_ref_pic = br.se();
            offset_for_top_to_bottom = br.se();
            let n = br.ue();
            if n > 255 {
                return Err(Error::invalid("H.264 SPS: invalid POC cycle length"));
            }
            ref_frame_offsets = (0..n).map(|_| br.se()).collect();
        }
        2 => {}
        _ => return Err(Error::invalid("H.264 SPS: invalid pic_order_cnt_type")),
    }
    let max_num_ref_frames = br.ue();
    if max_num_ref_frames > 16 {
        return Err(Error::invalid("H.264 SPS: too many reference frames"));
    }
    let gaps_allowed = br.read1() != 0;
    let mb_width = br.ue().saturating_add(1);
    let map_height = br.ue().saturating_add(1);
    let frame_mbs_only = br.read1() != 0;
    let mbaff = !frame_mbs_only && br.read1() != 0;
    // The syntax element counts map units: frames, or fields of an interlaced sequence.
    let mb_height = if frame_mbs_only { map_height } else { map_height.saturating_mul(2) };
    if mb_width > MAX_MBS_DIM || mb_height > MAX_MBS_DIM {
        return Err(Error::invalid("H.264 SPS: picture size out of range"));
    }
    let direct_8x8_inference = br.read1() != 0;
    if !frame_mbs_only && !direct_8x8_inference {
        return Err(Error::invalid("H.264 SPS: interlaced coding without direct_8x8_inference"));
    }
    let mut crop = [0usize; 4];
    if br.read1() != 0 {
        let (ux, uy) = ([1, 2, 2, 1][format.chroma as usize], if format.chroma == 1 { 2 } else { 1 });
        let uy = if frame_mbs_only { uy } else { 2 * uy };
        let unit = [ux, ux, uy, uy];
        for (c, u) in crop.iter_mut().zip(unit) {
            *c = (br.ue() as usize).saturating_mul(u);
        }
    }
    let (w, h) = (mb_width as usize * 16, mb_height as usize * 16);
    if crop[0].saturating_add(crop[1]) >= w || crop[2].saturating_add(crop[3]) >= h {
        // Same policy as other decoders: nonsensical cropping is ignored.
        crop = [0; 4];
    }

    let mut sar = Rational::new(1, 1);
    let mut color = ColorInfo::UNSPECIFIED;
    let mut signal = None;
    let mut sar_present = false;
    let mut chroma_loc = None;
    let mut bitstream_restriction = false;
    let mut num_reorder_frames = 0;
    let mut max_dec_frame_buffering = 0;
    let vui_at = br.pos();
    let mut restriction_at = None;
    if br.read1() != 0 {
        // VUI
        if br.read1() != 0 {
            let idc = br.read(8) as usize;
            sar_present = idc != 0;
            if idc == 255 {
                let (n, d) = (br.read(16), br.read(16));
                if n != 0 && d != 0 {
                    sar = Rational::new(n as i64, d as i64);
                }
            } else if (1..SAR_TABLE.len()).contains(&idc) {
                sar = Rational::new(SAR_TABLE[idc].0 as i64, SAR_TABLE[idc].1 as i64);
            }
        }
        if br.read1() != 0 {
            br.skip(1);
        }
        if br.read1() != 0 {
            let video_format = br.read(3) as u8;
            let full = br.read1() != 0;
            color.range = if full { ColorRange::Full } else { ColorRange::Limited };
            let mut codes = None;
            if br.read1() != 0 {
                color.primaries = br.read(8) as u8;
                color.transfer = br.read(8) as u8;
                let matrix = br.read(8);
                codes = Some([color.primaries, color.transfer, matrix as u8]);
                format.rgb = matrix == 0 && format.chroma == 3;
                color.matrix = match matrix {
                    1 => ColorMatrix::Bt709,
                    5 => ColorMatrix::Bt601,
                    6 => ColorMatrix::Smpte170m,
                    9 | 10 => ColorMatrix::Bt2020,
                    _ => ColorMatrix::Unspecified,
                };
            }
            signal = Some((video_format, full, codes));
        }
        if br.read1() != 0 {
            chroma_loc = Some([br.ue(), br.ue()]);
        }
        if br.read1() != 0 {
            br.skip(32);
            br.skip(32);
            br.skip(1);
        }
        let nal_hrd = br.read1() != 0;
        if nal_hrd {
            skip_hrd(br)?;
        }
        let vcl_hrd = br.read1() != 0;
        if vcl_hrd {
            skip_hrd(br)?;
        }
        if nal_hrd || vcl_hrd {
            br.skip(1);
        }
        br.skip(1);
        restriction_at = (!br.overrun()).then(|| br.pos());
        // A truncated VUI is common in the wild; only trust the restriction when it is there.
        if !br.overrun() && br.read1() != 0 {
            br.skip(1);
            br.ue();
            br.ue();
            br.ue();
            br.ue();
            let reorder = br.ue();
            let buffering = br.ue();
            if !br.overrun() && reorder <= 16 && buffering <= 16 {
                bitstream_restriction = true;
                num_reorder_frames = reorder;
                max_dec_frame_buffering = buffering;
            }
        }
    } else if br.overrun() {
        return Err(Error::invalid("H.264 SPS: truncated"));
    }

    Ok(Sps {
        id: id as u8,
        profile_idc,
        level_idc,
        format,
        scaling_present,
        scaling,
        log2_max_frame_num,
        poc_type: poc_type as u8,
        log2_max_poc_lsb,
        delta_pic_order_always_zero,
        offset_for_non_ref_pic,
        offset_for_top_to_bottom,
        ref_frame_offsets,
        max_num_ref_frames,
        gaps_allowed,
        mb_width: mb_width as usize,
        mb_height: mb_height as usize,
        frame_mbs_only,
        mbaff,
        direct_8x8_inference,
        crop,
        sar,
        color,
        signal,
        sar_present,
        chroma_loc,
        bitstream_restriction,
        num_reorder_frames,
        max_dec_frame_buffering,
        vui_at,
        restriction_at,
    })
}

pub struct Pps {
    pub id: u8,
    pub sps_id: u8,
    pub cabac: bool,
    pub pic_order_present: bool,
    pub num_ref_idx_default: [u32; 2],
    pub weighted_pred: bool,
    pub weighted_bipred_idc: u8,
    pub init_qp: i32,
    pub chroma_qp_offset: [i32; 2],
    pub deblocking_control_present: bool,
    pub constrained_intra_pred: bool,
    pub redundant_pic_cnt_present: bool,
    pub transform_8x8_mode: bool,
    /// Dequantisation factors `[list][qp][raster index]`, already shifted by `qp / 6 + 2`
    /// so that a coefficient is `(level * factor + 32) >> 6`. `qp` includes the offset of
    /// the bit depth; the six lists are intra Y, Cb, Cr, inter Y, Cb, Cr.
    pub dequant4: Box<[[[i32; 16]; QPS]]>,
    /// Same for 8x8 blocks, shifted by `qp / 6`: intra and inter Y, then in 4:4:4 those
    /// of Cb and Cr.
    pub dequant8: Box<[[[i32; 64]; QPS]]>,
}

type Dequant<const N: usize> = Box<[[[i32; N]; QPS]]>;

fn build_dequant(s: &ScalingLists, f: Format) -> (Dequant<16>, Dequant<64>) {
    let qps = 52 + f.qp_offset() as usize + if f.chroma == 2 { 3 } else { 0 };
    let lists8 = if f.chroma == 3 { 6 } else { 2 };
    let mut d4 = vec![[[0i32; 16]; QPS]; 6].into_boxed_slice();
    let mut d8 = vec![[[0i32; 64]; QPS]; lists8].into_boxed_slice();
    for l in 0..6 {
        if l > 0 && s.l4[l] == s.l4[l - 1] {
            d4[l] = d4[l - 1];
            continue;
        }
        for qp in 0..qps {
            for k in 0..16 {
                let pos = ZIGZAG4[k] as usize;
                let (i, j) = (pos / 4, pos % 4);
                let class = if i % 2 == 0 && j % 2 == 0 {
                    0
                } else if i % 2 == 1 && j % 2 == 1 {
                    1
                } else {
                    2
                };
                d4[l][qp][j * 4 + i] = (s.l4[l][k] as i32 * NORM_ADJUST4[qp % 6][class] as i32) << (qp / 6 + 2);
            }
        }
    }
    for l in 0..lists8 {
        if l > 0 && s.l8[l] == s.l8[l - 1] {
            d8[l] = d8[l - 1];
            continue;
        }
        for qp in 0..qps {
            for k in 0..64 {
                let pos = ZIGZAG8[k] as usize;
                let class = norm8_class(pos / 8, pos % 8);
                d8[l][qp][(pos % 8) * 8 + pos / 8] =
                    (s.l8[l][k] as i32 * NORM_ADJUST8[qp % 6][class] as i32) << (qp / 6);
            }
        }
    }
    (d4, d8)
}

/// Parse a PPS from its RBSP. `sps_of` looks up the referenced SPS.
pub fn parse_pps<'a>(br: &mut BitReader, stop_bit: usize, sps_of: impl Fn(u8) -> Option<&'a Sps>) -> Result<Pps> {
    let id = br.ue();
    let sps_id = br.ue();
    if id > 255 || sps_id > 31 {
        return Err(Error::invalid("H.264 PPS: invalid id"));
    }
    let sps = sps_of(sps_id as u8).ok_or_else(|| Error::invalid("H.264 PPS refers to a missing SPS"))?;
    let cabac = br.read1() != 0;
    let pic_order_present = br.read1() != 0;
    if br.ue() != 0 {
        return Err(unsupported("flexible macroblock ordering (slice groups)"));
    }
    let num_ref_idx_default = [br.ue().saturating_add(1), br.ue().saturating_add(1)];
    if num_ref_idx_default[0] > 32 || num_ref_idx_default[1] > 32 {
        return Err(Error::invalid("H.264 PPS: invalid reference count"));
    }
    let weighted_pred = br.read1() != 0;
    let weighted_bipred_idc = br.read(2) as u8;
    let init_qp = br.se().saturating_add(26);
    br.se();
    let cb_offset = br.se();
    let deblocking_control_present = br.read1() != 0;
    let constrained_intra_pred = br.read1() != 0;
    let redundant_pic_cnt_present = br.read1() != 0;
    if br.overrun()
        || weighted_bipred_idc == 3
        || !(-sps.format.qp_offset()..=51).contains(&init_qp)
        || !(-12..=12).contains(&cb_offset)
    {
        return Err(Error::invalid("H.264 PPS: invalid syntax"));
    }
    let mut transform_8x8_mode = false;
    let mut scaling = sps.scaling.clone();
    let mut cr_offset = cb_offset;
    if br.pos() < stop_bit {
        transform_8x8_mode = br.read1() != 0;
        if br.read1() != 0 {
            let fallback = if sps.scaling_present { Some(&sps.scaling) } else { None };
            let n8 = match (transform_8x8_mode, sps.format.chroma) {
                (false, _) => 0,
                (true, 3) => 6,
                _ => 2,
            };
            scaling = parse_scaling_matrix(br, n8, fallback);
        }
        cr_offset = br.se();
        if br.overrun() || !(-12..=12).contains(&cr_offset) {
            return Err(Error::invalid("H.264 PPS: invalid syntax"));
        }
    }
    let (dequant4, dequant8) = build_dequant(&scaling, sps.format);
    Ok(Pps {
        id: id as u8,
        sps_id: sps_id as u8,
        cabac,
        pic_order_present,
        num_ref_idx_default,
        weighted_pred,
        weighted_bipred_idc,
        init_qp,
        chroma_qp_offset: [cb_offset, cr_offset],
        deblocking_control_present,
        constrained_intra_pred,
        redundant_pic_cnt_present,
        transform_8x8_mode,
        dequant4,
        dequant8,
    })
}
