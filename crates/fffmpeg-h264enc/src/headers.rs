//! Parameter sets and slice headers (ITU-T H.264 clauses 7.3.2 and 7.3.3).
use crate::bits::BitWriter;
use crate::config::{Hrd, Params, Profile};
use crate::mbenc::{SLICE_B, SLICE_I, SLICE_P};

/// Sample aspect ratios with a predefined `aspect_ratio_idc` (Table E-1).
static SAR_IDC: [(i64, i64); 16] = [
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

/// Number of frames the decoder has to hold back for output reordering.
pub fn reorder_frames(p: &Params) -> u32 {
    if p.bframes == 0 {
        0
    } else if p.b_pyramid {
        2
    } else {
        1
    }
}

/// Size of the decoded picture buffer the stream needs, in frames.
pub fn dpb_frames(p: &Params) -> u32 {
    if p.bframes > 0 || p.b_headers > 0 {
        (p.refs as u32).max(2) + (p.b_pyramid || p.b_headers == 2) as u32
    } else {
        p.refs as u32
    }
}

/// Sequence parameter set RBSP.
pub fn sps(p: &Params) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(8, p.profile.idc() as u32);
    let (set0, set1) = match p.profile {
        Profile::Baseline => (1, 1),
        Profile::Main => (0, 1),
        Profile::High | Profile::High10 | Profile::High422 | Profile::High444 => (0, 0),
    };
    w.put(8, (set0 << 7) | (set1 << 6));
    w.put(8, p.level_idc as u32);
    w.ue(p.sps_id);
    if p.profile.idc() >= 100 {
        w.ue(if p.full() { 3 } else { p.mb_ch as u32 / 8 }); // chroma_format_idc
        if p.full() {
            w.put(1, 0); // separate_colour_plane_flag
        }
        w.ue(p.depth - 8); // bit_depth_luma_minus8
        w.ue(p.depth - 8); // bit_depth_chroma_minus8
        w.put(1, p.lossless as u32); // qpprime_y_zero_transform_bypass_flag
        w.put(1, 0); // seq_scaling_matrix_present_flag
    }
    w.ue(p.log2_max_frame_num() - 4);
    w.ue(p.poc_type());
    if p.poc_type() == 0 {
        w.ue(p.log2_max_poc_lsb() - 4);
    }
    w.ue(dpb_frames(p));
    w.put(1, 0); // gaps_in_frame_num_value_allowed_flag
    w.ue(p.mb_w as u32 - 1);
    w.ue(p.mb_h as u32 - 1);
    w.put(1, 1); // frame_mbs_only_flag
    w.put(1, 1); // direct_8x8_inference_flag
    let (cr, cb) = ((p.mb_w * 16 - p.width) * p.mb_cw / 16, (p.mb_h * 16 - p.height) * p.mb_ch / 16);
    if cr != 0 || cb != 0 {
        w.put(1, 1);
        w.ue(0);
        w.ue(cr as u32);
        w.ue(0);
        w.ue(cb as u32);
    } else {
        w.put(1, 0);
    }
    // ---- VUI
    w.put(1, 1);
    let sar = p.sar.reduced();
    if sar.num > 0 && sar.den > 0 {
        w.put(1, 1);
        match SAR_IDC.iter().position(|&(n, d)| n == sar.num && d == sar.den) {
            Some(i) => w.put(8, i as u32 + 1),
            None => {
                let (mut n, mut d) = (sar.num, sar.den);
                while n > 65535 || d > 65535 {
                    n = (n + 1) / 2;
                    d = (d + 1) / 2;
                }
                w.put(8, 255);
                w.put(16, n.max(1) as u32);
                w.put(16, d.max(1) as u32);
            }
        }
    } else {
        w.put(1, 0);
    }
    w.put(1, 0); // overscan_info_present_flag
    let colour = p.colour_primaries != 2 || p.transfer != 2 || p.matrix != 2;
    let codes = [p.colour_primaries as u32, p.transfer as u32, p.matrix as u32];
    // Limited range is what a stream without this syntax means (libx264 leaves it out too).
    let signal = match p.vui_signal {
        Some(s) => s.map(|(format, full, codes)| (format, full, codes.map(|c| c.map(u32::from)))),
        None => (colour || p.full_range).then_some((5, p.full_range, colour.then_some(codes))),
    };
    w.put(1, signal.is_some() as u32);
    if let Some((format, full, codes)) = signal {
        w.put(3, format as u32); // video_format (5: unspecified)
        w.put(1, full as u32);
        w.put(1, codes.is_some() as u32);
        for c in codes.into_iter().flatten() {
            w.put(8, c);
        }
    }
    w.put(1, p.vui_chroma_loc.is_some() as u32); // chroma_loc_info_present_flag
    for t in p.vui_chroma_loc.into_iter().flatten() {
        w.ue(t);
    }
    // Timing: one tick is half a frame period.
    let (mut num, mut den) = (p.fps.den.max(1) as u64, 2 * p.fps.num.max(1) as u64);
    while num > u32::MAX as u64 || den > u32::MAX as u64 {
        num = num.div_ceil(2);
        den = den.div_ceil(2);
    }
    w.put(1, 1);
    w.put(32, num as u32);
    w.put(32, den as u32);
    w.put(1, 0); // fixed_frame_rate_flag: the timestamps are the caller's
    w.put(1, (p.hrd != Hrd::None) as u32); // nal_hrd_parameters_present_flag
    if p.hrd != Hrd::None {
        w.ue(0); // cpb_cnt_minus1
        w.put(4, 0); // bit_rate_scale: units of 64 bit/s
        w.put(4, 0); // cpb_size_scale: units of 16 bits
        w.ue((p.vbv_maxrate / 64 - 1) as u32);
        w.ue((p.vbv_bufsize / 16 - 1) as u32);
        w.put(1, (p.hrd == Hrd::Cbr) as u32);
        w.put(5, 31); // initial_cpb_removal_delay_length_minus1
        w.put(5, 31); // cpb_removal_delay_length_minus1
        w.put(5, DPB_DELAY_BITS - 1); // dpb_output_delay_length_minus1
        w.put(5, 0); // time_offset_length
    }
    w.put(1, 0); // vcl_hrd_parameters_present_flag
    if p.hrd != Hrd::None {
        w.put(1, 0); // low_delay_hrd_flag
    }
    w.put(1, 0); // pic_struct_present_flag
    w.put(1, 1); // bitstream_restriction_flag
    w.put(1, 1); // motion_vectors_over_pic_boundaries_flag
    w.ue(0); // max_bytes_per_pic_denom
    w.ue(0); // max_bits_per_mb_denom
    w.ue(13); // log2_max_mv_length_horizontal
    w.ue(11); // log2_max_mv_length_vertical
    let reorder = reorder_frames(p).max(p.signal_reorder);
    w.ue(reorder);
    w.ue(dpb_frames(p).max(p.signal_dpb).max(reorder));
    w.trailing();
    w.into_bytes()
}

/// Picture parameter set RBSP.
pub fn pps(p: &Params) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.ue(p.pps_id);
    w.ue(p.sps_id);
    w.put(1, p.cabac as u32);
    w.put(1, 0); // bottom_field_pic_order_in_frame_present_flag
    w.ue(0); // num_slice_groups_minus1
    w.ue(p.refs.max(1) as u32 - 1);
    w.ue(0);
    w.put(1, p.weightp as u32); // weighted_pred_flag
    w.put(2, if p.weightb { 2 } else { 0 }); // weighted_bipred_idc: implicit
    w.se(0); // pic_init_qp_minus26
    w.se(0); // pic_init_qs_minus26
    w.se(p.chroma_qp_offset);
    w.put(1, 1); // deblocking_filter_control_present_flag
    w.put(1, 0); // constrained_intra_pred_flag
    w.put(1, 0); // redundant_pic_cnt_present_flag
    if p.t8x8 {
        w.put(1, 1); // transform_8x8_mode_flag
        w.put(1, 0); // pic_scaling_matrix_present_flag
        w.se(p.chroma_qp_offset);
    }
    w.trailing();
    w.into_bytes()
}

const DPB_DELAY_BITS: u32 = 8;

/// What the supplemental enhancement information of a picture says.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sei {
    /// A buffering period starts: `initial_cpb_removal_delay` and its offset (90 kHz).
    pub buffering: Option<[u32; 2]>,
    /// Decoding may start here; pictures are right after this many more.
    pub recovery: Option<u32>,
    /// `cpb_removal_delay` and `dpb_output_delay` in clock ticks.
    pub timing: Option<[u32; 2]>,
}

/// Supplemental enhancement information RBSP (Annex D); `None` if there is nothing to say.
pub fn sei(s: &Sei) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut message = |kind: u8, mut w: BitWriter| {
        if !w.is_aligned() {
            w.trailing();
        }
        let b = w.into_bytes();
        out.extend_from_slice(&[kind, b.len() as u8]);
        out.extend(b);
    };
    if let Some([delay, offset]) = s.buffering {
        let mut w = BitWriter::new();
        w.ue(0); // seq_parameter_set_id
        w.put(32, delay);
        w.put(32, offset);
        message(0, w);
    }
    if let Some([removal, output]) = s.timing {
        let mut w = BitWriter::new();
        w.put(32, removal);
        w.put(DPB_DELAY_BITS, output);
        message(1, w);
    }
    if let Some(n) = s.recovery {
        let mut w = BitWriter::new();
        w.ue(n); // recovery_frame_cnt
        w.put(1, 1); // exact_match_flag
        w.put(1, 0); // broken_link_flag
        w.put(2, 0); // changing_slice_group_idc
        message(6, w);
    }
    if out.is_empty() {
        return None;
    }
    out.push(0x80);
    Some(out)
}

/// The fields of a slice header that vary from picture to picture.
#[derive(Clone, Copy)]
pub struct SliceHeader {
    /// Changes to the default reference order of list 0: `abs_diff_pic_num`, signed.
    pub reorder: [i32; 16],
    pub num_reorder: u32,
    /// `difference_of_pic_nums` of the reference pictures that are not needed any more.
    pub drop: [u32; 4],
    pub num_drop: u32,
    pub slice_type: u8,
    pub idr: bool,
    pub is_ref: bool,
    pub frame_num: u32,
    pub idr_pic_id: u32,
    pub poc_lsb: u32,
    pub num_ref: [u32; 2],
    /// Explicit weights of the references of a P picture, and their denominators.
    pub weights: [crate::weight::Planes; 16],
    pub weight_denom: [u8; 2],
    pub qp: i32,
    /// 0..=2 for P / B slices with CABAC.
    pub cabac_init_idc: u32,
}

/// Write the slice header; for CABAC the writer is byte aligned afterwards.
pub fn slice_header(w: &mut BitWriter, p: &Params, h: &SliceHeader) {
    w.ue(0); // first_mb_in_slice
    w.ue(match h.slice_type {
        SLICE_P => 5,
        SLICE_B => 6,
        _ => 7,
    });
    w.ue(p.pps_id); // pic_parameter_set_id
    w.put(p.log2_max_frame_num(), h.frame_num & ((1 << p.log2_max_frame_num()) - 1));
    if h.idr {
        w.ue(h.idr_pic_id);
    }
    if p.poc_type() == 0 {
        w.put(p.log2_max_poc_lsb(), h.poc_lsb & ((1 << p.log2_max_poc_lsb()) - 1));
    }
    if h.slice_type == SLICE_B {
        w.put(1, 1); // direct_spatial_mv_pred_flag
    }
    if h.slice_type != SLICE_I {
        let default = [p.refs.max(1) as u32, 1];
        let over = h.num_ref[0] != default[0] || (h.slice_type == SLICE_B && h.num_ref[1] != default[1]);
        w.put(1, over as u32);
        if over {
            w.ue(h.num_ref[0] - 1);
            if h.slice_type == SLICE_B {
                w.ue(h.num_ref[1] - 1);
            }
        }
        w.put(1, (h.num_reorder > 0) as u32); // ref_pic_list_modification_flag_l0
        if h.num_reorder > 0 {
            for &d in &h.reorder[..h.num_reorder as usize] {
                w.ue((d > 0) as u32); // modification_of_pic_nums_idc: subtract or add
                w.ue(d.unsigned_abs() - 1);
            }
            w.ue(3);
        }
        if h.slice_type == SLICE_B {
            w.put(1, 0); // ref_pic_list_modification_flag_l1
        }
        if h.slice_type == SLICE_P && p.weightp {
            let d = h.weight_denom.map(|d| d as u32);
            w.ue(d[0]); // luma_log2_weight_denom
            w.ue(d[1]); // chroma_log2_weight_denom
            for [y, u, v] in &h.weights[..h.num_ref[0] as usize] {
                w.put(1, y.is_some() as u32); // luma_weight_l0_flag
                if let Some(y) = y {
                    w.se(y.w as i32);
                    w.se(y.o as i32);
                }
                let chroma = u.is_some() || v.is_some();
                w.put(1, chroma as u32); // chroma_weight_l0_flag
                if chroma {
                    for c in [u, v] {
                        w.se(c.map_or(1 << d[1], |c| c.w as i32));
                        w.se(c.map_or(0, |c| c.o as i32));
                    }
                }
            }
        }
    }
    if h.is_ref {
        if h.idr {
            w.put(1, 0); // no_output_of_prior_pics_flag
            w.put(1, 0); // long_term_reference_flag
        } else {
            w.put(1, (h.num_drop > 0) as u32); // adaptive_ref_pic_marking_mode_flag
            if h.num_drop > 0 {
                for &d in &h.drop[..h.num_drop as usize] {
                    w.ue(1);
                    w.ue(d - 1);
                }
                w.ue(0);
            }
        }
    }
    if p.cabac && h.slice_type != SLICE_I {
        w.ue(h.cabac_init_idc);
    }
    w.se(h.qp - 26);
    if p.deblock {
        w.ue(0);
        w.se(p.deblock_alpha);
        w.se(p.deblock_beta);
    } else {
        w.ue(1);
    }
    if p.cabac {
        w.align(true);
    }
}
