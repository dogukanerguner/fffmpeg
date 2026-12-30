//! Slice header parsing (ITU-T H.264 clause 7.3.3) and the slice data loop (7.3.4).
use crate::bits::{BitReader, PADDING};
use crate::cabac::init_states;
use crate::ctx::*;
use crate::pic::{PicBuf, DONE};
use crate::ps::{Pps, Sps};
use crate::skiprun::After;
use fffmpeg_core::{Error, Result};
use std::sync::Arc;

/// One `ref_pic_list_modification` or `dec_ref_pic_marking` operation.
#[derive(Clone, Copy, Default)]
pub struct Op {
    pub op: u8,
    pub a: u32,
    pub b: u32,
}

pub const MAX_OPS: usize = 66;

pub struct SliceHeader {
    /// `first_mb_in_slice`: a macroblock address of the frame or field, or the address
    /// of a macroblock pair in a macroblock-adaptive frame.
    pub first_mb: usize,
    /// `PICT_FRAME`, or the field this slice belongs to.
    pub structure: u8,
    /// The slice is part of a macroblock-adaptive frame.
    pub mbaff: bool,
    pub slice_type: u8,
    pub pps_id: u8,
    pub frame_num: i32,
    pub idr: bool,
    pub nal_ref_idc: u8,
    pub idr_pic_id: u32,
    pub poc_lsb: i32,
    pub delta_poc_bottom: i32,
    pub delta_poc: [i32; 2],
    pub redundant_pic_cnt: u32,
    pub direct_spatial: bool,
    pub num_ref: [usize; 2],
    pub rplm: [[Op; MAX_OPS]; 2],
    pub rplm_count: [usize; 2],
    pub weight_mode: u8,
    pub luma_log2_denom: i32,
    pub chroma_log2_denom: i32,
    pub weights: [[WeightEntry; 32]; 2],
    pub long_term_reference: bool,
    pub adaptive_marking: bool,
    pub mmco: [Op; MAX_OPS],
    pub mmco_count: usize,
    pub cabac_init_idc: u8,
    pub qp: i32,
    pub deblock_idc: u8,
    pub alpha_offset: i32,
    pub beta_offset: i32,
}

fn unsupported(what: &str) -> Error {
    Error::unsupported(format!("native H.264 decoder: {what} is not supported"))
}

/// Read `first_mb_in_slice`, `slice_type` and `pic_parameter_set_id`.
pub fn peek_slice_pps(br: &mut BitReader) -> (u32, u32, u32) {
    (br.ue(), br.ue(), br.ue())
}

/// Parse a slice header. `br` must be positioned at the start of the slice RBSP.
pub fn parse_slice_header(
    br: &mut BitReader,
    nal_type: u8,
    nal_ref_idc: u8,
    sps: &Sps,
    pps: &Pps,
) -> Result<SliceHeader> {
    let bad = |m: &str| Error::invalid(format!("H.264 slice header: {m}"));
    let first_mb = br.ue() as usize;
    let st = br.ue();
    if st > 9 {
        return Err(bad("invalid slice_type"));
    }
    let slice_type = match st % 5 {
        0 => SLICE_P,
        1 => SLICE_B,
        2 => SLICE_I,
        _ => return Err(unsupported("SP / SI slices")),
    };
    let pps_id = br.ue();
    let idr = nal_type == 5;
    if idr && slice_type != SLICE_I {
        return Err(bad("non-intra slice in an IDR picture"));
    }
    let frame_num = br.read(sps.log2_max_frame_num) as i32;
    let mut structure = PICT_FRAME;
    if !sps.frame_mbs_only && br.read1() != 0 {
        structure = if br.read1() != 0 { PICT_BOTTOM } else { PICT_TOP };
    }
    let field = structure != PICT_FRAME;
    let mbaff = sps.mbaff && !field;
    let units = sps.mb_width * sps.mb_height / if field || mbaff { 2 } else { 1 };
    if first_mb >= units {
        return Err(bad("first_mb_in_slice out of range"));
    }
    let mut h = SliceHeader {
        first_mb,
        structure,
        mbaff,
        slice_type,
        pps_id: pps_id as u8,
        frame_num,
        idr,
        nal_ref_idc,
        idr_pic_id: 0,
        poc_lsb: 0,
        delta_poc_bottom: 0,
        delta_poc: [0; 2],
        redundant_pic_cnt: 0,
        direct_spatial: true,
        num_ref: [0; 2],
        rplm: [[Op::default(); MAX_OPS]; 2],
        rplm_count: [0; 2],
        weight_mode: 0,
        luma_log2_denom: 0,
        chroma_log2_denom: 0,
        weights: [[WeightEntry::default(); 32]; 2],
        long_term_reference: false,
        adaptive_marking: false,
        mmco: [Op::default(); MAX_OPS],
        mmco_count: 0,
        cabac_init_idc: 0,
        qp: 26,
        deblock_idc: 0,
        alpha_offset: 0,
        beta_offset: 0,
    };
    if idr {
        h.idr_pic_id = br.ue();
    }
    if sps.poc_type == 0 {
        h.poc_lsb = br.read(sps.log2_max_poc_lsb) as i32;
        if pps.pic_order_present && !field {
            h.delta_poc_bottom = br.se();
        }
    } else if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
        h.delta_poc[0] = br.se();
        if pps.pic_order_present && !field {
            h.delta_poc[1] = br.se();
        }
    }
    if pps.redundant_pic_cnt_present {
        h.redundant_pic_cnt = br.ue();
    }
    if slice_type == SLICE_B {
        h.direct_spatial = br.read1() != 0;
    }
    if slice_type != SLICE_I {
        h.num_ref = [pps.num_ref_idx_default[0] as usize, pps.num_ref_idx_default[1] as usize];
        if br.read1() != 0 {
            h.num_ref[0] = br.ue().saturating_add(1) as usize;
            if slice_type == SLICE_B {
                h.num_ref[1] = br.ue().saturating_add(1) as usize;
            }
        }
        if slice_type != SLICE_B {
            h.num_ref[1] = 0;
        }
        if h.num_ref[0] > 32 || h.num_ref[1] > 32 {
            return Err(bad("reference count out of range"));
        }
        // A frame has at most 16 reference frames, a field twice as many fields.
        if !field && (h.num_ref[0] > 16 || h.num_ref[1] > 16) {
            return Err(bad("reference count out of range"));
        }
        let lists = if slice_type == SLICE_B { 2 } else { 1 };
        for l in 0..lists {
            if br.read1() != 0 {
                loop {
                    let op = br.ue();
                    if op == 3 {
                        break;
                    }
                    if op > 3 || h.rplm_count[l] >= MAX_OPS || br.overrun() {
                        return Err(bad("invalid reference list modification"));
                    }
                    h.rplm[l][h.rplm_count[l]] = Op { op: op as u8, a: br.ue(), b: 0 };
                    h.rplm_count[l] += 1;
                }
            }
        }
        let explicit =
            (pps.weighted_pred && slice_type == SLICE_P) || (pps.weighted_bipred_idc == 1 && slice_type == SLICE_B);
        if explicit {
            h.weight_mode = 1;
            h.luma_log2_denom = br.ue() as i32;
            h.chroma_log2_denom = if sps.format.chroma != 0 { br.ue() as i32 } else { 0 };
            if !(0..=7).contains(&h.luma_log2_denom) || !(0..=7).contains(&h.chroma_log2_denom) {
                return Err(bad("invalid weight denominator"));
            }
            for l in 0..lists {
                for i in 0..h.num_ref[l] {
                    let w = &mut h.weights[l][i];
                    w.luma = [1 << h.luma_log2_denom, 0];
                    w.chroma = [[1 << h.chroma_log2_denom, 0]; 2];
                    w.luma_flag = br.read1() != 0;
                    // Weights and offsets are 8-bit values (the kernels rely on it);
                    // ffmpeg rejects the slice otherwise, too.
                    let pair = |br: &mut BitReader| -> Result<[i16; 2]> {
                        let v = [br.se(), br.se()];
                        if v.iter().any(|v| !(-128..=127).contains(v)) {
                            return Err(bad("prediction weight out of range"));
                        }
                        Ok([v[0] as i16, v[1] as i16])
                    };
                    if w.luma_flag {
                        w.luma = pair(br)?;
                    }
                    w.chroma_flag = sps.format.chroma != 0 && br.read1() != 0;
                    if w.chroma_flag {
                        for c in 0..2 {
                            w.chroma[c] = pair(br)?;
                        }
                    }
                    // Identity weights are the same as no weighting.
                    if w.luma == [1 << h.luma_log2_denom, 0] {
                        w.luma_flag = false;
                    }
                    if w.chroma == [[1 << h.chroma_log2_denom, 0]; 2] {
                        w.chroma_flag = false;
                    }
                }
            }
        } else if pps.weighted_bipred_idc == 2 && slice_type == SLICE_B {
            h.weight_mode = 2;
        }
    }
    if nal_ref_idc != 0 {
        if idr {
            br.skip(1);
            h.long_term_reference = br.read1() != 0;
        } else {
            h.adaptive_marking = br.read1() != 0;
            if h.adaptive_marking {
                loop {
                    let op = br.ue();
                    if op == 0 {
                        break;
                    }
                    if op > 6 || h.mmco_count >= MAX_OPS || br.overrun() {
                        return Err(bad("invalid reference marking"));
                    }
                    let mut o = Op { op: op as u8, a: 0, b: 0 };
                    if matches!(op, 1 | 3) {
                        o.a = br.ue();
                    }
                    if op == 2 {
                        o.a = br.ue();
                    }
                    if matches!(op, 3 | 6) {
                        o.b = br.ue();
                    }
                    if op == 4 {
                        o.a = br.ue();
                    }
                    h.mmco[h.mmco_count] = o;
                    h.mmco_count += 1;
                }
            }
        }
    }
    if pps.cabac && slice_type != SLICE_I {
        let idc = br.ue();
        if idc > 2 {
            return Err(bad("invalid cabac_init_idc"));
        }
        h.cabac_init_idc = idc as u8;
    }
    h.qp = pps.init_qp.saturating_add(br.se());
    if !(-sps.format.qp_offset()..=51).contains(&h.qp) {
        return Err(bad("slice QP out of range"));
    }
    if pps.deblocking_control_present {
        let idc = br.ue();
        if idc > 2 {
            return Err(bad("invalid disable_deblocking_filter_idc"));
        }
        h.deblock_idc = idc as u8;
        if idc != 1 {
            h.alpha_offset = br.se().saturating_mul(2);
            h.beta_offset = br.se().saturating_mul(2);
            if !(-12..=12).contains(&h.alpha_offset) || !(-12..=12).contains(&h.beta_offset) {
                return Err(bad("deblocking offset out of range"));
            }
        }
    }
    if br.overrun() {
        return Err(bad("truncated"));
    }
    Ok(h)
}

impl Ctx {
    /// Move to the next macroblock; deblocks the row above a completed row.
    #[inline(always)]
    fn advance(&mut self) {
        self.decoded_mbs += 1;
        self.mb_x += 1;
        self.mb_xy += 1;
        self.mb_addr += 1;
        self.mb_high = self.mb_high.max(self.mb_addr);
        if self.mb_x == self.mb_w {
            self.mb_x = 0;
            self.mb_y += 1;
            self.mb_xy = self.xy_of(0, self.mb_y);
            // Row `mb_y - 1` is complete: every row before it can be filtered now.
            while self.deblock_row + 1 < self.mb_y {
                let r = self.deblock_row;
                self.deblock_row(r);
                self.deblock_row += 1;
                self.rows_final(r);
            }
            self.slide_window();
            if self.slice_type == SLICE_B && self.mb_y < self.pic_rows {
                self.need_col_row();
            }
        }
    }

    /// Direct prediction reads the motion of the colocated macroblock row: wait for it.
    #[inline(always)]
    fn need_col_row(&mut self) {
        let need = if self.structure != PICT_FRAME {
            // Rows of the reference field; of a frame both macroblock rows of the pair.
            self.mb_y * 16 + 9
        } else if self.il {
            // The colocated macroblock may be either one of the pair.
            (self.mb_y | 1) * 16 + 1
        } else {
            self.mb_y * 16 + 1
        };
        self.need_ref(0, 1, 0, need as i32);
    }

    /// Deblock all rows not filtered yet (end of picture).
    pub fn finish_deblock(&mut self) {
        if self.mbaff {
            return self.finish_deblock_aff();
        }
        while self.deblock_row < self.pic_rows {
            let r = self.deblock_row;
            self.deblock_row(r);
            self.deblock_row += 1;
            self.rows_final(r);
        }
    }

    /// Decode the slice data. The header state, reference lists and `br` (positioned at
    /// the first bit of slice data) must be set up; `rbsp_len` is the RBSP size in bytes.
    pub fn decode_slice_data(&mut self, h: &SliceHeader, rbsp_len: usize) -> R<()> {
        self.mb_addr = h.first_mb;
        self.first_mb = h.first_mb;
        self.mb_x = h.first_mb % self.mb_w;
        self.last_qp_delta = 0;
        if self.ext {
            self.set_qp::<true>(h.qp);
        } else {
            self.set_qp::<false>(h.qp);
        }
        if h.slice_type != SLICE_B {
            // Only B slices maintain the direct flags; P slices must see them cleared.
            self.direct_cache = [0; 40];
        }
        if self.cabac_mode {
            self.br.align();
            let start = self.br.pos() / 8;
            if start >= rbsp_len {
                return Err("slice without data");
            }
            self.cabac_base = self.br.byte_ptr();
            self.cabac_len = rbsp_len - start;
            // SAFETY: the RBSP buffer is padded and outlives the slice.
            unsafe { self.cabac.init(self.cabac_base, self.cabac_len) };
            let variant = if h.slice_type == SLICE_I { 0 } else { 1 + h.cabac_init_idc as usize };
            init_states(&mut self.cabac_state, variant, h.qp, self.format.chroma == 3);
        }
        if self.mbaff {
            return self.decode_slice_data_aff(h);
        }
        self.mb_y = h.first_mb / self.mb_w;
        self.mb_xy = self.xy_of(self.mb_x, self.mb_y);
        if h.slice_type == SLICE_B && self.mb_y < self.pic_rows {
            self.need_col_row();
        }
        match (self.il, self.ext) {
            (false, false) => self.decode_slice_mbs::<false, false>(h),
            (true, false) => self.decode_slice_mbs::<true, false>(h),
            (false, true) => self.decode_slice_mbs::<false, true>(h),
            (true, true) => self.decode_slice_mbs::<true, true>(h),
        }
    }

    /// The macroblock loop of a frame of frame macroblocks or of a field picture.
    /// `IL`: the sequence allows field coding. `X`: see `Ctx::ext`.
    fn decode_slice_mbs<const IL: bool, const X: bool>(&mut self, h: &SliceHeader) -> R<()> {
        if self.cabac_mode {
            // The current macroblock is known not to be skipped.
            let mut flag_read = false;
            let mut skipped;
            loop {
                if self.mb_y >= self.pic_rows {
                    return Err("slice runs past the end of the picture");
                }
                self.find_neighbours();
                if !flag_read && h.slice_type != SLICE_I && self.cabac_skip_flag() {
                    self.decode_skip::<IL, X>();
                    skipped = true;
                } else {
                    self.decode_mb::<true, IL, X>()?;
                    skipped = false;
                }
                flag_read = false;
                self.advance();
                if self.cabac.terminate() != 0 {
                    return Ok(());
                }
                if self.cabac.overrun() {
                    return Err("slice data truncated");
                }
                if !IL && !X && skipped {
                    match self.skip_run::<true>(usize::MAX).1 {
                        After::Unread => {}
                        After::NotSkipped => flag_read = true,
                        After::EndOfSlice => return Ok(()),
                        After::Truncated => return Err("slice data truncated"),
                    }
                }
            }
        } else {
            loop {
                if h.slice_type != SLICE_I {
                    let run = self.br.ue() as usize;
                    if run > self.pic_mbs.saturating_sub(self.mb_addr) {
                        return Err("mb_skip_run out of range");
                    }
                    let mut left = run;
                    while left > 0 {
                        self.find_neighbours();
                        self.decode_skip::<IL, X>();
                        self.advance();
                        left -= 1;
                        if !IL && !X {
                            left -= self.skip_run::<false>(left).0;
                        }
                    }
                    if run > 0 && self.br.pos() >= self.stop_bit {
                        return Ok(());
                    }
                }
                if self.mb_y >= self.pic_rows {
                    return if self.br.pos() >= self.stop_bit {
                        Ok(())
                    } else {
                        Err("slice runs past the end of the picture")
                    };
                }
                self.find_neighbours();
                self.decode_mb::<false, IL, X>()?;
                self.advance();
                if self.br.pos() >= self.stop_bit {
                    return if self.br.pos() > self.stop_bit { Err("slice data truncated") } else { Ok(()) };
                }
            }
        }
    }
}

/// One slice ready for macroblock decoding: the parsed header, the data and the
/// reference lists.
pub struct SliceTask {
    pub h: SliceHeader,
    pub pps: Arc<Pps>,
    pub direct_8x8_inference: bool,
    /// The slice RBSP: `len` bytes followed by reader padding.
    pub rbsp: Vec<u8>,
    pub len: usize,
    /// Bit position of the first bit after the slice header.
    pub pos: usize,
    /// Bit position of the RBSP stop bit.
    pub stop: usize,
    pub refs: [[RefPic; 32]; 2],
    /// Reference pictures may still be decoding on other threads.
    pub concurrent: bool,
    /// Keeps the pictures in `refs` alive while another thread decodes the slice.
    pub keep: Vec<Arc<PicBuf>>,
}

// SAFETY: the raw pointers in `refs` point into pictures that `keep` (or, without
// threading, the decoder that runs the task itself) keeps alive; they are only read
// according to the access protocol of `PicBuf`.
unsafe impl Send for SliceTask {}

impl Ctx {
    /// Decode one slice into the current picture.
    pub fn run_slice(&mut self, t: &SliceTask) -> Result<()> {
        let h = &t.h;
        if h.structure != self.structure || h.mbaff != self.mbaff {
            return Err(Error::invalid("H.264: slice does not match the structure of its picture"));
        }
        if h.first_mb < self.mb_high {
            return Err(unsupported("arbitrary slice order"));
        }
        if t.rbsp.len() < t.len + PADDING {
            return Err(Error::invalid("H.264: slice outside the picture"));
        }
        self.pps = Some(t.pps.clone());
        self.cabac_mode = t.pps.cabac;
        self.direct_8x8_inference = t.direct_8x8_inference;
        self.transform_8x8_mode = t.pps.transform_8x8_mode;
        self.constrained_intra = t.pps.constrained_intra_pred;
        self.chroma_qp_offset = t.pps.chroma_qp_offset;
        self.slice_ref_count = h.num_ref;
        self.ref_count = h.num_ref;
        self.refs[0] = t.refs;
        let field = h.structure != PICT_FRAME;
        if field {
            let p = h.structure as i16 - 1;
            for r in self.refs[0].iter_mut().flatten() {
                if r.structure != PICT_FRAME && self.mb_ch == 8 {
                    r.cmv_off = 2 * (p - (r.structure as i16 - 1));
                }
            }
        }
        if self.mbaff {
            let (ls, cs) = (self.frame_ls as usize, self.frame_cs as usize);
            for p in 0..2 {
                for l in 0..2 {
                    for r in 0..(2 * h.num_ref[l]).min(32) {
                        let q = p ^ (r & 1);
                        let mut f = self.refs[0][l][r >> 1].field(q, ls, cs);
                        f.cmv_off = if self.mb_ch == 8 { 2 * (p as i16 - q as i16) } else { 0 };
                        self.refs[1 + p][l][r] = f;
                    }
                }
            }
        }
        self.ref_avail = [[[if t.concurrent { i32::MIN } else { DONE }; 32]; 2]; 3];
        self.slice_type = h.slice_type;
        self.direct_spatial = h.direct_spatial;
        self.weight_mode = h.weight_mode;
        self.luma_log2_denom = h.luma_log2_denom;
        self.chroma_log2_denom = h.chroma_log2_denom;
        self.weights = h.weights;
        if self.ext {
            // Offsets count steps of 8-bit samples.
            let up = self.format.depth - 8;
            for w in self.weights.iter_mut().flatten() {
                w.luma[1] <<= up;
                w.chroma[0][1] <<= up;
                w.chroma[1][1] <<= up;
            }
        }
        self.deblock = SliceDeblock {
            idc: h.deblock_idc,
            alpha_offset: h.alpha_offset as i8,
            beta_offset: h.beta_offset as i8,
            chroma_qp_offset: [t.pps.chroma_qp_offset[0] as i8, t.pps.chroma_qp_offset[1] as i8],
        };
        self.slices.push(self.deblock);
        self.slice_num = (self.slices.len() - 1) as u32;
        if h.slice_type == SLICE_B {
            let (n0, n1) = (h.num_ref[0], h.num_ref[1]);
            self.setup_b_slice(0, self.cur_poc, n0, n1);
            if self.mbaff {
                self.setup_b_slice(1, self.cur_field_poc[0], 2 * n0, 2 * n1);
                self.setup_b_slice(2, self.cur_field_poc[1], 2 * n0, 2 * n1);
            }
        }
        self.set_mb_structure(field, h.structure == PICT_BOTTOM);
        if self.decoded_mbs < h.first_mb << self.mbaff as usize {
            // Macroblocks are missing before this slice (lost or damaged slices).
            self.fill_missing(h.first_mb);
        }
        // SAFETY: `rbsp` holds `len` bytes followed by PADDING bytes (checked above) and
        // outlives this call.
        self.br = unsafe { BitReader::new(t.rbsp.as_ptr(), t.len) };
        self.br.set_pos(t.pos);
        self.stop_bit = t.stop;
        let r = self.decode_slice_data(h, t.len);
        self.br = BitReader::empty();
        if self.mbaff {
            self.set_mb_structure(false, false);
        }
        if r.is_err() && self.mb_xy < self.mbs {
            // The macroblock that failed may be half written: it counts as not decoded.
            self.slice_table[self.mb_xy] = u32::MAX;
        }
        r.map_err(|m| Error::invalid(format!("H.264: {m}")))
    }
}
