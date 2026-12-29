//! Slice segment header (H.265 clause 7.3.6).
use crate::ps::{Pps, ShortTermRps, Sps};
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceType {
    B,
    P,
    I,
}

/// Weights of one reference picture: (weight, offset) for Y, Cb, Cr; offsets at the bit depth.
pub type Weights = [(i32, i32); 3];

#[derive(Clone, Debug)]
pub struct SliceHeader {
    pub first_in_pic: bool,
    pub no_output_of_prior_pics: bool,
    pub pps_id: u8,
    pub dependent: bool,
    /// Address of the segment in CTBs (raster scan), and of the slice it belongs to.
    pub segment_addr: usize,
    pub slice_addr: usize,
    pub kind: SliceType,
    pub pic_output: bool,
    pub poc_lsb: u32,
    pub st_rps: ShortTermRps,
    /// Long-term pictures: POC (or its low bits), whether all bits are given, used by this one.
    pub lt_refs: Vec<(i32, bool, bool)>,
    pub temporal_mvp: bool,
    pub sao: [bool; 2],
    pub num_refs: [usize; 2],
    pub list_entries: [Option<Vec<u8>>; 2],
    pub mvd_l1_zero: bool,
    pub cabac_init_flag: bool,
    pub collocated_list: usize,
    pub collocated_ref: usize,
    /// log2 of the weights' denominator: luma, chroma.
    pub weight_shift: [u32; 2],
    pub weights: Option<[Vec<Weights>; 2]>,
    pub max_merge: usize,
    pub qp: i32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    /// Coding units may choose an offset from the list of the PPS.
    pub cu_chroma_qp_offset: bool,
    pub deblocking_disabled: bool,
    pub beta_offset: i32,
    pub tc_offset: i32,
    pub loop_filter_across: bool,
    /// Sizes of the substreams but the last, as they are in the NAL unit.
    pub entry_points: Vec<usize>,
    /// Where the data begins, in bytes from the start of the RBSP given.
    pub data_offset: usize,
}

fn invalid(what: &str) -> Error {
    Error::invalid(format!("hevc: {what}"))
}

fn ue(r: &mut BitReader, max: u32, what: &str) -> Result<u32> {
    let v = r.read_ue()?;
    if v > max {
        return Err(invalid(what));
    }
    Ok(v)
}

fn se(r: &mut BitReader, min: i32, max: i32, what: &str) -> Result<i32> {
    let v = r.read_se()?;
    if v < min || v > max {
        return Err(invalid(what));
    }
    Ok(v)
}

fn ceil_log2(n: usize) -> u32 {
    n.next_power_of_two().trailing_zeros()
}

pub fn is_irap(nal_type: u8) -> bool {
    (16..=23).contains(&nal_type)
}

pub fn is_idr(nal_type: u8) -> bool {
    matches!(nal_type, 19 | 20)
}

impl SliceHeader {
    /// The first fields, which say what the rest needs: first segment, output of prior pictures
    /// and PPS id.
    pub fn start(r: &mut BitReader, nal_type: u8) -> Result<(bool, bool, u8)> {
        let first = r.read_bit()?;
        let no_output = is_irap(nal_type) && r.read_bit()?;
        Ok((first, no_output, ue(r, 63, "PPS id")? as u8))
    }

    /// `data`: the RBSP behind the NAL unit header; `prev`: the header a dependent segment
    /// continues.
    pub fn parse(data: &[u8], nal_type: u8, sps: &Sps, pps: &Pps, prev: Option<&SliceHeader>) -> Result<SliceHeader> {
        let r = &mut BitReader::new(data);
        let (first, no_output, pps_id) = SliceHeader::start(r, nal_type)?;
        let mut dependent = false;
        let mut addr = 0;
        if !first {
            dependent = pps.dependent_slices && r.read_bit()?;
            addr = r.read(ceil_log2(sps.ctb_w * sps.ctb_h))? as usize;
            if addr == 0 || addr >= sps.ctb_w * sps.ctb_h {
                return Err(invalid("slice address"));
            }
        }
        let mut h = if dependent {
            let mut h = prev.ok_or_else(|| invalid("dependent slice without the slice before it"))?.clone();
            h.first_in_pic = false;
            h.dependent = true;
            h.segment_addr = addr;
            h.entry_points.clear();
            h
        } else {
            Self::independent(r, nal_type, sps, pps, addr)?
        };
        (h.first_in_pic, h.no_output_of_prior_pics, h.pps_id) = (first, no_output, pps_id);
        if pps.tiles || pps.entropy_sync {
            let n = ue(r, (sps.ctb_w * sps.ctb_h) as u32, "entry points")? as usize;
            if n > 0 {
                let bits = ue(r, 31, "entry point size")? + 1;
                if r.bits_left() < n * bits as usize {
                    return Err(invalid("entry points"));
                }
                for _ in 0..n {
                    h.entry_points.push(r.read(bits)? as usize + 1);
                }
            }
        }
        if pps.slice_header_extension {
            let n = ue(r, 256, "slice header extension")? as usize;
            r.skip(8 * n);
        }
        // byte_alignment(): a one and zeros
        r.read_bit()?;
        r.align();
        h.data_offset = r.position() / 8;
        if h.data_offset >= data.len() {
            return Err(invalid("slice without data"));
        }
        Ok(h)
    }

    fn independent(r: &mut BitReader, nal_type: u8, sps: &Sps, pps: &Pps, addr: usize) -> Result<SliceHeader> {
        r.skip(pps.num_extra_slice_header_bits as usize);
        let kind = match ue(r, 2, "slice type")? {
            0 => SliceType::B,
            1 => SliceType::P,
            _ => SliceType::I,
        };
        let mut h = SliceHeader {
            first_in_pic: false,
            no_output_of_prior_pics: false,
            pps_id: 0,
            dependent: false,
            segment_addr: addr,
            slice_addr: addr,
            kind,
            pic_output: true,
            poc_lsb: 0,
            st_rps: ShortTermRps::default(),
            lt_refs: Vec::new(),
            temporal_mvp: false,
            sao: [false; 2],
            num_refs: [0; 2],
            list_entries: [None, None],
            mvd_l1_zero: false,
            cabac_init_flag: false,
            collocated_list: 0,
            collocated_ref: 0,
            weight_shift: [0; 2],
            weights: None,
            max_merge: 5,
            qp: 0,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            cu_chroma_qp_offset: false,
            deblocking_disabled: pps.deblocking_disabled,
            beta_offset: pps.beta_offset,
            tc_offset: pps.tc_offset,
            loop_filter_across: pps.loop_filter_across_slices,
            entry_points: Vec::new(),
            data_offset: 0,
        };
        if pps.output_flag_present {
            h.pic_output = r.read_bit()?;
        }
        if !is_idr(nal_type) {
            h.poc_lsb = r.read(sps.log2_max_poc_lsb)?;
            if !r.read_bit()? {
                h.st_rps = ShortTermRps::parse(r, sps.st_rps.len(), &sps.st_rps, true)?;
            } else {
                let n = sps.st_rps.len();
                let idx = if n > 1 { r.read(ceil_log2(n))? as usize } else { 0 };
                h.st_rps = sps.st_rps.get(idx).ok_or_else(|| invalid("reference picture set"))?.clone();
            }
            if sps.long_term_present {
                h.long_term(r, sps)?;
            }
            if sps.temporal_mvp {
                h.temporal_mvp = r.read_bit()?;
            }
        }
        if sps.sao {
            h.sao = [r.read_bit()?, sps.chroma_format_idc != 0 && r.read_bit()?];
        }
        if kind != SliceType::I {
            h.inter(r, sps, pps)?;
        }
        h.qp = pps.init_qp + se(r, -100, 100, "slice QP")?;
        if h.qp < -6 * (sps.bit_depth_luma as i32 - 8) || h.qp > 51 {
            return Err(invalid("slice QP"));
        }
        if pps.slice_chroma_qp_offsets {
            h.cb_qp_offset = se(r, -12, 12, "chroma QP offset")?;
            h.cr_qp_offset = se(r, -12, 12, "chroma QP offset")?;
        }
        h.cu_chroma_qp_offset = !pps.chroma_qp_offsets.is_empty() && r.read_bit()?;
        if pps.deblocking_override && r.read_bit()? {
            h.deblocking_disabled = r.read_bit()?;
            if !h.deblocking_disabled {
                h.beta_offset = 2 * se(r, -6, 6, "deblocking offset")?;
                h.tc_offset = 2 * se(r, -6, 6, "deblocking offset")?;
            }
        }
        if pps.loop_filter_across_slices && (h.sao[0] || h.sao[1] || !h.deblocking_disabled) {
            h.loop_filter_across = r.read_bit()?;
        }
        Ok(h)
    }

    fn long_term(&mut self, r: &mut BitReader, sps: &Sps) -> Result<()> {
        let known = sps.lt_ref_pics.len();
        let from_sps = if known > 0 { ue(r, known as u32, "long-term pictures")? as usize } else { 0 };
        let n = from_sps + ue(r, 32, "long-term pictures")? as usize;
        if n + self.st_rps.len() > 16 {
            return Err(invalid("too many reference pictures"));
        }
        let max_lsb = 1i64 << sps.log2_max_poc_lsb;
        let mut cycles = 0i64;
        for i in 0..n {
            let (lsb, used) = if i < from_sps {
                sps.lt_ref_pics[if known > 1 { r.read(ceil_log2(known))? as usize } else { 0 }.min(known - 1)]
            } else {
                (r.read(sps.log2_max_poc_lsb)?, r.read_bit()?)
            };
            let msb_present = r.read_bit()?;
            // the cycles count on from picture to picture within either group
            if i == 0 || i == from_sps {
                cycles = 0;
            }
            if msb_present {
                cycles += r.read_ue()? as i64;
            }
            // relative to the POC of the current picture without its low bits (added later)
            let poc = lsb as i64 - if msb_present { cycles * max_lsb } else { 0 };
            self.lt_refs.push((i32::try_from(poc).map_err(|_| invalid("long-term picture"))?, msb_present, used));
        }
        Ok(())
    }

    /// Pictures the current one may refer to (`NumPicTotalCurr`).
    pub fn pics_total(&self) -> usize {
        let used = |l: &[(i32, bool)]| l.iter().filter(|p| p.1).count();
        used(&self.st_rps.before) + used(&self.st_rps.after) + self.lt_refs.iter().filter(|p| p.2).count()
    }

    fn inter(&mut self, r: &mut BitReader, sps: &Sps, pps: &Pps) -> Result<()> {
        let b = self.kind == SliceType::B;
        self.num_refs = [pps.num_ref_idx_default[0] as usize, if b { pps.num_ref_idx_default[1] as usize } else { 0 }];
        if r.read_bit()? {
            self.num_refs[0] = ue(r, 14, "reference count")? as usize + 1;
            if b {
                self.num_refs[1] = ue(r, 14, "reference count")? as usize + 1;
            }
        }
        let total = self.pics_total();
        if total == 0 {
            return Err(invalid("inter slice without reference pictures"));
        }
        if pps.lists_modification && total > 1 {
            for l in 0..1 + b as usize {
                if r.read_bit()? {
                    let list = (0..self.num_refs[l]).map(|_| Ok(r.read(ceil_log2(total))? as u8));
                    let list = list.collect::<Result<Vec<u8>>>()?;
                    if list.iter().any(|e| *e as usize >= total) {
                        return Err(invalid("reference list"));
                    }
                    self.list_entries[l] = Some(list);
                }
            }
        }
        if b {
            self.mvd_l1_zero = r.read_bit()?;
        }
        if pps.cabac_init_present {
            self.cabac_init_flag = r.read_bit()?;
        }
        if self.temporal_mvp {
            if b {
                self.collocated_list = !r.read_bit()? as usize;
            }
            if self.num_refs[self.collocated_list] > 1 {
                self.collocated_ref =
                    ue(r, self.num_refs[self.collocated_list] as u32 - 1, "collocated picture")? as usize;
            }
        }
        if pps.weighted_pred && !b || pps.weighted_bipred && b {
            self.weight_table(r, sps)?;
        }
        self.max_merge = 5 - ue(r, 4, "merge candidates")? as usize;
        Ok(())
    }

    fn weight_table(&mut self, r: &mut BitReader, sps: &Sps) -> Result<()> {
        let luma = ue(r, 7, "weights")?;
        let chroma = luma as i32 + if sps.chroma_format_idc != 0 { se(r, -7, 7, "weights")? } else { 0 };
        if !(0..=7).contains(&chroma) {
            return Err(invalid("weights"));
        }
        self.weight_shift = [luma, chroma as u32];
        // the range of the offsets, and what brings them to the depth of the samples
        let scale = |depth: u8| match sps.range.high_precision_offsets {
            true => (1i32 << (depth - 1), 0),
            false => (128, depth - 8),
        };
        let ((half_y, up_y), (half_c, up_c)) = (scale(sps.bit_depth_luma), scale(sps.bit_depth_chroma));
        let mut lists = [Vec::new(), Vec::new()];
        for (l, out) in lists.iter_mut().enumerate() {
            let n = self.num_refs[l];
            let flags: Vec<bool> = (0..n).map(|_| r.read_bit()).collect::<Result<_>>()?;
            let chroma_flags: Vec<bool> =
                (0..n).map(|_| Ok(sps.chroma_format_idc != 0 && r.read_bit()?)).collect::<Result<_>>()?;
            for i in 0..n {
                let mut w: Weights = [(1 << luma, 0), (1 << chroma, 0), (1 << chroma, 0)];
                if flags[i] {
                    w[0].0 += se(r, -128, 127, "weights")?;
                    w[0].1 = se(r, -half_y, half_y - 1, "weights")? << up_y;
                }
                if chroma_flags[i] {
                    for w in &mut w[1..] {
                        w.0 += se(r, -128, 127, "weights")?;
                        let delta = se(r, -4 * half_c, 4 * half_c - 1, "weights")?;
                        let o = (half_c + delta - ((half_c * w.0) >> chroma)).clamp(-half_c, half_c - 1);
                        w.1 = o << up_c;
                    }
                }
                out.push(w);
            }
        }
        self.weights = Some(lists);
        Ok(())
    }
}
