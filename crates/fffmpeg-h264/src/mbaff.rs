//! Macroblock-adaptive frame/field coding: the macroblock pair loop and the neighbour
//! derivation between frame and field macroblocks (clause 6.4.12.2).
//!
//! A frame is coded as pairs of vertically adjacent macroblocks. Each pair is either
//! two frame macroblocks (upper and lower half of the 16x32 area) or two field
//! macroblocks (its even and its odd rows). Neighbouring data of a pair of the other
//! kind is taken from the macroblock that covers the neighbouring sample, and motion
//! data is converted between frame and field units.
use crate::ctx::*;
use crate::pic::Mv;
use crate::slice::SliceHeader;

/// Luma coefficient count index (decoding order) of the block in the right column of
/// each block row.
const LEFT_NNZ: [usize; 4] = [5, 7, 13, 15];

impl Ctx {
    /// Select macroblock `bottom` of the current pair, decoded as a frame or field macroblock.
    #[inline]
    fn set_pair_mb(&mut self, bottom: bool, field: bool) {
        self.mb_bottom = bottom;
        self.set_mb_structure(field, bottom);
        self.mb_y = if field { self.pair_y } else { 2 * self.pair_y + bottom as usize };
        self.mb_xy = (2 * self.pair_y + bottom as usize) * self.mb_w + self.mb_x;
    }

    /// `mb_field_decoding_flag` of the left and of the above pair, when they belong to
    /// the current slice.
    #[inline]
    fn pair_neighbours(&self) -> (Option<bool>, Option<bool>) {
        let top = 2 * self.pair_y * self.mb_w + self.mb_x;
        let sn = self.slice_num;
        let flag = |xy: usize| (self.slice_table[xy] == sn).then(|| self.type_of(xy) & MB_FIELD != 0);
        let left = if self.mb_x > 0 { flag(top - 1) } else { None };
        let above = if self.pair_y > 0 { flag(top - 2 * self.mb_w) } else { None };
        (left, above)
    }

    /// Move to the next macroblock pair; deblocks the pair row above a completed row.
    fn advance_pair(&mut self) {
        self.decoded_mbs += 2;
        self.mb_x += 1;
        self.mb_addr += 1;
        self.mb_high = self.mb_high.max(self.mb_addr);
        if self.mb_x == self.mb_w {
            self.mb_x = 0;
            self.pair_y += 1;
            while self.deblock_row + 1 < self.pair_y {
                let r = self.deblock_row;
                self.deblock_pair_row(r);
                self.deblock_row += 1;
                self.pair_rows_final(r);
            }
            if self.slice_type == SLICE_B && self.pair_y < self.fmb_h / 2 {
                self.need_col_pair();
            }
        }
    }

    /// Direct prediction reads the motion of the colocated macroblock pair: wait for it.
    #[inline]
    fn need_col_pair(&mut self) {
        self.need_ref(0, 1, 0, ((2 * self.pair_y + 1) * 16 + 1) as i32);
    }

    /// Pair row `r` has been deblocked: everything above its last three rows of each
    /// field (which the filter of the next pair row still changes) is final.
    fn pair_rows_final(&mut self, r: usize) {
        if !self.cur_is_ref {
            return;
        }
        let last = r + 1 == self.fmb_h / 2;
        self.publish_rows(if last { self.fmb_h * 16 } else { (r + 1) * 32 - 6 }, last);
    }

    /// Deblock all pair rows not filtered yet (end of picture).
    pub fn finish_deblock_aff(&mut self) {
        while self.deblock_row < self.fmb_h / 2 {
            let r = self.deblock_row;
            self.deblock_pair_row(r);
            self.deblock_row += 1;
            self.pair_rows_final(r);
        }
    }

    /// The macroblock pair loop of a slice of a macroblock-adaptive frame.
    pub fn decode_slice_data_aff(&mut self, h: &SliceHeader) -> R<()> {
        let pair_rows = self.fmb_h / 2;
        self.pair_y = h.first_mb / self.mb_w;
        let inter = h.slice_type != SLICE_I;
        if h.slice_type == SLICE_B && self.pair_y < pair_rows {
            self.need_col_pair();
        }
        // CAVLC: macroblocks left to skip; -1 = the next run has not been read.
        let mut skip_run: i32 = -1;
        loop {
            if self.pair_y >= pair_rows {
                return if !self.cabac_mode && self.br.pos() >= self.stop_bit && skip_run <= 0 {
                    Ok(())
                } else {
                    Err("slice runs past the end of the picture")
                };
            }
            // Without a flag in the bitstream the pair is coded like the pair to its
            // left, else like the pair above it, else as frame macroblocks.
            let (left, above) = self.pair_neighbours();
            let inferred = left.or(above).unwrap_or(false);
            let mut field = inferred;
            let mut skip = [false; 2];
            if self.cabac_mode {
                if inter {
                    self.set_pair_mb(false, inferred);
                    self.find_neighbours_aff();
                    skip[0] = self.cabac_skip_flag();
                    if skip[0] {
                        // The flag of the pair follows the skip flag of the bottom macroblock.
                        self.set_pair_mb(true, inferred);
                        self.find_neighbours_aff();
                        skip[1] = self.cabac_skip_flag();
                    }
                }
                if !(skip[0] && skip[1]) {
                    field = self.cabac_field_flag(left == Some(true), above == Some(true));
                }
            } else {
                if inter {
                    skip[0] = self.cavlc_skip(&mut skip_run)?;
                }
                // After a run that ends on the top macroblock the bottom one is coded,
                // and the flag comes before it.
                if !skip[0] || skip_run == 0 {
                    field = self.br.read1() != 0;
                }
            }
            for b in 0..2 {
                let bottom = b == 1;
                if bottom && inter {
                    if !self.cabac_mode {
                        skip[1] = self.cavlc_skip(&mut skip_run)?;
                    } else if !skip[0] {
                        self.set_pair_mb(true, field);
                        self.find_neighbours_aff();
                        skip[1] = self.cabac_skip_flag();
                    }
                }
                self.set_pair_mb(bottom, field);
                self.find_neighbours_aff();
                match (skip[b], self.cabac_mode, self.ext) {
                    (true, _, false) => self.decode_skip::<true, false>(),
                    (true, _, true) => self.decode_skip::<true, true>(),
                    (_, true, false) => self.decode_mb::<true, true, false>()?,
                    (_, true, true) => self.decode_mb::<true, true, true>()?,
                    (_, false, false) => self.decode_mb::<false, true, false>()?,
                    (_, false, true) => self.decode_mb::<false, true, true>()?,
                }
            }
            self.advance_pair();
            if self.cabac_mode {
                if self.cabac.terminate() != 0 {
                    return Ok(());
                }
                if self.cabac.overrun() {
                    return Err("slice data truncated");
                }
            } else if self.br.pos() >= self.stop_bit && skip_run <= 0 {
                return if self.br.pos() > self.stop_bit && !skip[1] { Err("slice data truncated") } else { Ok(()) };
            }
        }
    }

    /// CAVLC: whether the next macroblock is skipped, reading `mb_skip_run` when due.
    #[inline]
    fn cavlc_skip(&mut self, run: &mut i32) -> R<bool> {
        if *run < 0 {
            let r = self.br.ue() as usize;
            if r > self.mbs {
                return Err("mb_skip_run out of range");
            }
            *run = r as i32;
        }
        if *run > 0 {
            *run -= 1;
            Ok(true)
        } else {
            *run = -1;
            Ok(false)
        }
    }

    /// Determine the neighbours of the current macroblock of a pair: which macroblocks
    /// they are, whether they belong to the current slice and how the rows of the left
    /// pair map to the rows of this macroblock.
    pub fn find_neighbours_aff(&mut self) {
        let w = self.mb_w;
        let sn = self.slice_num;
        let x = self.mb_x;
        let b = self.mb_bottom as usize;
        let field = self.mb_field;
        let pair = 2 * self.pair_y * w + x;
        let has_above = self.pair_y > 0;
        // Top macroblock of the pair above (only used when `has_above`).
        let above = pair.wrapping_sub(2 * w);
        let is_field = |xy: usize| self.type_of(xy) & MB_FIELD != 0;
        let avail = |ok: bool, xy: usize| if ok && self.slice_table[xy] == sn { self.type_of(xy) } else { 0 };

        // The left pair.
        let lt = pair.wrapping_sub(1);
        let left_ok = x > 0 && self.slice_table[lt] == sn;
        let left_field = left_ok && is_field(lt);
        let mut left_rows = [0, 1, 2, 3];
        let mut left_mix = 0;
        let mut left_xy = [lt.wrapping_add(b * w); 2];
        if left_ok && left_field != field {
            if field {
                // Each half of the field macroblock faces one of the frame macroblocks.
                left_xy = [lt, lt + w];
                left_rows = [0, 2, 0, 2];
                left_mix = 2;
            } else {
                // Block rows start on even frame rows: they face the top field macroblock.
                left_xy = [lt, lt];
                left_rows = if b == 0 { [0, 0, 1, 1] } else { [2, 2, 3, 3] };
                left_mix = 1;
            }
        }
        let left_types = [avail(left_ok, left_xy[0]), avail(left_ok, left_xy[1])];

        // Above, above left and above right: (index, type).
        let mut topleft_row = 3;
        let (top, topleft, topright);
        if !field && b == 1 {
            // The top macroblock of the same pair; nothing to the right of it is decoded.
            top = (pair, avail(true, pair));
            topright = (pair, 0);
            // The sample above the left neighbour column lies in the left pair: in the
            // middle of its bottom field macroblock, or at the end of its top frame macroblock.
            let xy = if left_field {
                topleft_row = 1;
                lt + w
            } else {
                lt
            };
            topleft = (xy, avail(left_ok, xy));
        } else {
            // The row above the pair (a frame macroblock, or a bottom field macroblock)
            // is the last row of the bottom macroblock of the pair above. The row above
            // a top field macroblock is the last row of the top field of that pair.
            let pick = |ok: bool, xy: usize| {
                if !ok {
                    return (xy, 0);
                }
                let xy = if field && b == 0 && is_field(xy) { xy } else { xy + w };
                (xy, avail(true, xy))
            };
            top = pick(has_above, above);
            topleft = pick(has_above && x > 0, above.wrapping_sub(1));
            topright = pick(has_above && x + 1 < w, above.wrapping_add(1));
        }

        let ci = self.constrained_intra;
        let ok = |t: u16| if ci { t & MB_INTRA != 0 } else { t != 0 };
        let ia_left_h = match left_mix {
            // The rows of a frame macroblock alternate between both field macroblocks.
            1 => [ok(left_types[0]) && ok(self.type_of(lt + w)); 2],
            _ => [ok(left_types[0]), ok(left_types[1])],
        };
        self.left_xy = left_xy;
        self.left_rows = left_rows;
        self.left_mix = left_mix;
        self.left_types = left_types;
        self.left_type = left_types[0];
        (self.top_xy, self.top_type) = top;
        (self.topleft_xy, self.topleft_type) = topleft;
        (self.topright_xy, self.topright_type) = topright;
        self.topleft_row = topleft_row;
        self.ia_top = ok(top.1);
        self.ia_topleft = ok(topleft.1);
        self.ia_topright = ok(topright.1);
        self.ia_left_h = ia_left_h;
        self.ia_left = ia_left_h[0] && ia_left_h[1];
    }

    /// `fill_nnz_cache` for macroblock-adaptive frames.
    pub fn fill_nnz_cache_aff(&mut self, unavailable: u8) {
        let c = &mut self.nnz_cache;
        if self.top_type != 0 {
            let t = &self.nnz_tab[self.top_xy];
            c[4] = t[10];
            c[5] = t[11];
            c[6] = t[14];
            c[7] = t[15];
            c[41] = t[18];
            c[42] = t[19];
            c[45] = t[22];
            c[46] = t[23];
        } else {
            c[4..8].fill(unavailable);
            c[41] = unavailable;
            c[42] = unavailable;
            c[45] = unavailable;
            c[46] = unavailable;
        }
        if self.left_type != 0 {
            for i in 0..4 {
                c[11 + 8 * i] = self.nnz_tab[self.left_xy[i >> 1]][LEFT_NNZ[self.left_rows[i] as usize]];
            }
            for i in 0..2 {
                let l = &self.nnz_tab[self.left_xy[i]];
                let r = (self.left_rows[2 * i] >> 1) as usize;
                c[48 + 8 * i] = l[17 + 2 * r];
                c[52 + 8 * i] = l[21 + 2 * r];
            }
        } else {
            for i in [11, 19, 27, 35, 48, 56, 52, 60] {
                c[i] = unavailable;
            }
        }
    }

    /// `fill_ipred_cache` for macroblock-adaptive frames.
    pub fn fill_ipred_cache_aff(&mut self) {
        let c = &mut self.ipred_cache;
        if self.top_type & MB_I_NXN != 0 {
            let t = &self.ipred_tab[self.top_xy];
            c[4..8].copy_from_slice(&t[..4]);
        } else {
            let v = if self.ia_top { 2 } else { -1 };
            c[4..8].fill(v);
        }
        let ci = self.constrained_intra;
        for half in 0..2 {
            let t = self.left_types[half];
            for i in 2 * half..2 * half + 2 {
                c[11 + 8 * i] = if t & MB_I_NXN != 0 {
                    self.ipred_tab[self.left_xy[half]][4 + self.left_rows[i] as usize]
                } else if (ci && t & MB_INTRA != 0) || (!ci && t != 0) {
                    2
                } else {
                    -1
                };
            }
        }
    }

    /// The left neighbour's coded block pattern as the 8x8 blocks of this macroblock
    /// see it, when the left pair is of the other kind.
    #[cold]
    pub fn left_cbp_aff(&self) -> u32 {
        let luma = |half: usize| {
            if self.left_types[half] & MB_PCM != 0 {
                return 1;
            }
            let row = (self.left_rows[2 * half] >> 1) as u32;
            (self.cbp_tab[self.left_xy[half]] as u32 >> (1 + 2 * row)) & 1
        };
        // The chroma part comes from the macroblock next to the first row.
        let chroma = if self.left_types[0] & MB_PCM != 0 { 0x20 } else { self.cbp_tab[self.left_xy[0]] as u32 & 0x30 };
        chroma | (luma(0) << 1) | (luma(1) << 3)
    }

    /// `fill_mv_cache` for macroblock-adaptive frames: vectors and reference indices of
    /// neighbours of the other kind are converted to the units of this macroblock.
    pub fn fill_mv_cache_aff(&mut self, list: usize) {
        let field = self.mb_field;
        let base = list * self.list_mbs;
        // SAFETY: neighbour indices are inside the picture whenever the neighbour type is
        // non-zero; pointers come from the current picture's tables.
        unsafe {
            let get = |mb: usize, t: u16, row: usize, col: usize| -> (i8, Mv) {
                if t == 0 {
                    return (REF_UNAVAILABLE, Mv::ZERO);
                }
                let mut m = *self.cur_mv.wrapping_add((base + mb) * 16 + row * 4 + col);
                let mut r = *self.cur_ref_idx.wrapping_add((base + mb) * 4 + (row >> 1) * 2 + (col >> 1));
                if r >= 0 {
                    let nb_field = t & MB_FIELD != 0;
                    if field && !nb_field {
                        r = r.wrapping_mul(2);
                        m.y /= 2;
                    } else if !field && nb_field {
                        r >>= 1;
                        m.y = m.y.wrapping_mul(2);
                    }
                }
                (r, m)
            };
            let mut rc = [REF_UNAVAILABLE; 40];
            let mut mvc = [Mv::ZERO; 40];
            for i in 0..4 {
                (rc[4 + i], mvc[4 + i]) = get(self.top_xy, self.top_type, 3, i);
                let h = i >> 1;
                (rc[11 + 8 * i], mvc[11 + 8 * i]) =
                    get(self.left_xy[h], self.left_types[h], self.left_rows[i] as usize, 3);
            }
            (rc[3], mvc[3]) = get(self.topleft_xy, self.topleft_type, self.topleft_row as usize, 3);
            (rc[8], mvc[8]) = get(self.topright_xy, self.topright_type, 3, 0);
            let (drc, dmv) = (&mut self.ref_cache[list], &mut self.mv_cache[list]);
            for i in [3, 4, 5, 6, 7, 8, 11, 19, 27, 35] {
                drc[i] = rc[i];
                dmv[i] = mvc[i];
            }
            // Blocks to the right of the macroblock never exist yet.
            drc[16] = REF_UNAVAILABLE;
            drc[24] = REF_UNAVAILABLE;
            drc[32] = REF_UNAVAILABLE;
            // Blocks decoded later than the one that would use them as "C".
            drc[14] = REF_UNAVAILABLE;
            drc[30] = REF_UNAVAILABLE;
        }
    }

    /// `fill_mvd_cache` for macroblock-adaptive frames.
    pub fn fill_mvd_cache_aff(&mut self, list: usize) {
        let field = self.mb_field;
        let conv = |v: [u8; 2], t: u16| -> [u8; 2] {
            let nb_field = t & MB_FIELD != 0;
            if field && !nb_field {
                [v[0], v[1] >> 1]
            } else if !field && nb_field {
                [v[0], v[1].wrapping_shl(1)]
            } else {
                v
            }
        };
        let coded = |t: u16| t != 0 && t & (MB_INTRA | MB_SKIP | MB_DIRECT) == 0;
        let c = &mut self.mvd_cache[list];
        if coded(self.top_type) {
            let t = &self.mvd_tab[list][self.top_xy];
            for i in 0..4 {
                c[4 + i] = conv(t[i], self.top_type);
            }
        } else {
            c[4..8].fill([0; 2]);
        }
        for i in 0..4 {
            let t = self.left_types[i >> 1];
            c[11 + 8 * i] = if coded(t) {
                conv(self.mvd_tab[list][self.left_xy[i >> 1]][4 + self.left_rows[i] as usize], t)
            } else {
                [0; 2]
            };
        }
    }

    /// `fill_direct_cache` for macroblock-adaptive frames.
    pub fn fill_direct_cache_aff(&mut self) {
        let top = if self.top_type != 0 { self.direct_tab[self.top_xy] } else { 0 };
        let left = |half: usize| {
            if self.left_types[half] == 0 {
                return 0;
            }
            let row = self.left_rows[2 * half] >> 1;
            (self.direct_tab[self.left_xy[half]] >> (1 + 2 * row)) & 1
        };
        let (l0, l1) = (left(0), left(1));
        let c = &mut self.direct_cache;
        c[4] = (top >> 2) & 1;
        c[5] = (top >> 2) & 1;
        c[6] = (top >> 3) & 1;
        c[7] = (top >> 3) & 1;
        c[11] = l0;
        c[19] = l0;
        c[27] = l1;
        c[35] = l1;
        for y in 0..4 {
            c[12 + 8 * y..16 + 8 * y].fill(0);
        }
    }
}
