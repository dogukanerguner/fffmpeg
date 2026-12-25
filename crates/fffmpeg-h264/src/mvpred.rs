//! Motion vector prediction, P_Skip and direct mode (ITU-T H.264 clauses 8.4.1.1 - 8.4.1.3).
use crate::ctx::{Ctx, MB_FIELD, MB_INTRA, PICT_FRAME, REF_UNAVAILABLE};
use crate::pic::Mv;

#[inline(always)]
fn median(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

/// One entry of a motion cache, loaded with exactly its own width. The entries are
/// stored one at a time; where the compiler combines the loads of neighbouring
/// entries into a wider one, that load cannot take its value from the pending stores
/// and waits until they have been written to the cache.
#[inline(always)]
fn at<T: Copy>(cache: &[T; 40], idx: usize) -> T {
    if !cfg!(h264_exact_cache_loads) {
        return cache[idx];
    }
    // SAFETY: a plain read through a valid reference.
    unsafe { std::ptr::read_volatile(&cache[idx]) }
}

impl Ctx {
    /// The neighbour "C" (top-right, or top-left when that is not available) of the
    /// partition at cache index `idx` that is `w` blocks wide.
    #[inline(always)]
    fn diagonal<const IL: bool>(&self, list: usize, idx: usize, w: usize) -> (i8, Mv) {
        let rc = &self.ref_cache[list];
        let c = at(rc, idx - 8 + w);
        if c != REF_UNAVAILABLE {
            (c, at(&self.mv_cache[list], idx - 8 + w))
        } else if IL && self.left_mix != 0 && idx >= 20 && idx & 7 == 4 && rc[11] != REF_UNAVAILABLE {
            self.diagonal_left_aff(list, idx)
        } else {
            (at(rc, idx - 9), at(&self.mv_cache[list], idx - 9))
        }
    }

    /// The above-left neighbour of a partition in the first column and below the first
    /// row, when the left macroblock pair is of the other kind (frame / field): the
    /// left column of the cache holds other rows of that pair than the one needed here.
    #[cold]
    fn diagonal_left_aff(&self, list: usize, idx: usize) -> (i8, Mv) {
        let row = (idx - 12) / 8;
        // SAFETY: the left pair is available (checked by the caller).
        unsafe {
            if self.left_mix == 1 {
                // Frame macroblock, field pair: the sample row above the partition lies
                // in the bottom field macroblock.
                let mb = self.left_xy[0] + self.mb_w;
                let r4 = (self.mb_bottom as usize) * 2 + (row == 3) as usize;
                let m = *self.cur_mv.add((list * self.mbs + mb) * 16 + r4 * 4 + 3);
                let rf = *self.cur_ref_idx.add((list * self.mbs + mb) * 4 + (r4 >> 1) * 2 + 1);
                (if rf >= 0 { rf >> 1 } else { rf }, Mv { x: m.x, y: m.y.wrapping_mul(2) })
            } else {
                // Field macroblock, frame pair.
                let mb = self.left_xy[(row == 3) as usize];
                let r4 = (2 * row + 3) & 3;
                let m = *self.cur_mv.add((list * self.mbs + mb) * 16 + r4 * 4 + 3);
                let rf = *self.cur_ref_idx.add((list * self.mbs + mb) * 4 + (r4 >> 1) * 2 + 1);
                // An unused list turns into "unavailable" here; both count as no match.
                (rf.wrapping_mul(2), Mv { x: m.x, y: m.y / 2 })
            }
        }
    }

    /// Median motion vector prediction for the partition at cache index `idx`.
    #[inline(always)]
    pub fn pred_mv<const IL: bool>(&self, list: usize, idx: usize, w: usize, r: i8) -> Mv {
        let rc = &self.ref_cache[list];
        let mc = &self.mv_cache[list];
        let (ra, a) = (at(rc, idx - 1), at(mc, idx - 1));
        let (rb, b) = (at(rc, idx - 8), at(mc, idx - 8));
        let (rcc, c) = self.diagonal::<IL>(list, idx, w);
        let matches = (ra == r) as u32 + (rb == r) as u32 + (rcc == r) as u32;
        if matches == 1 {
            if ra == r {
                a
            } else if rb == r {
                b
            } else {
                c
            }
        } else if matches == 0 && rb == REF_UNAVAILABLE && rcc == REF_UNAVAILABLE && ra != REF_UNAVAILABLE {
            a
        } else {
            Mv { x: median(a.x, b.x, c.x), y: median(a.y, b.y, c.y) }
        }
    }

    /// Prediction for partition `part` of a 16x8 macroblock.
    #[inline(always)]
    pub fn pred_mv_16x8<const IL: bool>(&self, list: usize, part: usize, r: i8) -> Mv {
        if part == 0 {
            if self.ref_cache[list][12 - 8] == r {
                return self.mv_cache[list][12 - 8];
            }
            self.pred_mv::<IL>(list, 12, 4, r)
        } else {
            if self.ref_cache[list][28 - 1] == r {
                return self.mv_cache[list][28 - 1];
            }
            self.pred_mv::<IL>(list, 28, 4, r)
        }
    }

    /// Prediction for partition `part` of an 8x16 macroblock.
    #[inline(always)]
    pub fn pred_mv_8x16<const IL: bool>(&self, list: usize, part: usize, r: i8) -> Mv {
        if part == 0 {
            if self.ref_cache[list][12 - 1] == r {
                return self.mv_cache[list][12 - 1];
            }
            self.pred_mv::<IL>(list, 12, 2, r)
        } else {
            let (rc, c) = self.diagonal::<IL>(list, 14, 2);
            if rc == r {
                return c;
            }
            self.pred_mv::<IL>(list, 14, 2, r)
        }
    }

    /// Derive motion for the 8x8 blocks selected by `mask` (bit per 8x8 block) in direct
    /// mode and store it in the motion caches. The neighbour caches of both lists must
    /// be filled.
    ///
    /// For a whole macroblock (`mask == 15`) only the neighbours loaded by
    /// `fill_mv_cache_corners` are needed, and `direct_uniform` records whether all
    /// blocks ended up with the same motion.
    pub fn pred_direct<const IL: bool>(&mut self, mask: u32) {
        self.direct_uniform = if self.direct_spatial {
            self.pred_direct_spatial::<IL>(mask)
        } else {
            if IL {
                self.pred_direct_temporal_il(mask);
            } else {
                self.pred_direct_temporal(mask);
            }
            false
        };
    }

    /// Spatial direct: the reference indices and vectors predicted from the neighbours.
    #[inline(always)]
    fn spatial_candidates<const IL: bool>(&self) -> ([i8; 2], [Mv; 2]) {
        let mut refs = [0i8; 2];
        let mut mvs = [Mv::ZERO; 2];
        for list in 0..2 {
            let rc = &self.ref_cache[list];
            let (rcc, _) = self.diagonal::<IL>(list, 12, 4);
            // The smallest non-negative index; as unsigned bytes negative values are the largest.
            let r = (at(rc, 11) as u8).min(at(rc, 4) as u8).min(rcc as u8) as i8;
            refs[list] = r;
            if r >= 0 {
                mvs[list] = self.pred_mv::<IL>(list, 12, 4, r);
            }
        }
        if refs[0] < 0 && refs[1] < 0 {
            refs = [0, 0];
        }
        for r in refs.iter_mut() {
            if *r < 0 {
                *r = -1;
            }
        }
        (refs, mvs)
    }

    fn pred_direct_spatial<const IL: bool>(&mut self, mask: u32) -> bool {
        let (refs, mvs) = self.spatial_candidates::<IL>();
        let mut col_zero_mask = 0u32; // bit per 4x4 block in raster order
        if IL {
            if refs[0] == 0 || refs[1] == 0 {
                col_zero_mask = self.col_zero_il(mask);
            }
        } else {
            // Colocated macroblock.
            let col = &self.refs[0][1][0];
            let xy = self.mb_xy;
            // SAFETY: the colocated picture has the same geometry as the current one.
            unsafe {
                if !col.mv.is_null()
                    && !self.col_long
                    && *col.mb_type.add(xy) & MB_INTRA == 0
                    && (refs[0] == 0 || refs[1] == 0)
                {
                    for b8 in 0..4usize {
                        if mask & (1 << b8) == 0 {
                            continue;
                        }
                        let r0 = *col.ref_idx.add(xy * 4 + b8);
                        let list = if r0 == 0 {
                            0
                        } else if r0 < 0 && *col.ref_idx.add((self.mbs + xy) * 4 + b8) == 0 {
                            1
                        } else {
                            continue;
                        };
                        let mv = col.mv.add((list * self.mbs + xy) * 16);
                        let (bx, by) = ((b8 & 1) * 2, (b8 >> 1) * 2);
                        if self.direct_8x8_inference {
                            let m = *mv.add((by / 2 * 3) * 4 + bx / 2 * 3);
                            if m.x.abs() <= 1 && m.y.abs() <= 1 {
                                col_zero_mask |= 0x33 << (by * 4 + bx);
                            }
                        } else {
                            for k in 0..4 {
                                let pos = (by + (k >> 1)) * 4 + bx + (k & 1);
                                let m = *mv.add(pos);
                                if m.x.abs() <= 1 && m.y.abs() <= 1 {
                                    col_zero_mask |= 1 << pos;
                                }
                            }
                        }
                    }
                }
            }
        }

        if mask == 15 {
            // Zeroing only matters for lists that use reference 0 with a non-zero vector.
            let matters = (refs[0] == 0 && mvs[0] != Mv::ZERO) || (refs[1] == 0 && mvs[1] != Mv::ZERO);
            if col_zero_mask == 0 || col_zero_mask == 0xffff || !matters {
                for list in 0..2 {
                    let mv = if col_zero_mask == 0xffff && refs[list] == 0 { Mv::ZERO } else { mvs[list] };
                    self.fill_motion(list, 12, 4, 4, refs[list], mv);
                }
                return true;
            }
        }
        for b8 in 0..4usize {
            if mask & (1 << b8) == 0 {
                continue;
            }
            let (bx, by) = ((b8 & 1) * 2, (b8 >> 1) * 2);
            for k in 0..4 {
                let (x, y) = (bx + (k & 1), by + (k >> 1));
                let zero = col_zero_mask & (1 << (y * 4 + x)) != 0;
                let idx = 12 + x + 8 * y;
                for list in 0..2 {
                    self.ref_cache[list][idx] = refs[list];
                    self.mv_cache[list][idx] = if zero && refs[list] == 0 { Mv::ZERO } else { mvs[list] };
                }
            }
        }
        false
    }

    fn pred_direct_temporal(&mut self, mask: u32) {
        let col = self.refs[0][1][0];
        let xy = self.mb_xy;
        // SAFETY: the colocated picture has the same geometry as the current one.
        let col_intra = col.mv.is_null() || unsafe { *col.mb_type.add(xy) } & MB_INTRA != 0;
        for b8 in 0..4usize {
            if mask & (1 << b8) == 0 {
                continue;
            }
            let (bx, by) = ((b8 & 1) * 2, (b8 >> 1) * 2);
            let mut ref0 = 0i8;
            let mut col_list = 0;
            let mut usable = !col_intra;
            if usable {
                // SAFETY: as above.
                unsafe {
                    let mut rcol = *col.ref_idx.add(xy * 4 + b8);
                    if rcol < 0 {
                        col_list = 1;
                        rcol = *col.ref_idx.add((self.mbs + xy) * 4 + b8);
                    }
                    if rcol < 0 {
                        usable = false;
                    } else {
                        let id = *col.ref_id.add((col_list * self.mbs + xy) * 4 + b8);
                        ref0 = self.refs[0][0][..self.ref_count[0]].iter().position(|r| r.id == id).unwrap_or(0) as i8;
                    }
                }
            }
            for k in 0..4 {
                let (x, y) = (bx + (k & 1), by + (k >> 1));
                let idx = 12 + x + 8 * y;
                let (mv0, mv1) = if usable {
                    let pos = if self.direct_8x8_inference { (by / 2 * 3) * 4 + bx / 2 * 3 } else { y * 4 + x };
                    // SAFETY: as above.
                    let mc = unsafe { *col.mv.add((col_list * self.mbs + xy) * 16 + pos) };
                    let s = self.dist_scale[0][ref0 as usize];
                    let m0 = Mv { x: ((s * mc.x as i32 + 128) >> 8) as i16, y: ((s * mc.y as i32 + 128) >> 8) as i16 };
                    (m0, Mv { x: m0.x.wrapping_sub(mc.x), y: m0.y.wrapping_sub(mc.y) })
                } else {
                    (Mv::ZERO, Mv::ZERO)
                };
                self.ref_cache[0][idx] = ref0;
                self.ref_cache[1][idx] = 0;
                self.mv_cache[0][idx] = mv0;
                self.mv_cache[1][idx] = mv1;
            }
        }
    }
}

/// How the colocated block of an 8x8 block relates to the current macroblock.
#[derive(Clone, Copy)]
struct ColBlock {
    /// Table index of the colocated macroblock.
    mb: usize,
    /// Its 8x8 block that supplies the reference index.
    b8: usize,
    /// Its 4x4 block (raster index) that supplies the vector.
    blk: usize,
    /// 0 = same kind, 1 = frame macroblock for a field, 2 = field macroblock for a frame.
    scale: u8,
}

// Direct prediction in field pictures and macroblock-adaptive frames (clause 8.4.1.2).
// The colocated picture may be structured differently from the current macroblock; with
// interlaced coding `direct_8x8_inference_flag` is always 1.
impl Ctx {
    /// The colocated block of 8x8 block `b8` of the current macroblock.
    #[inline]
    fn col_block(&self, b8: usize) -> ColBlock {
        let w = self.mb_w;
        let xy = self.mb_xy;
        let col = &self.refs[self.rs][1][0];
        let (x8, y8) = (b8 & 1, b8 >> 1);
        let row = xy / w;
        let pair = xy - (row & 1) * w;
        // SAFETY: `xy` is inside the tables of the colocated picture (same geometry).
        let col_field_mb = col.field_coded || unsafe { *col.mb_type.add(xy) } & MB_FIELD != 0;
        if self.mb_field {
            if col_field_mb {
                // A field of a field-coded frame: the field the list entry names. A field
                // pair of a frame: the macroblock of the current parity.
                let mb = if col.field_coded && col.structure != PICT_FRAME {
                    pair + (col.structure as usize - 1) * w
                } else {
                    xy
                };
                ColBlock { mb, b8, blk: y8 * 12 + x8 * 3, scale: 0 }
            } else {
                // Two frame macroblocks cover the field macroblock.
                ColBlock { mb: pair + y8 * w, b8, blk: y8 * 8 + x8 * 3, scale: 1 }
            }
        } else if col_field_mb {
            // The field closer in time; half of one field macroblock covers the frame macroblock.
            let d0 = (col.field_poc[0] as i64 - self.cur_poc as i64).abs();
            let d1 = (col.field_poc[1] as i64 - self.cur_poc as i64).abs();
            let parity = (d0 >= d1) as usize;
            let bottom = row & 1;
            ColBlock { mb: pair + parity * w, b8: x8 + 2 * bottom, blk: (2 * bottom + y8) * 4 + x8 * 3, scale: 2 }
        } else {
            ColBlock { mb: xy, b8, blk: y8 * 12 + x8 * 3, scale: 0 }
        }
    }

    /// Spatial direct: 4x4 block mask of the blocks whose colocated block is (nearly)
    /// stationary and refers to reference index 0.
    fn col_zero_il(&self, mask: u32) -> u32 {
        let col = &self.refs[self.rs][1][0];
        if col.mv.is_null() || self.col_long {
            return 0;
        }
        let mut zero = 0u32;
        for b8 in 0..4usize {
            if mask & (1 << b8) == 0 {
                continue;
            }
            let c = self.col_block(b8);
            // SAFETY: the colocated macroblock lies inside the picture tables.
            unsafe {
                if *col.mb_type.add(c.mb) & MB_INTRA != 0 {
                    continue;
                }
                let r0 = *col.ref_idx.add(c.mb * 4 + c.b8);
                let list = if r0 == 0 {
                    0
                } else if r0 < 0 && *col.ref_idx.add((self.mbs + c.mb) * 4 + c.b8) == 0 {
                    1
                } else {
                    continue;
                };
                let m = *col.mv.add((list * self.mbs + c.mb) * 16 + c.blk);
                if m.x.abs() <= 1 && m.y.abs() <= 1 {
                    zero |= 0x33 << ((b8 >> 1) * 8 + (b8 & 1) * 2);
                }
            }
        }
        zero
    }

    fn pred_direct_temporal_il(&mut self, mask: u32) {
        let rs = self.rs;
        let col = self.refs[rs][1][0];
        let parity = if self.mb_field { ((self.mb_xy / self.mb_w) & 1) as i32 } else { 0 };
        for b8 in 0..4usize {
            if mask & (1 << b8) == 0 {
                continue;
            }
            let mut ref0 = 0i8;
            let mut mvc = Mv::ZERO;
            let mut usable = false;
            if !col.mv.is_null() {
                let c = self.col_block(b8);
                // SAFETY: the colocated macroblock lies inside the picture tables.
                unsafe {
                    if *col.mb_type.add(c.mb) & MB_INTRA == 0 {
                        let mut list = 0;
                        let mut rcol = *col.ref_idx.add(c.mb * 4 + c.b8);
                        if rcol < 0 {
                            list = 1;
                            rcol = *col.ref_idx.add((self.mbs + c.mb) * 4 + c.b8);
                        }
                        if rcol >= 0 {
                            usable = true;
                            // The picture the colocated block refers to, in the structure
                            // of the current macroblock: a frame for a frame macroblock;
                            // for a field macroblock the field itself, or the field of the
                            // current parity when the colocated block refers to a frame.
                            let id = *col.ref_id.add((list * self.mbs + c.mb) * 4 + c.b8);
                            let key = if !self.mb_field {
                                id | 3
                            } else if id & 3 == 3 {
                                (id & !3) | (parity + 1)
                            } else {
                                id
                            };
                            ref0 = self.refs[rs][0][..self.ref_count[0].min(32)]
                                .iter()
                                .position(|r| r.id == key)
                                .unwrap_or(0) as i8;
                            mvc = *col.mv.add((list * self.mbs + c.mb) * 16 + c.blk);
                            match c.scale {
                                1 => mvc.y /= 2,
                                2 => mvc.y = mvc.y.wrapping_mul(2),
                                _ => {}
                            }
                        }
                    }
                }
            }
            let (mv0, mv1) = if usable {
                let s = self.dist_scale[rs][ref0 as usize];
                let m0 = Mv { x: ((s * mvc.x as i32 + 128) >> 8) as i16, y: ((s * mvc.y as i32 + 128) >> 8) as i16 };
                (m0, Mv { x: m0.x.wrapping_sub(mvc.x), y: m0.y.wrapping_sub(mvc.y) })
            } else {
                (Mv::ZERO, Mv::ZERO)
            };
            let idx = 12 + (b8 & 1) * 2 + (b8 >> 1) * 16;
            self.fill_motion(0, idx, 2, 2, ref0, mv0);
            self.fill_motion(1, idx, 2, 2, 0, mv1);
        }
    }
}
