//! Runs of skipped macroblocks without motion, decoded as one.
//!
//! In a picture area that does not change, an encoder skips macroblock after macroblock
//! with the vector zero. The motion of each of them follows from its left neighbour and
//! two table entries of the row above, so a whole run can be parsed first (one decision
//! per macroblock) and then be predicted, stored and exempted from deblocking in one go:
//! a copy of long rows instead of a chain of 16x16 and 8x8 blocks.
//!
//! Only for frames of frame macroblocks (`frame_mbs_only_flag` 1); everything that does
//! not fit ends the run and is decoded the ordinary way.
use crate::ctx::*;
use crate::pic::Mv;

/// What followed the last macroblock of a run.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum After {
    /// A macroblock whose `mb_skip_flag` has not been read.
    Unread,
    /// A macroblock whose `mb_skip_flag` was read and is 0.
    NotSkipped,
    EndOfSlice,
    Truncated,
}

/// `dst = (a + b + 1) >> 1` for `len` samples.
///
/// # Safety
/// `a` and `b` must be valid for reads, `dst` for writes of `len` bytes; `dst` must not
/// overlap the others.
#[inline(always)]
unsafe fn average(dst: *mut u8, a: *const u8, b: *const u8, len: usize) {
    // SAFETY: guaranteed by the caller.
    let (d, a, b) = unsafe {
        (
            std::slice::from_raw_parts_mut(dst, len),
            std::slice::from_raw_parts(a, len),
            std::slice::from_raw_parts(b, len),
        )
    };
    for ((d, a), b) in d.iter_mut().zip(a).zip(b) {
        *d = ((*a as u16 + *b as u16 + 1) >> 1) as u8;
    }
}

/// [`average`] for `rows` rows at `stride`.
///
/// # Safety
/// As [`average`], for every row; on x86-64 the CPU must have AVX2.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn average_rows_wide(d: *mut u8, a: *const u8, b: *const u8, stride: isize, len: usize, rows: isize) {
    for y in 0..rows {
        // SAFETY: guaranteed by the caller.
        unsafe { average(d.offset(y * stride), a.offset(y * stride), b.offset(y * stride), len) };
    }
}

/// [`average`] for `rows` rows at `stride`.
///
/// # Safety
/// As [`average`], for every row.
unsafe fn average_rows(d: *mut u8, a: *const u8, b: *const u8, stride: isize, len: usize, rows: isize) {
    #[cfg(target_arch = "x86_64")]
    if !std::arch::is_x86_feature_detected!("avx2") {
        for y in 0..rows {
            // SAFETY: guaranteed by the caller.
            unsafe { average(d.offset(y * stride), a.offset(y * stride), b.offset(y * stride), len) };
        }
        return;
    }
    // SAFETY: guaranteed by the caller; the CPU was checked above.
    unsafe { average_rows_wide(d, a, b, stride, len, rows) }
}

impl Ctx {
    /// Identifies the motion of a skipped macroblock that predicts all of its samples
    /// from the same place in one or two pictures; 0 for any other motion. Equal values
    /// in one slice mean equal motion.
    #[inline(always)]
    pub(crate) fn still_key(&self) -> u16 {
        let b = self.slice_type == SLICE_B;
        let r = [self.ref_cache[0][12], if b { self.ref_cache[1][12] } else { -1 }];
        let moved = |l: usize| r[l] >= 0 && self.mv_cache[l][12] != Mv::ZERO;
        if self.mb_type & MB_UNIFORM == 0 || moved(0) || moved(1) {
            return 0;
        }
        1 | ((r[0] + 1) as u16) << 1 | ((r[1] + 1) as u16) << 7
    }

    /// Whether the macroblock below table entry `top`, if skipped, has the motion `key`
    /// (references `r`, vectors zero) of its left neighbour. The macroblocks above and
    /// above right must be in the current slice.
    #[inline(always)]
    fn stays_still(&self, key: u16, r: [i8; 2], top: usize) -> bool {
        if self.slice_type != SLICE_B {
            // P_Skip next to a vector of zero that refers to picture 0.
            return true;
        }
        if self.still_tab[top] == key && self.still_tab[top + 1] == key {
            return true;
        }
        // Spatial direct prediction, with A = the left neighbour.
        for (l, &ra) in r.iter().enumerate() {
            // SAFETY: both macroblocks are in the picture.
            let (rb, rc, b, c) = unsafe {
                (
                    *self.ref_idx_ptr(l, top).add(2),
                    *self.ref_idx_ptr(l, top + 1).add(2),
                    *self.mv_ptr(l, top).add(12),
                    *self.mv_ptr(l, top + 1).add(12),
                )
            };
            // The reference is the smallest one; as unsigned bytes "not used" is the largest.
            if (rb as u8) < ra as u8 || (rc as u8) < ra as u8 {
                return false;
            }
            // The vector is that of A when only A refers to the picture, else the median.
            let only_a = rb != ra && rc != ra;
            if ra >= 0 && !only_a && b != Mv::ZERO && c != Mv::ZERO {
                return false;
            }
        }
        true
    }

    /// Continue the skipped macroblock just decoded (the one left of the current
    /// position): decode the macroblocks from here on that are skipped as well and have
    /// the same motion, provided that is no motion at all. At most `limit` macroblocks;
    /// with `CABAC` their `mb_skip_flag` and the `end_of_slice_flag` after each are read.
    /// Returns their number; the position has been moved past them.
    pub(crate) fn skip_run<const CABAC: bool>(&mut self, limit: usize) -> (usize, After) {
        let (x0, w) = (self.mb_x, self.mb_w);
        // The row above must belong to the slice from here on, which rows of a slice do
        // from the address of its first macroblock.
        if x0 == 0 || self.mb_addr < self.first_mb + w {
            return (0, After::Unread);
        }
        let xy = self.mb_xy;
        let key = self.still_tab[xy - 1];
        if key == 0 || (self.slice_type == SLICE_B && !self.direct_spatial) {
            return (0, After::Unread);
        }
        let r = [((key >> 1) & 63) as i8 - 1, ((key >> 7) & 63) as i8 - 1];
        // The last macroblock of a row has no neighbour above right.
        let limit = limit.min(w - 1 - x0);
        let mut after = After::Unread;
        let mut n = 0;
        let base = if self.slice_type == SLICE_B { 24 } else { 11 };
        while n < limit {
            let top = xy + n - w;
            if !self.stays_still(key, r, top) {
                break;
            }
            if CABAC {
                // (The left neighbour is skipped and does not count.)
                let inc = (self.type_of(top) & MB_SKIP == 0) as usize;
                if !self.cabac_skip_bin(base + inc) {
                    after = After::NotSkipped;
                    break;
                }
            }
            n += 1;
            if CABAC {
                if self.cabac.terminate() != 0 {
                    after = After::EndOfSlice;
                    break;
                }
                if self.cabac.overrun() {
                    after = After::Truncated;
                    break;
                }
            }
        }
        if n > 0 {
            // SAFETY: the run ends before the last column of the row, and the caches
            // still hold the motion of the macroblock before it.
            unsafe { self.emit_run(key, r, n) };
            self.decoded_mbs += n;
            self.mb_x += n;
            self.mb_xy += n;
            self.mb_addr += n;
            self.mb_high = self.mb_high.max(self.mb_addr);
        }
        (n, after)
    }

    /// Predict and store `n` macroblocks from the current position on that are skipped
    /// with the motion of the one to their left.
    ///
    /// # Safety
    /// The macroblocks lie in the current row, which has a row of the same slice above it.
    unsafe fn emit_run(&mut self, key: u16, r: [i8; 2], n: usize) {
        let (xy, w) = (self.mb_xy, self.mb_w);
        // SAFETY: as for the function. The references are those of the macroblock on
        // the left: they exist, and their rows have been waited for.
        unsafe {
            self.predict_run(r, n);
            for l in 0..2 {
                let id = if r[l] >= 0 { self.refs[0][l][r[l] as usize & 31].id } else { -1 };
                std::ptr::write_bytes(self.mv_ptr(l, xy), 0, 16 * n);
                std::ptr::write_bytes(self.ref_idx_ptr(l, xy), r[l] as u8, 4 * n);
                std::slice::from_raw_parts_mut(self.ref_id_ptr(l, xy), 4 * n).fill(id);
            }
            std::slice::from_raw_parts_mut(self.cur_mb_type.add(xy), n).fill(self.type_of(xy - 1));
        }
        let run = xy..xy + n;
        self.slice_table[run.clone()].fill(self.slice_num);
        self.qp_tab[run.clone()].fill(self.qp as u8);
        self.cbp_tab[run.clone()].fill(0);
        self.nnz_tab[run.clone()].fill([0; 24]);
        self.nz_mask[run.clone()].fill(0);
        if self.slice_type == SLICE_B {
            self.direct_tab[run.clone()].fill(15);
        }
        // Nothing to filter on the left, and nothing above where the motion is the same.
        let (above, here) = self.still_tab.split_at_mut(xy);
        here[..n].fill(key);
        for (q, a) in self.quiet_tab[run].iter_mut().zip(&above[xy - w..xy - w + n]) {
            *q = *a == key;
        }
    }

    /// The samples of [`Ctx::emit_run`].
    unsafe fn predict_run(&mut self, r: [i8; 2], n: usize) {
        let (ls, cs) = (self.ls, self.cs);
        let luma = (self.mb_y * 16) as isize * ls + (self.mb_x * 16) as isize;
        let chroma = (self.mb_y * 8) as isize * cs + (self.mb_x * 8) as isize;
        let at = [luma, chroma, chroma];
        let geometry = [(ls, 16 * n, 16isize), (cs, 8 * n, 8), (cs, 8 * n, 8)];
        // Explicit weights; implicit ones only for two references.
        let two = r[0] >= 0 && r[1] >= 0;
        let mut weighted = false;
        let mut implicit = 32;
        for l in 0..2 {
            if self.weight_mode == 1 && r[l] >= 0 {
                let e = &self.weights[l][r[l] as usize & 31];
                weighted |= e.luma_flag || e.chroma_flag;
            }
        }
        if two && self.weight_mode == 2 {
            implicit = self.implicit_w0[0][r[0] as usize & 31][r[1] as usize & 31] as i32;
        }
        // SAFETY: the rows of the run lie in the picture, and without motion the
        // reference samples are at the same place of pictures of the same size.
        unsafe {
            if weighted {
                let x0 = self.mb_x;
                for i in 0..n {
                    self.mb_x = x0 + i;
                    self.mc_part::<false, false>(12, 0, 0, 4, 4);
                }
                self.mb_x = x0;
                return;
            }
            let src = |l: usize, p: usize| self.refs[0][l][r[l] as usize & 31].planes[p].offset(at[p]);
            for (p, &(stride, len, rows)) in geometry.iter().enumerate() {
                let d = self.cur_planes[p].offset(at[p]);
                if two && implicit == 32 {
                    average_rows(d, src(0, p), src(1, p), stride, len, rows);
                    continue;
                }
                let s = src((r[0] < 0) as usize, p);
                for y in 0..rows {
                    std::ptr::copy_nonoverlapping(s.offset(y * stride), d.offset(y * stride), len);
                }
                if two {
                    let (f, step) = (self.dsp.biweight[(p > 0) as usize], len / n);
                    for i in 0..n {
                        let o = i * step;
                        f(d.add(o), src(1, p).add(o), stride, rows as i32, 5, implicit, 64 - implicit, 0);
                    }
                }
            }
        }
    }
}
