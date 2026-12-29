//! Macroblock reconstruction: intra prediction, motion compensation and residual.
use crate::ctx::*;
use crate::deep::{chroma_dc420, chroma_dc422, luma_dc, Px};
use crate::intra::{
    edge4, edge8, pred16, pred16_px, pred_chroma, pred_chroma422_px, pred_chroma_dc_split, pred_chroma_dc_split_px,
    pred_chroma_px, pred_nxn, pred_nxn_px,
};
use crate::pic::Mv;
use crate::tables::{BLK_XY, SCAN8};

/// Decoding order number of each 4x4 block in raster order.
const RASTER: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// 4x4 blocks (decoding order) below the first row whose top-right neighbour is already decoded.
const TOPRIGHT_INNER: u16 = (1 << 2) | (1 << 6) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 12) | (1 << 14);

/// Hint that the cache line holding `p` is about to be used. `p` need not point into
/// an allocation: the hint reads nothing and cannot fault.
#[inline(always)]
fn prefetch(p: *const u8) {
    #[cfg(all(target_arch = "x86_64", not(h264_no_prefetch)))]
    // SAFETY: a prefetch has no architectural effect; SSE is part of x86-64.
    #[allow(unused_unsafe)]
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p as *const i8)
    };
    #[cfg(all(target_arch = "aarch64", not(h264_no_prefetch)))]
    // SAFETY: a prefetch has no architectural effect.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags, readonly))
    };
    #[cfg(any(h264_no_prefetch, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
    let _ = p;
}

/// Prefetch the cache line holding `p` in each of `rows` rows of a plane.
#[inline(always)]
fn prefetch_rows(p: *const u8, stride: isize, rows: isize) {
    for r in 0..rows {
        prefetch(p.wrapping_offset(r * stride));
    }
}

/// Evaluates `$body` with `$p` the sample type of the stream.
macro_rules! with_px {
    ($self:ident, $p:ident => $body:expr) => {
        if $self.px == 0 {
            type $p = u8;
            $body
        } else {
            type $p = u16;
            $body
        }
    };
}

/// How the residual of a lossless macroblock is meant: as it is, or as differences to the row above or
/// the column to the left, after vertical and horizontal prediction (clause 8.5.15).
#[derive(Clone, Copy, PartialEq)]
enum Along {
    No,
    Down,
    Right,
}

/// By intra prediction mode of luma blocks.
fn along(mode: u8) -> Along {
    match mode {
        0 => Along::Down,
        1 => Along::Right,
        _ => Along::No,
    }
}

/// Add the residual `r` (rows of `w`) of a lossless block to its prediction.
///
/// # Safety
/// `d` must be valid for `r.len() / w` rows of `w` samples.
unsafe fn add_raw<P: Px>(d: *mut P, stride: isize, r: &mut [i32], w: usize, along: Along, bits: u32) {
    let h = r.len() / w;
    for y in 0..h {
        for x in 0..w {
            let before = match along {
                Along::Down if y > 0 => r[(y - 1) * w + x],
                Along::Right if x > 0 => r[y * w + x - 1],
                _ => 0,
            };
            r[y * w + x] = r[y * w + x].wrapping_add(before);
            // SAFETY: guaranteed by the caller.
            unsafe {
                let p = d.offset(y as isize * stride + x as isize);
                *p = P::of((*p).v().wrapping_add(r[y * w + x]).clamp(0, (1 << bits) - 1));
            }
        }
    }
}

/// The first coefficient of a block.
///
/// # Safety
/// `b` must point to a coefficient, an `i32` with `X`.
#[inline(always)]
unsafe fn first<const X: bool>(b: *const i16) -> i32 {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if X {
            *(b as *const i32)
        } else {
            *b as i32
        }
    }
}

/// Set the `w`x`h` samples at `d` to `v`.
unsafe fn fill_block<P: Px>(d: *mut u8, stride: isize, w: usize, h: usize, v: i32) {
    for y in 0..h as isize {
        // SAFETY: the caller passes a block inside the picture.
        unsafe { std::slice::from_raw_parts_mut(d.offset(y * stride) as *mut P, w).fill(P::of(v)) };
    }
}

/// `n` samples of `row` from column `x` on, which is clamped to 0..=`max`.
///
/// # Safety
/// `row` must have `max + 1` samples and `out` room for `n`.
unsafe fn copy_clamped<P: Px>(out: *mut u8, row: *const u8, x: i32, n: usize, max: i32) {
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe { *(out as *mut P).add(i) = *(row as *const P).offset((x + i as i32).clamp(0, max) as isize) };
    }
}

impl Ctx {
    /// Monochrome video: the chroma planes hold medium gray.
    fn gray_chroma(&mut self) {
        let v = 1 << (self.format.depth - 1);
        for c in 0..2 {
            // SAFETY: the chroma blocks of the current macroblock.
            unsafe { with_px!(self, P => fill_block::<P>(self.chroma_at::<true>(c), self.cs, 8, 8, v)) };
        }
    }

    /// Prefetch the part of the current picture that the macroblocks four to seven
    /// positions further on are written to (macroblocks of one row share cache lines,
    /// so one call in four (luma) or eight (chroma) is enough), and in B slices the
    /// motion of the colocated macroblock three positions further on.
    #[inline(always)]
    pub(crate) fn prefetch_ahead(&self) {
        if self.slice_type == SLICE_B {
            // Direct prediction reads the vectors of the colocated macroblock (one
            // cache line per macroblock; those of list 0 in nearly all cases).
            let col = self.refs[0][1][0].mv;
            prefetch(col.wrapping_add((self.mb_xy + 3) * 16) as *const u8);
        }
        if self.mb_x & 3 == 0 {
            prefetch_rows(self.luma_ptr().wrapping_add(64), self.ls, 16);
            if self.mb_x & 7 == 0 {
                prefetch_rows(self.chroma_ptr(0).wrapping_add(64), self.cs, 8);
                prefetch_rows(self.chroma_ptr(1).wrapping_add(64), self.cs, 8);
            }
        }
    }

    /// Prefetch the reference samples that predicting the current macroblock from
    /// the motion at cache index `idx` reads, and the cache lines to their right:
    /// with motion that changes little, that is what the next macroblocks read.
    /// Called as soon as the motion is known, so that the samples arrive while the
    /// residual is parsed. Only a hint: field macroblocks and positions outside the
    /// picture are not treated specially.
    #[inline(always)]
    pub(crate) fn prefetch_ref<const IL: bool>(&mut self, idx: usize) {
        if IL && self.mb_field {
            return;
        }
        let rs = if IL { self.rs } else { 0 };
        let (px, py) = ((self.mb_x * 16) as isize, (self.mb_y * 16) as isize);
        let lists = if self.slice_type == SLICE_B { 2 } else { 1 };
        for list in 0..lists {
            let r = self.ref_cache[list][idx];
            if r < 0 {
                continue;
            }
            let planes = self.refs[rs][list][r as usize & 31].planes;
            let mv = self.mv_cache[list][idx];
            let (x, y) = (px + (mv.x as isize >> 2), py + (mv.y as isize >> 2));
            // Rows and columns of the 6-tap filter included; chroma has half the size.
            let luma = planes[0].wrapping_offset((y - 2) * self.ls + x - 2);
            let chroma = (y >> 1) * self.cs + (x >> 1);
            let (cb, cr) = (planes[1].wrapping_offset(chroma), planes[2].wrapping_offset(chroma));
            for k in 0..2 {
                // Neighbouring macroblocks mostly ask for the same lines again.
                let line = (luma as usize >> 6) + k;
                let seen = &mut self.prefetched[list][0];
                if !seen.contains(&line) {
                    *seen = [seen[1], line];
                    prefetch_rows(luma.wrapping_add(64 * k), self.ls, 21);
                }
                let line = (cb as usize >> 6) + k;
                let seen = &mut self.prefetched[list][1];
                if !seen.contains(&line) {
                    *seen = [seen[1], line];
                    prefetch_rows(cb.wrapping_add(64 * k), self.cs, 9);
                    prefetch_rows(cr.wrapping_add(64 * k), self.cs, 9);
                }
            }
        }
    }

    #[inline(always)]
    fn luma_ptr(&self) -> *mut u8 {
        self.luma_at::<false>()
    }

    /// `n` samples in bytes.
    #[inline(always)]
    fn sx<const X: bool>(&self, n: isize) -> isize {
        if X {
            n << self.px
        } else {
            n
        }
    }

    /// The first sample of the current macroblock.
    #[inline(always)]
    fn luma_at<const X: bool>(&self) -> *mut u8 {
        let at = (self.mb_y * 16) as isize * self.ls + self.sx::<X>((self.mb_x * 16) as isize);
        // SAFETY: the current macroblock lies inside the picture.
        unsafe { self.cur_planes[0].offset(at) }
    }

    /// The same for chroma plane `c`.
    #[inline(always)]
    fn chroma_at<const X: bool>(&self, c: usize) -> *mut u8 {
        if !X {
            return self.chroma_ptr(c);
        }
        let at = (self.mb_y * self.mb_ch) as isize * self.cs + ((self.mb_x * self.mb_cw) << self.px) as isize;
        // SAFETY: as in `luma_at`.
        unsafe { self.cur_planes[1 + c].offset(at) }
    }

    /// Coefficient block `blk`; `i32` values with `X`.
    #[inline(always)]
    fn coef_at<const X: bool>(&mut self, blk: usize) -> *mut i16 {
        self.coef.0.as_mut_ptr().wrapping_add((16 * blk) << X as usize)
    }

    /// Add the chroma residual of formats other than 8-bit 4:2:0.
    unsafe fn add_chroma_residual_ext(&mut self, intra: bool) {
        if self.cbp & 0x30 == 0 {
            return;
        }
        if self.lossless::<true>() {
            // SAFETY: the current macroblock lies inside the picture.
            return unsafe { self.add_raw_chroma(intra) };
        }
        let Some(pps) = self.pps.clone() else { return };
        let dsp = self.dsp;
        let tall = self.format.chroma == 2;
        let blocks = if tall { 8 } else { 4 };
        for c in 0..2 {
            if !self.chroma_dc_nz[c] && self.cbp & 0x20 == 0 {
                continue;
            }
            let dst = self.chroma_at::<true>(c);
            let mut dc = std::mem::replace(&mut self.chroma_dc32[c], [0; 8]);
            if self.chroma_dc_nz[c] {
                let factors = &pps.dequant4[if intra { 1 } else { 4 } + c];
                if tall {
                    chroma_dc422(&mut dc, factors[self.qpc[c] as usize + 3][0]);
                } else {
                    chroma_dc420(&mut dc, factors[self.qpc[c] as usize][0]);
                }
            }
            for k in 0..blocks {
                let blk = 16 + blocks * c + k;
                let coded = if tall {
                    self.nnzc_cache[c][12 + (k & 1) + 8 * (k >> 1)]
                } else {
                    self.nnz_cache[NNZ_IDX[blk] as usize]
                } != 0;
                let b = self.coef_at::<true>(blk);
                // SAFETY: the block is inside the coefficient buffer; the destination is a
                // block of the current macroblock.
                unsafe {
                    let d = dst.offset((k >> 1) as isize * 4 * self.cs + (((k & 1) * 4) << self.px) as isize);
                    *(b as *mut i32) = dc[k];
                    if coded {
                        (dsp.idct4_add_tr)(d, self.cs, b);
                    } else if dc[k] != 0 {
                        (dsp.idct4_dc_add)(d, self.cs, b);
                    }
                }
            }
        }
    }

    /// The residual of `N`x`N` samples at coefficient block `blk`, which is left empty, goes to column
    /// `x`, row `y` of `r`, which has rows of `w`.
    unsafe fn take_raw<const N: usize>(&mut self, blk: usize, r: &mut [i32], w: usize, x: usize, y: usize) {
        let b = self.coef_at::<true>(blk) as *mut i32;
        for i in 0..N * N {
            // (Coefficients are stored by column.)
            // SAFETY: the block is inside the coefficient buffer.
            r[(y + i % N) * w + x + i / N] = unsafe { std::mem::take(&mut *b.add(i)) };
        }
    }

    /// Add the residual of an `N`x`N` block of a lossless macroblock.
    unsafe fn add_raw_block<const N: usize>(&mut self, blk: usize, dst: *mut u8, along: Along) {
        let mut r = [0i32; 64];
        let r = &mut r[..N * N];
        // SAFETY: guaranteed by the caller.
        unsafe {
            self.take_raw::<N>(blk, r, N, 0, 0);
            with_px!(self, P => add_raw::<P>(dst as *mut P, self.ls >> self.px, r, N, along, self.format.depth as u32));
        }
    }

    /// Add the residual of plane `p` of a lossless Intra16x16 macroblock.
    unsafe fn add_raw16(&mut self, p: usize, dst: *mut u8) {
        let dc = if p == 0 { &mut self.luma_dc32 } else { &mut self.plane_dc32[p - 1] };
        let dc = std::mem::replace(dc, [0; 16]);
        let mut r = [0i32; 256];
        // SAFETY: the blocks are inside the coefficient buffer, `dst` is the macroblock.
        unsafe {
            for blk in 0..16 {
                let (x, y) = (BLK_XY[blk].0 as usize, BLK_XY[blk].1 as usize);
                *(self.coef_at::<true>(16 * p + blk) as *mut i32) = dc[4 * y + x];
                self.take_raw::<4>(16 * p + blk, &mut r, 16, 4 * x, 4 * y);
            }
            let along = along(self.intra16_mode);
            with_px!(self, P => add_raw::<P>(dst as *mut P, self.ls >> self.px, &mut r, 16, along, self.format.depth as u32));
        }
    }

    /// Add the chroma residual of a lossless macroblock (not of 4:4:4).
    unsafe fn add_raw_chroma(&mut self, intra: bool) {
        let along = match self.chroma_pred_mode {
            1 if intra => Along::Right,
            2 if intra => Along::Down,
            _ => Along::No,
        };
        let blocks = if self.format.chroma == 2 { 8 } else { 4 };
        for c in 0..2 {
            let dst = self.chroma_at::<true>(c);
            let dc = std::mem::replace(&mut self.chroma_dc32[c], [0; 8]);
            let mut r = [0i32; 128];
            // SAFETY: as in `add_raw16`.
            unsafe {
                for k in 0..blocks {
                    let blk = 16 + blocks * c + k;
                    *(self.coef_at::<true>(blk) as *mut i32) = dc[k];
                    self.take_raw::<4>(blk, &mut r, 8, 4 * (k & 1), 4 * (k >> 1));
                }
                let r = &mut r[..16 * blocks];
                with_px!(self, P => add_raw::<P>(dst as *mut P, self.cs >> self.px, r, 8, along, self.format.depth as u32));
            }
        }
    }

    #[inline(always)]
    fn chroma_ptr(&self, c: usize) -> *mut u8 {
        // SAFETY: the current macroblock lies inside the picture.
        unsafe { self.cur_planes[1 + c].offset((self.mb_y * 8) as isize * self.cs + (self.mb_x * 8) as isize) }
    }

    /// Add the chroma residual of both planes.
    #[inline(always)]
    unsafe fn add_chroma_residual(&mut self, intra: bool) {
        if self.cbp & 0x30 == 0 {
            return;
        }
        let Some(pps) = self.pps.as_ref() else { return };
        // SAFETY: detached from `self` so that the coefficient buffers can be borrowed
        // mutably below; neither table is modified while a picture is decoded.
        let dsp: &crate::dsp::Dsp = unsafe { &*(&self.dsp as *const _) };
        let pps: &crate::ps::Pps = unsafe { &*std::sync::Arc::as_ptr(pps) };
        for c in 0..2 {
            let dst = self.chroma_ptr(c);
            let has_ac = self.cbp & 0x20 != 0;
            if !self.chroma_dc_nz[c] && !has_ac {
                continue;
            }
            // SAFETY: coefficient blocks 16..24 are inside the buffer; `dst` is an 8x8 block.
            unsafe {
                if self.chroma_dc_nz[c] {
                    let qmul = pps.dequant4[if intra { 1 } else { 4 } + c][self.qpc[c] as usize][0];
                    (dsp.chroma_dc_dequant_idct)(self.chroma_dc[c].as_mut_ptr(), qmul);
                }
                for k in 0..4 {
                    let blk = 16 + 4 * c + k;
                    let b = self.coef.0.as_mut_ptr().add(16 * blk);
                    let dc = self.chroma_dc[c][k];
                    let d = dst.offset((k >> 1) as isize * 4 * self.cs + (k & 1) as isize * 4);
                    if self.nnz_cache[NNZ_IDX[blk] as usize] != 0 {
                        *b = dc;
                        (dsp.idct4_add_tr)(d, self.cs, b);
                    } else if dc != 0 {
                        *b = dc;
                        (dsp.idct4_dc_add)(d, self.cs, b);
                    }
                }
                self.chroma_dc[c] = [0; 4];
            }
        }
    }

    /// Coefficient counts by 4x4 block (see `SCAN8`) of luma or, in 4:4:4 video, of plane `p`.
    #[inline(always)]
    fn counts<const X: bool>(&self, p: usize) -> &[u8] {
        if X && p > 0 {
            &self.nnzc_cache[p - 1]
        } else {
            &self.nnz_cache
        }
    }

    /// Add the residual of one 4x4 block of plane `p`.
    #[inline(always)]
    unsafe fn add_luma4<const X: bool>(&mut self, p: usize, blk: usize, dst: *mut u8, along: Along) {
        let n = self.counts::<X>(p)[SCAN8[blk] as usize];
        if n != 0 {
            // SAFETY: block `blk < 16` of plane `p` is inside the buffer; the caller vouches
            // for `dst`.
            unsafe {
                if self.lossless::<X>() {
                    return self.add_raw_block::<4>(16 * p + blk, dst, along);
                }
                let b = self.coef_at::<X>(16 * p + blk);
                if n == 1 && first::<X>(b) != 0 {
                    (self.dsp.idct4_dc_add)(dst, self.ls, b);
                } else {
                    (self.dsp.idct4_add_tr)(dst, self.ls, b);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn add_luma8<const X: bool>(&mut self, p: usize, b8: usize, dst: *mut u8, along: Along) {
        let n = if X && p > 0 { self.nnzc8[p - 1][b8] } else { self.nnz8[b8] };
        if n != 0 {
            // SAFETY: as in `add_luma4`.
            unsafe {
                if self.lossless::<X>() {
                    return self.add_raw_block::<8>(16 * p + 4 * b8, dst, along);
                }
                let b = self.coef_at::<X>(16 * p + 4 * b8);
                if n == 1 && first::<X>(b) != 0 {
                    (self.dsp.idct8_dc_add)(dst, self.ls, b);
                } else {
                    (self.dsp.idct8_add_tr)(dst, self.ls, b);
                }
            }
        }
    }

    pub fn recon_intra<const IL: bool, const X: bool>(&mut self) -> R<()> {
        self.recon_intra_plane::<IL, X>(0)?;
        if X && self.format.chroma == 3 {
            self.recon_intra_plane::<IL, X>(1)?;
            return self.recon_intra_plane::<IL, X>(2);
        }
        self.recon_intra_chroma::<IL, X>()
    }

    /// Luma, and in 4:4:4 video the other planes in the same way.
    #[inline(always)]
    fn recon_intra_plane<const IL: bool, const X: bool>(&mut self, p: usize) -> R<()> {
        const ERR: &str = "intra prediction from unavailable samples";
        let y = if X && p > 0 { self.chroma_at::<X>(p - 1) } else { self.luma_at::<X>() };
        // (The planes of 4:4:4 video have the stride of luma.)
        let ls = self.ls;
        let bits = self.format.depth as u32;
        let (top, left, tl, tr) = (self.ia_top, self.ia_left, self.ia_topleft, self.ia_topright);
        // Availability of the left samples next to the upper and the lower half: only
        // different next to a macroblock pair of the other kind (frame / field).
        let lh = if IL && self.mbaff { self.ia_left_h } else { [left; 2] };
        // SAFETY: neighbouring samples are only read when the corresponding macroblock is
        // available, which implies it lies inside the picture.
        unsafe {
            if self.mb_type & MB_I16 != 0 {
                let ok = match self.intra16_mode {
                    0 => top,
                    1 => left,
                    2 => true,
                    _ => top && left && tl,
                };
                if !ok {
                    return Err(ERR);
                }
                if X {
                    with_px!(self, P => pred16_px::<P>(y as *mut P, ls >> self.px, self.intra16_mode, top, left, bits));
                } else {
                    pred16(y, ls, self.intra16_mode, top, left);
                }
                if self.lossless::<X>() {
                    self.add_raw16(p, y);
                    return Ok(());
                }
                if X && p > 0 {
                    if self.chroma_dc_nz[p - 1] {
                        let Some(pps) = self.pps.as_ref() else { return Err("no active PPS") };
                        let qmul = pps.dequant4[p][self.qpc[p - 1] as usize][0];
                        let coef = (self.coef.0.as_mut_ptr() as *mut i32).add(256 * p);
                        luma_dc(coef, &mut self.plane_dc32[p - 1], qmul);
                    }
                } else if self.luma_dc_nz {
                    let Some(pps) = self.pps.as_ref() else { return Err("no active PPS") };
                    let qmul = pps.dequant4[0][self.qp as usize][0];
                    if X {
                        luma_dc(self.coef.0.as_mut_ptr() as *mut i32, &mut self.luma_dc32, qmul);
                    } else {
                        (self.dsp.luma_dc_dequant_idct)(self.coef.0.as_mut_ptr(), self.luma_dc.as_mut_ptr(), qmul);
                    }
                }
                for blk in 0..16 {
                    let (bx, by) = BLK_XY[blk];
                    let d = y.offset(by as isize * 4 * ls + self.sx::<X>(bx as isize * 4));
                    let b = self.coef_at::<X>(16 * p + blk);
                    if self.counts::<X>(p)[SCAN8[blk] as usize] != 0 {
                        (self.dsp.idct4_add_tr)(d, ls, b);
                    } else if first::<X>(b) != 0 {
                        (self.dsp.idct4_dc_add)(d, ls, b);
                    }
                }
            } else if self.mb_type & MB_T8X8 != 0 {
                for b8 in 0..4usize {
                    let (bx, by) = (b8 & 1, b8 >> 1);
                    let d = y.offset(by as isize * 8 * ls + self.sx::<X>(bx as isize * 8));
                    let has_top = by > 0 || top;
                    let has_left = bx > 0 || lh[by];
                    let has_tl = match (bx, by) {
                        (0, 0) => tl,
                        (1, 0) => top,
                        (0, 1) => lh[0],
                        _ => true,
                    };
                    let has_tr = match b8 {
                        0 => top,
                        1 => tr,
                        2 => true,
                        _ => false,
                    };
                    let mode = self.ipred_cache[SCAN8[4 * b8] as usize] as u8;
                    check_mode(mode, has_top, has_left, has_tl)?;
                    if X {
                        with_px!(self, P => {
                            let (d, ls) = (d as *mut P, ls >> self.px);
                            let e = edge8(d, ls, has_top, has_left, has_tl, has_top && has_tr);
                            pred_nxn_px::<P, 8>(d, ls, mode, &e, has_top, has_left, bits);
                        });
                    } else {
                        let e = edge8(d, ls, has_top, has_left, has_tl, has_top && has_tr);
                        pred_nxn::<8>(d, ls, mode, &e, has_top, has_left);
                    }
                    self.add_luma8::<X>(p, b8, d, along(mode));
                }
            } else {
                for blk in 0..16usize {
                    let (bx, by) = BLK_XY[blk];
                    let d = y.offset(by as isize * 4 * ls + self.sx::<X>(bx as isize * 4));
                    let has_top = by > 0 || top;
                    let has_left = bx > 0 || lh[by as usize >> 1];
                    let has_tl = match (bx > 0, by > 0) {
                        (false, false) => tl,
                        (true, false) => top,
                        (false, true) => lh[(by as usize - 1) >> 1],
                        _ => true,
                    };
                    let has_tr = if by == 0 {
                        if bx < 3 {
                            top
                        } else {
                            tr
                        }
                    } else {
                        TOPRIGHT_INNER & (1 << blk) != 0
                    };
                    let mode = self.ipred_cache[SCAN8[blk] as usize] as u8;
                    check_mode(mode, has_top, has_left, has_tl)?;
                    if X {
                        with_px!(self, P => {
                            let (d, ls) = (d as *mut P, ls >> self.px);
                            let e = edge4(d, ls, has_top, has_left, has_tl, has_top && has_tr);
                            pred_nxn_px::<P, 4>(d, ls, mode, &e, has_top, has_left, bits);
                        });
                    } else {
                        let e = edge4(d, ls, has_top, has_left, has_tl, has_top && has_tr);
                        pred_nxn::<4>(d, ls, mode, &e, has_top, has_left);
                    }
                    self.add_luma4::<X>(p, blk, d, along(mode));
                }
            }
        }
        Ok(())
    }

    /// The chroma planes of the other formats.
    #[inline(always)]
    fn recon_intra_chroma<const IL: bool, const X: bool>(&mut self) -> R<()> {
        const ERR: &str = "intra prediction from unavailable samples";
        let bits = self.format.depth as u32;
        let (top, left, tl) = (self.ia_top, self.ia_left, self.ia_topleft);
        let lh = if IL && self.mbaff { self.ia_left_h } else { [left; 2] };
        // SAFETY: as in `recon_intra_plane`.
        unsafe {
            if X && self.format.chroma == 0 {
                self.gray_chroma();
                return Ok(());
            }
            let ok = match self.chroma_pred_mode {
                0 => true,
                1 => left,
                2 => top,
                _ => top && left && tl,
            };
            if !ok {
                return Err(ERR);
            }
            if X {
                let (cs, mode) = (self.cs >> self.px, self.chroma_pred_mode);
                let split = IL && lh[0] != lh[1] && mode == 0;
                for c in 0..2 {
                    with_px!(self, P => {
                        let d = self.chroma_at::<true>(c) as *mut P;
                        if self.format.chroma == 2 {
                            pred_chroma422_px::<P>(d, cs, mode, top, lh, bits);
                        } else if split {
                            pred_chroma_dc_split_px::<P>(d, cs, top, lh, bits);
                        } else {
                            pred_chroma_px::<P>(d, cs, mode, top, left, bits);
                        }
                    });
                }
                self.add_chroma_residual_ext(true);
                return Ok(());
            }
            if IL && lh[0] != lh[1] && self.chroma_pred_mode == 0 {
                for c in 0..2 {
                    pred_chroma_dc_split(self.chroma_ptr(c), self.cs, top, lh);
                }
            } else {
                for c in 0..2 {
                    pred_chroma(self.chroma_ptr(c), self.cs, self.chroma_pred_mode, top, left);
                }
            }
            self.add_chroma_residual(true);
        }
        Ok(())
    }

    /// Motion compensate the rectangle at block position (`x4`, `y4`), `w4`x`h4` blocks,
    /// using the motion found at cache index `idx`.
    #[inline(always)]
    pub(crate) unsafe fn mc_part<const IL: bool, const X: bool>(
        &mut self,
        idx: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
    ) {
        let (w, h) = (w4 * 4, h4 * 4);
        let px = (self.mb_x * 16 + x4 * 4) as i32;
        let py = (self.mb_y * 16 + y4 * 4) as i32;
        let r0 = self.ref_cache[0][idx];
        let r1 = if self.slice_type == SLICE_B { self.ref_cache[1][idx] } else { -1 };
        // SAFETY: detached from `self`; the table is not modified while decoding.
        let dsp: &crate::dsp::Dsp = unsafe { &*(&self.dsp as *const _) };
        let (ls, cs) = (self.ls, self.cs);
        // 4:4:4: the other planes have blocks of the size of luma, and its interpolation.
        let full = X && self.format.chroma == 3;
        // Log2 of the chroma subsampling.
        let (sx, sy) = if X { ((self.mb_cw == 8) as i32, (self.mb_ch == 8) as i32) } else { (1, 1) };
        let ch = h >> sy;
        // The reference list set, and the shift from a reference index to the frame
        // whose explicit weights apply (field macroblocks of a macroblock-adaptive frame).
        let rs = if IL { self.rs } else { 0 };
        let wsh = if IL { (rs != 0) as usize } else { 0 };
        // SAFETY: destination pointers are inside the current macroblock; sources are
        // clamped into the padded reference pictures by `mc_luma` / `mc_chroma`.
        unsafe {
            let dy = self.cur_planes[0].offset(py as isize * ls + self.sx::<X>(px as isize));
            let dc = [
                self.cur_planes[1].offset((py >> sy) as isize * cs + self.sx::<X>((px >> sx) as isize)),
                self.cur_planes[2].offset((py >> sy) as isize * cs + self.sx::<X>((px >> sx) as isize)),
            ];
            let lw = match w {
                16 => 0,
                8 => 1,
                _ => 2,
            };
            let lwc = lw + !full as usize;
            if r0 >= 0 && r1 >= 0 {
                let ref0 = &*(&self.refs[rs][0][r0 as usize & 31] as *const RefPic);
                let ref1 = &*(&self.refs[rs][1][r1 as usize & 31] as *const RefPic);
                let (mv0, mv1) = (self.mv_cache[0][idx], self.mv_cache[1][idx]);
                self.need_ref(rs, 0, r0 as usize & 31, py + (mv0.y as i32 >> 2) + h as i32 + 3);
                self.need_ref(rs, 1, r1 as usize & 31, py + (mv1.y as i32 >> 2) + h as i32 + 3);
                self.mc_luma::<IL, X>(0, false, dy, ref0, px, py, w, h, mv0);
                if full {
                    self.mc_luma::<IL, X>(1, false, dc[0], ref0, px, py, w, h, mv0);
                    self.mc_luma::<IL, X>(2, false, dc[1], ref0, px, py, w, h, mv0);
                } else {
                    self.mc_chroma::<IL, X>(&dsp.put_chroma, dc, ref0, px, py, w, h, mv0);
                }
                let (w0, w1) =
                    (&self.weights[0][(r0 as usize & 31) >> wsh], &self.weights[1][(r1 as usize & 31) >> wsh]);
                // (log2 denominator, weight 0, weight 1, combined offset) for luma, Cb, Cr.
                let mut wl = None;
                let mut wc = None;
                match self.weight_mode {
                    1 => {
                        if w0.luma_flag || w1.luma_flag {
                            wl = Some((
                                self.luma_log2_denom,
                                w0.luma[0] as i32,
                                w1.luma[0] as i32,
                                (w0.luma[1] as i32 + w1.luma[1] as i32 + 1) >> 1,
                            ));
                        }
                        if w0.chroma_flag || w1.chroma_flag {
                            wc = Some([0, 1].map(|c| {
                                (
                                    self.chroma_log2_denom,
                                    w0.chroma[c][0] as i32,
                                    w1.chroma[c][0] as i32,
                                    (w0.chroma[c][1] as i32 + w1.chroma[c][1] as i32 + 1) >> 1,
                                )
                            }));
                        }
                    }
                    2 => {
                        let iw = self.implicit_w0[rs][r0 as usize & 31][r1 as usize & 31] as i32;
                        if iw != 32 {
                            wl = Some((5, iw, 64 - iw, 0));
                            wc = Some([(5, iw, 64 - iw, 0); 2]);
                        }
                    }
                    _ => {}
                }
                let tmp = self.tmp.as_mut_ptr() as *mut u8;
                match wl {
                    None => self.mc_luma::<IL, X>(0, true, dy, ref1, px, py, w, h, mv1),
                    Some((d, a, b, o)) => {
                        self.mc_luma::<IL, X>(0, false, tmp, ref1, px, py, w, h, mv1);
                        (dsp.biweight[lw])(dy, tmp, ls, h as i32, d, a, b, o);
                    }
                }
                match wc {
                    _ if full => {
                        for c in 0..2 {
                            let Some((d, a, b, o)) = wc.map(|p| p[c]) else {
                                self.mc_luma::<IL, X>(1 + c, true, dc[c], ref1, px, py, w, h, mv1);
                                continue;
                            };
                            self.mc_luma::<IL, X>(1 + c, false, tmp, ref1, px, py, w, h, mv1);
                            (dsp.biweight[lw])(dc[c], tmp, cs, h as i32, d, a, b, o);
                        }
                    }
                    None => self.mc_chroma::<IL, X>(&dsp.avg_chroma, dc, ref1, px, py, w, h, mv1),
                    Some(p) => {
                        // Both planes go through the scratch buffer: Cb at 0, Cr 8 samples to the right.
                        self.mc_chroma::<IL, X>(
                            &dsp.put_chroma,
                            [tmp, tmp.offset(self.sx::<X>(8))],
                            ref1,
                            px,
                            py,
                            w,
                            h,
                            mv1,
                        );
                        for c in 0..2 {
                            let (d, a, b, o) = p[c];
                            (dsp.biweight[lw + 1])(
                                dc[c],
                                tmp.offset(self.sx::<X>(8 * c as isize)),
                                cs,
                                ch as i32,
                                d,
                                a,
                                b,
                                o,
                            );
                        }
                    }
                }
            } else {
                let (list, r) = if r0 >= 0 { (0, r0) } else { (1, r1) };
                if r < 0 {
                    // No reference at all (only possible in a damaged stream): the block
                    // still gets defined contents.
                    if X {
                        let v = 1 << (self.format.depth - 1);
                        with_px!(self, P => {
                            fill_block::<P>(dy, ls, w, h, v);
                            for c in dc {
                                fill_block::<P>(c, cs, w >> sx, ch, v);
                            }
                        });
                        return;
                    }
                    for y in 0..h {
                        std::ptr::write_bytes(dy.offset(y as isize * ls), 128, w);
                    }
                    for c in dc {
                        for y in 0..h / 2 {
                            std::ptr::write_bytes(c.offset(y as isize * cs), 128, w / 2);
                        }
                    }
                    return;
                }
                let rp = &*(&self.refs[rs][list][r as usize & 31] as *const RefPic);
                let mv = self.mv_cache[list][idx];
                self.need_ref(rs, list, r as usize & 31, py + (mv.y as i32 >> 2) + h as i32 + 3);
                self.mc_luma::<IL, X>(0, false, dy, rp, px, py, w, h, mv);
                if full {
                    self.mc_luma::<IL, X>(1, false, dc[0], rp, px, py, w, h, mv);
                    self.mc_luma::<IL, X>(2, false, dc[1], rp, px, py, w, h, mv);
                } else {
                    self.mc_chroma::<IL, X>(&dsp.put_chroma, dc, rp, px, py, w, h, mv);
                }
                if self.weight_mode == 1 {
                    let we = &self.weights[list][(r as usize & 31) >> wsh];
                    if we.luma_flag {
                        (dsp.weight[lw])(dy, ls, h as i32, self.luma_log2_denom, we.luma[0] as i32, we.luma[1] as i32);
                    }
                    if we.chroma_flag {
                        for c in 0..2 {
                            (dsp.weight[lwc])(
                                dc[c],
                                cs,
                                ch as i32,
                                self.chroma_log2_denom,
                                we.chroma[c][0] as i32,
                                we.chroma[c][1] as i32,
                            );
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn mc_luma<const IL: bool, const X: bool>(
        &mut self,
        plane: usize,
        avg: bool,
        dst: *mut u8,
        rp: &RefPic,
        px: i32,
        py: i32,
        w: usize,
        h: usize,
        mv: Mv,
    ) {
        let (mx, my) = (mv.x as i32, mv.y as i32);
        let xi = px + (mx >> 2);
        // A field has no rows of its own above and below it: its blocks are assembled
        // in the scratch buffer whenever they reach over any edge.
        let field = IL && self.mb_field;
        // Rows further out than this only ever hold replicated border samples, so
        // clamping does not change the result and keeps every read inside the padding.
        let yi = if field { py + (my >> 2) } else { (py + (my >> 2)).max(-19).min((self.mb_h * 16) as i32 + 2) };
        let frac = (((my & 3) << 2) | (mx & 3)) as usize;
        let ls = self.ls;
        // SAFETY: detached from `self`; the table is not modified while decoding.
        let dsp: &crate::dsp::Dsp = unsafe { &*(&self.dsp as *const _) };
        let f = if w == h {
            let t = if avg { &dsp.avg_qpel } else { &dsp.put_qpel };
            t[match w {
                16 => 0,
                8 => 1,
                _ => 2,
            }][frac]
        } else {
            let t = if avg { &dsp.avg_qpel_rect } else { &dsp.put_qpel_rect };
            t[match (w, h) {
                (16, _) => 0,
                (8, 16) => 1,
                (8, _) => 2,
                _ => 3,
            }][frac]
        };
        // The horizontal filter reads 2 samples left and 3 right of the block.
        let (left, right) = if mx & 3 != 0 { (2, 3) } else { (0, 0) };
        // SAFETY: rows are inside the vertical padding (see above); columns are inside
        // the picture, or the block is assembled in the scratch buffer.
        unsafe {
            let outside = field && {
                let (top, bottom) = if my & 3 != 0 { (2, 3) } else { (0, 0) };
                yi < top || yi + h as i32 + bottom > (self.mb_h * 16) as i32
            };
            let src = if xi < left || xi + w as i32 + right > (self.mb_w * 16) as i32 || outside {
                self.edge_luma::<X>(rp.planes[plane], xi, yi, w, h, field)
            } else {
                rp.planes[plane].offset(yi as isize * ls + self.sx::<X>(xi as isize))
            };
            f(dst, src, ls)
        }
    }

    /// Copy the block at (`xi`, `yi`) plus the filter margins into the scratch buffer,
    /// repeating the first / last column of the picture for positions outside of it.
    /// Returns the pointer that stands for the block's top-left sample.
    #[cold]
    #[inline(never)]
    unsafe fn edge_luma<const X: bool>(
        &mut self,
        plane: *const u8,
        xi: i32,
        yi: i32,
        w: usize,
        h: usize,
        field: bool,
    ) -> *const u8 {
        let ls = self.ls;
        let max_x = (self.mb_w * 16) as i32 - 1;
        // Rows of a field are clamped into it; a frame has its rows repeated in the padding.
        let (min_y, max_y) = if field { (0, (self.mb_h * 16) as i64 - 1) } else { (i64::MIN, i64::MAX) };
        let out = self.edge.as_mut_ptr() as *mut u8;
        // SAFETY: the scratch buffer holds 21 rows; source rows are inside the vertical
        // padding (or the field) and source columns are clamped into the picture.
        unsafe {
            for j in 0..h + 5 {
                let row = plane.offset((yi as i64 + j as i64 - 2).clamp(min_y, max_y) as isize * ls);
                let o = out.add(j * ls as usize);
                if X {
                    with_px!(self, P => copy_clamped::<P>(o, row, xi - 2, w + 5, max_x));
                    continue;
                }
                for i in 0..w + 5 {
                    *o.add(i) = *row.offset((xi + i as i32 - 2).clamp(0, max_x) as isize);
                }
            }
            out.offset(2 * ls + self.sx::<X>(2))
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn mc_chroma<const IL: bool, const X: bool>(
        &mut self,
        fns: &[crate::dsp::ChromaMcFn; 3],
        dst: [*mut u8; 2],
        rp: &RefPic,
        px: i32,
        py: i32,
        w: usize,
        h: usize,
        mv: Mv,
    ) {
        if X && (self.mb_ch != 8 || self.px != 0) {
            // SAFETY: forwarded.
            unsafe { self.mc_chroma_ext::<IL>(fns, dst, rp, px, py, w, h, mv) };
            return;
        }
        let field = IL && self.mb_field;
        let (mx, my) = (mv.x as i32, if IL { mv.y as i32 + rp.cmv_off as i32 } else { mv.y as i32 });
        let xi = px / 2 + (mx >> 3);
        let yi = if field { py / 2 + (my >> 3) } else { (py / 2 + (my >> 3)).max(-9).min((self.mb_h * 8) as i32) };
        let cs = self.cs;
        let f = fns[match w {
            16 => 0,
            8 => 1,
            _ => 2,
        }];
        // The interpolation reads one more column when the horizontal fraction is not zero.
        let extra = (mx & 7 != 0) as i32;
        // SAFETY: as in `mc_luma`.
        unsafe {
            let outside = field && (yi < 0 || yi + (h / 2) as i32 + (my & 7 != 0) as i32 > (self.mb_h * 8) as i32);
            if xi < 0 || xi + (w / 2) as i32 + extra > (self.mb_w * 8) as i32 || outside {
                for c in 0..2 {
                    let src = self.edge_chroma(rp.planes[1 + c], xi, yi, w / 2, h / 2, field);
                    f(dst[c], src, cs, (h / 2) as i32, mx & 7, my & 7);
                }
            } else {
                let off = yi as isize * cs + xi as isize;
                f(dst[0], rp.planes[1].offset(off), cs, (h / 2) as i32, mx & 7, my & 7);
                f(dst[1], rp.planes[2].offset(off), cs, (h / 2) as i32, mx & 7, my & 7);
            }
        }
    }

    /// [`Ctx::mc_chroma`] for other formats than 8-bit 4:2:0.
    #[allow(clippy::too_many_arguments)]
    unsafe fn mc_chroma_ext<const IL: bool>(
        &mut self,
        fns: &[crate::dsp::ChromaMcFn; 3],
        dst: [*mut u8; 2],
        rp: &RefPic,
        px: i32,
        py: i32,
        w: usize,
        h: usize,
        mv: Mv,
    ) {
        if self.format.chroma == 0 {
            // SAFETY: the block lies in the current macroblock.
            unsafe {
                let v = 1 << (self.format.depth - 1);
                with_px!(self, P => dst.iter().for_each(|&d| fill_block::<P>(d, self.cs, w / 2, h / 2, v)));
            }
            return;
        }
        let field = IL && self.mb_field;
        let tall = self.mb_ch == 16;
        // Eighth samples in both directions: vectors of 4:2:2 have quarters vertically.
        let (mx, my) = (mv.x as i32, if tall { 2 * mv.y as i32 } else { mv.y as i32 + rp.cmv_off as i32 });
        let (py, h, pic_h) = if tall { (py, h, self.mb_h * 16) } else { (py / 2, h / 2, self.mb_h * 8) };
        let xi = px / 2 + (mx >> 3);
        let yi = py + (my >> 3);
        let yi = if field { yi } else { yi.max(-1 - h as i32).min(pic_h as i32) };
        let cs = self.cs;
        let f = fns[match w {
            16 => 0,
            8 => 1,
            _ => 2,
        }];
        let extra = (mx & 7 != 0) as i32;
        // SAFETY: as in `mc_luma`; the padding above and below has at least 16 rows, and
        // 32 when blocks can be 16 rows high.
        unsafe {
            let outside = field && (yi < 0 || yi + h as i32 + (my & 7 != 0) as i32 > pic_h as i32);
            for c in 0..2 {
                let src = if xi < 0 || xi + (w / 2) as i32 + extra > (self.mb_w * 8) as i32 || outside {
                    let (min_y, max_y) = if field { (0, pic_h as i64 - 1) } else { (i64::MIN, i64::MAX) };
                    let out = self.edge.as_mut_ptr() as *mut u8;
                    for j in 0..h + 1 {
                        let row = rp.planes[1 + c].offset((yi as i64 + j as i64).clamp(min_y, max_y) as isize * cs);
                        let o = out.offset(j as isize * cs);
                        let max_x = (self.mb_w * 8) as i32 - 1;
                        with_px!(self, P => copy_clamped::<P>(o, row, xi, w / 2 + 1, max_x));
                    }
                    out as *const u8
                } else {
                    rp.planes[1 + c].offset(yi as isize * cs + self.sx::<true>(xi as isize))
                };
                f(dst[c], src, cs, h as i32, mx & 7, my & 7);
            }
        }
    }

    /// Chroma counterpart of [`Ctx::edge_luma`]: the block plus one row and one column.
    #[cold]
    #[inline(never)]
    unsafe fn edge_chroma(&mut self, plane: *const u8, xi: i32, yi: i32, w: usize, h: usize, field: bool) -> *const u8 {
        let cs = self.cs;
        let max_x = (self.mb_w * 8) as i32 - 1;
        let (min_y, max_y) = if field { (0, (self.mb_h * 8) as i64 - 1) } else { (i64::MIN, i64::MAX) };
        let out = self.edge.as_mut_ptr() as *mut u8;
        // SAFETY: as in `edge_luma`; at most 9 rows are written.
        unsafe {
            for j in 0..h + 1 {
                let row = plane.offset((yi as i64 + j as i64).clamp(min_y, max_y) as isize * cs);
                let o = out.add(j * cs as usize);
                for i in 0..w + 1 {
                    *o.add(i) = *row.offset((xi + i as i32).clamp(0, max_x) as isize);
                }
            }
            out
        }
    }

    /// `true` when the 2x2 blocks at cache index `idx` share one motion (both lists).
    #[inline(always)]
    fn uniform8(&self, idx: usize) -> bool {
        let mut diff = 0u32;
        for l in 0..2 {
            let (m, r) = (&self.mv_cache[l], &self.ref_cache[l]);
            let (m0, r0) = (m[idx].as_u32(), r[idx]);
            diff |= (m[idx + 1].as_u32() ^ m0) | (m[idx + 8].as_u32() ^ m0) | (m[idx + 9].as_u32() ^ m0);
            diff |= ((r[idx + 1] ^ r0) | (r[idx + 8] ^ r0) | (r[idx + 9] ^ r0)) as u8 as u32;
        }
        diff == 0
    }

    /// `true` when all 16 blocks of the macroblock share one motion (both lists).
    #[inline(always)]
    fn uniform16(&self) -> bool {
        let mut diff = 0u32;
        for l in 0..2 {
            let (m, r) = (&self.mv_cache[l], &self.ref_cache[l]);
            let (m0, r0) = (m[12].as_u32(), r[12]);
            for y in 0..4 {
                let o = 12 + 8 * y;
                for x in 0..4 {
                    diff |= m[o + x].as_u32() ^ m0;
                    diff |= (r[o + x] ^ r0) as u8 as u32;
                }
            }
        }
        diff == 0
    }

    /// Motion compensate an 8x8 block whose motion may differ per 4x4 block (direct mode).
    #[inline(always)]
    unsafe fn mc_direct8<const IL: bool, const X: bool>(&mut self, b8: usize) {
        let idx = SCAN8[4 * b8] as usize;
        let (x4, y4) = ((b8 & 1) * 2, (b8 >> 1) * 2);
        // SAFETY: forwarded.
        unsafe {
            if self.uniform8(idx) {
                self.mc_part::<IL, X>(idx, x4, y4, 2, 2);
            } else {
                for k in 0..4 {
                    self.mc_part::<IL, X>(idx + (k & 1) + 8 * (k >> 1), x4 + (k & 1), y4 + (k >> 1), 1, 1);
                }
            }
        }
    }

    /// Inter prediction and residual of the current macroblock from the motion caches.
    pub fn recon_inter<const IL: bool, const X: bool>(&mut self) {
        let t = self.mb_type;
        // SAFETY: reference indices in the caches were validated against the list sizes
        // and every list entry points at a live, padded picture.
        unsafe {
            if t & MB_16X16 != 0 {
                self.mb_type |= MB_UNIFORM;
                self.mc_part::<IL, X>(12, 0, 0, 4, 4);
            } else if t & MB_16X8 != 0 {
                self.mc_part::<IL, X>(12, 0, 0, 4, 2);
                self.mc_part::<IL, X>(28, 0, 2, 4, 2);
            } else if t & MB_8X16 != 0 {
                self.mc_part::<IL, X>(12, 0, 0, 2, 4);
                self.mc_part::<IL, X>(14, 2, 0, 2, 4);
            } else if t & MB_DIRECT != 0 {
                let same = self.direct_uniform || self.uniform16();
                if same {
                    self.mb_type |= MB_UNIFORM;
                    self.mc_part::<IL, X>(12, 0, 0, 4, 4);
                } else {
                    for b8 in 0..4 {
                        self.mc_direct8::<IL, X>(b8);
                    }
                }
            } else {
                for b8 in 0..4 {
                    let idx = SCAN8[4 * b8] as usize;
                    let (x4, y4) = ((b8 & 1) * 2, (b8 >> 1) * 2);
                    let st = self.sub_type[b8];
                    if st & SUB_DIRECT != 0 {
                        self.mc_direct8::<IL, X>(b8);
                    } else if st & SUB_8X8 != 0 {
                        self.mc_part::<IL, X>(idx, x4, y4, 2, 2);
                    } else if st & SUB_8X4 != 0 {
                        self.mc_part::<IL, X>(idx, x4, y4, 2, 1);
                        self.mc_part::<IL, X>(idx + 8, x4, y4 + 1, 2, 1);
                    } else if st & SUB_4X8 != 0 {
                        self.mc_part::<IL, X>(idx, x4, y4, 1, 2);
                        self.mc_part::<IL, X>(idx + 1, x4 + 1, y4, 1, 2);
                    } else {
                        for k in 0..4 {
                            self.mc_part::<IL, X>(idx + (k & 1) + 8 * (k >> 1), x4 + (k & 1), y4 + (k >> 1), 1, 1);
                        }
                    }
                }
            }

            if self.cbp == 0 {
                return;
            }
            let full = X && self.format.chroma == 3;
            for p in 0..if full { 3 } else { 1 } {
                if self.cbp & 15 == 0 {
                    break;
                }
                let y = if X && p > 0 { self.chroma_at::<X>(p - 1) } else { self.luma_at::<X>() };
                let ls = self.ls;
                if t & MB_T8X8 != 0 {
                    for b8 in 0..4usize {
                        self.add_luma8::<X>(
                            p,
                            b8,
                            y.offset((b8 >> 1) as isize * 8 * ls + self.sx::<X>((b8 & 1) as isize * 8)),
                            Along::No,
                        );
                    }
                } else {
                    // Only the blocks with coefficients, not a test per block.
                    let mut coded =
                        if X && p > 0 { coded_blocks(&self.nnzc_cache[p - 1]) } else { coded_blocks(&self.nnz_cache) };
                    while coded != 0 {
                        let at = coded.trailing_zeros() as usize;
                        coded &= coded - 1;
                        self.add_luma4::<X>(
                            p,
                            RASTER[at] as usize,
                            y.offset((at >> 2) as isize * 4 * ls + self.sx::<X>((at & 3) as isize * 4)),
                            Along::No,
                        );
                    }
                }
            }
            if full {
                // (Done above.)
            } else if X {
                self.add_chroma_residual_ext(false);
            } else {
                self.add_chroma_residual(false);
            }
        }
    }
}

#[inline(always)]
fn check_mode(mode: u8, top: bool, left: bool, topleft: bool) -> R<()> {
    let ok = match mode {
        0 | 3 | 7 => top,
        1 | 8 => left,
        2 => true,
        4..=6 => top && left && topleft,
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err("intra prediction from unavailable samples")
    }
}
