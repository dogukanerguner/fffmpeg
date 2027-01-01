//! Inter macroblocks: motion vector prediction, motion compensation, mode decision
//! for P and B pictures, and residual coding with coefficient decimation.
use super::frame::{mc_luma, ref_ptr, Recon};
use super::mbenc::*;
use super::me::{mv_limits, MeBlock};
use super::pixel;
use super::px::*;
use super::transform::*;
use crate::bits::ue_len;
use crate::cabac::{CabacCost, FEW_CTX, NUM_CTX};
use crate::state::*;
use crate::syntax::{categories, part_geom, write_mb_cabac, CabacMbState};
use fffmpeg_h264::tables::ZIGZAG8;

type Mv = [i16; 2];

/// The motion of one macroblock candidate.
#[derive(Clone, Copy, Default)]
pub(crate) struct Motion {
    pub part: u8,
    pub pred: [u8; 4],
    pub refi: [[i8; 4]; 2],
    pub mv: [[Mv; 4]; 2],
    pub mvp: [[Mv; 4]; 2],
    pub cost: u32,
}

/// The inter candidates of a macroblock.
#[derive(Default)]
pub(crate) struct Cands {
    m: [Motion; 6],
    class: [u8; 6],
    n: usize,
}

impl Cands {
    fn push(&mut self, m: Motion, class: u8) {
        (self.m[self.n], self.class[self.n]) = (m, class);
        self.n += 1;
    }
    /// The one with the lowest cost, the first of equals.
    fn best(&self) -> (Motion, u8) {
        let k = (0..self.n).min_by_key(|&k| self.m[k].cost).expect("a candidate");
        (self.m[k], self.class[k])
    }
}

impl Motion {
    /// Does partition `i` predict from `list`?
    #[inline(always)]
    fn uses(&self, list: usize, i: usize) -> bool {
        match self.pred[i] {
            PRED_BI => true,
            PRED_DIRECT => self.refi[list][i] >= 0,
            p => p as usize == list,
        }
    }
}

#[inline(always)]
fn median(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

#[inline(always)]
fn ref_bits(r: usize, nref: usize) -> u32 {
    match nref {
        0 | 1 => 0,
        2 => 1,
        _ => ue_len(r as u32),
    }
}

#[inline(always)]
fn mvd_bits(mv: Mv, mvp: Mv) -> u32 {
    crate::bits::se_len(mv[0] as i32 - mvp[0] as i32) + crate::bits::se_len(mv[1] as i32 - mvp[1] as i32)
}

/// Which planes to predict (bits).
const LUMA: u8 = 1;
const CHROMA: u8 = 2;
/// [`crate::config::Params::rd_near`] of the macroblocks that cost a lot (measured).
const RD_NEAR_HOT: u32 = 64;

impl<'a> MbEnc<'a> {
    /// Reference index and motion vector of the neighbours A (left), B (above) and C
    /// (above right, or above left when that is unavailable) of the partition whose
    /// top-left 4x4 block is (`x4`, `y4`) within the macroblock and which is `w4`
    /// blocks wide. Unavailable neighbours have reference -2.
    #[inline(always)]
    fn neighbours(&self, list: usize, x4: usize, y4: usize, w4: usize) -> ([i8; 3], [Mv; 3]) {
        let st = self.f.st;
        let g = st.g;
        // Bordered position (row / column 0 are the border).
        let (col, row) = (self.mbx * 4 + x4 + 1, self.mby * 4 + y4 + 1);
        let rd = |c: usize, r: usize| {
            (st.refi[list].get(r.div_ceil(2) * g.s8 + c.div_ceil(2)), st.mv[list].get(r * g.s4 + c))
        };
        let a = rd(col - 1, row);
        let b = rd(col, row - 1);
        // Above right: in another macroblock row everything that exists is coded;
        // inside this macroblock only blocks earlier in coding order are.
        let mut c = if y4 == 0 || x4 + w4 < 4 { rd(col + w4, row - 1) } else { (-2, [0; 2]) };
        if c.0 == -2 {
            c = rd(col - 1, row - 1);
        }
        ([a.0, b.0, c.0], [a.1, b.1, c.1])
    }

    /// Median motion vector prediction (clause 8.4.1.3.1).
    #[inline(always)]
    fn mvp_median(&self, refs: [i8; 3], mvs: [Mv; 3], r: i8) -> Mv {
        if refs[1] == -2 && refs[2] == -2 && refs[0] != -2 {
            return mvs[0];
        }
        let m = [refs[0] == r, refs[1] == r, refs[2] == r];
        match (m[0], m[1], m[2]) {
            (true, false, false) => mvs[0],
            (false, true, false) => mvs[1],
            (false, false, true) => mvs[2],
            _ => [median(mvs[0][0], mvs[1][0], mvs[2][0]), median(mvs[0][1], mvs[1][1], mvs[2][1])],
        }
    }

    /// Motion vector predictor of partition `i` of shape `part` for reference `r`.
    /// The motion of earlier partitions must already be in the neighbour arrays.
    pub(crate) fn part_mvp(&self, list: usize, part: u8, i: usize, r: i8) -> Mv {
        let (x4, y4, w4, _) = part_geom(part, i);
        let (refs, mvs) = self.neighbours(list, x4, y4, w4);
        match (part, i) {
            (PART_16X8, 0) if refs[1] == r => mvs[1],
            (PART_16X8, 1) if refs[0] == r => mvs[0],
            (PART_8X16, 0) if refs[0] == r => mvs[0],
            (PART_8X16, 1) if refs[2] == r => mvs[2],
            _ => self.mvp_median(refs, mvs, r),
        }
    }

    /// The motion vector of P_Skip.
    fn pskip_mv(&self) -> Mv {
        let (refs, mvs) = self.neighbours(0, 0, 0, 4);
        if refs[0] == -2 || refs[1] == -2 || (refs[0] == 0 && mvs[0] == [0; 2]) || (refs[1] == 0 && mvs[1] == [0; 2]) {
            return [0; 2];
        }
        self.mvp_median(refs, mvs, 0)
    }

    /// Write the motion of a block (`x4`, `y4`, `w4`x`h4` in 4x4 units) into the neighbour arrays.
    #[inline(always)]
    pub(crate) fn set_motion(&self, list: usize, x4: usize, y4: usize, w4: usize, h4: usize, r: i8, mv: Mv) {
        let st = self.f.st;
        let g = st.g;
        for y in y4..y4 + h4 {
            let idx = g.b4(self.mbx * 4 + x4, self.mby * 4 + y);
            if w4 == 4 {
                st.mv[list].set_run::<4>(idx, mv);
            } else {
                st.mv[list].set_run::<2>(idx, mv);
            }
        }
        for y in y4 / 2..(y4 + h4) / 2 {
            let idx = g.b8(self.mbx * 2 + x4 / 2, self.mby * 2 + y);
            for x in 0..w4 / 2 {
                st.refi[list].set(idx + x, r);
            }
        }
    }

    /// Write all of a candidate's motion into the neighbour arrays.
    pub(crate) fn set_motion_all(&self, m: &Motion) {
        let np = match m.part {
            PART_16X16 => 1,
            PART_8X8 => 4,
            _ => 2,
        };
        for i in 0..np {
            let (x4, y4, w4, h4) = part_geom(m.part, i);
            for list in 0..2 {
                if m.uses(list, i) {
                    self.set_motion(list, x4, y4, w4, h4, m.refi[list][i], m.mv[list][i]);
                } else {
                    self.set_motion(list, x4, y4, w4, h4, -1, [0; 2]);
                }
            }
        }
    }

    /// Motion compensated prediction of a block (`x`, `y`, `w`, `h` in luma samples within
    /// the macroblock) into the reconstruction planes, from one reference picture and
    /// vector or two; the second one comes with its weight in 64ths.
    #[inline(always)]
    fn mc_block<const P: u8>(&mut self, at: [usize; 4], r0: (&Recon, Mv), r1: Option<(&Recon, Mv, i32)>) {
        if P & LUMA != 0 {
            self.mc_luma_block(0, at, r0, r1);
        }
        if P & CHROMA != 0 {
            self.mc_chroma_block(at, r0, r1);
        }
    }

    /// Luma, or plane `pl` of 4:4:4 video.
    #[inline(always)]
    fn mc_luma_block(
        &mut self,
        pl: usize,
        [x, y, w, h]: [usize; 4],
        (r, mv): (&Recon, Mv),
        r1: Option<(&Recon, Mv, i32)>,
    ) {
        let (px, py) = ((self.mbx * 16 + x) as i32, (self.mby * 16 + y) as i32);
        // SAFETY: the block is inside the macroblock; reference positions respect the
        // motion vector limits, so they are inside the padded planes; `tmp` holds two
        // 16x16 blocks.
        unsafe {
            let dst = self.rec[pl].add(y * self.rs + x);
            match r1 {
                None => mc_luma(r, pl, px * 4 + mv[0] as i32, py * 4 + mv[1] as i32, w, h, dst, self.rs),
                Some((rb, mvb, wt)) => {
                    // Straight from the planes where the positions are full or half
                    // sample ones.
                    let t = self.tmp.0.as_mut_ptr();
                    let (a, sa) = ref_ptr(r, pl, px * 4 + mv[0] as i32, py * 4 + mv[1] as i32, w, h, t);
                    let (b, sb) = ref_ptr(rb, pl, px * 4 + mvb[0] as i32, py * 4 + mvb[1] as i32, w, h, t.add(256));
                    self.bipred(dst, self.rs, a, sa, b, sb, w, h, wt);
                }
            }
        }
    }

    /// Chroma: eighth-sample bilinear interpolation.
    #[inline(always)]
    fn mc_chroma_block(&mut self, [x, y, w, h]: [usize; 4], (r, mv): (&Recon, Mv), r1: Option<(&Recon, Mv, i32)>) {
        let f = self.f;
        if f.p.full() {
            for pl in 1..3 {
                self.mc_luma_block(pl, [x, y, w, h], (r, mv), r1);
            }
            return;
        }
        let (px, py) = (self.mbx * 16 + x, self.mby * 16 + y);
        // Vectors count eighths of the rows of 4:2:0 chroma, quarters with 4:2:2.
        let tall = f.p.mb_ch == 16;
        let (v, vs) = if tall { (1, 1) } else { (2, 0) };
        let (cx, cy, cw, ch) = ((px / 2) as isize, (py / v) as isize, w / 2, h / v);
        let at = |mv: Mv| {
            let my = (mv[1] as i32) << vs;
            (cx + (mv[0] >> 3) as isize, cy + (my >> 3) as isize, (mv[0] & 7) as i32, my & 7)
        };
        let wi = match cw {
            8 => 0,
            4 => 1,
            _ => 2,
        };
        let cs = self.rsc;
        for pl in 0..2 {
            // SAFETY: as in `mc_luma_block`.
            unsafe {
                let dst = self.rec[1 + pl].add(y / v * self.rsc + x / 2);
                let (sx, sy, mx, my) = at(mv);
                let src = (if pl == 0 { &r.u } else { &r.v }).at(sx, sy);
                f.dsp.put_chroma(wi, dst, src, cs, ch as i32, mx, my);
                if let Some((rb, mvb, wt)) = r1 {
                    let (sx, sy, mx, my) = at(mvb);
                    let src = (if pl == 0 { &rb.u } else { &rb.v }).at(sx, sy);
                    if wt == 32 {
                        f.dsp.avg_chroma(wi, dst, src, cs, ch as i32, mx, my);
                    } else {
                        // The second prediction is made in place of the first.
                        let (mut first, mut second) = (Al([0 as Px; 128]), Al([0 as Px; 128]));
                        let (u, t) = (first.0.as_mut_ptr(), second.0.as_mut_ptr());
                        pixel::copy(u, 8, dst, self.rsc, cw, ch);
                        f.dsp.put_chroma(wi, dst, src, cs, ch as i32, mx, my);
                        pixel::copy(t, 8, dst, self.rsc, cw, ch);
                        f.dsp.biweight(wi + 1, u, t, 8, ch as i32, 64 - wt, wt);
                        pixel::copy(dst, self.rsc, u, 8, cw, ch);
                    }
                }
            }
        }
    }

    /// Apply explicit weights to a prediction in the reconstruction planes.
    #[inline(never)]
    fn weight_block<const P: u8>(&mut self, [x, y, w, h]: [usize; 4], weights: &crate::weight::Planes) {
        for (pl, wt) in weights.iter().enumerate() {
            let Some(wt) = wt else { continue };
            if P & if pl == 0 { LUMA } else { CHROMA } == 0 {
                continue;
            }
            let (c, stride) = if pl == 0 { (1, self.rs) } else { (16 / self.f.p.mb_cw, self.rsc) };
            let v = if pl == 0 { 1 } else { 16 / self.f.p.mb_ch };
            let wi = (w / c == 8) as usize + 2 * (w / c == 4) as usize;
            // SAFETY: the block, 16, 8 or 4 samples wide, is inside the macroblock.
            unsafe {
                let p = self.rec[pl].add(y / v * stride + x / c);
                self.f.dsp.weight(wi, p, stride, h / v, *wt);
            }
        }
    }

    /// Combine two luma predictions; `wt` is the weight of the second in 64ths.
    ///
    /// # Safety
    /// All pointers must be valid for `h` rows of `w` samples.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn bipred(
        &self,
        dst: *mut Px,
        ds: usize,
        a: *const Px,
        sa: usize,
        b: *const Px,
        sb: usize,
        w: usize,
        h: usize,
        wt: i32,
    ) {
        // SAFETY: guaranteed by the caller; the scratch blocks hold 16x16 samples.
        unsafe {
            if wt == 32 {
                pixel::avg2(dst, ds, a, sa, b, sb, w, h);
                return;
            }
            let (mut p, mut q) = (Al([0 as Px; 256]), Al([0 as Px; 256]));
            pixel::copy(p.0.as_mut_ptr(), 16, a, sa, w, h);
            pixel::copy(q.0.as_mut_ptr(), 16, b, sb, w, h);
            self.f.dsp.biweight((w == 8) as usize, p.0.as_mut_ptr(), q.0.as_ptr(), 16, h as i32, 64 - wt, wt);
            pixel::copy(dst, ds, p.0.as_ptr(), 16, w, h);
        }
    }

    tuned!(fn bi_satd = bi_satd_body, bi_satd_avx2, bi_satd_base(&mut .self, x: usize, y: usize, w: usize, h: usize, r: [i8; 2], mv: [Mv; 2]) -> u32);

    /// SATD of a bi-predicted luma block (`x`, `y`, `w`, `h` in samples within the
    /// macroblock) with reference indices `r` and vectors `mv`.
    #[inline(always)]
    fn bi_satd_body(&mut self, x: usize, y: usize, w: usize, h: usize, r: [i8; 2], mv: [Mv; 2]) -> u32 {
        let _prof = crate::prof::guard(crate::prof::BI);
        let f = self.f;
        let (px, py) = ((self.mbx * 16 + x) as i32 * 4, (self.mby * 16 + y) as i32 * 4);
        let wt = f.bipred_weight(r[0], r[1]);
        // SAFETY: as in `mc_block`; `tmp` holds four 16x16 blocks.
        unsafe {
            let t = self.tmp.0.as_mut_ptr();
            let (ra, rb) = (f.refs[0][r[0] as usize], f.refs[1][r[1] as usize]);
            let (a, sa) = ref_ptr(ra, 0, px + mv[0][0] as i32, py + mv[0][1] as i32, w, h, t);
            let (b, sb) = ref_ptr(rb, 0, px + mv[1][0] as i32, py + mv[1][1] as i32, w, h, t.add(256));
            let d = t.add(512);
            self.bipred(d, 16, a, sa, b, sb, w, h, wt);
            pixel::satd(self.src[0].add(y * self.ss + x), self.ss, d, 16, w, h)
        }
    }

    /// Motion compensate a whole candidate into the reconstruction planes.
    pub(crate) fn mc_motion(&mut self, m: &Motion) {
        self.mc_planes::<{ LUMA | CHROMA }>(m);
    }

    tuned!(fn mc_planes[const P: u8][P] = mc_planes_body, mc_planes_avx2, mc_planes_base(&mut .self, m: &Motion));

    /// [`MbEnc::mc_motion`] for some of the planes only.
    #[inline(always)]
    fn mc_planes_body<const P: u8>(&mut self, m: &Motion) {
        let f = self.f;
        let np = match m.part {
            PART_16X16 => 1,
            PART_8X8 => 4,
            _ => 2,
        };
        for i in 0..np {
            let (x4, y4, w4, h4) = part_geom(m.part, i);
            let get = |l: usize| (f.refs[l][m.refi[l][i] as usize], m.mv[l][i]);
            let at = [x4 * 4, y4 * 4, w4 * 4, h4 * 4];
            match (m.uses(0, i), m.uses(1, i)) {
                (true, false) => {
                    self.mc_block::<P>(at, get(0), None);
                    if let Some(w) = f.wp.get(m.refi[0][i] as usize) {
                        self.weight_block::<P>(at, w);
                    }
                }
                (false, _) => self.mc_block::<P>(at, get(1), None),
                _ => {
                    let ((ra, mva), (rb, mvb)) = (get(0), get(1));
                    let wt = f.bipred_weight(m.refi[0][i], m.refi[1][i]);
                    self.mc_block::<P>(at, (ra, mva), Some((rb, mvb, wt)))
                }
            }
        }
    }

    tuned!(pub(crate) fn enc_luma_inter = enc_luma_inter_body, enc_luma_inter_avx2, enc_luma_inter_base(&mut .self, md: &mut MbData, t8: bool, dry: bool) -> u8);

    /// Transform and quantise the luma residual of an inter macroblock (prediction in
    /// the reconstruction plane), drop blocks that are not worth their bits, and
    /// (unless `dry`) reconstruct. Returns the luma coded block pattern; a `dry` run
    /// leaves everything else alone and stops as soon as it is known not to be 0.
    #[inline(always)]
    fn enc_luma_inter_body(&mut self, md: &mut MbData, t8: bool, dry: bool) -> u8 {
        self.enc_plane_inter(0, &mut md.luma, t8, dry)
    }

    tuned!(pub(crate) fn enc_more_inter = enc_more_inter_body, enc_more_inter_avx2, enc_more_inter_base(&mut .self, pl: usize, t8: bool, dry: bool) -> u8);

    /// The same for Cb or Cr of 4:4:4 video (`pl` 1 and 2).
    #[inline(always)]
    fn enc_more_inter_body(&mut self, pl: usize, t8: bool, dry: bool) -> u8 {
        self.enc_plane_inter(pl, &mut self.more()[pl - 1].luma, t8, dry)
    }

    /// [`Self::enc_plane_inter`] without loss.
    fn raw_plane_inter(&mut self, pl: usize, luma: &mut [i16; 256], t8: bool, dry: bool) -> u8 {
        if dry {
            // SAFETY: the macroblock is inside both planes.
            let sad = unsafe { pixel::sad(self.src[pl], self.ss, self.rec[pl], self.rs, 16, 16) };
            return if sad == 0 { 0 } else { 15 };
        }
        let st = self.f.st;
        let (mut cbp, mut nzmask) = (0, 0u16);
        for (b, lv) in luma.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let (x, y) = (b & 1, b >> 1);
            let r = self.raw::<64>(pl, 8 * x, 8 * y, 8, Along::No);
            let any = r != [0; 64];
            cbp |= (any as u8) << b;
            if t8 {
                for (l, &at) in lv.iter_mut().zip(&ZIGZAG8) {
                    *l = r[at as usize];
                }
                self.set_nnz8(pl, b, lv, r.iter().filter(|&&l| l != 0).count() as u32);
                nzmask |= (any as u16 * 0x33) << (x * 2 + y * 8);
                continue;
            }
            for (k, lv) in lv.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let nz;
                (*lv, nz) = Self::raw_levels(&r, 8, 4 * (k & 1), 4 * (k >> 1), 0);
                let (x, y) = (2 * x + (k & 1), 2 * y + (k >> 1));
                self.counts(pl).set(st.g.b4(self.mbx * 4 + x, self.mby * 4 + y), nz);
                nzmask |= ((nz != 0) as u16) << (y * 4 + x);
            }
        }
        if pl == 0 {
            st.nzmask.set(st.g.mb(self.mbx, self.mby), nzmask);
        }
        cbp
    }

    #[inline(always)]
    fn enc_plane_inter(&mut self, pl: usize, luma: &mut [i16; 256], t8: bool, dry: bool) -> u8 {
        if self.f.p.lossless {
            return self.raw_plane_inter(pl, luma, t8, dry);
        }
        let f = self.f;
        let st = f.st;
        let (nnz, cats, qp) = (self.counts(pl), categories(pl), self.qp_of(pl));
        let mut q = qparams(qp, false);
        let mut dead = f.qt.dead4[qp as usize];
        if dry && f.p.skip_bias != 16 {
            // As if a little less rounded to nothing than the plain quantiser drops.
            q.bias = (1u32 << q.shift) / 64 * f.p.skip_bias;
            dead = dead.map(|v| (v as i32 * (64 - f.p.skip_bias as i32) / 48) as Coef);
        }
        let mut cbp = 0u8;
        let mut nzmask = 0u16;
        let mut total = 0u32;
        let mut score8 = [0u32; 4];
        // Rate-distortion optimised quantisation has already dropped what is not worth it.
        let dec8 = if self.rdoq { 0 } else { 4 };
        let (zs4, zs8) =
            if f.bare > 0 && !dry { (u32::MAX, u32::MAX) } else { (f.qt.zsad4[qp as usize], f.qt.zsad8[qp as usize]) };
        // For the skip test of the fastest presets it is enough that they very likely do.
        let zq = if dry { zs4 * f.p.skip_sad } else { zs4 };
        // SAD of the four 8x8 quadrants: small ones are known to quantise to nothing.
        // SAFETY: the macroblock is inside both planes.
        let sad8 = unsafe { pixel::sad_quads(self.src[pl], self.ss, self.rec[pl], self.rs) };
        if dry && sad8.iter().any(|&s| s > zs4.saturating_mul(f.p.skip_limit)) {
            return 15;
        }
        let mut alive = 15;
        if dry && !t8 {
            if sad8.iter().all(|&s| s <= zq) {
                return 0;
            }
            // SAFETY: as above.
            alive = unsafe { pixel::alive_quads(self.src[pl], self.ss, self.rec[pl], self.rs, dead) };
            if alive == 0 {
                return 0;
            }
        }
        // The quantised blocks in raster order, for the reconstruction.
        let mut levels = Al([[0 as Coef; 64]; 4]);
        let mut count = [0u8; 16];
        if t8 {
            let mut masks = [None; 4];
            if !self.rdoq || dry {
                for b in [0, 2] {
                    if sad8[b] > zs8 && sad8[b + 1] > zs8 {
                        let out = (&mut levels.0[b..b + 2]).try_into().expect("two blocks");
                        let q = pixel::Quant { mf: &f.qt.mf8[q.m], bias: q.bias << 1, shift: q.shift + 1 };
                        // SAFETY: the upper or lower half of the macroblock is inside both planes.
                        let m = unsafe {
                            let (src, pred) = (self.src[pl].add(b * 4 * self.ss), self.rec[pl].add(b * 4 * self.rs));
                            pixel::residual8_pair(src, self.ss, pred, self.rs, out, q)
                        };
                        (masks[b], masks[b + 1]) = (Some(m[0]), Some(m[1]));
                    }
                }
            }
            for b in 0..4 {
                let (x, y) = (b & 1, b >> 1);
                if sad8[b] <= zs8 {
                    luma[64 * b..64 * b + 64].fill(0);
                    continue;
                }
                let c = &mut levels.0[b];
                // SAFETY: the 8x8 block is inside both planes.
                let mask = masks[b].unwrap_or_else(|| unsafe {
                    let src = self.src[pl].add(y * 8 * self.ss + x * 8);
                    self.tq8(src, self.rec[pl].add(y * 8 * self.rs + x * 8), c, &q, self.rdoq && !dry, cats[3])
                });
                let lv = &mut luma[64 * b..64 * b + 64];
                if mask == 0 {
                    lv.fill(0);
                    continue;
                }
                let scan = scan8(c, mask, (&mut *lv).try_into().unwrap());
                count[4 * b] = mask.count_ones() as u8;
                score8[b] = decimate_score(lv, scan, &DECIMATE8);
                if score8[b] < dec8 {
                    lv.fill(0);
                    score8[b] = 0;
                } else {
                    cbp |= 1 << b;
                    total += score8[b];
                }
            }
        } else {
            for b in 0..4 {
                if sad8[b] <= zq || alive & (1 << b) == 0 {
                    if !dry {
                        luma[64 * b..64 * b + 64].fill(0);
                    }
                    continue;
                }
                let c8 = &mut levels.0[b];
                // SAFETY: the 8x8 block is inside both planes.
                let (_, mask) = unsafe {
                    let src = self.src[pl].add((b >> 1) * 8 * self.ss + (b & 1) * 8);
                    let rec = self.rec[pl].add((b >> 1) * 8 * self.rs + (b & 1) * 8);
                    self.tq4::<false>((src, self.ss), (rec, self.rs), c8, &q, self.rdoq && !dry, cats[2])
                };
                if mask == 0 {
                    if !dry {
                        luma[64 * b..64 * b + 64].fill(0);
                    }
                    continue;
                }
                let mut unused = [0; 64];
                let lv = if dry { &mut unused } else { (&mut luma[64 * b..64 * b + 64]).try_into().unwrap() };
                let (nz, big) = pixel::scan4x4(c8, lv);
                let score = decimate4x4(nz, big);
                for (k, n) in count[4 * b..4 * b + 4].iter_mut().enumerate() {
                    *n = ((nz >> (16 * k)) as u16).count_ones() as u8;
                }
                if score < if dry { f.p.skip_score * 2 / 3 } else { dec8 } {
                    if !dry {
                        luma[64 * b..64 * b + 64].fill(0);
                    }
                } else {
                    cbp |= 1 << b;
                    total += score;
                }
                if dry && total >= f.p.skip_score {
                    return cbp;
                }
            }
        }
        if cbp != 0 && total < if dry { f.p.skip_score } else { dec8 * 3 / 2 } {
            if !dry {
                luma.fill(0);
            }
            cbp = 0;
        }
        if dry {
            return cbp;
        }
        // ---- reconstruction and neighbour state
        for b in 0..4 {
            let (bx, by) = (b & 1, b >> 1);
            if t8 {
                let lv = &luma[64 * b..64 * b + 64];
                let nz = if cbp & (1 << b) != 0 { count[4 * b] as u32 } else { 0 };
                self.set_nnz8(pl, b, lv, nz);
                if nz != 0 {
                    nzmask |= 0x33 << (bx * 2 + by * 8);
                    let c = &mut levels.0[b];
                    dequant8(c, &f.qt.v8[q.m], q.div6);
                    // SAFETY: the 8x8 block is inside the plane.
                    unsafe { f.dsp.idct8_add(self.rec[pl].add(by * 8 * self.rs + bx * 8), self.rs, c.as_mut_ptr()) };
                }
            } else {
                let at = st.g.b4(self.mbx * 4 + 2 * bx, self.mby * 4 + 2 * by);
                if cbp & (1 << b) == 0 {
                    nnz.set_run::<2>(at, 0);
                    nnz.set_run::<2>(at + st.g.s4, 0);
                    continue;
                }
                let n = [0, 1, 2, 3].map(|k| count[4 * b + k]);
                nnz.put_run(at, [n[0], n[1]]);
                nnz.put_run(at + st.g.s4, [n[2], n[3]]);
                let set = |k: usize| (n[k] != 0) as u16;
                nzmask |= (set(0) | set(1) << 1 | set(2) << 4 | set(3) << 5) << (2 * bx + 8 * by);
                // SAFETY: the 8x8 block is inside the plane.
                unsafe {
                    let dst = self.rec[pl].add(by * 8 * self.rs + bx * 8);
                    pixel::add_residual4(&f.dsp, dst, self.rs, &mut levels.0[b], &f.qt.v4[q.m], q.div6, None);
                }
            }
        }
        if pl == 0 {
            st.nzmask.set(st.g.mb(self.mbx, self.mby), nzmask);
        }
        cbp
    }

    /// Choose between the 4x4 and the 8x8 transform for the inter prediction that is
    /// in the reconstruction plane.
    fn choose_t8(&self) -> bool {
        if !self.f.p.t8x8 {
            return false;
        }
        // SAFETY: the macroblock is inside both planes.
        unsafe {
            let a = pixel::satd(self.src[0], self.ss, self.rec[0], self.rs, 16, 16);
            let b = pixel::sa8d(self.src[0], self.ss, self.rec[0], self.rs, 16, 16);
            b < a
        }
    }

    tuned!(pub(crate) fn finish_inter = finish_inter_body, finish_inter_avx2, finish_inter_base(&mut .self, md: &mut MbData, m: &Motion));

    /// Write the neighbour arrays of an inter macroblock (motion is already there).
    #[inline(always)]
    fn finish_inter_body(&mut self, md: &mut MbData, m: &Motion) {
        let st = self.f.st;
        let g = st.g;
        let mbi = g.mb(self.mbx, self.mby);
        st.class.set(mbi, md.class);
        // What only the contexts of CABAC look at is not needed without them.
        let ctx = self.f.p.cabac || self.f.p.rd;
        if ctx {
            st.cbp.set(mbi, md.cbp);
            st.chroma_mode.set(mbi, 0);
        }
        st.qp.set(mbi, md.qp);
        st.t8x8.set(mbi, md.t8x8 as u8);
        st.uni.set(mbi, (m.part == PART_16X16) as u8);
        if md.class == SKIP {
            st.dcf.set(mbi, 0);
            st.nzmask.set(mbi, 0);
            md.cbp = 0;
        } else {
            st.dcf.set(mbi, st.dcf.get(mbi) & !1);
        }
        let direct = self.f.slice_type == SLICE_B && (md.class == SKIP || md.class == DIRECT);
        let skip = md.class == SKIP;
        for y in 0..4 {
            let idx = g.b4(self.mbx * 4, self.mby * 4 + y);
            st.i4mode.set_run::<4>(idx, 2);
            if ctx {
                st.mvd[0].set_run::<4>(idx, [0; 2]);
                st.mvd[1].set_run::<4>(idx, [0; 2]);
            }
            if skip {
                st.nnz.set_run::<4>(idx, 0);
            }
        }
        for y in 0..if ctx { 2 } else { 0 } {
            let idx = g.b8(self.mbx * 2, self.mby * 2 + y);
            for x in 0..2 {
                st.direct8.set(idx + x, (direct || m.pred[2 * y + x] == PRED_DIRECT) as u8);
            }
        }
        if skip {
            for y in 0..g.c4 {
                if self.f.p.full() {
                    let idx = g.b4(self.mbx * 4, self.mby * 4 + y);
                    st.nnzc[0].set_run::<4>(idx, 0);
                    st.nnzc[1].set_run::<4>(idx, 0);
                    continue;
                }
                let idx = g.chroma(self.mbx, self.mby, 2 * y);
                st.nnzc[0].set_run::<2>(idx, 0);
                st.nnzc[1].set_run::<2>(idx, 0);
            }
        }
        md.part = m.part;
        md.pred = m.pred;
        md.ref_idx = m.refi;
        if md.class == INTER {
            let np = match m.part {
                PART_16X16 => 1,
                PART_8X8 => 4,
                _ => 2,
            };
            for i in 0..np {
                let (x4, y4, w4, h4) = part_geom(m.part, i);
                for list in 0..2 {
                    if m.pred[i] == PRED_DIRECT || !(m.pred[i] == PRED_BI || m.pred[i] as usize == list) {
                        md.mvd[list][i] = [0; 2];
                        continue;
                    }
                    let d = [m.mv[list][i][0] - m.mvp[list][i][0], m.mv[list][i][1] - m.mvp[list][i][1]];
                    md.mvd[list][i] = d;
                    if !ctx {
                        continue;
                    }
                    let a = [d[0].unsigned_abs().min(66) as u8, d[1].unsigned_abs().min(66) as u8];
                    for y in y4..y4 + h4 {
                        let idx = g.b4(self.mbx * 4 + x4, self.mby * 4 + y);
                        for x in 0..w4 {
                            st.mvd[list].set(idx + x, a);
                        }
                    }
                }
            }
        }
    }

    /// Residual coding of an inter candidate whose prediction is in the
    /// reconstruction planes, with the given transform (`None`: by SATD). Sets `cbp`
    /// and `t8x8` in `md`.
    pub(crate) fn enc_inter_residual(&mut self, md: &mut MbData, t8: Option<bool>) {
        let t8 = t8.unwrap_or_else(|| self.choose_t8());
        let cl = self.enc_luma_inter(md, t8, false);
        if self.f.p.full() {
            md.cbp = (1..3).fold(cl, |c, pl| c | self.enc_more_inter(pl, t8, false));
            md.t8x8 = t8 && md.cbp != 0;
            self.f.st.dcf.set(self.f.st.g.mb(self.mbx, self.mby), 0);
            return;
        }
        let cc = self.enc_chroma(md, false);
        md.cbp = cl | (cc << 4);
        md.t8x8 = t8 && cl != 0;
    }

    /// The look-ahead's vector for this macroblock (quarter samples), scaled to
    /// reference `r` of `list` by display distance.
    fn hint_mv(&self, list: usize, r: usize) -> Mv {
        self.hint_at(list, r, 0, 0)
    }

    /// As [`MbEnc::hint_mv`], of the macroblock `dx`, `dy` further (inside the picture).
    fn hint_at(&self, list: usize, r: usize, dx: usize, dy: usize) -> Mv {
        let f = self.f;
        let Some(h) = f.hint[list] else { return [0; 2] };
        let g = f.st.g;
        let mv = h[(self.mby + dy).min(g.mb_h - 1) * g.mb_w + (self.mbx + dx).min(g.mb_w - 1)];
        let k = 4 * f.hint_scale[list];
        let (x, y) = (mv[0] as i32 * k, mv[1] as i32 * k);
        if r == 0 {
            return [x.clamp(-8000, 8000) as i16, y.clamp(-8000, 8000) as i16];
        }
        let d0 = (f.rec.display - f.refs[list][0].display) as i32;
        let d = (f.rec.display - f.refs[list][r].display) as i32;
        if d0 == 0 {
            return [0; 2];
        }
        [(x * d / d0).clamp(-8000, 8000) as i16, (y * d / d0).clamp(-8000, 8000) as i16]
    }

    /// The vector the co-located macroblock of the newest reference used, scaled to
    /// reference `r` of `list` by display distance.
    fn col_mv(&self, list: usize, r: usize) -> Mv {
        let f = self.f;
        let d = f.rec.display - f.refs[list][r].display;
        f.refs[list][0].col.scaled(f.st.g.mb_w, self.mbx, self.mby, d)
    }

    /// The motion through this macroblock that the first list 1 picture of a B picture
    /// had, scaled to reference `r` of `list`.
    fn temporal_mv(&self, list: usize, r: usize) -> Mv {
        let f = self.f;
        let d = f.rec.display - f.refs[list][r].display;
        f.refs[1][0].col.scaled(f.st.g.mb_w, self.mbx, self.mby, d)
    }

    // ------------------------------------------------------------------------------
    // Guidance by the source stream ([`fffmpeg_core::hints`])
    // ------------------------------------------------------------------------------

    /// Is this picture guided, and that way?
    #[inline(always)]
    fn guide_on(&self, stage: u32) -> bool {
        self.f.guide.as_ref().is_some_and(|g| g.stages & stage != 0)
    }

    /// The source's type of this macroblock (0: there are no hints). Of a picture that was
    /// scaled down, where several of the source's macroblocks are under this one: intra if
    /// one of them is, else in four parts.
    #[inline(always)]
    fn guide_type(&self) -> u16 {
        use fffmpeg_core::hints::*;
        let Some(g) = &self.f.guide else { return 0 };
        if !g.scaled() {
            return g.h.mb_type[self.mby * self.f.st.g.mb_w + self.mbx];
        }
        let t = [0, 1, 2, 3].map(|b| g.type_at(g.block(self.mbx * 2 + (b & 1), self.mby * 2 + (b >> 1))));
        if t.iter().any(|t| t & INTRA != 0) {
            INTRA_NXN
        } else if t.contains(&0) {
            0
        } else {
            P8X8
        }
    }

    /// The source's vector of 8x8 block `b`, scaled by display distance to reference `r` of
    /// `list`: of its two lists the one whose picture is nearer to that reference.
    fn guide_mv(&self, list: usize, r: usize, b: usize) -> Option<Mv> {
        let f = self.f;
        let g = f.guide.as_ref()?;
        let at = g.block(self.mbx * 2 + (b & 1), self.mby * 2 + (b >> 1));
        let (cur, to) = (f.rec.display, f.refs[list][r].display);
        // (Of a picture that was scaled down the vectors are shorter.)
        let size = [(g.size8[0] as i32, g.h.mb_w as i32 * 2), (g.size8[1] as i32, g.h.mb_h as i32 * 2)];
        let mut best: Option<(i64, Mv)> = None;
        for l in 0..2 {
            let Some(d) = g.display(g.h.ref_id[l][at]) else { continue };
            let off = (d - to).abs();
            if d == cur || best.is_some_and(|b| b.0 <= off) {
                continue;
            }
            let v = g.h.mv[l][at];
            let (n, den) = ((cur - to) as i32, (cur - d) as i32);
            let scale = |k: usize| {
                let (n, den) = (n * size[k].0, den * size[k].1);
                if n == den {
                    v[k]
                } else {
                    (v[k] as i32 * n / den).clamp(-8000, 8000) as i16
                }
            };
            best = Some((off, [scale(0), scale(1)]));
        }
        best.map(|b| b.1)
    }

    /// Does what the source did with this macroblock say something about it here? That takes
    /// the same reference pictures: from another one the motion between may be divided
    /// otherwise, and what was left out there may be needed.
    fn guide_same_refs(&self) -> bool {
        let f = self.f;
        let Some(g) = &f.guide else { return false };
        if g.stages & crate::config::GUIDE_FIT == 0 {
            return true;
        }
        let ours = |d: i64| f.refs.iter().any(|l| l.iter().any(|r| r.display == d));
        (0..4).all(|b| {
            let at = g.block(self.mbx * 2 + (b & 1), self.mby * 2 + (b >> 1));
            (0..2).all(|l| {
                let id = g.h.ref_id[l][at];
                id < 0 || g.display(id).is_some_and(ours)
            })
        })
    }

    /// Did the source code this macroblock in one piece, so that splitting it is not tried?
    fn guide_whole(&self) -> bool {
        use fffmpeg_core::hints::*;
        let t = self.guide_type();
        t & INTRA == 0
            && (self.guide_on(crate::config::GUIDE_PART) && t & (P16X16 | SKIP | DIRECT) != 0
                || self.guide_on(crate::config::GUIDE_PART_SKIP) && t & SKIP != 0)
            && self.guide_same_refs()
    }

    /// Did the source predict this macroblock from other pictures, so that intra coding is not tried?
    fn guide_inter(&self) -> bool {
        use fffmpeg_core::hints::*;
        let t = self.guide_type();
        t & INTRA == 0
            && (self.guide_on(crate::config::GUIDE_INTER) && t != 0
                || self.guide_on(crate::config::GUIDE_INTER_SKIP) && t & SKIP != 0)
            && self.guide_same_refs()
    }

    /// The way the source coded this macroblock, if that was intra and is to be taken.
    pub(crate) fn guide_intra(&self) -> Option<u8> {
        use fffmpeg_core::hints::*;
        let p = self.f.p;
        let on = self.guide_on(crate::config::GUIDE_INTRA) && !self.f.guide.as_ref().is_some_and(|g| g.scaled());
        if !(on && self.rd && p.rd_level >= 2) {
            return None;
        }
        match self.guide_type() {
            t if t & INTRA_16 != 0 => Some(I16X16),
            t if t & INTRA_NXN != 0 && t & T8X8 != 0 && p.i8x8 => Some(I8X8),
            t if t & INTRA_NXN != 0 && t & T8X8 == 0 && p.i4x4 => Some(I4X4),
            _ => None,
        }
    }

    /// Is reference `r` of `list` one the source's macroblock did without, while it used others?
    fn guide_skips_ref(&self, list: usize, r: usize) -> bool {
        let f = self.f;
        let Some(g) = f.guide.as_ref().filter(|g| g.stages & crate::config::GUIDE_REFS != 0) else { return false };
        let to = f.refs[list][r].display;
        let mut any = false;
        for b in 0..4 {
            let at = g.block(self.mbx * 2 + (b & 1), self.mby * 2 + (b >> 1));
            for l in 0..2 {
                match g.display(g.h.ref_id[l][at]) {
                    Some(d) if d == to => return false,
                    Some(_) => any = true,
                    None => {}
                }
            }
        }
        any && self.guide_same_refs()
    }

    /// SATD of both chroma planes for one vector into list 0 reference `r`. The prediction is
    /// made in the reconstruction planes.
    fn chroma_satd(&mut self, at: [usize; 4], r: usize, mv: Mv) -> u32 {
        let f = self.f;
        self.mc_chroma_block(at, (f.refs[0][r], mv), None);
        if let Some(w) = f.wp.get(r) {
            self.weight_block::<CHROMA>(at, w);
        }
        let (c, v) = (16 / f.p.mb_cw, 16 / f.p.mb_ch);
        let [x, y, w, h] = [at[0] / c, at[1] / v, at[2] / c, at[3] / v];
        // SAFETY: the block is inside the macroblock.
        [1, 2]
            .iter()
            .map(|&k| unsafe {
                let (src, rec) = (self.src[k].add(y * self.ssc + x), self.rec[k].add(y * self.rsc + x));
                pixel::satd(src, self.ssc, rec, self.rsc, w, h)
            })
            .sum()
    }

    /// Search one partition in one reference picture of `list`. A cost of `limit` and more loses
    /// and need not be exact.
    fn search_part(
        &mut self,
        list: usize,
        part: u8,
        i: usize,
        r: usize,
        mvp: Mv,
        cands: &[Mv],
        limit: u32,
        limit_sad: u32,
    ) -> (Mv, u32) {
        let _prof = crate::prof::guard(crate::prof::ME);
        let f = self.f;
        let p = f.p;
        let (x4, y4, w4, h4) = part_geom(part, i);
        let (x, y) = ((self.mbx * 16 + x4 * 4) as i32, (self.mby * 16 + y4 * 4) as i32);
        let (lo, hi) = self.limits(x, y, w4 * 4, h4 * 4, if list == 0 { r } else { usize::MAX });
        // The source's vectors of the blocks of this partition are starting points, too.
        let mut with = [[0i16; 2]; 15];
        let mut guided = false;
        let cands = if self.guide_on(crate::config::GUIDE_MV) {
            let mut n = cands.len().min(11);
            with[..n].copy_from_slice(&cands[..n]);
            for by in y4 / 2..(y4 + h4) / 2 {
                for bx in x4 / 2..(x4 + w4) / 2 {
                    if let Some(v) = self.guide_mv(list, r, by * 2 + bx) {
                        with[n] = v;
                        n += 1;
                        guided = true;
                    }
                }
            }
            &with[..n]
        } else {
            cands
        };
        let guided = guided && self.guide_on(crate::config::GUIDE_QUICK) && self.guide_same_refs();
        // Where the blocks around had nothing of a wide search it is not worth it, but now and then.
        let mbi = f.st.g.mb(self.mbx, self.mby);
        let mut wide = p.me_wide << MORE;
        if (self.mbx + self.mby) % p.me_wide_every != 0 {
            let w = |i: usize| f.st.wide.get(i);
            if w(mbi - 1) == 1 && w(mbi - f.st.g.smb) == 1 && w(mbi - f.st.g.smb + 1) != 2 {
                f.st.wide.set(mbi, 1);
                wide = u32::MAX / 256;
            }
        }
        let mut range = p.me_range;
        if self.light && self.smooth && f.gradient > 0.0 && part == PART_16X16 && p.soft_range > 0 {
            // The steps of a gradient go far for little: the same level is many samples away.
            (wide, range) = (0, p.soft_range);
        }
        let me = MeBlock {
            // SAFETY: the partition is inside the source macroblock.
            src: unsafe { self.src[0].add(y4 * 4 * self.ss + x4 * 4) },
            ss: self.ss,
            r: match f.weighted.get(r) {
                Some(Some(planes)) => planes,
                _ => &f.refs[list][r].luma,
            },
            x,
            y,
            w: w4 * 4,
            h: h4 * 4,
            mvp,
            lambda: self.lambda,
            wide,
            quick: p.part_quick && part != PART_16X16 || guided,
            hpel_sad: p.hpel_sad,
            limit: if p.rd_level >= 2 { limit } else { u32::MAX },
            limit_sad: match limit_sad.checked_div(p.sad_near) {
                Some(more) if limit != u32::MAX => limit_sad.saturating_add(more),
                _ => u32::MAX,
            },
            qpel_side: p.qpel_side,
            lo,
            hi,
        };
        let found = me.search(p.me, range, cands, p.subme);
        if found.wide > 0 {
            f.st.wide.set(mbi, found.wide.max(f.st.wide.get(mbi)));
        }
        self.last_sad = found.sad;
        let found = (found.mv, found.cost);
        if found.1 >= limit || !(p.chroma_me && p.subme > 0 && self.rd && f.slice_type == SLICE_P) {
            return found;
        }
        (found.0, found.1 + self.chroma_satd([x4 * 4, y4 * 4, w4 * 4, h4 * 4], r, found.0))
    }

    pub(crate) fn encode_p(&mut self, md: &mut MbData) {
        let f = self.f;
        let p = f.p;
        let st = f.st;
        let g = st.g;
        let lambda = self.lambda;
        let nref = f.refs[0].len();
        let pskip = self.pskip_mv();
        let (plo, phi) = self.limits((self.mbx * 16) as i32, (self.mby * 16) as i32, 16, 16, 0);
        let pskip_ok = (0..2).all(|k| (pskip[k] as i32) >= plo[k] && (pskip[k] as i32) <= phi[k]);
        let skip_motion = Motion {
            part: PART_16X16,
            pred: [PRED_L0; 4],
            refi: [[0; 4], [-1; 4]],
            mv: [[pskip; 4], [[0; 2]; 4]],
            mvp: [[pskip; 4], [[0; 2]; 4]],
            cost: 0,
        };

        // ---- early skip: the prediction at the skip vector leaves no residual
        let mut skip_cost = 0;
        // Is the prediction at the skip vector still in the reconstruction plane? (With `quick_intra`,
        // choosing the intra mode does not write there.)
        let mut kept = false;
        // What another vector has to beat for the macroblock not to be skipped after all.
        let mut doubt = 0;
        if p.fast_pskip && pskip_ok {
            self.mc_planes::<LUMA>(&skip_motion);
            kept = p.quick_intra && !p.lossless;
            if self.rd {
                // SAFETY: the macroblock is inside both planes.
                skip_cost = unsafe { pixel::satd(self.src[0], self.ss, self.rec[0], self.rs, 16, 16) };
            }
            let sure = self.skips_early(md, &skip_motion);
            if sure == Some(0) {
                self.set_motion_all(&skip_motion);
                md.class = SKIP;
                md.t8x8 = false;
                self.finish_inter(md, &skip_motion);
                self.n_skip += 1;
                return;
            }
            doubt = sure.unwrap_or(0);
        }

        if f.bare > 0 {
            return self.encode_bare(md, pskip_ok.then_some(&skip_motion));
        }

        let nref = if self.light { 1 } else { nref };
        // ---- 16x16
        let idx = g.b4(self.mbx * 4, self.mby * 4);
        let mut best = Motion { cost: u32::MAX, ..skip_motion };
        let mut mv16s = [[0i16; 2]; 16];
        let mut c16s = [u32::MAX; 16];
        let mut bsad = u32::MAX;
        for r in 0..nref {
            if r > 0 && self.guide_skips_ref(0, r) {
                continue;
            }
            if f.refresh.is_some() {
                // Nothing within reach that is right?
                let (lo, hi) = self.limits((self.mbx * 16) as i32, (self.mby * 16) as i32, 16, 16, r);
                if self.fresh_cols(r) == Some(0) || lo[0] > hi[0] {
                    continue;
                }
            }
            let mvp = self.part_mvp(0, PART_16X16, 0, r as i8);
            let cands = [
                [0, 0],
                st.mv[0].get(idx - 1),
                st.mv[0].get(idx - g.s4),
                st.mv[0].get(idx - g.s4 + 4),
                if r == 0 { pskip } else { mvp },
                self.hint_mv(0, r),
                self.col_mv(0, r),
                st.mv[0].get(idx - g.s4 - 1),
                self.hint_at(0, r, 1, 0),
                self.hint_at(0, r, 0, 1),
            ];
            let (mv, c) = self.search_part(0, PART_16X16, 0, r, mvp, &cands, best.cost, bsad);
            mv16s[r] = mv;
            let cost = c + lambda * (1 + ref_bits(r, nref));
            c16s[r] = cost;
            if cost < best.cost {
                bsad = self.last_sad;
                best.cost = cost;
                best.refi[0] = [r as i8; 4];
                best.mv[0] = [mv; 4];
                best.mvp[0] = [mvp; 4];
            }
            if r == 0 && best.cost > doubt && doubt > 0 {
                self.enc_skip(md, &skip_motion);
                self.n_skip += 1;
                return;
            }
        }
        let mut all = Cands::default();
        all.push(best, INTER);
        // ---- smaller partitions, with the reference of the 16x16 winner
        if p.p8x8 && !self.light && best.cost > lambda * p.part_min[0] && !self.guide_whole() {
            let (r16, c16) = (best.refi[0][0], best.cost);
            // Blocks may prefer another picture than the whole macroblock does.
            let each = nref > 1 && p.rd_level >= 2;
            // Only the best candidate counts: one that has lost need not be finished.
            let one = p.rd_level < 2;
            let mut m8 = Motion { part: PART_8X8, cost: lambda * (5 + 4), ..best };
            for i in 0..4 {
                let (x4, y4, w4, h4) = part_geom(PART_8X8, i);
                let (mut bp, mut bsad) = (u32::MAX, u32::MAX);
                for r in std::iter::once(r16).chain((0..nref as i8).filter(|&r| r != r16)) {
                    let c = c16s[r as usize];
                    let close = c != u32::MAX && c as u64 * 64 <= c16 as u64 * p.ref_slack as u64;
                    if r != r16 && !(each && close) {
                        continue;
                    }
                    let mvp = self.part_mvp(0, PART_8X8, i, r);
                    let (mv, c) = self.search_part(0, PART_8X8, i, r as usize, mvp, &[mv16s[r as usize]], bp, bsad);
                    let c = c + lambda * ref_bits(r as usize, nref);
                    if c < bp {
                        bp = c;
                        bsad = self.last_sad;
                        m8.refi[0][i] = r;
                        m8.mv[0][i] = mv;
                        m8.mvp[0][i] = mvp;
                    }
                }
                m8.cost += bp;
                if one && m8.cost as u64 * 64 >= best.cost as u64 * p.rect_slack.max(64) as u64 {
                    m8.cost = u32::MAX;
                    break;
                }
                self.set_motion(0, x4, y4, w4, h4, m8.refi[0][i], m8.mv[0][i]);
            }
            all.push(m8, INTER);
            let (mv8, r8) = (m8.mv[0], m8.refi[0]);
            if m8.cost < best.cost {
                best = m8;
            }
            // Rectangles are only worth trying when splitting helped at all.
            if m8.cost as u64 * 64 < best.cost as u64 * p.rect_slack as u64 {
                for part in [PART_16X8, PART_8X16] {
                    let mut m = Motion { part, cost: lambda * 3, ..best };
                    for i in 0..2 {
                        let (x4, y4, w4, h4) = part_geom(part, i);
                        let (a, b) = if part == PART_16X8 { (2 * i, 2 * i + 1) } else { (i, i + 2) };
                        let (mut bp, mut bsad) = (u32::MAX, u32::MAX);
                        let mut last = -1;
                        for r in [r8[a], r8[b]] {
                            if r == last {
                                continue;
                            }
                            last = r;
                            let mvp = self.part_mvp(0, part, i, r);
                            let cands = [mv8[a], mv8[b], mv16s[r as usize]];
                            let (mv, c) = self.search_part(0, part, i, r as usize, mvp, &cands, bp, bsad);
                            let c = c + lambda * ref_bits(r as usize, nref);
                            if c < bp {
                                bp = c;
                                bsad = self.last_sad;
                                m.refi[0][i] = r;
                                m.mv[0][i] = mv;
                                m.mvp[0][i] = mvp;
                            }
                        }
                        m.cost += bp;
                        if one && m.cost >= best.cost {
                            break;
                        }
                        self.set_motion(0, x4, y4, w4, h4, m.refi[0][i], m.mv[0][i]);
                    }
                    all.push(m, INTER);
                    if m.cost < best.cost {
                        best = m;
                    }
                }
            }
        }
        if self.rd {
            self.cost_sum += best.cost as u64;
            let skip = (pskip_ok && self.near(skip_cost, best.cost)).then_some(&skip_motion);
            self.decide_rd(md, &mut all, skip, pskip);
            return;
        }
        // ---- intra
        let i16 = if self.intra_rivals() { self.i16_decide() } else { (0, u32::MAX) };
        if i16.1 < best.cost + best.cost / 4 {
            kept = false;
            if let Some(c) = self.encode_intra(md, i16, best.cost) {
                self.cost_sum += c as u64;
                self.n_intra += 1;
                return;
            }
        }
        // ---- encode the inter winner
        self.cost_sum += best.cost as u64;
        self.set_motion_all(&best);
        if kept && best.part == PART_16X16 && best.refi[0][0] == 0 && best.mv[0][0] == pskip {
            self.mc_planes::<CHROMA>(&best);
        } else {
            self.mc_motion(&best);
        }
        self.enc_inter_residual(md, None);
        self.settle_inter(md, &best, INTER, pskip);
        if md.class == SKIP {
            self.n_skip += 1;
        }
    }

    /// Is intra coding worth a try, as far as the look-ahead can tell?
    #[inline(always)]
    fn intra_rivals(&self) -> bool {
        let Some((inter, intra)) = self.f.look.filter(|_| self.f.p.intra_look > 0) else { return true };
        let k = self.mby * self.f.st.g.mb_w + self.mbx;
        inter[k] as u32 * self.f.p.intra_look >= intra[k] as u32 * 64
    }

    /// Code a macroblock of a P picture that must be small: intra coded with nothing but DC levels,
    /// or skipped (with motion `skip`) if that is not much further from the source. How much is
    /// allowed grows with [`FrameEnc::bare`].
    fn encode_bare(&mut self, md: &mut MbData, skip: Option<&Motion>) {
        let i16 = self.i16_decide();
        let _ = self.encode_intra(md, i16, u32::MAX);
        if let Some(m) = skip {
            // SAFETY: the macroblock is inside both planes.
            let far = |s: &Self| unsafe { pixel::satd(s.src[0], s.ss, s.rec[0], s.rs, 16, 16) } as u64;
            let intra = far(self);
            self.mc_planes::<LUMA>(m);
            let allowed = [8, 8, 10, 12, 16, 20, 28, 40][self.f.bare as usize % 8];
            if self.f.bare >= super::encoder::MOST_BARE || far(self) * 8 <= intra * allowed {
                self.enc_skip(md, m);
                self.n_skip += 1;
                return;
            }
            let _ = self.encode_intra(md, i16, u32::MAX);
        }
        self.n_intra += 1;
    }

    /// Code the macroblock as skipped with motion `m`.
    fn enc_skip(&mut self, md: &mut MbData, m: &Motion) {
        self.set_motion_all(m);
        self.mc_motion(m);
        md.class = SKIP;
        md.t8x8 = false;
        md.cbp = 0;
        self.finish_inter(md, m);
    }

    /// Code the macroblock with motion `m` and its residual. `class` is `INTER` or
    /// `DIRECT`; a macroblock that ends up without residual and with the predicted
    /// motion (`pskip` in P pictures) becomes a skip.
    fn enc_inter(&mut self, md: &mut MbData, m: &Motion, class: u8, t8: Option<bool>, pskip: Mv) {
        self.set_motion_all(m);
        self.mc_motion(m);
        self.enc_inter_residual(md, t8);
        self.settle_inter(md, m, class, pskip);
    }

    /// The class of an inter macroblock whose residual is coded, and its neighbour arrays.
    fn settle_inter(&mut self, md: &mut MbData, m: &Motion, class: u8, pskip: Mv) {
        md.class = class;
        if md.cbp == 0 {
            let skip = if self.f.slice_type == SLICE_B {
                class == DIRECT
            } else {
                m.part == PART_16X16 && m.refi[0][0] == 0 && m.mv[0][0] == pskip
            };
            if skip {
                md.class = SKIP;
            }
        }
        self.finish_inter(md, m);
    }

    tuned!(pub(crate) fn rd_cost = rd_cost_body, rd_cost_avx2, rd_cost_base(&mut .self, md: &MbData) -> u64);

    /// Rate-distortion cost of the macroblock as it is coded now: squared error plus
    /// lambda times the bits of its syntax elements (estimated with the context
    /// states so far).
    #[inline(always)]
    fn rd_cost_body(&mut self, md: &MbData) -> u64 {
        let f = self.f;
        // SAFETY: the macroblock is inside all planes.
        let d = unsafe {
            pixel::ssd(self.src[0], self.ss, self.rec[0], self.rs, 16, 16)
                + pixel::ssd(self.src[1], self.ssc, self.rec[1], self.rsc, f.p.mb_cw, f.p.mb_ch)
                + pixel::ssd(self.src[2], self.ssc, self.rec[2], self.rsc, f.p.mb_cw, f.p.mb_ch)
        };
        // (In an I picture there is no other way.)
        let harm = if is_intra(md.class) && f.slice_type != SLICE_I { self.deblock_harm() } else { 0 };
        let mut d = d + harm;
        if (d as u64) << 8 <= self.enough && d > 0 {
            d += self.blotches();
        }
        if (d as u64) << 8 > self.enough {
            return (d as u64) << 8;
        }
        let n = if f.p.full() { NUM_CTX } else { FEW_CTX };
        self.states[..n].copy_from_slice(&self.live.states[..n]);
        let mut c = CabacCost::new(&mut self.states);
        let mut cs = CabacMbState::default();
        write_mb_cabac(&mut c, f.st, md, self.mbx, self.mby, &f.env, 0, &mut cs);
        ((d as u64) << 8) + ((self.lambda2 as u64 * c.bits as u64) >> 4)
    }

    /// Is skipping, whose prediction is `skip` (SATD) away, a rival for a macroblock that
    /// can be had for `best`? (Always without texture, where SATD says little.)
    fn near(&self, skip: u32, best: u32) -> bool {
        self.soft || skip as u64 * 64 <= best as u64 * self.f.p.skip_near as u64
    }

    /// Choose between skip, intra and the inter candidates by rate-distortion cost, and
    /// leave the macroblock coded as the winner.
    fn decide_rd(&mut self, md: &mut MbData, cands: &mut Cands, skip: Option<&Motion>, pskip: Mv) {
        let _prof = crate::prof::guard(crate::prof::RD);
        let level = self.f.p.rd_level;
        // (The vectors of a gradient are worth a closer look, which is quick there.)
        let level = if level == 2 && (self.light || self.smooth) { 3 } else { level };
        // (Where skipping is lossless it has been chosen already.)
        let skip = skip.filter(|_| !self.f.p.lossless);
        let (best, class) = cands.best();
        let mut win = (u64::MAX, 2u8);
        if let Some(sm) = skip {
            self.enc_skip(md, sm);
            win = (self.rd_cost(md), 0);
        }
        // Intra coding is worth a try when its SATD cost comes near (measured).
        let limit = best.cost.saturating_add(best.cost / self.f.p.intra_near);
        let i16 = if self.guide_inter() { (0, u32::MAX) } else { self.i16_decide() };
        // (With several candidates it comes after them: it is given up when it cannot win.)
        let late = level >= 2;
        if !late && i16.1 < limit && self.encode_intra(md, i16, limit).is_some() {
            let j = self.rd_cost(md);
            if j < win.0 {
                win = (j, 1);
            }
        }
        if level < 2 {
            self.enc_inter(md, &best, class, None, pskip);
            // Without a rival there is nothing to compare.
            if win.0 != u64::MAX && self.rd_cost(md) > win.0 {
                if win.1 == 0 {
                    self.enc_skip(md, skip.unwrap());
                } else {
                    let _ = self.encode_intra(md, i16, limit);
                }
            }
        } else {
            // What has been tried, by cost: 0 is skipping, 1 intra coding, 2 and up the inter
            // candidates.
            let mut trials = [(u64::MAX, 0usize, false); 10];
            let mut n = 0;
            if win.0 != u64::MAX {
                (trials[0], n) = ((win.0, win.1 as usize, false), 1);
            }
            // Where every candidate costs a lot their differences say more.
            let hot = best.cost > self.lambda.saturating_mul(self.f.p.rd_hot);
            let near = best.cost.saturating_add(best.cost / if hot { RD_NEAR_HOT } else { self.f.p.rd_near });
            for k in 0..cands.n {
                if cands.m[k].cost <= near {
                    let m = cands.m[k];
                    let (j, t8) = self.rd_inter(
                        md,
                        &m,
                        cands.class[k],
                        pskip,
                        trials[..n].iter().map(|t| t.0).min().unwrap_or(u64::MAX),
                    );
                    trials[n] = (j, k + 2, t8);
                    n += 1;
                }
            }
            if late && i16.1 < limit {
                let least = trials[..n].iter().map(|t| t.0).min().unwrap_or(u64::MAX);
                self.enough = least.saturating_add(least / 64);
                if self.encode_intra(md, i16, limit).is_some() {
                    trials[n] = (self.rd_cost(md), 1, false);
                    n += 1;
                }
                self.enough = u64::MAX;
            }
            let trials = &mut trials[..n];
            trials.sort_by_key(|t| t.0);
            // (Whole-sample vectors stay so: the planes between the samples do not exist then.)
            if level >= 3 && self.f.p.subme > 0 {
                let least = trials[0].0;
                if let Some(t) = trials.iter_mut().find(|t| t.1 >= 2) {
                    let k = t.1 - 2;
                    if cands.class[k] == INTER && t.0 < least.saturating_add(least / 16) {
                        let mut w = (t.0, cands.m[k], INTER, t.2);
                        self.refine_rd(md, &mut w, pskip);
                        (t.0, cands.m[k]) = (w.0, w.1);
                    }
                }
                trials.sort_by_key(|t| t.0);
            }
            // The winner is coded again, with the better quantisation if there is one. That
            // may decide between those that came close.
            let rdoq = std::mem::replace(&mut self.rdoq, self.f.p.trellis > 0);
            let look = self.f.p.second_look;
            let limit_rd = trials[0].0 + trials[0].0.checked_div(look).unwrap_or(0);
            let close = if rdoq || look == 0 { 1 } else { trials.iter().take(2).filter(|t| t.0 <= limit_rd).count() };
            let mut win = (u64::MAX, 0);
            for i in (0..close).rev() {
                self.code_trial(md, cands, trials[i], (i16, limit), skip, pskip);
                if close > 1 {
                    let j = self.rd_cost(md);
                    if j <= win.0 {
                        win = (j, i);
                    }
                }
            }
            if win.1 != 0 {
                self.code_trial(md, cands, trials[win.1], (i16, limit), skip, pskip);
            }
            self.rdoq = rdoq;
        }
        if md.class == SKIP {
            self.n_skip += 1;
        } else if is_intra(md.class) {
            self.n_intra += 1;
        }
    }

    /// Code the macroblock in a way [`Self::decide_rd`] has tried.
    fn code_trial(
        &mut self,
        md: &mut MbData,
        cands: &Cands,
        (_, what, t8): (u64, usize, bool),
        (i16, limit): ((u8, u32), u32),
        skip: Option<&Motion>,
        pskip: Mv,
    ) {
        match (what, skip) {
            (0, Some(m)) => self.enc_skip(md, m),
            (0 | 1, _) => {
                self.only = self.found;
                let _ = self.encode_intra(md, i16, limit);
                self.only = None;
            }
            _ => self.enc_inter(md, &cands.m[what - 2], cands.class[what - 2], Some(t8), pskip),
        }
    }

    /// Rate-distortion cost of an inter candidate with its better transform size, if it comes near
    /// `least`, that of the best so far.
    fn rd_inter(&mut self, md: &mut MbData, m: &Motion, class: u8, pskip: Mv, least: u64) -> (u64, bool) {
        let _prof = crate::prof::guard(crate::prof::RD_INTER);
        self.set_motion_all(m);
        self.mc_motion(m);
        // The luma prediction, for a second attempt.
        let mut pred = Al([0 as Px; 256]);
        if self.f.p.t8x8 {
            // SAFETY: the macroblock is inside the plane; `pred` holds 16 rows of 16.
            unsafe { pixel::copy(pred.0.as_mut_ptr(), 16, self.rec[0], self.rs, 16, 16) };
        }
        self.enc_inter_residual(md, None);
        self.settle_inter(md, m, class, pskip);
        let t8 = md.t8x8;
        self.enough = least.saturating_add(least / 16);
        let j = self.rd_cost(md);
        self.enough = u64::MAX;
        if !self.f.p.t8x8 || md.cbp & 15 == 0 || j > least.saturating_add(least / self.f.p.t8_near) {
            return (j, t8);
        }
        if self.f.p.full() {
            self.mc_motion(m);
            self.enc_inter_residual(md, Some(!t8));
            self.settle_inter(md, m, class, pskip);
            let k = self.rd_cost(md);
            return if k < j { (k, !t8) } else { (j, t8) };
        }
        // The other transform; the chroma planes stay as they are.
        // SAFETY: as above.
        unsafe { pixel::copy(self.rec[0], self.rs, pred.0.as_ptr(), 16, 16, 16) };
        let cl = self.enc_luma_inter(md, !t8, false);
        md.cbp = cl | (md.cbp & 0x30);
        md.t8x8 = !t8 && cl != 0;
        self.settle_inter(md, m, class, pskip);
        let k = self.rd_cost(md);
        if k < j {
            (k, !t8)
        } else {
            (j, t8)
        }
    }

    /// Move the vectors of the winner in quarter-sample steps while that lowers its
    /// rate-distortion cost.
    fn refine_rd(&mut self, md: &mut MbData, win: &mut (u64, Motion, u8, bool), pskip: Mv) {
        let _prof = crate::prof::guard(crate::prof::RD_REFINE);
        let parts = match win.1.part {
            PART_16X16 => 1,
            PART_8X8 => 4,
            _ => 2,
        };
        for i in 0..parts {
            for l in 0..2 {
                if win.1.pred[i] == PRED_DIRECT || !win.1.uses(l, i) {
                    continue;
                }
                let mut from = [0i16; 2];
                for _ in 0..2 {
                    let c = win.1.mv[l][i];
                    let mut moved = None;
                    for d in [[0i16, -1i16], [-1, 0], [1, 0], [0, 1]] {
                        if d == from {
                            continue;
                        }
                        let mut m = win.1;
                        let mv = [c[0] + d[0], c[1] + d[1]];
                        let last = if m.part == PART_16X16 { 4 } else { i + 1 };
                        m.mv[l][i..last].fill(mv);
                        if !self.motion_in_range(&m) {
                            continue;
                        }
                        self.update_mvp(&mut m, l);
                        self.enc_inter(md, &m, win.2, Some(win.3), pskip);
                        let j = self.rd_cost(md);
                        if j < win.0 {
                            win.0 = j;
                            win.1 = m;
                            moved = Some(d);
                        }
                    }
                    match moved {
                        Some(d) => from = [-d[0], -d[1]],
                        None => break,
                    }
                }
            }
        }
    }

    /// Predict the vectors of all partitions again after one of them changed.
    fn update_mvp(&mut self, m: &mut Motion, l: usize) {
        if m.part == PART_16X16 {
            return;
        }
        for i in 0..if m.part == PART_8X8 { 4 } else { 2 } {
            let (x4, y4, w4, h4) = part_geom(m.part, i);
            if m.pred[i] != PRED_DIRECT && m.uses(l, i) {
                m.mvp[l][i] = self.part_mvp(l, m.part, i, m.refi[l][i]);
            }
            self.set_motion(l, x4, y4, w4, h4, m.refi[l][i], m.mv[l][i]);
        }
    }

    tuned!(fn skips_early = skips_early_body, skips_early_avx2, skips_early_base(&mut .self, md: &mut MbData, m: &Motion) -> Option<u32>);

    /// The early skip test: does the prediction from `m`, of which luma is in the reconstruction
    /// plane, leave no residual? Then it is 0 if nothing else is worth trying. Otherwise
    /// its error is still large enough for another vector to pay, if that brings the SATD cost
    /// down to the result.
    #[inline(always)]
    fn skips_early_body(&mut self, md: &mut MbData, m: &Motion) -> Option<u32> {
        let _prof = crate::prof::guard(crate::prof::SKIP);
        let p = self.f.p;
        if self.enc_luma_inter(md, false, true) != 0 {
            return None;
        }
        let mut beat = 0;
        if p.skip_bits > 0 {
            let (src, ss, rec, rs) = (self.src[0], self.ss, self.rec[0], self.rs);
            // SAFETY: the macroblock is inside both planes.
            let ssd = unsafe { pixel::ssd(src, ss, rec, rs, 16, 16) };
            if self.soft {
                // A gradient moves by errors of one level, which no quantiser sees and which add up
                // from picture to picture: another vector or intra prediction is rid of them for a few
                // bits. Not so where the source is as rough as the error.
                let bits = p.soft_bits as u64 * self.lambda2 as u64;
                // (A higher bound outside gradients: errors of the mean count on top there, too. Measured.)
                let bits = if self.f.gradient > 0.0 { bits } else { bits * 5 / 4 };
                let worth = |s: &Self, e: u64| e > bits && e > s.roughness() as u64 * 24;
                // (Of the two tests the cheap one first.)
                self.light = worth(self, ssd as u64 * 16);
                let ssd = if self.light || !self.steps || ssd == 0 { ssd } else { ssd + self.blotch(0) };
                self.light = self.light || worth(self, ssd as u64 * 16);
                if self.light || !self.skips_chroma(m) {
                    return None;
                }
                // SAFETY: the macroblock's chroma blocks are inside all planes.
                let chroma = unsafe {
                    pixel::ssd(self.src[1], self.ssc, self.rec[1], self.rsc, p.mb_cw, p.mb_ch)
                        + pixel::ssd(self.src[2], self.ssc, self.rec[2], self.rsc, p.mb_cw, p.mb_ch)
                };
                let chroma = chroma + if self.steps && chroma > 0 { self.blotch(1) + self.blotch(2) } else { 0 };
                self.light = worth(self, ssd as u64 * 16 + chroma as u64 * 8);
                return (!self.light).then_some(0);
            }
            if ssd as u64 * 16 > p.skip_bits as u64 * self.lambda2 as u64 {
                // SAFETY: as above.
                let satd = unsafe { pixel::satd(src, ss, rec, rs, 16, 16) };
                beat = (satd - satd.checked_div(p.skip_gain)?).max(1);
            }
        }
        self.skips_chroma(m).then_some(beat)
    }

    /// What [`Self::blotch`] finds in all planes of a macroblock that could show steps.
    fn blotches(&self) -> u32 {
        if self.steps {
            (0..3).map(|pl| self.blotch(pl)).sum()
        } else {
            0
        }
    }

    /// The part of the squared error in plane `pl` that is an error of the mean of 8x8 samples, times
    /// how much more than its share it counts: in smooth areas it is what is seen, as blocks and
    /// steps, and the pictures predicted from this one inherit it.
    #[inline(never)]
    fn blotch(&self, pl: usize) -> u32 {
        let f = self.f;
        let (w, h, ss, rs) = match pl {
            0 => (16, 16, self.ss, self.rs),
            _ => (f.p.mb_cw, f.p.mb_ch, self.ssc, self.rsc),
        };
        let mut sum = 0u64;
        for y in (0..h).step_by(8) {
            for x in (0..w).step_by(8) {
                let mut e = [0i16; 8];
                // (Every other row tells as much.)
                for y in [y, y + 2, y + 4, y + 6] {
                    // SAFETY: the macroblock is inside both planes.
                    let (a, b) = unsafe {
                        let a = self.src[pl].add(y * ss + x) as *const [Px; 8];
                        (&*a, &*(self.rec[pl].add(y * rs + x) as *const [Px; 8]))
                    };
                    for ((e, &a), &b) in e.iter_mut().zip(a).zip(b) {
                        *e += a as i16 - b as i16;
                    }
                }
                let e: i32 = e.iter().map(|&e| e as i32).sum();
                sum += (e as i64 * e as i64) as u64;
            }
        }
        let sum = sum / 16;
        (sum as f32 * (0.75 + 2.0 * f.gradient)) as u32
    }

    /// The squared differences between neighbouring samples of the macroblock.
    fn roughness(&self) -> u32 {
        let mut sum = 0u32;
        for y in 0..15 {
            // SAFETY: the macroblock is inside the source plane.
            let [a, b] = unsafe {
                let at = self.src[0].add(y * self.ss);
                [&*(at as *const [Px; 16]), &*(at.add(self.ss) as *const [Px; 16])]
            };
            for x in 0..15 {
                let (h, v) = (a[x + 1] as i32 - a[x] as i32, b[x] as i32 - a[x] as i32);
                sum += (h * h + v * v) as u32;
            }
        }
        sum
    }

    /// The last part of the early skip test: predict chroma, which is only worth it when
    /// luma has passed, and see whether anything is left of it.
    fn skips_chroma(&mut self, m: &Motion) -> bool {
        self.mc_planes::<CHROMA>(m);
        self.chroma_is_zero()
    }

    /// Would the chroma residual of the prediction in the reconstruction planes
    /// quantise to nothing?
    fn chroma_is_zero(&mut self) -> bool {
        let f = self.f;
        if f.p.full() {
            return (1..3).all(|pl| self.enc_more_inter(pl, false, true) == 0);
        }
        if f.p.lossless {
            // SAFETY: the chroma blocks are inside both planes.
            let sad = |k: usize| unsafe { pixel::sad(self.src[k], self.ssc, self.rec[k], self.rsc, 8, f.p.mb_ch) };
            return sad(1) + sad(2) == 0;
        }
        let q = qparams(self.qpc(), false);
        let (qd, rows) = (self.chroma_dc_q(false), f.p.mb_ch);
        let mf = &f.qt.mf4[qd.m];
        let zs4 = f.qt.zsad4[self.qpc() as usize];
        for pl in 0..2 {
            // SAFETY: the chroma block is inside both planes.
            let s8 = unsafe { pixel::sad(self.src[1 + pl], self.ssc, self.rec[1 + pl], self.rsc, 8, rows) };
            // Every DC value is at most the SAD; AC coefficients of blocks within twice
            // `zsad4` hardly ever survive.
            if s8 <= zs4 * 2 && (s8 as u64 * mf[0] as u64 + 2 * qd.bias as u64) < (1u64 << (qd.shift + 1)) {
                continue;
            }
            let mut score = 0;
            let mut c4 = Al([0 as Coef; 64]);
            let mut dc = [0 as Coef; 8];
            for k in 0..rows / 8 {
                // SAFETY: the chroma block, one or two of 8x8 samples, is inside both planes.
                let (d, mask) = unsafe {
                    let src = (self.src[1 + pl].add(8 * k * self.ssc), self.ssc);
                    let rec = (self.rec[1 + pl].add(8 * k * self.rsc) as *const Px, self.rsc);
                    self.tq4::<true>(src, rec, &mut c4.0, &q, false, 4)
                };
                dc[4 * k..][..4].copy_from_slice(&d);
                if mask != 0 {
                    score += decimate_ac(&c4.0);
                }
            }
            if score >= 7 {
                return false;
            }
            if self.chroma_dc_levels(&dc, rows / 2, &qd) != [0; 8] {
                return false;
            }
        }
        true
    }

    /// Spatial direct prediction of the macroblock (clause 8.4.1.2.2): one pair of
    /// reference indices and a motion vector pair per 8x8 block.
    fn direct_motion(&self) -> Motion {
        let f = self.f;
        let g = f.st.g;
        let n = [self.neighbours(0, 0, 0, 4), self.neighbours(1, 0, 0, 4)];
        let minpos = |a: i8, b: i8| if a >= 0 && b >= 0 { a.min(b) } else { a.max(b) };
        let mut r = [0i8; 2];
        let mut mvp = [[0i16; 2]; 2];
        for l in 0..2 {
            let refs = n[l].0;
            r[l] = minpos(refs[0], minpos(refs[1], refs[2]));
        }
        if r[0] < 0 && r[1] < 0 {
            r = [0, 0];
        } else {
            for l in 0..2 {
                if r[l] >= 0 {
                    mvp[l] = self.mvp_median(n[l].0, n[l].1, r[l]);
                } else {
                    r[l] = -1;
                }
            }
        }
        let col = &f.refs[1][0].col;
        let mut m = Motion { part: PART_8X8, ..Default::default() };
        let pred = match (r[0] >= 0, r[1] >= 0) {
            (true, true) => PRED_BI,
            (true, false) => PRED_L0,
            _ => PRED_L1,
        };
        for b in 0..4 {
            let (cx, cy) = (3 * (b & 1), 3 * (b >> 1));
            let cmv = col.mv.get((self.mby * 4 + cy) * g.mb_w * 4 + self.mbx * 4 + cx);
            let cref = col.ref_idx.get((self.mby * 2 + (b >> 1)) * g.mb_w * 2 + self.mbx * 2 + (b & 1));
            let col_zero = cref == 0 && cmv[0].abs() <= 1 && cmv[1].abs() <= 1;
            m.pred[b] = pred;
            for l in 0..2 {
                m.refi[l][b] = r[l];
                m.mv[l][b] = if r[l] < 0 || (r[l] == 0 && col_zero) { [0; 2] } else { mvp[l] };
                m.mvp[l][b] = m.mv[l][b];
            }
        }
        // One motion for all four blocks is predicted (and filtered) in one piece.
        if (1..4).all(|b| m.mv[0][b] == m.mv[0][0] && m.mv[1][b] == m.mv[1][0]) {
            m.part = PART_16X16;
        }
        m
    }

    /// Limits of the vectors of a block into list 0 reference `r` (list 1: `usize::MAX`).
    #[inline(always)]
    fn limits(&self, x: i32, y: i32, w: usize, h: usize, r: usize) -> ([i32; 2], [i32; 2]) {
        let p = self.f.p;
        let (lo, mut hi) = mv_limits(x, y, w, h, p.mb_w * 16, p.mb_h * 16, p.mv_range_v());
        let rows = (self.mby + 1 + self.f.reach).min(p.mb_h);
        if rows < p.mb_h {
            // What is below may not be there yet. (One more row is read between two samples.)
            hi[1] = hi[1].min((rows as i32 * 16 - super::frame::Recon::BLUR as i32 - 2 - y - h as i32) * 4);
        }
        if let Some(cols) = self.fresh_cols(r) {
            // Three samples left of the edge are changed by the deblocking filter, and the
            // interpolation reaches three samples to the right.
            hi[0] = hi[0].min((cols as i32 * 16 - 6 - x - w as i32) * 4);
        }
        (lo, hi)
    }

    /// The columns of reference `r` that this macroblock may use, if not all of them.
    #[inline(always)]
    fn fresh_cols(&self, r: usize) -> Option<usize> {
        let f = self.f.refresh.as_ref()?;
        let &n = if self.mbx < f.cols.end { &f.fresh } else { &f.before }.get(r)?;
        (n < self.f.st.g.mb_w).then_some(n)
    }

    /// Are all vectors of a candidate inside the limits of their blocks?
    fn motion_in_range(&self, m: &Motion) -> bool {
        let np = match m.part {
            PART_16X16 => 1,
            PART_8X8 => 4,
            _ => 2,
        };
        (0..np).all(|i| {
            let (x4, y4, w4, h4) = part_geom(m.part, i);
            let (x, y) = ((self.mbx * 16 + x4 * 4) as i32, (self.mby * 16 + y4 * 4) as i32);
            (0..2).all(|l| {
                let r = if l == 0 && m.refi[0][i] >= 0 { m.refi[0][i] as usize } else { usize::MAX };
                let (lo, hi) = self.limits(x, y, w4 * 4, h4 * 4, r);
                m.refi[l][i] < 0 || (0..2).all(|k| (m.mv[l][i][k] as i32) >= lo[k] && (m.mv[l][i][k] as i32) <= hi[k])
            })
        })
    }

    /// Choose how partition `i` of the B candidate `m` is predicted: from one list,
    /// both, or (with `direct`: the direct motion and its cost per block) directly.
    /// Records the choice in `m` and in the neighbour arrays; returns its cost and the
    /// vectors found in each list.
    fn b_partition(
        &mut self,
        m: &mut Motion,
        i: usize,
        refs: [i8; 2],
        rbits: [u32; 2],
        cands: [&[Mv]; 2],
        lists: [bool; 2],
        direct: Option<(&Motion, &[u32; 4])>,
    ) -> (u32, [Mv; 2]) {
        let lambda = self.lambda;
        let (x4, y4, w4, h4) = part_geom(m.part, i);
        let sub = m.part == PART_8X8;
        let mut best = (u32::MAX, PRED_DIRECT);
        if let Some((_, d8)) = direct {
            best.0 = d8[i] + lambda;
        }
        let (mut mv, mut mvp) = ([[0i16; 2]; 2], [[0i16; 2]; 2]);
        for l in 0..2 {
            if !lists[l] {
                continue;
            }
            mvp[l] = self.part_mvp(l, m.part, i, refs[l]);
            // The second list has the cost of the first one to come near to.
            let limit = match best.0.checked_div(self.f.p.list_near) {
                Some(more) if l == 1 => best.0.saturating_add(more),
                _ => u32::MAX,
            };
            let (v, c) = self.search_part(l, m.part, i, refs[l] as usize, mvp[l], cands[l], limit, u32::MAX);
            mv[l] = v;
            let c = c + lambda * (rbits[l] + if sub { 3 } else { 1 });
            if c < best.0 {
                best = (c, l as u8);
            }
        }
        if lists == [true; 2] {
            let bits =
                mvd_bits(mv[0], mvp[0]) + mvd_bits(mv[1], mvp[1]) + rbits[0] + rbits[1] + if sub { 5 } else { 2 };
            let c = self.bi_satd(x4 * 4, y4 * 4, w4 * 4, h4 * 4, refs, mv) + lambda * bits;
            if c < best.0 {
                best = (c, PRED_BI);
            }
        }
        m.pred[i] = best.1;
        for l in 0..2 {
            if best.1 == PRED_DIRECT {
                let d = direct.expect("direct was offered").0;
                m.refi[l][i] = d.refi[l][i];
                m.mv[l][i] = d.mv[l][i];
                m.mvp[l][i] = d.mv[l][i];
            } else if best.1 == PRED_BI || best.1 as usize == l {
                m.refi[l][i] = refs[l];
                m.mv[l][i] = mv[l];
                m.mvp[l][i] = mvp[l];
            } else {
                m.refi[l][i] = -1;
            }
            self.set_motion(l, x4, y4, w4, h4, m.refi[l][i], m.mv[l][i]);
        }
        (best.0, mv)
    }

    pub(crate) fn encode_b(&mut self, md: &mut MbData) {
        let f = self.f;
        let st = f.st;
        let g = st.g;
        let lambda = self.lambda;
        let direct = self.direct_motion();
        let direct_ok = self.motion_in_range(&direct);
        let mut best = Motion { cost: u32::MAX, ..direct };
        let mut best_class = DIRECT;
        // Cost of direct prediction per 8x8 block.
        let mut d8 = [u32::MAX / 8; 4];
        // As in P pictures.
        let mut doubt = 0;
        if direct_ok {
            self.mc_planes::<LUMA>(&direct);
            let sure = if f.p.fast_pskip { self.skips_early(md, &direct) } else { None };
            if sure == Some(0) {
                self.set_motion_all(&direct);
                md.class = SKIP;
                md.t8x8 = false;
                self.finish_inter(md, &direct);
                self.n_skip += 1;
                return;
            }
            doubt = sure.unwrap_or(0);
            for (b, d) in d8.iter_mut().enumerate() {
                let (x, y) = ((b & 1) * 8, (b >> 1) * 8);
                // SAFETY: the 8x8 block is inside both planes.
                *d = unsafe {
                    pixel::satd(
                        self.src[0].add(y * self.ss + x),
                        self.ss,
                        self.rec[0].add(y * self.rs + x),
                        self.rs,
                        8,
                        8,
                    )
                };
            }
            best.cost = d8.iter().sum::<u32>() + lambda;
        }
        let mut all = Cands::default();
        if direct_ok {
            all.push(best, DIRECT);
        }
        // ---- 16x16 from each list
        let idx = g.b4(self.mbx * 4, self.mby * 4);
        let mut uni = None;
        let mut lbest = [(0i8, [0i16; 2], [0i16; 2], u32::MAX); 2];
        for l in 0..2 {
            let nref = if doubt > 0 || self.light { 1 } else { f.refs[l].len() };
            let mut bsad = u32::MAX;
            for r in 0..nref {
                if r > 0 && self.guide_skips_ref(l, r) {
                    continue;
                }
                let mvp = self.part_mvp(l, PART_16X16, 0, r as i8);
                let cands = [
                    [0, 0],
                    st.mv[l].get(idx - 1),
                    st.mv[l].get(idx - g.s4),
                    st.mv[l].get(idx - g.s4 + 4),
                    direct.mv[l][0],
                    self.hint_mv(l, r),
                    self.temporal_mv(l, r),
                    self.hint_at(l, r, 1, 0),
                    self.hint_at(l, r, 0, 1),
                    st.mv[l].get(idx - g.s4 - 1),
                ];
                let (mv, c) = self.search_part(l, PART_16X16, 0, r, mvp, &cands, lbest[l].3, bsad);
                let cost = c + lambda * ref_bits(r, nref);
                if cost < lbest[l].3 {
                    bsad = self.last_sad;
                    lbest[l] = (r as i8, mv, mvp, cost);
                }
            }
            let cost = lbest[l].3 + lambda * 3;
            if cost < best.cost {
                best = Motion { part: PART_16X16, pred: [l as u8; 4], cost, ..Default::default() };
                best.refi = [[-1; 4]; 2];
                best.refi[l] = [lbest[l].0; 4];
                best.mv[l] = [lbest[l].1; 4];
                best.mvp[l] = [lbest[l].2; 4];
                best_class = INTER;
                uni = Some(best);
            }
        }
        let refs = [lbest[0].0, lbest[1].0];
        let rbits = [0, 1].map(|l| ref_bits(refs[l] as usize, f.refs[l].len()));
        // ---- bi-prediction from the two winners
        {
            let mut bi = Motion { part: PART_16X16, pred: [PRED_BI; 4], ..Default::default() };
            for l in 0..2 {
                bi.refi[l] = [lbest[l].0; 4];
                bi.mv[l] = [lbest[l].1; 4];
                bi.mvp[l] = [lbest[l].2; 4];
            }
            let bits = |l: usize| mvd_bits(lbest[l].1, lbest[l].2) + rbits[l];
            bi.cost = self.bi_satd(0, 0, 16, 16, refs, [lbest[0].1, lbest[1].1]) + lambda * (6 + bits(0) + bits(1));
            if let Some(u) = uni {
                all.push(u, INTER);
            }
            all.push(bi, INTER);
            if bi.cost < best.cost {
                best = bi;
                best_class = INTER;
            }
        }
        if doubt > 0 && best.cost > doubt {
            self.enc_skip(md, &direct);
            self.n_skip += 1;
            return;
        }
        // ---- smaller partitions with the references of the 16x16 winners
        let least = lbest[0].3.min(lbest[1].3);
        // A list that is much worse for the macroblock hardly helps a part of it.
        let lists = [0, 1].map(|l| lbest[l].3 as u64 * 64 <= least as u64 * f.p.list_slack as u64);
        if f.p.b8x8 && !self.light && best.cost > lambda * f.p.part_min[1] && !self.guide_whole() {
            let mv16 = [lbest[0].1, lbest[1].1];
            // As in P pictures; a few more stay candidates when several are compared.
            let give_up = if f.p.rd_level < 2 { f.p.rect_slack.max(64) } else { 80 };
            let mut m8 = Motion { part: PART_8X8, cost: lambda * 8, ..Default::default() };
            let mut mvs8 = [[[0i16; 2]; 4]; 2];
            for i in 0..4 {
                let (c, mvs) =
                    self.b_partition(&mut m8, i, refs, rbits, [&[mv16[0]], &[mv16[1]]], lists, Some((&direct, &d8)));
                m8.cost += c;
                (mvs8[0][i], mvs8[1][i]) = (mvs[0], mvs[1]);
                if m8.cost as u64 * 64 >= best.cost as u64 * give_up as u64 {
                    m8.cost = u32::MAX;
                    break;
                }
            }
            if m8.cost != u32::MAX {
                all.push(m8, INTER);
            }
            if m8.cost < best.cost {
                best = m8;
                best_class = INTER;
            }
            if m8.cost != u32::MAX && m8.cost as u64 * 64 < best.cost as u64 * f.p.rect_slack as u64 {
                for part in [PART_16X8, PART_8X16] {
                    let mut m = Motion { part, cost: lambda * 5, ..Default::default() };
                    for i in 0..2 {
                        let (a, b) = if part == PART_16X8 { (2 * i, 2 * i + 1) } else { (i, i + 2) };
                        let c0 = [mvs8[0][a], mvs8[0][b], mv16[0]];
                        let c1 = [mvs8[1][a], mvs8[1][b], mv16[1]];
                        m.cost += self.b_partition(&mut m, i, refs, rbits, [&c0, &c1], lists, None).0;
                        if m.cost >= best.cost {
                            break;
                        }
                    }
                    if m.cost < best.cost {
                        all.push(m, INTER);
                        best = m;
                        best_class = INTER;
                    }
                }
            }
        }
        if self.rd {
            self.cost_sum += best.cost.min(u32::MAX / 2) as u64;
            let skip = (direct_ok && self.near(d8.iter().sum(), best.cost)).then_some(&direct);
            self.decide_rd(md, &mut all, skip, [0; 2]);
            return;
        }
        // ---- intra
        let i16 = self.i16_decide();
        if i16.1 < best.cost {
            if let Some(c) = self.encode_intra(md, i16, best.cost) {
                self.cost_sum += c as u64;
                self.n_intra += 1;
                return;
            }
        }
        self.cost_sum += best.cost as u64;
        self.enc_inter(md, &best, best_class, None, [0; 2]);
        if md.class == SKIP {
            self.n_skip += 1;
        }
    }
}
