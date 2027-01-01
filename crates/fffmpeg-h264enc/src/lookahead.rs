//! Look-ahead on half-resolution pictures: intra and inter cost estimates that drive
//! scene cut detection, B picture placement, rate control and the macroblock tree,
//! plus the variance map of adaptive quantisation.
use crate::frame::Plane;
use crate::par;
use crate::par::Pool;
use crate::pixel::{self, Base, Edge, Kernels};
use crate::weight::{self, Stats};

const LPAD: usize = 32;
/// How far (whole low resolution samples) a block may reach outside the picture.
const LMARGIN: i32 = 24;

/// What the look-ahead takes from a source picture, whatever its samples are.
pub trait Source: Sync {
    /// Bits of a sample beyond 8.
    const MORE: u32;
    /// Rows `2 * y` and `2 * y + 1` of luma at half the resolution, in 8 bits.
    fn halve(&self, y: usize, to: &mut [u8]);
    /// Sum and sum of squares of the samples of a macroblock in one of the planes.
    fn sums(&self, plane: usize, mbx: usize, mby: usize) -> (u32, u32);
    /// Squared differences between neighbouring luma samples of a macroblock.
    fn rough(&self, mbx: usize, mby: usize) -> u32;
    /// Columns and rows of a macroblock's chroma blocks.
    fn mb_c(&self) -> [usize; 2];
}

/// Half-resolution version of a source picture.
pub struct LowRes {
    pub plane: Plane,
    pub mb_w: usize,
    pub mb_h: usize,
    /// Intra cost of every macroblock.
    pub intra: Vec<u16>,
    pub intra_sum: u64,
    /// Adaptive quantisation: QP offset of every macroblock at strength 1.
    pub aq: Vec<f32>,
    /// How much every macroblock is part of a gradient without dither or noise, from 0 to 1.
    pub calm: Vec<f32>,
    /// How much the picture as a whole is a gradient, from 0 to 1: whether nearly all macroblocks
    /// that have anything in them are `calm`.
    pub gradient: f32,
    /// Weight of every macroblock in the macroblock tree: a finely quantised one carries
    /// more information. Empty without adaptive quantisation.
    pub weight: Vec<f32>,
    pub display: i64,
    /// Only every other macroblock is looked at, see [`copies_left`], and the search is short and
    /// leaves out half samples.
    pub sparse: bool,
    /// Brightness and contrast, if weighted prediction wants them.
    pub stats: Option<Stats>,
}

/// Does a macroblock take over the costs and vectors of the one on its left in a `sparse`
/// picture? They form a checkerboard.
#[inline(always)]
fn copies_left(sparse: bool, mx: usize, my: usize) -> bool {
    sparse && mx > 0 && (mx + my) & 1 == 1
}

/// Cost estimate of one picture predicted from one or two others.
pub struct Est {
    /// Sum of the per-macroblock costs.
    pub cost: u64,
    pub intra_mbs: u32,
    /// min(inter, intra) per macroblock.
    pub mb_cost: Vec<u16>,
    /// 0 intra, 1 list 0, 2 list 1, 3 both.
    pub mode: Vec<u8>,
    /// Motion vectors in half low-resolution samples (= full-resolution samples).
    pub mv: [Vec<[i16; 2]>; 2],
    /// A vector a good part of the picture moves by that the block search did not find
    /// from the usual starting points (scrolling, fast pans); zero when there is none.
    pub global: [i16; 2],
    /// The luma weight the picture was predicted with.
    pub weight: Option<weight::Weight>,
    /// Towards the picture before: it does not look like that one, see [`differs`].
    pub other: bool,
}

#[inline(always)]
fn mv_bits(d: i32) -> u32 {
    2 * (32 - (d.unsigned_abs() + 1).leading_zeros()) - 1
}

impl LowRes {
    /// `plane`: the plane of a picture that is no longer needed, to use again.
    pub fn new<S: Source>(
        pool: Option<&Pool>,
        pic: &S,
        mb_w: usize,
        mb_h: usize,
        display: i64,
        aq: bool,
        sparse: bool,
        want_stats: bool,
        plane: Option<Plane>,
    ) -> LowRes {
        let (w, h) = (mb_w * 8, mb_h * 8);
        let plane = plane.unwrap_or_else(|| Plane::new(w, h, LPAD));
        par::for_each(pool, mb_h, |my| {
            for y in my * 8..my * 8 + 8 {
                // SAFETY: row `y` of the plane exists; rows are written by one thread each.
                pic.halve(y, unsafe { std::slice::from_raw_parts_mut(plane.at(0, y as isize), w) });
            }
        });
        plane.extend_rows(0, h);
        let stride = plane.stride;
        // ---- intra costs and variances
        let mut intra = vec![0u16; mb_w * mb_h];
        let stats;
        let chroma = pic.mb_c()[0] * pic.mb_c()[1];
        let mut energy = vec![0f32; if aq { mb_w * mb_h } else { 0 }];
        let mut calm = vec![0f32; energy.len()];
        let (mut busy, mut calm_sum) = (0, 0.0);
        {
            let intra_s = crate::frame::Shared::new(mb_w * mb_h, 0u16);
            let energy_s = crate::frame::Shared::new(energy.len(), 0f32);
            let calm_s = crate::frame::Shared::new(energy.len(), 0f32);
            let sums_s = crate::frame::Shared::new(if want_stats { mb_h } else { 0 }, [[0u64; 2]; 3]);
            par::for_each(pool, mb_h, |my| {
                let mut sums = [[0u64; 2]; 3];
                for mx in 0..mb_w {
                    // SAFETY: the block and its neighbours (inside the padding at the
                    // picture edge) are valid; each element is written by one thread.
                    unsafe {
                        let i = my * mb_w + mx;
                        if copies_left(sparse, mx, my) {
                            intra_s.set(i, intra_s.get(i - 1));
                        } else {
                            let p = plane.at(mx as isize * 8, my as isize * 8) as *const u8;
                            intra_s.set(i, intra_cost(p, stride, mx > 0, my > 0));
                        }
                        if aq || want_stats {
                            let mut var = |k: usize, n: usize| {
                                let (s, ss) = pic.sums(k, mx, my);
                                sums[k][0] += s as u64;
                                sums[k][1] += ss as u64;
                                // (chroma counts as much as that of 4:2:0)
                                let more = if k == 0 { 1.0 } else { n as f32 / 64.0 };
                                (ss as f32 - (s as f32 * s as f32) / n as f32) / more
                            };
                            let one = (1 << (2 * S::MORE)) as f32;
                            let y = var(0, 256) / one;
                            let v = y + (var(1, chroma) + var(2, chroma)) / one;
                            if aq {
                                energy_s.set(my * mb_w + mx, crate::fmath::log2((v / 256.0 + 1.0) as f64) as f32);
                                // (luma alone: chroma has no dither where luma has none)
                                if v > 1.0 && v < 256.0 * 511.0 {
                                    let rough = pic.rough(mx, my) as f32 / one;
                                    calm_s.set(my * mb_w + mx, calm_of(v, rough / (y + 12.0)));
                                }
                            }
                        }
                    }
                }
                if want_stats {
                    sums_s.set(my, sums);
                }
            });
            stats = want_stats.then(|| {
                let mut sums = [[0u64; 2]; 3];
                for my in 0..mb_h {
                    for (t, s) in sums.iter_mut().flatten().zip(sums_s.get(my).iter().flatten()) {
                        *t += s;
                    }
                }
                Stats::new(sums, [mb_w * mb_h * 256, mb_w * mb_h * chroma], S::MORE)
            });
            for (i, v) in intra.iter_mut().enumerate() {
                *v = intra_s.get(i);
            }
            for (i, (e, c)) in energy.iter_mut().zip(&mut calm).enumerate() {
                (*e, *c) = (energy_s.get(i), calm_s.get(i));
                busy += (*e >= 0.006) as u32;
                calm_sum += *c;
            }
        }
        let share = calm_sum / busy.max(1) as f32;
        let gradient = ((share - 0.78) * 10.0).clamp(0.0, 1.0);
        if aq {
            energy.iter_mut().for_each(|e| *e = aq_offset(*e));
        }
        let intra_sum = intra.iter().map(|&c| c as u64).sum();
        let weight = energy.iter().map(|&a| crate::fmath::exp2(-applied(a) as f64 / 6.0) as f32).collect();
        LowRes { plane, mb_w, mb_h, intra, intra_sum, aq: energy, calm, gradient, weight, display, sparse, stats }
    }
}

/// Where macroblocks have nothing but a gradient or the dither of one, a single step up and down
/// (`log2(variance + 1)`).
const FLAT: f32 = 1.9;
/// Slope and zero of [`aq_offset`].
const AQ: [f32; 2] = [0.8, 6.4];

/// Least QP offset, that of `FLAT`.
const LEAST: f32 = AQ[0] * (FLAT - AQ[1]);
/// How much faster than it has fallen the offset rises again below `FLAT`: a pure gradient is predicted
/// well at any QP, and its steps of one level cost more bits than they are worth.
const SMOOTH: f32 = 1.5;

/// What the energy of a macroblock, `log2(variance + 1)`, says about its QP: coarser where the
/// picture is busy, finer where it is flat (values measured). See [`applied`].
fn aq_offset(energy: f32) -> f32 {
    (AQ[0] * (energy - AQ[1])).clamp(-12.0, 8.0)
}

/// The QP offset at strength 1 for an [`aq_offset`].
pub fn applied(offset: f32) -> f32 {
    if offset < LEAST {
        LEAST + (LEAST - offset) * SMOOTH
    } else {
        offset
    }
}

/// How smooth a macroblock with this [`aq_offset`] is: from 0 where there may be dither to 1 where
/// there is nothing at all.
pub fn smooth(offset: f32) -> f32 {
    (LEAST - offset).max(0.0) / (AQ[0] * FLAT)
}

/// How many steps finer than that a macroblock of a gradient is quantised, by its [`aq_offset`]: the
/// more the fewer levels it has.
pub fn finer(offset: f32, b_picture: bool) -> f32 {
    let energy = offset / AQ[0] + AQ[1];
    ((FLAT - energy) * 0.6).clamp(0.0, 1.0) * if b_picture { 5.5 } else { 9.5 }
}

/// How much a macroblock with a sum of squared deviations of `v` (all planes) is part of a gradient
/// by its `roughness`, the squared differences between neighbours over that of luma: dither and noise
/// have 2 to 4, a step of one level at most 1. A hard edge has 0.25 and a steep ramp less.
fn calm_of(v: f32, roughness: f32) -> f32 {
    let calm = if v < 256.0 * 15.0 { (1.75 - roughness) * 2.0 } else { (0.2 - roughness) * 10.0 };
    calm.clamp(0.0, 1.0)
}

/// How much of a macroblock with this [`aq_offset`] is faint texture (paper, soft light), from 0
/// to 1. That is lost at the QP of its variance, and structural similarity with it.
pub fn faint(offset: f32) -> f32 {
    let energy = offset / AQ[0] + AQ[1];
    (energy - FLAT).clamp(0.0, 1.0) * (4.7 - energy).clamp(0.0, 1.0)
}

/// Cheapest of DC, vertical, horizontal and gradient prediction from the source neighbours.
///
/// # Safety
/// The 8x8 block at `p` and the row above / column left of it must be readable.
unsafe fn intra_cost(p: *const u8, stride: usize, left: bool, top: bool) -> u16 {
    let mut e = Edge { top: [128; 16], left: [128; 16], corner: 128, dc: 128 };
    // SAFETY: guaranteed by the caller.
    let [dc, v, h, g] = unsafe {
        if top {
            e.top[..8].copy_from_slice(std::slice::from_raw_parts(p.sub(stride), 8));
        }
        if left {
            for (y, v) in e.left[..8].iter_mut().enumerate() {
                *v = *p.add(y * stride).sub(1);
            }
        }
        if top && left {
            e.corner = *p.sub(stride + 1);
        }
        let sum = |v: &[u8; 16]| v[..8].iter().map(|&v| v as u32).sum::<u32>();
        e.dc = match (top, left) {
            (true, true) => (sum(&e.top) + sum(&e.left) + 8) >> 4,
            (true, false) => (sum(&e.top) + 4) >> 3,
            (false, true) => (sum(&e.left) + 4) >> 3,
            _ => 128,
        } as u8;
        pixel::satd_intra::<8>(p, stride, &e)
    };
    let mut best = dc;
    if top {
        best = best.min(v);
    }
    if left {
        best = best.min(h);
    }
    if top && left {
        best = best.min(g);
    }
    (best + 6).min(u16::MAX as u32) as u16
}

/// A block of a [`LowRes`] plane, or halfway between two (`a` and `b`, rounded average).
type Block = (*const u8, Option<*const u8>);

/// The 8x8 block at `x`, `y` of `r` displaced by `mv` (half samples). Only one of the
/// components can be odd: the search takes no diagonal half-sample step.
#[inline(always)]
fn block(r: &Plane, x: i32, y: i32, mv: [i32; 2]) -> Block {
    debug_assert!(mv[0] & mv[1] & 1 == 0);
    let p = r.at((x + (mv[0] >> 1)) as isize, (y + (mv[1] >> 1)) as isize) as *const u8;
    let next = if mv[1] & 1 != 0 { r.stride } else { 1 };
    (p, ((mv[0] | mv[1]) & 1 != 0).then(|| p.wrapping_add(next)))
}

struct Search<'a> {
    cur: *const u8,
    stride: usize,
    r: &'a Plane,
    x: i32,
    y: i32,
    lo: [i32; 2],
    hi: [i32; 2],
    pred: [i16; 2],
}

impl Search<'_> {
    /// The block at a vector of whole samples.
    #[inline(always)]
    fn ptr(&self, mv: [i32; 2]) -> *const u8 {
        block(self.r, self.x, self.y, mv).0
    }
    #[inline(always)]
    fn bits(&self, mv: [i32; 2]) -> u32 {
        mv_bits(mv[0] - self.pred[0] as i32) + mv_bits(mv[1] - self.pred[1] as i32)
    }
    /// Replace `best` (vector and cost: SAD + vector bits) by the first of the cheapest of
    /// `v` if that is cheaper.
    ///
    /// # Safety
    /// As [`Search::run`]; the vectors are whole samples within the limits.
    #[inline(always)]
    unsafe fn try_all<K: Kernels, const N: usize>(&self, best: &mut ([i32; 2], u32), v: [[i32; 2]; N]) {
        // SAFETY: guaranteed by the caller.
        let sad = unsafe { K::sad_n::<8, N>(self.cur, self.stride, v.map(|v| self.ptr(v)), self.stride, 8) };
        for (v, sad) in v.into_iter().zip(sad) {
            let cost = sad + self.bits(v);
            if cost < best.1 {
                *best = (v, cost);
            }
        }
    }
    /// Best vector (half-sample units) and its cost (SATD + vector bits).
    ///
    /// # Safety
    /// `cur` must be valid for 8 rows of 8 samples; the limits keep the reference
    /// block inside the padded planes.
    #[inline(always)]
    unsafe fn run<K: Kernels>(&self, cands: &[[i16; 2]; 5], iters: usize, quick: bool) -> ([i16; 2], u32) {
        // SAFETY: all positions are clamped to the limits.
        unsafe {
            let clampf = |mv: [i16; 2]| {
                [
                    ((mv[0] as i32) >> 1).clamp(self.lo[0], self.hi[0]) * 2,
                    ((mv[1] as i32) >> 1).clamp(self.lo[1], self.hi[1]) * 2,
                ]
            };
            let [a, b, c, d, e] = cands.map(clampf);
            // The cheapest of the vectors and what `best` holds; the first of equals.
            let mut best = ([0i32; 2], u32::MAX);
            self.try_all::<K, _>(&mut best, [[0; 2], a, b, c, d, e]);
            let inside = |mv: [i32; 2]| {
                mv[0] >= self.lo[0] * 2 && mv[0] <= self.hi[0] * 2 && mv[1] >= self.lo[1] * 2 && mv[1] <= self.hi[1] * 2
            };
            // A match this good needs no search.
            if best.1 >= if quick { 192 } else { 96 } {
                // Hexagon steps, then the four neighbours.
                for _ in 0..iters {
                    let c = best.0;
                    let v = [[4, 0], [-4, 0], [2, 4], [2, -4], [-2, 4], [-2, -4]].map(|d| [c[0] + d[0], c[1] + d[1]]);
                    if v.iter().all(|&v| inside(v)) {
                        self.try_all::<K, _>(&mut best, v);
                    } else {
                        v.into_iter().filter(|&v| inside(v)).for_each(|v| self.try_all::<K, _>(&mut best, [v]));
                    }
                    if best.0 == c {
                        break;
                    }
                }
                let c = best.0;
                let v = [[2, 0], [-2, 0], [0, 2], [0, -2]].map(|d| [c[0] + d[0], c[1] + d[1]]);
                if v.iter().all(|&v| inside(v)) {
                    self.try_all::<K, _>(&mut best, v);
                } else {
                    v.into_iter().filter(|&v| inside(v)).for_each(|v| self.try_all::<K, _>(&mut best, [v]));
                }
                // Half-sample step.
                let c = best.0;
                for d in [[1, 0], [-1, 0], [0, 1], [0, -1]].into_iter().filter(|_| !quick) {
                    let v = [c[0] + d[0], c[1] + d[1]];
                    if let (p, Some(q)) = block(self.r, self.x, self.y, v) {
                        let cost = K::sad_avg::<8>(self.cur, self.stride, p, q, self.stride, 8) + self.bits(v);
                        if cost < best.1 {
                            best = (v, cost);
                        }
                    }
                }
            }
            let best = best.0;
            let satd = match block(self.r, self.x, self.y, best) {
                (p, None) => K::satd::<8>(self.cur, self.stride, p, self.stride, 8),
                (p, Some(q)) => K::satd_avg::<8>(self.cur, self.stride, p, q, self.stride, 8),
            };
            let bc = satd + self.bits(best);
            ([best[0] as i16, best[1] as i16], bc)
        }
    }
}

/// How far [`global_motion`] looks along each axis, in low resolution samples.
const GLOBAL_RANGE: i32 = 96;

/// Look for one displacement that many of the badly predicted blocks of `est` (`cur`
/// predicted from `r`) share: each of a sample of them searches a long way along both
/// axes, and the vector most of them agree on wins.
fn global_motion(cur: &LowRes, r: &Plane, est: &Est) -> Option<[i16; 2]> {
    let (mb_w, mb_h) = (cur.mb_w, cur.mb_h);
    let bad = |i: &usize| cur.intra[*i] >= 200 && est.mb_cost[*i] as u32 * 2 > cur.intra[*i] as u32;
    let count = (0..mb_w * mb_h).filter(bad).count();
    if count < (mb_w * mb_h / if cur.sparse { 8 } else { 32 }).max(8) {
        return None;
    }
    let step = count.div_ceil(32);
    let stride = cur.plane.stride;
    let mut votes: Vec<([i32; 2], u32)> = Vec::new();
    let mut asked = 0;
    for i in (0..mb_w * mb_h).filter(bad).step_by(step) {
        asked += 1;
        let (x, y) = (((i % mb_w) * 8) as i32, ((i / mb_w) * 8) as i32);
        let cp = cur.plane.at(x as isize, y as isize) as *const u8;
        let sad = |mv: [i32; 2]| {
            // SAFETY: the caller keeps the block and the sample after it inside the padded plane.
            unsafe {
                match block(r, x, y, mv) {
                    (p, None) => pixel::sad(cp, stride, p, stride, 8, 8),
                    (p, Some(q)) => Base::sad_avg::<8>(cp, stride, p, q, stride, 8),
                }
            }
        };
        let zero = sad([0, 0]);
        let mut best = ([0, 0], zero);
        for axis in 0..2 {
            let (pos, len) = if axis == 0 { (x, mb_w as i32 * 8) } else { (y, mb_h as i32 * 8) };
            let lo = (-GLOBAL_RANGE).max(-pos) * 2;
            let hi = GLOBAL_RANGE.min(len - 9 - pos) * 2;
            for d in lo..=hi {
                let mut mv = [0; 2];
                mv[axis] = d;
                let s = sad(mv);
                if s < best.1 {
                    best = (mv, s);
                }
            }
        }
        if best.1 * 2 < zero {
            match votes.iter_mut().find(|v| v.0 == best.0) {
                Some(v) => v.1 += 1,
                None => votes.push((best.0, 1)),
            }
        }
    }
    let (mv, n) = votes.into_iter().max_by_key(|v| v.1)?;
    (n * 4 >= asked && n >= 3).then_some([mv[0] as i16, mv[1] as i16])
}

/// [`estimate_p`] towards the picture before, with a search for motion that is out of
/// reach of the block search when the result is poor.
pub fn estimate_adjacent(pool: Option<&Pool>, cur: &LowRes, prev: &LowRes, prev_est: Option<&Est>) -> Est {
    let est = estimate_global(pool, cur, prev, prev_est);
    Est { other: est.cost * 2 > cur.intra_sum && differs(&cur.plane, &prev.plane, cur.mb_w, cur.mb_h), ..est }
}

/// Has the mean of a good part of the macroblocks changed? Noise that is new in every picture makes
/// prediction from another picture look as bad as at a scene cut, but the means stay.
fn differs(a: &Plane, b: &Plane, mb_w: usize, mb_h: usize) -> bool {
    let sum = |p: &Plane, x: usize, y: usize| -> i32 {
        // SAFETY: the rows are inside the plane.
        let row = |k: usize| unsafe {
            std::slice::from_raw_parts(p.at(x as isize * 8, (y * 8 + k) as isize) as *const u8, 8)
        };
        (0..8).flat_map(row).map(|&v| v as i32).sum()
    };
    let changed =
        (0..mb_w * mb_h).filter(|i| (sum(a, i % mb_w, i / mb_w) - sum(b, i % mb_w, i / mb_w)).abs() > 96).count();
    changed as f32 > (mb_w * mb_h) as f32 * 0.1
}

/// [`estimate_adjacent`] without the comparison of the means.
fn estimate_global(pool: Option<&Pool>, cur: &LowRes, prev: &LowRes, prev_est: Option<&Est>) -> Est {
    let (est, weighted) = estimate_weighted(pool, cur, prev, prev_est.map(|a| (a, [1, 0])));
    let prev = weighted.as_ref().unwrap_or(&prev.plane);
    match global_motion(cur, prev, &est) {
        Some(global) if global != est.global => {
            let start = Est { global, ..est };
            let again = estimate(pool, cur, prev, None, Some((&start, [1, 0])));
            if again.cost < start.cost {
                Est { weight: start.weight, ..again }
            } else {
                Est { global: [0; 2], ..start }
            }
        }
        _ => est,
    }
}

/// [`estimate`] of a P picture, from the weighted reference if that is the better one.
pub fn estimate_p(pool: Option<&Pool>, cur: &LowRes, r: &LowRes, hint: Option<(&Est, [i32; 2])>) -> Est {
    estimate_weighted(pool, cur, r, hint).0
}

/// [`estimate_p`] and the weighted reference, if it is used.
fn estimate_weighted(
    pool: Option<&Pool>,
    cur: &LowRes,
    r: &LowRes,
    hint: Option<(&Est, [i32; 2])>,
) -> (Est, Option<Plane>) {
    let est = estimate(pool, cur, &r.plane, None, hint);
    let (Some(cs), Some(rs)) = (&cur.stats, &r.stats) else { return (est, None) };
    if !cs.differs(rs) {
        return (est, None);
    }
    let Some(w) = weight::luma(cs, rs) else { return (est, None) };
    let dsp = crate::px::Dsp::best(8);
    // The vectors of `est` have adapted to the wrong brightness, so they only tell for small
    // changes; where the change is plain, the search decides.
    if !cs.differs_much(rs) && !weight_helps(cur, &r.plane, &est, w, &dsp) {
        return (est, None);
    }
    let plane = Plane::new(r.plane.w, r.plane.h, r.plane.pad);
    crate::frame::copy_plane(pool, &dsp, &r.plane, &plane, w);
    let again = estimate(pool, cur, &plane, None, hint);
    if again.cost * 100 < est.cost * 98 {
        (Est { weight: Some(w), ..again }, Some(plane))
    } else {
        (est, None)
    }
}

/// Does the weight make the prediction clearly better, with the motion of `est`?
fn weight_helps(cur: &LowRes, r: &Plane, est: &Est, w: weight::Weight, dsp: &crate::px::Dsp) -> bool {
    let (mut plain, mut weighted) = (0u64, 0u64);
    let stride = cur.plane.stride;
    for (i, mv) in est.mv[0].iter().enumerate() {
        let (mx, my) = (i % cur.mb_w, i / cur.mb_w);
        // A quarter of the blocks is enough.
        if mx & 1 != 0 || my & 1 != 0 {
            continue;
        }
        let (x, y) = ((mx * 8) as i32, (my * 8) as i32);
        let mut t = [0u8; 64];
        // SAFETY: the vectors are those of a search of this plane, which keeps blocks inside
        // its padding; `t` holds 8 rows of 8 samples.
        let (a, b) = unsafe {
            let cp = cur.plane.at(x as isize, y as isize) as *const u8;
            match block(r, x, y, [mv[0] as i32, mv[1] as i32]) {
                (p, None) => pixel::copy(t.as_mut_ptr(), 8, p, stride, 8, 8),
                (p, Some(q)) => pixel::avg2(t.as_mut_ptr(), 8, p, stride, q, stride, 8, 8),
            }
            let a = pixel::satd(cp, stride, t.as_ptr(), 8, 8, 8);
            dsp.weight(1, t.as_mut_ptr(), 8, 8, w);
            (a, pixel::satd(cp, stride, t.as_ptr(), 8, 8, 8))
        };
        let ic = cur.intra[i] as u32;
        plain += a.min(ic) as u64;
        weighted += b.min(ic) as u64;
    }
    weighted * 100 < plain * 98
}

/// Where [`estimate_row`] writes; every element is written by one thread.
struct Out<'a> {
    cost: &'a crate::frame::Shared<u16>,
    mode: &'a crate::frame::Shared<u8>,
    mv: &'a [crate::frame::Shared<[i16; 2]>; 2],
}

/// # Safety
/// [`crate::pixel_avx2::available`] must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn estimate_row_avx2(
    cur: &LowRes,
    r0: &Plane,
    r1: Option<&Plane>,
    hint: Option<(&Est, [i32; 2])>,
    my: usize,
    out: &Out,
) {
    estimate_row::<crate::pixel_avx2::Avx2>(cur, r0, r1, hint, my, out)
}

/// One row of macroblocks of [`estimate`].
#[inline(always)]
fn estimate_row<K: Kernels>(
    cur: &LowRes,
    r0: &Plane,
    r1: Option<&Plane>,
    hint: Option<(&Est, [i32; 2])>,
    my: usize,
    out: &Out,
) {
    let (mb_w, mb_h) = (cur.mb_w, cur.mb_h);
    let n = mb_w * mb_h;
    let stride = cur.plane.stride;
    let mut left = [[0i16; 2]; 2];
    let mut tmp = [[0u8; 64]; 2];
    for mx in 0..mb_w {
        let i = my * mb_w + mx;
        if copies_left(cur.sparse, mx, my) {
            out.cost.set(i, out.cost.get(i - 1));
            out.mode.set(i, out.mode.get(i - 1));
            out.mv[0].set(i, left[0]);
            out.mv[1].set(i, left[1]);
            continue;
        }
        let (x, y) = ((mx * 8) as i32, (my * 8) as i32);
        let lo = [-LMARGIN - x, -LMARGIN - y];
        let hi = [(mb_w * 8) as i32 + LMARGIN - 8 - x, (mb_h * 8) as i32 + LMARGIN - 8 - y];
        let cp = cur.plane.at(x as isize, y as isize) as *const u8;
        let ic = cur.intra[i] as u32;
        let mut best = (ic, 0u8);
        let mut mvs = [[0i16; 2]; 2];
        let mut blocks: [Block; 2] = [(std::ptr::null(), None); 2];
        let mut bits = [0u32; 2];
        for (l, r) in [Some(r0), r1].into_iter().enumerate() {
            let Some(r) = r else { continue };
            let s = Search { cur: cp, stride, r, x, y, lo, hi, pred: left[l] };
            // SAFETY: the block is inside the picture; the limits keep references
            // inside the padding (`LMARGIN` + 8 + 1 <= `LPAD`).
            let mut cands = [left[l]; 5];
            if let Some((h, scale)) = hint {
                let sc = |mv: [i16; 2]| {
                    [
                        (mv[0] as i32 * scale[l]).clamp(-2000, 2000) as i16,
                        (mv[1] as i32 * scale[l]).clamp(-2000, 2000) as i16,
                    ]
                };
                cands[1] = sc(h.mv[0][i]);
                cands[2] = sc(h.mv[0][(i + mb_w).min(n - 1)]);
                cands[3] = sc(h.mv[0][(i + 1).min(n - 1)]);
                cands[4] = sc(h.global);
            }
            let few = cur.sparse || hint.is_some_and(|h| h.1[0] != 1);
            let (mv, c) = unsafe { s.run::<K>(&cands, if few { 3 } else { 16 }, cur.sparse) };
            mvs[l] = mv;
            blocks[l] = block(r, x, y, [mv[0] as i32, mv[1] as i32]);
            bits[l] = s.bits([mv[0] as i32, mv[1] as i32]);
            if c < best.0 {
                best = (c, 1 + l as u8);
            }
        }
        if r1.is_some() {
            // SAFETY: the blocks are 8x8 samples of the padded planes; `tmp` holds 64 each.
            let c = unsafe {
                let mut p = [(std::ptr::null::<u8>(), 0); 2];
                for ((p, tmp), b) in p.iter_mut().zip(&mut tmp).zip(blocks) {
                    *p = match b {
                        (a, None) => (a, stride),
                        (a, Some(b)) => {
                            pixel::avg2(tmp.as_mut_ptr(), 8, a, stride, b, stride, 8, 8);
                            (tmp.as_ptr(), 8)
                        }
                    };
                }
                let mut both = [0u8; 64];
                pixel::avg2(both.as_mut_ptr(), 8, p[0].0, p[0].1, p[1].0, p[1].1, 8, 8);
                K::satd::<8>(cp, stride, both.as_ptr(), 8, 8)
            } + bits[0]
                + bits[1];
            if c < best.0 {
                best = (c, 3);
            }
        }
        left = mvs;
        out.cost.set(i, best.0.min(u16::MAX as u32) as u16);
        out.mode.set(i, best.1);
        out.mv[0].set(i, mvs[0]);
        out.mv[1].set(i, mvs[1]);
    }
}

/// Estimate the cost of `cur` predicted from `r0` (and `r1` for a B picture).
/// `hint` supplies starting vectors: the list 0 vectors of another estimate, times
/// a factor per list.
pub fn estimate(
    pool: Option<&Pool>,
    cur: &LowRes,
    r0: &Plane,
    r1: Option<&Plane>,
    hint: Option<(&Est, [i32; 2])>,
) -> Est {
    let (mb_w, mb_h) = (cur.mb_w, cur.mb_h);
    let n = mb_w * mb_h;
    let cost_s = crate::frame::Shared::new(n, 0u16);
    let mode_s = crate::frame::Shared::new(n, 0u8);
    let mv_s = [crate::frame::Shared::new(n, [0i16; 2]), crate::frame::Shared::new(n, [0i16; 2])];
    let out = Out { cost: &cost_s, mode: &mode_s, mv: &mv_s };
    par::for_each(pool, mb_h, |my| {
        #[cfg(target_arch = "x86_64")]
        if crate::pixel_avx2::available() {
            // SAFETY: the processor has the features.
            return unsafe { estimate_row_avx2(cur, r0, r1, hint, my, &out) };
        }
        estimate_row::<Base>(cur, r0, r1, hint, my, &out)
    });
    let mb_cost: Vec<u16> = (0..n).map(|i| cost_s.get(i)).collect();
    let mode: Vec<u8> = (0..n).map(|i| mode_s.get(i)).collect();
    Est {
        cost: mb_cost.iter().map(|&c| c as u64).sum(),
        intra_mbs: mode.iter().filter(|&&m| m == 0).count() as u32,
        mb_cost,
        mode,
        weight: None,
        other: false,
        global: hint
            .map_or([0; 2], |(h, scale)| [0, 1].map(|k| (h.global[k] as i32 * scale[0]).clamp(-2000, 2000) as i16)),
        mv: [(0..n).map(|i| mv_s[0].get(i)).collect(), (0..n).map(|i| mv_s[1].get(i)).collect()],
    }
}

/// One picture's part in the macroblock tree.
pub struct Flow<'a> {
    pub est: &'a Est,
    pub intra: &'a [u16],
    /// [`LowRes::weight`], if it applies.
    pub weight: Option<&'a [f32]>,
    /// What later pictures take from this one.
    pub prop_in: Option<&'a [f32]>,
    /// `est` predicts from the previous picture only, and stands in for the prediction
    /// of a B picture whose references are this many times as far away.
    pub scaled: Option<[i32; 2]>,
}

/// Macroblock tree: add to `out[list]` what the picture takes from its references.
pub fn propagate(f: &Flow, mut out: [Option<&mut [f32]>; 2], mb_w: usize, mb_h: usize) {
    for my in 0..mb_h {
        for mx in 0..mb_w {
            let i = my * mb_w + mx;
            let mode = f.est.mode[i];
            if mode == 0 {
                continue;
            }
            let ic = f.intra[i].max(1) as f32;
            let c = (f.est.mb_cost[i] as f32).min(ic);
            let amount = (ic * f.weight.map_or(1.0, |w| w[i]) + f.prop_in.map_or(0.0, |p| p[i])) * (ic - c) / ic;
            if amount <= 0.0 {
                continue;
            }
            let mode = if f.scaled.is_some() { 3 } else { mode };
            let amount = if mode == 3 { amount * 0.5 } else { amount };
            for l in 0..2 {
                if mode & (1 << l) == 0 {
                    continue;
                }
                let Some(o) = out[l].as_deref_mut() else { continue };
                let mv = match f.scaled {
                    Some(d) => f.est.mv[0][i].map(|v| v as i32 * d[l]),
                    None => f.est.mv[l][i].map(|v| v as i32),
                };
                let (x, y) = (mx as i32 * 16 + mv[0], my as i32 * 16 + mv[1]);
                let (bx, by, fx, fy) = (x >> 4, y >> 4, (x & 15) as f32, (y & 15) as f32);
                for (dx, dy, wgt) in [
                    (0, 0, (16.0 - fx) * (16.0 - fy)),
                    (1, 0, fx * (16.0 - fy)),
                    (0, 1, (16.0 - fx) * fy),
                    (1, 1, fx * fy),
                ] {
                    let (tx, ty) = (bx + dx, by + dy);
                    if wgt > 0.0 && tx >= 0 && ty >= 0 && (tx as usize) < mb_w && (ty as usize) < mb_h {
                        o[ty as usize * mb_w + tx as usize] += amount * wgt * (1.0 / 256.0);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane of flat blocks of this brightness with noise of up to `noise` either way.
    fn noisy(level: u8, noise: i32, seed: u32) -> Plane {
        let p = Plane::new(64, 48, LPAD);
        let mut r = seed;
        for (x, y) in (0..48).flat_map(|y| (0..64).map(move |x| (x, y))) {
            r = r.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let v = level as i32 + (r >> 16) as i32 % (2 * noise + 1) - noise;
            // SAFETY: the sample is inside the plane, which nothing else refers to.
            unsafe { *p.at(x, y) = v as u8 };
        }
        p
    }

    #[test]
    fn new_noise_is_not_a_new_scene() {
        let a = noisy(60, 4, 1);
        assert!(!differs(&a, &noisy(60, 4, 77), 8, 6));
        assert!(differs(&a, &noisy(70, 4, 77), 8, 6));
    }

    #[test]
    fn faint_texture_is_between_flat_and_busy() {
        let faint_at = |variance: f64| faint(aq_offset(crate::fmath::log2(variance + 1.0) as f32));
        assert!([0.0, 1.0, 200.0].into_iter().all(|v| faint_at(v) < 1e-5));
        assert!([8.0, 10.0].into_iter().all(|v| faint_at(v) == 1.0));
        let (at, offset) = (|e: f32| applied(aq_offset(e)), |e: f32| smooth(aq_offset(e)));
        // The finest QP is for dither, not for a gradient without any.
        assert!(at(FLAT) < at(0.5) && at(0.5) < at(0.0) && at(0.0) < at(5.0));
        assert!(at(FLAT) < at(3.0) && at(3.0) < at(6.0));
        assert_eq!([offset(3.0), offset(FLAT)], [0.0; 2]);
        assert!((offset(0.0) - 1.0).abs() < 1e-5);
    }

    /// Only a picture whose macroblocks are ramps without dither counts as a gradient.
    #[test]
    fn gradients_are_told_from_dither_and_edges() {
        let of = |luma: &dyn Fn(i32, i32) -> i32| {
            let pic = crate::frame::Picture::new(10, 8, [8, 8], LPAD);
            for (x, y) in (0..128).flat_map(|y| (0..160).map(move |x| (x, y))) {
                // SAFETY: the sample is inside the plane, which nothing else refers to.
                unsafe { *pic.y.at(x as isize, y as isize) = luma(x, y) as u8 };
            }
            LowRes::new(None, &pic, 10, 8, 0, true, false, false, None).gradient
        };
        assert_eq!(of(&|_, _| 90), 0.0, "flat");
        assert_eq!(of(&|x, y| 60 + (x + 2 * y) / 11), 1.0, "a gradient");
        assert_eq!(of(&|x, y| 60 + (x + 2 * y + 11 * ((x ^ y) & 1)) / 11), 0.0, "a dithered one");
        assert_eq!(of(&|x, _| if x / 20 % 2 == 0 { 30 } else { 200 }), 0.0, "bars");
    }
}
