//! Motion estimation for one block: integer search (diamond, hexagon or uneven
//! multi-hexagon) followed by half and quarter sample refinement.
use super::frame::{ref_planes, Plane, MV_MARGIN};
use super::pixel::{Base, Kernels};
use super::px::*;
use crate::bits::se_len;
use crate::config::MeMethod;

/// One block to search for in one reference picture.
pub struct MeBlock<'a> {
    pub src: *const Px,
    pub ss: usize,
    /// The full and half sample planes of that picture.
    pub r: &'a [Plane; 4],
    /// Position of the block in the picture, in samples.
    pub x: i32,
    pub y: i32,
    pub w: usize,
    pub h: usize,
    /// Motion vector predictor (quarter samples).
    pub mvp: [i16; 2],
    pub lambda: u32,
    /// SAD per sample above which the hexagon search is preceded by a wide one.
    pub wide: u32,
    /// The starting points are those of a good search of the whole macroblock: only
    /// look around the best of them.
    pub quick: bool,
    /// Take the half-sample step by SAD and only the quarter-sample one by SATD.
    pub hpel_sad: bool,
    /// A block that is not near this cost by half-sample vectors is not searched further.
    pub limit: u32,
    /// The same by SAD and whole-sample vectors.
    pub limit_sad: u32,
    /// Take the first quarter-sample step only to the side of the cheaper half-sample ones.
    pub qpel_side: bool,
    /// Inclusive motion vector limits in quarter samples.
    pub lo: [i32; 2],
    pub hi: [i32; 2],
}

/// What a search has found.
pub struct Found {
    pub mv: [i16; 2],
    /// SATD and vector bits.
    pub cost: u32,
    /// SAD and vector bits of the whole-sample vector before the steps between the samples.
    pub sad: u32,
    /// See [`crate::state::MbState::wide`].
    pub wide: u8,
}

/// Motion vector limits (quarter samples) of a `w`x`h` block at (`x`, `y`) in a
/// `pw`x`ph` picture: the block stays within the padded reference and the vertical
/// component within `range_v` samples.
pub fn mv_limits(x: i32, y: i32, w: usize, h: usize, pw: usize, ph: usize, range_v: i32) -> ([i32; 2], [i32; 2]) {
    let m = MV_MARGIN + 16;
    let lo = [(-m - x).max(-2040) * 4, (-m - y).max(-range_v) * 4];
    let hi = [(pw as i32 + m - w as i32 - x).min(2040) * 4, (ph as i32 + m - h as i32 - y).min(range_v) * 4];
    (lo, hi)
}

static HEX: [(i32, i32); 6] = [(-2, 0), (-1, -2), (1, -2), (2, 0), (1, 2), (-1, 2)];
static SQUARE: [[(i32, i32); 4]; 2] = [[(-1, -1), (0, -1), (1, -1), (-1, 0)], [(1, 0), (-1, 1), (0, 1), (1, 1)]];
static DIAMOND: [(i32, i32); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
/// The 16 points of the uneven multi-hexagon pattern (scaled by the ring number).
static UMH: [(i32, i32); 16] = [
    (-4, 2),
    (-4, 1),
    (-4, 0),
    (-4, -1),
    (-4, -2),
    (4, -2),
    (4, -1),
    (4, 0),
    (4, 1),
    (4, 2),
    (2, 3),
    (2, -3),
    (-2, 3),
    (-2, -3),
    (0, 4),
    (0, -4),
];

/// The best whole-sample vector so far, and the search that improves it.
struct Full<'a, 'b, K, const W: usize, const H: usize> {
    b: &'a MeBlock<'b>,
    /// Top-left of the co-located block in the reference.
    p0: *const Px,
    stride: usize,
    /// Inclusive limits in whole samples.
    lo: [i32; 2],
    hi: [i32; 2],
    best: (i32, i32),
    cost: u32,
    k: std::marker::PhantomData<K>,
}

impl<K: Kernels, const W: usize, const H: usize> Full<'_, '_, K, W, H> {
    #[inline(always)]
    fn inside(&self, (x, y): (i32, i32)) -> bool {
        x >= self.lo[0] && x <= self.hi[0] && y >= self.lo[1] && y <= self.hi[1]
    }

    /// Try `N` displacements that are all within the limits; the first of equals wins.
    #[inline(always)]
    fn try_all<const N: usize>(&mut self, v: [(i32, i32); N]) {
        debug_assert!(v.iter().all(|&v| self.inside(v)));
        let p = v.map(|(x, y)| self.p0.wrapping_offset(y as isize * self.stride as isize + x as isize));
        // SAFETY: the displacements are within the limits, so the blocks are inside the
        // padded plane; the source block is `W`x`H` samples.
        let sad = unsafe { K::sad_n::<W, N>(self.b.src, self.b.ss, p, self.stride, H) };
        for i in 0..N {
            let cost = sad[i] + self.b.mv_cost(v[i].0 * 4, v[i].1 * 4);
            if cost < self.cost {
                self.cost = cost;
                self.best = v[i];
            }
        }
    }

    /// Try the displacements `c + d` for each `d`, leaving out those beyond the limits.
    #[inline(always)]
    fn around<const N: usize>(&mut self, c: (i32, i32), d: [(i32, i32); N]) {
        let v = d.map(|d| (c.0 + d.0, c.1 + d.1));
        if v.iter().all(|&v| self.inside(v)) {
            self.try_all(v);
        } else {
            for v in v {
                if self.inside(v) {
                    self.try_all([v]);
                }
            }
        }
    }
}

impl MeBlock<'_> {
    #[inline(always)]
    fn mv_cost(&self, mx: i32, my: i32) -> u32 {
        self.lambda * (se_len(mx - self.mvp[0] as i32) + se_len(my - self.mvp[1] as i32))
    }

    /// Cost at a quarter-sample vector: SATD (or SAD) plus the motion vector cost.
    #[inline(always)]
    fn cost_sub<K: Kernels, const W: usize, const H: usize>(&self, mx: i32, my: i32, satd: bool) -> u32 {
        let (a, b) = ref_planes(self.r, self.x * 4 + mx, self.y * 4 + my);
        let stride = self.r[0].stride;
        // SAFETY: the vector is within the limits, so the blocks are inside the padded planes.
        let d = unsafe {
            match (satd, b) {
                (true, None) => K::satd::<W>(self.src, self.ss, a, stride, H),
                (true, Some(b)) => K::satd_avg::<W>(self.src, self.ss, a, b, stride, H),
                (false, None) => K::sad_n::<W, 1>(self.src, self.ss, [a], stride, H)[0],
                (false, Some(b)) => K::sad_avg::<W>(self.src, self.ss, a, b, stride, H),
            }
        };
        d + self.mv_cost(mx, my)
    }

    /// Search starting from the predictor and `cands` (quarter-sample vectors).
    /// Returns the best vector and its cost (SATD + motion vector bits * lambda).
    pub fn search(&self, method: MeMethod, range: i32, cands: &[[i16; 2]], subme: u8) -> Found {
        #[cfg(target_arch = "x86_64")]
        if super::pixel_avx2::available() {
            // SAFETY: the processor has the features.
            return unsafe {
                match (self.w, self.h) {
                    (16, 16) => self.search_avx2::<16, 16>(method, range, cands, subme),
                    (16, 8) => self.search_avx2::<16, 8>(method, range, cands, subme),
                    (8, 16) => self.search_avx2::<8, 16>(method, range, cands, subme),
                    _ => self.search_avx2::<8, 8>(method, range, cands, subme),
                }
            };
        }
        match (self.w, self.h) {
            (16, 16) => self.search_with::<Base, 16, 16>(method, range, cands, subme),
            (16, 8) => self.search_with::<Base, 16, 8>(method, range, cands, subme),
            (8, 16) => self.search_with::<Base, 8, 16>(method, range, cands, subme),
            _ => self.search_with::<Base, 8, 8>(method, range, cands, subme),
        }
    }

    /// # Safety
    /// [`super::pixel_avx2::available`] must hold.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn search_avx2<const W: usize, const H: usize>(
        &self,
        method: MeMethod,
        range: i32,
        cands: &[[i16; 2]],
        subme: u8,
    ) -> Found {
        self.search_with::<super::pixel_avx2::Avx2, W, H>(method, range, cands, subme)
    }

    #[inline(always)]
    fn search_with<K: Kernels, const W: usize, const H: usize>(
        &self,
        method: MeMethod,
        range: i32,
        cands: &[[i16; 2]],
        subme: u8,
    ) -> Found {
        debug_assert!(self.w == W && self.h == H);
        let plane = &self.r[0];
        let mut f = Full::<K, W, H> {
            b: self,
            p0: plane.at(self.x as isize, self.y as isize),
            stride: plane.stride,
            lo: [(self.lo[0] + 3) >> 2, (self.lo[1] + 3) >> 2],
            hi: [self.hi[0] >> 2, self.hi[1] >> 2],
            best: (0, 0),
            cost: u32::MAX,
            k: std::marker::PhantomData,
        };
        // ---- starting points: neighbouring blocks mostly agree, every one is tried once
        let mut start = [(0, 0); 16];
        // (-32768, -32768): no vector is that long.
        let mut keys = [0x8000_8000u32; 16];
        let mut n = 0;
        for &v in std::iter::once(&self.mvp).chain(cands) {
            let v =
                (((v[0] as i32 + 2) >> 2).clamp(f.lo[0], f.hi[0]), ((v[1] as i32 + 2) >> 2).clamp(f.lo[1], f.hi[1]));
            let key = (v.0 as u32) << 16 | v.1 as u16 as u32;
            if n < start.len() && !keys.iter().fold(false, |any, &k| any | (k == key)) {
                (start[n], keys[n]) = (v, key);
                n += 1;
            }
        }
        let (four, rest) = start[..n].as_chunks::<4>();
        for &v in four {
            f.try_all(v);
        }
        match *rest {
            [a] => f.try_all([a]),
            [a, b] => f.try_all([a, b]),
            [a, b, c] => f.try_all([a, b, c]),
            _ => {}
        }
        // ---- whole-sample search
        let mut wide = 0;
        let (method, range) = if self.quick { (MeMethod::Dia, 4) } else { (method, range) };
        match method {
            MeMethod::Dia => {
                for _ in 0..range {
                    let c = f.best;
                    f.around(c, DIAMOND);
                    if f.best == c {
                        break;
                    }
                }
            }
            MeMethod::Hex | MeMethod::Umh => {
                // Blocks that hardly any starting point predicts are worth a wide search.
                if method == MeMethod::Umh || f.cost > (W * H) as u32 * self.wide {
                    let before = f.cost;
                    // Unsymmetrical cross.
                    let c = f.best;
                    let mut d = 1;
                    while d <= range {
                        if d <= range / 2 {
                            f.around(c, [(d, 0), (-d, 0), (0, d), (0, -d)]);
                        } else {
                            f.around(c, [(d, 0), (-d, 0)]);
                        }
                        d += 2;
                    }
                    // 5x5 around the best so far.
                    let c = f.best;
                    for dy in -2..=2 {
                        if dy == 0 {
                            f.around(c, [(-2, 0), (-1, 0), (1, 0), (2, 0)]);
                        } else {
                            f.around(c, [(-2, dy), (-1, dy), (0, dy), (1, dy), (2, dy)]);
                        }
                    }
                    // Uneven multi-hexagon rings.
                    let c = f.best;
                    for ring in 1..=(range / 4).max(1) {
                        for quad in UMH.as_chunks::<4>().0 {
                            f.around(c, quad.map(|(x, y)| (x * ring, y * ring)));
                        }
                    }
                    wide = 1 + (f.cost < before - before / 2) as u8;
                }
                // The hexagon's points in order around it: after a step to point `k` only
                // that one and its two neighbours are new.
                let mut from = None;
                for _ in 0..(range / 2).max(1) {
                    let c = f.best;
                    match from {
                        None => {
                            f.around(c, [HEX[0], HEX[1], HEX[2], HEX[3]]);
                            f.around(c, [HEX[4], HEX[5]]);
                        }
                        Some(k) => {
                            let mut three = [(k + 5) % 6, k, (k + 1) % 6];
                            // In table order, which decides between equals.
                            three.sort_unstable();
                            f.around(c, three.map(|k: usize| HEX[k]));
                        }
                    }
                    if f.best == c {
                        break;
                    }
                    from = HEX.iter().position(|d| (c.0 + d.0, c.1 + d.1) == f.best);
                }
                let c = f.best;
                if from.is_none() {
                    // The whole hexagon was worse: the corners would hardly ever win.
                    f.around(c, DIAMOND);
                } else {
                    for quad in SQUARE {
                        f.around(c, quad);
                    }
                }
            }
        }
        // ---- sub-sample refinement
        let (hpel_iters, qpel_iters, satd) = match subme {
            0 => (0, 0, false),
            1 => (1, 1, false),
            2 => (1, 1, true),
            3 => (2, 1, true),
            _ => (2, 2, true),
        };
        let (mut mx, mut my) = (f.best.0 * 4, f.best.1 * 4);
        let mut bcost = f.cost;
        let sad = f.cost;
        if sad > self.limit_sad {
            // More than the limit in proportion; costs are added to, so it stays far from overflow.
            let limit = self.limit.min(u32::MAX / 8) as u64;
            let cost = (limit * sad as u64 / self.limit_sad.max(1) as u64).min(u32::MAX as u64 / 4) as u32;
            return Found { mv: [mx as i16, my as i16], cost, sad, wide };
        }
        // The metric `bcost` is in.
        let mut in_satd = false;
        // Quarter-sample steps worth a try, in the order of `DIAMOND`.
        let mut toward = [true; 4];
        for (step, iters) in [(2, hpel_iters), (1, qpel_iters)] {
            let satd = satd && !(self.hpel_sad && step == 2);
            if satd && !in_satd {
                bcost = self.cost_sub::<K, W, H>(mx, my, true);
                in_satd = true;
            }
            if step == 1 && in_satd && bcost > self.limit.saturating_add(self.limit / 16) {
                break;
            }
            let mut from = (mx, my);
            for it in 0..iters {
                let c = (mx, my);
                let v = DIAMOND.map(|(dx, dy)| (c.0 + dx * step, c.1 + dy * step));
                let inside =
                    |(x, y): (i32, i32)| x >= self.lo[0] && x <= self.hi[0] && y >= self.lo[1] && y <= self.hi[1];
                if step == 2 && !satd && v.iter().all(|&v| inside(v)) {
                    // Half-sample positions are straight in the planes.
                    let p = v.map(|(x, y)| ref_planes(self.r, self.x * 4 + x, self.y * 4 + y).0);
                    // SAFETY: the vectors are within the limits, so the blocks are inside
                    // the padded planes.
                    let sad = unsafe { K::sad_n::<W, 4>(self.src, self.ss, p, plane.stride, H) };
                    let costs: [u32; 4] = std::array::from_fn(|i| sad[i] + self.mv_cost(v[i].0, v[i].1));
                    if costs.iter().all(|&c| c >= bcost) {
                        // No half-sample step helped: the minimum is on the cheaper side of each axis.
                        for i in 0..4 {
                            let other = 3 - i; // the point across, see `DIAMOND`
                            toward[i] = costs[i] < costs[other] || (costs[i] == costs[other] && i < other);
                        }
                    }
                    for i in 0..4 {
                        let cost = costs[i];
                        if cost < bcost {
                            bcost = cost;
                            (mx, my) = v[i];
                        }
                    }
                } else {
                    for (i, v) in v.into_iter().enumerate() {
                        if step == 1 && (iters == 1 || it == 0 && self.qpel_side) && !toward[i] {
                            continue;
                        }
                        // Not back to where the last step came from.
                        if v == from || !inside(v) {
                            continue;
                        }
                        let cost = self.cost_sub::<K, W, H>(v.0, v.1, satd);
                        if cost < bcost {
                            bcost = cost;
                            (mx, my) = v;
                        }
                    }
                }
                if (mx, my) == c {
                    break;
                }
                from = c;
            }
        }
        if !in_satd {
            bcost = self.cost_sub::<K, W, H>(mx, my, true);
        }
        Found { mv: [mx as i16, my as i16], cost: bcost, sad, wide }
    }
}
