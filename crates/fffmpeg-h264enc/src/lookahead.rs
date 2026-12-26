//! Look-ahead on half-resolution pictures: intra and inter cost estimates that drive
//! scene cut detection, B picture placement, rate control and the macroblock tree,
//! plus the variance map of adaptive quantisation.
use crate::frame::{Picture, Plane};
use crate::par;
use crate::par::Pool;
use crate::pixel;

const LPAD: usize = 32;
/// How far (whole low resolution samples) a block may reach outside the picture.
const LMARGIN: i32 = 24;

/// Half-resolution version of a source picture.
pub struct LowRes {
    /// `[full, horizontal half, vertical half, centre]` (bilinear).
    pub planes: [Plane; 4],
    pub mb_w: usize,
    pub mb_h: usize,
    /// Intra cost of every macroblock.
    pub intra: Vec<u16>,
    pub intra_sum: u64,
    /// Adaptive quantisation: QP offset of every macroblock at strength 1.
    pub aq: Vec<f32>,
    pub display: i64,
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
}

#[inline(always)]
fn mv_bits(d: i32) -> u32 {
    2 * (32 - (d.unsigned_abs() + 1).leading_zeros()) - 1
}

impl LowRes {
    /// `planes`: the planes of a picture that is no longer needed, to use again.
    pub fn new(
        pool: Option<&Pool>,
        pic: &Picture,
        mb_w: usize,
        mb_h: usize,
        display: i64,
        aq: bool,
        planes: Option<[Plane; 4]>,
    ) -> LowRes {
        let (w, h) = (mb_w * 8, mb_h * 8);
        let l = || Plane::new(w, h, LPAD);
        let planes = planes.unwrap_or_else(|| [l(), l(), l(), l()]);
        let ss = pic.y.stride;
        par::for_each(pool, mb_h, |my| {
            for y in my * 8..my * 8 + 8 {
                // SAFETY: rows `2y`, `2y + 1` of the source and row `y` of the low
                // resolution plane exist; rows are written by one thread each.
                unsafe {
                    let s = pic.y.at(0, 2 * y as isize) as *const u8;
                    let a = std::slice::from_raw_parts(s, 2 * w);
                    let b = std::slice::from_raw_parts(s.add(ss), 2 * w);
                    let d = std::slice::from_raw_parts_mut(planes[0].at(0, y as isize), w);
                    for x in 0..w {
                        d[x] = ((a[2 * x] as u32 + a[2 * x + 1] as u32 + b[2 * x] as u32 + b[2 * x + 1] as u32 + 2)
                            >> 2) as u8;
                    }
                }
            }
        });
        planes[0].extend_rows(0, h);
        let stride = planes[0].stride;
        let n = w + 2 * LPAD - 2;
        let rows = h + 2 * LPAD - 2;
        par::for_each(pool, rows.div_ceil(16), |c| {
            for r in c * 16..(c * 16 + 16).min(rows) {
                let y = r as isize - (LPAD as isize - 1);
                // SAFETY: rows `y`, `y + 1` and columns `-(LPAD - 1) ..= w + LPAD - 1` are
                // inside the padded planes; destination rows are written by one thread each.
                unsafe {
                    let s = planes[0].at(-(LPAD as isize - 1), y) as *const u8;
                    let a = std::slice::from_raw_parts(s, n + 1);
                    let b = std::slice::from_raw_parts(s.add(stride), n + 1);
                    let dh = std::slice::from_raw_parts_mut(planes[1].at(-(LPAD as isize - 1), y), n);
                    let dv = std::slice::from_raw_parts_mut(planes[2].at(-(LPAD as isize - 1), y), n);
                    let dc = std::slice::from_raw_parts_mut(planes[3].at(-(LPAD as isize - 1), y), n);
                    for x in 0..n {
                        let (p, q, r, t) = (a[x] as u32, a[x + 1] as u32, b[x] as u32, b[x + 1] as u32);
                        dh[x] = ((p + q + 1) >> 1) as u8;
                        dv[x] = ((p + r + 1) >> 1) as u8;
                        dc[x] = ((p + q + r + t + 2) >> 2) as u8;
                    }
                }
            }
        });
        // ---- intra costs and variances
        let mut intra = vec![0u16; mb_w * mb_h];
        let mut energy = vec![0f32; if aq { mb_w * mb_h } else { 0 }];
        {
            let intra_s = crate::frame::Shared::new(mb_w * mb_h, 0u16);
            let energy_s = crate::frame::Shared::new(energy.len(), 0f32);
            par::for_each(pool, mb_h, |my| {
                for mx in 0..mb_w {
                    // SAFETY: the block and its neighbours (inside the padding at the
                    // picture edge) are valid; each element is written by one thread.
                    unsafe {
                        let p = planes[0].at(mx as isize * 8, my as isize * 8) as *const u8;
                        intra_s.set(my * mb_w + mx, intra_cost(p, stride, mx > 0, my > 0));
                        if aq {
                            let (x, y) = (mx as isize * 16, my as isize * 16);
                            let var = |pl: &Plane, x: isize, y: isize, n: usize| {
                                let (s, ss) = pixel::var_sums(pl.at(x, y), pl.stride, n, n);
                                ss as f32 - (s as f32 * s as f32) / (n * n) as f32
                            };
                            let v = var(&pic.y, x, y, 16) + var(&pic.u, x / 2, y / 2, 8) + var(&pic.v, x / 2, y / 2, 8);
                            energy_s.set(my * mb_w + mx, (v / 256.0 + 16.0).log2());
                        }
                    }
                }
            });
            for (i, v) in intra.iter_mut().enumerate() {
                *v = intra_s.get(i);
            }
            for (i, v) in energy.iter_mut().enumerate() {
                *v = energy_s.get(i);
            }
        }
        if aq {
            let mean = energy.iter().sum::<f32>() / energy.len() as f32;
            for e in energy.iter_mut() {
                *e = (0.9 * (*e - mean)).clamp(-6.0, 6.0);
            }
        }
        let intra_sum = intra.iter().map(|&c| c as u64).sum();
        LowRes { planes, mb_w, mb_h, intra, intra_sum, aq: energy, display }
    }
}

/// Cheapest of DC, vertical and horizontal prediction from the source neighbours.
///
/// # Safety
/// The 8x8 block at `p` and the row above / column left of it must be readable.
unsafe fn intra_cost(p: *const u8, stride: usize, left: bool, top: bool) -> u16 {
    let mut pred = [0u8; 64];
    let mut t = [128u8; 8];
    let mut l = [128u8; 8];
    // SAFETY: guaranteed by the caller.
    unsafe {
        if top {
            t.copy_from_slice(std::slice::from_raw_parts(p.sub(stride), 8));
        }
        if left {
            for (y, v) in l.iter_mut().enumerate() {
                *v = *p.add(y * stride).sub(1);
            }
        }
        let st: u32 = t.iter().map(|&v| v as u32).sum();
        let sl: u32 = l.iter().map(|&v| v as u32).sum();
        let dc = match (top, left) {
            (true, true) => (st + sl + 8) >> 4,
            (true, false) => (st + 4) >> 3,
            (false, true) => (sl + 4) >> 3,
            _ => 128,
        } as u8;
        pred.fill(dc);
        let mut best = pixel::satd(p, stride, pred.as_ptr(), 8, 8, 8);
        if top {
            for y in 0..8 {
                pred[y * 8..y * 8 + 8].copy_from_slice(&t);
            }
            best = best.min(pixel::satd(p, stride, pred.as_ptr(), 8, 8, 8));
        }
        if left {
            for y in 0..8 {
                pred[y * 8..y * 8 + 8].fill(l[y]);
            }
            best = best.min(pixel::satd(p, stride, pred.as_ptr(), 8, 8, 8));
        }
        if top && left {
            // Plane through the neighbours' gradients.
            let tl = *p.sub(stride + 1) as i32;
            for y in 0..8 {
                for x in 0..8 {
                    pred[y * 8 + x] = (t[x] as i32 + l[y] as i32 - tl).clamp(0, 255) as u8;
                }
            }
            best = best.min(pixel::satd(p, stride, pred.as_ptr(), 8, 8, 8));
        }
        (best + 6).min(u16::MAX as u32) as u16
    }
}

struct Search<'a> {
    cur: *const u8,
    stride: usize,
    r: &'a LowRes,
    x: i32,
    y: i32,
    lo: [i32; 2],
    hi: [i32; 2],
    pred: [i16; 2],
}

impl Search<'_> {
    #[inline(always)]
    fn ptr(&self, mv: [i32; 2]) -> *const u8 {
        let sel = ((mv[1] & 1) * 2 + (mv[0] & 1)) as usize;
        self.r.planes[sel].at((self.x + (mv[0] >> 1)) as isize, (self.y + (mv[1] >> 1)) as isize)
    }
    #[inline(always)]
    fn bits(&self, mv: [i32; 2]) -> u32 {
        mv_bits(mv[0] - self.pred[0] as i32) + mv_bits(mv[1] - self.pred[1] as i32)
    }
    /// Best vector (half-sample units) and its cost (SATD + vector bits).
    ///
    /// # Safety
    /// `cur` must be valid for 8 rows of 8 samples; the limits keep the reference
    /// block inside the padded planes.
    unsafe fn run(&self, cands: &[[i16; 2]], iters: usize) -> ([i16; 2], u32) {
        // SAFETY: all positions are clamped to the limits.
        unsafe {
            let sad = |mv: [i32; 2]| pixel::sad(self.cur, self.stride, self.ptr(mv), self.stride, 8, 8) + self.bits(mv);
            let clampf = |mv: [i16; 2]| {
                [
                    ((mv[0] as i32) >> 1).clamp(self.lo[0], self.hi[0]) * 2,
                    ((mv[1] as i32) >> 1).clamp(self.lo[1], self.hi[1]) * 2,
                ]
            };
            let mut best = [0i32; 2];
            let mut bc = sad(best);
            for &c in cands {
                let mv = clampf(c);
                if mv != best {
                    let s = sad(mv);
                    if s < bc {
                        bc = s;
                        best = mv;
                    }
                }
            }
            let inside = |mv: [i32; 2]| {
                mv[0] >= self.lo[0] * 2 && mv[0] <= self.hi[0] * 2 && mv[1] >= self.lo[1] * 2 && mv[1] <= self.hi[1] * 2
            };
            // A match this good needs no search.
            if bc >= 96 {
                // Hexagon steps, then the four neighbours.
                for _ in 0..iters {
                    let c = best;
                    for d in [[4, 0], [-4, 0], [2, 4], [2, -4], [-2, 4], [-2, -4]] {
                        let mv = [c[0] + d[0], c[1] + d[1]];
                        if inside(mv) {
                            let s = sad(mv);
                            if s < bc {
                                bc = s;
                                best = mv;
                            }
                        }
                    }
                    if best == c {
                        break;
                    }
                }
                let c = best;
                for d in [[2, 0], [-2, 0], [0, 2], [0, -2]] {
                    let mv = [c[0] + d[0], c[1] + d[1]];
                    if inside(mv) {
                        let s = sad(mv);
                        if s < bc {
                            bc = s;
                            best = mv;
                        }
                    }
                }
                // Half-sample step.
                let c = best;
                for d in [[1, 0], [-1, 0], [0, 1], [0, -1]] {
                    let mv = [c[0] + d[0], c[1] + d[1]];
                    let s = sad(mv);
                    if s < bc {
                        bc = s;
                        best = mv;
                    }
                }
            }
            let bc = pixel::satd(self.cur, self.stride, self.ptr(best), self.stride, 8, 8) + self.bits(best);
            ([best[0] as i16, best[1] as i16], bc)
        }
    }
}

/// Estimate the cost of `cur` predicted from `r0` (and `r1` for a B picture).
/// `hint` supplies starting vectors: the list 0 vectors of another estimate, times
/// a factor per list.
pub fn estimate(
    pool: Option<&Pool>,
    cur: &LowRes,
    r0: &LowRes,
    r1: Option<&LowRes>,
    hint: Option<(&Est, [i32; 2])>,
) -> Est {
    let (mb_w, mb_h) = (cur.mb_w, cur.mb_h);
    let n = mb_w * mb_h;
    let stride = cur.planes[0].stride;
    let cost_s = crate::frame::Shared::new(n, 0u16);
    let mode_s = crate::frame::Shared::new(n, 0u8);
    let mv_s = [crate::frame::Shared::new(n, [0i16; 2]), crate::frame::Shared::new(n, [0i16; 2])];
    par::for_each(pool, mb_h, |my| {
        let mut left = [[0i16; 2]; 2];
        let mut tmp = [0u8; 64];
        for mx in 0..mb_w {
            let i = my * mb_w + mx;
            let (x, y) = ((mx * 8) as i32, (my * 8) as i32);
            let lo = [-LMARGIN - x, -LMARGIN - y];
            let hi = [(mb_w * 8) as i32 + LMARGIN - 8 - x, (mb_h * 8) as i32 + LMARGIN - 8 - y];
            let cp = cur.planes[0].at(x as isize, y as isize) as *const u8;
            let ic = cur.intra[i] as u32;
            let mut best = (ic, 0u8);
            let mut mvs = [[0i16; 2]; 2];
            let mut ptrs = [std::ptr::null::<u8>(); 2];
            let mut bits = [0u32; 2];
            for (l, r) in [Some(r0), r1].into_iter().enumerate() {
                let Some(r) = r else { continue };
                let s = Search { cur: cp, stride, r, x, y, lo, hi, pred: left[l] };
                // SAFETY: the block is inside the picture; the limits keep references
                // inside the padding (`LMARGIN` + 8 + 1 <= `LPAD`).
                let mut cands = [left[l]; 4];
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
                }
                let (mv, c) = unsafe { s.run(&cands, if hint.is_some_and(|h| h.1[0] != 1) { 3 } else { 16 }) };
                mvs[l] = mv;
                ptrs[l] = s.ptr([mv[0] as i32, mv[1] as i32]);
                bits[l] = s.bits([mv[0] as i32, mv[1] as i32]);
                if c < best.0 {
                    best = (c, 1 + l as u8);
                }
            }
            if r1.is_some() {
                // SAFETY: both pointers address valid 8x8 blocks; `tmp` holds 64 samples.
                let c = unsafe {
                    pixel::avg2(tmp.as_mut_ptr(), 8, ptrs[0], stride, ptrs[1], stride, 8, 8);
                    pixel::satd(cp, stride, tmp.as_ptr(), 8, 8, 8)
                } + bits[0]
                    + bits[1];
                if c < best.0 {
                    best = (c, 3);
                }
            }
            left = mvs;
            cost_s.set(i, best.0.min(u16::MAX as u32) as u16);
            mode_s.set(i, best.1);
            mv_s[0].set(i, mvs[0]);
            mv_s[1].set(i, mvs[1]);
        }
    });
    let mb_cost: Vec<u16> = (0..n).map(|i| cost_s.get(i)).collect();
    let mode: Vec<u8> = (0..n).map(|i| mode_s.get(i)).collect();
    Est {
        cost: mb_cost.iter().map(|&c| c as u64).sum(),
        intra_mbs: mode.iter().filter(|&&m| m == 0).count() as u32,
        mb_cost,
        mode,
        mv: [(0..n).map(|i| mv_s[0].get(i)).collect(), (0..n).map(|i| mv_s[1].get(i)).collect()],
    }
}

/// Macroblock tree: add to `out[list]` what the picture described by `est` (with intra
/// costs `intra` and its own incoming amounts `prop_in`) takes from its references.
pub fn propagate(
    est: &Est,
    intra: &[u16],
    prop_in: Option<&[f32]>,
    mut out: [Option<&mut [f32]>; 2],
    mb_w: usize,
    mb_h: usize,
) {
    for my in 0..mb_h {
        for mx in 0..mb_w {
            let i = my * mb_w + mx;
            let mode = est.mode[i];
            if mode == 0 {
                continue;
            }
            let ic = intra[i].max(1) as f32;
            let c = (est.mb_cost[i] as f32).min(ic);
            let amount = (ic + prop_in.map_or(0.0, |p| p[i])) * (ic - c) / ic;
            if amount <= 0.0 {
                continue;
            }
            let amount = if mode == 3 { amount * 0.5 } else { amount };
            for l in 0..2 {
                if mode & (1 << l) == 0 {
                    continue;
                }
                let Some(o) = out[l].as_deref_mut() else { continue };
                let mv = est.mv[l][i];
                let (x, y) = (mx as i32 * 16 + mv[0] as i32, my as i32 * 16 + mv[1] as i32);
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
