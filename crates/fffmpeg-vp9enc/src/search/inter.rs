//! Prediction from other pictures: vectors, references, filters.
use super::*;

/// Vectors are kept to blocks that at least touch the picture.
struct Range {
    rows: (i32, i32),
    cols: (i32, i32),
}

impl Range {
    fn new(g: &Grid, p: Place) -> Range {
        let (w, h) = p.dims();
        let (x, y) = (p.col as i32 * 8, p.row as i32 * 8);
        Range {
            rows: (-(y + h as i32) * 8, (g.rows as i32 * 8 - y) * 8),
            cols: (-(x + w as i32) * 8, (g.cols as i32 * 8 - x) * 8),
        }
    }
    fn has(&self, m: Mv) -> bool {
        let (r, c) = (m.row as i32, m.col as i32);
        r >= self.rows.0 && r <= self.rows.1 && c >= self.cols.0 && c <= self.cols.1
    }
}

/// What it costs to say a pair of references.
struct RefCosts {
    single: u32,
    compound: u32,
    one: [u32; 4],
    /// By which of the variable references.
    two: [u32; 2],
}

impl RefCosts {
    fn new<P>(f: &Shared<P>, near: &Neighbours) -> RefCosts {
        let c = f.costs;
        let p1 = c.single_ref[near.single_ref_p1()][0];
        let p2 = c.single_ref[near.single_ref_p2()][1];
        let mut r = RefCosts {
            single: 0,
            compound: 0,
            one: [0, p1[0] as u32, (p1[1] + p2[0]) as u32, (p1[1] + p2[1]) as u32],
            two: [0; 2],
        };
        if f.modes.reference == ReferenceMode::Select {
            let (fixed, var) = f.h.compound_refs();
            let m = c.comp_mode[near.comp_mode(fixed)];
            (r.single, r.compound) = (m[0] as u32, m[1] as u32);
            r.two = c.comp_ref[near.comp_ref(fixed, var, f.h.sign_bias[fixed as usize])].map(|v| v as u32);
        }
        r
    }
}

impl<P: Pixel> Searcher<P> {
    /// Tries the predictions from other pictures; the best is left in `best` (without
    /// reconstruction). The cost of the coarse measure.
    pub(super) unsafe fn inter(&mut self, f: &Shared<P>, cols: (usize, usize), near: &Neighbours, p: Place) -> u64 {
        let (w, h) = p.dims();
        let search =
            MvSearch { grid: f.grid, prev: f.prev, sign_bias: f.h.sign_bias, high_precision: f.h.high_precision, cols };
        let at = At { row: p.row, col: p.col, size: p.size };
        let refs = RefCosts::new(f, near);
        let range = Range::new(f.grid, p);
        let ls = f.lambda_sad[self.class];
        let base = f.costs.skip[near.skip()][0] as u32 + f.costs.is_inter[near.is_inter()][1] as u32;
        let src = &f.src.planes[0];
        // SAFETY: inside the picture.
        let s = src.at(p.col * 8, p.row * 8);
        let mut known = [Known::default(); 4];
        let mut list = std::mem::take(&mut self.list);
        list.clear();
        // what the block around this one found
        let whole = self.ref_cost[p.depth];
        let limit = |percent: u64| {
            let least = whole[1..].iter().copied().filter(|c| *c > 0).min().unwrap_or(0);
            least + least * percent / 100
        };
        let (limit_new, limit_any) = (limit(f.effort.drop[0]), limit(f.effort.drop[1]));
        let mut costs = [u64::MAX; 4];
        // SAFETY: by the caller, all of it.
        unsafe {
            for r in 1..4i8 {
                let Some(pic) = f.refs[r as usize] else { continue };
                if whole[r as usize] > limit_any {
                    continue;
                }
                let (found, ctx) = search.candidates(at, r, None);
                let best = search.best(at, found);
                let k = &mut known[r as usize];
                (k.near, k.ctx) = (best, ctx);
                let modes = &f.costs.inter_mode[ctx];
                let start = list.len();
                let mut add = |s: &mut Self, mode: u8, mv: Mv, bits: u32, cost: Option<u64>| {
                    if list[start..].iter().any(|c| c.mvs[0] == mv) {
                        return;
                    }
                    let rate =
                        base + refs.single + refs.one[r as usize] + modes[(mode - NEARESTMV) as usize] as u32 + bits;
                    let mut c = Candidate {
                        mode,
                        refs: [r, 0],
                        mvs: [mv, Mv::ZERO],
                        filter: 0,
                        ctx: ctx as u8,
                        best: [best[0], Mv::ZERO],
                        rate,
                        cost: 0,
                    };
                    c.cost = match cost {
                        Some(v) => v + ls * (rate - bits) as u64,
                        None => s.coarse(f, &c, p, &range),
                    };
                    list.push(c);
                };
                add(self, NEARESTMV, best[0], 0, None);
                add(self, ZEROMV, Mv::ZERO, 0, None);
                add(self, NEARMV, best[1], 0, None);
                if whole[r as usize] > limit_new {
                    known[r as usize].new = Some(best[0]);
                    costs[r as usize] = list[start..].iter().map(|c| c.cost).min().unwrap_or(0);
                    continue;
                }
                // what others found
                let seeds = [best[0], best[1], Mv::ZERO, self.around[p.depth][r as usize]];
                let (mv, cost) = self.motion(f, pic, p, &range, &seeds, best[0], ls);
                self.around[p.depth][r as usize] = mv;
                known[r as usize].new = Some(mv);
                let bits = mv_bits(f, mv, best[0]);
                add(self, NEWMV, mv, bits, Some(cost));
                costs[r as usize] = list[start..].iter().map(|c| c.cost).min().unwrap_or(0);
            }
            self.ref_cost[p.depth + 1] = costs;
            // (where a prediction is as good as free there is nothing to gain from two)
            let least = list.iter().map(|c| c.cost).min().unwrap_or(0);
            let still = list.iter().any(|c| c.cost < ls * (c.rate + f.effort.still) as u64);
            if f.modes.reference == ReferenceMode::Select && !still {
                let (fixed, var) = f.h.compound_refs();
                let bias = f.h.sign_bias[fixed as usize] as usize;
                for (v, r) in var.into_iter().enumerate() {
                    if known[r as usize].new.is_none() || known[fixed as usize].new.is_none() {
                        continue;
                    }
                    // one that is far worse spoils the average
                    if costs[r as usize].max(costs[fixed as usize]) / 100 > least / 10000 * f.effort.both {
                        continue;
                    }
                    let mut pair = [r, r];
                    pair[bias] = fixed;
                    let k = pair.map(|r| known[r as usize]);
                    // (the context is that of the first)
                    let ctx = k[0].ctx;
                    let modes = &f.costs.inter_mode[ctx];
                    let start = list.len();
                    for mode in [NEARESTMV, NEARMV, ZEROMV, NEWMV] {
                        let mvs = match mode {
                            NEARESTMV => k.map(|k| k.near[0]),
                            NEARMV => k.map(|k| k.near[1]),
                            ZEROMV => [Mv::ZERO; 2],
                            _ => k.map(|k| k.new.unwrap_or_default()),
                        };
                        if list[start..].iter().any(|c| c.mvs == mvs) {
                            continue;
                        }
                        let bits = if mode == NEWMV {
                            mv_bits(f, mvs[0], k[0].near[0]) + mv_bits(f, mvs[1], k[1].near[0])
                        } else {
                            0
                        };
                        let rate =
                            base + refs.compound + refs.two[v] + modes[(mode - NEARESTMV) as usize] as u32 + bits;
                        let mut c = Candidate {
                            mode,
                            refs: pair,
                            mvs,
                            filter: 0,
                            ctx: ctx as u8,
                            best: k.map(|k| k.near[0]),
                            rate,
                            cost: 0,
                        };
                        c.cost = self.coarse(f, &c, p, &range);
                        list.push(c);
                    }
                }
            }
            list.sort_unstable_by_key(|c| c.cost);
            let coarse = list.first().map_or(u64::MAX, |c| c.cost);
            // the best of them with every filter, then coded
            let filters = &f.costs.filter[near.filter()];
            let mut chosen = 0;
            for (i, c) in list.iter().take(f.effort.finalists).enumerate() {
                if i > 0 && c.cost > coarse + coarse / 100 * f.effort.close {
                    break;
                }
                let mut c = *c;
                let part = |m: &Mv| (m.row | m.col) & 15 != 0;
                if f.h.filter < 4 {
                    c.filter = f.h.filter;
                    compose(f, &c, p, 0, self.trial.samples.0[0].as_mut_ptr(), Y);
                } else {
                    if !c.mvs.iter().any(part) {
                        // the cheapest
                        c.filter = (0..3).min_by_key(|v| filters[*v as usize]).unwrap();
                        compose(f, &c, p, 0, self.trial.samples.0[0].as_mut_ptr(), Y);
                    } else if i > 0 {
                        c.filter = chosen;
                        compose(f, &c, p, 0, self.trial.samples.0[0].as_mut_ptr(), Y);
                    } else {
                        let mut least = u64::MAX;
                        for v in 0..3u8 {
                            let o = Candidate { filter: v, ..c };
                            compose(f, &o, p, 0, self.pred.as_mut_ptr(), Y);
                            let d = satd_about(s, src.stride, self.pred.as_ptr(), Y, w, h) as u64;
                            let cost = d * 16384 + ls * filters[v as usize] as u64;
                            if cost < least {
                                least = cost;
                                chosen = v;
                                std::mem::swap(&mut self.pred, &mut self.trial.samples.0[0]);
                            }
                        }
                        c.filter = chosen;
                    }
                    c.rate += filters[c.filter as usize] as u32;
                }
                self.fine(f, near, &c, p);
            }
            self.list = list;
            coarse
        }
    }

    /// Transformed difference and bits of a prediction of the luma, with a simple filter.
    unsafe fn coarse(&mut self, f: &Shared<P>, c: &Candidate, p: Place, range: &Range) -> u64 {
        let (w, h) = p.dims();
        let src = &f.src.planes[0];
        // SAFETY: by the caller; vectors in range lead into the border.
        unsafe {
            let s = src.at(p.col * 8, p.row * 8);
            let two = c.refs[1] > 0;
            let max = (1 << f.h.format.bit_depth) - 1;
            let mut from = (self.pred.as_ptr(), Y);
            if range.has(c.mvs[0]) && (!two || range.has(c.mvs[1])) {
                for list in 0..1 + two as usize {
                    let rec = &f.refs[c.refs[list] as usize].unwrap().planes[0];
                    let m = c.mvs[list];
                    let at = rec.at(p.col * 8, p.row * 8) as *const P;
                    let at = at.offset((m.row as isize >> 3) * rec.stride as isize + (m.col as isize >> 3));
                    let (fx, fy) = (m.col as usize & 7, m.row as usize & 7);
                    if !two && fx | fy == 0 {
                        from = (at, rec.stride);
                    } else if list == 0 {
                        between(at, rec.stride, self.pred.as_mut_ptr(), w, h, fx, fy, max);
                    } else {
                        let other = self.trial.samples.0[0].as_mut_ptr();
                        between(at, rec.stride, other, w, h, fx, fy, max);
                        average(self.pred.as_mut_ptr(), other, w, h);
                    }
                }
            } else {
                compose(f, c, p, 0, self.pred.as_mut_ptr(), Y);
            }
            satd_about(s, src.stride, from.0, from.1, w, h) as u64 * 16384 + f.lambda_sad[self.class] * c.rate as u64
        }
    }

    /// Codes a prediction, whose luma is in the trial, and keeps it if it is the best.
    unsafe fn fine(&mut self, f: &Shared<P>, near: &Neighbours, c: &Candidate, p: Place) {
        let lambda = f.lambda[self.class];
        let skip = f.costs.skip[near.skip()];
        let fmt = f.h.format;
        let max = if f.modes.tx_mode == 0 { 0 } else { MAX_TX[p.size as usize].min(f.modes.tx_mode) };
        let uv_max = MAX_TX[SS_SIZE_LOOKUP[p.size as usize][fmt.sub_x as usize][fmt.sub_y as usize] as usize];
        let mut b =
            Block { size: p.size, refs: c.refs, mode: c.mode, filter: c.filter, mvs: [c.mvs; 4], ..Block::default() };
        // SAFETY: by the caller, all of it.
        unsafe {
            let (w, h) = p.dims();
            let src = &f.src.planes[0];
            let s = src.at(p.col * 8, p.row * 8);
            residual(s, src.stride, self.trial.samples.0[0].as_ptr(), Y, w, h, &mut self.residual[..]);
            // luma with several transform sizes
            let mut least = (u64::MAX, 0u8, 0u32, 0u64, 0u64);
            let mut kept: (Contexts, Vec<u16>, Vec<i32>) =
                (self.ctx, std::mem::take(&mut self.luma.counts), std::mem::take(&mut self.luma.levels));
            for tx in (max.saturating_sub(f.effort.tx_depth[1])..=max).rev() {
                b.tx = tx;
                self.trial.ctx = self.ctx;
                self.trial.counts.clear();
                self.trial.levels.clear();
                let e = Extent::of(f.h, &b, 0, p.row, p.col);
                let (rate, dist, zero) = self.plane_again(f, &b, 0, &e);
                let t = if f.modes.tx_mode == 4 && max > 0 {
                    f.costs.tx[max as usize][near.tx(max)][tx as usize] as u32
                } else {
                    0
                };
                let cost = lambda.rate(rate + t) + dist;
                if cost >= least.0 {
                    break;
                }
                least = (cost, tx, rate + t, dist, zero);
                kept.0 = self.trial.ctx;
                std::mem::swap(&mut kept.1, &mut self.trial.counts);
                std::mem::swap(&mut kept.2, &mut self.trial.levels);
                if self.work_was_empty(&kept.1) {
                    break;
                }
            }
            self.trial.ctx = kept.0;
            std::mem::swap(&mut kept.1, &mut self.trial.counts);
            std::mem::swap(&mut kept.2, &mut self.trial.levels);
            (self.luma.counts, self.luma.levels) = (kept.1, kept.2);
            let (_, tx, mut rate, mut dist, mut zero) = least;
            b.tx = tx;
            b.uv_tx = tx.min(uv_max);
            // (the rate has the flag for a residual already)
            let mode = c.rate;
            if lambda.rate(rate + mode).saturating_add(dist) > self.best.cost
                && lambda.rate(mode) + zero > self.best.cost
            {
                return;
            }
            for plane in 1..3 {
                let to = self.trial.samples.0[plane].as_mut_ptr();
                compose(f, c, p, plane, to, STRIDE[plane]);
                let (r, d, z) = self.plane(f, &b, plane, p);
                rate += r;
                dist += d;
                zero += z;
            }
            let coded = lambda.rate(rate + mode) + dist;
            let without = lambda.rate(mode - skip[0] as u32 + skip[1] as u32) + zero;
            let empty = self.trial.counts.iter().all(|c| *c == 0);
            let mut cost = coded;
            if (without <= coded || empty) && !f.h.lossless() || empty {
                cost = without;
                b.skip = true;
                b.tx = max;
                b.uv_tx = max.min(uv_max);
                self.trial.counts.clear();
                self.trial.levels.clear();
                self.trial.ctx = self.ctx;
                for plane in 0..3 {
                    let e = Extent::of(f.h, &b, plane, p.row, p.col);
                    self.trial.ctx.above[plane][e.x4 & 15 >> (plane > 0) as u8..][..e.w4].fill(0);
                    self.trial.ctx.left[plane][e.y4 & 15 >> e.sub_y..][..e.h4].fill(0);
                }
            }
            if cost < self.best.cost {
                self.trial.cost = cost;
                self.trial.leaf = Leaf { mode_ctx: c.ctx, best: c.best, ..leaf(p, &b) };
                std::mem::swap(&mut self.best, &mut self.trial);
            }
        }
    }

    fn work_was_empty(&self, counts: &[u16]) -> bool {
        counts.iter().all(|c| *c == 0)
    }

    /// Finds the vector to a block of a picture that costs least, starting from several places.
    unsafe fn motion(
        &mut self,
        f: &Shared<P>,
        pic: &Pic<P>,
        p: Place,
        range: &Range,
        seeds: &[Mv],
        best: Mv,
        ls: u64,
    ) -> (Mv, u64) {
        let (w, h) = p.dims();
        let (src, rec) = (&f.src.planes[0], &pic.planes[0]);
        let (px, py) = (p.col * 8, p.row * 8);
        let hp = f.h.high_precision && best.small() && f.effort.eighths;
        let depth = p.depth;
        let max = (1 << f.h.format.bit_depth) - 1;
        // SAFETY: by the caller, and vectors are kept in range, which the border covers.
        unsafe {
            let s = src.at(px, py);
            let to = rec.at(px, py) as *const P;
            // whole samples; of large blocks every other row
            let every = 1 + (h >= 32) as usize;
            let full = |m: Mv| -> u64 {
                let at = to.offset((m.row as isize >> 3) * rec.stride as isize + (m.col as isize >> 3));
                let d = sad(s, src.stride * every, at, rec.stride * every, w, h / every) * every as u32;
                d as u64 * 16384 + ls * mv_bits(f, m, best) as u64
            };
            let whole = |m: Mv| Mv { row: (m.row + 4) >> 3 << 3, col: (m.col + 4) >> 3 << 3 };
            let mut now = Mv::ZERO;
            let mut from = Mv::ZERO;
            let mut cost = full(now);
            let mut tried = [Mv::ZERO; 8];
            for (i, seed) in seeds.iter().enumerate() {
                let m = whole(*seed);
                if tried[..i].contains(&m) || !range.has(m) {
                    continue;
                }
                tried[i] = m;
                let c = full(m);
                if c < cost {
                    (now, cost, from) = (m, c, *seed);
                }
            }
            // a pattern that shrinks when it finds nothing better; within a block that was searched
            // already the next samples do
            let error = cost / 16384;
            let mut step = match depth {
                0 => 16,
                _ if error > (w * h * 6) as u64 => 8,
                _ if error > (w * h * 2) as u64 => 2,
                _ => 1,
            };
            let start = now;
            while step > 0 {
                for _ in 0..12 {
                    let at = now;
                    for (r, c) in [(-1, 0), (0, -1), (0, 1), (1, 0)] {
                        let m = Mv { row: at.row + r * step * 8, col: at.col + c * step * 8 };
                        if !range.has(m) {
                            continue;
                        }
                        let c = full(m);
                        if c < cost {
                            (now, cost) = (m, c);
                        }
                    }
                    if now == at {
                        break;
                    }
                }
                if step > 1 {
                    // the corners once
                    let at = now;
                    for (r, c) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                        let m = Mv { row: at.row + r * step * 8, col: at.col + c * step * 8 };
                        if range.has(m) {
                            let c = full(m);
                            if c < cost {
                                (now, cost) = (m, c);
                            }
                        }
                    }
                }
                step >>= 1;
            }
            // parts of samples, by the transformed difference
            let buffer = self.pred.as_mut_ptr();
            let part = |m: Mv| -> u64 {
                let at = to.offset((m.row as isize >> 3) * rec.stride as isize + (m.col as isize >> 3));
                let (fx, fy) = (m.col as usize & 7, m.row as usize & 7);
                let d = if fx | fy == 0 {
                    satd_about(s, src.stride, at, rec.stride, w, h)
                } else {
                    between(at, rec.stride, buffer, w, h, fx, fy, max);
                    satd_about(s, src.stride, buffer, Y, w, h)
                };
                d as u64 * 16384 + ls * mv_bits(f, m, best) as u64
            };
            cost = part(now);
            // nothing to gain that is worth the bits of another vector
            if cost < ls * (mv_bits(f, now, best) + f.effort.still) as u64 {
                return (now, cost);
            }
            let mut steps: &[i16] = &[4, 2, 1];
            // the seed had a part already: go on from there
            if now == start && from != now && range.has(from) {
                let m = if hp { from } else { Mv { row: from.row & !1, col: from.col & !1 } };
                let c = part(m);
                if c < cost {
                    (now, cost) = (m, c);
                    steps = &[2, 1];
                }
            }
            for step in steps {
                if *step == 1 && !hp {
                    break;
                }
                let from = now;
                let mut side = [0u64; 4];
                for (i, (r, c)) in [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().enumerate() {
                    let m = Mv { row: from.row + r * step, col: from.col + c * step };
                    side[i] = if range.has(m) { part(m) } else { u64::MAX };
                    if side[i] < cost {
                        (now, cost) = (m, side[i]);
                    }
                }
                // and the corner between the better sides
                let r = if side[0] < side[1] { -1 } else { 1 };
                let c = if side[2] < side[3] { -1 } else { 1 };
                let m = Mv { row: from.row + r * step, col: from.col + c * step };
                if range.has(m) {
                    let v = part(m);
                    if v < cost {
                        (now, cost) = (m, v);
                    }
                }
            }
            (now, cost)
        }
    }
}

/// Of a new vector.
#[inline]
fn mv_bits<P>(f: &Shared<P>, mv: Mv, best: Mv) -> u32 {
    let hp = f.h.high_precision && best.small();
    f.costs.mv.of(mv.row as i32 - best.row as i32, mv.col as i32 - best.col as i32, hp)
}

/// Predicts a plane of a block.
///
/// # Safety
/// `to` has room for the block, with rows a stride apart.
unsafe fn compose<P: Pixel>(f: &Shared<P>, c: &Candidate, p: Place, plane: usize, to: *mut P, stride: usize) {
    let shift = (plane > 0) as u8;
    let (w, h) = p.dims();
    let (w, h) = (w >> shift, h >> shift);
    let (px, py) = ((p.col * 8 >> shift) as i32, (p.row * 8 >> shift) as i32);
    let b = Block { size: p.size, ..Block::default() };
    let max = (1 << f.h.format.bit_depth) - 1;
    for list in 0..1 + (c.refs[1] > 0) as usize {
        let t = &f.refs[c.refs[list] as usize].unwrap().planes[plane];
        let mv = (c.mvs[list].row as i32, c.mvs[list].col as i32);
        let (my, mx) = clamp_mv(f.h, &b, mv, (shift, shift), p.row, p.col);
        let (x, y) = (px * 16 + mx, py * 16 + my);
        let (ix, iy) = (x >> 4, y >> 4);
        let edge = t.border as i32;
        // SAFETY: by the caller; the border has what the filters reach.
        unsafe {
            if ix - 3 >= -edge
                && iy - 3 >= -edge
                && ix + w as i32 + 4 <= t.full.0 as i32 + edge
                && iy + h as i32 + 4 <= t.full.1 as i32 + edge
            {
                let k = &SUBPEL_FILTERS[c.filter as usize & 3];
                let from = t.ptr().offset(iy as isize * t.stride as isize + ix as isize);
                let (fx, fy) = (&k[x as usize & 15], &k[y as usize & 15]);
                convolve(from, t.stride, to, stride, w, h, fx, fy, list > 0, max);
            } else {
                let s = Source {
                    data: t.ptr(),
                    stride: t.stride,
                    last: (t.width as i32 - 1, t.height as i32 - 1),
                    watch: None,
                };
                predict(&s, (x, y), (w, h), c.filter, to, stride, list > 0, max);
            }
        }
    }
}
