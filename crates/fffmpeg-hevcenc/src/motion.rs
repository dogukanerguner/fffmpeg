//! The search for motion.
use crate::cabac::*;
use crate::code::{Motion, Mv, Pu, NO_MERGE};
use crate::copies::NONE;
use crate::dsp::{self, Px};
use crate::frame::DOWN;
use crate::mvpred::Pb;
use crate::pic::REACH;
use crate::search::{between, rough_satd, Searcher, STRIDE};
use crate::syntax::mvd_bins;

/// What the search keeps.
pub struct Scratch<P> {
    /// Predictions of 14 bits.
    pub blocks: Box<[dsp::Block; 2]>,
    /// Vectors that were found for whole units, by depth, list and reference.
    found: [[[Mv; 16]; 2]; 4],
    /// The best reference of whole units, by depth and list.
    taken: [[u8; 2]; 4],
    /// A block of luma, and what the second of two predictions should be.
    block: Box<[P]>,
    /// The list whole units are predicted from, if it is one.
    only: [Option<usize>; 4],
    target: Box<[P]>,
}

impl<P: Px> Scratch<P> {
    pub fn new() -> Scratch<P> {
        let some = || vec![P::default(); STRIDE * STRIDE + 64].into();
        Scratch {
            blocks: Box::new([dsp::NO_BLOCK; 2]),
            found: Default::default(),
            taken: [[0; 2]; 4],
            only: [None; 4],
            block: some(),
            target: some(),
        }
    }

    pub fn restart(&mut self) {
        self.found = Default::default();
    }
}

impl<P: Px> Default for Scratch<P> {
    fn default() -> Self {
        Self::new()
    }
}

/// A vector with what it costs, and the prediction it is sent with.
#[derive(Clone, Copy, Debug)]
struct Found {
    mv: Mv,
    which: usize,
    /// Of the vector alone.
    bits: f64,
    cost: f64,
    idx: usize,
}

/// Bits of a vector with the better of two predictions.
#[inline(always)]
fn vector_bits(mv: Mv, predicted: &[Mv; 2]) -> (f64, usize) {
    let of = |p: Mv| mvd_bins(mv.x as i32 - p.x as i32) + mvd_bins(mv.y as i32 - p.y as i32);
    let (a, b) = (of(predicted[0]), of(predicted[1]));
    if b < a {
        (b as f64 + 1.0, 1)
    } else {
        (a as f64 + 1.0, 0)
    }
}

impl<P: Px> Searcher<'_, P> {
    /// The best motion for a block, without merging, and its rough cost.
    pub(crate) fn find_motion(&mut self, pb: &Pb, depth: usize, merge: &[Motion; 5]) -> (Pu, f64) {
        let s = self.shot;
        let k = Counter::new(&self.ctx);
        let price = |ctx: usize, v: bool| k.cost(ctx, v) as f64 / BIT as f64;
        let small = pb.w + pb.h == 12;
        let near = s.lists.around(&s.info.motion, pb);
        // what it costs to say which lists, and which reference
        let lists = |l: usize| match (s.lists.b, l, small) {
            (false, ..) => 0.0,
            (_, 2, _) => price(INTER_PRED_IDC + depth, true),
            (_, l, true) => price(INTER_PRED_IDC + 4, l == 1),
            (_, l, false) => price(INTER_PRED_IDC + depth, false) + price(INTER_PRED_IDC + 4, l == 1),
        };
        let reference = |l: usize, r: usize| {
            let last = s.lists.count[l] - 1;
            (0..(r + 1).min(last)).map(|i| if i < 2 { price(REF_IDX + i, r > i) } else { 1.0 }).sum::<f64>()
        };
        let mut best: [Option<Found>; 2] = [None; 2];
        let mut predicted = [[[Mv::default(); 2]; 16]; 2];
        let whole = pb.w == pb.cs && pb.h == pb.cs;
        // (and where one list is enough for that, the other is left out)
        let only = if self.effort.same_lists { self.motion.only[depth] } else { None };
        // vectors in whole samples first
        let mut rough = [[None; 16]; 2];
        for l in 0..1 + s.lists.b as usize {
            for r in 0..s.lists.count[l] {
                // (parts take the references of the whole)
                if !whole
                    && (self.effort.same_refs && self.motion.taken[depth][l] as usize != r
                        || only.is_some_and(|o| o != l))
                {
                    continue;
                }
                predicted[l][r] = s.lists.predict(&near, pb, l, r);
                let p = &predicted[l][r];
                // the same picture in the other list
                let twin = (0..s.lists.count[0]).find(|i| l == 1 && s.lists.refs[0][*i] == s.lists.refs[1][r]);
                if let Some(f) = twin.and_then(|i| rough[0][i]) {
                    let f: Found = f;
                    let (bits, which) = vector_bits(f.mv, p);
                    let more = bits + reference(l, r) - f.bits + lists(l) - lists(0);
                    rough[l][r] = Some(Found { bits: bits + reference(l, r), which, idx: r, cost: f.cost + more, ..f });
                    continue;
                }
                let mut starts = [Mv::default(); 12];
                let mut n = 1;
                let mut add = |mv: Mv| {
                    if n < starts.len() && !starts[..n].contains(&mv) {
                        starts[n] = mv;
                        n += 1;
                    }
                };
                add(p[0]);
                add(p[1]);
                add(self.motion.found[depth][l][r]);
                if depth > 0 {
                    add(self.motion.found[depth - 1][l][r]);
                }
                for m in merge.iter().take(s.t.max_merge) {
                    if m.refs[l] as usize == r {
                        add(m.mv[l]);
                    }
                }
                let hints = s.refs[l][r].vectors;
                let at = (pb.y + pb.h / 2) as usize / 16 * s.t.width.div_ceil(16) + (pb.x + pb.w / 2) as usize / 16;
                if let Some(v) = s.refs[l][r].copies.get(at).filter(|v| **v != NONE) {
                    add(Mv { x: v[0], y: v[1] });
                }
                if !hints.is_empty() {
                    if let Some(v) = hints.get(at) {
                        add(Mv { x: v[0], y: v[1] });
                    }
                }
                let mut f = self.uni(pb, l, r, p, &starts[..n], whole && depth <= self.effort.around);
                f.bits += reference(l, r);
                f.cost += reference(l, r) + lists(l);
                rough[l][r] = Some(f);
            }
        }
        // then finer ones, for what may be the best
        let mut fine: [[Option<Found>; 16]; 2] = [[None; 16]; 2];
        for l in 0..1 + s.lists.b as usize {
            let least = rough[l].iter().flatten().map(|f| f.cost).fold(f64::MAX, f64::min);
            for r in 0..s.lists.count[l] {
                let Some(mut f) = rough[l][r] else { continue };
                if f.cost > least * self.effort.finer_refs {
                    continue;
                }
                let p = predicted[l][r];
                let other = f.bits - vector_bits(f.mv, &p).0;
                let twin = (0..s.lists.count[0]).find(|i| l == 1 && s.lists.refs[0][*i] == s.lists.refs[1][r]);
                if let Some(t) = twin.and_then(|i| fine[0][i]) {
                    let (bits, which) = vector_bits(t.mv, &p);
                    (f.mv, f.which, f.bits) = (t.mv, which, bits + other);
                    f.cost = t.cost - t.bits - lists(0) + f.bits + lists(l);
                } else {
                    let (mv, cost) = self.refine(pb, l, r, f.mv, &p, None);
                    let (bits, which) = vector_bits(mv, &p);
                    f = Found { mv, which, bits: bits + other, cost: cost + other + lists(l), idx: r };
                }
                fine[l][r] = Some(f);
                if best[l].is_none_or(|b| f.cost < b.cost) {
                    best[l] = Some(f);
                }
            }
            if whole {
                for r in 0..s.lists.count[l] {
                    if let Some(f) = fine[l][r].or(rough[l][r]) {
                        self.motion.found[depth][l][r] = f.mv;
                    }
                }
                self.motion.taken[depth][l] = best[l].map_or(0, |b| b.idx as u8);
            }
        }
        let flag = price(MERGE_FLAG, false);
        let pu_of = |f: [Option<Found>; 2]| {
            let mut pu = Pu { merge: NO_MERGE, ..Pu::NONE };
            for (l, f) in f.iter().enumerate() {
                if let Some(f) = f {
                    let p = predicted[l][f.idx][f.which];
                    (pu.motion.mv[l], pu.motion.refs[l], pu.mvp[l]) = (f.mv, f.idx as i8, f.which as u8);
                    pu.mvd[l] = Mv { x: f.mv.x.wrapping_sub(p.x), y: f.mv.y.wrapping_sub(p.y) };
                }
            }
            pu
        };
        let one = match best {
            [Some(a), Some(b)] if b.cost < a.cost => ([None, Some(b)], b.cost),
            [Some(a), _] => ([Some(a), None], a.cost),
            [_, Some(b)] => ([None, Some(b)], b.cost),
            _ => unreachable!("a list has a reference"),
        };
        let mut winner = (pu_of(one.0), one.1);
        let near = |a: &Found, b: &Found| a.cost.max(b.cost) < a.cost.min(b.cost) * self.effort.pair_near;
        if let ([Some(a), Some(b)], false) =
            (best, small || !best[1].is_some_and(|b| best[0].is_some_and(|a| near(&a, &b))))
        {
            let (pair, cost) = self.bi(pb, [a, b], &predicted, lists(2), winner.1 * self.effort.both_near);
            if cost < winner.1 {
                winner = (pu_of(pair.map(Some)), cost);
            }
        }
        if whole {
            self.motion.only[depth] = match winner.0.motion.refs {
                [a, b] if a >= 0 && b >= 0 => None,
                [a, _] if a >= 0 => Some(0),
                _ => Some(1),
            };
        }
        (winner.0, winner.1 + flag)
    }

    /// Searches one reference in whole samples.
    fn uni(&mut self, pb: &Pb, l: usize, r: usize, predicted: &[Mv; 2], starts: &[Mv], around: bool) -> Found {
        let s = self.shot;
        let plane = &s.refs[l][r].planes.planes[0];
        let src = &s.src.planes[0];
        let org = src.at(pb.x as usize, pb.y as usize) as *const P;
        let (w, h) = (pb.w as usize, pb.h as usize);
        // whole vectors that stay near the picture
        let low = (-REACH - pb.x + 1, -REACH - pb.y + 1);
        let high =
            (s.t.width as i32 + REACH - pb.x - pb.w - 1, (s.t.height as i32 + REACH - pb.y - pb.h - 1).min(DOWN));
        // (every other row says enough of large blocks)
        let sparse = (h >= self.effort.sparse) as usize;
        let per = self.q.absolute * (1 << sparse) as f64;
        let price = |x: i32, y: i32| vector_bits(Mv::new(x * 4, y * 4), predicted).0;
        let inside = |x: i32, y: i32| x >= low.0 && y >= low.1 && x <= high.0 && y <= high.1;
        // (only what can win is looked at with the price of its vector)
        let four = |at: [(i32, i32); 4], best: &mut (f64, i32, i32)| {
            let at = at.map(|(x, y)| if inside(x, y) { (x, y) } else { (best.1, best.2) });
            let p = at.map(|(x, y)| plane.beyond(pb.x + x, pb.y + y));
            // SAFETY: blocks inside the picture and its border.
            let sad = unsafe { dsp::sad_x4(org, src.stride << sparse, p, plane.stride << sparse, w, h >> sparse) };
            let mut better = false;
            for ((x, y), sad) in at.into_iter().zip(sad) {
                let cost = sad as f64 * per;
                if cost < best.0 {
                    let cost = cost + price(x, y);
                    if cost < best.0 {
                        *best = (cost, x, y);
                        better = true;
                    }
                }
            }
            better
        };
        let mut best = (f64::MAX, 0, 0);
        let whole = |m: &Mv| ((m.x as i32 + 2 >> 2).clamp(low.0, high.0), (m.y as i32 + 2 >> 2).clamp(low.1, high.1));
        let mut places = [(0, 0); 12];
        let mut n = 0;
        for m in starts {
            let at = whole(m);
            if !places[..n].contains(&at) {
                places[n] = at;
                n += 1;
            }
        }
        for c in places[..n].chunks(4) {
            four(std::array::from_fn(|i| c[i.min(c.len() - 1)]), &mut best);
        }
        // a look around, for what moves otherwise than its neighbours
        if around && best.0 > (w * h >> sparse) as f64 * per * 1.5 {
            for d in [4, 8, 16, 32] {
                if d > self.effort.range {
                    break;
                }
                let (x, y) = (best.1, best.2);
                four([(x - d, y), (x + d, y), (x, y - d), (x, y + d)], &mut best);
                let d = d * 3 / 4;
                let (x, y) = (best.1, best.2);
                four([(x - d, y - d), (x + d, y - d), (x - d, y + d), (x + d, y + d)], &mut best);
            }
        }
        // (where nothing is better a sample or two away, the search ends)
        if self.effort.brief {
            let (x, y) = (best.1, best.2);
            let a = four([(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)], &mut best);
            if !a && !four([(x - 2, y), (x + 2, y), (x, y - 2), (x, y + 2)], &mut best) {
                let mv = Mv::new(best.1 * 4, best.2 * 4);
                let (bits, which) = vector_bits(mv, predicted);
                return Found { mv, which, bits, cost: best.0, idx: r };
            }
        }
        // hexagons, then the eight neighbours
        const CORNERS: [(i32, i32); 6] = [(-2, 0), (-1, -2), (1, -2), (2, 0), (1, 2), (-1, 2)];
        let mut from = None;
        for _ in 0..self.effort.range / 2 {
            let (x, y) = (best.1, best.2);
            let corner = |i: usize| (x + CORNERS[i % 6].0, y + CORNERS[i % 6].1);
            match from {
                // (the order matters among equals)
                None => {
                    four([corner(0), corner(3), corner(1), corner(2)], &mut best);
                    four([corner(5), corner(4), (x, y), (x, y)], &mut best);
                }
                // the three ahead; those behind have been looked at from the last place
                Some(i) => {
                    let mut ahead = [i + 5, i, i + 1].map(|i| i % 6);
                    ahead.sort_unstable_by_key(|i| [0, 2, 3, 1, 5, 4][*i]);
                    let [a, b, c] = ahead.map(corner);
                    four([a, b, c, (x, y)], &mut best);
                }
            }
            let gone = (best.1 - x, best.2 - y);
            from = CORNERS.iter().position(|c| *c == gone);
            if from.is_none() {
                break;
            }
        }
        let (x, y) = (best.1, best.2);
        four([(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)], &mut best);
        four([(x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1), (x + 1, y + 1)], &mut best);
        let mv = Mv::new(best.1 * 4, best.2 * 4);
        let (bits, which) = vector_bits(mv, predicted);
        Found { mv, which, bits, cost: best.0, idx: r }
    }

    /// Looks around a vector in halves, then in quarters. `target`: what to look for in place of the
    /// source, at half the price of errors.
    fn refine(&mut self, pb: &Pb, l: usize, r: usize, from: Mv, predicted: &[Mv; 2], target: Option<()>) -> (Mv, f64) {
        let s = self.shot;
        let (w, h) = (pb.w as usize, pb.h as usize);
        let source = &s.refs[l][r];
        let src = &s.src.planes[0];
        let (org, stride, per) = match target {
            None => (src.at(pb.x as usize, pb.y as usize) as *const P, src.stride, self.q.absolute),
            Some(()) => (self.motion.target.as_ptr(), STRIDE, self.q.absolute * 0.5),
        };
        let to = self.motion.block.as_mut_ptr();
        let low = ((-REACH - pb.x) * 4, (-REACH - pb.y) * 4);
        let high =
            ((s.t.width as i32 + REACH - pb.x - pb.w) * 4, (s.t.height as i32 + REACH - pb.y - pb.h).min(DOWN) * 4);
        let cost = |x: i32, y: i32, exact: bool| {
            if x < low.0 || y < low.1 || x > high.0 || y > high.1 {
                return f64::MAX;
            }
            // SAFETY: blocks inside the picture and its border, and buffers for the largest.
            let satd = unsafe {
                let (p, from) = if exact && (x | y) & 1 != 0 {
                    let plane = &source.planes.planes[0];
                    let p = plane.beyond(pb.x + (x >> 2), pb.y + (y >> 2));
                    let part = ((x & 3) as usize, (y & 3) as usize);
                    dsp::mc(p, plane.stride, part, false, w, h, s.t.depth, to, STRIDE);
                    (to as *const P, STRIDE)
                } else {
                    between(source, pb.x * 4 + x, pb.y * 4 + y, w, h, to)
                };
                rough_satd(org, stride, p, from, w, h, self.effort.stripes)
            };
            satd as f64 * per + vector_bits(Mv::new(x, y), predicted).0
        };
        let (mut x, mut y) = (from.x as i32, from.y as i32);
        let exact = self.effort.exact;
        let mut steps = &[2, 1][..];
        if h >= self.effort.plain_halves && (x | y) & 3 == 0 {
            // (the planes of halves are there: no block has to be made)
            let plane = source.planes.planes[0].stride;
            let place = |dx: i32, dy: i32| {
                let (x, y) = (x + dx, y + dy);
                if x < low.0 || y < low.1 || x > high.0 || y > high.1 {
                    return (0, 0);
                }
                (dx, dy)
            };
            let mut least = (f64::MAX, 0, 0);
            for at in [[(0, 0), (-2, 0), (2, 0), (0, -2)], [(0, 2), (-2, -2), (2, -2), (-2, 2)], [(2, 2); 4]] {
                let at = at.map(|(dx, dy)| place(dx, dy));
                // SAFETY: blocks inside the picture and its border.
                let sad = unsafe {
                    let p = at.map(|(dx, dy)| between(source, pb.x * 4 + x + dx, pb.y * 4 + y + dy, w, h, to).0);
                    if at[0] == at[3] {
                        [dsp::sad(org, stride, p[0], plane, w, h); 4]
                    } else {
                        dsp::sad_x4(org, stride, p, plane, w, h)
                    }
                };
                for ((dx, dy), sad) in at.into_iter().zip(sad) {
                    let c = sad as f64 * per + vector_bits(Mv::new(x + dx, y + dy), predicted).0;
                    if c < least.0 {
                        least = (c, dx, dy);
                    }
                }
            }
            (x, y) = (x + least.1, y + least.2);
            steps = &[1];
        }
        let mut best = cost(x, y, exact);
        let mut bent = None;
        for &step in steps {
            let (cx, cy, middle) = (x, y, best);
            let around = match bent {
                // (the halves say on which side the quarters are better)
                Some((dx, dy)) if self.effort.bent => {
                    let (a, b) = (cost(cx + dx, cy, exact), cost(cx, cy + dy, exact));
                    let pair = |c: f64, d: i32| if d < 0 { [c, f64::MAX] } else { [f64::MAX, c] };
                    let ([l, r], [u, d]) = (pair(a, dx), pair(b, dy));
                    [l, r, u, d]
                }
                _ => [(-step, 0), (step, 0), (0, -step), (0, step)].map(|(dx, dy)| cost(cx + dx, cy + dy, exact)),
            };
            // the corner between the better ones
            let dx = if around[0] < around[1] { -step } else { step };
            let dy = if around[2] < around[3] { -step } else { step };
            let corner = if self.effort.corners || around.iter().any(|c| *c < best) {
                cost(cx + dx, cy + dy, exact)
            } else {
                f64::MAX
            };
            for (c, px, py) in [
                (around[0].min(around[1]), cx + dx, cy),
                (around[2].min(around[3]), cx, cy + dy),
                (corner, cx + dx, cy + dy),
            ] {
                if c < best {
                    (best, x, y) = (c, px, py);
                }
            }
            if best == middle {
                bent = Some((dx.signum(), dy.signum()));
            }
        }
        (Mv::new(x, y), best)
    }

    /// Makes a pair of two vectors, and improves it.
    fn bi(
        &mut self,
        pb: &Pb,
        from: [Found; 2],
        predicted: &[[[Mv; 2]; 16]; 2],
        lists: f64,
        limit: f64,
    ) -> ([Found; 2], f64) {
        let s = self.shot;
        let (w, h) = (pb.w as usize, pb.h as usize);
        let (dx, dy) = ((pb.x - pb.cx) as usize, (pb.y - pb.cy) as usize);
        let motion = |p: &[Found; 2]| Motion { mv: [p[0].mv, p[1].mv], refs: [p[0].idx as i8, p[1].idx as i8] };
        let mut pair = from;
        let mut best = self.rough_of(&motion(&pair), pb) + pair[0].bits + pair[1].bits + lists;
        for round in 0..if best < limit { self.effort.both } else { 0 } {
            // the worse one first
            let l = if round % 2 == 0 {
                (pair[0].cost < pair[1].cost) as usize
            } else {
                (pair[0].cost >= pair[1].cost) as usize
            };
            let other = pair[1 - l];
            self.predict(&Motion::one(1 - l, other.idx, other.mv), pb, 1, true, false);
            let src = &s.src.planes[0];
            // SAFETY: blocks inside the picture and the buffers.
            unsafe {
                let org = src.at(pb.x as usize, pb.y as usize);
                let target = self.motion.target.as_mut_ptr();
                dsp::twice_less(org, src.stride, self.pred[1].at(0, dx, dy), STRIDE, target, STRIDE, w, h, s.t.depth);
            }
            let p = &predicted[l][pair[l].idx];
            let (mv, _) = self.refine(pb, l, pair[l].idx, pair[l].mv, p, Some(()));
            if mv == pair[l].mv {
                break;
            }
            let mut next = pair;
            let (bits, which) = vector_bits(mv, p);
            let refs = pair[l].bits - vector_bits(pair[l].mv, p).0;
            (next[l].mv, next[l].bits, next[l].which) = (mv, bits + refs, which);
            let cost = self.rough_of(&motion(&next), pb) + next[0].bits + next[1].bits + lists;
            if cost >= best {
                break;
            }
            (pair, best) = (next, cost);
        }
        (pair, best)
    }
}
