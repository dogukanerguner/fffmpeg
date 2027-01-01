//! The search for motion.
use crate::cabac::*;
use crate::code::{Motion, Mv, Pu, NO_MERGE};
use crate::dsp::{self, Px};
use crate::mvpred::Pb;
use crate::pic::REACH;
use crate::search::{Searcher, STRIDE};
use crate::syntax::mvd_bins;

/// What the search keeps.
pub struct Scratch<P> {
    /// Predictions of 14 bits.
    pub blocks: Box<[dsp::Block; 2]>,
    /// Vectors that were found for whole units, by depth, list and reference.
    found: [[[Mv; 16]; 2]; 4],
    /// A block of luma, and what the second of two predictions should be.
    block: Box<[P]>,
    target: Box<[P]>,
}

impl<P: Px> Scratch<P> {
    pub fn new() -> Scratch<P> {
        let some = || vec![P::default(); STRIDE * STRIDE + 64].into();
        Scratch { blocks: Box::new([dsp::NO_BLOCK; 2]), found: Default::default(), block: some(), target: some() }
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
        for l in 0..1 + s.lists.b as usize {
            for r in 0..s.lists.count[l] {
                predicted[l][r] = s.lists.predict(&s.info.motion, pb, l, r);
                let p = &predicted[l][r];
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
                if !hints.is_empty() {
                    let w = s.t.width.div_ceil(16);
                    let at = (pb.y + pb.h / 2) as usize / 16 * w + (pb.x + pb.w / 2) as usize / 16;
                    if let Some(v) = hints.get(at) {
                        add(Mv { x: v[0], y: v[1] });
                    }
                }
                let mut f = self.uni(pb, l, r, p, &starts[..n]);
                f.bits += reference(l, r);
                f.cost += reference(l, r) + lists(l);
                if pb.w == pb.cs && pb.h == pb.cs {
                    self.motion.found[depth][l][r] = f.mv;
                }
                if best[l].is_none_or(|b| f.cost < b.cost) {
                    best[l] = Some(f);
                }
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
            _ => unreachable!("list 0 has a reference"),
        };
        let mut winner = (pu_of(one.0), one.1);
        if let ([Some(a), Some(b)], false) = (best, small) {
            let (pair, cost) = self.bi(pb, [a, b], &predicted, lists(2));
            if cost < winner.1 {
                winner = (pu_of(pair.map(Some)), cost);
            }
        }
        (winner.0, winner.1 + flag)
    }

    /// Searches one reference.
    fn uni(&mut self, pb: &Pb, l: usize, r: usize, predicted: &[Mv; 2], starts: &[Mv]) -> Found {
        let s = self.shot;
        let plane = &s.refs[l][r].planes.planes[0];
        let src = &s.src.planes[0];
        let org = src.at(pb.x as usize, pb.y as usize) as *const P;
        let (w, h) = (pb.w as usize, pb.h as usize);
        // whole vectors that stay near the picture
        let low = (-REACH - pb.x + 1, -REACH - pb.y + 1);
        let high = (s.t.width as i32 + REACH - pb.x - pb.w - 1, s.t.height as i32 + REACH - pb.y - pb.h - 1);
        let per = self.q.absolute;
        let price = |x: i32, y: i32| vector_bits(Mv::new(x * 4, y * 4), predicted).0;
        let inside = |x: i32, y: i32| x >= low.0 && y >= low.1 && x <= high.0 && y <= high.1;
        // (only what can win is looked at with the price of its vector)
        let four = |at: [(i32, i32); 4], best: &mut (f64, i32, i32)| {
            let at = at.map(|(x, y)| if inside(x, y) { (x, y) } else { (best.1, best.2) });
            let p = at.map(|(x, y)| plane.beyond(pb.x + x, pb.y + y));
            // SAFETY: blocks inside the picture and its border.
            let sad = unsafe { dsp::sad_x4(org, src.stride, p, plane.stride, w, h) };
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
        for c in starts.chunks(4) {
            four(std::array::from_fn(|i| whole(&c[i.min(c.len() - 1)])), &mut best);
        }
        // a look around, for what moves otherwise than its neighbours
        if best.0 > (w * h) as f64 * per * 1.5 {
            for d in [4, 8, 16, 32] {
                if d > s.effort.range {
                    break;
                }
                let (x, y) = (best.1, best.2);
                four([(x - d, y), (x + d, y), (x, y - d), (x, y + d)], &mut best);
                let d = d * 3 / 4;
                let (x, y) = (best.1, best.2);
                four([(x - d, y - d), (x + d, y - d), (x - d, y + d), (x + d, y + d)], &mut best);
            }
        }
        // hexagons, then the eight neighbours
        for _ in 0..s.effort.range / 2 {
            let (x, y) = (best.1, best.2);
            let a = four([(x - 2, y), (x + 2, y), (x - 1, y - 2), (x + 1, y - 2)], &mut best);
            let b = four([(x - 1, y + 2), (x + 1, y + 2), (x, y), (x, y)], &mut best);
            if !a && !b {
                break;
            }
        }
        let (x, y) = (best.1, best.2);
        four([(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)], &mut best);
        four([(x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1), (x + 1, y + 1)], &mut best);
        let weight = s.refs[l][r].weight.is_some();
        let _ = weight;
        // parts of samples, by the transformed difference
        let whole = Mv::new(best.1 * 4, best.2 * 4);
        let (mv, cost) = self.refine(pb, l, r, whole, predicted, None);
        let (bits, which) = vector_bits(mv, predicted);
        Found { mv, which, bits, cost, idx: r }
    }

    /// Looks around a vector in halves, then in quarters. `target`: what to look for in place of the
    /// source, at half the price of errors.
    fn refine(&mut self, pb: &Pb, l: usize, r: usize, from: Mv, predicted: &[Mv; 2], target: Option<()>) -> (Mv, f64) {
        let s = self.shot;
        let (w, h) = (pb.w as usize, pb.h as usize);
        let plane = &s.refs[l][r].planes.planes[0];
        let src = &s.src.planes[0];
        let (org, stride, per) = match target {
            None => (src.at(pb.x as usize, pb.y as usize) as *const P, src.stride, self.q.absolute),
            Some(()) => (self.motion.target.as_ptr(), STRIDE, self.q.absolute * 0.5),
        };
        let to = self.motion.block.as_mut_ptr();
        let depth = s.t.depth;
        let low = ((-REACH - pb.x) * 4, (-REACH - pb.y) * 4);
        let high = ((s.t.width as i32 + REACH - pb.x - pb.w) * 4, (s.t.height as i32 + REACH - pb.y - pb.h) * 4);
        let cost = |x: i32, y: i32| {
            if x < low.0 || y < low.1 || x > high.0 || y > high.1 {
                return f64::MAX;
            }
            let p = plane.beyond(pb.x + (x >> 2), pb.y + (y >> 2));
            let part = ((x & 3) as usize, (y & 3) as usize);
            // SAFETY: blocks inside the picture and its border, and buffers for the largest.
            let satd = unsafe {
                if part == (0, 0) {
                    dsp::satd(org, stride, p, plane.stride, w, h)
                } else {
                    dsp::mc(p, plane.stride, part, false, w, h, depth, to, STRIDE);
                    dsp::satd(org, stride, to, STRIDE, w, h)
                }
            };
            satd as f64 * per + vector_bits(Mv::new(x, y), predicted).0
        };
        let (mut x, mut y) = (from.x as i32, from.y as i32);
        let mut best = cost(x, y);
        for step in [2, 1] {
            let (cx, cy) = (x, y);
            let around = [(-step, 0), (step, 0), (0, -step), (0, step)].map(|(dx, dy)| cost(cx + dx, cy + dy));
            // the corner between the better ones
            let dx = if around[0] < around[1] { -step } else { step };
            let dy = if around[2] < around[3] { -step } else { step };
            let corner = cost(cx + dx, cy + dy);
            for (c, px, py) in [
                (around[0].min(around[1]), cx + dx, cy),
                (around[2].min(around[3]), cx, cy + dy),
                (corner, cx + dx, cy + dy),
            ] {
                if c < best {
                    (best, x, y) = (c, px, py);
                }
            }
        }
        (Mv::new(x, y), best)
    }

    /// Makes a pair of two vectors, and improves it.
    fn bi(&mut self, pb: &Pb, from: [Found; 2], predicted: &[[[Mv; 2]; 16]; 2], lists: f64) -> ([Found; 2], f64) {
        let s = self.shot;
        let (w, h) = (pb.w as usize, pb.h as usize);
        let (dx, dy) = ((pb.x - pb.cx) as usize, (pb.y - pb.cy) as usize);
        let motion = |p: &[Found; 2]| Motion { mv: [p[0].mv, p[1].mv], refs: [p[0].idx as i8, p[1].idx as i8] };
        let mut pair = from;
        self.predict(&motion(&pair), pb, 1, true, false);
        let mut best = self.rough(pb, 1) + pair[0].bits + pair[1].bits + lists;
        for round in 0..s.effort.both {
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
            self.predict(&motion(&next), pb, 1, true, false);
            let cost = self.rough(pb, 1) + next[0].bits + next[1].bits + lists;
            if cost >= best {
                break;
            }
            (pair, best) = (next, cost);
        }
        (pair, best)
    }
}
