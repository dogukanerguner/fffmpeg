//! Motion search: whole samples from a few likely vectors downhill, then half samples.
use crate::mc::Source;
use crate::simd::{sad, sad4, sad_around};

pub(crate) type Block16 = [u8; 256];

/// Costs from which the search looks farther away. (Below it that gives vectors that match
/// better by chance and cost more than they save.)
const POOR: u32 = 4096;

/// Costs below which what is unlikely to be better is not tried.
const GOOD: u32 = 1024;

/// Bits of a vector component `d` away from its prediction, roughly.
#[inline(always)]
fn bits(d: i32) -> u32 {
    2 * (32 - d.unsigned_abs().leading_zeros()) + 1
}

pub(crate) struct Search<'a> {
    pub from: Source<'a>,
    /// The macroblock in the picture (`pitch` apart), its place in it and its height.
    pub block: &'a [u8],
    pub pitch: usize,
    pub x: i32,
    pub y: i32,
    pub h: usize,
    /// Largest distance in half samples that can be coded.
    pub reach: [i32; 2],
    /// The price of a bit in differences, in 16ths.
    pub price: u32,
    /// The vector the coding starts from.
    pub near: [i32; 2],
}

impl Search<'_> {
    /// The vectors (in half samples) that stay in the picture and in reach.
    fn limits(&self) -> [(i32, i32); 2] {
        let (w, h) = (self.from.width as i32, self.from.height as i32);
        [
            ((-self.x * 2).max(-self.reach[0]), ((w - 16 - self.x) * 2).min(self.reach[0] - 1)),
            ((-self.y * 2).max(-self.reach[1]), ((h - self.h as i32 - self.y) * 2).min(self.reach[1] - 1)),
        ]
    }

    #[inline(always)]
    pub fn rate(&self, v: [i32; 2]) -> u32 {
        ((bits(v[0] - self.near[0]) + bits(v[1] - self.near[1])) * self.price) >> 4
    }

    /// The cost of a vector; if it is not below `most`, any that is not either.
    #[inline(always)]
    fn cost(&self, v: [i32; 2], most: u32) -> u32 {
        let rate = self.rate(v);
        if rate >= most {
            return rate;
        }
        let at = (self.y + (v[1] >> 1)) as usize * self.from.stride + (self.x + (v[0] >> 1)) as usize;
        let (a, b, limit) = (self.block, &self.from.data[at..], most - rate);
        rate + match (v[0] & 1, v[1] & 1) {
            (0, 0) => sad::<false, false>(a, self.pitch, b, self.from.stride, self.h, limit),
            (_, 0) => sad::<true, false>(a, self.pitch, b, self.from.stride, self.h, limit),
            (0, _) => sad::<false, true>(a, self.pitch, b, self.from.stride, self.h, limit),
            _ => sad::<true, true>(a, self.pitch, b, self.from.stride, self.h, limit),
        }
    }

    /// Where in the reference the block at the whole position `v` begins.
    #[inline(always)]
    fn at(&self, v: [i32; 2]) -> usize {
        (self.y + (v[1] >> 1)) as usize * self.from.stride + (self.x + (v[0] >> 1)) as usize
    }

    /// The best of four whole positions, of which some may not be valid, if it is below `cost`.
    #[inline(always)]
    fn four(&self, v: [[i32; 2]; 4], valid: [bool; 4], best: &mut [i32; 2], cost: &mut u32) {
        let Some(any) = (0..4).find(|&i| valid[i]) else { return };
        let mut at = [self.at(v[any]); 4];
        for i in 0..4 {
            if valid[i] {
                at[i] = self.at(v[i]);
            }
        }
        // (every other line will do here)
        let sums = sad4(self.block, self.pitch * 2, self.from.data, at, self.from.stride * 2, self.h / 2);
        // the first one of the least, with its number below: one branch instead of four
        let mut least = u32::MAX;
        for i in 0..4 {
            let c = (sums[i] * 2 + self.rate(v[i])) << 2 | i as u32;
            least = least.min(if valid[i] { c } else { u32::MAX });
        }
        if least >> 2 < *cost {
            (*best, *cost) = (v[least as usize & 3], least >> 2);
        }
    }

    /// The best vector and its cost. `WIDE` promises AVX2 and what goes with it.
    #[inline(always)]
    pub fn best<const WIDE: bool>(&self, candidates: &[[i32; 2]]) -> ([i32; 2], u32) {
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            #[allow(unsafe_code)]
            // SAFETY: as promised.
            return unsafe { self.run_wide(candidates) };
        }
        self.run(candidates)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn run_wide(&self, candidates: &[[i32; 2]]) -> ([i32; 2], u32) {
        self.run(candidates)
    }

    #[inline(always)]
    pub fn run(&self, candidates: &[[i32; 2]]) -> ([i32; 2], u32) {
        let lim = self.limits();
        // (a picture lower than a macroblock of this height leaves only the zero vector)
        let fit =
            |v: [i32; 2]| [0, 1].map(|t| if lim[t].0 > lim[t].1 { 0 } else { v[t].clamp(lim[t].0, lim[t].1) & !1 });
        let inside = |v: [i32; 2]| (0..2).all(|t| (v[t] >= lim[t].0) & (v[t] <= lim[t].1 & !1));
        let around = |c: [i32; 2], d: [[i32; 2]; 4]| {
            let v = d.map(|d| [c[0] + d[0], c[1] + d[1]]);
            (v, v.map(inside))
        };
        let mut best = [0, 0];
        let mut cost = u32::MAX;
        // each of them once: two halves of 16 bits, and zero (which is the first one) where there
        // is none yet; without branches, which would be hard to predict
        let mut seen = [0u32; 8];
        let mut n = 1;
        for &c in candidates.iter().take(seen.len() - 1) {
            let v = fit(c);
            let key = v[0] as u32 & 0xffff | (v[1] as u32) << 16;
            let known = seen.iter().fold(false, |known, k| known | (*k == key));
            seen[n & 7] = key;
            n += usize::from(!known);
        }
        let mut i = 0;
        while i < n.min(8) && (i == 0 || cost >= GOOD) {
            let v = [0, 1, 2, 3].map(|k| seen[(i + k) & 7]).map(|k| [i32::from(k as i16), k as i32 >> 16]);
            self.four(v, [0, 1, 2, 3].map(|k| i + k < n), &mut best, &mut cost);
            i += 4;
        }
        if cost >= 2 * POOR {
            // nothing near is like it: things that move fast up or down (a little better is chance)
            let (mut far, mut less) = (best, cost - cost / 4);
            for d in [[32, 64], [96, 128]] {
                let v = [[0, d[0]], [0, -d[0]], [0, d[1]], [0, -d[1]]];
                self.four(v, v.map(inside), &mut far, &mut less);
            }
            if far != best {
                (best, cost) = (far, less);
            }
        }
        // downhill: with a poor match by wide crosses as long as they help, then by a narrow one
        for step in [8, 4, 2] {
            if step > 2 && cost < POOR {
                continue;
            }
            for _ in 0..if step == 2 { 24 } else { 8 } {
                let centre = best;
                let (v, valid) = around(centre, [[step, 0], [-step, 0], [0, step], [0, -step]]);
                self.four(v, valid, &mut best, &mut cost);
                if best == centre && step == 2 && cost >= GOOD / 2 {
                    // a valley may go down between the arms
                    let (v, valid) = around(centre, [[-2, -2], [2, -2], [-2, 2], [2, 2]]);
                    self.four(v, valid, &mut best, &mut cost);
                }
                if best == centre {
                    break;
                }
            }
        }
        // half samples: beside, above and below, then between these, the better ones first
        let whole = best;
        cost = self.cost(whole, u32::MAX);
        let v = [[-1, 0], [1, 0], [0, -1], [0, 1]].map(|d: [i32; 2]| [whole[0] + d[0], whole[1] + d[1]]);
        let mut costs = [u32::MAX; 4];
        if (0..2).all(|t| whole[t] - 2 >= lim[t].0 && whole[t] + 2 <= lim[t].1) {
            let s = sad_around(self.block, self.pitch, self.from.data, self.at(whole), self.from.stride, self.h);
            for i in 0..4 {
                costs[i] = s[i] + self.rate(v[i]);
            }
        } else {
            for i in 0..4 {
                if (0..2).all(|t| v[i][t] >= lim[t].0 && v[i][t] <= lim[t].1) {
                    costs[i] = self.cost(v[i], u32::MAX);
                }
            }
        }
        let least = (0..4).fold(u32::MAX, |least, i| least.min(costs[i].saturating_mul(4) | i as u32));
        if costs[least as usize & 3] < cost {
            (best, cost) = (v[least as usize & 3], costs[least as usize & 3]);
        }
        let side = if costs[1] < costs[0] { 1 } else { -1 };
        let line = if costs[3] < costs[2] { 1 } else { -1 };
        // (the second one beside the better of the two arms)
        let next = if costs[0].min(costs[1]) < costs[2].min(costs[3]) { [side, -line] } else { [-side, line] };
        let corners = [[side, line], next];
        for d in corners {
            let v = [whole[0] + d[0], whole[1] + d[1]];
            if (0..2).all(|t| v[t] >= lim[t].0 && v[t] <= lim[t].1) {
                let c = self.cost(v, cost);
                if c < cost {
                    (best, cost) = (v, c);
                }
            }
        }
        // a corner that is better may lead on through a valley
        let ahead = [best[0] - whole[0], best[1] - whole[1]];
        for _ in 0..if ahead[0] != 0 && ahead[1] != 0 { 3 } else { 0 } {
            let centre = best;
            for d in [ahead, [ahead[0], 0], [0, ahead[1]]] {
                let v = [centre[0] + d[0], centre[1] + d[1]];
                if (0..2).all(|t| v[t] >= lim[t].0 && v[t] <= lim[t].1) {
                    let c = self.cost(v, cost);
                    if c < cost {
                        (best, cost) = (v, c);
                    }
                }
            }
            if best == centre {
                break;
            }
        }
        (best, cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mc::predict;

    #[test]
    fn finds_where_a_block_comes_from() {
        // smooth hills, so that the way down is visible
        let (w, h) = (128usize, 96usize);
        let f = |x: f64, y: f64| (128.0 + 60.0 * (x / 9.0).sin() + 50.0 * (y / 7.0 + x / 31.0).cos()) as u8;
        let old: Vec<u8> = (0..w * h).map(|i| f((i % w) as f64, (i / w) as f64)).collect();
        for (dx, dy) in [(0.0, 0.0), (5.0, -3.0), (2.5, 4.0), (-6.5, 1.5)] {
            let new: Vec<u8> = (0..w * h).map(|i| f((i % w) as f64 + dx, (i / w) as f64 + dy)).collect();
            let s = Search {
                from: Source { data: &old, stride: w, width: w, height: h },
                block: &new[32 * w + 48..],
                pitch: w,
                x: 48,
                y: 32,
                h: 16,
                reach: [64, 64],
                price: 16,
                near: [0, 0],
            };
            let (v, c) = s.run(&[]);
            // nothing within three samples of the right vector may be cheaper
            let right = [(dx * 2.0) as i32, (dy * 2.0) as i32];
            let cost = |v: [i32; 2]| {
                let mut patch: Block16 = [0; 256];
                predict(s.from, s.x * 2 + v[0], s.y * 2 + v[1], 16, 16, &mut patch, 16, false);
                sad::<false, false>(s.block, s.pitch, &patch, 16, 16, u32::MAX) + s.rate(v)
            };
            let around = (-6..7).flat_map(|a| (-6..7).map(move |b| [right[0] + a, right[1] + b]));
            let least = around.map(|v| (cost(v), v)).min().unwrap();
            assert_eq!((c, v), least, "{right:?}");
        }
        // in the corner nothing outside the picture is taken
        let s = Search {
            from: Source { data: &old, stride: w, width: w, height: h },
            block: &old[5 * w + 5..],
            pitch: w,
            x: 0,
            y: 0,
            h: 16,
            reach: [64, 64],
            price: 16,
            near: [0, 0],
        };
        let (v, _) = s.run(&[[-20, -20]]);
        assert!(v[0] >= 0 && v[1] >= 0);
    }
}
