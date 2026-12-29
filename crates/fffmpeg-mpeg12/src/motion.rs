//! Motion search: whole samples from a few likely vectors downhill, then half samples.
use crate::mc::{predict, Source};

pub(crate) type Block16 = [u8; 256];

/// Sum of absolute differences of two blocks of 16 columns.
#[inline(always)]
pub(crate) fn sad(a: &[u8], pitch: usize, b: &[u8], stride: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for (x, y) in a.chunks(pitch).zip(b.chunks(stride)).take(h) {
        let (x, y): (&[u8; 16], &[u8; 16]) = (x[..16].try_into().expect("16"), y[..16].try_into().expect("16"));
        sum += x.iter().zip(y).map(|(a, b)| u32::from(a.abs_diff(*b))).sum::<u32>();
    }
    sum
}

/// Bits of a vector component `d` away from its prediction, roughly.
#[inline(always)]
fn bits(d: i32) -> u32 {
    let d = d.unsigned_abs();
    if d == 0 {
        1
    } else {
        2 * (32 - d.leading_zeros()) + 1
    }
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

    fn rate(&self, v: [i32; 2]) -> u32 {
        ((bits(v[0] - self.near[0]) + bits(v[1] - self.near[1])) * self.price) >> 4
    }

    /// The cost at a whole position.
    #[inline(always)]
    fn whole(&self, v: [i32; 2]) -> u32 {
        let at = (self.y + (v[1] >> 1)) as usize * self.from.stride + (self.x + (v[0] >> 1)) as usize;
        sad(self.block, self.pitch, &self.from.data[at..], self.from.stride, self.h)
    }

    /// The best vector and its cost.
    pub fn run(&self, candidates: &[[i32; 2]]) -> ([i32; 2], u32) {
        let lim = self.limits();
        // (a picture lower than a macroblock of this height leaves only the zero vector)
        let fit =
            |v: [i32; 2]| [0, 1].map(|t| if lim[t].0 > lim[t].1 { 0 } else { v[t].clamp(lim[t].0, lim[t].1) & !1 });
        let mut best = [0, 0];
        let mut cost = self.whole(best) + self.rate(best);
        let mut seen = [[0i32; 2]; 16];
        let mut n = 1;
        for &c in candidates {
            let v = fit(c);
            if seen[..n].contains(&v) || n == seen.len() {
                continue;
            }
            seen[n] = v;
            n += 1;
            let c = self.whole(v) + self.rate(v);
            if c < cost {
                (best, cost) = (v, c);
            }
        }
        // downhill: a wide cross as long as it helps, then a narrow one
        for step in [8, 4, 2] {
            for _ in 0..if step == 2 { 24 } else { 8 } {
                let centre = best;
                for d in [[step, 0], [-step, 0], [0, step], [0, -step]] {
                    let v = [centre[0] + d[0], centre[1] + d[1]];
                    if fit(v) != v {
                        continue;
                    }
                    let c = self.whole(v) + self.rate(v);
                    if c < cost {
                        (best, cost) = (v, c);
                    }
                }
                if best == centre && step == 2 {
                    // a valley may go down between the arms
                    for d in [[-2, -2], [2, -2], [-2, 2], [2, 2]] {
                        let v = [centre[0] + d[0], centre[1] + d[1]];
                        if fit(v) == v {
                            let c = self.whole(v) + self.rate(v);
                            if c < cost {
                                (best, cost) = (v, c);
                            }
                        }
                    }
                }
                if best == centre {
                    break;
                }
            }
        }
        let mut patch: Block16 = [0; 256];
        let mut from = [0i32; 2];
        for _ in 0..4 {
            let centre = best;
            for d in [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [1, -1], [-1, 1], [1, 1]] {
                // (not again what the step before has seen)
                let seen = from != [0, 0] && (from[0] + d[0]).abs() <= 1 && (from[1] + d[1]).abs() <= 1;
                let v = [centre[0] + d[0], centre[1] + d[1]];
                if seen || [0, 1].iter().any(|&t| v[t] < lim[t].0 || v[t] > lim[t].1) {
                    continue;
                }
                predict(self.from, self.x * 2 + v[0], self.y * 2 + v[1], 16, self.h, &mut patch, 16, false);
                let c = sad(self.block, self.pitch, &patch, 16, self.h) + self.rate(v);
                if c < cost {
                    (best, cost) = (v, c);
                }
            }
            if best == centre {
                break;
            }
            from = [best[0] - centre[0], best[1] - centre[1]];
        }
        (best, cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                sad(s.block, s.pitch, &patch, 16, 16) + s.rate(v)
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
