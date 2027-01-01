//! Guesses whether a coding unit will be split: before it is coded whole, and after. What is unlikely to
//! win is not tried. Small networks, trained on what a full search decided.
use crate::code::Cell;
use crate::dsp::{self, Px};
use crate::search::{Cand, Searcher};

/// What is known before a unit is coded.
pub const BEFORE: usize = 10;
/// And what its best form adds.
pub const AFTER: usize = BEFORE + 10;

fn log(v: f64) -> f32 {
    crate::fmath::log2(v + 1.0 / 64.0) as f32
}

impl<P: Px> Searcher<'_, P> {
    /// What is known of a unit that fits into the picture, before it is coded.
    pub(crate) fn known(&self, x: usize, y: usize, log2: u32) -> [f32; AFTER] {
        let s = self.shot;
        let depth = (s.t.log2_ctb - log2) as i32;
        let n = 1usize << log2;
        let area = (n * n) as f64;
        let info = s.info;
        let mut f = [0f32; AFTER];
        // neighbours: how much deeper they are, whether they are skipped, what they cost
        let (mut deeper, mut skipped, mut cost, mut count) = (0, 0, 0f32, 0);
        let mut look = |cx: usize, cy: usize| {
            let c: Cell = info.cells.at(cx, cy);
            deeper += (c.depth as i32 - depth).clamp(-1, 2);
            skipped += c.skip as i32;
            cost += info.costs.at(cx, cy);
            count += 1;
        };
        for i in 0..n / 8 {
            if x > 0 {
                look(x / 8 - 1, y / 8 + i);
            }
            if y > 0 {
                look(x / 8 + i, y / 8 - 1);
            }
        }
        if count > 0 {
            let per = 1.0 / count as f32;
            f[0] = deeper as f32 * per;
            f[1] = skipped as f32 * per;
            f[2] = log((cost * per) as f64);
        } else {
            f[3] = 1.0;
        }
        // the same place in the nearest references
        let (mut deeper, mut skipped, mut count) = (0, 0, 0);
        for r in s.refs.iter().filter_map(|r| r.first()) {
            if r.intra {
                continue;
            }
            for cy in y / 8..(y + n) / 8 {
                for cx in x / 8..(x + n) / 8 {
                    let c = r.cells.at(cx, cy);
                    deeper += (c.depth as i32 - depth).clamp(-1, 2);
                    skipped += c.skip as i32;
                    count += 1;
                }
            }
        }
        if count > 0 {
            f[4] = deeper as f32 / count as f32;
            f[5] = skipped as f32 / count as f32;
        } else {
            f[6] = 1.0;
        }
        let (src, stride) = self.source(0, x, y);
        // SAFETY: inside the picture.
        f[7] = log(unsafe { dsp::texture(src, stride, n, n) } as f64 * self.q.absolute / area);
        // the unit that this one is a quarter of
        if depth > 0 && self.tried[depth as usize - 1] {
            let c = self.best[depth as usize - 1].as_ref().expect("a unit");
            f[8] = log(c.cost / area / 4.0);
            f[9] = 1.0;
        }
        f
    }

    /// Adds what the best form of the unit says.
    pub(crate) fn learn(&self, f: &mut [f32; AFTER], c: &Cand<P>, rough: f64) {
        let n = c.cu.size();
        let area = (n * n) as f64;
        let g = &mut f[BEFORE..];
        g[0] = log(c.cost / area);
        g[1] = log((c.cost - c.error).max(0.0) / area);
        g[2] = c.cu.skip as u8 as f32;
        g[3] = c.cu.coded as u8 as f32;
        g[4] = (c.cu.part != crate::code::Part::Whole) as u8 as f32;
        g[5] = c.cu.intra as u8 as f32;
        g[6] = (c.cu.pu[0].merge != crate::code::NO_MERGE) as u8 as f32;
        g[7] = log(rough.min(1e9) / area);
        // how unevenly the errors lie
        let (src, stride) = self.source(0, c.cu.x as usize, c.cu.y as usize);
        let h = n / 2;
        let (mut most, mut sum) = (0u64, 0u64);
        for i in 0..4 {
            let (x, y) = ((i & 1) * h, (i >> 1) * h);
            // SAFETY: inside the picture and the buffer.
            let e =
                unsafe { dsp::sse(src.add(y * stride + x), stride, c.rec.from(0, x, y), crate::search::STRIDE, h, h) };
            most = most.max(e);
            sum += e;
        }
        g[8] = most as f32 / (sum as f32 + 1.0);
        g[9] = c.nodes.first().is_some_and(|n| n.split) as u8 as f32;
    }
}

/// One layer of cells: weights, a bias, and the weight of the cell in the result.
pub struct Net<const N: usize> {
    pub cells: [[f32; N]; 12],
    pub bias: f32,
}

impl<const N: usize> Net<N> {
    /// How likely it is.
    fn ask(&self, f: &[f32; AFTER]) -> f32 {
        let mut sum = self.bias;
        for c in &self.cells {
            let v = c[N - 2] + c[..N - 2].iter().zip(f).map(|(a, b)| a * b).sum::<f32>();
            sum += c[N - 1] * if v > 0.0 { v } else { 0.05 * v };
        }
        1.0 / (1.0 + crate::fmath::exp2(-sum as f64 * std::f64::consts::LOG2_E) as f32)
    }
}

/// How likely a split is, by the picture (with inter prediction?), log2 of the size, and whether the unit
/// has been coded whole.
pub fn split(f: &[f32; AFTER], (inter, log2, after): (bool, u32, bool)) -> f32 {
    let (i, l) = (inter as usize, log2 as usize - 4);
    if after {
        crate::nets::AFTER_NETS[i][l].ask(f)
    } else {
        crate::nets::BEFORE_NETS[i][l].ask(f)
    }
}
