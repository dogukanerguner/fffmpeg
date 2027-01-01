//! Guesses whether another way to code a unit can be better than the best one so far. What is unlikely to win
//! is not tried. Small networks, trained on what a full search decided (feature `trace`).
use crate::code::Cell;
use crate::dsp::{self, Px};
use crate::search::{Cand, Searcher};

/// What is known before a unit is coded.
pub const BEFORE: usize = 10;
/// And what its best form so far adds.
pub const AFTER: usize = BEFORE + 10;

/// What may be worth it: a search for motion after merging, two parts, intra prediction, a split, and a split
/// in pictures without inter prediction.
pub const MOTION: usize = 0;
pub const PARTS: usize = 1;
pub const INTRA: usize = 2;
pub const SPLIT: usize = 3;
pub const SPLIT_INTRA: usize = 4;
/// A unit as it is, if it may be split instead.
pub const WHOLE: usize = 5;
/// Anything but merging without a residual.
pub const CODED: usize = 6;
/// Four transforms in place of one, in inter units.
pub const DIVIDE: usize = 7;
pub const KINDS: usize = 8;

/// Everything is tried, and what came of it goes to the standard error output.
pub const TRACE: bool = cfg!(feature = "trace");

/// A question, for the trace.
#[derive(Clone, Default)]
pub(crate) struct Asked {
    pub kind: usize,
    pub log2: u32,
    pub f: [f32; AFTER],
    pub before: f64,
}

/// Writes down what came of a question: what the unit cost `before` (0: as it was when it was asked), and after.
pub(crate) fn note(a: Asked, before: f64, after: f64) {
    if TRACE {
        let before = if before > 0.0 { before } else { a.before };
        let area = (1u32 << (2 * a.log2)) as f64;
        let text: Vec<String> = a.f.iter().map(|v| format!("{v:.3}")).collect();
        eprintln!("T {} {} {:.5} {:.5} {}", a.kind, a.log2, before / area, after / area, text.join(" "));
    }
}

/// (a cost in which texture counts can be below zero with the finest quantisers)
fn log(v: f64) -> f32 {
    crate::fmath::log2(v.max(0.0) + 1.0 / 64.0) as f32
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

impl<P: Px> Searcher<'_, P> {
    /// What is known of a block that was coded with one transform: what it costs, with chroma, where its
    /// errors were without levels, and the unit that it belongs to.
    pub(crate) fn of_block(&self, c: &Cand<P>, whole: f64, zero: [f64; 4], count: u32, log2: u32) -> [f32; AFTER] {
        let mut f = self.known;
        let area = (1u32 << (2 * log2)) as f64;
        let sum = zero.iter().sum::<f64>();
        let g = &mut f[BEFORE..];
        g[0] = log(whole / area);
        g[1] = log(sum / area);
        g[2] = (zero.iter().copied().fold(0.0, f64::max) / (sum + 1e-9)) as f32;
        g[3] = (zero.iter().copied().fold(f64::MAX, f64::min) / (sum + 1e-9)) as f32;
        g[4] = log(count as f64);
        g[5] = log(count as f64 / area);
        g[6] = (c.cu.pu[0].merge != crate::code::NO_MERGE) as u8 as f32;
        g[7] = (c.cu.part != crate::code::Part::Whole) as u8 as f32;
        g[8] = (whole / (sum + 1.0)) as f32;
        g[9] = c.cu.log2 as f32;
        f
    }
}

/// One layer of cells: weights, a bias, and the weight of the cell in the result.
pub(crate) struct Net {
    pub cells: [[f32; AFTER + 2]; 12],
    pub bias: f32,
}

/// The same by weight and then by cell: all cells are worked out at once.
struct Turned {
    weights: [[f32; 12]; AFTER + 2],
    bias: f32,
}

static TURNED: [[Option<Turned>; 4]; KINDS] = {
    let mut all = [const { [const { None }; 4] }; KINDS];
    let mut i = 0;
    while i < 4 * KINDS {
        if let Some(n) = &crate::nets::NETS[i / 4][i % 4] {
            let mut weights = [[0.0; 12]; AFTER + 2];
            let mut k = 0;
            while k < 12 * (AFTER + 2) {
                weights[k / 12][k % 12] = n.cells[k % 12][k / 12];
                k += 1;
            }
            all[i / 4][i % 4] = Some(Turned { weights, bias: n.bias });
        }
        i += 1;
    }
    all
};

impl Turned {
    /// How likely it is.
    fn ask(&self, f: &[f32; AFTER]) -> f32 {
        let sum = add_up(self, f);
        1.0 / (1.0 + crate::fmath::exp2(-sum as f64 * std::f64::consts::LOG2_E) as f32)
    }
}

fn add_up(n: &Turned, f: &[f32; AFTER]) -> f32 {
    crate::dsp::wider!(add_up_any(n: &Turned, f: &[f32; AFTER]) -> f32)
}

#[inline(always)]
fn add_up_any(n: &Turned, f: &[f32; AFTER]) -> f32 {
    // (the order of the additions is part of the result)
    let mut cells = [0f32; 12];
    for (w, f) in n.weights.iter().zip(f) {
        for (v, w) in cells.iter_mut().zip(w) {
            *v += w * f;
        }
    }
    let mut sum = n.bias;
    for ((v, first), w) in cells.iter().zip(&n.weights[AFTER]).zip(&n.weights[AFTER + 1]) {
        let v = first + v;
        sum += w * if v > 0.0 { v } else { 0.05 * v };
    }
    sum
}

/// How likely it is that a try of a unit of this size changes something.
pub(crate) fn ask(kind: usize, log2: u32, f: &[f32; AFTER]) -> f32 {
    if TRACE {
        return 1.0;
    }
    TURNED[kind][log2 as usize - 3].as_ref().map_or(1.0, |n| n.ask(f))
}
