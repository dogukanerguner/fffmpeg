//! Levels: quantisation by what they cost and what they are worth, and hiding of signs.
//!
//! For a coefficient `u` steps large, a level `l` is worth `(u - l)^2 * weight` bits less than the best;
//! `weight` is the square of the step over lambda. So everything here is in bits.
use crate::cabac::*;
use crate::dsp;
use crate::syntax::{last_code, last_contexts, remaining_bins, significance, SCANS};

/// What the bins of levels cost, in bits, by context.
pub struct Prices {
    significant: [[f32; 2]; 44],
    sub_block: [[f32; 2]; 4],
    greater1: [[f32; 2]; 24],
    greater2: [[f32; 2]; 6],
    /// Of the last position, by axis and context.
    last: [[[f32; 2]; 18]; 2],
}

impl Prices {
    pub fn new(ctx: &Contexts) -> Prices {
        let t = costs();
        let of = |i: usize| [0, 1].map(|bin| (t[(ctx[i] as usize * 2 + bin) & 255] >> 8) as f32 * (1.0 / BIT as f32));
        Prices {
            significant: std::array::from_fn(|i| of(SIG_COEFF + i)),
            sub_block: std::array::from_fn(|i| of(CODED_SUB_BLOCK + i)),
            greater1: std::array::from_fn(|i| of(GREATER1 + i)),
            greater2: std::array::from_fn(|i| of(GREATER2 + i)),
            last: [LAST_X, LAST_Y].map(|b| std::array::from_fn(|i| of(b + i))),
        }
    }

    /// Bits of the last position by axis and coordinate / 4x4 block positions.
    fn positions(&self, log2: u32, chroma: bool) -> [[f32; 32]; 2] {
        let (first, shift) = last_contexts(log2, chroma);
        let mut out = [[0f32; 32]; 2];
        for (t, out) in self.last.iter().zip(&mut out) {
            let mut ones = 0.0;
            let mut by_prefix = [0f32; 10];
            // (the longest needs no zero at its end)
            for p in 0..2 * log2 - 1 {
                let c = &t[first + (p >> shift) as usize];
                by_prefix[p as usize] = ones + c[0];
                ones += c[1];
            }
            by_prefix[2 * log2 as usize - 1] = ones;
            for (v, o) in out.iter_mut().enumerate().take(1 << log2) {
                let (prefix, _, bits) = last_code(v as u32);
                *o = by_prefix[prefix as usize] + bits as f32;
            }
        }
        out
    }
}

/// A block to be quantised.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub log2: u32,
    pub chroma: bool,
    pub scan: usize,
    /// With the offset of the depth in it.
    pub qp: i32,
    pub depth: u32,
    pub hide: bool,
}

impl Block {
    /// The distance of two levels in coefficients.
    fn step(&self) -> f32 {
        let down = self.depth as i32 + self.log2 as i32 - 9 - self.qp / 6;
        dsp::LEVEL_SCALE[self.qp as usize % 6] as f32 * two_to(-down)
    }

    /// Squared errors of coefficients to those of samples.
    pub fn energy(&self) -> f32 {
        two_to(-2 * (15 - self.depth as i32 - self.log2 as i32))
    }

    /// What an error of one step is worth in bits.
    fn weight(&self, lambda: f32) -> f32 {
        self.step() * self.step() * self.energy() / lambda
    }
}

#[inline(always)]
fn two_to(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}

/// Levels with a fixed rounding: `round` of 512.
pub fn plain(c: &[i16], levels: &mut [i16], b: &Block, round: i32, lambda: f32) -> u32 {
    let shift = dsp::quant_shift(b.qp, b.log2, b.depth);
    let n = dsp::quantise(c, levels, dsp::QUANT_SCALE[b.qp as usize % 6], round << (shift - 9), shift);
    if n > 1 && b.hide {
        hide_signs(c, levels, b, lambda, None);
        return dsp_count(levels);
    }
    n
}

fn dsp_count(levels: &[i16]) -> u32 {
    levels.iter().map(|l| (*l != 0) as u32).sum()
}

/// State while the levels of a block of 4x4 are chosen: what the next one costs depends on it.
#[derive(Clone, Copy)]
struct Run {
    /// How many levels there were.
    count: u32,
    /// The context of the next flag, and whether `greater2` has been sent.
    state: usize,
    past_first: bool,
    rice: u32,
}

impl Run {
    /// Bits of the size of a level (not of its sign and its significance).
    #[inline(always)]
    fn price(&self, l: u32, g1: &[[f32; 2]; 4], g2: &[f32; 2]) -> f32 {
        if self.count >= 8 {
            return remaining_bins(l - 1, self.rice) as f32;
        }
        let g1 = &g1[self.state & 3];
        match (l, self.past_first) {
            (1, _) => g1[0],
            (2, false) => g1[1] + g2[0],
            (_, false) => g1[1] + g2[1] + remaining_bins(l - 3, self.rice) as f32,
            _ => g1[1] + remaining_bins(l - 2, self.rice) as f32,
        }
    }

    #[inline(always)]
    fn take(&mut self, l: u32) {
        let base = if self.count >= 8 {
            1
        } else if self.past_first {
            2
        } else {
            3
        };
        if l >= base && l > 3 << self.rice {
            self.rice = (self.rice + 1).min(4);
        }
        if self.count < 8 {
            if l > 1 {
                (self.state, self.past_first) = (0, true);
            } else if self.state > 0 && self.state < 3 {
                self.state += 1;
            }
        }
        self.count += 1;
    }
}

/// Levels by rate and distortion. `c`: the coefficients. Returns how many levels are not 0, and what the
/// block costs in bits with what its errors are worth, against one without levels.
pub fn choose(c: &[i16], levels: &mut [i16], b: &Block, prices: &Prices, lambda: f32) -> (u32, f32) {
    let n = 1usize << b.log2;
    let (c, levels) = (&c[..n * n], &mut levels[..n * n]);
    let shift = dsp::quant_shift(b.qp, b.log2, b.depth);
    // the nearest levels, which are the largest to be looked at
    let count = dsp::quantise(c, levels, dsp::QUANT_SCALE[b.qp as usize % 6], 1 << (shift - 1), shift);
    if count == 0 {
        return (0, 0.0);
    }
    let to_steps = 1.0 / b.step();
    let weight = b.weight(lambda);
    let blocks = &SCANS.blocks[b.scan][b.log2 as usize - 2];
    let inside = &SCANS.inside[b.scan];
    let uv = b.chroma as usize;
    let mut last = n * n / 16 - 1;
    let corner = |i: usize| blocks[i].1 as usize * 4 * n + blocks[i].0 as usize * 4;
    let empty = |levels: &[i16], at: usize| (0..4).all(|r| levels[at + r * n..at + r * n + 4] == [0; 4]);
    while empty(levels, corner(last)) {
        last -= 1;
    }
    let positions = prices.positions(b.log2, b.chroma);
    // what the blocks of 4x4 cost, against nothing but zeros that cost nothing
    let mut block_cost = [0f32; 64];
    // the last position so far that is best, and the cost of everything below it
    let mut coded = [0u8; 9];
    let mut state = 1usize;
    // of each level: its cost with all that belongs to it
    let mut costs = [[0f32; 16]; 64];
    let mut flags = [0f32; 64];
    let mut first_significant = [[0f32; 16]; 64];
    for i in (0..=last).rev() {
        let (bx, by) = (blocks[i].0 as usize, blocks[i].1 as usize);
        let at = corner(i);
        let near = (coded[by] >> (bx + 1) & 1 | (coded[by + 1] >> bx & 1) << 1) as usize;
        let sub = &prices.sub_block[(near != 0) as usize + 2 * uv];
        if empty(levels, at) {
            if i > 0 {
                flags[i] = sub[0];
                block_cost[i] = sub[0];
            } else {
                // (its zeros are sent)
                let base = significance(b.log2, b.chroma, b.scan, 0) - SIG_COEFF;
                let table = &SCANS.significant[b.scan][if b.log2 == 2 { 4 } else { near }];
                let mut sum = 0.0;
                for k in 0..16 {
                    let at = if k == 0 && b.log2 > 2 { 27 * uv } else { base + table[k] as usize };
                    costs[0][k] = prices.significant[at][0];
                    sum += costs[0][k];
                }
                block_cost[0] = sum;
            }
            continue;
        }
        let table = &SCANS.significant[b.scan][if b.log2 == 2 { 4 } else { near }];
        let base = significance(b.log2, b.chroma, b.scan, i) - SIG_COEFF;
        let mut set = if i == 0 || b.chroma { 0 } else { 2 };
        if state == 0 {
            set += 1;
        }
        let g1: &[[f32; 2]; 4] = prices.greater1[set * 4 + 16 * uv..].first_chunk().expect("four");
        let g2 = &prices.greater2[set + 4 * uv];
        let mut run = Run { count: 0, state: 1, past_first: false, rice: 0 };
        let mut sum = 0.0;
        let mut only_dc = true;
        for k in (0..16).rev() {
            let p = at + (inside[k] as usize >> 2) * n + (inside[k] as usize & 3);
            let ctx = if k == 0 && b.log2 > 2 && i == 0 { 27 * uv } else { base + table[k] as usize };
            let sig = &prices.significant[ctx];
            let most = levels[p].unsigned_abs() as u32;
            if most == 0 {
                costs[i][k] = sig[0];
                sum += sig[0];
                continue;
            }
            let u = c[p].unsigned_abs() as f32 * to_steps;
            // against a level of 0: (u - l)^2 - u^2
            let gain = |l: u32| (l as f32 - 2.0 * u) * l as f32 * weight;
            let one = |l: u32| gain(l) + run.price(l, g1, g2);
            let (mut best, mut l) = (one(most), most);
            if most > 1 {
                let less = one(most - 1);
                if less < best {
                    (best, l) = (less, most - 1);
                }
            }
            best += sig[1] + 1.0;
            if most <= 2 && sig[0] <= best {
                levels[p] = 0;
                costs[i][k] = sig[0];
                sum += sig[0];
                continue;
            }
            only_dc &= k == 0;
            run.take(l);
            levels[p] = if c[p] < 0 { -(l as i16) } else { l as i16 };
            costs[i][k] = best;
            first_significant[i][k] = sig[1];
            sum += best;
        }
        if i > 0 {
            if only_dc && run.count > 0 {
                // (its significance follows from that of the block)
                sum -= first_significant[i][0];
                costs[i][0] -= first_significant[i][0];
            }
            if run.count == 0 || sum + sub[1] > sub[0] {
                for r in 0..4 {
                    levels[at + r * n..at + r * n + 4].fill(0);
                }
                costs[i] = [0.0; 16];
                flags[i] = sub[0];
                block_cost[i] = sub[0];
                // (the flags of greater levels begin as they would have)
                continue;
            }
            flags[i] = sub[1];
            sum += sub[1];
        }
        state = run.state;
        block_cost[i] = sum;
        coded[by] |= 1 << bx;
    }
    // where to end: all behind a last level is free, and so is its significance
    let mut total: f32 = block_cost[..=last].iter().sum();
    let (mut best, mut end) = (0.0, None);
    'search: for i in (0..=last).rev() {
        total -= flags[i];
        if coded[blocks[i].1 as usize] >> blocks[i].0 & 1 == 0 {
            if i == 0 {
                break;
            }
            continue;
        }
        for k in (0..16).rev() {
            let q = inside[k] as usize;
            let level = levels[corner(i) + (q >> 2) * n + (q & 3)];
            if level != 0 {
                let (x, y) = (blocks[i].0 as usize * 4 + (q & 3), blocks[i].1 as usize * 4 + (q >> 2));
                let (x, y) = if b.scan == 2 { (y, x) } else { (x, y) };
                let here = total - first_significant[i][k] + positions[0][x] + positions[1][y];
                if here < best || end.is_none() {
                    (best, end) = (here, Some((i, k)));
                }
                if level.unsigned_abs() > 1 {
                    break 'search;
                }
            }
            total -= costs[i][k];
        }
    }
    let Some((end, k)) = end else {
        levels.fill(0);
        return (0, 0.0);
    };
    for i in end..=last {
        for q in if i == end { k + 1 } else { 0 }..16 {
            let q = inside[q] as usize;
            levels[corner(i) + (q >> 2) * n + (q & 3)] = 0;
        }
    }
    if b.hide {
        best += hide_signs(c, levels, b, lambda, Some(prices));
    }
    (dsp_count(levels), best)
}

/// Makes the sum of the levels of each block of 4x4 tell the sign of its first one, where that is hidden
/// (7.4.9.11): one level of it is changed where that costs least. Returns what it costs, less the bits of the
/// signs.
fn hide_signs(c: &[i16], levels: &mut [i16], b: &Block, lambda: f32, prices: Option<&Prices>) -> f32 {
    let n = 1usize << b.log2;
    let blocks = &SCANS.blocks[b.scan][b.log2 as usize - 2];
    let inside = &SCANS.inside[b.scan];
    let (to_steps, weight) = (1.0 / b.step(), b.weight(lambda));
    // the bits of a few changes, about
    let (new, two) = prices.map_or((3.5, 2.5), |p| {
        let at = significance(b.log2, b.chroma, b.scan, 1) - SIG_COEFF + 1;
        let g = &p.greater1[if b.chroma { 17 } else { 9 }];
        (p.significant[at][1] - p.significant[at][0] + 1.0 + g[0], g[1] - g[0] + 0.5)
    });
    let mut behind = false;
    let mut total = 0.0;
    for i in (0..n * n / 16).rev() {
        let at = blocks[i].1 as usize * 4 * n + blocks[i].0 as usize * 4;
        let place = |k: usize| at + (inside[k] as usize >> 2) * n + (inside[k] as usize & 3);
        let mut mask = 0u32;
        let mut sum = 0u32;
        for k in 0..16 {
            let l = levels[place(k)];
            mask |= ((l != 0) as u32) << k;
            sum += l.unsigned_abs() as u32;
        }
        if mask == 0 {
            continue;
        }
        let (low, high) = (mask.trailing_zeros(), 31 - mask.leading_zeros());
        let top = if behind { 15 } else { high };
        behind = true;
        if high - low <= 3 {
            continue;
        }
        total -= 1.0;
        if (levels[place(low as usize)] < 0) as u32 == sum & 1 {
            continue;
        }
        let mut best = (f32::MAX, 0, 0i16);
        for k in 0..=top {
            let p = place(k as usize);
            let l = levels[p].unsigned_abs();
            let u = c[p].unsigned_abs() as f32 * to_steps;
            for up in [true, false] {
                if !up && l == 0 {
                    continue;
                }
                let to = if up { l + 1 } else { l - 1 };
                if to > 32000 {
                    continue;
                }
                let d = |l: u16| (u - l as f32) * (u - l as f32);
                let bits = match (l, to) {
                    (0, _) => new,
                    (1, 0) => -new,
                    (1, _) => two,
                    (2, 1) => -two,
                    (a, b) if b > a => 0.8,
                    _ => -0.8,
                };
                let cost = (d(to) - d(l)) * weight + bits;
                if cost >= best.0 {
                    continue;
                }
                // is the sign told right then?
                let after = if to == 0 { mask & !(1 << k) } else { mask | 1 << k };
                if after == 0 {
                    continue;
                }
                let (low, high) = (after.trailing_zeros(), 31 - after.leading_zeros());
                let negative = if low == k { c[p] < 0 } else { levels[place(low as usize)] < 0 };
                if high - low > 3 && negative as u32 != (sum + 1) & 1 {
                    continue;
                }
                best = (cost, p, if c[p] < 0 { -(to as i16) } else { to as i16 });
            }
        }
        // (raising or lowering the largest is always possible)
        if best.0 < f32::MAX {
            levels[best.1] = best.2;
            total += best.0;
        }
    }
    total
}
