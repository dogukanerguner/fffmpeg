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

    /// Bits of the prefix of a last position by axis.
    fn prefixes(&self, log2: u32, chroma: bool) -> [[f32; 10]; 2] {
        let (first, shift) = last_contexts(log2, chroma);
        let mut out = [[0f32; 10]; 2];
        for (t, out) in self.last.iter().zip(&mut out) {
            let mut ones = 0.0;
            // (the longest needs no zero at its end)
            for p in 0..2 * log2 - 1 {
                let c = &t[first + (p >> shift) as usize];
                out[p as usize] = ones + c[0];
                ones += c[1];
            }
            out[2 * log2 as usize - 1] = ones;
        }
        out
    }

    /// What 16 zeros cost in a block of 4x4 of a larger one, by the contexts from `base` on.
    #[inline(always)]
    fn zeros(&self, base: usize, near: usize) -> f32 {
        const COUNT: [[f32; 3]; 4] = [[10.0, 5.0, 1.0], [8.0, 4.0, 4.0], [8.0, 4.0, 4.0], [0.0, 0.0, 16.0]];
        let (s, n) = (&self.significant[base..base + 3], &COUNT[near]);
        s[0][0] * n[0] + s[1][0] * n[1] + s[2][0] * n[2]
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
    /// What it is worth in bits to keep a step of what a coefficient says (not of the first one): texture
    /// that is there, where errors alone would rather have none.
    pub keep: f32,
    /// How much more than others the errors of the lowest frequencies count, those of means over 8x8 and more:
    /// in smooth areas they are seen.
    pub mean: f32,
    /// Several ways to choose the levels are followed.
    pub paths: bool,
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
        let side = 1usize << b.log2;
        let blocks = &SCANS.blocks[b.scan][b.log2 as usize - 2];
        let mut masks = [0; 64];
        let mut last = 0;
        for i in 0..side * side / 16 {
            let at = blocks[i].1 as usize * 4 * side + blocks[i].0 as usize * 4;
            masks[i] = mask_of(levels, at, side, b.scan);
            if masks[i] != 0 {
                last = i;
            }
        }
        hide_signs(c, levels, b, lambda, None, &masks, last);
        return dsp_count(levels);
    }
    n
}

fn dsp_count(levels: &[i16]) -> u32 {
    levels.iter().map(|l| (*l != 0) as u32).sum()
}

/// State while the levels of a block of 4x4 are chosen: what the next one costs depends on it.
#[derive(Clone, Copy, PartialEq)]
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

/// One way to choose the levels of a block of 4x4, as far as it has come.
#[derive(Clone, Copy)]
struct Path {
    run: Run,
    cost: f32,
    mask: u16,
    levels: [u16; 16],
    costs: [[f32; 2]; 16],
}

/// How many ways are followed at the same time.
const PATHS: usize = 4;

/// What [`choose`] remembers of a block, by its blocks of 4x4.
pub struct Work {
    /// What they cost, against nothing but zeros that cost nothing; and their flags.
    block_cost: [f32; 64],
    flags: [f32; 64],
    /// Of each level: its cost with all that belongs to it, and that of its significance.
    costs: [[[f32; 2]; 16]; 64],
    masks: [u16; 64],
    nears: [u8; 64],
}

impl Work {
    pub fn new() -> Box<Work> {
        Box::new(Work {
            block_cost: [0.0; 64],
            flags: [0.0; 64],
            costs: [[[0.0; 2]; 16]; 64],
            masks: [0; 64],
            nears: [0; 64],
        })
    }
}

/// Levels by rate and distortion. `c`: the coefficients. Returns how many levels are not 0, and what the
/// block costs in bits with what its errors are worth, against one without levels.
pub fn choose(c: &[i16], levels: &mut [i16], b: &Block, prices: &Prices, lambda: f32, work: &mut Work) -> (u32, f32) {
    dsp::wider!(
        choose_any(
            c: &[i16],
            levels: &mut [i16],
            b: &Block,
            prices: &Prices,
            lambda: f32,
            work: &mut Work,
        ) -> (u32, f32)
    )
}

#[inline(always)]
fn choose_any(c: &[i16], levels: &mut [i16], b: &Block, prices: &Prices, lambda: f32, work: &mut Work) -> (u32, f32) {
    let n = 1usize << b.log2;
    let (c, levels) = (&c[..n * n], &mut levels[..n * n]);
    let shift = dsp::quant_shift(b.qp, b.log2, b.depth);
    // the nearest levels, which are the largest to be looked at (not quite: those that are only just
    // nearer than the next smaller one never win)
    let count = dsp::quantise(c, levels, dsp::QUANT_SCALE[b.qp as usize % 6], (1 << shift) / 64 * 29, shift);
    if count == 0 {
        return (0, 0.0);
    }
    let to_steps = 1.0 / b.step();
    let weight = b.weight(lambda);
    let blocks = &SCANS.blocks[b.scan][b.log2 as usize - 2];
    let inside = &SCANS.inside[b.scan];
    let uv = b.chroma as usize;
    let corner = |i: usize| blocks[i].1 as usize * 4 * n + blocks[i].0 as usize * 4;
    let mut last = n * n / 16 - 1;
    while empty(levels, corner(last), n) {
        last -= 1;
    }
    let Work { block_cost, flags, costs, masks, nears } = work;
    let mut coded = [0u16; 9];
    let mut state = 1usize;
    for i in (0..=last).rev() {
        let (bx, by) = (blocks[i].0 as usize, blocks[i].1 as usize);
        let at = corner(i);
        let near = (coded[by] >> (bx + 1) & 1 | (coded[by + 1] >> bx & 1) << 1) as usize;
        (nears[i], masks[i]) = (near as u8, 0);
        let sub = &prices.sub_block[(near != 0) as usize + 2 * uv];
        let mut mask = mask_of(levels, at, n, b.scan);
        if mask == 0 && i > 0 {
            (flags[i], block_cost[i]) = (sub[0], sub[0]);
            continue;
        }
        let base = significance(b.log2, b.chroma, b.scan, i) - SIG_COEFF;
        let table = &SCANS.significant[b.scan][if b.log2 == 2 { 4 } else { near }];
        let small = b.log2 == 2;
        let context = |k: usize| if k == 0 && !small && i == 0 { 27 * uv } else { base + table[k] as usize };
        let mut sum = if small {
            (0..16).map(|k| prices.significant[context(k)][0]).sum::<f32>()
        } else {
            let all = prices.zeros(base, near);
            // (the first of all has a context of its own)
            if i == 0 {
                all + prices.significant[27 * uv][0] - prices.significant[base + table[0] as usize][0]
            } else {
                all
            }
        };
        let mut set = if i == 0 || b.chroma { 0 } else { 2 };
        if state == 0 {
            set += 1;
        }
        let g1: &[[f32; 2]; 4] = prices.greater1[set * 4 + 16 * uv..].first_chunk().expect("four");
        let g2 = &prices.greater2[set + 4 * uv];
        let mut run = Run { count: 0, state: 1, past_first: false, rice: 0 };
        let mut left = mask;
        let weight_of = |k: usize| {
            let low = i == 0 && b.mean > 0.0 && (inside[k] as usize >> 2).max(inside[k] as usize & 3) < n / 8;
            if low {
                weight * (1.0 + b.mean)
            } else {
                weight
            }
        };
        if b.paths && mask & mask.wrapping_sub(1) != 0 {
            // what is chosen changes what the levels after it cost: of the ways that leave different states
            // behind the cheapest ones are followed
            let start = Path { run, cost: 0.0, mask, levels: [0; 16], costs: [[0.0; 2]; 16] };
            let (mut paths, mut count) = ([start; PATHS], 1);
            while left != 0 {
                let k = 15 - left.leading_zeros() as usize;
                left &= !(1 << k);
                let p = at + (inside[k] as usize >> 2) * n + (inside[k] as usize & 3);
                let sig = &prices.significant[context(k)];
                let most = levels[p].unsigned_abs() as u32;
                let u = c[p].unsigned_abs() as f32 * to_steps;
                let keep = if at + k == 0 { 0.0 } else { b.keep };
                let weight = weight_of(k);
                let (from, many) = (paths, count);
                count = 0;
                for path in &from[..many] {
                    for l in (most.saturating_sub(2)..=most).rev() {
                        let mut new = *path;
                        if l == 0 {
                            new.mask &= !(1 << k);
                        } else {
                            let gain = (l as f32 - 2.0 * u) * l as f32 * weight - keep * u.min(l as f32);
                            let cost = gain + path.run.price(l, g1, g2) + sig[1] + 1.0;
                            new.costs[k] = [cost, sig[1]];
                            new.levels[k] = l as u16;
                            new.cost += cost - sig[0];
                            new.run.take(l);
                        }
                        // (one for each state)
                        let place = match paths[..count].iter().position(|q| q.run == new.run) {
                            Some(i) => i,
                            None if count < PATHS => {
                                count += 1;
                                paths[count - 1] = Path { cost: f32::MAX, ..new };
                                count - 1
                            }
                            None => (0..PATHS).fold(0, |w, i| if paths[i].cost > paths[w].cost { i } else { w }),
                        };
                        if new.cost < paths[place].cost {
                            paths[place] = new;
                        }
                    }
                }
            }
            let best = paths[1..count].iter().fold(&paths[0], |a, b| if b.cost < a.cost { b } else { a });
            let mut all = mask;
            while all != 0 {
                let k = all.trailing_zeros() as usize;
                all &= all - 1;
                let p = at + (inside[k] as usize >> 2) * n + (inside[k] as usize & 3);
                let l = best.levels[k] as i16;
                levels[p] = if c[p] < 0 { -l } else { l };
            }
            (run, mask, costs[i]) = (best.run, best.mask, best.costs);
            sum += best.cost;
        }
        while left != 0 {
            let k = 15 - left.leading_zeros() as usize;
            left &= !(1 << k);
            let p = at + (inside[k] as usize >> 2) * n + (inside[k] as usize & 3);
            let sig = &prices.significant[context(k)];
            let most = levels[p].unsigned_abs() as u32;
            let u = c[p].unsigned_abs() as f32 * to_steps;
            // against a level of 0: (u - l)^2 - u^2
            let keep = if at + k == 0 { 0.0 } else { b.keep };
            let weight = weight_of(k);
            let gain = |l: u32| (l as f32 - 2.0 * u) * l as f32 * weight - keep * u.min(l as f32);
            let one = |l: u32| gain(l) + run.price(l, g1, g2);
            let (mut best, mut l) = (one(most), most);
            // (one less is worse by this much, and a smaller level saves only a few bits)
            let more = u - most as f32 + 1.0;
            if most > 1 && (2.0 * more - 1.0) * weight + keep < 6.0 {
                let less = one(most - 1);
                if less < best {
                    (best, l) = (less, most - 1);
                }
            }
            best += sig[1] + 1.0;
            if most <= 2 && sig[0] <= best {
                levels[p] = 0;
                mask &= !(1 << k);
                continue;
            }
            run.take(l);
            levels[p] = if c[p] < 0 { -(l as i16) } else { l as i16 };
            costs[i][k] = [best, sig[1]];
            sum += best - sig[0];
        }
        if i > 0 {
            if mask == 1 {
                // (its significance follows from that of the block)
                sum -= costs[i][0][1];
                costs[i][0] = [costs[i][0][0] - costs[i][0][1], 0.0];
            }
            if mask == 0 || sum + sub[1] > sub[0] {
                if mask != 0 {
                    for r in 0..4 {
                        levels[at + r * n..at + r * n + 4].fill(0);
                    }
                }
                (flags[i], block_cost[i]) = (sub[0], sub[0]);
                // (the flags of greater levels begin as they would have)
                continue;
            }
            flags[i] = sub[1];
            sum += sub[1];
        }
        if mask != 0 {
            state = run.state;
            coded[by] |= 1 << bx;
        }
        masks[i] = mask;
        block_cost[i] = sum;
    }
    // where to end: all behind a last level is free, and so is its significance
    let prefixes = prices.prefixes(b.log2, b.chroma);
    let position = |axis: usize, v: usize| {
        let (prefix, _, bits) = last_code(v as u32);
        prefixes[axis][prefix as usize] + bits as f32
    };
    let mut total: f32 = block_cost[..=last].iter().sum();
    let (mut best, mut end) = (0.0, None);
    'search: for i in (0..=last).rev() {
        total -= flags[i];
        if masks[i] == 0 {
            if i == 0 {
                break;
            }
            continue;
        }
        let near = nears[i] as usize;
        let base = significance(b.log2, b.chroma, b.scan, i) - SIG_COEFF;
        let table = &SCANS.significant[b.scan][if b.log2 == 2 { 4 } else { near }];
        for k in (0..16).rev() {
            if masks[i] >> k & 1 == 0 {
                let ctx = if k == 0 && b.log2 > 2 && i == 0 { 27 * uv } else { base + table[k] as usize };
                total -= prices.significant[ctx][0];
                continue;
            }
            let q = inside[k] as usize;
            let level = levels[corner(i) + (q >> 2) * n + (q & 3)];
            let (x, y) = (blocks[i].0 as usize * 4 + (q & 3), blocks[i].1 as usize * 4 + (q >> 2));
            let (x, y) = if b.scan == 2 { (y, x) } else { (x, y) };
            let here = total - costs[i][k][1] + position(0, x) + position(1, y);
            if here < best || end.is_none() {
                (best, end) = (here, Some((i, k)));
            }
            if level.unsigned_abs() > 1 {
                break 'search;
            }
            total -= costs[i][k][0];
        }
    }
    let Some((end, k)) = end else {
        levels.fill(0);
        return (0, 0.0);
    };
    let mut count = 0;
    for i in 0..=last {
        let keep = match i.cmp(&end) {
            std::cmp::Ordering::Less => u16::MAX,
            std::cmp::Ordering::Equal => u16::MAX >> (15 - k),
            _ => 0,
        };
        let mut gone = masks[i] & !keep;
        masks[i] &= keep;
        count += masks[i].count_ones();
        while gone != 0 {
            let q = inside[gone.trailing_zeros() as usize] as usize;
            gone &= gone - 1;
            levels[corner(i) + (q >> 2) * n + (q & 3)] = 0;
        }
    }
    if b.hide && count > 1 {
        best += hide_signs(c, levels, b, lambda, Some(prices), masks, end);
        // (a level may have come or gone; all that matters is whether there is one)
    }
    (count, best)
}

/// Has a block of 4x4 no levels?
#[inline(always)]
fn empty(levels: &[i16], at: usize, n: usize) -> bool {
    let row = |r: usize| -> u64 {
        let v: &[i16; 4] = levels[at + r * n..].first_chunk().expect("four");
        v[0] as u16 as u64 | (v[1] as u16 as u64) << 16 | (v[2] as u16 as u64) << 32 | (v[3] as u16 as u64) << 48
    };
    row(0) | row(1) | row(2) | row(3) == 0
}

/// A bit for every level of a block of 4x4 that is not 0, in the order of the scan.
#[inline(always)]
fn mask_of(levels: &[i16], at: usize, n: usize, scan: usize) -> u16 {
    SCANS.ordered(scan, dsp::four_by_four(levels, at, n).1) as u16
}

/// Makes the sum of the levels of each block of 4x4 tell the sign of its first one, where that is hidden
/// (7.4.9.11): one level of it is changed where that costs least. Returns what it costs, less the bits of the
/// signs.
fn hide_signs(
    c: &[i16],
    levels: &mut [i16],
    b: &Block,
    lambda: f32,
    prices: Option<&Prices>,
    masks: &[u16; 64],
    last: usize,
) -> f32 {
    dsp::wider!(
        hide_any(
            c: &[i16],
            levels: &mut [i16],
            b: &Block,
            lambda: f32,
            prices: Option<&Prices>,
            masks: &[u16; 64],
            last: usize,
        ) -> f32
    )
}

#[inline(always)]
fn hide_any(
    c: &[i16],
    levels: &mut [i16],
    b: &Block,
    lambda: f32,
    prices: Option<&Prices>,
    masks: &[u16; 64],
    last: usize,
) -> f32 {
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
    // by level (3: and above), for one less and one more
    let bits = [[0.0, new], [-new, two], [-two, 0.8], [-0.8, 0.8]];
    let mut behind = false;
    let mut total = 0.0;
    for i in (0..=last).rev() {
        let mask = masks[i] as u32;
        if mask == 0 {
            continue;
        }
        let at = blocks[i].1 as usize * 4 * n + blocks[i].0 as usize * 4;
        let place = |k: usize| at + (inside[k] as usize >> 2) * n + (inside[k] as usize & 3);
        let (low, high) = (mask.trailing_zeros(), 31 - mask.leading_zeros());
        let top = if behind { 15 } else { high };
        behind = true;
        if high - low <= 3 {
            continue;
        }
        total -= 1.0;
        // the block with what its levels should have been, row by row
        let (mut l, mut u) = ([0u16; 16], [0f32; 16]);
        for r in 0..4 {
            let row: &[i16; 4] = levels[at + r * n..].first_chunk().expect("four");
            let from: &[i16; 4] = c[at + r * n..].first_chunk().expect("four");
            for x in 0..4 {
                l[r * 4 + x] = row[x].unsigned_abs();
                u[r * 4 + x] = from[x].unsigned_abs() as f32 * to_steps;
            }
        }
        let sum: u32 = l.iter().map(|l| *l as u32).sum();
        if (levels[place(low as usize)] < 0) as u32 == sum & 1 {
            continue;
        }
        // one more or one less, whatever is nearer to what it should be (the other way is more than a
        // step worse)
        let mut cost = [0f32; 16];
        let mut up = [false; 16];
        for i in 0..16 {
            let d = u[i] - l[i] as f32;
            up[i] = l[i] == 0 || d > 0.0;
            cost[i] = (1.0 - 2.0 * d.abs()) * weight;
        }
        for i in 0..16 {
            cost[i] += bits[l[i].min(3) as usize][up[i] as usize];
        }
        let mut best = (f32::MAX, 0, 0i16);
        for k in 0..=top {
            let i = inside[k as usize] as usize;
            if cost[i] >= best.0 || l[i] > 32000 {
                continue;
            }
            // is the sign told right then?
            let (p, to) = (place(k as usize), if up[i] { l[i] + 1 } else { l[i] - 1 });
            let after = if to == 0 { mask & !(1 << k) } else { mask | 1 << k };
            if after == 0 {
                continue;
            }
            let (low, high) = (after.trailing_zeros(), 31 - after.leading_zeros());
            let negative = if low == k { c[p] < 0 } else { levels[place(low as usize)] < 0 };
            if high - low > 3 && negative as u32 != (sum + 1) & 1 {
                continue;
            }
            best = (cost[i], p, if c[p] < 0 { -(to as i16) } else { to as i16 });
        }
        // (raising or lowering the largest is always possible)
        if best.0 < f32::MAX {
            levels[best.1] = best.2;
            total += best.0;
        }
    }
    total
}
