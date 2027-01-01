//! Quantization that weighs what a coefficient costs against what it is good for.
use crate::cost::{token, Costs, TxCosts, END, ENERGY};
use fffmpeg_vp9::scan::{band, BAND_4X4, BAND_LARGE, SCANS};

/// Distortion and bits on one scale: squared error (in samples) times 2^18, and the cost in 1/256
/// bits times this.
#[derive(Clone, Copy, Debug)]
pub struct Lambda(pub u64);

/// What squared errors are multiplied by.
pub const DIST: u32 = 18;

impl Lambda {
    pub fn new(per_bit: f64) -> Lambda {
        Lambda((per_bit * 1024.0).round().max(1.0) as u64)
    }
    #[inline(always)]
    pub fn rate(self, bits: u32) -> u64 {
        self.0 * bits as u64
    }
}

/// A transform block after quantization.
#[derive(Clone, Copy, Default, Debug)]
pub struct Coded {
    /// Coefficients up to the last that is not zero.
    pub count: usize,
    /// In 1/256 bits.
    pub rate: u32,
    /// Squared error times 2^[`DIST`].
    pub dist: u64,
    /// The same without any coefficient.
    pub zero: u64,
}

/// The band of every coefficient in the order of coding: 4x4, larger.
static BANDS: [[u8; 1024]; 2] = {
    let mut t = [[5; 1024]; 2];
    let mut i = 0;
    while i < 21 {
        t[1][i] = BAND_LARGE[i];
        if i < 16 {
            t[0][i] = BAND_4X4[i];
        }
        i += 1;
    }
    t
};

/// Quantizers for a plane: of the first coefficient and the others.
#[derive(Clone, Copy, Debug)]
pub struct Quantizer {
    pub step: [i32; 2],
    /// 2^24 / step
    inverse: [u32; 2],
    /// The largest level whose coefficient has 16 bits.
    most: [u32; 2],
}

impl Quantizer {
    pub fn new(step: [i32; 2]) -> Quantizer {
        Quantizer { step, inverse: step.map(|s| ((1u32 << 24) / s as u32) + 1), most: step.map(|s| 32767 / s as u32) }
    }
}

/// Working memory of the quantizer.
pub struct Work {
    cache: [u8; 1024],
    pub levels: [i32; 1024],
}

impl Default for Work {
    fn default() -> Work {
        Work { cache: [0; 1024], levels: [0; 1024] }
    }
}

/// Quantizes the coefficients of a transform block (row by row) into `w.levels`, in the order of
/// coding. `ctx`: the context of the first.
pub fn quantize(
    w: &mut Work,
    coefs: &[i32],
    tx: usize,
    tx_type: usize,
    costs: &Costs,
    table: &TxCosts,
    ctx: usize,
    q: &Quantizer,
    lambda: Lambda,
    deep: bool,
) -> Coded {
    let n = 16 << (2 * tx);
    let coefs = &coefs[..n];
    // the scale of the coefficients is 8 times that of samples, with 32x32 4 times
    let large = (tx == 3) as u32;
    let dist = DIST - 6 + 2 * large;
    // (a level stands for a step, or half of one)
    let half = [q.step[0] >> (1 + large), q.step[1] >> (1 + large)];
    let mut energy = 0u64;
    let mut most = 0;
    for c in coefs {
        energy += (*c as i64 * *c as i64) as u64;
        most = most.max(c.unsigned_abs());
    }
    let zero = energy << dist;
    let none = Coded { count: 0, rate: table[0][ctx][1][END] as u32, dist: zero, zero };
    if (most as i32) <= half[1].min(half[0]) {
        return none;
    }
    let scan = SCANS[tx][tx_type];
    // the last that can be more than zero
    let Some(last) = (0..n).rev().find(|i| {
        let c = coefs[scan[*i].pos as usize & (n - 1)].abs();
        c > half[(*i > 0) as usize]
    }) else {
        return none;
    };
    let mut row = &table[0][ctx.min(5)];
    let mut check = 1;
    // the cost of all up to here less the error if they were zero, and at the best end so far
    let mut run = 0i64;
    let mut best = lambda.rate(none.rate) as i64;
    let mut found = (none.rate, 0i64, 0usize);
    let mut rate = 0u32;
    let mut gain = 0i64;
    let cache = &mut w.cache;
    let levels = &mut w.levels;
    let bands = if tx == 0 { &BANDS[0] } else { &BANDS[1] };
    // (the masks only tell the compiler what holds anyway)
    let scan_here = &scan[..=last];
    for (i, e) in scan_here.iter().enumerate() {
        let pos = e.pos as usize & (n - 1);
        if i > 0 {
            let ctx = (1 + cache[e.near[0] as usize & 1023] + cache[e.near[1] as usize & 1023]) as usize >> 1;
            row = &table[bands[i & 1023] as usize][ctx.min(5)];
            // the block may end behind a coefficient that is not zero
            if check == 1 {
                let end = row[1][END] as u32;
                let j = run + lambda.rate(end) as i64;
                if j < best {
                    best = j;
                    found = (rate + end, gain, i);
                }
            }
        }
        let k = (i > 0) as usize;
        let c = coefs[pos];
        let m = c.unsigned_abs();
        let costs_here = &row[check];
        let zero_rate = costs_here[0] as u32;
        let zero_cost = lambda.rate(zero_rate) as i64;
        if m as i32 > half[k] {
            let step = q.step[k] as u32;
            let scaled = (m as u64) << large;
            let of = |v: u32, t: usize, extra: u32| {
                let r = costs_here[t] as u32 + extra;
                let d = m as i64 - (v as i64 * step as i64 >> large);
                // (d squared less m squared)
                let g = ((d - m as i64) * (d + m as i64)) << dist;
                (lambda.rate(r) as i64 + g, r, g, v)
            };
            let one = if scaled * 2 < step as u64 * 3 {
                // (what follows a one is the sign)
                of(1, 1, 256)
            } else {
                // rounded to the nearest, or the next smaller one where that was upwards
                let x = ((scaled + (step >> 1) as u64) * q.inverse[k] as u64 >> 24) as u32;
                let x = if deep { x } else { x.min(q.most[k] << large) };
                let mut one = of(x, token(x), costs.levels.of(x));
                if x as u64 * step as u64 > scaled {
                    let two = of(x - 1, token(x - 1), costs.levels.of(x - 1));
                    if two.0 < one.0 {
                        one = two;
                    }
                }
                one
            };
            let (j, r, g, v) = one;
            if j < zero_cost {
                run += j;
                rate += r;
                gain += g;
                levels[i & 1023] = if c < 0 { -(v as i32) } else { v as i32 };
                cache[pos] = ENERGY[token(v)];
                check = 1;
                continue;
            }
        }
        run += zero_cost;
        rate += zero_rate;
        levels[i & 1023] = 0;
        cache[pos] = 0;
        check = 0;
    }
    if last + 1 < n {
        let e = &scan[last + 1];
        let ctx = (1 + cache[e.near[0] as usize & 1023] + cache[e.near[1] as usize & 1023]) as usize >> 1;
        let end = table[band(tx, last + 1)][ctx.min(5)][1][END] as u32;
        if check == 1 && run + (lambda.rate(end) as i64) < best {
            found = (rate + end, gain, last + 1);
        }
    } else if check == 1 && run < best {
        // (a full block has no end)
        found = (rate, gain, n);
    }
    let (rate, gain, count) = found;
    Coded { count, rate, dist: (zero as i64 + gain).max(0) as u64, zero }
}

/// Without any loss: the coefficients of the lossless transform, which are multiples of the step.
pub fn exact(w: &mut Work, coefs: &[i32], costs: &Costs, table: &TxCosts, ctx: usize) -> Coded {
    let scan = SCANS[0][0];
    let level = |i: usize| coefs[scan[i].pos as usize & 15] / 4;
    let count = (0..16).rev().find(|i| level(*i) != 0).map_or(0, |i| i + 1);
    let (mut ctx, mut check, mut rate) = (ctx, 1, 0);
    for i in 0..=count.min(15) {
        let e = &scan[i];
        if i > 0 {
            ctx = (1 + w.cache[e.near[0] as usize & 15] + w.cache[e.near[1] as usize & 15]) as usize >> 1;
        }
        let row = &table[band(0, i)][ctx.min(5)][check];
        if i == count {
            rate += row[END] as u32;
            break;
        }
        let v = level(i);
        let t = token(v.unsigned_abs());
        rate += row[t] as u32 + if v != 0 { costs.levels.of(v.unsigned_abs()) } else { 0 };
        w.levels[i] = v;
        w.cache[e.pos as usize & 15] = ENERGY[t];
        check = (v != 0) as usize;
    }
    let zero = coefs[..16].iter().map(|c| (*c as i64 * *c as i64) as u64).sum::<u64>() << (DIST - 4);
    Coded { count, rate, dist: 0, zero }
}

/// The coefficients the decoder gets from levels: column by column into `out`, and how many rows and
/// columns they need.
#[inline]
pub fn dequantize(levels: &[i32], tx: usize, tx_type: usize, q: &Quantizer, out: &mut [i32; 1024]) -> (usize, usize) {
    let scan = SCANS[tx][tx_type];
    let log2 = 2 + tx;
    let mask = (1 << log2) - 1;
    let (mut rows, mut cols) = (0, 0);
    for (i, v) in levels.iter().enumerate() {
        if *v != 0 {
            let pos = scan[i].pos as usize;
            let (r, c) = (pos >> log2, pos & mask);
            rows |= r;
            cols |= c;
            let m = (v.unsigned_abs() as i64 * q.step[(i > 0) as usize] as i64) as i32 >> (tx == 3) as u32;
            out[(c << log2 | r) & 1023] = if *v < 0 { -m } else { m };
        }
    }
    ((rows + 1).next_power_of_two(), (cols + 1).next_power_of_two())
}
