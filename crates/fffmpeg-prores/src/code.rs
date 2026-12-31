//! Quantisation of a slice and its codewords, and an estimate of their size.
use crate::bits::BitWriter;
use crate::simd;
use crate::vlc::{fold, pair_after, Book, DC, FIRST_DC, FIRST_PAIR, LEVEL, RUN};

/// Coefficients of the largest component of a slice.
pub const MOST: usize = 64 * 32;

/// How the coefficients of a component are divided, for one quantiser.
pub struct Quantiser {
    /// Step size, by the order in which the coefficients are coded.
    pub steps: [u16; 64],
    /// 2^(16 + shift) / step, and what is added to a value before.
    pub recip: [u16; 64],
    pub bias: [u16; 64],
    pub shift: u32,
}

/// `quantization_index` to `qScale` (table 15).
pub fn scale_of(index: u8) -> u32 {
    let q = u32::from(index);
    if q <= 128 {
        q
    } else {
        128 + 4 * (q - 128)
    }
}

impl Quantiser {
    /// `weights` in the order of the coefficients. `round` is what a coefficient needs of the
    /// next step to be rounded up to it, less one: 0.5 is to the nearest.
    pub fn new(weights: &[u8; 64], scale: u32, round: f32) -> Quantiser {
        let steps: [u16; 64] = weights.map(|w| (u32::from(w) * scale).min(32767) as u16);
        let least = u32::from(steps.iter().copied().min().unwrap_or(1).max(2));
        // as many bits as fit
        let shift = least.ilog2() - u32::from(least.is_power_of_two());
        let recip = steps.map(|s| ((1u32 << (16 + shift)) as f32 / f32::from(s.max(2))).round().min(65535.0) as u16);
        let mut bias = steps.map(|s| (f32::from(s) * round).round() as u16);
        bias[0] = steps[0] / 2;
        Quantiser { steps, recip, bias, shift }
    }
}

/// A codeword, five bits of length below it.
type Packed = u32;

/// Longest run and largest level less one that have their codewords in a table.
const TABLE: usize = 64;

struct Codes {
    runs: [[Packed; TABLE]; 8],
    levels: [[Packed; TABLE]; 8],
}

const fn packed(b: &Book) -> [Packed; TABLE] {
    let mut out = [0; TABLE];
    let mut n = 0;
    while n < TABLE {
        let (code, len) = b.code(n as u32);
        out[n] = code << 5 | len;
        n += 1;
    }
    out
}

static CODES: std::sync::LazyLock<Codes> =
    std::sync::LazyLock::new(|| Codes { runs: RUN.each_ref().map(packed), levels: LEVEL.each_ref().map(packed) });

#[inline(always)]
fn code(table: &[[Packed; TABLE]; 8], books: &[Book; 8], book: usize, n: usize) -> (u32, u32) {
    match table[book & 7].get(n) {
        Some(p) => (p >> 5, p & 31),
        None => books[book & 7].code(n as u32),
    }
}

/// Quantise the coefficients of a component (in the order they are coded, a multiple of 64)
/// and write them. Returns the bytes written.
#[inline(always)]
pub fn write(coeffs: &[i16], q: &Quantiser, w: &mut BitWriter) -> usize {
    let start = w.data.len();
    let blocks = coeffs.len() / 64;
    let mut levels = [0i16; MOST];
    let levels = &mut levels[..blocks * 64];
    simd::quantise(coeffs, q, levels);

    let mut last = i32::from(levels[0]);
    let (c, len) = FIRST_DC.code(fold(last));
    w.put(c, len);
    let mut before = 3i32;
    for &v in &levels[1..blocks] {
        let d = i32::from(v) - last;
        last = i32::from(v);
        let (c, len) = DC[before.unsigned_abs().min(3) as usize].code(fold(if before < 0 { -d } else { d }));
        w.put(c, len);
        before = d;
    }

    let codes = &*CODES;
    let mut pair = FIRST_PAIR;
    let mut next = blocks;
    for (i, part) in levels.as_chunks::<64>().0.iter().enumerate() {
        let mut there = simd::not_zero(part);
        if i == 0 {
            // (32 blocks at most)
            there &= !0 << blocks;
        }
        while there != 0 {
            let k = there.trailing_zeros() as usize;
            there &= there - 1;
            let level = part[k & 63];
            let run = i * 64 + k - next;
            next = i * 64 + k + 1;
            let size = usize::from(level.unsigned_abs()) - 1;
            let sign = u32::from(level as u16 >> 15);
            let (a, a_len) = code(&codes.runs, &RUN, pair >> 3, run);
            let (b, b_len) = code(&codes.levels, &LEVEL, pair & 7, size);
            if a_len + b_len < 32 {
                w.put((a << b_len | b) << 1 | sign, a_len + b_len + 1);
            } else {
                w.put(a, a_len);
                w.put(b, b_len);
                w.put(sign, 1);
            }
            pair = pair_after(run as i32, size as i32);
        }
    }
    w.align();
    w.data.len() - start
}

/// Bits that [`write`] will take, more or less.
#[inline(always)]
pub fn estimate(coeffs: &[i16], q: &Quantiser) -> f32 {
    let blocks = coeffs.len() / 64;
    let (count, digits) = simd::measure(&coeffs[blocks..], q, blocks);
    let step = i32::from(q.steps[0]);
    let mut last = 0;
    let dc: u32 = coeffs[..blocks]
        .iter()
        .map(|&v| {
            let v = (i32::from(v) + (step >> 1)).div_euclid(step.max(1));
            let d = (v - last).unsigned_abs();
            last = v;
            2 * (32 - d.leading_zeros()) + 1
        })
        .sum();
    let (count, digits) = (count as f32, digits as f32);
    let places = (coeffs.len() - blocks) as f32;
    let runs = if count > 0.0 { count * (places / count).log2() } else { 0.0 };
    let [a, b, c, d, e] = ESTIMATE;
    (a * digits + b * count + c * runs + d * dc as f32 + e * blocks as f32).max(8.0)
}

/// Weights of [`estimate`], fitted to the sizes of coded slices: the binary digits of the
/// levels, the number of the levels, their entropy as places, the differences of the DC
/// coefficients, and the blocks. (130,000 components of slices: 5.5 % off, 0.2 % together.)
const ESTIMATE: [f32; 5] = [1.815, 1.478, 0.727, 0.154, 2.4];
