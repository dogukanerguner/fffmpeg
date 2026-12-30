//! Rate-distortion optimised quantisation: every coefficient chooses between the
//! two levels around its value, and the block chooses where its last coefficient is,
//! by squared error plus the estimated CABAC bits.
use super::px::*;
use super::transform::MAX_LEVEL;
use crate::cabac::{BinCosts, NUM_CTX};
use crate::syntax::{ABS_BASE, LAST_BASE, SIG_BASE};
use fffmpeg_h264::tables::{LAST_CTX_8X8, SIG_CTX_8X8};

/// Weight of one squared quantiser step of error against bits (in 1/256 bit):
/// `Qstep^2 / lambda`.
pub(crate) const WEIGHT: i64 = 2400;
/// What it costs that a block without a transform size of its own has levels at all, in 1/256
/// bit: its flag, and that the blocks after it expect more of them (measured: best).
const CODED: i32 = 1000;

/// Is `cat` a category of 8x8 blocks?
#[inline(always)]
pub(crate) fn is_8x8(cat: usize) -> bool {
    matches!(cat, 5 | 9 | 13)
}

/// Coding states of the levels of a block, last one first: nothing coded yet, one, two or
/// more levels of 1, and one, two, three or more larger levels. By state, the contexts of
/// "larger than 1" and of the bins after it, and the states after a 1 and a larger level.
pub(crate) static CTX1: [usize; 8] = [1, 2, 3, 4, 0, 0, 0, 0];
pub(crate) static CTX2: [usize; 8] = [5, 5, 5, 5, 6, 7, 8, 9];
static NEXT: [[u8; 8]; 2] = [[1, 2, 3, 3, 4, 5, 6, 7], [4, 4, 4, 4, 5, 6, 7, 7]];

/// The levels of a block with the least squared error plus lambda times their CABAC
/// bits (clause 7.3.5.3.3), by dynamic programming from the last coefficient to the first.
/// `mag(p)` is the magnitude at scan position `p` in units of `1 << shift`; the levels
/// go to `lev`. `coded` is what it costs that the block is coded at all. Returns whether
/// a level is left.
#[inline(always)]
pub fn trellis<const N: usize>(
    n: usize,
    mag: impl Fn(usize) -> u32,
    shift: u32,
    cat: usize,
    costs: &BinCosts,
    coded: i32,
    lev: &mut [u16; N],
) -> bool {
    let half = 1u32 << (shift - 1);
    let cost = |ctx: usize| costs[ctx % NUM_CTX].map(|c| c as i32);
    let eight = is_8x8(cat);
    let (sigb, lastb, absb) = (SIG_BASE[cat], LAST_BASE[cat], ABS_BASE[cat]);
    // Beyond the last level that rounding to nearest keeps everything is zero.
    let Some(top) = (0..n).rev().find(|&p| mag(p) + half >= 1 << shift) else { return false };
    let bin = |ctx: usize| cost(absb + if cat == 3 { ctx.min(8) } else { ctx });
    let one: [[i32; 2]; 8] = std::array::from_fn(|s| bin(CTX1[s]));
    let more: [[i32; 2]; 8] = std::array::from_fn(|s| bin(CTX2[s]));
    // Costs are relative to every level being the nearest one. No level above 40 becomes
    // zero, so that much is enough to say about it, and no sum comes near `FAR`.
    const MOST: i64 = 1 << 22;
    const FAR: i32 = 1 << 29;
    // The best way to every state, and by position where it came from and by which level: the
    // nearest less so much, or 2 for zero.
    let mut best = [FAR; 8];
    best[0] = 0;
    let mut way = [[0u8; 8]; N];
    // One past the highest state there is a way to.
    let mut states = 1;
    for p in (0..=top).rev() {
        let u = mag(p);
        let (sig, last) = if p + 1 < n {
            let (cs, cl) =
                if eight { (SIG_CTX_8X8[p.min(62)] as usize, LAST_CTX_8X8[p.min(62)] as usize) } else { (p, p) };
            (cost(sigb + cs), cost(lastb + cl))
        } else {
            ([0; 2], [0; 2])
        };
        let hi = ((u + half) >> shift).min(MAX_LEVEL as u32);
        let way = &mut way[p];
        if hi == 0 {
            for (s, (b, w)) in best.iter_mut().zip(way).enumerate().skip(1) {
                *b += sig[0];
                *w = s as u8 | 2 << 3;
            }
            continue;
        }
        let dist = |l: u32| -> i64 {
            let e = (u as i64 - ((l as i64) << shift)) >> (shift - 8);
            (e * e * WEIGHT) >> 16
        };
        let nearest = dist(hi);
        let from = best;
        let zero = (dist(0) - nearest).min(MOST) as i32;
        best[0] += zero;
        for (s, (b, w)) in best.iter_mut().zip(way.iter_mut()).enumerate().skip(1) {
            *b += zero + sig[0];
            *w = s as u8 | 2 << 3;
        }
        for less in 0..2 {
            let l = hi - less;
            if l == 0 {
                break;
            }
            let base = (dist(l) - nearest) as i32 + sig[1] + 256;
            let next = &NEXT[(l > 1) as usize];
            for s in 0..states {
                let bits = if l == 1 {
                    one[s][0]
                } else if l < 15 {
                    one[s][1] + (l as i32 - 2) * more[s][1] + more[s][0]
                } else {
                    one[s][1] + 13 * more[s][1] + 256 * (2 * (32 - (l as i32 - 14).leading_zeros() as i32) - 1)
                };
                let j = from[s] + base + last[(s == 0) as usize] + bits;
                let to = next[s] as usize;
                if j < best[to] {
                    best[to] = j;
                    way[to] = s as u8 | (less as u8) << 3;
                }
            }
        }
        states = if hi > 1 { 8 } else { (states + 1).min(if states > 4 { 8 } else { 4 }) };
    }
    let (mut s, mut j) = (0, best[0]);
    for (k, b) in best.iter().enumerate().skip(1) {
        if b + coded < j {
            (s, j) = (k, b + coded);
        }
    }
    if s == 0 {
        return false;
    }
    for p in 0..=top {
        // Before the last coefficient there is nothing.
        if s == 0 {
            break;
        }
        let w = way[p][s] as usize;
        if w >> 3 < 2 {
            lev[p] = (((mag(p) + half) >> shift).min(MAX_LEVEL as u32) - (w >> 3) as u32) as u16;
        }
        s = w & 7;
    }
    true
}

/// Quantise the coefficients `scan[first..]` of `coef` (raster order) in place: `mf` and
/// `shift` as for plain quantisation, `cat` the residual block category of the entropy coder.
/// Returns the number of non-zero levels.
pub fn quant_rdo<const N: usize>(
    coef: &mut [Coef; N],
    mf: &[u16; N],
    shift: u32,
    scan: &[u8; N],
    first: usize,
    cat: usize,
    costs: &BinCosts,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if super::pixel_avx2::available() {
        // SAFETY: the processor has the features.
        return unsafe { super::rdoq_avx2::quant_rdo(coef, mf, shift, scan, first, cat, costs) };
    }
    quant_with(coef, mf, shift, scan, first, cat, |mag, coded, lev| {
        trellis(N - first, |p| mag[scan[first + p] as usize % N], shift, cat, costs, coded, lev)
    })
}

/// [`quant_rdo`] with a choice of levels like [`trellis`], from the magnitudes in raster order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn quant_with<const N: usize>(
    coef: &mut [Coef; N],
    mf: &[u16; N],
    shift: u32,
    scan: &[u8; N],
    first: usize,
    cat: usize,
    choose: impl Fn(&[u32; N], i32, &mut [u16; N]) -> bool,
) -> u32 {
    let half = 1u32 << (shift - 1);
    // The magnitudes in units of `1 << shift`.
    let mut mag = [0u32; N];
    let mut top = 0;
    for i in 0..N {
        mag[i] = coef[i].unsigned_abs() as u32 * mf[i] as u32;
        top |= (mag[i] + half) * (i >= first) as u32;
    }
    // No level survives rounding to nearest: nothing to decide. (The coefficient that
    // is left out with `first` 1 is the one at raster position 0.)
    let dc = coef[0];
    if top >> shift == 0 {
        *coef = [0; N];
        if first != 0 {
            coef[0] = dc;
        }
        return 0;
    }
    let mut lev = [0u16; N];
    let coded = if is_8x8(cat) { 0 } else { CODED };
    let mut out = [0 as Coef; N];
    let mut nz = 0;
    if choose(&mag, coded, &mut lev) {
        for p in 0..N - first {
            let idx = scan[first + p] as usize % N;
            let l = lev[p] as Coef;
            nz += (l != 0) as u32;
            out[idx] = if coef[idx] < 0 { -l } else { l };
        }
    }
    if first != 0 {
        out[0] = dc;
    }
    *coef = out;
    nz
}

#[cfg(test)]
mod tests {
    use super::super::transform::{quant, quant_tables};
    use super::*;
    use fffmpeg_h264::tables::{ZIGZAG4, ZIGZAG8};

    /// The optimised levels never exceed rounding to nearest and never flip a sign.
    #[test]
    fn levels_stay_between_zero_and_nearest() {
        let t = quant_tables();
        let mut ctx = [0u8; crate::cabac::NUM_CTX];
        crate::cabac::init_states(&mut ctx, 1, 28);
        let mut seed = 99u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as i32
        };
        let ctx = crate::cabac::bin_costs(&ctx);
        for qp in [10usize, 24, 30, 41] {
            let (m, shift) = (qp % 6, 15 + qp as u32 / 6);
            for round in 0..300 {
                let amp = 1 + (round % 9) * 40;
                let mut c4 = [0 as Coef; 16];
                let mut c8 = [0 as Coef; 64];
                c4.iter_mut().for_each(|v| *v = (rnd() % (2 * amp + 1) - amp) as Coef);
                c8.iter_mut().for_each(|v| *v = (rnd() % (2 * amp + 1) - amp) as Coef);
                let (mut a, mut b) = (c4, c4);
                quant(&mut a, &t.mf4[m], 1 << (shift - 1), shift);
                quant_rdo(&mut b, &t.mf4[m], shift, &ZIGZAG4, 0, 2, &ctx);
                for i in 0..16 {
                    assert!(b[i].abs() <= a[i].abs() && (b[i] == 0 || (b[i] < 0) == (c4[i] < 0)), "qp {qp}");
                }
                let (mut a, mut b) = (c8, c8);
                quant(&mut a, &t.mf8[m], 1 << shift, shift + 1);
                quant_rdo(&mut b, &t.mf8[m], shift + 1, &ZIGZAG8, 0, 5, &ctx);
                for i in 0..64 {
                    assert!(b[i].abs() <= a[i].abs() && (b[i] == 0 || (b[i] < 0) == (c8[i] < 0)), "qp {qp}");
                }
                // AC only: the DC coefficient is not touched.
                let mut b = c4;
                quant_rdo(&mut b, &t.mf4[m], shift, &ZIGZAG4, 1, 4, &ctx);
                assert_eq!(b[0], c4[0]);
            }
        }
    }

    /// No other choice between the two levels next to every coefficient and zero is better,
    /// by the entropy coder's own count of the bits.
    #[test]
    fn the_trellis_finds_the_best_levels() {
        let mut seed = 7u32;
        let mut rnd = move |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) % n
        };
        const SHIFT: u32 = 16;
        for round in 0..3000 {
            let mut states = [0u8; crate::cabac::NUM_CTX];
            crate::cabac::init_states(&mut states, 1 + round % 3, rnd(52) as i32);
            let costs = crate::cabac::bin_costs(&states);
            // Chroma DC, a 4x4 block, its AC coefficients, an 8x8 block, and those of 4:4:4 Cb and Cr.
            let (cat, n) = [(3, 4), (2, 16), (1, 15), (5, 64), (8, 16), (7, 15), (9, 64), (12, 16), (11, 15), (13, 64)]
                [round % 10];
            let mut mag = [0u32; 64];
            let most = [1 << 17, 3 << 16, 40 << 16][rnd(3) as usize];
            for _ in 0..1 + rnd(6) {
                mag[rnd(n as u32).min(rnd(n as u32)) as usize] = rnd(most);
            }
            let coded = rnd(1500) as i32;
            let cost = |lev: &[i16]| -> i64 {
                let error = |(&l, &u): (&i16, &u32)| {
                    let e = (u as i64 - ((l as i64) << SHIFT)) >> (SHIFT - 8);
                    (e * e * WEIGHT) >> 16
                };
                let d: i64 = lev.iter().zip(&mag).map(error).sum();
                if lev.iter().all(|&l| l == 0) {
                    return d;
                }
                let mut c = crate::cabac::StaticCost { costs: &costs, bits: 0 };
                crate::syntax::cabac_block(&mut c, cat, lev);
                d + c.bits as i64 + coded as i64
            };
            let mut lev = [0u16; 64];
            trellis(n, |p| mag[p], SHIFT, cat, &costs, coded, &mut lev);
            #[cfg(target_arch = "x86_64")]
            if super::super::pixel_avx2::available() {
                let mut same = [0u16; 64];
                // SAFETY: the processor has the features.
                unsafe { super::super::rdoq_avx2::trellis(n, |p| mag[p], SHIFT, cat, &costs, coded, &mut same) };
                assert_eq!(lev, same, "round {round}");
            }
            let got = cost(&lev.map(|l| l as i16)[..n]);
            let used: Vec<usize> = (0..n).filter(|&p| mag[p] != 0).collect();
            for choice in 0..3usize.pow(used.len() as u32) {
                let (mut lev, mut rest) = ([0i16; 64], choice);
                for &p in &used {
                    let near = ((mag[p] + (1 << (SHIFT - 1))) >> SHIFT) as i16;
                    lev[p] = [near, (near - 1).max(0), 0][rest % 3];
                    rest /= 3;
                }
                assert!(got <= cost(&lev[..n]), "round {round}: {got}, {:?} is better", &lev[..n]);
            }
        }
    }
}
