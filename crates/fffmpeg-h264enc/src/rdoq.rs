//! Rate-distortion optimised quantisation: every coefficient chooses between the
//! two levels around its value, and the block chooses where its last coefficient is,
//! by squared error plus the estimated CABAC bits.
use crate::cabac::{bin_cost, States};
use crate::syntax::{ABS_BASE, LAST_BASE, SIG_BASE};
use crate::transform::MAX_LEVEL;
use fffmpeg_h264::tables::{LAST_CTX_8X8, SIG_CTX_8X8};

/// Quantise the coefficients `scan[first..]` of `coef` (raster order) in place:
/// `mf` and `shift` as for plain quantisation, `cat` the residual block category of
/// the entropy coder, `k256` the weight of one squared quantiser step of error in
/// 1/256 bit. Returns the number of non-zero levels.
#[allow(clippy::too_many_arguments)]
pub fn quant_rdo(
    coef: &mut [i16],
    mf: &[u16],
    shift: u32,
    scan: &[u8],
    first: usize,
    cat: usize,
    ctx: &States,
    k256: u32,
) -> u32 {
    let n = scan.len() - first;
    let (sigb, lastb, absb) = (SIG_BASE[cat], LAST_BASE[cat], ABS_BASE[cat]);
    let half = 1u32 << (shift - 1);
    let mut lev = [0u16; 64];
    // Cost of a zero (distortion only), cost of the chosen level (distortion, its bits
    // and "not the last"), and what being the last one changes.
    let mut jz = [0u32; 65];
    let mut jk = [0u32; 64];
    let mut lastd = [0i32; 64];
    let mut any = false;
    let c1 = [bin_cost(ctx, absb + 1, 0), bin_cost(ctx, absb + 1, 1)];
    let c2 = [bin_cost(ctx, absb + 5, 0), bin_cost(ctx, absb + 5, 1)];
    for p in 0..n {
        let idx = scan[first + p] as usize;
        let u = coef[idx].unsigned_abs() as u32 * mf[idx] as u32;
        let dist = |l: u32| -> u32 {
            let e = (u as i64 - ((l as i64) << shift)) >> (shift - 8);
            (((e * e) as u64 * k256 as u64) >> 16).min(u32::MAX as u64 / 4) as u32
        };
        let d0 = dist(0);
        jz[p] = d0;
        let coded = p + 1 < n;
        let (cs, cl) = if cat == 5 {
            (sigb + SIG_CTX_8X8[p.min(62)] as usize, lastb + LAST_CTX_8X8[p.min(62)] as usize)
        } else {
            (sigb + p.min(14), lastb + p.min(14))
        };
        let s0 = if coded { bin_cost(ctx, cs, 0) } else { 0 };
        let hi = ((u + half) >> shift).min(MAX_LEVEL as u32);
        if hi == 0 {
            jk[p] = d0 + s0;
            continue;
        }
        let s1 = if coded { bin_cost(ctx, cs, 1) + bin_cost(ctx, cl, 0) } else { 0 };
        let mut best = (d0 + s0, 0u32);
        for l in [hi, hi - 1] {
            if l == 0 {
                break;
            }
            let mag = if l == 1 {
                c1[0]
            } else if l < 15 {
                c1[1] + (l - 2) * c2[1] + c2[0]
            } else {
                c1[1] + 13 * c2[1] + 256 * (2 * (32 - (l - 14).leading_zeros()) - 1)
            };
            let j = dist(l).saturating_add(s1 + mag + 256);
            if j < best.0 {
                best = (j, l);
            }
        }
        lev[p] = best.1 as u16;
        jk[p] = best.0;
        if best.1 != 0 {
            any = true;
            lastd[p] = if coded { bin_cost(ctx, cl, 1) as i32 - bin_cost(ctx, cl, 0) as i32 } else { 0 };
        }
    }
    let mut last = None;
    if any {
        // tail[p]: distortion of zeroing everything from `p` on.
        let mut tail = [0u64; 65];
        for p in (0..n).rev() {
            tail[p] = tail[p + 1] + jz[p] as u64;
        }
        let mut best = tail[0];
        let mut prefix = 0u64;
        for p in 0..n {
            if lev[p] != 0 {
                let total = (prefix + jk[p] as u64 + tail[p + 1]).saturating_add_signed(lastd[p] as i64);
                if total < best {
                    best = total;
                    last = Some(p);
                }
            }
            prefix += jk[p] as u64;
        }
    }
    let mut nz = 0;
    for p in 0..n {
        let idx = scan[first + p] as usize;
        let l = if last.is_some_and(|b| p <= b) { lev[p] as i16 } else { 0 };
        nz += (l != 0) as u32;
        coef[idx] = if coef[idx] < 0 { -l } else { l };
    }
    nz
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::{quant, quant_tables};
    use fffmpeg_h264::tables::{ZIGZAG4, ZIGZAG8};

    /// The optimised levels never exceed rounding to nearest and never flip a sign;
    /// with a large distortion weight they are rounding to nearest but for near ties.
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
        let (mut total, mut differ) = (0u32, 0u32);
        for qp in [10usize, 24, 30, 41] {
            let (m, shift) = (qp % 6, 15 + qp as u32 / 6);
            for round in 0..300 {
                let amp = 1 + (round % 9) * 40;
                let mut c4 = [0i16; 16];
                let mut c8 = [0i16; 64];
                c4.iter_mut().for_each(|v| *v = (rnd() % (2 * amp + 1) - amp) as i16);
                c8.iter_mut().for_each(|v| *v = (rnd() % (2 * amp + 1) - amp) as i16);
                for huge in [false, true] {
                    let k = if huge { 1 << 20 } else { 1900 };
                    let (mut a, mut b) = (c4, c4);
                    quant(&mut a, &t.mf4[m], 1 << (shift - 1), shift);
                    quant_rdo(&mut b, &t.mf4[m], shift, &ZIGZAG4, 0, 2, &ctx, k);
                    for i in 0..16 {
                        assert!(b[i].abs() <= a[i].abs() && (b[i] == 0 || (b[i] < 0) == (c4[i] < 0)), "qp {qp}");
                        total += huge as u32;
                        differ += (huge && a[i] != b[i]) as u32;
                    }
                    let (mut a, mut b) = (c8, c8);
                    quant(&mut a, &t.mf8[m], 1 << shift, shift + 1);
                    quant_rdo(&mut b, &t.mf8[m], shift + 1, &ZIGZAG8, 0, 5, &ctx, k);
                    for i in 0..64 {
                        assert!(b[i].abs() <= a[i].abs() && (b[i] == 0 || (b[i] < 0) == (c8[i] < 0)), "qp {qp}");
                        total += huge as u32;
                        differ += (huge && a[i] != b[i]) as u32;
                    }
                    // AC only: the DC coefficient is not touched.
                    let mut b = c4;
                    quant_rdo(&mut b, &t.mf4[m], shift, &ZIGZAG4, 1, 4, &ctx, k);
                    assert_eq!(b[0], c4[0]);
                }
            }
        }
        assert!(differ * 50 < total, "{differ} of {total} levels differ from rounding to nearest");
    }
}
