//! [`super::rdoq`] with AVX2: all coding states at once.
use super::px::*;
use super::rdoq::{is_8x8, quant_with, CTX1, CTX2, WEIGHT};
use super::transform::MAX_LEVEL;
use crate::cabac::{BinCosts, NUM_CTX};
use crate::syntax::{ABS_BASE, LAST_BASE, SIG_BASE};
use fffmpeg_h264::tables::{LAST_CTX_8X8, SIG_CTX_8X8};
use std::arch::x86_64::*;

/// `super::rdoq::quant_rdo`.
///
/// # Safety
/// [`super::pixel_avx2::available`] must hold.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub unsafe fn quant_rdo<const N: usize>(
    coef: &mut [Coef; N],
    mf: &[u16; N],
    shift: u32,
    scan: &[u8; N],
    first: usize,
    cat: usize,
    costs: &BinCosts,
) -> u32 {
    quant_with(coef, mf, shift, scan, first, cat, |mag, coded, lev| {
        // SAFETY: the caller vouches for the features.
        unsafe { trellis(N - first, |p| mag[scan[first + p] as usize % N], shift, cat, costs, coded, lev) }
    })
}

/// `super::rdoq::trellis`: the same levels, also where several choices cost the same.
///
/// # Safety
/// [`super::pixel_avx2::available`] must hold.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub unsafe fn trellis<const N: usize>(
    n: usize,
    mag: impl Fn(usize) -> u32,
    shift: u32,
    cat: usize,
    costs: &BinCosts,
    coded: i32,
    lev: &mut [u16; N],
) -> bool {
    assert!(n <= N);
    let half = 1u32 << (shift - 1);
    let cost = |ctx: usize| costs[ctx % NUM_CTX].map(|c| c as i32);
    let eight = is_8x8(cat);
    let (sigb, lastb, absb) = (SIG_BASE[cat], LAST_BASE[cat], ABS_BASE[cat]);
    let Some(top) = (0..n).rev().find(|&p| mag(p) + half >= 1 << shift) else { return false };
    // SAFETY: an array of eight `i32` is as large as a register.
    let load = |a: [i32; 8]| unsafe { _mm256_loadu_si256(a.as_ptr() as *const __m256i) };
    let bins = |ctx: &[usize; 8], bin: usize| {
        load(std::array::from_fn(|s| cost(absb + if cat == 3 { ctx[s].min(8) } else { ctx[s] })[bin]))
    };
    let one = [bins(&CTX1, 0), bins(&CTX1, 1)];
    let more = [bins(&CTX2, 0), bins(&CTX2, 1)];
    const MOST: i64 = 1 << 22;
    const FAR: i32 = 1 << 29;
    let far = _mm256_set1_epi32(FAR);
    let me = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let stay = _mm256_or_si256(me, _mm256_set1_epi32(2 << 3));
    // `v` in the states in which something is coded already, and `first` in the other one.
    let states = |first: i32, v: i32| _mm256_blend_epi32::<1>(_mm256_set1_epi32(v), _mm256_set1_epi32(first));
    let lower = |a: __m256i, b: __m256i| _mm256_cmpgt_epi32(a, b);
    let mut best = _mm256_blend_epi32::<1>(far, _mm256_setzero_si256());
    let mut way = [stay; N];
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
        if hi == 0 {
            best = _mm256_add_epi32(best, states(0, sig[0]));
            continue;
        }
        let dist = |l: u32| -> i64 {
            let e = (u as i64 - ((l as i64) << shift)) >> (shift - 8);
            (e * e * WEIGHT) >> 16
        };
        let nearest = dist(hi);
        let from = best;
        let zero = (dist(0) - nearest).min(MOST) as i32;
        best = _mm256_add_epi32(best, states(zero, zero + sig[0]));
        let mut w = stay;
        for less in 0..2 {
            let l = hi - less;
            if l == 0 {
                break;
            }
            let base = (dist(l) - nearest) as i32 + sig[1] + 256;
            let mut c = _mm256_add_epi32(from, states(base + last[1], base + last[0]));
            let mut v = _mm256_or_si256(me, _mm256_set1_epi32((less << 3) as i32));
            if l == 1 {
                c = _mm256_add_epi32(c, one[0]);
                // 2 and 3 meet in 3, the others go up one, or stay from 4 on.
                let t = _mm256_shuffle_epi32::<0b10_11_00_01>(c);
                let m = _mm256_blend_epi32::<0b0000_0100>(_mm256_setzero_si256(), lower(c, t));
                c = _mm256_blendv_epi8(c, t, m);
                v = _mm256_blendv_epi8(v, _mm256_shuffle_epi32::<0b10_11_00_01>(v), m);
                let to = _mm256_setr_epi32(0, 0, 1, 2, 4, 5, 6, 7);
                c = _mm256_blend_epi32::<1>(_mm256_permutevar8x32_epi32(c, to), far);
                v = _mm256_permutevar8x32_epi32(v, to);
            } else {
                c = _mm256_add_epi32(c, one[1]);
                if l < 15 {
                    let k = _mm256_set1_epi32(l as i32 - 2);
                    c = _mm256_add_epi32(c, _mm256_add_epi32(more[0], _mm256_mullo_epi32(more[1], k)));
                } else {
                    let rest = 256 * (2 * (32 - (l as i32 - 14).leading_zeros() as i32) - 1);
                    let all = _mm256_mullo_epi32(more[1], _mm256_set1_epi32(13));
                    c = _mm256_add_epi32(c, _mm256_add_epi32(all, _mm256_set1_epi32(rest)));
                }
                // 0 to 3 meet in 4, and 6 and 7 in 7.
                let t = _mm256_shuffle_epi32::<0b10_11_00_01>(c);
                let m = _mm256_blend_epi32::<0b0100_0101>(_mm256_setzero_si256(), lower(c, t));
                c = _mm256_blendv_epi8(c, t, m);
                v = _mm256_blendv_epi8(v, _mm256_shuffle_epi32::<0b10_11_00_01>(v), m);
                let t = _mm256_shuffle_epi32::<0b01_00_11_10>(c);
                let m = _mm256_blend_epi32::<0b0000_0001>(_mm256_setzero_si256(), lower(c, t));
                c = _mm256_blendv_epi8(c, t, m);
                v = _mm256_blendv_epi8(v, _mm256_shuffle_epi32::<0b01_00_11_10>(v), m);
                let to = _mm256_setr_epi32(0, 0, 0, 0, 0, 4, 5, 6);
                c = _mm256_blend_epi32::<0x0f>(_mm256_permutevar8x32_epi32(c, to), far);
                v = _mm256_permutevar8x32_epi32(v, to);
            }
            let m = lower(best, c);
            best = _mm256_blendv_epi8(best, c, m);
            w = _mm256_blendv_epi8(w, v, m);
        }
        way[p] = w;
    }
    let mut ends = [0i32; 8];
    // SAFETY: as above.
    unsafe { _mm256_storeu_si256(ends.as_mut_ptr() as *mut __m256i, best) };
    let (mut s, mut j) = (0, ends[0]);
    for (k, b) in ends.iter().enumerate().skip(1) {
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
        // SAFETY: a register is eight `i32`, and `s` is below 8.
        let w = unsafe { *(&raw const way[p]).cast::<i32>().add(s & 7) } as usize;
        if w >> 3 < 2 {
            lev[p] = (((mag(p) + half) >> shift).min(MAX_LEVEL as u32) - (w >> 3) as u32) as u16;
        }
        s = w & 7;
    }
    true
}
