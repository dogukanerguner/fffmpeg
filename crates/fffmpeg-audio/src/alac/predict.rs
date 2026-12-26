//! ALAC's adaptive predictor. The coefficients sent with a block are only the starting
//! point: after every sample, encoder and decoder both nudge them by the sign of the
//! error, oldest tap first, until the error is used up.
//!
//! `coefs` are kept oldest tap first (the reverse of the bitstream order), so that a block
//! of taps lines up with the samples in memory.

/// Fractional bits of the predictor coefficients.
pub(super) const SHIFT: u32 = 9;
/// Largest predictor order this encoder uses (the format allows 30).
pub(super) const MAX_ORDER: usize = 30;

/// Sign-extend the low `bits` bits.
#[inline(always)]
fn wrap(v: i32, bits: u32) -> i32 {
    let s = 32 - bits;
    (v << s) >> s
}

/// Prediction residual of `x` into `out` (same length), adapting `coefs` on the way.
/// `bits` is the width of the samples; differences are taken modulo that width.
pub(super) fn residual(x: &[i32], coefs: &mut [i32], bits: u32, out: &mut Vec<i32>) {
    let order = coefs.len();
    debug_assert!((1..=MAX_ORDER).contains(&order));
    out.clear();
    out.resize(x.len(), 0);
    let Some(&first) = x.first() else { return };
    out[0] = first;
    let warm = (order + 1).min(x.len());
    for i in 1..warm {
        out[i] = wrap(x[i].wrapping_sub(x[i - 1]), bits);
    }
    if warm < x.len() {
        match order {
            #[cfg(target_arch = "aarch64")]
            4 | 8 | 12 | 16 | 20 | 24 => simd::run(x, coefs, bits, out),
            #[cfg(target_arch = "x86_64")]
            4 | 8 | 12 | 16 | 20 | 24 if is_x86_feature_detected!("sse4.1") => simd::run(x, coefs, bits, out),
            _ => scalar(x, coefs, bits, out),
        }
    }
}

/// The reference form, for any order. `out` holds the warm-up already.
pub(super) fn scalar(x: &[i32], coefs: &mut [i32], bits: u32, out: &mut [i32]) {
    let order = coefs.len();
    for i in order + 1..x.len() {
        let base = x[i - order - 1];
        let hist = &x[i - order..i];
        let mut sum = 1i32 << (SHIFT - 1);
        for (&c, &s) in coefs.iter().zip(hist) {
            sum = sum.wrapping_add(c.wrapping_mul(s.wrapping_sub(base)));
        }
        let e = wrap(x[i].wrapping_sub(base).wrapping_sub(sum >> SHIFT), bits);
        out[i] = e;
        let sign = e.signum();
        let mut left = e;
        for (j, (c, &s)) in coefs.iter_mut().zip(hist).enumerate() {
            if left * sign <= 0 {
                break;
            }
            let d = base.wrapping_sub(s);
            let step = d.signum() * sign;
            *c -= step;
            left -= ((d * step) >> SHIFT) * (j as i32 + 1);
        }
    }
}

/// Four lanes of `i32`: the few operations the predictor needs.
#[cfg(target_arch = "aarch64")]
mod v4 {
    use core::arch::aarch64::*;
    pub type V = int32x4_t;
    // SAFETY (all functions): NEON is part of the aarch64 baseline; `load` / `store`
    // are given pointers to four readable / writable `i32`.
    #[inline(always)]
    pub unsafe fn load(p: *const i32) -> V {
        vld1q_s32(p)
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut i32, v: V) {
        vst1q_s32(p, v)
    }
    #[inline(always)]
    pub unsafe fn dup(v: i32) -> V {
        vdupq_n_s32(v)
    }
    #[inline(always)]
    pub unsafe fn add(a: V, b: V) -> V {
        vaddq_s32(a, b)
    }
    #[inline(always)]
    pub unsafe fn sub(a: V, b: V) -> V {
        vsubq_s32(a, b)
    }
    #[inline(always)]
    pub unsafe fn mul(a: V, b: V) -> V {
        vmulq_s32(a, b)
    }
    #[inline(always)]
    pub unsafe fn and(a: V, b: V) -> V {
        vandq_s32(a, b)
    }
    #[inline(always)]
    pub unsafe fn xor(a: V, b: V) -> V {
        veorq_s32(a, b)
    }
    #[inline(always)]
    pub unsafe fn abs(a: V) -> V {
        vabsq_s32(a)
    }
    /// All ones where `a > b`.
    #[inline(always)]
    pub unsafe fn gt(a: V, b: V) -> V {
        vreinterpretq_s32_u32(vcgtq_s32(a, b))
    }
    /// Arithmetic shift by the predictor's [`super::SHIFT`].
    #[inline(always)]
    pub unsafe fn sar(a: V) -> V {
        vshrq_n_s32::<{ super::SHIFT as i32 }>(a)
    }
    #[inline(always)]
    pub unsafe fn hsum(a: V) -> i32 {
        vaddvq_s32(a)
    }
    /// Lanes moved up by one / two, zeros shifted in.
    #[inline(always)]
    pub unsafe fn up1(a: V) -> V {
        vextq_s32::<3>(vdupq_n_s32(0), a)
    }
    #[inline(always)]
    pub unsafe fn up2(a: V) -> V {
        vextq_s32::<2>(vdupq_n_s32(0), a)
    }
    /// The last lane of `prev`, then the first three of `cur`.
    #[inline(always)]
    pub unsafe fn follow(prev: V, cur: V) -> V {
        vextq_s32::<3>(prev, cur)
    }
    /// The last lane in every lane.
    #[inline(always)]
    pub unsafe fn last(a: V) -> V {
        vdupq_laneq_s32::<3>(a)
    }
}

#[cfg(target_arch = "x86_64")]
mod v4 {
    use core::arch::x86_64::*;
    pub type V = __m128i;
    // SAFETY (all functions): only called from `simd::kernel`, which runs after SSE4.1 was
    // detected; `load` / `store` are given pointers to four readable / writable `i32`.
    #[inline(always)]
    pub unsafe fn load(p: *const i32) -> V {
        _mm_loadu_si128(p.cast())
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut i32, v: V) {
        _mm_storeu_si128(p.cast(), v)
    }
    #[inline(always)]
    pub unsafe fn dup(v: i32) -> V {
        _mm_set1_epi32(v)
    }
    #[inline(always)]
    pub unsafe fn add(a: V, b: V) -> V {
        _mm_add_epi32(a, b)
    }
    #[inline(always)]
    pub unsafe fn sub(a: V, b: V) -> V {
        _mm_sub_epi32(a, b)
    }
    #[inline(always)]
    pub unsafe fn mul(a: V, b: V) -> V {
        _mm_mullo_epi32(a, b)
    }
    #[inline(always)]
    pub unsafe fn and(a: V, b: V) -> V {
        _mm_and_si128(a, b)
    }
    #[inline(always)]
    pub unsafe fn xor(a: V, b: V) -> V {
        _mm_xor_si128(a, b)
    }
    #[inline(always)]
    pub unsafe fn abs(a: V) -> V {
        _mm_abs_epi32(a)
    }
    #[inline(always)]
    pub unsafe fn gt(a: V, b: V) -> V {
        _mm_cmpgt_epi32(a, b)
    }
    #[inline(always)]
    pub unsafe fn sar(a: V) -> V {
        _mm_srai_epi32::<{ super::SHIFT as i32 }>(a)
    }
    #[inline(always)]
    pub unsafe fn hsum(a: V) -> i32 {
        let b = _mm_add_epi32(a, _mm_unpackhi_epi64(a, a));
        _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32::<0b01>(b)))
    }
    #[inline(always)]
    pub unsafe fn up1(a: V) -> V {
        _mm_slli_si128::<4>(a)
    }
    #[inline(always)]
    pub unsafe fn up2(a: V) -> V {
        _mm_slli_si128::<8>(a)
    }
    #[inline(always)]
    pub unsafe fn follow(prev: V, cur: V) -> V {
        _mm_alignr_epi8::<12>(cur, prev)
    }
    #[inline(always)]
    pub unsafe fn last(a: V) -> V {
        _mm_shuffle_epi32::<0xff>(a)
    }
}

/// The same recursion without branches: the "until the error is used up" of the update is
/// a comparison of the error with the running sum of what the older taps took off it.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod simd {
    use super::v4::*;
    use super::{wrap, SHIFT};

    /// `coefs.len()` is a multiple of four up to 24; on x86-64 SSE4.1 has been detected.
    pub(super) fn run(x: &[i32], coefs: &mut [i32], bits: u32, out: &mut [i32]) {
        assert!(x.len() == out.len());
        // SAFETY: the block count matches the length of `coefs` (checked by the kernel),
        // and the instruction set was checked by the caller.
        unsafe {
            match coefs.len() {
                4 => kernel::<1>(x, coefs, bits, out),
                8 => kernel::<2>(x, coefs, bits, out),
                12 => kernel::<3>(x, coefs, bits, out),
                16 => kernel::<4>(x, coefs, bits, out),
                20 => kernel::<5>(x, coefs, bits, out),
                _ => kernel::<6>(x, coefs, bits, out),
            }
        }
    }

    /// # Safety
    /// On x86-64 the CPU must have SSE4.1.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1"))]
    #[allow(clippy::needless_range_loop)] // several arrays share the block index
    unsafe fn kernel<const B: usize>(x: &[i32], coefs: &mut [i32], bits: u32, out: &mut [i32]) {
        assert!(coefs.len() == 4 * B && x.len() == out.len());
        let order = 4 * B;
        let mut c = [dup(0); B];
        let mut weight = [dup(0); B];
        for b in 0..B {
            c[b] = load(coefs.as_ptr().add(4 * b));
            let w: [i32; 4] = std::array::from_fn(|i| (4 * b + i + 1) as i32);
            weight[b] = load(w.as_ptr());
        }
        let zero = dup(0);
        // rounds a shifted negative number down, like the arithmetic shift of the format
        let ceil = dup((1 << SHIFT) - 1);
        for i in order + 1..x.len() {
            // `i - order - 1 >= 0` and `i < x.len()`: all loads are inside `x`
            let p = x.as_ptr().add(i - order);
            let base = dup(*p.sub(1));
            let mut d = [zero; B];
            let mut sum = zero;
            for b in 0..B {
                d[b] = sub(base, load(p.add(4 * b)));
                sum = add(sum, mul(d[b], c[b]));
            }
            // the sum is over `base - s`, hence the sign
            let pred = (1i32 << (SHIFT - 1)).wrapping_sub(hsum(sum)) >> SHIFT;
            let e = wrap((*x.get_unchecked(i)).wrapping_sub(*p.sub(1)).wrapping_sub(pred), bits);
            *out.get_unchecked_mut(i) = e;
            let neg = dup(e >> 31);
            let size = dup(e.wrapping_abs());
            let up = and(neg, ceil);
            let mut used = zero;
            for b in 0..B {
                let t = mul(weight[b], sar(add(abs(d[b]), up)));
                let t = add(t, up1(t));
                let t = add(add(t, up2(t)), last(used));
                // what the taps before each lane took: the running sum moved up by one lane
                let active = gt(size, follow(used, t));
                used = t;
                // (d > 0) - (d < 0), times the sign of the error
                let sign = sub(gt(zero, d[b]), gt(d[b], zero));
                let step = sub(xor(sign, neg), neg);
                c[b] = sub(c[b], and(step, active));
            }
        }
        for b in 0..B {
            store(coefs.as_mut_ptr().add(4 * b), c[b]);
        }
    }
}
