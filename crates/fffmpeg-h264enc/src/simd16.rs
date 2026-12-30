//! Pixel kernels for 16-bit samples of 10 bits, written once in terms of vectors of 16-bit
//! lanes ([`Lanes`]) for NEON and AVX2. x86-64 processors without AVX2 run the portable
//! reference. Bit-exact with `pixel::scalar`.
use super::frame::Plane;
use super::pixel::{scalar, Edge};
use super::px::*;

/// Vectors of `L` signed 16-bit lanes, in groups of eight: what moves lanes stays within a
/// group.
///
/// # Safety
/// Every function requires that the processor has the instructions of the implementation;
/// `load` and `store` that the pointer is valid for `L` lanes.
pub trait Lanes {
    const L: usize;
    type V: Copy;
    /// Sums, in 32-bit lanes.
    type D: Copy;
    unsafe fn load(p: *const u16) -> Self::V;
    unsafe fn store(p: *mut u16, v: Self::V);
    unsafe fn all(v: i16) -> Self::V;
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn abs(a: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn min(a: Self::V, b: Self::V) -> Self::V;
    /// Rounded average (of values that are not negative).
    unsafe fn avg(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sra5(a: Self::V) -> Self::V;
    /// The even (`HI`: odd) lanes of `a`, interleaved with those of `b`.
    unsafe fn trn16<const HI: bool>(a: Self::V, b: Self::V) -> Self::V;
    /// The same with pairs of lanes.
    unsafe fn trn32<const HI: bool>(a: Self::V, b: Self::V) -> Self::V;
    /// The same with halves of the groups.
    unsafe fn trn64<const HI: bool>(a: Self::V, b: Self::V) -> Self::V;
    /// Products, added up in pairs.
    unsafe fn dot(a: Self::V, b: Self::V) -> Self::D;
    unsafe fn none() -> Self::D;
    unsafe fn sum(a: Self::D, b: Self::D) -> Self::D;
    /// All lanes added up.
    unsafe fn total(a: Self::D) -> i32;
    /// `(a - 5 b + 20 c + 20 d - 5 e + f + round) >> 10`, saturated.
    unsafe fn centre(v: [Self::V; 6], round: i32) -> Self::V;
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::Lanes;
    use core::arch::aarch64::*;

    pub struct Neon;

    // (NEON is part of the arm64 baseline.)
    impl Lanes for Neon {
        const L: usize = 8;
        type V = int16x8_t;
        type D = int32x4_t;
        #[inline(always)]
        unsafe fn load(p: *const u16) -> int16x8_t {
            // SAFETY: the trait's contract, as in all functions here.
            unsafe { vld1q_s16(p as *const i16) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut u16, v: int16x8_t) {
            // SAFETY: as above.
            unsafe { vst1q_s16(p as *mut i16, v) }
        }
        #[inline(always)]
        unsafe fn all(v: i16) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vdupq_n_s16(v) }
        }
        #[inline(always)]
        unsafe fn add(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vaddq_s16(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vsubq_s16(a, b) }
        }
        #[inline(always)]
        unsafe fn mul(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vmulq_s16(a, b) }
        }
        #[inline(always)]
        unsafe fn abs(a: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vabsq_s16(a) }
        }
        #[inline(always)]
        unsafe fn max(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vmaxq_s16(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vminq_s16(a, b) }
        }
        #[inline(always)]
        unsafe fn avg(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vrhaddq_s16(a, b) }
        }
        #[inline(always)]
        unsafe fn sra5(a: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe { vshrq_n_s16::<5>(a) }
        }
        #[inline(always)]
        unsafe fn trn16<const HI: bool>(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe {
                if HI {
                    vtrn2q_s16(a, b)
                } else {
                    vtrn1q_s16(a, b)
                }
            }
        }
        #[inline(always)]
        unsafe fn trn32<const HI: bool>(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe {
                let (a, b) = (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b));
                vreinterpretq_s16_s32(if HI { vtrn2q_s32(a, b) } else { vtrn1q_s32(a, b) })
            }
        }
        #[inline(always)]
        unsafe fn trn64<const HI: bool>(a: int16x8_t, b: int16x8_t) -> int16x8_t {
            // SAFETY: as above.
            unsafe {
                let (a, b) = (vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b));
                vreinterpretq_s16_s64(if HI { vtrn2q_s64(a, b) } else { vtrn1q_s64(a, b) })
            }
        }
        #[inline(always)]
        unsafe fn dot(a: int16x8_t, b: int16x8_t) -> int32x4_t {
            // SAFETY: as above.
            unsafe { vpaddq_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), vmull_high_s16(a, b)) }
        }
        #[inline(always)]
        unsafe fn none() -> int32x4_t {
            // SAFETY: as above.
            unsafe { vdupq_n_s32(0) }
        }
        #[inline(always)]
        unsafe fn sum(a: int32x4_t, b: int32x4_t) -> int32x4_t {
            // SAFETY: as above.
            unsafe { vaddq_s32(a, b) }
        }
        #[inline(always)]
        unsafe fn total(a: int32x4_t) -> i32 {
            // SAFETY: as above.
            unsafe { vaddvq_s32(a) }
        }
        #[inline(always)]
        unsafe fn centre(v: [int16x8_t; 6], round: i32) -> int16x8_t {
            // SAFETY: as above.
            unsafe {
                let [a, b, c, d, e, f] = v;
                let r = vdupq_n_s32(round);
                let lo = |v| vget_low_s16(v);
                let x = vmlaq_n_s32(
                    vmlsq_n_s32(vaddl_s16(lo(a), lo(f)), vaddl_s16(lo(b), lo(e)), 5),
                    vaddl_s16(lo(c), lo(d)),
                    20,
                );
                let y =
                    vmlaq_n_s32(vmlsq_n_s32(vaddl_high_s16(a, f), vaddl_high_s16(b, e), 5), vaddl_high_s16(c, d), 20);
                vqshrn_high_n_s32::<10>(vqshrn_n_s32::<10>(vaddq_s32(x, r)), vaddq_s32(y, r))
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod arch {
    use super::Lanes;
    use core::arch::x86_64::*;

    /// 128-bit vectors on a processor with AVX2.
    pub struct Half;
    /// 256-bit vectors.
    pub struct Avx;

    macro_rules! simple {
        ($t:ty, $($name:ident $f:ident),*) => {
            $(#[inline(always)]
            unsafe fn $name(a: $t, b: $t) -> $t {
                // SAFETY: the trait's contract.
                unsafe { $f(a, b) }
            })*
        };
    }

    impl Lanes for Half {
        const L: usize = 8;
        type V = __m128i;
        type D = __m128i;
        #[inline(always)]
        unsafe fn load(p: *const u16) -> __m128i {
            // SAFETY: the trait's contract, as in all functions here.
            unsafe { _mm_loadu_si128(p as *const __m128i) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut u16, v: __m128i) {
            // SAFETY: as above.
            unsafe { _mm_storeu_si128(p as *mut __m128i, v) }
        }
        #[inline(always)]
        unsafe fn all(v: i16) -> __m128i {
            // SAFETY: as above.
            unsafe { _mm_set1_epi16(v) }
        }
        simple!(__m128i, add _mm_add_epi16, sub _mm_sub_epi16, mul _mm_mullo_epi16, max _mm_max_epi16,
            min _mm_min_epi16, avg _mm_avg_epu16, dot _mm_madd_epi16, sum _mm_add_epi32);
        #[inline(always)]
        unsafe fn abs(a: __m128i) -> __m128i {
            // SAFETY: as above.
            unsafe { _mm_abs_epi16(a) }
        }
        #[inline(always)]
        unsafe fn sra5(a: __m128i) -> __m128i {
            // SAFETY: as above.
            unsafe { _mm_srai_epi16::<5>(a) }
        }
        #[inline(always)]
        unsafe fn trn16<const HI: bool>(a: __m128i, b: __m128i) -> __m128i {
            // SAFETY: as above.
            unsafe {
                if HI {
                    _mm_blend_epi16::<0xaa>(_mm_srli_epi32::<16>(a), b)
                } else {
                    _mm_blend_epi16::<0xaa>(a, _mm_slli_epi32::<16>(b))
                }
            }
        }
        #[inline(always)]
        unsafe fn trn32<const HI: bool>(a: __m128i, b: __m128i) -> __m128i {
            // SAFETY: as above.
            unsafe {
                if HI {
                    _mm_blend_epi16::<0xcc>(_mm_srli_epi64::<32>(a), b)
                } else {
                    _mm_blend_epi16::<0xcc>(a, _mm_slli_epi64::<32>(b))
                }
            }
        }
        #[inline(always)]
        unsafe fn trn64<const HI: bool>(a: __m128i, b: __m128i) -> __m128i {
            // SAFETY: as above.
            unsafe {
                if HI {
                    _mm_unpackhi_epi64(a, b)
                } else {
                    _mm_unpacklo_epi64(a, b)
                }
            }
        }
        #[inline(always)]
        unsafe fn none() -> __m128i {
            // SAFETY: as above.
            unsafe { _mm_setzero_si128() }
        }
        #[inline(always)]
        unsafe fn total(a: __m128i) -> i32 {
            // SAFETY: as above.
            unsafe {
                let s = _mm_add_epi32(a, _mm_srli_si128::<8>(a));
                _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128::<4>(s)))
            }
        }
        #[inline(always)]
        unsafe fn centre(v: [__m128i; 6], round: i32) -> __m128i {
            // SAFETY: as above.
            unsafe {
                let [a, b, c, d, e, f] = v;
                let k = |x: i16, y: i16| _mm_set1_epi32((y as i32) << 16 | x as u16 as i32);
                let (one, mid, r) = (k(1, -5), k(20, 20), _mm_set1_epi32(round));
                let part = |x, y, z| {
                    let s = _mm_add_epi32(_mm_madd_epi16(x, one), _mm_madd_epi16(z, one));
                    _mm_srai_epi32::<10>(_mm_add_epi32(_mm_add_epi32(s, _mm_madd_epi16(y, mid)), r))
                };
                _mm_packs_epi32(
                    part(_mm_unpacklo_epi16(a, b), _mm_unpacklo_epi16(c, d), _mm_unpacklo_epi16(f, e)),
                    part(_mm_unpackhi_epi16(a, b), _mm_unpackhi_epi16(c, d), _mm_unpackhi_epi16(f, e)),
                )
            }
        }
    }

    impl Lanes for Avx {
        const L: usize = 16;
        type V = __m256i;
        type D = __m256i;
        #[inline(always)]
        unsafe fn load(p: *const u16) -> __m256i {
            // SAFETY: the trait's contract, as in all functions here.
            unsafe { _mm256_loadu_si256(p as *const __m256i) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut u16, v: __m256i) {
            // SAFETY: as above.
            unsafe { _mm256_storeu_si256(p as *mut __m256i, v) }
        }
        #[inline(always)]
        unsafe fn all(v: i16) -> __m256i {
            // SAFETY: as above.
            unsafe { _mm256_set1_epi16(v) }
        }
        simple!(__m256i, add _mm256_add_epi16, sub _mm256_sub_epi16, mul _mm256_mullo_epi16, max _mm256_max_epi16,
            min _mm256_min_epi16, avg _mm256_avg_epu16, dot _mm256_madd_epi16, sum _mm256_add_epi32);
        #[inline(always)]
        unsafe fn abs(a: __m256i) -> __m256i {
            // SAFETY: as above.
            unsafe { _mm256_abs_epi16(a) }
        }
        #[inline(always)]
        unsafe fn sra5(a: __m256i) -> __m256i {
            // SAFETY: as above.
            unsafe { _mm256_srai_epi16::<5>(a) }
        }
        #[inline(always)]
        unsafe fn trn16<const HI: bool>(a: __m256i, b: __m256i) -> __m256i {
            // SAFETY: as above.
            unsafe {
                if HI {
                    _mm256_blend_epi16::<0xaa>(_mm256_srli_epi32::<16>(a), b)
                } else {
                    _mm256_blend_epi16::<0xaa>(a, _mm256_slli_epi32::<16>(b))
                }
            }
        }
        #[inline(always)]
        unsafe fn trn32<const HI: bool>(a: __m256i, b: __m256i) -> __m256i {
            // SAFETY: as above.
            unsafe {
                if HI {
                    _mm256_blend_epi16::<0xcc>(_mm256_srli_epi64::<32>(a), b)
                } else {
                    _mm256_blend_epi16::<0xcc>(a, _mm256_slli_epi64::<32>(b))
                }
            }
        }
        #[inline(always)]
        unsafe fn trn64<const HI: bool>(a: __m256i, b: __m256i) -> __m256i {
            // SAFETY: as above.
            unsafe {
                if HI {
                    _mm256_unpackhi_epi64(a, b)
                } else {
                    _mm256_unpacklo_epi64(a, b)
                }
            }
        }
        #[inline(always)]
        unsafe fn none() -> __m256i {
            // SAFETY: as above.
            unsafe { _mm256_setzero_si256() }
        }
        #[inline(always)]
        unsafe fn total(a: __m256i) -> i32 {
            // SAFETY: as above.
            unsafe { Half::total(_mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a))) }
        }
        #[inline(always)]
        unsafe fn centre(v: [__m256i; 6], round: i32) -> __m256i {
            // SAFETY: as above.
            unsafe {
                let [a, b, c, d, e, f] = v;
                let k = |x: i16, y: i16| _mm256_set1_epi32((y as i32) << 16 | x as u16 as i32);
                let (one, mid, r) = (k(1, -5), k(20, 20), _mm256_set1_epi32(round));
                let part = |x, y, z| {
                    let s = _mm256_add_epi32(_mm256_madd_epi16(x, one), _mm256_madd_epi16(z, one));
                    _mm256_srai_epi32::<10>(_mm256_add_epi32(_mm256_add_epi32(s, _mm256_madd_epi16(y, mid)), r))
                };
                _mm256_packs_epi32(
                    part(_mm256_unpacklo_epi16(a, b), _mm256_unpacklo_epi16(c, d), _mm256_unpacklo_epi16(f, e)),
                    part(_mm256_unpackhi_epi16(a, b), _mm256_unpackhi_epi16(c, d), _mm256_unpackhi_epi16(f, e)),
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// The kernels. `H` has eight lanes, `F` eight or sixteen. Their contracts are those of
// the functions with the same name in `scalar`, and that of `Lanes`.
// ---------------------------------------------------------------------------------

#[inline(always)]
unsafe fn k_avg2<H: Lanes, F: Lanes>(
    dst: *mut u16,
    ds: usize,
    a: *const u16,
    sa: usize,
    b: *const u16,
    sb: usize,
    w: usize,
    h: usize,
) {
    // SAFETY: every load and store covers samples of a row the caller vouches for, as in all
    // kernels here.
    unsafe {
        match w {
            16 => {
                for y in 0..h {
                    for x in (0..16).step_by(F::L) {
                        F::store(dst.add(y * ds + x), F::avg(F::load(a.add(y * sa + x)), F::load(b.add(y * sb + x))));
                    }
                }
            }
            8 => {
                for y in 0..h {
                    H::store(dst.add(y * ds), H::avg(H::load(a.add(y * sa)), H::load(b.add(y * sb))));
                }
            }
            _ => scalar::avg2(dst, ds, a, sa, b, sb, w, h),
        }
    }
}

/// `W` samples wide; `at(i, x, y)` is the vector at column `x` of row `y` of block `i`.
#[inline(always)]
unsafe fn sads<S: Lanes, const N: usize>(
    w: usize,
    h: usize,
    src: impl Fn(usize, usize) -> S::V,
    at: impl Fn(usize, usize, usize) -> S::V,
) -> [u32; N] {
    // SAFETY: see `k_avg2`. A lane adds up at most 2 * 16 * 1023.
    unsafe {
        let mut acc = [S::all(0); N];
        for y in 0..h {
            for x in (0..w).step_by(S::L) {
                let s = src(x, y);
                for (i, acc) in acc.iter_mut().enumerate() {
                    *acc = S::add(*acc, S::abs(S::sub(s, at(i, x, y))));
                }
            }
        }
        acc.map(|a| S::total(S::dot(a, S::all(1))) as u32)
    }
}

#[inline(always)]
unsafe fn k_sad_n<H: Lanes, F: Lanes, const W: usize, const N: usize>(
    src: *const u16,
    ss: usize,
    p: [*const u16; N],
    ps: usize,
    h: usize,
) -> [u32; N] {
    // SAFETY: see `k_avg2`.
    unsafe {
        if W == 16 {
            sads::<F, N>(W, h, |x, y| F::load(src.add(y * ss + x)), |i, x, y| F::load(p[i].add(y * ps + x)))
        } else {
            sads::<H, N>(W, h, |x, y| H::load(src.add(y * ss + x)), |i, x, y| H::load(p[i].add(y * ps + x)))
        }
    }
}

#[inline(always)]
unsafe fn k_sad_avg<H: Lanes, F: Lanes, const W: usize>(
    src: *const u16,
    ss: usize,
    a: *const u16,
    b: *const u16,
    ps: usize,
    h: usize,
) -> u32 {
    // SAFETY: see `k_avg2`.
    unsafe {
        if W == 16 {
            let m = |_, x, y| F::avg(F::load(a.add(y * ps + x)), F::load(b.add(y * ps + x)));
            sads::<F, 1>(W, h, |x, y| F::load(src.add(y * ss + x)), m)[0]
        } else {
            let m = |_, x, y| H::avg(H::load(a.add(y * ps + x)), H::load(b.add(y * ps + x)));
            sads::<H, 1>(W, h, |x, y| H::load(src.add(y * ss + x)), m)[0]
        }
    }
}

#[inline(always)]
unsafe fn k_sad<H: Lanes, F: Lanes>(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: see `k_avg2`.
    unsafe {
        match w {
            16 if h <= 16 => k_sad_n::<H, F, 16, 1>(a, sa, [b], sb, h)[0],
            8 if h <= 16 => k_sad_n::<H, F, 8, 1>(a, sa, [b], sb, h)[0],
            _ => scalar::sad(a, sa, b, sb, w, h),
        }
    }
}

#[inline(always)]
unsafe fn k_sad_quads<H: Lanes, F: Lanes>(a: *const u16, sa: usize, b: *const u16, sb: usize) -> [u32; 4] {
    // SAFETY: see `k_avg2`.
    [0, 1, 2, 3].map(|q| unsafe {
        let (x, y) = ((q & 1) * 8, (q >> 1) * 8);
        k_sad_n::<H, F, 8, 1>(a.add(y * sa + x), sa, [b.add(y * sb + x)], sb, 8)[0]
    })
}

#[inline(always)]
unsafe fn k_ssd<H: Lanes, F: Lanes>(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u32 {
    #[inline(always)]
    unsafe fn run<S: Lanes>(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u32 {
        // SAFETY: see `k_avg2`. All of a macroblock is at most 2^28.
        unsafe {
            let mut acc = S::none();
            for y in 0..h {
                for x in (0..w).step_by(S::L) {
                    let d = S::sub(S::load(a.add(y * sa + x)), S::load(b.add(y * sb + x)));
                    acc = S::sum(acc, S::dot(d, d));
                }
            }
            S::total(acc) as u32
        }
    }
    // SAFETY: see `k_avg2`.
    unsafe {
        match w {
            16 => run::<F>(a, sa, b, sb, w, h),
            8 => run::<H>(a, sa, b, sb, w, h),
            _ => scalar::ssd(a, sa, b, sb, w, h),
        }
    }
}

#[inline(always)]
unsafe fn k_var_sums<H: Lanes, F: Lanes>(a: *const u16, sa: usize, w: usize, h: usize) -> (u32, u32) {
    #[inline(always)]
    unsafe fn run<S: Lanes>(a: *const u16, sa: usize, w: usize, h: usize) -> (u32, u32) {
        // SAFETY: see `k_avg2`.
        unsafe {
            let (mut s, mut sq) = (S::none(), S::none());
            for y in 0..h {
                for x in (0..w).step_by(S::L) {
                    let v = S::load(a.add(y * sa + x));
                    s = S::sum(s, S::dot(v, S::all(1)));
                    sq = S::sum(sq, S::dot(v, v));
                }
            }
            (S::total(s) as u32, S::total(sq) as u32)
        }
    }
    // SAFETY: see `k_avg2`.
    unsafe {
        match w {
            16 => run::<F>(a, sa, w, h),
            8 => run::<H>(a, sa, w, h),
            _ => scalar::var_sums(a, sa, w, h),
        }
    }
}

/// The 4-point Hadamard transform across four vectors, lowest frequency first.
#[inline(always)]
unsafe fn vertical4<S: Lanes>(d: [S::V; 4]) -> [S::V; 4] {
    // SAFETY: the caller has the instructions.
    unsafe {
        let (s01, d01, s23, d23) = (S::add(d[0], d[1]), S::sub(d[0], d[1]), S::add(d[2], d[3]), S::sub(d[2], d[3]));
        [S::add(s01, s23), S::sub(s01, s23), S::add(d01, d23), S::sub(d01, d23)]
    }
}

/// Transposes the 4x4 matrices in every half of a group.
#[inline(always)]
unsafe fn transpose4<S: Lanes>(r: [S::V; 4]) -> [S::V; 4] {
    // SAFETY: the caller has the instructions.
    unsafe {
        let (t0, t1) = (S::trn16::<false>(r[0], r[1]), S::trn16::<true>(r[0], r[1]));
        let (t2, t3) = (S::trn16::<false>(r[2], r[3]), S::trn16::<true>(r[2], r[3]));
        [S::trn32::<false>(t0, t2), S::trn32::<false>(t1, t3), S::trn32::<true>(t0, t2), S::trn32::<true>(t1, t3)]
    }
}

/// Half the sum of the magnitudes of the coefficients after the other pass, by lane.
#[inline(always)]
unsafe fn abs_rows<S: Lanes>(r: [S::V; 4]) -> S::V {
    // SAFETY: the caller has the instructions. Coefficients of differences reach 16 * 1023,
    // two of them just fit.
    unsafe {
        let c = transpose4::<S>(r);
        // The magnitudes of `a + b` and `a - b` add up to twice the larger of `|a|` and `|b|`.
        S::add(
            S::max(S::abs(S::add(c[0], c[1])), S::abs(S::add(c[2], c[3]))),
            S::max(S::abs(S::sub(c[0], c[1])), S::abs(S::sub(c[2], c[3]))),
        )
    }
}

/// SATD from the differences `d(x, y)`.
#[inline(always)]
unsafe fn satd_rows<S: Lanes>(w: usize, h: usize, d: impl Fn(usize, usize) -> S::V) -> u32 {
    // SAFETY: see `k_avg2`.
    unsafe {
        let mut acc = S::none();
        for y in (0..h).step_by(4) {
            for x in (0..w).step_by(S::L) {
                let r = vertical4::<S>([d(x, y), d(x, y + 1), d(x, y + 2), d(x, y + 3)]);
                acc = S::sum(acc, S::dot(abs_rows::<S>(r), S::all(1)));
            }
        }
        S::total(acc) as u32
    }
}

#[inline(always)]
unsafe fn k_satd<H: Lanes, F: Lanes>(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: see `k_avg2`.
    unsafe {
        match w {
            16 => satd_rows::<F>(16, h, |x, y| F::sub(F::load(a.add(y * sa + x)), F::load(b.add(y * sb + x)))),
            8 => satd_rows::<H>(8, h, |x, y| H::sub(H::load(a.add(y * sa + x)), H::load(b.add(y * sb + x)))),
            _ => scalar::satd(a, sa, b, sb, w, h),
        }
    }
}

#[inline(always)]
unsafe fn k_satd_avg<H: Lanes, F: Lanes, const W: usize>(
    src: *const u16,
    ss: usize,
    a: *const u16,
    b: *const u16,
    ps: usize,
    h: usize,
) -> u32 {
    // SAFETY: see `k_avg2`.
    unsafe {
        if W == 16 {
            satd_rows::<F>(16, h, |x, y| {
                F::sub(F::load(src.add(y * ss + x)), F::avg(F::load(a.add(y * ps + x)), F::load(b.add(y * ps + x))))
            })
        } else {
            satd_rows::<H>(8, h, |x, y| {
                H::sub(H::load(src.add(y * ss + x)), H::avg(H::load(a.add(y * ps + x)), H::load(b.add(y * ps + x))))
            })
        }
    }
}

/// The transform within each half of a group, lowest frequency first.
#[inline(always)]
unsafe fn horizontal4<S: Lanes>(v: S::V) -> S::V {
    // SAFETY: the caller has the instructions.
    unsafe {
        let (a, b) = (S::trn16::<false>(v, v), S::trn16::<true>(v, v));
        let u = S::trn16::<false>(S::add(a, b), S::sub(a, b));
        let (a, b) = (S::trn32::<false>(u, u), S::trn32::<true>(u, u));
        S::trn32::<false>(S::add(a, b), S::sub(a, b))
    }
}

#[inline(always)]
unsafe fn k_satd_intra<H: Lanes, const N: usize>(src: *const u16, ss: usize, e: &Edge) -> [u32; 4] {
    // SAFETY: see `k_avg2`; arrays of eight are as large as a vector.
    unsafe {
        let of = |v: [i16; 8]| H::load(v.as_ptr() as *const u16);
        // Two blocks at a time. A 4x4 block fills both halves: everything counts twice.
        let load = |p: *const u16| {
            if N == 4 {
                let v = (p as *const u64).read_unaligned();
                H::load([v, v].as_ptr() as *const u16)
            } else {
                H::load(p)
            }
        };
        // Four times the transform of the samples above: the coefficients of the first row.
        // Those of the first column come from the left. All fit: 16 * 1023 at most.
        let row = |x: usize| horizontal4::<H>(H::mul(load(e.top.as_ptr().add(x)), H::all(4)));
        let top = [row(0), row(N.saturating_sub(8))];
        let zero = H::all(0);
        // (with 0 in place of the first coefficient)
        let ac = of([0, -1, -1, -1, 0, -1, -1, -1]);
        let top_ac = top.map(|t| H::mul(t, H::sub(zero, ac)));
        let dc = 16 * e.dc as i16;
        let dc = of([dc, dc, 0, 0, 0, 0, 0, 0]);
        let one = H::all(1);
        let mut total = H::none();
        // What the prediction changes: the sum of `|c - p| - |c|`.
        let mut change = [H::none(); 4];
        let mut add = |k: usize, c: H::V, abs: H::V, p: H::V| {
            // The difference may leave 16 bits, the change does not.
            let d = H::sub(H::max(c, p), H::min(c, p));
            change[k] = H::sum(change[k], H::dot(H::sub(d, abs), one));
        };
        for y in (0..N).step_by(4) {
            let l = |k: usize| 4 * e.left[y + k] as i16;
            let (a, b, c, d) = (l(0) + l(1), l(2) + l(3), l(0) - l(1), l(2) - l(3));
            let (a, b, c, d) = (a + b, a - b, c + d, c - d);
            let left = [a, a, b, b, c, c, d, d];
            for x in (0..N).step_by(8) {
                let s = |k: usize| load(src.add((y + k) * ss + x));
                let r = vertical4::<H>([s(0), s(1), s(2), s(3)]);
                total = H::sum(total, H::dot(abs_rows::<H>(r), one));
                let row = horizontal4::<H>(r[0]);
                // The first coefficients of the rows, side by side for both blocks.
                let t = transpose4::<H>(r);
                let col = H::add(H::add(t[0], t[1]), H::add(t[2], t[3]));
                let col = H::trn64::<false>(col, H::trn64::<true>(col, col));
                // (0 1 2 3 of one block and of the other: interleave)
                let mut cols = [0i16; 8];
                H::store(cols.as_mut_ptr() as *mut u16, col);
                let col = of([cols[0], cols[4], cols[1], cols[5], cols[2], cols[6], cols[3], cols[7]]);
                let (arow, acol) = (H::abs(row), H::abs(col));
                let t = top[x / 8];
                add(0, col, acol, dc);
                add(1, row, arow, t);
                add(2, col, acol, of(left));
                add(3, row, arow, top_ac[x / 8]);
                let mut ts = [0i16; 8];
                H::store(ts.as_mut_ptr() as *mut u16, t);
                let g = a - 16 * e.corner as i16;
                let mut l = left;
                (l[0], l[1]) = (g + ts[0], g + ts[4]);
                add(3, col, acol, of(l));
            }
        }
        let total = H::total(total);
        change.map(|c| (total + (H::total(c) >> 1)) as u32 >> (N == 4) as u32)
    }
}

/// The 8-point Hadamard transform across eight vectors without its last step: the pairs
/// `(k, k + 4)` are still to be added and subtracted.
#[inline(always)]
unsafe fn most_of_8<S: Lanes>(d: [S::V; 8]) -> [S::V; 8] {
    // SAFETY: the caller has the instructions.
    unsafe {
        let a = vertical4::<S>([d[0], d[1], d[2], d[3]]);
        let b = vertical4::<S>([d[4], d[5], d[6], d[7]]);
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
    }
}

/// The unscaled sum of [`scalar::sa8d8`] over the groups.
#[inline(always)]
unsafe fn sa8d_rows<S: Lanes>(d: [S::V; 8]) -> i32 {
    // SAFETY: the caller has the instructions. Before the last step a coefficient is at most
    // 32 * 1023.
    unsafe {
        let m = most_of_8::<S>(d);
        let v: [S::V; 8] = std::array::from_fn(|i| if i < 4 { S::add(m[i], m[i + 4]) } else { S::sub(m[i - 4], m[i]) });
        let (a, b) = (transpose4::<S>([v[0], v[1], v[2], v[3]]), transpose4::<S>([v[4], v[5], v[6], v[7]]));
        let t: [S::V; 8] = std::array::from_fn(|i| {
            if i < 4 {
                S::trn64::<false>(a[i], b[i])
            } else {
                S::trn64::<true>(a[i - 4], b[i - 4])
            }
        });
        let m = most_of_8::<S>(t);
        let mut acc = S::none();
        for i in 0..4 {
            acc = S::sum(acc, S::dot(S::max(S::abs(m[i]), S::abs(m[i + 4])), S::all(1)));
        }
        2 * S::total(acc)
    }
}

#[inline(always)]
unsafe fn k_sa8d8<H: Lanes>(a: *const u16, sa: usize, b: *const u16, sb: usize) -> u32 {
    // SAFETY: see `k_avg2`.
    unsafe {
        let d = [0, 1, 2, 3, 4, 5, 6, 7].map(|y| H::sub(H::load(a.add(y * sa)), H::load(b.add(y * sb))));
        (sa8d_rows::<H>(d) as u32 + 2) >> 2
    }
}

/// The core transform of the four 4x4 blocks of an 8x8 block.
#[inline(always)]
unsafe fn k_sub_dct4x4<H: Lanes>(src: *const u16, ss: usize, pred: *const u16, ps: usize, out: *mut i32) {
    // SAFETY: see `k_avg2`; `out` holds 64 values.
    unsafe {
        for half in 0..2 {
            let d = [0, 1, 2, 3].map(|k| {
                let y = 4 * half + k;
                H::sub(H::load(src.add(y * ss)), H::load(pred.add(y * ps)))
            });
            // The rows: at most 6 * 1023.
            let d = transpose4::<H>(d);
            let (a0, a1, a2, a3) = (H::add(d[0], d[3]), H::add(d[1], d[2]), H::sub(d[1], d[2]), H::sub(d[0], d[3]));
            let t = transpose4::<H>([
                H::add(a0, a1),
                H::add(H::add(a3, a3), a2),
                H::sub(a0, a1),
                H::sub(a3, H::add(a2, a2)),
            ]);
            // The columns need more than 16 bits.
            let wide = |v: H::V| {
                let mut a = [0i16; 8];
                H::store(a.as_mut_ptr() as *mut u16, v);
                a.map(|v| v as i32)
            };
            let t = [wide(t[0]), wide(t[1]), wide(t[2]), wide(t[3])];
            let mut r = [[0i32; 8]; 4];
            for x in 0..8 {
                let (a0, a1) = (t[0][x] + t[3][x], t[1][x] + t[2][x]);
                let (a2, a3) = (t[1][x] - t[2][x], t[0][x] - t[3][x]);
                r[0][x] = a0 + a1;
                r[1][x] = 2 * a3 + a2;
                r[2][x] = a0 - a1;
                r[3][x] = a3 - 2 * a2;
            }
            let o = out.add(32 * half);
            for (y, r) in r.iter().enumerate() {
                (o.add(4 * y) as *mut [i32; 4]).write(*r.first_chunk().unwrap());
                (o.add(16 + 4 * y) as *mut [i32; 4]).write(*r.last_chunk().unwrap());
            }
        }
    }
}

#[inline(always)]
unsafe fn k_alive_quads<H: Lanes>(src: *const u16, ss: usize, pred: *const u16, ps: usize, limit: [i32; 3]) -> u8 {
    let limits: [i32; 16] = std::array::from_fn(|i| limit[(i & 1) + (i >> 2 & 1)]);
    let mut out = 0;
    for q in 0..4 {
        let (x, y) = (8 * (q & 1), 8 * (q >> 1));
        let mut c = [0i32; 64];
        // SAFETY: a quarter of the caller's blocks; `c` holds 64 values.
        unsafe { k_sub_dct4x4::<H>(src.add(y * ss + x), ss, pred.add(y * ps + x), ps, c.as_mut_ptr()) };
        let mut over = 0;
        for c in c.as_chunks::<16>().0 {
            for i in 0..16 {
                over |= limits[i] - c[i].abs();
            }
        }
        out |= ((over < 0) as u8) << q;
    }
    out
}

/// The bias that keeps the values of the vertical filter, `-10 * 1023 ..= 42 * 1023`, within
/// 16 signed bits.
const BIAS: i16 = 1 << 14;

#[inline(always)]
unsafe fn k_hpel_filter<F: Lanes>(planes: [&Plane; 4], y0: isize, y1: isize) {
    let p = &planes[0];
    let stride = p.stride as isize;
    let x0 = -(p.pad as isize - 3);
    let n = p.w + 2 * p.pad - 6;
    // A row is a number of whole vectors; the last one may cover some samples again.
    assert!(n >= F::L);
    let mut mid = vec![0i16; n + 5 + F::L];
    // SAFETY: as in the reference: rows `y - 2 ..= y + 3` and columns `x0 - 2 .. x0 + n + 3`
    // are inside the padded planes, and no vector goes beyond these (`mid` holds more than
    // `n + 5` entries); the destination rows are owned by the caller.
    unsafe {
        let (five, twenty, bias) = (F::all(5), F::all(20), F::all(BIAS));
        // Modulo 2^16, less the bias: that fits.
        let tap = |s: *const u16, step: isize| {
            let r = |k: isize| F::load(s.offset(k * step));
            let (af, be, cd) = (F::add(r(-2), r(3)), F::add(r(-1), r(2)), F::add(r(0), r(1)));
            F::sub(F::add(F::sub(af, F::mul(be, five)), F::mul(cd, twenty)), bias)
        };
        let clip = |v| F::min(F::max(v, F::all(0)), F::all(MAX as i16));
        let round = |v| clip(F::add(F::sra5(F::add(v, F::all(16))), F::all(BIAS >> 5)));
        for y in y0..y1 {
            let src = p.at(x0, y) as *const u16;
            let (dh, dv, dc) = (planes[1].at(x0, y), planes[2].at(x0, y), planes[3].at(x0, y));
            // Entries `0 .. n + 5` are for columns `-2 .. n + 3`.
            for i in (0..n + 5).step_by(F::L) {
                let i = i.min(n + 5 - F::L);
                F::store(mid.as_mut_ptr().add(i) as *mut u16, tap(src.add(i).sub(2), stride));
            }
            for x in (0..n).step_by(F::L) {
                let x = x.min(n - F::L);
                F::store(dh.add(x), round(tap(src.add(x), 1)));
                let m = |k: usize| F::load(mid.as_ptr().add(x + k) as *const u16);
                F::store(dv.add(x), round(m(2)));
                let c = F::centre([m(0), m(1), m(2), m(3), m(4), m(5)], 512 + 32 * BIAS as i32);
                F::store(dc.add(x), clip(c));
            }
        }
    }
}

/// See [`super::pixel::halve_rows`].
///
/// # Safety
/// `dst` must be valid for `n` samples, `a` and `b` for `2 * n`.
#[inline(always)]
pub unsafe fn halve_rows(dst: *mut u8, a: *const u16, b: *const u16, n: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        scalar::halve_rows(
            std::slice::from_raw_parts_mut(dst, n),
            std::slice::from_raw_parts(a, 2 * n),
            std::slice::from_raw_parts(b, 2 * n),
        )
    }
}

/// Bit `i` of the result is set when `v[i]` is not zero.
#[inline(always)]
pub fn nonzero16(v: &[i32; 16]) -> u32 {
    crate::pixel::nonzero16(&v.map(|v| (v != 0) as i16))
}

pub use scalar::quant16;
pub use {satd as satd_base, scalar::sub_dct4};

/// The public functions: `kernel` for the instructions there are.
macro_rules! kernels {
    ($($(#[$doc:meta])* fn $name:ident $(<$(const $g:ident: $t:ty),+>)? ($($arg:ident: $ty:ty),*) $(-> $r:ty)? = $k:ident, $($set:ident)+;)*) => {
        $(
        /// # Safety
        /// As the function of this name in `scalar`.
        #[cfg(target_arch = "aarch64")]
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name$(<$(const $g: $t),+>)?($($arg: $ty),*) $(-> $r)? {
            // SAFETY: NEON is always there; the rest is the caller's contract.
            unsafe { $k::<$(kernels!(@neon $set)),+ $($(, $g)+)?>($($arg),*) }
        }
        /// # Safety
        /// As the function of this name in `scalar`.
        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name$(<$(const $g: $t),+>)?($($arg: $ty),*) $(-> $r)? {
            // SAFETY: AVX2 is only used when it is there; the rest is the caller's contract.
            unsafe {
                if available() {
                    avx2::$name$(::<$($g),+>)?($($arg),*)
                } else {
                    scalar::$name$(::<$($g),+>)?($($arg),*)
                }
            }
        }
        )*
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        pub use scalar::{$($name),*};
        #[cfg(target_arch = "x86_64")]
        mod avx2 {
            use super::*;
            $(
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn $name$(<$(const $g: $t),+>)?($($arg: $ty),*) $(-> $r)? {
                // SAFETY: the processor has the instructions; the rest is the caller's contract.
                unsafe { $k::<$(arch::$set),+ $($(, $g)+)?>($($arg),*) }
            }
            )*
        }
    };
    (@neon $any:ident) => { arch::Neon };
}

kernels! {
    fn avg2(dst: *mut u16, ds: usize, a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) = k_avg2, Half Avx;
    fn sad(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u32 = k_sad, Half Avx;
    fn sad_quads(a: *const u16, sa: usize, b: *const u16, sb: usize) -> [u32; 4] = k_sad_quads, Half Avx;
    fn ssd(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u32 = k_ssd, Half Avx;
    fn var_sums(a: *const u16, sa: usize, w: usize, h: usize) -> (u32, u32) = k_var_sums, Half Avx;
    fn satd(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u32 = k_satd, Half Avx;
    fn sa8d8(a: *const u16, sa: usize, b: *const u16, sb: usize) -> u32 = k_sa8d8, Half;
    fn sub_dct4x4(src: *const u16, ss: usize, pred: *const u16, ps: usize, out: *mut i32) = k_sub_dct4x4, Half;
    fn alive_quads(src: *const u16, ss: usize, pred: *const u16, ps: usize, limit: [i32; 3]) -> u8 = k_alive_quads, Half;
    fn satd_intra<const N: usize>(src: *const u16, ss: usize, e: &Edge) -> [u32; 4] = k_satd_intra, Half;
    fn sad_n<const W: usize, const N: usize>(src: *const u16, ss: usize, p: [*const u16; N], ps: usize, h: usize) -> [u32; N] = k_sad_n, Half Avx;
    fn sad_avg<const W: usize>(src: *const u16, ss: usize, a: *const u16, b: *const u16, ps: usize, h: usize) -> u32 = k_sad_avg, Half Avx;
    fn satd_avg<const W: usize>(src: *const u16, ss: usize, a: *const u16, b: *const u16, ps: usize, h: usize) -> u32 = k_satd_avg, Half Avx;
}

/// See `scalar::hpel_filter`.
pub fn hpel_filter(planes: [&Plane; 4], y0: isize, y1: isize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is always there.
    unsafe {
        k_hpel_filter::<arch::Neon>(planes, y0, y1)
    }
    #[cfg(target_arch = "x86_64")]
    if available() {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(planes: [&Plane; 4], y0: isize, y1: isize) {
            // SAFETY: the processor has the instructions.
            unsafe { k_hpel_filter::<arch::Avx>(planes, y0, y1) }
        }
        // SAFETY: just checked.
        return unsafe { wide(planes, y0, y1) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::hpel_filter(planes, y0, y1)
}

#[cfg(target_arch = "x86_64")]
pub use x86::*;

/// What the callers of the 8-bit AVX2 module expect of it.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::pixel::{Kernels, Quant};
    use super::*;
    pub use crate::pixel_avx2::available;
    use core::arch::x86_64::*;

    /// [`Kernels`] with AVX2.
    pub struct Avx2;

    impl Kernels for Avx2 {
        #[inline(always)]
        unsafe fn sad_n<const W: usize, const N: usize>(
            src: *const u16,
            ss: usize,
            p: [*const u16; N],
            ps: usize,
            h: usize,
        ) -> [u32; N] {
            // SAFETY: same contract.
            unsafe { k_sad_n::<arch::Half, arch::Avx, W, N>(src, ss, p, ps, h) }
        }
        #[inline(always)]
        unsafe fn sad_avg<const W: usize>(
            src: *const u16,
            ss: usize,
            a: *const u16,
            b: *const u16,
            ps: usize,
            h: usize,
        ) -> u32 {
            // SAFETY: same contract.
            unsafe { k_sad_avg::<arch::Half, arch::Avx, W>(src, ss, a, b, ps, h) }
        }
        #[inline(always)]
        unsafe fn satd<const W: usize>(src: *const u16, ss: usize, a: *const u16, ps: usize, h: usize) -> u32 {
            // SAFETY: same contract.
            unsafe { avx2::satd(src, ss, a, ps, W, h) }
        }
        #[inline(always)]
        unsafe fn satd_avg<const W: usize>(
            src: *const u16,
            ss: usize,
            a: *const u16,
            b: *const u16,
            ps: usize,
            h: usize,
        ) -> u32 {
            // SAFETY: same contract.
            unsafe { avx2::satd_avg::<W>(src, ss, a, b, ps, h) }
        }
    }

    /// See `pixel::sa8d`.
    ///
    /// # Safety
    /// Both blocks must be valid for 8 rows of 16 samples.
    #[inline(always)]
    pub unsafe fn sa8d_16x8(a: *const u16, sa: usize, b: *const u16, sb: usize) -> u32 {
        // SAFETY: same contract.
        unsafe { sa8d8(a, sa, b, sb) + sa8d8(a.add(8), sa, b.add(8), sb) }
    }

    /// See `pixel::scan4x4`.
    ///
    /// # Safety
    /// AVX2 is available.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub unsafe fn scan4x4(c: &[Coef; 64], out: &mut [i16; 64]) -> (u64, u64) {
        super::super::pixel::scan4x4_base(c, out)
    }

    /// See `pixel::add_residual4`.
    ///
    /// # Safety
    /// As there; AVX2 is available.
    #[inline(always)]
    pub unsafe fn add_residual4(
        dsp: &Dsp,
        dst: *mut Px,
        stride: usize,
        c: &mut [Coef; 64],
        v: &[u8; 16],
        shift: u32,
        dc: Option<&[Coef; 4]>,
    ) {
        // SAFETY: same contract.
        unsafe { super::super::pixel::add_residual4_base(dsp, dst, stride, c, v, shift, dc) }
    }

    /// See `pixel::residual4`.
    ///
    /// # Safety
    /// As that, and [`available`] must hold.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub unsafe fn residual4<const DC: bool>(
        src: *const u16,
        ss: usize,
        pred: *const u16,
        ps: usize,
        out: &mut [i32; 64],
        q: Quant<16>,
    ) -> ([i32; 4], u64) {
        // SAFETY: same contract; `out` holds 64 values.
        unsafe { k_sub_dct4x4::<arch::Half>(src, ss, pred, ps, out.as_mut_ptr()) };
        let (mut dc, mut mask) = ([0; 4], 0);
        for (b, c) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            if DC {
                dc[b] = std::mem::take(&mut c[0]);
            }
            if quant16(c, q.mf, q.bias, q.shift) != 0 {
                mask |= (nonzero16(c) as u64) << (16 * b);
            }
        }
        (dc, mask)
    }

    /// `transform::fdct8`.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub fn fdct8(b: &mut [i32; 64]) {
        let transpose = |m: [__m256i; 8]| {
            let (mut t, mut u) = (m, m);
            for i in 0..4 {
                // Rows `k` and `k + 4` in the halves of a register, then 2x2 and 4x4 blocks change places.
                t[i] = _mm256_permute2x128_si256::<0x20>(m[i], m[i + 4]);
                t[i + 4] = _mm256_permute2x128_si256::<0x31>(m[i], m[i + 4]);
            }
            for h in [0, 4] {
                let (a, b) = (_mm256_unpacklo_epi32(t[h], t[h + 1]), _mm256_unpackhi_epi32(t[h], t[h + 1]));
                let (c, d) = (_mm256_unpacklo_epi32(t[h + 2], t[h + 3]), _mm256_unpackhi_epi32(t[h + 2], t[h + 3]));
                u[h] = _mm256_unpacklo_epi64(a, c);
                u[h + 1] = _mm256_unpackhi_epi64(a, c);
                u[h + 2] = _mm256_unpacklo_epi64(b, d);
                u[h + 3] = _mm256_unpackhi_epi64(b, d);
            }
            u
        };
        let (add, sub) = (|a, b| _mm256_add_epi32(a, b), |a, b| _mm256_sub_epi32(a, b));
        let half = |a| _mm256_srai_epi32::<1>(a);
        let quarter = |a| _mm256_srai_epi32::<2>(a);
        let forward = |x: [__m256i; 8]| {
            let [a0, a1, a2, a3] = [0, 1, 2, 3].map(|i| add(x[i], x[7 - i]));
            let [a4, a5, a6, a7] = [0, 1, 2, 3].map(|i| sub(x[i], x[7 - i]));
            let (b0, b1, b2, b3) = (add(a0, a3), add(a1, a2), sub(a0, a3), sub(a1, a2));
            let b4 = add(add(a5, a6), add(half(a4), a4));
            let b5 = sub(sub(a4, a7), add(half(a6), a6));
            let b6 = sub(add(a4, a7), add(half(a5), a5));
            let b7 = add(sub(a5, a6), add(half(a7), a7));
            [
                add(b0, b1),
                add(b4, quarter(b7)),
                add(b2, half(b3)),
                add(b5, quarter(b6)),
                sub(b0, b1),
                sub(b6, quarter(b5)),
                sub(half(b2), b3),
                sub(quarter(b4), b7),
            ]
        };
        let (rows, _) = b.as_chunks_mut::<8>();
        // SAFETY: a row is eight values.
        let d = std::array::from_fn(|y| unsafe { _mm256_loadu_si256(rows[y].as_ptr() as *const __m256i) });
        let v = forward(transpose(forward(transpose(d))));
        for (row, v) in rows.iter_mut().zip(v) {
            // SAFETY: as above.
            unsafe { _mm256_storeu_si256(row.as_mut_ptr() as *mut __m256i, v) };
        }
    }

    /// See `pixel::residual8`.
    ///
    /// # Safety
    /// As that, and [`available`] must hold.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub unsafe fn residual8(
        src: *const u16,
        ss: usize,
        pred: *const u16,
        ps: usize,
        out: &mut [i32; 64],
        q: Quant<64>,
    ) -> u64 {
        // SAFETY: same contract; `out` holds 64 values.
        unsafe { scalar::diff::<8>(src, ss, pred, ps, out.as_mut_ptr()) };
        fdct8(out);
        let mut mask = 0;
        for (k, (c, mf)) in out.as_chunks_mut::<16>().0.iter_mut().zip(q.mf.as_chunks::<16>().0).enumerate() {
            if quant16(c, mf, q.bias, q.shift) != 0 {
                mask |= (nonzero16(c) as u64) << (16 * k);
            }
        }
        mask
    }

    /// See `pixel::residual8_pair`.
    ///
    /// # Safety
    /// As that, and [`available`] must hold.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub unsafe fn residual8_pair(
        src: *const u16,
        ss: usize,
        pred: *const u16,
        ps: usize,
        out: &mut [[i32; 64]; 2],
        q: Quant<64>,
    ) -> [u64; 2] {
        let [a, b] = out;
        // SAFETY: same contract; the second block begins 8 samples further right.
        unsafe { [residual8(src, ss, pred, ps, a, q), residual8(src.add(8), ss, pred.add(8), ps, b, q)] }
    }

    /// (There is one form of the filter for each processor here.)
    pub fn hpel_filter_with(planes: [&Plane; 4], y0: isize, y1: isize, _wide: bool) {
        hpel_filter(planes, y0, y1)
    }
}
