//! AVX2 versions of the pixel kernels that gain most from wider vectors. They are
//! chosen at run time by [`crate::pixel_sse2`]; bit-exact with `pixel::scalar`.
//!
//! The Hadamard kernels work on both 128-bit halves of a register independently: the
//! two halves hold neighbouring 8-sample columns (or the upper and lower half of an
//! 8-sample wide block).
use crate::frame::Plane;
use core::arch::x86_64::*;

/// Can the functions of this module be called?
#[inline(always)]
pub fn available() -> bool {
    is_x86_feature_detected!("avx2")
}

/// The two 128-bit halves added up, four 32-bit lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn fold128(v: __m256i) -> __m128i {
    _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsum32(v: __m128i) -> u32 {
    let s = _mm_add_epi32(v, _mm_srli_si128::<8>(v));
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128::<4>(s))) as u32
}

/// Sixteen samples as 16-bit lanes.
///
/// # Safety
/// `p` must be readable for 16 bytes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn wide16(p: *const u8) -> __m256i {
    // SAFETY: guaranteed by the caller.
    unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(p as *const __m128i)) }
}

/// Eight samples at `p` in the low half and eight at `q` in the high half, as 16-bit lanes.
///
/// # Safety
/// `p` and `q` must be readable for 8 bytes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pair8(p: *const u8, q: *const u8) -> __m256i {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let v = _mm_unpacklo_epi64(_mm_loadl_epi64(p as *const __m128i), _mm_loadl_epi64(q as *const __m128i));
        _mm256_cvtepu8_epi16(v)
    }
}

/// Sum of the absolute Hadamard coefficients of the four 4x4 blocks whose difference
/// rows are `d`, as eight 32-bit lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn hadamard_16x4(d: [__m256i; 4]) -> __m256i {
    let butterfly = |d: [__m256i; 4]| {
        let (s01, d01) = (_mm256_add_epi16(d[0], d[1]), _mm256_sub_epi16(d[0], d[1]));
        let (s23, d23) = (_mm256_add_epi16(d[2], d[3]), _mm256_sub_epi16(d[2], d[3]));
        [_mm256_add_epi16(s01, s23), _mm256_sub_epi16(s01, s23), _mm256_add_epi16(d01, d23), _mm256_sub_epi16(d01, d23)]
    };
    let r = butterfly(d);
    let (t0, t1) = (_mm256_unpacklo_epi16(r[0], r[1]), _mm256_unpackhi_epi16(r[0], r[1]));
    let (t2, t3) = (_mm256_unpacklo_epi16(r[2], r[3]), _mm256_unpackhi_epi16(r[2], r[3]));
    let (u0, u1) = (_mm256_unpacklo_epi32(t0, t2), _mm256_unpackhi_epi32(t0, t2));
    let (u2, u3) = (_mm256_unpacklo_epi32(t1, t3), _mm256_unpackhi_epi32(t1, t3));
    let o = butterfly([
        _mm256_unpacklo_epi64(u0, u2),
        _mm256_unpackhi_epi64(u0, u2),
        _mm256_unpacklo_epi64(u1, u3),
        _mm256_unpackhi_epi64(u1, u3),
    ]);
    let sum = _mm256_add_epi16(
        _mm256_add_epi16(_mm256_abs_epi16(o[0]), _mm256_abs_epi16(o[1])),
        _mm256_add_epi16(_mm256_abs_epi16(o[2]), _mm256_abs_epi16(o[3])),
    );
    // Each lane is at most 4 * 16 * 255, a positive 16-bit value.
    _mm256_madd_epi16(sum, _mm256_set1_epi16(1))
}

/// `scalar::satd` for `w` 8 or 16 and `h` a multiple of 8.
///
/// # Safety
/// AVX2 is available; both blocks are valid for `h` rows of `w` samples.
#[target_feature(enable = "avx2")]
pub unsafe fn satd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    debug_assert!((w == 8 || w == 16) && h.is_multiple_of(8));
    let mut acc = _mm256_setzero_si256();
    // SAFETY: every load covers samples of rows the caller vouches for.
    unsafe {
        if w == 16 {
            for y in (0..h).step_by(4) {
                let row = |k: usize| _mm256_sub_epi16(wide16(a.add((y + k) * sa)), wide16(b.add((y + k) * sb)));
                acc = _mm256_add_epi32(acc, hadamard_16x4([row(0), row(1), row(2), row(3)]));
            }
        } else {
            for y in (0..h).step_by(8) {
                let row = |k: usize| {
                    let (p, q) = (a.add((y + k) * sa), b.add((y + k) * sb));
                    _mm256_sub_epi16(pair8(p, p.add(4 * sa)), pair8(q, q.add(4 * sb)))
                };
                acc = _mm256_add_epi32(acc, hadamard_16x4([row(0), row(1), row(2), row(3)]));
            }
        }
    }
    hsum32(fold128(acc)) >> 1
}

#[inline]
#[target_feature(enable = "avx2")]
fn hadamard8(d: [__m256i; 8]) -> [__m256i; 8] {
    let pass = |d: [__m256i; 8], step: usize| {
        let mut o = d;
        for i in 0..8 {
            if i & step == 0 {
                o[i] = _mm256_add_epi16(d[i], d[i + step]);
                o[i + step] = _mm256_sub_epi16(d[i], d[i + step]);
            }
        }
        o
    };
    pass(pass(pass(d, 1), 2), 4)
}

/// `scalar::sa8d8` of two 8x8 blocks side by side, added up.
///
/// # Safety
/// AVX2 is available; both blocks are valid for 8 rows of 16 samples.
#[target_feature(enable = "avx2")]
pub unsafe fn sa8d_16x8(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
    // SAFETY: eight rows of sixteen samples are readable per the caller.
    let row = |k: usize| unsafe { _mm256_sub_epi16(wide16(a.add(k * sa)), wide16(b.add(k * sb))) };
    let r = hadamard8([row(0), row(1), row(2), row(3), row(4), row(5), row(6), row(7)]);
    let z = _mm256_setzero_si256();
    // Transpose both 8x8 halves.
    let (mut t, mut u, mut c) = ([z; 8], [z; 8], [z; 8]);
    for i in 0..4 {
        t[2 * i] = _mm256_unpacklo_epi16(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_epi16(r[2 * i], r[2 * i + 1]);
    }
    for i in 0..2 {
        u[4 * i] = _mm256_unpacklo_epi32(t[4 * i], t[4 * i + 2]);
        u[4 * i + 1] = _mm256_unpackhi_epi32(t[4 * i], t[4 * i + 2]);
        u[4 * i + 2] = _mm256_unpacklo_epi32(t[4 * i + 1], t[4 * i + 3]);
        u[4 * i + 3] = _mm256_unpackhi_epi32(t[4 * i + 1], t[4 * i + 3]);
    }
    for i in 0..4 {
        c[2 * i] = _mm256_unpacklo_epi64(u[i], u[i + 4]);
        c[2 * i + 1] = _mm256_unpackhi_epi64(u[i], u[i + 4]);
    }
    let one = _mm256_set1_epi16(1);
    let mut acc = z;
    for v in hadamard8(c) {
        // |v| <= 16320, so the pairwise sums stay positive.
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_abs_epi16(v), one));
    }
    // Each block is rounded on its own.
    let (l, r) = (hsum32(_mm256_castsi256_si128(acc)), hsum32(_mm256_extracti128_si256::<1>(acc)));
    ((l + 2) >> 2) + ((r + 2) >> 2)
}

/// The part of `scalar::hpel_filter`'s row `y` that whole vectors cover: writes `mid`
/// entries and output samples from 0 on and returns how many of each are done.
///
/// # Safety
/// AVX2 is available; `y` is a row `scalar::hpel_filter` may be called for, the caller
/// owns that row of the three half-sample planes, and `mid` holds at least `n + 5`
/// entries where `n` is the width of the filtered part of a row.
#[target_feature(enable = "avx2")]
pub unsafe fn hpel_vertical(p: &Plane, y: isize, mid: &mut [i16]) -> usize {
    let stride = p.stride as isize;
    let total = p.w + 2 * p.pad - 6 + 5;
    assert!(mid.len() >= total);
    let src = p.at(-(p.pad as isize - 3), y) as *const u8;
    let mut i = 0;
    while i + 16 <= total {
        // SAFETY: columns `-2 .. n + 3` of rows `y - 2 ..= y + 3` are inside the padded
        // plane and sixteen of them remain; `mid` has room per the assertion.
        unsafe {
            let r = |k: isize| wide16(src.offset(i as isize - 2 + k * stride));
            let v = tap6(r(-2), r(-1), r(0), r(1), r(2), r(3));
            _mm256_storeu_si256(mid.as_mut_ptr().add(i) as *mut __m256i, v);
        }
        i += 16;
    }
    i
}

/// `a + f - 5 (b + e) + 20 (c + d)`; fits 16 signed bits for 8-bit inputs.
#[inline]
#[target_feature(enable = "avx2")]
fn tap6(a: __m256i, b: __m256i, c: __m256i, d: __m256i, e: __m256i, f: __m256i) -> __m256i {
    let be = _mm256_mullo_epi16(_mm256_add_epi16(b, e), _mm256_set1_epi16(5));
    let cd = _mm256_mullo_epi16(_mm256_add_epi16(c, d), _mm256_set1_epi16(20));
    _mm256_add_epi16(_mm256_sub_epi16(_mm256_add_epi16(a, f), be), cd)
}

/// Sixteen 16-bit lanes to unsigned bytes with saturation.
#[inline]
#[target_feature(enable = "avx2")]
fn narrow(v: __m256i) -> __m128i {
    _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(_mm256_packus_epi16(v, v)))
}

/// The horizontal, vertical and centre outputs of row `y`, from the samples and the
/// complete `mid`; returns the number of samples written.
///
/// # Safety
/// As [`hpel_vertical`].
#[target_feature(enable = "avx2")]
pub unsafe fn hpel_outputs(planes: &[Plane; 4], y: isize, mid: &[i16]) -> usize {
    let p = &planes[0];
    let x0 = -(p.pad as isize - 3);
    let n = p.w + 2 * p.pad - 6;
    assert!(mid.len() >= n + 5);
    let src = p.at(x0, y) as *const u8;
    let (dh, dv, dc) = (planes[1].at(x0, y), planes[2].at(x0, y), planes[3].at(x0, y));
    let r16 = _mm256_set1_epi16(16);
    let r512 = _mm256_set1_epi32(512);
    let (k1m5, k20) = (_mm256_set1_epi32(0xfffb_0001_u32 as i32), _mm256_set1_epi32(20));
    let z = _mm256_setzero_si256();
    let round5 = |v: __m256i| narrow(_mm256_srai_epi16::<5>(_mm256_add_epi16(v, r16)));
    let mut x = 0;
    while x + 16 <= n {
        // SAFETY: sixteen output samples remain in the row; the inputs are the columns
        // `x - 2 .. x + 19` of the padded row and `mid[x .. x + 21]`, `x + 21 <= n + 5`.
        unsafe {
            let r = |k: isize| wide16(src.offset(x as isize + k));
            let h = tap6(r(-2), r(-1), r(0), r(1), r(2), r(3));
            _mm_storeu_si128(dh.add(x) as *mut __m128i, round5(h));
            let l = |k: usize| _mm256_loadu_si256(mid.as_ptr().add(x + k) as *const __m256i);
            _mm_storeu_si128(dv.add(x) as *mut __m128i, round5(l(2)));
            // The pair sums fit 16 signed bits; the weighted sum needs 32.
            let (af, be, cd) =
                (_mm256_add_epi16(l(0), l(5)), _mm256_add_epi16(l(1), l(4)), _mm256_add_epi16(l(2), l(3)));
            let part = |afbe: __m256i, cd0: __m256i| {
                let v = _mm256_add_epi32(_mm256_madd_epi16(afbe, k1m5), _mm256_madd_epi16(cd0, k20));
                _mm256_srai_epi32::<10>(_mm256_add_epi32(v, r512))
            };
            let lo = part(_mm256_unpacklo_epi16(af, be), _mm256_unpacklo_epi16(cd, z));
            let hi = part(_mm256_unpackhi_epi16(af, be), _mm256_unpackhi_epi16(cd, z));
            _mm_storeu_si128(dc.add(x) as *mut __m128i, narrow(_mm256_packs_epi32(lo, hi)));
        }
        x += 16;
    }
    x
}
