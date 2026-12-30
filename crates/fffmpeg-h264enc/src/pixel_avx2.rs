//! AVX2 versions of the pixel kernels that gain most from wider vectors. They are
//! chosen at run time by [`crate::pixel_sse2`]; bit-exact with `pixel::scalar`.
//!
//! The Hadamard kernels work on both 128-bit halves of a register independently: the
//! two halves hold neighbouring 8-sample columns (or the upper and lower half of an
//! 8-sample wide block).
//!
//! The same SATD with AVX-512 was measured and left out: the encoder got 1 % slower with it
//! on two generations of Xeon and 1 % faster on Zen 5.
use crate::frame::Plane;
use crate::pixel::{Edge, Kernels, Quant};
use core::arch::x86_64::*;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Can the functions of this module be called? (Every processor with AVX2 has the bit
/// manipulation instructions as well; a virtual machine may hide them.)
#[inline(always)]
pub fn available() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn detect() -> bool {
        let yes = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt");
        STATE.store(1 + yes as u8, Relaxed);
        yes
    }
    match STATE.load(Relaxed) {
        0 => detect(),
        s => s == 2,
    }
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

/// The second horizontal butterfly joins neighbouring lanes. Its outputs `a + b` and `a - b`
/// have absolute values that add up to twice the larger one of `|a|` and `|b|`.
#[inline]
#[target_feature(enable = "avx2")]
fn larger(u: __m256i, v: __m256i) -> __m256i {
    let (u, v) = (_mm256_abs_epi16(u), _mm256_abs_epi16(v));
    let a = _mm256_blend_epi16::<0xaa>(u, _mm256_slli_epi32::<16>(v));
    let b = _mm256_blend_epi16::<0xaa>(_mm256_srli_epi32::<16>(u), v);
    _mm256_max_epi16(a, b)
}

/// `scalar::satd` (halved sum of absolute 4x4 Hadamard coefficients) of `h` rows. `src`
/// and `pred` return the samples of row `y` as [`rows`] lays them out for width `W`.
#[inline]
#[target_feature(enable = "avx2")]
fn satd_rows<const W: usize>(h: usize, src: impl Fn(usize) -> __m256i, pred: impl Fn(usize) -> __m256i) -> u32 {
    // The first horizontal butterfly while widening: the sums of neighbouring samples
    // in one half of the lanes, their differences in the other.
    let sd = _mm256_set1_epi16(0xff01_u16 as i16);
    let ss = _mm256_set1_epi8(1);
    let k = if W == 16 { _mm256_blend_epi32::<0xf0>(ss, sd) } else { _mm256_blend_epi32::<0xcc>(ss, sd) };
    let row = |y: usize| _mm256_sub_epi16(_mm256_maddubs_epi16(src(y), k), _mm256_maddubs_epi16(pred(y), k));
    let mut acc = _mm256_setzero_si256();
    // Two groups of four rows at once when the block is 8 wide.
    let step = if W == 16 { 4 } else { 8 };
    for y in (0..h).step_by(step) {
        let d = [row(y), row(y + 1), row(y + 2), row(y + 3)];
        let (s01, d01) = (_mm256_add_epi16(d[0], d[1]), _mm256_sub_epi16(d[0], d[1]));
        let (s23, d23) = (_mm256_add_epi16(d[2], d[3]), _mm256_sub_epi16(d[2], d[3]));
        // A lane is at most 8 * 255, the sums over 16 rows at most 8 * 8 * 255.
        acc = _mm256_add_epi16(acc, larger(_mm256_add_epi16(s01, s23), _mm256_sub_epi16(s01, s23)));
        acc = _mm256_add_epi16(acc, larger(_mm256_add_epi16(d01, d23), _mm256_sub_epi16(d01, d23)));
    }
    hsum32(fold128(_mm256_madd_epi16(acc, _mm256_set1_epi16(1))))
}

/// The samples of row `y` for [`satd_rows`]: 16 of them in both halves, or 8 of them twice
/// in the low half and those four rows further down twice in the high half.
///
/// # Safety
/// `W` bytes must be readable at the rows `y` and, for `W` 8, `y + 4`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rows<const W: usize>(p: *const u8, stride: usize, y: usize) -> __m256i {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if W == 16 {
            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(y * stride) as *const __m128i))
        } else {
            let a = _mm256_set1_epi64x((p.add(y * stride) as *const i64).read_unaligned());
            let b = _mm256_set1_epi64x((p.add((y + 4) * stride) as *const i64).read_unaligned());
            _mm256_blend_epi32::<0xf0>(a, b)
        }
    }
}

/// `scalar::satd` for `w` 8 or 16 and `h` a multiple of 8.
///
/// # Safety
/// AVX2 is available; both blocks are valid for `h` rows of `w` samples.
#[target_feature(enable = "avx2")]
pub unsafe fn satd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    debug_assert!((w == 8 || w == 16) && h.is_multiple_of(8));
    // SAFETY: same contract.
    unsafe {
        if w == 16 {
            satd_n::<16>(a, sa, b, sb, h)
        } else {
            satd_n::<8>(a, sa, b, sb, h)
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn satd_n<const W: usize>(a: *const u8, sa: usize, b: *const u8, sb: usize, h: usize) -> u32 {
    // SAFETY: the caller vouches for `h` (8 or 16) rows of `W` samples.
    unsafe { satd_rows::<W>(h, |y| rows::<W>(a, sa, y), |y| rows::<W>(b, sb, y)) }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn satd_avg_n<const W: usize>(
    src: *const u8,
    ss: usize,
    a: *const u8,
    b: *const u8,
    ps: usize,
    h: usize,
) -> u32 {
    // SAFETY: the caller vouches for `h` (8 or 16) rows of `W` samples.
    unsafe {
        satd_rows::<W>(h, |y| rows::<W>(src, ss, y), |y| _mm256_avg_epu8(rows::<W>(a, ps, y), rows::<W>(b, ps, y)))
    }
}

/// 32 / `W` rows of `W` (8 or 16) samples from row `y` on, joined without a shuffle.
///
/// # Safety
/// `W` bytes must be readable at each of those rows.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn stack<const W: usize>(p: *const u8, stride: usize, y: usize) -> __m256i {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if W == 16 {
            let lo = _mm256_castsi128_si256(_mm_loadu_si128(p.add(y * stride) as *const __m128i));
            _mm256_inserti128_si256::<1>(lo, _mm_loadu_si128(p.add((y + 1) * stride) as *const __m128i))
        } else {
            let r = |k: usize| _mm256_set1_epi64x((p.add((y + k) * stride) as *const i64).read_unaligned());
            let (lo, hi) = (_mm256_blend_epi32::<0x0c>(r(0), r(1)), _mm256_blend_epi32::<0xc0>(r(2), r(3)));
            _mm256_blend_epi32::<0xf0>(lo, hi)
        }
    }
}

/// The four sums that `_mm256_sad_epu8` leaves in a register, added up.
#[inline]
#[target_feature(enable = "avx2")]
fn sum_sad(v: __m256i) -> u32 {
    let s = fold128(v);
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_unpackhi_epi64(s, s))) as u32
}

/// `scalar::sad_n` for `h` a multiple of 32 / `W`.
///
/// # Safety
/// AVX2 is available; all blocks are valid for `h` rows of `W` samples.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sad_n<const W: usize, const N: usize>(
    src: *const u8,
    ss: usize,
    p: [*const u8; N],
    ps: usize,
    h: usize,
) -> [u32; N] {
    debug_assert!(h.is_multiple_of(32 / W));
    let mut acc = [_mm256_setzero_si256(); N];
    for y in (0..h).step_by(32 / W) {
        // SAFETY: the rows `y .. y + 32 / W` are below `h`.
        unsafe {
            let s = stack::<W>(src, ss, y);
            for i in 0..N {
                acc[i] = _mm256_add_epi32(acc[i], _mm256_sad_epu8(s, stack::<W>(p[i], ps, y)));
            }
        }
    }
    let mut out = [0; N];
    for i in 0..N {
        out[i] = sum_sad(acc[i]);
    }
    out
}

/// `scalar::sad_avg` for `h` a multiple of 32 / `W`.
///
/// # Safety
/// As [`sad_n`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sad_avg<const W: usize>(src: *const u8, ss: usize, a: *const u8, b: *const u8, ps: usize, h: usize) -> u32 {
    debug_assert!(h.is_multiple_of(32 / W));
    let mut acc = _mm256_setzero_si256();
    for y in (0..h).step_by(32 / W) {
        // SAFETY: the rows `y .. y + 32 / W` are below `h`.
        let (s, m) = unsafe { (stack::<W>(src, ss, y), _mm256_avg_epu8(stack::<W>(a, ps, y), stack::<W>(b, ps, y))) };
        acc = _mm256_add_epi32(acc, _mm256_sad_epu8(s, m));
    }
    sum_sad(acc)
}

/// The motion search's kernels with AVX2.
pub struct Avx2;

impl Kernels for Avx2 {
    #[inline(always)]
    unsafe fn sad_n<const W: usize, const N: usize>(
        src: *const u8,
        ss: usize,
        p: [*const u8; N],
        ps: usize,
        h: usize,
    ) -> [u32; N] {
        // SAFETY: same contract; the caller has checked for AVX2.
        unsafe { sad_n::<W, N>(src, ss, p, ps, h) }
    }
    #[inline(always)]
    unsafe fn sad_avg<const W: usize>(
        src: *const u8,
        ss: usize,
        a: *const u8,
        b: *const u8,
        ps: usize,
        h: usize,
    ) -> u32 {
        // SAFETY: same contract; the caller has checked for AVX2.
        unsafe { sad_avg::<W>(src, ss, a, b, ps, h) }
    }
    #[inline(always)]
    unsafe fn satd<const W: usize>(src: *const u8, ss: usize, a: *const u8, ps: usize, h: usize) -> u32 {
        // SAFETY: same contract; the caller has checked for AVX2.
        unsafe { satd_n::<W>(src, ss, a, ps, h) }
    }
    #[inline(always)]
    unsafe fn satd_avg<const W: usize>(
        src: *const u8,
        ss: usize,
        a: *const u8,
        b: *const u8,
        ps: usize,
        h: usize,
    ) -> u32 {
        // SAFETY: same contract; the caller has checked for AVX2.
        unsafe { satd_avg_n::<W>(src, ss, a, b, ps, h) }
    }
}

/// `scalar::alive_quads`.
///
/// # Safety
/// AVX2 is available; both blocks are valid for 16 rows of 16 samples.
#[target_feature(enable = "avx2")]
pub unsafe fn alive_quads(src: *const u8, ss: usize, pred: *const u8, ps: usize, limit: [i16; 3]) -> u8 {
    let core = |d: [__m256i; 4]| {
        let (a, b) = (_mm256_add_epi16(d[0], d[3]), _mm256_sub_epi16(d[0], d[3]));
        let (e, f) = (_mm256_add_epi16(d[1], d[2]), _mm256_sub_epi16(d[1], d[2]));
        [
            _mm256_add_epi16(a, e),
            _mm256_add_epi16(_mm256_add_epi16(b, b), f),
            _mm256_sub_epi16(a, e),
            _mm256_sub_epi16(b, _mm256_add_epi16(f, f)),
        ]
    };
    // Limits along a column of coefficients, with an even and an odd row frequency.
    let l = |a: i16, b: i16| _mm256_set1_epi32((b as i32) << 16 | a as i32);
    let limits = [l(limit[0], limit[1]), l(limit[1], limit[2])];
    let mut out = 0;
    for half in 0..2 {
        let mut any = _mm256_setzero_si256();
        for y in [8 * half, 8 * half + 4] {
            // SAFETY: sixteen samples of each of the rows are readable per the caller.
            let row =
                |k: usize| unsafe { _mm256_sub_epi16(wide16(src.add((y + k) * ss)), wide16(pred.add((y + k) * ps))) };
            let r = core([row(0), row(1), row(2), row(3)]);
            // Transpose the four blocks: register `k` gets the columns `k`.
            let (t0, t1) = (_mm256_unpacklo_epi16(r[0], r[1]), _mm256_unpackhi_epi16(r[0], r[1]));
            let (t2, t3) = (_mm256_unpacklo_epi16(r[2], r[3]), _mm256_unpackhi_epi16(r[2], r[3]));
            let (u0, u1) = (_mm256_unpacklo_epi32(t0, t2), _mm256_unpackhi_epi32(t0, t2));
            let (v0, v1) = (_mm256_unpacklo_epi32(t1, t3), _mm256_unpackhi_epi32(t1, t3));
            let c = core([
                _mm256_unpacklo_epi64(u0, v0),
                _mm256_unpackhi_epi64(u0, v0),
                _mm256_unpacklo_epi64(u1, v1),
                _mm256_unpackhi_epi64(u1, v1),
            ]);
            let even = _mm256_max_epi16(_mm256_abs_epi16(c[0]), _mm256_abs_epi16(c[2]));
            let odd = _mm256_max_epi16(_mm256_abs_epi16(c[1]), _mm256_abs_epi16(c[3]));
            any = _mm256_or_si256(any, _mm256_cmpgt_epi16(even, limits[0]));
            any = _mm256_or_si256(any, _mm256_cmpgt_epi16(odd, limits[1]));
        }
        let m = _mm256_movemask_epi8(any) as u32;
        out |= ((m & 0xffff != 0) as u8 | ((m >> 16 != 0) as u8) << 1) << (2 * half);
    }
    out
}

/// `scalar::satd_intra`.
///
/// # Safety
/// AVX2 is available; `src` is valid for `N` (4, 8 or 16) rows of `N` samples.
#[target_feature(enable = "avx2")]
pub unsafe fn satd_intra<const N: usize>(src: *const u8, ss: usize, e: &Edge) -> [u32; 4] {
    // Each half of a register is about two blocks side by side: the halves are two pairs in a
    // row of a wide block and two rows of a narrow one (a single block is there four times,
    // so that everything counts as often). A row starts with the first butterfly:
    // sums of neighbours in the lower four lanes, differences in the upper ones.
    let ones = _mm256_set1_epi16(1);
    let k = _mm256_blend_epi32::<0xcc>(_mm256_set1_epi8(1), _mm256_set1_epi16(0xff01_u16 as i16));
    let row = |p: *const u8, stride: usize, y: usize| {
        // SAFETY: `N` samples of the rows `y` and, for `N` 8, `y + 4` are readable.
        let v = unsafe {
            if N == 16 {
                let v = _mm_loadu_si128(p.add(y * stride) as *const __m128i);
                _mm256_permute4x64_epi64::<0x50>(_mm256_castsi128_si256(v))
            } else if N == 8 {
                rows::<8>(p, stride, y)
            } else {
                _mm256_set1_epi32((p.add(y * stride) as *const i32).read_unaligned())
            }
        };
        _mm256_maddubs_epi16(v, k)
    };
    // The second butterfly: all coefficients of a row, in two registers.
    let alternate = _mm256_set1_epi32(0xffff_0001_u32 as i32);
    let both = |v: __m256i| [_mm256_madd_epi16(v, ones), _mm256_madd_epi16(v, alternate)];
    // Four times the transform of the samples above are the coefficients of the first row of
    // the vertical prediction, and those on the left the first column of the horizontal one.
    let t = both(_mm256_slli_epi16::<2>(row(e.top.as_ptr(), 0, 0)));
    let zero = _mm256_setzero_si256();
    let t_ac = _mm256_blend_epi32::<0x33>(t[0], zero);
    let dc = _mm256_blend_epi32::<0xcc>(_mm256_set1_epi32(16 * e.dc as i32), zero);
    let corner = _mm256_set1_epi32(16 * e.corner as i32);
    let mut total = zero;
    // What the prediction changes: the sum of `|c - p| - |c|`.
    let mut change = [zero; 4];
    let mut add = |k: usize, c: __m256i, abs: __m256i, p: __m256i| {
        let d = _mm256_sub_epi32(_mm256_abs_epi32(_mm256_sub_epi32(c, p)), abs);
        change[k] = _mm256_add_epi32(change[k], d);
    };
    for y in (0..N).step_by(if N == 16 { 4 } else { 8 }) {
        let left = |y: usize| {
            let l = |k: usize| 4 * e.left[y + k] as i32;
            let (a, b, c, d) = (l(0) + l(1), l(2) + l(3), l(0) - l(1), l(2) - l(3));
            let (a, b, c, d) = (a + b, a - b, c + d, c - d);
            [_mm_setr_epi32(a, a, b, b), _mm_setr_epi32(c, c, d, d)]
        };
        let (lo, hi) = (left(y), if N == 8 { left(y + 4) } else { left(y) });
        let l = [_mm256_set_m128i(hi[0], lo[0]), _mm256_set_m128i(hi[1], lo[1])];
        let d = [row(src, ss, y), row(src, ss, y + 1), row(src, ss, y + 2), row(src, ss, y + 3)];
        let (s01, d01) = (_mm256_add_epi16(d[0], d[1]), _mm256_sub_epi16(d[0], d[1]));
        let (s23, d23) = (_mm256_add_epi16(d[2], d[3]), _mm256_sub_epi16(d[2], d[3]));
        let r = [
            _mm256_add_epi16(s01, s23),
            _mm256_sub_epi16(s01, s23),
            _mm256_add_epi16(d01, d23),
            _mm256_sub_epi16(d01, d23),
        ];
        // A lane is at most 2 * 8 * 255, the sums over 16 rows at most 8 * 8 * 255.
        total = _mm256_add_epi16(total, _mm256_add_epi16(larger(r[0], r[1]), larger(r[2], r[3])));
        let first = both(r[0]);
        for i in 0..2 {
            let abs = _mm256_abs_epi32(first[i]);
            add(1, first[i], abs, t[i]);
            add(3, first[i], abs, [t_ac, t[1]][i]);
        }
        let col = [0, 2].map(|i| _mm256_madd_epi16(_mm256_unpacklo_epi64(r[i], r[i + 1]), ones));
        let abs = col.map(|c| _mm256_abs_epi32(c));
        add(0, col[0], abs[0], dc);
        add(2, col[0], abs[0], l[0]);
        add(2, col[1], abs[1], l[1]);
        let g = _mm256_sub_epi32(_mm256_add_epi32(l[0], t[0]), corner);
        add(3, col[0], abs[0], _mm256_blend_epi32::<0x33>(l[0], g));
        add(3, col[1], abs[1], l[1]);
    }
    let total = hsum32(fold128(_mm256_madd_epi16(total, ones))) as i32;
    change.map(|c| (total + (hsum32(fold128(c)) as i32 >> 1)) as u32 >> if N == 4 { 2 } else { 0 })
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
pub unsafe fn hpel_outputs(planes: [&Plane; 4], y: isize, mid: &[i16]) -> usize {
    let p = planes[0];
    let x0 = -(p.pad as isize - 3);
    let n = p.w + 2 * p.pad - 6;
    assert!(mid.len() >= n + 5);
    let src = p.at(x0, y) as *const u8;
    let (dh, dv, dc) = (planes[1].at(x0, y), planes[2].at(x0, y), planes[3].at(x0, y));
    let r16 = _mm256_set1_epi16(16);
    let round5 = |v: __m256i| _mm256_srai_epi16::<5>(_mm256_add_epi16(v, r16));
    // The filter over sums of the vertical one, the first of which is `mid[x]`.
    let centre = |x: usize| {
        // SAFETY: the callers below keep to `x + 21 <= mid.len()`.
        let l = |k: usize| unsafe { _mm256_loadu_si256(mid.as_ptr().add(x + k) as *const __m256i) };
        // `(a - 5 b + 20 c + 512) >> 10` in 16 bits. Rounding down in steps is the same as doing it once:
        // `((a - b) / 4 - b + c) / 4 + c` is `(a - 5 b + 20 c) / 16`. The one sum that can leave
        // the range saturates only where the result is far beyond that of a sample.
        let (a, b, c) = (_mm256_add_epi16(l(0), l(5)), _mm256_add_epi16(l(1), l(4)), _mm256_add_epi16(l(2), l(3)));
        let v = _mm256_srai_epi16::<2>(_mm256_sub_epi16(a, b));
        let v = _mm256_srai_epi16::<2>(_mm256_adds_epi16(_mm256_sub_epi16(v, b), c));
        _mm256_srai_epi16::<6>(_mm256_add_epi16(_mm256_add_epi16(v, c), _mm256_set1_epi16(32)))
    };
    let pack = |a: __m256i, b: __m256i| _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(a, b));
    let pair = |a: i8, b: i8| _mm256_set1_epi16(i16::from_le_bytes([a as u8, b as u8]));
    let (k0, k1, k2) = (pair(1, -5), pair(20, 20), pair(-5, 1));
    let mix = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15));
    let mut x = 0;
    while x + 32 <= n {
        // SAFETY: 32 output samples remain in the row; the inputs are the columns `x - 2 .. x + 35` of the
        // padded row, which ends at `n + 3`, and `mid[x .. x + 37]`, `x + 37 <= n + 5`.
        unsafe {
            // Every other sample in 16 lanes.
            let half = |at: isize| {
                let r = |k: isize| _mm256_loadu_si256(src.offset(x as isize + at + k) as *const __m256i);
                let v = _mm256_add_epi16(_mm256_maddubs_epi16(r(-2), k0), _mm256_maddubs_epi16(r(2), k2));
                round5(_mm256_add_epi16(v, _mm256_maddubs_epi16(r(0), k1)))
            };
            let h = _mm256_shuffle_epi8(_mm256_packus_epi16(half(0), half(1)), mix);
            _mm256_storeu_si256(dh.add(x) as *mut __m256i, h);
            let l = |k: usize| round5(_mm256_loadu_si256(mid.as_ptr().add(x + k) as *const __m256i));
            _mm256_storeu_si256(dv.add(x) as *mut __m256i, pack(l(2), l(18)));
            _mm256_storeu_si256(dc.add(x) as *mut __m256i, pack(centre(x), centre(x + 16)));
        }
        x += 32;
    }
    while x + 16 <= n {
        // SAFETY: sixteen output samples remain in the row; the inputs are the columns
        // `x - 2 .. x + 19` of the padded row and `mid[x .. x + 21]`, `x + 21 <= n + 5`.
        unsafe {
            let r = |k: isize| wide16(src.offset(x as isize + k));
            let h = tap6(r(-2), r(-1), r(0), r(1), r(2), r(3));
            _mm_storeu_si128(dh.add(x) as *mut __m128i, narrow(round5(h)));
            let l = _mm256_loadu_si256(mid.as_ptr().add(x + 2) as *const __m256i);
            _mm_storeu_si128(dv.add(x) as *mut __m128i, narrow(round5(l)));
            _mm_storeu_si128(dc.add(x) as *mut __m128i, narrow(centre(x)));
        }
        x += 16;
    }
    x
}

/// `scalar::quant16` of a register full of coefficients.
#[inline]
#[target_feature(enable = "avx2")]
fn quant(c: __m256i, mf: __m256i, bias: __m256i, shift: __m128i) -> __m256i {
    let a = _mm256_abs_epi16(c);
    let (pl, ph) = (_mm256_mullo_epi16(a, mf), _mm256_mulhi_epu16(a, mf));
    let lo = _mm256_srl_epi32(_mm256_add_epi32(_mm256_unpacklo_epi16(pl, ph), bias), shift);
    let hi = _mm256_srl_epi32(_mm256_add_epi32(_mm256_unpackhi_epi16(pl, ph), bias), shift);
    // The sums stay below 2^31, so the signed saturation clamps what exceeds 16 bits to
    // 32767 and the minimum finishes the job.
    let l = _mm256_min_epi16(_mm256_packs_epi32(lo, hi), _mm256_set1_epi16(2047));
    _mm256_sign_epi16(l, c)
}

/// Bit `i` is set when lane `i` of `a`, then `b`, is not zero.
#[inline]
#[target_feature(enable = "avx2")]
fn nonzero(a: __m256i, b: __m256i) -> u32 {
    let z = _mm256_cmpeq_epi8(_mm256_packs_epi16(a, b), _mm256_setzero_si256());
    !_mm256_movemask_epi8(_mm256_permute4x64_epi64::<0xd8>(z)) as u32
}

/// # Safety
/// AVX2 is available; otherwise as `pixel::residual4`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub unsafe fn residual4<const DC: bool>(
    src: *const u8,
    ss: usize,
    pred: *const u8,
    ps: usize,
    out: &mut [i16; 64],
    q: Quant<16>,
) -> ([i16; 4], u64) {
    // Rows `y` and `y + 4` of the residual in the two halves.
    // SAFETY: rows below 8 of both blocks are readable for 8 samples.
    let row = |y: usize| unsafe {
        let pair = |p: *const u8, s: usize| {
            let r = |y: usize| _mm_loadl_epi64(p.add(y * s) as *const __m128i);
            _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(r(y), r(y + 4)))
        };
        _mm256_sub_epi16(pair(src, ss), pair(pred, ps))
    };
    let fwd = |d: [__m256i; 4]| {
        let a0 = _mm256_add_epi16(d[0], d[3]);
        let a1 = _mm256_add_epi16(d[1], d[2]);
        let a2 = _mm256_sub_epi16(d[1], d[2]);
        let a3 = _mm256_sub_epi16(d[0], d[3]);
        [
            _mm256_add_epi16(a0, a1),
            _mm256_add_epi16(_mm256_add_epi16(a3, a3), a2),
            _mm256_sub_epi16(a0, a1),
            _mm256_sub_epi16(a3, _mm256_add_epi16(a2, a2)),
        ]
    };
    let v = fwd(transpose4x4(fwd(transpose4x4([row(0), row(1), row(2), row(3)]))));
    let (l01, l23) = (_mm256_unpacklo_epi64(v[0], v[1]), _mm256_unpacklo_epi64(v[2], v[3]));
    let (h01, h23) = (_mm256_unpackhi_epi64(v[0], v[1]), _mm256_unpackhi_epi64(v[2], v[3]));
    let mut c = [
        _mm256_permute2x128_si256::<0x20>(l01, l23),
        _mm256_permute2x128_si256::<0x20>(h01, h23),
        _mm256_permute2x128_si256::<0x31>(l01, l23),
        _mm256_permute2x128_si256::<0x31>(h01, h23),
    ];
    let mut dc = [0i16; 4];
    if DC {
        let no_dc = _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        for (c, dc) in c.iter_mut().zip(&mut dc) {
            *dc = _mm_cvtsi128_si32(_mm256_castsi256_si128(*c)) as i16;
            *c = _mm256_and_si256(*c, no_dc);
        }
    }
    // SAFETY: `mf` holds sixteen values.
    let mf = unsafe { _mm256_loadu_si256(q.mf.as_ptr() as *const __m256i) };
    let (bias, shift) = (_mm256_set1_epi32(q.bias as i32), _mm_cvtsi32_si128(q.shift as i32));
    let l = c.map(|c| quant(c, mf, bias, shift));
    for (o, l) in out.as_chunks_mut::<16>().0.iter_mut().zip(l) {
        // SAFETY: a chunk holds sixteen values.
        unsafe { _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, l) };
    }
    (dc, nonzero(l[0], l[1]) as u64 | (nonzero(l[2], l[3]) as u64) << 32)
}

/// See `pixel::scan4x4`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub fn scan4x4(c: &[i16; 64], out: &mut [i16; 64]) -> (u64, u64) {
    // The levels that stay in their half of the block, and the one that comes from the other.
    const N: i8 = -1;
    let stay = _mm256_setr_epi8(
        0, 1, 2, 3, 8, 9, N, N, 10, 11, 4, 5, 6, 7, 12, 13, 2, 3, 8, 9, 10, 11, 4, 5, N, N, 6, 7, 12, 13, 14, 15,
    );
    let come = _mm256_setr_epi8(
        N, N, N, N, N, N, 0, 1, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, 14, 15, N, N, N, N, N, N,
    );
    let mut l = [_mm256_setzero_si256(); 4];
    for ((l, c), o) in l.iter_mut().zip(c.as_chunks::<16>().0).zip(out.as_chunks_mut::<16>().0) {
        // SAFETY: both chunks hold sixteen values.
        unsafe {
            let v = _mm256_loadu_si256(c.as_ptr() as *const __m256i);
            let swapped = _mm256_permute2x128_si256::<1>(v, v);
            *l = _mm256_or_si256(_mm256_shuffle_epi8(v, stay), _mm256_shuffle_epi8(swapped, come));
            _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, *l);
        }
    }
    let mask = |l: [__m256i; 4]| nonzero(l[0], l[1]) as u64 | (nonzero(l[2], l[3]) as u64) << 32;
    (mask(l), mask(l.map(|l| _mm256_srli_epi16::<1>(_mm256_abs_epi16(l)))))
}

/// See `pixel::add_residual4`: the four blocks at once.
///
/// # Safety
/// AVX2 is available; `dst` is valid for 8 rows of 8 samples.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub unsafe fn add_residual4(
    _: &crate::px::Dsp,
    dst: *mut u8,
    stride: usize,
    c: &mut [i16; 64],
    v: &[u8; 16],
    shift: u32,
    dc: Option<&[i16; 4]>,
) {
    // SAFETY: `v` holds sixteen values.
    let v = unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(v.as_ptr() as *const __m128i)) };
    let shift = _mm_cvtsi32_si128(shift as i32);
    let mut d = [_mm256_setzero_si256(); 4];
    for (k, (d, c)) in d.iter_mut().zip(c.as_chunks::<16>().0).enumerate() {
        // SAFETY: a chunk holds sixteen values.
        let c = unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) };
        *d = _mm256_sll_epi16(_mm256_mullo_epi16(c, v), shift);
        if let Some(dc) = dc {
            *d = _mm256_or_si256(*d, _mm256_zextsi128_si256(_mm_cvtsi32_si128(dc[k] as u16 as i32)));
        }
    }
    // Columns 0 and 1, and 2 and 3, of the blocks `a` and `b`.
    let columns = |a: __m256i, b: __m256i| {
        let (p, q) = (_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
        let (l, h) = (_mm256_unpacklo_epi16(p, q), _mm256_unpackhi_epi16(p, q));
        (_mm256_unpacklo_epi16(l, h), _mm256_unpackhi_epi16(l, h))
    };
    let ((l01, l23), (r01, r23)) = (columns(d[0], d[2]), columns(d[1], d[3]));
    let pass = |d: [__m256i; 4]| {
        let e0 = _mm256_add_epi16(d[0], d[2]);
        let e1 = _mm256_sub_epi16(d[0], d[2]);
        let e2 = _mm256_sub_epi16(_mm256_srai_epi16::<1>(d[1]), d[3]);
        let e3 = _mm256_add_epi16(d[1], _mm256_srai_epi16::<1>(d[3]));
        [_mm256_add_epi16(e0, e3), _mm256_add_epi16(e1, e2), _mm256_sub_epi16(e1, e2), _mm256_sub_epi16(e0, e3)]
    };
    let r = pass(transpose4x4(pass([
        _mm256_unpacklo_epi64(l01, r01),
        _mm256_unpackhi_epi64(l01, r01),
        _mm256_unpacklo_epi64(l23, r23),
        _mm256_unpackhi_epi64(l23, r23),
    ])));
    // Rows `y` and `y + 4` in the two halves. (The sum saturates where the sample is clipped either way.)
    let row = |y: usize| {
        // SAFETY: rows below 8 are readable for 8 samples.
        let p = unsafe {
            let r = |y: usize| _mm_loadl_epi64(dst.add(y * stride) as *const __m128i);
            _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(r(y), r(y + 4)))
        };
        _mm256_add_epi16(p, _mm256_srai_epi16::<6>(_mm256_adds_epi16(r[y], _mm256_set1_epi16(32))))
    };
    for y in [0, 2] {
        let both = _mm256_packus_epi16(row(y), row(y + 1));
        for (y, v) in [(y, _mm256_castsi256_si128(both)), (y + 4, _mm256_extracti128_si256::<1>(both))] {
            // SAFETY: as above, for writing.
            unsafe {
                _mm_storel_epi64(dst.add(y * stride) as *mut __m128i, v);
                _mm_storel_epi64(dst.add((y + 1) * stride) as *mut __m128i, _mm_unpackhi_epi64(v, v));
            }
        }
    }
}

/// Transpose the 4x4 matrix in every quarter.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose4x4(r: [__m256i; 4]) -> [__m256i; 4] {
    let (l0, l1) = (_mm256_unpacklo_epi16(r[0], r[1]), _mm256_unpacklo_epi16(r[2], r[3]));
    let (h0, h1) = (_mm256_unpackhi_epi16(r[0], r[1]), _mm256_unpackhi_epi16(r[2], r[3]));
    let (l01, l23) = (_mm256_unpacklo_epi32(l0, l1), _mm256_unpackhi_epi32(l0, l1));
    let (h01, h23) = (_mm256_unpacklo_epi32(h0, h1), _mm256_unpackhi_epi32(h0, h1));
    [
        _mm256_unpacklo_epi64(l01, h01),
        _mm256_unpackhi_epi64(l01, h01),
        _mm256_unpacklo_epi64(l23, h23),
        _mm256_unpackhi_epi64(l23, h23),
    ]
}

/// # Safety
/// AVX2 is available; otherwise as `pixel::residual8`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub unsafe fn residual8(
    src: *const u8,
    ss: usize,
    pred: *const u8,
    ps: usize,
    out: &mut [i16; 64],
    q: Quant<64>,
) -> u64 {
    // SAFETY: both blocks are valid for 8 rows of 8 samples, `out` for 64 values.
    unsafe { crate::pixel::scalar::diff::<8>(src, ss, pred, ps, out.as_mut_ptr()) };
    fdct8(out);
    let (bias, shift) = (_mm256_set1_epi32(q.bias as i32), _mm_cvtsi32_si128(q.shift as i32));
    let mut l = [_mm256_setzero_si256(); 4];
    let (o, _) = out.as_chunks_mut::<16>();
    for ((l, o), m) in l.iter_mut().zip(o).zip(q.mf.as_chunks::<16>().0) {
        // SAFETY: both chunks hold sixteen values.
        unsafe {
            let p = o.as_mut_ptr() as *mut __m256i;
            *l = quant(_mm256_loadu_si256(p), _mm256_loadu_si256(m.as_ptr() as *const __m256i), bias, shift);
            _mm256_storeu_si256(p, *l);
        }
    }
    nonzero(l[0], l[1]) as u64 | (nonzero(l[2], l[3]) as u64) << 32
}

/// One dimension of the 8x8 forward transform (`transform::fwd8_v`), on sixteen columns.
#[inline]
#[target_feature(enable = "avx2")]
fn fwd8(x: [__m256i; 8]) -> [__m256i; 8] {
    let (add, sub) = (|a, b| _mm256_add_epi16(a, b), |a, b| _mm256_sub_epi16(a, b));
    let half = |a| _mm256_srai_epi16::<1>(a);
    let quarter = |a| _mm256_srai_epi16::<2>(a);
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
}

/// Transpose the 8x8 matrix in each half.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose8(m: [__m256i; 8]) -> [__m256i; 8] {
    let mut m = m;
    // Three rounds of interleaving the first and the second half.
    for _ in 0..3 {
        let mut t = m;
        for i in 0..4 {
            t[2 * i] = _mm256_unpacklo_epi16(m[i], m[i + 4]);
            t[2 * i + 1] = _mm256_unpackhi_epi16(m[i], m[i + 4]);
        }
        m = t;
    }
    m
}

/// `transform::fdct8`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub fn fdct8(b: &mut [i16; 64]) {
    let (rows, _) = b.as_chunks_mut::<8>();
    // SAFETY: a row is eight values.
    let d =
        std::array::from_fn(|y| unsafe { _mm256_castsi128_si256(_mm_loadu_si128(rows[y].as_ptr() as *const __m128i)) });
    let v = fwd8(transpose8(fwd8(transpose8(d))));
    for (row, v) in rows.iter_mut().zip(v) {
        // SAFETY: as above.
        unsafe { _mm_storeu_si128(row.as_mut_ptr() as *mut __m128i, _mm256_castsi256_si128(v)) };
    }
}

/// [`residual8`] of two blocks side by side.
///
/// # Safety
/// AVX2 is available; both blocks must be valid for 8 rows of 16 samples.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub unsafe fn residual8_pair(
    src: *const u8,
    ss: usize,
    pred: *const u8,
    ps: usize,
    out: &mut [[i16; 64]; 2],
    q: Quant<64>,
) -> [u64; 2] {
    // SAFETY: rows below 8 of both blocks are readable for 16 samples.
    let d = [0, 1, 2, 3, 4, 5, 6, 7]
        .map(|y| unsafe { _mm256_sub_epi16(wide16(src.add(y * ss)), wide16(pred.add(y * ps))) });
    let v = fwd8(transpose8(fwd8(transpose8(d))));
    let (bias, shift) = (_mm256_set1_epi32(q.bias as i32), _mm_cvtsi32_si128(q.shift as i32));
    let [a, b] = out;
    let mut mask = [0; 2];
    for y in (0..8).step_by(2) {
        let row = |y: usize| {
            let mf: &[u16; 8] = q.mf[8 * y..8 * y + 8].try_into().expect("eight values");
            // SAFETY: `mf` holds eight values.
            let mf = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(mf.as_ptr() as *const __m128i)) };
            quant(v[y], mf, bias, shift)
        };
        let (l0, l1) = (row(y), row(y + 1));
        let pair = [_mm256_permute2x128_si256::<0x20>(l0, l1), _mm256_permute2x128_si256::<0x31>(l0, l1)];
        for (o, l) in [&mut *a, &mut *b].into_iter().zip(pair) {
            let o: &mut [i16; 16] = (&mut o[8 * y..8 * y + 16]).try_into().expect("sixteen values");
            // SAFETY: `o` holds sixteen values.
            unsafe { _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, l) };
        }
        let nz = nonzero(pair[0], pair[1]);
        mask[0] |= (nz as u16 as u64) << (8 * y);
        mask[1] |= (nz as u64 >> 16) << (8 * y);
    }
    mask
}

/// `scalar::var_sums` for `w` 16.
///
/// # Safety
/// AVX2 is available; the block is valid for `h` rows of 16 samples.
#[target_feature(enable = "avx2")]
pub unsafe fn var_sums16(a: *const u8, sa: usize, h: usize) -> (u32, u32) {
    debug_assert!(h.is_multiple_of(2));
    let (z, ones) = (_mm256_setzero_si256(), _mm256_set1_epi16(1));
    let (mut s, mut ss) = (z, z);
    for y in (0..h).step_by(2) {
        // SAFETY: rows `y` and `y + 1` are below `h`.
        let v = unsafe { stack::<16>(a, sa, y) };
        let (lo, hi) = (_mm256_unpacklo_epi8(v, z), _mm256_unpackhi_epi8(v, z));
        // (a lane gets at most 16 sums of two samples)
        s = _mm256_add_epi16(s, _mm256_add_epi16(lo, hi));
        ss = _mm256_add_epi32(ss, _mm256_add_epi32(_mm256_madd_epi16(lo, lo), _mm256_madd_epi16(hi, hi)));
    }
    (hsum32(fold128(_mm256_madd_epi16(s, ones))), hsum32(fold128(ss)))
}
