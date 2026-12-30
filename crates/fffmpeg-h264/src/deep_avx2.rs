//! AVX2 kernels for the table of `deep`: the same results as its plain loops, which stay
//! the reference. Samples of up to 12 bits fit signed 16-bit lanes in the deblocking filter;
//! interpolation with 16-bit lanes is for 10 bits only.
//!
//! All functions need AVX2, and the memory that the entry of [`Dsp`] they stand for asks for.
use crate::deep::Px;
use crate::dsp::{ChromaMcFn, Dsp, QpelFn};
use std::arch::x86_64::*;

type V = __m256i;

/// `N` samples (2, 4, 8 or 16) at `p` in the low 16-bit lanes; the other lanes are 0.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load<const N: usize>(p: *const u8) -> V {
    // SAFETY: the caller guarantees `N` samples of two bytes.
    unsafe {
        match N {
            16 => _mm256_loadu_si256(p as *const V),
            8 => _mm256_zextsi128_si256(_mm_loadu_si128(p as *const __m128i)),
            4 => _mm256_zextsi128_si256(_mm_loadl_epi64(p as *const __m128i)),
            _ => _mm256_zextsi128_si256(_mm_cvtsi32_si128((p as *const i32).read_unaligned())),
        }
    }
}

/// The other way round.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store<const N: usize>(p: *mut u8, v: V) {
    let low = _mm256_castsi256_si128(v);
    // SAFETY: the caller guarantees `N` samples of two bytes.
    unsafe {
        match N {
            16 => _mm256_storeu_si256(p as *mut V, v),
            8 => _mm_storeu_si128(p as *mut __m128i, low),
            4 => _mm_storel_epi64(p as *mut __m128i, low),
            _ => (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(low)),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn top<const BITS: u32>() -> V {
    _mm256_set1_epi16(((1i32 << BITS) - 1) as i16)
}

// ---------------------------------------------------------------------------------
// Interpolation, 10 bits
// ---------------------------------------------------------------------------------

/// `a - 5b + 20c + 20d - 5e + f` modulo 2^16.
#[inline]
#[target_feature(enable = "avx2")]
fn tap6(a: V, b: V, c: V, d: V, e: V, f: V) -> V {
    let inner = _mm256_sub_epi16(_mm256_slli_epi16::<2>(_mm256_add_epi16(c, d)), _mm256_add_epi16(b, e));
    let five = _mm256_add_epi16(_mm256_slli_epi16::<2>(inner), inner);
    _mm256_add_epi16(_mm256_add_epi16(a, f), five)
}

/// The filter over six blocks `step` bytes apart, `p` at the third.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tap6_at<const W: usize>(p: *const u8, step: isize) -> V {
    // SAFETY: the caller guarantees the samples.
    let l = |k: isize| unsafe { load::<W>(p.offset(k * step)) };
    tap6(l(-2), l(-1), l(0), l(1), l(2), l(3))
}

/// A row of half samples between those `step` bytes apart.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn half<const W: usize>(p: *const u8, step: isize) -> V {
    // SAFETY: forwarded.
    let v = unsafe { tap6_at::<W>(p, step) };
    // The sum is within -10230..=42966: with 10240 more it is an unsigned number, and
    // taking 320 off after the shift saturates at 0.
    let v = _mm256_srli_epi16::<5>(_mm256_add_epi16(v, _mm256_set1_epi16(10240 + 16)));
    _mm256_min_epu16(_mm256_subs_epu16(v, _mm256_set1_epi16(320)), top::<10>())
}

/// What is taken off the sums of the first pass of [`centre`] so that they fit.
const BIAS: i32 = 16384;

/// A row of half samples in both directions from six rows of the first pass.
#[inline]
#[target_feature(enable = "avx2")]
fn centre(t: &[V; 6]) -> V {
    let (k0, k1, k2) = (_mm256_set1_epi32(-5 << 16 | 1), _mm256_set1_epi16(20), _mm256_set1_epi32(1 << 16 | 0xfffb));
    let round = _mm256_set1_epi32(BIAS * 32 + 512);
    let sum = |a: V, b: V, c: V| {
        let s = _mm256_add_epi32(_mm256_madd_epi16(a, k0), _mm256_madd_epi16(b, k1));
        _mm256_srai_epi32::<10>(_mm256_add_epi32(_mm256_add_epi32(s, _mm256_madd_epi16(c, k2)), round))
    };
    let lo =
        sum(_mm256_unpacklo_epi16(t[0], t[1]), _mm256_unpacklo_epi16(t[2], t[3]), _mm256_unpacklo_epi16(t[4], t[5]));
    let hi =
        sum(_mm256_unpackhi_epi16(t[0], t[1]), _mm256_unpackhi_epi16(t[2], t[3]), _mm256_unpackhi_epi16(t[4], t[5]));
    _mm256_min_epu16(_mm256_packus_epi32(lo, hi), top::<10>())
}

#[target_feature(enable = "avx2")]
unsafe fn qpel<const W: usize, const H: usize, const MX: usize, const MY: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    st: isize,
) {
    let (right, below) = (if MX == 3 { 2 } else { 0 }, if MY == 3 { st } else { 0 });
    // SAFETY: the caller guarantees the block and a margin of 2 / 3 samples around it.
    unsafe {
        let first = |y: isize| _mm256_sub_epi16(tap6_at::<W>(src.offset(y * st), 2), _mm256_set1_epi16(BIAS as i16));
        // The last rows of the first pass, where the position needs both.
        let both = MX == 2 && MY != 0 || MY == 2 && MX != 0;
        let mut t = [_mm256_setzero_si256(); 6];
        if both {
            for (k, t) in t[1..].iter_mut().enumerate() {
                *t = first(k as isize - 2);
            }
        }
        for y in 0..H as isize {
            let s = src.offset(y * st);
            if both {
                t = [t[1], t[2], t[3], t[4], t[5], first(y + 3)];
            }
            let v = match (MX, MY) {
                (0, 0) => load::<W>(s),
                (2, 0) => half::<W>(s, 2),
                (0, 2) => half::<W>(s, st),
                (2, 2) => centre(&t),
                (_, 0) => _mm256_avg_epu16(half::<W>(s, 2), load::<W>(s.offset(right))),
                (0, _) => _mm256_avg_epu16(half::<W>(s, st), load::<W>(s.offset(below))),
                (2, _) => _mm256_avg_epu16(half::<W>(s.offset(below), 2), centre(&t)),
                (_, 2) => _mm256_avg_epu16(half::<W>(s.offset(right), st), centre(&t)),
                _ => _mm256_avg_epu16(half::<W>(s.offset(below), 2), half::<W>(s.offset(right), st)),
            };
            let d = dst.offset(y * st);
            store::<W>(d, if AVG { _mm256_avg_epu16(load::<W>(d), v) } else { v });
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn chroma<const W: usize, const AVG: bool>(dst: *mut u8, src: *const u8, st: isize, h: i32, mx: i32, my: i32) {
    // With weights that add up to 64 the sums of 10-bit samples fit unsigned 16-bit numbers.
    let k = |v: i32| _mm256_set1_epi16(v as i16);
    let (a, b, c, d) = (k((8 - mx) * (8 - my)), k(mx * (8 - my)), k((8 - mx) * my), k(mx * my));
    // A column or a row that has no weight is not read.
    let (right, below) = (if mx != 0 { 2 } else { 0 }, if my != 0 { st } else { 0 });
    for y in 0..h as isize {
        // SAFETY: the caller guarantees the block, and a column and a row more where they have weight.
        unsafe {
            let (s, t, o) = (src.offset(y * st), src.offset(y * st + below), dst.offset(y * st));
            let m = |p: *const u8, k: V| _mm256_mullo_epi16(load::<W>(p), k);
            let v = _mm256_add_epi16(
                _mm256_add_epi16(m(s, a), m(s.offset(right), b)),
                _mm256_add_epi16(m(t, c), m(t.offset(right), d)),
            );
            let v = _mm256_srli_epi16::<6>(_mm256_add_epi16(v, _mm256_set1_epi16(32)));
            store::<W>(o, if AVG { _mm256_avg_epu16(load::<W>(o), v) } else { v });
        }
    }
}

// ---------------------------------------------------------------------------------
// Weighted prediction
// ---------------------------------------------------------------------------------

/// `(a * wa + b * wb + offset) >> shift`, limited to the range of the samples.
#[inline]
#[target_feature(enable = "avx2")]
fn weigh<const BITS: u32>(a: V, b: V, w: V, offset: V, shift: __m128i) -> V {
    let f = |v: V| _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(v, w), offset), shift);
    let v = _mm256_packus_epi32(f(_mm256_unpacklo_epi16(a, b)), f(_mm256_unpackhi_epi16(a, b)));
    _mm256_min_epu16(v, top::<BITS>())
}

#[inline]
#[target_feature(enable = "avx2")]
fn pair(a: i32, b: i32) -> V {
    _mm256_set1_epi32(b << 16 | (a & 0xffff))
}

#[target_feature(enable = "avx2")]
unsafe fn weight<const W: usize, const BITS: u32>(p: *mut u8, st: isize, h: i32, denom: i32, weight: i32, offset: i32) {
    let offset = (offset << denom) + if denom > 0 { 1 << (denom - 1) } else { 0 };
    let (w, o, s) = (pair(weight, 0), _mm256_set1_epi32(offset), _mm_cvtsi32_si128(denom));
    for y in 0..h as isize {
        // SAFETY: the caller guarantees the block.
        unsafe {
            let p = p.offset(y * st);
            store::<W>(p, weigh::<BITS>(load::<W>(p), _mm256_setzero_si256(), w, o, s));
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn biweight<const W: usize, const BITS: u32>(
    dst: *mut u8,
    src: *const u8,
    st: isize,
    h: i32,
    denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    let o = _mm256_set1_epi32(((2 * offset) | 1) << denom);
    let (w, s) = (pair(weightd, weights), _mm_cvtsi32_si128(denom + 1));
    for y in 0..h as isize {
        // SAFETY: the caller guarantees both blocks.
        unsafe {
            let d = dst.offset(y * st);
            store::<W>(d, weigh::<BITS>(load::<W>(d), load::<W>(src.offset(y * st)), w, o, s));
        }
    }
}

// ---------------------------------------------------------------------------------
// Inverse transforms with 32-bit coefficients
// ---------------------------------------------------------------------------------

/// Eight samples as 32-bit numbers.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load8_32<P: Px>(p: *const u8) -> V {
    // SAFETY: the caller guarantees eight samples.
    unsafe {
        if size_of::<P>() == 1 {
            _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i))
        } else {
            _mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i))
        }
    }
}

/// Four samples as 32-bit numbers.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load4_32<P: Px>(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees four samples.
    unsafe {
        if size_of::<P>() == 1 {
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128((p as *const i32).read_unaligned()))
        } else {
            _mm_cvtepu16_epi32(_mm_loadl_epi64(p as *const __m128i))
        }
    }
}

/// Store `N` samples (4 or 8) from 16-bit lanes with values of up to 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn put<P: Px, const N: usize, const BITS: u32>(p: *mut u8, v: __m128i) {
    let v = _mm_min_epu16(v, _mm_set1_epi16(((1i32 << BITS) - 1) as i16));
    // SAFETY: the caller guarantees `N` samples.
    unsafe {
        match (size_of::<P>(), N) {
            (1, 4) => (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(v, v))),
            (1, _) => _mm_storel_epi64(p as *mut __m128i, _mm_packus_epi16(v, v)),
            (_, 4) => _mm_storel_epi64(p as *mut __m128i, v),
            _ => _mm_storeu_si128(p as *mut __m128i, v),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose4(r: [__m128i; 4]) -> [__m128i; 4] {
    let (a, b) = (_mm_unpacklo_epi32(r[0], r[1]), _mm_unpacklo_epi32(r[2], r[3]));
    let (c, d) = (_mm_unpackhi_epi32(r[0], r[1]), _mm_unpackhi_epi32(r[2], r[3]));
    [_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b), _mm_unpacklo_epi64(c, d), _mm_unpackhi_epi64(c, d)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose8(r: [V; 8]) -> [V; 8] {
    let lo = |a: V, b: V| _mm256_unpacklo_epi32(a, b);
    let hi = |a: V, b: V| _mm256_unpackhi_epi32(a, b);
    let t = [
        lo(r[0], r[1]),
        lo(r[2], r[3]),
        lo(r[4], r[5]),
        lo(r[6], r[7]),
        hi(r[0], r[1]),
        hi(r[2], r[3]),
        hi(r[4], r[5]),
        hi(r[6], r[7]),
    ];
    let q = |a: V, b: V| (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
    let ((a0, a1), (b0, b1)) = (q(t[0], t[1]), q(t[2], t[3]));
    let ((a2, a3), (b2, b3)) = (q(t[4], t[5]), q(t[6], t[7]));
    let l = |a: V, b: V| _mm256_permute2x128_si256::<0x20>(a, b);
    let h = |a: V, b: V| _mm256_permute2x128_si256::<0x31>(a, b);
    [l(a0, b0), l(a1, b1), l(a2, b2), l(a3, b3), h(a0, b0), h(a1, b1), h(a2, b2), h(a3, b3)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct4_pass(d: [__m128i; 4]) -> [__m128i; 4] {
    let e0 = _mm_add_epi32(d[0], d[2]);
    let e1 = _mm_sub_epi32(d[0], d[2]);
    let e2 = _mm_sub_epi32(_mm_srai_epi32::<1>(d[1]), d[3]);
    let e3 = _mm_add_epi32(d[1], _mm_srai_epi32::<1>(d[3]));
    [_mm_add_epi32(e0, e3), _mm_add_epi32(e1, e2), _mm_sub_epi32(e1, e2), _mm_sub_epi32(e0, e3)]
}

#[target_feature(enable = "avx2")]
unsafe fn idct4<P: Px, const TR: bool, const BITS: u32>(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = block as *mut __m128i;
    // SAFETY: the caller guarantees 16 coefficients of 32 bits and a block of 4x4 samples.
    unsafe {
        let mut d: [__m128i; 4] =
            [_mm_loadu_si128(b), _mm_loadu_si128(b.add(1)), _mm_loadu_si128(b.add(2)), _mm_loadu_si128(b.add(3))];
        for k in 0..4 {
            _mm_storeu_si128(b.add(k), _mm_setzero_si128());
        }
        if !TR {
            d = transpose4(d);
        }
        let r = idct4_pass(transpose4(idct4_pass(d)));
        for (y, r) in r.into_iter().enumerate() {
            let p = dst.offset(y as isize * stride);
            let v = _mm_srai_epi32::<6>(_mm_add_epi32(r, _mm_set1_epi32(32)));
            let v = _mm_add_epi32(load4_32::<P>(p), v);
            put::<P, 4, BITS>(p, _mm_packus_epi32(v, v));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct8_pass(v: [V; 8]) -> [V; 8] {
    let add = |a: V, b: V| _mm256_add_epi32(a, b);
    let sub = |a: V, b: V| _mm256_sub_epi32(a, b);
    let half = |a: V| _mm256_srai_epi32::<1>(a);
    let quarter = |a: V| _mm256_srai_epi32::<2>(a);
    let (a0, a4) = (add(v[0], v[4]), sub(v[0], v[4]));
    let (a2, a6) = (sub(half(v[2]), v[6]), add(v[2], half(v[6])));
    let (b0, b2, b4, b6) = (add(a0, a6), add(a4, a2), sub(a4, a2), sub(a0, a6));
    let a1 = sub(sub(sub(v[5], v[3]), v[7]), half(v[7]));
    let a3 = sub(sub(add(v[1], v[7]), v[3]), half(v[3]));
    let a5 = add(add(sub(v[7], v[1]), v[5]), half(v[5]));
    let a7 = add(add(add(v[3], v[5]), v[1]), half(v[1]));
    let (b1, b7) = (add(a1, quarter(a7)), sub(a7, quarter(a1)));
    let (b3, b5) = (add(a3, quarter(a5)), sub(quarter(a3), a5));
    [add(b0, b7), add(b2, b5), add(b4, b3), add(b6, b1), sub(b6, b1), sub(b4, b3), sub(b2, b5), sub(b0, b7)]
}

#[target_feature(enable = "avx2")]
unsafe fn idct8<P: Px, const TR: bool, const BITS: u32>(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = block as *mut V;
    // SAFETY: the caller guarantees 64 coefficients of 32 bits and a block of 8x8 samples.
    unsafe {
        let mut d = [_mm256_setzero_si256(); 8];
        for (k, d) in d.iter_mut().enumerate() {
            *d = _mm256_loadu_si256(b.add(k));
            _mm256_storeu_si256(b.add(k), _mm256_setzero_si256());
        }
        if !TR {
            d = transpose8(d);
        }
        let r = idct8_pass(transpose8(idct8_pass(d)));
        for (y, r) in r.into_iter().enumerate() {
            let p = dst.offset(y as isize * stride);
            let v = _mm256_srai_epi32::<6>(_mm256_add_epi32(r, _mm256_set1_epi32(32)));
            let v = _mm256_add_epi32(load8_32::<P>(p), v);
            put::<P, 8, BITS>(p, _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)));
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn idct_dc<P: Px, const N: usize, const BITS: u32>(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = block as *mut i32;
    // SAFETY: the caller guarantees a coefficient of 32 bits and a block of `N`x`N` samples.
    unsafe {
        // (More than the range of the samples makes no difference.)
        let dc = _mm_set1_epi16((((*b).wrapping_add(32)) >> 6).clamp(-8192, 8191) as i16);
        *b = 0;
        for y in 0..N as isize {
            let p = dst.offset(y * stride);
            let v = match (size_of::<P>(), N) {
                (1, 4) => _mm_cvtepu8_epi16(_mm_cvtsi32_si128((p as *const i32).read_unaligned())),
                (1, _) => _mm_cvtepu8_epi16(_mm_loadl_epi64(p as *const __m128i)),
                (_, 4) => _mm_loadl_epi64(p as *const __m128i),
                _ => _mm_loadu_si128(p as *const __m128i),
            };
            put::<P, N, BITS>(p, _mm_max_epi16(_mm_add_epi16(v, dc), _mm_setzero_si128()));
        }
    }
}

// ---------------------------------------------------------------------------------
// Deblocking filter
// ---------------------------------------------------------------------------------

/// Is the distance of `a` and `b` below `limit`?
#[inline]
#[target_feature(enable = "avx2")]
fn close(a: V, b: V, limit: V) -> V {
    _mm256_cmpgt_epi16(limit, _mm256_abs_epi16(_mm256_sub_epi16(a, b)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn within(v: V, limit: V) -> V {
    _mm256_max_epi16(_mm256_min_epi16(v, limit), _mm256_sub_epi16(_mm256_setzero_si256(), limit))
}

#[inline]
#[target_feature(enable = "avx2")]
fn clip<const BITS: u32>(v: V) -> V {
    _mm256_max_epi16(_mm256_min_epi16(v, top::<BITS>()), _mm256_setzero_si256())
}

#[inline]
#[target_feature(enable = "avx2")]
fn any(v: V) -> bool {
    _mm256_testz_si256(v, v) == 0
}

/// Where the filter applies: `s` are p1, p0, q0, q1.
#[inline]
#[target_feature(enable = "avx2")]
fn edge_mask([p1, p0, q0, q1]: [V; 4], alpha: V, beta: V) -> V {
    _mm256_and_si256(close(p0, q0, alpha), _mm256_and_si256(close(p1, p0, beta), close(q1, q0, beta)))
}

/// What is added to p0 and taken off q0.
#[inline]
#[target_feature(enable = "avx2")]
fn delta([p1, p0, q0, q1]: [V; 4], tc: V, mask: V) -> V {
    let d = _mm256_add_epi16(_mm256_slli_epi16::<2>(_mm256_sub_epi16(q0, p0)), _mm256_sub_epi16(p1, q1));
    _mm256_and_si256(within(_mm256_srai_epi16::<3>(_mm256_add_epi16(d, _mm256_set1_epi16(4))), tc), mask)
}

/// The filter for luma with p2 to q2 in `s`: new p1, p0, q0 and q1, or `None` if nothing changes.
#[inline]
#[target_feature(enable = "avx2")]
fn luma_core<const BITS: u32>([p2, p1, p0, q0, q1, q2]: [V; 6], alpha: V, beta: V, t: V) -> Option<[V; 4]> {
    let four = [p1, p0, q0, q1];
    let on = _mm256_cmpgt_epi16(t, _mm256_set1_epi16(-1));
    let mask = _mm256_and_si256(edge_mask(four, alpha, beta), on);
    if !any(mask) {
        return None;
    }
    let (ap, aq) = (_mm256_and_si256(close(p2, p0, beta), mask), _mm256_and_si256(close(q2, q0, beta), mask));
    let mean = _mm256_avg_epu16(p0, q0);
    let second = |s2: V, s1: V, a: V| {
        let d = _mm256_sub_epi16(_mm256_add_epi16(s2, mean), _mm256_slli_epi16::<1>(s1));
        _mm256_add_epi16(s1, _mm256_and_si256(within(_mm256_srai_epi16::<1>(d), t), a))
    };
    // (A mask that is set is -1.)
    let d = delta(four, _mm256_sub_epi16(_mm256_sub_epi16(t, ap), aq), mask);
    Some([
        second(p2, p1, ap),
        clip::<BITS>(_mm256_add_epi16(p0, d)),
        clip::<BITS>(_mm256_sub_epi16(q0, d)),
        second(q2, q1, aq),
    ])
}

/// The strong filter for luma with p3 to q3 in `s`: new p2 to q2, or `None`.
#[inline]
#[target_feature(enable = "avx2")]
fn intra_core([p3, p2, p1, p0, q0, q1, q2, q3]: [V; 8], alpha: V, beta: V) -> Option<[V; 6]> {
    let mask = edge_mask([p1, p0, q0, q1], alpha, beta);
    if !any(mask) {
        return None;
    }
    let small = close(p0, q0, _mm256_add_epi16(_mm256_srli_epi16::<2>(alpha), _mm256_set1_epi16(2)));
    let small = _mm256_and_si256(small, mask);
    let add = |a: V, b: V| _mm256_add_epi16(a, b);
    let (two, four) = (_mm256_set1_epi16(2), _mm256_set1_epi16(4));
    // One side, from the edge outwards, with the two samples next to the edge on the other.
    let side = |s3: V, s2: V, s1: V, s0: V, o0: V, o1: V| {
        let strong = _mm256_and_si256(small, close(s2, s0, beta));
        let near = add(add(s1, s0), o0);
        let n0 = _mm256_srli_epi16::<3>(add(add(add(near, near), add(s2, o1)), four));
        let n1 = _mm256_srli_epi16::<2>(add(add(s2, near), two));
        let far = add(s3, s2);
        let n2 = _mm256_srli_epi16::<3>(add(add(add(far, far), add(s2, near)), four));
        let weak = _mm256_srli_epi16::<2>(add(add(add(s1, s1), add(s0, o1)), two));
        let pick = |old: V, new: V, m: V| _mm256_blendv_epi8(old, new, m);
        (pick(pick(s0, weak, mask), n0, strong), pick(s1, n1, strong), pick(s2, n2, strong))
    };
    let (n0, n1, n2) = side(p3, p2, p1, p0, q0, q1);
    let (m0, m1, m2) = side(q3, q2, q1, q0, p0, p1);
    Some([n2, n1, n0, m0, m1, m2])
}

/// The four clipping values at `tc0`, each for `16 / 4 = 4` lanes, or for two in both halves.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn clipping<const BITS: u32>(tc0: *const i8, twice: bool) -> V {
    // SAFETY: the caller guarantees four values.
    let v = _mm_cvtsi32_si128(unsafe { (tc0 as *const i32).read_unaligned() });
    let v = if twice {
        _mm_shuffle_epi8(v, _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3))
    } else {
        _mm_shuffle_epi8(v, _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3))
    };
    // (Below 0 stays below 0.)
    _mm256_sll_epi16(_mm256_cvtepi8_epi16(v), _mm_cvtsi32_si128(BITS as i32 - 8))
}

#[inline]
#[target_feature(enable = "avx2")]
fn limits<const BITS: u32>(al: i32, be: i32) -> (V, V) {
    (_mm256_set1_epi16((al << (BITS - 8)) as i16), _mm256_set1_epi16((be << (BITS - 8)) as i16))
}

/// Transpose the 8x8 numbers of 16 bits in each half.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose16(r: [V; 8]) -> [V; 8] {
    let lo = |a: V, b: V| _mm256_unpacklo_epi16(a, b);
    let hi = |a: V, b: V| _mm256_unpackhi_epi16(a, b);
    let (a, b, c, d) = (lo(r[0], r[1]), lo(r[2], r[3]), lo(r[4], r[5]), lo(r[6], r[7]));
    let (e, f, g, h) = (hi(r[0], r[1]), hi(r[2], r[3]), hi(r[4], r[5]), hi(r[6], r[7]));
    let quad = |a: V, b: V, c: V, d: V| {
        let (x, y) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
        let (z, w) = (_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
        [
            _mm256_unpacklo_epi64(x, y),
            _mm256_unpackhi_epi64(x, y),
            _mm256_unpacklo_epi64(z, w),
            _mm256_unpackhi_epi64(z, w),
        ]
    };
    let ([s0, s1, s2, s3], [s4, s5, s6, s7]) = (quad(a, b, c, d), quad(e, f, g, h));
    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// Sixteen lines of eight samples across a vertical edge as eight columns.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn columns(p: *const u8, st: isize) -> [V; 8] {
    // SAFETY: the caller guarantees the lines.
    let row = |y: isize| unsafe { _mm_loadu_si128(p.offset(y * st) as *const __m128i) };
    let two = |y: isize| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(row(y)), row(y + 8));
    transpose16([two(0), two(1), two(2), two(3), two(4), two(5), two(6), two(7)])
}

#[target_feature(enable = "avx2")]
unsafe fn luma_v<const BITS: u32>(pix: *mut u8, st: isize, al: i32, be: i32, tc0: *const i8) {
    let (alpha, beta) = limits::<BITS>(al, be);
    // SAFETY: the caller guarantees 3 rows of 16 samples on both sides, and 4 values at `tc0`.
    unsafe {
        let l = |k: isize| load::<16>(pix.offset(k * st));
        let s = [l(-3), l(-2), l(-1), l(0), l(1), l(2)];
        if let Some(n) = luma_core::<BITS>(s, alpha, beta, clipping::<BITS>(tc0, false)) {
            for (k, v) in n.into_iter().enumerate() {
                store::<16>(pix.offset((k as isize - 2) * st), v);
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn luma_h<const BITS: u32>(pix: *mut u8, st: isize, al: i32, be: i32, tc0: *const i8) {
    let (alpha, beta) = limits::<BITS>(al, be);
    // SAFETY: the edge is the left one of a transform block with another block to its left, so
    // there are 4 samples on both sides of its 16 lines; 4 values at `tc0`.
    unsafe {
        let [_, p2, p1, p0, q0, q1, q2, _] = columns(pix.offset(-8), st);
        let Some([p1, p0, q0, q1]) =
            luma_core::<BITS>([p2, p1, p0, q0, q1, q2], alpha, beta, clipping::<BITS>(tc0, false))
        else {
            return;
        };
        let (a, b) = (_mm256_unpacklo_epi16(p1, p0), _mm256_unpacklo_epi16(q0, q1));
        let (c, d) = (_mm256_unpackhi_epi16(p1, p0), _mm256_unpackhi_epi16(q0, q1));
        let rows = [
            _mm256_unpacklo_epi32(a, b),
            _mm256_unpackhi_epi32(a, b),
            _mm256_unpacklo_epi32(c, d),
            _mm256_unpackhi_epi32(c, d),
        ];
        for (k, r) in rows.into_iter().enumerate() {
            for (half, r) in [_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r)].into_iter().enumerate() {
                let at = pix.offset((2 * k + 8 * half) as isize * st - 4);
                _mm_storel_epi64(at as *mut __m128i, r);
                _mm_storel_epi64(at.offset(st) as *mut __m128i, _mm_unpackhi_epi64(r, r));
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn luma_intra_v<const BITS: u32>(pix: *mut u8, st: isize, al: i32, be: i32) {
    let (alpha, beta) = limits::<BITS>(al, be);
    // SAFETY: the caller guarantees 4 rows of 16 samples on both sides.
    unsafe {
        let l = |k: isize| load::<16>(pix.offset(k * st));
        if let Some(n) = intra_core([l(-4), l(-3), l(-2), l(-1), l(0), l(1), l(2), l(3)], alpha, beta) {
            for (k, v) in n.into_iter().enumerate() {
                store::<16>(pix.offset((k as isize - 3) * st), v);
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn luma_intra_h<const BITS: u32>(pix: *mut u8, st: isize, al: i32, be: i32) {
    let (alpha, beta) = limits::<BITS>(al, be);
    // SAFETY: the caller guarantees 4 samples on both sides of 16 lines.
    unsafe {
        let s = columns(pix.offset(-8), st);
        if let Some([p2, p1, p0, q0, q1, q2]) = intra_core(s, alpha, beta) {
            for (y, r) in transpose16([s[0], p2, p1, p0, q0, q1, q2, s[7]]).into_iter().enumerate() {
                let at = pix.offset(y as isize * st - 8);
                _mm_storeu_si128(at as *mut __m128i, _mm256_castsi256_si128(r));
                _mm_storeu_si128(at.offset(8 * st) as *mut __m128i, _mm256_extracti128_si256::<1>(r));
            }
        }
    }
}

/// The new p0 and q0 of chroma; `t`: clipping values, or `None` for the strong filter.
#[inline]
#[target_feature(enable = "avx2")]
fn chroma_core<const BITS: u32>(s: [V; 4], alpha: V, beta: V, t: Option<V>) -> Option<(V, V)> {
    let [p1, p0, q0, q1] = s;
    let mask = edge_mask(s, alpha, beta);
    let Some(t) = t else {
        if !any(mask) {
            return None;
        }
        let new = |s1: V, s0: V, o1: V| {
            let v = _mm256_add_epi16(_mm256_add_epi16(s1, s1), _mm256_add_epi16(s0, o1));
            let v = _mm256_srli_epi16::<2>(_mm256_add_epi16(v, _mm256_set1_epi16(2)));
            _mm256_blendv_epi8(s0, v, mask)
        };
        return Some((new(p1, p0, q1), new(q1, q0, p1)));
    };
    let mask = _mm256_and_si256(mask, _mm256_cmpgt_epi16(t, _mm256_set1_epi16(-1)));
    if !any(mask) {
        return None;
    }
    let d = delta(s, _mm256_add_epi16(t, _mm256_set1_epi16(1)), mask);
    Some((clip::<BITS>(_mm256_add_epi16(p0, d)), clip::<BITS>(_mm256_sub_epi16(q0, d))))
}

/// A horizontal edge of 8 chroma samples at `a`, and at the same time one at `b`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn chroma_rows<const BITS: u32>(a: *mut u8, b: *mut u8, st: isize, al: i32, be: i32, t: Option<V>) {
    let (alpha, beta) = limits::<BITS>(al, be);
    // SAFETY: the caller guarantees 2 rows of 8 samples on both sides of both edges.
    unsafe {
        let one = |p: *mut u8, k: isize| _mm_loadu_si128(p.offset(k * st) as *const __m128i);
        let l = |k: isize| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(one(a, k)), one(b, k));
        if let Some((p0, q0)) = chroma_core::<BITS>([l(-2), l(-1), l(0), l(1)], alpha, beta, t) {
            for (k, v) in [(-1, p0), (0, q0)] {
                _mm_storeu_si128(b.offset(k * st) as *mut __m128i, _mm256_extracti128_si256::<1>(v));
                _mm_storeu_si128(a.offset(k * st) as *mut __m128i, _mm256_castsi256_si128(v));
            }
        }
    }
}

/// A vertical edge along 8 lines of chroma at `a`, and at the same time one at `b`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn chroma_lines<P: Px, const BITS: u32>(a: *mut u8, b: *mut u8, st: isize, al: i32, be: i32, t: Option<V>) {
    let (alpha, beta) = limits::<BITS>(al, be);
    let size = size_of::<P>() as isize;
    // SAFETY: the caller guarantees 2 samples on both sides of the 8 lines at both places.
    unsafe {
        let one = |p: *mut u8| {
            let p = p.offset(-2 * size);
            if size == 1 {
                _mm_cvtepu8_epi16(_mm_cvtsi32_si128((p as *const i32).read_unaligned()))
            } else {
                _mm_loadl_epi64(p as *const __m128i)
            }
        };
        let l = |y: isize| {
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(one(a.offset(y * st))), one(b.offset(y * st)))
        };
        let two = |y: isize| _mm256_unpacklo_epi16(l(y), l(y + 1));
        let (r0, r2, r4, r6) = (two(0), two(2), two(4), two(6));
        let (x, y) = (_mm256_unpacklo_epi32(r0, r2), _mm256_unpacklo_epi32(r4, r6));
        let (z, w) = (_mm256_unpackhi_epi32(r0, r2), _mm256_unpackhi_epi32(r4, r6));
        let s = [
            _mm256_unpacklo_epi64(x, y),
            _mm256_unpackhi_epi64(x, y),
            _mm256_unpacklo_epi64(z, w),
            _mm256_unpackhi_epi64(z, w),
        ];
        let Some((p0, q0)) = chroma_core::<BITS>(s, alpha, beta, t) else { return };
        let mut out = [0u32; 16];
        _mm256_storeu_si256(out.as_mut_ptr() as *mut V, _mm256_unpacklo_epi16(p0, q0));
        _mm256_storeu_si256(out.as_mut_ptr().add(8) as *mut V, _mm256_unpackhi_epi16(p0, q0));
        for y in 0..8usize {
            // (The halves of `out` are lines 0 to 3 of both, and 4 to 7.)
            let at = (y & 4) * 2 + (y & 3);
            for (p, v) in [(a, out[at]), (b, out[at + 4])] {
                let p = p.offset(y as isize * st - size);
                if size == 1 {
                    (p as *mut [u8; 2]).write_unaligned([v as u8, (v >> 16) as u8]);
                } else {
                    (p as *mut u32).write_unaligned(v);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn chroma_pair_v<const BITS: u32>(cb: *mut u8, cr: *mut u8, st: isize, al: i32, be: i32, tc0: *const i8) {
    // SAFETY: forwarded.
    unsafe { chroma_rows::<BITS>(cb, cr, st, al, be, Some(clipping::<BITS>(tc0, true))) }
}

#[target_feature(enable = "avx2")]
unsafe fn chroma_v<const BITS: u32>(p: *mut u8, st: isize, al: i32, be: i32, tc0: *const i8) {
    // SAFETY: forwarded; both halves are the same edge and store the same.
    unsafe { chroma_rows::<BITS>(p, p, st, al, be, Some(clipping::<BITS>(tc0, true))) }
}

#[target_feature(enable = "avx2")]
unsafe fn chroma_intra_v<const BITS: u32>(p: *mut u8, st: isize, al: i32, be: i32) {
    // SAFETY: as above.
    unsafe { chroma_rows::<BITS>(p, p, st, al, be, None) }
}

#[target_feature(enable = "avx2")]
unsafe fn chroma_pair_h<const BITS: u32>(cb: *mut u8, cr: *mut u8, st: isize, al: i32, be: i32, tc0: *const i8) {
    // SAFETY: forwarded.
    unsafe { chroma_lines::<u16, BITS>(cb, cr, st, al, be, Some(clipping::<BITS>(tc0, true))) }
}

#[target_feature(enable = "avx2")]
unsafe fn chroma_h<const BITS: u32>(p: *mut u8, st: isize, al: i32, be: i32, tc0: *const i8) {
    // SAFETY: as above.
    unsafe { chroma_lines::<u16, BITS>(p, p, st, al, be, Some(clipping::<BITS>(tc0, true))) }
}

#[target_feature(enable = "avx2")]
unsafe fn chroma_intra_h<const BITS: u32>(p: *mut u8, st: isize, al: i32, be: i32) {
    // SAFETY: as above.
    unsafe { chroma_lines::<u16, BITS>(p, p, st, al, be, None) }
}

/// The vertical edges of 4:2:2 have 16 lines, 4 for each clipping value.
#[target_feature(enable = "avx2")]
unsafe fn tall_h<P: Px, const BITS: u32>(p: *mut u8, st: isize, al: i32, be: i32, tc0: *const i8) {
    // SAFETY: forwarded.
    unsafe { chroma_lines::<P, BITS>(p, p.offset(8 * st), st, al, be, Some(clipping::<BITS>(tc0, false))) }
}

#[target_feature(enable = "avx2")]
unsafe fn tall_pair_h<P: Px, const BITS: u32>(cb: *mut u8, cr: *mut u8, st: isize, al: i32, be: i32, tc0: *const i8) {
    // SAFETY: forwarded.
    unsafe {
        tall_h::<P, BITS>(cb, st, al, be, tc0);
        tall_h::<P, BITS>(cr, st, al, be, tc0);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn tall_intra_h<P: Px, const BITS: u32>(p: *mut u8, st: isize, al: i32, be: i32) {
    // SAFETY: forwarded.
    unsafe { chroma_lines::<P, BITS>(p, p.offset(8 * st), st, al, be, None) }
}

// ---------------------------------------------------------------------------------
// The table
// ---------------------------------------------------------------------------------

/// What every stream with 32-bit coefficients uses.
fn common<P: Px, const B: u32>(d: &mut Dsp, tall: bool) {
    d.idct4_add = idct4::<P, false, B>;
    d.idct8_add = idct8::<P, false, B>;
    d.idct4_add_tr = idct4::<P, true, B>;
    d.idct8_add_tr = idct8::<P, true, B>;
    d.idct4_dc_add = idct_dc::<P, 4, B>;
    d.idct8_dc_add = idct_dc::<P, 8, B>;
    if tall {
        d.loop_chroma_h = tall_h::<P, B>;
        d.loop_chroma_pair_h = tall_pair_h::<P, B>;
        d.loop_chroma_intra_h = tall_intra_h::<P, B>;
    }
}

/// What has no limit but 12 bits.
fn samples<const B: u32>(d: &mut Dsp, tall: bool) {
    d.weight = [weight::<16, B>, weight::<8, B>, weight::<4, B>, weight::<2, B>];
    d.biweight = [biweight::<16, B>, biweight::<8, B>, biweight::<4, B>, biweight::<2, B>];
    d.loop_luma_v = luma_v::<B>;
    d.loop_luma_h = luma_h::<B>;
    d.loop_luma_intra_v = luma_intra_v::<B>;
    d.loop_luma_intra_h = luma_intra_h::<B>;
    d.loop_chroma_v = chroma_v::<B>;
    d.loop_chroma_h = chroma_h::<B>;
    d.loop_chroma_pair_v = chroma_pair_v::<B>;
    d.loop_chroma_pair_h = chroma_pair_h::<B>;
    d.loop_chroma_intra_v = chroma_intra_v::<B>;
    d.loop_chroma_intra_h = chroma_intra_h::<B>;
    common::<u16, B>(d, tall);
}

macro_rules! positions {
    ($w:literal, $h:literal, $avg:literal) => {
        [
            qpel::<$w, $h, 0, 0, $avg> as QpelFn,
            qpel::<$w, $h, 1, 0, $avg>,
            qpel::<$w, $h, 2, 0, $avg>,
            qpel::<$w, $h, 3, 0, $avg>,
            qpel::<$w, $h, 0, 1, $avg>,
            qpel::<$w, $h, 1, 1, $avg>,
            qpel::<$w, $h, 2, 1, $avg>,
            qpel::<$w, $h, 3, 1, $avg>,
            qpel::<$w, $h, 0, 2, $avg>,
            qpel::<$w, $h, 1, 2, $avg>,
            qpel::<$w, $h, 2, 2, $avg>,
            qpel::<$w, $h, 3, 2, $avg>,
            qpel::<$w, $h, 0, 3, $avg>,
            qpel::<$w, $h, 1, 3, $avg>,
            qpel::<$w, $h, 2, 3, $avg>,
            qpel::<$w, $h, 3, 3, $avg>,
        ]
    };
}

/// Interpolation with 10 bits.
fn ten(d: &mut Dsp) {
    d.put_qpel = [positions!(16, 16, false), positions!(8, 8, false), positions!(4, 4, false)];
    d.avg_qpel = [positions!(16, 16, true), positions!(8, 8, true), positions!(4, 4, true)];
    d.put_qpel_rect =
        [positions!(16, 8, false), positions!(8, 16, false), positions!(8, 4, false), positions!(4, 8, false)];
    d.avg_qpel_rect =
        [positions!(16, 8, true), positions!(8, 16, true), positions!(8, 4, true), positions!(4, 8, true)];
    d.put_chroma = [chroma::<8, false> as ChromaMcFn, chroma::<4, false>, chroma::<2, false>];
    d.avg_chroma = [chroma::<8, true> as ChromaMcFn, chroma::<4, true>, chroma::<2, true>];
}

/// Put the kernels for `depth` bits into a table that already has the plain ones. The CPU
/// must have AVX2.
pub(crate) fn table(d: &mut Dsp, depth: u8, tall: bool) {
    match depth {
        8 => common::<u8, 8>(d, tall),
        10 => {
            samples::<10>(d, tall);
            ten(d);
        }
        12 => samples::<12>(d, tall),
        _ => {}
    }
}
