//! The transform of `kiss_fft` and the rotations of `mdct` with AVX2: the same operations in
//! the same order as the scalar code, without fused multiplications, so the same bits.
use super::kiss_fft::KissCpx;
use crate::x86_intrinsics::*;

/// Four complex numbers.
type C4 = __m256;

#[target_feature(enable = "avx2")]
#[inline]
fn signs(re: bool, im: bool) -> C4 {
    let (r, i) = (if re { -0.0 } else { 0.0 }, if im { -0.0 } else { 0.0 });
    _mm256_setr_ps(r, i, r, i, r, i, r, i)
}

/// (im, re)
#[target_feature(enable = "avx2")]
#[inline]
fn swap(a: C4) -> C4 {
    _mm256_permute_ps::<0b10_11_00_01>(a)
}

#[target_feature(enable = "avx2")]
#[inline]
fn mul(a: C4, w: C4) -> C4 {
    let re = _mm256_mul_ps(a, _mm256_moveldup_ps(w));
    let im = _mm256_mul_ps(swap(a), _mm256_movehdup_ps(w));
    _mm256_addsub_ps(re, im)
}

/// (a.re + b.im, a.im - b.re)
#[target_feature(enable = "avx2")]
#[inline]
fn add_turned(a: C4, b: C4) -> C4 {
    _mm256_add_ps(a, _mm256_xor_ps(swap(b), signs(false, true)))
}

/// (a.re - b.im, a.im + b.re)
#[target_feature(enable = "avx2")]
#[inline]
fn sub_turned(a: C4, b: C4) -> C4 {
    _mm256_addsub_ps(a, swap(b))
}

#[target_feature(enable = "avx2")]
#[inline]
fn load(s: &[KissCpx]) -> C4 {
    let s: &[KissCpx; 4] = s[..4].try_into().unwrap();
    // SAFETY: `KissCpx` is two `f32`.
    unsafe { _mm256_loadu_ps(s.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn store(s: &mut [KissCpx], v: C4) {
    let s: &mut [KissCpx; 4] = (&mut s[..4]).try_into().unwrap();
    // SAFETY: `KissCpx` is two `f32`.
    unsafe { _mm256_storeu_ps(s.as_mut_ptr().cast(), v) }
}

/// Splits `s` into P parts of `m`.
#[inline(always)]
fn parts<const P: usize>(s: &mut [KissCpx], m: usize) -> [&mut [KissCpx]; P] {
    let mut parts = s.chunks_exact_mut(m);
    std::array::from_fn(|_| parts.next().unwrap())
}

/// The rows of factors of a stage with P parts: (P - 1) times `m`.
#[inline(always)]
fn rows<const Q: usize>(w: &[KissCpx], m: usize) -> [&[KissCpx]; Q] {
    std::array::from_fn(|q| &w[q * m..(q + 1) * m])
}

#[target_feature(enable = "avx2")]
pub fn bfly4_first(f: &mut [KissCpx], n: usize) {
    let turn = _mm256_setr_ps(0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, -0.0);
    let (pairs, rest) = f[..4 * n].as_chunks_mut::<8>();
    for g in pairs {
        let (a, b) = (load(&g[..4]), load(&g[4..]));
        let lo = _mm256_permute2f128_ps::<0x20>(a, b);
        let hi = _mm256_permute2f128_ps::<0x31>(a, b);
        let (sum, dif) = (_mm256_castps_pd(_mm256_add_ps(lo, hi)), _mm256_castps_pd(_mm256_sub_ps(lo, hi)));
        // (0 + 2, 0 - 2) and (1 + 3, 1 - 3), of which the latter is turned.
        let p = _mm256_castpd_ps(_mm256_unpacklo_pd(sum, dif));
        let q = _mm256_castpd_ps(_mm256_unpackhi_pd(sum, dif));
        let q = _mm256_xor_ps(_mm256_permute_ps::<0b10_11_01_00>(q), turn);
        let (a, b) = (_mm256_add_ps(p, q), _mm256_sub_ps(p, q));
        store(&mut g[..4], _mm256_permute2f128_ps::<0x20>(a, b));
        store(&mut g[4..], _mm256_permute2f128_ps::<0x31>(a, b));
    }
    if !rest.is_empty() {
        super::kiss_fft::kf_bfly4_m1_scalar(rest, 1);
    }
}

/// Radix 2 with parts of four.
#[target_feature(enable = "avx2")]
pub fn bfly2(f: &mut [KissCpx], n: usize) {
    let half = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    for g in &mut f[..8 * n].as_chunks_mut::<8>().0[..] {
        let (a, b) = (load(&g[..4]), load(&g[4..]));
        let s = swap(b);
        let sum = _mm256_add_ps(b, s);
        let dif = _mm256_moveldup_ps(_mm256_sub_ps(s, b));
        // The numbers 1 and 3 turned by an eighth, 2 by a quarter.
        let even = _mm256_blend_ps::<0xF0>(b, _mm256_xor_ps(s, signs(false, true)));
        let odd = _mm256_blend_ps::<0xF0>(
            _mm256_blend_ps::<0xAA>(sum, dif),
            _mm256_blend_ps::<0xAA>(dif, _mm256_xor_ps(sum, signs(true, true))),
        );
        let t = _mm256_blend_ps::<0xCC>(even, _mm256_mul_ps(odd, half));
        store(&mut g[..4], _mm256_add_ps(a, t));
        store(&mut g[4..], _mm256_sub_ps(a, t));
    }
}

#[target_feature(enable = "avx2")]
pub fn bfly4(f: &mut [KissCpx], w: &[KissCpx], m: usize) {
    let [w1, w2, w3] = rows(w, m);
    for f in f.chunks_exact_mut(4 * m) {
        let [f0, f1, f2, f3] = parts(f, m);
        for j in (0..m).step_by(4) {
            let s0 = mul(load(&f1[j..]), load(&w1[j..]));
            let s1 = mul(load(&f2[j..]), load(&w2[j..]));
            let s2 = mul(load(&f3[j..]), load(&w3[j..]));
            let a = load(&f0[j..]);
            let (s5, a) = (_mm256_sub_ps(a, s1), _mm256_add_ps(a, s1));
            let (s3, s4) = (_mm256_add_ps(s0, s2), _mm256_sub_ps(s0, s2));
            store(&mut f2[j..], _mm256_sub_ps(a, s3));
            store(&mut f0[j..], _mm256_add_ps(a, s3));
            store(&mut f1[j..], add_turned(s5, s4));
            store(&mut f3[j..], sub_turned(s5, s4));
        }
    }
}

#[target_feature(enable = "avx2")]
pub fn bfly3(f: &mut [KissCpx], w: &[KissCpx], m: usize) {
    let [w1, w2] = rows(w, m);
    let (half, epi) = (_mm256_set1_ps(0.5), _mm256_set1_ps(-0.866_025_4));
    for f in f.chunks_exact_mut(3 * m) {
        let [f0, f1, f2] = parts(f, m);
        for j in (0..m).step_by(4) {
            let s1 = mul(load(&f1[j..]), load(&w1[j..]));
            let s2 = mul(load(&f2[j..]), load(&w2[j..]));
            let (s3, s0) = (_mm256_add_ps(s1, s2), _mm256_sub_ps(s1, s2));
            let a = load(&f0[j..]);
            let b = _mm256_sub_ps(a, _mm256_mul_ps(s3, half));
            let c = _mm256_mul_ps(s0, epi);
            store(&mut f0[j..], _mm256_add_ps(a, s3));
            store(&mut f1[j..], sub_turned(b, c));
            store(&mut f2[j..], add_turned(b, c));
        }
    }
}

#[target_feature(enable = "avx2")]
pub fn bfly5(f: &mut [KissCpx], w: &[KissCpx], m: usize) {
    let [w1, w2, w3, w4] = rows(w, m);
    let (yar, yai) = (_mm256_set1_ps(0.309_017), _mm256_set1_ps(-0.95105652));
    let (ybr, ybi) = (_mm256_set1_ps(-0.809_017), _mm256_set1_ps(-0.58778525));
    for f in f.chunks_exact_mut(5 * m) {
        let [f0, f1, f2, f3, f4] = parts(f, m);
        for j in (0..m).step_by(4) {
            let s0 = load(&f0[j..]);
            let s1 = mul(load(&f1[j..]), load(&w1[j..]));
            let s2 = mul(load(&f2[j..]), load(&w2[j..]));
            let s3 = mul(load(&f3[j..]), load(&w3[j..]));
            let s4 = mul(load(&f4[j..]), load(&w4[j..]));
            let (s7, s10) = (_mm256_add_ps(s1, s4), _mm256_sub_ps(s1, s4));
            let (s8, s9) = (_mm256_add_ps(s2, s3), _mm256_sub_ps(s2, s3));
            store(&mut f0[j..], _mm256_add_ps(_mm256_add_ps(s0, s7), s8));

            let s5 = _mm256_add_ps(_mm256_add_ps(s0, _mm256_mul_ps(s7, yar)), _mm256_mul_ps(s8, ybr));
            let (t10, t9) = (swap(s10), swap(s9));
            let s6 = _mm256_add_ps(_mm256_mul_ps(t10, yai), _mm256_mul_ps(t9, ybi));
            let s6 = _mm256_xor_ps(s6, signs(false, true));
            store(&mut f1[j..], _mm256_sub_ps(s5, s6));
            store(&mut f4[j..], _mm256_add_ps(s5, s6));

            let s11 = _mm256_add_ps(_mm256_add_ps(s0, _mm256_mul_ps(s7, ybr)), _mm256_mul_ps(s8, yar));
            let (u, v) = (_mm256_mul_ps(t9, yai), _mm256_mul_ps(t10, ybi));
            let s12 = _mm256_blend_ps::<0xAA>(_mm256_sub_ps(u, v), _mm256_sub_ps(v, u));
            store(&mut f2[j..], _mm256_add_ps(s11, s12));
            store(&mut f3[j..], _mm256_sub_ps(s11, s12));
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn load8(s: &[f32], at: usize) -> __m256 {
    let s: &[f32; 8] = s[at..at + 8].try_into().unwrap();
    // SAFETY: eight values.
    unsafe { _mm256_loadu_ps(s.as_ptr()) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn store8(s: &mut [f32], at: usize, v: __m256) {
    let s: &mut [f32; 8] = (&mut s[at..at + 8]).try_into().unwrap();
    // SAFETY: eight values.
    unsafe { _mm256_storeu_ps(s.as_mut_ptr(), v) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn reverse(v: __m256) -> __m256 {
    _mm256_permutevar8x32_ps(v, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))
}

/// Values 0, 2, 4, ... of two registers.
#[target_feature(enable = "avx2")]
#[inline]
fn evens(a: __m256, b: __m256) -> __m256 {
    let t = _mm256_castps_pd(_mm256_shuffle_ps::<0b10_00_10_00>(a, b));
    _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(t))
}

/// Two registers of alternating values of `a` and `b`.
#[target_feature(enable = "avx2")]
#[inline]
fn weave(a: __m256, b: __m256) -> [__m256; 2] {
    let (lo, hi) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
    [_mm256_permute2f128_ps::<0x20>(lo, hi), _mm256_permute2f128_ps::<0x31>(lo, hi)]
}

/// `mdct_backward_pre_rotation_scalar` for a stride of one; returns where it stopped.
#[target_feature(enable = "avx2")]
pub fn backward_pre_rotation(input: &[f32], f2: &mut [KissCpx], trig: &[f32], bitrev: &[i16], n4: usize) -> usize {
    let n2 = 2 * n4;
    let mut i = 0;
    while i + 8 <= n4 {
        let x1 = evens(load8(input, 2 * i), load8(input, 2 * i + 8));
        let end = n2 - 2 * i;
        let x2 = evens(reverse(load8(input, end - 8)), reverse(load8(input, end - 16)));
        let (t0, t1) = (load8(trig, i), load8(trig, n4 + i));
        let yr = _mm256_add_ps(_mm256_mul_ps(x2, t0), _mm256_mul_ps(x1, t1));
        let yi = _mm256_sub_ps(_mm256_mul_ps(x1, t0), _mm256_mul_ps(x2, t1));
        let mut out = [KissCpx::default(); 8];
        let [a, b] = weave(yi, yr);
        store(&mut out[..4], a);
        store(&mut out[4..], b);
        for (o, &rev) in out.iter().zip(&bitrev[i..i + 8]) {
            f2[rev as usize] = *o;
        }
        i += 8;
    }
    i
}

/// `mdct_backward_post_rotation_scalar`; returns where it stopped.
#[target_feature(enable = "avx2")]
pub fn backward_post_rotation(f2: &[KissCpx], trig: &[f32], out: &mut [f32], n4: usize) -> usize {
    let turn = |i: usize| {
        let (a, b) = (load(&f2[i..]), load(&f2[i + 4..]));
        let im = evens(a, b);
        let re = evens(swap(a), swap(b));
        let (t0, t1) = (load8(trig, i), load8(trig, n4 + i));
        let yr = _mm256_add_ps(_mm256_mul_ps(re, t0), _mm256_mul_ps(im, t1));
        let yi = _mm256_sub_ps(_mm256_mul_ps(re, t1), _mm256_mul_ps(im, t0));
        (yr, yi)
    };
    let mut i = 0;
    while i + 8 <= n4 / 2 {
        let j = n4 - 8 - i;
        let ((yr0, yi0), (yr1, yi1)) = (turn(i), turn(j));
        let [a, b] = weave(yr0, reverse(yi1));
        let [c, d] = weave(yr1, reverse(yi0));
        store8(out, 2 * i, a);
        store8(out, 2 * i + 8, b);
        store8(out, 2 * j, c);
        store8(out, 2 * j + 8, d);
        i += 8;
    }
    i
}
