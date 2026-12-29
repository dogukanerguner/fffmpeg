//! Kernels written for x86-64: the instructions that multiply and add pairs of samples do half
//! the work of the plain loops, but the compiler does not find them by itself.
pub mod mc;
pub mod sao;
use self::mc::{tier, Px, AVX2};
use crate::transform::DCT;
use std::arch::x86_64::*;

/// Factors of two rows of the transform of 32 for `madd`, by half the size `n` of a transform
/// (2, 4, 8, 16), pair of its odd rows, and column.
static FACTORS: [[[i32; 16]; 8]; 4] = {
    let mut all = [[[0; 16]; 8]; 4];
    let mut level = 0;
    while level < 4 {
        let n = 2 << level;
        // (the odd rows of a smaller transform are `16 / n` apart in that of 32)
        let unit = 16 / n;
        let mut i = 0;
        while i < n / 2 {
            let mut k = 0;
            while k < n {
                let (a, b) = (DCT[(4 * i + 1) * unit][k], DCT[(4 * i + 3) * unit][k]);
                all[level][i][k] = a as i32 & 0xffff | (b as i32) << 16;
                k += 1;
            }
            i += 1;
        }
        level += 1;
    }
    all
};

/// One pass of the inverse transform of `N` (8, 16, 32) for the columns of `src` before
/// `cols`, which are written as rows; no coefficient lies in rows from `reach` on.
#[target_feature(enable = "avx2")]
pub fn dct_pass<const N: usize>(src: &[i16], cols: usize, reach: usize, shift: u32, dst: &mut [i16]) {
    assert!(N >= 8 && src.len() >= N * N && dst.len() >= N * N && cols <= N && reach <= N);
    let round = _mm256_set1_epi32(1 << (shift - 1));
    let shift = _mm_cvtsi32_si128(shift as i32);
    for c in (0..cols).step_by(8) {
        // two rows, sample by sample; rows from `reach` on are zero
        let pair = |a: usize, b: usize| {
            let row = |r: usize| match r < reach {
                // SAFETY: inside `src`: r < N, c + 8 <= N.
                true => unsafe { _mm_loadu_si128(src.as_ptr().add(r * N + c).cast()) },
                false => _mm_setzero_si128(),
            };
            let (a, b) = (row(a), row(b));
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_unpacklo_epi16(a, b)), _mm_unpackhi_epi16(a, b))
        };
        let factors = |a: i16, b: i16| _mm256_set1_epi32(a as i32 & 0xffff | (b as i32) << 16);
        let mut out = [_mm256_setzero_si256(); N];
        let ends = pair(0, N / 2);
        out[0] = _mm256_madd_epi16(ends, factors(64, 64));
        out[1] = _mm256_madd_epi16(ends, factors(64, -64));
        let mut n = 2;
        while n < N {
            // the odd rows of the transform of 2 n
            let unit = N / (2 * n);
            let mut pairs = [_mm256_setzero_si256(); 8];
            let mut count = 0;
            let mut r = unit;
            while r < reach {
                pairs[count] = pair(r, r + 2 * unit);
                count += 1;
                r += 4 * unit;
            }
            let level = &FACTORS[n.trailing_zeros() as usize - 1];
            for k in 0..n {
                let mut odd = _mm256_setzero_si256();
                for (p, f) in pairs[..count].iter().zip(level) {
                    odd = _mm256_add_epi32(odd, _mm256_madd_epi16(*p, _mm256_set1_epi32(f[k & 15])));
                }
                let even = out[k];
                out[k] = _mm256_add_epi32(even, odd);
                out[2 * n - 1 - k] = _mm256_sub_epi32(even, odd);
            }
            n *= 2;
        }
        for r in (0..N).step_by(8) {
            // eight rows of eight, turned round
            let scaled = |i: usize| _mm256_sra_epi32(_mm256_add_epi32(out[r + i], round), shift);
            // rows i and i + 4 in the two halves of each lane
            let p: [__m256i; 4] = std::array::from_fn(|i| _mm256_packs_epi32(scaled(i), scaled(i + 4)));
            let (a, b) = (_mm256_unpacklo_epi16(p[0], p[1]), _mm256_unpackhi_epi16(p[0], p[1]));
            let (d, e) = (_mm256_unpacklo_epi16(p[2], p[3]), _mm256_unpackhi_epi16(p[2], p[3]));
            // columns 0 and 1 (4, 5 in the upper lane) of rows 0 to 3, and of rows 4 to 7
            let (low, low2) = (_mm256_unpacklo_epi32(a, d), _mm256_unpackhi_epi32(a, d));
            let (high, high2) = (_mm256_unpacklo_epi32(b, e), _mm256_unpackhi_epi32(b, e));
            let turned = [
                _mm256_unpacklo_epi64(low, high),
                _mm256_unpackhi_epi64(low, high),
                _mm256_unpacklo_epi64(low2, high2),
                _mm256_unpackhi_epi64(low2, high2),
            ];
            for (i, t) in turned.into_iter().enumerate() {
                // SAFETY: inside `dst`: rows below N, columns r to r + 7.
                unsafe {
                    let to = dst.as_mut_ptr().add((c + i) * N + r);
                    _mm_storeu_si128(to.cast(), _mm256_castsi256_si128(t));
                    _mm_storeu_si128(to.add(4 * N).cast(), _mm256_extracti128_si256::<1>(t));
                }
            }
        }
    }
}

/// Add rows of `n` residual samples, or `all` to every sample; false (and nothing done) without
/// AVX2 or for samples that are no bytes.
#[inline(always)]
pub fn add<P: Px>(dst: &mut [P], stride: usize, r: &[i16], n: usize, all: Option<i16>) -> bool {
    if !P::BYTES || n < 8 || tier() < AVX2 {
        return false;
    }
    assert!(matches!(n, 8 | 16 | 32) && stride >= n && dst.len() >= (n - 1) * stride + n);
    assert!(all.is_some() || r.len() >= n * n);
    // SAFETY: AVX2 is there, samples are bytes, and the sizes were checked.
    unsafe {
        match all {
            Some(v) => add_all(dst.as_mut_ptr().cast(), stride, n, v),
            None => add_bytes(dst.as_mut_ptr().cast(), stride, r.as_ptr(), n),
        }
    }
    true
}

/// # Safety
/// `n` is 8, 16 or 32, `d` valid for as many rows of as many bytes.
#[target_feature(enable = "avx2")]
unsafe fn add_all(d: *mut u8, stride: usize, n: usize, v: i16) {
    // one of the two is zero, and more than a sample can have is as good as that
    let (up, down) = (v.clamp(0, 255) as u8 as i8, v.saturating_neg().clamp(0, 255) as u8 as i8);
    let (up, down) = (_mm256_set1_epi8(up), _mm256_set1_epi8(down));
    let (up16, down16) = (_mm256_castsi256_si128(up), _mm256_castsi256_si128(down));
    for y in 0..n {
        unsafe {
            let d = d.add(y * stride);
            match n {
                32 => {
                    let x = _mm256_loadu_si256(d.cast());
                    _mm256_storeu_si256(d.cast(), _mm256_subs_epu8(_mm256_adds_epu8(x, up), down));
                }
                16 => {
                    let x = _mm_loadu_si128(d.cast());
                    _mm_storeu_si128(d.cast(), _mm_subs_epu8(_mm_adds_epu8(x, up16), down16));
                }
                _ => {
                    let x = _mm_loadl_epi64(d.cast());
                    _mm_storel_epi64(d.cast(), _mm_subs_epu8(_mm_adds_epu8(x, up16), down16));
                }
            }
        }
    }
}

/// # Safety
/// As for `add_all`; `r` has `n * n` samples.
#[target_feature(enable = "avx2")]
unsafe fn add_bytes(d: *mut u8, stride: usize, r: *const i16, n: usize) {
    unsafe {
        let sum = |d: *const u8, r: *const i16| {
            _mm256_adds_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(d.cast())), _mm256_loadu_si256(r.cast()))
        };
        match n {
            32 => {
                for y in 0..32 {
                    let (d, r) = (d.add(y * stride), r.add(y * 32));
                    let v = _mm256_packus_epi16(sum(d, r), sum(d.add(16), r.add(16)));
                    _mm256_storeu_si256(d.cast(), _mm256_permute4x64_epi64::<0xd8>(v));
                }
            }
            16 => {
                for y in (0..16).step_by(2) {
                    let (d, r) = (d.add(y * stride), r.add(y * 16));
                    let v = _mm256_packus_epi16(sum(d, r), sum(d.add(stride), r.add(16)));
                    let v = _mm256_permute4x64_epi64::<0xd8>(v);
                    _mm_storeu_si128(d.cast(), _mm256_castsi256_si128(v));
                    _mm_storeu_si128(d.add(stride).cast(), _mm256_extracti128_si256::<1>(v));
                }
            }
            _ => {
                for y in (0..8).step_by(2) {
                    let (d, r) = (d.add(y * stride), r.add(y * 8));
                    let two = _mm_unpacklo_epi64(_mm_loadl_epi64(d.cast()), _mm_loadl_epi64(d.add(stride).cast()));
                    let v = _mm256_adds_epi16(_mm256_cvtepu8_epi16(two), _mm256_loadu_si256(r.cast()));
                    let v = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                    _mm_storel_epi64(d.cast(), v);
                    _mm_storel_epi64(d.add(stride).cast(), _mm_unpackhi_epi64(v, v));
                }
            }
        }
    }
}

/// One pass for blocks of 4x4 with the basis functions `m`: columns to rows.
#[inline]
pub fn four(src: &[i16; 16], m: &[[i16; 4]; 4], shift: u32) -> [i16; 16] {
    // SAFETY: SSE2 is part of x86-64; the arrays have the size of the vectors.
    unsafe {
        let [low, high]: [__m128i; 2] = std::mem::transmute(*src);
        let a = _mm_unpacklo_epi16(low, _mm_unpackhi_epi64(low, low));
        let b = _mm_unpacklo_epi16(high, _mm_unpackhi_epi64(high, high));
        let round = _mm_set1_epi32(1 << (shift - 1));
        let shift = _mm_cvtsi32_si128(shift as i32);
        let factors = |a: i16, b: i16| _mm_set1_epi32(a as i32 & 0xffff | (b as i32) << 16);
        let row = |n: usize| {
            let sum = _mm_add_epi32(
                _mm_madd_epi16(a, factors(m[0][n], m[1][n])),
                _mm_madd_epi16(b, factors(m[2][n], m[3][n])),
            );
            _mm_sra_epi32(_mm_add_epi32(sum, round), shift)
        };
        let (p, q) = (_mm_packs_epi32(row(0), row(1)), _mm_packs_epi32(row(2), row(3)));
        let p = _mm_unpacklo_epi16(p, _mm_unpackhi_epi64(p, p));
        let q = _mm_unpacklo_epi16(q, _mm_unpackhi_epi64(q, q));
        std::mem::transmute([_mm_unpacklo_epi32(p, q), _mm_unpackhi_epi32(p, q)])
    }
}
