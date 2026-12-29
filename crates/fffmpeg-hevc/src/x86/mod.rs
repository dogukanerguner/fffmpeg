//! Kernels written for x86-64: the instructions that multiply and add pairs of samples do half
//! the work of the plain loops, but the compiler does not find them by itself.
pub mod mc;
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
