//! Interpolation and transform passes for AVX2, and 4x4 transforms for SSE2. The multiply-and-add instructions for pairs of samples do
//! half the work of the plain loops, but the compiler does not find them by itself.
use crate::transform::DCT;
use std::arch::x86_64::*;

/// Distance of the rows that are written.
const ROW: usize = 64;

/// The size of a block, and how far apart the taps and the rows of its source are.
#[derive(Clone, Copy)]
pub struct Shape {
    pub w: usize,
    pub h: usize,
    pub stride: usize,
    pub step: usize,
}

impl Shape {
    /// Samples a filter with `taps` taps reads for whole groups of `group` columns, plus
    /// `more` behind them.
    fn reads(&self, taps: usize, group: usize, more: usize) -> usize {
        match self.h {
            0 => 0,
            h => (h - 1) * self.stride + self.w.next_multiple_of(group) + (taps - 1) * self.step + more,
        }
    }

    fn writes(&self, group: usize) -> usize {
        match self.h {
            0 => 0,
            h => (h - 1) * ROW + self.w.next_multiple_of(group),
        }
    }
}

/// Filter 8-bit samples; the sums are not scaled. False: not done, for want of room.
#[target_feature(enable = "avx2")]
pub fn filter_8<const N: usize>(src: &[u8], s: Shape, f: &[i16; N], out: &mut [i16]) -> bool {
    // (the rows of samples of a horizontal filter are loaded 16 at a time)
    if s.w > ROW || src.len() < s.reads(N, 16, 16) || out.len() < s.writes(16) {
        return false;
    }
    let pair = |k: usize| _mm256_set1_epi16(f[k] & 255 | f[k + 1] << 8);
    let factors: [__m256i; 4] = std::array::from_fn(|i| if 2 * i < N { pair(2 * i) } else { _mm256_setzero_si256() });
    let shuffles: [__m256i; 4] = std::array::from_fn(|i| {
        let k = 2 * i as i8;
        _mm256_broadcastsi128_si256(_mm_setr_epi8(
            k,
            k + 1,
            k + 1,
            k + 2,
            k + 2,
            k + 3,
            k + 3,
            k + 4,
            k + 4,
            k + 5,
            k + 5,
            k + 6,
            k + 6,
            k + 7,
            k + 7,
            k + 8,
        ))
    });
    for y in 0..s.h {
        for x in (0..s.w).step_by(16) {
            // SAFETY: what is read lies before `reads`, what is written before `writes`.
            unsafe {
                let from = src.as_ptr().add(y * s.stride + x);
                let mut sum = _mm256_setzero_si256();
                if s.step == 1 {
                    let v = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(from.cast())),
                        _mm_loadu_si128(from.add(8).cast()),
                    );
                    for i in 0..N / 2 {
                        let pairs = _mm256_shuffle_epi8(v, shuffles[i]);
                        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(pairs, factors[i]));
                    }
                } else {
                    for i in 0..N / 2 {
                        let a = _mm_loadu_si128(from.add(2 * i * s.step).cast());
                        let b = _mm_loadu_si128(from.add((2 * i + 1) * s.step).cast());
                        let pairs = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_unpacklo_epi8(a, b)),
                            _mm_unpackhi_epi8(a, b),
                        );
                        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(pairs, factors[i]));
                    }
                }
                _mm256_storeu_si256(out.as_mut_ptr().add(y * ROW + x).cast(), sum);
            }
        }
    }
    true
}

/// Filter samples of 16 bits (signed), and scale the sums by `shift`. False: not done, for
/// want of room.
#[target_feature(enable = "avx2")]
pub fn filter_16<const N: usize>(src: &[i16], s: Shape, f: &[i16; N], shift: u32, out: &mut [i16]) -> bool {
    if s.w > ROW || src.len() < s.reads(N, 16, 0) || out.len() < s.writes(16) {
        return false;
    }
    let pair = |k: usize| _mm256_set1_epi32(f[k] as i32 & 0xffff | (f[k + 1] as i32) << 16);
    let factors: [__m256i; 4] = std::array::from_fn(|i| if 2 * i < N { pair(2 * i) } else { _mm256_setzero_si256() });
    let shift = _mm_cvtsi32_si128(shift as i32);
    for y in 0..s.h {
        for x in (0..s.w).step_by(16) {
            // SAFETY: what is read lies before `reads`, what is written before `writes`.
            unsafe {
                let from = src.as_ptr().add(y * s.stride + x);
                let (mut low, mut high) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                for i in 0..N / 2 {
                    let a = _mm256_loadu_si256(from.add(2 * i * s.step).cast());
                    let b = _mm256_loadu_si256(from.add((2 * i + 1) * s.step).cast());
                    low = _mm256_add_epi32(low, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), factors[i]));
                    high = _mm256_add_epi32(high, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), factors[i]));
                }
                let v = _mm256_packs_epi32(_mm256_sra_epi32(low, shift), _mm256_sra_epi32(high, shift));
                _mm256_storeu_si256(out.as_mut_ptr().add(y * ROW + x).cast(), v);
            }
        }
    }
    true
}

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
            for k in 0..n {
                let mut odd = _mm256_setzero_si256();
                for (i, p) in pairs[..count].iter().enumerate() {
                    let r = (4 * i + 1) * unit * (32 / N);
                    let f = factors(DCT[r][k], DCT[r + 2 * unit * (32 / N)][k]);
                    odd = _mm256_add_epi32(odd, _mm256_madd_epi16(*p, f));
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
