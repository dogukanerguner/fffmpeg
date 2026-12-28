//! Interpolation passes for AVX2. The multiply-and-add instructions for pairs of samples do
//! half the work of the plain loops, but the compiler does not find them by itself.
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
