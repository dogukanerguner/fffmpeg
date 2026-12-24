//! Fast MDCT / IMDCT (via an N/4-point complex FFT) and the AAC window shapes.
//!
//! The loops are written over separate real / imaginary slices of fixed chunk sizes so
//! that they compile to NEON / SSE vector code without `unsafe`.
//!
//! Conventions follow ISO/IEC 14496-3:
//! * forward:  `X[k] = 2 · Σ z[n] · cos(2π/N · (n + n0) · (k + ½))`, `n0 = (N/2 + 1)/2`
//! * inverse:  `x[n] = 2/N · Σ X[k] · cos(2π/N · (n + n0) · (k + ½))`
//!
//! with `N` = 2048 (long) or 256 (short) and `N/2` coefficients.

use fffmpeg_core::cpu::Tier;
use std::f64::consts::PI;

/// Butterflies of one FFT stage on `W` consecutive elements: `lo ± hi·w`, with the
/// complex values split into real and imaginary slices. Everything is loaded before
/// anything is stored, so the compiler turns this into straight vector code.
#[inline(always)]
fn butterflies<const W: usize>(
    lo_re: &mut [f32],
    lo_im: &mut [f32],
    hi_re: &mut [f32],
    hi_im: &mut [f32],
    w_re: &[f32],
    w_im: &[f32],
) {
    let (ar, ai): ([f32; W], [f32; W]) = (lo_re.try_into().unwrap(), lo_im.try_into().unwrap());
    let (br, bi): ([f32; W], [f32; W]) = (hi_re.try_into().unwrap(), hi_im.try_into().unwrap());
    let (wr, wi): ([f32; W], [f32; W]) = (w_re.try_into().unwrap(), w_im.try_into().unwrap());
    let mut out = [[0.0f32; W]; 4];
    for j in 0..W {
        let tr = br[j] * wr[j] - bi[j] * wi[j];
        let ti = br[j] * wi[j] + bi[j] * wr[j];
        out[0][j] = ar[j] + tr;
        out[1][j] = ai[j] + ti;
        out[2][j] = ar[j] - tr;
        out[3][j] = ai[j] - ti;
    }
    lo_re.copy_from_slice(&out[0]);
    lo_im.copy_from_slice(&out[1]);
    hi_re.copy_from_slice(&out[2]);
    hi_im.copy_from_slice(&out[3]);
}

/// The DCT-IV twiddles on the tier [`Fft::x86_tier`] picked.
#[cfg(target_arch = "x86_64")]
mod x86_twiddle {
    use super::{x86, Tier};

    pub fn pre(tier: Tier, u: &[f32], scale: f32, w: (&[f32], &[f32]), x: (&mut [f32], &mut [f32])) {
        if tier == Tier::Avx2 {
            // SAFETY: `Fft::x86_tier` returns this tier only on a CPU with AVX2.
            unsafe { x86::pre_avx2(u, scale, w, x) }
        } else {
            x86::pre_sse2(u, scale, w, x)
        }
    }

    pub fn post(tier: Tier, x: (&[f32], &[f32]), w: (&[f32], &[f32]), out: &mut [f32]) {
        if tier == Tier::Avx2 {
            // SAFETY: as above.
            unsafe { x86::post_avx2(x, w, out) }
        } else {
            x86::post_sse2(x, w, out)
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod x86_twiddle {
    use super::Tier;

    pub fn pre(_: Tier, _: &[f32], _: f32, _: (&[f32], &[f32]), _: (&mut [f32], &mut [f32])) {
        unreachable!()
    }
    pub fn post(_: Tier, _: (&[f32], &[f32]), _: (&[f32], &[f32]), _: &mut [f32]) {
        unreachable!()
    }
}

/// Radix-2 complex FFT (forward, `exp(-2πi·nk/N)`) for power-of-two sizes ≥ 16, on
/// separate real / imaginary arrays.
pub(crate) struct Fft {
    n: usize,
    /// Bit reversal of `b` over `log2(n) - 2` bits, for b < n/4.
    rev4: Vec<u16>,
    /// Twiddles `exp(-πi·j/h)`, j < h, for the stages h = 4, 8, ... n/2, concatenated.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
    /// Use the portable stages even where a SIMD version exists (tests).
    portable: bool,
    /// x86-64: the instruction set the kernels use ([`fffmpeg_core::cpu::tier`]).
    tier: Tier,
}

impl Fft {
    pub(crate) fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two() && n >= 16);
        let bits = n.trailing_zeros() - 2;
        let rev4 = (0..n / 4).map(|i| ((i as u32).reverse_bits() >> (32 - bits)) as u16).collect();
        let (mut tw_re, mut tw_im) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut h = 4;
        while h < n {
            for j in 0..h {
                let a = -PI * j as f64 / h as f64;
                tw_re.push(a.cos() as f32);
                tw_im.push(a.sin() as f32);
            }
            h *= 2;
        }
        Fft { n, rev4, tw_re, tw_im, portable: false, tier: fffmpeg_core::cpu::tier() }
    }

    /// Transform `(in_re, in_im)` (natural order) into `(re, im)`.
    pub(crate) fn process(&self, in_re: &[f32], in_im: &[f32], re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        let q = n / 4;
        let (re, im) = (&mut re[..n], &mut im[..n]);
        // Bit reversal merged with the first two stages (a radix-4 butterfly without
        // multiplications): the block at 4b takes x[r], x[r + n/2], x[r + n/4], x[r + 3n/4].
        let (r0, rest) = in_re[..n].split_at(q);
        let (r1, rest) = rest.split_at(q);
        let (r2, r3) = rest.split_at(q);
        let (i0, rest) = in_im[..n].split_at(q);
        let (i1, rest) = rest.split_at(q);
        let (i2, i3) = rest.split_at(q);
        for ((o_re, o_im), &r) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)).zip(&self.rev4) {
            let r = r as usize & (q - 1);
            let (s0r, s0i) = (r0[r] + r2[r], i0[r] + i2[r]);
            let (d0r, d0i) = (r0[r] - r2[r], i0[r] - i2[r]);
            let (s1r, s1i) = (r1[r] + r3[r], i1[r] + i3[r]);
            let (d1r, d1i) = (r1[r] - r3[r], i1[r] - i3[r]);
            // second stage twiddles: 1 and -i;  d1 * (-i) = (d1.im, -d1.re)
            o_re.copy_from_slice(&[s0r + s1r, d0r + d1i, s0r - s1r, d0r - d1i]);
            o_im.copy_from_slice(&[s0i + s1i, d0i - d1r, s0i - s1i, d0i + d1r]);
        }
        if self.portable {
            self.stages_portable(re, im);
        } else if cfg!(target_arch = "aarch64") {
            self.stages_simd(re, im);
        } else if cfg!(target_arch = "x86_64") {
            self.stages_x86(re, im);
        } else {
            self.stages_portable(re, im);
        }
    }

    /// The tier of the x86-64 kernels in use: `None` for the portable code.
    fn x86_tier(&self) -> Option<Tier> {
        if !cfg!(target_arch = "x86_64") || self.portable || self.tier == Tier::Scalar {
            None
        } else if self.tier >= Tier::Avx2 && fffmpeg_core::cpu::detected() >= Tier::Avx2 {
            Some(Tier::Avx2)
        } else {
            Some(Tier::Sse2)
        }
    }

    /// The stages h = 4 .. n/2 with SSE2 or AVX2, two stages per pass over the data.
    /// Every value is computed with the operations of [`Fft::stages_portable`] in the
    /// same order (no fused multiply-add): the results are the same bits.
    #[cfg(target_arch = "x86_64")]
    fn stages_x86(&self, re: &mut [f32], im: &mut [f32]) {
        let Some(tier) = self.x86_tier() else {
            return self.stages_portable(re, im);
        };
        let n = self.n;
        let tw = |off: usize, len: usize| (&self.tw_re[off..off + len], &self.tw_im[off..off + len]);
        let mut h = 4;
        let mut off = 0;
        if tier == Tier::Avx2 {
            // the stage of four wide blocks on its own, then eight values at a time
            x86::radix2_sse2(re, im, 4, tw(0, 4));
            h = 8;
            off = 4;
            while 2 * h < n {
                // SAFETY: the running CPU supports AVX2 (`x86_tier` checked).
                unsafe { x86::radix4_avx2(re, im, h, tw(off, h), tw(off + h, 2 * h)) };
                off += 3 * h;
                h *= 4;
            }
            if h < n {
                // SAFETY: as above.
                unsafe { x86::radix2_avx2(re, im, h, tw(off, h)) };
            }
            return;
        }
        while 2 * h < n {
            x86::radix4_sse2(re, im, h, tw(off, h), tw(off + h, 2 * h));
            off += 3 * h;
            h *= 4;
        }
        if h < n {
            x86::radix2_sse2(re, im, h, tw(off, h));
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn stages_x86(&self, re: &mut [f32], im: &mut [f32]) {
        self.stages_portable(re, im);
    }

    /// The stages h = 4 .. n/2, one at a time.
    fn stages_portable(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        // h = 4: one vector per block
        let (w_re, w_im) = (&self.tw_re[..4], &self.tw_im[..4]);
        for (b_re, b_im) in re.chunks_exact_mut(8).zip(im.chunks_exact_mut(8)) {
            let (lo_re, hi_re) = b_re.split_at_mut(4);
            let (lo_im, hi_im) = b_im.split_at_mut(4);
            butterflies::<4>(lo_re, lo_im, hi_re, hi_im, w_re, w_im);
        }
        let mut h = 8;
        let mut off = 4;
        while h < n {
            let (w_re, w_im) = (&self.tw_re[off..off + h], &self.tw_im[off..off + h]);
            for (b_re, b_im) in re.chunks_exact_mut(2 * h).zip(im.chunks_exact_mut(2 * h)) {
                let (lo_re, hi_re) = b_re.split_at_mut(h);
                let (lo_im, hi_im) = b_im.split_at_mut(h);
                let lo = lo_re.chunks_exact_mut(8).zip(lo_im.chunks_exact_mut(8));
                let hi = hi_re.chunks_exact_mut(8).zip(hi_im.chunks_exact_mut(8));
                let w = w_re.chunks_exact(8).zip(w_im.chunks_exact(8));
                for (((lr, li), (hr, hi)), (wr, wi)) in lo.zip(hi).zip(w) {
                    butterflies::<8>(lr, li, hr, hi, wr, wi);
                }
            }
            off += h;
            h *= 2;
        }
    }

    /// The stages h = 4 .. n/2 with NEON, two stages per pass over the data.
    #[cfg(target_arch = "aarch64")]
    fn stages_simd(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        let mut h = 4;
        let mut off = 0;
        while 2 * h < n {
            // stage h uses tw[off..off + h], stage 2h the first half of tw[off + h..off + 3h]
            let w1 = (&self.tw_re[off..off + h], &self.tw_im[off..off + h]);
            let w2 = (&self.tw_re[off + h..off + 2 * h], &self.tw_im[off + h..off + 2 * h]);
            neon::radix4(re, im, h, w1, w2);
            off += 3 * h;
            h *= 4;
        }
        if h < n {
            neon::radix2(re, im, h, (&self.tw_re[off..off + h], &self.tw_im[off..off + h]));
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn stages_simd(&self, re: &mut [f32], im: &mut [f32]) {
        self.stages_portable(re, im);
    }
}

/// NEON butterflies. NEON is part of the AArch64 baseline, so no run-time detection.
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// `(a + b·w, a - b·w)` on four complex values.
    #[inline(always)]
    unsafe fn butterfly(
        (ar, ai): (float32x4_t, float32x4_t),
        (br, bi): (float32x4_t, float32x4_t),
        (wr, wi): (float32x4_t, float32x4_t),
    ) -> ((float32x4_t, float32x4_t), (float32x4_t, float32x4_t)) {
        let tr = vfmsq_f32(vmulq_f32(br, wr), bi, wi);
        let ti = vfmaq_f32(vmulq_f32(br, wi), bi, wr);
        ((vaddq_f32(ar, tr), vaddq_f32(ai, ti)), (vsubq_f32(ar, tr), vsubq_f32(ai, ti)))
    }

    /// One FFT stage with half-length `h` (a multiple of 4) on blocks of `2h`.
    pub fn radix2(re: &mut [f32], im: &mut [f32], h: usize, w: (&[f32], &[f32])) {
        let n = re.len();
        assert!(h >= 4 && h % 4 == 0 && im.len() == n && n % (2 * h) == 0 && w.0.len() == h && w.1.len() == h);
        // SAFETY: `block + j + h + 3 < n` for every access into `re` / `im` (both `n`
        // long) and `j + 3 < h` for the twiddles, by the assertion above.
        unsafe {
            let (re, im) = (re.as_mut_ptr(), im.as_mut_ptr());
            for block in (0..n).step_by(2 * h) {
                for j in (0..h).step_by(4) {
                    let (p, q) = (block + j, block + j + h);
                    let a = (vld1q_f32(re.add(p)), vld1q_f32(im.add(p)));
                    let b = (vld1q_f32(re.add(q)), vld1q_f32(im.add(q)));
                    let w = (vld1q_f32(w.0.as_ptr().add(j)), vld1q_f32(w.1.as_ptr().add(j)));
                    let (x, y) = butterfly(a, b, w);
                    vst1q_f32(re.add(p), x.0);
                    vst1q_f32(im.add(p), x.1);
                    vst1q_f32(re.add(q), y.0);
                    vst1q_f32(im.add(q), y.1);
                }
            }
        }
    }

    /// The stages with half-lengths `h` and `2h` in one pass over blocks of `4h`.
    /// `w1[j] = exp(-πi·j/h)` and `w2[j] = exp(-πi·j/2h)` for j < h.
    pub fn radix4(re: &mut [f32], im: &mut [f32], h: usize, w1: (&[f32], &[f32]), w2: (&[f32], &[f32])) {
        let n = re.len();
        assert!(h >= 4 && h % 4 == 0 && im.len() == n && n % (4 * h) == 0);
        assert!(w1.0.len() == h && w1.1.len() == h && w2.0.len() == h && w2.1.len() == h);
        // SAFETY: `block + j + 3h + 3 < n` for every access into `re` / `im` (both `n`
        // long) and `j + 3 < h` for the twiddles, by the assertions above.
        unsafe {
            let (re, im) = (re.as_mut_ptr(), im.as_mut_ptr());
            for block in (0..n).step_by(4 * h) {
                for j in (0..h).step_by(4) {
                    let p = [block + j, block + j + h, block + j + 2 * h, block + j + 3 * h];
                    let a = (vld1q_f32(re.add(p[0])), vld1q_f32(im.add(p[0])));
                    let b = (vld1q_f32(re.add(p[1])), vld1q_f32(im.add(p[1])));
                    let c = (vld1q_f32(re.add(p[2])), vld1q_f32(im.add(p[2])));
                    let d = (vld1q_f32(re.add(p[3])), vld1q_f32(im.add(p[3])));
                    let w1 = (vld1q_f32(w1.0.as_ptr().add(j)), vld1q_f32(w1.1.as_ptr().add(j)));
                    let w2 = (vld1q_f32(w2.0.as_ptr().add(j)), vld1q_f32(w2.1.as_ptr().add(j)));
                    // stage h
                    let (a, b) = butterfly(a, b, w1);
                    let (c, d) = butterfly(c, d, w1);
                    // stage 2h: (a, c) with w2, (b, d) with w2[j + h] = -i·w2[j]
                    let (a, c) = butterfly(a, c, w2);
                    let (b, d) = butterfly(b, d, (w2.1, vnegq_f32(w2.0)));
                    vst1q_f32(re.add(p[0]), a.0);
                    vst1q_f32(im.add(p[0]), a.1);
                    vst1q_f32(re.add(p[1]), b.0);
                    vst1q_f32(im.add(p[1]), b.1);
                    vst1q_f32(re.add(p[2]), c.0);
                    vst1q_f32(im.add(p[2]), c.1);
                    vst1q_f32(re.add(p[3]), d.0);
                    vst1q_f32(im.add(p[3]), d.1);
                }
            }
        }
    }
}

/// SSE2 and AVX2 kernels: the butterflies of the FFT and the twiddles of the DCT-IV.
/// SSE2 is part of the x86-64 baseline; the AVX2 functions are only called when the
/// CPU has it. None uses fused multiply-add: every result has the bits of the
/// portable code.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;

    /// `(a + b·w, a - b·w)` on four complex values.
    #[inline(always)]
    unsafe fn butterfly(
        (ar, ai): (__m128, __m128),
        (br, bi): (__m128, __m128),
        (wr, wi): (__m128, __m128),
    ) -> ((__m128, __m128), (__m128, __m128)) {
        let tr = _mm_sub_ps(_mm_mul_ps(br, wr), _mm_mul_ps(bi, wi));
        let ti = _mm_add_ps(_mm_mul_ps(br, wi), _mm_mul_ps(bi, wr));
        ((_mm_add_ps(ar, tr), _mm_add_ps(ai, ti)), (_mm_sub_ps(ar, tr), _mm_sub_ps(ai, ti)))
    }

    /// `(a + b·w, a - b·w)` on eight complex values.
    #[inline(always)]
    unsafe fn butterfly8(
        (ar, ai): (__m256, __m256),
        (br, bi): (__m256, __m256),
        (wr, wi): (__m256, __m256),
    ) -> ((__m256, __m256), (__m256, __m256)) {
        let tr = _mm256_sub_ps(_mm256_mul_ps(br, wr), _mm256_mul_ps(bi, wi));
        let ti = _mm256_add_ps(_mm256_mul_ps(br, wi), _mm256_mul_ps(bi, wr));
        ((_mm256_add_ps(ar, tr), _mm256_add_ps(ai, ti)), (_mm256_sub_ps(ar, tr), _mm256_sub_ps(ai, ti)))
    }

    /// One FFT stage with half-length `h` (a multiple of 4) on blocks of `2h`.
    pub fn radix2_sse2(re: &mut [f32], im: &mut [f32], h: usize, w: (&[f32], &[f32])) {
        let n = re.len();
        assert!(h >= 4 && h % 4 == 0 && im.len() == n && n % (2 * h) == 0 && w.0.len() == h && w.1.len() == h);
        // SAFETY: `block + j + h + 3 < n` for every access into `re` / `im` (both `n`
        // long) and `j + 3 < h` for the twiddles, by the assertion above.
        unsafe {
            let (re, im) = (re.as_mut_ptr(), im.as_mut_ptr());
            for block in (0..n).step_by(2 * h) {
                for j in (0..h).step_by(4) {
                    let (p, q) = (block + j, block + j + h);
                    let a = (_mm_loadu_ps(re.add(p)), _mm_loadu_ps(im.add(p)));
                    let b = (_mm_loadu_ps(re.add(q)), _mm_loadu_ps(im.add(q)));
                    let w = (_mm_loadu_ps(w.0.as_ptr().add(j)), _mm_loadu_ps(w.1.as_ptr().add(j)));
                    let (x, y) = butterfly(a, b, w);
                    _mm_storeu_ps(re.add(p), x.0);
                    _mm_storeu_ps(im.add(p), x.1);
                    _mm_storeu_ps(re.add(q), y.0);
                    _mm_storeu_ps(im.add(q), y.1);
                }
            }
        }
    }

    /// The stages with half-lengths `h` and `2h` in one pass over blocks of `4h`.
    /// `w1[j] = exp(-πi·j/h)` for j < h and `w2[j] = exp(-πi·j/2h)` for j < 2h (the
    /// second half is read from the table, as the portable code reads it).
    pub fn radix4_sse2(re: &mut [f32], im: &mut [f32], h: usize, w1: (&[f32], &[f32]), w2: (&[f32], &[f32])) {
        let n = re.len();
        assert!(h >= 4 && h % 4 == 0 && im.len() == n && n % (4 * h) == 0);
        assert!(w1.0.len() == h && w1.1.len() == h && w2.0.len() == 2 * h && w2.1.len() == 2 * h);
        // SAFETY: `block + j + 3h + 3 < n` for every access into `re` / `im` (both `n`
        // long), `j + 3 < h` for `w1` and `j + h + 3 < 2h` for `w2`, by the assertions.
        unsafe {
            let (re, im) = (re.as_mut_ptr(), im.as_mut_ptr());
            for block in (0..n).step_by(4 * h) {
                for j in (0..h).step_by(4) {
                    let p = [block + j, block + j + h, block + j + 2 * h, block + j + 3 * h];
                    let a = (_mm_loadu_ps(re.add(p[0])), _mm_loadu_ps(im.add(p[0])));
                    let b = (_mm_loadu_ps(re.add(p[1])), _mm_loadu_ps(im.add(p[1])));
                    let c = (_mm_loadu_ps(re.add(p[2])), _mm_loadu_ps(im.add(p[2])));
                    let d = (_mm_loadu_ps(re.add(p[3])), _mm_loadu_ps(im.add(p[3])));
                    let w1 = (_mm_loadu_ps(w1.0.as_ptr().add(j)), _mm_loadu_ps(w1.1.as_ptr().add(j)));
                    let w2a = (_mm_loadu_ps(w2.0.as_ptr().add(j)), _mm_loadu_ps(w2.1.as_ptr().add(j)));
                    let w2b = (_mm_loadu_ps(w2.0.as_ptr().add(j + h)), _mm_loadu_ps(w2.1.as_ptr().add(j + h)));
                    // stage h
                    let (a, b) = butterfly(a, b, w1);
                    let (c, d) = butterfly(c, d, w1);
                    // stage 2h
                    let (a, c) = butterfly(a, c, w2a);
                    let (b, d) = butterfly(b, d, w2b);
                    _mm_storeu_ps(re.add(p[0]), a.0);
                    _mm_storeu_ps(im.add(p[0]), a.1);
                    _mm_storeu_ps(re.add(p[1]), b.0);
                    _mm_storeu_ps(im.add(p[1]), b.1);
                    _mm_storeu_ps(re.add(p[2]), c.0);
                    _mm_storeu_ps(im.add(p[2]), c.1);
                    _mm_storeu_ps(re.add(p[3]), d.0);
                    _mm_storeu_ps(im.add(p[3]), d.1);
                }
            }
        }
    }

    /// [`radix2_sse2`] eight values at a time; `h` is a multiple of 8.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn radix2_avx2(re: &mut [f32], im: &mut [f32], h: usize, w: (&[f32], &[f32])) {
        let n = re.len();
        assert!(h >= 8 && h % 8 == 0 && im.len() == n && n % (2 * h) == 0 && w.0.len() == h && w.1.len() == h);
        // SAFETY: `block + j + h + 7 < n` for every access into `re` / `im` (both `n`
        // long) and `j + 7 < h` for the twiddles, by the assertion above.
        unsafe {
            let (re, im) = (re.as_mut_ptr(), im.as_mut_ptr());
            for block in (0..n).step_by(2 * h) {
                for j in (0..h).step_by(8) {
                    let (p, q) = (block + j, block + j + h);
                    let a = (_mm256_loadu_ps(re.add(p)), _mm256_loadu_ps(im.add(p)));
                    let b = (_mm256_loadu_ps(re.add(q)), _mm256_loadu_ps(im.add(q)));
                    let w = (_mm256_loadu_ps(w.0.as_ptr().add(j)), _mm256_loadu_ps(w.1.as_ptr().add(j)));
                    let (x, y) = butterfly8(a, b, w);
                    _mm256_storeu_ps(re.add(p), x.0);
                    _mm256_storeu_ps(im.add(p), x.1);
                    _mm256_storeu_ps(re.add(q), y.0);
                    _mm256_storeu_ps(im.add(q), y.1);
                }
            }
        }
    }

    /// [`radix4_sse2`] eight values at a time; `h` is a multiple of 8.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn radix4_avx2(re: &mut [f32], im: &mut [f32], h: usize, w1: (&[f32], &[f32]), w2: (&[f32], &[f32])) {
        let n = re.len();
        assert!(h >= 8 && h % 8 == 0 && im.len() == n && n % (4 * h) == 0);
        assert!(w1.0.len() == h && w1.1.len() == h && w2.0.len() == 2 * h && w2.1.len() == 2 * h);
        // SAFETY: `block + j + 3h + 7 < n` for every access into `re` / `im` (both `n`
        // long), `j + 7 < h` for `w1` and `j + h + 7 < 2h` for `w2`, by the assertions.
        unsafe {
            let (re, im) = (re.as_mut_ptr(), im.as_mut_ptr());
            for block in (0..n).step_by(4 * h) {
                for j in (0..h).step_by(8) {
                    let p = [block + j, block + j + h, block + j + 2 * h, block + j + 3 * h];
                    let a = (_mm256_loadu_ps(re.add(p[0])), _mm256_loadu_ps(im.add(p[0])));
                    let b = (_mm256_loadu_ps(re.add(p[1])), _mm256_loadu_ps(im.add(p[1])));
                    let c = (_mm256_loadu_ps(re.add(p[2])), _mm256_loadu_ps(im.add(p[2])));
                    let d = (_mm256_loadu_ps(re.add(p[3])), _mm256_loadu_ps(im.add(p[3])));
                    let w1 = (_mm256_loadu_ps(w1.0.as_ptr().add(j)), _mm256_loadu_ps(w1.1.as_ptr().add(j)));
                    let w2a = (_mm256_loadu_ps(w2.0.as_ptr().add(j)), _mm256_loadu_ps(w2.1.as_ptr().add(j)));
                    let w2b = (_mm256_loadu_ps(w2.0.as_ptr().add(j + h)), _mm256_loadu_ps(w2.1.as_ptr().add(j + h)));
                    let (a, b) = butterfly8(a, b, w1);
                    let (c, d) = butterfly8(c, d, w1);
                    let (a, c) = butterfly8(a, c, w2a);
                    let (b, d) = butterfly8(b, d, w2b);
                    _mm256_storeu_ps(re.add(p[0]), a.0);
                    _mm256_storeu_ps(im.add(p[0]), a.1);
                    _mm256_storeu_ps(re.add(p[1]), b.0);
                    _mm256_storeu_ps(im.add(p[1]), b.1);
                    _mm256_storeu_ps(re.add(p[2]), c.0);
                    _mm256_storeu_ps(im.add(p[2]), c.1);
                    _mm256_storeu_ps(re.add(p[3]), d.0);
                    _mm256_storeu_ps(im.add(p[3]), d.1);
                }
            }
        }
    }

    /// `x[n] = (scale·u[2n] + i·scale·u[m-1-2n]) · w[n]` for n < m/2.
    pub fn pre_sse2(u: &[f32], scale: f32, w: (&[f32], &[f32]), x: (&mut [f32], &mut [f32])) {
        let m = u.len();
        let q = m / 2;
        assert!(m % 16 == 0 && w.0.len() == q && w.1.len() == q && x.0.len() == q && x.1.len() == q);
        // SAFETY: n + 3 < q indexes the q long slices; u is read at 2n..2n + 8 and at
        // m - 8 - 2n..m - 2n, both inside 0..m because 2n + 8 <= m.
        unsafe {
            let k = _mm_set1_ps(scale);
            for n in (0..q).step_by(4) {
                let (v0, v1) = (_mm_loadu_ps(u.as_ptr().add(2 * n)), _mm_loadu_ps(u.as_ptr().add(2 * n + 4)));
                // u[2n], u[2n + 2], u[2n + 4], u[2n + 6]
                let a = _mm_mul_ps(_mm_shuffle_ps::<0b10_00_10_00>(v0, v1), k);
                let t = m - 8 - 2 * n;
                let (t0, t1) = (_mm_loadu_ps(u.as_ptr().add(t)), _mm_loadu_ps(u.as_ptr().add(t + 4)));
                // u[t + 7], u[t + 5], u[t + 3], u[t + 1]
                let b = _mm_mul_ps(_mm_shuffle_ps::<0b01_11_01_11>(t1, t0), k);
                let (wr, wi) = (_mm_loadu_ps(w.0.as_ptr().add(n)), _mm_loadu_ps(w.1.as_ptr().add(n)));
                _mm_storeu_ps(x.0.as_mut_ptr().add(n), _mm_sub_ps(_mm_mul_ps(a, wr), _mm_mul_ps(b, wi)));
                _mm_storeu_ps(x.1.as_mut_ptr().add(n), _mm_add_ps(_mm_mul_ps(a, wi), _mm_mul_ps(b, wr)));
            }
        }
    }

    /// With `t = x[k] · w[k]`: `out[2k] = Re t`, `out[m-1-2k] = -Im t` for k < m/2.
    pub fn post_sse2(x: (&[f32], &[f32]), w: (&[f32], &[f32]), out: &mut [f32]) {
        let m = out.len();
        let q = m / 2;
        assert!(m % 16 == 0 && w.0.len() == q && w.1.len() == q && x.0.len() == q && x.1.len() == q);
        // SAFETY: k + 3 < q and j + 3 < q index the q long slices; out is written at
        // 2k..2k + 8, inside 0..m.
        unsafe {
            let sign = _mm_set1_ps(-0.0);
            for k in (0..q).step_by(4) {
                // even outputs 2k.. come from x[k..], the odd ones in between from
                // x[q-1-k], x[q-2-k], ...
                let j = q - 4 - k;
                let (ar, ai) = (_mm_loadu_ps(x.0.as_ptr().add(k)), _mm_loadu_ps(x.1.as_ptr().add(k)));
                let (wr, wi) = (_mm_loadu_ps(w.0.as_ptr().add(k)), _mm_loadu_ps(w.1.as_ptr().add(k)));
                let even = _mm_sub_ps(_mm_mul_ps(ar, wr), _mm_mul_ps(ai, wi));
                let (br, bi) = (_mm_loadu_ps(x.0.as_ptr().add(j)), _mm_loadu_ps(x.1.as_ptr().add(j)));
                let (vr, vi) = (_mm_loadu_ps(w.0.as_ptr().add(j)), _mm_loadu_ps(w.1.as_ptr().add(j)));
                let odd = _mm_xor_ps(_mm_add_ps(_mm_mul_ps(br, vi), _mm_mul_ps(bi, vr)), sign);
                let odd = _mm_shuffle_ps::<0b00_01_10_11>(odd, odd);
                _mm_storeu_ps(out.as_mut_ptr().add(2 * k), _mm_unpacklo_ps(even, odd));
                _mm_storeu_ps(out.as_mut_ptr().add(2 * k + 4), _mm_unpackhi_ps(even, odd));
            }
        }
    }

    /// [`pre_sse2`] eight values at a time.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn pre_avx2(u: &[f32], scale: f32, w: (&[f32], &[f32]), x: (&mut [f32], &mut [f32])) {
        let m = u.len();
        let q = m / 2;
        assert!(m % 32 == 0 && w.0.len() == q && w.1.len() == q && x.0.len() == q && x.1.len() == q);
        // SAFETY: n + 7 < q indexes the q long slices; u is read at 2n..2n + 16 and at
        // m - 16 - 2n..m - 2n, both inside 0..m because 2n + 16 <= m.
        unsafe {
            let k = _mm256_set1_ps(scale);
            let reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
            for n in (0..q).step_by(8) {
                let (v0, v1) = (_mm256_loadu_ps(u.as_ptr().add(2 * n)), _mm256_loadu_ps(u.as_ptr().add(2 * n + 8)));
                // per 128 bit lane: v0 even, v1 even; the lanes are put in order after
                let a = _mm256_shuffle_ps::<0b10_00_10_00>(v0, v1);
                let a = _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(a)));
                let a = _mm256_mul_ps(a, k);
                let t = m - 16 - 2 * n;
                let (t0, t1) = (_mm256_loadu_ps(u.as_ptr().add(t)), _mm256_loadu_ps(u.as_ptr().add(t + 8)));
                let b = _mm256_shuffle_ps::<0b11_01_11_01>(t0, t1);
                let b = _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(b)));
                // u[t + 15], u[t + 13], ... u[t + 1]
                let b = _mm256_mul_ps(_mm256_permutevar8x32_ps(b, reverse), k);
                let (wr, wi) = (_mm256_loadu_ps(w.0.as_ptr().add(n)), _mm256_loadu_ps(w.1.as_ptr().add(n)));
                _mm256_storeu_ps(x.0.as_mut_ptr().add(n), _mm256_sub_ps(_mm256_mul_ps(a, wr), _mm256_mul_ps(b, wi)));
                _mm256_storeu_ps(x.1.as_mut_ptr().add(n), _mm256_add_ps(_mm256_mul_ps(a, wi), _mm256_mul_ps(b, wr)));
            }
        }
    }

    /// [`post_sse2`] eight values at a time.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn post_avx2(x: (&[f32], &[f32]), w: (&[f32], &[f32]), out: &mut [f32]) {
        let m = out.len();
        let q = m / 2;
        assert!(m % 32 == 0 && w.0.len() == q && w.1.len() == q && x.0.len() == q && x.1.len() == q);
        // SAFETY: k + 7 < q and j + 7 < q index the q long slices; out is written at
        // 2k..2k + 16, inside 0..m.
        unsafe {
            let sign = _mm256_set1_ps(-0.0);
            let reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
            for k in (0..q).step_by(8) {
                let j = q - 8 - k;
                let (ar, ai) = (_mm256_loadu_ps(x.0.as_ptr().add(k)), _mm256_loadu_ps(x.1.as_ptr().add(k)));
                let (wr, wi) = (_mm256_loadu_ps(w.0.as_ptr().add(k)), _mm256_loadu_ps(w.1.as_ptr().add(k)));
                let even = _mm256_sub_ps(_mm256_mul_ps(ar, wr), _mm256_mul_ps(ai, wi));
                let (br, bi) = (_mm256_loadu_ps(x.0.as_ptr().add(j)), _mm256_loadu_ps(x.1.as_ptr().add(j)));
                let (vr, vi) = (_mm256_loadu_ps(w.0.as_ptr().add(j)), _mm256_loadu_ps(w.1.as_ptr().add(j)));
                let odd = _mm256_xor_ps(_mm256_add_ps(_mm256_mul_ps(br, vi), _mm256_mul_ps(bi, vr)), sign);
                let odd = _mm256_permutevar8x32_ps(odd, reverse);
                // interleave: the unpacks work per 128 bit lane
                let lo = _mm256_unpacklo_ps(even, odd);
                let hi = _mm256_unpackhi_ps(even, odd);
                _mm256_storeu_ps(out.as_mut_ptr().add(2 * k), _mm256_permute2f128_ps::<0x20>(lo, hi));
                _mm256_storeu_ps(out.as_mut_ptr().add(2 * k + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
            }
        }
    }
}

/// The pre- and post-twiddle of the DCT-IV with NEON.
#[cfg(target_arch = "aarch64")]
mod twiddle_simd {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn reversed(v: float32x4_t) -> float32x4_t {
        let r = vrev64q_f32(v);
        vcombine_f32(vget_high_f32(r), vget_low_f32(r))
    }

    /// `x[n] = scale · (u[2n] + i·u[m-1-2n]) · w[n]` for n < m/2.
    pub fn pre(u: &[f32], scale: f32, w: (&[f32], &[f32]), x: (&mut [f32], &mut [f32])) {
        let m = u.len();
        let q = m / 2;
        assert!(m % 16 == 0 && w.0.len() == q && w.1.len() == q && x.0.len() == q && x.1.len() == q);
        // SAFETY: n + 3 < q indexes the q long slices; u is read at 2n..2n + 8 and at
        // m - 8 - 2n..m - 2n, both inside 0..m because 2n + 8 <= m.
        unsafe {
            let k = vdupq_n_f32(scale);
            for n in (0..q).step_by(4) {
                let a = vmulq_f32(vld2q_f32(u.as_ptr().add(2 * n)).0, k);
                let b = vmulq_f32(reversed(vld2q_f32(u.as_ptr().add(m - 8 - 2 * n)).1), k);
                let (wr, wi) = (vld1q_f32(w.0.as_ptr().add(n)), vld1q_f32(w.1.as_ptr().add(n)));
                vst1q_f32(x.0.as_mut_ptr().add(n), vfmsq_f32(vmulq_f32(a, wr), b, wi));
                vst1q_f32(x.1.as_mut_ptr().add(n), vfmaq_f32(vmulq_f32(a, wi), b, wr));
            }
        }
    }

    /// With `t = x[k] · w[k]`: `out[2k] = Re t`, `out[m-1-2k] = -Im t` for k < m/2.
    pub fn post(x: (&[f32], &[f32]), w: (&[f32], &[f32]), out: &mut [f32]) {
        let m = out.len();
        let q = m / 2;
        assert!(m % 16 == 0 && w.0.len() == q && w.1.len() == q && x.0.len() == q && x.1.len() == q);
        // SAFETY: k + 3 < q and j + 3 < q index the q long slices; out is written at
        // 2k..2k + 8, inside 0..m.
        unsafe {
            for k in (0..q).step_by(4) {
                // even outputs 2k.. come from x[k..], the odd ones in between from
                // x[q-1-k], x[q-2-k], ...
                let j = q - 4 - k;
                let (ar, ai) = (vld1q_f32(x.0.as_ptr().add(k)), vld1q_f32(x.1.as_ptr().add(k)));
                let (wr, wi) = (vld1q_f32(w.0.as_ptr().add(k)), vld1q_f32(w.1.as_ptr().add(k)));
                let even = vfmsq_f32(vmulq_f32(ar, wr), ai, wi);
                let (br, bi) = (vld1q_f32(x.0.as_ptr().add(j)), vld1q_f32(x.1.as_ptr().add(j)));
                let (vr, vi) = (vld1q_f32(w.0.as_ptr().add(j)), vld1q_f32(w.1.as_ptr().add(j)));
                let odd = reversed(vnegq_f32(vfmaq_f32(vmulq_f32(br, vi), bi, vr)));
                vst2q_f32(out.as_mut_ptr().add(2 * k), float32x4x2_t(even, odd));
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod twiddle_simd {
    pub fn pre(_: &[f32], _: f32, _: (&[f32], &[f32]), _: (&mut [f32], &mut [f32])) {
        unreachable!()
    }
    pub fn post(_: (&[f32], &[f32]), _: (&[f32], &[f32]), _: &mut [f32]) {
        unreachable!()
    }
}

/// MDCT of a fixed size producing `m` coefficients from `2m` samples.
pub struct Mdct {
    m: usize,
    fft: Fft,
    /// `exp(-iπ·n/m)`, n < m/2
    pre_re: Vec<f32>,
    pre_im: Vec<f32>,
    /// `exp(-iπ·(4k+1)/(4m))`, k < m/2
    post_re: Vec<f32>,
    post_im: Vec<f32>,
    /// Scratch: FFT input and output (real, imaginary), `m/2` each.
    work: [Vec<f32>; 4],
    fold: Vec<f32>,
    spec: Vec<f32>,
}

impl Mdct {
    pub fn new(m: usize) -> Mdct {
        let q = m / 2;
        let angles = |f: &dyn Fn(usize) -> f64| -> (Vec<f32>, Vec<f32>) {
            ((0..q).map(|n| f(n).cos() as f32).collect(), (0..q).map(|n| f(n).sin() as f32).collect())
        };
        let (pre_re, pre_im) = angles(&|n| -PI * n as f64 / m as f64);
        let (post_re, post_im) = angles(&|k| -PI * (4 * k + 1) as f64 / (4 * m) as f64);
        Mdct {
            m,
            fft: Fft::new(q),
            pre_re,
            pre_im,
            post_re,
            post_im,
            work: std::array::from_fn(|_| vec![0.0; q]),
            fold: vec![0.0; m],
            spec: vec![0.0; m],
        }
    }

    /// DCT-IV of `u[..m]` scaled by `scale`, written to `out[..m]`.
    pub(crate) fn dct4(&mut self, u: &[f32], out: &mut [f32], scale: f32) {
        let m = self.m;
        let (u, out) = (&u[..m], &mut out[..m]);
        let [in_re, in_im, re, im] = &mut self.work;
        let simd = cfg!(target_arch = "aarch64") && !self.fft.portable;
        // x86-64: the twiddles need whole vectors (m a multiple of 16, of 32 for AVX2)
        let x86 = match self.fft.x86_tier() {
            Some(Tier::Avx2) if m % 32 == 0 => Some(Tier::Avx2),
            Some(_) if m % 16 == 0 => Some(Tier::Sse2),
            _ => None,
        };
        // x[n] = (u[2n] + i·u[m-1-2n]) · pre[n]
        if let Some(tier) = x86 {
            x86_twiddle::pre(tier, u, scale, (&self.pre_re, &self.pre_im), (in_re, in_im));
        } else if simd {
            twiddle_simd::pre(u, scale, (&self.pre_re, &self.pre_im), (in_re, in_im));
        } else {
            let even = u.chunks_exact(2).map(|c| c[0]);
            let odd = u.chunks_exact(2).rev().map(|c| c[1]);
            let pre = self.pre_re.iter().zip(&self.pre_im);
            for ((((x_re, x_im), a), b), (&w_re, &w_im)) in
                in_re.iter_mut().zip(in_im.iter_mut()).zip(even).zip(odd).zip(pre)
            {
                let (a, b) = (a * scale, b * scale);
                *x_re = a * w_re - b * w_im;
                *x_im = a * w_im + b * w_re;
            }
        }
        self.fft.process(in_re, in_im, re, im);
        // t = X[k] · post[k];  out[2k] = Re t,  out[m-1-2k] = -Im t
        if let Some(tier) = x86 {
            x86_twiddle::post(tier, (re, im), (&self.post_re, &self.post_im), out);
        } else if simd {
            twiddle_simd::post((re, im), (&self.post_re, &self.post_im), out);
        } else {
            let post = self.post_re.iter().zip(&self.post_im);
            for (((y_re, y_im), (&t_re, &t_im)), (&w_re, &w_im)) in
                in_re.iter_mut().zip(in_im.iter_mut()).zip(re.iter().zip(im.iter())).zip(post)
            {
                *y_re = t_re * w_re - t_im * w_im;
                *y_im = -(t_re * w_im + t_im * w_re);
            }
            for ((o, &a), &b) in out.chunks_exact_mut(2).zip(in_re.iter()).zip(in_im.iter().rev()) {
                o[0] = a;
                o[1] = b;
            }
        }
    }

    /// Forward MDCT of the (already windowed) block `z[..2m]` into `out[..m]`.
    pub fn forward(&mut self, z: &[f32], out: &mut [f32]) {
        let m = self.m;
        let h = m / 2;
        let z = &z[..2 * m];
        let mut fold = std::mem::take(&mut self.fold);
        for n in 0..h {
            fold[n] = -z[3 * h - 1 - n] - z[3 * h + n];
            fold[h + n] = z[n] - z[m - 1 - n];
        }
        self.dct4(&fold, out, 2.0);
        self.fold = fold;
    }

    /// Inverse MDCT of `x[..m]` scaled by `gain` into `out[..2m]` (time aliased, not
    /// yet windowed).
    pub fn inverse_scaled(&mut self, x: &[f32], out: &mut [f32], gain: f32) {
        let m = self.m;
        let h = m / 2;
        let mut y = std::mem::take(&mut self.spec);
        self.dct4(x, &mut y, gain / m as f32);
        let out = &mut out[..2 * m];
        let (y_lo, y_hi) = y.split_at(h);
        let (o0, rest) = out.split_at_mut(h);
        let (o1, rest) = rest.split_at_mut(h);
        let (o2, o3) = rest.split_at_mut(h);
        // out[n] = y[h+n],  out[h+n] = -y[m-1-n],  out[m+n] = -y[h-1-n],  out[m+h+n] = -y[n]
        o0.copy_from_slice(y_hi);
        for (o, &v) in o1.iter_mut().zip(y_hi.iter().rev()) {
            *o = -v;
        }
        for (o, &v) in o2.iter_mut().zip(y_lo.iter().rev()) {
            *o = -v;
        }
        for (o, &v) in o3.iter_mut().zip(y_lo.iter()) {
            *o = -v;
        }
        self.spec = y;
    }

    /// Inverse MDCT of `x[..m]` into `out[..2m]` (time aliased, not yet windowed).
    #[cfg(test)]
    pub fn inverse(&mut self, x: &[f32], out: &mut [f32]) {
        self.inverse_scaled(x, out, 1.0);
    }
}

/// Rising half of the sine window of length `2·half`.
pub fn sine_window(half: usize) -> Vec<f32> {
    (0..half).map(|n| ((n as f64 + 0.5) * PI / (2.0 * half as f64)).sin() as f32).collect()
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..60 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Rising half of the Kaiser-Bessel derived window of length `2·half`.
pub fn kbd_window(half: usize, alpha: f64) -> Vec<f32> {
    let mut acc = Vec::with_capacity(half + 1);
    let mut sum = 0.0;
    for n in 0..=half {
        let t = (2.0 * n as f64 / half as f64) - 1.0;
        sum += bessel_i0(PI * alpha * (1.0 - t * t).max(0.0).sqrt());
        acc.push(sum);
    }
    (0..half).map(|n| (acc[n] / sum).sqrt() as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_mdct(z: &[f64], m: usize) -> Vec<f64> {
        let n = 2 * m;
        let n0 = (m as f64 + 1.0) / 2.0;
        (0..m)
            .map(|k| {
                2.0 * (0..n)
                    .map(|i| z[i] * (2.0 * PI / n as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos())
                    .sum::<f64>()
            })
            .collect()
    }

    fn direct_imdct(x: &[f64], m: usize) -> Vec<f64> {
        let n = 2 * m;
        let n0 = (m as f64 + 1.0) / 2.0;
        (0..n)
            .map(|i| {
                2.0 / n as f64
                    * (0..m)
                        .map(|k| x[k] * (2.0 * PI / n as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos())
                        .sum::<f64>()
            })
            .collect()
    }

    fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn fft_matches_definition_in_both_implementations() {
        for &n in &[16usize, 32, 64, 128, 512] {
            let (x_re, x_im) = (noise(n, 21), noise(n, 22));
            let direct: Vec<(f64, f64)> = (0..n)
                .map(|k| {
                    (0..n).fold((0.0, 0.0), |acc, i| {
                        let a = -2.0 * PI * (i * k % n) as f64 / n as f64;
                        let (re, im) = (x_re[i] as f64, x_im[i] as f64);
                        (acc.0 + re * a.cos() - im * a.sin(), acc.1 + re * a.sin() + im * a.cos())
                    })
                })
                .collect();
            for portable in [false, true] {
                let mut fft = Fft::new(n);
                fft.portable = portable;
                let (mut re, mut im) = (vec![0.0; n], vec![0.0; n]);
                fft.process(&x_re, &x_im, &mut re, &mut im);
                for k in 0..n {
                    let err = (re[k] as f64 - direct[k].0).abs().max((im[k] as f64 - direct[k].1).abs());
                    assert!(err < 1e-4 * (n as f64).sqrt(), "n={n} portable={portable} k={k} err={err}");
                }
            }
        }
    }

    /// Every x86-64 tier the CPU has gives the bits of the portable code: the FFT, the
    /// DCT-IV of the QMF bank (64) and both MDCT sizes.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_tiers_are_bit_identical_to_the_portable_code() {
        let tiers: Vec<&str> = fffmpeg_core::cpu::available().map(|t| t.name()).collect();
        eprintln!("tiers compared with the portable code: {tiers:?}");
        for &n in &[16usize, 32, 64, 128, 256, 512] {
            let (x_re, x_im) = (noise(n, 31), noise(n, 32));
            let mut want = (vec![0.0f32; n], vec![0.0f32; n]);
            let mut fft = Fft::new(n);
            fft.portable = true;
            fft.process(&x_re, &x_im, &mut want.0, &mut want.1);
            for tier in fffmpeg_core::cpu::available() {
                let mut fft = Fft::new(n);
                fft.tier = tier;
                let mut got = (vec![0.0f32; n], vec![0.0f32; n]);
                fft.process(&x_re, &x_im, &mut got.0, &mut got.1);
                let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(same(&got.0, &want.0) && same(&got.1, &want.1), "fft n={n} tier {}", tier.name());
            }
        }
        for &m in &[32usize, 64, 128, 1024] {
            let x = noise(m, 33);
            let mut want = vec![0.0f32; m];
            let mut mdct = Mdct::new(m);
            mdct.fft.portable = true;
            mdct.dct4(&x, &mut want, 0.37);
            for tier in fffmpeg_core::cpu::available() {
                let mut mdct = Mdct::new(m);
                mdct.fft.tier = tier;
                let mut got = vec![0.0f32; m];
                mdct.dct4(&x, &mut got, 0.37);
                assert!(
                    got.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "dct4 m={m} tier {}",
                    tier.name()
                );
            }
        }
    }

    #[test]
    fn simd_and_portable_transforms_agree() {
        for &m in &[128usize, 1024] {
            let x = noise(m, 9);
            let mut out = [vec![0.0f32; 2 * m], vec![0.0f32; 2 * m]];
            for (portable, out) in out.iter_mut().enumerate() {
                let mut mdct = Mdct::new(m);
                mdct.fft.portable = portable == 1;
                mdct.inverse(&x, out);
            }
            let err = out[0].iter().zip(&out[1]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(err < 2e-6, "m={m} err={err}");
        }
    }

    #[test]
    fn forward_matches_definition() {
        for &m in &[128usize, 1024] {
            let z = noise(2 * m, 7);
            let mut mdct = Mdct::new(m);
            let mut out = vec![0.0; m];
            mdct.forward(&z, &mut out);
            let zr: Vec<f64> = z.iter().map(|&v| v as f64).collect();
            let r = direct_mdct(&zr, m);
            let err = out.iter().zip(&r).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
            let mag = r.iter().map(|v| v.abs()).fold(0.0, f64::max);
            assert!(err < mag * 1e-5, "m={m} err={err} mag={mag}");
        }
    }

    #[test]
    fn inverse_matches_definition() {
        for &m in &[128usize, 1024] {
            let x = noise(m, 3);
            let mut mdct = Mdct::new(m);
            let mut out = vec![0.0; 2 * m];
            mdct.inverse(&x, &mut out);
            let xr: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let r = direct_imdct(&xr, m);
            let err = out.iter().zip(&r).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
            let mag = r.iter().map(|v| v.abs()).fold(0.0, f64::max);
            assert!(err < mag * 1e-4, "m={m} err={err} mag={mag}");
        }
    }

    #[test]
    fn tdac_reconstruction() {
        let m = 1024;
        let w = sine_window(m);
        let k = kbd_window(m, 4.0);
        for win in [&w, &k] {
            // Princen-Bradley condition
            for n in 0..m {
                let s = win[n] * win[n] + win[m - 1 - n] * win[m - 1 - n];
                assert!((s - 1.0).abs() < 1e-5);
            }
            let x = noise(4 * m, 11);
            let mut mdct = Mdct::new(m);
            let mut prev = vec![0.0f32; m];
            let mut recon = Vec::new();
            for b in 0..3 {
                let mut z = vec![0.0f32; 2 * m];
                for n in 0..m {
                    z[n] = x[b * m + n] * win[n];
                    z[m + n] = x[b * m + m + n] * win[m - 1 - n];
                }
                let mut c = vec![0.0; m];
                mdct.forward(&z, &mut c);
                let mut y = vec![0.0; 2 * m];
                mdct.inverse(&c, &mut y);
                for n in 0..m {
                    recon.push(prev[n] + y[n] * win[n]);
                    prev[n] = y[m + n] * win[m - 1 - n];
                }
            }
            // blocks 1.. are fully reconstructed: recon[m..3m] == x[m..3m]
            for n in m..3 * m {
                assert!((recon[n] - x[n]).abs() < 1e-4, "n={n} {} {}", recon[n], x[n]);
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// `cargo test --release -p fffmpeg-aac mdct_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn mdct_speed() {
        for m in [1024usize, 128] {
            let mut mdct = Mdct::new(m);
            let x: Vec<f32> = (0..m).map(|i| ((i * 7919) % 1000) as f32 - 500.0).collect();
            let mut out = vec![0.0; 2 * m];
            let rounds = 200_000 * 128 / m;
            let t = std::time::Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..rounds {
                mdct.inverse_scaled(std::hint::black_box(&x), &mut out, 1.0);
                acc += out[5];
            }
            let ns = t.elapsed().as_secs_f64() * 1e9 / rounds as f64;
            println!("imdct {m}: {ns:.0} ns ({acc})");
            let fft = Fft::new(m / 2);
            let (ir, ii) = (x[..m / 2].to_vec(), x[m / 2..].to_vec());
            let (mut re, mut im) = (vec![0.0; m / 2], vec![0.0; m / 2]);
            let t = std::time::Instant::now();
            for _ in 0..rounds {
                fft.process(std::hint::black_box(&ir), &ii, &mut re, &mut im);
                acc += re[5];
            }
            let ns = t.elapsed().as_secs_f64() * 1e9 / rounds as f64;
            println!("fft {}: {ns:.0} ns ({acc})", m / 2);
        }
    }
}
