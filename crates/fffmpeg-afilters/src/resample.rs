//! Sample-rate conversion: the `aresample` / `aformat` filters and the streaming
//! [`Resampler`].
//!
//! `aresample` converts like ffmpeg's by default: the engine is
//! [`SwrResampler`](crate::swr::SwrResampler), which reproduces libswresample's
//! resampler (see [`crate::swr`]) in the sample format swresample would work in for
//! the input at hand. `resampler=fff` selects the [`Resampler`] described below
//! instead: more taps and a sharper transition, but not ffmpeg's samples.
//! `resampler=soxr` is refused (libsoxr is not part of this program).
//!
//! # The `fff` resampler
//!
//! A band-limited polyphase FIR interpolator with a Kaiser-windowed sinc prototype.
//! The conversion ratio is reduced to `L/M`; output sample `n` sits at input position
//! `n·M/L`, i.e. input index `⌊n·M/L⌋` and phase `(n·M mod L)/L`.
//!
//! * `L` small enough: one exact filter per phase (no interpolation error at all).
//! * otherwise: `2^phase_shift` phases with linear interpolation between neighbours.
//!
//! When downsampling the prototype is stretched by `M/L` so that its cut-off follows
//! the *output* Nyquist frequency. Every phase is normalised to unity DC gain.
//!
//! ## Quality
//!
//! 80 taps (at the lower of the two rates), Kaiser β = 10.7, −6 dB point at Nyquist:
//! the response is flat (±0.001 dB) up to 0.91 × Nyquist (20 kHz for 44.1 kHz audio)
//! and everything beyond 1.09 × Nyquist is rejected by more than 100 dB, so aliases
//! and images can only land in the top 9 % of the band (above 20 kHz at 44.1 kHz).
//! For comparison libswresample's default (32 taps, β = 9, cut-off 0.97) starts to
//! roll off at 0.79 × Nyquist and reaches ~90 dB only at 1.16 × Nyquist.
//!
//! The filter is symmetric around the output instant (zero phase): output starts at the
//! same time as the input, the first/last samples see zeros outside the stream, and
//! exactly `⌈N·L/M⌉` samples are produced for `N` input samples. All positions are
//! tracked with integers, so the output is bit-identical for any chunking of the input.
use crate::fft::{bessel_i0, sinc};
use crate::swr::{FilterType, SwrConfig, SwrResampler};
use crate::swrmix::{MixFormat, SwrMixer};
use crate::util::{audio_inputs, desc, layout_channels, split_list, O};
use fffmpeg_core::rational::gcd;
use fffmpeg_core::sample::SampleFormat;
use fffmpeg_core::{
    AudioData, AudioFrame, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result,
};
use rayon::prelude::*;

/// Quality settings of a [`Resampler`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResampleConfig {
    /// Filter taps per phase at unity ratio (scaled up automatically when downsampling).
    pub filter_size: usize,
    /// log2 of the phase count used when the ratio needs an interpolated filter bank.
    pub phase_shift: u32,
    /// −6 dB point relative to the lower of the two Nyquist frequencies; `0` = automatic
    /// (= 1.0: the transition band is centred on Nyquist, like a half-band filter).
    pub cutoff: f64,
    /// Kaiser window β (stop-band attenuation ≈ `β/0.1102 + 8.7` dB).
    pub kaiser_beta: f64,
}

impl Default for ResampleConfig {
    fn default() -> Self {
        ResampleConfig { filter_size: 80, phase_shift: 10, cutoff: 0.0, kaiser_beta: 10.7 }
    }
}

impl ResampleConfig {
    /// Width of the transition band (pass-band edge to stop-band edge) as a fraction of
    /// the sampling rate, from Kaiser's design formula.
    pub fn transition_width(&self) -> f64 {
        let att = self.kaiser_beta / 0.1102 + 8.7;
        (att - 7.95) / (14.36 * (self.filter_size.max(2) - 1) as f64)
    }
    /// The effective −6 dB point (fraction of Nyquist).
    pub fn effective_cutoff(&self) -> f64 {
        if self.cutoff > 0.0 {
            self.cutoff.min(1.0)
        } else {
            1.0
        }
    }
}

/// The polyphase coefficient bank.
struct Bank {
    taps: usize,
    /// Number of stored phases (`L` in exact mode, `P + 1` in interpolated mode).
    phases: usize,
    /// `phases * taps` coefficients.
    coef: Vec<f32>,
    /// Interpolated mode: `coef[p + 1] - coef[p]`.
    delta: Vec<f32>,
    interpolated: bool,
}

/// Streaming multi-channel sample-rate converter. See the [module docs](self).
pub struct Resampler {
    in_rate: u32,
    out_rate: u32,
    /// Reduced ratio: `out/in = l/m`.
    l: u64,
    m: u64,
    bank: Bank,
    half: usize,
    /// Per-channel input history; `buf[c][0]` is input sample `buf_start`.
    buf: Vec<Vec<f32>>,
    buf_start: i64,
    /// Input samples received.
    total_in: i64,
    /// Next output sample index and its input position (`pos_i + pos_p / l`).
    n_out: i64,
    pos_i: i64,
    pos_p: u64,
    flushed: bool,
}

/// Sum of 16 lanes as a balanced tree (short dependency chain, fixed order).
#[inline(always)]
fn hsum(a: &[f32; 16]) -> f32 {
    let b =
        [a[0] + a[8], a[1] + a[9], a[2] + a[10], a[3] + a[11], a[4] + a[12], a[5] + a[13], a[6] + a[14], a[7] + a[15]];
    let c = [b[0] + b[4], b[1] + b[5], b[2] + b[6], b[3] + b[7]];
    (c[0] + c[2]) + (c[1] + c[3])
}

/// `acc + a * b`: a fused multiply-add where the CPU has one unconditionally.
#[inline(always)]
fn madd(acc: f32, a: f32, b: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, acc)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        acc + a * b
    }
}

/// Dot product with a fixed summation order: 16 independent lanes, then [`hsum`], then
/// the remainder one sample at a time. This is the portable definition; the x86-64
/// versions in [`x86`] perform the same operations lane for lane.
#[inline(always)]
fn dot_portable(x: &[f32], c: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let xc = x.chunks_exact(16);
    let cc = c.chunks_exact(16);
    let (xr, cr) = (xc.remainder(), cc.remainder());
    for (a, b) in xc.zip(cc) {
        for k in 0..16 {
            acc[k] = madd(acc[k], a[k], b[k]);
        }
    }
    let mut s = hsum(&acc);
    for (a, b) in xr.iter().zip(cr) {
        s += a * b;
    }
    s
}

#[inline(always)]
fn dot_interp_portable(x: &[f32], c: &[f32], d: &[f32], mu: f32) -> f32 {
    let mut acc = [0.0f32; 16];
    let xc = x.chunks_exact(16);
    let cc = c.chunks_exact(16);
    let dc = d.chunks_exact(16);
    let (xr, cr, dr) = (xc.remainder(), cc.remainder(), dc.remainder());
    for ((a, b), e) in xc.zip(cc).zip(dc) {
        for k in 0..16 {
            acc[k] = madd(acc[k], a[k], madd(b[k], mu, e[k]));
        }
    }
    let mut s = hsum(&acc);
    for ((a, b), e) in xr.iter().zip(cr).zip(dr) {
        s += a * (b + mu * e);
    }
    s
}

/// Dot product with a fixed summation order, on the fastest path that needs no
/// run-time dispatch (SSE2 on x86-64; elsewhere the portable loop, which compilers
/// vectorise on AArch64).
#[inline(always)]
pub(crate) fn dot(x: &[f32], c: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        x86::dot_sse2(x, c)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        dot_portable(x, c)
    }
}

/// How [`Bank::run_impl`] evaluates its dot products.
const KERNEL_PORTABLE: u8 = 0;
/// The baseline of the target (see [`dot`]).
const KERNEL_BASE: u8 = 1;
/// AVX2; only valid inside a function compiled for it.
#[cfg(target_arch = "x86_64")]
const KERNEL_AVX2: u8 = 2;

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! SSE2 and AVX2 versions of the two dot products. Lane `k` of the sixteen
    //! accumulators of the portable code lives in lane `k % W` of vector `k / W`; every
    //! lane sees the same multiply and the same add (separate instructions, no FMA), and
    //! the final reduction adds the lanes in the order of `hsum`, so the result has the
    //! same bits as the portable code.
    //!
    //! SAFETY (whole module): SSE2 is part of the x86-64 baseline; the AVX2 functions
    //! are only reachable from functions compiled for AVX2. All loads are unaligned and
    //! read 16 consecutive floats of a `chunks_exact(16)` chunk.
    use core::arch::x86_64::*;

    /// `(c0 + c2) + (c1 + c3)` of the four lanes of `c`.
    #[inline(always)]
    fn finish(c: __m128) -> f32 {
        // SAFETY: see the module comment.
        unsafe {
            let t = _mm_add_ps(c, _mm_movehl_ps(c, c));
            _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps::<1>(t, t)))
        }
    }

    #[inline(always)]
    pub(super) fn dot_sse2(x: &[f32], c: &[f32]) -> f32 {
        let xc = x.chunks_exact(16);
        let cc = c.chunks_exact(16);
        let (xr, cr) = (xc.remainder(), cc.remainder());
        // SAFETY: see the module comment.
        let mut s = unsafe {
            let mut acc = [_mm_setzero_ps(); 4];
            for (a, b) in xc.zip(cc) {
                let (a, b) = (a.as_ptr(), b.as_ptr());
                for (k, v) in acc.iter_mut().enumerate() {
                    *v = _mm_add_ps(*v, _mm_mul_ps(_mm_loadu_ps(a.add(4 * k)), _mm_loadu_ps(b.add(4 * k))));
                }
            }
            finish(_mm_add_ps(_mm_add_ps(acc[0], acc[2]), _mm_add_ps(acc[1], acc[3])))
        };
        for (a, b) in xr.iter().zip(cr) {
            s += a * b;
        }
        s
    }

    #[inline(always)]
    pub(super) fn dot_interp_sse2(x: &[f32], c: &[f32], d: &[f32], mu: f32) -> f32 {
        let xc = x.chunks_exact(16);
        let cc = c.chunks_exact(16);
        let dc = d.chunks_exact(16);
        let (xr, cr, dr) = (xc.remainder(), cc.remainder(), dc.remainder());
        // SAFETY: see the module comment.
        let mut s = unsafe {
            let m = _mm_set1_ps(mu);
            let mut acc = [_mm_setzero_ps(); 4];
            for ((a, b), e) in xc.zip(cc).zip(dc) {
                let (a, b, e) = (a.as_ptr(), b.as_ptr(), e.as_ptr());
                for (k, v) in acc.iter_mut().enumerate() {
                    let coef = _mm_add_ps(_mm_loadu_ps(b.add(4 * k)), _mm_mul_ps(m, _mm_loadu_ps(e.add(4 * k))));
                    *v = _mm_add_ps(*v, _mm_mul_ps(_mm_loadu_ps(a.add(4 * k)), coef));
                }
            }
            finish(_mm_add_ps(_mm_add_ps(acc[0], acc[2]), _mm_add_ps(acc[1], acc[3])))
        };
        for ((a, b), e) in xr.iter().zip(cr).zip(dr) {
            s += a * (b + mu * e);
        }
        s
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) fn dot_avx2(x: &[f32], c: &[f32]) -> f32 {
        let xc = x.chunks_exact(16);
        let cc = c.chunks_exact(16);
        let (xr, cr) = (xc.remainder(), cc.remainder());
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for (a, b) in xc.zip(cc) {
            let (a, b) = (a.as_ptr(), b.as_ptr());
            // SAFETY: both chunks hold 16 floats.
            unsafe {
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(a.add(8)), _mm256_loadu_ps(b.add(8))));
            }
        }
        let b = _mm256_add_ps(a0, a1);
        let mut s = finish(_mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps::<1>(b)));
        for (a, b) in xr.iter().zip(cr) {
            s += a * b;
        }
        s
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) fn dot_interp_avx2(x: &[f32], c: &[f32], d: &[f32], mu: f32) -> f32 {
        let xc = x.chunks_exact(16);
        let cc = c.chunks_exact(16);
        let dc = d.chunks_exact(16);
        let (xr, cr, dr) = (xc.remainder(), cc.remainder(), dc.remainder());
        let m = _mm256_set1_ps(mu);
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for ((a, b), e) in xc.zip(cc).zip(dc) {
            let (a, b, e) = (a.as_ptr(), b.as_ptr(), e.as_ptr());
            // SAFETY: all three chunks hold 16 floats.
            unsafe {
                let c0 = _mm256_add_ps(_mm256_loadu_ps(b), _mm256_mul_ps(m, _mm256_loadu_ps(e)));
                let c1 = _mm256_add_ps(_mm256_loadu_ps(b.add(8)), _mm256_mul_ps(m, _mm256_loadu_ps(e.add(8))));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(a), c0));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(a.add(8)), c1));
            }
        }
        let b = _mm256_add_ps(a0, a1);
        let mut s = finish(_mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps::<1>(b)));
        for ((a, b), e) in xr.iter().zip(cr).zip(dr) {
            s += a * (b + mu * e);
        }
        s
    }
}

/// The two dot products of [`Bank::run_impl`] for kernel `K`.
#[inline(always)]
fn dot_k<const K: u8>(x: &[f32], c: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if K == KERNEL_AVX2 {
        // SAFETY: `KERNEL_AVX2` is only instantiated by `Bank::run_avx2`, which is
        // compiled for AVX2 and only called when the CPU has it.
        return unsafe { x86::dot_avx2(x, c) };
    }
    if K == KERNEL_PORTABLE {
        dot_portable(x, c)
    } else {
        dot(x, c)
    }
}

#[inline(always)]
fn dot_interp_k<const K: u8>(x: &[f32], c: &[f32], d: &[f32], mu: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if K == KERNEL_AVX2 {
            // SAFETY: as in `dot_k`.
            return unsafe { x86::dot_interp_avx2(x, c, d, mu) };
        }
        if K != KERNEL_PORTABLE {
            return x86::dot_interp_sse2(x, c, d, mu);
        }
    }
    dot_interp_portable(x, c, d, mu)
}

impl Bank {
    fn build(l: u64, m: u64, cfg: &ResampleConfig) -> Bank {
        let down = (m as f64 / l as f64).max(1.0);
        // Taps: multiple of 16, stretched when decimating.
        let want = (cfg.filter_size.clamp(4, 4096) as f64 * down).ceil() as usize;
        let taps = want.div_ceil(16).max(1) * 16;
        let half = taps / 2;
        let fc = cfg.effective_cutoff() / down; // relative to the input Nyquist
        let exact = l <= 8192 && (l as usize) * taps <= (1 << 21);
        let stored = if exact { l as usize } else { (1usize << cfg.phase_shift.clamp(4, 15)) + 1 };
        let denom = if exact { l as f64 } else { (stored - 1) as f64 };
        let beta = cfg.kaiser_beta;
        let i0b = bessel_i0(beta);
        let mut coef = vec![0.0f32; stored * taps];
        let fill = |(p, row): (usize, &mut [f32])| {
            // Exact mode stores the rows in the order the outputs visit them (row j holds
            // phase j*M mod L), so the hot loop walks the table sequentially.
            let frac = if exact { ((p as u128 * m as u128) % l as u128) as f64 / denom } else { p as f64 / denom };
            let mut tmp = vec![0.0f64; taps];
            let mut sum = 0.0f64;
            for (k, t) in tmp.iter_mut().enumerate() {
                // distance (in input samples) of tap k from the output instant
                let x = k as f64 - (half as f64 - 1.0) - frac;
                let wpos = x / half as f64;
                let w = if wpos.abs() >= 1.0 { 0.0 } else { bessel_i0(beta * (1.0 - wpos * wpos).sqrt()) / i0b };
                let v = fc * sinc(fc * x) * w;
                *t = v;
                sum += v;
            }
            let norm = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
            for (r, t) in row.iter_mut().zip(&tmp) {
                *r = (t * norm) as f32;
            }
        };
        if stored * taps >= 1 << 15 {
            coef.par_chunks_mut(taps).enumerate().for_each(fill);
        } else {
            coef.chunks_mut(taps).enumerate().for_each(fill);
        }
        let mut delta = Vec::new();
        if !exact {
            delta = vec![0.0f32; (stored - 1) * taps];
            for p in 0..stored - 1 {
                for k in 0..taps {
                    delta[p * taps + k] = coef[(p + 1) * taps + k] - coef[p * taps + k];
                }
            }
        }
        Bank { taps, phases: stored, coef, delta, interpolated: !exact }
    }

    /// Produce `out.len()` samples for one channel starting at position `(i, p)`;
    /// `row0` is the output index modulo `L`.
    /// `buf[0]` is input sample `buf_start`.
    ///
    /// On x86-64 the dot products are SSE2 code, or AVX2 code in a copy of the loop
    /// compiled for that instruction set when the CPU has it (one dispatch per call,
    /// not per sample). All of them perform the operations of the portable loop in the
    /// same order with separate multiplies and adds (never FMA), so the samples are
    /// bit-identical on every x86-64 CPU.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn run(
        &self,
        buf: &[f32],
        buf_start: i64,
        i: i64,
        p: u64,
        row0: usize,
        l: u64,
        m: u64,
        half: usize,
        out: &mut [f32],
    ) {
        self.run_tier(fffmpeg_core::cpu::tier(), buf, buf_start, i, p, row0, l, m, half, out)
    }

    /// [`Bank::run`] on a given tier: [`Tier::Scalar`](fffmpeg_core::cpu::Tier) is the
    /// portable loop, the SSE tiers the baseline kernel, AVX2 the AVX2 one (when the
    /// running CPU supports it, otherwise the baseline).
    #[allow(clippy::too_many_arguments)]
    fn run_tier(
        &self,
        tier: fffmpeg_core::cpu::Tier,
        buf: &[f32],
        buf_start: i64,
        i: i64,
        p: u64,
        row0: usize,
        l: u64,
        m: u64,
        half: usize,
        out: &mut [f32],
    ) {
        use fffmpeg_core::cpu::Tier;
        #[cfg(target_arch = "x86_64")]
        if tier >= Tier::Avx2 && fffmpeg_core::cpu::detected() >= Tier::Avx2 {
            // SAFETY: the running CPU supports AVX2 (`detected` says so).
            return unsafe { self.run_avx2(buf, buf_start, i, p, row0, l, m, half, out) };
        }
        if tier == Tier::Scalar && cfg!(target_arch = "x86_64") {
            self.run_impl::<KERNEL_PORTABLE>(buf, buf_start, i, p, row0, l, m, half, out)
        } else {
            self.run_impl::<KERNEL_BASE>(buf, buf_start, i, p, row0, l, m, half, out)
        }
    }

    /// [`Bank::run_impl`] compiled for AVX2, so that the AVX2 dot products inline.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn run_avx2(
        &self,
        buf: &[f32],
        buf_start: i64,
        i: i64,
        p: u64,
        row0: usize,
        l: u64,
        m: u64,
        half: usize,
        out: &mut [f32],
    ) {
        self.run_impl::<KERNEL_AVX2>(buf, buf_start, i, p, row0, l, m, half, out)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn run_impl<const K: u8>(
        &self,
        buf: &[f32],
        buf_start: i64,
        mut i: i64,
        mut p: u64,
        row0: usize,
        l: u64,
        m: u64,
        half: usize,
        out: &mut [f32],
    ) {
        let taps = self.taps;
        let (step_i, step_p) = ((m / l) as i64, m % l);
        let base0 = half as i64 - 1 + buf_start;
        if !self.interpolated {
            let rows = self.phases;
            let mut row = row0;
            for o in out.iter_mut() {
                let b = (i - base0) as usize;
                let c = &self.coef[row * taps..row * taps + taps];
                *o = dot_k::<K>(&buf[b..b + taps], c);
                row += 1;
                if row == rows {
                    row = 0;
                }
                i += step_i;
                p += step_p;
                if p >= l {
                    p -= l;
                    i += 1;
                }
            }
        } else {
            let np = (self.phases - 1) as u64;
            let inv_l = 1.0 / l as f64;
            for o in out.iter_mut() {
                let b = (i - base0) as usize;
                let scaled = p as u128 * np as u128;
                let idx = (scaled / l as u128) as usize;
                let mu = ((scaled % l as u128) as f64 * inv_l) as f32;
                let c = &self.coef[idx * taps..idx * taps + taps];
                let d = &self.delta[idx * taps..idx * taps + taps];
                *o = dot_interp_k::<K>(&buf[b..b + taps], c, d, mu);
                i += step_i;
                p += step_p;
                if p >= l {
                    p -= l;
                    i += 1;
                }
            }
        }
    }
}

impl Resampler {
    /// Create a converter from `in_rate` to `out_rate` for `channels` channels.
    pub fn new(in_rate: u32, out_rate: u32, channels: usize, cfg: ResampleConfig) -> Result<Resampler> {
        if in_rate == 0 || out_rate == 0 {
            return Err(Error::arg("resampler: sample rates must be positive"));
        }
        if channels == 0 || channels > 1024 {
            return Err(Error::arg("resampler: unsupported channel count"));
        }
        let g = gcd(in_rate as i64, out_rate as i64) as u64;
        let (l, m) = (out_rate as u64 / g, in_rate as u64 / g);
        if m as f64 / l as f64 > 4096.0 {
            return Err(Error::arg("resampler: conversion ratio too extreme"));
        }
        let bank = Bank::build(l, m, &cfg);
        let half = bank.taps / 2;
        Ok(Resampler {
            in_rate,
            out_rate,
            l,
            m,
            half,
            // history "before the stream": half-1 zeros
            buf: vec![vec![0.0; half - 1]; channels],
            buf_start: -(half as i64 - 1),
            bank,
            total_in: 0,
            n_out: 0,
            pos_i: 0,
            pos_p: 0,
            flushed: false,
        })
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }
    pub fn channels(&self) -> usize {
        self.buf.len()
    }
    /// Filter taps actually used per output sample.
    pub fn taps(&self) -> usize {
        self.bank.taps
    }
    /// True when the filter bank holds one exact filter per phase.
    pub fn is_exact(&self) -> bool {
        !self.bank.interpolated
    }
    /// Output samples produced so far.
    pub fn output_count(&self) -> i64 {
        self.n_out
    }
    /// Look-ahead in input samples: output for an input sample becomes available once
    /// this many later samples have arrived.
    pub fn latency(&self) -> usize {
        self.half
    }

    /// Feed one block (`input[channel][sample]`) and return whatever output is ready.
    pub fn process(&mut self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = input.first().map_or(0, |c| c.len());
        for (b, i) in self.buf.iter_mut().zip(input) {
            b.extend_from_slice(&i[..n.min(i.len())]);
            if i.len() < n {
                let l = b.len();
                b.resize(l + n - i.len(), 0.0);
            }
        }
        // channels missing from the input count as silence
        for b in self.buf.iter_mut().skip(input.len()) {
            let l = b.len();
            b.resize(l + n, 0.0);
        }
        self.total_in += n as i64;
        self.generate(self.total_in - self.half as i64)
    }

    /// Signal the end of the input and return the remaining output. The total output
    /// length is `ceil(input_len * out_rate / in_rate)`.
    pub fn flush(&mut self) -> Vec<Vec<f32>> {
        if self.flushed {
            return vec![Vec::new(); self.buf.len()];
        }
        self.flushed = true;
        for b in self.buf.iter_mut() {
            let l = b.len();
            b.resize(l + self.half, 0.0);
        }
        self.generate(self.total_in)
    }

    /// Generate all outputs whose integer input position is `< limit`.
    fn generate(&mut self, limit: i64) -> Vec<Vec<f32>> {
        let ch = self.buf.len();
        let n_end = if limit <= 0 {
            0
        } else {
            ((limit as i128 * self.l as i128 + self.m as i128 - 1) / self.m as i128) as i64
        };
        let count = (n_end - self.n_out).max(0) as usize;
        if count == 0 {
            return vec![Vec::new(); ch];
        }
        let mut out = vec![vec![0.0f32; count]; ch];
        let (bank, bs, i, p, l, m, half) =
            (&self.bank, self.buf_start, self.pos_i, self.pos_p, self.l, self.m, self.half);
        let row0 = (self.n_out as u64 % self.l) as usize;
        let work = count * bank.taps;
        if ch > 1 && work >= 1 << 20 {
            out.par_iter_mut().zip(self.buf.par_iter()).for_each(|(o, b)| bank.run(b, bs, i, p, row0, l, m, half, o));
        } else {
            for (o, b) in out.iter_mut().zip(&self.buf) {
                bank.run(b, bs, i, p, row0, l, m, half, o);
            }
        }
        // advance the position by `count` outputs
        self.n_out += count as i64;
        let adv = self.pos_p as u128 + count as u128 * self.m as u128;
        self.pos_i += (adv / self.l as u128) as i64;
        self.pos_p = (adv % self.l as u128) as u64;
        // drop history that no future output needs
        let keep_from = self.pos_i - (self.half as i64 - 1);
        let drop = (keep_from - self.buf_start).clamp(0, self.buf[0].len() as i64) as usize;
        if drop > 0 {
            for b in self.buf.iter_mut() {
                b.drain(..drop);
            }
            self.buf_start += drop as i64;
        }
        out
    }
}

/// One-shot conversion of a whole signal.
pub fn resample_all(input: &[Vec<f32>], in_rate: u32, out_rate: u32, cfg: ResampleConfig) -> Result<Vec<Vec<f32>>> {
    let mut r = Resampler::new(in_rate, out_rate, input.len().max(1), cfg)?;
    let mut out = r.process(input);
    for (o, t) in out.iter_mut().zip(r.flush()) {
        o.extend_from_slice(&t);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// aresample
// ---------------------------------------------------------------------------------------

/// The engine behind an `aresample` instance.
enum Engine {
    /// swresample-compatible (the default), in one of its internal sample formats.
    S16(SwrResampler<i16>),
    F32(SwrResampler<f32>),
    F64(SwrResampler<f64>),
    /// This crate's own 80-tap design (`resampler=fff`).
    Fff(Resampler),
}

/// swresample's internal sample formats that can resample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Internal {
    S16,
    F32,
    F64,
}

impl Internal {
    /// The format swresample picks for a conversion from `input` to `output`: 16-bit
    /// integers when both have at most 16 bits and the rate stays, when the two have
    /// at most three bytes per sample together (8 → 8, 8 ↔ 16 bit), or when 8 / 16-bit
    /// input is neither mixed nor resampled; otherwise single precision for input of
    /// up to four bytes per sample and double precision above.
    pub(crate) fn pick(input: SampleFormat, output: SampleFormat, same_rate: bool, rematrix: bool) -> Internal {
        let (i, o) = (input.bytes(), output.bytes());
        if (i <= 2 && o <= 2 && same_rate) || i + o <= 3 || (i <= 2 && !rematrix && same_rate) {
            Internal::S16
        } else if i <= 4 {
            Internal::F32
        } else {
            Internal::F64
        }
    }
    pub(crate) fn mix_format(self) -> MixFormat {
        match self {
            Internal::S16 => MixFormat::S16,
            Internal::F32 => MixFormat::F32,
            Internal::F64 => MixFormat::F64,
        }
    }
    fn from_name(s: &str) -> Option<Internal> {
        match s {
            "s16" | "s16p" => Some(Internal::S16),
            "flt" | "fltp" => Some(Internal::F32),
            "dbl" | "dblp" => Some(Internal::F64),
            _ => None,
        }
    }
}

/// How an `aresample` converts the rate.
#[derive(Clone, Copy, Debug, PartialEq)]
enum EngineConfig {
    Swr(SwrConfig),
    Fff(ResampleConfig),
}

/// Rate, channel and sample format converter shared by `aresample` and `aformat`: one
/// swresample context of ffmpeg.
struct AResample {
    out_rate: Option<u32>,
    /// Requested output layout (channel names), if any.
    out_layout: Option<Vec<String>>,
    /// `clev`, `slev`, `lfe_mix_level` when given; otherwise the levels of the frames
    /// (a decoder's downmix information) or swresample's defaults.
    levels: [Option<f64>; 3],
    cfg: EngineConfig,
    /// `osf`: convert the output to this sample format.
    out_fmt: Option<SampleFormat>,
    /// The sample format the consumer will convert to (an encoder at the end of the
    /// graph): decides like `osf`, but frames that need no other conversion pass as
    /// they are.
    hint_fmt: Option<SampleFormat>,
    /// `tsf`: force the internal sample format.
    internal: Option<Internal>,
    in_rate: u32,
    rate: u32,
    in_channels: usize,
    out_channels: usize,
    /// swresample's order of the two stages.
    resample_first: bool,
    /// Built from the first frame, whose sample format decides the working format.
    st: Option<State>,
    /// Pending normalisation gain of the frames passing through (`AudioFrame::int_gain`).
    int_gain: f32,
    /// Layout and downmix levels of the frames going out.
    channel_mask: u64,
    downmix: Option<[f32; 3]>,
    first_pts: Option<i64>,
    forced_first_pts: Option<i64>,
    /// `async` & co: make the samples fit their timestamps.
    sync: Option<Sync>,
    /// Input samples seen (with those put in, without those left out).
    fed: i64,
    /// Timestamp of the first input sample, in input samples.
    origin: Option<i64>,
    /// Input samples still to be left out.
    drop: usize,
    /// Output samples sent.
    sent: i64,
    done: bool,
}

/// How samples are made to fit their timestamps, all in seconds (see ffmpeg-resampler(1)).
#[derive(Clone, Copy, Debug)]
struct Sync {
    /// Differences up to this are left alone.
    min_comp: f64,
    /// Above this, silence goes in or samples are left out at once.
    min_hard_comp: f64,
    /// Over which time a smaller difference is spread ...
    duration: f64,
    /// ... and by which part of its length the audio may be stretched for it at most.
    max_soft_comp: f64,
}

/// The stages of a running conversion.
struct State {
    internal: Internal,
    in_fmt: SampleFormat,
    rs: Option<Engine>,
    mixer: Option<SwrMixer>,
    /// For a matrix that only copies the channels of 32-bit integer samples that stay
    /// 32-bit integers at the same rate: which input each output channel is (`None`:
    /// silence). The samples then stay as they are, as without a matrix.
    map: Option<Vec<Option<usize>>>,
    /// Layout and levels the mixer was built for.
    key: (u64, Option<[f32; 3]>),
}

fn fff_config_from(o: &O) -> Result<ResampleConfig> {
    let d = ResampleConfig::default();
    Ok(ResampleConfig {
        filter_size: o.int_in(&["filter_size"], d.filter_size as i64, 4, 4096)? as usize,
        phase_shift: o.int_in(&["phase_shift"], d.phase_shift as i64, 4, 15)? as u32,
        cutoff: o.num_in(&["cutoff", "resample_cutoff"], 0.0, 0.0, 1.0)?,
        kaiser_beta: o.num_in(&["kaiser_beta"], d.kaiser_beta, 2.0, 20.0)?,
    })
}

fn swr_config_from(o: &O) -> Result<SwrConfig> {
    let d = SwrConfig::default();
    let filter_type = match o.raw(&["filter_type"]).map(str::trim) {
        None | Some("kaiser") | Some("2") => FilterType::Kaiser,
        Some("blackman_nuttall") | Some("1") => FilterType::BlackmanNuttall,
        Some("cubic") | Some("0") => FilterType::Cubic,
        Some(other) => return Err(Error::arg(format!("aresample: unknown filter_type '{other}'"))),
    };
    Ok(SwrConfig {
        filter_size: o.int_in(&["filter_size"], d.filter_size as i64, 0, i32::MAX as i64)? as u32,
        phase_shift: o.int_in(&["phase_shift"], d.phase_shift as i64, 0, 24)? as u32,
        linear_interp: o.flag(&["linear_interp"], d.linear_interp),
        exact_rational: o.flag(&["exact_rational"], d.exact_rational),
        cutoff: o.num_in(&["cutoff", "resample_cutoff"], 0.0, 0.0, 1.0)?,
        filter_type,
        kaiser_beta: o.num_in(&["kaiser_beta"], d.kaiser_beta, 2.0, 16.0)?,
    })
}

/// The engine selected by `resampler=` and its options.
fn config_from(o: &O) -> Result<EngineConfig> {
    match o.raw(&["resampler"]).map(str::trim) {
        None | Some("swr") | Some("0") => Ok(EngineConfig::Swr(swr_config_from(o)?)),
        Some("fff") => Ok(EngineConfig::Fff(fff_config_from(o)?)),
        Some("soxr") | Some("1") => Err(Error::arg(
            "aresample: the soxr resampler is not available; use resampler=swr (the default, as ffmpeg) \
             or resampler=fff (80 taps, sharper)",
        )),
        Some(other) => Err(Error::arg(format!("aresample: unknown resampler '{other}' (swr, fff)"))),
    }
}

fn sample_fmt_option(o: &O, names: &[&str]) -> Result<Option<SampleFormat>> {
    match o.raw(names).map(str::trim) {
        None | Some("none") => Ok(None),
        Some(n) => {
            SampleFormat::from_name(n.strip_suffix('p').filter(|b| SampleFormat::from_name(b).is_some()).unwrap_or(n))
                .map(Some)
                .ok_or_else(|| Error::arg(format!("aresample: unknown sample format '{n}'")))
        }
    }
}

fn make_aresample(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let rate = match o.raw(&["sample_rate", "osr", "out_sample_rate"]) {
        Some(_) => {
            let r = o.num(&["sample_rate", "osr", "out_sample_rate"], 0.0)?;
            if r < 0.0 || r > 3_072_000.0 {
                return Err(Error::arg(format!("aresample: invalid sample rate {r}")));
            }
            (r >= 1.0).then_some(r.round() as u32)
        }
        None => None,
    };
    let out_layout = match o.raw(&["ochl", "out_chlayout", "ocl", "out_channel_layout"]) {
        Some(l) => {
            Some(layout_channels(l).ok_or_else(|| Error::arg(format!("aresample: unknown channel layout '{l}'")))?)
        }
        // ac=N is what `-ac N` asks for: the default layout of N channels
        None => match o.raw(&["och", "out_channel_count", "ac"]) {
            Some(n) => {
                Some(layout_channels(n).ok_or_else(|| Error::arg(format!("aresample: bad channel count '{n}'")))?)
            }
            None => None,
        },
    };
    let internal = match o.raw(&["tsf", "internal_sample_fmt"]).map(str::trim) {
        None | Some("none") => None,
        Some(n) => Some(Internal::from_name(n).ok_or_else(|| {
            Error::arg(format!("aresample: internal sample format '{n}' is not supported (s16p, fltp, dblp)"))
        })?),
    };
    let mut f = AResample::new(rate, out_layout, config_from(&o)?);
    f.out_fmt = sample_fmt_option(&o, &["osf", "out_sample_fmt"])?;
    f.internal = internal;
    let level = |names: &[&str]| -> Result<Option<f64>> {
        Ok(match o.raw(names) {
            Some(_) => Some(o.num_in(names, 0.0, -32.0, 32.0)?),
            None => None,
        })
    };
    f.levels =
        [level(&["clev", "center_mix_level"])?, level(&["slev", "surround_mix_level"])?, level(&["lfe_mix_level"])?];
    f.forced_first_pts = match o.raw(&["first_pts"]) {
        Some(_) => Some(o.int(&["first_pts"], 0)?),
        None => None,
    };
    let amount = o.num(&["async"], 0.0)?;
    let min_comp = match o.raw(&["min_comp"]) {
        Some(_) => o.num_in(&["min_comp"], 0.0, 0.0, f32::MAX as f64)?,
        None if amount > 0.0 => 0.001,
        None => f32::MAX as f64,
    };
    let mut max_soft_comp = o.num(&["max_soft_comp"], 0.0)?.abs();
    // samples per second, turned into a part of the length when the rate is known
    if amount > 1.0 {
        max_soft_comp = -amount;
    }
    if min_comp < f32::MAX as f64 {
        if max_soft_comp != 0.0 && matches!(f.cfg, EngineConfig::Fff(_)) {
            return Err(Error::arg("aresample: resampler=fff cannot stretch audio (async > 1, max_soft_comp)"));
        }
        f.sync = Some(Sync {
            min_comp,
            min_hard_comp: o.num_in(&["min_hard_comp"], 0.1, 0.0, i32::MAX as f64)?,
            duration: o.num_in(&["comp_duration"], 1.0, 0.0, i32::MAX as f64)?,
            max_soft_comp,
        });
    }
    Ok(Box::new(f))
}

/// `(s · 2^15)` rounded to the nearest integer (ties to even) and clipped.
#[inline(always)]
fn f32_to_i16(s: f32) -> i16 {
    fffmpeg_core::sample::rint_clamped((s * 32768.0) as f64, -32768.0, 32767.0) as i16
}

/// `n` samples of `data` from `at` in the working format, with the arithmetic of
/// swresample's input stage; `data` itself when that is all of it as it is.
pub(crate) fn in_internal(
    data: &AudioData,
    at: usize,
    n: usize,
    internal: Internal,
) -> std::borrow::Cow<'_, AudioData> {
    let there = matches!(
        (data, internal),
        (AudioData::S16(_), Internal::S16) | (AudioData::F32(_), Internal::F32) | (AudioData::F64(_), Internal::F64)
    );
    if there && at == 0 && n == data.samples() {
        std::borrow::Cow::Borrowed(data)
    } else {
        std::borrow::Cow::Owned(to_internal(data, at, n, internal))
    }
}

/// [`in_internal`] as a copy.
pub(crate) fn to_internal(data: &AudioData, at: usize, n: usize, internal: Internal) -> AudioData {
    let end = at + n;
    match internal {
        Internal::F32 => AudioData::F32(match data {
            AudioData::U8(p) => p
                .iter()
                .map(|c| c[at..end].iter().map(|&s| (s as i32 - 128) as f32 * (1.0 / 128.0)).collect())
                .collect(),
            AudioData::S16(p) => {
                p.iter().map(|c| c[at..end].iter().map(|&s| s as f32 * (1.0 / 32768.0)).collect()).collect()
            }
            AudioData::S32(p) => {
                p.iter().map(|c| c[at..end].iter().map(|&s| s as f32 * (1.0 / 2147483648.0)).collect()).collect()
            }
            AudioData::F32(p) => p.iter().map(|c| c[at..end].to_vec()).collect(),
            AudioData::F64(p) => p.iter().map(|c| c[at..end].iter().map(|&s| s as f32).collect()).collect(),
        }),
        Internal::F64 => AudioData::F64(match data {
            AudioData::U8(p) => p
                .iter()
                .map(|c| c[at..end].iter().map(|&s| (s as i32 - 128) as f64 * (1.0 / 128.0)).collect())
                .collect(),
            AudioData::S16(p) => {
                p.iter().map(|c| c[at..end].iter().map(|&s| s as f64 * (1.0 / 32768.0)).collect()).collect()
            }
            AudioData::S32(p) => {
                p.iter().map(|c| c[at..end].iter().map(|&s| s as f64 * (1.0 / 2147483648.0)).collect()).collect()
            }
            AudioData::F32(p) => p.iter().map(|c| c[at..end].iter().map(|&s| s as f64).collect()).collect(),
            AudioData::F64(p) => p.iter().map(|c| c[at..end].to_vec()).collect(),
        }),
        Internal::S16 => AudioData::S16(match data {
            AudioData::U8(p) => {
                p.iter().map(|c| c[at..end].iter().map(|&s| ((s as i16) - 128) << 8).collect()).collect()
            }
            AudioData::S16(p) => p.iter().map(|c| c[at..end].to_vec()).collect(),
            AudioData::S32(p) => p.iter().map(|c| c[at..end].iter().map(|&s| (s >> 16) as i16).collect()).collect(),
            AudioData::F32(p) => p.iter().map(|c| c[at..end].iter().map(|&s| f32_to_i16(s)).collect()).collect(),
            AudioData::F64(p) => p
                .iter()
                .map(|c| {
                    c[at..end]
                        .iter()
                        .map(|&s| fffmpeg_core::sample::rint_clamped(s * 32768.0, -32768.0, 32767.0) as i16)
                        .collect()
                })
                .collect(),
        }),
    }
}

impl AResample {
    fn new(out_rate: Option<u32>, out_layout: Option<Vec<String>>, cfg: EngineConfig) -> AResample {
        AResample {
            out_rate,
            out_layout,
            levels: [None; 3],
            cfg,
            out_fmt: None,
            hint_fmt: None,
            internal: None,
            in_rate: 0,
            rate: 0,
            in_channels: 0,
            out_channels: 0,
            resample_first: false,
            st: None,
            int_gain: 1.0,
            channel_mask: 0,
            downmix: None,
            first_pts: None,
            forced_first_pts: None,
            sync: None,
            fed: 0,
            origin: None,
            drop: 0,
            sent: 0,
            done: false,
        }
    }

    fn make_engine(&self, internal: Internal) -> Result<Engine> {
        let (a, b) = (self.in_rate, self.rate);
        let ch = if self.resample_first { self.in_channels } else { self.out_channels };
        Ok(match (&self.cfg, internal) {
            (EngineConfig::Fff(c), _) => Engine::Fff(Resampler::new(a, b, ch, *c)?),
            (EngineConfig::Swr(c), Internal::S16) => Engine::S16(SwrResampler::new(a, b, ch, c)?),
            (EngineConfig::Swr(c), Internal::F32) => Engine::F32(SwrResampler::new(a, b, ch, c)?),
            (EngineConfig::Swr(c), Internal::F64) => Engine::F64(SwrResampler::new(a, b, ch, c)?),
        })
    }

    /// The format the samples leave in, as far as it is known.
    fn target_fmt(&self, in_fmt: SampleFormat) -> SampleFormat {
        self.out_fmt.or(self.hint_fmt).unwrap_or(in_fmt)
    }

    /// swresample's matrix for frames of this layout with the names of their channels,
    /// or `None` when the channels pass as they are. It is normalised when the samples
    /// end up as integers, or are mixed as integers.
    fn matrix(&self, a: &AudioFrame, in_fmt: SampleFormat) -> Option<(Vec<Vec<f64>>, Vec<String>)> {
        let out = self.out_layout.as_ref()?;
        let names = crate::util::frame_channel_names(a.channels(), a.channel_mask);
        if &names == out {
            return None;
        }
        let d = crate::channels::MixLevels::default();
        let from_frame = |k: usize, default: f64| a.downmix.map_or(default, |l| l[k] as f64);
        // swresample keeps its mix levels in single precision
        let single = |v: f64| v as f32 as f64;
        let lv = crate::channels::MixLevels {
            center: single(self.levels[0].unwrap_or_else(|| from_frame(0, d.center))),
            surround: single(self.levels[1].unwrap_or_else(|| from_frame(1, d.surround))),
            lfe: single(self.levels[2].unwrap_or_else(|| from_frame(2, d.lfe))),
        };
        let mut m = crate::channels::default_matrix(&names, out, &lv, false);
        if !self.target_fmt(in_fmt).is_float() || self.internal == Some(Internal::S16) {
            crate::swrmix::normalize(&mut m);
        }
        Some((m, names))
    }

    /// Whether the channel map of a matrix that only copies can stand in for the
    /// mixer: when swresample works in the format of the samples and nothing else
    /// happens to them, which is 32-bit integers in and out at the same rate (16-bit
    /// integers are copied by the mixer; every other pair goes through a float format).
    fn maps(&self, in_fmt: SampleFormat) -> bool {
        in_fmt == SampleFormat::S32
            && self.target_fmt(in_fmt) == SampleFormat::S32
            && self.rate == self.in_rate
            && self.internal.is_none()
            && matches!(self.cfg, EngineConfig::Swr(_))
    }

    /// The mixer for frames of this layout working in `internal`, and the channel map
    /// to use in its place (see [`State::map`]).
    fn make_mixer(
        &self,
        a: &AudioFrame,
        internal: Internal,
        in_fmt: SampleFormat,
    ) -> (Option<SwrMixer>, Option<Vec<Option<usize>>>) {
        let (Some((m, names)), Some(out)) = (self.matrix(a, in_fmt), self.out_layout.as_ref()) else {
            return (None, None);
        };
        let map = if self.maps(in_fmt) { crate::swrmix::copy_only(&m) } else { None };
        (Some(SwrMixer::new(&m, &names, out, internal.mix_format())), map)
    }

    /// Set up the stages for the stream that starts with `a`.
    fn start(&mut self, a: &AudioFrame) -> Result<()> {
        let in_fmt = a.format();
        // a matrix that only copies channels does not count as mixing when the
        // working format is chosen (ffmpeg 9.1; before, 32-bit integers that were
        // only rearranged went through single precision and lost their low bits)
        let mixing = self.matrix(a, in_fmt).is_some_and(|(m, _)| crate::swrmix::copy_only(&m).is_none());
        let same_rate = self.rate == self.in_rate;
        let internal = match (&self.cfg, self.internal) {
            (EngineConfig::Fff(_), _) => Internal::F32,
            (_, Some(i)) => i,
            _ => Internal::pick(in_fmt, self.target_fmt(in_fmt), same_rate, mixing),
        };
        let rs = if same_rate { None } else { Some(self.make_engine(internal)?) };
        let (mixer, map) = self.make_mixer(a, internal, in_fmt);
        self.st = Some(State { internal, in_fmt, rs, mixer, map, key: (a.channel_mask, a.downmix) });
        Ok(())
    }

    /// Run one block through the engine. The input is converted to the working format
    /// with the arithmetic of swresample's input stage.
    fn resample(rs: &mut Engine, data: &AudioData, at: usize, n: usize) -> AudioData {
        Self::resample_blocks(rs, data, at, n, None).0
    }

    /// [`AResample::resample`], or with `blocks` the same for consecutive blocks of
    /// those lengths (`n` samples in all): their outputs in a row and the number of
    /// samples each gave.
    fn resample_blocks(
        rs: &mut Engine,
        data: &AudioData,
        at: usize,
        n: usize,
        blocks: Option<&[u32]>,
    ) -> (AudioData, Vec<u32>) {
        let chs = data.channels();
        let end = at + n;
        macro_rules! run {
            ($r:expr, $fill:expr) => {
                match blocks {
                    Some(b) => $r.process_blocks_with(b, $fill),
                    None => ($r.process_with(n, $fill), Vec::new()),
                }
            };
        }
        match rs {
            Engine::Fff(r) => {
                let out = match data {
                    AudioData::F32(p) if n == data.samples() => r.process(p),
                    other => r.process(&other.slice(at, n).to_f32()),
                };
                (AudioData::F32(out), Vec::new())
            }
            Engine::F32(r) => {
                let (o, l) = run!(r, |c, dst: &mut Vec<f32>| match data {
                    _ if c >= chs => {}
                    AudioData::U8(p) => {
                        dst.extend(p[c][at..end].iter().map(|&s| (s as i32 - 128) as f32 * (1.0 / 128.0)))
                    }
                    AudioData::S16(p) => dst.extend(p[c][at..end].iter().map(|&s| s as f32 * (1.0 / 32768.0))),
                    AudioData::S32(p) => dst.extend(p[c][at..end].iter().map(|&s| s as f32 * (1.0 / 2147483648.0))),
                    AudioData::F32(p) => dst.extend_from_slice(&p[c][at..end]),
                    AudioData::F64(p) => dst.extend(p[c][at..end].iter().map(|&s| s as f32)),
                });
                (AudioData::F32(o), l)
            }
            Engine::F64(r) => {
                let (o, l) = run!(r, |c, dst: &mut Vec<f64>| match data {
                    _ if c >= chs => {}
                    AudioData::U8(p) => {
                        dst.extend(p[c][at..end].iter().map(|&s| (s as i32 - 128) as f64 * (1.0 / 128.0)))
                    }
                    AudioData::S16(p) => dst.extend(p[c][at..end].iter().map(|&s| s as f64 * (1.0 / 32768.0))),
                    AudioData::S32(p) => dst.extend(p[c][at..end].iter().map(|&s| s as f64 * (1.0 / 2147483648.0))),
                    AudioData::F32(p) => dst.extend(p[c][at..end].iter().map(|&s| s as f64)),
                    AudioData::F64(p) => dst.extend_from_slice(&p[c][at..end]),
                });
                (AudioData::F64(o), l)
            }
            Engine::S16(r) => {
                let (o, l) = run!(r, |c, dst: &mut Vec<i16>| {
                    match data {
                        _ if c >= chs => {}
                        AudioData::U8(p) => dst.extend(p[c][at..end].iter().map(|&s| ((s as i16) - 128) << 8)),
                        AudioData::S16(p) => dst.extend_from_slice(&p[c][at..end]),
                        AudioData::S32(p) => dst.extend(p[c][at..end].iter().map(|&s| (s >> 16) as i16)),
                        AudioData::F32(p) => dst.extend(p[c][at..end].iter().map(|&s| f32_to_i16(s))),
                        AudioData::F64(p) => dst.extend(
                            p[c][at..end]
                                .iter()
                                .map(|&s| fffmpeg_core::sample::rint_clamped(s * 32768.0, -32768.0, 32767.0) as i16),
                        ),
                    }
                });
                (AudioData::S16(o), l)
            }
        }
    }

    /// One block (one frame of ffmpeg) through the stages, in swresample's order.
    fn convert_block(st: &mut State, resample_first: bool, data: &AudioData, at: usize, n: usize) -> AudioData {
        match (&mut st.rs, &st.mixer) {
            (Some(rs), None) => Self::resample(rs, data, at, n),
            (Some(rs), Some(m)) if resample_first => m.mix(&Self::resample(rs, data, at, n)),
            (Some(rs), Some(m)) => {
                let mixed = m.mix(&in_internal(data, at, n, st.internal));
                Self::resample(rs, &mixed, 0, n)
            }
            (None, Some(m)) => m.mix(&in_internal(data, at, n, st.internal)),
            (None, None) => data.slice(at, n),
        }
    }

    /// Compare the timestamp of a frame with the samples there have been, do what the
    /// options say about a difference, and convert the frame.
    fn push_timed(&mut self, mut a: AudioFrame, out: &mut FilterOutput) -> Result<()> {
        let rate = self.in_rate.max(1) as i64;
        let unit = |r: u32| fffmpeg_core::Rational::new(1, r.max(1) as i64);
        if let Some(at) = a.pts.map(|p| fffmpeg_core::rescale(p, a.time_base, unit(self.in_rate))) {
            let begins = self.origin.is_none();
            let origin = *self.origin.get_or_insert_with(|| match self.forced_first_pts {
                Some(p) => fffmpeg_core::rescale(p, unit(self.rate), unit(self.in_rate)),
                None => at,
            });
            let stretched = match self.st.as_ref().and_then(|s| s.rs.as_ref()) {
                Some(Engine::S16(r)) => r.compensated(),
                Some(Engine::F32(r)) => r.compensated(),
                Some(Engine::F64(r)) => r.compensated(),
                _ => 0.0,
            } * self.in_rate as f64
                / self.rate.max(1) as f64;
            let gap = at - origin - self.fed - stretched.round() as i64;
            let seconds = gap as f64 / rate as f64;
            let forced = begins && self.forced_first_pts.is_some();
            match self.sync {
                _ if gap == 0 => {}
                // Broken timestamps can say anything: this is a new start, not a pause.
                sync if (forced || sync.is_some()) && gap.abs() > 3600 * rate => self.origin = Some(origin + gap),
                sync if forced
                    || sync.is_some_and(|s| seconds.abs() > s.min_comp && seconds.abs() > s.min_hard_comp) =>
                {
                    self.fed += gap;
                    if gap > 0 {
                        let n = (gap as usize).saturating_sub(self.drop);
                        self.drop = self.drop.saturating_sub(gap as usize);
                        if n > 0 {
                            let mut quiet = AudioFrame::silence(a.format(), a.channels(), n, a.sample_rate);
                            quiet.channel_mask = a.channel_mask;
                            quiet.downmix = a.downmix;
                            quiet.int_gain = a.int_gain;
                            self.convert(quiet, out)?;
                        }
                    } else {
                        self.drop += (-gap) as usize;
                    }
                }
                Some(s) if seconds.abs() > s.min_comp => {
                    let most = if s.max_soft_comp < 0.0 { -s.max_soft_comp / rate as f64 } else { s.max_soft_comp };
                    let distance = (s.duration * self.rate as f64) as i64;
                    let extra = (seconds.clamp(-most, most) * distance as f64) as i64;
                    if extra != 0 {
                        let internal = self.st.as_ref().map_or(Internal::F32, |s| s.internal);
                        if self.st.as_ref().is_some_and(|s| s.rs.is_none()) {
                            let engine = self.make_engine(internal)?;
                            if let Some(st) = &mut self.st {
                                st.rs = Some(engine);
                            }
                        }
                        match self.st.as_mut().and_then(|s| s.rs.as_mut()) {
                            Some(Engine::S16(r)) => r.compensate(extra, distance),
                            Some(Engine::F32(r)) => r.compensate(extra, distance),
                            Some(Engine::F64(r)) => r.compensate(extra, distance),
                            _ => {}
                        }
                    }
                }
                // too small to do something about
                Some(_) => {}
                // the output has the gap too
                None => self.origin = Some(origin + gap),
            }
            if self.sync.is_none() && !begins && gap != 0 {
                let d = fffmpeg_core::rescale(gap, unit(self.in_rate), unit(self.rate));
                self.first_pts = self.first_pts.map(|p| p + d);
            }
        }
        self.fed += a.samples() as i64;
        if self.drop > 0 {
            let n = self.drop.min(a.samples());
            self.drop -= n;
            if n == a.samples() {
                return Ok(());
            }
            a = a.part(n, a.samples() - n);
        }
        self.convert(a, out)
    }

    /// Where the first output sample lies, in output samples; `pts` is that of the first frame.
    fn clock(&mut self, pts: Option<i64>, tb: fffmpeg_core::Rational) -> i64 {
        let unit = fffmpeg_core::Rational::new(1, self.rate.max(1) as i64);
        let start = self.forced_first_pts.unwrap_or_else(|| pts.map_or(0, |p| fffmpeg_core::rescale(p, tb, unit)));
        *self.first_pts.get_or_insert(start)
    }

    /// One frame through the stages.
    fn convert(&mut self, mut a: AudioFrame, out: &mut FilterOutput) -> Result<()> {
        // the layout or the mix levels changed: a new matrix (the resampler goes on)
        if self.st.as_ref().is_some_and(|st| st.key != (a.channel_mask, a.downmix)) {
            let (internal, in_fmt) = self.st.as_ref().map(|st| (st.internal, st.in_fmt)).expect("checked above");
            let (mixer, map) = self.make_mixer(&a, internal, in_fmt);
            let st = self.st.as_mut().expect("checked above");
            // the engine was built for one channel count: keep mixing when it needs it
            if mixer.is_some() || self.in_channels == self.out_channels {
                st.mixer = mixer;
                st.map = map;
            }
            st.key = (a.channel_mask, a.downmix);
        }
        self.int_gain = a.int_gain;
        let st = self.st.as_mut().expect("set above");
        (self.channel_mask, self.downmix) = if st.mixer.is_some() { (0, None) } else { (a.channel_mask, a.downmix) };
        if st.rs.is_none() && (st.mixer.is_none() || st.map.is_some()) {
            // Nothing to do to the samples: pass through (timestamps untouched unless
            // first_pts was forced), channels rearranged if that is all the matrix does.
            if let (Some(_), Some(map)) = (&st.mixer, &st.map) {
                a.data = crate::channels::pick_planes(&a.data, map);
                (a.channel_mask, a.downmix) = (0, None);
            }
            if self.sync.is_some() || self.forced_first_pts.is_some() {
                a.pts = Some(self.clock(a.pts, a.time_base) + self.sent);
                a.time_base = fffmpeg_core::Rational::new(1, self.rate as i64);
            }
            self.sent += a.samples() as i64;
            if let Some(f) = self.out_fmt {
                a.data = a.data.convert_swr_blocks(f, &a.blocks, a.planar_float);
            }
            out.push((0, Frame::Audio(a)));
            return Ok(());
        }
        let base = self.clock(a.pts, a.time_base);
        let st = self.st.as_mut().expect("set above");
        // With a resampler the output has its own clock; without one the frame keeps its timestamp.
        let (pts, tb) = match &st.rs {
            Some(_) => (Some(base + self.sent), None),
            None if self.sync.is_some() || self.forced_first_pts.is_some() => (Some(base + self.sent), None),
            None => (a.pts, Some(a.time_base)),
        };
        let n = a.samples();
        let swr = !matches!(st.rs, Some(Engine::Fff(_)));
        let first = self.resample_first;
        if !swr || a.blocks.len() < 2 || a.blocks.iter().map(|b| *b as usize).sum::<usize>() != n {
            let data = Self::convert_block(st, first, &a.data, 0, n);
            self.emit(data, Vec::new(), pts, tb, out);
            return Ok(());
        }
        // Several frames in one: each is one call for ffmpeg, with its own output block.
        // The resampler takes all of them in one go, and so does a mixer whose result
        // for a sample does not depend on where its block ends.
        if !st.mixer.as_ref().is_some_and(|m| !m.blocks_do_not_matter()) {
            let (data, lens) = match (&mut st.rs, &st.mixer) {
                (Some(rs), None) => Self::resample_blocks(rs, &a.data, 0, n, Some(&a.blocks)),
                (Some(rs), Some(m)) if first => {
                    let (data, lens) = Self::resample_blocks(rs, &a.data, 0, n, Some(&a.blocks));
                    (m.mix(&data), lens)
                }
                (Some(rs), Some(m)) => {
                    let mixed = m.mix(&in_internal(&a.data, 0, n, st.internal));
                    Self::resample_blocks(rs, &mixed, 0, n, Some(&a.blocks))
                }
                (None, Some(m)) => {
                    let lens = a.blocks.iter().copied().filter(|b| *b != 0).collect();
                    (m.mix(&in_internal(&a.data, 0, n, st.internal)), lens)
                }
                (None, None) => (a.data, a.blocks.iter().copied().filter(|b| *b != 0).collect()),
            };
            self.emit(data, lens, pts, tb, out);
            return Ok(());
        }
        let mut joined: Option<AudioData> = None;
        let mut lens = Vec::with_capacity(a.blocks.len());
        let mut at = 0;
        for len in a.blocks.iter().map(|b| *b as usize) {
            let piece = Self::convert_block(st, first, &a.data, at, len);
            at += len;
            if piece.samples() == 0 {
                continue;
            }
            lens.push(piece.samples() as u32);
            match &mut joined {
                Some(j) => j.append(&piece)?,
                None => joined = Some(piece),
            }
        }
        if let Some(data) = joined {
            self.emit(data, lens, pts, tb, out);
        }
        Ok(())
    }

    /// Send on `data`: consecutive output blocks of the lengths in `blocks` (one block
    /// when empty), with the timestamp `pts` in `tb`.
    fn emit(
        &mut self,
        data: AudioData,
        blocks: Vec<u32>,
        pts: Option<i64>,
        tb: Option<fffmpeg_core::Rational>,
        out: &mut FilterOutput,
    ) {
        if data.samples() == 0 || data.channels() == 0 {
            return;
        }
        self.sent += data.samples() as i64;
        let mut a = AudioFrame::new(data, self.rate);
        a.pts = pts;
        if let Some(tb) = tb {
            a.time_base = tb;
        }
        a.int_gain = self.int_gain;
        a.channel_mask = self.channel_mask;
        a.downmix = self.downmix;
        // the working format of swresample is planar
        a.planar_float = true;
        if let Some(f) = self.out_fmt.or(self.hint_fmt) {
            a.data = a.data.convert_swr_blocks(f, &blocks, true);
        }
        a.blocks = blocks;
        out.push((0, Frame::Audio(a)));
    }
}

impl Filter for AResample {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn set_output_sample_format(&mut self, fmt: SampleFormat) {
        self.hint_fmt = Some(fmt);
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "aresample")?;
        self.in_rate = i.sample_rate;
        self.rate = self.out_rate.unwrap_or(i.sample_rate);
        self.in_channels = i.channels as usize;
        self.out_channels = self.out_layout.as_ref().map_or(self.in_channels, |l| l.len());
        // swresample's rule, with its integer and single precision arithmetic: resample
        // first unless that means resampling more channels for a smaller rate change
        let ch = self.out_channels as i64 / (self.in_channels as i64).max(1) - 1;
        self.resample_first = matches!(self.cfg, EngineConfig::Swr(_))
            && self.rate != self.in_rate
            && (ch as f64) < (self.rate as f32 / self.in_rate as f32) as f64 - 1.0;
        self.st = None;
        // The working format follows the first frame; build the usual engine now so
        // that impossible conversions are reported before any data flows.
        if self.rate != self.in_rate {
            self.make_engine(self.internal.unwrap_or(Internal::F32))?;
        }
        Ok(vec![LinkInfo::audio(self.rate, self.out_channels as u16)])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = frame.into_audio()?;
        if self.st.is_none() {
            self.start(&a)?;
        }
        if self.sync.is_some_and(|s| s.max_soft_comp != 0.0) && a.blocks.len() > 1 {
            // the difference is looked at once per frame of ffmpeg
            let lens = a.blocks.clone();
            let mut at = 0;
            for len in lens.into_iter().map(|l| l as usize) {
                let part = a.part(at, len);
                at += len;
                self.push_timed(part, out)?;
            }
            return Ok(());
        }
        self.push_timed(a, out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let first = self.resample_first;
        let Some(st) = self.st.as_mut() else { return Ok(()) };
        if let Some(rs) = st.rs.as_mut() {
            let pts = Some(self.first_pts.unwrap_or(0) + self.sent);
            let mut data = match rs {
                Engine::S16(r) => AudioData::S16(r.flush()),
                Engine::F32(r) => AudioData::F32(r.flush()),
                Engine::F64(r) => AudioData::F64(r.flush()),
                Engine::Fff(r) => AudioData::F32(r.flush()),
            };
            if let (true, Some(m)) = (first, &st.mixer) {
                data = m.mix(&data);
            }
            self.emit(data, Vec::new(), pts, None, out);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// aformat
// ---------------------------------------------------------------------------------------

/// The constraints of an `aformat` filter. Sample formats cannot be enforced inside the
/// graph (links are always planar `f32`); the pipeline reads them from here to pick the
/// encoder input format.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AFormatSpec {
    pub sample_fmts: Vec<SampleFormat>,
    pub sample_rates: Vec<u32>,
    /// Channel layouts as lists of channel names.
    pub channel_layouts: Vec<Vec<String>>,
}

impl AFormatSpec {
    /// Parse the options of an `aformat` filter (already split by the registry).
    pub fn from_options(o: &Options) -> Result<AFormatSpec> {
        let o = O(o);
        let mut s = AFormatSpec::default();
        if let Some(v) = o.raw(&["sample_fmts", "f"]) {
            for f in split_list(v, ',') {
                s.sample_fmts.push(
                    SampleFormat::from_name(&f)
                        .ok_or_else(|| Error::arg(format!("aformat: unknown sample format '{f}'")))?,
                );
            }
        }
        if let Some(v) = o.raw(&["sample_rates", "r"]) {
            for r in split_list(v, ',') {
                let x = crate::util::parse_num(&r)?;
                if !(1.0..=3_072_000.0).contains(&x) {
                    return Err(Error::arg(format!("aformat: invalid sample rate '{r}'")));
                }
                s.sample_rates.push(x.round() as u32);
            }
        }
        if let Some(v) = o.raw(&["channel_layouts", "cl"]) {
            for l in split_list(v, ',') {
                s.channel_layouts.push(
                    layout_channels(&l).ok_or_else(|| Error::arg(format!("aformat: unknown channel layout '{l}'")))?,
                );
            }
        }
        Ok(s)
    }
    /// Parse a raw argument string such as `sample_fmts=s16:sample_rates=44100|48000`.
    pub fn parse(args: &str) -> Result<AFormatSpec> {
        AFormatSpec::from_options(&fffmpeg_core::registry::parse_filter_args(args, AFORMAT_POSITIONAL))
    }
    /// The rate to convert to for an input at `rate`: itself when allowed, else the
    /// nearest allowed rate that is not lower, else the highest allowed.
    pub fn pick_rate(&self, rate: u32) -> u32 {
        if self.sample_rates.is_empty() || self.sample_rates.contains(&rate) {
            return rate;
        }
        self.sample_rates
            .iter()
            .copied()
            .filter(|r| *r >= rate)
            .min()
            .unwrap_or_else(|| self.sample_rates.iter().copied().max().unwrap_or(rate))
    }
    /// The layout to convert to for an input with `channels` channels (`None` = keep).
    pub fn pick_layout(&self, channels: usize) -> Option<Vec<String>> {
        if self.channel_layouts.is_empty() {
            return None;
        }
        let d: Vec<String> = crate::util::default_layout(channels).iter().map(|s| s.to_string()).collect();
        if self.channel_layouts.iter().any(|l| *l == d) {
            return None;
        }
        // Same channel count first, then the closest count (preferring more channels).
        let best = self
            .channel_layouts
            .iter()
            .min_by_key(|l| {
                let n = l.len();
                if n == channels {
                    (0, 0)
                } else if n > channels {
                    (1, n - channels)
                } else {
                    (2, channels - n)
                }
            })
            .cloned();
        match best {
            Some(l) if l.len() == channels && d.is_empty() => None,
            other => other,
        }
    }
}

const AFORMAT_POSITIONAL: &[&str] = &["sample_fmts", "sample_rates", "channel_layouts"];

struct AFormat {
    spec: AFormatSpec,
    cfg: EngineConfig,
    inner: Option<AResample>,
    /// The sample format the consumer converts to, see [`AResample::hint_fmt`].
    hint: Option<SampleFormat>,
}

fn make_aformat(o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(AFormat { spec: AFormatSpec::from_options(o)?, cfg: config_from(&O(o))?, inner: None, hint: None }))
}

impl Filter for AFormat {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn set_output_sample_format(&mut self, fmt: SampleFormat) {
        self.hint = Some(fmt);
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "aformat")?;
        let rate = self.spec.pick_rate(i.sample_rate);
        let layout = self.spec.pick_layout(i.channels as usize);
        if rate == i.sample_rate && layout.is_none() {
            self.inner = None;
            return Ok(vec![i]);
        }
        let mut inner = AResample::new(Some(rate), layout, self.cfg);
        inner.hint_fmt = self.hint;
        let o = inner.configure(inputs)?;
        self.inner = Some(inner);
        Ok(o)
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        match self.inner.as_mut() {
            Some(i) => i.push(pad, frame, out),
            None => {
                out.push((0, frame));
                Ok(())
            }
        }
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        match self.inner.as_mut() {
            Some(i) => i.flush(out),
            None => Ok(()),
        }
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "aresample",
        "Resample audio data (as libswresample does; resampler=fff for the sharper 80-tap design).",
        "A->A",
        &["sample_rate"],
        make_aresample,
    ));
    reg.add_filter(desc(
        "aformat",
        "Convert the input audio to one of the specified formats.",
        "A->A",
        AFORMAT_POSITIONAL,
        make_aformat,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use std::f64::consts::PI;

    /// Residual of `y` against the ideal resampled tone (amplitude/phase known), in dB
    /// relative to the tone, ignoring `edge` samples at both ends.
    fn tone_error_db(y: &[f32], freq: f64, rate: f64, amp: f64, edge: usize) -> f64 {
        let (mut s, mut e) = (0.0, 0.0);
        for (i, v) in y.iter().enumerate().take(y.len() - edge).skip(edge) {
            let ideal = amp * (2.0 * PI * freq * i as f64 / rate).sin();
            s += ideal * ideal;
            e += (*v as f64 - ideal).powi(2);
        }
        10.0 * (e / s).log10()
    }

    /// The dot products (any length, including the scalar remainder) equal the portable
    /// definition on every tier.
    #[test]
    fn dot_products_match_portable() {
        for n in [0usize, 1, 15, 16, 17, 31, 32, 33, 80, 95, 96, 250] {
            let (x, c, d) = (noise(n as u64 + 1, n, 1.0), noise(n as u64 + 99, n, 0.7), noise(n as u64 + 7, n, 0.01));
            let want = dot_portable(&x, &c);
            assert_eq!(dot(&x, &c).to_bits(), want.to_bits(), "n {n}");
            for mu in [0.0f32, 0.3, 0.999] {
                let wi = dot_interp_portable(&x, &c, &d, mu);
                assert_eq!(dot_interp_k::<KERNEL_BASE>(&x, &c, &d, mu).to_bits(), wi.to_bits(), "n {n} mu {mu}");
                #[cfg(target_arch = "x86_64")]
                if fffmpeg_core::cpu::detected() >= fffmpeg_core::cpu::Tier::Avx2 {
                    // SAFETY: the CPU supports AVX2.
                    let (a, b) = unsafe { (x86::dot_avx2(&x, &c), x86::dot_interp_avx2(&x, &c, &d, mu)) };
                    assert_eq!(a.to_bits(), want.to_bits(), "n {n} avx2");
                    assert_eq!(b.to_bits(), wi.to_bits(), "n {n} mu {mu} avx2");
                }
            }
        }
    }

    /// Every SIMD tier of the filter loop yields the bits of the portable build, for the
    /// exact and the interpolated filter bank.
    #[test]
    fn tiers_are_bit_identical() {
        use fffmpeg_core::cpu::{available, Tier};
        for (in_rate, out_rate) in [(44100u64, 48000u64), (48000, 44100), (8000, 48000), (48000, 16000), (44100, 44117)]
        {
            let g = gcd(in_rate as i64, out_rate as i64) as u64;
            let (l, m) = (out_rate / g, in_rate / g);
            let bank = Bank::build(l, m, &ResampleConfig::default());
            assert_eq!(bank.interpolated, in_rate == 44100 && out_rate == 44117);
            let half = bank.taps / 2;
            let n_out = 3000usize;
            let need = (n_out as u64 * m / l) as usize + bank.taps + 16;
            let buf = noise(7, need, 0.9);
            for (i0, p0) in [(0i64, 0u64), (5, l / 3)] {
                let row0 = if bank.interpolated { 0 } else { (p0 as usize * 7) % bank.phases };
                let mut want = vec![0f32; n_out];
                bank.run_tier(Tier::Scalar, &buf, 1 - half as i64, i0, p0, row0, l, m, half, &mut want);
                assert!(want.iter().any(|v| *v != 0.0));
                for tier in available() {
                    let mut got = vec![0f32; n_out];
                    bank.run_tier(tier, &buf, 1 - half as i64, i0, p0, row0, l, m, half, &mut got);
                    let same = got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(same, "{in_rate}->{out_rate} {tier:?}");
                }
                let mut got = vec![0f32; n_out];
                bank.run(&buf, 1 - half as i64, i0, p0, row0, l, m, half, &mut got);
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{in_rate}->{out_rate}");
            }
        }
    }

    #[test]
    fn identity_is_bit_exact() {
        let x = vec![noise(1, 10000, 0.9), noise(2, 10000, 0.9)];
        let r = run_chunk_invariant("aresample", "44100", 44100, &x);
        assert_eq!(r.planes, x);
        let r = run_chunk_invariant("aresample", "", 44100, &x);
        assert_eq!(r.planes, x);
        assert_eq!(r.rate, 44100);
    }

    #[test]
    fn output_length_pts_and_chunk_invariance() {
        for (a, b) in [
            (44100u32, 48000u32),
            (48000, 44100),
            (8000, 48000),
            (96000, 44100),
            (48000, 16000),
            (44100, 44056),
            (22050, 32000),
        ] {
            let n = 30011;
            let x = vec![program(1, a, n), noise(5, n, 0.5)];
            let r = run_chunk_invariant("aresample", &b.to_string(), a, &x);
            // swresample's count: within one sample of the exact ratio
            let ideal = n as f64 * b as f64 / a as f64;
            assert!((r.samples() as f64 - ideal).abs() <= 1.0, "{a}->{b}: {} of {ideal}", r.samples());
            let direct = crate::swr::swr_resample_all(&x, a, b, &SwrConfig::default()).unwrap();
            assert_eq!(r.planes, direct, "{a}->{b}");
            // the 80-tap resampler rounds the count up
            let r = run_chunk_invariant("aresample", &format!("{b}:resampler=fff"), a, &x);
            assert_eq!(r.samples(), (n as u64 * b as u64).div_ceil(a as u64) as usize, "{a}->{b} fff");
            assert_eq!(r.rate, b);
            assert_eq!(r.frames[0].0, Some(0));
            assert_eq!(r.frames[0].1, fffmpeg_core::Rational::new(1, b as i64));
            assert_eq!(r.link.as_ref().unwrap().sample_rate, b);
        }
        // start pts is carried over (rescaled to the new rate)
        let x = vec![noise(1, 5000, 0.5)];
        let r = run_graph("aresample", "48000", &[In { rate: 24000, planes: &x, start: 12000 }], Chunk::Random(3))
            .unwrap()
            .remove(0);
        assert_eq!(r.frames[0].0, Some(24000));
        r.assert_contiguous();
    }

    #[test]
    fn tone_quality_exact_and_interpolated() {
        // (in, out, freq): error of a resampled full-band tone vs the ideal tone
        for (a, b, f, limit) in [
            (44100u32, 48000u32, 997.0, -120.0),
            (44100, 48000, 15000.0, -110.0),
            (48000, 44100, 997.0, -120.0),
            (48000, 44100, 17000.0, -110.0),
            (48000, 96000, 10000.0, -105.0),
            (96000, 48000, 5000.0, -105.0),
            (8000, 48000, 1000.0, -105.0),
            (48000, 16000, 3000.0, -105.0),
            (44100, 44056, 5000.0, -100.0),  // interpolated bank
            (48000, 47999, 12000.0, -100.0), // interpolated bank
        ] {
            let x = vec![sine(f, a, a as usize, 0.5)];
            let y = resample_all(&x, a, b, ResampleConfig::default()).unwrap();
            let err = tone_error_db(&y[0], f, b as f64, 0.5, 2000);
            eprintln!("{a}->{b} tone {f} Hz: error {err:.1} dB");
            assert!(err < limit, "{a}->{b} at {f} Hz: {err:.1} dB");
        }
        assert!(Resampler::new(44100, 48000, 1, ResampleConfig::default()).unwrap().is_exact());
        assert!(!Resampler::new(44100, 44056, 1, ResampleConfig::default()).unwrap().is_exact());
    }

    /// Gain (dB) of a tone at `f` through the resampler, measured at `f_out`.
    fn gain_db(a: u32, b: u32, f: f64, f_out: f64, cfg: ResampleConfig) -> f64 {
        let x = vec![sine(f, a, a as usize / 2, 0.5)];
        let y = resample_all(&x, a, b, cfg).unwrap();
        let y = &y[0][4000..y[0].len() - 4000];
        // 4-term Blackman-Harris weighted single-bin DFT in f64: > 130 dB dynamic range
        let n = y.len();
        let (mut re, mut im, mut ws) = (0.0, 0.0, 0.0);
        for (i, v) in y.iter().enumerate() {
            let t = i as f64 / (n - 1) as f64;
            let w = 0.35875 - 0.48829 * (2.0 * PI * t).cos() + 0.14128 * (4.0 * PI * t).cos()
                - 0.01168 * (6.0 * PI * t).cos();
            let ph = 2.0 * PI * f_out * i as f64 / b as f64;
            re += w * *v as f64 * ph.cos();
            im += w * *v as f64 * ph.sin();
            ws += w;
        }
        20.0 * (2.0 * (re * re + im * im).sqrt() / ws / 0.5).log10()
    }

    #[test]
    fn passband_ripple_and_alias_rejection() {
        let cfg = ResampleConfig::default();
        // 48k -> 44.1k: pass-band flat to 20 kHz
        let mut worst: f64 = 0.0;
        for f in [20.0, 100.0, 1000.0, 5000.0, 10000.0, 15000.0, 18000.0, 19500.0, 20000.0] {
            let g = gain_db(48000, 44100, f, f, cfg);
            worst = worst.max(g.abs());
        }
        eprintln!("48k->44.1k pass-band ripple (20 Hz..20 kHz): +-{worst:.5} dB");
        assert!(worst < 0.002, "pass-band ripple {worst} dB");
        let g = gain_db(48000, 44100, 22050.0 * 0.999, 22050.0 * 0.999, cfg);
        eprintln!("48k->44.1k gain just below Nyquist: {g:.2} dB");
        // 44.1k -> 48k (upsampling): pass-band flat to 20 kHz as well
        let g = gain_db(44100, 48000, 20000.0, 20000.0, cfg);
        eprintln!("44.1k->48k gain at 20 kHz: {g:.5} dB");
        assert!(g.abs() < 0.002);
        // 96k -> 44.1k: input above 1.09 x Nyquist (24.03 kHz) aliases to 44100 - f, > 100 dB down
        for f in [24100.0, 25000.0, 30000.0, 40000.0, 43000.0] {
            let g = gain_db(96000, 44100, f, 44100.0 - f, cfg);
            eprintln!("96k->44.1k alias of {f} Hz: {g:.1} dB");
            assert!(g < -100.0, "alias of {f}: {g} dB");
        }
        // 96k -> 48k
        for f in [26200.0, 30000.0, 40000.0, 47000.0] {
            let g = gain_db(96000, 48000, f, 48000.0 - f, cfg);
            eprintln!("96k->48k alias of {f} Hz: {g:.1} dB");
            assert!(g < -100.0, "alias of {f}: {g} dB");
        }
        // 44.1k -> 96k: the image of a 15 kHz tone (at 44100 - 15000) is > 100 dB down
        let g = gain_db(44100, 96000, 15000.0, 29100.0, cfg);
        eprintln!("44.1k->96k image of 15 kHz: {g:.1} dB");
        assert!(g < -100.0);
    }

    /// A band-limited multi-tone test signal (30 partials below `fmax`).
    fn multitone(rate: u32, n: usize, fmax: f64) -> Vec<f32> {
        let mut rng = crate::util::Rng::new(42);
        let parts: Vec<(f64, f64, f64)> = (0..30)
            .map(|_| (40.0 + rng.unit() * (fmax - 40.0), rng.unit() * std::f64::consts::TAU, 0.01 + 0.02 * rng.unit()))
            .collect();
        (0..n)
            .map(|i| {
                let t = i as f64 / rate as f64;
                parts.iter().map(|(f, p, a)| a * (2.0 * PI * f * t + p).sin()).sum::<f64>() as f32
            })
            .collect()
    }

    #[test]
    fn round_trip_snr() {
        // band-limited material survives 44.1k -> 48k -> 44.1k essentially untouched
        let n = 44100;
        for (a, b) in [(44100u32, 48000u32), (48000, 44100), (44100, 96000), (32000, 44100)] {
            let fmax = 0.4 * a.min(b) as f64;
            let x = vec![multitone(a, n, fmax)];
            let there = resample_all(&x, a, b, ResampleConfig::default()).unwrap();
            let back = resample_all(&there, b, a, ResampleConfig::default()).unwrap();
            assert!(back[0].len() >= n && back[0].len() <= n + 1);
            let snr = snr_db(&x[0][1000..n - 1000], &back[0][1000..n - 1000]);
            eprintln!("round trip {a} -> {b} -> {a}: SNR {snr:.1} dB");
            assert!(snr > 105.0, "round trip {a}->{b}: SNR {snr}");
        }
    }

    /// The default is libswresample's resampler: the samples of ffmpeg's `aresample`,
    /// bit for bit where that has been verified (see [`swr_bit_exact`]) and to within
    /// rounding noise anywhere else.
    #[test]
    fn default_is_swresample() {
        let exact = swr_bit_exact();
        for (a, b, args) in [
            (44100u32, 48000u32, ""),
            (48000, 44100, ""),
            (48000, 16000, ""),
            (44100, 16000, ""),
            (48000, 8000, ""),
            (22050, 44100, ""),
            (96000, 48000, ""),
            (44100, 192000, ""),
            (192000, 44100, ""),
            (48000, 47999, ""),
            (44100, 37123, ""),
            (44100, 48000, ":filter_size=16"),
            (44100, 48000, ":filter_size=64:phase_shift=8"),
            (48000, 44100, ":linear_interp=0"),
            (48000, 44100, ":exact_rational=0"),
            (48000, 32000, ":cutoff=0.8"),
            (44100, 48000, ":kaiser_beta=12"),
            (44100, 48000, ":precision=28"),
        ] {
            let n = a as usize / 3 + 17;
            let x = vec![program(3, a, n), noise(9, n, 0.9)];
            let af = format!("aresample={b}{args}");
            let Some(theirs) = ffmpeg_filter(&af, &[(a, &x)], 2, &[]) else {
                eprintln!("ffmpeg not found: skipped");
                return;
            };
            let ours = run("aresample", &format!("{b}{args}"), a, &x, Chunk::Fixed(4096));
            assert_eq!(ours.samples(), theirs.planes[0].len(), "{af} from {a}: sample count");
            for (c, (o, t)) in ours.planes.iter().zip(&theirs.planes).enumerate() {
                let same = o.iter().zip(t).all(|(x, y)| x.to_bits() == y.to_bits());
                let p = psnr_db(o, t);
                report(&format!("{af} from {a} Hz, channel {c}"), same, p);
                if exact {
                    assert!(same, "{af} from {a}, channel {c}: not the bits of ffmpeg ({p:.1} dB)");
                } else {
                    assert!(p >= 120.0, "{af} from {a}, channel {c}: PSNR {p:.1} dB");
                }
            }
        }
        if !exact {
            eprintln!("compared with a 120 dB bound: bit-exactness is only verified with ffmpeg 8 on AArch64 macOS");
        }
    }

    #[test]
    fn soxr_is_refused_and_fff_is_kept() {
        let e = registry().make_filter("aresample", "48000:resampler=soxr").err().expect("soxr must be refused");
        assert!(e.to_string().contains("soxr"), "{e}");
        assert!(registry().make_filter("aresample", "48000:resampler=swr").is_ok());
        assert!(registry().make_filter("aresample", "48000:resampler=bogus").is_err());
        // resampler=fff: the 80-tap design, closer to the ideal than swresample's default
        let (a, b, f) = (44100u32, 48000u32, 16000.0);
        let x = vec![sine(f, a, a as usize, 0.5)];
        let fff = run("aresample", "48000:resampler=fff", a, &x, Chunk::Random(2));
        let swr = run("aresample", "48000", a, &x, Chunk::Random(2));
        assert_eq!(fff.samples(), 48000);
        let e_fff = tone_error_db(&fff.planes[0], f, b as f64, 0.5, 2000);
        let e_swr = tone_error_db(&swr.planes[0][..47000], f, b as f64, 0.5, 2000);
        eprintln!("16 kHz tone 44.1k->48k: fff {e_fff:.1} dB, swr {e_swr:.1} dB");
        assert!(e_fff < e_swr - 20.0, "fff {e_fff} vs swr {e_swr}");
        assert!(e_swr < -60.0, "swr {e_swr}");
    }

    /// `ac=N` converts the channel count in the same filter, in swresample's order.
    #[test]
    fn rate_and_channels_together() {
        let x = vec![noise(1, 9000, 0.4), noise(2, 9000, 0.4)];
        let r = run_chunk_invariant("aresample", "16000:ac=1", 48000, &x);
        assert_eq!((r.rate, r.planes.len(), r.samples()), (16000, 1, 3000));
        let mono = vec![noise(1, 9000, 0.4)];
        let r = run_chunk_invariant("aresample", "48000:ac=2", 44100, &mono);
        assert_eq!((r.rate, r.planes.len()), (48000, 2));
        assert_eq!(r.planes[0], r.planes[1]);
        // swresample's mono to stereo: the centre at -3 dB in both
        let plain = run("aresample", "48000", 44100, &mono, Chunk::Whole);
        let worst = max_abs_diff(&r.planes[0], &plain.planes[0].iter().map(|v| v * 0.707_106_77).collect::<Vec<_>>());
        assert!(worst < 1e-6, "{worst}");
    }

    #[test]
    fn options_and_channel_conversion() {
        let x = vec![noise(1, 8000, 0.4), noise(2, 8000, 0.4)];
        let r =
            run("aresample", "osr=22050:filter_size=32:phase_shift=8:cutoff=0.9:async=1", 44100, &x, Chunk::Random(1));
        assert_eq!(r.samples(), 4000);
        // float in, float out: swresample's matrix as it is (-3 dB each), not normalised
        let r = run("aresample", "44100:ochl=mono", 44100, &x, Chunk::Random(1));
        assert_eq!(r.planes.len(), 1);
        assert!((r.planes[0][100] - (x[0][100] + x[1][100]) * std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        // towards an integer format it is normalised: half of each
        let r = run("aresample", "44100:ochl=mono:osf=s16", 44100, &x, Chunk::Random(1));
        assert!((r.planes[0][100] - (x[0][100] + x[1][100]) * 0.5).abs() < 2.0 / 32768.0);
        assert!(registry().make_filter("aresample", "-5").is_err());
        let r = run("aresample", "48000:first_pts=1000", 44100, &x, Chunk::Random(1));
        assert_eq!(r.frames[0].0, Some(1000));
    }

    #[test]
    fn aformat_behaviour() {
        let x = vec![noise(1, 8820, 0.4), noise(2, 8820, 0.4)];
        // already acceptable: untouched
        let r = run_chunk_invariant(
            "aformat",
            "sample_fmts=fltp:sample_rates=44100|48000:channel_layouts=stereo|mono",
            44100,
            &x,
        );
        assert_eq!(r.planes, x);
        // rate conversion
        let r = run_chunk_invariant("aformat", "sample_rates=48000", 44100, &x);
        assert_eq!((r.rate, r.samples(), r.planes.len()), (48000, 9600, 2));
        // channel conversion
        let r = run("aformat", "channel_layouts=mono", 44100, &x, Chunk::Random(2));
        assert_eq!(r.planes.len(), 1);
        // positional + both
        let r = run("aformat", "s16:22050:mono", 44100, &x, Chunk::Random(2));
        assert_eq!((r.rate, r.samples(), r.planes.len()), (22050, 4410, 1));
        let s = AFormatSpec::parse("sample_fmts=s16|flt:r=8000|16000:cl=5.1").unwrap();
        assert_eq!(s.sample_fmts, vec![SampleFormat::S16, SampleFormat::F32]);
        assert_eq!(s.pick_rate(11025), 16000);
        assert_eq!(s.pick_rate(96000), 16000);
        assert_eq!(s.pick_layout(2).unwrap().len(), 6);
        assert!(AFormatSpec::parse("sample_fmts=bogus").is_err());
    }

    #[test]
    #[ignore = "benchmark: cargo test -p fffmpeg-afilters --release -- --ignored bench_resample --nocapture"]
    fn bench_resample() {
        let secs = 120usize;
        for (a, b) in [(44100u32, 48000u32), (48000, 44100), (96000, 48000), (44100, 96000), (44100, 44056)] {
            let n = a as usize * secs;
            let x = vec![noise(1, n, 0.5), noise(2, n, 0.5)];
            let blocks: Vec<Vec<Vec<f32>>> =
                (0..n).step_by(4096).map(|s| x.iter().map(|c| c[s..(s + 4096).min(n)].to_vec()).collect()).collect();
            let mut best = f64::MAX;
            let mut taps = 0;
            for _ in 0..7 {
                let t = std::time::Instant::now();
                let mut rs = Resampler::new(a, b, 2, ResampleConfig::default()).unwrap();
                let mut total = 0usize;
                for block in &blocks {
                    total += rs.process(block)[0].len();
                }
                total += rs.flush()[0].len();
                assert!(total > 0);
                taps = rs.taps();
                best = best.min(t.elapsed().as_secs_f64());
            }
            eprintln!(
                "{a}->{b} stereo, {secs}s of audio: {best:.4}s  ({:.0}x realtime, {taps} taps)",
                secs as f64 / best
            );
        }
    }
}
