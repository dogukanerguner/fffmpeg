//! The default sample-rate converter: a polyphase FIR resampler that reproduces the
//! output of libswresample's built-in engine (what `ffmpeg -ar` / `aresample` run),
//! written from its documented behaviour and from experiments against ffmpeg 8.1.
//!
//! # What is reproduced
//!
//! * **Filter design.** `filter_size` taps (32) at unity ratio, stretched by
//!   `1 / factor` when downsampling (`factor = min(out_rate · cutoff / in_rate, 1)`,
//!   `cutoff` 0.97), rounded up to an even count; a Kaiser window (β = 9) on a sinc;
//!   every phase scaled by the sum of phase 0. The coefficients are computed in `f64`
//!   with the same operations in the same order and then stored per internal sample
//!   format: 15-bit fixed point (`i16`), `f32` or `f64`.
//! * **Phases.** `2^phase_shift` (1024) phases, or with `exact_rational` (the default)
//!   `out_rate / gcd` phases when that is not more: then every output instant has its
//!   own filter. Otherwise the two neighbouring phases are blended (`linear_interp`,
//!   the default) or the lower one is used.
//! * **Position arithmetic.** Integer phase index plus a remainder in units of
//!   `1 / src_incr`, stepped exactly like swresample's `dst_incr` / `frac`.
//! * **Edges.** The first `filter_length` input samples are mirrored around the first
//!   sample to form the history before the stream; nothing is produced until
//!   `filter_length + 1` samples have arrived (a shorter stream produces nothing at
//!   all, as with ffmpeg). At the end half of the remaining samples are mirrored
//!   behind the last one. Output sample `n` is centred on input position
//!   `n · in_rate / out_rate`; the stream needs no delay compensation.
//! * **Summation order.** Integer arithmetic is exact. Floating-point sums are not
//!   associative, so the dot products add in the order of swresample's kernel for the
//!   CPU at hand ([`SumOrder`]): its NEON / C code on AArch64, its SSE / AVX / FMA3
//!   code on x86-64. Where ffmpeg runs C code, the compiler that built it matters as
//!   well: clang contracts `a*b + c` into a fused multiply-add where the CPU has one
//!   (Apple silicon), GCC in ISO C mode does not (the ffmpeg of Linux distributions).
//!   That reaches the filter itself: one term of the Kaiser window is fused or not.
//!
//! Every block of output corresponds to one `swr_convert` call of ffmpeg's `aresample`
//! when the input arrives in the same frames, which matters for the conversion to
//! 16-bit integers afterwards (see `fffmpeg_core::sample::AudioData::convert_swr`).
use fffmpeg_core::{Error, Result};
use rayon::prelude::*;

/// Window of the prototype filter (`filter_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterType {
    Cubic,
    BlackmanNuttall,
    Kaiser,
}

/// The resampling options of swresample, with its defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwrConfig {
    /// Taps per phase at unity ratio.
    pub filter_size: u32,
    /// log2 of the phase count.
    pub phase_shift: u32,
    /// Blend neighbouring phases when the ratio does not fit the phase count.
    pub linear_interp: bool,
    /// Use exactly `out_rate / gcd(in_rate, out_rate)` phases when that is not more
    /// than `2^phase_shift`.
    pub exact_rational: bool,
    /// −6 dB point as a fraction of the lower Nyquist frequency; `0` = 0.97.
    pub cutoff: f64,
    pub filter_type: FilterType,
    pub kaiser_beta: f64,
}

impl Default for SwrConfig {
    fn default() -> Self {
        SwrConfig {
            filter_size: 32,
            phase_shift: 10,
            linear_interp: true,
            exact_rational: true,
            cutoff: 0.0,
            filter_type: FilterType::Kaiser,
            kaiser_beta: 9.0,
        }
    }
}

/// The order in which a floating-point dot product is summed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumOrder {
    /// swresample on AArch64. `f32`, one filter per output: four lanes of fused
    /// multiply-adds over the taps up to a multiple of eight (of four below eight),
    /// reduced as `(a0 + a1) + (a2 + a3)`, the remaining taps fused one by one. All
    /// other cases (C code built with contraction): fused multiply-adds, two alternating
    /// accumulators for `f64` with one filter, one accumulator per filter when blending.
    Neon,
    /// [`SumOrder::Neon`] for an ffmpeg whose C code is compiled without contraction
    /// (GCC, as on Linux): the NEON kernel is the same; the taps after it, `f64`, and
    /// blending multiply and add separately, and so does the window of the filter.
    NeonUnfused,
    /// swresample's x86 kernels: `wide` selects the 256-bit ones (8 `f32` / 4 `f64`
    /// lanes, folded in halves first) over the 128-bit ones (4 / 2 lanes), `fused` the
    /// FMA3 ones. Lanes are reduced as `(a0 + a2) + (a1 + a3)`. Blending happens per
    /// lane, before the reduction.
    X86 { wide: bool, fused: bool },
}

impl SumOrder {
    /// The order ffmpeg's swresample uses on this CPU: NEON on AArch64, with the C
    /// code around it contracted on Apple platforms (clang) and not elsewhere (GCC; and
    /// on any other non-x86 target, where it is as good a definition as any); on x86-64 FMA3
    /// when the CPU has AVX2 and FMA, AVX when it has AVX, otherwise SSE. `FFFMPEG_SIMD`
    /// lowers it like every other kernel choice.
    pub fn host() -> SumOrder {
        #[cfg(target_arch = "x86_64")]
        {
            use fffmpeg_core::cpu::{detected, tier, Tier};
            if tier() >= Tier::Avx2 {
                return SumOrder::X86 { wide: true, fused: true };
            }
            let avx = tier() == detected() && std::arch::is_x86_feature_detected!("avx");
            SumOrder::X86 { wide: avx, fused: false }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) {
                SumOrder::Neon
            } else {
                SumOrder::NeonUnfused
            }
        }
    }

    /// Whether the C code of that ffmpeg is compiled with contraction (which decides
    /// one term of the filter's window).
    fn contracted(self) -> bool {
        self == SumOrder::Neon
    }
}

// ---------------------------------------------------------------------------------------
// numeric helpers
// ---------------------------------------------------------------------------------------

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

/// Reduce `num / den` to lowest terms; when a term exceeds `max`, the best
/// approximation with both terms within `max` (continued fractions, with the last
/// semi-convergent when it is closer). The flag says whether the result is exact.
fn reduce(num: i64, den: i64, max: i64) -> (i64, i64, bool) {
    let g = gcd(num, den);
    let (mut num, mut den) = if g != 0 { (num / g, den / g) } else { (num, den) };
    let (mut prev, mut cur) = ((0i64, 1i64), (1i64, 0i64));
    if num <= max && den <= max {
        return (num, den, true);
    }
    while den != 0 {
        let x = num / den;
        let rest = num - den * x;
        let next = (x * cur.0 + prev.0, x * cur.1 + prev.1);
        if next.0 > max || next.1 > max {
            let mut x = x;
            if cur.0 != 0 {
                x = (max - prev.0) / cur.0;
            }
            if cur.1 != 0 {
                x = x.min((max - prev.1) / cur.1);
            }
            if den as i128 * (2 * x as i128 * cur.1 as i128 + prev.1 as i128) > num as i128 * cur.1 as i128 {
                cur = (x * cur.0 + prev.0, x * cur.1 + prev.1);
            }
            return (cur.0, cur.1, false);
        }
        prev = cur;
        cur = next;
        num = den;
        den = rest;
    }
    (cur.0, cur.1, true)
}

/// Horner evaluation, highest coefficient last, multiply and add as separate
/// (unfused) operations.
fn horner(c: &[f64], x: f64) -> f64 {
    let mut s = c[c.len() - 1];
    for v in c[..c.len() - 1].iter().rev() {
        s *= x;
        s += *v;
    }
    s
}

/// Modified Bessel function of the first kind, order zero: the minimax rational
/// approximations of Blair and Edwards (Chalk River Report AECL-4928, 1974), the
/// ones Boost.Math's `bessel_i0` used and ffmpeg's `av_bessel_i0` evaluates. The same
/// coefficients and evaluation order are needed to arrive at the same filter.
pub(crate) fn bessel_i0(x: f64) -> f64 {
    #[allow(clippy::excessive_precision)]
    const P1: [f64; 15] = [
        -2.2335582639474375249e+15,
        -5.5050369673018427753e+14,
        -3.2940087627407749166e+13,
        -8.4925101247114157499e+11,
        -1.1912746104985237192e+10,
        -1.0313066708737980747e+08,
        -5.9545626019847898221e+05,
        -2.4125195876041896775e+03,
        -7.0935347449210549190e+00,
        -1.5453977791786851041e-02,
        -2.5172644670688975051e-05,
        -3.0517226450451067446e-08,
        -2.6843448573468483278e-11,
        -1.5982226675653184646e-14,
        -5.2487866627945699800e-18,
    ];
    #[allow(clippy::excessive_precision)]
    const Q1: [f64; 6] = [
        -2.2335582639474375245e+15,
        7.8858692566751002988e+12,
        -1.2207067397808979846e+10,
        1.0377081058062166144e+07,
        -4.8527560179962773045e+03,
        1.0,
    ];
    #[allow(clippy::excessive_precision)]
    const P2: [f64; 7] = [
        -2.2210262233306573296e-04,
        1.3067392038106924055e-02,
        -4.4700805721174453923e-01,
        5.5674518371240761397e+00,
        -2.3517945679239481621e+01,
        3.1611322818701131207e+01,
        -9.6090021968656180000e+00,
    ];
    #[allow(clippy::excessive_precision)]
    const Q2: [f64; 8] = [
        -5.5194330231005480228e-04,
        3.2547697594819615062e-02,
        -1.1151759188741312645e+00,
        1.3982595353892851542e+01,
        -6.0228002066743340583e+01,
        8.5539563258012929600e+01,
        -3.1446690275135491500e+01,
        1.0,
    ];
    if x == 0.0 {
        return 1.0;
    }
    let x = x.abs();
    if x <= 15.0 {
        let y = x * x;
        horner(&P1, y) / horner(&Q1, y)
    } else {
        let y = 1.0 / x - 1.0 / 15.0;
        let r = horner(&P2, y) / horner(&Q2, y);
        x.exp() / x.sqrt() * r
    }
}

/// The prototype filter: one row of `taps` values per computed phase (all of them for
/// an odd phase count, the first half plus one otherwise: the rest are mirror images)
/// and the normalisation (the sum of phase 0).
fn prototype(
    taps: usize,
    phases: usize,
    factor: f64,
    kind: FilterType,
    beta: f64,
    contracted: bool,
) -> (Vec<Vec<f64>>, f64) {
    use std::f64::consts::PI;
    let factor = factor.min(1.0);
    let rows = if phases % 2 == 1 { phases } else { phases / 2 + 1 };
    let center = (taps as i64 - 1) / 2;
    let mut tab = vec![vec![0.0f64; taps]; rows];
    let mut norm = 0.0f64;
    for (ph, row) in tab.iter_mut().enumerate() {
        // sin(x) of the sinc alternates in sign from tap to tap when the taps are one
        // period apart; it is computed once per phase then
        let mut s = if factor == 1.0 {
            (PI * ph as f64 / phases as f64).sin() * if center & 1 == 1 { 1.0 } else { -1.0 }
        } else {
            0.0
        };
        for (i, t) in row.iter_mut().enumerate() {
            let pos = (i as i64 - center) as f64 - ph as f64 / phases as f64;
            let x = PI * pos * factor;
            let mut y = if x == 0.0 {
                1.0
            } else if factor == 1.0 {
                s / x
            } else {
                x.sin() / x
            };
            match kind {
                FilterType::Cubic => {
                    let d = -0.5f64;
                    let x = (pos * factor).abs();
                    y = if x < 1.0 {
                        1.0 - 3.0 * x * x + 2.0 * x * x * x + d * (-x * x + x * x * x)
                    } else {
                        d * (-4.0 + 8.0 * x - 5.0 * x * x + x * x * x)
                    };
                }
                FilterType::BlackmanNuttall => {
                    let w = 2.0 * x / (factor * taps as f64);
                    let t = -w.cos();
                    y *= 0.3635819 - 0.4891775 * t + 0.1365995 * (2.0 * t * t - 1.0)
                        - 0.0106411 * (4.0 * t * t * t - 3.0 * t);
                }
                FilterType::Kaiser => {
                    let w = 2.0 * x / (factor * taps as f64 * PI);
                    // 1 - w²: one fused operation where ffmpeg's compiler contracts
                    let u = if contracted { (-w).mul_add(w, 1.0) } else { 1.0 - w * w };
                    y *= bessel_i0(beta * u.max(0.0).sqrt());
                }
            }
            *t = y;
            s = -s;
            if ph == 0 {
                norm += y;
            }
        }
    }
    (tab, norm)
}

// ---------------------------------------------------------------------------------------
// sample types
// ---------------------------------------------------------------------------------------

/// Coefficients at an address that is a multiple of 64 bytes. A row is a multiple of
/// eight coefficients long, so every vector a kernel loads from one lies in one cache
/// line (a load across two is worth two).
struct Bank<C> {
    data: Vec<C>,
    start: usize,
    len: usize,
}

impl<C: Copy + Default> Bank<C> {
    fn new(coefs: &[C]) -> Bank<C> {
        let pad = 64 / std::mem::size_of::<C>().max(1);
        let mut data = vec![C::default(); coefs.len() + pad];
        // the allocation is not moved after this
        let off = data.as_ptr().align_offset(64);
        let start = if off <= pad { off } else { 0 };
        data[start..start + coefs.len()].copy_from_slice(coefs);
        Bank { data, start, len: coefs.len() }
    }
}

impl<C> std::ops::Deref for Bank<C> {
    type Target = [C];
    #[inline(always)]
    fn deref(&self) -> &[C] {
        &self.data[self.start..self.start + self.len]
    }
}

/// Outputs that are still to be computed: how many, from where, blended or not.
#[derive(Clone, Copy)]
struct Run {
    count: usize,
    pos: Pos,
    blend: bool,
}

/// Channels that one task computes when several share the work, and the multiply-adds that
/// a task is worth waking a thread for (some 0.1 ms).
const SHARE: usize = 2;
const WORTH: usize = 1 << 20;

/// A filter bank and the constants of the position arithmetic.
struct Kernel<C> {
    /// `(phases + 1) * alloc` coefficients; row `phases` is row 0 moved one tap later
    /// (the upper neighbour of the last phase when blending).
    bank: Bank<C>,
    alloc: usize,
    taps: usize,
    phases: i64,
    src_incr: i64,
    dst_incr: i64,
    dst_incr_mod: i64,
    /// What one to four output samples add to a position.
    steps: [Step; 4],
    order: SumOrder,
}

/// The distance of a number of output samples: `n * dst_incr / src_incr` phases as
/// whole input samples, the phases left, and the remainder of the division.
#[derive(Clone, Copy, Debug, Default)]
struct Step {
    samples: usize,
    index: i64,
    frac: i64,
}

impl Step {
    fn of(n: i64, dst_incr: i64, src_incr: i64, phases: i64) -> Step {
        let d = n as i128 * dst_incr as i128;
        let (div, frac) = (d / src_incr as i128, (d % src_incr as i128) as i64);
        Step { samples: (div / phases as i128) as usize, index: (div % phases as i128) as i64, frac }
    }
}

/// Where the next output sample is taken from.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pos {
    /// First input sample of the filter window, relative to the buffer.
    sample: usize,
    /// Phase, `0..phases`.
    index: i64,
    /// Remainder of the phase in units of `1 / src_incr`.
    frac: i64,
}

impl<C> Kernel<C> {
    /// The position any number of output samples after `p`.
    fn after(&self, p: Pos, n: usize) -> Pos {
        let step = Step::of(n as i64, self.dst_incr, self.src_incr, self.phases);
        let frac = p.frac + step.frac;
        let carry = (frac >= self.src_incr) as i64;
        let index = p.index + step.index + carry;
        let wrap = (index >= self.phases) as i64;
        Pos {
            sample: p.sample + step.samples + wrap as usize,
            index: index - wrap * self.phases,
            frac: frac - carry * self.src_incr,
        }
    }

    /// To the next output sample. `p.index` is below `phases` before and after.
    #[inline(always)]
    fn advance(&self, p: &mut Pos) {
        *p = self.ahead(*p, 1);
    }

    /// The position `n` (1 to 4) output samples after `p`, in one step. Kernels that
    /// compute several outputs side by side take their positions from the first one:
    /// stepping from each to the next would be a chain of operations that waits for
    /// itself. Without branches: which outputs carry is a pattern as long as the
    /// terms of the ratio.
    #[inline(always)]
    fn ahead(&self, p: Pos, n: usize) -> Pos {
        debug_assert!(p.index < self.phases && p.frac < self.src_incr);
        let step = &self.steps[n - 1];
        // both remainders were below their moduli: one subtraction brings them back
        let frac = p.frac + step.frac;
        let carry = frac >= self.src_incr;
        let index = p.index + step.index + carry as i64;
        let wrap = index >= self.phases;
        Pos {
            sample: p.sample + step.samples + wrap as usize,
            index: if wrap { index - self.phases } else { index },
            frac: if carry { frac - self.src_incr } else { frac },
        }
    }
}

/// A sample type the resampler can work in (swresample's internal formats).
pub trait SwrSample: Copy + Default + PartialEq + Send + Sync + 'static {
    /// Type of a filter coefficient.
    type Coef: Copy + Default + PartialEq + Send + Sync + 'static;
    /// Store prototype value `v` (already scaled by `1 / norm` in the caller's
    /// expression `v * scale / norm`).
    #[doc(hidden)]
    fn coef(v: f64, norm: f64) -> Self::Coef;
    /// One output sample from one filter.
    #[doc(hidden)]
    fn dot(order: SumOrder, src: &[Self], f: &[Self::Coef]) -> Self;
    /// One output sample blended from two neighbouring filters.
    #[doc(hidden)]
    fn dot2(order: SumOrder, src: &[Self], f1: &[Self::Coef], f2: &[Self::Coef], frac: i64, src_incr: i64) -> Self;
    /// Fill `out` starting at `pos` with the fastest code for this CPU; the default is
    /// the portable loop.
    #[doc(hidden)]
    fn run(k: &KernelRef<'_, Self>, src: &[Self], out: &mut [Self], pos: Pos, blend: bool) -> Pos {
        run_portable(k, src, out, pos, blend)
    }
    /// [`SwrSample::run`] for every channel of a stream: `count` samples appended to
    /// `out[c]` from `src[c]`, all from the same position. The
    /// default is one channel after another; channels share their positions and
    /// coefficients, which a kernel can make use of.
    #[doc(hidden)]
    fn run_many(
        k: &KernelRef<'_, Self>,
        src: &[Vec<Self>],
        out: &mut [Vec<Self>],
        count: usize,
        pos: Pos,
        blend: bool,
    ) -> Pos {
        run_each(k, src, out, count, pos, blend)
    }
}

/// One channel after another.
fn run_each<T: SwrSample>(
    k: &KernelRef<'_, T>,
    src: &[Vec<T>],
    out: &mut [Vec<T>],
    count: usize,
    pos: Pos,
    blend: bool,
) -> Pos {
    let mut end = pos;
    for (o, b) in out.iter_mut().zip(src) {
        let at = o.len();
        o.resize(at + count, T::default());
        end = T::run(k, b, &mut o[at..], pos, blend);
    }
    end
}

/// Opaque handle on a filter bank (part of the [`SwrSample`] plumbing).
#[doc(hidden)]
pub struct KernelRef<'a, T: SwrSample>(&'a Kernel<T::Coef>);

/// The reference loop: [`SwrSample::dot`] / [`SwrSample::dot2`] per output sample.
#[inline(always)]
fn run_portable<T: SwrSample>(k: &KernelRef<'_, T>, src: &[T], out: &mut [T], mut pos: Pos, blend: bool) -> Pos {
    let k = k.0;
    let (taps, alloc) = (k.taps, k.alloc);
    for o in out.iter_mut() {
        let x = &src[pos.sample..pos.sample + taps];
        let row = pos.index as usize * alloc;
        *o = if blend {
            T::dot2(
                k.order,
                x,
                &k.bank[row..row + taps],
                &k.bank[row + alloc..row + alloc + taps],
                pos.frac,
                k.src_incr,
            )
        } else {
            T::dot(k.order, x, &k.bank[row..row + taps])
        };
        k.advance(&mut pos);
    }
    pos
}

/// All channels of a stream of 16-bit samples without blending, `count >= 4` outputs
/// appended to each: four channels at a time, then two, then one, so that they share the
/// positions and the loads of the coefficients. `group` computes four outputs of the
/// channels at its first pointers, whose windows begin at the offsets that follow; then
/// come the rows of the four, the number of taps and where the outputs go.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! all_i16 {
    ($k:expr, $src:expr, $out:expr, $count:expr, $pos:expr, $group:ident) => {{
        let (k, src, out, count): (&Kernel<i16>, &[Vec<i16>], &mut [Vec<i16>], usize) = ($k, $src, $out, $count);
        let (taps, alloc, pos): (usize, usize, Pos) = (k.taps, k.alloc, $pos);
        assert!(src.len() == out.len() && count >= 4);
        assert!(taps <= alloc && pos.index >= 0 && pos.index < k.phases);
        assert!(k.bank.len() >= k.phases as usize * alloc);
        assert!(src.iter().all(|s| s.len() >= taps));
        let last = src.iter().map(|s| s.len()).min().unwrap_or(0) - taps;
        out.iter_mut().for_each(|o| o.reserve(count));
        // The outputs after the last whole group are the end of one more group, which
        // repeats some of the outputs before.
        let (groups, left) = (count / 4, count % 4);
        let (mut p, mut start) = (pos, pos);
        for g in 0..groups + (left != 0) as usize {
            let (p0, o) = if g < groups { (p, g * 4) } else { (k.ahead(start, left), count - 4) };
            if g < groups {
                start = p;
                p = k.ahead(p, 4);
            }
            let of = [p0, k.ahead(p0, 1), k.ahead(p0, 2), k.ahead(p0, 3)];
            // the windows start in order: the last one bounds them all
            assert!(of[3].sample <= last);
            let at = of.map(|p| p.sample);
            // SAFETY: a phase below `phases` has its row inside the bank.
            let f = of.map(|p| unsafe { k.bank.as_ptr().add(p.index as usize * alloc) });
            let mut c = 0;
            while c < src.len() {
                // SAFETY: every window has `taps` samples and every row `taps`
                // coefficients (see the assertions); the outputs `o..o + 4` are among the
                // `count` that were reserved. The features are those of the caller.
                unsafe {
                    let x = |i: usize| src[c + i].as_ptr();
                    let mut y = |i: usize| {
                        let v = &mut out[c + i];
                        v.as_mut_ptr().add(v.len() + o)
                    };
                    match src.len() - c {
                        1 => $group::<1>([x(0)], at, f, taps, [y(0)]),
                        2 | 3 => $group::<2>([x(0), x(1)], at, f, taps, [y(0), y(1)]),
                        _ => $group::<4>([x(0), x(1), x(2), x(3)], at, f, taps, [y(0), y(1), y(2), y(3)]),
                    }
                }
                c += match src.len() - c {
                    1 => 1,
                    2 | 3 => 2,
                    _ => 4,
                };
            }
        }
        for o in out.iter_mut() {
            // SAFETY: all of them were written.
            unsafe { o.set_len(o.len() + count) };
        }
        if left != 0 {
            p = k.ahead(p, left);
        }
        p
    }};
}

/// swresample's x86 kernels with the instructions they use. The portable definition
/// of the x86 orders ([`SwrSample::dot`]) is lane arithmetic the compiler leaves scalar
/// (one multiply-add per tap); here a vector of taps is one operation, as in ffmpeg.
/// The operations and their order are the same, so are the bits.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Kernel, Pos};
    use core::arch::x86_64::*;

    /// The sum of the products of two rows of 16-bit values modulo 2^32, sixteen
    /// products to an instruction pair (the multiplier adds neighbours).
    #[inline(always)]
    pub(super) fn sum_i16_sse2(x: &[i16], f: &[i16]) -> i32 {
        let n = x.len().min(f.len());
        let (xp, fp) = (x.as_ptr(), f.as_ptr());
        let mut i = 0;
        // SAFETY: SSE2 is part of the x86-64 baseline; every load ends at or before `n`.
        let mut v = unsafe {
            let (mut a, mut b) = (_mm_setzero_si128(), _mm_setzero_si128());
            let at = |p: *const i16, i: usize| _mm_loadu_si128(p.add(i) as *const __m128i);
            while i + 16 <= n {
                a = _mm_add_epi32(a, _mm_madd_epi16(at(xp, i), at(fp, i)));
                b = _mm_add_epi32(b, _mm_madd_epi16(at(xp, i + 8), at(fp, i + 8)));
                i += 16;
            }
            if i + 8 <= n {
                a = _mm_add_epi32(a, _mm_madd_epi16(at(xp, i), at(fp, i)));
                i += 8;
            }
            let s = _mm_add_epi32(a, b);
            let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
            _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)))
        };
        while i < n {
            v = v.wrapping_add(x[i] as i32 * f[i] as i32);
            i += 1;
        }
        v
    }

    /// [`sum_i16_sse2`] with 256 bits.
    ///
    /// # Safety
    /// The CPU must have AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_i16_avx2(x: &[i16], f: &[i16]) -> i32 {
        let n = x.len().min(f.len());
        let (xp, fp) = (x.as_ptr(), f.as_ptr());
        let mut i = 0;
        // SAFETY: every load ends at or before `n`.
        let mut v = unsafe {
            let (mut a, mut b) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let at = |p: *const i16, i: usize| _mm256_loadu_si256(p.add(i) as *const __m256i);
            while i + 32 <= n {
                a = _mm256_add_epi32(a, _mm256_madd_epi16(at(xp, i), at(fp, i)));
                b = _mm256_add_epi32(b, _mm256_madd_epi16(at(xp, i + 16), at(fp, i + 16)));
                i += 32;
            }
            if i + 16 <= n {
                a = _mm256_add_epi32(a, _mm256_madd_epi16(at(xp, i), at(fp, i)));
                i += 16;
            }
            let s = _mm256_add_epi32(a, b);
            let mut s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            if i + 8 <= n {
                let (p, q) =
                    (_mm_loadu_si128(xp.add(i) as *const __m128i), _mm_loadu_si128(fp.add(i) as *const __m128i));
                s = _mm_add_epi32(s, _mm_madd_epi16(p, q));
                i += 8;
            }
            let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
            _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)))
        };
        while i < n {
            v = v.wrapping_add(x[i] as i32 * f[i] as i32);
            i += 1;
        }
        v
    }

    /// The 16-bit loop with 256-bit sums.
    ///
    /// # Safety
    /// The CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn i16_avx2(k: &Kernel<i16>, src: &[i16], out: &mut [i16], pos: Pos, blend: bool) -> Pos {
        // SAFETY: the caller's.
        super::run_i16(k, src, out, pos, blend, |x, f| unsafe { sum_i16_avx2(x, f) })
    }

    /// Four outputs of `C` channels (see `all_i16`).
    ///
    /// # Safety
    /// The CPU must have AVX2; `taps` samples at `x[c] + at[j]` and coefficients at `f[j]`,
    /// room for four samples at `y[c]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn i16_group<const C: usize>(
        x: [*const i16; C],
        at: [usize; 4],
        f: [*const i16; 4],
        taps: usize,
        y: [*mut i16; C],
    ) {
        // SAFETY: every load ends at or before `taps`.
        unsafe {
            let mut a = [[_mm256_setzero_si256(); 4]; C];
            let mut i = 0;
            while i + 16 <= taps {
                for j in 0..4 {
                    let cf = _mm256_loadu_si256(f[j].add(i) as *const __m256i);
                    for c in 0..C {
                        let s = _mm256_loadu_si256(x[c].add(at[j] + i) as *const __m256i);
                        a[c][j] = _mm256_add_epi32(a[c][j], _mm256_madd_epi16(s, cf));
                    }
                }
                i += 16;
            }
            // eight and four more: with zeros above them
            if i + 8 <= taps {
                for j in 0..4 {
                    let cf = _mm_loadu_si128(f[j].add(i) as *const __m128i);
                    for c in 0..C {
                        let s = _mm_loadu_si128(x[c].add(at[j] + i) as *const __m128i);
                        a[c][j] = _mm256_add_epi32(a[c][j], _mm256_zextsi128_si256(_mm_madd_epi16(s, cf)));
                    }
                }
                i += 8;
            }
            if i + 4 <= taps {
                for j in 0..4 {
                    let cf = _mm_loadl_epi64(f[j].add(i) as *const __m128i);
                    for c in 0..C {
                        let s = _mm_loadl_epi64(x[c].add(at[j] + i) as *const __m128i);
                        a[c][j] = _mm256_add_epi32(a[c][j], _mm256_zextsi128_si256(_mm_madd_epi16(s, cf)));
                    }
                }
                i += 4;
            }
            for c in 0..C {
                let [a0, a1, a2, a3] = a[c];
                let t = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
                let mut v = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
                if i < taps {
                    let e = super::rest_i16(x[c], at, f, taps);
                    v = _mm_add_epi32(v, _mm_loadu_si128(e.as_ptr() as *const __m128i));
                }
                let v = _mm_srai_epi32::<15>(_mm_add_epi32(v, _mm_set1_epi32(1 << 14)));
                _mm_storel_epi64(y[c] as *mut __m128i, _mm_packs_epi32(v, v));
            }
        }
    }

    /// All channels of a stream of 16-bit samples without blending.
    ///
    /// # Safety
    /// The CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn i16_avx2_all(
        k: &Kernel<i16>,
        src: &[Vec<i16>],
        out: &mut [Vec<i16>],
        count: usize,
        pos: Pos,
    ) -> Pos {
        all_i16!(k, src, out, count, pos, i16_group)
    }

    /// Outputs computed side by side. One output is a chain of dependent additions
    /// (each waits for the one before); several chains in flight are what fills the
    /// multipliers. Each output keeps its own accumulator and order.
    const GROUP: usize = 4;

    /// One kernel: `$w` lanes of `$t`, accumulated with `$madd(s, c, acc)`; an
    /// accumulator becomes 128 bits with `$fold`, two are blended there with
    /// `$mix(a, b, weight)`, and `$sum4` reduces those of a group. `$part(p, n)` loads
    /// `n < $w` values and zeros.
    macro_rules! kernel {
        ($name:ident, $many:ident, $all:ident, $feat:literal, $t:ty, $w:literal, $zero:ident, $load:ident, $part:ident, $madd:ident, $fold:ident, $mix:ident, $sum4:ident) => {
            /// # Safety
            /// The CPU must have the features the function is compiled for.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $name(k: &Kernel<$t>, src: &[$t], out: &mut [$t], pos: Pos, blend: bool) -> Pos {
                let (taps, alloc) = (k.taps, k.alloc);
                let full = taps / $w * $w;
                let rem = taps - full;
                // What the pointers below rely on: a phase below `phases` (which
                // `advance` keeps) has its row, and the next one, inside the bank.
                assert!(taps <= alloc && pos.index >= 0 && pos.index < k.phases);
                assert!(k.bank.len() >= (k.phases as usize + 1) * alloc && src.len() >= taps);
                let last = src.len() - taps;
                let (bank, x0) = (k.bank.as_ptr(), src.as_ptr());
                let mut p = pos;
                let mut groups = out.chunks_exact_mut(GROUP);
                if blend {
                    let scale = 1.0 / k.src_incr as $t;
                    for q in &mut groups {
                        let (mut at, mut row, mut w) = ([0usize; GROUP], [0usize; GROUP], [0.0; GROUP]);
                        for j in 0..GROUP {
                            let pj = if j == 0 { p } else { k.ahead(p, j) };
                            (at[j], row[j], w[j]) = (pj.sample, pj.index as usize * alloc, pj.frac as $t * scale);
                        }
                        p = k.ahead(p, GROUP);
                        // the windows start in order: the last one bounds them all
                        assert!(at[GROUP - 1] <= last);
                        // SAFETY: by the assertions every window has `taps` samples at
                        // `x`, every row `taps` coefficients at `f` and at `f + alloc`;
                        // `i + $w <= full <= taps`, the partial loads read `rem`.
                        unsafe {
                            let x = [x0.add(at[0]), x0.add(at[1]), x0.add(at[2]), x0.add(at[3])];
                            let f = [bank.add(row[0]), bank.add(row[1]), bank.add(row[2]), bank.add(row[3])];
                            let (mut a, mut b) = ([$zero(); GROUP], [$zero(); GROUP]);
                            let mut i = 0;
                            while i < full {
                                for j in 0..GROUP {
                                    let s = $load(x[j].add(i));
                                    a[j] = $madd(s, $load(f[j].add(i)), a[j]);
                                    b[j] = $madd(s, $load(f[j].add(alloc + i)), b[j]);
                                }
                                i += $w;
                            }
                            if rem != 0 {
                                for j in 0..GROUP {
                                    let s = $part(x[j].add(full), rem);
                                    a[j] = $madd(s, $part(f[j].add(full), rem), a[j]);
                                    b[j] = $madd(s, $part(f[j].add(alloc + full), rem), b[j]);
                                }
                            }
                            let r = $sum4([
                                $mix($fold(a[0]), $fold(b[0]), w[0]),
                                $mix($fold(a[1]), $fold(b[1]), w[1]),
                                $mix($fold(a[2]), $fold(b[2]), w[2]),
                                $mix($fold(a[3]), $fold(b[3]), w[3]),
                            ]);
                            q.copy_from_slice(&r);
                        }
                    }
                } else {
                    for q in &mut groups {
                        let (mut at, mut row) = ([0usize; GROUP], [0usize; GROUP]);
                        for j in 0..GROUP {
                            let pj = if j == 0 { p } else { k.ahead(p, j) };
                            (at[j], row[j]) = (pj.sample, pj.index as usize * alloc);
                        }
                        p = k.ahead(p, GROUP);
                        assert!(at[GROUP - 1] <= last);
                        // SAFETY: as above, with one filter.
                        unsafe {
                            let x = [x0.add(at[0]), x0.add(at[1]), x0.add(at[2]), x0.add(at[3])];
                            let f = [bank.add(row[0]), bank.add(row[1]), bank.add(row[2]), bank.add(row[3])];
                            let mut a = [$zero(); GROUP];
                            let mut i = 0;
                            while i < full {
                                for j in 0..GROUP {
                                    a[j] = $madd($load(x[j].add(i)), $load(f[j].add(i)), a[j]);
                                }
                                i += $w;
                            }
                            if rem != 0 {
                                for j in 0..GROUP {
                                    a[j] = $madd($part(x[j].add(full), rem), $part(f[j].add(full), rem), a[j]);
                                }
                            }
                            let r = $sum4([$fold(a[0]), $fold(a[1]), $fold(a[2]), $fold(a[3])]);
                            q.copy_from_slice(&r);
                        }
                    }
                }
                // the last outputs, fewer than a group, by the definition
                super::run_portable(&super::KernelRef::<$t>(k), src, groups.into_remainder(), p, blend)
            }

            /// The same outputs without blending for `C` channels at once, `P` output
            /// samples of each side by side (two of four channels or four of one or
            /// two). The channels share their positions, so a vector of coefficients
            /// is loaded once for all of them; and where two neighbouring outputs
            /// read the same window (upsampling to twice the rate or more), a vector
            /// of input is loaded once for both. Loads are what bounds these loops.
            /// Every output still has its own accumulator and order.
            ///
            /// # Safety
            /// The CPU must have the features the function is compiled for, and every
            /// pointer of `y` must be valid for writing `count` values (which need not
            /// be initialised: all of them are written). `count >= P`.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $many<const C: usize, const P: usize>(
                k: &Kernel<$t>,
                src: [&[$t]; C],
                y: [*mut $t; C],
                count: usize,
                pos: Pos,
            ) -> Pos {
                let (taps, alloc) = (k.taps, k.alloc);
                let full = taps / $w * $w;
                let rem = taps - full;
                assert!(C >= 1 && (P == 4 || (P == 2 && C == 4)) && count >= P);
                assert!(taps <= alloc && pos.index >= 0 && pos.index < k.phases);
                assert!(k.bank.len() >= (k.phases as usize + 1) * alloc);
                assert!(src.iter().all(|s| s.len() >= taps));
                let last = src.iter().map(|s| s.len()).min().unwrap_or(0) - taps;
                let kr = super::KernelRef::<$t>(k);
                let mut p = pos;
                let mut done = 0;
                // Where two outputs advance by less than an input sample, pairs of
                // them can share a window; one output alone first if that is what
                // makes the first pair do so.
                if count > P && k.steps[1].samples == 0 && k.ahead(p, 1).sample != p.sample {
                    for c in 0..C {
                        let mut one = [0.0];
                        super::run_portable(&kr, src[c], &mut one, p, false);
                        // SAFETY: `count > 0`.
                        unsafe { y[c].write(one[0]) };
                    }
                    p = k.ahead(p, 1);
                    done = 1;
                }
                let groups = (count - done) / P;
                let left = count - done - groups * P;
                let bank = k.bank.as_ptr();
                let x: [*const $t; C] = core::array::from_fn(|c| src[c].as_ptr());
                // The outputs left after the last whole group are computed as the end
                // of one more group, which begins `left` outputs after the last one
                // and so repeats some of its outputs.
                let mut start = p;
                for g in 0..groups + (left != 0) as usize {
                    let (p0, o) = if g < groups { (p, done + g * P) } else { (k.ahead(start, left), count - P) };
                    let (mut at, mut f) = ([0usize; P], [bank; P]);
                    for j in 0..P {
                        let pj = if j == 0 { p0 } else { k.ahead(p0, j) };
                        // SAFETY: a phase below `phases` has its row inside the bank.
                        (at[j], f[j]) = (pj.sample, unsafe { bank.add(pj.index as usize * alloc) });
                    }
                    if g < groups {
                        start = p;
                        p = k.ahead(p, P);
                    }
                    // the windows start in order: the last one bounds them all
                    assert!(at[P - 1] <= last);
                    let paired = (0..P / 2).all(|q| at[2 * q] == at[2 * q + 1]);
                    let mut a = [[$zero(); P]; C];
                    // SAFETY: by the assertions every window has `taps` samples at
                    // `x[c] + at[j]` and every row `taps` coefficients at `f[j]`;
                    // `i + $w <= full <= taps`, the partial loads read `rem`. The
                    // stores go to `o + j < count`, the length of every output.
                    unsafe {
                        let mut i = 0;
                        if paired {
                            while i < full {
                                for q in 0..P / 2 {
                                    let (c0, c1) = ($load(f[2 * q].add(i)), $load(f[2 * q + 1].add(i)));
                                    for c in 0..C {
                                        let s = $load(x[c].add(at[2 * q] + i));
                                        a[c][2 * q] = $madd(s, c0, a[c][2 * q]);
                                        a[c][2 * q + 1] = $madd(s, c1, a[c][2 * q + 1]);
                                    }
                                }
                                i += $w;
                            }
                            if rem != 0 {
                                for q in 0..P / 2 {
                                    let (c0, c1) = ($part(f[2 * q].add(full), rem), $part(f[2 * q + 1].add(full), rem));
                                    for c in 0..C {
                                        let s = $part(x[c].add(at[2 * q] + full), rem);
                                        a[c][2 * q] = $madd(s, c0, a[c][2 * q]);
                                        a[c][2 * q + 1] = $madd(s, c1, a[c][2 * q + 1]);
                                    }
                                }
                            }
                        } else {
                            while i < full {
                                for j in 0..P {
                                    let cf = $load(f[j].add(i));
                                    for c in 0..C {
                                        a[c][j] = $madd($load(x[c].add(at[j] + i)), cf, a[c][j]);
                                    }
                                }
                                i += $w;
                            }
                            if rem != 0 {
                                for j in 0..P {
                                    let cf = $part(f[j].add(full), rem);
                                    for c in 0..C {
                                        a[c][j] = $madd($part(x[c].add(at[j] + full), rem), cf, a[c][j]);
                                    }
                                }
                            }
                        }
                        if P == 4 {
                            for c in 0..C {
                                let r = $sum4([$fold(a[c][0]), $fold(a[c][1]), $fold(a[c][2]), $fold(a[c][3])]);
                                core::ptr::copy_nonoverlapping(r.as_ptr(), y[c].add(o), 4);
                            }
                        } else {
                            // the two outputs of a channel next to each other, as
                            // they are stored
                            for c in [0, 2] {
                                let r = $sum4([$fold(a[c][0]), $fold(a[c][1]), $fold(a[c + 1][0]), $fold(a[c + 1][1])]);
                                core::ptr::copy_nonoverlapping(r.as_ptr(), y[c].add(o), 2);
                                core::ptr::copy_nonoverlapping(r.as_ptr().add(2), y[c + 1].add(o), 2);
                            }
                        }
                    }
                }
                if left != 0 {
                    p = k.ahead(p, left);
                }
                p
            }

            /// All channels of a stream without blending: four at a time, then two,
            /// then one.
            ///
            /// # Safety
            /// The CPU must have the features the function is compiled for.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $all(
                k: &Kernel<$t>,
                src: &[Vec<$t>],
                out: &mut [Vec<$t>],
                count: usize,
                pos: Pos,
            ) -> Pos {
                assert!(src.len() == out.len() && count >= 4);
                // the kernels write every one of the `count` values they append
                out.iter_mut().for_each(|o| o.reserve(count));
                let (mut at, mut end) = (0, pos);
                while at < out.len() {
                    let n = match out.len() - at {
                        1 => 1,
                        2 | 3 => 2,
                        _ => 4,
                    };
                    let s = &src[at..at + n];
                    // SAFETY: the end of the vector is inside its allocation.
                    let mut y = |c: usize| unsafe {
                        let o = &mut out[at + c];
                        o.as_mut_ptr().add(o.len())
                    };
                    // SAFETY: the caller's for the features; each pointer has room
                    // for `count` values, reserved above.
                    end = unsafe {
                        match n {
                            1 => $many::<1, 4>(k, [&s[0]], [y(0)], count, pos),
                            2 => $many::<2, 4>(k, [&s[0], &s[1]], [y(0), y(1)], count, pos),
                            _ => $many::<4, 2>(k, [&s[0], &s[1], &s[2], &s[3]], [y(0), y(1), y(2), y(3)], count, pos),
                        }
                    };
                    at += n;
                }
                for o in out.iter_mut() {
                    // SAFETY: written in full by the kernel of its bundle.
                    unsafe { o.set_len(o.len() + count) };
                }
                end
            }
        };
    }

    // ----- 128 bits, separate multiplication and addition (SSE / SSE2) -----

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn part_ps(p: *const f32, n: usize) -> __m128 {
        // SAFETY: the caller's: `n` values at `p`.
        unsafe {
            match n {
                1 => _mm_load_ss(p),
                2 => _mm_castpd_ps(_mm_load_sd(p as *const f64)),
                _ => _mm_movelh_ps(_mm_castpd_ps(_mm_load_sd(p as *const f64)), _mm_load_ss(p.add(2))),
            }
        }
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn part_pd(p: *const f64, _: usize) -> __m128d {
        // one value and a zero
        unsafe { _mm_load_sd(p) }
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn madd_ps(s: __m128, c: __m128, a: __m128) -> __m128 {
        _mm_add_ps(a, _mm_mul_ps(s, c))
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn keep_ps(a: __m128) -> __m128 {
        a
    }
    /// Per lane `a + (b - a) * w`.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn mix_ps(a: __m128, b: __m128, w: f32) -> __m128 {
        _mm_add_ps(a, _mm_mul_ps(_mm_sub_ps(b, a), _mm_set1_ps(w)))
    }
    /// `(a0 + a2) + (a1 + a3)` of each of four vectors.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn sum4_ps(h: [__m128; 4]) -> [f32; 4] {
        // the sums of the even and of the odd lanes of each, then those of all four
        // side by side
        let t = |a: __m128| _mm_add_ps(a, _mm_movehl_ps(a, a));
        let (u01, u23) = (_mm_unpacklo_ps(t(h[0]), t(h[1])), _mm_unpacklo_ps(t(h[2]), t(h[3])));
        let r = _mm_add_ps(_mm_movelh_ps(u01, u23), _mm_movehl_ps(u23, u01));
        let mut out = [0.0f32; 4];
        // SAFETY: four floats.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), r) };
        out
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn madd_pd(s: __m128d, c: __m128d, a: __m128d) -> __m128d {
        _mm_add_pd(a, _mm_mul_pd(s, c))
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn keep_pd(a: __m128d) -> __m128d {
        a
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn mix_pd(a: __m128d, b: __m128d, w: f64) -> __m128d {
        _mm_add_pd(a, _mm_mul_pd(_mm_sub_pd(b, a), _mm_set1_pd(w)))
    }
    /// `a0 + a1` of each of four vectors.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn sum4_pd(h: [__m128d; 4]) -> [f64; 4] {
        let r01 = _mm_add_pd(_mm_unpacklo_pd(h[0], h[1]), _mm_unpackhi_pd(h[0], h[1]));
        let r23 = _mm_add_pd(_mm_unpacklo_pd(h[2], h[3]), _mm_unpackhi_pd(h[2], h[3]));
        let mut out = [0.0f64; 4];
        // SAFETY: four doubles.
        unsafe {
            _mm_storeu_pd(out.as_mut_ptr(), r01);
            _mm_storeu_pd(out.as_mut_ptr().add(2), r23);
        }
        out
    }

    kernel!(
        f32_sse,
        f32_sse_many,
        f32_sse_all,
        "sse2",
        f32,
        4,
        _mm_setzero_ps,
        _mm_loadu_ps,
        part_ps,
        madd_ps,
        keep_ps,
        mix_ps,
        sum4_ps
    );
    kernel!(
        f64_sse,
        f64_sse_many,
        f64_sse_all,
        "sse2",
        f64,
        2,
        _mm_setzero_pd,
        _mm_loadu_pd,
        part_pd,
        madd_pd,
        keep_pd,
        mix_pd,
        sum4_pd
    );

    // ----- 256 bits, separate multiplication and addition (AVX) -----

    /// Lanes `< n` selected.
    static MASK: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
    static MASK64: [i64; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn part_ps_avx(p: *const f32, n: usize) -> __m256 {
        // a masked load does not touch (and cannot fault on) what it leaves out
        unsafe { _mm256_maskload_ps(p, _mm256_loadu_si256(MASK.as_ptr().add(8 - n) as *const __m256i)) }
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn part_pd_avx(p: *const f64, n: usize) -> __m256d {
        unsafe { _mm256_maskload_pd(p, _mm256_loadu_si256(MASK64.as_ptr().add(4 - n) as *const __m256i)) }
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn madd_ps_avx(s: __m256, c: __m256, a: __m256) -> __m256 {
        _mm256_add_ps(a, _mm256_mul_ps(s, c))
    }
    /// The two halves added lane by lane.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn fold_ps(a: __m256) -> __m128 {
        _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a))
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn madd_pd_avx(s: __m256d, c: __m256d, a: __m256d) -> __m256d {
        _mm256_add_pd(a, _mm256_mul_pd(s, c))
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn fold_pd(a: __m256d) -> __m128d {
        _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd::<1>(a))
    }

    kernel!(
        f32_avx,
        f32_avx_many,
        f32_avx_all,
        "avx",
        f32,
        8,
        _mm256_setzero_ps,
        _mm256_loadu_ps,
        part_ps_avx,
        madd_ps_avx,
        fold_ps,
        mix_ps,
        sum4_ps
    );
    kernel!(
        f64_avx,
        f64_avx_many,
        f64_avx_all,
        "avx",
        f64,
        4,
        _mm256_setzero_pd,
        _mm256_loadu_pd,
        part_pd_avx,
        madd_pd_avx,
        fold_pd,
        mix_pd,
        sum4_pd
    );

    // ----- 256 bits, fused (FMA3) -----

    #[inline]
    #[target_feature(enable = "avx,fma")]
    unsafe fn madd_ps_fma(s: __m256, c: __m256, a: __m256) -> __m256 {
        _mm256_fmadd_ps(s, c, a)
    }
    #[inline]
    #[target_feature(enable = "avx,fma")]
    unsafe fn mix_ps_fma(a: __m128, b: __m128, w: f32) -> __m128 {
        _mm_fmadd_ps(_mm_sub_ps(b, a), _mm_set1_ps(w), a)
    }
    #[inline]
    #[target_feature(enable = "avx,fma")]
    unsafe fn madd_pd_fma(s: __m256d, c: __m256d, a: __m256d) -> __m256d {
        _mm256_fmadd_pd(s, c, a)
    }
    #[inline]
    #[target_feature(enable = "avx,fma")]
    unsafe fn mix_pd_fma(a: __m128d, b: __m128d, w: f64) -> __m128d {
        _mm_fmadd_pd(_mm_sub_pd(b, a), _mm_set1_pd(w), a)
    }

    kernel!(
        f32_fma,
        f32_fma_many,
        f32_fma_all,
        "avx,fma",
        f32,
        8,
        _mm256_setzero_ps,
        _mm256_loadu_ps,
        part_ps_avx,
        madd_ps_fma,
        fold_ps,
        mix_ps_fma,
        sum4_ps
    );
    kernel!(
        f64_fma,
        f64_fma_many,
        f64_fma_all,
        "avx,fma",
        f64,
        4,
        _mm256_setzero_pd,
        _mm256_loadu_pd,
        part_pd_avx,
        madd_pd_fma,
        fold_pd,
        mix_pd_fma,
        sum4_pd
    );
}

/// Dispatch for the floating-point types on x86-64: the kernel of the order, where the
/// CPU has its instructions (an order can be asked for on any CPU; the portable code
/// computes it everywhere).
#[cfg(target_arch = "x86_64")]
macro_rules! run_x86 {
    ($k:expr, $src:expr, $out:expr, $pos:expr, $blend:expr, $sse:ident, $avx:ident, $fma:ident) => {{
        let avx = std::arch::is_x86_feature_detected!("avx");
        match $k.0.order {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            SumOrder::X86 { wide: false, fused: false } => unsafe { x86::$sse($k.0, $src, $out, $pos, $blend) },
            // SAFETY: the features were just detected.
            SumOrder::X86 { wide: true, fused: false } if avx => unsafe { x86::$avx($k.0, $src, $out, $pos, $blend) },
            SumOrder::X86 { wide: true, fused: true } if avx && std::arch::is_x86_feature_detected!("fma") => unsafe {
                x86::$fma($k.0, $src, $out, $pos, $blend)
            },
            _ => run_portable($k, $src, $out, $pos, $blend),
        }
    }};
}

/// The same choice for all channels of a stream at once, without blending; `None` where
/// the CPU lacks the instructions of the order.
#[cfg(target_arch = "x86_64")]
macro_rules! run_many_x86 {
    ($k:expr, $src:expr, $out:expr, $n:expr, $pos:expr, $sse:ident, $avx:ident, $fma:ident) => {{
        let avx = std::arch::is_x86_feature_detected!("avx");
        match $k.0.order {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            SumOrder::X86 { wide: false, fused: false } => Some(unsafe { x86::$sse($k.0, $src, $out, $n, $pos) }),
            // SAFETY: the features were just detected.
            SumOrder::X86 { wide: true, fused: false } if avx => Some(unsafe { x86::$avx($k.0, $src, $out, $n, $pos) }),
            SumOrder::X86 { wide: true, fused: true } if avx && std::arch::is_x86_feature_detected!("fma") => {
                Some(unsafe { x86::$fma($k.0, $src, $out, $n, $pos) })
            }
            _ => None,
        }
    }};
}

/// The sum of products modulo 2^32. Integer addition is associative, so the sum is
/// formed in eight lanes, which compilers turn into vector code.
#[inline(always)]
fn dot_i16(src: &[i16], f: &[i16]) -> i32 {
    let mut acc = [0i32; 8];
    let (sc, fc) = (src.chunks_exact(8), f.chunks_exact(8));
    let mut v = 0i32;
    for (s, c) in sc.remainder().iter().zip(fc.remainder()) {
        v = v.wrapping_add(*s as i32 * *c as i32);
    }
    for (s, c) in sc.zip(fc) {
        for j in 0..8 {
            acc[j] = acc[j].wrapping_add(s[j] as i32 * c[j] as i32);
        }
    }
    acc.iter().fold(v, |v, a| v.wrapping_add(*a))
}

impl SwrSample for i16 {
    type Coef = i16;
    fn coef(v: f64, norm: f64) -> i16 {
        // rounded to single precision first, then to the nearest integer (ties to even)
        ((v * 32768.0 / norm) as f32).round_ties_even().clamp(-32768.0, 32767.0) as i16
    }
    #[inline(always)]
    fn dot(_: SumOrder, src: &[i16], f: &[i16]) -> i16 {
        let v = (1i32 << 14).wrapping_add(dot_i16(src, f));
        (v >> 15).clamp(-32768, 32767) as i16
    }
    #[inline(always)]
    fn dot2(_: SumOrder, src: &[i16], f1: &[i16], f2: &[i16], frac: i64, src_incr: i64) -> i16 {
        let (v, v2) = ((1i32 << 14).wrapping_add(dot_i16(src, f1)), (1i32 << 14).wrapping_add(dot_i16(src, f2)));
        let d = (v2.wrapping_sub(v) as i64 * frac / src_incr) as i32;
        (v.wrapping_add(d) >> 15).clamp(-32768, 32767) as i16
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn run(k: &KernelRef<'_, i16>, src: &[i16], out: &mut [i16], pos: Pos, blend: bool) -> Pos {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature was just detected.
            unsafe { x86::i16_avx2(k.0, src, out, pos, blend) }
        } else {
            run_i16(k.0, src, out, pos, blend, x86::sum_i16_sse2)
        }
    }
    #[inline]
    fn run_many(
        k: &KernelRef<'_, i16>,
        src: &[Vec<i16>],
        out: &mut [Vec<i16>],
        count: usize,
        pos: Pos,
        blend: bool,
    ) -> Pos {
        if !blend && count >= 4 && src.len() == out.len() {
            #[cfg(target_arch = "aarch64")]
            return neon::i16_all(k.0, src, out, count, pos);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the feature was just detected.
                return unsafe { x86::i16_avx2_all(k.0, src, out, count, pos) };
            }
        }
        run_each(k, src, out, count, pos, blend)
    }
}

/// The loop of [`run_portable`] for 16 bits with `sum` for the sum of products
/// modulo 2^32 (any order of adding gives the same).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn run_i16(
    k: &Kernel<i16>,
    src: &[i16],
    out: &mut [i16],
    mut pos: Pos,
    blend: bool,
    sum: impl Fn(&[i16], &[i16]) -> i32,
) -> Pos {
    let (taps, alloc) = (k.taps, k.alloc);
    for o in out.iter_mut() {
        let x = &src[pos.sample..pos.sample + taps];
        let row = pos.index as usize * alloc;
        let mut v = (1i32 << 14).wrapping_add(sum(x, &k.bank[row..row + taps]));
        if blend {
            let v2 = (1i32 << 14).wrapping_add(sum(x, &k.bank[row + alloc..row + alloc + taps]));
            v = v.wrapping_add((v2.wrapping_sub(v) as i64 * pos.frac / k.src_incr) as i32);
        }
        *o = (v >> 15).clamp(-32768, 32767) as i16;
        k.advance(&mut pos);
    }
    pos
}

/// The products of the last `taps % 4` coefficients, for four outputs of one channel.
///
/// # Safety
/// `taps` samples at `x + at[j]` and as many coefficients at `f[j]`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn rest_i16(x: *const i16, at: [usize; 4], f: [*const i16; 4], taps: usize) -> [i32; 4] {
    core::array::from_fn(|j| {
        // SAFETY: the caller's.
        (taps & !3..taps).fold(0i32, |v, i| unsafe { v.wrapping_add(*x.add(at[j] + i) as i32 * *f[j].add(i) as i32) })
    })
}

/// The lane arithmetic shared by `f32` and `f64`; `$w4` is the lane count of the
/// 128-bit x86 kernels (the 256-bit ones have twice as many).
macro_rules! float_sample {
    ($t:ty, $narrow:expr, $neon_dot:ident) => {
        impl SwrSample for $t {
            type Coef = $t;
            fn coef(v: f64, norm: f64) -> $t {
                (v * 1.0 / norm) as $t
            }
            #[inline(always)]
            fn dot(order: SumOrder, src: &[$t], f: &[$t]) -> $t {
                match order {
                    SumOrder::Neon => $neon_dot(src, f, true),
                    SumOrder::NeonUnfused => $neon_dot(src, f, false),
                    SumOrder::X86 { wide, fused } => {
                        const N: usize = $narrow;
                        if wide {
                            let a = lanes::<$t, { 2 * N }>(src, f, fused);
                            let mut h = [0.0; N];
                            for j in 0..N {
                                h[j] = a[j] + a[j + N];
                            }
                            hsum(&h)
                        } else {
                            hsum(&lanes::<$t, N>(src, f, fused))
                        }
                    }
                }
            }
            #[inline(always)]
            fn dot2(order: SumOrder, src: &[$t], f1: &[$t], f2: &[$t], frac: i64, src_incr: i64) -> $t {
                match order {
                    SumOrder::Neon => {
                        let (mut v, mut v2) = (0.0 as $t, 0.0 as $t);
                        for ((s, a), b) in src.iter().zip(f1).zip(f2) {
                            v = s.mul_add(*a, v);
                            v2 = s.mul_add(*b, v2);
                        }
                        // blended in double precision, the product fused into the sum
                        let inv = 1.0 / src_incr as f64;
                        (((v2 - v) as f64) * inv).mul_add(frac as f64, v as f64) as $t
                    }
                    SumOrder::NeonUnfused => {
                        let (mut v, mut v2) = (0.0 as $t, 0.0 as $t);
                        for ((s, a), b) in src.iter().zip(f1).zip(f2) {
                            v += *s * *a;
                            v2 += *s * *b;
                        }
                        let inv = 1.0 / src_incr as f64;
                        (v as f64 + ((v2 - v) as f64) * inv * frac as f64) as $t
                    }
                    SumOrder::X86 { wide, fused } => {
                        const N: usize = $narrow;
                        let (mut a, mut b) = ([0.0 as $t; N], [0.0 as $t; N]);
                        if wide {
                            let (wa, wb) =
                                (lanes::<$t, { 2 * N }>(src, f1, fused), lanes::<$t, { 2 * N }>(src, f2, fused));
                            for j in 0..N {
                                a[j] = wa[j] + wa[j + N];
                                b[j] = wb[j] + wb[j + N];
                            }
                        } else {
                            a = lanes::<$t, N>(src, f1, fused);
                            b = lanes::<$t, N>(src, f2, fused);
                        }
                        let w = frac as $t * (1.0 / src_incr as $t);
                        for j in 0..N {
                            let d = b[j] - a[j];
                            a[j] = if fused { d.mul_add(w, a[j]) } else { a[j] + d * w };
                        }
                        hsum(&a)
                    }
                }
            }
            #[inline]
            fn run(k: &KernelRef<'_, $t>, src: &[$t], out: &mut [$t], pos: Pos, blend: bool) -> Pos {
                <$t as FastRun>::fast(k, src, out, pos, blend)
            }
            #[inline]
            fn run_many(
                k: &KernelRef<'_, $t>,
                src: &[Vec<$t>],
                out: &mut [Vec<$t>],
                count: usize,
                pos: Pos,
                blend: bool,
            ) -> Pos {
                if !blend && count >= 4 && src.len() == out.len() {
                    if let Some(end) = <$t as FastRun>::fast_many(k, src, out, count, pos) {
                        return end;
                    }
                }
                run_each(k, src, out, count, pos, blend)
            }
        }
    };
}

/// Floating-point operations the lane code needs.
trait Flt: Copy + Default + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self> {
    fn fma(self, b: Self, acc: Self) -> Self;
}
impl Flt for f32 {
    #[inline(always)]
    fn fma(self, b: f32, acc: f32) -> f32 {
        self.mul_add(b, acc)
    }
}
impl Flt for f64 {
    #[inline(always)]
    fn fma(self, b: f64, acc: f64) -> f64 {
        self.mul_add(b, acc)
    }
}

/// `W` accumulators over blocks of `W` taps; a short last block is padded with zeros
/// (swresample pads its filters to the vector width).
#[inline(always)]
fn lanes<T: Flt, const W: usize>(src: &[T], f: &[T], fused: bool) -> [T; W] {
    let mut acc = [T::default(); W];
    let (sc, fc) = (src.chunks_exact(W), f.chunks_exact(W));
    let (sr, fr) = (sc.remainder(), fc.remainder());
    for (s, c) in sc.zip(fc) {
        for j in 0..W {
            acc[j] = if fused { s[j].fma(c[j], acc[j]) } else { acc[j] + s[j] * c[j] };
        }
    }
    if !sr.is_empty() {
        let (mut s, mut c) = ([T::default(); W], [T::default(); W]);
        s[..sr.len()].copy_from_slice(sr);
        c[..fr.len()].copy_from_slice(fr);
        for j in 0..W {
            acc[j] = if fused { s[j].fma(c[j], acc[j]) } else { acc[j] + s[j] * c[j] };
        }
    }
    acc
}

/// `(a0 + a2) + (a1 + a3)` of four lanes, `a0 + a1` of two.
#[inline(always)]
fn hsum<T: Flt, const N: usize>(a: &[T; N]) -> T {
    if N == 4 {
        (a[0] + a[2]) + (a[1] + a[3])
    } else {
        a[0] + a[1]
    }
}

/// [`SumOrder::Neon`] for `f32` with one filter; the taps after the NEON kernel are
/// C code, `fused` or not.
#[inline(always)]
fn neon_dot_f32(src: &[f32], f: &[f32], fused: bool) -> f32 {
    let n = src.len().min(f.len());
    let vec = if n >= 8 { n & !7 } else { n & !3 };
    let mut acc = [0.0f32; 4];
    for (s, c) in src[..vec].chunks_exact(4).zip(f[..vec].chunks_exact(4)) {
        for j in 0..4 {
            acc[j] = s[j].mul_add(c[j], acc[j]);
        }
    }
    let mut v = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (s, c) in src[vec..n].iter().zip(&f[vec..n]) {
        v = if fused { s.mul_add(*c, v) } else { v + *s * *c };
    }
    v
}

/// [`SumOrder::Neon`] for `f64` with one filter (C code): even taps in one
/// accumulator, odd taps in the other.
#[inline(always)]
fn neon_dot_f64(src: &[f64], f: &[f64], fused: bool) -> f64 {
    let (mut v, mut v2) = (0.0f64, 0.0f64);
    let (sc, fc) = (src.chunks_exact(2), f.chunks_exact(2));
    let (sr, fr) = (sc.remainder(), fc.remainder());
    for (s, c) in sc.zip(fc) {
        if fused {
            v = s[0].mul_add(c[0], v);
            v2 = s[1].mul_add(c[1], v2);
        } else {
            v += s[0] * c[0];
            v2 += s[1] * c[1];
        }
    }
    if let (Some(s), Some(c)) = (sr.first(), fr.first()) {
        v = if fused { s.mul_add(*c, v) } else { v + *s * *c };
    }
    v + v2
}

float_sample!(f32, 4, neon_dot_f32);
float_sample!(f64, 2, neon_dot_f64);

/// The per-CPU fast path of a floating-point type.
trait FastRun: SwrSample {
    fn fast(k: &KernelRef<'_, Self>, src: &[Self], out: &mut [Self], pos: Pos, blend: bool) -> Pos;
    /// All channels at once without blending (`count >= 4` samples of as many outputs
    /// as inputs), where there is a kernel for that.
    #[allow(unused_variables)]
    fn fast_many(
        k: &KernelRef<'_, Self>,
        src: &[Vec<Self>],
        out: &mut [Vec<Self>],
        count: usize,
        pos: Pos,
    ) -> Option<Pos> {
        None
    }
}

impl FastRun for f64 {
    #[inline]
    fn fast(k: &KernelRef<'_, f64>, src: &[f64], out: &mut [f64], pos: Pos, blend: bool) -> Pos {
        #[cfg(target_arch = "x86_64")]
        {
            run_x86!(k, src, out, pos, blend, f64_sse, f64_avx, f64_fma)
        }
        #[cfg(target_arch = "aarch64")]
        {
            match (k.0.order, blend) {
                (SumOrder::Neon, false) => neon::run_f64::<true>(k.0, src, out, pos),
                (SumOrder::NeonUnfused, false) => neon::run_f64::<false>(k.0, src, out, pos),
                (SumOrder::Neon, true) => neon::blend_f64::<true>(k.0, src, out, pos),
                (SumOrder::NeonUnfused, true) => neon::blend_f64::<false>(k.0, src, out, pos),
                _ => run_portable(k, src, out, pos, blend),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            run_portable(k, src, out, pos, blend)
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn fast_many(
        k: &KernelRef<'_, f64>,
        src: &[Vec<f64>],
        out: &mut [Vec<f64>],
        count: usize,
        pos: Pos,
    ) -> Option<Pos> {
        run_many_x86!(k, src, out, count, pos, f64_sse_all, f64_avx_all, f64_fma_all)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn fast_many(
        k: &KernelRef<'_, f64>,
        src: &[Vec<f64>],
        out: &mut [Vec<f64>],
        count: usize,
        pos: Pos,
    ) -> Option<Pos> {
        match k.0.order {
            SumOrder::Neon => Some(neon::all_f64::<true>(k.0, src, out, count, pos)),
            SumOrder::NeonUnfused => Some(neon::all_f64::<false>(k.0, src, out, count, pos)),
            _ => None,
        }
    }
}

impl FastRun for f32 {
    #[inline]
    fn fast(k: &KernelRef<'_, f32>, src: &[f32], out: &mut [f32], pos: Pos, blend: bool) -> Pos {
        #[cfg(target_arch = "x86_64")]
        {
            run_x86!(k, src, out, pos, blend, f32_sse, f32_avx, f32_fma)
        }
        #[cfg(target_arch = "aarch64")]
        {
            match (k.0.order, blend) {
                (SumOrder::Neon, false) => neon::run_f32::<true>(k.0, src, out, pos),
                (SumOrder::NeonUnfused, false) => neon::run_f32::<false>(k.0, src, out, pos),
                (SumOrder::Neon, true) => neon::blend_f32::<true>(k.0, src, out, pos),
                (SumOrder::NeonUnfused, true) => neon::blend_f32::<false>(k.0, src, out, pos),
                _ => run_portable(k, src, out, pos, blend),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            run_portable(k, src, out, pos, blend)
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn fast_many(
        k: &KernelRef<'_, f32>,
        src: &[Vec<f32>],
        out: &mut [Vec<f32>],
        count: usize,
        pos: Pos,
    ) -> Option<Pos> {
        run_many_x86!(k, src, out, count, pos, f32_sse_all, f32_avx_all, f32_fma_all)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn fast_many(
        k: &KernelRef<'_, f32>,
        src: &[Vec<f32>],
        out: &mut [Vec<f32>],
        count: usize,
        pos: Pos,
    ) -> Option<Pos> {
        match k.0.order {
            SumOrder::Neon => Some(neon::all_f32::<true>(k.0, src, out, count, pos)),
            SumOrder::NeonUnfused => Some(neon::all_f32::<false>(k.0, src, out, count, pos)),
            _ => None,
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    //! The NEON orders with one filter, four output samples at a time. Each output
    //! keeps its own accumulator, fed in the order of
    //! [`neon_dot_f32`](super::neon_dot_f32) / [`neon_dot_f64`](super::neon_dot_f64), so
    //! the result has the same bits; only the four dependency chains overlap.
    use super::{Kernel, Pos};
    use core::arch::aarch64::*;

    /// `(a0 + a1) + (a2 + a3)`.
    #[inline(always)]
    fn reduce(a: float32x4_t) -> f32 {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe { vpadds_f32(vget_low_f32(vpaddq_f32(a, a))) }
    }

    /// Four outputs of `C` channels of 16 bits (see `all_i16`).
    ///
    /// # Safety
    /// `taps` samples at `x[c] + at[j]` and coefficients at `f[j]`, room for four samples
    /// at `y[c]`.
    #[inline(always)]
    unsafe fn i16_group<const C: usize>(
        x: [*const i16; C],
        at: [usize; 4],
        f: [*const i16; 4],
        taps: usize,
        y: [*mut i16; C],
    ) {
        // SAFETY: NEON is part of the AArch64 baseline; every load ends at or before `taps`.
        unsafe {
            let mut a = [[vdupq_n_s32(0); 4]; C];
            let mut i = 0;
            while i + 8 <= taps {
                for j in 0..4 {
                    let cf = vld1q_s16(f[j].add(i));
                    for c in 0..C {
                        let s = vld1q_s16(x[c].add(at[j] + i));
                        a[c][j] = vmlal_high_s16(vmlal_s16(a[c][j], vget_low_s16(s), vget_low_s16(cf)), s, cf);
                    }
                }
                i += 8;
            }
            if i + 4 <= taps {
                for j in 0..4 {
                    let cf = vld1_s16(f[j].add(i));
                    for c in 0..C {
                        a[c][j] = vmlal_s16(a[c][j], vld1_s16(x[c].add(at[j] + i)), cf);
                    }
                }
                i += 4;
            }
            for c in 0..C {
                let [a0, a1, a2, a3] = a[c];
                let mut v = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                if i < taps {
                    v = vaddq_s32(v, vld1q_s32(super::rest_i16(x[c], at, f, taps).as_ptr()));
                }
                vst1_s16(y[c], vqshrn_n_s32::<15>(vaddq_s32(v, vdupq_n_s32(1 << 14))));
            }
        }
    }

    /// All channels of a stream of 16-bit samples without blending.
    pub(super) fn i16_all(k: &Kernel<i16>, src: &[Vec<i16>], out: &mut [Vec<i16>], count: usize, pos: Pos) -> Pos {
        all_i16!(k, src, out, count, pos, i16_group)
    }

    /// `FUSED` says how the C code after the kernel adds the taps the kernel leaves.
    pub(super) fn run_f32<const FUSED: bool>(k: &Kernel<f32>, src: &[f32], out: &mut [f32], mut pos: Pos) -> Pos {
        let (taps, alloc) = (k.taps, k.alloc);
        // as `neon_dot_f32`: by eight, or one vector of four for short filters
        let vec = if taps >= 8 { taps & !7 } else { taps & !3 };
        let mut quads = out.chunks_exact_mut(4);
        for q in &mut quads {
            let mut x: [&[f32]; 4] = [&[]; 4];
            let mut c: [&[f32]; 4] = [&[]; 4];
            for j in 0..4 {
                // each from the first: stepping one to the next is a chain
                let p = if j == 0 { pos } else { k.ahead(pos, j) };
                let row = p.index as usize * alloc;
                x[j] = &src[p.sample..p.sample + taps];
                c[j] = &k.bank[row..row + taps];
            }
            pos = k.ahead(pos, 4);
            // SAFETY: every slice holds `taps >= vec` floats and `i + 4 <= vec`.
            unsafe {
                let mut acc = [vdupq_n_f32(0.0); 4];
                let mut i = 0;
                while i < vec {
                    for j in 0..4 {
                        acc[j] = vfmaq_f32(acc[j], vld1q_f32(x[j].as_ptr().add(i)), vld1q_f32(c[j].as_ptr().add(i)));
                    }
                    i += 4;
                }
                let mut r = [0.0f32; 4];
                for j in 0..4 {
                    let mut v = reduce(acc[j]);
                    for i in vec..taps {
                        let (s, f) = (*x[j].get_unchecked(i), *c[j].get_unchecked(i));
                        v = if FUSED { s.mul_add(f, v) } else { v + s * f };
                    }
                    r[j] = v;
                }
                q.copy_from_slice(&r);
            }
        }
        // the last outputs, fewer than four
        super::run_portable(&super::KernelRef::<f32>(k), src, quads.into_remainder(), pos, false)
    }

    /// [`SumOrder::Neon`] / [`SumOrder::NeonUnfused`](super::SumOrder::NeonUnfused) for
    /// `f64` with one filter: the accumulators of the even and of the odd taps are the
    /// two lanes of a vector (see [`neon_dot_f64`](super::neon_dot_f64)).
    pub(super) fn run_f64<const FUSED: bool>(k: &Kernel<f64>, src: &[f64], out: &mut [f64], mut pos: Pos) -> Pos {
        let (taps, alloc) = (k.taps, k.alloc);
        let pairs = taps & !1;
        // four at a time, as `run_f32`
        let mut quads = out.chunks_exact_mut(4);
        for q in &mut quads {
            let mut x: [&[f64]; 4] = [&[]; 4];
            let mut c: [&[f64]; 4] = [&[]; 4];
            for j in 0..4 {
                // each from the first: stepping one to the next is a chain
                let p = if j == 0 { pos } else { k.ahead(pos, j) };
                let row = p.index as usize * alloc;
                x[j] = &src[p.sample..p.sample + taps];
                c[j] = &k.bank[row..row + taps];
            }
            pos = k.ahead(pos, 4);
            // SAFETY: NEON is part of the AArch64 baseline; every slice holds `taps`
            // values and `i + 2 <= pairs <= taps`.
            unsafe {
                let mut acc = [vdupq_n_f64(0.0); 4];
                let mut i = 0;
                while i < pairs {
                    for j in 0..4 {
                        let (s, f) = (vld1q_f64(x[j].as_ptr().add(i)), vld1q_f64(c[j].as_ptr().add(i)));
                        acc[j] = if FUSED { vfmaq_f64(acc[j], s, f) } else { vaddq_f64(acc[j], vmulq_f64(s, f)) };
                    }
                    i += 2;
                }
                let mut r = [0.0f64; 4];
                for j in 0..4 {
                    let (mut v, v2) = (vgetq_lane_f64::<0>(acc[j]), vgetq_lane_f64::<1>(acc[j]));
                    if pairs < taps {
                        let (s, f) = (*x[j].get_unchecked(pairs), *c[j].get_unchecked(pairs));
                        v = if FUSED { s.mul_add(f, v) } else { v + s * f };
                    }
                    r[j] = v + v2;
                }
                q.copy_from_slice(&r);
            }
        }
        super::run_portable(&super::KernelRef::<f64>(k), src, quads.into_remainder(), pos, false)
    }

    /// The NEON orders with two filters blended (what [`SwrSample::dot2`](super::SwrSample)
    /// defines for them): both sums are chains of one addition per tap, so four
    /// outputs are computed side by side, each with its own two chains.
    macro_rules! blend {
        ($name:ident, $t:ty) => {
            pub(super) fn $name<const FUSED: bool>(k: &Kernel<$t>, src: &[$t], out: &mut [$t], mut pos: Pos) -> Pos {
                let (taps, alloc) = (k.taps, k.alloc);
                let inv = 1.0 / k.src_incr as f64;
                let mut quads = out.chunks_exact_mut(4);
                for q in &mut quads {
                    let mut x: [&[$t]; 4] = [&[]; 4];
                    let mut c: [&[$t]; 4] = [&[]; 4];
                    let mut d: [&[$t]; 4] = [&[]; 4];
                    let mut frac = [0i64; 4];
                    for j in 0..4 {
                        let p = if j == 0 { pos } else { k.ahead(pos, j) };
                        let row = p.index as usize * alloc;
                        x[j] = &src[p.sample..p.sample + taps];
                        c[j] = &k.bank[row..row + taps];
                        d[j] = &k.bank[row + alloc..row + alloc + taps];
                        frac[j] = p.frac;
                    }
                    pos = k.ahead(pos, 4);
                    let (mut v, mut v2) = ([0.0 as $t; 4], [0.0 as $t; 4]);
                    for i in 0..taps {
                        for j in 0..4 {
                            // SAFETY: every slice holds `taps` values.
                            let (s, a, b) =
                                unsafe { (*x[j].get_unchecked(i), *c[j].get_unchecked(i), *d[j].get_unchecked(i)) };
                            if FUSED {
                                v[j] = s.mul_add(a, v[j]);
                                v2[j] = s.mul_add(b, v2[j]);
                            } else {
                                v[j] += s * a;
                                v2[j] += s * b;
                            }
                        }
                    }
                    for j in 0..4 {
                        let (lo, step) = (v[j] as f64, ((v2[j] - v[j]) as f64) * inv);
                        q[j] = if FUSED {
                            step.mul_add(frac[j] as f64, lo) as $t
                        } else {
                            (lo + step * frac[j] as f64) as $t
                        };
                    }
                }
                super::run_portable(&super::KernelRef::<$t>(k), src, quads.into_remainder(), pos, true)
            }
        };
    }
    blend!(blend_f32, f32);
    blend!(blend_f64, f64);

    /// The taps [`run_f32`] sums in vectors.
    #[inline(always)]
    fn vec_f32(taps: usize) -> usize {
        if taps >= 8 {
            taps & !7
        } else {
            taps & !3
        }
    }
    #[inline(always)]
    unsafe fn step_f32<const FUSED: bool>(a: float32x4_t, s: float32x4_t, f: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe { vfmaq_f32(a, s, f) }
    }
    /// The sums of four outputs of one channel from their accumulators, with the taps from
    /// `vec` on: the operations of [`run_f32`], the four outputs in the lanes of a vector.
    ///
    /// # Safety
    /// `taps` values at `x + at[j]` and at `f[j]`.
    #[inline(always)]
    unsafe fn end_f32<const FUSED: bool>(
        a: [float32x4_t; 4],
        x: *const f32,
        at: [usize; 4],
        f: [*const f32; 4],
        vec: usize,
        taps: usize,
    ) -> [f32; 4] {
        // SAFETY: NEON is part of the AArch64 baseline; the caller's for the pointers.
        unsafe {
            let mut v = vpaddq_f32(vpaddq_f32(a[0], a[1]), vpaddq_f32(a[2], a[3]));
            let add = |v, s, c| if FUSED { vfmaq_f32(v, s, c) } else { vaddq_f32(v, vmulq_f32(s, c)) };
            let mut i = vec;
            if i + 4 <= taps {
                let s = turn([0, 1, 2, 3].map(|j| vld1q_f32(x.add(at[j] + i))));
                let c = turn([0, 1, 2, 3].map(|j| vld1q_f32(f[j].add(i))));
                for l in 0..4 {
                    v = add(v, s[l], c[l]);
                }
                i += 4;
            }
            while i < taps {
                let s: [f32; 4] = core::array::from_fn(|j| *x.add(at[j] + i));
                let c: [f32; 4] = core::array::from_fn(|j| *f[j].add(i));
                v = add(v, vld1q_f32(s.as_ptr()), vld1q_f32(c.as_ptr()));
                i += 1;
            }
            let mut r = [0.0; 4];
            vst1q_f32(r.as_mut_ptr(), v);
            r
        }
    }

    /// Rows to columns.
    #[inline(always)]
    fn turn(a: [float32x4_t; 4]) -> [float32x4_t; 4] {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe {
            let (p, q) = (vtrnq_f32(a[0], a[1]), vtrnq_f32(a[2], a[3]));
            let lo = |a, b| vcombine_f32(vget_low_f32(a), vget_low_f32(b));
            let hi = |a, b| vcombine_f32(vget_high_f32(a), vget_high_f32(b));
            [lo(p.0, q.0), lo(p.1, q.1), hi(p.0, q.0), hi(p.1, q.1)]
        }
    }

    /// The taps [`run_f64`] sums in vectors.
    #[inline(always)]
    fn vec_f64(taps: usize) -> usize {
        taps & !1
    }
    #[inline(always)]
    unsafe fn step_f64<const FUSED: bool>(a: float64x2_t, s: float64x2_t, f: float64x2_t) -> float64x2_t {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe {
            if FUSED {
                vfmaq_f64(a, s, f)
            } else {
                vaddq_f64(a, vmulq_f64(s, f))
            }
        }
    }
    /// [`end_f32`] for `f64`.
    ///
    /// # Safety
    /// `taps` values at `x + at[j]` and at `f[j]`.
    #[inline(always)]
    unsafe fn end_f64<const FUSED: bool>(
        a: [float64x2_t; 4],
        x: *const f64,
        at: [usize; 4],
        f: [*const f64; 4],
        vec: usize,
        taps: usize,
    ) -> [f64; 4] {
        core::array::from_fn(|j| {
            // SAFETY: NEON is part of the AArch64 baseline; the caller's for the pointers.
            unsafe {
                let (mut v, v2) = (vgetq_lane_f64::<0>(a[j]), vgetq_lane_f64::<1>(a[j]));
                if vec < taps {
                    let (s, c) = (*x.add(at[j] + vec), *f[j].add(vec));
                    v = if FUSED { s.mul_add(c, v) } else { v + s * c };
                }
                v + v2
            }
        })
    }

    /// Channels together: they share the positions and the rows of coefficients, so a
    /// row is loaded once for all of them, and the bank is walked once and not once per
    /// channel. Each output of each channel is the sum [`run_f32`] / [`run_f64`] forms.
    macro_rules! many {
        ($many:ident, $all:ident, $t:ty, $w:literal, $vec:ident, $zero:ident, $load:ident, $step:ident, $end:ident) => {
            /// `count` outputs of `C` channels, four outputs at a time.
            ///
            /// # Safety
            /// Every pointer of `y` must be valid for writing `count` values (which
            /// need not be initialised: all of them are written). `count >= 4`.
            unsafe fn $many<const FUSED: bool, const C: usize>(
                k: &Kernel<$t>,
                src: [&[$t]; C],
                y: [*mut $t; C],
                count: usize,
                pos: Pos,
            ) -> Pos {
                const P: usize = 4;
                let (taps, alloc) = (k.taps, k.alloc);
                let vec = $vec(taps);
                assert!(C >= 1 && count >= P);
                assert!(taps <= alloc && pos.index >= 0 && pos.index < k.phases);
                assert!(k.bank.len() >= k.phases as usize * alloc);
                assert!(src.iter().all(|s| s.len() >= taps));
                let last = src.iter().map(|s| s.len()).min().unwrap_or(0) - taps;
                let groups = count / P;
                let left = count - groups * P;
                let bank = k.bank.as_ptr();
                let x: [*const $t; C] = core::array::from_fn(|c| src[c].as_ptr());
                // The outputs left after the last whole group are computed as the end
                // of one more group, which begins `left` outputs after the last one
                // and so repeats some of its outputs.
                let (mut p, mut start) = (pos, pos);
                for g in 0..groups + (left != 0) as usize {
                    let (p0, o) = if g < groups { (p, g * P) } else { (k.ahead(start, left), count - P) };
                    let (mut at, mut f) = ([0usize; P], [bank; P]);
                    for j in 0..P {
                        let pj = if j == 0 { p0 } else { k.ahead(p0, j) };
                        // SAFETY: a phase below `phases` has its row inside the bank.
                        (at[j], f[j]) = (pj.sample, unsafe { bank.add(pj.index as usize * alloc) });
                    }
                    if g < groups {
                        start = p;
                        p = k.ahead(p, P);
                    }
                    // the windows start in order: the last one bounds them all
                    assert!(at[P - 1] <= last);
                    // SAFETY: NEON is part of the AArch64 baseline. By the assertions
                    // every window has `taps` samples at `x[c] + at[j]` and every row
                    // `taps` coefficients at `f[j]`; `i + $w <= vec <= taps`. The
                    // stores go to `o + j < count`.
                    unsafe {
                        let mut a = [[$zero(0.0); P]; C];
                        let mut i = 0;
                        while i < vec {
                            for j in 0..P {
                                let cf = $load(f[j].add(i));
                                for c in 0..C {
                                    a[c][j] = $step::<FUSED>(a[c][j], $load(x[c].add(at[j] + i)), cf);
                                }
                            }
                            i += $w;
                        }
                        for c in 0..C {
                            let r = $end::<FUSED>(a[c], x[c], at, f, vec, taps);
                            core::ptr::copy_nonoverlapping(r.as_ptr(), y[c].add(o), P);
                        }
                    }
                }
                if left != 0 {
                    p = k.ahead(p, left);
                }
                p
            }

            /// All channels of a stream without blending, `count >= 4` outputs
            /// appended to each: four channels at a time, then two, then one.
            pub(super) fn $all<const FUSED: bool>(
                k: &Kernel<$t>,
                src: &[Vec<$t>],
                out: &mut [Vec<$t>],
                count: usize,
                pos: Pos,
            ) -> Pos {
                assert!(src.len() == out.len() && count >= 4);
                // the kernels write every one of the `count` values they append
                out.iter_mut().for_each(|o| o.reserve(count));
                let (mut at, mut end) = (0, pos);
                while at < out.len() {
                    let n = match out.len() - at {
                        1 => 1,
                        2 | 3 => 2,
                        _ => 4,
                    };
                    let s = &src[at..at + n];
                    // SAFETY: the end of the vector is inside its allocation.
                    let mut y = |c: usize| unsafe {
                        let o = &mut out[at + c];
                        o.as_mut_ptr().add(o.len())
                    };
                    // SAFETY: each pointer has room for `count >= 4` values, reserved
                    // above.
                    end = unsafe {
                        match n {
                            1 => $many::<FUSED, 1>(k, [&s[0]], [y(0)], count, pos),
                            2 => $many::<FUSED, 2>(k, [&s[0], &s[1]], [y(0), y(1)], count, pos),
                            _ => {
                                $many::<FUSED, 4>(k, [&s[0], &s[1], &s[2], &s[3]], [y(0), y(1), y(2), y(3)], count, pos)
                            }
                        }
                    };
                    at += n;
                }
                for o in out.iter_mut() {
                    // SAFETY: written in full by the kernel of its bundle.
                    unsafe { o.set_len(o.len() + count) };
                }
                end
            }
        };
    }
    many!(many_f32, all_f32, f32, 4, vec_f32, vdupq_n_f32, vld1q_f32, step_f32, end_f32);
    many!(many_f64, all_f64, f64, 2, vec_f64, vdupq_n_f64, vld1q_f64, step_f64, end_f64);
}

// ---------------------------------------------------------------------------------------
// the streaming converter
// ---------------------------------------------------------------------------------------

/// Streaming multi-channel sample-rate converter with swresample's behaviour, working
/// on samples of type `T` (`i16`, `f32` or `f64`). See the [module docs](self).
pub struct SwrResampler<T: SwrSample> {
    in_rate: u32,
    out_rate: u32,
    k: Kernel<T::Coef>,
    blend_allowed: bool,
    /// Phase of the next output; negative until the stream has started.
    index: i64,
    frac: i64,
    started: bool,
    flushed: bool,
    /// Per channel: the input not yet consumed. Once started, `buf[c][0]` is the first
    /// sample under the filter of the next output.
    buf: Vec<Vec<T>>,
    n_out: i64,
    /// Step per output sample without compensation, and of the finer grid used with it.
    ideal: (i64, i64),
    /// Compensation at work: extra output samples (negative: fewer), over how many
    /// output samples they are spread, and how many of those are still to come.
    comp: Option<(i64, i64, i64)>,
    comp_done: f64,
}

impl<T: SwrSample> SwrResampler<T> {
    /// A converter from `in_rate` to `out_rate` for `channels` channels, summing in
    /// the order of ffmpeg on this CPU.
    pub fn new(in_rate: u32, out_rate: u32, channels: usize, cfg: &SwrConfig) -> Result<Self> {
        Self::with_order(in_rate, out_rate, channels, cfg, SumOrder::host())
    }

    /// [`SwrResampler::new`] with an explicit summation order.
    pub fn with_order(in_rate: u32, out_rate: u32, channels: usize, cfg: &SwrConfig, order: SumOrder) -> Result<Self> {
        if in_rate == 0 || out_rate == 0 {
            return Err(Error::arg("resampler: sample rates must be positive"));
        }
        if channels == 0 || channels > 1024 {
            return Err(Error::arg("resampler: unsupported channel count"));
        }
        if cfg.phase_shift > 24 {
            return Err(Error::arg("resampler: phase_shift must be between 0 and 24"));
        }
        let cutoff = if cfg.cutoff != 0.0 { cfg.cutoff } else { 0.97 };
        let factor = (out_rate as f64 * cutoff / in_rate as f64).min(1.0);
        if !(factor > 0.0) || cfg.filter_size as f64 / factor > (i32::MAX / 256) as f64 {
            return Err(Error::arg("resampler: filter length too large"));
        }
        let mut phases = 1i64 << cfg.phase_shift;
        let mut taps = ((cfg.filter_size as f64 / factor).ceil() as i64).max(1);
        if taps > 1 {
            taps = (taps + 1) & !1;
        }
        if cfg.exact_rational {
            let exact = out_rate as i64 / gcd(out_rate as i64, in_rate as i64);
            if exact <= phases {
                phases = exact;
            }
        }
        let taps = taps as usize;
        let alloc = (taps + 7) & !7;
        let np = phases as usize;
        if (np + 1).saturating_mul(alloc) > 1 << 28 {
            return Err(Error::arg("resampler: filter bank too large (lower phase_shift or filter_size)"));
        }
        let (tab, norm) = prototype(taps, np, factor, cfg.filter_type, cfg.kaiser_beta, order.contracted());
        let mut bank = vec![T::Coef::default(); (np + 1) * alloc];
        for (ph, row) in tab.iter().enumerate() {
            for (i, v) in row.iter().enumerate() {
                let c = T::coef(*v, norm);
                bank[ph * alloc + i] = c;
                if np % 2 == 0 {
                    // the second half of the phases mirrors the first
                    bank[(np - ph) * alloc + taps - 1 - i] = c;
                }
            }
        }
        // one more row: phase 0 one tap later
        let last = bank[alloc - 1];
        bank.copy_within(0..alloc - 1, np * alloc + 1);
        bank[np * alloc] = last;

        let (mut src_incr, mut dst_incr, exact) =
            reduce(out_rate as i64, in_rate as i64 * phases, (i32::MAX / 2) as i64);
        if !exact {
            return Err(Error::arg(format!("resampler: cannot convert {in_rate} Hz to {out_rate} Hz exactly")));
        }
        while dst_incr < (1 << 20) && src_incr < (1 << 20) {
            dst_incr *= 2;
            src_incr *= 2;
        }
        Ok(SwrResampler {
            in_rate,
            out_rate,
            k: Kernel {
                bank: Bank::new(&bank),
                alloc,
                taps,
                phases,
                src_incr,
                dst_incr,
                dst_incr_mod: dst_incr % src_incr,
                steps: [1, 2, 3, 4].map(|n| Step::of(n, dst_incr, src_incr, phases)),
                order,
            },
            blend_allowed: cfg.linear_interp,
            index: -phases * ((taps as i64 - 1) / 2),
            frac: 0,
            started: false,
            flushed: false,
            buf: vec![Vec::new(); channels],
            n_out: 0,
            ideal: (src_incr, dst_incr),
            comp: None,
            comp_done: 0.0,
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
    /// Filter taps per output sample.
    pub fn taps(&self) -> usize {
        self.k.taps
    }
    /// Number of filter phases.
    pub fn phases(&self) -> usize {
        self.k.phases as usize
    }
    /// True when neighbouring phases are blended (the ratio does not fit the phases).
    pub fn blends(&self) -> bool {
        self.blend_allowed && self.k.dst_incr_mod != 0
    }
    /// Stretch (`extra > 0`) or squeeze the next `distance` output samples so that they
    /// cover the input `distance - extra` of them would cover otherwise. Replaces a
    /// compensation that is still at work.
    pub fn compensate(&mut self, extra: i64, distance: i64) {
        self.comp = (extra != 0 && distance > 0 && extra < distance).then_some((extra, distance, distance));
        let (src, dst) = self.ideal;
        let step = match self.comp {
            Some((extra, distance, _)) => dst - (dst as i128 * extra as i128 / distance as i128) as i64,
            None => dst,
        };
        self.set_step(src, step.max(1));
    }

    /// Output samples added (or, negative, saved) by [`SwrResampler::compensate`] so far.
    pub fn compensated(&self) -> f64 {
        self.comp_done
    }

    fn set_step(&mut self, src: i64, dst: i64) {
        let k = &mut self.k;
        k.dst_incr = dst;
        k.dst_incr_mod = dst % src;
        k.steps = [1, 2, 3, 4].map(|n| Step::of(n, dst, src, k.phases));
    }

    /// Output samples produced so far.
    pub fn output_count(&self) -> i64 {
        self.n_out
    }

    /// Feed one block (`input[channel][sample]`) and return whatever output is ready:
    /// what one `swr_convert` call returns for the same input.
    pub fn process(&mut self, input: &[Vec<T>]) -> Vec<Vec<T>> {
        let n = input.first().map_or(0, |c| c.len());
        self.process_with(n, |c, dst| match input.get(c) {
            Some(i) => dst.extend_from_slice(&i[..n.min(i.len())]),
            None => {}
        })
    }

    /// [`SwrResampler::process`] for input that is converted on the way in: `fill`
    /// appends the `n` samples of channel `c` to the buffer it is given (fewer are
    /// padded with silence).
    pub fn process_with(&mut self, n: usize, mut fill: impl FnMut(usize, &mut Vec<T>)) -> Vec<Vec<T>> {
        if self.flushed {
            return vec![Vec::new(); self.buf.len()];
        }
        for (c, b) in self.buf.iter_mut().enumerate() {
            let want = b.len() + n;
            b.reserve(n);
            fill(c, b);
            b.resize(want, T::default());
        }
        self.generate()
    }

    /// [`SwrResampler::process_with`] for several blocks in a row (`fill` appends the
    /// samples of all of them): the outputs of every block, one after another, and
    /// how many each block gave (blocks without output are left out). The same
    /// samples as one call per block, without a buffer per block.
    pub fn process_blocks_with(
        &mut self,
        blocks: &[u32],
        mut fill: impl FnMut(usize, &mut Vec<T>),
    ) -> (Vec<Vec<T>>, Vec<u32>) {
        let ch = self.buf.len();
        let mut out = vec![Vec::new(); ch];
        let mut lens = Vec::with_capacity(blocks.len());
        if self.flushed {
            return (out, lens);
        }
        let n: usize = blocks.iter().map(|b| *b as usize).sum();
        let mut have = self.buf[0].len();
        for (c, b) in self.buf.iter_mut().enumerate() {
            let want = b.len() + n;
            b.reserve(n);
            fill(c, b);
            b.resize(want, T::default());
        }
        // room for all of it at once (a few more than the ratio gives)
        let room = (n as u128 * self.out_rate as u128 / self.in_rate.max(1) as u128) as usize + blocks.len() + 8;
        out.iter_mut().for_each(|o| o.reserve(room));
        // With much to do the blocks are only divided into runs here, and then the channels
        // among the threads, each for all runs. (While compensating the step changes on
        // the way. On x86-64 it does not pay: with two cores of two threads each, AC-3 to
        // 16 kHz took 6 to 7 % longer, on four cores of a Neoverse-N2 12 % less.)
        let share = (cfg!(target_arch = "aarch64") || cfg!(test))
            && ch > SHARE
            && self.comp.is_none()
            && room * self.k.taps * SHARE >= WORTH
            && rayon::current_num_threads() > 1;
        let mut runs = Vec::new();
        let mut base = 0;
        for len in blocks {
            have += *len as usize;
            if !self.started {
                if have < self.k.taps + 1 {
                    continue;
                }
                let before = self.buf[0].len();
                self.start();
                have += self.buf[0].len() - before;
            }
            let count = if share {
                let run = self.next_run(have, base, usize::MAX);
                if run.count != 0 {
                    self.move_to(run.count, self.k.after(run.pos, run.count), &mut base);
                    runs.push(run);
                }
                run.count
            } else {
                self.generate_part(have, &mut base, &mut out)
            };
            if count != 0 {
                lens.push(count as u32);
            }
        }
        if !runs.is_empty() {
            let k = KernelRef::<T>(&self.k);
            out.par_chunks_mut(SHARE).zip(self.buf.par_chunks(SHARE)).for_each(|(out, buf)| {
                for run in &runs {
                    let end = T::run_many(&k, buf, out, run.count, run.pos, run.blend);
                    debug_assert_eq!(end, self.k.after(run.pos, run.count));
                }
            });
        }
        for b in self.buf.iter_mut() {
            b.drain(..base.min(b.len()));
        }
        (out, lens)
    }

    /// Signal the end of the input and return the remaining output.
    pub fn flush(&mut self) -> Vec<Vec<T>> {
        if self.flushed {
            return vec![Vec::new(); self.buf.len()];
        }
        self.flushed = true;
        let have = self.buf[0].len();
        let mirror = (have.min(self.k.taps) + 1) / 2;
        for b in self.buf.iter_mut() {
            for j in 0..mirror {
                let v = b[have - j - 1];
                b.push(v);
            }
        }
        self.generate()
    }

    /// Build the history before the stream by mirroring around the first sample and
    /// move to the window of the first output.
    fn start(&mut self) {
        let taps = self.k.taps;
        let mut first = taps as i64;
        while self.index < 0 {
            first -= 1;
            self.index += self.k.phases;
        }
        let first = first as usize; // of the stream that begins with `taps` mirrored samples
        for b in self.buf.iter_mut() {
            let head: Vec<T> = (1..=taps - first).rev().map(|n| b[n]).collect();
            b.splice(0..0, head);
        }
        self.started = true;
    }

    fn generate(&mut self) -> Vec<Vec<T>> {
        let ch = self.buf.len();
        let mut out = vec![Vec::new(); ch];
        if !self.started {
            if self.buf[0].len() < self.k.taps + 1 {
                return out;
            }
            self.start();
        }
        let mut base = 0;
        self.generate_part(self.buf[0].len(), &mut base, &mut out);
        for b in self.buf.iter_mut() {
            b.drain(..base.min(b.len()));
        }
        out
    }

    /// Append to `out` the outputs whose filter window lies inside the first `have`
    /// samples of the buffer, of which the first `base` are behind the position
    /// already (`base` moves on to the samples these outputs leave behind; the caller
    /// removes them). Returns their number.
    fn generate_part(&mut self, have: usize, base: &mut usize, out: &mut [Vec<T>]) -> usize {
        let mut total = 0;
        while let Some((extra, distance, left)) = self.comp {
            let n = self.generate_run(have, base, out, left as usize);
            total += n;
            self.comp_done += n as f64 * extra as f64 / distance as f64;
            if (n as i64) < left {
                self.comp = Some((extra, distance, left - n as i64));
                return total;
            }
            self.compensate(0, 0);
        }
        total + self.generate_run(have, base, out, usize::MAX)
    }

    /// The outputs whose window lies inside the first `have` samples, `most` at most, all
    /// with the same step.
    fn next_run(&self, have: usize, base: usize, most: usize) -> Run {
        let k = &self.k;
        let end_index = (1 + have as i64 - base as i64 - k.taps as i64) * k.phases;
        let delta = (end_index - self.index) as i128 * k.src_incr as i128 - self.frac as i128;
        let count = ((delta + k.dst_incr as i128 - 1) / k.dst_incr as i128).max(0) as usize;
        let mut pos = Pos { sample: base, index: self.index, frac: self.frac };
        while pos.index >= k.phases {
            pos.sample += 1;
            pos.index -= k.phases;
        }
        Run { count: count.min(most), pos, blend: self.blend_allowed && (self.frac != 0 || k.dst_incr_mod != 0) }
    }

    /// `count` outputs are done, the next one is at `end`.
    fn move_to(&mut self, count: usize, end: Pos, base: &mut usize) {
        self.index = end.index;
        self.frac = end.frac;
        self.n_out += count as i64;
        *base = end.sample;
    }

    /// [`Self::generate_part`] for at most `most` outputs, all with the same step.
    fn generate_run(&mut self, have: usize, base: &mut usize, out: &mut [Vec<T>], most: usize) -> usize {
        let Run { count, pos, blend } = self.next_run(have, *base, most);
        if count == 0 {
            return 0;
        }
        let k = &self.k;
        let kr = KernelRef::<T>(k);
        let end = if self.buf.len() > 1 && count * k.taps >= 1 << 20 {
            out.par_iter_mut().zip(self.buf.par_iter()).for_each(|(o, b)| {
                let (o, b) = (std::slice::from_mut(o), std::slice::from_ref(b));
                T::run_many(&kr, b, o, count, pos, blend);
            });
            k.after(pos, count)
        } else {
            T::run_many(&kr, &self.buf, out, count, pos, blend)
        };
        self.move_to(count, end, base);
        count
    }
}

impl<T: SwrSample> Clone for KernelRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: SwrSample> Copy for KernelRef<'_, T> {}

/// One-shot conversion of a whole signal.
pub fn swr_resample_all<T: SwrSample>(
    input: &[Vec<T>],
    in_rate: u32,
    out_rate: u32,
    cfg: &SwrConfig,
) -> Result<Vec<Vec<T>>> {
    let mut r = SwrResampler::<T>::new(in_rate, out_rate, input.len().max(1), cfg)?;
    let mut out = r.process(input);
    for (o, t) in out.iter_mut().zip(r.flush()) {
        o.extend_from_slice(&t);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{noise, program};

    const ORDERS: [SumOrder; 6] = [
        SumOrder::Neon,
        SumOrder::NeonUnfused,
        SumOrder::X86 { wide: false, fused: false },
        SumOrder::X86 { wide: true, fused: false },
        SumOrder::X86 { wide: false, fused: true },
        SumOrder::X86 { wide: true, fused: true },
    ];

    fn cfg(f: impl FnOnce(&mut SwrConfig)) -> SwrConfig {
        let mut c = SwrConfig::default();
        f(&mut c);
        c
    }

    fn to_i16(x: &[f32]) -> Vec<i16> {
        x.iter().map(|v| (v * 32767.0) as i16).collect()
    }

    /// The filter of the common conversions, as swresample designs it.
    #[test]
    fn filter_dimensions() {
        let d = SwrConfig::default();
        for (a, b, taps, phases, blends) in [
            (44100u32, 48000u32, 32usize, 160usize, false),
            (48000, 44100, 36, 147, false),
            (48000, 16000, 100, 1, false),
            (48000, 8000, 198, 1, false),
            (22050, 44100, 32, 2, false),
            (44100, 192000, 32, 640, false),
            (192000, 44100, 144, 147, false),
            (96000, 48000, 66, 1, false),
            (48000, 47999, 34, 1024, true),
            (44100, 37123, 40, 1024, true),
        ] {
            let r = SwrResampler::<f32>::new(a, b, 1, &d).unwrap();
            assert_eq!((r.taps(), r.phases(), r.blends()), (taps, phases, blends), "{a}->{b}");
        }
        // without exact_rational: 2^phase_shift phases, blended
        let r = SwrResampler::<f32>::new(44100, 48000, 1, &cfg(|c| c.exact_rational = false)).unwrap();
        assert_eq!((r.taps(), r.phases(), r.blends()), (32, 1024, true));
        let r = SwrResampler::<f32>::new(44100, 48000, 1, &cfg(|c| c.phase_shift = 6)).unwrap();
        assert_eq!((r.phases(), r.blends()), (64, true));
        let r = SwrResampler::<f32>::new(44100, 48000, 1, &cfg(|c| c.linear_interp = false)).unwrap();
        assert!(!r.blends());
        let r = SwrResampler::<f64>::new(44100, 48000, 1, &cfg(|c| c.filter_size = 7)).unwrap();
        assert_eq!(r.taps(), 8, "odd sizes are rounded up");
        assert!(SwrResampler::<f32>::new(0, 48000, 1, &d).is_err());
        assert!(SwrResampler::<f32>::new(44100, 48000, 0, &d).is_err());
    }

    /// Every phase has unity gain at DC (exactly for phase 0, which is the norm).
    #[test]
    fn filters_are_normalised() {
        for (a, b) in [(44100u32, 48000u32), (48000, 44100), (48000, 16000), (48000, 47999)] {
            let r = SwrResampler::<f64>::new(a, b, 1, &SwrConfig::default()).unwrap();
            for ph in 0..=r.phases() {
                let sum: f64 = r.k.bank[ph * r.k.alloc..ph * r.k.alloc + r.k.taps].iter().sum();
                assert!((sum - 1.0).abs() < 2e-3, "{a}->{b} phase {ph}: {sum}");
            }
            let sum: f64 = r.k.bank[..r.k.taps].iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
            let r = SwrResampler::<i16>::new(a, b, 1, &SwrConfig::default()).unwrap();
            let sum: i32 = r.k.bank[..r.k.taps].iter().map(|c| *c as i32).sum();
            assert!((sum - 32768).abs() <= r.k.taps as i32 / 2, "{a}->{b}: {sum}");
        }
    }

    #[test]
    fn bessel_matches_its_series() {
        for x in [0.0, 0.1, 1.0, 3.5, 9.0, 12.0, 15.0, 30.0, 100.0f64] {
            // I0(x) = sum ((x/2)^k / k!)^2
            let (mut term, mut sum) = (1.0f64, 1.0f64);
            for k in 1..400 {
                term *= (x / 2.0) / k as f64;
                sum += term * term;
            }
            let got = bessel_i0(x);
            assert!((got / sum - 1.0).abs() < 1e-14, "I0({x}) = {got}, series {sum}");
        }
    }

    #[test]
    fn reduce_is_av_reduce() {
        assert_eq!(reduce(48000, 44100 * 160, (i32::MAX / 2) as i64), (1, 147, true));
        assert_eq!(reduce(44100, 48000 * 147, (i32::MAX / 2) as i64), (1, 160, true));
        assert_eq!(reduce(47999, 48000 * 1024, (i32::MAX / 2) as i64), (47999, 49152000, true));
        // too large for the limit: the closest fraction below it, flagged as inexact
        let (n, d, exact) = reduce(1_000_000_007, 3_000_000_019, 1 << 20);
        assert!(!exact && n <= 1 << 20 && d <= 1 << 20);
        assert!((n as f64 / d as f64 - 1_000_000_007.0 / 3_000_000_019.0).abs() < 1e-9);
    }

    /// Start and end of a stream: nothing comes out before `taps + 1` samples are in,
    /// and the counts are those of ffmpeg 8.1 for the same input lengths.
    #[test]
    fn counts_and_edges() {
        for (a, b, n, want) in [
            (44100u32, 48000u32, 23694usize, 25790usize),
            (48000, 16000, 25789, 8596),
            (48000, 8000, 25789, 4298),
            (48000, 96000, 25789, 51578),
            (44100, 192000, 23694, 103158),
            (44100, 48000, 21, 0),
            (44100, 48000, 30, 32),
            (48000, 16000, 60, 0),
        ] {
            let x = vec![noise(n as u64, n, 0.5)];
            let y = swr_resample_all(&x, a, b, &SwrConfig::default()).unwrap();
            assert_eq!(y[0].len(), want, "{a}->{b} from {n} samples");
        }
        let mut r = SwrResampler::<f32>::new(44100, 48000, 2, &SwrConfig::default()).unwrap();
        let x = vec![noise(1, 32, 0.5), noise(2, 32, 0.5)];
        assert!(r.process(&x)[0].is_empty(), "32 samples are not enough to start");
        let y = r.process(&[vec![0.1f32], vec![0.2f32]]);
        assert!(!y[0].is_empty() && y[0].len() == y[1].len());
        assert_eq!(r.output_count(), y[0].len() as i64);
        let tail = r.flush();
        assert!(!tail[0].is_empty());
        assert!(r.flush()[0].is_empty(), "flushing twice adds nothing");
    }

    /// A constant stays the constant: unity gain, and the mirrored edges do not ring.
    #[test]
    fn dc_passes_unchanged() {
        for (a, b) in [(44100u32, 48000u32), (48000, 16000), (48000, 47999), (8000, 44100)] {
            let y = swr_resample_all(&[vec![0.25f32; 4000]], a, b, &SwrConfig::default()).unwrap();
            assert!(y[0].iter().all(|v| (v - 0.25).abs() < 1e-3), "{a}->{b} f32");
            let y = swr_resample_all(&[vec![0.25f64; 4000]], a, b, &SwrConfig::default()).unwrap();
            assert!(y[0].iter().all(|v| (v - 0.25).abs() < 1e-3), "{a}->{b} f64");
            let y = swr_resample_all(&[vec![8000i16; 4000]], a, b, &SwrConfig::default()).unwrap();
            assert!(y[0].iter().all(|v| (*v as i32 - 8000).abs() <= 8), "{a}->{b} i16");
        }
    }

    fn chunked<T: SwrSample + PartialEq + std::fmt::Debug>(x: &[Vec<T>], a: u32, b: u32, c: &SwrConfig, what: &str) {
        let whole = swr_resample_all(x, a, b, c).unwrap();
        assert!(!whole[0].is_empty());
        let mut rng = crate::util::Rng::new(a as u64 + b as u64);
        let mut r = SwrResampler::<T>::new(a, b, x.len(), c).unwrap();
        let mut got = vec![Vec::new(); x.len()];
        let (n, mut at) = (x[0].len(), 0);
        while at < n {
            let len = ((rng.unit() * 3000.0) as usize).min(n - at);
            let block: Vec<Vec<T>> = x.iter().map(|p| p[at..at + len].to_vec()).collect();
            for (g, o) in got.iter_mut().zip(r.process(&block)) {
                g.extend_from_slice(&o);
            }
            at += len;
        }
        for (g, o) in got.iter_mut().zip(r.flush()) {
            g.extend_from_slice(&o);
        }
        assert!(got == whole, "{what} {a}->{b}: the output depends on how the input is cut");
    }

    #[test]
    fn output_does_not_depend_on_block_sizes() {
        let lin = cfg(|c| c.exact_rational = false);
        for (a, b) in [(44100u32, 48000u32), (48000, 44100), (48000, 16000), (48000, 47999), (22050, 44100)] {
            let n = 20011;
            let f = vec![program(1, a, n), noise(2, n, 0.8)];
            let d: Vec<Vec<f64>> = f.iter().map(|p| p.iter().map(|v| *v as f64).collect()).collect();
            let i: Vec<Vec<i16>> = f.iter().map(|p| to_i16(p)).collect();
            for c in [SwrConfig::default(), lin] {
                chunked(&f, a, b, &c, "f32");
                chunked(&d, a, b, &c, "f64");
                chunked(&i, a, b, &c, "i16");
            }
        }
    }

    /// Positions several output samples ahead against the definition: `phases` taken
    /// from `index` while it is not below it, after adding `dst_incr` in units of
    /// `1 / src_incr` phases.
    #[test]
    fn steps_are_repeated_single_steps() {
        for (a, b) in [(44100, 48000), (48000, 44100), (48000, 16000), (8000, 96000), (44100, 44099), (96000, 7350)] {
            for c in [SwrConfig::default(), SwrConfig { exact_rational: false, ..SwrConfig::default() }] {
                let r = SwrResampler::<f32>::new(a, b, 1, &c).unwrap();
                let k = &r.k;
                let (mut sample, mut index, mut frac) = (0usize, 0i64, 0i64);
                let mut p = Pos { sample, index, frac };
                for n in 0..5000 {
                    let mut next = (sample, index, frac);
                    for j in 1..=4 {
                        // `j` single steps of the definition
                        let (mut s, mut i, mut f) = (sample, index, frac);
                        for _ in 0..j {
                            f += k.dst_incr % k.src_incr;
                            i += k.dst_incr / k.src_incr;
                            if f >= k.src_incr {
                                f -= k.src_incr;
                                i += 1;
                            }
                            while i >= k.phases {
                                s += 1;
                                i -= k.phases;
                            }
                        }
                        assert_eq!(k.ahead(p, j), Pos { sample: s, index: i, frac: f }, "{a}->{b} output {n} + {j}");
                        if j == 1 {
                            next = (s, i, f);
                        }
                    }
                    (sample, index, frac) = next;
                    k.advance(&mut p);
                    assert_eq!(p, Pos { sample, index, frac });
                }
            }
        }
    }

    /// What `T::run` dispatches to (the NEON and x86 kernels) against the portable
    /// definition.
    fn fast_is_portable<T: SwrSample + PartialEq + std::fmt::Debug>(x: &[T], a: u32, b: u32, c: &SwrConfig) {
        for order in ORDERS {
            let r = SwrResampler::<T>::with_order(a, b, 1, c, order).unwrap();
            let k = &r.k;
            let room = x.len() as i64 - k.taps as i64 - 8;
            let n_out = (room as i128 * k.phases as i128 * k.src_incr as i128 / k.dst_incr as i128) as usize;
            assert!(n_out > 100);
            let kr = KernelRef::<T>(k);
            for blend in [false, true] {
                for pos in
                    [Pos { sample: 0, index: 0, frac: 0 }, Pos { sample: 3, index: k.phases / 3, frac: k.src_incr / 5 }]
                {
                    // odd lengths reach the scalar remainders
                    for n in [n_out, n_out - 1, n_out - 2, n_out - 3, 1] {
                        let (mut want, mut got) = (vec![T::default(); n], vec![T::default(); n]);
                        let end_p = run_portable(&kr, x, &mut want, pos, blend);
                        let end = T::run(&kr, x, &mut got, pos, blend);
                        assert_eq!(end, end_p, "{a}->{b} {order:?}");
                        assert!(got == want, "{a}->{b} {order:?} blend {blend}: fast path differs");
                    }
                    // every channel count: the bundles of four, two and one
                    for ch in if blend { 3..=3usize } else { 1..=9 } {
                        for n in [131, 130, 129, 128, 5, 4, 3, 2, 1] {
                            let src: Vec<Vec<T>> = (0..ch).map(|c| x[c..].to_vec()).collect();
                            let mut got = vec![vec![T::default(); 7]; ch];
                            let end = T::run_many(&kr, &src, &mut got, n, pos, blend);
                            for (c, g) in got.iter().enumerate() {
                                assert!(g[..7] == [T::default(); 7] && g.len() == 7 + n);
                                let g = &g[7..];
                                let mut want = vec![T::default(); n];
                                let end_p = run_portable(&kr, &src[c], &mut want, pos, blend);
                                assert_eq!(end, end_p, "{a}->{b} {order:?} {ch} channels");
                                assert!(
                                    *g == want[..],
                                    "{a}->{b} {order:?} blend {blend}: channel {c} of {ch}, {n} samples differ"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_paths_have_the_bits_of_the_portable_code() {
        let small = cfg(|c| c.filter_size = 6);
        let odd = cfg(|c| c.filter_size = 44);
        for (a, b) in [
            (44100u32, 48000u32),
            (48000, 44100),
            (48000, 16000),
            (8000, 48000),
            (48000, 47999),
            (24000, 48000),
            (16000, 48000),
            (44100, 96000),
        ] {
            let f = noise(a as u64, 6000, 0.9);
            let d: Vec<f64> = noise(b as u64, 6000, 0.9).iter().map(|v| *v as f64 * 1.000_000_1).collect();
            let i = to_i16(&f);
            for c in [SwrConfig::default(), small, odd] {
                fast_is_portable(&f, a, b, &c);
                fast_is_portable(&d, a, b, &c);
                fast_is_portable(&i, a, b, &c);
            }
        }
    }

    /// Several blocks in one call are the calls for each of them.
    #[test]
    fn blocks_in_one_call_are_the_calls_one_by_one() {
        fn check<T: SwrSample + std::fmt::Debug>(x: &[Vec<T>], a: u32, b: u32, c: &SwrConfig) {
            let splits: [&[u32]; 6] = [
                // enough for the channels to be shared among threads
                &[1536, 1536, 4096, 100, 9000, 1500],
                &[4096, 4096, 4096, 1000],
                &[1, 2, 3, 500, 0, 7, 4096],
                &[10, 10, 10],
                &[3000],
                &[5, 2995, 1, 1, 2000],
            ];
            for split in splits {
                let ch = x.len();
                let mut one = SwrResampler::<T>::new(a, b, ch, c).unwrap();
                let mut all = SwrResampler::<T>::new(a, b, ch, c).unwrap();
                let (mut want, mut got) = (vec![Vec::new(); ch], vec![Vec::new(); ch]);
                let mut at = 0;
                // twice over the split: a call at the start of the stream and one after it
                for round in 0..2 {
                    let mut lens = Vec::new();
                    let from = at;
                    for len in split.iter().map(|l| *l as usize) {
                        let o = one.process_with(len, |c, dst| dst.extend_from_slice(&x[c][at..at + len]));
                        at += len;
                        if !o[0].is_empty() {
                            lens.push(o[0].len() as u32);
                        }
                        want.iter_mut().zip(&o).for_each(|(w, o)| w.extend_from_slice(o));
                    }
                    let (o, l) = all.process_blocks_with(split, |c, dst| dst.extend_from_slice(&x[c][from..at]));
                    got.iter_mut().zip(&o).for_each(|(g, o)| g.extend_from_slice(o));
                    assert_eq!(l, lens, "{a}->{b} {split:?} round {round}: block lengths");
                    assert_eq!(all.output_count(), one.output_count());
                }
                want.iter_mut().zip(one.flush()).for_each(|(w, o)| w.extend(o));
                got.iter_mut().zip(all.flush()).for_each(|(g, o)| g.extend(o));
                assert!(got == want, "{a}->{b} {split:?}: samples differ");
            }
        }
        let f: Vec<Vec<f32>> = (0..5).map(|c| noise(77 + c, 40000, 0.8)).collect();
        let d: Vec<Vec<f64>> = f.iter().map(|c| c.iter().map(|v| *v as f64 * 0.999).collect()).collect();
        let i: Vec<Vec<i16>> = f.iter().map(|c| to_i16(c)).collect();
        for (a, b) in [(44100u32, 48000u32), (48000, 44100), (48000, 16000), (48000, 96000), (44100, 44099)] {
            for c in [SwrConfig::default(), cfg(|c| c.filter_size = 6)] {
                check(&f, a, b, &c);
                check(&d, a, b, &c);
                check(&i, a, b, &c);
            }
        }
    }

    /// The summation orders are different roundings of the same sum.
    #[test]
    fn orders_agree_to_rounding() {
        let x = vec![program(5, 44100, 30000)];
        let d = SwrConfig::default();
        let run = |o| {
            let mut r = SwrResampler::<f32>::with_order(44100, 48000, 1, &d, o).unwrap();
            let mut y = r.process(&x).remove(0);
            y.extend(r.flush().remove(0));
            y
        };
        let base = run(SumOrder::Neon);
        for o in ORDERS {
            let y = run(o);
            assert_eq!(y.len(), base.len());
            let worst = y.iter().zip(&base).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(worst < 2e-6, "{o:?}: {worst}");
        }
    }

    /// Other windows and the plain helpers behave.
    #[test]
    fn other_windows() {
        for ft in [FilterType::Cubic, FilterType::BlackmanNuttall, FilterType::Kaiser] {
            let c = cfg(|c| c.filter_type = ft);
            let y = swr_resample_all(&[vec![0.5f32; 3000]], 44100, 48000, &c).unwrap();
            assert!(y[0].iter().all(|v| (v - 0.5).abs() < 5e-3), "{ft:?}");
        }
        assert_eq!(gcd(48000, 44100), 300);
        assert_eq!(gcd(0, 7), 7);
    }
}
