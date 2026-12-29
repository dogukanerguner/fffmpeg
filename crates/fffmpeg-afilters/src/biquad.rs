//! Two-pole IIR filters after the Audio EQ Cookbook: `lowpass`, `highpass`, `bandpass`,
//! `bandreject`, `allpass`, `equalizer`, `bass`/`lowshelf`, `treble`/`highshelf` and the
//! raw `biquad`. Processing is transposed direct form II with `f64` state.
use crate::util::{default_layout, desc, fma32, fma64, Ctx, FrameDsp, O};
use fffmpeg_core::{AudioData, AudioFrame, Error, Filter, Options, Registry, Result, SampleFormat};
use std::f64::consts::PI;

/// Normalised biquad coefficients (`a0 == 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Coeffs {
    pub const IDENTITY: Coeffs = Coeffs { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

    /// From unnormalised coefficients.
    pub fn new(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Coeffs {
        Coeffs { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }
    /// Magnitude response at `freq` Hz.
    pub fn magnitude(&self, freq: f64, rate: f64) -> f64 {
        let w = 2.0 * PI * freq / rate;
        let (c1, s1) = (w.cos(), -w.sin());
        let (c2, s2) = ((2.0 * w).cos(), -(2.0 * w).sin());
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = self.b1 * s1 + self.b2 * s2;
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = self.a1 * s1 + self.a2 * s2;
        ((nr * nr + ni * ni) / (dr * dr + di * di)).sqrt()
    }
    /// True when both poles are inside the unit circle.
    pub fn is_stable(&self) -> bool {
        self.a2.abs() < 1.0 && self.a1.abs() < 1.0 + self.a2
    }
}

/// One biquad section (transposed direct form II).
#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    pub c: Coeffs,
    s1: f64,
    s2: f64,
}

impl Biquad {
    pub fn new(c: Coeffs) -> Biquad {
        Biquad { c, s1: 0.0, s2: 0.0 }
    }
    pub fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }
    #[inline(always)]
    pub fn tick(&mut self, x: f64) -> f64 {
        let y = self.c.b0 * x + self.s1;
        self.s1 = self.c.b1 * x - self.c.a1 * y + self.s2;
        self.s2 = self.c.b2 * x - self.c.a2 * y;
        y
    }
    /// Filter a block in place; `mix` cross-fades dry (0) to wet (1).
    pub fn process(&mut self, x: &mut [f32], mix: f64) {
        let Coeffs { b0, b1, b2, a1, a2 } = self.c;
        let (mut s1, mut s2) = (self.s1, self.s2);
        if mix == 1.0 {
            for v in x.iter_mut() {
                let i = *v as f64;
                let y = b0 * i + s1;
                s1 = b1 * i - a1 * y + s2;
                s2 = b2 * i - a2 * y;
                *v = y as f32;
            }
        } else {
            let dry = 1.0 - mix;
            for v in x.iter_mut() {
                let i = *v as f64;
                let y = b0 * i + s1;
                s1 = b1 * i - a1 * y + s2;
                s2 = b2 * i - a2 * y;
                *v = (i * dry + y * mix) as f32;
            }
        }
        // keep the state out of the denormal range
        if s1.abs() < 1e-200 {
            s1 = 0.0;
        }
        if s2.abs() < 1e-200 {
            s2 = 0.0;
        }
        self.s1 = s1;
        self.s2 = s2;
    }
}

/// State of one channel of ffmpeg's default biquad form (direct form I): the last
/// two inputs and outputs, in the units of the stream's sample format.
#[derive(Clone, Copy, Debug, Default)]
struct Di {
    i1: f64,
    i2: f64,
    o1: f64,
    o2: f64,
}

/// ffmpeg's biquad kernel. It works in the sample format of the stream: 16-bit and
/// `f32` audio in single precision, 32-bit and `f64` audio in double precision,
/// integers are clipped and truncated towards zero. The sum is evaluated in the order
/// of the reference (`i1·b1 + i2·b2 + in·b0 − o2·a2 − o1·a1`, fused multiply-adds on
/// AArch64), which is what makes 16-bit output identical to it.
macro_rules! di_kernel {
    ($name:ident, $ft:ty, $st:ty, $fma:path, $blend:expr, $store:expr) => {
        fn $name(x: &mut [$st], c: &Coeffs, st: &mut Di, mix: f64) {
            let (b0, b1, b2, a1, a2) = (c.b0 as $ft, c.b1 as $ft, c.b2 as $ft, -c.a1 as $ft, -c.a2 as $ft);
            let (mut i1, mut i2, mut o1, mut o2) = (st.i1 as $ft, st.i2 as $ft, st.o1 as $ft, st.o2 as $ft);
            let (wet, dry) = (mix as $ft, (1.0 - mix) as $ft);
            let store = $store;
            for v in x.iter_mut() {
                let inp = *v as $ft;
                let mut t = i1 * b1;
                t = $fma(i2, b2, t);
                t = $fma(inp, b0, t);
                t = $fma(o2, a2, t);
                t = $fma(o1, a1, t);
                i2 = i1;
                i1 = inp;
                o2 = o1;
                o1 = t;
                // (float streams always go through the dry/wet sum in ffmpeg, which turns a
                // result of -0 into +0; integers do not see the difference)
                *v = store(if mix == 1.0 && !$blend { t } else { t * wet + inp * dry });
            }
            *st = Di { i1: i1 as f64, i2: i2 as f64, o1: o1 as f64, o2: o2 as f64 };
        }
    };
}
di_kernel!(di_s16, f32, i16, fma32, false, |y: f32| y as i16);
di_kernel!(di_s32, f64, i32, fma64, false, |y: f64| y as i32);
di_kernel!(di_f32, f32, f32, fma32, true, |y: f32| y);
di_kernel!(di_f64, f64, f64, fma64, true, |y: f64| y);

/// Two channels side by side in single precision, with the results of `di_s16` and `di_f32`.
///
/// Every output has to wait for the one before it, which leaves time for a second channel.
/// The samples are converted in blocks: single ones loaded and stored within the recursion
/// cost more than the arithmetic. The instructions are spelled out because what compilers
/// make of the same loop differs by a factor of five.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod pair {
    use super::{Coeffs, Di};
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// Frames converted at a time.
    const BLOCK: usize = 64;

    #[cfg(target_arch = "aarch64")]
    type V = float32x2_t;
    #[cfg(target_arch = "x86_64")]
    type V = __m128;

    #[inline(always)]
    fn load(v: &[f32; 2]) -> V {
        // SAFETY: NEON and SSE2 belong to these architectures, and two values are read.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            vld1_f32(v.as_ptr())
        }
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_castpd_ps(_mm_load_sd(v.as_ptr().cast()))
        }
    }

    #[inline(always)]
    fn store(to: &mut [f32; 2], v: V) {
        // SAFETY: NEON and SSE2 belong to these architectures, and two values are written.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            vst1_f32(to.as_mut_ptr(), v)
        }
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_store_sd(to.as_mut_ptr().cast(), _mm_castps_pd(v))
        }
    }

    #[inline(always)]
    fn mul(a: V, b: V) -> V {
        // SAFETY: NEON and SSE2 belong to these architectures.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            vmul_f32(a, b)
        }
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_mul_ps(a, b)
        }
    }

    #[inline(always)]
    fn add(a: V, b: V) -> V {
        // SAFETY: NEON and SSE2 belong to these architectures.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            vadd_f32(a, b)
        }
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_add_ps(a, b)
        }
    }

    /// `a * b + c`, fused where [`crate::util::fma32`] is.
    #[inline(always)]
    fn fma(a: V, b: V, c: V) -> V {
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        // SAFETY: NEON belongs to the architecture.
        unsafe {
            vfma_f32(c, a, b)
        }
        #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
        add(mul(a, b), c)
    }

    /// `blend`: always go through the dry/wet sum.
    pub fn run<S: Copy>(
        x: [&mut [S]; 2],
        c: &Coeffs,
        st: [&mut Di; 2],
        mix: f64,
        blend: bool,
        get: impl Fn(S) -> f32 + Copy,
        put: impl Fn(f32) -> S + Copy,
    ) {
        if blend || mix != 1.0 {
            body::<S, true>(x, c, st, mix, get, put)
        } else {
            body::<S, false>(x, c, st, mix, get, put)
        }
    }

    #[inline(always)]
    fn body<S: Copy, const BLEND: bool>(
        [x, y]: [&mut [S]; 2],
        c: &Coeffs,
        [s, t]: [&mut Di; 2],
        mix: f64,
        get: impl Fn(S) -> f32 + Copy,
        put: impl Fn(f32) -> S + Copy,
    ) {
        let [b0, b1, b2, a1, a2] = [c.b0, c.b1, c.b2, -c.a1, -c.a2].map(|v| load(&[v as f32; 2]));
        let (wet, dry) = (load(&[mix as f32; 2]), load(&[(1.0 - mix) as f32; 2]));
        let [mut i1, mut i2, mut o1, mut o2] =
            [[s.i1, t.i1], [s.i2, t.i2], [s.o1, t.o1], [s.o2, t.o2]].map(|v| load(&v.map(|v| v as f32)));
        for (x, y) in x.chunks_mut(BLOCK).zip(y.chunks_mut(BLOCK)) {
            let mut frames = [[0.0; 2]; BLOCK];
            let n = x.len().min(y.len());
            for ((f, x), y) in frames.iter_mut().zip(x.iter()).zip(y.iter()) {
                *f = [get(*x), get(*y)];
            }
            for f in &mut frames[..n] {
                let inp = load(f);
                let sum = fma(inp, b0, fma(i2, b2, mul(i1, b1)));
                let sum = fma(o1, a1, fma(o2, a2, sum));
                (i2, i1, o2, o1) = (i1, inp, o1, sum);
                store(f, if BLEND { add(mul(sum, wet), mul(inp, dry)) } else { sum });
            }
            for ((f, x), y) in frames.iter().zip(x.iter_mut()).zip(y.iter_mut()) {
                (*x, *y) = (put(f[0]), put(f[1]));
            }
        }
        let [i1, i2, o1, o2] = [i1, i2, o1, o2].map(|v| {
            let mut to = [0.0; 2];
            store(&mut to, v);
            to.map(|v| v as f64)
        });
        *s = Di { i1: i1[0], i2: i2[0], o1: o1[0], o2: o2[0] };
        *t = Di { i1: i1[1], i2: i2[1], o1: o1[1], o2: o2[1] };
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The same bits as one channel after the other, across calls and block sizes.
        #[test]
        fn same_as_single_channels() {
            let c = Coeffs { b0: 0.98, b1: -1.9, b2: 0.97, a1: -1.95, a2: 0.96 };
            let mut seed = 1u32;
            let mut noise = |n: usize| -> Vec<i16> {
                let mut next = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 16) as i16
                };
                (0..n).map(|_| next()).collect()
            };
            for mix in [1.0, 0.3] {
                let (mut a, mut b) = ([Di::default(); 2], [Di::default(); 2]);
                let (mut fa, mut fb) = (a, b);
                for n in [0, 1, 63, 64, 65, 1000] {
                    let old = [noise(n), noise(n)];
                    let (mut one, mut two) = (old.clone(), old.clone());
                    one.iter_mut().zip(&mut a).for_each(|(x, st)| super::super::di_s16(x, &c, st, mix));
                    let ([x, y], [s, t]) = (&mut two, &mut b);
                    run([x, y], &c, [s, t], mix, false, |v| v as f32, |v| v as i16);
                    assert_eq!(one, two);
                    let bits = |v: &[Vec<f32>; 2]| v.clone().map(|v| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                    let mut one = old.map(|x| x.iter().map(|v| *v as f32 / 32768.0).collect::<Vec<_>>());
                    let mut two = one.clone();
                    one.iter_mut().zip(&mut fa).for_each(|(x, st)| super::super::di_f32(x, &c, st, mix));
                    let ([x, y], [s, t]) = (&mut two, &mut fb);
                    run([x, y], &c, [s, t], mix, true, |v| v, |v| v);
                    assert_eq!(bits(&one), bits(&two));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Lowpass,
    Highpass,
    Bandpass,
    Bandreject,
    Allpass,
    Equalizer,
    /// `lowshelf` (cookbook shelf: `beta = 2*sqrt(A)*alpha`).
    Lowshelf,
    Highshelf,
    /// `bass` / `treble`: same shelf with ffmpeg's width convention (`beta = sqrt(2A)*alpha`).
    Bass,
    Treble,
    Raw,
}

/// Filter width units (ffmpeg `width_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthType {
    Hz,
    Octave,
    Q,
    Slope,
    KHz,
}

/// Design parameters of a cookbook filter.
#[derive(Clone, Copy, Debug)]
pub struct Design {
    pub kind: Kind,
    pub frequency: f64,
    pub width: f64,
    pub width_type: WidthType,
    pub gain_db: f64,
    pub poles: u8,
    /// `bandpass`: constant skirt gain.
    pub csg: bool,
    pub raw: Coeffs,
}

impl Design {
    /// Compute the coefficients for sample rate `rate`.
    pub fn coeffs(&self, rate: f64) -> Result<Coeffs> {
        if self.kind == Kind::Raw {
            return Ok(self.raw);
        }
        let f = self.frequency;
        if !(f > 0.0) || f >= rate / 2.0 {
            // ffmpeg rejects frequencies at/above Nyquist; a 0 Hz equalizer is a no-op.
            if f == 0.0 && self.kind == Kind::Equalizer && self.gain_db == 0.0 {
                return Ok(Coeffs::IDENTITY);
            }
            return Err(Error::arg(format!(
                "invalid frequency {f} Hz: must be between 0 and half the sample rate ({})",
                rate / 2.0
            )));
        }
        let w0 = 2.0 * PI * f / rate;
        let (sn, cs) = (w0.sin(), w0.cos());
        let a = 10f64.powf(self.gain_db / 40.0);
        let alpha = match self.width_type {
            WidthType::Hz => sn / (2.0 * f / self.width),
            WidthType::KHz => sn / (2.0 * f / (self.width * 1000.0)),
            WidthType::Octave => sn * ((2f64.ln() / 2.0) * self.width * w0 / sn).sinh(),
            WidthType::Q => sn / (2.0 * self.width),
            WidthType::Slope => sn / 2.0 * ((a + 1.0 / a) * (1.0 / self.width - 1.0) + 2.0).sqrt(),
        };
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(Error::arg(format!("invalid filter width {}", self.width)));
        }
        let c = match self.kind {
            Kind::Lowpass if self.poles == 1 => {
                let a1 = -(-w0).exp();
                Coeffs::new(1.0 + a1, 0.0, 0.0, 1.0, a1, 0.0)
            }
            Kind::Highpass if self.poles == 1 => {
                let a1 = -(-w0).exp();
                let b0 = (1.0 - a1) / 2.0;
                Coeffs::new(b0, -b0, 0.0, 1.0, a1, 0.0)
            }
            Kind::Lowpass => {
                Coeffs::new((1.0 - cs) / 2.0, 1.0 - cs, (1.0 - cs) / 2.0, 1.0 + alpha, -2.0 * cs, 1.0 - alpha)
            }
            Kind::Highpass => {
                Coeffs::new((1.0 + cs) / 2.0, -(1.0 + cs), (1.0 + cs) / 2.0, 1.0 + alpha, -2.0 * cs, 1.0 - alpha)
            }
            Kind::Bandpass if self.csg => Coeffs::new(sn / 2.0, 0.0, -sn / 2.0, 1.0 + alpha, -2.0 * cs, 1.0 - alpha),
            Kind::Bandpass => Coeffs::new(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cs, 1.0 - alpha),
            Kind::Bandreject => Coeffs::new(1.0, -2.0 * cs, 1.0, 1.0 + alpha, -2.0 * cs, 1.0 - alpha),
            Kind::Allpass if self.poles == 1 => {
                // first order: H(z) = (c + z^-1) / (1 + c z^-1), 90 degrees at f
                let k = (w0 / 2.0).tan();
                let c = (k - 1.0) / (k + 1.0);
                Coeffs::new(c, 1.0, 0.0, 1.0, c, 0.0)
            }
            Kind::Allpass => Coeffs::new(1.0 - alpha, -2.0 * cs, 1.0 + alpha, 1.0 + alpha, -2.0 * cs, 1.0 - alpha),
            Kind::Equalizer => {
                Coeffs::new(1.0 + alpha * a, -2.0 * cs, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * cs, 1.0 - alpha / a)
            }
            Kind::Lowshelf | Kind::Bass if self.poles == 1 => {
                // first-order shelf, bilinear transform of (s + wc*g) / (s + wc/g), g = sqrt(V0)
                let k = (w0 / 2.0).tan();
                let g = a; // a = 10^(dB/40) = sqrt(V0)
                Coeffs::new(1.0 + k * g, k * g - 1.0, 0.0, 1.0 + k / g, k / g - 1.0, 0.0)
            }
            Kind::Highshelf | Kind::Treble if self.poles == 1 => {
                let k = (w0 / 2.0).tan();
                let g = a;
                Coeffs::new(g + k, k - g, 0.0, 1.0 / g + k, k - 1.0 / g, 0.0)
            }
            Kind::Lowshelf | Kind::Bass => {
                let beta = if matches!(self.kind, Kind::Bass | Kind::Treble) {
                    (2.0 * a).sqrt() * alpha
                } else {
                    2.0 * a.sqrt() * alpha
                };
                Coeffs::new(
                    a * ((a + 1.0) - (a - 1.0) * cs + beta),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cs),
                    a * ((a + 1.0) - (a - 1.0) * cs - beta),
                    (a + 1.0) + (a - 1.0) * cs + beta,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cs),
                    (a + 1.0) + (a - 1.0) * cs - beta,
                )
            }
            Kind::Highshelf | Kind::Treble => {
                let beta = if matches!(self.kind, Kind::Bass | Kind::Treble) {
                    (2.0 * a).sqrt() * alpha
                } else {
                    2.0 * a.sqrt() * alpha
                };
                Coeffs::new(
                    a * ((a + 1.0) + (a - 1.0) * cs + beta),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cs),
                    a * ((a + 1.0) + (a - 1.0) * cs - beta),
                    (a + 1.0) - (a - 1.0) * cs + beta,
                    2.0 * ((a - 1.0) - (a + 1.0) * cs),
                    (a + 1.0) - (a - 1.0) * cs - beta,
                )
            }
            Kind::Raw => self.raw,
        };
        Ok(c)
    }
}

struct BiquadFilter {
    design: Design,
    mix: f64,
    normalize: bool,
    channels_opt: String,
    rate: f64,
    enabled: Vec<bool>,
    state: Vec<Biquad>,
    di: Vec<Di>,
    /// `precision`: the sample format to work in (`None` = that of the input).
    precision: Option<SampleFormat>,
    identity: bool,
}

impl BiquadFilter {
    fn update(&mut self) -> Result<()> {
        let mut c = self.design.coeffs(self.rate)?;
        if self.normalize {
            let (sb, sa) = (c.b0 + c.b1 + c.b2, 1.0 + c.a1 + c.a2);
            if sb.abs() > 1e-6 {
                let f = sa / sb;
                c.b0 *= f;
                c.b1 *= f;
                c.b2 *= f;
            }
        }
        if !c.is_stable() && self.design.kind != Kind::Raw {
            return Err(Error::arg("filter parameters give an unstable filter"));
        }
        self.identity = c == Coeffs::IDENTITY || self.mix == 0.0;
        for s in &mut self.state {
            s.c = c;
        }
        Ok(())
    }
}

impl FrameDsp for BiquadFilter {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.rate = rate as f64;
        self.state = vec![Biquad::new(Coeffs::IDENTITY); channels];
        self.di = vec![Di::default(); channels];
        self.enabled = vec![true; channels];
        let sel = self.channels_opt.trim();
        if !sel.is_empty() && sel != "all" {
            self.enabled = vec![false; channels];
            let names = default_layout(channels);
            for tok in sel.split(['|', '+', ',']) {
                let tok = tok.trim();
                let idx = names
                    .iter()
                    .position(|n| *n == tok)
                    .or_else(|| tok.strip_prefix('c').unwrap_or(tok).parse::<usize>().ok().filter(|i| *i < channels));
                match idx {
                    Some(i) => self.enabled[i] = true,
                    None => return Err(Error::arg(format!("channel '{tok}' does not exist in the input"))),
                }
            }
        }
        self.update()
    }
    fn run(&mut self, a: &mut AudioFrame, _ctx: &Ctx) {
        if let Some(f) = self.precision {
            if a.data.format() != f {
                a.data = a.data.convert(f);
                a.blocks.clear();
            }
        }
        if self.identity {
            return;
        }
        let mix = self.mix;
        let Some(c) = self.state.first().map(|s| s.c) else { return };
        macro_rules! each {
            ($ch:expr, $k:ident) => {
                for ((x, st), en) in $ch.iter_mut().zip(self.di.iter_mut()).zip(&self.enabled) {
                    if *en {
                        $k(x, &c, st, mix);
                    }
                }
            };
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if let ([s, t], [true, true]) = (&mut self.di[..], &self.enabled[..]) {
            match &mut a.data {
                AudioData::S16(ch) => {
                    if let [x, y] = &mut ch[..] {
                        return pair::run([x, y], &c, [s, t], mix, false, |v| v as f32, |v| v as i16);
                    }
                }
                AudioData::F32(ch) => {
                    if let [x, y] = &mut ch[..] {
                        return pair::run([x, y], &c, [s, t], mix, true, |v| v, |v| v);
                    }
                }
                _ => {}
            }
        }
        match &mut a.data {
            AudioData::S16(ch) => each!(ch, di_s16),
            AudioData::S32(ch) => each!(ch, di_s32),
            AudioData::F32(ch) => each!(ch, di_f32),
            AudioData::F64(ch) => each!(ch, di_f64),
            AudioData::U8(_) => {}
        }
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        let v = crate::util::parse_num(arg)?;
        let old = (self.design, self.mix);
        match name {
            "frequency" | "f" => self.design.frequency = v,
            "width" | "w" => self.design.width = v,
            "gain" | "g" => self.design.gain_db = v,
            "mix" | "m" => self.mix = v.clamp(0.0, 1.0),
            _ => return Err(Error::unsupported(format!("unknown command '{name}'"))),
        }
        if let Err(e) = self.update() {
            (self.design, self.mix) = old;
            let _ = self.update();
            return Err(e);
        }
        Ok(())
    }
}

fn make(kind: Kind, o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let (def_f, def_w) = match kind {
        Kind::Lowpass => (500.0, 0.707),
        Kind::Highpass | Kind::Allpass => (3000.0, 0.707),
        Kind::Bandpass | Kind::Bandreject | Kind::Highshelf | Kind::Treble => (3000.0, 0.5),
        Kind::Equalizer => (0.0, 1.0),
        Kind::Lowshelf | Kind::Bass => (100.0, 0.5),
        Kind::Raw => (0.0, 1.0),
    };
    let wt = match o.choice(&["width_type", "t"], &["", "h", "o", "q", "s", "k"], 3)? {
        1 => WidthType::Hz,
        2 => WidthType::Octave,
        4 => WidthType::Slope,
        5 => WidthType::KHz,
        _ => WidthType::Q,
    };
    let raw = if kind == Kind::Raw {
        let a0 = o.num(&["a0"], 1.0)?;
        if a0 == 0.0 || !a0.is_finite() {
            return Err(Error::arg("biquad: a0 must not be 0"));
        }
        Coeffs::new(
            o.num(&["b0"], 0.0)?,
            o.num(&["b1"], 0.0)?,
            o.num(&["b2"], 0.0)?,
            a0,
            o.num(&["a1"], 0.0)?,
            o.num(&["a2"], 0.0)?,
        )
    } else {
        Coeffs::IDENTITY
    };
    let poles =
        if kind == Kind::Allpass { o.int_in(&["order", "o"], 2, 1, 2)? } else { o.int_in(&["poles", "p"], 2, 1, 2)? }
            as u8;
    let design = Design {
        kind,
        frequency: o.num_in(&["frequency", "f"], def_f, 0.0, 999_999.0)?,
        width: o.num_in(&["width", "w"], def_w, 0.0, 99_999.0)?,
        width_type: wt,
        gain_db: o.num_in(&["gain", "g"], 0.0, -900.0, 900.0)?,
        poles,
        csg: o.flag(&["csg"], false),
        raw,
    };
    // every `transform` realises the same transfer function; ffmpeg's default
    // (direct form I) is the one implemented, the others differ from it by rounding
    o.choice(&["transform", "a"], &["di", "dii", "tdi", "tdii", "latt", "svf", "zdf"], 0)?;
    let precision = match o.choice(&["precision", "r"], &["auto", "s16", "s32", "f32", "f64"], 0)? {
        1 => Some(SampleFormat::S16),
        2 => Some(SampleFormat::S32),
        3 => Some(SampleFormat::F32),
        4 => Some(SampleFormat::F64),
        _ => None,
    };
    crate::util::native(BiquadFilter {
        design,
        mix: o.num_in(&["mix", "m"], 1.0, 0.0, 1.0)?,
        normalize: o.flag(&["normalize", "n"], false),
        channels_opt: o.string(&["channels", "c"], "all"),
        rate: 0.0,
        enabled: Vec::new(),
        state: Vec::new(),
        di: Vec::new(),
        precision,
        identity: false,
    })
}

pub fn register(reg: &mut Registry) {
    const FW: &[&str] = &["frequency", "width_type", "width"];
    const FWG: &[&str] = &["frequency", "width_type", "width", "gain"];
    reg.add_filter(desc("lowpass", "Apply a low-pass filter with 3dB point frequency.", "A->A", FW, |o| {
        make(Kind::Lowpass, o)
    }));
    reg.add_filter(desc("highpass", "Apply a high-pass filter with 3dB point frequency.", "A->A", FW, |o| {
        make(Kind::Highpass, o)
    }));
    reg.add_filter(desc("bandpass", "Apply a two-pole Butterworth band-pass filter.", "A->A", FW, |o| {
        make(Kind::Bandpass, o)
    }));
    reg.add_filter(desc("bandreject", "Apply a two-pole Butterworth band-reject filter.", "A->A", FW, |o| {
        make(Kind::Bandreject, o)
    }));
    reg.add_filter(desc("allpass", "Apply a two-pole all-pass filter.", "A->A", FW, |o| make(Kind::Allpass, o)));
    reg.add_filter(desc("equalizer", "Apply two-pole peaking equalization (EQ) filter.", "A->A", FWG, |o| {
        make(Kind::Equalizer, o)
    }));
    reg.add_filter(desc("bass", "Boost or cut lower frequencies.", "A->A", FWG, |o| make(Kind::Bass, o)));
    reg.add_filter(desc("lowshelf", "Apply a low shelf filter.", "A->A", FWG, |o| make(Kind::Lowshelf, o)));
    reg.add_filter(desc("treble", "Boost or cut upper frequencies.", "A->A", FWG, |o| make(Kind::Treble, o)));
    reg.add_filter(desc("highshelf", "Apply a high shelf filter.", "A->A", FWG, |o| make(Kind::Highshelf, o)));
    reg.add_filter(desc(
        "biquad",
        "Apply a biquad IIR filter with the given coefficients.",
        "A->A",
        &["b0", "b1", "b2", "a0", "a1", "a2"],
        |o| make(Kind::Raw, o),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn design(kind: Kind, f: f64, w: f64, g: f64) -> Design {
        Design {
            kind,
            frequency: f,
            width: w,
            width_type: WidthType::Q,
            gain_db: g,
            poles: 2,
            csg: false,
            raw: Coeffs::IDENTITY,
        }
    }

    #[test]
    fn identity_settings_are_bit_exact() {
        let x = vec![noise(1, 6000, 0.8), noise(2, 6000, 0.8)];
        for (name, args) in [
            ("equalizer", "f=1000:g=0"),
            ("equalizer", ""),
            ("bass", "g=0"),
            ("treble", "g=0"),
            ("lowshelf", "g=0"),
            ("highshelf", "g=0"),
            ("biquad", "b0=1"),
            ("lowpass", "f=300:mix=0"),
        ] {
            let r = run_chunk_invariant(name, args, 44100, &x);
            if matches!((name, args), ("biquad", "b0=1") | ("lowpass", "f=300:mix=0")) {
                assert_eq!(r.planes, x, "{name}={args}");
            } else {
                // unity coefficients that are not exactly representable: in single
                // precision the output wobbles in the last bits, as ffmpeg's does
                for (a, b) in r.planes.iter().zip(&x) {
                    assert!(max_abs_diff(a, b) < 2e-4, "{name}={args}: {}", max_abs_diff(a, b));
                }
            }
        }
    }

    #[test]
    fn analytic_responses() {
        let rate = 48000.0;
        // Butterworth low/high-pass: -3.01 dB at the corner, unity at DC / Nyquist
        let lp = design(Kind::Lowpass, 1000.0, std::f64::consts::FRAC_1_SQRT_2, 0.0).coeffs(rate).unwrap();
        assert!((20.0 * lp.magnitude(1000.0, rate).log10() + 3.0103).abs() < 1e-3);
        assert!((lp.magnitude(0.0, rate) - 1.0).abs() < 1e-12);
        assert!(lp.magnitude(24000.0, rate) < 1e-12);
        // 12 dB/octave far above the corner
        let slope = 20.0 * (lp.magnitude(4000.0, rate) / lp.magnitude(2000.0, rate)).log10();
        assert!((slope + 12.0).abs() < 1.2, "{slope}");
        let hp = design(Kind::Highpass, 1000.0, std::f64::consts::FRAC_1_SQRT_2, 0.0).coeffs(rate).unwrap();
        assert!((20.0 * hp.magnitude(1000.0, rate).log10() + 3.0103).abs() < 1e-3);
        assert!(hp.magnitude(0.0, rate) < 1e-12);
        assert!((hp.magnitude(24000.0, rate) - 1.0).abs() < 1e-9);
        // peaking EQ: exactly the gain at the centre, unity at DC and Nyquist
        let eq = design(Kind::Equalizer, 2000.0, 1.0, 6.0).coeffs(rate).unwrap();
        assert!((20.0 * eq.magnitude(2000.0, rate).log10() - 6.0).abs() < 1e-9);
        assert!((eq.magnitude(0.0, rate) - 1.0).abs() < 1e-9 && (eq.magnitude(24000.0, rate) - 1.0).abs() < 1e-9);
        // shelves: full gain at the far end, half (in dB) at the corner
        let ls = design(Kind::Bass, 200.0, 0.5, 9.0).coeffs(rate).unwrap();
        assert!((20.0 * ls.magnitude(0.0, rate).log10() - 9.0).abs() < 1e-9);
        assert!((20.0 * ls.magnitude(200.0, rate).log10() - 4.5).abs() < 1e-6);
        assert!((ls.magnitude(24000.0, rate) - 1.0).abs() < 1e-9);
        let hs = design(Kind::Treble, 5000.0, 0.5, -9.0).coeffs(rate).unwrap();
        assert!((20.0 * hs.magnitude(24000.0, rate).log10() + 9.0).abs() < 1e-9);
        assert!((hs.magnitude(0.0, rate) - 1.0).abs() < 1e-9);
        // band-pass (0 dB peak) / notch / all-pass
        let bp = design(Kind::Bandpass, 3000.0, 2.0, 0.0).coeffs(rate).unwrap();
        assert!((bp.magnitude(3000.0, rate) - 1.0).abs() < 1e-9);
        let br = design(Kind::Bandreject, 3000.0, 2.0, 0.0).coeffs(rate).unwrap();
        assert!(br.magnitude(3000.0, rate) < 1e-9);
        let ap = design(Kind::Allpass, 3000.0, 0.707, 0.0).coeffs(rate).unwrap();
        for f in [10.0, 500.0, 3000.0, 20000.0] {
            assert!((ap.magnitude(f, rate) - 1.0).abs() < 1e-9);
        }
        // first-order sections
        let mut d = design(Kind::Lowshelf, 300.0, 0.5, 6.0);
        d.poles = 1;
        let c = d.coeffs(rate).unwrap();
        assert!((20.0 * c.magnitude(0.0, rate).log10() - 6.0).abs() < 1e-9);
        assert!((c.magnitude(24000.0, rate) - 1.0).abs() < 1e-9);
        assert!((20.0 * c.magnitude(300.0, rate).log10() - 3.0).abs() < 1e-6);
        // out-of-range frequency is rejected
        assert!(design(Kind::Lowpass, 30000.0, 0.7, 0.0).coeffs(rate).is_err());
    }

    #[test]
    fn impulse_and_step_response() {
        // biquad with known coefficients: y[n] = x[n] + 0.5 y[n-1]  -> impulse response 0.5^n
        let mut imp = vec![0.0f32; 32];
        imp[0] = 1.0;
        let r = run_chunk_invariant("biquad", "b0=1:b1=0:b2=0:a0=1:a1=-0.5:a2=0", 48000, &[imp]);
        for n in 0..20 {
            assert!((r.planes[0][n] as f64 - 0.5f64.powi(n as i32)).abs() < 1e-7);
        }
        // a0 scaling
        let r = run("biquad", "b0=2:a0=4", 48000, &[vec![1.0; 4]], Chunk::Whole);
        assert_eq!(r.planes[0], vec![0.5; 4]);
        // step response of a low-pass settles at 1, of a high-pass at 0
        let step = vec![vec![1.0f32; 20000]];
        let r = run_chunk_invariant("lowpass", "f=200", 48000, &step);
        assert!((r.planes[0][19999] - 1.0).abs() < 1e-4, "{}", r.planes[0][19999]);
        assert!(r.planes[0][0] < 0.001);
        let r = run_chunk_invariant("highpass", "f=200", 48000, &step);
        assert!(r.planes[0][19999].abs() < 1e-4);
        assert!((r.planes[0][0] - 0.98).abs() < 0.02);
        // measured tone gain matches the analytic magnitude
        let x = vec![sine(1000.0, 48000, 48000, 0.5)];
        let r = run("equalizer", "f=1000:t=q:w=2:g=-12", 48000, &x, Chunk::Random(1));
        let g = tone_amplitude(&r.planes[0][24000..], 1000.0, 48000.0) / 0.5;
        assert!((20.0 * g.log10() + 12.0).abs() < 0.01, "{}", 20.0 * g.log10());
    }

    #[test]
    fn options() {
        let x = vec![noise(1, 4000, 0.5), noise(2, 4000, 0.5)];
        // only the right channel is filtered
        let r = run("lowpass", "f=500:c=FR", 44100, &x, Chunk::Whole);
        assert_eq!(r.planes[0], x[0]);
        assert_ne!(r.planes[1], x[1]);
        // mix = 0.5 is the average of dry and wet
        let wet = run("highpass", "f=2000", 44100, &x, Chunk::Whole);
        let half = run("highpass", "f=2000:m=0.5", 44100, &x, Chunk::Whole);
        for i in 0..4000 {
            assert!((half.planes[0][i] - 0.5 * (x[0][i] + wet.planes[0][i])).abs() < 1e-6);
        }
        assert!(registry()
            .make_filter("lowpass", "f=30000")
            .unwrap()
            .configure(&[fffmpeg_core::LinkInfo::audio(44100, 2)])
            .is_err());
        assert!(registry().make_filter("lowpass", "t=bogus").is_err());
        // runtime command
        let mut f = registry().make_filter("equalizer", "f=1000:g=3").unwrap();
        f.configure(&[fffmpeg_core::LinkInfo::audio(44100, 1)]).unwrap();
        f.command("gain", "-3").unwrap();
        assert!(f.command("frequency", "99999").is_err());
    }

    #[test]
    fn vs_ffmpeg() {
        if ffmpeg_path().is_none() {
            return;
        }
        let x = vec![program(1, 44100, 30000), noise(2, 30000, 0.5)];
        for (name, args) in [
            ("lowpass", "f=800"),
            ("lowpass", "f=3000:t=q:w=1.5"),
            ("lowpass", "f=1200:p=1"),
            ("highpass", "f=200"),
            ("highpass", "f=1500:p=1"),
            ("highpass", "f=120:t=o:w=1.2"),
            ("bandpass", "f=1000:t=h:w=300"),
            ("bandpass", "f=2000:t=q:w=3:csg=1"),
            ("bandreject", "f=1000:t=k:w=0.2"),
            ("allpass", "f=900:t=q:w=0.9"),
            ("allpass", "f=900:o=1"),
            ("equalizer", "f=1000:t=q:w=1:g=6"),
            ("equalizer", "f=5000:t=o:w=2:g=-9"),
            ("equalizer", "f=300:t=h:w=100:g=4"),
            ("bass", "g=6"),
            ("bass", "g=-8:f=200:t=s:w=0.8"),
            ("treble", "g=5"),
            ("treble", "g=-7:f=5000:t=q:w=0.9"),
            ("lowshelf", "g=4:f=150"),
            ("highshelf", "g=4:f=6000"),
            ("lowshelf", "g=6:f=300:p=1"),
            ("highshelf", "g=-6:f=3000:p=1"),
            ("biquad", "b0=0.2:b1=0.3:b2=0.1:a0=1:a1=-0.4:a2=0.2"),
            ("lowpass", "f=800:mix=0.4"),
            ("highpass", "f=800:n=1"),
        ] {
            assert_matches_ffmpeg(name, args, 44100, &x, 1e-4, 0);
        }
    }
}
