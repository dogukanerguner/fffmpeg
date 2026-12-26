//! Two-pole IIR filters after the Audio EQ Cookbook: `lowpass`, `highpass`, `bandpass`,
//! `bandreject`, `allpass`, `equalizer`, `bass`/`lowshelf`, `treble`/`highshelf` and the
//! raw `biquad`. Processing is transposed direct form II with `f64` state.
use crate::util::{default_layout, desc, Ctx, Dsp, O};
use fffmpeg_core::{Error, Filter, Options, Registry, Result};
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

    /// [`Biquad::process`] for `N` sections side by side, each on its own block (all of
    /// one length). A section is a chain of operations in which every sample waits for
    /// the one before; several chains in flight use the time one of them leaves idle.
    /// Each section computes what it computes alone.
    pub fn process_together<const N: usize>(sections: [&mut Biquad; N], blocks: [&mut [f32]; N], mix: f64) {
        let len = blocks[0].len();
        assert!(blocks.iter().all(|b| b.len() == len));
        let c: [Coeffs; N] = std::array::from_fn(|j| sections[j].c);
        let mut s1: [f64; N] = std::array::from_fn(|j| sections[j].s1);
        let mut s2: [f64; N] = std::array::from_fn(|j| sections[j].s2);
        let x: [*mut f32; N] = blocks.map(|b| b.as_mut_ptr());
        let dry = 1.0 - mix;
        for k in 0..len {
            for j in 0..N {
                // SAFETY: `k < len`, the length of every block; the blocks are apart.
                let v = unsafe { &mut *x[j].add(k) };
                let i = *v as f64;
                let y = c[j].b0 * i + s1[j];
                s1[j] = c[j].b1 * i - c[j].a1 * y + s2[j];
                s2[j] = c[j].b2 * i - c[j].a2 * y;
                *v = if mix == 1.0 { y as f32 } else { (i * dry + y * mix) as f32 };
            }
        }
        for (j, st) in sections.into_iter().enumerate() {
            st.s1 = if s1[j].abs() < 1e-200 { 0.0 } else { s1[j] };
            st.s2 = if s2[j].abs() < 1e-200 { 0.0 } else { s2[j] };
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

impl Dsp for BiquadFilter {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.rate = rate as f64;
        self.state = vec![Biquad::new(Coeffs::IDENTITY); channels];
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
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        if self.identity {
            return;
        }
        let mix = self.mix;
        // up to four channels side by side (see `Biquad::process_together`)
        let mut todo =
            ch.iter_mut().zip(self.state.iter_mut()).zip(&self.enabled).filter(|(_, en)| **en).map(|(p, _)| p);
        loop {
            let group: Vec<(&mut Vec<f32>, &mut Biquad)> = todo.by_ref().take(4).collect();
            let mut group = group.into_iter();
            match group.len() {
                0 => break,
                4 => {
                    let [a, b, c, d] = std::array::from_fn(|_| group.next().unwrap());
                    Biquad::process_together(
                        [a.1, b.1, c.1, d.1],
                        [&mut a.0[..], &mut b.0[..], &mut c.0[..], &mut d.0[..]],
                        mix,
                    );
                }
                n => {
                    if n >= 2 {
                        let [a, b] = std::array::from_fn(|_| group.next().unwrap());
                        Biquad::process_together([a.1, b.1], [&mut a.0[..], &mut b.0[..]], mix);
                    }
                    for (x, st) in group {
                        st.process(x, mix);
                    }
                }
            }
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
    crate::util::simple(BiquadFilter {
        design,
        mix: o.num_in(&["mix", "m"], 1.0, 0.0, 1.0)?,
        normalize: o.flag(&["normalize", "n"], false),
        channels_opt: o.string(&["channels", "c"], "all"),
        rate: 0.0,
        enabled: Vec::new(),
        state: Vec::new(),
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

    /// Sections side by side compute what each computes alone, to the bit.
    #[test]
    fn together_is_alone() {
        for mix in [1.0, 0.3] {
            let cs = [
                Coeffs::new(1.1, -1.7, 0.8, -1.6, 0.7, 1.0),
                Coeffs::new(0.2, 0.4, 0.2, -0.5, 0.3, 1.0),
                Coeffs::new(0.9, -0.9, 0.0, -0.8, 0.0, 1.0),
                Coeffs::new(1.0, 0.1, -0.2, 0.3, -0.4, 1.0),
            ];
            let x: Vec<Vec<f32>> = (0..4).map(|c| noise(c as u64 + 1, 1003, 0.7)).collect();
            let mut alone = x.clone();
            let mut st: Vec<Biquad> = cs.iter().map(|c| Biquad::new(*c)).collect();
            for (s, b) in st.iter_mut().zip(alone.iter_mut()) {
                s.process(&mut b[..500], mix);
                s.process(&mut b[500..], mix);
            }
            let mut together = x.clone();
            let mut st2: Vec<Biquad> = cs.iter().map(|c| Biquad::new(*c)).collect();
            for range in [0..500, 500..1003] {
                let [s0, s1, s2, s3] = &mut st2[..] else { panic!() };
                let [b0, b1, b2, b3] = &mut together[..] else { panic!() };
                Biquad::process_together([s0, s1], [&mut b0[range.clone()], &mut b1[range.clone()]], mix);
                Biquad::process_together([s2, s3], [&mut b2[range.clone()], &mut b3[range.clone()]], mix);
            }
            assert_eq!(alone, together, "mix={mix}");
            for (a, b) in st.iter().zip(&st2) {
                assert_eq!((a.s1.to_bits(), a.s2.to_bits()), (b.s1.to_bits(), b.s2.to_bits()));
            }
        }
    }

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
            assert_eq!(r.planes, x, "{name}={args}");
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
        assert!((r.planes[0][19999] - 1.0).abs() < 1e-6);
        assert!(r.planes[0][0] < 0.001);
        let r = run_chunk_invariant("highpass", "f=200", 48000, &step);
        assert!(r.planes[0][19999].abs() < 1e-6);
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
