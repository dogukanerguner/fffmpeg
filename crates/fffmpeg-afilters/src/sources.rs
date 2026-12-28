//! Audio sources: `sine`, `anullsrc`, `anoisesrc`, `aevalsrc`.
use crate::util::{desc, layout_channels, Rng, O};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result};

/// What a generator has to provide; [`Source`] does the framing and timing.
trait Generator: Send + 'static {
    fn channels(&self) -> usize;
    /// Fill `out[channel][i]` for samples `pos .. pos + out[0].len()`.
    fn generate(&mut self, pos: i64, out: &mut [Vec<f64>]);
    /// Frame length for the frame starting at `pos` (`default` = the `nb_samples` option).
    fn frame_len(&mut self, _pos: i64, default: usize) -> usize {
        default
    }
}

struct Source<G: Generator> {
    gen: G,
    rate: u32,
    nb_samples: usize,
    /// Total samples to produce (`None` = endless).
    limit: Option<i64>,
    pos: i64,
}

impl<G: Generator> Filter for Source<G> {
    fn inputs(&self) -> Vec<MediaType> {
        Vec::new()
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if !inputs.is_empty() {
            return Err(Error::arg("audio sources take no input"));
        }
        Ok(vec![LinkInfo::audio(self.rate, self.gen.channels() as u16)])
    }
    fn push(&mut self, _pad: usize, _frame: Frame, _out: &mut FilterOutput) -> Result<()> {
        Err(Error::invalid("audio sources take no input"))
    }
    fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
        let mut n = self.gen.frame_len(self.pos, self.nb_samples).max(1) as i64;
        if let Some(l) = self.limit {
            n = n.min(l - self.pos);
        }
        if n <= 0 {
            return Err(Error::Eof);
        }
        // double precision, like ffmpeg's generators
        let mut ch = vec![vec![0.0f64; n as usize]; self.gen.channels()];
        self.gen.generate(self.pos, &mut ch);
        let mut a = fffmpeg_core::AudioFrame::new(fffmpeg_core::AudioData::F64(ch), self.rate);
        a.pts = Some(self.pos);
        out.push((0, Frame::Audio(a)));
        self.pos += n;
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.limit.map_or(false, |l| self.pos >= l)
    }
    fn is_finite_source(&self) -> bool {
        self.limit.is_some()
    }
}

/// Duration option → sample count (`None` when absent, zero or negative = endless).
fn limit(o: &O, rate: u32) -> Result<Option<i64>> {
    Ok(o.micros(&["duration", "d"])?.filter(|us| *us > 0).map(|us| {
        fffmpeg_core::rescale(us, fffmpeg_core::Rational::MICROS, fffmpeg_core::Rational::new(1, rate as i64))
    }))
}

// ---------------------------------------------------------------------------------------
// sine
// ---------------------------------------------------------------------------------------

/// ffmpeg's `sine` is an integer oscillator: a 32768-entry wave table at the fixed
/// output level (peak 4095 of 16 bits, i.e. 1/8), indexed by the top bits of a phase
/// accumulator that starts at half a 2^-32 step and advances by exactly
/// `frequency / sample_rate` turns per sample. The beep is a second oscillator at
/// twice the level whose phase only advances while it sounds (the first 1/25 s of
/// every second). Output is 16-bit, sample-identical to the reference.
struct Sine {
    table: Vec<i16>,
    inc: u64,
    phase: u64,
    beep_inc: Option<u64>,
    beep_phase: u64,
    rate: u32,
    spf: Expr,
    limit: Option<i64>,
    pos: i64,
}

/// The whole wave table from the stored first quadrant.
fn sine_table() -> Vec<i16> {
    use crate::sine_table::{SINE_NEGATIVE_STEPS, SINE_QUADRANT_STEPS};
    const N: usize = 32768;
    let mut q = vec![0i16; N / 4 + 1];
    for j in 0..N / 4 {
        let step = (SINE_QUADRANT_STEPS[j / 64] >> (j % 64)) & 1 != 0;
        let d = match (step, SINE_NEGATIVE_STEPS.contains(&j)) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => -1,
        };
        q[j + 1] = q[j] + d;
    }
    let mut t = vec![0i16; N];
    for (j, v) in t.iter_mut().enumerate() {
        let k = j % (N / 2);
        let m = if k <= N / 4 { q[k] } else { q[N / 2 - k] };
        *v = if j < N / 2 { m } else { -m };
    }
    t
}

/// `floor(freq / rate * 2^64)` modulo 2^64, exactly (the frequency is a double).
fn phase_increment(freq: f64, rate: u32) -> Result<u64> {
    if !(freq.is_finite() && freq >= 0.0) || rate == 0 {
        return Err(Error::arg("sine: invalid frequency"));
    }
    if freq == 0.0 {
        return Ok(0);
    }
    let bits = freq.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    // freq = mant * 2^e2
    let (mant, e2) = if exp == 0 { (frac, -1074) } else { (frac | (1 << 52), exp - 1075) };
    let sh = e2 + 64;
    let v = if sh >= 0 {
        if sh > 74 {
            return Err(Error::arg("sine: frequency is too high"));
        }
        ((mant as u128) << sh) / rate as u128
    } else if sh > -128 + 32 {
        (mant as u128) / ((rate as u128) << (-sh) as u32)
    } else {
        0
    };
    Ok(v as u64)
}

impl Filter for Sine {
    fn inputs(&self) -> Vec<MediaType> {
        Vec::new()
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if !inputs.is_empty() {
            return Err(Error::arg("audio sources take no input"));
        }
        Ok(vec![LinkInfo::audio(self.rate, 1)])
    }
    fn push(&mut self, _pad: usize, _frame: Frame, _out: &mut FilterOutput) -> Result<()> {
        Err(Error::invalid("audio sources take no input"))
    }
    fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
        let t = self.pos as f64 / self.rate as f64;
        let v = self.spf.eval(&[self.pos as f64, self.pos as f64, t, 1.0 / self.rate as f64]);
        let mut n = if v.is_finite() && v >= 1.0 { (v as usize).min(1 << 24) as i64 } else { 1024 };
        if let Some(l) = self.limit {
            n = n.min(l - self.pos);
        }
        if n <= 0 {
            return Err(Error::Eof);
        }
        let period = self.rate as i64;
        let beep_len = period / 25;
        let mut data = Vec::with_capacity(n as usize);
        for i in self.pos..self.pos + n {
            let mut s = self.table[(self.phase >> 49) as usize];
            self.phase = self.phase.wrapping_add(self.inc);
            if let Some(bi) = self.beep_inc {
                if i % period < beep_len {
                    s += 2 * self.table[(self.beep_phase >> 49) as usize];
                    self.beep_phase = self.beep_phase.wrapping_add(bi);
                }
            }
            data.push(s);
        }
        let mut a = fffmpeg_core::AudioFrame::new(fffmpeg_core::AudioData::S16(vec![data]), self.rate);
        a.pts = Some(self.pos);
        out.push((0, Frame::Audio(a)));
        self.pos += n;
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.limit.map_or(false, |l| self.pos >= l)
    }
    fn is_finite_source(&self) -> bool {
        self.limit.is_some()
    }
}

fn make_sine(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let rate = o.rate(&["sample_rate", "r"], 44100)?;
    let freq = o.num_in(&["frequency", "f"], 440.0, 0.0, f64::MAX)?;
    let beep = o.num_in(&["beep_factor", "b"], 0.0, 0.0, f64::MAX)?;
    Ok(Box::new(Sine {
        table: sine_table(),
        inc: phase_increment(freq, rate)?,
        phase: 1 << 31,
        beep_inc: if beep > 0.0 { Some(phase_increment(freq * beep, rate)?) } else { None },
        beep_phase: 1 << 31,
        rate,
        spf: Expr::parse(&o.string(&["samples_per_frame"], "1024"), &["n", "pts", "t", "TB"])?,
        limit: limit(&o, rate)?,
        pos: 0,
    }))
}

// ---------------------------------------------------------------------------------------
// anullsrc
// ---------------------------------------------------------------------------------------

struct Null(usize);

impl Generator for Null {
    fn channels(&self) -> usize {
        self.0
    }
    fn generate(&mut self, _pos: i64, _out: &mut [Vec<f64>]) {}
}

fn make_anullsrc(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let l = o.string(&["channel_layout", "cl"], "stereo");
    let ch = layout_channels(&l).ok_or_else(|| Error::arg(format!("anullsrc: unknown channel layout '{l}'")))?.len();
    let rate = o.rate(&["sample_rate", "r"], 44100)?;
    Ok(Box::new(Source {
        gen: Null(ch),
        rate,
        nb_samples: o.int_in(&["nb_samples", "n"], 1024, 1, 65535)? as usize,
        limit: limit(&o, rate)?,
        pos: 0,
    }))
}

// ---------------------------------------------------------------------------------------
// anoisesrc
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Color {
    White,
    Pink,
    Brown,
    Blue,
    Violet,
    Velvet,
}

struct Noise {
    color: Color,
    amp: f64,
    density: f64,
    rng: Rng,
    /// Pink filter state (Paul Kellet's economy filter bank).
    b: [f64; 7],
    prev: f64,
    brown: f64,
}

impl Noise {
    #[inline]
    fn pink(&mut self, white: f64) -> f64 {
        let b = &mut self.b;
        b[0] = 0.99886 * b[0] + white * 0.0555179;
        b[1] = 0.99332 * b[1] + white * 0.0750759;
        b[2] = 0.96900 * b[2] + white * 0.1538520;
        b[3] = 0.86650 * b[3] + white * 0.3104856;
        b[4] = 0.55000 * b[4] + white * 0.5329522;
        b[5] = -0.7616 * b[5] - white * 0.0168980;
        let p = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + white * 0.5362;
        b[6] = white * 0.115926;
        p * 0.11
    }
}

impl Generator for Noise {
    fn channels(&self) -> usize {
        1
    }
    fn generate(&mut self, _pos: i64, out: &mut [Vec<f64>]) {
        for v in out[0].iter_mut() {
            let white = self.rng.bipolar();
            let s = match self.color {
                Color::White => white,
                Color::Pink => self.pink(white),
                Color::Brown => {
                    // leaky integrator, normalised to stay inside [-1, 1]
                    self.brown = (self.brown + 0.02 * white) / 1.02;
                    self.brown * 3.5
                }
                Color::Blue => {
                    // first difference of pink: +3 dB/octave
                    let p = self.pink(white);
                    let d = p - self.prev;
                    self.prev = p;
                    d * 1.8
                }
                Color::Violet => {
                    // first difference of white: +6 dB/octave
                    let d = white - self.prev;
                    self.prev = white;
                    d * 0.5
                }
                Color::Velvet => {
                    if self.rng.unit() < self.density {
                        if white < 0.0 {
                            -1.0
                        } else {
                            1.0
                        }
                    } else {
                        0.0
                    }
                }
            };
            *v = (s * self.amp).clamp(-1.0, 1.0);
        }
    }
}

fn make_anoisesrc(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let rate = o.rate(&["sample_rate", "r"], 48000)?;
    let color = match o.choice(&["color", "colour", "c"], &["white", "pink", "brown", "blue", "violet", "velvet"], 0)? {
        1 => Color::Pink,
        2 => Color::Brown,
        3 => Color::Blue,
        4 => Color::Violet,
        5 => Color::Velvet,
        _ => Color::White,
    };
    let seed = o.int(&["seed", "s"], -1)?;
    let seed = if seed < 0 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64)
    } else {
        seed as u64 + 0x5EED
    };
    Ok(Box::new(Source {
        gen: Noise {
            color,
            amp: o.num_in(&["amplitude", "a"], 1.0, 0.0, 1.0)?,
            density: o.num_in(&["density"], 0.05, 0.0, 1.0)?,
            rng: Rng::new(seed),
            b: [0.0; 7],
            prev: 0.0,
            brown: 0.0,
        },
        rate,
        nb_samples: o.int_in(&["nb_samples", "n"], 1024, 1, i32::MAX as i64)? as usize,
        limit: limit(&o, rate)?,
        pos: 0,
    }))
}

// ---------------------------------------------------------------------------------------
// aevalsrc
// ---------------------------------------------------------------------------------------

struct Eval {
    exprs: Vec<Expr>,
    rate: f64,
}

impl Generator for Eval {
    fn channels(&self) -> usize {
        self.exprs.len()
    }
    fn generate(&mut self, pos: i64, out: &mut [Vec<f64>]) {
        for (e, ch) in self.exprs.iter().zip(out.iter_mut()) {
            for (k, v) in ch.iter_mut().enumerate() {
                let n = (pos + k as i64) as f64;
                *v = e.eval(&[n, n / self.rate, self.rate]);
            }
        }
    }
}

fn make_aevalsrc(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let src = o.raw(&["exprs"]).ok_or_else(|| Error::arg("aevalsrc: missing expressions"))?;
    let mut exprs = Vec::new();
    for e in src.split('|') {
        if e.trim().is_empty() {
            continue;
        }
        exprs.push(Expr::parse(e.trim(), &["n", "t", "s"])?);
    }
    if exprs.is_empty() || exprs.len() > 64 {
        return Err(Error::arg("aevalsrc: need between 1 and 64 channel expressions"));
    }
    if let Some(l) = o.raw(&["channel_layout", "c"]) {
        let want =
            layout_channels(l).ok_or_else(|| Error::arg(format!("aevalsrc: unknown channel layout '{l}'")))?.len();
        if want != exprs.len() {
            return Err(Error::arg(format!(
                "aevalsrc: layout '{l}' has {want} channels but {} expressions were given",
                exprs.len()
            )));
        }
    }
    let rate = o.rate(&["sample_rate", "s"], 44100)?;
    Ok(Box::new(Source {
        gen: Eval { exprs, rate: rate as f64 },
        rate,
        nb_samples: o.int_in(&["nb_samples", "n"], 1024, 1, i32::MAX as i64)? as usize,
        limit: limit(&o, rate)?,
        pos: 0,
    }))
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "sine",
        "Generate sine wave audio signal.",
        "|->A",
        &["frequency", "beep_factor", "sample_rate", "duration"],
        make_sine,
    ));
    reg.add_filter(desc(
        "anullsrc",
        "Null audio source, return empty audio frames.",
        "|->A",
        &["channel_layout", "sample_rate", "nb_samples", "duration"],
        make_anullsrc,
    ));
    reg.add_filter(desc(
        "anoisesrc",
        "Generate a noise audio signal.",
        "|->A",
        &["sample_rate", "amplitude", "duration", "color", "seed", "nb_samples"],
        make_anoisesrc,
    ));
    reg.add_filter(desc(
        "aevalsrc",
        "Generate an audio signal generated by an expression.",
        "|->A",
        &["exprs", "nb_samples", "sample_rate", "duration", "channel_layout"],
        make_aevalsrc,
    ));
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;

    #[test]
    fn sources_with_a_duration_are_finite() {
        let reg = registry();
        for (name, args, finite) in [
            ("sine", "d=1", true),
            ("sine", "", false),
            ("anullsrc", "d=0.5", true),
            ("anullsrc", "", false),
            ("aevalsrc", "0:d=1", true),
            ("anoisesrc", "d=1", true),
            ("anoisesrc", "", false),
        ] {
            assert_eq!(reg.make_filter(name, args).unwrap().is_finite_source(), finite, "{name}={args}");
        }
    }

    #[test]
    fn sine_basics() {
        let r = run_source("sine", "frequency=1000:sample_rate=48000:duration=0.5");
        assert_eq!((r.samples(), r.rate, r.planes.len()), (24000, 48000, 1));
        assert!(r.frames[..r.frames.len() - 1].iter().all(|f| f.2 == 1024));
        r.assert_contiguous();
        // ffmpeg's 16-bit table peaks at 4095
        let amp = 4095.0 / 32768.0;
        assert!((peak(&r.planes[0]) - amp).abs() < 1e-6);
        assert!((tone_amplitude(&r.planes[0], 1000.0, 48000.0) - 0.125).abs() < 1e-4);
        assert_eq!(r.planes[0][0], 0.0);
        assert!((r.planes[0][12] as f64 - amp).abs() < 1e-6, "quarter period of 1 kHz at 48 kHz");
        // defaults & aliases
        let r = run_source("sine", "d=0.1");
        assert_eq!((r.samples(), r.rate), (4410, 44100));
        assert!((tone_amplitude(&r.planes[0], 440.0, 44100.0) - 0.125).abs() < 1e-3);
        let r = run_source("sine", "f=100:r=8000:d=1:samples_per_frame=500");
        assert!(r.frames.iter().all(|f| f.2 == 500));
        // positional
        let r = run_source("sine", "220:4:8000:1.5");
        assert_eq!(r.samples(), 12000);
        // the beep (880 Hz) sounds for the first 1/25 s of every second
        let beep = tone_amplitude(&r.planes[0][..320], 880.0, 8000.0);
        let none = tone_amplitude(&r.planes[0][2000..2320], 880.0, 8000.0);
        assert!(beep > 0.2 && none < 0.01, "beep {beep} / {none}");
        assert!(tone_amplitude(&r.planes[0][8000..8320], 880.0, 8000.0) > 0.2);
    }

    #[test]
    fn sine_vs_ffmpeg() {
        if differs_before_8("sine") {
            return;
        }
        for args in ["frequency=1000:sample_rate=48000:duration=0.5", "f=333:b=3:r=22050:d=2.2"] {
            let Some(t) = ffmpeg_filter(&format!("sine={args}"), &[], 1, &[]) else { return };
            let r = run_source("sine", args);
            assert_eq!(r.samples(), t.planes[0].len(), "sine={args}");
            // the same 16-bit table and phase arithmetic: identical samples
            let d = max_abs_diff(&r.planes[0], &t.planes[0]);
            assert!(d == 0.0, "sine={args} differs by {d}");
        }
    }

    #[test]
    fn null_and_eval() {
        let r = run_source("anullsrc", "cl=5.1:r=48000:d=0.1:n=500");
        assert_eq!((r.samples(), r.planes.len(), r.rate), (4800, 6, 48000));
        assert!(r.planes.iter().all(|c| c.iter().all(|v| *v == 0.0)));
        assert_eq!(r.frames[0].2, 500);
        let r = run_source("anullsrc", "d=0.01");
        assert_eq!((r.samples(), r.planes.len(), r.rate), (441, 2, 44100));

        let r = run_source("aevalsrc", "sin(2*PI*100*t)|0.5*n/s:s=8000:d=1");
        assert_eq!((r.samples(), r.planes.len()), (8000, 2));
        assert!((r.planes[0][20] - 1.0).abs() < 1e-6);
        assert!((r.planes[1][4000] - 0.25).abs() < 1e-6);
        r.assert_contiguous();
        assert!(registry().make_filter("aevalsrc", "exprs=0|0:channel_layout=mono").is_err());
        assert!(registry().make_filter("aevalsrc", "exprs=bogus(1)").is_err());
        if let Some(t) = ffmpeg_filter("aevalsrc=0.3*sin(2*PI*440*t)|0.2*cos(2*PI*t*100):s=16000:d=0.5", &[], 2, &[]) {
            let r = run_source("aevalsrc", "0.3*sin(2*PI*440*t)|0.2*cos(2*PI*t*100):s=16000:d=0.5");
            assert_eq!(r.samples(), t.planes[0].len());
            assert!(max_abs_diff(&r.planes[0], &t.planes[0]) < 1e-6 && max_abs_diff(&r.planes[1], &t.planes[1]) < 1e-6);
        }
    }

    /// Mean power (dB) of `x` in the octave around `f`, by a crude DFT probe.
    fn band_db(x: &[f32], f: f64, rate: f64) -> f64 {
        let mut p = 0.0;
        for k in 0..16 {
            let fk = f * 2f64.powf((k as f64 - 7.5) / 16.0);
            p += tone_amplitude(x, fk, rate).powi(2);
        }
        10.0 * (p / 16.0).log10()
    }

    #[test]
    fn noise_colours() {
        let slope = |color: &str| -> f64 {
            let r = run_source("anoisesrc", &format!("color={color}:seed=7:d=4:r=48000"));
            assert_eq!(r.samples(), 192000);
            assert!(peak(&r.planes[0]) <= 1.0);
            assert!(rms(&r.planes[0]) > 0.01, "{color} is too quiet");
            // dB per octave between 250 Hz and 8 kHz (5 octaves)
            (band_db(&r.planes[0], 8000.0, 48000.0) - band_db(&r.planes[0], 250.0, 48000.0)) / 5.0
        };
        for (c, want) in [("white", 0.0), ("pink", -3.0), ("brown", -6.0), ("blue", 3.0), ("violet", 6.0)] {
            let s = slope(c);
            assert!((s - want).abs() < 1.2, "{c}: {s:.2} dB/octave, expected {want}");
        }
        // deterministic with a seed, scaled by amplitude
        let a = run_source("anoisesrc", "seed=3:d=0.1:amplitude=0.25");
        let b = run_source("anoisesrc", "seed=3:d=0.1:a=0.25");
        assert_eq!(a.planes, b.planes);
        assert!(peak(&a.planes[0]) <= 0.25 && peak(&a.planes[0]) > 0.2);
        assert_ne!(run_source("anoisesrc", "seed=4:d=0.1").planes, run_source("anoisesrc", "seed=3:d=0.1").planes);
        let v = run_source("anoisesrc", "c=velvet:seed=1:d=1:density=0.1");
        let nz = v.planes[0].iter().filter(|s| **s != 0.0).count() as f64 / 48000.0;
        assert!((nz - 0.1).abs() < 0.02);
    }
}
