//! Headphone and "sound design" effects: `earwax`, `crossfeed`, `acrusher`, `apulsator`.
//!
//! ffmpeg's help and documentation name the parameters; the exact curves were measured
//! with impulses, ramps and noise sent through the program.
use crate::util::{audio_inputs, desc, double, Ctx, Dsp64, O};
use fffmpeg_core::{
    AudioData, AudioFormatPref, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result,
};
use std::f64::consts::{PI, TAU};

/// A [`Dsp64`] behind a converter to stereo.
struct Stereo(Box<dyn Filter>);

impl Filter for Stereo {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn fixed_audio_input(&self) -> (Option<u32>, Option<u16>) {
        (None, Some(2))
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        need_stereo(inputs)?;
        self.0.configure(inputs)
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        self.0.push(pad, frame, out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.0.flush(out)
    }
}

fn need_stereo(inputs: &[LinkInfo]) -> Result<LinkInfo> {
    let i = audio_inputs(inputs, 1, "stereo filter")?;
    if i.channels != 2 {
        return Err(Error::arg("the filter needs a stereo input"));
    }
    Ok(i)
}

// ---------------------------------------------------------------------------------------
// earwax
// ---------------------------------------------------------------------------------------

/// Response of an ear to its own side and to the other one, in 1/128, at 44100 Hz.
const NEAR: [i32; 33] = [
    0, 0, -5, -11, -6, -12, 9, -2, 22, -10, 7, -18, -5, -6, 0, 23, 7, 4, -3, -29, -7, 1, -5, -3, -1, 3, 1, 0, 5, 3, -5,
    -11, -6,
];
const FAR: [i32; 33] = [
    0, 4, 0, 0, 6, 6, -4, -7, -14, 15, 6, 15, -14, 1, 2, -20, -3, -11, 12, 30, 6, -7, -2, -5, -4, 6, 9, -5, -2, 3, -1,
    4, 4,
];

#[derive(Default)]
struct Earwax {
    /// The last samples of both sides.
    past: [Vec<i16>; 2],
}

impl Filter for Earwax {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn audio_format_pref(&self) -> AudioFormatPref {
        AudioFormatPref::Input
    }
    fn fixed_audio_input(&self) -> (Option<u32>, Option<u16>) {
        (Some(44100), Some(2))
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = need_stereo(inputs)?;
        self.past = [vec![0; NEAR.len() - 1], vec![0; NEAR.len() - 1]];
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut a = frame.into_audio()?;
        let ch = a.data.to_s16();
        let [l, r] = &ch[..] else { return Err(Error::invalid("earwax: frame is not stereo")) };
        for (past, new) in self.past.iter_mut().zip([l, r]) {
            past.extend_from_slice(new);
        }
        let taps = NEAR.len();
        let part =
            |x: &[i16], h: &[i32; 33]| -> i32 { x.iter().rev().zip(h).map(|(v, c)| *v as i32 * c).sum::<i32>() >> 7 };
        let side = |own: &[i16], other: &[i16]| -> Vec<i16> {
            own.windows(taps)
                .zip(other.windows(taps))
                .map(|(a, b)| (part(a, &NEAR) + part(b, &FAR)).clamp(-32768, 32767) as i16)
                .collect()
        };
        let res = vec![side(&self.past[0], &self.past[1]), side(&self.past[1], &self.past[0])];
        for past in &mut self.past {
            let n = past.len().saturating_sub(taps - 1);
            past.drain(..n);
        }
        a.data = AudioData::S16(res);
        a.blocks.clear();
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// crossfeed
// ---------------------------------------------------------------------------------------

/// Takes the treble out of the difference of the two sides (a high shelf).
struct Crossfeed {
    range: f64,
    strength: f64,
    slope: f64,
    level_in: f64,
    level_out: f64,
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

fn make_crossfeed(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    if o.int(&["block_size", "b"], 0)? != 0 {
        return Err(Error::unsupported("crossfeed: block_size is not supported"));
    }
    Ok(Box::new(Stereo(double(Crossfeed {
        strength: o.num_in(&["strength"], 0.2, 0.0, 1.0)?,
        range: o.num_in(&["range"], 0.5, 0.0, 1.0)?,
        slope: o.num_in(&["slope"], 0.5, 0.01, 1.0)?,
        level_in: o.num_in(&["level_in"], 0.9, 0.0, 1.0)?,
        level_out: o.num_in(&["level_out"], 1.0, 0.0, 1.0)?,
        b: [0.0; 3],
        a: [0.0; 2],
        z: [0.0; 2],
    })?)))
}

impl Dsp64 for Crossfeed {
    fn setup(&mut self, rate: u32, _channels: usize) -> Result<()> {
        let g = 10f64.powf(-30.0 * self.strength / 40.0);
        let w = TAU * (1.0 - self.range) * 2100.0 / rate.max(1) as f64;
        let (sin, cos) = w.sin_cos();
        let alpha = sin / 2.0 * ((g + 1.0 / g) * (1.0 / self.slope - 1.0) + 2.0).sqrt();
        let q = 2.0 * g.sqrt() * alpha;
        let a0 = (g + 1.0) + (g - 1.0) * cos + q;
        self.a = [-2.0 * ((g - 1.0) + (g + 1.0) * cos) / a0, ((g + 1.0) + (g - 1.0) * cos - q) / a0];
        self.b = [
            g * ((g + 1.0) - (g - 1.0) * cos + q) / a0,
            2.0 * g * ((g - 1.0) - (g + 1.0) * cos) / a0,
            g * ((g + 1.0) - (g - 1.0) * cos - q) / a0,
        ];
        self.z = [0.0; 2];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let [l, r] = ch else { return };
        for (l, r) in l.iter_mut().zip(r) {
            let mid = (*l + *r) * self.level_in * 0.5;
            let x = (*l - *r) * self.level_in * 0.5;
            let y = self.b[0] * x + self.z[0];
            self.z = [self.b[1] * x + self.z[1] - self.a[0] * y, self.b[2] * x - self.a[1] * y];
            *l = (mid + y) * self.level_out;
            *r = (mid - y) * self.level_out;
        }
    }
}

// ---------------------------------------------------------------------------------------
// acrusher
// ---------------------------------------------------------------------------------------

struct Crusher {
    level_in: f64,
    level_out: f64,
    /// Largest step of the reduced resolution.
    top: f64,
    log: bool,
    mix: f64,
    dc: f64,
    aa: f64,
    samples: f64,
    /// Lowest and highest hold time of the oscillator, and its rate.
    lfo: Option<(f64, f64, f64)>,
    rate: f64,
    pos: u64,
    /// Per channel: samples since the last one was taken, and that one.
    held: Vec<(f64, f64)>,
}

fn make_acrusher(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let bits = o.num_in(&["bits"], 8.0, 1.0, 64.0)?;
    let samples = o.num_in(&["samples"], 1.0, 1.0, 250.0)?;
    let range = o.num_in(&["lforange"], 20.0, 1.0, 250.0)?;
    let speed = o.num_in(&["lforate"], 0.3, 0.01, 200.0)?;
    let (mut lo, mut hi) = (samples - range / 2.0, samples + range / 2.0);
    if lo < 1.0 {
        (lo, hi) = (1.0, 1.0 + range);
    } else if hi > 250.0 {
        (lo, hi) = (250.0 - range, 250.0);
    }
    double(Crusher {
        level_in: o.num_in(&["level_in"], 1.0, 0.015625, 64.0)?,
        level_out: o.num_in(&["level_out"], 1.0, 0.015625, 64.0)?,
        top: 2f64.powf(bits) - 1.0,
        log: o.choice(&["mode"], &["lin", "log"], 0)? == 1,
        mix: o.num_in(&["mix"], 0.5, 0.0, 1.0)?,
        dc: o.num_in(&["dc"], 1.0, 0.25, 4.0)?,
        aa: o.num_in(&["aa"], 0.5, 0.0, 1.0)?,
        samples,
        lfo: o.flag(&["lfo"], false).then_some((lo, hi, speed)),
        rate: 44100.0,
        pos: 0,
        held: Vec::new(),
    })
}

impl Crusher {
    /// The step below `v` and how far the value is on its way to the next one; `aa` is the
    /// part of a step that is a slope.
    fn step(&self, v: f64) -> (f64, f64) {
        let k = v.floor();
        let t = v - k;
        let flat = (1.0 - self.aa) / 2.0;
        if self.aa <= 0.0 {
            (v.round(), 0.0)
        } else if t < flat {
            (k, 0.0)
        } else if t > 1.0 - flat {
            (k + 1.0, 0.0)
        } else {
            (k, 0.5 + 0.5 * (PI * (t - 0.5) / self.aa).sin())
        }
    }
    fn reduce(&self, x: f64) -> f64 {
        // the positive half is made larger before the steps and smaller after
        let dc = if x > 0.0 { self.dc } else { 1.0 / self.dc };
        let v = (x * dc).abs();
        let y = if !self.log {
            let (k, f) = self.step(v * self.top);
            (k + f) / self.top
        } else if v == 0.0 {
            0.0
        } else {
            let c = (self.top / 2.0).sqrt();
            let (k, f) = self.step(c * v.ln() + c * c);
            let level = |k: f64| (k / c - c).exp();
            level(k) + (level(k + 1.0) - level(k)) * f
        };
        y.copysign(x) / dc
    }
}

impl Dsp64 for Crusher {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.rate = rate.max(1) as f64;
        self.held = vec![(0.0, 0.0); channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let n = ch.first().map_or(0, |c| c.len());
        for i in 0..n {
            let every = match self.lfo {
                None => self.samples,
                Some((lo, hi, speed)) => {
                    let phase = (self.pos as f64 * speed / self.rate).fract();
                    (lo + hi) / 2.0 + (hi - lo) / 2.0 * (TAU * phase).sin()
                }
            }
            .round();
            self.pos += 1;
            for c in 0..ch.len().min(self.held.len()) {
                let x = ch[c][i] * self.level_in;
                let (count, last) = &mut self.held[c];
                *count += 1.0;
                if *count >= every {
                    (*count, *last) = (0.0, x);
                }
                let v = *last * self.mix + x * (1.0 - self.mix);
                ch[c][i] = (self.reduce(v) * (1.0 - self.mix) + v * self.mix) * self.level_out;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// apulsator
// ---------------------------------------------------------------------------------------

struct Pulsator {
    level_in: f64,
    level_out: f64,
    mode: usize,
    amount: f64,
    offset: [f64; 2],
    width: f64,
    hz: f64,
    rate: f64,
    turn: f64,
}

fn make_apulsator(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let bpm = o.num_in(&["bpm"], 120.0, 30.0, 300.0)?;
    let ms = o.int_in(&["ms"], 500, 10, 2000)?;
    let hz = o.num_in(&["hz"], 2.0, 0.01, 100.0)?;
    Ok(Box::new(Stereo(double(Pulsator {
        level_in: o.num_in(&["level_in"], 1.0, 0.015625, 64.0)?,
        level_out: o.num_in(&["level_out"], 1.0, 0.015625, 64.0)?,
        mode: o.choice(&["mode"], &["sine", "triangle", "square", "sawup", "sawdown"], 0)?,
        amount: o.num_in(&["amount"], 1.0, 0.0, 1.0)?,
        offset: [o.num_in(&["offset_l"], 0.0, 0.0, 1.0)?, o.num_in(&["offset_r"], 0.5, 0.0, 1.0)?],
        width: o.num_in(&["width"], 1.0, 0.0, 2.0)?,
        hz: match o.choice(&["timing"], &["bpm", "ms", "hz"], 2)? {
            0 => bpm / 60.0,
            1 => 1000.0 / ms as f64,
            _ => hz,
        },
        rate: 44100.0,
        turn: 0.0,
    })?)))
}

impl Dsp64 for Pulsator {
    fn setup(&mut self, rate: u32, _channels: usize) -> Result<()> {
        self.rate = rate.max(1) as f64;
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let mut turn = self.turn;
        for (c, offset) in ch.iter_mut().zip(self.offset) {
            turn = self.turn;
            for v in c.iter_mut() {
                // the pulse is `width` of a turn long and starts over when it is through
                let p = (turn / self.width.max(0.01) + offset).fract();
                turn = (turn + self.hz / self.rate).fract();
                let gain = match self.mode {
                    0 => 0.5 + 0.5 * (TAU * p).sin(),
                    1 => match p {
                        p if p < 0.25 => 0.5 + 2.0 * p,
                        p if p < 0.75 => 1.5 - 2.0 * p,
                        p => 2.0 * p - 1.5,
                    },
                    2 => f64::from(p >= 0.5),
                    3 => p,
                    _ => 1.0 - p,
                };
                *v = *v * self.level_in * (gain * self.amount + 1.0 - self.amount) * self.level_out;
            }
        }
        self.turn = turn;
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc("earwax", "Widen the stereo image.", "A->A", &[], |_| Ok(Box::new(Earwax::default()))));
    reg.add_filter(desc(
        "crossfeed",
        "Apply headphone crossfeed filter.",
        "A->A",
        &["strength", "range", "slope", "level_in", "level_out", "block_size"],
        make_crossfeed,
    ));
    reg.add_filter(desc(
        "acrusher",
        "Reduce audio bit resolution.",
        "A->A",
        &["level_in", "level_out", "bits", "mix", "mode", "dc", "aa", "samples", "lfo", "lforange", "lforate"],
        make_acrusher,
    ));
    reg.add_filter(desc(
        "apulsator",
        "Audio pulsator.",
        "A->A",
        &["level_in", "level_out", "mode", "amount", "offset_l", "offset_r", "width", "timing", "bpm", "ms", "hz"],
        make_apulsator,
    ));
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;

    #[test]
    fn effects_match_ffmpeg() {
        let x = vec![noise(5, 30000, 0.8), noise(6, 30000, 0.8)];
        for (name, args, tol) in [
            ("crossfeed", "", 1e-6),
            ("crossfeed", "strength=0.7:range=0.8:slope=0.3:level_in=0.6:level_out=0.9", 1e-6),
            ("acrusher", "", 1e-6),
            ("acrusher", "bits=4:mix=0.3:samples=10:level_in=1.5:level_out=0.7", 1e-6),
            ("acrusher", "bits=5:mode=log:aa=1:mix=0.1:dc=2", 1e-6),
            ("acrusher", "samples=30:lfo=1:lforate=4:mix=0.6", 1e-6),
            ("apulsator", "", 1e-6),
            ("apulsator", "mode=triangle:hz=5:amount=0.5", 1e-6),
            ("apulsator", "mode=sawup:hz=5:width=0.7:level_in=0.5:offset_l=0.2", 1e-6),
            ("earwax", "", 1e-6),
        ] {
            // (earwax works on 16-bit samples)
            let x: Vec<Vec<f32>> = if name == "earwax" {
                x.iter().map(|c| c.iter().map(|v| (v * 32767.0).round() / 32768.0).collect()).collect()
            } else {
                x.clone()
            };
            run_chunk_invariant(name, args, 44100, &x);
            assert_matches_ffmpeg(name, args, 44100, &x, tol, 0);
        }
    }

    #[test]
    fn stereo_only() {
        let x = vec![noise(5, 100, 0.8)];
        for name in ["earwax", "crossfeed", "apulsator"] {
            assert!(run_graph(name, "", &[In { rate: 44100, planes: &x, start: 0 }], Chunk::Whole).is_err());
        }
    }
}
