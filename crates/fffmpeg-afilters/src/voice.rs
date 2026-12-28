//! `asubboost`, `speechnorm`, `deesser` and `anlmdn`.
//!
//! ffmpeg's help names the parameters; what they do was measured with impulses, steps and
//! noise sent through the program. `deesser` is the algorithm of Airwindows' DeEss (Chris
//! Johnson, MIT licence).
use crate::util::{audio_inputs, default_layout, desc, double, into_f64, pts_in_samples, simple, Ctx, Dsp, Dsp64, O};
use fffmpeg_core::{
    AudioData, AudioFrame, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result,
    SampleFormat,
};
use std::collections::VecDeque;
use std::f64::consts::TAU;

/// The channels that a `channels` option selects.
fn pick_channels(sel: &str, channels: usize) -> Result<Vec<bool>> {
    let sel = sel.trim();
    if sel.is_empty() || sel == "all" {
        return Ok(vec![true; channels]);
    }
    let names = default_layout(channels);
    let mut on = vec![false; channels];
    for name in sel.split(['|', '+', ',']) {
        match names.iter().position(|n| *n == name.trim()) {
            Some(i) => on[i] = true,
            None => return Err(Error::arg(format!("channel '{name}' does not exist in the input"))),
        }
    }
    Ok(on)
}

// ---------------------------------------------------------------------------------------
// asubboost
// ---------------------------------------------------------------------------------------

#[derive(Clone, Default)]
struct SubState {
    echo: Vec<f64>,
    at: usize,
    x: [f64; 2],
    y: [f64; 2],
    gain: f64,
}

/// Adds the low frequencies of the sound and its echoes, as loud as there is room for.
struct SubBoost {
    dry: f64,
    wet: f64,
    boost: f64,
    decay: f64,
    feedback: f64,
    cutoff: f64,
    slope: f64,
    delay: f64,
    channels: String,
    b: f64,
    a: [f64; 2],
    on: Vec<bool>,
    state: Vec<SubState>,
}

fn make_asubboost(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    double(SubBoost {
        dry: o.num_in(&["dry"], 1.0, 0.0, 1.0)?,
        wet: o.num_in(&["wet"], 1.0, 0.0, 1.0)?,
        boost: o.num_in(&["boost"], 2.0, 1.0, 12.0)?,
        decay: o.num_in(&["decay"], 0.0, 0.0, 1.0)?,
        feedback: o.num_in(&["feedback"], 0.9, 0.0, 1.0)?,
        cutoff: o.num_in(&["cutoff"], 100.0, 50.0, 900.0)?,
        slope: o.num_in(&["slope"], 0.5, 0.0001, 1.0)?,
        delay: o.num_in(&["delay"], 20.0, 1.0, 100.0)?,
        channels: o.string(&["channels"], "all"),
        b: 0.0,
        a: [0.0; 2],
        on: Vec::new(),
        state: Vec::new(),
    })
}

impl Dsp64 for SubBoost {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        let rate = rate.max(1) as f64;
        self.on = pick_channels(&self.channels, channels)?;
        let (sin, cos) = (TAU * self.cutoff / rate).sin_cos();
        let alpha = sin / 2.0 * (2.0 * (1.0 / self.slope - 1.0) + 2.0).sqrt();
        self.b = (1.0 - cos) / 2.0 / (1.0 + alpha);
        self.a = [-2.0 * cos / (1.0 + alpha), (1.0 - alpha) / (1.0 + alpha)];
        let echo = vec![0.0; ((rate * self.delay / 1000.0) as usize).max(1)];
        self.state = vec![SubState { echo, ..SubState::default() }; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        // the gain follows its goal by so much with every sample
        const RATE: f64 = 1e-5;
        for ((ch, s), _) in ch.iter_mut().zip(&mut self.state).zip(&self.on).filter(|(_, on)| **on) {
            for v in ch {
                let x = *v * self.feedback + s.echo[s.at] * self.decay;
                s.echo[s.at] = x;
                s.at = (s.at + 1) % s.echo.len();
                let y = self.b * (x + 2.0 * s.x[0] + s.x[1]) - self.a[0] * s.y[0] - self.a[1] * s.y[1];
                s.x = [x, s.x[0]];
                s.y = [y, s.y[0]];
                let dry = *v * self.dry;
                let room = if y == 0.0 { self.boost } else { (1.0 - dry.abs()).max(0.0) / y.abs() };
                let goal = room.min(self.boost);
                s.gain = if s.gain > goal {
                    goal * (1.0 - RATE) + s.gain * RATE
                } else {
                    goal * RATE + s.gain * (1.0 - RATE)
                };
                *v = (dry + y * s.gain) * self.wet;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// deesser
// ---------------------------------------------------------------------------------------

#[derive(Clone, Default)]
struct Ess {
    past: [f64; 2],
    /// Low-pass and gain reduction; two of each that take turns.
    low: [f64; 2],
    ratio: [f64; 2],
    turn: usize,
}

struct DeEsser {
    intensity: f64,
    max: f64,
    frequency: f64,
    mode: usize,
    /// The first two for the sample rate.
    sense: f64,
    low: f64,
    most: f64,
    state: Vec<Ess>,
}

fn make_deesser(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    double(DeEsser {
        intensity: o.num_in(&["i"], 0.0, 0.0, 1.0)?,
        max: o.num_in(&["m"], 0.5, 0.0, 1.0)?,
        frequency: o.num_in(&["f"], 0.5, 0.0, 1.0)?,
        mode: o.choice(&["s"], &["i", "o", "e"], 1)?,
        sense: 0.0,
        low: 0.0,
        most: 0.0,
        state: Vec::new(),
    })
}

impl Dsp64 for DeEsser {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        let scale = rate.max(1) as f64 / 44100.0;
        let scale = scale.max(1.0 / scale);
        self.sense = self.intensity.powi(5) * (8192.0 / scale);
        self.most = 1.0 / 10f64.powf((self.max - 1.0) * 48.0 / 20.0);
        self.low = self.frequency * self.frequency / scale;
        self.state = vec![Ess { ratio: [1.0; 2], ..Ess::default() }; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        for (ch, s) in ch.iter_mut().zip(&mut self.state) {
            for v in ch {
                let x = *v;
                let step = x - s.past[0];
                let bend = step * (step / 1.3) - (s.past[0] - s.past[1]) * (step / 1.3);
                s.past = [x, s.past[0]];
                let sense = (bend * (bend / 1.3)).abs();
                let attack = 7.0 + sense * 1024.0;
                let sense = (1.0 + self.sense * self.sense * sense).min(self.sense);
                let recovery = 1.0 + 0.01 / sense;
                let follow = (1.0 - x.abs()) * self.low;
                let (low, ratio) = (&mut s.low[s.turn], &mut s.ratio[s.turn]);
                s.turn ^= 1;
                *low = *low * (1.0 - follow) + x * follow;
                let next = if *ratio < sense {
                    (*ratio * attack + sense) / (attack + 1.0)
                } else {
                    1.0 + (*ratio - 1.0) / recovery
                };
                *ratio = next.min(self.most);
                let y = *low + (x - *low) / *ratio;
                *v = match self.mode {
                    0 => x,
                    1 => y,
                    _ => x - y,
                };
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// anlmdn
// ---------------------------------------------------------------------------------------

const EXP_STEPS: usize = 1 << 20;

/// Non-local means: every sample becomes the average of those around it whose
/// surroundings look the same. The output is late by the reach of the filter.
struct Nlm {
    strength: f64,
    patch: f64,
    research: f64,
    smooth: f64,
    mode: usize,
    k: usize,
    s: usize,
    scale: f64,
    /// `exp(-x)` for `x` from 0 to `smooth`.
    exp: Vec<f32>,
    /// Per channel: the last `2 * (k + s)` samples and the distances for each shift.
    past: Vec<Vec<f32>>,
    dist: Vec<Vec<f64>>,
}

fn make_anlmdn(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let time = |names: &[&str], default: f64, lo: f64, hi: f64| -> Result<f64> {
        let v = o.secs(names)?.unwrap_or(default);
        if (lo..=hi).contains(&v) {
            Ok(v)
        } else {
            Err(Error::arg(format!("anlmdn: '{}' is out of range [{lo} - {hi}]", names[0])))
        }
    };
    simple(Nlm {
        strength: o.num_in(&["strength", "s"], 1e-5, 1e-5, 10000.0)?,
        patch: time(&["patch", "p"], 0.002, 0.001, 0.1)?,
        research: time(&["research", "r"], 0.006, 0.002, 0.3)?,
        mode: o.choice(&["output", "o"], &["i", "o", "n"], 1)?,
        smooth: o.num_in(&["smooth", "m"], 11.0, 1.0, 1000.0)?,
        k: 0,
        s: 0,
        scale: 0.0,
        exp: Vec::new(),
        past: Vec::new(),
        dist: Vec::new(),
    })
}

impl Dsp for Nlm {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.k = (self.patch * rate as f64).round() as usize;
        self.s = (self.research * rate as f64).round() as usize;
        self.scale = 65536.0 / (4 * self.k + 2) as f64 / self.strength.sqrt();
        let step = self.smooth / EXP_STEPS as f64;
        self.exp = (0..EXP_STEPS).map(|i| (-(i as f64) * step).exp() as f32).collect();
        self.past = vec![vec![0.0; 2 * (self.k + self.s)]; channels];
        self.dist = vec![vec![0.0; 2 * self.s + 1]; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let (k, s) = (self.k, self.s);
        let index = self.scale * EXP_STEPS as f64 / self.smooth;
        for ((ch, x), dist) in ch.iter_mut().zip(&mut self.past).zip(&mut self.dist) {
            let n = ch.len();
            x.extend_from_slice(ch);
            // x[i + k + s] belongs to output i
            let mut sum: Vec<f32> = x[k + s..k + s + n].to_vec();
            let mut weight = vec![1f32; n];
            for shift in (0..=2 * s).filter(|j| *j != s) {
                let d = &mut dist[shift];
                // old and new end of the patches, `s` is a shift of zero
                let (a, b) = (&x[s..], &x[shift..]);
                for i in 0..n {
                    let new = (a[i + 2 * k] - b[i + 2 * k]) as f64;
                    *d += new * new;
                    let at = (d.max(0.0) * index) as usize;
                    if let Some(w) = self.exp.get(at) {
                        sum[i] += w * b[i + k];
                        weight[i] += w;
                    }
                    let old = (a[i] - b[i]) as f64;
                    *d -= old * old;
                }
            }
            for (i, v) in ch.iter_mut().enumerate() {
                let input = x[i + k + s];
                let mean = sum[i] / weight[i];
                *v = match self.mode {
                    0 => input,
                    1 => mean,
                    _ => input - mean,
                };
            }
            x.drain(..n);
        }
    }
}

// ---------------------------------------------------------------------------------------
// speechnorm
// ---------------------------------------------------------------------------------------

/// Quieter half-waves than this do not end.
const SILENCE: f64 = 1.0 / 32768.0;

/// A stretch between two changes of sign.
#[derive(Clone, Copy, Default)]
struct HalfWave {
    len: usize,
    max: f64,
    square: f64,
}

struct Voice {
    on: bool,
    positive: bool,
    open: HalfWave,
    closed: VecDeque<HalfWave>,
    /// The last one of them was ended by the end of the stream.
    cut: bool,
    gain: f64,
    /// What is left of the half-wave in work.
    left: usize,
    /// Samples of the buffer that have their gain.
    ready: usize,
}

/// One gain for each half-wave, which brings its peak to a common level.
struct SpeechNorm {
    peak: f64,
    expansion: f64,
    compression: f64,
    threshold: f64,
    raise: f64,
    fall: f64,
    invert: bool,
    link: bool,
    rms: f64,
    channels: String,
    rate: u32,
    mask: u64,
    voices: Vec<Voice>,
    buf: Vec<Vec<f64>>,
    /// Input frames (`link` works on each of them).
    frames: VecDeque<usize>,
    common: f64,
    next: Option<i64>,
    /// The samples are single precision floats.
    single: bool,
    /// Lengths of the frames that have not gone out.
    due: VecDeque<usize>,
}

fn make_speechnorm(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    Ok(Box::new(SpeechNorm {
        peak: o.num_in(&["peak", "p"], 0.95, 0.0, 1.0)?,
        expansion: o.num_in(&["expansion", "e"], 2.0, 1.0, 50.0)?,
        compression: o.num_in(&["compression", "c"], 2.0, 1.0, 50.0)?,
        threshold: o.num_in(&["threshold", "t"], 0.0, 0.0, 1.0)?,
        raise: o.num_in(&["raise", "r"], 0.001, 0.0, 1.0)?,
        fall: o.num_in(&["fall", "f"], 0.001, 0.0, 1.0)?,
        rms: o.num_in(&["rms", "m"], 0.0, 0.0, 1.0)?,
        invert: o.flag(&["invert", "i"], false),
        link: o.flag(&["link", "l"], false),
        channels: o.string(&["channels", "h"], "all"),
        rate: 0,
        mask: 0,
        voices: Vec::new(),
        buf: Vec::new(),
        frames: VecDeque::new(),
        common: 1.0,
        next: None,
        single: true,
        due: VecDeque::new(),
    }))
}

impl SpeechNorm {
    fn gain(&self, w: &HalfWave, before: f64) -> f64 {
        let mut most = if w.max > 0.0 { self.expansion.min(self.peak / w.max) } else { self.expansion };
        let rms = (w.square / w.len.max(1) as f64).sqrt();
        if self.rms > 0.0 && rms > 0.0 {
            most = most.min(self.rms / rms);
        }
        let raise = if self.invert { w.max <= self.threshold } else { w.max >= self.threshold };
        most.min(if raise { before + self.raise } else { (before - self.fall).max(1.0 / self.compression) })
    }

    /// Give gains to all samples whose half-waves are known.
    fn work(&mut self, end: bool) {
        if !self.link {
            for c in 0..self.voices.len() {
                while let Some(w) = self.voices[c].closed.pop_front() {
                    let gain = self.gain(&w, self.voices[c].gain);
                    let v = &mut self.voices[c];
                    v.gain = gain;
                    if v.on {
                        self.buf[c][v.ready..v.ready + w.len].iter_mut().for_each(|s| *s *= gain);
                    }
                    v.ready += w.len;
                }
            }
            return;
        }
        while let Some(&frame) = self.frames.front() {
            for c in 0..self.voices.len() {
                if self.voices[c].left == 0 {
                    let Some(w) = self.voices[c].closed.pop_front() else { return };
                    let gain = self.gain(&w, self.voices[c].gain);
                    (self.voices[c].gain, self.voices[c].left) = (gain, w.len);
                }
            }
            let n = self.voices.iter().map(|v| v.left).min().unwrap_or(0).min(frame);
            // the gain moves to what the next half-waves need
            if !end && self.voices.iter().any(|v| v.left == n && v.closed.is_empty()) {
                return;
            }
            let gains = self.voices.iter().filter(|v| v.on).flat_map(|v| {
                // (as in ffmpeg not to the last one, which the end of the stream has cut)
                let next = v.closed.front().filter(|_| v.left == n && !(v.cut && v.closed.len() == 1));
                let next = next.map(|w| self.gain(w, v.gain));
                [Some(v.gain), next]
            });
            let goal = gains.flatten().fold(f64::INFINITY, f64::min);
            if goal.is_finite() {
                let step = goal - self.common;
                for (v, buf) in self.voices.iter().zip(&mut self.buf).filter(|(v, _)| v.on) {
                    for (i, s) in buf[v.ready..v.ready + n].iter_mut().enumerate() {
                        *s *= self.common + step * (i as f64 / n as f64);
                    }
                }
                self.common = goal;
            }
            for v in &mut self.voices {
                v.left -= n;
                v.ready += n;
            }
            match frame - n {
                0 => {
                    self.frames.pop_front();
                }
                rest => self.frames[0] = rest,
            }
        }
    }

    /// Pass on the frames that are done.
    fn emit(&mut self, out: &mut FilterOutput) {
        while let Some(&n) = self.due.front() {
            if self.voices.iter().any(|v| v.ready < n) {
                return;
            }
            self.due.pop_front();
            self.voices.iter_mut().for_each(|v| v.ready -= n);
            let data = self.buf.iter_mut().map(|b| b.drain(..n));
            let data = if self.single {
                AudioData::F32(data.map(|b| b.map(|v| v as f32).collect()).collect())
            } else {
                AudioData::F64(data.map(|b| b.collect()).collect())
            };
            let mut a = AudioFrame::new(data, self.rate);
            a.planar_float = self.single;
            a.channel_mask = self.mask;
            a.pts = self.next;
            self.next = self.next.map(|p| p + n as i64);
            out.push((0, Frame::Audio(a)));
        }
    }
}

impl Filter for SpeechNorm {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn wants_source_frames(&self) -> bool {
        true
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "speechnorm")?;
        self.rate = i.sample_rate;
        let on = pick_channels(&self.channels, i.channels as usize)?;
        self.voices = on
            .into_iter()
            .map(|on| Voice {
                on,
                positive: true,
                open: HalfWave::default(),
                closed: VecDeque::new(),
                cut: false,
                gain: self.expansion,
                left: 0,
                ready: 0,
            })
            .collect();
        self.buf = vec![Vec::new(); self.voices.len()];
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        self.single = !matches!(&frame, Frame::Audio(a) if a.format() == SampleFormat::F64);
        let (mut a, data) = into_f64(frame)?;
        a.data = AudioData::F64(Vec::new());
        if self.next.is_none() {
            self.next = Some(pts_in_samples(&a).unwrap_or(0));
        }
        self.mask = a.channel_mask;
        let n = data.first().map_or(0, |c| c.len());
        if n == 0 {
            return Ok(());
        }
        self.frames.push_back(n);
        self.due.push_back(n);
        for ((x, v), buf) in data.iter().zip(&mut self.voices).zip(&mut self.buf) {
            for &x in x {
                let positive = x >= 0.0;
                if positive != v.positive && v.open.max > SILENCE {
                    v.closed.push_back(std::mem::take(&mut v.open));
                }
                v.positive = positive;
                v.open.len += 1;
                v.open.max = v.open.max.max(x.abs());
                v.open.square += x * x;
            }
            // (one without an end)
            if v.open.len as f64 > self.rate as f64 / 10.0 {
                v.closed.push_back(std::mem::take(&mut v.open));
            }
            buf.extend_from_slice(x);
        }
        self.work(false);
        self.emit(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        for v in &mut self.voices {
            if v.open.len > 0 {
                v.cut = true;
                v.closed.push_back(std::mem::take(&mut v.open));
            }
        }
        self.work(true);
        self.emit(out);
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "asubboost",
        "Boost subwoofer frequencies.",
        "A->A",
        &["dry", "wet", "boost", "decay", "feedback", "cutoff", "slope", "delay", "channels"],
        make_asubboost,
    ));
    reg.add_filter(desc("deesser", "Apply de-essing to the audio.", "A->A", &["i", "m", "f", "s"], make_deesser));
    reg.add_filter(desc(
        "anlmdn",
        "Reduce broadband noise from stream using Non-Local Means.",
        "A->A",
        &["strength", "patch", "research", "output", "smooth"],
        make_anlmdn,
    ));
    reg.add_filter(desc(
        "speechnorm",
        "Speech Normalizer.",
        "A->A",
        &["peak", "expansion", "compression", "threshold", "raise", "fall", "channels", "invert", "link", "rms"],
        make_speechnorm,
    ));
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;

    /// Noise that changes its level and sign every now and then.
    fn bursts(seed: u64) -> Vec<f32> {
        let x = noise(seed, 40000, 1.0);
        let level = |i: usize| [0.02, 0.7, 0.1, 0.3, 0.95, 0.0][(i / 777 + seed as usize) % 6];
        x.iter().enumerate().map(|(i, v)| if i / 90 % 3 == 0 { v.abs() } else { *v } * level(i)).collect()
    }

    #[test]
    fn voice_filters_match_ffmpeg() {
        let x = vec![bursts(5), bursts(6)];
        for (name, args, rate) in [
            ("asubboost", "", 44100),
            ("asubboost", "boost=12:decay=1:feedback=1:cutoff=400:slope=.8:dry=.5:wet=.7:channels=FR", 48000),
            ("asubboost", "boost=8:decay=.9:delay=1.37", 11025),
            ("deesser", "", 44100),
            ("deesser", "i=.9:m=.9:f=.8", 96000),
            ("deesser", "i=.5:m=.1:f=.2:s=e", 8000),
            ("anlmdn", "", 44100),
            ("anlmdn", "s=.001:p=0.003:r=0.005:m=20", 16000),
            ("anlmdn", "s=1:o=n", 11025),
        ] {
            run_chunk_invariant(name, args, rate, &x);
            assert_matches_ffmpeg(name, args, rate, &x, 1e-6, 0);
        }
    }

    #[test]
    fn speechnorm_matches_ffmpeg() {
        let x = vec![bursts(7), bursts(8)];
        for args in [
            "",
            "e=8:r=.2:f=.3:c=5:t=.2",
            "e=8:r=.2:f=.3:c=5:t=.2:i=1:m=.1",
            "e=8:r=.1:f=.1:c=5:t=.3:h=FR",
            "e=8:r=.1:f=.1:c=5:t=.3:l=1:m=.2",
            "e=8:r=.1:l=1:h=FL",
            "p=.5:e=1:c=9:t=1:f=.02",
        ] {
            run_chunk_invariant_frames(args, &x);
        }
    }

    /// (what is linked depends on the frames: use the size of ffmpeg's raw audio reader)
    fn run_chunk_invariant_frames(args: &str, x: &[Vec<f32>]) {
        let Some(theirs) = ffmpeg_af(&format!("asetnsamples=1000:p=0,speechnorm={args}"), 44100, x) else { return };
        let ours = run("speechnorm", args, 44100, x, Chunk::Fixed(1000));
        for (a, b) in ours.planes.iter().zip(&theirs) {
            assert_eq!(a.len(), b.len(), "{args}");
            // (behind the last half-wave ffmpeg uses left-over data with `link`)
            let n = if args.contains("l=1") { a.len() - 400 } else { a.len() };
            let d = max_abs_diff(&a[..n], &b[..n]);
            assert!(d < 1e-6, "{args}: {d}");
        }
    }
}
