//! Dynamics processors: `acompressor`, `agate`, `alimiter`, `compand`, `dynaudnorm`,
//! plus the reusable look-ahead [`Limiter`].
use crate::util::{
    audio_frame64, audio_inputs, db_to_lin, desc, double, into_f64, pts_in_samples, split_list, Ctx, Dsp64, FifoT, O,
};
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Rational, Registry, Result};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------------------
// latency compensation wrapper
// ---------------------------------------------------------------------------------------

/// Wraps a [`Dsp64`] whose output lags its input by a fixed number of samples and makes
/// the stream time-aligned again: the first `delay` output samples are dropped and the
/// processor is flushed with `delay` zero samples at the end.
struct Compensated<D: Dsp64> {
    dsp: D,
    /// Asks the processor (after `setup`) how many samples it lags.
    delay_of: fn(&D) -> usize,
    /// Called once before the delay line is flushed with silence.
    on_flush: fn(&mut D),
    delay: usize,
    skip: usize,
    rate: u32,
    channels: usize,
    pos: i64,
    first_pts: Option<i64>,
    emitted: i64,
    done: bool,
}

impl<D: Dsp64> Filter for Compensated<D> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let mut i = audio_inputs(inputs, 1, "audio filter")?;
        self.rate = i.sample_rate;
        self.channels = i.channels as usize;
        self.dsp.setup(i.sample_rate, self.channels)?;
        self.delay = (self.delay_of)(&self.dsp);
        self.skip = self.delay;
        i.time_base = Rational::new(1, self.rate as i64);
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let (a, mut data) = into_f64(frame)?;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        let n = data.first().map_or(0, |c| c.len());
        let ctx = Ctx {
            rate: self.rate,
            pos: self.pos,
            t: self.pos as f64 / self.rate.max(1) as f64,
            pts: a.pts,
            tb: a.time_base,
        };
        self.dsp.run(&mut data, &ctx);
        self.pos += n as i64;
        self.emit(data, out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        if self.delay > 0 && self.first_pts.is_some() {
            (self.on_flush)(&mut self.dsp);
            let mut z = vec![vec![0f64; self.delay]; self.channels];
            let ctx = Ctx {
                rate: self.rate,
                pos: self.pos,
                t: self.pos as f64 / self.rate.max(1) as f64,
                pts: None,
                tb: Rational::new(1, self.rate as i64),
            };
            self.dsp.run(&mut z, &ctx);
            self.emit(z, out);
        }
        self.dsp.finish();
        Ok(())
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        self.dsp.command(name, arg)
    }
}

impl<D: Dsp64> Compensated<D> {
    fn new(dsp: D, delay_of: fn(&D) -> usize, on_flush: fn(&mut D)) -> Compensated<D> {
        Compensated {
            dsp,
            delay_of,
            on_flush,
            delay: 0,
            skip: 0,
            rate: 0,
            channels: 0,
            pos: 0,
            first_pts: None,
            emitted: 0,
            done: false,
        }
    }
    fn emit(&mut self, mut ch: Vec<Vec<f64>>, out: &mut FilterOutput) {
        let n = ch.first().map_or(0, |c| c.len());
        let drop = self.skip.min(n);
        self.skip -= drop;
        if drop > 0 {
            for c in ch.iter_mut() {
                c.drain(..drop);
            }
        }
        let n = n - drop;
        if n == 0 && drop > 0 {
            return;
        }
        let pts = self.first_pts.unwrap_or(0) + self.emitted;
        self.emitted += n as i64;
        out.push((0, audio_frame64(ch, self.rate, Some(pts))));
    }
}

// ---------------------------------------------------------------------------------------
// look-ahead limiter
// ---------------------------------------------------------------------------------------

/// A brick-wall look-ahead limiter.
///
/// For every sample the gain needed to stay below the ceiling is computed, passed
/// through an instant-attack / linear-release follower, a sliding minimum over the
/// look-ahead window and a moving average of the same length. The smoothed gain is
/// applied to the audio delayed by the look-ahead, so the gain is already down when a
/// peak arrives and the output never exceeds the ceiling. Channels are linked.
///
/// The output lags the input by [`Limiter::lookahead`] samples.
#[derive(Clone, Debug)]
pub struct Limiter {
    limit: f64,
    look: usize,
    /// Release time in samples.
    release: f64,
    /// Release follower state and its current per-sample recovery step.
    r: f64,
    step: f64,
    /// Sliding minimum (monotonic queue of `(sample index, value)`).
    minq: VecDeque<(u64, f64)>,
    /// Moving average ring over the last `look` minima.
    ring: Vec<f64>,
    ring_pos: usize,
    ring_sum: f64,
    /// Audio delay lines.
    delay: Vec<Vec<f32>>,
    dpos: usize,
    n: u64,
    /// Automatic release control: `(follower coefficient, amount)`.
    asc: Option<(f64, f64)>,
    asc_avg: f64,
    env: Vec<f32>,
}

impl Limiter {
    /// `limit` is the linear ceiling; `attack_ms` is the look-ahead, `release_ms` the
    /// time constant with which the gain recovers.
    pub fn new(rate: u32, channels: usize, limit: f64, attack_ms: f64, release_ms: f64) -> Limiter {
        let look = (attack_ms * rate.max(1) as f64 / 1000.0).round() as usize;
        Limiter::with_lookahead(rate, channels, limit, look, release_ms)
    }

    /// Like [`Limiter::new`] with the look-ahead given in samples (at least 1).
    pub fn with_lookahead(rate: u32, channels: usize, limit: f64, lookahead: usize, release_ms: f64) -> Limiter {
        let rate = rate.max(1) as f64;
        let look = lookahead.max(1);
        let release = (release_ms.max(0.01) * rate / 1000.0).max(1.0);
        Limiter {
            limit: limit.max(1e-9),
            look,
            release,
            r: 1.0,
            step: 0.0,
            minq: VecDeque::new(),
            ring: vec![1.0; look],
            ring_pos: 0,
            ring_sum: look as f64,
            delay: vec![vec![0.0; look]; channels],
            dpos: 0,
            n: 0,
            asc: None,
            asc_avg: 1.0,
            env: Vec::new(),
        }
    }

    /// Enable automatic release control: sustained limiting slows the recovery down.
    /// `amount` in `0..=1`.
    pub fn set_asc(&mut self, rate: u32, release_ms: f64, amount: f64) {
        let coef = 1.0 - (-1.0 / (release_ms.max(0.01) * 10.0 * rate.max(1) as f64 / 1000.0)).exp();
        self.asc = Some((coef, amount.clamp(0.0, 1.0)));
    }

    pub fn set_limit(&mut self, limit: f64) {
        self.limit = limit.max(1e-9);
    }

    /// Output latency in samples.
    pub fn lookahead(&self) -> usize {
        self.look
    }

    /// Limit `audio` in place (output delayed by the look-ahead). `env`, when given, is
    /// the peak level per sample to react to (e.g. an inter-sample peak estimate);
    /// otherwise the largest channel magnitude is used.
    pub fn process(&mut self, audio: &mut [Vec<f32>], env: Option<&[f32]>) {
        let n = audio.first().map_or(0, |c| c.len());
        if n == 0 {
            return;
        }
        let mut own = std::mem::take(&mut self.env);
        let env: &[f32] = match env {
            Some(e) => e,
            None => {
                own.clear();
                own.resize(n, 0.0);
                for c in audio.iter() {
                    for (e, v) in own.iter_mut().zip(c) {
                        *e = e.max(v.abs());
                    }
                }
                &own
            }
        };
        let look = self.look;
        let limit = self.limit;
        // gain signal, written into a scratch buffer reused across the channel loop
        let mut gains = vec![0f32; n];
        for i in 0..n {
            let p = env[i] as f64;
            let req = if p > limit { limit / p } else { 1.0 };
            let target = match self.asc {
                Some((coef, amount)) => {
                    self.asc_avg += (req - self.asc_avg) * coef;
                    1.0 - amount * (1.0 - self.asc_avg)
                }
                None => 1.0,
            };
            let mut r = self.r;
            if r < target {
                r = (r + self.step).min(target);
            }
            if req < r {
                // new peak: drop at once, then recover linearly over the release time
                r = req;
                self.step = (1.0 - r) / self.release;
            }
            self.r = r;
            // sliding minimum over the last look+1 values
            while let Some(&(_, v)) = self.minq.back() {
                if v >= r {
                    self.minq.pop_back();
                } else {
                    break;
                }
            }
            self.minq.push_back((self.n, r));
            while let Some(&(idx, _)) = self.minq.front() {
                if idx + (look as u64) < self.n {
                    self.minq.pop_front();
                } else {
                    break;
                }
            }
            let m = self.minq.front().map_or(1.0, |v| v.1);
            // moving average over `look` minima
            self.ring_sum += m - self.ring[self.ring_pos];
            self.ring[self.ring_pos] = m;
            self.ring_pos += 1;
            if self.ring_pos == look {
                self.ring_pos = 0;
                // re-sum once per revolution so rounding errors cannot accumulate
                self.ring_sum = self.ring.iter().sum();
            }
            gains[i] = (self.ring_sum / look as f64).min(1.0) as f32;
            self.n += 1;
        }
        for (c, line) in audio.iter_mut().zip(self.delay.iter_mut()) {
            let mut pos = self.dpos;
            for (v, g) in c.iter_mut().zip(&gains) {
                let d = line[pos];
                line[pos] = *v;
                *v = d * *g;
                pos += 1;
                if pos == look {
                    pos = 0;
                }
            }
        }
        self.dpos = (self.dpos + n) % look;
        self.env = own;
    }
}

struct ALimiter {
    level_in: f64,
    level_out: f64,
    limit: f64,
    attack: f64,
    release: f64,
    asc: bool,
    asc_level: f64,
    auto_level: bool,
    lim: Option<Limiter>,
}

impl Dsp64 for ALimiter {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        // ffmpeg's alimiter delays by floor(attack * rate) - 1 samples; do the same so
        // both stay sample-aligned
        let look = ((self.attack * rate as f64 / 1000.0 + 1e-9) as usize).saturating_sub(1).max(1);
        let mut l = Limiter::with_lookahead(rate, channels, self.limit, look, self.release);
        if self.asc {
            l.set_asc(rate, self.release, self.asc_level);
        }
        self.lim = Some(l);
        Ok(())
    }
    fn run(&mut self, wide: &mut [Vec<f64>], _ctx: &Ctx) {
        let Some(l) = &mut self.lim else { return };
        // (the limiter itself works in single precision)
        let mut narrow: Vec<Vec<f32>> = wide.iter().map(|c| c.iter().map(|v| *v as f32).collect()).collect();
        let ch = &mut narrow[..];
        if self.level_in != 1.0 {
            let g = self.level_in as f32;
            for c in ch.iter_mut() {
                for v in c.iter_mut() {
                    *v *= g;
                }
            }
        }
        l.process(ch, None);
        let post = (self.level_out * if self.auto_level { 1.0 / self.limit } else { 1.0 }) as f32;
        if post != 1.0 {
            for c in ch.iter_mut() {
                for v in c.iter_mut() {
                    *v *= post;
                }
            }
        }
        for (w, n) in wide.iter_mut().zip(&narrow) {
            for (a, b) in w.iter_mut().zip(n) {
                *a = *b as f64;
            }
        }
    }
}

fn make_alimiter(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let d = ALimiter {
        level_in: o.num_in(&["level_in"], 1.0, 0.015625, 64.0)?,
        level_out: o.num_in(&["level_out"], 1.0, 0.015625, 64.0)?,
        limit: o.num_in(&["limit"], 1.0, 0.0625, 1.0)?,
        attack: o.num_in(&["attack"], 5.0, 0.1, 80.0)?,
        release: o.num_in(&["release"], 50.0, 1.0, 8000.0)?,
        asc: o.flag(&["asc"], false),
        asc_level: o.num_in(&["asc_level"], 0.5, 0.0, 1.0)?,
        auto_level: o.flag(&["level"], true),
        lim: None,
    };
    if o.flag(&["latency"], false) {
        Ok(Box::new(Compensated::new(d, |d: &ALimiter| d.lim.as_ref().map_or(0, |l| l.lookahead()), |_| {})))
    } else {
        double(d)
    }
}

// ---------------------------------------------------------------------------------------
// compressor / gate
// ---------------------------------------------------------------------------------------

/// Cubic Hermite interpolation between `(x0, p0)` and `(x1, p1)` with end slopes `m0`, `m1`.
#[inline]
fn hermite(x: f64, x0: f64, x1: f64, p0: f64, p1: f64, m0: f64, m1: f64) -> f64 {
    let width = x1 - x0;
    let t = (x - x0) / width;
    let (m0, m1) = (m0 * width, m1 * width);
    let t2 = t * t;
    let t3 = t2 * t;
    let c2 = -3.0 * p0 - 2.0 * m0 + 3.0 * p1 - m1;
    let c3 = 2.0 * p0 + m0 - 2.0 * p1 + m1;
    c3 * t3 + c2 * t2 + m0 * t + p0
}

/// Linked side-chain level: `out[i]` = mean or max over channels of `|x * gain|`,
/// squared for RMS detection.
fn sidechain(ch: &[Vec<f64>], gain: f64, maximum: bool, rms: bool, out: &mut Vec<f64>) {
    let n = ch.first().map_or(0, |c| c.len());
    out.clear();
    out.resize(n, 0.0);
    for c in ch {
        if maximum {
            for (o, v) in out.iter_mut().zip(c) {
                *o = o.max((*v * gain).abs());
            }
        } else {
            for (o, v) in out.iter_mut().zip(c) {
                *o += (*v * gain).abs();
            }
        }
    }
    let k = if maximum { 1.0 } else { 1.0 / ch.len().max(1) as f64 };
    for o in out.iter_mut() {
        let v = *o * k;
        *o = if rms { v * v } else { v };
    }
}

pub(crate) const COMPRESSOR_ARGS: &[&str] = &[
    "level_in",
    "mode",
    "threshold",
    "ratio",
    "attack",
    "release",
    "makeup",
    "knee",
    "link",
    "detection",
    "level_sc",
    "mix",
];
pub(crate) const GATE_ARGS: &[&str] = &[
    "level_in",
    "mode",
    "range",
    "threshold",
    "ratio",
    "attack",
    "release",
    "makeup",
    "knee",
    "detection",
    "link",
    "level_sc",
];

/// A dynamics processor whose detector may listen to another stream than the one it works on.
pub(crate) trait Keyed: Send + 'static {
    fn start(&mut self, rate: u32);
    /// Gain of the key stream in front of the detector.
    fn level_sc(&self) -> f64;
    /// Process `ch`; the detector listens to `key` (or to `ch` itself), scaled by `level`.
    fn run_keyed(&mut self, ch: &mut [Vec<f64>], key: Option<&[Vec<f64>]>, level: f64);
}

fn time_coef(ms: f64, rate: u32) -> f64 {
    (1.0 / (ms * rate as f64 / 4000.0)).min(1.0)
}

pub(crate) struct Compressor {
    level_in: f64,
    upward: bool,
    threshold: f64,
    ratio: f64,
    attack: f64,
    release: f64,
    makeup: f64,
    knee: f64,
    link_max: bool,
    rms: bool,
    level_sc: f64,
    mix: f64,
    // derived
    attack_coef: f64,
    release_coef: f64,
    thres: f64,
    knee_start: f64,
    knee_stop: f64,
    lin_knee_start: f64,
    lin_knee_stop: f64,
    comp_knee_start: f64,
    comp_knee_stop: f64,
    lin_slope: f64,
    sc: Vec<f64>,
    rate: u32,
}

impl Compressor {
    fn derive(&mut self, rate: u32) {
        self.rate = rate;
        self.attack_coef = time_coef(self.attack, rate);
        self.release_coef = time_coef(self.release, rate);
        self.thres = self.threshold.ln();
        let lks = self.threshold / self.knee.sqrt();
        let lke = self.threshold * self.knee.sqrt();
        self.knee_start = lks.ln();
        self.knee_stop = lke.ln();
        self.comp_knee_start = (self.knee_start - self.thres) / self.ratio + self.thres;
        self.comp_knee_stop = (self.knee_stop - self.thres) / self.ratio + self.thres;
        if self.rms {
            self.lin_knee_start = lks * lks;
            self.lin_knee_stop = lke * lke;
        } else {
            self.lin_knee_start = lks;
            self.lin_knee_stop = lke;
        }
    }

    /// Static curve: gain for a detector level (already squared for RMS).
    #[inline]
    fn gain(&self, lin_slope: f64) -> f64 {
        let mut slope = lin_slope.ln();
        if self.rms {
            slope *= 0.5;
        }
        let mut g = (slope - self.thres) / self.ratio + self.thres;
        let delta = 1.0 / self.ratio;
        if self.upward {
            if self.knee > 1.0 && slope > self.knee_start {
                g = hermite(slope, self.knee_stop, self.knee_start, self.knee_stop, self.comp_knee_start, 1.0, delta);
            }
        } else if self.knee > 1.0 && slope < self.knee_stop {
            g = hermite(slope, self.knee_start, self.knee_stop, self.knee_start, self.comp_knee_stop, 1.0, delta);
        }
        (g - slope).exp()
    }
}

impl Keyed for Compressor {
    fn start(&mut self, rate: u32) {
        self.derive(rate);
    }
    fn level_sc(&self) -> f64 {
        self.level_sc
    }
    fn run_keyed(&mut self, ch: &mut [Vec<f64>], key: Option<&[Vec<f64>]>, level: f64) {
        let mut sc = std::mem::take(&mut self.sc);
        sidechain(key.unwrap_or(ch), level, self.link_max, self.rms, &mut sc);
        let mut lin_slope = self.lin_slope;
        // turn the side-chain into the gain, in place
        for s in sc.iter_mut() {
            let a = *s;
            lin_slope += (a - lin_slope) * if a > lin_slope { self.attack_coef } else { self.release_coef };
            let mut gain = 1.0;
            if self.upward {
                if lin_slope > 0.0 && lin_slope < self.lin_knee_stop {
                    gain = self.gain(lin_slope);
                }
            } else if lin_slope > 0.0 && lin_slope > self.lin_knee_start {
                gain = self.gain(lin_slope);
            }
            *s = self.level_in * (gain * self.makeup * self.mix + (1.0 - self.mix));
        }
        self.lin_slope = lin_slope;
        for c in ch.iter_mut() {
            for (v, g) in c.iter_mut().zip(&sc) {
                *v *= *g;
            }
        }
        self.sc = sc;
    }
}

impl Dsp64 for Compressor {
    fn setup(&mut self, rate: u32, _channels: usize) -> Result<()> {
        self.derive(rate);
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        self.run_keyed(ch, None, self.level_in);
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        let v = crate::util::parse_num(arg)?;
        match name {
            "level_in" => self.level_in = v.clamp(0.015625, 64.0),
            "threshold" => self.threshold = v.clamp(0.000976563, 1.0),
            "ratio" => self.ratio = v.clamp(1.0, 20.0),
            "attack" => self.attack = v.clamp(0.01, 2000.0),
            "release" => self.release = v.clamp(0.01, 9000.0),
            "makeup" => self.makeup = v.clamp(1.0, 64.0),
            "knee" => self.knee = v.clamp(1.0, 8.0),
            "level_sc" => self.level_sc = v.clamp(0.015625, 64.0),
            "mix" => self.mix = v.clamp(0.0, 1.0),
            _ => return Err(Error::arg(format!("acompressor: unknown command '{name}'"))),
        }
        self.derive(self.rate);
        Ok(())
    }
}

pub(crate) struct Gate {
    level_in: f64,
    level_sc: f64,
    upward: bool,
    range: f64,
    threshold: f64,
    ratio: f64,
    attack: f64,
    release: f64,
    makeup: f64,
    knee: f64,
    rms: bool,
    link_max: bool,
    attack_coef: f64,
    release_coef: f64,
    thres: f64,
    knee_start: f64,
    knee_stop: f64,
    lin_knee_start: f64,
    lin_knee_stop: f64,
    lin_slope: f64,
    sc: Vec<f64>,
}

impl Gate {
    /// Static curve; everything lives in the detector domain (squared for RMS).
    #[inline]
    fn gain(&self, lin_slope: f64) -> f64 {
        let slope = lin_slope.ln();
        let r = self.ratio;
        let mut g = (slope - self.thres) * r + self.thres;
        if self.upward {
            if self.knee > 1.0 && slope < self.knee_stop {
                g = hermite(
                    slope,
                    self.knee_start,
                    self.knee_stop,
                    self.knee_start,
                    (self.knee_stop - self.thres) * r + self.thres,
                    1.0,
                    r,
                );
            }
        } else if self.knee > 1.0 && slope > self.knee_start {
            g = hermite(
                slope,
                self.knee_start,
                self.knee_stop,
                (self.knee_start - self.thres) * r + self.thres,
                self.knee_stop,
                r,
                1.0,
            );
        }
        (g - slope).exp().max(self.range)
    }
}

impl Keyed for Gate {
    fn start(&mut self, rate: u32) {
        self.attack_coef = time_coef(self.attack, rate);
        self.release_coef = time_coef(self.release, rate);
        let thr = if self.rms { self.threshold * self.threshold } else { self.threshold };
        self.lin_knee_start = thr / self.knee.sqrt();
        self.lin_knee_stop = thr * self.knee.sqrt();
        self.thres = thr.ln();
        self.knee_start = self.lin_knee_start.ln();
        self.knee_stop = self.lin_knee_stop.ln();
    }
    fn level_sc(&self) -> f64 {
        self.level_sc
    }
    fn run_keyed(&mut self, ch: &mut [Vec<f64>], key: Option<&[Vec<f64>]>, level: f64) {
        let mut sc = std::mem::take(&mut self.sc);
        sidechain(key.unwrap_or(ch), level, self.link_max, self.rms, &mut sc);
        let mut lin_slope = self.lin_slope;
        for s in sc.iter_mut() {
            let a = *s;
            lin_slope += (a - lin_slope) * if a > lin_slope { self.attack_coef } else { self.release_coef };
            let mut gain = 1.0;
            if self.upward {
                if lin_slope > self.lin_knee_start {
                    gain = self.gain(lin_slope);
                }
            } else if lin_slope > 0.0 && lin_slope < self.lin_knee_stop {
                gain = self.gain(lin_slope);
            } else if lin_slope <= 0.0 {
                gain = self.range;
            }
            *s = self.level_in * gain * self.makeup;
        }
        self.lin_slope = lin_slope;
        for c in ch.iter_mut() {
            for (v, g) in c.iter_mut().zip(&sc) {
                *v *= *g;
            }
        }
        self.sc = sc;
    }
}

impl Dsp64 for Gate {
    fn setup(&mut self, rate: u32, _channels: usize) -> Result<()> {
        self.start(rate);
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        self.run_keyed(ch, None, self.level_in);
    }
}

fn make_acompressor(o: &Options) -> Result<Box<dyn Filter>> {
    double(compressor(o)?)
}

fn make_agate(o: &Options) -> Result<Box<dyn Filter>> {
    double(gate(o)?)
}

pub(crate) fn compressor(o: &Options) -> Result<Compressor> {
    let o = O(o);
    Ok(Compressor {
        level_in: o.num_in(&["level_in"], 1.0, 0.015625, 64.0)?,
        upward: o.choice(&["mode"], &["downward", "upward"], 0)? == 1,
        threshold: o.num_in(&["threshold"], 0.125, 0.000976563, 1.0)?,
        ratio: o.num_in(&["ratio"], 2.0, 1.0, 20.0)?,
        attack: o.num_in(&["attack"], 20.0, 0.01, 2000.0)?,
        release: o.num_in(&["release"], 250.0, 0.01, 9000.0)?,
        makeup: o.num_in(&["makeup"], 1.0, 1.0, 64.0)?,
        knee: o.num_in(&["knee"], 2.82843, 1.0, 8.0)?,
        link_max: o.choice(&["link"], &["average", "maximum"], 0)? == 1,
        rms: o.choice(&["detection"], &["peak", "rms"], 1)? == 1,
        level_sc: o.num_in(&["level_sc"], 1.0, 0.015625, 64.0)?,
        mix: o.num_in(&["mix"], 1.0, 0.0, 1.0)?,
        attack_coef: 1.0,
        release_coef: 1.0,
        thres: 0.0,
        knee_start: 0.0,
        knee_stop: 0.0,
        lin_knee_start: 0.0,
        lin_knee_stop: 0.0,
        comp_knee_start: 0.0,
        comp_knee_stop: 0.0,
        lin_slope: 0.0,
        sc: Vec::new(),
        rate: 48000,
    })
}

pub(crate) fn gate(o: &Options) -> Result<Gate> {
    let o = O(o);
    Ok(Gate {
        level_in: o.num_in(&["level_in"], 1.0, 0.015625, 64.0)?,
        // (only the side-chain variant uses it)
        level_sc: o.num_in(&["level_sc"], 1.0, 0.015625, 64.0)?,
        upward: o.choice(&["mode"], &["downward", "upward"], 0)? == 1,
        range: o.num_in(&["range"], 0.06125, 0.0, 1.0)?,
        threshold: o.num_in(&["threshold"], 0.125, 0.0, 1.0)?.max(1e-12),
        ratio: o.num_in(&["ratio"], 2.0, 1.0, 9000.0)?,
        attack: o.num_in(&["attack"], 20.0, 0.01, 9000.0)?,
        release: o.num_in(&["release"], 250.0, 0.01, 9000.0)?,
        makeup: o.num_in(&["makeup"], 1.0, 1.0, 64.0)?,
        knee: o.num_in(&["knee"], 2.828427125, 1.0, 8.0)?,
        rms: o.choice(&["detection"], &["peak", "rms"], 1)? == 1,
        link_max: o.choice(&["link"], &["average", "maximum"], 0)? == 1,
        attack_coef: 1.0,
        release_coef: 1.0,
        thres: 0.0,
        knee_start: 0.0,
        knee_stop: 0.0,
        lin_knee_start: 0.0,
        lin_knee_stop: 0.0,
        lin_slope: 0.0,
        sc: Vec::new(),
    })
}

// ---------------------------------------------------------------------------------------
// compand
// ---------------------------------------------------------------------------------------

/// One piece of the companding transfer function, in natural-log units:
/// `gain(x) = y + (x - x0) * (a * (x - x0) + b)` for `x >= x0`.
#[derive(Clone, Copy, Debug)]
struct Segment {
    x: f64,
    y: f64,
    a: f64,
    b: f64,
}

/// The transfer function of `compand`: piecewise linear in the dB / dB plane with
/// parabolic rounding of radius `soft-knee` dB around every corner.
#[derive(Clone, Debug)]
pub struct Transfer {
    segs: Vec<Segment>,
    in_min: f64,
    out_min: f64,
    /// Above this level (linear) the gain is unity.
    in_max: f64,
}

impl Transfer {
    /// `points` are `(input dB, output dB)` pairs with increasing inputs.
    pub fn new(points: &[(f64, f64)], knee_db: f64, gain_db: f64) -> Result<Transfer> {
        if points.is_empty() {
            return Err(Error::arg("compand: at least one point is required"));
        }
        for w in points.windows(2) {
            if w[1].0 <= w[0].0 {
                return Err(Error::arg("compand: transfer function input values must be increasing"));
            }
        }
        let ln = std::f64::consts::LN_10 / 20.0;
        let knee_db = knee_db.max(1e-6);
        // work in (input, gain) coordinates
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(points.len() + 2);
        let first = points[0];
        pts.push((first.0 - 2.0 * knee_db, first.1 - first.0));
        for p in points {
            pts.push((p.0, p.1 - p.0));
        }
        let last = *points.last().unwrap_or(&first);
        if last.0 < 0.0 {
            pts.push((0.0, 0.0));
        }
        for p in pts.iter_mut() {
            p.0 *= ln;
            p.1 = (p.1 + gain_db) * ln;
        }
        let radius = knee_db * ln;
        let in_max = pts[pts.len() - 1].0.exp();
        // walk the corners; `prev` is where the incoming straight piece starts
        let mut segs: Vec<Segment> = Vec::new();
        let mut prev = pts[0];
        for i in 1..pts.len() {
            let corner = pts[i];
            let slope_in = (corner.1 - prev.1) / (corner.0 - prev.0);
            if i + 1 == pts.len() {
                // last point: straight to the end
                segs.push(Segment { x: prev.0, y: prev.1, a: 0.0, b: slope_in });
                break;
            }
            let next = pts[i + 1];
            // shorten the incoming line by r, leave the outgoing line after r
            let th = (corner.1 - prev.1).atan2(corner.0 - prev.0);
            let len = (corner.0 - prev.0).hypot(corner.1 - prev.1);
            let r = radius.min(len);
            let a_pt = (corner.0 - r * th.cos(), corner.1 - r * th.sin());
            let th = (next.1 - corner.1).atan2(next.0 - corner.0);
            let len = (next.0 - corner.0).hypot(next.1 - corner.1);
            let r = radius.min(len / 2.0);
            let b_pt = (corner.0 + r * th.cos(), corner.1 + r * th.sin());
            // parabola through A, the centroid of (A, corner, B) and B
            let cx = (a_pt.0 + corner.0 + b_pt.0) / 3.0;
            let cy = (a_pt.1 + corner.1 + b_pt.1) / 3.0;
            let (in1, in2) = (cx - a_pt.0, cy - a_pt.1);
            let (out1, out2) = (b_pt.0 - a_pt.0, b_pt.1 - a_pt.1);
            segs.push(Segment { x: prev.0, y: prev.1, a: 0.0, b: slope_in });
            if in1 > 0.0 && out1 > in1 {
                let a = (out2 / out1 - in2 / in1) / (out1 - in1);
                let b = in2 / in1 - a * in1;
                segs.push(Segment { x: a_pt.0, y: a_pt.1, a, b });
            }
            prev = b_pt;
        }
        let in_min = pts[0].0.exp();
        let out_min = pts[0].1.exp();
        Ok(Transfer { segs, in_min, out_min, in_max })
    }

    /// Gain (linear) for an input level (linear).
    #[inline]
    pub fn gain(&self, level: f64) -> f64 {
        if level <= self.in_min {
            return self.out_min;
        }
        if level >= self.in_max {
            return 1.0;
        }
        let x = level.ln();
        // few segments: linear scan from the top
        let mut s = &self.segs[0];
        for cand in self.segs.iter().rev() {
            if x >= cand.x {
                s = cand;
                break;
            }
        }
        let d = x - s.x;
        (s.y + d * (s.a * d + s.b)).exp()
    }
}

struct Compand {
    attacks: Vec<f64>,
    decays: Vec<f64>,
    points: Vec<(f64, f64)>,
    knee: f64,
    gain_db: f64,
    init_volume: f64,
    delay_secs: f64,
    // runtime
    transfer: Option<Transfer>,
    coefs: Vec<(f64, f64)>,
    volume: Vec<f64>,
    delay: usize,
    lines: Vec<Vec<f64>>,
    dpos: usize,
    /// Set while the delay line is drained at the end: the envelope stops moving.
    frozen: bool,
}

impl Dsp64 for Compand {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        if self.attacks.len() > channels.max(1) || self.decays.len() > channels.max(1) {
            return Err(Error::arg("compand: more attack / decay values than channels"));
        }
        self.transfer = Some(Transfer::new(&self.points, self.knee, self.gain_db)?);
        let coef = |t: f64| {
            if t > 1.0 / rate as f64 {
                1.0 - (-1.0 / (rate as f64 * t)).exp()
            } else {
                1.0
            }
        };
        self.coefs = (0..channels)
            .map(|c| {
                let a = self.attacks[c.min(self.attacks.len() - 1)];
                let d = self.decays[c.min(self.decays.len() - 1)];
                (coef(a), coef(d))
            })
            .collect();
        self.volume = vec![self.init_volume; channels];
        self.delay = (self.delay_secs * rate as f64).round() as usize;
        self.lines = vec![vec![0.0; self.delay]; channels];
        self.dpos = 0;
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let Some(tf) = &self.transfer else { return };
        let n = ch.first().map_or(0, |c| c.len());
        for (c, x) in ch.iter_mut().enumerate() {
            let (att, dec) = self.coefs[c];
            let mut vol = self.volume[c];
            if self.delay == 0 {
                for v in x.iter_mut() {
                    let level = v.abs();
                    let delta = level - vol;
                    vol += delta * if delta > 0.0 { att } else { dec };
                    *v *= tf.gain(vol);
                }
            } else {
                let line = &mut self.lines[c];
                let mut pos = self.dpos;
                for v in x.iter_mut() {
                    if !self.frozen {
                        let level = v.abs();
                        let delta = level - vol;
                        vol += delta * if delta > 0.0 { att } else { dec };
                    }
                    let delayed = line[pos];
                    line[pos] = *v;
                    *v = delayed * tf.gain(vol);
                    pos += 1;
                    if pos == self.delay {
                        pos = 0;
                    }
                }
            }
            self.volume[c] = vol;
        }
        if self.delay > 0 {
            self.dpos = (self.dpos + n) % self.delay;
        }
    }
}

fn parse_points(s: &str) -> Result<Vec<(f64, f64)>> {
    let mut out = Vec::new();
    for p in split_list(s, ' ') {
        let (a, b) =
            p.split_once('/').ok_or_else(|| Error::arg(format!("compand: invalid point '{p}' (expected in/out)")))?;
        out.push((crate::util::parse_num(a)?, crate::util::parse_num(b)?));
    }
    Ok(out)
}

fn parse_times(s: &str, what: &str) -> Result<Vec<f64>> {
    let v: Result<Vec<f64>> = split_list(s, ' ').iter().map(|p| crate::util::parse_num(p)).collect();
    let v = v?;
    if v.is_empty() || v.iter().any(|t| *t < 0.0) {
        return Err(Error::arg(format!("compand: invalid {what} '{s}'")));
    }
    Ok(v)
}

/// The filter argument parser only recognises `key=value` when the key is made of
/// alphanumerics / underscores, so `soft-knee=6` arrives glued to some other entry.
/// Pull it out again.
fn fix_soft_knee(o: &Options) -> Options {
    const KEY: &str = "soft-knee=";
    let mut out = Options::new();
    let mut knee: Option<String> = None;
    for (k, v) in o.iter() {
        if let Some(rest) = k.strip_prefix(KEY) {
            knee = Some(rest.to_string());
            continue;
        }
        let mut kept: Vec<&str> = Vec::new();
        let mut had = false;
        for piece in v.split(':') {
            if let Some(rest) = piece.strip_prefix(KEY) {
                knee = Some(rest.to_string());
                had = true;
            } else {
                kept.push(piece);
            }
        }
        if had && kept.is_empty() {
            continue;
        }
        out.0.push((k.to_string(), if had { kept.join(":") } else { v.to_string() }));
    }
    if let Some(kv) = knee {
        out.0.push(("soft_knee".to_string(), kv));
    }
    out
}

fn make_compand(o: &Options) -> Result<Box<dyn Filter>> {
    let fixed = fix_soft_knee(o);
    let o = O(&fixed);
    let points = parse_points(&o.string(&["points"], "-70/-70|-60/-20|1/0"))?;
    let knee = o.num_in(&["soft-knee", "soft_knee"], 0.01, 0.01, 900.0)?;
    let gain_db = o.num_in(&["gain"], 0.0, -900.0, 900.0)?;
    // validate early
    Transfer::new(&points, knee, gain_db)?;
    let d = Compand {
        attacks: parse_times(&o.string(&["attacks"], "0"), "attacks")?,
        decays: parse_times(&o.string(&["decays"], "0.8"), "decays")?,
        points,
        knee,
        gain_db,
        init_volume: db_to_lin(o.num_in(&["volume"], 0.0, -900.0, 0.0)?),
        delay_secs: o.num_in(&["delay"], 0.0, 0.0, 20.0)?,
        transfer: None,
        coefs: Vec::new(),
        volume: Vec::new(),
        delay: 0,
        lines: Vec::new(),
        dpos: 0,
        frozen: false,
    };
    if d.delay_secs > 0.0 {
        Ok(Box::new(Compensated::new(d, |d: &Compand| d.delay, |d: &mut Compand| d.frozen = true)))
    } else {
        double(d)
    }
}

// ---------------------------------------------------------------------------------------
// dynaudnorm
// ---------------------------------------------------------------------------------------

/// `erf` (Abramowitz & Stegun 7.1.26 is not accurate enough here; use a series /
/// continued-fraction pair good to ~1e-15).
fn erf(x: f64) -> f64 {
    let a = x.abs();
    let v = if a < 2.5 {
        // Maclaurin series
        let mut sum = a;
        let mut term = a;
        let x2 = a * a;
        let mut n = 0.0;
        loop {
            n += 1.0;
            term *= -x2 / n;
            let add = term / (2.0 * n + 1.0);
            sum += add;
            if add.abs() < 1e-17 * sum.abs() || n > 200.0 {
                break;
            }
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else if a < 6.0 {
        // continued fraction for erfc
        let mut f = 0.0;
        for k in (1..=60).rev() {
            f = (k as f64 / 2.0) / (a + f);
        }
        1.0 - (-a * a).exp() / ((a + f) * std::f64::consts::PI.sqrt())
    } else {
        1.0
    };
    if x < 0.0 {
        -v
    } else {
        v
    }
}

/// Soft upper bound: ~identity for small `val`, saturating at `threshold`.
#[inline]
fn bound(threshold: f64, val: f64) -> f64 {
    let c = 0.886_226_925_452_758; // sqrt(pi) / 2
    erf(c * (val / threshold)) * threshold
}

#[derive(Clone, Copy, Debug)]
struct LocalGain {
    gain: f64,
    active: bool,
}

/// Gain history of one channel (or of all channels when coupled): raw per-frame gains
/// -> sliding minimum -> Gaussian smoothing.
struct GainChain {
    original: VecDeque<LocalGain>,
    minimum: VecDeque<LocalGain>,
    smoothed: VecDeque<f64>,
    prev: f64,
    started: bool,
    min_started: bool,
}

struct Dynaudnorm {
    frame_ms: f64,
    filter_size: usize,
    peak: f64,
    max_gain: f64,
    target_rms: f64,
    coupling: bool,
    correct_dc: bool,
    alt_boundary: bool,
    compress: f64,
    threshold: f64,
    // runtime
    rate: u32,
    channels: usize,
    frame_len: usize,
    weights: Vec<f64>,
    chains: Vec<GainChain>,
    fifo: FifoT<f64>,
    pending: VecDeque<Vec<Vec<f64>>>,
    first_pts: Option<i64>,
    emitted: i64,
    dc: Vec<f64>,
    comp_thresh: Vec<f64>,
    first_frame: bool,
    /// At least one frame has left the filter.
    any_out: bool,
    done: bool,
}

impl Dynaudnorm {
    #[inline]
    fn fade(&self, prev: f64, cur: f64, pos: usize) -> f64 {
        let f = (pos + 1) as f64 / self.frame_len as f64;
        prev * (1.0 - f) + cur * f
    }

    fn local_gain(&self, frame: &[Vec<f64>], chans: std::ops::Range<usize>) -> LocalGain {
        let mut peak = 0f64;
        let mut sq = 0f64;
        let mut n = 0usize;
        for c in &frame[chans] {
            for v in c {
                peak = peak.max(v.abs());
            }
            if self.target_rms > f64::EPSILON {
                sq += c.iter().map(|v| *v * *v).sum::<f64>();
            }
            n += c.len();
        }
        let max_gain = self.peak / peak.max(f64::EPSILON);
        let rms_gain = if self.target_rms > f64::EPSILON {
            let rms = (sq / n.max(1) as f64).sqrt().max(f64::EPSILON);
            self.target_rms / rms
        } else {
            f64::MAX
        };
        LocalGain {
            gain: bound(self.max_gain, max_gain.min(rms_gain)),
            active: self.threshold <= 0.0 || peak > self.threshold,
        }
    }

    /// The gain a frame at the nominal peak level would get (used to pad the history
    /// at the end of the stream).
    fn boundary_gain(&self) -> LocalGain {
        let level = if self.alt_boundary {
            f64::EPSILON
        } else if self.target_rms > f64::EPSILON {
            self.peak.min(self.target_rms)
        } else {
            self.peak
        };
        let max_gain = self.peak / level.max(f64::EPSILON);
        let rms_gain =
            if self.target_rms > f64::EPSILON { self.target_rms / level.max(f64::EPSILON) } else { f64::MAX };
        LocalGain {
            gain: bound(self.max_gain, max_gain.min(rms_gain)),
            active: self.threshold <= 0.0 || level > self.threshold,
        }
    }

    fn update_history(&mut self, ci: usize, g: LocalGain) {
        let size = self.filter_size;
        let half = size / 2;
        let alt = self.alt_boundary;
        let chain = &mut self.chains[ci];
        if !chain.started {
            chain.started = true;
            let init = if alt { g.gain } else { g.gain.min(1.0) };
            chain.prev = init;
            for _ in 0..half {
                chain.original.push_back(LocalGain { gain: init, active: g.active });
            }
        }
        chain.original.push_back(g);
        while chain.original.len() >= size {
            if !chain.min_started {
                chain.min_started = true;
                // pre-fill with the running minimum of the first half window
                let mut init = if alt { chain.original[0].gain } else { 1.0 };
                let mut input = half;
                while chain.minimum.len() < half {
                    input += 1;
                    init = init.min(chain.original[input.min(chain.original.len() - 1)].gain);
                    chain.minimum.push_back(LocalGain { gain: init, active: g.active });
                }
            }
            let m = chain.original.iter().take(size).fold(f64::MAX, |m, v| m.min(v.gain));
            // the activity flag travels with the newest frame (as in ffmpeg)
            chain.minimum.push_back(LocalGain { gain: m, active: g.active });
            chain.original.pop_front();
        }
        while chain.minimum.len() >= size {
            let (mut acc, mut wsum) = (0.0, 0.0);
            for (v, w) in chain.minimum.iter().take(size).zip(&self.weights) {
                if v.active {
                    acc += v.gain * w;
                    wsum += w;
                }
            }
            let mut smoothed = if wsum > 0.0 { acc } else { 1.0 };
            // never exceed what the upcoming frame can take
            if let Some(next) = chain.original.front() {
                smoothed = smoothed.min(next.gain);
            }
            chain.smoothed.push_back(smoothed);
            chain.minimum.pop_front();
        }
    }

    /// Largest soft-clip level `c` in `[threshold, 1]` with `bound(c, 1.0) <= threshold`.
    fn compress_setup(threshold: f64) -> f64 {
        if threshold > f64::EPSILON && threshold < 1.0 - f64::EPSILON {
            if bound(1.0, 1.0) <= threshold {
                return 1.0;
            }
            let (mut lo, mut hi) = (threshold, 1.0);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if bound(mid, 1.0) <= threshold {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        } else {
            threshold
        }
    }

    fn analyse(&mut self, mut frame: Vec<Vec<f64>>) {
        let n = frame.first().map_or(0, |c| c.len());
        let first = self.first_frame;
        self.first_frame = false;
        if self.correct_dc {
            for (c, x) in frame.iter_mut().enumerate() {
                let mean = x.iter().sum::<f64>() / n.max(1) as f64;
                let prev = self.dc[c];
                let cur = if first { mean } else { 0.1 * mean + 0.9 * prev };
                let prev = if first { cur } else { prev };
                for (i, v) in x.iter_mut().enumerate() {
                    *v -= self.fade(prev, cur, i);
                }
                self.dc[c] = cur;
            }
        }
        if self.compress > f64::EPSILON {
            let groups: Vec<std::ops::Range<usize>> =
                if self.coupling { vec![0..self.channels] } else { (0..self.channels).map(|c| c..c + 1).collect() };
            for (gi, g) in groups.into_iter().enumerate() {
                let mut sq = 0.0;
                let mut cnt = 0usize;
                for c in &frame[g.clone()] {
                    sq += c.iter().map(|v| *v * *v).sum::<f64>();
                    cnt += c.len();
                }
                let std = (sq / (cnt.max(2) - 1) as f64).max(f64::EPSILON).sqrt();
                let current = (self.compress * std).min(1.0);
                let prev = self.comp_thresh[gi];
                let (prev_v, cur_v) = if first { (current, current) } else { (prev, (current + 2.0 * prev) / 3.0) };
                self.comp_thresh[gi] = cur_v;
                let (pa, ca) = (Self::compress_setup(prev_v), Self::compress_setup(cur_v));
                for c in &mut frame[g] {
                    for (i, v) in c.iter_mut().enumerate() {
                        let th = self.fade(pa, ca, i);
                        let x = *v;
                        *v = (bound(th, x.abs())).copysign(x);
                    }
                }
            }
        }
        if self.coupling {
            let g = self.local_gain(&frame, 0..self.channels);
            self.update_history(0, g);
        } else {
            for c in 0..self.channels {
                let g = self.local_gain(&frame, c..c + 1);
                self.update_history(c, g);
            }
        }
        self.pending.push_back(frame);
    }

    /// Emit every pending frame whose smoothed gain is known.
    fn drain(&mut self, out: &mut FilterOutput) {
        while !self.pending.is_empty() && self.chains.iter().all(|c| !c.smoothed.is_empty()) {
            let Some(mut frame) = self.pending.pop_front() else { break };
            self.any_out = true;
            let gains: Vec<(f64, f64)> = self
                .chains
                .iter_mut()
                .map(|c| {
                    let cur = c.smoothed.pop_front().unwrap_or(1.0);
                    let prev = c.prev;
                    c.prev = cur;
                    (prev, cur)
                })
                .collect();
            let len = frame.first().map_or(1, |c| c.len()).max(1) as f64;
            for (c, x) in frame.iter_mut().enumerate() {
                let (prev, cur) = gains[if self.coupling { 0 } else { c }];
                let step = (cur - prev) / len;
                for (i, v) in x.iter_mut().enumerate() {
                    let g = prev + step * (i + 1) as f64;
                    *v *= g;
                }
            }
            let n = frame.first().map_or(0, |c| c.len());
            let pts = self.first_pts.unwrap_or(0) + self.emitted;
            self.emitted += n as i64;
            out.push((0, audio_frame64(frame, self.rate, Some(pts))));
        }
    }
}

impl Filter for Dynaudnorm {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let mut i = audio_inputs(inputs, 1, "dynaudnorm")?;
        self.rate = i.sample_rate;
        self.channels = i.channels as usize;
        let mut fl = (self.rate as f64 * self.frame_ms / 1000.0).round() as usize;
        fl += fl & 1;
        self.frame_len = fl.max(2);
        let size = self.filter_size;
        let sigma = ((size as f64 / 2.0) - 1.0) / 3.0 + 1.0 / 3.0;
        let off = (size / 2) as f64;
        let mut w: Vec<f64> = (0..size).map(|k| (-((k as f64 - off).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
        let total: f64 = w.iter().sum();
        for v in w.iter_mut() {
            *v /= total;
        }
        self.weights = w;
        let nchains = if self.coupling { 1 } else { self.channels };
        self.chains = (0..nchains)
            .map(|_| GainChain {
                original: VecDeque::new(),
                minimum: VecDeque::new(),
                smoothed: VecDeque::new(),
                prev: 1.0,
                started: false,
                min_started: false,
            })
            .collect();
        self.fifo = FifoT::new(self.channels);
        self.dc = vec![0.0; self.channels];
        self.comp_thresh = vec![0.0; nchains];
        i.time_base = Rational::new(1, self.rate as i64);
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let (a, data) = into_f64(frame)?;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        self.fifo.push(&data);
        while self.fifo.len() >= self.frame_len {
            let f = self.fifo.pop(self.frame_len);
            self.analyse(f);
        }
        self.drain(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        if !self.fifo.is_empty() {
            let n = self.fifo.len();
            let f = self.fifo.pop(n);
            self.analyse(f);
        }
        self.drain(out);
        // Stream shorter than the filter: repeat the oldest gains until the first
        // smoothed value exists (this is what ffmpeg does).
        if !self.pending.is_empty() && !self.any_out {
            let mut guard = 0;
            while self.chains.first().map_or(false, |c| c.smoothed.is_empty()) && guard < 4 * self.filter_size + 8 {
                for ci in 0..self.chains.len() {
                    let g = match self.chains[ci].original.front() {
                        Some(g) => LocalGain { gain: g.gain, active: true },
                        None => break,
                    };
                    self.update_history(ci, g);
                }
                guard += 1;
            }
            self.drain(out);
        }
        // pad the gain history with nominal-level frames until everything is out
        let pad = self.boundary_gain();
        let mut guard = 0;
        while !self.pending.is_empty() && guard < 4 * self.filter_size + 8 {
            for ci in 0..self.chains.len() {
                self.update_history(ci, pad);
            }
            self.drain(out);
            guard += 1;
        }
        Ok(())
    }
}

fn make_dynaudnorm(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    if o.num(&["overlap", "o"], 0.0)? != 0.0 {
        return Err(Error::unsupported("dynaudnorm: frame overlap is not supported"));
    }
    if o.has(&["curve", "v"]) {
        return Err(Error::unsupported("dynaudnorm: custom peak mapping curves are not supported"));
    }
    let chans = o.string(&["channels", "h"], "all");
    if chans != "all" {
        return Err(Error::unsupported("dynaudnorm: only channels=all is supported"));
    }
    let mut size = o.int_in(&["gausssize", "g"], 31, 3, 301)? as usize;
    size |= 1;
    Ok(Box::new(Dynaudnorm {
        frame_ms: o.num_in(&["framelen", "f"], 500.0, 10.0, 8000.0)?,
        filter_size: size,
        peak: o.num_in(&["peak", "p"], 0.95, 0.0, 1.0)?,
        max_gain: o.num_in(&["maxgain", "m"], 10.0, 1.0, 100.0)?,
        target_rms: o.num_in(&["targetrms", "r"], 0.0, 0.0, 1.0)?,
        coupling: o.flag(&["coupling", "n"], true),
        correct_dc: o.flag(&["correctdc", "c"], false),
        alt_boundary: o.flag(&["altboundary", "b"], false),
        compress: o.num_in(&["compress", "s"], 0.0, 0.0, 30.0)?,
        threshold: o.num_in(&["threshold", "t"], 0.0, 0.0, 1.0)?,
        rate: 0,
        channels: 0,
        frame_len: 2,
        weights: Vec::new(),
        chains: Vec::new(),
        fifo: FifoT::new(0),
        pending: VecDeque::new(),
        first_pts: None,
        emitted: 0,
        dc: Vec::new(),
        comp_thresh: Vec::new(),
        first_frame: true,
        any_out: false,
        done: false,
    }))
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc("acompressor", "Audio compressor.", "A->A", COMPRESSOR_ARGS, make_acompressor));
    reg.add_filter(desc("agate", "Audio gate.", "A->A", GATE_ARGS, make_agate));
    reg.add_filter(desc("alimiter", "Look-ahead audio limiter", "A->A", &[], make_alimiter));
    reg.add_filter(desc(
        "compand",
        "Compress or expand the dynamic range",
        "A->A",
        &["attacks", "decays", "points", "soft-knee", "gain", "volume", "delay"],
        make_compand,
    ));
    reg.add_filter(desc("dynaudnorm", "Dynamic audio normalizer", "A->A", &[], make_dynaudnorm));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn stereo_program(rate: u32, secs: usize) -> Vec<Vec<f32>> {
        let n = rate as usize * secs;
        let mut a = program(31, rate, n);
        let mut b = program(32, rate, n);
        for (i, (x, y)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
            let g = match (i / (rate as usize)) % 4 {
                0 => 1.6,
                1 => 0.15,
                2 => 0.7,
                _ => 0.02,
            };
            *x *= g;
            *y *= g * 0.8;
        }
        vec![a, b]
    }

    /// `(SNR dB, max abs error)` of ours vs ffmpeg; `None` when ffmpeg is missing.
    fn ffmpeg_cmp(name: &str, args: &str, rate: u32, input: &[Vec<f32>]) -> Option<(f64, f64)> {
        let af = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
        let theirs = ffmpeg_af(&af, rate, input)?;
        let ours = run(name, args, rate, input, Chunk::Random(5));
        assert_eq!(ours.samples(), theirs[0].len(), "{af}: length differs from ffmpeg");
        ours.assert_contiguous();
        let mut snr = f64::INFINITY;
        let mut err = 0f64;
        for (x, y) in ours.planes.iter().zip(&theirs) {
            snr = snr.min(snr_db(y, x));
            err = err.max(max_abs_diff(x, y));
        }
        eprintln!("{af}: SNR vs ffmpeg {snr:.1} dB, max err {err:.2e}");
        Some((snr, err))
    }

    /// Steady-state gain for a DC input (the detector settles on the input level).
    fn dc_gain(name: &str, args: &str, level_db: f64) -> f64 {
        let l = db_to_lin(level_db) as f32;
        let r = run(name, args, 48000, &[vec![l; 96000]], Chunk::Fixed(4096));
        *r.planes[0].last().unwrap() as f64 / l as f64
    }

    #[test]
    fn compressor_static_curve() {
        // reference values measured from ffmpeg 8.1 with DC inputs
        for (args, db, want) in [
            ("detection=peak", -30.0, 1.0),
            ("detection=peak", -18.06, 0.937035),
            ("detection=peak", -12.0, 0.705432),
            ("detection=peak", 0.0, 0.353553),
            ("", -16.0, 0.871208),
            ("", -6.0, 0.499407),
            ("mode=upward:detection=peak", -40.0, 3.535534),
            ("mode=upward", -20.0, 1.141954),
            ("mode=upward", -9.0, 1.0),
        ] {
            let g = dc_gain("acompressor", args, db);
            assert!((g - want).abs() < 2e-5, "acompressor={args} at {db} dB: gain {g}, want {want}");
        }
        // above the knee the slope is 1/ratio
        let g1 = dc_gain("acompressor", "threshold=0.1:ratio=4:knee=1:detection=peak", -10.0);
        let want = db_to_lin((-10.0 + 20.0) / 4.0 - 20.0 + 10.0);
        assert!((g1 - want).abs() < 1e-4, "{g1} vs {want}");
        // makeup and mix
        let g = dc_gain("acompressor", "detection=peak:makeup=2:mix=0.5", -12.0);
        assert!((g - (0.705432 * 2.0 * 0.5 + 0.5)).abs() < 2e-5);
    }

    #[test]
    fn gate_static_curve() {
        for (args, db, want) in [
            ("detection=peak", -60.0, 0.06125),
            ("detection=peak", -30.0, 0.252982),
            ("detection=peak", -18.06, 0.878217),
            ("detection=peak", -9.0, 1.0),
            ("", -26.0, 0.160761),
            ("", -19.0, 0.770726),
            ("", -40.0, 0.06125),
            ("mode=upward:detection=peak", -6.0, 4.009498),
            ("mode=upward", -17.0, 1.324394),
            ("mode=upward", -30.0, 1.0),
        ] {
            let g = dc_gain("agate", args, db);
            assert!((g - want).abs() < 3e-5 * want.max(1.0), "agate={args} at {db} dB: gain {g}, want {want}");
        }
    }

    #[test]
    fn identity_settings_are_bit_exact() {
        let rate = 48000;
        let quiet: Vec<Vec<f32>> = (0..2).map(|c| noise(c + 1, 30000, 0.04)).collect();
        let loud: Vec<Vec<f32>> = (0..2).map(|c| noise(c + 5, 30000, 0.9)).collect();
        // compressor below its knee
        assert_eq!(run("acompressor", "", rate, &quiet, Chunk::Random(1)).planes, quiet);
        // gate that may not attenuate
        assert_eq!(run("agate", "range=1", rate, &loud, Chunk::Random(1)).planes, loud);
        // unity transfer function
        assert_eq!(run("compand", "points=-90/-90|0/0", rate, &loud, Chunk::Random(1)).planes, loud);
        assert_eq!(run("compand", "points=-90/-90|0/0:delay=0.01", rate, &loud, Chunk::Random(1)).planes, loud);
        // limiter that never has to act, with delay compensation
        assert_eq!(run("alimiter", "limit=1:level=0:latency=1", rate, &loud, Chunk::Random(1)).planes, loud);
    }

    #[test]
    fn chunking_does_not_change_output() {
        let rate = 44100;
        let input = stereo_program(rate, 3);
        for (n, a) in [
            ("acompressor", "threshold=0.05:ratio=4:makeup=2"),
            ("agate", "threshold=0.05:ratio=3"),
            ("alimiter", "limit=0.4"),
            ("alimiter", "limit=0.4:latency=1:asc=1"),
            ("compand", "attacks=0.01:decays=0.2:points=-70/-70|-30/-10|0/-3"),
            ("compand", "attacks=0.01:decays=0.2:points=-70/-70|-30/-10|0/-3:delay=0.02"),
            ("dynaudnorm", "f=50:g=5"),
            ("dynaudnorm", "f=50:g=5:n=0:c=1:s=3:r=0.3"),
            ("dynaudnorm", ""),
        ] {
            let r = run_chunk_invariant(n, a, rate, &input);
            assert_eq!(r.samples(), input[0].len(), "{n}={a}: sample count");
            assert_eq!(r.start_secs(), Some(0.0));
        }
    }

    #[test]
    fn odd_inputs_do_not_panic() {
        for (n, a) in [
            ("acompressor", ""),
            ("agate", ""),
            ("alimiter", ""),
            ("alimiter", "latency=1"),
            ("compand", ""),
            ("compand", "delay=0.1"),
            ("dynaudnorm", ""),
            ("dynaudnorm", "n=0:c=1:s=2"),
        ] {
            for chs in [1usize, 8] {
                for len in [0usize, 1, 777, 30000] {
                    let input: Vec<Vec<f32>> = (0..chs).map(|c| noise(c as u64 + 9, len, 0.5)).collect();
                    let r = run(n, a, 22050, &input, Chunk::Random(8));
                    assert_eq!(r.samples(), len, "{n}={a} ch {chs} len {len}");
                    assert!(r.planes.iter().all(|c| c.iter().all(|v| v.is_finite())));
                    r.assert_contiguous();
                }
            }
            // digital silence stays finite
            let r = run(n, a, 48000, &[vec![0f32; 20000]], Chunk::Fixed(999));
            assert!(r.planes[0].iter().all(|v| v.is_finite()), "{n}={a}: silence");
        }
    }

    #[test]
    fn option_ranges_are_checked() {
        let reg = registry();
        assert!(reg.make_filter("acompressor", "ratio=30").is_err());
        assert!(reg.make_filter("acompressor", "mode=sideways").is_err());
        assert!(reg.make_filter("agate", "range=2").is_err());
        assert!(reg.make_filter("alimiter", "limit=2").is_err());
        assert!(reg.make_filter("compand", "points=-10/-10|-20/-5").is_err());
        assert!(reg.make_filter("compand", "points=abc").is_err());
        assert!(reg.make_filter("dynaudnorm", "g=1").is_err());
        assert!(reg.make_filter("dynaudnorm", "overlap=0.5").is_err());
        // more attack times than channels is an error at configure time
        let mut f = reg.make_filter("compand", "attacks=0.1|0.1|0.1").unwrap();
        assert!(f.configure(&[LinkInfo::audio(48000, 2)]).is_err());
    }

    #[test]
    fn compressor_command() {
        let mut f = registry().make_filter("acompressor", "detection=peak").unwrap();
        f.configure(&[LinkInfo::audio(48000, 1)]).unwrap();
        f.command("makeup", "2").unwrap();
        assert!(f.command("bogus", "1").is_err());
        let mut out = Vec::new();
        f.push(0, crate::util::audio_frame(vec![vec![0.01; 100]], 48000, Some(0)), &mut out).unwrap();
        let a = out.remove(0).1.into_audio().unwrap();
        // (the dynamics work and leave in double precision)
        assert!((a.data.to_f64()[0][50] - 0.02).abs() < 1e-8);
    }

    #[test]
    fn compand_transfer_function() {
        // values measured from ffmpeg 8.1 (attacks=0:decays=0, DC input)
        let t = Transfer::new(&[(-80.0, -80.0), (-40.0, -20.0), (-20.0, -10.0)], 6.0, 0.0).unwrap();
        for (i, o) in [
            (-90.0, -90.0),
            (-80.0, -79.0544),
            (-75.0, -72.4622),
            (-50.0, -35.0),
            (-40.0, -21.7889),
            (-30.0, -15.0),
            (-10.0, -5.0),
            (0.0, 0.0),
            (6.0, 6.0),
        ] {
            let got: f64 = i + 20.0 * t.gain(db_to_lin(i)).log10();
            assert!((got - o).abs() < 2e-3, "in {i} dB: out {got}, want {o}");
        }
        let t = Transfer::new(&[(-70.0, -70.0), (-60.0, -20.0), (1.0, 0.0)], 0.01, 0.0).unwrap();
        for (i, o) in [(-90.0, -90.0), (-65.0, -45.0), (-59.0, -19.6721), (-30.0, -10.1639), (0.0, -0.3279), (2.0, 2.0)]
        {
            let got: f64 = i + 20.0 * t.gain(db_to_lin(i)).log10();
            assert!((got - o).abs() < 2e-3, "default points, in {i} dB: out {got}, want {o}");
        }
        let t = Transfer::new(&[(-40.0, -40.0), (-20.0, -10.0), (0.0, -5.0)], 0.01, 3.0).unwrap();
        for (i, o) in [(-90.0, -87.0), (-30.0, -22.0), (-10.0, -4.5), (0.5, 0.5)] {
            let got: f64 = i + 20.0 * t.gain(db_to_lin(i)).log10();
            assert!((got - o).abs() < 2e-3, "gain=3, in {i} dB: out {got}, want {o}");
        }
    }

    #[test]
    fn compand_envelope_and_delay() {
        // attack 0 / decay 0: the gain follows the instantaneous level
        let x: Vec<f32> = vec![0.001, 0.01, 0.1, 0.5, 1.0];
        let r = run("compand", "attacks=0:decays=0:points=-80/-80|-20/-10", 48000, &[x.clone()], Chunk::Whole);
        let t = Transfer::new(&[(-80.0, -80.0), (-20.0, -10.0)], 0.01, 0.0).unwrap();
        for (i, v) in x.iter().enumerate() {
            let want = (*v as f64 * t.gain(*v as f64)) as f32;
            assert_eq!(r.planes[0][i], want);
        }
        // the soft-knee option survives the argument parser, positional or named
        let a = run("compand", "0:0:-80/-80|-40/-20|-20/-10:6", 48000, &[vec![0.01; 10]], Chunk::Whole);
        let b = run(
            "compand",
            "attacks=0:decays=0:points=-80/-80|-40/-20|-20/-10:soft-knee=6",
            48000,
            &[vec![0.01; 10]],
            Chunk::Whole,
        );
        let hard =
            run("compand", "attacks=0:decays=0:points=-80/-80|-40/-20|-20/-10", 48000, &[vec![0.01; 10]], Chunk::Whole);
        assert_eq!(a.planes, b.planes);
        assert!((a.planes[0][5] - 0.01 * db_to_lin(40.0 - 21.7889) as f32).abs() < 1e-5);
        assert!((hard.planes[0][5] - 0.1).abs() < 1e-3);
        // look-ahead: with a delay the gain reduction is already there when the burst arrives
        let mut x = vec![0.01f32; 4800];
        x.extend(vec![0.9f32; 4800]);
        let args = "attacks=0.001:decays=0.5:points=-80/-80|-40/-40|0/-20:volume=-40";
        let plain = run("compand", args, 48000, &[x.clone()], Chunk::Fixed(500));
        let ahead = run("compand", &format!("{args}:delay=0.01"), 48000, &[x.clone()], Chunk::Fixed(500));
        assert_eq!(ahead.samples(), x.len());
        assert!(plain.planes[0][4800] > 0.5, "without delay the first loud sample overshoots");
        assert!(ahead.planes[0][4800] < 0.12, "with delay it does not: {}", ahead.planes[0][4800]);
    }

    #[test]
    fn limiter_never_exceeds_ceiling() {
        let rate = 48000;
        let mut x = program(3, rate, 48000 * 3);
        for (i, v) in x.iter_mut().enumerate() {
            *v *= if (i / 12000) % 2 == 0 { 4.0 } else { 0.3 };
        }
        x[5000] = 3.0; // isolated click
        for args in [
            "limit=0.5:level=0",
            "limit=0.25:level=0:attack=1:release=10",
            "limit=0.5:level=0:asc=1:asc_level=1",
            "limit=0.7:level=0:latency=1",
        ] {
            let r = run("alimiter", args, rate, &[x.clone(), x.clone()], Chunk::Random(6));
            let limit: f64 = args.split(':').next().unwrap()[6..].parse().unwrap();
            assert!(peak(&r.planes[0]) <= limit + 1e-6, "alimiter={args}: peak {}", peak(&r.planes[0]));
            assert_eq!(r.samples(), x.len());
        }
        // auto level scales the ceiling back to full scale
        let r = run("alimiter", "limit=0.5", rate, &[x.clone()], Chunk::Whole);
        assert!(peak(&r.planes[0]) <= 1.0 + 1e-6 && peak(&r.planes[0]) > 0.99);
        // level_in / level_out
        let r = run(
            "alimiter",
            "limit=1:level_in=0.5:level_out=0.5:level=0:latency=1",
            rate,
            &[vec![0.4; 2000]],
            Chunk::Whole,
        );
        assert!((r.planes[0][1000] - 0.1).abs() < 1e-7);
    }

    #[test]
    fn limiter_delay_matches_attack() {
        let rate = 48000;
        let x = noise(4, 20000, 0.5);
        // without compensation the signal comes out `attack` later (like ffmpeg)
        let r = run("alimiter", "limit=1:level=0:attack=5", rate, &[x.clone()], Chunk::Random(2));
        let d = 239;
        assert!(r.planes[0][..d].iter().all(|v| *v == 0.0));
        assert_eq!(&r.planes[0][d..], &x[..x.len() - d]);
        // a limited burst recovers within about the release time
        let mut x = vec![0.2f32; 48000];
        for v in &mut x[12000..24000] {
            *v = 0.9;
        }
        let r = run("alimiter", "limit=0.5:level=0:latency=1:release=50", rate, &[x], Chunk::Fixed(4096));
        let y = &r.planes[0];
        assert!((y[11000] - 0.2).abs() < 1e-6, "untouched before the look-ahead window");
        assert!(y[12000] <= 0.5 + 1e-6 && y[18000] <= 0.5 + 1e-6 && y[18000] > 0.499);
        assert!(y[24100] < 0.2, "still recovering right after the burst");
        assert!((y[24000 + 2400 + 300] - 0.2).abs() < 1e-6, "recovered after the release time");
        assert_eq!(Limiter::new(48000, 1, 1.0, 10.0, 100.0).lookahead(), 480);
    }

    /// Without a threshold every frame counts in the smoothing, a silent one too:
    /// the output after a pause is what ffmpeg gives (the gain is not held).
    #[test]
    fn dynaudnorm_without_threshold_counts_silent_frames() {
        let r = 8000u32;
        let mut x = sine(200.0, r, 8000, 0.1);
        x.extend(vec![0.0; 8000]);
        x.extend(sine(200.0, r, 8000, 0.1));
        let a = run("dynaudnorm", "f=100:g=5", r, &[x.clone()], Chunk::Whole);
        let b = run("dynaudnorm", "f=100:g=5:t=0.001", r, &[x.clone()], Chunk::Whole);
        assert_eq!(a.samples(), x.len());
        // the two differ around the pause: with a threshold the silent frames are skipped
        let d = a.planes[0].iter().zip(&b.planes[0]).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        assert!(d > 1e-3, "threshold has no effect ({d})");
    }

    #[test]
    fn dynaudnorm_normalises_towards_peak() {
        let rate = 48000;
        let x: Vec<f32> = sine(440.0, rate, rate as usize * 6, 0.1);
        let r = run("dynaudnorm", "f=100:g=5", rate, &[x.clone()], Chunk::Random(3));
        assert_eq!(r.samples(), x.len());
        r.assert_contiguous();
        // steady state: peak 0.1 -> gain bound(10, 9.5)
        let want = 0.1 * bound(10.0, 9.5);
        let mid = peak(&r.planes[0][rate as usize * 2..rate as usize * 4]);
        assert!((mid - want).abs() < 1e-3, "steady-state peak {mid}, want {want}");
        assert!(peak(&r.planes[0]) <= 0.95);
        // max gain is respected
        let r = run("dynaudnorm", "f=100:g=5:m=2", rate, &[x.clone()], Chunk::Whole);
        assert!(peak(&r.planes[0]) <= 0.2 + 1e-6);
        // target RMS
        let r = run("dynaudnorm", "f=100:g=5:r=0.1", rate, &[x.clone()], Chunk::Whole);
        let got = rms(&r.planes[0][rate as usize * 2..rate as usize * 4]);
        assert!((got - bound(10.0, 0.1 / (0.1 / 2f64.sqrt())) * 0.1 / 2f64.sqrt()).abs() < 2e-3, "rms {got}");
        // without coupling a quiet channel is raised independently
        let quiet: Vec<f32> = x.iter().map(|v| v * 0.1).collect();
        let r = run("dynaudnorm", "f=100:g=5:n=0", rate, &[x.clone(), quiet.clone()], Chunk::Whole);
        let (a, b) = (peak(&r.planes[0][96000..192000]), peak(&r.planes[1][96000..192000]));
        assert!((b - 0.1).abs() < 1e-3 && (a - 0.766).abs() < 1e-3, "uncoupled peaks {a} {b}");
        let r = run("dynaudnorm", "f=100:g=5:n=1", rate, &[x.clone(), quiet], Chunk::Whole);
        let (a, b) = (peak(&r.planes[0][96000..192000]), peak(&r.planes[1][96000..192000]));
        assert!((a / b - 10.0).abs() < 0.05, "coupled channels keep their balance: {a} {b}");
        // DC correction removes an offset
        let off: Vec<f32> = x.iter().map(|v| v + 0.2).collect();
        let r = run("dynaudnorm", "f=100:g=5:c=1", rate, &[off], Chunk::Whole);
        let mean = r.planes[0][96000..192000].iter().map(|v| *v as f64).sum::<f64>() / 96000.0;
        assert!(mean.abs() < 0.01, "dc {mean}");
    }

    #[test]
    fn erf_is_accurate() {
        for (x, want) in [
            (0.0, 0.0),
            (0.1, 0.1124629160182849),
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497149),
            (2.0, 0.9953222650189527),
            (3.0, 0.9999779095030014),
            (5.0, 0.9999999999984626),
        ] {
            assert!((erf(x) - want).abs() < 1e-13, "erf({x}) = {}", erf(x));
            assert!((erf(-x) + want).abs() < 1e-13);
        }
    }

    #[test]
    fn matches_ffmpeg() {
        let rate = 44100;
        let input = stereo_program(rate, 8);
        // (filter, args, max abs error allowed, minimum SNR in dB)
        let cases: &[(&str, &str, f64, f64)] = &[
            ("acompressor", "", 1e-6, 120.0),
            (
                "acompressor",
                "detection=peak:link=maximum:threshold=0.05:ratio=6:attack=5:release=80:makeup=2:knee=1",
                1e-6,
                120.0,
            ),
            ("acompressor", "mode=upward:threshold=0.1:ratio=3:mix=0.7:level_in=1.5:level_sc=0.8", 1e-6, 120.0),
            ("agate", "", 1e-6, 120.0),
            (
                "agate",
                "detection=peak:link=maximum:threshold=0.05:ratio=4:range=0.01:attack=5:release=100:knee=1",
                1e-6,
                120.0,
            ),
            ("agate", "mode=upward:threshold=0.2:ratio=1.5:makeup=2:level_in=0.7", 1e-6, 120.0),
            ("compand", "", 1e-6, 120.0),
            (
                "compand",
                "attacks=0.02|0.05:decays=0.2|0.3:points=-80/-80|-40/-20|-20/-10:soft-knee=6:gain=-3:volume=-40",
                1e-6,
                120.0,
            ),
            ("compand", "0.01:0.3:-60/-60|-30/-10|-5/-5:6:0:-90:0.05", 1e-6, 120.0),
            ("dynaudnorm", "", 1e-6, 120.0),
            ("dynaudnorm", "f=100:g=7:p=0.8:m=20", 1e-6, 120.0),
            ("dynaudnorm", "f=100:g=7:b=1", 1e-6, 120.0),
            ("dynaudnorm", "f=200:g=11:n=0:r=0.2", 1e-6, 120.0),
            ("dynaudnorm", "f=150:g=5:t=0.05", 1e-6, 120.0),
            ("dynaudnorm", "f=50:g=5:p=0.5:m=3:c=1", 1e-5, 100.0),
            // `compress`: ffmpeg's threshold search depends on out-of-range llrint()
            // behaviour (differs between x86 and ARM builds); we follow the x86 result.
            ("dynaudnorm", "f=150:g=5:s=4", 0.05, 30.0),
            // alimiter is an independent design: same ceiling and timing, different gain curve
            ("alimiter", "limit=0.5:level=0", 0.5, 15.0),
            ("alimiter", "limit=0.5:attack=10:release=200:level=0:latency=1", 0.2, 25.0),
        ];
        for (n, a, tol, min_snr) in cases {
            let Some((snr, err)) = ffmpeg_cmp(n, a, rate, &input) else { return };
            assert!(err <= *tol, "{n}={a}: max error {err} > {tol}");
            assert!(snr >= *min_snr, "{n}={a}: SNR {snr} < {min_snr}");
        }
        // a partial last frame and a stream shorter than the filter window
        let short: Vec<Vec<f32>> = input.iter().map(|c| c[..100_000 + 1234].to_vec()).collect();
        for a in ["f=100:g=5", "f=100:g=101", "f=300:g=31:n=0"] {
            let Some((_, err)) = ffmpeg_cmp("dynaudnorm", a, rate, &short) else { return };
            assert!(err <= 1e-6, "dynaudnorm={a} (short input): max error {err}");
        }
    }
}
