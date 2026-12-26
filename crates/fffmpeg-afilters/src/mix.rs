//! Mixing and fading: `amix`, `afade`, `acrossfade`, plus the [`Aligner`] that
//! time-aligns the inputs of every multi-input filter in this crate.
use crate::util::{audio_frame, audio_inputs, desc, into_f32, planes, pts_in_samples, Ctx, Dsp, Fifo, O};
use fffmpeg_core::{
    AudioData, AudioFrame, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result,
};
use std::collections::VecDeque;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------------------
// input alignment
// ---------------------------------------------------------------------------------------

/// Buffers several audio inputs and lines them up on a common sample clock.
///
/// Each input's position is taken from the pts of its *first* frame (0 when absent).
/// Once every input has started (or ended) the earliest start becomes the origin and
/// later starters are preceded by virtual silence. Timestamp gaps inside a stream
/// are not re-synchronised.
pub struct Aligner {
    fifos: Vec<Fifo>,
    start: Vec<Option<i64>>,
    /// Virtual leading silence still to be consumed per input.
    lead: Vec<usize>,
    eof: Vec<bool>,
    origin: Option<i64>,
    out_pos: i64,
}

impl Aligner {
    pub fn new(channels: &[usize], _rate: u32) -> Aligner {
        Aligner {
            fifos: channels.iter().map(|&c| Fifo::new(c)).collect(),
            start: vec![None; channels.len()],
            lead: vec![0; channels.len()],
            eof: vec![false; channels.len()],
            origin: None,
            out_pos: 0,
        }
    }
    pub fn push(&mut self, pad: usize, a: &AudioFrame) -> Result<()> {
        let f = self.fifos.get_mut(pad).ok_or_else(|| Error::invalid("frame on unknown input pad"))?;
        let p = planes(a);
        if p.len() != f.channels() {
            return Err(Error::invalid(format!(
                "input {pad}: frame has {} channels, expected {}",
                p.len(),
                f.channels()
            )));
        }
        if self.start[pad].is_none() {
            self.start[pad] = Some(pts_in_samples(a).unwrap_or(0));
        }
        f.push(p);
        Ok(())
    }
    pub fn set_eof(&mut self, pad: usize) {
        if let Some(e) = self.eof.get_mut(pad) {
            *e = true;
        }
    }
    pub fn is_eof(&self, pad: usize) -> bool {
        self.eof[pad]
    }
    /// True once the common origin is known. Call before `avail` / `take`.
    pub fn ready(&mut self) -> bool {
        if self.origin.is_some() {
            return true;
        }
        if !(0..self.fifos.len()).all(|i| self.start[i].is_some() || self.eof[i]) {
            return false;
        }
        let origin = self.start.iter().flatten().copied().min().unwrap_or(0);
        for i in 0..self.fifos.len() {
            if let Some(s) = self.start[i] {
                // Bound the virtual silence to something sane (one day at 192 kHz).
                self.lead[i] = (s - origin).clamp(0, 192_000 * 86_400) as usize;
            }
        }
        self.origin = Some(origin);
        true
    }
    /// Samples that can be taken from input `pad` right now.
    pub fn avail(&self, pad: usize) -> usize {
        self.lead[pad] + self.fifos[pad].len()
    }
    /// Input `pad` has ended and all its samples were consumed.
    pub fn finished(&self, pad: usize) -> bool {
        self.eof[pad] && self.avail(pad) == 0
    }
    /// Remove `n` samples from input `pad` (at most `avail`).
    pub fn take(&mut self, pad: usize, n: usize) -> Vec<Vec<f32>> {
        let n = n.min(self.avail(pad));
        let z = self.lead[pad].min(n);
        self.lead[pad] -= z;
        if z == 0 {
            return self.fifos[pad].pop(n);
        }
        let rest = self.fifos[pad].pop(n - z);
        rest.into_iter()
            .map(|r| {
                let mut v = vec![0.0f32; z];
                v.extend_from_slice(&r);
                v
            })
            .collect()
    }
    /// Advance the output clock by `n` samples.
    pub fn advance(&mut self, n: usize) {
        self.out_pos += n as i64;
    }
    /// Samples emitted so far.
    pub fn position(&self) -> i64 {
        self.out_pos
    }
    /// pts (in samples) of the next output sample.
    pub fn pts(&self) -> Option<i64> {
        self.origin.map(|o| o + self.out_pos)
    }
}

// ---------------------------------------------------------------------------------------
// fade curves
// ---------------------------------------------------------------------------------------

/// ffmpeg's fade curve names, in option order (index − 1 is the ffmpeg enum value).
pub const CURVE_NAMES: [&str; 24] = [
    "nofade", "tri", "qsin", "esin", "hsin", "log", "ipar", "qua", "cub", "squ", "cbr", "par", "exp", "iqsin", "ihsin",
    "dese", "desi", "losi", "sinc", "isinc", "quat", "quatr", "qsin2", "hsin2",
];

/// Gain of fade curve `curve` (index into [`CURVE_NAMES`]) at progress `x` in `[0, 1]`.
pub fn fade_gain(curve: usize, x: f64) -> f64 {
    let g = x.clamp(0.0, 1.0);
    match curve {
        0 => 1.0,
        1 => g,
        2 => (g * PI / 2.0).sin(),
        3 => 1.0 - (PI / 4.0 * ((2.0 * g - 1.0).powi(3) + 1.0)).cos(),
        4 => (1.0 - (g * PI).cos()) / 2.0,
        5 => (1.0 + 0.2 * g.log10()).clamp(0.0, 1.0),
        6 => 1.0 - (1.0 - g) * (1.0 - g),
        7 => g * g,
        8 => g * g * g,
        9 => g.sqrt(),
        10 => g.cbrt(),
        11 => 1.0 - (1.0 - g).sqrt(),
        12 => {
            // −100 dB .. 0 dB
            (-11.512925464970227 * (1.0 - g)).exp()
        }
        13 => std::f64::consts::FRAC_2_PI * g.asin(),
        14 => std::f64::consts::FRAC_1_PI * (1.0 - 2.0 * g).acos(),
        15 => {
            if g <= 0.5 {
                (2.0 * g).cbrt() / 2.0
            } else {
                1.0 - (2.0 * (1.0 - g)).cbrt() / 2.0
            }
        }
        16 => {
            if g <= 0.5 {
                (2.0 * g).powi(3) / 2.0
            } else {
                1.0 - (2.0 * (1.0 - g)).powi(3) / 2.0
            }
        }
        17 => {
            let a = 1.0 / (1.0 - 0.787) - 1.0;
            let big_a = 1.0 / (1.0 + (-((g - 0.5) * a * 2.0)).exp());
            let b = 1.0 / (1.0 + a.exp());
            let c = 1.0 / (1.0 + (-a).exp());
            (big_a - b) / (c - b)
        }
        18 => {
            if g >= 1.0 {
                1.0
            } else {
                (PI * (1.0 - g)).sin() / (PI * (1.0 - g))
            }
        }
        19 => {
            if g <= 0.0 {
                0.0
            } else {
                1.0 - (PI * g).sin() / (PI * g)
            }
        }
        20 => g * g * g * g,
        21 => g.sqrt().sqrt(),
        22 => (g * PI / 2.0).sin().powi(2),
        23 => ((1.0 - (g * PI).cos()) / 2.0).powi(2),
        _ => g,
    }
}

fn curve_opt(o: &O, names: &[&str]) -> Result<usize> {
    match o.raw(names) {
        None => Ok(1),
        Some(v) => {
            let v = v.trim();
            if let Some(i) = CURVE_NAMES.iter().position(|n| *n == v) {
                return Ok(i);
            }
            match v.parse::<i64>() {
                Ok(i) if (-1..=22).contains(&i) => Ok((i + 1) as usize),
                _ => Err(Error::arg(format!("unknown fade curve '{v}'"))),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// afade
// ---------------------------------------------------------------------------------------

struct AFade {
    out: bool,
    start_sample: i64,
    nb_samples: i64,
    start_time: Option<f64>,
    duration: Option<f64>,
    curve: usize,
    silence: f64,
    unity: f64,
    /// Sample position used when frames carry no pts.
    counter: i64,
}

fn make_afade(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let f = AFade {
        out: o.choice(&["type", "t"], &["in", "out"], 0)? == 1,
        start_sample: o.int_in(&["start_sample", "ss"], 0, 0, i64::MAX)?,
        nb_samples: o.int_in(&["nb_samples", "ns"], 44100, 1, i64::MAX)?,
        start_time: o.secs(&["start_time", "st"])?,
        duration: o.secs(&["duration", "d"])?,
        curve: curve_opt(&o, &["curve", "c"])?,
        silence: o.num_in(&["silence"], 0.0, 0.0, 1.0)?,
        unity: o.num_in(&["unity"], 1.0, 0.0, 1.0)?,
        counter: 0,
    };
    crate::util::simple(f)
}

impl Dsp for AFade {
    fn setup(&mut self, rate: u32, _channels: usize) -> Result<()> {
        if let Some(t) = self.start_time {
            if t != 0.0 || self.start_sample == 0 {
                self.start_sample = (t * rate as f64).round() as i64;
            }
        }
        if let Some(d) = self.duration {
            if d > 0.0 {
                self.nb_samples = ((d * rate as f64).round() as i64).max(1);
            }
        }
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], ctx: &Ctx) {
        let n = ch.first().map_or(0, |c| c.len()) as i64;
        let cur = match ctx.pts {
            Some(p) => fffmpeg_core::rescale(p, ctx.tb, fffmpeg_core::Rational::new(1, ctx.rate.max(1) as i64)),
            None => self.counter,
        };
        self.counter = cur + n;
        if n == 0 {
            return;
        }
        let (s, e) = (self.start_sample, self.start_sample.saturating_add(self.nb_samples));
        // Entirely in the "unity" or "silence" part?
        let (before, after) = (cur + n <= s, cur >= e);
        let flat = if before {
            Some(if self.out { self.unity } else { self.silence })
        } else if after {
            Some(if self.out { self.silence } else { self.unity })
        } else {
            None
        };
        if let Some(g) = flat {
            if g != 1.0 {
                let g = g as f32;
                for c in ch.iter_mut() {
                    for v in c.iter_mut() {
                        *v *= g;
                    }
                }
            }
            return;
        }
        let range = self.nb_samples as f64;
        let (curve, sil, uni, out) = (self.curve, self.silence, self.unity, self.out);
        let gain = |i: i64| -> f32 {
            let idx = if out { e - (cur + i) } else { cur + i - s };
            (sil + (uni - sil) * fade_gain(curve, idx as f64 / range)) as f32
        };
        // Compute the gain ramp once, apply to every channel.
        let gains: Vec<f32> = (0..n).map(gain).collect();
        for c in ch.iter_mut() {
            for (v, g) in c.iter_mut().zip(&gains) {
                *v *= g;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// acrossfade
// ---------------------------------------------------------------------------------------

struct ACrossFade {
    n_inputs: usize,
    ns: usize,
    duration: Option<f64>,
    overlap: bool,
    c1: usize,
    c2: usize,
    rate: u32,
    channels: usize,
    /// What every input delivered and was not taken yet.
    waiting: Vec<Waiting>,
    eof: Vec<bool>,
    /// The current stream: whole frames as they came, the oldest first, as long as
    /// fewer than `ns` samples would stay behind without them.
    hold: VecDeque<AudioFrame>,
    held: usize,
    cur: usize,
    first_pts: Option<i64>,
    emitted: i64,
    done: bool,
}

/// Frames of one input of `acrossfade` in the sample format they arrived in.
#[derive(Default)]
struct Waiting {
    frames: VecDeque<AudioFrame>,
    samples: usize,
}

impl Waiting {
    /// Remove and return the first `n` samples (`n <= samples`).
    fn take(&mut self, n: usize, channels: usize) -> Vec<Vec<f32>> {
        let mut head = vec![Vec::with_capacity(n); channels];
        let mut left = n;
        while left > 0 {
            let Some(a) = self.frames.pop_front() else { break };
            let Ok(mut a) = into_f32(Frame::Audio(a)) else { continue };
            let AudioData::F32(p) = &mut a.data else { continue };
            let k = left.min(p.first().map_or(0, |c| c.len()));
            for (h, c) in head.iter_mut().zip(p.iter_mut()) {
                h.extend_from_slice(&c[..k]);
                c.drain(..k);
            }
            left -= k;
            self.samples -= k;
            if p.first().is_some_and(|c| !c.is_empty()) {
                a.blocks.clear();
                self.frames.push_front(a);
            }
        }
        head
    }
}

fn make_acrossfade(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    Ok(Box::new(ACrossFade {
        n_inputs: o.int_in(&["inputs"], 2, 1, 64)? as usize,
        ns: o.int_in(&["nb_samples", "ns"], 44100, 1, 214_748_364)? as usize,
        duration: o.secs(&["duration", "d"])?,
        overlap: o.flag(&["overlap", "o"], true),
        c1: curve_opt(&o, &["curve1", "c1"])?,
        c2: curve_opt(&o, &["curve2", "c2"])?,
        rate: 0,
        channels: 0,
        waiting: Vec::new(),
        eof: Vec::new(),
        hold: VecDeque::new(),
        held: 0,
        cur: 0,
        first_pts: None,
        emitted: 0,
        done: false,
    }))
}

impl ACrossFade {
    fn emit(&mut self, ch: Vec<Vec<f32>>, out: &mut FilterOutput) {
        let n = ch.first().map_or(0, |c| c.len());
        if n == 0 {
            return;
        }
        let pts = self.first_pts.unwrap_or(0) + self.emitted;
        self.emitted += n as i64;
        out.push((0, audio_frame(ch, self.rate, Some(pts))));
    }
    fn pump(&mut self, out: &mut FilterOutput) {
        loop {
            if self.done {
                return;
            }
            let last = self.cur + 1 >= self.n_inputs;
            // The frames of the current input pass as they are; only the newest stay,
            // enough of them to hold the last `ns` samples.
            while let Some(a) = self.waiting[self.cur].frames.pop_front() {
                self.held += a.samples();
                self.hold.push_back(a);
            }
            self.waiting[self.cur].samples = 0;
            while let Some(n) = self.hold.front().map(|f| f.samples()) {
                if !last && self.held - n < self.ns {
                    break;
                }
                self.held -= n;
                if let Some(mut a) = self.hold.pop_front().filter(|_| n > 0) {
                    // untouched, in its own sample format; only the time is ours
                    a.pts = Some(self.first_pts.unwrap_or(0) + self.emitted);
                    a.time_base = fffmpeg_core::Rational::new(1, self.rate.max(1) as i64);
                    self.emitted += n as i64;
                    out.push((0, Frame::Audio(a)));
                }
            }
            if last {
                // Nothing to fade into: everything went through.
                if self.eof[self.cur] {
                    self.done = true;
                }
                return;
            }
            if !self.eof[self.cur] {
                return;
            }
            // Current stream ended: we need the head of the next one.
            let nxt = self.cur + 1;
            if self.waiting[nxt].samples < self.ns && !self.eof[nxt] {
                return;
            }
            let tail_n = self.held;
            let mut tail = vec![Vec::with_capacity(tail_n); self.channels];
            for f in self.hold.drain(..) {
                if let Ok(f) = into_f32(Frame::Audio(f)) {
                    for (t, c) in tail.iter_mut().zip(planes(&f)) {
                        t.extend_from_slice(c);
                    }
                }
            }
            self.held = 0;
            let ns = self.ns as f64;
            if self.overlap {
                let k = tail_n.min(self.waiting[nxt].samples).min(self.ns);
                // Anything of the tail that cannot overlap goes out unfaded first.
                let pre = tail_n - k;
                if pre > 0 {
                    self.emit(tail.iter().map(|c| c[..pre].to_vec()).collect(), out);
                }
                let head = self.waiting[nxt].take(k, self.channels);
                let kf = k.max(1) as f64;
                // mixed into the tail, a stretch of gains at a time: a long fade
                // needs no memory of its own
                const RUN: usize = 1024;
                let (mut g_out, mut g_in) = ([0f32; RUN], [0f32; RUN]);
                for from in (0..k).step_by(RUN) {
                    let m = RUN.min(k - from);
                    for (j, (o, i)) in g_out[..m].iter_mut().zip(&mut g_in[..m]).enumerate() {
                        *o = fade_gain(self.c1, (k - 1 - (from + j)) as f64 / kf) as f32;
                        *i = fade_gain(self.c2, (from + j) as f64 / kf) as f32;
                    }
                    for (t, h) in tail.iter_mut().zip(&head) {
                        let (t, h) = (&mut t[pre + from..pre + from + m], &h[from..from + m]);
                        for (((t, h), o), i) in t.iter_mut().zip(h).zip(&g_out[..m]).zip(&g_in[..m]) {
                            *t = *t * o + h * i;
                        }
                    }
                }
                for t in &mut tail {
                    t.drain(..pre);
                }
                self.emit(tail, out);
            } else {
                let k = tail_n.min(self.ns);
                let pre = tail_n - k;
                let faded: Vec<Vec<f32>> = tail
                    .iter()
                    .map(|c| {
                        c.iter()
                            .enumerate()
                            .map(|(i, v)| {
                                if i < pre {
                                    *v
                                } else {
                                    *v * fade_gain(self.c1, (k - 1 - (i - pre)) as f64 / ns.min(k as f64).max(1.0))
                                        as f32
                                }
                            })
                            .collect()
                    })
                    .collect();
                self.emit(faded, out);
                let k2 = self.waiting[nxt].samples.min(self.ns);
                let head = self.waiting[nxt].take(k2, self.channels);
                let k2f = k2.max(1) as f64;
                let faded: Vec<Vec<f32>> = head
                    .iter()
                    .map(|c| {
                        c.iter().enumerate().map(|(i, v)| *v * fade_gain(self.c2, i as f64 / k2f) as f32).collect()
                    })
                    .collect();
                self.emit(faded, out);
            }
            self.cur = nxt;
        }
    }
}

impl Filter for ACrossFade {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio; self.n_inputs]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        // an input that waits for its turn is kept in the format it has
        true
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let first = audio_inputs(inputs, self.n_inputs, "acrossfade")?;
        if inputs.iter().any(|i| i.sample_rate != first.sample_rate || i.channels != first.channels) {
            return Err(Error::arg("acrossfade: all inputs must have the same sample rate and channel count"));
        }
        self.rate = first.sample_rate;
        self.channels = first.channels as usize;
        if let Some(d) = self.duration {
            if d > 0.0 {
                self.ns = ((d * self.rate as f64).round() as usize).max(1);
            }
        }
        self.waiting = (0..self.n_inputs).map(|_| Waiting::default()).collect();
        self.eof = vec![false; self.n_inputs];
        Ok(vec![first])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = frame.into_audio()?;
        if pad >= self.waiting.len() || a.channels() != self.channels {
            return Err(Error::invalid("acrossfade: unexpected frame"));
        }
        if pad == 0 && self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        if pad >= self.cur {
            // as it came: an input whose turn has not come is only kept
            self.waiting[pad].samples += a.samples();
            self.waiting[pad].frames.push_back(a);
        }
        self.pump(out);
        Ok(())
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if pad < self.eof.len() {
            self.eof[pad] = true;
        }
        self.pump(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        for e in &mut self.eof {
            *e = true;
        }
        self.pump(out);
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.done
    }
}

// ---------------------------------------------------------------------------------------
// amix
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Ramp {
    from: f64,
    to: f64,
    start: i64,
    len: i64,
}

impl Ramp {
    #[inline]
    fn at(&self, pos: i64) -> f64 {
        if pos >= self.start + self.len || self.len <= 0 {
            self.to
        } else {
            self.from + (self.to - self.from) * ((pos - self.start) as f64 / self.len as f64)
        }
    }
}

/// `amix`: mixes N inputs (same sample rate and channel count).
///
/// The inputs are aligned by the pts of their first frames. When an input ends the
/// remaining inputs are re-normalised with a linear gain ramp of `dropout_transition`
/// seconds (sample-accurate and independent of frame sizes).
struct AMix {
    n_inputs: usize,
    /// 0 longest, 1 shortest, 2 first
    duration: usize,
    transition: f64,
    weights: Vec<f64>,
    normalize: bool,
    rate: u32,
    channels: usize,
    al: Option<Aligner>,
    active: Vec<bool>,
    ramps: Vec<Ramp>,
    done: bool,
}

fn make_amix(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let n = o.int_in(&["inputs"], 2, 1, 32767)? as usize;
    let mut weights = Vec::new();
    for w in o.string(&["weights"], "1 1").split([' ', '|', ',']).filter(|s| !s.is_empty()) {
        weights.push(crate::util::parse_num(w)?);
    }
    let last = weights.last().copied().unwrap_or(1.0);
    weights.resize(n, last);
    Ok(Box::new(AMix {
        n_inputs: n,
        duration: o.choice(&["duration"], &["longest", "shortest", "first"], 0)?,
        transition: o.num_in(&["dropout_transition"], 2.0, 0.0, 1e9)?,
        weights,
        normalize: o.flag(&["normalize"], true),
        rate: 0,
        channels: 0,
        al: None,
        active: vec![true; n],
        ramps: Vec::new(),
        done: false,
    }))
}

impl AMix {
    fn target(&self, i: usize) -> f64 {
        if !self.normalize {
            return self.weights[i];
        }
        let sum: f64 = (0..self.n_inputs).filter(|&k| self.active[k]).map(|k| self.weights[k].abs()).sum();
        if sum > 0.0 {
            self.weights[i] / sum
        } else {
            0.0
        }
    }
    fn pump(&mut self, out: &mut FilterOutput) {
        if self.done {
            return;
        }
        let Some(mut al) = self.al.take() else { return };
        if al.ready() {
            loop {
                // Inputs that ran dry for good leave the mix.
                let pos = al.position();
                let mut changed = false;
                for i in 0..self.n_inputs {
                    if self.active[i] && al.finished(i) {
                        self.active[i] = false;
                        changed = true;
                    }
                }
                let ended = match self.duration {
                    1 => self.active.iter().any(|a| !a),
                    2 => !self.active[0],
                    _ => self.active.iter().all(|a| !a),
                };
                if ended {
                    self.done = true;
                    break;
                }
                if changed {
                    let len = (self.transition * self.rate as f64).round() as i64;
                    for i in 0..self.n_inputs {
                        if self.active[i] {
                            let now = self.ramps[i].at(pos);
                            self.ramps[i] = Ramp { from: now, to: self.target(i), start: pos, len };
                        }
                    }
                }
                let n = (0..self.n_inputs).filter(|&i| self.active[i]).map(|i| al.avail(i)).min().unwrap_or(0);
                if n == 0 {
                    break;
                }
                let pts = al.pts();
                let mut mix = vec![vec![0.0f32; n]; self.channels];
                for i in 0..self.n_inputs {
                    if !self.active[i] {
                        continue;
                    }
                    let data = al.take(i, n);
                    let r = self.ramps[i];
                    let ramp_left = (r.start + r.len - pos).clamp(0, n as i64) as usize;
                    let steady = r.to as f32;
                    for (m, d) in mix.iter_mut().zip(&data) {
                        for k in 0..ramp_left {
                            m[k] += d[k] * r.at(pos + k as i64) as f32;
                        }
                        for (mv, dv) in m[ramp_left..].iter_mut().zip(&d[ramp_left..]) {
                            *mv += dv * steady;
                        }
                    }
                }
                al.advance(n);
                out.push((0, audio_frame(mix, self.rate, pts)));
            }
        }
        self.al = Some(al);
    }
}

impl Filter for AMix {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio; self.n_inputs]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let first = audio_inputs(inputs, self.n_inputs, "amix")?;
        if inputs.iter().any(|i| i.sample_rate != first.sample_rate || i.channels != first.channels) {
            return Err(Error::arg(
                "amix: all inputs must have the same sample rate and channel count (insert aresample / achannels)",
            ));
        }
        self.rate = first.sample_rate;
        self.channels = first.channels as usize;
        self.al = Some(Aligner::new(&vec![self.channels; self.n_inputs], self.rate));
        self.ramps =
            (0..self.n_inputs).map(|i| Ramp { from: self.target(i), to: self.target(i), start: 0, len: 0 }).collect();
        Ok(vec![first])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if self.done {
            return Ok(());
        }
        self.al.as_mut().ok_or_else(|| Error::invalid("filter not configured"))?.push(pad, &a)?;
        self.pump(out);
        Ok(())
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if let Some(al) = self.al.as_mut() {
            al.set_eof(pad);
        }
        self.pump(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if let Some(al) = self.al.as_mut() {
            for i in 0..self.n_inputs {
                al.set_eof(i);
            }
        }
        self.pump(out);
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.done
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "amix",
        "Audio mixing.",
        "N->A",
        &["inputs", "duration", "dropout_transition", "weights", "normalize"],
        make_amix,
    ));
    reg.add_filter(desc(
        "afade",
        "Fade in/out input audio.",
        "A->A",
        &["type", "start_sample", "nb_samples", "start_time", "duration", "curve"],
        make_afade,
    ));
    reg.add_filter(desc(
        "acrossfade",
        "Cross fade two (or more) input audio streams.",
        "AA->A",
        &["inputs", "nb_samples", "duration", "overlap", "curve1", "curve2"],
        make_acrossfade,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn afade_shapes() {
        let x = vec![vec![1.0f32; 3000]; 2];
        let r = run_chunk_invariant("afade", "t=in:ss=500:ns=1000", 48000, &x);
        assert_eq!(r.planes[0][0], 0.0);
        assert_eq!(r.planes[0][500], 0.0);
        assert!((r.planes[0][1000] - 0.5).abs() < 1e-6);
        assert_eq!(r.planes[0][1500], 1.0);
        assert_eq!(r.planes[1][2999], 1.0);
        let r = run_chunk_invariant("afade", "t=out:st=0.01:d=0.02", 48000, &x);
        assert_eq!(r.planes[0][479], 1.0);
        assert!((r.planes[0][960] - 0.5).abs() < 1e-6);
        assert_eq!(r.planes[0][1440], 0.0);
        assert_eq!(r.planes[0][2999], 0.0);
        // nofade is the identity
        let y = vec![noise(3, 3000, 0.9)];
        assert_eq!(run_chunk_invariant("afade", "curve=nofade", 48000, &y).planes, y);
        // every curve starts at 0 (or -100 dB for exp) and ends at 1, monotonic
        for c in 1..CURVE_NAMES.len() {
            assert!(fade_gain(c, 0.0).abs() < 2e-5, "{}", CURVE_NAMES[c]);
            assert!((fade_gain(c, 1.0) - 1.0).abs() < 1e-3, "{} ends at {}", CURVE_NAMES[c], fade_gain(c, 1.0));
            let mut prev = -1.0;
            for k in 0..=100 {
                let g = fade_gain(c, k as f64 / 100.0);
                assert!(g >= prev - 1e-12, "{} not monotonic", CURVE_NAMES[c]);
                prev = g;
            }
        }
    }

    #[test]
    fn afade_vs_ffmpeg_all_curves() {
        if ffmpeg_path().is_none() {
            return;
        }
        let x = vec![noise(5, 6000, 0.8), noise(6, 6000, 0.8)];
        for c in &CURVE_NAMES[1..] {
            // `exp` bottoms out at -100 dB (1e-5): ffmpeg keeps that residue inside the
            // frame that straddles the end of the fade, we go to true silence.
            let tol = if *c == "exp" { 1.2e-5 } else { 2e-6 };
            assert_matches_ffmpeg("afade", &format!("t=in:ss=1000:ns=3000:curve={c}"), 44100, &x, tol, 0);
            assert_matches_ffmpeg("afade", &format!("t=out:ss=2000:ns=2500:curve={c}"), 44100, &x, tol, 0);
        }
        assert_matches_ffmpeg("afade", "t=in:st=0.02:d=0.05:silence=0.2:unity=0.9", 44100, &x, 2e-6, 0);
    }

    #[test]
    fn amix_steady_and_dropout() {
        let a = vec![noise(1, 20000, 0.5)];
        let b = vec![noise(2, 8000, 0.5)];
        let ins = [In { rate: 8000, planes: &a, start: 0 }, In { rate: 8000, planes: &b, start: 0 }];
        let base = run_graph("amix", "inputs=2:dropout_transition=1", &ins, Chunk::Whole).unwrap().remove(0);
        assert_eq!(base.samples(), 20000);
        for i in 0..8000 {
            assert_eq!(base.planes[0][i], a[0][i] * 0.5 + b[0][i] * 0.5);
        }
        // after b ends, a ramps from 0.5 to 1.0 over one second (8000 samples)
        assert!((base.planes[0][12000] - a[0][12000] * 0.75).abs() < 1e-6);
        assert_eq!(base.planes[0][16500], a[0][16500]);
        for c in [Chunk::Random(1), Chunk::Fixed(1000), Chunk::Random(77)] {
            let r = run_graph("amix", "inputs=2:dropout_transition=1", &ins, c).unwrap().remove(0);
            assert_eq!(r.planes, base.planes, "{c:?}");
            r.assert_contiguous();
        }
        let r = run_graph("amix", "inputs=2:duration=shortest", &ins, Chunk::Random(2)).unwrap().remove(0);
        assert_eq!(r.samples(), 8000);
        let r = run_graph("amix", "inputs=2:duration=first:weights=3 1:normalize=0", &ins, Chunk::Random(2))
            .unwrap()
            .remove(0);
        assert_eq!(r.samples(), 20000);
        assert_eq!(r.planes[0][10], a[0][10] * 3.0 + b[0][10]);
        assert_eq!(r.planes[0][9000], a[0][9000] * 3.0);
    }

    #[test]
    fn amix_aligns_by_pts() {
        let a = vec![vec![1.0f32; 1000]];
        let b = vec![vec![1.0f32; 1000]];
        let ins = [In { rate: 8000, planes: &a, start: 100 }, In { rate: 8000, planes: &b, start: 400 }];
        let r =
            run_graph("amix", "inputs=2:normalize=0:dropout_transition=0", &ins, Chunk::Random(6)).unwrap().remove(0);
        assert_eq!(r.frames[0].0, Some(100));
        assert_eq!(r.samples(), 1300);
        assert_eq!(r.planes[0][299], 1.0);
        assert_eq!(r.planes[0][300], 2.0);
        assert_eq!(r.planes[0][999], 2.0);
        assert_eq!(r.planes[0][1000], 1.0);
    }

    #[test]
    fn amix_vs_ffmpeg() {
        let a = vec![noise(1, 9000, 0.5), noise(3, 9000, 0.5)];
        let b = vec![noise(2, 9000, 0.5), noise(4, 9000, 0.5)];
        let c = vec![noise(7, 9000, 0.5), noise(8, 9000, 0.5)];
        let Some(t) = ffmpeg_filter(
            "[0:a][1:a][2:a]amix=inputs=3:weights=1 2 0.5",
            &[(44100, &a), (44100, &b), (44100, &c)],
            2,
            &[],
        ) else {
            return;
        };
        let ins = [
            In { rate: 44100, planes: &a, start: 0 },
            In { rate: 44100, planes: &b, start: 0 },
            In { rate: 44100, planes: &c, start: 0 },
        ];
        let r = run_graph("amix", "inputs=3:weights=1 2 0.5", &ins, Chunk::Random(4)).unwrap().remove(0);
        assert_eq!(r.samples(), t.planes[0].len());
        for ch in 0..2 {
            let d = max_abs_diff(&r.planes[ch], &t.planes[ch]);
            assert!(d < 2e-6, "amix differs from ffmpeg by {d}");
        }
    }

    #[test]
    fn acrossfade_basic() {
        let a = vec![vec![1.0f32; 5000]];
        let b = vec![vec![-1.0f32; 4000]];
        let ins = [In { rate: 8000, planes: &a, start: 50 }, In { rate: 8000, planes: &b, start: 0 }];
        let base = run_graph("acrossfade", "ns=1000", &ins, Chunk::Whole).unwrap().remove(0);
        assert_eq!(base.samples(), 8000);
        assert_eq!(base.frames[0].0, Some(50));
        assert_eq!(base.planes[0][3999], 1.0);
        // midpoint of a linear crossfade between +1 and -1
        assert!(base.planes[0][4500].abs() < 2e-3);
        assert_eq!(base.planes[0][5000], -1.0);
        for c in [Chunk::Random(5), Chunk::Fixed(64), Chunk::Random(99)] {
            let r = run_graph("acrossfade", "ns=1000", &ins, c).unwrap().remove(0);
            assert_eq!(r.planes, base.planes);
            r.assert_contiguous();
        }
        let r = run_graph("acrossfade", "ns=1000:o=0", &ins, Chunk::Random(5)).unwrap().remove(0);
        assert_eq!(r.samples(), 9000);
        assert!(r.planes[0][4999].abs() < 2e-3 && r.planes[0][5000].abs() < 2e-3);
        // three inputs
        let c3 = vec![vec![0.5f32; 3000]];
        let ins3 = [
            In { rate: 8000, planes: &a, start: 0 },
            In { rate: 8000, planes: &b, start: 0 },
            In { rate: 8000, planes: &c3, start: 0 },
        ];
        let r = run_graph("acrossfade", "inputs=3:ns=500", &ins3, Chunk::Random(5)).unwrap().remove(0);
        assert_eq!(r.samples(), 5000 + 4000 + 3000 - 1000);
        assert_eq!(*r.planes[0].last().unwrap(), 0.5);
    }

    #[test]
    fn acrossfade_vs_ffmpeg() {
        let a = vec![noise(1, 9000, 0.5), noise(3, 9000, 0.5)];
        let b = vec![noise(2, 7000, 0.5), noise(4, 7000, 0.5)];
        for args in ["ns=2000:c1=tri:c2=tri", "ns=3000:c1=qsin:c2=exp", "ns=1500:o=0:c1=hsin:c2=log"] {
            let Some(t) = ffmpeg_filter(&format!("[0:a][1:a]acrossfade={args}"), &[(44100, &a), (44100, &b)], 2, &[])
            else {
                return;
            };
            let ins = [In { rate: 44100, planes: &a, start: 0 }, In { rate: 44100, planes: &b, start: 0 }];
            let r = run_graph("acrossfade", args, &ins, Chunk::Random(4)).unwrap().remove(0);
            assert_eq!(r.samples(), t.planes[0].len(), "{args}");
            for ch in 0..2 {
                let d = max_abs_diff(&r.planes[ch], &t.planes[ch]);
                assert!(d < 2e-6, "acrossfade={args} differs from ffmpeg by {d}");
            }
        }
    }
}
