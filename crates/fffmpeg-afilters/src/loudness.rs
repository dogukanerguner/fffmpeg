//! EBU R128 / ITU-R BS.1770 loudness: the reusable [`R128Meter`] and the `ebur128`
//! measurement filter. (`loudnorm` has its own meter, see [`crate::loudnorm`].)
//!
//! Implemented from the public specifications (ITU-R BS.1770-4, EBU Tech 3341 / 3342).
use crate::util::{audio_inputs, default_layout, desc, O};
use fffmpeg_core::{AudioData, AudioFrame, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Registry, Result};
use std::f64::consts::PI;

// ---------------------------------------------------------------------------------------
// K-weighting
// ---------------------------------------------------------------------------------------

/// The two BS.1770 "K" pre-filter stages (high shelf + RLB high-pass) designed for an
/// arbitrary sample rate. Coefficients are `[b0, b1, b2, a1, a2]`.
pub fn k_weighting(rate: f64) -> [[f64; 5]; 2] {
    // Stage 1: spherical-head high shelf.
    let f0 = 1681.974450955533;
    let g = 3.999843853973347;
    let q = 0.7071752369554196;
    let k = (PI * f0 / rate).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let s1 = [
        (vh + vb * k / q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    ];
    // Stage 2: RLB high-pass.
    let f0 = 38.13547087602444;
    let q = 0.5003270373238773;
    let k = (PI * f0 / rate).tan();
    let a0 = 1.0 + k / q + k * k;
    let s2 = [1.0, -2.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0];
    [s1, s2]
}

/// Per-channel K filter state (two transposed direct form II biquads).
#[derive(Clone, Debug, Default)]
struct KState {
    z: [f64; 4],
    /// Running sum of squared outputs of the current block (kept here so the order of
    /// additions does not depend on how the input is chunked).
    acc: f64,
}

impl KState {
    /// Filter `x`, adding the squared outputs to `self.acc`.
    #[inline]
    fn energy(&mut self, c: &[[f64; 5]; 2], x: &[f32]) {
        let [a, b] = *c;
        let [mut z0, mut z1, mut z2, mut z3] = self.z;
        let mut acc = self.acc;
        for &s in x {
            let s = s as f64;
            let y = a[0] * s + z0;
            z0 = a[1] * s - a[3] * y + z1;
            z1 = a[2] * s - a[4] * y;
            let w = b[0] * y + z2;
            z2 = b[1] * y - b[3] * w + z3;
            z3 = b[2] * y - b[4] * w;
            acc += w * w;
        }
        // Flush denormals so silence stays cheap.
        for v in [&mut z0, &mut z1, &mut z2, &mut z3] {
            if v.abs() < 1e-300 {
                *v = 0.0;
            }
        }
        self.z = [z0, z1, z2, z3];
        self.acc = acc;
    }
    /// Take the accumulated energy and start a new block.
    #[inline]
    fn take(&mut self) -> f64 {
        std::mem::take(&mut self.acc)
    }
}

/// BS.1770 channel weights for ffmpeg's default layout of `channels` channels:
/// LFE is ignored, surround channels count +1.5 dB.
pub fn default_channel_weights(channels: usize) -> Vec<f64> {
    let names = default_layout(channels);
    (0..channels)
        .map(|i| match names.get(i).copied() {
            Some("LFE") | Some("LFE2") => 0.0,
            Some("BL") | Some("BR") | Some("SL") | Some("SR") | Some("BC") => 1.41,
            _ => 1.0,
        })
        .collect()
}

#[inline]
fn loudness(energy: f64) -> f64 {
    -0.691 + 10.0 * energy.log10()
}
#[inline]
fn energy_of(lufs: f64) -> f64 {
    10f64.powf((lufs + 0.691) / 10.0)
}

// ---------------------------------------------------------------------------------------
// gating histogram
// ---------------------------------------------------------------------------------------

const HIST_MIN: f64 = -70.0;
const HIST_BINS: usize = 7501; // 0.01 LU steps up to +5 LUFS

/// Loudness blocks binned in 0.01 LU steps above the absolute gate (-70 LUFS), keeping
/// the exact energy sum per bin: bounded memory, exact means.
#[derive(Clone, Debug)]
struct GateHist {
    count: Vec<u32>,
    energy: Vec<f64>,
    total: u64,
}

impl GateHist {
    fn new() -> GateHist {
        GateHist { count: vec![0; HIST_BINS], energy: vec![0.0; HIST_BINS], total: 0 }
    }
    fn add(&mut self, energy: f64) {
        let l = loudness(energy);
        if !(l >= HIST_MIN) {
            return;
        }
        let i = (((l - HIST_MIN) * 100.0).round() as usize).min(HIST_BINS - 1);
        self.count[i] = self.count[i].saturating_add(1);
        self.energy[i] += energy;
        self.total += 1;
    }
    #[inline]
    fn bin_lufs(i: usize) -> f64 {
        HIST_MIN + i as f64 * 0.01
    }
    /// Mean energy and count of the bins at or above `from`.
    fn mean_from(&self, from: usize) -> (f64, u64) {
        let mut e = 0.0;
        let mut n = 0u64;
        for i in from..HIST_BINS {
            if self.count[i] != 0 {
                e += self.energy[i];
                n += self.count[i] as u64;
            }
        }
        (if n > 0 { e / n as f64 } else { 0.0 }, n)
    }
    fn bin_for(l: f64) -> usize {
        if l <= HIST_MIN {
            0
        } else {
            (((l - HIST_MIN) * 100.0).ceil() as usize).min(HIST_BINS - 1)
        }
    }
    /// Relative threshold `rel` LU below the absolute-gated mean. `None` when empty.
    fn threshold(&self, rel: f64) -> Option<f64> {
        let (e, n) = self.mean_from(0);
        if n == 0 {
            return None;
        }
        Some(loudness(e) - rel)
    }
    /// Gated loudness with a relative gate `rel` LU below the absolute-gated mean.
    fn gated(&self, rel: f64) -> Option<f64> {
        let thr = self.threshold(rel)?;
        let (e, n) = self.mean_from(Self::bin_for(thr));
        if n == 0 {
            return None;
        }
        Some(loudness(e))
    }
    /// Loudness range per EBU Tech 3342: `(lra, low, high)`.
    fn range(&self) -> Option<(f64, f64, f64)> {
        let thr = self.threshold(20.0)?;
        let from = Self::bin_for(thr);
        let n: u64 = self.count[from..].iter().map(|c| *c as u64).sum();
        if n == 0 {
            return None;
        }
        let rank = |p: f64| -> u64 { ((n - 1) as f64 * p).round() as u64 };
        let (lo_rank, hi_rank) = (rank(0.10), rank(0.95));
        let (mut lo, mut hi) = (None, None);
        let mut cum = 0u64;
        for i in from..HIST_BINS {
            let c = self.count[i] as u64;
            if c == 0 {
                continue;
            }
            cum += c;
            if lo.is_none() && cum > lo_rank {
                lo = Some(Self::bin_lufs(i));
            }
            if hi.is_none() && cum > hi_rank {
                hi = Some(Self::bin_lufs(i));
                break;
            }
        }
        let (lo, hi) = (lo?, hi?);
        Some((hi - lo, lo, hi))
    }
}

// ---------------------------------------------------------------------------------------
// true peak
// ---------------------------------------------------------------------------------------

const TP_TAPS: usize = 12; // per phase
const TP_DELAY: usize = TP_TAPS / 2; // samples between an input and "its" interpolated values

/// 4x oversampling inter-sample peak estimator (48 tap Kaiser windowed sinc, 12 taps
/// per phase).
#[derive(Clone, Debug)]
pub struct TruePeak {
    /// The three fractional phases (0.25, 0.5, 0.75), each `TP_TAPS` coefficients,
    /// stored in convolution order over the history window.
    phases: [[f32; TP_TAPS]; 3],
    hist: Vec<Vec<f32>>,
    scratch: Vec<f32>,
    peak: Vec<f32>,
    /// Peak since the last [`TruePeak::take_frame_peak`].
    frame_peak: Vec<f32>,
    /// Per channel, the last [`TP_LAG`] peak values not yet counted in `frame_peak` /
    /// `lagged_peak` (ffmpeg's `ebur128` sees its oversampled signal that much later).
    lag: Vec<[f32; TP_LAG]>,
    lag_pos: Vec<usize>,
    lagged_peak: Vec<f32>,
}

/// ffmpeg's `ebur128` measures true peaks on the output of a resampler that lags the
/// input by 15.75 samples (observed on a tone that stops: its last quarter samples
/// count for the next 100 ms frame); with our [`TP_DELAY`] that leaves this many
/// input samples to hold back.
const TP_LAG: usize = 16 - TP_DELAY;

impl TruePeak {
    pub fn new(channels: usize) -> TruePeak {
        let mut phases = [[0f32; TP_TAPS]; 3];
        let beta = 8.0;
        for (p, ph) in phases.iter_mut().enumerate() {
            let frac = (p + 1) as f64 / 4.0;
            let mut sum = 0.0;
            let mut tmp = [0f64; TP_TAPS];
            for (k, t) in tmp.iter_mut().enumerate() {
                // window index k holds x[n - (TP_TAPS-1) + k]; the interpolated point lies
                // `frac` after x[n - TP_DELAY].
                let d = k as f64 - (TP_TAPS - 1 - TP_DELAY) as f64 - frac;
                let w = crate::fft::kaiser(d / (TP_TAPS as f64 / 2.0 + 0.5), beta);
                *t = crate::fft::sinc(d) * w;
                sum += *t;
            }
            for (k, t) in tmp.iter().enumerate() {
                ph[k] = (*t / sum) as f32;
            }
        }
        TruePeak {
            phases,
            hist: vec![vec![0.0; TP_TAPS - 1]; channels],
            scratch: Vec::new(),
            peak: vec![0.0; channels],
            frame_peak: vec![0.0; channels],
            lag: vec![[0.0; TP_LAG]; channels],
            lag_pos: vec![0; channels],
            lagged_peak: vec![0.0; channels],
        }
    }
    /// The true peak of channel `c` as ffmpeg's `ebur128` has seen it so far (linear).
    pub fn lagged_peak(&self, c: usize) -> f64 {
        self.lagged_peak[c] as f64
    }
    /// The true peak of channel `c` since the previous call (linear).
    pub fn take_frame_peak(&mut self, c: usize) -> f64 {
        std::mem::take(&mut self.frame_peak[c]) as f64
    }

    /// Feed samples of channel `c`. When `env` is given, `env[i]` is raised to the
    /// largest magnitude of input sample `i - TP_DELAY` (stream position) and of the
    /// three interpolated points that follow it.
    pub fn process(&mut self, c: usize, x: &[f32], mut env: Option<&mut [f32]>) {
        if x.is_empty() {
            return;
        }
        let buf = &mut self.scratch;
        buf.clear();
        buf.extend_from_slice(&self.hist[c]);
        buf.extend_from_slice(x);
        let ph = &self.phases;
        let mut peak = self.peak[c];
        let mut fpeak = self.frame_peak[c];
        let mut lpeak = self.lagged_peak[c];
        let lag = &mut self.lag[c];
        let mut lpos = self.lag_pos[c];
        for i in 0..x.len() {
            let w: &[f32; TP_TAPS] = buf[i..i + TP_TAPS].try_into().expect("window");
            let mut between = 0f32;
            for p in ph {
                let mut acc = 0f32;
                for k in 0..TP_TAPS {
                    acc += w[k] * p[k];
                }
                between = between.max(acc.abs());
            }
            let m = between.max(w[TP_TAPS - 1 - TP_DELAY].abs());
            peak = peak.max(m);
            // the three points after x[n - TP_DELAY] and the sample that follows them
            let late = std::mem::replace(&mut lag[lpos], between.max(w[TP_TAPS - TP_DELAY].abs()));
            lpos = if lpos + 1 == TP_LAG { 0 } else { lpos + 1 };
            fpeak = fpeak.max(late);
            lpeak = lpeak.max(late);
            if let Some(e) = env.as_deref_mut() {
                e[i] = e[i].max(m);
            }
        }
        self.peak[c] = peak;
        self.frame_peak[c] = fpeak;
        self.lagged_peak[c] = lpeak;
        self.lag_pos[c] = lpos;
        let n = buf.len();
        let keep = TP_TAPS - 1;
        self.hist[c].copy_from_slice(&buf[n - keep..]);
    }

    /// Largest true peak seen on channel `c` (linear).
    pub fn peak(&self, c: usize) -> f64 {
        self.peak[c] as f64
    }
    /// Largest true peak over all channels (linear).
    pub fn max_peak(&self) -> f64 {
        self.peak.iter().fold(0f32, |m, v| m.max(*v)) as f64
    }
}

// ---------------------------------------------------------------------------------------
// meter
// ---------------------------------------------------------------------------------------

/// Streaming EBU R128 loudness meter.
///
/// * K-weighting designed for the actual sample rate,
/// * momentary (400 ms) and short-term (3 s) loudness updated every 100 ms,
/// * gated integrated loudness (absolute gate -70 LUFS, relative gate -10 LU),
/// * loudness range (EBU Tech 3342, relative gate -20 LU, 10th..95th percentile),
/// * sample peak and (optionally) 4x oversampled true peak.
///
/// ```
/// use fffmpeg_afilters::loudness::R128Meter;
/// let mut m = R128Meter::new(48000, 2);
/// let amp = 10f64.powf(-23.0 / 20.0);
/// let ch: Vec<f32> = (0..48000 * 5)
///     .map(|i| (amp * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 48000.0).sin()) as f32)
///     .collect();
/// m.process(&[ch.clone(), ch]);
/// assert!((m.integrated() + 23.0).abs() < 0.1);
/// ```
#[derive(Clone, Debug)]
pub struct R128Meter {
    rate: u32,
    coefs: [[f64; 5]; 2],
    weights: Vec<f64>,
    state: Vec<KState>,
    /// Absolute sample position.
    pos: u64,
    /// Index of the 100 ms sub-block being filled and its end position.
    sub_index: u64,
    sub_end: u64,
    sub_start: u64,
    sub_acc: f64,
    /// The last 30 completed sub-blocks: `(energy sum, samples)`.
    ring: [(f64, u32); 30],
    integ: GateHist,
    short: GateHist,
    sample_peak: Vec<f32>,
    tp: Option<TruePeak>,
}

impl R128Meter {
    pub fn new(rate: u32, channels: usize) -> R128Meter {
        let rate = rate.max(1);
        let mut m = R128Meter {
            rate,
            coefs: k_weighting(rate as f64),
            weights: default_channel_weights(channels),
            state: vec![KState::default(); channels],
            pos: 0,
            sub_index: 0,
            sub_end: 0,
            sub_start: 0,
            sub_acc: 0.0,
            ring: [(0.0, 0); 30],
            integ: GateHist::new(),
            short: GateHist::new(),
            sample_peak: vec![0.0; channels],
            tp: None,
        };
        m.sub_end = m.boundary(1);
        m
    }

    /// Enable / disable 4x oversampled true-peak measurement (off by default).
    pub fn with_true_peak(mut self, on: bool) -> R128Meter {
        self.tp = if on { Some(TruePeak::new(self.state.len())) } else { None };
        self
    }

    /// Override the per-channel weights (default: [`default_channel_weights`]).
    pub fn set_channel_weights(&mut self, w: &[f64]) {
        for (d, s) in self.weights.iter_mut().zip(w) {
            *d = *s;
        }
    }

    /// Treat a mono stream as dual mono: the loudness is raised by `-pan_law_db`
    /// (+3.01 LU for the default pan law of -3.01 dB).
    pub fn set_dual_mono(&mut self, pan_law_db: f64) {
        if self.weights.len() == 1 {
            self.weights[0] = 10f64.powf(-pan_law_db / 10.0);
        }
    }

    pub fn channels(&self) -> usize {
        self.state.len()
    }
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    #[inline]
    fn boundary(&self, k: u64) -> u64 {
        ((k as u128 * self.rate as u128) / 10) as u64
    }

    /// Samples still missing until the current 100 ms block is complete.
    pub fn samples_until_block_end(&self) -> usize {
        (self.sub_end - self.pos) as usize
    }
    /// Number of completed 100 ms blocks.
    pub fn blocks(&self) -> u64 {
        self.sub_index
    }
    /// Total samples (per channel) consumed.
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// Feed a block (all channels the same length).
    pub fn process<T: AsRef<[f32]>>(&mut self, ch: &[T]) {
        let n = ch.first().map_or(0, |c| c.as_ref().len());
        self.process_range(ch, 0, n);
    }

    /// Feed samples `[start, end)` of a block.
    pub fn process_range<T: AsRef<[f32]>>(&mut self, ch: &[T], start: usize, end: usize) {
        let nch = self.state.len().min(ch.len());
        let mut pos = start;
        if let Some(tp) = &mut self.tp {
            for c in 0..nch {
                tp.process(c, &ch[c].as_ref()[start..end], None);
            }
        }
        for c in 0..nch {
            let mut m = self.sample_peak[c];
            for v in &ch[c].as_ref()[start..end] {
                m = m.max(v.abs());
            }
            self.sample_peak[c] = m;
        }
        while pos < end {
            let k = ((self.sub_end - self.pos) as usize).min(end - pos);
            for c in 0..nch {
                self.state[c].energy(&self.coefs, &ch[c].as_ref()[pos..pos + k]);
            }
            pos += k;
            self.pos += k as u64;
            if self.pos == self.sub_end {
                self.finish_block();
            }
        }
    }

    fn finish_block(&mut self) {
        let len = (self.sub_end - self.sub_start) as u32;
        self.sub_acc = 0.0;
        for (st, w) in self.state.iter_mut().zip(&self.weights) {
            self.sub_acc += w * st.take();
        }
        self.ring[(self.sub_index % 30) as usize] = (self.sub_acc, len);
        self.sub_index += 1;
        self.sub_acc = 0.0;
        self.sub_start = self.sub_end;
        self.sub_end = self.boundary(self.sub_index + 1).max(self.sub_start + 1);
        if self.sub_index >= 4 {
            let e = self.window_energy(4);
            self.integ.add(e);
        }
        if self.sub_index >= 30 {
            let e = self.window_energy(30);
            self.short.add(e);
        }
    }

    /// Mean-square energy of the last `n` completed sub-blocks.
    fn window_energy(&self, n: u64) -> f64 {
        let mut e = 0.0;
        let mut l = 0u64;
        for i in 0..n.min(self.sub_index) {
            let (s, k) = self.ring[((self.sub_index - 1 - i) % 30) as usize];
            e += s;
            l += k as u64;
        }
        if l == 0 {
            0.0
        } else {
            e / l as f64
        }
    }

    /// Mean-square energy of the last `n` 100 ms blocks, once that many are complete.
    pub fn window_mean(&self, n: u64) -> Option<f64> {
        (self.sub_index >= n && n <= 30).then(|| self.window_energy(n))
    }
    /// True peak per channel since the previous call (linear); empty when true-peak
    /// measurement is off.
    pub fn take_frame_true_peaks(&mut self) -> Vec<f64> {
        let n = self.state.len();
        match &mut self.tp {
            Some(tp) => (0..n).map(|c| tp.take_frame_peak(c)).collect(),
            None => Vec::new(),
        }
    }

    /// Mean-square K-weighted energy of the most recent completed 100 ms block.
    pub fn last_block_energy(&self) -> f64 {
        self.window_energy(1)
    }

    /// Momentary loudness (last 400 ms) in LUFS; `-120.7` until 400 ms were seen.
    pub fn momentary(&self) -> f64 {
        if self.sub_index < 4 {
            return loudness(1e-12);
        }
        loudness(self.window_energy(4).max(1e-12))
    }
    /// Short-term loudness (last 3 s) in LUFS; `-120.7` until 3 s were seen.
    pub fn short_term(&self) -> f64 {
        if self.sub_index < 30 {
            return loudness(1e-12);
        }
        loudness(self.window_energy(30).max(1e-12))
    }
    /// Short-term loudness over whatever is available of the last 3 s (useful for short
    /// signals); `-inf` for no input.
    pub fn short_term_partial(&self) -> f64 {
        loudness(self.window_energy(30))
    }
    /// Gated integrated loudness in LUFS (`-70.0` when nothing passed the gate).
    pub fn integrated(&self) -> f64 {
        self.integ.gated(10.0).unwrap_or(-70.0)
    }
    /// The relative gate used for the integrated loudness (`-70.0` when undefined).
    pub fn relative_threshold(&self) -> f64 {
        self.integ.threshold(10.0).unwrap_or(-70.0)
    }
    /// Loudness range: `(LRA in LU, low LUFS, high LUFS)`; zeros when undefined.
    pub fn loudness_range(&self) -> (f64, f64, f64) {
        self.short.range().unwrap_or((0.0, 0.0, 0.0))
    }
    /// The relative gate of the loudness range measurement (`-70.0` when undefined).
    pub fn range_threshold(&self) -> f64 {
        self.short.threshold(20.0).unwrap_or(-70.0)
    }
    /// Largest absolute sample value per channel (linear).
    pub fn sample_peaks(&self) -> Vec<f64> {
        self.sample_peak.iter().map(|v| *v as f64).collect()
    }
    /// Largest absolute sample value over all channels (linear).
    pub fn sample_peak(&self) -> f64 {
        self.sample_peak.iter().fold(0f32, |m, v| m.max(*v)) as f64
    }
    /// True peak per channel (linear). Falls back to the sample peak when true-peak
    /// measurement is disabled.
    pub fn true_peaks(&self) -> Vec<f64> {
        match &self.tp {
            Some(tp) => (0..self.state.len()).map(|c| tp.peak(c)).collect(),
            None => self.sample_peaks(),
        }
    }
    /// The true peaks as ffmpeg's `ebur128` reports them (see [`TruePeak::lagged_peak`]).
    pub fn lagged_true_peaks(&self) -> Vec<f64> {
        match &self.tp {
            Some(tp) => (0..self.state.len()).map(|c| tp.lagged_peak(c)).collect(),
            None => self.sample_peaks(),
        }
    }
    /// True peak over all channels (linear).
    pub fn true_peak(&self) -> f64 {
        self.true_peaks().into_iter().fold(0.0, f64::max)
    }
}

fn to_db(v: f64) -> f64 {
    20.0 * v.log10()
}

// ---------------------------------------------------------------------------------------
// ebur128 filter
// ---------------------------------------------------------------------------------------

/// The values `ebur128` reports at the end of the stream.
#[derive(Clone, Debug, PartialEq)]
pub struct Ebur128Summary {
    pub integrated: f64,
    pub threshold: f64,
    pub lra: f64,
    pub lra_threshold: f64,
    pub lra_low: f64,
    pub lra_high: f64,
    /// dBFS, when sample peak measurement was requested.
    pub sample_peak: Option<f64>,
    /// dBFS, when true peak measurement was requested.
    pub true_peak: Option<f64>,
}

impl Ebur128Summary {
    pub fn from_meter(m: &R128Meter, sample: bool, truep: bool) -> Ebur128Summary {
        let (lra, lo, hi) = m.loudness_range();
        Ebur128Summary {
            integrated: m.integrated(),
            threshold: m.relative_threshold(),
            lra,
            lra_threshold: m.range_threshold(),
            lra_low: lo,
            lra_high: hi,
            sample_peak: sample.then(|| to_db(m.sample_peak())),
            true_peak: truep.then(|| to_db(m.true_peak())),
        }
    }

    /// The ffmpeg-style summary text.
    pub fn text(&self) -> String {
        let mut s = format!(
            "Summary:\n\n  Integrated loudness:\n    I:         {} LUFS\n    Threshold: {} LUFS\n\n  Loudness range:\n    LRA:       {} LU\n    Threshold: {} LUFS\n    LRA low:   {} LUFS\n    LRA high:  {} LUFS",
            cf(self.integrated, 5, 1),
            cf(self.threshold, 5, 1),
            cf(self.lra, 5, 1),
            cf(self.lra_threshold, 5, 1),
            cf(self.lra_low, 5, 1),
            cf(self.lra_high, 5, 1)
        );
        if let Some(p) = self.sample_peak {
            s.push_str(&format!("\n\n  Sample peak:\n    Peak:      {} dBFS", cf(p, 5, 1)));
        }
        if let Some(p) = self.true_peak {
            s.push_str(&format!("\n\n  True peak:\n    Peak:      {} dBFS", cf(p, 5, 1)));
        }
        s
    }
}

/// `printf("%W.Pf")`: like Rust's formatting but `nan` / `inf` in C's spelling.
pub(crate) fn cf(v: f64, width: usize, prec: usize) -> String {
    if v.is_nan() {
        format!("{:>width$}", "nan")
    } else if v.is_infinite() {
        format!("{:>width$}", if v > 0.0 { "inf" } else { "-inf" })
    } else {
        format!("{v:width$.prec$}")
    }
}

/// The gating histogram of ffmpeg's `ebur128`: loudness values above the absolute
/// gate in 0.01 LU bins (rounded down), where every entry of a bin counts with the
/// energy of the bin's own loudness. That quantisation, and the way the percentiles
/// of the loudness range are located (the low one sits on the relative gate itself
/// while fewer than five values were measured), are visible in its output, so they
/// are reproduced here instead of using the exact sums of [`R128Meter`].
#[derive(Clone, Debug)]
struct FfHist {
    count: Vec<u32>,
}

const FF_BINS: usize = 8001; // -70 .. +10 LUFS

impl FfHist {
    fn new() -> FfHist {
        FfHist { count: vec![0; FF_BINS] }
    }
    fn add(&mut self, lufs: f64) {
        if lufs >= HIST_MIN {
            let i = (((lufs - HIST_MIN) * 100.0) as usize).min(FF_BINS - 1);
            self.count[i] = self.count[i].saturating_add(1);
        }
    }
    fn bin(i: usize) -> f64 {
        HIST_MIN + i as f64 / 100.0
    }
    /// The relative gate `rel` LU below the mean, and its first bin: the first one that
    /// lies above the gate, or with `inclusive` the one the gate falls into (what the
    /// loudness range uses). `None` when empty.
    fn gate(&self, rel: f64, inclusive: bool) -> Option<(f64, usize)> {
        let (mut e, mut n) = (0.0, 0u64);
        for (i, c) in self.count.iter().enumerate() {
            if *c != 0 {
                e += *c as f64 * energy_of(Self::bin(i));
                n += *c as u64;
            }
        }
        if n == 0 {
            return None;
        }
        let thr = loudness(e / n as f64) - rel;
        let at = (thr - HIST_MIN) * 100.0;
        let first = ((if inclusive { at.floor() } else { at.ceil() }).max(0.0) as usize).min(FF_BINS);
        Some((thr, first))
    }
    /// `(gated loudness, relative threshold)`.
    fn integrated(&self) -> Option<(f64, f64)> {
        let (thr, first) = self.gate(10.0, false)?;
        let (mut e, mut n) = (0.0, 0u64);
        for i in first..FF_BINS {
            let c = self.count[i];
            if c != 0 {
                e += c as f64 * energy_of(Self::bin(i));
                n += c as u64;
            }
        }
        (n > 0).then(|| (loudness(e / n as f64), thr))
    }
    /// `(low, high, relative threshold)` of the loudness range.
    fn range(&self) -> Option<(f64, f64, f64)> {
        let (thr, first) = self.gate(20.0, true)?;
        let n: u64 = self.count[first.min(FF_BINS)..].iter().map(|c| *c as u64).sum();
        if n == 0 {
            return None;
        }
        let (lo_at, hi_at) = ((n as f64 * 0.10 + 0.5) as u64, (n as f64 * 0.95 + 0.5) as u64);
        let (mut lo, mut hi) = (None, None);
        let mut cum = 0u64;
        for i in first..FF_BINS {
            cum += self.count[i] as u64;
            if lo.is_none() && cum >= lo_at {
                lo = Some(Self::bin(i));
            }
            if cum >= hi_at {
                hi = Some(Self::bin(i));
                break;
            }
        }
        Some((lo?, hi?, thr))
    }
}

struct Ebur128 {
    meter: Option<R128Meter>,
    hist_i: FfHist,
    hist_s: FfHist,
    /// Log level of the per-frame lines (`None` = not printed).
    framelog: u8,
    metadata: bool,
    peak_sample: bool,
    peak_true: bool,
    dualmono: bool,
    panlaw: f64,
    target: i64,
    relative: bool,
    rate: u32,
    /// Input not yet sent on: ffmpeg's ebur128 emits frames of exactly 100 ms.
    pending: Vec<Vec<f64>>,
    out_pos: i64,
    first_pts: Option<i64>,
    mask: u64,
    // the values of the last complete 100 ms frame
    integrated: f64,
    i_threshold: f64,
    lra: (f64, f64, f64),
    lra_threshold: f64,
    done: bool,
}

/// Format a time in seconds the way ffmpeg's log lines do: 6 decimals (more for
/// values below 1 so that 6 significant digits survive), trailing zeros removed.
pub(crate) fn fmt_ts(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let log = if v == 0.0 { f64::NEG_INFINITY } else { v.abs().log10().floor() };
    let precision = if log.is_finite() && log < 0.0 { (-log) as usize + 5 } else { 6 };
    let s = format!("{v:.precision$}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

impl Ebur128 {
    /// A 100 ms block is complete: update the gating, log and return the frame's
    /// metadata.
    fn block_done(&mut self, m: &mut R128Meter) -> Vec<(String, String)> {
        // ffmpeg floors the window's power sum at 1e-12 before any dual-mono gain
        let w = if self.dualmono && m.channels() == 1 { 10f64.powf(-self.panlaw / 10.0) } else { 1.0 };
        let floor = |e: f64, blocks: f64| loudness(e.max(w * 1e-12 / (blocks * m.sample_rate() as f64 / 10.0)));
        let mom = match m.window_mean(4) {
            Some(e) => {
                let l = floor(e, 4.0);
                self.hist_i.add(l);
                l
            }
            None => loudness(1e-12 * w),
        };
        let short = match m.window_mean(30) {
            Some(e) => {
                let l = floor(e, 30.0);
                self.hist_s.add(l);
                l
            }
            None => loudness(1e-12 * w),
        };
        if let Some((i, thr)) = self.hist_i.integrated() {
            self.integrated = i;
            self.i_threshold = thr;
        }
        if let Some((lo, hi, thr)) = self.hist_s.range() {
            self.lra = (hi - lo, lo, hi);
            self.lra_threshold = thr;
        }
        let frame_tp = m.take_frame_true_peaks();
        let mut meta = Vec::new();
        if self.metadata {
            let f3 = |v: f64| cf(v, 0, 3);
            meta.push(("lavfi.r128.M".to_string(), f3(mom)));
            meta.push(("lavfi.r128.S".to_string(), f3(short)));
            meta.push(("lavfi.r128.I".to_string(), f3(self.integrated)));
            meta.push(("lavfi.r128.LRA".to_string(), f3(self.lra.0)));
            meta.push(("lavfi.r128.LRA.low".to_string(), f3(self.lra.1)));
            meta.push(("lavfi.r128.LRA.high".to_string(), f3(self.lra.2)));
            if self.peak_sample {
                for (c, p) in m.sample_peaks().iter().enumerate() {
                    meta.push((format!("lavfi.r128.sample_peaks_ch{c}"), f3(*p)));
                }
                meta.push(("lavfi.r128.sample_peak".to_string(), f3(m.sample_peak())));
            }
            if self.peak_true {
                for (c, p) in m.lagged_true_peaks().iter().enumerate() {
                    meta.push((format!("lavfi.r128.true_peaks_ch{c}"), f3(*p)));
                }
                meta.push((
                    "lavfi.r128.true_peak".to_string(),
                    f3(m.lagged_true_peaks().into_iter().fold(0.0, f64::max)),
                ));
            }
        }
        if fffmpeg_core::flog::enabled(self.framelog) {
            // pts times the time base, as ffmpeg computes it (not a division)
            let t = (m.position() as f64 - 1.0) * (1.0 / m.sample_rate() as f64);
            let rel = if self.relative { self.target as f64 } else { 0.0 };
            let mut line = format!(
                "t: {:<10} TARGET:{} LUFS    M:{} S:{}     I:{} {}       LRA:{} LU",
                fmt_ts(t),
                self.target,
                cf(mom - rel, 6, 1),
                cf(short - rel, 6, 1),
                cf(self.integrated - rel, 6, 1),
                if self.relative { "LU" } else { "LUFS" },
                cf(self.lra.0, 6, 1)
            );
            let peaks = |line: &mut String, tag: &str, v: &[f64]| {
                line.push_str(&format!("  {tag}:"));
                for p in v {
                    line.push_str(&format!(" {}", cf(to_db(*p), 5, 1)));
                }
                line.push_str(" dBFS");
            };
            if self.peak_sample {
                peaks(&mut line, "SPK", &m.sample_peaks());
            }
            if self.peak_true {
                peaks(&mut line, "FTPK", &frame_tp);
                peaks(&mut line, "TPK", &m.lagged_true_peaks());
            }
            fffmpeg_core::flog::log(self.framelog, "ebur128", &line);
        }
        meta
    }

    fn emit(&mut self, n: usize, meta: Vec<(String, String)>, out: &mut FilterOutput) {
        let data: Vec<Vec<f64>> = self.pending.iter_mut().map(|c| c.drain(..n.min(c.len())).collect()).collect();
        let mut a = AudioFrame::new(AudioData::F64(data), self.rate);
        a.pts = Some(self.first_pts.unwrap_or(0) + self.out_pos);
        a.channel_mask = self.mask;
        for (k, v) in meta {
            fffmpeg_core::frame::meta_set(&mut a.metadata, &k, v);
        }
        self.out_pos += n as i64;
        out.push((0, Frame::Audio(a)));
    }

    fn summary(&self, m: &R128Meter) -> Ebur128Summary {
        Ebur128Summary {
            integrated: self.integrated,
            threshold: self.i_threshold,
            lra: self.lra.0,
            lra_threshold: self.lra_threshold,
            lra_low: self.lra.1,
            lra_high: self.lra.2,
            sample_peak: self.peak_sample.then(|| to_db(m.sample_peak())),
            true_peak: self.peak_true.then(|| to_db(m.lagged_true_peaks().into_iter().fold(0.0, f64::max))),
        }
    }
}

impl Filter for Ebur128 {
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
        let i = audio_inputs(inputs, 1, "ebur128")?;
        let mut m = R128Meter::new(i.sample_rate, i.channels as usize).with_true_peak(self.peak_true);
        if self.dualmono {
            m.set_dual_mono(self.panlaw);
        }
        self.rate = i.sample_rate;
        self.pending = vec![Vec::new(); i.channels as usize];
        self.meter = Some(m);
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = frame.into_audio()?;
        if self.first_pts.is_none() {
            self.first_pts = Some(crate::util::pts_in_samples(&a).unwrap_or(0));
        }
        self.mask = a.channel_mask;
        // ffmpeg measures (and passes on) double precision samples
        let wide = a.data.to_f64();
        for (dst, src) in self.pending.iter_mut().zip(&wide) {
            dst.extend_from_slice(src);
        }
        let p = match a.data {
            AudioData::F32(v) => v,
            other => other.to_f32(),
        };
        if let Some(mut m) = self.meter.take() {
            let n = p.first().map_or(0, |c| c.len());
            let mut pos = 0;
            while pos < n {
                let k = m.samples_until_block_end().min(n - pos);
                let before = m.blocks();
                m.process_range(&p, pos, pos + k);
                pos += k;
                if m.blocks() != before {
                    let meta = self.block_done(&mut m);
                    let len = (m.position() as i64 - self.out_pos).max(0) as usize;
                    self.emit(len, meta, out);
                }
            }
            self.meter = Some(m);
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let rest = self.pending.first().map_or(0, |c| c.len());
        if rest > 0 {
            self.emit(rest, Vec::new(), out);
        }
        if let Some(m) = &self.meter {
            // one log call in ffmpeg: only the first line carries the prefix
            if fffmpeg_core::flog::enabled(fffmpeg_core::flog::INFO) {
                let text = self.summary(m).text();
                let (head, rest) = text.split_once('\n').unwrap_or((&text, ""));
                fffmpeg_core::flog::info("ebur128", head);
                eprintln!("{rest}");
            }
        }
        Ok(())
    }
}

fn make_ebur128(o: &fffmpeg_core::Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    if o.flag(&["video"], false) {
        return Err(Error::unsupported("ebur128: video output is not supported"));
    }
    let peak = o.string(&["peak"], "none").to_ascii_lowercase();
    let mut peak_sample = false;
    let mut peak_true = false;
    for p in peak.split(['+', '|']) {
        match p.trim() {
            "" | "none" | "0" => {}
            "sample" | "1" => peak_sample = true,
            "true" | "2" => peak_true = true,
            "3" => {
                peak_sample = true;
                peak_true = true;
            }
            other => return Err(Error::arg(format!("ebur128: unknown peak mode '{other}'"))),
        }
    }
    use fffmpeg_core::flog;
    let framelog = match o.raw(&["framelog"]).map(|s| s.trim().to_ascii_lowercase()) {
        None => flog::INFO,
        Some(s) => match s.as_str() {
            "quiet" | "-8" => flog::QUIET,
            "info" | "32" | "-1" => flog::INFO,
            "verbose" | "40" => flog::VERBOSE,
            other => return Err(Error::arg(format!("ebur128: unknown framelog level '{other}'"))),
        },
    };
    let metadata = o.flag(&["metadata"], false);
    let scale = o.string(&["scale"], "absolute");
    Ok(Box::new(Ebur128 {
        meter: None,
        hist_i: FfHist::new(),
        hist_s: FfHist::new(),
        // with metadata the per-frame lines are not printed unless asked for
        framelog: if metadata && !o.has(&["framelog"]) { flog::VERBOSE } else { framelog },
        metadata,
        peak_sample,
        peak_true,
        dualmono: o.flag(&["dualmono"], false),
        panlaw: o.num_in(&["panlaw"], -3.01029995663978, -10.0, 0.0)?,
        target: o.int_in(&["target"], -23, -23, 0)?,
        relative: matches!(scale.as_str(), "relative" | "LU" | "1"),
        rate: 0,
        pending: Vec::new(),
        out_pos: 0,
        first_pts: None,
        mask: 0,
        integrated: HIST_MIN,
        i_threshold: 0.0,
        lra: (0.0, 0.0, 0.0),
        lra_threshold: 0.0,
        done: false,
    }))
}

/// Convert a loudness in LUFS to the mean-square K-weighted energy it corresponds to.
pub fn lufs_to_energy(lufs: f64) -> f64 {
    energy_of(lufs)
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "ebur128",
        "EBU R128 loudness scanner (audio pass-through, report on stderr)",
        "A->A",
        &[],
        make_ebur128,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn meter_of(rate: u32, ch: &[Vec<f32>]) -> R128Meter {
        let mut m = R128Meter::new(rate, ch.len()).with_true_peak(true);
        m.process(ch);
        m
    }

    #[test]
    fn k_weighting_matches_bs1770_at_48k() {
        let c = k_weighting(48000.0);
        let s1 = [1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585];
        let s2 = [1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621];
        for i in 0..5 {
            assert!((c[0][i] - s1[i]).abs() < 1e-9, "shelf {i}: {}", c[0][i]);
            assert!((c[1][i] - s2[i]).abs() < 1e-9, "rlb {i}: {}", c[1][i]);
        }
    }

    #[test]
    fn sine_minus23_reads_minus23() {
        // EBU Tech 3341 case 1 (and 2 at -33): stereo 1 kHz sine, 20 s.
        for rate in [48000u32, 44100, 96000, 22050, 8000] {
            for level in [-23.0f64, -33.0] {
                let s = sine(1000.0, rate, rate as usize * 20, 10f64.powf(level / 20.0));
                let m = meter_of(rate, &[s.clone(), s]);
                assert!((m.integrated() - level).abs() < 0.1, "rate {rate}: I = {} (want {level})", m.integrated());
                assert!((m.momentary() - level).abs() < 0.1);
                assert!((m.short_term() - level).abs() < 0.1);
                assert!((m.relative_threshold() - (level - 10.0)).abs() < 0.1);
                assert!(m.loudness_range().0.abs() < 0.05);
                assert!((to_db(m.true_peak()) - level).abs() < 0.2, "tp {}", to_db(m.true_peak()));
            }
        }
    }

    #[test]
    fn gating_tech3341_case3() {
        // -36 (10 s), -23 (60 s), -36 (10 s)  ->  -23.0 +- 0.1 LUFS
        let rate = 48000u32;
        let seg = |db: f64, secs: usize| sine(1000.0, rate, rate as usize * secs, 10f64.powf(db / 20.0));
        let mut s = seg(-36.0, 10);
        s.extend(seg(-23.0, 60));
        s.extend(seg(-36.0, 10));
        let m = meter_of(rate, &[s.clone(), s]);
        assert!((m.integrated() + 23.0).abs() < 0.1, "I = {}", m.integrated());
        // case 4: -72, -36, -23, -36, -72
        let mut s = seg(-72.0, 10);
        s.extend(seg(-36.0, 10));
        s.extend(seg(-23.0, 60));
        s.extend(seg(-36.0, 10));
        s.extend(seg(-72.0, 10));
        let m = meter_of(rate, &[s.clone(), s]);
        assert!((m.integrated() + 23.0).abs() < 0.1, "I = {}", m.integrated());
    }

    #[test]
    fn range_tech3342() {
        // -20 LUFS for 20 s then -30 LUFS for 20 s -> LRA 10 +- 1 LU
        let rate = 48000u32;
        let seg = |db: f64, secs: usize| sine(1000.0, rate, rate as usize * secs, 10f64.powf(db / 20.0));
        let mut s = seg(-20.0, 20);
        s.extend(seg(-30.0, 20));
        let m = meter_of(rate, &[s.clone(), s]);
        let (lra, lo, hi) = m.loudness_range();
        assert!((lra - 10.0).abs() < 1.0, "LRA {lra} ({lo}..{hi})");
        // -20 / -15 -> 5 LU
        let mut s = seg(-20.0, 20);
        s.extend(seg(-15.0, 20));
        let m = meter_of(rate, &[s.clone(), s]);
        assert!((m.loudness_range().0 - 5.0).abs() < 1.0);
    }

    #[test]
    fn mono_dual_mono_and_surround_weights() {
        let rate = 48000u32;
        let s = sine(1000.0, rate, rate as usize * 6, 10f64.powf(-23.0 / 20.0));
        // one channel carries half the power of two: -3.01 LU
        let m = meter_of(rate, &[s.clone()]);
        assert!((m.integrated() + 26.01).abs() < 0.1, "{}", m.integrated());
        let mut m = R128Meter::new(rate, 1);
        m.set_dual_mono(-3.01029995663978);
        m.process(&[s.clone()]);
        assert!((m.integrated() + 23.0).abs() < 0.1);
        // 5.1: LFE ignored, surrounds +1.5 dB
        let z = vec![0f32; s.len()];
        let m = meter_of(rate, &[z.clone(), z.clone(), z.clone(), s.clone(), z.clone(), z.clone()]);
        assert_eq!(m.integrated(), -70.0);
        let m = meter_of(rate, &[z.clone(), z.clone(), z.clone(), z.clone(), s.clone(), z.clone()]);
        assert!((m.integrated() - (-26.01 + 10.0 * 1.41f64.log10())).abs() < 0.1);
    }

    #[test]
    fn meter_is_chunking_invariant() {
        let rate = 44100u32;
        let a = program(1, rate, rate as usize * 7);
        let b = program(2, rate, rate as usize * 7);
        let whole = meter_of(rate, &[a.clone(), b.clone()]);
        let mut m = R128Meter::new(rate, 2).with_true_peak(true);
        let mut rng = crate::util::Rng::new(5);
        let mut pos = 0;
        while pos < a.len() {
            let k = rng.range(0, 3000).min(a.len() - pos);
            m.process(&[&a[pos..pos + k], &b[pos..pos + k]]);
            pos += k;
        }
        assert_eq!(m.integrated().to_bits(), whole.integrated().to_bits());
        assert_eq!(m.loudness_range(), whole.loudness_range());
        assert_eq!(m.true_peak().to_bits(), whole.true_peak().to_bits());
    }

    #[test]
    fn true_peak_exceeds_sample_peak() {
        // fs/4 sine with 45 degree phase: samples hit 0.707, the true peak is 1.0
        let rate = 48000u32;
        let s: Vec<f32> =
            (0..rate as usize).map(|i| (std::f64::consts::PI * (i as f64 / 2.0 + 0.25)).sin() as f32).collect();
        let m = meter_of(rate, &[s]);
        assert!((m.sample_peak() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3);
        assert!((m.true_peak() - 1.0).abs() < 0.02, "true peak {}", m.true_peak());
    }

    #[test]
    fn ebur128_passes_audio_through() {
        let rate = 48000;
        let a = program(3, rate, 100_000);
        let r = run_chunk_invariant("ebur128", "framelog=quiet:peak=true", rate, &[a.clone(), a.clone()]);
        assert_eq!(r.planes[0], a);
        assert_eq!(r.planes[1], a);
        assert!(registry().make_filter("ebur128", "video=1").is_err());
    }

    #[test]
    fn summary_text_format() {
        let s = Ebur128Summary {
            integrated: -9.0,
            threshold: -19.0,
            lra: 0.0,
            lra_threshold: -29.0,
            lra_low: -9.0,
            lra_high: -9.0,
            sample_peak: None,
            true_peak: Some(-9.0),
        };
        let t = s.text();
        assert!(t.contains("    I:          -9.0 LUFS\n    Threshold: -19.0 LUFS"), "{t}");
        assert!(t.contains("    LRA:         0.0 LU\n"));
        assert!(t.contains("  True peak:\n    Peak:       -9.0 dBFS"));
        assert_eq!(fmt_ts(0.0999773), "0.0999773");
        assert_eq!(fmt_ts(3.699977), "3.699977");
        assert_eq!(fmt_ts(2.7000226757), "2.700023");
        assert_eq!(fmt_ts(6.0), "6");
        assert_eq!(fmt_ts(0.8), "0.8");
        assert_eq!(fmt_ts(0.0), "0");
    }

    fn parse_after(text: &str, key: &str) -> f64 {
        let i = text.rfind(key).unwrap_or_else(|| panic!("'{key}' not in:\n{text}"));
        let rest = &text[i + key.len()..];
        let tok: String = rest
            .trim_start_matches([' ', ':', '"'])
            .chars()
            .take_while(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'i' | 'n' | 'f'))
            .collect();
        tok.parse().unwrap_or_else(|_| panic!("bad number '{tok}' after '{key}'"))
    }

    fn test_program(rate: u32, secs: usize) -> Vec<Vec<f32>> {
        let n = rate as usize * secs;
        let mut a = program(11, rate, n);
        let mut b = program(12, rate, n);
        // loudness steps so that the range is not trivial
        for (i, (x, y)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
            let g = match (i / (rate as usize * 4)) % 3 {
                0 => 1.0,
                1 => 0.3,
                _ => 0.6,
            };
            *x *= g;
            *y *= g;
        }
        vec![a, b]
    }

    #[test]
    fn ebur128_matches_ffmpeg() {
        let rate = 48000;
        let input = test_program(rate, 30);
        let Some(o) = ffmpeg_filter("ebur128=peak=true+sample", &[(rate, &input)], 2, &[]) else { return };
        let m = meter_of(rate, &input);
        let s = Ebur128Summary::from_meter(&m, true, true);
        let summary = &o.stderr[o.stderr.rfind("Summary:").expect("summary")..];
        let fi = parse_after(summary, "I:");
        let flra = parse_after(summary, "LRA:");
        let flow = parse_after(summary, "LRA low:");
        let fhigh = parse_after(summary, "LRA high:");
        let ftp = parse_after(summary, "True peak:\n    Peak:");
        let fsp = parse_after(summary, "Sample peak:\n    Peak:");
        eprintln!("ebur128 ours: {s:?}\nffmpeg: I {fi} LRA {flra} low {flow} high {fhigh} TP {ftp} SP {fsp}");
        assert!((s.integrated - fi).abs() <= 0.1, "I {} vs {fi}", s.integrated);
        assert!((s.lra - flra).abs() <= 0.2, "LRA {} vs {flra}", s.lra);
        assert!((s.lra_low - flow).abs() <= 0.2);
        assert!((s.lra_high - fhigh).abs() <= 0.2);
        assert!((s.sample_peak.unwrap() - fsp).abs() <= 0.1);
        assert!((s.true_peak.unwrap() - ftp).abs() <= 0.2, "TP {} vs {ftp}", s.true_peak.unwrap());
    }
}
