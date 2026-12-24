//! EBU R128 / ITU-R BS.1770 loudness: the reusable [`R128Meter`], the `ebur128`
//! measurement filter and the `loudnorm` normaliser.
//!
//! Implemented from the public specifications (ITU-R BS.1770-4, EBU Tech 3341 / 3342).
use crate::dynamics::Limiter;
use crate::util::{
    audio_frame, audio_inputs, db_to_lin, default_layout, desc, into_f32, planes, pts_in_samples, Fifo, O,
};
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Registry, Result};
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
}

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
        }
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
        for i in 0..x.len() {
            let w: &[f32; TP_TAPS] = buf[i..i + TP_TAPS].try_into().expect("window");
            let mut m = w[TP_TAPS - 1 - TP_DELAY].abs();
            for p in ph {
                let mut acc = 0f32;
                for k in 0..TP_TAPS {
                    acc += w[k] * p[k];
                }
                m = m.max(acc.abs());
            }
            peak = peak.max(m);
            if let Some(e) = env.as_deref_mut() {
                e[i] = e[i].max(m);
            }
        }
        self.peak[c] = peak;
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
            "Summary:\n\n  Integrated loudness:\n    I:         {:5.1} LUFS\n    Threshold: {:5.1} LUFS\n\n  Loudness range:\n    LRA:       {:5.1} LU\n    Threshold: {:5.1} LUFS\n    LRA low:   {:5.1} LUFS\n    LRA high:  {:5.1} LUFS",
            self.integrated, self.threshold, self.lra, self.lra_threshold, self.lra_low, self.lra_high
        );
        if let Some(p) = self.sample_peak {
            s.push_str(&format!("\n\n  Sample peak:\n    Peak:      {p:5.1} dBFS"));
        }
        if let Some(p) = self.true_peak {
            s.push_str(&format!("\n\n  True peak:\n    Peak:      {p:5.1} dBFS"));
        }
        s
    }
}

struct Ebur128 {
    meter: Option<R128Meter>,
    framelog: bool,
    peak_sample: bool,
    peak_true: bool,
    dualmono: bool,
    panlaw: f64,
    target: i64,
    relative: bool,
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
    fn log_line(&self, m: &R128Meter) {
        let t = (m.position() as f64 - 1.0) / m.sample_rate() as f64;
        let rel = if self.relative { self.target as f64 } else { 0.0 };
        let (lra, _, _) = m.loudness_range();
        let mut line = format!(
            "[Parsed_ebur128_0 @ 0x0] t: {:<10} TARGET:{} LUFS    M:{:6.1} S:{:6.1}     I:{:6.1} {}       LRA:{:6.1} LU",
            fmt_ts(t),
            self.target,
            m.momentary() - rel,
            m.short_term() - rel,
            m.integrated() - rel,
            if self.relative { "LU" } else { "LUFS" },
            lra
        );
        if self.peak_sample {
            line.push_str("  SPK:");
            for p in m.sample_peaks() {
                line.push_str(&format!(" {:5.1}", to_db(p)));
            }
            line.push_str(" dBFS");
        }
        if self.peak_true {
            line.push_str("  TPK:");
            for p in m.true_peaks() {
                line.push_str(&format!(" {:5.1}", to_db(p)));
            }
            line.push_str(" dBFS");
        }
        eprintln!("{line}");
    }
}

impl Filter for Ebur128 {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "ebur128")?;
        let mut m = R128Meter::new(i.sample_rate, i.channels as usize).with_true_peak(self.peak_true);
        if self.dualmono {
            m.set_dual_mono(self.panlaw);
        }
        self.meter = Some(m);
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if let Some(mut m) = self.meter.take() {
            let p = planes(&a);
            let n = a.samples();
            let mut pos = 0;
            while pos < n {
                let k = m.samples_until_block_end().min(n - pos);
                let before = m.blocks();
                m.process_range(p, pos, pos + k);
                pos += k;
                if self.framelog && m.blocks() != before {
                    self.log_line(&m);
                }
            }
            self.meter = Some(m);
        }
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
    fn flush(&mut self, _out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        if let Some(m) = &self.meter {
            let s = Ebur128Summary::from_meter(m, self.peak_sample, self.peak_true);
            eprintln!("[Parsed_ebur128_0 @ 0x0] {}", s.text());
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
    let framelog = match o.raw(&["framelog"]).map(|s| s.trim().to_ascii_lowercase()) {
        None => true,
        Some(s) => match s.as_str() {
            "quiet" | "-8" => false,
            "info" | "32" | "-1" => true,
            // verbose lines are not shown at the default log level
            "verbose" | "40" => false,
            other => other.parse::<i64>().map(|v| (0..=32).contains(&v)).unwrap_or(true),
        },
    };
    let scale = o.string(&["scale"], "absolute");
    Ok(Box::new(Ebur128 {
        meter: None,
        framelog,
        peak_sample,
        peak_true,
        dualmono: o.flag(&["dualmono"], false),
        panlaw: o.num_in(&["panlaw"], -3.01029995663978, -10.0, 0.0)?,
        target: o.int_in(&["target"], -23, -23, 0)?,
        relative: matches!(scale.as_str(), "relative" | "LU" | "1"),
        done: false,
    }))
}

// ---------------------------------------------------------------------------------------
// loudnorm
// ---------------------------------------------------------------------------------------

/// The statistics `loudnorm` reports at the end of the stream.
#[derive(Clone, Debug, PartialEq)]
pub struct LoudnormStats {
    pub input_i: f64,
    pub input_tp: f64,
    pub input_lra: f64,
    pub input_thresh: f64,
    pub output_i: f64,
    pub output_tp: f64,
    pub output_lra: f64,
    pub output_thresh: f64,
    pub linear: bool,
    pub target_offset: f64,
}

impl LoudnormStats {
    pub fn json(&self) -> String {
        format!(
            "{{\n\t\"input_i\" : \"{:.2}\",\n\t\"input_tp\" : \"{:.2}\",\n\t\"input_lra\" : \"{:.2}\",\n\t\"input_thresh\" : \"{:.2}\",\n\t\"output_i\" : \"{:.2}\",\n\t\"output_tp\" : \"{:.2}\",\n\t\"output_lra\" : \"{:.2}\",\n\t\"output_thresh\" : \"{:.2}\",\n\t\"normalization_type\" : \"{}\",\n\t\"target_offset\" : \"{:.2}\"\n}}",
            self.input_i,
            self.input_tp,
            self.input_lra,
            self.input_thresh,
            self.output_i,
            self.output_tp,
            self.output_lra,
            self.output_thresh,
            if self.linear { "linear" } else { "dynamic" },
            self.target_offset
        )
    }
    pub fn summary(&self) -> String {
        format!(
            "Input Integrated:   {:+6.1} LUFS\nInput True Peak:    {:+6.1} dBTP\nInput LRA:          {:6.1} LU\nInput Threshold:    {:+6.1} LUFS\n\nOutput Integrated:  {:+6.1} LUFS\nOutput True Peak:   {:+6.1} dBTP\nOutput LRA:         {:6.1} LU\nOutput Threshold:   {:+6.1} LUFS\n\nNormalization Type:   {}\nTarget Offset:      {:+6.1} LU",
            self.input_i,
            self.input_tp,
            self.input_lra,
            self.input_thresh,
            self.output_i,
            self.output_tp,
            self.output_lra,
            self.output_thresh,
            if self.linear { "Linear" } else { "Dynamic" },
            self.target_offset
        )
    }
}

#[derive(Clone, Copy, PartialEq)]
enum PrintFormat {
    None,
    Json,
    Summary,
}

#[derive(Clone)]
struct LoudnormOpts {
    target_i: f64,
    target_lra: f64,
    target_tp: f64,
    measured_i: f64,
    measured_lra: f64,
    measured_tp: f64,
    measured_thresh: f64,
    offset: f64,
    linear: bool,
    dual_mono: bool,
    print: PrintFormat,
}

/// Gaussian weights (21 taps, sigma 3.5) used to smooth the per-100 ms gains.
fn gauss21() -> [f64; 21] {
    let mut w = [0.0; 21];
    let sigma = 3.5f64;
    for (i, v) in w.iter_mut().enumerate() {
        let x = i as f64 - 10.0;
        *v = (-(x * x) / (2.0 * sigma * sigma)).exp();
    }
    w
}

/// State of the single-pass ("dynamic") normaliser.
struct Dynamic {
    coefs: [[f64; 5]; 2],
    weights: Vec<f64>,
    kstate: Vec<KState>,
    /// Completed 100 ms analysis blocks: `(energy sum, samples)`.
    blocks: Vec<(f64, u32)>,
    /// Samples analysed so far.
    ana_pos: u64,
    /// Momentary blocks seen so far (running input loudness estimate).
    hist: GateHist,
    hist_upto: usize,
    /// Linear gain targets per hop start.
    gains: Vec<f64>,
    last_gain_db: Option<f64>,
    /// Input not yet emitted; its first sample is stream position `out_pos`.
    fifo: Fifo,
    out_pos: u64,
    /// Next hop to emit.
    hop: usize,
    weights21: [f64; 21],
    limiter: Limiter,
    tp: TruePeak,
    /// 6 sample audio delay that lines the audio up with the true-peak envelope.
    delay: Fifo,
    env: Vec<f32>,
    /// Samples of limiter / detector latency still to drop from the output.
    skip: usize,
    latency: usize,
}

impl Dynamic {
    fn take_energy(&mut self) -> f64 {
        let mut e = 0.0;
        for (st, w) in self.kstate.iter_mut().zip(&self.weights) {
            e += w * st.take();
        }
        e
    }
}

struct Loudnorm {
    o: LoudnormOpts,
    rate: u32,
    channels: usize,
    in_meter: Option<R128Meter>,
    out_meter: Option<R128Meter>,
    /// `Some(gain)` in linear mode.
    linear_gain: Option<f64>,
    dynamic: Option<Box<Dynamic>>,
    first_pts: Option<i64>,
    emitted: i64,
    done: bool,
    stats: Option<LoudnormStats>,
}

impl Loudnorm {
    #[inline]
    fn boundary(&self, k: u64) -> u64 {
        ((k as u128 * self.rate as u128) / 10) as u64
    }

    /// Mean energy of analysis blocks `[a, b)` (clipped to what exists).
    fn span_energy(d: &Dynamic, a: usize, b: usize) -> f64 {
        let b = b.min(d.blocks.len());
        if a >= b {
            return 0.0;
        }
        let (mut e, mut n) = (0.0, 0u64);
        for (s, l) in &d.blocks[a..b] {
            e += *s;
            n += *l as u64;
        }
        if n == 0 {
            0.0
        } else {
            e / n as f64
        }
    }

    /// Compute the gain target of hop `j` (the short-term window is centred on the
    /// start of the hop). `avail` = number of analysis blocks that exist.
    fn compute_gain(&self, d: &mut Dynamic, j: usize) {
        let o = &self.o;
        let end = (j + 15).min(d.blocks.len());
        // update the running integrated estimate with all momentary blocks ending <= end
        while d.hist_upto < end {
            let b = d.hist_upto;
            if b >= 3 {
                let e = Self::span_energy(d, b - 3, b + 1);
                d.hist.add(e);
            }
            d.hist_upto += 1;
        }
        let st = loudness(Self::span_energy(d, j.saturating_sub(15), end));
        let two_pass = o.measured_i != 0.0;
        let (reference, thresh) = if two_pass {
            (Some(o.measured_i), o.measured_thresh)
        } else {
            (d.hist.gated(10.0), d.hist.threshold(10.0).unwrap_or(-70.0))
        };
        let g_db = if !(st > -70.0) || st < thresh || reference.is_none() {
            // below the gate: hold the previous gain (or do nothing at the very start)
            match d.last_gain_db {
                Some(g) => g,
                None => {
                    if st > -70.0 {
                        reference.map_or(0.0, |r| o.target_i - r)
                    } else {
                        0.0
                    }
                }
            }
        } else {
            let r = reference.unwrap_or(st);
            let half = o.target_lra / 2.0;
            let dev = (st - r).clamp(-half, half);
            let g = o.target_i + dev - st;
            d.last_gain_db = Some(g);
            g
        };
        d.gains.push(db_to_lin(g_db));
    }

    /// Smoothed gain at the start of hop `j` (`total` = number of gain targets that
    /// will ever exist when known, used to renormalise at the end).
    fn smoothed(d: &Dynamic, j: usize) -> f64 {
        let (mut acc, mut wsum) = (0.0, 0.0);
        for (k, w) in d.weights21.iter().enumerate() {
            let idx = j as i64 + k as i64 - 10;
            if idx >= 0 && (idx as usize) < d.gains.len() {
                acc += w * d.gains[idx as usize];
                wsum += w;
            }
        }
        if wsum > 0.0 {
            acc / wsum
        } else {
            1.0
        }
    }

    fn analyse(&self, d: &mut Dynamic, p: &[Vec<f32>]) {
        let n = p.first().map_or(0, |c| c.len());
        let mut pos = 0;
        while pos < n {
            let idx = d.blocks.len() as u64;
            let (start, end) = (self.boundary(idx), self.boundary(idx + 1).max(self.boundary(idx) + 1));
            let k = ((end - d.ana_pos) as usize).min(n - pos);
            for c in 0..self.channels.min(p.len()) {
                d.kstate[c].energy(&d.coefs, &p[c][pos..pos + k]);
            }
            pos += k;
            d.ana_pos += k as u64;
            if d.ana_pos == end {
                let e = d.take_energy();
                d.blocks.push((e, (end - start) as u32));
            }
        }
    }

    /// Emit every hop that is ready (all hops when `eof`).
    fn run_dynamic(&mut self, eof: bool, out: &mut FilterOutput) {
        let Some(mut d) = self.dynamic.take() else { return };
        if eof && d.ana_pos > self.boundary(d.blocks.len() as u64) {
            // partial last block
            let start = self.boundary(d.blocks.len() as u64);
            let e = d.take_energy();
            d.blocks.push((e, (d.ana_pos - start) as u32));
        }
        let nblocks = d.blocks.len();
        // gain targets: g_j needs blocks up to j+15
        loop {
            let j = d.gains.len();
            let ready = if eof { j <= nblocks } else { nblocks >= j + 15 };
            if !ready {
                break;
            }
            self.compute_gain(&mut d, j);
        }
        let mut produced: Vec<Vec<f32>> = vec![Vec::new(); self.channels];
        loop {
            let j = d.hop;
            // hop j needs smoothed gains j and j+1, i.e. targets up to j+11
            let ready = if eof { !d.fifo.is_empty() } else { d.gains.len() >= j + 12 };
            if !ready {
                break;
            }
            let start = self.boundary(j as u64);
            let end = self.boundary(j as u64 + 1).max(start + 1);
            let avail = d.fifo.len();
            let len = ((end - d.out_pos) as usize).min(avail);
            if len == 0 || (!eof && avail < (end - d.out_pos) as usize) {
                break;
            }
            let g0 = Self::smoothed(&d, j) * db_to_lin(self.o.offset);
            let g1 = Self::smoothed(&d, j + 1) * db_to_lin(self.o.offset);
            let hop_len = (end - start) as f64;
            let off = (d.out_pos - start) as f64;
            let mut block = d.fifo.pop(len);
            for c in block.iter_mut() {
                for (i, v) in c.iter_mut().enumerate() {
                    let t = (off + i as f64) / hop_len;
                    *v = (*v as f64 * (g0 + (g1 - g0) * t)) as f32;
                }
            }
            d.out_pos += len as u64;
            if d.out_pos >= end {
                d.hop += 1;
            }
            self.limit(&mut d, block, &mut produced);
        }
        if eof {
            // flush the limiter / detector latency
            let z = vec![vec![0f32; d.latency]; self.channels];
            self.limit(&mut d, z, &mut produced);
        }
        self.dynamic = Some(d);
        self.emit(produced, out);
    }

    /// True-peak limit one block and append what comes out to `produced`.
    fn limit(&self, d: &mut Dynamic, block: Vec<Vec<f32>>, produced: &mut [Vec<f32>]) {
        let n = block.first().map_or(0, |c| c.len());
        if n == 0 {
            return;
        }
        d.env.clear();
        d.env.resize(n, 0.0);
        for (c, x) in block.iter().enumerate() {
            d.tp.process(c, x, Some(&mut d.env));
        }
        // delay the audio by TP_DELAY so it lines up with the envelope
        d.delay.push(&block);
        let mut audio = d.delay.pop(n);
        d.limiter.process(&mut audio, Some(&d.env));
        let drop = d.skip.min(n);
        d.skip -= drop;
        for (dst, src) in produced.iter_mut().zip(&audio) {
            dst.extend_from_slice(&src[drop..]);
        }
    }

    fn emit(&mut self, ch: Vec<Vec<f32>>, out: &mut FilterOutput) {
        let n = ch.first().map_or(0, |c| c.len());
        if n == 0 {
            return;
        }
        if let Some(m) = &mut self.out_meter {
            m.process(&ch);
        }
        let pts = self.first_pts.unwrap_or(0) + self.emitted;
        self.emitted += n as i64;
        out.push((0, audio_frame(ch, self.rate, Some(pts))));
    }

    fn make_stats(&self) -> Option<LoudnormStats> {
        let (i, o) = (self.in_meter.as_ref()?, self.out_meter.as_ref()?);
        Some(LoudnormStats {
            input_i: i.integrated(),
            input_tp: to_db(i.true_peak()),
            input_lra: i.loudness_range().0,
            input_thresh: i.relative_threshold(),
            output_i: o.integrated(),
            output_tp: to_db(o.true_peak()),
            output_lra: o.loudness_range().0,
            output_thresh: o.relative_threshold(),
            linear: self.linear_gain.is_some(),
            target_offset: self.o.target_i - o.integrated(),
        })
    }
}

impl Filter for Loudnorm {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "loudnorm")?;
        self.rate = i.sample_rate;
        self.channels = i.channels as usize;
        let mk = |dual: bool| {
            let mut m = R128Meter::new(i.sample_rate, i.channels as usize).with_true_peak(true);
            if dual {
                m.set_dual_mono(-3.01029995663978);
            }
            m
        };
        self.in_meter = Some(mk(self.o.dual_mono));
        self.out_meter = Some(mk(self.o.dual_mono));
        let o = &self.o;
        let have_measurements =
            o.measured_i != 0.0 && o.measured_lra != 0.0 && o.measured_tp != 99.0 && o.measured_thresh != -70.0;
        self.linear_gain = None;
        if o.linear && have_measurements {
            let offset = o.target_i - o.measured_i;
            if o.measured_tp + offset <= o.target_tp && o.measured_lra <= o.target_lra {
                self.linear_gain = Some(db_to_lin(offset));
            }
        }
        if self.linear_gain.is_none() {
            let mut weights = default_channel_weights(self.channels);
            if o.dual_mono && self.channels == 1 {
                weights[0] = 2.0;
            }
            let limiter = Limiter::new(self.rate, self.channels, db_to_lin(o.target_tp), 10.0, 100.0);
            let latency = limiter.lookahead() + TP_DELAY;
            self.dynamic = Some(Box::new(Dynamic {
                coefs: k_weighting(self.rate as f64),
                weights,
                kstate: vec![KState::default(); self.channels],
                blocks: Vec::new(),
                ana_pos: 0,
                hist: GateHist::new(),
                hist_upto: 0,
                gains: Vec::new(),
                last_gain_db: None,
                fifo: Fifo::new(self.channels),
                out_pos: 0,
                hop: 0,
                weights21: gauss21(),
                limiter,
                tp: TruePeak::new(self.channels),
                delay: {
                    let mut f = Fifo::new(self.channels);
                    f.push_silence(TP_DELAY);
                    f
                },
                env: Vec::new(),
                skip: latency,
                latency,
            }));
        }
        let mut l = i.clone();
        l.time_base = fffmpeg_core::Rational::new(1, self.rate as i64);
        Ok(vec![l])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut a = into_f32(frame)?;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        if let Some(m) = &mut self.in_meter {
            m.process(planes(&a));
        }
        if let Some(g) = self.linear_gain {
            let g = g as f32;
            for c in crate::util::planes_mut(&mut a).iter_mut() {
                for v in c.iter_mut() {
                    *v *= g;
                }
            }
            let ch = crate::util::take_planes(a);
            self.emit(ch, out);
            return Ok(());
        }
        if let Some(mut d) = self.dynamic.take() {
            self.analyse(&mut d, planes(&a));
            d.fifo.push(planes(&a));
            self.dynamic = Some(d);
            self.run_dynamic(false, out);
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        if self.dynamic.is_some() {
            self.run_dynamic(true, out);
        }
        self.stats = self.make_stats();
        if let Some(s) = &self.stats {
            match self.o.print {
                PrintFormat::None => {}
                PrintFormat::Json => eprintln!("[Parsed_loudnorm_0 @ 0x0] \n{}", s.json()),
                PrintFormat::Summary => eprintln!("[Parsed_loudnorm_0 @ 0x0] \n{}", s.summary()),
            }
        }
        Ok(())
    }
}

fn loudnorm_opts(o: &fffmpeg_core::Options) -> Result<LoudnormOpts> {
    let o = O(o);
    Ok(LoudnormOpts {
        target_i: o.num_in(&["I", "i"], -24.0, -70.0, -5.0)?,
        target_lra: o.num_in(&["LRA", "lra"], 7.0, 1.0, 50.0)?,
        target_tp: o.num_in(&["TP", "tp"], -2.0, -9.0, 0.0)?,
        measured_i: o.num_in(&["measured_I", "measured_i"], 0.0, -99.0, 0.0)?,
        measured_lra: o.num_in(&["measured_LRA", "measured_lra"], 0.0, 0.0, 99.0)?,
        measured_tp: o.num_in(&["measured_TP", "measured_tp"], 99.0, -99.0, 99.0)?,
        measured_thresh: o.num_in(&["measured_thresh"], -70.0, -99.0, 0.0)?,
        offset: o.num_in(&["offset"], 0.0, -99.0, 99.0)?,
        linear: o.flag(&["linear"], true),
        dual_mono: o.flag(&["dual_mono"], false),
        print: match o.choice(&["print_format"], &["none", "json", "summary"], 0)? {
            1 => PrintFormat::Json,
            2 => PrintFormat::Summary,
            _ => PrintFormat::None,
        },
    })
}

fn new_loudnorm(o: LoudnormOpts) -> Loudnorm {
    Loudnorm {
        o,
        rate: 0,
        channels: 0,
        in_meter: None,
        out_meter: None,
        linear_gain: None,
        dynamic: None,
        first_pts: None,
        emitted: 0,
        done: false,
        stats: None,
    }
}

fn make_loudnorm(o: &fffmpeg_core::Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(new_loudnorm(loudnorm_opts(o)?)))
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
    reg.add_filter(desc("loudnorm", "EBU R128 loudness normalisation", "A->A", &[], make_loudnorm));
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

    fn run_loudnorm(args: &str, rate: u32, input: &[Vec<f32>], chunk: Chunk) -> (Run, LoudnormStats) {
        let mut f = new_loudnorm(loudnorm_opts(&fffmpeg_core::registry::parse_filter_args(args, &[])).unwrap());
        let mut r = run_filter_obj(&mut f, &[In { rate, planes: input, start: 0 }], chunk).unwrap();
        (r.remove(0), f.stats.clone().expect("stats"))
    }

    #[test]
    fn loudnorm_dynamic_hits_target() {
        let rate = 48000;
        let input = test_program(rate, 30);
        let (r, st) = run_loudnorm("I=-16:TP=-1.5:LRA=11", rate, &input, Chunk::Random(4));
        assert_eq!(r.samples(), input[0].len());
        r.assert_contiguous();
        assert_eq!(r.start_secs(), Some(0.0));
        assert!(!st.linear);
        assert!((st.output_i + 16.0).abs() < 1.0, "output I {}", st.output_i);
        assert!(st.output_tp <= -1.5 + 0.2, "output TP {}", st.output_tp);
        assert!(st.output_lra <= st.input_lra + 0.5);
        // deterministic regardless of chunking
        let (r2, st2) = run_loudnorm("I=-16:TP=-1.5:LRA=11", rate, &input, Chunk::Fixed(1024));
        assert_eq!(r.planes, r2.planes);
        assert_eq!(st, st2);
        // the output stays time aligned with the input (gain only, no shift)
        let lag_ok = {
            let (x, y) = (&input[0][48000..96000], &r.planes[0][48000..96000]);
            let dot = |s: isize| -> f64 {
                (100..x.len() - 100).map(|i| x[i] as f64 * y[(i as isize + s) as usize] as f64).sum()
            };
            let d0 = dot(0);
            (-20..=20).all(|s| dot(s) <= d0 + 1e-9)
        };
        assert!(lag_ok, "output is shifted against the input");
    }

    #[test]
    fn loudnorm_true_peak_limit_holds_for_loud_target() {
        let rate = 44100;
        let n = rate as usize * 12;
        let a = program(21, rate, n);
        let (r, st) = run_loudnorm("I=-8:TP=-3:LRA=20", rate, &[a.clone(), a], Chunk::Random(9));
        assert!(st.output_tp <= -3.0 + 0.25, "TP {}", st.output_tp);
        assert!(peak(&r.planes[0]) <= db_to_lin(-3.0) + 1e-3);
    }

    #[test]
    fn loudnorm_linear_two_pass() {
        let rate = 48000;
        let input = test_program(rate, 20);
        let (_, first) = run_loudnorm("I=-23:LRA=20:TP=-1", rate, &input, Chunk::Whole);
        let args = format!(
            "I=-23:LRA=20:TP=-1:measured_I={:.2}:measured_LRA={:.2}:measured_TP={:.2}:measured_thresh={:.2}:print_format=none",
            first.input_i, first.input_lra, first.input_tp, first.input_thresh
        );
        let (r, st) = run_loudnorm(&args, rate, &input, Chunk::Random(2));
        assert!(st.linear, "expected linear normalisation: {first:?}");
        assert!((st.output_i + 23.0).abs() < 0.1, "output I {}", st.output_i);
        assert!((st.output_lra - st.input_lra).abs() < 0.05);
        // a pure gain
        let g = db_to_lin(-23.0 - (first.input_i * 100.0).round() / 100.0) as f32;
        for (x, y) in input[0].iter().zip(&r.planes[0]) {
            assert_eq!(*y, *x * g);
        }
        r.assert_contiguous();
        // not linear when the range target cannot be met
        let (_, st) = run_loudnorm(&args.replace("LRA=20", "LRA=1"), rate, &input, Chunk::Whole);
        assert!(!st.linear);
    }

    #[test]
    fn loudnorm_handles_silence_short_and_odd_input() {
        for (rate, chs, n) in
            [(48000u32, 1usize, 0usize), (48000, 2, 100), (8000, 1, 8000), (44100, 8, 30000), (48000, 2, 96000)]
        {
            let input = vec![vec![0f32; n]; chs];
            let (r, st) = run_loudnorm("", rate, &input, Chunk::Random(1));
            assert_eq!(r.samples(), n);
            assert!(r.planes.iter().all(|c| c.iter().all(|v| *v == 0.0)));
            assert_eq!(st.input_i, -70.0);
            let input: Vec<Vec<f32>> = (0..chs).map(|c| noise(c as u64 + 1, n, 0.1)).collect();
            let (r, _) = run_loudnorm("", rate, &input, Chunk::Random(1));
            assert_eq!(r.samples(), n);
            assert!(r.planes.iter().all(|c| c.iter().all(|v| v.is_finite())));
        }
    }

    #[test]
    fn loudnorm_report_formats() {
        let s = LoudnormStats {
            input_i: -9.05,
            input_tp: -9.03,
            input_lra: 0.0,
            input_thresh: -19.05,
            output_i: -24.03,
            output_tp: -23.98,
            output_lra: 0.0,
            output_thresh: -34.03,
            linear: false,
            target_offset: 0.03,
        };
        let t = s.summary();
        assert!(t.starts_with("Input Integrated:     -9.1 LUFS\nInput True Peak:      -9.0 dBTP\nInput LRA:             0.0 LU\nInput Threshold:     -19.1 LUFS\n\nOutput Integrated:   -24.0 LUFS"), "{t}");
        assert!(t.ends_with("Normalization Type:   Dynamic\nTarget Offset:        +0.0 LU"), "{t}");
        let j = s.json();
        assert!(j.contains("\t\"input_i\" : \"-9.05\",\n"), "{j}");
        assert!(j.contains("\t\"normalization_type\" : \"dynamic\",\n\t\"target_offset\" : \"0.03\"\n}"), "{j}");
    }

    #[test]
    fn loudnorm_measurements_match_ffmpeg() {
        let rate = 48000;
        let input = test_program(rate, 30);
        let Some(o) =
            ffmpeg_filter("loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", &[(rate, &input)], 2, &["-ar", "48000"])
        else {
            return;
        };
        let (_, st) = run_loudnorm("I=-16:TP=-1.5:LRA=11", rate, &input, Chunk::Fixed(4096));
        let fi = parse_after(&o.stderr, "\"input_i\" : ");
        let ftp = parse_after(&o.stderr, "\"input_tp\" : ");
        let flra = parse_after(&o.stderr, "\"input_lra\" : ");
        let fth = parse_after(&o.stderr, "\"input_thresh\" : ");
        let foi = parse_after(&o.stderr, "\"output_i\" : ");
        eprintln!("loudnorm ours {st:?}\nffmpeg: in I {fi} TP {ftp} LRA {flra} thresh {fth}, out I {foi}");
        assert!((st.input_i - fi).abs() <= 0.3, "input_i {} vs {fi}", st.input_i);
        assert!((st.input_tp - ftp).abs() <= 0.2, "input_tp {} vs {ftp}", st.input_tp);
        assert!((st.input_lra - flra).abs() <= 1.0, "input_lra {} vs {flra}", st.input_lra);
        assert!((st.input_thresh - fth).abs() <= 0.3);
        // both normalisers land near the target
        assert!((st.output_i + 16.0).abs() < 1.0 && (foi + 16.0).abs() < 1.5);
        // and our output, measured by ffmpeg's ebur128, agrees with our own report
        let (r, st) = run_loudnorm("I=-16:TP=-1.5:LRA=11", rate, &input, Chunk::Whole);
        let o = ffmpeg_filter("ebur128=peak=true", &[(rate, &r.planes)], 2, &[]).unwrap();
        let summary = &o.stderr[o.stderr.rfind("Summary:").unwrap()..];
        assert!((parse_after(summary, "I:") - st.output_i).abs() <= 0.1);
        assert!((parse_after(summary, "Peak:") - st.output_tp).abs() <= 0.2);
    }
}
