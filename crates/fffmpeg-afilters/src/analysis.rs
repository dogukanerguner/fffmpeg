//! Measurement filters (`volumedetect`, `astats`, `silencedetect`) and `silenceremove`.
//!
//! The measuring filters pass audio through untouched and print an ffmpeg-style
//! report on stderr; the numbers are also available through public structs
//! ([`VolumeStats`], [`AStats`], [`SilenceDetector`]).
use crate::loudness::fmt_ts;
use crate::util::{audio_frame, audio_inputs, desc, into_f32, lin_to_db, planes, pts_in_samples, simple, Ctx, Dsp, O};
use fffmpeg_core::{
    rescale, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Rational, Registry, Result,
};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------------------
// volumedetect
// ---------------------------------------------------------------------------------------

const MAX_DB: usize = 91;

/// Histogram based volume statistics on 16-bit quantised samples (what ffmpeg's
/// `volumedetect` measures).
#[derive(Clone, Debug)]
pub struct VolumeStats {
    /// Count per 16-bit sample value, index `value + 32768`.
    histogram: Vec<u64>,
}

impl Default for VolumeStats {
    fn default() -> Self {
        VolumeStats::new()
    }
}

/// Attenuation in dB of a squared 16-bit amplitude relative to full scale.
fn logdb(v: f64) -> f64 {
    if v == 0.0 {
        return MAX_DB as f64;
    }
    -(v / (32768.0 * 32768.0)).log10() * 10.0
}

impl VolumeStats {
    pub fn new() -> VolumeStats {
        VolumeStats { histogram: vec![0; 0x10001] }
    }

    /// Add samples (quantised to 16 bit, rounding to nearest, clipping).
    pub fn add(&mut self, x: &[f32]) {
        for &v in x {
            let s = fffmpeg_core::sample::rint_clamped((v * 32768.0) as f64, -32768.0, 32767.0);
            self.histogram[(s + 32768) as usize] += 1;
        }
    }

    /// Add 16-bit samples as they are.
    pub fn add_s16(&mut self, x: &[i16]) {
        let h = &mut self.histogram[..0x10000];
        for &v in x {
            // the sign bit flipped is the value plus 32768
            h[(v as u16 ^ 0x8000) as usize] += 1;
        }
    }

    /// Total number of samples (all channels).
    pub fn n_samples(&self) -> u64 {
        self.histogram.iter().sum()
    }

    /// Mean power in dBFS.
    pub fn mean_volume(&self) -> f64 {
        let n = self.n_samples();
        if n == 0 {
            return -(MAX_DB as f64);
        }
        let mut power: u128 = 0;
        for (i, c) in self.histogram.iter().enumerate() {
            let v = i as i64 - 32768;
            power += (v * v) as u128 * *c as u128;
        }
        let power = (power + n as u128 / 2) / n as u128;
        -logdb(power as f64)
    }

    fn max_abs(&self) -> usize {
        let mut m = 0x8000usize;
        while m > 0 && self.histogram[0x8000 + m] == 0 && self.histogram[0x8000 - m] == 0 {
            m -= 1;
        }
        m
    }

    /// Peak in dBFS.
    pub fn max_volume(&self) -> f64 {
        let m = self.max_abs() as f64;
        -logdb(m * m)
    }

    /// Sample counts per whole dB of attenuation.
    pub fn histogram_db(&self) -> Vec<u64> {
        let mut h = vec![0u64; MAX_DB + 1];
        for (i, c) in self.histogram.iter().enumerate().take(0x10000) {
            let v = i as f64 - 32768.0;
            let db = (logdb(v * v) as usize).min(MAX_DB);
            h[db] += *c;
        }
        h
    }

    /// The report lines (without the log prefix), exactly as ffmpeg prints them.
    pub fn report(&self) -> Vec<String> {
        let n = self.n_samples();
        let mut out = vec![format!("n_samples: {n}")];
        if n == 0 {
            return out;
        }
        out.push(format!("mean_volume: {:.1} dB", self.mean_volume()));
        out.push(format!("max_volume: {:.1} dB", self.max_volume()));
        let h = self.histogram_db();
        let mut i = 0;
        while i <= MAX_DB && h[i] == 0 {
            i += 1;
        }
        let mut sum = 0u64;
        while i <= MAX_DB && sum < n / 1000 {
            out.push(format!("histogram_{i}db: {}", h[i]));
            sum += h[i];
            i += 1;
        }
        out
    }
}

/// `volumedetect` measures 16-bit samples, as in ffmpeg: audio in another format is
/// converted the way ffmpeg's graph converts it in front of the filter and counted.
/// The frames pass as they came.
struct VolumeDetect {
    stats: VolumeStats,
    done: bool,
}

impl Filter for VolumeDetect {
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
        Ok(vec![audio_inputs(inputs, 1, "volumedetect")?])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if let Frame::Audio(a) = &frame {
            let converted;
            let data = if matches!(a.data, fffmpeg_core::AudioData::S16(_)) {
                &a.data
            } else {
                let s16 = fffmpeg_core::sample::SampleFormat::S16;
                converted = a.data.convert_swr_blocks(s16, &a.blocks, a.planar_float);
                &converted
            };
            if let fffmpeg_core::AudioData::S16(p) = data {
                p.iter().for_each(|c| self.stats.add_s16(c));
            }
        }
        out.push((0, frame));
        Ok(())
    }
    fn flush(&mut self, _out: &mut FilterOutput) -> Result<()> {
        if !self.done {
            self.done = true;
            for l in self.stats.report() {
                eprintln!("[Parsed_volumedetect_0 @ 0x0] {l}");
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// astats
// ---------------------------------------------------------------------------------------

/// Running statistics of one channel.
#[derive(Clone, Debug)]
pub struct ChannelStats {
    pub min: f64,
    pub max: f64,
    pub sigma_x: f64,
    pub sigma_x2: f64,
    avg_sigma_x2: f64,
    pub min_sigma_x2: f64,
    pub max_sigma_x2: f64,
    pub min_diff: f64,
    pub max_diff: f64,
    pub diff1_sum: f64,
    pub diff1_sum_x2: f64,
    min_run: f64,
    max_run: f64,
    pub min_runs: f64,
    pub max_runs: f64,
    pub min_count: u64,
    pub max_count: u64,
    pub abs_peak_count: u64,
    abs_peak: f64,
    pub min_non_zero: f64,
    pub zero_runs: u64,
    last: f64,
    last_non_zero: f64,
    pub nb_samples: u64,
    pub nb_nans: u64,
    pub nb_infs: u64,
    pub nb_denormals: u64,
}

impl ChannelStats {
    fn new() -> ChannelStats {
        ChannelStats {
            min: f64::MAX,
            max: -f64::MAX,
            sigma_x: 0.0,
            sigma_x2: 0.0,
            avg_sigma_x2: 0.0,
            min_sigma_x2: 2.0,
            max_sigma_x2: 0.0,
            min_diff: f64::MAX,
            max_diff: 0.0,
            diff1_sum: 0.0,
            diff1_sum_x2: 0.0,
            min_run: 0.0,
            max_run: 0.0,
            min_runs: 0.0,
            max_runs: 0.0,
            min_count: 0,
            max_count: 0,
            abs_peak_count: 0,
            abs_peak: 0.0,
            min_non_zero: f64::MAX,
            zero_runs: 0,
            last: f64::NAN,
            last_non_zero: f64::NAN,
            nb_samples: 0,
            nb_nans: 0,
            nb_infs: 0,
            nb_denormals: 0,
        }
    }

    #[inline]
    fn update(&mut self, d: f64, mult: f64, tc_samples: u64) {
        if d.is_nan() {
            self.nb_nans += 1;
            return;
        }
        if d.is_infinite() {
            self.nb_infs += 1;
            return;
        }
        if d != 0.0 && d.abs() < f32::MIN_POSITIVE as f64 {
            self.nb_denormals += 1;
        }
        if d < self.min {
            self.min = d;
            self.min_run = 1.0;
            self.min_runs = 0.0;
            self.min_count = 1;
        } else if d == self.min {
            self.min_count += 1;
            self.min_run = if d == self.last { self.min_run + 1.0 } else { 1.0 };
        } else if self.last == self.min {
            self.min_runs += self.min_run * self.min_run;
        }
        if d != 0.0 && d.abs() < self.min_non_zero {
            self.min_non_zero = d.abs();
        }
        if d > self.max {
            self.max = d;
            self.max_run = 1.0;
            self.max_runs = 0.0;
            self.max_count = 1;
        } else if d == self.max {
            self.max_count += 1;
            self.max_run = if d == self.last { self.max_run + 1.0 } else { 1.0 };
        } else if self.last == self.max {
            self.max_runs += self.max_run * self.max_run;
        }
        let a = d.abs();
        if a > self.abs_peak {
            self.abs_peak = a;
            self.abs_peak_count = 1;
        } else if a == self.abs_peak {
            self.abs_peak_count += 1;
        }
        if d != 0.0 {
            // (a NaN start compares as "not positive", like ffmpeg: a stream that begins
            // with a positive sample counts one crossing)
            if (d > 0.0) != (self.last_non_zero > 0.0) {
                self.zero_runs += 1;
            }
            self.last_non_zero = d;
        }
        self.sigma_x += d;
        self.sigma_x2 += d * d;
        self.avg_sigma_x2 = self.avg_sigma_x2 * mult + (1.0 - mult) * d * d;
        if !self.last.is_nan() {
            let diff = (d - self.last).abs();
            self.min_diff = self.min_diff.min(diff);
            self.max_diff = self.max_diff.max(diff);
            self.diff1_sum += diff;
            self.diff1_sum_x2 += diff * diff;
        }
        self.last = d;
        if self.nb_samples >= tc_samples {
            self.max_sigma_x2 = self.max_sigma_x2.max(self.avg_sigma_x2);
            self.min_sigma_x2 = self.min_sigma_x2.min(self.avg_sigma_x2);
        }
        self.nb_samples += 1;
    }

    /// Runs including the one still open at the end of the stream.
    fn closed_runs(&self) -> (f64, f64) {
        let mut mn = self.min_runs;
        let mut mx = self.max_runs;
        if self.last == self.min {
            mn += self.min_run * self.min_run;
        }
        if self.last == self.max {
            mx += self.max_run * self.max_run;
        }
        (mn, mx)
    }

    pub fn dc_offset(&self) -> f64 {
        self.sigma_x / self.nb_samples.max(1) as f64
    }
    pub fn peak(&self) -> f64 {
        (-self.min).max(self.max)
    }
    pub fn peak_db(&self) -> f64 {
        lin_to_db(self.peak())
    }
    pub fn rms_db(&self) -> f64 {
        lin_to_db((self.sigma_x2 / self.nb_samples.max(1) as f64).sqrt())
    }
    pub fn rms_peak_db(&self) -> f64 {
        lin_to_db(self.max_sigma_x2.sqrt())
    }
    pub fn rms_trough_db(&self) -> f64 {
        lin_to_db(self.min_sigma_x2.sqrt())
    }
    pub fn crest_factor(&self) -> f64 {
        if self.sigma_x2 > 0.0 {
            self.peak() / (self.sigma_x2 / self.nb_samples as f64).sqrt()
        } else {
            1.0
        }
    }
    pub fn flat_factor(&self) -> f64 {
        let (mn, mx) = self.closed_runs();
        lin_to_db((mn + mx) / (self.min_count + self.max_count) as f64)
    }
    pub fn peak_count(&self) -> u64 {
        self.min_count + self.max_count
    }
    pub fn mean_difference(&self) -> f64 {
        self.diff1_sum / (self.nb_samples.max(2) - 1) as f64
    }
    pub fn rms_difference(&self) -> f64 {
        (self.diff1_sum_x2 / (self.nb_samples.max(2) - 1) as f64).sqrt()
    }
    pub fn dynamic_range(&self) -> f64 {
        lin_to_db(2.0 * self.min.abs().max(self.max.abs()) / self.min_non_zero)
    }
    pub fn zero_crossings_rate(&self) -> f64 {
        self.zero_runs as f64 / self.nb_samples.max(1) as f64
    }
}

/// Time-domain statistics of an audio stream (per channel and overall), following the
/// definitions of ffmpeg's `astats` / SoX `stats`.
#[derive(Clone, Debug)]
pub struct AStats {
    pub channels: Vec<ChannelStats>,
    mult: f64,
    tc_samples: u64,
}

impl AStats {
    /// `length` is the RMS window time constant in seconds.
    pub fn new(rate: u32, channels: usize, length: f64) -> AStats {
        let tc = length * rate as f64;
        AStats {
            channels: vec![ChannelStats::new(); channels],
            mult: if tc > 0.0 { (-1.0 / tc).exp() } else { 0.0 },
            tc_samples: (tc + 0.5).floor().max(0.0) as u64,
        }
    }
    pub fn reset(&mut self) {
        for c in self.channels.iter_mut() {
            *c = ChannelStats::new();
        }
    }
    pub fn add(&mut self, ch: &[Vec<f32>]) {
        for (st, x) in self.channels.iter_mut().zip(ch) {
            for &v in x {
                st.update(v as f64, self.mult, self.tc_samples);
            }
        }
    }

    /// The report lines (without log prefix) in ffmpeg's layout.
    pub fn report(&self) -> Vec<String> {
        let mut out = Vec::new();
        let nch = self.channels.len();
        let (mut min, mut max) = (f64::MAX, -f64::MAX);
        let (mut min_diff, mut max_diff) = (f64::MAX, 0.0f64);
        let (mut diff1, mut diff1_x2, mut sigma_x2) = (0.0, 0.0, 0.0);
        let mut max_sigma_x = 0.0f64;
        let (mut min_s2, mut max_s2) = (2.0f64, 0.0f64);
        let (mut min_runs, mut max_runs) = (0.0, 0.0);
        let (mut min_count, mut max_count, mut abs_count) = (0u64, 0u64, 0u64);
        let (mut nb, mut nans, mut infs, mut den) = (0u64, 0u64, 0u64, 0u64);
        for (i, p) in self.channels.iter().enumerate() {
            if p.nb_samples < self.tc_samples.max(1) && p.nb_samples == 0 {
                continue;
            }
            let (mn_r, mx_r) = p.closed_runs();
            min = min.min(p.min);
            max = max.max(p.max);
            min_diff = min_diff.min(p.min_diff);
            max_diff = max_diff.max(p.max_diff);
            diff1 += p.diff1_sum;
            diff1_x2 += p.diff1_sum_x2;
            min_s2 = min_s2.min(p.min_sigma_x2);
            max_s2 = max_s2.max(p.max_sigma_x2);
            sigma_x2 += p.sigma_x2;
            min_runs += mn_r;
            max_runs += mx_r;
            min_count += p.min_count;
            max_count += p.max_count;
            abs_count += p.abs_peak_count;
            nb += p.nb_samples;
            nans += p.nb_nans;
            infs += p.nb_infs;
            den += p.nb_denormals;
            if p.sigma_x.abs() > max_sigma_x.abs() {
                max_sigma_x = p.sigma_x;
            }
            out.push(format!("Channel: {}", i + 1));
            out.push(format!("DC offset: {:.6}", p.dc_offset()));
            out.push(format!("Min level: {:.6}", p.min));
            out.push(format!("Max level: {:.6}", p.max));
            out.push(format!("Min difference: {:.6}", p.min_diff));
            out.push(format!("Max difference: {:.6}", p.max_diff));
            out.push(format!("Mean difference: {:.6}", p.mean_difference()));
            out.push(format!("RMS difference: {:.6}", p.rms_difference()));
            out.push(format!("Peak level dB: {:.6}", p.peak_db()));
            out.push(format!("RMS level dB: {:.6}", p.rms_db()));
            out.push(format!("RMS peak dB: {:.6}", p.rms_peak_db()));
            if p.min_sigma_x2 != 1.0 {
                out.push(format!("RMS through dB: {:.6}", p.rms_trough_db()));
            }
            out.push(format!("Crest factor: {:.6}", p.crest_factor()));
            out.push(format!("Flat factor: {:.6}", p.flat_factor()));
            out.push(format!("Peak count: {}", p.peak_count()));
            out.push(format!("Abs Peak count: {}", p.abs_peak_count));
            out.push(format!("Dynamic range: {:.6}", p.dynamic_range()));
            out.push(format!("Zero crossings: {}", p.zero_runs));
            out.push(format!("Zero crossings rate: {:.6}", p.zero_crossings_rate()));
            out.push(format!("Number of NaNs: {}", p.nb_nans));
            out.push(format!("Number of Infs: {}", p.nb_infs));
            out.push(format!("Number of denormals: {}", p.nb_denormals));
        }
        if nb == 0 {
            return out;
        }
        let per = nb as f64 / nch as f64;
        out.push("Overall".to_string());
        out.push(format!("DC offset: {:.6}", max_sigma_x / per));
        out.push(format!("Min level: {min:.6}"));
        out.push(format!("Max level: {max:.6}"));
        out.push(format!("Min difference: {min_diff:.6}"));
        out.push(format!("Max difference: {max_diff:.6}"));
        out.push(format!("Mean difference: {:.6}", diff1 / (nb as f64 - nch as f64)));
        out.push(format!("RMS difference: {:.6}", (diff1_x2 / (nb as f64 - nch as f64)).sqrt()));
        out.push(format!("Peak level dB: {:.6}", lin_to_db((-min).max(max))));
        out.push(format!("RMS level dB: {:.6}", lin_to_db((sigma_x2 / nb as f64).sqrt())));
        out.push(format!("RMS peak dB: {:.6}", lin_to_db(max_s2.sqrt())));
        if min_s2 != 1.0 {
            out.push(format!("RMS through dB: {:.6}", lin_to_db(min_s2.sqrt())));
        }
        out.push(format!("Flat factor: {:.6}", lin_to_db((min_runs + max_runs) / (min_count + max_count) as f64)));
        out.push(format!("Peak count: {:.6}", (min_count + max_count) as f64 / nch as f64));
        out.push(format!("Abs Peak count: {:.6}", abs_count as f64 / nch as f64));
        out.push(format!("Number of samples: {}", nb / nch as u64));
        out.push(format!("Number of NaNs: {:.6}", nans as f64 / nch as f64));
        out.push(format!("Number of Infs: {:.6}", infs as f64 / nch as f64));
        out.push(format!("Number of denormals: {:.6}", den as f64 / nch as f64));
        out
    }
}

struct AStatsFilter {
    length: f64,
    reset: u64,
    frames: u64,
    stats: Option<AStats>,
}

impl Dsp for AStatsFilter {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.stats = Some(AStats::new(rate, channels, self.length));
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let Some(s) = &mut self.stats else { return };
        if self.reset > 0 {
            if self.frames >= self.reset {
                s.reset();
                self.frames = 0;
            }
            self.frames += 1;
        }
        s.add(ch);
    }
    fn finish(&mut self) {
        if let Some(s) = &self.stats {
            for l in s.report() {
                eprintln!("[Parsed_astats_0 @ 0x0] {l}");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// silencedetect
// ---------------------------------------------------------------------------------------

/// One detected silence. `end` is `None` only while the silence is still open.
#[derive(Clone, Debug, PartialEq)]
pub struct Silence {
    /// Channel (0-based) in `mono` mode, `None` when all channels are considered together.
    pub channel: Option<usize>,
    /// Start / end in samples since the start of the stream.
    pub start: i64,
    pub end: Option<i64>,
}

/// Sample-accurate silence detector with ffmpeg `silencedetect` semantics: a silence
/// starts once `min_samples` consecutive samples stay strictly below `noise`.
#[derive(Clone, Debug)]
pub struct SilenceDetector {
    noise: f32,
    channels: usize,
    mono: bool,
    /// Consecutive (interleaved) samples needed.
    notify: u64,
    null: Vec<u64>,
    start: Vec<Option<i64>>,
    /// Frames seen so far.
    pos: i64,
    /// Finished and newly started silences since the last [`SilenceDetector::take_events`].
    events: Vec<SilenceEvent>,
}

/// What [`SilenceDetector`] reports while running.
#[derive(Clone, Debug, PartialEq)]
pub enum SilenceEvent {
    Start { channel: Option<usize>, at: i64 },
    End { channel: Option<usize>, start: i64, at: i64 },
}

impl SilenceDetector {
    /// `min_frames` = minimum silence length in sample frames.
    pub fn new(channels: usize, noise: f64, min_frames: u64, mono: bool) -> SilenceDetector {
        let groups = if mono { channels } else { 1 };
        SilenceDetector {
            noise: noise as f32,
            channels,
            mono,
            notify: min_frames * if mono { 1 } else { channels as u64 },
            null: vec![0; groups],
            start: vec![None; groups],
            pos: 0,
            events: Vec::new(),
        }
    }

    pub fn feed(&mut self, ch: &[Vec<f32>]) {
        let n = ch.first().map_or(0, |c| c.len());
        let noise = self.noise;
        let per_frame = if self.mono { 1 } else { self.channels as u64 };
        for i in 0..n {
            let frame = self.pos + i as i64;
            for (c, x) in ch.iter().enumerate().take(self.channels) {
                let g = if self.mono { c } else { 0 };
                let v = x[i];
                let silent = v < noise && v > -noise;
                if silent {
                    if self.start[g].is_none() {
                        self.null[g] += 1;
                        if self.null[g] >= self.notify {
                            let at = frame + 1 - (self.notify / per_frame) as i64;
                            self.start[g] = Some(at);
                            self.events.push(SilenceEvent::Start { channel: self.mono.then_some(g), at });
                        }
                    }
                } else {
                    if let Some(s) = self.start[g].take() {
                        self.events.push(SilenceEvent::End { channel: self.mono.then_some(g), start: s, at: frame });
                    }
                    self.null[g] = 0;
                }
            }
        }
        self.pos += n as i64;
    }

    /// Close silences that are still open at the end of the stream.
    pub fn finish(&mut self) {
        for g in 0..self.start.len() {
            if let Some(s) = self.start[g].take() {
                self.events.push(SilenceEvent::End { channel: self.mono.then_some(g), start: s, at: self.pos });
            }
        }
    }

    pub fn take_events(&mut self) -> Vec<SilenceEvent> {
        std::mem::take(&mut self.events)
    }
}

struct SilenceDetect {
    noise: f64,
    duration: f64,
    mono: bool,
    det: Option<SilenceDetector>,
    rate: u32,
    /// pts (in samples) of stream position 0.
    base: Option<i64>,
}

impl SilenceEvent {
    /// The log line ffmpeg prints for this event. `base` is the pts (in samples) of
    /// stream position 0.
    pub fn line(&self, base: i64, rate: u32) -> String {
        let rate = rate.max(1) as f64;
        match *self {
            SilenceEvent::Start { channel, at } => {
                let ch = channel.map_or(String::new(), |c| format!("channel: {c} | "));
                format!("{ch}silence_start: {}", fmt_ts((base + at) as f64 / rate))
            }
            SilenceEvent::End { channel, start, at } => {
                let ch = channel.map_or(String::new(), |c| format!("channel: {c} | "));
                format!(
                    "{ch}silence_end: {} | silence_duration: {}",
                    fmt_ts((base + at) as f64 / rate),
                    fmt_ts((at - start) as f64 / rate)
                )
            }
        }
    }
}

impl SilenceDetect {
    fn print(&mut self) {
        let Some(d) = &mut self.det else { return };
        let base = self.base.unwrap_or(0);
        for e in d.take_events() {
            eprintln!("[silencedetect @ 0x0] {}", e.line(base, self.rate));
        }
    }
}

impl Dsp for SilenceDetect {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.rate = rate;
        let min = (self.duration * rate as f64).round().max(0.0) as u64;
        self.det = Some(SilenceDetector::new(channels, self.noise, min.max(1), self.mono));
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], ctx: &Ctx) {
        if self.base.is_none() {
            let p = ctx.pts.map(|p| rescale(p, ctx.tb, Rational::new(1, self.rate.max(1) as i64))).unwrap_or(ctx.pos);
            self.base = Some(p - ctx.pos);
        }
        if let Some(d) = &mut self.det {
            d.feed(ch);
        }
        self.print();
    }
    fn finish(&mut self) {
        if let Some(d) = &mut self.det {
            d.finish();
        }
        self.print();
    }
}

// ---------------------------------------------------------------------------------------
// silenceremove
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Detection {
    Avg,
    Rms,
    Peak,
    Dev,
}

/// Sliding-window level meter of one channel.
#[derive(Clone, Debug)]
struct Level {
    kind: Detection,
    ring: Vec<f32>,
    pos: usize,
    filled: usize,
    sum: f64,
    sum2: f64,
    /// Monotonic queue for the peak detector: `(index, |x|)`.
    peaks: VecDeque<(u64, f32)>,
    n: u64,
}

impl Level {
    fn new(kind: Detection, window: usize) -> Level {
        Level {
            kind,
            ring: vec![0.0; window.max(1)],
            pos: 0,
            filled: 0,
            sum: 0.0,
            sum2: 0.0,
            peaks: VecDeque::new(),
            n: 0,
        }
    }

    /// Push a sample, return the level over the window ending at it.
    #[inline]
    fn push(&mut self, x: f32) -> f64 {
        let w = self.ring.len();
        let old = self.ring[self.pos];
        self.ring[self.pos] = x;
        self.pos += 1;
        if self.filled < w {
            self.filled += 1;
        }
        let out = match self.kind {
            Detection::Peak => {
                let a = x.abs();
                while let Some(&(_, v)) = self.peaks.back() {
                    if v <= a {
                        self.peaks.pop_back();
                    } else {
                        break;
                    }
                }
                self.peaks.push_back((self.n, a));
                while let Some(&(i, _)) = self.peaks.front() {
                    if i + (w as u64) <= self.n {
                        self.peaks.pop_front();
                    } else {
                        break;
                    }
                }
                self.peaks.front().map_or(0.0, |v| v.1 as f64)
            }
            Detection::Avg => {
                self.sum += x.abs() as f64 - old.abs() as f64;
                (self.sum / self.filled as f64).max(0.0)
            }
            Detection::Rms => {
                self.sum2 += (x as f64) * (x as f64) - (old as f64) * (old as f64);
                (self.sum2.max(0.0) / self.filled as f64).sqrt()
            }
            Detection::Dev => {
                self.sum += x as f64 - old as f64;
                self.sum2 += (x as f64) * (x as f64) - (old as f64) * (old as f64);
                let n = self.filled as f64;
                let mean = self.sum / n;
                (self.sum2 / n - mean * mean).max(0.0).sqrt()
            }
        };
        self.n += 1;
        if self.pos == w {
            self.pos = 0;
            // re-sum once per revolution: no drift, and independent of chunking
            match self.kind {
                Detection::Avg => self.sum = self.ring.iter().map(|v| v.abs() as f64).sum(),
                Detection::Rms => self.sum2 = self.ring.iter().map(|v| (*v as f64) * (*v as f64)).sum(),
                Detection::Dev => {
                    self.sum = self.ring.iter().map(|v| *v as f64).sum();
                    self.sum2 = self.ring.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                }
                Detection::Peak => {}
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Dropping leading silence.
    Trim,
    /// Non-silence seen while trimming; waiting for `start_duration` of it.
    Candidate,
    /// A start period was found but more are requested: skip its sound.
    SkipSound,
    /// Passing audio through.
    Copy,
    /// Inside a confirmed silence: keep `stop_silence` of it, drop the rest.
    Removing,
    /// Output finished (`stop_periods > 0` reached).
    Done,
}

struct SilenceRemove {
    start_periods: i64,
    start_duration: f64,
    start_threshold: f64,
    start_silence: f64,
    start_all: bool,
    stop_periods: i64,
    stop_duration: f64,
    stop_threshold: f64,
    stop_silence: f64,
    stop_all: bool,
    detection: Detection,
    window: f64,
    copy_ts: bool,
    // runtime
    rate: u32,
    channels: usize,
    levels: Vec<Level>,
    phase: Phase,
    start_left: i64,
    stop_left: i64,
    start_dur: usize,
    stop_dur: usize,
    start_keep: usize,
    stop_keep: usize,
    /// Samples held back while a decision is pending, with their stream positions.
    hold: Vec<VecDeque<f32>>,
    hold_pos: i64,
    /// The last `start_keep` dropped silent samples.
    keep: Vec<VecDeque<f32>>,
    keep_pos: i64,
    /// Samples of the confirmed silence already emitted (for `stop_silence`).
    gap_emitted: usize,
    /// Length of the current run of silent samples while copying.
    gap_len: usize,
    /// Non-silence was copied since the last counted silence period.
    sound_seen: bool,
    /// The last requested stop period was reached: the stream ends after it.
    final_stop: bool,
    // output assembly
    out_buf: Vec<Vec<f32>>,
    out_pos: i64,
    first_pts: Option<i64>,
    pos: i64,
    emitted: i64,
    done: bool,
}

impl SilenceRemove {
    /// Append one sample frame (stream position `pos`) to the output.
    fn emit_sample(&mut self, pos: i64, sample: &[f32], out: &mut FilterOutput) {
        let len = self.out_buf.first().map_or(0, |c| c.len());
        if self.copy_ts && len > 0 && self.out_pos + len as i64 != pos {
            self.flush_out(out);
        }
        if self.out_buf.first().map_or(true, |c| c.is_empty()) {
            self.out_pos = pos;
        }
        for (b, v) in self.out_buf.iter_mut().zip(sample) {
            b.push(*v);
        }
    }

    /// Append the samples `range` of every channel (the first at stream position `pos`).
    fn emit_block(&mut self, pos: i64, planes: &[Vec<f32>], range: std::ops::Range<usize>, out: &mut FilterOutput) {
        let len = self.out_buf.first().map_or(0, |c| c.len());
        if self.copy_ts && len > 0 && self.out_pos + len as i64 != pos {
            self.flush_out(out);
        }
        if self.out_buf.first().map_or(true, |c| c.is_empty()) {
            self.out_pos = pos;
        }
        for (b, c) in self.out_buf.iter_mut().zip(planes) {
            b.extend_from_slice(&c[range.clone()]);
        }
    }

    fn flush_out(&mut self, out: &mut FilterOutput) {
        let n = self.out_buf.first().map_or(0, |c| c.len());
        if n == 0 {
            return;
        }
        let ch: Vec<Vec<f32>> = self.out_buf.iter_mut().map(std::mem::take).collect();
        let base = self.first_pts.unwrap_or(0);
        let pts = if self.copy_ts { base + self.out_pos } else { base + self.emitted };
        self.emitted += n as i64;
        out.push((0, audio_frame(ch, self.rate, Some(pts))));
    }

    /// Move up to `limit` held samples to the output, drop the rest.
    fn release_hold(&mut self, limit: usize, out: &mut FilterOutput) {
        let n = self.hold.first().map_or(0, |c| c.len());
        let k = n.min(limit);
        let mut s = vec![0f32; self.channels];
        for i in 0..k {
            for (c, h) in self.hold.iter_mut().enumerate() {
                s[c] = h.pop_front().unwrap_or(0.0);
            }
            let p = self.hold_pos + i as i64;
            self.emit_sample(p, &s, out);
        }
        for h in self.hold.iter_mut() {
            h.clear();
        }
    }

    fn hold_push(&mut self, pos: i64, sample: &[f32]) {
        if self.hold.first().map_or(true, |c| c.is_empty()) {
            self.hold_pos = pos;
        }
        for (h, v) in self.hold.iter_mut().zip(sample) {
            h.push_back(*v);
        }
    }

    fn hold_len(&self) -> usize {
        self.hold.first().map_or(0, |c| c.len())
    }

    fn keep_push(&mut self, pos: i64, sample: &[f32]) {
        if self.start_keep == 0 {
            return;
        }
        if self.keep.first().map_or(true, |c| c.is_empty()) {
            self.keep_pos = pos;
        }
        for (k, v) in self.keep.iter_mut().zip(sample) {
            k.push_back(*v);
        }
        if self.keep[0].len() > self.start_keep {
            for k in self.keep.iter_mut() {
                k.pop_front();
            }
            self.keep_pos += 1;
        }
    }

    fn keep_release(&mut self, out: &mut FilterOutput) {
        let n = self.keep.first().map_or(0, |c| c.len());
        let mut s = vec![0f32; self.channels];
        for i in 0..n {
            for (c, k) in self.keep.iter_mut().enumerate() {
                s[c] = k.pop_front().unwrap_or(0.0);
            }
            let p = self.keep_pos + i as i64;
            self.emit_sample(p, &s, out);
        }
    }

    fn keep_clear(&mut self) {
        for k in self.keep.iter_mut() {
            k.clear();
        }
    }

    /// Channel activity of sample `i` against both thresholds: whether the start
    /// counts it as sound, and whether the stop counts it as silence.
    #[inline]
    fn detect(&mut self, planes: &[Vec<f32>], i: usize) -> (bool, bool) {
        let (mut any_start, mut all_start, mut any_stop, mut all_stop) = (false, true, false, true);
        for (l, c) in self.levels.iter_mut().zip(planes) {
            let lev = l.push(c[i]);
            let a = lev > self.start_threshold;
            let b = lev > self.stop_threshold;
            any_start |= a;
            all_start &= a;
            any_stop |= b;
            all_stop &= b;
        }
        let start_active = if self.start_all { all_start } else { any_start };
        // stop_mode=all: every channel must be silent; any: one silent channel suffices
        let stop_silent = if self.stop_all { !any_stop } else { !all_stop };
        (start_active, stop_silent)
    }

    fn step(&mut self, pos: i64, sample: &[f32], (start_active, stop_silent): (bool, bool), out: &mut FilterOutput) {
        let mut phase = self.phase;
        loop {
            match phase {
                Phase::Trim => {
                    if start_active {
                        phase = Phase::Candidate;
                        continue;
                    }
                    self.keep_push(pos, sample);
                }
                Phase::Candidate => {
                    if !start_active {
                        // too short: it was noise, keep trimming
                        for h in self.hold.iter_mut() {
                            h.clear();
                        }
                        self.keep_clear();
                        phase = Phase::Trim;
                        self.keep_push(pos, sample);
                    } else {
                        self.hold_push(pos, sample);
                        if self.hold_len() > self.start_dur {
                            self.start_left -= 1;
                            if self.start_left > 0 {
                                for h in self.hold.iter_mut() {
                                    h.clear();
                                }
                                self.keep_clear();
                                phase = Phase::SkipSound;
                            } else {
                                self.keep_release(out);
                                // like ffmpeg, the `start_duration` of sound that proved
                                // the start is not part of the output
                                for _ in 0..self.start_dur {
                                    for h in self.hold.iter_mut() {
                                        h.pop_front();
                                    }
                                    self.hold_pos += 1;
                                }
                                self.release_hold(usize::MAX, out);
                                phase = Phase::Copy;
                            }
                        }
                    }
                }
                Phase::SkipSound => {
                    if !start_active {
                        phase = Phase::Trim;
                        self.keep_push(pos, sample);
                    }
                }
                Phase::Copy => {
                    if self.stop_periods != 0 {
                        if !stop_silent {
                            self.gap_len = 0;
                            self.sound_seen = true;
                        } else if self.sound_seen {
                            self.gap_len += 1;
                            if self.gap_len > self.stop_dur {
                                // a silence period is confirmed
                                self.gap_len = 0;
                                self.sound_seen = false;
                                let mut remove = self.stop_periods < 0;
                                if self.stop_periods > 0 {
                                    self.stop_left -= 1;
                                    if self.stop_left <= 0 {
                                        self.final_stop = true;
                                        remove = true;
                                    }
                                }
                                if remove {
                                    self.gap_emitted = 0;
                                    phase = Phase::Removing;
                                    continue;
                                }
                            }
                        }
                    }
                    self.emit_sample(pos, sample, out);
                }
                Phase::Removing => {
                    if !stop_silent && !self.final_stop {
                        self.sound_seen = true;
                        self.emit_sample(pos, sample, out);
                        phase = Phase::Copy;
                    } else if stop_silent && self.gap_emitted < self.stop_keep {
                        self.emit_sample(pos, sample, out);
                        self.gap_emitted += 1;
                    } else if self.final_stop {
                        phase = Phase::Done;
                    }
                }
                Phase::Done => {}
            }
            break;
        }
        self.phase = phase;
    }
}

impl Filter for SilenceRemove {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let mut i = audio_inputs(inputs, 1, "silenceremove")?;
        self.rate = i.sample_rate;
        self.channels = i.channels as usize;
        let r = self.rate as f64;
        let w = ((self.window * r).round() as usize).max(1);
        self.levels = (0..self.channels).map(|_| Level::new(self.detection, w)).collect();
        self.start_dur = (self.start_duration * r).round() as usize;
        self.stop_dur = (self.stop_duration * r).round() as usize;
        self.start_keep = (self.start_silence * r).round() as usize;
        self.stop_keep = (self.stop_silence * r).round() as usize;
        self.start_left = self.start_periods;
        self.stop_left = self.stop_periods;
        self.phase = if self.start_periods > 0 { Phase::Trim } else { Phase::Copy };
        self.hold = vec![VecDeque::new(); self.channels];
        self.keep = vec![VecDeque::new(); self.channels];
        self.out_buf = vec![Vec::new(); self.channels];
        i.time_base = Rational::new(1, self.rate as i64);
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        let p = planes(&a);
        let n = a.samples();
        let mut s = vec![0f32; self.channels];
        let mut i = 0;
        // samples `run..i` are sound that is copied: they go out together
        let mut run = 0;
        while i < n {
            if self.phase == Phase::Copy && self.stop_periods == 0 {
                // nothing is looked for any more: the rest passes in blocks
                self.emit_block(self.pos, p, i..n, out);
                self.pos += (n - i) as i64;
                run = n;
                break;
            }
            let found = self.detect(p, i);
            if self.phase == Phase::Copy && !found.1 {
                // sound while copying: what `step` does with it, without the call
                self.gap_len = 0;
                self.sound_seen = true;
            } else {
                if run < i {
                    self.emit_block(self.pos - (i - run) as i64, p, run..i, out);
                }
                run = i + 1;
                for (d, c) in s.iter_mut().zip(p) {
                    *d = c[i];
                }
                self.step(self.pos, &s, found, out);
            }
            self.pos += 1;
            i += 1;
        }
        if run < n {
            self.emit_block(self.pos - (n - run) as i64, p, run..n, out);
        }
        self.flush_out(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        match self.phase {
            _ => {}
        }
        self.flush_out(out);
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }
}

fn make_silenceremove(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let detection = match o.choice(&["detection"], &["avg", "rms", "peak", "median", "ptp", "dev"], 1)? {
        0 => Detection::Avg,
        1 => Detection::Rms,
        2 => Detection::Peak,
        5 => Detection::Dev,
        _ => return Err(Error::unsupported("silenceremove: detection modes 'median' and 'ptp' are not supported")),
    };
    let thr = |names: &[&str]| -> Result<f64> {
        match o.raw(names) {
            None => Ok(0.0),
            Some(v) => {
                let g = crate::util::parse_gain(v)?;
                if g < 0.0 {
                    return Err(Error::arg("silenceremove: thresholds must not be negative"));
                }
                Ok(g)
            }
        }
    };
    Ok(Box::new(SilenceRemove {
        start_periods: o.int_in(&["start_periods"], 0, 0, 9000)?,
        start_duration: o.secs(&["start_duration"])?.unwrap_or(0.0).max(0.0),
        start_threshold: thr(&["start_threshold"])?,
        start_silence: o.secs(&["start_silence"])?.unwrap_or(0.0).max(0.0),
        start_all: o.choice(&["start_mode"], &["any", "all"], 0)? == 1,
        stop_periods: o.int_in(&["stop_periods"], 0, -9000, 9000)?,
        stop_duration: o.secs(&["stop_duration"])?.unwrap_or(0.0).max(0.0),
        stop_threshold: thr(&["stop_threshold"])?,
        stop_silence: o.secs(&["stop_silence"])?.unwrap_or(0.0).max(0.0),
        stop_all: o.choice(&["stop_mode"], &["any", "all"], 1)? == 1,
        detection,
        window: o.secs(&["window"])?.unwrap_or(0.02).clamp(0.0, 10.0),
        copy_ts: o.choice(&["timestamp"], &["write", "copy"], 0)? == 1,
        rate: 0,
        channels: 0,
        levels: Vec::new(),
        phase: Phase::Copy,
        start_left: 0,
        stop_left: 0,
        start_dur: 0,
        stop_dur: 0,
        start_keep: 0,
        stop_keep: 0,
        hold: Vec::new(),
        hold_pos: 0,
        keep: Vec::new(),
        keep_pos: 0,
        gap_emitted: 0,
        gap_len: 0,
        sound_seen: false,
        final_stop: false,
        out_buf: Vec::new(),
        out_pos: 0,
        first_pts: None,
        pos: 0,
        emitted: 0,
        done: false,
    }))
}

fn make_volumedetect(_o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(VolumeDetect { stats: VolumeStats::new(), done: false }))
}

fn make_astats(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    simple(AStatsFilter {
        length: o.num_in(&["length"], 0.05, 0.0, 10.0)?,
        reset: o.int_in(&["reset"], 0, 0, i32::MAX as i64)? as u64,
        frames: 0,
        stats: None,
    })
}

fn make_silencedetect(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let noise = match o.raw(&["noise", "n"]) {
        None => 0.001,
        Some(v) => crate::util::parse_gain(v)?,
    };
    if !(noise >= 0.0) {
        return Err(Error::arg("silencedetect: noise tolerance must not be negative"));
    }
    simple(SilenceDetect {
        noise,
        duration: o.secs(&["duration", "d"])?.unwrap_or(2.0).max(0.0),
        mono: o.flag(&["mono", "m"], false),
        det: None,
        rate: 0,
        base: None,
    })
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc("volumedetect", "Detect audio volume (report on stderr)", "A->A", &[], make_volumedetect));
    reg.add_filter(desc(
        "astats",
        "Time domain statistics about the audio (report on stderr)",
        "A->A",
        &[],
        make_astats,
    ));
    reg.add_filter(desc("silencedetect", "Detect silence (report on stderr)", "A->A", &[], make_silencedetect));
    reg.add_filter(desc("silenceremove", "Remove silence", "A->A", &[], make_silenceremove));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    /// Lines of a filter's log output without the `[name @ addr] ` prefix.
    fn log_lines(stderr: &str, tag: &str) -> Vec<String> {
        stderr
            .lines()
            .filter(|l| l.starts_with('[') && l.contains(tag))
            .filter_map(|l| l.split_once("] ").map(|x| x.1.trim_end().to_string()))
            .collect()
    }

    fn test_signal(rate: u32) -> Vec<Vec<f32>> {
        let n = rate as usize * 5;
        let mut a = program(41, rate, n);
        let mut b = program(42, rate, n);
        for i in 0..n {
            // a silent stretch, a clipped stretch and a DC offset
            if (rate as usize..rate as usize * 2).contains(&i) {
                a[i] = 0.0;
                b[i] = 0.0;
            }
            if i > rate as usize * 4 {
                a[i] = (a[i] * 8.0).clamp(-0.5, 0.5);
            }
            b[i] = b[i] * 0.5 + 0.01;
        }
        vec![a, b]
    }

    fn sil_signal(rate: u32) -> Vec<Vec<f32>> {
        let r = rate as usize;
        let mut a = sine(440.0, rate, r * 6, 0.3);
        let mut b = sine(660.0, rate, r * 6, 0.2);
        for i in 0..a.len() {
            let t = i as f64 / rate as f64;
            // silences: 0-0.5 s, 1.5-2.7 s (both), 3.5-4.0 s (left only), 5.2 s - end
            let both = t < 0.5 || (1.5..2.7).contains(&t) || t >= 5.2;
            if both {
                a[i] = 0.0;
                b[i] = 0.0;
            }
            if (3.5..4.0).contains(&t) {
                a[i] = 0.0;
            }
        }
        vec![a, b]
    }

    #[test]
    fn volumedetect_known_values() {
        let mut v = VolumeStats::new();
        v.add(&[0.5f32, -0.5, 0.5, -0.5]);
        assert_eq!(v.report(), vec!["n_samples: 4", "mean_volume: -6.0 dB", "max_volume: -6.0 dB"]);
        let mut v = VolumeStats::new();
        v.add(&vec![0.5f32; 3000]);
        v.add(&[0.25f32]);
        assert_eq!(
            v.report(),
            vec!["n_samples: 3001", "mean_volume: -6.0 dB", "max_volume: -6.0 dB", "histogram_6db: 3000"]
        );
        let mut v = VolumeStats::new();
        v.add(&sine(1000.0, 48000, 48000, 10f64.powf(-20.0 / 20.0)));
        assert!((v.mean_volume() + 23.01).abs() < 0.01, "{}", v.mean_volume());
        assert!((v.max_volume() + 20.0).abs() < 0.01);
        // clipping to the 16-bit range, silence
        let mut v = VolumeStats::new();
        v.add(&[2.0, -2.0, 0.0]);
        assert_eq!(v.n_samples(), 3);
        assert!(v.max_volume().abs() < 1e-9);
        let mut v = VolumeStats::new();
        v.add(&[0.0; 10]);
        assert_eq!(v.report(), vec!["n_samples: 10", "mean_volume: -91.0 dB", "max_volume: -91.0 dB"]);
        assert_eq!(VolumeStats::new().report(), vec!["n_samples: 0"]);
    }

    #[test]
    fn volumedetect_matches_ffmpeg() {
        let rate = 44100;
        let input = test_signal(rate);
        let Some(o) = ffmpeg_filter("volumedetect", &[(rate, &input)], 2, &[]) else { return };
        let theirs = log_lines(&o.stderr, "volumedetect");
        // ffmpeg may log an empty report first; take the last one
        let from = theirs.iter().rposition(|l| l.starts_with("n_samples")).expect("report");
        let mut v = VolumeStats::new();
        for c in &input {
            v.add(c);
        }
        assert_eq!(v.report(), theirs[from..].to_vec());
    }

    fn keyed(lines: &[String]) -> Vec<(String, String)> {
        let mut section = String::new();
        let mut out = Vec::new();
        for l in lines {
            if l == "Overall" {
                section = "overall".into();
            } else if let Some((k, v)) = l.split_once(": ") {
                if k == "Channel" {
                    section = format!("ch{v}");
                } else {
                    out.push((format!("{section}/{k}"), v.to_string()));
                }
            }
        }
        out
    }

    #[test]
    fn astats_matches_ffmpeg() {
        let rate = 44100;
        let input = test_signal(rate);
        let Some(o) = ffmpeg_filter("astats", &[(rate, &input)], 2, &[]) else { return };
        let theirs = keyed(&log_lines(&o.stderr, "astats"));
        let mut s = AStats::new(rate, 2, 0.05);
        s.add(&input);
        let ours = keyed(&s.report());
        assert!(ours.len() >= 60, "report too short: {}", ours.len());
        for (k, v) in &ours {
            let t = theirs.iter().find(|(tk, _)| tk == k).unwrap_or_else(|| panic!("ffmpeg has no '{k}'"));
            let (a, b): (f64, f64) = (v.parse().unwrap(), t.1.parse().unwrap());
            assert!((a - b).abs() <= 2e-6 * b.abs().max(1.0), "{k}: ours {v}, ffmpeg {}", t.1);
        }
        // and the lines appear in ffmpeg's order
        let order: Vec<&String> =
            theirs.iter().map(|(k, _)| k).filter(|k| ours.iter().any(|(ok, _)| ok == *k)).collect();
        assert_eq!(order, ours.iter().map(|(k, _)| k).collect::<Vec<_>>());
    }

    #[test]
    fn astats_basic_numbers() {
        let rate = 48000;
        let x = sine(1000.0, rate, 48000, 0.5);
        let mut s = AStats::new(rate, 1, 0.05);
        s.add(&[x.clone()]);
        let c = &s.channels[0];
        assert!((c.peak_db() + 6.0206).abs() < 1e-3);
        assert!((c.rms_db() + 9.0309).abs() < 1e-3);
        assert!((c.crest_factor() - 2f64.sqrt()).abs() < 1e-3);
        assert!(c.dc_offset().abs() < 1e-6);
        assert_eq!(c.nb_samples, 48000);
        assert!((1999..=2001).contains(&c.zero_runs), "{}", c.zero_runs);
        // a clipped square wave is "flat"
        let sq: Vec<f32> = (0..4800).map(|i| if (i / 100) % 2 == 0 { 0.7 } else { -0.7 }).collect();
        let mut s = AStats::new(rate, 1, 0.05);
        s.add(&[sq]);
        assert!((s.channels[0].flat_factor() - 40.0).abs() < 1e-6, "{}", s.channels[0].flat_factor());
        assert_eq!(s.channels[0].peak_count(), 4800);
        // NaN / Inf are counted, not propagated
        let mut s = AStats::new(rate, 1, 0.05);
        s.add(&[vec![0.1, f32::NAN, f32::INFINITY, -0.2]]);
        assert_eq!((s.channels[0].nb_nans, s.channels[0].nb_infs, s.channels[0].nb_samples), (1, 1, 2));
        assert!(s.report().iter().any(|l| l == "Number of NaNs: 1"));
        // reset option: statistics restart every N frames
        let mut f = AStatsFilter { length: 0.05, reset: 1, frames: 0, stats: None };
        f.setup(rate, 1).unwrap();
        let ctx = Ctx { rate, pos: 0, t: 0.0, pts: None, tb: Rational::new(1, rate as i64) };
        f.run(&mut [vec![0.9; 10]], &ctx);
        f.run(&mut [vec![0.1; 10]], &ctx);
        assert!((f.stats.as_ref().unwrap().channels[0].max - 0.1).abs() < 1e-7);
    }

    #[test]
    fn silencedetect_matches_ffmpeg() {
        let rate = 44100;
        let input = sil_signal(rate);
        for (args, noise, dur, mono) in
            [("n=0.01:d=0.3", 0.01, 0.3, false), ("n=-40dB:d=0.3:mono=1", 0.01, 0.3, true), ("d=1", 0.001, 1.0, false)]
        {
            let Some(o) = ffmpeg_filter(&format!("silencedetect={args}"), &[(rate, &input)], 2, &[]) else { return };
            let theirs = log_lines(&o.stderr, "silencedetect");
            let mut d = SilenceDetector::new(2, noise, (dur * rate as f64).round() as u64, mono);
            // feed in odd chunks
            let mut pos = 0;
            let mut ours = Vec::new();
            while pos < input[0].len() {
                let k = 3001.min(input[0].len() - pos);
                d.feed(&[input[0][pos..pos + k].to_vec(), input[1][pos..pos + k].to_vec()]);
                ours.extend(d.take_events().iter().map(|e| e.line(0, rate)));
                pos += k;
            }
            d.finish();
            ours.extend(d.take_events().iter().map(|e| e.line(0, rate)));
            assert_eq!(ours, theirs, "silencedetect={args}");
            // the filter itself passes audio through untouched
            let r = run_chunk_invariant("silencedetect", args, rate, &input);
            assert_eq!(r.planes, input);
        }
    }

    #[test]
    fn silence_detector_events() {
        let mut d = SilenceDetector::new(1, 0.1, 3, false);
        d.feed(&[vec![0.5, 0.0, 0.0, 0.05, -0.05, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]]);
        d.finish();
        assert_eq!(
            d.take_events(),
            vec![
                SilenceEvent::Start { channel: None, at: 1 },
                SilenceEvent::End { channel: None, start: 1, at: 5 },
                SilenceEvent::Start { channel: None, at: 9 },
                SilenceEvent::End { channel: None, start: 9, at: 12 },
            ]
        );
        // exactly at the tolerance is not silence (strict comparison)
        let mut d = SilenceDetector::new(1, 0.1, 2, false);
        d.feed(&[vec![0.1, 0.1, 0.1, 0.1]]);
        d.finish();
        assert!(d.take_events().is_empty());
        // stereo: both channels must be quiet unless mono=1
        let (l, r) = (vec![0.0f32; 10], vec![0.5f32; 10]);
        let mut d = SilenceDetector::new(2, 0.1, 4, false);
        d.feed(&[l.clone(), r.clone()]);
        assert!(d.take_events().is_empty());
        let mut d = SilenceDetector::new(2, 0.1, 4, true);
        d.feed(&[l, r]);
        assert_eq!(d.take_events(), vec![SilenceEvent::Start { channel: Some(0), at: 0 }]);
        assert_eq!(
            SilenceEvent::End { channel: Some(1), start: 44100, at: 66150 }.line(0, 44100),
            "channel: 1 | silence_end: 1.5 | silence_duration: 0.5"
        );
    }

    #[test]
    fn measurement_filters_pass_audio_through() {
        let rate = 48000;
        let input: Vec<Vec<f32>> = (0..3).map(|c| program(c + 50, rate, 20000)).collect();
        for (n, a) in [
            ("volumedetect", ""),
            ("astats", ""),
            ("astats", "length=0.5:reset=2:metadata=1"),
            ("silencedetect", "n=0.1:d=0.01"),
        ] {
            let r = run_chunk_invariant(n, a, rate, &input);
            assert_eq!(r.planes, input, "{n} must not change the audio");
        }
        for n in ["volumedetect", "astats", "silencedetect", "silenceremove"] {
            for chs in [1usize, 8] {
                let r = run(n, "", rate, &vec![Vec::new(); chs], Chunk::Whole);
                assert_eq!(r.samples(), 0);
            }
        }
        assert!(registry().make_filter("astats", "length=11").is_err());
        assert!(registry().make_filter("silencedetect", "d=abc").is_err());
        assert!(registry().make_filter("silenceremove", "detection=median").is_err());
    }

    #[test]
    fn silenceremove_matches_ffmpeg() {
        let rate = 44100;
        let input = sil_signal(rate);
        for args in [
            "start_periods=1:start_threshold=0.01",
            "start_periods=1:start_threshold=0.01:start_silence=0.1",
            "start_periods=1:start_threshold=0.01:start_duration=0.2",
            "stop_periods=1:stop_threshold=0.01:stop_duration=0.5",
            "stop_periods=-1:stop_threshold=0.01:stop_duration=0.5",
            "stop_periods=-1:stop_threshold=0.01:stop_duration=0.5:stop_silence=0.2",
            "start_periods=1:start_threshold=0.01:stop_periods=-1:stop_threshold=0.01:stop_duration=0.1:detection=peak",
            "start_periods=1:start_threshold=-50dB:stop_periods=-1:stop_threshold=-50dB:stop_duration=0.3:detection=avg:window=0.05",
        ] {
            let Some(o) = ffmpeg_filter(&format!("silenceremove={args}"), &[(rate, &input)], 2, &[]) else { return };
            let ours = run_chunk_invariant("silenceremove", args, rate, &input);
            eprintln!("silenceremove={args}: ffmpeg {} samples, ours {} (input {})", o.planes[0].len(), ours.samples(), input[0].len());
            assert_eq!(ours.samples(), o.planes[0].len(), "silenceremove={args}: length");
            // ffmpeg's start_silence ring holds the samples that triggered detection instead
            // of the last samples of silence (the kept span is shifted and one sample is
            // repeated); we keep exactly the silence that precedes the sound, so only the
            // part after the kept span is comparable.
            let from = if args.contains("start_silence") { 4410 } else { 0 };
            for (x, y) in ours.planes.iter().zip(&o.planes) {
                assert_eq!(max_abs_diff(&x[from..], &y[from..]), 0.0, "silenceremove={args}: samples differ");
            }
        }
    }

    #[test]
    fn silenceremove_semantics() {
        let rate = 1000;
        // 100 silent, 300 sound, 200 silent, 150 sound, 250 silent
        let mut x = vec![0f32; 100];
        x.extend(vec![0.5f32; 300]);
        x.extend(vec![0f32; 200]);
        x.extend(vec![-0.5f32; 150]);
        x.extend(vec![0f32; 250]);
        let go = |args: &str| {
            run_chunk_invariant("silenceremove", &format!("{args}:window=0:detection=peak"), rate, &[x.clone()])
        };
        // no options: untouched
        assert_eq!(run("silenceremove", "", rate, &[x.clone()], Chunk::Random(1)).planes[0], x);
        // leading silence
        let r = go("start_periods=1");
        assert_eq!(r.planes[0], x[100..]);
        assert_eq!(r.start_secs(), Some(0.0));
        // keep 30 ms of it
        assert_eq!(go("start_periods=1:start_silence=0.03").planes[0], x[70..]);
        // second period of sound
        assert_eq!(go("start_periods=2").planes[0], x[600..]);
        // the proving span is dropped (ffmpeg behaviour)
        assert_eq!(go("start_periods=1:start_duration=0.05").planes[0], x[150..]);
        // a short burst is not a start
        let mut y = vec![0f32; 50];
        y.extend(vec![0.5f32; 10]);
        y.extend(vec![0f32; 50]);
        y.extend(vec![0.5f32; 100]);
        let r = run(
            "silenceremove",
            "start_periods=1:start_duration=0.02:window=0:detection=peak",
            rate,
            &[y.clone()],
            Chunk::Fixed(7),
        );
        assert_eq!(r.planes[0], y[130..]);
        // stop after the first silence of 100 ms: audio up to and including that span
        let r = go("stop_periods=1:stop_duration=0.1");
        assert_eq!(r.planes[0], x[..500]);
        // ... plus 50 ms more
        assert_eq!(go("stop_periods=1:stop_duration=0.1:stop_silence=0.05").planes[0], x[..550]);
        // second silence
        assert_eq!(go("stop_periods=2:stop_duration=0.1").planes[0], x[..850]);
        // remove every silence beyond 100 ms
        let r = go("stop_periods=-1:stop_duration=0.1");
        let mut want = x[..500].to_vec();
        want.extend(&x[600..850]);
        assert_eq!(r.planes[0], want);
        r.assert_contiguous();
        // threshold in dB and both ends at once
        let r = go("start_periods=1:start_threshold=-20dB:stop_periods=-1:stop_threshold=-20dB:stop_duration=0.05");
        let mut want = x[100..450].to_vec();
        want.extend(&x[600..800]);
        assert_eq!(r.planes[0], want);
        // timestamp=copy keeps the original positions
        let r = run(
            "silenceremove",
            "stop_periods=-1:stop_duration=0.1:window=0:detection=peak:timestamp=copy",
            rate,
            &[x.clone()],
            Chunk::Whole,
        );
        let starts: Vec<i64> = r.frames.iter().map(|f| f.0.unwrap()).collect();
        assert_eq!(starts, vec![0, 600]);
        // stereo modes: left is silent 0..100, right 0..40
        let mut l = vec![0f32; 100];
        l.extend(vec![0.5f32; 100]);
        let mut rr = vec![0f32; 40];
        rr.extend(vec![0.5f32; 160]);
        let any = run(
            "silenceremove",
            "start_periods=1:start_mode=any:window=0:detection=peak",
            rate,
            &[l.clone(), rr.clone()],
            Chunk::Whole,
        );
        assert_eq!(any.samples(), 160);
        let all = run(
            "silenceremove",
            "start_periods=1:start_mode=all:window=0:detection=peak",
            rate,
            &[l, rr],
            Chunk::Whole,
        );
        assert_eq!(all.samples(), 100);
    }

    #[test]
    fn silenceremove_is_done_after_final_stop() {
        let mut f = registry()
            .make_filter("silenceremove", "stop_periods=1:stop_duration=0.01:window=0:detection=peak")
            .unwrap();
        f.configure(&[LinkInfo::audio(1000, 1)]).unwrap();
        let mut out = Vec::new();
        let mut x = vec![0.5f32; 50];
        x.extend(vec![0f32; 50]);
        f.push(0, audio_frame(vec![x], 1000, Some(0)), &mut out).unwrap();
        assert!(f.is_done());
        let n: usize = out.iter().map(|(_, fr)| fr.clone().into_audio().unwrap().samples()).sum();
        assert_eq!(n, 60);
    }

    #[test]
    fn level_detectors() {
        let mut l = Level::new(Detection::Rms, 4);
        let v: Vec<f64> = [1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0].iter().map(|x| l.push(*x)).collect();
        assert!((v[3] - 1.0).abs() < 1e-12 && (v[5] - 0.5f64.sqrt()).abs() < 1e-12 && v[7] == 0.0);
        let mut l = Level::new(Detection::Peak, 3);
        let v: Vec<f64> = [0.1f32, -0.9, 0.2, 0.3, 0.1, 0.0].iter().map(|x| l.push(*x)).collect();
        assert_eq!(v.iter().map(|x| (x * 10.0).round() as i32).collect::<Vec<_>>(), vec![1, 9, 9, 9, 3, 3]);
        let mut l = Level::new(Detection::Avg, 2);
        assert!((l.push(0.5) - 0.5).abs() < 1e-12 && (l.push(-1.0) - 0.75).abs() < 1e-12);
        let mut l = Level::new(Detection::Dev, 4);
        for _ in 0..8 {
            assert!(l.push(0.3) < 1e-7, "a constant has no deviation");
        }
    }
}
