//! Measurement filters (`volumedetect`, `astats`, `silencedetect`) and `silenceremove`.
//!
//! The measuring filters pass audio through untouched and print an ffmpeg-style
//! report on stderr; the numbers are also available through public structs
//! ([`VolumeStats`], [`AStats`], [`SilenceDetector`]).
use crate::loudness::fmt_ts;
use crate::util::{
    audio_frame, audio_inputs, desc, into_f32, lin_to_db, native, planes, pts_in_samples, Ctx, FrameDsp, O,
};
use fffmpeg_core::flog;
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Rational,
    Registry, Result, SampleFormat,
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
/// converted the way ffmpeg's graph converts it in front of the filter, counted, and
/// goes on as 16 bits.
struct VolumeDetect {
    stats: VolumeStats,
    announced: bool,
}

impl FrameDsp for VolumeDetect {
    fn setup(&mut self, _rate: u32, _channels: usize) -> Result<()> {
        // The ffmpeg tool builds every graph once before the first frame and drops
        // it again; that instance of volumedetect reports its empty statistics, so
        // the log of every run starts with this line (before `Stream mapping:`).
        if !self.announced {
            self.announced = true;
            flog::info("volumedetect", "n_samples: 0");
        }
        Ok(())
    }
    fn run(&mut self, a: &mut AudioFrame, _ctx: &Ctx) {
        // ffmpeg's volumedetect only takes 16-bit audio: anything else is converted
        // before it (and stays converted for what follows)
        if a.data.format() != SampleFormat::S16 {
            a.data = a.data.convert_swr_blocks(SampleFormat::S16, &a.blocks, a.planar_float);
        }
        if let AudioData::S16(ch) = &a.data {
            for c in ch {
                self.stats.add_s16(c);
            }
        }
    }
    fn finish(&mut self) {
        flog::info("volumedetect", &self.stats.report().join("\n"));
    }
}

// ---------------------------------------------------------------------------------------
// astats
// ---------------------------------------------------------------------------------------

/// Bins of the level histogram behind `Entropy`.
const ASTATS_BINS: usize = 8192;

/// Running statistics of one channel. Levels (`min`, `max`, differences) are in the
/// units of the stream's samples (integers for integer formats), the sums behind the
/// RMS figures in full-scale units, as ffmpeg reports them.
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
    /// Lowest windowed peak seen (sample units); NaN until a window was full.
    pub noise_floor: f64,
    pub noise_floor_count: u64,
    win: Vec<f64>,
    win_pos: usize,
    win_full: bool,
    peaks: std::collections::VecDeque<f64>,
    hist: Vec<u32>,
    /// OR / AND of all sample bit patterns and OR of their magnitudes.
    mask: u64,
    imask: u64,
    amask: u64,
}

impl ChannelStats {
    fn new(window: usize) -> ChannelStats {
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
            noise_floor: f64::NAN,
            noise_floor_count: 0,
            win: vec![0.0; window],
            win_pos: 0,
            win_full: false,
            peaks: std::collections::VecDeque::new(),
            hist: vec![0; ASTATS_BINS],
            mask: 0,
            imask: !0,
            amask: 0,
        }
    }

    /// The windowed peak behind `Noise floor`, exactly as ffmpeg tracks it: a queue of
    /// descending peak candidates that forgets a level as soon as one sample of that
    /// level leaves the window (even when a later sample of the same level is still
    /// inside), and that is emptied when the leaving peak leaves only the newest
    /// sample behind. Both are visible in ffmpeg's numbers, so they are kept.
    #[inline]
    fn noise_update(&mut self, a: f64) {
        let w = self.win.len();
        if w == 0 {
            return;
        }
        if self.win_full {
            let old = self.win[self.win_pos];
            if self.peaks.front() == Some(&old) {
                if self.peaks.len() == 2 {
                    self.peaks.clear();
                } else {
                    self.peaks.pop_front();
                }
            }
        }
        self.win[self.win_pos] = a;
        self.win_pos += 1;
        if self.win_pos == w {
            self.win_pos = 0;
            self.win_full = true;
        }
        while matches!(self.peaks.back(), Some(b) if *b <= a) {
            self.peaks.pop_back();
        }
        self.peaks.push_back(a);
        if self.win_full {
            let c = self.peaks.front().copied().unwrap_or(a);
            if self.noise_floor.is_nan() || c < self.noise_floor {
                self.noise_floor = c;
                self.noise_floor_count = 1;
            } else if c == self.noise_floor {
                self.noise_floor_count += 1;
            }
        }
    }

    /// `d`: the sample in its own units, `nd`: in full-scale units, `bits`: its bit
    /// pattern (two's complement, in the width of the format).
    #[inline]
    fn update(&mut self, d: f64, nd: f64, bits: i64, mult: f64, tc_samples: u64) {
        if d.is_nan() {
            self.nb_nans += 1;
        } else if d.is_infinite() {
            self.nb_infs += 1;
        } else if d != 0.0 && d.abs() < f32::MIN_POSITIVE as f64 {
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
        self.sigma_x += nd;
        self.sigma_x2 += nd * nd;
        self.avg_sigma_x2 = self.avg_sigma_x2 * mult + (1.0 - mult) * nd * nd;
        if !self.last.is_nan() {
            let diff = (d - self.last).abs();
            self.min_diff = self.min_diff.min(diff);
            self.max_diff = self.max_diff.max(diff);
            self.diff1_sum += diff;
            self.diff1_sum_x2 += diff * diff;
        }
        self.last = d;
        self.mask |= bits as u64;
        self.imask &= bits as u64;
        self.amask |= bits.wrapping_abs() as u64;
        let bin = ((nd.abs() * (ASTATS_BINS - 1) as f64).round_ties_even() as usize).min(ASTATS_BINS - 1);
        self.hist[bin] = self.hist[bin].saturating_add(1);
        self.noise_update(a);
        if self.nb_samples >= tc_samples {
            self.max_sigma_x2 = self.max_sigma_x2.max(self.avg_sigma_x2);
            self.min_sigma_x2 = self.min_sigma_x2.min(self.avg_sigma_x2);
        }
        self.nb_samples += 1;
    }

    /// The squared lengths of the runs at the extremes. A run that is still open at
    /// the end of the stream is not counted (ffmpeg reports `-inf` for a constant).
    fn closed_runs(&self) -> (f64, f64) {
        (self.min_runs, self.max_runs)
    }

    pub fn dc_offset(&self) -> f64 {
        self.sigma_x / self.nb_samples.max(1) as f64
    }
    /// The peak in sample units.
    pub fn peak(&self) -> f64 {
        (-self.min).max(self.max)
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
    /// Peak over RMS, both in full-scale units (`scale` = full scale in sample units).
    pub fn crest_factor(&self, scale: f64) -> f64 {
        if self.sigma_x2 != 0.0 {
            self.peak() / scale / (self.sigma_x2 / self.nb_samples as f64).sqrt()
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
    /// Entropy of the level histogram, 0 (one level) to 1.
    pub fn entropy(&self) -> f64 {
        let n = self.nb_samples as f64;
        let mut e = 0.0;
        for &c in &self.hist {
            if c != 0 {
                let p = c as f64 / n;
                e += p * p.log2();
            }
        }
        -e / (ASTATS_BINS as f64).log2()
    }
}

/// The four `Bit depth` figures from the OR / AND / magnitude-OR masks of `width` bits.
fn bit_depths(mask: u64, imask: u64, amask: u64, width: u32) -> [u32; 4] {
    let keep = if width >= 64 { !0u64 } else { (1u64 << width) - 1 };
    let varying = (mask ^ imask) & keep;
    [
        (amask & keep).count_ones(),
        (mask & keep).count_ones(),
        if varying == 0 { 0 } else { width - varying.trailing_zeros() },
        varying.count_ones(),
    ]
}

/// `printf("%f")` with C's spelling of the non-finite values.
fn f6(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 { "inf" } else { "-inf" }.to_string()
    } else {
        format!("{v:.6}")
    }
}

/// The measurements of `astats` (`measure_perchannel` / `measure_overall` flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measure(pub u32);

const MEASURES: [&str; 26] = [
    "DC_offset",
    "Min_level",
    "Max_level",
    "Min_difference",
    "Max_difference",
    "Mean_difference",
    "RMS_difference",
    "Peak_level",
    "RMS_level",
    "RMS_peak",
    "RMS_trough",
    "Crest_factor",
    "Flat_factor",
    "Peak_count",
    "Bit_depth",
    "Dynamic_range",
    "Zero_crossings",
    "Zero_crossings_rate",
    "Noise_floor",
    "Noise_floor_count",
    "Number_of_samples",
    "Number_of_NaNs",
    "Number_of_Infs",
    "Number_of_denormals",
    "Entropy",
    "Abs_Peak_count",
];

impl Measure {
    pub const ALL: Measure = Measure(u32::MAX);
    fn has(self, name: &str) -> bool {
        MEASURES.iter().position(|m| *m == name).is_some_and(|i| self.0 & (1 << i) != 0)
    }
    /// Parse a flags value: names joined with `+`, a `-` removes.
    pub fn parse(s: &str) -> Result<Measure> {
        let mut v = 0u32;
        let mut rest = s.trim();
        let mut first = true;
        while !rest.is_empty() {
            let (neg, body) = match rest.as_bytes()[0] {
                b'+' => (false, &rest[1..]),
                b'-' => (true, &rest[1..]),
                _ if first => (false, rest),
                _ => return Err(Error::arg(format!("astats: cannot parse measure flags '{s}'"))),
            };
            first = false;
            let end = body.find(['+', '-']).unwrap_or(body.len());
            let name = &body[..end];
            let bits = match name {
                "all" => u32::MAX,
                "none" => 0,
                n => match MEASURES.iter().position(|m| *m == n) {
                    Some(i) => 1 << i,
                    None => return Err(Error::arg(format!("astats: unknown measure '{n}'"))),
                },
            };
            if neg {
                v &= !bits;
            } else {
                v |= bits;
            }
            rest = &body[end..];
        }
        Ok(Measure(v))
    }
}

/// Time-domain statistics of an audio stream (per channel and overall), following the
/// definitions of ffmpeg's `astats` / SoX `stats`.
#[derive(Clone, Debug)]
pub struct AStats {
    pub channels: Vec<ChannelStats>,
    mult: f64,
    tc_samples: u64,
    /// Full scale in sample units (1 for floating point).
    scale: f64,
    /// Width of a sample's bit pattern.
    width: u32,
    float: bool,
    pub per_channel: Measure,
    pub overall: Measure,
}

impl AStats {
    /// `length` is the RMS window time constant in seconds. The statistics are those
    /// of floating point samples until [`AStats::set_format`] says otherwise.
    pub fn new(rate: u32, channels: usize, length: f64) -> AStats {
        let tc = length * rate as f64;
        let tc_samples = (tc + 0.5).floor().max(0.0) as u64;
        AStats {
            channels: vec![ChannelStats::new(tc_samples as usize); channels],
            mult: if tc > 0.0 { (-1.0 / tc).exp() } else { 0.0 },
            tc_samples,
            scale: 1.0,
            width: 32,
            float: true,
            per_channel: Measure::ALL,
            overall: Measure::ALL,
        }
    }
    pub fn set_format(&mut self, fmt: SampleFormat) {
        (self.scale, self.width, self.float) = match fmt {
            SampleFormat::S16 | SampleFormat::U8 => (i16::MAX as f64, 16, false),
            SampleFormat::S32 => (i32::MAX as f64, 32, false),
            SampleFormat::F64 => (1.0, 64, true),
            _ => (1.0, 32, true),
        };
    }
    pub fn reset(&mut self) {
        let w = self.tc_samples as usize;
        for c in self.channels.iter_mut() {
            // the sign of the last sample survives: a crossing at the boundary counts
            let sign = c.last_non_zero;
            *c = ChannelStats::new(w);
            c.last_non_zero = sign;
        }
    }
    /// Add float samples.
    pub fn add(&mut self, ch: &[Vec<f32>]) {
        let (m, tc) = (self.mult, self.tc_samples);
        for (st, x) in self.channels.iter_mut().zip(ch) {
            for &v in x {
                let d = v as f64;
                let bits = (d * 2147483648.0).round_ties_even() as i64 as i32 as i64;
                st.update(d, d, bits, m, tc);
            }
        }
    }
    /// Add the samples of a frame in their own format (see [`AStats::set_format`]).
    pub fn add_data(&mut self, data: &AudioData) {
        let (m, tc, scale) = (self.mult, self.tc_samples, self.scale);
        match data {
            AudioData::F32(ch) => self.add(ch),
            AudioData::F64(ch) => {
                for (st, x) in self.channels.iter_mut().zip(ch) {
                    for &d in x {
                        st.update(d, d, (d * 9223372036854775808.0).round_ties_even() as i64, m, tc);
                    }
                }
            }
            AudioData::S16(ch) => {
                for (st, x) in self.channels.iter_mut().zip(ch) {
                    for &v in x {
                        st.update(v as f64, v as f64 / scale, v as i64, m, tc);
                    }
                }
            }
            AudioData::S32(ch) => {
                for (st, x) in self.channels.iter_mut().zip(ch) {
                    for &v in x {
                        st.update(v as f64, v as f64 / scale, v as i64, m, tc);
                    }
                }
            }
            AudioData::U8(ch) => {
                for (st, x) in self.channels.iter_mut().zip(ch) {
                    for &v in x {
                        let v = ((v as i16) - 128) << 8;
                        st.update(v as f64, v as f64 / scale, v as i64, m, tc);
                    }
                }
            }
        }
    }

    /// Every measurement as `(channel block, name, value)`: block `Some(n)` for
    /// channel `n` (from 1), `None` for the overall block. `meta` selects the form of
    /// the frame metadata (underscored names, everything as a number).
    fn entries(&self, meta: bool) -> Vec<(Option<usize>, String, String)> {
        let mut out: Vec<(Option<usize>, String, String)> = Vec::new();
        let nch = self.channels.len();
        let scale = self.scale;
        let db = |v: f64| lin_to_db(v / scale);
        let (mut min, mut max) = (f64::MAX, -f64::MAX);
        let (mut min_diff, mut max_diff) = (f64::MAX, 0.0f64);
        let (mut diff1, mut diff1_x2, mut sigma_x2) = (0.0, 0.0, 0.0);
        let mut max_sigma_x = 0.0f64;
        let (mut min_s2, mut max_s2) = (2.0f64, 0.0f64);
        let (mut min_runs, mut max_runs) = (0.0, 0.0);
        let (mut min_count, mut max_count, mut abs_count) = (0u64, 0u64, 0u64);
        let (mut nb, mut nans, mut infs, mut den) = (0u64, 0u64, 0u64, 0u64);
        let (mut mask, mut imask, mut amask) = (0u64, !0u64, 0u64);
        let (mut noise, mut noise_count, mut entropy) = (f64::NAN, 0u64, 0.0);
        let name = |s: &str| if meta { s.replace(' ', "_") } else { s.to_string() };
        let count = |v: u64| if meta { f6(v as f64) } else { v.to_string() };
        for (i, p) in self.channels.iter().enumerate() {
            if p.nb_samples == 0 {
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
            mask |= p.mask;
            imask &= p.imask;
            amask |= p.amask;
            if noise.is_nan() || p.noise_floor > noise {
                noise = p.noise_floor;
            }
            noise_count += p.noise_floor_count;
            let ent = p.entropy();
            entropy += ent;
            if p.sigma_x.abs() > max_sigma_x.abs() {
                max_sigma_x = p.sigma_x;
            }
            let c = Some(i + 1);
            let m = self.per_channel;
            let mut put = |flag: &str, label: &str, v: String| {
                if m.has(flag) {
                    out.push((c, label.to_string(), v));
                }
            };
            put("DC_offset", &name("DC offset"), f6(p.dc_offset()));
            put("Min_level", &name("Min level"), f6(p.min));
            put("Max_level", &name("Max level"), f6(p.max));
            put("Min_difference", &name("Min difference"), f6(p.min_diff));
            put("Max_difference", &name("Max difference"), f6(p.max_diff));
            put("Mean_difference", &name("Mean difference"), f6(p.mean_difference()));
            put("RMS_difference", &name("RMS difference"), f6(p.rms_difference()));
            put("Peak_level", if meta { "Peak_level" } else { "Peak level dB" }, f6(db(p.peak())));
            put("RMS_level", if meta { "RMS_level" } else { "RMS level dB" }, f6(p.rms_db()));
            put("RMS_peak", if meta { "RMS_peak" } else { "RMS peak dB" }, f6(p.rms_peak_db()));
            if meta || p.min_sigma_x2 != 1.0 {
                put("RMS_trough", if meta { "RMS_trough" } else { "RMS through dB" }, f6(p.rms_trough_db()));
            }
            // (the metadata value divides the peak in sample units by the full-scale RMS)
            put("Crest_factor", &name("Crest factor"), f6(p.crest_factor(if meta { 1.0 } else { scale })));
            put("Flat_factor", &name("Flat factor"), f6(p.flat_factor()));
            if meta {
                // (the per-channel metadata value is the count of the absolute peak)
                put("Peak_count", "Peak_count", count(p.abs_peak_count));
            } else {
                put("Peak_count", "Peak count", count(p.peak_count()));
                put("Abs_Peak_count", "Abs Peak count", count(p.abs_peak_count));
            }
            put("Noise_floor", if meta { "Noise_floor" } else { "Noise floor dB" }, f6(db(p.noise_floor)));
            put("Noise_floor_count", &name("Noise floor count"), count(p.noise_floor_count));
            put("Entropy", "Entropy", f6(ent));
            let d = bit_depths(p.mask, p.imask, p.amask, self.width);
            if meta {
                for (k, v) in ["Bit_depth", "Bit_depth2", "Bit_depth3", "Bit_depth4"].iter().zip(d) {
                    put("Bit_depth", k, f6(v as f64));
                }
            } else {
                put("Bit_depth", "Bit depth", format!("{}/{}/{}/{}", d[0], d[1], d[2], d[3]));
            }
            put("Dynamic_range", &name("Dynamic range"), f6(p.dynamic_range()));
            put("Zero_crossings", &name("Zero crossings"), count(p.zero_runs));
            put("Zero_crossings_rate", &name("Zero crossings rate"), f6(p.zero_crossings_rate()));
            if self.float {
                // (these three keep their spaces in the metadata keys)
                put("Number_of_NaNs", "Number of NaNs", count(p.nb_nans));
                put("Number_of_Infs", "Number of Infs", count(p.nb_infs));
                put("Number_of_denormals", "Number of denormals", count(p.nb_denormals));
            }
        }
        if nb == 0 {
            return out;
        }
        let per = nb as f64 / nch as f64;
        let m = self.overall;
        // (in the metadata the last three are not under `Overall`: block 0 marks that)
        let tail = if meta { Some(0) } else { None };
        let mut put = |block: Option<usize>, flag: &str, label: &str, v: String| {
            if m.has(flag) {
                out.push((block, label.to_string(), v));
            }
        };
        put(None, "DC_offset", &name("DC offset"), f6(max_sigma_x / per));
        put(None, "Min_level", &name("Min level"), f6(min));
        put(None, "Max_level", &name("Max level"), f6(max));
        put(None, "Min_difference", &name("Min difference"), f6(min_diff));
        put(None, "Max_difference", &name("Max difference"), f6(max_diff));
        put(None, "Mean_difference", &name("Mean difference"), f6(diff1 / (nb as f64 - nch as f64)));
        put(None, "RMS_difference", &name("RMS difference"), f6((diff1_x2 / (nb as f64 - nch as f64)).sqrt()));
        put(None, "Peak_level", if meta { "Peak_level" } else { "Peak level dB" }, f6(db((-min).max(max))));
        put(
            None,
            "RMS_level",
            if meta { "RMS_level" } else { "RMS level dB" },
            f6(lin_to_db((sigma_x2 / nb as f64).sqrt())),
        );
        put(None, "RMS_peak", if meta { "RMS_peak" } else { "RMS peak dB" }, f6(lin_to_db(max_s2.sqrt())));
        if meta || min_s2 != 1.0 {
            put(None, "RMS_trough", if meta { "RMS_trough" } else { "RMS through dB" }, f6(lin_to_db(min_s2.sqrt())));
        }
        put(
            None,
            "Flat_factor",
            &name("Flat factor"),
            f6(lin_to_db((min_runs + max_runs) / (min_count + max_count) as f64)),
        );
        put(None, "Peak_count", &name("Peak count"), f6((min_count + max_count) as f64 / nch as f64));
        put(None, "Abs_Peak_count", &name("Abs Peak count"), f6(abs_count as f64 / nch as f64));
        put(None, "Noise_floor", if meta { "Noise_floor" } else { "Noise floor dB" }, f6(db(noise)));
        put(None, "Noise_floor_count", &name("Noise floor count"), f6(noise_count as f64 / nch as f64));
        put(None, "Entropy", "Entropy", f6(entropy / nch as f64));
        let d = bit_depths(mask, imask, amask, self.width);
        if meta {
            for (k, v) in ["Bit_depth", "Bit_depth2", "Bit_depth3", "Bit_depth4"].iter().zip(d) {
                put(None, "Bit_depth", k, f6(v as f64));
            }
        } else {
            put(None, "Bit_depth", "Bit depth", format!("{}/{}/{}/{}", d[0], d[1], d[2], d[3]));
        }
        put(None, "Number_of_samples", &name("Number of samples"), count(nb / nch as u64));
        if self.float {
            put(tail, "Number_of_NaNs", "Number of NaNs", f6(nans as f64 / nch as f64));
            put(tail, "Number_of_Infs", "Number of Infs", f6(infs as f64 / nch as f64));
            put(tail, "Number_of_denormals", "Number of denormals", f6(den as f64 / nch as f64));
        }
        out
    }

    /// The report lines (without log prefix) in ffmpeg's layout.
    pub fn report(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut block = Some(0);
        for (c, k, v) in self.entries(false) {
            if c != block {
                block = c;
                out.push(match c {
                    Some(n) => format!("Channel: {n}"),
                    None => "Overall".to_string(),
                });
            }
            out.push(format!("{k}: {v}"));
        }
        out
    }

    /// The frame metadata (`lavfi.astats.<channel>.<name>` ...) in ffmpeg's order.
    pub fn metadata(&self) -> Vec<(String, String)> {
        self.entries(true)
            .into_iter()
            .map(|(c, k, v)| {
                let key = match c {
                    Some(0) => format!("lavfi.astats.{k}"),
                    Some(n) => format!("lavfi.astats.{n}.{k}"),
                    None => format!("lavfi.astats.Overall.{k}"),
                };
                (key, v)
            })
            .collect()
    }
}

struct AStatsFilter {
    length: f64,
    reset: u64,
    metadata: bool,
    per_channel: Measure,
    overall: Measure,
    frames: u64,
    rate: u32,
    nch: usize,
    stats: Option<AStats>,
}

impl FrameDsp for AStatsFilter {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.rate = rate;
        self.nch = channels;
        Ok(())
    }
    fn wants_source_frames(&self) -> bool {
        self.metadata || self.reset > 0
    }
    fn run(&mut self, a: &mut AudioFrame, _ctx: &Ctx) {
        let s = self.stats.get_or_insert_with(|| {
            let mut s = AStats::new(self.rate, self.nch, self.length);
            s.set_format(a.data.format());
            s.per_channel = self.per_channel;
            s.overall = self.overall;
            s
        });
        if self.reset > 0 {
            if self.frames >= self.reset {
                s.reset();
                self.frames = 0;
            }
            self.frames += 1;
        }
        s.add_data(&a.data);
        if self.metadata {
            for (k, v) in s.metadata() {
                fffmpeg_core::frame::meta_set(&mut a.metadata, &k, v);
            }
        }
    }
    fn finish(&mut self) {
        if let Some(s) = &self.stats {
            flog::info("astats", &s.report().join("\n"));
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
    noise: f64,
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
            noise,
            channels,
            mono,
            notify: min_frames * if mono { 1 } else { channels as u64 },
            null: vec![0; groups],
            start: vec![None; groups],
            pos: 0,
            events: Vec::new(),
        }
    }

    /// Feed samples of any type; they are compared with the noise level as doubles
    /// (pass the level in the units of the samples: ffmpeg scales it by the full
    /// scale of an integer format).
    pub fn feed<T: Copy + Into<f64>>(&mut self, ch: &[Vec<T>]) {
        let n = ch.first().map_or(0, |c| c.len());
        let noise = self.noise;
        let per_frame = if self.mono { 1 } else { self.channels as u64 };
        for i in 0..n {
            let frame = self.pos + i as i64;
            for (c, x) in ch.iter().enumerate().take(self.channels) {
                let g = if self.mono { c } else { 0 };
                let v: f64 = x[i].into();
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
    channels: usize,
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

impl SilenceEvent {
    /// The per-frame metadata ffmpeg sets for this event: `(key, value)` pairs.
    pub fn metadata(&self, base: i64, rate: u32) -> Vec<(String, String)> {
        let rate = rate.max(1) as f64;
        let key = |name: &str, channel: Option<usize>| match channel {
            Some(c) => format!("lavfi.{name}.{}", c + 1),
            None => format!("lavfi.{name}"),
        };
        match *self {
            SilenceEvent::Start { channel, at } => {
                vec![(key("silence_start", channel), fmt_ts((base + at) as f64 / rate))]
            }
            SilenceEvent::End { channel, start, at } => vec![
                (key("silence_end", channel), fmt_ts((base + at) as f64 / rate)),
                (key("silence_duration", channel), fmt_ts((at - start) as f64 / rate)),
            ],
        }
    }
}

impl SilenceDetect {
    /// Log the new events and, when there is a frame, set its metadata.
    fn report(&mut self, mut meta: Option<&mut Option<Box<fffmpeg_core::Metadata>>>) {
        let Some(d) = &mut self.det else { return };
        let base = self.base.unwrap_or(0);
        for e in d.take_events() {
            if let Some(m) = meta.as_deref_mut() {
                for (k, v) in e.metadata(base, self.rate) {
                    fffmpeg_core::frame::meta_set(m, &k, v);
                }
            }
            flog::info("silencedetect", &e.line(base, self.rate));
        }
    }
}

impl FrameDsp for SilenceDetect {
    /// The events are attached to the frame they are found in, so the frames must be
    /// ffmpeg's.
    fn wants_source_frames(&self) -> bool {
        true
    }
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.rate = rate;
        self.channels = channels;
        Ok(())
    }
    fn run(&mut self, a: &mut AudioFrame, ctx: &Ctx) {
        if self.base.is_none() {
            let p = ctx.pts.map(|p| rescale(p, ctx.tb, Rational::new(1, self.rate.max(1) as i64))).unwrap_or(ctx.pos);
            self.base = Some(p - ctx.pos);
        }
        if self.det.is_none() {
            // ffmpeg compares in the sample format of the stream, with the noise
            // level scaled to the full scale of an integer format
            let noise = match a.data.format() {
                SampleFormat::S16 => self.noise * i16::MAX as f64,
                SampleFormat::S32 => self.noise * i32::MAX as f64,
                _ => self.noise,
            };
            let min = (self.duration * self.rate as f64).round().max(0.0) as u64;
            self.det = Some(SilenceDetector::new(self.channels, noise, min.max(1), self.mono));
        }
        if let Some(d) = &mut self.det {
            match &a.data {
                AudioData::S16(ch) => d.feed(ch),
                AudioData::S32(ch) => d.feed(ch),
                AudioData::F32(ch) => d.feed(ch),
                AudioData::F64(ch) => d.feed(ch),
                AudioData::U8(_) => {}
            }
        }
        self.report(Some(&mut a.metadata));
    }
    fn finish(&mut self) {
        if let Some(d) = &mut self.det {
            d.finish();
        }
        self.report(None);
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
    native(VolumeDetect { stats: VolumeStats::new(), announced: false })
}

fn make_astats(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let measure = |keys: &[&str]| match o.raw(keys) {
        Some(v) => Measure::parse(&v),
        None => Ok(Measure::ALL),
    };
    native(AStatsFilter {
        length: o.num_in(&["length"], 0.05, 0.0, 10.0)?,
        reset: o.int_in(&["reset"], 0, 0, i32::MAX as i64)? as u64,
        metadata: o.flag(&["metadata"], false),
        per_channel: measure(&["measure_perchannel"])?,
        overall: measure(&["measure_overall"])?,
        frames: 0,
        rate: 0,
        nch: 0,
        stats: None,
    })
}

fn make_silencedetect(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let noise = o.num(&["noise", "n"], 0.001)?;
    if !(noise >= 0.0) {
        return Err(Error::arg("silencedetect: noise tolerance must not be negative"));
    }
    native(SilenceDetect {
        noise,
        duration: o.secs(&["duration", "d"])?.unwrap_or(2.0).max(0.0),
        mono: o.flag(&["mono", "m"], false),
        det: None,
        rate: 0,
        channels: 0,
        base: None,
    })
}

// ---------------------------------------------------------------------------------------
// ashowinfo
// ---------------------------------------------------------------------------------------

#[derive(Default)]
struct AShowInfo {
    n: u64,
}

/// Adler-32 the way ffmpeg's log filters start it: with zero.
fn adler32(mut sum: (u32, u32), bytes: impl Iterator<Item = u8>) -> (u32, u32) {
    for v in bytes {
        sum.0 = (sum.0 + v as u32) % 65521;
        sum.1 = (sum.1 + sum.0) % 65521;
    }
    sum
}

/// The bytes of a frame, plane by plane; interleaved samples are one plane.
fn sample_bytes(data: &AudioData, planar: bool) -> Vec<Vec<u8>> {
    fn lay<const N: usize, T: Copy>(ch: &[Vec<T>], planar: bool, bytes: impl Fn(T) -> [u8; N]) -> Vec<Vec<u8>> {
        if planar {
            return ch.iter().map(|c| c.iter().flat_map(|v| bytes(*v)).collect()).collect();
        }
        let n = ch.iter().map(|c| c.len()).min().unwrap_or(0);
        vec![(0..n).flat_map(|i| ch.iter().map(move |c| c[i])).flat_map(bytes).collect()]
    }
    match data {
        AudioData::U8(c) => lay(c, planar, |v| [v]),
        AudioData::S16(c) => lay(c, planar, i16::to_le_bytes),
        AudioData::S32(c) => lay(c, planar, i32::to_le_bytes),
        AudioData::F32(c) => lay(c, planar, f32::to_le_bytes),
        AudioData::F64(c) => lay(c, planar, f64::to_le_bytes),
    }
}

impl FrameDsp for AShowInfo {
    fn wants_source_frames(&self) -> bool {
        true
    }
    fn run(&mut self, a: &mut AudioFrame, _ctx: &Ctx) {
        use fffmpeg_core::sample::{channel_layout_name, channel_mask_layout_name};
        let planar = a.planar_float && matches!(a.data, AudioData::F32(_));
        let planes = sample_bytes(&a.data, planar);
        let word = |s: (u32, u32)| format!("{:08X}", s.1 << 16 | s.0);
        let all = planes.iter().fold((0, 0), |sum, p| adler32(sum, p.iter().copied()));
        let each: String = planes.iter().map(|p| word(adler32((0, 0), p.iter().copied())) + " ").collect();
        let layout = match a.channel_mask {
            0 => channel_layout_name(a.channels() as u16),
            m => channel_mask_layout_name(m),
        };
        let (pts, time) = match a.pts {
            Some(t) => (t.to_string(), fmt_ts(t as f64 * a.time_base.as_f64())),
            None => ("NOPTS".into(), "NOPTS".into()),
        };
        flog::info(
            "ashowinfo",
            &format!(
                "n:{} pts:{pts} pts_time:{time} fmt:{}{} channels:{} chlayout:{layout} rate:{} nb_samples:{} checksum:{} plane_checksums: [ {each}]",
                self.n,
                a.data.format().name(),
                if planar { "p" } else { "" },
                a.channels(),
                a.sample_rate,
                a.samples(),
                word(all),
            ),
        );
        self.n += 1;
    }
}

pub fn register(reg: &mut Registry) {
    let what = "Show textual information for each audio frame.";
    reg.add_filter(desc("ashowinfo", what, "A->A", &[], |_| native(AShowInfo::default())));
    reg.add_filter(desc("volumedetect", "Detect audio volume (report on stderr)", "A->A", &[], make_volumedetect));
    reg.add_filter(desc(
        "astats",
        "Time domain statistics about the audio (report on stderr)",
        "A->A",
        &["length", "metadata", "reset", "measure_perchannel", "measure_overall"],
        make_astats,
    ));
    reg.add_filter(desc(
        "silencedetect",
        "Detect silence (report on stderr)",
        "A->A",
        &["noise", "duration", "mono"],
        make_silencedetect,
    ));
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
        if differs_before_8("astats") {
            return;
        }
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
            if v.contains('/') {
                assert_eq!(v, &t.1, "{k}");
                continue;
            }
            let (a, b): (f64, f64) = (v.parse().unwrap(), t.1.parse().unwrap());
            assert!(a == b || (a - b).abs() <= 2e-6 * b.abs().max(1.0), "{k}: ours {v}, ffmpeg {}", t.1);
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
        assert!((lin_to_db(c.peak()) + 6.0206).abs() < 1e-3);
        assert!((c.rms_db() + 9.0309).abs() < 1e-3);
        assert!((c.crest_factor(1.0) - 2f64.sqrt()).abs() < 1e-3);
        assert!(c.dc_offset().abs() < 1e-6);
        assert_eq!(c.nb_samples, 48000);
        assert!((1999..=2001).contains(&c.zero_runs), "{}", c.zero_runs);
        // a clipped square wave is "flat"
        let sq: Vec<f32> = (0..4800).map(|i| if (i / 100) % 2 == 0 { 0.7 } else { -0.7 }).collect();
        let mut s = AStats::new(rate, 1, 0.05);
        s.add(&[sq]);
        // (47 closed runs of 100; the one still open at the end is not counted, as in ffmpeg)
        assert!((s.channels[0].flat_factor() - 39.817132).abs() < 1e-6, "{}", s.channels[0].flat_factor());
        assert_eq!(s.channels[0].peak_count(), 4800);
        // NaN / Inf are counted (and, as in ffmpeg, take part in the sums)
        let mut s = AStats::new(rate, 1, 0.05);
        s.add(&[vec![0.1, f32::NAN, f32::INFINITY, -0.2]]);
        assert_eq!((s.channels[0].nb_nans, s.channels[0].nb_infs, s.channels[0].nb_samples), (1, 1, 4));
        assert!(s.report().iter().any(|l| l == "Number of NaNs: 1"));
        assert!(s.report().iter().any(|l| l == "DC offset: nan"));
        // reset option: statistics restart every N frames
        let mut f = AStatsFilter {
            length: 0.05,
            reset: 1,
            metadata: false,
            per_channel: Measure::ALL,
            overall: Measure::ALL,
            frames: 0,
            rate: 0,
            nch: 0,
            stats: None,
        };
        f.setup(rate, 1).unwrap();
        let ctx = Ctx { rate, pos: 0, t: 0.0, pts: None, tb: Rational::new(1, rate as i64) };
        f.run(&mut AudioFrame::new(AudioData::F32(vec![vec![0.9; 10]]), rate), &ctx);
        f.run(&mut AudioFrame::new(AudioData::F32(vec![vec![0.1; 10]]), rate), &ctx);
        assert!((f.stats.as_ref().unwrap().channels[0].max - 0.1).abs() < 1e-7);
    }

    /// The statistics ffmpeg 8 added, on 16-bit samples: values observed on ffmpeg.
    #[test]
    fn astats_integer_statistics() {
        let stats = |x: &[i16], rate: u32| {
            let mut s = AStats::new(rate, 1, 0.01);
            s.set_format(SampleFormat::S16);
            s.add_data(&AudioData::S16(vec![x.to_vec()]));
            s
        };
        let line = |s: &AStats, key: &str| {
            let r = s.report();
            let l = r.iter().find(|l| l.starts_with(key)).unwrap_or_else(|| panic!("no {key}"));
            l[key.len() + 2..].to_string()
        };
        // levels in sample units, dB against 32767
        let x: Vec<i16> = [16384, -3, 5].repeat(10);
        let s = stats(&x, 1000);
        assert_eq!(line(&s, "DC offset"), "0.166692");
        assert_eq!(line(&s, "Min level"), "-3.000000");
        assert_eq!(line(&s, "Max difference"), "16387.000000");
        assert_eq!(line(&s, "Peak level dB"), "-6.020335");
        assert_eq!(line(&s, "RMS level dB"), "-10.791547");
        assert_eq!(line(&s, "Crest factor"), "1.732051");
        assert_eq!(line(&s, "Noise floor dB"), "-80.766309");
        assert_eq!(line(&s, "Noise floor count"), "7");
        assert_eq!(line(&s, "Entropy"), "0.070638");
        assert_eq!(line(&s, "Bit depth"), "4/15/16/15");
        assert_eq!(line(&s, "Dynamic range"), "80.766574");
        assert!(!s.report().iter().any(|l| l.starts_with("Number of NaNs")));
        // bit depth: magnitude bits / used bits / span above the lowest varying bit / varying bits
        for (x, want) in [
            (vec![100i16, -100], "3/14/13/13"),
            (vec![1000, 1000], "6/6/0/0"),
            (vec![5, 7, -3], "3/16/15/14"),
            (vec![-1, -2, -4], "3/16/16/2"),
            (vec![0x7f00, 0x0100], "7/7/7/6"),
            (vec![-32768, 32767, 1], "16/16/16/16"),
        ] {
            assert_eq!(line(&stats(&x.repeat(20), 1000), "Bit depth"), want, "{x:?}");
        }
        // the noise floor: lowest windowed peak, with ffmpeg's way of forgetting levels
        let nf = |x: &[i16]| {
            let s = stats(x, 1000);
            (s.channels[0].noise_floor, s.channels[0].noise_floor_count)
        };
        let with = |head: &[i16], tail: &[i16]| [head, tail].concat();
        assert_eq!(nf(&[100; 14]), (100.0, 5));
        assert_eq!(nf(&with(&[100; 15], &with(&[10], &[100; 14]))), (10.0, 1));
        assert_eq!(nf(&[100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]), (60.0, 2));
        assert_eq!(nf(&with(&[40, 30, 20, 30, 9, 8, 7, 6, 5, 4], &[0, 0, 0, 0])), (9.0, 3));
        assert_eq!(nf(&with(&[90, 20, 30, 40, 50, 60, 70, 80, 85, 5], &[1; 9])), (5.0, 1));
        assert_eq!(nf(&with(&[90, 20, 30, 40, 50, 60, 70, 80, 90, 5], &[1])), (1.0, 1));
        assert!(nf(&[5; 9]).0.is_nan());
        // metadata keys, in ffmpeg's order
        let keys: Vec<String> = s.metadata().into_iter().map(|(k, _)| k).collect();
        let want = [
            "1.DC_offset",
            "1.Min_level",
            "1.Max_level",
            "1.Min_difference",
            "1.Max_difference",
            "1.Mean_difference",
            "1.RMS_difference",
            "1.Peak_level",
            "1.RMS_level",
            "1.RMS_peak",
            "1.RMS_trough",
            "1.Crest_factor",
            "1.Flat_factor",
            "1.Peak_count",
            "1.Noise_floor",
            "1.Noise_floor_count",
            "1.Entropy",
            "1.Bit_depth",
            "1.Bit_depth2",
            "1.Bit_depth3",
            "1.Bit_depth4",
            "1.Dynamic_range",
            "1.Zero_crossings",
            "1.Zero_crossings_rate",
            "Overall.DC_offset",
            "Overall.Min_level",
            "Overall.Max_level",
            "Overall.Min_difference",
            "Overall.Max_difference",
            "Overall.Mean_difference",
            "Overall.RMS_difference",
            "Overall.Peak_level",
            "Overall.RMS_level",
            "Overall.RMS_peak",
            "Overall.RMS_trough",
            "Overall.Flat_factor",
            "Overall.Peak_count",
            "Overall.Abs_Peak_count",
            "Overall.Noise_floor",
            "Overall.Noise_floor_count",
            "Overall.Entropy",
            "Overall.Bit_depth",
            "Overall.Bit_depth2",
            "Overall.Bit_depth3",
            "Overall.Bit_depth4",
            "Overall.Number_of_samples",
        ];
        assert_eq!(keys, want.iter().map(|k| format!("lavfi.astats.{k}")).collect::<Vec<_>>());
        // float streams add the NaN / Inf / denormal counts, the overall ones without `Overall`
        let mut f = AStats::new(1000, 1, 0.01);
        f.add(&[vec![0.75, 0.1].repeat(10)]);
        assert_eq!(line(&f, "Bit depth"), "15/15/28/15");
        let keys: Vec<String> = f.metadata().into_iter().map(|(k, _)| k).collect();
        assert!(keys.contains(&"lavfi.astats.1.Number of NaNs".to_string()));
        assert_eq!(keys.last().unwrap(), "lavfi.astats.Number of denormals");
        // measure flags
        assert_eq!(Measure::parse("none").unwrap(), Measure(0));
        assert!(Measure::parse("Peak_level+RMS_level").unwrap().has("RMS_level"));
        assert!(!Measure::parse("all-Entropy").unwrap().has("Entropy"));
        assert!(Measure::parse("Loudness").is_err());
    }

    #[test]
    fn silencedetect_matches_ffmpeg() {
        if differs_before_8("silencedetect") {
            return;
        }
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
        // volumedetect works on 16-bit integers, and hands those on (as ffmpeg's does)
        let r = run("volumedetect", "", rate, &input, Chunk::Whole);
        for (a, b) in r.planes.iter().zip(&input) {
            assert!(max_abs_diff(a, b) <= 1.0 / 32768.0);
        }
        for (n, a) in [("astats", ""), ("astats", "length=0.5:reset=2:metadata=1"), ("silencedetect", "n=0.1:d=0.01")] {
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
