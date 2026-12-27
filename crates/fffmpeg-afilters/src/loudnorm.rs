//! `loudnorm`: EBU R128 loudness normalisation that reproduces ffmpeg's filter.
//!
//! The goal of this module is not "a" loudness normaliser but *the same result as
//! ffmpeg's `loudnorm`*: the same samples and the same reported statistics, so that
//! loudness measurements validated against ffmpeg stay valid. It is an independent
//! implementation of the behaviour of ffmpeg's filter (and of the libebur128-derived
//! meter it uses), including the parts of that behaviour that look accidental:
//!
//! * **Rate.** Unless the two-pass *linear* mode applies, the filter works at 192 kHz:
//!   other input is resampled first and the output **is 192 kHz** (use `-ar` or
//!   `aresample` after it, as with ffmpeg). Linear mode works at the input rate.
//! * **Meter.** K-weighting as one 4th-order section designed for the sample rate,
//!   400 ms blocks every 100 ms, loudness histograms with 0.1 LU bins (gating and range
//!   are computed from bin centres), short-term blocks for the range once per second,
//!   channel weights chosen by channel *count* (3 → L R C, 4 → L R Ls Rs, 5 → L R C Ls
//!   Rs, 6 and more → L R C LFE Ls Rs, the rest ignored). "True peak" is the sample
//!   peak (at 192 kHz in dynamic mode).
//! * **Dynamic mode.** A first frame of 3 s, then 100 ms frames; one gain per frame
//!   from the short-term and integrated loudness, smoothed by a 21 tap Gaussian
//!   (σ = 3.5) over a ring of 30 gains and interpolated linearly inside a frame; a
//!   look-ahead peak limiter (10 ms attack, 100 ms release, sample-peak detection with
//!   a hard clip as the last resort); the last 2.9 s leave with one constant gain and
//!   are measured a second time by the input meter.
//! * **Short input.** Less than 3 s (at 192 kHz) is scaled by one gain: towards the
//!   target loudness, limited by the peak target.
//! * **Linear mode.** With `linear=true` and all four `measured_*` options, when
//!   `measured_TP + (I − measured_I) ≤ TP` and `measured_LRA ≤ LRA`: one gain of
//!   `I − measured_I` dB; the `offset` option is not applied.
//!
//! # Exactness
//!
//! All arithmetic is IEEE double precision in the same order as the reference, sums
//! included (a 3 s energy sum is a strict left-to-right sum; see [`Meter`]). What the
//! algorithm cannot fix is the reference's C compiler: for AArch64 it contracts
//! `a * b + c` into a fused multiply-add, for x86-64 (no FMA in the baseline
//! instruction set) it cannot. [`fma`] follows the same rule at the same places. On
//! macOS/AArch64 the output is bit-identical to ffmpeg's (Homebrew build, 8.1) in
//! double precision and the reports are the same text; that is what the tests demand
//! there. On other platforms they demand agreement to 10⁻⁹ and reports within 0.01.
//!
//! Input at other rates is brought to 192 kHz by the swresample-compatible
//! [`SwrResampler`] in single precision, which is what ffmpeg's automatic conversion
//! in front of the filter does for input of up to 32 bits per sample; there the
//! bit-exactness carries over to resampled input (64-bit float input is resampled in
//! double precision by ffmpeg and differs in the last bits of single precision).
//!
//! One deliberate difference: for all-zero input shorter than 3 s ffmpeg computes
//! `0 · ∞` and emits NaN samples; this filter emits zeros.
use crate::swr::{SwrConfig, SwrResampler};
use crate::util::{audio_inputs, desc, into_f32, planes, pts_in_samples, Fifo, O};
use fffmpeg_core::{
    AudioData, AudioFrame, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Rational, Registry, Result,
};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Whether `a * b + c` is one fused operation (see the [module docs](self)): where
/// ffmpeg is built by clang for a CPU with fused multiply-adds, that is on Apple
/// silicon. GCC, which builds the ffmpeg of Linux distributions, does not contract in
/// ISO C mode.
const FUSED: bool = cfg!(all(target_arch = "aarch64", target_vendor = "apple"));

/// `a * b + c` the way the reference's compiler evaluates it on this architecture.
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if FUSED {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

// ---------------------------------------------------------------------------------------
// loudness histogram tables
// ---------------------------------------------------------------------------------------

const BINS: usize = 1000;

/// 0.1 LU loudness bins from −70 LUFS: bin centre energies and bin boundaries.
struct Bins {
    energy: Vec<f64>,
    bound: Vec<f64>,
    /// −10 LU as an energy factor.
    gate: f64,
    /// −20 LU as an energy factor.
    range_gate: f64,
}

fn bins() -> &'static Bins {
    static B: OnceLock<Bins> = OnceLock::new();
    B.get_or_init(|| {
        let mut bound = vec![0.0; BINS + 1];
        bound[0] = 10f64.powf((-70.0 + 0.691) / 10.0);
        let energy = (0..BINS).map(|i| 10f64.powf((i as f64 / 10.0 - 69.95 + 0.691) / 10.0)).collect();
        for (i, b) in bound.iter_mut().enumerate().skip(1) {
            *b = 10f64.powf((i as f64 / 10.0 - 70.0 + 0.691) / 10.0);
        }
        Bins { energy, bound, gate: 10f64.powf(-10.0 / 10.0), range_gate: 10f64.powf(-20.0 / 10.0) }
    })
}

impl Bins {
    /// The bin an energy `>= bound[0]` falls into (energies beyond the last bin go to it).
    fn index(&self, energy: f64) -> usize {
        let (mut lo, mut hi) = (0usize, BINS);
        loop {
            let mid = (lo + hi) / 2;
            if energy >= self.bound[mid] {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo == 1 {
                return lo;
            }
        }
    }
    /// First bin of a gate at `energy`: bins whose centre lies below it are left out.
    fn gate_start(&self, energy: f64) -> usize {
        if energy < self.bound[0] {
            return 0;
        }
        let i = self.index(energy);
        if energy > self.energy[i] {
            i + 1
        } else {
            i
        }
    }
}

#[inline]
fn energy_to_loudness(energy: f64) -> f64 {
    fma(10.0, energy.log10(), -0.691)
}

// ---------------------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------------------

/// The K-weighting filter (pre-filter and RLB high-pass multiplied out into one
/// 4th-order section) for `rate`: `(b, a)`.
fn k_coefficients(rate: f64) -> ([f64; 5], [f64; 5]) {
    let f0 = 1681.974450955533;
    let g = 3.999843853973347;
    let q = 0.7071752369554196;
    let k = (PI * f0 / rate).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = fma(k, k, 1.0 + k / q);
    let pb = [fma(k, k, vh + vb * k / q) / a0, 2.0 * fma(k, k, -vh) / a0, fma(k, k, vh - vb * k / q) / a0];
    let pa = [1.0, 2.0 * fma(k, k, -1.0) / a0, fma(k, k, 1.0 - k / q) / a0];
    let f0 = 38.13547087602444;
    let q = 0.5003270373238773;
    let k = (PI * f0 / rate).tan();
    let d = fma(k, k, 1.0 + k / q);
    let ra = [1.0, 2.0 * fma(k, k, -1.0) / d, fma(k, k, 1.0 - k / q) / d];
    // (pb0 + pb1 z + pb2 z²)(1 − 2z + z²): the products with ±1 and ±2 are exact
    let b = [pb[0], pb[0] * -2.0 + pb[1], (pb[0] + pb[1] * -2.0) + pb[2], pb[1] + pb[2] * -2.0, pb[2]];
    let a = [1.0, ra[1] + pa[1], (ra[2] + pa[1] * ra[1]) + pa[2], fma(pa[1], ra[2], pa[2] * ra[1]), pa[2] * ra[2]];
    (b, a)
}

/// One sample through the K filter (direct form II, state `v[n-1] .. v[n-4]`).
#[inline(always)]
fn k_step(b: &[f64; 5], a: &[f64; 5], v: &mut [f64; 4], x: f64) -> f64 {
    let mut v0 = fma(-a[1], v[0], x);
    v0 = fma(-a[2], v[1], v0);
    v0 = fma(-a[3], v[2], v0);
    v0 = fma(-a[4], v[3], v0);
    let mut y = fma(b[0], v0, b[1] * v[0]);
    y = fma(b[2], v[1], y);
    y = fma(b[3], v[2], y);
    y = fma(b[4], v[3], y);
    *v = [v0, v[0], v[1], v[2]];
    y
}

/// One channel's worth of K filtering: state, input and where the output goes.
struct FilterLane<'a> {
    state: &'a mut [f64; 4],
    src: &'a [f64],
    dst: &'a mut [f64],
}

/// Run `N` K filters side by side. The filters are independent recurrences, so
/// interleaving them costs nothing in accuracy and hides the latency of each chain.
fn k_filter<const N: usize>(b: &[f64; 5], a: &[f64; 5], lanes: &mut [FilterLane<'_>]) {
    assert_eq!(lanes.len(), N);
    let n = lanes[0].src.len();
    assert!(lanes.iter().all(|l| l.src.len() == n && l.dst.len() == n));
    let mut st = [[0.0f64; 4]; N];
    let mut sp = [std::ptr::null::<f64>(); N];
    let mut dp = [std::ptr::null_mut::<f64>(); N];
    for (l, lane) in lanes.iter_mut().enumerate() {
        st[l] = *lane.state;
        sp[l] = lane.src.as_ptr();
        dp[l] = lane.dst.as_mut_ptr();
    }
    for i in 0..n {
        for l in 0..N {
            // SAFETY: every lane's `src` and `dst` hold `n` samples (asserted above) and
            // the lanes borrow disjoint buffers.
            unsafe {
                *dp[l].add(i) = k_step(b, a, &mut st[l], *sp[l].add(i));
            }
        }
    }
    for (l, lane) in lanes.iter_mut().enumerate() {
        // a state that decayed into the denormal range is silence
        for v in st[l].iter_mut() {
            if v.abs() < f64::MIN_POSITIVE {
                *v = 0.0;
            }
        }
        *lane.state = st[l];
    }
}

fn k_filter_all(b: &[f64; 5], a: &[f64; 5], mut lanes: &mut [FilterLane<'_>]) {
    while !lanes.is_empty() {
        let k = match lanes.len() {
            4.. => 4,
            2 | 3 => 2,
            _ => 1,
        };
        let (head, rest) = lanes.split_at_mut(k);
        match k {
            4 => k_filter::<4>(b, a, head),
            2 => k_filter::<2>(b, a, head),
            _ => k_filter::<1>(b, a, head),
        }
        lanes = rest;
    }
}

/// `acc[l] += Σ src[l][i]²`, strictly left to right per lane, the `N` lanes interleaved.
fn fold_squares<const N: usize>(acc: &mut [f64], src: &[&[f64]]) {
    assert!(acc.len() == N && src.len() == N);
    let n = src[0].len();
    assert!(src.iter().all(|s| s.len() == n));
    let mut a = [0.0f64; N];
    let mut p = [std::ptr::null::<f64>(); N];
    for l in 0..N {
        a[l] = acc[l];
        p[l] = src[l].as_ptr();
    }
    for i in 0..n {
        for l in 0..N {
            // SAFETY: every lane holds `n` samples (asserted above).
            let x = unsafe { *p[l].add(i) };
            a[l] = fma(x, x, a[l]);
        }
    }
    acc.copy_from_slice(&a);
}

/// [`fold_squares`] for any number of equally long lanes.
fn fold_squares_all(mut acc: &mut [f64], mut src: &[&[f64]]) {
    while !acc.is_empty() {
        let k = match acc.len() {
            8.. => 8,
            4..=7 => 4,
            2 | 3 => 2,
            _ => 1,
        };
        let (a, ar) = acc.split_at_mut(k);
        let (s, sr) = src.split_at(k);
        match k {
            8 => fold_squares::<8>(a, s),
            4 => fold_squares::<4>(a, s),
            2 => fold_squares::<2>(a, s),
            _ => fold_squares::<1>(a, s),
        }
        acc = ar;
        src = sr;
    }
}

/// Lanes of [`run_jobs`]: enough independent sums to keep the adders busy.
const LANES: usize = 8;

/// One left-to-right sum of squares over a list of equally long pieces.
struct Job<'a> {
    acc: f64,
    units: Vec<&'a [f64]>,
    cursor: usize,
    /// `(n, job)`: once `n` units are summed, `job` starts from this sum.
    seeds: Vec<(usize, usize)>,
}

impl<'a> Job<'a> {
    fn new(acc: f64, units: Vec<&'a [f64]>) -> Job<'a> {
        Job { acc, units, cursor: 0, seeds: Vec::new() }
    }
}

/// Jobs that share nothing with the jobs of other groups.
#[derive(Default)]
struct Group<'a> {
    jobs: Vec<Job<'a>>,
    /// The jobs that do not wait for a seed, in starting order.
    ready: Vec<usize>,
}

impl<'a> Group<'a> {
    fn push(&mut self, job: Job<'a>, ready: bool) -> usize {
        self.jobs.push(job);
        if ready {
            self.ready.push(self.jobs.len() - 1);
        }
        self.jobs.len() - 1
    }
}

/// Evaluate `jobs`, [`LANES`] at a time; `ready` are the ones that do not wait for a
/// seed. Every job is still summed strictly in order: only independent sums overlap,
/// which is what makes a 3 s sum per 100 ms affordable. Each job's `acc` is its result.
fn run_jobs(jobs: &mut [Job<'_>], ready: &[usize], unit: usize, zeros: &[f64]) {
    use std::collections::VecDeque;
    let mut queue: VecDeque<usize> = VecDeque::new();
    fn release(jobs: &mut [Job<'_>], queue: &mut VecDeque<usize>, j: usize) {
        // a job without units is finished as soon as it has its start value
        let mut stack = vec![j];
        while let Some(j) = stack.pop() {
            let done = jobs[j].cursor;
            let hits: Vec<usize> = jobs[j].seeds.iter().filter(|s| s.0 == done).map(|s| s.1).collect();
            for t in hits {
                jobs[t].acc = jobs[j].acc;
                stack.push(t);
            }
            if done == 0 && !jobs[j].units.is_empty() {
                queue.push_back(j);
            }
        }
    }
    for &j in ready {
        release(jobs, &mut queue, j);
    }
    let zeros = &zeros[..unit];
    let mut lanes: Vec<usize> = Vec::with_capacity(LANES);
    loop {
        while lanes.len() < LANES {
            match queue.pop_front() {
                Some(j) => lanes.push(j),
                None => break,
            }
        }
        if lanes.is_empty() {
            break;
        }
        let mut acc = [0.0f64; LANES];
        let mut src = [zeros; LANES];
        for (l, &j) in lanes.iter().enumerate() {
            acc[l] = jobs[j].acc;
            src[l] = jobs[j].units[jobs[j].cursor];
        }
        fold_squares::<LANES>(&mut acc, &src);
        let mut l = 0;
        while l < lanes.len() {
            let j = lanes[l];
            jobs[j].acc = acc[l];
            jobs[j].cursor += 1;
            let done = jobs[j].cursor;
            let hits: Vec<usize> = jobs[j].seeds.iter().filter(|s| s.0 == done).map(|s| s.1).collect();
            for t in hits {
                jobs[t].acc = jobs[j].acc;
                release(jobs, &mut queue, t);
            }
            if done == jobs[j].units.len() {
                lanes.swap_remove(l);
                acc.swap(l, lanes.len());
            } else {
                l += 1;
            }
        }
    }
}

/// The largest magnitude in `x`.
fn max_abs(x: &[f64]) -> f64 {
    let mut m = [0.0f64; 8];
    let chunks = x.chunks_exact(8);
    let rest = chunks.remainder();
    for c in chunks {
        for (m, v) in m.iter_mut().zip(c) {
            let a = v.abs();
            if a > *m {
                *m = a;
            }
        }
    }
    let mut max = 0.0f64;
    for a in m.into_iter().chain(rest.iter().map(|v| v.abs())) {
        if a > max {
            max = a;
        }
    }
    max
}

// ---------------------------------------------------------------------------------------
// meter
// ---------------------------------------------------------------------------------------

/// A block that is due: the 400 ms block (or, with `short`, the 3 s block of the range
/// measurement) that ends at stream position `at`.
#[derive(Clone, Copy, Debug)]
struct Due {
    at: u64,
    short: bool,
}

/// How a channel enters the loudness sum.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Role {
    Unused,
    Front,
    /// Counted with a factor of 1.41 (+1.5 dB).
    Surround,
    /// A mono channel counted twice.
    Dual,
}

fn channel_roles(channels: usize, dual_mono: bool) -> Vec<Role> {
    use Role::*;
    if channels == 1 && dual_mono {
        return vec![Dual];
    }
    match channels {
        4 => vec![Front, Front, Surround, Surround],
        5 => vec![Front, Front, Front, Surround, Surround],
        _ => (0..channels)
            .map(|i| match i {
                0..=2 => Front,
                4 | 5 => Surround,
                _ => Unused,
            })
            .collect(),
    }
}

/// The loudness meter behind `loudnorm`.
///
/// K-weighted samples are kept for the last 3 s. Every 100 ms the mean square of the
/// last 400 ms goes into a histogram (integrated loudness); once per second the mean
/// square of the last 3 s goes into a second one (loudness range).
///
/// A block's energy is the plain left-to-right sum of its squared samples **in the
/// order of a ring buffer that is as long as the 3 s window**: the part written since
/// the buffer last wrapped comes first, the older part after it. Floating-point sums
/// depend on that order, and the gains of `loudnorm` depend on the sums, so the order
/// is part of the contract. The samples themselves are stored as a timeline of two
/// ring lengths, which keeps every block contiguous (two pieces at most) and lets a
/// block be evaluated a little after the samples that follow it arrived.
pub(crate) struct Meter {
    /// Samples in 100 ms.
    hop: usize,
    /// Ring length in samples.
    ring: usize,
    b: [f64; 5],
    a: [f64; 5],
    roles: Vec<Role>,
    state: Vec<[f64; 4]>,
    /// K-weighted samples per channel (`2 * ring`, empty for unused channels); sample
    /// number `n` of the stream is at `n % (2 * ring)`.
    timeline: Vec<Vec<f64>>,
    /// Samples taken in so far.
    written: u64,
    /// Samples missing until the next 400 ms block is due.
    needed: usize,
    short_counter: usize,
    blocks: Vec<u64>,
    shorts: Vec<u64>,
    peak: Vec<f64>,
    /// Running sums (one per used channel) over the first `prefix_len` samples written
    /// since the ring wrapped at stream position `prefix_lap`: the start of every 3 s
    /// sum until it wraps again.
    prefix: Vec<f64>,
    prefix_lap: u64,
    prefix_len: usize,
    /// The 3 s energy at stream position `.0`.
    short_memo: Option<(u64, f64)>,
    scratch: Vec<Vec<f64>>,
}

impl Meter {
    pub(crate) fn new(rate: u32, channels: usize, dual_mono: bool) -> Meter {
        let rate = rate.max(1) as usize;
        let hop = ((rate + 5) / 10).max(1);
        let mut ring = rate * 3;
        if ring % hop != 0 {
            ring += hop - ring % hop;
        }
        let (b, a) = k_coefficients(rate as f64);
        let roles = channel_roles(channels, dual_mono);
        let used = roles.iter().filter(|r| **r != Role::Unused).count();
        Meter {
            hop,
            ring,
            b,
            a,
            timeline: roles.iter().map(|r| if *r == Role::Unused { Vec::new() } else { vec![0.0; 2 * ring] }).collect(),
            roles,
            state: vec![[0.0; 4]; channels],
            written: 0,
            needed: hop * 4,
            short_counter: 0,
            blocks: vec![0; BINS],
            shorts: vec![0; BINS],
            peak: vec![0.0; channels],
            prefix: vec![0.0; used],
            prefix_lap: u64::MAX,
            prefix_len: 0,
            short_memo: None,
            scratch: Vec::new(),
        }
    }

    /// Feed `f32` samples (all channels the same length).
    pub(crate) fn add_f32<S: AsRef<[f32]>>(&mut self, src: &[S]) {
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.resize(src.len(), Vec::new());
        for (d, s) in scratch.iter_mut().zip(src) {
            d.clear();
            d.extend(s.as_ref().iter().map(|v| *v as f64));
        }
        self.add(&scratch);
        self.scratch = scratch;
    }

    /// Feed samples (all channels the same length).
    pub(crate) fn add<S: AsRef<[f64]>>(&mut self, src: &[S]) {
        let n = src.first().map_or(0, |c| c.as_ref().len());
        // a block can be evaluated while no more than one ring length follows it
        let step = self.ring;
        let mut pos = 0;
        while pos < n {
            let k = step.min(n - pos);
            let part: Vec<&[f64]> = src.iter().map(|c| &c.as_ref()[pos..pos + k]).collect();
            self.take(&part);
            for due in self.schedule(k) {
                let e = self.evaluate(due);
                self.count(due, e);
            }
            pos += k;
        }
    }

    /// Peak-track and K-filter samples into the timeline, without accounting for blocks.
    fn take(&mut self, src: &[&[f64]]) {
        let n = src.first().map_or(0, |c| c.len());
        self.track_peak(src);
        let mut pos = 0;
        while pos < n {
            let run = (n - pos).min(self.room());
            k_filter_all(&self.b.clone(), &self.a.clone(), &mut self.lanes(src, pos, run));
            self.written += run as u64;
            pos += run;
        }
    }

    /// Samples that fit before the timeline wraps.
    fn room(&self) -> usize {
        let len = 2 * self.ring;
        len - (self.written % len as u64) as usize
    }

    /// The filter lanes for `src[..][pos..pos + run]` (`run <= self.room()`).
    fn lanes<'a>(&'a mut self, src: &[&'a [f64]], pos: usize, run: usize) -> Vec<FilterLane<'a>> {
        let at = (self.written % (2 * self.ring) as u64) as usize;
        let mut lanes = Vec::with_capacity(self.roles.len());
        for (((role, state), line), s) in self.roles.iter().zip(&mut self.state).zip(&mut self.timeline).zip(src) {
            if *role != Role::Unused {
                lanes.push(FilterLane { state, src: &s[pos..pos + run], dst: &mut line[at..at + run] });
            }
        }
        lanes
    }

    /// The blocks that become due within the `n` samples taken last.
    fn schedule(&mut self, n: usize) -> Vec<Due> {
        let mut due = Vec::new();
        let mut at = self.written - n as u64;
        let mut left = n;
        while left > 0 {
            let k = self.needed.min(left);
            at += k as u64;
            self.short_counter += k;
            if k == self.needed {
                due.push(Due { at, short: false });
                if self.short_counter == self.hop * 30 {
                    due.push(Due { at, short: true });
                    self.short_counter = self.hop * 20;
                }
                self.needed = self.hop;
            } else {
                self.needed -= k;
            }
            left -= k;
        }
        due
    }

    fn evaluate(&mut self, due: Due) -> f64 {
        if due.short {
            self.short_energy(due.at)
        } else {
            self.block_energy(due.at, self.hop * 4)
        }
    }

    fn count(&mut self, due: Due, energy: f64) {
        let t = bins();
        if energy >= t.bound[0] {
            let hist = if due.short { &mut self.shorts } else { &mut self.blocks };
            hist[t.index(energy)] += 1;
        }
    }

    fn track_peak(&mut self, src: &[&[f64]]) {
        for (p, s) in self.peak.iter_mut().zip(src) {
            let m = max_abs(s);
            if m > *p {
                *p = m;
            }
        }
    }

    /// The timeline pieces `(start, length)`, in summation order, of the block of
    /// `frames` samples that ends at stream position `at`.
    fn pieces(&self, at: u64, frames: usize) -> [(usize, usize); 2] {
        let len = 2 * self.ring as i128;
        let place = |x: i128| x.rem_euclid(len) as usize;
        let idx = (at % self.ring as u64) as usize;
        let at = at as i128;
        if frames == self.ring {
            // the whole ring: what was written since it wrapped, then the rest
            let head = if idx == 0 { frames } else { idx };
            [(place(at - head as i128), head), (place(at - frames as i128), frames - head)]
        } else if idx >= frames {
            [(place(at - frames as i128), frames), (0, 0)]
        } else {
            // the ring wrapped inside the block: its new part is summed first
            [(place(at - idx as i128), idx), (place(at - frames as i128), frames - idx)]
        }
    }

    /// Weighted mean square of the block of `frames` samples ending at stream position `at`.
    fn block_energy(&mut self, at: u64, frames: usize) -> f64 {
        let pieces = self.pieces(at, frames);
        let lines: Vec<&[f64]> = self.timeline.iter().filter(|l| !l.is_empty()).map(|l| l.as_slice()).collect();
        let mut acc = vec![0.0f64; lines.len()];
        let whole_ring = frames == self.ring;
        let mut prefix = None;
        for (i, &(start, n)) in pieces.iter().enumerate() {
            let mut from = 0;
            if whole_ring && i == 0 {
                // the part written since the wrap only ever grows: continue the sum
                let lap = at - n as u64; // where the ring last wrapped
                if self.prefix_lap == lap && self.prefix_len <= n {
                    acc.copy_from_slice(&self.prefix);
                    from = self.prefix_len;
                }
                prefix = Some((lap, n));
            }
            if n > from {
                let src: Vec<&[f64]> = lines.iter().map(|l| &l[start + from..start + n]).collect();
                fold_squares_all(&mut acc, &src);
            }
            if whole_ring && i == 0 {
                self.prefix.copy_from_slice(&acc);
            }
        }
        if let Some((lap, n)) = prefix {
            self.prefix_lap = lap;
            self.prefix_len = n;
        }
        self.weigh(&acc, frames)
    }

    /// Combine per-channel sums of squares into the block energy.
    fn weigh(&self, acc: &[f64], frames: usize) -> f64 {
        let mut sum = 0.0;
        for (role, s) in self.roles.iter().filter(|r| **r != Role::Unused).zip(acc) {
            let mut s = *s;
            match role {
                Role::Surround => s *= 1.41,
                Role::Dual => s *= 2.0,
                _ => {}
            }
            sum += s;
        }
        sum / frames as f64
    }

    /// Mean square of the 3 s that end at stream position `at`.
    fn short_energy(&mut self, at: u64) -> f64 {
        if let Some((memo, e)) = self.short_memo {
            if memo == at {
                return e;
            }
        }
        let e = self.block_energy(at, self.hop * 30);
        self.short_memo = Some((at, e));
        e
    }

    /// Short-term loudness (last 3 s) in LUFS.
    pub(crate) fn shortterm(&mut self) -> f64 {
        let e = self.short_energy(self.written);
        if e <= 0.0 {
            f64::NEG_INFINITY
        } else {
            energy_to_loudness(e)
        }
    }

    /// The relative gate as an energy: 10 LU below the mean of all counted blocks.
    fn relative_energy(&self) -> Option<f64> {
        let t = bins();
        let mut sum = 0.0;
        let mut count = 0u64;
        for (n, e) in self.blocks.iter().zip(&t.energy) {
            sum = fma(*n as f64, *e, sum);
            count += n;
        }
        if count == 0 {
            return None;
        }
        sum /= count as f64;
        sum *= t.gate;
        Some(sum)
    }

    /// `(integrated loudness, relative threshold)` in LUFS: `-inf` / `-70` without blocks.
    pub(crate) fn integrated(&self) -> (f64, f64) {
        let t = bins();
        let Some(rel) = self.relative_energy() else { return (f64::NEG_INFINITY, -70.0) };
        let threshold = energy_to_loudness(rel);
        let start = t.gate_start(rel);
        let mut sum = 0.0;
        let mut count = 0u64;
        for (n, e) in self.blocks[start..].iter().zip(&t.energy[start..]) {
            sum = fma(*n as f64, *e, sum);
            count += n;
        }
        if count == 0 {
            return (f64::NEG_INFINITY, threshold);
        }
        sum /= count as f64;
        (energy_to_loudness(sum), threshold)
    }

    /// Loudness range in LU.
    pub(crate) fn range(&self) -> f64 {
        let t = bins();
        let mut size = 0u64;
        let mut power = 0.0;
        for (n, e) in self.shorts.iter().zip(&t.energy) {
            size += n;
            power = fma(*n as f64, *e, power);
        }
        if size == 0 {
            return 0.0;
        }
        power /= size as f64;
        let start = t.gate_start(t.range_gate * power);
        let size: u64 = self.shorts[start..].iter().sum();
        if size == 0 {
            return 0.0;
        }
        let low = fma((size - 1) as f64, 0.1, 0.5) as u64;
        let high = fma((size - 1) as f64, 0.95, 0.5) as u64;
        let mut seen = 0u64;
        let mut j = start;
        while seen <= low {
            seen += self.shorts[j];
            j += 1;
        }
        let low_energy = t.energy[j - 1];
        while seen <= high {
            seen += self.shorts[j];
            j += 1;
        }
        let high_energy = t.energy[j - 1];
        energy_to_loudness(high_energy) - energy_to_loudness(low_energy)
    }

    /// The largest sample magnitude over all channels.
    pub(crate) fn peak(&self) -> f64 {
        let mut m = 0.0;
        for (c, p) in self.peak.iter().enumerate() {
            if c == 0 || *p > m {
                m = *p;
            }
        }
        m
    }
}

// ---------------------------------------------------------------------------------------
// dynamic mode
// ---------------------------------------------------------------------------------------

/// The rate the dynamic mode works at.
pub const WORK_RATE: u32 = 192_000;
/// Samples in a 100 ms frame.
const HOP: usize = 19_200;
/// Samples in the first (3 s) frame, also the length of the delay line.
const FIRST: usize = 576_000;
/// Limiter buffer: 210 ms.
const LIMITER: usize = 40_320;
/// Frames measured together once the gain no longer depends on the output meter.
const BATCH: usize = 16;
/// Limiter attack (10 ms) and release (100 ms).
const ATTACK: i64 = 1_920;
const RELEASE: i64 = 19_200;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Limit {
    Out,
    Attack,
    Sustain,
    Release,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    /// Waiting for the first 3 s.
    Start,
    Inner,
    Done,
}

/// What the gain computation of one frame needs from the input meter.
#[derive(Clone, Copy, Debug)]
struct Reading {
    integrated: f64,
    threshold: f64,
    shortterm: f64,
}

/// Targets and measurements, as the dynamic mode uses them.
#[derive(Clone, Copy, Debug)]
struct Targets {
    /// LUFS.
    i: f64,
    /// LU.
    lra: f64,
    /// Linear.
    ceiling: f64,
    measured_i: f64,
    measured_thresh: f64,
    /// Linear.
    offset: f64,
}

/// The single-pass normaliser at 192 kHz.
struct Dynamic {
    ch: usize,
    t: Targets,
    phase: Phase,
    /// Set when less than 3 s arrived and one gain was applied instead.
    fell_back: bool,
    input: Fifo,
    /// 3 s delay line per channel and its read / write positions.
    delay: Vec<Vec<f32>>,
    delay_read: usize,
    delay_write: usize,
    /// The ring of 30 frame gains, the Gaussian weights and the gain last computed.
    delta: [f64; 30],
    weights: [f64; 21],
    prev_delta: f64,
    index: usize,
    above_threshold: bool,
    /// Limiter ring, interleaved; positions count interleaved samples.
    lim: Vec<f64>,
    lim_index: usize,
    state: Limit,
    gain_reduction: [f64; 2],
    prev_smp: Vec<f64>,
    peak_index: usize,
    env_index: usize,
    env_cnt: i64,
    attack_length: i64,
    /// True while the first frame is being limited.
    first: bool,
    meter_in: Meter,
    meter_out: Meter,
    ramp: Vec<f64>,
    out: Vec<Vec<f64>>,
    /// Output the output meter has not seen yet (whole frames).
    pending_out: Vec<Vec<f64>>,
    zeros: Vec<f64>,
    /// Test hooks: measure frame by frame only; keep the output in double precision.
    #[cfg(test)]
    no_batch: bool,
    #[cfg(test)]
    tap: Vec<Vec<f64>>,
}

fn gaussian_weights() -> [f64; 21] {
    let sigma = 3.5f64;
    let c1 = 1.0 / (sigma * (2.0 * PI).sqrt());
    let c2 = 2.0 * sigma.powf(2.0);
    let mut w = [0.0; 21];
    let mut total = 0.0;
    for (i, v) in w.iter_mut().enumerate() {
        let x = i as i32 - 10;
        *v = c1 * (-((x as f64).powf(2.0) / c2)).exp();
        total += *v;
    }
    let adjust = 1.0 / total;
    for v in w.iter_mut() {
        *v *= adjust;
    }
    w
}

impl Dynamic {
    fn new(channels: usize, t: Targets, dual_mono: bool) -> Dynamic {
        Dynamic {
            ch: channels,
            t,
            phase: Phase::Start,
            fell_back: false,
            input: Fifo::new(channels),
            delay: vec![vec![0.0; FIRST]; channels],
            delay_read: 0,
            delay_write: 0,
            delta: [0.0; 30],
            weights: gaussian_weights(),
            prev_delta: 0.0,
            index: 1,
            above_threshold: false,
            lim: vec![0.0; LIMITER * channels],
            lim_index: 0,
            state: Limit::Out,
            gain_reduction: [0.0; 2],
            prev_smp: vec![0.0; channels],
            peak_index: 0,
            env_index: 0,
            env_cnt: 0,
            attack_length: ATTACK,
            first: true,
            meter_in: Meter::new(WORK_RATE, channels, dual_mono),
            meter_out: Meter::new(WORK_RATE, channels, dual_mono),
            ramp: Vec::new(),
            out: vec![Vec::new(); channels],
            pending_out: vec![Vec::new(); channels],
            zeros: vec![0.0; HOP],
            #[cfg(test)]
            no_batch: false,
            #[cfg(test)]
            tap: vec![Vec::new(); channels],
        }
    }

    /// The smoothed gain centred on ring slot `index`.
    fn smoothed(&self, index: usize) -> f64 {
        let start = if index > 10 { index - 10 } else { index + 20 };
        let mut g = 0.0;
        for (i, w) in self.weights.iter().enumerate() {
            g = fma(self.delta[(start + i) % 30], *w, g);
        }
        g
    }

    fn reading(&mut self) -> Reading {
        let (integrated, threshold) = self.meter_in.integrated();
        Reading { integrated, threshold, shortterm: self.meter_in.shortterm() }
    }

    /// Consume buffered input; `eof` when no more will come. Returns the output.
    fn run(&mut self, eof: bool) -> Vec<Vec<f64>> {
        let mut produced: Vec<Vec<f64>> = vec![Vec::new(); self.ch];
        loop {
            match self.phase {
                Phase::Start => {
                    if self.input.len() >= FIRST {
                        self.first_frame(&mut produced);
                        self.phase = Phase::Inner;
                    } else if eof {
                        if !self.input.is_empty() {
                            self.short_input(&mut produced);
                        }
                        self.phase = Phase::Done;
                    } else {
                        break;
                    }
                }
                Phase::Inner => {
                    let hops = self.input.len() / HOP;
                    // Until the output has reached the target once, every gain needs
                    // the output meter; after that the meters only have to keep up.
                    let batch = self.above_threshold && self.aligned();
                    #[cfg(test)]
                    let batch = batch && !self.no_batch;
                    if batch {
                        if hops >= BATCH || (eof && hops > 0) {
                            self.batch(hops.min(BATCH), &mut produced);
                            continue;
                        } else if !eof {
                            break;
                        }
                    }
                    if hops > 0 {
                        self.inner_frame(HOP, &mut produced);
                    } else if eof {
                        let rest = self.input.len();
                        if rest > 0 {
                            self.inner_frame(rest, &mut produced);
                        }
                        self.final_frame(&mut produced);
                        self.phase = Phase::Done;
                    } else {
                        break;
                    }
                }
                Phase::Done => break,
            }
        }
        produced
    }

    fn emit(&mut self, n: usize, produced: &mut [Vec<f64>]) {
        for (p, o) in produced.iter_mut().zip(&self.out) {
            p.extend_from_slice(&o[..n]);
        }
        #[cfg(test)]
        for (t, o) in self.tap.iter_mut().zip(&self.out) {
            t.extend_from_slice(&o[..n]);
        }
    }

    /// Less than 3 s in total: one gain towards the target, limited by the peak target.
    fn short_input(&mut self, produced: &mut [Vec<f64>]) {
        let n = self.input.len();
        let src = self.input.pop(n);
        self.meter_in.add_f32(&src);
        let (global, _) = self.meter_in.integrated();
        let true_peak = self.meter_in.peak();
        let offset = 10f64.powf((self.t.i - global) / 20.0);
        let offset_tp = true_peak * offset;
        let gain = if offset_tp < self.t.ceiling { offset } else { self.t.ceiling / true_peak };
        self.t.offset = gain;
        self.fell_back = true;
        for (o, s) in self.out.iter_mut().zip(&src) {
            o.clear();
            // silence times an infinite gain is silence, not NaN
            o.extend(s.iter().map(|v| {
                let y = *v as f64 * gain;
                if y.is_nan() {
                    0.0
                } else {
                    y
                }
            }));
        }
        self.meter_out.add(&self.out);
        self.emit(n, produced);
    }

    fn first_frame(&mut self, produced: &mut [Vec<f64>]) {
        let ch = self.ch;
        for c in 0..ch {
            self.delay[c].copy_from_slice(&self.input.chan(c)[..FIRST]);
        }
        self.input.discard(FIRST);
        self.meter_in.add_f32(&self.delay);
        let shortterm = self.meter_in.shortterm();
        let env = if shortterm < self.t.measured_thresh {
            self.above_threshold = false;
            if shortterm <= -70.0 {
                0.0
            } else {
                self.t.i - self.t.measured_i
            }
        } else {
            self.above_threshold = true;
            if shortterm <= -70.0 {
                0.0
            } else {
                self.t.i - shortterm
            }
        };
        self.delta = [10f64.powf(env / 20.0); 30];
        self.prev_delta = self.delta[self.index];
        let gain = self.delta[self.index];
        for c in 0..ch {
            for n in 0..LIMITER {
                self.lim[n * ch + c] = self.delay[c][n] as f64 * gain * self.t.offset;
            }
        }
        self.lim_index = 0;
        self.delay_read = LIMITER;
        self.delay_write = 0;
        self.limit(HOP);
        self.first = false;
        self.meter_out.add(&self.out);
        self.emit(HOP, produced);
    }

    /// Both meters are at a frame boundary and past their first block.
    fn aligned(&self) -> bool {
        let m = &self.meter_in;
        let o = &self.meter_out;
        let pending = self.pending_out.first().map_or(0, |c| c.len());
        m.needed == HOP && m.written % HOP as u64 == 0 && o.written % HOP as u64 == 0 && pending % HOP == 0
    }

    /// Hand the output meter what it has not seen yet.
    fn settle_output(&mut self) {
        if self.pending_out.iter().any(|c| !c.is_empty()) {
            self.meter_out.add(&self.pending_out);
            for c in self.pending_out.iter_mut() {
                c.clear();
            }
        }
    }

    /// Apply the smoothed gain to the next `n` input samples (they move into the delay
    /// line, what leaves it goes to the limiter) and limit `n` samples into `self.out`.
    fn gain_frame(&mut self, n: usize) {
        let ch = self.ch;
        let gain = self.smoothed((self.index + 10) % 30);
        let gain_next = self.smoothed((self.index + 11) % 30);
        let step = gain_next - gain;
        self.ramp.clear();
        self.ramp.extend((0..n).map(|i| fma(i as f64 / n as f64, step, gain)));
        let size = self.lim.len();
        let offset = self.t.offset;
        for c in 0..ch {
            let src = &self.input.chan(c)[..n];
            let line = &mut self.delay[c];
            let (mut w, mut r, mut l) = (self.delay_write, self.delay_read, self.lim_index + c);
            let mut i = 0;
            while i < n {
                // (the read position is 210 ms ahead of the write position: no overlap)
                let run = (n - i).min(FIRST - w).min(FIRST - r).min((size - l).div_ceil(ch));
                line[w..w + run].copy_from_slice(&src[i..i + run]);
                let delayed = &line[r..r + run];
                for ((d, x), g) in self.lim[l..].iter_mut().step_by(ch).zip(delayed).zip(&self.ramp[i..i + run]) {
                    *d = *x as f64 * *g * offset;
                }
                i += run;
                w = (w + run) % FIRST;
                r = (r + run) % FIRST;
                l += run * ch;
                if l >= size {
                    l -= size;
                }
            }
        }
        self.input.discard(n);
        self.delay_write = (self.delay_write + n) % FIRST;
        self.delay_read = (self.delay_read + n) % FIRST;
        // a short frame still moves the limiter by a whole one
        self.lim_index = (self.lim_index + HOP * ch) % size;
        self.limit(n);
    }

    /// One frame of `n` samples (`HOP`, or less for the last one).
    fn inner_frame(&mut self, n: usize, produced: &mut [Vec<f64>]) {
        self.settle_output();
        self.meter_in.add_f32(&(0..self.ch).map(|c| &self.input.chan(c)[..n]).collect::<Vec<_>>());
        self.gain_frame(n);
        self.meter_out.add(&self.out);
        self.emit(n, produced);
        let r = self.reading();
        self.update_gain(r);
    }

    /// `hops` whole frames at once: the same results as [`Dynamic::inner_frame`] `hops`
    /// times, but the meters' sums of several frames overlap in time.
    fn batch(&mut self, hops: usize, produced: &mut [Vec<f64>]) {
        let n = hops * HOP;
        let src: Vec<Vec<f64>> =
            (0..self.ch).map(|c| self.input.chan(c)[..n].iter().map(|v| *v as f64).collect()).collect();
        let readings = measure_batch(&mut self.meter_in, &src, &mut self.meter_out, &self.pending_out, &self.zeros);
        for c in self.pending_out.iter_mut() {
            c.clear();
        }
        for r in readings {
            self.gain_frame(HOP);
            self.emit(HOP, produced);
            for (p, o) in self.pending_out.iter_mut().zip(&self.out) {
                p.extend_from_slice(&o[..HOP]);
            }
            self.update_gain(r);
        }
    }

    /// Compute the gain of the frame that was just measured.
    fn update_gain(&mut self, r: Reading) {
        let t = self.t;
        if !self.above_threshold {
            if r.shortterm > t.measured_thresh {
                self.prev_delta *= 1.0058;
            }
            if self.meter_out.shortterm() >= t.i {
                self.above_threshold = true;
            }
        }
        if r.shortterm < r.threshold || r.shortterm <= -70.0 || !self.above_threshold {
            self.delta[self.index] = self.prev_delta;
        } else {
            let d = r.shortterm - r.integrated;
            let half = t.lra / 2.0;
            let env_global = if d.abs() < half { d } else { half * if d < 0.0 { -1.0 } else { 1.0 } };
            let env_shortterm = t.i - r.shortterm;
            self.delta[self.index] = 10f64.powf((env_global + env_shortterm) / 20.0);
        }
        self.prev_delta = self.delta[self.index];
        self.index = (self.index + 1) % 30;
    }

    /// The end of the stream: the 2.9 s still in the delay line leave with one gain.
    fn final_frame(&mut self, produced: &mut [Vec<f64>]) {
        self.settle_output();
        let ch = self.ch;
        let total = FIRST - HOP;
        // what the limiter holds is redone from the delay line
        let start = (self.delay_read + FIRST - (LIMITER - HOP)) % FIRST;
        let src: Vec<Vec<f32>> =
            self.delay.iter().map(|line| (0..total).map(|i| line[(start + i) % FIRST]).collect()).collect();
        // (the reference measures these samples a second time)
        self.meter_in.add_f32(&src);
        let gain = self.smoothed((self.index + 10) % 30);
        let offset = self.t.offset;
        for c in 0..ch {
            for n in 0..LIMITER {
                self.lim[n * ch + c] = src[c][n] as f64 * gain * offset;
            }
        }
        self.lim_index = 0;
        let mut taken = LIMITER;
        let mut all: Vec<Vec<f64>> = vec![Vec::with_capacity(total); ch];
        for _ in 0..total / HOP {
            self.limit(HOP);
            for (a, o) in all.iter_mut().zip(&self.out) {
                a.extend_from_slice(&o[..HOP]);
            }
            // refill what was just put out; silence once the delay line is empty
            for _ in 0..HOP {
                for c in 0..ch {
                    self.lim[self.lim_index + c] =
                        if taken < total { src[c][taken] as f64 * gain * offset } else { 0.0 };
                }
                if taken < total {
                    taken += 1;
                }
                self.lim_index += ch;
                if self.lim_index >= self.lim.len() {
                    self.lim_index -= self.lim.len();
                }
            }
        }
        self.meter_out.add(&all);
        for (p, a) in produced.iter_mut().zip(&all) {
            p.extend_from_slice(a);
        }
        #[cfg(test)]
        for (t, a) in self.tap.iter_mut().zip(&all) {
            t.extend_from_slice(a);
        }
    }

    // ----- limiter ---------------------------------------------------------------------

    /// Look for the next peak above the ceiling in the `n` samples that start `offset`
    /// samples plus the attack time after the limiter's read position. Returns its
    /// distance and the largest magnitude across the channels at that instant.
    fn detect_peak(&mut self, offset: i64, n: i64) -> Option<(i64, f64)> {
        let ch = self.ch;
        let size = self.lim.len();
        let ceiling = self.t.ceiling;
        let wrap = |i: usize| if i < size { i } else { i - size };
        let mut index =
            (self.lim_index as i64 + offset * ch as i64 + ATTACK * ch as i64).rem_euclid(size as i64) as usize;
        if self.first {
            for c in 0..ch {
                self.prev_smp[c] = self.lim[(index + c + size - ch) % size].abs();
            }
        }
        let mut k = 0i64;
        while k < n {
            // skip ahead over samples that cannot be peaks
            if k > 0 {
                let frames = ((n - k) as usize).min((size - index) / ch);
                let run = &self.lim[index..index + frames * ch];
                let quiet = match first_above(run, ceiling) {
                    Some(i) => i / ch,
                    None => frames,
                };
                if quiet > 0 {
                    let last = index + (quiet - 1) * ch;
                    for c in 0..ch {
                        self.prev_smp[c] = self.lim[last + c].abs();
                    }
                    k += quiet as i64;
                    index = wrap(index + quiet * ch);
                    continue;
                }
            }
            for c in 0..ch {
                let this = self.lim[index + c].abs();
                let next = self.lim[wrap(index + c + ch)].abs();
                if self.prev_smp[c] <= this && next <= this && this > ceiling && k > 0 {
                    // a peak only if none of the following ten samples is larger
                    if (2..12).any(|i| self.lim[(index + c + i * ch) % size].abs() > this) {
                        continue;
                    }
                    let mut max_peak = 0.0;
                    for c in 0..ch {
                        let v = self.lim[index + c].abs();
                        if c == 0 || v > max_peak {
                            max_peak = v;
                        }
                        self.prev_smp[c] = v;
                    }
                    self.peak_index = index;
                    return Some((k, max_peak));
                }
                self.prev_smp[c] = this;
            }
            k += 1;
            index = wrap(index + ch);
        }
        None
    }

    /// Multiply the sample at the envelope position by `env` and advance.
    #[inline]
    fn apply_env(&mut self, env: f64) {
        let e = self.env_index;
        for v in &mut self.lim[e..e + self.ch] {
            *v *= env;
        }
        self.env_index += self.ch;
        if self.env_index >= self.lim.len() {
            self.env_index -= self.lim.len();
        }
    }

    /// Run the limiter over the next `n` samples and leave them in `self.out`.
    fn limit(&mut self, n: usize) {
        let ch = self.ch;
        let size = self.lim.len();
        let ceiling = self.t.ceiling;
        let nb = n as i64;
        let mut smp_cnt = 0i64;
        if self.first {
            let head = ATTACK as usize * ch;
            let mut max = 0.0f64;
            for v in &self.lim[..head] {
                if v.abs() > max {
                    max = v.abs();
                }
            }
            if max > ceiling {
                self.gain_reduction[1] = ceiling / max;
                self.state = Limit::Sustain;
                let g = self.gain_reduction[1];
                for v in &mut self.lim[..head] {
                    *v *= g;
                }
            }
        }
        loop {
            match self.state {
                Limit::Out => match self.detect_peak(smp_cnt, nb - smp_cnt) {
                    Some((delta, value)) => {
                        self.env_cnt = 0;
                        smp_cnt += delta - self.attack_length;
                        self.gain_reduction = [1.0, ceiling / value];
                        self.state = Limit::Attack;
                        self.env_index =
                            (self.peak_index as i64 - self.attack_length * ch as i64).rem_euclid(size as i64) as usize;
                    }
                    None => smp_cnt = nb,
                },
                Limit::Attack => {
                    let [g0, g1] = self.gain_reduction;
                    while self.env_cnt < self.attack_length {
                        let env = fma(-(self.env_cnt as f64 / (self.attack_length - 1) as f64), g0 - g1, g0);
                        self.apply_env(env);
                        self.env_cnt += 1;
                        smp_cnt += 1;
                        if smp_cnt >= nb {
                            break;
                        }
                    }
                    if smp_cnt < nb {
                        self.env_cnt = 0;
                        self.attack_length = ATTACK;
                        self.state = Limit::Sustain;
                    }
                }
                Limit::Sustain => match self.detect_peak(smp_cnt, nb) {
                    None => {
                        self.state = Limit::Release;
                        self.gain_reduction = [self.gain_reduction[1], 1.0];
                        self.env_cnt = 0;
                    }
                    Some((delta, value)) => {
                        let g = ceiling / value;
                        if g < self.gain_reduction[1] {
                            self.state = Limit::Attack;
                            self.attack_length = delta.max(2);
                            self.gain_reduction = [self.gain_reduction[1], g];
                            self.env_cnt = 0;
                        } else {
                            let env = self.gain_reduction[1];
                            self.env_cnt = 0;
                            while self.env_cnt < delta {
                                self.apply_env(env);
                                self.env_cnt += 1;
                                smp_cnt += 1;
                                if smp_cnt >= nb {
                                    break;
                                }
                            }
                        }
                    }
                },
                Limit::Release => {
                    let [g0, g1] = self.gain_reduction;
                    while self.env_cnt < RELEASE {
                        let env = fma(self.env_cnt as f64 / (RELEASE - 1) as f64, g1 - g0, g0);
                        self.apply_env(env);
                        self.env_cnt += 1;
                        smp_cnt += 1;
                        if smp_cnt >= nb {
                            break;
                        }
                    }
                    if smp_cnt < nb {
                        self.env_cnt = 0;
                        self.state = Limit::Out;
                    }
                }
            }
            if smp_cnt >= nb {
                break;
            }
        }
        // whatever is still above the ceiling is clipped
        for c in 0..ch {
            let o = &mut self.out[c];
            o.clear();
            o.resize(n, 0.0);
            let mut i = self.lim_index + c;
            let mut done = 0;
            while done < n {
                let run = (n - done).min((size - i).div_ceil(ch));
                for (d, v) in o[done..done + run].iter_mut().zip(self.lim[i..].iter().step_by(ch)) {
                    *d = v.clamp(-ceiling, ceiling);
                }
                done += run;
                i += run * ch;
                if i >= size {
                    i -= size;
                }
            }
        }
    }
}

/// Take `src` (whole frames) into the input meter and `out` (whole frames, possibly
/// none) into the output meter, and return what the input meter reads after each of
/// its frames. Equivalent to feeding the meters frame by frame; the K filters of both
/// meters run side by side and so do the block sums (see [`run_jobs`]).
fn measure_batch(
    m_in: &mut Meter,
    src: &[Vec<f64>],
    m_out: &mut Meter,
    out: &[Vec<f64>],
    zeros: &[f64],
) -> Vec<Reading> {
    let hop = m_in.hop;
    let ring = m_in.ring;
    let s: Vec<&[f64]> = src.iter().map(|c| c.as_slice()).collect();
    let o: Vec<&[f64]> = out.iter().map(|c| c.as_slice()).collect();
    let n = s.first().map_or(0, |c| c.len());
    let n_out = o.first().map_or(0, |c| c.len());
    let hops = n / hop;
    m_in.track_peak(&s);
    m_out.track_peak(&o);
    let (b, a) = (m_in.b, m_in.a);
    let (mut pi, mut po) = (0, 0);
    while pi < n || po < n_out {
        let (do_in, do_out) = (pi < n, po < n_out);
        let mut run = usize::MAX;
        if do_in {
            run = run.min(n - pi).min(m_in.room());
        }
        if do_out {
            run = run.min(n_out - po).min(m_out.room());
        }
        let mut lanes = Vec::new();
        if do_in {
            lanes.extend(m_in.lanes(&s, pi, run));
        }
        if do_out {
            lanes.extend(m_out.lanes(&o, po, run));
        }
        k_filter_all(&b, &a, &mut lanes);
        drop(lanes);
        if do_in {
            m_in.written += run as u64;
            pi += run;
        }
        if do_out {
            m_out.written += run as u64;
            po += run;
        }
    }
    let due_in = m_in.schedule(n);
    let due_out = m_out.schedule(n_out);
    let first = m_in.written - n as u64;

    fn units<'a>(line: &'a [f64], pieces: &[(usize, usize)], hop: usize) -> Vec<&'a [f64]> {
        let mut u = Vec::new();
        for &(start, len) in pieces {
            assert!(len % hop == 0, "loudnorm: block not aligned to frames");
            u.extend(line[start..start + len].chunks_exact(hop));
        }
        u
    }
    let lines_in: Vec<&[f64]> = m_in.timeline.iter().filter(|l| !l.is_empty()).map(|l| l.as_slice()).collect();
    let lines_out: Vec<&[f64]> = m_out.timeline.iter().filter(|l| !l.is_empty()).map(|l| l.as_slice()).collect();
    let (used_in, used_out) = (lines_in.len(), lines_out.len());
    // One group of jobs per channel (up to four groups): groups share nothing and can
    // run on different threads. Jobs are named `(group, index)`.
    let groups = used_in.clamp(1, 4);
    let mut plan: Vec<Group<'_>> = (0..groups).map(|_| Group::default()).collect();
    // input meter, 3 s blocks: the part written since the ring wrapped is one running
    // sum per channel (it only grows from frame to frame); each frame's sum continues
    // from it over the older part of the ring. These go first: every frame waits for
    // the running sum.
    let mut in_short = Vec::with_capacity(hops * used_in);
    let mut chain: Vec<usize> = Vec::new();
    let (mut chain_lap, mut chain_len) = (u64::MAX, 0usize);
    for k in 0..hops {
        let at = first + ((k + 1) * hop) as u64;
        let [(head_start, head), tail] = m_in.pieces(at, ring);
        let lap = at - head as u64;
        if chain.is_empty() || lap != chain_lap {
            let resume = chain.is_empty() && m_in.prefix_lap == lap && m_in.prefix_len <= head;
            chain.clear();
            for c in 0..used_in {
                let acc = if resume { m_in.prefix[c] } else { 0.0 };
                chain.push(plan[c % groups].push(Job::new(acc, Vec::new()), true));
            }
            chain_lap = lap;
            chain_len = if resume { m_in.prefix_len } else { 0 };
        }
        for (c, line) in lines_in.iter().enumerate() {
            let g = &mut plan[c % groups];
            let id = g.jobs.len();
            g.jobs.push(Job::new(0.0, units(line, &[tail], hop)));
            let j = &mut g.jobs[chain[c]];
            j.units.extend(units(line, &[(head_start + chain_len, head - chain_len)], hop));
            j.seeds.push((j.units.len(), id));
            in_short.push(id);
        }
        chain_len = head;
    }
    // input meter, 400 ms blocks
    let mut in_block = Vec::with_capacity(hops * used_in);
    for k in 0..hops {
        let pieces = m_in.pieces(first + ((k + 1) * hop) as u64, hop * 4);
        for (c, line) in lines_in.iter().enumerate() {
            in_block.push(plan[c % groups].push(Job::new(0.0, units(line, &pieces, hop)), true));
        }
    }
    // output meter
    let mut out_block = Vec::with_capacity(due_out.len() * used_out);
    for due in &due_out {
        let frames = if due.short { hop * 30 } else { hop * 4 };
        let pieces = m_out.pieces(due.at, frames);
        for (c, line) in lines_out.iter().enumerate() {
            out_block.push(plan[c % groups].push(Job::new(0.0, units(line, &pieces, hop)), true));
        }
    }
    if groups > 1 {
        plan.par_iter_mut().for_each(|g| run_jobs(&mut g.jobs, &g.ready, hop, zeros));
    } else {
        let g = &mut plan[0];
        run_jobs(&mut g.jobs, &g.ready, hop, zeros);
    }
    // per-channel results of the jobs `ids[..]` (one per channel, in channel order)
    let sums: Vec<Vec<f64>> = plan.iter().map(|g| g.jobs.iter().map(|j| j.acc).collect()).collect();
    drop(plan);
    let of = |ids: &[usize]| -> Vec<f64> { ids.iter().enumerate().map(|(c, id)| sums[c % groups][*id]).collect() };

    let mut readings = Vec::with_capacity(hops);
    let mut due_in = due_in.into_iter().peekable();
    for k in 0..hops {
        let at = first + ((k + 1) * hop) as u64;
        let block = m_in.weigh(&of(&in_block[k * used_in..(k + 1) * used_in]), hop * 4);
        let short = m_in.weigh(&of(&in_short[k * used_in..(k + 1) * used_in]), ring);
        while let Some(due) = due_in.next_if(|d| d.at == at) {
            m_in.count(due, if due.short { short } else { block });
        }
        m_in.short_memo = Some((at, short));
        let (integrated, threshold) = m_in.integrated();
        let shortterm = if short <= 0.0 { f64::NEG_INFINITY } else { energy_to_loudness(short) };
        readings.push(Reading { integrated, threshold, shortterm });
    }
    if !chain.is_empty() {
        m_in.prefix = of(&chain);
        m_in.prefix_lap = chain_lap;
        m_in.prefix_len = chain_len;
    }
    for (i, due) in due_out.iter().enumerate() {
        let frames = if due.short { hop * 30 } else { hop * 4 };
        let e = m_out.weigh(&of(&out_block[i * used_out..(i + 1) * used_out]), frames);
        m_out.count(*due, e);
    }
    readings
}

/// Index of the first value whose magnitude exceeds `ceiling`.
fn first_above(x: &[f64], ceiling: f64) -> Option<usize> {
    const STEP: usize = 64;
    let mut base = 0;
    for chunk in x.chunks(STEP) {
        if chunk.iter().fold(false, |any, v| any | (v.abs() > ceiling)) {
            return chunk.iter().position(|v| v.abs() > ceiling).map(|i| base + i);
        }
        base += chunk.len();
    }
    None
}

// ---------------------------------------------------------------------------------------
// the filter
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

/// `%.{prec}f` / `%+.{prec}f` with C's spelling of the non-finite values.
fn c_float(v: f64, prec: usize, plus: bool) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if plus {
        format!("{v:+.prec$}")
    } else {
        format!("{v:.prec$}")
    }
}

impl LoudnormStats {
    pub fn json(&self) -> String {
        let f = |v: f64| c_float(v, 2, false);
        format!(
            "{{\n\t\"input_i\" : \"{}\",\n\t\"input_tp\" : \"{}\",\n\t\"input_lra\" : \"{}\",\n\t\"input_thresh\" : \"{}\",\n\t\"output_i\" : \"{}\",\n\t\"output_tp\" : \"{}\",\n\t\"output_lra\" : \"{}\",\n\t\"output_thresh\" : \"{}\",\n\t\"normalization_type\" : \"{}\",\n\t\"target_offset\" : \"{}\"\n}}",
            f(self.input_i),
            f(self.input_tp),
            f(self.input_lra),
            f(self.input_thresh),
            f(self.output_i),
            c_float(self.output_tp, 2, true),
            f(self.output_lra),
            f(self.output_thresh),
            if self.linear { "linear" } else { "dynamic" },
            f(self.target_offset)
        )
    }
    pub fn summary(&self) -> String {
        let p = |v: f64| format!("{:>6}", c_float(v, 1, true));
        let u = |v: f64| format!("{:>6}", c_float(v, 1, false));
        format!(
            "Input Integrated:   {} LUFS\nInput True Peak:    {} dBTP\nInput LRA:          {} LU\nInput Threshold:    {} LUFS\n\nOutput Integrated:  {} LUFS\nOutput True Peak:   {} dBTP\nOutput LRA:         {} LU\nOutput Threshold:   {} LUFS\n\nNormalization Type:   {}\nTarget Offset:      {} LU",
            p(self.input_i),
            p(self.input_tp),
            u(self.input_lra),
            p(self.input_thresh),
            p(self.output_i),
            p(self.output_tp),
            u(self.output_lra),
            p(self.output_thresh),
            if self.linear { "Linear" } else { "Dynamic" },
            p(self.target_offset)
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
    stats_file: Option<String>,
}

impl LoudnormOpts {
    /// The gain in dB of the two-pass linear mode, when it applies.
    fn linear_gain_db(&self) -> Option<f64> {
        if !self.linear {
            return None;
        }
        let offset = self.target_i - self.measured_i;
        let offset_tp = self.measured_tp + offset;
        let measured = self.measured_tp != 99.0
            && self.measured_thresh != -70.0
            && self.measured_lra != 0.0
            && self.measured_i != 0.0;
        (measured && offset_tp <= self.target_tp && self.measured_lra <= self.target_lra).then_some(offset)
    }
}

/// One gain at the input rate (two-pass linear mode).
struct Linear {
    gain: f64,
    meter_in: Meter,
    meter_out: Meter,
    out: Vec<Vec<f64>>,
}

enum Mode {
    Unconfigured,
    Linear(Box<Linear>),
    Dynamic { resampler: Option<SwrResampler<f32>>, core: Box<Dynamic> },
}

struct Loudnorm {
    o: LoudnormOpts,
    mode: Mode,
    in_rate: u32,
    out_rate: u32,
    first_pts: Option<i64>,
    emitted: i64,
    done: bool,
    stats: Option<LoudnormStats>,
}

impl Loudnorm {
    /// Send on a block of output: double precision, like the samples of ffmpeg's
    /// filter, so that what follows (a resampler, the encoder) starts from the same
    /// values.
    fn emit(&mut self, ch: Vec<Vec<f64>>, last: bool, out: &mut FilterOutput) {
        let n = ch.first().map_or(0, |c| c.len());
        if n == 0 {
            return;
        }
        let pts = self.first_pts.unwrap_or(0) + self.emitted;
        self.emitted += n as i64;
        let mut a = AudioFrame::new(AudioData::F64(ch), self.out_rate);
        a.pts = Some(pts);
        // ffmpeg's filter gives out 100 ms at a time, which it holds back for 3 seconds,
        // and in the end the rest in one piece
        let frame = (self.out_rate as usize / 10).max(1);
        let mut left = n;
        if last {
            let total = self.emitted as usize;
            let steps = total.checked_sub(30 * frame).map_or(0, |held| held / frame + 1);
            left = (steps * frame).saturating_sub(total - n).min(n);
        }
        a.blocks = (0..left.div_ceil(frame)).map(|i| (left - i * frame).min(frame) as u32).collect();
        if left < n {
            a.blocks.push((n - left) as u32);
        }
        out.push((0, Frame::Audio(a)));
    }

    fn make_stats(&mut self) -> Option<LoudnormStats> {
        let target = self.o.target_i;
        let (i, o, linear) = match &mut self.mode {
            Mode::Unconfigured => return None,
            Mode::Linear(l) => (&l.meter_in, &l.meter_out, true),
            Mode::Dynamic { core, .. } => (&core.meter_in, &core.meter_out, core.fell_back),
        };
        let (input_i, input_thresh) = i.integrated();
        let (output_i, output_thresh) = o.integrated();
        Some(LoudnormStats {
            input_i,
            input_tp: 20.0 * i.peak().log10(),
            input_lra: i.range(),
            input_thresh,
            output_i,
            output_tp: 20.0 * o.peak().log10(),
            output_lra: o.range(),
            output_thresh,
            linear,
            target_offset: target - output_i,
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
        let channels = i.channels as usize;
        let o = &self.o;
        self.in_rate = i.sample_rate;
        if let Some(gain_db) = o.linear_gain_db() {
            self.out_rate = i.sample_rate;
            self.mode = Mode::Linear(Box::new(Linear {
                gain: 10f64.powf(gain_db / 20.0),
                meter_in: Meter::new(i.sample_rate, channels, o.dual_mono),
                meter_out: Meter::new(i.sample_rate, channels, o.dual_mono),
                out: vec![Vec::new(); channels],
            }));
        } else {
            self.out_rate = WORK_RATE;
            let resampler = if i.sample_rate == WORK_RATE {
                None
            } else {
                Some(SwrResampler::new(i.sample_rate, WORK_RATE, channels, &SwrConfig::default())?)
            };
            let targets = Targets {
                i: o.target_i,
                lra: o.target_lra,
                ceiling: 10f64.powf(o.target_tp / 20.0),
                measured_i: o.measured_i,
                measured_thresh: o.measured_thresh,
                offset: 10f64.powf(o.offset / 20.0),
            };
            self.mode = Mode::Dynamic { resampler, core: Box::new(Dynamic::new(channels, targets, o.dual_mono)) };
        }
        let mut l = i.clone();
        l.sample_rate = self.out_rate;
        l.time_base = Rational::new(1, self.out_rate as i64);
        Ok(vec![l])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if self.first_pts.is_none() {
            let pts = pts_in_samples(&a).unwrap_or(0);
            self.first_pts = Some(fffmpeg_core::rescale(
                pts,
                Rational::new(1, self.in_rate.max(1) as i64),
                Rational::new(1, self.out_rate.max(1) as i64),
            ));
        }
        let produced = match &mut self.mode {
            Mode::Unconfigured => return Err(Error::arg("loudnorm: not configured")),
            Mode::Linear(l) => {
                let p = planes(&a);
                l.meter_in.add_f32(p);
                for (o, s) in l.out.iter_mut().zip(p) {
                    o.clear();
                    o.extend(s.iter().map(|v| *v as f64 * l.gain));
                }
                l.meter_out.add(&l.out);
                l.out.clone()
            }
            Mode::Dynamic { resampler, core } => {
                match resampler {
                    Some(r) => core.input.push(&r.process(planes(&a))),
                    None => core.input.push(planes(&a)),
                }
                core.run(false)
            }
        };
        self.emit(produced, false, out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        if let Mode::Dynamic { resampler, core } = &mut self.mode {
            if let Some(r) = resampler {
                core.input.push(&r.flush());
            }
            let produced = core.run(true);
            self.emit(produced, true, out);
        }
        self.stats = self.make_stats();
        if let Some(s) = &self.stats {
            let text = match self.o.print {
                PrintFormat::None => return Ok(()),
                PrintFormat::Json => s.json(),
                PrintFormat::Summary => s.summary(),
            };
            // one log call in ffmpeg: the prefix line ends in a blank and the text follows
            if fffmpeg_core::flog::enabled(fffmpeg_core::flog::INFO) {
                fffmpeg_core::flog::info("loudnorm", "");
                eprintln!("{text}");
            }
            match self.o.stats_file.as_deref() {
                None => {}
                Some("-") => println!("{text}"),
                Some(path) => std::fs::write(path, format!("{text}\n"))
                    .map_err(|e| Error::arg(format!("loudnorm: could not write stats file {path}: {e}")))?,
            }
        }
        Ok(())
    }
}

fn loudnorm_opts(o: &fffmpeg_core::Options) -> Result<LoudnormOpts> {
    let o = O(o);
    let opts = LoudnormOpts {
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
        stats_file: o.raw(&["stats_file"]).map(|s| s.to_string()),
    };
    if opts.stats_file.is_some() && opts.print == PrintFormat::None {
        return Err(Error::arg("loudnorm: stats_file requested but print_format not specified"));
    }
    Ok(opts)
}

fn new_loudnorm(o: LoudnormOpts) -> Loudnorm {
    Loudnorm {
        o,
        mode: Mode::Unconfigured,
        in_rate: 0,
        out_rate: 0,
        first_pts: None,
        emitted: 0,
        done: false,
        stats: None,
    }
}

fn make_loudnorm(o: &fffmpeg_core::Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(new_loudnorm(loudnorm_opts(o)?)))
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc("loudnorm", "EBU R128 loudness normalisation", "A->A", &[], make_loudnorm));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loudness::R128Meter;
    use crate::testutil::*;
    use crate::util::Rng;

    const R: u32 = WORK_RATE;
    const T14: &str = "I=-14:TP=-1:LRA=11";

    // ----- signals -----------------------------------------------------------------------

    /// Music-like: decaying tones over a little noise, with loudness steps every 1.5 s.
    fn music(seed: u64, rate: u32, secs: f64, channels: usize) -> Vec<Vec<f32>> {
        let n = (rate as f64 * secs).round() as usize;
        (0..channels)
            .map(|c| {
                let mut x = program(seed + c as u64 % 2, rate, n);
                for (i, v) in x.iter_mut().enumerate() {
                    let g = match (i as f64 / rate as f64 / 1.5) as usize % 3 {
                        0 => 1.0,
                        1 => 0.25,
                        _ => 0.55,
                    };
                    *v *= g * (1.0 - 0.1 * c as f32);
                }
                x
            })
            .collect()
    }

    /// Speech-like: band-limited noise in syllable bursts with pauses.
    fn speech(seed: u64, rate: u32, secs: f64) -> Vec<Vec<f32>> {
        let n = (rate as f64 * secs).round() as usize;
        let mut r = Rng::new(seed);
        let (mut lp, mut hp) = (0.0f64, 0.0f64);
        let k = (2.0 * PI * 2500.0 / rate as f64).min(1.0);
        let k2 = 2.0 * PI * 200.0 / rate as f64;
        let x = (0..n)
            .map(|i| {
                let t = i as f64 / rate as f64;
                lp += k * (r.bipolar() - lp);
                hp += k2 * (lp - hp);
                let syllable = (0.5 + 0.5 * (2.0 * PI * 4.1 * t).sin()).powi(2);
                let phrase = if (2.0 * PI * 0.45 * t + 0.4).sin() > -0.35 { 1.0 } else { 0.0 };
                ((lp - hp) * 1.6 * syllable * phrase) as f32
            })
            .collect();
        vec![x]
    }

    /// Loud material that was clipped at full scale.
    fn clipped(seed: u64, rate: u32, secs: f64) -> Vec<Vec<f32>> {
        let mut x = music(seed, rate, secs, 2);
        for v in x.iter_mut().flat_map(|c| c.iter_mut()) {
            *v = (*v * 6.0).clamp(-1.0, 1.0);
        }
        x
    }

    /// Almost nothing for `quiet` seconds, then programme.
    fn rising(seed: u64, rate: u32, secs: f64, quiet: f64) -> Vec<Vec<f32>> {
        let mut x = music(seed, rate, secs, 2);
        let q = (rate as f64 * quiet) as usize;
        for v in x.iter_mut().flat_map(|c| c[..q].iter_mut()) {
            *v *= 0.002;
        }
        x
    }

    // ----- running -----------------------------------------------------------------------

    fn run_loudnorm(args: &str, rate: u32, input: &[Vec<f32>], chunk: Chunk) -> (Run, LoudnormStats) {
        let mut f = new_loudnorm(loudnorm_opts(&fffmpeg_core::registry::parse_filter_args(args, &[])).unwrap());
        let mut r = run_filter_obj(&mut f, &[In { rate, planes: input, start: 0 }], chunk).unwrap();
        (r.remove(0), f.stats.clone().expect("stats"))
    }

    /// The dynamic core on 192 kHz input, output in double precision.
    fn run_core(args: &str, input: &[Vec<f32>], no_batch: bool) -> (Vec<Vec<f64>>, Dynamic) {
        let o = loudnorm_opts(&fffmpeg_core::registry::parse_filter_args(args, &[])).unwrap();
        assert!(o.linear_gain_db().is_none());
        let targets = Targets {
            i: o.target_i,
            lra: o.target_lra,
            ceiling: 10f64.powf(o.target_tp / 20.0),
            measured_i: o.measured_i,
            measured_thresh: o.measured_thresh,
            offset: 10f64.powf(o.offset / 20.0),
        };
        let mut d = Dynamic::new(input.len(), targets, o.dual_mono);
        d.no_batch = no_batch;
        // irregular pushes, as a filter graph would deliver them
        let n = input[0].len();
        let mut rng = Rng::new(9);
        let mut pos = 0;
        while pos < n {
            let k = rng.range(1, 50_000).min(n - pos);
            d.input.push(&input.iter().map(|c| c[pos..pos + k].to_vec()).collect::<Vec<_>>());
            d.run(false);
            pos += k;
        }
        d.run(true);
        (std::mem::take(&mut d.tap), d)
    }

    /// The oracle is usable: ffmpeg is installed and new enough. The algorithm of ffmpeg's
    /// loudnorm (and of its meter) is the same in 6.1 … 8.1; 8.1.2 is what was compared.
    fn have_ffmpeg() -> bool {
        if ffmpeg_path().is_none() {
            eprintln!("ffmpeg not found: skipping the comparison with ffmpeg's loudnorm");
            return false;
        }
        match ffmpeg_version() {
            Some(v) if v < (6, 1) => {
                eprintln!("ffmpeg {}.{} is older than 6.1: skipping the comparison with its loudnorm", v.0, v.1);
                false
            }
            _ => true,
        }
    }

    /// Where the comparison was verified to be exact: the fused multiply-adds of [`fma`]
    /// mirror what the compilers of these builds generate (Apple's clang on Apple
    /// silicon; the builds of ffmpeg 8 on Linux, x86-64 and AArch64, and on Windows,
    /// for which the resampler is verified as well). Elsewhere a last-bit difference in a gain is
    /// conceivable (another compiler, another libm), so the bound is "inaudible by far".
    fn exact() -> bool {
        // (asked per sample in places, and the answer runs ffmpeg)
        static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *EXACT.get_or_init(|| cfg!(all(target_os = "macos", target_arch = "aarch64")) || swr_bit_exact())
    }

    fn assert_same_f64(ours: &[Vec<f64>], theirs: &[Vec<f64>], what: &str) {
        assert_eq!(ours.len(), theirs.len(), "{what}: channels");
        for (c, (a, b)) in ours.iter().zip(theirs).enumerate() {
            assert_eq!(a.len(), b.len(), "{what}: channel {c} length");
            let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            let e: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            report(&format!("loudnorm core, {what}, channel {c}"), same, -10.0 * (e / a.len().max(1) as f64).log10());
            let mut worst = 0.0f64;
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                if exact() {
                    assert!(x.to_bits() == y.to_bits(), "{what}: channel {c} sample {i}: {x:e} vs ffmpeg {y:e}");
                }
                worst = worst.max((x - y).abs());
            }
            assert!(worst <= 1e-9, "{what}: channel {c} differs from ffmpeg by {worst:e}");
        }
    }

    fn assert_same_f32(ours: &[Vec<f32>], theirs: &[Vec<f32>], what: &str) {
        assert_eq!(ours.len(), theirs.len(), "{what}: channels");
        for (c, (a, b)) in ours.iter().zip(theirs).enumerate() {
            assert_eq!(a.len(), b.len(), "{what}: channel {c} length");
            let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (*x == 0.0 && *y == 0.0));
            report(&format!("loudnorm, {what}, channel {c}"), same, psnr_db(a, b));
        }
        if exact() {
            assert_same(ours, theirs, what);
            return;
        }
        for (c, (a, b)) in ours.iter().zip(theirs).enumerate() {
            let d = max_abs_diff(a, b);
            // 1e-6 of full scale is -120 dB
            assert!(d <= 1e-6, "{what}: channel {c} differs from ffmpeg by {d:e}");
        }
    }

    /// One line past the capture of the harness on whether a text of ours is ffmpeg's.
    fn report_text(what: &str, ours: &str, theirs: &str) {
        use std::io::Write;
        let flat = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
        let verdict = if ours == theirs {
            "bit-identical".to_string()
        } else {
            format!("DIFFERS ours [{}] ffmpeg [{}]", flat(ours), flat(theirs))
        };
        let _ = writeln!(std::io::stderr().lock(), "swrcmp lib {what}: {verdict}");
    }

    /// The JSON block ffmpeg printed.
    fn ffmpeg_json(stderr: &str) -> String {
        let at = stderr.rfind("\"input_i\"").unwrap_or_else(|| panic!("no loudnorm report in:\n{stderr}"));
        let start = stderr[..at].rfind('{').expect("json start");
        let end = start + stderr[start..].find('}').expect("json end");
        stderr[start..=end].to_string()
    }

    fn json_field(json: &str, key: &str) -> String {
        let at = json.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("no {key} in {json}"));
        let rest = &json[at + key.len() + 2..];
        let a = rest.find('"').expect("value") + 1;
        let b = a + rest[a..].find('"').expect("value end");
        rest[a..b].to_string()
    }

    const FIELDS: [&str; 10] = [
        "input_i",
        "input_tp",
        "input_lra",
        "input_thresh",
        "output_i",
        "output_tp",
        "output_lra",
        "output_thresh",
        "normalization_type",
        "target_offset",
    ];

    /// Our report against ffmpeg's: the same text (within `tol` where exactness is not
    /// established or not expected).
    fn assert_same_report(ours: &LoudnormStats, stderr: &str, tol: f64, what: &str) {
        let (a, b) = (ours.json(), ffmpeg_json(stderr));
        report_text(&format!("loudnorm report, {what}"), &a, &b);
        if tol == 0.0 && exact() {
            assert_eq!(a, b, "{what}: report differs from ffmpeg's");
            return;
        }
        for key in FIELDS {
            let (x, y) = (json_field(&a, key), json_field(&b, key));
            if x == y {
                continue;
            }
            let (p, q): (f64, f64) = (x.parse().expect("number"), y.parse().expect("number"));
            assert!((p - q).abs() <= tol.max(0.01) + 1e-9, "{what}: {key} {x} vs ffmpeg {y}");
        }
    }

    // ----- against ffmpeg, no resampling ---------------------------------------------------

    /// Run both on 192 kHz input and demand the same samples and the same report.
    fn compare(what: &str, args: &str, input: &[Vec<f32>]) {
        let json = if args.is_empty() { "print_format=json".to_string() } else { format!("{args}:print_format=json") };
        let Some(o) = ffmpeg_filter(&format!("loudnorm={json}"), &[(R, input)], input.len(), &[]) else { return };
        let (r, st) = run_loudnorm(args, R, input, Chunk::Random(5));
        assert_eq!(r.rate, R);
        r.assert_contiguous();
        assert_same_f32(&r.planes, &o.planes, what);
        assert_same_report(&st, &o.stderr, 0.0, what);
    }

    #[test]
    fn dynamic_mode_matches_ffmpeg_at_192k() {
        if !have_ffmpeg() {
            return;
        }
        let m = music(1, R, 7.33, 2);
        compare("music, defaults", "", &m);
        compare("music -14", T14, &m);
        let whole = music(3, R, 6.0, 2);
        compare("music -16", "I=-16", &whole);
        compare("music -23", "I=-23", &whole);
        compare("music with offset", "I=-14:TP=-1:LRA=11:offset=2.5", &whole);
    }

    #[test]
    fn limiter_matches_ffmpeg() {
        if !have_ffmpeg() {
            return;
        }
        // loud targets and clipped material keep the limiter in every state
        let m = music(5, R, 6.4, 2);
        compare("music pushed into the limiter", "I=-9:TP=-0.5:LRA=4", &m);
        let c = clipped(7, R, 5.21);
        compare("clipped -14", T14, &c);
        compare("clipped -5", "I=-5:TP=-3:LRA=20", &c);
    }

    #[test]
    fn channel_layouts_match_ffmpeg() {
        if !have_ffmpeg() {
            return;
        }
        let s = speech(2, R, 8.4);
        compare("speech mono", T14, &s);
        compare("speech dual mono", "I=-16:dual_mono=true", &s);
        compare("5.1", T14, &music(11, R, 4.7, 6));
        compare("quad", "I=-18", &music(12, R, 3.9, 4));
        compare("7.1", "I=-18", &music(13, R, 3.6, 8));
    }

    #[test]
    fn quiet_start_and_silence_match_ffmpeg() {
        if !have_ffmpeg() {
            return;
        }
        // below the gate at first: the gain creeps up until the output reaches the target
        compare("quiet start", T14, &rising(4, R, 9.0, 4.2));
        compare("silence", T14, &vec![vec![0.0f32; R as usize * 4]; 2]);
    }

    #[test]
    fn short_input_matches_ffmpeg() {
        if !have_ffmpeg() {
            return;
        }
        compare("2 s", T14, &music(6, R, 2.0, 2));
        compare("2 s, peak limited", "I=-5:TP=-6", &music(6, R, 2.0, 2));
        compare("0.25 s", T14, &music(6, R, 0.25, 1));
        compare("3 s exactly", T14, &music(6, R, 3.0, 2));
        compare("3.05 s", "I=-16", &music(6, R, 3.05, 2));
        // all-zero short input: ffmpeg emits NaN samples (0 * inf), we emit silence
        let z = vec![vec![0.0f32; R as usize]; 2];
        let o = ffmpeg_filter("loudnorm=print_format=json", &[(R, &z)], 2, &[]).unwrap();
        let (r, st) = run_loudnorm("", R, &z, Chunk::Whole);
        assert!(r.planes.iter().all(|c| c.len() == z[0].len() && c.iter().all(|v| *v == 0.0)));
        assert_same_report(&st, &o.stderr, 0.0, "short silence");
    }

    #[test]
    fn core_output_matches_ffmpeg_in_double_precision() {
        if !have_ffmpeg() {
            return;
        }
        for (what, args, input) in [
            ("music", T14, music(21, R, 6.9, 2)),
            ("clipped", "I=-10:TP=-1.5:LRA=5", clipped(22, R, 5.0)),
            ("quiet start", "I=-16", rising(23, R, 8.0, 3.6)),
        ] {
            let (theirs, _) = ffmpeg_filter_f64(&format!("loudnorm={args}"), &[(R, &input)], input.len(), &[]).unwrap();
            let (ours, _) = run_core(args, &input, false);
            assert_same_f64(&ours, &theirs, what);
        }
    }

    // ----- against ffmpeg, two passes ------------------------------------------------------

    fn measured_args(target: &str, stderr: &str) -> String {
        let j = ffmpeg_json(stderr);
        format!(
            "{target}:measured_I={}:measured_LRA={}:measured_TP={}:measured_thresh={}:offset={}",
            json_field(&j, "input_i"),
            json_field(&j, "input_lra"),
            json_field(&j, "input_tp"),
            json_field(&j, "input_thresh"),
            json_field(&j, "target_offset")
        )
    }

    #[test]
    fn two_pass_linear_matches_ffmpeg() {
        if !have_ffmpeg() {
            return;
        }
        // linear mode runs at the input rate, whatever it is
        for (rate, input, target) in [
            (44100u32, music(31, 44100, 9.3, 2), "I=-23:TP=-1:LRA=20"),
            (48000, music(32, 48000, 7.0, 6), "I=-27:TP=-1:LRA=20"),
            (22050, speech(33, 22050, 8.0), "I=-20:TP=-1:LRA=20:dual_mono=true"),
            (96000, music(34, 96000, 5.0, 1), "I=-30:TP=-2:LRA=15"),
        ] {
            let ch = input.len();
            let first =
                ffmpeg_filter(&format!("loudnorm={target}:print_format=json"), &[(rate, &input)], ch, &[]).unwrap();
            let args = measured_args(target, &first.stderr);
            let second =
                ffmpeg_filter(&format!("loudnorm={args}:print_format=json"), &[(rate, &input)], ch, &[]).unwrap();
            assert_eq!(json_field(&ffmpeg_json(&second.stderr), "normalization_type"), "linear", "{args}");
            let (r, st) = run_loudnorm(&args, rate, &input, Chunk::Random(8));
            assert!(st.linear);
            assert_eq!(r.rate, rate, "linear mode keeps the sample rate");
            assert_same_f32(&r.planes, &second.planes, &args);
            assert_same_report(&st, &second.stderr, 0.0, &args);
        }
    }

    #[test]
    fn two_pass_dynamic_matches_ffmpeg() {
        if !have_ffmpeg() {
            return;
        }
        // measured values that do not allow a linear gain: dynamic mode, which uses
        // measured_I and measured_thresh for its first gain
        let input = rising(41, R, 8.5, 3.4);
        for target in ["I=-14:TP=-1:LRA=2", "I=-16:TP=-1.5:LRA=11:linear=false"] {
            let first = ffmpeg_filter(&format!("loudnorm={target}:print_format=json"), &[(R, &input)], 2, &[]).unwrap();
            let args = measured_args(target, &first.stderr);
            let second = ffmpeg_filter(&format!("loudnorm={args}:print_format=json"), &[(R, &input)], 2, &[]).unwrap();
            assert_eq!(json_field(&ffmpeg_json(&second.stderr), "normalization_type"), "dynamic", "{args}");
            let (r, st) = run_loudnorm(&args, R, &input, Chunk::Fixed(4096));
            assert!(!st.linear);
            assert_same_f32(&r.planes, &second.planes, &args);
            assert_same_report(&st, &second.stderr, 0.0, &args);
        }
    }

    #[test]
    fn summary_report_matches_ffmpeg() {
        if !have_ffmpeg() {
            return;
        }
        let input = music(51, R, 4.0, 2);
        let o = ffmpeg_filter("loudnorm=I=-16:print_format=summary", &[(R, &input)], 2, &[]).unwrap();
        let (_, st) = run_loudnorm("I=-16:print_format=summary", R, &input, Chunk::Whole);
        let at = o.stderr.rfind("Input Integrated:").expect("summary");
        let last = at + o.stderr[at..].find("Target Offset:").expect("last line");
        let end = last + o.stderr[last..].find(" LU").expect("unit") + 3;
        report_text("loudnorm summary", &st.summary(), &o.stderr[at..end]);
        if exact() {
            assert_eq!(st.summary(), &o.stderr[at..end]);
        } else {
            assert_eq!(st.summary().lines().count(), o.stderr[at..end].lines().count());
        }
    }

    // ----- against ffmpeg, with resampling -------------------------------------------------

    /// `(integrated, range, true peak)` by the crate's own EBU R128 meter.
    fn measure(rate: u32, x: &[Vec<f32>]) -> (f64, f64, f64) {
        let mut m = R128Meter::new(rate, x.len()).with_true_peak(true);
        m.process(x);
        (m.integrated(), m.loudness_range().0, 20.0 * m.true_peak().log10())
    }

    /// Other input rates are brought to 192 kHz the way ffmpeg's automatic conversion
    /// does it (libswresample in single precision), so the samples are ffmpeg's there
    /// too: bit for bit where the resampler is verified against ffmpeg, within
    /// rounding noise elsewhere. Back at the input rate ffmpeg resamples the doubles
    /// of the filter in double precision; the harness hands over single precision,
    /// which is as close as single precision gets.
    #[test]
    fn resampled_input_lands_where_ffmpeg_does() {
        if !have_ffmpeg() {
            return;
        }
        for (rate, input, args) in [
            (44100u32, music(61, 44100, 12.0, 2), T14),
            (48000, music(62, 48000, 10.5, 2), "I=-16"),
            (48000, music(63, 48000, 9.0, 2), "I=-23"),
            (96000, clipped(64, 96000, 8.0), T14),
            (44100, speech(65, 44100, 11.0), "I=-14:TP=-1:LRA=11:dual_mono=true"),
            (48000, music(66, 48000, 8.0, 6), ""),
        ] {
            let ch = input.len();
            let what = format!("{rate} Hz, {ch} ch, '{args}'");
            let json = if args.is_empty() { "print_format=json".into() } else { format!("{args}:print_format=json") };
            // ffmpeg's result at 192 kHz and back at the input rate
            let theirs = ffmpeg_filter(&format!("loudnorm={json}"), &[(rate, &input)], ch, &[]).unwrap();
            let back =
                ffmpeg_filter(&format!("loudnorm={json}"), &[(rate, &input)], ch, &["-ar", &rate.to_string()]).unwrap();
            let (r, st) = run_loudnorm(args, rate, &input, Chunk::Fixed(1024));
            assert_eq!(r.rate, R, "{what}: dynamic mode puts out 192 kHz");
            assert_eq!(r.samples(), theirs.planes[0].len(), "{what}: length");
            let ours_back = run("aresample", &rate.to_string(), R, &r.planes, Chunk::Fixed(8192));
            assert_eq!(ours_back.samples(), back.planes[0].len(), "{what}: length at the input rate");
            for c in 0..ch {
                let p = psnr_db(&r.planes[c], &theirs.planes[c]);
                let same = r.planes[c].iter().zip(&theirs.planes[c]).all(|(a, b)| a.to_bits() == b.to_bits());
                report(&format!("loudnorm, {what}, channel {c} at 192 kHz"), same, p);
                if swr_bit_exact() {
                    assert!(same, "{what}, channel {c}: not the bits of ffmpeg at 192 kHz ({p:.1} dB)");
                } else {
                    // rounding noise of the resampler, through the gain of the filter
                    assert!(p >= 80.0, "{what}, channel {c}: PSNR {p:.1} dB at 192 kHz");
                }
                let p = psnr_db(&ours_back.planes[c], &back.planes[c]);
                let bound = if swr_bit_exact() { 110.0 } else { 80.0 };
                assert!(p >= bound, "{what}, channel {c}: PSNR {p:.1} dB at the input rate");
            }
            for (name, a, b, rate) in
                [("192 kHz", &r.planes, &theirs.planes, R), ("input rate", &ours_back.planes, &back.planes, rate)]
            {
                let (x, y) = (measure(rate, a), measure(rate, b));
                eprintln!(
                    "{what} @ {name}: I {:.3} / {:.3}  LRA {:.3} / {:.3}  TP {:.3} / {:.3}",
                    x.0, y.0, x.1, y.1, x.2, y.2
                );
                assert!((x.0 - y.0).abs() <= 0.1, "{what} @ {name}: integrated {} vs ffmpeg {}", x.0, y.0);
                assert!((x.1 - y.1).abs() <= 0.1, "{what} @ {name}: range {} vs ffmpeg {}", x.1, y.1);
                assert!((x.2 - y.2).abs() <= 0.1, "{what} @ {name}: true peak {} vs ffmpeg {}", x.2, y.2);
            }
            assert_same_report(&st, &theirs.stderr, 0.1, &what);
        }
    }

    // ----- without ffmpeg --------------------------------------------------------------------

    #[test]
    fn frames_and_batches_do_not_change_the_result() {
        // the frame-by-frame path and the batched path are the same computation
        for (args, input) in
            [(T14, music(71, R, 9.7, 2)), ("I=-12:TP=-2", clipped(72, R, 7.25)), ("", music(73, R, 5.0, 6))]
        {
            let (a, da) = run_core(args, &input, true);
            let (b, db) = run_core(args, &input, false);
            for (x, y) in a.iter().zip(&b) {
                assert!(x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
            }
            assert_eq!(da.meter_in.blocks, db.meter_in.blocks);
            assert_eq!(da.meter_in.shorts, db.meter_in.shorts);
            assert_eq!(da.meter_out.blocks, db.meter_out.blocks);
            assert_eq!(da.meter_out.shorts, db.meter_out.shorts);
            assert_eq!(da.meter_out.peak, db.meter_out.peak);
        }
        // and the filter does not care how its input is cut up, with or without resampling
        for (rate, input) in
            [(R, music(74, R, 6.1, 2)), (48000, music(75, 48000, 6.1, 2)), (44100, speech(76, 44100, 2.2))]
        {
            let (a, sa) = run_loudnorm(T14, rate, &input, Chunk::Whole);
            for chunk in [Chunk::Fixed(1024), Chunk::Random(3), Chunk::Fixed(77_777)] {
                let (b, sb) = run_loudnorm(T14, rate, &input, chunk);
                assert_same(&a.planes, &b.planes, "chunking");
                assert_eq!(sa, sb);
                b.assert_contiguous();
            }
            assert_eq!(a.samples(), (input[0].len() as u64 * R as u64).div_ceil(rate as u64) as usize);
            assert_eq!(a.start_secs(), Some(0.0));
        }
    }

    #[test]
    fn dynamic_mode_hits_the_target() {
        let input = music(81, 48000, 20.0, 2);
        let (r, st) = run_loudnorm("I=-16:TP=-1.5:LRA=11", 48000, &input, Chunk::Fixed(4096));
        assert!(!st.linear);
        assert!((st.output_i + 16.0).abs() < 1.0, "output I {}", st.output_i);
        assert!(st.output_tp <= -1.5 + 1e-9, "output TP {}", st.output_tp);
        assert!(st.output_lra <= st.input_lra + 0.5);
        assert!((st.target_offset - (-16.0 - st.output_i)).abs() < 1e-12);
        let peak = r.planes.iter().map(|c| peak(c)).fold(0.0, f64::max);
        assert!(peak <= 10f64.powf(-1.5 / 20.0) + 1e-7, "sample peak {peak}");
        // the report agrees with an independent meter on the output
        let (i, _, tp) = measure(R, &r.planes);
        assert!((i - st.output_i).abs() < 0.1, "I {i} vs reported {}", st.output_i);
        assert!((tp - st.output_tp).abs() < 0.2, "TP {tp} vs reported {}", st.output_tp);
    }

    #[test]
    fn linear_mode_is_one_gain() {
        let rate = 48000;
        let input = music(82, rate, 12.0, 2);
        let args =
            "I=-23:LRA=20:TP=-1:measured_I=-17.4:measured_LRA=9.5:measured_TP=-6.2:measured_thresh=-27.9:offset=0.7";
        let (r, st) = run_loudnorm(args, rate, &input, Chunk::Random(2));
        assert!(st.linear);
        assert_eq!(r.rate, rate);
        // the offset option is not part of the linear gain
        let g = 10f64.powf((-23.0 + 17.4) / 20.0);
        for (x, y) in input[0].iter().zip(&r.planes[0]) {
            assert_eq!(*y, (*x as f64 * g) as f32);
        }
        assert!((st.output_i - st.input_i - (-23.0 + 17.4)).abs() < 0.11);
        // not linear when the peak or the range target cannot be met, or when asked not to
        for other in [
            args.replace("LRA=20", "LRA=5"),
            args.replace("measured_TP=-6.2", "measured_TP=5"),
            format!("{args}:linear=false"),
        ] {
            let (r, st) = run_loudnorm(&other, rate, &input, Chunk::Whole);
            assert!(!st.linear, "{other}");
            assert_eq!(r.rate, R);
        }
        // nor without all four measurements
        let (_, st) =
            run_loudnorm("I=-23:measured_I=-17.4:measured_LRA=9.5:measured_TP=-6.2", rate, &input, Chunk::Whole);
        assert!(!st.linear);
    }

    #[test]
    fn odd_input_is_handled() {
        for (rate, chs, n) in [
            (48000u32, 1usize, 0usize),
            (48000, 2, 100),
            (8000, 1, 8000),
            (44100, 8, 30000),
            (48000, 2, 150_000),
            (R, 3, 1),
        ] {
            let silence = vec![vec![0f32; n]; chs];
            let (r, st) = run_loudnorm("", rate, &silence, Chunk::Random(1));
            assert_eq!(r.samples(), (n as u64 * R as u64).div_ceil(rate as u64) as usize);
            assert!(r.planes.iter().all(|c| c.iter().all(|v| *v == 0.0)));
            assert_eq!(st.input_i, f64::NEG_INFINITY);
            assert_eq!(st.input_thresh, -70.0);
            let noisy: Vec<Vec<f32>> = (0..chs).map(|c| noise(c as u64 + 1, n, 0.1)).collect();
            let (r, _) = run_loudnorm("", rate, &noisy, Chunk::Random(1));
            assert!(r.planes.iter().all(|c| c.iter().all(|v| v.is_finite())));
        }
        assert!(registry().make_filter("loudnorm", "stats_file=x.json").is_err());
        assert!(registry().make_filter("loudnorm", "I=-3").is_err());
    }

    #[test]
    fn report_formats() {
        let mut s = LoudnormStats {
            input_i: -9.05,
            input_tp: -9.03,
            input_lra: 0.0,
            input_thresh: -19.05,
            output_i: -24.03,
            output_tp: 0.5,
            output_lra: 0.0,
            output_thresh: -34.03,
            linear: false,
            target_offset: 0.03,
        };
        let t = s.summary();
        assert!(t.starts_with("Input Integrated:     -9.1 LUFS\nInput True Peak:      -9.0 dBTP\nInput LRA:             0.0 LU\nInput Threshold:     -19.1 LUFS\n\nOutput Integrated:   -24.0 LUFS\nOutput True Peak:     +0.5 dBTP\n"), "{t}");
        assert!(t.ends_with("Normalization Type:   Dynamic\nTarget Offset:        +0.0 LU"), "{t}");
        let j = s.json();
        assert!(j.contains("\t\"input_i\" : \"-9.05\",\n\t\"input_tp\" : \"-9.03\",\n"), "{j}");
        // the output peak (alone) is printed with its sign
        assert!(j.contains("\t\"output_tp\" : \"+0.50\",\n"), "{j}");
        assert!(j.contains("\t\"normalization_type\" : \"dynamic\",\n\t\"target_offset\" : \"0.03\"\n}"), "{j}");
        s.input_i = f64::NEG_INFINITY;
        s.target_offset = f64::INFINITY;
        s.output_tp = f64::NEG_INFINITY;
        s.linear = true;
        let j = s.json();
        assert!(j.contains("\"input_i\" : \"-inf\"") && j.contains("\"target_offset\" : \"inf\""), "{j}");
        assert!(j.contains("\"output_tp\" : \"-inf\"") && j.contains("\"linear\""), "{j}");
        let t = s.summary();
        assert!(t.contains("Input Integrated:     -inf LUFS") && t.contains("Target Offset:        +inf LU"), "{t}");
    }

    // ----- the meter ---------------------------------------------------------------------------

    fn as_f64(x: &[Vec<f32>]) -> Vec<Vec<f64>> {
        x.iter().map(|c| c.iter().map(|v| *v as f64).collect()).collect()
    }

    #[test]
    fn meter_reads_reference_levels() {
        // EBU Tech 3341: a stereo 1 kHz sine at -23 dBFS reads -23 LUFS
        for rate in [48000u32, 44100, 96000, R] {
            let s = sine(1000.0, rate, rate as usize * 6, 10f64.powf(-23.0 / 20.0));
            let mut m = Meter::new(rate, 2, false);
            m.add_f32(&[s.clone(), s.clone()]);
            let (i, thresh) = m.integrated();
            assert!((i + 23.0).abs() < 0.1, "{rate}: {i}");
            assert!((thresh + 33.0).abs() < 0.1);
            assert!((m.shortterm() + 23.0).abs() < 0.1);
            assert!(m.range().abs() < 0.11);
            assert!((20.0 * m.peak().log10() + 23.0).abs() < 0.01);
            // one channel alone is 3 LU less; counted twice it is the same again
            let mut m = Meter::new(rate, 1, false);
            m.add_f32(&[s.clone()]);
            assert!((m.integrated().0 + 26.01).abs() < 0.1);
            let mut m = Meter::new(rate, 1, true);
            m.add_f32(&[s]);
            assert!((m.integrated().0 + 23.0).abs() < 0.1);
        }
        // -20 LUFS then -30 LUFS: a range of 10 LU
        let rate = 48000;
        let mut s = sine(1000.0, rate, rate as usize * 20, 10f64.powf(-20.0 / 20.0));
        s.extend(sine(1000.0, rate, rate as usize * 20, 10f64.powf(-30.0 / 20.0)));
        let mut m = Meter::new(rate, 2, false);
        m.add_f32(&[s.clone(), s]);
        assert!((m.range() - 10.0).abs() < 0.5, "{}", m.range());
    }

    #[test]
    fn channel_weights_follow_the_channel_count() {
        use Role::*;
        assert_eq!(channel_roles(1, false), [Front]);
        assert_eq!(channel_roles(1, true), [Dual]);
        assert_eq!(channel_roles(2, true), [Front, Front]);
        assert_eq!(channel_roles(3, false), [Front, Front, Front]);
        assert_eq!(channel_roles(4, false), [Front, Front, Surround, Surround]);
        assert_eq!(channel_roles(5, false), [Front, Front, Front, Surround, Surround]);
        assert_eq!(channel_roles(6, false), [Front, Front, Front, Unused, Surround, Surround]);
        assert_eq!(channel_roles(8, false), [Front, Front, Front, Unused, Surround, Surround, Unused, Unused]);
        // the fourth of six channels (LFE) does not count, the fifth counts 1.41 times
        let rate = 48000;
        let s = sine(1000.0, rate, rate as usize * 4, 0.1);
        let z = vec![0f32; s.len()];
        let level = |at: usize| {
            let mut x = vec![z.clone(); 6];
            x[at] = s.clone();
            let mut m = Meter::new(rate, 6, false);
            m.add_f32(&x);
            m.integrated().0
        };
        assert_eq!(level(3), f64::NEG_INFINITY);
        assert!((level(4) - level(0) - 10.0 * 1.41f64.log10()).abs() < 0.11);
    }

    /// The meter's definition, spelled out: a ring buffer as long as the 3 s window, a
    /// block's energy summed in buffer order.
    struct RingMeter {
        ring: Vec<Vec<f64>>,
        index: usize,
        state: Vec<[f64; 4]>,
        b: [f64; 5],
        a: [f64; 5],
    }

    impl RingMeter {
        fn add(&mut self, src: &[Vec<f64>], from: usize, n: usize) {
            for i in from..from + n {
                for (c, s) in src.iter().enumerate() {
                    self.ring[c][self.index] = k_step(&self.b, &self.a, &mut self.state[c], s[i]);
                }
                self.index += 1;
                if self.index == self.ring[0].len() {
                    self.index = 0;
                }
            }
        }
        fn energy(&self, frames: usize) -> f64 {
            let len = self.ring[0].len();
            let mut sum = 0.0;
            for line in &self.ring {
                let mut s = 0.0;
                if self.index < frames {
                    for v in &line[..self.index] {
                        s = fma(*v, *v, s);
                    }
                    for v in &line[len - (frames - self.index)..] {
                        s = fma(*v, *v, s);
                    }
                } else {
                    for v in &line[self.index - frames..self.index] {
                        s = fma(*v, *v, s);
                    }
                }
                sum += s;
            }
            sum / frames as f64
        }
    }

    #[test]
    fn block_sums_follow_the_ring_order() {
        // 22052 Hz: 100 ms is 2205 samples and the ring holds 31 of them, not 30
        for rate in [8000u32, 22052, 48000] {
            let mut m = Meter::new(rate, 2, false);
            let hop = m.hop;
            let mut reference =
                RingMeter { ring: vec![vec![0.0; m.ring]; 2], index: 0, state: vec![[0.0; 4]; 2], b: m.b, a: m.a };
            let src = as_f64(&[noise(1, rate as usize * 9, 0.5), program(2, rate, rate as usize * 9)]);
            let mut rng = Rng::new(rate as u64);
            let mut pos = 0;
            let mut checked = 0;
            while pos < src[0].len() {
                // mostly whole frames, sometimes anything
                let k = if rng.range(0, 3) == 0 { rng.range(1, 3 * hop) } else { hop }.min(src[0].len() - pos);
                m.take(&src.iter().map(|c| &c[pos..pos + k]).collect::<Vec<_>>());
                reference.add(&src, pos, k);
                pos += k;
                for frames in [hop * 4, hop * 30] {
                    if pos >= frames {
                        let (x, y) = (m.block_energy(m.written, frames), reference.energy(frames));
                        assert_eq!(x.to_bits(), y.to_bits(), "{rate} Hz, {frames} samples ending at {pos}");
                        checked += 1;
                    }
                }
            }
            assert!(checked > 100);
        }
    }

    #[test]
    fn histogram_bins() {
        let t = bins();
        assert_eq!(t.index(t.bound[0]), 0);
        assert_eq!(t.index(t.bound[1]), 1);
        assert_eq!(t.index(t.bound[1] * (1.0 - 1e-12)), 0);
        assert_eq!(t.index(t.bound[999]), 999);
        assert_eq!(t.index(1e30), 999);
        // bin centres are 0.05 LU above the lower edge
        assert!((energy_to_loudness(t.energy[0]) + 69.95).abs() < 1e-9);
        assert!((energy_to_loudness(t.bound[470]) + 23.0).abs() < 1e-9);
        assert_eq!(t.gate_start(0.0), 0);
        assert_eq!(t.gate_start(t.energy[5]), 5);
        assert_eq!(t.gate_start(t.energy[5] * 1.0001), 6);
    }

    /// Not a test: prints where the time goes. `cargo test --release -p fffmpeg-afilters
    /// loudnorm_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn loudnorm_speed() {
        use std::time::Instant;
        let secs = 60;
        let n = R as usize * secs;
        let input: Vec<Vec<f32>> = (0..2).map(|c| program(c as u64 + 1, R, n)).collect();
        let src = as_f64(&input);
        let s: Vec<&[f64]> = src.iter().map(|c| c.as_slice()).collect();
        let best = |f: &mut dyn FnMut()| {
            (0..3)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min)
        };
        let (b, a) = k_coefficients(R as f64);
        for lanes in [1usize, 2, 4] {
            let mut dst = vec![vec![0.0f64; n]; lanes];
            let mut st = vec![[0.0f64; 4]; lanes];
            let t = best(&mut || {
                let mut l: Vec<FilterLane<'_>> = st
                    .iter_mut()
                    .zip(dst.iter_mut())
                    .enumerate()
                    .map(|(i, (state, dst))| FilterLane { state, src: s[i % 2], dst })
                    .collect();
                k_filter_all(&b, &a, &mut l);
            });
            eprintln!("K filter, {lanes} lanes: {:.2} ns per sample and lane", t * 1e9 / (n * lanes) as f64);
        }
        let mut acc = [0.0; LANES];
        let lanes: Vec<&[f64]> = (0..LANES).map(|l| &src[l % 2][l * HOP..]).map(|x| &x[..n / 2]).collect();
        let t = best(&mut || fold_squares::<LANES>(&mut acc, &lanes));
        eprintln!(
            "sum of squares, {LANES} lanes: {:.3} ns per sample and lane ({})",
            t * 1e9 / (n / 2 * LANES) as f64,
            acc[0]
        );
        for no_batch in [true, false] {
            let t = best(&mut || {
                run_core("I=-16", &input, no_batch);
            });
            eprintln!(
                "core, batched {}: {:.1} ns per stereo frame ({:.2} s per minute)",
                !no_batch,
                t * 1e9 / n as f64,
                t
            );
        }
        let t = Instant::now();
        let (r, _) = run_loudnorm("I=-16", R, &input, Chunk::Fixed(4096));
        let total = t.elapsed().as_secs_f64();
        eprintln!(
            "filter: {:.1} ns per stereo frame ({total:.2} s per minute), {} samples",
            total * 1e9 / n as f64,
            r.samples()
        );
    }
}
