//! `afftdn`: spectral noise reduction.
//!
//! A short-time Fourier transform (square-root Hann window, 75 % overlap) is weighted
//! per bin with a decision-directed Wiener gain that is limited to the requested
//! reduction, then overlap-added back. The filter is delay-compensated: the output
//! has exactly the input's length and timing.
use crate::fft::Fft;
use crate::util::{audio_frame, audio_inputs, desc, into_f32, parse_num, planes, pts_in_samples, O};
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result};

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "afftdn",
        "Denoise audio samples using FFT.",
        "A->A",
        &["noise_reduction", "noise_floor", "noise_type", "band_noise", "residual_floor", "track_noise"],
        make_afftdn,
    ));
}

#[derive(Clone, Copy, PartialEq)]
enum NoiseType {
    White,
    Vinyl,
    Shellac,
    Custom,
}

#[derive(Clone, Copy, PartialEq)]
enum OutMode {
    Input,
    Output,
    Noise,
}

/// Per-channel STFT state.
struct Chan {
    /// Pending input (starts with `n - hop` zeros of pre-roll).
    input: Vec<f32>,
    /// Overlap-add accumulator (`n` samples).
    ola: Vec<f32>,
    /// Finished output samples not yet emitted.
    ready: Vec<f32>,
    /// Noise power per bin (in windowed-FFT units).
    noise: Vec<f32>,
    /// Previous frame's `gain^2 * posterior SNR` (decision-directed estimate).
    prev: Vec<f32>,
    /// Recursively smoothed power spectrum (for noise tracking).
    smooth: Vec<f32>,
    /// Accumulator for `sample_noise`.
    sampled: Vec<f64>,
    sampled_frames: u32,
}

struct Afftdn {
    nr_db: f64,
    nf_db: f64,
    noise_type: NoiseType,
    band_noise: Vec<f64>,
    track_noise: bool,
    mode: OutMode,
    adaptivity: f32,
    floor_offset: f64,
    gain_smooth: usize,
    sampling: bool,

    rate: u32,
    n: usize,
    hop: usize,
    fft: Fft,
    window: Vec<f32>,
    chans: Vec<Chan>,
    /// Scratch buffers.
    re: Vec<f32>,
    im: Vec<f32>,
    gain: Vec<f32>,
    gain2: Vec<f32>,
    /// Samples still to drop from the start (latency compensation).
    skip: usize,
    received: u64,
    emitted: u64,
    first_pts: Option<i64>,
    done: bool,
}

fn make_afftdn(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let noise_type =
        match o.choice(&["noise_type", "nt"], &["white", "vinyl", "shellac", "custom", "w", "v", "s", "c"], 0)? % 4 {
            0 => NoiseType::White,
            1 => NoiseType::Vinyl,
            2 => NoiseType::Shellac,
            _ => NoiseType::Custom,
        };
    let mut band_noise = Vec::new();
    if let Some(bn) = o.raw(&["band_noise", "bn"]) {
        for p in bn.split(|c: char| c == ' ' || c == '|').filter(|p| !p.trim().is_empty()) {
            let v = parse_num(p).map_err(|_| Error::arg(format!("afftdn: invalid band noise '{p}'")))?;
            band_noise.push(v.clamp(-24.0, 24.0));
            if band_noise.len() == 15 {
                break;
            }
        }
    }
    let mode = match o.choice(&["output_mode", "om"], &["input", "output", "noise", "i", "o", "n"], 1)? % 3 {
        0 => OutMode::Input,
        1 => OutMode::Output,
        _ => OutMode::Noise,
    };
    // Accepted for compatibility; this implementation has no use for them.
    let _ = o.num_in(&["residual_floor", "rf"], -38.0, -80.0, -20.0)?;
    let _ = o.flag(&["track_residual", "tr"], false);
    let _ = o.choice(&["noise_link", "nl"], &["none", "min", "max", "average"], 1)?;
    let _ = o.num_in(&["band_multiplier", "bm"], 1.25, 0.2, 5.0)?;
    let sampling = o.choice(&["sample_noise", "sn"], &["none", "start", "stop", "begin", "end"], 0)? % 2 == 1;
    Ok(Box::new(Afftdn {
        nr_db: o.num_in(&["noise_reduction", "nr"], 12.0, 0.01, 97.0)?,
        nf_db: o.num_in(&["noise_floor", "nf"], -50.0, -80.0, -20.0)?,
        noise_type,
        band_noise,
        track_noise: o.flag(&["track_noise", "tn"], false),
        mode,
        adaptivity: o.num_in(&["adaptivity", "ad"], 0.5, 0.0, 1.0)? as f32,
        floor_offset: o.num_in(&["floor_offset", "fo"], 1.0, -2.0, 2.0)?,
        gain_smooth: o.int_in(&["gain_smooth", "gs"], 0, 0, 50)? as usize,
        sampling,
        rate: 0,
        n: 0,
        hop: 0,
        fft: Fft::new(1),
        window: Vec::new(),
        chans: Vec::new(),
        re: Vec::new(),
        im: Vec::new(),
        gain: Vec::new(),
        gain2: Vec::new(),
        skip: 0,
        received: 0,
        emitted: 0,
        first_pts: None,
        done: false,
    }))
}

/// Piecewise-linear interpolation over log-frequency of `(Hz, dB)` points.
fn interp_db(points: &[(f64, f64)], f: f64) -> f64 {
    let Some(first) = points.first() else { return 0.0 };
    if f <= first.0 {
        return first.1;
    }
    for w in points.windows(2) {
        if f <= w[1].0 {
            let t = (f.ln() - w[0].0.ln()) / (w[1].0.ln() - w[0].0.ln());
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    points[points.len() - 1].1
}

impl Afftdn {
    /// The configured noise power spectrum (per bin, in windowed-FFT units).
    fn noise_profile(&self) -> Vec<f32> {
        let n = self.n;
        let wsum: f64 = self.window.iter().map(|w| (*w as f64).powi(2)).sum();
        // `floor_offset` shifts the floor: 1 = as configured, each unit is 10 dB.
        let base = 10f64.powf(self.nf_db / 10.0 + (self.floor_offset - 1.0)) * wsum;
        let nyq = self.rate as f64 / 2.0;
        let shape: Vec<(f64, f64)> = match self.noise_type {
            NoiseType::White => vec![(20.0, 0.0)],
            NoiseType::Vinyl => vec![
                (30.0, 12.0),
                (100.0, 6.0),
                (500.0, 0.0),
                (2000.0, -2.0),
                (5000.0, -4.0),
                (10000.0, -6.0),
                (20000.0, -10.0),
            ],
            NoiseType::Shellac => vec![
                (30.0, 6.0),
                (200.0, 0.0),
                (1000.0, 2.0),
                (3000.0, 5.0),
                (6000.0, 6.0),
                (10000.0, 2.0),
                (20000.0, -6.0),
            ],
            NoiseType::Custom => {
                // 15 bands, log spaced from 60 Hz up to (at most) 18 kHz.
                let hi = nyq.min(18000.0).max(120.0);
                (0..15)
                    .map(|b| {
                        let f = 60.0 * (hi / 60.0).powf(b as f64 / 14.0);
                        (f, self.band_noise.get(b).copied().unwrap_or(0.0))
                    })
                    .collect()
            }
        };
        (0..=n / 2)
            .map(|k| {
                let f = k as f64 * self.rate as f64 / n as f64;
                (base * 10f64.powf(interp_db(&shape, f.max(1.0)) / 10.0)) as f32
            })
            .collect()
    }

    /// Process every complete STFT frame that is buffered.
    fn process(&mut self) {
        let (n, hop) = (self.n, self.hop);
        let bins = n / 2 + 1;
        let g_min = 10f64.powf(-self.nr_db / 20.0) as f32;
        // Decision-directed smoothing: `adaptivity` 0 = slow / smooth, 1 = instantaneous.
        let alpha = 0.995 - 0.2 * self.adaptivity * self.adaptivity;
        let norm = 0.5; // Hann (analysis * synthesis window) sums to 2 at 75 % overlap
        for ch in self.chans.iter_mut() {
            let mut pos = 0;
            while ch.input.len() - pos >= n {
                let frame = &ch.input[pos..pos + n];
                // (slices walked in step from here on: loops the compiler vectorises)
                for ((r, x), w) in self.re.iter_mut().zip(frame).zip(&self.window) {
                    *r = x * w;
                }
                self.im.fill(0.0);
                self.fft.forward(&mut self.re, &mut self.im);

                if self.sampling {
                    for k in 0..bins {
                        ch.sampled[k] += (self.re[k] * self.re[k] + self.im[k] * self.im[k]) as f64;
                    }
                    ch.sampled_frames += 1;
                }

                let spectrum = self.re[..bins].iter().zip(&self.im[..bins]);
                let state = ch.noise[..bins].iter().zip(&mut ch.prev[..bins]).zip(&mut ch.smooth[..bins]);
                for (((re, im), ((noise, prev), smooth)), gain) in spectrum.zip(state).zip(&mut self.gain[..bins]) {
                    let p = re * re + im * im;
                    let lambda = noise.max(1e-30);
                    // The noise power is over-estimated (x2.5) so that isolated noise
                    // peaks do not open the gain ("musical noise").
                    let gamma = p / (lambda * 2.5);
                    let xi = alpha * *prev + (1.0 - alpha) * (gamma - 1.0).max(0.0);
                    let g = (xi / (1.0 + xi)).max(g_min);
                    *prev = (g * g * gamma).min(1e12);
                    *gain = g;
                    *smooth += 0.2 * (p - *smooth);
                }
                if self.track_noise {
                    // Follow the smoothed spectrum: quickly downwards, slowly upwards, and
                    // upwards only where the bin is not a spectral peak (a tone standing
                    // out of its neighbourhood is signal, not noise).
                    const RADIUS: usize = 8;
                    let mut acc: f32 = ch.smooth[..bins.min(RADIUS + 1)].iter().sum();
                    for k in 0..bins {
                        let lo = k.saturating_sub(RADIUS);
                        let hi = (k + RADIUS).min(bins - 1);
                        let local = acc / (hi - lo + 1) as f32;
                        let target = ch.smooth[k] * 1.5;
                        let lambda = ch.noise[k];
                        if target < lambda {
                            ch.noise[k] = lambda + 0.1 * (target - lambda);
                        } else if ch.smooth[k] < 3.0 * local {
                            ch.noise[k] = (lambda * 1.05).min(target).max(1e-30);
                        }
                        if k + RADIUS + 1 < bins {
                            acc += ch.smooth[k + RADIUS + 1];
                        }
                        if k >= RADIUS {
                            acc -= ch.smooth[k - RADIUS];
                        }
                    }
                }
                if self.gain_smooth > 0 {
                    let r = self.gain_smooth;
                    for k in 0..bins {
                        let lo = k.saturating_sub(r);
                        let hi = (k + r).min(bins - 1);
                        let s: f32 = self.gain[lo..=hi].iter().sum();
                        self.gain2[k] = s / (hi - lo + 1) as f32;
                    }
                    self.gain[..bins].copy_from_slice(&self.gain2[..bins]);
                }
                match self.mode {
                    OutMode::Output => {}
                    OutMode::Input => self.gain[..bins].fill(1.0),
                    OutMode::Noise => {
                        for g in &mut self.gain[..bins] {
                            *g = 1.0 - *g;
                        }
                    }
                }
                // bin `k` and its mirror `n - k` take the same gain
                let (re_lo, re_hi) = self.re.split_at_mut(bins);
                let (im_lo, im_hi) = self.im.split_at_mut(bins);
                for ((r, i), g) in re_lo.iter_mut().zip(im_lo.iter_mut()).zip(&self.gain[..bins]) {
                    *r *= g;
                    *i *= g;
                }
                let mirrored = re_hi.iter_mut().rev().zip(im_hi.iter_mut().rev());
                for ((r, i), g) in mirrored.zip(&self.gain[1..bins]) {
                    *r *= g;
                    *i *= g;
                }
                self.fft.inverse(&mut self.re, &mut self.im);
                for ((o, r), w) in ch.ola.iter_mut().zip(&self.re).zip(&self.window) {
                    *o += r * w * norm;
                }
                ch.ready.extend_from_slice(&ch.ola[..hop]);
                ch.ola.copy_within(hop.., 0);
                ch.ola[n - hop..].fill(0.0);
                pos += hop;
            }
            ch.input.drain(..pos);
        }
    }

    /// Emit finished samples (dropping the pre-roll, never more than was received).
    fn emit(&mut self, out: &mut FilterOutput) {
        let avail = self.chans.first().map_or(0, |c| c.ready.len());
        let drop = self.skip.min(avail);
        self.skip -= drop;
        let take = ((avail - drop) as u64).min(self.received - self.emitted) as usize;
        if drop == 0 && take == 0 {
            return;
        }
        let mut data = Vec::with_capacity(self.chans.len());
        for c in self.chans.iter_mut() {
            data.push(c.ready[drop..drop + take].to_vec());
            c.ready.drain(..drop + take);
        }
        if take > 0 {
            let pts = self.first_pts.unwrap_or(0) + self.emitted as i64;
            self.emitted += take as u64;
            out.push((0, audio_frame(data, self.rate, Some(pts))));
        }
    }

    fn finish_sampling(&mut self) {
        for ch in self.chans.iter_mut() {
            if ch.sampled_frames > 0 {
                for (nz, s) in ch.noise.iter_mut().zip(&ch.sampled) {
                    *nz = (*s / ch.sampled_frames as f64).max(1e-30) as f32;
                }
            }
            ch.sampled.fill(0.0);
            ch.sampled_frames = 0;
        }
    }
}

impl Filter for Afftdn {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "afftdn")?;
        self.rate = i.sample_rate;
        // ~40 ms analysis window.
        self.n = ((i.sample_rate as f64 * 0.04) as usize).next_power_of_two().clamp(256, 16384);
        self.hop = self.n / 4;
        self.fft = Fft::new(self.n);
        let n = self.n;
        // Periodic square-root Hann: analysis * synthesis = Hann, which overlap-adds to a constant.
        self.window = (0..n)
            .map(|k| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos()).sqrt() as f32)
            .collect();
        self.re = vec![0.0; n];
        self.im = vec![0.0; n];
        self.gain = vec![0.0; n / 2 + 1];
        self.gain2 = vec![0.0; n / 2 + 1];
        let profile = self.noise_profile();
        self.chans = (0..i.channels as usize)
            .map(|_| Chan {
                input: vec![0.0; n - self.hop],
                ola: vec![0.0; n],
                ready: Vec::new(),
                noise: profile.clone(),
                prev: vec![0.0; n / 2 + 1],
                smooth: profile.clone(),
                sampled: vec![0.0; n / 2 + 1],
                sampled_frames: 0,
            })
            .collect();
        self.skip = n - self.hop;
        let mut o = LinkInfo::audio(i.sample_rate, i.channels);
        o.time_base = fffmpeg_core::Rational::new(1, i.sample_rate as i64);
        Ok(vec![o])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        let p = planes(&a);
        if p.len() != self.chans.len() {
            return Err(Error::invalid("afftdn: channel count changed"));
        }
        for (c, src) in self.chans.iter_mut().zip(p) {
            c.input.extend_from_slice(src);
        }
        self.received += a.samples() as u64;
        self.process();
        self.emit(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done || self.chans.is_empty() {
            return Ok(());
        }
        self.done = true;
        // Push enough silence through to complete every frame that overlaps real input.
        let pad = self.n + self.hop;
        for c in self.chans.iter_mut() {
            let l = c.input.len();
            c.input.resize(l + pad, 0.0);
        }
        self.process();
        self.emit(out);
        Ok(())
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        match name {
            "sample_noise" | "sn" => match arg.trim() {
                "start" | "begin" | "1" => {
                    for c in self.chans.iter_mut() {
                        c.sampled.fill(0.0);
                        c.sampled_frames = 0;
                    }
                    self.sampling = true;
                }
                "stop" | "end" | "2" => {
                    if self.sampling {
                        self.sampling = false;
                        self.finish_sampling();
                    }
                }
                "none" | "0" => self.sampling = false,
                other => return Err(Error::arg(format!("afftdn: invalid sample_noise value '{other}'"))),
            },
            "noise_reduction" | "nr" => self.nr_db = parse_num(arg)?.clamp(0.01, 97.0),
            "noise_floor" | "nf" => {
                self.nf_db = parse_num(arg)?.clamp(-80.0, -20.0);
                let p = self.noise_profile();
                for c in self.chans.iter_mut() {
                    c.noise = p.clone();
                }
            }
            "track_noise" | "tn" => self.track_noise = parse_num(arg)? != 0.0,
            "output_mode" | "om" => {
                self.mode = match arg.trim() {
                    "input" | "i" | "0" => OutMode::Input,
                    "output" | "o" | "1" => OutMode::Output,
                    "noise" | "n" | "2" => OutMode::Noise,
                    other => return Err(Error::arg(format!("afftdn: invalid output mode '{other}'"))),
                }
            }
            _ => return Err(Error::arg(format!("afftdn: unknown command '{name}'"))),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;

    const R: u32 = 44100;

    /// Uniform white noise with the given RMS level in dBFS.
    fn noise_db(seed: u64, n: usize, db: f64) -> Vec<f32> {
        noise(seed, n, 3f64.sqrt() * 10f64.powf(db / 20.0))
    }

    fn db(x: f64) -> f64 {
        20.0 * x.log10()
    }

    #[test]
    fn length_timing_and_chunking() {
        let x = vec![program(1, R, 30001), program(2, R, 30001)];
        let r = run_chunk_invariant("afftdn", "", R, &x);
        assert_eq!(r.samples(), 30001);
        assert_eq!(r.start_secs(), Some(0.0));
        // a start offset is preserved
        let o = run_graph("afftdn", "", &[In { rate: R, planes: &x, start: 12345 }], Chunk::Random(4)).unwrap();
        assert_eq!(o[0].frames[0].0, Some(12345));
        assert_eq!(o[0].samples(), 30001);
        // shorter than one window, and empty
        for n in [0usize, 1, 100, 511, 2048] {
            let x = vec![program(3, R, n)];
            let r = run("afftdn", "", R, &x, Chunk::Fixed(64));
            assert_eq!(r.samples(), n);
        }
    }

    #[test]
    fn passes_loud_programme_almost_untouched() {
        // Material far above the noise floor is reconstructed (overlap-add is transparent).
        let x = vec![sine(440.0, R, 40000, 0.5)];
        let r = run("afftdn", "nf=-80", R, &x, Chunk::Random(2));
        let snr = snr_db(&x[0][4000..36000], &r.planes[0][4000..36000]);
        assert!(snr > 55.0, "tone SNR {snr}");
        // input mode is an exact-ish identity through the STFT
        let x = vec![program(5, R, 30000)];
        let r = run("afftdn", "om=i", R, &x, Chunk::Random(2));
        let snr = snr_db(&x[0], &r.planes[0]);
        assert!(snr > 100.0, "identity SNR {snr}");
    }

    #[test]
    fn reduces_noise_by_about_nr_and_keeps_tone() {
        let n = 4 * R as usize;
        for (nr, nf) in [(12.0, -50.0), (24.0, -40.0), (6.0, -60.0)] {
            let nz = noise_db(9, n, nf);
            let args = format!("nr={nr}:nf={nf}");
            let r = run("afftdn", &args, R, &[nz.clone()], Chunk::Fixed(4096));
            let red = db(rms(&nz[R as usize..])) - db(rms(&r.planes[0][R as usize..]));
            eprintln!("afftdn {args}: noise reduced by {red:.2} dB");
            assert!((red - nr).abs() < 2.5, "nr={nr}: measured {red}");

            let tone = sine(1000.0, R, n, 0.25);
            let mixed: Vec<f32> = tone.iter().zip(&nz).map(|(a, b)| a + b).collect();
            let r = run("afftdn", &args, R, &[mixed.clone()], Chunk::Fixed(4096));
            let a_in = tone_amplitude(&mixed[R as usize..], 1000.0, R as f64);
            let a_out = tone_amplitude(&r.planes[0][R as usize..], 1000.0, R as f64);
            assert!(db(a_out / a_in).abs() < 0.5, "tone changed by {} dB", db(a_out / a_in));
            // residual (output minus tone) is well below the input noise
            let resid: Vec<f32> = r.planes[0].iter().zip(&tone).map(|(a, b)| a - b).collect();
            let red2 = db(rms(&nz[R as usize..])) - db(rms(&resid[R as usize..n - 4096]));
            eprintln!("afftdn {args}: noise under tone reduced by {red2:.2} dB");
            assert!(red2 > nr * 0.6, "noise under tone only reduced by {red2}");
        }
    }

    #[test]
    fn noise_mode_complements_output() {
        let n = 60000;
        let x: Vec<f32> = sine(700.0, R, n, 0.2).iter().zip(noise_db(4, n, -45.0)).map(|(a, b)| a + b).collect();
        let o = run("afftdn", "nf=-45", R, &[x.clone()], Chunk::Whole);
        let nz = run("afftdn", "nf=-45:om=n", R, &[x.clone()], Chunk::Whole);
        let sum: Vec<f32> = o.planes[0].iter().zip(&nz.planes[0]).map(|(a, b)| a + b).collect();
        assert!(snr_db(&x, &sum) > 90.0);
        // the removed part is mostly noise, not tone
        let a = tone_amplitude(&nz.planes[0][8000..], 700.0, R as f64);
        assert!(a < 0.01, "tone leaked into the noise output: {a}");
    }

    #[test]
    fn noise_types_tracking_and_sampling() {
        let n = 3 * R as usize;
        let nz = noise_db(21, n, -40.0);
        // tracking finds the real level even from a badly configured floor
        let fixed = run("afftdn", "nf=-60:nr=20", R, &[nz.clone()], Chunk::Whole);
        let tracked = run("afftdn", "nf=-60:nr=20:tn=1", R, &[nz.clone()], Chunk::Whole);
        let tail = 2 * R as usize;
        let a = db(rms(&nz[tail..])) - db(rms(&fixed.planes[0][tail..]));
        let b = db(rms(&nz[tail..])) - db(rms(&tracked.planes[0][tail..]));
        eprintln!("afftdn mis-set floor: fixed {a:.1} dB, tracked {b:.1} dB");
        assert!(b > a + 6.0 && b > 14.0);
        for args in [
            "nt=v",
            "nt=s",
            "nt=vinyl",
            "nt=c:bn=1 2 3 4 5 6 7 8 9 10 11 12 13 14 15",
            "nt=custom:bn=-3|4",
            "gs=5",
            "ad=1:fo=1.5",
        ] {
            let r = run("afftdn", args, R, &[nz.clone()], Chunk::Random(8));
            assert_eq!(r.samples(), n, "{args}");
            assert!(rms(&r.planes[0]) <= rms(&nz) * 1.001, "{args} must not amplify");
        }
        assert!(registry().make_filter("afftdn", "nr=200").is_err());
        assert!(registry().make_filter("afftdn", "nt=bogus").is_err());

        // sample_noise: learn the profile from a noise-only lead-in
        let reg = registry();
        let mut f = reg.make_filter("afftdn", "nf=-80:nr=20").unwrap();
        f.configure(&[fffmpeg_core::LinkInfo::audio(R, 1)]).unwrap();
        let mut out = Vec::new();
        f.command("sample_noise", "start").unwrap();
        f.push(0, crate::util::audio_frame(vec![nz[..R as usize].to_vec()], R, Some(0)), &mut out).unwrap();
        f.command("sample_noise", "stop").unwrap();
        f.push(0, crate::util::audio_frame(vec![nz[R as usize..].to_vec()], R, Some(R as i64)), &mut out).unwrap();
        f.flush(&mut out).unwrap();
        let mut y = Vec::new();
        for (_, fr) in out {
            y.extend_from_slice(&crate::util::planes(&fr.into_audio().unwrap())[0]);
        }
        assert_eq!(y.len(), n);
        let red = db(rms(&nz[tail..])) - db(rms(&y[tail..]));
        eprintln!("afftdn sampled profile: {red:.1} dB");
        assert!(red > 14.0, "sampled profile reduction {red}");
        assert!(f.command("bogus", "1").is_err());
    }
}
