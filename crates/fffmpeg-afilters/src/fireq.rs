//! Linear-phase FIR equalizers: `firequalizer` (arbitrary gain curve) and
//! `superequalizer` (18 fixed bands), on a shared FFT overlap-save convolution engine.
use crate::fft::{bessel_i0, sinc, Fft, Window};
use crate::util::{audio_frame, audio_inputs, desc, into_f32, planes, pts_in_samples, O};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result};
use rayon::prelude::*;

// ---------------------------------------------------------------------------------------
// convolution engine
// ---------------------------------------------------------------------------------------

/// Streaming FIR convolution (uniform overlap-save). Blocks are aligned to absolute
/// sample positions, so the result does not depend on the input chunking.
pub struct FirConvolver {
    /// Kernel length.
    k: usize,
    /// FFT size and hop (`n - k + 1`).
    n: usize,
    hop: usize,
    fft: Fft,
    /// Kernel spectra, one per channel (or a single shared one), in bit-reversed order.
    spectra: Vec<(Vec<f32>, Vec<f32>)>,
    /// `Some((gain, delay))` when every kernel is a scaled unit impulse: exact path.
    delta: Option<(f32, usize)>,
    /// Per channel: the last `k - 1` input samples followed by the pending new ones.
    buf: Vec<Vec<f32>>,
}

impl FirConvolver {
    /// `kernels`: one kernel for all channels, or one per channel (all the same length).
    pub fn new(kernels: &[Vec<f32>], channels: usize) -> Result<FirConvolver> {
        let k = kernels.first().map_or(0, |v| v.len());
        if k == 0 || kernels.iter().any(|v| v.len() != k) || (kernels.len() != 1 && kernels.len() != channels) {
            return Err(Error::arg("FIR: invalid kernel set"));
        }
        if k > 1 << 22 {
            return Err(Error::arg("FIR: kernel too long"));
        }
        // A block of `n` gives `n - k + 1` new samples for one transform pair. At
        // twice the kernel that can be as little as half the block; at four times it
        // is three quarters and more, which costs less per sample as long as the
        // block stays in the cache.
        let n = (2 * k).next_power_of_two().max(1024);
        let n = if 4 * k > n && 2 * n <= 1 << 18 { 2 * n } else { n };
        let fft = Fft::new(n);
        let spectra = kernels
            .iter()
            .map(|h| {
                let mut re = vec![0.0f32; n];
                let mut im = vec![0.0f32; n];
                fft.forward_real(h, &mut re, &mut im);
                // in the order the transform without reordering leaves a spectrum
                fft.scramble(&mut re);
                fft.scramble(&mut im);
                (re, im)
            })
            .collect();
        // exact path for "gain * delayed impulse" kernels
        let mut delta = None;
        let first = &kernels[0];
        let nz: Vec<usize> = (0..k).filter(|&i| first[i] != 0.0).collect();
        if nz.len() == 1 && kernels.iter().all(|h| h == first) {
            delta = Some((first[nz[0]], nz[0]));
        } else if nz.is_empty() {
            delta = Some((0.0, 0));
        }
        Ok(FirConvolver { k, n, hop: n - k + 1, fft, spectra, delta, buf: vec![vec![0.0; k - 1]; channels] })
    }

    /// Feed input; returns the convolution output that is complete so far. Overall the
    /// output is `input * kernel` (same start, `k - 1` samples longer after `finish`).
    pub fn process(&mut self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        for (b, i) in self.buf.iter_mut().zip(input) {
            b.extend_from_slice(i);
        }
        self.run_blocks(false)
    }

    /// End of input: returns the remaining output including the `k - 1` sample tail.
    pub fn finish(&mut self) -> Vec<Vec<f32>> {
        let pending = self.buf.first().map_or(0, |b| b.len() - (self.k - 1));
        let want = pending + self.k - 1;
        if want == 0 {
            return vec![Vec::new(); self.buf.len()];
        }
        let padded = want.div_ceil(self.hop) * self.hop;
        for b in &mut self.buf {
            let l = b.len();
            b.resize(l + padded - pending, 0.0);
        }
        let mut out = self.run_blocks(true);
        for o in &mut out {
            o.truncate(want);
        }
        out
    }

    /// Blocks go through the transform two at a time, one as the real and one as the
    /// imaginary part: the kernel is real, so the two do not mix and one transform
    /// pair does the work of two. Pairs are (even, odd) by absolute block number, so
    /// before the end only an even number of blocks is taken.
    fn run_blocks(&mut self, last: bool) -> Vec<Vec<f32>> {
        let (k, n, hop) = (self.k, self.n, self.hop);
        let pending = self.buf.first().map_or(0, |b| b.len() - (k - 1));
        let blocks = if last { pending / hop } else { pending / hop & !1 };
        if blocks == 0 {
            return vec![Vec::new(); self.buf.len()];
        }
        let (fft, spectra, delta) = (&self.fft, &self.spectra, self.delta);
        let work = |(c, b): (usize, &mut Vec<f32>)| -> Vec<f32> {
            let mut out = Vec::with_capacity(blocks * hop);
            if let Some((g, d)) = delta {
                // y[t] = g * x[t - d]; buf[i] is x at (i - (k-1)) relative to the block start
                let total = blocks * hop;
                out.extend(b[k - 1 - d..k - 1 - d + total].iter().map(|x| x * g));
            } else {
                let (hr, hi) = &spectra[if spectra.len() == 1 { 0 } else { c }];
                let (hr, hi) = (&hr[..n], &hi[..n]);
                let mut re = vec![0.0f32; n];
                let mut im = vec![0.0f32; n];
                for blk in (0..blocks).step_by(2) {
                    let start = blk * hop;
                    let pair = blk + 1 < blocks;
                    re.copy_from_slice(&b[start..start + n]);
                    if pair {
                        im.copy_from_slice(&b[start + hop..start + hop + n]);
                    } else {
                        im.fill(0.0);
                    }
                    fft.forward_scrambled(&mut re, &mut im);
                    for (((xr, xi), hr), hi) in re.iter_mut().zip(im.iter_mut()).zip(hr).zip(hi) {
                        let (r, i) = (*xr, *xi);
                        *xr = r * hr - i * hi;
                        *xi = r * hi + i * hr;
                    }
                    fft.inverse_scrambled(&mut re, &mut im);
                    out.extend_from_slice(&re[k - 1..]);
                    if pair {
                        out.extend_from_slice(&im[k - 1..]);
                    }
                }
            }
            b.drain(..blocks * hop);
            out
        };
        // other threads only for work that is worth waking them
        if self.buf.len() > 1 && delta.is_none() && blocks * n >= 1 << 20 {
            self.buf.par_iter_mut().enumerate().map(work).collect()
        } else {
            self.buf.iter_mut().enumerate().map(work).collect()
        }
    }
}

/// How the convolution output is turned into the filter's output stream.
#[derive(Clone, Copy, Debug)]
struct Framing {
    /// Samples dropped from the start (delay compensation).
    head_trim: usize,
    /// Output length is `input + extra`.
    extra: usize,
}

type Designer = Box<dyn Fn(u32, usize) -> Result<(Vec<Vec<f32>>, Framing)> + Send>;

struct FirFilter {
    design: Designer,
    who: &'static str,
    conv: Option<FirConvolver>,
    framing: Framing,
    rate: u32,
    channels: usize,
    total_in: i64,
    /// Convolution samples seen so far (before trimming) and samples emitted.
    produced: i64,
    emitted: i64,
    first_pts: Option<i64>,
    done: bool,
}

impl FirFilter {
    fn new(who: &'static str, design: Designer) -> Box<dyn Filter> {
        Box::new(FirFilter {
            design,
            who,
            conv: None,
            framing: Framing { head_trim: 0, extra: 0 },
            rate: 0,
            channels: 0,
            total_in: 0,
            produced: 0,
            emitted: 0,
            first_pts: None,
            done: false,
        })
    }
    fn emit(&mut self, mut data: Vec<Vec<f32>>, limit: Option<i64>, out: &mut FilterOutput) {
        let n = data.first().map_or(0, |c| c.len()) as i64;
        let skip = (self.framing.head_trim as i64 - self.produced).clamp(0, n) as usize;
        self.produced += n;
        let mut keep = n as usize - skip;
        if let Some(l) = limit {
            keep = keep.min((l - self.emitted).max(0) as usize);
        }
        if keep == 0 {
            return;
        }
        for c in &mut data {
            c.truncate(skip + keep);
            c.drain(..skip);
        }
        let pts = self.first_pts.unwrap_or(0) + self.emitted;
        self.emitted += keep as i64;
        out.push((0, audio_frame(data, self.rate, Some(pts))));
    }
}

impl Filter for FirFilter {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, self.who)?;
        self.rate = i.sample_rate;
        self.channels = i.channels as usize;
        let (kernels, framing) = (self.design)(self.rate, self.channels)?;
        self.conv = Some(FirConvolver::new(&kernels, self.channels)?);
        self.framing = framing;
        Ok(vec![LinkInfo::audio(i.sample_rate, i.channels)])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if a.channels() != self.channels {
            return Err(Error::invalid("channel count changed"));
        }
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        self.total_in += a.samples() as i64;
        let conv = self.conv.as_mut().ok_or_else(|| Error::invalid("filter not configured"))?;
        let data = conv.process(planes(&a));
        self.emit(data, None, out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let Some(conv) = self.conv.as_mut() else { return Ok(()) };
        let mut data = conv.finish();
        // make sure there is enough material for `input + extra` samples
        let limit = self.total_in + self.framing.extra as i64;
        let have = self.produced + data.first().map_or(0, |c| c.len()) as i64 - self.framing.head_trim as i64;
        if have < limit {
            for c in &mut data {
                let l = c.len();
                c.resize(l + (limit - have) as usize, 0.0);
            }
        }
        if self.total_in > 0 {
            self.emit(data, Some(limit), out);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// firequalizer
// ---------------------------------------------------------------------------------------

/// Parse `entry(f, g); entry(f, g); ...`.
fn parse_entries(s: &str) -> Result<Vec<(f64, f64)>> {
    let mut v = Vec::new();
    for part in s.split(';') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let inner = p
            .strip_prefix("entry")
            .map(|r| r.trim())
            .and_then(|r| r.strip_prefix('('))
            .and_then(|r| r.strip_suffix(')'))
            .ok_or_else(|| Error::arg(format!("firequalizer: bad gain entry '{p}'")))?;
        let (f, g) = inner.split_once(',').ok_or_else(|| Error::arg(format!("firequalizer: bad gain entry '{p}'")))?;
        v.push((crate::util::parse_num(f)?, crate::util::parse_num(g)?));
    }
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(v)
}

/// Piecewise interpolation through the gain entries (flat outside the range).
fn interpolate(entries: &[(f64, f64)], f: f64, log_freq: bool, cubic: bool) -> f64 {
    let (Some(first), Some(last)) = (entries.first(), entries.last()) else { return 0.0 };
    if f <= first.0 {
        return first.1;
    }
    if f >= last.0 {
        return last.1;
    }
    let i = entries.partition_point(|e| e.0 <= f) - 1;
    let (a, b) = (entries[i], entries[i + 1]);
    let x = |v: f64| if log_freq { v.max(1e-9).ln() } else { v };
    let t = (x(f) - x(a.0)) / (x(b.0) - x(a.0)).max(1e-30);
    if !cubic {
        return a.1 + (b.1 - a.1) * t;
    }
    // Catmull-Rom through the neighbouring entries (end points repeat)
    let p0 = if i > 0 { entries[i - 1].1 } else { a.1 };
    let p3 = if i + 2 < entries.len() { entries[i + 2].1 } else { b.1 };
    let (p1, p2) = (a.1, b.1);
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)
}

fn make_firequalizer(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let gain_src = o.string(&["gain"], "gain_interpolate(f)");
    // The core expression parser has no user functions: the two interpolators are
    // supported in their canonical form `…_interpolate(f)` via variables.
    let squeezed: String = gain_src.chars().filter(|c| !c.is_whitespace()).collect();
    let expr_src = squeezed.replace("gain_interpolate(f)", "GAININTERP").replace("cubic_interpolate(f)", "CUBICINTERP");
    if expr_src.contains("_interpolate(") {
        return Err(Error::unsupported(
            "firequalizer: gain_interpolate()/cubic_interpolate() are only supported with the argument 'f'",
        ));
    }
    let expr = Expr::parse(&expr_src, &["f", "sr", "ch", "chid", "chs", "chlayout", "GAININTERP", "CUBICINTERP"])?;
    let entries = match o.raw(&["gain_entry"]) {
        Some(e) => parse_entries(e)?,
        None => Vec::new(),
    };
    let delay = o.num_in(&["delay"], 0.01, 0.0, 1e10)?;
    let wfunc = o.choice(
        &["wfunc"],
        &[
            "rectangular",
            "hann",
            "hamming",
            "blackman",
            "nuttall3",
            "mnuttall3",
            "nuttall",
            "bnuttall",
            "bharris",
            "tukey",
        ],
        1,
    )?;
    let multi = o.flag(&["multi"], false);
    let zero_phase = o.flag(&["zero_phase"], false);
    let scale = o.choice(&["scale"], &["linlin", "linlog", "loglin", "loglog"], 1)?;
    if o.flag(&["min_phase"], false) {
        return Err(Error::unsupported("firequalizer: min_phase is not supported"));
    }
    o.num_in(&["accuracy"], 5.0, 0.0, 1e10)?;
    let window = match wfunc {
        0 => Window::Rect,
        1 => Window::Hann,
        2 => Window::Hamming,
        3 => Window::Blackman,
        4 | 5 | 6 => Window::Nuttall,
        7 => Window::BlackmanNuttall,
        8 => Window::BlackmanHarris,
        _ => Window::Tukey,
    };
    Ok(FirFilter::new(
        "firequalizer",
        Box::new(move |rate, channels| {
            let d = (delay * rate as f64).round() as usize;
            if d > 1 << 21 {
                return Err(Error::arg("firequalizer: delay too large"));
            }
            let k = 2 * d + 1;
            let nfft = (8 * k).next_power_of_two().max(8192);
            let fft = crate::fft::Fft64::new(nfft);
            let win = window.coefficients(k);
            let (log_freq, log_gain) = (scale >= 2, scale == 1 || scale == 3);
            let design_for = |ch: usize| -> Result<Vec<f32>> {
                let mut re = vec![0.0f64; nfft];
                let mut im = vec![0.0f64; nfft];
                for b in 0..=nfft / 2 {
                    let f = b as f64 * rate as f64 / nfft as f64;
                    let gi = interpolate(&entries, f, log_freq, false);
                    let ci = interpolate(&entries, f, log_freq, true);
                    let g = expr.eval(&[f, rate as f64, ch as f64, ch as f64, channels as f64, 0.0, gi, ci]);
                    let lin = if log_gain { 10f64.powf(g / 20.0) } else { g };
                    if !lin.is_finite() {
                        return Err(Error::arg(format!("firequalizer: gain is not finite at {f} Hz")));
                    }
                    re[b] = lin;
                    if b > 0 && b < nfft / 2 {
                        re[nfft - b] = lin;
                    }
                }
                fft.inverse(&mut re, &mut im);
                // zero-phase impulse response is centred on index 0 (wrapping)
                Ok((0..k)
                    .map(|i| {
                        let n = i as i64 - d as i64;
                        (re[n.rem_euclid(nfft as i64) as usize] * win[i] as f64) as f32
                    })
                    .collect())
            };
            let kernels =
                if multi { (0..channels).map(design_for).collect::<Result<Vec<_>>>()? } else { vec![design_for(0)?] };
            // ffmpeg delays the audio by `delay` and appends the whole filter tail;
            // zero_phase compensates the delay (here: by trimming instead of negative pts).
            let framing =
                if zero_phase { Framing { head_trim: d, extra: d } } else { Framing { head_trim: 0, extra: 2 * d } };
            Ok((kernels, framing))
        }),
    ))
}

// ---------------------------------------------------------------------------------------
// superequalizer
// ---------------------------------------------------------------------------------------

/// Upper edges of the 18 bands (the last band extends to Nyquist).
const SUPEREQ_EDGES: [f64; 17] = [
    65.406392, 92.498606, 130.81278, 184.99721, 261.62557, 369.99442, 523.25113, 739.9884, 1046.5023, 1479.9768,
    2093.0045, 2959.9536, 4186.0091, 5919.9072, 8372.0181, 11839.814, 16744.036,
];

fn make_superequalizer(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let mut gains = [1.0f64; 18];
    for (i, g) in gains.iter_mut().enumerate() {
        let name = format!("{}b", i + 1);
        *g = o.num_in(&[name.as_str()], 1.0, 0.0, 20.0)?;
    }
    Ok(FirFilter::new(
        "superequalizer",
        Box::new(move |rate, _channels| {
            // 8191-tap linear-phase FIR: the sum of ideal band filters under a Kaiser window
            const K: usize = 8191;
            let d = K / 2;
            let mut h = vec![0.0f32; K];
            if gains.iter().all(|g| *g == gains[0]) {
                h[d] = gains[0] as f32;
            } else {
                let nyq = rate as f64 / 2.0;
                let beta = 0.1102 * (96.0 - 8.7);
                let i0 = bessel_i0(beta);
                for (i, v) in h.iter_mut().enumerate() {
                    let n = i as f64 - d as f64;
                    let mut s = 0.0;
                    let mut lo = 0.0f64;
                    for (b, g) in gains.iter().enumerate() {
                        let hi = if b < 17 { SUPEREQ_EDGES[b].min(nyq) } else { nyq };
                        if hi > lo {
                            // ideal band-pass lo..hi (normalised to the sample rate)
                            let (fl, fh) = (2.0 * lo / rate as f64, 2.0 * hi / rate as f64);
                            s += g * (fh * sinc(fh * n) - fl * sinc(fl * n));
                        }
                        lo = hi.max(lo);
                    }
                    let x = n / (d as f64 + 1.0);
                    let w = bessel_i0(beta * (1.0 - x * x).max(0.0).sqrt()) / i0;
                    *v = (s * w) as f32;
                }
            }
            // like ffmpeg: output delayed by 4095 samples, same length as the input
            Ok((vec![h], Framing { head_trim: 0, extra: 0 }))
        }),
    ))
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "firequalizer",
        "Finite Impulse Response Equalizer.",
        "A->A",
        &["gain", "gain_entry", "delay", "accuracy", "wfunc", "fixed", "multi", "zero_phase", "scale"],
        make_firequalizer,
    ));
    reg.add_filter(desc("superequalizer", "Apply 18 band equalization filter.", "A->A", &[], make_superequalizer));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn convolver_matches_direct_convolution() {
        let mut rng = crate::util::Rng::new(5);
        for k in [1usize, 2, 17, 600, 1500] {
            let h: Vec<f32> = (0..k).map(|_| rng.bipolar() as f32 * 0.2).collect();
            let x = noise(k as u64, 5000, 0.5);
            let mut c = FirConvolver::new(&[h.clone()], 1).unwrap();
            let mut y = Vec::new();
            for chunk in x.chunks(777) {
                y.extend(c.process(&[chunk.to_vec()]).remove(0));
            }
            y.extend(c.finish().remove(0));
            assert_eq!(y.len(), x.len() + k - 1, "k={k}");
            for t in (0..y.len()).step_by(37) {
                let mut e = 0.0f64;
                for (j, hv) in h.iter().enumerate() {
                    if t >= j && t - j < x.len() {
                        e += *hv as f64 * x[t - j] as f64;
                    }
                }
                assert!((y[t] as f64 - e).abs() < 2e-5, "k={k} t={t}: {} vs {e}", y[t]);
            }
        }
    }

    #[test]
    fn flat_settings_are_exact() {
        let x = vec![noise(1, 30000, 0.5), noise(2, 30000, 0.5)];
        // superequalizer with all bands at 1: a pure 4095-sample delay, same length
        let r = run_chunk_invariant("superequalizer", "", 44100, &x);
        assert_eq!(r.samples(), 30000);
        assert!(r.planes[0][..4095].iter().all(|v| *v == 0.0));
        assert_eq!(&r.planes[0][4095..], &x[0][..30000 - 4095]);
        // firequalizer default: 0 dB everywhere = delay of 441 samples
        let r = run_chunk_invariant("firequalizer", "", 44100, &x);
        assert_eq!(r.samples(), 30000 + 882);
        let d = max_abs_diff(&r.planes[1][441..30441], &x[1]);
        assert!(d < 2e-6, "{d}");
        // zero_phase removes the delay
        let r = run_chunk_invariant("firequalizer", "zero_phase=1", 44100, &x);
        assert_eq!(r.samples(), 30441);
        assert!(max_abs_diff(&r.planes[0][..30000], &x[0]) < 2e-6);
        assert_eq!(r.frames[0].0, Some(0));
    }

    #[test]
    fn firequalizer_response() {
        let rate = 48000;
        let n = 48000;
        let args = "gain='if(lt(f,2000), 0, -40)':zero_phase=1";
        for (f, want_db) in [(500.0, 0.0), (1000.0, 0.0), (4000.0, -40.0), (10000.0, -40.0)] {
            let x = vec![sine(f, rate, n, 0.5)];
            let r = run("firequalizer", args, rate, &x, Chunk::Random(1));
            let g = 20.0 * (tone_amplitude(&r.planes[0][4000..40000], f, rate as f64) / 0.5).log10();
            assert!((g - want_db).abs() < 0.5, "{f} Hz: {g:.2} dB, wanted {want_db}");
        }
        // gain entries, linear interpolation in dB over linear frequency
        let args = "gain_entry='entry(1000,0);entry(3000,-20)':zero_phase=1:delay=0.02";
        for (f, want_db) in [(500.0, 0.0), (2000.0, -10.0), (6000.0, -20.0)] {
            let x = vec![sine(f, rate, n, 0.5)];
            let r = run("firequalizer", args, rate, &x, Chunk::Random(1));
            let g = 20.0 * (tone_amplitude(&r.planes[0][4000..40000], f, rate as f64) / 0.5).log10();
            assert!((g - want_db).abs() < 0.3, "{f} Hz: {g:.2} dB, wanted {want_db}");
        }
        assert!(registry().make_filter("firequalizer", "gain=bogus(f)").is_err());
        assert!(registry().make_filter("firequalizer", "min_phase=1").is_err());
    }

    #[test]
    fn superequalizer_bands() {
        let rate = 44100;
        let n = 44100;
        let args = "1b=4:3b=0.25:17b=2";
        for (f, want) in
            [(30.0, 4.0), (78.0, 1.0), (110.0, 0.25), (160.0, 1.0), (1000.0, 1.0), (14000.0, 2.0), (19000.0, 1.0)]
        {
            let x = vec![sine(f, rate, n, 0.2)];
            let r = run("superequalizer", args, rate, &x, Chunk::Random(1));
            let g = tone_amplitude(&r.planes[0][12000..40000], f, rate as f64) / 0.2;
            assert!((g / want - 1.0).abs() < 0.06, "{f} Hz: gain {g:.3}, wanted {want}");
        }
        assert!(registry().make_filter("superequalizer", "1b=30").is_err());
    }

    #[test]
    fn vs_ffmpeg() {
        let x = vec![program(1, 44100, 30000), noise(2, 30000, 0.3)];
        if let Some(t) = ffmpeg_af("superequalizer=1b=2:5b=0.5:12b=3:18b=0.1", 44100, &x) {
            let r = run("superequalizer", "1b=2:5b=0.5:12b=3:18b=0.1", 44100, &x, Chunk::Random(2));
            assert_eq!(r.samples(), t[0].len());
            for c in 0..2 {
                let snr = snr_db(&t[c], &r.planes[c]);
                eprintln!("superequalizer vs ffmpeg ch{c}: {snr:.1} dB");
                assert!(snr > 30.0, "superequalizer agreement {snr} dB");
            }
        }
        for args in [
            "gain='if(lt(f,1000),0,-20)'",
            "gain_entry='entry(100,0);entry(1000,-12);entry(8000,3)'",
            "gain=-6",
            "gain='-f/2000':delay=0.02:wfunc=blackman",
        ] {
            let Some(t) = ffmpeg_af(&format!("firequalizer={args}"), 44100, &x) else { return };
            let r = run("firequalizer", args, 44100, &x, Chunk::Random(2));
            assert_eq!(r.samples(), t[0].len(), "firequalizer={args}");
            for c in 0..2 {
                let snr = snr_db(&t[c], &r.planes[c]);
                eprintln!("firequalizer={args} vs ffmpeg ch{c}: {snr:.1} dB");
                assert!(snr > 40.0, "firequalizer={args}: agreement {snr} dB");
            }
        }
    }
}
