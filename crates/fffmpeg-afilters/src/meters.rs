//! `drmeter` (dynamic range by the rules of the "TT DR meter") and `replaygain`
//! (ReplayGain 1.0: the coefficients are those of the specification).
use crate::util::{desc, simple, Ctx, Dsp, O};
use fffmpeg_core::{flog, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result};

/// `%g`
fn general(v: f64) -> String {
    if !v.is_finite() {
        return if v.is_nan() { "nan".into() } else { format!("{v}") };
    }
    let e = format!("{v:.5e}");
    let exponent: i32 = e.split('e').nth(1).and_then(|x| x.parse().ok()).unwrap_or(0);
    let trim = |s: &str| match s.contains('.') {
        true => s.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => s.to_string(),
    };
    if (-4..6).contains(&exponent) {
        trim(&format!("{v:.*}", (5 - exponent) as usize))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(e.split('e').next().unwrap_or("0")), exponent.abs())
    }
}

// ---------------------------------------------------------------------------------------
// drmeter
// ---------------------------------------------------------------------------------------

/// Levels are counted in steps of 16-bit samples.
const LEVELS: usize = 32768;

#[derive(Clone)]
struct Range {
    peak: f64,
    square: f64,
    samples: usize,
    blocks: usize,
    /// How often each level occurred, and the two highest peaks.
    rms: Vec<u32>,
    peaks: [usize; 2],
}

impl Range {
    fn finish_block(&mut self) {
        let level = |v: f64| ((v * LEVELS as f64).round() as usize).min(LEVELS);
        self.rms[level((2.0 * self.square / self.samples as f64).sqrt())] += 1;
        let peak = level(self.peak);
        if peak > self.peaks[0] {
            self.peaks = [peak, self.peaks[0]];
        } else {
            self.peaks[1] = self.peaks[1].max(peak);
        }
        (self.peak, self.square, self.samples) = (0.0, 0.0, 0);
    }

    /// The second highest peak over the mean level of the loudest fifth of the blocks.
    fn result(&self) -> f64 {
        let loud = (0.2 * self.blocks as f64).round();
        let (mut sum, mut n) = (0.0, 0.0);
        for (level, &count) in self.rms.iter().enumerate().rev() {
            n += count as f64;
            sum += count as f64 * (level as f64 / LEVELS as f64).powi(2);
            if n >= loud {
                break;
            }
        }
        if loud == 0.0 {
            return f64::NAN;
        }
        20.0 * (self.peaks[1] as f64 / LEVELS as f64 / (sum / loud).sqrt()).log10()
    }
}

struct DrMeter {
    length: f64,
    block: usize,
    channels: Vec<Range>,
}

fn make_drmeter(o: &Options) -> Result<Box<dyn Filter>> {
    simple(DrMeter { length: O(o).num_in(&["length"], 3.0, 0.01, 10.0)?, block: 0, channels: Vec::new() })
}

impl Dsp for DrMeter {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.block = ((self.length * rate as f64) as usize).max(1);
        let empty = Range { peak: 0.0, square: 0.0, samples: 0, blocks: 0, rms: vec![0; LEVELS + 1], peaks: [0; 2] };
        self.channels = vec![empty; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        for (x, c) in ch.iter().zip(&mut self.channels) {
            for &v in x {
                if c.samples == self.block {
                    c.blocks += 1;
                    c.finish_block();
                }
                let v = v as f64;
                c.peak = c.peak.max(v.abs());
                c.square += v * v;
                c.samples += 1;
            }
        }
    }
    fn finish(&mut self) {
        // (as in ffmpeg: a stream that ends with a full block has no result)
        if self.channels.iter().any(|c| c.samples == self.block || c.samples == 0) {
            flog::info("drmeter", "No data, dynamic range not measurable");
            return;
        }
        let mut sum = 0.0;
        for (i, c) in self.channels.iter_mut().enumerate() {
            c.finish_block();
            let dr = c.result();
            sum += dr;
            flog::info("drmeter", &format!("Channel {}: DR: {}", i + 1, general(dr)));
        }
        flog::info("drmeter", &format!("Overall DR: {}", general(sum / self.channels.len().max(1) as f64)));
    }
}

// ---------------------------------------------------------------------------------------
// replaygain
// ---------------------------------------------------------------------------------------

/// Numerator and denominator of the equal loudness filter and of the high-pass behind it.
struct Weighting {
    b: [f64; 11],
    a: [f64; 10],
    hb: [f64; 3],
    ha: [f64; 2],
}

const AT_44100: Weighting = Weighting {
    b: [
        0.05418656406430,
        -0.02911007808948,
        -0.00848709379851,
        -0.00851165645469,
        -0.00834990904936,
        0.02245293253339,
        -0.02596338512915,
        0.01624864962975,
        -0.00240879051584,
        0.00674613682247,
        -0.00187763777362,
    ],
    a: [
        -3.47845948550071,
        6.36317777566148,
        -8.54751527471874,
        9.47693607801280,
        -8.81498681370155,
        6.85401540936998,
        -4.39470996079559,
        2.19611684890774,
        -0.75104302451432,
        0.13149317958808,
    ],
    hb: [0.98500175787242, -1.97000351574484, 0.98500175787242],
    ha: [-1.96977855582618, 0.97022847566350],
};

const AT_48000: Weighting = Weighting {
    b: [
        0.03857599435200,
        -0.02160367184185,
        -0.00123395316851,
        -0.00009291677959,
        -0.01655260341619,
        0.02161526843274,
        -0.02074045215285,
        0.00594298065125,
        0.00306428023191,
        0.00012025322027,
        0.00288463683916,
    ],
    a: [
        -3.84664617118067,
        7.81501653005538,
        -11.34170355132042,
        13.05504219327545,
        -12.28759895145294,
        9.48293806319790,
        -5.87257861775999,
        2.75465861874613,
        -0.86984376593551,
        0.13919314567432,
    ],
    hb: [0.98621192462708, -1.97242384925416, 0.98621192462708],
    ha: [-1.97223372919527, 0.97261396931306],
};

#[derive(Default)]
struct Weighted {
    x: [f64; 11],
    y: [f64; 10],
    hx: [f64; 3],
    hy: [f64; 2],
}

impl Weighted {
    fn step(&mut self, w: &Weighting, v: f64) -> f64 {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        self.x.rotate_right(1);
        self.x[0] = v;
        let y = dot(&self.x, &w.b) - dot(&self.y, &w.a);
        self.y.rotate_right(1);
        self.y[0] = y;
        self.hx.rotate_right(1);
        self.hx[0] = y;
        let z = dot(&self.hx, &w.hb) - dot(&self.hy, &w.ha);
        self.hy = [z, self.hy[0]];
        z
    }
}

struct ReplayGain {
    weighting: &'static Weighting,
    window: usize,
    state: [Weighted; 2],
    sum: f64,
    samples: usize,
    peak: f32,
    /// Windows by loudness, in steps of 0.01 dB below a gain of 64 dB.
    levels: Vec<u32>,
}

/// Bins of the loudness histogram, 120 dB.
const LOUDNESS: usize = 12000;

fn make_replaygain(_o: &Options) -> Result<Box<dyn Filter>> {
    let dsp = ReplayGain {
        weighting: &AT_44100,
        window: 0,
        state: Default::default(),
        sum: 0.0,
        samples: 0,
        peak: 0.0,
        levels: vec![0; LOUDNESS],
    };
    Ok(Box::new(Stereo(simple(dsp)?)))
}

impl ReplayGain {
    fn finish_window(&mut self) {
        if self.samples == 0 {
            return;
        }
        // (the offset is ffmpeg's level of the reference, measured)
        let level = 10.0 * (self.sum / self.samples as f64 / 2.0 + 1e-37).log10() + 90.30899869919435 - 0.8437;
        self.levels[((level * 100.0).round().max(0.0) as usize).min(LOUDNESS - 1)] += 1;
        (self.sum, self.samples) = (0.0, 0);
    }
}

impl Dsp for ReplayGain {
    fn setup(&mut self, rate: u32, _channels: usize) -> Result<()> {
        self.weighting = match rate {
            44100 => &AT_44100,
            48000 => &AT_48000,
            _ => {
                return Err(Error::unsupported(format!(
                    "replaygain: a sample rate of {rate} is not supported, use aresample=44100 or 48000 before it"
                )))
            }
        };
        self.window = rate as usize / 20;
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let [l, r] = ch else { return };
        for (&l, &r) in l.iter().zip(r.iter()) {
            self.peak = self.peak.max(l.abs()).max(r.abs());
            for (s, v) in self.state.iter_mut().zip([l, r]) {
                self.sum += s.step(self.weighting, v as f64).powi(2);
            }
            self.samples += 1;
            if self.samples == self.window {
                self.finish_window();
            }
        }
    }
    fn finish(&mut self) {
        self.finish_window();
        let total: u32 = self.levels.iter().sum();
        // the level that the loudest twentieth reaches
        let goal = total.div_ceil(20);
        let mut n = 0;
        let mut at = 0;
        for (i, count) in self.levels.iter().enumerate().rev() {
            n += count;
            if n >= goal {
                at = i;
                break;
            }
        }
        let at = if total == 0 { 0 } else { at };
        flog::info("replaygain", &format!("track_gain = {:+.2} dB", 64.0 - at as f64 / 100.0));
        flog::info("replaygain", &format!("track_peak = {:.6}", self.peak));
    }
}

/// Puts a converter to stereo in front of a filter.
struct Stereo(Box<dyn Filter>);

impl Filter for Stereo {
    fn inputs(&self) -> Vec<MediaType> {
        self.0.inputs()
    }
    fn outputs(&self) -> Vec<MediaType> {
        self.0.outputs()
    }
    fn fixed_audio_input(&self) -> (Option<u32>, Option<u16>) {
        (None, Some(2))
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.first().is_some_and(|i| i.channels != 2) {
            return Err(Error::arg("the filter needs a stereo input"));
        }
        self.0.configure(inputs)
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        self.0.push(pad, frame, out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.0.flush(out)
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc("drmeter", "Measure audio dynamic range.", "A->A", &["length"], make_drmeter));
    reg.add_filter(desc("replaygain", "ReplayGain scanner.", "A->A", &[], make_replaygain));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_like_printf() {
        for (v, s) in
            [(-3.925_511, "-3.92551"), (0.31494, "0.31494"), (12.0, "12"), (1e-5, "1e-05"), (1.5e7, "1.5e+07")]
        {
            assert_eq!(general(v), s);
        }
        assert_eq!(general(f64::NAN), "nan");
    }

    /// Blocks of a square wave; results printed by ffmpeg 8.1.2.
    #[test]
    fn dynamic_range() {
        let mut quiet = vec![0.1; 8];
        quiet.splice(0..0, [1.0, 0.9]);
        for (levels, expect) in [(vec![1.0, 0.9, 0.1, 0.1], -3.92551), (quiet, -0.915209)] {
            let mut m = DrMeter { length: 0.1, block: 0, channels: Vec::new() };
            m.setup(8000, 1).unwrap();
            let x: Vec<f32> =
                (0..levels.len() * 800).map(|i| levels[i / 800] * if i / 10 % 2 == 0 { 1.0 } else { -1.0 }).collect();
            m.run(&mut [x], &Ctx { rate: 8000, pos: 0, t: 0.0, pts: None, tb: fffmpeg_core::Rational::new(1, 8000) });
            m.run(
                &mut [vec![0.05; 100]],
                &Ctx { rate: 8000, pos: 0, t: 0.0, pts: None, tb: fffmpeg_core::Rational::new(1, 8000) },
            );
            m.channels[0].finish_block();
            assert!((m.channels[0].result() - expect).abs() < 1e-4, "{}", m.channels[0].result());
        }
    }
}
