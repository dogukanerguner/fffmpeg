//! How much noise in a sub-band matters.
//!
//! A sub-band is as wide as several critical bands at low frequencies, and its noise is
//! heard in the quietest of them. So the lower sub-bands are split into spectral lines
//! first, critical bands collect their energy, and masking works between those.
use super::filterbank::{SLOTS, SUBBANDS};
use super::frame::PARTS;
use std::f64::consts::PI;

/// Time slots of a frame.
const TIMES: usize = PARTS * SLOTS;
/// Spectral lines of a sub-band.
const LINES: usize = TIMES / 2;
/// Sub-bands that are split into lines.
const SPLIT: usize = 8;
/// Critical bands, enough for 24 kHz.
const BARKS: usize = 25;

/// 0 asks for the smallest error, 1 for noise that follows the masking threshold. (Found
/// by measuring music and speech at 48 to 384 kbit/s.)
const FOLLOW: f32 = 0.7;
/// Masking from the critical band below, from the one above, and within one.
const UP: f32 = 0.1;
const DOWN: f32 = 0.002;
const WITHIN: f32 = 0.5;

pub struct Masking {
    /// Windowed cosines and sines, by time and line.
    waves: [[[f32; LINES]; 2]; TIMES],
    /// Critical band of each line.
    line_band: [[u8; LINES]; SPLIT],
    /// Share of each sub-band in each critical band.
    share: [[f32; BARKS]; SUBBANDS],
    /// Threshold in quiet as energy.
    quiet: [f32; BARKS],
}

fn bark(hz: f64) -> f64 {
    13.0 * (0.00076 * hz).atan() + 3.5 * (hz / 7500.0).powi(2).atan()
}

/// Threshold in quiet (Terhardt) as a power, for playback with full scale at 96 dB.
fn quiet(hz: f64) -> f64 {
    let f = (hz / 1000.0).max(0.1);
    let db = 3.64 * f.powf(-0.8) - 6.5 * (-0.6 * (f - 3.3).powi(2)).exp() + 0.001 * f.powi(4);
    10f64.powf((db.min(70.0) - 96.0) / 10.0)
}

impl Masking {
    pub fn new(sample_rate: u32) -> Masking {
        let width = sample_rate as f64 / (2 * SUBBANDS) as f64;
        let band = |hz: f64| (bark(hz) as usize).min(BARKS - 1);
        let waves = std::array::from_fn(|t| {
            let window = (PI * (t as f64 + 0.5) / TIMES as f64).sin().powi(2) * (8.0 / 3.0 / TIMES as f64 * 2.0).sqrt();
            let angle = |line: usize| PI * (t as f64 * (line as f64 + 0.5)) / LINES as f64;
            [
                std::array::from_fn(|i| (window * angle(i).cos()) as f32),
                std::array::from_fn(|i| (window * angle(i).sin()) as f32),
            ]
        });
        let line_band = std::array::from_fn(|k| {
            std::array::from_fn(|i| {
                // odd sub-bands come out upside down
                let i = if k % 2 == 0 { i } else { LINES - 1 - i };
                band((k as f64 + (i as f64 + 0.5) / LINES as f64) * width) as u8
            })
        });
        let mut share = [[0f32; BARKS]; SUBBANDS];
        for (k, share) in share.iter_mut().enumerate() {
            for i in 0..64 {
                share[band((k as f64 + (i as f64 + 0.5) / 64.0) * width)] += 1.0 / 64.0;
            }
        }
        let mut floor = [f64::MAX; BARKS];
        for i in 0..SUBBANDS * 64 {
            let hz = (i as f64 + 0.5) / 64.0 * width;
            let b = band(hz);
            floor[b] = floor[b].min(quiet(hz));
        }
        Masking { waves, line_band, share, quiet: floor.map(|f| (f.min(1.0) * TIMES as f64) as f32) }
    }

    /// Weight of noise power in each sub-band for a channel's sub-band samples and energies.
    pub fn weights(&self, samples: &[[[f32; SLOTS]; SUBBANDS]; PARTS], energy: &[f32; SUBBANDS]) -> [f32; SUBBANDS] {
        let mut bands = [0f32; BARKS];
        for k in 0..SPLIT {
            let mut lines = [[0f32; LINES]; 2];
            for (part, waves) in samples.iter().zip(self.waves.as_chunks::<SLOTS>().0) {
                for (&v, waves) in part[k].iter().zip(waves) {
                    for (sum, wave) in lines.iter_mut().zip(waves) {
                        sum.iter_mut().zip(wave).for_each(|(s, w)| *s += v * w);
                    }
                }
            }
            for (i, &b) in self.line_band[k].iter().enumerate() {
                bands[b as usize % BARKS] += lines[0][i] * lines[0][i] + lines[1][i] * lines[1][i];
            }
        }
        for k in SPLIT..SUBBANDS {
            for (b, s) in bands.iter_mut().zip(&self.share[k]) {
                *b += energy[k] * s;
            }
        }
        // masking between critical bands
        let mut mask = bands;
        for b in 1..BARKS {
            mask[b] = mask[b].max(mask[b - 1] * UP);
        }
        for b in (0..BARKS - 1).rev() {
            mask[b] = mask[b].max(mask[b + 1] * DOWN);
        }
        let weight: [f32; BARKS] = std::array::from_fn(|b| 1.0 / (mask[b] * WITHIN).max(self.quiet[b]));
        self.share.map(|share| {
            let w: f32 = share.iter().zip(&weight).map(|(s, w)| s * w).sum();
            w.powf(FOLLOW)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines of a sub-band have the energy of its samples.
    #[test]
    fn lines_keep_the_energy() {
        let m = Masking::new(48000);
        for line in 1..LINES - 1 {
            let x: [f32; TIMES] =
                std::array::from_fn(|t| (PI * t as f64 * (line as f64 + 0.3) / LINES as f64 + 0.4).cos() as f32);
            let power: f32 = (0..LINES)
                .map(|i| (0..2).map(|s| (0..TIMES).map(|t| x[t] * m.waves[t][s][i]).sum::<f32>().powi(2)).sum::<f32>())
                .sum();
            let want = x.iter().map(|v| v * v).sum::<f32>();
            assert!((power / want - 1.0).abs() < 0.35, "{line}: {power} {want}");
        }
    }
}
