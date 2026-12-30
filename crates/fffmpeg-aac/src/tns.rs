//! Temporal noise shaping (ISO/IEC 14496-3, 4.6.9), the encoder's side for long blocks.
//!
//! Where a sound begins or ends inside a block, its spectrum can be predicted from line to line.
//! The encoder sends the rest of that prediction; the decoder's filter then gives the noise of the
//! quantiser the envelope of the sound, instead of spreading it evenly over the block.

/// The highest order for AAC-LC.
pub const MAX_ORDER: usize = 12;
/// Bits of a coefficient: steps of asin(k) in 16 parts.
const RES: u32 = 4;

/// A filter must lower the energy of the lines at least by this factor.
const MIN_GAIN: f64 = 1.2;
/// ... and the decoder's side of it may raise that of noise at most by this one.
const MAX_NOISE_GAIN: f32 = 10.0;
/// How much the envelope is smoothed, at least and at most (the deviation of the window over the
/// autocorrelation is one over this many lines).
const FINEST: f64 = 0.2;
const COARSEST: f64 = 1.5;

/// The filter of one channel and block, from `start` (a scalefactor band) to the end.
#[derive(Clone, Copy, Debug, Default)]
pub struct Filter {
    /// 0: none.
    pub order: usize,
    pub start: usize,
    /// The reflection coefficients as they are sent.
    pub index: [i8; MAX_ORDER],
}

/// The reflection coefficient that `i` stands for.
fn reflection(i: i8) -> f32 {
    let half = if i >= 0 { -0.5 } else { 0.5 };
    let steps = ((1 << (RES - 1)) as f32 + half) / std::f32::consts::FRAC_PI_2;
    (i as f32 / steps).sin()
}

fn index(k: f32) -> i8 {
    let half = if k >= 0.0 { -0.5 } else { 0.5 };
    let steps = ((1 << (RES - 1)) as f32 + half) / std::f32::consts::FRAC_PI_2;
    ((k.clamp(-1.0, 1.0).asin() * steps).round() as i32).clamp(-(1 << (RES - 1)), (1 << (RES - 1)) - 1) as i8
}

/// Look for a filter for the lines of the bands `start..end` (with the energies `en`) that is
/// worth its bits.
pub fn find(spec: &[f32], off: &[u16], en: &[f32], start: usize, end: usize) -> Filter {
    let none = Filter::default();
    let (lo, hi) = (off[start] as usize, off[end] as usize);
    if hi < lo + 4 * MAX_ORDER {
        return none;
    }
    // every band counts the same, or the loudest would decide alone
    let mut x = [0.0f32; 1024];
    let x = &mut x[..hi - lo];
    for b in start..end {
        let (from, to) = (off[b] as usize, off[b + 1] as usize);
        let scale = ((to - from) as f32 / en[b].max(1.0)).sqrt();
        for i in from..to {
            x[i - lo] = spec[i] * scale;
        }
    }
    let mut r = [0.0f64; MAX_ORDER + 1];
    for (k, r) in r.iter_mut().enumerate() {
        let sum: f32 = x[k..].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        *r = sum as f64;
    }
    if r[0] <= 0.0 {
        return none;
    }
    // an envelope that is smoothed until the filter amplifies little enough
    let mut w = FINEST;
    while w < COARSEST {
        let (f, g) = levinson(&r, w, start);
        if g < MIN_GAIN {
            return none;
        }
        if f.noise_gain() <= MAX_NOISE_GAIN {
            return f;
        }
        w *= 1.5;
    }
    none
}

/// The filter for the autocorrelation `r`, and its prediction gain.
fn levinson(r: &[f64; MAX_ORDER + 1], w: f64, start: usize) -> (Filter, f64) {
    let mut a = [0.0f64; MAX_ORDER + 1];
    let r: [f64; MAX_ORDER + 1] = std::array::from_fn(|k| r[k] * (-0.5 * (w * k as f64).powi(2)).exp());
    let mut left = r[0];
    let mut f = Filter { order: 0, start, index: [0; MAX_ORDER] };
    for m in 1..=MAX_ORDER {
        let sum: f64 = r[m] + (1..m).map(|i| a[i] * r[m - i]).sum::<f64>();
        let q = index((-sum / left) as f32);
        let k = reflection(q) as f64;
        f.index[m - 1] = q;
        if q != 0 {
            f.order = m;
        }
        let old = a;
        for i in 1..m {
            a[i] = old[i] + k * old[m - i];
        }
        a[m] = k;
        left *= 1.0 - k * k;
    }
    (f, r[0] / left)
}

impl Filter {
    /// The coefficients of the direct form, `[k]` for the line `k` places back.
    fn direct(&self) -> [f32; MAX_ORDER + 1] {
        let mut a = [0.0f32; MAX_ORDER + 1];
        for m in 1..=self.order {
            let k = reflection(self.index[m - 1]);
            let old = a;
            for i in 1..m {
                a[i] = old[i] + k * old[m - i];
            }
            a[m] = k;
        }
        a
    }

    /// Replace the lines by what the prediction leaves of them.
    pub fn apply(&self, x: &mut [f32]) {
        let a = self.direct();
        let a = &a[1..=self.order];
        for n in (0..x.len()).rev() {
            let past: f32 = a.iter().zip(x[..n].iter().rev()).map(|(a, x)| a * x).sum();
            x[n] += past;
        }
    }

    /// How much the decoder's filter amplifies the energy of noise.
    pub fn noise_gain(&self) -> f32 {
        let a = self.direct();
        let mut h = [0.0f32; 200];
        let mut sum = 0.0;
        for n in 0..h.len() {
            let past: f32 = (1..=self.order.min(n)).map(|k| a[k] * h[n - k]).sum();
            h[n] = if n == 0 { 1.0 } else { -past };
            sum += h[n] * h[n];
        }
        sum
    }

    /// The size of `tns_data` for a long block, without the flag that it is there.
    pub fn bits(&self) -> u32 {
        if self.order == 0 {
            0
        } else {
            2 + 1 + 6 + 5 + 2 + RES * self.order as u32
        }
    }

    /// Write `tns_data` for a long block with `bands` bands in the table of the sample rate.
    pub fn write(&self, w: &mut fffmpeg_core::bits::BitWriter, bands: usize) {
        w.put(2, 1); // one filter
        w.put(1, RES - 3);
        w.put(6, (bands - self.start) as u32);
        w.put(5, self.order as u32);
        w.put(2, 0); // upwards; all bits of the coefficients are sent
        for &i in &self.index[..self.order] {
            w.put(RES, i as u32 & ((1 << RES) - 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spectrum of a click at `at` (0 to 1) in the block: a cosine over the lines.
    fn click(at: f32) -> Vec<f32> {
        (0..1024).map(|k| 1000.0 * (std::f32::consts::PI * at * (k as f32 + 0.5)).cos()).collect()
    }

    fn energies(x: &[f32], off: &[u16]) -> Vec<f32> {
        off.windows(2).map(|w| x[w[0] as usize..w[1] as usize].iter().map(|v| v * v).sum()).collect()
    }

    #[test]
    fn the_decoders_filter_restores_the_lines() {
        let off = crate::tables::SWB_LONG[8];
        let x = click(0.3);
        let f = find(&x, off, &energies(&x, off), 0, 40);
        assert!(f.order > 0 && f.noise_gain() <= MAX_NOISE_GAIN);
        let n = off[40] as usize;
        let mut y = x.clone();
        f.apply(&mut y[..n]);
        let energy = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
        assert!(energy(&y[..n]) < 0.5 * energy(&x[..n]), "{} of {}", energy(&y[..n]), energy(&x[..n]));
        let a = f.direct();
        for i in 0..n {
            y[i] -= (1..=f.order.min(i)).map(|k| a[k] * y[i - k]).sum::<f32>();
        }
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 0.1));
    }

    #[test]
    fn no_filter_for_what_lasts() {
        let off = crate::tables::SWB_LONG[8];
        // a sound that lasts has lines without a relation
        let mut seed = 1u32;
        let mut x = vec![0.0f32; 1024];
        for v in &mut x {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (seed >> 16) as f32 - 32768.0;
        }
        assert_eq!(find(&x, off, &energies(&x, off), 0, 40).order, 0);
        assert_eq!(find(&[0.0; 1024], off, &[0.0; 40], 0, 40).order, 0);
    }
}
