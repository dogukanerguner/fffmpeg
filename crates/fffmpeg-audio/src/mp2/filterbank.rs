//! Polyphase analysis: 32 sub-bands.
//!
//! Twelve time slots go through the same operations side by side, which the compiler
//! turns into vector instructions.
use super::tables::WINDOW;
use std::sync::LazyLock;

pub const SUBBANDS: usize = 32;
/// Time slots of one scale factor.
pub const SLOTS: usize = 12;
/// Samples before the first one of a frame that the window reaches back to.
pub const OVERLAP: usize = 480;

type Lanes = [f32; SLOTS];

struct Tables {
    /// The window from its end.
    reversed: [f32; 512],
    /// 1 / (2 cos) of the butterflies of the DCTs of size 32, 16, 8, 4 and 2, in that order.
    secants: [f32; 31],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let sign = |i: usize| if (i / 64).is_multiple_of(2) { 1 } else { -1 };
    let reversed = std::array::from_fn(|i| {
        let i = 511 - i;
        let half = i.min(512 - i);
        (WINDOW[half] * sign(half) * sign(i)) as f32 / (1 << 21) as f32
    });
    let mut secants = [0.0; 31];
    let mut at = 0;
    for size in [32usize, 16, 8, 4, 2] {
        for k in 0..size / 2 {
            let angle = (2 * k + 1) as f64 * std::f64::consts::PI / (2 * size) as f64;
            secants[at + k] = (0.5 / angle.cos()) as f32;
        }
        at += size / 2;
    }
    Tables { reversed, secants }
});

#[inline(always)]
fn zip(a: &Lanes, b: &Lanes, f: impl Fn(f32, f32) -> f32) -> Lanes {
    std::array::from_fn(|i| f(a[i], b[i]))
}

/// `out[k] = sum of x[j] cos((2k + 1) j pi / 2N)`. The even inputs make a transform of
/// half the size, and so do sums of neighbouring odd ones.
#[inline(always)]
fn dct<const N: usize, const H: usize>(
    x: &[Lanes; N],
    secants: &[f32],
    half: impl Fn(&[Lanes; H]) -> [Lanes; H],
) -> [Lanes; N] {
    let even = half(&std::array::from_fn(|m| x[2 * m]));
    let odd =
        half(&std::array::from_fn(|m| if m == 0 { x[1] } else { zip(&x[2 * m + 1], &x[2 * m - 1], |a, b| a + b) }));
    let mut out = [[0.0; SLOTS]; N];
    for k in 0..H {
        let s = secants[k];
        out[k] = zip(&even[k], &odd[k], |e, o| e + o * s);
        out[N - 1 - k] = zip(&even[k], &odd[k], |e, o| e - o * s);
    }
    out
}

/// Sub-band samples of twelve slots, `out[subband][slot]`, from [`OVERLAP`] samples of the
/// past and 384 new ones.
pub fn analyse(x: &[f32; OVERLAP + SUBBANDS * SLOTS], out: &mut [[f32; SLOTS]; SUBBANDS]) {
    let t = &*TABLES;
    // the window, folded to 64 values
    let mut y = [[0f32; SLOTS]; 64];
    for slot in 0..SLOTS {
        let mut sums = [0f32; 64];
        let x = x[SUBBANDS * slot..].as_chunks::<64>().0;
        for (x, w) in x.iter().zip(t.reversed.as_chunks::<64>().0) {
            for ((sum, x), w) in sums.iter_mut().zip(x).zip(w) {
                *sum += x * w;
            }
        }
        // (the newest sample is the first of the window)
        for (y, sum) in y.iter_mut().zip(sums.iter().rev()) {
            y[slot] = *sum;
        }
    }
    // the symmetry of the cosines folds them to 32
    let v: [Lanes; 32] = std::array::from_fn(|j| match j {
        0 => y[16],
        1..=16 => zip(&y[16 + j], &y[16 - j], |a, b| a + b),
        _ => zip(&y[16 + j], &y[80 - j], |a, b| a - b),
    });
    let s = &t.secants;
    *out = dct::<32, 16>(&v, &s[..16], |x| {
        dct::<16, 8>(x, &s[16..24], |x| {
            dct::<8, 4>(x, &s[24..28], |x| dct::<4, 2>(x, &s[28..30], |x| dct::<2, 1>(x, &s[30..], |x| *x)))
        })
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn follows_the_definition() {
        let mut seed = 1u32;
        let x: [f32; OVERLAP + 384] = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(69069).wrapping_add(12345);
            (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
        });
        let mut got = [[0.0; SLOTS]; SUBBANDS];
        analyse(&x, &mut got);
        for slot in 0..SLOTS {
            for (k, got) in got.iter().enumerate() {
                let want: f64 = (0..512)
                    .map(|i| {
                        let phase = (2 * k + 1) as f64 * ((i % 64) as f64 - 16.0) * PI / 64.0;
                        TABLES.reversed[511 - i] as f64 * x[OVERLAP + 31 + 32 * slot - i] as f64 * phase.cos()
                    })
                    .sum();
                assert!((want - got[slot] as f64).abs() < 2e-6, "{k} {slot}: {want} {}", got[slot]);
            }
        }
    }

    /// Analysis and synthesis together only delay, by 481 samples. (The window of the standard
    /// is rounded, which leaves an error at -84 dB.)
    #[test]
    fn nearly_perfect_reconstruction() {
        let n = 384 * 12;
        let x: Vec<f32> = (0..n + OVERLAP).map(|i| ((i * i / 7) as f32 * 0.01).sin() * 0.5).collect();
        let mut slots = Vec::new();
        for part in 0..12 {
            let mut s = [[0.0; SLOTS]; SUBBANDS];
            analyse(x[part * 384..][..384 + OVERLAP].try_into().unwrap(), &mut s);
            slots.extend((0..SLOTS).map(|t| s.map(|b| b[t] as f64)));
        }
        // every sub-band sample excites one impulse response of 512 samples
        let mut y = vec![0f64; n + 512];
        for (t, s) in slots.iter().enumerate() {
            for i in 0..512 {
                let w = TABLES.reversed[511 - i] as f64 * 32.0;
                let v: f64 =
                    (0..32).map(|k| s[k] * ((2 * k + 1) as f64 * ((i % 64) as f64 + 16.0) * PI / 64.0).cos()).sum();
                y[t * 32 + i] += w * v;
            }
        }
        let (mut signal, mut noise) = (0f64, 0f64);
        for i in 1024..n {
            // y[i] is x (without its past) 481 samples ago
            let want = x[OVERLAP + i - 481] as f64;
            signal += want * want;
            noise += (y[i] - want).powi(2);
        }
        let snr = 10.0 * (signal / noise).log10();
        assert!(snr > 80.0, "{snr:.1} dB");
    }
}
