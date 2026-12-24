//! Fast MDCT / IMDCT (via an N/4-point complex FFT) and the AAC window shapes.
//!
//! Conventions follow ISO/IEC 14496-3:
//! * forward:  `X[k] = 2 · Σ z[n] · cos(2π/N · (n + n0) · (k + ½))`, `n0 = (N/2 + 1)/2`
//! * inverse:  `x[n] = 2/N · Σ X[k] · cos(2π/N · (n + n0) · (k + ½))`
//!
//! with `N` = 2048 (long) or 256 (short) and `N/2` coefficients.

use std::f64::consts::PI;

#[derive(Clone, Copy, Default)]
struct Cpx {
    re: f32,
    im: f32,
}

/// In-place radix-2 complex FFT (forward, `exp(-2πi·nk/N)`), power-of-two sizes.
struct Fft {
    n: usize,
    /// Bit reversal permutation.
    rev: Vec<u16>,
    /// Twiddles for every stage, concatenated: stage with half-length `h` stores `h`
    /// factors `exp(-πi·j/h)`.
    tw: Vec<Cpx>,
}

impl Fft {
    fn new(n: usize) -> Fft {
        debug_assert!(n.is_power_of_two() && n >= 4);
        let bits = n.trailing_zeros();
        let rev = (0..n).map(|i| ((i as u32).reverse_bits() >> (32 - bits)) as u16).collect();
        let mut tw = Vec::with_capacity(n);
        let mut h = 4;
        while h < n {
            for j in 0..h {
                let a = -PI * j as f64 / h as f64;
                tw.push(Cpx { re: a.cos() as f32, im: a.sin() as f32 });
            }
            h *= 2;
        }
        Fft { n, rev, tw }
    }

    /// `a` must already be in bit-reversed order.
    fn process(&self, a: &mut [Cpx]) {
        let n = self.n;
        let a = &mut a[..n];
        // Stages 1 and 2 merged (radix-4 butterfly without multiplications).
        for q in a.chunks_exact_mut(4) {
            let (a0, a1, a2, a3) = (q[0], q[1], q[2], q[3]);
            let s0 = Cpx { re: a0.re + a1.re, im: a0.im + a1.im };
            let d0 = Cpx { re: a0.re - a1.re, im: a0.im - a1.im };
            let s1 = Cpx { re: a2.re + a3.re, im: a2.im + a3.im };
            let d1 = Cpx { re: a2.re - a3.re, im: a2.im - a3.im };
            // second stage twiddles: 1 and -i
            q[0] = Cpx { re: s0.re + s1.re, im: s0.im + s1.im };
            q[2] = Cpx { re: s0.re - s1.re, im: s0.im - s1.im };
            // d1 * (-i) = (d1.im, -d1.re)
            q[1] = Cpx { re: d0.re + d1.im, im: d0.im - d1.re };
            q[3] = Cpx { re: d0.re - d1.im, im: d0.im + d1.re };
        }
        let mut h = 4;
        let mut tw_off = 0;
        while h < n {
            let tw = &self.tw[tw_off..tw_off + h];
            for blk in a.chunks_exact_mut(2 * h) {
                let (lo, hi) = blk.split_at_mut(h);
                for ((x, y), w) in lo.iter_mut().zip(hi.iter_mut()).zip(tw.iter()) {
                    let tr = y.re * w.re - y.im * w.im;
                    let ti = y.re * w.im + y.im * w.re;
                    y.re = x.re - tr;
                    y.im = x.im - ti;
                    x.re += tr;
                    x.im += ti;
                }
            }
            tw_off += h;
            h *= 2;
        }
    }
}

/// MDCT of a fixed size producing `m` coefficients from `2m` samples.
pub struct Mdct {
    m: usize,
    fft: Fft,
    /// `exp(-iπ·n/m)`, n < m/2
    pre: Vec<Cpx>,
    /// `exp(-iπ·(4k+1)/(4m))`, k < m/2
    post: Vec<Cpx>,
    buf: Vec<Cpx>,
    fold: Vec<f32>,
}

impl Mdct {
    pub fn new(m: usize) -> Mdct {
        let q = m / 2;
        let pre = (0..q)
            .map(|n| {
                let a = -PI * n as f64 / m as f64;
                Cpx { re: a.cos() as f32, im: a.sin() as f32 }
            })
            .collect();
        let post = (0..q)
            .map(|k| {
                let a = -PI * (4 * k + 1) as f64 / (4 * m) as f64;
                Cpx { re: a.cos() as f32, im: a.sin() as f32 }
            })
            .collect();
        Mdct { m, fft: Fft::new(q), pre, post, buf: vec![Cpx::default(); q], fold: vec![0.0; m] }
    }

    /// DCT-IV of `self.fold` scaled by `scale`, written to `out[..m]`.
    fn dct4(&mut self, out: &mut [f32], scale: f32) {
        let m = self.m;
        let q = m / 2;
        let u = &self.fold[..m];
        for n in 0..q {
            let re = u[2 * n] * scale;
            let im = u[m - 1 - 2 * n] * scale;
            let w = self.pre[n];
            self.buf[self.fft.rev[n] as usize] = Cpx { re: re * w.re - im * w.im, im: re * w.im + im * w.re };
        }
        self.fft.process(&mut self.buf);
        let out = &mut out[..m];
        for k in 0..q {
            let t = self.buf[k];
            let w = self.post[k];
            out[2 * k] = t.re * w.re - t.im * w.im;
            out[m - 1 - 2 * k] = -(t.re * w.im + t.im * w.re);
        }
    }

    /// Forward MDCT of the (already windowed) block `z[..2m]` into `out[..m]`.
    pub fn forward(&mut self, z: &[f32], out: &mut [f32]) {
        let m = self.m;
        let h = m / 2;
        let z = &z[..2 * m];
        for n in 0..h {
            self.fold[n] = -z[3 * h - 1 - n] - z[3 * h + n];
            self.fold[h + n] = z[n] - z[m - 1 - n];
        }
        self.dct4(out, 2.0);
    }

    /// Inverse MDCT of `x[..m]` into `out[..2m]` (time aliased, not yet windowed).
    /// `tmp` is scratch space of at least `m` samples.
    pub fn inverse(&mut self, x: &[f32], out: &mut [f32], tmp: &mut [f32]) {
        let m = self.m;
        let h = m / 2;
        self.fold[..m].copy_from_slice(&x[..m]);
        let y = &mut tmp[..m];
        self.dct4(y, 1.0 / m as f32);
        let out = &mut out[..2 * m];
        for n in 0..h {
            out[n] = y[h + n];
            out[h + n] = -y[m - 1 - n];
            out[m + n] = -y[h - 1 - n];
            out[m + h + n] = -y[n];
        }
    }
}

/// Rising half of the sine window of length `2·half`.
pub fn sine_window(half: usize) -> Vec<f32> {
    (0..half).map(|n| ((n as f64 + 0.5) * PI / (2.0 * half as f64)).sin() as f32).collect()
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..60 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Rising half of the Kaiser-Bessel derived window of length `2·half`.
pub fn kbd_window(half: usize, alpha: f64) -> Vec<f32> {
    let mut acc = Vec::with_capacity(half + 1);
    let mut sum = 0.0;
    for n in 0..=half {
        let t = (2.0 * n as f64 / half as f64) - 1.0;
        sum += bessel_i0(PI * alpha * (1.0 - t * t).max(0.0).sqrt());
        acc.push(sum);
    }
    (0..half).map(|n| (acc[n] / sum).sqrt() as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_mdct(z: &[f64], m: usize) -> Vec<f64> {
        let n = 2 * m;
        let n0 = (m as f64 + 1.0) / 2.0;
        (0..m)
            .map(|k| {
                2.0 * (0..n)
                    .map(|i| z[i] * (2.0 * PI / n as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos())
                    .sum::<f64>()
            })
            .collect()
    }

    fn direct_imdct(x: &[f64], m: usize) -> Vec<f64> {
        let n = 2 * m;
        let n0 = (m as f64 + 1.0) / 2.0;
        (0..n)
            .map(|i| {
                2.0 / n as f64
                    * (0..m)
                        .map(|k| x[k] * (2.0 * PI / n as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos())
                        .sum::<f64>()
            })
            .collect()
    }

    fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn forward_matches_definition() {
        for &m in &[128usize, 1024] {
            let z = noise(2 * m, 7);
            let mut mdct = Mdct::new(m);
            let mut out = vec![0.0; m];
            mdct.forward(&z, &mut out);
            let zr: Vec<f64> = z.iter().map(|&v| v as f64).collect();
            let r = direct_mdct(&zr, m);
            let err = out.iter().zip(&r).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
            let mag = r.iter().map(|v| v.abs()).fold(0.0, f64::max);
            assert!(err < mag * 1e-5, "m={m} err={err} mag={mag}");
        }
    }

    #[test]
    fn inverse_matches_definition() {
        for &m in &[128usize, 1024] {
            let x = noise(m, 3);
            let mut mdct = Mdct::new(m);
            let mut out = vec![0.0; 2 * m];
            let mut tmp = vec![0.0; m];
            mdct.inverse(&x, &mut out, &mut tmp);
            let xr: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let r = direct_imdct(&xr, m);
            let err = out.iter().zip(&r).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
            let mag = r.iter().map(|v| v.abs()).fold(0.0, f64::max);
            assert!(err < mag * 1e-4, "m={m} err={err} mag={mag}");
        }
    }

    #[test]
    fn tdac_reconstruction() {
        let m = 1024;
        let w = sine_window(m);
        let k = kbd_window(m, 4.0);
        for win in [&w, &k] {
            // Princen-Bradley condition
            for n in 0..m {
                let s = win[n] * win[n] + win[m - 1 - n] * win[m - 1 - n];
                assert!((s - 1.0).abs() < 1e-5);
            }
            let x = noise(4 * m, 11);
            let mut mdct = Mdct::new(m);
            let mut prev = vec![0.0f32; m];
            let mut tmp = vec![0.0; m];
            let mut recon = Vec::new();
            for b in 0..3 {
                let mut z = vec![0.0f32; 2 * m];
                for n in 0..m {
                    z[n] = x[b * m + n] * win[n];
                    z[m + n] = x[b * m + m + n] * win[m - 1 - n];
                }
                let mut c = vec![0.0; m];
                mdct.forward(&z, &mut c);
                let mut y = vec![0.0; 2 * m];
                mdct.inverse(&c, &mut y, &mut tmp);
                for n in 0..m {
                    recon.push(prev[n] + y[n] * win[n]);
                    prev[n] = y[m + n] * win[m - 1 - n];
                }
            }
            // blocks 1.. are fully reconstructed: recon[m..3m] == x[m..3m]
            for n in m..3 * m {
                assert!((recon[n] - x[n]).abs() < 1e-4, "n={n} {} {}", recon[n], x[n]);
            }
        }
    }
}
