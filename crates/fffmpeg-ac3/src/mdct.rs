//! Inverse transforms (clause 6.9): a DCT-IV computed with a quarter-length complex FFT,
//! and the windowed overlap-add for long (512 point) and short (2 × 256 point) blocks.
//!
//! All loops work on vectors through [`Lanes`]: NEON on aarch64, SSE or AVX on x86-64,
//! portable lanes elsewhere. All of them give the same bits. `V` is always a vector of
//! four; `W` may be one of eight, where the CPU has it, for the loops that are long enough.

use crate::simd::{Lanes, Native, Quad};

/// Complex FFT of a fixed power-of-two size (forward, unnormalized), real and imaginary
/// parts in separate arrays: a radix-4 first pass that also does the bit reversal, then
/// radix-2 passes over contiguous twiddle tables.
struct Fft {
    n: usize,
    /// Bit reversal of the quarter size: where the radix-4 butterfly `r` goes.
    rev: Vec<u8>,
    /// For every pass after the first: `exp(-2πi k / (2 half))` for `k < half`, one
    /// table after the other (`half` = 4, 8, ...), real and imaginary parts apart.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl Fft {
    fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two() && (16..=1024).contains(&n));
        let bits = (n / 4).trailing_zeros();
        let rev = (0..n / 4).map(|i| ((i as u32).reverse_bits() >> (32 - bits)) as u8).collect();
        let (mut tw_re, mut tw_im) = (Vec::new(), Vec::new());
        let mut half = 4;
        while half < n {
            for k in 0..half {
                let a = -std::f64::consts::PI * k as f64 / half as f64;
                tw_re.push(a.cos() as f32);
                tw_im.push(a.sin() as f32);
            }
            half *= 2;
        }
        Fft { n, rev, tw_re, tw_im }
    }

    /// `re + i im` becomes `Σ in[j] exp(-2πi jk / N)` for the input `in_re + i in_im`.
    /// `N` must be the size the tables were made for and `Q` a quarter of it.
    #[inline(always)]
    fn run<V: Quad, W: Lanes, const N: usize, const Q: usize>(
        &self,
        in_re: &[f32; N],
        in_im: &[f32; N],
        re: &mut [f32; N],
        im: &mut [f32; N],
    ) {
        assert!(self.n == N && Q * 4 == N && Q % 4 == 0 && (W::N == 4 || W::N == 8));
        let rev: &[u8; Q] = self.rev[..].try_into().unwrap();
        // The first two stages as radix-4 butterflies. In bit-reversed order butterfly
        // `q` combines the inputs `r, r + N/2, r + N/4, r + 3N/4` with `r = rev[q]`: do
        // four consecutive `r` at once and put each result where its `q` is.
        for r in (0..Q).step_by(4) {
            let ((ar, br, cr, dr), (ai, bi, ci, di)) = (quarters::<V, N>(in_re, r), quarters::<V, N>(in_im, r));
            let (s0r, s0i, d0r, d0i) = (ar.add(br), ai.add(bi), ar.sub(br), ai.sub(bi));
            let (s1r, s1i, d1r, d1i) = (cr.add(dr), ci.add(di), cr.sub(dr), ci.sub(di));
            // the second butterfly multiplies d1 by -i
            let out_re = V::transpose([s0r.add(s1r), d0r.add(d1i), s0r.sub(s1r), d0r.sub(d1i)]);
            let out_im = V::transpose([s0i.add(s1i), d0i.sub(d1r), s0i.sub(s1i), d0i.add(d1r)]);
            for l in 0..4 {
                let q = rev[r + l] as usize % Q;
                out_re[l].put(re, 4 * q);
                out_im[l].put(im, 4 * q);
            }
        }
        self.pass::<V>(re, im, 4);
        let mut half = 8;
        while 2 * half < N {
            self.two_passes::<W>(re, im, half);
            half *= 4;
        }
        if half < N {
            self.pass::<W>(re, im, half);
        }
    }

    /// The twiddle factors from `at` on, `half` of them.
    #[inline(always)]
    fn table(&self, at: usize, half: usize) -> (&[f32], &[f32]) {
        (&self.tw_re[at..at + half], &self.tw_im[at..at + half])
    }

    /// [`Fft::pass`] with `half` and then with `2 * half`: the same operations, without
    /// storing and loading what is between them.
    #[inline(always)]
    fn two_passes<W: Lanes>(&self, re: &mut [f32], im: &mut [f32], half: usize) {
        let first = self.table(half - 4, half);
        let second = self.table(2 * half - 4, half);
        let third = self.table(3 * half - 4, half);
        let mut at = 0;
        while at < re.len() {
            let (r, i) = (&mut re[at..at + 4 * half], &mut im[at..at + 4 * half]);
            let (r0, r1) = r.split_at_mut(2 * half);
            let (i0, i1) = i.split_at_mut(2 * half);
            let ((ar, br), (ai, bi)) = (r0.split_at_mut(half), i0.split_at_mut(half));
            let ((cr, dr), (ci, di)) = (r1.split_at_mut(half), i1.split_at_mut(half));
            let mut k = 0;
            while k < half {
                let w = pair::<W>(first.0, first.1, k);
                let (a, b) = turn(pair::<W>(ar, ai, k), pair(br, bi, k), w);
                let (c, d) = turn(pair::<W>(cr, ci, k), pair(dr, di, k), w);
                let (a, c) = turn(a, c, pair(second.0, second.1, k));
                let (b, d) = turn(b, d, pair(third.0, third.1, k));
                a.0.put(ar, k);
                a.1.put(ai, k);
                b.0.put(br, k);
                b.1.put(bi, k);
                c.0.put(cr, k);
                c.1.put(ci, k);
                d.0.put(dr, k);
                d.1.put(di, k);
                k += W::N;
            }
            at += 4 * half;
        }
    }

    /// One radix-2 pass over groups of `2 * half` values.
    #[inline(always)]
    fn pass<W: Lanes>(&self, re: &mut [f32], im: &mut [f32], half: usize) {
        let t = self.table(half - 4, half); // the tables before it have 4 + 8 + ... values
        let mut at = 0;
        while at < re.len() {
            let (rl, rh) = re[at..at + 2 * half].split_at_mut(half);
            let (il, ih) = im[at..at + 2 * half].split_at_mut(half);
            let mut k = 0;
            while k < half {
                let (l, h) = turn(pair::<W>(rl, il, k), pair(rh, ih, k), pair(t.0, t.1, k));
                l.0.put(rl, k);
                l.1.put(il, k);
                h.0.put(rh, k);
                h.1.put(ih, k);
                k += W::N;
            }
            at += 2 * half;
        }
    }
}

// Functions and not closures: what works on vectors of eight must be part of the function
// that is compiled for AVX, and only `inline(always)` makes sure of that. (As calls, passing
// vectors through memory, they made a short block seven times slower.)

/// Real and imaginary parts from `k` on.
#[inline(always)]
fn pair<W: Lanes>(re: &[f32], im: &[f32], k: usize) -> (W, W) {
    (W::at(re, k), W::at(im, k))
}

/// The butterfly: `l + h w` and `l - h w`.
#[inline(always)]
fn turn<W: Lanes>(l: (W, W), h: (W, W), w: (W, W)) -> ((W, W), (W, W)) {
    let tr = h.0.mul(w.0).sub(h.1.mul(w.1));
    let ti = h.0.mul(w.1).add(h.1.mul(w.0));
    ((l.0.add(tr), l.1.add(ti)), (l.0.sub(tr), l.1.sub(ti)))
}

/// Four vectors, a quarter of `N` apart, in the order of the first butterflies.
#[inline(always)]
fn quarters<V: Quad, const N: usize>(x: &[f32; N], r: usize) -> (V, V, V, V) {
    (V::at(x, r), V::at(x, r + N / 2), V::at(x, r + N / 4), V::at(x, r + 3 * (N / 4)))
}

/// DCT-IV of `m` points: `u[n] = Σ x[k] cos(π/m (n + ½)(k + ½))`.
struct Dct4 {
    m: usize,
    fft: Fft,
    /// Pre-rotation `exp(-iπ(4j + 1) / 4m)`, real and imaginary parts.
    pre_re: Vec<f32>,
    pre_im: Vec<f32>,
    /// Post-rotation `exp(-iπ k / m)`.
    post_re: Vec<f32>,
    post_im: Vec<f32>,
}

impl Dct4 {
    fn new(m: usize) -> Dct4 {
        let table = |f: &dyn Fn(usize) -> f64| -> (Vec<f32>, Vec<f32>) {
            (0..m / 2).map(|j| (f(j).cos() as f32, f(j).sin() as f32)).unzip()
        };
        let (pre_re, pre_im) = table(&|j| -std::f64::consts::PI * (4 * j + 1) as f64 / (4 * m) as f64);
        let (post_re, post_im) = table(&|k| -std::f64::consts::PI * k as f64 / m as f64);
        Dct4 { m, fft: Fft::new(m / 2), pre_re, pre_im, post_re, post_im }
    }

    /// `u` receives the transform of `x`. `M` must be the size the tables were made
    /// for, `H` half and `Q` an eighth of it (constants, so that the loops have fixed
    /// trip counts and no bounds checks).
    #[inline(always)]
    fn run<V: Quad, W: Lanes, const M: usize, const H: usize, const Q: usize>(
        &self,
        x: &[f32; M],
        u: &mut [f32; M],
        tmp: &mut Scratch,
    ) {
        assert!(self.m == M && H * 2 == M && H <= 128);
        let pre_re: &[f32; H] = self.pre_re[..].try_into().unwrap();
        let pre_im: &[f32; H] = self.pre_im[..].try_into().unwrap();
        let post_re: &[f32; H] = self.post_re[..].try_into().unwrap();
        let post_im: &[f32; H] = self.post_im[..].try_into().unwrap();
        let a_re: &mut [f32; H] = tmp.a_re.first_chunk_mut().unwrap();
        let a_im: &mut [f32; H] = tmp.a_im.first_chunk_mut().unwrap();
        let re: &mut [f32; H] = tmp.re.first_chunk_mut().unwrap();
        let im: &mut [f32; H] = tmp.im.first_chunk_mut().unwrap();
        // a[j] = (x[2j] + i x[M - 1 - 2j]) * pre[j]
        for j in (0..H).step_by(W::N) {
            let (xr, _) = W::unzip(W::at(x, 2 * j), W::at(x, 2 * j + W::N));
            let (_, xi) = W::unzip(W::at(x, M - 2 * W::N - 2 * j), W::at(x, M - W::N - 2 * j));
            let xi = xi.rev();
            let (wr, wi) = (W::at(pre_re, j), W::at(pre_im, j));
            xr.mul(wr).sub(xi.mul(wi)).put(a_re, j);
            xr.mul(wi).add(xi.mul(wr)).put(a_im, j);
        }
        self.fft.run::<V, W, H, Q>(a_re, a_im, re, im);
        // With z = fft output: u[2k] = Re(z[k] w[k]) and u[M - 1 - 2k] = -Im(z[k] w[k]).
        // Written per output pair: u[2i] comes from k = i, u[2i + 1] from k = H - 1 - i.
        for i in (0..H).step_by(W::N) {
            let even = W::at(re, i).mul(W::at(post_re, i)).sub(W::at(im, i).mul(W::at(post_im, i)));
            let k = H - W::N - i;
            let odd = W::at(re, k).mul(W::at(post_im, k)).add(W::at(im, k).mul(W::at(post_re, k))).neg().rev();
            let (lo, hi) = W::zip(even, odd);
            lo.put(u, 2 * i);
            hi.put(u, 2 * i + W::N);
        }
    }
}

/// Work space of the transforms.
struct Scratch {
    a_re: [f32; 128],
    a_im: [f32; 128],
    re: [f32; 128],
    im: [f32; 128],
}

impl Scratch {
    fn new() -> Box<Scratch> {
        Box::new(Scratch { a_re: [0.0; 128], a_im: [0.0; 128], re: [0.0; 128], im: [0.0; 128] })
    }
}

/// The forward transforms of clause 8.2.3 (analysis side; used to compare decoders in
/// the transform domain). Scaled so that they invert [`Imdct`] with a scale of -4.
pub struct Mdct {
    long: Dct4,
    short: Dct4,
    window: [f32; 256],
    tmp: Box<Scratch>,
    u: Box<[f32; 256]>,
    v: Box<[f32; 256]>,
}

impl Mdct {
    /// `window`: rising half of the 512 point window.
    pub fn new(window: &[f32; 256]) -> Mdct {
        Mdct {
            long: Dct4::new(256),
            short: Dct4::new(128),
            window: *window,
            tmp: Scratch::new(),
            u: Box::new([0.0; 256]),
            v: Box::new([0.0; 256]),
        }
    }

    /// Transform 512 samples into 256 coefficients: one long transform, or the two
    /// interleaved short ones.
    pub fn run(&mut self, x: &[f32], short: bool, out: &mut [f32; 256]) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx() {
            #[target_feature(enable = "avx2")]
            fn wide(m: &mut Mdct, x: &[f32], short: bool, out: &mut [f32; 256]) {
                m.run_with::<Native, crate::simd::Avx>(x, short, out);
            }
            // SAFETY: the CPU has AVX2.
            return unsafe { wide(self, x, short, out) };
        }
        self.run_with::<Native, Native>(x, short, out);
    }

    #[inline(always)]
    fn run_with<V: Quad, W: Lanes>(&mut self, x: &[f32], short: bool, out: &mut [f32; 256]) {
        let w = &self.window;
        // windowed sample
        let s = |n: usize| if n < 256 { x[n] * w[n] } else { x[n] * w[511 - n] };
        if short {
            let (u, v) = (&mut self.u, &mut self.v);
            for m in 0..128 {
                u[m] = s(m) - s(255 - m);
                u[128 + m] = -s(256 + 127 - m) - s(256 + 128 + m);
            }
            let (first, second) = v.split_at_mut(128);
            let first: &mut [f32; 128] = first.try_into().unwrap();
            let second: &mut [f32; 128] = second.try_into().unwrap();
            let (ua, ub) = u.split_at(128);
            self.short.run::<V, W, 128, 64, 16>(ua.try_into().unwrap(), first, &mut self.tmp);
            self.short.run::<V, W, 128, 64, 16>(ub.try_into().unwrap(), second, &mut self.tmp);
            for k in 0..128 {
                out[2 * k] = first[k] * (-1.0 / 256.0);
                out[2 * k + 1] = second[k] * (-1.0 / 256.0);
            }
        } else {
            // u[m] = -s[383 - m] - s[384 + m], u[128 + m] = s[m] - s[255 - m]
            let u = &mut self.u;
            let x: &[f32; 512] = x[..512].try_into().unwrap();
            let (w, u) = (&w[..], &mut u[..]);
            for m in (0..128).step_by(W::N) {
                let (a, b) = (W::at(x, 384 - W::N - m).rev(), W::at(x, 384 + m));
                let (wa, wb) = (W::at(w, 128 + m), W::at(w, 128 - W::N - m).rev());
                a.mul(wa).neg().sub(b.mul(wb)).put(u, m);
                let (a, b) = (W::at(x, m), W::at(x, 256 - W::N - m).rev());
                let (wa, wb) = (W::at(w, m), W::at(w, 256 - W::N - m).rev());
                a.mul(wa).sub(b.mul(wb)).put(u, 128 + m);
            }
            let u: &[f32; 256] = (&*u).try_into().unwrap();
            self.long.run::<V, W, 256, 128, 32>(u, out, &mut self.tmp);
            for o in out.iter_mut() {
                *o *= -1.0 / 512.0;
            }
        }
    }
}

/// The inverse transform of one block with windowing and overlap-add.
pub struct Imdct {
    long: Dct4,
    short: Dct4,
    /// Rising window half, pre-multiplied by the output scale.
    window: [f32; 256],
    /// The same negated and reversed: `-window[255 - n]`.
    falling: [f32; 256],
    tmp: Box<Scratch>,
    u: Box<[f32; 256]>,
    u2: Box<[f32; 256]>,
}

impl Imdct {
    /// `window`: rising half of the 512 point window; `scale` multiplies the output.
    pub fn new(window: &[f32; 256], scale: f32) -> Imdct {
        let w: [f32; 256] = std::array::from_fn(|n| window[n] * scale);
        Imdct {
            long: Dct4::new(256),
            short: Dct4::new(128),
            window: w,
            falling: std::array::from_fn(|n| -w[255 - n]),
            tmp: Scratch::new(),
            u: Box::new([0.0; 256]),
            u2: Box::new([0.0; 256]),
        }
    }

    /// 512 point transform of `coeffs`: writes 256 samples to `out` (windowed block plus
    /// `delay`) and stores the second half in `delay`.
    pub fn long(&mut self, coeffs: &[f32; 256], out: &mut [f32], delay: &mut [f32; 256]) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx() {
            #[target_feature(enable = "avx2")]
            fn wide(m: &mut Imdct, coeffs: &[f32; 256], out: &mut [f32], delay: &mut [f32; 256]) {
                m.long_with::<Native, crate::simd::Avx>(coeffs, out, delay);
            }
            // SAFETY: the CPU has AVX2.
            return unsafe { wide(self, coeffs, out, delay) };
        }
        self.long_with::<Native, Native>(coeffs, out, delay);
    }

    /// Two 256 point transforms of the even and the odd coefficients (block switching).
    pub fn short(&mut self, coeffs: &[f32; 256], out: &mut [f32], delay: &mut [f32; 256]) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx() {
            #[target_feature(enable = "avx2")]
            fn wide(m: &mut Imdct, coeffs: &[f32; 256], out: &mut [f32], delay: &mut [f32; 256]) {
                m.short_with::<Native, crate::simd::Avx>(coeffs, out, delay);
            }
            // SAFETY: the CPU has AVX2.
            return unsafe { wide(self, coeffs, out, delay) };
        }
        self.short_with::<Native, Native>(coeffs, out, delay);
    }

    #[inline(always)]
    fn long_with<V: Quad, W: Lanes>(&mut self, coeffs: &[f32; 256], out: &mut [f32], delay: &mut [f32; 256]) {
        let out: &mut [f32; 256] = (&mut out[..256]).try_into().unwrap();
        let u = &mut *self.u;
        self.long.run::<V, W, 256, 128, 32>(coeffs, u, &mut self.tmp);
        let (w, f) = (&self.window, &self.falling);
        // out[n] = w[n] u[128 + n] + delay[n], out[128 + n] = delay[128 + n] - w[128 + n] u[255 - n],
        // then delay[n] = -w[255 - n] u[127 - n], delay[128 + n] = -w[127 - n] u[n]
        for n in (0..128).step_by(W::N) {
            let (d0, d1) = (W::at(delay, n), W::at(delay, n + 128));
            W::at(w, n).mul(W::at(u, n + 128)).add(d0).put(out, n);
            d1.sub(W::at(w, n + 128).mul(W::at(u, 256 - W::N - n).rev())).put(out, n + 128);
            W::at(f, n).mul(W::at(u, 128 - W::N - n).rev()).put(delay, n);
            W::at(f, n + 128).mul(W::at(u, n)).put(delay, n + 128);
        }
    }

    #[inline(always)]
    fn short_with<V: Quad, W: Lanes>(&mut self, coeffs: &[f32; 256], out: &mut [f32], delay: &mut [f32; 256]) {
        let out: &mut [f32; 256] = (&mut out[..256]).try_into().unwrap();
        // the coefficients of the two transforms are interleaved
        let (x1, x2) = self.u2.split_at_mut(128);
        let x1: &mut [f32; 128] = x1.try_into().unwrap();
        let x2: &mut [f32; 128] = x2.try_into().unwrap();
        for k in (0..128).step_by(W::N) {
            let (even, odd) = W::unzip(W::at(coeffs, 2 * k), W::at(coeffs, 2 * k + W::N));
            even.put(x1, k);
            odd.put(x2, k);
        }
        let (u1, u2) = self.u.split_at_mut(128);
        let u1: &mut [f32; 128] = u1.try_into().unwrap();
        let u2: &mut [f32; 128] = u2.try_into().unwrap();
        self.short.run::<V, W, 128, 64, 16>(x1, u1, &mut self.tmp);
        self.short.run::<V, W, 128, 64, 16>(x2, u2, &mut self.tmp);
        let (w, f) = (&self.window, &self.falling);
        // out[n] = w[n] u1[n] + delay[n], out[128 + n] = delay[128 + n] - w[128 + n] u1[127 - n],
        // then delay[n] = -w[255 - n] u2[127 - n], delay[128 + n] = -w[127 - n] u2[n]
        for n in (0..128).step_by(W::N) {
            let (d0, d1) = (W::at(delay, n), W::at(delay, n + 128));
            W::at(w, n).mul(W::at(u1, n)).add(d0).put(out, n);
            d1.sub(W::at(w, n + 128).mul(W::at(u1, 128 - W::N - n).rev())).put(out, n + 128);
            W::at(f, n).mul(W::at(u2, 128 - W::N - n).rev()).put(delay, n);
            W::at(f, n + 128).mul(W::at(u2, n)).put(delay, n + 128);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct4_matches_definition() {
        fn check<const M: usize, const H: usize, const Q: usize>() {
            let x: Vec<f32> = (0..M).map(|i| ((i * 7919 + 13) % 101) as f32 / 50.0 - 1.0).collect();
            let d = Dct4::new(M);
            let mut u = [0.0f32; M];
            let x: [f32; M] = x[..].try_into().unwrap();
            d.run::<Native, Native, M, H, Q>(&x, &mut u, &mut Scratch::new());
            for n in 0..M {
                let want: f64 = (0..M)
                    .map(|k| {
                        x[k] as f64 * (std::f64::consts::PI / M as f64 * (n as f64 + 0.5) * (k as f64 + 0.5)).cos()
                    })
                    .sum();
                assert!((u[n] as f64 - want).abs() < 2e-4, "M={M} n={n}: {} vs {want}", u[n]);
            }
        }
        check::<128, 64, 16>();
        check::<256, 128, 32>();
    }

    /// The lanes of this CPU and the portable ones give the same samples, bit for bit, and
    /// both match the plain loops this module used to be written as.
    #[test]
    fn lanes_agree_bit_for_bit() {
        use crate::simd::Portable;
        let window = crate::tables::tabs().window;
        let (mut a, mut b) = (Imdct::new(&window, -4.0), Imdct::new(&window, -4.0));
        let (mut da, mut db) = ([0.0f32; 256], [0.0f32; 256]);
        let (mut oa, mut ob) = ([0.0f32; 256], [0.0f32; 256]);
        let (mut last, mut m) = ([0.0f32; 256], Mdct::new(&window));
        let mut seed = 1u32;
        for round in 0..400 {
            let mut c = [0.0f32; 256];
            for v in &mut c {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0) * 2f32.powi(-((seed >> 4 & 15) as i32));
            }
            if round % 3 == 1 {
                a.short(&c, &mut oa, &mut da);
                b.short_with::<Portable<4>, Portable<4>>(&c, &mut ob, &mut db);
            } else {
                a.long(&c, &mut oa, &mut da);
                b.long_with::<Portable<4>, Portable<4>>(&c, &mut ob, &mut db);
            }
            assert_eq!(oa.map(f32::to_bits), ob.map(f32::to_bits), "round {round}");
            assert_eq!(da.map(f32::to_bits), db.map(f32::to_bits), "round {round}");
            // four and eight lanes, and the way to the frequencies
            let (mut dc, mut oc) = (last, [0.0f32; 256]);
            if round % 3 == 1 {
                a.short_with::<Native, Portable<8>>(&c, &mut oc, &mut dc);
            } else {
                a.long_with::<Native, Native>(&c, &mut oc, &mut dc);
            }
            assert_eq!(oa.map(f32::to_bits), oc.map(f32::to_bits), "round {round}");
            assert_eq!(da.map(f32::to_bits), dc.map(f32::to_bits), "round {round}");
            last = da;
            let x: Vec<f32> = c.iter().chain(&oa).copied().collect();
            let (mut fa, mut fb) = ([0.0f32; 256], [0.0f32; 256]);
            m.run(&x, round % 3 == 1, &mut fa);
            m.run_with::<Portable<4>, Portable<4>>(&x, round % 3 == 1, &mut fb);
            assert_eq!(fa.map(f32::to_bits), fb.map(f32::to_bits), "round {round}");
        }
        // the definition of the fast DCT-IV as straight loops
        let d = Dct4::new(256);
        let x: [f32; 256] = std::array::from_fn(|i| ((i * 7919 + 13) % 101) as f32 / 50.0 - 1.0);
        let mut u = [0.0f32; 256];
        d.run::<Native, Native, 256, 128, 32>(&x, &mut u, &mut Scratch::new());
        let (mut re, mut im) = ([0.0f32; 128], [0.0f32; 128]);
        for q in 0..128 {
            let j = (q as u32).reverse_bits() as usize >> 25;
            let (xr, xi) = (x[2 * j], x[255 - 2 * j]);
            re[q] = xr * d.pre_re[j] - xi * d.pre_im[j];
            im[q] = xr * d.pre_im[j] + xi * d.pre_re[j];
        }
        let mut half = 1;
        while half < 128 {
            for base in (0..128).step_by(2 * half) {
                for k in 0..half {
                    let a = -std::f64::consts::PI * k as f64 / half as f64;
                    let (wr, wi) = (a.cos() as f32, a.sin() as f32);
                    let (lo, hi) = (base + k, base + k + half);
                    let (tr, ti) = (re[hi] * wr - im[hi] * wi, re[hi] * wi + im[hi] * wr);
                    (re[hi], im[hi], re[lo], im[lo]) = (re[lo] - tr, im[lo] - ti, re[lo] + tr, im[lo] + ti);
                }
            }
            half *= 2;
        }
        for i in 0..128 {
            let k = 127 - i;
            let want = (re[i] * d.post_re[i] - im[i] * d.post_im[i], -(re[k] * d.post_im[k] + im[k] * d.post_re[k]));
            assert!((u[2 * i] - want.0).abs() <= 1e-4 && (u[2 * i + 1] - want.1).abs() <= 1e-4, "output pair {i}");
        }
    }

    /// Timing of one long block (`cargo test --release -p fffmpeg-ac3 imdct_speed -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn imdct_speed() {
        use crate::simd::Portable;
        let window = crate::tables::tabs().window;
        let mut im = Imdct::new(&window, -4.0);
        let c: [f32; 256] = std::array::from_fn(|i| ((i * 7919 + 13) % 101) as f32 / 50.0 - 1.0);
        let (mut out, mut delay) = ([0.0f32; 256], [0.0f32; 256]);
        let mut time = |f: &mut dyn FnMut(&mut Imdct, &mut [f32; 256], &mut [f32; 256])| {
            let mut best = f64::MAX;
            for _ in 0..50 {
                let t = std::time::Instant::now();
                for _ in 0..20000 {
                    f(&mut im, &mut out, &mut delay);
                }
                best = best.min(t.elapsed().as_secs_f64() / 20000.0);
            }
            best * 1e9
        };
        let native = time(&mut |im, out, delay| im.long(std::hint::black_box(&c), out, delay));
        let portable =
            time(&mut |im, out, delay| im.long_with::<Portable<4>, Portable<4>>(std::hint::black_box(&c), out, delay));
        let four = time(&mut |im, out, delay| {
            im.long_with::<Native, Native>(std::hint::black_box(&c), out, delay);
        });
        let short = time(&mut |im, out, delay| im.short(std::hint::black_box(&c), out, delay));
        println!("long block: native {native:.1} ns, four lanes {four:.1} ns, portable {portable:.1} ns; short block: native {short:.1} ns");
    }

    /// The long transform against the formula of clause 6.9.5.
    #[test]
    fn long_block_matches_definition() {
        let window = [1.0f32; 256];
        let mut im = Imdct::new(&window, 1.0);
        let mut coeffs = [0.0f32; 256];
        for (i, c) in coeffs.iter_mut().enumerate() {
            *c = ((i * 31 + 7) % 17) as f32 / 17.0 - 0.5;
        }
        let mut out = [0.0f32; 256];
        let mut delay = [0.0f32; 256];
        im.long(&coeffs, &mut out, &mut delay);
        let y = |n: usize| -> f64 {
            (0..256)
                .map(|k| {
                    coeffs[k] as f64
                        * (2.0 * std::f64::consts::PI / 512.0 * (n as f64 + 0.5 + 128.0) * (k as f64 + 0.5)).cos()
                })
                .sum()
        };
        for n in 0..256 {
            assert!((out[n] as f64 - y(n)).abs() < 2e-4);
            assert!((delay[n] as f64 - y(n + 256)).abs() < 2e-4);
        }
    }

    /// Forward transform of clause 6.10 (encoder side) followed by the inverse must
    /// reconstruct the input: checks the windows, signs and overlap-add of both block types.
    #[test]
    fn reconstructs_long_and_short_blocks() {
        let window: Vec<f32> = crate::tables::tabs().window.to_vec();
        let w = |n: usize| if n < 256 { window[n] as f64 } else { window[511 - n] as f64 };
        let signal: Vec<f64> = (0..256 * 8)
            .map(|i| 0.4 * (i as f64 * 0.057).sin() + 0.3 * (i as f64 * 1.9 + 0.3).cos() + 0.1 * (i as f64 * 2.9).sin())
            .collect();
        let pi = std::f64::consts::PI;
        let mut im = Imdct::new(crate::tables::tabs().window.as_ref().try_into().unwrap(), -4.0);
        let mut delay = [0.0f32; 256];
        let mut out = vec![0.0f32; 256 * 7];
        for blk in 0..7 {
            let x: Vec<f64> = (0..512).map(|n| signal[blk * 256 + n] * w(n)).collect();
            let short = blk == 2 || blk == 3 || blk == 5;
            let mut coeffs = [0.0f32; 256];
            if !short {
                for (k, c) in coeffs.iter_mut().enumerate() {
                    let s: f64 = (0..512)
                        .map(|n| {
                            x[n] * (2.0 * pi / 2048.0 * (2 * n + 1) as f64 * (2 * k + 1) as f64
                                + pi / 4.0 * (2 * k + 1) as f64)
                                .cos()
                        })
                        .sum();
                    *c = (-2.0 / 512.0 * s) as f32;
                }
            } else {
                for k in 0..128 {
                    let s1: f64 = (0..256)
                        .map(|n| x[n] * (2.0 * pi / 1024.0 * (2 * n + 1) as f64 * (2 * k + 1) as f64).cos())
                        .sum();
                    let s2: f64 = (0..256)
                        .map(|n| {
                            x[n + 256]
                                * (2.0 * pi / 1024.0 * (2 * n + 1) as f64 * (2 * k + 1) as f64
                                    + pi / 2.0 * (2 * k + 1) as f64)
                                    .cos()
                        })
                        .sum();
                    coeffs[2 * k] = (-2.0 / 256.0 * s1) as f32;
                    coeffs[2 * k + 1] = (-2.0 / 256.0 * s2) as f32;
                }
            }
            // the decoder scales coefficients by 1/2 (2^-24 for mantissas in 2^-23 units)
            for c in &mut coeffs {
                *c *= 0.5;
            }
            let o = &mut out[blk * 256..(blk + 1) * 256];
            if short {
                im.short(&coeffs, o, &mut delay);
            } else {
                im.long(&coeffs, o, &mut delay);
            }
        }
        for i in 256..256 * 7 {
            assert!((out[i] as f64 - signal[i]).abs() < 2e-5, "sample {i}: {} vs {}", out[i], signal[i]);
        }
    }

    /// The fast forward transforms against the formulas of clause 8.2.3.
    #[test]
    fn forward_matches_definition() {
        let window = crate::tables::tabs().window;
        let win = |n: usize| if n < 256 { window[n] as f64 } else { window[511 - n] as f64 };
        let x: Vec<f32> = (0..512).map(|i| ((i * 7919 + 13) % 101) as f32 / 50.0 - 1.0).collect();
        let mut m = Mdct::new(&window);
        let mut got = [0.0f32; 256];
        let pi = std::f64::consts::PI;
        m.run(&x, false, &mut got);
        for k in 0..256 {
            let want: f64 = (0..512)
                .map(|n| {
                    let a = 2.0 * pi / 2048.0 * ((2 * n + 1) * (2 * k + 1)) as f64 + pi / 4.0 * (2 * k + 1) as f64;
                    -a.cos() * win(n) * x[n] as f64 / 512.0
                })
                .sum();
            assert!((got[k] as f64 - want).abs() < 1e-6, "long {k}: {} vs {want}", got[k]);
        }
        m.run(&x, true, &mut got);
        for k in 0..128 {
            let (mut first, mut second) = (0.0f64, 0.0f64);
            for n in 0..256 {
                let a = 2.0 * pi / 1024.0 * ((2 * n + 1) * (2 * k + 1)) as f64;
                first -= a.cos() * win(n) * x[n] as f64 / 256.0;
                second -= (a + pi / 2.0 * (2 * k + 1) as f64).cos() * win(n + 256) * x[n + 256] as f64 / 256.0;
            }
            assert!((got[2 * k] as f64 - first).abs() < 1e-6, "short 1 {k}: {} vs {first}", got[2 * k]);
            assert!((got[2 * k + 1] as f64 - second).abs() < 1e-6, "short 2 {k}: {} vs {second}", got[2 * k + 1]);
        }
    }
}
