//! A small dependency-free FFT.
//!
//! * power-of-two sizes: iterative radix-2 with per-stage twiddle tables,
//! * any other size: Bluestein's chirp-z algorithm on top of the radix-2 kernel.
//!
//! Data is in structure-of-arrays form (separate real / imaginary slices), which lets
//! the compiler vectorise the butterflies. [`Fft`] works in `f32`, [`Fft64`] in `f64`.
//!
//! ```
//! use fffmpeg_afilters::fft::Fft;
//! let fft = Fft::new(8);
//! let mut re = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
//! let mut im = [0.0f32; 8];
//! fft.forward(&mut re, &mut im);
//! assert!(re.iter().all(|v| (v - 1.0).abs() < 1e-6));
//! fft.inverse(&mut re, &mut im);
//! assert!((re[0] - 1.0).abs() < 1e-6 && re[1].abs() < 1e-6);
//! ```
use std::f64::consts::PI;

macro_rules! fft_impl {
    ($name:ident, $t:ty, $lanes:literal, $wide:literal, $block:literal, $nv:ident, $nadd:ident, $nsub:ident, $nmul:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Debug)]
        pub struct $name {
            n: usize,
            /// Bit reversal permutation (radix-2 only).
            #[cfg_attr(not(test), allow(dead_code))]
            rev: Vec<u32>,
            /// The pairs that permutation exchanges.
            swaps: Vec<(u32, u32)>,
            /// Twiddles of all stages, stage with half-length `h` at `[h-1, 2h-1)`.
            tw_re: Vec<$t>,
            tw_im: Vec<$t>,
            /// The points of a block whose stages are done before the next block is
            /// begun, and the half-length from which stages go one a pass.
            block: usize,
            pair_below: usize,
            /// Bluestein state for non power-of-two sizes.
            blue: Option<Box<Bluestein>>,
        }

        #[doc(hidden)]
        #[derive(Clone, Debug)]
        pub struct Bluestein {
            m: usize,
            inner: $name,
            chirp_re: Vec<$t>,
            chirp_im: Vec<$t>,
            /// FFT of the (wrapped) conjugate chirp.
            kern_re: Vec<$t>,
            kern_im: Vec<$t>,
        }

        impl $name {
            /// Plan a transform of `n` points (`n >= 1`, any size).
            pub fn new(n: usize) -> $name {
                let n = n.max(1);
                if n.is_power_of_two() {
                    let bits = n.trailing_zeros();
                    let rev: Vec<u32> =
                        (0..n as u32).map(|i| if bits == 0 { 0 } else { i.reverse_bits() >> (32 - bits) }).collect();
                    let swaps = rev
                        .iter()
                        .enumerate()
                        .filter(|(i, j)| (*i as u32) < **j)
                        .map(|(i, j)| (i as u32, *j))
                        .collect();
                    let mut tw_re = Vec::with_capacity(n);
                    let mut tw_im = Vec::with_capacity(n);
                    let mut h = 1;
                    while h < n {
                        for k in 0..h {
                            let a = -PI * k as f64 / h as f64;
                            tw_re.push(a.cos() as $t);
                            tw_im.push(a.sin() as $t);
                        }
                        h *= 2;
                    }
                    $name { n, rev, swaps, tw_re, tw_im, block: $block, pair_below: PAIR_BELOW, blue: None }
                } else {
                    let m = (2 * n - 1).next_power_of_two();
                    let inner = $name::new(m);
                    let mut chirp_re = Vec::with_capacity(n);
                    let mut chirp_im = Vec::with_capacity(n);
                    for k in 0..n {
                        // exp(-i*pi*k^2/n); reduce k^2 mod 2n to keep precision.
                        let q = ((k as u128 * k as u128) % (2 * n as u128)) as f64;
                        let a = -PI * q / n as f64;
                        chirp_re.push(a.cos() as $t);
                        chirp_im.push(a.sin() as $t);
                    }
                    let mut kern_re = vec![0.0 as $t; m];
                    let mut kern_im = vec![0.0 as $t; m];
                    for k in 0..n {
                        kern_re[k] = chirp_re[k];
                        kern_im[k] = -chirp_im[k];
                        if k > 0 {
                            kern_re[m - k] = chirp_re[k];
                            kern_im[m - k] = -chirp_im[k];
                        }
                    }
                    inner.forward(&mut kern_re, &mut kern_im);
                    $name {
                        n,
                        rev: Vec::new(),
                        swaps: Vec::new(),
                        tw_re: Vec::new(),
                        tw_im: Vec::new(),
                        block: $block,
                        pair_below: PAIR_BELOW,
                        blue: Some(Box::new(Bluestein { m, inner, chirp_re, chirp_im, kern_re, kern_im })),
                    }
                }
            }

            /// Transform size.
            pub fn len(&self) -> usize {
                self.n
            }
            pub fn is_empty(&self) -> bool {
                false
            }

            /// In-place forward transform (`X[k] = sum x[n] e^{-2 pi i k n / N}`), unscaled.
            /// Both slices must hold exactly [`len`](Self::len) values.
            pub fn forward(&self, re: &mut [$t], im: &mut [$t]) {
                assert!(re.len() == self.n && im.len() == self.n, "fft: wrong buffer length");
                match &self.blue {
                    None => self.radix2(re, im),
                    Some(b) => b.run(re, im),
                }
            }

            /// In-place inverse transform, scaled by `1/N` (so `inverse(forward(x)) == x`).
            pub fn inverse(&self, re: &mut [$t], im: &mut [$t]) {
                // ifft(x) = swap(fft(swap(x))) / N
                self.forward(im, re);
                let s = 1.0 / self.n as $t;
                for v in re.iter_mut() {
                    *v *= s;
                }
                for v in im.iter_mut() {
                    *v *= s;
                }
            }

            /// Forward transform of a real signal: copies `x` (zero padded / truncated to
            /// the transform size) into `re`, clears `im` and transforms.
            pub fn forward_real(&self, x: &[$t], re: &mut [$t], im: &mut [$t]) {
                let k = x.len().min(self.n);
                re[..k].copy_from_slice(&x[..k]);
                re[k..].fill(0.0);
                im.fill(0.0);
                self.forward(re, im);
            }

            /// Decimation in time, two stages a pass (half the walks over the data),
            /// several butterflies at a time: the values are taken out in small
            /// arrays, which the compiler computes as vectors (twice as wide where the
            /// CPU has AVX). Every value goes through the same operations in the same
            /// order as in the textbook loop ([`Self::radix2_ref`] in the tests): the
            /// results have the same bits.
            fn radix2(&self, re: &mut [$t], im: &mut [$t]) {
                self.run(re, im, Net::Ordered)
            }

            /// The transform that leaves its result in bit-reversed order: `X[k]` is
            /// found at the index with the bits of `k` reversed ([`Self::scramble`]
            /// puts a spectrum in that order). It saves the reordering, which for a
            /// long transform costs more than the arithmetic; the price is that the
            /// values are not those of [`Self::forward`] to the last bit. Powers of
            /// two only.
            pub fn forward_scrambled(&self, re: &mut [$t], im: &mut [$t]) {
                assert!(re.len() == self.n && im.len() == self.n && self.blue.is_none(), "fft: wrong plan or buffer");
                self.run(re, im, Net::ToScrambled)
            }

            /// The inverse of [`Self::forward_scrambled`], scaled by `1/N`: from a
            /// spectrum in bit-reversed order to the signal in its own order. The
            /// values are those [`Self::inverse`] gives for the same spectrum.
            pub fn inverse_scrambled(&self, re: &mut [$t], im: &mut [$t]) {
                assert!(re.len() == self.n && im.len() == self.n && self.blue.is_none(), "fft: wrong plan or buffer");
                self.run(im, re, Net::FromScrambled);
                let s = 1.0 / self.n as $t;
                for v in re.iter_mut() {
                    *v *= s;
                }
                for v in im.iter_mut() {
                    *v *= s;
                }
            }

            /// Puts values into bit-reversed order, or back.
            pub fn scramble(&self, v: &mut [$t]) {
                assert!(v.len() == self.n && self.blue.is_none(), "fft: wrong plan or buffer");
                for &(i, j) in &self.swaps {
                    v.swap(i as usize, j as usize);
                }
            }

            fn run(&self, re: &mut [$t], im: &mut [$t], net: Net) {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx") {
                    // SAFETY: the CPU has AVX.
                    return unsafe { self.run_avx(re, im, net) };
                }
                self.run_body::<$lanes>(re, im, net)
            }

            /// # Safety
            /// The CPU must have AVX.
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx")]
            unsafe fn run_avx(&self, re: &mut [$t], im: &mut [$t], net: Net) {
                self.run_body::<$wide>(re, im, net)
            }

            /// `L` butterflies at a time (4 where a stage is shorter than `L`).
            #[inline(always)]
            fn run_body<const L: usize>(&self, re: &mut [$t], im: &mut [$t], net: Net) {
                let n = self.n;
                if n == 2 {
                    (re[0], re[1]) = (re[0] + re[1], re[0] - re[1]);
                    (im[0], im[1]) = (im[0] + im[1], im[0] - im[1]);
                    return;
                }
                // The stages inside a block that fits the first-level cache are done
                // block by block: a stage on one block does not read another, so the
                // order between blocks is free. The others walk the whole.
                let block = n.min(self.block);
                if net == Net::ToScrambled {
                    self.span_down::<L>(re, im, block);
                    for (r, i) in re.chunks_exact_mut(block).zip(im.chunks_exact_mut(block)) {
                        self.span_down::<L>(r, i, 4);
                        // the last two stages: factors 1 and -i, then 1
                        for (r, i) in r.chunks_exact_mut(4).zip(i.chunks_exact_mut(4)) {
                            let (ar, cr, br, er) = (r[0] + r[2], r[0] - r[2], r[1] + r[3], r[1] - r[3]);
                            let (ai, ci, bi, ei) = (i[0] + i[2], i[0] - i[2], i[1] + i[3], i[1] - i[3]);
                            r[0] = ar + br;
                            i[0] = ai + bi;
                            r[1] = ar - br;
                            i[1] = ai - bi;
                            r[2] = cr + ei;
                            i[2] = ci - er;
                            r[3] = cr - ei;
                            i[3] = ci + er;
                        }
                    }
                    return;
                }
                if net == Net::Ordered {
                    for &(i, j) in &self.swaps {
                        re.swap(i as usize, j as usize);
                        im.swap(i as usize, j as usize);
                    }
                }
                for (r, i) in re.chunks_exact_mut(block).zip(im.chunks_exact_mut(block)) {
                    // the first two stages: factors 1, then 1 and -i
                    for (r, i) in r.chunks_exact_mut(4).zip(i.chunks_exact_mut(4)) {
                        let (ar, br, cr, dr) = (r[0] + r[1], r[0] - r[1], r[2] + r[3], r[2] - r[3]);
                        let (ai, bi, ci, di) = (i[0] + i[1], i[0] - i[1], i[2] + i[3], i[2] - i[3]);
                        r[0] = ar + cr;
                        i[0] = ai + ci;
                        r[2] = ar - cr;
                        i[2] = ai - ci;
                        r[1] = br + di;
                        i[1] = bi - dr;
                        r[3] = br - di;
                        i[3] = bi + dr;
                    }
                    self.span::<L>(r, i, 4);
                }
                self.span::<L>(re, im, block);
            }

            /// The stages of the transposed network from the half of `re`/`im` down to
            /// half-length `low`: what [`Self::span`] does, mirrored. Two a pass under
            /// the same condition.
            #[inline(always)]
            fn span_down<const L: usize>(&self, re: &mut [$t], im: &mut [$t], low: usize) {
                let mut top = re.len() / 2;
                while top >= low {
                    let h = top / 2;
                    if h >= low && h < self.pair_below {
                        let (wr, wi) = (&self.tw_re[h - 1..2 * h - 1], &self.tw_im[h - 1..2 * h - 1]);
                        let (w2r, w2i) = (&self.tw_re[2 * h - 1..4 * h - 1], &self.tw_im[2 * h - 1..4 * h - 1]);
                        for (r, i) in re.chunks_exact_mut(4 * h).zip(im.chunks_exact_mut(4 * h)) {
                            if h % L == 0 {
                                Self::stages_down::<L>(h, r, i, [wr, wi, w2r, w2i]);
                            } else {
                                Self::stages_down::<4>(h, r, i, [wr, wi, w2r, w2i]);
                            }
                        }
                        top /= 4;
                    } else {
                        let h = top;
                        let (wr, wi) = (&self.tw_re[h - 1..2 * h - 1], &self.tw_im[h - 1..2 * h - 1]);
                        for (r, i) in re.chunks_exact_mut(2 * h).zip(im.chunks_exact_mut(2 * h)) {
                            if h % L == 0 {
                                Self::stage_down::<L>(h, r, i, wr, wi);
                            } else {
                                Self::stage_down::<4>(h, r, i, wr, wi);
                            }
                        }
                        top /= 2;
                    }
                }
            }

            /// One stage of the transposed network: `(a, b)` becomes `(a + b, (a - b) w)`.
            #[inline(always)]
            fn stage_down<const L: usize>(h: usize, r: &mut [$t], i: &mut [$t], wr: &[$t], wi: &[$t]) {
                assert!(h % L == 0 && r.len() == 2 * h && i.len() == 2 * h && wr.len() == h && wi.len() == h);
                let (r, i) = (r.as_mut_ptr(), i.as_mut_ptr());
                for k in (0..h).step_by(L) {
                    // SAFETY: by the assertion `k + L <= h`, and every pointer has `h`
                    // values from its offset on.
                    unsafe {
                        let (ar, br) = (ld::<L>(r, k), ld::<L>(r, h + k));
                        let (ai, bi) = (ld::<L>(i, k), ld::<L>(i, h + k));
                        let (wr, wi) = (ld::<L>(wr.as_ptr(), k), ld::<L>(wi.as_ptr(), k));
                        let (dr, di) = (sub(ar, br), sub(ai, bi));
                        st(r, k, add(ar, br));
                        st(i, k, add(ai, bi));
                        st(r, h + k, mul_sub(dr, wr, di, wi));
                        st(i, h + k, mul_add(dr, wi, di, wr));
                    }
                }
            }

            /// Stages `2h` and `h` of the transposed network on a block of four
            /// quarters `a b c d`: first `(a, c)` and `(b, d)` with the two halves of
            /// `w[2], w[3]`, then `(a, b)` and `(c, d)` with `w[0], w[1]`.
            #[inline(always)]
            fn stages_down<const L: usize>(h: usize, r: &mut [$t], i: &mut [$t], w: [&[$t]; 4]) {
                assert!(h % L == 0 && r.len() == 4 * h && i.len() == 4 * h);
                assert!(w[0].len() == h && w[1].len() == h && w[2].len() == 2 * h && w[3].len() == 2 * h);
                let (r, i) = (r.as_mut_ptr(), i.as_mut_ptr());
                let w = w.map(|w| w.as_ptr());
                for k in (0..h).step_by(L) {
                    // SAFETY: by the assertions `k + L <= h`, and every pointer has `h`
                    // values from each of the offsets used.
                    unsafe {
                        let (ar, br, cr, dr) =
                            (ld::<L>(r, k), ld::<L>(r, h + k), ld::<L>(r, 2 * h + k), ld::<L>(r, 3 * h + k));
                        let (ai, bi, ci, di) =
                            (ld::<L>(i, k), ld::<L>(i, h + k), ld::<L>(i, 2 * h + k), ld::<L>(i, 3 * h + k));
                        let (w2ar, w2ai) = (ld::<L>(w[2], k), ld::<L>(w[3], k));
                        let (w2br, w2bi) = (ld::<L>(w[2], h + k), ld::<L>(w[3], h + k));
                        let (a1r, a1i, er, ei) = (add(ar, cr), add(ai, ci), sub(ar, cr), sub(ai, ci));
                        let (c1r, c1i) = (mul_sub(er, w2ar, ei, w2ai), mul_add(er, w2ai, ei, w2ar));
                        let (b1r, b1i, fr, fi) = (add(br, dr), add(bi, di), sub(br, dr), sub(bi, di));
                        let (d1r, d1i) = (mul_sub(fr, w2br, fi, w2bi), mul_add(fr, w2bi, fi, w2br));
                        let (w1r, w1i) = (ld::<L>(w[0], k), ld::<L>(w[1], k));
                        st(r, k, add(a1r, b1r));
                        st(i, k, add(a1i, b1i));
                        let (gr, gi) = (sub(a1r, b1r), sub(a1i, b1i));
                        st(r, h + k, mul_sub(gr, w1r, gi, w1i));
                        st(i, h + k, mul_add(gr, w1i, gi, w1r));
                        st(r, 2 * h + k, add(c1r, d1r));
                        st(i, 2 * h + k, add(c1i, d1i));
                        let (pr, pi) = (sub(c1r, d1r), sub(c1i, d1i));
                        st(r, 3 * h + k, mul_sub(pr, w1r, pi, w1i));
                        st(i, 3 * h + k, mul_add(pr, w1i, pi, w1r));
                    }
                }
            }

            /// The stages `h, 2h, ..` up to the whole of `re`/`im` (a power of two
            /// times `h`): two a pass while the quarters of a block are less than a
            /// page apart, one a pass from there on (see [`PAIR_BELOW`]).
            #[inline(always)]
            fn span<const L: usize>(&self, re: &mut [$t], im: &mut [$t], mut h: usize) {
                let n = re.len();
                while h < n {
                    let (wr, wi) = (&self.tw_re[h - 1..2 * h - 1], &self.tw_im[h - 1..2 * h - 1]);
                    if 4 * h <= n && h < self.pair_below {
                        let (w2r, w2i) = (&self.tw_re[2 * h - 1..4 * h - 1], &self.tw_im[2 * h - 1..4 * h - 1]);
                        for (r, i) in re.chunks_exact_mut(4 * h).zip(im.chunks_exact_mut(4 * h)) {
                            if h % L == 0 {
                                Self::stages::<L>(h, r, i, [wr, wi, w2r, w2i]);
                            } else {
                                Self::stages::<4>(h, r, i, [wr, wi, w2r, w2i]);
                            }
                        }
                        h *= 4;
                    } else {
                        for (r, i) in re.chunks_exact_mut(2 * h).zip(im.chunks_exact_mut(2 * h)) {
                            if h % L == 0 {
                                Self::stage::<L>(h, r, i, wr, wi);
                            } else {
                                Self::stage::<4>(h, r, i, wr, wi);
                            }
                        }
                        h *= 2;
                    }
                }
            }

            #[cfg(test)]
            #[allow(dead_code)]
            pub(crate) fn rev_pairs(&self) -> &[(u32, u32)] {
                &self.swaps
            }

            #[cfg(test)]
            #[allow(dead_code)]
            pub(crate) fn tune(&mut self, block: usize, pair_below: usize) {
                (self.block, self.pair_below) = (block, pair_below);
            }

            /// One stage on a block of two halves of `h` values, `h` a multiple of `L`.
            #[inline(always)]
            fn stage<const L: usize>(h: usize, r: &mut [$t], i: &mut [$t], wr: &[$t], wi: &[$t]) {
                assert!(h % L == 0 && r.len() == 2 * h && i.len() == 2 * h && wr.len() == h && wi.len() == h);
                let (r, i) = (r.as_mut_ptr(), i.as_mut_ptr());
                for k in (0..h).step_by(L) {
                    // SAFETY: by the assertion `k + L <= h`, and every pointer has `h`
                    // values from its offset on.
                    unsafe {
                        let (ar, br) = (ld::<L>(r, k), ld::<L>(r, h + k));
                        let (ai, bi) = (ld::<L>(i, k), ld::<L>(i, h + k));
                        let (wr, wi) = (ld::<L>(wr.as_ptr(), k), ld::<L>(wi.as_ptr(), k));
                        let (tr, ti) = (mul_sub(br, wr, bi, wi), mul_add(br, wi, bi, wr));
                        st(r, h + k, sub(ar, tr));
                        st(i, h + k, sub(ai, ti));
                        st(r, k, add(ar, tr));
                        st(i, k, add(ai, ti));
                    }
                }
            }

            /// Stages `h` and `2h` on a block of four quarters `a b c d` of `h` values:
            /// first `(a, b)` and `(c, d)` with the factors `w[0], w[1]`, then `(a, c)`
            /// and `(b, d)` with the two halves of `w[2], w[3]`.
            #[inline(always)]
            fn stages<const L: usize>(h: usize, r: &mut [$t], i: &mut [$t], w: [&[$t]; 4]) {
                assert!(h % L == 0 && r.len() == 4 * h && i.len() == 4 * h);
                assert!(w[0].len() == h && w[1].len() == h && w[2].len() == 2 * h && w[3].len() == 2 * h);
                let (r, i) = (r.as_mut_ptr(), i.as_mut_ptr());
                let w = w.map(|w| w.as_ptr());
                for k in (0..h).step_by(L) {
                    // SAFETY: by the assertions `k + L <= h`, and every pointer has `h`
                    // values from each of the offsets used.
                    unsafe {
                        let (w1r, w1i) = (ld::<L>(w[0], k), ld::<L>(w[1], k));
                        let (ar, br, cr, dr) =
                            (ld::<L>(r, k), ld::<L>(r, h + k), ld::<L>(r, 2 * h + k), ld::<L>(r, 3 * h + k));
                        let (ai, bi, ci, di) =
                            (ld::<L>(i, k), ld::<L>(i, h + k), ld::<L>(i, 2 * h + k), ld::<L>(i, 3 * h + k));
                        let (tr, ti) = (mul_sub(br, w1r, bi, w1i), mul_add(br, w1i, bi, w1r));
                        let (b1r, b1i, a1r, a1i) = (sub(ar, tr), sub(ai, ti), add(ar, tr), add(ai, ti));
                        let (ur, ui) = (mul_sub(dr, w1r, di, w1i), mul_add(dr, w1i, di, w1r));
                        let (d1r, d1i, c1r, c1i) = (sub(cr, ur), sub(ci, ui), add(cr, ur), add(ci, ui));
                        let (w2ar, w2ai) = (ld::<L>(w[2], k), ld::<L>(w[3], k));
                        let (vr, vi) = (mul_sub(c1r, w2ar, c1i, w2ai), mul_add(c1r, w2ai, c1i, w2ar));
                        st(r, 2 * h + k, sub(a1r, vr));
                        st(i, 2 * h + k, sub(a1i, vi));
                        st(r, k, add(a1r, vr));
                        st(i, k, add(a1i, vi));
                        let (w2br, w2bi) = (ld::<L>(w[2], h + k), ld::<L>(w[3], h + k));
                        let (xr, xi) = (mul_sub(d1r, w2br, d1i, w2bi), mul_add(d1r, w2bi, d1i, w2br));
                        st(r, 3 * h + k, sub(b1r, xr));
                        st(i, 3 * h + k, sub(b1i, xi));
                        st(r, h + k, add(b1r, xr));
                        st(i, h + k, add(b1i, xi));
                    }
                }
            }

            /// The transform as it is defined, one butterfly at a time.
            #[cfg(test)]
            pub(crate) fn radix2_ref(&self, re: &mut [$t], im: &mut [$t]) {
                let n = self.n;
                for (i, &j) in self.rev.iter().enumerate() {
                    let j = j as usize;
                    if i < j {
                        re.swap(i, j);
                        im.swap(i, j);
                    }
                }
                let mut h = 1;
                // First two stages have trivial twiddles.
                if n >= 2 {
                    for (r, i) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
                        let (a, b) = (r[0], r[1]);
                        r[0] = a + b;
                        r[1] = a - b;
                        let (a, b) = (i[0], i[1]);
                        i[0] = a + b;
                        i[1] = a - b;
                    }
                    h = 2;
                }
                if n >= 4 {
                    for (r, i) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
                        let (ar, ai, br, bi) = (r[0], i[0], r[2], i[2]);
                        r[0] = ar + br;
                        i[0] = ai + bi;
                        r[2] = ar - br;
                        i[2] = ai - bi;
                        // w = -i : t = (bi, -br)
                        let (ar, ai, br, bi) = (r[1], i[1], r[3], i[3]);
                        r[1] = ar + bi;
                        i[1] = ai - br;
                        r[3] = ar - bi;
                        i[3] = ai + br;
                    }
                    h = 4;
                }
                while h < n {
                    let wr = &self.tw_re[h - 1..2 * h - 1];
                    let wi = &self.tw_im[h - 1..2 * h - 1];
                    for (r, i) in re.chunks_exact_mut(2 * h).zip(im.chunks_exact_mut(2 * h)) {
                        let (ra, rb) = r.split_at_mut(h);
                        let (ia, ib) = i.split_at_mut(h);
                        for k in 0..h {
                            let tr = rb[k] * wr[k] - ib[k] * wi[k];
                            let ti = rb[k] * wi[k] + ib[k] * wr[k];
                            rb[k] = ra[k] - tr;
                            ib[k] = ia[k] - ti;
                            ra[k] += tr;
                            ia[k] += ti;
                        }
                    }
                    h *= 2;
                }
            }
        }

        /// Which way through the stages.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Net {
            /// Reorder, then the stages upwards: signal and spectrum in their order.
            Ordered,
            /// The stages upwards from values already in bit-reversed order.
            FromScrambled,
            /// The transposed stages downwards: the result is in bit-reversed order.
            ToScrambled,
        }

        /// `L` values at `p + k`.
        ///
        /// # Safety
        /// They must be readable.
        #[inline(always)]
        unsafe fn ld<const L: usize>(p: *const $t, k: usize) -> [$t; L] {
            unsafe { p.add(k).cast::<[$t; L]>().read_unaligned() }
        }
        /// # Safety
        /// `L` values at `p + k` must be writable.
        #[inline(always)]
        unsafe fn st<const L: usize>(p: *mut $t, k: usize, v: [$t; L]) {
            unsafe { p.add(k).cast::<[$t; L]>().write_unaligned(v) }
        }
        /// The lanes as the vector type of AArch64.
        #[cfg(target_arch = "aarch64")]
        #[inline(always)]
        fn vec<const L: usize>(a: [$t; L]) -> std::arch::aarch64::$nv {
            assert!(L == $lanes);
            // SAFETY: `L` values of `$t` are the size of the vector, lane 0 first.
            unsafe { std::mem::transmute_copy(&a) }
        }
        #[cfg(target_arch = "aarch64")]
        #[inline(always)]
        fn arr<const L: usize>(v: std::arch::aarch64::$nv) -> [$t; L] {
            assert!(L == $lanes);
            // SAFETY: as in `vec`.
            unsafe { std::mem::transmute_copy(&v) }
        }
        // On AArch64 the vector operations are written out (the compiler leaves the
        // arrays as single values there); elsewhere it turns the arrays into vectors.
        // Either way a product is rounded before it is added: no fused operations.
        #[inline(always)]
        fn add<const L: usize>(a: [$t; L], b: [$t; L]) -> [$t; L] {
            #[cfg(target_arch = "aarch64")]
            if L == $lanes {
                // SAFETY: NEON is part of the AArch64 baseline.
                return arr(unsafe { std::arch::aarch64::$nadd(vec(a), vec(b)) });
            }
            std::array::from_fn(|l| a[l] + b[l])
        }
        #[inline(always)]
        fn sub<const L: usize>(a: [$t; L], b: [$t; L]) -> [$t; L] {
            #[cfg(target_arch = "aarch64")]
            if L == $lanes {
                // SAFETY: NEON is part of the AArch64 baseline.
                return arr(unsafe { std::arch::aarch64::$nsub(vec(a), vec(b)) });
            }
            std::array::from_fn(|l| a[l] - b[l])
        }
        #[inline(always)]
        fn mul<const L: usize>(a: [$t; L], b: [$t; L]) -> [$t; L] {
            #[cfg(target_arch = "aarch64")]
            if L == $lanes {
                // SAFETY: NEON is part of the AArch64 baseline.
                return arr(unsafe { std::arch::aarch64::$nmul(vec(a), vec(b)) });
            }
            std::array::from_fn(|l| a[l] * b[l])
        }
        /// `a * b - c * d`, a lane at a time.
        #[inline(always)]
        fn mul_sub<const L: usize>(a: [$t; L], b: [$t; L], c: [$t; L], d: [$t; L]) -> [$t; L] {
            sub(mul(a, b), mul(c, d))
        }
        /// `a * b + c * d`, a lane at a time.
        #[inline(always)]
        fn mul_add<const L: usize>(a: [$t; L], b: [$t; L], c: [$t; L], d: [$t; L]) -> [$t; L] {
            add(mul(a, b), mul(c, d))
        }

        /// Two stages in one pass read and write four quarters of a block in each of
        /// `re` and `im`. From a page apart on, those eight places and the factors
        /// fall into one set of the first-level cache, which has not room for them
        /// all: there the stages go one a pass.
        const PAIR_BELOW: usize = 4096 / std::mem::size_of::<$t>();

        impl Bluestein {
            fn run(&self, re: &mut [$t], im: &mut [$t]) {
                let n = re.len();
                let m = self.m;
                let mut ar = vec![0.0 as $t; m];
                let mut ai = vec![0.0 as $t; m];
                for k in 0..n {
                    ar[k] = re[k] * self.chirp_re[k] - im[k] * self.chirp_im[k];
                    ai[k] = re[k] * self.chirp_im[k] + im[k] * self.chirp_re[k];
                }
                self.inner.forward(&mut ar, &mut ai);
                for k in 0..m {
                    let (xr, xi) = (ar[k], ai[k]);
                    ar[k] = xr * self.kern_re[k] - xi * self.kern_im[k];
                    ai[k] = xr * self.kern_im[k] + xi * self.kern_re[k];
                }
                self.inner.inverse(&mut ar, &mut ai);
                for k in 0..n {
                    re[k] = ar[k] * self.chirp_re[k] - ai[k] * self.chirp_im[k];
                    im[k] = ar[k] * self.chirp_im[k] + ai[k] * self.chirp_re[k];
                }
            }
        }
    };
}

mod f32_impl {
    use super::PI;
    fft_impl!(Fft, f32, 4, 8, 2048, float32x4_t, vaddq_f32, vsubq_f32, vmulq_f32, "Single precision FFT plan.");
}
mod f64_impl {
    use super::PI;
    fft_impl!(Fft64, f64, 2, 4, 1024, float64x2_t, vaddq_f64, vsubq_f64, vmulq_f64, "Double precision FFT plan.");
}
pub use f32_impl::Fft;
pub use f64_impl::Fft64;

/// Window functions (ffmpeg `win_func` names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    Rect,
    Bartlett,
    Hann,
    Hamming,
    Blackman,
    Welch,
    Flattop,
    BlackmanHarris,
    BlackmanNuttall,
    Nuttall,
    Sine,
    Lanczos,
    Gauss,
    Tukey,
    Bohman,
    Parzen,
    Kaiser,
}

impl Window {
    /// Parse an ffmpeg `win_func` name.
    pub fn from_name(s: &str) -> Option<Window> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "rect" => Window::Rect,
            "bartlett" => Window::Bartlett,
            "hann" | "hanning" => Window::Hann,
            "hamming" => Window::Hamming,
            "blackman" => Window::Blackman,
            "welch" => Window::Welch,
            "flattop" => Window::Flattop,
            "bharris" => Window::BlackmanHarris,
            "bnuttall" => Window::BlackmanNuttall,
            "nuttall" => Window::Nuttall,
            "sine" => Window::Sine,
            "lanczos" => Window::Lanczos,
            "gauss" => Window::Gauss,
            "tukey" => Window::Tukey,
            "bohman" => Window::Bohman,
            "parzen" => Window::Parzen,
            "kaiser" => Window::Kaiser,
            _ => return None,
        })
    }

    /// The window as `n` coefficients (symmetric form).
    pub fn coefficients(self, n: usize) -> Vec<f32> {
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![1.0];
        }
        let m = (n - 1) as f64;
        let cosine_sum = |a: &[f64], x: f64| -> f64 {
            a.iter().enumerate().map(|(k, c)| if k % 2 == 0 { *c } else { -*c } * (2.0 * PI * k as f64 * x).cos()).sum()
        };
        (0..n)
            .map(|i| {
                let x = i as f64 / m; // 0..1
                let c = 2.0 * x - 1.0; // -1..1
                let v = match self {
                    Window::Rect => 1.0,
                    Window::Bartlett => 1.0 - c.abs(),
                    Window::Hann => 0.5 - 0.5 * (2.0 * PI * x).cos(),
                    Window::Hamming => 0.54 - 0.46 * (2.0 * PI * x).cos(),
                    Window::Blackman => cosine_sum(&[0.42, 0.5, 0.08], x),
                    Window::Welch => 1.0 - c * c,
                    Window::Flattop => cosine_sum(&[0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368], x),
                    Window::BlackmanHarris => cosine_sum(&[0.35875, 0.48829, 0.14128, 0.01168], x),
                    Window::BlackmanNuttall => cosine_sum(&[0.3635819, 0.4891775, 0.1365995, 0.0106411], x),
                    Window::Nuttall => cosine_sum(&[0.355768, 0.487396, 0.144232, 0.012604], x),
                    Window::Sine => (PI * x).sin(),
                    Window::Lanczos => sinc(c),
                    Window::Gauss => (-0.5 * (c / 0.4).powi(2)).exp(),
                    Window::Tukey => {
                        let a = 0.5;
                        if x < a / 2.0 {
                            0.5 * (1.0 + (2.0 * PI / a * (x - a / 2.0)).cos())
                        } else if x > 1.0 - a / 2.0 {
                            0.5 * (1.0 + (2.0 * PI / a * (x - 1.0 + a / 2.0)).cos())
                        } else {
                            1.0
                        }
                    }
                    Window::Bohman => {
                        let a = c.abs();
                        (1.0 - a) * (PI * a).cos() + (PI * a).sin() / PI
                    }
                    Window::Parzen => {
                        let a = c.abs();
                        if a <= 0.5 {
                            1.0 - 6.0 * a * a * (1.0 - a)
                        } else {
                            2.0 * (1.0 - a).powi(3)
                        }
                    }
                    Window::Kaiser => kaiser(c, 12.0),
                };
                v as f32
            })
            .collect()
    }
}

/// `sin(pi x) / (pi x)`.
#[inline]
pub fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let a = PI * x;
        a.sin() / a
    }
}

/// Modified Bessel function of the first kind, order zero.
pub fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut k = 1.0;
    loop {
        term *= q / (k * k);
        sum += term;
        if term < sum * 1e-17 {
            return sum;
        }
        k += 1.0;
        if k > 500.0 {
            return sum;
        }
    }
}

/// Kaiser window value at `x` in `[-1, 1]` (0 outside).
#[inline]
pub fn kaiser(x: f64, beta: f64) -> f64 {
    if x.abs() >= 1.0 {
        return if x.abs() == 1.0 { 1.0 / bessel_i0(beta) } else { 0.0 };
    }
    bessel_i0(beta * (1.0 - x * x).sqrt()) / bessel_i0(beta)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = re.len();
        let mut or = vec![0.0; n];
        let mut oi = vec![0.0; n];
        for k in 0..n {
            for j in 0..n {
                let a = -2.0 * PI * ((k * j) % n) as f64 / n as f64;
                or[k] += re[j] * a.cos() - im[j] * a.sin();
                oi[k] += re[j] * a.sin() + im[j] * a.cos();
            }
        }
        (or, oi)
    }

    #[test]
    #[ignore]
    fn tmp_bench_fft() {
        for n in [256usize, 2048, 4096, 16384, 65536] {
            let mut rng = crate::util::Rng::new(7);
            let re0: Vec<f32> = (0..n).map(|_| rng.bipolar() as f32).collect();
            let (mut re, mut im) = (re0.clone(), re0.clone());
            let reps = (1 << 24) / n;
            // (block, pair_below); the first is the reference loop, the second swaps only
            let variants = [
                (0, 0),
                (1, 0),
                (2048, 1024),
                (2048, usize::MAX),
                (1024, 1024),
                (4096, 1024),
                (2048, 4096),
                (1 << 30, 1024),
            ];
            let plans: Vec<Fft> = variants
                .iter()
                .map(|&(b, p)| {
                    let mut f = Fft::new(n);
                    if b > 1 {
                        f.tune(b, p);
                    }
                    f
                })
                .collect();
            let mut best = vec![f64::MAX; variants.len()];
            for _ in 0..5 {
                for (which, f) in plans.iter().enumerate() {
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        re.copy_from_slice(&re0);
                        im.copy_from_slice(&re0);
                        match which {
                            0 => f.radix2_ref(&mut re, &mut im),
                            1 => {
                                for &(i, j) in f.rev_pairs() {
                                    re.swap(i as usize, j as usize);
                                    im.swap(i as usize, j as usize);
                                }
                            }
                            8 => {
                                f.forward_scrambled(&mut re, &mut im);
                                f.inverse_scrambled(&mut re, &mut im);
                            }
                            9 => {
                                f.forward(&mut re, &mut im);
                                f.inverse(&mut re, &mut im);
                            }
                            _ => f.forward(&mut re, &mut im),
                        }
                        std::hint::black_box(&mut re);
                    }
                    best[which] = best[which].min(t.elapsed().as_secs_f64() / reps as f64);
                }
            }
            let ns: Vec<String> = best.iter().map(|b| format!("{:.2}", b * 1e9 / n as f64)).collect();
            eprintln!("fftbench n={n} ns/point: ref {} | swaps {} | b2048,p1024 {} | b2048,pInf {} | b1024,p1024 {} | b4096,p1024 {} | b2048,p4096 {} | bInf,p1024 {} | pair scrambled {} | pair ordered {}", ns[0], ns[1], ns[2], ns[3], ns[4], ns[5], ns[6], ns[7], ns[8], ns[9]);
        }
    }

    /// The fast loops give the bits of the plain ones.
    #[test]
    fn radix2_is_the_reference() {
        let mut rng = crate::util::Rng::new(11);
        for bits in 0..=15 {
            let n = 1usize << bits;
            let re: Vec<f64> = (0..n).map(|_| rng.bipolar()).collect();
            let im: Vec<f64> = (0..n).map(|_| rng.bipolar()).collect();
            let f = Fft64::new(n);
            let (mut a, mut b) = (re.clone(), im.clone());
            let (mut c, mut d) = (re.clone(), im.clone());
            f.forward(&mut a, &mut b);
            f.radix2_ref(&mut c, &mut d);
            assert!(a.iter().zip(&c).chain(b.iter().zip(&d)).all(|(x, y)| x.to_bits() == y.to_bits()), "f64 n={n}");
            let f = Fft::new(n);
            let (re, im): (Vec<f32>, Vec<f32>) =
                (re.iter().map(|v| *v as f32).collect(), im.iter().map(|v| *v as f32).collect());
            let (mut a, mut b) = (re.clone(), im.clone());
            let (mut c, mut d) = (re.clone(), im.clone());
            f.forward(&mut a, &mut b);
            f.radix2_ref(&mut c, &mut d);
            assert!(a.iter().zip(&c).chain(b.iter().zip(&d)).all(|(x, y)| x.to_bits() == y.to_bits()), "f32 n={n}");
        }
    }

    #[test]
    fn matches_dft_all_sizes() {
        let mut rng = crate::util::Rng::new(7);
        for n in [1usize, 2, 3, 4, 5, 7, 8, 12, 16, 17, 30, 64, 100, 127, 128, 257, 480, 1000] {
            let re: Vec<f64> = (0..n).map(|_| rng.bipolar()).collect();
            let im: Vec<f64> = (0..n).map(|_| rng.bipolar()).collect();
            let (er, ei) = dft(&re, &im);
            let f = Fft64::new(n);
            let (mut r, mut i) = (re.clone(), im.clone());
            f.forward(&mut r, &mut i);
            for k in 0..n {
                assert!((r[k] - er[k]).abs() < 1e-9 && (i[k] - ei[k]).abs() < 1e-9, "n={n} k={k}");
            }
            f.inverse(&mut r, &mut i);
            for k in 0..n {
                assert!((r[k] - re[k]).abs() < 1e-10 && (i[k] - im[k]).abs() < 1e-10, "inverse n={n}");
            }
            // single precision
            let f = Fft::new(n);
            let mut r: Vec<f32> = re.iter().map(|v| *v as f32).collect();
            let mut i: Vec<f32> = im.iter().map(|v| *v as f32).collect();
            f.forward(&mut r, &mut i);
            for k in 0..n {
                assert!((r[k] as f64 - er[k]).abs() < 2e-3 && (i[k] as f64 - ei[k]).abs() < 2e-3, "f32 n={n} k={k}");
            }
        }
    }

    /// The transform without reordering is the transform, in bit-reversed order; its
    /// inverse is the inverse, to the bit.
    #[test]
    fn scrambled_is_the_transform() {
        let mut rng = crate::util::Rng::new(5);
        for bits in 0..=14 {
            let n = 1usize << bits;
            let re: Vec<f32> = (0..n).map(|_| rng.bipolar() as f32).collect();
            let im: Vec<f32> = (0..n).map(|_| rng.bipolar() as f32).collect();
            let f = Fft::new(n);
            let (mut a, mut b) = (re.clone(), im.clone());
            f.forward(&mut a, &mut b);
            let (mut c, mut d) = (re.clone(), im.clone());
            f.forward_scrambled(&mut c, &mut d);
            f.scramble(&mut c);
            f.scramble(&mut d);
            let tol = 2e-6 * (n as f32).sqrt() * (bits as f32 + 1.0);
            for k in 0..n {
                assert!((a[k] - c[k]).abs() <= tol && (b[k] - d[k]).abs() <= tol, "n={n} k={k}: {} {}", a[k], c[k]);
            }
            // back: the scrambled inverse of the scrambled spectrum, bit for bit
            let (mut e, mut g) = (a.clone(), b.clone());
            f.inverse(&mut e, &mut g);
            f.scramble(&mut a);
            f.scramble(&mut b);
            f.inverse_scrambled(&mut a, &mut b);
            assert!(a.iter().zip(&e).chain(b.iter().zip(&g)).all(|(x, y)| x.to_bits() == y.to_bits()), "inverse n={n}");
            for k in 0..n {
                assert!((a[k] - re[k]).abs() <= 1e-4 && (b[k] - im[k]).abs() <= 1e-4, "round trip n={n}");
            }
            let f = Fft64::new(n);
            let (re, im): (Vec<f64>, Vec<f64>) =
                (re.iter().map(|v| *v as f64).collect(), im.iter().map(|v| *v as f64).collect());
            let (mut a, mut b) = (re.clone(), im.clone());
            f.forward(&mut a, &mut b);
            let (mut c, mut d) = (re.clone(), im.clone());
            f.forward_scrambled(&mut c, &mut d);
            f.inverse_scrambled(&mut c, &mut d);
            for k in 0..n {
                assert!((c[k] - re[k]).abs() <= 1e-12 && (d[k] - im[k]).abs() <= 1e-12, "f64 round trip n={n}");
            }
        }
    }

    #[test]
    fn parseval_and_tone() {
        let n = 4096;
        let f = Fft::new(n);
        let x: Vec<f32> = (0..n).map(|i| (2.0 * PI * 100.0 * i as f64 / n as f64).sin() as f32).collect();
        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];
        f.forward_real(&x, &mut re, &mut im);
        let mag = |k: usize| (re[k] * re[k] + im[k] * im[k]).sqrt();
        assert!((mag(100) - n as f32 / 2.0).abs() < 0.05);
        assert!(mag(101) < 0.05 && mag(99) < 0.05);
        let e_t: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
        let e_f: f64 = (0..n).map(|k| (mag(k) as f64).powi(2)).sum::<f64>() / n as f64;
        assert!((e_t - e_f).abs() / e_t < 1e-5);
    }

    #[test]
    fn windows() {
        let h = Window::Hann.coefficients(9);
        assert!(h[0].abs() < 1e-7 && (h[4] - 1.0).abs() < 1e-7 && (h[2] - 0.5).abs() < 1e-6);
        assert!(Window::Rect.coefficients(5).iter().all(|v| *v == 1.0));
        for w in [Window::Blackman, Window::Hamming, Window::Kaiser, Window::Nuttall, Window::Parzen, Window::Bohman] {
            let c = w.coefficients(65);
            assert!((c[32] - 1.0).abs() < 1e-3, "{w:?} centre {}", c[32]);
            for i in 0..32 {
                assert!((c[i] - c[64 - i]).abs() < 1e-5, "{w:?} asymmetric");
            }
        }
        assert!((bessel_i0(1.0) - 1.2660658777520084).abs() < 1e-12);
        assert_eq!(Window::from_name("hanning"), Some(Window::Hann));
    }
}
