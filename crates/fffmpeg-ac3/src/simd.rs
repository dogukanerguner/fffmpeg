//! `f32` lanes for the transform kernels.
//!
//! [`Lanes`] has these implementations: [`Portable`] (plain arrays, the reference),
//! [`Neon`] on aarch64, and on x86-64 [`Sse`] with four lanes and [`Avx`] with eight, for
//! the CPUs that have it. Every operation is one IEEE single precision operation per lane
//! and none of them is fused, so all give the same bits and the kernels written against
//! the trait do not depend on the CPU.

/// `N` `f32` values processed together.
pub trait Lanes: Copy {
    const N: usize;
    /// `N` values of `s` starting at `at`.
    fn at(s: &[f32], at: usize) -> Self;
    fn put(self, s: &mut [f32], at: usize);
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn neg(self) -> Self;
    /// Lanes in reverse order.
    fn rev(self) -> Self;
    /// The values `a b` split into those at even and at odd positions.
    fn unzip(a: Self, b: Self) -> (Self, Self);
    /// `a0 b0 a1 b1 ...`, the first half and the second.
    fn zip(a: Self, b: Self) -> (Self, Self);
}

/// Four lanes.
pub trait Quad: Lanes {
    /// Rows become columns.
    fn transpose(rows: [Self; 4]) -> [Self; 4];
}

/// The reference implementation (only the tests use it where there is another one).
#[derive(Clone, Copy)]
#[cfg_attr(any(target_arch = "aarch64", target_arch = "x86_64"), allow(dead_code))]
pub struct Portable<const N: usize>([f32; N]);

impl<const N: usize> Lanes for Portable<N> {
    const N: usize = N;
    #[inline(always)]
    fn at(s: &[f32], at: usize) -> Self {
        Portable(s[at..at + N].try_into().unwrap())
    }
    #[inline(always)]
    fn put(self, s: &mut [f32], at: usize) {
        s[at..at + N].copy_from_slice(&self.0);
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Portable(std::array::from_fn(|i| self.0[i] + b.0[i]))
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Portable(std::array::from_fn(|i| self.0[i] - b.0[i]))
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Portable(std::array::from_fn(|i| self.0[i] * b.0[i]))
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Portable(self.0.map(|v| -v))
    }
    #[inline(always)]
    fn rev(self) -> Self {
        Portable(std::array::from_fn(|i| self.0[N - 1 - i]))
    }
    #[inline(always)]
    fn unzip(a: Self, b: Self) -> (Self, Self) {
        let v = |i: usize| if i < N { a.0[i] } else { b.0[i - N] };
        (Portable(std::array::from_fn(|i| v(2 * i))), Portable(std::array::from_fn(|i| v(2 * i + 1))))
    }
    #[inline(always)]
    fn zip(a: Self, b: Self) -> (Self, Self) {
        let v = |i: usize| if i % 2 == 0 { a.0[i / 2] } else { b.0[i / 2] };
        (Portable(std::array::from_fn(v)), Portable(std::array::from_fn(|i| v(i + N))))
    }
}

impl Quad for Portable<4> {
    #[inline(always)]
    fn transpose(r: [Self; 4]) -> [Self; 4] {
        std::array::from_fn(|i| Portable(std::array::from_fn(|j| r[j].0[i])))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::{Lanes, Quad};
    use std::arch::aarch64::*;

    /// NEON is part of the aarch64 baseline: no run-time detection.
    ///
    /// SAFETY of the `unsafe` blocks below: the register-only intrinsics are unsafe to
    /// call only because they are `#[target_feature(enable = "neon")]` functions, and
    /// every aarch64 target this crate builds for has NEON.
    #[derive(Clone, Copy)]
    pub struct Neon(float32x4_t);

    impl Lanes for Neon {
        const N: usize = 4;
        #[inline(always)]
        fn at(s: &[f32], at: usize) -> Self {
            let a = &s[at..at + 4];
            // SAFETY: `a` is four readable floats.
            Neon(unsafe { vld1q_f32(a.as_ptr()) })
        }
        #[inline(always)]
        fn put(self, s: &mut [f32], at: usize) {
            let a = &mut s[at..at + 4];
            // SAFETY: `a` is four writable floats.
            unsafe { vst1q_f32(a.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Neon(unsafe { vaddq_f32(self.0, b.0) })
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            Neon(unsafe { vsubq_f32(self.0, b.0) })
        }
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            Neon(unsafe { vmulq_f32(self.0, b.0) })
        }
        #[inline(always)]
        fn neg(self) -> Self {
            Neon(unsafe { vnegq_f32(self.0) })
        }
        #[inline(always)]
        fn rev(self) -> Self {
            Neon(unsafe {
                let r = vrev64q_f32(self.0);
                vextq_f32::<2>(r, r)
            })
        }
        #[inline(always)]
        fn unzip(a: Self, b: Self) -> (Self, Self) {
            unsafe { (Neon(vuzp1q_f32(a.0, b.0)), Neon(vuzp2q_f32(a.0, b.0))) }
        }
        #[inline(always)]
        fn zip(a: Self, b: Self) -> (Self, Self) {
            unsafe { (Neon(vzip1q_f32(a.0, b.0)), Neon(vzip2q_f32(a.0, b.0))) }
        }
    }

    impl Quad for Neon {
        #[inline(always)]
        fn transpose(r: [Self; 4]) -> [Self; 4] {
            unsafe {
                // a0 b0 a2 b2 | a1 b1 a3 b3 | c0 d0 c2 d2 | c1 d1 c3 d3
                let (t0, t1) = (vtrn1q_f32(r[0].0, r[1].0), vtrn2q_f32(r[0].0, r[1].0));
                let (t2, t3) = (vtrn1q_f32(r[2].0, r[3].0), vtrn2q_f32(r[2].0, r[3].0));
                let lo = |a, b| Neon(vcombine_f32(vget_low_f32(a), vget_low_f32(b)));
                let hi = |a, b| Neon(vcombine_f32(vget_high_f32(a), vget_high_f32(b)));
                [lo(t0, t2), lo(t1, t3), hi(t0, t2), hi(t1, t3)]
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Lanes, Quad};
    use std::arch::x86_64::*;

    /// SSE is part of the x86-64 baseline: no run-time detection.
    #[derive(Clone, Copy)]
    pub struct Sse(__m128);

    // SAFETY of the `unsafe` blocks: the register-only intrinsics need nothing but SSE.
    #[allow(unused_unsafe)]
    impl Lanes for Sse {
        const N: usize = 4;
        #[inline(always)]
        fn at(s: &[f32], at: usize) -> Self {
            let a = &s[at..at + 4];
            // SAFETY: `a` is four readable floats.
            Sse(unsafe { _mm_loadu_ps(a.as_ptr()) })
        }
        #[inline(always)]
        fn put(self, s: &mut [f32], at: usize) {
            let a = &mut s[at..at + 4];
            // SAFETY: `a` is four writable floats.
            unsafe { _mm_storeu_ps(a.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Sse(unsafe { _mm_add_ps(self.0, b.0) })
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            Sse(unsafe { _mm_sub_ps(self.0, b.0) })
        }
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            Sse(unsafe { _mm_mul_ps(self.0, b.0) })
        }
        #[inline(always)]
        fn neg(self) -> Self {
            Sse(unsafe { _mm_xor_ps(self.0, _mm_set1_ps(-0.0)) })
        }
        #[inline(always)]
        fn rev(self) -> Self {
            Sse(unsafe { _mm_shuffle_ps::<0b00_01_10_11>(self.0, self.0) })
        }
        #[inline(always)]
        fn unzip(a: Self, b: Self) -> (Self, Self) {
            unsafe { (Sse(_mm_shuffle_ps::<0b10_00_10_00>(a.0, b.0)), Sse(_mm_shuffle_ps::<0b11_01_11_01>(a.0, b.0))) }
        }
        #[inline(always)]
        fn zip(a: Self, b: Self) -> (Self, Self) {
            unsafe { (Sse(_mm_unpacklo_ps(a.0, b.0)), Sse(_mm_unpackhi_ps(a.0, b.0))) }
        }
    }

    #[allow(unused_unsafe)]
    impl Quad for Sse {
        #[inline(always)]
        fn transpose(r: [Self; 4]) -> [Self; 4] {
            unsafe {
                let (t0, t1) = (_mm_unpacklo_ps(r[0].0, r[1].0), _mm_unpackhi_ps(r[0].0, r[1].0));
                let (t2, t3) = (_mm_unpacklo_ps(r[2].0, r[3].0), _mm_unpackhi_ps(r[2].0, r[3].0));
                [
                    Sse(_mm_movelh_ps(t0, t2)),
                    Sse(_mm_movehl_ps(t2, t0)),
                    Sse(_mm_movelh_ps(t1, t3)),
                    Sse(_mm_movehl_ps(t3, t1)),
                ]
            }
        }
    }

    /// Eight lanes. Only for code that runs after [`avx`] said yes, inside a function
    /// compiled for AVX (that is what every `unsafe` block below relies on).
    #[derive(Clone, Copy)]
    pub struct Avx(__m256);

    impl Lanes for Avx {
        const N: usize = 8;
        #[inline(always)]
        fn at(s: &[f32], at: usize) -> Self {
            let a = &s[at..at + 8];
            // SAFETY: `a` is eight readable floats.
            Avx(unsafe { _mm256_loadu_ps(a.as_ptr()) })
        }
        #[inline(always)]
        fn put(self, s: &mut [f32], at: usize) {
            let a = &mut s[at..at + 8];
            // SAFETY: `a` is eight writable floats.
            unsafe { _mm256_storeu_ps(a.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Avx(unsafe { _mm256_add_ps(self.0, b.0) })
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            Avx(unsafe { _mm256_sub_ps(self.0, b.0) })
        }
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            Avx(unsafe { _mm256_mul_ps(self.0, b.0) })
        }
        #[inline(always)]
        fn neg(self) -> Self {
            Avx(unsafe { _mm256_xor_ps(self.0, _mm256_set1_ps(-0.0)) })
        }
        #[inline(always)]
        fn rev(self) -> Self {
            Avx(unsafe {
                let v = _mm256_permute_ps::<0b00_01_10_11>(self.0);
                _mm256_permute2f128_ps::<1>(v, v)
            })
        }
        #[inline(always)]
        fn unzip(a: Self, b: Self) -> (Self, Self) {
            unsafe {
                // a0..a3 b0..b3 and a4..a7 b4..b7
                let lo = _mm256_permute2f128_ps::<0x20>(a.0, b.0);
                let hi = _mm256_permute2f128_ps::<0x31>(a.0, b.0);
                (Avx(_mm256_shuffle_ps::<0b10_00_10_00>(lo, hi)), Avx(_mm256_shuffle_ps::<0b11_01_11_01>(lo, hi)))
            }
        }
        #[inline(always)]
        fn zip(a: Self, b: Self) -> (Self, Self) {
            unsafe {
                let (lo, hi) = (_mm256_unpacklo_ps(a.0, b.0), _mm256_unpackhi_ps(a.0, b.0));
                (Avx(_mm256_permute2f128_ps::<0x20>(lo, hi)), Avx(_mm256_permute2f128_ps::<0x31>(lo, hi)))
            }
        }
    }

    /// Can [`Avx`] be used? (`FFFMPEG_SIMD` lowers it like the other kernels.)
    #[inline]
    pub fn avx() -> bool {
        fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2
    }
}
#[cfg(target_arch = "x86_64")]
pub use x86::{avx, Avx};

/// The four lanes of this CPU.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub type Native = neon::Neon;
#[cfg(target_arch = "x86_64")]
pub type Native = x86::Sse;
#[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
pub type Native = Portable<4>;

#[cfg(test)]
mod tests {
    use super::*;

    fn bits<V: Lanes>(v: V) -> Vec<u32> {
        let mut a = [0.0; 8];
        v.put(&mut a, 0);
        a[..V::N].iter().map(|v| v.to_bits()).collect()
    }

    fn ops<V: Lanes>(x: &[f32; 32]) -> Vec<Vec<u32>> {
        let v = |i: usize| V::at(x, V::N * i);
        let (a, b, c, d) = (v(0), v(1), v(2), v(3));
        let mut out = vec![bits(a.add(b)), bits(a.sub(b)), bits(a.mul(b)), bits(a.neg()), bits(a.rev())];
        let (e, o) = V::unzip(a, b);
        let (l, h) = V::zip(c, d);
        out.extend([bits(e), bits(o), bits(l), bits(h)]);
        let mut y = [0.0f32; 10];
        a.mul(c).sub(b.mul(d)).put(&mut y, 1);
        out.push(y.iter().map(|v| v.to_bits()).collect());
        out
    }
    fn turned<V: Quad>(x: &[f32; 32]) -> Vec<Vec<u32>> {
        V::transpose([0, 4, 8, 12].map(|i| V::at(x, i))).map(bits).to_vec()
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    fn ops_avx(x: &[f32; 32]) -> Vec<Vec<u32>> {
        ops::<Avx>(x)
    }

    /// Every operation of the native lanes against the reference.
    #[test]
    fn native_lanes_match_the_reference() {
        let mut seed = 12345u32;
        for round in 0..200 {
            let mut x = [0.0f32; 32];
            for v in &mut x {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                // all magnitudes, both signs; some rounds with tiny values (subnormal products)
                let e = if round % 4 == 0 { -60 } else { (seed >> 28) as i32 - 8 };
                *v = ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0)
                    * 2f32.powi(e)
                    * 1e-20f32.powi((round % 4 == 0) as i32);
            }
            assert_eq!(ops::<Native>(&x), ops::<Portable<4>>(&x), "round {round}");
            assert_eq!(turned::<Native>(&x), turned::<Portable<4>>(&x), "round {round}");
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx") {
                // SAFETY: the feature was just detected.
                assert_eq!(unsafe { ops_avx(&x) }, ops::<Portable<8>>(&x), "round {round}");
            }
        }
        // lane order of the shuffles
        let x: [f32; 32] = std::array::from_fn(|i| i as f32);
        let v = |i: usize| Native::at(&x, 4 * i);
        assert_eq!(bits(v(0).rev()), [3.0f32, 2.0, 1.0, 0.0].map(f32::to_bits));
        assert_eq!(bits(Native::unzip(v(0), v(1)).1), [1.0f32, 3.0, 5.0, 7.0].map(f32::to_bits));
        assert_eq!(bits(Native::zip(v(0), v(1)).1), [2.0f32, 6.0, 3.0, 7.0].map(f32::to_bits));
        assert_eq!(bits(Native::transpose([v(0), v(1), v(2), v(3)])[1]), [1.0f32, 5.0, 9.0, 13.0].map(f32::to_bits));
    }
}
