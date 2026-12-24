//! Four `f32` lanes for the transform kernels.
//!
//! [`Lanes`] has two implementations: [`Portable`] (plain arrays, the reference; the
//! compiler vectorizes most of it) and, on aarch64, [`Neon`]. Every operation is one
//! IEEE single precision operation per lane and none of them is fused, so the two give
//! the same bits and the kernels written against the trait do not depend on the CPU.

/// Four `f32` values processed together.
pub trait Lanes: Copy {
    fn load(a: &[f32; 4]) -> Self;
    fn store(self, a: &mut [f32; 4]);
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn neg(self) -> Self;
    /// Lanes in reverse order.
    fn rev(self) -> Self;
    /// The eight values `a b` split into those at even and at odd positions.
    fn unzip(a: Self, b: Self) -> (Self, Self);
    /// `a0 b0 a1 b1` and `a2 b2 a3 b3`.
    fn zip(a: Self, b: Self) -> (Self, Self);
    /// Rows become columns.
    fn transpose(rows: [Self; 4]) -> [Self; 4];

    /// Four values of `s` starting at `at`.
    #[inline(always)]
    fn at(s: &[f32], at: usize) -> Self {
        Self::load(s[at..at + 4].try_into().unwrap())
    }
    #[inline(always)]
    fn put(self, s: &mut [f32], at: usize) {
        self.store((&mut s[at..at + 4]).try_into().unwrap());
    }
}

/// The reference implementation (on aarch64 only the tests use it).
#[derive(Clone, Copy)]
#[cfg_attr(all(target_arch = "aarch64", target_feature = "neon"), allow(dead_code))]
pub struct Portable([f32; 4]);

impl Lanes for Portable {
    #[inline(always)]
    fn load(a: &[f32; 4]) -> Self {
        Portable(*a)
    }
    #[inline(always)]
    fn store(self, a: &mut [f32; 4]) {
        *a = self.0;
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        let (a, b) = (self.0, b.0);
        Portable([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        let (a, b) = (self.0, b.0);
        Portable([a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]])
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let (a, b) = (self.0, b.0);
        Portable([a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]])
    }
    #[inline(always)]
    fn neg(self) -> Self {
        let a = self.0;
        Portable([-a[0], -a[1], -a[2], -a[3]])
    }
    #[inline(always)]
    fn rev(self) -> Self {
        let a = self.0;
        Portable([a[3], a[2], a[1], a[0]])
    }
    #[inline(always)]
    fn unzip(a: Self, b: Self) -> (Self, Self) {
        let (a, b) = (a.0, b.0);
        (Portable([a[0], a[2], b[0], b[2]]), Portable([a[1], a[3], b[1], b[3]]))
    }
    #[inline(always)]
    fn zip(a: Self, b: Self) -> (Self, Self) {
        let (a, b) = (a.0, b.0);
        (Portable([a[0], b[0], a[1], b[1]]), Portable([a[2], b[2], a[3], b[3]]))
    }
    #[inline(always)]
    fn transpose(r: [Self; 4]) -> [Self; 4] {
        let col = |i: usize| Portable([r[0].0[i], r[1].0[i], r[2].0[i], r[3].0[i]]);
        [col(0), col(1), col(2), col(3)]
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::Lanes;
    use std::arch::aarch64::*;

    /// NEON is part of the aarch64 baseline: no run-time detection.
    ///
    /// SAFETY of the `unsafe` blocks below: the register-only intrinsics are unsafe to
    /// call only because they are `#[target_feature(enable = "neon")]` functions, and
    /// every aarch64 target this crate builds for has NEON.
    #[derive(Clone, Copy)]
    pub struct Neon(float32x4_t);

    impl Lanes for Neon {
        #[inline(always)]
        fn load(a: &[f32; 4]) -> Self {
            // SAFETY: `a` is four readable floats.
            Neon(unsafe { vld1q_f32(a.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, a: &mut [f32; 4]) {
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

/// The implementation the decoder uses on this CPU.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub type Native = neon::Neon;
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
pub type Native = Portable;

#[cfg(test)]
mod tests {
    use super::*;

    fn bits<V: Lanes>(v: V) -> [u32; 4] {
        let mut a = [0.0; 4];
        v.store(&mut a);
        a.map(f32::to_bits)
    }

    /// Every operation of the native lanes against the reference.
    #[test]
    fn native_lanes_match_the_reference() {
        fn ops<V: Lanes>(x: &[f32; 16]) -> Vec<[u32; 4]> {
            let v = |i: usize| V::at(x, 4 * i);
            let (a, b, c, d) = (v(0), v(1), v(2), v(3));
            let mut out = vec![bits(a.add(b)), bits(a.sub(b)), bits(a.mul(b)), bits(a.neg()), bits(a.rev())];
            let (e, o) = V::unzip(a, b);
            let (l, h) = V::zip(c, d);
            out.extend([bits(e), bits(o), bits(l), bits(h)]);
            out.extend(V::transpose([a, b, c, d]).map(bits));
            let mut y = [0.0f32; 6];
            a.mul(c).sub(b.mul(d)).put(&mut y, 1);
            out.push([y[0].to_bits(), y[1].to_bits(), y[4].to_bits(), y[5].to_bits()]);
            out
        }
        let mut seed = 12345u32;
        for round in 0..200 {
            let mut x = [0.0f32; 16];
            for v in &mut x {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                // all magnitudes, both signs; some rounds with tiny values (subnormal products)
                let e = if round % 4 == 0 { -60 } else { (seed >> 28) as i32 - 8 };
                *v = ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0)
                    * 2f32.powi(e)
                    * 1e-20f32.powi((round % 4 == 0) as i32);
            }
            assert_eq!(ops::<Native>(&x), ops::<Portable>(&x), "round {round}");
        }
        // lane order of the shuffles
        let x: [f32; 16] = std::array::from_fn(|i| i as f32);
        let v = |i: usize| Native::at(&x, 4 * i);
        assert_eq!(bits(v(0).rev()), [3.0f32, 2.0, 1.0, 0.0].map(f32::to_bits));
        assert_eq!(bits(Native::unzip(v(0), v(1)).1), [1.0f32, 3.0, 5.0, 7.0].map(f32::to_bits));
        assert_eq!(bits(Native::zip(v(0), v(1)).1), [2.0f32, 6.0, 3.0, 7.0].map(f32::to_bits));
        assert_eq!(bits(Native::transpose([v(0), v(1), v(2), v(3)])[1]), [1.0f32, 5.0, 9.0, 13.0].map(f32::to_bits));
    }
}
