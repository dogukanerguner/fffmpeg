//! Rows of 8 or 16 samples in one register: NEON on AArch64, SSE2 (which every x86-64
//! processor has) on x86-64, an array elsewhere. All of them give the same samples.
//!
//! `N` is 8 or 16; of a row of 8 the upper half of the register holds zeros.
#![allow(unsafe_code)]

#[cfg(target_arch = "aarch64")]
pub(crate) use arm::*;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) use portable::*;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::*;

#[cfg(target_arch = "aarch64")]
mod arm {
    // SAFETY (of all blocks): NEON is there on every AArch64 processor; `load` and `store` ask
    // their callers for the memory.
    use std::arch::aarch64::*;

    pub(crate) type Row = uint8x16_t;
    /// Sums of two rows.
    pub(crate) type Sums = (uint16x8_t, uint16x8_t);

    /// # Safety
    /// `N` bytes at `p` can be read.
    #[inline(always)]
    pub(crate) unsafe fn load<const N: usize>(p: *const u8) -> Row {
        unsafe {
            if N == 16 {
                vld1q_u8(p)
            } else {
                vcombine_u8(vld1_u8(p), vdup_n_u8(0))
            }
        }
    }

    /// # Safety
    /// `N` bytes at `p` can be written.
    #[inline(always)]
    pub(crate) unsafe fn store<const N: usize>(p: *mut u8, v: Row) {
        unsafe {
            if N == 16 {
                vst1q_u8(p, v)
            } else {
                vst1_u8(p, vget_low_u8(v))
            }
        }
    }

    /// `(a + b + 1) / 2`
    #[inline(always)]
    pub(crate) fn mean(a: Row, b: Row) -> Row {
        unsafe { vrhaddq_u8(a, b) }
    }

    #[inline(always)]
    pub(crate) fn sums(a: Row, b: Row) -> Sums {
        unsafe { (vaddl_u8(vget_low_u8(a), vget_low_u8(b)), vaddl_high_u8(a, b)) }
    }

    /// `(a + b + c + d + 2) / 4`
    #[inline(always)]
    pub(crate) fn mean4(a: Sums, b: Sums) -> Row {
        unsafe { vrshrn_high_n_u16::<2>(vrshrn_n_u16::<2>(vaddq_u16(a.0, b.0)), vaddq_u16(a.1, b.1)) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    // SAFETY (of all blocks): SSE2 is there on every x86-64 processor; `load` and `store` ask
    // their callers for the memory.
    use std::arch::x86_64::*;

    pub(crate) type Row = __m128i;
    /// The mean of two rows, and what was lost.
    pub(crate) type Sums = (__m128i, __m128i);

    /// # Safety
    /// `N` bytes at `p` can be read.
    #[inline(always)]
    pub(crate) unsafe fn load<const N: usize>(p: *const u8) -> Row {
        unsafe {
            if N == 16 {
                _mm_loadu_si128(p.cast())
            } else {
                _mm_loadl_epi64(p.cast())
            }
        }
    }

    /// # Safety
    /// `N` bytes at `p` can be written.
    #[inline(always)]
    pub(crate) unsafe fn store<const N: usize>(p: *mut u8, v: Row) {
        unsafe {
            if N == 16 {
                _mm_storeu_si128(p.cast(), v)
            } else {
                _mm_storel_epi64(p.cast(), v)
            }
        }
    }

    /// `(a + b + 1) / 2`
    #[inline(always)]
    pub(crate) fn mean(a: Row, b: Row) -> Row {
        unsafe { _mm_avg_epu8(a, b) }
    }

    #[inline(always)]
    pub(crate) fn sums(a: Row, b: Row) -> Sums {
        unsafe { (_mm_avg_epu8(a, b), _mm_xor_si128(a, b)) }
    }

    /// `(a + b + c + d + 2) / 4`: the mean of the means is one too much where both steps were
    /// rounded up.
    #[inline(always)]
    pub(crate) fn mean4(a: Sums, b: Sums) -> Row {
        unsafe {
            let lost = _mm_and_si128(_mm_or_si128(a.1, b.1), _mm_xor_si128(a.0, b.0));
            _mm_sub_epi8(_mm_avg_epu8(a.0, b.0), _mm_and_si128(lost, _mm_set1_epi8(1)))
        }
    }
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
#[allow(dead_code)]
mod portable {
    pub(crate) type Row = [u8; 16];
    pub(crate) type Sums = [u16; 16];

    /// # Safety
    /// `N` bytes at `p` can be read.
    #[inline(always)]
    pub(crate) unsafe fn load<const N: usize>(p: *const u8) -> Row {
        let mut r = [0; 16];
        // SAFETY: as promised by the caller.
        r[..N].copy_from_slice(unsafe { std::slice::from_raw_parts(p, N) });
        r
    }

    /// # Safety
    /// `N` bytes at `p` can be written.
    #[inline(always)]
    pub(crate) unsafe fn store<const N: usize>(p: *mut u8, v: Row) {
        // SAFETY: as promised by the caller.
        unsafe { std::slice::from_raw_parts_mut(p, N) }.copy_from_slice(&v[..N]);
    }

    /// `(a + b + 1) / 2`
    #[inline(always)]
    pub(crate) fn mean(a: Row, b: Row) -> Row {
        std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8)
    }

    #[inline(always)]
    pub(crate) fn sums(a: Row, b: Row) -> Sums {
        std::array::from_fn(|i| u16::from(a[i]) + u16::from(b[i]))
    }

    /// `(a + b + c + d + 2) / 4`
    #[inline(always)]
    pub(crate) fn mean4(a: Sums, b: Sums) -> Row {
        std::array::from_fn(|i| ((a[i] + b[i] + 2) >> 2) as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::{portable as p, *};

    #[test]
    fn rows_are_exact() {
        let mut s = 7u32;
        for round in 0..5000 {
            let d: [u8; 64] = std::array::from_fn(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                // (many neighbours, so that every rounding comes up)
                if round % 2 == 0 {
                    (s >> 24) as u8
                } else {
                    100 + (s >> 30) as u8
                }
            });
            let (mut a, mut b) = ([9u8; 48], [9u8; 48]);
            // SAFETY: `d` has four rows of 16, `a` and `b` three.
            unsafe {
                let r: [Row; 4] = std::array::from_fn(|i| load::<16>(d.as_ptr().add(i * 16)));
                store::<16>(a.as_mut_ptr(), mean(r[0], r[1]));
                store::<16>(a.as_mut_ptr().add(16), mean4(sums(r[0], r[1]), sums(r[2], r[3])));
                store::<8>(a.as_mut_ptr().add(32), mean(load::<8>(d.as_ptr()), load::<8>(d.as_ptr().add(20))));
                let r: [p::Row; 4] = std::array::from_fn(|i| p::load::<16>(d.as_ptr().add(i * 16)));
                p::store::<16>(b.as_mut_ptr(), p::mean(r[0], r[1]));
                p::store::<16>(b.as_mut_ptr().add(16), p::mean4(p::sums(r[0], r[1]), p::sums(r[2], r[3])));
                let (x, y) = (p::load::<8>(d.as_ptr()), p::load::<8>(d.as_ptr().add(20)));
                p::store::<8>(b.as_mut_ptr().add(32), p::mean(x, y));
            }
            assert_eq!(a, b);
        }
    }
}
