//! Eight 16-bit lanes with the few operations the loop filter needs: SSE2 on x86-64, which
//! every such processor has, NEON on arm64, and arrays elsewhere.

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct V8(__m128i);

    // SAFETY (all blocks here): SSE2 is part of x86-64, and references to eight elements are
    // valid for the loads and stores.
    #[allow(clippy::should_implement_trait)]
    impl V8 {
        #[inline(always)]
        pub fn all(v: i16) -> V8 {
            unsafe { V8(_mm_set1_epi16(v)) }
        }
        #[inline(always)]
        pub fn from_bytes(v: &[u8; 8]) -> V8 {
            unsafe { V8(_mm_unpacklo_epi8(_mm_loadl_epi64(v.as_ptr().cast()), _mm_setzero_si128())) }
        }
        #[inline(always)]
        pub fn from_words(v: &[u16; 8]) -> V8 {
            unsafe { V8(_mm_loadu_si128(v.as_ptr().cast())) }
        }
        /// Lanes are 0 to 255.
        #[inline(always)]
        pub fn to_bytes(self, v: &mut [u8; 8]) {
            unsafe { _mm_storel_epi64(v.as_mut_ptr().cast(), _mm_packus_epi16(self.0, self.0)) }
        }
        #[inline(always)]
        pub fn to_words(self, v: &mut [u16; 8]) {
            unsafe { _mm_storeu_si128(v.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        pub fn add(self, b: V8) -> V8 {
            unsafe { V8(_mm_add_epi16(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn sub(self, b: V8) -> V8 {
            unsafe { V8(_mm_sub_epi16(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn shr<const N: i32>(self) -> V8 {
            unsafe { V8(_mm_srai_epi16::<N>(self.0)) }
        }
        #[inline(always)]
        pub fn min(self, b: V8) -> V8 {
            unsafe { V8(_mm_min_epi16(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn max(self, b: V8) -> V8 {
            unsafe { V8(_mm_max_epi16(self.0, b.0)) }
        }
        /// All bits of a lane where this is less, or none.
        #[inline(always)]
        pub fn below(self, b: V8) -> V8 {
            unsafe { V8(_mm_cmplt_epi16(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn and(self, b: V8) -> V8 {
            unsafe { V8(_mm_and_si128(self.0, b.0)) }
        }
        /// This where `mask` is set, else `b`.
        #[inline(always)]
        pub fn or_else(self, mask: V8, b: V8) -> V8 {
            unsafe { V8(_mm_or_si128(_mm_and_si128(mask.0, self.0), _mm_andnot_si128(mask.0, b.0))) }
        }
        /// Is any lane of a mask set?
        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe { _mm_movemask_epi8(self.0) != 0 }
        }
        /// Lane 0 in the first four, lane 4 in the others.
        #[inline(always)]
        pub fn first(self) -> V8 {
            unsafe { V8(_mm_shufflehi_epi16::<0x00>(_mm_shufflelo_epi16::<0x00>(self.0))) }
        }
        /// Lane 3 in the first four, lane 7 in the others.
        #[inline(always)]
        pub fn last(self) -> V8 {
            unsafe { V8(_mm_shufflehi_epi16::<0xff>(_mm_shufflelo_epi16::<0xff>(self.0))) }
        }
        #[inline(always)]
        fn zip(self, b: V8) -> [V8; 2] {
            unsafe { [V8(_mm_unpacklo_epi16(self.0, b.0)), V8(_mm_unpackhi_epi16(self.0, b.0))] }
        }
    }

    /// Rows to columns.
    #[inline(always)]
    pub fn turn(v: [V8; 8]) -> [V8; 8] {
        // three rounds of putting together what is four apart
        let round = |v: [V8; 8]| {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| v[i].zip(v[i + 4]));
            [a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]]
        };
        round(round(round(v)))
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct V8(int16x8_t);

    // SAFETY (all blocks here): NEON is part of arm64, and references to eight elements are
    // valid for the loads and stores.
    #[allow(clippy::should_implement_trait)]
    impl V8 {
        #[inline(always)]
        pub fn all(v: i16) -> V8 {
            unsafe { V8(vdupq_n_s16(v)) }
        }
        #[inline(always)]
        pub fn from_bytes(v: &[u8; 8]) -> V8 {
            unsafe { V8(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(v.as_ptr())))) }
        }
        #[inline(always)]
        pub fn from_words(v: &[u16; 8]) -> V8 {
            unsafe { V8(vreinterpretq_s16_u16(vld1q_u16(v.as_ptr()))) }
        }
        /// Lanes are 0 to 255.
        #[inline(always)]
        pub fn to_bytes(self, v: &mut [u8; 8]) {
            unsafe { vst1_u8(v.as_mut_ptr(), vqmovun_s16(self.0)) }
        }
        #[inline(always)]
        pub fn to_words(self, v: &mut [u16; 8]) {
            unsafe { vst1q_u16(v.as_mut_ptr(), vreinterpretq_u16_s16(self.0)) }
        }
        #[inline(always)]
        pub fn add(self, b: V8) -> V8 {
            unsafe { V8(vaddq_s16(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn sub(self, b: V8) -> V8 {
            unsafe { V8(vsubq_s16(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn shr<const N: i32>(self) -> V8 {
            unsafe { V8(vshrq_n_s16::<N>(self.0)) }
        }
        #[inline(always)]
        pub fn min(self, b: V8) -> V8 {
            unsafe { V8(vminq_s16(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn max(self, b: V8) -> V8 {
            unsafe { V8(vmaxq_s16(self.0, b.0)) }
        }
        /// All bits of a lane where this is less, or none.
        #[inline(always)]
        pub fn below(self, b: V8) -> V8 {
            unsafe { V8(vreinterpretq_s16_u16(vcltq_s16(self.0, b.0))) }
        }
        #[inline(always)]
        pub fn and(self, b: V8) -> V8 {
            unsafe { V8(vandq_s16(self.0, b.0)) }
        }
        /// This where `mask` is set, else `b`.
        #[inline(always)]
        pub fn or_else(self, mask: V8, b: V8) -> V8 {
            unsafe { V8(vbslq_s16(vreinterpretq_u16_s16(mask.0), self.0, b.0)) }
        }
        /// Is any lane of a mask set?
        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe { vmaxvq_u16(vreinterpretq_u16_s16(self.0)) != 0 }
        }
        /// Lane 0 in the first four, lane 4 in the others.
        #[inline(always)]
        pub fn first(self) -> V8 {
            unsafe {
                let v = vreinterpretq_s32_s16(vtrn1q_s16(self.0, self.0));
                V8(vreinterpretq_s16_s32(vtrn1q_s32(v, v)))
            }
        }
        /// Lane 3 in the first four, lane 7 in the others.
        #[inline(always)]
        pub fn last(self) -> V8 {
            unsafe {
                let v = vreinterpretq_s32_s16(vtrn2q_s16(self.0, self.0));
                V8(vreinterpretq_s16_s32(vtrn2q_s32(v, v)))
            }
        }
    }

    /// Rows to columns.
    #[inline(always)]
    pub fn turn(v: [V8; 8]) -> [V8; 8] {
        // SAFETY: as above.
        unsafe {
            // neighbours, then pairs, then halves
            let [a, b, c, d] = [0, 2, 4, 6].map(|i| {
                let (x, y) = (v[i].0, v[i + 1].0);
                [vreinterpretq_s32_s16(vtrn1q_s16(x, y)), vreinterpretq_s32_s16(vtrn2q_s16(x, y))]
            });
            let four = |a: [int32x4_t; 2], b: [int32x4_t; 2]| {
                [vtrn1q_s32(a[0], b[0]), vtrn1q_s32(a[1], b[1]), vtrn2q_s32(a[0], b[0]), vtrn2q_s32(a[1], b[1])]
                    .map(|v| vreinterpretq_s64_s32(v))
            };
            let (p, q) = (four(a, b), four(c, d));
            std::array::from_fn(|i| {
                let (p, q) = (p[i % 4], q[i % 4]);
                V8(vreinterpretq_s16_s64(if i < 4 { vtrn1q_s64(p, q) } else { vtrn2q_s64(p, q) }))
            })
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod imp {
    use std::array::from_fn;

    #[derive(Clone, Copy)]
    pub struct V8([i16; 8]);

    #[allow(clippy::should_implement_trait)]
    impl V8 {
        pub fn all(v: i16) -> V8 {
            V8([v; 8])
        }
        pub fn from_bytes(v: &[u8; 8]) -> V8 {
            V8(v.map(|v| v as i16))
        }
        pub fn from_words(v: &[u16; 8]) -> V8 {
            V8(v.map(|v| v as i16))
        }
        /// Lanes are 0 to 255.
        pub fn to_bytes(self, v: &mut [u8; 8]) {
            *v = self.0.map(|v| v as u8);
        }
        pub fn to_words(self, v: &mut [u16; 8]) {
            *v = self.0.map(|v| v as u16);
        }
        pub fn add(self, b: V8) -> V8 {
            V8(from_fn(|i| self.0[i].wrapping_add(b.0[i])))
        }
        pub fn sub(self, b: V8) -> V8 {
            V8(from_fn(|i| self.0[i].wrapping_sub(b.0[i])))
        }
        pub fn shr<const N: i32>(self) -> V8 {
            V8(self.0.map(|v| v >> N))
        }
        pub fn min(self, b: V8) -> V8 {
            V8(from_fn(|i| self.0[i].min(b.0[i])))
        }
        pub fn max(self, b: V8) -> V8 {
            V8(from_fn(|i| self.0[i].max(b.0[i])))
        }
        /// All bits of a lane where this is less, or none.
        pub fn below(self, b: V8) -> V8 {
            V8(from_fn(|i| -((self.0[i] < b.0[i]) as i16)))
        }
        pub fn and(self, b: V8) -> V8 {
            V8(from_fn(|i| self.0[i] & b.0[i]))
        }
        /// This where `mask` is set, else `b`.
        pub fn or_else(self, mask: V8, b: V8) -> V8 {
            V8(from_fn(|i| if mask.0[i] != 0 { self.0[i] } else { b.0[i] }))
        }
        /// Is any lane of a mask set?
        pub fn any(self) -> bool {
            self.0 != [0; 8]
        }
        /// Lane 0 in the first four, lane 4 in the others.
        pub fn first(self) -> V8 {
            V8(from_fn(|i| self.0[i & 4]))
        }
        /// Lane 3 in the first four, lane 7 in the others.
        pub fn last(self) -> V8 {
            V8(from_fn(|i| self.0[i | 3]))
        }
    }

    /// Rows to columns.
    pub fn turn(v: [V8; 8]) -> [V8; 8] {
        from_fn(|i| V8(from_fn(|k| v[k].0[i])))
    }
}

pub use imp::{turn, V8};

impl V8 {
    #[inline(always)]
    pub fn abs(self) -> V8 {
        self.max(V8::all(0).sub(self))
    }
    #[inline(always)]
    pub fn twice(self) -> V8 {
        self.add(self)
    }
    #[inline(always)]
    pub fn limit(self, low: V8, high: V8) -> V8 {
        self.max(low).min(high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(v: V8) -> [u16; 8] {
        let mut w = [0; 8];
        v.to_words(&mut w);
        w
    }

    #[test]
    fn lanes_keep_their_places() {
        let rows: [[u16; 8]; 8] = std::array::from_fn(|k| std::array::from_fn(|i| (k * 8 + i) as u16));
        let columns = turn(rows.map(|r| V8::from_words(&r))).map(words);
        assert_eq!(columns, std::array::from_fn(|i| std::array::from_fn(|k| (k * 8 + i) as u16)));
        let v = V8::from_bytes(&[10, 11, 12, 13, 14, 15, 16, 255]);
        assert_eq!(words(v.first()), [10, 10, 10, 10, 14, 14, 14, 14]);
        assert_eq!(words(v.last()), [13, 13, 13, 13, 255, 255, 255, 255]);
        let mask = v.below(V8::all(13));
        assert!(mask.any() && !v.below(V8::all(10)).any());
        assert_eq!(words(V8::all(1).or_else(mask, v)), [1, 1, 1, 13, 14, 15, 16, 255]);
        let mut b = [0; 8];
        v.to_bytes(&mut b);
        assert_eq!(b, [10, 11, 12, 13, 14, 15, 16, 255]);
    }
}
