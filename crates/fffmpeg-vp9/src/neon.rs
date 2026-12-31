//! Eight 16-bit numbers side by side for the transforms, and the filters between samples, with NEON.
use crate::pixel::Pixel;
use crate::txfm::Lane;
use std::arch::aarch64::*;

/// For samples of 8 bits: what a valid stream has fits in 16 bits everywhere (8.7.2).
#[derive(Clone, Copy)]
pub struct Short(int16x8_t);

type W = (int32x4_t, int32x4_t);

// SAFETY of all blocks here that do not say more: NEON is always there on this architecture.
impl Lane for Short {
    type W = W;
    const N: usize = 8;
    #[inline(always)]
    fn zero() -> Self {
        // SAFETY: as above.
        Short(unsafe { vdupq_n_s16(0) })
    }
    #[inline(always)]
    fn load(from: &[i32]) -> Self {
        assert!(from.len() >= 8);
        // SAFETY: eight numbers, as just checked.
        Short(unsafe { vcombine_s16(vmovn_s32(vld1q_s32(from.as_ptr())), vmovn_s32(vld1q_s32(from.as_ptr().add(4)))) })
    }
    #[inline(always)]
    fn store(self, to: &mut [i32]) {
        assert!(to.len() >= 8);
        // SAFETY: eight numbers, as just checked.
        unsafe {
            vst1q_s32(to.as_mut_ptr(), vmovl_s16(vget_low_s16(self.0)));
            vst1q_s32(to.as_mut_ptr().add(4), vmovl_high_s16(self.0));
        }
    }
    #[inline(always)]
    fn load_short(from: &[i16]) -> Self {
        assert!(from.len() >= 8);
        // SAFETY: eight numbers, as just checked.
        Short(unsafe { vld1q_s16(from.as_ptr()) })
    }
    #[inline(always)]
    fn shift(self, left: i32) -> Self {
        // SAFETY: as above.
        Short(unsafe { vrshlq_s16(self.0, vdupq_n_s16(left as i16)) })
    }
    #[inline(always)]
    fn turn(v: &mut [Self]) {
        let r: &mut [Self; 8] = v.try_into().unwrap();
        // SAFETY: as above.
        unsafe {
            let two = |a: Short, b: Short| {
                (vreinterpretq_s32_s16(vtrn1q_s16(a.0, b.0)), vreinterpretq_s32_s16(vtrn2q_s16(a.0, b.0)))
            };
            let ((a0, a1), (a2, a3), (a4, a5), (a6, a7)) =
                (two(r[0], r[1]), two(r[2], r[3]), two(r[4], r[5]), two(r[6], r[7]));
            let four = |a: int32x4_t, b: int32x4_t| {
                (vreinterpretq_s64_s32(vtrn1q_s32(a, b)), vreinterpretq_s64_s32(vtrn2q_s32(a, b)))
            };
            let ((b0, b2), (b1, b3)) = (four(a0, a2), four(a1, a3));
            let ((b4, b6), (b5, b7)) = (four(a4, a6), four(a5, a7));
            let low = |a, b| Short(vreinterpretq_s16_s64(vtrn1q_s64(a, b)));
            let high = |a, b| Short(vreinterpretq_s16_s64(vtrn2q_s64(a, b)));
            *r = [
                low(b0, b4),
                low(b1, b5),
                low(b2, b6),
                low(b3, b7),
                high(b0, b4),
                high(b1, b5),
                high(b2, b6),
                high(b3, b7),
            ];
        }
    }
    #[inline(always)]
    unsafe fn add_to<P: Pixel>(self, to: *mut P, shift: u32, max: i32) {
        // SAFETY: by the caller; samples that are not deep are bytes.
        unsafe {
            let v = self.shift(-(shift as i32));
            if P::DEEP {
                let mut lane = [0i16; 8];
                vst1q_s16(lane.as_mut_ptr(), v.0);
                for (i, r) in lane.into_iter().enumerate() {
                    *to.add(i) = P::clip((*to.add(i)).int() + r as i32, max);
                }
            } else {
                let to = to.cast::<u8>();
                let there = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(to)));
                vst1_u8(to, vqmovun_s16(vaddq_s16(there, v.0)));
            }
        }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        // SAFETY: as above.
        Short(unsafe { vaddq_s16(self.0, o.0) })
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        // SAFETY: as above.
        Short(unsafe { vsubq_s16(self.0, o.0) })
    }
    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: as above.
        Short(unsafe { vnegq_s16(self.0) })
    }
    #[inline(always)]
    fn mul(self, c: i32) -> W {
        // SAFETY: as above.
        unsafe { (vmull_n_s16(vget_low_s16(self.0), c as i16), vmull_high_n_s16(self.0, c as i16)) }
    }
    #[inline(always)]
    fn dot(a: Self, c: i32, b: Self, s: i32) -> W {
        let (l, h) = a.mul(c);
        // SAFETY: as above.
        unsafe { (vmlal_n_s16(l, vget_low_s16(b.0), s as i16), vmlal_high_n_s16(h, b.0, s as i16)) }
    }
    #[inline(always)]
    fn wadd(a: W, b: W) -> W {
        // SAFETY: as above.
        unsafe { (vaddq_s32(a.0, b.0), vaddq_s32(a.1, b.1)) }
    }
    #[inline(always)]
    fn wsub(a: W, b: W) -> W {
        // SAFETY: as above.
        unsafe { (vsubq_s32(a.0, b.0), vsubq_s32(a.1, b.1)) }
    }
    #[inline(always)]
    fn wneg(a: W) -> W {
        // SAFETY: as above.
        unsafe { (vnegq_s32(a.0), vnegq_s32(a.1)) }
    }
    #[inline(always)]
    fn round(a: W) -> Self {
        // SAFETY: as above.
        Short(unsafe { vrshrn_high_n_s32::<14>(vrshrn_n_s32::<14>(a.0), a.1) })
    }
}

/// Four of [`Short`].
#[derive(Clone, Copy)]
pub struct Four(int16x4_t);

// SAFETY of all blocks here that do not say more: as above.
impl Lane for Four {
    type W = int32x4_t;
    const N: usize = 4;
    #[inline(always)]
    fn zero() -> Self {
        // SAFETY: as above.
        Four(unsafe { vdup_n_s16(0) })
    }
    #[inline(always)]
    fn load(from: &[i32]) -> Self {
        assert!(from.len() >= 4);
        // SAFETY: four numbers, as just checked.
        Four(unsafe { vmovn_s32(vld1q_s32(from.as_ptr())) })
    }
    #[inline(always)]
    fn store(self, to: &mut [i32]) {
        assert!(to.len() >= 4);
        // SAFETY: four numbers, as just checked.
        unsafe { vst1q_s32(to.as_mut_ptr(), vmovl_s16(self.0)) }
    }
    #[inline(always)]
    fn load_short(from: &[i16]) -> Self {
        assert!(from.len() >= 4);
        // SAFETY: four numbers, as just checked.
        Four(unsafe { vld1_s16(from.as_ptr()) })
    }
    #[inline(always)]
    fn shift(self, left: i32) -> Self {
        // SAFETY: as above.
        Four(unsafe { vrshl_s16(self.0, vdup_n_s16(left as i16)) })
    }
    #[inline(always)]
    fn turn(v: &mut [Self]) {
        let r: &mut [Self; 4] = v.try_into().unwrap();
        // SAFETY: as above.
        unsafe {
            let two = |a: Four, b: Four| {
                (vreinterpret_s32_s16(vtrn1_s16(a.0, b.0)), vreinterpret_s32_s16(vtrn2_s16(a.0, b.0)))
            };
            let ((a, b), (c, d)) = (two(r[0], r[1]), two(r[2], r[3]));
            let four = |v| Four(vreinterpret_s16_s32(v));
            *r = [four(vtrn1_s32(a, c)), four(vtrn1_s32(b, d)), four(vtrn2_s32(a, c)), four(vtrn2_s32(b, d))];
        }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        // SAFETY: as above.
        Four(unsafe { vadd_s16(self.0, o.0) })
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        // SAFETY: as above.
        Four(unsafe { vsub_s16(self.0, o.0) })
    }
    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: as above.
        Four(unsafe { vneg_s16(self.0) })
    }
    #[inline(always)]
    fn mul(self, c: i32) -> int32x4_t {
        // SAFETY: as above.
        unsafe { vmull_n_s16(self.0, c as i16) }
    }
    #[inline(always)]
    fn dot(a: Self, c: i32, b: Self, s: i32) -> int32x4_t {
        // SAFETY: as above.
        unsafe { vmlal_n_s16(a.mul(c), b.0, s as i16) }
    }
    #[inline(always)]
    fn wadd(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        // SAFETY: as above.
        unsafe { vaddq_s32(a, b) }
    }
    #[inline(always)]
    fn wsub(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        // SAFETY: as above.
        unsafe { vsubq_s32(a, b) }
    }
    #[inline(always)]
    fn wneg(a: int32x4_t) -> int32x4_t {
        // SAFETY: as above.
        unsafe { vnegq_s32(a) }
    }
    #[inline(always)]
    fn round(a: int32x4_t) -> Self {
        // SAFETY: as above.
        Four(unsafe { vrshrn_n_s32::<14>(a) })
    }
}

/// [`Pixel::taps`] for 16 or 8 bytes. The filters that are not a copy have taps of 8 bits.
///
/// # Safety
/// As there.
#[inline(always)]
pub unsafe fn taps<const N: usize, const AVERAGE: bool>(src: *const u8, step: usize, dst: *mut u8, f: &[i16; 8]) {
    // SAFETY: by the caller.
    unsafe {
        // with 128 taken from the samples no sum leaves 16 bits, and as the taps add up to 128 the
        // result only lacks 128 as well
        let middle = vdupq_n_u8(128);
        let f = vmovn_s16(vld1q_s16(f.as_ptr()));
        let tap = |t: usize| match t {
            0 => vdup_lane_s8::<0>(f),
            1 => vdup_lane_s8::<1>(f),
            2 => vdup_lane_s8::<2>(f),
            3 => vdup_lane_s8::<3>(f),
            4 => vdup_lane_s8::<4>(f),
            5 => vdup_lane_s8::<5>(f),
            6 => vdup_lane_s8::<6>(f),
            _ => vdup_lane_s8::<7>(f),
        };
        if N == 16 {
            let s = |t: usize| vreinterpretq_s8_u8(veorq_u8(vld1q_u8(src.add(t * step)), middle));
            let v = s(0);
            let mut low = vmull_s8(vget_low_s8(v), tap(0));
            let mut high = vmull_s8(vget_high_s8(v), tap(0));
            for t in 1..8 {
                let v = s(t);
                low = vmlal_s8(low, vget_low_s8(v), tap(t));
                high = vmlal_s8(high, vget_high_s8(v), tap(t));
            }
            let r = vcombine_s8(vqrshrn_n_s16::<7>(low), vqrshrn_n_s16::<7>(high));
            let mut r = veorq_u8(vreinterpretq_u8_s8(r), middle);
            if AVERAGE {
                r = vrhaddq_u8(r, vld1q_u8(dst));
            }
            vst1q_u8(dst, r);
        } else {
            let s = |t: usize| vreinterpret_s8_u8(veor_u8(vld1_u8(src.add(t * step)), vget_low_u8(middle)));
            let mut sum = vmull_s8(s(0), tap(0));
            for t in 1..8 {
                sum = vmlal_s8(sum, s(t), tap(t));
            }
            let mut r = veor_u8(vreinterpret_u8_s8(vqrshrn_n_s16::<7>(sum)), vget_low_u8(middle));
            if AVERAGE {
                r = vrhadd_u8(r, vld1_u8(dst));
            }
            vst1_u8(dst, r);
        }
    }
}
