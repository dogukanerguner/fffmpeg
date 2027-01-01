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

/// Columns of 8 samples, 16 rows of them, to rows; and back.
#[inline(always)]
unsafe fn turn_rows(r: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
    // SAFETY: as above.
    unsafe {
        let b = |a, b| (vreinterpretq_u16_u8(vtrn1q_u8(a, b)), vreinterpretq_u16_u8(vtrn2q_u8(a, b)));
        let ((a0, a1), (a2, a3), (a4, a5), (a6, a7)) = (b(r[0], r[1]), b(r[2], r[3]), b(r[4], r[5]), b(r[6], r[7]));
        let h = |a, b| (vreinterpretq_u32_u16(vtrn1q_u16(a, b)), vreinterpretq_u32_u16(vtrn2q_u16(a, b)));
        let ((b0, b2), (b1, b3), (b4, b6), (b5, b7)) = (h(a0, a2), h(a1, a3), h(a4, a6), h(a5, a7));
        let low = |a, b| vreinterpretq_u8_u32(vtrn1q_u32(a, b));
        let high = |a, b| vreinterpretq_u8_u32(vtrn2q_u32(a, b));
        [low(b0, b4), low(b1, b5), low(b2, b6), low(b3, b7), high(b0, b4), high(b1, b5), high(b2, b6), high(b3, b7)]
    }
}

/// The loop filter (8.8.5) over an edge 16 samples long, or 8 without `TWO`.
///
/// # Safety
/// The samples up to 8 (size 2) or 4 on both sides are the caller's alone.
pub unsafe fn edge<const VERTICAL: bool, const TWO: bool>(at: *mut u8, stride: usize, size: u8, limits: [[i16; 3]; 2]) {
    // SAFETY (all of it): by the caller.
    unsafe {
        let load = |p: *const u8| if TWO { vld1q_u8(p) } else { vcombine_u8(vld1_u8(p), vdup_n_u8(0)) };
        let save = |p: *mut u8, v: uint8x16_t| if TWO { vst1q_u8(p, v) } else { vst1_u8(p, vget_low_u8(v)) };
        let row = |i: isize| at.offset(i * stride as isize);
        // eight samples across the edge from `x` on, each of them along it
        let columns = |x: isize| {
            turn_rows(std::array::from_fn(|i| {
                let p = row(i as isize).offset(x);
                let low = vld1_u8(p);
                vcombine_u8(low, if TWO { vld1_u8(p.add(8 * stride)) } else { vdup_n_u8(0) })
            }))
        };
        let save_columns = |x: isize, v: [uint8x16_t; 8]| {
            for (i, v) in turn_rows(v).into_iter().enumerate() {
                let p = row(i as isize).offset(x);
                vst1_u8(p, vget_low_u8(v));
                if TWO {
                    vst1_u8(p.add(8 * stride), vget_high_u8(v));
                }
            }
        };
        let of = |i: usize| vcombine_u8(vdup_n_u8(limits[0][i] as u8), vdup_n_u8(limits[1][i] as u8));
        let none = |v: uint8x16_t| vmaxvq_u32(vreinterpretq_u32_u8(v)) == 0;
        let s: [uint8x16_t; 8] =
            if VERTICAL { columns(-4) } else { std::array::from_fn(|i| load(row(i as isize - 4))) };
        let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
        let far = |a, b, c, d| vmaxq_u8(vabdq_u8(a, b), vabdq_u8(c, d));
        let steps = far(p1, p0, q1, q0);
        let near = vmaxq_u8(vmaxq_u8(far(p3, p2, p2, p1), far(q3, q2, q2, q1)), steps);
        let over = vabdq_u8(p0, q0);
        let over = vqaddq_u8(vqaddq_u8(over, over), vshrq_n_u8::<1>(vabdq_u8(p1, q1)));
        let mut mask = vandq_u8(vcleq_u8(near, of(0)), vcleq_u8(over, of(1)));
        if !TWO {
            mask = vcombine_u8(vget_low_u8(mask), vdup_n_u8(0));
        }
        if none(mask) {
            return;
        }
        // (flat areas: nothing but the longest filter can change equal samples)
        let equal = none(vandq_u8(vorrq_u8(near, over), mask));
        if equal && size < 2 {
            return;
        }
        let one = vdupq_n_u8(1);
        let mut flat = vdupq_n_u8(0);
        if size > 0 {
            let most = vmaxq_u8(vmaxq_u8(far(p2, p0, q2, q0), far(p3, p0, q3, q0)), steps);
            flat = vandq_u8(vcleq_u8(most, one), mask);
        }
        let mut out = s;
        let narrow = vbicq_u8(mask, flat);
        if !none(narrow) {
            let middle = vdupq_n_u8(128);
            let signed = |v| vreinterpretq_s8_u8(veorq_u8(v, middle));
            let back = |v| veorq_u8(vreinterpretq_u8_s8(v), middle);
            let (ps1, ps0, qs0, qs1) = (signed(p1), signed(p0), signed(q0), signed(q1));
            let sharp = vreinterpretq_s8_u8(vcgtq_u8(steps, of(2)));
            let f = vandq_s8(vqsubq_s8(ps1, qs1), sharp);
            let d = vqsubq_s8(qs0, ps0);
            let f = vqaddq_s8(vqaddq_s8(vqaddq_s8(f, d), d), d);
            let f = vandq_s8(f, vreinterpretq_s8_u8(narrow));
            let f1 = vshrq_n_s8::<3>(vqaddq_s8(f, vdupq_n_s8(4)));
            let f2 = vshrq_n_s8::<3>(vqaddq_s8(f, vdupq_n_s8(3)));
            let f3 = vbicq_s8(vrshrq_n_s8::<1>(f1), sharp);
            out[2] = back(vqaddq_s8(ps1, f3));
            out[3] = back(vqaddq_s8(ps0, f2));
            out[4] = back(vqsubq_s8(qs0, f1));
            out[5] = back(vqsubq_s8(qs1, f3));
        }
        if none(flat) {
            if !VERTICAL {
                for i in 2..6 {
                    save(row(i as isize - 4), out[i]);
                }
                return;
            }
            // four samples of every row
            let (a, b) = (vtrn1q_u8(out[2], out[3]), vtrn2q_u8(out[2], out[3]));
            let (c, d) = (vtrn1q_u8(out[4], out[5]), vtrn2q_u8(out[4], out[5]));
            let h = vreinterpretq_u16_u8;
            let w = |v| vreinterpretq_u32_u16(v);
            let r = [
                w(vtrn1q_u16(h(a), h(c))),
                w(vtrn1q_u16(h(b), h(d))),
                w(vtrn2q_u16(h(a), h(c))),
                w(vtrn2q_u16(h(b), h(d))),
            ];
            for (i, r) in r.into_iter().enumerate() {
                let p = row(i as isize).sub(2);
                p.cast::<u32>().write_unaligned(vgetq_lane_u32::<0>(r));
                p.add(4 * stride).cast::<u32>().write_unaligned(vgetq_lane_u32::<1>(r));
                if TWO {
                    p.add(8 * stride).cast::<u32>().write_unaligned(vgetq_lane_u32::<2>(r));
                    p.add(12 * stride).cast::<u32>().write_unaligned(vgetq_lane_u32::<3>(r));
                }
            }
            return;
        }
        let eight = wide::<8, TWO>(&s);
        for i in 1..7 {
            out[i] = vbslq_u8(flat, eight[i], out[i]);
        }
        if size > 1 {
            let (a, b): ([uint8x16_t; 8], [uint8x16_t; 8]) = if VERTICAL {
                (columns(-8), columns(0))
            } else {
                (std::array::from_fn(|i| load(row(i as isize - 8))), std::array::from_fn(|i| load(row(i as isize))))
            };
            let most = vmaxq_u8(
                vmaxq_u8(far(a[0], p0, b[7], q0), far(a[1], p0, b[6], q0)),
                vmaxq_u8(far(a[2], p0, b[5], q0), far(a[3], p0, b[4], q0)),
            );
            let flat2 = vandq_u8(vcleq_u8(most, one), flat);
            if equal && none(vandq_u8(most, flat2)) {
                return;
            }
            if !none(flat2) {
                let s = std::array::from_fn(|i| if i < 8 { a[i] } else { b[i - 8] });
                let mut all: [uint8x16_t; 16] = s;
                all[4..12].copy_from_slice(&out);
                let sixteen = wide::<16, TWO>(&s);
                for i in 1..15 {
                    all[i] = vbslq_u8(flat2, sixteen[i], all[i]);
                }
                if VERTICAL {
                    save_columns(-8, *all.first_chunk().unwrap());
                    save_columns(0, *all.last_chunk().unwrap());
                } else {
                    for i in 1..15 {
                        save(row(i as isize - 8), all[i]);
                    }
                }
                return;
            }
        }
        if VERTICAL {
            save_columns(-4, out);
        } else {
            for i in 1..7 {
                save(row(i as isize - 4), out[i]);
            }
        }
    }
}

/// 8.8.5.3 for `N` samples across an edge, of which the first and the last stay.
#[inline(always)]
unsafe fn wide<const N: usize, const TWO: bool>(s: &[uint8x16_t; N]) -> [uint8x16_t; N] {
    // SAFETY: as above.
    unsafe {
        // the sum for the second sample: itself and the `N / 2 - 1` on both sides of it
        let t = N as isize / 2 - 1;
        let at = |i: isize| s[i.clamp(0, N as isize - 1) as usize];
        let (mut low, mut high) = (vdupq_n_u16(0), vdupq_n_u16(0));
        for j in 1 - t..=1 + t {
            low = vaddw_u8(low, vget_low_u8(at(j)));
            if TWO {
                high = vaddw_high_u8(high, at(j));
            }
        }
        let mut out = *s;
        for i in 1..N as isize - 1 {
            let v = at(i);
            let half = |sum| if N == 8 { vrshrn_n_u16::<3>(sum) } else { vrshrn_n_u16::<4>(sum) };
            let l = half(vaddw_u8(low, vget_low_u8(v)));
            let h = if TWO { half(vaddw_high_u8(high, v)) } else { l };
            out[i as usize] = vcombine_u8(l, h);
            let (new, old) = (at(i + 1 + t), at(i - t));
            low = vsubw_u8(vaddw_u8(low, vget_low_u8(new)), vget_low_u8(old));
            if TWO {
                high = vsubw_high_u8(vaddw_high_u8(high, new), old);
            }
        }
        out
    }
}

/// Which of 16 samples go into the sums for four results: the first four and the last four of the
/// eight, for the results from 0, 4 and 8 on.
#[cfg(target_feature = "dotprod")]
static FOURS: [u8; 48] = [
    0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6, 4, 5, 6, 7, 5, 6, 7, 8, 6, 7, 8, 9, 7, 8, 9, 10, 8, 9, 10, 11, 9,
    10, 11, 12, 10, 11, 12, 13, 11, 12, 13, 14,
];

/// [`Pixel::across`]
///
/// # Safety
/// As there.
#[cfg(target_feature = "dotprod")]
pub unsafe fn across<const AVERAGE: bool>(
    src: *const u8,
    stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i16; 8],
) {
    // SAFETY (all of it): by the caller. 15 samples are read for 8 results, 11 for 4.
    unsafe {
        let middle = vdupq_n_u8(128);
        let f = vmovn_s16(vld1q_s16(f.as_ptr()));
        let f = vcombine_s8(f, f);
        let at = FOURS.as_ptr();
        let order = [vld1q_u8(at), vld1q_u8(at.add(16)), vld1q_u8(at.add(32))];
        let one = vdupq_n_u8(1);
        // (the last sample may not be read, so that the vector begins one earlier)
        let later = [vaddq_u8(order[0], one), vaddq_u8(order[1], one), vaddq_u8(order[2], one)];
        let zero = vdupq_n_s32(0);
        // eight sums of 16 bits; with 128 taken from the samples they fit
        let sums = |s: uint8x16_t, o: &[uint8x16_t; 3]| {
            let s = veorq_u8(s, middle);
            let four = |o| vreinterpretq_s8_u8(vqtbl1q_u8(s, o));
            let (a, b, c) = (four(o[0]), four(o[1]), four(o[2]));
            let low = vdotq_laneq_s32::<1>(vdotq_laneq_s32::<0>(zero, a, f), b, f);
            let high = vdotq_laneq_s32::<1>(vdotq_laneq_s32::<0>(zero, b, f), c, f);
            vuzp1q_s16(vreinterpretq_s16_s32(low), vreinterpretq_s16_s32(high))
        };
        if w >= 16 {
            for j in 0..h {
                let (from, to) = (src.add(j * stride), dst.add(j * dst_stride));
                for i in (0..w).step_by(16) {
                    let low = sums(vld1q_u8(from.add(i)), &order);
                    let high = sums(vld1q_u8(from.add(i + 7)), &later);
                    let r = vqrshrn_high_n_s16::<7>(vqrshrn_n_s16::<7>(low), high);
                    let mut r = veorq_u8(vreinterpretq_u8_s8(r), middle);
                    if AVERAGE {
                        r = vrhaddq_u8(r, vld1q_u8(to.add(i)));
                    }
                    vst1q_u8(to.add(i), r);
                }
            }
            return;
        }
        let half = vget_low_u8(middle);
        if w >= 8 {
            // (the two halves overlap by a sample, which is left out)
            let behind = |o, by| vaddq_u8(o, vandq_u8(vcgtq_u8(o, vdupq_n_u8(7)), by));
            let order = [order[0], behind(order[1], one), behind(order[2], one)];
            for j in 0..h {
                let (from, to) = (src.add(j * stride), dst.add(j * dst_stride));
                let s = vcombine_u8(vld1_u8(from), vld1_u8(from.add(7)));
                let mut r = veor_u8(vreinterpret_u8_s8(vqrshrn_n_s16::<7>(sums(s, &order))), half);
                if AVERAGE {
                    r = vrhadd_u8(r, vld1_u8(to));
                }
                vst1_u8(to, r);
            }
            return;
        }
        let five = vandq_u8(vcgtq_u8(order[1], vdupq_n_u8(7)), vdupq_n_u8(5));
        let order = [order[0], vaddq_u8(order[1], five)];
        for j in 0..h {
            let (from, to) = (src.add(j * stride), dst.add(j * dst_stride));
            let s = veorq_u8(vcombine_u8(vld1_u8(from), vld1_u8(from.add(3))), middle);
            let four = |o| vreinterpretq_s8_u8(vqtbl1q_u8(s, o));
            let (a, b) = (four(order[0]), four(order[1]));
            let sum = vmovn_s32(vdotq_laneq_s32::<1>(vdotq_laneq_s32::<0>(zero, a, f), b, f));
            let mut r = veor_u8(vreinterpret_u8_s8(vqrshrn_n_s16::<7>(vcombine_s16(sum, sum))), half);
            if AVERAGE {
                r = vrhadd_u8(r, vcreate_u8(to.cast::<u32>().read_unaligned() as u64));
            }
            to.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(r)));
        }
    }
}

/// [`Pixel::down`]
///
/// # Safety
/// As there.
pub unsafe fn down<const AVERAGE: bool>(
    src: *const u8,
    stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i16; 8],
) {
    // SAFETY (all of it): by the caller.
    unsafe {
        let middle = vdupq_n_u8(128);
        let f = vmovn_s16(vld1q_s16(f.as_ptr()));
        let taps = [
            vdup_lane_s8::<0>(f),
            vdup_lane_s8::<1>(f),
            vdup_lane_s8::<2>(f),
            vdup_lane_s8::<3>(f),
            vdup_lane_s8::<4>(f),
            vdup_lane_s8::<5>(f),
            vdup_lane_s8::<6>(f),
            vdup_lane_s8::<7>(f),
        ];
        if w >= 16 {
            for i in (0..w).step_by(16) {
                let load = |j: usize| vreinterpretq_s8_u8(veorq_u8(vld1q_u8(src.add(j * stride + i)), middle));
                let put = |j: usize, s: [int8x16_t; 8]| {
                    let mut low = vmull_s8(vget_low_s8(s[0]), taps[0]);
                    let mut high = vmull_s8(vget_high_s8(s[0]), taps[0]);
                    for t in 1..8 {
                        low = vmlal_s8(low, vget_low_s8(s[t]), taps[t]);
                        high = vmlal_s8(high, vget_high_s8(s[t]), taps[t]);
                    }
                    let r = vqrshrn_high_n_s16::<7>(vqrshrn_n_s16::<7>(low), high);
                    let mut r = veorq_u8(vreinterpretq_u8_s8(r), middle);
                    let to = dst.add(j * dst_stride + i);
                    if AVERAGE {
                        r = vrhaddq_u8(r, vld1q_u8(to));
                    }
                    vst1q_u8(to, r);
                };
                rolled(h, load, put);
            }
            return;
        }
        let half = vget_low_u8(middle);
        let sum = |s: [int8x8_t; 8]| {
            let mut sum = vmull_s8(s[0], taps[0]);
            for t in 1..8 {
                sum = vmlal_s8(sum, s[t], taps[t]);
            }
            veor_u8(vreinterpret_u8_s8(vqrshrn_n_s16::<7>(sum)), half)
        };
        if w >= 8 {
            let load = |j: usize| vreinterpret_s8_u8(veor_u8(vld1_u8(src.add(j * stride)), half));
            let put = |j: usize, s: [int8x8_t; 8]| {
                let mut r = sum(s);
                let to = dst.add(j * dst_stride);
                if AVERAGE {
                    r = vrhadd_u8(r, vld1_u8(to));
                }
                vst1_u8(to, r);
            };
            rolled(h, load, put);
            return;
        }
        let four = |p: *const u8| vcreate_u8(p.cast::<u32>().read_unaligned() as u64);
        let load = |j: usize| vreinterpret_s8_u8(veor_u8(four(src.add(j * stride)), half));
        let put = |j: usize, s: [int8x8_t; 8]| {
            let mut r = sum(s);
            let to = dst.add(j * dst_stride);
            if AVERAGE {
                r = vrhadd_u8(r, four(to));
            }
            to.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(r)));
        };
        rolled(h, load, put);
    }
}

/// Calls `put` for each of `h` rows with that and the seven rows after it, each loaded once.
#[inline(always)]
fn rolled<T: Copy>(h: usize, load: impl Fn(usize) -> T, put: impl Fn(usize, [T; 8])) {
    let mut s: [T; 7] = std::array::from_fn(&load);
    let mut j = 0;
    while j + 4 <= h {
        let [a, b, c, d, e, f, g] = s;
        let n: [T; 4] = std::array::from_fn(|i| load(j + 7 + i));
        put(j, [a, b, c, d, e, f, g, n[0]]);
        put(j + 1, [b, c, d, e, f, g, n[0], n[1]]);
        put(j + 2, [c, d, e, f, g, n[0], n[1], n[2]]);
        put(j + 3, [d, e, f, g, n[0], n[1], n[2], n[3]]);
        s = [e, f, g, n[0], n[1], n[2], n[3]];
        j += 4;
    }
    while j < h {
        let [a, b, c, d, e, f, g] = s;
        let n = load(j + 7);
        put(j, [a, b, c, d, e, f, g, n]);
        s = [b, c, d, e, f, g, n];
        j += 1;
    }
}

/// Eight numbers along an edge, for the loop filter of deep samples.
#[derive(Clone, Copy)]
pub struct Across(int16x8_t);

// SAFETY of all blocks here: NEON is always there on this architecture.
impl Across {
    #[inline(always)]
    pub fn all(v: i16) -> Self {
        // SAFETY: as above.
        Across(unsafe { vdupq_n_s16(v) })
    }
    #[inline(always)]
    pub fn from(v: [i16; 8]) -> Self {
        // SAFETY: eight numbers.
        Across(unsafe { vld1q_s16(v.as_ptr()) })
    }
    #[inline(always)]
    pub fn array(self) -> [i16; 8] {
        let mut v = [0; 8];
        // SAFETY: eight numbers.
        unsafe { vst1q_s16(v.as_mut_ptr(), self.0) };
        v
    }
    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vaddq_s16(self.0, o.0) })
    }
    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vsubq_s16(self.0, o.0) })
    }
    #[inline(always)]
    pub fn diff(self, o: Self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vabdq_s16(self.0, o.0) })
    }
    #[inline(always)]
    pub fn max(self, o: Self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vmaxq_s16(self.0, o.0) })
    }
    #[inline(always)]
    pub fn min(self, o: Self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vminq_s16(self.0, o.0) })
    }
    /// All bits where this is not more.
    #[inline(always)]
    pub fn up_to(self, o: Self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vreinterpretq_s16_u16(vcleq_s16(self.0, o.0)) })
    }
    #[inline(always)]
    pub fn and(self, o: Self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vandq_s16(self.0, o.0) })
    }
    #[inline(always)]
    pub fn and_not(self, o: Self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vbicq_s16(self.0, o.0) })
    }
    #[inline(always)]
    pub fn none(self) -> bool {
        // SAFETY: as above.
        unsafe { vmaxvq_u32(vreinterpretq_u32_s16(self.0)) == 0 }
    }
    /// Divided by a power of two, rounded down.
    #[inline(always)]
    pub fn down<const BITS: i32>(self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vshrq_n_s16::<BITS>(self.0) })
    }
    /// The same for numbers without a sign.
    #[inline(always)]
    pub fn down_unsigned<const BITS: i32>(self) -> Self {
        // SAFETY: as above.
        Across(unsafe { vreinterpretq_s16_u16(vshrq_n_u16::<BITS>(vreinterpretq_u16_s16(self.0))) })
    }
    /// Rows to columns.
    #[inline(always)]
    pub fn turned(r: [Self; 8]) -> [Self; 8] {
        let mut v = [Short(r[0].0); 8];
        for i in 1..8 {
            v[i] = Short(r[i].0);
        }
        Short::turn(&mut v);
        let mut out = r;
        for i in 0..8 {
            out[i] = Across(v[i].0);
        }
        out
    }
}

/// The filter between samples for deep ones, from eight samples `step` apart.
///
/// # Safety
/// The samples are there, and those written are the caller's alone. `w` is 4, 8 or a multiple of 16.
pub unsafe fn deep<const AVERAGE: bool>(
    src: *const u16,
    stride: usize,
    step: usize,
    dst: *mut u16,
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i16; 8],
    max: i32,
) {
    // SAFETY (all of it): by the caller.
    unsafe {
        let f = vld1q_s16(f.as_ptr());
        let (f0, f1) = (vget_low_s16(f), vget_high_s16(f));
        let max = vdupq_n_u16(max as u16);
        macro_rules! sum {
            ($mull:ident, $mlal:ident, $s:expr) => {{
                let s = $s;
                let v = $mull::<0>(s(0), f0);
                let v = $mlal::<1>(v, s(1), f0);
                let v = $mlal::<2>(v, s(2), f0);
                let v = $mlal::<3>(v, s(3), f0);
                let v = $mlal::<0>(v, s(4), f1);
                let v = $mlal::<1>(v, s(5), f1);
                let v = $mlal::<2>(v, s(6), f1);
                $mlal::<3>(v, s(7), f1)
            }};
        }
        if w < 8 {
            for j in 0..h {
                let (from, to) = (src.add(j * stride), dst.add(j * dst_stride));
                let v = sum!(vmull_lane_s16, vmlal_lane_s16, |t: usize| vld1_s16(from.add(t * step).cast()));
                let mut r = vmin_u16(vqrshrun_n_s32::<7>(v), vget_low_u16(max));
                if AVERAGE {
                    r = vrhadd_u16(r, vld1_u16(to));
                }
                vst1_u16(to, r);
            }
            return;
        }
        for i in (0..w).step_by(8) {
            for j in 0..h {
                let (from, to) = (src.add(j * stride + i), dst.add(j * dst_stride + i));
                let (s0, s1) = (vld1q_s16(from.cast()), vld1q_s16(from.add(step).cast()));
                let (s2, s3) = (vld1q_s16(from.add(2 * step).cast()), vld1q_s16(from.add(3 * step).cast()));
                let (s4, s5) = (vld1q_s16(from.add(4 * step).cast()), vld1q_s16(from.add(5 * step).cast()));
                let (s6, s7) = (vld1q_s16(from.add(6 * step).cast()), vld1q_s16(from.add(7 * step).cast()));
                let s = [s0, s1, s2, s3, s4, s5, s6, s7];
                let low = sum!(vmull_lane_s16, vmlal_lane_s16, |t: usize| vget_low_s16(s[t]));
                let high = sum!(vmull_high_lane_s16, vmlal_high_lane_s16, |t: usize| s[t]);
                let mut r = vminq_u16(vqrshrun_high_n_s32::<7>(vqrshrun_n_s32::<7>(low), high), max);
                if AVERAGE {
                    r = vrhaddq_u16(r, vld1q_u16(to));
                }
                vst1q_u16(to, r);
            }
        }
    }
}

/// Four numbers of 32 bits whose products have 64, for deep samples.
#[derive(Clone, Copy)]
pub struct Long(int32x4_t);

// SAFETY of all blocks here that do not say more: NEON is always there on this architecture.
impl Lane for Long {
    type W = (int64x2_t, int64x2_t);
    const N: usize = 4;
    #[inline(always)]
    fn zero() -> Self {
        // SAFETY: as above.
        Long(unsafe { vdupq_n_s32(0) })
    }
    #[inline(always)]
    fn load(from: &[i32]) -> Self {
        assert!(from.len() >= 4);
        // SAFETY: four numbers, as just checked.
        Long(unsafe { vld1q_s32(from.as_ptr()) })
    }
    #[inline(always)]
    fn store(self, to: &mut [i32]) {
        assert!(to.len() >= 4);
        // SAFETY: four numbers, as just checked.
        unsafe { vst1q_s32(to.as_mut_ptr(), self.0) }
    }
    #[inline(always)]
    fn load_short(from: &[i16]) -> Self {
        assert!(from.len() >= 4);
        // SAFETY: four numbers, as just checked.
        Long(unsafe { vmovl_s16(vld1_s16(from.as_ptr())) })
    }
    #[inline(always)]
    fn shift(self, left: i32) -> Self {
        // SAFETY: as above.
        Long(unsafe { vrshlq_s32(self.0, vdupq_n_s32(left)) })
    }
    #[inline(always)]
    fn turn(v: &mut [Self]) {
        let [a, b, c, d]: &mut [Self; 4] = v.try_into().unwrap();
        // SAFETY: as above.
        unsafe {
            let (e, f) = (vtrn1q_s32(a.0, b.0), vtrn2q_s32(a.0, b.0));
            let (g, h) = (vtrn1q_s32(c.0, d.0), vtrn2q_s32(c.0, d.0));
            let l = vreinterpretq_s64_s32;
            a.0 = vreinterpretq_s32_s64(vtrn1q_s64(l(e), l(g)));
            b.0 = vreinterpretq_s32_s64(vtrn1q_s64(l(f), l(h)));
            c.0 = vreinterpretq_s32_s64(vtrn2q_s64(l(e), l(g)));
            d.0 = vreinterpretq_s32_s64(vtrn2q_s64(l(f), l(h)));
        }
    }
    #[inline(always)]
    unsafe fn add_to<P: Pixel>(self, to: *mut P, shift: u32, max: i32) {
        let v = self.shift(-(shift as i32));
        // SAFETY: by the caller; deep samples have 16 bits.
        unsafe {
            if P::DEEP {
                let to = to.cast::<u16>();
                let there = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(to)));
                let sum = vqmovun_s32(vaddq_s32(there, v.0));
                vst1_u16(to, vmin_u16(sum, vdup_n_u16(max as u16)));
            } else {
                let mut lane = [0i32; 4];
                v.store(&mut lane);
                for (i, r) in lane.into_iter().enumerate() {
                    *to.add(i) = P::clip((*to.add(i)).int().wrapping_add(r), max);
                }
            }
        }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        // SAFETY: as above.
        Long(unsafe { vaddq_s32(self.0, o.0) })
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        // SAFETY: as above.
        Long(unsafe { vsubq_s32(self.0, o.0) })
    }
    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: as above.
        Long(unsafe { vnegq_s32(self.0) })
    }
    #[inline(always)]
    fn mul(self, c: i32) -> Self::W {
        // SAFETY: as above.
        unsafe { (vmull_n_s32(vget_low_s32(self.0), c), vmull_high_n_s32(self.0, c)) }
    }
    #[inline(always)]
    fn dot(a: Self, c: i32, b: Self, s: i32) -> Self::W {
        let (l, h) = a.mul(c);
        // SAFETY: as above.
        unsafe { (vmlal_n_s32(l, vget_low_s32(b.0), s), vmlal_high_n_s32(h, b.0, s)) }
    }
    #[inline(always)]
    fn wadd(a: Self::W, b: Self::W) -> Self::W {
        // SAFETY: as above.
        unsafe { (vaddq_s64(a.0, b.0), vaddq_s64(a.1, b.1)) }
    }
    #[inline(always)]
    fn wsub(a: Self::W, b: Self::W) -> Self::W {
        // SAFETY: as above.
        unsafe { (vsubq_s64(a.0, b.0), vsubq_s64(a.1, b.1)) }
    }
    #[inline(always)]
    fn wneg(a: Self::W) -> Self::W {
        // SAFETY: as above.
        unsafe { (vnegq_s64(a.0), vnegq_s64(a.1)) }
    }
    #[inline(always)]
    fn round(a: Self::W) -> Self {
        // SAFETY: as above.
        Long(unsafe { vrshrn_high_n_s64::<14>(vrshrn_n_s64::<14>(a.0), a.1) })
    }
}

/// Eight of [`Long`].
#[derive(Clone, Copy)]
pub struct Longs(Long, Long);

impl Lane for Longs {
    type W = (<Long as Lane>::W, <Long as Lane>::W);
    const N: usize = 8;
    #[inline(always)]
    fn zero() -> Self {
        Longs(Long::zero(), Long::zero())
    }
    #[inline(always)]
    fn load(from: &[i32]) -> Self {
        Longs(Long::load(from), Long::load(&from[4..]))
    }
    #[inline(always)]
    fn store(self, to: &mut [i32]) {
        self.0.store(to);
        self.1.store(&mut to[4..]);
    }
    #[inline(always)]
    fn load_short(from: &[i16]) -> Self {
        Longs(Long::load_short(from), Long::load_short(&from[4..]))
    }
    #[inline(always)]
    fn shift(self, left: i32) -> Self {
        Longs(self.0.shift(left), self.1.shift(left))
    }
    #[inline(always)]
    fn turn(v: &mut [Self]) {
        let r: &mut [Self; 8] = v.try_into().unwrap();
        // the four quarters, of which two change places
        let mut a = [r[0].0, r[1].0, r[2].0, r[3].0];
        let mut b = [r[0].1, r[1].1, r[2].1, r[3].1];
        let mut c = [r[4].0, r[5].0, r[6].0, r[7].0];
        let mut d = [r[4].1, r[5].1, r[6].1, r[7].1];
        Long::turn(&mut a);
        Long::turn(&mut b);
        Long::turn(&mut c);
        Long::turn(&mut d);
        for i in 0..4 {
            r[i] = Longs(a[i], c[i]);
            r[i + 4] = Longs(b[i], d[i]);
        }
    }
    #[inline(always)]
    unsafe fn add_to<P: Pixel>(self, to: *mut P, shift: u32, max: i32) {
        // SAFETY: by the caller.
        unsafe {
            self.0.add_to(to, shift, max);
            self.1.add_to(to.add(4), shift, max);
        }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Longs(self.0.add(o.0), self.1.add(o.1))
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Longs(self.0.sub(o.0), self.1.sub(o.1))
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Longs(self.0.neg(), self.1.neg())
    }
    #[inline(always)]
    fn mul(self, c: i32) -> Self::W {
        (self.0.mul(c), self.1.mul(c))
    }
    #[inline(always)]
    fn dot(a: Self, c: i32, b: Self, s: i32) -> Self::W {
        (Long::dot(a.0, c, b.0, s), Long::dot(a.1, c, b.1, s))
    }
    #[inline(always)]
    fn wadd(a: Self::W, b: Self::W) -> Self::W {
        (Long::wadd(a.0, b.0), Long::wadd(a.1, b.1))
    }
    #[inline(always)]
    fn wsub(a: Self::W, b: Self::W) -> Self::W {
        (Long::wsub(a.0, b.0), Long::wsub(a.1, b.1))
    }
    #[inline(always)]
    fn wneg(a: Self::W) -> Self::W {
        (Long::wneg(a.0), Long::wneg(a.1))
    }
    #[inline(always)]
    fn round(a: Self::W) -> Self {
        Longs(Long::round(a.0), Long::round(a.1))
    }
}
