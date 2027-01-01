//! The differences of [`crate::kernels`] for samples of 8 bits with NEON. Same results.
//!
//! All `unsafe` functions: the pointers lead to `w` by `h` samples, rows being a stride apart,
//! that nobody else writes.
use std::arch::aarch64::*;

#[inline]
pub unsafe fn sad(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: by the caller; the last vectors end with the row.
    unsafe {
        match w {
            64 => {
                let mut sum = 0;
                // (a lane takes 2 * 510 of a row: 64 rows are the most it can hold)
                let mut s = [vdupq_n_u16(0); 2];
                for y in 0..h {
                    let p = vld1q_u8_x4(a.add(y * sa));
                    let q = vld1q_u8_x4(b.add(y * sb));
                    s[0] = vpadalq_u8(s[0], vabdq_u8(p.0, q.0));
                    s[0] = vpadalq_u8(s[0], vabdq_u8(p.1, q.1));
                    s[1] = vpadalq_u8(s[1], vabdq_u8(p.2, q.2));
                    s[1] = vpadalq_u8(s[1], vabdq_u8(p.3, q.3));
                }
                for s in s {
                    sum += vaddlvq_u16(s);
                }
                sum
            }
            16.. => {
                let mut sum = 0;
                for x in (0..w).step_by(16) {
                    let mut s = vdupq_n_u16(0);
                    for y in 0..h {
                        s = vpadalq_u8(s, vabdq_u8(vld1q_u8(a.add(y * sa + x)), vld1q_u8(b.add(y * sb + x))));
                    }
                    sum += vaddlvq_u16(s);
                }
                sum
            }
            8.. => {
                let mut s = vdupq_n_u16(0);
                for y in 0..h {
                    s = vabal_u8(s, vld1_u8(a.add(y * sa)), vld1_u8(b.add(y * sb)));
                }
                vaddlvq_u16(s)
            }
            _ => {
                let four = |p: *const u8| vreinterpret_u8_u32(vdup_n_u32(p.cast::<u32>().read_unaligned()));
                let mut s = vdupq_n_u16(0);
                for y in 0..h {
                    s = vabal_u8(s, four(a.add(y * sa)), four(b.add(y * sb)));
                }
                vaddlvq_u16(s) / 2
            }
        }
    }
}

/// `w` is 8 or more.
#[inline]
pub unsafe fn sse(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u64 {
    // SAFETY: by the caller.
    unsafe {
        // (64 rows of 64 differences of 255 are within 32 bits)
        let mut s = vdupq_n_u32(0);
        for y in 0..h {
            let (p, q) = (a.add(y * sa), b.add(y * sb));
            if w >= 16 {
                for x in (0..w).step_by(16) {
                    let d = vabdq_u8(vld1q_u8(p.add(x)), vld1q_u8(q.add(x)));
                    s = vpadalq_u16(s, vmull_u8(vget_low_u8(d), vget_low_u8(d)));
                    s = vpadalq_u16(s, vmull_high_u8(d, d));
                }
            } else {
                let d = vabd_u8(vld1_u8(p), vld1_u8(q));
                s = vpadalq_u16(s, vmull_u8(d, d));
            }
        }
        vaddlvq_u32(s)
    }
}

/// `a - b`, tightly packed; `w` is 8 or more.
#[inline]
pub unsafe fn residual(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize, out: &mut [i16]) {
    assert!(out.len() >= w * h);
    let out = out.as_mut_ptr();
    // SAFETY: by the caller, and as just checked.
    unsafe {
        for y in 0..h {
            let (p, q, o) = (a.add(y * sa), b.add(y * sb), out.add(y * w));
            if w >= 16 {
                for x in (0..w).step_by(16) {
                    let (p, q) = (vld1q_u8(p.add(x)), vld1q_u8(q.add(x)));
                    vst1q_s16(o.add(x), vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(p), vget_low_u8(q))));
                    vst1q_s16(o.add(x + 8), vreinterpretq_s16_u16(vsubl_high_u8(p, q)));
                }
            } else {
                vst1q_s16(o, vreinterpretq_s16_u16(vsubl_u8(vld1_u8(p), vld1_u8(q))));
            }
        }
    }
}

type V = int16x8_t;

/// The four steps between a Hadamard transform's first two stages; the third is left to do.
#[inline(always)]
unsafe fn two_stages(r: [V; 8]) -> [V; 8] {
    // SAFETY: NEON is always there.
    unsafe {
        let s = |i: usize| (vaddq_s16(r[i], r[i + 4]), vsubq_s16(r[i], r[i + 4]));
        let ((a, e), (b, f), (c, g), (d, h)) = (s(0), s(1), s(2), s(3));
        [
            vaddq_s16(a, c),
            vaddq_s16(b, d),
            vsubq_s16(a, c),
            vsubq_s16(b, d),
            vaddq_s16(e, g),
            vaddq_s16(f, h),
            vsubq_s16(e, g),
            vsubq_s16(f, h),
        ]
    }
}

#[inline(always)]
unsafe fn turned(r: [V; 8]) -> [V; 8] {
    // SAFETY: NEON is always there.
    unsafe {
        let two = |a: V, b: V| {
            let (a, b) = (vreinterpretq_s32_s16(vtrn1q_s16(a, b)), vreinterpretq_s32_s16(vtrn2q_s16(a, b)));
            (a, b)
        };
        let ((a0, a1), (a2, a3), (a4, a5), (a6, a7)) =
            (two(r[0], r[1]), two(r[2], r[3]), two(r[4], r[5]), two(r[6], r[7]));
        let four = |a: int32x4_t, b: int32x4_t| {
            (vreinterpretq_s64_s32(vtrn1q_s32(a, b)), vreinterpretq_s64_s32(vtrn2q_s32(a, b)))
        };
        let ((b0, b2), (b1, b3)) = (four(a0, a2), four(a1, a3));
        let ((b4, b6), (b5, b7)) = (four(a4, a6), four(a5, a7));
        let low = |a, b| vreinterpretq_s16_s64(vtrn1q_s64(a, b));
        let high = |a, b| vreinterpretq_s16_s64(vtrn2q_s64(a, b));
        [low(b0, b4), low(b1, b5), low(b2, b6), low(b3, b7), high(b0, b4), high(b1, b5), high(b2, b6), high(b3, b7)]
    }
}

#[inline(always)]
unsafe fn satd8(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
    // SAFETY: by the caller.
    unsafe {
        let mut r = [vdupq_n_s16(0); 8];
        for (y, r) in r.iter_mut().enumerate() {
            *r = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(a.add(y * sa)), vld1_u8(b.add(y * sb))));
        }
        let r = two_stages(r);
        let s = |i: usize| (vaddq_s16(r[i], r[i + 1]), vsubq_s16(r[i], r[i + 1]));
        let ((a, b), (c, d), (e, f), (g, h)) = (s(0), s(2), s(4), s(6));
        let r = two_stages(turned([a, b, c, d, e, f, g, h]));
        // |a + b| + |a - b| is twice the larger of |a| and |b|
        let mut sum = vdupq_n_u32(0);
        for i in 0..4 {
            let m = vmaxq_s16(vabsq_s16(r[2 * i]), vabsq_s16(r[2 * i + 1]));
            sum = vpadalq_u16(sum, vreinterpretq_u16_s16(m));
        }
        (2 * vaddvq_u32(sum) + 2) >> 2
    }
}

/// `w` and `h` are 8 or more.
#[inline]
pub unsafe fn satd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            // SAFETY: by the caller.
            sum += unsafe { satd8(a.add(y * sa + x), sa, b.add(y * sb + x), sb) };
        }
    }
    sum
}

/// Between samples with four taps, into rows 64 apart. There are a row and a column more before and
/// two behind where the taps are not a copy. `w` is 8 or more.
#[inline]
pub unsafe fn between(a: *const u8, sa: usize, to: *mut u8, w: usize, h: usize, fx: &[i16; 4], fy: &[i16; 4]) {
    /// One pass: four samples `step` apart make one.
    #[inline(always)]
    unsafe fn pass(a: *const u8, sa: usize, step: usize, to: *mut u8, w: usize, h: usize, f: &[i16; 4]) {
        // SAFETY: by the caller.
        unsafe {
            // (with 128 taken from the samples no sum leaves 16 bits)
            let middle = vdupq_n_u8(128);
            let f = vmovn_s16(vcombine_s16(vld1_s16(f.as_ptr()), vdup_n_s16(0)));
            let (f0, f1, f2, f3) =
                (vdup_lane_s8::<0>(f), vdup_lane_s8::<1>(f), vdup_lane_s8::<2>(f), vdup_lane_s8::<3>(f));
            for y in 0..h {
                let (a, to) = (a.add(y * sa), to.add(y * 64));
                if w >= 16 {
                    for x in (0..w).step_by(16) {
                        let s = |t: usize| vreinterpretq_s8_u8(veorq_u8(vld1q_u8(a.add(x + t * step)), middle));
                        let (s0, s1, s2, s3) = (s(0), s(1), s(2), s(3));
                        let sum =
                            |s0, s1, s2, s3| vmlal_s8(vmlal_s8(vmlal_s8(vmull_s8(s0, f0), s1, f1), s2, f2), s3, f3);
                        let low = sum(vget_low_s8(s0), vget_low_s8(s1), vget_low_s8(s2), vget_low_s8(s3));
                        let high = sum(vget_high_s8(s0), vget_high_s8(s1), vget_high_s8(s2), vget_high_s8(s3));
                        let r = vcombine_s8(vqrshrn_n_s16::<7>(low), vqrshrn_n_s16::<7>(high));
                        vst1q_u8(to.add(x), veorq_u8(vreinterpretq_u8_s8(r), middle));
                    }
                } else {
                    let s = |t: usize| vreinterpret_s8_u8(veor_u8(vld1_u8(a.add(t * step)), vget_low_u8(middle)));
                    let sum = vmlal_s8(vmlal_s8(vmlal_s8(vmull_s8(s(0), f0), s(1), f1), s(2), f2), s(3), f3);
                    vst1_u8(to, veor_u8(vreinterpret_u8_s8(vqrshrn_n_s16::<7>(sum)), vget_low_u8(middle)));
                }
            }
        }
    }
    // SAFETY: by the caller.
    unsafe {
        match (fx[1] == 128, fy[1] == 128) {
            (true, true) => (0..h).for_each(|y| std::ptr::copy_nonoverlapping(a.add(y * sa), to.add(y * 64), w)),
            (false, true) => pass(a.sub(1), sa, 1, to, w, h, fx),
            (true, false) => pass(a.sub(sa), sa, sa, to, w, h, fy),
            _ => {
                let mut mid = std::mem::MaybeUninit::<[u8; 64 * 67]>::uninit();
                let mid: *mut u8 = mid.as_mut_ptr().cast();
                pass(a.sub(sa + 1), sa, 1, mid, w, h + 3, fx);
                pass(mid, 64, 64, to, w, h, fy);
            }
        }
    }
}
