//! Sample adaptive offset for NEON.
use std::arch::aarch64::*;

/// What the kernels need of samples: sixteen at a time.
///
/// # Safety
/// Pointers are valid for sixteen samples.
pub trait Sixteen: Copy {
    /// -1, 0 or 1 for every sample: below, the same as, or above that at `b`; a sum for two.
    unsafe fn compare(v: *const Self, a: *const Self, b: *const Self) -> int8x16_t;
    /// The band (of 32) of every sample.
    unsafe fn bands(v: *const Self, depth: u32) -> uint8x16_t;
    /// Store samples moved by `by`, limited to the depth.
    unsafe fn moved(v: *const Self, by: int8x16_t, depth: u32, d: *mut Self);
}

impl Sixteen for u8 {
    #[inline(always)]
    unsafe fn compare(v: *const u8, a: *const u8, b: *const u8) -> int8x16_t {
        unsafe {
            let (v, a, b) = (vld1q_u8(v), vld1q_u8(a), vld1q_u8(b));
            let one = |x| vreinterpretq_s8_u8(vsubq_u8(vcltq_u8(v, x), vcgtq_u8(v, x)));
            vaddq_s8(one(a), one(b))
        }
    }
    #[inline(always)]
    unsafe fn bands(v: *const u8, _depth: u32) -> uint8x16_t {
        unsafe { vshrq_n_u8::<3>(vld1q_u8(v)) }
    }
    #[inline(always)]
    unsafe fn moved(v: *const u8, by: int8x16_t, _depth: u32, d: *mut u8) {
        unsafe { vst1q_u8(d, vsqaddq_u8(vld1q_u8(v), by)) }
    }
}

impl Sixteen for u16 {
    #[inline(always)]
    unsafe fn compare(v: *const u16, a: *const u16, b: *const u16) -> int8x16_t {
        unsafe {
            let eight = |i: usize| {
                let (v, a, b) = (vld1q_u16(v.add(i)), vld1q_u16(a.add(i)), vld1q_u16(b.add(i)));
                let one = |x| vreinterpretq_s16_u16(vsubq_u16(vcltq_u16(v, x), vcgtq_u16(v, x)));
                vaddq_s16(one(a), one(b))
            };
            vuzp1q_s8(vreinterpretq_s8_s16(eight(0)), vreinterpretq_s8_s16(eight(8)))
        }
    }
    #[inline(always)]
    unsafe fn bands(v: *const u16, depth: u32) -> uint8x16_t {
        unsafe {
            let down = vdupq_n_s16(5 - depth as i16);
            let eight = |i: usize| vreinterpretq_u8_u16(vshlq_u16(vld1q_u16(v.add(i)), down));
            vuzp1q_u8(eight(0), eight(8))
        }
    }
    #[inline(always)]
    unsafe fn moved(v: *const u16, by: int8x16_t, depth: u32, d: *mut u16) {
        unsafe {
            let max = vdupq_n_s16(((1 << depth) - 1) as i16);
            for (i, by) in [vmovl_s8(vget_low_s8(by)), vmovl_high_s8(by)].into_iter().enumerate() {
                let x = vaddq_s16(vreinterpretq_s16_u16(vld1q_u16(v.add(8 * i))), by);
                let x = vminq_s16(vmaxq_s16(x, vdupq_n_s16(0)), max);
                vst1q_u16(d.add(8 * i), vreinterpretq_u16_s16(x));
            }
        }
    }
}

/// Where groups of sixteen of `n` samples begin; the last may take some again.
#[inline(always)]
fn starts(n: usize) -> impl Iterator<Item = usize> {
    (0..n).step_by(16).map(move |i| i.min(n - 16))
}

/// Edge offset; false (and nothing done) for less than sixteen samples.
#[inline(always)]
pub fn edge<P: Sixteen>(d: &mut [P], v: &[P], a: &[P], b: &[P], offset: &[i16; 4], depth: u32) -> bool {
    let n = d.len();
    assert!(v.len() == n && a.len() == n && b.len() == n && depth <= 12);
    if n < 16 {
        return false;
    }
    let mut table = [0i8; 16];
    for (at, o) in [0, 1, 3, 4].into_iter().zip(offset) {
        table[at] = *o as i8;
    }
    // SAFETY: NEON is part of arm64; sixteen samples from every start lie in the slices.
    unsafe {
        let table = vld1q_s8(table.as_ptr());
        for i in starts(n) {
            let v = v.as_ptr().add(i);
            let k = vaddq_s8(P::compare(v, a.as_ptr().add(i), b.as_ptr().add(i)), vdupq_n_s8(2));
            P::moved(v, vqtbl1q_s8(table, vreinterpretq_u8_s8(k)), depth, d.as_mut_ptr().add(i));
        }
    }
    true
}

/// Band offset; false (and nothing done) for less than sixteen samples.
#[inline(always)]
pub fn band<P: Sixteen>(d: &mut [P], v: &[P], first: u8, offset: &[i16; 4], depth: u32) -> bool {
    let n = d.len();
    assert!(v.len() == n && depth <= 12);
    if n < 16 {
        return false;
    }
    let mut table = [0i8; 32];
    for (i, o) in offset.iter().enumerate() {
        table[(first as usize + i) & 31] = *o as i8;
    }
    // SAFETY: as above.
    unsafe {
        let table = int8x16x2_t(vld1q_s8(table.as_ptr()), vld1q_s8(table.as_ptr().add(16)));
        for i in starts(n) {
            let v = v.as_ptr().add(i);
            P::moved(v, vqtbl2q_s8(table, P::bands(v, depth)), depth, d.as_mut_ptr().add(i));
        }
    }
    true
}
