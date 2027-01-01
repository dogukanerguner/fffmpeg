//! The type of the samples.
use crate::inter;
use crate::loopfilter;

/// `u8` for 8 bits, `u16` for 10 and 12.
pub trait Pixel: Copy + Default + Send + Sync + PartialEq + std::fmt::Debug + 'static {
    const DEEP: bool;
    fn new(v: i32) -> Self;
    fn int(self) -> i32;
    /// The absolute difference.
    fn distance(a: Self, b: Self) -> u16;
    #[inline(always)]
    fn clip(v: i32, max: i32) -> Self {
        Self::new(v.clamp(0, max))
    }
    /// `N` samples, each from eight `step` apart, through a filter; `AVERAGE`: with what is there.
    ///
    /// # Safety
    /// The samples are there, and those written are the caller's alone.
    unsafe fn taps<const N: usize, const AVERAGE: bool>(
        src: *const Self,
        step: usize,
        dst: *mut Self,
        f: &[i16; 8],
        max: i32,
    );
    /// The filter between samples for a block of `w` (4, 8, or a multiple of 16) by `h`, across:
    /// from eight samples of a row, `src` being the first.
    ///
    /// # Safety
    /// The samples are there, and those written are the caller's alone.
    unsafe fn across(
        src: *const Self,
        stride: usize,
        dst: *mut Self,
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i16; 8],
        average: bool,
        max: i32,
    ) {
        // SAFETY: by the caller.
        unsafe { inter::filter(src, stride, 1, dst, dst_stride, w, h, f, average, max) }
    }
    /// The same from eight samples of a column.
    ///
    /// # Safety
    /// As for [`Pixel::across`].
    unsafe fn down(
        src: *const Self,
        stride: usize,
        dst: *mut Self,
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i16; 8],
        average: bool,
        max: i32,
    ) {
        // SAFETY: by the caller.
        unsafe { inter::filter(src, stride, stride, dst, dst_stride, w, h, f, average, max) }
    }
    /// Filters an edge over 8 samples, or over 16 if `TWO`, with limits for each 8.
    ///
    /// # Safety
    /// The samples up to 8 (size 2) or 4 on both sides are the caller's alone.
    unsafe fn edge<const VERTICAL: bool, const TWO: bool>(
        at: *mut Self,
        stride: usize,
        size: u8,
        limits: [[i16; 3]; 2],
        depth: u8,
    ) {
        // SAFETY: by the caller.
        unsafe {
            loopfilter::filter::<Self, VERTICAL>(at, stride, size, limits[0], depth);
            if TWO {
                loopfilter::filter::<Self, VERTICAL>(
                    at.add(if VERTICAL { 8 * stride } else { 8 }),
                    stride,
                    size,
                    limits[1],
                    depth,
                );
            }
        }
    }
}

impl Pixel for u8 {
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    #[inline]
    unsafe fn across(
        src: *const u8,
        stride: usize,
        dst: *mut u8,
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i16; 8],
        average: bool,
        _: i32,
    ) {
        // SAFETY: by the caller.
        unsafe {
            if average {
                crate::neon::across::<true>(src, stride, dst, dst_stride, w, h, f)
            } else {
                crate::neon::across::<false>(src, stride, dst, dst_stride, w, h, f)
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn down(
        src: *const u8,
        stride: usize,
        dst: *mut u8,
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i16; 8],
        average: bool,
        _: i32,
    ) {
        // SAFETY: by the caller.
        unsafe {
            if average {
                crate::neon::down::<true>(src, stride, dst, dst_stride, w, h, f)
            } else {
                crate::neon::down::<false>(src, stride, dst, dst_stride, w, h, f)
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn edge<const VERTICAL: bool, const TWO: bool>(
        at: *mut u8,
        stride: usize,
        size: u8,
        limits: [[i16; 3]; 2],
        _: u8,
    ) {
        // SAFETY: by the caller.
        unsafe { crate::neon::edge::<VERTICAL, TWO>(at, stride, size, limits) }
    }
    #[inline(always)]
    fn distance(a: u8, b: u8) -> u16 {
        a.abs_diff(b) as u16
    }
    const DEEP: bool = false;
    #[inline(always)]
    fn new(v: i32) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn int(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    unsafe fn taps<const N: usize, const AVERAGE: bool>(
        src: *const u8,
        step: usize,
        dst: *mut u8,
        f: &[i16; 8],
        _: i32,
    ) {
        #[cfg(target_arch = "aarch64")]
        if N >= 8 {
            // SAFETY: by the caller.
            return unsafe { crate::neon::taps::<N, AVERAGE>(src, step, dst, f) };
        }
        // With 128 taken from the samples, no sum of products leaves 16 bits; the taps add up to
        // 128, so that it is added again to the result.
        let mut sum = [0i16; N];
        for t in 0..8 {
            // SAFETY: by the caller.
            let s = unsafe { *src.add(t * step).cast::<[u8; N]>() };
            for i in 0..N {
                sum[i] = sum[i].wrapping_add((s[i] as i16 - 128).wrapping_mul(f[t]));
            }
        }
        let mut out = [0u8; N];
        for i in 0..N {
            out[i] = ((sum[i].wrapping_add(64) >> 7).clamp(-128, 127) + 128) as u8;
        }
        // SAFETY: by the caller.
        unsafe {
            if AVERAGE {
                let there = *dst.cast::<[u8; N]>();
                for i in 0..N {
                    out[i] = ((out[i] as u16 + there[i] as u16 + 1) >> 1) as u8;
                }
            }
            *dst.cast::<[u8; N]>() = out;
        }
    }
}

impl Pixel for u16 {
    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn across(
        src: *const u16,
        stride: usize,
        dst: *mut u16,
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i16; 8],
        average: bool,
        max: i32,
    ) {
        // SAFETY: by the caller.
        unsafe {
            if average {
                crate::neon::deep::<true>(src, stride, 1, dst, dst_stride, w, h, f, max)
            } else {
                crate::neon::deep::<false>(src, stride, 1, dst, dst_stride, w, h, f, max)
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn down(
        src: *const u16,
        stride: usize,
        dst: *mut u16,
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i16; 8],
        average: bool,
        max: i32,
    ) {
        // SAFETY: by the caller.
        unsafe {
            if average {
                crate::neon::deep::<true>(src, stride, stride, dst, dst_stride, w, h, f, max)
            } else {
                crate::neon::deep::<false>(src, stride, stride, dst, dst_stride, w, h, f, max)
            }
        }
    }
    #[inline(always)]
    fn distance(a: u16, b: u16) -> u16 {
        a.abs_diff(b) as u16
    }
    const DEEP: bool = true;
    #[inline(always)]
    fn new(v: i32) -> u16 {
        v as u16
    }
    #[inline(always)]
    fn int(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    unsafe fn taps<const N: usize, const AVERAGE: bool>(
        src: *const u16,
        step: usize,
        dst: *mut u16,
        f: &[i16; 8],
        max: i32,
    ) {
        let mut sum = [0i32; N];
        for t in 0..8 {
            // SAFETY: by the caller.
            let s = unsafe { *src.add(t * step).cast::<[u16; N]>() };
            for i in 0..N {
                sum[i] += s[i] as i32 * f[t] as i32;
            }
        }
        let mut out = [0u16; N];
        for i in 0..N {
            out[i] = ((sum[i] + 64) >> 7).clamp(0, max) as u16;
        }
        // SAFETY: by the caller.
        unsafe {
            if AVERAGE {
                let there = *dst.cast::<[u16; N]>();
                for i in 0..N {
                    out[i] = (out[i] + there[i] + 1) >> 1;
                }
            }
            *dst.cast::<[u16; N]>() = out;
        }
    }
}
