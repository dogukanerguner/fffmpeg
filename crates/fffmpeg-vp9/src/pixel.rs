//! The type of the samples.

/// `u8` for 8 bits, `u16` for 10 and 12.
pub trait Pixel: Copy + Default + Send + Sync + PartialEq + std::fmt::Debug + 'static {
    const DEEP: bool;
    fn new(v: i32) -> Self;
    fn int(self) -> i32;
    #[inline(always)]
    fn clip(v: i32, max: i32) -> Self {
        Self::new(v.clamp(0, max))
    }
    /// [`crate::inter::convolve`], as fast as the processor can.
    ///
    /// # Safety
    /// As stated there.
    unsafe fn convolve(
        src: *const Self,
        stride: usize,
        dst: *mut Self,
        dst_stride: usize,
        w: usize,
        h: usize,
        fx: &[i16; 8],
        fy: &[i16; 8],
        average: bool,
        max: i32,
    ) {
        // SAFETY: by the caller.
        unsafe { crate::inter::convolve(src, stride, dst, dst_stride, w, h, fx, fy, average, max) }
    }
    /// [`crate::loopfilter::filter`], as fast as the processor can.
    ///
    /// # Safety
    /// As stated there.
    unsafe fn filter(at: *mut Self, across: usize, along: usize, n: usize, size: u8, limits: [i16; 3], depth: u8) {
        // SAFETY: by the caller.
        unsafe { crate::loopfilter::filter(at, across, along, n, size, limits, depth) }
    }
}

impl Pixel for u8 {
    const DEEP: bool = false;
    #[inline(always)]
    fn new(v: i32) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn int(self) -> i32 {
        self as i32
    }
}

impl Pixel for u16 {
    const DEEP: bool = true;
    #[inline(always)]
    fn new(v: i32) -> u16 {
        v as u16
    }
    #[inline(always)]
    fn int(self) -> i32 {
        self as i32
    }
}
