//! The type of the samples.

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
}

impl Pixel for u8 {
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
