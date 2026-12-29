//! Pixel kernels for 16-bit samples.
use super::pixel::scalar;
pub use super::pixel::scalar::*;
use super::px::*;

/// See `pixel::halve_rows`.
///
/// # Safety
/// `dst` must be valid for `n` samples, `a` and `b` for `2 * n`.
pub unsafe fn halve_rows(dst: *mut u8, a: *const Px, b: *const Px, n: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        scalar::halve_rows(
            std::slice::from_raw_parts_mut(dst, n),
            std::slice::from_raw_parts(a, 2 * n),
            std::slice::from_raw_parts(b, 2 * n),
        )
    }
}
