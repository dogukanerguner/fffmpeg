//! What an encoder shares with the decoder: prediction, interpolation, inverse transforms and sample
//! adaptive offset, which both have to do in exactly the same way.
pub use crate::inter::{Block, Shape, Target, Weighting, NO_BLOCK, ROW, ROWS};
pub use crate::intra::Edges;
pub use crate::pic::Pixel;
pub use crate::simd::{Kernels, Native};
pub use crate::transform::{Coeffs, Residual, Transform, DCT};

/// Interpolate a block of `s` (even width and height up to 64) for the fractional position `part`:
/// quarters of a luma or eighths of a chroma sample. `src` begins 3 (`chroma`: 1) samples left of and
/// above the block, and reaches as far behind the last row as [`reach`] says.
#[inline]
pub fn interpolate<P: Pixel>(
    src: &[P],
    s: Shape,
    part: (usize, usize),
    chroma: bool,
    bit_depth: u32,
    spare: &mut Block,
    target: Target<P>,
) {
    crate::inter::predict(src, s, part, chroma, bit_depth, spare, target)
}

/// How many samples from its first on [`interpolate`] may read.
#[inline(always)]
pub const fn reach(s: Shape, chroma: bool) -> usize {
    let taps = if chroma { 4 } else { 8 };
    (s.h + taps - 1) * s.stride + s.w.next_multiple_of(16) + 8
}

/// Coefficients to residual samples, in place (rows of `1 << r.log2`).
#[inline]
pub fn inverse(c: &mut Coeffs, r: Residual, bit_depth: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn avx2(c: &mut Coeffs, r: Residual, bit_depth: u32) {
            crate::transform::transform(c, r, bit_depth)
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            return unsafe { avx2(c, r, bit_depth) };
        }
    }
    crate::transform::transform(c, r, bit_depth)
}
