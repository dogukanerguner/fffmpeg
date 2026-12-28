//! The sample kernels of a picture, compiled for the baseline of the target and on x86-64
//! again for SSE4.1 and AVX2.
use crate::inter::{Block, Weighting};
use crate::intra::Edges;
use crate::transform::{Coeffs, Residual};

#[cfg(target_arch = "aarch64")]
pub use crate::arm::mc::Px as Native;
/// What the kernels written for a processor need of samples.
#[cfg(target_arch = "x86_64")]
pub use crate::x86::mc::Px as Native;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub trait Native {}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
impl<T> Native for T {}

/// The kernels for one kind of sample. All are safe to call with any arguments: what they
/// read and write is bounds-checked.
pub trait Kernels: Sized {
    fn interpolate(
        src: &[Self],
        stride: usize,
        size: (usize, usize),
        part: (usize, usize),
        chroma: bool,
        bit_depth: u32,
        out: &mut Block,
    );
    fn combine(
        dst: &mut [Self],
        stride: usize,
        size: (usize, usize),
        blocks: (&Block, Option<&Block>),
        weights: Option<Weighting>,
        bit_depth: u32,
    );
    /// Transform coefficients (which are destroyed) and add them to the prediction.
    fn add_residual(dst: &mut [Self], stride: usize, coeffs: &mut Coeffs, r: Residual, bit_depth: u32);
    #[allow(clippy::too_many_arguments)]
    fn luma_edge(
        d: &mut [Self],
        at: usize,
        stride: usize,
        vertical: bool,
        limits: (i32, i32),
        on: (bool, bool),
        keep: (bool, bool),
        bit_depth: u32,
    );
    fn edge_offset(d: &mut [Self], v: &[Self], a: &[Self], b: &[Self], offset: &[i16; 4], bit_depth: u32);
    fn band_offset(d: &mut [Self], v: &[Self], first: u8, offset: &[i16; 4], bit_depth: u32);
    fn predict_intra(dst: &mut [Self], stride: usize, edges: &Edges, log2: u32, mode: u8, edge: bool, bit_depth: u32);
}

/// `fn name(arguments) = generic function;`, once per tier.
macro_rules! kernels {
    ($p:ty: $(fn $name:ident($($a:ident: $t:ty),*) = $f:path;)*) => {
        impl Kernels for $p {
            $(
                #[inline]
                fn $name($($a: $t),*) {
                    #[cfg(target_arch = "x86_64")]
                    {
                        #[target_feature(enable = "avx2")]
                        fn avx2($($a: $t),*) {
                            $f($($a),*)
                        }
                        #[target_feature(enable = "sse4.1")]
                        fn sse41($($a: $t),*) {
                            $f($($a),*)
                        }
                        if std::arch::is_x86_feature_detected!("avx2") {
                            // SAFETY: the processor has AVX2.
                            return unsafe { avx2($($a),*) };
                        }
                        if std::arch::is_x86_feature_detected!("sse4.1") {
                            // SAFETY: the processor has SSE4.1.
                            return unsafe { sse41($($a),*) };
                        }
                    }
                    $f($($a),*)
                }
            )*
        }
    };
}

macro_rules! kernels_for {
    ($($p:ty)*) => {
        $(kernels! { $p:
            fn interpolate(
                src: &[$p], stride: usize, size: (usize, usize), part: (usize, usize), chroma: bool, bit_depth: u32,
                out: &mut Block
            ) = crate::inter::interpolate_any;
            fn combine(
                dst: &mut [$p], stride: usize, size: (usize, usize), blocks: (&Block, Option<&Block>),
                weights: Option<Weighting>, bit_depth: u32
            ) = crate::inter::combine;
            fn add_residual(dst: &mut [$p], stride: usize, coeffs: &mut Coeffs, r: Residual, bit_depth: u32)
                = crate::transform::add_residual;
            fn luma_edge(
                d: &mut [$p], at: usize, stride: usize, vertical: bool, limits: (i32, i32), on: (bool, bool),
                keep: (bool, bool), bit_depth: u32
            ) = crate::filter::luma_edge;
            fn edge_offset(d: &mut [$p], v: &[$p], a: &[$p], b: &[$p], offset: &[i16; 4], bit_depth: u32)
                = crate::filter::edge_offset;
            fn band_offset(d: &mut [$p], v: &[$p], first: u8, offset: &[i16; 4], bit_depth: u32)
                = crate::filter::band_offset;
            fn predict_intra(
                dst: &mut [$p], stride: usize, edges: &Edges, log2: u32, mode: u8, edge: bool, bit_depth: u32
            ) = crate::intra::predict;
        })*
    };
}
kernels_for! { u8 u16 }
