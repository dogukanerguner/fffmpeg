//! H.264 pixel kernels: inverse transforms, luma/chroma motion compensation,
//! weighted prediction, deblocking (8-bit, 4:2:0).
//!
//! * [`scalar`] is the portable reference, written from the formulas of the
//!   standard with `i32` intermediates. It favours being obviously correct
//!   over speed.
//! * `neon` (aarch64 only) is the optimised implementation, bit-exact with
//!   the reference on the domains documented per kernel on [`Dsp`].
//! * `x86` (x86-64 only) holds the SSE2, SSSE3 and AVX2 implementations, with the same
//!   guarantee; the tier is chosen at run time (`Dsp::x86`).
//!
//! [`Dsp`] is a table of function pointers; [`Dsp::best`] picks the fastest
//! implementation for the target and the running CPU. The kernels are also public functions /
//! constant tables inside each module, so a decoder may call them directly.
//!
//! Conventions: `dst`/`src`/`pix` point at the top-left sample of the block
//! (for deblocking: the first sample after the edge, "q0"); strides are in
//! bytes; coefficient blocks are raster-order `i16` and are zeroed by the
//! kernel that consumes them.
//!
//! Performance notes for callers:
//!
//! * Prefer [`Dsp::idct4_add_tr`] / [`Dsp::idct8_add_tr`] and store
//!   coefficients transposed (a transposed scan table costs nothing): the
//!   row pass of the transform needs column vectors, so raster blocks pay
//!   for an extra transpose.
//! * Use the rectangular tables for 16x8, 8x16, 8x4 and 4x8 partitions
//!   instead of two square calls: the 6-tap kernels keep a sliding window of
//!   rows, which a second call has to rebuild.
//! * Full-sample copy / average is entry 0 of the quarter-sample tables.
//!
//! The optional `--cfg ffneon` build (see `tests/support/ffneon.rs`) links
//! the NEON kernels of a local FFmpeg build as an external oracle for the
//! reference and as a benchmark opponent in `examples/bench.rs`.

#![allow(clippy::missing_safety_doc)]

#[cfg(target_arch = "aarch64")]
pub mod neon;
pub mod scalar;
#[cfg(target_arch = "x86_64")]
pub mod x86;

/// Inverse transform + add: `(dst, stride, block)`.
pub type IdctFn = unsafe fn(dst: *mut u8, stride: isize, block: *mut i16);
/// Luma quarter-sample MC: `(dst, src, stride)`, same stride for both.
pub type QpelFn = unsafe fn(dst: *mut u8, src: *const u8, stride: isize);
/// Chroma eighth-sample MC: `(dst, src, stride, h, mx, my)`.
pub type ChromaFn = unsafe fn(dst: *mut u8, src: *const u8, stride: isize, h: i32, mx: i32, my: i32);
/// Explicit weighting in place: `(block, stride, h, log2_denom, weight, offset)`.
pub type WeightFn = unsafe fn(block: *mut u8, stride: isize, h: i32, log2_denom: i32, weight: i32, offset: i32);
/// Bi-predictive weighting: `(dst, src, stride, h, log2_denom, weightd, weights, offset)`.
pub type BiweightFn = unsafe fn(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
);
/// bS < 4 edge filter: `(pix, stride, alpha, beta, tc0)`.
pub type LoopFn = unsafe fn(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8);
/// bS < 4 filter of the same edge of both chroma planes: `(cb, cr, stride, alpha, beta, tc0)`.
pub type LoopPairFn = unsafe fn(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8);
/// bS == 4 edge filter: `(pix, stride, alpha, beta)`.
pub type LoopIntraFn = unsafe fn(pix: *mut u8, stride: isize, alpha: i32, beta: i32);

/// Index into [`Dsp::put_qpel_rect`] / [`Dsp::avg_qpel_rect`]: 16 wide, 8 high.
pub const RECT_16X8: usize = 0;
/// 8 wide, 16 high.
pub const RECT_8X16: usize = 1;
/// 8 wide, 4 high.
pub const RECT_8X4: usize = 2;
/// 4 wide, 8 high.
pub const RECT_4X8: usize = 3;

/// Table of H.264 pixel kernels.
#[derive(Clone, Copy)]
pub struct Dsp {
    /// 4x4 inverse transform of dequantised coefficients (raster order),
    /// `(x + 32) >> 6` added to `dst` with clipping; zeroes the 16 entries.
    ///
    /// Bit-exact with the reference whenever every intermediate of the
    /// transform fits in 16 bits ([`scalar::idct4_fits_i16`]), which the
    /// standard requires of conformant streams.
    pub idct4_add: IdctFn,
    /// As `idct4_add`, only `block[0]` may be non-zero (exact for any value).
    /// Only `block[0]` is read and zeroed.
    pub idct4_dc_add: IdctFn,
    /// 8x8 inverse transform, as `idct4_add` with 64 entries
    /// (domain: [`scalar::idct8_fits_i16`]).
    pub idct8_add: IdctFn,
    /// As `idct8_add`, only `block[0]` may be non-zero (exact for any value).
    pub idct8_dc_add: IdctFn,
    /// `idct4_add` for a block stored transposed (`block[x * 4 + y]` = row
    /// `y`, column `x`). Saves one transpose in SIMD implementations.
    pub idct4_add_tr: IdctFn,
    /// `idct8_add` for a block stored transposed (`block[x * 8 + y]`).
    pub idct8_add_tr: IdctFn,

    /// Luma MC, `[size][my * 4 + mx]`, size 0 = 16x16, 1 = 8x8, 2 = 4x4.
    ///
    /// `src` must be readable 2 samples left and 3 right of the block when
    /// `mx != 0`, and 2 rows above and 3 below when `my != 0`; nothing
    /// outside the block is read otherwise. `dst` and `src` must not overlap.
    pub put_qpel: [[QpelFn; 16]; 3],
    /// As `put_qpel`, rounding-averaged with the current contents of `dst`.
    pub avg_qpel: [[QpelFn; 16]; 3],
    /// Rectangular luma MC, `[shape][my * 4 + mx]`, shape = [`RECT_16X8`],
    /// [`RECT_8X16`], [`RECT_8X4`], [`RECT_4X8`]. Same contract as `put_qpel`.
    pub put_qpel_rect: [[QpelFn; 16]; 4],
    /// Averaging version of `put_qpel_rect`.
    pub avg_qpel_rect: [[QpelFn; 16]; 4],

    /// Chroma MC, index 0 = 8 wide, 1 = 4 wide, 2 = 2 wide; `h >= 1` rows,
    /// `mx`, `my` in `0..8`. Reads column `w` only when `mx != 0` and row `h`
    /// only when `my != 0`.
    pub put_chroma: [ChromaFn; 3],
    /// Averaging version of `put_chroma`.
    pub avg_chroma: [ChromaFn; 3],

    /// Explicit weighted prediction in place, index 0 = 16 wide, 1 = 8,
    /// 2 = 4, 3 = 2: `clip(((x*w + 2^(ld-1)) >> ld) + o)` for `ld >= 1`,
    /// `clip(x*w + o)` for `ld == 0`.
    ///
    /// Domain: `log2_denom` in `0..=7`, `weight` in `-128..=128`, `offset`
    /// in `-32768..=32767` (the standard uses `-128..=127`).
    pub weight: [WeightFn; 4],
    /// Bi-predictive weighted prediction, same width index:
    /// `dst = clip(((dst*weightd + src*weights + 2^ld) >> (ld + 1)) + offset)`.
    ///
    /// `offset` is the already combined value `(o0 + o1 + 1) >> 1` (0 for
    /// implicit weighting, where the caller also passes `log2_denom = 5`).
    /// Domain: `log2_denom` in `0..=7`, both weights in `-128..=128` (any
    /// combination), `offset` in `-32768..=32767`.
    pub biweight: [BiweightFn; 4],

    /// Luma bS < 4 filter of the horizontal edge above `pix` (p samples at
    /// `pix - k*stride`, q samples at `pix + (k-1)*stride`), 16 samples wide.
    /// `tc0` has 4 entries, one per 4 samples: the tC0 table value, or a
    /// negative value when that segment is not filtered (bS 0).
    /// Domain: `alpha`, `beta` in `0..=255`, `tc0[i] <= 125`.
    pub loop_luma_v: LoopFn,
    /// As `loop_luma_v` for the vertical edge left of `pix`, 16 rows.
    /// May read (never modify) columns `pix - 4` and `pix + 3`.
    pub loop_luma_h: LoopFn,
    /// Luma bS == 4 filter, horizontal edge above `pix`, 16 samples.
    pub loop_luma_intra_v: LoopIntraFn,
    /// Luma bS == 4 filter, vertical edge left of `pix`, 16 rows.
    pub loop_luma_intra_h: LoopIntraFn,
    /// Chroma bS < 4 filter, horizontal edge, 8 samples. `tc0` has 4 entries,
    /// one per 2 samples, holding the raw tC0 table value (the kernel applies
    /// `tc = tc0 + 1`); negative = segment not filtered. `tc0[i] <= 126`.
    pub loop_chroma_v: LoopFn,
    /// As `loop_chroma_v` for the vertical edge left of `pix`, 8 rows.
    pub loop_chroma_h: LoopFn,
    /// `loop_chroma_v` for an edge of the Cb and the Cr plane with the same
    /// thresholds. The planes must not overlap.
    pub loop_chroma_pair_v: LoopPairFn,
    /// As `loop_chroma_pair_v` for `loop_chroma_h`.
    pub loop_chroma_pair_h: LoopPairFn,
    /// Chroma bS == 4 filter, horizontal edge, 8 samples.
    pub loop_chroma_intra_v: LoopIntraFn,
    /// Chroma bS == 4 filter, vertical edge, 8 rows.
    pub loop_chroma_intra_h: LoopIntraFn,
}

impl Dsp {
    /// Portable reference implementation.
    pub const fn scalar() -> Self {
        Dsp {
            idct4_add: scalar::idct4_add,
            idct4_dc_add: scalar::idct4_dc_add,
            idct8_add: scalar::idct8_add,
            idct8_dc_add: scalar::idct8_dc_add,
            idct4_add_tr: scalar::idct4_add_tr,
            idct8_add_tr: scalar::idct8_add_tr,
            put_qpel: scalar::PUT_QPEL,
            avg_qpel: scalar::AVG_QPEL,
            put_qpel_rect: scalar::PUT_QPEL_RECT,
            avg_qpel_rect: scalar::AVG_QPEL_RECT,
            put_chroma: scalar::PUT_CHROMA,
            avg_chroma: scalar::AVG_CHROMA,
            weight: scalar::WEIGHT,
            biweight: scalar::BIWEIGHT,
            loop_luma_v: scalar::loop_luma_v,
            loop_luma_h: scalar::loop_luma_h,
            loop_luma_intra_v: scalar::loop_luma_intra_v,
            loop_luma_intra_h: scalar::loop_luma_intra_h,
            loop_chroma_v: scalar::loop_chroma_v,
            loop_chroma_h: scalar::loop_chroma_h,
            loop_chroma_pair_v: scalar::loop_chroma_pair_v,
            loop_chroma_pair_h: scalar::loop_chroma_pair_h,
            loop_chroma_intra_v: scalar::loop_chroma_intra_v,
            loop_chroma_intra_h: scalar::loop_chroma_intra_h,
        }
    }

    /// NEON implementation (aarch64, where NEON is part of the baseline).
    #[cfg(target_arch = "aarch64")]
    pub const fn neon() -> Self {
        Dsp {
            idct4_add: neon::idct4_add,
            idct4_dc_add: neon::idct4_dc_add,
            idct8_add: neon::idct8_add,
            idct8_dc_add: neon::idct8_dc_add,
            idct4_add_tr: neon::idct4_add_tr,
            idct8_add_tr: neon::idct8_add_tr,
            put_qpel: neon::PUT_QPEL,
            avg_qpel: neon::AVG_QPEL,
            put_qpel_rect: neon::PUT_QPEL_RECT,
            avg_qpel_rect: neon::AVG_QPEL_RECT,
            put_chroma: neon::PUT_CHROMA,
            avg_chroma: neon::AVG_CHROMA,
            weight: neon::WEIGHT,
            biweight: neon::BIWEIGHT,
            loop_luma_v: neon::loop_luma_v,
            loop_luma_h: neon::loop_luma_h,
            loop_luma_intra_v: neon::loop_luma_intra_v,
            loop_luma_intra_h: neon::loop_luma_intra_h,
            loop_chroma_v: neon::loop_chroma_v,
            loop_chroma_h: neon::loop_chroma_h,
            loop_chroma_pair_v: neon::loop_chroma_pair_v,
            loop_chroma_pair_h: neon::loop_chroma_pair_h,
            loop_chroma_intra_v: neon::loop_chroma_intra_v,
            loop_chroma_intra_h: neon::loop_chroma_intra_h,
        }
    }

    /// The x86-64 kernels of `tier`, lowered to what the running CPU supports:
    /// the AVX2 table for [`Tier::Avx2`](fffmpeg_core::cpu::Tier::Avx2), the SSSE3
    /// table for the SSSE3 and SSE4.1 tiers (no kernel has an SSE4.1 variant), the
    /// SSE2 table for [`Tier::Sse2`](fffmpeg_core::cpu::Tier::Sse2), the reference
    /// for [`Tier::Scalar`](fffmpeg_core::cpu::Tier::Scalar).
    #[cfg(target_arch = "x86_64")]
    pub fn x86(tier: fffmpeg_core::cpu::Tier) -> Self {
        use fffmpeg_core::cpu::Tier;
        match tier.min(fffmpeg_core::cpu::detected()) {
            Tier::Scalar => Self::scalar(),
            // SAFETY: the tier is not above the detected one, so the CPU has AVX2.
            Tier::Avx2 => unsafe { x86::avx2::dsp() },
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Tier::Sse2 => unsafe { x86::sse2::dsp() },
            // SAFETY: the tier is not above the detected one, so the CPU has SSSE3.
            Tier::Ssse3 | Tier::Sse41 => unsafe { x86::ssse3::dsp() },
        }
    }

    /// Fastest implementation for the compilation target and the running CPU. On
    /// x86-64 this follows `fffmpeg_core::cpu::tier`, so `FFFMPEG_SIMD` caps it.
    pub fn best() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self::neon()
        }
        #[cfg(target_arch = "x86_64")]
        {
            Self::x86(fffmpeg_core::cpu::tier())
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self::scalar()
        }
    }
}

/// Zeroes `n` coefficients (e.g. `16 * blocks` or `64 * blocks`).
///
/// # Safety
/// `blocks` must be valid for `n` writes.
#[inline]
pub unsafe fn clear_blocks(blocks: *mut i16, n: usize) {
    core::ptr::write_bytes(blocks, 0, n);
}

/// Replicates the border samples of a `w`x`h` plane into `pad_x` columns on
/// each side and `pad_y` rows above and below (corners included).
///
/// `plane` points at the top-left picture sample.
///
/// # Safety
/// The buffer must cover rows `-pad_y .. h + pad_y` and columns
/// `-pad_x .. w + pad_x` around `plane`, and `stride >= w + 2 * pad_x` so
/// that the padding of one row does not overlap the next row.
pub unsafe fn extend_edges(plane: *mut u8, stride: isize, w: usize, h: usize, pad_x: usize, pad_y: usize) {
    if w == 0 || h == 0 {
        return;
    }
    if pad_x != 0 {
        for y in 0..h as isize {
            let row = plane.offset(y * stride);
            core::ptr::write_bytes(row.sub(pad_x), *row, pad_x);
            core::ptr::write_bytes(row.add(w), *row.add(w - 1), pad_x);
        }
    }
    let full = w + 2 * pad_x;
    let top = plane.sub(pad_x);
    let bottom = plane.offset((h as isize - 1) * stride).sub(pad_x);
    for y in 1..=pad_y as isize {
        core::ptr::copy_nonoverlapping(top, top.offset(-y * stride), full);
        core::ptr::copy_nonoverlapping(bottom, bottom.offset(y * stride), full);
    }
}
