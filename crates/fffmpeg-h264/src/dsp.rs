//! Pixel kernels behind a table of function pointers.
//!
//! [`Dsp::scalar`] is the portable, bit-exact reference implementation. Optimised
//! kernels (NEON, ...) are swapped in by building a [`Dsp`] with some entries replaced
//! and passing it to [`install_default`] (process wide) or to
//! [`H264Decoder::set_dsp`](crate::H264Decoder::set_dsp) (one decoder).
//!
//! Conventions shared by all kernels:
//! * every function is `unsafe`: pointers must be valid for the block being processed;
//! * `dst` / `src` / `pix` point at the top-left sample, strides are in bytes;
//! * coefficient blocks are `i16` in raster order, already dequantised, and are zeroed
//!   by the kernel;
//! * motion compensation sources have at least 2 samples of margin to the left / top
//!   and 3 to the right / bottom (luma), or 1 to the right / bottom (chroma).
use std::sync::{OnceLock, RwLock};

/// `(dst, stride, block)`: add the inverse transform of `block` to `dst`.
pub type IdctFn = unsafe fn(dst: *mut u8, stride: isize, block: *mut i16);
/// `(out, input, qmul)`: inverse Hadamard transform and dequantisation of the 4x4
/// Intra16x16 luma DC matrix `input` (raster order, row = y). The DC of the 4x4 luma
/// block at `(x, y)` is written to `out[16 * blk]` where `blk` is the block's index in
/// decoding order ([`crate::tables::BLK_RASTER`]`[4 * y + x]`). `input` is zeroed.
pub type LumaDcFn = unsafe fn(out: *mut i16, input: *mut i16, qmul: i32);
/// `(block, qmul)`: inverse 2x2 transform and dequantisation of the four chroma DC
/// coefficients of one plane (4:2:0), in place.
pub type ChromaDcFn = unsafe fn(block: *mut i16, qmul: i32);
/// `(dst, src, stride)`: quarter sample luma interpolation of a square block.
pub type QpelFn = unsafe fn(dst: *mut u8, src: *const u8, stride: isize);
/// `(dst, src, stride, h, mx, my)`: eighth sample chroma interpolation, `mx`, `my` in 0..8.
pub type ChromaMcFn = unsafe fn(dst: *mut u8, src: *const u8, stride: isize, h: i32, mx: i32, my: i32);
/// `(block, stride, h, log2_denom, weight, offset)`: explicit weighted prediction of one
/// list, in place: `clip((x * weight + (offset << log2_denom) + round) >> log2_denom)`
/// with `round = 1 << (log2_denom - 1)` (0 when `log2_denom` is 0).
pub type WeightFn = unsafe fn(block: *mut u8, stride: isize, h: i32, log2_denom: i32, weight: i32, offset: i32);
/// `(dst, src, stride, h, log2_denom, weightd, weights, offset)`: bi-predictive weighting,
/// `dst = clip(((dst * weightd + src * weights + (1 << log2_denom)) >> (log2_denom + 1)) + offset)`
/// where `offset` is the combined value `(o0 + o1 + 1) >> 1` of the two list offsets.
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
/// `(pix, stride, alpha, beta, tc0)`: normal (bS < 4) deblocking of one edge. `tc0` has
/// four entries, one per quarter of the edge; negative entries leave that quarter
/// untouched. Luma and chroma both take the `tC0` table value; the chroma kernels
/// clip to `tC0 + 1`.
pub type LoopFn = unsafe fn(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8);
pub type LoopPairFn = fffmpeg_h264dsp::LoopPairFn;
/// `(pix, stride, alpha, beta)`: strong (bS = 4) deblocking of one edge.
pub type LoopIntraFn = unsafe fn(pix: *mut u8, stride: isize, alpha: i32, beta: i32);

/// The kernel table. All entries are plain function pointers so that any subset can be
/// replaced.
#[derive(Clone, Copy)]
pub struct Dsp {
    pub idct4_add: IdctFn,
    pub idct4_dc_add: IdctFn,
    pub idct8_add: IdctFn,
    pub idct8_dc_add: IdctFn,
    /// `idct4_add` for a block stored transposed (`block[x * 4 + y]`). This is the
    /// variant the decoder calls: it stores all coefficient blocks transposed.
    pub idct4_add_tr: IdctFn,
    /// `idct8_add` for a block stored transposed (`block[x * 8 + y]`).
    pub idct8_add_tr: IdctFn,
    pub luma_dc_dequant_idct: LumaDcFn,
    pub chroma_dc_dequant_idct: ChromaDcFn,
    /// `[size][my * 4 + mx]`, size 0 = 16x16, 1 = 8x8, 2 = 4x4.
    pub put_qpel: [[QpelFn; 16]; 3],
    /// Like `put_qpel` but averaging with the samples already in `dst`.
    pub avg_qpel: [[QpelFn; 16]; 3],
    /// Rectangular blocks, `[shape][my * 4 + mx]`, shape 0 = 16x8, 1 = 8x16, 2 = 8x4,
    /// 3 = 4x8 (width x height).
    pub put_qpel_rect: [[QpelFn; 16]; 4],
    pub avg_qpel_rect: [[QpelFn; 16]; 4],
    /// `[width]`, 0 = 8, 1 = 4, 2 = 2 samples wide.
    pub put_chroma: [ChromaMcFn; 3],
    pub avg_chroma: [ChromaMcFn; 3],
    /// `[width]`, 0 = 16, 1 = 8, 2 = 4, 3 = 2 samples wide.
    pub weight: [WeightFn; 4],
    pub biweight: [BiweightFn; 4],
    /// Horizontal edge (filtering vertically across it), 16 samples wide.
    pub loop_luma_v: LoopFn,
    /// Vertical edge, 16 samples tall.
    pub loop_luma_h: LoopFn,
    pub loop_luma_intra_v: LoopIntraFn,
    pub loop_luma_intra_h: LoopIntraFn,
    /// Chroma edges are 8 samples long (4:2:0).
    pub loop_chroma_v: LoopFn,
    pub loop_chroma_h: LoopFn,
    /// Both chroma planes at once (same thresholds).
    pub loop_chroma_pair_v: LoopPairFn,
    pub loop_chroma_pair_h: LoopPairFn,
    pub loop_chroma_intra_v: LoopIntraFn,
    pub loop_chroma_intra_h: LoopIntraFn,
    /// The entropy decoder may use BMI1, BMI2 and LZCNT instructions (x86-64 only:
    /// set by [`Dsp::best`] when the CPU has them, never by [`Dsp::scalar`]).
    pub bmi: bool,
}

static DEFAULT: RwLock<Option<Dsp>> = RwLock::new(None);

/// Make `dsp` the table used by every decoder created afterwards.
pub fn install_default(dsp: Dsp) {
    *DEFAULT.write().unwrap_or_else(|e| e.into_inner()) = Some(dsp);
}

/// The table new decoders start with: the installed one if any, else [`Dsp::scalar`]
/// when the environment variable `FFFMPEG_H264_SCALAR` is set, else [`Dsp::best`].
pub fn default_dsp() -> Dsp {
    if let Some(d) = *DEFAULT.read().unwrap_or_else(|e| e.into_inner()) {
        return d;
    }
    static SCALAR: OnceLock<bool> = OnceLock::new();
    if *SCALAR.get_or_init(|| std::env::var_os("FFFMPEG_H264_SCALAR").is_some()) {
        Dsp::scalar()
    } else {
        Dsp::best()
    }
}

#[inline(always)]
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

// ---------------------------------------------------------------------------------
// Inverse transforms
// ---------------------------------------------------------------------------------

/// Reference 4x4 inverse transform (clause 8.5.12.2): rows first, then columns.
///
/// # Safety
/// `dst` must be valid for a 4x4 block with `stride`, `block` for 16 coefficients.
pub unsafe fn idct4_add(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let b = &mut *(block as *mut [i16; 16]);
        let mut t = [0i32; 16];
        for i in 0..4 {
            let (d0, d1, d2, d3) = (b[4 * i] as i32, b[4 * i + 1] as i32, b[4 * i + 2] as i32, b[4 * i + 3] as i32);
            let e0 = d0 + d2;
            let e1 = d0 - d2;
            let e2 = (d1 >> 1) - d3;
            let e3 = d1 + (d3 >> 1);
            t[4 * i] = e0 + e3;
            t[4 * i + 1] = e1 + e2;
            t[4 * i + 2] = e1 - e2;
            t[4 * i + 3] = e0 - e3;
        }
        *b = [0; 16];
        for j in 0..4 {
            let (d0, d1, d2, d3) = (t[j], t[4 + j], t[8 + j], t[12 + j]);
            let e0 = d0 + d2;
            let e1 = d0 - d2;
            let e2 = (d1 >> 1) - d3;
            let e3 = d1 + (d3 >> 1);
            let col = [e0 + e3, e1 + e2, e1 - e2, e0 - e3];
            for (i, v) in col.iter().enumerate() {
                let p = dst.offset(i as isize * stride + j as isize);
                *p = clip8(*p as i32 + ((v + 32) >> 6));
            }
        }
    }
}

/// # Safety
/// As [`idct4_add`]; only `block[0]` is used.
pub unsafe fn idct4_dc_add(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let dc = (*block as i32 + 32) >> 6;
        *block = 0;
        for y in 0..4 {
            let row = &mut *(dst.offset(y * stride) as *mut [u8; 4]);
            for p in row.iter_mut() {
                *p = clip8(*p as i32 + dc);
            }
        }
    }
}

#[inline(always)]
fn idct8_1d(d: [i32; 8]) -> [i32; 8] {
    let a0 = d[0] + d[4];
    let a4 = d[0] - d[4];
    let a2 = (d[2] >> 1) - d[6];
    let a6 = d[2] + (d[6] >> 1);
    let b0 = a0 + a6;
    let b2 = a4 + a2;
    let b4 = a4 - a2;
    let b6 = a0 - a6;
    let a1 = -d[3] + d[5] - d[7] - (d[7] >> 1);
    let a3 = d[1] + d[7] - d[3] - (d[3] >> 1);
    let a5 = -d[1] + d[7] + d[5] + (d[5] >> 1);
    let a7 = d[3] + d[5] + d[1] + (d[1] >> 1);
    let b1 = a1 + (a7 >> 2);
    let b7 = -(a1 >> 2) + a7;
    let b3 = a3 + (a5 >> 2);
    let b5 = (a3 >> 2) - a5;
    [b0 + b7, b2 + b5, b4 + b3, b6 + b1, b6 - b1, b4 - b3, b2 - b5, b0 - b7]
}

/// Reference 8x8 inverse transform (clause 8.5.13.2): rows first, then columns.
///
/// # Safety
/// `dst` must be valid for an 8x8 block with `stride`, `block` for 64 coefficients.
pub unsafe fn idct8_add(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let b = &mut *(block as *mut [i16; 64]);
        let mut t = [0i32; 64];
        for i in 0..8 {
            let mut d = [0i32; 8];
            for (k, v) in d.iter_mut().enumerate() {
                *v = b[8 * i + k] as i32;
            }
            t[8 * i..8 * i + 8].copy_from_slice(&idct8_1d(d));
        }
        *b = [0; 64];
        for j in 0..8 {
            let mut d = [0i32; 8];
            for (k, v) in d.iter_mut().enumerate() {
                *v = t[8 * k + j];
            }
            let col = idct8_1d(d);
            for (i, v) in col.iter().enumerate() {
                let p = dst.offset(i as isize * stride + j as isize);
                *p = clip8(*p as i32 + ((v + 32) >> 6));
            }
        }
    }
}

/// # Safety
/// As [`idct8_add`]; only `block[0]` is used.
pub unsafe fn idct8_dc_add(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let dc = (*block as i32 + 32) >> 6;
        *block = 0;
        for y in 0..8 {
            let row = &mut *(dst.offset(y * stride) as *mut [u8; 8]);
            for p in row.iter_mut() {
                *p = clip8(*p as i32 + dc);
            }
        }
    }
}

/// # Safety
/// `out` must be valid for 16 * 16 coefficients, `input` for 16.
pub unsafe fn luma_dc_dequant_idct(out: *mut i16, input: *mut i16, qmul: i32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let c = &mut *(input as *mut [i16; 16]);
        let mut t = [0i32; 16];
        for i in 0..4 {
            let (a, b, cc, d) = (c[4 * i] as i32, c[4 * i + 1] as i32, c[4 * i + 2] as i32, c[4 * i + 3] as i32);
            t[4 * i] = a + b + cc + d;
            t[4 * i + 1] = a + b - cc - d;
            t[4 * i + 2] = a - b - cc + d;
            t[4 * i + 3] = a - b + cc - d;
        }
        *c = [0; 16];
        for j in 0..4 {
            let (a, b, cc, d) = (t[j], t[4 + j], t[8 + j], t[12 + j]);
            let col = [a + b + cc + d, a + b - cc - d, a - b - cc + d, a - b + cc - d];
            for (i, v) in col.iter().enumerate() {
                *out.add(16 * crate::tables::BLK_RASTER[4 * i + j] as usize) =
                    (v.wrapping_mul(qmul).wrapping_add(128) >> 8) as i16;
            }
        }
    }
}

/// # Safety
/// `block` must be valid for 4 coefficients.
pub unsafe fn chroma_dc_dequant_idct(block: *mut i16, qmul: i32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let c = &mut *(block as *mut [i16; 4]);
        let (c0, c1, c2, c3) = (c[0] as i32, c[1] as i32, c[2] as i32, c[3] as i32);
        c[0] = ((c0 + c1 + c2 + c3).wrapping_mul(qmul) >> 7) as i16;
        c[1] = ((c0 - c1 + c2 - c3).wrapping_mul(qmul) >> 7) as i16;
        c[2] = ((c0 + c1 - c2 - c3).wrapping_mul(qmul) >> 7) as i16;
        c[3] = ((c0 - c1 - c2 + c3).wrapping_mul(qmul) >> 7) as i16;
    }
}

// ---------------------------------------------------------------------------------
// Luma quarter sample interpolation (clause 8.4.2.2.1)
// ---------------------------------------------------------------------------------

#[inline(always)]
fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

/// Horizontal half sample positions ("b") of a `W`x`W` block into `out` (stride 16).
#[inline(always)]
unsafe fn hpel_h<const W: usize>(out: &mut [u8; 256], src: *const u8, stride: isize) {
    for y in 0..W {
        // SAFETY: the caller guarantees a 2 / 3 sample margin around the block.
        let s = unsafe { std::slice::from_raw_parts(src.offset(y as isize * stride - 2), W + 5) };
        let o = &mut out[y * 16..y * 16 + W];
        for x in 0..W {
            let v =
                tap6(s[x] as i32, s[x + 1] as i32, s[x + 2] as i32, s[x + 3] as i32, s[x + 4] as i32, s[x + 5] as i32);
            o[x] = clip8((v + 16) >> 5);
        }
    }
}

/// Vertical half sample positions ("h").
#[inline(always)]
unsafe fn hpel_v<const W: usize>(out: &mut [u8; 256], src: *const u8, stride: isize) {
    for y in 0..W {
        // SAFETY: the caller guarantees a 2 / 3 sample margin around the block.
        let r = |k: isize| unsafe { std::slice::from_raw_parts(src.offset((y as isize + k) * stride), W) };
        let (s0, s1, s2, s3, s4, s5) = (r(-2), r(-1), r(0), r(1), r(2), r(3));
        let o = &mut out[y * 16..y * 16 + W];
        for x in 0..W {
            let v = tap6(s0[x] as i32, s1[x] as i32, s2[x] as i32, s3[x] as i32, s4[x] as i32, s5[x] as i32);
            o[x] = clip8((v + 16) >> 5);
        }
    }
}

/// Centre half sample positions ("j"), from unrounded horizontal intermediates.
#[inline(always)]
unsafe fn hpel_hv<const W: usize>(out: &mut [u8; 256], src: *const u8, stride: isize) {
    let mut tmp = [0i16; 21 * 16];
    for y in 0..W + 5 {
        // SAFETY: the caller guarantees a 2 / 3 sample margin around the block.
        let s = unsafe { std::slice::from_raw_parts(src.offset((y as isize - 2) * stride - 2), W + 5) };
        let o = &mut tmp[y * 16..y * 16 + W];
        for x in 0..W {
            o[x] =
                tap6(s[x] as i32, s[x + 1] as i32, s[x + 2] as i32, s[x + 3] as i32, s[x + 4] as i32, s[x + 5] as i32)
                    as i16;
        }
    }
    for y in 0..W {
        let t = &tmp[y * 16..];
        let o = &mut out[y * 16..y * 16 + W];
        for x in 0..W {
            let v = tap6(
                t[x] as i32,
                t[16 + x] as i32,
                t[32 + x] as i32,
                t[48 + x] as i32,
                t[64 + x] as i32,
                t[80 + x] as i32,
            );
            o[x] = clip8((v + 512) >> 10);
        }
    }
}

/// `dst = a`, or the rounded average of `dst` and `a` when `AVG`.
#[inline(always)]
unsafe fn store1<const W: usize, const AVG: bool>(dst: *mut u8, stride: isize, a: *const u8, a_stride: isize) {
    for y in 0..W as isize {
        // SAFETY: both blocks are valid for W x W samples.
        unsafe {
            let d = std::slice::from_raw_parts_mut(dst.offset(y * stride), W);
            let s = std::slice::from_raw_parts(a.offset(y * a_stride), W);
            if AVG {
                for x in 0..W {
                    d[x] = ((d[x] as u32 + s[x] as u32 + 1) >> 1) as u8;
                }
            } else {
                d.copy_from_slice(s);
            }
        }
    }
}

/// `dst = avg(a, b)`, optionally averaged again with `dst`.
#[inline(always)]
unsafe fn store2<const W: usize, const AVG: bool>(
    dst: *mut u8,
    stride: isize,
    a: *const u8,
    a_stride: isize,
    b: *const u8,
    b_stride: isize,
) {
    for y in 0..W as isize {
        // SAFETY: all three blocks are valid for W x W samples.
        unsafe {
            let d = std::slice::from_raw_parts_mut(dst.offset(y * stride), W);
            let s = std::slice::from_raw_parts(a.offset(y * a_stride), W);
            let t = std::slice::from_raw_parts(b.offset(y * b_stride), W);
            for x in 0..W {
                let v = (s[x] as u32 + t[x] as u32 + 1) >> 1;
                d[x] = if AVG { ((d[x] as u32 + v + 1) >> 1) as u8 } else { v as u8 };
            }
        }
    }
}

/// Reference quarter sample interpolation for position (`MX`, `MY`).
///
/// # Safety
/// `dst` must be valid for `W`x`W` samples; `src` for the block plus a margin of 2
/// samples left / top and 3 right / bottom.
pub unsafe fn qpel<const W: usize, const MX: usize, const MY: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
) {
    let mut t1 = [0u8; 256];
    let mut t2 = [0u8; 256];
    let (p1, p2) = (t1.as_ptr(), t2.as_ptr());
    // SAFETY: guaranteed by the caller; the temporaries hold 16x16 samples at stride 16.
    unsafe {
        match (MX, MY) {
            (0, 0) => store1::<W, AVG>(dst, stride, src, stride),
            (1, 0) | (2, 0) | (3, 0) => {
                hpel_h::<W>(&mut t1, src, stride);
                match MX {
                    1 => store2::<W, AVG>(dst, stride, src, stride, p1, 16),
                    2 => store1::<W, AVG>(dst, stride, p1, 16),
                    _ => store2::<W, AVG>(dst, stride, src.add(1), stride, p1, 16),
                }
            }
            (0, 1) | (0, 2) | (0, 3) => {
                hpel_v::<W>(&mut t1, src, stride);
                match MY {
                    1 => store2::<W, AVG>(dst, stride, src, stride, p1, 16),
                    2 => store1::<W, AVG>(dst, stride, p1, 16),
                    _ => store2::<W, AVG>(dst, stride, src.offset(stride), stride, p1, 16),
                }
            }
            (1, 1) | (3, 1) | (1, 3) | (3, 3) => {
                hpel_h::<W>(&mut t1, if MY == 3 { src.offset(stride) } else { src }, stride);
                hpel_v::<W>(&mut t2, if MX == 3 { src.add(1) } else { src }, stride);
                store2::<W, AVG>(dst, stride, p1, 16, p2, 16);
            }
            (2, 1) | (2, 3) => {
                hpel_h::<W>(&mut t1, if MY == 3 { src.offset(stride) } else { src }, stride);
                hpel_hv::<W>(&mut t2, src, stride);
                store2::<W, AVG>(dst, stride, p1, 16, p2, 16);
            }
            (1, 2) | (3, 2) => {
                hpel_v::<W>(&mut t1, if MX == 3 { src.add(1) } else { src }, stride);
                hpel_hv::<W>(&mut t2, src, stride);
                store2::<W, AVG>(dst, stride, p1, 16, p2, 16);
            }
            _ => {
                hpel_hv::<W>(&mut t1, src, stride);
                store1::<W, AVG>(dst, stride, p1, 16);
            }
        }
    }
}

/// [`idct4_add`] for a block stored transposed.
///
/// # Safety
/// As [`idct4_add`].
pub unsafe fn idct4_add_tr(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let b = &mut *(block as *mut [i16; 16]);
        for y in 0..4 {
            for x in 0..y {
                b.swap(4 * y + x, 4 * x + y);
            }
        }
        idct4_add(dst, stride, block)
    }
}

/// [`idct8_add`] for a block stored transposed.
///
/// # Safety
/// As [`idct8_add`].
pub unsafe fn idct8_add_tr(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let b = &mut *(block as *mut [i16; 64]);
        for y in 0..8 {
            for x in 0..y {
                b.swap(8 * y + x, 8 * x + y);
            }
        }
        idct8_add(dst, stride, block)
    }
}

/// Two square blocks of size `S` side by side (`WIDE`) or stacked.
///
/// # Safety
/// As [`qpel`] for the whole rectangle.
pub unsafe fn qpel_rect<const S: usize, const WIDE: bool, const MX: usize, const MY: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
) {
    let step = if WIDE { S as isize } else { S as isize * stride };
    // SAFETY: guaranteed by the caller.
    unsafe {
        qpel::<S, MX, MY, AVG>(dst, src, stride);
        qpel::<S, MX, MY, AVG>(dst.offset(step), src.offset(step), stride);
    }
}

macro_rules! qpel_rect_table {
    ($s:literal, $wide:literal, $avg:literal) => {
        [
            qpel_rect::<$s, $wide, 0, 0, $avg> as QpelFn,
            qpel_rect::<$s, $wide, 1, 0, $avg>,
            qpel_rect::<$s, $wide, 2, 0, $avg>,
            qpel_rect::<$s, $wide, 3, 0, $avg>,
            qpel_rect::<$s, $wide, 0, 1, $avg>,
            qpel_rect::<$s, $wide, 1, 1, $avg>,
            qpel_rect::<$s, $wide, 2, 1, $avg>,
            qpel_rect::<$s, $wide, 3, 1, $avg>,
            qpel_rect::<$s, $wide, 0, 2, $avg>,
            qpel_rect::<$s, $wide, 1, 2, $avg>,
            qpel_rect::<$s, $wide, 2, 2, $avg>,
            qpel_rect::<$s, $wide, 3, 2, $avg>,
            qpel_rect::<$s, $wide, 0, 3, $avg>,
            qpel_rect::<$s, $wide, 1, 3, $avg>,
            qpel_rect::<$s, $wide, 2, 3, $avg>,
            qpel_rect::<$s, $wide, 3, 3, $avg>,
        ]
    };
}

macro_rules! qpel_table {
    ($w:literal, $avg:literal) => {
        [
            qpel::<$w, 0, 0, $avg> as QpelFn,
            qpel::<$w, 1, 0, $avg>,
            qpel::<$w, 2, 0, $avg>,
            qpel::<$w, 3, 0, $avg>,
            qpel::<$w, 0, 1, $avg>,
            qpel::<$w, 1, 1, $avg>,
            qpel::<$w, 2, 1, $avg>,
            qpel::<$w, 3, 1, $avg>,
            qpel::<$w, 0, 2, $avg>,
            qpel::<$w, 1, 2, $avg>,
            qpel::<$w, 2, 2, $avg>,
            qpel::<$w, 3, 2, $avg>,
            qpel::<$w, 0, 3, $avg>,
            qpel::<$w, 1, 3, $avg>,
            qpel::<$w, 2, 3, $avg>,
            qpel::<$w, 3, 3, $avg>,
        ]
    };
}

// ---------------------------------------------------------------------------------
// Chroma interpolation (clause 8.4.2.2.2)
// ---------------------------------------------------------------------------------

/// Reference bilinear chroma interpolation.
///
/// # Safety
/// `dst` must be valid for `W`x`h` samples, `src` for `(W + 1)`x`(h + 1)`.
pub unsafe fn chroma_mc<const W: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: i32,
    mx: i32,
    my: i32,
) {
    let (mx, my) = (mx as u32 & 7, my as u32 & 7);
    let a = (8 - mx) * (8 - my);
    let b = mx * (8 - my);
    let c = (8 - mx) * my;
    let d = mx * my;
    for y in 0..h as isize {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let o = std::slice::from_raw_parts_mut(dst.offset(y * stride), W);
            let v = if d != 0 {
                let s0 = std::slice::from_raw_parts(src.offset(y * stride), W + 1);
                let s1 = std::slice::from_raw_parts(src.offset((y + 1) * stride), W + 1);
                let mut v = [0u8; 8];
                for x in 0..W {
                    v[x] = ((a * s0[x] as u32 + b * s0[x + 1] as u32 + c * s1[x] as u32 + d * s1[x + 1] as u32 + 32)
                        >> 6) as u8;
                }
                v
            } else if b + c != 0 {
                let step = if c != 0 { stride } else { 1 };
                let e = b + c;
                let s0 = std::slice::from_raw_parts(src.offset(y * stride), W);
                let s1 = std::slice::from_raw_parts(src.offset(y * stride + step), W);
                let mut v = [0u8; 8];
                for x in 0..W {
                    v[x] = ((a * s0[x] as u32 + e * s1[x] as u32 + 32) >> 6) as u8;
                }
                v
            } else {
                let mut v = [0u8; 8];
                v[..W].copy_from_slice(std::slice::from_raw_parts(src.offset(y * stride), W));
                v
            };
            if AVG {
                for x in 0..W {
                    o[x] = ((o[x] as u32 + v[x] as u32 + 1) >> 1) as u8;
                }
            } else {
                o.copy_from_slice(&v[..W]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// Weighted prediction (clause 8.4.2.3)
// ---------------------------------------------------------------------------------

/// # Safety
/// `block` must be valid for `W`x`h` samples.
pub unsafe fn weight<const W: usize>(block: *mut u8, stride: isize, h: i32, log2_denom: i32, weight: i32, offset: i32) {
    let offset = (offset << log2_denom) + if log2_denom > 0 { 1 << (log2_denom - 1) } else { 0 };
    for y in 0..h as isize {
        // SAFETY: guaranteed by the caller.
        let row = unsafe { std::slice::from_raw_parts_mut(block.offset(y * stride), W) };
        for p in row {
            *p = clip8((*p as i32 * weight + offset) >> log2_denom);
        }
    }
}

/// # Safety
/// `dst` and `src` must be valid for `W`x`h` samples.
pub unsafe fn biweight<const W: usize>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    let offset = ((2 * offset) | 1) << log2_denom;
    for y in 0..h as isize {
        // SAFETY: guaranteed by the caller.
        let (d, s) = unsafe {
            (
                std::slice::from_raw_parts_mut(dst.offset(y * stride), W),
                std::slice::from_raw_parts(src.offset(y * stride), W),
            )
        };
        for x in 0..W {
            d[x] = clip8((d[x] as i32 * weightd + s[x] as i32 * weights + offset) >> (log2_denom + 1));
        }
    }
}

// ---------------------------------------------------------------------------------
// Deblocking filter (clause 8.7.2)
// ---------------------------------------------------------------------------------

/// `across`: step from q0 to q1 (and p0 to p1 backwards); `along`: step along the edge.
#[inline(always)]
unsafe fn loop_luma(pix: *mut u8, across: isize, along: isize, alpha: i32, beta: i32, tc0: *const i8) {
    for i in 0..4 {
        // SAFETY: `tc0` has 4 entries.
        let tc_orig = unsafe { *tc0.add(i) } as i32;
        if tc_orig < 0 {
            continue;
        }
        for k in 0..4 {
            // SAFETY: the caller guarantees 3 samples on each side of the 16 sample edge.
            unsafe {
                let p = pix.offset((i * 4 + k) as isize * along);
                let p0 = *p.offset(-across) as i32;
                let p1 = *p.offset(-2 * across) as i32;
                let p2 = *p.offset(-3 * across) as i32;
                let q0 = *p as i32;
                let q1 = *p.offset(across) as i32;
                let q2 = *p.offset(2 * across) as i32;
                if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
                    let mut tc = tc_orig;
                    if (p2 - p0).abs() < beta {
                        if tc_orig != 0 {
                            *p.offset(-2 * across) =
                                (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1).clamp(-tc_orig, tc_orig)) as u8;
                        }
                        tc += 1;
                    }
                    if (q2 - q0).abs() < beta {
                        if tc_orig != 0 {
                            *p.offset(across) =
                                (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1).clamp(-tc_orig, tc_orig)) as u8;
                        }
                        tc += 1;
                    }
                    let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                    *p.offset(-across) = clip8(p0 + delta);
                    *p = clip8(q0 - delta);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn loop_luma_intra(pix: *mut u8, across: isize, along: isize, alpha: i32, beta: i32) {
    for k in 0..16 {
        // SAFETY: the caller guarantees 4 samples on each side of the 16 sample edge.
        unsafe {
            let p = pix.offset(k * along);
            let p0 = *p.offset(-across) as i32;
            let p1 = *p.offset(-2 * across) as i32;
            let p2 = *p.offset(-3 * across) as i32;
            let q0 = *p as i32;
            let q1 = *p.offset(across) as i32;
            let q2 = *p.offset(2 * across) as i32;
            if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
                if (p0 - q0).abs() < (alpha >> 2) + 2 {
                    if (p2 - p0).abs() < beta {
                        let p3 = *p.offset(-4 * across) as i32;
                        *p.offset(-across) = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
                        *p.offset(-2 * across) = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
                        *p.offset(-3 * across) = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
                    } else {
                        *p.offset(-across) = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                    }
                    if (q2 - q0).abs() < beta {
                        let q3 = *p.offset(3 * across) as i32;
                        *p = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
                        *p.offset(across) = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
                        *p.offset(2 * across) = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
                    } else {
                        *p = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
                    }
                } else {
                    *p.offset(-across) = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                    *p = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn loop_chroma(pix: *mut u8, across: isize, along: isize, alpha: i32, beta: i32, tc0: *const i8) {
    for i in 0..4 {
        // SAFETY: `tc0` has 4 entries.
        let tc = unsafe { *tc0.add(i) } as i32 + 1;
        if tc <= 0 {
            continue;
        }
        for k in 0..2 {
            // SAFETY: the caller guarantees 2 samples on each side of the 8 sample edge.
            unsafe {
                let p = pix.offset((i * 2 + k) as isize * along);
                let p0 = *p.offset(-across) as i32;
                let p1 = *p.offset(-2 * across) as i32;
                let q0 = *p as i32;
                let q1 = *p.offset(across) as i32;
                if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
                    let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                    *p.offset(-across) = clip8(p0 + delta);
                    *p = clip8(q0 - delta);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn loop_chroma_intra(pix: *mut u8, across: isize, along: isize, alpha: i32, beta: i32) {
    for k in 0..8 {
        // SAFETY: the caller guarantees 2 samples on each side of the 8 sample edge.
        unsafe {
            let p = pix.offset(k * along);
            let p0 = *p.offset(-across) as i32;
            let p1 = *p.offset(-2 * across) as i32;
            let q0 = *p as i32;
            let q1 = *p.offset(across) as i32;
            if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
                *p.offset(-across) = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                *p = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
        }
    }
}

/// # Safety
/// `pix` points at the first sample below a horizontal edge 16 samples wide with 3
/// valid rows above and below.
pub unsafe fn loop_luma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    // SAFETY: guaranteed by the caller.
    unsafe { loop_luma(pix, stride, 1, alpha, beta, tc0) }
}

/// # Safety
/// `pix` points at the first sample right of a vertical edge 16 samples tall with 3
/// valid columns on each side.
pub unsafe fn loop_luma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    // SAFETY: guaranteed by the caller.
    unsafe { loop_luma(pix, 1, stride, alpha, beta, tc0) }
}

/// # Safety
/// As [`loop_luma_v`] with 4 valid rows on each side.
pub unsafe fn loop_luma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    // SAFETY: guaranteed by the caller.
    unsafe { loop_luma_intra(pix, stride, 1, alpha, beta) }
}

/// # Safety
/// As [`loop_luma_h`] with 4 valid columns on each side.
pub unsafe fn loop_luma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    // SAFETY: guaranteed by the caller.
    unsafe { loop_luma_intra(pix, 1, stride, alpha, beta) }
}

/// # Safety
/// `pix` points at the first sample below a horizontal edge 8 samples wide with 2 valid
/// rows above and below.
pub unsafe fn loop_chroma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    // SAFETY: guaranteed by the caller.
    unsafe { loop_chroma(pix, stride, 1, alpha, beta, tc0) }
}

/// # Safety
/// `pix` points at the first sample right of a vertical edge 8 samples tall with 2 valid
/// columns on each side.
pub unsafe fn loop_chroma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    // SAFETY: guaranteed by the caller.
    unsafe { loop_chroma(pix, 1, stride, alpha, beta, tc0) }
}

/// Both chroma planes, horizontal edge.
///
/// # Safety
/// Both planes as for [`loop_chroma_v`].
pub unsafe fn loop_chroma_pair_v(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    // SAFETY: forwarded contract.
    unsafe {
        loop_chroma_v(cb, stride, alpha, beta, tc0);
        loop_chroma_v(cr, stride, alpha, beta, tc0);
    }
}

/// Both chroma planes, vertical edge.
///
/// # Safety
/// Both planes as for [`loop_chroma_h`].
pub unsafe fn loop_chroma_pair_h(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    // SAFETY: forwarded contract.
    unsafe {
        loop_chroma_h(cb, stride, alpha, beta, tc0);
        loop_chroma_h(cr, stride, alpha, beta, tc0);
    }
}

/// # Safety
/// As [`loop_chroma_v`].
pub unsafe fn loop_chroma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    // SAFETY: guaranteed by the caller.
    unsafe { loop_chroma_intra(pix, stride, 1, alpha, beta) }
}

/// # Safety
/// As [`loop_chroma_h`].
pub unsafe fn loop_chroma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    // SAFETY: guaranteed by the caller.
    unsafe { loop_chroma_intra(pix, 1, stride, alpha, beta) }
}

impl Dsp {
    /// The fastest kernels for the compilation target and the running CPU:
    /// `fffmpeg_h264dsp::Dsp::best()` (NEON on aarch64; AVX2, SSSE3 or SSE2 on x86-64, where
    /// `FFFMPEG_SIMD` caps the tier) plus this crate's DC transforms.
    pub fn best() -> Dsp {
        let k = fffmpeg_h264dsp::Dsp::best();
        Dsp {
            idct4_add: k.idct4_add,
            idct4_dc_add: k.idct4_dc_add,
            idct8_add: k.idct8_add,
            idct8_dc_add: k.idct8_dc_add,
            idct4_add_tr: k.idct4_add_tr,
            idct8_add_tr: k.idct8_add_tr,
            luma_dc_dequant_idct,
            chroma_dc_dequant_idct,
            put_qpel: k.put_qpel,
            avg_qpel: k.avg_qpel,
            put_qpel_rect: k.put_qpel_rect,
            avg_qpel_rect: k.avg_qpel_rect,
            put_chroma: k.put_chroma,
            avg_chroma: k.avg_chroma,
            weight: k.weight,
            biweight: k.biweight,
            loop_luma_v: k.loop_luma_v,
            loop_luma_h: k.loop_luma_h,
            loop_luma_intra_v: k.loop_luma_intra_v,
            loop_luma_intra_h: k.loop_luma_intra_h,
            loop_chroma_v: k.loop_chroma_v,
            loop_chroma_h: k.loop_chroma_h,
            loop_chroma_pair_v: k.loop_chroma_pair_v,
            loop_chroma_pair_h: k.loop_chroma_pair_h,
            loop_chroma_intra_v: k.loop_chroma_intra_v,
            loop_chroma_intra_h: k.loop_chroma_intra_h,
            bmi: have_bmi(),
        }
    }

    /// The portable reference kernels.
    pub fn scalar() -> Dsp {
        Dsp {
            idct4_add,
            idct4_dc_add,
            idct8_add,
            idct8_dc_add,
            idct4_add_tr,
            idct8_add_tr,
            luma_dc_dequant_idct,
            chroma_dc_dequant_idct,
            put_qpel: [qpel_table!(16, false), qpel_table!(8, false), qpel_table!(4, false)],
            avg_qpel: [qpel_table!(16, true), qpel_table!(8, true), qpel_table!(4, true)],
            put_qpel_rect: [
                qpel_rect_table!(8, true, false),
                qpel_rect_table!(8, false, false),
                qpel_rect_table!(4, true, false),
                qpel_rect_table!(4, false, false),
            ],
            avg_qpel_rect: [
                qpel_rect_table!(8, true, true),
                qpel_rect_table!(8, false, true),
                qpel_rect_table!(4, true, true),
                qpel_rect_table!(4, false, true),
            ],
            put_chroma: [chroma_mc::<8, false>, chroma_mc::<4, false>, chroma_mc::<2, false>],
            avg_chroma: [chroma_mc::<8, true>, chroma_mc::<4, true>, chroma_mc::<2, true>],
            weight: [weight::<16>, weight::<8>, weight::<4>, weight::<2>],
            biweight: [biweight::<16>, biweight::<8>, biweight::<4>, biweight::<2>],
            loop_luma_v,
            loop_luma_h,
            loop_luma_intra_v,
            loop_luma_intra_h,
            loop_chroma_v,
            loop_chroma_h,
            loop_chroma_pair_v,
            loop_chroma_pair_h,
            loop_chroma_intra_v,
            loop_chroma_intra_h,
            bmi: false,
        }
    }
}

/// BMI1, BMI2 and LZCNT are present and the AVX2 tier is allowed (`FFFMPEG_SIMD`).
fn have_bmi() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
