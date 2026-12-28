//! Portable reference kernels, written directly from the formulas of
//! ITU-T H.264 (8-bit, 4:2:0). Every other implementation in this crate is
//! tested against these functions.
//!
//! All intermediates are `i32`, so the functions are defined for every input
//! (arbitrary `i16` coefficients, arbitrary pixels).

use crate::{BiweightFn, ChromaFn, QpelFn, WeightFn};

#[inline(always)]
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline(always)]
fn fits16(v: i32) -> bool {
    (-32768..=32767).contains(&v)
}

// ---------------------------------------------------------------------------
// Inverse transforms (8.5.12 / 8.5.13)
// ---------------------------------------------------------------------------

/// One-dimensional 4-point inverse transform. Returns the outputs and
/// whether every intermediate fits in 16 bits.
#[inline(always)]
fn idct4_1d(d: [i32; 4]) -> ([i32; 4], bool) {
    let e0 = d[0] + d[2];
    let e1 = d[0] - d[2];
    let e2 = (d[1] >> 1) - d[3];
    let e3 = d[1] + (d[3] >> 1);
    let f = [e0 + e3, e1 + e2, e1 - e2, e0 - e3];
    let ok = [e0, e1, e2, e3, f[0], f[1], f[2], f[3]].iter().all(|&v| fits16(v));
    (f, ok)
}

/// Residual of the 4x4 inverse transform before the final `(x + 32) >> 6`,
/// plus the "all intermediates fit in i16" flag.
fn idct4_core(b: &[i16; 16]) -> ([i32; 16], bool) {
    let mut t = [0i32; 16];
    let mut ok = true;
    for i in 0..4 {
        let (f, o) = idct4_1d([b[i * 4] as i32, b[i * 4 + 1] as i32, b[i * 4 + 2] as i32, b[i * 4 + 3] as i32]);
        ok &= o;
        t[i * 4..i * 4 + 4].copy_from_slice(&f);
    }
    let mut r = [0i32; 16];
    for j in 0..4 {
        let (f, o) = idct4_1d([t[j], t[4 + j], t[8 + j], t[12 + j]]);
        ok &= o;
        for k in 0..4 {
            r[k * 4 + j] = f[k];
        }
    }
    (r, ok)
}

/// True when every intermediate of the 4x4 inverse transform of `block`
/// fits in 16 bits. The standard requires this of conformant streams; it is
/// the exact domain on which the 16-bit SIMD kernels match the reference.
pub fn idct4_fits_i16(block: &[i16; 16]) -> bool {
    idct4_core(block).1
}

/// 4x4 inverse transform of dequantised coefficients (raster order), result
/// `(x + 32) >> 6` added to `dst` with clipping. Zeroes the block.
///
/// # Safety
/// `dst` must be valid for 4 rows of 4 bytes at `stride`; `block` for 16 `i16`.
pub unsafe fn idct4_add(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = &mut *(block as *mut [i16; 16]);
    let (r, _) = idct4_core(b);
    for y in 0..4 {
        for x in 0..4 {
            let p = dst.offset(y as isize * stride + x as isize);
            *p = clip8(*p as i32 + ((r[y * 4 + x] + 32) >> 6));
        }
    }
    *b = [0; 16];
}

/// Same as [`idct4_add`] for a block stored transposed (`block[x * 4 + y]`
/// holds the coefficient of row `y`, column `x`).
///
/// # Safety
/// As [`idct4_add`].
pub unsafe fn idct4_add_tr(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = &mut *(block as *mut [i16; 16]);
    let mut t = [0i16; 16];
    for y in 0..4 {
        for x in 0..4 {
            t[y * 4 + x] = b[x * 4 + y];
        }
    }
    idct4_add(dst, stride, t.as_mut_ptr());
    *b = [0; 16];
}

/// [`idct4_add`] when only `block[0]` is non-zero.
///
/// # Safety
/// As [`idct4_add`].
pub unsafe fn idct4_dc_add(dst: *mut u8, stride: isize, block: *mut i16) {
    let dc = (*block as i32 + 32) >> 6;
    *block = 0;
    for y in 0..4 {
        for x in 0..4 {
            let p = dst.offset(y * stride + x);
            *p = clip8(*p as i32 + dc);
        }
    }
}

#[inline(always)]
fn idct8_1d(d: [i32; 8]) -> ([i32; 8], bool) {
    let e0 = d[0] + d[4];
    let e1 = -d[3] + d[5] - d[7] - (d[7] >> 1);
    let e2 = d[0] - d[4];
    let e3 = d[1] + d[7] - d[3] - (d[3] >> 1);
    let e4 = (d[2] >> 1) - d[6];
    let e5 = -d[1] + d[7] + d[5] + (d[5] >> 1);
    let e6 = d[2] + (d[6] >> 1);
    let e7 = d[3] + d[5] + d[1] + (d[1] >> 1);
    let f0 = e0 + e6;
    let f1 = e1 + (e7 >> 2);
    let f2 = e2 + e4;
    let f3 = e3 + (e5 >> 2);
    let f4 = e2 - e4;
    let f5 = (e3 >> 2) - e5;
    let f6 = e0 - e6;
    let f7 = e7 - (e1 >> 2);
    let g = [f0 + f7, f2 + f5, f4 + f3, f6 + f1, f6 - f1, f4 - f3, f2 - f5, f0 - f7];
    let ok =
        [e0, e1, e2, e3, e4, e5, e6, e7, f0, f1, f2, f3, f4, f5, f6, f7].iter().chain(g.iter()).all(|&v| fits16(v));
    (g, ok)
}

fn idct8_core(b: &[i16; 64]) -> ([i32; 64], bool) {
    let mut t = [0i32; 64];
    let mut ok = true;
    for i in 0..8 {
        let mut d = [0i32; 8];
        for k in 0..8 {
            d[k] = b[i * 8 + k] as i32;
        }
        let (g, o) = idct8_1d(d);
        ok &= o;
        t[i * 8..i * 8 + 8].copy_from_slice(&g);
    }
    let mut r = [0i32; 64];
    for j in 0..8 {
        let mut d = [0i32; 8];
        for k in 0..8 {
            d[k] = t[k * 8 + j];
        }
        let (g, o) = idct8_1d(d);
        ok &= o;
        for k in 0..8 {
            r[k * 8 + j] = g[k];
        }
    }
    (r, ok)
}

/// 8x8 counterpart of [`idct4_fits_i16`].
pub fn idct8_fits_i16(block: &[i16; 64]) -> bool {
    idct8_core(block).1
}

/// 8x8 inverse transform (High profile) of dequantised coefficients in
/// raster order, `(x + 32) >> 6` added to `dst` with clipping. Zeroes the block.
///
/// # Safety
/// `dst` must be valid for 8 rows of 8 bytes at `stride`; `block` for 64 `i16`.
pub unsafe fn idct8_add(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = &mut *(block as *mut [i16; 64]);
    let (r, _) = idct8_core(b);
    for y in 0..8 {
        for x in 0..8 {
            let p = dst.offset(y as isize * stride + x as isize);
            *p = clip8(*p as i32 + ((r[y * 8 + x] + 32) >> 6));
        }
    }
    *b = [0; 64];
}

/// Same as [`idct8_add`] for a block stored transposed (`block[x * 8 + y]`
/// holds the coefficient of row `y`, column `x`).
///
/// # Safety
/// As [`idct8_add`].
pub unsafe fn idct8_add_tr(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = &mut *(block as *mut [i16; 64]);
    let mut t = [0i16; 64];
    for y in 0..8 {
        for x in 0..8 {
            t[y * 8 + x] = b[x * 8 + y];
        }
    }
    idct8_add(dst, stride, t.as_mut_ptr());
    *b = [0; 64];
}

/// [`idct8_add`] when only `block[0]` is non-zero.
///
/// # Safety
/// As [`idct8_add`].
pub unsafe fn idct8_dc_add(dst: *mut u8, stride: isize, block: *mut i16) {
    let dc = (*block as i32 + 32) >> 6;
    *block = 0;
    for y in 0..8 {
        for x in 0..8 {
            let p = dst.offset(y * stride + x);
            *p = clip8(*p as i32 + dc);
        }
    }
}

// ---------------------------------------------------------------------------
// Luma quarter-sample interpolation (8.4.2.2.1)
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn px(src: *const u8, stride: isize, x: isize, y: isize) -> i32 {
    *src.offset(y * stride + x) as i32
}

#[inline(always)]
fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

/// Unrounded horizontal 6-tap value between (x, y) and (x + 1, y) ("b1").
#[inline(always)]
unsafe fn h_raw(s: *const u8, st: isize, x: isize, y: isize) -> i32 {
    tap6(
        px(s, st, x - 2, y),
        px(s, st, x - 1, y),
        px(s, st, x, y),
        px(s, st, x + 1, y),
        px(s, st, x + 2, y),
        px(s, st, x + 3, y),
    )
}

/// Unrounded vertical 6-tap value between (x, y) and (x, y + 1) ("h1").
#[inline(always)]
unsafe fn v_raw(s: *const u8, st: isize, x: isize, y: isize) -> i32 {
    tap6(
        px(s, st, x, y - 2),
        px(s, st, x, y - 1),
        px(s, st, x, y),
        px(s, st, x, y + 1),
        px(s, st, x, y + 2),
        px(s, st, x, y + 3),
    )
}

/// Half sample "b" (horizontal).
#[inline(always)]
unsafe fn half_h(s: *const u8, st: isize, x: isize, y: isize) -> i32 {
    ((h_raw(s, st, x, y) + 16) >> 5).clamp(0, 255)
}

/// Half sample "h" (vertical).
#[inline(always)]
unsafe fn half_v(s: *const u8, st: isize, x: isize, y: isize) -> i32 {
    ((v_raw(s, st, x, y) + 16) >> 5).clamp(0, 255)
}

/// Centre half sample "j", from the unrounded horizontal intermediates.
#[inline(always)]
unsafe fn half_c(s: *const u8, st: isize, x: isize, y: isize) -> i32 {
    let j1 = tap6(
        h_raw(s, st, x, y - 2),
        h_raw(s, st, x, y - 1),
        h_raw(s, st, x, y),
        h_raw(s, st, x, y + 1),
        h_raw(s, st, x, y + 2),
        h_raw(s, st, x, y + 3),
    );
    ((j1 + 512) >> 10).clamp(0, 255)
}

#[inline(always)]
fn avg2(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

/// Predicted luma sample at integer position (x, y) plus the quarter-sample
/// offset (mx, my). Sample names follow Figure 8-4 of the standard.
#[inline(always)]
unsafe fn qpel_sample(s: *const u8, st: isize, x: isize, y: isize, mx: usize, my: usize) -> u8 {
    let g = || px(s, st, x, y);
    let b = || half_h(s, st, x, y);
    let h = || half_v(s, st, x, y);
    let j = || half_c(s, st, x, y);
    let m = || half_v(s, st, x + 1, y);
    let sb = || half_h(s, st, x, y + 1);
    let v = match (mx, my) {
        (0, 0) => g(),
        (1, 0) => avg2(g(), b()),                 // a
        (2, 0) => b(),                            // b
        (3, 0) => avg2(px(s, st, x + 1, y), b()), // c
        (0, 1) => avg2(g(), h()),                 // d
        (1, 1) => avg2(b(), h()),                 // e
        (2, 1) => avg2(b(), j()),                 // f
        (3, 1) => avg2(b(), m()),                 // g
        (0, 2) => h(),                            // h
        (1, 2) => avg2(h(), j()),                 // i
        (2, 2) => j(),                            // j
        (3, 2) => avg2(j(), m()),                 // k
        (0, 3) => avg2(px(s, st, x, y + 1), h()), // n
        (1, 3) => avg2(h(), sb()),                // p
        (2, 3) => avg2(j(), sb()),                // q
        (3, 3) => avg2(m(), sb()),                // r
        _ => unreachable!(),
    };
    v as u8
}

/// Generic luma quarter-sample motion compensation of a `w`x`h` block.
/// With `avg` the prediction is rounding-averaged into `dst`.
///
/// # Safety
/// `dst` valid for the block; `src` readable for the block plus 2 samples
/// left/top and 3 right/bottom whenever the respective fraction is non-zero.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn qpel_mc(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
    avg: bool,
) {
    for y in 0..h as isize {
        for x in 0..w as isize {
            let v = qpel_sample(src, stride, x, y, mx, my) as i32;
            let d = dst.offset(y * stride + x);
            *d = if avg { avg2(*d as i32, v) as u8 } else { v as u8 };
        }
    }
}

unsafe fn qpel_entry<const W: usize, const H: usize, const POS: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
) {
    qpel_mc(dst, src, stride, W, H, POS & 3, POS >> 2, AVG)
}

macro_rules! qpel_row {
    ($w:literal, $h:literal, $avg:literal) => {
        [
            qpel_entry::<$w, $h, 0, $avg>,
            qpel_entry::<$w, $h, 1, $avg>,
            qpel_entry::<$w, $h, 2, $avg>,
            qpel_entry::<$w, $h, 3, $avg>,
            qpel_entry::<$w, $h, 4, $avg>,
            qpel_entry::<$w, $h, 5, $avg>,
            qpel_entry::<$w, $h, 6, $avg>,
            qpel_entry::<$w, $h, 7, $avg>,
            qpel_entry::<$w, $h, 8, $avg>,
            qpel_entry::<$w, $h, 9, $avg>,
            qpel_entry::<$w, $h, 10, $avg>,
            qpel_entry::<$w, $h, 11, $avg>,
            qpel_entry::<$w, $h, 12, $avg>,
            qpel_entry::<$w, $h, 13, $avg>,
            qpel_entry::<$w, $h, 14, $avg>,
            qpel_entry::<$w, $h, 15, $avg>,
        ]
    };
}

/// Square put tables: 16x16, 8x8, 4x4.
pub const PUT_QPEL: [[QpelFn; 16]; 3] = [qpel_row!(16, 16, false), qpel_row!(8, 8, false), qpel_row!(4, 4, false)];
/// Square avg tables: 16x16, 8x8, 4x4.
pub const AVG_QPEL: [[QpelFn; 16]; 3] = [qpel_row!(16, 16, true), qpel_row!(8, 8, true), qpel_row!(4, 4, true)];
/// Rectangular put tables: 16x8, 8x16, 8x4, 4x8 (width x height).
pub const PUT_QPEL_RECT: [[QpelFn; 16]; 4] =
    [qpel_row!(16, 8, false), qpel_row!(8, 16, false), qpel_row!(8, 4, false), qpel_row!(4, 8, false)];
/// Rectangular avg tables: 16x8, 8x16, 8x4, 4x8 (width x height).
pub const AVG_QPEL_RECT: [[QpelFn; 16]; 4] =
    [qpel_row!(16, 8, true), qpel_row!(8, 16, true), qpel_row!(8, 4, true), qpel_row!(4, 8, true)];

// ---------------------------------------------------------------------------
// Chroma eighth-sample interpolation (8.4.2.2.2)
// ---------------------------------------------------------------------------

/// Generic bilinear chroma motion compensation.
///
/// # Safety
/// `dst` valid for `w`x`h`; `src` readable for `w + (mx != 0)` columns and
/// `h + (my != 0)` rows.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn chroma_mc(dst: *mut u8, src: *const u8, stride: isize, w: usize, h: i32, mx: i32, my: i32, avg: bool) {
    debug_assert!((0..8).contains(&mx) && (0..8).contains(&my));
    let a = (8 - mx) * (8 - my);
    let b = mx * (8 - my);
    let c = (8 - mx) * my;
    let d = mx * my;
    for y in 0..h as isize {
        for x in 0..w as isize {
            let s = src.offset(y * stride + x);
            // Terms with a zero weight are not read.
            let mut v = a * (*s as i32);
            if b != 0 {
                v += b * (*s.add(1) as i32);
            }
            if c != 0 {
                v += c * (*s.offset(stride) as i32);
            }
            if d != 0 {
                v += d * (*s.offset(stride + 1) as i32);
            }
            let v = (v + 32) >> 6;
            let o = dst.offset(y * stride + x);
            *o = if avg { avg2(*o as i32, v) as u8 } else { v as u8 };
        }
    }
}

unsafe fn chroma_entry<const W: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: i32,
    mx: i32,
    my: i32,
) {
    chroma_mc(dst, src, stride, W, h, mx, my, AVG)
}

/// Chroma put: widths 8, 4, 2.
pub const PUT_CHROMA: [ChromaFn; 3] = [chroma_entry::<8, false>, chroma_entry::<4, false>, chroma_entry::<2, false>];
/// Chroma avg: widths 8, 4, 2.
pub const AVG_CHROMA: [ChromaFn; 3] = [chroma_entry::<8, true>, chroma_entry::<4, true>, chroma_entry::<2, true>];

// ---------------------------------------------------------------------------
// Weighted prediction (8.4.2.3)
// ---------------------------------------------------------------------------

/// Explicit single-list weighting, in place.
///
/// # Safety
/// `block` valid for `w`x`h`.
#[inline(always)]
pub unsafe fn weight_mc(block: *mut u8, stride: isize, w: usize, h: i32, log2_denom: i32, weight: i32, offset: i32) {
    for y in 0..h as isize {
        for x in 0..w as isize {
            let p = block.offset(y * stride + x);
            let v = *p as i32 * weight;
            let v = if log2_denom >= 1 { (v + (1 << (log2_denom - 1))) >> log2_denom } else { v };
            *p = clip8(v + offset);
        }
    }
}

/// Bi-predictive weighting: `dst = clip(((dst*wd + src*ws + 2^ld) >> (ld+1)) + offset)`.
///
/// # Safety
/// `dst` and `src` valid for `w`x`h`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn biweight_mc(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    w: usize,
    h: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    for y in 0..h as isize {
        for x in 0..w as isize {
            let d = dst.offset(y * stride + x);
            let s = *src.offset(y * stride + x) as i32;
            let v = (*d as i32 * weightd + s * weights + (1 << log2_denom)) >> (log2_denom + 1);
            *d = clip8(v + offset);
        }
    }
}

unsafe fn weight_entry<const W: usize>(
    block: *mut u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    weight_mc(block, stride, W, h, log2_denom, weight, offset)
}

#[allow(clippy::too_many_arguments)]
unsafe fn biweight_entry<const W: usize>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    biweight_mc(dst, src, stride, W, h, log2_denom, weightd, weights, offset)
}

/// Explicit weighting: widths 16, 8, 4, 2.
pub const WEIGHT: [WeightFn; 4] = [weight_entry::<16>, weight_entry::<8>, weight_entry::<4>, weight_entry::<2>];
/// Bi-predictive weighting: widths 16, 8, 4, 2.
pub const BIWEIGHT: [BiweightFn; 4] =
    [biweight_entry::<16>, biweight_entry::<8>, biweight_entry::<4>, biweight_entry::<2>];

// ---------------------------------------------------------------------------
// Deblocking (8.7.2)
// ---------------------------------------------------------------------------

/// bS < 4 luma filter. `xs` steps across the edge, `ys` along it.
#[inline(always)]
unsafe fn loop_luma(pix: *mut u8, xs: isize, ys: isize, alpha: i32, beta: i32, tc0: *const i8) {
    for i in 0..16isize {
        let tc0 = *tc0.offset(i >> 2) as i32;
        if tc0 < 0 {
            continue;
        }
        let p = pix.offset(i * ys);
        let p0 = *p.offset(-xs) as i32;
        let p1 = *p.offset(-2 * xs) as i32;
        let p2 = *p.offset(-3 * xs) as i32;
        let q0 = *p as i32;
        let q1 = *p.offset(xs) as i32;
        let q2 = *p.offset(2 * xs) as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let mut tc = tc0;
            if (p2 - p0).abs() < beta {
                let d = ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0);
                *p.offset(-2 * xs) = (p1 + d) as u8;
                tc += 1;
            }
            if (q2 - q0).abs() < beta {
                let d = ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0);
                *p.offset(xs) = (q1 + d) as u8;
                tc += 1;
            }
            let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            *p.offset(-xs) = clip8(p0 + delta);
            *p = clip8(q0 - delta);
        }
    }
}

/// bS == 4 luma filter.
#[inline(always)]
unsafe fn loop_luma_intra(pix: *mut u8, xs: isize, ys: isize, alpha: i32, beta: i32) {
    for i in 0..16isize {
        let p = pix.offset(i * ys);
        let p0 = *p.offset(-xs) as i32;
        let p1 = *p.offset(-2 * xs) as i32;
        let p2 = *p.offset(-3 * xs) as i32;
        let q0 = *p as i32;
        let q1 = *p.offset(xs) as i32;
        let q2 = *p.offset(2 * xs) as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let small = (p0 - q0).abs() < (alpha >> 2) + 2;
            if small && (p2 - p0).abs() < beta {
                let p3 = *p.offset(-4 * xs) as i32;
                *p.offset(-xs) = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
                *p.offset(-2 * xs) = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
                *p.offset(-3 * xs) = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
            } else {
                *p.offset(-xs) = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            }
            if small && (q2 - q0).abs() < beta {
                let q3 = *p.offset(3 * xs) as i32;
                *p = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
                *p.offset(xs) = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
                *p.offset(2 * xs) = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
            } else {
                *p = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
        }
    }
}

/// bS < 4 chroma filter (8 samples, one `tc0` entry per 2 samples).
#[inline(always)]
unsafe fn loop_chroma(pix: *mut u8, xs: isize, ys: isize, alpha: i32, beta: i32, tc0: *const i8) {
    for i in 0..8isize {
        let tc0 = *tc0.offset(i >> 1) as i32;
        if tc0 < 0 {
            continue;
        }
        let tc = tc0 + 1;
        let p = pix.offset(i * ys);
        let p0 = *p.offset(-xs) as i32;
        let p1 = *p.offset(-2 * xs) as i32;
        let q0 = *p as i32;
        let q1 = *p.offset(xs) as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            *p.offset(-xs) = clip8(p0 + delta);
            *p = clip8(q0 - delta);
        }
    }
}

/// bS == 4 chroma filter.
#[inline(always)]
unsafe fn loop_chroma_intra(pix: *mut u8, xs: isize, ys: isize, alpha: i32, beta: i32) {
    for i in 0..8isize {
        let p = pix.offset(i * ys);
        let p0 = *p.offset(-xs) as i32;
        let p1 = *p.offset(-2 * xs) as i32;
        let q0 = *p as i32;
        let q1 = *p.offset(xs) as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            *p.offset(-xs) = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            *p = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

/// Luma, horizontal edge above `pix`, bS < 4. See [`crate::Dsp::loop_luma_v`].
///
/// # Safety
/// Rows `pix - 3*stride ..= pix + 2*stride` valid for 16 samples; `tc0` for 4.
pub unsafe fn loop_luma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    loop_luma(pix, stride, 1, alpha, beta, tc0)
}

/// Luma, vertical edge left of `pix`, bS < 4.
///
/// # Safety
/// Columns `pix - 3 ..= pix + 2` valid on 16 rows; `tc0` for 4.
pub unsafe fn loop_luma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    loop_luma(pix, 1, stride, alpha, beta, tc0)
}

/// Luma, horizontal edge above `pix`, bS == 4.
///
/// # Safety
/// Rows `pix - 4*stride ..= pix + 3*stride` valid for 16 samples.
pub unsafe fn loop_luma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    loop_luma_intra(pix, stride, 1, alpha, beta)
}

/// Luma, vertical edge left of `pix`, bS == 4.
///
/// # Safety
/// Columns `pix - 4 ..= pix + 3` valid on 16 rows.
pub unsafe fn loop_luma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    loop_luma_intra(pix, 1, stride, alpha, beta)
}

/// Chroma, horizontal edge above `pix`, bS < 4.
///
/// # Safety
/// Rows `pix - 2*stride ..= pix + stride` valid for 8 samples; `tc0` for 4.
pub unsafe fn loop_chroma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    loop_chroma(pix, stride, 1, alpha, beta, tc0)
}

/// Chroma, vertical edge left of `pix`, bS < 4.
///
/// # Safety
/// Columns `pix - 2 ..= pix + 1` valid on 8 rows; `tc0` for 4.
pub unsafe fn loop_chroma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    loop_chroma(pix, 1, stride, alpha, beta, tc0)
}

/// See [`crate::Dsp::loop_chroma_pair_v`].
///
/// # Safety
/// Both planes as for [`loop_chroma_v`].
pub unsafe fn loop_chroma_pair_v(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    loop_chroma_v(cb, stride, alpha, beta, tc0);
    loop_chroma_v(cr, stride, alpha, beta, tc0);
}

/// See [`crate::Dsp::loop_chroma_pair_h`].
///
/// # Safety
/// Both planes as for [`loop_chroma_h`].
pub unsafe fn loop_chroma_pair_h(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    loop_chroma_h(cb, stride, alpha, beta, tc0);
    loop_chroma_h(cr, stride, alpha, beta, tc0);
}

/// Chroma, horizontal edge above `pix`, bS == 4.
///
/// # Safety
/// Rows `pix - 2*stride ..= pix + stride` valid for 8 samples.
pub unsafe fn loop_chroma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    loop_chroma_intra(pix, stride, 1, alpha, beta)
}

/// Chroma, vertical edge left of `pix`, bS == 4.
///
/// # Safety
/// Columns `pix - 2 ..= pix + 1` valid on 8 rows.
pub unsafe fn loop_chroma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    loop_chroma_intra(pix, 1, stride, alpha, beta)
}
