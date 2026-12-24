//! Row kernels behind the 8-bit fast paths of [`super`].
//!
//! Every kernel exists twice: a portable scalar version, which defines the result,
//! and a NEON version (aarch64) that produces exactly the same bytes. The public
//! entry points run the vector code over as many whole blocks as fit and finish the
//! row with the scalar code, so callers never see a difference between the two.
//!
//! This is the only module of the crate that contains `unsafe` code. Each vector
//! kernel checks the slice lengths it is about to touch before its first load.
use crate::pixfmt::ColorInfo;

/// Byte positions of the components inside a packed 8-bit RGB pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RgbLayout {
    pub r: usize,
    pub g: usize,
    pub b: usize,
    pub a: Option<usize>,
    pub bpp: usize,
}

#[inline(always)]
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Fixed point (14 bit) YUV → RGB coefficients.
pub(super) struct Yuv2Rgb {
    yoff: i32,
    yk: i32,
    rv: i32,
    gu: i32,
    gv: i32,
    bu: i32,
    /// The coefficients fit the 16-bit lanes the vector kernel multiplies with.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    simd: bool,
}

impl Yuv2Rgb {
    pub(super) fn new(color: &ColorInfo) -> Yuv2Rgb {
        let (kr, kb) = color.matrix.coefficients();
        let kg = 1.0 - kr - kb;
        let (ys, cs, yoff): (f64, f64, i32) =
            if color.is_full() { (1.0, 1.0, 0) } else { (255.0 / 219.0, 255.0 / 224.0, 16) };
        let s: f64 = 16384.0;
        let mut k = Yuv2Rgb {
            yoff,
            yk: (ys * s).round() as i32,
            rv: (cs * 2.0 * (1.0 - kr) * s).round() as i32,
            gu: (cs * 2.0 * (1.0 - kb) * kb / kg * s).round() as i32,
            gv: (cs * 2.0 * (1.0 - kr) * kr / kg * s).round() as i32,
            bu: (cs * 2.0 * (1.0 - kb) * s).round() as i32,
            simd: false,
        };
        let i16_ok = |v: i32| (0..=i16::MAX as i32).contains(&v);
        k.simd = i16_ok(k.yk) && i16_ok(k.rv) && i16_ok(k.gu) && i16_ok(k.gv) && (0..=0xffff).contains(&k.bu);
        k
    }

    #[inline(always)]
    fn rgb(&self, y: u8, u: u8, v: u8) -> (u8, u8, u8) {
        let c = (y as i32 - self.yoff) * self.yk + 8192;
        let d = u as i32 - 128;
        let e = v as i32 - 128;
        (clip8((c + self.rv * e) >> 14), clip8((c - self.gu * d - self.gv * e) >> 14), clip8((c + self.bu * d) >> 14))
    }
}

/// Fixed point RGB → YUV coefficients: 15 bit, or 16-bit luma in [`Rgb2Yuv::luma_only`].
pub(super) struct Rgb2Yuv {
    yoff: i32,
    /// Fraction bits of the luma coefficients (15 or 16).
    yshift: i32,
    yr: i32,
    yg: i32,
    yb: i32,
    ur: i32,
    ug: i32,
    ub: i32,
    vr: i32,
    vg: i32,
    vb: i32,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    simd: bool,
}

impl Rgb2Yuv {
    pub(super) fn new(color: &ColorInfo) -> Rgb2Yuv {
        let (kr, kb) = color.matrix.coefficients();
        let kg = 1.0 - kr - kb;
        let (ys, cs, yoff) = if color.is_full() { (1.0, 1.0, 0) } else { (219.0 / 255.0, 224.0 / 255.0, 16) };
        let s = 32768.0;
        let f = |v: f64| (v * s).round() as i32;
        let mut k = Rgb2Yuv {
            yoff,
            yshift: 15,
            yr: f(kr * ys),
            yg: f(kg * ys),
            yb: f(kb * ys),
            ur: f(-kr / (2.0 * (1.0 - kb)) * cs),
            ug: f(-kg / (2.0 * (1.0 - kb)) * cs),
            ub: f(0.5 * cs),
            vr: f(0.5 * cs),
            vg: f(-kg / (2.0 * (1.0 - kr)) * cs),
            vb: f(-kb / (2.0 * (1.0 - kr)) * cs),
            simd: false,
        };
        let luma_ok = |v: i32| (0..=i16::MAX as i32).contains(&v);
        let chroma_ok = |v: i32| (i16::MIN as i32..=i16::MAX as i32).contains(&v);
        k.simd = luma_ok(k.yr)
            && luma_ok(k.yg)
            && luma_ok(k.yb)
            && [k.ur, k.ug, k.ub, k.vr, k.vg, k.vb].into_iter().all(chroma_ok);
        k
    }

    #[inline(always)]
    fn y(&self, r: i32, g: i32, b: i32) -> u8 {
        let round = 1 << (self.yshift - 1);
        clip8(((self.yr * r + self.yg * g + self.yb * b + round) >> self.yshift) + self.yoff)
    }

    /// Chroma of the mean of `n` pixels whose component sums are given. The sums
    /// are not rounded to a mean first: the result is the rounded value of the
    /// 15-bit matrix applied to the exact mean.
    #[inline(always)]
    fn uv(&self, sr: i32, sg: i32, sb: i32, n: i32) -> (u8, u8) {
        let scale = |dot: i32| {
            let c = if n & (n - 1) == 0 {
                (dot + (n << 14)) >> (15 + n.trailing_zeros())
            } else {
                (dot + (n << 14)).div_euclid(n << 15)
            };
            clip8(c + 128)
        };
        (scale(self.ur * sr + self.ug * sg + self.ub * sb), scale(self.vr * sr + self.vg * sg + self.vb * sb))
    }

    /// Coefficients for conversions whose whole output is luma (RGB → gray): 16
    /// fraction bits, and the rounding spread so that the three add up to the exact
    /// gain, which keeps gray input exactly gray.
    pub(super) fn luma_only(color: &ColorInfo) -> Rgb2Yuv {
        let mut k = Rgb2Yuv::new(color);
        let (kr, kb) = color.matrix.coefficients();
        let ys = if color.is_full() { 1.0 } else { 219.0 / 255.0 };
        let f = |v: f64| (v * 65536.0).round() as i32;
        k.yshift = 16;
        k.yr = f(kr * ys);
        k.yb = f(kb * ys);
        k.yg = f(ys) - k.yr - k.yb;
        k.simd &= [k.yr, k.yg, k.yb].into_iter().all(|v| (0..=0xffff).contains(&v));
        k
    }
}

// ---------------------------------------------------------------------------------
// YUV → RGB
// ---------------------------------------------------------------------------------

/// One row of planar YUV to packed RGB. `u` / `v` are subsampled by `1 << cw`
/// horizontally; the row is `y.len()` pixels wide.
pub(super) fn yuv_to_rgb_row(k: &Yuv2Rgb, y: &[u8], u: &[u8], v: &[u8], cw: usize, dst: &mut [u8], lay: RgbLayout) {
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if k.simd && cw <= 1 {
        done = neon::yuv_to_rgb_row(k, y, u, v, cw == 1, dst, lay);
    }
    yuv_to_rgb_row_scalar(k, y, u, v, cw, dst, lay, done);
}

/// Two rows that share one chroma row (vertically subsampled sources), `cw` being
/// 1. Same result as two [`yuv_to_rgb_row`] calls.
pub(super) fn yuv_to_rgb_row_pair(k: &Yuv2Rgb, y: [&[u8]; 2], u: &[u8], v: &[u8], dst: [&mut [u8]; 2], lay: RgbLayout) {
    let [dst0, dst1] = dst;
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if k.simd {
        done = neon::yuv_to_rgb_row_pair(k, y, u, v, [&mut *dst0, &mut *dst1], lay);
    }
    yuv_to_rgb_row_scalar(k, y[0], u, v, 1, dst0, lay, done);
    yuv_to_rgb_row_scalar(k, y[1], u, v, 1, dst1, lay, done);
}

/// Scalar reference of [`yuv_to_rgb_row`], starting at pixel `start`.
#[allow(clippy::too_many_arguments)]
pub(super) fn yuv_to_rgb_row_scalar(
    k: &Yuv2Rgb,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    cw: usize,
    dst: &mut [u8],
    lay: RgbLayout,
    start: usize,
) {
    let w = y.len();
    let bpp = lay.bpp;
    for (px, x) in dst[start * bpp..w * bpp].chunks_exact_mut(bpp).zip(start..) {
        let cx = x >> cw;
        let (r, g, b) = k.rgb(y[x], u[cx], v[cx]);
        px[lay.r] = r;
        px[lay.g] = g;
        px[lay.b] = b;
        if let Some(a) = lay.a {
            px[a] = 255;
        }
    }
}

// ---------------------------------------------------------------------------------
// RGB → YUV
// ---------------------------------------------------------------------------------

/// Luma of one packed RGB row; the row is `dst.len()` pixels wide.
pub(super) fn rgb_to_y_row(k: &Rgb2Yuv, src: &[u8], lay: RgbLayout, dst: &mut [u8]) {
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if k.simd {
        done = neon::rgb_to_y_row(k, src, lay, dst);
    }
    rgb_to_y_row_scalar(k, src, lay, dst, done);
}

/// Scalar reference of [`rgb_to_y_row`], starting at pixel `start`.
pub(super) fn rgb_to_y_row_scalar(k: &Rgb2Yuv, src: &[u8], lay: RgbLayout, dst: &mut [u8], start: usize) {
    let bpp = lay.bpp;
    let w = dst.len();
    for (px, yo) in src[start * bpp..w * bpp].chunks_exact(bpp).zip(dst[start..].iter_mut()) {
        *yo = k.y(px[lay.r] as i32, px[lay.g] as i32, px[lay.b] as i32);
    }
}

/// Chroma of one output row: every sample is computed from the mean of the
/// `(1 << cw) x rows.len()` block of RGB pixels it covers (clipped to `w`).
pub(super) fn rgb_to_uv_row(
    k: &Rgb2Yuv,
    rows: &[&[u8]],
    lay: RgbLayout,
    cw: usize,
    w: usize,
    u: &mut [u8],
    v: &mut [u8],
) {
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if k.simd && cw <= 1 && rows.len() <= 2 {
        done = neon::rgb_to_uv_row(k, rows, lay, cw == 1, w, u, v);
    }
    rgb_to_uv_row_scalar(k, rows, lay, cw, w, u, v, done);
}

/// Scalar reference of [`rgb_to_uv_row`], starting at chroma sample `start`.
#[allow(clippy::too_many_arguments)]
pub(super) fn rgb_to_uv_row_scalar(
    k: &Rgb2Yuv,
    rows: &[&[u8]],
    lay: RgbLayout,
    cw: usize,
    w: usize,
    u: &mut [u8],
    v: &mut [u8],
    start: usize,
) {
    let bpp = lay.bpp;
    let bw = 1usize << cw;
    let cwidth = (w + bw - 1) >> cw;
    for cx in start..cwidth {
        let x0 = cx << cw;
        let x1 = (x0 + bw).min(w);
        let (mut sr, mut sg, mut sb) = (0i32, 0i32, 0i32);
        for row in rows {
            for px in row[x0 * bpp..x1 * bpp].chunks_exact(bpp) {
                sr += px[lay.r] as i32;
                sg += px[lay.g] as i32;
                sb += px[lay.b] as i32;
            }
        }
        let (uu, vv) = k.uv(sr, sg, sb, ((x1 - x0) * rows.len()) as i32);
        u[cx] = uu;
        v[cx] = vv;
    }
}

// ---------------------------------------------------------------------------------
// Plane helpers
// ---------------------------------------------------------------------------------

/// `dst[i]` = rounded average of `src[2i]`, `src[2i + 1]` over one or two rows
/// (the last sample of an odd-width row averages what exists).
pub(super) fn halve_row(rows: &[&[u8]], w: usize, dst: &mut [u8]) {
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if rows.len() <= 2 {
        done = neon::halve_row(rows, w, dst);
    }
    halve_row_scalar(rows, w, dst, done);
}

/// Scalar reference of [`halve_row`], starting at output sample `start`.
pub(super) fn halve_row_scalar(rows: &[&[u8]], w: usize, dst: &mut [u8], start: usize) {
    let full = w / 2;
    match rows {
        [a] => {
            for (d, s) in dst[start..full].iter_mut().zip(a[start * 2..full * 2].chunks_exact(2)) {
                *d = ((s[0] as u32 + s[1] as u32 + 1) >> 1) as u8;
            }
        }
        [a, b] => {
            let it = a[start * 2..full * 2].chunks_exact(2).zip(b[start * 2..full * 2].chunks_exact(2));
            for (d, (s, t)) in dst[start..full].iter_mut().zip(it) {
                *d = ((s[0] as u32 + s[1] as u32 + t[0] as u32 + t[1] as u32 + 2) >> 2) as u8;
            }
        }
        _ => {
            let n = (rows.len() * 2) as u32;
            for (i, d) in dst[start..full].iter_mut().enumerate() {
                let x = (start + i) * 2;
                let s: u32 = rows.iter().map(|r| r[x] as u32 + r[x + 1] as u32).sum();
                *d = ((s + n / 2) / n) as u8;
            }
        }
    }
    if w % 2 == 1 {
        let n = rows.len() as u32;
        let s: u32 = rows.iter().map(|r| r[w - 1] as u32).sum();
        dst[full] = ((s + n / 2) / n) as u8;
    }
}

/// `dst[i]` = rounded average of `a[i]` and `b[i]`.
pub(super) fn average_rows(a: &[u8], b: &[u8], dst: &mut [u8]) {
    for ((d, x), y) in dst.iter_mut().zip(a).zip(b) {
        *d = ((*x as u16 + *y as u16 + 1) >> 1) as u8;
    }
}

/// `dst[2i]` = `dst[2i + 1]` = `src[i]`; `dst` may have an odd length.
pub(super) fn double_row(src: &[u8], dst: &mut [u8]) {
    let last = dst.len() / 2;
    let mut pairs = dst.chunks_exact_mut(2);
    for (d, s) in (&mut pairs).zip(src) {
        d[0] = *s;
        d[1] = *s;
    }
    if let [d] = pairs.into_remainder() {
        *d = src[last];
    }
}

/// Split interleaved pairs: `a[i]` = `src[2i]`, `b[i]` = `src[2i + 1]`.
pub(super) fn deinterleave_row(src: &[u8], a: &mut [u8], b: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    let done = neon::deinterleave_row(src, a, b);
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    for ((s, x), y) in src[done * 2..].chunks_exact(2).zip(a[done..].iter_mut()).zip(b[done..].iter_mut()) {
        *x = s[0];
        *y = s[1];
    }
}

/// Interleave: `dst[2i]` = `a[i]`, `dst[2i + 1]` = `b[i]`.
pub(super) fn interleave_row(a: &[u8], b: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    let done = neon::interleave_row(a, b, dst);
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    for ((d, x), y) in dst[done * 2..].chunks_exact_mut(2).zip(&a[done..]).zip(&b[done..]) {
        d[0] = *x;
        d[1] = *y;
    }
}

/// Reorder the components of packed RGB pixels (a missing source alpha is opaque).
pub(super) fn shuffle_row(src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout) {
    #[cfg(target_arch = "aarch64")]
    let done = neon::shuffle_row(src, sl, dst, dl);
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    shuffle_row_scalar(src, sl, dst, dl, done);
}

/// Scalar reference of [`shuffle_row`], starting at pixel `start`.
pub(super) fn shuffle_row_scalar(src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout, start: usize) {
    for (s, d) in src[start * sl.bpp..].chunks_exact(sl.bpp).zip(dst[start * dl.bpp..].chunks_exact_mut(dl.bpp)) {
        d[dl.r] = s[sl.r];
        d[dl.g] = s[sl.g];
        d[dl.b] = s[sl.b];
        if let Some(a) = dl.a {
            d[a] = match sl.a {
                Some(i) => s[i],
                None => 255,
            };
        }
    }
}

/// `dst[i]` = `lut[src[i]]`.
pub(super) fn lut_row(lut: &[u8; 256], src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    let done = neon::lut_row(lut, src, dst);
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    for (d, s) in dst[done..].iter_mut().zip(&src[done..]) {
        *d = lut[*s as usize];
    }
}

/// Expand gray samples to packed RGB through `lut` (alpha, if any, is opaque).
pub(super) fn gray_to_rgb_row(lut: &[u8; 256], src: &[u8], dst: &mut [u8], lay: RgbLayout) {
    for (px, s) in dst.chunks_exact_mut(lay.bpp).zip(src) {
        let g = lut[*s as usize];
        px[lay.r] = g;
        px[lay.g] = g;
        px[lay.b] = g;
        if let Some(a) = lay.a {
            px[a] = 255;
        }
    }
}

// ---------------------------------------------------------------------------------
// NEON
// ---------------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Rgb2Yuv, RgbLayout, Yuv2Rgb};
    use core::arch::aarch64::*;

    /// Run `$f` monomorphised for the pixel layout; unknown layouts convert nothing
    /// (the caller's scalar loop then does the whole row).
    macro_rules! by_layout {
        ($lay:expr, $f:ident, [$($g:tt)*], ($($arg:expr),*)) => {
            match ($lay.bpp, $lay.r, $lay.g, $lay.b) {
                (3, 0, 1, 2) => $f::<$($g)* 3, 0, 1, 2>($($arg),*),
                (3, 2, 1, 0) => $f::<$($g)* 3, 2, 1, 0>($($arg),*),
                (4, 0, 1, 2) => $f::<$($g)* 4, 0, 1, 2>($($arg),*),
                (4, 2, 1, 0) => $f::<$($g)* 4, 2, 1, 0>($($arg),*),
                (4, 1, 2, 3) => $f::<$($g)* 4, 1, 2, 3>($($arg),*),
                (4, 3, 2, 1) => $f::<$($g)* 4, 3, 2, 1>($($arg),*),
                _ => 0,
            }
        };
    }

    /// Load 16 packed pixels and return their (R, G, B) planes.
    ///
    /// # Safety
    /// `p` must be readable for `16 * BPP` bytes.
    #[inline(always)]
    unsafe fn load_rgb<const BPP: usize, const R: usize, const G: usize, const B: usize>(
        p: *const u8,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t) {
        if BPP == 3 {
            let v = vld3q_u8(p);
            let c = [v.0, v.1, v.2];
            (c[R], c[G], c[B])
        } else {
            let v = vld4q_u8(p);
            let c = [v.0, v.1, v.2, v.3];
            (c[R], c[G], c[B])
        }
    }

    // ---- YUV → RGB ----

    pub(super) fn yuv_to_rgb_row(
        k: &Yuv2Rgb,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        hsub: bool,
        dst: &mut [u8],
        lay: RgbLayout,
    ) -> usize {
        if lay.a != if lay.bpp == 4 { Some(6 - lay.r - lay.g - lay.b) } else { None } {
            return 0;
        }
        if hsub {
            by_layout!(lay, yuv_to_rgb, [true,], (k, y, u, v, dst))
        } else {
            by_layout!(lay, yuv_to_rgb, [false,], (k, y, u, v, dst))
        }
    }

    /// Chroma contributions to R, G and B for 8 samples, as two halves each.
    #[derive(Clone, Copy)]
    struct Terms {
        r: [int32x4_t; 2],
        g: [int32x4_t; 2],
        b: [int32x4_t; 2],
    }

    struct YuvConsts {
        yk: uint16x8_t,
        bias: uint32x4_t,
        rv: int16x8_t,
        ngu: int16x8_t,
        ngv: int16x8_t,
        bu_lo: int16x8_t,
    }

    impl YuvConsts {
        #[inline(always)]
        unsafe fn new(k: &Yuv2Rgb) -> YuvConsts {
            YuvConsts {
                yk: vdupq_n_u16(k.yk as u16),
                // (y - yoff) * yk + 8192 = y * yk + bias, in wrapping 32-bit arithmetic
                bias: vdupq_n_u32((8192 - k.yoff * k.yk) as u32),
                rv: vdupq_n_s16(k.rv as i16),
                ngu: vdupq_n_s16(-k.gu as i16),
                ngv: vdupq_n_s16(-k.gv as i16),
                bu_lo: vdupq_n_s16((k.bu - 32768) as i16),
            }
        }

        /// `(y - yoff) * yk + 8192` for 8 luma samples held in 16-bit lanes.
        #[inline(always)]
        unsafe fn luma(&self, y: uint16x8_t) -> [int32x4_t; 2] {
            [
                vreinterpretq_s32_u32(vmlal_u16(self.bias, vget_low_u16(y), vget_low_u16(self.yk))),
                vreinterpretq_s32_u32(vmlal_high_u16(self.bias, y, self.yk)),
            ]
        }

        /// Chroma terms of 8 samples; `d` = U - 128, `e` = V - 128.
        #[inline(always)]
        unsafe fn chroma(&self, d: int16x8_t, e: int16x8_t) -> Terms {
            let (dl, el) = (vget_low_s16(d), vget_low_s16(e));
            Terms {
                r: [vmull_s16(el, vget_low_s16(self.rv)), vmull_high_s16(e, self.rv)],
                g: [
                    vmlal_s16(vmull_s16(dl, vget_low_s16(self.ngu)), el, vget_low_s16(self.ngv)),
                    vmlal_high_s16(vmull_high_s16(d, self.ngu), e, self.ngv),
                ],
                // bu may exceed i16: bu * d = (bu - 32768) * d + (d << 15)
                b: [
                    vmlal_s16(vshll_n_s16::<15>(dl), dl, vget_low_s16(self.bu_lo)),
                    vmlal_high_s16(vshll_high_n_s16::<15>(d), d, self.bu_lo),
                ],
            }
        }
    }

    /// `clip8((luma + term) >> 14)` for the 8 even and the 8 odd pixels, re-interleaved.
    #[inline(always)]
    unsafe fn finish(ce: [int32x4_t; 2], co: [int32x4_t; 2], te: [int32x4_t; 2], to: [int32x4_t; 2]) -> uint8x16_t {
        let e = vqshrun_high_n_s32::<14>(vqshrun_n_s32::<14>(vaddq_s32(ce[0], te[0])), vaddq_s32(ce[1], te[1]));
        let o = vqshrun_high_n_s32::<14>(vqshrun_n_s32::<14>(vaddq_s32(co[0], to[0])), vaddq_s32(co[1], to[1]));
        let (e, o) = (vqmovn_u16(e), vqmovn_u16(o));
        vcombine_u8(vzip1_u8(e, o), vzip2_u8(e, o))
    }

    /// Convert 16 pixels whose luma is `yy` and store them at `p`.
    ///
    /// # Safety
    /// `p` must be writable for `16 * BPP` bytes.
    #[inline(always)]
    unsafe fn store16<const BPP: usize, const R: usize, const G: usize, const B: usize>(
        c: &YuvConsts,
        yy: uint8x16_t,
        te: &Terms,
        to: &Terms,
        p: *mut u8,
    ) {
        // even pixels in the low bytes of the 16-bit lanes, odd pixels in the high bytes
        let yy = vreinterpretq_u16_u8(yy);
        let ce = c.luma(vandq_u16(yy, vdupq_n_u16(0x00ff)));
        let co = c.luma(vshrq_n_u16::<8>(yy));
        let mut out = [vdupq_n_u8(255); 4];
        out[R] = finish(ce, co, te.r, to.r);
        out[G] = finish(ce, co, te.g, to.g);
        out[B] = finish(ce, co, te.b, to.b);
        if BPP == 3 {
            vst3q_u8(p, uint8x16x3_t(out[0], out[1], out[2]));
        } else {
            vst4q_u8(p, uint8x16x4_t(out[0], out[1], out[2], out[3]));
        }
    }

    fn yuv_to_rgb<const HSUB: bool, const BPP: usize, const R: usize, const G: usize, const B: usize>(
        k: &Yuv2Rgb,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        dst: &mut [u8],
    ) -> usize {
        let w = y.len();
        let cwidth = if HSUB { w.div_ceil(2) } else { w };
        assert!(dst.len() >= w * BPP && u.len() >= cwidth && v.len() >= cwidth);
        let mut x = 0;
        // SAFETY: each iteration reads y[x..x + 16], 8 (HSUB) or 16 chroma samples from
        // x / 2 or x, and writes dst[x * BPP..(x + 16) * BPP]; all inside the lengths
        // asserted above because x + 16 <= w.
        unsafe {
            let c = YuvConsts::new(k);
            let low_byte = vdupq_n_u16(0x00ff);
            let mid = vdupq_n_s16(128);
            while x + 16 <= w {
                let (te, to);
                if HSUB {
                    let d = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(u.as_ptr().add(x / 2)), vdup_n_u8(128)));
                    let e = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(v.as_ptr().add(x / 2)), vdup_n_u8(128)));
                    te = c.chroma(d, e);
                    to = te;
                } else {
                    let uu = vreinterpretq_u16_u8(vld1q_u8(u.as_ptr().add(x)));
                    let vv = vreinterpretq_u16_u8(vld1q_u8(v.as_ptr().add(x)));
                    let even = |s: uint16x8_t| vsubq_s16(vreinterpretq_s16_u16(vandq_u16(s, low_byte)), mid);
                    let odd = |s: uint16x8_t| vsubq_s16(vreinterpretq_s16_u16(vshrq_n_u16::<8>(s)), mid);
                    te = c.chroma(even(uu), even(vv));
                    to = c.chroma(odd(uu), odd(vv));
                }
                let yy = vld1q_u8(y.as_ptr().add(x));
                store16::<BPP, R, G, B>(&c, yy, &te, &to, dst.as_mut_ptr().add(x * BPP));
                x += 16;
            }
        }
        x
    }

    /// Two rows that share their chroma row (4:2:0): the chroma terms are computed once.
    fn yuv_to_rgb_pair<const BPP: usize, const R: usize, const G: usize, const B: usize>(
        k: &Yuv2Rgb,
        y: [&[u8]; 2],
        u: &[u8],
        v: &[u8],
        dst: [&mut [u8]; 2],
    ) -> usize {
        let w = y[0].len();
        let cwidth = w.div_ceil(2);
        assert!(y[1].len() == w && dst[0].len() >= w * BPP && dst[1].len() >= w * BPP);
        assert!(u.len() >= cwidth && v.len() >= cwidth);
        let mut x = 0;
        // SAFETY: each iteration reads 16 luma samples at x from both rows and 8 chroma
        // samples at x / 2, and writes 16 pixels at x to both destination rows; all
        // inside the lengths asserted above because x + 16 <= w.
        unsafe {
            let c = YuvConsts::new(k);
            while x + 16 <= w {
                let d = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(u.as_ptr().add(x / 2)), vdup_n_u8(128)));
                let e = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(v.as_ptr().add(x / 2)), vdup_n_u8(128)));
                let t = c.chroma(d, e);
                let y0 = vld1q_u8(y[0].as_ptr().add(x));
                let y1 = vld1q_u8(y[1].as_ptr().add(x));
                store16::<BPP, R, G, B>(&c, y0, &t, &t, dst[0].as_mut_ptr().add(x * BPP));
                store16::<BPP, R, G, B>(&c, y1, &t, &t, dst[1].as_mut_ptr().add(x * BPP));
                x += 16;
            }
        }
        x
    }

    pub(super) fn yuv_to_rgb_row_pair(
        k: &Yuv2Rgb,
        y: [&[u8]; 2],
        u: &[u8],
        v: &[u8],
        dst: [&mut [u8]; 2],
        lay: RgbLayout,
    ) -> usize {
        if lay.a != if lay.bpp == 4 { Some(6 - lay.r - lay.g - lay.b) } else { None } {
            return 0;
        }
        by_layout!(lay, yuv_to_rgb_pair, [], (k, y, u, v, dst))
    }

    // ---- RGB → YUV ----

    pub(super) fn rgb_to_y_row(k: &Rgb2Yuv, src: &[u8], lay: RgbLayout, dst: &mut [u8]) -> usize {
        if k.yshift == 16 {
            by_layout!(lay, rgb_to_y, [16,], (k, src, dst))
        } else {
            by_layout!(lay, rgb_to_y, [15,], (k, src, dst))
        }
    }

    fn rgb_to_y<const SHIFT: i32, const BPP: usize, const R: usize, const G: usize, const B: usize>(
        k: &Rgb2Yuv,
        src: &[u8],
        dst: &mut [u8],
    ) -> usize {
        let w = dst.len();
        assert!(src.len() >= w * BPP);
        let mut x = 0;
        // SAFETY: each iteration reads src[x * BPP..(x + 16) * BPP] and writes
        // dst[x..x + 16], inside the lengths asserted above because x + 16 <= w.
        unsafe {
            let (cr, cg, cb) = (vdupq_n_u16(k.yr as u16), vdupq_n_u16(k.yg as u16), vdupq_n_u16(k.yb as u16));
            let off = vdupq_n_u16(k.yoff as u16);
            let half = |r: uint8x8_t, g: uint8x8_t, b: uint8x8_t| -> uint8x8_t {
                let (r, g, b) = (vmovl_u8(r), vmovl_u8(g), vmovl_u8(b));
                let lo = vmull_u16(vget_low_u16(r), vget_low_u16(cr));
                let lo = vmlal_u16(lo, vget_low_u16(g), vget_low_u16(cg));
                let lo = vmlal_u16(lo, vget_low_u16(b), vget_low_u16(cb));
                let hi = vmlal_high_u16(vmlal_high_u16(vmull_high_u16(r, cr), g, cg), b, cb);
                let y = vrshrn_high_n_u32::<SHIFT>(vrshrn_n_u32::<SHIFT>(lo), hi);
                vqmovn_u16(vaddq_u16(y, off))
            };
            while x + 16 <= w {
                let (r, g, b) = load_rgb::<BPP, R, G, B>(src.as_ptr().add(x * BPP));
                let lo = half(vget_low_u8(r), vget_low_u8(g), vget_low_u8(b));
                let hi = half(vget_high_u8(r), vget_high_u8(g), vget_high_u8(b));
                vst1q_u8(dst.as_mut_ptr().add(x), vcombine_u8(lo, hi));
                x += 16;
            }
        }
        x
    }

    pub(super) fn rgb_to_uv_row(
        k: &Rgb2Yuv,
        rows: &[&[u8]],
        lay: RgbLayout,
        hsub: bool,
        w: usize,
        u: &mut [u8],
        v: &mut [u8],
    ) -> usize {
        let (row0, row1) = match rows {
            [a] => (*a, None),
            [a, b] => (*a, Some(*b)),
            _ => return 0,
        };
        if hsub {
            by_layout!(lay, rgb_to_uv, [true,], (k, row0, row1, w, u, v))
        } else {
            by_layout!(lay, rgb_to_uv, [false,], (k, row0, row1, w, u, v))
        }
    }

    struct UvConsts {
        ur: int16x8_t,
        ug: int16x8_t,
        ub: int16x8_t,
        vr: int16x8_t,
        vg: int16x8_t,
        vb: int16x8_t,
    }

    /// U and V of 8 blocks given their component sums; `shift` is minus (15 + log2 of
    /// the block size), the rounding right shift that also divides by the block size.
    #[inline(always)]
    unsafe fn uv8(
        c: &UvConsts,
        shift: int32x4_t,
        r: uint16x8_t,
        g: uint16x8_t,
        b: uint16x8_t,
    ) -> (uint8x8_t, uint8x8_t) {
        let (r, g, b) = (vreinterpretq_s16_u16(r), vreinterpretq_s16_u16(g), vreinterpretq_s16_u16(b));
        let (rl, gl, bl) = (vget_low_s16(r), vget_low_s16(g), vget_low_s16(b));
        let mid = vdupq_n_s16(128);
        let one = |kr: int16x8_t, kg: int16x8_t, kb: int16x8_t| -> uint8x8_t {
            let lo = vmlal_s16(vmlal_s16(vmull_s16(rl, vget_low_s16(kr)), gl, vget_low_s16(kg)), bl, vget_low_s16(kb));
            let hi = vmlal_high_s16(vmlal_high_s16(vmull_high_s16(r, kr), g, kg), b, kb);
            let s = vmovn_high_s32(vmovn_s32(vrshlq_s32(lo, shift)), vrshlq_s32(hi, shift));
            vqmovun_s16(vaddq_s16(s, mid))
        };
        (one(c.ur, c.ug, c.ub), one(c.vr, c.vg, c.vb))
    }

    #[allow(clippy::too_many_arguments)]
    fn rgb_to_uv<const HSUB: bool, const BPP: usize, const R: usize, const G: usize, const B: usize>(
        k: &Rgb2Yuv,
        row0: &[u8],
        row1: Option<&[u8]>,
        w: usize,
        u: &mut [u8],
        v: &mut [u8],
    ) -> usize {
        let cwidth = if HSUB { w.div_ceil(2) } else { w };
        assert!(row0.len() >= w * BPP && row1.is_none_or(|r| r.len() >= w * BPP));
        assert!(u.len() >= cwidth && v.len() >= cwidth);
        let mut x = 0;
        // SAFETY: each iteration reads 16 pixels at x from row0 (and row1) and writes
        // 8 (HSUB) or 16 samples at x / 2 or x to u and v; x + 16 <= w keeps all of it
        // inside the lengths asserted above.
        unsafe {
            let c = UvConsts {
                ur: vdupq_n_s16(k.ur as i16),
                ug: vdupq_n_s16(k.ug as i16),
                ub: vdupq_n_s16(k.ub as i16),
                vr: vdupq_n_s16(k.vr as i16),
                vg: vdupq_n_s16(k.vg as i16),
                vb: vdupq_n_s16(k.vb as i16),
            };
            let shift = vdupq_n_s32(-(15 + HSUB as i32 + row1.is_some() as i32));
            while x + 16 <= w {
                let (r0, g0, b0) = load_rgb::<BPP, R, G, B>(row0.as_ptr().add(x * BPP));
                if HSUB {
                    let (mut r, mut g, mut b) = (vpaddlq_u8(r0), vpaddlq_u8(g0), vpaddlq_u8(b0));
                    if let Some(row1) = row1 {
                        let (r1, g1, b1) = load_rgb::<BPP, R, G, B>(row1.as_ptr().add(x * BPP));
                        r = vpadalq_u8(r, r1);
                        g = vpadalq_u8(g, g1);
                        b = vpadalq_u8(b, b1);
                    }
                    let (uu, vv) = uv8(&c, shift, r, g, b);
                    vst1_u8(u.as_mut_ptr().add(x / 2), uu);
                    vst1_u8(v.as_mut_ptr().add(x / 2), vv);
                } else {
                    let (mut rl, mut gl, mut bl) =
                        (vmovl_u8(vget_low_u8(r0)), vmovl_u8(vget_low_u8(g0)), vmovl_u8(vget_low_u8(b0)));
                    let (mut rh, mut gh, mut bh) = (vmovl_high_u8(r0), vmovl_high_u8(g0), vmovl_high_u8(b0));
                    if let Some(row1) = row1 {
                        let (r1, g1, b1) = load_rgb::<BPP, R, G, B>(row1.as_ptr().add(x * BPP));
                        rl = vaddw_u8(rl, vget_low_u8(r1));
                        gl = vaddw_u8(gl, vget_low_u8(g1));
                        bl = vaddw_u8(bl, vget_low_u8(b1));
                        rh = vaddw_high_u8(rh, r1);
                        gh = vaddw_high_u8(gh, g1);
                        bh = vaddw_high_u8(bh, b1);
                    }
                    let (ul, vl) = uv8(&c, shift, rl, gl, bl);
                    let (uh, vh) = uv8(&c, shift, rh, gh, bh);
                    vst1q_u8(u.as_mut_ptr().add(x), vcombine_u8(ul, uh));
                    vst1q_u8(v.as_mut_ptr().add(x), vcombine_u8(vl, vh));
                }
                x += 16;
            }
        }
        if HSUB {
            x / 2
        } else {
            x
        }
    }

    // ---- plane helpers ----

    pub(super) fn halve_row(rows: &[&[u8]], w: usize, dst: &mut [u8]) -> usize {
        let (a, b) = match rows {
            [a] => (*a, None),
            [a, b] => (*a, Some(*b)),
            _ => return 0,
        };
        assert!(a.len() >= w && b.is_none_or(|r| r.len() >= w) && dst.len() >= w / 2);
        let mut x = 0;
        // SAFETY: each iteration reads 16 bytes at x from the source rows and writes 8
        // bytes at x / 2; x + 16 <= w keeps that inside the lengths asserted above.
        unsafe {
            while x + 16 <= w {
                let s = vpaddlq_u8(vld1q_u8(a.as_ptr().add(x)));
                let o = match b {
                    Some(b) => vrshrn_n_u16::<2>(vpadalq_u8(s, vld1q_u8(b.as_ptr().add(x)))),
                    None => vrshrn_n_u16::<1>(s),
                };
                vst1_u8(dst.as_mut_ptr().add(x / 2), o);
                x += 16;
            }
        }
        x / 2
    }

    pub(super) fn shuffle_row(src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout) -> usize {
        let ok = |l: RgbLayout| (l.bpp == 3 || l.bpp == 4) && l.r < l.bpp && l.g < l.bpp && l.b < l.bpp;
        if !ok(sl) || !ok(dl) || sl.a.is_some_and(|a| a >= sl.bpp) || dl.a.is_some_and(|a| a >= dl.bpp) {
            return 0;
        }
        let w = (src.len() / sl.bpp).min(dst.len() / dl.bpp);
        let mut x = 0;
        // SAFETY: reads 16 source pixels and writes 16 destination pixels at x with
        // x + 16 <= w, and w is bounded by both slice lengths.
        unsafe {
            let opaque = vdupq_n_u8(255);
            while x + 16 <= w {
                let p = src.as_ptr().add(x * sl.bpp);
                let c = if sl.bpp == 3 {
                    let v = vld3q_u8(p);
                    [v.0, v.1, v.2, opaque]
                } else {
                    let v = vld4q_u8(p);
                    [v.0, v.1, v.2, v.3]
                };
                let mut out = [opaque; 4];
                out[dl.r] = c[sl.r];
                out[dl.g] = c[sl.g];
                out[dl.b] = c[sl.b];
                if let Some(a) = dl.a {
                    out[a] = sl.a.map_or(opaque, |i| c[i]);
                }
                let q = dst.as_mut_ptr().add(x * dl.bpp);
                if dl.bpp == 3 {
                    vst3q_u8(q, uint8x16x3_t(out[0], out[1], out[2]));
                } else {
                    vst4q_u8(q, uint8x16x4_t(out[0], out[1], out[2], out[3]));
                }
                x += 16;
            }
        }
        x
    }

    pub(super) fn lut_row(lut: &[u8; 256], src: &[u8], dst: &mut [u8]) -> usize {
        let n = src.len().min(dst.len());
        let mut x = 0;
        // SAFETY: the four table loads read lut[0..256]; each iteration reads
        // src[x..x + 16] and writes dst[x..x + 16] with x + 16 <= n.
        unsafe {
            let t = [
                vld1q_u8_x4(lut.as_ptr()),
                vld1q_u8_x4(lut.as_ptr().add(64)),
                vld1q_u8_x4(lut.as_ptr().add(128)),
                vld1q_u8_x4(lut.as_ptr().add(192)),
            ];
            while x + 16 <= n {
                // an index outside a 64 entry table looks up 0, so the four results OR together
                let i = vld1q_u8(src.as_ptr().add(x));
                let a = vqtbl4q_u8(t[0], i);
                let b = vqtbl4q_u8(t[1], vsubq_u8(i, vdupq_n_u8(64)));
                let c = vqtbl4q_u8(t[2], vsubq_u8(i, vdupq_n_u8(128)));
                let d = vqtbl4q_u8(t[3], vsubq_u8(i, vdupq_n_u8(192)));
                vst1q_u8(dst.as_mut_ptr().add(x), vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)));
                x += 16;
            }
        }
        x
    }

    pub(super) fn deinterleave_row(src: &[u8], a: &mut [u8], b: &mut [u8]) -> usize {
        let n = a.len().min(b.len()).min(src.len() / 2);
        let mut x = 0;
        // SAFETY: reads src[2x..2x + 32] and writes a[x..x + 16], b[x..x + 16] with
        // x + 16 <= n, and n is bounded by all three lengths.
        unsafe {
            while x + 16 <= n {
                let v = vld2q_u8(src.as_ptr().add(2 * x));
                vst1q_u8(a.as_mut_ptr().add(x), v.0);
                vst1q_u8(b.as_mut_ptr().add(x), v.1);
                x += 16;
            }
        }
        x
    }

    pub(super) fn interleave_row(a: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
        let n = a.len().min(b.len()).min(dst.len() / 2);
        let mut x = 0;
        // SAFETY: reads a[x..x + 16], b[x..x + 16] and writes dst[2x..2x + 32] with
        // x + 16 <= n, and n is bounded by all three lengths.
        unsafe {
            while x + 16 <= n {
                let v = uint8x16x2_t(vld1q_u8(a.as_ptr().add(x)), vld1q_u8(b.as_ptr().add(x)));
                vst2q_u8(dst.as_mut_ptr().add(2 * x), v);
                x += 16;
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixfmt::{ColorMatrix, ColorRange};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Random bytes with long runs of the extremes mixed in, to hit every clip.
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            let mode = self.next() % 4;
            (0..n)
                .map(|_| {
                    let v = self.next();
                    match (mode, v >> 60) {
                        (1, 0..=7) => 255,
                        (2, 0..=7) => 0,
                        (3, 0..=5) => [0, 255, 16, 235, 240, 128][(v >> 56) as usize % 6],
                        _ => (v >> 24) as u8,
                    }
                })
                .collect()
        }
    }

    const LAYOUTS: [RgbLayout; 6] = [
        RgbLayout { r: 0, g: 1, b: 2, a: None, bpp: 3 },
        RgbLayout { r: 2, g: 1, b: 0, a: None, bpp: 3 },
        RgbLayout { r: 0, g: 1, b: 2, a: Some(3), bpp: 4 },
        RgbLayout { r: 2, g: 1, b: 0, a: Some(3), bpp: 4 },
        RgbLayout { r: 1, g: 2, b: 3, a: Some(0), bpp: 4 },
        RgbLayout { r: 3, g: 2, b: 1, a: Some(0), bpp: 4 },
    ];
    const WIDTHS: [usize; 16] = [1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 100, 129, 257];

    fn colors() -> Vec<ColorInfo> {
        let mut v = Vec::new();
        for matrix in [ColorMatrix::Bt601, ColorMatrix::Bt709, ColorMatrix::Bt2020] {
            for range in [ColorRange::Limited, ColorRange::Full] {
                v.push(ColorInfo { range, matrix, ..ColorInfo::UNSPECIFIED });
            }
        }
        v
    }

    #[test]
    fn coefficients_fit_the_vector_lanes() {
        for c in colors() {
            assert!(Yuv2Rgb::new(&c).simd, "{c:?}");
            assert!(Rgb2Yuv::new(&c).simd, "{c:?}");
            let k = Rgb2Yuv::luma_only(&c);
            assert!(k.simd, "{c:?}");
            // gray in, the same gray out (scaled to the range)
            for g in 0..=255 {
                let want = if c.is_full() { g } else { (g * 219 * 2 + 255) / 510 + 16 };
                assert_eq!(k.y(g, g, g) as i32, want, "{c:?} {g}");
            }
        }
    }

    #[test]
    fn yuv_to_rgb_matches_scalar() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for color in colors() {
            let k = Yuv2Rgb::new(&color);
            for lay in LAYOUTS {
                for &w in &WIDTHS {
                    for cw in 0..=2usize {
                        let cwidth = (w + (1 << cw) - 1) >> cw;
                        let (y, u, v) = (rng.bytes(w), rng.bytes(cwidth), rng.bytes(cwidth));
                        let mut fast = vec![7u8; w * lay.bpp];
                        let mut slow = vec![9u8; w * lay.bpp];
                        yuv_to_rgb_row(&k, &y, &u, &v, cw, &mut fast, lay);
                        yuv_to_rgb_row_scalar(&k, &y, &u, &v, cw, &mut slow, lay, 0);
                        assert_eq!(fast, slow, "{color:?} {lay:?} w={w} cw={cw}");
                    }
                }
            }
        }
    }

    #[test]
    fn yuv_to_rgb_row_pair_matches_scalar() {
        let mut rng = Rng(0x0bad_cafe_dead_beef);
        for color in colors() {
            let k = Yuv2Rgb::new(&color);
            for lay in LAYOUTS {
                for &w in &WIDTHS {
                    let (y0, y1) = (rng.bytes(w), rng.bytes(w));
                    let (u, v) = (rng.bytes(w.div_ceil(2)), rng.bytes(w.div_ceil(2)));
                    let (mut f0, mut f1) = (vec![7u8; w * lay.bpp], vec![7u8; w * lay.bpp]);
                    let (mut s0, mut s1) = (vec![9u8; w * lay.bpp], vec![9u8; w * lay.bpp]);
                    yuv_to_rgb_row_pair(&k, [&y0, &y1], &u, &v, [&mut f0, &mut f1], lay);
                    yuv_to_rgb_row_scalar(&k, &y0, &u, &v, 1, &mut s0, lay, 0);
                    yuv_to_rgb_row_scalar(&k, &y1, &u, &v, 1, &mut s1, lay, 0);
                    assert_eq!((f0, f1), (s0, s1), "{color:?} {lay:?} w={w}");
                }
            }
        }
    }

    #[test]
    fn rgb_to_yuv_matches_scalar() {
        let mut rng = Rng(0x0fed_cba9_8765_4321);
        for color in colors() {
            let k = Rgb2Yuv::new(&color);
            for lay in LAYOUTS {
                for &w in &WIDTHS {
                    let rows: Vec<Vec<u8>> = (0..4).map(|_| rng.bytes(w * lay.bpp)).collect();
                    let mut fast = vec![7u8; w];
                    let mut slow = vec![9u8; w];
                    for k in [&k, &Rgb2Yuv::luma_only(&color)] {
                        rgb_to_y_row(k, &rows[0], lay, &mut fast);
                        rgb_to_y_row_scalar(k, &rows[0], lay, &mut slow, 0);
                        assert_eq!(fast, slow, "luma {color:?} {lay:?} w={w} shift={}", k.yshift);
                    }
                    for cw in 0..=2usize {
                        for nrows in 1..=4usize {
                            let refs: Vec<&[u8]> = rows[..nrows].iter().map(|r| r.as_slice()).collect();
                            let cwidth = (w + (1 << cw) - 1) >> cw;
                            let (mut fu, mut fv) = (vec![7u8; cwidth], vec![7u8; cwidth]);
                            let (mut su, mut sv) = (vec![9u8; cwidth], vec![9u8; cwidth]);
                            rgb_to_uv_row(&k, &refs, lay, cw, w, &mut fu, &mut fv);
                            rgb_to_uv_row_scalar(&k, &refs, lay, cw, w, &mut su, &mut sv, 0);
                            assert_eq!((fu, fv), (su, sv), "chroma {color:?} {lay:?} w={w} cw={cw} rows={nrows}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn chroma_uses_the_exact_block_mean() {
        // BT.601 full range: V = 128 + 0.5 R - 0.4187 G - 0.0813 B.
        // The block mean is (130.5, 0, 0): V = 193.25 -> 193. Rounding the mean to
        // 131 first would give 193.5 -> 194.
        let k = Rgb2Yuv::new(&ColorInfo::full_range());
        let (row0, row1) = ([130u8, 0, 0, 131, 0, 0], [130u8, 0, 0, 131, 0, 0]);
        let (mut u, mut v) = ([0u8; 1], [0u8; 1]);
        rgb_to_uv_row(&k, &[&row0, &row1], LAYOUTS[0], 1, 2, &mut u, &mut v);
        assert_eq!(v[0], 193);
        // a uniform block is the single-pixel result, whatever its size
        for n in [1, 2, 3, 4, 6, 8, 12, 16] {
            assert_eq!(k.uv(200 * n, 17 * n, 99 * n, n), k.uv(200, 17, 99, 1), "n={n}");
        }
    }

    #[test]
    fn shuffle_matches_scalar() {
        let mut rng = Rng(0x7777_1111_2222_3333);
        for sl in LAYOUTS {
            for dl in LAYOUTS {
                for &w in &WIDTHS {
                    let src = rng.bytes(w * sl.bpp);
                    let (mut fast, mut slow) = (vec![7u8; w * dl.bpp], vec![9u8; w * dl.bpp]);
                    shuffle_row(&src, sl, &mut fast, dl);
                    shuffle_row_scalar(&src, sl, &mut slow, dl, 0);
                    assert_eq!(fast, slow, "{sl:?} -> {dl:?} w={w}");
                }
            }
        }
    }

    #[test]
    fn plane_helpers_match_scalar() {
        let mut rng = Rng(0x5555_aaaa_1234_4321);
        for &w in &WIDTHS {
            let rows: Vec<Vec<u8>> = (0..4).map(|_| rng.bytes(w)).collect();
            for nrows in 1..=4usize {
                let refs: Vec<&[u8]> = rows[..nrows].iter().map(|r| r.as_slice()).collect();
                let (mut fast, mut slow) = (vec![7u8; w.div_ceil(2)], vec![9u8; w.div_ceil(2)]);
                halve_row(&refs, w, &mut fast);
                halve_row_scalar(&refs, w, &mut slow, 0);
                assert_eq!(fast, slow, "halve w={w} rows={nrows}");
                for (i, got) in fast.iter().enumerate() {
                    let cols = if 2 * i + 1 < w { 2 } else { 1 };
                    let s: u32 =
                        refs.iter().map(|r| r[2 * i..2 * i + cols].iter().map(|v| *v as u32).sum::<u32>()).sum();
                    let n = (cols * nrows) as u32;
                    assert_eq!(*got as u32, (s + n / 2) / n, "halve value w={w} rows={nrows} i={i}");
                }
            }
            let mut inter = vec![0u8; 2 * w];
            interleave_row(&rows[0], &rows[1], &mut inter);
            for x in 0..w {
                assert_eq!((inter[2 * x], inter[2 * x + 1]), (rows[0][x], rows[1][x]));
            }
            let (mut a, mut b) = (vec![0u8; w], vec![0u8; w]);
            deinterleave_row(&inter, &mut a, &mut b);
            assert_eq!((&a, &b), (&rows[0], &rows[1]));
            let mut dbl = vec![0u8; 2 * w - 1];
            double_row(&rows[0], &mut dbl);
            for (x, d) in dbl.iter().enumerate() {
                assert_eq!(*d, rows[0][x / 2]);
            }
            let lut: [u8; 256] = std::array::from_fn(|i| (i as u8).wrapping_mul(167).wrapping_add(13));
            let mut mapped = vec![0u8; w];
            lut_row(&lut, &rows[2], &mut mapped);
            for x in 0..w {
                assert_eq!(mapped[x], lut[rows[2][x] as usize]);
            }
            let mut avg = vec![0u8; w];
            average_rows(&rows[0], &rows[1], &mut avg);
            for x in 0..w {
                assert_eq!(avg[x] as u32, (rows[0][x] as u32 + rows[1][x] as u32 + 1) / 2);
            }
        }
    }
}
