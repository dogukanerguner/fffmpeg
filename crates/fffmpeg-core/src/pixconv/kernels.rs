//! Row kernels behind the 8-bit fast paths of [`super`].
//!
//! Every kernel exists as a portable scalar version, which defines the result, and
//! as vector versions that produce exactly the same bytes: NEON on aarch64 (selected
//! at compile time) and SSE2 / SSSE3 / AVX2 on x86-64 (selected at run time through
//! [`crate::cpu::tier`]). The public entry points run the vector code over as many
//! whole blocks as fit and finish the row with the scalar code, so callers never see
//! a difference between them.
//!
//! This is the only module of the crate that contains `unsafe` code. Each vector
//! kernel checks the slice lengths it is about to touch before its first load.
use crate::cpu::Tier;
use crate::pixfmt::{ColorInfo, ColorMatrix};

/// The x86-64 tier the kernels of this process run with; a constant elsewhere (the
/// NEON kernels do not dispatch at run time).
#[inline(always)]
fn level() -> Tier {
    #[cfg(target_arch = "x86_64")]
    {
        crate::cpu::tier()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Tier::Scalar
    }
}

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

/// Which of swscale's 8-bit YUV → RGB conversions a [`Yuv2Rgb`] reproduces. ffmpeg's
/// automatically inserted scaler picks one from the picture's geometry, and each has
/// its own rounding; all three are reproduced bit for bit (the numbers were fitted to
/// the output of ffmpeg 8.1 for every (Y, U, V) triple).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum YuvModel {
    /// 16-bit vector arithmetic: `(((Y - o) * cy >> 12) + (chroma terms >> 12) + 1) >> 1`,
    /// every product truncated on its own. Horizontally subsampled chroma, a width
    /// that is a multiple of 16 and an even height.
    Arith,
    /// The table driven conversion: a luma index shifted by per-chroma offsets into one
    /// clipped ramp. Horizontally subsampled chroma, any other geometry.
    Table,
    /// Full chroma resolution (4:4:4 sources): one sum with 13 fraction bits, rounded
    /// once; sums of 512 and more wrap to zero.
    Full,
}

/// swscale's 16.16 limited-range chroma coefficients (V→R, U→B, U→G, V→G).
fn sws_coefficients(color: &ColorInfo) -> [i64; 4] {
    match color.matrix {
        ColorMatrix::Unspecified | ColorMatrix::Bt601 => [104_597, 132_201, 25_675, 53_279],
        ColorMatrix::Bt709 => [117_489, 138_438, 13_975, 34_925],
        ColorMatrix::Bt2020 => [110_013, 140_363, 12_277, 42_626],
    }
}

/// Fixed point YUV → RGB coefficients of one [`YuvModel`].
pub(super) struct Yuv2Rgb {
    pub(super) model: YuvModel,
    yoff: i32,
    /// 13 bit coefficients of `Arith` and `Full`; `gu` and `gv` are negative.
    cy: i32,
    rv: i32,
    gu: i32,
    gv: i32,
    bu: i32,
    /// `Table`: the 16.16 luma step, the rounding term of the ramp and the 16.16 index
    /// steps per chroma code (V→R, U→G, V→G, U→B).
    tcy: i32,
    tr: i32,
    tk: [i32; 4],
    /// The coefficients fit the 16-bit lanes the vector kernels multiply with.
    #[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
    simd: bool,
}

impl Yuv2Rgb {
    pub(super) fn new(color: &ColorInfo, model: YuvModel) -> Yuv2Rgb {
        let [mut crv, mut cbu, mut cgu, mut cgv] = sws_coefficients(color);
        let full = color.is_full();
        let (yoff, cy16): (i32, i64) = if full { (0, 65536) } else { (16, 65536 * 255 / 219) };
        if full {
            for c in [&mut crv, &mut cbu, &mut cgu, &mut cgv] {
                *c = *c * 224 / 255;
            }
        }
        // Index steps of the table conversion: truncating division, green negative.
        let step = |c: i64| ((c * 65536 + 32768) / cy16) as i32;
        let r13 = |c: i64| ((c + 4) >> 3) as i32;
        let mut k = Yuv2Rgb {
            model,
            yoff,
            cy: if full { 8192 } else { 9539 },
            rv: r13(crv),
            // the green coefficients are rounded as the negative numbers they are
            gu: r13(-cgu),
            gv: r13(-cgv),
            bu: r13(cbu),
            tcy: cy16 as i32,
            // The ramp is anchored on a whole index: 32768 for full range, and
            // 342 * cy - (384 + 16) * 65536 + 32768 for limited range.
            tr: if full { 32768 } else { 342 * cy16 as i32 - (400 << 16) + 32768 },
            tk: [step(crv), step(-cgu), step(-cgv), step(cbu)],
            simd: false,
        };
        let i16_ok = |v: i32| (0..=i16::MAX as i32).contains(&v);
        k.simd = match model {
            // `Full`: red and green must stay below the wrap, only blue is checked for it.
            YuvModel::Full => {
                [k.cy, k.rv, -k.gu, -k.gv, k.bu].into_iter().all(i16_ok)
                    && (255 - yoff) * k.cy + 127 * k.rv + 4096 < 1 << 22
            }
            YuvModel::Arith => [k.cy, k.rv, -k.gu, -k.gv, k.bu].into_iter().all(i16_ok),
            YuvModel::Table => {
                (65536..98304).contains(&k.tcy) && k.tk.into_iter().all(|v| (-131072..131072).contains(&v))
            }
        };
        k
    }

    /// Index offset of chroma code `c` for table step `i` (0..4).
    #[inline(always)]
    fn offset(&self, i: usize, c: i32) -> i32 {
        ((c * self.tk[i]) >> 16) - (self.tk[i] >> 9)
    }

    /// The clipped ramp of the table conversion at index `k`.
    #[inline(always)]
    fn ramp(&self, k: i32) -> u8 {
        clip8(((k - self.yoff) * self.tcy + self.tr) >> 16)
    }

    #[inline(always)]
    fn rgb(&self, y: u8, u: u8, v: u8) -> (u8, u8, u8) {
        let (y, u, v) = (y as i32, u as i32, v as i32);
        let (d, e) = (u - 128, v - 128);
        match self.model {
            YuvModel::Arith => {
                let a = ((y - self.yoff) * self.cy) >> 12;
                (
                    clip8((a + ((e * self.rv) >> 12) + 1) >> 1),
                    clip8((a + ((d * self.gu) >> 12) + ((e * self.gv) >> 12) + 1) >> 1),
                    clip8((a + ((d * self.bu) >> 12) + 1) >> 1),
                )
            }
            YuvModel::Table => (
                self.ramp(y + self.offset(0, v)),
                self.ramp(y + self.offset(1, u) + self.offset(2, v)),
                self.ramp(y + self.offset(3, u)),
            ),
            YuvModel::Full => {
                let a = (y - self.yoff) * self.cy + 4096;
                let out = |s: i32| if s >= 1 << 22 { 0 } else { clip8(s >> 13) };
                (out(a + e * self.rv), out(a + d * self.gu + e * self.gv), out(a + d * self.bu))
            }
        }
    }
}

/// What swscale adds to a 15-bit RGB → YUV dot product on top of half a unit: its
/// input stage rounds to 14 bits with it before the output stage rounds to 8, which
/// amounts to one rounding with `(1 << 14) + RGB_BIAS`.
const RGB_BIAS: i32 = 256;

/// swscale's RGB → full-range gray ([`Rgb2Yuv::luma_only`]): the 15-bit limited-range
/// dot product is brought to 14 bits (`GRAY_BIAS` holds the offset of 16 and the
/// rounding), and `(x * GRAY_MUL - GRAY_SUB) >> 21` expands that to 0..=255.
const GRAY_SHIFT: i32 = 9;
const GRAY_BIAS: i32 = (16 << 15) + RGB_BIAS;
const GRAY_MUL: i32 = 38156;
const GRAY_SUB: i32 = 38_035_712;

/// Fixed point RGB → YUV coefficients: 15 bit, or 16-bit luma in [`Rgb2Yuv::luma_only`].
///
/// The 15-bit BT.601 limited-range conversion is swscale's bit for bit: its
/// coefficients (from the rounded matrix 0.299 / 0.587 / 0.114, -0.169 / -0.331 / 0.5,
/// 0.5 / -0.419 / -0.081) and its rounding. Luma and 4:4:4 chroma therefore match
/// ffmpeg exactly; subsampled chroma is the mean of the block here, where swscale
/// filters vertically.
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
    #[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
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
        if !color.is_full() && matches!(color.matrix, ColorMatrix::Unspecified | ColorMatrix::Bt601) {
            (k.yr, k.yg, k.yb) = (8414, 16519, 3208);
            (k.ur, k.ug, k.ub) = (-4865, -9528, 14392);
            (k.vr, k.vg, k.vb) = (14392, -12061, -2332);
        }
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
        if self.yshift == GRAY_SHIFT {
            // 14-bit limited-range luma, then its expansion to full range
            let x = (self.yr * r + self.yg * g + self.yb * b + GRAY_BIAS) >> GRAY_SHIFT;
            return clip8((x * GRAY_MUL - GRAY_SUB) >> 21);
        }
        let round = (1 << (self.yshift - 1)) + if self.yshift == 15 { RGB_BIAS } else { 0 };
        clip8(((self.yr * r + self.yg * g + self.yb * b + round) >> self.yshift) + self.yoff)
    }

    /// Chroma of the mean of `n` pixels whose component sums are given. The sums
    /// are not rounded to a mean first: the result is the rounded value of the
    /// 15-bit matrix applied to the exact mean.
    #[inline(always)]
    fn uv(&self, sr: i32, sg: i32, sb: i32, n: i32) -> (u8, u8) {
        let scale = |dot: i32| {
            let c = if n & (n - 1) == 0 {
                (dot + n * ((1 << 14) + RGB_BIAS)) >> (15 + n.trailing_zeros())
            } else {
                (dot + n * ((1 << 14) + RGB_BIAS)).div_euclid(n << 15)
            };
            clip8(c + 128)
        };
        (scale(self.ur * sr + self.ug * sg + self.ub * sb), scale(self.vr * sr + self.vg * sg + self.vb * sb))
    }

    /// Coefficients for conversions whose whole output is luma (RGB → gray): 16
    /// fraction bits, and the rounding spread so that the three add up to the exact
    /// gain, which keeps gray input exactly gray.
    ///
    /// Full-range BT.601 gray is computed the way swscale does, bit for bit: the
    /// limited-range luma with 14 bits, then the expansion to full range.
    pub(super) fn luma_only(color: &ColorInfo) -> Rgb2Yuv {
        let mut k = Rgb2Yuv::new(color);
        if color.is_full() && matches!(color.matrix, ColorMatrix::Unspecified | ColorMatrix::Bt601) {
            (k.yr, k.yg, k.yb) = (8414, 16519, 3208);
            k.yshift = GRAY_SHIFT;
            k.yoff = 0;
            k.simd = true;
            return k;
        }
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
    yuv_to_rgb_row_at(level(), k, y, u, v, cw, dst, lay);
}

/// [`yuv_to_rgb_row`] on a given x86-64 tier (ignored on other targets).
#[inline]
#[allow(clippy::too_many_arguments)]
fn yuv_to_rgb_row_at(tier: Tier, k: &Yuv2Rgb, y: &[u8], u: &[u8], v: &[u8], cw: usize, dst: &mut [u8], lay: RgbLayout) {
    let _ = tier;
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if k.simd && cw <= 1 {
        done = neon::yuv_to_rgb_row(k, y, u, v, cw == 1, dst, lay);
    }
    #[cfg(target_arch = "x86_64")]
    if k.simd && cw <= 1 {
        done = x86::yuv_to_rgb_row(tier, k, y, u, v, cw == 1, dst, lay);
    }
    yuv_to_rgb_row_scalar(k, y, u, v, cw, dst, lay, done);
}

/// Two rows that share one chroma row (vertically subsampled sources), `cw` being
/// 1. Same result as two [`yuv_to_rgb_row`] calls.
pub(super) fn yuv_to_rgb_row_pair(k: &Yuv2Rgb, y: [&[u8]; 2], u: &[u8], v: &[u8], dst: [&mut [u8]; 2], lay: RgbLayout) {
    yuv_to_rgb_row_pair_at(level(), k, y, u, v, dst, lay);
}

/// [`yuv_to_rgb_row_pair`] on a given x86-64 tier (ignored on other targets).
#[inline]
fn yuv_to_rgb_row_pair_at(
    tier: Tier,
    k: &Yuv2Rgb,
    y: [&[u8]; 2],
    u: &[u8],
    v: &[u8],
    dst: [&mut [u8]; 2],
    lay: RgbLayout,
) {
    let _ = tier;
    let [dst0, dst1] = dst;
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if k.simd {
        done = neon::yuv_to_rgb_row_pair(k, y, u, v, [&mut *dst0, &mut *dst1], lay);
    }
    #[cfg(target_arch = "x86_64")]
    if k.simd {
        done = x86::yuv_to_rgb_row_pair(tier, k, y, u, v, [&mut *dst0, &mut *dst1], lay);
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
    rgb_to_y_row_at(level(), k, src, lay, dst);
}

/// [`rgb_to_y_row`] on a given x86-64 tier (ignored on other targets).
#[inline]
fn rgb_to_y_row_at(tier: Tier, k: &Rgb2Yuv, src: &[u8], lay: RgbLayout, dst: &mut [u8]) {
    let _ = tier;
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if k.simd {
        done = neon::rgb_to_y_row(k, src, lay, dst);
    }
    #[cfg(target_arch = "x86_64")]
    if k.simd {
        done = x86::rgb_to_y_row(tier, k, src, lay, dst);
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
    rgb_to_uv_row_at(level(), k, rows, lay, cw, w, u, v);
}

/// [`rgb_to_uv_row`] on a given x86-64 tier (ignored on other targets).
#[inline]
#[allow(clippy::too_many_arguments)]
fn rgb_to_uv_row_at(
    tier: Tier,
    k: &Rgb2Yuv,
    rows: &[&[u8]],
    lay: RgbLayout,
    cw: usize,
    w: usize,
    u: &mut [u8],
    v: &mut [u8],
) {
    let _ = tier;
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if k.simd && cw <= 1 && rows.len() <= 2 {
        done = neon::rgb_to_uv_row(k, rows, lay, cw == 1, w, u, v);
    }
    #[cfg(target_arch = "x86_64")]
    if k.simd && cw <= 1 && rows.len() <= 2 {
        done = x86::rgb_to_uv_row(tier, k, rows, lay, cw == 1, w, u, v);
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
    halve_row_at(level(), rows, w, dst);
}

/// [`halve_row`] on a given x86-64 tier (ignored on other targets).
#[inline]
fn halve_row_at(tier: Tier, rows: &[&[u8]], w: usize, dst: &mut [u8]) {
    let _ = tier;
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if rows.len() <= 2 {
        done = neon::halve_row(rows, w, dst);
    }
    #[cfg(target_arch = "x86_64")]
    if rows.len() <= 2 {
        done = x86::halve_row(tier, rows, w, dst);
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
    deinterleave_row_at(level(), src, a, b);
}

/// [`deinterleave_row`] on a given x86-64 tier (ignored on other targets).
#[inline]
fn deinterleave_row_at(tier: Tier, src: &[u8], a: &mut [u8], b: &mut [u8]) {
    let _ = tier;
    #[cfg(target_arch = "aarch64")]
    let done = neon::deinterleave_row(src, a, b);
    #[cfg(target_arch = "x86_64")]
    let done = x86::deinterleave_row(tier, src, a, b);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    for ((s, x), y) in src[done * 2..].chunks_exact(2).zip(a[done..].iter_mut()).zip(b[done..].iter_mut()) {
        *x = s[0];
        *y = s[1];
    }
}

/// Interleave: `dst[2i]` = `a[i]`, `dst[2i + 1]` = `b[i]`.
pub(super) fn interleave_row(a: &[u8], b: &[u8], dst: &mut [u8]) {
    interleave_row_at(level(), a, b, dst);
}

/// [`interleave_row`] on a given x86-64 tier (ignored on other targets).
#[inline]
fn interleave_row_at(tier: Tier, a: &[u8], b: &[u8], dst: &mut [u8]) {
    let _ = tier;
    #[cfg(target_arch = "aarch64")]
    let done = neon::interleave_row(a, b, dst);
    #[cfg(target_arch = "x86_64")]
    let done = x86::interleave_row(tier, a, b, dst);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    for ((d, x), y) in dst[done * 2..].chunks_exact_mut(2).zip(&a[done..]).zip(&b[done..]) {
        d[0] = *x;
        d[1] = *y;
    }
}

/// Reorder the components of packed RGB pixels (a missing source alpha is opaque).
pub(super) fn shuffle_row(src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout) {
    shuffle_row_at(level(), src, sl, dst, dl);
}

/// [`shuffle_row`] on a given x86-64 tier (ignored on other targets).
#[inline]
fn shuffle_row_at(tier: Tier, src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout) {
    let _ = tier;
    #[cfg(target_arch = "aarch64")]
    let done = neon::shuffle_row(src, sl, dst, dl);
    #[cfg(target_arch = "x86_64")]
    let done = x86::shuffle_row(tier, src, sl, dst, dl);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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
///
/// x86-64 has no byte table lookup wider than 16 entries below AVX-512 VBMI; sixteen
/// `pshufb` selects per block are no faster than the loads of the scalar loop, so
/// that target stays on the portable code here.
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
    use super::{Rgb2Yuv, RgbLayout, Yuv2Rgb, YuvModel};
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

    fn yuv_layout_ok(lay: RgbLayout) -> bool {
        lay.a == if lay.bpp == 4 { Some(6 - lay.r - lay.g - lay.b) } else { None }
    }

    pub(super) fn yuv_to_rgb_row(
        k: &Yuv2Rgb,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        hsub: bool,
        dst: &mut [u8],
        lay: RgbLayout,
    ) -> usize {
        if !yuv_layout_ok(lay) {
            return 0;
        }
        match (k.model, hsub) {
            (YuvModel::Full, true) => by_layout!(lay, yuv_to_rgb, [true,], (k, y, u, v, dst)),
            (YuvModel::Full, false) => by_layout!(lay, yuv_to_rgb, [false,], (k, y, u, v, dst)),
            (YuvModel::Arith, true) => by_layout!(lay, yuv16_rows, [false, 1,], (k, [y], u, v, [dst])),
            (YuvModel::Table, true) => by_layout!(lay, yuv16_rows, [true, 1,], (k, [y], u, v, [dst])),
            _ => 0,
        }
    }

    pub(super) fn yuv_to_rgb_row_pair(
        k: &Yuv2Rgb,
        y: [&[u8]; 2],
        u: &[u8],
        v: &[u8],
        dst: [&mut [u8]; 2],
        lay: RgbLayout,
    ) -> usize {
        if !yuv_layout_ok(lay) {
            return 0;
        }
        match k.model {
            YuvModel::Full => by_layout!(lay, yuv_to_rgb_pair, [], (k, y, u, v, dst)),
            YuvModel::Arith => by_layout!(lay, yuv16_rows, [false, 2,], (k, y, u, v, dst)),
            YuvModel::Table => by_layout!(lay, yuv16_rows, [true, 2,], (k, y, u, v, dst)),
        }
    }

    // -- the 16-bit kernels: `Arith` and `Table`, horizontally subsampled chroma --

    /// Chroma terms of 8 chroma samples, one 16-bit lane each.
    #[derive(Clone, Copy)]
    struct Terms16 {
        r: int16x8_t,
        g: int16x8_t,
        b: int16x8_t,
    }

    struct Yuv16 {
        yoff: int16x8_t,
        // Arith
        cy: int16x8_t,
        rv: int16x8_t,
        gu: int16x8_t,
        gv: int16x8_t,
        bu: int16x8_t,
        // Table: low words and high parts of the index steps, their constants, and
        // the ramp (low word of the luma step, rounding term split in two)
        klo: [uint16x8_t; 4],
        khi: [int16x8_t; 4],
        kc: [int16x8_t; 4],
        cylo: int16x8_t,
        rlo: uint16x8_t,
        rhi: int16x8_t,
    }

    impl Yuv16 {
        #[inline(always)]
        unsafe fn new(k: &Yuv2Rgb) -> Yuv16 {
            let klo = |i: usize| vdupq_n_u16(k.tk[i] as u16);
            let khi = |i: usize| vdupq_n_s16((k.tk[i] >> 16) as i16);
            let kc = |i: usize| vdupq_n_s16(-(k.tk[i] >> 9) as i16);
            Yuv16 {
                yoff: vdupq_n_s16(k.yoff as i16),
                cy: vdupq_n_s16(k.cy as i16),
                rv: vdupq_n_s16(k.rv as i16),
                gu: vdupq_n_s16(k.gu as i16),
                gv: vdupq_n_s16(k.gv as i16),
                bu: vdupq_n_s16(k.bu as i16),
                klo: [klo(0), klo(1), klo(2), klo(3)],
                khi: [khi(0), khi(1), khi(2), khi(3)],
                kc: [kc(0), kc(1), kc(2), kc(3)],
                cylo: vdupq_n_s16((k.tcy - 65536) as i16),
                rlo: vdupq_n_u16(k.tr as u16),
                rhi: vdupq_n_s16((k.tr >> 16) as i16),
            }
        }

        /// `(c * K >> 16) - (K >> 9)` of table step `i` for 8 chroma codes.
        #[inline(always)]
        unsafe fn offset(&self, i: usize, c: uint16x8_t) -> int16x8_t {
            let hi = vcombine_u16(
                vshrn_n_u32::<16>(vmull_u16(vget_low_u16(c), vget_low_u16(self.klo[i]))),
                vshrn_n_u32::<16>(vmull_high_u16(c, self.klo[i])),
            );
            let c = vreinterpretq_s16_u16(c);
            vaddq_s16(vmlaq_s16(self.kc[i], c, self.khi[i]), vreinterpretq_s16_u16(hi))
        }

        /// Chroma terms of 8 samples.
        #[inline(always)]
        unsafe fn chroma<const TABLE: bool>(&self, u: uint16x8_t, v: uint16x8_t) -> Terms16 {
            if TABLE {
                Terms16 {
                    r: vsubq_s16(self.offset(0, v), self.yoff),
                    g: vsubq_s16(vaddq_s16(self.offset(1, u), self.offset(2, v)), self.yoff),
                    b: vsubq_s16(self.offset(3, u), self.yoff),
                }
            } else {
                let mid = vdupq_n_s16(128);
                let d = vshlq_n_s16::<3>(vsubq_s16(vreinterpretq_s16_u16(u), mid));
                let e = vshlq_n_s16::<3>(vsubq_s16(vreinterpretq_s16_u16(v), mid));
                Terms16 {
                    r: vqdmulhq_s16(e, self.rv),
                    g: vaddq_s16(vqdmulhq_s16(d, self.gu), vqdmulhq_s16(e, self.gv)),
                    b: vqdmulhq_s16(d, self.bu),
                }
            }
        }

        /// The luma part of 8 pixels (`Arith`), or the pixels themselves (`Table`).
        #[inline(always)]
        unsafe fn luma<const TABLE: bool>(&self, y: uint16x8_t) -> int16x8_t {
            let y = vreinterpretq_s16_u16(y);
            if TABLE {
                y
            } else {
                vqdmulhq_s16(vshlq_n_s16::<3>(vsubq_s16(y, self.yoff)), self.cy)
            }
        }

        /// One component of 8 pixels from their luma part and chroma term.
        #[inline(always)]
        unsafe fn finish<const TABLE: bool>(&self, y: int16x8_t, t: int16x8_t) -> uint8x8_t {
            let k = vaddq_s16(y, t);
            if TABLE {
                // ((k * cy + r) >> 16 with cy = 65536 + cylo: k + high word of
                // (k * cylo + rlo) + rhi; the carry of the low words is found by
                // comparing the sum with one of its terms.
                let hi = vshrq_n_s16::<1>(vqdmulhq_s16(k, self.cylo));
                let lo = vreinterpretq_u16_s16(vmulq_s16(k, self.cylo));
                let carry = vcltq_u16(vaddq_u16(lo, self.rlo), lo);
                let v = vsubq_s16(vaddq_s16(vaddq_s16(k, hi), self.rhi), vreinterpretq_s16_u16(carry));
                vqmovun_s16(v)
            } else {
                vqrshrun_n_s16::<1>(k)
            }
        }
    }

    /// `ROWS` rows (1, or 2 sharing one chroma row) of `y[0].len()` pixels with
    /// horizontally subsampled chroma.
    fn yuv16_rows<
        const TABLE: bool,
        const ROWS: usize,
        const BPP: usize,
        const R: usize,
        const G: usize,
        const B: usize,
    >(
        k: &Yuv2Rgb,
        y: [&[u8]; ROWS],
        u: &[u8],
        v: &[u8],
        dst: [&mut [u8]; ROWS],
    ) -> usize {
        let w = y[0].len();
        let cwidth = w.div_ceil(2);
        assert!(u.len() >= cwidth && v.len() >= cwidth);
        for r in 0..ROWS {
            assert!(y[r].len() == w && dst[r].len() >= w * BPP);
        }
        let mut x = 0;
        // SAFETY: each iteration reads 16 luma samples at x from every row and 8 chroma
        // samples at x / 2, and writes 16 pixels at x to every destination row; all
        // inside the lengths asserted above because x + 16 <= w.
        unsafe {
            let c = Yuv16::new(k);
            let low_byte = vdupq_n_u16(0x00ff);
            while x + 16 <= w {
                let t = c.chroma::<TABLE>(
                    vmovl_u8(vld1_u8(u.as_ptr().add(x / 2))),
                    vmovl_u8(vld1_u8(v.as_ptr().add(x / 2))),
                );
                for r in 0..ROWS {
                    // even pixels in the low bytes of the 16-bit lanes, odd pixels in the high bytes
                    let yy = vreinterpretq_u16_u8(vld1q_u8(y[r].as_ptr().add(x)));
                    let ye = c.luma::<TABLE>(vandq_u16(yy, low_byte));
                    let yo = c.luma::<TABLE>(vshrq_n_u16::<8>(yy));
                    let px = |t: int16x8_t| {
                        let (e, o) = (c.finish::<TABLE>(ye, t), c.finish::<TABLE>(yo, t));
                        vcombine_u8(vzip1_u8(e, o), vzip2_u8(e, o))
                    };
                    let mut out = [vdupq_n_u8(255); 4];
                    out[R] = px(t.r);
                    out[G] = px(t.g);
                    out[B] = px(t.b);
                    let p = dst[r].as_mut_ptr().add(x * BPP);
                    if BPP == 3 {
                        vst3q_u8(p, uint8x16x3_t(out[0], out[1], out[2]));
                    } else {
                        vst4q_u8(p, uint8x16x4_t(out[0], out[1], out[2], out[3]));
                    }
                }
                x += 16;
            }
        }
        x
    }

    // -- the 32-bit kernel: `Full` --

    /// Chroma contributions to R, G and B for 8 samples, as two halves each.
    #[derive(Clone, Copy)]
    struct Terms {
        r: [int32x4_t; 2],
        g: [int32x4_t; 2],
        b: [int32x4_t; 2],
    }

    struct YuvConsts {
        cy: uint16x8_t,
        bias: uint32x4_t,
        rv: int16x8_t,
        gu: int16x8_t,
        gv: int16x8_t,
        bu: int16x8_t,
    }

    impl YuvConsts {
        #[inline(always)]
        unsafe fn new(k: &Yuv2Rgb) -> YuvConsts {
            YuvConsts {
                cy: vdupq_n_u16(k.cy as u16),
                // (y - yoff) * cy + 4096 = y * cy + bias, in wrapping 32-bit arithmetic
                bias: vdupq_n_u32((4096 - k.yoff * k.cy) as u32),
                rv: vdupq_n_s16(k.rv as i16),
                gu: vdupq_n_s16(k.gu as i16),
                gv: vdupq_n_s16(k.gv as i16),
                bu: vdupq_n_s16(k.bu as i16),
            }
        }

        /// `(y - yoff) * cy + 4096` for 8 luma samples held in 16-bit lanes.
        #[inline(always)]
        unsafe fn luma(&self, y: uint16x8_t) -> [int32x4_t; 2] {
            [
                vreinterpretq_s32_u32(vmlal_u16(self.bias, vget_low_u16(y), vget_low_u16(self.cy))),
                vreinterpretq_s32_u32(vmlal_high_u16(self.bias, y, self.cy)),
            ]
        }

        /// Chroma terms of 8 samples; `d` = U - 128, `e` = V - 128.
        #[inline(always)]
        unsafe fn chroma(&self, d: int16x8_t, e: int16x8_t) -> Terms {
            let (dl, el) = (vget_low_s16(d), vget_low_s16(e));
            Terms {
                r: [vmull_s16(el, vget_low_s16(self.rv)), vmull_high_s16(e, self.rv)],
                g: [
                    vmlal_s16(vmull_s16(dl, vget_low_s16(self.gu)), el, vget_low_s16(self.gv)),
                    vmlal_high_s16(vmull_high_s16(d, self.gu), e, self.gv),
                ],
                b: [vmull_s16(dl, vget_low_s16(self.bu)), vmull_high_s16(d, self.bu)],
            }
        }
    }

    /// `clip8((luma + term) >> 13)` for the 8 even and the 8 odd pixels, re-interleaved;
    /// with `WRAP`, results of 512 and more become 0.
    #[inline(always)]
    unsafe fn finish<const WRAP: bool>(
        ce: [int32x4_t; 2],
        co: [int32x4_t; 2],
        te: [int32x4_t; 2],
        to: [int32x4_t; 2],
    ) -> uint8x16_t {
        let mut e = vqshrun_high_n_s32::<13>(vqshrun_n_s32::<13>(vaddq_s32(ce[0], te[0])), vaddq_s32(ce[1], te[1]));
        let mut o = vqshrun_high_n_s32::<13>(vqshrun_n_s32::<13>(vaddq_s32(co[0], to[0])), vaddq_s32(co[1], to[1]));
        if WRAP {
            let limit = vdupq_n_u16(512);
            e = vbicq_u16(e, vcgeq_u16(e, limit));
            o = vbicq_u16(o, vcgeq_u16(o, limit));
        }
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
        out[R] = finish::<false>(ce, co, te.r, to.r);
        out[G] = finish::<false>(ce, co, te.g, to.g);
        out[B] = finish::<true>(ce, co, te.b, to.b);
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

    // ---- RGB → YUV ----

    pub(super) fn rgb_to_y_row(k: &Rgb2Yuv, src: &[u8], lay: RgbLayout, dst: &mut [u8]) -> usize {
        if k.yshift == 16 {
            by_layout!(lay, rgb_to_y, [16,], (k, src, dst))
        } else if k.yshift == super::GRAY_SHIFT {
            by_layout!(lay, rgb_to_y, [9,], (k, src, dst))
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
            let bias = vdupq_n_u32(match SHIFT {
                15 => super::RGB_BIAS as u32,
                super::GRAY_SHIFT => super::GRAY_BIAS as u32,
                _ => 0,
            });
            let (gmul, gsub) = (vdupq_n_u32(super::GRAY_MUL as u32), vdupq_n_u32(super::GRAY_SUB as u32));
            // the second stage of the gray conversion; its result is in 0..=255
            let gray = |d: uint32x4_t| -> uint16x4_t {
                let x = vshrq_n_u32::<{ super::GRAY_SHIFT }>(d);
                vmovn_u32(vshrq_n_u32::<21>(vsubq_u32(vmulq_u32(x, gmul), gsub)))
            };
            let half = |r: uint8x8_t, g: uint8x8_t, b: uint8x8_t| -> uint8x8_t {
                let (r, g, b) = (vmovl_u8(r), vmovl_u8(g), vmovl_u8(b));
                let lo = vmlal_u16(bias, vget_low_u16(r), vget_low_u16(cr));
                let lo = vmlal_u16(lo, vget_low_u16(g), vget_low_u16(cg));
                let lo = vmlal_u16(lo, vget_low_u16(b), vget_low_u16(cb));
                let hi = vmlal_high_u16(vmlal_high_u16(vmlal_high_u16(bias, r, cr), g, cg), b, cb);
                if SHIFT == super::GRAY_SHIFT {
                    return vqmovn_u16(vcombine_u16(gray(lo), gray(hi)));
                }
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
        bias: int32x4_t,
        shift: int32x4_t,
        r: uint16x8_t,
        g: uint16x8_t,
        b: uint16x8_t,
    ) -> (uint8x8_t, uint8x8_t) {
        let (r, g, b) = (vreinterpretq_s16_u16(r), vreinterpretq_s16_u16(g), vreinterpretq_s16_u16(b));
        let (rl, gl, bl) = (vget_low_s16(r), vget_low_s16(g), vget_low_s16(b));
        let mid = vdupq_n_s16(128);
        let one = |kr: int16x8_t, kg: int16x8_t, kb: int16x8_t| -> uint8x8_t {
            let lo =
                vmlal_s16(vmlal_s16(vmlal_s16(bias, rl, vget_low_s16(kr)), gl, vget_low_s16(kg)), bl, vget_low_s16(kb));
            let hi = vmlal_high_s16(vmlal_high_s16(vmlal_high_s16(bias, r, kr), g, kg), b, kb);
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
            let log = HSUB as i32 + row1.is_some() as i32;
            let shift = vdupq_n_s32(-(15 + log));
            let bias = vdupq_n_s32(super::RGB_BIAS << log);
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
                    let (uu, vv) = uv8(&c, bias, shift, r, g, b);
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
                    let (ul, vl) = uv8(&c, bias, shift, rl, gl, bl);
                    let (uh, vh) = uv8(&c, bias, shift, rh, gh, bh);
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

// ---------------------------------------------------------------------------------
// x86-64: SSE2 / SSSE3 / AVX2
// ---------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! Every kernel is written once against [`Simd`], a thin view of the integer
    //! operations that 128-bit (SSE2, SSSE3) and 256-bit (AVX2) vectors share, and
    //! instantiated per tier. The 256-bit forms of the pack / unpack / shuffle
    //! instructions work on each 128-bit half ("lane") separately; the kernels treat
    //! a vector as one or two lanes throughout and restore the pixel order with
    //! `fix2` / `fix4` or lane-wise stores where the lanes got interleaved.
    //!
    //! All arithmetic is exact integer arithmetic on the same values as the scalar
    //! code (32-bit sums through `pmaddwd`), so every tier yields the same bytes.
    use super::{Rgb2Yuv, RgbLayout, Yuv2Rgb, YuvModel};
    use crate::cpu::Tier;
    use core::arch::x86_64::*;

    /// # Safety
    /// Every method executes instructions of the tier its implementor stands for
    /// (`X`: SSE2, `shuffle8` SSSE3; `Y`: AVX2) and must only be reached on a CPU that
    /// has them; pointer arguments must be valid for the bytes the method documents.
    trait Simd: Copy {
        /// Bytes per vector.
        const N: usize;
        unsafe fn zero() -> Self;
        unsafe fn splat8(v: u8) -> Self;
        unsafe fn splat16(v: i16) -> Self;
        unsafe fn splat32(v: i32) -> Self;
        /// Four 16-bit words repeated over the vector.
        unsafe fn pat16(w: [i16; 4]) -> Self;
        /// One 16 byte constant per lane (the second is unused by 128-bit vectors).
        unsafe fn lanes(m: [[u8; 16]; 2]) -> Self;
        /// Load / store `N` bytes.
        unsafe fn load(p: *const u8) -> Self;
        unsafe fn store(self, p: *mut u8);
        /// Load / store 16 bytes per lane at `p + o[lane]` (lane 0 first).
        unsafe fn load_lanes(p: *const u8, o: [usize; 2]) -> Self;
        unsafe fn store_lanes(self, p: *mut u8, o: [usize; 2]);
        /// Load `N / 2` bytes, zero extended to 16-bit words in order.
        unsafe fn load_half16(p: *const u8) -> Self;
        /// Store the low 8 bytes of every lane as `N / 2` bytes, the lanes interleaved
        /// in units of two bytes (see `rgb_to_uv`).
        unsafe fn store_half_pairs(self, p: *mut u8);
        unsafe fn and(self, o: Self) -> Self;
        unsafe fn or(self, o: Self) -> Self;
        unsafe fn add16(self, o: Self) -> Self;
        unsafe fn sub16(self, o: Self) -> Self;
        unsafe fn add32(self, o: Self) -> Self;
        unsafe fn avg16(self, o: Self) -> Self;
        unsafe fn madd(self, o: Self) -> Self;
        /// `self & !o`.
        unsafe fn andnot(self, o: Self) -> Self;
        unsafe fn mullo16(self, o: Self) -> Self;
        /// High words of the signed / unsigned 16-bit products.
        unsafe fn mulhi16(self, o: Self) -> Self;
        unsafe fn mulhiu16(self, o: Self) -> Self;
        unsafe fn min16(self, o: Self) -> Self;
        unsafe fn max16(self, o: Self) -> Self;
        unsafe fn cmpgt16(self, o: Self) -> Self;
        unsafe fn cmpeq16(self, o: Self) -> Self;
        /// Unsigned saturating subtraction of 16-bit words.
        unsafe fn subsu16(self, o: Self) -> Self;
        unsafe fn sll16(self, n: i32) -> Self;
        unsafe fn sra16(self, n: i32) -> Self;
        unsafe fn packs32(self, o: Self) -> Self;
        unsafe fn packus16(self, o: Self) -> Self;
        unsafe fn unpacklo8(self, o: Self) -> Self;
        unsafe fn unpackhi8(self, o: Self) -> Self;
        unsafe fn unpacklo16(self, o: Self) -> Self;
        unsafe fn unpackhi16(self, o: Self) -> Self;
        unsafe fn unpacklo64(self, o: Self) -> Self;
        unsafe fn unpackhi64(self, o: Self) -> Self;
        /// Per lane: 32-bit elements 0, 2 of `self` then 0, 2 of `o` (`odd32`: 1, 3).
        unsafe fn even32(self, o: Self) -> Self;
        unsafe fn odd32(self, o: Self) -> Self;
        unsafe fn srl16(self, n: i32) -> Self;
        unsafe fn sll32(self, n: i32) -> Self;
        unsafe fn srl32(self, n: i32) -> Self;
        unsafe fn sra32(self, n: i32) -> Self;
        /// Per lane: shift right by 8 bytes.
        unsafe fn bsrl8(self) -> Self;
        /// Per lane `pshufb`.
        unsafe fn shuffle8(self, m: Self) -> Self;
        /// Natural order after one in-lane pack of two vectors.
        unsafe fn fix2(self) -> Self;
        /// Natural order after two levels of in-lane packs of four vectors.
        unsafe fn fix4(self) -> Self;
    }

    /// 128-bit vectors; `SSSE3` tells whether `shuffle8` may be used (the SSE2 tier
    /// never reaches it, see `tier_ok`).
    #[derive(Clone, Copy)]
    struct X<const SSSE3: bool>(__m128i);
    #[derive(Clone, Copy)]
    struct Y(__m256i);

    macro_rules! binops {
        ($t:ident; $($m:ident = $i:ident),* $(,)?) => {
            $(#[inline(always)]
            unsafe fn $m(self, o: Self) -> Self {
                $t($i(self.0, o.0))
            })*
        };
    }

    impl<const SSSE3: bool> Simd for X<SSSE3> {
        const N: usize = 16;
        #[inline(always)]
        unsafe fn zero() -> Self {
            X(_mm_setzero_si128())
        }
        #[inline(always)]
        unsafe fn splat8(v: u8) -> Self {
            X(_mm_set1_epi8(v as i8))
        }
        #[inline(always)]
        unsafe fn splat16(v: i16) -> Self {
            X(_mm_set1_epi16(v))
        }
        #[inline(always)]
        unsafe fn splat32(v: i32) -> Self {
            X(_mm_set1_epi32(v))
        }
        #[inline(always)]
        unsafe fn pat16(w: [i16; 4]) -> Self {
            X(_mm_set_epi16(w[3], w[2], w[1], w[0], w[3], w[2], w[1], w[0]))
        }
        #[inline(always)]
        unsafe fn lanes(m: [[u8; 16]; 2]) -> Self {
            X(_mm_loadu_si128(m[0].as_ptr().cast()))
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            X(_mm_loadu_si128(p.cast()))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            _mm_storeu_si128(p.cast(), self.0)
        }
        #[inline(always)]
        unsafe fn load_lanes(p: *const u8, o: [usize; 2]) -> Self {
            X(_mm_loadu_si128(p.add(o[0]).cast()))
        }
        #[inline(always)]
        unsafe fn store_lanes(self, p: *mut u8, o: [usize; 2]) {
            _mm_storeu_si128(p.add(o[0]).cast(), self.0)
        }
        #[inline(always)]
        unsafe fn load_half16(p: *const u8) -> Self {
            X(_mm_unpacklo_epi8(_mm_loadl_epi64(p.cast()), _mm_setzero_si128()))
        }
        #[inline(always)]
        unsafe fn store_half_pairs(self, p: *mut u8) {
            _mm_storel_epi64(p.cast(), self.0)
        }
        binops!(X;
            and = _mm_and_si128, or = _mm_or_si128, add16 = _mm_add_epi16, sub16 = _mm_sub_epi16,
            add32 = _mm_add_epi32, avg16 = _mm_avg_epu16, madd = _mm_madd_epi16,
            mullo16 = _mm_mullo_epi16, mulhi16 = _mm_mulhi_epi16, mulhiu16 = _mm_mulhi_epu16,
            min16 = _mm_min_epi16, max16 = _mm_max_epi16, cmpgt16 = _mm_cmpgt_epi16,
            cmpeq16 = _mm_cmpeq_epi16, subsu16 = _mm_subs_epu16,
            packs32 = _mm_packs_epi32, packus16 = _mm_packus_epi16,
            unpacklo8 = _mm_unpacklo_epi8, unpackhi8 = _mm_unpackhi_epi8,
            unpacklo16 = _mm_unpacklo_epi16, unpackhi16 = _mm_unpackhi_epi16,
            unpacklo64 = _mm_unpacklo_epi64, unpackhi64 = _mm_unpackhi_epi64,
        );
        #[inline(always)]
        unsafe fn shuffle8(self, m: Self) -> Self {
            if SSSE3 {
                X(_mm_shuffle_epi8(self.0, m.0))
            } else {
                unreachable!("pshufb on the SSE2 tier")
            }
        }
        #[inline(always)]
        unsafe fn even32(self, o: Self) -> Self {
            X(_mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castsi128_ps(self.0), _mm_castsi128_ps(o.0))))
        }
        #[inline(always)]
        unsafe fn odd32(self, o: Self) -> Self {
            X(_mm_castps_si128(_mm_shuffle_ps::<0xDD>(_mm_castsi128_ps(self.0), _mm_castsi128_ps(o.0))))
        }
        #[inline(always)]
        unsafe fn andnot(self, o: Self) -> Self {
            X(_mm_andnot_si128(o.0, self.0))
        }
        #[inline(always)]
        unsafe fn sll16(self, n: i32) -> Self {
            X(_mm_sll_epi16(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn sra16(self, n: i32) -> Self {
            X(_mm_sra_epi16(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn srl16(self, n: i32) -> Self {
            X(_mm_srl_epi16(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn sll32(self, n: i32) -> Self {
            X(_mm_sll_epi32(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn srl32(self, n: i32) -> Self {
            X(_mm_srl_epi32(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn sra32(self, n: i32) -> Self {
            X(_mm_sra_epi32(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn bsrl8(self) -> Self {
            X(_mm_srli_si128::<8>(self.0))
        }
        #[inline(always)]
        unsafe fn fix2(self) -> Self {
            self
        }
        #[inline(always)]
        unsafe fn fix4(self) -> Self {
            self
        }
    }

    impl Simd for Y {
        const N: usize = 32;
        #[inline(always)]
        unsafe fn zero() -> Self {
            Y(_mm256_setzero_si256())
        }
        #[inline(always)]
        unsafe fn splat8(v: u8) -> Self {
            Y(_mm256_set1_epi8(v as i8))
        }
        #[inline(always)]
        unsafe fn splat16(v: i16) -> Self {
            Y(_mm256_set1_epi16(v))
        }
        #[inline(always)]
        unsafe fn splat32(v: i32) -> Self {
            Y(_mm256_set1_epi32(v))
        }
        #[inline(always)]
        unsafe fn pat16(w: [i16; 4]) -> Self {
            Y(_mm256_set_epi16(
                w[3], w[2], w[1], w[0], w[3], w[2], w[1], w[0], w[3], w[2], w[1], w[0], w[3], w[2], w[1], w[0],
            ))
        }
        #[inline(always)]
        unsafe fn lanes(m: [[u8; 16]; 2]) -> Self {
            Y(_mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadu_si128(m[0].as_ptr().cast())),
                _mm_loadu_si128(m[1].as_ptr().cast()),
            ))
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            Y(_mm256_loadu_si256(p.cast()))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            _mm256_storeu_si256(p.cast(), self.0)
        }
        #[inline(always)]
        unsafe fn load_lanes(p: *const u8, o: [usize; 2]) -> Self {
            Y(_mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadu_si128(p.add(o[0]).cast())),
                _mm_loadu_si128(p.add(o[1]).cast()),
            ))
        }
        #[inline(always)]
        unsafe fn store_lanes(self, p: *mut u8, o: [usize; 2]) {
            _mm_storeu_si128(p.add(o[0]).cast(), _mm256_castsi256_si128(self.0));
            _mm_storeu_si128(p.add(o[1]).cast(), _mm256_extracti128_si256::<1>(self.0));
        }
        #[inline(always)]
        unsafe fn load_half16(p: *const u8) -> Self {
            Y(_mm256_cvtepu8_epi16(_mm_loadu_si128(p.cast())))
        }
        #[inline(always)]
        unsafe fn store_half_pairs(self, p: *mut u8) {
            let v = _mm_unpacklo_epi16(_mm256_castsi256_si128(self.0), _mm256_extracti128_si256::<1>(self.0));
            _mm_storeu_si128(p.cast(), v)
        }
        binops!(Y;
            and = _mm256_and_si256, or = _mm256_or_si256, add16 = _mm256_add_epi16, sub16 = _mm256_sub_epi16,
            add32 = _mm256_add_epi32, avg16 = _mm256_avg_epu16, madd = _mm256_madd_epi16,
            mullo16 = _mm256_mullo_epi16, mulhi16 = _mm256_mulhi_epi16, mulhiu16 = _mm256_mulhi_epu16,
            min16 = _mm256_min_epi16, max16 = _mm256_max_epi16, cmpgt16 = _mm256_cmpgt_epi16,
            cmpeq16 = _mm256_cmpeq_epi16, subsu16 = _mm256_subs_epu16,
            packs32 = _mm256_packs_epi32, packus16 = _mm256_packus_epi16,
            unpacklo8 = _mm256_unpacklo_epi8, unpackhi8 = _mm256_unpackhi_epi8,
            unpacklo16 = _mm256_unpacklo_epi16, unpackhi16 = _mm256_unpackhi_epi16,
            unpacklo64 = _mm256_unpacklo_epi64, unpackhi64 = _mm256_unpackhi_epi64,
            shuffle8 = _mm256_shuffle_epi8,
        );
        #[inline(always)]
        unsafe fn even32(self, o: Self) -> Self {
            Y(_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(_mm256_castsi256_ps(self.0), _mm256_castsi256_ps(o.0))))
        }
        #[inline(always)]
        unsafe fn odd32(self, o: Self) -> Self {
            Y(_mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(_mm256_castsi256_ps(self.0), _mm256_castsi256_ps(o.0))))
        }
        #[inline(always)]
        unsafe fn andnot(self, o: Self) -> Self {
            Y(_mm256_andnot_si256(o.0, self.0))
        }
        #[inline(always)]
        unsafe fn sll16(self, n: i32) -> Self {
            Y(_mm256_sll_epi16(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn sra16(self, n: i32) -> Self {
            Y(_mm256_sra_epi16(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn srl16(self, n: i32) -> Self {
            Y(_mm256_srl_epi16(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn sll32(self, n: i32) -> Self {
            Y(_mm256_sll_epi32(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn srl32(self, n: i32) -> Self {
            Y(_mm256_srl_epi32(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn sra32(self, n: i32) -> Self {
            Y(_mm256_sra_epi32(self.0, _mm_cvtsi32_si128(n)))
        }
        #[inline(always)]
        unsafe fn bsrl8(self) -> Self {
            Y(_mm256_srli_si256::<8>(self.0))
        }
        #[inline(always)]
        unsafe fn fix2(self) -> Self {
            Y(_mm256_permute4x64_epi64::<0xD8>(self.0))
        }
        #[inline(always)]
        unsafe fn fix4(self) -> Self {
            Y(_mm256_permutevar8x32_epi32(self.0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)))
        }
    }

    /// Define `$name`: run the generic kernel `$kernel` on the vectors of tier `t`.
    /// The SSE2 arm runs the 128-bit code without the SSSE3 feature, so callers must
    /// not select it for work that reaches `shuffle8` (3 byte pixels).
    macro_rules! tiered {
        ($name:ident = $kernel:ident [$($c:ident : $ct:ty),*] ($($arg:ident : $ty:ty),*)) => {
            /// # Safety
            /// The CPU must support tier `t`; see the kernel for the pointer contract.
            #[inline]
            #[allow(clippy::too_many_arguments)]
            unsafe fn $name<$(const $c: $ct),*>(t: Tier, $($arg: $ty),*) -> usize {
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2<$(const $c: $ct),*>($($arg: $ty),*) -> usize {
                    $kernel::<Y, $($c),*>($($arg),*)
                }
                #[target_feature(enable = "ssse3")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn ssse3<$(const $c: $ct),*>($($arg: $ty),*) -> usize {
                    $kernel::<X<true>, $($c),*>($($arg),*)
                }
                match t {
                    Tier::Avx2 => avx2::<$($c),*>($($arg),*),
                    Tier::Ssse3 | Tier::Sse41 => ssse3::<$($c),*>($($arg),*),
                    Tier::Sse2 => $kernel::<X<false>, $($c),*>($($arg),*),
                    Tier::Scalar => 0,
                }
            }
        };
    }

    /// The colour components sit at distinct positions inside the pixel.
    fn layout_ok(l: RgbLayout) -> bool {
        (l.bpp == 3 || l.bpp == 4)
            && l.r < l.bpp
            && l.g < l.bpp
            && l.b < l.bpp
            && l.r != l.g
            && l.g != l.b
            && l.r != l.b
    }

    /// The tier can handle the pixel size: 3 byte pixels need `pshufb`.
    fn tier_ok(t: Tier, bpp: usize) -> bool {
        t >= Tier::Ssse3 || (t == Tier::Sse2 && bpp == 4)
    }

    // ---- packed pixel access ----

    /// 3 byte pixels to 4 byte slots: 12 bytes at the start (`SPREAD`) or at the end
    /// (`SPREAD_END`) of a 16 byte load.
    const SPREAD: [u8; 16] = [0, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80];
    const SPREAD_END: [u8; 16] = [4, 5, 6, 0x80, 7, 8, 9, 0x80, 10, 11, 12, 0x80, 13, 14, 15, 0x80];
    /// The reverse: 4 byte slots to 12 bytes at the start / end of the lane.
    const COMPACT: [u8; 16] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0x80, 0x80, 0x80, 0x80];
    const COMPACT_END: [u8; 16] = [0x80, 0x80, 0x80, 0x80, 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14];

    /// Vector `i` (0..4) of a block of `V::N` packed pixels at `p`, as 4 byte slots in
    /// pixel order (the fourth byte of a 3 byte pixel's slot is zero).
    ///
    /// # Safety
    /// `p` must be readable for `V::N * BPP` bytes; nothing outside is touched (the
    /// last 16 byte load of a 3 byte block ends at the end of the block).
    #[inline(always)]
    unsafe fn load_px<V: Simd, const BPP: usize>(p: *const u8, i: usize) -> V {
        if BPP == 4 {
            return V::load_lanes(p, [i * V::N, i * V::N + 16]);
        }
        let per = V::N / 16;
        let last = 4 * per - 1;
        let lane = |l: usize| if l == last { (12 * l - 4, SPREAD_END) } else { (12 * l, SPREAD) };
        let (a, b) = (lane(i * per), lane((i * per + 1).min(last)));
        V::load_lanes(p, [a.0, b.0]).shuffle8(V::lanes([a.1, b.1]))
    }

    /// Interleave four byte planes of `V::N` pixels and store them as `BPP` byte pixels
    /// (plane 3 is dropped for 3 byte pixels).
    ///
    /// # Safety
    /// `p` must be writable for `V::N * BPP` bytes; nothing outside is written.
    #[inline(always)]
    unsafe fn store_px<V: Simd, const BPP: usize>(o: [V; 4], p: *mut u8) {
        let (ab_lo, ab_hi) = (o[0].unpacklo8(o[1]), o[0].unpackhi8(o[1]));
        let (cd_lo, cd_hi) = (o[2].unpacklo8(o[3]), o[2].unpackhi8(o[3]));
        // Four pixels per lane; with two lanes, lane 1 holds the pixels 16 further on.
        let v = [ab_lo.unpacklo16(cd_lo), ab_lo.unpackhi16(cd_lo), ab_hi.unpacklo16(cd_hi), ab_hi.unpackhi16(cd_hi)];
        if BPP == 4 {
            for (i, v) in v.into_iter().enumerate() {
                v.store_lanes(p, [16 * i, 64 + 16 * i]);
            }
        } else {
            // Each lane shrinks to 12 bytes. The 16 byte stores of the first three
            // spill four zero bytes into the piece that follows, which is stored
            // later; the last piece is merged with the tail of the third one so that
            // its store ends exactly at the end of the block.
            let compact = V::lanes([COMPACT; 2]);
            let c = [v[0].shuffle8(compact), v[1].shuffle8(compact), v[2].shuffle8(compact)];
            let tail = c[2].bsrl8().or(v[3].shuffle8(V::lanes([COMPACT_END; 2])));
            c[0].store_lanes(p, [0, 48]);
            c[1].store_lanes(p, [12, 60]);
            c[2].store_lanes(p, [24, 72]);
            tail.store_lanes(p, [32, 80]);
        }
    }

    // ---- YUV → RGB ----

    // -- the 16-bit kernels: `Arith` and `Table`, horizontally subsampled chroma --

    /// Chroma terms of `V::N / 2` chroma samples, one 16-bit lane each.
    #[derive(Clone, Copy)]
    struct Terms16<V> {
        r: V,
        g: V,
        b: V,
    }

    struct Yuv16<V> {
        yoff: V,
        // Arith
        cy: V,
        rv: V,
        gu: V,
        gv: V,
        bu: V,
        // Table: low words and high parts of the index steps, their constants, and
        // the ramp (low word of the luma step, the largest low word that does not
        // carry, the high part of the rounding term plus one)
        klo: [V; 4],
        khi: [V; 4],
        kc: [V; 4],
        cylo: V,
        nocarry: V,
        rhi1: V,
    }

    impl<V: Simd> Yuv16<V> {
        #[inline(always)]
        unsafe fn new(k: &Yuv2Rgb) -> Self {
            let klo = |i: usize| V::splat16(k.tk[i] as u16 as i16);
            let khi = |i: usize| V::splat16((k.tk[i] >> 16) as i16);
            let kc = |i: usize| V::splat16(-(k.tk[i] >> 9) as i16);
            Yuv16 {
                yoff: V::splat16(k.yoff as i16),
                cy: V::splat16(k.cy as i16),
                rv: V::splat16(k.rv as i16),
                gu: V::splat16(k.gu as i16),
                gv: V::splat16(k.gv as i16),
                bu: V::splat16(k.bu as i16),
                klo: [klo(0), klo(1), klo(2), klo(3)],
                khi: [khi(0), khi(1), khi(2), khi(3)],
                kc: [kc(0), kc(1), kc(2), kc(3)],
                cylo: V::splat16((k.tcy - 65536) as i16),
                nocarry: V::splat16((0xffff - (k.tr as u16)) as i16),
                rhi1: V::splat16(((k.tr >> 16) + 1) as i16),
            }
        }

        /// `(c * K >> 16) - (K >> 9)` of table step `i`.
        #[inline(always)]
        unsafe fn offset(&self, i: usize, c: V) -> V {
            c.mulhiu16(self.klo[i]).add16(c.mullo16(self.khi[i])).add16(self.kc[i])
        }

        /// Chroma terms of the chroma codes `u`, `v` (16-bit lanes).
        #[inline(always)]
        unsafe fn chroma<const TABLE: bool>(&self, u: V, v: V) -> Terms16<V> {
            if TABLE {
                Terms16 {
                    r: self.offset(0, v).sub16(self.yoff),
                    g: self.offset(1, u).add16(self.offset(2, v)).sub16(self.yoff),
                    b: self.offset(3, u).sub16(self.yoff),
                }
            } else {
                // (x * c) >> 12 as the high word of (x << 4) * c; the rounding bit of
                // the final shift is added here
                let (mid, one) = (V::splat16(128), V::splat16(1));
                let (d, e) = (u.sub16(mid).sll16(4), v.sub16(mid).sll16(4));
                Terms16 {
                    r: e.mulhi16(self.rv).add16(one),
                    g: d.mulhi16(self.gu).add16(e.mulhi16(self.gv)).add16(one),
                    b: d.mulhi16(self.bu).add16(one),
                }
            }
        }

        /// The luma part of the pixels in 16-bit lanes (`Table`: the pixels themselves).
        #[inline(always)]
        unsafe fn luma<const TABLE: bool>(&self, y: V) -> V {
            if TABLE {
                y
            } else {
                y.sub16(self.yoff).sll16(4).mulhi16(self.cy)
            }
        }

        /// One component, 0..=255 in 16-bit lanes, from a luma part and a chroma term.
        #[inline(always)]
        unsafe fn finish<const TABLE: bool>(&self, y: V, t: V) -> V {
            let k = y.add16(t);
            let v = if TABLE {
                // (k * cy + r) >> 16 with cy = 65536 + cylo: k + high word of
                // (k * cylo + rlo) + rhi; the low words carry when the product's
                // exceeds 0xffff - rlo.
                let no = k.mullo16(self.cylo).subsu16(self.nocarry).cmpeq16(V::zero());
                k.add16(k.mulhi16(self.cylo)).add16(self.rhi1).add16(no)
            } else {
                k.sra16(1)
            };
            v.max16(V::zero()).min16(V::splat16(255))
        }
    }

    /// `ROWS` rows (1, or 2 sharing one chroma row) of `y[0].len()` pixels with
    /// horizontally subsampled chroma, by the `Arith` or the `Table` model.
    ///
    /// # Safety
    /// As [`yuv_to_rgb`], with `ceil(w / 2)` chroma samples.
    #[inline(always)]
    unsafe fn yuv16<V: Simd, const TABLE: bool, const BPP: usize, const ROWS: usize>(
        k: &Yuv2Rgb,
        y: [&[u8]; ROWS],
        u: &[u8],
        v: &[u8],
        dst: [*mut u8; ROWS],
        lay: RgbLayout,
    ) -> usize {
        let w = y[0].len();
        let c = Yuv16::<V>::new(k);
        let low_byte = V::splat16(0x00ff);
        let mut x = 0;
        // Each iteration reads V::N luma samples at x from every row and V::N / 2
        // chroma samples at x / 2, and writes V::N pixels at x.
        while x + V::N <= w {
            let t = c.chroma::<TABLE>(V::load_half16(u.as_ptr().add(x / 2)), V::load_half16(v.as_ptr().add(x / 2)));
            for r in 0..ROWS {
                // even pixels in the low bytes of the 16-bit lanes, odd pixels in the high bytes
                let yy = V::load(y[r].as_ptr().add(x));
                let ye = c.luma::<TABLE>(yy.and(low_byte));
                let yo = c.luma::<TABLE>(yy.srl16(8));
                let mut out = [V::splat8(255); 4];
                out[lay.r] = c.finish::<TABLE>(ye, t.r).or(c.finish::<TABLE>(yo, t.r).sll16(8));
                out[lay.g] = c.finish::<TABLE>(ye, t.g).or(c.finish::<TABLE>(yo, t.g).sll16(8));
                out[lay.b] = c.finish::<TABLE>(ye, t.b).or(c.finish::<TABLE>(yo, t.b).sll16(8));
                store_px::<V, BPP>(out, dst[r].add(x * BPP));
            }
            x += V::N;
        }
        x
    }

    tiered!(yuv16_rows = yuv16 [TABLE: bool, BPP: usize, ROWS: usize]
        (k: &Yuv2Rgb, y: [&[u8]; ROWS], u: &[u8], v: &[u8], dst: [*mut u8; ROWS], lay: RgbLayout));

    // -- the 32-bit kernel: `Full` --

    struct YuvConsts<V> {
        cy: V,
        bias: V,
        kr: V,
        kg: V,
        kb: V,
    }

    /// Chroma contributions to R, G and B for `V::N / 2` samples, as two halves each.
    #[derive(Clone, Copy)]
    struct Terms<V> {
        r: [V; 2],
        g: [V; 2],
        b: [V; 2],
    }

    impl<V: Simd> YuvConsts<V> {
        #[inline(always)]
        unsafe fn new(k: &Yuv2Rgb) -> Self {
            // 32-bit lanes of (U - 128, V - 128) word pairs are multiplied with
            // (coefficient of U, coefficient of V) word pairs by `pmaddwd`.
            let pair = |lo: i32, hi: i32| ((hi as u32 & 0xffff) << 16 | (lo as u32 & 0xffff)) as i32;
            YuvConsts {
                cy: V::splat32(k.cy),
                // (y - yoff) * cy + 4096 = y * cy + bias
                bias: V::splat32(4096 - k.yoff * k.cy),
                kr: V::splat32(pair(0, k.rv)),
                kg: V::splat32(pair(k.gu, k.gv)),
                kb: V::splat32(pair(k.bu, 0)),
            }
        }

        /// `(y - yoff) * cy + 4096` for `V::N / 2` luma samples held in 16-bit lanes.
        #[inline(always)]
        unsafe fn luma(&self, y: V) -> [V; 2] {
            let z = V::zero();
            [y.unpacklo16(z).madd(self.cy).add32(self.bias), y.unpackhi16(z).madd(self.cy).add32(self.bias)]
        }

        /// Chroma terms of `V::N / 2` samples; `d` = U - 128, `e` = V - 128 (16-bit lanes).
        #[inline(always)]
        unsafe fn chroma(&self, d: V, e: V) -> Terms<V> {
            let de = [d.unpacklo16(e), d.unpackhi16(e)];
            Terms {
                r: [de[0].madd(self.kr), de[1].madd(self.kr)],
                g: [de[0].madd(self.kg), de[1].madd(self.kg)],
                b: [de[0].madd(self.kb), de[1].madd(self.kb)],
            }
        }
    }

    /// `clip8((luma + term) >> 13)` for the even and the odd pixels, re-interleaved;
    /// with `WRAP`, results of 512 and more become 0.
    #[inline(always)]
    unsafe fn finish<V: Simd, const WRAP: bool>(ce: [V; 2], co: [V; 2], te: [V; 2], to: [V; 2]) -> V {
        let mut e = ce[0].add32(te[0]).sra32(13).packs32(ce[1].add32(te[1]).sra32(13));
        let mut o = co[0].add32(to[0]).sra32(13).packs32(co[1].add32(to[1]).sra32(13));
        if WRAP {
            let limit = V::splat16(511);
            e = e.andnot(e.cmpgt16(limit));
            o = o.andnot(o.cmpgt16(limit));
        }
        // per lane: the even pixels in the low 8 bytes, the odd ones in the high 8
        let eo = e.packus16(o);
        eo.unpacklo8(eo.unpackhi64(eo))
    }

    /// `ROWS` rows (1, or 2 sharing one chroma row) of `y[0].len()` pixels.
    ///
    /// # Safety
    /// With `w = y[0].len()`: every `y` row holds `w` samples, `u` and `v` hold `w`
    /// (`HSUB`: `ceil(w / 2)`) samples, every `dst` pointer is writable for `w * BPP`
    /// bytes, `lay` passes `layout_ok` and has `BPP` bytes per pixel.
    #[inline(always)]
    unsafe fn yuv_to_rgb<V: Simd, const HSUB: bool, const BPP: usize, const ROWS: usize>(
        k: &Yuv2Rgb,
        y: [&[u8]; ROWS],
        u: &[u8],
        v: &[u8],
        dst: [*mut u8; ROWS],
        lay: RgbLayout,
    ) -> usize {
        let w = y[0].len();
        let c = YuvConsts::<V>::new(k);
        let low_byte = V::splat16(0x00ff);
        let mid = V::splat16(128);
        let mut x = 0;
        // Each iteration reads V::N luma samples at x from every row and V::N / 2
        // (HSUB) or V::N chroma samples at x / 2 or x, and writes V::N pixels at x.
        while x + V::N <= w {
            let (te, to);
            if HSUB {
                let d = V::load_half16(u.as_ptr().add(x / 2)).sub16(mid);
                let e = V::load_half16(v.as_ptr().add(x / 2)).sub16(mid);
                te = c.chroma(d, e);
                to = te;
            } else {
                let uu = V::load(u.as_ptr().add(x));
                let vv = V::load(v.as_ptr().add(x));
                te = c.chroma(uu.and(low_byte).sub16(mid), vv.and(low_byte).sub16(mid));
                to = c.chroma(uu.srl16(8).sub16(mid), vv.srl16(8).sub16(mid));
            }
            for r in 0..ROWS {
                // even pixels in the low bytes of the 16-bit lanes, odd pixels in the high bytes
                let yy = V::load(y[r].as_ptr().add(x));
                let ce = c.luma(yy.and(low_byte));
                let co = c.luma(yy.srl16(8));
                let mut out = [V::splat8(255); 4];
                out[lay.r] = finish::<V, false>(ce, co, te.r, to.r);
                out[lay.g] = finish::<V, false>(ce, co, te.g, to.g);
                out[lay.b] = finish::<V, true>(ce, co, te.b, to.b);
                store_px::<V, BPP>(out, dst[r].add(x * BPP));
            }
            x += V::N;
        }
        x
    }

    tiered!(yuv_rows = yuv_to_rgb [HSUB: bool, BPP: usize, ROWS: usize]
        (k: &Yuv2Rgb, y: [&[u8]; ROWS], u: &[u8], v: &[u8], dst: [*mut u8; ROWS], lay: RgbLayout));

    fn yuv_layout_ok(t: Tier, lay: RgbLayout) -> bool {
        layout_ok(lay)
            && tier_ok(t, lay.bpp)
            && lay.a == if lay.bpp == 4 { Some(6 - lay.r - lay.g - lay.b) } else { None }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn yuv_to_rgb_row(
        t: Tier,
        k: &Yuv2Rgb,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        hsub: bool,
        dst: &mut [u8],
        lay: RgbLayout,
    ) -> usize {
        if !yuv_layout_ok(t, lay) {
            return 0;
        }
        let w = y.len();
        let cwidth = if hsub { w.div_ceil(2) } else { w };
        assert!(dst.len() >= w * lay.bpp && u.len() >= cwidth && v.len() >= cwidth);
        let d = [dst.as_mut_ptr()];
        // SAFETY: the lengths the kernel relies on are asserted above, the layout was
        // checked, and `t` comes from `cpu::tier` / `cpu::available`.
        unsafe {
            match (k.model, hsub, lay.bpp) {
                (YuvModel::Full, true, 3) => yuv_rows::<true, 3, 1>(t, k, [y], u, v, d, lay),
                (YuvModel::Full, true, _) => yuv_rows::<true, 4, 1>(t, k, [y], u, v, d, lay),
                (YuvModel::Full, false, 3) => yuv_rows::<false, 3, 1>(t, k, [y], u, v, d, lay),
                (YuvModel::Full, false, _) => yuv_rows::<false, 4, 1>(t, k, [y], u, v, d, lay),
                (YuvModel::Arith, true, 3) => yuv16_rows::<false, 3, 1>(t, k, [y], u, v, d, lay),
                (YuvModel::Arith, true, _) => yuv16_rows::<false, 4, 1>(t, k, [y], u, v, d, lay),
                (YuvModel::Table, true, 3) => yuv16_rows::<true, 3, 1>(t, k, [y], u, v, d, lay),
                (YuvModel::Table, true, _) => yuv16_rows::<true, 4, 1>(t, k, [y], u, v, d, lay),
                _ => 0,
            }
        }
    }

    pub(super) fn yuv_to_rgb_row_pair(
        t: Tier,
        k: &Yuv2Rgb,
        y: [&[u8]; 2],
        u: &[u8],
        v: &[u8],
        dst: [&mut [u8]; 2],
        lay: RgbLayout,
    ) -> usize {
        if !yuv_layout_ok(t, lay) {
            return 0;
        }
        let w = y[0].len();
        let cwidth = w.div_ceil(2);
        assert!(y[1].len() == w && dst[0].len() >= w * lay.bpp && dst[1].len() >= w * lay.bpp);
        assert!(u.len() >= cwidth && v.len() >= cwidth);
        let [d0, d1] = dst;
        let d = [d0.as_mut_ptr(), d1.as_mut_ptr()];
        // SAFETY: as in `yuv_to_rgb_row`; the two destination rows are distinct slices.
        unsafe {
            match (k.model, lay.bpp) {
                (YuvModel::Full, 3) => yuv_rows::<true, 3, 2>(t, k, y, u, v, d, lay),
                (YuvModel::Full, _) => yuv_rows::<true, 4, 2>(t, k, y, u, v, d, lay),
                (YuvModel::Arith, 3) => yuv16_rows::<false, 3, 2>(t, k, y, u, v, d, lay),
                (YuvModel::Arith, _) => yuv16_rows::<false, 4, 2>(t, k, y, u, v, d, lay),
                (YuvModel::Table, 3) => yuv16_rows::<true, 3, 2>(t, k, y, u, v, d, lay),
                (YuvModel::Table, _) => yuv16_rows::<true, 4, 2>(t, k, y, u, v, d, lay),
            }
        }
    }

    // ---- RGB → YUV ----

    /// The coefficients of R, G and B at their slots of a pixel (0 elsewhere).
    #[inline(always)]
    unsafe fn by_slot<V: Simd>(lay: RgbLayout, r: i32, g: i32, b: i32) -> V {
        let mut w = [0i16; 4];
        w[lay.r] = r as i16;
        w[lay.g] = g as i16;
        w[lay.b] = b as i16;
        V::pat16(w)
    }

    /// The sum of every two neighbouring 32-bit elements of `a` then of `b`, per lane.
    #[inline(always)]
    unsafe fn pair_sums<V: Simd>(a: V, b: V) -> V {
        a.even32(b).add32(a.odd32(b))
    }

    /// The rounded luma sums of quarter `i` of the block at `p`, one per 32-bit lane.
    /// (The helpers of the kernels are functions, not closures: a closure would not be
    /// inlined before the instructions it calls and would keep them as calls.)
    #[inline(always)]
    unsafe fn y_quarter<V: Simd, const SHIFT: i32, const BPP: usize>(p: *const u8, i: usize, kv: V, fix: V) -> V {
        let zero = V::zero();
        let px = load_px::<V, BPP>(p, i);
        let (lo, hi) = (px.unpacklo8(zero), px.unpackhi8(zero));
        let (mut ml, mut mh) = (lo.madd(kv), hi.madd(kv));
        if SHIFT == 16 {
            ml = ml.add32(lo.madd(fix).sll32(16));
            mh = mh.add32(hi.madd(fix).sll32(16));
        }
        let bias = if SHIFT == 15 { super::RGB_BIAS } else { 0 };
        pair_sums(ml, mh).add32(V::splat32((1 << (SHIFT - 1)) + bias)).srl32(SHIFT)
    }

    /// # Safety
    /// `src` must hold `dst.len() * BPP` bytes; `lay` passes `layout_ok` with `BPP`
    /// bytes per pixel; `k.simd` is set and `SHIFT == k.yshift`.
    #[inline(always)]
    unsafe fn rgb_to_y<V: Simd, const SHIFT: i32, const BPP: usize>(
        k: &Rgb2Yuv,
        src: &[u8],
        dst: &mut [u8],
        lay: RgbLayout,
    ) -> usize {
        let w = dst.len();
        // `pmaddwd` multiplies signed words. A 16-bit coefficient of 32768 or more
        // reads as itself minus 65536; `fix` adds the missing `sample << 16`.
        let kv = by_slot::<V>(lay, k.yr, k.yg, k.yb);
        let wrapped = |c: i32| (c >= 32768) as i32;
        let fix = by_slot::<V>(lay, wrapped(k.yr), wrapped(k.yg), wrapped(k.yb));
        let off = V::splat16(k.yoff as i16);
        let mut x = 0;
        // Each iteration reads src[x * BPP..(x + V::N) * BPP] and writes dst[x..x + V::N].
        while x + V::N <= w {
            let p = src.as_ptr().add(x * BPP);
            let q0 = y_quarter::<V, SHIFT, BPP>(p, 0, kv, fix);
            let q1 = y_quarter::<V, SHIFT, BPP>(p, 1, kv, fix);
            let q2 = y_quarter::<V, SHIFT, BPP>(p, 2, kv, fix);
            let q3 = y_quarter::<V, SHIFT, BPP>(p, 3, kv, fix);
            let (lo, hi) = (q0.packs32(q1).add16(off), q2.packs32(q3).add16(off));
            lo.packus16(hi).fix4().store(dst.as_mut_ptr().add(x));
            x += V::N;
        }
        x
    }

    tiered!(y_row = rgb_to_y [SHIFT: i32, BPP: usize] (k: &Rgb2Yuv, src: &[u8], dst: &mut [u8], lay: RgbLayout));

    pub(super) fn rgb_to_y_row(t: Tier, k: &Rgb2Yuv, src: &[u8], lay: RgbLayout, dst: &mut [u8]) -> usize {
        if !layout_ok(lay) || !tier_ok(t, lay.bpp) {
            return 0;
        }
        assert!(src.len() >= dst.len() * lay.bpp);
        // SAFETY: the length is asserted above, the layout was checked, the caller
        // checked `k.simd`, and `t` comes from `cpu::tier` / `cpu::available`.
        unsafe {
            match (k.yshift, lay.bpp) {
                (16, 3) => y_row::<16, 3>(t, k, src, dst, lay),
                (16, _) => y_row::<16, 4>(t, k, src, dst, lay),
                (15, 3) => y_row::<15, 3>(t, k, src, dst, lay),
                (15, _) => y_row::<15, 4>(t, k, src, dst, lay),
                _ => 0,
            }
        }
    }

    /// The component sums of quarter `i` of the block at `p0` (plus the one at `p1`)
    /// as 16-bit words, four per pixel: the first and the second half of every lane.
    #[inline(always)]
    unsafe fn uv_words<V: Simd, const BPP: usize>(p0: *const u8, p1: Option<*const u8>, i: usize) -> (V, V) {
        let zero = V::zero();
        let px = load_px::<V, BPP>(p0, i);
        let (mut lo, mut hi) = (px.unpacklo8(zero), px.unpackhi8(zero));
        if let Some(p1) = p1 {
            let px = load_px::<V, BPP>(p1, i);
            lo = lo.add16(px.unpacklo8(zero));
            hi = hi.add16(px.unpackhi8(zero));
        }
        (lo, hi)
    }

    /// Round the dot products of blocks of `2^log` pixels and divide by the block size.
    #[inline(always)]
    unsafe fn uv_scale<V: Simd>(d: V, log: i32) -> V {
        d.add32(V::splat32(((1 << 14) + super::RGB_BIAS) << log)).sra32(15 + log)
    }

    /// One chroma plane of horizontally halved blocks: `V::N / 2` samples in the low
    /// 8 bytes of the lanes, ordered as `store_half_pairs` expects. `w` holds the
    /// words of the four quarters.
    #[inline(always)]
    unsafe fn uv_halved<V: Simd>(w: &[(V, V); 4], c: V, log: i32) -> V {
        // Two blocks per lane and quarter, each as the two halves of its dot product.
        let h = [
            w[0].0.unpacklo64(w[0].1).add16(w[0].0.unpackhi64(w[0].1)).madd(c),
            w[1].0.unpacklo64(w[1].1).add16(w[1].0.unpackhi64(w[1].1)).madd(c),
            w[2].0.unpacklo64(w[2].1).add16(w[2].0.unpackhi64(w[2].1)).madd(c),
            w[3].0.unpacklo64(w[3].1).add16(w[3].0.unpackhi64(w[3].1)).madd(c),
        ];
        let a = uv_scale(pair_sums(h[0], h[1]), log);
        let b = uv_scale(pair_sums(h[2], h[3]), log);
        let s = a.packs32(b).add16(V::splat16(128));
        s.packus16(s)
    }

    /// One chroma plane at full horizontal resolution: `V::N` samples in order.
    #[inline(always)]
    unsafe fn uv_full<V: Simd>(w: &[(V, V); 4], c: V, log: i32) -> V {
        let mid = V::splat16(128);
        let q0 = uv_scale(pair_sums(w[0].0.madd(c), w[0].1.madd(c)), log);
        let q1 = uv_scale(pair_sums(w[1].0.madd(c), w[1].1.madd(c)), log);
        let q2 = uv_scale(pair_sums(w[2].0.madd(c), w[2].1.madd(c)), log);
        let q3 = uv_scale(pair_sums(w[3].0.madd(c), w[3].1.madd(c)), log);
        q0.packs32(q1).add16(mid).packus16(q2.packs32(q3).add16(mid)).fix4()
    }

    /// # Safety
    /// `row0` (and `row1`) must hold `w * BPP` bytes, `u` and `v` `w` (`HSUB`:
    /// `ceil(w / 2)`) samples; `lay` passes `layout_ok` with `BPP` bytes per pixel.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rgb_to_uv<V: Simd, const HSUB: bool, const BPP: usize>(
        k: &Rgb2Yuv,
        row0: &[u8],
        row1: Option<&[u8]>,
        w: usize,
        u: &mut [u8],
        v: &mut [u8],
        lay: RgbLayout,
    ) -> usize {
        let ku = by_slot::<V>(lay, k.ur, k.ug, k.ub);
        let kv = by_slot::<V>(lay, k.vr, k.vg, k.vb);
        let log = HSUB as i32 + row1.is_some() as i32;
        let mut x = 0;
        // Each iteration reads V::N pixels at x from row0 (and row1) and writes
        // V::N / 2 (HSUB) or V::N samples at x / 2 or x to u and v.
        while x + V::N <= w {
            let p0 = row0.as_ptr().add(x * BPP);
            let p1 = row1.map(|r| r[x * BPP..].as_ptr());
            let words = [
                uv_words::<V, BPP>(p0, p1, 0),
                uv_words::<V, BPP>(p0, p1, 1),
                uv_words::<V, BPP>(p0, p1, 2),
                uv_words::<V, BPP>(p0, p1, 3),
            ];
            if HSUB {
                uv_halved(&words, ku, log).store_half_pairs(u.as_mut_ptr().add(x / 2));
                uv_halved(&words, kv, log).store_half_pairs(v.as_mut_ptr().add(x / 2));
            } else {
                uv_full(&words, ku, log).store(u.as_mut_ptr().add(x));
                uv_full(&words, kv, log).store(v.as_mut_ptr().add(x));
            }
            x += V::N;
        }
        if HSUB {
            x / 2
        } else {
            x
        }
    }

    tiered!(uv_row = rgb_to_uv [HSUB: bool, BPP: usize]
        (k: &Rgb2Yuv, row0: &[u8], row1: Option<&[u8]>, w: usize, u: &mut [u8], v: &mut [u8], lay: RgbLayout));

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rgb_to_uv_row(
        t: Tier,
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
        if !layout_ok(lay) || !tier_ok(t, lay.bpp) {
            return 0;
        }
        let cwidth = if hsub { w.div_ceil(2) } else { w };
        assert!(row0.len() >= w * lay.bpp && row1.is_none_or(|r| r.len() >= w * lay.bpp));
        assert!(u.len() >= cwidth && v.len() >= cwidth);
        // SAFETY: the lengths are asserted above, the layout was checked, the caller
        // checked `k.simd`, and `t` comes from `cpu::tier` / `cpu::available`.
        unsafe {
            match (hsub, lay.bpp) {
                (true, 3) => uv_row::<true, 3>(t, k, row0, row1, w, u, v, lay),
                (true, _) => uv_row::<true, 4>(t, k, row0, row1, w, u, v, lay),
                (false, 3) => uv_row::<false, 3>(t, k, row0, row1, w, u, v, lay),
                (false, _) => uv_row::<false, 4>(t, k, row0, row1, w, u, v, lay),
            }
        }
    }

    // ---- plane helpers ----

    /// The rounded means of the `V::N / 2` pairs at `a` (2 x 2 blocks with `b`), as words.
    #[inline(always)]
    unsafe fn halve_part<V: Simd>(a: *const u8, b: Option<*const u8>) -> V {
        let low_byte = V::splat16(0x00ff);
        let s = V::load(a);
        let (even, odd) = (s.and(low_byte), s.srl16(8));
        match b {
            Some(b) => {
                let t = V::load(b);
                even.add16(odd).add16(t.and(low_byte)).add16(t.srl16(8)).add16(V::splat16(2)).srl16(2)
            }
            None => even.avg16(odd),
        }
    }

    /// # Safety
    /// `a` (and `b`) must hold `w` bytes and `dst` `w / 2`.
    #[inline(always)]
    unsafe fn halve<V: Simd>(a: &[u8], b: Option<&[u8]>, w: usize, dst: &mut [u8]) -> usize {
        let mut x = 0;
        // Each iteration reads 2 * V::N bytes at x and writes V::N bytes at x / 2.
        while x + 2 * V::N <= w {
            let pa = a.as_ptr().add(x);
            let lo = halve_part::<V>(pa, b.map(|b| b[x..].as_ptr()));
            let hi = halve_part::<V>(pa.add(V::N), b.map(|b| b[x + V::N..].as_ptr()));
            lo.packus16(hi).fix2().store(dst.as_mut_ptr().add(x / 2));
            x += 2 * V::N;
        }
        x / 2
    }

    tiered!(halve_t = halve [] (a: &[u8], b: Option<&[u8]>, w: usize, dst: &mut [u8]));

    pub(super) fn halve_row(t: Tier, rows: &[&[u8]], w: usize, dst: &mut [u8]) -> usize {
        let (a, b) = match rows {
            [a] => (*a, None),
            [a, b] => (*a, Some(*b)),
            _ => return 0,
        };
        assert!(a.len() >= w && b.is_none_or(|r| r.len() >= w) && dst.len() >= w / 2);
        // SAFETY: the lengths are asserted above; `t` comes from `cpu::tier` /
        // `cpu::available`; no 3 byte pixels are involved.
        unsafe { halve_t(t, a, b, w, dst) }
    }

    /// # Safety
    /// None beyond the tier: all accesses are bounded by the slice lengths.
    #[inline(always)]
    unsafe fn deinterleave<V: Simd>(src: &[u8], a: &mut [u8], b: &mut [u8]) -> usize {
        let n = a.len().min(b.len()).min(src.len() / 2);
        let low_byte = V::splat16(0x00ff);
        let mut x = 0;
        // Reads src[2x..2x + 2 * V::N], writes a[x..x + V::N] and b[x..x + V::N].
        while x + V::N <= n {
            let s0 = V::load(src.as_ptr().add(2 * x));
            let s1 = V::load(src.as_ptr().add(2 * x + V::N));
            s0.and(low_byte).packus16(s1.and(low_byte)).fix2().store(a.as_mut_ptr().add(x));
            s0.srl16(8).packus16(s1.srl16(8)).fix2().store(b.as_mut_ptr().add(x));
            x += V::N;
        }
        x
    }

    tiered!(deinterleave_t = deinterleave [] (src: &[u8], a: &mut [u8], b: &mut [u8]));

    pub(super) fn deinterleave_row(t: Tier, src: &[u8], a: &mut [u8], b: &mut [u8]) -> usize {
        // SAFETY: `t` comes from `cpu::tier` / `cpu::available`; no 3 byte pixels.
        unsafe { deinterleave_t(t, src, a, b) }
    }

    /// # Safety
    /// None beyond the tier: all accesses are bounded by the slice lengths.
    #[inline(always)]
    unsafe fn interleave<V: Simd>(a: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
        let n = a.len().min(b.len()).min(dst.len() / 2);
        let mut x = 0;
        // Reads a[x..x + V::N] and b[x..x + V::N], writes dst[2x..2x + 2 * V::N].
        while x + V::N <= n {
            let (va, vb) = (V::load(a.as_ptr().add(x)), V::load(b.as_ptr().add(x)));
            let q = dst.as_mut_ptr().add(2 * x);
            va.unpacklo8(vb).store_lanes(q, [0, 32]);
            va.unpackhi8(vb).store_lanes(q, [16, 48]);
            x += V::N;
        }
        x
    }

    tiered!(interleave_t = interleave [] (a: &[u8], b: &[u8], dst: &mut [u8]));

    pub(super) fn interleave_row(t: Tier, a: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
        // SAFETY: `t` comes from `cpu::tier` / `cpu::available`; no 3 byte pixels.
        unsafe { interleave_t(t, a, b, dst) }
    }

    /// Reorder pixels with one `pshufb` per lane. A lane takes four pixels (five when
    /// both sides have 3 byte pixels); bytes of a 16 byte store that lie past them are
    /// rewritten by the next step or by the caller's scalar tail, and no store reaches
    /// past the last pixel both rows have.
    ///
    /// # Safety
    /// SSSE3 or AVX2 as `V` requires; both layouts pass `layout_ok` and any alpha
    /// position is inside its pixel.
    #[inline(always)]
    unsafe fn shuffle<V: Simd>(src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout) -> usize {
        let per_lane = if sl.bpp == 3 && dl.bpp == 3 { 5 } else { 4 };
        let (mut mask, mut fill) = ([0x80u8; 16], [0u8; 16]);
        for j in 0..per_lane {
            let (s, d) = (j * sl.bpp, j * dl.bpp);
            mask[d + dl.r] = (s + sl.r) as u8;
            mask[d + dl.g] = (s + sl.g) as u8;
            mask[d + dl.b] = (s + sl.b) as u8;
            if let Some(a) = dl.a {
                match sl.a {
                    Some(i) => mask[d + a] = (s + i) as u8,
                    None => {
                        mask[d + a] = 0x80;
                        fill[d + a] = 255;
                    }
                }
            }
        }
        let (mask, fill) = (V::lanes([mask; 2]), V::lanes([fill; 2]));
        let w = (src.len() / sl.bpp).min(dst.len() / dl.bpp);
        let (s_end, d_end) = (src.len(), w * dl.bpp);
        let lanes = V::N / 16;
        let (s_lane, d_lane) = (per_lane * sl.bpp, per_lane * dl.bpp);
        let step = per_lane * lanes;
        let mut x = 0;
        // The last lane's 16 byte load and store start `(lanes - 1) * lane size` in.
        while x * sl.bpp + (lanes - 1) * s_lane + 16 <= s_end && x * dl.bpp + (lanes - 1) * d_lane + 16 <= d_end {
            let v = V::load_lanes(src.as_ptr().add(x * sl.bpp), [0, s_lane]);
            v.shuffle8(mask).or(fill).store_lanes(dst.as_mut_ptr().add(x * dl.bpp), [0, d_lane]);
            x += step;
        }
        x
    }

    pub(super) fn shuffle_row(t: Tier, src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout) -> usize {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout) -> usize {
            shuffle::<Y>(src, sl, dst, dl)
        }
        #[target_feature(enable = "ssse3")]
        unsafe fn ssse3(src: &[u8], sl: RgbLayout, dst: &mut [u8], dl: RgbLayout) -> usize {
            shuffle::<X<true>>(src, sl, dst, dl)
        }
        // The scalar code leaves the fourth byte of a pixel without alpha untouched.
        let alpha_ok = |l: RgbLayout| l.a.is_none_or(|a| a < l.bpp);
        if !layout_ok(sl) || !layout_ok(dl) || !alpha_ok(sl) || !alpha_ok(dl) || (dl.bpp == 4 && dl.a.is_none()) {
            return 0;
        }
        // SAFETY: the layouts were checked and `t` comes from `cpu::tier` /
        // `cpu::available`, so the instructions of the selected arm exist.
        unsafe {
            match t {
                Tier::Avx2 => avx2(src, sl, dst, dl),
                Tier::Ssse3 | Tier::Sse41 => ssse3(src, sl, dst, dl),
                Tier::Sse2 | Tier::Scalar => 0,
            }
        }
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
    const MODELS: [YuvModel; 3] = [YuvModel::Arith, YuvModel::Table, YuvModel::Full];
    const WIDTHS: [usize; 18] = [1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 100, 129, 257];

    /// The x86-64 tiers this CPU can run, each compared with the scalar code below
    /// (so the SSE2 and SSSE3 kernels are tested on an AVX2 machine as well). Other
    /// targets have one fixed vector path, which ignores the tier.
    fn tiers() -> Vec<Tier> {
        if cfg!(target_arch = "x86_64") {
            crate::cpu::available().collect()
        } else {
            vec![Tier::Scalar]
        }
    }

    #[test]
    fn default_tier_is_the_best_available() {
        assert!(tiers().contains(&level()));
    }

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
            for m in MODELS {
                assert!(Yuv2Rgb::new(&c, m).simd, "{c:?} {m:?}");
            }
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
        for (color, model) in colors().into_iter().flat_map(|c| MODELS.map(|m| (c, m))) {
            let k = Yuv2Rgb::new(&color, model);
            for lay in LAYOUTS {
                for &w in &WIDTHS {
                    for cw in 0..=2usize {
                        let cwidth = (w + (1 << cw) - 1) >> cw;
                        let (y, u, v) = (rng.bytes(w), rng.bytes(cwidth), rng.bytes(cwidth));
                        let mut fast = vec![7u8; w * lay.bpp];
                        let mut slow = vec![9u8; w * lay.bpp];
                        yuv_to_rgb_row(&k, &y, &u, &v, cw, &mut fast, lay);
                        yuv_to_rgb_row_scalar(&k, &y, &u, &v, cw, &mut slow, lay, 0);
                        assert_eq!(fast, slow, "{model:?} {color:?} {lay:?} w={w} cw={cw}");
                        for t in tiers() {
                            fast.fill(7);
                            yuv_to_rgb_row_at(t, &k, &y, &u, &v, cw, &mut fast, lay);
                            assert_eq!(fast, slow, "{t:?} {color:?} {lay:?} w={w} cw={cw}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn yuv_to_rgb_row_pair_matches_scalar() {
        let mut rng = Rng(0x0bad_cafe_dead_beef);
        for (color, model) in colors().into_iter().flat_map(|c| MODELS.map(|m| (c, m))) {
            let k = Yuv2Rgb::new(&color, model);
            for lay in LAYOUTS {
                for &w in &WIDTHS {
                    let (y0, y1) = (rng.bytes(w), rng.bytes(w));
                    let (u, v) = (rng.bytes(w.div_ceil(2)), rng.bytes(w.div_ceil(2)));
                    let (mut f0, mut f1) = (vec![7u8; w * lay.bpp], vec![7u8; w * lay.bpp]);
                    let (mut s0, mut s1) = (vec![9u8; w * lay.bpp], vec![9u8; w * lay.bpp]);
                    yuv_to_rgb_row_pair(&k, [&y0, &y1], &u, &v, [&mut f0, &mut f1], lay);
                    yuv_to_rgb_row_scalar(&k, &y0, &u, &v, 1, &mut s0, lay, 0);
                    yuv_to_rgb_row_scalar(&k, &y1, &u, &v, 1, &mut s1, lay, 0);
                    assert_eq!((&f0, &f1), (&s0, &s1), "{model:?} {color:?} {lay:?} w={w}");
                    for t in tiers() {
                        f0.fill(7);
                        f1.fill(7);
                        yuv_to_rgb_row_pair_at(t, &k, [&y0, &y1], &u, &v, [&mut f0, &mut f1], lay);
                        assert_eq!((&f0, &f1), (&s0, &s1), "{t:?} {color:?} {lay:?} w={w}");
                    }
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
                        for t in tiers() {
                            fast.fill(7);
                            rgb_to_y_row_at(t, k, &rows[0], lay, &mut fast);
                            assert_eq!(fast, slow, "luma {t:?} {color:?} {lay:?} w={w} shift={}", k.yshift);
                        }
                    }
                    for cw in 0..=2usize {
                        for nrows in 1..=4usize {
                            let refs: Vec<&[u8]> = rows[..nrows].iter().map(|r| r.as_slice()).collect();
                            let cwidth = (w + (1 << cw) - 1) >> cw;
                            let (mut fu, mut fv) = (vec![7u8; cwidth], vec![7u8; cwidth]);
                            let (mut su, mut sv) = (vec![9u8; cwidth], vec![9u8; cwidth]);
                            rgb_to_uv_row(&k, &refs, lay, cw, w, &mut fu, &mut fv);
                            rgb_to_uv_row_scalar(&k, &refs, lay, cw, w, &mut su, &mut sv, 0);
                            assert_eq!((&fu, &fv), (&su, &sv), "chroma {color:?} {lay:?} w={w} cw={cw} rows={nrows}");
                            for t in tiers() {
                                fu.fill(7);
                                fv.fill(7);
                                rgb_to_uv_row_at(t, &k, &refs, lay, cw, w, &mut fu, &mut fv);
                                assert_eq!(
                                    (&fu, &fv),
                                    (&su, &sv),
                                    "chroma {t:?} {color:?} {lay:?} w={w} cw={cw} rows={nrows}"
                                );
                            }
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
                    for t in tiers() {
                        fast.fill(7);
                        shuffle_row_at(t, &src, sl, &mut fast, dl);
                        assert_eq!(fast, slow, "{t:?} {sl:?} -> {dl:?} w={w}");
                        // A destination with room for more pixels than the source has
                        // (and the reverse): nothing past the common width is written.
                        let extra = 3;
                        let mut long = vec![7u8; (w + extra) * dl.bpp];
                        shuffle_row_at(t, &src, sl, &mut long, dl);
                        assert_eq!(long[..w * dl.bpp], slow[..], "{t:?} {sl:?} -> {dl:?} w={w} long dst");
                        assert!(long[w * dl.bpp..].iter().all(|v| *v == 7), "{t:?} {sl:?} -> {dl:?} w={w} overrun");
                        if w > extra {
                            let mut short = vec![7u8; (w - extra) * dl.bpp];
                            shuffle_row_at(t, &src, sl, &mut short, dl);
                            assert_eq!(
                                short[..],
                                slow[..(w - extra) * dl.bpp],
                                "{t:?} {sl:?} -> {dl:?} w={w} short dst"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The tiers really run vector code (a kernel that silently declined everything
    /// would pass every comparison with the scalar code).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_tiers_engage() {
        let color = ColorInfo::UNSPECIFIED;
        let (ky, kr) = (Yuv2Rgb::new(&color, YuvModel::Full), Rgb2Yuv::new(&color));
        let k16 = [Yuv2Rgb::new(&color, YuvModel::Arith), Yuv2Rgb::new(&color, YuvModel::Table)];
        let w = 64;
        let src = vec![99u8; w * 4];
        for t in tiers() {
            for lay in LAYOUTS {
                let want = match t {
                    Tier::Scalar => 0,
                    Tier::Sse2 if lay.bpp == 3 => 0,
                    _ => w,
                };
                let mut dst = vec![0u8; w * 4];
                let (mut u, mut v) = (vec![0u8; w], vec![0u8; w]);
                assert_eq!(x86::yuv_to_rgb_row(t, &ky, &src[..w], &src[..w], &src[..w], false, &mut dst, lay), want);
                assert_eq!(x86::yuv_to_rgb_row(t, &ky, &src[..w], &src[..w], &src[..w], true, &mut dst, lay), want);
                for k in &k16 {
                    assert_eq!(x86::yuv_to_rgb_row(t, k, &src[..w], &src[..w], &src[..w], true, &mut dst, lay), want);
                }
                let mut pair = vec![0u8; 2 * w * lay.bpp];
                let (d0, d1) = pair.split_at_mut(w * lay.bpp);
                let y = [&src[..w], &src[..w]];
                assert_eq!(x86::yuv_to_rgb_row_pair(t, &ky, y, &src[..w], &src[..w], [d0, d1], lay), want);
                assert_eq!(x86::rgb_to_y_row(t, &kr, &src, lay, &mut u), want, "{t:?} {lay:?}");
                assert_eq!(x86::rgb_to_uv_row(t, &kr, &[&src], lay, false, w, &mut u, &mut v), want);
                assert_eq!(x86::rgb_to_uv_row(t, &kr, &[&src, &src], lay, true, w, &mut u, &mut v), want / 2);
                let moved = x86::shuffle_row(t, &src[..w * lay.bpp], lay, &mut dst[..w * 4], LAYOUTS[2]);
                assert_eq!(moved >= w - 16, t >= Tier::Ssse3, "{t:?} {lay:?}");
            }
            let plain = if t == Tier::Scalar { 0 } else { w };
            let (mut a, mut b) = (vec![0u8; w], vec![0u8; w]);
            assert_eq!(x86::halve_row(t, &[&src[..2 * w]], 2 * w, &mut a), plain);
            assert_eq!(x86::deinterleave_row(t, &src[..2 * w], &mut a, &mut b), plain);
            let mut dst = vec![0u8; 2 * w];
            assert_eq!(x86::interleave_row(t, &a, &b, &mut dst), plain);
        }
    }

    /// Rows of every combination of the values where the clips and the rounding of
    /// the conversions sit, on every tier.
    #[test]
    fn extreme_samples_match_scalar() {
        const EDGE: [u8; 8] = [0, 1, 15, 16, 128, 235, 240, 255];
        let w = 8 * 8 * 8 + 5;
        let plane = |f: fn(usize) -> usize| -> Vec<u8> { (0..w).map(|i| EDGE[f(i) % 8]).collect() };
        let (a, b, c) = (plane(|i| i), plane(|i| i / 8), plane(|i| i / 64));
        for color in colors() {
            let (ky, kr, kg) = (Yuv2Rgb::new(&color, YuvModel::Full), Rgb2Yuv::new(&color), Rgb2Yuv::luma_only(&color));
            for lay in LAYOUTS {
                let mut rgb: Vec<u8> = vec![77; w * lay.bpp];
                for (i, px) in rgb.chunks_exact_mut(lay.bpp).enumerate() {
                    (px[lay.r], px[lay.g], px[lay.b]) = (a[i], b[i], c[i]);
                }
                for t in tiers() {
                    let (mut fast, mut slow) = (vec![7u8; w * lay.bpp], vec![9u8; w * lay.bpp]);
                    yuv_to_rgb_row_at(t, &ky, &a, &b, &c, 0, &mut fast, lay);
                    yuv_to_rgb_row_scalar(&ky, &a, &b, &c, 0, &mut slow, lay, 0);
                    assert_eq!(fast, slow, "{t:?} {color:?} {lay:?}");
                    // subsampled chroma: every (U, V) pair of the edge values under both
                    // luma samples of its pair
                    let (y2, u2, v2) = (plane(|i| i / 2 + i % 2 * 3), plane(|i| i / 8), plane(|i| i / 64));
                    for model in [YuvModel::Arith, YuvModel::Table] {
                        let k = Yuv2Rgb::new(&color, model);
                        yuv_to_rgb_row_at(t, &k, &y2, &u2, &v2, 1, &mut fast, lay);
                        yuv_to_rgb_row_scalar(&k, &y2, &u2, &v2, 1, &mut slow, lay, 0);
                        assert_eq!(fast, slow, "{t:?} {model:?} {color:?} {lay:?}");
                    }
                    for k in [&kr, &kg] {
                        let (mut fast, mut slow) = (vec![7u8; w], vec![9u8; w]);
                        rgb_to_y_row_at(t, k, &rgb, lay, &mut fast);
                        rgb_to_y_row_scalar(k, &rgb, lay, &mut slow, 0);
                        assert_eq!(fast, slow, "luma {t:?} {color:?} {lay:?} shift={}", k.yshift);
                    }
                    let (mut fu, mut fv) = (vec![7u8; w], vec![7u8; w]);
                    let (mut su, mut sv) = (vec![9u8; w], vec![9u8; w]);
                    rgb_to_uv_row_at(t, &kr, &[&rgb], lay, 0, w, &mut fu, &mut fv);
                    rgb_to_uv_row_scalar(&kr, &[&rgb], lay, 0, w, &mut su, &mut sv, 0);
                    assert_eq!((fu, fv), (su, sv), "chroma {t:?} {color:?} {lay:?}");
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
                for t in tiers() {
                    let mut tiered = vec![7u8; w.div_ceil(2)];
                    halve_row_at(t, &refs, w, &mut tiered);
                    assert_eq!(tiered, slow, "halve {t:?} w={w} rows={nrows}");
                }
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
            for t in tiers() {
                let mut tiered = vec![7u8; 2 * w];
                interleave_row_at(t, &rows[0], &rows[1], &mut tiered);
                assert_eq!(tiered, inter, "interleave {t:?} w={w}");
                let (mut a, mut b) = (vec![7u8; w], vec![7u8; w]);
                deinterleave_row_at(t, &inter, &mut a, &mut b);
                assert_eq!((&a, &b), (&rows[0], &rows[1]), "deinterleave {t:?} w={w}");
            }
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
