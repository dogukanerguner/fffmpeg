//! Pixel kernels of the encoder: block copies and averages, distortion metrics,
//! residual extraction and the half-sample interpolation filter.
//!
//! Every kernel takes raw pointers to the top-left sample of a block and a stride in
//! bytes, like the kernels of `fffmpeg-h264dsp`. The portable versions here are the
//! reference; optimised ones (`pixel_neon`, `pixel_sse2`) are bit-exact with them and are checked
//! against them by the unit tests.
use super::frame::Plane;
use super::px::*;

/// Portable reference implementations.
pub mod scalar {
    use super::super::px::*;
    use super::Plane;

    /// See `pixel::nonzero16`.
    pub fn nonzero16(v: &[Coef; 16]) -> u32 {
        v.iter().rev().fold(0, |m, &l| m << 1 | (l != 0) as u32)
    }

    /// # Safety
    /// As `pixel::sad_quads`.
    pub unsafe fn sad_quads(a: *const Px, sa: usize, b: *const Px, sb: usize) -> [u32; 4] {
        // SAFETY: the quadrants are inside the blocks.
        [0, 1, 2, 3].map(|q| unsafe {
            let (x, y) = ((q & 1) * 8, (q >> 1) * 8);
            sad(a.add(y * sa + x), sa, b.add(y * sb + x), sb, 8, 8)
        })
    }

    /// Copy a `w`x`h` block.
    ///
    /// # Safety
    /// Both blocks must be valid for `h` rows of `w` samples and must not overlap.
    #[inline(always)]
    pub unsafe fn copy(dst: *mut Px, ds: usize, src: *const Px, ss: usize, w: usize, h: usize) {
        for y in 0..h {
            // SAFETY: guaranteed by the caller.
            unsafe { std::ptr::copy_nonoverlapping(src.add(y * ss), dst.add(y * ds), w) };
        }
    }

    /// Rounded average of two `w`x`h` blocks that share the stride `ss`.
    ///
    /// # Safety
    /// All three blocks must be valid for `h` rows of `w` samples; `dst` must not overlap the sources.
    #[inline(always)]
    pub unsafe fn avg(dst: *mut Px, ds: usize, a: *const Px, b: *const Px, ss: usize, w: usize, h: usize) {
        for y in 0..h {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let (pa, pb) =
                    (std::slice::from_raw_parts(a.add(y * ss), w), std::slice::from_raw_parts(b.add(y * ss), w));
                let d = std::slice::from_raw_parts_mut(dst.add(y * ds), w);
                for x in 0..w {
                    d[x] = ((pa[x] as u16 + pb[x] as u16 + 1) >> 1) as Px;
                }
            }
        }
    }

    /// Rounded average of two blocks with independent strides (bi-prediction).
    ///
    /// # Safety
    /// As [`avg`].
    #[inline(always)]
    pub unsafe fn avg2(dst: *mut Px, ds: usize, a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) {
        for y in 0..h {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let (pa, pb) =
                    (std::slice::from_raw_parts(a.add(y * sa), w), std::slice::from_raw_parts(b.add(y * sb), w));
                let d = std::slice::from_raw_parts_mut(dst.add(y * ds), w);
                for x in 0..w {
                    d[x] = ((pa[x] as u16 + pb[x] as u16 + 1) >> 1) as Px;
                }
            }
        }
    }

    /// Sum of absolute differences of a `w`x`h` block.
    ///
    /// # Safety
    /// Both blocks must be valid for `h` rows of `w` samples.
    #[inline(always)]
    pub unsafe fn sad(a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) -> u32 {
        let mut sum = 0u32;
        for y in 0..h {
            // SAFETY: guaranteed by the caller.
            let (pa, pb) =
                unsafe { (std::slice::from_raw_parts(a.add(y * sa), w), std::slice::from_raw_parts(b.add(y * sb), w)) };
            let mut row = 0u32;
            for x in 0..w {
                row += (pa[x] as i32 - pb[x] as i32).unsigned_abs();
            }
            sum += row;
        }
        sum
    }

    /// [`satd`] against the rounded average of two blocks.
    ///
    /// # Safety
    /// All blocks must be valid for `h` rows of `W` samples.
    pub unsafe fn satd_avg<const W: usize>(
        src: *const Px,
        ss: usize,
        a: *const Px,
        b: *const Px,
        ps: usize,
        h: usize,
    ) -> u32 {
        let mut t = vec![0 as Px; W * h];
        // SAFETY: guaranteed by the caller; `t` holds `h` rows of `W` samples.
        unsafe {
            avg(t.as_mut_ptr(), W, a, b, ps, W, h);
            satd(src, ss, t.as_ptr(), W, W, h)
        }
    }

    /// [`sad`] of one source block against `N` blocks that share the stride `ps`.
    ///
    /// # Safety
    /// All blocks must be valid for `h` rows of `W` samples.
    #[inline(always)]
    pub unsafe fn sad_n<const W: usize, const N: usize>(
        src: *const Px,
        ss: usize,
        p: [*const Px; N],
        ps: usize,
        h: usize,
    ) -> [u32; N] {
        // SAFETY: same contract.
        p.map(|p| unsafe { sad(src, ss, p, ps, W, h) })
    }

    /// [`sad`] against the rounded average of two blocks.
    ///
    /// # Safety
    /// All blocks must be valid for `h` rows of `W` samples.
    #[inline(always)]
    pub unsafe fn sad_avg<const W: usize>(
        src: *const Px,
        ss: usize,
        a: *const Px,
        b: *const Px,
        ps: usize,
        h: usize,
    ) -> u32 {
        let mut sum = 0;
        for y in 0..h {
            for x in 0..W {
                // SAFETY: guaranteed by the caller.
                let (s, a, b) =
                    unsafe { (*src.add(y * ss + x) as i32, *a.add(y * ps + x) as i32, *b.add(y * ps + x) as i32) };
                sum += (s - ((a + b + 1) >> 1)).unsigned_abs();
            }
        }
        sum
    }

    /// The portable [`satd`] under the name the motion search's kernels use.
    pub use satd as satd_base;

    /// Sum of squared differences of a `w`x`h` block.
    ///
    /// # Safety
    /// Both blocks must be valid for `h` rows of `w` samples.
    #[inline(always)]
    pub unsafe fn ssd(a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) -> u32 {
        let mut sum = 0u32;
        for y in 0..h {
            // SAFETY: guaranteed by the caller.
            let (pa, pb) =
                unsafe { (std::slice::from_raw_parts(a.add(y * sa), w), std::slice::from_raw_parts(b.add(y * sb), w)) };
            let mut row = 0u32;
            for x in 0..w {
                let d = pa[x] as i32 - pb[x] as i32;
                row += (d * d) as u32;
            }
            sum += row;
        }
        sum
    }

    /// Sum of the absolute values of the 4x4 Hadamard transform of the difference, halved.
    ///
    /// # Safety
    /// Both blocks must be valid for 4 rows of 4 samples.
    #[inline(always)]
    pub unsafe fn satd4(a: *const Px, sa: usize, b: *const Px, sb: usize) -> u32 {
        let mut t = [0i32; 16];
        for y in 0..4 {
            // SAFETY: guaranteed by the caller.
            let (pa, pb) = unsafe { (&*(a.add(y * sa) as *const [Px; 4]), &*(b.add(y * sb) as *const [Px; 4])) };
            let d = [
                pa[0] as i32 - pb[0] as i32,
                pa[1] as i32 - pb[1] as i32,
                pa[2] as i32 - pb[2] as i32,
                pa[3] as i32 - pb[3] as i32,
            ];
            let (s01, d01, s23, d23) = (d[0] + d[1], d[0] - d[1], d[2] + d[3], d[2] - d[3]);
            t[4 * y] = s01 + s23;
            t[4 * y + 1] = s01 - s23;
            t[4 * y + 2] = d01 + d23;
            t[4 * y + 3] = d01 - d23;
        }
        let mut sum = 0u32;
        for x in 0..4 {
            let (s01, d01, s23, d23) = (t[x] + t[4 + x], t[x] - t[4 + x], t[8 + x] + t[12 + x], t[8 + x] - t[12 + x]);
            sum += (s01 + s23).unsigned_abs()
                + (s01 - s23).unsigned_abs()
                + (d01 + d23).unsigned_abs()
                + (d01 - d23).unsigned_abs();
        }
        sum >> 1
    }

    /// Sums and differences of four values, lowest frequency first.
    #[inline(always)]
    fn hadamard4(v: [i32; 4]) -> [i32; 4] {
        let (a, b, c, d) = (v[0] + v[1], v[2] + v[3], v[0] - v[1], v[2] - v[3]);
        [a + b, a - b, c + d, c - d]
    }

    /// [`satd`] of an `N`x`N` block (4, 8 or 16) against its prediction from `e`: the mean, the
    /// row above, the column on the left, and the row above plus the column less the corner.
    ///
    /// The source is transformed once; each prediction only has a few coefficients.
    ///
    /// # Safety
    /// `src` must be valid for `N` rows of `N` samples.
    pub unsafe fn satd_intra<const N: usize>(src: *const Px, ss: usize, e: &super::Edge) -> [u32; 4] {
        let part = |v: &[Px; 16], i: usize| hadamard4([0, 1, 2, 3].map(|k| 4 * v[i + k] as i32));
        let mut sum = [0u32; 4];
        for y in (0..N).step_by(4) {
            let left = part(&e.left, y);
            for x in (0..N).step_by(4) {
                let top = part(&e.top, x);
                // SAFETY: guaranteed by the caller.
                let rows = [0, 1, 2, 3].map(|k| unsafe {
                    let r = &*(src.add((y + k) * ss + x) as *const [Px; 4]);
                    hadamard4(r.map(|v| v as i32))
                });
                for u in 0..4 {
                    let col = hadamard4(rows.map(|r| r[u]));
                    for v in 0..4 {
                        let t = if v == 0 { top[u] } else { 0 };
                        let l = if u == 0 { left[v] } else { 0 };
                        let one = |c: i32| if u + v == 0 { 16 * c } else { 0 };
                        let pred = [one(e.dc as i32), t, l, t + l - one(e.corner as i32)];
                        for (sum, p) in sum.iter_mut().zip(pred) {
                            *sum += (col[v] - p).unsigned_abs();
                        }
                    }
                }
            }
        }
        sum.map(|s| s >> 1)
    }

    /// SATD of a `w`x`h` block (multiples of 4) as the sum over its 4x4 blocks.
    ///
    /// # Safety
    /// Both blocks must be valid for `h` rows of `w` samples.
    #[inline(always)]
    pub unsafe fn satd(a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) -> u32 {
        let mut sum = 0;
        for y in (0..h).step_by(4) {
            for x in (0..w).step_by(4) {
                // SAFETY: guaranteed by the caller.
                sum += unsafe { satd4(a.add(y * sa + x), sa, b.add(y * sb + x), sb) };
            }
        }
        sum
    }

    /// Sum of the absolute values of the 8x8 Hadamard transform of the difference,
    /// normalised like [`satd4`] (`(sum + 2) >> 2`).
    ///
    /// # Safety
    /// Both blocks must be valid for 8 rows of 8 samples.
    #[inline(always)]
    pub unsafe fn sa8d8(a: *const Px, sa: usize, b: *const Px, sb: usize) -> u32 {
        let mut t = [[0i32; 8]; 8];
        #[inline(always)]
        fn h8(d: [i32; 8]) -> [i32; 8] {
            let a = [
                d[0] + d[1],
                d[0] - d[1],
                d[2] + d[3],
                d[2] - d[3],
                d[4] + d[5],
                d[4] - d[5],
                d[6] + d[7],
                d[6] - d[7],
            ];
            let b = [
                a[0] + a[2],
                a[1] + a[3],
                a[0] - a[2],
                a[1] - a[3],
                a[4] + a[6],
                a[5] + a[7],
                a[4] - a[6],
                a[5] - a[7],
            ];
            [b[0] + b[4], b[1] + b[5], b[2] + b[6], b[3] + b[7], b[0] - b[4], b[1] - b[5], b[2] - b[6], b[3] - b[7]]
        }
        for y in 0..8 {
            // SAFETY: guaranteed by the caller.
            let (pa, pb) = unsafe { (&*(a.add(y * sa) as *const [Px; 8]), &*(b.add(y * sb) as *const [Px; 8])) };
            let mut d = [0i32; 8];
            for x in 0..8 {
                d[x] = pa[x] as i32 - pb[x] as i32;
            }
            t[y] = h8(d);
        }
        let mut sum = 0u32;
        for x in 0..8 {
            let col = h8([t[0][x], t[1][x], t[2][x], t[3][x], t[4][x], t[5][x], t[6][x], t[7][x]]);
            for v in col {
                sum += v.unsigned_abs();
            }
        }
        (sum + 2) >> 2
    }

    /// [`sa8d8`] summed over the 8x8 blocks of a `w`x`h` block (multiples of 8).
    ///
    /// # Safety
    /// Both blocks must be valid for `h` rows of `w` samples.
    #[inline(always)]
    pub unsafe fn sa8d(a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) -> u32 {
        let mut sum = 0;
        for y in (0..h).step_by(8) {
            for x in (0..w).step_by(8) {
                // SAFETY: guaranteed by the caller.
                sum += unsafe { sa8d8(a.add(y * sa + x), sa, b.add(y * sb + x), sb) };
            }
        }
        sum
    }

    /// Residual `src - pred` of an `N`x`N` block, raster order.
    ///
    /// # Safety
    /// Both blocks must be valid for `N` rows of `N` samples; `out` for `N * N` values.
    #[inline(always)]
    pub unsafe fn diff<const N: usize>(src: *const Px, ss: usize, pred: *const Px, ps: usize, out: *mut Coef) {
        for y in 0..N {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let (a, b) = (&*(src.add(y * ss) as *const [Px; N]), &*(pred.add(y * ps) as *const [Px; N]));
                let o = &mut *(out.add(y * N) as *mut [Coef; N]);
                for x in 0..N {
                    o[x] = a[x] as Coef - b[x] as Coef;
                }
            }
        }
    }

    /// Residual of a 4x4 block followed by the forward core transform.
    ///
    /// # Safety
    /// Both blocks must be valid for 4 rows of 4 samples; `out` for 16 values.
    #[inline(always)]
    pub unsafe fn sub_dct4(src: *const Px, ss: usize, pred: *const Px, ps: usize, out: *mut Coef) {
        // SAFETY: same contract.
        unsafe {
            diff::<4>(src, ss, pred, ps, out);
            super::super::transform::fdct4(&mut *(out as *mut [Coef; 16]));
        }
    }

    /// Quantise sixteen coefficients in place; returns the number of non-zero levels.
    #[inline(always)]
    pub fn quant16(coef: &mut [Coef; 16], mf: &[u16; 16], bias: u32, shift: u32) -> u32 {
        super::super::transform::quant(coef, mf, bias, shift)
    }

    /// Sum and sum of squares of a `w`x`h` block (for variance).
    ///
    /// # Safety
    /// The block must be valid for `h` rows of `w` samples.
    #[inline(always)]
    pub unsafe fn var_sums(a: *const Px, sa: usize, w: usize, h: usize) -> (u32, u32) {
        let (mut s, mut ss) = (0u32, 0u32);
        for y in 0..h {
            // SAFETY: guaranteed by the caller.
            let p = unsafe { std::slice::from_raw_parts(a.add(y * sa), w) };
            for &v in p {
                s += v as u32;
                ss += v as u32 * v as u32;
            }
        }
        (s, ss)
    }

    #[inline(always)]
    fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
        a - 5 * b + 20 * c + 20 * d - 5 * e + f
    }

    /// The four 4x4 blocks of an 8x8 block through [`sub_dct4`], in coding order.
    ///
    /// # Safety
    /// Both blocks must be valid for 8 rows of 8 samples, `out` for 64 values.
    pub unsafe fn sub_dct4x4(src: *const Px, ss: usize, pred: *const Px, ps: usize, out: *mut Coef) {
        for b in 0..4 {
            let (x, y) = (4 * (b & 1), 4 * (b >> 1));
            // SAFETY: a quarter of the caller's blocks.
            unsafe { sub_dct4(src.add(y * ss + x), ss, pred.add(y * ps + x), ps, out.add(16 * b)) }
        }
    }

    /// Which 8x8 quadrants (bit `q`) of the 16x16 residual have a 4x4 transform coefficient
    /// beyond `limit`: see `QuantTables::dead4`.
    ///
    /// # Safety
    /// Both blocks must be valid for 16 rows of 16 samples.
    pub unsafe fn alive_quads(src: *const Px, ss: usize, pred: *const Px, ps: usize, limit: [Coef; 3]) -> u8 {
        (0..4).fold(0, |m, q| {
            let (x, y) = (8 * (q & 1), 8 * (q >> 1));
            let mut c = [0 as Coef; 64];
            // SAFETY: a quarter of the caller's blocks; `c` holds 64 values.
            unsafe { sub_dct4x4(src.add(y * ss + x), ss, pred.add(y * ps + x), ps, c.as_mut_ptr()) };
            let alive = c.iter().enumerate().any(|(i, c)| c.abs() > limit[(i & 1) + (i >> 2 & 1)]);
            m | (alive as u8) << q
        })
    }

    /// Halve two rows: every output sample is the rounded mean of a 2x2 square, in 8 bits.
    pub fn halve_rows(dst: &mut [u8], a: &[Px], b: &[Px]) {
        for (x, d) in dst.iter_mut().enumerate() {
            *d = ((a[2 * x] as u16 + a[2 * x + 1] as u16 + b[2 * x] as u16 + b[2 * x + 1] as u16 + (2 << MORE))
                >> (2 + MORE)) as u8;
        }
    }

    /// Compute rows `y0..y1` of the three half-sample planes from the full-sample plane
    /// (clause 8.4.2.2.1): `planes[1]` = horizontal half sample to the right of each full
    /// sample, `planes[2]` = vertical half sample below it, `planes[3]` = the centre.
    /// All columns from `-(pad - 3)` to `w + pad - 3` are produced.
    ///
    /// The full-sample plane must be final and border-extended for rows `y0 - 2 ..= y1 + 2`.
    pub fn hpel_filter(planes: [&Plane; 4], y0: isize, y1: isize) {
        let p = &planes[0];
        let stride = p.stride as isize;
        let x0 = -(p.pad as isize - 3);
        let n = p.w + 2 * p.pad - 6;
        let mut mid = vec![0 as Coef; n + 8];
        for y in y0..y1 {
            // SAFETY: the rows `y - 2 ..= y + 3` and the columns `x0 - 2 .. x0 + n + 3` are
            // inside the padded planes (callers keep `y` within `-(pad - 3) .. h + pad - 3`);
            // the destination rows are owned by the caller (see `Plane`'s invariant).
            unsafe {
                let src = p.at(x0, y) as *const Px;
                let dh = planes[1].at(x0, y);
                let dv = planes[2].at(x0, y);
                let dc = planes[3].at(x0, y);
                // Vertical filter, kept unrounded for the centre position. Three extra
                // columns on each side feed the horizontal pass of the centre.
                for x in -2..n as isize + 3 {
                    let s = src.offset(x);
                    let v = tap6(
                        *s.offset(-2 * stride) as i32,
                        *s.offset(-stride) as i32,
                        *s as i32,
                        *s.offset(stride) as i32,
                        *s.offset(2 * stride) as i32,
                        *s.offset(3 * stride) as i32,
                    );
                    mid[(x + 2) as usize] = v as Coef;
                }
                for x in 0..n {
                    let s = src.add(x);
                    let h = tap6(
                        *s.offset(-2) as i32,
                        *s.offset(-1) as i32,
                        *s as i32,
                        *s.offset(1) as i32,
                        *s.offset(2) as i32,
                        *s.offset(3) as i32,
                    );
                    *dh.add(x) = ((h + 16) >> 5).clamp(0, MAX) as Px;
                    *dv.add(x) = ((mid[x + 2] as i32 + 16) >> 5).clamp(0, MAX) as Px;
                    let c = tap6(
                        mid[x] as i32,
                        mid[x + 1] as i32,
                        mid[x + 2] as i32,
                        mid[x + 3] as i32,
                        mid[x + 4] as i32,
                        mid[x + 5] as i32,
                    );
                    *dc.add(x) = ((c + 512) >> 10).clamp(0, MAX) as Px;
                }
            }
        }
    }
}

use super::simd;

pub use scalar::diff;

/// The distortion kernels of the motion search, one implementation per instruction set
/// that is chosen at run time. Widths `W` are 8 or 16, heights 8 or 16.
///
/// Every method's contract: the processor has the instruction set of the implementation,
/// and all blocks are valid for `h` rows of `W` samples.
pub trait Kernels {
    /// SAD of one source block against `N` blocks that share the stride `ps`.
    ///
    /// # Safety
    /// See [`Kernels`].
    unsafe fn sad_n<const W: usize, const N: usize>(
        src: *const Px,
        ss: usize,
        p: [*const Px; N],
        ps: usize,
        h: usize,
    ) -> [u32; N];
    /// SAD against the rounded average of `a` and `b`.
    ///
    /// # Safety
    /// See [`Kernels`].
    unsafe fn sad_avg<const W: usize>(
        src: *const Px,
        ss: usize,
        a: *const Px,
        b: *const Px,
        ps: usize,
        h: usize,
    ) -> u32;
    /// As [`scalar::satd`].
    ///
    /// # Safety
    /// See [`Kernels`].
    unsafe fn satd<const W: usize>(src: *const Px, ss: usize, a: *const Px, ps: usize, h: usize) -> u32;
    /// SATD against the rounded average of `a` and `b`.
    ///
    /// # Safety
    /// See [`Kernels`].
    unsafe fn satd_avg<const W: usize>(
        src: *const Px,
        ss: usize,
        a: *const Px,
        b: *const Px,
        ps: usize,
        h: usize,
    ) -> u32;
}

/// The kernels every processor of the architecture runs.
pub struct Base;

impl Kernels for Base {
    #[inline(always)]
    unsafe fn sad_n<const W: usize, const N: usize>(
        src: *const Px,
        ss: usize,
        p: [*const Px; N],
        ps: usize,
        h: usize,
    ) -> [u32; N] {
        // SAFETY: same contract.
        unsafe { simd::sad_n::<W, N>(src, ss, p, ps, h) }
    }
    #[inline(always)]
    unsafe fn sad_avg<const W: usize>(
        src: *const Px,
        ss: usize,
        a: *const Px,
        b: *const Px,
        ps: usize,
        h: usize,
    ) -> u32 {
        // SAFETY: same contract.
        unsafe { simd::sad_avg::<W>(src, ss, a, b, ps, h) }
    }
    #[inline(always)]
    unsafe fn satd<const W: usize>(src: *const Px, ss: usize, a: *const Px, ps: usize, h: usize) -> u32 {
        // SAFETY: same contract.
        unsafe { simd::satd_base(src, ss, a, ps, W, h) }
    }
    #[inline(always)]
    unsafe fn satd_avg<const W: usize>(
        src: *const Px,
        ss: usize,
        a: *const Px,
        b: *const Px,
        ps: usize,
        h: usize,
    ) -> u32 {
        // SAFETY: same contract.
        unsafe { simd::satd_avg::<W>(src, ss, a, b, ps, h) }
    }
}

/// Copy a `w`x`h` block.
///
/// # Safety
/// As [`scalar::copy`].
#[inline(always)]
pub unsafe fn copy(dst: *mut Px, ds: usize, src: *const Px, ss: usize, w: usize, h: usize) {
    // SAFETY: same contract; the fixed-size copies cover exactly `w` samples per row.
    unsafe {
        match w {
            16 => {
                for y in 0..h {
                    *(dst.add(y * ds) as *mut [Px; 16]) = *(src.add(y * ss) as *const [Px; 16]);
                }
            }
            8 => {
                for y in 0..h {
                    *(dst.add(y * ds) as *mut [Px; 8]) = *(src.add(y * ss) as *const [Px; 8]);
                }
            }
            4 => {
                for y in 0..h {
                    *(dst.add(y * ds) as *mut [Px; 4]) = *(src.add(y * ss) as *const [Px; 4]);
                }
            }
            _ => scalar::copy(dst, ds, src, ss, w, h),
        }
    }
}

/// Rounded average of two `w`x`h` blocks that share the stride `ss`.
///
/// # Safety
/// As [`scalar::avg`].
#[inline(always)]
pub unsafe fn avg(dst: *mut Px, ds: usize, a: *const Px, b: *const Px, ss: usize, w: usize, h: usize) {
    // SAFETY: same contract.
    unsafe { simd::avg2(dst, ds, a, ss, b, ss, w, h) }
}

/// Rounded average of two blocks with independent strides.
///
/// # Safety
/// As [`scalar::avg2`].
#[inline(always)]
pub unsafe fn avg2(dst: *mut Px, ds: usize, a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) {
    // SAFETY: same contract.
    unsafe { simd::avg2(dst, ds, a, sa, b, sb, w, h) }
}

/// Sum of absolute differences.
///
/// # Safety
/// As [`scalar::sad`].
#[inline(always)]
pub unsafe fn sad(a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: same contract.
    unsafe { simd::sad(a, sa, b, sb, w, h) }
}

/// Sum of squared differences.
///
/// # Safety
/// As [`scalar::ssd`].
#[inline(always)]
pub unsafe fn ssd(a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: same contract.
    unsafe { simd::ssd(a, sa, b, sb, w, h) }
}

/// Residual of a 4x4 block followed by the forward core transform.
///
/// # Safety
/// As [`scalar::sub_dct4`].
#[inline(always)]
pub unsafe fn sub_dct4(src: *const Px, ss: usize, pred: *const Px, ps: usize, out: *mut Coef) {
    // SAFETY: same contract.
    unsafe { simd::sub_dct4(src, ss, pred, ps, out) }
}

/// [`sub_dct4`] of the four blocks of an 8x8 block, in coding order.
///
/// # Safety
/// As [`scalar::sub_dct4x4`].
#[inline(always)]
pub unsafe fn sub_dct4x4(src: *const Px, ss: usize, pred: *const Px, ps: usize, out: *mut Coef) {
    // SAFETY: same contract.
    unsafe { simd::sub_dct4x4(src, ss, pred, ps, out) }
}

/// See [`scalar::alive_quads`].
///
/// # Safety
/// As [`scalar::alive_quads`].
#[inline(always)]
pub unsafe fn alive_quads(src: *const Px, ss: usize, pred: *const Px, ps: usize, limit: [Coef; 3]) -> u8 {
    // SAFETY: same contract; AVX2 is only used when it is there.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if super::pixel_avx2::available() {
            return super::pixel_avx2::alive_quads(src, ss, pred, ps, limit);
        }
        #[cfg(target_arch = "aarch64")]
        return simd::alive_quads(src, ss, pred, ps, limit);
        #[allow(unreachable_code)]
        scalar::alive_quads(src, ss, pred, ps, limit)
    }
}

/// See [`scalar::halve_rows`].
#[inline]
pub fn halve_rows(dst: &mut [u8], a: &[Px], b: &[Px]) {
    let n = dst.len();
    assert!(a.len() >= 2 * n && b.len() >= 2 * n);
    let done = n & !15;
    // SAFETY: `done` samples are written and `2 * done` read from each row, all within
    // the lengths just checked.
    unsafe { simd::halve_rows(dst.as_mut_ptr(), a.as_ptr(), b.as_ptr(), done) };
    scalar::halve_rows(&mut dst[done..], &a[2 * done..], &b[2 * done..]);
}

/// Quantise sixteen coefficients in place: `level = (|c| * mf + bias) >> shift`,
/// at most 2047. Returns the number of non-zero levels.
#[inline(always)]
pub fn quant16(coef: &mut [Coef; 16], mf: &[u16; 16], bias: u32, shift: u32) -> u32 {
    simd::quant16(coef, mf, bias, shift)
}

/// [`quant16`] of an 8x8 block.
#[inline(always)]
pub fn quant64(coef: &mut [Coef; 64], mf: &[u16; 64], bias: u32, shift: u32) -> u32 {
    let (c, _) = coef.as_chunks_mut::<16>();
    let (m, _) = mf.as_chunks::<16>();
    c.iter_mut().zip(m).map(|(c, m)| quant16(c, m, bias, shift)).sum()
}

/// How to quantise the residual of an 8x8 block; the fields are the parameters of [`quant16`].
#[derive(Clone, Copy)]
pub struct Quant<'a, const N: usize> {
    pub mf: &'a [u16; N],
    pub bias: u32,
    pub shift: u32,
}

/// [`sub_dct4x4`] and [`quant16`] of the four blocks. Returns the mask of the non-zero
/// levels (bit `16 * block + i`). With `DC` the DC coefficients are taken out first and
/// returned as they are.
///
/// # Safety
/// Both blocks must be valid for 8 rows of 8 samples.
#[inline(always)]
pub unsafe fn residual4<const DC: bool>(
    src: *const Px,
    ss: usize,
    pred: *const Px,
    ps: usize,
    out: &mut [Coef; 64],
    q: Quant<16>,
) -> ([Coef; 4], u64) {
    // SAFETY: same contract; AVX2 is only used when it is there.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if super::pixel_avx2::available() {
            return super::pixel_avx2::residual4::<DC>(src, ss, pred, ps, out, q);
        }
        residual4_base::<DC>(src, ss, pred, ps, out, q)
    }
}

/// The levels of four 4x4 blocks (raster order) in scan order, to `out`. Returns the masks of those that are
/// not 0, and of those that are neither 0 nor 1 nor -1 (bit `16 * block + i`).
#[inline(always)]
pub fn scan4x4(c: &[Coef; 64], out: &mut [i16; 64]) -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    if super::pixel_avx2::available() {
        // SAFETY: AVX2 is there.
        return unsafe { super::pixel_avx2::scan4x4(c, out) };
    }
    scan4x4_base(c, out)
}

/// [`scan4x4`] for every processor.
#[inline(always)]
pub fn scan4x4_base(c: &[Coef; 64], out: &mut [i16; 64]) -> (u64, u64) {
    let (mut any, mut big) = (0, 0);
    for (k, (c, o)) in c.as_chunks::<16>().0.iter().zip(out.as_chunks_mut::<16>().0).enumerate() {
        *o = super::transform::zigzag4(c);
        any |= (crate::pixel::nonzero16(o) as u64) << (16 * k);
        big |= (crate::pixel::nonzero16(&o.map(|v| (v.unsigned_abs() >> 1) as i16)) as u64) << (16 * k);
    }
    (any, big)
}

/// Dequantise the levels `c` of four 4x4 blocks with the factors `v << shift`, transform them back and add them to
/// the 8x8 samples at `dst`. With `dc` their DC levels must be 0, and these coefficients stand for them.
///
/// # Safety
/// `dst` must be valid for 8 rows of 8 samples.
#[inline(always)]
pub unsafe fn add_residual4(
    dsp: &super::px::Dsp,
    dst: *mut Px,
    stride: usize,
    c: &mut [Coef; 64],
    v: &[u8; 16],
    shift: u32,
    dc: Option<&[Coef; 4]>,
) {
    // SAFETY: same contract; AVX2 is only used when it is there.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if super::pixel_avx2::available() {
            return super::pixel_avx2::add_residual4(dsp, dst, stride, c, v, shift, dc);
        }
        add_residual4_base(dsp, dst, stride, c, v, shift, dc)
    }
}

/// # Safety
/// As [`add_residual4`].
#[inline(always)]
pub unsafe fn add_residual4_base(
    dsp: &super::px::Dsp,
    dst: *mut Px,
    stride: usize,
    c: &mut [Coef; 64],
    v: &[u8; 16],
    shift: u32,
    dc: Option<&[Coef; 4]>,
) {
    for (k, c) in c.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let dc = dc.map_or(0, |d| d[k]);
        let any = *c != [0; 16];
        if !any && dc == 0 {
            continue;
        }
        // SAFETY: the 4x4 block is inside the 8x8 one; `c` holds 16 coefficients.
        unsafe {
            let dst = dst.add((k >> 1) * 4 * stride + (k & 1) * 4);
            if any {
                super::transform::dequant4(c, v, shift, false);
                c[0] += dc;
                dsp.idct4_add(dst, stride, c.as_mut_ptr());
            } else {
                c[0] = dc;
                dsp.idct4_dc_add(dst, stride, c.as_mut_ptr());
            }
        }
    }
}

/// # Safety
/// As [`residual4`].
#[inline(always)]
unsafe fn residual4_base<const DC: bool>(
    src: *const Px,
    ss: usize,
    pred: *const Px,
    ps: usize,
    out: &mut [Coef; 64],
    q: Quant<16>,
) -> ([Coef; 4], u64) {
    // SAFETY: same contract; `out` holds 64 values.
    unsafe { sub_dct4x4(src, ss, pred, ps, out.as_mut_ptr()) };
    let (mut dc, mut mask) = ([0; 4], 0);
    for (b, c) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        if DC {
            dc[b] = std::mem::take(&mut c[0]);
        }
        if quant16(c, q.mf, q.bias, q.shift) != 0 {
            mask |= (nonzero16(c) as u64) << (16 * b);
        }
    }
    (dc, mask)
}

/// Residual, forward transform and quantisation of an 8x8 block, raster order. Returns
/// the mask of the non-zero levels.
///
/// # Safety
/// Both blocks must be valid for 8 rows of 8 samples.
#[inline(always)]
pub unsafe fn residual8(
    src: *const Px,
    ss: usize,
    pred: *const Px,
    ps: usize,
    out: &mut [Coef; 64],
    q: Quant<64>,
) -> u64 {
    // SAFETY: same contract; AVX2 is only used when it is there.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if super::pixel_avx2::available() {
            return super::pixel_avx2::residual8(src, ss, pred, ps, out, q);
        }
        residual8_base(src, ss, pred, ps, out, q)
    }
}

/// [`residual8`] of two blocks side by side.
///
/// # Safety
/// Both blocks must be valid for 8 rows of 16 samples.
#[inline(always)]
pub unsafe fn residual8_pair(
    src: *const Px,
    ss: usize,
    pred: *const Px,
    ps: usize,
    out: &mut [[Coef; 64]; 2],
    q: Quant<64>,
) -> [u64; 2] {
    // SAFETY: same contract; AVX2 is only used when it is there.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if super::pixel_avx2::available() {
            return super::pixel_avx2::residual8_pair(src, ss, pred, ps, out, q);
        }
        let [a, b] = out;
        [residual8_base(src, ss, pred, ps, a, q), residual8_base(src.add(8), ss, pred.add(8), ps, b, q)]
    }
}

/// # Safety
/// As [`residual8`].
#[inline(always)]
unsafe fn residual8_base(
    src: *const Px,
    ss: usize,
    pred: *const Px,
    ps: usize,
    out: &mut [Coef; 64],
    q: Quant<64>,
) -> u64 {
    // SAFETY: same contract; `out` holds 64 values.
    unsafe { diff::<8>(src, ss, pred, ps, out.as_mut_ptr()) };
    super::transform::fdct8(out);
    if quant64(out, q.mf, q.bias, q.shift) != 0 {
        nonzero64(out)
    } else {
        0
    }
}

/// Bit `i` of the result is set when `v[i]` is not zero.
#[inline(always)]
pub fn nonzero16(v: &[Coef; 16]) -> u32 {
    simd::nonzero16(v)
}

/// [`nonzero16`] of an 8x8 block.
#[inline(always)]
pub fn nonzero64(v: &[Coef; 64]) -> u64 {
    let (c, _) = v.as_chunks::<16>();
    c.iter().rev().fold(0, |m, c| m << 16 | nonzero16(c) as u64)
}

/// SAD of the four 8x8 quadrants of a 16x16 block.
///
/// # Safety
/// Both blocks must be valid for 16 rows of 16 samples.
#[inline(always)]
pub unsafe fn sad_quads(a: *const Px, sa: usize, b: *const Px, sb: usize) -> [u32; 4] {
    // SAFETY: same contract.
    unsafe { simd::sad_quads(a, sa, b, sb) }
}

/// SATD of one 4x4 block.
///
/// # Safety
/// As [`scalar::satd4`].
#[inline(always)]
pub unsafe fn satd4(a: *const Px, sa: usize, b: *const Px, sb: usize) -> u32 {
    // SAFETY: same contract.
    unsafe { simd::satd(a, sa, b, sb, 4, 4) }
}

/// SATD of a block as the sum over its 4x4 blocks.
///
/// # Safety
/// As [`scalar::satd`].
#[inline(always)]
pub unsafe fn satd(a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: same contract.
    unsafe { simd::satd(a, sa, b, sb, w, h) }
}

/// What an intra predicted block of up to 16x16 samples is predicted from.
pub struct Edge {
    pub top: [Px; 16],
    pub left: [Px; 16],
    pub corner: Px,
    pub dc: Px,
}

/// SATD against the DC, vertical, horizontal and gradient predictions of a block, see
/// [`scalar::satd_intra`].
///
/// # Safety
/// As [`scalar::satd_intra`].
#[inline(always)]
pub unsafe fn satd_intra<const N: usize>(src: *const Px, ss: usize, e: &Edge) -> [u32; 4] {
    // SAFETY: same contract; AVX2 is only used when it is there.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if super::pixel_avx2::available() {
            return super::pixel_avx2::satd_intra::<N>(src, ss, e);
        }
        #[cfg(target_arch = "aarch64")]
        return simd::satd_intra::<N>(src, ss, e);
        #[allow(unreachable_code)]
        scalar::satd_intra::<N>(src, ss, e)
    }
}

/// 8x8 Hadamard cost summed over the 8x8 blocks of a block.
///
/// # Safety
/// As [`scalar::sa8d`].
#[inline(always)]
pub unsafe fn sa8d(a: *const Px, sa: usize, b: *const Px, sb: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    #[cfg(target_arch = "x86_64")]
    if w == 16 {
        for y in (0..h).step_by(8) {
            // SAFETY: same contract.
            sum += unsafe { simd::sa8d_16x8(a.add(y * sa), sa, b.add(y * sb), sb) };
        }
        return sum;
    }
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            // SAFETY: same contract.
            sum += unsafe { simd::sa8d8(a.add(y * sa + x), sa, b.add(y * sb + x), sb) };
        }
    }
    sum
}

/// Sum and sum of squares of a block.
///
/// # Safety
/// As [`scalar::var_sums`].
#[inline(always)]
pub unsafe fn var_sums(a: *const Px, sa: usize, w: usize, h: usize) -> (u32, u32) {
    // SAFETY: same contract.
    unsafe { simd::var_sums(a, sa, w, h) }
}

/// Rows `y0..y1` of the three half-sample planes; see [`scalar::hpel_filter`].
pub fn hpel_filter(planes: [&Plane; 4], y0: isize, y1: isize) {
    simd::hpel_filter(planes, y0, y1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le(v: &[Px]) -> Vec<u8> {
        v.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn noise(n: usize, seed: u32, flat: bool) -> Vec<Px> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                if flat {
                    if (s >> 20) & 1 == 0 {
                        0
                    } else {
                        MAX as Px
                    }
                } else {
                    (s >> (32 - DEPTH)) as Px
                }
            })
            .collect()
    }

    #[test]
    fn transform_kernels_match_the_reference() {
        let t = super::super::transform::quant_tables();
        for (seed, flat) in [(11u32, false), (12, true), (13, false)] {
            let a = noise(64 * 8, seed, flat);
            let b = noise(64 * 8, seed + 7, flat);
            for off in 0..40 {
                let (mut x, mut y) = ([0 as Coef; 16], [0 as Coef; 16]);
                // SAFETY: 8 rows of 64 samples; the block is 4x4 at an offset below 60.
                unsafe {
                    sub_dct4(a.as_ptr().add(off), 64, b.as_ptr().add(off + 3), 64, x.as_mut_ptr());
                    scalar::sub_dct4(a.as_ptr().add(off), 64, b.as_ptr().add(off + 3), 64, y.as_mut_ptr());
                }
                assert_eq!(x, y, "sub_dct4");
                let (mut x4, mut y4) = ([0 as Coef; 64], [0 as Coef; 64]);
                // SAFETY: 8 rows of 64 samples; the block is 8x8 at an offset below 56.
                unsafe {
                    sub_dct4x4(a.as_ptr().add(off), 64, b.as_ptr().add(off + 3), 64, x4.as_mut_ptr());
                    scalar::sub_dct4x4(a.as_ptr().add(off), 64, b.as_ptr().add(off + 3), 64, y4.as_mut_ptr());
                }
                assert_eq!(x4, y4, "sub_dct4x4");
                for qp in [0u32, 7, 20, 26, 33, 44, 51] {
                    let m = (qp % 6) as usize;
                    let (pa, pb) = (a[off..].as_ptr(), b[off + 3..].as_ptr());
                    let m4 = m;
                    let mut mask = 0;
                    let shift = 15 + qp / 6;
                    let q4 = Quant { mf: &t.mf4[m], bias: (1 << shift) / 6, shift };
                    let mut want = y4;
                    for (b, c) in want.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                        scalar::quant16(c, q4.mf, q4.bias, q4.shift);
                        mask |= (scalar::nonzero16(c) as u64) << (16 * b);
                    }
                    let mut got = [1 as Coef; 64];
                    // SAFETY: as above.
                    let r = unsafe { residual4::<false>(pa, 64, pb, 64, &mut got, q4) };
                    assert_eq!((got, r), (want, ([0; 4], mask)), "residual4 qp {qp}");
                    let (mut scan, mut scan_want) = ([1i16; 64], [2i16; 64]);
                    let masks = scan4x4(&got, &mut scan);
                    assert_eq!(masks, scan4x4_base(&got, &mut scan_want));
                    assert_eq!(scan, scan_want);
                    let dsp = super::super::px::Dsp::best(8);
                    for dc in [None, Some([4000 as Coef, -300, 0, 64])] {
                        let mut l = got;
                        if dc.is_some() {
                            (0..4).for_each(|k| l[16 * k] = 0);
                        }
                        let (mut m, mut p, mut q) = (l, b.clone(), b.clone());
                        // SAFETY: as above.
                        unsafe {
                            let at = off + 3;
                            add_residual4(&dsp, p.as_mut_ptr().add(at), 64, &mut l, &t.v4[m4], qp / 6, dc.as_ref());
                            add_residual4_base(
                                &dsp,
                                q.as_mut_ptr().add(at),
                                64,
                                &mut m,
                                &t.v4[m4],
                                qp / 6,
                                dc.as_ref(),
                            );
                        }
                        assert_eq!(p, q, "add_residual4 qp {qp}");
                    }
                    // SAFETY: as above.
                    let r = unsafe { residual4::<true>(pa, 64, pb, 64, &mut got, q4) };
                    for b in 0..4 {
                        want[16 * b] = 0;
                    }
                    let dc = [0, 16, 32, 48].map(|i| y4[i]);
                    assert_eq!((got, r), (want, (dc, mask & !0x0001_0001_0001_0001)), "residual4 dc qp {qp}");
                    // SAFETY: as above.
                    unsafe { scalar::diff::<8>(pa, 64, pb, 64, want.as_mut_ptr()) };
                    super::super::transform::fdct8(&mut want);
                    let q8 = Quant { mf: &t.mf8[m], bias: (1 << (shift + 1)) / 6, shift: shift + 1 };
                    super::super::transform::quant(&mut want, q8.mf, q8.bias, q8.shift);
                    let mask = (0..64).fold(0u64, |m, i| m | ((want[i] != 0) as u64) << i);
                    // SAFETY: as above.
                    let r = unsafe { residual8(pa, 64, pb, 64, &mut got, q8) };
                    assert_eq!((got, r), (want, mask), "residual8 qp {qp}");
                    let mut two = [[0; 64]; 2];
                    // SAFETY: the buffers are larger than 16 rows of 16 samples.
                    let rs = unsafe {
                        let mut right = [0; 64];
                        let r = residual8(pa.add(8), 64, pb.add(8), 64, &mut right, q8);
                        assert_eq!(residual8_pair(pa, 64, pb, 64, &mut two, q8), [mask, r], "residual8_pair qp {qp}");
                        right
                    };
                    assert_eq!(two, [want, rs], "residual8_pair qp {qp}");
                }
                for qp in [0u32, 7, 20, 26, 33, 44, 51] {
                    // What fits in 16 bits; with more than 8 bits, the most that the transform makes
                    // of a residual (gain 6 in each direction): the quantiser has 32 bits.
                    let (least, most) = if DEPTH == 8 {
                        (i16::MIN as Coef, i16::MAX as Coef)
                    } else {
                        (-36 * MAX as Coef, 36 * MAX as Coef)
                    };
                    for extreme in [false, true] {
                        let mut c = x;
                        if extreme {
                            c[off % 16] = least;
                            c[(off + 5) % 16] = most;
                            c[(off + 9) % 16] = -1;
                        }
                        let (mut p, mut q) = (c, c);
                        let (mf, shift) = (&t.mf4[(qp % 6) as usize], 15 + qp / 6);
                        for bias in [(1u32 << shift) / 3, (1 << shift) / 6, 1 << (shift - 1)] {
                            let n0 = quant16(&mut p, mf, bias, shift);
                            let n1 = scalar::quant16(&mut q, mf, bias, shift);
                            assert_eq!((p, n0), (q, n1), "quant16 qp {qp}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn residual_kernels_match_the_reference() {
        for seed in 1..40u32 {
            let r = noise(64, seed, false);
            let v: [Coef; 64] = std::array::from_fn(|i| match r[i] {
                0..=150 => 0,
                b @ 151..=200 => (b as Coef) - 175,
                201..=220 => Coef::MIN,
                221..=235 => 256,
                _ => -1,
            });
            let want = (0..64).fold(0u64, |m, i| m | ((v[i] != 0) as u64) << i);
            assert_eq!(nonzero64(&v), want);
            assert_eq!(nonzero16(v[16..32].try_into().unwrap()), (want >> 16) as u16 as u32);
            let (a, b) = (noise(64 * 20, seed, false), noise(64 * 20, seed + 50, seed % 2 == 0));
            // SAFETY: the buffers hold 20 rows of 64 samples; the blocks start in the first two.
            unsafe {
                let (a, b) = (a.as_ptr().add(seed as usize % 40), b.as_ptr().add(65));
                let want = [0, 8, 64 * 8, 64 * 8 + 8].map(|o| scalar::sad(a.add(o), 64, b.add(o), 64, 8, 8));
                assert_eq!(sad_quads(a, 64, b, 64), want);
                // A little noise with a stronger block somewhere, as after a good prediction.
                let mut c: Vec<Px> = std::slice::from_raw_parts(a, 64 * 16).to_vec();
                for (i, c) in c.iter_mut().enumerate() {
                    let near = (i % 64) / 4 == seed as usize % 4 && i / 256 == seed as usize / 4 % 4;
                    *c = c.saturating_add(r[i % 64] % if near { 24 } else { 6 });
                }
                let t = super::super::transform::quant_tables();
                for qp in 0..QPS as u32 {
                    let limit = t.dead4[qp as usize];
                    let got = alive_quads(a, 64, c.as_ptr(), 64, limit);
                    assert_eq!(got, scalar::alive_quads(a, 64, c.as_ptr(), 64, limit), "qp {qp}");
                    // The limits are those of the quantiser.
                    let (mf, shift) = (&t.mf4[(qp % 6) as usize], 15 + qp / 6);
                    for q in 0..4 {
                        let (o, mut l) = (8 * (q & 1) + 64 * 8 * (q >> 1), [0; 64]);
                        let quant = Quant { mf, bias: (1 << shift) / 4, shift };
                        let (_, mask) = residual4::<false>(a.add(o), 64, c.as_ptr().add(o), 64, &mut l, quant);
                        assert_eq!(got >> q & 1 != 0, mask != 0, "qp {qp}");
                    }
                }
            }
        }
    }

    #[test]
    fn intra_costs_are_the_satd_of_the_predictions() {
        fn check<const N: usize>(src: &[Px], e: &Edge) {
            // SAFETY: the buffer holds 16 rows of 64 samples.
            let (got, want) =
                unsafe { (satd_intra::<N>(src.as_ptr(), 64, e), scalar::satd_intra::<N>(src.as_ptr(), 64, e)) };
            assert_eq!(got, want, "size {N}");
            let pred = |f: &dyn Fn(usize, usize) -> Px| -> u32 {
                let p: Vec<Px> = (0..N * N).map(|i| f(i % N, i / N)).collect();
                // SAFETY: as above; `p` holds `N` rows of `N` samples.
                unsafe { scalar::satd(src.as_ptr(), 64, p.as_ptr(), N, N, N) }
            };
            assert_eq!(want[..3], [pred(&|_, _| e.dc), pred(&|x, _| e.top[x]), pred(&|_, y| e.left[y])]);
            let grad = |x: usize, y: usize| e.top[x] as i32 + e.left[y] as i32 - e.corner as i32;
            if (0..N * N).all(|i| (0..=MAX).contains(&grad(i % N, i / N))) {
                assert_eq!(want[3], pred(&|x, y| grad(x, y) as Px));
            }
        }
        let extreme = |v: Vec<Px>| -> Vec<Px> { v.iter().map(|&v| if v < MID { 0 } else { MAX as Px }).collect() };
        for seed in 1..60u32 {
            let (mut src, mut n) = (noise(64 * 16, seed, seed % 3 == 0), noise(40, seed + 90, seed % 2 == 0));
            if seed % 5 == 0 {
                (src, n) = (extreme(src), extreme(n));
            }
            let e = Edge {
                top: n[..16].try_into().unwrap(),
                left: n[16..32].try_into().unwrap(),
                corner: n[32],
                dc: n[33],
            };
            check::<4>(&src, &e);
            check::<8>(&src, &e);
            check::<16>(&src, &e);
        }
    }

    #[test]
    fn look_ahead_kernels_match_the_reference() {
        for (seed, flat) in [(21u32, false), (22, true)] {
            let (a, b) = (noise(200, seed, flat), noise(200, seed + 50, flat));
            for n in [1usize, 15, 16, 17, 47, 64, 99] {
                let (mut p, mut q) = (vec![0u8; n], vec![0u8; n]);
                halve_rows(&mut p, &a[1..], &b);
                scalar::halve_rows(&mut q, &a[1..], &b);
                assert_eq!(p, q, "halve_rows {n}");
            }
        }
    }

    #[test]
    fn optimised_kernels_match_the_reference() {
        for (seed, flat) in [(1u32, false), (2, false), (3, true), (4, true), (5, false)] {
            let a = noise(64 * 40, seed, flat);
            let b = noise(64 * 40, seed + 100, flat && seed != 4);
            for (w, h) in [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
                for off in [0usize, 1, 7, 33] {
                    let (sa, sb) = (64, 48);
                    // SAFETY: the buffers hold 40 rows of 64 samples; blocks are at most 16x16 at offset < 64.
                    unsafe {
                        let (pa, pb) = (a.as_ptr().add(off), b.as_ptr().add(off / 2));
                        assert_eq!(sad(pa, sa, pb, sb, w, h), scalar::sad(pa, sa, pb, sb, w, h), "sad {w}x{h}");
                        assert_eq!(ssd(pa, sa, pb, sb, w, h), scalar::ssd(pa, sa, pb, sb, w, h), "ssd {w}x{h}");
                        assert_eq!(satd(pa, sa, pb, sb, w, h), scalar::satd(pa, sa, pb, sb, w, h), "satd {w}x{h}");
                        assert_eq!(var_sums(pa, sa, w, h), scalar::var_sums(pa, sa, w, h), "var {w}x{h}");
                        if w % 8 == 0 && h % 8 == 0 {
                            assert_eq!(sa8d(pa, sa, pb, sb, w, h), scalar::sa8d(pa, sa, pb, sb, w, h), "sa8d {w}x{h}");
                        }
                        let (mut d0, mut d1) = ([0 as Px; 16 * 16], [0 as Px; 16 * 16]);
                        copy(d0.as_mut_ptr(), 16, pa, sa, w, h);
                        scalar::copy(d1.as_mut_ptr(), 16, pa, sa, w, h);
                        assert_eq!(d0, d1, "copy {w}x{h}");
                        avg2(d0.as_mut_ptr(), 16, pa, sa, pb, sb, w, h);
                        scalar::avg2(d1.as_mut_ptr(), 16, pa, sa, pb, sb, w, h);
                        assert_eq!(d0, d1, "avg2 {w}x{h}");
                        avg(d0.as_mut_ptr(), 16, pa, pa.add(5), sa, w, h);
                        scalar::avg(d1.as_mut_ptr(), 16, pa, pa.add(5), sa, w, h);
                        assert_eq!(d0, d1, "avg {w}x{h}");
                    }
                }
            }
            // SAFETY: 4 rows of 4 samples inside the buffers.
            unsafe {
                assert_eq!(satd4(a.as_ptr(), 64, b.as_ptr(), 64), scalar::satd4(a.as_ptr(), 64, b.as_ptr(), 64));
            }
        }
    }

    fn check_search_kernels<K: Kernels, const W: usize>() {
        for (seed, flat) in [(41u32, false), (42, true), (43, true)] {
            let (a, b) = (noise(64 * 40, seed, flat), noise(64 * 40, seed + 100, flat && seed != 43));
            for h in [8usize, 16] {
                for off in [0usize, 1, 7, 30] {
                    // SAFETY: the buffers hold 40 rows of 64 samples; blocks are at most
                    // 16x16 and start in the first four rows.
                    unsafe {
                        let s = a.as_ptr().add(off);
                        let p = [0usize, 65, 130, 3].map(|o| b.as_ptr().add(o + off / 2));
                        let all = K::sad_n::<W, 4>(s, 64, p, 48, h);
                        for i in 0..4 {
                            let want = scalar::sad(s, 64, p[i], 48, W, h);
                            assert_eq!(all[i], want, "sad_n {W}x{h}");
                            assert_eq!(K::sad_n::<W, 1>(s, 64, [p[i]], 48, h)[0], want, "sad_n 1 {W}x{h}");
                            assert_eq!(
                                K::satd::<W>(s, 64, p[i], 48, h),
                                scalar::satd(s, 64, p[i], 48, W, h),
                                "satd {W}x{h}"
                            );
                            let q = p[(i + 1) % 4];
                            assert_eq!(
                                K::satd_avg::<W>(s, 64, p[i], q, 48, h),
                                scalar::satd_avg::<W>(s, 64, p[i], q, 48, h),
                                "satd_avg {W}x{h}"
                            );
                            assert_eq!(
                                K::sad_avg::<W>(s, 64, p[i], q, 48, h),
                                scalar::sad_avg::<W>(s, 64, p[i], q, 48, h),
                                "sad_avg {W}x{h}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn search_kernels_match_the_reference() {
        check_search_kernels::<Base, 16>();
        check_search_kernels::<Base, 8>();
        #[cfg(target_arch = "x86_64")]
        if super::super::pixel_avx2::available() {
            check_search_kernels::<super::super::pixel_avx2::Avx2, 16>();
            check_search_kernels::<super::super::pixel_avx2::Avx2, 8>();
        }
    }

    /// The SSE2 forms that an AVX2 machine does not reach through the dispatch.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sse2_fallbacks_match_the_reference() {
        let (a, b) = (noise(64 * 24, 31, false), noise(64 * 24, 32, true));
        for (w, h) in [(16, 16), (16, 8), (8, 16), (8, 8)] {
            for off in [0usize, 5, 30] {
                // SAFETY: the buffers hold 24 rows of 64 samples.
                unsafe {
                    let (pa, pb) = (a.as_ptr().add(off), b.as_ptr().add(off / 2));
                    assert_eq!(simd::satd_base(pa, 64, pb, 64, w, h), scalar::satd(pa, 64, pb, 64, w, h));
                    assert_eq!(simd::sa8d8(pa, 64, pb, 64), scalar::sa8d8(pa, 64, pb, 64));
                }
            }
        }
        let (w, h, pad) = (48, 32, 48);
        let mk = || [Plane::new(w, h, pad), Plane::new(w, h, pad), Plane::new(w, h, pad), Plane::new(w, h, pad)];
        let (mut p, mut q) = (mk(), mk());
        for x in [&mut p, &mut q] {
            x[0].load(&le(&noise(w * h, 33, true)), w * BYTES, w, h);
            x[0].extend_rows(0, h);
        }
        simd::hpel_filter_with(p.each_ref(), -40, h as isize + 40, false);
        scalar::hpel_filter(q.each_ref(), -40, h as isize + 40);
        for i in 1..4 {
            for y in -40..h as isize + 40 {
                for x in -(pad as isize - 3)..(w + pad - 3) as isize {
                    // SAFETY: inside the padded planes.
                    unsafe { assert_eq!(*p[i].at(x, y), *q[i].at(x, y), "plane {i} at ({x}, {y})") };
                }
            }
        }
    }

    #[test]
    fn optimised_half_sample_filter_matches_the_reference() {
        for case in 0..5 {
            let (w, h, pad) = (48, 32, 48);
            let mk = || [Plane::new(w, h, pad), Plane::new(w, h, pad), Plane::new(w, h, pad), Plane::new(w, h, pad)];
            let (mut p, mut q) = (mk(), mk());
            // The last ones have the largest sums there can be, of both signs.
            let plus = |i: usize| ![1, 4].contains(&(i % 6));
            let data = le(&match case {
                0 | 1 => noise(w * h, 7 + case, case == 1),
                2 => noise(w * h, 9, false).iter().map(|&v| if v > MAX as Px / 2 { MAX as Px } else { 0 }).collect(),
                _ => (0..w * h)
                    .map(|i| if (plus(i % w) == plus(i / w)) == (case == 3) { MAX as Px } else { 0 })
                    .collect(),
            });
            p[0].load(&data, w * BYTES, w, h);
            q[0].load(&data, w * BYTES, w, h);
            p[0].extend_rows(0, h);
            q[0].extend_rows(0, h);
            let (y0, y1) = (-(pad as isize - 3), h as isize + pad as isize - 3);
            hpel_filter(p.each_ref(), y0, y1);
            scalar::hpel_filter(q.each_ref(), y0, y1);
            for i in 1..4 {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                p[i].store(&mut a, w, h);
                q[i].store(&mut b, w, h);
                assert_eq!(a, b, "plane {i}");
                // The padding is used by motion compensation as well.
                for y in [y0, -1, h as isize, y1 - 1] {
                    for x in -(pad as isize - 3)..(w + pad - 3) as isize {
                        // SAFETY: inside the padded planes.
                        unsafe { assert_eq!(*p[i].at(x, y), *q[i].at(x, y), "plane {i} at ({x}, {y})") };
                    }
                }
            }
        }
    }
}
