//! Pixel kernels of the encoder: block copies and averages, distortion metrics,
//! residual extraction and the half-sample interpolation filter.
//!
//! Every kernel takes raw pointers to the top-left sample of a block and a stride in
//! bytes, like the kernels of `fffmpeg-h264dsp`. The portable versions here are the
//! reference; optimised ones (see `simd`) are bit-exact with them.
use crate::frame::Plane;

/// Copy a `w`x`h` block.
///
/// # Safety
/// Both blocks must be valid for `h` rows of `w` samples and must not overlap.
#[inline(always)]
pub unsafe fn copy(dst: *mut u8, ds: usize, src: *const u8, ss: usize, w: usize, h: usize) {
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
pub unsafe fn avg(dst: *mut u8, ds: usize, a: *const u8, b: *const u8, ss: usize, w: usize, h: usize) {
    for y in 0..h {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (pa, pb) = (std::slice::from_raw_parts(a.add(y * ss), w), std::slice::from_raw_parts(b.add(y * ss), w));
            let d = std::slice::from_raw_parts_mut(dst.add(y * ds), w);
            for x in 0..w {
                d[x] = ((pa[x] as u16 + pb[x] as u16 + 1) >> 1) as u8;
            }
        }
    }
}

/// Rounded average of two blocks with independent strides (bi-prediction).
///
/// # Safety
/// As [`avg`].
#[inline(always)]
pub unsafe fn avg2(dst: *mut u8, ds: usize, a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) {
    for y in 0..h {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (pa, pb) = (std::slice::from_raw_parts(a.add(y * sa), w), std::slice::from_raw_parts(b.add(y * sb), w));
            let d = std::slice::from_raw_parts_mut(dst.add(y * ds), w);
            for x in 0..w {
                d[x] = ((pa[x] as u16 + pb[x] as u16 + 1) >> 1) as u8;
            }
        }
    }
}

/// Sum of absolute differences of a `w`x`h` block.
///
/// # Safety
/// Both blocks must be valid for `h` rows of `w` samples.
#[inline(always)]
pub unsafe fn sad(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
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

/// Sum of squared differences of a `w`x`h` block.
///
/// # Safety
/// Both blocks must be valid for `h` rows of `w` samples.
#[inline(always)]
pub unsafe fn ssd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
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
pub unsafe fn satd4(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
    let mut t = [0i32; 16];
    for y in 0..4 {
        // SAFETY: guaranteed by the caller.
        let (pa, pb) = unsafe { (&*(a.add(y * sa) as *const [u8; 4]), &*(b.add(y * sb) as *const [u8; 4])) };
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
        sum += (s01 + s23).unsigned_abs() + (s01 - s23).unsigned_abs() + (d01 + d23).unsigned_abs() + (d01 - d23).unsigned_abs();
    }
    sum >> 1
}

/// SATD of a `w`x`h` block (multiples of 4) as the sum over its 4x4 blocks.
///
/// # Safety
/// Both blocks must be valid for `h` rows of `w` samples.
#[inline(always)]
pub unsafe fn satd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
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
pub unsafe fn sa8d8(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
    let mut t = [[0i32; 8]; 8];
    #[inline(always)]
    fn h8(d: [i32; 8]) -> [i32; 8] {
        let a = [d[0] + d[1], d[0] - d[1], d[2] + d[3], d[2] - d[3], d[4] + d[5], d[4] - d[5], d[6] + d[7], d[6] - d[7]];
        let b = [a[0] + a[2], a[1] + a[3], a[0] - a[2], a[1] - a[3], a[4] + a[6], a[5] + a[7], a[4] - a[6], a[5] - a[7]];
        [b[0] + b[4], b[1] + b[5], b[2] + b[6], b[3] + b[7], b[0] - b[4], b[1] - b[5], b[2] - b[6], b[3] - b[7]]
    }
    for y in 0..8 {
        // SAFETY: guaranteed by the caller.
        let (pa, pb) = unsafe { (&*(a.add(y * sa) as *const [u8; 8]), &*(b.add(y * sb) as *const [u8; 8])) };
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
pub unsafe fn sa8d(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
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
pub unsafe fn diff<const N: usize>(src: *const u8, ss: usize, pred: *const u8, ps: usize, out: *mut i16) {
    for y in 0..N {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (a, b) = (&*(src.add(y * ss) as *const [u8; N]), &*(pred.add(y * ps) as *const [u8; N]));
            let o = &mut *(out.add(y * N) as *mut [i16; N]);
            for x in 0..N {
                o[x] = a[x] as i16 - b[x] as i16;
            }
        }
    }
}

/// Sum and sum of squares of a `w`x`h` block (for variance).
///
/// # Safety
/// The block must be valid for `h` rows of `w` samples.
#[inline(always)]
pub unsafe fn var_sums(a: *const u8, sa: usize, w: usize, h: usize) -> (u32, u32) {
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

/// Compute rows `y0..y1` of the three half-sample planes from the full-sample plane
/// (clause 8.4.2.2.1): `planes[1]` = horizontal half sample to the right of each full
/// sample, `planes[2]` = vertical half sample below it, `planes[3]` = the centre.
/// All columns from `-(pad - 3)` to `w + pad - 3` are produced.
///
/// The full-sample plane must be final and border-extended for rows `y0 - 2 ..= y1 + 2`.
pub fn hpel_filter(planes: &[Plane; 4], y0: isize, y1: isize) {
    let p = &planes[0];
    let stride = p.stride as isize;
    let x0 = -(p.pad as isize - 3);
    let n = (p.w + 2 * p.pad - 6) as usize;
    let mut mid = vec![0i16; n + 8];
    for y in y0..y1 {
        // SAFETY: the rows `y - 2 ..= y + 3` and the columns `x0 - 2 .. x0 + n + 3` are
        // inside the padded planes (callers keep `y` within `-(pad - 3) .. h + pad - 3`);
        // the destination rows are owned by the caller (see `Plane`'s invariant).
        unsafe {
            let src = p.at(x0, y) as *const u8;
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
                mid[(x + 2) as usize] = v as i16;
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
                *dh.add(x) = ((h + 16) >> 5).clamp(0, 255) as u8;
                *dv.add(x) = ((mid[x + 2] as i32 + 16) >> 5).clamp(0, 255) as u8;
                let c = tap6(
                    mid[x] as i32,
                    mid[x + 1] as i32,
                    mid[x + 2] as i32,
                    mid[x + 3] as i32,
                    mid[x + 4] as i32,
                    mid[x + 5] as i32,
                );
                *dc.add(x) = ((c + 512) >> 10).clamp(0, 255) as u8;
            }
        }
    }
}
