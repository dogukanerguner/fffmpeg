//! Prediction from other pictures (section 8.5.2.4).
use crate::pixel::Pixel;
use crate::tables::SUBPEL_FILTERS;
use crate::watch::PlaneWatch;

/// A plane that is predicted from.
#[derive(Clone, Copy)]
pub struct Source<'a, P> {
    pub data: *const P,
    pub stride: usize,
    /// The last column and row there is; those beyond repeat it.
    pub last: (i32, i32),
    /// Whether its samples may be read yet, if that is checked.
    pub watch: Option<&'a PlaneWatch>,
}

impl<P> Source<'_, P> {
    /// To be said before samples are read: `w` by `h` from (`x`, `y`) on, all inside.
    #[inline(always)]
    fn reads(&self, x: i32, y: i32, w: usize, h: usize) {
        if let (true, Some(watch)) = (cfg!(debug_assertions), self.watch) {
            watch.read(x as usize, y as usize, w, h);
        }
    }
}

/// How many columns [`predict`] writes for a block of `w`. (Whole vectors: what lies behind the picture is the
/// block's as well.)
#[inline(always)]
pub fn width_written(w: usize) -> usize {
    if w > 8 {
        w.next_multiple_of(16)
    } else {
        w
    }
}

/// Rows and columns a block of 64 needs at most, unscaled.
const PATCH: usize = 64 + 8;

/// `w` by `h` samples from (`x`, `y`) on, with those outside the plane repeated from its edge.
///
/// # Safety
/// The samples inside the plane are not written meanwhile. `to` has room for `h` rows, `stride` apart.
unsafe fn patch<P: Pixel>(s: &Source<'_, P>, x: i32, y: i32, w: usize, h: usize, to: *mut P, stride: usize) {
    for j in 0..h {
        let sy = (y + j as i32).clamp(0, s.last.1) as usize;
        // SAFETY: the row and the columns taken from it are inside, and by the caller.
        unsafe {
            let from = s.data.add(sy * s.stride);
            let before = (-x).clamp(0, w as i32) as usize;
            let after = ((x + w as i32) - (s.last.0 + 1)).clamp(0, (w - before) as i32) as usize;
            let inside = w - before - after;
            s.reads(0, sy as i32, 1, 1);
            s.reads((x + before as i32).clamp(0, s.last.0), sy as i32, inside, 1);
            s.reads(s.last.0, sy as i32, 1, 1);
            let row = to.add(j * stride);
            (0..before).for_each(|i| row.add(i).write(*from));
            if inside > 0 {
                std::ptr::copy_nonoverlapping(from.add((x + before as i32) as usize), row.add(before), inside);
            }
            let last = *from.add(s.last.0 as usize);
            (before + inside..w).for_each(|i| row.add(i).write(last));
        }
    }
}

/// Predicts `w` by `h` samples from the position (`x`, `y`), in sixteenths of a sample.
/// `average`: with what is there already.
///
/// # Safety
/// `dst` points to that many rows and columns, `dst_stride` apart, that are the caller's alone.
/// The samples of the source are not written meanwhile.
pub unsafe fn predict<P: Pixel>(
    s: &Source<'_, P>,
    (x, y): (i32, i32),
    (w, h): (usize, usize),
    filter: u8,
    dst: *mut P,
    dst_stride: usize,
    average: bool,
    max: i32,
) {
    let w = width_written(w);
    let (fx, fy) = ((x & 15) as usize, (y & 15) as usize);
    let (x, y) = (x >> 4, y >> 4);
    // what the filters reach
    let (left, right) = if fx > 0 { (3, 4) } else { (0, 0) };
    let (up, down) = if fy > 0 { (3, 4) } else { (0, 0) };
    let outside = x < left || y < up || x + w as i32 - 1 + right > s.last.0 || y + h as i32 - 1 + down > s.last.1;
    let mut buffer = std::mem::MaybeUninit::<[P; PATCH * PATCH]>::uninit();
    let (src, stride) = if outside {
        let to: *mut P = buffer.as_mut_ptr().cast();
        // SAFETY: the buffer has room for the largest block, and by the caller.
        unsafe { patch(s, x - 3, y - 3, w + 7, h + 7, to, PATCH) };
        // SAFETY: inside the buffer.
        (unsafe { to.add(3 * PATCH + 3) } as *const P, PATCH)
    } else {
        s.reads(x - left, y - up, w + (left + right) as usize, h + (up + down) as usize);
        // SAFETY: inside the plane, as is all that the filters reach.
        (unsafe { s.data.add(y as usize * s.stride + x as usize) }, s.stride)
    };
    let f = &SUBPEL_FILTERS[filter as usize & 3];
    // SAFETY: the samples the filters reach are there.
    unsafe { convolve(src, stride, dst, dst_stride, w, h, &f[fx], &f[fy], average, max) }
}

/// The two passes over a block of one phase each; a phase of zero is a copy.
///
/// # Safety
/// As for [`predict`]; `src` has three more rows and columns before and four behind where
/// the filter is not a copy.
pub unsafe fn convolve<P: Pixel>(
    src: *const P,
    stride: usize,
    dst: *mut P,
    dst_stride: usize,
    w: usize,
    h: usize,
    fx: &[i16; 8],
    fy: &[i16; 8],
    average: bool,
    max: i32,
) {
    let across = fx[3] != 128;
    let down = fy[3] != 128;
    // SAFETY (all of it): by the caller.
    unsafe {
        match (across, down) {
            (false, false) => {
                // (the usual widths have a length the compiler knows)
                match w {
                    4 => copy::<P, 4>(src, stride, dst, dst_stride, h, average),
                    8 => copy::<P, 8>(src, stride, dst, dst_stride, h, average),
                    32 => copy::<P, 32>(src, stride, dst, dst_stride, h, average),
                    64 => copy::<P, 64>(src, stride, dst, dst_stride, h, average),
                    _ if w % 16 == 0 => {
                        for i in (0..w).step_by(16) {
                            copy::<P, 16>(src.add(i), stride, dst.add(i), dst_stride, h, average);
                        }
                    }
                    _ => {
                        for i in 0..w {
                            copy::<P, 1>(src.add(i), stride, dst.add(i), dst_stride, h, average);
                        }
                    }
                }
            }
            (true, false) => P::across(src.sub(3), stride, dst, dst_stride, w, h, fx, average, max),
            (false, true) => P::down(src.sub(3 * stride), stride, dst, dst_stride, w, h, fy, average, max),
            _ => {
                let mut tmp = std::mem::MaybeUninit::<[P; 64 * (64 + 7)]>::uninit();
                let tmp: *mut P = tmp.as_mut_ptr().cast();
                P::across(src.sub(3 * stride + 3), stride, tmp, 64, w, h + 7, fx, false, max);
                P::down(tmp, 64, dst, dst_stride, w, h, fy, average, max);
            }
        }
    }
}

/// `N` columns as they are, or averaged with what is there.
#[inline(always)]
unsafe fn copy<P: Pixel, const N: usize>(
    src: *const P,
    stride: usize,
    dst: *mut P,
    dst_stride: usize,
    h: usize,
    average: bool,
) {
    for j in 0..h {
        // SAFETY: by the caller.
        unsafe {
            let mut v = *src.add(j * stride).cast::<[P; N]>();
            let to = dst.add(j * dst_stride).cast::<[P; N]>();
            if average {
                let there = *to;
                for i in 0..N {
                    v[i] = P::new((v[i].int() + there[i].int() + 1) >> 1);
                }
            }
            *to = v;
        }
    }
}

/// One pass: eight samples `step` apart make one.
///
/// # Safety
/// The samples are there, and those written are the caller's alone.
#[inline(always)]
pub unsafe fn filter<P: Pixel>(
    src: *const P,
    stride: usize,
    step: usize,
    dst: *mut P,
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i16; 8],
    average: bool,
    max: i32,
) {
    // SAFETY: by the caller.
    unsafe {
        macro_rules! rows {
            ($n:literal, $average:literal) => {
                for j in 0..h {
                    for i in (0..w).step_by($n) {
                        P::taps::<$n, $average>(src.add(j * stride + i), step, dst.add(j * dst_stride + i), f, max);
                    }
                }
            };
        }
        match (w, average) {
            (16.., false) => rows!(16, false),
            (16.., true) => rows!(16, true),
            (8.., false) => rows!(8, false),
            (8.., true) => rows!(8, true),
            (_, false) => rows!(4, false),
            (_, true) => rows!(4, true),
        }
    }
}

/// [`predict`] from a picture of another size: `step` sixteenths from sample to sample.
///
/// # Safety
/// As for [`predict`].
pub unsafe fn predict_scaled<P: Pixel>(
    s: &Source<'_, P>,
    (x, y): (i32, i32),
    (step_x, step_y): (i32, i32),
    (w, h): (usize, usize),
    filter: u8,
    dst: *mut P,
    dst_stride: usize,
    average: bool,
    max: i32,
) {
    let f = &SUBPEL_FILTERS[filter as usize & 3];
    let (fx, fy) = (x & 15, y & 15);
    let pw = (((w as i32 - 1) * step_x + fx) >> 4) as usize + 8;
    let ph = (((h as i32 - 1) * step_y + fy) >> 4) as usize + 8;
    let mut area = vec![P::default(); pw * ph];
    // SAFETY: by the caller.
    unsafe { patch(s, (x >> 4) - 3, (y >> 4) - 3, pw, ph, area.as_mut_ptr(), pw) };
    let mut mid = vec![P::default(); w * ph];
    for (from, to) in area.chunks(pw).zip(mid.chunks_mut(w)) {
        for (c, t) in to.iter_mut().enumerate() {
            let p = fx + step_x * c as i32;
            let taps = &f[p as usize & 15];
            let from = &from[p as usize >> 4..][..8];
            let sum = from.iter().zip(taps).map(|(a, b)| a.int() * *b as i32).sum::<i32>();
            *t = P::clip((sum + 64) >> 7, max);
        }
    }
    for r in 0..h {
        let p = (fy + step_y * r as i32) as usize;
        let taps = &f[p & 15];
        for c in 0..w {
            let sum = (0..8).map(|t| mid[((p >> 4) + t) * w + c].int() * taps[t] as i32).sum::<i32>();
            let v = P::clip((sum + 64) >> 7, max);
            // SAFETY: by the caller.
            unsafe {
                let d = dst.add(r * dst_stride + c);
                *d = if average { P::new(((*d).int() + v.int() + 1) >> 1) } else { v };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The passes for whole blocks give what the plain sum does, in all sizes.
    #[test]
    fn passes_as_written() {
        let mut seed = 7u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                    // (many at the ends of the range)
                    [0, 255, (seed >> 16) as u8, (seed >> 20) as u8][(seed >> 28) as usize & 3]
                })
                .collect()
        };
        for f in SUBPEL_FILTERS.iter().flatten().filter(|f| f[3] != 128) {
            for w in [4usize, 8, 16, 32, 48, 64] {
                for (h, average) in [(4, false), (11, true), (16, false), (5, true)] {
                    for across in [true, false] {
                        let (cols, rows) = if across { (w + 7, h) } else { (w, h + 7) };
                        // (just as many samples as may be read)
                        let src = noise(cols * rows);
                        let there = noise(w * h);
                        let mut out = there.clone();
                        // SAFETY: as just made.
                        unsafe {
                            if across {
                                u8::across(src.as_ptr(), cols, out.as_mut_ptr(), w, w, h, f, average, 255);
                            } else {
                                u8::down(src.as_ptr(), cols, out.as_mut_ptr(), w, w, h, f, average, 255);
                            }
                        }
                        let step = if across { 1 } else { cols };
                        for (i, got) in out.iter().enumerate() {
                            let at = i / w * cols + i % w;
                            let sum: i32 = (0..8).map(|t| src[at + t * step] as i32 * f[t] as i32).sum();
                            let mut want = ((sum + 64) >> 7).clamp(0, 255);
                            if average {
                                want = (want + there[i] as i32 + 1) >> 1;
                            }
                            assert_eq!(*got as i32, want, "{w}x{h}, across {across}, {f:?}, at {i}");
                        }
                    }
                }
            }
        }
    }
}
