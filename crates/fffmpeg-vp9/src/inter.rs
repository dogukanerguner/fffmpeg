//! Prediction from other pictures (section 8.5.2.4).
use crate::pixel::Pixel;
use crate::tables::SUBPEL_FILTERS;

/// A plane that is predicted from.
#[derive(Clone, Copy)]
pub struct Source<P> {
    pub data: *const P,
    pub stride: usize,
    /// The last column and row there is; those beyond repeat it.
    pub last: (i32, i32),
}

/// Rows and columns a block of 64 needs at most, unscaled.
const PATCH: usize = 64 + 8;

/// `w` by `h` samples from (`x`, `y`) on, with those outside the plane repeated from its edge.
///
/// # Safety
/// The samples inside the plane are not written meanwhile.
unsafe fn patch<P: Pixel>(s: &Source<P>, x: i32, y: i32, w: usize, h: usize, to: &mut [P], stride: usize) {
    for (j, row) in to.chunks_mut(stride).take(h).enumerate() {
        let sy = (y + j as i32).clamp(0, s.last.1) as usize;
        // SAFETY: the row and the columns taken from it are inside, and by the caller.
        unsafe {
            let from = s.data.add(sy * s.stride);
            let before = (-x).clamp(0, w as i32) as usize;
            let after = ((x + w as i32) - (s.last.0 + 1)).clamp(0, (w - before) as i32) as usize;
            let inside = w - before - after;
            row[..before].fill(*from);
            if inside > 0 {
                let part = std::slice::from_raw_parts(from.add((x + before as i32) as usize), inside);
                row[before..before + inside].copy_from_slice(part);
            }
            row[before + inside..w].fill(*from.add(s.last.0 as usize));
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
    s: &Source<P>,
    (x, y): (i32, i32),
    (w, h): (usize, usize),
    filter: u8,
    dst: *mut P,
    dst_stride: usize,
    average: bool,
    max: i32,
) {
    let (fx, fy) = ((x & 15) as usize, (y & 15) as usize);
    let (x, y) = (x >> 4, y >> 4);
    // what the filters reach
    let (left, right) = if fx > 0 { (3, 4) } else { (0, 0) };
    let (up, down) = if fy > 0 { (3, 4) } else { (0, 0) };
    let outside = x < left || y < up || x + w as i32 - 1 + right > s.last.0 || y + h as i32 - 1 + down > s.last.1;
    let mut buffer = [P::default(); PATCH * PATCH];
    let (src, stride) = if outside {
        // SAFETY: by the caller.
        unsafe { patch(s, x - 3, y - 3, w + 7, h + 7, &mut buffer, PATCH) };
        // SAFETY: inside the buffer.
        (unsafe { buffer.as_ptr().add(3 * PATCH + 3) }, PATCH)
    } else {
        // SAFETY: inside the plane.
        (unsafe { s.data.add(y as usize * s.stride + x as usize) }, s.stride)
    };
    let f = &SUBPEL_FILTERS[filter as usize & 3];
    // SAFETY: the samples the filters reach are there.
    unsafe { P::convolve(src, stride, dst, dst_stride, w, h, &f[fx], &f[fy], average, max) }
}

/// The two passes over a block of one phase each; a phase of zero is a copy.
///
/// # Safety
/// As for [`predict`]; `src` has three more rows and columns before and four behind where
/// the filter is not a copy.
#[inline(always)]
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
    let row = |p: *const P, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
    let put = |to: *mut P, from: &[P]| {
        // SAFETY: by the caller.
        let to = unsafe { std::slice::from_raw_parts_mut(to, w) };
        if average {
            for (t, f) in to.iter_mut().zip(from) {
                *t = P::new((t.int() + f.int() + 1) >> 1);
            }
        } else {
            to.copy_from_slice(&from[..w]);
        }
    };
    let across = fx[3] != 128;
    let down = fy[3] != 128;
    // SAFETY (all of it): by the caller.
    unsafe {
        if !across && !down {
            for j in 0..h {
                put(dst.add(j * dst_stride), row(src.add(j * stride), w));
            }
            return;
        }
        let mut line = [P::default(); 64];
        if !down {
            for j in 0..h {
                horizontal(row(src.add(j * stride).sub(3), w + 7), &mut line[..w], fx, max);
                put(dst.add(j * dst_stride), &line);
            }
            return;
        }
        let mut tmp = [P::default(); 64 * (64 + 7)];
        let (from, step) = if across {
            for j in 0..h + 7 {
                horizontal(row(src.add(j * stride).sub(3 * stride + 3), w + 7), &mut tmp[j * 64..][..w], fx, max);
            }
            (tmp.as_ptr(), 64)
        } else {
            (src.sub(3 * stride), stride)
        };
        for j in 0..h {
            let rows: [&[P]; 8] = std::array::from_fn(|t| row(from.add((j + t) * step), w));
            for (i, l) in line[..w].iter_mut().enumerate() {
                let mut sum = 64;
                for t in 0..8 {
                    sum += rows[t][i].int() * fy[t] as i32;
                }
                *l = P::clip(sum >> 7, max);
            }
            put(dst.add(j * dst_stride), &line);
        }
    }
}

#[inline(always)]
fn horizontal<P: Pixel>(from: &[P], to: &mut [P], f: &[i16; 8], max: i32) {
    for (t, s) in to.iter_mut().zip(from.windows(8)) {
        let mut sum = 64;
        for i in 0..8 {
            sum += s[i].int() * f[i] as i32;
        }
        *t = P::clip(sum >> 7, max);
    }
}

/// [`predict`] from a picture of another size: `step` sixteenths from sample to sample.
///
/// # Safety
/// As for [`predict`].
pub unsafe fn predict_scaled<P: Pixel>(
    s: &Source<P>,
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
    unsafe { patch(s, (x >> 4) - 3, (y >> 4) - 3, pw, ph, &mut area, pw) };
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
