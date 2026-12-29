//! Motion compensation (7.6.4): blocks from a reference at half sample positions.
use crate::slice::Planes;

/// A plane of a reference picture, or one field of it.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    pub data: &'a [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

impl<'a> Source<'a> {
    /// The lines of one parity.
    pub fn field(self, parity: usize) -> Source<'a> {
        Source {
            data: self.data.get(self.stride * parity..).unwrap_or(&[]),
            stride: self.stride * 2,
            width: self.width,
            height: self.height / 2,
        }
    }
}

/// Predict `w * h` samples from the position `(x, y)` in half samples; `average` with what
/// `out` holds already.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn predict(s: Source, x: i32, y: i32, w: usize, h: usize, out: &mut [u8], stride: usize, average: bool) {
    let (hx, hy) = ((x & 1) as usize, (y & 1) as usize);
    let (x, y) = (x >> 1, y >> 1);
    let inside = x >= 0
        && y >= 0
        && x as usize + w + hx <= s.width
        && y as usize + h + hy <= s.height
        && s.data.len() >= (y as usize + h + hy - 1) * s.stride + x as usize + w + hx;
    if inside {
        let from = &s.data[y as usize * s.stride + x as usize..];
        return blend(from, s.stride, hx, hy, w, h, out, stride, average);
    }
    outside(s, (x, y), (hx, hy), (w, h), out, stride, average);
}

/// Every other line, `h` (up to 8) of them, of the blocks of both chroma planes at `(x, y)`, side
/// by side in `out`. (Between two lines it is the upper one.)
#[allow(unsafe_code)]
#[inline(always)]
pub(crate) fn chroma_lines(from: &Planes, (x, y): (i32, i32), h: usize, out: &mut [u8; 256]) {
    let (u, v) = (from.source(1), from.source(2));
    let (hx, px, py) = ((x & 1) as usize, (x >> 1) as usize, (y >> 1) as usize);
    // (a negative place is a very large one)
    let inside = (1..=8).contains(&h) && px | py | u.stride < 1 << 24 && u.stride == v.stride;
    if inside && px + 8 + hx <= u.width && py + h * 2 <= u.height {
        let at = py * u.stride + px;
        if u.data.len().min(v.data.len()) >= at + (h - 1) * 2 * u.stride + 8 + hx {
            let to = out.as_mut_ptr();
            // SAFETY: the last sample that is read is in both planes; `out` has 16 rows of 16.
            unsafe {
                let from = [u.data.as_ptr().add(at), v.data.as_ptr().add(at)];
                return blend_at::<8, false, 2>(from, u.stride * 2, (hx, 0), h, [to, to.add(8)], 16);
            }
        }
    }
    for i in 0..h.min(16) {
        let y = (y & !1) + i as i32 * 4;
        predict(u, x, y, 8, 1, &mut out[i * 16..], 16, false);
        predict(v, x, y, 8, 1, &mut out[i * 16 + 8..], 16, false);
    }
}

/// Outside the picture (streams should not): its edge goes on.
#[cold]
fn outside(
    s: Source,
    (x, y): (i32, i32),
    (hx, hy): (usize, usize),
    (w, h): (usize, usize),
    out: &mut [u8],
    stride: usize,
    average: bool,
) {
    if s.width == 0 || s.height == 0 || s.data.len() < (s.height - 1) * s.stride + s.width {
        return;
    }
    let mut patch = [0u8; 17 * 17];
    for (j, row) in patch.chunks_exact_mut(17).enumerate().take(h + hy) {
        let line = (y + j as i32).clamp(0, s.height as i32 - 1) as usize * s.stride;
        for (i, p) in row.iter_mut().enumerate().take(w + hx) {
            *p = s.data[line + (x + i as i32).clamp(0, s.width as i32 - 1) as usize];
        }
    }
    blend(&patch, 17, hx, hy, w, h, out, stride, average);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn blend(
    from: &[u8],
    pitch: usize,
    hx: usize,
    hy: usize,
    w: usize,
    h: usize,
    out: &mut [u8],
    stride: usize,
    average: bool,
) {
    match (w == 16, average) {
        (true, false) => blend_n::<16, false>(from, pitch, (hx, hy), h, out, stride),
        (true, true) => blend_n::<16, true>(from, pitch, (hx, hy), h, out, stride),
        (false, false) => blend_n::<8, false>(from, pitch, (hx, hy), h, out, stride),
        (false, true) => blend_n::<8, true>(from, pitch, (hx, hy), h, out, stride),
    }
}

#[allow(unsafe_code)]
#[inline(always)]
fn blend_n<const N: usize, const AVERAGE: bool>(
    from: &[u8],
    pitch: usize,
    half: (usize, usize),
    h: usize,
    out: &mut [u8],
    stride: usize,
) {
    if h == 0 {
        return;
    }
    // (no line is so far away that this overflows)
    let far = pitch.max(stride) < 1 << 24 && h <= 16;
    assert!(far && from.len() >= (h - 1 + half.1) * pitch + N + half.0 && out.len() >= (h - 1) * stride + N);
    // SAFETY: the lengths are checked above.
    unsafe { blend_at::<N, AVERAGE, 1>([from.as_ptr()], pitch, half, h, [out.as_mut_ptr()], stride) }
}

/// The same block of `M` planes that are alike.
///
/// # Safety
/// `h + half.1` lines of `N + half.0` samples can be read at each `from`, `h` of `N` samples
/// can be read and written at each `out`, and nobody else uses them.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn blend_at<const N: usize, const AVERAGE: bool, const M: usize>(
    from: [*const u8; M],
    pitch: usize,
    half: (usize, usize),
    h: usize,
    out: [*mut u8; M],
    stride: usize,
) {
    use crate::simd::{load, mean, mean4, store, sums};
    // SAFETY: `x` is up to half.0 and `y` below h + half.1, as promised.
    let at = |p: usize, x: usize, y: usize| unsafe { load::<N>(from[p].add(y * pitch + x)) };
    // SAFETY: `y` is below h, as promised.
    let put = |p: usize, y: usize, v| unsafe {
        let to = out[p].add(y * stride);
        store::<N>(to, if AVERAGE { mean(load::<N>(to), v) } else { v });
    };
    match half {
        (0, 0) => {
            for p in 0..M {
                for y in 0..h {
                    put(p, y, at(p, 0, y));
                }
            }
        }
        (_, 0) => {
            for p in 0..M {
                for y in 0..h {
                    put(p, y, mean(at(p, 0, y), at(p, 1, y)));
                }
            }
        }
        (0, _) => {
            for p in 0..M {
                let mut above = at(p, 0, 0);
                for y in 0..h {
                    let below = at(p, 0, y + 1);
                    put(p, y, mean(above, below));
                    above = below;
                }
            }
        }
        _ => {
            for p in 0..M {
                let mut above = sums(at(p, 0, 0), at(p, 1, 0));
                for y in 0..h {
                    let below = sums(at(p, 0, y + 1), at(p, 1, y + 1));
                    put(p, y, mean4(above, below));
                    above = below;
                }
            }
        }
    }
}

/// A macroblock of a frame in 4:2:0 from `(x, y)` in half samples of the luma, of which
/// `(ox, oy)` is the place in `out`. False if it is not in the picture as a whole: then
/// nothing was done.
#[allow(unsafe_code)]
#[inline(always)]
pub(crate) fn macroblock<const AVERAGE: bool>(
    from: &Planes,
    (x, y): (i32, i32),
    chroma: (i32, i32),
    out: &mut [&mut [u8]; 3],
    stride: [usize; 3],
    (ox, oy): (usize, usize),
) -> bool {
    let (s, t) = (from.stride, stride);
    let split = |(x, y): (i32, i32)| ((x >> 1) as usize, (y >> 1) as usize, (x & 1) as usize, (y & 1) as usize);
    let ((lx, ly, hx, hy), (cx, cy, kx, ky)) = (split((x, y)), split(chroma));
    // (a negative place is a very large one)
    let inside = (lx | ly | cx | cy | ox | oy) < 1 << 20
        && lx + 16 + hx <= s[0]
        && cx + 8 + kx <= s[1]
        && s[0].max(t[0]).max(s[1]).max(t[1]) < 1 << 24
        && s[1] == s[2]
        && t[1] == t[2];
    if !inside {
        return false;
    }
    let (a, c) = (ly * s[0] + lx, cy * s[1] + cx);
    let (b, d) = (oy * t[0] + ox, (oy >> 1) * t[1] + (ox >> 1));
    let enough = from.data[0].len() >= a + (15 + hy) * s[0] + 16 + hx
        && from.data[1].len().min(from.data[2].len()) >= c + (7 + ky) * s[1] + 8 + kx
        && out[0].len() >= b + 15 * t[0] + 16
        && out[1].len().min(out[2].len()) >= d + 7 * t[1] + 8;
    if !enough {
        return false;
    }
    // SAFETY: the last sample of every block is in its plane, as checked above; `out` is
    // borrowed for this alone, and its planes are three slices.
    unsafe {
        let luma = [from.data[0].as_ptr().add(a)];
        blend_at::<16, AVERAGE, 1>(luma, s[0], (hx, hy), 16, [out[0].as_mut_ptr().add(b)], t[0]);
        let both = [from.data[1].as_ptr().add(c), from.data[2].as_ptr().add(c)];
        let to = [out[1].as_mut_ptr().add(d), out[2].as_mut_ptr().add(d)];
        blend_at::<8, AVERAGE, 2>(both, s[1], (kx, ky), 8, to, t[1]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_samples_and_edges() {
        let data: Vec<u8> = (0..32 * 32).map(|i| (i * 7 % 251) as u8).collect();
        let s = Source { data: &data, stride: 32, width: 32, height: 32 };
        let at = |x: i32, y: i32| u32::from(data[(y.clamp(0, 31) * 32 + x.clamp(0, 31)) as usize]);
        for (x, y) in [(8, 8), (9, 8), (8, 9), (9, 9), (-5, -7), (45, 47), (1000, -1000)] {
            let mut out = [0u8; 256];
            predict(s, x, y, 16, 16, &mut out, 16, false);
            for j in 0..16 {
                for i in 0..16 {
                    let (a, b) = ((x >> 1) + i, (y >> 1) + j);
                    let (hx, hy) = (x & 1, y & 1);
                    let sum = at(a, b) + at(a + hx, b) + at(a, b + hy) + at(a + hx, b + hy);
                    assert_eq!(u32::from(out[(j * 16 + i) as usize]), (sum + 2) / 4, "{x},{y} at {i},{j}");
                }
            }
        }
    }
}
