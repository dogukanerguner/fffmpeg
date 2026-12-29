//! Motion compensation (7.6.4): blocks from a reference at half sample positions.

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
/// `out` holds already. `SOON`: the next blocks to the
/// right are likely to come next.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn predict<const SOON: bool>(
    s: Source,
    x: i32,
    y: i32,
    w: usize,
    h: usize,
    out: &mut [u8],
    stride: usize,
    average: bool,
) {
    let (hx, hy) = ((x & 1) as usize, (y & 1) as usize);
    let (x, y) = (x >> 1, y >> 1);
    let inside = x >= 0
        && y >= 0
        && x as usize + w + hx <= s.width
        && y as usize + h + hy <= s.height
        && s.data.len() >= (y as usize + h + hy - 1) * s.stride + x as usize + w + hx;
    if inside {
        let from = &s.data[y as usize * s.stride + x as usize..];
        if SOON && x as usize & 63 < w {
            // the last one of the next 64 columns (the lines before it were asked for before)
            crate::simd::soon(from, s.stride, h + hy, 127);
            crate::simd::soon(out, stride, h, 127);
        }
        return blend(from, s.stride, hx, hy, w, h, out, stride, average);
    }
    outside(s, (x, y), (hx, hy), (w, h), out, stride, average);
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
    use crate::simd::{load, mean, mean4, store, sums};
    if h == 0 {
        return;
    }
    // (no line is so far away that this overflows)
    let far = pitch.max(stride) < 1 << 24 && h <= 16;
    assert!(far && from.len() >= (h - 1 + half.1) * pitch + N + half.0 && out.len() >= (h - 1) * stride + N);
    let (from, out) = (from.as_ptr(), out.as_mut_ptr());
    // SAFETY: `x` is up to half.0 and `y` below h + half.1, as checked above.
    let at = |x: usize, y: usize| unsafe { load::<N>(from.add(y * pitch + x)) };
    // SAFETY: `y` is below h, as checked above.
    let put = |y: usize, v| unsafe {
        let to = out.add(y * stride);
        store::<N>(to, if AVERAGE { mean(load::<N>(to), v) } else { v });
    };
    match half {
        (0, 0) => {
            for y in 0..h {
                put(y, at(0, y));
            }
        }
        (_, 0) => {
            for y in 0..h {
                put(y, mean(at(0, y), at(1, y)));
            }
        }
        (0, _) => {
            let mut above = at(0, 0);
            for y in 0..h {
                let below = at(0, y + 1);
                put(y, mean(above, below));
                above = below;
            }
        }
        _ => {
            let mut above = sums(at(0, 0), at(1, 0));
            for y in 0..h {
                let below = sums(at(0, y + 1), at(1, y + 1));
                put(y, mean4(above, below));
                above = below;
            }
        }
    }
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
            predict::<true>(s, x, y, 16, 16, &mut out, 16, false);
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
