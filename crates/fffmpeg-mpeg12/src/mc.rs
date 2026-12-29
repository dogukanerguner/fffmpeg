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
/// `out` holds already.
#[allow(clippy::too_many_arguments)]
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
    // Outside the picture (streams should not): its edge goes on.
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
    if w == 16 {
        blend_n::<16>(from, pitch, hx, hy, h, out, stride, average);
    } else {
        blend_n::<8>(from, pitch, hx, hy, h, out, stride, average);
    }
}

#[inline(always)]
fn row<const N: usize>(d: &[u8], at: usize) -> &[u8; N] {
    d[at..at + N].try_into().expect("N samples")
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn blend_n<const N: usize>(
    from: &[u8],
    pitch: usize,
    hx: usize,
    hy: usize,
    h: usize,
    out: &mut [u8],
    stride: usize,
    average: bool,
) {
    for j in 0..h {
        let at = j * pitch;
        let o: &mut [u8; N] = (&mut out[j * stride..j * stride + N]).try_into().expect("N samples");
        let a = row::<N>(from, at);
        let p: [u8; N] = match (hx, hy) {
            (0, 0) => *a,
            (1, 0) => mean(a, row(from, at + 1)),
            (0, _) => mean(a, row(from, at + pitch)),
            _ => {
                let (b, c, d) = (row::<N>(from, at + 1), row::<N>(from, at + pitch), row::<N>(from, at + pitch + 1));
                std::array::from_fn(|i| {
                    ((u16::from(a[i]) + u16::from(b[i]) + u16::from(c[i]) + u16::from(d[i]) + 2) >> 2) as u8
                })
            }
        };
        *o = if average { mean(o, &p) } else { p };
    }
}

#[inline(always)]
fn mean<const N: usize>(a: &[u8; N], b: &[u8; N]) -> [u8; N] {
    std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8)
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
