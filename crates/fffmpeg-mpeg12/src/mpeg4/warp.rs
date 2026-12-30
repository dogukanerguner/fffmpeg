//! Global motion (7.8.4 to 7.8.7): the picture is moved, turned or scaled as a whole.
use super::header::{Kind, Layer, Picture};
use super::parse::Vector;

/// The place of a sample in the reference: `(base + x * step[0] + y * step[1]) >> shift` for each
/// direction, in parts of a sample.
#[derive(Clone, Copy, Debug)]
pub(super) struct Way {
    pub base: [i64; 2],
    pub step: [[i64; 2]; 2],
    pub shift: u32,
}

impl Way {
    #[inline(always)]
    pub fn at(&self, x: i64, y: i64) -> [i64; 2] {
        [0, 1].map(|d| (self.base[d] + self.step[d][0] * x + self.step[d][1] * y) >> self.shift)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Warp {
    /// Parts of a sample: 2 to 16.
    pub parts: i32,
    pub luma: Way,
    pub chroma: Way,
    quarter: bool,
}

/// To the nearest number, halves away from zero.
fn rounded(a: i64, b: i64) -> i64 {
    if a < 0 {
        -((-a + b / 2) / b)
    } else {
        (a + b / 2) / b
    }
}

impl Warp {
    pub fn new(layer: &Layer, pic: &Picture) -> Option<Warp> {
        let (points, parts) = layer.sprite.filter(|_| pic.kind == Kind::S)?;
        let s = i64::from(parts);
        let r = 16 / s;
        let (w, h) = (layer.width as i64, layer.height as i64);
        let d = pic.trail.map(|t| t.map(i64::from));
        let half = s / 2;
        // where the corner at the top left goes to
        let o = [half * d[0][0], half * d[0][1]];
        let still = |base: [i64; 2]| Way { base, step: [[s, 0], [0, s]], shift: 0 };
        if points < 2 {
            let o = if points == 0 { [0; 2] } else { o };
            let chroma = o.map(|v| v >> 1 | v & 1);
            return Some(Warp { parts, luma: still(o), chroma: still(chroma), quarter: layer.quarter });
        }
        // the other corners, for a picture whose size is a power of two, in parts of 16
        let (big_w, big_h) = (w.max(1) as u64, h.max(1) as u64);
        let (big_w, big_h) = (big_w.next_power_of_two() as i64, big_h.next_power_of_two() as i64);
        let right = [half * (2 * w + d[1][0] + d[0][0]), half * (d[1][1] + d[0][1])];
        let right = [
            16 * big_w + rounded((w - big_w) * r * o[0] + big_w * (r * right[0] - 16 * w), w),
            rounded((w - big_w) * r * o[1] + big_w * r * right[1], w),
        ];
        let along = [right[0] - r * o[0], right[1] - r * o[1]];
        // the steps to the right and down, with `size * r` for one part
        let (size, step) = if points == 2 {
            (big_w, [[along[0], -along[1]], [along[1], along[0]]])
        } else {
            let below = [half * (d[2][0] + d[0][0]), half * (2 * h + d[2][1] + d[0][1])];
            let below = [
                rounded((h - big_h) * r * o[0] + big_h * r * below[0], h),
                16 * big_h + rounded((h - big_h) * r * o[1] + big_h * (r * below[1] - 16 * h), h),
            ];
            let down = [below[0] - r * o[0], below[1] - r * o[1]];
            // (the smaller size divides the larger one)
            let size = big_w.max(big_h);
            let (a, b) = (size / big_w, size / big_h);
            (size, [[along[0] * a, down[0] * b], [along[1] * a, down[1] * b]])
        };
        let one = size * r;
        let luma = Way { base: o.map(|v| v * one + one / 2), step, shift: one.trailing_zeros() };
        let base = [0, 1].map(|i| step[i][0] + step[i][1] + 2 * one * o[i] - 16 * size + 2 * one);
        let chroma = Way { base, step: step.map(|s| s.map(|v| v * 4)), shift: (4 * one).trailing_zeros() };
        Some(Warp { parts, luma, chroma, quarter: layer.quarter })
    }

    /// The vector that a macroblock is said to have: the mean of all its samples.
    pub fn mean(&self, x: usize, y: usize) -> Vector {
        let (x, y) = (x as i64 * 16, y as i64 * 16);
        let s = i64::from(self.parts);
        let mut sum = [0i64; 2];
        if self.luma.shift == 0 {
            sum = self.luma.base.map(|b| b * 256);
        } else {
            for j in y..y + 16 {
                for i in x..x + 16 {
                    let p = self.luma.at(i, j);
                    sum[0] += p[0] - i * s;
                    sum[1] += p[1] - j * s;
                }
            }
        }
        // in halves or quarters of a sample
        let unit = if self.quarter { 4 } else { 2 };
        // (of a mere shift in halves ffmpeg takes one less for what is not positive)
        let less = |v: i64| i64::from(self.luma.shift == 0 && s == 2 && v <= 0);
        sum.map(|v| (rounded(v * unit, 256 * s) - less(v)) as i16)
    }
}
