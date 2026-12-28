//! Explicit weighted prediction in P pictures: the weights a fade or a flash calls for.
use crate::frame::Plane;
use crate::par::{self, Pool};
use fffmpeg_h264dsp::Dsp;

/// Mean and variance of the luma and chroma samples of a source picture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub mean: [f64; 3],
    pub var: [f64; 3],
}

impl Stats {
    /// From the sum and the sum of squares of `n` luma and `n / 4` samples of each chroma plane.
    pub fn new(sums: [[u64; 2]; 3], n: usize) -> Stats {
        let mut s = Stats::default();
        for (pl, [sum, sq]) in sums.into_iter().enumerate() {
            let n = (if pl == 0 { n } else { n / 4 }).max(1) as f64;
            s.mean[pl] = sum as f64 / n;
            s.var[pl] = (sq as f64 / n - s.mean[pl] * s.mean[pl]).max(0.0);
        }
        s
    }

    /// Contrast of a plane relative to that of `r`.
    fn scale(&self, r: &Stats, pl: usize) -> f64 {
        // The contrast of a nearly flat plane is noise.
        if self.var[pl] < 0.5 || r.var[pl] < 0.5 {
            return 1.0;
        }
        (self.var[pl] / r.var[pl]).sqrt()
    }

    /// Could a weight help the luma prediction from `r`?
    pub fn differs(&self, r: &Stats) -> bool {
        (self.mean[0] - r.mean[0]).abs() >= 0.4 || (self.scale(r, 0) - 1.0).abs() >= 0.015
    }

    /// Is it plain that the brightness changes?
    pub fn differs_much(&self, r: &Stats) -> bool {
        (self.mean[0] - r.mean[0]).abs() >= 1.5 || (self.scale(r, 0) - 1.0).abs() >= 0.03
    }
}

/// `((sample * w + round) >> denom) + o`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weight {
    pub denom: u8,
    pub w: i16,
    pub o: i16,
}

/// The finest denominator (as a power of two) that all of the scales fit.
fn denom(scales: impl Iterator<Item = f64>) -> u8 {
    let max = scales.fold(0.0, f64::max);
    (0..=7).rev().find(|&d| max * (1 << d) as f64 <= 127.0).unwrap_or(0)
}

/// The weight that gives plane `pl` of `r` mean and contrast of `cur`'s, unless that is none.
fn weight(cur: &Stats, r: &Stats, pl: usize, denom: u8) -> Option<Weight> {
    let one = (1 << denom) as f64;
    let w = (cur.scale(r, pl) * one).round().clamp(0.0, 127.0);
    let o = (cur.mean[pl] - r.mean[pl] * w / one).round().clamp(-128.0, 127.0);
    (w != one || o != 0.0).then_some(Weight { denom, w: w as i16, o: o as i16 })
}

/// The luma weight for the prediction of `cur` from `r` alone.
pub fn luma(cur: &Stats, r: &Stats) -> Option<Weight> {
    weight(cur, r, 0, denom(std::iter::once(cur.scale(r, 0))))
}

/// Weights by plane.
pub type Planes = [Option<Weight>; 3];

/// The weights for the prediction of a picture from each of its references, and the
/// denominators for luma and chroma, which they share.
pub fn table(cur: &Stats, refs: &[Stats]) -> (Vec<Planes>, [u8; 2]) {
    let d =
        [denom(refs.iter().map(|r| cur.scale(r, 0))), denom(refs.iter().flat_map(|r| [1, 2].map(|p| cur.scale(r, p))))];
    (refs.iter().map(|r| [0, 1, 2].map(|pl| weight(cur, r, pl, d[(pl > 0) as usize]))).collect(), d)
}

/// `to` becomes the weighted copy of `from`, a plane of the same size, with its padding.
pub fn copy_plane(pool: Option<&Pool>, dsp: &Dsp, from: &Plane, to: &Plane, w: Weight) {
    let (stride, pad) = (from.stride, from.pad);
    debug_assert!(stride == to.stride && pad == to.pad && from.h == to.h);
    let rows = from.h + 2 * pad;
    par::for_each(pool, rows.div_ceil(16), |c| {
        let y0 = c * 16;
        let h = 16.min(rows - y0);
        // SAFETY: rows `y0..y0 + h` of the padded planes are `stride` samples apart and start
        // `pad` samples left of the picture; the buffers extend to 64 samples after the last
        // row, and `stride` is a multiple of 16, so whole rows are inside. Each row of `to`
        // is written by one thread, and `from` is a finished picture.
        unsafe {
            let y = y0 as isize - pad as isize;
            let (s, d) = (from.at(-(pad as isize), y), to.at(-(pad as isize), y));
            std::ptr::copy_nonoverlapping(s, d, stride * h);
            for x in (0..stride).step_by(16) {
                (dsp.weight[0])(d.add(x), stride as isize, h as i32, w.denom as i32, w.w as i32, w.o as i32);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(v: impl Iterator<Item = f64>) -> Stats {
        let mut sums = [[0u64; 2]; 3];
        let mut n = 0;
        for v in v {
            let v = v.round() as u64;
            sums[0][0] += v;
            sums[0][1] += v * v;
            n += 1;
        }
        Stats::new(sums, n)
    }

    #[test]
    fn the_weight_undoes_a_fade() {
        let picture = |i: usize| 20.0 + (i * 37 % 200) as f64;
        let full = stats((0..4096).map(picture));
        assert_eq!(luma(&full, &full), None);
        for (gain, lift) in [(0.5, 0.0), (0.9, 0.0), (0.25, 100.0), (1.0, 12.0), (0.05, 16.0)] {
            let faded = stats((0..4096).map(|i| picture(i) * gain + lift));
            assert!(faded.differs(&full));
            for (cur, r, g, l) in [(&faded, &full, gain, lift), (&full, &faded, 1.0 / gain, -lift / gain)] {
                let w = luma(cur, r).unwrap();
                assert!((w.w as f64 / (1 << w.denom) as f64 - g).abs() <= g * 0.03 + 0.005, "{w:?} for {g}");
                assert!((w.o as f64 - l.clamp(-128.0, 127.0)).abs() <= 4.0 * g.max(1.0), "{w:?} for {l}");
            }
        }
    }

    #[test]
    fn the_table_shares_denominators() {
        let s = |m: f64, v: f64| Stats { mean: [m, 128.0, 128.0], var: [v, 10.0, 0.0] };
        let (t, d) = table(&s(100.0, 400.0), &[s(50.0, 100.0), s(100.0, 400.0)]);
        assert_eq!(d, [5, 6]);
        assert_eq!(t[0][0], Some(Weight { denom: 5, w: 64, o: 0 }));
        assert_eq!((t[0][1], t[0][2], t[1]), (None, None, [None; 3]));
    }
}
