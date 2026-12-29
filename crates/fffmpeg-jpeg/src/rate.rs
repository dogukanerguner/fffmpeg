//! The quantiser of every picture when none is asked for.
//!
//! ffmpeg then codes MJPEG at 200 kbit/s, or at `-b:v`. The model below was fitted to what
//! ffmpeg does with synthetic pictures of known variance: the first picture follows the
//! variance alone and is met exactly; the ones after it come out within a few steps, and a
//! sequence within some percent of ffmpeg's size.
use fffmpeg_core::{Error, Options, Rational, Result, VideoFrame};

/// `q = FIRST * (sum of the variances of the 16x16 luma blocks)^(1/4)`.
const FIRST: f64 = 0.1949;
/// The budget (bits) and its use that the first picture finds in the books.
const START: f64 = 1.107e8;
/// What stays in the books from one picture to the next: of the bits used, of the budget.
const KEEP_USED: f64 = 0.0112;
const KEEP_BUDGET: f64 = 0.1742;
/// Weight of a picture's bits in the books.
const WEIGHT: f64 = 0.5457;
/// The overspent bits, as a part of `SLACK` tolerances, raise the quantiser by this power.
const SLACK: f64 = 1.375;
const POWER: f64 = 2.348;
const LEAST: f64 = 0.111;
/// Largest steps down and up between two pictures.
const DOWN: f64 = 2.752;
const UP: f64 = 2.5;
/// No picture gets a coarser quantiser than this unless `-qmin` asks for it.
const COARSEST: f64 = 24.8;

pub(crate) struct RateControl {
    /// Bits a picture may take, and by how many the stream may be off.
    budget: f64,
    tolerance: f64,
    qmin: f64,
    qmax: f64,
    used: f64,
    allowed: f64,
    /// Bits spent beyond the budget so far.
    over: f64,
    last: Option<f64>,
    /// Fourth root of the variance of the picture in work.
    root: f64,
}

impl RateControl {
    pub(crate) fn new(bit_rate: u64, frame_rate: Rational, opts: &Options) -> Result<RateControl> {
        let bit_rate = if bit_rate > 0 { bit_rate as f64 } else { 200_000.0 };
        let fps = if frame_rate.num > 0 && frame_rate.den > 0 { frame_rate.as_f64() } else { 25.0 };
        let bound = |name: &str, default: f64| -> Result<f64> {
            match opts.get_parsed::<f64>(name)? {
                Some(v) if v >= 0.0 => Ok(v.clamp(1.0, 31.0)),
                Some(_) => Err(Error::arg(format!("mjpeg: {name} must not be negative"))),
                None => Ok(default),
            }
        };
        let qmin = bound("qmin", 2.0)?;
        let qmax = bound("qmax", COARSEST)?.min(COARSEST).max(qmin);
        Ok(RateControl {
            budget: bit_rate / fps,
            tolerance: 4_000_000.0 * SLACK,
            qmin,
            qmax,
            used: FIRST * START,
            allowed: START,
            over: 0.0,
            last: None,
            root: 0.0,
        })
    }

    /// The quantiser for a picture whose luma blocks have these variances in sum.
    pub(crate) fn quantiser(&mut self, variance: f64) -> u8 {
        self.root = variance.max(1.0).powf(0.25);
        let left = ((self.tolerance - self.over) / self.tolerance).max(LEAST);
        let mut q = self.root * self.used / self.allowed / left.powf(POWER);
        if let Some(last) = self.last {
            q = q.max(last - DOWN).min(last + UP);
        }
        let q = q.clamp(self.qmin, self.qmax);
        self.last = Some(q);
        (q + 0.5) as u8
    }

    /// The size the picture got with quantiser `q`.
    pub(crate) fn coded(&mut self, q: u8, bytes: usize) {
        let bits = bytes as f64 * 8.0;
        self.used = self.used * KEEP_USED + WEIGHT * bits * f64::from(q) / self.root;
        self.allowed = self.allowed * KEEP_BUDGET + self.budget;
        self.over += bits - self.budget;
    }
}

/// Sum over the 16x16 blocks of the luma variance; blocks beyond the edge repeat it.
pub(crate) fn luma_variance(frame: &VideoFrame) -> f64 {
    let (w, h) = (frame.width, frame.height);
    let Some(plane) = frame.planes.first() else { return 0.0 };
    let mut total = 0.0;
    for by in (0..h).step_by(16) {
        for bx in (0..w).step_by(16) {
            let (mut sum, mut squares) = (0u32, 0u32);
            let cols = (w - bx).min(16);
            for y in by..by + 16 {
                let at = y.min(h - 1) * plane.stride + bx;
                let Some(row) = plane.data.get(at..at + cols) else { return total };
                for &v in row {
                    sum += u32::from(v);
                    squares += u32::from(v) * u32::from(v);
                }
                let edge = u32::from(row[cols - 1]);
                sum += edge * (16 - cols as u32);
                squares += edge * edge * (16 - cols as u32);
            }
            let mean = f64::from(sum) / 256.0;
            total += f64::from(squares) / 256.0 - mean * mean;
        }
    }
    if frame.color.range == fffmpeg_core::ColorRange::Full {
        total
    } else {
        // The picture is stretched to full range on its way into the file.
        total * (255.0f64 / 219.0).powi(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn control(rate: u64) -> RateControl {
        RateControl::new(rate, Rational::new(25, 1), &Options::default()).unwrap()
    }

    #[test]
    fn first_picture_follows_the_variance() {
        // Measured with ffmpeg: 1024 blocks of a pattern of +-A around the mean.
        for (a, q) in [(1.0, 2), (8.0, 3), (16.0, 4), (32.0, 6), (64.0, 9), (127.0, 12)] {
            assert_eq!(control(0).quantiser(1024.0 * a * a), q, "amplitude {a}");
        }
        assert_eq!(control(0).quantiser(16384.0 * 127.0 * 127.0), 25);
        assert_eq!(control(0).quantiser(0.0), 2);
    }

    #[test]
    fn large_pictures_end_at_the_coarsest_and_a_large_budget_at_the_finest() {
        for (rate, end) in [(0, 25), (100_000_000, 2)] {
            let mut c = control(rate);
            let mut q = 0;
            for _ in 0..40 {
                q = c.quantiser(1048576.0);
                c.coded(q, 180_000 / usize::from(q));
            }
            assert_eq!(q, end);
        }
    }
}
