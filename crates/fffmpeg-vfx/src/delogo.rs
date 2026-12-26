//! `delogo`: remove a station logo by interpolating the rectangle from the pixels just
//! outside it.
//!
//! Every pixel inside becomes the weighted mean of four border samples (left, right,
//! top, bottom; each a 3-tap average along its edge), weighted by the product of the
//! distances to the other three edges. The integer arithmetic is the reference's, so
//! the output is identical.
use crate::common::{check_known, opt, opt_bool, wrap, VideoFilter, YUV8};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{flog, Error, Filter, LinkInfo, Options, PixelFormat, Rational, Result, VideoFrame};

pub struct Delogo {
    x: i64,
    y: i64,
    w: i64,
    h: i64,
    show: bool,
    sar: Rational,
}

fn eval_int(o: &Options, name: &str) -> Result<i64> {
    let Some(s) = opt(o, &[name]) else {
        flog::log(flog::ERROR, "delogo", &format!("Option {name} was not set."));
        return Err(Error::arg("delogo: a required option is missing (see the message above)"));
    };
    let e = Expr::parse(s, &["x", "y", "w", "h", "n", "t"])
        .map_err(|e| Error::arg(format!("delogo: Error when parsing the expression '{s}' for {name}: {e}")))?;
    let v = e.eval(&[f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0, 0.0]);
    if v.is_nan() {
        return Err(Error::arg(format!("delogo: cannot evaluate '{s}' for {name}")));
    }
    Ok(v.clamp(-1e9, 1e9) as i64)
}

impl Delogo {
    pub fn new(o: &Options) -> Result<Delogo> {
        check_known("delogo", o, &["x", "y", "w", "h", "show", "band", "t"])?;
        Ok(Delogo {
            x: eval_int(o, "x")?,
            y: eval_int(o, "y")?,
            w: eval_int(o, "w")?,
            h: eval_int(o, "h")?,
            show: opt_bool(o, &["show"], false)?,
            sar: Rational::new(1, 1),
        })
    }
}

/// Interpolate the inside of the rectangle whose border samples are column `x1` /
/// `x2` and row `y1` / `y2` (all inside the plane).
#[allow(clippy::too_many_arguments)]
fn apply(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    sar: (u64, u64),
    show: bool,
) {
    let at = |x: usize, y: usize| src[y * stride + x] as u64;
    for y in y1 + 1..y2 {
        for x in x1 + 1..x2 {
            let (dl, dr) = ((x - x1) as u64, (x2 - x) as u64);
            let (dt, db) = ((y - y1) as u64, (y2 - y) as u64);
            let wl = dr * dt * db * sar.1;
            let wr = dl * dt * db * sar.1;
            let wt = dl * dr * db * sar.0;
            let wb = dl * dr * dt * sar.0;
            let left = at(x1, y - 1) + at(x1, y) + at(x1, y + 1);
            let right = at(x2, y - 1) + at(x2, y) + at(x2, y + 1);
            let top = at(x - 1, y1) + at(x, y1) + at(x + 1, y1);
            let bottom = at(x - 1, y2) + at(x, y2) + at(x + 1, y2);
            let weight = (wl + wr + wt + wb) * 3;
            let interp = left * wl + right * wr + top * wt + bottom * wb;
            let v = if weight > 0 { (interp + (weight >> 1)) / weight } else { at(x, y) };
            let edge = x == x1 + 1 || x + 1 == x2 || y == y1 + 1 || y + 1 == y2;
            dst[y * stride + x] = if show && edge { 0 } else { v.min(255) as u8 };
        }
    }
}

impl VideoFilter for Delogo {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(crate::common::fmts(&[YUV8, &[PixelFormat::Yuva420p, PixelFormat::Gray8]]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        // One border sample is needed on every side.
        if self.x < 1
            || self.y < 1
            || self.w < 0
            || self.h < 0
            || self.x + self.w > input.width as i64 - 1
            || self.y + self.h > input.height as i64 - 1
        {
            flog::log(flog::ERROR, "delogo", "Logo area is outside of the frame.");
            return Err(Error::arg("delogo: failed to configure the filter (see the message above)"));
        }
        self.sar = if input.sar.num > 0 && input.sar.den > 0 { input.sar.reduced() } else { Rational::new(1, 1) };
        Ok(input.clone())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let d = fmt.desc();
        let sar = (self.sar.num as u64, self.sar.den as u64);
        for p in 0..d.planes as usize {
            let chroma = fmt.is_yuv() && (p == 1 || p == 2);
            let (hs, vs) = if chroma { (d.log2_cw as u32, d.log2_ch as u32) } else { (0, 0) };
            let (pw, ph) = (fmt.plane_width(p, frame.width), fmt.plane_height(p, frame.height));
            let x1 = ((self.x - 1) >> hs) as usize;
            let y1 = ((self.y - 1) >> vs) as usize;
            let x2 = ((self.x + self.w) >> hs) as usize;
            let y2 = ((self.y + self.h) >> vs) as usize;
            if x2 >= pw || y2 >= ph || x2 <= x1 + 1 || y2 <= y1 + 1 {
                continue;
            }
            let plane = &mut frame.planes[p];
            let stride = plane.stride;
            // Only the border ring is read, and it is never written: work in place on a
            // copy of the rows involved.
            let lo = y1 * stride;
            let hi = (y2 * stride + stride).min(plane.data.len());
            let src = plane.data[lo..hi].to_vec();
            apply(&src, &mut plane.data[lo..hi], stride, x1, 0, x2, y2 - y1, sar, self.show);
        }
        out.push(frame);
        Ok(())
    }
}

pub fn make(o: &Options) -> Result<Box<dyn Filter>> {
    Ok(wrap(Delogo::new(o)?))
}

pub fn register(reg: &mut fffmpeg_core::Registry) {
    crate::common::add(reg, "delogo", "Remove logo from input video.", &["x", "y", "w", "h", "show"], make);
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn flat_area_stays_flat_and_outside_is_untouched() {
        let f = solid(PixelFormat::Yuv420p, 64, 48, &[90, 100, 110]);
        let out = run_ok("delogo", "x=10:y=10:w=20:h=12", vec![f.clone()]);
        assert!(same_pixels(&out[0], &f));
        let p = pattern(PixelFormat::Yuv420p, 64, 48, 1);
        let out = run_ok("delogo", "x=10:y=10:w=20:h=12", vec![p.clone()]);
        assert_eq!(out[0].planes[0].row(9), p.planes[0].row(9));
        assert_eq!(out[0].planes[0].row(22), p.planes[0].row(22));
        assert_ne!(out[0].planes[0].row(15), p.planes[0].row(15));
        assert_eq!(out[0].planes[0].row(15)[..10], p.planes[0].row(15)[..10]);
        assert_eq!(out[0].planes[0].row(15)[30..], p.planes[0].row(15)[30..]);
    }

    #[test]
    fn rejects_rectangles_without_a_border() {
        let p = pattern(PixelFormat::Yuv420p, 64, 48, 1);
        assert!(run("delogo", "x=0:y=5:w=10:h=10", vec![p.clone()]).is_err());
        assert!(run("delogo", "x=5:y=5:w=59:h=10", vec![p.clone()]).is_err());
        assert!(run("delogo", "x=5:y=5:w=58:h=10", vec![p.clone()]).is_ok());
        assert!(run("delogo", "w=10:h=10", vec![p]).is_err());
    }

    #[test]
    fn identical_to_ffmpeg() {
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv444p, PixelFormat::Yuv422p, PixelFormat::Gray8] {
            for args in [
                "x=20:y=10:w=6:h=4",
                "x=21:y=11:w=7:h=9",
                "x=1:y=1:w=62:h=46",
                "x=5:y=7:w=1:h=2",
                "x=33:y=20:w=20:h=15:show=1",
            ] {
                let frames = clip(fmt, 64, 48, 2);
                let Some(theirs) = ffmpeg_vf(&format!("delogo={args}"), &frames) else {
                    eprintln!("skipping: ffmpeg not found");
                    return;
                };
                let ours = run_ok("delogo", args, frames);
                for (a, b) in ours.iter().zip(theirs.iter()) {
                    assert_eq!(max_diff(a, b), 0, "delogo={args} on {fmt} differs from ffmpeg");
                }
            }
        }
    }
}
