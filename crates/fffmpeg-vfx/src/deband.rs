//! `deband`: replace a sample by the mean of four samples around it when they are close.
//!
//! The four samples lie at `±(dx, dy)`, `±(dx, -dy)`. The offset of every position is fixed for
//! the whole stream; it comes from the well-known shader hash `fract(sin(dot(p, k)) * m)`.
use crate::common::*;
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};
use rayon::prelude::*;

const OPTIONS: &[&str] =
    &["1thr", "2thr", "3thr", "4thr", "range", "r", "direction", "d", "blur", "b", "coupling", "c"];
const TAU: f64 = std::f64::consts::TAU;

struct Deband {
    thr: [f32; 4],
    range: i32,
    direction: f32,
    blur: bool,
    coupling: bool,
    /// Offsets for every position of the first plane.
    offsets: Vec<(i32, i32)>,
}

/// Pseudo-random number in `0..1` of a position, in single precision like the shader.
fn noise(x: usize, y: usize) -> f32 {
    let r = (x as f32).mul_add(12.9898, y as f32 * 78.233).sin() * 43758.545;
    r - r.floor()
}

impl Deband {
    fn new(o: &Options) -> Result<Deband> {
        check_known("deband", o, OPTIONS)?;
        let thr = |name: &str| Ok::<f32, Error>(opt_f64_range(o, &[name], 0.02, 0.00003, 0.5)? as f32);
        Ok(Deband {
            thr: [thr("1thr")?, thr("2thr")?, thr("3thr")?, thr("4thr")?],
            range: opt_i64_range(o, &["range", "r"], 16, i32::MIN as i64, i32::MAX as i64)? as i32,
            direction: opt_f64_range(o, &["direction", "d"], TAU, -TAU - 1e-6, TAU + 1e-6)? as f32,
            blur: opt_bool(o, &["blur", "b"], true)?,
            coupling: opt_bool(o, &["coupling", "c"], false)?,
            offsets: Vec::new(),
        })
    }
}

/// One plane as it is read.
struct Source {
    w: usize,
    h: usize,
    thr: i32,
    data: Vec<u16>,
}

impl Source {
    /// The sample, the mean of its four partners, and whether they are close.
    fn look(&self, x: usize, y: usize, (dx, dy): (i32, i32), blur: bool) -> (u16, u16, bool) {
        let at = |dx: i32, dy: i32| {
            let x = (x as i64 + dx as i64).clamp(0, self.w as i64 - 1) as usize;
            let y = (y as i64 + dy as i64).clamp(0, self.h as i64 - 1) as usize;
            self.data[y * self.w + x] as i32
        };
        let (nx, ny) = (dx.saturating_neg(), dy.saturating_neg());
        let refs = [at(dx, dy), at(dx, ny), at(nx, ny), at(nx, dy)];
        let mean = refs.iter().sum::<i32>() / 4;
        let v = self.data[y * self.w + x];
        let close = |r: i32| (v as i32 - r).abs() < self.thr;
        (v, mean as u16, if blur { close(mean) } else { refs.into_iter().all(close) })
    }
}

impl VideoFilter for Deband {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        use PixelFormat::*;
        if self.coupling {
            return Some(vec![Yuv444p, Yuva444p, Gbrp, Gbrap, Yuv444p10le, Yuv444p12le]);
        }
        Some(fmts(&[YUV8, YUVA8, &[Gray8], GBR8, YUVA10, YUVA12, YUV12, GRAY_DEEP, GBR_DEEP]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let (range, direction) = (self.range, self.direction);
        let n = input.width.checked_mul(input.height).ok_or_else(|| Error::arg("deband: picture too large"))?;
        let one = |i: usize| {
            let r = noise(i % input.width, i / input.width);
            let dir = if direction < 0.0 { -direction } else { r * direction };
            let dist = if range < 0 { range.saturating_neg() } else { (r * range as f32) as i32 } as f32;
            ((dir.cos() * dist) as i32, (dir.sin() * dist) as i32)
        };
        self.offsets = (0..n).into_par_iter().map(one).collect();
        Ok(input.clone())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if frame.width * frame.height != self.offsets.len() {
            return Err(Error::invalid("deband: the picture size changed"));
        }
        let depth = frame.format.desc().depth as u32;
        let peak = ((1u32 << depth) - 1) as f32;
        let sources: Vec<Source> = (0..frame.planes.len().min(4))
            .map(|p| {
                let (w, h) = plane_dims(frame.format, p, frame.width, frame.height);
                let thr = (peak * self.thr[p]) as i32;
                Source { w, h, thr, data: samples(&frame.planes[p], w, h, depth > 8) }
            })
            .collect();
        let (width, blur) = (frame.width, self.blur);
        for (p, s) in sources.iter().enumerate() {
            let mut done = vec![0u16; s.data.len()];
            done.par_chunks_mut(s.w).enumerate().for_each(|(y, row)| {
                for (x, d) in row.iter_mut().enumerate() {
                    let at = self.offsets[y * width + x];
                    let (v, mean, close) = s.look(x, y, at, blur);
                    let ok =
                        if self.coupling { close && sources.iter().all(|q| q.look(x, y, at, blur).2) } else { close };
                    *d = if ok { mean } else { v };
                }
            });
            store(&mut frame.planes[p], s.w, s.h, depth > 8, &done);
        }
        out.push(frame);
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    fn make(o: &Options) -> Result<Box<dyn Filter>> {
        Ok(wrap(Deband::new(o)?))
    }
    let names = &["1thr", "2thr", "3thr", "4thr", "range", "direction", "blur", "coupling"];
    add(reg, "deband", "Debands video.", names, make);
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn flat_pictures_stay_and_steps_soften() {
        let flat = solid(PixelFormat::Yuv420p, 48, 32, &[90, 120, 130]);
        let got = run_ok("deband", "", vec![flat.clone()]);
        assert!(same_pixels(&flat, &got[0]));
        let mut step = flat.clone();
        for row in step.planes[0].data.chunks_mut(48) {
            row[24..].fill(92);
        }
        let got = run_ok("deband", "", vec![step]);
        assert!(got[0].planes[0].data.contains(&91));
        // a real edge is no band
        let mut edge = flat;
        for row in edge.planes[0].data.chunks_mut(48) {
            row[24..].fill(200);
        }
        let got = run_ok("deband", "blur=0", vec![edge.clone()]);
        assert!(same_pixels(&edge, &got[0]));
    }

    #[test]
    fn options_and_sizes() {
        for args in ["range=-2147483648", "range=2147483647:direction=-1", "coupling=1", "b=0:c=1"] {
            assert_eq!(run_ok("deband", args, clip(PixelFormat::Yuv444p, 5, 3, 2)).len(), 2, "{args}");
        }
        assert!(run("deband", "1thr=0", clip(PixelFormat::Yuv444p, 4, 4, 1)).is_err());
    }
}
