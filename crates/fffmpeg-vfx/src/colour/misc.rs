//! Small YUV-native colour helpers: `limiter`, `colorize`, `monochrome`.
use crate::common::{self, by_depth, peak, Sample, VideoFilter, PAR_THRESHOLD};
use fffmpeg_core::{Filter, Options, PixelFormat, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "limiter",
        "Limit pixels components to the specified range.",
        &["min", "max", "planes"],
        make_limiter,
    );
    common::add(
        reg,
        "colorize",
        "Overlay a solid color on the video stream.",
        &["hue", "saturation", "lightness", "mix"],
        make_colorize,
    );
    common::add(
        reg,
        "monochrome",
        "Convert video to gray using custom color filter.",
        &["cb", "cr", "size", "high"],
        make_monochrome,
    );
}

// ---------------------------------------------------------------------------------------
// limiter
// ---------------------------------------------------------------------------------------

fn make_limiter(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("limiter", o, &["min", "max", "planes"])?;
    let min = common::opt_i64_range(o, &["min"], 0, 0, 65535)? as i32;
    let max = common::opt_i64_range(o, &["max"], 65535, 0, 65535)? as i32;
    let planes = common::opt_i64_range(o, &["planes"], 15, 0, 15)?;
    Ok(common::wrap(Limiter { min, max, planes }))
}

struct Limiter {
    min: i32,
    max: i32,
    planes: i64,
}

impl VideoFilter for Limiter {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let max = peak(frame.format);
        let (lo, hi) = (self.min.min(max), self.max.min(max));
        if (lo == 0 && hi == max) || self.planes == 0 {
            out.push(frame);
            return Ok(());
        }
        let fmt = frame.format;
        for p in 0..frame.planes.len().min(4) {
            if self.planes & (1 << p) == 0 {
                continue;
            }
            let (w, h) = common::plane_dims(fmt, p, frame.width, frame.height);
            by_depth!(fmt, T => common::par_rows(&mut frame.planes[p], h, |_, row| {
                for v in &mut T::row_mut(row)[..w] {
                    // max(min(v, hi), lo): the lower bound wins when the range is inverted.
                    *v = T::put(v.get().min(hi).max(lo));
                }
            }));
        }
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// colorize
// ---------------------------------------------------------------------------------------

fn make_colorize(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("colorize", o, &["hue", "saturation", "lightness", "mix"])?;
    let hue = common::opt_f64_range(o, &["hue"], 0.0, 0.0, 360.0)? as f32;
    let sat = common::opt_f64_range(o, &["saturation"], 0.5, 0.0, 1.0)? as f32;
    let light = common::opt_f64_range(o, &["lightness"], 0.5, 0.0, 1.0)? as f32;
    let mix = common::opt_f64_range(o, &["mix"], 1.0, 0.0, 1.0)? as f32;
    // HSL → RGB.
    let c = (1.0 - (2.0 * light - 1.0).abs()) * sat;
    let hp = (hue % 360.0) / 60.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r, g, b) = match hp as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = light - c / 2.0;
    let (r, g, b) = (r + m, g + m, b + m);
    // RGB → BT.709 YUV; luma is scaled to the 219 step studio span, chroma to 224 around 127.5.
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let u = (b - y) / 1.8556;
    let v = (r - y) / 1.5748;
    Ok(common::wrap(Colorize { y, u, v, mix }))
}

struct Colorize {
    /// Y'CbCr of the colour: 0..1 and twice -0.5..0.5.
    y: f32,
    u: f32,
    v: f32,
    mix: f32,
}

impl VideoFilter for Colorize {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[common::YUV8, common::YUVA8, common::YUV10, common::YUV12, common::YUVA10, common::YUVA12]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let (w, h) = (frame.width, frame.height);
        let (max, deep) = (peak(fmt) as f32, fmt.desc().depth > 8);
        // (the studio span as a part of the 255 steps of eight bits, whatever the depth)
        let cy = (self.y * 219.0 / 255.0 * max).clamp(0.0, max).trunc();
        let chroma = |c: f32| (c * 224.0 / 255.0 * max + max / 2.0).clamp(0.0, max) as i32;
        let (cu, cv) = (chroma(self.u), chroma(self.v));
        if self.mix != 1.0 {
            let lut: Vec<u16> =
                (0..=peak(fmt)).map(|i| (cy + (i as f32 - cy) * self.mix).clamp(0.0, max) as u16).collect();
            common::apply_table(&mut frame.planes[0], w, h, deep, &lut);
        }
        let (cw, ch) = common::plane_dims(fmt, 1, w, h);
        for (p, val) in [(1usize, cu), (2, cv)] {
            common::fill_plane(&mut frame.planes[p], cw, ch, deep, val);
        }
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// monochrome
// ---------------------------------------------------------------------------------------

fn make_monochrome(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("monochrome", o, &["cb", "cr", "size", "high"])?;
    let cb = common::opt_f64_range(o, &["cb"], 0.0, -1.0, 1.0)? as f32;
    let cr = common::opt_f64_range(o, &["cr"], 0.0, -1.0, 1.0)? as f32;
    let size = common::opt_f64_range(o, &["size"], 1.0, 0.1, 10.0)? as f32;
    let high = common::opt_f64_range(o, &["high"], 0.0, 0.0, 1.0)? as f32;
    Ok(common::wrap(Monochrome { b: cb * 0.5, r: cr * 0.5, isize: 1.0 / size, ihigh: 1.0 - high }))
}

struct Monochrome {
    b: f32,
    r: f32,
    isize: f32,
    ihigh: f32,
}

/// Weight of the colour filter as a function of luma: full in the mid tones, fading out
/// towards the highlights.
#[inline(always)]
fn envelope(x: f32) -> f32 {
    const BETA: f32 = 0.6;
    if x < BETA {
        let t = (x / BETA - 1.0).abs();
        1.0 - t * t
    } else {
        let t = (1.0 - x) / (1.0 - BETA);
        t * t * (3.0 - 2.0 * t)
    }
}

impl VideoFilter for Monochrome {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[common::YUV8, common::YUVA8, common::YUV10, common::YUV12, common::YUVA10, common::YUVA12]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let (w, h) = (frame.width, frame.height);
        let d = fmt.desc();
        let (sw, sh) = (d.log2_cw as usize, d.log2_ch as usize);
        let (cw, ch) = common::plane_dims(fmt, 1, w, h);
        let (b, r, isize, ihigh) = (self.b, self.r, self.isize, self.ihigh);
        // Luma envelope per level; the chroma distance term needs the pixel's own U/V.
        let top = peak(fmt);
        let max = top as f32;
        let part = 1.0 / max;
        let env: Vec<f32> = (0..=top)
            .map(|i| {
                let tt = envelope(i as f32 * part);
                tt + (1.0 - tt) * ihigh
            })
            .collect();
        by_depth!(fmt, T => {
            let (yp, cp) = frame.planes.split_at_mut(1);
            let (up, vp) = (&cp[0], &cp[1]);
            let ys = yp[0].stride.max(1);
            let row = |(y, yrow): (usize, &mut [u8])| {
                let cy = (y >> sh).min(ch.saturating_sub(1));
                let (urow, vrow) = (T::line(up, cy, cw), T::line(vp, cy, cw));
                for (x, px) in T::row_mut(yrow)[..w].iter_mut().enumerate() {
                    let cx = (x >> sw).min(cw - 1);
                    let yv = px.get() as f32 * part;
                    let u = urow[cx].get() as f32 * part - 0.5;
                    let v = vrow[cx].get() as f32 * part - 0.5;
                    let t = env[px.get().min(top) as usize];
                    let f = (-(((b - u) * (b - u) + (r - v) * (r - v)) * isize).clamp(0.0, 1.0)).exp();
                    let ny = (1.0 - t) * yv + t * f * yv;
                    *px = T::put((ny * max).round_ties_even().clamp(0.0, max) as i32);
                }
            };
            if w * h >= PAR_THRESHOLD {
                yp[0].data.par_chunks_mut(ys).take(h).enumerate().for_each(row);
            } else {
                yp[0].data.chunks_mut(ys).take(h).enumerate().for_each(row);
            }
        });
        for p in 1..3 {
            common::fill_plane(&mut frame.planes[p], cw, ch, top > 255, (top + 1) / 2);
        }
        out.push(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn limiter() {
        assert_identity("limiter", "", PixelFormat::Yuv420p);
        assert_identity("limiter", "min=0:max=255", PixelFormat::Gbrp);
        assert_identity("limiter", "16:235:planes=0", PixelFormat::Yuv420p);
        assert_timestamps("limiter", "16:235", PixelFormat::Yuv420p);
        let out = run_ok("limiter", "min=16:max=235:planes=1", vec![solid(PixelFormat::Yuv420p, 8, 8, &[250, 250, 5])]);
        assert_eq!((out[0].planes[0].data[0], out[0].planes[1].data[0], out[0].planes[2].data[0]), (235, 250, 5));
        let out = run_ok("limiter", "min=16:max=240", vec![solid(PixelFormat::Yuv420p, 8, 8, &[3, 250, 5])]);
        assert_eq!((out[0].planes[0].data[0], out[0].planes[1].data[0], out[0].planes[2].data[0]), (16, 240, 16));
        let mut frames = clip(PixelFormat::Yuv420p, 96, 64, 2);
        for f in &mut frames {
            for (i, v) in f.planes[0].data.iter_mut().enumerate() {
                *v = (i * 7 % 256) as u8;
            }
        }
        for a in ["min=16:max=235", "min=40:max=200:planes=5"] {
            if let Some(db) = assert_matches_ffmpeg("limiter", a, &format!("limiter={a}"), &frames, 99.0) {
                assert!(db.is_infinite());
            }
        }
    }

    #[test]
    fn colorize() {
        assert_timestamps("colorize", "", PixelFormat::Yuv420p);
        // Default: luma untouched (mix=1), chroma replaced by the tint.
        let input = pattern(PixelFormat::Yuv420p, 32, 32, 0);
        let out = run_ok("colorize", "", vec![input.clone()]);
        assert_eq!(out[0].planes[0].data, input.planes[0].data);
        assert!(out[0].planes[1].data.iter().all(|v| *v == 114));
        assert!(out[0].planes[2].data.iter().all(|v| *v == 183));
        let out = run_ok("colorize", "hue=120:saturation=1:lightness=0.5:mix=0", vec![input]);
        assert!(out[0].planes[0].data.iter().all(|v| *v == 156));
        assert!(out[0].planes[1].data.iter().all(|v| *v == 41));
        assert!(out[0].planes[2].data.iter().all(|v| *v == 25));
        let frames = clip(PixelFormat::Yuv420p, 96, 64, 2);
        for a in [
            "hue=240:saturation=0.3:lightness=0.8:mix=0.5",
            "hue=30:mix=0.25",
            "hue=300:saturation=1:lightness=0.3:mix=0.9",
            "hue=359",
        ] {
            assert_matches_ffmpeg("colorize", a, &format!("colorize={a}"), &frames, 60.0);
        }
    }

    #[test]
    fn monochrome() {
        assert_timestamps("monochrome", "", PixelFormat::Yuv420p);
        let out = run_ok("monochrome", "", vec![pattern(PixelFormat::Yuv420p, 32, 32, 0)]);
        assert!(out[0].planes[1].data.iter().chain(&out[0].planes[2].data).all(|v| *v == 128));
        // Neutral chroma and a neutral filter spot keep luma.
        let out = run_ok("monochrome", "", vec![solid(PixelFormat::Yuv444p, 8, 8, &[90, 128, 128])]);
        assert!(out[0].planes[0].data.iter().all(|v| (89..=90).contains(v)));
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv444p] {
            let frames = clip(fmt, 96, 64, 2);
            for a in ["", "cb=0.5:cr=-0.3:size=2", "cb=-1:cr=1:size=0.3:high=0.6"] {
                assert_matches_ffmpeg("monochrome", a, &format!("monochrome={a}"), &frames, 70.0);
            }
        }
    }
}
