//! `eq`: brightness / contrast / saturation / gamma through per-plane lookup tables.
use super::is_identity;
use crate::common::{self, VideoFilter};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};

const VARS: &[&str] = &["n", "pos", "r", "t"];
const NAMES: &[&str] =
    &["contrast", "brightness", "saturation", "gamma", "gamma_r", "gamma_g", "gamma_b", "gamma_weight"];

pub fn register(reg: &mut Registry) {
    common::add(reg, "eq", "Adjust brightness, contrast, gamma, and saturation.", NAMES, make);
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    let mut known = NAMES.to_vec();
    known.push("eval");
    common::check_known("eq", o, &known)?;
    let defaults = ["1.0", "0.0", "1.0", "1.0", "1.0", "1.0", "1.0", "1.0"];
    let mut exprs = Vec::with_capacity(8);
    for (name, def) in NAMES.iter().zip(defaults) {
        exprs.push(common::opt_expr(o, &[name], def, VARS)?);
    }
    let per_frame = common::opt_enum(o, &["eval"], &[("init", 0), ("frame", 1)], 0)? == 1;
    Ok(common::wrap(Eq { exprs, per_frame, luts: [None; 3], n: 0, rate: f64::NAN }))
}

struct Eq {
    exprs: Vec<Expr>,
    per_frame: bool,
    /// Tables for Y, U, V; `None` = plane untouched.
    luts: [Option<[u8; 256]>; 3],
    n: u64,
    rate: f64,
}

/// One plane's transfer table from (contrast, brightness, gamma, gamma_weight).
fn plane_lut(contrast: f64, brightness: f64, gamma: f64, gamma_weight: f64) -> Option<[u8; 256]> {
    let unity_gamma = (gamma - 1.0).abs() < 0.001;
    if (contrast - 1.0).abs() < 0.001 && brightness.abs() < 0.001 && unity_gamma {
        return None;
    }
    let mut lut = [0u8; 256];
    if unity_gamma && contrast.abs() < 7.9 {
        // Fixed-point linear ramp (12 fractional bits), the path ffmpeg takes without gamma.
        let c = (contrast * 256.0 * 16.0) as i32;
        let b = ((100.0 * brightness + 100.0) as i32 * 511) / 200 - 128 - c / 32;
        for (i, v) in lut.iter_mut().enumerate() {
            *v = (((i as i32 * c) >> 12) + b).clamp(0, 255) as u8;
        }
    } else {
        let g = 1.0 / gamma;
        let mask = 1.0 - gamma_weight;
        for (i, out) in lut.iter_mut().enumerate() {
            let mut v = i as f64 / 255.0;
            v = contrast * (v - 0.5) + 0.5 + brightness;
            *out = if v <= 0.0 {
                0
            } else {
                v = v * mask + v.powf(g) * gamma_weight;
                if v >= 1.0 {
                    255
                } else {
                    (256.0 * v) as u8
                }
            };
        }
    }
    if is_identity(&lut) {
        None
    } else {
        Some(lut)
    }
}

impl Eq {
    /// `rate` is 0 for the evaluation at init time: ffmpeg evaluates the expressions once
    /// before the input is known, with every variable at zero.
    fn eval(&mut self, n: f64, t: f64, rate: f64) -> Result<()> {
        let vals = [n, f64::NAN, rate, t];
        let mut p = [0f64; 8];
        // A NaN ends up at the lower bound of its option, as with ffmpeg's clipping.
        const LOW: [f64; 8] = [-1000.0, -1.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.0];
        for (i, e) in self.exprs.iter().enumerate() {
            p[i] = e.eval(&vals);
            if p[i].is_nan() {
                p[i] = LOW[i];
            }
        }
        // (ffmpeg keeps the values as `float`: 0.06 is a little less than that, which the
        // truncation in the table shows)
        let p = p.map(|v| v as f32 as f64);
        let contrast = p[0].clamp(-1000.0, 1000.0);
        let brightness = p[1].clamp(-1.0, 1.0);
        let saturation = p[2].clamp(0.0, 3.0);
        let gamma = p[3].clamp(0.1, 10.0);
        let (gr, gg, gb) = (p[4].clamp(0.1, 10.0), p[5].clamp(0.1, 10.0), p[6].clamp(0.1, 10.0));
        let gw = p[7].clamp(0.0, 1.0);
        self.luts = [
            plane_lut(contrast, brightness, gamma * gg, gw),
            plane_lut(saturation, 0.0, (gb / gg).sqrt(), gw),
            plane_lut(saturation, 0.0, (gr / gg).sqrt(), gw),
        ];
        Ok(())
    }
}

impl VideoFilter for Eq {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::yuv8_gray())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.rate =
            if input.frame_rate.num > 0 && input.frame_rate.den > 0 { input.frame_rate.as_f64() } else { f64::NAN };
        self.eval(0.0, 0.0, 0.0)?;
        Ok(input.clone())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.per_frame {
            self.eval(self.n as f64, common::frame_time(&frame), self.rate)?;
        }
        self.n += 1;
        let fmt = frame.format;
        let colour_planes = if fmt == PixelFormat::Gray8 { 1 } else { 3 };
        for p in 0..colour_planes {
            if let Some(lut) = &self.luts[p] {
                let (w, h) = common::plane_dims(fmt, p, frame.width, frame.height);
                super::apply_lut(&mut frame.planes[p], w, h, lut);
            }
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
    fn identity_and_timestamps() {
        assert_identity("eq", "", PixelFormat::Yuv420p);
        assert_identity("eq", "contrast=1:brightness=0:saturation=1:gamma=1", PixelFormat::Yuv444p);
        assert_identity("eq", "1:0:1", PixelFormat::Gray8);
        assert_timestamps("eq", "contrast=1.5:brightness=0.1", PixelFormat::Yuv420p);
    }

    #[test]
    fn known_values() {
        // contrast 1.2, brightness 0.05 → c = 4915, b = -13 (fixed point).
        let out = run_ok("eq", "1.2:0.05", vec![solid(PixelFormat::Yuv420p, 16, 16, &[16, 100, 200])]);
        assert!(out[0].planes[0].data.iter().all(|v| *v == 6));
        assert!(out[0].planes[1].data.iter().all(|v| *v == 100));
        // saturation only touches chroma.
        let out = run_ok("eq", "saturation=0", vec![solid(PixelFormat::Yuv420p, 16, 16, &[77, 100, 200])]);
        assert!(out[0].planes[0].data.iter().all(|v| *v == 77));
        assert!(out[0].planes[1].data.iter().all(|v| *v == 127));
        // gamma on luma.
        let out = run_ok("eq", "gamma=1.5", vec![solid(PixelFormat::Gray8, 16, 16, &[1])]);
        assert!(out[0].planes[0].data.iter().all(|v| *v == 6));
    }

    #[test]
    fn per_frame_expression() {
        let out = run_ok("eq", "brightness='0.1*n':eval=frame", clip(PixelFormat::Yuv420p, 32, 32, 3));
        let input = clip(PixelFormat::Yuv420p, 32, 32, 3);
        assert!(same_pixels(&out[0], &input[0]));
        assert!(!same_pixels(&out[2], &input[2]));
        assert!(run("eq", "nosuch=1", clip(PixelFormat::Yuv420p, 32, 32, 1)).is_err());
        // Like ffmpeg: without eval=frame the variables are all zero (r too), and NaN is
        // the lower bound of the option.
        let c = clip(PixelFormat::Yuv420p, 32, 32, 2);
        let px = |args: &str| run_ok("eq", args, c.clone())[1].planes[0].data.clone();
        assert_eq!(px("contrast='r/20'"), px("contrast=0"));
        assert_eq!(px("brightness='t+n'"), px(""));
        assert_eq!(px("contrast='0/0'"), px("contrast=-1000"));
        assert_eq!(px("contrast='r/20':eval=frame"), px("contrast=1.25"));
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 128, 96, 3);
        for a in [
            "contrast=1.2:brightness=0.05:saturation=1.3",
            "brightness=0.06",
            "contrast=1.3:brightness=-0.1:saturation=2",
            "gamma=1.6:gamma_r=1.2:gamma_b=0.8:gamma_weight=0.7",
            "contrast=9:brightness=-0.2",
            "contrast=-1.5:saturation=0.4:gamma=0.7",
        ] {
            assert_matches_ffmpeg("eq", a, &format!("eq={a}"), &frames, 99.0);
        }
    }
}
