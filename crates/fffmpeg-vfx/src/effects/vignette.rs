//! `vignette`: natural lens vignetting (cos⁴ falloff) or its inverse.
use crate::common::{self, VideoFilter};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{Filter, LinkInfo, Options, PixelFormat, PixelKind, Registry, Result, VideoFrame};
use rayon::prelude::*;

const VARS: &[&str] = &["w", "h", "n", "pts", "r", "t", "tb"];

struct Vignette {
    angle: Expr,
    x0: Expr,
    y0: Expr,
    backward: bool,
    eval_frame: bool,
    dither: bool,
    aspect: f64,
    // runtime
    w: usize,
    h: usize,
    rate: f64,
    fmap: Vec<f32>,
    n: u64,
}

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "vignette",
        "Make or reverse a vignette effect.",
        &["angle", "x0", "y0", "mode", "eval", "dither", "aspect"],
        make,
    );
}

fn parse_aspect(s: &str) -> Result<f64> {
    if let Some(r) = fffmpeg_core::Rational::parse(s) {
        if r.den != 0 {
            return Ok(r.num as f64 / r.den as f64);
        }
    }
    common::parse_num(s)
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("vignette", o, &["angle", "a", "x0", "y0", "mode", "eval", "dither", "aspect"])?;
    let aspect = match common::opt(o, &["aspect"]) {
        Some(s) => parse_aspect(s)?,
        None => 1.0,
    };
    if !(aspect >= 0.0) || !aspect.is_finite() {
        return Err(fffmpeg_core::Error::arg("vignette: invalid aspect"));
    }
    Ok(common::wrap(Vignette {
        angle: common::opt_expr(o, &["angle", "a"], "PI/5", VARS)?,
        x0: common::opt_expr(o, &["x0"], "w/2", VARS)?,
        y0: common::opt_expr(o, &["y0"], "h/2", VARS)?,
        backward: common::opt_enum(o, &["mode"], &[("forward", 0), ("backward", 1)], 0)? == 1,
        eval_frame: common::opt_enum(o, &["eval"], &[("init", 0), ("frame", 1)], 0)? == 1,
        dither: common::opt_bool(o, &["dither"], true)?,
        aspect,
        w: 0,
        h: 0,
        rate: f64::NAN,
        fmap: Vec::new(),
        n: 0,
    }))
}

impl Vignette {
    fn update(&mut self, w: usize, h: usize, pts: f64, t: f64, tb: f64) {
        let n = if self.eval_frame { self.n as f64 } else { f64::NAN };
        let vals = [w as f64, h as f64, n, pts, self.rate, t, tb];
        let mut angle = self.angle.eval(&vals);
        if !angle.is_finite() {
            angle = 0.0;
        }
        // The angle is kept in single precision.
        let angle = angle.clamp(0.0, std::f64::consts::FRAC_PI_2) as f32 as f64;
        let x0 = self.x0.eval(&vals);
        let y0 = self.y0.eval(&vals);
        let (x0, y0) =
            (if x0.is_finite() { x0 } else { w as f64 / 2.0 }, if y0.is_finite() { y0 } else { h as f64 / 2.0 });
        // The aspect stretches the vertical axis of the falloff ellipse.
        let (xscale, yscale) = (1.0, self.aspect);
        let dmax = (w as f64 / 2.0).hypot(h as f64 / 2.0);
        let backward = self.backward;
        self.fmap.resize(w * h, 0.0);
        // Horizontal distances are the same on every row.
        let xx: Vec<f64> = (0..w)
            .map(|x| {
                let v = ((x as f64 - x0) * xscale).trunc();
                v * v
            })
            .collect();
        self.fmap.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
            let yy = ((y as f64 - y0) * yscale).trunc();
            let yy = yy * yy;
            for (dst, xx) in row.iter_mut().zip(&xx) {
                let dnorm = (xx + yy).sqrt() / dmax;
                let f = if dnorm > 1.0 {
                    0.0
                } else {
                    let c = (angle * dnorm).cos();
                    (c * c) * (c * c)
                };
                *dst = if backward { (1.0 / f) as f32 } else { f as f32 };
            }
        });
        self.w = w;
        self.h = h;
    }
}

#[inline(always)]
fn lcg(s: &mut u32) -> f32 {
    let v = *s as f32 * (1.0 / 4294967296.0);
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    // Keep strictly below 1 after the f32 rounding.
    v.min(0.99999994)
}

#[inline(always)]
fn to_u8(v: f32) -> u8 {
    // Truncation toward zero with saturation (NaN → 0).
    v as u8
}

fn row_seed(n: u64, p: usize, y: usize) -> u32 {
    let mut x = (n as u32).wrapping_mul(0x9E37_79B9) ^ ((p as u32) << 29) ^ (y as u32).wrapping_mul(0x85EB_CA6B);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^ (x >> 12)
}

impl VideoFilter for Vignette {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[common::YUV8, &[PixelFormat::Rgb24, PixelFormat::Bgr24, PixelFormat::Gray8]]))
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.n = 0;
        self.rate = if input.frame_rate.num > 0 && input.frame_rate.den > 0 {
            input.frame_rate.num as f64 / input.frame_rate.den as f64
        } else {
            f64::NAN
        };
        let tb = input.time_base.as_f64();
        self.update(input.width, input.height, f64::NAN, f64::NAN, tb);
        Ok(input.clone())
    }

    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (w, h) = (f.width, f.height);
        if self.eval_frame || w != self.w || h != self.h {
            let pts = f.pts.map_or(f64::NAN, |p| p as f64);
            self.update(w, h, pts, common::frame_time(&f), f.time_base.as_f64());
        }
        let fmap = &self.fmap;
        let dither = self.dither;
        let n = self.n;
        let fmt = f.format;
        let d = fmt.desc();
        if d.kind == PixelKind::PackedRgb {
            let step = rgb8_layout(fmt).map_or(3, |l| l.4);
            common::par_rows(&mut f.planes[0], h, |y, row| {
                let fm = &fmap[y * w..(y + 1) * w];
                let mut seed = row_seed(n, 0, y);
                for (px, &fv) in row[..w * step].chunks_exact_mut(step).zip(fm) {
                    for c in px.iter_mut().take(3) {
                        let dv = if dither { lcg(&mut seed) } else { 0.0 };
                        *c = to_u8(*c as f32 * fv + dv);
                    }
                }
            });
        } else {
            let np = if d.kind == PixelKind::PlanarYuv { 3 } else { 1 };
            for p in 0..np {
                let (pw, ph) = common::plane_dims(fmt, p, w, h);
                let (hs, vs) = if p == 0 { (0, 0) } else { (d.log2_cw as usize, d.log2_ch as usize) };
                common::par_rows(&mut f.planes[p], ph, |y, row| {
                    let fy = (y << vs).min(h - 1);
                    let fm = &fmap[fy * w..(fy + 1) * w];
                    let row = &mut row[..pw];
                    let mut seed = row_seed(n, p, y);
                    if p == 0 {
                        if dither {
                            for (v, &fv) in row.iter_mut().zip(fm) {
                                *v = to_u8(*v as f32 * fv + lcg(&mut seed));
                            }
                        } else {
                            for (v, &fv) in row.iter_mut().zip(fm) {
                                *v = to_u8(*v as f32 * fv);
                            }
                        }
                    } else {
                        for (x, v) in row.iter_mut().enumerate() {
                            let fv = fm[(x << hs).min(w - 1)];
                            let dv = if dither { lcg(&mut seed) } else { 0.0 };
                            *v = to_u8(fv * (*v as f32 - 127.0) + 127.0 + dv);
                        }
                    }
                });
            }
        }
        self.n += 1;
        out.push(f);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn identity_at_zero_angle() {
        assert_identity("vignette", "angle=0:dither=0", PixelFormat::Yuv444p);
        assert_identity("vignette", "a=0:dither=0", PixelFormat::Rgb24);
    }

    #[test]
    fn timestamps() {
        assert_timestamps("vignette", "", PixelFormat::Yuv420p);
        assert_timestamps("vignette", "PI/4:eval=frame:x0=w/2+n", PixelFormat::Gray8);
    }

    #[test]
    fn known_values() {
        let mut f = solid(PixelFormat::Yuv420p, 16, 8, &[200, 200, 60]);
        f.pts = Some(0);
        let out = run_ok("vignette", "dither=0", vec![f.clone()]);
        assert_eq!(
            &out[0].planes[0].data[..16],
            &[85, 101, 116, 131, 144, 155, 163, 168, 170, 168, 163, 155, 144, 131, 116, 101]
        );
        assert_eq!(&out[0].planes[1].data[..8], &[158, 169, 179, 186, 189, 186, 179, 169]);
        assert_eq!(&out[0].planes[2].data[..8], &[98, 87, 78, 72, 69, 72, 78, 87]);
        // centre is untouched, corners are darker
        assert_eq!(out[0].planes[0].row(4)[8], 200);
        let out = run_ok("vignette", "dither=0:mode=backward", vec![f]);
        assert_eq!(out[0].planes[0].data[0], 255);
        assert_eq!(out[0].planes[0].row(4)[8], 200);
    }

    #[test]
    fn dither_is_deterministic() {
        let a = run_ok("vignette", "", clip(PixelFormat::Yuv420p, 64, 48, 2));
        let b = run_ok("vignette", "", clip(PixelFormat::Yuv420p, 64, 48, 2));
        assert!(same_pixels(&a[1], &b[1]));
    }

    #[test]
    fn bad_options() {
        assert!(run("vignette", "angle=foo(", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
        assert!(run("vignette", "mode=sideways", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 96, 64, 3);
        assert_matches_ffmpeg("vignette", "dither=0", "vignette=dither=0", &frames, 100.0);
        assert_matches_ffmpeg("vignette", "PI/3:30:20:dither=0", "vignette=PI/3:30:20:dither=0", &frames, 100.0);
        assert_matches_ffmpeg("vignette", "dither=0:aspect=16/9", "vignette=dither=0:aspect=16/9", &frames, 100.0);
        assert_matches_ffmpeg("vignette", "dither=0:aspect=1/2", "vignette=dither=0:aspect=1/2", &frames, 100.0);
        assert_matches_ffmpeg("vignette", "", "vignette", &frames, 45.0);
        assert_matches_ffmpeg(
            "vignette",
            "angle=PI/4+n/10:eval=frame:dither=0",
            "vignette=angle=PI/4+n/10:eval=frame:dither=0",
            &frames,
            100.0,
        );
        let f422 = clip(PixelFormat::Yuv422p, 96, 64, 2);
        assert_matches_ffmpeg("vignette", "dither=0", "vignette=dither=0", &f422, 100.0);
        let rgb = clip(PixelFormat::Rgb24, 96, 64, 2);
        assert_matches_ffmpeg("vignette", "dither=0", "vignette=dither=0", &rgb, 100.0);
        // backward: where the factor is infinite the result depends on float corner cases
        assert_matches_ffmpeg(
            "vignette",
            "PI/8:mode=backward:dither=0",
            "vignette=PI/8:mode=backward:dither=0",
            &frames,
            60.0,
        );
    }
}
