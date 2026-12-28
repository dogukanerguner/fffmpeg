//! `geq`: a generic equation for every sample of every plane.
//!
//! Behaviour taken from ffmpeg's output: the expressions see the coordinates and the size
//! of the *plane* being written (`X`, `Y`, `W`, `H`; `SW`/`SH` are its scale against the
//! picture), `N` and `T`; `lum(x,y)`, `cb`, `cr`, `alpha`, `r`, `g`, `b` and `p` (the
//! plane being written) read the input picture with clamped coordinates, bilinear by
//! default; the result is truncated towards zero and stored without clipping (it wraps,
//! as in C); a missing chroma expression is the other chroma expression or the luma one,
//! a missing colour in RGB mode is that colour unchanged, and missing alpha gives 0.
use crate::common::*;
use fffmpeg_core::expr::{Expr, ExprState};
use fffmpeg_core::traits::{Filter, LinkInfo};
use fffmpeg_core::{Error, Options, PixelFormat, Registry, Result, VideoFrame};
use rayon::prelude::*;
use std::sync::OnceLock;

const VARS: &[&str] = &["X", "Y", "W", "H", "N", "SW", "SH", "T"];
/// Functions of the expressions; the index decides the plane (see `plane_of`).
const FUNCS: &[(&str, usize)] = &[
    ("lum", 2),
    ("cb", 2),
    ("cr", 2),
    ("alpha", 2),
    ("g", 2),
    ("b", 2),
    ("r", 2),
    ("p", 2),
    ("lumsum", 2),
    ("cbsum", 2),
    ("crsub", 2),
    ("alphasum", 2),
    ("crsum", 2),
];

struct Geq {
    /// Expressions in the order of the options: lum, cb, cr, alpha, r, g, b.
    given: [Option<Expr>; 7],
    rgb: bool,
    bilinear: bool,
    n: u64,
}

fn yuv_formats() -> Vec<PixelFormat> {
    use PixelFormat::*;
    vec![
        Yuv444p,
        Yuv422p,
        Yuv420p,
        Yuv411p,
        Yuv410p,
        Yuv440p,
        Yuva444p,
        Yuva422p,
        Yuva420p,
        Gray8,
        Yuv444p10le,
        Yuv422p10le,
        Yuv420p10le,
        Yuv444p12le,
        Yuv422p12le,
        Yuv420p12le,
        Yuv444p16le,
        Yuv422p16le,
        Yuv420p16le,
        Gray16le,
        Gray10le,
        Gray12le,
        Yuva444p10le,
        Yuva422p10le,
        Yuva420p10le,
    ]
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    check_known(
        "geq",
        o,
        &[
            "lum_expr",
            "lum",
            "cb_expr",
            "cb",
            "cr_expr",
            "cr",
            "alpha_expr",
            "a",
            "red_expr",
            "r",
            "green_expr",
            "g",
            "blue_expr",
            "b",
            "interpolation",
            "i",
        ],
    )?;
    let parse = |names: &[&str]| -> Result<Option<Expr>> {
        match opt(o, names) {
            Some(s) => Ok(Some(Expr::parse_with(s, VARS, FUNCS).map_err(|e| Error::arg(format!("geq: {e}")))?)),
            None => Ok(None),
        }
    };
    let given = [
        parse(&["lum_expr", "lum"])?,
        parse(&["cb_expr", "cb"])?,
        parse(&["cr_expr", "cr"])?,
        parse(&["alpha_expr", "a"])?,
        parse(&["red_expr", "r"])?,
        parse(&["green_expr", "g"])?,
        parse(&["blue_expr", "b"])?,
    ];
    let yuv = given[0].is_some() || given[1].is_some() || given[2].is_some();
    let rgb = given[4].is_some() || given[5].is_some() || given[6].is_some();
    if yuv && rgb {
        return Err(Error::arg("Either YCbCr or RGB but not both must be specified"));
    }
    if given[0].is_none() && !rgb {
        return Err(Error::arg("A luminance or RGB expression is mandatory"));
    }
    let bilinear =
        opt_enum(o, &["interpolation", "i"], &[("nearest", 0), ("n", 0), ("bilinear", 1), ("b", 1)], 1)? == 1;
    Ok(wrap(Geq { given, rgb, bilinear, n: 0 }))
}

/// One plane of the input, read as numbers.
struct Src<'a> {
    data: &'a [u8],
    stride: usize,
    w: usize,
    h: usize,
    wide: bool,
    /// Sums over the rectangle from the origin, built on first use.
    integral: OnceLock<Vec<f64>>,
}

impl Src<'_> {
    #[inline]
    fn at(&self, x: usize, y: usize) -> f64 {
        if self.wide {
            let i = y * self.stride + 2 * x;
            u16::from_le_bytes([self.data[i], self.data[i + 1]]) as f64
        } else {
            self.data[y * self.stride + x] as f64
        }
    }
    fn sample(&self, x: f64, y: f64, bilinear: bool) -> f64 {
        if self.w == 0 || self.h == 0 {
            return 0.0;
        }
        let clampf = |v: f64, max: usize| if v.is_nan() { 0.0 } else { v.clamp(0.0, max as f64) };
        let (x, y) = (clampf(x, self.w - 1), clampf(y, self.h - 1));
        let (xi, yi) = (x as usize, y as usize);
        if !bilinear {
            return self.at(xi, yi);
        }
        let (fx, fy) = (x - xi as f64, y - yi as f64);
        let (x1, y1) = ((xi + 1).min(self.w - 1), (yi + 1).min(self.h - 1));
        (1.0 - fy) * ((1.0 - fx) * self.at(xi, yi) + fx * self.at(x1, yi))
            + fy * ((1.0 - fx) * self.at(xi, y1) + fx * self.at(x1, y1))
    }
    fn sum(&self, x: f64, y: f64) -> f64 {
        if self.w == 0 || self.h == 0 {
            return 0.0;
        }
        let table = self.integral.get_or_init(|| {
            let mut t = vec![0.0f64; self.w * self.h];
            for y in 0..self.h {
                let mut row = 0.0;
                for x in 0..self.w {
                    row += self.at(x, y);
                    t[y * self.w + x] = row + if y > 0 { t[(y - 1) * self.w + x] } else { 0.0 };
                }
            }
            t
        });
        let c = |v: f64, max: usize| if v.is_nan() { 0 } else { v.clamp(0.0, max as f64) as usize };
        table[c(y, self.h - 1) * self.w + c(x, self.w - 1)]
    }
}

impl crate::common::VideoFilter for Geq {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(if self.rgb {
            crate::common::fmts(&[crate::common::GBR8, crate::common::GBR_DEEP])
        } else {
            yuv_formats()
        })
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.n = 0;
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let nplanes = fmt.desc().planes as usize;
        let wide = fmt.bytes_per_sample() > 1;
        let (w, h) = (frame.width, frame.height);
        let srcs: Vec<Src> = (0..nplanes)
            .map(|p| Src {
                data: &frame.planes[p].data,
                stride: frame.planes[p].stride,
                w: fmt.plane_width(p, w),
                h: fmt.plane_height(p, h),
                wide,
                integral: OnceLock::new(),
            })
            .collect();
        let t = frame_time(&frame);
        let n = self.n as f64;
        self.n += 1;
        let mut dst = like(&frame);
        let g = &self.given;
        // Identity for the colours of RGB mode that have no expression.
        for p in 0..nplanes {
            // which expression writes this plane (None: see below)
            let expr: Option<&Expr> = if self.rgb {
                match p {
                    0 => g[5].as_ref(),
                    1 => g[6].as_ref(),
                    2 => g[4].as_ref(),
                    _ => g[3].as_ref(),
                }
            } else {
                match p {
                    0 => g[0].as_ref(),
                    1 => g[1].as_ref().or(g[2].as_ref()).or(g[0].as_ref()),
                    2 => g[2].as_ref().or(g[1].as_ref()).or(g[0].as_ref()),
                    _ => g[3].as_ref(),
                }
            };
            let (pw, ph) = (srcs[p].w, srcs[p].h);
            let plane = &mut dst.planes[p];
            let stride = plane.stride.max(1);
            let Some(expr) = expr else {
                if p < 3 {
                    // RGB mode: the colour passes
                    let rb = fmt.plane_row_bytes(p, w);
                    for y in 0..ph {
                        plane.data[y * stride..y * stride + rb]
                            .copy_from_slice(&frame.planes[p].data[y * srcs[p].stride..y * srcs[p].stride + rb]);
                    }
                } else {
                    plane.data.fill(0);
                }
                continue;
            };
            let (sw, sh) = (pw as f64 / w.max(1) as f64, ph as f64 / h.max(1) as f64);
            let bilinear = self.bilinear;
            let srcs = &srcs;
            let row = |y: usize, row: &mut [u8]| {
                let mut st = ExprState::new();
                let mut user = |f: usize, a: &[f64]| -> f64 {
                    let plane = match f {
                        0 | 4 | 8 => 0,
                        1 | 5 | 9 => 1,
                        2 | 6 | 10 | 12 => 2,
                        3 | 11 => 3,
                        _ => p,
                    };
                    let Some(s) = srcs.get(plane) else { return 0.0 };
                    let (x, yy) = (a.first().copied().unwrap_or(0.0), a.get(1).copied().unwrap_or(0.0));
                    if (8..=12).contains(&f) {
                        s.sum(x, yy)
                    } else {
                        s.sample(x, yy, bilinear)
                    }
                };
                let mut vars = [0.0, y as f64, pw as f64, ph as f64, n, sw, sh, t];
                for x in 0..pw {
                    vars[0] = x as f64;
                    // C's conversion: towards zero through a 32-bit integer, then the low bits
                    let v = expr.eval_full(&vars, &mut st, &mut user) as i32;
                    if wide {
                        row[2 * x..2 * x + 2].copy_from_slice(&(v as u16).to_le_bytes());
                    } else {
                        row[x] = v as u8;
                    }
                }
            };
            if pw * ph >= 64 * 64 {
                plane.data.par_chunks_mut(stride).take(ph).enumerate().for_each(|(y, r)| row(y, r));
            } else {
                plane.data.chunks_mut(stride).take(ph).enumerate().for_each(|(y, r)| row(y, r));
            }
        }
        out.push(dst);
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    add(reg, "geq", "Apply generic equation to each pixel.", &["lum_expr", "cb_expr", "cr_expr", "alpha_expr"], make);
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::{Frame, Rational};

    fn run(args: &str, mut f: VideoFrame) -> Result<VideoFrame> {
        let o = fffmpeg_core::registry::parse_filter_args(args, &["lum_expr", "cb_expr", "cr_expr", "alpha_expr"]);
        let mut flt = make(&o)?;
        let info = LinkInfo::video(f.width, f.height, f.format, Rational::new(25, 1), Rational::new(1, 25));
        flt.configure(&[info])?;
        f.pts = Some(2);
        f.time_base = Rational::new(1, 25);
        let mut out = Vec::new();
        flt.push(0, Frame::Video(f), &mut out)?;
        match out.pop() {
            Some((_, Frame::Video(v))) => Ok(v),
            _ => Err(Error::invalid("no frame")),
        }
    }

    fn gradient() -> VideoFrame {
        // the picture of the reference run: lum = X*X*3 + Y*7, cb = X*40 + Y, cr = 128
        let f = VideoFrame::new(PixelFormat::Yuv420p, 8, 4);
        run("lum='X*X*3+Y*7':cb='X*40+Y':cr=128", f).unwrap()
    }

    #[test]
    fn values_match_ffmpeg() {
        let g = gradient();
        assert_eq!(g.planes[0].row(0)[..8], [0x00, 0x03, 0x0c, 0x1b, 0x30, 0x4b, 0x6c, 0x93]);
        assert_eq!(g.planes[0].row(3)[..8], [0x15, 0x18, 0x21, 0x30, 0x45, 0x60, 0x81, 0xa8]);
        assert_eq!(g.planes[1].row(1)[..4], [0x01, 0x29, 0x51, 0x79]);
        assert_eq!(g.planes[2].row(0)[..4], [0x80; 4]);
        // truncation and wrap-around instead of rounding and clipping
        let f = run("lum='X*100-200'", VideoFrame::new(PixelFormat::Gray8, 8, 1)).unwrap();
        assert_eq!(f.planes[0].row(0)[..8], [0x38, 0x9c, 0x00, 0x64, 0xc8, 0x2c, 0x90, 0xf4]);
        let f = run("lum='X/2+0.5*Y'", VideoFrame::new(PixelFormat::Gray8, 8, 2)).unwrap();
        assert_eq!(f.planes[0].row(1)[..8], [0, 1, 1, 2, 2, 3, 3, 4]);
        // chroma falls back to luma, in plane coordinates; W, H, SW are the plane's
        let f = run("lum='X*10'", VideoFrame::new(PixelFormat::Yuv420p, 8, 4)).unwrap();
        assert_eq!(f.planes[1].row(1)[..4], [0, 10, 20, 30]);
        let f = run("lum=0:cb='W+H*10':cr='SW*100+X'", VideoFrame::new(PixelFormat::Yuv420p, 8, 4)).unwrap();
        assert_eq!(f.planes[1].row(0)[..4], [0x18; 4]);
        assert_eq!(f.planes[2].row(0)[..4], [0x32, 0x33, 0x34, 0x35]);
        // N and T
        let f = run("lum='N*10+T*100'", VideoFrame::new(PixelFormat::Gray8, 2, 2)).unwrap();
        assert_eq!(f.planes[0].row(0)[0], 8);
    }

    #[test]
    fn sampling_matches_ffmpeg() {
        let luma = |args: &str| {
            let mut g = gradient();
            g.format = PixelFormat::Gray8;
            g.planes.truncate(1);
            run(args, g).unwrap().planes[0].row(0)[..8].to_vec()
        };
        assert_eq!(luma("lum='lum(X+0.5,Y)'"), [0x01, 0x07, 0x13, 0x25, 0x3d, 0x5b, 0x7f, 0x93]);
        assert_eq!(luma("lum='lum(X+0.25,Y+0.5)'"), [0x04, 0x08, 0x13, 0x23, 0x3a, 0x56, 0x79, 0x96]);
        assert_eq!(luma("lum='lum(X+0.99,Y)':i=n"), [0x00, 0x03, 0x0c, 0x1b, 0x30, 0x4b, 0x6c, 0x93]);
        assert_eq!(luma("lum='lum(X-3,Y)'"), [0, 0, 0, 0, 0x03, 0x0c, 0x1b, 0x30]);
        assert_eq!(luma("lum='p(X+100,Y-9)'"), [0x93; 8]);
        let f = run("lum=0:cb='p(X+1,Y)':cr='lum(X,Y)'", gradient()).unwrap();
        assert_eq!(f.planes[1].row(0)[..4], [0x28, 0x50, 0x78, 0x78]);
        assert_eq!(f.planes[2].row(1)[..4], [0x07, 0x0a, 0x13, 0x22]);
    }

    #[test]
    fn rgb_alpha_and_depth() {
        let mut f = VideoFrame::new(PixelFormat::Gbrap, 2, 2);
        f.planes[0].data.fill(0x20);
        f.planes[1].data.fill(0x30);
        f.planes[2].data.fill(0x10);
        f.planes[3].data.fill(0xff);
        let o = run("r='r(X,Y)+X'", f).unwrap();
        assert_eq!(o.planes[0].row(0)[..2], [0x20, 0x20]);
        assert_eq!(o.planes[1].row(0)[..2], [0x30, 0x30]);
        assert_eq!(o.planes[2].row(0)[..2], [0x10, 0x11]);
        assert_eq!(o.planes[3].row(0)[..2], [0, 0]);
        let o = run("lum=1:a='X*5+7'", VideoFrame::new(PixelFormat::Yuva420p, 2, 2)).unwrap();
        assert_eq!(o.planes[3].row(1)[..2], [7, 12]);
        let o = run("lum='X*600+Y':cb=2000:cr=65537", VideoFrame::new(PixelFormat::Yuv420p10le, 2, 2)).unwrap();
        assert_eq!(o.planes[0].row(1)[..4], [0x01, 0x00, 0x59, 0x02]);
        assert_eq!(o.planes[1].row(0)[..2], [0xd0, 0x07]);
        assert_eq!(o.planes[2].row(0)[..2], [0x01, 0x00]);
    }

    #[test]
    fn option_errors() {
        let gray = || VideoFrame::new(PixelFormat::Gray8, 2, 2);
        assert!(run("cb=1", gray()).is_err());
        assert!(run("lum=1:r=1", gray()).is_err());
        assert!(run("lum='nope(1)'", gray()).is_err());
        assert!(run("lum=1:interpolation=cubic", gray()).is_err());
        assert!(run("lum='lumsum(X,Y)+0*alpha(X,Y)'", gray()).is_ok());
    }
}
