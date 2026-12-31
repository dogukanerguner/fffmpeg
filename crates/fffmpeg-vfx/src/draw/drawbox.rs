//! `drawbox` and `drawgrid`: bit-exact with ffmpeg on planar YUV.
//!
//! ffmpeg's arithmetic, as observed from its output: the colour is converted to
//! limited-range BT.601 with 10-bit fixed-point coefficients; a blended sample is
//! `trunc((1 - a) * dst + a * src)` in double precision with `a = alpha / 255`; chroma
//! is blended once per *luma* pixel that maps onto the chroma sample (so a fully covered
//! 4:2:0 chroma sample is blended four times in a row). Both are reproduced with
//! look-up tables (`lut`, `lut∘lut`, ...), which also makes the filter fast.
use crate::color::Rgba;
use crate::common::{self, VideoFilter};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

const VARS: &[&str] = &["dar", "hsub", "vsub", "in_h", "ih", "in_w", "iw", "sar", "x", "y", "h", "w", "t", "fill"];
const V_X: usize = 8;
const V_Y: usize = 9;
const V_H: usize = 10;
const V_W: usize = 11;
const V_T: usize = 12;

/// Limited-range BT.601 conversion with 10-bit fixed-point coefficients.
pub(crate) fn rgb_to_yuv_ccir(c: Rgba) -> [u8; 3] {
    let fix = |x: f64| (x * 1024.0 + 0.5) as i32;
    let (r, g, b) = (c.r as i32, c.g as i32, c.b as i32);
    let y = (fix(0.299 * 219.0 / 255.0) * r
        + fix(0.587 * 219.0 / 255.0) * g
        + fix(0.114 * 219.0 / 255.0) * b
        + (512 + (16 << 10)))
        >> 10;
    let u =
        ((-fix(0.16874 * 224.0 / 255.0) * r - fix(0.33126 * 224.0 / 255.0) * g + fix(0.5 * 224.0 / 255.0) * b + 511)
            >> 10)
            + 128;
    let v = ((fix(0.5 * 224.0 / 255.0) * r - fix(0.41869 * 224.0 / 255.0) * g - fix(0.08131 * 224.0 / 255.0) * b
        + 511)
        >> 10)
        + 128;
    [y.clamp(0, 255) as u8, u.clamp(0, 255) as u8, v.clamp(0, 255) as u8]
}

/// `lut[d] = trunc((1 - a) * d + a * src)`.
fn blend_lut(src: u8, alpha: u8) -> [u8; 256] {
    let a = alpha as f64 / 255.0;
    let mut l = [0u8; 256];
    for (d, o) in l.iter_mut().enumerate() {
        // ffmpeg evaluates this in C doubles. Clang on Apple's AArch64 contracts it into a
        // fused multiply-add, the GCC builds for Linux and those for x86-64 do not; follow
        // the platform so the result is bit-exact with the ffmpeg built for the same machine.
        *o = if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) {
            (1.0 - a).mul_add(d as f64, a * src as f64) as u8
        } else {
            ((1.0 - a) * d as f64 + a * src as f64) as u8
        };
    }
    l
}

/// Most luma samples per chroma sample (4:1:0: 4×4).
const MAX_BLOCK: usize = 16;

/// `luts[k - 1]` = `lut` applied `k` times, for k = 1..=16.
fn powers(lut: &[u8; 256]) -> [[u8; 256]; MAX_BLOCK] {
    let mut out = [*lut; MAX_BLOCK];
    for k in 1..MAX_BLOCK {
        for d in 0..256 {
            out[k][d] = lut[out[k - 1][d] as usize];
        }
    }
    out
}

/// Run `f(y, row)` for rows `y0..y1` of `plane` only; in parallel when `work` (samples
/// touched) is large enough to pay for it.
fn rows_in<F>(plane: &mut Plane, y0: usize, y1: usize, work: usize, f: F)
where
    F: Fn(usize, &mut [u8]) + Sync + Send,
{
    let stride = plane.stride.max(1);
    let end = (y1 * stride).min(plane.data.len());
    if y0 * stride >= end {
        return;
    }
    let data = &mut plane.data[y0 * stride..end];
    if work >= 256 * 1024 {
        data.par_chunks_mut(stride).enumerate().for_each(|(i, r)| f(y0 + i, r));
    } else {
        data.chunks_mut(stride).enumerate().for_each(|(i, r)| f(y0 + i, r));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Box,
    Grid,
}

struct DrawBox {
    kind: Kind,
    exprs: [Expr; 5], // x, y, w, h, t
    color: Rgba,
    invert: bool,
    replace: bool,
    // configured
    x: i64,
    y: i64,
    w: i64,
    h: i64,
    t: i64,
    yuv: [u8; 3],
    luts: [[[u8; 256]; MAX_BLOCK]; 3],
    // per-geometry caches (frame width/height they were built for)
    geom: Option<Geom>,
}

/// Which pixels belong to the shape: inside `[x0,x1)×[y0,y1)` and (`row_full[y]` or in
/// one of `spans`).
struct Geom {
    fw: usize,
    fh: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    row_full: Vec<bool>,
    spans: Vec<(usize, usize)>,
    /// Number of luma samples the shape covers.
    work: usize,
}

impl Geom {
    #[allow(clippy::too_many_arguments)]
    fn new(
        fw: usize,
        fh: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        row_full: Vec<bool>,
        spans: Vec<(usize, usize)>,
    ) -> Geom {
        let span_px: usize = spans.iter().map(|s| s.1 - s.0).sum();
        let work = (y0..y1).map(|y| if row_full[y] { x1 - x0 } else { span_px }).sum();
        Geom { fw, fh, x0, x1, y0, y1, row_full, spans, work }
    }
}

fn build_spans(mask: impl Fn(usize) -> bool, x0: usize, x1: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut x = x0;
    while x < x1 {
        if mask(x) {
            let s = x;
            while x < x1 && mask(x) {
                x += 1;
            }
            spans.push((s, x));
        } else {
            x += 1;
        }
    }
    spans
}

impl DrawBox {
    fn build_geom(&self, fw: usize, fh: usize) -> Geom {
        let (x, y, w, h, t) = (self.x, self.y, self.w, self.h, self.t);
        match self.kind {
            Kind::Box => {
                let x0 = x.clamp(0, fw as i64) as usize;
                let x1 = x.saturating_add(w).clamp(0, fw as i64) as usize;
                let y0 = y.clamp(0, fh as i64) as usize;
                let y1 = y.saturating_add(h).clamp(0, fh as i64) as usize;
                let edge = |p: usize, start: i64, len: i64| {
                    let p = p as i64;
                    p - start < t || start + len - 1 - p < t
                };
                let row_full = (0..fh).map(|py| edge(py, y, h)).collect();
                let spans = build_spans(|px| edge(px, x, w), x0, x1.max(x0));
                Geom::new(fw, fh, x0, x1.max(x0), y0, y1.max(y0), row_full, spans)
            }
            Kind::Grid => {
                let m = |p: usize, off: i64, period: i64| (p as i64 - off).rem_euclid(period.max(1)) < t;
                let row_full = (0..fh).map(|py| m(py, y, h)).collect();
                let spans = build_spans(|px| m(px, x, w), 0, fw);
                Geom::new(fw, fh, 0, fw, 0, fh, row_full, spans)
            }
        }
    }
}

/// RGB is drawn on as it is, in the exact colour.
const PACKED: &[PixelFormat] = &[
    PixelFormat::Rgb24,
    PixelFormat::Bgr24,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Argb,
    PixelFormat::Abgr,
    PixelFormat::Rgb0,
    PixelFormat::Bgr0,
];

impl DrawBox {
    fn draw_rgb(&self, plane: &mut Plane, g: &Geom, rgb: [usize; 3], a: Option<usize>, bpp: usize) {
        let c = self.color;
        let full = [(g.x0, g.x1)];
        let luts = [c.r, c.g, c.b].map(|v| blend_lut(v, c.a));
        rows_in(plane, g.y0, g.y1, g.work, |y, row| {
            let spans = if g.row_full[y] { &full[..] } else { &g.spans[..] };
            for px in spans.iter().flat_map(|&(x0, x1)| x0..x1) {
                let px = &mut row[px * bpp..][..bpp];
                for (at, (lut, v)) in rgb.into_iter().zip(luts.iter().zip([c.r, c.g, c.b])) {
                    px[at] = match (self.invert, self.replace && a.is_some()) {
                        (true, _) => 255 - px[at],
                        (_, true) => v,
                        _ => lut[px[at] as usize],
                    };
                }
                if let (Some(at), true) = (a, self.replace && !self.invert) {
                    px[at] = c.a;
                }
            }
        });
    }
}

impl VideoFilter for DrawBox {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        // (gray and planar RGB go through one of these, as in ffmpeg)
        Some(common::fmts(&[PACKED, common::YUV8, common::YUVA8]))
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let d = input.pix_fmt.desc();
        let sar = if input.sar.num > 0 && input.sar.den > 0 { input.sar.as_f64() } else { 1.0 };
        let (iw, ih) = (input.width as f64, input.height as f64);
        let mut v = [0.0f64; 14];
        v[0] = iw / ih * sar;
        v[1] = d.log2_cw as f64;
        v[2] = d.log2_ch as f64;
        v[3] = ih;
        v[4] = ih;
        v[5] = iw;
        v[6] = iw;
        v[7] = sar;
        for i in V_X..=V_T {
            v[i] = f64::NAN;
        }
        v[13] = i32::MAX as f64;
        // The expressions may refer to each other: evaluate in several passes.
        let slots = [V_X, V_Y, V_W, V_H, V_T];
        for _ in 0..6 {
            for (e, &slot) in self.exprs.iter().zip(&slots) {
                v[slot] = e.eval(&v);
            }
        }
        let name = if self.kind == Kind::Box { "drawbox" } else { "drawgrid" };
        let to_int = |val: f64, what: &str| -> Result<i64> {
            if val.is_nan() {
                return Err(Error::arg(format!("{name}: cannot evaluate the expression for '{what}'")));
            }
            Ok(val.clamp(i32::MIN as f64, i32::MAX as f64) as i64)
        };
        self.x = to_int(v[V_X], "x")?;
        self.y = to_int(v[V_Y], "y")?;
        self.w = to_int(v[V_W], "w")?;
        self.h = to_int(v[V_H], "h")?;
        self.t = to_int(v[V_T], "t")?;
        if self.w < 0 || self.h < 0 {
            return Err(Error::arg(format!("{name}: size values less than 0 are not acceptable")));
        }
        if self.w == 0 {
            self.w = input.width as i64;
        }
        if self.h == 0 {
            self.h = input.height as i64;
        }
        self.geom = None;
        Ok(input.clone())
    }

    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (fw, fh) = (frame.width, frame.height);
        if self.geom.as_ref().is_none_or(|g| g.fw != fw || g.fh != fh) {
            self.geom = Some(self.build_geom(fw, fh));
        }
        let g = self.geom.as_ref().unwrap();
        if let Some((r, gr, b, a, bpp)) = rgb8_layout(frame.format) {
            self.draw_rgb(&mut frame.planes[0], g, [r, gr, b], a, bpp);
            out.push(frame);
            return Ok(());
        }
        let d = frame.format.desc();
        let (hs, vs) = (d.log2_cw as usize, d.log2_ch as usize);
        let has_alpha = d.alpha && frame.planes.len() > 3;
        let full = [(g.x0, g.x1)];
        let spans_of = |y: usize| -> &[(usize, usize)] {
            if g.row_full[y] {
                &full
            } else {
                &g.spans
            }
        };
        if g.x1 <= g.x0 || g.y1 <= g.y0 {
            out.push(frame);
            return Ok(());
        }
        let replace = self.replace && has_alpha && !self.invert;
        let alpha = self.color.a;
        if !replace && !self.invert && alpha == 0 {
            out.push(frame);
            return Ok(());
        }
        // --- luma (and alpha when replacing) -------------------------------------------
        let invert = self.invert;
        let ylut = &self.luts[0][0];
        let yv = self.yuv[0];
        let (y0, y1) = (g.y0, g.y1);
        let work = g.work;
        rows_in(&mut frame.planes[0], y0, y1, work, |y, row| {
            for &(a, b) in spans_of(y) {
                let seg = &mut row[a..b];
                if invert {
                    for p in seg {
                        *p = 255 - *p;
                    }
                } else if replace {
                    seg.fill(yv);
                } else {
                    for p in seg {
                        *p = ylut[*p as usize];
                    }
                }
            }
        });
        if invert {
            out.push(frame);
            return Ok(());
        }
        if replace {
            rows_in(&mut frame.planes[3], y0, y1, work, |y, row| {
                for &(a, b) in spans_of(y) {
                    row[a..b].fill(alpha);
                }
            });
        }
        // --- chroma: one blend per covered luma pixel -----------------------------------
        for p in 1..3 {
            let luts = &self.luts[p];
            let cv = self.yuv[p];
            rows_in(&mut frame.planes[p], y0 >> vs, ((y1 - 1) >> vs) + 1, work, |cy, row| {
                let ly0 = (cy << vs).max(y0);
                let ly1 = ((cy + 1) << vs).min(y1);
                // Luma rows of this chroma row that cover the same columns are done in one
                // pass (blending k times = one look-up in the k-th power table).
                let mut y = ly0;
                while y < ly1 {
                    let mut reps = 1;
                    while y + reps < ly1 && g.row_full[y + reps] == g.row_full[y] {
                        reps += 1;
                    }
                    for &(a, b) in spans_of(y) {
                        let (c0, c1) = (a >> hs, (b - 1) >> hs);
                        if replace {
                            row[c0..=c1].fill(cv);
                            continue;
                        }
                        for (cx, v) in row.iter_mut().enumerate().take(c1 + 1).skip(c0) {
                            let n = (b.min((cx + 1) << hs) - a.max(cx << hs)) * reps;
                            *v = luts[n - 1][*v as usize];
                        }
                    }
                    y += reps;
                }
            });
        }
        out.push(frame);
        Ok(())
    }
}

fn make(kind: Kind, o: &Options) -> Result<Box<dyn Filter>> {
    let name = if kind == Kind::Box { "drawbox" } else { "drawgrid" };
    let mut known = vec!["x", "y", "width", "w", "height", "h", "color", "c", "thickness", "t", "replace"];
    if kind == Kind::Box {
        known.push("box_source");
    }
    common::check_known(name, o, &known)?;
    let default_t = if kind == Kind::Box { "3" } else { "1" };
    let exprs = [
        common::opt_expr(o, &["x"], "0", VARS)?,
        common::opt_expr(o, &["y"], "0", VARS)?,
        common::opt_expr(o, &["width", "w"], "0", VARS)?,
        common::opt_expr(o, &["height", "h"], "0", VARS)?,
        common::opt_expr(o, &["thickness", "t"], default_t, VARS)?,
    ];
    let cs = common::opt_str(o, &["color", "c"], "black");
    let invert = cs.trim() == "invert";
    let color = if invert { Rgba::BLACK } else { Rgba::parse(cs)? };
    let yuv = rgb_to_yuv_ccir(color);
    let luts =
        [powers(&blend_lut(yuv[0], color.a)), powers(&blend_lut(yuv[1], color.a)), powers(&blend_lut(yuv[2], color.a))];
    Ok(common::wrap(DrawBox {
        kind,
        exprs,
        color,
        invert,
        replace: common::opt_bool(o, &["replace"], false)?,
        x: 0,
        y: 0,
        w: 0,
        h: 0,
        t: 0,
        yuv,
        luts,
        geom: None,
    }))
}

fn make_box(o: &Options) -> Result<Box<dyn Filter>> {
    make(Kind::Box, o)
}

fn make_grid(o: &Options) -> Result<Box<dyn Filter>> {
    make(Kind::Grid, o)
}

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "drawbox",
        "Draw a colored box on the input video.",
        &["x", "y", "width", "height", "color", "thickness", "replace"],
        make_box,
    );
    common::add(
        reg,
        "drawgrid",
        "Draw a colored grid on the input video.",
        &["x", "y", "width", "height", "color", "thickness", "replace"],
        make_grid,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn colour_conversion() {
        assert_eq!(rgb_to_yuv_ccir(Rgba::new(255, 0, 0, 255)), [81, 90, 240]);
        assert_eq!(rgb_to_yuv_ccir(Rgba::new(0, 0, 255, 255)), [41, 240, 110]);
        assert_eq!(rgb_to_yuv_ccir(Rgba::new(0x12, 0x34, 0x56, 255)), [55, 148, 111]);
        assert_eq!(rgb_to_yuv_ccir(Rgba::new(0xfe, 0x01, 0xc8, 255)), [101, 178, 225]);
        assert_eq!(rgb_to_yuv_ccir(Rgba::WHITE), [235, 128, 128]);
        assert_eq!(rgb_to_yuv_ccir(Rgba::BLACK), [16, 128, 128]);
    }

    #[test]
    fn known_small_box() {
        // Values observed from ffmpeg: drawbox=x=1:y=1:w=5:h=5:color=red@0.5:t=1 on a flat 100 frame.
        let f = solid(PixelFormat::Yuv420p, 8, 8, &[100, 100, 100]);
        let o = &run_ok("drawbox", "x=1:y=1:w=5:h=5:color=red@0.5:t=1", vec![f])[0];
        assert_eq!(o.planes[0].row(1), &[100, 90, 90, 90, 90, 90, 100, 100]);
        assert_eq!(o.planes[0].row(2), &[100, 90, 100, 100, 100, 90, 100, 100]);
        assert_eq!(o.planes[0].row(6), &[100; 8]);
        assert_eq!(o.planes[1].data, vec![95, 92, 92, 100, 92, 100, 92, 100, 92, 92, 91, 100, 100, 100, 100, 100]);
        assert_eq!(o.planes[2].row(2), &[204, 204, 221, 100]);
    }

    #[test]
    fn replace_and_invert() {
        let f = solid(PixelFormat::Yuva420p, 8, 8, &[100, 100, 100, 200]);
        let o = &run_ok("drawbox", "1:1:5:5:red@0.5:1:1", vec![f.clone()])[0];
        assert_eq!(o.planes[0].row(1), &[100, 81, 81, 81, 81, 81, 100, 100]);
        assert_eq!(o.planes[3].row(2), &[200, 127, 200, 200, 200, 127, 200, 200]);
        assert_eq!(o.planes[1].row(1), &[90, 100, 90, 100]);
        assert_eq!(o.planes[2].row(0), &[240, 240, 240, 100]);
        // Without replace the alpha plane is untouched.
        let o = &run_ok("drawbox", "1:1:5:5:red@0.5:1", vec![f.clone()])[0];
        assert!(o.planes[3].data.iter().all(|v| *v == 200));
        let o = &run_ok("drawbox", "x=-2:y=3:w=5:h=50:color=invert:t=2", vec![f])[0];
        assert_eq!(o.planes[0].row(3), &[155, 155, 155, 100, 100, 100, 100, 100]);
        assert_eq!(o.planes[0].row(7), &[100, 155, 155, 100, 100, 100, 100, 100]);
        assert!(o.planes[1].data.iter().all(|v| *v == 100));
    }

    #[test]
    fn identity_and_timestamps() {
        assert_identity("drawbox", "10:10:20:20:red@0", PixelFormat::Yuv420p);
        assert_identity("drawgrid", "w=8:h=8:c=white@0.0", PixelFormat::Yuv444p);
        assert_identity("drawbox", "x=500:y=500:w=10:h=10", PixelFormat::Yuv420p);
        assert_timestamps("drawbox", "10:10:20:20:red", PixelFormat::Yuv420p);
        assert_timestamps("drawgrid", "w=16:h=16", PixelFormat::Rgb24);
    }

    #[test]
    fn bad_arguments() {
        let f = pattern(PixelFormat::Yuv420p, 32, 32, 0);
        assert!(run("drawbox", "w=-5", vec![f.clone()]).is_err());
        assert!(run("drawbox", "color=nocolour", vec![f.clone()]).is_err());
        assert!(run("drawbox", "bogus=1", vec![f.clone()]).is_err());
        assert!(run("drawbox", "x=foo", vec![f]).is_err());
    }

    fn exact(name: &str, args: &str, fmt: PixelFormat, w: usize, h: usize) {
        let frames = clip(fmt, w, h, 2);
        let vf = format!("{name}={args}");
        let Some(theirs) = ffmpeg_vf(&vf, &frames) else {
            eprintln!("skipping {vf}: ffmpeg not found");
            return;
        };
        let ours = run_ok(name, args, frames);
        assert_eq!(ours.len(), theirs.len());
        for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
            assert!(same_pixels(a, b), "{vf} ({fmt} {w}x{h}) frame {i}: max diff {}", max_diff(a, b));
        }
    }

    #[test]
    fn drawbox_exact_vs_ffmpeg() {
        use PixelFormat::*;
        for args in [
            "x=10:y=20:w=50:h=30:color=red",
            "x=11:y=21:w=51:h=31:color=0x40c080@0.5:t=5",
            "x=7:y=9:w=33:h=27:color=yellow@0.3:t=fill",
            "x=iw/4:y=ih/4:w=iw/2:h=ih/2:t=fill",
            "x=-13:y=-7:w=40:h=40:color=blue@0.7:t=4",
            "x=70:y=50:w=200:h=200:color=white@0.9:t=7",
            "color=green@0.25:t=fill",
            "x=3:y=5:w=1:h=1:color=red@0.6",
            "x=(iw-w)/2:y=(ih-h)/2:w=41:h=w*3/4:color=pink@0.45:t=w/8",
            "5:5:20:20:invert:2",
            "x=1:y=1:w=90:h=60:c=orange@0.8:t=1:replace=1",
        ] {
            exact("drawbox", args, Yuv420p, 96, 66);
        }
        exact("drawbox", "x=11:y=21:w=51:h=31:color=0x40c080@0.5:t=5", Yuv444p, 96, 66);
        exact("drawbox", "x=11:y=21:w=51:h=31:color=0x40c080@0.5:t=5", Yuv422p, 96, 66);
        exact("drawbox", "x=9:y=3:w=51:h=31:color=cyan@0.35:t=6", Yuv410p, 96, 64);
        exact("drawbox", "x=9:y=3:w=51:h=31:color=cyan@0.35:t=6", Yuv411p, 96, 64);
        exact("drawbox", "x=9:y=3:w=51:h=31:color=cyan@0.35:t=6", Yuv440p, 96, 64);
        exact("drawbox", "x=11:y=21:w=51:h=31:color=red@0.5:t=5:replace=1", Yuva420p, 96, 66);
        exact("drawbox", "x=11:y=21:w=51:h=31:color=red@0.5:t=5", Yuva444p, 96, 66);
        exact("drawbox", "x=3:y=3:w=40:h=40:color=red@0.5:t=fill", Yuv420p, 97, 67);
    }

    #[test]
    fn drawgrid_exact_vs_ffmpeg() {
        use PixelFormat::*;
        for args in [
            "w=16:h=16",
            "x=3:y=-5:w=17:h=13:color=red@0.5:t=2",
            "width=iw/3:height=ih/3:thickness=3:color=white@0.7",
            "x=1:y=1:w=7:h=9:c=blue@0.2:t=4",
            "color=yellow",
            "w=10:h=10:t=20:c=green@0.5",
        ] {
            exact("drawgrid", args, Yuv420p, 96, 66);
            exact("drawgrid", args, Yuv444p, 50, 34);
        }
        exact("drawgrid", "x=3:y=-5:w=17:h=13:color=red@0.5:t=2:replace=1", Yuva420p, 96, 66);
        exact("drawgrid", "x=3:y=-5:w=17:h=13:color=red@0.5:t=2", Yuv410p, 96, 64);
    }
}
