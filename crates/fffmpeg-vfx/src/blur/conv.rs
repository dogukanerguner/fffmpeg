//! `convolution` (user supplied 3x3 / 5x5 / 7x7 / row / column kernels) and the fixed
//! edge operators `sobel`, `prewitt`, `roberts`, `kirsch` and `scharr`.
//!
//! Borders are mirrored around the edge sample (`-1 → 1`), sums are exact integers and
//! only the final scale/bias step is done in single precision, truncating like ffmpeg.
use super::{map_planes, reflect_idx, Pool};
use crate::common::{self, by_depth, peak, Sample, VideoFilter};
use fffmpeg_core::{Error, Filter, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "convolution",
        "Apply a convolution kernel.",
        &[
            "0m", "1m", "2m", "3m", "0rdiv", "1rdiv", "2rdiv", "3rdiv", "0bias", "1bias", "2bias", "3bias", "0mode",
            "1mode", "2mode", "3mode",
        ],
        make_convolution,
    );
    let pos: &[&str] = &["planes", "scale", "delta"];
    common::add(reg, "sobel", "Apply the Sobel edge operator.", pos, |o| make_edge(o, Op::Sobel));
    common::add(reg, "prewitt", "Apply the Prewitt edge operator.", pos, |o| make_edge(o, Op::Prewitt));
    common::add(reg, "roberts", "Apply the Roberts cross edge operator.", pos, |o| make_edge(o, Op::Roberts));
    common::add(reg, "kirsch", "Apply the Kirsch compass edge operator.", pos, |o| make_edge(o, Op::Kirsch));
    common::add(reg, "scharr", "Apply the Scharr edge operator.", pos, |o| make_edge(o, Op::Scharr));
}

// ---------------------------------------------------------------------------------------
// convolution
// ---------------------------------------------------------------------------------------

#[derive(Clone)]
struct Kernel {
    /// Non-zero taps: (dx, dy, coefficient), offsets relative to the centre.
    taps: Vec<(isize, isize, i32)>,
    rx: usize,
    rdiv: f32,
    bias: f32,
    identity: bool,
}

struct Convolution {
    pool: Pool,
    kernels: [Kernel; 4],
}

/// ffmpeg's option names for this filter start with a digit (`0m`, `1rdiv`, ...). The
/// core argument parser only treats `key=value` as a named option when the key starts
/// like an identifier, so `0m=...` arrives as a positional value `"0m=..."` filed under
/// whatever positional slot was next. Undo that here.
fn normalise(o: &Options) -> Options {
    let mut out = Options::new();
    for (k, v) in o.iter() {
        let named = v.split_once('=').filter(|(key, _)| {
            let b = key.as_bytes();
            b.len() >= 2 && (b'0'..=b'3').contains(&b[0]) && matches!(&key[1..], "m" | "rdiv" | "bias" | "mode")
        });
        match named {
            Some((key, val)) => out.0.push((key.to_string(), val.to_string())),
            None => out.0.push((k.to_string(), v.to_string())),
        }
    }
    out
}

fn make_convolution(o: &Options) -> Result<Box<dyn Filter>> {
    let o = &normalise(o);
    common::check_known(
        "convolution",
        o,
        &[
            "0m", "1m", "2m", "3m", "0rdiv", "1rdiv", "2rdiv", "3rdiv", "0bias", "1bias", "2bias", "3bias", "0mode",
            "1mode", "2mode", "3mode",
        ],
    )?;
    let mut kernels = Vec::new();
    for p in 0..4 {
        let m = o.get(&format!("{p}m")).unwrap_or("0 0 0 0 1 0 0 0 0");
        let mut vals = Vec::new();
        for tok in m.split_whitespace() {
            let v =
                common::parse_num(tok).map_err(|_| Error::arg(format!("convolution: bad matrix element '{tok}'")))?;
            vals.push(v as i32);
            if vals.len() > 49 {
                return Err(Error::arg("convolution: too many matrix elements (max 49)"));
            }
        }
        let rdiv = common::opt_f64_range(o, &[&format!("{p}rdiv")], 0.0, 0.0, i32::MAX as f64)?;
        let bias = common::opt_f64_range(o, &[&format!("{p}bias")], 0.0, 0.0, i32::MAX as f64)?;
        let mode = common::opt_enum(o, &[&format!("{p}mode")], &[("square", 0), ("row", 1), ("column", 2)], 0)?;
        let n = vals.len();
        let (kw, kh) = match mode {
            0 => match n {
                9 => (3, 3),
                25 => (5, 5),
                49 => (7, 7),
                _ => {
                    return Err(Error::arg(format!("convolution: a square matrix needs 9, 25 or 49 elements, got {n}")))
                }
            },
            _ => {
                if n % 2 == 0 {
                    return Err(Error::arg("convolution: number of matrix elements must be odd"));
                }
                if mode == 1 {
                    (n, 1)
                } else {
                    (1, n)
                }
            }
        };
        let (rx, ry) = (kw / 2, kh / 2);
        let mut taps = Vec::new();
        for (i, v) in vals.iter().enumerate() {
            if *v != 0 {
                taps.push(((i % kw) as isize - rx as isize, (i / kw) as isize - ry as isize, *v));
            }
        }
        let sum: i64 = vals.iter().map(|v| *v as i64).sum();
        let rdiv = if rdiv == 0.0 {
            if sum == 0 {
                1.0
            } else {
                1.0 / sum as f32
            }
        } else {
            rdiv as f32
        };
        let identity = taps.len() == 1 && taps[0] == (0, 0, 1) && rdiv == 1.0 && bias == 0.0;
        kernels.push(Kernel { taps, rx, rdiv, bias: bias as f32, identity });
    }
    let kernels: [Kernel; 4] = kernels.try_into().map_err(|_| Error::arg("convolution: internal error"))?;
    Ok(common::wrap(Convolution { pool: Pool::default(), kernels }))
}

impl VideoFilter for Convolution {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let mut mask = 0;
        for (p, k) in self.kernels.iter().enumerate() {
            if !k.identity {
                mask |= 1 << p;
            }
        }
        let kernels = &self.kernels;
        let max = peak(frame.format);
        by_depth!(frame.format, T => map_planes(&mut frame, mask, &mut self.pool, |p, w, h, src, dst| {
            convolve_plane::<T>(src, dst, w, h, &kernels[p], max)
        }));
        out.push(frame);
        Ok(())
    }
}

fn convolve_plane<T: Sample>(src: &Plane, dst: &mut Plane, w: usize, h: usize, k: &Kernel, max: i32) {
    let rx = k.rx;
    // Columns [x0, x1) have their whole window inside the row and read the source directly.
    let (x0, x1) = if w > 2 * rx { (rx, w - rx) } else { (0, 0) };
    dst.data.par_chunks_mut(dst.stride).enumerate().for_each_init(
        || vec![0i32; w],
        |acc, (y, drow)| {
            let row = |dy: isize| T::line(src, reflect_idx(y as isize + dy, h), w);
            acc.fill(0);
            for (dx, dy, c) in &k.taps {
                let r = row(*dy);
                if x1 > x0 {
                    let off = (x0 as isize + *dx) as usize;
                    for (a, s) in acc[x0..x1].iter_mut().zip(&r[off..off + (x1 - x0)]) {
                        *a += *c * s.get();
                    }
                }
                // Mirrored borders.
                for x in (0..x0).chain(x1..w) {
                    acc[x] += *c * r[reflect_idx(x as isize + *dx, w)].get();
                }
            }
            for (d, a) in T::row_mut(drow).iter_mut().zip(acc.iter()) {
                *d = T::put(((*a as f32 * k.rdiv + k.bias + 0.5) as i32).clamp(0, max));
            }
        },
    );
}

// ---------------------------------------------------------------------------------------
// sobel / prewitt / roberts / kirsch / scharr
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Sobel,
    Prewitt,
    Roberts,
    Kirsch,
    Scharr,
}

struct Edge {
    pool: Pool,
    op: Op,
    planes: u32,
    scale: f32,
    delta: f32,
}

fn make_edge(o: &Options, op: Op) -> Result<Box<dyn Filter>> {
    common::check_known("edge operator", o, &["planes", "scale", "delta"])?;
    Ok(common::wrap(Edge {
        pool: Pool::default(),
        op,
        planes: common::opt_i64_range(o, &["planes"], 15, 0, 15)? as u32,
        scale: common::opt_f64_range(o, &["scale"], 1.0, 0.0, 65535.0)? as f32,
        delta: common::opt_f64_range(o, &["delta"], 0.0, -65535.0, 65535.0)? as f32,
    }))
}

impl VideoFilter for Edge {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (op, scale, delta) = (self.op, self.scale, self.delta);
        let max = peak(frame.format);
        by_depth!(frame.format, T => map_planes(&mut frame, self.planes, &mut self.pool, |_, w, h, src, dst| {
            edge_plane::<T>(src, dst, w, h, op, scale, delta, max)
        }));
        out.push(frame);
        Ok(())
    }
}

#[inline(always)]
fn finish<T: Sample>(mag: f32, scale: f32, delta: f32, max: i32) -> T {
    T::put(((mag * scale + delta) as i32).clamp(0, max))
}

/// One run of pixels: `t*`, `m*`, `b*` are the left/centre/right neighbours in the row
/// above, the row itself and the row below (all as long as `out`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn edge_run<T: Sample>(
    op: Op,
    scale: f32,
    delta: f32,
    [t0, t1, t2]: [&[T]; 3],
    [m0, m1, m2]: [&[T]; 3],
    [b0, b1, b2]: [&[T]; 3],
    out: &mut [T],
    max: i32,
) {
    let n = out.len();
    let (t0, t1, t2) = (&t0[..n], &t1[..n], &t2[..n]);
    let (m0, m1, m2) = (&m0[..n], &m1[..n], &m2[..n]);
    let (b0, b1, b2) = (&b0[..n], &b1[..n], &b2[..n]);
    let px = |s: &[T], x: usize| s[x].get();
    match op {
        Op::Sobel => {
            for (x, d) in out.iter_mut().enumerate() {
                let gx = px(t2, x) - px(t0, x) + 2 * (px(m2, x) - px(m0, x)) + px(b2, x) - px(b0, x);
                let gy = px(b0, x) - px(t0, x) + 2 * (px(b1, x) - px(t1, x)) + px(b2, x) - px(t2, x);
                *d = finish(((gx * gx + gy * gy) as f32).sqrt(), scale, delta, max);
            }
        }
        Op::Prewitt => {
            for (x, d) in out.iter_mut().enumerate() {
                let gx = px(t2, x) - px(t0, x) + px(m2, x) - px(m0, x) + px(b2, x) - px(b0, x);
                let gy = px(b0, x) - px(t0, x) + px(b1, x) - px(t1, x) + px(b2, x) - px(t2, x);
                *d = finish(((gx * gx + gy * gy) as f32).sqrt(), scale, delta, max);
            }
        }
        Op::Scharr => {
            for (x, d) in out.iter_mut().enumerate() {
                let gx = 47 * (px(t2, x) - px(t0, x)) + 162 * (px(m2, x) - px(m0, x)) + 47 * (px(b2, x) - px(b0, x));
                let gy = 47 * (px(b0, x) - px(t0, x)) + 162 * (px(b1, x) - px(t1, x)) + 47 * (px(b2, x) - px(t2, x));
                let (fx, fy) = (gx as f32 / 256.0, gy as f32 / 256.0);
                *d = finish((fx * fx + fy * fy).sqrt(), scale, delta, max);
            }
        }
        Op::Roberts => {
            // As in ffmpeg: differences of the upper-left 2x2 block along x.
            for (x, d) in out.iter_mut().enumerate() {
                let ga = px(t0, x) - px(t1, x);
                let gb = px(m1, x) - px(m0, x);
                *d = finish(((ga * ga + gb * gb) as f32).sqrt(), scale, delta, max);
            }
        }
        Op::Kirsch => {
            // Eight "5 5 5 -3 -3 -3 -3 -3" masks rotated over the neighbours in raster
            // order; the response is the largest sum.
            for (x, d) in out.iter_mut().enumerate() {
                let v = [px(t0, x), px(t1, x), px(t2, x), px(m0, x), px(m2, x), px(b0, x), px(b1, x), px(b2, x)];
                let total: i32 = v.iter().sum();
                let mut best = i32::MIN;
                for r in 0..8 {
                    let three = v[r] + v[(r + 1) & 7] + v[(r + 2) & 7];
                    best = best.max(8 * three - 3 * total);
                }
                *d = finish(best as f32, scale, delta, max);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn edge_plane<T: Sample>(src: &Plane, dst: &mut Plane, w: usize, h: usize, op: Op, scale: f32, delta: f32, max: i32) {
    dst.data.par_chunks_mut(dst.stride).enumerate().for_each(|(y, drow)| {
        let drow = T::row_mut(drow);
        let row = |dy: isize| T::line(src, reflect_idx(y as isize + dy, h), w);
        let (t, m, b) = (row(-1), row(0), row(1));
        // Interior columns read the source rows directly.
        if w > 2 {
            let n = w - 2;
            edge_run(
                op,
                scale,
                delta,
                [&t[..n], &t[1..n + 1], &t[2..]],
                [&m[..n], &m[1..n + 1], &m[2..]],
                [&b[..n], &b[1..n + 1], &b[2..]],
                &mut drow[1..w - 1],
                max,
            );
        }
        // First and last column: mirrored neighbours.
        for x in [0, w - 1] {
            let (l, r) = (reflect_idx(x as isize - 1, w), reflect_idx(x as isize + 1, w));
            let col = |s: &[T]| [[s[l]], [s[x]], [s[r]]];
            let (tc, mc, bc) = (col(t), col(m), col(b));
            edge_run(
                op,
                scale,
                delta,
                [&tc[0], &tc[1], &tc[2]],
                [&mc[0], &mc[1], &mc[2]],
                [&bc[0], &bc[1], &bc[2]],
                &mut drow[x..x + 1],
                max,
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn gray(w: usize, h: usize, data: &[u8]) -> VideoFrame {
        let mut f = solid(PixelFormat::Gray8, w, h, &[0]);
        f.planes[0].data.copy_from_slice(data);
        f
    }

    #[test]
    fn convolution_known_values() {
        // Impulse at (1,1): the output is the kernel flipped around the centre, with the
        // mirrored border adding the reflected taps at the corner: 1+3+7+9 = 20.
        let mut d = vec![0u8; 8 * 6];
        d[8 + 1] = 1;
        let o = &run_ok("convolution", "0m=1 2 3 4 5 6 7 8 9:0rdiv=1", vec![gray(8, 6, &d)])[0];
        assert_eq!(&o.planes[0].data[..4], &[20, 10, 8, 0]);
        assert_eq!(&o.planes[0].data[8..12], &[10, 5, 4, 0]);
        assert_eq!(&o.planes[0].data[16..20], &[4, 2, 1, 0]);
        // Default rdiv = 1 / sum; rounding to nearest: 240 / 9 = 26.67 -> 27.
        let mut d = vec![0u8; 8 * 6];
        d[0] = 240;
        let o = &run_ok("convolution", "0m=1 1 1 1 1 1 1 1 1", vec![gray(8, 6, &d)])[0];
        assert_eq!(&o.planes[0].data[..3], &[27, 27, 0]);
        // Row and column kernels.
        let mut d = vec![0u8; 8 * 6];
        d[2 * 8 + 3] = 1;
        let o = &run_ok("convolution", "0m=1 2 3 4 5 6 7:0rdiv=1:0mode=row", vec![gray(8, 6, &d)])[0];
        assert_eq!(&o.planes[0].data[16..24], &[8, 6, 5, 4, 3, 2, 1, 0]);
        let o = &run_ok("convolution", "0m=1 2 3:0rdiv=1:0mode=column", vec![gray(8, 6, &d)])[0];
        assert_eq!([o.planes[0].data[8 + 3], o.planes[0].data[16 + 3], o.planes[0].data[24 + 3]], [3, 2, 1]);
        // Bias and clipping.
        let o = &run_ok("convolution", "0m=0 0 0 0 2 0 0 0 0:0rdiv=1:0bias=10", vec![gray(2, 1, &[100, 130])])[0];
        assert_eq!(o.planes[0].data, vec![210, 255]);
    }

    #[test]
    fn digit_option_names() {
        // However the graph parser files `0m=...`, the filter must see it as option `0m`.
        let o = fffmpeg_core::registry::parse_filter_args(
            "0m=1 2 1:1rdiv=0.5:2mode=row:3bias=2",
            &["0m", "1m", "2m", "3m"],
        );
        let n = normalise(&o);
        assert_eq!(n.get("0m"), Some("1 2 1"));
        assert_eq!(n.get("1rdiv"), Some("0.5"));
        assert_eq!(n.get("2mode"), Some("row"));
        assert_eq!(n.get("3bias"), Some("2"));
        // Plain positional use keeps working.
        let o = fffmpeg_core::registry::parse_filter_args("1 2 1:3 2 1", &["0m", "1m"]);
        let n = normalise(&o);
        assert_eq!((n.get("0m"), n.get("1m")), (Some("1 2 1"), Some("3 2 1")));
    }

    #[test]
    fn convolution_identity_and_errors() {
        assert_identity("convolution", "", PixelFormat::Yuv420p);
        assert_identity("convolution", "0m=0 0 0 0 1 0 0 0 0:1m=0 0 1 0 0:1mode=row", PixelFormat::Yuv444p);
        assert_identity("convolution", "0m=0 0 0 0 5 0 0 0 0", PixelFormat::Yuv420p);
        assert_timestamps("convolution", "0m=0 -1 0 -1 5 -1 0 -1 0", PixelFormat::Yuv420p);
        let f = clip(PixelFormat::Gray8, 8, 8, 1);
        assert!(run("convolution", "0m=1 2 3 4", f.clone()).is_err());
        assert!(run("convolution", "0m=1 2 3 4:0mode=row", f.clone()).is_err());
        assert!(run("convolution", "0m=1 x 3", f.clone()).is_err());
        let _ = run_ok(
            "convolution",
            "0m=1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1",
            clip(PixelFormat::Yuv420p, 2, 2, 1),
        );
        let _ = run_ok("sobel", "", clip(PixelFormat::Yuv420p, 2, 2, 1));
        let _ = run_ok("kirsch", "", clip(PixelFormat::Gray8, 1, 1, 1));
    }

    #[test]
    fn edge_known_values() {
        // Ramp: +10 per column, +37 per row.
        let (w, h) = (8usize, 6usize);
        let d: Vec<u8> = (0..w * h).map(|i| ((i % w) * 10 + (i / w) * 37) as u8).collect();
        let f = gray(w, h, &d);
        let o = &run_ok("sobel", "", vec![f.clone()])[0];
        assert_eq!(&o.planes[0].data[..3], &[0, 80, 80]);
        assert_eq!(o.planes[0].data[w + 1], 255);
        let o = &run_ok("sobel", "scale=0.3:delta=1.4", vec![f.clone()])[0];
        assert_eq!(&o.planes[0].data[..2], &[1, 25]);
        assert_eq!(&o.planes[0].data[w..w + 2], &[90, 93]);
        let o = &run_ok("prewitt", "", vec![f.clone()])[0];
        assert_eq!(&o.planes[0].data[w..w + 2], &[222, 229]);
        let o = &run_ok("roberts", "", vec![f.clone()])[0];
        assert!(o.planes[0].data.iter().all(|v| *v == 14));
        let o = &run_ok("scharr", "", vec![f.clone()])[0];
        assert_eq!(&o.planes[0].data[w..w + 2], &[74, 76]);
        let o = &run_ok("kirsch", "", vec![f])[0];
        assert_eq!(&o.planes[0].data[..2], &[202, 222]);
        assert_identity("sobel", "planes=0", PixelFormat::Yuv420p);
        assert_timestamps("prewitt", "", PixelFormat::Yuv420p);
        // planes=1: chroma untouched.
        let input = clip(PixelFormat::Yuv420p, 32, 32, 1);
        let o = run_ok("sobel", "planes=1", input.clone());
        assert_eq!(o[0].planes[1], input[0].planes[1]);
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        for args in [
            "0m=0 -1 0 -1 5 -1 0 -1 0:1m=1 2 1 2 4 2 1 2 1",
            "0m=1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1:2m=-1 0 1 -2 0 2 -1 0 1:2bias=128",
            "0m=1 4 6 4 1:0mode=row:0rdiv=0.07:0bias=3.3",
            "0m=1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1",
        ] {
            if args.contains("mode=row") && differs_before_8("convolution in rows") {
                continue;
            }
            if let Some(db) = assert_matches_ffmpeg("convolution", args, &format!("convolution={args}"), &frames, 100.0)
            {
                assert!(db.is_infinite());
            }
        }
        for (name, args) in [
            ("sobel", ""),
            ("sobel", "scale=0.05:delta=3.3"),
            ("prewitt", "planes=5:scale=0.4"),
            ("roberts", "scale=2"),
            ("kirsch", "scale=0.2:delta=1"),
            ("scharr", "scale=0.7"),
        ] {
            let vf = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            assert_matches_ffmpeg(name, args, &vf, &frames, 60.0);
        }
    }

    /// Planar RGB: matrices are assigned by plane index (0 = G, 1 = B, 2 = R), like ffmpeg.
    #[test]
    fn planar_rgb_matches_ffmpeg() {
        let frames = clip(PixelFormat::Gbrp, 64, 48, 1);
        let args = "0m=1 1 1 1 1 1 1 1 1:1m=0 -1 0 -1 5 -1 0 -1 0:2m=1 2 1:2mode=row";
        if let Some(db) = assert_matches_ffmpeg("convolution", args, &format!("convolution={args}"), &frames, 100.0) {
            assert!(db.is_infinite());
        }
        assert_matches_ffmpeg("sobel", "planes=5", "sobel=planes=5", &frames, 100.0);
        // (float recursion: an occasional off-by-one against ffmpeg is expected)
        assert_matches_ffmpeg("gblur", "sigma=3:planes=6", "gblur=sigma=3:planes=6", &frames, 60.0);
        assert_matches_ffmpeg("boxblur", "3:1:cr=1:cp=2", "boxblur=3:1:cr=1:cp=2", &frames, 100.0);
        assert_matches_ffmpeg("median", "2", "median=2", &frames, 100.0);
        assert_matches_ffmpeg("avgblur", "2", "avgblur=2", &frames, 100.0);
    }
}
