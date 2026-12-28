//! `curves`: per-channel tone curves through key points (natural cubic spline or PCHIP),
//! with the stock presets. The master curve is applied on top of the channel curves.
use super::{apply_rgb_luts, non_identity, rgb_formats};
use crate::common::{self, VideoFilter};
use fffmpeg_core::{Error, Filter, Options, PixelFormat, Registry, Result, VideoFrame};

const POSITIONAL: &[&str] =
    &["preset", "master", "m", "red", "r", "green", "g", "blue", "b", "all", "psfile", "plot", "interp"];

pub fn register(reg: &mut Registry) {
    common::add(reg, "curves", "Adjust components curves.", POSITIONAL, make);
}

/// (name, red, green, blue, master) key points of the stock presets.
const PRESETS: &[(&str, &str, &str, &str, &str)] = &[
    ("none", "", "", "", ""),
    ("color_negative", "0.129/1 0.466/0.498 0.725/0", "0.109/1 0.301/0.498 0.517/0", "0.098/1 0.235/0.498 0.423/0", ""),
    (
        "cross_process",
        "0/0 0.25/0.156 0.501/0.501 0.686/0.745 1/1",
        "0/0 0.25/0.188 0.38/0.501 0.745/0.815 1/0.815",
        "0/0 0.231/0.094 0.709/0.874 1/1",
        "",
    ),
    ("darker", "", "", "", "0/0 0.5/0.4 1/1"),
    ("increase_contrast", "", "", "", "0/0 0.149/0.066 0.831/0.905 0.905/0.98 1/1"),
    ("lighter", "", "", "", "0/0 0.4/0.5 1/1"),
    ("linear_contrast", "", "", "", "0/0 0.305/0.286 0.694/0.713 1/1"),
    ("medium_contrast", "", "", "", "0/0 0.286/0.219 0.639/0.643 1/1"),
    ("negative", "0/1 1/0", "0/1 1/0", "0/1 1/0", ""),
    ("strong_contrast", "", "", "", "0/0 0.301/0.196 0.592/0.6 0.686/0.737 1/1"),
    ("vintage", "0/0.11 0.42/0.51 1/0.95", "0/0 0.50/0.48 1/1", "0/0.22 0.49/0.44 1/0.8", ""),
];

/// Parse `x0/y0 x1/y1 ...` (coordinates in [0, 1], x strictly increasing).
fn parse_points(s: &str) -> Result<Vec<(f64, f64)>> {
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for tok in s.split_whitespace() {
        let bad = || Error::arg(format!("curves: invalid key point '{tok}' (expected x/y)"));
        let (x, y) = tok.split_once('/').ok_or_else(bad)?;
        let x: f64 = x.trim().parse().map_err(|_| bad())?;
        let y: f64 = y.trim().parse().map_err(|_| bad())?;
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            return Err(Error::arg(format!("curves: key point {x}/{y} is outside the [0;1] range")));
        }
        if let Some(last) = pts.last() {
            if x <= last.0 {
                return Err(Error::arg(format!(
                    "curves: key point x coordinates must be strictly increasing ({x} follows {})",
                    last.0
                )));
            }
        }
        pts.push((x, y));
    }
    Ok(pts)
}

fn clip(v: f64, max: usize) -> u16 {
    // Truncation (not rounding) of the scaled value, as observed from ffmpeg's tables.
    let max = max as f64;
    (v * max).clamp(0.0, max) as u16
}

/// Build a table of `max + 1` entries through the key points (normalised coordinates). Segment
/// boundaries are the truncated table positions of the key points; outside the first /
/// last point the curve is flat.
fn build_curve(points: &[(f64, f64)], pchip: bool, max: usize) -> Vec<u16> {
    let mut lut: Vec<u16> = (0..=max as u16).collect();
    let n = points.len();
    if n == 0 {
        return lut;
    }
    let pos = |x: f64| ((x * max as f64) as usize).min(max);
    let first = pos(points[0].0);
    let last = pos(points[n - 1].0);
    for v in lut.iter_mut().take(first) {
        *v = clip(points[0].1, max);
    }
    for v in lut.iter_mut().skip(last) {
        *v = clip(points[n - 1].1, max);
    }
    if n == 1 {
        lut[first] = clip(points[0].1, max);
        return lut;
    }
    let xs: Vec<f64> = points.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = points.iter().map(|p| p.1).collect();
    let h: Vec<f64> = (0..n - 1).map(|i| xs[i + 1] - xs[i]).collect();
    // Per segment cubic: y = a + b t + c t^2 + d t^3, t measured from the segment start.
    let mut coef: Vec<[f64; 4]> = Vec::with_capacity(n - 1);
    if pchip {
        // Monotone piecewise cubic Hermite interpolation (Fritsch–Carlson derivatives).
        let delta: Vec<f64> = (0..n - 1).map(|i| (ys[i + 1] - ys[i]) / h[i]).collect();
        let mut d = vec![0.0f64; n];
        if n == 2 {
            d[0] = delta[0];
            d[1] = delta[0];
        } else {
            for i in 1..n - 1 {
                if delta[i - 1] * delta[i] > 0.0 {
                    let w1 = 2.0 * h[i] + h[i - 1];
                    let w2 = h[i] + 2.0 * h[i - 1];
                    d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
                }
            }
            let edge = |h0: f64, h1: f64, d0: f64, d1: f64| -> f64 {
                let mut m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
                if m * d0 <= 0.0 {
                    m = 0.0;
                } else if d0 * d1 <= 0.0 && m.abs() > 3.0 * d0.abs() {
                    m = 3.0 * d0;
                }
                m
            };
            d[0] = edge(h[0], h[1], delta[0], delta[1]);
            d[n - 1] = edge(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
        }
        for i in 0..n - 1 {
            coef.push([
                ys[i],
                d[i],
                (3.0 * delta[i] - 2.0 * d[i] - d[i + 1]) / h[i],
                (d[i] + d[i + 1] - 2.0 * delta[i]) / (h[i] * h[i]),
            ]);
        }
    } else {
        // Natural cubic spline: solve the tridiagonal system for the second derivatives.
        let mut m = vec![0.0f64; n];
        if n > 2 {
            let k = n - 2;
            let (mut diag, mut rhs) = (vec![0.0f64; k], vec![0.0f64; k]);
            for i in 0..k {
                diag[i] = 2.0 * (h[i] + h[i + 1]);
                rhs[i] = 6.0 * ((ys[i + 2] - ys[i + 1]) / h[i + 1] - (ys[i + 1] - ys[i]) / h[i]);
            }
            for i in 1..k {
                let w = h[i] / diag[i - 1];
                diag[i] -= w * h[i];
                rhs[i] -= w * rhs[i - 1];
            }
            for i in (0..k).rev() {
                let next = if i + 1 < k { m[i + 2] } else { 0.0 };
                m[i + 1] = (rhs[i] - h[i + 1] * next) / diag[i];
            }
        }
        for i in 0..n - 1 {
            coef.push([
                ys[i],
                (ys[i + 1] - ys[i]) / h[i] - h[i] * (2.0 * m[i] + m[i + 1]) / 6.0,
                m[i] / 2.0,
                (m[i + 1] - m[i]) / (6.0 * h[i]),
            ]);
        }
    }
    for (i, [a, b, c, d]) in coef.into_iter().enumerate() {
        let (x0, x1) = (pos(xs[i]), pos(xs[i + 1]));
        if pchip {
            // PCHIP is evaluated at the true abscissa, including the segment's end position.
            for (x, out) in lut.iter_mut().enumerate().take(x1 + 1).skip(x0) {
                let t = x as f64 / max as f64 - xs[i];
                *out = clip(a + b * t + c * t * t + d * t * t * t, max);
            }
        } else {
            // The natural spline is evaluated relative to the truncated start position.
            for (x, out) in lut.iter_mut().enumerate().take(x1).skip(x0) {
                let t = (x - x0) as f64 / max as f64;
                *out = clip(a + b * t + c * t * t + d * t * t * t, max);
            }
        }
    }
    lut
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("curves", o, POSITIONAL)?;
    if o.contains("psfile") {
        return Err(Error::unsupported("curves: Photoshop curve files (psfile) are not supported"));
    }
    if o.contains("plot") {
        return Err(Error::unsupported("curves: the plot option is not supported"));
    }
    let choices: Vec<(&str, i64)> = PRESETS.iter().enumerate().map(|(i, p)| (p.0, i as i64)).collect();
    let preset = &PRESETS[common::opt_enum(o, &["preset"], &choices, 0)? as usize];
    let pchip = common::opt_enum(o, &["interp"], &[("natural", 0), ("pchip", 1)], 0)? == 1;
    let all = o.get("all").filter(|s| !s.trim().is_empty());
    let pick = |names: &[&str], use_all: bool, preset: &'static str| -> Option<String> {
        common::opt(o, names)
            .filter(|s| !s.trim().is_empty())
            .or(if use_all { all } else { None })
            .or(if preset.is_empty() { None } else { Some(preset) })
            .map(|s| s.to_string())
    };
    let specs = [
        pick(&["red", "r"], true, preset.1),
        pick(&["green", "g"], true, preset.2),
        pick(&["blue", "b"], true, preset.3),
        pick(&["master", "m"], false, preset.4),
    ];
    let mut points: [Points; 4] = Default::default();
    for (p, s) in points.iter_mut().zip(&specs) {
        if let Some(s) = s {
            *p = parse_points(s)?;
        }
    }
    let mut c = Curves { points, pchip, luts: [None; 4], deep: Default::default() };
    c.luts = c.tables(255).map(|t| non_identity(std::array::from_fn(|i| t.get(i).map_or(i as u8, |v| *v as u8))));
    Ok(common::wrap(c))
}

/// Key points (x, y).
type Points = Vec<(f64, f64)>;

struct Curves {
    /// Of red, green, blue and the curve behind all of them.
    points: [Points; 4],
    pchip: bool,
    luts: [Option<[u8; 256]>; 4],
    /// Tables for samples with more than eight bits.
    deep: [Option<Vec<u16>>; 4],
}

impl Curves {
    /// The tables for samples of up to `max`; none (empty) for alpha.
    fn tables(&self, max: usize) -> [Vec<u16>; 4] {
        let curves = self.points.each_ref().map(|p| build_curve(p, self.pchip, max));
        std::array::from_fn(|c| {
            if c == 3 {
                return Vec::new();
            }
            curves[c].iter().map(|v| curves[3][*v as usize]).collect()
        })
    }
}

impl VideoFilter for Curves {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(rgb_formats())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let max = common::peak(frame.format) as usize;
        if max > 255 {
            if self.deep[0].as_ref().is_none_or(|t| t.len() != max + 1) {
                self.deep = self.tables(max).map(|t| Some(t).filter(|t| !t.is_empty()));
            }
            super::apply_rgb_tables(&mut frame, &self.deep);
        } else {
            apply_rgb_luts(&mut frame, &self.luts);
        }
        out.push(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::clip;
    use crate::testutil::*;

    #[test]
    fn spline_properties() {
        // Two points: a straight line; flat outside the points; values truncated.
        let l = build_curve(&[(0.25, 0.1), (0.75, 0.9)], false, 255);
        assert_eq!((l[0], l[63], l[64], l[65], l[191], l[255]), (25, 25, 27, 28, 229, 229));
        // One point: constant.
        assert!(build_curve(&[(0.5, 0.8)], false, 255).iter().all(|v| *v == 204));
        // Identity through the end points, both interpolators.
        for pchip in [false, true] {
            let l = build_curve(&[(0.0, 0.0), (1.0, 1.0)], pchip, 255);
            assert!(l.iter().enumerate().all(|(i, v)| *v as usize == i));
        }
        // The spline passes through its key points and PCHIP stays monotone.
        let pts = [(0.0, 0.0), (0.2, 0.6), (0.6, 0.65), (1.0, 1.0)];
        let l = build_curve(&pts, false, 255);
        assert_eq!((l[0], l[51], l[153], l[255]), (0, 153, 165, 255));
        let l = build_curve(&pts, true, 255);
        assert!(l.windows(2).all(|w| w[0] <= w[1]));
        assert!(parse_points("0.5/0.5 0.4/1").is_err());
        assert!(parse_points("0.5/1.5").is_err());
        assert!(parse_points("0.5").is_err());
    }

    #[test]
    fn identity_and_timestamps() {
        assert_identity("curves", "", PixelFormat::Rgb24);
        assert_identity("curves", "preset=none", PixelFormat::Bgra);
        assert_identity("curves", "all='0/0 1/1'", PixelFormat::Gbrp);
        assert_timestamps("curves", "preset=vintage", PixelFormat::Rgb24);
        assert!(run("curves", "preset=nosuch", clip(PixelFormat::Rgb24, 8, 8, 1)).is_err());
    }

    #[test]
    fn channels_and_master() {
        let out = run_ok("curves", "r='0/1 1/0':m='0/0 1/0.5'", vec![solid(PixelFormat::Rgb24, 8, 8, &[55, 100, 255])]);
        // red: negated (200) then the master curve halves it; green and blue only halved.
        assert_eq!(&out[0].planes[0].data[..3], &[100, 50, 127]);
        let out = run_ok("curves", "preset=negative", vec![solid(PixelFormat::Rgba, 8, 8, &[0, 100, 255, 9])]);
        assert_eq!(&out[0].planes[0].data[..4], &[255, 155, 0, 9]);
    }

    #[test]
    fn matches_ffmpeg() {
        let rgb = clip(PixelFormat::Rgb24, 96, 64, 2);
        for p in PRESETS.iter().skip(1) {
            let a = format!("preset={}", p.0);
            assert_matches_ffmpeg("curves", &a, &format!("curves={a}"), &rgb, 60.0);
        }
        for a in [
            "r='0/0.11 0.42/0.51 1/0.95':g='0.3/0.2 0.7/0.9':master='0/0 0.5/0.6 1/1'",
            "all='0/0 0.1/0.4 0.5/0.5 0.9/0.6 1/1':interp=pchip",
            "preset=cross_process:interp=pchip",
            "preset=vintage:b='0/0 0.3/0.5 0.6/0.55 1/1':interp=pchip",
        ] {
            assert_matches_ffmpeg("curves", a, &format!("curves={a}"), &rgb, 60.0);
        }
    }
}
