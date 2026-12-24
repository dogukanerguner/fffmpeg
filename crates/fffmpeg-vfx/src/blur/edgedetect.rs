//! `edgedetect`: Canny edge detector — 5x5 Gaussian smoothing, Sobel gradient with a
//! quantised direction, non-maximum suppression and a double threshold.
use super::{map_planes, nplanes, Pool};
use crate::common::{self, VideoFilter};
use fffmpeg_core::{Filter, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(reg, "edgedetect", "Detect and draw edges.", &["high", "low", "mode", "planes"], make);
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Wires,
    ColorMix,
    Canny,
}

struct EdgeDetect {
    pool: Pool,
    low: u8,
    high: u8,
    mode: Mode,
    planes: u32,
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("edgedetect", o, &["high", "low", "mode", "planes"])?;
    let high = common::opt_f64_range(o, &["high"], 50.0 / 255.0, 0.0, 1.0)?;
    let low = common::opt_f64_range(o, &["low"], 20.0 / 255.0, 0.0, 1.0)?;
    if low > high {
        return Err(fffmpeg_core::Error::arg("edgedetect: low threshold must not exceed the high threshold"));
    }
    let mode = match common::opt_enum(o, &["mode"], &[("wires", 0), ("colormix", 1), ("canny", 2)], 0)? {
        0 => Mode::Wires,
        1 => Mode::ColorMix,
        _ => Mode::Canny,
    };
    // Plane flags: y/g = first plane, u/b = second, v/r = third.
    let planes =
        common::opt_flags(o, &["planes"], &[("y", 1), ("u", 2), ("v", 4), ("g", 1), ("b", 2), ("r", 4)], 7)? as u32;
    Ok(common::wrap(EdgeDetect {
        pool: Pool::default(),
        low: (low * 255.0 + 0.5) as u8,
        high: (high * 255.0 + 0.5) as u8,
        mode,
        planes: planes & 7,
    }))
}

impl VideoFilter for EdgeDetect {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(match self.mode {
            Mode::Wires => vec![PixelFormat::Gray8],
            Mode::ColorMix => vec![PixelFormat::Gbrp, PixelFormat::Gray8],
            Mode::Canny => common::fmts(&[common::YUV8, &[PixelFormat::Gbrp, PixelFormat::Gray8]]),
        })
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (low, high, mode) = (self.low, self.high, self.mode);
        let mask = if mode == Mode::Canny { self.planes } else { (1 << nplanes(frame.format)) - 1 };
        map_planes(&mut frame, mask, &mut self.pool, |_, w, h, src, dst| {
            canny(src, dst, w, h, low, high);
            if mode == Mode::ColorMix {
                common::par_rows2(src, dst, h, |_, s, d| {
                    for (d, s) in d[..w].iter_mut().zip(&s[..w]) {
                        *d = ((*d as u16 + *s as u16) >> 1) as u8;
                    }
                });
            }
        });
        out.push(frame);
        Ok(())
    }
}

const DIR_45UP: u8 = 0;
const DIR_45DOWN: u8 = 1;
const DIR_HORIZONTAL: u8 = 2;
const DIR_VERTICAL: u8 = 3;

/// Quantise the gradient direction to one of four sectors (boundaries at 22.5° and 67.5°).
#[inline(always)]
fn direction(mut gx: i32, mut gy: i32) -> u8 {
    // tan(pi/8) and tan(3pi/8) in 16.16 fixed point.
    const TAN_PI_8: i64 = 27146;
    const TAN_3PI_8: i64 = 158218;
    if gx == 0 {
        return DIR_VERTICAL;
    }
    if gx < 0 {
        gx = -gx;
        gy = -gy;
    }
    let gy = (gy as i64) << 16;
    let t1 = TAN_PI_8 * gx as i64;
    let t3 = TAN_3PI_8 * gx as i64;
    if gy > -t3 && gy < -t1 {
        DIR_45UP
    } else if gy > -t1 && gy < t1 {
        DIR_HORIZONTAL
    } else if gy > t1 && gy < t3 {
        DIR_45DOWN
    } else {
        DIR_VERTICAL
    }
}

fn canny(src: &Plane, dst: &mut Plane, w: usize, h: usize, low: u8, high: u8) {
    let (ss, sdata) = (src.stride, &src.data);
    let srow = |y: usize| &sdata[y * ss..y * ss + w];

    // 1. 5x5 Gaussian (sigma 1.4, weights sum to 159); a 2 pixel border is copied.
    let mut blur = vec![0u8; w * h];
    blur.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        out.copy_from_slice(srow(y));
        if y < 2 || y + 2 >= h || w < 5 {
            return;
        }
        let (r0, r1, r2, r3, r4) = (srow(y - 2), srow(y - 1), srow(y), srow(y + 1), srow(y + 2));
        for x in 2..w - 2 {
            let k = |r: &[u8], a: u32, b: u32, c: u32| {
                (r[x - 2] as u32 + r[x + 2] as u32) * a + (r[x - 1] as u32 + r[x + 1] as u32) * b + r[x] as u32 * c
            };
            let sum = k(r0, 2, 4, 5) + k(r1, 4, 9, 12) + k(r2, 5, 12, 15) + k(r3, 4, 9, 12) + k(r4, 2, 4, 5);
            out[x] = (sum / 159) as u8;
        }
    });

    // 2. Sobel gradient magnitude (|gx| + |gy|) and direction; zero on the border.
    let mut grad = vec![0u16; w * h];
    let mut dirs = vec![0u8; w * h];
    grad.par_chunks_mut(w).zip(dirs.par_chunks_mut(w)).enumerate().for_each(|(y, (g, d))| {
        if y == 0 || y + 1 >= h || w < 3 {
            return;
        }
        let (t, m, b) = (&blur[(y - 1) * w..y * w], &blur[y * w..(y + 1) * w], &blur[(y + 1) * w..(y + 2) * w]);
        for x in 1..w - 1 {
            let p = |r: &[u8], i: usize| r[i] as i32;
            let gx = p(t, x + 1) - p(t, x - 1) + 2 * (p(m, x + 1) - p(m, x - 1)) + p(b, x + 1) - p(b, x - 1);
            let gy = p(b, x - 1) - p(t, x - 1) + 2 * (p(b, x) - p(t, x)) + p(b, x + 1) - p(t, x + 1);
            g[x] = (gx.abs() + gy.abs()) as u16;
            d[x] = direction(gx, gy);
        }
    });

    // 3. Non-maximum suppression along the gradient direction.
    let mut nms = vec![0u8; w * h];
    nms.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        if y == 0 || y + 1 >= h || w < 3 {
            return;
        }
        let (t, m, b) = (&grad[(y - 1) * w..y * w], &grad[y * w..(y + 1) * w], &grad[(y + 1) * w..(y + 2) * w]);
        let d = &dirs[y * w..(y + 1) * w];
        for x in 1..w - 1 {
            let (a, c) = match d[x] {
                DIR_45UP => (t[x + 1], b[x - 1]),
                DIR_45DOWN => (t[x - 1], b[x + 1]),
                DIR_HORIZONTAL => (m[x - 1], m[x + 1]),
                _ => (t[x], b[x]),
            };
            if m[x] > a && m[x] > c {
                out[x] = m[x].min(255) as u8;
            }
        }
    });

    // 4. Double threshold: strong edges, plus weak ones that touch a strong one.
    let nms = &nms;
    dst.data.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let m = &nms[y * w..(y + 1) * w];
        let interior_row = y > 0 && y + 1 < h;
        for x in 0..w {
            let v = m[x];
            out[x] = if v > high {
                v
            } else if interior_row && x > 0 && x + 1 < w && v > low {
                let (t, b) = (&nms[(y - 1) * w..y * w], &nms[(y + 1) * w..(y + 2) * w]);
                let strong = t[x - 1] > high
                    || t[x] > high
                    || t[x + 1] > high
                    || m[x - 1] > high
                    || m[x + 1] > high
                    || b[x - 1] > high
                    || b[x] > high
                    || b[x + 1] > high;
                if strong {
                    v
                } else {
                    0
                }
            } else {
                0
            };
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn directions() {
        assert_eq!(direction(10, 0), DIR_HORIZONTAL);
        assert_eq!(direction(-10, 1), DIR_HORIZONTAL);
        assert_eq!(direction(0, 5), DIR_VERTICAL);
        assert_eq!(direction(1, 50), DIR_VERTICAL);
        assert_eq!(direction(10, 10), DIR_45DOWN);
        assert_eq!(direction(-10, -10), DIR_45DOWN);
        assert_eq!(direction(10, -10), DIR_45UP);
    }

    #[test]
    fn finds_a_step_edge() {
        // Left half dark, right half bright: one thin vertical line of strong responses.
        let mut f = solid(PixelFormat::Gray8, 32, 16, &[20]);
        for y in 0..16 {
            for x in 16..32 {
                f.planes[0].data[y * 32 + x] = 220;
            }
            // A perfectly symmetric step gives two equal gradient maxima, which the strict
            // non-maximum suppression removes; make the transition slightly asymmetric.
            f.planes[0].data[y * 32 + 15] = 70;
        }
        let o = &run_ok("edgedetect", "", vec![f.clone()])[0];
        assert_eq!(o.format, PixelFormat::Gray8);
        let row = &o.planes[0].data[8 * 32..9 * 32];
        let hits: Vec<usize> = (0..32).filter(|x| row[*x] > 0).collect();
        assert!(!hits.is_empty() && hits.len() <= 2, "{hits:?}");
        assert!(hits.iter().all(|x| (14..=17).contains(x)), "{hits:?}");
        assert_eq!(row[hits[0]], 255);
        // A flat picture has no edges.
        let flat = solid(PixelFormat::Gray8, 32, 16, &[99]);
        assert!(run_ok("edgedetect", "", vec![flat.clone()])[0].planes[0].data.iter().all(|v| *v == 0));
        // colormix on a flat picture: (0 + src) / 2.
        assert!(run_ok("edgedetect", "mode=colormix", vec![flat])[0].planes[0].data.iter().all(|v| *v == 49));
        // Very high thresholds suppress everything.
        assert!(run_ok("edgedetect", "low=1:high=1", vec![f])[0].planes[0].data.iter().all(|v| *v == 0));
    }

    #[test]
    fn modes_formats_timestamps() {
        // wires converts to gray; canny works on the YUV planes directly.
        let o = run_ok("edgedetect", "", clip(PixelFormat::Yuv420p, 32, 32, 1));
        assert_eq!(o[0].format, PixelFormat::Gray8);
        let input = clip(PixelFormat::Yuv420p, 32, 32, 1);
        let o = run_ok("edgedetect", "mode=canny:planes=y", input.clone());
        assert_eq!(o[0].format, PixelFormat::Yuv420p);
        assert_eq!(o[0].planes[1], input[0].planes[1]);
        assert_ne!(o[0].planes[0], input[0].planes[0]);
        assert_timestamps("edgedetect", "mode=canny", PixelFormat::Yuv420p);
        assert!(run("edgedetect", "low=0.5:high=0.2", input.clone()).is_err());
        assert!(run("edgedetect", "mode=nosuch", input).is_err());
        for (w, h) in [(1, 1), (2, 2), (4, 4), (5, 3)] {
            let _ = run_ok("edgedetect", "mode=canny", clip(PixelFormat::Yuv420p, w, h, 1));
        }
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Gray8, 160, 120, 2);
        assert_matches_ffmpeg("edgedetect", "", "edgedetect", &frames, 60.0);
        assert_matches_ffmpeg("edgedetect", "low=0.05:high=0.3", "edgedetect=low=0.05:high=0.3", &frames, 60.0);
        assert_matches_ffmpeg("edgedetect", "mode=colormix", "edgedetect=mode=colormix", &frames, 60.0);
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        assert_matches_ffmpeg("edgedetect", "mode=canny", "edgedetect=mode=canny", &frames, 60.0);
        assert_matches_ffmpeg("edgedetect", "mode=canny:planes=u+v", "edgedetect=mode=canny:planes=u+v", &frames, 60.0);
    }
}
