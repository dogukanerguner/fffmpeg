//! `gblur`: Gaussian blur.
//!
//! Implementation: the recursive (IIR) Gaussian approximation of Alvarez & Mazorra
//! ("Signal and image restoration using shock filters and anisotropic diffusion", 1994;
//! see also Getreuer, "A Survey of Gaussian Convolution Algorithms", IPOL 2013): `steps`
//! causal + anti-causal first-order passes per direction on a float plane. Cost is
//! independent of sigma. Rows run in parallel for the horizontal pass, column strips
//! (vectorised across the columns) for the vertical one.
use super::{col_strips, map_planes, strip_width, Pool};
use crate::common::{self, VideoFilter};
use fffmpeg_core::{Filter, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(reg, "gblur", "Apply a Gaussian blur.", &["sigma", "steps", "planes", "sigmaV"], make);
}

struct GBlur {
    pool: Pool,
    /// Float work planes, kept between frames.
    bufs: [Vec<f32>; 4],
    sigma: f64,
    sigma_v: f64,
    steps: usize,
    planes: u32,
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("gblur", o, &["sigma", "steps", "planes", "sigmaV"])?;
    let sigma = common::opt_f64_range(o, &["sigma"], 0.5, 0.0, 1024.0)?;
    let sigma_v = common::opt_f64_range(o, &["sigmaV"], -1.0, -1.0, 1024.0)?;
    let steps = common::opt_i64_range(o, &["steps"], 1, 1, 6)? as usize;
    let planes = common::opt_i64_range(o, &["planes"], 15, 0, 15)? as u32;
    Ok(common::wrap(GBlur {
        pool: Pool::default(),
        bufs: Default::default(),
        sigma,
        sigma_v: if sigma_v < 0.0 { sigma } else { sigma_v },
        steps,
        planes,
    }))
}

/// Recursion coefficients for one direction.
#[derive(Clone, Copy)]
struct Coef {
    nu: f32,
    bscale: f32,
    postscale: f32,
}

fn coef(sigma: f64, steps: usize) -> Option<Coef> {
    if sigma <= 0.0 {
        return None;
    }
    let lambda = sigma * sigma / (2.0 * steps as f64);
    let dnu = (1.0 + 2.0 * lambda - (1.0 + 4.0 * lambda).sqrt()) / (2.0 * lambda);
    Some(Coef {
        nu: dnu as f32,
        bscale: (1.0 / (1.0 - dnu)) as f32,
        postscale: (dnu / lambda).powi(steps as i32) as f32,
    })
}

impl VideoFilter for GBlur {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar8())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let ch = coef(self.sigma, self.steps);
        let cv = coef(self.sigma_v, self.steps);
        if ch.is_some() || cv.is_some() {
            let steps = self.steps;
            let bufs = &mut self.bufs;
            map_planes(&mut frame, self.planes, &mut self.pool, |p, w, h, src, dst| {
                gblur_plane(src, dst, &mut bufs[p & 3], w, h, ch, cv, steps)
            });
        }
        out.push(frame);
        Ok(())
    }
}

fn iir_line(row: &mut [f32], c: Coef, steps: usize) {
    let n = row.len();
    for _ in 0..steps {
        row[0] *= c.bscale;
        let mut prev = row[0];
        for v in row[1..].iter_mut() {
            prev = *v + c.nu * prev;
            *v = prev;
        }
        row[n - 1] *= c.bscale;
        let mut next = row[n - 1];
        for v in row[..n - 1].iter_mut().rev() {
            next = *v + c.nu * next;
            *v = next;
        }
    }
}

/// [`iir_line`] on four rows at once: the recursion is a serial dependency chain, so
/// interleaving independent rows lets the CPU overlap them.
fn iir_rows4(chunk: &mut [f32], w: usize, c: Coef, steps: usize) {
    let (r0, rest) = chunk.split_at_mut(w);
    let (r1, rest) = rest.split_at_mut(w);
    let (r2, r3) = rest.split_at_mut(w);
    let r3 = &mut r3[..w];
    let (nu, b) = (c.nu, c.bscale);
    for _ in 0..steps {
        r0[0] *= b;
        r1[0] *= b;
        r2[0] *= b;
        r3[0] *= b;
        let (mut p0, mut p1, mut p2, mut p3) = (r0[0], r1[0], r2[0], r3[0]);
        for x in 1..w {
            p0 = r0[x] + nu * p0;
            p1 = r1[x] + nu * p1;
            p2 = r2[x] + nu * p2;
            p3 = r3[x] + nu * p3;
            r0[x] = p0;
            r1[x] = p1;
            r2[x] = p2;
            r3[x] = p3;
        }
        r0[w - 1] *= b;
        r1[w - 1] *= b;
        r2[w - 1] *= b;
        r3[w - 1] *= b;
        let (mut p0, mut p1, mut p2, mut p3) = (r0[w - 1], r1[w - 1], r2[w - 1], r3[w - 1]);
        for x in (0..w - 1).rev() {
            p0 = r0[x] + nu * p0;
            p1 = r1[x] + nu * p1;
            p2 = r2[x] + nu * p2;
            p3 = r3[x] + nu * p3;
            r0[x] = p0;
            r1[x] = p1;
            r2[x] = p2;
            r3[x] = p3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gblur_plane(
    src: &Plane,
    dst: &mut Plane,
    buf: &mut Vec<f32>,
    w: usize,
    h: usize,
    ch: Option<Coef>,
    cv: Option<Coef>,
    steps: usize,
) {
    let (ss, sdata) = (src.stride, &src.data);
    buf.resize(w * h, 0.0);
    buf.par_chunks_mut(4 * w).enumerate().for_each(|(i, chunk)| {
        for (j, row) in chunk.chunks_mut(w).enumerate() {
            let y = i * 4 + j;
            for (d, s) in row.iter_mut().zip(&sdata[y * ss..y * ss + w]) {
                *d = *s as f32;
            }
        }
        if let Some(c) = ch {
            if chunk.len() == 4 * w {
                iir_rows4(chunk, w, c, steps);
            } else {
                for row in chunk.chunks_mut(w) {
                    iir_line(row, c, steps);
                }
            }
        }
    });
    let post = ch.map_or(1.0, |c| c.postscale) * cv.map_or(1.0, |c| c.postscale);
    let sw = strip_width(w);
    let fstrips = col_strips(buf, w, w, h, sw);
    let dstrips = col_strips(&mut dst.data, w, w, h, sw);
    fstrips.into_par_iter().zip(dstrips).for_each(|((_, mut rows), (_, mut drows))| {
        if let Some(c) = cv {
            for _ in 0..steps {
                for v in rows[0].iter_mut() {
                    *v *= c.bscale;
                }
                for y in 1..h {
                    let (a, b) = rows.split_at_mut(y);
                    for (v, p) in b[0].iter_mut().zip(a[y - 1].iter()) {
                        *v += c.nu * *p;
                    }
                }
                for v in rows[h - 1].iter_mut() {
                    *v *= c.bscale;
                }
                for y in (1..h).rev() {
                    let (a, b) = rows.split_at_mut(y);
                    for (v, n) in a[y - 1].iter_mut().zip(b[0].iter()) {
                        *v += c.nu * *n;
                    }
                }
            }
        }
        for (frow, drow) in rows.iter().zip(drows.iter_mut()) {
            for (d, v) in drow.iter_mut().zip(frow.iter()) {
                // Clamp, then round to nearest (ties to even, like lrintf).
                *d = (*v * post).clamp(0.0, 255.0).round_ties_even() as u8;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn identity_and_flat() {
        assert_identity("gblur", "sigma=0", PixelFormat::Yuv420p);
        assert_identity("gblur", "sigma=3:planes=0", PixelFormat::Yuv444p);
        assert_timestamps("gblur", "sigma=2", PixelFormat::Yuv420p);
        // A flat picture is a fixed point of the (normalised) filter.
        let f = solid(PixelFormat::Yuv420p, 48, 32, &[90, 60, 200]);
        let o = &run_ok("gblur", "sigma=4:steps=3", vec![f.clone()])[0];
        assert!(max_diff(o, &f) <= 1);
        assert!(run("gblur", "sigma=-1", vec![f.clone()]).is_err());
        assert!(run("gblur", "steps=7", vec![f]).is_err());
        let _ = run_ok("gblur", "sigma=10", clip(PixelFormat::Yuv420p, 2, 2, 1));
        let _ = run_ok("gblur", "sigma=10", clip(PixelFormat::Gray8, 1, 1, 1));
    }

    #[test]
    fn impulse_response_is_gaussian_like() {
        let mut f = solid(PixelFormat::Gray8, 33, 33, &[0]);
        f.planes[0].data[16 * 33 + 16] = 255;
        let o = &run_ok("gblur", "sigma=2:steps=4", vec![f])[0];
        let d = &o.planes[0].data;
        let at = |x: usize, y: usize| d[y * 33 + x] as i32;
        // Symmetric, monotonically decreasing, energy preserving (within rounding).
        assert_eq!(at(14, 16), at(18, 16));
        assert_eq!(at(16, 13), at(16, 19));
        assert!((at(15, 16) - at(16, 15)).abs() <= 1);
        assert!(at(16, 16) > at(17, 16) && at(17, 16) > at(19, 16));
        let sum: i32 = d.iter().map(|v| *v as i32).sum();
        assert!((sum - 255).abs() < 40, "sum {sum}");
        // Peak of a true 2-D Gaussian with sigma 2 is 255 / (2*pi*4) = 10.1; the recursive
        // approximation is a little more peaked.
        assert!((8..=15).contains(&at(16, 16)), "peak {}", at(16, 16));
    }

    #[test]
    fn sigma_v_only_blurs_vertically() {
        let mut f = solid(PixelFormat::Gray8, 16, 16, &[0]);
        for y in 0..16 {
            f.planes[0].data[y * 16 + 8] = 200;
        }
        // A vertical line is invariant under a purely vertical blur.
        let o = &run_ok("gblur", "sigma=0:sigmaV=3", vec![f.clone()])[0];
        assert!(max_diff(o, &f) <= 1);
        let o = &run_ok("gblur", "sigma=3:sigmaV=0", vec![f.clone()])[0];
        assert!(o.planes[0].data[8] < 100 && o.planes[0].data[7] > 10);
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        for args in
            ["sigma=0.5", "sigma=5", "sigma=2:steps=3", "sigma=8:steps=2:sigmaV=1.5:planes=1", "sigma=0:sigmaV=4"]
        {
            assert_matches_ffmpeg("gblur", args, &format!("gblur={args}"), &frames, 55.0);
        }
    }
}
