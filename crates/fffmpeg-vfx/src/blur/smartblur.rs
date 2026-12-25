//! `smartblur`: Gaussian blur (or sharpen, with a negative strength) that can be limited
//! to flat areas (positive threshold) or to edges (negative threshold).
//!
//! The kernel is `strength * gaussian(radius) + (1 - strength) * identity`, applied
//! horizontally and vertically with replicated edges in fixed point (12-bit
//! coefficients, 7 fractional bits between the passes), band-parallel with cache-sized
//! scratch buffers.
use super::{clamp_idx, map_planes, Pool};
use crate::common::{self, VideoFilter};
use fffmpeg_core::{Filter, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "smartblur",
        "Blur the input video without impacting the outlines.",
        &[
            "luma_radius",
            "luma_strength",
            "luma_threshold",
            "chroma_radius",
            "chroma_strength",
            "chroma_threshold",
            "alpha_radius",
            "alpha_strength",
            "alpha_threshold",
        ],
        make,
    );
}

#[derive(Clone)]
struct Param {
    /// Coefficients scaled by `1 << COEF_BITS`; they sum to exactly `1 << COEF_BITS`.
    kernel: Vec<i32>,
    threshold: i32,
    identity: bool,
}

struct SmartBlur {
    pool: Pool,
    /// luma, chroma, alpha
    params: [Param; 3],
}

const COEF_BITS: u32 = 12;
/// Fractional bits kept after the horizontal pass.
const MID_BITS: u32 = 7;

/// [`kernel`] in fixed point; the rounding error is folded into the centre tap.
fn kernel_fixed(radius: f64, strength: f64) -> Vec<i32> {
    let one = 1i32 << COEF_BITS;
    let mut k: Vec<i32> = kernel(radius, strength).iter().map(|v| (*v as f64 * one as f64).round() as i32).collect();
    let sum: i32 = k.iter().sum();
    let mid = k.len() / 2;
    k[mid] += one - sum;
    k
}

/// Normalised Gaussian with standard deviation `radius`, cut at 1.5 radii.
fn kernel(radius: f64, strength: f64) -> Vec<f32> {
    let len = ((radius * 3.0 + 0.5) as usize) | 1;
    let mid = (len - 1) as f64 / 2.0;
    let mut k: Vec<f64> = (0..len).map(|i| (-(i as f64 - mid).powi(2) / (2.0 * radius * radius)).exp()).collect();
    let sum: f64 = k.iter().sum();
    for v in k.iter_mut() {
        *v = *v / sum * strength;
    }
    k[len / 2] += 1.0 - strength;
    k.into_iter().map(|v| v as f32).collect()
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known(
        "smartblur",
        o,
        &[
            "luma_radius",
            "lr",
            "luma_strength",
            "ls",
            "luma_threshold",
            "lt",
            "chroma_radius",
            "cr",
            "chroma_strength",
            "cs",
            "chroma_threshold",
            "ct",
            "alpha_radius",
            "ar",
            "alpha_strength",
            "as",
            "alpha_threshold",
            "at",
        ],
    )?;
    let lr = common::opt_f64_range(o, &["luma_radius", "lr"], 1.0, 0.1, 5.0)?;
    let ls = common::opt_f64_range(o, &["luma_strength", "ls"], 1.0, -1.0, 1.0)?;
    let lt = common::opt_i64_range(o, &["luma_threshold", "lt"], 0, -30, 30)?;
    // Chroma and alpha settings default to the luma ones (signalled by out-of-range values).
    let mut cr = common::opt_f64_range(o, &["chroma_radius", "cr"], -0.9, -0.9, 5.0)?;
    let mut cs = common::opt_f64_range(o, &["chroma_strength", "cs"], -2.0, -2.0, 1.0)?;
    let mut ct = common::opt_i64_range(o, &["chroma_threshold", "ct"], -31, -31, 30)?;
    let mut ar = common::opt_f64_range(o, &["alpha_radius", "ar"], -0.9, -0.9, 5.0)?;
    let mut az = common::opt_f64_range(o, &["alpha_strength", "as"], -2.0, -2.0, 1.0)?;
    let mut at = common::opt_i64_range(o, &["alpha_threshold", "at"], -31, -31, 30)?;
    if cr < 0.1 {
        cr = lr;
    }
    if cs < -1.0 {
        cs = ls;
    }
    if ct < -30 {
        ct = lt;
    }
    if ar < 0.1 {
        ar = lr;
    }
    if az < -1.0 {
        az = ls;
    }
    if at < -30 {
        at = lt;
    }
    let p = |r: f64, s: f64, t: i64| Param { kernel: kernel_fixed(r, s), threshold: t as i32, identity: s == 0.0 };
    Ok(common::wrap(SmartBlur { pool: Pool::default(), params: [p(lr, ls, lt), p(cr, cs, ct), p(ar, az, at)] }))
}

fn kind(p: usize) -> usize {
    match p {
        0 => 0,
        3 => 2,
        _ => 1,
    }
}

impl VideoFilter for SmartBlur {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::yuv8_gray())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let mut mask = 0;
        for p in 0..super::nplanes(frame.format) {
            if !self.params[kind(p)].identity {
                mask |= 1 << p;
            }
        }
        let params = &self.params;
        map_planes(&mut frame, mask, &mut self.pool, |p, w, h, src, dst| smart_plane(src, dst, w, h, &params[kind(p)]));
        out.push(frame);
        Ok(())
    }
}

/// Mix the filtered value with the original according to the threshold.
#[inline(always)]
fn select(orig: i32, filt: i32, thr: i32) -> i32 {
    let diff = orig - filt;
    if thr > 0 {
        // Blur flat areas, keep strong edges.
        if diff.abs() > 2 * thr {
            orig
        } else if diff > thr {
            orig - thr
        } else if -diff > thr {
            orig + thr
        } else {
            filt
        }
    } else if thr < 0 {
        // Blur edges, keep flat areas.
        let t = -thr;
        if diff.abs() <= t {
            orig
        } else if diff.abs() > 2 * t {
            filt
        } else if diff > 0 {
            filt + t
        } else {
            filt - t
        }
    } else {
        filt
    }
}

fn smart_plane(src: &Plane, dst: &mut Plane, w: usize, h: usize, p: &Param) {
    let (ss, sdata) = (src.stride, &src.data);
    let k = &p.kernel;
    let r = k.len() / 2;
    let thr = p.threshold;
    let hround = 1i32 << (COEF_BITS - MID_BITS - 1);
    let (vshift, vround) = (COEF_BITS + MID_BITS, 1i32 << (COEF_BITS + MID_BITS - 1));
    let band = common::band_rows(h).min(32);
    dst.data.par_chunks_mut(band * w).enumerate().for_each_init(
        || (vec![0u8; w + 2 * r], Vec::<i32>::new(), vec![0i32; w]),
        |(pad, hs, acc), (bi, out)| {
            let y0 = bi * band;
            let rows = out.len() / w;
            let lo = y0.saturating_sub(r);
            let hi = (y0 + rows - 1 + r).min(h - 1);
            hs.clear();
            hs.resize((hi - lo + 1) * w, 0);
            // Horizontal pass of every source row this band needs.
            for (i, hrow) in hs.chunks_mut(w).enumerate() {
                let srow = &sdata[(lo + i) * ss..(lo + i) * ss + w];
                pad[..r].fill(srow[0]);
                pad[r..r + w].copy_from_slice(srow);
                pad[r + w..].fill(srow[w - 1]);
                for (j, c) in k.iter().enumerate() {
                    for (a, s) in hrow.iter_mut().zip(&pad[j..j + w]) {
                        *a += *c * *s as i32;
                    }
                }
                for a in hrow.iter_mut() {
                    *a = (*a + hround) >> (COEF_BITS - MID_BITS);
                }
            }
            let hs = &*hs;
            let hrow = |i: isize| {
                let y = clamp_idx(i, h) - lo;
                &hs[y * w..y * w + w]
            };
            // Vertical pass, rounding and thresholding.
            for (i, drow) in out.chunks_mut(w).enumerate() {
                let y = (y0 + i) as isize;
                acc.fill(0);
                for (j, c) in k.iter().enumerate() {
                    for (a, v) in acc.iter_mut().zip(hrow(y + j as isize - r as isize)) {
                        *a += *c * *v;
                    }
                }
                if thr == 0 {
                    for (d, a) in drow.iter_mut().zip(acc.iter()) {
                        *d = ((*a + vround) >> vshift).clamp(0, 255) as u8;
                    }
                } else {
                    let srow = &sdata[(y0 + i) * ss..(y0 + i) * ss + w];
                    for ((d, a), s) in drow.iter_mut().zip(acc.iter()).zip(srow) {
                        let filt = ((*a + vround) >> vshift).clamp(0, 255);
                        *d = select(*s as i32, filt, thr).clamp(0, 255) as u8;
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn kernels() {
        let k = kernel(1.0, 1.0);
        assert_eq!(k.len(), 3);
        assert!((k.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((k[1] - 0.4519).abs() < 1e-3 && (k[0] - k[2]).abs() < 1e-7);
        assert_eq!(kernel(5.0, 1.0).len(), 15);
        // Strength 0 is the identity, negative strength sharpens (centre > 1).
        assert_eq!(kernel(2.0, 0.0)[kernel(2.0, 0.0).len() / 2], 1.0);
        assert!(kernel(1.0, -1.0)[1] > 1.0);
        for (r, st) in [(1.0, 1.0), (5.0, 0.3), (2.5, -1.0), (0.1, 1.0)] {
            assert_eq!(kernel_fixed(r, st).iter().sum::<i32>(), 1 << COEF_BITS);
        }
    }

    #[test]
    fn threshold_selection() {
        // Positive threshold: small differences are blurred, big ones kept.
        assert_eq!(select(100, 98, 5), 98);
        assert_eq!(select(100, 93, 5), 95);
        assert_eq!(select(100, 107, 5), 105);
        assert_eq!(select(100, 80, 5), 100);
        // Negative threshold: the opposite.
        assert_eq!(select(100, 98, -5), 100);
        assert_eq!(select(100, 93, -5), 98);
        assert_eq!(select(100, 107, -5), 102);
        assert_eq!(select(100, 80, -5), 80);
        assert_eq!(select(100, 80, 0), 80);
    }

    #[test]
    fn blur_and_identity() {
        assert_identity("smartblur", "ls=0", PixelFormat::Yuv420p);
        assert_timestamps("smartblur", "", PixelFormat::Yuv420p);
        let f = solid(PixelFormat::Yuv420p, 32, 32, &[77, 100, 200]);
        assert!(same_pixels(&run_ok("smartblur", "lr=5", vec![f.clone()])[0], &f));
        // An impulse spreads: centre = 255 * 0.452^2 = 52.
        let mut g = solid(PixelFormat::Gray8, 9, 9, &[0]);
        g.planes[0].data[40] = 255;
        let o = &run_ok("smartblur", "", vec![g.clone()])[0];
        assert_eq!(o.planes[0].data[40], 52);
        assert_eq!(o.planes[0].data[39], o.planes[0].data[41]);
        assert!(o.planes[0].data[39] > 20);
        // With a threshold the isolated impulse counts as an edge and is kept.
        let o = &run_ok("smartblur", "lt=20", vec![g])[0];
        assert_eq!(o.planes[0].data[40], 255);
        assert!(run("smartblur", "lr=6", vec![f.clone()]).is_err());
        let _ = run_ok("smartblur", "lr=5", clip(PixelFormat::Yuv420p, 2, 2, 1));
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        for args in ["", "lr=2.5:ls=0.7", "lr=1.5:ls=-0.8", "lr=3:ls=1:lt=6", "lr=2:ls=1:lt=-8:cr=1:cs=0.5:ct=3"] {
            let vf = if args.is_empty() { "smartblur".to_string() } else { format!("smartblur={args}") };
            // ffmpeg blurs with libswscale, whose x86 assembly rounds differently from its C
            // code (which we follow and which other architectures run): there single samples
            // are off by one, and the measured PSNR drops from ~75 dB to just below 60 dB.
            let min = if cfg!(any(target_arch = "x86", target_arch = "x86_64")) { 50.0 } else { 60.0 };
            assert_matches_ffmpeg("smartblur", args, &vf, &frames, min);
        }
    }
}
