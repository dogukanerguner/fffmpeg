//! Objective quality metrics (PSNR, SSIM) between two frames.
//!
//! Both follow the definitions of ffmpeg's `psnr` and `ssim` filters so that the numbers
//! are directly comparable: PSNR "average" weights every plane by its sample count,
//! SSIM uses 8×8 windows on a 4 pixel grid built from integer sums of 4×4 blocks and
//! "All" weights the planes by their sample count.
//!
//! Supported formats: every 8-bit format with one byte per sample per plane
//! (planar YUV(A), gray, GBR(A)P). No conversion or copy is made.
use fffmpeg_core::{Error, PixelFormat, PixelKind, Plane, Result, VideoFrame};
use rayon::prelude::*;

/// PSNR of one frame pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Psnr {
    /// Number of valid entries in `mse` / `psnr` (planes, in plane order).
    pub planes: usize,
    /// Mean squared error per plane.
    pub mse: [f64; 4],
    /// PSNR per plane in dB (`INFINITY` when identical).
    pub psnr: [f64; 4],
    /// MSE over all samples of all planes (ffmpeg's `mse_avg`).
    pub mse_avg: f64,
    /// PSNR of `mse_avg` in dB (ffmpeg's `psnr_avg` / "average").
    pub psnr_avg: f64,
}

/// SSIM of one frame pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ssim {
    /// Number of valid entries in `ssim` (planes, in plane order).
    pub planes: usize,
    /// SSIM per plane (1.0 = identical).
    pub ssim: [f64; 4],
    /// Sample-count weighted mean over the planes (ffmpeg's "All").
    pub all: f64,
}

impl Ssim {
    /// `all` in dB: `-10·log10(1 - ssim)` (`INFINITY` when identical).
    pub fn all_db(&self) -> f64 {
        ssim_db(self.all, 1.0)
    }
}

/// ffmpeg's SSIM → dB mapping: `10·log10(weight / (weight - ssim))`.
pub fn ssim_db(ssim: f64, weight: f64) -> f64 {
    10.0 * (weight / (weight - ssim)).log10()
}

/// PSNR in dB of a mean squared error for 8-bit samples.
pub fn mse_to_psnr(mse: f64) -> f64 {
    10.0 * (255.0 * 255.0 / mse).log10()
}

/// Is `fmt` usable by [`psnr`] / [`ssim`]?
pub fn supported(fmt: PixelFormat) -> bool {
    let d = fmt.desc();
    d.depth == 8 && (matches!(d.kind, PixelKind::PlanarYuv | PixelKind::PlanarRgb) || fmt == PixelFormat::Gray8)
}

/// Validate a pair and return `(width, height)` of every plane.
fn geometry(a: &VideoFrame, b: &VideoFrame) -> Result<Vec<(usize, usize)>> {
    if a.format != b.format {
        return Err(Error::arg(format!("metrics: pixel formats differ ({} vs {})", a.format, b.format)));
    }
    if a.width != b.width || a.height != b.height {
        return Err(Error::arg(format!(
            "metrics: picture sizes differ ({}x{} vs {}x{})",
            a.width, a.height, b.width, b.height
        )));
    }
    if !supported(a.format) {
        return Err(Error::unsupported(format!("metrics: pixel format {} is not supported", a.format)));
    }
    if a.width == 0 || a.height == 0 {
        return Err(Error::invalid("metrics: empty picture"));
    }
    let n = a.format.desc().planes as usize;
    let mut dims = Vec::with_capacity(n);
    for p in 0..n {
        let (w, h) = (a.format.plane_width(p, a.width), a.format.plane_height(p, a.height));
        for f in [a, b] {
            let pl = f.planes.get(p).ok_or_else(|| Error::invalid("metrics: missing plane"))?;
            if pl.stride < w || pl.data.len() < pl.stride * (h - 1) + w {
                return Err(Error::invalid("metrics: plane is smaller than its declared size"));
            }
        }
        dims.push((w, h));
    }
    Ok(dims)
}

#[inline]
fn row(p: &Plane, y: usize, w: usize) -> &[u8] {
    &p.data[y * p.stride..y * p.stride + w]
}

/// Sum of squared differences of one plane.
fn sse_plane(a: &Plane, b: &Plane, w: usize, h: usize) -> u64 {
    let one = |y: usize| -> u64 {
        let (ra, rb) = (row(a, y, w), row(b, y, w));
        let mut total = 0u64;
        // u32 accumulators per 16k chunk cannot overflow (16384 * 65025 < 2^32).
        for (ca, cb) in ra.chunks(16384).zip(rb.chunks(16384)) {
            let s: u32 = ca
                .iter()
                .zip(cb)
                .map(|(x, y)| {
                    let d = x.abs_diff(*y) as u32;
                    d * d
                })
                .sum();
            total += s as u64;
        }
        total
    };
    if w * h >= crate::common::PAR_THRESHOLD {
        (0..h).into_par_iter().map(one).sum()
    } else {
        (0..h).map(one).sum()
    }
}

/// Sum of squared differences per plane and the plane sample counts.
pub(crate) fn sse_planes(a: &VideoFrame, b: &VideoFrame) -> Result<Vec<(u64, u64)>> {
    let dims = geometry(a, b)?;
    Ok(dims
        .iter()
        .enumerate()
        .map(|(p, &(w, h))| (sse_plane(&a.planes[p], &b.planes[p], w, h), (w * h) as u64))
        .collect())
}

/// PSNR between two frames of the same format and size.
pub fn psnr(a: &VideoFrame, b: &VideoFrame) -> Result<Psnr> {
    let sse = sse_planes(a, b)?;
    let mut out = Psnr { planes: sse.len(), mse: [0.0; 4], psnr: [0.0; 4], mse_avg: 0.0, psnr_avg: 0.0 };
    let (mut total, mut count) = (0u64, 0u64);
    for (p, &(s, n)) in sse.iter().enumerate() {
        out.mse[p] = s as f64 / n as f64;
        out.psnr[p] = mse_to_psnr(out.mse[p]);
        total += s;
        count += n;
    }
    out.mse_avg = total as f64 / count as f64;
    out.psnr_avg = mse_to_psnr(out.mse_avg);
    Ok(out)
}

const SSIM_C1: i32 = 416; // (int)(.01*.01*255*255*64 + .5)
const SSIM_C2: i32 = 235963; // (int)(.03*.03*255*255*64*63 + .5)

#[inline]
fn ssim_end1(s1: i32, s2: i32, ss: i32, s12: i32) -> f32 {
    let vars = ss * 64 - s1 * s1 - s2 * s2;
    let covar = s12 * 64 - s1 * s2;
    (2 * s1 * s2 + SSIM_C1) as f32 * (2 * covar + SSIM_C2) as f32
        / ((s1 * s1 + s2 * s2 + SSIM_C1) as f32 * (vars + SSIM_C2) as f32)
}

/// SSIM of one plane; `None` when the plane is smaller than 8×8.
fn ssim_plane(a: &Plane, b: &Plane, w: usize, h: usize) -> Option<f64> {
    let (zw, zh) = (w >> 2, h >> 2);
    if zw < 2 || zh < 2 {
        return None;
    }
    // Integer sums of every 4x4 block: [Σa, Σb, Σ(a²+b²), Σab].
    let mut sums = vec![[0i32; 4]; zw * zh];
    let block_row = |by: usize, out: &mut [[i32; 4]]| {
        for dy in 0..4 {
            let ra = row(a, by * 4 + dy, zw * 4);
            let rb = row(b, by * 4 + dy, zw * 4);
            for ((s, ca), cb) in out.iter_mut().zip(ra.chunks_exact(4)).zip(rb.chunks_exact(4)) {
                let (mut s1, mut s2, mut ss, mut s12) = (0i32, 0i32, 0i32, 0i32);
                for k in 0..4 {
                    let (x, y) = (ca[k] as i32, cb[k] as i32);
                    s1 += x;
                    s2 += y;
                    ss += x * x + y * y;
                    s12 += x * y;
                }
                s[0] += s1;
                s[1] += s2;
                s[2] += ss;
                s[3] += s12;
            }
        }
    };
    let par = w * h >= crate::common::PAR_THRESHOLD;
    if par {
        sums.par_chunks_mut(zw).enumerate().for_each(|(by, out)| block_row(by, out));
    } else {
        sums.chunks_mut(zw).enumerate().for_each(|(by, out)| block_row(by, out));
    }
    let window_row = |y: usize| -> f64 {
        let r0 = &sums[(y - 1) * zw..y * zw];
        let r1 = &sums[y * zw..(y + 1) * zw];
        let mut acc = 0.0f64;
        for x in 0..zw - 1 {
            let s = |k: usize| r0[x][k] + r0[x + 1][k] + r1[x][k] + r1[x + 1][k];
            acc += ssim_end1(s(0), s(1), s(2), s(3)) as f64;
        }
        acc
    };
    let total: f64 = if par { (1..zh).into_par_iter().map(window_row).sum() } else { (1..zh).map(window_row).sum() };
    Some(total / ((zh - 1) * (zw - 1)) as f64)
}

/// SSIM between two frames of the same format and size (every plane must be ≥ 8×8).
pub fn ssim(a: &VideoFrame, b: &VideoFrame) -> Result<Ssim> {
    let dims = geometry(a, b)?;
    let mut out = Ssim { planes: dims.len(), ssim: [0.0; 4], all: 0.0 };
    let count: usize = dims.iter().map(|d| d.0 * d.1).sum();
    for (p, &(w, h)) in dims.iter().enumerate() {
        let v = ssim_plane(&a.planes[p], &b.planes[p], w, h)
            .ok_or_else(|| Error::arg("ssim: every plane must be at least 8x8 samples"))?;
        out.ssim[p] = v;
        out.all += v * (w * h) as f64;
    }
    out.all /= count as f64;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{pattern, solid};

    #[test]
    fn identical_frames() {
        for fmt in
            [PixelFormat::Yuv420p, PixelFormat::Yuv444p, PixelFormat::Gray8, PixelFormat::Gbrp, PixelFormat::Yuva420p]
        {
            let a = pattern(fmt, 64, 48, 0);
            let p = psnr(&a, &a).unwrap();
            assert_eq!(p.planes, fmt.desc().planes as usize);
            assert!(p.psnr_avg.is_infinite() && p.mse_avg == 0.0);
            let s = ssim(&a, &a).unwrap();
            assert!((s.all - 1.0).abs() < 1e-9, "{fmt}: {}", s.all);
            assert!(s.all_db().is_infinite());
        }
    }

    #[test]
    fn known_mse() {
        let a = solid(PixelFormat::Yuv420p, 32, 16, &[100, 100, 100]);
        let b = solid(PixelFormat::Yuv420p, 32, 16, &[102, 100, 103]);
        let p = psnr(&a, &b).unwrap();
        assert_eq!(p.mse[0], 4.0);
        assert_eq!(p.mse[1], 0.0);
        assert_eq!(p.mse[2], 9.0);
        // (4*512 + 9*128) / 768
        assert!((p.mse_avg - (4.0 * 512.0 + 9.0 * 128.0) / 768.0).abs() < 1e-12);
        assert!((p.psnr[0] - 10.0 * (65025.0f64 / 4.0).log10()).abs() < 1e-12);
        assert!(p.psnr[1].is_infinite());
        // Constant offsets barely change structure.
        let s = ssim(&a, &b).unwrap();
        assert!(s.ssim[0] > 0.99 && s.ssim[0] < 1.0 && s.ssim[1] == 1.0);
    }

    #[test]
    fn rejects_mismatches_and_tiny_planes() {
        let a = pattern(PixelFormat::Yuv420p, 32, 16, 0);
        assert!(psnr(&a, &pattern(PixelFormat::Yuv420p, 32, 18, 0)).is_err());
        assert!(psnr(&a, &pattern(PixelFormat::Yuv444p, 32, 16, 0)).is_err());
        let r = pattern(PixelFormat::Rgb24, 32, 16, 0);
        assert!(psnr(&r, &r).is_err());
        let t = pattern(PixelFormat::Yuv420p, 8, 8, 0);
        assert!(psnr(&t, &t).is_ok());
        assert!(ssim(&t, &t).is_err());
        let mut short = a.clone();
        short.planes[0].data.truncate(10);
        assert!(psnr(&a, &short).is_err());
    }

    #[test]
    fn ssim_drops_with_distortion() {
        let a = pattern(PixelFormat::Yuv420p, 64, 48, 0);
        let b = pattern(PixelFormat::Yuv420p, 64, 48, 3);
        let s = ssim(&a, &b).unwrap();
        assert!(s.all < 0.95 && s.all > -1.0);
        let p = psnr(&a, &b).unwrap();
        assert!(p.psnr_avg.is_finite() && p.psnr_avg < 40.0);
    }
}
