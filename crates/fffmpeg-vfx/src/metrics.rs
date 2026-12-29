//! Objective quality metrics (PSNR, SSIM) between two frames.
//!
//! Both follow the definitions of ffmpeg's `psnr` and `ssim` filters so that the numbers
//! are directly comparable: PSNR "average" weights every plane by its sample count,
//! SSIM uses 8×8 windows on a 4 pixel grid built from integer sums of 4×4 blocks and
//! "All" weights the planes by their sample count.
//!
//! Supported formats: planar YUV(A), gray and GBR(A)P with 8, 10 and 12 bits. No conversion or copy is made.
use crate::common::{peak, Sample};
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

/// PSNR in dB of a mean squared error for samples up to `peak`.
pub fn mse_to_psnr(mse: f64, peak: i32) -> f64 {
    10.0 * (peak as f64 * peak as f64 / mse).log10()
}

/// Is `fmt` usable by [`psnr`] / [`ssim`]?
pub fn supported(fmt: PixelFormat) -> bool {
    let d = fmt.desc();
    match d.kind {
        PixelKind::PlanarYuv | PixelKind::PlanarRgb => d.depth <= 12,
        _ => matches!(fmt, PixelFormat::Gray8 | PixelFormat::Gray10le | PixelFormat::Gray12le),
    }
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
            let bytes = w * a.format.bytes_per_sample();
            if pl.stride < bytes || pl.data.len() < pl.stride * (h - 1) + bytes {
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
    if w * h >= 4 * SMALL {
        (0..h).into_par_iter().with_min_len(32).map(one).sum()
    } else {
        (0..h).map(one).sum()
    }
}

/// The same of samples with more than eight bits.
fn sse_deep(a: &Plane, b: &Plane, w: usize, h: usize) -> u64 {
    let one = |y: usize| -> u64 {
        let (ra, rb) = (<[u8; 2]>::line(a, y, w), <[u8; 2]>::line(b, y, w));
        ra.iter().zip(rb).map(|(x, y)| x.get().abs_diff(y.get()) as u64).map(|d| d * d).sum()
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
    let sse = if a.format.desc().depth > 8 { sse_deep } else { sse_plane };
    Ok(dims.iter().enumerate().map(|(p, &(w, h))| (sse(&a.planes[p], &b.planes[p], w, h), (w * h) as u64)).collect())
}

/// PSNR between two frames of the same format and size.
pub fn psnr(a: &VideoFrame, b: &VideoFrame) -> Result<Psnr> {
    let sse = sse_planes(a, b)?;
    let mut out = Psnr { planes: sse.len(), mse: [0.0; 4], psnr: [0.0; 4], mse_avg: 0.0, psnr_avg: 0.0 };
    let peak = peak(a.format);
    let (mut total, mut count) = (0u64, 0u64);
    for (p, &(s, n)) in sse.iter().enumerate() {
        out.mse[p] = s as f64 / n as f64;
        out.psnr[p] = mse_to_psnr(out.mse[p], peak);
        total += s;
        count += n;
    }
    out.mse_avg = total as f64 / count as f64;
    out.psnr_avg = mse_to_psnr(out.mse_avg, peak);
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
    let n = 4 * zw;
    // Bands of windows, each with the blocks it needs. (Plain loops over whole rows, one
    // quantity at a time, compile to vector instructions.)
    let band = |first: usize| -> f64 {
        let (mut above, mut below) = (BlockSums::new(zw), BlockSums::new(zw));
        let mut columns = BlockSums::new(n);
        let mut values = vec![0f32; zw - 1];
        above.of_row(a, b, first - 1, &mut columns);
        let mut sum = 0.0;
        for y in first..(first + SSIM_BAND).min(zh) {
            below.of_row(a, b, y, &mut columns);
            let window = |k: usize| {
                let (p, q) = (&above.0[k][..zw], &below.0[k][..zw]);
                p.iter().zip(&p[1..]).zip(q.iter().zip(&q[1..])).map(|((a, b), (c, d))| a + b + c + d)
            };
            let all = window(0).zip(window(1)).zip(window(2).zip(window(3)));
            for (v, ((s1, s2), (ss, s12))) in values.iter_mut().zip(all) {
                *v = ssim_end1(s1, s2, ss, s12);
            }
            sum += values.iter().map(|&v| v as f64).sum::<f64>();
            std::mem::swap(&mut above, &mut below);
        }
        sum
    };
    let starts = (1..zh).step_by(SSIM_BAND);
    let sums: Vec<f64> = if w * h >= SMALL {
        starts.collect::<Vec<_>>().into_par_iter().map(band).collect()
    } else {
        starts.map(band).collect()
    };
    Some(sums.iter().sum::<f64>() / ((zh - 1) * (zw - 1)) as f64)
}

/// Σa, Σb, Σ(a²+b²) and Σab of a row of 4x4 blocks (or, on the way there, of columns of four).
struct BlockSums([Vec<i32>; 4]);

impl BlockSums {
    fn new(n: usize) -> BlockSums {
        BlockSums(std::array::from_fn(|_| vec![0; n]))
    }

    fn of_row(&mut self, a: &Plane, b: &Plane, by: usize, columns: &mut BlockSums) {
        let n = columns.0[0].len();
        let ra: [&[u8]; 4] = std::array::from_fn(|dy| row(a, by * 4 + dy, n));
        let rb: [&[u8]; 4] = std::array::from_fn(|dy| row(b, by * 4 + dy, n));
        let [c1, c2, css, c12] = &mut columns.0;
        let (c1, c2, css, c12) = (&mut c1[..n], &mut c2[..n], &mut css[..n], &mut c12[..n]);
        for x in 0..n {
            let (mut s1, mut s2, mut ss, mut s12) = (0, 0, 0, 0);
            for dy in 0..4 {
                let (p, q) = (ra[dy][x] as i32, rb[dy][x] as i32);
                s1 += p;
                s2 += q;
                ss += p * p + q * q;
                s12 += p * q;
            }
            (c1[x], c2[x], css[x], c12[x]) = (s1, s2, ss, s12);
        }
        for (out, c) in self.0.iter_mut().zip(&columns.0) {
            for (o, c) in out.iter_mut().zip(c.as_chunks::<4>().0) {
                *o = c[0] + c[1] + c[2] + c[3];
            }
        }
    }
}

/// Rows of windows that one task compares.
const SSIM_BAND: usize = 16;

/// Pictures below this many samples are compared faster than other threads wake up.
const SMALL: usize = 512 * 512;

/// SSIM of one plane whose samples have more than eight bits and go up to `peak`.
fn ssim_deep(a: &Plane, b: &Plane, w: usize, h: usize, peak: i32) -> Option<f64> {
    let (zw, zh) = (w >> 2, h >> 2);
    if zw < 2 || zh < 2 {
        return None;
    }
    let square = peak as f64 * peak as f64;
    let c1 = (0.01 * 0.01 * square * 64.0 + 0.5) as i64;
    let c2 = (0.03 * 0.03 * square * 64.0 * 63.0 + 0.5) as i64;
    let block_row = |by: usize| {
        let mut out = vec![[0i64; 4]; zw];
        for y in 4 * by..4 * by + 4 {
            let (ra, rb) = (<[u8; 2]>::line(a, y, 4 * zw), <[u8; 2]>::line(b, y, 4 * zw));
            for ((s, ca), cb) in out.iter_mut().zip(ra.as_chunks::<4>().0.iter()).zip(rb.as_chunks::<4>().0.iter()) {
                for (x, y) in ca.iter().zip(cb) {
                    let (x, y) = (x.get() as i64, y.get() as i64);
                    s[0] += x;
                    s[1] += y;
                    s[2] += x * x + y * y;
                    s[3] += x * y;
                }
            }
        }
        out
    };
    let sums: Vec<Vec<[i64; 4]>> = (0..zh).into_par_iter().map(block_row).collect();
    let window_row = |r: &[Vec<[i64; 4]>]| -> f64 {
        (0..zw - 1)
            .map(|x| {
                let s = |k: usize| r[0][x][k] + r[0][x + 1][k] + r[1][x][k] + r[1][x + 1][k];
                let (s1, s2) = (s(0), s(1));
                let vars = s(2) * 64 - s1 * s1 - s2 * s2;
                let covar = s(3) * 64 - s1 * s2;
                ((2 * s1 * s2 + c1) as f32 * (2 * covar + c2) as f32
                    / ((s1 * s1 + s2 * s2 + c1) as f32 * (vars + c2) as f32)) as f64
            })
            .sum()
    };
    let total: f64 = sums.windows(2).map(window_row).sum();
    Some(total / ((zh - 1) * (zw - 1)) as f64)
}

/// SSIM between two frames of the same format and size (every plane must be ≥ 8×8).
pub fn ssim(a: &VideoFrame, b: &VideoFrame) -> Result<Ssim> {
    let dims = geometry(a, b)?;
    let mut out = Ssim { planes: dims.len(), ssim: [0.0; 4], all: 0.0 };
    let count: usize = dims.iter().map(|d| d.0 * d.1).sum();
    for (p, &(w, h)) in dims.iter().enumerate() {
        let v = if a.format.desc().depth > 8 {
            ssim_deep(&a.planes[p], &b.planes[p], w, h, peak(a.format))
        } else {
            ssim_plane(&a.planes[p], &b.planes[p], w, h)
        };
        let v = v.ok_or_else(|| Error::arg("ssim: every plane must be at least 8x8 samples"))?;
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
    fn more_bits_same_numbers() {
        // samples times four, with a peak of 1020 in place of 1023
        let (a, b) = (pattern(PixelFormat::Yuv420p, 64, 48, 0), pattern(PixelFormat::Yuv420p, 64, 48, 3));
        let deep = |f: &VideoFrame| fffmpeg_core::pixconv::convert(f, PixelFormat::Yuv420p10le).unwrap();
        let (p, q) = (psnr(&a, &b).unwrap(), psnr(&deep(&a), &deep(&b)).unwrap());
        assert_eq!(p.mse.map(|v| v * 16.0), q.mse);
        assert!((q.psnr_avg - p.psnr_avg - 20.0 * (1023.0f64 / 1020.0).log10()).abs() < 1e-9);
        let (s, t) = (ssim(&a, &b).unwrap(), ssim(&deep(&a), &deep(&b)).unwrap());
        assert!((s.all - t.all).abs() < 1e-3, "{} {}", s.all, t.all);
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
