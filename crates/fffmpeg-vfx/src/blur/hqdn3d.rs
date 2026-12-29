//! `hqdn3d`: high quality 3-D denoiser — a recursive low-pass along x, along y and along
//! time whose strength falls off with the difference between the samples (edges and
//! motion are preserved).
//!
//! The recursion is evaluated in 16-bit fixed point with a 4096-step lookup table. The
//! classic formulation walks the picture once, which serialises a whole plane; here the
//! three recursions are split so that everything parallelises: the horizontal recursion
//! runs row-parallel, the vertical and temporal ones run in parallel column strips, and
//! the planes run concurrently. The results are identical to the single-pass order.
use super::{col_strips, nplanes, strip_width, Pool};
use crate::common::{self, by_depth, Sample, VideoFilter};
use fffmpeg_core::{Filter, LinkInfo, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "hqdn3d",
        "Apply a High Quality 3D Denoiser.",
        &["luma_spatial", "chroma_spatial", "luma_tmp", "chroma_tmp"],
        make,
    );
}

const LUT_BITS: u32 = 4;
const LUT_HALF: i32 = 256 << LUT_BITS;

struct Hqdn3d {
    /// luma spatial, luma temporal, chroma spatial, chroma temporal
    coefs: [Vec<i16>; 4],
    /// Previous output per plane, 16-bit fixed point.
    prev: Vec<Vec<u16>>,
    /// Horizontally filtered work planes, kept between frames.
    work: Vec<Vec<u16>>,
    pool: Pool,
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("hqdn3d", o, &["luma_spatial", "chroma_spatial", "luma_tmp", "chroma_tmp"])?;
    let get = |n: &str| common::opt_f64_range(o, &[n], 0.0, 0.0, f64::MAX);
    let (mut ls, mut cs, mut lt, mut ct) =
        (get("luma_spatial")?, get("chroma_spatial")?, get("luma_tmp")?, get("chroma_tmp")?);
    // ffmpeg's defaults: every unset (zero) strength derives from the luma spatial one.
    if ls == 0.0 {
        ls = 4.0;
    }
    if cs == 0.0 {
        cs = 3.0 * ls / 4.0;
    }
    if lt == 0.0 {
        lt = 6.0 * ls / 4.0;
    }
    if ct == 0.0 {
        ct = lt * cs / ls;
    }
    Ok(common::wrap(Hqdn3d {
        coefs: [table(ls), table(lt), table(cs), table(ct)],
        prev: Vec::new(),
        work: Vec::new(),
        pool: Pool::default(),
    }))
}

/// Correction table: entry `d + LUT_HALF` is what to add to the current sample when the
/// previous one differs by `d` (in 1/16 of an 8-bit step). `dist25` is the difference at
/// which the filter weight drops to 25 %.
fn table(dist25: f64) -> Vec<i16> {
    let gamma = 0.25f64.ln() / (1.0 - dist25.min(252.0) / 255.0 - 0.00001).ln();
    let mut t = vec![0i16; 2 * LUT_HALF as usize];
    for i in -LUT_HALF..LUT_HALF {
        // Centre of the bin, in 8-bit units.
        let f = ((i << (9 - LUT_BITS)) + (1 << (8 - LUT_BITS)) - 1) as f64 / 512.0;
        let simil = (1.0 - f.abs() / 255.0).max(0.0);
        let c = simil.powf(gamma) * 256.0 * f;
        t[(LUT_HALF + i) as usize] = c.round_ties_even().clamp(-32768.0, 32767.0) as i16;
    }
    // The first entry doubles as the "enabled" flag.
    t[0] = (dist25 != 0.0) as i16;
    t
}

#[inline(always)]
fn load<T: Sample>(v: T, up: u32) -> i32 {
    (v.get() << up) + (1 << (up - 1)) - 1
}

#[inline(always)]
fn lowpass(prev: i32, cur: i32, coef: &[i16]) -> i32 {
    let d = (prev - cur) >> (8 - LUT_BITS);
    cur + coef[((d + LUT_HALF) as usize) & (2 * LUT_HALF as usize - 1)] as i32
}

impl VideoFilter for Hqdn3d {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[&common::yuv8_gray(), common::YUV10, common::YUV12]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.prev.clear();
        Ok(input.clone())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let n = nplanes(fmt).min(3);
        let dims: Vec<(usize, usize)> =
            (0..n).map(|p| (fmt.plane_width(p, frame.width), fmt.plane_height(p, frame.height))).collect();
        let first = self.prev.len() != n || self.prev.iter().zip(&dims).any(|(b, (w, h))| b.len() != w * h);
        if first {
            self.prev = dims.iter().map(|(w, h)| vec![0u16; w * h]).collect();
            self.work = dims.iter().map(|(w, h)| vec![0u16; w * h]).collect();
        }
        let bytes = fmt.desc().depth.div_ceil(8) as usize;
        let mut dsts: Vec<Plane> =
            dims.iter().map(|(w, h)| Plane { data: self.pool.take(w * h * bytes).into(), stride: w * bytes }).collect();
        let up = 16 - fmt.desc().depth as u32;
        let coefs = &self.coefs;
        frame.planes[..n]
            .par_iter()
            .zip(self.prev.par_iter_mut())
            .zip(self.work.par_iter_mut())
            .zip(dsts.par_iter_mut())
            .enumerate()
            .for_each(|(p, (((src, prev), work), dst))| {
                let (w, h) = dims[p];
                let (spatial, temporal) = if p == 0 { (&coefs[0], &coefs[1]) } else { (&coefs[2], &coefs[3]) };
                if w > 0 && h > 0 {
                    by_depth!(fmt, T => denoise::<T>(src, dst, prev, work, w, h, spatial, temporal, first, up));
                }
            });
        for (p, pl) in dsts.into_iter().enumerate() {
            if !pl.data.is_empty() {
                let old = std::mem::replace(&mut frame.planes[p], pl);
                self.pool.give(old.data.reclaim().unwrap_or_default());
            }
        }
        out.push(frame);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn denoise<T: Sample>(
    src: &Plane,
    dst: &mut Plane,
    prev: &mut [u16],
    hbuf: &mut [u16],
    w: usize,
    h: usize,
    spatial: &[i16],
    temporal: &[i16],
    first: bool,
    up: u32,
) {
    let line = |y: usize| T::line(src, y, w);
    // Horizontal recursion (row 0 also filters its first sample against itself). The
    // recursion is a serial chain through the lookup table, so four rows are interleaved.
    hbuf.par_chunks_mut(4 * w).enumerate().for_each(|(i, chunk)| {
        let y0 = i * 4;
        let start = |y: usize| {
            let v = load(line(y)[0], up);
            if y == 0 {
                lowpass(v, v, spatial)
            } else {
                v
            }
        };
        if chunk.len() == 4 * w {
            let (h0, rest) = chunk.split_at_mut(w);
            let (h1, rest) = rest.split_at_mut(w);
            let (h2, h3) = rest.split_at_mut(w);
            let h3 = &mut h3[..w];
            let s0 = line(y0);
            let s1 = line(y0 + 1);
            let s2 = line(y0 + 2);
            let s3 = line(y0 + 3);
            let (mut a0, mut a1, mut a2, mut a3) = (start(y0), start(y0 + 1), start(y0 + 2), start(y0 + 3));
            h0[0] = a0 as u16;
            h1[0] = a1 as u16;
            h2[0] = a2 as u16;
            h3[0] = a3 as u16;
            for x in 1..w {
                a0 = lowpass(a0, load(s0[x], up), spatial);
                a1 = lowpass(a1, load(s1[x], up), spatial);
                a2 = lowpass(a2, load(s2[x], up), spatial);
                a3 = lowpass(a3, load(s3[x], up), spatial);
                h0[x] = a0 as u16;
                h1[x] = a1 as u16;
                h2[x] = a2 as u16;
                h3[x] = a3 as u16;
            }
        } else {
            for (j, hrow) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + j;
                let srow = line(y);
                let mut ant = start(y);
                hrow[0] = ant as u16;
                for (d, s) in hrow[1..].iter_mut().zip(&srow[1..]) {
                    ant = lowpass(ant, load(*s, up), spatial);
                    *d = ant as u16;
                }
            }
        }
    });
    if first {
        // The temporal history starts as the unfiltered first picture.
        prev.par_chunks_mut(w).enumerate().for_each(|(y, prow)| {
            for (d, s) in prow.iter_mut().zip(line(y)) {
                *d = load(*s, up) as u16;
            }
        });
    }
    // Vertical + temporal recursions, column strips in parallel.
    let sw = strip_width(w);
    let pstrips = col_strips(prev, w, w, h, sw);
    let dstrips = col_strips(T::row_mut(&mut dst.data), w, w, h, sw);
    let hbuf = &*hbuf;
    pstrips.into_par_iter().zip(dstrips).for_each(|((x0, mut prows), (_, mut drows))| {
        let sw = prows[0].len();
        let mut line: Vec<u16> = hbuf[x0..x0 + sw].to_vec();
        for y in 0..h {
            let hrow = &hbuf[y * w + x0..y * w + x0 + sw];
            let (prow, drow) = (&mut *prows[y], &mut *drows[y]);
            for (((l, hv), pv), d) in line.iter_mut().zip(hrow).zip(prow.iter_mut()).zip(drow.iter_mut()) {
                let v = if y == 0 { *hv as i32 } else { lowpass(*l as i32, *hv as i32, spatial) };
                *l = v as u16;
                let t = lowpass(*pv as i32, v, temporal);
                *pv = t as u16;
                // Samples are loaded at the centre of their bin, so storing truncates.
                *d = T::put((t >> up).clamp(0, 65535 >> up));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn table_shape() {
        let t = table(4.0);
        let at = |d: i32| t[(LUT_HALF + d) as usize] as i32;
        // Small differences are almost fully corrected, large ones are left alone.
        assert!((150..=256).contains(&at(16)), "{}", at(16));
        assert!(at(64 * 16).abs() < 4);
        assert!(at(-16) < 0 && at(16) > 0);
        assert_eq!(t[0], 1);
    }

    #[test]
    fn flat_stays_flat_and_noise_is_reduced() {
        let f = solid(PixelFormat::Yuv420p, 32, 32, &[120, 90, 160]);
        let o = run_ok("hqdn3d", "", vec![f.clone(), f.clone(), f.clone()]);
        assert_eq!(o.len(), 3);
        for x in &o {
            // (The fixed-point recursion has a tiny positive bias, like the original.)
            assert!(max_diff(x, &f) <= 1);
        }
        // Flat + noise: the output must be closer to flat than the input.
        let mut noisy = Vec::new();
        let mut seed = 7u32;
        for t in 0..4 {
            let mut n = f.clone();
            n.pts = Some(t);
            for v in n.planes[0].data.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (*v as i32 + ((seed >> 24) % 9) as i32 - 4) as u8;
            }
            noisy.push(n);
        }
        let o = run_ok("hqdn3d", "8:6:12:9", noisy.clone());
        let err = |fr: &VideoFrame| fr.planes[0].data.iter().map(|v| (*v as i64 - 120).pow(2)).sum::<i64>();
        assert!(err(&o[3]) * 2 < err(&noisy[3]), "{} vs {}", err(&o[3]), err(&noisy[3]));
        // Hard edges survive.
        let mut e = f.clone();
        for y in 0..32 {
            for x in 16..32 {
                e.planes[0].data[y * 32 + x] = 220;
            }
        }
        let o = run_ok("hqdn3d", "", vec![e.clone()]);
        assert!(o[0].planes[0].data[16 * 32 + 10] < 125 && o[0].planes[0].data[16 * 32 + 24] > 215);
    }

    #[test]
    fn timestamps_and_tiny() {
        assert_timestamps("hqdn3d", "", PixelFormat::Yuv420p);
        let _ = run_ok("hqdn3d", "", clip(PixelFormat::Yuv420p, 2, 2, 3));
        let _ = run_ok("hqdn3d", "", clip(PixelFormat::Gray8, 1, 1, 2));
        assert!(run("hqdn3d", "-1", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 5);
        for args in ["", "8:6:12:9", "luma_spatial=2:chroma_tmp=20", "1.5:1.5:0.5:0.5"] {
            let vf = if args.is_empty() { "hqdn3d".to_string() } else { format!("hqdn3d={args}") };
            if let Some(db) = assert_matches_ffmpeg("hqdn3d", args, &vf, &frames, 100.0) {
                assert!(db.is_infinite());
            }
        }
    }
}
