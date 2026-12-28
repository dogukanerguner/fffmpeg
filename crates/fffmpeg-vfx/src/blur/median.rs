//! `median`: median (or any percentile) filter over a `(2r+1) x (2rV+1)` window with
//! replicated edges.
//!
//! * 3x3 median: a 19-exchange min/max sorting network evaluated on whole rows (SIMD
//!   friendly, branch free).
//! * Everything else: sliding two-level histograms in the manner of Perreault & Hébert
//!   ("Median Filtering in Constant Time", 2007): one histogram per column (16 coarse +
//!   256 fine bins), a coarse kernel histogram updated by adding/removing one column per
//!   pixel, and fine kernel segments that are brought up to date lazily — only the
//!   segment that contains the requested rank. The cost per pixel does not depend on
//!   the radius.
use super::{clamp_idx, map_planes, nplanes, Pool};
use crate::common::{self, VideoFilter};
use fffmpeg_core::{Filter, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(reg, "median", "Apply a median filter.", &["radius", "planes", "radiusV", "percentile"], make);
}

struct Median {
    pool: Pool,
    radius: usize,
    radius_v: usize,
    planes: u32,
    percentile: f32,
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("median", o, &["radius", "planes", "radiusV", "percentile"])?;
    let radius = common::opt_i64_range(o, &["radius"], 1, 1, 127)? as usize;
    let rv = common::opt_i64_range(o, &["radiusV"], 0, 0, 127)? as usize;
    Ok(common::wrap(Median {
        pool: Pool::default(),
        radius,
        radius_v: if rv == 0 { radius } else { rv },
        planes: common::opt_i64_range(o, &["planes"], 15, 0, 15)? as u32,
        percentile: common::opt_f64_range(o, &["percentile"], 0.5, 0.0, 1.0)? as f32,
    }))
}

impl VideoFilter for Median {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        // Like ffmpeg, the radii are limited by the smallest plane and shared by all planes.
        let fmt = frame.format;
        let n = nplanes(fmt);
        let min_w = (0..n).map(|p| fmt.plane_width(p, frame.width)).min().unwrap_or(1).max(1);
        let min_h = (0..n).map(|p| fmt.plane_height(p, frame.height)).min().unwrap_or(1).max(1);
        let rx = self.radius.min((min_w - 1) / 2);
        let ry = self.radius_v.min((min_h - 1) / 2);
        // Rank of the output sample inside the sorted window.
        let half = 2 * rx * ry + rx + ry;
        let rank = ((half as f32 * 2.0 * self.percentile) as usize).min(2 * half);
        if (rx > 0 || ry > 0) && common::peak(fmt) > 255 {
            super::map_deep(&mut frame, self.planes, |_, w, h, src| median_deep(src, w, h, rx, ry, rank));
        } else if rx > 0 || ry > 0 {
            map_planes(&mut frame, self.planes, &mut self.pool, |_, w, h, src, dst| {
                if rx == 1 && ry == 1 && rank == 4 {
                    median3x3(src, dst, w, h);
                } else {
                    median_hist(src, dst, w, h, rx, ry, rank);
                }
            });
        }
        out.push(frame);
        Ok(())
    }
}

#[inline(always)]
fn cswap(v: &mut [u8; 9], a: usize, b: usize) {
    let (lo, hi) = (v[a].min(v[b]), v[a].max(v[b]));
    v[a] = lo;
    v[b] = hi;
}

/// Median of nine through a fixed exchange network.
#[inline(always)]
fn median9(mut v: [u8; 9]) -> u8 {
    const NET: [(usize, usize); 19] = [
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 1),
        (3, 4),
        (6, 7),
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 3),
        (5, 8),
        (4, 7),
        (3, 6),
        (1, 4),
        (2, 5),
        (4, 7),
        (4, 2),
        (6, 4),
        (4, 2),
    ];
    for (a, b) in NET {
        cswap(&mut v, a, b);
    }
    v[4]
}

fn pad_edge(src: &[u8], pad: &mut [u8]) {
    let w = src.len();
    pad[0] = src[0];
    pad[1..w + 1].copy_from_slice(src);
    pad[w + 1] = src[w - 1];
}

fn median3x3(src: &Plane, dst: &mut Plane, w: usize, h: usize) {
    let (ss, sdata) = (src.stride, &src.data);
    let pw = w + 2;
    dst.data.par_chunks_mut(w).enumerate().for_each_init(
        || vec![0u8; pw * 3],
        |pad, (y, drow)| {
            for (j, prow) in pad.chunks_mut(pw).enumerate() {
                let sy = clamp_idx(y as isize + j as isize - 1, h);
                pad_edge(&sdata[sy * ss..sy * ss + w], prow);
            }
            let (top, rest) = pad.split_at(pw);
            let (mid, bot) = rest.split_at(pw);
            let (t0, t1, t2) = (&top[..w], &top[1..w + 1], &top[2..w + 2]);
            let (m0, m1, m2) = (&mid[..w], &mid[1..w + 1], &mid[2..w + 2]);
            let (b0, b1, b2) = (&bot[..w], &bot[1..w + 1], &bot[2..w + 2]);
            let drow = &mut drow[..w];
            for (x, d) in drow.iter_mut().enumerate() {
                *d = median9([t0[x], t1[x], t2[x], m0[x], m1[x], m2[x], b0[x], b1[x], b2[x]]);
            }
        },
    );
}

/// 16 coarse bins followed by 256 fine bins.
const BINS: usize = 16 + 256;

#[inline(always)]
fn hist_add(h: &mut [u16], v: u8) {
    h[(v >> 4) as usize] += 1;
    h[16 + v as usize] += 1;
}

#[inline(always)]
fn hist_sub(h: &mut [u16], v: u8) {
    h[(v >> 4) as usize] -= 1;
    h[16 + v as usize] -= 1;
}

#[inline(always)]
fn add16(a: &mut [u16; 16], b: &[u16]) {
    for (x, y) in a.iter_mut().zip(&b[..16]) {
        *x = x.wrapping_add(*y);
    }
}

#[inline(always)]
fn sub16(a: &mut [u16; 16], b: &[u16]) {
    for (x, y) in a.iter_mut().zip(&b[..16]) {
        *x = x.wrapping_sub(*y);
    }
}

/// First bin where the running count exceeds `rank`; returns (bin, count before it).
#[inline(always)]
fn scan16(h: &[u16; 16], rank: usize, mut acc: usize) -> (usize, usize) {
    let mut i = 0;
    while i < 15 && acc + h[i] as usize <= rank {
        acc += h[i] as usize;
        i += 1;
    }
    (i, acc)
}

/// Any window for samples of up to twelve bits: a histogram in two levels of 64 bins that
/// moves along the row.
fn median_deep(src: &[u16], w: usize, h: usize, rx: usize, ry: usize, rank: usize) -> Vec<u16> {
    let mut dst = vec![0u16; w * h];
    dst.par_chunks_mut(w).enumerate().for_each_init(
        || (vec![0u32; 64], vec![0u32; 4096]),
        |(coarse, fine), (y, row)| {
            coarse.fill(0);
            fine.fill(0);
            let lines: Vec<&[u16]> =
                (0..=2 * ry).map(|k| &src[clamp_idx((y + k) as isize - ry as isize, h) * w..][..w]).collect();
            let column = |coarse: &mut [u32], fine: &mut [u32], x: isize, add: bool| {
                for l in &lines {
                    let v = l[clamp_idx(x, w)].min(4095) as usize;
                    let d = if add { 1 } else { u32::MAX };
                    coarse[v >> 6] = coarse[v >> 6].wrapping_add(d);
                    fine[v] = fine[v].wrapping_add(d);
                }
            };
            let r = rx as isize;
            (-r..=r).for_each(|x| column(coarse, fine, x, true));
            for (x, d) in row.iter_mut().enumerate() {
                let (mut below, mut c) = (0usize, 0usize);
                while c < 63 && below + coarse[c] as usize <= rank {
                    below += coarse[c] as usize;
                    c += 1;
                }
                let mut v = c << 6;
                while v & 63 != 63 && below + fine[v] as usize <= rank {
                    below += fine[v] as usize;
                    v += 1;
                }
                *d = v as u16;
                column(coarse, fine, x as isize - r, false);
                column(coarse, fine, x as isize + r + 1, true);
            }
        },
    );
    dst
}

fn median_hist(src: &Plane, dst: &mut Plane, w: usize, h: usize, rx: usize, ry: usize, rank: usize) {
    let (ss, sdata) = (src.stride, &src.data);
    let band = common::band_rows(h).max(2 * ry + 1);
    dst.data.par_chunks_mut(band * w).enumerate().for_each(|(bi, out)| {
        let y0 = bi * band;
        let srow = |i: isize| {
            let y = clamp_idx(i, h);
            &sdata[y * ss..y * ss + w]
        };
        // Column histograms for the window centred on the band's first row.
        let mut cols = vec![0u16; w * BINS];
        for k in -(ry as isize)..=ry as isize {
            for (ch, v) in cols.chunks_exact_mut(BINS).zip(srow(y0 as isize + k)) {
                hist_add(ch, *v);
            }
        }
        for (i, drow) in out.chunks_mut(w).enumerate() {
            let y = (y0 + i) as isize;
            if i > 0 {
                let (add, sub) = (srow(y + ry as isize), srow(y - ry as isize - 1));
                for ((ch, a), s) in cols.chunks_exact_mut(BINS).zip(add).zip(sub) {
                    hist_add(ch, *a);
                    hist_sub(ch, *s);
                }
            }
            let col = |x: isize| {
                let c = clamp_idx(x, w);
                &cols[c * BINS..c * BINS + BINS]
            };
            let r = rx as isize;
            let mut coarse = [0u16; 16];
            let mut fine = [[0u16; 16]; 16];
            // Column for which each fine segment is current (none yet on this row).
            let mut current = [isize::MIN; 16];
            for k in -r..=r {
                add16(&mut coarse, col(k));
            }
            for (x, d) in drow.iter_mut().enumerate() {
                let xi = x as isize;
                if x > 0 {
                    add16(&mut coarse, col(xi + r));
                    sub16(&mut coarse, col(xi - r - 1));
                }
                let (c, acc) = scan16(&coarse, rank, 0);
                let seg = 16 + c * 16;
                let f = &mut fine[c];
                if current[c] == isize::MIN || xi - current[c] > r {
                    // Too far behind: rebuild the segment from the window's columns.
                    *f = [0u16; 16];
                    for k in -r..=r {
                        add16(f, &col(xi + k)[seg..]);
                    }
                } else {
                    for j in current[c] + 1..=xi {
                        add16(f, &col(j + r)[seg..]);
                        sub16(f, &col(j - r - 1)[seg..]);
                    }
                }
                current[c] = xi;
                let (i, _) = scan16(f, rank, acc);
                *d = (c * 16 + i) as u8;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn network_is_a_median() {
        // 0/1 principle: a network that works on all binary inputs works on all inputs.
        for bits in 0u32..512 {
            let mut v = [0u8; 9];
            for (i, x) in v.iter_mut().enumerate() {
                *x = ((bits >> i) & 1) as u8;
            }
            let expect = (bits.count_ones() >= 5) as u8;
            assert_eq!(median9(v), expect, "{bits:09b}");
        }
        assert_eq!(median9([9, 1, 8, 2, 7, 3, 6, 4, 5]), 5);
    }

    #[test]
    fn rank_lookup() {
        let mut k = [0u16; BINS];
        for v in [3u8, 3, 17, 200, 255] {
            hist_add(&mut k, v);
        }
        let find = |k: &[u16; BINS], rank: usize| {
            let coarse: [u16; 16] = k[..16].try_into().unwrap();
            let (c, acc) = scan16(&coarse, rank, 0);
            let fine: [u16; 16] = k[16 + c * 16..32 + c * 16].try_into().unwrap();
            c * 16 + scan16(&fine, rank, acc).0
        };
        assert_eq!([find(&k, 0), find(&k, 1), find(&k, 2), find(&k, 3), find(&k, 4)], [3, 3, 17, 200, 255]);
        hist_sub(&mut k, 3);
        assert_eq!(find(&k, 0), 3);
        assert_eq!(find(&k, 1), 17);
    }

    fn reference(f: &VideoFrame, rx: isize, ry: isize, rank: usize) -> Vec<u8> {
        let (w, h) = (f.width as isize, f.height as isize);
        let d = &f.planes[0].data;
        let mut out = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let mut win = Vec::new();
                for j in -ry..=ry {
                    for i in -rx..=rx {
                        win.push(d[((y + j).clamp(0, h - 1) * w + (x + i).clamp(0, w - 1)) as usize]);
                    }
                }
                win.sort_unstable();
                out.push(win[rank]);
            }
        }
        out
    }

    #[test]
    fn matches_brute_force() {
        let f = pattern(PixelFormat::Gray8, 37, 29, 1);
        let o = &run_ok("median", "1", vec![f.clone()])[0];
        assert_eq!(o.planes[0].data, reference(&f, 1, 1, 4));
        let o = &run_ok("median", "3", vec![f.clone()])[0];
        assert_eq!(o.planes[0].data, reference(&f, 3, 3, 24));
        let o = &run_ok("median", "4:radiusV=1", vec![f.clone()])[0];
        assert_eq!(o.planes[0].data, reference(&f, 4, 1, 13));
        let o = &run_ok("median", "1:percentile=0", vec![f.clone()])[0];
        assert_eq!(o.planes[0].data, reference(&f, 1, 1, 0));
        let o = &run_ok("median", "2:percentile=1", vec![f.clone()])[0];
        assert_eq!(o.planes[0].data, reference(&f, 2, 2, 24));
        let o = &run_ok("median", "1:percentile=0.45", vec![f.clone()])[0];
        assert_eq!(o.planes[0].data, reference(&f, 1, 1, 3));
        // Radius limited by the picture: 37x29 -> (18, 14).
        let o = &run_ok("median", "127", vec![f.clone()])[0];
        assert_eq!(o.planes[0].data, reference(&f, 18, 14, (37 * 29 - 1) / 2));
    }

    #[test]
    fn removes_salt_and_pepper() {
        let mut f = solid(PixelFormat::Gray8, 16, 16, &[100]);
        f.planes[0].data[5 * 16 + 5] = 255;
        f.planes[0].data[9 * 16 + 12] = 0;
        let o = &run_ok("median", "1", vec![f])[0];
        assert!(o.planes[0].data.iter().all(|v| *v == 100));
    }

    #[test]
    fn identity_timestamps_tiny() {
        assert_identity("median", "1:planes=0", PixelFormat::Yuv420p);
        assert_timestamps("median", "2", PixelFormat::Yuv420p);
        // 2x2 planes limit the radius to 0 -> pass-through.
        let tiny = clip(PixelFormat::Gray8, 2, 2, 1);
        assert!(same_pixels(&run_ok("median", "3", tiny.clone())[0], &tiny[0]));
        let _ = run_ok("median", "5", clip(PixelFormat::Yuv420p, 4, 4, 1));
        let _ = run_ok("median", "5", clip(PixelFormat::Gray8, 1, 9, 1));
        assert!(run("median", "0", clip(PixelFormat::Gray8, 8, 8, 1)).is_err());
        assert!(run("median", "128", clip(PixelFormat::Gray8, 8, 8, 1)).is_err());
    }

    #[test]
    fn matches_ffmpeg_exactly() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        for args in ["1", "3", "7:radiusV=2", "2:percentile=0.25", "1:percentile=1:planes=1", "100"] {
            if let Some(db) = assert_matches_ffmpeg("median", args, &format!("median={args}"), &frames, 100.0) {
                assert!(db.is_infinite());
            }
        }
    }
}
