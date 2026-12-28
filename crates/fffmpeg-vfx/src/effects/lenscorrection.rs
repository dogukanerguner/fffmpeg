//! `lenscorrection`: radial (barrel / pincushion) lens distortion correction,
//! `r_src = r_tgt · (1 + k1·r² + k2·r⁴)`, in 24-bit fixed point per plane.
use crate::color::Rgba;
use crate::common::{self, by_depth, Sample, VideoFilter};
use fffmpeg_core::{ColorMatrix, Filter, LinkInfo, Options, PixelFormat, PixelKind, Registry, Result, VideoFrame};
use rayon::prelude::*;

struct LensCorrection {
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    bilinear: bool,
    fill: Rgba,
    /// Per-plane sampling maps, rebuilt when the geometry changes.
    maps: Vec<Map>,
}

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "lenscorrection",
        "Rectify the image by correcting for lens distortion.",
        &["cx", "cy", "k1", "k2", "i", "fc"],
        make,
    );
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("lenscorrection", o, &["cx", "cy", "k1", "k2", "i", "fc"])?;
    Ok(common::wrap(LensCorrection {
        cx: common::opt_f64_range(o, &["cx"], 0.5, 0.0, 1.0)?,
        cy: common::opt_f64_range(o, &["cy"], 0.5, 0.0, 1.0)?,
        k1: common::opt_f64_range(o, &["k1"], 0.0, -1.0, 1.0)?,
        k2: common::opt_f64_range(o, &["k2"], 0.0, -1.0, 1.0)?,
        bilinear: common::opt_enum(o, &["i"], &[("nearest", 0), ("bilinear", 1)], 0)? == 1,
        fill: Rgba::parse(common::opt_str(o, &["fc"], "black@0"))?,
        maps: Vec::new(),
    }))
}

/// Radius multiplier table for a `w`×`h` plane.
fn build_table(w: usize, h: usize, cx: f64, cy: f64, k1: f64, k2: f64) -> Vec<i32> {
    let (wi, hi) = (w as i64, h as i64);
    let r2inv = (4i128 << 60) / ((wi * wi + hi * hi).max(1) as i128);
    let (xc, yc) = ((cx * w as f64) as i64, (cy * h as f64) as i64);
    let k1 = (k1 * (1i64 << 24) as f64) as i64 as i128;
    let k2 = (k2 * (1i64 << 24) as f64) as i64 as i128;
    let mut t = vec![0i32; w * h];
    t.par_chunks_mut(w.max(1)).enumerate().for_each(|(j, row)| {
        let oy = j as i64 - yc;
        let oy2 = oy * oy;
        for (i, e) in row.iter_mut().enumerate() {
            let ox = i as i64 - xc;
            let r2 = (((ox * ox + oy2) as i128 * r2inv + (1i128 << 31)) >> 32) as i128;
            let r4 = (r2 * r2 + (1i128 << 27)) >> 28;
            let m = (r2 * k1 + r4 * k2 + (1i128 << 27) + (1i128 << 52)) >> 28;
            *e = m.clamp(i32::MIN as i128, i32::MAX as i128) as i32;
        }
    });
    t
}

/// Where every output sample of one plane comes from.
struct Map {
    w: usize,
    h: usize,
    stride: usize,
    /// Byte offset of the (top-left) source sample, `u32::MAX` = outside → fill colour.
    idx: Vec<u32>,
    /// Bilinear only: horizontal and vertical fractions (16 bits each), packed.
    frac: Vec<u32>,
}

const OUTSIDE: u32 = u32::MAX;

#[allow(clippy::too_many_arguments)]
fn build_map(w: usize, h: usize, stride: usize, cx: f64, cy: f64, k1: f64, k2: f64, bilinear: bool) -> Map {
    let table = build_table(w, h, cx, cy, k1, k2);
    let (wi, hi) = (w as i64, h as i64);
    let (xc, yc) = ((cx * w as f64) as i64, (cy * h as f64) as i64);
    let mut idx = vec![OUTSIDE; w * h];
    let mut frac = if bilinear { vec![0u32; w * h] } else { Vec::new() };
    let fill_row = |j: usize, irow: &mut [u32], mut frow: Option<&mut [u32]>| {
        let oy = j as i64 - yc;
        for (i, e) in irow.iter_mut().enumerate() {
            let ox = i as i64 - xc;
            let m = table[j * w + i] as i64;
            if let Some(frow) = frow.as_deref_mut() {
                // 16 fractional bits
                let fx = (m * ox + (1 << 7)) >> 8;
                let fy = (m * oy + (1 << 7)) >> 8;
                let (x, y) = (xc + (fx >> 16), yc + (fy >> 16));
                if x >= 0 && x < wi && y >= 0 && y < hi {
                    *e = (y as usize * stride + x as usize) as u32;
                    // No right / bottom neighbour on the last column / row.
                    let du = if x + 1 < wi { fx & 0xFFFF } else { 0 };
                    let dv = if y + 1 < hi { fy & 0xFFFF } else { 0 };
                    frow[i] = ((du as u32) << 16) | dv as u32;
                }
            } else {
                let x = xc + ((m * ox + (1 << 23)) >> 24);
                let y = yc + ((m * oy + (1 << 23)) >> 24);
                if x >= 0 && x < wi && y >= 0 && y < hi {
                    *e = (y as usize * stride + x as usize) as u32;
                }
            }
        }
    };
    if bilinear {
        idx.par_chunks_mut(w.max(1))
            .zip(frac.par_chunks_mut(w.max(1)))
            .enumerate()
            .for_each(|(j, (irow, frow))| fill_row(j, irow, Some(frow)));
    } else {
        idx.par_chunks_mut(w.max(1)).enumerate().for_each(|(j, irow)| fill_row(j, irow, None));
    }
    Map { w, h, stride, idx, frac }
}

impl VideoFilter for LensCorrection {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar())
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.maps.clear();
        Ok(input.clone())
    }

    fn filter(&mut self, f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = f.format;
        let d = fmt.desc();
        let np = d.planes as usize;
        if self.k1 == 0.0 && self.k2 == 0.0 {
            // No distortion: every pixel maps onto itself.
            out.push(f);
            return Ok(());
        }
        let geom: Vec<(usize, usize, usize)> = (0..np)
            .map(|p| {
                let (w, h) = common::plane_dims(fmt, p, f.width, f.height);
                (w, h, f.planes[p].stride / f.format.desc().depth.div_ceil(8) as usize)
            })
            .collect();
        if geom.iter().any(|g| g.2.saturating_mul(g.1) >= OUTSIDE as usize) {
            return Err(fffmpeg_core::Error::unsupported("lenscorrection: picture too large"));
        }
        if self.maps.len() != np || self.maps.iter().zip(&geom).any(|(m, g)| (m.w, m.h, m.stride) != *g) {
            self.maps = geom
                .iter()
                .map(|&(w, h, st)| build_map(w, h, st, self.cx, self.cy, self.k1, self.k2, self.bilinear))
                .collect();
        }
        // ffmpeg's drawing code treats an untagged YUV frame as BT.709 for the fill colour.
        let matrix = if f.color.matrix == ColorMatrix::Unspecified { ColorMatrix::Bt709 } else { f.color.matrix };
        let yuv = self.fill.to_yuv(matrix, f.color.is_full());
        let fill: Vec<u8> = match d.kind {
            PixelKind::PlanarRgb => vec![self.fill.g, self.fill.b, self.fill.r, self.fill.a],
            PixelKind::Gray => vec![yuv[0]],
            _ => vec![yuv[0], yuv[1], yuv[2], self.fill.a],
        };
        let mut dst = common::like(&f);
        for p in 0..np {
            let map = &self.maps[p];
            let (w, h) = (map.w, map.h);
            let fv = (fill[p.min(fill.len() - 1)] as i32) << (d.depth - 8);
            by_depth!(fmt, T => {
            let (fv, sdata, ss) = (T::put(fv), T::row(&f.planes[p].data), map.stride);
            if map.frac.is_empty() {
                common::par_rows(&mut dst.planes[p], h, |j, row| {
                    for (o, &ix) in T::row_mut(row)[..w].iter_mut().zip(&map.idx[j * w..(j + 1) * w]) {
                        *o = if ix == OUTSIDE { fv } else { sdata[ix as usize] };
                    }
                });
            } else {
                common::par_rows(&mut dst.planes[p], h, |j, row| {
                    let (irow, frow) = (&map.idx[j * w..(j + 1) * w], &map.frac[j * w..(j + 1) * w]);
                    for ((o, &ix), &fr) in T::row_mut(row)[..w].iter_mut().zip(irow).zip(frow) {
                        *o = if ix == OUTSIDE {
                            fv
                        } else {
                            let ix = ix as usize;
                            let (du, dv) = ((fr >> 16) as u64, (fr & 0xFFFF) as u64);
                            let p00 = sdata[ix].get() as u64;
                            // A zero fraction means "no neighbour on that side".
                            let p01 = if du != 0 { sdata[ix + 1].get() as u64 } else { p00 };
                            let (p10, p11) = if dv != 0 {
                                let a = sdata[ix + ss].get() as u64;
                                (a, if du != 0 { sdata[ix + ss + 1].get() as u64 } else { a })
                            } else {
                                (p00, p01)
                            };
                            let top = (65536 - du) * p00 + du * p01;
                            let bot = (65536 - du) * p10 + du * p11;
                            T::put((((65536 - dv) * top + dv * bot + (1u64 << 31)) >> 32) as i32)
                        };
                    }
                });
            }
            });
        }
        out.push(dst);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn identity_without_distortion() {
        assert_identity("lenscorrection", "", PixelFormat::Yuv420p);
        assert_identity("lenscorrection", "cx=0.3:cy=0.6:i=bilinear", PixelFormat::Gbrp);
    }

    #[test]
    fn timestamps_and_centre() {
        assert_timestamps("lenscorrection", "k1=-0.2:k2=0.05", PixelFormat::Yuv420p);
        let f = pattern(PixelFormat::Yuv444p, 64, 48, 0);
        let out = run_ok("lenscorrection", "k1=0.3", vec![f.clone()]);
        // the optical centre does not move
        assert_eq!(out[0].planes[0].row(24)[32], f.planes[0].row(24)[32]);
        assert!(!same_pixels(&out[0], &f));
        // positive k1 samples outside the picture near the corners → fill colour
        assert_eq!(out[0].planes[0].row(0)[0], 16);
        assert_eq!(out[0].planes[1].row(0)[0], 128);
        let out = run_ok("lenscorrection", "k1=0.3:fc=white", vec![f]);
        assert_eq!(out[0].planes[0].row(0)[0], 235);
    }

    #[test]
    fn bad_options() {
        let f = clip(PixelFormat::Yuv420p, 16, 16, 1);
        assert!(run("lenscorrection", "k1=3", f.clone()).is_err());
        assert!(run("lenscorrection", "i=bicubic", f).is_err());
    }

    #[test]
    fn matches_ffmpeg() {
        for fmt in
            [PixelFormat::Yuv420p, PixelFormat::Yuv444p, PixelFormat::Yuva420p, PixelFormat::Gbrp, PixelFormat::Gray8]
        {
            let frames = clip(fmt, 96, 64, 2);
            for args in ["k1=-0.2:k2=0.05", "0.4:0.6:0.3:-0.1", "k1=0.5:fc=red@0.5", "k1=-0.6:k2=-0.3"] {
                assert_matches_ffmpeg("lenscorrection", args, &format!("lenscorrection={args}"), &frames, 100.0);
            }
        }
    }

    /// Bilinear mode samples exactly at the position the distortion model gives.
    /// (ffmpeg's bilinear path is shifted by half a pixel in both directions relative to
    /// its own nearest mode; we do not reproduce that, so there is no ffmpeg comparison.)
    #[test]
    fn bilinear_positions() {
        let (w, h) = (64usize, 64usize);
        let mut f = solid(PixelFormat::Gray8, w, h, &[0]);
        for y in 0..h {
            for x in 0..w {
                f.planes[0].row_mut(y)[x] = (3 * x + y) as u8;
            }
        }
        let out = run_ok("lenscorrection", "k1=-0.2:k2=0.05:i=bilinear", vec![f.clone()]);
        let table = super::build_table(w, h, 0.5, 0.5, -0.2, 0.05);
        let mut checked = 0;
        for j in 0..h {
            for i in 0..w {
                let m = table[j * w + i] as f64 / (1u64 << 24) as f64;
                let (sx, sy) = (32.0 + m * (i as f64 - 32.0), 32.0 + m * (j as f64 - 32.0));
                if sx >= 0.0 && sy >= 0.0 && sx < (w - 1) as f64 && sy < (h - 1) as f64 {
                    let want = 3.0 * sx + sy;
                    let got = out[0].planes[0].row(j)[i] as f64;
                    assert!((want - got).abs() <= 0.51, "({i},{j}): want {want:.2} got {got}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 3000);
        // and it agrees with nearest mode up to interpolation
        let near = run_ok("lenscorrection", "k1=-0.2:k2=0.05", vec![f]);
        assert!(psnr(&out[0], &near[0]) > 38.0);
    }
}
