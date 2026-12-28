//! `boxblur` (iterated box blur, mirrored edges, rounded) and `avgblur` (single 2-D box
//! average, replicated edges, truncated). Both are running-sum based: O(1) per pixel
//! whatever the radius.
use super::{clamp_idx, col_strips, map_planes, strip_width, Pool};
use crate::common::{self, by_depth, peak, Sample, VideoFilter};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "boxblur",
        "Blur the input with an iterated box filter.",
        &["luma_radius", "luma_power", "chroma_radius", "chroma_power", "alpha_radius", "alpha_power"],
        make_boxblur,
    );
    common::add(reg, "avgblur", "Apply an average (box) blur.", &["sizeX", "planes", "sizeY"], make_avgblur);
}

// ---------------------------------------------------------------------------------------
// boxblur
// ---------------------------------------------------------------------------------------

const BOX_VARS: &[&str] = &["w", "h", "cw", "ch", "hsub", "vsub"];

struct BoxBlur {
    pool: Pool,
    /// Radius expressions for luma / chroma / alpha.
    exprs: [Expr; 3],
    powers: [usize; 3],
    /// Evaluated per plane kind in `configure`.
    radius: [usize; 3],
}

fn make_boxblur(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known(
        "boxblur",
        o,
        &[
            "luma_radius",
            "lr",
            "luma_power",
            "lp",
            "chroma_radius",
            "cr",
            "chroma_power",
            "cp",
            "alpha_radius",
            "ar",
            "alpha_power",
            "ap",
        ],
    )?;
    let lr = common::opt_str(o, &["luma_radius", "lr"], "2").to_string();
    let cr = common::opt(o, &["chroma_radius", "cr"]).unwrap_or(&lr).to_string();
    let ar = common::opt(o, &["alpha_radius", "ar"]).unwrap_or(&lr).to_string();
    let parse = |s: &str, what: &str| {
        Expr::parse(s, BOX_VARS).map_err(|e| Error::arg(format!("boxblur: bad {what} radius expression: {e}")))
    };
    let lp = common::opt_i64_range(o, &["luma_power", "lp"], 2, 0, i32::MAX as i64)?;
    let cp = common::opt_i64_range(o, &["chroma_power", "cp"], -1, -1, i32::MAX as i64)?;
    let ap = common::opt_i64_range(o, &["alpha_power", "ap"], -1, -1, i32::MAX as i64)?;
    let pick = |p: i64| if p < 0 { lp as usize } else { p as usize };
    Ok(common::wrap(BoxBlur {
        pool: Pool::default(),
        exprs: [parse(&lr, "luma")?, parse(&cr, "chroma")?, parse(&ar, "alpha")?],
        powers: [lp as usize, pick(cp), pick(ap)],
        radius: [0; 3],
    }))
}

/// 0 = luma, 1 = chroma, 2 = alpha (by plane index, like ffmpeg).
fn plane_kind(p: usize) -> usize {
    match p {
        0 => 0,
        3 => 2,
        _ => 1,
    }
}

impl VideoFilter for BoxBlur {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar())
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let fmt = input.pix_fmt;
        let d = fmt.desc();
        let (w, h) = (input.width, input.height);
        let (cw, ch) =
            (fmt.plane_width(1.min(d.planes as usize - 1), w), fmt.plane_height(1.min(d.planes as usize - 1), h));
        let (hsub, vsub) = if fmt.is_yuv() { (d.log2_cw, d.log2_ch) } else { (0, 0) };
        let vars = [w as f64, h as f64, cw as f64, ch as f64, hsub as f64, vsub as f64];
        let names = ["luma", "chroma", "alpha"];
        let present = [true, d.planes >= 3, d.planes >= 4];
        for k in 0..3 {
            if !present[k] {
                continue;
            }
            let (pw, ph) = if k == 1 { (cw, ch) } else { (w, h) };
            let r = self.exprs[k].eval(&vars);
            let limit = (pw.min(ph) / 2) as f64;
            // ffmpeg: the radius must satisfy 0 <= r < min(w, h) / 2.
            let ri = r.floor();
            if r.is_nan() || ri < 0.0 || (ri > 0.0 && ri >= limit) {
                return Err(Error::arg(format!(
                    "boxblur: invalid {} radius value {}, must be >= 0 and < {}",
                    names[k],
                    r.floor(),
                    limit
                )));
            }
            self.radius[k] = r as usize;
        }
        Ok(input.clone())
    }

    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let mut mask = 0u32;
        for p in 0..super::nplanes(frame.format) {
            let k = plane_kind(p);
            if self.radius[k] > 0 && self.powers[k] > 0 {
                mask |= 1 << p;
            }
        }
        let (radius, powers) = (self.radius, self.powers);
        by_depth!(frame.format, T => map_planes(&mut frame, mask, &mut self.pool, |p, w, h, src, dst| {
            let k = plane_kind(p);
            box_plane::<T>(src, dst, w, h, radius[k], powers[k]);
        }));
        out.push(frame);
        Ok(())
    }
}

#[inline(always)]
fn box_inv(r: usize) -> u32 {
    let len = (2 * r + 1) as u32;
    ((1 << 16) + len / 2) / len
}

/// One box pass over a line: window `[x-r, x+r]`, edges mirrored *including* the edge
/// sample (`-1 → 0`, `-2 → 1`), result rounded. Needs `2r + 1 <= len`.
fn blur_line<T: Sample>(src: &[T], dst: &mut [T], r: usize) {
    let len = src.len();
    debug_assert!(2 * r < len && dst.len() == len);
    let inv = box_inv(r);
    let q = |sum: u32| T::put(((sum * inv + (1 << 15)) >> 16) as i32);
    let g = |v: &T| v.get() as u32;
    let mut sum: u32 = g(&src[r]) + 2 * src[..r].iter().map(g).sum::<u32>();
    dst[0] = q(sum);
    for x in 1..=r {
        sum = sum + g(&src[r + x]) - g(&src[r - x]);
        dst[x] = q(sum);
    }
    let mid_end = len - r;
    {
        let add = &src[2 * r + 1..];
        let sub = &src[..len - 2 * r - 1];
        for ((d, a), s) in dst[r + 1..mid_end].iter_mut().zip(add).zip(sub) {
            // (delta first: keeps the loop-carried dependency to a single add)
            sum = sum.wrapping_add(g(a).wrapping_sub(g(s)));
            *d = q(sum);
        }
    }
    for x in mid_end.max(r + 1)..len {
        sum = sum + g(&src[2 * len - r - x - 1]) - g(&src[x - r - 1]);
        dst[x] = q(sum);
    }
}

/// Mirror index including the edge sample.
#[inline(always)]
fn sym(i: isize, len: usize) -> usize {
    if i < 0 {
        ((-i - 1) as usize).min(len - 1)
    } else if i as usize >= len {
        (2 * len as isize - i - 1).max(0) as usize
    } else {
        i as usize
    }
}

/// One vertical box pass over a strip (`sw` columns, contiguous rows), same semantics as
/// [`blur_line`] but vectorised across the columns.
fn blur_cols<T: Sample>(src: &[T], dst: &mut [T], sw: usize, h: usize, r: usize, sum: &mut [u32]) {
    let inv = box_inv(r);
    let row = |i: isize| {
        let y = sym(i, h);
        &src[y * sw..y * sw + sw]
    };
    sum.fill(0);
    for k in -(r as isize)..=r as isize {
        for (s, v) in sum.iter_mut().zip(row(k)) {
            *s += v.get() as u32;
        }
    }
    for y in 0..h {
        let d = &mut dst[y * sw..y * sw + sw];
        let add = row(y as isize + r as isize + 1);
        let sub = row(y as isize - r as isize);
        for (((d, s), a), b) in d.iter_mut().zip(sum.iter_mut()).zip(add).zip(sub) {
            *d = T::put(((*s * inv + (1 << 15)) >> 16) as i32);
            *s = s.wrapping_add(a.get() as u32).wrapping_sub(b.get() as u32);
        }
    }
}

fn box_plane<T: Sample>(src: &Plane, dst: &mut Plane, w: usize, h: usize, r: usize, power: usize) {
    // The radius was validated against the picture, but stay safe for odd plane sizes.
    let rh = if 2 * r < w { r } else { 0 };
    let rv = if 2 * r < h { r } else { 0 };
    // Horizontal: `power` passes per row, ping-ponging between two row buffers.
    dst.data.par_chunks_mut(dst.stride).enumerate().for_each_init(
        || (vec![T::default(); w], vec![T::default(); w]),
        |(a, b), (y, drow)| {
            let (srow, drow) = (T::line(src, y, w), T::row_mut(drow));
            if rh == 0 {
                drow.copy_from_slice(srow);
                return;
            }
            match power {
                1 => blur_line(srow, drow, rh),
                _ => {
                    blur_line(srow, a, rh);
                    for _ in 1..power - 1 {
                        blur_line(a, b, rh);
                        std::mem::swap(a, b);
                    }
                    blur_line(a, drow, rh);
                }
            }
        },
    );
    if rv == 0 {
        return;
    }
    // Vertical: column strips in parallel, `power` passes each.
    let sw = strip_width(w);
    let strips = col_strips(T::row_mut(&mut dst.data), w, w, h, sw);
    strips.into_par_iter().for_each(|(_, mut rows)| {
        let sw = rows[0].len();
        let mut a = vec![T::default(); sw * h];
        let mut b = vec![T::default(); sw * h];
        let mut sum = vec![0u32; sw];
        for (y, r) in rows.iter().enumerate() {
            a[y * sw..y * sw + sw].copy_from_slice(r);
        }
        for _ in 0..power {
            blur_cols(&a, &mut b, sw, h, rv, &mut sum);
            std::mem::swap(&mut a, &mut b);
        }
        for (y, r) in rows.iter_mut().enumerate() {
            r.copy_from_slice(&a[y * sw..y * sw + sw]);
        }
    });
}

// ---------------------------------------------------------------------------------------
// avgblur
// ---------------------------------------------------------------------------------------

const RECIP_SHIFT: u32 = 55;

struct AvgBlur {
    pool: Pool,
    size_x: usize,
    size_y: usize,
    planes: u32,
}

fn make_avgblur(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("avgblur", o, &["sizeX", "planes", "sizeY"])?;
    let size_x = common::opt_i64_range(o, &["sizeX"], 1, 1, 1024)? as usize;
    let size_y = common::opt_i64_range(o, &["sizeY"], 0, 0, 1024)? as usize;
    let planes = common::opt_i64_range(o, &["planes"], 15, 0, 15)? as u32;
    Ok(common::wrap(AvgBlur {
        pool: Pool::default(),
        size_x,
        size_y: if size_y == 0 { size_x } else { size_y },
        planes,
    }))
}

impl VideoFilter for AvgBlur {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        // Like ffmpeg, the radius is limited to half of the smallest plane (the chroma
        // planes of subsampled formats) and is then the same for every plane.
        let fmt = frame.format;
        let n = super::nplanes(fmt);
        let min_w = (0..n).map(|p| fmt.plane_width(p, frame.width)).min().unwrap_or(frame.width);
        let min_h = (0..n).map(|p| fmt.plane_height(p, frame.height)).min().unwrap_or(frame.height);
        let (sx, sy) = (self.size_x.min(min_w / 2), self.size_y.min(min_h / 2));
        if peak(fmt) > 255 {
            super::map_deep(&mut frame, self.planes, |_, w, h, src| avg_deep(src, w, h, sx.min(w / 2), sy.min(h / 2)));
            out.push(frame);
            return Ok(());
        }
        map_planes(&mut frame, self.planes, &mut self.pool, |_, w, h, src, dst| {
            avg_plane(src, dst, w, h, sx.min(w / 2), sy.min(h / 2));
        });
        out.push(frame);
        Ok(())
    }
}

/// Exact `floor(sum / area)` for a row of window sums.
fn divide_row(sums: &[u32], dst: &mut [u8], area: u32) {
    if area as u64 * 255 < (1 << 24) {
        // Sums are exactly representable in f32: estimate the quotient in floating
        // point, then correct the possible off-by-one with integer arithmetic.
        let inv = 1.0 / area as f32;
        for (d, s) in dst.iter_mut().zip(sums) {
            let q = (*s as f32 * inv) as u32;
            let q = q - (q * area > *s) as u32;
            let q = q + ((q + 1) * area <= *s) as u32;
            *d = q as u8;
        }
    } else {
        let mul: u64 = (1u64 << RECIP_SHIFT) / area as u64 + 1;
        for (d, s) in dst.iter_mut().zip(sums) {
            *d = ((*s as u64 * mul) >> RECIP_SHIFT) as u8;
        }
    }
}

/// [`avg_plane`] for more than eight bits.
fn avg_deep(src: &[u16], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u16> {
    let area = ((2 * rx + 1) * (2 * ry + 1)) as u64;
    let band = common::band_rows(h).max(2 * ry + 1);
    let mut dst = vec![0u16; w * h];
    dst.par_chunks_mut(band * w).enumerate().for_each(|(bi, out)| {
        let y0 = (bi * band) as isize;
        let srow = |i: isize| &src[clamp_idx(i, h) * w..][..w];
        let mut col = vec![0u32; w];
        for k in -(ry as isize)..=ry as isize {
            for (c, v) in col.iter_mut().zip(srow(y0 + k)) {
                *c += *v as u32;
            }
        }
        for (i, drow) in out.chunks_mut(w).enumerate() {
            let y = y0 + i as isize;
            if i > 0 {
                for ((c, a), s) in col.iter_mut().zip(srow(y + ry as isize)).zip(srow(y - ry as isize - 1)) {
                    *c = *c + *a as u32 - *s as u32;
                }
            }
            let at = |x: isize| col[clamp_idx(x, w)] as u64;
            let r = rx as isize;
            let mut sum: u64 = (-r..=r).map(at).sum();
            for (x, d) in drow.iter_mut().enumerate() {
                *d = (sum / area) as u16;
                sum = sum + at(x as isize + r + 1) - at(x as isize - r);
            }
        }
    });
    dst
}

fn avg_plane(src: &Plane, dst: &mut Plane, w: usize, h: usize, rx: usize, ry: usize) {
    if rx == 0 && ry == 0 {
        for y in 0..h {
            dst.data[y * w..y * w + w].copy_from_slice(&src.data[y * src.stride..y * src.stride + w]);
        }
        return;
    }
    let area = ((2 * rx + 1) * (2 * ry + 1)) as u32;
    let (ss, sdata) = (src.stride, &src.data);
    let band = common::band_rows(h).max(2 * ry + 1);
    dst.data.par_chunks_mut(band * w).enumerate().for_each(|(bi, out)| {
        let y0 = bi * band;
        let srow = |i: isize| {
            let y = clamp_idx(i, h);
            &sdata[y * ss..y * ss + w]
        };
        // Column sums over the vertical window (vectorised across the row), kept with
        // `rx` replicated samples on each side so that the horizontal window never
        // needs an edge case.
        let pw = w + 2 * rx;
        let mut col = vec![0u32; pw];
        let mut sums = vec![0u32; w];
        for k in -(ry as isize)..=ry as isize {
            for (c, v) in col[rx..rx + w].iter_mut().zip(srow(y0 as isize + k)) {
                *c += *v as u32;
            }
        }
        for (i, drow) in out.chunks_mut(w).enumerate() {
            let y = (y0 + i) as isize;
            if i > 0 {
                let add = srow(y + ry as isize);
                let sub = srow(y - ry as isize - 1);
                for ((c, a), s) in col[rx..rx + w].iter_mut().zip(add).zip(sub) {
                    *c = c.wrapping_add(*a as u32).wrapping_sub(*s as u32);
                }
            }
            let (first, last) = (col[rx], col[rx + w - 1]);
            col[..rx].fill(first);
            col[rx + w..].fill(last);
            // Horizontal running sum over the column sums.
            let mut s: u32 = col[..2 * rx + 1].iter().sum();
            sums[0] = s;
            let add = &col[2 * rx + 1..];
            let sub = &col[..w - 1];
            for ((d, a), b) in sums[1..].iter_mut().zip(add).zip(sub) {
                s = s.wrapping_add(a.wrapping_sub(*b));
                *d = s;
            }
            divide_row(&sums, drow, area);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn reciprocal_division_is_exact() {
        for area in [1u32, 3, 9, 15, 25, 225, 1089, 4_198_401] {
            let mul: u64 = (1u64 << RECIP_SHIFT) / area as u64 + 1;
            for q in [0u32, 1, 2, 100, 254] {
                for sum in [q * area, (q * area).saturating_add(area - 1), (q * area).saturating_sub(1)] {
                    if sum as u64 <= 255 * area as u64 {
                        assert_eq!(((sum as u64 * mul) >> RECIP_SHIFT) as u32, sum / area, "{sum}/{area}");
                    }
                }
            }
        }
    }

    #[test]
    fn divide_row_is_exact() {
        for area in [1u32, 3, 9, 15, 25, 121, 225, 1089, 65793, 65795, 4_198_401] {
            let mut sums = Vec::new();
            for q in [0u32, 1, 2, 3, 100, 127, 128, 200, 254] {
                sums.extend([
                    q * area,
                    q * area + area - 1,
                    (q * area).saturating_sub(1),
                    q * area + area / 2,
                    q * area + 1,
                ]);
            }
            sums.push(255 * area);
            let mut out = vec![0u8; sums.len()];
            divide_row(&sums, &mut out, area);
            for (s, o) in sums.iter().zip(&out) {
                assert_eq!(*o as u32, s / area, "{s}/{area}");
            }
        }
    }

    #[test]
    fn boxblur_known_values() {
        // 240 in the corner of an 8x6 gray picture, radius 1, one pass:
        // horizontal (mirrored edge): 160, 80; vertical: 107, 53 / 53, 27.
        let mut f = solid(PixelFormat::Gray8, 8, 6, &[0]);
        f.planes[0].data[0] = 240;
        let o = &run_ok("boxblur", "1:1", vec![f.clone()])[0];
        assert_eq!(&o.planes[0].data[..3], &[107, 53, 0]);
        assert_eq!(&o.planes[0].data[8..11], &[53, 27, 0]);
        let o = &run_ok("boxblur", "1:2", vec![f])[0];
        assert_eq!(&o.planes[0].data[..4], &[74, 44, 15, 0]);
        assert_eq!(&o.planes[0].data[16..20], &[15, 9, 3, 0]);
    }

    #[test]
    fn boxblur_identity_and_errors() {
        assert_identity("boxblur", "0:1", PixelFormat::Yuv420p);
        assert_identity("boxblur", "2:0", PixelFormat::Yuv444p);
        assert_identity("boxblur", "lr=0:lp=3:cr=0:ar=0", PixelFormat::Yuva420p);
        assert_timestamps("boxblur", "2:1", PixelFormat::Yuv420p);
        // Flat pictures stay flat.
        let f = solid(PixelFormat::Yuv420p, 32, 32, &[77, 100, 200]);
        assert!(same_pixels(&run_ok("boxblur", "3:2", vec![f.clone()])[0], &f));
        // Radius too large for the chroma planes (ffmpeg rejects this as well).
        assert!(run("boxblur", "10:1", clip(PixelFormat::Yuv420p, 32, 32, 1)).is_err());
        assert!(run("boxblur", "-1:1", clip(PixelFormat::Yuv420p, 32, 32, 1)).is_err());
        assert!(run("boxblur", "2:1:nosuch=1", clip(PixelFormat::Yuv420p, 32, 32, 1)).is_err());
        // Expressions.
        let a = run_ok("boxblur", "min(w\\,h)/16:1", clip(PixelFormat::Yuv420p, 64, 48, 1));
        let b = run_ok("boxblur", "3:1", clip(PixelFormat::Yuv420p, 64, 48, 1));
        assert!(same_pixels(&a[0], &b[0]));
        // Tiny pictures must not panic.
        let _ = run("boxblur", "0:1", clip(PixelFormat::Yuv420p, 2, 2, 1)).unwrap();
        let _ = run("boxblur", "1:1", clip(PixelFormat::Gray8, 5, 4, 1)).unwrap();
        assert!(run("boxblur", "1:1", clip(PixelFormat::Gray8, 3, 3, 1)).is_err());
    }

    #[test]
    fn boxblur_matches_ffmpeg_exactly() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        for args in ["2:1", "10:2", "5:3:cr=2:cp=1", "lr=1:lp=4"] {
            if let Some(db) = assert_matches_ffmpeg("boxblur", args, &format!("boxblur={args}"), &frames, 100.0) {
                assert!(db.is_infinite());
            }
        }
        let frames = clip(PixelFormat::Yuva444p, 37, 23, 1);
        assert_matches_ffmpeg("boxblur", "3:2:ar=5:ap=1", "boxblur=3:2:ar=5:ap=1", &frames, 100.0);
    }

    #[test]
    fn avgblur_known_values() {
        let mut f = solid(PixelFormat::Gray8, 8, 6, &[0]);
        f.planes[0].data[0] = 240;
        // Replicated edges: the corner counts 4 of 9 times; the division truncates.
        let o = &run_ok("avgblur", "1", vec![f.clone()])[0];
        assert_eq!(&o.planes[0].data[..3], &[106, 53, 0]);
        assert_eq!(&o.planes[0].data[8..11], &[53, 26, 0]);
        let o = &run_ok("avgblur", "1:sizeY=2", vec![f])[0];
        assert_eq!(&o.planes[0].data[..2], &[96, 48]);
        assert_eq!(&o.planes[0].data[16..18], &[32, 16]);
        assert_identity("avgblur", "3:planes=0", PixelFormat::Yuv420p);
        assert_timestamps("avgblur", "2", PixelFormat::Yuv420p);
        let _ = run_ok("avgblur", "5", clip(PixelFormat::Yuv420p, 2, 2, 1));
        let _ = run_ok("avgblur", "1024", clip(PixelFormat::Gray8, 7, 1, 1));
        assert!(run("avgblur", "0", clip(PixelFormat::Gray8, 8, 8, 1)).is_err());
    }

    #[test]
    fn avgblur_matches_ffmpeg_exactly() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        for args in ["1", "3:sizeY=7", "9:planes=5", "100"] {
            if let Some(db) = assert_matches_ffmpeg("avgblur", args, &format!("avgblur={args}"), &frames, 100.0) {
                assert!(db.is_infinite());
            }
        }
    }
}
