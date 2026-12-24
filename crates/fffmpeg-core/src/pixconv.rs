//! Pixel format conversion (the "swscale" of FFFmpeg, without the scaling).
//!
//! Hot paths (8-bit planar YUV ⇄ packed RGB, NV12 ⇄ YUV420P, RGB channel shuffles)
//! are fixed-point and row-parallel. Everything else goes through a generic
//! floating point path that supports every [`PixelFormat`].
use crate::error::{Error, Result};
use crate::frame::{Plane, VideoFrame};
use crate::pixfmt::{ColorInfo, ColorMatrix, ColorRange, PixelFormat, PixelKind};
use rayon::prelude::*;

/// Below this many pixels the conversion runs on the calling thread.
const PAR_THRESHOLD: usize = 256 * 256;

/// Byte offsets of (R, G, B, A) inside a packed 8-bit RGB pixel and the pixel size.
pub fn rgb8_layout(fmt: PixelFormat) -> Option<(usize, usize, usize, Option<usize>, usize)> {
    Some(match fmt {
        PixelFormat::Rgb24 => (0, 1, 2, None, 3),
        PixelFormat::Bgr24 => (2, 1, 0, None, 3),
        PixelFormat::Rgba => (0, 1, 2, Some(3), 4),
        PixelFormat::Bgra => (2, 1, 0, Some(3), 4),
        PixelFormat::Argb => (1, 2, 3, Some(0), 4),
        PixelFormat::Abgr => (3, 2, 1, Some(0), 4),
        _ => return None,
    })
}

fn is_planar_yuv8(fmt: PixelFormat) -> bool {
    let d = fmt.desc();
    d.kind == PixelKind::PlanarYuv && d.depth == 8 && !d.alpha
}

/// Resolve the colour description of the destination.
fn resolve_dst_color(src: &VideoFrame, dst_fmt: PixelFormat, requested: ColorInfo) -> ColorInfo {
    let mut c = requested;
    if c.primaries == 2 {
        c.primaries = src.color.primaries;
    }
    if c.transfer == 2 {
        c.transfer = src.color.transfer;
    }
    if dst_fmt.is_yuv() {
        if c.range == ColorRange::Unspecified {
            c.range = if src.format.is_yuv() { src.color.range } else { ColorRange::Limited };
        }
        if c.matrix == ColorMatrix::Unspecified && src.format.is_yuv() {
            c.matrix = src.color.matrix;
        }
    } else {
        c.range = ColorRange::Full;
        c.matrix = ColorMatrix::Unspecified;
    }
    c
}

/// Convert `src` to `dst_fmt`, keeping the source colorimetry where it applies
/// (RGB → YUV produces limited range BT.601, like ffmpeg's default).
pub fn convert(src: &VideoFrame, dst_fmt: PixelFormat) -> Result<VideoFrame> {
    convert_with(src, dst_fmt, ColorInfo::UNSPECIFIED)
}

/// Convert `src` to `dst_fmt` with an explicit destination range / matrix
/// (`Unspecified` fields are inherited).
pub fn convert_with(src: &VideoFrame, dst_fmt: PixelFormat, dst_color: ColorInfo) -> Result<VideoFrame> {
    if src.width == 0 || src.height == 0 {
        return Err(Error::invalid("cannot convert an empty picture"));
    }
    let color = resolve_dst_color(src, dst_fmt, dst_color);
    let same_color = !dst_fmt.is_yuv()
        || !src.format.is_yuv()
        || (src.color.is_full() == color.is_full() && src.color.matrix.coefficients() == color.matrix.coefficients());
    if src.format == dst_fmt && same_color {
        let mut out = src.clone();
        out.color = color;
        return Ok(out);
    }
    let mut dst = VideoFrame::new(dst_fmt, src.width, src.height);
    dst.copy_props(src);
    dst.color = color;

    let done = if is_planar_yuv8(src.format) && rgb8_layout(dst_fmt).is_some() {
        yuv8_to_rgb8(src, &mut dst);
        true
    } else if rgb8_layout(src.format).is_some() && is_planar_yuv8(dst_fmt) {
        rgb8_to_yuv8(src, &mut dst);
        true
    } else if rgb8_layout(src.format).is_some() && rgb8_layout(dst_fmt).is_some() {
        rgb8_shuffle(src, &mut dst);
        true
    } else if same_color {
        match (src.format, dst_fmt) {
            (PixelFormat::Nv12, PixelFormat::Yuv420p) | (PixelFormat::Nv21, PixelFormat::Yuv420p) => {
                nv_to_yuv420p(src, &mut dst);
                true
            }
            (PixelFormat::Yuv420p, PixelFormat::Nv12) | (PixelFormat::Yuv420p, PixelFormat::Nv21) => {
                yuv420p_to_nv(src, &mut dst);
                true
            }
            (s, PixelFormat::Gray8) if is_planar_yuv8(s) && src.color.is_full() => {
                copy_plane(&src.planes[0], &mut dst.planes[0], src.width, src.height);
                true
            }
            _ => false,
        }
    } else {
        false
    };
    if !done {
        let inter = unpack(src)?;
        pack(inter, &mut dst)?;
    }
    Ok(dst)
}

fn copy_plane(src: &Plane, dst: &mut Plane, row_bytes: usize, rows: usize) {
    for y in 0..rows {
        dst.data[y * dst.stride..y * dst.stride + row_bytes]
            .copy_from_slice(&src.data[y * src.stride..y * src.stride + row_bytes]);
    }
}

fn for_rows<F>(data: &mut [u8], stride: usize, pixels: usize, f: F)
where
    F: Fn(usize, &mut [u8]) + Sync + Send,
{
    if pixels >= PAR_THRESHOLD {
        data.par_chunks_mut(stride).enumerate().for_each(|(y, row)| f(y, row));
    } else {
        data.chunks_mut(stride).enumerate().for_each(|(y, row)| f(y, row));
    }
}

#[inline(always)]
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Fixed point (14 bit) YUV → RGB coefficients.
struct Yuv2Rgb {
    yoff: i32,
    yk: i32,
    rv: i32,
    gu: i32,
    gv: i32,
    bu: i32,
}

impl Yuv2Rgb {
    fn new(color: &ColorInfo) -> Yuv2Rgb {
        let (kr, kb) = color.matrix.coefficients();
        let kg = 1.0 - kr - kb;
        let (ys, cs, yoff): (f64, f64, i32) =
            if color.is_full() { (1.0, 1.0, 0) } else { (255.0 / 219.0, 255.0 / 224.0, 16) };
        let s: f64 = 16384.0;
        Yuv2Rgb {
            yoff,
            yk: (ys * s).round() as i32,
            rv: (cs * 2.0 * (1.0 - kr) * s).round() as i32,
            gu: (cs * 2.0 * (1.0 - kb) * kb / kg * s).round() as i32,
            gv: (cs * 2.0 * (1.0 - kr) * kr / kg * s).round() as i32,
            bu: (cs * 2.0 * (1.0 - kb) * s).round() as i32,
        }
    }
    #[inline(always)]
    fn rgb(&self, y: u8, u: u8, v: u8) -> (u8, u8, u8) {
        let c = (y as i32 - self.yoff) * self.yk + 8192;
        let d = u as i32 - 128;
        let e = v as i32 - 128;
        (clip8((c + self.rv * e) >> 14), clip8((c - self.gu * d - self.gv * e) >> 14), clip8((c + self.bu * d) >> 14))
    }
}

fn yuv8_to_rgb8(src: &VideoFrame, dst: &mut VideoFrame) {
    let k = Yuv2Rgb::new(&src.color);
    let d = src.format.desc();
    let (cw, ch) = (d.log2_cw as usize, d.log2_ch as usize);
    let (ro, go, bo, ao, bpp) = rgb8_layout(dst.format).unwrap();
    let w = src.width;
    let (yp, up, vp) = (&src.planes[0], &src.planes[1], &src.planes[2]);
    let stride = dst.planes[0].stride;
    for_rows(&mut dst.planes[0].data, stride, w * src.height, |y, row| {
        let yrow = &yp.data[y * yp.stride..y * yp.stride + w];
        let cy = y >> ch;
        let urow = &up.data[cy * up.stride..];
        let vrow = &vp.data[cy * vp.stride..];
        for (x, px) in row[..w * bpp].chunks_exact_mut(bpp).enumerate() {
            let cx = x >> cw;
            let (r, g, b) = k.rgb(yrow[x], urow[cx], vrow[cx]);
            px[ro] = r;
            px[go] = g;
            px[bo] = b;
            if let Some(a) = ao {
                px[a] = 255;
            }
        }
    });
}

/// Fixed point (15 bit) RGB → YUV coefficients.
struct Rgb2Yuv {
    yoff: i32,
    yr: i32,
    yg: i32,
    yb: i32,
    ur: i32,
    ug: i32,
    ub: i32,
    vr: i32,
    vg: i32,
    vb: i32,
}

impl Rgb2Yuv {
    fn new(color: &ColorInfo) -> Rgb2Yuv {
        let (kr, kb) = color.matrix.coefficients();
        let kg = 1.0 - kr - kb;
        let (ys, cs, yoff) = if color.is_full() { (1.0, 1.0, 0) } else { (219.0 / 255.0, 224.0 / 255.0, 16) };
        let s = 32768.0;
        let f = |v: f64| (v * s).round() as i32;
        Rgb2Yuv {
            yoff,
            yr: f(kr * ys),
            yg: f(kg * ys),
            yb: f(kb * ys),
            ur: f(-kr / (2.0 * (1.0 - kb)) * cs),
            ug: f(-kg / (2.0 * (1.0 - kb)) * cs),
            ub: f(0.5 * cs),
            vr: f(0.5 * cs),
            vg: f(-kg / (2.0 * (1.0 - kr)) * cs),
            vb: f(-kb / (2.0 * (1.0 - kr)) * cs),
        }
    }
    #[inline(always)]
    fn y(&self, r: i32, g: i32, b: i32) -> u8 {
        clip8(((self.yr * r + self.yg * g + self.yb * b + 16384) >> 15) + self.yoff)
    }
    #[inline(always)]
    fn uv(&self, r: i32, g: i32, b: i32) -> (u8, u8) {
        (
            clip8(((self.ur * r + self.ug * g + self.ub * b + 16384) >> 15) + 128),
            clip8(((self.vr * r + self.vg * g + self.vb * b + 16384) >> 15) + 128),
        )
    }
}

fn rgb8_to_yuv8(src: &VideoFrame, dst: &mut VideoFrame) {
    let k = Rgb2Yuv::new(&dst.color);
    let d = dst.format.desc();
    let (cw, ch) = (d.log2_cw as usize, d.log2_ch as usize);
    let (ro, go, bo, _, bpp) = rgb8_layout(src.format).unwrap();
    let (w, h) = (src.width, src.height);
    let sp = &src.planes[0];
    let bw = 1usize << cw;
    let bh = 1usize << ch;
    let cwidth = dst.format.plane_width(1, w);
    let (ystride, ustride, vstride) = (dst.planes[0].stride, dst.planes[1].stride, dst.planes[2].stride);
    let mut it = dst.planes.iter_mut();
    let (py, pu, pv) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());

    let work = |(cy, ((yrows, urow), vrow)): (usize, ((&mut [u8], &mut [u8]), &mut [u8]))| {
        let y0 = cy * bh;
        let nrows = yrows.len() / ystride;
        // luma
        for r in 0..nrows {
            let srow = &sp.data[(y0 + r) * sp.stride..(y0 + r) * sp.stride + w * bpp];
            let yrow = &mut yrows[r * ystride..r * ystride + w];
            for (px, yo) in srow.chunks_exact(bpp).zip(yrow.iter_mut()) {
                *yo = k.y(px[ro] as i32, px[go] as i32, px[bo] as i32);
            }
        }
        // chroma: average the covered block
        for cx in 0..cwidth {
            let x0 = cx * bw;
            let x1 = (x0 + bw).min(w);
            let (mut sr, mut sg, mut sb, mut n) = (0i32, 0i32, 0i32, 0i32);
            for r in 0..nrows.min(bh) {
                let base = (y0 + r) * sp.stride;
                for x in x0..x1 {
                    let px = &sp.data[base + x * bpp..base + x * bpp + bpp];
                    sr += px[ro] as i32;
                    sg += px[go] as i32;
                    sb += px[bo] as i32;
                    n += 1;
                }
            }
            let half = n / 2;
            let (u, v) = k.uv((sr + half) / n, (sg + half) / n, (sb + half) / n);
            urow[cx] = u;
            vrow[cx] = v;
        }
    };
    let ychunk = ystride * bh;
    if w * h >= PAR_THRESHOLD {
        py.data
            .par_chunks_mut(ychunk)
            .zip(pu.data.par_chunks_mut(ustride))
            .zip(pv.data.par_chunks_mut(vstride))
            .enumerate()
            .for_each(work);
    } else {
        py.data
            .chunks_mut(ychunk)
            .zip(pu.data.chunks_mut(ustride))
            .zip(pv.data.chunks_mut(vstride))
            .enumerate()
            .for_each(work);
    }
}

fn rgb8_shuffle(src: &VideoFrame, dst: &mut VideoFrame) {
    let (sr, sg, sb, sa, sbpp) = rgb8_layout(src.format).unwrap();
    let (dr, dg, db, da, dbpp) = rgb8_layout(dst.format).unwrap();
    let w = src.width;
    let sp = &src.planes[0];
    let stride = dst.planes[0].stride;
    for_rows(&mut dst.planes[0].data, stride, w * src.height, |y, row| {
        let srow = &sp.data[y * sp.stride..y * sp.stride + w * sbpp];
        for (s, d) in srow.chunks_exact(sbpp).zip(row.chunks_exact_mut(dbpp)) {
            d[dr] = s[sr];
            d[dg] = s[sg];
            d[db] = s[sb];
            if let Some(a) = da {
                d[a] = match sa {
                    Some(i) => s[i],
                    None => 255,
                };
            }
        }
    });
}

fn nv_to_yuv420p(src: &VideoFrame, dst: &mut VideoFrame) {
    let (w, h) = (src.width, src.height);
    copy_plane(&src.planes[0], &mut dst.planes[0], w, h);
    let (cw, chh) = ((w + 1) / 2, (h + 1) / 2);
    let swap = src.format == PixelFormat::Nv21;
    let sp = &src.planes[1];
    let (us, vs) = (dst.planes[1].stride, dst.planes[2].stride);
    let (a, b) = dst.planes.split_at_mut(2);
    let (pu, pv) = (&mut a[1], &mut b[0]);
    for y in 0..chh {
        let srow = &sp.data[y * sp.stride..y * sp.stride + cw * 2];
        let urow = &mut pu.data[y * us..y * us + cw];
        let vrow = &mut pv.data[y * vs..y * vs + cw];
        for x in 0..cw {
            let (c0, c1) = (srow[2 * x], srow[2 * x + 1]);
            if swap {
                urow[x] = c1;
                vrow[x] = c0;
            } else {
                urow[x] = c0;
                vrow[x] = c1;
            }
        }
    }
}

fn yuv420p_to_nv(src: &VideoFrame, dst: &mut VideoFrame) {
    let (w, h) = (src.width, src.height);
    copy_plane(&src.planes[0], &mut dst.planes[0], w, h);
    let (cw, chh) = ((w + 1) / 2, (h + 1) / 2);
    let swap = dst.format == PixelFormat::Nv21;
    let (pu, pv) = (&src.planes[1], &src.planes[2]);
    let dp = &mut dst.planes[1];
    for y in 0..chh {
        let urow = &pu.data[y * pu.stride..y * pu.stride + cw];
        let vrow = &pv.data[y * pv.stride..y * pv.stride + cw];
        let drow = &mut dp.data[y * dp.stride..y * dp.stride + cw * 2];
        for x in 0..cw {
            if swap {
                drow[2 * x] = vrow[x];
                drow[2 * x + 1] = urow[x];
            } else {
                drow[2 * x] = urow[x];
                drow[2 * x + 1] = vrow[x];
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// Generic path
// ---------------------------------------------------------------------------------

/// Full resolution floating point picture.
/// YUV: `c[0]` luma 0..1, `c[1]`/`c[2]` chroma -0.5..0.5. RGB: 0..1 each.
struct Inter {
    w: usize,
    h: usize,
    c: [Vec<f32>; 3],
    a: Option<Vec<f32>>,
    yuv: bool,
    matrix: ColorMatrix,
}

#[inline(always)]
fn rd(data: &[u8], idx: usize, wide: bool) -> f32 {
    if wide {
        u16::from_le_bytes([data[2 * idx], data[2 * idx + 1]]) as f32
    } else {
        data[idx] as f32
    }
}

fn unpack(src: &VideoFrame) -> Result<Inter> {
    let (w, h) = (src.width, src.height);
    let d = src.format.desc();
    let n = w * h;
    let mut it = Inter {
        w,
        h,
        c: [vec![0f32; n], vec![0f32; n], vec![0f32; n]],
        a: if d.alpha { Some(vec![1f32; n]) } else { None },
        yuv: src.format.is_yuv() || src.format.is_gray(),
        matrix: src.color.matrix,
    };
    let depth = d.depth as u32;
    let maxv = ((1u32 << depth) - 1) as f32;
    let full = src.color.is_full();
    let sh = depth.saturating_sub(8);
    let (yoff, yrange, crange) =
        if full { (0.0, maxv, maxv) } else { ((16u32 << sh) as f32, (219u32 << sh) as f32, (224u32 << sh) as f32) };
    let cmid = (1u32 << (depth.max(1) - 1)) as f32;
    let wide = depth > 8;
    for (i, p) in src.planes.iter().enumerate() {
        let need = src.format.plane_row_bytes(i, w);
        let rows = src.format.plane_height(i, h);
        if p.stride < need || p.data.len() < p.stride * rows.saturating_sub(1) + need {
            return Err(Error::invalid("video frame plane is too small for its format"));
        }
    }
    match d.kind {
        PixelKind::PlanarYuv => {
            let (cw, ch) = (d.log2_cw as usize, d.log2_ch as usize);
            let (py, pu, pv) = (&src.planes[0], &src.planes[1], &src.planes[2]);
            for y in 0..h {
                let yr = &py.data[y * py.stride..];
                let ur = &pu.data[(y >> ch) * pu.stride..];
                let vr = &pv.data[(y >> ch) * pv.stride..];
                let o = y * w;
                for x in 0..w {
                    it.c[0][o + x] = (rd(yr, x, wide) - yoff) / yrange;
                    it.c[1][o + x] = (rd(ur, x >> cw, wide) - cmid) / crange;
                    it.c[2][o + x] = (rd(vr, x >> cw, wide) - cmid) / crange;
                }
                if let Some(a) = &mut it.a {
                    let ar = &src.planes[3].data[y * src.planes[3].stride..];
                    for x in 0..w {
                        a[o + x] = rd(ar, x, wide) / maxv;
                    }
                }
            }
        }
        PixelKind::SemiPlanarYuv => {
            let (py, pc) = (&src.planes[0], &src.planes[1]);
            let p010 = src.format == PixelFormat::P010le;
            let (ui, vi) = if src.format == PixelFormat::Nv21 { (1, 0) } else { (0, 1) };
            let div = if p010 { 64.0 } else { 1.0 };
            for y in 0..h {
                let yr = &py.data[y * py.stride..];
                let cr = &pc.data[(y >> 1) * pc.stride..];
                let o = y * w;
                for x in 0..w {
                    let cx = (x >> 1) * 2;
                    it.c[0][o + x] = (rd(yr, x, wide) / div - yoff) / yrange;
                    it.c[1][o + x] = (rd(cr, cx + ui, wide) / div - cmid) / crange;
                    it.c[2][o + x] = (rd(cr, cx + vi, wide) / div - cmid) / crange;
                }
            }
        }
        PixelKind::PackedYuv => {
            let p = &src.planes[0];
            let (yo, uo, vo) = if src.format == PixelFormat::Yuyv422 { (0, 1, 3) } else { (1, 0, 2) };
            for y in 0..h {
                let r = &p.data[y * p.stride..];
                let o = y * w;
                for x in 0..w {
                    let b = (x >> 1) * 4;
                    it.c[0][o + x] = (r[x * 2 + yo] as f32 - yoff) / yrange;
                    it.c[1][o + x] = (r[b + uo] as f32 - cmid) / crange;
                    it.c[2][o + x] = (r[b + vo] as f32 - cmid) / crange;
                }
            }
        }
        PixelKind::Gray => {
            let p = &src.planes[0];
            for y in 0..h {
                let r = &p.data[y * p.stride..];
                let o = y * w;
                for x in 0..w {
                    match src.format {
                        PixelFormat::Gray16le => it.c[0][o + x] = rd(r, x, true) / 65535.0,
                        PixelFormat::Ya8 => {
                            it.c[0][o + x] = r[2 * x] as f32 / 255.0;
                            it.a.as_mut().unwrap()[o + x] = r[2 * x + 1] as f32 / 255.0;
                        }
                        _ => it.c[0][o + x] = r[x] as f32 / 255.0,
                    }
                }
            }
        }
        PixelKind::Mono => {
            let p = &src.planes[0];
            let white_is_zero = src.format == PixelFormat::MonoWhite;
            for y in 0..h {
                let r = &p.data[y * p.stride..];
                for x in 0..w {
                    let bit = (r[x >> 3] >> (7 - (x & 7))) & 1 == 1;
                    it.c[0][y * w + x] = if bit != white_is_zero { 1.0 } else { 0.0 };
                }
            }
        }
        PixelKind::PackedRgb => {
            let p = &src.planes[0];
            if let Some((ro, go, bo, ao, bpp)) = rgb8_layout(src.format) {
                for y in 0..h {
                    let r = &p.data[y * p.stride..];
                    let o = y * w;
                    for x in 0..w {
                        let px = &r[x * bpp..x * bpp + bpp];
                        it.c[0][o + x] = px[ro] as f32 / 255.0;
                        it.c[1][o + x] = px[go] as f32 / 255.0;
                        it.c[2][o + x] = px[bo] as f32 / 255.0;
                        if let (Some(ai), Some(a)) = (ao, it.a.as_mut()) {
                            a[o + x] = px[ai] as f32 / 255.0;
                        }
                    }
                }
            } else {
                let comps = d.components as usize;
                for y in 0..h {
                    let r = &p.data[y * p.stride..];
                    let o = y * w;
                    for x in 0..w {
                        for c in 0..3 {
                            it.c[c][o + x] = rd(r, x * comps + c, true) / 65535.0;
                        }
                        if let Some(a) = it.a.as_mut() {
                            a[o + x] = rd(r, x * comps + 3, true) / 65535.0;
                        }
                    }
                }
            }
        }
        PixelKind::PlanarRgb => {
            // plane order G, B, R, A
            let map = [2usize, 0, 1];
            for (c, &pi) in map.iter().enumerate() {
                let p = &src.planes[pi];
                for y in 0..h {
                    let r = &p.data[y * p.stride..];
                    for x in 0..w {
                        it.c[c][y * w + x] = r[x] as f32 / 255.0;
                    }
                }
            }
            if let Some(a) = it.a.as_mut() {
                let p = &src.planes[3];
                for y in 0..h {
                    for x in 0..w {
                        a[y * w + x] = p.data[y * p.stride + x] as f32 / 255.0;
                    }
                }
            }
        }
        PixelKind::Palette => {
            let (p, pal) = (&src.planes[0], &src.planes[1].data);
            for y in 0..h {
                let r = &p.data[y * p.stride..];
                let o = y * w;
                for x in 0..w {
                    let e = r[x] as usize * 4;
                    it.c[2][o + x] = pal[e] as f32 / 255.0;
                    it.c[1][o + x] = pal[e + 1] as f32 / 255.0;
                    it.c[0][o + x] = pal[e + 2] as f32 / 255.0;
                    it.a.as_mut().unwrap()[o + x] = pal[e + 3] as f32 / 255.0;
                }
            }
        }
    }
    Ok(it)
}

fn to_rgb(it: &mut Inter) {
    if !it.yuv {
        return;
    }
    let (kr, kb) = it.matrix.coefficients();
    let kg = 1.0 - kr - kb;
    let (rv, bu) = ((2.0 * (1.0 - kr)) as f32, (2.0 * (1.0 - kb)) as f32);
    let (gu, gv) = ((2.0 * (1.0 - kb) * kb / kg) as f32, (2.0 * (1.0 - kr) * kr / kg) as f32);
    let [c0, c1, c2] = &mut it.c;
    for ((y, u), v) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()) {
        let (yy, uu, vv) = (*y, *u, *v);
        *y = yy + rv * vv;
        *u = yy - gu * uu - gv * vv;
        *v = yy + bu * uu;
    }
    it.yuv = false;
}

fn to_yuv(it: &mut Inter, matrix: ColorMatrix) {
    if it.yuv {
        if it.matrix.coefficients() == matrix.coefficients() {
            return;
        }
        to_rgb(it);
    }
    let (kr, kb) = matrix.coefficients();
    let (kr, kb) = (kr as f32, kb as f32);
    let kg = 1.0 - kr - kb;
    let [c0, c1, c2] = &mut it.c;
    for ((r, g), b) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()) {
        let (rr, gg, bb) = (*r, *g, *b);
        let y = kr * rr + kg * gg + kb * bb;
        *r = y;
        *g = (bb - y) / (2.0 * (1.0 - kb));
        *b = (rr - y) / (2.0 * (1.0 - kr));
    }
    it.yuv = true;
    it.matrix = matrix;
}

#[inline(always)]
fn wr(data: &mut [u8], idx: usize, wide: bool, v: f32, max: f32) {
    let q = (v + 0.5).clamp(0.0, max) as u32;
    if wide {
        data[2 * idx..2 * idx + 2].copy_from_slice(&(q as u16).to_le_bytes());
    } else {
        data[idx] = q as u8;
    }
}

/// Average of a `bw` x `bh` block starting at (x0, y0), clipped to the picture.
#[inline]
fn block_avg(src: &[f32], w: usize, h: usize, x0: usize, y0: usize, bw: usize, bh: usize) -> f32 {
    if bw == 1 && bh == 1 {
        return src[y0 * w + x0];
    }
    let (x1, y1) = ((x0 + bw).min(w), (y0 + bh).min(h));
    let mut s = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            s += src[y * w + x];
        }
    }
    s / ((x1 - x0) * (y1 - y0)) as f32
}

fn pack(mut it: Inter, dst: &mut VideoFrame) -> Result<()> {
    let (w, h) = (it.w, it.h);
    let fmt = dst.format;
    let d = fmt.desc();
    let depth = d.depth as u32;
    let maxv = ((1u32 << depth) - 1) as f32;
    let wide = depth > 8;
    if fmt.is_yuv() || fmt.is_gray() {
        to_yuv(&mut it, dst.color.matrix);
    } else {
        to_rgb(&mut it);
    }
    let full = dst.color.is_full();
    let sh = depth.saturating_sub(8);
    let (yoff, yrange, crange) =
        if full { (0.0, maxv, maxv) } else { ((16u32 << sh) as f32, (219u32 << sh) as f32, (224u32 << sh) as f32) };
    let cmid = (1u32 << (depth.max(1) - 1)) as f32;
    let alpha = |it: &Inter, i: usize| it.a.as_ref().map_or(1.0, |a| a[i]);
    match d.kind {
        PixelKind::PlanarYuv => {
            let (cw, ch) = (d.log2_cw as usize, d.log2_ch as usize);
            let (pw, ph) = (fmt.plane_width(1, w), fmt.plane_height(1, h));
            for y in 0..h {
                let s = dst.planes[0].stride;
                let row = &mut dst.planes[0].data[y * s..(y + 1) * s];
                for x in 0..w {
                    wr(row, x, wide, it.c[0][y * w + x] * yrange + yoff, maxv);
                }
            }
            for c in 1..3 {
                let s = dst.planes[c].stride;
                for y in 0..ph {
                    let row = &mut dst.planes[c].data[y * s..(y + 1) * s];
                    for x in 0..pw {
                        let v = block_avg(&it.c[c], w, h, x << cw, y << ch, 1 << cw, 1 << ch);
                        wr(row, x, wide, v * crange + cmid, maxv);
                    }
                }
            }
            if d.alpha {
                let s = dst.planes[3].stride;
                for y in 0..h {
                    let row = &mut dst.planes[3].data[y * s..(y + 1) * s];
                    for x in 0..w {
                        wr(row, x, wide, alpha(&it, y * w + x) * maxv, maxv);
                    }
                }
            }
        }
        PixelKind::SemiPlanarYuv => {
            let p010 = fmt == PixelFormat::P010le;
            let mul = if p010 { 64.0 } else { 1.0 };
            let (ui, vi) = if fmt == PixelFormat::Nv21 { (1, 0) } else { (0, 1) };
            let s = dst.planes[0].stride;
            for y in 0..h {
                let row = &mut dst.planes[0].data[y * s..(y + 1) * s];
                for x in 0..w {
                    wr(row, x, wide, (it.c[0][y * w + x] * yrange + yoff) * mul, maxv * mul);
                }
            }
            let s = dst.planes[1].stride;
            for y in 0..(h + 1) / 2 {
                let row = &mut dst.planes[1].data[y * s..(y + 1) * s];
                for x in 0..(w + 1) / 2 {
                    let u = block_avg(&it.c[1], w, h, x * 2, y * 2, 2, 2);
                    let v = block_avg(&it.c[2], w, h, x * 2, y * 2, 2, 2);
                    wr(row, 2 * x + ui, wide, (u * crange + cmid) * mul, maxv * mul);
                    wr(row, 2 * x + vi, wide, (v * crange + cmid) * mul, maxv * mul);
                }
            }
        }
        PixelKind::PackedYuv => {
            let (yo, uo, vo) = if fmt == PixelFormat::Yuyv422 { (0, 1, 3) } else { (1, 0, 2) };
            let s = dst.planes[0].stride;
            for y in 0..h {
                let row = &mut dst.planes[0].data[y * s..(y + 1) * s];
                for x in 0..w {
                    wr(row, x * 2 + yo, false, it.c[0][y * w + x] * yrange + yoff, 255.0);
                }
                if w % 2 == 1 {
                    // duplicate the last luma sample into the padding slot
                    let v = it.c[0][y * w + w - 1] * yrange + yoff;
                    wr(row, w * 2 + yo, false, v, 255.0);
                }
                for x in 0..(w + 1) / 2 {
                    let u = block_avg(&it.c[1], w, h, x * 2, y, 2, 1);
                    let v = block_avg(&it.c[2], w, h, x * 2, y, 2, 1);
                    wr(row, x * 4 + uo, false, u * crange + cmid, 255.0);
                    wr(row, x * 4 + vo, false, v * crange + cmid, 255.0);
                }
            }
        }
        PixelKind::Gray => {
            let s = dst.planes[0].stride;
            for y in 0..h {
                let row = &mut dst.planes[0].data[y * s..(y + 1) * s];
                for x in 0..w {
                    let v = it.c[0][y * w + x];
                    match fmt {
                        PixelFormat::Gray16le => wr(row, x, true, v * 65535.0, 65535.0),
                        PixelFormat::Ya8 => {
                            wr(row, 2 * x, false, v * 255.0, 255.0);
                            wr(row, 2 * x + 1, false, alpha(&it, y * w + x) * 255.0, 255.0);
                        }
                        _ => wr(row, x, false, v * 255.0, 255.0),
                    }
                }
            }
        }
        PixelKind::Mono => {
            let white_is_zero = fmt == PixelFormat::MonoWhite;
            let s = dst.planes[0].stride;
            dst.planes[0].data.fill(0);
            for y in 0..h {
                let row = &mut dst.planes[0].data[y * s..(y + 1) * s];
                for x in 0..w {
                    let on = it.c[0][y * w + x] >= 0.5;
                    if on != white_is_zero {
                        row[x >> 3] |= 0x80 >> (x & 7);
                    }
                }
            }
        }
        PixelKind::PackedRgb => {
            let s = dst.planes[0].stride;
            if let Some((ro, go, bo, ao, bpp)) = rgb8_layout(fmt) {
                for y in 0..h {
                    let row = &mut dst.planes[0].data[y * s..(y + 1) * s];
                    for x in 0..w {
                        let i = y * w + x;
                        wr(row, x * bpp + ro, false, it.c[0][i] * 255.0, 255.0);
                        wr(row, x * bpp + go, false, it.c[1][i] * 255.0, 255.0);
                        wr(row, x * bpp + bo, false, it.c[2][i] * 255.0, 255.0);
                        if let Some(a) = ao {
                            wr(row, x * bpp + a, false, alpha(&it, i) * 255.0, 255.0);
                        }
                    }
                }
            } else {
                let comps = d.components as usize;
                for y in 0..h {
                    let row = &mut dst.planes[0].data[y * s..(y + 1) * s];
                    for x in 0..w {
                        let i = y * w + x;
                        for c in 0..3 {
                            wr(row, x * comps + c, true, it.c[c][i] * 65535.0, 65535.0);
                        }
                        if comps == 4 {
                            wr(row, x * comps + 3, true, alpha(&it, i) * 65535.0, 65535.0);
                        }
                    }
                }
            }
        }
        PixelKind::PlanarRgb => {
            let map = [2usize, 0, 1];
            for (c, &pi) in map.iter().enumerate() {
                let s = dst.planes[pi].stride;
                for y in 0..h {
                    let row = &mut dst.planes[pi].data[y * s..(y + 1) * s];
                    for x in 0..w {
                        wr(row, x, false, it.c[c][y * w + x] * 255.0, 255.0);
                    }
                }
            }
            if d.alpha {
                let s = dst.planes[3].stride;
                for y in 0..h {
                    let row = &mut dst.planes[3].data[y * s..(y + 1) * s];
                    for x in 0..w {
                        wr(row, x, false, alpha(&it, y * w + x) * 255.0, 255.0);
                    }
                }
            }
        }
        PixelKind::Palette => {
            // Fixed 6x6x6 colour cube + grays. (The `palettegen`/`paletteuse` filters do better.)
            let pal = &mut dst.planes[1].data;
            for i in 0..216usize {
                let (r, g, b) = (i / 36, (i / 6) % 6, i % 6);
                pal[i * 4] = (b * 51) as u8;
                pal[i * 4 + 1] = (g * 51) as u8;
                pal[i * 4 + 2] = (r * 51) as u8;
                pal[i * 4 + 3] = 255;
            }
            for i in 216..256usize {
                let v = ((i - 216) * 255 / 39) as u8;
                pal[i * 4..i * 4 + 4].copy_from_slice(&[v, v, v, 255]);
            }
            let s = dst.planes[0].stride;
            for y in 0..h {
                let row = &mut dst.planes[0].data[y * s..(y + 1) * s];
                for x in 0..w {
                    let i = y * w + x;
                    let q = |v: f32| ((v.clamp(0.0, 1.0) * 5.0) + 0.5) as usize;
                    row[x] = (q(it.c[0][i]) * 36 + q(it.c[1][i]) * 6 + q(it.c[2][i])) as u8;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(fmt: PixelFormat, w: usize, h: usize) -> VideoFrame {
        let mut f = VideoFrame::new(PixelFormat::Rgb24, w, h);
        for y in 0..h {
            for x in 0..w {
                let p = &mut f.planes[0].data[(y * w + x) * 3..(y * w + x) * 3 + 3];
                p[0] = (x * 255 / w.max(1)) as u8;
                p[1] = (y * 255 / h.max(1)) as u8;
                p[2] = ((x + y) * 255 / (w + h)) as u8;
            }
        }
        convert(&f, fmt).unwrap()
    }

    fn max_diff(a: &VideoFrame, b: &VideoFrame) -> i32 {
        a.planes[0].data.iter().zip(&b.planes[0].data).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap()
    }

    #[test]
    fn every_format_roundtrips_through_rgb() {
        let (w, h) = (33, 17);
        let reference = gradient(PixelFormat::Rgb24, w, h);
        for &fmt in PixelFormat::ALL {
            let f = gradient(fmt, w, h);
            assert_eq!(f.format, fmt);
            for (i, p) in f.planes.iter().enumerate() {
                assert_eq!(p.data.len(), fmt.plane_row_bytes(i, w) * fmt.plane_height(i, h), "{fmt}");
            }
            let back = convert(&f, PixelFormat::Rgb24).unwrap();
            let d = fmt.desc();
            let lossy = d.log2_cw > 0 || d.log2_ch > 0 || fmt.is_gray() || matches!(d.kind, PixelKind::Palette);
            if !lossy {
                assert!(max_diff(&reference, &back) <= 3, "{fmt}: {}", max_diff(&reference, &back));
            }
        }
    }

    #[test]
    fn fast_and_generic_paths_agree() {
        let (w, h) = (64, 48);
        let rgb = gradient(PixelFormat::Rgb24, w, h);
        let fast = convert(&rgb, PixelFormat::Yuv444p).unwrap();
        let mut it = unpack(&rgb).unwrap();
        to_yuv(&mut it, ColorMatrix::Unspecified);
        let mut slow = VideoFrame::new(PixelFormat::Yuv444p, w, h);
        slow.color = fast.color;
        pack(it, &mut slow).unwrap();
        for p in 0..3 {
            let m = fast.planes[p]
                .data
                .iter()
                .zip(&slow.planes[p].data)
                .map(|(a, b)| (*a as i32 - *b as i32).abs())
                .max()
                .unwrap();
            assert!(m <= 1, "plane {p}: {m}");
        }
        let back = convert(&fast, PixelFormat::Rgb24).unwrap();
        assert!(max_diff(&rgb, &back) <= 3);
    }

    #[test]
    fn known_colors() {
        let mut f = VideoFrame::new(PixelFormat::Rgb24, 2, 2);
        f.planes[0].data.copy_from_slice(&[255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 0, 255]);
        let y = convert(&f, PixelFormat::Yuv444p).unwrap();
        assert_eq!(y.planes[0].data[0], 235);
        assert_eq!(y.planes[0].data[1], 16);
        assert_eq!(y.planes[1].data[0], 128);
        assert_eq!(y.planes[0].data[2], 81); // red in BT.601 limited
        assert_eq!(y.planes[2].data[2], 240);
        let n = convert(&convert(&f, PixelFormat::Yuv420p).unwrap(), PixelFormat::Nv12).unwrap();
        let back = convert(&n, PixelFormat::Yuv420p).unwrap();
        assert_eq!(back.planes[1].data, convert(&f, PixelFormat::Yuv420p).unwrap().planes[1].data);
    }
}
