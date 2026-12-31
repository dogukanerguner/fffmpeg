//! Pixel format conversion (the "swscale" of FFFmpeg, without the scaling: that is
//! [`crate::sws`], which also takes the pairs that change the chroma grid or the range).
//!
//! The common 8-bit pairs never touch floating point:
//!
//! * planar YUV ⇄ packed RGB (any of the six 8-bit RGB layouts, 4:2:0 / 4:2:2 /
//!   4:4:4 and the rarer subsamplings, BT.601 / BT.709 / BT.2020, limited or full range),
//! * NV12 / NV21 ⇄ YUV420P (and, through it, the pairs above),
//! * packed RGB channel shuffles, and gray ⇄ RGB / planar YUV.
//!
//! They are fixed-point row kernels ([`kernels`]: NEON on aarch64, SSE2 / SSSE3 /
//! AVX2 on x86-64, each with a bit-identical scalar twin) driven over row bands; large pictures spread their
//! bands over the rayon pool. Everything else goes through a generic floating
//! point path that supports every [`PixelFormat`].
use crate::error::{Error, Result};
use crate::frame::{Plane, VideoFrame};
use crate::pixfmt::{ColorInfo, ColorMatrix, ColorRange, PixelFormat, PixelKind};
use crate::sws;

mod kernels;
use kernels::{Rgb2Yuv, RgbLayout, Yuv2Rgb, YuvModel};

/// Below this many pixels (1280x720 is less) a conversion runs on the calling thread: such a
/// picture takes a fraction of a millisecond, less than it costs to wake workers.
const PAR_THRESHOLD: usize = 1 << 20;
/// A parallel conversion gives every band at least this many pixels.
const BAND_PIXELS: usize = 1 << 18;

/// Byte offsets of (R, G, B, A) inside a packed 8-bit RGB pixel and the pixel size.
pub fn rgb8_layout(fmt: PixelFormat) -> Option<(usize, usize, usize, Option<usize>, usize)> {
    Some(match fmt {
        PixelFormat::Rgb24 => (0, 1, 2, None, 3),
        PixelFormat::Bgr24 => (2, 1, 0, None, 3),
        PixelFormat::Rgba => (0, 1, 2, Some(3), 4),
        PixelFormat::Bgra => (2, 1, 0, Some(3), 4),
        PixelFormat::Argb => (1, 2, 3, Some(0), 4),
        PixelFormat::Abgr => (3, 2, 1, Some(0), 4),
        PixelFormat::Bgr0 => (2, 1, 0, None, 4),
        PixelFormat::Rgb0 => (0, 1, 2, None, 4),
        _ => return None,
    })
}

fn layout(fmt: PixelFormat) -> Option<RgbLayout> {
    rgb8_layout(fmt).map(|(r, g, b, a, bpp)| RgbLayout { r, g, b, a, bpp })
}

/// The layout to write: the unused byte of `bgr0` and `rgb0` is set like an opaque alpha channel.
fn dst_layout(fmt: PixelFormat) -> Option<RgbLayout> {
    layout(match fmt {
        PixelFormat::Bgr0 => PixelFormat::Bgra,
        PixelFormat::Rgb0 => PixelFormat::Rgba,
        fmt => fmt,
    })
}

fn is_planar_yuv8(fmt: PixelFormat) -> bool {
    let d = fmt.desc();
    d.kind == PixelKind::PlanarYuv && d.depth == 8 && !d.alpha
}

fn is_nv8(fmt: PixelFormat) -> bool {
    matches!(fmt, PixelFormat::Nv12 | PixelFormat::Nv21)
}

/// Resolve the colour description of the destination.
fn resolve_dst_color(src: &VideoFrame, requested: ColorInfo) -> ColorInfo {
    let mut c = requested;
    if c.primaries == 2 {
        c.primaries = src.color.primaries;
    }
    if c.transfer == 2 {
        c.transfer = src.color.transfer;
    }
    // (RGB and gray remember both for the way back, see `ColorInfo`)
    if c.matrix == ColorMatrix::Unspecified {
        c.matrix = src.color.matrix;
    }
    if c.range == ColorRange::Unspecified {
        c.range = src.color.range;
    }
    c
}

/// What the samples of a picture are, whatever it remembers: gray is full range and, as in
/// swscale, BT.601.
fn of_samples(format: PixelFormat, color: ColorInfo) -> ColorInfo {
    if format.is_yuv() {
        color
    } else {
        ColorInfo { range: ColorRange::Full, matrix: ColorMatrix::Unspecified, ..color }
    }
}

/// Every plane must hold the rows its format promises.
fn check_planes(src: &VideoFrame) -> Result<()> {
    if src.planes.len() < src.format.desc().planes as usize {
        return Err(Error::invalid("video frame has fewer planes than its format"));
    }
    for (i, p) in src.planes.iter().enumerate() {
        let need = src.format.plane_row_bytes(i, src.width);
        let rows = src.format.plane_height(i, src.height);
        if p.stride < need || p.data.len() < p.stride * rows.saturating_sub(1) + need {
            return Err(Error::invalid("video frame plane is too small for its format"));
        }
    }
    Ok(())
}

/// Whether the formats differ only in that one of them has an alpha plane.
fn only_alpha(src: PixelFormat, dst: PixelFormat) -> bool {
    let (s, d) = (src.desc(), dst.desc());
    s.kind == d.kind
        && matches!(s.kind, PixelKind::PlanarYuv | PixelKind::PlanarRgb)
        && (s.log2_cw, s.log2_ch, s.depth) == (d.log2_cw, d.log2_ch, d.depth)
        && s.alpha != d.alpha
}

/// Give a picture whose format differs [`only_alpha`] the other one: an opaque alpha plane
/// more, or one less.
fn change_alpha(mut v: VideoFrame, dst_fmt: PixelFormat, color: ColorInfo) -> VideoFrame {
    v.planes.truncate(3);
    let d = dst_fmt.desc();
    if d.alpha {
        let stride = dst_fmt.plane_row_bytes(3, v.width);
        let n = stride * dst_fmt.plane_height(3, v.height);
        let data =
            if d.depth == 8 { vec![255; n] } else { (((1u32 << d.depth) - 1) as u16).to_le_bytes().repeat(n / 2) };
        v.planes.push(Plane { data: data.into(), stride });
    }
    v.format = dst_fmt;
    v.color = color;
    v
}

/// [`convert`] for a picture that is not needed any more: its planes are used again where
/// that is possible.
pub fn convert_owned(src: VideoFrame, dst_fmt: PixelFormat) -> Result<VideoFrame> {
    if src.width > 0 && src.height > 0 && only_alpha(src.format, dst_fmt) {
        check_planes(&src)?;
        // (the colorimetry stays what it is)
        let color = resolve_dst_color(&src, ColorInfo::UNSPECIFIED);
        return Ok(change_alpha(src, dst_fmt, color));
    }
    convert(&src, dst_fmt)
}

/// Whether swscale has a conversion to RGB for this 8-bit YUV picture that does not
/// interpolate the chroma.
fn copies_chroma(src: &VideoFrame) -> bool {
    let d = src.format.desc();
    d.depth == 8
        && matches!((d.log2_cw, d.log2_ch), (0, 0) | (1, 0 | 1))
        && src.height % 2 == 0
        && (d.kind == PixelKind::PlanarYuv || (is_nv8(src.format) && src.width % 16 == 0))
}

/// Whether RGB with 16 bits comes from the 8-bit tables, see [`sws::doubled_rgb`].
fn doubles_bytes(src: &VideoFrame) -> bool {
    copies_chroma(src) && src.format.desc().kind == PixelKind::PlanarYuv && src.format.desc().log2_cw == 1
}

/// Whether swscale runs this pair of 8-bit formats through its scaler although the size
/// stays: wherever the chroma grid or the sample range changes. The other pairs have
/// direct conversions with an arithmetic of their own (see `yuv_model` for YUV to RGB).
pub fn takes_scaler(src: &VideoFrame, dst_fmt: PixelFormat, color: &ColorInfo) -> bool {
    let sf = src.format;
    if !sws::Scaler::supports(sf, dst_fmt) {
        return false;
    }
    // (every byte twice, without the scaler)
    if (sf, dst_fmt) == (PixelFormat::Gray8, PixelFormat::Gray16le) {
        return false;
    }
    let grid = |f: PixelFormat| (f.desc().log2_cw, f.desc().log2_ch);
    let planar_rgb = |f: PixelFormat| f.desc().kind == PixelKind::PlanarRgb;
    if sf.is_yuv() && dst_fmt.is_yuv() {
        let packed = |f: PixelFormat| f.desc().kind == PixelKind::PackedYuv;
        if sws::deep(sf) || sws::deep(dst_fmt) {
            return true;
        }
        grid(sf) != grid(dst_fmt) || src.color.is_full() != color.is_full() || packed(sf) != packed(dst_fmt)
    } else if sf.desc().depth > 8 || dst_fmt.desc().depth > 8 {
        // (between the RGB formats of 16 bits: copies)
        !(sf.is_rgb() && dst_fmt.is_rgb() && sf.desc().depth == dst_fmt.desc().depth)
    } else if sf.is_yuv() && dst_fmt.is_rgb() {
        // (nothing is there for these two formats with alpha)
        !copies_chroma(src) || sf == PixelFormat::Yuva422p || dst_fmt == PixelFormat::Gbrap
    } else if sf.is_rgb() && dst_fmt.is_yuv() {
        grid(dst_fmt) != (0, 0) || planar_rgb(sf) || color.is_full() || dst_fmt == PixelFormat::Yuva444p
    } else {
        (sf.is_gray() && dst_fmt.is_yuv() && color.is_full()) || (planar_rgb(sf) && dst_fmt.is_gray())
    }
}

/// swscale has a conversion of its own for BGR24 to 4:2:0 of an even width.
fn bgr24_is_direct(src: &VideoFrame, dst_fmt: PixelFormat, color: &ColorInfo) -> bool {
    src.format == PixelFormat::Bgr24
        && matches!(dst_fmt, PixelFormat::Yuv420p | PixelFormat::Yuva420p)
        && src.width % 2 == 0
        && !color.is_full()
}

/// BGR24 to limited-range 4:2:0: everything is rounded down, and a chroma sample is made
/// of the sum of four pixels. The pixels behind the last multiple of 16 are first brought
/// to their mean, rounded down as well. (An odd last row counts twice.)
fn bgr24_to_yuv420p(src: &VideoFrame, dst: &mut VideoFrame) {
    let (w, h) = (src.width, src.height);
    let [wy, wu, wv] = sws::rgb_weights(&dst.color).map(|r| r.map(|c| c as i32));
    let sp = &src.planes[0];
    let line = |y: usize| &sp.data[y * sp.stride..][..3 * w];
    let stride = dst.planes[0].stride;
    for_bands(&mut dst.planes[0].data, stride, h, w * h, |y, row| {
        for (o, p) in row.iter_mut().zip(line(y).chunks_exact(3)) {
            *o = (((p[2] as i32 * wy[0] + p[1] as i32 * wy[1] + p[0] as i32 * wy[2]) >> 15) + 16) as u8;
        }
    });
    let whole = w / 16 * 8;
    for (p, k) in [(1, wu), (2, wv)] {
        let stride = dst.planes[p].stride;
        for_bands(&mut dst.planes[p].data, stride, h.div_ceil(2), w * h, |y, row| {
            let (a, b) = (line(2 * y), line((2 * y + 1).min(h - 1)));
            for (x, ((o, a), b)) in row.iter_mut().zip(a.chunks_exact(6)).zip(b.chunks_exact(6)).enumerate() {
                let sum = |c: usize| a[c] as i32 + a[c + 3] as i32 + b[c] as i32 + b[c + 3] as i32;
                let (r, g, b) = (sum(2), sum(1), sum(0));
                *o = if x < whole {
                    ((r * k[0] + g * k[1] + b * k[2]) >> 17) + 128
                } else {
                    (((r >> 2) * k[0] + (g >> 2) * k[1] + (b >> 2) * k[2]) >> 15) + 128
                } as u8;
            }
        });
    }
    if let Some(a) = dst.planes.get_mut(3) {
        a.data.fill(255);
    }
}

/// Packed 4:2:2 to 4:2:0: the luma is copied and two rows of chroma are averaged,
/// rounded down (swscale's own conversion for this pair). Its x86 kernels, which take 16
/// pixels at a time, round up.
fn yuyv_to_yuv420p(src: &VideoFrame, dst: &mut VideoFrame) {
    let (w, h) = (src.width, src.height);
    let (y0, u0, v0) = if src.format == PixelFormat::Yuyv422 { (0, 1, 3) } else { (1, 0, 2) };
    let sp = &src.planes[0];
    let row_bytes = src.format.plane_row_bytes(0, w);
    let line = |y: usize| &sp.data[y * sp.stride..][..row_bytes];
    let round_up = if sws::Params::usual().high_halves { w / 16 * 8 } else { 0 };
    let stride = dst.planes[0].stride;
    for_bands(&mut dst.planes[0].data, stride, h, w * h, |y, row| {
        for (o, p) in row.iter_mut().zip(line(y).chunks_exact(2)) {
            *o = p[y0];
        }
    });
    for (p, at) in [(1, u0), (2, v0)] {
        let stride = dst.planes[p].stride;
        for_bands(&mut dst.planes[p].data, stride, h.div_ceil(2), w * h, |y, row| {
            let (a, b) = (line(2 * y), line((2 * y + 1).min(h - 1)));
            let (up, down) = row.split_at_mut(round_up);
            let (a, b) = (a.split_at(4 * round_up), b.split_at(4 * round_up));
            for ((o, a), b) in up.iter_mut().zip(a.0.chunks_exact(4)).zip(b.0.chunks_exact(4)) {
                *o = ((a[at] as u16 + b[at] as u16 + 1) >> 1) as u8;
            }
            for ((o, a), b) in down.iter_mut().zip(a.1.chunks_exact(4)).zip(b.1.chunks_exact(4)) {
                *o = ((a[at] as u16 + b[at] as u16) >> 1) as u8;
            }
        });
    }
    if let Some(a) = dst.planes.get_mut(3) {
        a.data.fill(255);
    }
}

/// Chroma subsampled by four to 4:2:0: every sample becomes four, each three parts of it
/// and one part of the sample diagonally across (rounded down). On the border, the rows
/// and columns that lack that neighbour mix along the border or are copies. swscale does
/// this for whole groups of four rows; other heights go through its scaler.
fn yuv410p_to_420p(src: &VideoFrame, dst: &mut VideoFrame) {
    let (w, h) = (src.width, src.height);
    copy_plane(&src.planes[0], &mut dst.planes[0], w, h);
    for (sp, dp) in src.planes[1..3].iter().zip(&mut dst.planes[1..3]) {
        let (sw, sh) = (w.div_ceil(4), h.div_ceil(4));
        let stride = dp.stride;
        for_bands(&mut dp.data, stride, h.div_ceil(2), w * h, |y, row| {
            // the nearer row, and the one behind it as seen from the output
            let near = (y / 2).min(sh - 1);
            let far = if y % 2 == 0 { near.checked_sub(1) } else { Some(near + 1).filter(|r| *r < sh) };
            let line = |r: usize| &sp.data[r * sp.stride..][..sw];
            let (a, b) = (line(near), line(far.unwrap_or(near)));
            for (x, o) in row[..w.div_ceil(2)].iter_mut().enumerate() {
                let i = x / 2;
                let across = if x % 2 == 0 { i.checked_sub(1) } else { Some(i + 1).filter(|i| *i < sw) };
                let v = match across {
                    Some(j) => (3 * a[i] as u16 + b[j] as u16) >> 2,
                    None => (3 * a[i] as u16 + b[i] as u16) >> 2,
                };
                *o = v as u8;
            }
        });
    }
    if let Some(a) = dst.planes.get_mut(3) {
        a.data.fill(255);
    }
}

/// Convert `src` to `dst_fmt`, keeping the source colorimetry where it applies
/// (RGB → YUV goes back to the matrix and range that the picture had before it was RGB, or
/// else to limited-range BT.601, as in ffmpeg).
pub fn convert(src: &VideoFrame, dst_fmt: PixelFormat) -> Result<VideoFrame> {
    convert_with(src, dst_fmt, ColorInfo::UNSPECIFIED)
}

/// Convert `src` to `dst_fmt` with an explicit destination range / matrix
/// (`Unspecified` fields are inherited).
pub fn convert_with(src: &VideoFrame, dst_fmt: PixelFormat, dst_color: ColorInfo) -> Result<VideoFrame> {
    let mut dst = convert_samples(src, dst_fmt, dst_color)?;
    dst.color = resolve_dst_color(src, dst_color);
    Ok(dst)
}

fn convert_samples(src: &VideoFrame, dst_fmt: PixelFormat, dst_color: ColorInfo) -> Result<VideoFrame> {
    if src.width == 0 || src.height == 0 {
        return Err(Error::invalid("cannot convert an empty picture"));
    }
    let color = of_samples(dst_fmt, resolve_dst_color(src, dst_color));
    let same_matrix =
        !src.format.is_yuv() || dst_fmt.is_rgb() || src.color.matrix.coefficients() == color.matrix.coefficients();
    if !same_matrix && dst_fmt.is_gray() {
        // gray has the luma of BT.601: through RGB
        let rgb = if sws::deep(dst_fmt) { PixelFormat::Rgb48le } else { PixelFormat::Rgb24 };
        return convert_with(&convert_with(src, rgb, ColorInfo::UNSPECIFIED)?, dst_fmt, dst_color);
    }
    let same_color =
        !dst_fmt.is_yuv() || !src.format.is_yuv() || (src.color.is_full() == color.is_full() && same_matrix);
    if src.format == dst_fmt && same_color {
        let mut out = src.clone();
        out.color = color;
        return Ok(out);
    }
    check_planes(src)?;
    if same_color && only_alpha(src.format, dst_fmt) {
        return Ok(change_alpha(src.clone(), dst_fmt, color));
    }
    if bgr24_is_direct(src, dst_fmt, &color) {
        let mut dst = VideoFrame::new(dst_fmt, src.width, src.height);
        dst.copy_props(src);
        dst.color = color;
        bgr24_to_yuv420p(src, &mut dst);
        return Ok(dst);
    }
    if same_color
        && dst_fmt == PixelFormat::P010le
        && matches!(src.format, PixelFormat::Yuv420p12le | PixelFormat::Yuv420p16le)
    {
        let mut dst = VideoFrame::for_overwrite(dst_fmt, src.width, src.height);
        dst.copy_props(src);
        dst.color = color;
        yuv420p_to_p010(src, &mut dst);
        return Ok(dst);
    }
    let only_colors = (src.format, dst_fmt) == (PixelFormat::Bgr8, PixelFormat::Pal8);
    if let (Some(bgr), true) = (sws::small_rgb(src.format), src.format != dst_fmt && !only_colors) {
        return convert_with(&widen_small(src, bgr), dst_fmt, dst_color);
    }
    if sws::small_rgb(dst_fmt).is_some() || (dst_fmt == PixelFormat::Pal8 && src.format != dst_fmt) {
        // (error diffusion begins anew with every picture here, see [`Converter`])
        let mut one = Converter::default();
        return one.convert(src, dst_fmt);
    }
    if (same_color && changes_depth(src.format, dst_fmt))
        || ((src.color.is_full() || src.format.is_gray()) && sws::deep(src.format) && dst_fmt == PixelFormat::Gray8)
    {
        let mut dst = VideoFrame::for_overwrite(dst_fmt, src.width, src.height);
        dst.copy_props(src);
        dst.color = color;
        change_depth(src, &mut dst);
        return Ok(dst);
    }
    if same_color
        && src.format == PixelFormat::Yuv410p
        && matches!(dst_fmt, PixelFormat::Yuv420p | PixelFormat::Yuva420p)
        && src.height % 4 == 0
    {
        let mut dst = VideoFrame::for_overwrite(dst_fmt, src.width, src.height);
        dst.copy_props(src);
        dst.color = color;
        yuv410p_to_420p(src, &mut dst);
        return Ok(dst);
    }
    let packed_yuv = matches!(src.format, PixelFormat::Yuyv422 | PixelFormat::Uyvy422);
    if packed_yuv && same_color && matches!(dst_fmt, PixelFormat::Yuv420p | PixelFormat::Yuva420p) {
        let mut dst = VideoFrame::new(dst_fmt, src.width, src.height);
        dst.copy_props(src);
        dst.color = color;
        yuyv_to_yuv420p(src, &mut dst);
        return Ok(dst);
    }
    if dst_fmt == PixelFormat::Rgb48le && doubles_bytes(src) {
        let mut dst = VideoFrame::for_overwrite(dst_fmt, src.width, src.height);
        dst.copy_props(src);
        dst.color = color;
        sws::doubled_rgb(src, &mut dst);
        return Ok(dst);
    }
    if let Some(dst) = planar_rgb_words(src, dst_fmt) {
        return Ok(dst);
    }
    if let Some(dst) = rgb_to_words(src, dst_fmt, color) {
        return Ok(dst);
    }
    if same_matrix && takes_scaler(src, dst_fmt, &color) {
        if let Some(out) = sws::convert(src, dst_fmt, color) {
            return Ok(out);
        }
    }
    if dst_fmt.desc().kind == PixelKind::PlanarRgb && src.format.is_yuv() && src.format.desc().depth == 8 {
        // the same arithmetic as for packed RGB
        let packed = convert_with(src, PixelFormat::Rgba, dst_color)?;
        let mut dst = VideoFrame::new(dst_fmt, src.width, src.height);
        dst.copy_props(src);
        dst.color = color;
        let sp = &packed.planes[0];
        for (p, at) in [1usize, 2, 0, 3].into_iter().enumerate().take(dst.planes.len()) {
            let stride = dst.planes[p].stride;
            for_bands(&mut dst.planes[p].data, stride, src.height, src.width * src.height, |y, row| {
                for (o, px) in row.iter_mut().zip(sp.data[y * sp.stride..].chunks_exact(4)) {
                    *o = px[at];
                }
            });
        }
        return Ok(dst);
    }

    // NV12 / NV21 reach every other fast path through YUV420P.
    let via_420p = (is_nv8(src.format) && (layout(dst_fmt).is_some() || is_planar_yuv8(dst_fmt)))
        || (is_nv8(dst_fmt) && (layout(src.format).is_some() || is_planar_yuv8(src.format)));
    if via_420p && src.format != PixelFormat::Yuv420p && dst_fmt != PixelFormat::Yuv420p {
        let mid_color = if is_nv8(src.format) { src.color } else { dst_color };
        let mid = convert_with(src, PixelFormat::Yuv420p, mid_color)?;
        return convert_with(&mid, dst_fmt, dst_color);
    }

    // (these write every byte there is; clearing a large picture first takes about as long
    // as converting it)
    let whole = |f: PixelFormat| is_planar_yuv8(f) && !f.desc().alpha;
    let overwritten = match (layout(src.format), layout(dst_fmt)) {
        (_, Some(_)) => layout(src.format).is_some() || is_planar_yuv8(src.format),
        (Some(_), None) => whole(dst_fmt),
        _ => false,
    };
    let make = if overwritten { VideoFrame::for_overwrite } else { VideoFrame::new };
    let mut dst = make(dst_fmt, src.width, src.height);
    dst.copy_props(src);
    dst.color = color;
    if !convert_fast(src, &mut dst, same_color, same_matrix) {
        if overwritten {
            dst.planes.iter_mut().for_each(|p| p.data.fill(0));
        }
        let inter = unpack(src)?;
        pack(inter, &mut dst)?;
    }
    Ok(dst)
}

/// Conversions of the pictures of one stream, without a change of size. Only those to RGB
/// with one byte per pixel remember something: the errors of the picture before.
#[derive(Default)]
pub struct Converter {
    small: Option<(Input, sws::Scaler)>,
}

/// Format, size and colorimetry of a picture, and the format it goes to.
type Input = (PixelFormat, usize, usize, ColorInfo, PixelFormat);

impl Converter {
    /// Whether pictures in `format` depend on the ones before.
    pub fn remembers(format: PixelFormat) -> bool {
        format == PixelFormat::Pal8 || sws::small_rgb(format).is_some()
    }

    pub fn convert(&mut self, src: &VideoFrame, format: PixelFormat) -> Result<VideoFrame> {
        if format == PixelFormat::Pal8 && src.format != format {
            return Ok(with_fixed_palette(self.convert(src, PixelFormat::Bgr8)?));
        }
        if sws::small_rgb(format).is_none() || src.format == format {
            return convert(src, format);
        }
        if !sws::Scaler::supports(src.format, format) {
            return self.convert(&convert(src, PixelFormat::Rgb24)?, format);
        }
        if let Some(doubled) = for_small_rgb(src) {
            return self.convert(&doubled, format);
        }
        let color = resolve_dst_color(src, ColorInfo::UNSPECIFIED);
        let key = (src.format, src.width, src.height, src.color, format);
        if self.small.as_ref().is_none_or(|(k, _)| *k != key) {
            let from = (src.format, src.width, src.height, src.color);
            let to = (format, src.width, src.height, color);
            let s = sws::Scaler::new(from, to, &sws::Params::default());
            self.small = Some((key, s.ok_or_else(|| Error::invalid("cannot convert an empty picture"))?));
        }
        let mut dst = VideoFrame::for_overwrite(format, src.width, src.height);
        dst.copy_props(src);
        dst.color = color;
        match &self.small {
            Some((_, s)) if s.run(src, &mut dst) => Ok(dst),
            _ => Err(Error::invalid("video frame plane is too small for its format")),
        }
    }
}

/// 4:2:0 as 4:2:2 with every chroma row twice: swscale takes the chroma of such pictures as it
/// is, without a blend of rows, for RGB with one byte per pixel in the same size.
pub fn for_small_rgb(src: &VideoFrame) -> Option<VideoFrame> {
    if !matches!(src.format, PixelFormat::Yuv420p | PixelFormat::Yuva420p) || !src.width.is_multiple_of(2) {
        return None;
    }
    let mut dst = VideoFrame::new(PixelFormat::Yuv422p, src.width, src.height);
    dst.copy_props(src);
    dst.color = src.color;
    for (p, (to, from)) in dst.planes.iter_mut().zip(&src.planes).enumerate() {
        let n = to.stride.min(from.stride);
        for (y, row) in to.data.chunks_mut(to.stride).enumerate() {
            let at = if p == 0 { y } else { y / 2 } * from.stride;
            if let Some(line) = from.data.get(at..at + n) {
                row[..n].copy_from_slice(line);
            }
        }
    }
    Some(dst)
}

/// `bgr8` as a picture with a palette: the bytes stay, their colours are written down.
fn with_fixed_palette(mut picture: VideoFrame) -> VideoFrame {
    let mut colors = VideoFrame::new(PixelFormat::Pal8, picture.width, picture.height).planes.swap_remove(1);
    for (i, c) in (0u8..=255).zip(colors.data.as_chunks_mut::<4>().0.iter_mut()) {
        c.copy_from_slice(&[(i >> 6) * 85, (i >> 3 & 7) * 36, (i & 7) * 36, 255]);
    }
    picture.format = PixelFormat::Pal8;
    picture.planes.truncate(1);
    picture.planes.push(colors);
    picture
}

/// RGB with one byte per pixel as `rgb24`: steps of 36, 36 and 85.
fn widen_small(src: &VideoFrame, bgr: bool) -> VideoFrame {
    let mut dst = VideoFrame::new(PixelFormat::Rgb24, src.width, src.height);
    dst.copy_props(src);
    dst.color = src.color;
    let (sp, dp) = (&src.planes[0], &mut dst.planes[0]);
    for (from, to) in sp.data.chunks(sp.stride.max(1)).zip(dp.data.chunks_mut(dp.stride)) {
        for (v, o) in from.iter().zip(to.as_chunks_mut::<3>().0.iter_mut()).take(src.width) {
            let (r, g, b) = if bgr { (v & 7, v >> 3 & 7, v >> 6) } else { (v >> 5, v >> 2 & 7, v & 3) };
            o.copy_from_slice(&[r * 36, g * 36, b * 85]);
        }
    }
    dst
}

/// RGB to gray or 4:4:4 with 16 bits in swscale's steps: a weighted sum of 14 bits (16 bits
/// for 16-bit RGB), brought to 19 bits, to full range for gray, and rounded to 16.
fn rgb_to_words(src: &VideoFrame, format: PixelFormat, color: ColorInfo) -> Option<VideoFrame> {
    let gray = format == PixelFormat::Gray16le;
    if !gray && (format != PixelFormat::Yuv444p16le || color.is_full()) {
        return None;
    }
    let desc = src.format.desc();
    let bits = desc.depth as u32;
    let bytes = bits.div_ceil(8) as usize;
    // plane, first byte and distance of R, G and B
    let at: [(usize, usize, usize); 3] = match (src.format, rgb8_layout(src.format)) {
        (PixelFormat::Rgb48le, _) => [(0, 0, 6), (0, 2, 6), (0, 4, 6)],
        (PixelFormat::Rgba64le, _) => [(0, 0, 8), (0, 2, 8), (0, 4, 8)],
        (_, Some((r, g, b, _, bpp))) => [(0, r, bpp), (0, g, bpp), (0, b, bpp)],
        _ if desc.kind == PixelKind::PlanarRgb => [(2, 0, bytes), (0, 0, bytes), (1, 0, bytes)],
        _ => return None,
    };
    let (w, h) = (src.width, src.height);
    let mut dst = VideoFrame::for_overwrite(format, w, h);
    dst.copy_props(src);
    dst.color = color;
    let weights = sws::rgb_weights(&color).map(|w| w.map(i64::from));
    for (c, (plane, weights)) in dst.planes.iter_mut().zip(weights).enumerate() {
        let base = if c == 0 { 16i64 } else { 128 };
        let (add, shift, up) = match bits {
            16 => ((base << 23) + (1 << 14), 15, 3),
            _ => ((base << (7 + bits)) + (1 << bits), bits + 1, 5),
        };
        let stride = plane.stride;
        for_bands(&mut plane.data, stride, h, w * h, |y, row| {
            let lines = at.map(|(p, first, _)| &src.planes[p].data[y * src.planes[p].stride + first..]);
            for (x, o) in row.as_chunks_mut::<2>().0.iter_mut().take(w).enumerate() {
                let sample = |i: usize| {
                    let k = x * at[i].2;
                    if bytes == 1 {
                        lines[i][k] as i64
                    } else {
                        u16::from_le_bytes([lines[i][k], lines[i][k + 1]]) as i64
                    }
                };
                let sum: i64 = (0..3).map(|i| weights[i] * sample(i)).sum();
                let mut v = ((sum + add) >> shift) << up;
                if gray {
                    // 4096..60160 to 0..65535, with three bits more
                    v = (v.min((1 << 19) - 1) * 306429 - 10041161728) >> 18;
                }
                o.copy_from_slice(&(((v + 4) >> 3).clamp(0, 65535) as u16).to_le_bytes());
            }
        });
    }
    Some(dst)
}

/// Between planar RGB with 10 or 12 bits and packed RGB with 16: bits are dropped, or filled
/// up with the highest ones.
fn planar_rgb_words(src: &VideoFrame, format: PixelFormat) -> Option<VideoFrame> {
    let deep = |f: PixelFormat| f.desc().kind == PixelKind::PlanarRgb && f.desc().depth > 8;
    let packed = |f: PixelFormat| match f {
        PixelFormat::Rgb48le => Some(3),
        PixelFormat::Rgba64le => Some(4),
        _ => None,
    };
    let (w, h) = (src.width, src.height);
    // (planes in the order of the packed components)
    const PLANES: [usize; 4] = [2, 0, 1, 3];
    let mut dst = VideoFrame::for_overwrite(format, w, h);
    dst.copy_props(src);
    dst.color = resolve_dst_color(src, ColorInfo::UNSPECIFIED);
    if let (true, Some(n)) = (deep(src.format), packed(format)) {
        let bits = src.format.desc().depth as u32;
        for (c, p) in PLANES.into_iter().enumerate().take(n) {
            let stride = dst.planes[0].stride;
            for (y, row) in dst.planes[0].data.chunks_mut(stride).take(h).enumerate() {
                let out = row[2 * c..].chunks_mut(2 * n).take(w);
                let Some(sp) = src.planes.get(p) else {
                    out.for_each(|o| o[..2].fill(255));
                    continue;
                };
                for (o, s) in out.zip(sp.data[y * sp.stride..].as_chunks::<2>().0.iter()) {
                    let v = u16::from_le_bytes([s[0], s[1]]);
                    o[..2].copy_from_slice(&(v << (16 - bits) | v >> (2 * bits - 16)).to_le_bytes());
                }
            }
        }
        return Some(dst);
    }
    if let (Some(n), true) = (packed(src.format), deep(format)) {
        let down = 16 - format.desc().depth as u32;
        for (c, p) in PLANES.into_iter().enumerate() {
            let Some(dp) = dst.planes.get_mut(p) else { continue };
            for (y, row) in dp.data.chunks_mut(dp.stride).take(h).enumerate() {
                let from = src.planes[0].data[y * src.planes[0].stride..].as_chunks::<2>().0.iter().skip(c).step_by(n);
                if c >= n {
                    row.as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .for_each(|o| o.copy_from_slice(&(u16::MAX >> down).to_le_bytes()));
                    continue;
                }
                for (o, s) in row[..2 * w].as_chunks_mut::<2>().0.iter_mut().zip(from) {
                    o.copy_from_slice(&(u16::from_le_bytes([s[0], s[1]]) >> down).to_le_bytes());
                }
            }
        }
        return Some(dst);
    }
    None
}

/// Moves the samples to the top of their words; bits below the tenth stay.
fn yuv420p_to_p010(src: &VideoFrame, dst: &mut VideoFrame) {
    let up = 16 - src.format.desc().depth as u32;
    let line = |p: usize, y: usize| src.planes[p].data[y * src.planes[p].stride..].chunks_exact(2);
    let put = |o: &mut [u8], s: &[u8]| o.copy_from_slice(&(u16::from_le_bytes([s[0], s[1]]) << up).to_le_bytes());
    let pixels = src.width * src.height;
    for (i, plane) in dst.planes.iter_mut().enumerate() {
        let (w, h) = (src.format.plane_width(i, src.width), src.format.plane_height(i, src.height));
        for_bands(&mut plane.data, plane.stride, h, pixels, |y, row| {
            if i == 0 {
                row[..2 * w].chunks_exact_mut(2).zip(line(0, y)).for_each(|(o, s)| put(o, s));
            } else {
                for ((o, u), v) in row[..4 * w].chunks_exact_mut(4).zip(line(1, y)).zip(line(2, y)) {
                    put(&mut o[..2], u);
                    put(&mut o[2..], v);
                }
            }
        });
    }
}

/// Whether the two formats differ in nothing but the number of bits per sample (and an
/// alpha plane that only the target has).
fn changes_depth(src: PixelFormat, dst: PixelFormat) -> bool {
    let (s, d) = (src.desc(), dst.desc());
    if (src, dst) == (PixelFormat::P010le, PixelFormat::Nv12) {
        return true;
    }
    s.kind == d.kind
        && (s.kind == PixelKind::PlanarYuv || (s.kind == PixelKind::Gray && !s.alpha && !d.alpha))
        && (s.log2_cw, s.log2_ch) == (d.log2_cw, d.log2_ch)
        && (s.planes >= d.planes || d.depth == 8 || s.depth > d.depth)
        && s.depth != d.depth
        && (s.depth.max(d.depth) < 16 || s.depth > d.depth)
}

/// Ordered dithers that swscale adds before it drops two or four bits (see
/// `sws::DITHER` for six and eight), per row and column.
const DITHER_2_BITS: [[u16; 4]; 4] = [[1, 2, 1, 2], [3, 0, 3, 0], [1, 2, 1, 2], [3, 0, 3, 0]];
const DITHER_4_BITS: [[u16; 4]; 4] = [[4, 8, 7, 11], [12, 0, 15, 3], [6, 10, 5, 9], [14, 2, 13, 1]];

/// More bits: a shift; fewer: a shift after an ordered dither.
fn change_depth(src: &VideoFrame, dst: &mut VideoFrame) {
    let semi = src.format == PixelFormat::P010le;
    let low = if semi { 6 } else { 0 };
    let (s, d) = (if semi { 10 } else { src.format.desc().depth as u32 }, dst.format.desc().depth as u32);
    let pixels = src.width * src.height;
    if let Some(alpha) = dst.planes.get_mut(src.planes.len()) {
        if d == 8 {
            alpha.data.fill(255);
        } else {
            let opaque = ((1u16 << d) - 1).to_le_bytes();
            alpha.data.as_chunks_mut::<2>().0.iter_mut().for_each(|o| o.copy_from_slice(&opaque));
        }
    }
    for (i, (sp, dp)) in src.planes.iter().zip(&mut dst.planes).enumerate() {
        let (w, h) = (src.format.plane_width(i, src.width), src.format.plane_height(i, src.height));
        // (white is all ones in both, with full range)
        let full = (src.color.is_full() && i == 0) || i == 3 || src.format.is_gray();
        // (interleaved chroma: both parts of every pair)
        let w = if semi && i == 1 { 2 * w } else { w };
        let (wide_src, wide_dst) = (1 + (s > 8) as usize, 1 + (d > 8) as usize);
        for_bands(&mut dp.data, dp.stride, h, pixels, |y, row| {
            let from = &sp.data[y * sp.stride..][..w * wide_src];
            let to = &mut row[..w * wide_dst];
            let words = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]) >> low;
            if s < d {
                let up = d - s;
                if s == 8 {
                    for (o, v) in to.chunks_exact_mut(2).zip(from) {
                        let low = if full { *v as u16 >> (s - up.min(s)) } else { 0 };
                        o.copy_from_slice(&((*v as u16) << up | low).to_le_bytes());
                    }
                } else {
                    for (o, v) in to.chunks_exact_mut(2).zip(from.chunks_exact(2)) {
                        let low = if full { words(v) >> (s - up) } else { 0 };
                        o.copy_from_slice(&(words(v) << up | low).to_le_bytes());
                    }
                }
                return;
            }
            let dither: [u16; 16] = std::array::from_fn(|x| match s - d {
                2 => DITHER_2_BITS[y & 3][x & 3],
                4 => DITHER_4_BITS[y & 3][x & 3],
                6 => sws::DITHER[y & 7][x & 7] as u16 >> 1,
                _ => sws::DITHER[y & 7][x & 7] as u16,
            });
            let (down, max) = (s - d, (1u16 << d) - 1);
            let excess = |v: u16| if full { v >> d } else { 0 };
            let one =
                |v: &[u8], x: usize| ((words(v) - excess(words(v))).saturating_add(dither[x & 15]) >> down).min(max);
            if d == 8 {
                let done = kernels::reduce_row(from, low, if full { d } else { 16 }, &dither, down, to);
                let (from, to) = (&from[2 * done..], &mut to[done..]);
                let whole = to.len() / 16 * 16;
                for (o, v) in to.chunks_exact_mut(16).zip(from.chunks_exact(32)) {
                    for (x, o) in o.iter_mut().enumerate() {
                        *o = one(&v[2 * x..2 * x + 2], x) as u8;
                    }
                }
                for (x, (o, v)) in to[whole..].iter_mut().zip(from[2 * whole..].chunks_exact(2)).enumerate() {
                    *o = one(v, x) as u8;
                }
            } else {
                for (x, (o, v)) in to.chunks_exact_mut(2).zip(from.chunks_exact(2)).enumerate() {
                    o.copy_from_slice(&one(v, x).to_le_bytes());
                }
            }
        });
    }
}

/// Run the fixed-point path for this pair, if there is one.
fn convert_fast(src: &VideoFrame, dst: &mut VideoFrame, same_color: bool, same_matrix: bool) -> bool {
    let (sf, df) = (src.format, dst.format);
    let (w, h) = (src.width, src.height);
    match (layout(sf), dst_layout(df)) {
        (None, Some(dl)) if sf.desc().kind == PixelKind::PlanarYuv && sf.desc().depth == 8 => {
            yuv8_to_rgb8(src, dst, dl);
            if let (Some(at), Some(a)) = (dl.a, src.planes.get(3)) {
                let stride = dst.planes[0].stride;
                for_bands(&mut dst.planes[0].data, stride, h, w * h, |y, row| {
                    for (o, a) in row[at..].iter_mut().step_by(4).zip(&a.data[y * a.stride..][..w]) {
                        *o = *a;
                    }
                });
            }
        }
        (Some(sl), None) if is_planar_yuv8(df) => rgb8_to_yuv8(src, dst, sl),
        (Some(sl), Some(dl)) => rgb8_shuffle(src, dst, sl, dl),
        (Some(sl), None) if df == PixelFormat::Gray8 => rgb8_to_gray8(src, dst, sl),
        (None, Some(dl)) if sf == PixelFormat::Gray8 => {
            let lut = range_lut(0.0, 255.0, 0.0, 255.0);
            let stride = dst.planes[0].stride;
            let sp = &src.planes[0];
            for_bands(&mut dst.planes[0].data, stride, h, w * h, |y, row| {
                kernels::gray_to_rgb_row(&lut, &sp.data[y * sp.stride..][..w], row, dl);
            });
        }
        _ if same_color && is_nv8(sf) && df == PixelFormat::Yuv420p => nv_to_yuv420p(src, dst),
        _ if same_color && sf == PixelFormat::Yuv420p && is_nv8(df) => yuv420p_to_nv(src, dst),
        _ if is_planar_yuv8(sf) && df == PixelFormat::Gray8 && src.color.is_full() => {
            copy_plane(&src.planes[0], &mut dst.planes[0], w, h);
        }
        _ if is_planar_yuv8(sf) && df == PixelFormat::Gray8 && same_matrix => {
            let lut = range_lut(16.0, 219.0, 0.0, 255.0);
            map_plane(&lut, &src.planes[0], &mut dst.planes[0], w, h);
        }
        _ if sf == PixelFormat::Gray8 && is_planar_yuv8(df) && same_matrix => {
            let lut = if dst.color.is_full() {
                range_lut(0.0, 255.0, 0.0, 255.0)
            } else {
                range_lut(0.0, 255.0, 16.0, 219.0)
            };
            map_plane(&lut, &src.planes[0], &mut dst.planes[0], w, h);
            dst.planes[1].data.fill(128);
            dst.planes[2].data.fill(128);
        }
        _ => return false,
    }
    true
}

fn copy_plane(src: &Plane, dst: &mut Plane, row_bytes: usize, rows: usize) {
    if src.stride == dst.stride && src.data.len() >= dst.stride * rows && dst.data.len() == dst.stride * rows {
        dst.data.copy_from_slice(&src.data[..dst.stride * rows]);
        return;
    }
    for y in 0..rows {
        dst.data[y * dst.stride..y * dst.stride + row_bytes]
            .copy_from_slice(&src.data[y * src.stride..y * src.stride + row_bytes]);
    }
}

/// `dst` = `lut[src]` over a `row_bytes` x `rows` plane.
fn map_plane(lut: &[u8; 256], src: &Plane, dst: &mut Plane, row_bytes: usize, rows: usize) {
    let stride = dst.stride;
    for_bands(&mut dst.data, stride, rows, row_bytes * rows, |y, row| {
        kernels::lut_row(lut, &src.data[y * src.stride..][..row_bytes], &mut row[..row_bytes]);
    });
}

/// The sample mapping of the generic path for one component: normalise with the
/// source offset / range, scale to the destination's, round and clip. Evaluated
/// with the same `f32` operations, so a table lookup reproduces it exactly.
fn range_lut(src_off: f32, src_range: f32, dst_off: f32, dst_range: f32) -> [u8; 256] {
    let mut lut = [0u8; 256];
    for (i, o) in lut.iter_mut().enumerate() {
        let v = (i as f32 - src_off) / src_range;
        *o = (v * dst_range + dst_off + 0.5).clamp(0.0, 255.0) as u8;
    }
    lut
}

/// How many rows each band of a `pixels` large job gets; `height` when the job
/// should stay on the calling thread. Always a multiple of `align`.
fn band_rows(height: usize, pixels: usize, align: usize) -> usize {
    if pixels < PAR_THRESHOLD {
        return height.next_multiple_of(align);
    }
    let bands = (pixels / BAND_PIXELS).clamp(1, rayon::current_num_threads());
    height.div_ceil(bands).next_multiple_of(align)
}

/// Call `f(y, row)` for every `stride` long row of `data`, in parallel bands when
/// the job (`pixels`) is large enough. (These jobs do little more than move the samples,
/// so they count half: 1920x1080 stays on one thread.)
fn for_bands<F>(data: &mut [u8], stride: usize, height: usize, pixels: usize, f: F)
where
    F: Fn(usize, &mut [u8]) + Sync + Send,
{
    let rows = band_rows(height, pixels / 2, 1);
    let band = |(i, band): (usize, &mut [u8])| {
        for (r, row) in band.chunks_exact_mut(stride).enumerate() {
            f(i * rows + r, row);
        }
    };
    if rows >= height {
        band((0, data));
    } else {
        crate::par::run_tasks(data.chunks_mut(rows * stride).enumerate().collect(), band);
    }
}

/// The conversion swscale applies to an 8-bit planar YUV picture of this geometry when
/// it only changes the pixel format (what ffmpeg's automatically inserted scaler does).
///
/// Sources without chroma subsampling are converted at full chroma resolution. The
/// others repeat every chroma sample over the pixels it covers: by the vector
/// arithmetic when the width is a multiple of 16, by the tables otherwise. (Odd heights and other subsamplings go through the scaler, see
/// [`takes_scaler`].)
fn yuv_model(src: &VideoFrame) -> YuvModel {
    let d = src.format.desc();
    match (d.log2_cw, d.log2_ch) {
        (0, 0) => YuvModel::Full,
        (1, 0 | 1) if src.width % 16 == 0 && src.height % 2 == 0 => YuvModel::Arith,
        _ => YuvModel::Table,
    }
}

fn yuv8_to_rgb8(src: &VideoFrame, dst: &mut VideoFrame, lay: RgbLayout) {
    let k = Yuv2Rgb::new(&src.color, yuv_model(src));
    let d = src.format.desc();
    let (cw, ch) = (d.log2_cw as usize, d.log2_ch as usize);
    let (w, h) = (src.width, src.height);
    let cwidth = src.format.plane_width(1, w);
    let (yp, up, vp) = (&src.planes[0], &src.planes[1], &src.planes[2]);
    let luma = |y: usize| &yp.data[y * yp.stride..][..w];
    let chroma = |y: usize| {
        let cy = y >> ch;
        (&up.data[cy * up.stride..][..cwidth], &vp.data[cy * vp.stride..][..cwidth])
    };
    let stride = dst.planes[0].stride;
    // 4:2:0: two rows share a chroma row and are converted together.
    let pairs = cw == 1 && ch == 1;
    let rows = band_rows(h, w * h, 2);
    let band = |(i, band): (usize, &mut [u8])| {
        for (j, two) in band.chunks_mut(2 * stride).enumerate() {
            let y = i * rows + 2 * j;
            let (u, v) = chroma(y);
            let (row0, row1) = two.split_at_mut(stride);
            if row1.is_empty() {
                kernels::yuv_to_rgb_row(&k, luma(y), u, v, cw, row0, lay);
            } else if pairs {
                kernels::yuv_to_rgb_row_pair(&k, [luma(y), luma(y + 1)], u, v, [row0, row1], lay);
            } else {
                kernels::yuv_to_rgb_row(&k, luma(y), u, v, cw, row0, lay);
                let (u, v) = chroma(y + 1);
                kernels::yuv_to_rgb_row(&k, luma(y + 1), u, v, cw, row1, lay);
            }
        }
    };
    if rows >= h {
        band((0, &mut dst.planes[0].data));
    } else {
        crate::par::run_tasks(dst.planes[0].data.chunks_mut(rows * stride).enumerate().collect(), band);
    }
}

/// The Y, U and V rows of one band.
type YuvBand<'a> = ((&'a mut [u8], &'a mut [u8]), &'a mut [u8]);

fn rgb8_to_yuv8(src: &VideoFrame, dst: &mut VideoFrame, lay: RgbLayout) {
    let k = Rgb2Yuv::new(&dst.color);
    let d = dst.format.desc();
    let (cw, ch) = (d.log2_cw as usize, d.log2_ch as usize);
    let (w, h) = (src.width, src.height);
    let sp = &src.planes[0];
    let bh = 1usize << ch;
    let cwidth = dst.format.plane_width(1, w);
    let (ystride, ustride, vstride) = (dst.planes[0].stride, dst.planes[1].stride, dst.planes[2].stride);
    let rows = band_rows(h, w * h, bh);
    let src_row = |y: usize| &sp.data[y * sp.stride..][..w * lay.bpp];
    let [py, pu, pv] = &mut dst.planes[..] else { return };

    // One band: for every chroma row, the luma rows it covers and then the chroma
    // itself, so that each source row is still in cache when it is read again.
    let work = |(i, ((yb, ub), vb)): (usize, YuvBand)| {
        let luma = yb.chunks_mut(ystride * bh);
        let chroma = ub.chunks_exact_mut(ustride).zip(vb.chunks_exact_mut(vstride));
        for (c, (yrows, (urow, vrow))) in luma.zip(chroma).enumerate() {
            let y0 = i * rows + c * bh;
            let mut block: [&[u8]; 4] = [&[]; 4];
            let mut n = 0;
            for (r, yrow) in yrows.chunks_exact_mut(ystride).enumerate() {
                block[n] = src_row(y0 + r);
                kernels::rgb_to_y_row(&k, block[n], lay, &mut yrow[..w]);
                n += 1;
            }
            kernels::rgb_to_uv_row(&k, &block[..n], lay, cw, w, &mut urow[..cwidth], &mut vrow[..cwidth]);
        }
    };
    if rows >= h {
        work((0, ((&mut py.data, &mut pu.data), &mut pv.data)));
    } else {
        let luma = py.data.chunks_mut(rows * ystride);
        let chroma = pu.data.chunks_mut((rows >> ch) * ustride).zip(pv.data.chunks_mut((rows >> ch) * vstride));
        let bands = luma.zip(chroma).map(|(y, (u, v))| ((y, u), v)).enumerate();
        crate::par::run_tasks(bands.collect(), work);
    }
}

fn rgb8_to_gray8(src: &VideoFrame, dst: &mut VideoFrame, lay: RgbLayout) {
    let k = Rgb2Yuv::luma_only(&dst.color);
    let (w, h) = (src.width, src.height);
    let sp = &src.planes[0];
    let stride = dst.planes[0].stride;
    for_bands(&mut dst.planes[0].data, stride, h, w * h, |y, row| {
        kernels::rgb_to_y_row(&k, &sp.data[y * sp.stride..][..w * lay.bpp], lay, &mut row[..w]);
    });
}

fn rgb8_shuffle(src: &VideoFrame, dst: &mut VideoFrame, sl: RgbLayout, dl: RgbLayout) {
    let (w, h) = (src.width, src.height);
    let sp = &src.planes[0];
    let stride = dst.planes[0].stride;
    for_bands(&mut dst.planes[0].data, stride, h, w * h, |y, row| {
        kernels::shuffle_row(&sp.data[y * sp.stride..][..w * sl.bpp], sl, &mut row[..w * dl.bpp], dl);
    });
}

fn nv_to_yuv420p(src: &VideoFrame, dst: &mut VideoFrame) {
    let (w, h) = (src.width, src.height);
    copy_plane(&src.planes[0], &mut dst.planes[0], w, h);
    let cw = w.div_ceil(2);
    let sp = &src.planes[1];
    let [_, pu, pv] = &mut dst.planes[..] else { return };
    let (first, second) = if src.format == PixelFormat::Nv21 { (pv, pu) } else { (pu, pv) };
    let rows = first.data.chunks_exact_mut(first.stride).zip(second.data.chunks_exact_mut(second.stride));
    for (y, (a, b)) in rows.enumerate() {
        kernels::deinterleave_row(&sp.data[y * sp.stride..][..cw * 2], &mut a[..cw], &mut b[..cw]);
    }
}

fn yuv420p_to_nv(src: &VideoFrame, dst: &mut VideoFrame) {
    let (w, h) = (src.width, src.height);
    copy_plane(&src.planes[0], &mut dst.planes[0], w, h);
    let cw = w.div_ceil(2);
    let (first, second) = if dst.format == PixelFormat::Nv21 {
        (&src.planes[2], &src.planes[1])
    } else {
        (&src.planes[1], &src.planes[2])
    };
    let dp = &mut dst.planes[1];
    for (y, row) in dp.data.chunks_exact_mut(dp.stride).enumerate() {
        let (a, b) = (&first.data[y * first.stride..][..cw], &second.data[y * second.stride..][..cw]);
        kernels::interleave_row(a, b, &mut row[..cw * 2]);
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
        matrix: of_samples(src.format, src.color).matrix,
    };
    let depth = d.depth as u32;
    let maxv = ((1u32 << depth) - 1) as f32;
    let full = of_samples(src.format, src.color).is_full();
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
                        _ if wide => it.c[0][o + x] = rd(r, x, true) / maxv,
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
                        it.c[c][y * w + x] = rd(r, x, wide) / maxv;
                    }
                }
            }
            if let Some(a) = it.a.as_mut() {
                let p = &src.planes[3];
                for y in 0..h {
                    for x in 0..w {
                        a[y * w + x] = rd(&p.data[y * p.stride..], x, wide) / maxv;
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
                    // the slot behind the last pixel (as swscale fills it)
                    row[w * 2 + yo] = 128;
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
                        _ if wide => wr(row, x, true, v * maxv, maxv),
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
            if let Some(RgbLayout { r: ro, g: go, b: bo, a: ao, bpp }) = dst_layout(fmt) {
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
                        wr(row, x, wide, it.c[c][y * w + x] * maxv, maxv);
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
        PixelKind::Palette => {
            // (made of `bgr8`, see `with_fixed_palette`)
            return Err(Error::unsupported("conversion to a palette"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Errors of the last row go on in the next picture, and equal pictures therefore differ.
    #[test]
    fn an_alpha_plane_more_or_less() {
        let all = PixelFormat::ALL;
        let mut pairs = 0;
        for (&a, &b) in all.iter().flat_map(|a| all.iter().map(move |b| (a, b))) {
            if !only_alpha(a, b) {
                continue;
            }
            pairs += 1;
            let mut src = VideoFrame::new(a, 7, 5);
            let max = (1u32 << a.desc().depth) - 1;
            for (p, plane) in src.planes.iter_mut().enumerate() {
                let wide = a.desc().depth > 8;
                let mut x = 77 + p as u32;
                for c in plane.data.chunks_mut(if wide { 2 } else { 1 }) {
                    x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    c.copy_from_slice(&((x >> 8) & max).to_le_bytes()[..c.len()]);
                }
            }
            // the long way round
            let mut want = VideoFrame::new(b, 7, 5);
            pack(unpack(&src).unwrap(), &mut want).unwrap();
            for got in [convert(&src, b).unwrap(), convert_owned(src.clone(), b).unwrap()] {
                assert_eq!(got.format, b);
                assert_eq!(got.planes.len(), want.planes.len());
                for (g, w) in got.planes.iter().zip(&want.planes) {
                    assert!(g.stride == w.stride && g.data == w.data, "{a} to {b}");
                }
            }
        }
        assert!(pairs >= 16, "{pairs}");
    }

    #[test]
    fn small_rgb_diffuses_from_picture_to_picture() {
        let mut gray = VideoFrame::new(PixelFormat::Rgb24, 64, 9);
        gray.planes[0].data.fill(100);
        let mut stream = Converter::default();
        let first = stream.convert(&gray, PixelFormat::Bgr8).unwrap();
        let second = stream.convert(&gray, PixelFormat::Bgr8).unwrap();
        assert_eq!(first.planes[0].data, convert(&gray, PixelFormat::Bgr8).unwrap().planes[0].data);
        assert_ne!(first.planes[0].data, second.planes[0].data);
        // a palette is the same with the colours written down
        let pal = convert(&gray, PixelFormat::Pal8).unwrap();
        assert_eq!((pal.format, &pal.planes[0].data), (PixelFormat::Pal8, &first.planes[0].data));
        assert_eq!(
            convert(&pal, PixelFormat::Rgb24).unwrap().planes[0].data,
            convert(&first, PixelFormat::Rgb24).unwrap().planes[0].data
        );
        // the mean stays, whichever way the levels go
        let wide = convert(&second, PixelFormat::Rgb24).unwrap();
        let mean = wide.planes[0].data.iter().map(|&v| v as usize).sum::<usize>() / wide.planes[0].data.len();
        assert!((96..=104).contains(&mean), "{mean}");
    }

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
            let subsampled = d.log2_cw > 0 || d.log2_ch > 0;
            // (one byte per pixel: see `small_rgb_diffuses_from_picture_to_picture`)
            let dithered = sws::small_rgb(fmt).is_some();
            let lossy = subsampled || fmt.is_gray() || matches!(d.kind, PixelKind::Palette) || dithered;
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

    struct Rng(u64);
    impl Rng {
        fn byte(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as u8
        }
    }

    fn random(fmt: PixelFormat, w: usize, h: usize, seed: u64) -> VideoFrame {
        let mut rng = Rng(seed | 1);
        let mut f = VideoFrame::new(fmt, w, h);
        for p in &mut f.planes {
            p.data.iter_mut().for_each(|b| *b = rng.byte());
        }
        f
    }

    /// The floating point path, whatever fast path exists for the pair.
    fn generic(src: &VideoFrame, fmt: PixelFormat, color: ColorInfo) -> VideoFrame {
        let mut dst = VideoFrame::new(fmt, src.width, src.height);
        dst.color = resolve_dst_color(src, color);
        pack(unpack(src).unwrap(), &mut dst).unwrap();
        dst
    }

    fn plane_diff(a: &VideoFrame, b: &VideoFrame) -> i32 {
        assert_eq!(a.planes.len(), b.planes.len());
        let diff = |(p, q): (&Plane, &Plane)| {
            assert_eq!(p.data.len(), q.data.len());
            p.data.iter().zip(&q.data).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap_or(0)
        };
        a.planes.iter().zip(&b.planes).map(diff).max().unwrap()
    }

    /// Odd sizes, sizes below one vector, and one picture large enough for bands.
    const SIZES: [(usize, usize); 7] = [(1, 1), (2, 3), (5, 2), (17, 9), (33, 18), (131, 67), (2051, 1027)];
    const YUV: [PixelFormat; 6] = [
        PixelFormat::Yuv420p,
        PixelFormat::Yuv422p,
        PixelFormat::Yuv444p,
        PixelFormat::Yuv440p,
        PixelFormat::Yuv411p,
        PixelFormat::Yuv410p,
    ];
    const RGB: [PixelFormat; 6] = [
        PixelFormat::Rgb24,
        PixelFormat::Bgr24,
        PixelFormat::Rgba,
        PixelFormat::Bgra,
        PixelFormat::Argb,
        PixelFormat::Abgr,
    ];

    #[test]
    fn yuv_to_rgb_frames_match_the_scalar_formula() {
        assert!(SIZES.iter().any(|(w, h)| w * h >= PAR_THRESHOLD.max(2 * BAND_PIXELS)), "no size exercises the bands");
        for (n, &(w, h)) in SIZES.iter().enumerate() {
            for (m, &yuv) in YUV.iter().enumerate() {
                let rgb = RGB[(n + m) % RGB.len()];
                // (odd heights and the rarer subsamplings go through the scaler)
                let h = h + h % 2;
                if m > 2 {
                    continue;
                }
                let mut src = random(yuv, w, h, (n * 16 + m) as u64 + 99);
                src.color.matrix = [ColorMatrix::Bt601, ColorMatrix::Bt709, ColorMatrix::Bt2020][m % 3];
                src.color.range = if n % 2 == 0 { ColorRange::Limited } else { ColorRange::Full };
                let got = convert(&src, rgb).unwrap();
                // reference: the scalar kernel, one row at a time
                let (k, lay, d) = (Yuv2Rgb::new(&src.color, yuv_model(&src)), layout(rgb).unwrap(), yuv.desc());
                let cwidth = yuv.plane_width(1, w);
                let mut want = vec![0u8; w * h * lay.bpp];
                for (y, row) in want.chunks_exact_mut(w * lay.bpp).enumerate() {
                    let cy = y >> d.log2_ch;
                    let (yr, ur, vr) = (
                        &src.planes[0].data[y * w..][..w],
                        &src.planes[1].data[cy * cwidth..],
                        &src.planes[2].data[cy * cwidth..],
                    );
                    kernels::yuv_to_rgb_row_scalar(&k, yr, ur, vr, d.log2_cw as usize, row, lay, 0);
                }
                assert!(got.planes[0].data == want, "{yuv} -> {rgb} {w}x{h}");
            }
        }
    }

    #[test]
    fn rgb_to_yuv_frames_match_the_scalar_formula() {
        for (n, &(w, h)) in SIZES.iter().enumerate() {
            // (subsampled chroma and full range go through the scaler)
            for (m, yuv) in [PixelFormat::Yuv444p; 6].into_iter().enumerate() {
                let rgb = RGB[(n + 2 * m + 1) % RGB.len()];
                let src = random(rgb, w, h, (n * 16 + m) as u64 + 7);
                let color = ColorInfo {
                    matrix: [ColorMatrix::Bt709, ColorMatrix::Bt601, ColorMatrix::Bt2020][m % 3],
                    range: ColorRange::Limited,
                    ..ColorInfo::UNSPECIFIED
                };
                let got = convert_with(&src, yuv, color).unwrap();
                let (k, lay, d) = (Rgb2Yuv::new(&got.color), layout(rgb).unwrap(), yuv.desc());
                let (cwidth, cheight) = (yuv.plane_width(1, w), yuv.plane_height(1, h));
                let src_row = |y: usize| &src.planes[0].data[y * w * lay.bpp..][..w * lay.bpp];
                let mut want = [vec![0u8; w * h], vec![0u8; cwidth * cheight], vec![0u8; cwidth * cheight]];
                for (y, row) in want[0].chunks_exact_mut(w).enumerate() {
                    kernels::rgb_to_y_row_scalar(&k, src_row(y), lay, row, 0);
                }
                let [_, wu, wv] = &mut want;
                for (cy, (ur, vr)) in wu.chunks_exact_mut(cwidth).zip(wv.chunks_exact_mut(cwidth)).enumerate() {
                    let y0 = cy << d.log2_ch;
                    let rows: Vec<&[u8]> = (y0..(y0 + (1 << d.log2_ch)).min(h)).map(src_row).collect();
                    kernels::rgb_to_uv_row_scalar(&k, &rows, lay, d.log2_cw as usize, w, ur, vr, 0);
                }
                for p in 0..3 {
                    assert!(got.planes[p].data == want[p], "{rgb} -> {yuv} {w}x{h} plane {p}");
                }
            }
        }
    }

    #[test]
    fn table_paths_reproduce_the_generic_path() {
        let limited = ColorInfo { range: ColorRange::Limited, ..ColorInfo::UNSPECIFIED };
        for (n, &(w, h)) in SIZES[..6].iter().enumerate() {
            // range changes: the scaler's arithmetic, never far from the exact value
            for (from, to) in [(ColorRange::Limited, ColorRange::Full), (ColorRange::Full, ColorRange::Limited)] {
                let mut src = random(PixelFormat::Yuv444p, w, h, n as u64 + 57);
                src.color.range = from;
                let color = ColorInfo { range: to, ..ColorInfo::UNSPECIFIED };
                let got = convert_with(&src, src.format, color).unwrap();
                let want = generic(&src, src.format, color);
                assert_eq!(got.color, want.color);
                assert!(plane_diff(&got, &want) <= 1, "{from:?} -> {to:?} {w}x{h}");
            }
            // gray
            let mut yuv = random(PixelFormat::Yuv420p, w, h, n as u64 + 77);
            yuv.color = limited;
            let got = convert(&yuv, PixelFormat::Gray8).unwrap();
            assert_eq!(plane_diff(&got, &generic(&yuv, PixelFormat::Gray8, ColorInfo::UNSPECIFIED)), 0);
            let gray = random(PixelFormat::Gray8, w, h, n as u64 + 78);
            for fmt in [PixelFormat::Rgb24, PixelFormat::Bgra, PixelFormat::Yuv420p, PixelFormat::Yuv444p] {
                for color in [ColorInfo::UNSPECIFIED, ColorInfo::full_range()] {
                    let (got, want) = (convert_with(&gray, fmt, color).unwrap(), generic(&gray, fmt, color));
                    assert_eq!(got.color, want.color);
                    assert!(plane_diff(&got, &want) <= 1, "gray -> {fmt} {w}x{h}");
                }
            }
            let rgb = random(PixelFormat::Rgb24, w, h, n as u64 + 79);
            let got = convert(&rgb, PixelFormat::Gray8).unwrap();
            assert!(plane_diff(&got, &generic(&rgb, PixelFormat::Gray8, ColorInfo::UNSPECIFIED)) <= 1);
        }
    }

    #[test]
    fn semi_planar_goes_through_yuv420p() {
        for (n, &(w, h)) in SIZES[..6].iter().enumerate() {
            let yuv = random(PixelFormat::Yuv420p, w, h, n as u64 + 5);
            let rgb = random(PixelFormat::Rgb24, w, h, n as u64 + 6);
            for nv in [PixelFormat::Nv12, PixelFormat::Nv21] {
                let semi = convert(&yuv, nv).unwrap();
                let (ui, vi) = if nv == PixelFormat::Nv12 { (0, 1) } else { (1, 0) };
                let cw = w.div_ceil(2);
                for (i, pair) in semi.planes[1].data.chunks_exact(2).enumerate() {
                    assert_eq!((pair[ui], pair[vi]), (yuv.planes[1].data[i], yuv.planes[2].data[i]), "{nv} {w}x{h}");
                }
                assert_eq!(semi.planes[1].data.len(), 2 * cw * h.div_ceil(2));
                let back = convert(&semi, PixelFormat::Yuv420p).unwrap();
                assert_eq!(plane_diff(&back, &yuv), 0);
                // NV ⇄ RGB and NV ⇄ other planar layouts equal the YUV420P results
                // (RGB only where the width is a multiple of 16: the others are scaled)
                let b = convert(&semi, PixelFormat::Yuv444p).unwrap();
                assert_eq!(plane_diff(&b, &convert(&yuv, PixelFormat::Yuv444p).unwrap()), 0);
                let full = ColorInfo { range: ColorRange::Full, matrix: ColorMatrix::Bt709, ..ColorInfo::UNSPECIFIED };
                let c = convert_with(&rgb, nv, full).unwrap();
                assert_eq!(c.color, convert_with(&rgb, PixelFormat::Yuv420p, full).unwrap().color);
                let c = convert(&c, PixelFormat::Yuv420p).unwrap();
                // (as in swscale, only planar output has the rounding of `Params::high_halves`)
                let most = u8::from(sws::Params::usual().high_halves);
                let diff = plane_diff(&c, &convert_with(&rgb, PixelFormat::Yuv420p, full).unwrap());
                assert!(diff <= most.into(), "{nv} {w}x{h}: {diff}");
            }
        }
        let yuv = random(PixelFormat::Yuv420p, 48, 20, 5);
        let semi = convert(&yuv, PixelFormat::Nv21).unwrap();
        let a = convert(&semi, PixelFormat::Bgra).unwrap();
        assert_eq!(plane_diff(&a, &convert(&yuv, PixelFormat::Bgra).unwrap()), 0);
    }

    #[test]
    fn short_planes_are_rejected() {
        let mut f = random(PixelFormat::Yuv420p, 16, 16, 3);
        f.planes[2].data.truncate(10);
        assert!(convert(&f, PixelFormat::Rgb24).is_err());
        let mut f = random(PixelFormat::Rgb24, 16, 16, 3);
        f.planes[0].data.to_mut().pop();
        assert!(convert(&f, PixelFormat::Yuv420p).is_err());
        assert!(convert(&f, PixelFormat::Bgra).is_err());
    }

    #[test]
    fn padded_strides_are_honoured() {
        let tight = random(PixelFormat::Yuv420p, 37, 21, 11);
        let mut padded = tight.clone();
        for (i, p) in padded.planes.iter_mut().enumerate() {
            let (rb, rows) = (PixelFormat::Yuv420p.plane_row_bytes(i, 37), PixelFormat::Yuv420p.plane_height(i, 21));
            let stride = rb + 11;
            let mut data = vec![0xa5u8; stride * rows];
            for y in 0..rows {
                data[y * stride..y * stride + rb].copy_from_slice(&tight.planes[i].data[y * rb..(y + 1) * rb]);
            }
            *p = Plane { data: data.into(), stride };
        }
        for fmt in [PixelFormat::Rgb24, PixelFormat::Yuv444p, PixelFormat::Nv12, PixelFormat::Gray8] {
            let (a, b) = (convert(&tight, fmt).unwrap(), convert(&padded, fmt).unwrap());
            assert_eq!(plane_diff(&a, &b), 0, "{fmt}");
        }
        let rgb = convert(&tight, PixelFormat::Rgba).unwrap();
        let mut wide = rgb.clone();
        let stride = 37 * 4 + 8;
        let mut data = vec![0x5au8; stride * 21];
        for y in 0..21 {
            data[y * stride..y * stride + 148].copy_from_slice(&rgb.planes[0].data[y * 148..(y + 1) * 148]);
        }
        wide.planes[0] = Plane { data: data.into(), stride };
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Bgr24, PixelFormat::Gray8, PixelFormat::Nv21] {
            assert_eq!(plane_diff(&convert(&rgb, fmt).unwrap(), &convert(&wide, fmt).unwrap()), 0, "{fmt}");
        }
    }
}
