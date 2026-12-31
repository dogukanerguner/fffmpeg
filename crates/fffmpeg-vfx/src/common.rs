//! Plumbing shared by every filter of this crate: option access with aliases, the
//! single-input/single-output filter adapter and row-parallel plane helpers.
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{
    Error, Filter, FilterDesc, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, Plane, Registry, Result,
    VideoFrame,
};
use rayon::prelude::*;

// ---------------------------------------------------------------------------------------
// Pixel format groups (ordered by preference: the graph converts to the closest one).
// ---------------------------------------------------------------------------------------

/// 8-bit planar YUV without alpha.
pub const YUV8: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuv410p,
    PixelFormat::Yuv411p,
    PixelFormat::Yuv440p,
];
/// 8-bit planar YUV with alpha.
pub const YUVA8: &[PixelFormat] = &[PixelFormat::Yuva420p, PixelFormat::Yuva422p, PixelFormat::Yuva444p];
/// 10-bit planar YUV.
pub const YUV10: &[PixelFormat] = &[PixelFormat::Yuv420p10le, PixelFormat::Yuv422p10le, PixelFormat::Yuv444p10le];
/// 12-bit planar YUV.
pub const YUV12: &[PixelFormat] = &[PixelFormat::Yuv420p12le, PixelFormat::Yuv422p12le, PixelFormat::Yuv444p12le];
/// 8-bit packed RGB (with and without alpha).
pub const RGB8: &[PixelFormat] = &[
    PixelFormat::Rgb24,
    PixelFormat::Bgr24,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Argb,
    PixelFormat::Abgr,
];
/// 8-bit planar RGB.
pub const GBR8: &[PixelFormat] = &[PixelFormat::Gbrp, PixelFormat::Gbrap];
pub const YUVA10: &[PixelFormat] = &[PixelFormat::Yuva420p10le, PixelFormat::Yuva422p10le, PixelFormat::Yuva444p10le];
pub const YUVA12: &[PixelFormat] = &[PixelFormat::Yuva422p12le, PixelFormat::Yuva444p12le];
pub const GRAY_DEEP: &[PixelFormat] = &[PixelFormat::Gray10le, PixelFormat::Gray12le];
pub const GBR_DEEP: &[PixelFormat] =
    &[PixelFormat::Gbrp10le, PixelFormat::Gbrap10le, PixelFormat::Gbrp12le, PixelFormat::Gbrap12le];

/// Concatenate format groups into the `Vec` that `accepted_pix_fmts` wants.
pub fn fmts(groups: &[&[PixelFormat]]) -> Vec<PixelFormat> {
    groups.iter().flat_map(|g| g.iter().copied()).collect()
}

/// Every 8-bit planar YUV format (with and without alpha) plus `gray`.
pub fn yuv8_gray() -> Vec<PixelFormat> {
    fmts(&[YUV8, YUVA8, &[PixelFormat::Gray8]])
}

/// Every 8-bit *planar* format where each plane is one byte per sample:
/// planar YUV(A), gray, GBR(A)P. Plane-wise filters (blur, median, ...) accept these.
pub fn planar8() -> Vec<PixelFormat> {
    fmts(&[YUV8, YUVA8, &[PixelFormat::Gray8], GBR8])
}

/// `a * b + c` the way the reference build evaluates it: fused on Apple's AArch64 (Clang
/// contracts the expression), separate operations elsewhere (also in the builds for AArch64
/// Linux, which GCC makes).
#[inline(always)]
pub(crate) fn madd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
    {
        a * b + c
    }
}

/// Planar YUV and grey with 16 bits.
pub const DEEPEST: &[PixelFormat] =
    &[PixelFormat::Yuv420p16le, PixelFormat::Yuv422p16le, PixelFormat::Yuv444p16le, PixelFormat::Gray16le];

/// [`planar8`] and the same with 10 and 12 bits.
pub fn planar() -> Vec<PixelFormat> {
    fmts(&[&planar8(), YUV10, YUV12, YUVA10, YUVA12, GRAY_DEEP, GBR_DEEP])
}

/// (width, height) of plane `p` of a `w`×`h` picture.
#[inline]
pub fn plane_dims(fmt: PixelFormat, p: usize, w: usize, h: usize) -> (usize, usize) {
    (fmt.plane_width(p, w), fmt.plane_height(p, h))
}

/// Is plane `p` a chroma plane (U/V of a YUV format)?
#[inline]
pub fn is_chroma_plane(fmt: PixelFormat, p: usize) -> bool {
    fmt.is_yuv() && (p == 1 || p == 2)
}

// ---------------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------------

/// First present option among `names` (long name and its aliases).
pub fn opt<'a>(o: &'a Options, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|n| o.get(n))
}

/// String option with a default.
pub fn opt_str<'a>(o: &'a Options, names: &[&str], default: &'a str) -> &'a str {
    opt(o, names).unwrap_or(default)
}

/// Numeric option. Like ffmpeg, the value may be a constant expression (`1/3`, `PI/2`).
pub fn opt_f64(o: &Options, names: &[&str], default: f64) -> Result<f64> {
    match opt(o, names) {
        None => Ok(default),
        Some(v) => parse_num(v).map_err(|_| Error::arg(format!("invalid value '{v}' for option '{}'", names[0]))),
    }
}

/// Numeric option checked against `[min, max]` (ffmpeg rejects out-of-range values).
pub fn opt_f64_range(o: &Options, names: &[&str], default: f64, min: f64, max: f64) -> Result<f64> {
    let v = opt_f64(o, names, default)?;
    if v.is_nan() || v < min || v > max {
        return Err(Error::arg(format!("value {v} for option '{}' is out of range [{min} - {max}]", names[0])));
    }
    Ok(v)
}

/// Integer option checked against `[min, max]`.
pub fn opt_i64_range(o: &Options, names: &[&str], default: i64, min: i64, max: i64) -> Result<i64> {
    Ok(opt_f64_range(o, names, default as f64, min as f64, max as f64)? as i64)
}

/// Integer option (truncating a constant expression).
pub fn opt_i64(o: &Options, names: &[&str], default: i64) -> Result<i64> {
    Ok(opt_f64(o, names, default as f64)? as i64)
}

/// Boolean option (`1`/`0`/`true`/`false`/`yes`/`no`/`on`/`off`).
pub fn opt_bool(o: &Options, names: &[&str], default: bool) -> Result<bool> {
    match opt(o, names) {
        None => Ok(default),
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "y" | "t" | "enable" | "enabled" => Ok(true),
            "0" | "false" | "no" | "off" | "n" | "f" | "disable" | "disabled" => Ok(false),
            _ => parse_num(v)
                .map(|x| x != 0.0)
                .map_err(|_| Error::arg(format!("invalid boolean '{v}' for option '{}'", names[0]))),
        },
    }
}

/// Named-constant option (`mode=send_field`); a plain integer is accepted too, as in ffmpeg.
pub fn opt_enum(o: &Options, names: &[&str], choices: &[(&str, i64)], default: i64) -> Result<i64> {
    match opt(o, names) {
        None => Ok(default),
        Some(v) => {
            let v = v.trim();
            if let Some((_, x)) = choices.iter().find(|(n, _)| *n == v) {
                return Ok(*x);
            }
            match v.parse::<i64>() {
                Ok(x) if choices.iter().any(|(_, c)| *c == x) => Ok(x),
                _ => Err(Error::arg(format!(
                    "invalid value '{v}' for option '{}' (expected one of: {})",
                    names[0],
                    choices.iter().map(|c| c.0).collect::<Vec<_>>().join(", ")
                ))),
            }
        }
    }
}

/// Flags option (`planes=0xf`, `flags=a+b`).
pub fn opt_flags(o: &Options, names: &[&str], choices: &[(&str, i64)], default: i64) -> Result<i64> {
    match opt(o, names) {
        None => Ok(default),
        Some(v) => {
            let mut acc = 0i64;
            for part in v.split(['+', '|']) {
                let part = part.trim();
                if part.is_empty() {
                    continue;
                }
                if let Some((_, x)) = choices.iter().find(|(n, _)| *n == part) {
                    acc |= *x;
                } else {
                    acc |= parse_int(part)
                        .ok_or_else(|| Error::arg(format!("invalid flag '{part}' for option '{}'", names[0])))?;
                }
            }
            Ok(acc)
        }
    }
}

/// Expression option, parsed against `vars`.
pub fn opt_expr(o: &Options, names: &[&str], default: &str, vars: &[&str]) -> Result<Expr> {
    let s = opt(o, names).unwrap_or(default);
    Expr::parse(s, vars).map_err(|e| Error::arg(format!("option '{}': {e}", names[0])))
}

/// Parse a constant numeric expression.
pub fn parse_num(s: &str) -> Result<f64> {
    let s = s.trim();
    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }
    if let Some(v) = parse_int(s) {
        return Ok(v as f64);
    }
    let v = fffmpeg_core::expr::eval_str(s, &[])?;
    if v.is_nan() {
        return Err(Error::arg(format!("'{s}' does not evaluate to a number")));
    }
    Ok(v)
}

/// Parse a decimal or `0x` hexadecimal integer.
pub fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(h, 16).ok()
    } else {
        s.parse::<i64>().ok()
    }
}

/// Reject options that the filter does not know (ffmpeg fails with "Option not found").
/// `enable` is tolerated: timeline support is the graph's business.
pub fn check_known(filter: &str, o: &Options, known: &[&str]) -> Result<()> {
    for (k, _) in o.iter() {
        if k != "enable" && !known.contains(&k) {
            return Err(Error::arg(format!("{filter}: option '{k}' not found")));
        }
    }
    Ok(())
}

/// A time option in seconds (`start_time=1.5`, `00:00:02.5`, `500ms`).
pub fn opt_time(o: &Options, names: &[&str], default: f64) -> Result<f64> {
    match opt(o, names) {
        None => Ok(default),
        Some(v) => match fffmpeg_core::rational::parse_time(v) {
            Some(us) => Ok(us as f64 / 1e6),
            None => parse_num(v).map_err(|_| Error::arg(format!("invalid duration '{v}' for option '{}'", names[0]))),
        },
    }
}

// ---------------------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------------------

/// Presentation time of a frame in seconds (`NAN` when it has no pts).
#[inline]
pub fn frame_time(f: &VideoFrame) -> f64 {
    match f.pts {
        Some(p) => fffmpeg_core::rational::ts_to_secs(p, f.time_base),
        None => f64::NAN,
    }
}

/// How a sample is stored: one byte, or two in little-endian order. Lets one loop work on
/// both (see [`by_depth`](crate::common::by_depth)).
pub trait Sample: Copy + Default + Send + Sync + 'static {
    fn get(self) -> i32;
    /// The low bits of `v`: clamp before.
    fn put(v: i32) -> Self;
    /// (All but 16-bit samples fit.)
    fn get16(self) -> i16;
    /// The average, rounded down.
    fn mean(self, o: Self) -> Self;
    /// The distance.
    fn dist(self, o: Self) -> i16;
    fn row(r: &[u8]) -> &[Self];
    fn row_mut(r: &mut [u8]) -> &mut [Self];
    /// The first `w` samples of row `y`.
    #[inline(always)]
    fn line(p: &Plane, y: usize, w: usize) -> &[Self] {
        &Self::row(&p.data[y * p.stride..])[..w]
    }
}

impl Sample for u8 {
    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn put(v: i32) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn get16(self) -> i16 {
        self as i16
    }
    #[inline(always)]
    fn mean(self, o: u8) -> u8 {
        ((self as u16 + o as u16) >> 1) as u8
    }
    #[inline(always)]
    fn dist(self, o: u8) -> i16 {
        self.abs_diff(o) as i16
    }
    #[inline(always)]
    fn row(r: &[u8]) -> &[u8] {
        r
    }
    #[inline(always)]
    fn row_mut(r: &mut [u8]) -> &mut [u8] {
        r
    }
}

impl Sample for [u8; 2] {
    #[inline(always)]
    fn get(self) -> i32 {
        u16::from_le_bytes(self) as i32
    }
    #[inline(always)]
    fn put(v: i32) -> [u8; 2] {
        (v as u16).to_le_bytes()
    }
    #[inline(always)]
    fn get16(self) -> i16 {
        i16::from_le_bytes(self)
    }
    #[inline(always)]
    fn mean(self, o: [u8; 2]) -> [u8; 2] {
        Self::put((self.get() + o.get()) >> 1)
    }
    #[inline(always)]
    fn dist(self, o: [u8; 2]) -> i16 {
        u16::from_le_bytes(self).abs_diff(u16::from_le_bytes(o)) as i16
    }
    #[inline(always)]
    fn row(r: &[u8]) -> &[[u8; 2]] {
        r.as_chunks().0
    }
    #[inline(always)]
    fn row_mut(r: &mut [u8]) -> &mut [[u8; 2]] {
        r.as_chunks_mut().0
    }
}

/// Evaluate an expression with `T` as the [`Sample`] type of a pixel format.
macro_rules! by_depth {
    ($format:expr, $t:ident => $body:expr) => {
        if $format.desc().depth > 8 {
            type $t = [u8; 2];
            $body
        } else {
            type $t = u8;
            $body
        }
    };
}
pub(crate) use by_depth;

/// The largest sample value of a format.
pub fn peak(fmt: PixelFormat) -> i32 {
    (1 << fmt.desc().depth) - 1
}

/// The samples of a plane without padding, whatever their size (`deep`: two bytes each).
pub fn samples(p: &Plane, w: usize, h: usize, deep: bool) -> Vec<u16> {
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        let line = &p.data[y * p.stride..];
        if deep {
            v.extend(line[..2 * w].as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes([b[0], b[1]])));
        } else {
            v.extend(line[..w].iter().map(|b| *b as u16));
        }
    }
    v
}

/// Write what [`samples`] read.
pub fn store(p: &mut Plane, w: usize, h: usize, deep: bool, v: &[u16]) {
    for (y, src) in v.chunks_exact(w.max(1)).take(h).enumerate() {
        let line = &mut p.data[y * p.stride..];
        if deep {
            line[..2 * w]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src)
                .for_each(|(d, s)| d.copy_from_slice(&s.to_le_bytes()));
        } else {
            line[..w].iter_mut().zip(src).for_each(|(d, s)| *d = *s as u8);
        }
    }
}

/// A new frame with the same geometry, format and properties as `src` (pixels zeroed).
pub fn like(src: &VideoFrame) -> VideoFrame {
    like_fmt(src, src.format)
}

/// A new zeroed frame of another format with `src`'s size and properties.
pub fn like_fmt(src: &VideoFrame, fmt: PixelFormat) -> VideoFrame {
    let mut f = VideoFrame::new(fmt, src.width, src.height);
    f.copy_props(src);
    f
}

/// Check that a pushed frame matches what was configured; a clear error instead of a panic.
pub fn check_frame(f: &VideoFrame, accepted: Option<&[PixelFormat]>) -> Result<()> {
    if let Some(a) = accepted {
        if !a.contains(&f.format) {
            return Err(Error::invalid(format!("unexpected pixel format {} on filter input", f.format)));
        }
    }
    let n = f.format.desc().planes as usize;
    if f.planes.len() < n || f.width == 0 || f.height == 0 {
        return Err(Error::invalid("malformed video frame on filter input"));
    }
    for p in 0..n {
        let rb = f.format.plane_row_bytes(p, f.width);
        let h = f.format.plane_height(p, f.height);
        let pl = &f.planes[p];
        if pl.stride < rb || pl.data.len() < pl.stride * h.saturating_sub(1) + rb {
            return Err(Error::invalid("video frame plane is smaller than its declared size"));
        }
        // Row helpers iterate `stride` sized chunks: make sure the last row is complete.
    }
    Ok(())
}

/// Make every plane's buffer exactly `stride * height` long so that chunked row iteration
/// sees all rows (decoders may hand out a short last row).
pub fn normalize_planes(f: &mut VideoFrame) {
    let n = f.format.desc().planes as usize;
    for p in 0..n.min(f.planes.len()) {
        let h = f.format.plane_height(p, f.height);
        let pl = &mut f.planes[p];
        let need = pl.stride * h;
        if pl.data.len() < need {
            pl.data.to_mut().resize(need, 0);
        }
    }
}

/// Planes smaller than this many bytes are processed on the calling thread.
pub const PAR_THRESHOLD: usize = 128 * 128;

/// Run `f(y, row)` for the first `h` rows of `plane`, in parallel for large planes.
/// `row` is `stride` bytes long (slice it to the visible width).
pub fn par_rows<F>(plane: &mut Plane, h: usize, f: F)
where
    F: Fn(usize, &mut [u8]) + Sync + Send,
{
    let stride = plane.stride.max(1);
    if stride * h >= PAR_THRESHOLD {
        plane.data.par_chunks_mut(stride).take(h).enumerate().for_each(|(y, r)| f(y, r));
    } else {
        plane.data.chunks_mut(stride).take(h).enumerate().for_each(|(y, r)| f(y, r));
    }
}

/// Like [`par_rows`] but also hands out the matching source row: `f(y, src_row, dst_row)`.
pub fn par_rows2<F>(src: &Plane, dst: &mut Plane, h: usize, f: F)
where
    F: Fn(usize, &[u8], &mut [u8]) + Sync + Send,
{
    let ds = dst.stride.max(1);
    let ss = src.stride.max(1);
    let sdata = &src.data;
    let row = |y: usize, d: &mut [u8]| {
        let s = &sdata[y * ss..(y * ss + ss).min(sdata.len())];
        f(y, s, d)
    };
    if ds * h >= PAR_THRESHOLD {
        dst.data.par_chunks_mut(ds).take(h).enumerate().for_each(|(y, r)| row(y, r));
    } else {
        dst.data.chunks_mut(ds).take(h).enumerate().for_each(|(y, r)| row(y, r));
    }
}

/// Run `f(first_row, band)` over horizontal bands of `band_rows` rows, in parallel.
/// Useful when a worker needs per-thread scratch state or neighbouring rows of the output.
pub fn par_bands<F>(plane: &mut Plane, h: usize, band_rows: usize, f: F)
where
    F: Fn(usize, &mut [u8]) + Sync + Send,
{
    let stride = plane.stride.max(1);
    let band_rows = band_rows.max(1);
    let end = (stride * h).min(plane.data.len());
    let data = &mut plane.data[..end];
    if end >= PAR_THRESHOLD {
        data.par_chunks_mut(stride * band_rows).enumerate().for_each(|(i, b)| f(i * band_rows, b));
    } else {
        data.chunks_mut(stride * band_rows).enumerate().for_each(|(i, b)| f(i * band_rows, b));
    }
}

/// A good band height for `h` rows on the current thread pool.
pub fn band_rows(h: usize) -> usize {
    let t = rayon::current_num_threads().max(1);
    (h / (t * 4)).max(8)
}

/// Apply a 256-entry lookup table to the first `w` bytes of the first `h` rows.
pub fn apply_lut(plane: &mut Plane, w: usize, h: usize, lut: &[u8; 256]) {
    par_rows(plane, h, |_, row| {
        for v in &mut row[..w] {
            *v = lut[*v as usize];
        }
    });
}

/// Replace the samples of the first `h` rows with those of a table that has an entry for
/// every value of the format's depth (larger samples use the last one).
pub fn apply_table(plane: &mut Plane, w: usize, h: usize, deep: bool, lut: &[u16]) {
    let last = lut.len().saturating_sub(1);
    if deep {
        par_rows(plane, h, |_, row| {
            for v in &mut <[u8; 2]>::row_mut(row)[..w] {
                *v = lut[(u16::from_le_bytes(*v) as usize).min(last)].to_le_bytes();
            }
        });
    } else {
        par_rows(plane, h, |_, row| {
            for v in &mut row[..w] {
                *v = lut[(*v as usize).min(last)] as u8;
            }
        });
    }
}

/// Set every sample of a plane to `v`.
pub fn fill_plane(plane: &mut Plane, w: usize, h: usize, deep: bool, v: i32) {
    if deep {
        par_rows(plane, h, |_, row| <[u8; 2]>::row_mut(row)[..w].fill(Sample::put(v)));
    } else {
        par_rows(plane, h, |_, row| row[..w].fill(v as u8));
    }
}

#[inline(always)]
pub fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

// ---------------------------------------------------------------------------------------
// Single video input → single video output adapter
// ---------------------------------------------------------------------------------------

/// A filter with one video input and one video output. Wrap with [`wrap`] to get a
/// [`Filter`]; the adapter validates incoming frames and takes care of the pad plumbing.
pub trait VideoFilter: Send {
    /// Accepted input formats (`None` = anything).
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        None
    }
    /// Set up for the input link; return the output link.
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        Ok(input.clone())
    }
    /// Process one frame; push zero or more frames to `out`.
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()>;
    /// End of stream: emit buffered frames.
    fn flush(&mut self, _out: &mut Vec<VideoFrame>) -> Result<()> {
        Ok(())
    }
    /// See [`Filter::abandon`].
    fn abandon(&mut self) {}
    fn command(&mut self, _name: &str, _arg: &str) -> Result<()> {
        Err(Error::unsupported("filter does not accept commands"))
    }
}

struct Adapter<T: VideoFilter> {
    inner: T,
    formats: Option<Vec<PixelFormat>>,
    scratch: Vec<VideoFrame>,
    flushed: bool,
}

impl<T: VideoFilter> Adapter<T> {
    fn drain(&mut self, out: &mut FilterOutput) {
        out.extend(self.scratch.drain(..).map(|f| (0, Frame::Video(f))));
    }
    fn finish(&mut self, out: &mut FilterOutput) -> Result<()> {
        if !self.flushed {
            self.flushed = true;
            self.inner.flush(&mut self.scratch)?;
            self.drain(out);
        }
        Ok(())
    }
}

impl<T: VideoFilter> Filter for Adapter<T> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        self.formats.clone()
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let input = inputs.first().ok_or_else(|| Error::arg("filter needs one video input"))?;
        if input.media != MediaType::Video {
            return Err(Error::arg("filter needs a video input"));
        }
        if input.width == 0 || input.height == 0 {
            return Err(Error::arg("filter input has no picture size"));
        }
        if let Some(f) = &self.formats {
            if !f.contains(&input.pix_fmt) {
                return Err(Error::arg(format!("pixel format {} is not supported by this filter", input.pix_fmt)));
            }
        }
        Ok(vec![self.inner.configure(input)?])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if pad != 0 {
            return Err(Error::arg("filter has a single input"));
        }
        let mut frame = frame.into_video()?;
        check_frame(&frame, self.formats.as_deref())?;
        normalize_planes(&mut frame);
        self.inner.filter(frame, &mut self.scratch)?;
        self.drain(out);
        Ok(())
    }
    fn abandon(&mut self) {
        self.inner.abandon();
    }
    fn input_eof(&mut self, _pad: usize, out: &mut FilterOutput) -> Result<()> {
        self.finish(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.finish(out)
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        self.inner.command(name, arg)
    }
}

/// Box a [`VideoFilter`] as a graph [`Filter`].
pub fn wrap<T: VideoFilter + 'static>(inner: T) -> Box<dyn Filter> {
    let formats = inner.formats();
    Box::new(Adapter { inner, formats, scratch: Vec::new(), flushed: false })
}

/// Register a video → video filter.
pub fn add(
    reg: &mut Registry,
    name: &'static str,
    description: &'static str,
    positional: &'static [&'static str],
    make: fn(&Options) -> Result<Box<dyn Filter>>,
) {
    reg.add_filter(FilterDesc { name, description, positional, make, signature: "V->V" });
}

/// Register a filter with an explicit signature (`"VV->V"` ...).
pub fn add_sig(
    reg: &mut Registry,
    name: &'static str,
    description: &'static str,
    positional: &'static [&'static str],
    signature: &'static str,
    make: fn(&Options) -> Result<Box<dyn Filter>>,
) {
    reg.add_filter(FilterDesc { name, description, positional, make, signature });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        let o = Options::parse("a=1/4:b=0x10:c=yes:d=PI", ':');
        assert_eq!(opt_f64(&o, &["a"], 0.0).unwrap(), 0.25);
        assert_eq!(opt_i64(&o, &["b"], 0).unwrap(), 16);
        assert!(opt_bool(&o, &["c"], false).unwrap());
        assert!((opt_f64(&o, &["d"], 0.0).unwrap() - std::f64::consts::PI).abs() < 1e-12);
        assert_eq!(opt_f64(&o, &["zz", "z"], 7.0).unwrap(), 7.0);
        assert!(opt_f64_range(&o, &["b"], 0.0, 0.0, 4.0).is_err());
        assert!(check_known("x", &o, &["a", "b", "c"]).is_err());
        assert!(check_known("x", &o, &["a", "b", "c", "d"]).is_ok());
        assert_eq!(opt_enum(&o, &["m"], &[("in", 0), ("out", 1)], 1).unwrap(), 1);
        let o = Options::parse("m=out:f=a+0x4", ':');
        assert_eq!(opt_enum(&o, &["m"], &[("in", 0), ("out", 1)], 0).unwrap(), 1);
        assert_eq!(opt_flags(&o, &["f"], &[("a", 1)], 0).unwrap(), 5);
    }

    #[test]
    fn rows() {
        let mut p = Plane { data: vec![0; 4 * 300 * 200].into(), stride: 4 * 300 };
        par_rows(&mut p, 200, |y, r| r[0] = (y % 251) as u8);
        assert_eq!(p.row(199)[0], 199);
        par_bands(&mut p, 200, 7, |y0, band| band[1] = (y0 % 251) as u8);
        assert_eq!(p.row(196)[1], 196);
    }
}
