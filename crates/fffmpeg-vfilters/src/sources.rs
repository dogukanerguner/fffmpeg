//! Video sources: color, nullsrc, testsrc, testsrc2, rgbtestsrc, yuvtestsrc, smptebars,
//! smptehdbars, pal75bars, pal100bars, mandelbrot, gradients.
//!
//! Every source emits frames with `pts = n` in the time base `1/rate` and ends after
//! `duration` (endless when no duration is given).
use crate::color::parse_color;
use crate::util::{self, get};
use fffmpeg_core::{
    ColorInfo, ColorMatrix, ColorRange, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat,
    Rational, Result, VideoFrame,
};
use rayon::prelude::*;

/// Options shared by every source.
pub struct SrcBase {
    pub w: usize,
    pub h: usize,
    pub rate: Rational,
    /// Number of frames to produce (`None` = endless).
    pub frames: Option<i64>,
    pub sar: Rational,
    pub n: i64,
}

pub(crate) fn parse_base(o: &Options, default_size: (usize, usize)) -> Result<SrcBase> {
    let (w, h) = match get(o, &["size", "s"]) {
        Some(s) => util::parse_video_size(s)?,
        None => default_size,
    };
    let rate = match get(o, &["rate", "r"]) {
        Some(r) => Rational::parse(r)
            .filter(|r| r.num > 0 && r.den > 0)
            .ok_or_else(|| Error::arg(format!("invalid frame rate '{r}'")))?,
        None => Rational::new(25, 1),
    };
    let frames = match util::get_time_us(o, &["duration", "d"])? {
        Some(us) if us >= 0 => {
            // Frames whose timestamp lies before the end: ceil(duration * rate).
            let num = us as i128 * rate.num as i128;
            let den = 1_000_000i128 * rate.den as i128;
            Some(((num + den - 1) / den) as i64)
        }
        _ => None,
    };
    let sar = match get(o, &["sar"]) {
        Some(s) => Rational::parse(s)
            .filter(|r| r.num >= 0 && r.den > 0)
            .ok_or_else(|| Error::arg(format!("invalid sar '{s}'")))?,
        None => Rational::new(1, 1),
    };
    Ok(SrcBase { w, h, rate, frames, sar, n: 0 })
}

/// A picture generator.
pub(crate) trait Render: Send {
    fn format(&self) -> PixelFormat;
    fn color(&self) -> ColorInfo {
        if self.format().is_yuv() {
            ColorInfo { range: ColorRange::Limited, matrix: ColorMatrix::Bt601, ..ColorInfo::UNSPECIFIED }
        } else {
            ColorInfo::UNSPECIFIED
        }
    }
    /// See [`Filter::source_pix_fmts`].
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        None
    }
    fn set_format(&mut self, _fmt: PixelFormat) {}
    /// Called once the size is final.
    fn prepare(&mut self, _base: &SrcBase) -> Result<()> {
        Ok(())
    }
    fn render(&mut self, base: &SrcBase, n: i64) -> Result<VideoFrame>;
}

struct Source<R: Render> {
    base: SrcBase,
    r: R,
}

impl<R: Render> Filter for Source<R> {
    fn inputs(&self) -> Vec<MediaType> {
        Vec::new()
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn source_pix_fmts(&self) -> Option<Vec<PixelFormat>> {
        self.r.formats()
    }
    fn negotiate_output_pix_fmt(&mut self, _input: PixelFormat, want: PixelFormat) -> bool {
        self.r.set_format(want);
        self.r.format() == want
    }
    fn configure(&mut self, _inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        self.base.n = 0;
        self.r.prepare(&self.base)?;
        let mut l = LinkInfo::video(self.base.w, self.base.h, self.r.format(), self.base.rate, self.base.rate.inv());
        l.sar = self.base.sar;
        l.color = self.r.color();
        Ok(vec![l])
    }
    fn push(&mut self, _pad: usize, _frame: Frame, _out: &mut FilterOutput) -> Result<()> {
        Err(Error::arg("video sources have no inputs"))
    }
    fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.is_done() {
            return Err(Error::Eof);
        }
        let n = self.base.n;
        let mut f = self.r.render(&self.base, n)?;
        f.pts = Some(n);
        f.duration = 1;
        f.time_base = self.base.rate.inv();
        f.key = true;
        f.sar = self.base.sar;
        f.color = self.r.color();
        self.base.n += 1;
        out.push((0, Frame::Video(f)));
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.base.frames.is_some_and(|m| self.base.n >= m)
    }
    fn is_finite_source(&self) -> bool {
        self.base.frames.is_some()
    }
}

pub(crate) fn boxed<R: Render + 'static>(base: SrcBase, r: R) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Source { base, r }))
}

// ------------------------------------------------------------------ drawing helpers

/// Fill a rectangle of an RGB24 frame (clipped).
fn rgb_rect(f: &mut VideoFrame, x: usize, y: usize, w: usize, h: usize, c: [u8; 3]) {
    let x1 = (x + w).min(f.width);
    let y1 = (y + h).min(f.height);
    if x >= x1 || y >= y1 {
        return;
    }
    let stride = f.planes[0].stride;
    for row in f.planes[0].data.chunks_mut(stride).take(y1).skip(y) {
        for px in row[x * 3..x1 * 3].chunks_exact_mut(3) {
            px.copy_from_slice(&c);
        }
    }
}

// ------------------------------------------------------------------ color / nullsrc

struct ColorSrc {
    rgba: [u8; 4],
    fmt: PixelFormat,
    /// `nullsrc`: ffmpeg leaves the frames untouched, which in practice is all-zero samples.
    null: bool,
    cached: Option<VideoFrame>,
}

impl Render for ColorSrc {
    fn format(&self) -> PixelFormat {
        self.fmt
    }
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        use PixelFormat::*;
        (!self.null).then(|| {
            vec![
                Yuv420p,
                Rgb24,
                Bgr24,
                Yuv422p,
                Yuv444p,
                Yuv410p,
                Yuv411p,
                Gray8,
                Nv12,
                Nv21,
                Argb,
                Rgba,
                Abgr,
                Bgra,
                Yuv440p,
                Yuva420p,
                Yuva422p,
                Yuva444p,
                Yuv420p10le,
                Yuv422p10le,
                Yuv444p10le,
                Gbrp,
                Gbrap,
                Yuv420p12le,
                Yuv422p12le,
                Yuv444p12le,
            ]
        })
    }
    fn set_format(&mut self, fmt: PixelFormat) {
        self.fmt = fmt;
    }
    /// ffmpeg's `color` / `nullsrc` frames carry no colour tags (the samples are BT.601
    /// limited range all the same).
    fn color(&self) -> ColorInfo {
        ColorInfo::UNSPECIFIED
    }
    fn prepare(&mut self, _base: &SrcBase) -> Result<()> {
        self.cached = None;
        Ok(())
    }
    fn render(&mut self, base: &SrcBase, _n: i64) -> Result<VideoFrame> {
        if self.cached.is_none() {
            let mut f = VideoFrame::new(self.format(), base.w, base.h);
            if !self.null {
                let fill = util::fill_color(self.format(), &BT601_LIMITED, self.rgba);
                util::fill_frame(&mut f, &fill);
            }
            self.cached = Some(f);
        }
        Ok(self.cached.clone().unwrap())
    }
}

pub fn make_color(o: &Options) -> Result<Box<dyn Filter>> {
    let rgba = parse_color(get(o, &["color", "c"]).unwrap_or("black"))?;
    boxed(parse_base(o, (320, 240))?, ColorSrc { rgba, fmt: PixelFormat::Yuv420p, null: false, cached: None })
}

pub fn make_nullsrc(o: &Options) -> Result<Box<dyn Filter>> {
    boxed(
        parse_base(o, (320, 240))?,
        ColorSrc { rgba: [0, 0, 0, 255], fmt: PixelFormat::Yuv420p, null: true, cached: None },
    )
}

// ------------------------------------------------------------------ static patterns

/// A source whose picture never changes: rendered once, cloned per frame.
struct Static {
    fmt: PixelFormat,
    color: ColorInfo,
    draw: fn(&mut VideoFrame),
    cached: Option<VideoFrame>,
}

impl Render for Static {
    fn format(&self) -> PixelFormat {
        self.fmt
    }
    fn color(&self) -> ColorInfo {
        self.color
    }
    fn prepare(&mut self, _base: &SrcBase) -> Result<()> {
        self.cached = None;
        Ok(())
    }
    fn render(&mut self, base: &SrcBase, _n: i64) -> Result<VideoFrame> {
        if self.cached.is_none() {
            let mut f = VideoFrame::new(self.fmt, base.w, base.h);
            f.color = self.color;
            (self.draw)(&mut f);
            self.cached = Some(f);
        }
        Ok(self.cached.clone().unwrap())
    }
}

const BT601_LIMITED: ColorInfo =
    ColorInfo { range: ColorRange::Limited, matrix: ColorMatrix::Bt601, primaries: 2, transfer: 2 };

/// Fill a rectangle of an 8-bit planar YUV frame with fixed sample values, the way ffmpeg's
/// bar sources place their patches: the origin is clamped to the last pixel, the size is
/// clipped to the picture, and the chroma rectangle covers every touched chroma sample.
fn yuv_bar(f: &mut VideoFrame, x: i64, y: i64, w: i64, h: i64, c: [u8; 3]) {
    let (fw, fh) = (f.width as i64, f.height as i64);
    if fw == 0 || fh == 0 {
        return;
    }
    let x = x.clamp(0, fw - 1);
    let y = y.clamp(0, fh - 1);
    let w = w.min(fw - x);
    let h = h.min(fh - y);
    if w <= 0 || h <= 0 {
        return;
    }
    let (sx, sy) = util::chroma_shifts(f.format);
    for (p, v) in c.iter().enumerate() {
        let (px, py, pw, ph) = if p == 0 {
            (x, y, w, h)
        } else {
            (x >> sx, y >> sy, (w + (1 << sx) - 1) >> sx, (h + (1 << sy) - 1) >> sy)
        };
        let plane = &mut f.planes[p];
        let stride = plane.stride;
        for row in plane.data.chunks_mut(stride).skip(py as usize).take(ph as usize) {
            let end = ((px + pw) as usize).min(row.len());
            if (px as usize) < end {
                row[px as usize..end].fill(*v);
            }
        }
    }
}

fn align2(v: i64) -> i64 {
    (v + 1) & !1
}

/// `rgbtestsrc`: three horizontal bands with a red, green and blue ramp; the alpha channel
/// carries the same ramp (ffmpeg's native format is RGBA).
fn draw_rgbtestsrc(f: &mut VideoFrame) {
    let (w, h) = (f.width, f.height);
    let stride = f.planes[0].stride;
    for (y, row) in f.planes[0].data.chunks_mut(stride).take(h).enumerate() {
        let band = (y * 3 / h.max(1)).min(2);
        for (x, px) in row[..w * 4].chunks_exact_mut(4).enumerate() {
            let v = (x * 256 / w.max(1)).min(255) as u8;
            px.copy_from_slice(&[0, 0, 0, v]);
            px[band] = v;
        }
    }
}

/// With `complement`: a ramp of cyan, magenta and yellow after that of red, green and blue.
fn draw_rgbtestsrc_complement(f: &mut VideoFrame) {
    let (w, h) = (f.width, f.height);
    let stride = f.planes[0].stride;
    for (y, row) in f.planes[0].data.chunks_mut(stride).take(h).enumerate() {
        let band = (y * 6 / h.max(1)).min(5);
        for (x, px) in row[..w * 4].chunks_exact_mut(4).enumerate() {
            let v = (x * 256 / w.max(1)).min(255) as u8;
            for (c, out) in px[..3].iter_mut().enumerate() {
                *out = if (c == band / 2) != (band % 2 == 1) { v } else { 0 };
            }
            px[3] = v;
        }
    }
}

fn draw_yuvtestsrc(f: &mut VideoFrame) {
    let (w, h) = (f.width, f.height);
    for p in 0..3 {
        let stride = f.planes[p].stride;
        for (y, row) in f.planes[p].data.chunks_mut(stride).take(h).enumerate() {
            let band = (y * 3 / h.max(1)).min(2);
            for (x, v) in row[..w].iter_mut().enumerate() {
                *v = if band == p { (x * 256 / w.max(1)).min(255) as u8 } else { 128 };
            }
        }
    }
}

// Y, U, V of the patches (BT.601 limited range), as ffmpeg emits them.
const SMPTE_TOP: [[u8; 3]; 7] =
    [[180, 128, 128], [162, 44, 142], [131, 156, 44], [112, 72, 58], [84, 184, 198], [65, 100, 212], [35, 212, 114]];
const SMPTE_MID: [[u8; 3]; 7] =
    [[35, 212, 114], [19, 128, 128], [84, 184, 198], [19, 128, 128], [131, 156, 44], [19, 128, 128], [180, 128, 128]];
const YUV_WHITE: [u8; 3] = [235, 128, 128];
const YUV_BLACK: [u8; 3] = [16, 128, 128];
const YUV_NEG_I: [u8; 3] = [57, 156, 97];
const YUV_POS_Q: [u8; 3] = [44, 171, 147];
const PAL75: [[u8; 3]; 8] = [
    [235, 128, 128],
    [162, 44, 142],
    [131, 156, 44],
    [112, 72, 58],
    [84, 184, 198],
    [65, 100, 212],
    [35, 212, 114],
    [16, 128, 128],
];
const PAL100: [[u8; 3]; 8] = [
    [235, 128, 128],
    [210, 16, 146],
    [170, 166, 16],
    [145, 54, 34],
    [106, 202, 222],
    [81, 90, 240],
    [41, 240, 110],
    [16, 128, 128],
];

fn draw_smptebars(f: &mut VideoFrame) {
    let (w, h) = (f.width as i64, f.height as i64);
    let r_w = align2((w + 6) / 7);
    let r_h = align2(h * 2 / 3);
    let w_h = align2(h * 3 / 4 - r_h);
    let p_w = align2(r_w * 5 / 4);
    let p_h = h - w_h - r_h;
    let mut x = 0;
    for i in 0..7 {
        yuv_bar(f, x, 0, r_w, r_h, SMPTE_TOP[i]);
        yuv_bar(f, x, r_h, r_w, w_h, SMPTE_MID[i]);
        x += r_w;
    }
    let y = r_h + w_h;
    let mut x = 0;
    for c in [YUV_NEG_I, YUV_WHITE, YUV_POS_Q] {
        yuv_bar(f, x, y, p_w, p_h, c);
        x += p_w;
    }
    let tmp = 5 * r_w - x;
    yuv_bar(f, x, y, tmp, p_h, YUV_BLACK);
    x += tmp;
    let tmp = align2(r_w / 3);
    for c in [[7, 128, 128], YUV_BLACK, [24, 128, 128]] {
        yuv_bar(f, x, y, tmp, p_h, c);
        x += tmp;
    }
    yuv_bar(f, x, y, w - x, p_h, YUV_BLACK);
}

/// `smptehdbars` (SMPTE RP 219 layout); patch values are BT.709 limited range.
fn draw_smptehdbars(f: &mut VideoFrame) {
    const GRAY40: [u8; 3] = [104, 128, 128];
    const GRAY15: [u8; 3] = [49, 128, 128];
    const TOP: [[u8; 3]; 7] = [
        [180, 128, 128],
        [168, 44, 136],
        [145, 147, 44],
        [133, 63, 52],
        [63, 193, 204],
        [51, 109, 212],
        [28, 212, 120],
    ];
    let (w, h) = (f.width as i64, f.height as i64);
    let d_w = align2(w / 8);
    let r_w = align2(((w + 3) / 4 * 3) / 7);
    // Pattern 1.
    let r_h = align2(h * 7 / 12);
    yuv_bar(f, 0, 0, d_w, r_h, GRAY40);
    let mut x = d_w;
    for c in TOP {
        yuv_bar(f, x, 0, r_w, r_h, c);
        x += r_w;
    }
    yuv_bar(f, x, 0, w - x, r_h, GRAY40);
    // Pattern 2: 100% cyan, -I, 75% white, 100% blue.
    let mut y = r_h;
    let r_h = align2(h / 12);
    yuv_bar(f, 0, y, d_w, r_h, [188, 154, 16]);
    let mut x = d_w;
    yuv_bar(f, x, y, r_w, r_h, YUV_NEG_I);
    x += r_w;
    let tmp = r_w * 6;
    yuv_bar(f, x, y, tmp, r_h, [180, 128, 128]);
    x += tmp;
    yuv_bar(f, x, y, w - x, r_h, [32, 240, 118]);
    // Pattern 3: 100% yellow, +Q, luma ramp, 100% red.
    y += r_h;
    yuv_bar(f, 0, y, d_w, r_h, [219, 16, 138]);
    let mut x = d_w;
    yuv_bar(f, x, y, r_w, r_h, YUV_POS_Q);
    x += r_w;
    let mut i = 0;
    while i < tmp {
        yuv_bar(f, x, y, 2, r_h, [(i * 255 / tmp) as u8, 128, 128]);
        x += 2;
        i += 2;
    }
    yuv_bar(f, x, y, w - x, r_h, [63, 102, 240]);
    // Pattern 4: 15% grey, black, 100% white, black, PLUGE, black, 15% grey.
    y += r_h;
    let ph = h - y;
    yuv_bar(f, 0, y, d_w, ph, GRAY15);
    let mut x = d_w;
    let tmp = align2(r_w * 3 / 2);
    yuv_bar(f, x, y, tmp, ph, YUV_BLACK);
    x += tmp;
    let tmp = r_w * 2;
    yuv_bar(f, x, y, tmp, ph, YUV_WHITE);
    x += tmp;
    let tmp = align2(r_w * 5 / 6);
    yuv_bar(f, x, y, tmp, ph, YUV_BLACK);
    x += tmp;
    let tmp = align2(r_w / 3);
    for c in [[12, 128, 128], YUV_BLACK, [20, 128, 128], YUV_BLACK, [25, 128, 128]] {
        yuv_bar(f, x, y, tmp, ph, c);
        x += tmp;
    }
    let tmp = d_w + r_w * 7 - x;
    yuv_bar(f, x, y, tmp, ph, YUV_BLACK);
    x += tmp;
    yuv_bar(f, x, y, w - x, ph, GRAY15);
}

fn draw_pal_bars(f: &mut VideoFrame, colors: &[[u8; 3]; 8]) {
    let (w, h) = (f.width as i64, f.height as i64);
    let r_w = align2((w + 7) / 8);
    let mut x = 0;
    for c in colors {
        yuv_bar(f, x, 0, r_w, h, *c);
        x += r_w;
    }
}
fn draw_pal75bars(f: &mut VideoFrame) {
    draw_pal_bars(f, &PAL75)
}
fn draw_pal100bars(f: &mut VideoFrame) {
    draw_pal_bars(f, &PAL100)
}

fn make_static(
    o: &Options,
    size: (usize, usize),
    fmt: PixelFormat,
    color: ColorInfo,
    draw: fn(&mut VideoFrame),
) -> Result<Box<dyn Filter>> {
    boxed(parse_base(o, size)?, Static { fmt, color, draw, cached: None })
}
pub fn make_rgbtestsrc(o: &Options) -> Result<Box<dyn Filter>> {
    let complement = o.get_bool("complement", false) || o.get_bool("co", false);
    let draw = if complement { draw_rgbtestsrc_complement } else { draw_rgbtestsrc };
    make_static(o, (320, 240), PixelFormat::Rgba, ColorInfo::UNSPECIFIED, draw)
}
pub fn make_yuvtestsrc(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv444p, ColorInfo::UNSPECIFIED, draw_yuvtestsrc)
}
pub fn make_smptebars(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv420p, BT601_LIMITED, draw_smptebars)
}
pub fn make_smptehdbars(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv420p, BT601_LIMITED, draw_smptehdbars)
}
pub fn make_pal75bars(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv420p, BT601_LIMITED, draw_pal75bars)
}
pub fn make_pal100bars(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv420p, BT601_LIMITED, draw_pal100bars)
}

// ------------------------------------------------------------------ testsrc

/// `testsrc`: eight colour bars that are inverted inside a centred circle, a hue gradient
/// that moves by 256 steps per second, and the running time drawn with seven-segment digits.
/// The geometry was measured on ffmpeg's output; the frames are identical to it.
struct TestSrc {
    decimals: u32,
    background: Option<VideoFrame>,
}

/// Seven-segment patterns of the digits 0-9; bits from high to low: top, upper left,
/// upper right, middle, lower left, lower right, bottom.
const SEVEN_SEG: [u8; 10] =
    [0b1110111, 0b0010010, 0b1011101, 0b1011011, 0b0111010, 0b1101011, 0b1101111, 0b1010010, 0b1111111, 0b1111011];

/// One step of the 1536-step hue wheel used by `testsrc`.
fn testsrc_hue(p: u64) -> [u8; 3] {
    let p = (p % 1536) as u32;
    let v = (p % 256) as u8;
    match p / 256 {
        0 => [255, v, 0],
        1 => [255 - v, 255, 0],
        2 => [0, 255, v],
        3 => [0, 255 - v, 255],
        4 => [v, 0, 255],
        _ => [255, 0, 255 - v],
    }
}

impl TestSrc {
    fn draw_background(w: usize, h: usize) -> VideoFrame {
        let mut f = VideoFrame::new(PixelFormat::Rgb24, w, h);
        let stride = f.planes[0].stride;
        let r = ((w + h) / 4 * 2) as i64;
        let r2 = r * r;
        f.planes[0].data.par_chunks_mut(stride).take(h).enumerate().for_each(|(y, row)| {
            let dy = 2 * y as i64 - h as i64;
            for (x, px) in row[..w * 3].chunks_exact_mut(3).enumerate() {
                let dx = 2 * x as i64 - w as i64;
                let mut c = x * 8 / w;
                if dx * dx + dy * dy < r2 {
                    c = 7 - c;
                }
                px[0] = if c & 1 != 0 { 255 } else { 0 };
                px[1] = if c & 2 != 0 { 255 } else { 0 };
                px[2] = if c & 4 != 0 { 255 } else { 0 };
            }
        });
        f
    }
}

impl Render for TestSrc {
    fn format(&self) -> PixelFormat {
        PixelFormat::Rgb24
    }
    fn prepare(&mut self, base: &SrcBase) -> Result<()> {
        self.background = Some(Self::draw_background(base.w, base.h));
        Ok(())
    }
    fn render(&mut self, base: &SrcBase, n: i64) -> Result<VideoFrame> {
        let (w, h) = (base.w, base.h);
        if self.background.is_none() {
            self.background = Some(Self::draw_background(w, h));
        }
        let mut f = self.background.clone().unwrap();
        let stride = f.planes[0].stride;
        let (num, den) = (base.rate.num.max(1) as i128, base.rate.den.max(1) as i128);
        // Hue gradient: rows 3h/4 ..= 3h/4 + h/8.
        let (y0, y1) = (h * 3 / 4, (h * 3 / 4 + h / 8 + 1).min(h));
        if y1 > y0 {
            let shift = ((256 * n as i128 * den / num) % 1536) as u64;
            let (q, rem) = ((1536 / w) as u64, (1536 % w) as u64);
            let mut line = vec![0u8; w * 3];
            for (x, px) in line.chunks_exact_mut(3).enumerate() {
                let x = x as u64;
                px.copy_from_slice(&testsrc_hue(x * q + x * rem / 1536 + shift));
            }
            for row in f.planes[0].data.chunks_mut(stride).take(y1).skip(y0) {
                row[..w * 3].copy_from_slice(&line);
            }
        }
        // Time in seconds (scaled by 10^decimals), seven-segment digits right to left.
        let s = w / 80;
        if s > 0 {
            let mut value = (n as i128 * den * 10i128.pow(self.decimals) / num).max(0);
            let mut x = ((w - 80 * s + 1) / 2 + 64 * s) as i64;
            let y = ((h as i64) - 13 * s as i64) / 2;
            let si = s as i64;
            let mut rect = |rx: i64, ry: i64, rw: i64, rh: i64, c: [u8; 3]| {
                let (x0, x1) = (rx.clamp(0, w as i64) as usize, (rx + rw).clamp(0, w as i64) as usize);
                let (y0, y1) = (ry.clamp(0, h as i64) as usize, (ry + rh).clamp(0, h as i64) as usize);
                rgb_rect(&mut f, x0, y0, x1 - x0, y1 - y0, c);
            };
            const WHITE: [u8; 3] = [255; 3];
            loop {
                let m = SEVEN_SEG[(value % 10) as usize];
                value /= 10;
                rect(x, y, 8 * si, 13 * si, [0; 3]);
                for (bit, sx, sy, sw, sh) in [
                    (64u8, 1, 0, 5, 1),
                    (32, 0, 1, 1, 5),
                    (16, 6, 1, 1, 5),
                    (8, 1, 6, 5, 1),
                    (4, 0, 7, 1, 5),
                    (2, 6, 7, 1, 5),
                    (1, 1, 12, 5, 1),
                ] {
                    if m & bit != 0 {
                        rect(x + sx * si, y + sy * si, sw * si, sh * si, WHITE);
                    }
                }
                x -= 8 * si;
                if value == 0 {
                    break;
                }
            }
        }
        Ok(f)
    }
}

pub fn make_testsrc(o: &Options) -> Result<Box<dyn Filter>> {
    let decimals = util::get_i64(o, &["decimals", "n"], 0)?;
    if !(0..=17).contains(&decimals) {
        return Err(Error::arg("testsrc: decimals must be in 0..17"));
    }
    boxed(parse_base(o, (320, 240))?, TestSrc { decimals: decimals as u32, background: None })
}

// ------------------------------------------------------------------ testsrc2

/// The 8x16 font of the timestamp box (digits, ':' and '.'), one byte per row, MSB left.
const TS2_FONT: [(char, [u8; 12]); 12] = [
    ('.', [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x18, 0x18]),
    ('0', [0, 0, 0x3C, 0x66, 0xC3, 0xC3, 0xDB, 0xDB, 0xC3, 0xC3, 0x66, 0x3C]),
    ('1', [0, 0, 0x18, 0x38, 0x78, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x7E]),
    ('2', [0, 0, 0x7C, 0xC6, 0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0xC6, 0xFE]),
    ('3', [0, 0, 0x7C, 0xC6, 0x06, 0x06, 0x3C, 0x06, 0x06, 0x06, 0xC6, 0x7C]),
    ('4', [0, 0, 0x0C, 0x1C, 0x3C, 0x6C, 0xCC, 0xFE, 0x0C, 0x0C, 0x0C, 0x1E]),
    ('5', [0, 0, 0xFE, 0xC0, 0xC0, 0xC0, 0xFC, 0x06, 0x06, 0x06, 0xC6, 0x7C]),
    ('6', [0, 0, 0x38, 0x60, 0xC0, 0xC0, 0xFC, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C]),
    ('7', [0, 0, 0xFE, 0xC6, 0x06, 0x06, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x30]),
    ('8', [0, 0, 0x7C, 0xC6, 0xC6, 0xC6, 0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C]),
    ('9', [0, 0, 0x7C, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0x06, 0x06, 0x0C, 0x78]),
    (':', [0, 0, 0, 0, 0x18, 0x18, 0, 0, 0, 0x18, 0x18, 0]),
];

/// `floor(a / b + 1/2)` for `b > 0`.
fn div_round(a: i128, b: i128) -> i64 {
    (2 * a + b).div_euclid(2 * b) as i64
}

/// RGB to limited-range BT.601 Y'CbCr, each component rounded to nearest (exact rational
/// arithmetic, so no colour depends on floating point).
fn ts2_yuv(c: [u8; 3]) -> [u8; 3] {
    let (r, g, b) = (c[0] as i128, c[1] as i128, c[2] as i128);
    let y = 299 * r + 587 * g + 114 * b; // luma * 1000
    [
        (16 + div_round(y * 219, 255_000)) as u8,
        (128 + div_round((1000 * b - y) * 224, 1772 * 255)) as u8,
        (128 + div_round((1000 * r - y) * 224, 1402 * 255)) as u8,
    ]
}

/// The colour wheel of the moving stripe: 1536 steps around the fully saturated hues.
fn ts2_hue(p: i64) -> [u8; 3] {
    let p = p.rem_euclid(1536);
    let f = (p % 256) as u8;
    match p / 256 {
        0 => [255, f, 0],
        1 => [255 - f, 255, 0],
        2 => [0, 255, f],
        3 => [0, 255 - f, 255],
        4 => [f, 0, 255],
        _ => [255, 0, 255 - f],
    }
}

/// `bg` blended towards `c` with an 8 bit alpha, the way ffmpeg's drawing helpers do.
#[inline]
fn ts2_blend(bg: u8, c: u8, a: u32) -> u8 {
    let a = a as u64 * 0x10203;
    ((bg as u64 * (0x0101_0101 - a) + c as u64 * a) >> 24) as u8
}

/// A 4:2:0 picture being drawn (width and height are even).
struct Ts2Canvas<'a> {
    w: i64,
    h: i64,
    y: &'a mut [u8],
    u: &'a mut [u8],
    v: &'a mut [u8],
    ys: usize,
    cs: usize,
}

impl Ts2Canvas<'_> {
    /// Opaque rectangle; the caller passes chroma aligned (even) coordinates.
    fn rect(&mut self, x: i64, y: i64, w: i64, h: i64, rgb: [u8; 3]) {
        let c = ts2_yuv(rgb);
        let (x0, y0) = (x.max(0), y.max(0));
        let (x1, y1) = ((x + w).min(self.w), (y + h).min(self.h));
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        for yy in y0..y1 {
            let o = yy as usize * self.ys;
            self.y[o + x0 as usize..o + x1 as usize].fill(c[0]);
        }
        let (cx0, cx1) = ((x0 / 2) as usize, ((x1 + 1) / 2) as usize);
        for yy in y0 / 2..(y1 + 1) / 2 {
            let o = yy as usize * self.cs;
            self.u[o + cx0..o + cx1].fill(c[1]);
            self.v[o + cx0..o + cx1].fill(c[2]);
        }
    }

    /// `rect` grown outwards to even coordinates.
    fn rect_cover(&mut self, x: i64, y: i64, w: i64, h: i64, rgb: [u8; 3]) {
        let (x0, y0) = (x & !1, y & !1);
        let (x1, y1) = ((x + w + 1) & !1, (y + h + 1) & !1);
        self.rect(x0, y0, x1 - x0, y1 - y0, rgb);
    }

    /// Blend `rgb` through a `mw` x `mh` alpha mask placed at (`x`, `y`). Luma is blended per
    /// pixel; a chroma sample takes the sum of the mask values it covers, divided by four.
    fn mask(&mut self, x: i64, y: i64, mw: i64, mh: i64, alpha: &dyn Fn(i64, i64) -> u32, rgb: [u8; 3]) {
        let c = ts2_yuv(rgb);
        let (x1, y1) = ((x + mw).min(self.w), (y + mh).min(self.h));
        let (x0, y0) = (x.max(0), y.max(0));
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        for yy in y0..y1 {
            let o = yy as usize * self.ys;
            for xx in x0..x1 {
                let a = alpha(xx - x, yy - y);
                if a != 0 {
                    let p = &mut self.y[o + xx as usize];
                    *p = ts2_blend(*p, c[0], a);
                }
            }
        }
        for cy in y0 / 2..(y1 + 1) / 2 {
            for cx in x0 / 2..(x1 + 1) / 2 {
                let mut sum = 0;
                for yy in (2 * cy).max(y0)..(2 * cy + 2).min(y1) {
                    for xx in (2 * cx).max(x0)..(2 * cx + 2).min(x1) {
                        sum += alpha(xx - x, yy - y);
                    }
                }
                let a = sum / 4;
                if a != 0 {
                    let o = cy as usize * self.cs + cx as usize;
                    self.u[o] = ts2_blend(self.u[o], c[1], a);
                    self.v[o] = ts2_blend(self.v[o], c[2], a);
                }
            }
        }
    }
}

/// ffmpeg's `testsrc2`, reconstructed from its output: colour bars, a rainbow stripe
/// wandering up and down, a pulsating grey shape, three trains of squares running round a
/// square track, blocks of noise, a bouncing violet square and a timestamp box.
struct TestSrc2 {
    /// The colour bars (the only static part), drawn once.
    background: Option<VideoFrame>,
}

impl TestSrc2 {
    fn draw(c: &mut Ts2Canvas, rate: Rational, n: i64) {
        let (w, h) = (c.w, c.h);
        // Time of the frame as the fraction tn / td.
        let (tn, td) = (n as i128 * rate.den as i128, rate.num as i128);
        let m = w.min(h);

        // Rainbow stripe: one 16 pixel high piece per pair of columns.
        if h >= 64 {
            let l = h - 16;
            let y_t = div_round(tn * l as i128, 2 * td);
            let hue_t = div_round(tn * 128, td);
            for x in (0..w).step_by(2) {
                let v = (div_round((x * (h / 2)) as i128, w as i128) + y_t).rem_euclid(2 * l);
                let y = if v > l { 2 * l - v } else { v };
                let hue = div_round((x * 1536) as i128, w as i128) + hue_t;
                c.rect(x, (y + 1) & !1, 2, 16, ts2_hue(hue));
            }
        }

        // Grey shape in the lower left quarter: bar, column, cross, square (one second each).
        if w >= 64 && h >= 64 {
            let (cx, cy) = (w / 4, h / 2 + h / 4);
            // Grows for half a second and shrinks for the other half. The rounded position
            // also selects the shape, so a new one may start a frame before the full second.
            let l = m / 4 - 4;
            let pos = div_round(2 * l as i128 * tn, td);
            let v = pos.rem_euclid(2 * l);
            let hw = 4 + if v > l { 2 * l - v } else { v };
            let grey = [128, 128, 128];
            let second = pos.div_euclid(2 * l).rem_euclid(4);
            if second == 0 || second == 2 {
                c.rect_cover(cx - hw, cy - 8, 2 * hw, 16, grey);
            }
            if second == 1 || second == 2 {
                c.rect_cover(cx - 8, cy - hw, 16, 2 * hw, grey);
            }
            if second == 3 {
                c.rect_cover(cx - hw, cy - hw, 2 * hw, 2 * hw, grey);
            }
        }

        // Three trains of squares running round a square track at different speeds.
        if m >= 64 {
            let (xc, yc) = (3 * w / 4, h / 4);
            let d = m / 2 - 16;
            let (lo, hi) = (-(d / 2), d - d / 2);
            let count = (d / 32).max(4);
            // Speeds in sides of the track per second, as fractions.
            for (rgb, sn, sd) in [([187, 187, 68], 1i128, 16i128), ([187, 68, 187], 1, 4), ([68, 187, 187], 1, 1)] {
                // Position along the track in sides: (tn * sn) / (td * sd) mod 4.
                let q = td * sd;
                let r = (tn * sn).rem_euclid(4 * q);
                let side = r / q;
                let along = div_round(d as i128 * (r - side * q), q);
                let (px, py) = match side {
                    0 => (lo + along, lo),
                    1 => (hi, lo + along),
                    2 => (hi - along, hi),
                    _ => (lo, hi - along),
                };
                // Round half away from zero.
                let scale = |v: i64, k: i64| {
                    let q = (2 * (v * k).abs() + count) / (2 * count);
                    if v < 0 {
                        -q
                    } else {
                        q
                    }
                };
                for j in 0..count {
                    let (x, y) = (xc + scale(px, count - j), yc + scale(py, count - j));
                    c.rect(x & !1, y & !1, 8, 8, rgb);
                }
            }
        }

        // Noise: a checkerboard of 16x16 blocks whose alpha comes from an LCG seeded with n.
        {
            let (x0, y0) = ((5 * w + 4) / 8, (5 * h + 4) / 8);
            let (x1, y1) = ((7 * w + 4) / 8, (7 * h + 4) / 8);
            let mut state = n as u32;
            let mut block = [0u8; 256];
            let mut y = y0;
            while y + 16 <= y1 {
                let mut x = x0;
                while x + 16 <= x1 {
                    if (x ^ y) & 16 == 0 {
                        for a in block.iter_mut() {
                            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            *a = (state >> 24) as u8;
                        }
                        c.mask(x, y, 16, 16, &|i, j| block[(j * 16 + i) as usize] as u32, [0, 255, 128]);
                    }
                    x += 16;
                }
                y += 16;
            }
        }

        // Violet square bouncing off the edges.
        if w >= 16 && h >= 16 {
            // k / 233 of the way across per second, rounded and then folded at the far edge.
            let bounce = |k: i128, span: i64| {
                if span == 0 {
                    return 0;
                }
                let v = div_round(tn * k * span as i128, td * 233).rem_euclid(2 * span);
                if v > span {
                    2 * span - v
                } else {
                    v
                }
            };
            let (x, y) = (bounce(55, w - 8), bounce(89, h - 8));
            c.rect(x & !1, y & !1, 8, 8, [128, 0, 255]);
        }

        // Timestamp and frame number on a darkened box.
        c.mask(2, 2, 100, 36, &|_, _| 192, [0, 0, 0]);
        let ms = div_round(tn * 1000, td);
        let stamp = format!("{:02}:{:02}:{:02}.{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000);
        let number = format!("{n:12}");
        for (text, y) in [(&stamp, 4), (&number, 20)] {
            for (i, ch) in text.chars().enumerate() {
                let Some((_, glyph)) = TS2_FONT.iter().find(|g| g.0 == ch) else { continue };
                let alpha = |x: i64, y: i64| -> u32 {
                    let row = glyph.get(y as usize).copied().unwrap_or(0);
                    if row & (0x80 >> x) != 0 {
                        255
                    } else {
                        0
                    }
                };
                c.mask(4 + 8 * i as i64, y, 8, 16, &alpha, [255, 128, 0]);
            }
        }
    }

    fn draw_background(w: usize, h: usize) -> VideoFrame {
        let mut f = VideoFrame::new(PixelFormat::Yuv420p, w, h);
        let bars: [[u8; 3]; 6] = [[255, 0, 0], [0, 255, 0], [255, 255, 0], [0, 0, 255], [255, 0, 255], [0, 255, 255]];
        let (ys, cs) = (f.planes[0].stride, f.planes[1].stride);
        let [py, pu, pv] = &mut f.planes[..] else { return f };
        let mut c = Ts2Canvas { w: w as i64, h: h as i64, y: &mut py.data, u: &mut pu.data, v: &mut pv.data, ys, cs };
        let edge = |i: i64| ((i * w as i64 + 3) / 6 + 1) & !1;
        for (i, rgb) in bars.iter().enumerate() {
            let (x0, x1) = (edge(i as i64), edge(i as i64 + 1));
            c.rect(x0, 0, x1 - x0, h as i64, *rgb);
        }
        f
    }
}

impl Render for TestSrc2 {
    fn format(&self) -> PixelFormat {
        PixelFormat::Yuv420p
    }
    // ffmpeg leaves these frames untagged.
    fn color(&self) -> ColorInfo {
        ColorInfo::UNSPECIFIED
    }
    fn prepare(&mut self, base: &SrcBase) -> Result<()> {
        self.background = Some(Self::draw_background(base.w, base.h));
        Ok(())
    }
    fn render(&mut self, base: &SrcBase, n: i64) -> Result<VideoFrame> {
        let (w, h) = (base.w, base.h);
        let mut f = match &self.background {
            Some(b) => b.clone(),
            None => Self::draw_background(w, h),
        };
        let (ys, cs) = (f.planes[0].stride, f.planes[1].stride);
        if let [py, pu, pv] = &mut f.planes[..] {
            let mut c =
                Ts2Canvas { w: w as i64, h: h as i64, y: &mut py.data, u: &mut pu.data, v: &mut pv.data, ys, cs };
            Self::draw(&mut c, base.rate, n);
        }
        Ok(f)
    }
}

pub fn make_testsrc2(o: &Options) -> Result<Box<dyn Filter>> {
    let mut base = parse_base(o, (320, 240))?;
    // `alpha` only shows in formats with an alpha plane; this source produces yuv420p,
    // where ffmpeg's picture is the same for every value.
    if let Some(a) = get(o, &["alpha"]) {
        a.parse::<u8>().map_err(|_| Error::arg(format!("invalid alpha '{a}' (0-255)")))?;
    }
    // 4:2:0 needs even dimensions: ffmpeg rounds the requested size down.
    base.w &= !1;
    base.h &= !1;
    if base.w == 0 || base.h == 0 {
        return Err(Error::arg(format!("Picture size {}x{} is invalid", base.w, base.h)));
    }
    boxed(base, TestSrc2 { background: None })
}

// ------------------------------------------------------------------ mandelbrot

/// The colour of a point that escapes.
#[derive(Clone, Copy, PartialEq)]
enum Outer {
    Iterations,
    Smooth,
    White,
    OutZ,
}

/// The colour of a point that stays.
#[derive(Clone, Copy, PartialEq)]
enum Inner {
    Black,
    /// The direction from the origin to the point of the orbit nearest to it.
    Nearest,
    Period,
}

struct Mandelbrot {
    maxiter: u32,
    start_x: f64,
    start_y: f64,
    start_scale: f64,
    end_scale: f64,
    end_pts: f64,
    bailout: f64,
    outer: Outer,
    inner: Inner,
}

impl Mandelbrot {
    fn color(&self, cr: f64, ci: f64) -> [u8; 3] {
        if self.inner == Inner::Black {
            // Main cardioid and period-2 bulb never escape.
            let q = (cr - 0.25) * (cr - 0.25) + ci * ci;
            if q * (q + (cr - 0.25)) <= 0.25 * ci * ci || (cr + 1.0) * (cr + 1.0) + ci * ci <= 0.0625 {
                return [0; 3];
            }
        }
        let bail2 = self.bailout * self.bailout;
        let (mut zr, mut zi) = (0.0f64, 0.0f64);
        let mut nearest = (f64::INFINITY, 0.0, 0.0);
        // Brent's search for a cycle: a point to compare with, replaced ever more seldom.
        let (mut mark, mut check, mut since, mut period) = ((0.0f64, 0.0f64), 8u32, 0u32, 0u32);
        for i in 0..self.maxiter {
            let (r2, i2) = (zr * zr, zi * zi);
            if r2 + i2 > bail2 {
                return self.outside(i, zr, zi, r2 + i2);
            }
            if i > 1 && r2 + i2 < nearest.0 {
                nearest = (r2 + i2, zr, zi);
            }
            zi = 2.0 * zr * zi + ci;
            zr = r2 - i2 + cr;
            since += 1;
            if (zr - mark.0).abs() < 1e-12 && (zi - mark.1).abs() < 1e-12 {
                period = since;
                break;
            }
            if since == check {
                mark = (zr, zi);
                since = 0;
                check = check.saturating_mul(2);
            }
        }
        match self.inner {
            Inner::Black => [0; 3],
            Inner::Nearest => {
                let len = nearest.0.sqrt();
                if !(len > 0.0 && len.is_finite()) {
                    return [128, 128, 0];
                }
                let part = |v: f64| (128.0 + 127.0 * v / len) as u8;
                [part(nearest.1), part(nearest.2), 0]
            }
            Inner::Period => [(period << 5) as u8, (period >> 3 << 5) as u8, (period >> 6 << 5) as u8],
        }
    }

    fn outside(&self, i: u32, zr: f64, zi: f64, len2: f64) -> [u8; 3] {
        let z = match self.outer {
            Outer::White => return [255; 3],
            Outer::OutZ => {
                let part = |v: f64| (128.0 * (1.0 + v / (self.bailout * self.bailout))) as i64 as u8;
                return [part(zi), part(zr), 0];
            }
            Outer::Iterations => f64::from(i),
            Outer::Smooth => f64::from(i) + (self.bailout.ln() / (0.5 * len2.ln())).log2(),
        } - 2.0;
        [1.0, 0.01, 0.810_373].map(|speed| (((z * speed).sin() + 1.0) * 127.0).round_ties_even() as u8)
    }
}

impl Render for Mandelbrot {
    fn format(&self) -> PixelFormat {
        PixelFormat::Rgb0
    }
    fn render(&mut self, base: &SrcBase, n: i64) -> Result<VideoFrame> {
        let (w, h) = (base.w, base.h);
        let mut f = VideoFrame::new(PixelFormat::Rgb0, w, h);
        let scale = self.start_scale * (self.end_scale / self.start_scale).powf(n as f64 / self.end_pts) / h as f64;
        let stride = f.planes[0].stride;
        let this = &*self;
        f.planes[0].data.par_chunks_mut(stride).take(h).enumerate().for_each(|(y, row)| {
            let ci = this.start_y + scale * (y as f64 - h as f64 / 2.0);
            for (x, px) in row[..w * 4].chunks_exact_mut(4).enumerate() {
                let [r, g, b] = this.color(this.start_x + scale * (x as f64 - w as f64 / 2.0), ci);
                px.copy_from_slice(&[r, g, b, 255]);
            }
        });
        Ok(f)
    }
}

pub fn make_mandelbrot(o: &Options) -> Result<Box<dyn Filter>> {
    let maxiter = util::get_i64(o, &["maxiter"], 7189)?;
    if !(1..=10_000_000).contains(&maxiter) {
        return Err(Error::arg("mandelbrot: invalid maxiter"));
    }
    let start_scale = util::get_f64(o, &["start_scale"], 3.0)?;
    let end_scale = util::get_f64(o, &["end_scale"], 0.3)?;
    let end_pts = util::get_f64(o, &["end_pts"], 400.0)?;
    let bailout = util::get_f64(o, &["bailout"], 10.0)?;
    if !(start_scale > 0.0 && end_scale > 0.0 && end_pts > 0.0 && bailout > 1.0) {
        return Err(Error::arg("mandelbrot: scales, end_pts and bailout must be positive"));
    }
    if util::get_f64(o, &["morphamp"], 0.0)? != 0.0 {
        return Err(Error::unsupported("mandelbrot: morphamp is not implemented"));
    }
    // These two say how it moves, which it does not without `morphamp`.
    util::get_f64(o, &["morphxf"], 0.01)?;
    util::get_f64(o, &["morphyf"], 0.0123)?;
    let outer = match get(o, &["outer"]).unwrap_or("normalized_iteration_count") {
        "iteration_count" | "0" => Outer::Iterations,
        "normalized_iteration_count" | "1" => Outer::Smooth,
        "white" | "2" => Outer::White,
        "outz" | "3" => Outer::OutZ,
        v => return Err(Error::arg(format!("mandelbrot: invalid outer '{v}'"))),
    };
    let inner = match get(o, &["inner"]).unwrap_or("mincol") {
        "black" | "0" => Inner::Black,
        "period" | "1" => Inner::Period,
        "convergence" | "2" => return Err(Error::unsupported("mandelbrot: inner=convergence is not implemented")),
        "mincol" | "3" => Inner::Nearest,
        v => return Err(Error::arg(format!("mandelbrot: invalid inner '{v}'"))),
    };
    boxed(
        parse_base(o, (640, 480))?,
        Mandelbrot {
            maxiter: maxiter as u32,
            start_x: util::get_f64(o, &["start_x"], -0.743_643_887_037_158_7)?,
            start_y: util::get_f64(o, &["start_y"], -0.131_825_904_205_311_97)?,
            start_scale,
            end_scale,
            end_pts,
            bailout,
            outer,
            inner,
        },
    )
}

// ------------------------------------------------------------------ gradients

#[derive(Clone, Copy, PartialEq)]
enum GradType {
    Linear,
    Radial,
    Circular,
    Spiral,
    Square,
}

struct Gradients {
    kind: GradType,
    colors: Vec<[f32; 4]>,
    /// Start and end points; negative = random at configure time.
    pts: [f64; 4],
    speed: f64,
    seed: u64,
}

fn lcg(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 33) as u32
}

impl Render for Gradients {
    fn format(&self) -> PixelFormat {
        PixelFormat::Rgba
    }
    fn prepare(&mut self, base: &SrcBase) -> Result<()> {
        let mut st = self.seed ^ 0x5DEE_CE66_D1CE_4E5B;
        let dims = [base.w, base.h, base.w, base.h];
        for (p, d) in self.pts.iter_mut().zip(dims) {
            if *p < 0.0 {
                *p = (lcg(&mut st) as usize % d.max(1)) as f64;
            }
        }
        if (self.pts[0], self.pts[1]) == (self.pts[2], self.pts[3]) {
            self.pts[2] = (self.pts[0] + (base.w as f64 / 2.0).max(1.0)) % base.w.max(1) as f64;
            self.pts[3] = (self.pts[1] + 1.0) % base.h.max(1) as f64;
        }
        Ok(())
    }
    fn render(&mut self, base: &SrcBase, n: i64) -> Result<VideoFrame> {
        let (w, h) = (base.w, base.h);
        let mut f = VideoFrame::new(PixelFormat::Rgba, w, h);
        // The two control points rotate around the picture centre.
        let angle = (self.speed * n as f64).rem_euclid(2.0 * std::f64::consts::PI);
        let (s, c) = angle.sin_cos();
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let rot = |x: f64, y: f64| ((x - cx) * c - (y - cy) * s + cx, (x - cx) * s + (y - cy) * c + cy);
        let (x0, y0) = rot(self.pts[0], self.pts[1]);
        let (x1, y1) = rot(self.pts[2], self.pts[3]);
        let (dx, dy) = ((x1 - x0) as f32, (y1 - y0) as f32);
        let len2 = (dx * dx + dy * dy).max(1e-6);
        let len = len2.sqrt();
        let (x0, y0) = (x0 as f32, y0 as f32);
        let kind = self.kind;
        let colors = &self.colors;
        let nc = colors.len();
        let stride = f.planes[0].stride;
        let widest = dx.abs().max(dy.abs()).max(1e-3);
        let turn = x0.max(x1 as f32).max(1e-3);
        // The way round the first point: half at its right and left, all below, nothing above.
        // (in double precision: the sine is flat at the ends)
        let around = |x: f32, y: f32, twist: f32| {
            let angle = match (x, y) {
                (0.0, 0.0) => std::f32::consts::FRAC_PI_2,
                // (a little more than half a turn: 127 between black and white, not 128)
                (x, 0.0) if x < 0.0 => std::f32::consts::PI,
                _ => y.atan2(x),
            };
            let angle = f64::from(angle - twist);
            if nc == 2 {
                return (0.5 + angle.sin().asin() / std::f64::consts::PI) as f32;
            }
            // More colours follow each other once around, and the first comes after the last: as far as the
            // colours from one to the next, of which there is one more than on a line.
            let turns = (0.75 - angle / (2.0 * std::f64::consts::PI)).rem_euclid(1.0);
            (turns * nc as f64 / (nc - 1) as f64) as f32
        };
        let round = nc > 2 && matches!(kind, GradType::Circular | GradType::Spiral);
        f.planes[0].data.par_chunks_mut(stride).take(h).enumerate().for_each(|(y, row)| {
            let py = y as f32 - y0;
            for (x, px) in row[..w * 4].chunks_exact_mut(4).enumerate() {
                let pxx = x as f32 - x0;
                let t = match kind {
                    GradType::Linear => (pxx * dx + py * dy) / len2,
                    GradType::Radial => (pxx * pxx + py * py).sqrt() / len,
                    GradType::Circular => around(pxx, py, 0.0),
                    // (turned by the column, which is what ffmpeg's looks like)
                    GradType::Spiral => around(pxx, py, x as f32 / turn),
                    GradType::Square => pxx.abs().max(py.abs()) / widest,
                }
                .clamp(0.0, if round { 2.0 } else { 1.0 });
                let pos = t * (nc - 1) as f32;
                let i = (pos as usize).min(nc - if round { 1 } else { 2 });
                let fr = (pos - i as f32).min(1.0);
                let (a, b) = (&colors[i], &colors[(i + 1) % nc]);
                for k in 0..4 {
                    px[k] = (a[k] + (b[k] - a[k]) * fr).round_ties_even() as u8;
                }
            }
        });
        Ok(f)
    }
}

pub fn make_gradients(o: &Options) -> Result<Box<dyn Filter>> {
    let nb = util::get_i64(o, &["nb_colors", "n"], 2)?;
    if !(2..=8).contains(&nb) {
        return Err(Error::arg("gradients: nb_colors must be in 2..8"));
    }
    let seed_opt = util::get_i64(o, &["seed"], -1)?;
    let seed = if seed_opt < 0 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
    } else {
        seed_opt as u64
    };
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xC0FF_EE;
    let mut colors = Vec::with_capacity(nb as usize);
    for i in 0..nb {
        let c = match o.get(&format!("c{i}")) {
            Some(s) => parse_color(s)?,
            None => {
                let v = lcg(&mut st);
                [(v >> 16) as u8, (v >> 8) as u8, v as u8, 255]
            }
        };
        colors.push(c.map(|v| v as f32));
    }
    let kind = match get(o, &["type", "t"]).unwrap_or("linear") {
        "linear" | "0" => GradType::Linear,
        "radial" | "1" => GradType::Radial,
        "circular" | "2" => GradType::Circular,
        "spiral" | "3" => GradType::Spiral,
        "square" | "4" => GradType::Square,
        v => return Err(Error::arg(format!("gradients: invalid type '{v}'"))),
    };
    let pt = |k: &str| util::get_f64(o, &[k], -1.0);
    boxed(
        parse_base(o, (640, 480))?,
        Gradients {
            kind,
            colors,
            pts: [pt("x0")?, pt("y0")?, pt("x1")?, pt("y1")?],
            speed: util::get_f64(o, &["speed"], 0.01)?,
            seed,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn color_source() {
        let (li, frames) = pull_all("color", "red:64x48:30:1", 1000);
        assert_eq!((li.width, li.height, li.pix_fmt), (64, 48, PixelFormat::Yuv420p));
        assert_eq!(li.frame_rate, Rational::new(30, 1));
        assert_eq!(li.time_base, Rational::new(1, 30));
        assert_eq!(frames.len(), 30);
        assert_eq!(pts_of(&frames), (0..30).collect::<Vec<_>>());
        let f = &frames[7];
        assert_eq!((f.planes[0].data[0], f.planes[1].data[0], f.planes[2].data[0]), (81, 90, 240));
        assert!(f.planes[0].data.iter().all(|v| *v == 81));
        assert_eq!(f.time_base, Rational::new(1, 30));
        let (li, frames) = pull_all("color", "c=0x00FF00@0.5:s=hd720:r=ntsc:d=0.1", 10);
        assert_eq!((li.width, li.height, li.pix_fmt), (1280, 720, PixelFormat::Yuv420p));
        assert_eq!(frames.len(), 3);
        // Endless without a duration.
        let (_, frames) = pull_all("color", "", 40);
        assert_eq!(frames.len(), 40);
        assert_eq!((frames[0].width, frames[0].height), (320, 240));
        assert_eq!(frames[0].planes[0].data[0], 16);
        assert!(reg().make_filter("color", "c=nosuchcolor").is_err());
        assert!(reg().make_filter("color", "s=0x0").is_err());
        let (li, _) = pull_all("color", "sar=4/3:d=1", 1);
        assert_eq!(li.sar, Rational::new(4, 3));
        // Like ffmpeg, the frames carry no colour tags, and nullsrc is all zeros.
        assert_eq!(frames[0].color, ColorInfo::UNSPECIFIED);
        let (_, frames) = pull_all("nullsrc", "s=16x16:d=0.2", 100);
        assert_eq!(frames.len(), 5);
        assert!(frames[0].planes.iter().all(|p| p.data.iter().all(|v| *v == 0)));
    }

    #[test]
    fn sources_have_no_inputs_and_end() {
        for name in [
            "color",
            "nullsrc",
            "testsrc",
            "testsrc2",
            "rgbtestsrc",
            "yuvtestsrc",
            "smptebars",
            "smptehdbars",
            "pal75bars",
            "pal100bars",
            "mandelbrot",
            "gradients",
        ] {
            let mut f = reg().make_filter(name, "size=64x48:rate=10:duration=0.5").unwrap();
            assert!(f.inputs().is_empty(), "{name}");
            assert_eq!(f.outputs(), vec![MediaType::Video], "{name}");
            let li = f.configure(&[]).unwrap();
            assert_eq!((li[0].width, li[0].height), (64, 48), "{name}");
            let mut out = Vec::new();
            let mut n = 0;
            loop {
                match f.pull(&mut out) {
                    Ok(()) => n += 1,
                    Err(e) => {
                        assert!(e.is_eof(), "{name}");
                        break;
                    }
                }
                assert!(n <= 5, "{name} does not end");
            }
            assert_eq!(n, 5, "{name}");
            assert!(f.is_done());
            for (i, (_, fr)) in out.iter().enumerate() {
                let v = fr.clone().into_video().unwrap();
                assert_eq!(v.pts, Some(i as i64));
                assert_eq!(v.time_base, Rational::new(1, 10));
                assert_eq!(v.format, li[0].pix_fmt, "{name}");
                crate::util::check_frame(&v, name).unwrap();
            }
        }
    }

    #[test]
    fn testsrc_patterns() {
        let (li, frames) = pull_all("testsrc", "s=320x240:d=3", 100);
        assert_eq!(li.pix_fmt, PixelFormat::Rgb24);
        assert_eq!(frames.len(), 75);
        let px = |f: &VideoFrame, x: usize, y: usize| {
            let o = (y * f.width + x) * 3;
            [f.planes[0].data[o], f.planes[0].data[o + 1], f.planes[0].data[o + 2]]
        };
        // Bars outside the circle: black, red, ..., white; inverted inside it.
        assert_eq!(px(&frames[0], 5, 5), [0, 0, 0]);
        assert_eq!(px(&frames[0], 60, 2), [255, 0, 0]);
        assert_eq!(px(&frames[0], 300, 5), [255, 255, 255]);
        assert_eq!(px(&frames[0], 60, 100), [0, 255, 255]);
        assert_eq!((px(&frames[0], 87, 0), px(&frames[0], 88, 0)), ([0, 255, 0], [255, 0, 255]));
        // The hue gradient (rows 180..=210) moves by 256 steps a second.
        assert_eq!(px(&frames[0], 0, 180), [255, 0, 0]);
        assert_eq!(px(&frames[0], 6, 210), [255, 25, 0]);
        assert_eq!(px(&frames[0], 319, 180), [255, 0, 206]);
        assert_eq!(px(&frames[1], 0, 180), [255, 10, 0]);
        assert_eq!(px(&frames[29], 0, 180), [215, 255, 0]);
        assert_eq!(px(&frames[0], 0, 211), [0, 0, 0]);
        // Seven-segment seconds counter: black box at x 256..288, y 94..146.
        assert_eq!(px(&frames[0], 256, 94), [0, 0, 0]);
        assert_eq!(px(&frames[0], 260, 94), [255, 255, 255]);
        assert_eq!(px(&frames[0], 262, 119), [0, 0, 0]); // "0" has no middle bar
        assert_eq!(px(&frames[50], 262, 119), [255, 255, 255]); // "2" has
        let digits = |f: &VideoFrame| f.planes[0].data[94 * 320 * 3..146 * 320 * 3].to_vec();
        assert_eq!(digits(&frames[0]), digits(&frames[24]));
        assert_ne!(digits(&frames[24]), digits(&frames[25]));
        // Decimals make it change every frame and add digits to the left.
        let (_, frames) = pull_all("testsrc", "decimals=2:d=1", 4);
        assert_ne!(digits(&frames[0]), digits(&frames[1]));
        assert_eq!(px(&frames[3], 248, 100), [255, 255, 255]); // the "1" of 0.12 s
        assert_eq!(px(&frames[2], 248, 100), [255, 0, 0]);
        // Too narrow for digits, odd sizes: no panic.
        let (_, frames) = pull_all("testsrc", "s=17x13:d=1", 3);
        assert_eq!(frames[0].planes[0].data.len(), 17 * 13 * 3);
        let (_, frames) = pull_all("testsrc", "s=81x3:d=1:decimals=9", 30);
        assert_eq!(frames.len(), 25);
    }

    /// FNV-1a over the three planes, as written by `-f rawvideo`.
    fn fnv(f: &VideoFrame) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for p in &f.planes {
            for &b in &p.data {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    /// Frames of ffmpeg 8.1 (`-f lavfi -i testsrc2=... -f rawvideo`), hashed with `fnv`.
    #[test]
    fn testsrc2_matches_ffmpeg() {
        let cases: [(&str, &[(usize, u64)]); 7] = [
            (
                "s=320x240:r=25",
                &[(0, 0x569b5693f60bc29a), (1, 0x28b4822ddb1cb6cd), (37, 0xc815f4552cbfbe6), (113, 0x3d2f4f681ed04fc3)],
            ),
            ("s=330x250:r=10", &[(23, 0x58144d5575dc6cfd)]),
            ("s=100x300:r=30000/1001", &[(2, 0x51b078b82d5843a7), (77, 0xc5ca7d7847630454)]),
            ("s=64x48:r=10", &[(7, 0x828a6ddd4d54dc69)]),
            ("s=854x480:r=24", &[(100, 0xbe4fa26d4a6bbb03)]),
            // Odd sizes are rounded down to even ones.
            ("s=17x33:r=5", &[(3, 0xd1a2866214e22a93)]),
            ("s=200x100:r=10", &[(15, 0x7ec8bac5068ea42e)]),
        ];
        for (args, want) in cases {
            let last = want.iter().map(|w| w.0).max().unwrap();
            let (li, frames) = pull_all("testsrc2", args, last + 1);
            assert_eq!(li.color.range, ColorRange::Unspecified, "{args}");
            for (n, hash) in want {
                assert_eq!(fnv(&frames[*n]), *hash, "{args} frame {n}");
            }
        }
        let (li, _) = pull_all("testsrc2", "s=17x33", 1);
        assert_eq!((li.width, li.height), (16, 32));
        assert!(reg().make_filter("testsrc2", "s=1x1").is_err());
        assert!(reg().make_filter("testsrc2", "alpha=300").is_err());
        // Tiny pictures: no panic.
        for s in ["2x2", "2x400", "400x2", "16x16", "62x66", "66x62"] {
            pull_all("testsrc2", &format!("s={s}"), 30);
        }
    }

    #[test]
    fn testsrc2_and_bars() {
        let (li, frames) = pull_all("testsrc2", "d=1", 100);
        assert_eq!((li.pix_fmt, frames.len()), (PixelFormat::Yuv420p, 25));
        assert_ne!(frames[0].planes[0].data, frames[1].planes[0].data);
        let (li, frames) = pull_all("smptebars", "d=0.1", 10);
        assert_eq!((li.width, li.height, li.pix_fmt), (320, 240, PixelFormat::Yuv420p));
        let f = &frames[0];
        // 75% grey first, 75% blue last; white patch in the bottom row.
        assert_eq!(f.planes[0].data[10 * 320 + 10], 180);
        assert_eq!((f.planes[1].data[5 * 160 + 155], f.planes[0].data[10 * 320 + 310]), (212, 35));
        assert_eq!(f.planes[0].data[230 * 320 + 80], 235);
        // PLUGE: sub-black, black, +4%.
        assert_eq!(&[f.planes[0].data[230 * 320 + 232], f.planes[0].data[230 * 320 + 250]], &[7, 16]);
        assert_eq!(f.planes[0].data[230 * 320 + 265], 24);
        assert_eq!(frames[0].planes[0].data, frames[2].planes[0].data);
        // Sizes too small for the layout clip like ffmpeg (the last column wins).
        let (_, frames) = pull_all("smptebars", "s=15x8:d=0.04", 10);
        assert_eq!(
            &frames[0].planes[0].data[..15],
            &[180, 180, 180, 180, 162, 162, 162, 162, 131, 131, 131, 131, 112, 112, 35]
        );
        assert_eq!(&frames[0].planes[1].data[..8], &[128, 128, 44, 44, 156, 156, 72, 212]);
        let (li, frames) = pull_all("smptehdbars", "d=0.04", 10);
        assert_eq!((li.width, li.height), (320, 240));
        assert_eq!(frames[0].planes[0].data[100 * 320 + 10], 104);
        assert_eq!(frames[0].planes[0].data[100 * 320 + 50], 180);
        // The luma ramp of pattern 3 and the 100% red after it.
        let row = &frames[0].planes[0].data[170 * 320..171 * 320];
        assert_eq!((row[74], row[76], row[78], row[276], row[278]), (0, 2, 5, 252, 63));
        let (_, frames) = pull_all("smptehdbars", "s=1920x1080:d=0.04", 10);
        assert_eq!(frames[0].planes[0].data[900 * 1920 + 600], 235);
        let (_, frames) = pull_all("pal100bars", "d=0.04", 10);
        assert_eq!(frames[0].planes[0].data[0], 235);
        assert_eq!(frames[0].planes[0].data[50], 210);
        let (_, frames) = pull_all("pal75bars", "d=0.04", 10);
        assert_eq!(frames[0].planes[0].data[50], 162);
        let (li, frames) = pull_all("rgbtestsrc", "s=256x30:d=0.04", 10);
        assert_eq!(li.pix_fmt, PixelFormat::Rgba);
        let d = &frames[0].planes[0].data;
        assert_eq!(&d[200 * 4..200 * 4 + 4], &[200, 0, 0, 200]);
        assert_eq!(&d[(15 * 256 + 100) * 4..(15 * 256 + 100) * 4 + 4], &[0, 100, 0, 100]);
        assert_eq!(&d[(29 * 256 + 7) * 4..(29 * 256 + 7) * 4 + 4], &[0, 0, 7, 7]);
        let (li, frames) = pull_all("yuvtestsrc", "s=256x30:d=0.04", 10);
        assert_eq!(li.pix_fmt, PixelFormat::Yuv444p);
        assert_eq!((frames[0].planes[0].data[77], frames[0].planes[1].data[77]), (77, 128));
        assert_eq!(frames[0].planes[2].data[29 * 256 + 9], 9);
    }

    #[test]
    fn mandelbrot_zooms() {
        let (li, frames) = pull_all("mandelbrot", "s=96x64:maxiter=200:d=0.2", 100);
        assert_eq!((li.pix_fmt, frames.len()), (PixelFormat::Rgb0, 5));
        assert_ne!(frames[0].planes[0].data, frames[4].planes[0].data);
        // Centred on the origin with a wide view: the middle is inside the set (black),
        // the corners escape immediately.
        let (_, frames) =
            pull_all("mandelbrot", "s=64x64:start_x=-0.5:start_y=0:start_scale=3:maxiter=300:inner=black:d=0.04", 1);
        let d = &frames[0].planes[0].data;
        let px = |x: usize, y: usize| &d[(y * 64 + x) * 4..(y * 64 + x) * 4 + 3];
        assert_eq!(px(32, 32), &[0, 0, 0]);
        assert_ne!(px(0, 0), &[0, 0, 0]);
        // The set is symmetric about the real axis.
        for x in 0..64 {
            assert_eq!(px(x, 20), px(x, 44));
        }
        // The colours ffmpeg gives points that escape after 3, 4, 5 and 8 steps.
        for (i, c) in
            [(3, [0xea, 0x80, 0xdb]), (4, [0xf2, 0x82, 0xfe]), (5, [0x91, 0x83, 0xd2]), (8, [0x5c, 0x87, 0x01])]
        {
            let m = Mandelbrot {
                maxiter: 9,
                start_x: 0.0,
                start_y: 0.0,
                start_scale: 3.0,
                end_scale: 0.3,
                end_pts: 400.0,
                bailout: 10.0,
                outer: Outer::Iterations,
                inner: Inner::Black,
            };
            assert_eq!(m.outside(i, 11.0, 0.0, 121.0), c);
        }
        assert!(reg().make_filter("mandelbrot", "maxiter=0").is_err());
        assert!(reg().make_filter("mandelbrot", "inner=convergence").is_err());
    }

    /// Samples of ffmpeg's output for the same options.
    #[test]
    fn gradient_shapes() {
        let at = |kind: &str| {
            let args = format!("s=320x240:c0=black:c1=white:x0=160:y0=120:x1=300:y1=200:type={kind}:d=0.04");
            let (_, f) = pull_all("gradients", &args, 1);
            let p = &f[0].planes[0];
            [(180, 120), (160, 140), (120, 120), (160, 80), (160, 120)].map(|(x, y)| p.data[y * p.stride + 4 * x])
        };
        assert_eq!(at("circular"), [128, 255, 127, 0, 255]);
        assert_eq!(at("spiral"), [79, 212, 160, 43, 212]);
        assert_eq!(at("square"), [36, 36, 73, 73, 0]);
    }

    #[test]
    fn gradients_interpolate() {
        let (li, frames) = pull_all("gradients", "s=101x10:c0=black:c1=white:x0=0:y0=5:x1=100:y1=5:speed=0:d=0.08", 10);
        assert_eq!((li.pix_fmt, frames.len()), (PixelFormat::Rgba, 2));
        let d = &frames[0].planes[0].data;
        let px = |x: usize| d[(5 * 101 + x) * 4];
        assert_eq!(px(0), 0);
        assert_eq!(px(100), 255);
        assert!((px(50) as i32 - 128).abs() <= 1);
        assert_eq!(d[3], 255);
        assert_eq!(frames[0].planes[0].data, frames[1].planes[0].data);
        // With a speed the picture rotates; a fixed seed is reproducible.
        let (_, a) = pull_all("gradients", "s=64x64:seed=7:n=4:speed=0.2:d=0.12", 10);
        let (_, b) = pull_all("gradients", "s=64x64:seed=7:n=4:speed=0.2:d=0.12", 10);
        assert_ne!(a[0].planes[0].data, a[2].planes[0].data);
        assert_eq!(a[2].planes[0].data, b[2].planes[0].data);
        for t in ["radial", "circular", "spiral", "square"] {
            let (_, f) = pull_all("gradients", &format!("s=32x32:type={t}:seed=1:d=0.04"), 1);
            assert_eq!(f.len(), 1);
        }
    }

    /// What ffmpeg 8.1 draws: more than two colours follow each other once around the first point, and the
    /// first comes again after the last.
    #[test]
    fn gradients_around_a_point() {
        let at = |kind: &str, colors: &str, x: usize, y: usize| {
            let args = format!("s=201x201:{colors}:x0=100:y0=100:x1=200:y1=100:t={kind}:speed=0.00001:d=0.04");
            let f = &pull_all("gradients", &args, 1).1[0].planes[0];
            f.data[y * f.stride + 4 * x]
        };
        let three = "n=3:c0=black:c1=0x808080:c2=white";
        // above, right, below and left of the point
        let around = |c: &str| [(100, 10), (190, 100), (100, 190), (10, 100)].map(|(x, y)| at("circular", c, x, y));
        assert_eq!(around("n=2:c0=black:c1=white"), [0, 128, 255, 127]);
        assert_eq!(around(three), [0, 191, 192, 96]);
        assert_eq!(around("n=4:c0=black:c1=0x555555:c2=0xaaaaaa:c3=white"), [0, 255, 170, 85]);
        assert_eq!([0, 64, 128, 200].map(|x| at("spiral", three, x, 60)), [73, 64, 2, 23]);
    }
}
