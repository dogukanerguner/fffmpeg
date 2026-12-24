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

fn parse_base(o: &Options, default_size: (usize, usize)) -> Result<SrcBase> {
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
trait Render: Send {
    fn format(&self) -> PixelFormat;
    fn color(&self) -> ColorInfo {
        if self.format().is_yuv() {
            ColorInfo { range: ColorRange::Limited, matrix: ColorMatrix::Bt601, ..ColorInfo::UNSPECIFIED }
        } else {
            ColorInfo::UNSPECIFIED
        }
    }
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
        self.base.frames.map_or(false, |m| self.base.n >= m)
    }
}

fn boxed<R: Render + 'static>(base: SrcBase, r: R) -> Result<Box<dyn Filter>> {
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

/// 5x7 bitmap font: digits, ':', '.', '-' and space.
const FONT: [(char, [u8; 7]); 14] = [
    ('0', [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110]),
    ('1', [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110]),
    ('2', [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111]),
    ('3', [0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110]),
    ('4', [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010]),
    ('5', [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110]),
    ('6', [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110]),
    ('7', [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000]),
    ('8', [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110]),
    ('9', [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100]),
    (':', [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000]),
    ('.', [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110]),
    ('-', [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000]),
    (' ', [0; 7]),
];

/// Draw text with the built-in font; every font pixel becomes a `scale` x `scale` block.
fn rgb_text(f: &mut VideoFrame, x: usize, y: usize, scale: usize, text: &str, c: [u8; 3]) {
    let scale = scale.max(1);
    for (i, ch) in text.chars().enumerate() {
        let Some((_, glyph)) = FONT.iter().find(|g| g.0 == ch) else { continue };
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if bits & (0b10000 >> col) != 0 {
                    rgb_rect(f, x + (i * 6 + col) * scale, y + row * scale, scale, scale, c);
                }
            }
        }
    }
}

/// Hue (0..1) to a fully saturated RGB colour.
fn hue_rgb(h: f64) -> [u8; 3] {
    let h = (h.rem_euclid(1.0)) * 6.0;
    let x = (1.0 - ((h % 2.0) - 1.0).abs()) * 255.0;
    let x = x.round() as u8;
    match h as u32 {
        0 => [255, x, 0],
        1 => [x, 255, 0],
        2 => [0, 255, x],
        3 => [0, x, 255],
        4 => [x, 0, 255],
        _ => [255, 0, x],
    }
}

const BARS_100: [[u8; 3]; 8] =
    [[255, 255, 255], [255, 255, 0], [0, 255, 255], [0, 255, 0], [255, 0, 255], [255, 0, 0], [0, 0, 255], [0, 0, 0]];

// ------------------------------------------------------------------ color / nullsrc

struct ColorSrc {
    rgba: [u8; 4],
    cached: Option<VideoFrame>,
}

impl Render for ColorSrc {
    fn format(&self) -> PixelFormat {
        if self.rgba[3] == 255 {
            PixelFormat::Yuv420p
        } else {
            PixelFormat::Yuva420p
        }
    }
    fn prepare(&mut self, _base: &SrcBase) -> Result<()> {
        self.cached = None;
        Ok(())
    }
    fn render(&mut self, base: &SrcBase, _n: i64) -> Result<VideoFrame> {
        if self.cached.is_none() {
            let mut f = VideoFrame::new(self.format(), base.w, base.h);
            let fill = util::fill_color(self.format(), &self.color(), self.rgba);
            util::fill_frame(&mut f, &fill);
            self.cached = Some(f);
        }
        Ok(self.cached.clone().unwrap())
    }
}

pub fn make_color(o: &Options) -> Result<Box<dyn Filter>> {
    let rgba = parse_color(get(o, &["color", "c"]).unwrap_or("black"))?;
    boxed(parse_base(o, (320, 240))?, ColorSrc { rgba, cached: None })
}

pub fn make_nullsrc(o: &Options) -> Result<Box<dyn Filter>> {
    boxed(parse_base(o, (320, 240))?, ColorSrc { rgba: [0, 0, 0, 255], cached: None })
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
const BT709_LIMITED: ColorInfo =
    ColorInfo { range: ColorRange::Limited, matrix: ColorMatrix::Bt709, primaries: 1, transfer: 1 };

/// Fill a rectangle of any byte format with an RGB colour.
fn rect(f: &mut VideoFrame, x: usize, y: usize, w: usize, h: usize, c: [u8; 3]) {
    let fill = util::fill_color(f.format, &f.color, [c[0], c[1], c[2], 255]);
    util::fill_rect(f, &fill, x, y, w, h);
}

fn draw_rgbtestsrc(f: &mut VideoFrame) {
    let (w, h) = (f.width, f.height);
    let stride = f.planes[0].stride;
    for (y, row) in f.planes[0].data.chunks_mut(stride).take(h).enumerate() {
        let band = (y * 3 / h.max(1)).min(2);
        for (x, px) in row[..w * 3].chunks_exact_mut(3).enumerate() {
            let v = (x * 256 / w.max(1)).min(255) as u8;
            px.copy_from_slice(&[0, 0, 0]);
            px[band] = v;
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

fn draw_smptebars(f: &mut VideoFrame) {
    let (w, h) = (f.width, f.height);
    const TOP: [[u8; 3]; 7] =
        [[191, 191, 191], [191, 191, 0], [0, 191, 191], [0, 191, 0], [191, 0, 191], [191, 0, 0], [0, 0, 191]];
    const MID: [[u8; 3]; 7] =
        [[0, 0, 191], [19, 19, 19], [191, 0, 191], [19, 19, 19], [0, 191, 191], [19, 19, 19], [191, 191, 191]];
    let edge = |i: usize| (i * w / 7 + 1) & !1;
    let y1 = (h * 2 / 3) & !1;
    let y2 = (h * 3 / 4) & !1;
    for i in 0..7 {
        let (x0, x1) = (edge(i), if i == 6 { w } else { edge(i + 1) });
        rect(f, x0, 0, x1 - x0, y1, TOP[i]);
        rect(f, x0, y1, x1 - x0, y2 - y1, MID[i]);
    }
    // Bottom row: -I, white, +Q, black, PLUGE, black.
    let p = (w * 5 / 28 + 1) & !1;
    let bottom: [[u8; 3]; 4] = [[0, 33, 76], [255, 255, 255], [50, 0, 106], [19, 19, 19]];
    for (i, c) in bottom.iter().enumerate() {
        rect(f, i * p, y2, p, h - y2, *c);
    }
    let x = 4 * p;
    let s = ((w / 21) + 1) & !1;
    rect(f, x, y2, s, h - y2, [9, 9, 9]);
    rect(f, x + s, y2, s, h - y2, [19, 19, 19]);
    rect(f, x + 2 * s, y2, s, h - y2, [29, 29, 29]);
    rect(f, x + 3 * s, y2, w.saturating_sub(x + 3 * s), h - y2, [19, 19, 19]);
}

fn draw_smptehdbars(f: &mut VideoFrame) {
    let (w, h) = (f.width, f.height);
    let d = (w / 8 + 1) & !1; // side pillars
    let c = ((w - 2 * d) / 7) & !1; // one bar
    let inner = w - 2 * d;
    let y1 = (h * 7 / 12) & !1;
    let y2 = (h * 8 / 12) & !1;
    let y3 = (h * 9 / 12) & !1;
    const TOP: [[u8; 3]; 7] =
        [[191, 191, 191], [191, 191, 0], [0, 191, 191], [0, 191, 0], [191, 0, 191], [191, 0, 0], [0, 0, 191]];
    // Pattern 1.
    rect(f, 0, 0, d, y1, [102, 102, 102]);
    for (i, col) in TOP.iter().enumerate() {
        let x1 = if i == 6 { w - d } else { d + (i + 1) * c };
        rect(f, d + i * c, 0, x1 - (d + i * c), y1, *col);
    }
    rect(f, w - d, 0, d, y1, [102, 102, 102]);
    // Pattern 2: 100% cyan, 75% white, 100% blue.
    rect(f, 0, y1, d, y2 - y1, [0, 255, 255]);
    rect(f, d, y1, inner, y2 - y1, [191, 191, 191]);
    rect(f, w - d, y1, d, y2 - y1, [0, 0, 255]);
    // Pattern 3: 100% yellow, luma ramp, 100% red.
    rect(f, 0, y2, d, y3 - y2, [255, 255, 0]);
    let step = 2usize;
    let mut x = d;
    while x < w - d {
        let v = ((x - d) * 255 / inner.max(1)).min(255) as u8;
        rect(f, x, y2, step.min(w - d - x), y3 - y2, [v, v, v]);
        x += step;
    }
    rect(f, w - d, y2, d, y3 - y2, [255, 0, 0]);
    // Pattern 4: 15% grey, black, 100% white, black, PLUGE, black, 15% grey.
    let hb = h - y3;
    rect(f, 0, y3, w, hb, [0, 0, 0]);
    rect(f, 0, y3, d, hb, [38, 38, 38]);
    let mut x = d + (c * 3 / 2 & !1);
    rect(f, x, y3, 2 * c, hb, [255, 255, 255]);
    x += 2 * c + (c * 5 / 6 & !1);
    let s = (c / 3 + 1) & !1;
    // -2%, 0, +2%, 0, +4% (the sub-black step cannot be expressed in RGB: it is drawn as black).
    for (i, v) in [0u8, 0, 5, 0, 10].iter().enumerate() {
        rect(f, x + i * s, y3, s, hb, [*v, *v, *v]);
    }
    rect(f, w - d, y3, d, hb, [38, 38, 38]);
}

fn draw_pal_bars(f: &mut VideoFrame, level: u8) {
    let (w, h) = (f.width, f.height);
    for (i, c) in BARS_100.iter().enumerate() {
        let x0 = (i * w / 8) & !1;
        let x1 = if i == 7 { w } else { ((i + 1) * w / 8) & !1 };
        let c = if i == 0 { [255, 255, 255] } else { c.map(|v| if v == 255 { level } else { 0 }) };
        rect(f, x0, 0, x1 - x0, h, c);
    }
}
fn draw_pal75bars(f: &mut VideoFrame) {
    draw_pal_bars(f, 191)
}
fn draw_pal100bars(f: &mut VideoFrame) {
    draw_pal_bars(f, 255)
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
    make_static(o, (320, 240), PixelFormat::Rgb24, ColorInfo::UNSPECIFIED, draw_rgbtestsrc)
}
pub fn make_yuvtestsrc(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv444p, BT601_LIMITED, draw_yuvtestsrc)
}
pub fn make_smptebars(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv420p, BT601_LIMITED, draw_smptebars)
}
pub fn make_smptehdbars(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (1920, 1080), PixelFormat::Yuv420p, BT709_LIMITED, draw_smptehdbars)
}
pub fn make_pal75bars(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv420p, BT601_LIMITED, draw_pal75bars)
}
pub fn make_pal100bars(o: &Options) -> Result<Box<dyn Filter>> {
    make_static(o, (320, 240), PixelFormat::Yuv420p, BT601_LIMITED, draw_pal100bars)
}

// ------------------------------------------------------------------ testsrc

struct TestSrc {
    decimals: u32,
    background: Option<VideoFrame>,
}

impl TestSrc {
    fn draw_background(w: usize, h: usize) -> VideoFrame {
        let mut f = VideoFrame::new(PixelFormat::Rgb24, w, h);
        // Colour bars on the top half.
        let h_bars = h / 2;
        for (i, c) in BARS_100.iter().enumerate() {
            let x0 = i * w / 8;
            let x1 = (i + 1) * w / 8;
            rgb_rect(&mut f, x0, 0, x1 - x0, h_bars, *c);
        }
        // Grey ramp.
        let (y0, y1) = (h * 5 / 8, h * 3 / 4);
        let stride = f.planes[0].stride;
        for row in f.planes[0].data.chunks_mut(stride).take(y1).skip(y0) {
            for (x, px) in row[..w * 3].chunks_exact_mut(3).enumerate() {
                let v = (x * 256 / w.max(1)).min(255) as u8;
                px.copy_from_slice(&[v, v, v]);
            }
        }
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
        // Sliding colour gradient.
        let (y0, y1) = (h / 2, h * 5 / 8);
        let stride = f.planes[0].stride;
        let shift = (n.rem_euclid(w.max(1) as i64)) as usize;
        if y1 > y0 {
            let mut line = vec![0u8; w * 3];
            for (x, px) in line.chunks_exact_mut(3).enumerate() {
                px.copy_from_slice(&hue_rgb(((x + shift) % w.max(1)) as f64 / w.max(1) as f64));
            }
            for row in f.planes[0].data.chunks_mut(stride).take(y1).skip(y0) {
                row[..w * 3].copy_from_slice(&line);
            }
        }
        // Counter: seconds with `decimals` fractional digits, bottom left.
        let t_num = n as i128 * base.rate.den as i128;
        let scale_dec = 10i128.pow(self.decimals);
        let value = t_num * scale_dec / base.rate.num.max(1) as i128;
        let text = if self.decimals == 0 {
            format!("{value}")
        } else {
            format!("{}.{:0width$}", value / scale_dec, value % scale_dec, width = self.decimals as usize)
        };
        let area_h = h - h * 3 / 4;
        let scale = (area_h * 3 / 4 / 7).max(1);
        let ty = h * 3 / 4 + (area_h.saturating_sub(7 * scale)) / 2;
        rgb_text(&mut f, scale, ty, scale, &text, [255, 255, 255]);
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

struct TestSrc2 {
    background: Option<VideoFrame>,
}

impl TestSrc2 {
    fn draw_background(w: usize, h: usize) -> VideoFrame {
        let mut f = VideoFrame::new(PixelFormat::Rgb24, w, h);
        for (i, c) in BARS_100.iter().enumerate() {
            let x0 = i * w / 8;
            rgb_rect(&mut f, x0, 0, (i + 1) * w / 8 - x0, h / 4, *c);
        }
        // Four ramps: red, green, blue, grey.
        let (y0, y1) = (h / 4, h / 2);
        let band_h = ((y1 - y0) / 4).max(1);
        let stride = f.planes[0].stride;
        for (y, row) in f.planes[0].data.chunks_mut(stride).enumerate().take(y1).skip(y0) {
            let band = ((y - y0) / band_h).min(3);
            for (x, px) in row[..w * 3].chunks_exact_mut(3).enumerate() {
                let v = (x * 256 / w.max(1)).min(255) as u8;
                let c = match band {
                    0 => [v, 0, 0],
                    1 => [0, v, 0],
                    2 => [0, 0, v],
                    _ => [v, v, v],
                };
                px.copy_from_slice(&c);
            }
        }
        // Lower half: dark blue-grey with a fine checker strip at the very bottom.
        rgb_rect(&mut f, 0, y1, w, h - y1, [32, 32, 48]);
        let ch = (h / 16).max(1);
        for (y, row) in f.planes[0].data.chunks_mut(stride).enumerate().take(h).skip(h - ch) {
            for (x, px) in row[..w * 3].chunks_exact_mut(3).enumerate() {
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                px.copy_from_slice(&[v, v, v]);
            }
        }
        f
    }
}

impl Render for TestSrc2 {
    fn format(&self) -> PixelFormat {
        PixelFormat::Yuv420p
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
        let y1 = h / 2;
        let low_h = h - y1 - (h / 16).max(1);
        // A square bouncing around the lower half, changing colour as it goes.
        let size = (low_h / 4).max(2).min(w.max(2) / 2);
        let bounce = |pos: i64, span: usize| -> usize {
            if span == 0 {
                return 0;
            }
            let period = 2 * span as i64;
            let p = pos.rem_euclid(period);
            (if p > span as i64 { period - p } else { p }) as usize
        };
        let bx = bounce(n * 3, w.saturating_sub(size));
        let by = y1 + bounce(n * 2, low_h.saturating_sub(size));
        rgb_rect(&mut f, bx, by, size, size, hue_rgb(n as f64 / 100.0));
        // A vertical line sweeping across the whole picture.
        let lx = (n * 5).rem_euclid(w.max(1) as i64) as usize;
        rgb_rect(&mut f, lx, y1, 2.min(w - lx), low_h, [255, 255, 255]);
        // Timestamp and frame number.
        let us = n as i128 * 1_000_000 * base.rate.den as i128 / base.rate.num.max(1) as i128;
        let ms = (us / 1000) as i64;
        let stamp = format!("{:02}:{:02}:{:02}.{:03}", ms / 3_600_000, (ms / 60_000) % 60, (ms / 1000) % 60, ms % 1000);
        let scale = (w / (12 * 6 + 4)).min(low_h / 20).max(1);
        rgb_text(&mut f, 2 * scale, y1 + scale, scale, &stamp, [255, 255, 0]);
        rgb_text(&mut f, 2 * scale, y1 + 9 * scale, scale, &format!("{n}"), [255, 255, 255]);
        fffmpeg_core::pixconv::convert_with(&f, PixelFormat::Yuv420p, self.color())
    }
}

pub fn make_testsrc2(o: &Options) -> Result<Box<dyn Filter>> {
    boxed(parse_base(o, (320, 240))?, TestSrc2 { background: None })
}

// ------------------------------------------------------------------ mandelbrot

struct Mandelbrot {
    maxiter: u32,
    start_x: f64,
    start_y: f64,
    start_scale: f64,
    end_scale: f64,
    end_pts: f64,
    bailout: f64,
    smooth: bool,
}

impl Mandelbrot {
    /// Escape time of `c`; `None` when it never escapes.
    #[inline]
    fn escape(&self, cr: f64, ci: f64) -> Option<f64> {
        // Main cardioid and period-2 bulb never escape.
        let q = (cr - 0.25) * (cr - 0.25) + ci * ci;
        if q * (q + (cr - 0.25)) <= 0.25 * ci * ci || (cr + 1.0) * (cr + 1.0) + ci * ci <= 0.0625 {
            return None;
        }
        let bail2 = self.bailout * self.bailout;
        let (mut zr, mut zi) = (0.0f64, 0.0f64);
        // Brent periodicity detection for interior points.
        let (mut cr0, mut ci0) = (0.0f64, 0.0f64);
        let (mut check, mut period) = (8u32, 0u32);
        for i in 0..self.maxiter {
            let (r2, i2) = (zr * zr, zi * zi);
            if r2 + i2 > bail2 {
                if !self.smooth {
                    return Some(i as f64);
                }
                let log_zn = (r2 + i2).ln() * 0.5;
                let nu = (log_zn / self.bailout.ln().max(1e-9)).ln() / std::f64::consts::LN_2;
                return Some((i as f64 + 1.0 - nu).max(0.0));
            }
            zi = 2.0 * zr * zi + ci;
            zr = r2 - i2 + cr;
            if zr == cr0 && zi == ci0 {
                return None;
            }
            period += 1;
            if period == check {
                cr0 = zr;
                ci0 = zi;
                period = 0;
                check = check.saturating_mul(2);
            }
        }
        None
    }
}

impl Render for Mandelbrot {
    fn format(&self) -> PixelFormat {
        PixelFormat::Rgb24
    }
    fn render(&mut self, base: &SrcBase, n: i64) -> Result<VideoFrame> {
        let (w, h) = (base.w, base.h);
        let mut f = VideoFrame::new(PixelFormat::Rgb24, w, h);
        let scale = self.start_scale * (self.end_scale / self.start_scale).powf(n as f64 / self.end_pts) / h as f64;
        let stride = f.planes[0].stride;
        let this = &*self;
        f.planes[0].data.par_chunks_mut(stride).take(h).enumerate().for_each(|(y, row)| {
            let ci = this.start_y + scale * (y as f64 - h as f64 / 2.0);
            for (x, px) in row[..w * 3].chunks_exact_mut(3).enumerate() {
                let cr = this.start_x + scale * (x as f64 - w as f64 / 2.0);
                let c = match this.escape(cr, ci) {
                    None => [0, 0, 0],
                    Some(it) => {
                        // A smooth cyclic palette.
                        let t = it.sqrt() * 0.35;
                        let ch = |phase: f64| ((0.5 + 0.5 * (t + phase).cos()) * 255.0) as u8;
                        [ch(3.3), ch(4.1), ch(5.0)]
                    }
                };
                px.copy_from_slice(&c);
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
    let smooth = match get(o, &["outer"]).unwrap_or("normalized_iteration_count") {
        "iteration_count" => false,
        "normalized_iteration_count" | "white" | "outz" => true,
        v => return Err(Error::arg(format!("mandelbrot: invalid outer '{v}'"))),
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
            smooth,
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
        let tau = 2.0 * std::f32::consts::PI;
        let base_angle = dy.atan2(dx);
        f.planes[0].data.par_chunks_mut(stride).take(h).enumerate().for_each(|(y, row)| {
            let py = y as f32 - y0;
            for (x, px) in row[..w * 4].chunks_exact_mut(4).enumerate() {
                let pxx = x as f32 - x0;
                let t = match kind {
                    GradType::Linear => (pxx * dx + py * dy) / len2,
                    GradType::Radial => (pxx * pxx + py * py).sqrt() / len,
                    GradType::Circular => ((py.atan2(pxx) - base_angle) / tau).rem_euclid(1.0),
                    GradType::Spiral => {
                        (((py.atan2(pxx) - base_angle) / tau) + (pxx * pxx + py * py).sqrt() / len).rem_euclid(1.0)
                    }
                    GradType::Square => pxx.abs().max(py.abs()) / len,
                }
                .clamp(0.0, 1.0);
                let pos = t * (nc - 1) as f32;
                let i = (pos as usize).min(nc - 2);
                let fr = pos - i as f32;
                let (a, b) = (&colors[i], &colors[i + 1]);
                for k in 0..4 {
                    px[k] = (a[k] + (b[k] - a[k]) * fr + 0.5) as u8;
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
        assert_eq!((li.width, li.height, li.pix_fmt), (1280, 720, PixelFormat::Yuva420p));
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0].planes[3].data[0], 128);
        // Endless without a duration.
        let (_, frames) = pull_all("color", "", 40);
        assert_eq!(frames.len(), 40);
        assert_eq!((frames[0].width, frames[0].height), (320, 240));
        assert_eq!(frames[0].planes[0].data[0], 16);
        assert!(reg().make_filter("color", "c=nosuchcolor").is_err());
        assert!(reg().make_filter("color", "s=0x0").is_err());
        let (li, _) = pull_all("color", "sar=4/3:d=1", 1);
        assert_eq!(li.sar, Rational::new(4, 3));
        let (_, frames) = pull_all("nullsrc", "s=16x16:d=0.2", 100);
        assert_eq!(frames.len(), 5);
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
        // Colour bars: white, yellow, ... black.
        assert_eq!(px(&frames[0], 5, 5), [255, 255, 255]);
        assert_eq!(px(&frames[0], 60, 5), [255, 255, 0]);
        assert_eq!(px(&frames[0], 300, 5), [0, 0, 0]);
        // Grey ramp grows left to right.
        assert!(px(&frames[0], 10, 160)[0] < px(&frames[0], 300, 160)[0]);
        // The gradient strip moves, the counter changes once per second.
        assert_ne!(frames[0].planes[0].data, frames[1].planes[0].data);
        let digits = |f: &VideoFrame| f.planes[0].data[180 * 320 * 3..].to_vec();
        assert_eq!(digits(&frames[0]), digits(&frames[24]));
        assert_ne!(digits(&frames[24]), digits(&frames[25]));
        assert_ne!(digits(&frames[25]), digits(&frames[50]));
        // Decimals make it change every frame.
        let (_, frames) = pull_all("testsrc", "decimals=2:d=1", 3);
        let digits = |f: &VideoFrame| f.planes[0].data[180 * 320 * 3..].to_vec();
        assert_ne!(digits(&frames[0]), digits(&frames[1]));
    }

    #[test]
    fn testsrc2_and_bars() {
        let (li, frames) = pull_all("testsrc2", "d=1", 100);
        assert_eq!((li.pix_fmt, frames.len()), (PixelFormat::Yuv420p, 25));
        assert_ne!(frames[0].planes[0].data, frames[1].planes[0].data);
        // First bar is white, last is black (limited range luma).
        assert!(frames[0].planes[0].data[5 * 320 + 5] >= 233);
        assert!(frames[0].planes[0].data[5 * 320 + 315] <= 18);
        let (li, frames) = pull_all("smptebars", "d=0.1", 10);
        assert_eq!((li.width, li.height, li.pix_fmt), (320, 240, PixelFormat::Yuv420p));
        let f = &frames[0];
        // 75% grey first, 75% blue last; white patch in the bottom row.
        assert_eq!(f.planes[0].data[10 * 320 + 10], 180);
        assert_eq!((f.planes[1].data[5 * 160 + 155], f.planes[0].data[10 * 320 + 310]), (212, 35));
        assert_eq!(f.planes[0].data[230 * 320 + 80], 235);
        assert_eq!(frames[0].planes[0].data, frames[2].planes[0].data);
        let (li, frames) = pull_all("smptehdbars", "d=0.04", 10);
        assert_eq!((li.width, li.height), (1920, 1080));
        assert_eq!(li.color.matrix, ColorMatrix::Bt709);
        assert_eq!(frames[0].planes[0].data[100 * 1920 + 10], 104);
        assert_eq!(frames[0].planes[0].data[100 * 1920 + 300], 180);
        let (_, frames) = pull_all("pal100bars", "d=0.04", 10);
        assert_eq!(frames[0].planes[0].data[0], 235);
        let (_, frames) = pull_all("rgbtestsrc", "s=256x30:d=0.04", 10);
        let d = &frames[0].planes[0].data;
        assert_eq!(&d[200 * 3..200 * 3 + 3], &[200, 0, 0]);
        assert_eq!(&d[(15 * 256 + 100) * 3..(15 * 256 + 100) * 3 + 3], &[0, 100, 0]);
        assert_eq!(&d[(29 * 256 + 7) * 3..(29 * 256 + 7) * 3 + 3], &[0, 0, 7]);
        let (li, frames) = pull_all("yuvtestsrc", "s=256x30:d=0.04", 10);
        assert_eq!(li.pix_fmt, PixelFormat::Yuv444p);
        assert_eq!((frames[0].planes[0].data[77], frames[0].planes[1].data[77]), (77, 128));
        assert_eq!(frames[0].planes[2].data[29 * 256 + 9], 9);
    }

    #[test]
    fn mandelbrot_zooms() {
        let (li, frames) = pull_all("mandelbrot", "s=96x64:maxiter=200:d=0.2", 100);
        assert_eq!((li.pix_fmt, frames.len()), (PixelFormat::Rgb24, 5));
        assert_ne!(frames[0].planes[0].data, frames[4].planes[0].data);
        // Centred on the origin with a wide view: the middle is inside the set (black),
        // the corners escape immediately.
        let (_, frames) = pull_all("mandelbrot", "s=64x64:start_x=-0.5:start_y=0:start_scale=3:maxiter=300:d=0.04", 1);
        let d = &frames[0].planes[0].data;
        let px = |x: usize, y: usize| &d[(y * 64 + x) * 3..(y * 64 + x) * 3 + 3];
        assert_eq!(px(32, 32), &[0, 0, 0]);
        assert_ne!(px(0, 0), &[0, 0, 0]);
        // The set is symmetric about the real axis.
        for x in 0..64 {
            assert_eq!(px(x, 20), px(x, 44));
        }
        assert!(reg().make_filter("mandelbrot", "maxiter=0").is_err());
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
}
