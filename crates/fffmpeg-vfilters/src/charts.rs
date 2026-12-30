//! Sources of colours: allrgb, allyuv, haldclutsrc, colorchart, colorspectrum, zoneplate.
//!
//! What they draw was measured on ffmpeg's output, and the pictures are identical to it.
use crate::sources::{boxed, parse_base, Render, SrcBase};
use crate::util::{self, get};
use fffmpeg_core::{ColorInfo, Error, Filter, Options, PixelFormat, Result, VideoFrame};
use rayon::prelude::*;

/// A picture that stays as it is.
struct Still<F> {
    fmt: PixelFormat,
    fmts: &'static [PixelFormat],
    draw: F,
    cached: Option<VideoFrame>,
}

impl<F: Fn(&mut VideoFrame) + Send> Render for Still<F> {
    fn format(&self) -> PixelFormat {
        self.fmt
    }
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(self.fmts.to_vec())
    }
    fn set_format(&mut self, fmt: PixelFormat) {
        if self.fmts.contains(&fmt) {
            (self.fmt, self.cached) = (fmt, None);
        }
    }
    fn color(&self) -> ColorInfo {
        ColorInfo::UNSPECIFIED
    }
    fn render(&mut self, base: &SrcBase, _n: i64) -> Result<VideoFrame> {
        let (fmt, draw) = (self.fmt, &self.draw);
        let f = self.cached.get_or_insert_with(|| {
            let mut f = VideoFrame::new(fmt, base.w, base.h);
            f.color = ColorInfo::UNSPECIFIED;
            draw(&mut f);
            f
        });
        Ok(f.clone())
    }
}

fn still(
    base: SrcBase,
    fmts: &'static [PixelFormat],
    draw: impl Fn(&mut VideoFrame) + Send + 'static,
) -> Result<Box<dyn Filter>> {
    boxed(base, Still { fmt: fmts[0], fmts, draw, cached: None })
}

/// `allrgb`: 256 squares of 256 x 256, each with another blue.
pub fn make_allrgb(o: &Options) -> Result<Box<dyn Filter>> {
    let base = SrcBase { w: 4096, h: 4096, ..parse_base(o, (4096, 4096))? };
    still(base, &[PixelFormat::Rgb24], |f| {
        for (y, row) in f.planes[0].rows_mut().enumerate() {
            for (x, p) in row.chunks_exact_mut(3).take(4096).enumerate() {
                p.copy_from_slice(&[x as u8, y as u8, (x >> 8 | y >> 8 << 4) as u8]);
            }
        }
    })
}

/// `allyuv`: the luma goes up to the middle and down again, eight pixels to a value.
pub fn make_allyuv(o: &Options) -> Result<Box<dyn Filter>> {
    let base = SrcBase { w: 4096, h: 4096, ..parse_base(o, (4096, 4096))? };
    still(base, &[PixelFormat::Yuv444p], |f| {
        let [luma, u, v] = &mut f.planes[..] else { return };
        for (y, ((luma, u), v)) in luma.rows_mut().zip(u.rows_mut()).zip(v.rows_mut()).enumerate() {
            for x in 0..4096 {
                let way = if x < 2048 { x } else { 4095 - x };
                luma[x] = (way >> 3) as u8;
                // (the second half counts down with the highest bit set)
                u[x] = ((way & 7 | if x < 2048 { 0 } else { 8 }) << 4 | y & 15) as u8;
                v[x] = (y >> 4) as u8;
            }
        }
    })
}

/// `haldclutsrc`: red runs fastest, `level * level` steps for every colour.
pub fn make_haldclutsrc(o: &Options) -> Result<Box<dyn Filter>> {
    use PixelFormat::*;
    let level = o.get_parsed::<i64>("level")?.unwrap_or(6);
    if !(2..=16).contains(&level) {
        return Err(Error::arg(format!("haldclutsrc: level {level} out of range [2 - 16]")));
    }
    let side = (level * level * level) as usize;
    let steps = (level * level) as usize;
    let base = SrcBase { w: side, h: side, ..parse_base(o, (side, side))? };
    const FORMATS: &[PixelFormat] = &[
        Rgb24, Bgr24, Rgba, Bgra, Argb, Abgr, Rgb48le, Rgba64le, Gbrp, Gbrap, Gbrp10le, Gbrap10le, Gbrp12le, Gbrap12le,
    ];
    still(base, FORMATS, move |f| {
        let depth = match f.format {
            Rgb48le | Rgba64le => 16,
            Gbrp10le | Gbrap10le => 10,
            Gbrp12le | Gbrap12le => 12,
            _ => 8,
        };
        let most = (1usize << depth) - 1;
        // where red, green, blue and alpha are
        let order: &[usize] = match f.format {
            Bgr24 => &[2, 1, 0],
            Bgra => &[2, 1, 0, 3],
            Argb => &[1, 2, 3, 0],
            Abgr => &[3, 2, 1, 0],
            Gbrp | Gbrp10le | Gbrp12le => &[2, 0, 1],
            Gbrap | Gbrap10le | Gbrap12le => &[2, 0, 1, 3],
            Rgba | Rgba64le => &[0, 1, 2, 3],
            _ => &[0, 1, 2],
        };
        let planar = f.planes.len() > 1;
        for (c, &to) in order.iter().enumerate() {
            let (plane, first, step) = if planar { (to, 0, 1) } else { (0, to, order.len()) };
            for (y, row) in f.planes[plane].rows_mut().enumerate() {
                for x in 0..side {
                    let i = (y * side + x) / steps.pow(c as u32) % steps;
                    let v = if c == 3 { most } else { (i as f32 * (most as f32 / (steps - 1) as f32)) as usize };
                    let at = first + x * step;
                    if depth == 8 {
                        row[at] = v as u8;
                    } else {
                        row[at * 2..at * 2 + 2].copy_from_slice(&(v as u16).to_le_bytes());
                    }
                }
            }
        }
    })
}

/// The patches of `colorchart`, four rows of six.
const REFERENCE: [u32; 24] = [
    0x735244, 0xc29682, 0x627a9d, 0x576c43, 0x8580b1, 0x67bdaa, 0xd67e2c, 0x505ba6, 0xc15a63, 0x5e3c6c, 0x9dbc40,
    0xe0a32e, 0x383d96, 0x469449, 0xaf363c, 0xe7c71f, 0xbb5695, 0x0885a1, 0xf3f3f2, 0xc8c8c8, 0xa0a0a0, 0x7a7a79,
    0x555555, 0x343434,
];
const SKINTONES: [u32; 24] = [
    0x36262b, 0x692b2a, 0x932b2b, 0x4d292a, 0x862b29, 0xc98676, 0x3b2929, 0xc0674c, 0xd09c8d, 0x98523d, 0xa28476,
    0xd4ab96, 0xcd5b1f, 0xa46437, 0xcc885f, 0xb28e74, 0xd2986c, 0xd9a783, 0xcea67e, 0xd0a361, 0xf5b400, 0xd4b87d,
    0xb3a596, 0xc4b869,
];

pub fn make_colorchart(o: &Options) -> Result<Box<dyn Filter>> {
    let (w, h) = match get(o, &["patch_size"]) {
        Some(s) => util::parse_video_size(s)?,
        None => (64, 64),
    };
    let colors = match get(o, &["preset"]) {
        None | Some("reference" | "0") => REFERENCE,
        Some("skintones" | "1") => SKINTONES,
        Some(p) => return Err(Error::arg(format!("colorchart: unknown preset '{p}'"))),
    };
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        return Err(Error::arg("colorchart: invalid patch size"));
    }
    let base = SrcBase { w: 6 * w, h: 4 * h, ..parse_base(o, (6 * w, 4 * h))? };
    still(base, &[PixelFormat::Gbrp], move |f| {
        for (plane, shift) in f.planes.iter_mut().zip([8, 0, 16]) {
            for (y, row) in plane.rows_mut().enumerate() {
                for (x, v) in row.iter_mut().take(6 * w).enumerate() {
                    *v = (colors[y / h * 6 + x / w] >> shift) as u8;
                }
            }
        }
    })
}

/// `colorspectrum`: the hues from left to right, faded downwards. (ffmpeg makes floating
/// point samples; these are the same in 16 bits.)
pub fn make_colorspectrum(o: &Options) -> Result<Box<dyn Filter>> {
    let kind = match get(o, &["type"]) {
        None | Some("black" | "0") => 0,
        Some("white" | "1") => 1,
        Some("all" | "2") => 2,
        Some(t) => return Err(Error::arg(format!("colorspectrum: unknown type '{t}'"))),
    };
    still(parse_base(o, (320, 240))?, &[PixelFormat::Rgb48le], move |f| {
        let (w, h) = (f.width, f.height);
        let hue = |x: usize, turn: f32| {
            let v = (x as f32 / (w as f32 - 1.0)).mul_add(6.0, turn) % 6.0;
            let v = ((v - 3.0).abs() - 1.0).clamp(0.0, 1.0);
            v * v * (3.0 - 2.0 * v)
        };
        let hues: Vec<[f32; 3]> = (0..w).map(|x| [hue(x, 0.0), hue(x, 4.0), hue(x, 2.0)]).collect();
        for (y, row) in f.planes[0].rows_mut().enumerate() {
            let y = y as f32 / (h as f32 - 1.0);
            let white = match kind {
                0 => 0.0,
                1 => 1.0 - y,
                _ => (1.0 - 2.0 * y).max(0.0),
            };
            let light = match kind {
                0 => 1.0 - y,
                2 if y > 0.5 => 2.0 - 2.0 * y,
                _ => 1.0 - white,
            };
            for (p, hue) in row.chunks_exact_mut(6).zip(&hues) {
                for (s, c) in p.chunks_exact_mut(2).zip(hue) {
                    let v = ((c * light + white) * 65535.0).round_ties_even() as u16;
                    s.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    })
}

/// `zoneplate`: the sine of a polynomial of place and time, reckoned with 32 bits.
struct ZonePlate {
    fmt: PixelFormat,
    bits: u32,
    table: Vec<u16>,
    offset: [i32; 3],
    k0: i32,
    kx: i32,
    ky: i32,
    kt: i32,
    kxt: i32,
    kyt: i32,
    kxy: i32,
    kx2: i32,
    ky2: i32,
    kt2: i32,
    chroma: [i32; 2],
}

const ZONE_FORMATS: [PixelFormat; 4] =
    [PixelFormat::Yuv444p, PixelFormat::Yuv444p10le, PixelFormat::Yuv444p12le, PixelFormat::Yuv444p16le];

pub fn make_zoneplate(o: &Options) -> Result<Box<dyn Filter>> {
    let int = |name: &str| match get(o, &[name]) {
        None => Ok(0),
        Some(v) => v.trim().parse::<i32>().map_err(|_| Error::arg(format!("zoneplate: invalid {name} '{v}'"))),
    };
    let bits = if get(o, &["precision"]).is_some() { int("precision")? } else { 10 };
    if !(4..=16).contains(&bits) {
        return Err(Error::arg(format!("zoneplate: precision {bits} out of range [4 - 16]")));
    }
    let r = ZonePlate {
        fmt: PixelFormat::Yuv444p,
        bits: bits as u32,
        table: Vec::new(),
        offset: [int("xo")?, int("yo")?, int("to")?],
        k0: int("k0")?,
        kx: int("kx")?,
        ky: int("ky")?,
        kt: int("kt")?,
        kxt: int("kxt")?,
        kyt: int("kyt")?,
        kxy: int("kxy")?,
        kx2: int("kx2")?,
        ky2: int("ky2")?,
        kt2: int("kt2")?,
        chroma: [int("ku")?, int("kv")?],
    };
    boxed(parse_base(o, (320, 240))?, r)
}

impl Render for ZonePlate {
    fn format(&self) -> PixelFormat {
        self.fmt
    }
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(ZONE_FORMATS.to_vec())
    }
    fn set_format(&mut self, fmt: PixelFormat) {
        if ZONE_FORMATS.contains(&fmt) {
            self.fmt = fmt;
        }
    }
    fn color(&self) -> ColorInfo {
        ColorInfo::full_range()
    }
    fn prepare(&mut self, _base: &SrcBase) -> Result<()> {
        let most = match self.fmt {
            PixelFormat::Yuv444p10le => 1023.0f32,
            PixelFormat::Yuv444p12le => 4095.0,
            PixelFormat::Yuv444p16le => 65535.0,
            _ => 255.0,
        };
        let n = 1u32 << self.bits;
        let turn = |i: u32| 2.0 * std::f64::consts::PI * f64::from(i) / f64::from(n);
        self.table = (0..n).map(|i| ((0.5 + 0.5 * (turn(i) as f32).sin()) * most).round_ties_even() as u16).collect();
        Ok(())
    }
    fn render(&mut self, base: &SrcBase, n: i64) -> Result<VideoFrame> {
        let (w, h) = (base.w, base.h);
        let mut f = VideoFrame::new(self.fmt, w, h);
        let wide = self.fmt.bytes_per_sample() == 2;
        let s = &*self;
        let t = (n as i32).wrapping_add(s.offset[2]);
        // one over the width, and over half of it, in 1/65536
        let (over, over_half) = (65535 / w.max(1) as i32, 65535 / (w / 2).max(1) as i32);
        for (plane, more) in f.planes.iter_mut().zip([0, s.chroma[0], s.chroma[1]]) {
            let stride = plane.stride;
            plane.data.par_chunks_mut(stride).take(h).enumerate().for_each(|(y, row)| {
                let dy = (y as i32 - h as i32 / 2).wrapping_sub(s.offset[1]);
                let down = y as i32 + 1;
                let line = [
                    more,
                    s.k0,
                    s.ky.wrapping_mul(down),
                    s.kt.wrapping_mul(t),
                    s.kyt.wrapping_mul(t).wrapping_mul(down),
                    s.kt2.wrapping_mul(t).wrapping_mul(t) >> 1,
                    s.ky2.wrapping_mul(dy).wrapping_mul(dy) / h.max(1) as i32,
                ];
                let line = line.iter().fold(0i32, |a, b| a.wrapping_add(*b));
                let across = s.kx.wrapping_add(s.kxt.wrapping_mul(t));
                let slope = s.kxy.wrapping_mul(dy).wrapping_mul(over_half);
                let curve = s.kx2.wrapping_mul(over);
                for x in 0..w {
                    let dx = (x as i32 - w as i32 / 2).wrapping_sub(s.offset[0]);
                    let phase = line
                        .wrapping_add(across.wrapping_mul(x as i32 + 1))
                        .wrapping_add(slope.wrapping_mul(dx.wrapping_add(1)) >> 16)
                        .wrapping_add(curve.wrapping_mul(dx).wrapping_mul(dx) >> 16);
                    let v = s.table[phase as usize & (s.table.len() - 1)];
                    if wide {
                        row[2 * x..2 * x + 2].copy_from_slice(&v.to_le_bytes());
                    } else {
                        row[x] = v as u8;
                    }
                }
            });
        }
        Ok(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::{FilterOutput, Frame};

    fn picture(make: fn(&Options) -> Result<Box<dyn Filter>>, args: &str, fmt: PixelFormat) -> VideoFrame {
        let mut o = Options::new();
        for (k, v) in args.split(':').filter_map(|a| a.split_once('=')) {
            o.set(k, v);
        }
        let mut f = make(&o).unwrap();
        assert!(f.negotiate_output_pix_fmt(fmt, fmt));
        f.configure(&[]).unwrap();
        let mut out: FilterOutput = Default::default();
        f.pull(&mut out).unwrap();
        match out.pop() {
            Some((0, Frame::Video(v))) => v,
            _ => panic!("no picture"),
        }
    }

    #[test]
    fn every_colour_is_there() {
        let f = picture(make_allrgb, "", PixelFormat::Rgb24);
        let mut seen = vec![false; 1 << 24];
        f.planes[0].rows().flat_map(|r| r[..4096 * 3].chunks_exact(3)).for_each(|p| {
            seen[usize::from(p[0]) << 16 | usize::from(p[1]) << 8 | usize::from(p[2])] = true;
        });
        assert!(seen.iter().all(|s| *s));
        let f = picture(make_allyuv, "", PixelFormat::Yuv444p);
        seen.fill(false);
        for y in 0..4096 {
            let [a, b, c] = [0, 1, 2].map(|p: usize| f.planes[p].row(y));
            for x in 0..4096 {
                seen[usize::from(a[x]) << 16 | usize::from(b[x]) << 8 | usize::from(c[x])] = true;
            }
        }
        assert!(seen.iter().all(|s| *s));
    }

    #[test]
    fn charts() {
        let f = picture(make_colorchart, "patch_size=5x7", PixelFormat::Gbrp);
        assert_eq!((f.width, f.height), (30, 28));
        assert_eq!([2, 0, 1].map(|p: usize| f.planes[p].row(8)[6]), [80, 91, 166]);
        let f = picture(make_haldclutsrc, "level=3", PixelFormat::Rgb24);
        assert_eq!(f.planes[0].row(0)[..9], [0, 0, 0, 31, 0, 0, 63, 0, 0]);
        let f = picture(make_haldclutsrc, "level=3", PixelFormat::Gbrp10le);
        assert_eq!(f.planes[2].row(0)[..6], [0, 0, 127, 0, 255, 0]);
        let f = picture(make_colorspectrum, "s=1x1", PixelFormat::Rgb48le);
        assert_eq!(f.width, 1);
    }

    #[test]
    fn zone_plates() {
        // values of ffmpeg
        let row = |args: &str| picture(make_zoneplate, args, PixelFormat::Yuv444p).planes[0].row(0)[..8].to_vec();
        assert_eq!(row("s=8x1:kx2=64:xo=2"), [253, 247, 217, 181, 152, 133, 128, 133]);
        assert_eq!(row("s=8x4:kxy=64"), [198, 176, 152, 128, 103, 79, 57, 37]);
        assert_eq!(row("s=8x1:kx=256"), [255, 127, 0, 128, 255, 127, 0, 128]);
        // nothing is too large
        let m = i32::MIN;
        row(&format!(
            "s=8x1:kx={m}:kxy={m}:kx2={m}:ky2={m}:kt2={m}:xo={m}:yo={m}:to={m}:k0={m}:kt={m}:kxt={m}:kyt={m}"
        ));
    }
}
