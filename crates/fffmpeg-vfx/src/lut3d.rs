//! `lut3d` (Iridas / Resolve `.cube` files) and `haldclut` (Hald colour look-up image as
//! second input): colour grading through a 3D lattice with nearest, trilinear,
//! tetrahedral (default), pyramid or prism interpolation. 8-bit RGB, values truncated as
//! the reference does.
use crate::common::{
    check_frame, check_known, fmts, normalize_planes, opt, opt_enum, wrap, VideoFilter, GBR8, GBR_DEEP, RGB8,
};
use fffmpeg_core::{
    Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, Registry, Result, VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;

/// `a * b + c` the way the reference build evaluates it: fused on Apple's AArch64 (Clang
/// contracts the expression), separate operations elsewhere (also in the builds for AArch64
/// Linux, which GCC makes).
#[inline(always)]
fn madd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
    {
        a * b + c
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Interp {
    Nearest,
    Trilinear,
    Tetrahedral,
    Pyramid,
    Prism,
}

/// A cubic lattice of RGB triples in 0..1, red index varying fastest.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3 {
    pub size: usize,
    pub data: Vec<[f32; 3]>,
    /// Input range mapped onto the lattice (`DOMAIN_MIN` / `DOMAIN_MAX`).
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Lut3 {
    pub fn identity(size: usize) -> Lut3 {
        let n = size.max(2);
        let mut data = Vec::with_capacity(n * n * n);
        let s = 1.0 / (n - 1) as f32;
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    data.push([r as f32 * s, g as f32 * s, b as f32 * s]);
                }
            }
        }
        Lut3 { size: n, data, min: [0.0; 3], max: [1.0; 3] }
    }

    /// Parse the text of a `.cube` file.
    pub fn parse_cube(text: &str) -> Result<Lut3> {
        let mut size = 0usize;
        let (mut min, mut max) = ([0f32; 3], [1f32; 3]);
        let mut data: Vec<[f32; 3]> = Vec::new();
        let three = |it: &mut std::str::SplitWhitespace| -> Option<[f32; 3]> {
            let mut v = [0f32; 3];
            for x in v.iter_mut() {
                *x = it.next()?.parse().ok()?;
            }
            Some(v)
        };
        for line in text.lines() {
            let line = line.trim().trim_start_matches('\u{feff}');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut it = line.split_whitespace();
            let Some(first) = it.next() else { continue };
            match first {
                "LUT_3D_SIZE" => {
                    size = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                    if !(2..=256).contains(&size) {
                        return Err(Error::invalid("lut3d: Too large or invalid 3D LUT size"));
                    }
                    data.reserve(size * size * size);
                }
                "LUT_1D_SIZE" => return Err(Error::unsupported("lut3d: 1D LUT files are not supported")),
                "DOMAIN_MIN" => min = three(&mut it).ok_or_else(|| Error::invalid("lut3d: bad DOMAIN_MIN"))?,
                "DOMAIN_MAX" => max = three(&mut it).ok_or_else(|| Error::invalid("lut3d: bad DOMAIN_MAX"))?,
                "TITLE"
                | "LUT_3D_INPUT_RANGE"
                | "LUT_1D_INPUT_RANGE"
                | "LUT_IN_VIDEO_RANGE"
                | "LUT_OUT_VIDEO_RANGE" => {}
                _ => {
                    let mut all = line.split_whitespace();
                    if let Some(v) = three(&mut all) {
                        if size == 0 {
                            return Err(Error::invalid("lut3d: LUT_3D_SIZE is missing"));
                        }
                        if data.len() < size * size * size {
                            data.push(v);
                        }
                    } else if first.chars().next().is_some_and(|c| c.is_ascii_digit() || c == '-' || c == '.') {
                        return Err(Error::invalid(format!("lut3d: malformed line '{line}'")));
                    }
                }
            }
        }
        if size == 0 || data.len() != size * size * size {
            return Err(Error::invalid(format!(
                "lut3d: the file holds {} entries, {} are needed for LUT_3D_SIZE {size}",
                data.len(),
                size * size * size
            )));
        }
        if (0..3).any(|i| !(max[i] > min[i])) {
            return Err(Error::invalid("lut3d: empty input domain"));
        }
        Ok(Lut3 { size, data, min, max })
    }

    /// A Hald CLUT picture (planar GBR, square, side = level³).
    pub fn from_hald(f: &VideoFrame) -> Result<Lut3> {
        if f.width != f.height {
            return Err(Error::arg("haldclut: The Hald CLUT must be a squared image."));
        }
        let mut level = 1usize;
        while level * level * level < f.width {
            level += 1;
        }
        if level * level * level != f.width || level < 2 {
            return Err(Error::arg(format!(
                "haldclut: The Hald CLUT width does not match the level (width {} is not a cube)",
                f.width
            )));
        }
        let size = level * level;
        if size > 256 {
            return Err(Error::arg("haldclut: Too large Hald CLUT"));
        }
        let w = f.width;
        let mut data = Vec::with_capacity(size * size * size);
        let (g, b, r) = (&f.planes[0], &f.planes[1], &f.planes[2]);
        for i in 0..size * size * size {
            let (x, y) = (i % w, i / w);
            data.push([
                r.data[y * r.stride + x] as f32 / 255.0,
                g.data[y * g.stride + x] as f32 / 255.0,
                b.data[y * b.stride + x] as f32 / 255.0,
            ]);
        }
        Ok(Lut3 { size, data, min: [0.0; 3], max: [1.0; 3] })
    }

    #[inline]
    fn at(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        self.data[(b * self.size + g) * self.size + r]
    }

    /// Look up one colour given in lattice coordinates (`0..=size-1`).
    #[inline]
    fn sample(&self, interp: Interp, x: f32, y: f32, z: f32) -> [f32; 3] {
        let n1 = self.size - 1;
        if interp == Interp::Nearest {
            let i = |v: f32| ((v + 0.5) as usize).min(n1);
            return self.at(i(x), i(y), i(z));
        }
        let (x0, y0, z0) = ((x as usize).min(n1), (y as usize).min(n1), (z as usize).min(n1));
        let (x1, y1, z1) = ((x0 + 1).min(n1), (y0 + 1).min(n1), (z0 + 1).min(n1));
        let (dr, dg, db) = (x - x0 as f32, y - y0 as f32, z - z0 as f32);
        let c000 = self.at(x0, y0, z0);
        let c111 = self.at(x1, y1, z1);
        let mut o = [0f32; 3];
        match interp {
            Interp::Trilinear => {
                let (c100, c010, c110) = (self.at(x1, y0, z0), self.at(x0, y1, z0), self.at(x1, y1, z0));
                let (c001, c101, c011) = (self.at(x0, y0, z1), self.at(x1, y0, z1), self.at(x0, y1, z1));
                for k in 0..3 {
                    let l = |a: f32, b: f32, t: f32| madd(b - a, t, a);
                    let c00 = l(c000[k], c100[k], dr);
                    let c10 = l(c010[k], c110[k], dr);
                    let c01 = l(c001[k], c101[k], dr);
                    let c11 = l(c011[k], c111[k], dr);
                    o[k] = l(l(c00, c10, dg), l(c01, c11, dg), db);
                }
            }
            Interp::Tetrahedral => {
                let (w, a, b) = if dr > dg {
                    if dg > db {
                        ([1.0 - dr, dr - dg, dg - db, db], self.at(x1, y0, z0), self.at(x1, y1, z0))
                    } else if dr > db {
                        ([1.0 - dr, dr - db, db - dg, dg], self.at(x1, y0, z0), self.at(x1, y0, z1))
                    } else {
                        ([1.0 - db, db - dr, dr - dg, dg], self.at(x0, y0, z1), self.at(x1, y0, z1))
                    }
                } else if db > dg {
                    ([1.0 - db, db - dg, dg - dr, dr], self.at(x0, y0, z1), self.at(x0, y1, z1))
                } else if db > dr {
                    ([1.0 - dg, dg - db, db - dr, dr], self.at(x0, y1, z0), self.at(x0, y1, z1))
                } else {
                    ([1.0 - dg, dg - dr, dr - db, db], self.at(x0, y1, z0), self.at(x1, y1, z0))
                };
                for k in 0..3 {
                    // `w0*c000 + w1*a + w2*b + w3*c111` as the reference build contracts it:
                    // the first product is fused into the sum with the second.
                    o[k] = madd(w[3], c111[k], madd(w[2], b[k], madd(w[0], c000[k], w[1] * a[k])));
                }
            }
            Interp::Pyramid => {
                if dg > dr && db > dr {
                    let (c001, c010, c011) = (self.at(x0, y0, z1), self.at(x0, y1, z0), self.at(x0, y1, z1));
                    for k in 0..3 {
                        o[k] = madd(
                            (c011[k] - c001[k] - c010[k] + c000[k]) * dg,
                            db,
                            madd(
                                c001[k] - c000[k],
                                db,
                                madd(c010[k] - c000[k], dg, madd(c111[k] - c011[k], dr, c000[k])),
                            ),
                        );
                    }
                } else if dr > dg && db > dg {
                    let (c001, c100, c101) = (self.at(x0, y0, z1), self.at(x1, y0, z0), self.at(x1, y0, z1));
                    for k in 0..3 {
                        o[k] = madd(
                            (c101[k] - c001[k] - c100[k] + c000[k]) * dr,
                            db,
                            madd(
                                c001[k] - c000[k],
                                db,
                                madd(c111[k] - c101[k], dg, madd(c100[k] - c000[k], dr, c000[k])),
                            ),
                        );
                    }
                } else {
                    let (c010, c110, c100) = (self.at(x0, y1, z0), self.at(x1, y1, z0), self.at(x1, y0, z0));
                    for k in 0..3 {
                        o[k] = madd(
                            (c110[k] - c100[k] - c010[k] + c000[k]) * dr,
                            dg,
                            madd(
                                c111[k] - c110[k],
                                db,
                                madd(c010[k] - c000[k], dg, madd(c100[k] - c000[k], dr, c000[k])),
                            ),
                        );
                    }
                }
            }
            Interp::Prism => {
                let (c010, c101) = (self.at(x0, y1, z0), self.at(x1, y0, z1));
                if db > dr {
                    let (c001, c011) = (self.at(x0, y0, z1), self.at(x0, y1, z1));
                    for k in 0..3 {
                        o[k] = madd(
                            (c001[k] - c011[k] - c101[k] + c111[k]) * dr,
                            dg,
                            madd(
                                (c000[k] - c010[k] - c001[k] + c011[k]) * db,
                                dg,
                                madd(
                                    c010[k] - c000[k],
                                    dg,
                                    madd(c101[k] - c001[k], dr, madd(c001[k] - c000[k], db, c000[k])),
                                ),
                            ),
                        );
                    }
                } else {
                    let (c110, c100) = (self.at(x1, y1, z0), self.at(x1, y0, z0));
                    for k in 0..3 {
                        o[k] = madd(
                            (c000[k] - c010[k] - c100[k] + c110[k]) * dr,
                            dg,
                            madd(
                                (c100[k] - c110[k] - c101[k] + c111[k]) * db,
                                dg,
                                madd(
                                    c010[k] - c000[k],
                                    dg,
                                    madd(c100[k] - c000[k], dr, madd(c101[k] - c100[k], db, c000[k])),
                                ),
                            ),
                        );
                    }
                }
            }
            Interp::Nearest => {}
        }
        o
    }

    /// Per input level up to `max` and channel: the lattice coordinate.
    fn coords(&self, max: usize) -> [Vec<f32>; 3] {
        let mut t: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; max + 1]);
        let n1 = (self.size - 1) as f32;
        for (c, tc) in t.iter_mut().enumerate() {
            let plain = self.min[c] == 0.0 && self.max[c] == 1.0;
            // The sample is normalised first and then scaled to the lattice: the order
            // matters for lattice sizes that are not 2^n + 1.
            let unit = 1.0f32 / max as f32;
            for (v, o) in tc.iter_mut().enumerate() {
                *o = if plain {
                    (v as f32 * unit) * n1
                } else {
                    (((v as f32 / max as f32) - self.min[c]) / (self.max[c] - self.min[c])).clamp(0.0, 1.0) * n1
                };
            }
        }
        t
    }

    /// Apply to a frame in place (planar GBR, or packed RGB with 8 bits).
    pub fn apply(&self, f: &mut VideoFrame, interp: Interp) {
        let max = crate::common::peak(f.format);
        let coords = self.coords(max as usize);
        if max > 255 {
            let top = max as f32;
            crate::colour::map_rgb_deep(f, |p| {
                let at = |c: usize| coords[c][p[c].min(max) as usize];
                let o = self.sample(interp, at(0), at(1), at(2)).map(|v| (v * top).clamp(0.0, top) as i32);
                [o[0], o[1], o[2], p[3]]
            });
            return;
        }
        let (w, h) = (f.width, f.height);
        let to8 = |v: f32| (v * 255.0).clamp(0.0, 255.0) as u8;
        if matches!(f.format, PixelFormat::Gbrp | PixelFormat::Gbrap) {
            let [g, b, r, ..] = &mut f.planes[..] else { return };
            let (gs, bs, rs) = (g.stride, b.stride, r.stride);
            g.data.par_chunks_mut(gs).zip(b.data.par_chunks_mut(bs)).zip(r.data.par_chunks_mut(rs)).take(h).for_each(
                |((gr, br), rr)| {
                    for x in 0..w {
                        let o = self.sample(
                            interp,
                            coords[0][rr[x] as usize],
                            coords[1][gr[x] as usize],
                            coords[2][br[x] as usize],
                        );
                        rr[x] = to8(o[0]);
                        gr[x] = to8(o[1]);
                        br[x] = to8(o[2]);
                    }
                },
            );
            return;
        }
        let (step, ro, go, bo) = match f.format {
            PixelFormat::Rgb24 => (3, 0, 1, 2),
            PixelFormat::Bgr24 => (3, 2, 1, 0),
            PixelFormat::Rgba => (4, 0, 1, 2),
            PixelFormat::Bgra => (4, 2, 1, 0),
            PixelFormat::Argb => (4, 1, 2, 3),
            PixelFormat::Abgr => (4, 3, 2, 1),
            _ => return,
        };
        let p = &mut f.planes[0];
        let stride = p.stride;
        p.data.par_chunks_mut(stride).take(h).for_each(|row| {
            for px in row[..w * step].chunks_exact_mut(step) {
                let o = self.sample(
                    interp,
                    coords[0][px[ro] as usize],
                    coords[1][px[go] as usize],
                    coords[2][px[bo] as usize],
                );
                px[ro] = to8(o[0]);
                px[go] = to8(o[1]);
                px[bo] = to8(o[2]);
            }
        });
    }
}

fn rgb_formats() -> Vec<PixelFormat> {
    fmts(&[RGB8, GBR8, GBR_DEEP])
}

fn opt_interp(o: &Options) -> Result<Interp> {
    Ok(
        match opt_enum(
            o,
            &["interp"],
            &[("nearest", 0), ("trilinear", 1), ("tetrahedral", 2), ("pyramid", 3), ("prism", 4)],
            2,
        )? {
            0 => Interp::Nearest,
            1 => Interp::Trilinear,
            3 => Interp::Pyramid,
            4 => Interp::Prism,
            _ => Interp::Tetrahedral,
        },
    )
}

struct Lut3d {
    lut: Lut3,
    interp: Interp,
}

impl VideoFilter for Lut3d {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(rgb_formats())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        self.lut.apply(&mut frame, self.interp);
        out.push(frame);
        Ok(())
    }
}

fn make_lut3d(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("lut3d", o, &["file", "interp"])?;
    let interp = opt_interp(o)?;
    let lut = match opt(o, &["file"]) {
        None => Lut3::identity(33),
        Some(path) => {
            let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
            if path.rfind('.').is_none() {
                return Err(Error::arg("lut3d: Unable to guess the format from the extension"));
            }
            if ext != "cube" {
                return Err(Error::unsupported(format!(
                    "lut3d: '.{ext}' files are not supported (only Iridas/Resolve .cube)"
                )));
            }
            let text = std::fs::read(path).map_err(|e| Error::arg(format!("lut3d: {path}: {e}")))?;
            Lut3::parse_cube(&String::from_utf8_lossy(&text))?
        }
    };
    Ok(wrap(Lut3d { lut, interp }))
}

/// `[video][clut] haldclut`: the latest CLUT picture colours the video.
struct HaldClut {
    interp: Interp,
    lut: Option<Lut3>,
    pending: VecDeque<VideoFrame>,
    eof: [bool; 2],
}

impl HaldClut {
    fn run(&mut self, out: &mut FilterOutput) {
        let Some(lut) = &self.lut else {
            if self.eof[1] {
                // No CLUT ever arrived: nothing can be produced.
                self.pending.clear();
            }
            return;
        };
        while let Some(mut f) = self.pending.pop_front() {
            lut.apply(&mut f, self.interp);
            out.push((0, Frame::Video(f)));
        }
    }
}

impl Filter for HaldClut {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(rgb_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != 2 {
            return Err(Error::arg("haldclut: two video inputs are required (video, CLUT)"));
        }
        let c = &inputs[1];
        if c.width != c.height {
            return Err(Error::arg("haldclut: The Hald CLUT must be a squared image."));
        }
        self.lut = None;
        self.pending.clear();
        self.eof = [false; 2];
        Ok(vec![inputs[0].clone()])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        check_frame(&f, None)?;
        normalize_planes(&mut f);
        if pad == 1 {
            let g =
                if f.format == PixelFormat::Gbrp { f } else { fffmpeg_core::pixconv::convert(&f, PixelFormat::Gbrp)? };
            self.lut = Some(Lut3::from_hald(&g)?);
        } else {
            if !rgb_formats().contains(&f.format) {
                return Err(Error::invalid(format!("haldclut: unexpected pixel format {}", f.format)));
            }
            self.pending.push_back(f);
        }
        self.run(out);
        Ok(())
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if pad < 2 {
            self.eof[pad] = true;
        }
        self.run(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.run(out);
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.eof[0] && self.pending.is_empty()
    }
}

fn make_haldclut(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("haldclut", o, &["interp", "clut", "shortest", "repeatlast", "eof_action"])?;
    for k in ["shortest", "repeatlast", "eof_action"] {
        if let Some(v) = opt(o, &[k]) {
            let default = match k {
                "shortest" => matches!(v, "0" | "false"),
                "repeatlast" => matches!(v, "1" | "true"),
                _ => matches!(v, "repeat" | "0"),
            };
            if !default {
                return Err(Error::unsupported(format!("haldclut: {k}={v} is not supported")));
            }
        }
    }
    if let Some(v) = opt(o, &["clut"]) {
        if !matches!(v, "all" | "1") {
            return Err(Error::unsupported(format!(
                "haldclut: clut={v} is not supported (every CLUT frame replaces the table)"
            )));
        }
    }
    Ok(Box::new(HaldClut { interp: opt_interp(o)?, lut: None, pending: VecDeque::new(), eof: [false; 2] }))
}

pub fn register(reg: &mut Registry) {
    crate::common::add(reg, "lut3d", "Adjust colors using a 3D LUT.", &["file", "interp"], make_lut3d);
    crate::common::add_sig(reg, "haldclut", "Adjust colors using a Hald CLUT.", &[], "VV->V", make_haldclut);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    /// A reproducible, clearly non-linear table.
    fn cube_text(n: usize) -> String {
        let mut s =
            format!("TITLE \"test\"\n# comment\nLUT_3D_SIZE {n}\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\n");
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0 - 0.5
        };
        let d = (n - 1) as f32;
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let v = [
                        ((r as f32 / d).powf(1.3) + 0.1 * rnd()).clamp(0.0, 1.0),
                        ((g as f32 / d) * 0.9 + 0.1 * rnd()).clamp(0.0, 1.0),
                        ((b as f32 / d).powf(0.8) + 0.1 * rnd()).clamp(0.0, 1.0),
                    ];
                    s.push_str(&format!("{:.6} {:.6} {:.6}\n", v[0], v[1], v[2]));
                }
            }
        }
        s
    }

    #[test]
    fn cube_parser() {
        let l = Lut3::parse_cube(&cube_text(4)).unwrap();
        assert_eq!((l.size, l.data.len()), (4, 64));
        assert!(Lut3::parse_cube("LUT_3D_SIZE 2\n0 0 0\n").is_err());
        assert!(Lut3::parse_cube("0 0 0\n").is_err());
        assert!(Lut3::parse_cube("LUT_3D_SIZE 999\n").is_err());
        assert!(Lut3::parse_cube("LUT_1D_SIZE 4\n").is_err());
        let id = Lut3::identity(2);
        assert_eq!(id.at(1, 0, 0), [1.0, 0.0, 0.0]);
        assert_eq!(id.at(0, 0, 1), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn every_interpolation_matches_ffmpeg() {
        let dir = TempDir::new("lut3d");
        for n in [5usize, 6, 16, 17] {
            let p = dir.path(&format!("t{n}.cube"));
            std::fs::write(&p, cube_text(n)).unwrap();
            for interp in ["nearest", "trilinear", "tetrahedral", "pyramid", "prism"] {
                for fmt in [PixelFormat::Gbrp, PixelFormat::Rgb24, PixelFormat::Bgra] {
                    let frames = clip(fmt, 256, 192, 2);
                    let args = format!("{}:interp={interp}", arg_path(&p));
                    if let Some(db) = compare_with_ffmpeg("lut3d", &args, &format!("lut3d={args}"), &frames) {
                        assert!(db.is_infinite(), "lut3d size {n} {interp} on {fmt}: {db:.2} dB, expected identical");
                    }
                }
            }
        }
        assert!(registry().make_filter("lut3d", "/nonexistent.cube").is_err());
        assert!(registry().make_filter("lut3d", "x.3dl").is_err());
    }

    #[test]
    fn flat_regions_and_ties_match_ffmpeg() {
        // Lattices with repeated values and pictures with equal channels hit the exact
        // ties where only the order of the float operations decides the last bit.
        let dir = TempDir::new("lut3d");
        for n in [9usize, 16] {
            let d = (n - 1) as f32;
            let mut s = format!("LUT_3D_SIZE {n}\n");
            for b in 0..n {
                for g in 0..n {
                    for r in 0..n {
                        let v = [
                            (r as f32 / d).powf(1.4),
                            (g as f32 / d * 0.8 + b as f32 / (5.0 * d)).min(1.0),
                            ((b / 3) as f32 * 3.0 / d).min(1.0),
                        ];
                        s.push_str(&format!("{:.6} {:.6} {:.6}\n", v[0], v[1], v[2]));
                    }
                }
            }
            let p = dir.path(&format!("flat{n}.cube"));
            std::fs::write(&p, s).unwrap();
            let mut f = VideoFrame::new(PixelFormat::Rgb24, 256, 256);
            for y in 0..256usize {
                for x in 0..256usize {
                    let px = match (x / 64, y / 64) {
                        (0, _) => [x as u8 * 4, x as u8 * 4, y as u8],
                        (1, _) => [y as u8, (x * 3) as u8, y as u8],
                        (2, _) => [(x + y) as u8, y as u8, y as u8],
                        _ => [(x * 17 % 256) as u8, (y * 17 % 256) as u8, ((x ^ y) * 15 % 256) as u8],
                    };
                    f.planes[0].data[(y * 256 + x) * 3..][..3].copy_from_slice(&px);
                }
            }
            for interp in ["nearest", "trilinear", "tetrahedral", "pyramid", "prism"] {
                let args = format!("{}:interp={interp}", arg_path(&p));
                if let Some(db) = compare_with_ffmpeg("lut3d", &args, &format!("lut3d={args}"), &[f.clone()]) {
                    assert!(db.is_infinite(), "lut3d size {n} {interp}: {db:.2} dB, expected identical");
                }
            }
        }
    }

    #[test]
    fn identity_tables_keep_the_picture() {
        let f = pattern(PixelFormat::Rgb24, 64, 32, 1);
        let out = run_ok("lut3d", "", vec![f.clone()]);
        assert!(max_diff(&f, &out[0]) <= 1);
        // A level-2 Hald identity: 8x8 picture, 4 lattice points per axis.
        let mut clut = VideoFrame::new(PixelFormat::Gbrp, 8, 8);
        for i in 0..64usize {
            let (r, g, b) = (i % 4, (i / 4) % 4, i / 16);
            clut.planes[2].data[i] = (r * 85) as u8;
            clut.planes[0].data[i] = (g * 85) as u8;
            clut.planes[1].data[i] = (b * 85) as u8;
        }
        let lut = Lut3::from_hald(&clut).unwrap();
        assert_eq!(lut.size, 4);
        let main = pattern(PixelFormat::Gbrp, 32, 32, 2);
        let mut h = Harness::new("haldclut", "", &[&main, &clut]).unwrap();
        let mut out = h.push(0, main.clone()).unwrap();
        assert!(out.is_empty(), "waits for the CLUT");
        out.extend(h.push(1, clut.clone()).unwrap());
        out.extend(h.push(0, main.clone()).unwrap());
        assert_eq!(out.len(), 2);
        assert!(max_diff(&main, &out[0]) <= 1);
        let bad = VideoFrame::new(PixelFormat::Gbrp, 9, 9);
        assert!(Lut3::from_hald(&bad).is_err());
    }
}
