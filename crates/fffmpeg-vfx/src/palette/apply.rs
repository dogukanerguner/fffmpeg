//! `paletteuse`: map RGB(A) video to a 256 colour palette (`pal8` output), with ordered
//! or error-diffusion dithering.
use super::kdtree::PalMap;
use super::{check_rgba, layout, RGBA_FMTS};
use crate::common;
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, Result, VideoFrame};
use rayon::prelude::*;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Dither {
    None,
    Bayer,
    Heckbert,
    FloydSteinberg,
    Sierra2,
    Sierra2_4a,
    Sierra3,
    Burkes,
    Atkinson,
}

/// Error diffusion kernel: `(dx, dy, weight)` taps and log2 of the divisor.
fn kernel(d: Dither) -> (&'static [(i32, usize, i32)], u32) {
    match d {
        Dither::Heckbert => (&[(1, 0, 3), (0, 1, 3), (1, 1, 2)], 3),
        Dither::FloydSteinberg => (&[(1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)], 4),
        Dither::Sierra2 => (&[(1, 0, 4), (2, 0, 3), (-2, 1, 1), (-1, 1, 2), (0, 1, 3), (1, 1, 2), (2, 1, 1)], 4),
        Dither::Sierra2_4a => (&[(1, 0, 2), (-1, 1, 1), (0, 1, 1)], 2),
        Dither::Sierra3 => (
            &[
                (1, 0, 5),
                (2, 0, 3),
                (-2, 1, 2),
                (-1, 1, 4),
                (0, 1, 5),
                (1, 1, 4),
                (2, 1, 2),
                (-1, 2, 2),
                (0, 2, 3),
                (1, 2, 2),
            ],
            5,
        ),
        Dither::Burkes => (&[(1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2)], 5),
        Dither::Atkinson => (&[(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)], 3),
        Dither::None | Dither::Bayer => (&[], 0),
    }
}

const BAYER8: [[i32; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

#[derive(Clone, Copy)]
struct Rect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

struct PaletteUse {
    dither: Dither,
    bayer_scale: u32,
    diff_rect: bool,
    new: bool,
    alpha_threshold: u32,
    video: VecDeque<VideoFrame>,
    palettes: VecDeque<PalMap>,
    current: Option<PalMap>,
    pal_eof: bool,
    prev_in: Option<VideoFrame>,
    prev_out: Option<VideoFrame>,
}

fn read_palette(f: &VideoFrame, alpha_threshold: u32) -> Result<PalMap> {
    check_rgba(f)?;
    if f.width * f.height != 256 {
        return Err(Error::invalid(format!(
            "paletteuse: palette input must contain exactly 256 pixels, got {}x{}",
            f.width, f.height
        )));
    }
    let (r, g, b, a) = layout(f.format)?;
    let mut argb = [0u32; 256];
    let stride = f.planes[0].stride;
    let mut i = 0;
    for y in 0..f.height {
        let row = &f.planes[0].data[y * stride..y * stride + f.width * 4];
        for px in row.chunks_exact(4) {
            argb[i] = (px[a] as u32) << 24 | (px[r] as u32) << 16 | (px[g] as u32) << 8 | px[b] as u32;
            i += 1;
        }
    }
    Ok(PalMap::new(argb, alpha_threshold))
}

/// Bounding rectangle of the pixels that differ between two same-shaped frames.
fn diff_rect(a: &VideoFrame, b: &VideoFrame) -> Option<Rect> {
    let (w, h) = (a.width, a.height);
    let (sa, sb) = (a.planes[0].stride, b.planes[0].stride);
    let rows: Vec<Option<(usize, usize)>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let ra = &a.planes[0].data[y * sa..y * sa + w * 4];
            let rb = &b.planes[0].data[y * sb..y * sb + w * 4];
            if ra == rb {
                return None;
            }
            let first = ra.chunks_exact(4).zip(rb.chunks_exact(4)).position(|(p, q)| p != q)?;
            let last = ra.chunks_exact(4).zip(rb.chunks_exact(4)).rposition(|(p, q)| p != q)?;
            Some((first, last + 1))
        })
        .collect();
    let mut r: Option<Rect> = None;
    for (y, row) in rows.iter().enumerate() {
        if let Some((x0, x1)) = *row {
            r = Some(match r {
                None => Rect { x0, y0: y, x1, y1: y + 1 },
                Some(q) => Rect { x0: q.x0.min(x0), y0: q.y0, x1: q.x1.max(x1), y1: y + 1 },
            });
        }
    }
    r
}

impl PaletteUse {
    fn process(&mut self, frame: VideoFrame) -> Result<VideoFrame> {
        check_rgba(&frame)?;
        let map = self.current.as_ref().ok_or_else(|| Error::invalid("paletteuse: no palette"))?;
        let (w, h) = (frame.width, frame.height);
        let full = Rect { x0: 0, y0: 0, x1: w, y1: h };
        let mut rect = Some(full);
        let mut out = None;
        if self.diff_rect {
            if let (Some(pi), Some(po)) = (&self.prev_in, &self.prev_out) {
                if pi.format == frame.format && pi.width == w && pi.height == h {
                    rect = diff_rect(pi, &frame);
                    out = Some(po.clone());
                }
            }
        }
        let mut out = out.unwrap_or_else(|| VideoFrame::new(PixelFormat::Pal8, w, h));
        out.copy_props(&frame);
        out.color = frame.color;
        out.planes[1].data = map.pal_plane().into();
        if let Some(r) = rect {
            match self.dither {
                Dither::None | Dither::Bayer => {
                    let bayer = (self.dither == Dither::Bayer).then_some(self.bayer_scale);
                    map_ordered(map, &frame, &mut out, r, bayer, self.alpha_threshold)?
                }
                d => diffuse(map, &frame, &mut out, r, d, self.alpha_threshold)?,
            }
        }
        if self.diff_rect {
            self.prev_out = Some(out.clone());
            self.prev_in = Some(frame);
        }
        Ok(out)
    }

    fn set_palette(&mut self, map: PalMap) {
        self.current = Some(map);
        // A different palette invalidates the previous indices.
        self.prev_in = None;
        self.prev_out = None;
    }

    fn drain(&mut self, out: &mut FilterOutput) -> Result<()> {
        loop {
            if self.new {
                if self.video.is_empty() {
                    break;
                }
                if let Some(p) = self.palettes.pop_front() {
                    self.set_palette(p);
                } else if !self.pal_eof {
                    break;
                }
            } else if self.current.is_none() {
                match self.palettes.pop_front() {
                    Some(p) => self.set_palette(p),
                    None => break,
                }
            }
            if !self.new {
                self.palettes.clear();
            }
            if self.current.is_none() {
                break;
            }
            let Some(f) = self.video.pop_front() else { break };
            let o = self.process(f)?;
            out.push((0, Frame::Video(o)));
        }
        if self.pal_eof && self.current.is_none() && self.palettes.is_empty() && !self.video.is_empty() {
            self.video.clear();
            return Err(Error::invalid("paletteuse: the palette input ended without providing a palette"));
        }
        Ok(())
    }
}

#[inline(always)]
fn clip8(v: i32) -> u32 {
    v.clamp(0, 255) as u32
}

/// No dithering / ordered (Bayer) dithering: independent pixels, row-parallel.
fn map_ordered(
    map: &PalMap,
    src: &VideoFrame,
    dst: &mut VideoFrame,
    r: Rect,
    bayer_scale: Option<u32>,
    alpha_threshold: u32,
) -> Result<()> {
    let (ro, go, bo, ao) = layout(src.format)?;
    let sstride = src.planes[0].stride;
    let sdata = &src.planes[0].data;
    let dstride = dst.planes[0].stride;
    let transparent = map.transparent;
    let rows = r.y1 - r.y0;
    let band = common::band_rows(rows);
    let work = |(bi, chunk): (usize, &mut [u8])| {
        for (ry, drow) in chunk.chunks_mut(dstride).enumerate() {
            let y = r.y0 + bi * band + ry;
            let srow = &sdata[y * sstride + r.x0 * 4..y * sstride + r.x1 * 4];
            let drow = &mut drow[r.x0..r.x1];
            let brow = &BAYER8[y & 7];
            for (i, (px, d)) in srow.chunks_exact(4).zip(drow.iter_mut()).enumerate() {
                if let Some(t) = transparent {
                    if (px[ao] as u32) < alpha_threshold {
                        *d = t;
                        continue;
                    }
                }
                let rgb = match bayer_scale {
                    None => (px[ro] as u32) << 16 | (px[go] as u32) << 8 | px[bo] as u32,
                    Some(s) => {
                        let o = (brow[(r.x0 + i) & 7] >> s) - (32 >> s);
                        clip8(px[ro] as i32 + o) << 16 | clip8(px[go] as i32 + o) << 8 | clip8(px[bo] as i32 + o)
                    }
                };
                *d = map.lookup(rgb);
            }
        }
    };
    let region = &mut dst.planes[0].data[r.y0 * dstride..r.y1 * dstride];
    if rows * (r.x1 - r.x0) >= common::PAR_THRESHOLD {
        region.par_chunks_mut(dstride * band).enumerate().for_each(work);
    } else {
        region.chunks_mut(dstride * band).enumerate().for_each(work);
    }
    Ok(())
}

/// Error diffusion (sequential by nature). Errors are accumulated as numerators and
/// divided once when consumed, so nothing is lost to per-tap truncation.
fn diffuse(
    map: &PalMap,
    src: &VideoFrame,
    dst: &mut VideoFrame,
    r: Rect,
    dither: Dither,
    alpha_threshold: u32,
) -> Result<()> {
    let (ro, go, bo, ao) = layout(src.format)?;
    let (taps, shift) = kernel(dither);
    let half = (1i32 << shift) >> 1;
    let w = r.x1 - r.x0;
    let sstride = src.planes[0].stride;
    let dstride = dst.planes[0].stride;
    // Three error rows with a 2 pixel margin on each side, 3 channels per pixel.
    let rowlen = (w + 4) * 3;
    let mut err = vec![0i32; rowlen * 3];
    let transparent = map.transparent;
    for y in r.y0..r.y1 {
        let srow = &src.planes[0].data[y * sstride + r.x0 * 4..y * sstride + r.x1 * 4];
        let drow = &mut dst.planes[0].data[y * dstride + r.x0..y * dstride + r.x1];
        for (x, (px, d)) in srow.chunks_exact(4).zip(drow.iter_mut()).enumerate() {
            let e = (x + 2) * 3;
            if let Some(t) = transparent {
                if (px[ao] as u32) < alpha_threshold {
                    *d = t;
                    continue;
                }
            }
            let cr = clip8(px[ro] as i32 + ((err[e] + half) >> shift));
            let cg = clip8(px[go] as i32 + ((err[e + 1] + half) >> shift));
            let cb = clip8(px[bo] as i32 + ((err[e + 2] + half) >> shift));
            let idx = map.lookup(cr << 16 | cg << 8 | cb);
            *d = idx;
            let p = map.argb[idx as usize];
            let er = cr as i32 - ((p >> 16) & 255) as i32;
            let eg = cg as i32 - ((p >> 8) & 255) as i32;
            let eb = cb as i32 - (p & 255) as i32;
            if er | eg | eb != 0 {
                for &(dx, dy, wt) in taps {
                    let o = dy * rowlen + ((x as i32 + 2 + dx) as usize) * 3;
                    err[o] += er * wt;
                    err[o + 1] += eg * wt;
                    err[o + 2] += eb * wt;
                }
            }
        }
        // Next line: shift the error rows up.
        err.copy_within(rowlen.., 0);
        err[rowlen * 2..].fill(0);
    }
    Ok(())
}

impl Filter for PaletteUse {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(RGBA_FMTS.to_vec())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != 2 || inputs.iter().any(|l| l.media != MediaType::Video) {
            return Err(Error::arg("paletteuse needs two video inputs: the video and the palette"));
        }
        let (v, p) = (&inputs[0], &inputs[1]);
        if v.width == 0 || v.height == 0 {
            return Err(Error::arg("paletteuse: video input has no picture size"));
        }
        if p.width * p.height != 256 {
            return Err(Error::arg(format!(
                "paletteuse: palette input must contain exactly 256 pixels, got {}x{}",
                p.width, p.height
            )));
        }
        for l in inputs {
            if !RGBA_FMTS.contains(&l.pix_fmt) {
                return Err(Error::arg(format!("paletteuse: unsupported input pixel format {}", l.pix_fmt)));
            }
        }
        let mut out = v.clone();
        out.pix_fmt = PixelFormat::Pal8;
        Ok(vec![out])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let frame = frame.into_video()?;
        match pad {
            0 => {
                check_rgba(&frame)?;
                self.video.push_back(frame);
            }
            1 => {
                // Without `new`, only the first palette matters.
                if self.new || (self.current.is_none() && self.palettes.is_empty()) {
                    self.palettes.push_back(read_palette(&frame, self.alpha_threshold)?);
                }
            }
            _ => return Err(Error::arg("paletteuse has two inputs")),
        }
        self.drain(out)
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if pad == 1 {
            self.pal_eof = true;
        }
        self.drain(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.pal_eof = true;
        self.drain(out)
    }
}

pub fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known(
        "paletteuse",
        o,
        &["dither", "bayer_scale", "diff_mode", "new", "alpha_threshold", "debug_kdtree"],
    )?;
    let dither = match common::opt_enum(
        o,
        &["dither"],
        &[
            ("none", 0),
            ("bayer", 1),
            ("heckbert", 2),
            ("floyd_steinberg", 3),
            ("sierra2", 4),
            ("sierra2_4a", 5),
            ("sierra3", 6),
            ("burkes", 7),
            ("atkinson", 8),
        ],
        5,
    )? {
        0 => Dither::None,
        1 => Dither::Bayer,
        2 => Dither::Heckbert,
        3 => Dither::FloydSteinberg,
        4 => Dither::Sierra2,
        5 => Dither::Sierra2_4a,
        6 => Dither::Sierra3,
        7 => Dither::Burkes,
        _ => Dither::Atkinson,
    };
    let bayer_scale = common::opt_i64_range(o, &["bayer_scale"], 2, 0, 5)? as u32;
    let diff_rect = common::opt_enum(o, &["diff_mode"], &[("none", 0), ("rectangle", 1)], 0)? == 1;
    let new = common::opt_bool(o, &["new"], false)?;
    let alpha_threshold = common::opt_i64_range(o, &["alpha_threshold"], 128, 0, 255)? as u32;
    Ok(Box::new(PaletteUse {
        dither,
        bayer_scale,
        diff_rect,
        new,
        alpha_threshold,
        video: VecDeque::new(),
        palettes: VecDeque::new(),
        current: None,
        pal_eof: false,
        prev_in: None,
        prev_out: None,
    }))
}
