//! `palettegen`: build an optimal ≤256 colour palette from a colour histogram.
//!
//! The histogram is exact (one entry per distinct 24-bit colour). Quantisation is a
//! variance-driven median cut in OkLab: the box with the largest weighted squared error
//! is split along its widest-variance axis at the position that minimises the error of
//! the two halves; each box becomes its weighted mean colour.
use super::oklab::{self, Lab};
use super::{check_rgba, layout, RGBA_FMTS};
use crate::color::Rgba;
use crate::common::{self, VideoFilter};
use fffmpeg_core::{ColorInfo, Filter, LinkInfo, Options, PixelFormat, Rational, Result, VideoFrame};
use rayon::prelude::*;

const ALPHA_OPAQUE: u8 = 128;

/// Exact colour histogram: open addressing, keys are `0x01RRGGBB` (0 = empty slot).
pub(crate) struct ColorTable {
    keys: Vec<u32>,
    counts: Vec<u64>,
    len: usize,
}

impl ColorTable {
    pub fn new(cap_pow2: usize) -> ColorTable {
        ColorTable { keys: vec![0; cap_pow2], counts: vec![0; cap_pow2], len: 0 }
    }
    #[inline]
    pub fn add(&mut self, rgb: u32, n: u64) {
        let key = (rgb & 0xff_ffff) | 0x0100_0000;
        let mask = self.keys.len() - 1;
        let mut h = (key.wrapping_mul(0x9E37_79B1) >> 8) as usize & mask;
        loop {
            let k = self.keys[h];
            if k == key {
                self.counts[h] += n;
                return;
            }
            if k == 0 {
                self.keys[h] = key;
                self.counts[h] = n;
                self.len += 1;
                if self.len * 2 > self.keys.len() {
                    self.grow();
                }
                return;
            }
            h = (h + 1) & mask;
        }
    }
    fn grow(&mut self) {
        let mut bigger = ColorTable::new(self.keys.len() * 2);
        for (k, c) in self.keys.iter().zip(&self.counts) {
            if *k != 0 {
                bigger.add(*k, *c);
            }
        }
        *self = bigger;
    }
    pub fn merge(&mut self, other: &ColorTable) {
        for (k, c) in other.keys.iter().zip(&other.counts) {
            if *k != 0 {
                self.add(*k, *c);
            }
        }
    }
    /// (rgb, count) pairs sorted by colour (deterministic order).
    pub fn entries(&self) -> Vec<(u32, u64)> {
        let mut v: Vec<(u32, u64)> =
            self.keys.iter().zip(&self.counts).filter(|(k, _)| **k != 0).map(|(k, c)| (*k & 0xff_ffff, *c)).collect();
        v.par_sort_unstable();
        v
    }
}

/// Count the colours of one frame (optionally only pixels that differ from `prev`).
fn count_frame(f: &VideoFrame, prev: Option<&VideoFrame>, skip_transparent: bool, into: &mut ColorTable) -> Result<()> {
    let (ro, go, bo, ao) = layout(f.format)?;
    let (w, h) = (f.width, f.height);
    let stride = f.planes[0].stride;
    let data = &f.planes[0].data;
    let prev = prev.filter(|p| p.format == f.format && p.width == w && p.height == h && p.planes[0].stride == stride);
    let band = common::band_rows(h);
    let count_band = |(bi, rows): (usize, &[u8])| {
        let mut t = ColorTable::new(1 << 12);
        let (mut last, mut run) = (u32::MAX, 0u64);
        for (ry, row) in rows.chunks(stride).enumerate() {
            if row.len() < w * 4 {
                break;
            }
            let prow = prev.and_then(|p| {
                let o = (bi * band + ry) * stride;
                p.planes[0].data.get(o..o + w * 4)
            });
            for (x, px) in row[..w * 4].chunks_exact(4).enumerate() {
                if skip_transparent && px[ao] < ALPHA_OPAQUE {
                    continue;
                }
                if let Some(pr) = prow {
                    if pr[x * 4..x * 4 + 4] == *px {
                        continue;
                    }
                }
                let rgb = (px[ro] as u32) << 16 | (px[go] as u32) << 8 | px[bo] as u32;
                if rgb == last {
                    run += 1;
                } else {
                    if run > 0 {
                        t.add(last, run);
                    }
                    last = rgb;
                    run = 1;
                }
            }
        }
        if run > 0 {
            t.add(last, run);
        }
        t
    };
    let end = (stride * h).min(data.len());
    let tables: Vec<ColorTable> = if w * h >= common::PAR_THRESHOLD {
        data[..end].par_chunks(stride * band).enumerate().map(count_band).collect()
    } else {
        data[..end].chunks(stride * band).enumerate().map(count_band).collect()
    };
    for t in &tables {
        into.merge(t);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Entry {
    lab: [f32; 3],
    w: f32,
    rgb: u32,
}

struct Cube {
    start: usize,
    end: usize,
    /// Weighted squared error of the box (sum over the three axes).
    sse: f64,
    axis: usize,
    mean: [f64; 3],
}

fn stats(e: &[Entry]) -> (f64, usize, [f64; 3]) {
    let fold = |mut acc: [f64; 7], x: &Entry| {
        let w = x.w as f64;
        acc[0] += w;
        for k in 0..3 {
            let v = x.lab[k] as f64;
            acc[1 + k] += w * v;
            acc[4 + k] += w * v * v;
        }
        acc
    };
    let acc = if e.len() >= 1 << 15 {
        e.par_chunks(1 << 13).map(|c| c.iter().fold([0f64; 7], fold)).reduce(
            || [0f64; 7],
            |mut a, b| {
                for k in 0..7 {
                    a[k] += b[k];
                }
                a
            },
        )
    } else {
        e.iter().fold([0f64; 7], fold)
    };
    let w = acc[0].max(1e-30);
    let mean = [acc[1] / w, acc[2] / w, acc[3] / w];
    let var = [
        (acc[4] - acc[1] * mean[0]).max(0.0),
        (acc[5] - acc[2] * mean[1]).max(0.0),
        (acc[6] - acc[3] * mean[2]).max(0.0),
    ];
    let axis = (0..3).max_by(|&a, &b| var[a].total_cmp(&var[b])).unwrap_or(0);
    (var[0] + var[1] + var[2], axis, mean)
}

fn cube(entries: &[Entry], start: usize, end: usize) -> Cube {
    let (sse, axis, mean) = stats(&entries[start..end]);
    Cube { start, end, sse, axis, mean }
}

/// Reduce a histogram to at most `n` colours (`0x00RRGGBB`, sorted). Lossless when the
/// histogram has no more than `n` distinct colours.
pub(crate) fn quantize(hist: &[(u32, u64)], n: usize) -> Vec<u32> {
    if hist.is_empty() || n == 0 {
        return Vec::new();
    }
    if hist.len() <= n {
        let mut v: Vec<u32> = hist.iter().map(|e| e.0).collect();
        v.sort_unstable();
        return v;
    }
    let lab = Lab::new();
    let conv = |&(rgb, c): &(u32, u64)| Entry { lab: lab.from_packed(rgb), w: c as f32, rgb };
    let mut entries: Vec<Entry> =
        if hist.len() >= 1 << 14 { hist.par_iter().map(conv).collect() } else { hist.iter().map(conv).collect() };
    let mut cubes = vec![cube(&entries, 0, entries.len())];
    while cubes.len() < n {
        // The splittable box with the largest error.
        let mut pick: Option<usize> = None;
        for (i, c) in cubes.iter().enumerate() {
            if c.end - c.start > 1 && pick.map_or(true, |p| c.sse > cubes[p].sse) {
                pick = Some(i);
            }
        }
        let Some(i) = pick else { break };
        let (start, end, axis) = (cubes[i].start, cubes[i].end, cubes[i].axis);
        let slice = &mut entries[start..end];
        if slice.len() >= 1 << 14 {
            slice.par_sort_unstable_by(|a, b| a.lab[axis].total_cmp(&b.lab[axis]).then(a.rgb.cmp(&b.rgb)));
        } else {
            slice.sort_unstable_by(|a, b| a.lab[axis].total_cmp(&b.lab[axis]).then(a.rgb.cmp(&b.rgb)));
        }
        // Cut where the two halves have the least squared error along the axis
        // (maximise S1²/W1 + S2²/W2).
        let (mut wt, mut st) = (0f64, 0f64);
        for e in slice.iter() {
            wt += e.w as f64;
            st += e.w as f64 * e.lab[axis] as f64;
        }
        let (mut w1, mut s1) = (0f64, 0f64);
        let (mut best, mut cut) = (f64::NEG_INFINITY, slice.len() / 2);
        for (k, e) in slice[..slice.len() - 1].iter().enumerate() {
            w1 += e.w as f64;
            s1 += e.w as f64 * e.lab[axis] as f64;
            let w2 = wt - w1;
            if w1 <= 0.0 || w2 <= 0.0 {
                continue;
            }
            let score = s1 * s1 / w1 + (st - s1) * (st - s1) / w2;
            if score > best {
                best = score;
                cut = k + 1;
            }
        }
        let cut = cut.clamp(1, slice.len() - 1);
        let a = cube(&entries, start, start + cut);
        let b = cube(&entries, start + cut, end);
        cubes[i] = a;
        cubes.push(b);
    }
    let mut out: Vec<u32> = cubes
        .iter()
        .map(|c| {
            if c.end - c.start == 1 {
                entries[c.start].rgb
            } else {
                let [r, g, b] = oklab::to_rgb(c.mean);
                (r as u32) << 16 | (g as u32) << 8 | b as u32
            }
        })
        .collect();
    out.sort_unstable();
    out
}

#[derive(Clone, Copy, PartialEq)]
enum StatsMode {
    Full,
    Diff,
    Single,
}

struct PaletteGen {
    max_colors: usize,
    reserve_transparent: bool,
    transparency: Rgba,
    mode: StatsMode,
    table: ColorTable,
    prev: Option<VideoFrame>,
    time_base: Rational,
    seen_frames: u64,
}

impl PaletteGen {
    fn palette_frame(&self) -> VideoFrame {
        let n = if self.reserve_transparent { self.max_colors - 1 } else { self.max_colors };
        let colors = quantize(&self.table.entries(), n);
        let mut f = VideoFrame::new(PixelFormat::Bgra, 16, 16);
        let fill = colors.last().copied().unwrap_or(0);
        for (i, px) in f.planes[0].data.chunks_exact_mut(4).enumerate() {
            let c = colors.get(i).copied().unwrap_or(fill);
            px.copy_from_slice(&[c as u8, (c >> 8) as u8, (c >> 16) as u8, 255]);
        }
        if self.reserve_transparent {
            let t = self.transparency;
            f.planes[0].data[255 * 4..].copy_from_slice(&[t.b, t.g, t.r, 0]);
        }
        f.color = ColorInfo::full_range();
        f.time_base = self.time_base;
        f.pts = Some(0);
        f.duration = 0;
        f.key = true;
        f
    }
}

impl VideoFilter for PaletteGen {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(RGBA_FMTS.to_vec())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.time_base = input.time_base;
        let mut out = input.clone();
        out.width = 16;
        out.height = 16;
        out.pix_fmt = PixelFormat::Bgra;
        out.sar = Rational::new(1, 1);
        out.color = ColorInfo::full_range();
        if self.mode != StatsMode::Single {
            out.frame_rate = Rational::ZERO;
        }
        Ok(out)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        check_rgba(&frame)?;
        self.seen_frames += 1;
        match self.mode {
            StatsMode::Full => count_frame(&frame, None, self.reserve_transparent, &mut self.table)?,
            StatsMode::Diff => {
                count_frame(&frame, self.prev.as_ref(), self.reserve_transparent, &mut self.table)?;
                self.prev = Some(frame);
            }
            StatsMode::Single => {
                self.table = ColorTable::new(1 << 12);
                count_frame(&frame, None, self.reserve_transparent, &mut self.table)?;
                let mut p = self.palette_frame();
                p.pts = frame.pts;
                p.duration = frame.duration;
                p.time_base = frame.time_base;
                out.push(p);
            }
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.mode != StatsMode::Single && self.seen_frames > 0 {
            out.push(self.palette_frame());
        }
        Ok(())
    }
}

pub fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("palettegen", o, &["max_colors", "reserve_transparent", "transparency_color", "stats_mode"])?;
    let max_colors = common::opt_i64_range(o, &["max_colors"], 256, 2, 256)? as usize;
    let reserve_transparent = common::opt_bool(o, &["reserve_transparent"], true)?;
    let transparency = Rgba::parse(common::opt_str(o, &["transparency_color"], "lime"))?;
    let mode = match common::opt_enum(o, &["stats_mode"], &[("full", 0), ("diff", 1), ("single", 2)], 0)? {
        0 => StatsMode::Full,
        1 => StatsMode::Diff,
        _ => StatsMode::Single,
    };
    Ok(common::wrap(PaletteGen {
        max_colors,
        reserve_transparent,
        transparency,
        mode,
        table: ColorTable::new(1 << 12),
        prev: None,
        time_base: Rational::new(1, 25),
        seen_frames: 0,
    }))
}
