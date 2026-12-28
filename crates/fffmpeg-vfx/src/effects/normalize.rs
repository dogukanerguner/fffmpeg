//! `normalize`: per-channel contrast stretching of RGB video with temporal smoothing.
use crate::color::Rgba;
use crate::common::{self, Sample, VideoFilter};
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{Filter, LinkInfo, Options, PixelFormat, PixelKind, Registry, Result, VideoFrame};
use rayon::prelude::*;

struct Normalize {
    /// Eight bits per component.
    blackpt: [u8; 3],
    whitept: [u8; 3],
    smoothing: usize,
    independence: f32,
    strength: f32,
    // runtime: ring buffers of the per-channel input minima / maxima
    frame_num: u64,
    hist_min: [Vec<u16>; 3],
    hist_max: [Vec<u16>; 3],
    sum_min: [u64; 3],
    sum_max: [u64; 3],
}

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "normalize",
        "Normalize RGB video.",
        &["blackpt", "whitept", "smoothing", "independence", "strength"],
        make,
    );
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("normalize", o, &["blackpt", "whitept", "smoothing", "independence", "strength"])?;
    let b = Rgba::parse(common::opt_str(o, &["blackpt"], "black"))?;
    let w = Rgba::parse(common::opt_str(o, &["whitept"], "white"))?;
    let smoothing = common::opt_i64_range(o, &["smoothing"], 0, 0, i32::MAX as i64 / 8)? as usize;
    Ok(common::wrap(Normalize {
        blackpt: [b.r, b.g, b.b],
        whitept: [w.r, w.g, w.b],
        smoothing,
        independence: common::opt_f64_range(o, &["independence"], 1.0, 0.0, 1.0)? as f32,
        strength: common::opt_f64_range(o, &["strength"], 1.0, 0.0, 1.0)? as f32,
        frame_num: 0,
        hist_min: Default::default(),
        hist_max: Default::default(),
        sum_min: [0; 3],
        sum_max: [0; 3],
    }))
}

/// Scale a colour component to the working depth the way ffmpeg does:
/// odd values are bumped by one (so `white` targets 256 and the top value clips to 255).
fn pt(v: u8, depth: u32) -> f32 {
    (((v as u32) << (depth - 8)) + (v as u32 & 1) * (1 << (depth - 8))) as f32
}

type MinMax = ([u16; 3], [u16; 3]);

fn merge(a: MinMax, b: MinMax) -> MinMax {
    let mut r = a;
    for c in 0..3 {
        r.0[c] = a.0[c].min(b.0[c]);
        r.1[c] = a.1[c].max(b.1[c]);
    }
    r
}

const EMPTY: MinMax = ([u16::MAX; 3], [0; 3]);

/// Per-channel (R, G, B) minimum and maximum of a frame.
fn min_max(f: &VideoFrame) -> MinMax {
    let (w, h) = (f.width, f.height);
    if f.format.desc().kind == PixelKind::PlanarRgb {
        // planes are G, B, R
        let mut mm = EMPTY;
        for (p, c) in [(0usize, 1usize), (1, 2), (2, 0)] {
            let pl = &f.planes[p];
            let (lo, hi) = common::by_depth!(f.format, T => (0..h)
                .into_par_iter()
                .map(|y| {
                    let row = T::line(pl, y, w).iter().map(|v| v.get() as u16);
                    row.fold((u16::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)))
                })
                .reduce(|| (u16::MAX, 0), |a, b| (a.0.min(b.0), a.1.max(b.1))));
            mm.0[c] = lo;
            mm.1[c] = hi;
        }
        mm
    } else {
        let (ro, go, bo, _, step) = rgb8_layout(f.format).unwrap_or((0, 1, 2, None, 3));
        let pl = &f.planes[0];
        pl.data
            .par_chunks(pl.stride.max(1))
            .take(h)
            .map(|row| {
                let mut mm = EMPTY;
                for px in row[..w * step].chunks_exact(step) {
                    for (c, o) in [ro, go, bo].into_iter().enumerate() {
                        mm.0[c] = mm.0[c].min(px[o] as u16);
                        mm.1[c] = mm.1[c].max(px[o] as u16);
                    }
                }
                mm
            })
            .reduce(|| EMPTY, merge)
    }
}

impl Normalize {
    fn luts(&mut self, (min_in, max_in): MinMax, depth: u32) -> [Vec<u16>; 3] {
        let top = (1usize << depth) - 1;
        let len = self.smoothing + 1;
        let idx = (self.frame_num % len as u64) as usize;
        let nvals = (self.frame_num + 1).min(len as u64) as f32;
        let (mut min_s, mut max_s) = ([0f32; 3], [0f32; 3]);
        for c in 0..3 {
            if self.hist_min[c].len() < len {
                // The ring grows with the stream instead of being allocated up front.
                self.hist_min[c].push(0);
                self.hist_max[c].push(0);
            } else {
                self.sum_min[c] -= self.hist_min[c][idx] as u64;
                self.sum_max[c] -= self.hist_max[c][idx] as u64;
            }
            self.hist_min[c][idx] = min_in[c];
            self.hist_max[c][idx] = max_in[c];
            self.sum_min[c] += min_in[c] as u64;
            self.sum_max[c] += max_in[c] as u64;
            min_s[c] = self.sum_min[c] as f32 / nvals;
            max_s[c] = self.sum_max[c] as f32 / nvals;
        }
        self.frame_num += 1;
        let rgb_min = min_s[0].min(min_s[1]).min(min_s[2]);
        let rgb_max = max_s[0].max(max_s[1]).max(max_s[2]);
        let (ind, st) = (self.independence, self.strength);
        // (identity outside the input range: those values do not occur in this frame)
        let mut luts: [Vec<u16>; 3] = std::array::from_fn(|_| (0..=top as u16).collect());
        for c in 0..3 {
            let smin = min_s[c] * ind + rgb_min * (1.0 - ind);
            let smax = max_s[c] * ind + rgb_max * (1.0 - ind);
            let omin = pt(self.blackpt[c], depth) * st + min_in[c] as f32 * (1.0 - st);
            let omax = pt(self.whitept[c], depth) * st + max_in[c] as f32 * (1.0 - st);
            if min_in[c] > max_in[c] {
                continue;
            }
            if smin == smax {
                for v in min_in[c]..=max_in[c] {
                    luts[c][v as usize] = omin as i32 as u16;
                }
            } else {
                let scale = (omax - omin) / (smax - smin);
                for v in min_in[c]..=max_in[c] {
                    let o = ((v as f32 - smin) * scale + omin + 0.5) as i32;
                    luts[c][v as usize] = o.clamp(0, top as i32) as u16;
                }
            }
        }
        luts
    }
}

impl VideoFilter for Normalize {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[common::RGB8, common::GBR8, common::GBR_DEEP]))
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.frame_num = 0;
        self.sum_min = [0; 3];
        self.sum_max = [0; 3];
        for c in 0..3 {
            self.hist_min[c].clear();
            self.hist_max[c].clear();
        }
        Ok(input.clone())
    }

    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let depth = f.format.desc().depth as u32;
        let luts = self.luts(min_max(&f), depth);
        let (w, h) = (f.width, f.height);
        if luts.iter().all(|l| l.iter().enumerate().all(|(i, v)| *v as usize == i)) {
            out.push(f);
            return Ok(());
        }
        if f.format.desc().kind == PixelKind::PlanarRgb {
            for (p, c) in [(0usize, 1usize), (1, 2), (2, 0)] {
                common::apply_table(&mut f.planes[p], w, h, depth > 8, &luts[c]);
            }
        } else {
            let (ro, go, bo, _, step) = rgb8_layout(f.format).unwrap_or((0, 1, 2, None, 3));
            let luts = &luts;
            common::par_rows(&mut f.planes[0], h, |_, row| {
                for px in row[..w * step].chunks_exact_mut(step) {
                    px[ro] = luts[0][px[ro] as usize] as u8;
                    px[go] = luts[1][px[go] as usize] as u8;
                    px[bo] = luts[2][px[bo] as usize] as u8;
                }
            });
        }
        out.push(f);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::{PixelFormat, VideoFrame};

    fn dull(fmt: PixelFormat, n: usize) -> Vec<VideoFrame> {
        clip(fmt, 96, 64, n)
            .into_iter()
            .enumerate()
            .map(|(i, mut f)| {
                // squeeze the range and move it around over time
                let (lo, span) = (40 + 10 * i as u32, 120 - 8 * i as u32);
                for pl in f.planes.iter_mut().take(3) {
                    for v in pl.data.iter_mut() {
                        *v = (lo + *v as u32 * span / 255) as u8;
                    }
                }
                f
            })
            .collect()
    }

    #[test]
    fn identity_at_zero_strength_and_full_range() {
        assert_identity("normalize", "strength=0", PixelFormat::Rgb24);
        assert_identity("normalize", "strength=0:smoothing=0", PixelFormat::Gbrp);
        // already spanning black point..white point in every channel → nothing to do
        let mut f = pattern(PixelFormat::Rgb24, 64, 48, 0);
        for v in f.planes[0].data.iter_mut() {
            *v = (*v).min(254);
        }
        f.planes[0].data[..6].copy_from_slice(&[0, 0, 0, 254, 254, 254]);
        let out = run_ok("normalize", "whitept=0xFEFEFE", vec![f.clone()]);
        assert!(same_pixels(&out[0], &f));
        assert_timestamps("normalize", "smoothing=5", PixelFormat::Rgba);
    }

    #[test]
    fn stretches_to_the_points() {
        let frames = dull(PixelFormat::Rgb24, 1);
        let out = run_ok("normalize", "", frames.clone());
        for c in 0..3 {
            let vals: Vec<u8> = out[0].planes[0].data.chunks(3).map(|p| p[c]).collect();
            assert_eq!((*vals.iter().min().unwrap(), *vals.iter().max().unwrap()), (0, 255));
        }
        let out = run_ok("normalize", "blackpt=0x102030:whitept=0xC0D0E0", frames);
        let r: Vec<u8> = out[0].planes[0].data.chunks(3).map(|p| p[0]).collect();
        let b: Vec<u8> = out[0].planes[0].data.chunks(3).map(|p| p[2]).collect();
        assert_eq!((*r.iter().min().unwrap(), *r.iter().max().unwrap()), (0x10, 0xC0));
        assert_eq!((*b.iter().min().unwrap(), *b.iter().max().unwrap()), (0x30, 0xE0));
        // alpha is untouched
        let rgba = dull(PixelFormat::Rgba, 1);
        let out = run_ok("normalize", "", rgba.clone());
        assert!(out[0].planes[0].data.chunks(4).zip(rgba[0].planes[0].data.chunks(4)).all(|(a, b)| a[3] == b[3]));
    }

    #[test]
    fn matches_ffmpeg() {
        for fmt in [PixelFormat::Rgb24, PixelFormat::Bgra, PixelFormat::Gbrp] {
            let frames = dull(fmt, 6);
            for args in [
                "",
                "smoothing=3",
                "blackpt=red:whitept=cyan:smoothing=2:independence=0.4:strength=0.7",
                "independence=0",
                "strength=0.5",
            ] {
                let vf = if args.is_empty() { "normalize".to_string() } else { format!("normalize={args}") };
                assert_matches_ffmpeg("normalize", args, &vf, &frames, 100.0);
            }
        }
    }
}
