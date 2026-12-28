//! `photosensitivity` (tone down flashes) and `random` (frames in random order).
use crate::common::*;
use fffmpeg_core::frame::meta_set;
use fffmpeg_core::{Filter, Options, PixelFormat, Rational, Registry, Result, VideoFrame};
use rayon::prelude::*;
use std::collections::VecDeque;

// ---------------------------------------------------------------------------------------
// photosensitivity
// ---------------------------------------------------------------------------------------

/// The picture is looked at in this many cells each way.
const CELLS: usize = 8;
type Grid = [u8; CELLS * CELLS * 3];

/// The mean colour of each cell, from every `skip`-th pixel of every `skip`-th row.
fn grid(f: &VideoFrame, skip: usize) -> Grid {
    let mut g = [0; CELLS * CELLS * 3];
    let p = &f.planes[0];
    let bounds = |i: usize, n: usize| (i * n / CELLS)..((i + 1) * n / CELLS);
    g.par_chunks_mut(CELLS * 3).enumerate().for_each(|(gy, line)| {
        for (gx, cell) in line.chunks_mut(3).enumerate() {
            let (mut sum, mut n) = ([0u64; 3], 0u64);
            for y in bounds(gy, f.height).step_by(skip) {
                for x in bounds(gx, f.width).step_by(skip) {
                    let px = &p.data[y * p.stride + 3 * x..][..3];
                    sum.iter_mut().zip(px).for_each(|(s, v)| *s += *v as u64);
                    n += 1;
                }
            }
            cell.iter_mut().zip(sum).for_each(|(c, s)| *c = s.checked_div(n).unwrap_or(0) as u8);
        }
    });
    g
}

fn change(a: &Grid, b: &Grid) -> i32 {
    a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as i32).sum()
}

struct Photosensitivity {
    frames: usize,
    limit: i32,
    skip: usize,
    bypass: bool,
    /// Changes between the frames put out, the newest first.
    history: VecDeque<i32>,
    last: Option<VideoFrame>,
    last_grid: Grid,
}

impl VideoFilter for Photosensitivity {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(vec![PixelFormat::Rgb24, PixelFormat::Bgr24])
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        // an older change counts less, down to nothing after `frames`
        let n = self.frames as f64;
        let before = self.history.iter().zip(1..).map(|(b, age)| *b as f64 * (n - age as f64) / n).sum::<f64>() as i32;
        let mut g = grid(&frame, self.skip);
        let mut new = change(&g, &self.last_grid);
        let share = |v: i32| v as f32 / self.limit as f32;
        let badness = share(before.saturating_add(new));
        let (mut fixed, mut kept, mut factor) = (badness, share(new), 1.0f32);
        if before.saturating_add(new) > self.limit && !self.bypass {
            if let Some(last) = &self.last {
                factor = (self.limit - before) as f32 / new as f32;
                if factor <= 0.0 {
                    frame.planes = last.planes.clone();
                    (g, new) = (self.last_grid, 0);
                } else {
                    let k = (factor * 256.0) as u32;
                    let row = 3 * frame.width;
                    let h = frame.height;
                    par_rows2(&last.planes[0], &mut frame.planes[0], h, |_, a, b| {
                        for (b, a) in b[..row].iter_mut().zip(a) {
                            *b = ((*a as u32 * (256 - k) + *b as u32 * k) >> 8) as u8;
                        }
                    });
                    g = grid(&frame, self.skip);
                    new = change(&g, &self.last_grid);
                    (fixed, kept) = (share(before.saturating_add(new)), share(new));
                }
            }
        }
        self.history.push_front(new);
        self.history.truncate(self.frames);
        self.last_grid = g;
        for (key, v) in [("badness", badness), ("fixed-badness", fixed), ("frame-badness", kept), ("factor", factor)] {
            meta_set(&mut frame.metadata, &format!("lavfi.photosensitivity.{key}"), format!("{v:.6}"));
        }
        self.last = Some(frame.clone());
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// random
// ---------------------------------------------------------------------------------------

/// Keeps a stock of frames; each new one takes the place of a random one, which goes out
/// with the time of the new one's turn.
struct Shuffle {
    size: usize,
    state: u64,
    stock: Vec<VideoFrame>,
    /// Times of the frames in the stock, in order: they stay where they are.
    times: VecDeque<(Option<i64>, i64, Rational)>,
}

impl Shuffle {
    /// SplitMix64: any generator does, the reference's order for a seed is its own.
    fn next(&mut self) -> usize {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as usize
    }
    fn emit(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) {
        if let Some((pts, duration, tb)) = self.times.pop_front() {
            (f.pts, f.duration, f.time_base) = (pts, duration, tb);
        }
        out.push(f);
    }
}

impl VideoFilter for Shuffle {
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        self.times.push_back((frame.pts, frame.duration, frame.time_base));
        if self.stock.len() < self.size {
            self.stock.push(frame);
            return Ok(());
        }
        let i = self.next() % self.size;
        let f = std::mem::replace(&mut self.stock[i], frame);
        self.emit(f, out);
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        // the rest comes from the end of the stock
        while let Some(f) = self.stock.pop() {
            self.emit(f, out);
        }
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    let names = &["frames", "threshold", "skip", "bypass"];
    let what = "Filter out photosensitive epilepsy seizure-inducing flashes.";
    add(reg, "photosensitivity", what, names, |o: &Options| -> Result<Box<dyn Filter>> {
        check_known("photosensitivity", o, &["frames", "f", "threshold", "t", "skip", "bypass"])?;
        let frames = opt_i64_range(o, &["frames", "f"], 30, 2, 240)? as usize;
        let threshold = opt_f64_range(o, &["threshold", "t"], 1.0, 0.1, f32::MAX as f64)?;
        Ok(wrap(Photosensitivity {
            frames,
            limit: ((8 * CELLS * CELLS * frames) as f64 * threshold) as i32,
            skip: opt_i64_range(o, &["skip"], 1, 1, 1024)? as usize,
            bypass: opt_bool(o, &["bypass"], false)?,
            history: VecDeque::new(),
            last: None,
            last_grid: [0; CELLS * CELLS * 3],
        }))
    });
    add(reg, "random", "Return random frames.", &["frames", "seed"], |o| {
        check_known("random", o, &["frames", "seed"])?;
        let seed = opt_i64_range(o, &["seed"], -1, -1, u32::MAX as i64)?;
        let clock = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        Ok(wrap(Shuffle {
            size: opt_i64_range(o, &["frames"], 30, 2, 512)? as usize,
            state: if seed < 0 { clock() as u64 } else { seed as u64 },
            stock: Vec::new(),
            times: VecDeque::new(),
        }))
    });
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn flashes_are_toned_down() {
        // grey levels and what ffmpeg 8.1 makes of them
        let level = [100u8, 130, 131, 180, 180, 185, 90, 90, 100, 101];
        let want = [100u8, 100, 100, 100, 100, 113, 110, 106, 102, 101];
        let src: Vec<_> = level.iter().map(|v| solid(PixelFormat::Rgb24, 16, 16, &[*v; 3])).collect();
        let got = run_ok("photosensitivity", "frames=5", src.clone());
        assert_eq!(got.iter().map(|f| f.planes[0].data[0]).collect::<Vec<_>>(), want);
        let meta = got[6].metadata.as_ref().unwrap();
        let text = meta.iter().map(|(_, v)| v.to_string()).collect::<Vec<_>>().join(" ");
        assert_eq!(text, "2.504688 1.004688 0.225000 0.127717");
        let same = run_ok("photosensitivity", "f=5:bypass=1", src.clone());
        assert!(same.iter().zip(&src).all(|(a, b)| same_pixels(a, b)));
        assert_eq!(run_ok("photosensitivity", "", clip(PixelFormat::Rgb24, 3, 2, 4)).len(), 4);
    }

    #[test]
    fn every_frame_comes_once() {
        let src = || {
            (0..40).map(|i| {
                let mut f = solid(PixelFormat::Gray8, 2, 2, &[i as u8]);
                f.pts = Some(i);
                f
            })
        };
        let got = run_ok("random", "frames=6:seed=3", src().collect());
        let mut seen: Vec<u8> = got.iter().map(|f| f.planes[0].data[0]).collect();
        assert!(got.iter().enumerate().all(|(i, f)| f.pts == Some(i as i64)));
        assert!(seen.iter().enumerate().any(|(i, v)| *v as usize != i));
        // nothing comes before it was there
        assert!(seen.iter().enumerate().all(|(i, v)| *v as usize <= i + 6));
        seen.sort_unstable();
        assert_eq!(seen, (0..40).collect::<Vec<u8>>());
        // a stock that never fills goes out backwards
        let got = run_ok("random", "frames=64", src().collect());
        assert_eq!(got[0].planes[0].data[0], 39);
    }
}
