//! Frame rate conversion by interpolation: `framerate` and `minterpolate`.
//!
//! `framerate` blends the two neighbouring input frames linearly for every output
//! timestamp (and repeats the nearer one across a scene change). `minterpolate` does the
//! same in its `blend` mode, repeats frames in `dup` mode and estimates block motion in
//! `mci` mode (see [`mci`]). Timestamps, output time bases, weights and rounding follow
//! the reference; `dup` and `blend` are identical to it.
use crate::common::{check_frame, check_known, normalize_planes, opt, opt_enum, opt_f64_range, opt_i64_range, YUV8};
use fffmpeg_core::rational::gcd;
use fffmpeg_core::{
    flog, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, Plane, Rational, Result,
    VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;

/// `a * b / c` rounded to nearest, half away from zero (the reference's rescale).
fn rescale_rnd(a: i64, b: i64, c: i64) -> i64 {
    if c == 0 {
        return 0;
    }
    let (a, b, c) = (a as i128, b as i128, c as i128);
    let (n, c) = if c < 0 { (-(a * b), -c) } else { (a * b, c) };
    let r = if n >= 0 { (n + c / 2) / c } else { -((-n + c / 2) / c) };
    r.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

fn ts(pts: i64, from: Rational, to: Rational) -> i64 {
    rescale_rnd(pts, from.num * to.den, from.den * to.num)
}

/// Greatest common divisor of two positive rationals (the coarsest time base in which
/// both are whole numbers).
fn gcd_q(a: Rational, b: Rational) -> Option<Rational> {
    let (a, b) = (a.reduced(), b.reduced());
    if a.num <= 0 || a.den <= 0 || b.num <= 0 || b.den <= 0 {
        return None;
    }
    let l = (a.den as i128 / gcd(a.den, b.den) as i128) * b.den as i128;
    if l > i32::MAX as i128 {
        return None;
    }
    let l = l as i64;
    let g = gcd(a.num * (l / a.den), b.num * (l / b.den));
    Some(Rational::new(g, l).reduced())
}

fn parse_rate(name: &str, o: &Options, default: &str) -> Result<Rational> {
    let s = opt(o, &["fps"]).unwrap_or(default);
    Rational::parse(s)
        .filter(|r| r.num > 0 && r.den > 0)
        .ok_or_else(|| Error::arg(format!("{name}: invalid frame rate '{s}'")))
}

fn sample_at(p: &Plane, wide: bool, i: usize) -> u32 {
    if wide {
        u16::from_le_bytes([p.data[2 * i], p.data[2 * i + 1]]) as u32
    } else {
        p.data[i] as u32
    }
}

/// Mean absolute luma difference of two frames in 8-bit units.
fn mafd(a: &VideoFrame, b: &VideoFrame) -> f64 {
    let (w, h) = (a.width, a.height);
    let wide = a.format.bytes_per_sample() == 2;
    let (pa, pb) = (&a.planes[0], &b.planes[0]);
    let sad: u64 = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut s = 0u64;
            if wide {
                for x in 0..w {
                    let (u, v) =
                        (sample_at(pa, true, y * pa.stride / 2 + x), sample_at(pb, true, y * pb.stride / 2 + x));
                    s += u.abs_diff(v) as u64;
                }
            } else {
                let (ra, rb) = (&pa.data[y * pa.stride..y * pa.stride + w], &pb.data[y * pb.stride..y * pb.stride + w]);
                for (u, v) in ra.iter().zip(rb.iter()) {
                    s += u.abs_diff(*v) as u64;
                }
            }
            s
        })
        .sum();
    let scale = (1u64 << (a.format.desc().depth as u32 - 8)) as f64;
    sad as f64 / (w * h).max(1) as f64 / scale
}

/// `(a * (one - w) + b * w + one / 2) >> shift` on every plane (`one == 1 << shift`).
fn blend_frames(a: &VideoFrame, b: &VideoFrame, w: u32, shift: u32) -> VideoFrame {
    let one = 1u32 << shift;
    let half = one >> 1;
    let mut out = a.clone();
    let wide = a.format.bytes_per_sample() == 2;
    for (p, op) in out.planes.iter_mut().enumerate() {
        let bp = &b.planes[p];
        let n = op.data.len().min(bp.data.len());
        let (od, bd) = (&mut op.data[..n], &bp.data[..n]);
        if wide {
            od.par_chunks_mut(4096).zip(bd.par_chunks(4096)).for_each(|(o, s)| {
                for (o2, s2) in o.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                    let x = u16::from_le_bytes([o2[0], o2[1]]) as u32;
                    let y = u16::from_le_bytes([s2[0], s2[1]]) as u32;
                    let v = ((x * (one - w) + y * w + half) >> shift) as u16;
                    o2.copy_from_slice(&v.to_le_bytes());
                }
            });
        } else {
            od.par_chunks_mut(4096).zip(bd.par_chunks(4096)).for_each(|(o, s)| {
                for (x, y) in o.iter_mut().zip(s.iter()) {
                    *x = ((*x as u32 * (one - w) + *y as u32 * w + half) >> shift) as u8;
                }
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// framerate
// ---------------------------------------------------------------------------------------

fn framerate_formats() -> Vec<PixelFormat> {
    let mut v = YUV8.to_vec();
    v.extend([
        PixelFormat::Yuv420p10le,
        PixelFormat::Yuv422p10le,
        PixelFormat::Yuv444p10le,
        PixelFormat::Yuv420p12le,
        PixelFormat::Yuv422p12le,
        PixelFormat::Yuv444p12le,
    ]);
    v
}

pub struct Framerate {
    fps: Rational,
    interp_start: i64,
    interp_end: i64,
    scene: f64,
    scd: bool,
    out_tb: Rational,
    /// Output frame duration in `out_tb`.
    step: i64,
    in_frame_dur: i64,
    in_tb: Rational,
    /// The two frames around the next output time (timestamps already in `out_tb`).
    prev: Option<VideoFrame>,
    queue: VecDeque<VideoFrame>,
    next_pts: Option<i64>,
    prev_mafd: f64,
    /// Scene score of the pair (`prev`, front of `queue`), once computed.
    pair_score: Option<f64>,
    eof: bool,
}

pub fn make_framerate(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("framerate", o, &["fps", "interp_start", "interp_end", "scene", "flags"])?;
    let flags = crate::common::opt_flags(o, &["flags"], &[("scene_change_detect", 1), ("scd", 1)], 1)?;
    Ok(Box::new(Framerate {
        fps: parse_rate("framerate", o, "50")?,
        interp_start: opt_i64_range(o, &["interp_start"], 15, 0, 255)?,
        interp_end: opt_i64_range(o, &["interp_end"], 240, 0, 255)?,
        scene: opt_f64_range(o, &["scene"], 8.2, 0.0, 100.0)?,
        scd: flags & 1 != 0,
        out_tb: Rational::new(1, 50),
        step: 1,
        in_frame_dur: 1,
        in_tb: Rational::MICROS,
        prev: None,
        queue: VecDeque::new(),
        next_pts: None,
        prev_mafd: 0.0,
        pair_score: None,
        eof: false,
    }))
}

impl Framerate {
    fn emit(&self, mut f: VideoFrame, pts: i64, out: &mut FilterOutput) {
        f.pts = Some(pts);
        // (the duration keeps the number it had in the time base of the input, whatever the new one
        // makes of it: with a constant rate at the output ffmpeg repeats pictures by it)
        f.duration = ts(f.duration, self.out_tb, self.in_tb);
        f.time_base = self.out_tb;
        out.push((0, Frame::Video(f)));
    }

    fn scene_score(&mut self) -> f64 {
        if let Some(s) = self.pair_score {
            return s;
        }
        let (Some(a), Some(b)) = (self.prev.as_ref(), self.queue.front()) else { return 0.0 };
        let m = mafd(a, b);
        let diff = (m - self.prev_mafd).abs();
        self.prev_mafd = m;
        let s = (m.min(diff) * 100.0 / 255.0).clamp(0.0, 100.0);
        self.pair_score = Some(s);
        s
    }

    fn run(&mut self, out: &mut FilterOutput) -> Result<()> {
        loop {
            let Some(p0) = self.prev.as_ref().and_then(|f| f.pts) else {
                // Start: the first frame opens the timeline.
                match self.queue.pop_front() {
                    Some(f) => {
                        self.next_pts.get_or_insert(f.pts.unwrap_or(0));
                        self.prev = Some(f);
                        self.pair_score = None;
                        continue;
                    }
                    None => return Ok(()),
                }
            };
            let t = self.next_pts.unwrap_or(p0);
            let Some(p1) = self.queue.front().and_then(|f| f.pts) else {
                if !self.eof {
                    return Ok(());
                }
                // The last frame is repeated until its own end.
                let Some(last) = self.prev.as_ref() else { return Ok(()) };
                let end = p0 + if last.duration > 0 { last.duration } else { self.in_frame_dur };
                if t < end {
                    self.emit(last.clone(), t, out);
                    self.next_pts = Some(t + self.step);
                    continue;
                }
                self.prev = None;
                return Ok(());
            };
            if p1 <= p0 || t >= p1 {
                // Move on to the next pair.
                self.prev = self.queue.pop_front();
                self.pair_score = None;
                continue;
            }
            if t < p0 {
                self.next_pts = Some(t + self.step * ((p0 - t + self.step - 1) / self.step).max(1));
                continue;
            }
            let (delta, interval) = (t - p0, p1 - p0);
            let i8v = rescale_rnd(delta, 256, interval);
            let frame = if i8v < self.interp_start {
                self.prev.clone()
            } else if i8v > self.interp_end {
                self.queue.front().cloned()
            } else if self.scd && self.scene_score() >= self.scene {
                if 2 * delta > interval {
                    self.queue.front().cloned()
                } else {
                    self.prev.clone()
                }
            } else {
                match (self.prev.as_ref(), self.queue.front()) {
                    (Some(a), Some(b)) => {
                        // the weights have 7 bits with 8-bit samples and 15 with deeper ones
                        let shift = if a.format.desc().depth > 8 { 15 } else { 7 };
                        let (delta, interval) = (delta as i128, interval as i128);
                        let w = ((delta << (shift + 1)) + interval) / (2 * interval);
                        Some(blend_frames(a, b, (w as u32).min(1 << shift), shift))
                    }
                    _ => None,
                }
            };
            if let Some(f) = frame {
                self.emit(f, t, out);
            }
            self.next_pts = Some(t + self.step);
        }
    }
}

impl Filter for Framerate {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(framerate_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = inputs.first().ok_or_else(|| Error::arg("framerate: missing input"))?;
        self.out_tb = gcd_q(inp.time_base, self.fps.inv()).unwrap_or(Rational::MICROS);
        self.step = ts(1, self.fps.inv(), self.out_tb).max(1);
        let rate = if inp.frame_rate.num > 0 && inp.frame_rate.den > 0 { inp.frame_rate } else { Rational::new(25, 1) };
        self.in_frame_dur = ts(1, rate.inv(), self.out_tb).max(1);
        self.prev = None;
        self.queue.clear();
        self.next_pts = None;
        self.prev_mafd = 0.0;
        self.pair_score = None;
        self.eof = false;
        let mut out = inp.clone();
        out.time_base = self.out_tb;
        out.frame_rate = self.fps;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        check_frame(&f, Some(&framerate_formats()))?;
        normalize_planes(&mut f);
        if let (Some(a), true) = (self.prev.as_ref().or(self.queue.back()), true) {
            if a.format != f.format || a.width != f.width || a.height != f.height {
                return Err(Error::invalid("framerate: the input changed its format or size"));
            }
        }
        let tb = f.time_base;
        f.pts = Some(ts(f.pts.unwrap_or(0), tb, self.out_tb));
        f.duration = ts(f.duration, tb, self.out_tb);
        self.in_tb = tb;
        self.queue.push_back(f);
        self.run(out)
    }
    fn input_eof(&mut self, _pad: usize, out: &mut FilterOutput) -> Result<()> {
        self.eof = true;
        self.run(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.eof = true;
        self.run(out)
    }
}

// ---------------------------------------------------------------------------------------
// minterpolate
// ---------------------------------------------------------------------------------------

const ALPHA_MAX: i64 = 1024;

#[derive(Clone, Copy, PartialEq)]
enum MiMode {
    Dup,
    Blend,
    Mci,
}

pub struct Minterpolate {
    fps: Rational,
    mode: MiMode,
    scd: bool,
    scd_threshold: f64,
    mb_size: usize,
    search: i32,
    /// `[before, first, second, after]` around the interval being interpolated; the
    /// front may be missing at the very start.
    window: VecDeque<VideoFrame>,
    /// Frame before the current interval (for motion estimation only).
    before: Option<VideoFrame>,
    out_n: Option<i64>,
    prev_mafd: f64,
    in_tb: Rational,
}

pub fn make_minterpolate(o: &Options) -> Result<Box<dyn Filter>> {
    check_known(
        "minterpolate",
        o,
        &["fps", "mi_mode", "mc_mode", "me_mode", "me", "mb_size", "search_param", "vsbmc", "scd", "scd_threshold"],
    )?;
    let mode = match opt_enum(o, &["mi_mode"], &[("dup", 0), ("blend", 1), ("mci", 2)], 2)? {
        0 => MiMode::Dup,
        1 => MiMode::Blend,
        _ => MiMode::Mci,
    };
    // Accepted for compatibility; the motion search has a single implementation.
    opt_enum(o, &["mc_mode"], &[("obmc", 0), ("aobmc", 1)], 0)?;
    opt_enum(o, &["me_mode"], &[("bidir", 0), ("bilat", 1)], 1)?;
    opt_enum(
        o,
        &["me"],
        &[
            ("esa", 1),
            ("tss", 2),
            ("tdls", 3),
            ("ntss", 4),
            ("fss", 5),
            ("ds", 6),
            ("hexbs", 7),
            ("epzs", 8),
            ("umh", 9),
        ],
        8,
    )?;
    opt_i64_range(o, &["vsbmc"], 0, 0, 1)?;
    Ok(Box::new(Minterpolate {
        fps: parse_rate("minterpolate", o, "60")?,
        mode,
        scd: opt_enum(o, &["scd"], &[("none", 0), ("fdiff", 1)], 1)? != 0,
        scd_threshold: opt_f64_range(o, &["scd_threshold"], 10.0, 0.0, 100.0)?,
        mb_size: opt_i64_range(o, &["mb_size"], 16, 4, 16)? as usize,
        search: opt_i64_range(o, &["search_param"], 32, 4, 1 << 20)?.min(256) as i32,
        window: VecDeque::new(),
        before: None,
        out_n: None,
        prev_mafd: 0.0,
        in_tb: Rational::new(1, 25),
    }))
}

impl Minterpolate {
    /// Interpolate the interval between the two oldest frames of the window; a newer
    /// frame is already queued behind them.
    fn interval(&mut self, out: &mut FilterOutput) -> Result<()> {
        let out_tb = self.fps.inv();
        let (a, b) = (&self.window[0], &self.window[1]);
        let after = self.window.get(2);
        let (p1, p2) = (a.pts.unwrap_or(0), b.pts.unwrap_or(0));
        let scene = if self.scd {
            let m = mafd(a, b);
            let diff = (m - self.prev_mafd).abs();
            self.prev_mafd = m;
            (m.min(diff) * 100.0 / 255.0).clamp(0.0, 100.0) >= self.scd_threshold
        } else {
            false
        };
        let tb = self.in_tb;
        // First output frame: the first one not before the first input frame.
        let mut n = match self.out_n {
            Some(n) => n,
            None => {
                let num = p1 as i128 * tb.num as i128 * out_tb.den as i128;
                let den = tb.den as i128 * out_tb.num as i128;
                (num.div_euclid(den) + i128::from(num.rem_euclid(den) != 0)) as i64
            }
        };
        loop {
            // n * out_tb > p2 * in_tb ?
            let lhs = n as i128 * out_tb.num as i128 * tb.den as i128;
            let rhs = p2 as i128 * tb.num as i128 * out_tb.den as i128;
            if lhs > rhs {
                break;
            }
            let alpha = if p2 > p1 {
                let pts = rescale_rnd(n, ALPHA_MAX * out_tb.num * tb.den, out_tb.den * tb.num);
                ((pts - p1 * ALPHA_MAX) / (p2 - p1)).clamp(0, ALPHA_MAX)
            } else {
                0
            };
            let nearest = || if alpha > ALPHA_MAX / 2 { b.clone() } else { a.clone() };
            let mut f = match self.mode {
                MiMode::Dup => nearest(),
                _ if scene => nearest(),
                _ if alpha == 0 => a.clone(),
                _ if alpha == ALPHA_MAX => b.clone(),
                MiMode::Blend => blend_frames(a, b, alpha as u32, 10),
                MiMode::Mci => {
                    mci::interpolate(self.before.as_ref(), a, b, after, alpha as u32, self.mb_size, self.search)
                }
            };
            f.pts = Some(n);
            f.time_base = out_tb;
            f.duration = 1;
            out.push((0, Frame::Video(f)));
            n += 1;
        }
        self.out_n = Some(n);
        self.before = self.window.pop_front();
        Ok(())
    }
}

impl Filter for Minterpolate {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(crate::common::fmts(&[YUV8, &[PixelFormat::Gray8]]))
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = inputs.first().ok_or_else(|| Error::arg("minterpolate: missing input"))?;
        if inp.time_base.num <= 0 || inp.time_base.den <= 0 {
            return Err(Error::arg("minterpolate: the input has no time base"));
        }
        self.in_tb = inp.time_base;
        self.window.clear();
        self.before = None;
        self.out_n = None;
        self.prev_mafd = 0.0;
        if self.mode == MiMode::Mci {
            flog::verbose(
                "minterpolate",
                "mi_mode=mci uses FFFmpeg's own bilateral block motion search (the me, me_mode, mc_mode and vsbmc choices do not select other algorithms)",
            );
        }
        let mut out = inp.clone();
        out.time_base = self.fps.inv();
        out.frame_rate = self.fps;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        check_frame(&f, None)?;
        normalize_planes(&mut f);
        if let Some(a) = self.window.back() {
            if a.format != f.format || a.width != f.width || a.height != f.height {
                return Err(Error::invalid("minterpolate: the input changed its format or size"));
            }
        }
        if f.time_base != self.in_tb {
            f.pts = f.pts.map(|p| ts(p, f.time_base, self.in_tb));
            f.time_base = self.in_tb;
        }
        self.window.push_back(f);
        // An interval is interpolated once the frame after it has arrived; like the
        // reference, the interval that ends with the last frame is never output.
        while self.window.len() >= 3 {
            self.interval(out)?;
        }
        Ok(())
    }
}

/// Motion compensated interpolation for `mi_mode=mci`.
///
/// For every block of the frame to create, a bilateral search finds the displacement
/// `v` for which the first frame at `p - v` and the second at `p + v` agree best
/// (a diamond search seeded by the neighbours' vectors, with a small penalty that keeps
/// the vector field smooth). The two frames are then fetched along the vector, scaled to
/// the position in time, and mixed with overlapped blocks (a raised cosine window), so
/// block edges do not show. Blocks whose best match is still poor fall back to the plain
/// temporal blend. This is FFFmpeg's own algorithm: the result differs from the
/// reference's estimator pixel by pixel while serving the same purpose.
pub mod mci {
    use super::*;

    struct Luma<'a> {
        d: &'a [u8],
        stride: usize,
        w: i32,
        h: i32,
    }

    impl Luma<'_> {
        #[inline(always)]
        fn at(&self, x: i32, y: i32) -> i32 {
            let x = x.clamp(0, self.w - 1) as usize;
            let y = y.clamp(0, self.h - 1) as usize;
            self.d[y * self.stride + x] as i32
        }
    }

    /// Sum of absolute differences between `a` at `(x - vx, y - vy)` and `b` at
    /// `(x + vx, y + vy)` over a block.
    fn bilateral_sad(a: &Luma, b: &Luma, x0: i32, y0: i32, bs: i32, vx: i32, vy: i32) -> u32 {
        let mut s = 0u32;
        let inside = x0 - vx >= 0
            && y0 - vy >= 0
            && x0 + vx >= 0
            && y0 + vy >= 0
            && x0 - vx + bs <= a.w
            && x0 + vx + bs <= a.w
            && y0 - vy + bs <= a.h
            && y0 + vy + bs <= a.h;
        if inside {
            for y in 0..bs {
                let ra = ((y0 - vy + y) as usize) * a.stride + (x0 - vx) as usize;
                let rb = ((y0 + vy + y) as usize) * b.stride + (x0 + vx) as usize;
                let (sa, sb) = (&a.d[ra..ra + bs as usize], &b.d[rb..rb + bs as usize]);
                for (p, q) in sa.iter().zip(sb.iter()) {
                    s += p.abs_diff(*q) as u32;
                }
            }
        } else {
            for y in 0..bs {
                for x in 0..bs {
                    s += (a.at(x0 - vx + x, y0 - vy + y) - b.at(x0 + vx + x, y0 + vy + y)).unsigned_abs();
                }
            }
        }
        s
    }

    /// One vector per block: half of the motion from the first to the second frame.
    fn estimate(a: &Luma, b: &Luma, bs: i32, range: i32) -> (Vec<(i32, i32, u32)>, usize, usize) {
        let bw = ((a.w + bs - 1) / bs) as usize;
        let bh = ((a.h + bs - 1) / bs) as usize;
        let half = (range / 2).max(1);
        let mut field = vec![(0i32, 0i32, u32::MAX); bw * bh];
        // Two passes: the second one can also use the vectors to the right and below.
        for pass in 0..2 {
            for by in 0..bh {
                for bx in 0..bw {
                    let (x0, y0) = (bx as i32 * bs, by as i32 * bs);
                    let cost = |vx: i32, vy: i32, px: i32, py: i32| -> u32 {
                        bilateral_sad(a, b, x0, y0, bs, vx, vy)
                            + ((vx - px).unsigned_abs() + (vy - py).unsigned_abs()) * bs as u32 / 2
                    };
                    let mut cands: Vec<(i32, i32)> = vec![(0, 0)];
                    let cur = field[by * bw + bx];
                    if cur.2 != u32::MAX {
                        cands.push((cur.0, cur.1));
                    }
                    let mut nb = |dx: i32, dy: i32| {
                        let (nx, ny) = (bx as i32 + dx, by as i32 + dy);
                        if nx >= 0 && ny >= 0 && (nx as usize) < bw && (ny as usize) < bh {
                            let f = field[ny as usize * bw + nx as usize];
                            if f.2 != u32::MAX {
                                cands.push((f.0, f.1));
                            }
                        }
                    };
                    nb(-1, 0);
                    nb(0, -1);
                    nb(1, -1);
                    if pass == 1 {
                        nb(1, 0);
                        nb(0, 1);
                    }
                    // Predicted vector for the smoothness term: the median-ish mean.
                    let (mut px, mut py) = (0, 0);
                    if cands.len() > 1 {
                        px = cands[1..].iter().map(|c| c.0).sum::<i32>() / (cands.len() as i32 - 1);
                        py = cands[1..].iter().map(|c| c.1).sum::<i32>() / (cands.len() as i32 - 1);
                    }
                    let mut best = (0, 0, u32::MAX);
                    for (vx, vy) in cands {
                        let c = cost(vx, vy, px, py);
                        if c < best.2 {
                            best = (vx, vy, c);
                        }
                    }
                    // Diamond refinement with a shrinking step.
                    let mut step = if pass == 0 { (half / 2).clamp(1, 8) } else { 1 };
                    while step >= 1 {
                        let mut moved = true;
                        let mut guard = 0;
                        while moved && guard < 64 {
                            moved = false;
                            guard += 1;
                            for (dx, dy) in [(step, 0), (-step, 0), (0, step), (0, -step)] {
                                let (vx, vy) = (best.0 + dx, best.1 + dy);
                                if vx.abs() > half || vy.abs() > half {
                                    continue;
                                }
                                let c = cost(vx, vy, px, py);
                                if c < best.2 {
                                    best = (vx, vy, c);
                                    moved = true;
                                }
                            }
                        }
                        step /= 2;
                    }
                    let sad = bilateral_sad(a, b, x0, y0, bs, best.0, best.1);
                    field[by * bw + bx] = (best.0, best.1, sad);
                }
            }
        }
        (field, bw, bh)
    }

    /// The frame at `alpha / 1024` of the way from `a` to `b`. `_before` and `_after`
    /// are the frames around the interval (unused by this estimator).
    pub fn interpolate(
        _before: Option<&VideoFrame>,
        a: &VideoFrame,
        b: &VideoFrame,
        _after: Option<&VideoFrame>,
        alpha: u32,
        mb_size: usize,
        search: i32,
    ) -> VideoFrame {
        let (w, h) = (a.width, a.height);
        let bs = mb_size.clamp(4, 16) as i32;
        if w < bs as usize * 2 || h < bs as usize * 2 {
            return blend_frames(a, b, alpha, 10);
        }
        let la = Luma { d: &a.planes[0].data, stride: a.planes[0].stride, w: w as i32, h: h as i32 };
        let lb = Luma { d: &b.planes[0].data, stride: b.planes[0].stride, w: w as i32, h: h as i32 };
        let (field, bw, bh) = estimate(&la, &lb, bs, search);
        // Poorly matched blocks are blended instead (per pixel budget of the block).
        let bad = (bs * bs) as u32 * 24;
        let al = alpha as i64;
        // Raised cosine window over 2*bs, so the four blocks around a pixel sum to one.
        let win: Vec<i64> = (0..2 * bs)
            .map(|i| {
                let t = (i as f64 + 0.5) / (2 * bs) as f64;
                ((0.5 - 0.5 * (2.0 * std::f64::consts::PI * t).cos()) * 256.0).round() as i64
            })
            .collect();
        let mut out = a.clone();
        let fmt = a.format;
        for p in 0..out.planes.len() {
            let chroma = fmt.is_yuv() && (p == 1 || p == 2);
            let (hs, vs) = if chroma { (fmt.desc().log2_cw as i32, fmt.desc().log2_ch as i32) } else { (0, 0) };
            let (pw, ph) = (fmt.plane_width(p, w) as i32, fmt.plane_height(p, h) as i32);
            let (pa, pb) = (&a.planes[p], &b.planes[p]);
            let (sa, sb) = (pa.stride, pb.stride);
            let fetch = |pl: &Plane, st: usize, x: i32, y: i32| -> i64 {
                pl.data[(y.clamp(0, ph - 1) as usize) * st + x.clamp(0, pw - 1) as usize] as i64
            };
            let ostride = out.planes[p].stride;
            out.planes[p].data.par_chunks_mut(ostride).take(ph as usize).enumerate().for_each(|(y, row)| {
                let y = y as i32;
                // Luma position of this row and the first of the two block rows whose
                // (double sized) windows cover it.
                let ly = y << vs;
                let by0 = (ly + bs / 2).div_euclid(bs) - 1;
                for x in 0..pw {
                    let lx = x << hs;
                    let bx0 = (lx + bs / 2).div_euclid(bs) - 1;
                    let mut acc = 0i64;
                    let mut wsum = 0i64;
                    for by in [by0, by0 + 1] {
                        let oy = ly - (by * bs - bs / 2);
                        if oy < 0 || oy >= 2 * bs {
                            continue;
                        }
                        for bx in [bx0, bx0 + 1] {
                            let ox = lx - (bx * bs - bs / 2);
                            if ox < 0 || ox >= 2 * bs {
                                continue;
                            }
                            let wgt = win[ox as usize] * win[oy as usize];
                            if wgt == 0 {
                                continue;
                            }
                            // Windows reaching outside the picture use the edge block.
                            let cbx = bx.clamp(0, bw as i32 - 1) as usize;
                            let cby = by.clamp(0, bh as i32 - 1) as usize;
                            let (vx, vy, sad) = field[cby * bw + cbx];
                            let v = if sad > bad {
                                let (ca, cb) = (fetch(pa, sa, x, y), fetch(pb, sb, x, y));
                                ca * (1024 - al) + cb * al
                            } else {
                                // Total motion a→b is 2v: go back 2v*alpha in `a`, forward
                                // 2v*(1-alpha) in `b` (rounded to whole samples).
                                let dxa = (2 * vx as i64 * al + 512).div_euclid(1024) as i32;
                                let dya = (2 * vy as i64 * al + 512).div_euclid(1024) as i32;
                                let dxb = 2 * vx - dxa;
                                let dyb = 2 * vy - dya;
                                let ca = fetch(pa, sa, x - (dxa >> hs), y - (dya >> vs));
                                let cb = fetch(pb, sb, x + (dxb >> hs), y + (dyb >> vs));
                                ca * (1024 - al) + cb * al
                            };
                            acc += v * wgt;
                            wsum += wgt;
                        }
                    }
                    row[x as usize] = if wsum > 0 {
                        ((acc + wsum * 512) / (wsum * 1024)).clamp(0, 255) as u8
                    } else {
                        let (ca, cb) = (fetch(pa, sa, x, y), fetch(pb, sb, x, y));
                        ((ca * (1024 - al) + cb * al + 512) >> 10) as u8
                    };
                }
            });
        }
        out
    }
}

pub fn register(reg: &mut fffmpeg_core::Registry) {
    crate::common::add(
        reg,
        "framerate",
        "Upsamples or downsamples progressive source between specified frame rates.",
        &["fps", "interp_start", "interp_end", "scene", "flags"],
        make_framerate,
    );
    crate::common::add(
        reg,
        "minterpolate",
        "Frame rate conversion using Motion Interpolation.",
        &["fps", "mi_mode", "mc_mode", "me_mode", "me", "mb_size", "search_param", "vsbmc", "scd", "scd_threshold"],
        make_minterpolate,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn flat_clip(n: usize, step: u8, tb: Rational) -> Vec<VideoFrame> {
        (0..n)
            .map(|i| {
                let mut f = solid(PixelFormat::Yuv444p, 16, 16, &[(i as u8).wrapping_mul(step), 128, 128]);
                f.pts = Some(i as i64 * tb.den / (25 * tb.num));
                f.duration = tb.den / (25 * tb.num);
                f.time_base = tb;
                f
            })
            .collect()
    }

    fn lumas(v: &[VideoFrame]) -> Vec<u8> {
        v.iter().map(|f| f.planes[0].data[0]).collect()
    }

    #[test]
    fn time_bases() {
        assert_eq!(gcd_q(Rational::new(1, 25), Rational::new(1, 50)), Some(Rational::new(1, 50)));
        assert_eq!(gcd_q(Rational::new(1, 25), Rational::new(1, 60)), Some(Rational::new(1, 300)));
        assert_eq!(gcd_q(Rational::new(1001, 30000), Rational::new(1, 60)), Some(Rational::new(1, 30000)));
        assert_eq!(gcd_q(Rational::new(1, 12800), Rational::new(1001, 30000)), Some(Rational::new(1, 960000)));
        assert_eq!(gcd_q(Rational::new(1, 12800), Rational::new(1, 50)), Some(Rational::new(1, 12800)));
    }

    #[test]
    fn framerate_doubles_and_repeats_the_last_frame() {
        // Values observed with ffmpeg 8.1: 0 10 20 ... 180 180.
        let out = run_ok("framerate", "fps=50", flat_clip(10, 20, Rational::new(1, 25)));
        let want: Vec<u8> = (0..19).map(|i| i * 10).chain([180]).collect();
        assert_eq!(lumas(&out), want);
        assert_eq!(out[1].time_base, Rational::new(1, 50));
        assert_eq!(out.iter().map(|f| f.pts.unwrap()).collect::<Vec<_>>(), (0..20).collect::<Vec<i64>>());
        // 25 → 60 fps: time base 1/300, 5 ticks per frame.
        let out = run_ok("framerate", "fps=60", flat_clip(10, 20, Rational::new(1, 25)));
        assert_eq!(out[1].time_base, Rational::new(1, 300));
        assert_eq!(
            lumas(&out),
            vec![
                0, 8, 17, 25, 33, 42, 50, 58, 67, 75, 83, 92, 100, 108, 117, 125, 133, 142, 150, 158, 167, 175, 180,
                180
            ]
        );
        assert_eq!(out[23].pts, Some(115));
        // mp4-like time base.
        let out = run_ok("framerate", "fps=50", flat_clip(10, 20, Rational::new(1, 12800)));
        assert_eq!(out[1].time_base, Rational::new(1, 12800));
        assert_eq!(out[1].pts, Some(256));
        assert_eq!(out.len(), 20);
    }

    #[test]
    fn framerate_scene_change_repeats_the_nearer_frame() {
        // A step of 60 after a still start is a scene change: 0 0 0 60, then blending.
        let out = run_ok("framerate", "fps=100", flat_clip(4, 60, Rational::new(1, 25)));
        assert_eq!(&lumas(&out)[..8], &[0, 0, 0, 60, 60, 75, 90, 105]);
        let out = run_ok("framerate", "fps=100:flags=0", flat_clip(4, 60, Rational::new(1, 25)));
        assert_eq!(&lumas(&out)[..5], &[0, 15, 30, 45, 60]);
    }

    #[test]
    fn minterpolate_counts_and_values() {
        // ffmpeg 8.1: 17 frames for 10 inputs (the last interval is not output).
        let out = run_ok("minterpolate", "fps=50:mi_mode=blend", flat_clip(10, 20, Rational::new(1, 25)));
        assert_eq!(lumas(&out), (0..17).map(|i| i * 10).collect::<Vec<u8>>());
        assert_eq!(out[3].time_base, Rational::new(1, 50));
        let out = run_ok("minterpolate", "fps=50:mi_mode=dup", flat_clip(10, 20, Rational::new(1, 25)));
        assert_eq!(lumas(&out), vec![0, 0, 20, 20, 40, 40, 60, 60, 80, 80, 100, 100, 120, 120, 140, 140, 160]);
        let out = run_ok("minterpolate", "fps=60:mi_mode=blend", flat_clip(10, 20, Rational::new(1, 25)));
        assert_eq!(
            lumas(&out),
            vec![0, 8, 17, 25, 33, 42, 50, 58, 67, 75, 83, 92, 100, 108, 117, 125, 133, 142, 150, 158]
        );
        let out = run_ok("minterpolate", "fps=30000/1001:mi_mode=dup", flat_clip(10, 20, Rational::new(1, 12800)));
        assert_eq!(lumas(&out), vec![0, 20, 40, 60, 60, 80, 100, 120, 140, 160]);
        // Scene change: the nearer frame is repeated.
        let out = run_ok("minterpolate", "fps=100:mi_mode=blend", flat_clip(5, 40, Rational::new(1, 25)));
        assert_eq!(&lumas(&out)[..7], &[0, 0, 0, 40, 40, 50, 60]);
    }

    #[test]
    fn mci_follows_a_moving_square() {
        // A bright square moving 8 pixels per frame: the frame in the middle must show
        // it half way, where a blend would show two faint squares.
        let mk = |x0: usize, i: i64| {
            let mut f = solid(PixelFormat::Yuv420p, 96, 64, &[16, 128, 128]);
            for y in 24..40 {
                for x in x0..x0 + 16 {
                    f.planes[0].data[y * 96 + x] = 220;
                }
            }
            f.pts = Some(i);
            f.time_base = Rational::new(1, 25);
            f
        };
        let frames = vec![mk(16, 0), mk(24, 1), mk(32, 2), mk(40, 3)];
        let out = run_ok("minterpolate", "fps=50:mi_mode=mci:scd=none", frames);
        assert_eq!(out.len(), 5);
        let mid = &out[1];
        // Centre of the square at x = 28 (between 24 and 32).
        assert!(mid.planes[0].data[32 * 96 + 28] > 200, "square centre {}", mid.planes[0].data[32 * 96 + 28]);
        // Where only one of the two neighbours has the square, a blend gives ~118.
        assert!(mid.planes[0].data[32 * 96 + 17] < 70, "ghost left {}", mid.planes[0].data[32 * 96 + 17]);
        assert!(mid.planes[0].data[32 * 96 + 38] < 70, "ghost right {}", mid.planes[0].data[32 * 96 + 38]);
    }

    #[test]
    fn blend_modes_match_ffmpeg() {
        for (name, args, w, h) in [
            ("framerate", "fps=50", 64, 48),
            ("framerate", "fps=60", 64, 48),
            ("framerate", "fps=15", 64, 48),
            ("framerate", "fps=30000/1001:flags=0", 64, 48),
            ("minterpolate", "fps=50:mi_mode=blend", 64, 48),
            ("minterpolate", "fps=60:mi_mode=blend", 64, 48),
            ("minterpolate", "fps=30000/1001:mi_mode=blend:scd=none", 64, 48),
            ("minterpolate", "fps=12:mi_mode=dup", 64, 48),
        ] {
            let frames: Vec<VideoFrame> = clip(PixelFormat::Yuv420p, w, h, 8)
                .into_iter()
                .enumerate()
                .map(|(i, mut f)| {
                    f.pts = Some(i as i64);
                    f.time_base = Rational::new(1, 25);
                    f
                })
                .collect();
            let Some(theirs) = ffmpeg_vf(&format!("{name}={args}"), &frames) else {
                eprintln!("skipping: ffmpeg not found");
                return;
            };
            let ours = run_ok(name, args, frames);
            assert_eq!(ours.len(), theirs.len(), "{name}={args}: frame count");
            for (i, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
                assert_eq!(max_diff(a, b), 0, "{name}={args}: frame {i} differs from ffmpeg");
            }
        }
    }
}
