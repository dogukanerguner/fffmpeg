//! `cas`, `atadenoise`, `amplify`, `deflicker`, `perspective`, `vibrance`, `colorhold`
//! and `epx`.
use crate::color::parse_color;
use crate::common::{
    add, by_depth, check_known, fmts, like, madd, opt, opt_bool, opt_enum, opt_f64_range, opt_flags, opt_i64_range,
    par_rows, peak, planar, wrap, Sample, VideoFilter, DEEPEST, GBR8, GBR_DEEP, RGB8,
};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};
use std::collections::VecDeque;

fn planes_of(f: &VideoFrame) -> usize {
    (f.format.desc().planes as usize).min(f.planes.len())
}

fn dims(f: &VideoFrame, p: usize) -> (usize, usize) {
    (f.format.plane_width(p, f.width), f.format.plane_height(p, f.height))
}

// ---------------------------------------------------------------------------------------
// cas: AMD's contrast adaptive sharpening
// ---------------------------------------------------------------------------------------

struct Cas {
    strength: f32,
    planes: i64,
}

impl VideoFilter for Cas {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[&planar(), DEEPEST]))
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let mut o = frame.clone();
        // the weight of the four neighbours is between -1/16 and almost -1/4 where contrast is low
        let sharp = -(16.0 + (4.01 - 16.0) * self.strength);
        let max = peak(frame.format);
        for p in (0..planes_of(&frame)).filter(|p| self.planes >> p & 1 != 0) {
            let (w, h) = dims(&frame, p);
            let src = &frame.planes[p];
            by_depth!(frame.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                let row = T::row_mut(row);
                let line = |y: usize| T::line(src, y, w);
                let (up, mid, down) = (line(y.saturating_sub(1)), line(y), line((y + 1).min(h - 1)));
                for x in 0..w {
                    let (l, r) = (x.saturating_sub(1), (x + 1).min(w - 1));
                    let cross = [up[x], mid[l], mid[r], down[x]].map(T::get);
                    let e = mid[x].get();
                    let corners = [up[l], up[r], down[l], down[r]].map(T::get);
                    let (mut lo, mut hi) = cross.iter().fold((e, e), |(a, b), v| (a.min(*v), b.max(*v)));
                    let (lo2, hi2) = corners.iter().fold((lo, hi), |(a, b), v| (a.min(*v), b.max(*v)));
                    lo += lo2;
                    hi += hi2;
                    let amp = (lo.min(2 * max + 1 - hi) as f32 / hi as f32).clamp(0.0, 1.0).sqrt();
                    let k = amp / sharp;
                    let v = madd(cross.iter().sum::<i32>() as f32, k, e as f32) / madd(4.0, k, 1.0);
                    row[x] = T::put(v.clamp(0.0, max as f32) as i32);
                }
            }));
        }
        out.push(o);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// atadenoise: averages a pixel with its past and future as long as they are alike
// ---------------------------------------------------------------------------------------

struct Ata {
    size: usize,
    /// Per plane: limit of a single difference and of the sum of the differences.
    limits: [(f64, f64); 3],
    planes: i64,
    serial: bool,
    window: VecDeque<VideoFrame>,
    /// Frames that came in and have not gone out yet.
    waiting: usize,
}

fn make_atadenoise(o: &Options) -> Result<Box<dyn Filter>> {
    let names = ["0a", "0b", "1a", "1b", "2a", "2b", "s", "p", "a", "0s", "1s", "2s"];
    check_known("atadenoise", o, &names)?;
    for n in ["0s", "1s", "2s"] {
        if opt_f64_range(o, &[n], 32767.0, 0.0, 32767.0)? < 32767.0 {
            return Err(Error::unsupported(format!("atadenoise: option {n} is not supported")));
        }
    }
    let limit = |a: &str, b: &str| -> Result<(f64, f64)> {
        let a = opt_f64_range(o, &[a], 0.02, 0.0, 0.3)?;
        let b = opt_f64_range(o, &[b], 0.04, 0.0, 5.0)?;
        Ok((a, b))
    };
    let size = opt_i64_range(o, &["s"], 9, 5, 129)? as usize;
    if size % 2 == 0 {
        return Err(Error::arg("atadenoise: size is invalid. Must be an odd value."));
    }
    Ok(wrap(Ata {
        size,
        limits: [limit("0a", "0b")?, limit("1a", "1b")?, limit("2a", "2b")?],
        planes: opt_flags(o, &["p"], &[], 7)?,
        serial: opt_enum(o, &["a"], &[("p", 0), ("s", 1)], 0)? == 1,
        window: VecDeque::new(),
        waiting: 0,
    }))
}

impl Ata {
    fn emit(&mut self, out: &mut Vec<VideoFrame>) {
        let mid = self.size / 2;
        let mut o = self.window[mid].clone();
        for p in (0..planes_of(&o).min(3)).filter(|p| self.planes >> p & 1 != 0) {
            let (w, h) = dims(&o, p);
            let ((one, all), serial, window) = (self.limits[p], self.serial, &self.window);
            let max = peak(o.format) as f64;
            let (one, all) = ((one * max) as i32, (all * max) as i32);
            by_depth!(o.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                let row = T::row_mut(row);
                let lines: Vec<&[T]> = window.iter().map(|f| T::line(&f.planes[p], y, w)).collect();
                for x in 0..w {
                    let c = lines[mid][x].get();
                    let (mut sum, mut n) = (c, 1);
                    let (mut acc, mut open) = ([0i32; 2], [true; 2]);
                    'steps: for k in 1..=mid {
                        for side in 0..2 {
                            if !open[side] {
                                continue;
                            }
                            let v = lines[if side == 0 { mid - k } else { mid + k }][x].get();
                            let d = (c - v).abs();
                            acc[side] += d;
                            if d >= one || acc[side] >= all {
                                if !serial {
                                    break 'steps;
                                }
                                open[side] = false;
                                continue;
                            }
                            sum += v;
                            n += 1;
                        }
                    }
                    row[x] = T::put((sum + n / 2) / n);
                }
            }));
        }
        out.push(o);
    }
    fn slide(&mut self, f: VideoFrame, out: &mut Vec<VideoFrame>) {
        if self.window.len() == self.size {
            self.window.pop_front();
        }
        self.window.push_back(f);
        if self.window.len() == self.size {
            self.emit(out);
            self.waiting = self.waiting.saturating_sub(1);
        }
    }
}

impl VideoFilter for Ata {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.window.is_empty() {
            // the first frame is its own past
            for _ in 0..self.size / 2 {
                self.window.push_back(frame.clone());
            }
        }
        self.waiting += 1;
        self.slide(frame, out);
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        // ffmpeg's future of the last frames: always the first one that lacks some of it
        let at = self.window.len().saturating_sub(self.size / 2);
        if let Some(next) = self.window.get(at).cloned() {
            while self.waiting > 0 {
                self.slide(next.clone(), out);
            }
            self.window.clear();
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// amplify: makes the difference to the average of the frames around larger
// ---------------------------------------------------------------------------------------

struct Amplify {
    radius: usize,
    factor: f32,
    threshold: f32,
    tolerance: f32,
    low: f32,
    high: f32,
    planes: i64,
    window: VecDeque<VideoFrame>,
    started: bool,
}

fn make_amplify(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("amplify", o, &["radius", "factor", "threshold", "tolerance", "low", "high", "planes"])?;
    let num = |name: &str, d: f64| Ok::<f32, Error>(opt_f64_range(o, &[name], d, 0.0, 65535.0)? as f32);
    Ok(wrap(Amplify {
        radius: opt_i64_range(o, &["radius"], 2, 1, 63)? as usize,
        factor: num("factor", 2.0)?,
        threshold: num("threshold", 10.0)?,
        tolerance: num("tolerance", 0.0)?,
        low: num("low", 65535.0)?,
        high: num("high", 65535.0)?,
        planes: opt_flags(o, &["planes"], &[], 7)?,
        window: VecDeque::new(),
        started: false,
    }))
}

impl VideoFilter for Amplify {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let size = 2 * self.radius + 1;
        self.window.push_back(frame);
        if self.window.len() < size {
            return Ok(());
        }
        // (as in ffmpeg the first full window only fills the queue)
        if self.window.len() == size && !self.started {
            self.started = true;
            return Ok(());
        }
        while self.window.len() > size {
            self.window.pop_front();
        }
        let window = &self.window;
        let mut o = window[self.radius].clone();
        for p in (0..planes_of(&o)).filter(|p| self.planes >> p & 1 != 0) {
            let (w, h) = dims(&o, p);
            let (factor, threshold, tolerance) = (self.factor, self.threshold, self.tolerance);
            let (low, high) = (-self.low, self.high);
            let part = 1.0 / size as f32;
            let max = peak(o.format) as f32;
            by_depth!(o.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                let mut sum = vec![0i32; w];
                for f in window {
                    sum.iter_mut().zip(T::line(&f.planes[p], y, w)).for_each(|(s, v)| *s += v.get());
                }
                for (v, s) in T::row_mut(row)[..w].iter_mut().zip(&sum) {
                    let avg = *s as f32 * part;
                    let own = v.get() as f32;
                    let d = own - avg;
                    if d.abs() < threshold && d.abs() > tolerance {
                        let much = (d * factor).max(low).min(high);
                        *v = T::put((own + much).round_ties_even().clamp(0.0, max) as i32);
                    }
                }
            }));
        }
        // the picture in the middle leaves with the time of the oldest one
        o.pts = window[0].pts;
        o.duration = window[0].duration;
        out.push(o);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// epx: Eric's pixel expansion / AdvMAME 2x and 3x
// ---------------------------------------------------------------------------------------

struct Epx(usize);

impl VideoFilter for Epx {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(vec![PixelFormat::Argb, PixelFormat::Rgba, PixelFormat::Bgra, PixelFormat::Abgr])
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let mut l = input.clone();
        l.width *= self.0;
        l.height *= self.0;
        Ok(l)
    }
    fn filter(&mut self, f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (n, w, h) = (self.0, f.width, f.height);
        let mut o = VideoFrame::new(f.format, w * n, h * n);
        o.copy_props(&f);
        let src = &f.planes[0];
        par_rows(&mut o.planes[0], h * n, |y, row| {
            let (sy, part) = (y / n, y % n);
            let px = |x: usize, y: usize| -> [u8; 4] {
                let r = &src.row(y.min(h - 1))[4 * x.min(w - 1)..];
                [r[0], r[1], r[2], r[3]]
            };
            for x in 0..w {
                let (l, u) = (x.saturating_sub(1), sy.saturating_sub(1));
                let (b, d, e) = (px(x, u), px(l, sy), px(x, sy));
                let (f, h) = (px(x + 1, sy), px(x, sy + 1));
                // corners: two neighbours that agree with each other and with nobody else
                let tl = d == b && d != h && b != f;
                let tr = b == f && b != d && f != h;
                let bl = h == d && h != f && d != b;
                let br = f == h && f != b && h != d;
                let pick = |c: bool, v: [u8; 4]| if c { v } else { e };
                let res = if n == 2 {
                    match part {
                        0 => [pick(tl, b), pick(tr, f), e],
                        _ => [pick(bl, d), pick(br, h), e],
                    }
                } else {
                    let (a, c) = (px(l, u), px(x + 1, u));
                    let (g, i) = (px(l, sy + 1), px(x + 1, sy + 1));
                    match part {
                        0 => [pick(tl, d), pick((tl && e != c) || (tr && e != a), b), pick(tr, f)],
                        1 => [pick((bl && e != a) || (tl && e != g), d), e, pick((tr && e != i) || (br && e != c), f)],
                        _ => [pick(bl, d), pick((br && e != g) || (bl && e != i), h), pick(br, f)],
                    }
                };
                for (o, v) in row[4 * n * x..4 * n * (x + 1)].chunks_exact_mut(4).zip(res) {
                    o.copy_from_slice(&v);
                }
            }
        });
        out.push(o);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// deflicker
// ---------------------------------------------------------------------------------------

struct Deflicker {
    size: usize,
    mode: i64,
    bypass: bool,
    queue: VecDeque<(VideoFrame, f32)>,
}

fn make_deflicker(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("deflicker", o, &["size", "s", "mode", "m", "bypass"])?;
    let modes = [("am", 0), ("gm", 1), ("hm", 2), ("qm", 3), ("cm", 4), ("pm", 5), ("median", 6)];
    Ok(wrap(Deflicker {
        size: opt_i64_range(o, &["size", "s"], 5, 2, 129)? as usize,
        mode: opt_enum(o, &["mode", "m"], &modes, 0)?,
        bypass: opt_bool(o, &["bypass"], false)?,
        queue: VecDeque::new(),
    }))
}

impl Deflicker {
    /// The first frame of the window gets the mean luminance of the whole window.
    fn emit(&mut self, out: &mut Vec<VideoFrame>) {
        let lum: Vec<f32> = self.queue.iter().map(|q| q.1).collect();
        let Some((mut f, own)) = self.queue.pop_front() else { return };
        // the last frame stands in for those after the end
        let last = lum[lum.len() - 1];
        let all: Vec<f32> = lum.into_iter().chain(std::iter::repeat(last)).take(self.size).collect();
        let n = all.len() as f32;
        let power = |k: f32| (all.iter().map(|v| v.powf(k)).sum::<f32>() / n).powf(1.0 / k);
        let mean = match self.mode {
            1 => all.iter().map(|v| v.powf(1.0 / n)).product(),
            2 => n / all.iter().map(|v| 1.0 / v).sum::<f32>(),
            3 => (all.iter().map(|v| v * v).sum::<f32>() / n).sqrt(),
            4 => power(3.0),
            5 => power(n),
            6 => {
                let mut s = all.clone();
                s.sort_by(f32::total_cmp);
                s[s.len() / 2]
            }
            _ => all.iter().sum::<f32>() / n,
        };
        let k = mean / own;
        if !self.bypass && k.is_finite() {
            let max = peak(f.format);
            let lut: Vec<u16> = (0..=max).map(|i| ((i as f32 * k) as i32).clamp(0, max) as u16).collect();
            let (w, h) = dims(&f, 0);
            crate::common::apply_table(&mut f.planes[0], w, h, max > 255, &lut);
        }
        out.push(f);
    }
}

impl VideoFilter for Deflicker {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar().into_iter().filter(|f| !f.is_rgb()).collect())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (w, h) = dims(&frame, 0);
        let luma = &frame.planes[0];
        let sum: u64 = by_depth!(frame.format, T => (0..h)
                // (32 bits hold the sum of so many samples, and add faster)
                .flat_map(|y| T::line(luma, y, w).chunks(4096))
                .map(|c| c.iter().map(|v| v.get() as u32).sum::<u32>() as u64)
                .sum());
        self.queue.push_back((frame, sum as f32 / (w * h) as f32));
        if self.queue.len() == self.size {
            self.emit(out);
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        while !self.queue.is_empty() {
            self.emit(out);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// perspective
// ---------------------------------------------------------------------------------------

struct Perspective {
    /// x and y of the corners: top left, top right, bottom left, bottom right.
    exprs: Vec<Expr>,
    to_corners: bool,
    per_frame: bool,
    map: [f64; 9],
    n: u64,
}

const CORNERS: &[&str] = &["x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"];

fn make_perspective(o: &Options) -> Result<Box<dyn Filter>> {
    let mut names = CORNERS.to_vec();
    names.extend(["interpolation", "sense", "eval"]);
    check_known("perspective", o, &names)?;
    if opt_enum(o, &["interpolation"], &[("linear", 0), ("cubic", 1)], 0)? == 1 {
        return Err(Error::unsupported("perspective: interpolation=cubic is not supported"));
    }
    let defaults = ["0", "0", "W", "0", "0", "H", "W", "H"];
    let exprs = CORNERS
        .iter()
        .zip(defaults)
        .map(|(n, d)| Expr::parse(opt(o, &[n]).unwrap_or(d), &["W", "H", "in", "on"]))
        .collect::<Result<_>>()?;
    Ok(wrap(Perspective {
        exprs,
        to_corners: opt_enum(o, &["sense"], &[("source", 0), ("destination", 1)], 0)? == 1,
        per_frame: opt_enum(o, &["eval"], &[("init", 0), ("frame", 1)], 0)? == 1,
        map: [0.0; 9],
        n: 0,
    }))
}

impl Perspective {
    /// The projective map from a place in the output to one in the input, row by row.
    fn setup(&mut self, w: usize, h: usize) -> Result<()> {
        let (w, h) = (w as f64, h as f64);
        // both frame numbers count from one
        let n = self.n as f64 + 1.0;
        let c: Vec<f64> = self.exprs.iter().map(|e| e.eval(&[w, h, n, n])).collect();
        // the unit square to the quadrangle
        let (dx1, dx2, sx) = (c[2] - c[6], c[4] - c[6], c[0] - c[2] + c[6] - c[4]);
        let (dy1, dy2, sy) = (c[3] - c[7], c[5] - c[7], c[1] - c[3] + c[7] - c[5]);
        let den = dx1 * dy2 - dx2 * dy1;
        let g = (sx * dy2 - dx2 * sy) / den;
        let k = (dx1 * sy - sx * dy1) / den;
        let m = [
            (c[2] - c[0] + g * c[2]) / w,
            (c[4] - c[0] + k * c[4]) / h,
            c[0],
            (c[3] - c[1] + g * c[3]) / w,
            (c[5] - c[1] + k * c[5]) / h,
            c[1],
            g / w,
            k / h,
            1.0,
        ];
        self.map = if self.to_corners {
            // the inverse, up to a factor
            [
                m[4] * m[8] - m[5] * m[7],
                m[2] * m[7] - m[1] * m[8],
                m[1] * m[5] - m[2] * m[4],
                m[5] * m[6] - m[3] * m[8],
                m[0] * m[8] - m[2] * m[6],
                m[2] * m[3] - m[0] * m[5],
                m[3] * m[7] - m[4] * m[6],
                m[1] * m[6] - m[0] * m[7],
                m[0] * m[4] - m[1] * m[3],
            ]
        } else {
            m
        };
        if self.map.iter().any(|v| !v.is_finite()) {
            return Err(Error::arg("perspective: the corners do not make a quadrangle"));
        }
        Ok(())
    }
}

impl VideoFilter for Perspective {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(crate::common::planar8())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.setup(input.width, input.height)?;
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.per_frame {
            self.setup(frame.width, frame.height)?;
        }
        self.n += 1;
        let mut o = like(&frame);
        let m = self.map;
        let d = frame.format.desc();
        for p in 0..planes_of(&frame) {
            let (w, h) = dims(&frame, p);
            let chroma = frame.format.is_yuv() && (p == 1 || p == 2);
            let (cw, ch) = if chroma { (d.log2_cw as u32, d.log2_ch as u32) } else { (0, 0) };
            let src = &frame.planes[p];
            by_depth!(frame.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                let v = ((y as u64) << ch) as f64;
                for (x, r) in T::row_mut(row)[..w].iter_mut().enumerate() {
                    let u = ((x as u64) << cw) as f64;
                    let q = m[6] * u + m[7] * v + m[8];
                    // places in 1/256 of a sample
                    let sx = ((m[0] * u + m[1] * v + m[2]) / q * 256.0 + 0.5).floor() as i64 >> cw;
                    let sy = ((m[3] * u + m[4] * v + m[5]) / q * 256.0 + 0.5).floor() as i64 >> ch;
                    let (fx, fy) = ((sx & 255) as u32, (sy & 255) as u32);
                    let at = |v: i64, n: usize| (v >> 8).clamp(0, n as i64 - 1) as usize;
                    let (x0, x1) = (at(sx, w), at(sx.saturating_add(256), w));
                    let (l0, l1) = (T::line(src, at(sy, h), w), T::line(src, at(sy.saturating_add(256), h), w));
                    let top = (256 - fx) * l0[x0].get() as u32 + fx * l0[x1].get() as u32;
                    let bottom = (256 - fx) * l1[x0].get() as u32 + fx * l1[x1].get() as u32;
                    *r = T::put((((256 - fy) * top + fy * bottom + (1 << 15)) >> 16) as i32);
                }
            }));
        }
        out.push(o);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// vibrance, colorhold
// ---------------------------------------------------------------------------------------

/// Apply `f` to every pixel (R, G, B) of an 8-bit RGB frame.
fn map_rgb(o: &mut VideoFrame, f: impl Fn([u8; 3]) -> [u8; 3] + Sync) {
    let (w, h) = (o.width, o.height);
    if o.format.desc().planes >= 3 {
        for y in 0..h {
            let [g, b, r, ..] = &mut o.planes[..] else { return };
            let (gs, bs, rs) = (y * g.stride, y * b.stride, y * r.stride);
            for x in 0..w {
                let v = f([r.data[rs + x], g.data[gs + x], b.data[bs + x]]);
                (r.data[rs + x], g.data[gs + x], b.data[bs + x]) = (v[0], v[1], v[2]);
            }
        }
        return;
    }
    let Some((r, g, b, _, step)) = rgb8_layout(o.format) else { return };
    par_rows(&mut o.planes[0], h, |_, row| {
        for px in row[..w * step].chunks_exact_mut(step) {
            [px[r], px[g], px[b]] = f([px[r], px[g], px[b]]);
        }
    });
}

struct Vibrance {
    amount: [f32; 3],
    luma: [f32; 3],
}

impl Vibrance {
    #[inline(always)]
    fn change(&self, c: [f32; 3], max: f32) -> [f32; 3] {
        let (amount, luma) = (self.amount, self.luma);
        let c = c.map(|v| v * (1.0 / max));
        let sat = c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);
        let l = madd(c[2], luma[2], madd(c[0], luma[0], c[1] * luma[1]));
        std::array::from_fn(|i| {
            let a = amount[i];
            let k = madd(a, madd(a.signum(), sat, 1.0), 1.0);
            let v = madd(c[i] - l, k, l) * max;
            v.trunc().clamp(0.0, max)
        })
    }
}

impl VideoFilter for Vibrance {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        // (the first of these is taken for YUV, the first with alpha for YUV with alpha)
        use PixelFormat::{Abgr, Argb, Bgr24, Bgra, Rgb24, Rgba};
        Some(fmts(&[&[Rgb24, Bgr24, Argb, Rgba, Abgr, Bgra], GBR8, GBR_DEEP]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let max = peak(frame.format) as f32;
        if max > 255.0 {
            crate::colour::map_rgb_deep(&mut frame, |c| {
                let v = self.change([c[0], c[1], c[2]].map(|v| v as f32), max).map(|v| v as i32);
                [v[0], v[1], v[2], c[3]]
            });
        } else {
            map_rgb(&mut frame, |c| self.change(c.map(f32::from), 255.0).map(|v| v as u8));
        }
        out.push(frame);
        Ok(())
    }
}

fn make_vibrance(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("vibrance", o, &["intensity", "rbal", "gbal", "bbal", "rlum", "glum", "blum", "alternate"])?;
    if opt_bool(o, &["alternate"], false)? {
        return Err(Error::unsupported("vibrance: alternate=1 is not supported"));
    }
    let num = |n: &str, d: f64, lo: f64, hi: f64| opt_f64_range(o, &[n], d, lo, hi).map(|v| v as f32);
    let i = num("intensity", 0.0, -2.0, 2.0)?;
    let bal = |n: &str| num(n, 1.0, -10.0, 10.0);
    Ok(wrap(Vibrance {
        amount: [i * bal("rbal")?, i * bal("gbal")?, i * bal("bbal")?],
        luma: [num("rlum", 0.212656, 0.0, 1.0)?, num("glum", 0.715158, 0.0, 1.0)?, num("blum", 0.072186, 0.0, 1.0)?],
    }))
}

struct ColorHold {
    color: [u8; 3],
    similarity: f64,
    blend: f64,
}

impl ColorHold {
    /// A pixel of samples up to `max`.
    #[inline(always)]
    fn pixel(&self, c: [i32; 3], max: i32) -> [i32; 3] {
        let key = self.color.map(|v| v as i32 * (max / 255));
        let d: f64 = c.iter().zip(key).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let diff = (d / (max as f64 * max as f64 * 3.0)).sqrt();
        // how much of the grey is used
        let t = if self.blend > 0.0001 {
            ((diff - self.similarity) / self.blend).clamp(0.0, 1.0)
        } else if diff > self.similarity {
            1.0
        } else {
            0.0
        };
        if t <= 0.0 {
            return c;
        }
        // ffmpeg's third of the sum is one less from half the range on
        let sum = c.iter().sum::<i32>();
        let grey = (sum / 3 - i32::from(sum >= (max + 1) / 2 * 3)) as f64;
        // (rounded with 16 bits, not with 8)
        let half = if max > 255 { 0.5 } else { 0.0 };
        c.map(|v| (v as f64 * (1.0 - t) + grey * t + half) as i32)
    }
}

impl VideoFilter for ColorHold {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(RGB8.iter().copied().filter(|f| f.has_alpha()).chain([PixelFormat::Rgba64le]).collect())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if frame.format == PixelFormat::Rgba64le {
            let (w, h) = (frame.width, frame.height);
            par_rows(&mut frame.planes[0], h, |_, row| {
                for px in row[..w * 8].as_chunks_mut::<8>().0 {
                    let c = [0, 2, 4].map(|i| u16::from_le_bytes([px[i], px[i + 1]]) as i32);
                    for (i, v) in self.pixel(c, 65535).into_iter().enumerate() {
                        px[2 * i..][..2].copy_from_slice(&(v as u16).to_le_bytes());
                    }
                }
            });
        } else {
            map_rgb(&mut frame, |c| self.pixel(c.map(i32::from), 255).map(|v| v as u8));
        }
        out.push(frame);
        Ok(())
    }
}

fn make_colorhold(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("colorhold", o, &["color", "similarity", "blend"])?;
    let c = parse_color(opt(o, &["color"]).unwrap_or("black"))?;
    Ok(wrap(ColorHold {
        color: [c.r, c.g, c.b],
        similarity: opt_f64_range(o, &["similarity"], 0.01, 0.00001, 1.0)? as f32 as f64,
        blend: opt_f64_range(o, &["blend"], 0.0, 0.0, 1.0)? as f32 as f64,
    }))
}

pub fn register(reg: &mut Registry) {
    add(reg, "cas", "Contrast Adaptive Sharpen.", &["strength", "planes"], |o| {
        check_known("cas", o, &["strength", "planes"])?;
        let strength = opt_f64_range(o, &["strength"], 0.0, 0.0, 1.0)? as f32;
        Ok(wrap(Cas { strength, planes: opt_flags(o, &["planes"], &[], 7)? }))
    });
    let what = "Apply an Adaptive Temporal Averaging Denoiser.";
    add(reg, "atadenoise", what, &["0a", "0b", "1a", "1b", "2a", "2b", "s", "p", "a"], make_atadenoise);
    let names = &["radius", "factor", "threshold", "tolerance", "low", "high", "planes"];
    add(reg, "amplify", "Amplify changes between successive video frames.", names, make_amplify);
    add(reg, "epx", "Scale the input using EPX algorithm.", &["n"], |o| {
        check_known("epx", o, &["n"])?;
        Ok(wrap(Epx(opt_i64_range(o, &["n"], 3, 2, 3)? as usize)))
    });
    let what = "Remove temporal frame luminance variations.";
    add(reg, "deflicker", what, &["size", "mode", "bypass"], make_deflicker);
    add(reg, "perspective", "Correct the perspective of video.", CORNERS, make_perspective);
    add(reg, "vibrance", "Boost or alter saturation.", &["intensity", "rbal", "gbal", "bbal"], make_vibrance);
    let what = "Turns a certain color range into gray. Operates on RGB colors.";
    add(reg, "colorhold", what, &["color", "similarity", "blend"], make_colorhold);
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat::{self, *};

    fn check(name: &str, args: &str, fmt: PixelFormat, n: usize, most: u8) {
        let frames = clip(fmt, 64, 48, n);
        let spec = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
        let ours = run_ok(name, args, frames.clone());
        let (w, h) = (ours[0].width, ours[0].height);
        let Some(theirs) = ffmpeg_vf_ex(&spec, &frames, fmt, w, h, &[]) else { return };
        assert_eq!(ours.len(), theirs.len(), "{spec} {fmt}");
        for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
            for p in 0..a.planes.len() {
                let (rb, h) = (fmt.plane_row_bytes(p, a.width), fmt.plane_height(p, a.height));
                for y in 0..h {
                    let (x, z) = (&a.planes[p].row(y)[..rb], &b.planes[p].row(y)[..rb]);
                    let d = x.iter().zip(z).map(|(x, z)| x.abs_diff(*z)).max().unwrap_or(0);
                    assert!(d <= most, "{spec} {fmt}: frame {i} plane {p} row {y} is off by {d}");
                }
            }
        }
    }

    #[test]
    fn match_ffmpeg() {
        for fmt in [Yuv420p, Yuv444p] {
            for args in ["", "0a=0.1:0b=0.4", "s=5:1a=0.2:1b=1:2a=0.2:2b=1", "a=s:0a=0.1:0b=0.4", "p=1"] {
                check("atadenoise", args, fmt, 12, 0);
            }
            for args in ["", "radius=1:factor=1.5:threshold=60:tolerance=5:low=30:high=10", "3:4:200:planes=1"] {
                check("amplify", args, fmt, 12, 0);
            }
            // (their vector code rounds a few pixels differently)
            for args in ["", "0.5", "0.8:planes=1"] {
                check("cas", args, fmt, 1, 1);
            }
            for args in ["", "size=3:mode=gm", "mode=hm", "mode=qm", "mode=cm", "mode=pm", "bypass=1"] {
                check("deflicker", args, fmt, 8, 1);
            }
            for args in [
                "",
                "10:5:W-7:3:2:H-4:W:H",
                "x0=-9:y3=H+20",
                "4:3:W-9:5:0:H-4:W-6:H:sense=destination",
                "x0=in*3:eval=frame",
            ] {
                check("perspective", args, fmt, 3, 0);
            }
        }
        check("epx", "2", Bgra, 1, 0);
        check("epx", "3", Rgba, 1, 0);
        for args in ["0.4", "-0.7:rbal=2", "1.5:bbal=-1"] {
            if !differs_before_8("vibrance") {
                check("vibrance", args, Gbrp, 1, 1);
            }
        }
        // (the partly grey pixels are up to one off)
        for args in ["red:0.3:0.2", "green:0.4", "color=0x406080:similarity=0.2:blend=0.5"] {
            check("colorhold", args, Rgba, 1, 1);
        }
    }

    #[test]
    fn denoiser_keeps_every_frame() {
        for n in [1, 2, 4, 5, 9] {
            assert_eq!(run_ok("atadenoise", "", clip(Gray8, 16, 16, n)).len(), n);
            assert_eq!(run_ok("deflicker", "", clip(Gray8, 16, 16, n)).len(), n);
        }
    }
}
