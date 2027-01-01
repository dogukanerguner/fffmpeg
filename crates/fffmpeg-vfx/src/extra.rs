//! Small pixel-arithmetic and frame-order filters, each bit exact with the reference:
//! `swapuv`, `shuffleplanes`, `shuffleframes`, `tmix`, `lagfun`, `chromashift`,
//! `rgbashift`, `premultiply` (in place), `maskedmerge`, `erosion`, `dilation`,
//! `inflate`, `deflate`, `separatefields`, `weave`, `doubleweave`.
use crate::common::{
    add, add_sig, by_depth, check_frame, check_known, fmts, like, normalize_planes, opt, opt_bool, opt_enum,
    opt_f64_range, opt_i64_range, par_rows, peak, planar, wrap, Sample, VideoFilter, GBR8, GBR_DEEP, YUV10, YUV12,
    YUV8, YUVA10, YUVA12, YUVA8,
};
use fffmpeg_core::{
    rational::rescale_floor, AlphaMode, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat,
    Rational, Registry, Result, VideoFrame,
};
use std::collections::VecDeque;

fn planes_of(f: &VideoFrame) -> usize {
    (f.format.desc().planes as usize).min(f.planes.len())
}

fn dims(f: &VideoFrame, p: usize) -> (usize, usize) {
    (f.format.plane_width(p, f.width), f.format.plane_height(p, f.height))
}

// ---------------------------------------------------------------------------------------
// swapuv / shuffleplanes
// ---------------------------------------------------------------------------------------

struct ShufflePlanes {
    map: [usize; 4],
    name: &'static str,
}

impl VideoFilter for ShufflePlanes {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        // a plane that is asked for has to exist: `map3` is 3 unless it is given
        let four = self.name == "shuffleplanes" && self.map.contains(&3);
        let yuv = self.name == "swapuv";
        Some(planar().into_iter().filter(|f| if yuv { f.is_yuv() } else { !four || f.desc().planes == 4 }).collect())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let fmt = input.pix_fmt;
        let n = fmt.desc().planes as usize;
        for p in 0..n {
            let s = self.map[p];
            if s >= n {
                return Err(Error::arg(format!(
                    "{}: Non-existing input plane #{s} mapped to output plane #{p}.",
                    self.name
                )));
            }
            let size = |q: usize| (fmt.plane_width(q, input.width), fmt.plane_height(q, input.height));
            if size(s) != size(p) {
                return Err(Error::arg(format!(
                    "{}: Cannot map input plane #{s} to output plane #{p}: the plane sizes differ",
                    self.name
                )));
            }
        }
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let mut o = frame.clone();
        for p in 0..planes_of(&frame) {
            if self.map[p] != p && self.map[p] < frame.planes.len() {
                o.planes[p] = frame.planes[self.map[p]].clone();
            }
        }
        out.push(o);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// shuffleframes
// ---------------------------------------------------------------------------------------

struct ShuffleFrames {
    map: Vec<i64>,
    group: Vec<VideoFrame>,
}

impl VideoFilter for ShuffleFrames {
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        self.group.push(frame);
        if self.group.len() == self.map.len() {
            let stamps: Vec<(Option<i64>, i64)> = self.group.iter().map(|f| (f.pts, f.duration)).collect();
            for (slot, &src) in self.map.iter().enumerate() {
                if src < 0 {
                    continue;
                }
                let mut f = self.group[src as usize].clone();
                (f.pts, f.duration) = stamps[slot];
                out.push(f);
            }
            self.group.clear();
        }
        Ok(())
    }
}

fn make_shuffleframes(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("shuffleframes", o, &["mapping"])?;
    let spec = opt(o, &["mapping"]).unwrap_or("0");
    let map: Vec<i64> = spec
        .split([' ', '|'])
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<i64>().map_err(|_| Error::arg(format!("shuffleframes: invalid mapping '{spec}'"))))
        .collect::<Result<_>>()?;
    let n = map.len() as i64;
    if map.is_empty() || map.iter().any(|v| *v < -1 || *v >= n) {
        return Err(Error::arg(format!("shuffleframes: No mapping for {spec} frame or index out of range")));
    }
    Ok(wrap(ShuffleFrames { map, group: Vec::new() }))
}

// ---------------------------------------------------------------------------------------
// tmix
// ---------------------------------------------------------------------------------------

struct TMix {
    frames: usize,
    weights: Vec<f32>,
    scale: f32,
    planes: i64,
    queue: VecDeque<VideoFrame>,
}

fn make_tmix(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("tmix", o, &["frames", "weights", "scale", "planes"])?;
    let frames = opt_i64_range(o, &["frames"], 3, 1, 1024)? as usize;
    let spec = opt(o, &["weights"]).unwrap_or("1 1 1");
    let mut weights: Vec<f32> = spec
        .split([' ', '|'])
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f32>().map_err(|_| Error::arg(format!("tmix: invalid weights '{spec}'"))))
        .collect::<Result<_>>()?;
    if weights.is_empty() {
        return Err(Error::arg("tmix: no weights given"));
    }
    let last = *weights.last().unwrap_or(&1.0);
    weights.resize(frames, last);
    let scale = opt_f64_range(o, &["scale"], 0.0, 0.0, 32767.0)? as f32;
    let sum: f32 = weights.iter().sum();
    let scale = if scale != 0.0 {
        scale
    } else if sum != 0.0 {
        1.0 / sum
    } else {
        1.0
    };
    let planes = opt_i64_range(o, &["planes"], 15, 0, 15)?;
    Ok(wrap(TMix { frames, weights, scale, planes, queue: VecDeque::new() }))
}

impl VideoFilter for TMix {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self
            .queue
            .front()
            .is_some_and(|q| q.format != frame.format || q.width != frame.width || q.height != frame.height)
        {
            self.queue.clear();
        }
        // The window starts filled with the first frame.
        while self.queue.len() + 1 < self.frames {
            self.queue.push_back(frame.clone());
        }
        self.queue.push_back(frame);
        while self.queue.len() > self.frames {
            self.queue.pop_front();
        }
        let newest = &self.queue[self.queue.len() - 1];
        let mut o = newest.clone();
        for p in 0..planes_of(newest) {
            if self.planes & (1 << p) == 0 {
                // Planes that are not mixed come from the oldest frame of the window.
                o.planes[p] = self.queue[0].planes[p].clone();
                continue;
            }
            let (w, h) = dims(newest, p);
            let (queue, weights, scale) = (&self.queue, &self.weights, self.scale);
            let w0 = weights[0];
            let average =
                w0 > 0.0 && weights.iter().all(|w| *w == w0) && (scale * w0 * weights.len() as f32 - 1.0).abs() < 1e-6;
            let max = peak(newest.format) as f32;
            by_depth!(newest.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                let row = &mut T::row_mut(row)[..w];
                let mut acc = vec![0f32; w];
                for (f, &wt) in queue.iter().zip(weights.iter()) {
                    for (a, s) in acc.iter_mut().zip(T::line(&f.planes[p], y, w)) {
                        *a += s.get() as f32 * wt;
                    }
                }
                if average {
                    // A plain average is done in integers, halves rounding up.
                    let n = queue.len() as f32;
                    for (d, a) in row.iter_mut().zip(&acc) {
                        *d = T::put(((a / w0 + (queue.len() / 2) as f32) / n).floor().clamp(0.0, max) as i32);
                    }
                } else {
                    for (d, a) in row.iter_mut().zip(&acc) {
                        *d = T::put((a * scale).round_ties_even().clamp(0.0, max) as i32);
                    }
                }
            }));
        }
        out.push(o);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// lagfun
// ---------------------------------------------------------------------------------------

struct LagFun {
    decay: f32,
    planes: i64,
    state: Vec<Vec<f32>>,
    shape: (PixelFormat, usize, usize),
}

impl VideoFilter for LagFun {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let shape = (frame.format, frame.width, frame.height);
        let n = planes_of(&frame);
        if self.shape != shape || self.state.len() != n {
            self.shape = shape;
            self.state = (0..n)
                .map(|p| {
                    let (w, h) = dims(&frame, p);
                    let pl = &frame.planes[p];
                    by_depth!(frame.format, T => (0..h).flat_map(|y| T::line(pl, y, w)).map(|v| v.get() as f32).collect())
                })
                .collect();
            out.push(frame);
            return Ok(());
        }
        let mut o = frame;
        for p in 0..n {
            if self.planes & (1 << p) == 0 {
                continue;
            }
            let (w, h) = dims(&o, p);
            let decay = self.decay;
            let stride = o.planes[p].stride;
            let max = peak(o.format) as f32;
            by_depth!(o.format, T => for (y, st) in self.state[p].chunks_mut(w.max(1)).take(h).enumerate() {
                let row = &mut T::row_mut(&mut o.planes[p].data[y * stride..])[..w];
                for (d, s) in row.iter_mut().zip(st.iter_mut()) {
                    let v = (d.get() as f32).max(*s * decay);
                    *s = v;
                    *d = T::put(v.round_ties_even().clamp(0.0, max) as i32);
                }
            })
        }
        out.push(o);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// chromashift / rgbashift
// ---------------------------------------------------------------------------------------

struct PlaneShift {
    /// `(horizontal, vertical)` per plane index.
    shift: [(i64, i64); 4],
    wrap: bool,
    formats: Vec<PixelFormat>,
}

impl VideoFilter for PlaneShift {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(self.formats.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let mut o = frame.clone();
        for p in 0..planes_of(&frame) {
            let (sh, sv) = self.shift[p];
            if sh == 0 && sv == 0 {
                continue;
            }
            let (w, h) = dims(&frame, p);
            let (wi, hi) = (w as i64, h as i64);
            let wrap = self.wrap;
            let edge = move |v: i64, n: i64| if wrap { v.rem_euclid(n) } else { v.clamp(0, n - 1) } as usize;
            let src = &frame.planes[p];
            by_depth!(frame.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                let s = T::line(src, edge(y as i64 - sv, hi), w);
                for (x, d) in T::row_mut(row)[..w].iter_mut().enumerate() {
                    *d = s[edge(x as i64 - sh, wi)];
                }
            }));
        }
        out.push(o);
        Ok(())
    }
}

fn make_chromashift(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("chromashift", o, &["cbh", "cbv", "crh", "crv", "edge"])?;
    let g = |k: &str| opt_i64_range(o, &[k], 0, -255, 255);
    Ok(wrap(PlaneShift {
        shift: [(0, 0), (g("cbh")?, g("cbv")?), (g("crh")?, g("crv")?), (0, 0)],
        wrap: opt_enum(o, &["edge"], &[("smear", 0), ("wrap", 1)], 0)? == 1,
        formats: fmts(&[YUV8, YUVA8, YUV10, YUV12, YUVA10, YUVA12]),
    }))
}

fn make_rgbashift(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("rgbashift", o, &["rh", "rv", "gh", "gv", "bh", "bv", "ah", "av", "edge"])?;
    let g = |k: &str| opt_i64_range(o, &[k], 0, -255, 255);
    // Planes are G, B, R, A.
    Ok(wrap(PlaneShift {
        shift: [(g("gh")?, g("gv")?), (g("bh")?, g("bv")?), (g("rh")?, g("rv")?), (g("ah")?, g("av")?)],
        wrap: opt_enum(o, &["edge"], &[("smear", 0), ("wrap", 1)], 0)? == 1,
        formats: fmts(&[GBR8, GBR_DEEP]),
    }))
}

// ---------------------------------------------------------------------------------------
// premultiply and unpremultiply (in place)
// ---------------------------------------------------------------------------------------

/// Multiplies the colours by the alpha plane, or divides them by it. As in ffmpeg the picture
/// knows which of both it is, and is brought into the state that the filter starts from first.
struct Premultiply {
    planes: i64,
    divide: bool,
}

/// What the samples of plane `p` are measured from: black for luma, the centre for chroma.
fn alpha_origin(frame: &VideoFrame, p: usize) -> i32 {
    let depth = frame.format.desc().depth as u32;
    match p {
        _ if frame.format.is_rgb() => 0,
        0 if frame.color.is_full() => 0,
        0 => 16 << (depth - 8),
        _ => 1 << (depth - 1),
    }
}

fn multiply_by_alpha(frame: &mut VideoFrame, planes: i64) {
    let depth = frame.format.desc().depth as u32;
    let (half, max) = (1 << (depth - 1), peak(frame.format));
    let (w, h) = (frame.width, frame.height);
    let alpha = frame.planes[3].clone();
    for p in (0..3).filter(|p| planes & (1 << p) != 0) {
        let offset = alpha_origin(frame, p);
        // Chroma is scaled without rounding.
        let round = if offset == half { 0 } else { half };
        by_depth!(frame.format, T => par_rows(&mut frame.planes[p], h, |y, row| {
            for (d, al) in T::row_mut(row)[..w].iter_mut().zip(T::line(&alpha, y, w)) {
                *d = T::put(((((d.get() - offset) * al.get() + round) >> depth) + offset).clamp(0, max));
            }
        }));
    }
    frame.alpha = AlphaMode::Premultiplied;
}

fn divide_by_alpha(frame: &mut VideoFrame, planes: i64) {
    let depth = frame.format.desc().depth as u32;
    let max = peak(frame.format);
    let (w, h) = (frame.width, frame.height);
    let alpha = frame.planes[3].clone();
    for p in (0..3).filter(|p| planes & (1 << p) != 0) {
        let offset = alpha_origin(frame, p);
        let chroma = p > 0 && !frame.format.is_rgb();
        by_depth!(frame.format, T => par_rows(&mut frame.planes[p], h, |y, row| {
            for (d, al) in T::row_mut(row)[..w].iter_mut().zip(T::line(&alpha, y, w)) {
                let a = al.get();
                // (nothing to divide by, and nothing to do)
                if a == 0 || a == max {
                    continue;
                }
                let v = d.get() - offset;
                let v = ((if chroma { v } else { v.max(0) } * max) / a + offset).min(max);
                // (chroma far outside its alpha: with 8 bits ffmpeg lets it wrap around)
                *d = T::put(if depth == 8 { v & 255 } else { v.max(0) });
            }
        }));
    }
    frame.alpha = AlphaMode::Straight;
}

impl VideoFilter for Premultiply {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(vec![
            PixelFormat::Yuva444p,
            PixelFormat::Gbrap,
            PixelFormat::Yuva444p10le,
            PixelFormat::Gbrap10le,
            PixelFormat::Gbrap12le,
        ])
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if planes_of(&frame) < 4 {
            return Err(Error::invalid("premultiply: the input has no alpha plane"));
        }
        match (self.divide, frame.alpha) {
            (true, AlphaMode::Straight) => multiply_by_alpha(&mut frame, 15),
            (false, AlphaMode::Premultiplied) => divide_by_alpha(&mut frame, 15),
            _ => {}
        }
        if self.divide {
            divide_by_alpha(&mut frame, self.planes);
        } else {
            multiply_by_alpha(&mut frame, self.planes);
        }
        out.push(frame);
        Ok(())
    }
}

fn make_alpha_filter(name: &str, divide: bool, o: &Options) -> Result<Box<dyn Filter>> {
    check_known(name, o, &["planes", "inplace"])?;
    if !opt_bool(o, &["inplace"], false)? {
        return Err(Error::unsupported(format!(
            "{name}: only inplace=1 (alpha taken from the same stream) is supported; the two-input form is not"
        )));
    }
    Ok(wrap(Premultiply { planes: opt_i64_range(o, &["planes"], 15, 0, 15)?, divide }))
}

fn make_premultiply(o: &Options) -> Result<Box<dyn Filter>> {
    make_alpha_filter("premultiply", false, o)
}

fn make_unpremultiply(o: &Options) -> Result<Box<dyn Filter>> {
    make_alpha_filter("unpremultiply", true, o)
}

// ---------------------------------------------------------------------------------------
// maskedmerge
// ---------------------------------------------------------------------------------------

/// What a multi-input "masked" filter computes per sample from its inputs `(a, b, c)`.
#[derive(Clone, Copy, PartialEq)]
enum MaskOp {
    /// base, overlay, mask.
    Merge,
    /// source, first, second: whichever is closer to the source.
    Min,
    /// source, first, second: whichever is farther from the source.
    Max,
    /// base, dark, bright with `(undershoot, overshoot)`.
    Clamp(i32, i32),
    /// source, reference: the source where it is within the threshold of the reference.
    Threshold(i32),
}

impl MaskOp {
    #[inline(always)]
    fn apply<T: Sample>(self, a: T, b: T, c: T, depth: u32) -> T {
        let (x, y, z) = (a.get(), b.get(), c.get());
        match self {
            MaskOp::Merge => {
                let max = (1 << depth) - 1;
                T::put(((max - z) * x + z * y + max / 2) / max)
            }
            MaskOp::Min => {
                if (x - y).abs() <= (x - z).abs() {
                    b
                } else {
                    c
                }
            }
            MaskOp::Max => {
                if (x - y).abs() >= (x - z).abs() {
                    b
                } else {
                    c
                }
            }
            MaskOp::Clamp(under, over) => T::put(x.max(y - under).min(z + over).clamp(0, (1 << depth) - 1)),
            MaskOp::Threshold(t) => {
                if (x - y).abs() <= t {
                    a
                } else {
                    b
                }
            }
        }
    }
}

struct MaskedMerge {
    name: &'static str,
    op: MaskOp,
    inputs: usize,
    planes: i64,
    queues: [VecDeque<VideoFrame>; 3],
    eof: [bool; 3],
    format: PixelFormat,
}

impl MaskedMerge {
    fn run(&mut self, out: &mut FilterOutput) {
        let n = self.inputs;
        while self.queues[..n].iter().all(|q| !q.is_empty()) {
            let Some(base) = self.queues[0].pop_front() else { break };
            let Some(second) = self.queues[1].pop_front() else { break };
            let third = if n > 2 { self.queues[2].pop_front() } else { None };
            let third = third.as_ref().unwrap_or(&second);
            let mut o = base.clone();
            let op = self.op;
            for p in 0..planes_of(&base) {
                if self.planes & (1 << p) == 0 {
                    continue;
                }
                let (w, h) = dims(&base, p);
                let (bp, op2, mp) = (&base.planes[p], &second.planes[p], &third.planes[p]);
                let depth = base.format.desc().depth as u32;
                by_depth!(base.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                    let (b, v, m) = (T::line(bp, y, w), T::line(op2, y, w), T::line(mp, y, w));
                    for (x, d) in T::row_mut(row)[..w].iter_mut().enumerate() {
                        *d = op.apply(b[x], v[x], m[x], depth);
                    }
                }));
            }
            out.push((0, Frame::Video(o)));
        }
    }
}

impl Filter for MaskedMerge {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video; self.inputs]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != self.inputs {
            return Err(Error::arg(format!("{}: {} video inputs are required", self.name, self.inputs)));
        }
        let a = &inputs[0];
        for (i, b) in inputs.iter().enumerate().skip(1) {
            if (a.width, a.height) != (b.width, b.height) {
                return Err(Error::arg(format!(
                    "{}: First input link base parameters (size {}x{}) do not match the corresponding {} input link parameters ({}x{})",
                    self.name,
                    a.width,
                    a.height,
                    if i == 1 { "second" } else { "third" },
                    b.width,
                    b.height
                )));
            }
        }
        self.format = a.pix_fmt;
        Ok(vec![a.clone()])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if pad >= self.inputs {
            return Err(Error::arg(format!("{}: no such input", self.name)));
        }
        let mut f = frame.into_video()?;
        check_frame(&f, None)?;
        if f.format != self.format {
            let mut c = fffmpeg_core::pixconv::convert(&f, self.format)?;
            c.copy_props(&f);
            f = c;
        }
        normalize_planes(&mut f);
        if let Some(first) = self.queues.iter().flat_map(|q| q.front()).next() {
            if (first.width, first.height) != (f.width, f.height) {
                return Err(Error::invalid(format!("{}: the inputs must have the same size", self.name)));
            }
        }
        self.queues[pad].push_back(f);
        self.run(out);
        Ok(())
    }
    fn input_eof(&mut self, pad: usize, _out: &mut FilterOutput) -> Result<()> {
        if pad < 3 {
            self.eof[pad] = true;
        }
        Ok(())
    }
    fn flush(&mut self, _out: &mut FilterOutput) -> Result<()> {
        Ok(())
    }
    fn is_done(&self) -> bool {
        (0..self.inputs).any(|i| self.eof[i] && self.queues[i].is_empty())
    }
}

fn masked(name: &'static str, op: MaskOp, inputs: usize, o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(MaskedMerge {
        name,
        op,
        inputs,
        planes: opt_i64_range(o, &["planes"], 15, 0, 15)?,
        queues: Default::default(),
        eof: [false; 3],
        format: PixelFormat::Yuv420p,
    }))
}

fn make_maskedmerge(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("maskedmerge", o, &["planes"])?;
    masked("maskedmerge", MaskOp::Merge, 3, o)
}

fn make_maskedmin(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("maskedmin", o, &["planes"])?;
    masked("maskedmin", MaskOp::Min, 3, o)
}

fn make_maskedmax(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("maskedmax", o, &["planes"])?;
    masked("maskedmax", MaskOp::Max, 3, o)
}

fn make_maskedclamp(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("maskedclamp", o, &["planes", "undershoot", "overshoot"])?;
    let under = opt_i64_range(o, &["undershoot"], 0, 0, 65535)? as i32;
    let over = opt_i64_range(o, &["overshoot"], 0, 0, 65535)? as i32;
    masked("maskedclamp", MaskOp::Clamp(under, over), 3, o)
}

fn make_maskedthreshold(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("maskedthreshold", o, &["planes", "threshold", "mode"])?;
    if opt_enum(o, &["mode"], &[("abs", 0), ("diff", 1)], 0)? != 0 {
        return Err(Error::unsupported("maskedthreshold: mode=diff is not supported"));
    }
    let t = opt_i64_range(o, &["threshold"], 1, 0, 65535)? as i32;
    masked("maskedthreshold", MaskOp::Threshold(t), 2, o)
}

// ---------------------------------------------------------------------------------------
// erosion / dilation / inflate / deflate
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Morph {
    Erosion,
    Dilation,
    Inflate,
    Deflate,
}

struct Neighbor {
    op: Morph,
    threshold: [i32; 4],
    coordinates: u32,
}

/// Top-left, top, top-right, left, right, bottom-left, bottom, bottom-right.
const NEIGHBOURS: [(i64, i64); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];

impl VideoFilter for Neighbor {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let mut o = like(&frame);
        for p in 0..planes_of(&frame) {
            let (w, h) = dims(&frame, p);
            let src = &frame.planes[p];
            let th = self.threshold[p];
            if th == 0 || w == 0 || h == 0 {
                o.planes[p] = src.clone();
                continue;
            }
            let (op, coords) = (self.op, self.coordinates);
            let max = peak(frame.format);
            by_depth!(frame.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                // Rows repeat at the top and bottom, columns mirror at the sides.
                let ry = |dy: i64| (y as i64 + dy).clamp(0, h as i64 - 1) as usize;
                let rows = [ry(-1), y, ry(1)].map(|r| T::line(src, r, w));
                let cx = |x: i64| -> usize {
                    if w == 1 {
                        0
                    } else if x < 0 {
                        1
                    } else if x >= w as i64 {
                        w - 2
                    } else {
                        x as usize
                    }
                };
                for (x, d) in T::row_mut(row)[..w].iter_mut().enumerate() {
                    let cur = rows[1][x].get();
                    let at = |i: usize| -> i32 {
                        let (dy, dx) = NEIGHBOURS[i];
                        rows[(dy + 1) as usize][cx(x as i64 + dx)].get()
                    };
                    let v = match op {
                        Morph::Erosion => {
                            let mut m = cur;
                            for i in (0..8).filter(|i| coords & (1 << i) != 0) {
                                m = m.min(at(i));
                            }
                            m.max(cur - th)
                        }
                        Morph::Dilation => {
                            let mut m = cur;
                            for i in (0..8).filter(|i| coords & (1 << i) != 0) {
                                m = m.max(at(i));
                            }
                            m.min(cur + th)
                        }
                        Morph::Inflate => {
                            let avg = (0..8).map(at).sum::<i32>() >> 3;
                            cur.max(avg).min(cur + th)
                        }
                        Morph::Deflate => {
                            let avg = (0..8).map(at).sum::<i32>() >> 3;
                            cur.min(avg).max(cur - th)
                        }
                    };
                    *d = T::put(v.clamp(0, max));
                }
            }));
        }
        out.push(o);
        Ok(())
    }
}

fn make_neighbor(o: &Options, name: &'static str, op: Morph) -> Result<Box<dyn Filter>> {
    let with_coords = matches!(op, Morph::Erosion | Morph::Dilation);
    let mut known = vec!["threshold0", "threshold1", "threshold2", "threshold3"];
    if with_coords {
        known.push("coordinates");
    }
    check_known(name, o, &known)?;
    let mut threshold = [0i32; 4];
    for (i, t) in threshold.iter_mut().enumerate() {
        *t = opt_i64_range(o, &[&format!("threshold{i}")], 65535, 0, 65535)? as i32;
    }
    let coordinates = if with_coords { opt_i64_range(o, &["coordinates"], 255, 0, 255)? as u32 } else { 255 };
    Ok(wrap(Neighbor { op, threshold, coordinates }))
}

// ---------------------------------------------------------------------------------------
// separatefields / weave / doubleweave
// ---------------------------------------------------------------------------------------

fn half(r: Rational) -> Rational {
    Rational::new(r.num, r.den.saturating_mul(2)).reduced()
}

fn twice(r: Rational) -> Rational {
    Rational::new(r.num.saturating_mul(2), r.den).reduced()
}

/// Every second row of `f` starting at `first`, as a frame of `height` rows.
fn extract_field(f: &VideoFrame, first: usize, height: usize) -> VideoFrame {
    let mut o = VideoFrame::new(f.format, f.width, height);
    o.copy_props(f);
    for p in 0..planes_of(f) {
        let rb = f.format.plane_row_bytes(p, f.width);
        let oh = f.format.plane_height(p, height);
        let ih = f.format.plane_height(p, f.height);
        let (sp, dp) = (&f.planes[p], &mut o.planes[p]);
        for y in 0..oh {
            let sy = (2 * y + first).min(ih.saturating_sub(1));
            dp.data[y * dp.stride..y * dp.stride + rb].copy_from_slice(&sp.data[sy * sp.stride..sy * sp.stride + rb]);
        }
    }
    o
}

struct SeparateFields {
    in_tb: Rational,
    /// The second field of the last frame waits for the next one: it is shown half way.
    held: Option<VideoFrame>,
    /// Times of the last two frames.
    times: [Option<i64>; 2],
}

impl VideoFilter for SeparateFields {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let fmt = input.pix_fmt;
        if input.height % (2usize << fmt.desc().log2_ch) != 0 {
            return Err(Error::arg("separatefields: height must be a multiple of two chroma rows"));
        }
        self.in_tb = input.time_base;
        let mut o = input.clone();
        o.height = input.height / 2;
        o.time_base = half(input.time_base);
        o.frame_rate = twice(input.frame_rate);
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        // Frames carry no field order: like the reference with unflagged (progressive)
        // input, the bottom field comes first.
        let tb = half(frame.time_base);
        if let Some(mut f) = self.held.take() {
            f.pts = self.times[1].zip(frame.pts).map(|(a, b)| a.saturating_add(b));
            out.push(f);
        }
        self.times = [self.times[1], frame.pts];
        for first in [1usize, 0] {
            let mut f = extract_field(&frame, first, frame.height / 2);
            f.time_base = tb;
            f.pts = frame.pts.map(|p| p.saturating_mul(2));
            f.duration = if frame.duration > 0 { frame.duration } else { 1 };
            if first == 1 {
                out.push(f);
            } else {
                self.held = Some(f);
            }
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        if let Some(mut f) = self.held.take() {
            // no next frame: as far away as the one before
            let step = match self.times {
                [Some(a), Some(b)] if b > a => b - a,
                _ => f.duration,
            };
            f.pts = f.pts.map(|p| p.saturating_add(step));
            out.push(f);
        }
        Ok(())
    }
}

struct Weave {
    bottom_first: bool,
    double: bool,
    prev: Option<VideoFrame>,
    count: u64,
}

impl Weave {
    fn join(&self, a: &VideoFrame, b: &VideoFrame) -> VideoFrame {
        // `a` is the earlier frame; with first_field=top it supplies the even rows. In
        // double mode the parity of a frame alternates with its index.
        let a_parity = usize::from(self.bottom_first) ^ if self.double { (self.count & 1) as usize } else { 0 };
        let mut o = VideoFrame::new(a.format, a.width, a.height * 2);
        o.copy_props(a);
        for p in 0..planes_of(a) {
            let rb = a.format.plane_row_bytes(p, a.width);
            let ih = a.format.plane_height(p, a.height);
            let dp = &mut o.planes[p];
            for (src, parity) in [(a, a_parity), (b, a_parity ^ 1)] {
                let sp = &src.planes[p];
                for y in 0..ih {
                    let dy = 2 * y + parity;
                    if (dy + 1) * dp.stride <= dp.data.len() + (dp.stride - rb) {
                        dp.data[dy * dp.stride..dy * dp.stride + rb]
                            .copy_from_slice(&sp.data[y * sp.stride..y * sp.stride + rb]);
                    }
                }
            }
        }
        o
    }
}

impl VideoFilter for Weave {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let mut o = input.clone();
        o.height = input.height * 2;
        if !self.double {
            o.time_base = twice(input.time_base);
            o.frame_rate = half(input.frame_rate);
        }
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let Some(prev) = self.prev.take() else {
            self.prev = Some(frame);
            return Ok(());
        };
        if prev.format != frame.format || prev.width != frame.width || prev.height != frame.height {
            self.prev = Some(frame);
            return Ok(());
        }
        let mut o = self.join(&prev, &frame);
        if self.double {
            o.pts = prev.pts;
            self.prev = Some(frame);
        } else {
            o.time_base = twice(prev.time_base);
            // the time is that of the second field
            o.pts = frame.pts.map(|p| rescale_floor(p, frame.time_base, o.time_base));
        }
        self.count += 1;
        out.push(o);
        Ok(())
    }
}

fn make_weave(o: &Options, name: &'static str, double: bool) -> Result<Box<dyn Filter>> {
    check_known(name, o, &["first_field"])?;
    let bottom_first = opt_enum(o, &["first_field"], &[("top", 0), ("t", 0), ("bottom", 1), ("b", 1)], 0)? == 1;
    Ok(wrap(Weave { bottom_first, double, prev: None, count: 0 }))
}

// ---------------------------------------------------------------------------------------
// interlace
// ---------------------------------------------------------------------------------------

struct Interlace {
    bff: bool,
    lowpass: bool,
    first: Option<VideoFrame>,
}

impl VideoFilter for Interlace {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let mut o = input.clone();
        o.time_base = twice(input.time_base);
        o.frame_rate = half(input.frame_rate);
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let Some(first) = self.first.take() else {
            self.first = Some(frame);
            return Ok(());
        };
        if first.format != frame.format || first.width != frame.width || first.height != frame.height {
            self.first = Some(frame);
            return Ok(());
        }
        let mut o = like(&first);
        o.time_base = twice(first.time_base);
        o.pts = first.pts.map(|p| p / 2);
        o.duration = 1;
        let (bff, lowpass) = (self.bff, self.lowpass);
        for p in 0..planes_of(&first) {
            let (w, h) = dims(&first, p);
            let (a, b) = (&first.planes[p], &frame.planes[p]);
            by_depth!(first.format, T => par_rows(&mut o.planes[p], h, |y, row| {
                let row = &mut T::row_mut(row)[..w];
                // Even rows come from the first frame (odd ones with scan=bff).
                let src = if (y & 1 == 0) != bff { a } else { b };
                let line = |r: usize| T::line(src, r, w);
                let cur = line(y);
                if !lowpass {
                    row.copy_from_slice(cur);
                    return;
                }
                // Vertical [1 2 1] filter; the first and the last line of each field
                // have no neighbour on that side and use themselves.
                let above = line(if y >= 2 { y - 1 } else { y });
                let below = line(if y + 2 < h { y + 1 } else { y });
                for x in 0..w {
                    row[x] = T::put((above[x].get() + 2 * cur[x].get() + below[x].get() + 1) >> 2);
                }
            }));
        }
        out.push(o);
        Ok(())
    }
}

fn make_interlace(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("interlace", o, &["scan", "lowpass"])?;
    let bff = opt_enum(o, &["scan"], &[("tff", 0), ("bff", 1)], 0)? == 1;
    let lowpass = match opt_enum(o, &["lowpass"], &[("off", 0), ("linear", 1), ("complex", 2)], 1) {
        Ok(v) => v,
        Err(e) => match opt(o, &["lowpass"]).map(str::trim) {
            Some("0") => 0,
            Some("1") => 1,
            Some("2") => 2,
            _ => return Err(e),
        },
    };
    if lowpass == 2 {
        return Err(Error::unsupported("interlace: lowpass=complex is not supported (use linear or off)"));
    }
    Ok(wrap(Interlace { bff, lowpass: lowpass == 1, first: None }))
}

// ---------------------------------------------------------------------------------------
// mpdecimate
// ---------------------------------------------------------------------------------------

struct MpDecimate {
    hi: i64,
    lo: i64,
    frac: f32,
    max_drop: i64,
    /// Positive: frames dropped in a row; negative: frames kept since the last drop.
    drop_count: i64,
    reference: Option<VideoFrame>,
}

impl MpDecimate {
    /// Does plane `p` differ noticeably? 8x8 blocks on a 4 sample grid; the leftmost
    /// eight columns are not looked at (as in the reference).
    fn plane_differs(&self, a: &VideoFrame, b: &VideoFrame, p: usize) -> bool {
        let (w, h) = dims(a, p);
        if w < 16 || h < 8 {
            return false;
        }
        let limit = ((w / 16) * (h / 16)) as f32 * self.frac;
        let (pa, pb) = (&a.planes[p], &b.planes[p]);
        let rows: Vec<usize> = (0..h - 7).step_by(4).collect();
        // (any block over `hi`, number of blocks over `lo`) per row of blocks.
        let per_row: Vec<(bool, u32)> = {
            use rayon::prelude::*;
            rows.par_iter()
                .map(|&y| {
                    let (mut over, mut count) = (false, 0u32);
                    let mut x = 8;
                    while x + 7 < w {
                        let mut sad = 0i64;
                        for yy in y..y + 8 {
                            let ra = &pa.data[yy * pa.stride + x..yy * pa.stride + x + 8];
                            let rb = &pb.data[yy * pb.stride + x..yy * pb.stride + x + 8];
                            sad += ra.iter().zip(rb).map(|(u, v)| u.abs_diff(*v) as i64).sum::<i64>();
                        }
                        if sad > self.hi {
                            over = true;
                        }
                        if sad > self.lo {
                            count += 1;
                        }
                        x += 4;
                    }
                    (over, count)
                })
                .collect()
        };
        per_row.iter().any(|r| r.0) || per_row.iter().map(|r| r.1).sum::<u32>() as f32 > limit
    }

    fn should_drop(&self, frame: &VideoFrame) -> bool {
        let Some(r) = &self.reference else { return false };
        if r.format != frame.format || r.width != frame.width || r.height != frame.height {
            return false;
        }
        if self.max_drop > 0 && self.drop_count >= self.max_drop {
            return false;
        }
        if self.max_drop < 0 && self.drop_count - 1 > self.max_drop {
            return false;
        }
        let planes = planes_of(frame).min(if frame.format.desc().planes >= 3 { 3 } else { 1 });
        !(0..planes).any(|p| self.plane_differs(r, frame, p))
    }
}

impl VideoFilter for MpDecimate {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[YUV8, YUVA8, &[PixelFormat::Gray8, PixelFormat::Gbrp]]))
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.should_drop(&frame) {
            self.drop_count = (self.drop_count + 1).max(1);
        } else {
            self.drop_count = (self.drop_count - 1).min(-1);
            self.reference = Some(frame.clone());
            out.push(frame);
        }
        Ok(())
    }
}

fn make_mpdecimate(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("mpdecimate", o, &["max", "keep", "hi", "lo", "frac"])?;
    if opt_i64_range(o, &["keep"], 0, 0, i32::MAX as i64)? != 0 {
        return Err(Error::unsupported("mpdecimate: keep is not supported"));
    }
    Ok(wrap(MpDecimate {
        hi: opt_i64_range(o, &["hi"], 64 * 12, i32::MIN as i64, i32::MAX as i64)?,
        lo: opt_i64_range(o, &["lo"], 64 * 5, i32::MIN as i64, i32::MAX as i64)?,
        frac: opt_f64_range(o, &["frac"], 0.33, 0.0, 1.0)? as f32,
        max_drop: opt_i64_range(o, &["max"], 0, i32::MIN as i64, i32::MAX as i64)?,
        drop_count: 0,
        reference: None,
    }))
}

pub fn register(reg: &mut Registry) {
    add(reg, "mpdecimate", "Remove near-duplicate frames.", &["max", "hi", "lo", "frac"], make_mpdecimate);
    add(reg, "interlace", "Convert progressive video into interlaced.", &["scan", "lowpass"], make_interlace);
    add(reg, "swapuv", "Swap U and V components.", &[], |o| {
        check_known("swapuv", o, &[])?;
        Ok(wrap(ShufflePlanes { map: [0, 2, 1, 3], name: "swapuv" }))
    });
    add(reg, "shuffleplanes", "Shuffle video planes.", &["map0", "map1", "map2", "map3"], |o| {
        check_known("shuffleplanes", o, &["map0", "map1", "map2", "map3"])?;
        let mut map = [0usize, 1, 2, 3];
        for (i, m) in map.iter_mut().enumerate() {
            *m = opt_i64_range(o, &[&format!("map{i}")], i as i64, 0, 3)? as usize;
        }
        Ok(wrap(ShufflePlanes { map, name: "shuffleplanes" }))
    });
    add(reg, "shuffleframes", "Shuffle video frames.", &["mapping"], make_shuffleframes);
    add(reg, "tmix", "Mix successive video frames.", &["frames", "weights", "scale", "planes"], make_tmix);
    add(reg, "lagfun", "Slowly update darker pixels.", &["decay", "planes"], |o| {
        check_known("lagfun", o, &["decay", "planes"])?;
        Ok(wrap(LagFun {
            decay: opt_f64_range(o, &["decay"], 0.95, 0.0, 1.0)? as f32,
            planes: opt_i64_range(o, &["planes"], 15, 0, 15)?,
            state: Vec::new(),
            shape: (PixelFormat::Gray8, 0, 0),
        }))
    });
    add(reg, "chromashift", "Shift chroma.", &["cbh", "cbv", "crh", "crv", "edge"], make_chromashift);
    add(reg, "rgbashift", "Shift RGBA.", &["rh", "rv", "gh", "gv", "bh", "bv", "ah", "av", "edge"], make_rgbashift);
    add(
        reg,
        "premultiply",
        "PreMultiply first stream with its own alpha (inplace=1).",
        &["planes", "inplace"],
        make_premultiply,
    );
    add(
        reg,
        "unpremultiply",
        "UnPreMultiply first stream with its own alpha (inplace=1).",
        &["planes", "inplace"],
        make_unpremultiply,
    );
    add_sig(
        reg,
        "maskedmerge",
        "Merge first stream with second stream using third stream as mask.",
        &["planes"],
        "VVV->V",
        make_maskedmerge,
    );
    add_sig(
        reg,
        "maskedmin",
        "Apply filtering with minimum difference of two streams.",
        &["planes"],
        "VVV->V",
        make_maskedmin,
    );
    add_sig(
        reg,
        "maskedmax",
        "Apply filtering with maximum difference of two streams.",
        &["planes"],
        "VVV->V",
        make_maskedmax,
    );
    add_sig(
        reg,
        "maskedclamp",
        "Clamp first stream with second stream and third stream.",
        &["undershoot", "overshoot", "planes"],
        "VVV->V",
        make_maskedclamp,
    );
    add_sig(
        reg,
        "maskedthreshold",
        "Pick pixels comparing absolute difference of two streams with threshold.",
        &["threshold", "planes"],
        "VV->V",
        make_maskedthreshold,
    );
    add(reg, "erosion", "Apply erosion effect.", &["coordinates"], |o| make_neighbor(o, "erosion", Morph::Erosion));
    add(reg, "dilation", "Apply dilation effect.", &["coordinates"], |o| make_neighbor(o, "dilation", Morph::Dilation));
    add(reg, "inflate", "Apply inflate effect.", &[], |o| make_neighbor(o, "inflate", Morph::Inflate));
    add(reg, "deflate", "Apply deflate effect.", &[], |o| make_neighbor(o, "deflate", Morph::Deflate));
    add(reg, "separatefields", "Split input video frames into fields.", &[], |o| {
        check_known("separatefields", o, &[])?;
        Ok(wrap(SeparateFields { in_tb: Rational::new(1, 25), held: None, times: [None; 2] }))
    });
    add(reg, "weave", "Weave input video fields into frames.", &["first_field"], |o| make_weave(o, "weave", false));
    add(reg, "doubleweave", "Weave input video fields into double number of frames.", &["first_field"], |o| {
        make_weave(o, "doubleweave", true)
    });
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::{PixelFormat, VideoFrame};

    fn exact(name: &str, args: &str, fmt: PixelFormat) {
        let frames = clip(fmt, 46, 34, 7);
        let vf = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
        if let Some(db) = compare_with_ffmpeg(name, args, &vf, &frames) {
            assert!(db.is_infinite(), "{vf} on {fmt}: {db:.2} dB against ffmpeg, expected identical output");
        }
    }

    #[test]
    fn plane_and_frame_order_match_ffmpeg() {
        exact("swapuv", "", PixelFormat::Yuv420p);
        exact("shuffleplanes", "0:2:1", PixelFormat::Yuva444p);
        exact("shuffleplanes", "map0=1:map1=0", PixelFormat::Gbrap);
        exact("shuffleframes", "0 2 1", PixelFormat::Yuv420p);
        exact("shuffleframes", "2 -1 0 1", PixelFormat::Yuv420p);
        assert!(registry().make_filter("shuffleframes", "0 5").is_err());
        assert!(run("shuffleplanes", "0:0:0", clip(PixelFormat::Yuv420p, 16, 16, 1)).is_err());
    }

    #[test]
    fn temporal_mixers_match_ffmpeg() {
        exact("tmix", "", PixelFormat::Yuv420p);
        exact("tmix", "frames=2", PixelFormat::Gray8);
        exact("tmix", "frames=4:weights=1 -1 2 1", PixelFormat::Yuv444p);
        exact("tmix", "frames=3:weights=0.5 0.25 1:scale=0.4:planes=1", PixelFormat::Yuv420p);
        exact("tmix", "frames=5:weights=1 2", PixelFormat::Gbrp);
        exact("tmix", "frames=2:weights=1 1:scale=0.25", PixelFormat::Gray8);
        exact("tmix", "frames=2:weights=2 2", PixelFormat::Gray8);
        exact("tmix", "frames=4", PixelFormat::Gray8);
        exact("tmix", "frames=2:weights=1 3", PixelFormat::Gray8);
        exact("lagfun", "", PixelFormat::Yuv420p);
        exact("lagfun", "decay=0.5:planes=5", PixelFormat::Gbrp);
    }

    #[test]
    fn shifts_match_ffmpeg() {
        exact("chromashift", "cbh=2:crv=-1", PixelFormat::Yuv420p);
        exact("chromashift", "cbh=-60:cbv=3:crh=5:crv=40:edge=wrap", PixelFormat::Yuv444p);
        exact("rgbashift", "rh=1:gv=1:bh=-2:edge=wrap", PixelFormat::Gbrp);
        exact("rgbashift", "rh=-3:rv=2:gh=50:av=3", PixelFormat::Gbrap);
    }

    #[test]
    fn morphology_matches_ffmpeg() {
        for name in ["erosion", "dilation", "inflate", "deflate"] {
            exact(name, "", PixelFormat::Yuv420p);
            exact(name, "threshold0=20:threshold1=0:threshold2=3", PixelFormat::Yuv444p);
        }
        exact("erosion", "coordinates=1", PixelFormat::Gray8);
        exact("dilation", "coordinates=66", PixelFormat::Gbrp);
        exact("erosion", "coordinates=160:threshold0=9", PixelFormat::Yuv420p);
    }

    #[test]
    fn premultiply_matches_ffmpeg() {
        if !differs_before_8("premultiply") {
            exact("premultiply", "inplace=1", PixelFormat::Gbrap);
            exact("premultiply", "inplace=1", PixelFormat::Yuva444p);
            // (deeper formats, and pictures without a mark: tests/compat/corpus-r6.txt)
            let formats = [PixelFormat::Gbrap, PixelFormat::Yuva444p];
            // (not measured against older versions)
            for format in formats.into_iter().filter(|_| !ffmpeg_older_than(8, 1)) {
                let frames = clip(format, 46, 34, 7);
                let once = run_ok("premultiply", "inplace=1", frames.clone());
                for args in ["inplace=1", "inplace=1:planes=5"] {
                    let vf = format!("premultiply=inplace=1,unpremultiply={args}");
                    let Some(theirs) = ffmpeg_vf(&vf, &frames) else { continue };
                    let ours = run_ok("unpremultiply", args, once.clone());
                    assert!(min_psnr(&ours, &theirs).is_infinite(), "{vf} on {format}");
                }
            }
        }
        assert!(registry().make_filter("premultiply", "").is_err());
        assert!(registry().make_filter("unpremultiply", "").is_err());
    }

    #[test]
    fn maskedmerge_formula() {
        let base = pattern(PixelFormat::Yuv420p, 32, 16, 0);
        let over = pattern(PixelFormat::Yuv420p, 32, 16, 3);
        let mask = pattern(PixelFormat::Yuv420p, 32, 16, 5);
        let mut h = Harness::new("maskedmerge", "", &[&base, &over, &mask]).unwrap();
        let mut out = h.push(0, base.clone()).unwrap();
        out.extend(h.push(1, over.clone()).unwrap());
        out.extend(h.push(2, mask.clone()).unwrap());
        assert_eq!(out.len(), 1);
        for p in 0..3 {
            for (i, v) in out[0].planes[p].data.iter().enumerate() {
                let (b, o, m) =
                    (base.planes[p].data[i] as u32, over.planes[p].data[i] as u32, mask.planes[p].data[i] as u32);
                assert_eq!(*v as u32, ((255 - m) * b + m * o + 127) / 255);
            }
        }
    }

    #[test]
    fn masked_family() {
        use super::MaskOp;
        // Checked against ffmpeg: ties go to the first candidate, the clamp applies the
        // lower bound first, the threshold is inclusive.
        assert_eq!(MaskOp::Min.apply(100, 103, 97, 8), 103);
        assert_eq!(MaskOp::Min.apply(100, 104, 97, 8), 97);
        assert_eq!(MaskOp::Max.apply(100, 103, 97, 8), 103);
        assert_eq!(MaskOp::Max.apply(100, 102, 97, 8), 97);
        assert_eq!(MaskOp::Clamp(0, 0).apply(100, 110, 105, 8), 105);
        assert_eq!(MaskOp::Clamp(3, 2).apply(100, 110, 120, 8), 107);
        assert_eq!(MaskOp::Clamp(3, 2).apply(130, 110, 120, 8), 122);
        assert_eq!(MaskOp::Threshold(3).apply(100, 103, 0, 8), 100);
        assert_eq!(MaskOp::Threshold(3).apply(100, 104, 0, 8), 104);
        let a = pattern(PixelFormat::Yuv420p, 32, 16, 0);
        let b = pattern(PixelFormat::Yuv420p, 32, 16, 3);
        let mut h = Harness::new("maskedthreshold", "threshold=300", &[&a, &b]).unwrap();
        let mut out = h.push(0, a.clone()).unwrap();
        out.extend(h.push(1, b.clone()).unwrap());
        assert_eq!(out.len(), 1);
        assert!(same_pixels(&out[0], &a));
        assert!(registry().make_filter("maskedthreshold", "mode=diff").is_err());
        assert!(registry().make_filter("maskedmin", "").is_ok());
    }

    fn fields(name: &str, args: &str, out_h: usize) {
        let frames = clip(PixelFormat::Yuv420p, 32, 24, 6);
        let vf = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
        let Some(theirs) = ffmpeg_vf_ex(&vf, &frames, PixelFormat::Yuv420p, 32, out_h, &[]) else { return };
        let ours: Vec<VideoFrame> = run_ok(name, args, frames);
        assert_eq!(ours.len(), theirs.len(), "{vf}");
        for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
            assert!(same_pixels(a, b), "{vf}: frame {i} differs");
        }
    }

    #[test]
    fn field_filters_match_ffmpeg() {
        fields("separatefields", "", 12);
        fields("weave", "", 48);
        fields("weave", "first_field=bottom", 48);
        fields("doubleweave", "", 48);
        fields("doubleweave", "first_field=b", 48);
        fields("interlace", "", 24);
        fields("interlace", "lowpass=off", 24);
        fields("interlace", "scan=bff:lowpass=linear", 24);
        assert!(registry().make_filter("interlace", "lowpass=complex").is_err());
        let out = run_ok("separatefields", "", clip(PixelFormat::Yuv420p, 32, 24, 3));
        assert_eq!(out.iter().map(|f| f.pts.unwrap()).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!((out[0].time_base.num, out[0].time_base.den), (1, 50));
        let out = run_ok("weave", "", clip(PixelFormat::Yuv420p, 32, 24, 4));
        assert_eq!(out.iter().map(|f| f.pts.unwrap()).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!((out[0].time_base.num, out[0].time_base.den), (2, 25));
    }
    fn luma(vals: &[u8]) -> Vec<VideoFrame> {
        vals.iter()
            .enumerate()
            .map(|(i, v)| {
                let mut f = solid(PixelFormat::Yuv420p, 256, 256, &[*v, 128, 128]);
                f.pts = Some(i as i64);
                f
            })
            .collect()
    }

    fn kept(args: &str, frames: Vec<VideoFrame>) -> Vec<i64> {
        run_ok("mpdecimate", args, frames).iter().map(|f| f.pts.unwrap()).collect()
    }

    #[test]
    fn mpdecimate_decisions() {
        // All of these sequences were run through ffmpeg; the kept frames are its.
        assert_eq!(kept("", luma(&[100; 4])), vec![0]);
        assert_eq!(kept("", luma(&[100, 104, 108, 112, 116])), vec![0, 2, 4], "compares with the last kept frame");
        assert_eq!(kept("", luma(&[100, 105])), vec![0]);
        assert_eq!(kept("", luma(&[100, 106])), vec![0, 1]);
        assert_eq!(kept("max=2", luma(&[100; 10])), vec![0, 3, 6, 9]);
        assert_eq!(kept("max=-2", luma(&[100; 10])), vec![0, 2, 4, 6, 8]);
        assert_eq!(kept("max=-3", luma(&[100; 10])), vec![0, 1, 3, 4, 6, 7, 9]);
        let seq = [100, 100, 100, 130, 100, 100, 100, 100, 130, 131];
        assert_eq!(kept("max=2", luma(&seq)), vec![0, 3, 4, 7, 8]);
        assert_eq!(kept("max=-2", luma(&seq)), vec![0, 2, 3, 4, 6, 8]);
        assert_eq!(kept("frac=1", luma(&seq)), vec![0, 3, 4, 8]);
        // One 8x8 block: 12 levels are tolerated, 13 are not; the first 8 columns are blind.
        let block = |x0: usize, d: u8| {
            let mut v = luma(&[100, 100]);
            for y in 64..72 {
                for x in x0..x0 + 8 {
                    v[1].planes[0].data[y * 256 + x] = 100 + d;
                }
            }
            v
        };
        assert_eq!(kept("", block(64, 12)), vec![0]);
        assert_eq!(kept("", block(64, 13)), vec![0, 1]);
        assert_eq!(kept("", block(68, 24)), vec![0, 1]);
        assert_eq!(kept("", block(0, 104)), vec![0]);
    }

    #[test]
    fn mpdecimate_matches_ffmpeg_on_noise() {
        // Frames repeated with small and large perturbations.
        let base = clip(PixelFormat::Yuv420p, 96, 64, 3);
        let mut frames = Vec::new();
        for (i, k) in [0usize, 0, 1, 1, 1, 2, 0, 0, 2, 2].iter().enumerate() {
            let mut f = base[*k].clone();
            if i % 3 == 1 {
                for v in f.planes[0].data.iter_mut().step_by(7) {
                    *v = v.saturating_add(3);
                }
            }
            f.pts = Some(i as i64);
            frames.push(f);
        }
        let Some(theirs) = ffmpeg_vf("mpdecimate", &frames) else { return };
        let ours = run_ok("mpdecimate", "", frames);
        assert_eq!(ours.len(), theirs.len());
        for (a, b) in ours.iter().zip(&theirs) {
            assert!(same_pixels(a, b));
        }
    }
}
