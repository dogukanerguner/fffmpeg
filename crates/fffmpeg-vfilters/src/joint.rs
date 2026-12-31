//! Filters that look at the frames of several inputs at the same moment: `mix`,
//! `lut2`, `streamselect` and `framepack`.
use crate::util::{self, get};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{
    pixconv, rational::rescale, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat,
    Rational, Result, VideoFrame,
};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq)]
enum Until {
    Longest,
    Shortest,
    First,
}

/// The frames of all inputs, moment by moment. There is a new set whenever an input has a
/// new frame, once all of them have started; an input that has ended keeps its last frame.
struct Sync {
    queue: Vec<VecDeque<VideoFrame>>,
    cur: Vec<Option<VideoFrame>>,
    eof: Vec<bool>,
    until: Until,
    done: bool,
}

fn cmp(a: &VideoFrame, b: &VideoFrame) -> Ordering {
    let x = a.pts.unwrap_or(0) as i128 * a.time_base.num as i128 * b.time_base.den as i128;
    let y = b.pts.unwrap_or(0) as i128 * b.time_base.num as i128 * a.time_base.den as i128;
    x.cmp(&y)
}

impl Sync {
    fn new(n: usize, until: Until) -> Sync {
        Sync { queue: vec![VecDeque::new(); n], cur: vec![None; n], eof: vec![false; n], until, done: false }
    }
    /// The next set: the current frames are in `cur`, the returned one gives the time.
    fn next(&mut self) -> Option<(Option<i64>, Rational)> {
        loop {
            let n = self.queue.len();
            if self.done || (0..n).any(|i| self.queue[i].is_empty() && !self.eof[i]) {
                return None;
            }
            let over = |i: usize| self.queue[i].is_empty();
            let end = match self.until {
                Until::Shortest => (0..n).any(over),
                Until::First => over(0),
                Until::Longest => (0..n).all(over),
            };
            // an input that never had a frame ends it all
            if end || (0..n).any(|i| over(i) && self.cur[i].is_none()) {
                self.done = true;
                return None;
            }
            let heads = self.queue.iter().filter_map(|q| q.front());
            let first = heads.min_by(|a, b| cmp(a, b))?.clone();
            for (q, c) in self.queue.iter_mut().zip(&mut self.cur) {
                if q.front().is_some_and(|f| cmp(f, &first) == Ordering::Equal) {
                    *c = q.pop_front();
                }
            }
            if self.cur.iter().all(|c| c.is_some()) {
                return Some((first.pts, first.time_base));
            }
        }
    }
}

/// What is done with a set of frames.
trait Joint: Send {
    const NAME: &'static str;
    /// Sizes and formats of all inputs are alike.
    fn alike(&self) -> bool {
        true
    }
    fn outputs(&self) -> usize {
        1
    }
    fn configure(&mut self, _inputs: &[LinkInfo], out: Vec<LinkInfo>) -> Result<Vec<LinkInfo>> {
        Ok(out)
    }
    fn formats(&self) -> Option<Vec<PixelFormat>>;
    fn join(&mut self, frames: &[&VideoFrame], out: &mut Vec<(usize, VideoFrame)>) -> Result<()>;
}

struct Joined<J: Joint> {
    op: J,
    sync: Sync,
    fmt: PixelFormat,
    size: (usize, usize),
    tb: Rational,
}

fn joined<J: Joint + 'static>(op: J, n: usize, until: Until) -> Box<dyn Filter> {
    let tb = Rational::new(1, 25);
    Box::new(Joined { op, sync: Sync::new(n, until), fmt: PixelFormat::Yuv420p, size: (0, 0), tb })
}

impl<J: Joint> Joined<J> {
    fn run(&mut self, out: &mut FilterOutput) -> Result<()> {
        while let Some((pts, tb)) = self.sync.next() {
            let set: Vec<&VideoFrame> = self.sync.cur.iter().flatten().collect();
            let mut made = Vec::new();
            self.op.join(&set, &mut made)?;
            for (pad, mut f) in made {
                if f.time_base == tb || f.time_base == set[0].time_base {
                    f.pts = pts.map(|p| rescale(p, tb, self.tb));
                    if tb != self.tb {
                        f.duration = 1;
                    }
                    f.time_base = self.tb;
                }
                out.push((pad, Frame::Video(f)));
            }
        }
        Ok(())
    }
}

impl<J: Joint> Filter for Joined<J> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video; self.sync.queue.len()]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video; self.op.outputs()]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        self.op.formats()
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let first = inputs.first().ok_or_else(|| Error::arg(format!("{}: no input", J::NAME)))?;
        if inputs.len() != self.sync.queue.len() {
            return Err(Error::arg(format!("{}: {} inputs are needed", J::NAME, self.sync.queue.len())));
        }
        for (i, l) in inputs.iter().enumerate() {
            if self.op.alike() && (l.width, l.height) != (first.width, first.height) {
                return Err(Error::arg(format!(
                    "{}: Input {i} parameters (size {}x{}) do not match the first input ({}x{})",
                    J::NAME,
                    l.width,
                    l.height,
                    first.width,
                    first.height
                )));
            }
        }
        self.fmt = first.pix_fmt;
        self.size = (first.width, first.height);
        self.tb = inputs.iter().skip(1).fold(first.time_base, |a, l| crate::multi::common_time_base(a, l.time_base));
        let mut l = first.clone();
        l.time_base = self.tb;
        let out = vec![l; self.op.outputs()];
        self.op.configure(inputs, out)
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        util::check_frame(&f, J::NAME)?;
        if self.op.alike() {
            if f.format != self.fmt {
                let mut c = pixconv::convert(&f, self.fmt)?;
                c.copy_props(&f);
                f = c;
            }
            if (f.width, f.height) != self.size {
                return Err(Error::invalid(format!("{}: the inputs must have the same size", J::NAME)));
            }
        }
        if !self.sync.done {
            let q = self.sync.queue.get_mut(pad).ok_or_else(|| Error::arg(format!("{}: no such input", J::NAME)))?;
            q.push_back(f);
        }
        self.run(out)
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if let Some(e) = self.sync.eof.get_mut(pad) {
            *e = true;
        }
        self.run(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.sync.eof.iter_mut().for_each(|e| *e = true);
        self.run(out)
    }
    fn is_done(&self) -> bool {
        self.sync.done
    }
}

fn bytes8() -> Vec<PixelFormat> {
    util::byte_formats().into_iter().filter(|f| f.desc().depth == 8 && f.plane_row_bytes(0, 8) == 8).collect()
}

/// Planar formats with 10 or 12 bits per sample.
fn words() -> impl Iterator<Item = PixelFormat> {
    use fffmpeg_core::PixelKind::*;
    PixelFormat::ALL.iter().copied().filter(|f| {
        let d = f.desc();
        matches!(d.kind, PlanarYuv | PlanarRgb | Gray) && !(d.kind == Gray && d.alpha) && matches!(d.depth, 10 | 12)
    })
}

fn count(o: &Options, names: &[&str], max: i64) -> Result<usize> {
    let n = util::get_i64(o, names, 2)?;
    if !(2..=max).contains(&n) {
        return Err(Error::arg(format!("value {n} for option '{}' is out of range [2 - {max}]", names[0])));
    }
    Ok(n as usize)
}

// ------------------------------------------------------------------ mix

struct Mix {
    weights: Vec<f32>,
    scale: f32,
    planes: i64,
}

impl Joint for Mix {
    const NAME: &'static str = "mix";
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        use PixelFormat::*;
        let mut v = bytes8();
        v.extend([Rgb24, Bgr24, Rgba, Bgra, Argb, Abgr]);
        v.extend(words());
        Some(v)
    }
    fn join(&mut self, set: &[&VideoFrame], out: &mut Vec<(usize, VideoFrame)>) -> Result<()> {
        let mut o = set[0].clone();
        let deep = o.format.desc().depth > 8;
        let peak = ((1u32 << o.format.desc().depth) - 1) as f32;
        for p in 0..o.format.desc().planes as usize {
            if self.planes >> p & 1 == 0 {
                continue;
            }
            if deep {
                let (w, h) = (o.format.plane_width(p, o.width), o.format.plane_height(p, o.height));
                let mut acc = vec![0f32; w];
                for y in 0..h {
                    acc.fill(0.0);
                    for (f, k) in set.iter().zip(&self.weights) {
                        for (a, v) in acc.iter_mut().zip(f.planes[p].row(y).as_chunks::<2>().0.iter()) {
                            *a += u16::from_le_bytes([v[0], v[1]]) as f32 * k;
                        }
                    }
                    let stride = o.planes[p].stride;
                    for (d, a) in o.planes[p].data[y * stride..][..2 * w].as_chunks_mut::<2>().0.iter_mut().zip(&acc) {
                        let v = (a * self.scale).round_ties_even().clamp(0.0, peak) as u16;
                        d.copy_from_slice(&v.to_le_bytes());
                    }
                }
                continue;
            }
            let (w, h) = (o.format.plane_row_bytes(p, o.width), o.format.plane_height(p, o.height));
            let mut acc = vec![0f32; w];
            for y in 0..h {
                acc.fill(0.0);
                for (f, k) in set.iter().zip(&self.weights) {
                    for (a, v) in acc.iter_mut().zip(&f.planes[p].row(y)[..w]) {
                        *a += *v as f32 * k;
                    }
                }
                let stride = o.planes[p].stride;
                for (d, a) in o.planes[p].data[y * stride..y * stride + w].iter_mut().zip(&acc) {
                    *d = (a * self.scale).round_ties_even().clamp(0.0, 255.0) as u8;
                }
            }
        }
        // (as in ffmpeg: a new picture, which says nothing of its primaries and transfer)
        (o.color.primaries, o.color.transfer) = (2, 2);
        out.push((0, o));
        Ok(())
    }
}

pub fn make_mix(o: &Options) -> Result<Box<dyn Filter>> {
    let n = count(o, &["inputs"], 1024)?;
    let spec = get(o, &["weights"]).unwrap_or("1 1");
    let mut weights = spec
        .split([' ', '|'])
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f32>().map_err(|_| Error::arg(format!("mix: invalid weights '{spec}'"))))
        .collect::<Result<Vec<_>>>()?;
    let last = *weights.last().ok_or_else(|| Error::arg("mix: no weights given"))?;
    weights.resize(n, last);
    let sum: f32 = weights.iter().sum();
    let scale = match get(o, &["scale"]).map(|s| s.parse::<f32>()) {
        None => 0.0,
        Some(Ok(v)) if (0.0..=32767.0).contains(&v) => v,
        Some(_) => return Err(Error::arg("mix: scale is out of range [0 - 32767]")),
    };
    let scale = if scale != 0.0 { scale } else { 1.0 / if sum == 0.0 { 1.0 } else { sum } };
    let until = match get(o, &["duration"]).unwrap_or("longest") {
        "longest" | "0" => Until::Longest,
        "shortest" | "1" => Until::Shortest,
        "first" | "2" => Until::First,
        v => return Err(Error::arg(format!("mix: invalid duration '{v}'"))),
    };
    Ok(joined(Mix { weights, scale, planes: util::get_i64(o, &["planes"], 15)? }, n, until))
}

// ------------------------------------------------------------------ displace

/// Takes every pixel from another place: the second and third input say how far away.
struct Displace(i64);

pub fn make_displace(o: &Options) -> Result<Box<dyn Filter>> {
    let edge = match get(o, &["edge"]).unwrap_or("smear") {
        "blank" | "0" => 0,
        "smear" | "1" => 1,
        "wrap" | "2" => 2,
        "mirror" | "3" => 3,
        v => return Err(Error::arg(format!("displace: invalid edge '{v}'"))),
    };
    Ok(joined(Displace(edge), 3, Until::First))
}

impl Joint for Displace {
    const NAME: &'static str = "displace";
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        let whole = |f: &PixelFormat| f.desc().log2_cw == 0 && f.desc().log2_ch == 0;
        Some(bytes8().into_iter().filter(whole).collect())
    }
    fn join(&mut self, set: &[&VideoFrame], out: &mut Vec<(usize, VideoFrame)>) -> Result<()> {
        let mut o = set[0].clone();
        let (w, h) = (o.width, o.height);
        let edge = self.0;
        let place = |t: i64, n: usize| -> Option<usize> {
            let n = n as i64;
            let v = match edge {
                0 => return (0..n).contains(&t).then_some(t as usize),
                1 => t.clamp(0, n - 1),
                2 => t.rem_euclid(n),
                _ => {
                    let t = if t < 0 { -t % n } else { t };
                    if t >= n {
                        n - 1 - t % n
                    } else {
                        t
                    }
                }
            };
            Some(v as usize)
        };
        let columns: Vec<Option<usize>> = (0..w + 256).map(|i| place(i as i64 - 128, w)).collect();
        let lines: Vec<Option<usize>> = (0..h + 256).map(|i| place(i as i64 - 128, h)).collect();
        let yuv = !o.format.is_rgb();
        for p in 0..(o.format.desc().planes as usize).min(3) {
            let blank = match p {
                _ if !yuv => 0,
                0 => 16,
                _ => 128,
            };
            let src = &set[0].planes[p];
            let stride = o.planes[p].stride;
            for y in 0..h {
                let (mx, my) = (set[1].planes[p].row(y), set[2].planes[p].row(y));
                let row = &mut o.planes[p].data[y * stride..y * stride + w];
                for (x, d) in row.iter_mut().enumerate() {
                    *d = match (columns[x + mx[x] as usize], lines[y + my[x] as usize]) {
                        (Some(sx), Some(sy)) => src.data[sy * src.stride + sx],
                        _ => blank,
                    };
                }
            }
        }
        out.push((0, o));
        Ok(())
    }
}

// ------------------------------------------------------------------ lut2

struct Lut2 {
    exprs: [Expr; 4],
    /// One table of 256 x 256 results for each component.
    tables: Vec<Vec<u8>>,
    /// With more bits: the result plus one for each pair that has come up, 0 for the others.
    deep: Vec<Vec<u16>>,
    /// `d`, 0 = not given.
    depth: u8,
    size: (f64, f64),
}

const LUT2_VARS: &[&str] = &["w", "h", "x", "y", "bdx", "bdy"];

pub fn make_lut2(o: &Options) -> Result<Box<dyn Filter>> {
    let expr = |name: &str| Expr::parse(get(o, &[name]).unwrap_or("x"), LUT2_VARS);
    let exprs = [expr("c0")?, expr("c1")?, expr("c2")?, expr("c3")?];
    let depth = util::get_i64(o, &["d"], 0)?;
    if !(0..=16).contains(&depth) {
        return Err(Error::arg("lut2: d is out of range [0 - 16]"));
    }
    let until = if util::get_bool(o, &["shortest"], false) { Until::Shortest } else { Until::Longest };
    Ok(joined(Lut2 { exprs, tables: Vec::new(), deep: Vec::new(), depth: depth as u8, size: (0.0, 0.0) }, 2, until))
}

impl Lut2 {
    /// Plane `p` of a picture with more than eight bits per sample.
    fn words(&mut self, p: usize, o: &mut VideoFrame, other: &VideoFrame) {
        let bits = o.format.desc().depth as u32;
        let peak = (1usize << bits) - 1;
        let (w, h) = (o.format.plane_width(p, o.width), o.format.plane_height(p, o.height));
        let (e, t) = (&self.exprs[p], &mut self.deep[p]);
        let stride = o.planes[p].stride;
        for y in 0..h {
            let b = other.planes[p].row(y).as_chunks::<2>().0.iter();
            for (d, b) in o.planes[p].data[y * stride..][..2 * w].as_chunks_mut::<2>().0.iter_mut().zip(b) {
                let (x, y) = (u16::from_le_bytes([d[0], d[1]]), u16::from_le_bytes([b[0], b[1]]));
                let (x, y) = (x as usize & peak, y as usize & peak);
                let known = &mut t[x | y << bits];
                if *known == 0 {
                    let v = e.eval(&[self.size.0, self.size.1, x as f64, y as f64, bits as f64, bits as f64]) as i64;
                    *known = if v < 0 { peak } else { (v as usize).min(peak) } as u16 + 1;
                }
                d.copy_from_slice(&(*known - 1).to_le_bytes());
            }
        }
    }
}

impl Joint for Lut2 {
    const NAME: &'static str = "lut2";
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        let mut v = bytes8();
        v.extend(words());
        Some(v)
    }
    fn configure(&mut self, inputs: &[LinkInfo], out: Vec<LinkInfo>) -> Result<Vec<LinkInfo>> {
        let (w, h) = (inputs[0].width as f64, inputs[0].height as f64);
        let depth = inputs[0].pix_fmt.desc().depth;
        if self.depth != 0 && self.depth != depth {
            return Err(Error::unsupported("lut2: the output has as many bits as the input"));
        }
        self.size = (w, h);
        if depth > 8 {
            self.deep = (0..inputs[0].pix_fmt.desc().planes).map(|_| vec![0; 1 << (2 * depth)]).collect();
            return Ok(out);
        }
        self.tables = self
            .exprs
            .iter()
            .map(|e| {
                (0..1usize << 16)
                    .map(|i| {
                        let v = e.eval(&[w, h, (i & 255) as f64, (i >> 8) as f64, 8.0, 8.0]);
                        // a negative result wraps to a large number, as it does in ffmpeg
                        let v = v as i64;
                        if v < 0 {
                            255
                        } else {
                            v.min(255) as u8
                        }
                    })
                    .collect()
            })
            .collect();
        Ok(out)
    }
    fn join(&mut self, set: &[&VideoFrame], out: &mut Vec<(usize, VideoFrame)>) -> Result<()> {
        let mut o = set[0].clone();
        if o.format.desc().depth > 8 {
            for p in 0..o.format.desc().planes as usize {
                self.words(p, &mut o, set[1]);
            }
            out.push((0, o));
            return Ok(());
        }
        // (by plane: `c0` is green)
        let (format, width, height) = (o.format, o.width, o.height);
        let mut bands = Vec::new();
        for (p, plane) in o.planes.iter_mut().enumerate().take(format.desc().planes as usize) {
            let (w, h) = (format.plane_width(p, width), format.plane_height(p, height));
            let parts = plane.data.chunks_mut(plane.stride * LUT2_ROWS).take(h.div_ceil(LUT2_ROWS)).enumerate();
            bands.extend(parts.map(|(i, part)| (p, i * LUT2_ROWS..h, w, plane.stride, part)));
        }
        bands.into_par_iter().for_each(|(p, rows, w, stride, part)| {
            let Some(t) = self.tables[p].first_chunk::<{ 1 << 16 }>() else { return };
            for (y, row) in rows.zip(part.chunks_mut(stride)) {
                for (d, b) in row[..w].iter_mut().zip(set[1].planes[p].row(y)) {
                    *d = t[*d as usize | (*b as usize) << 8];
                }
            }
        });
        out.push((0, o));
        Ok(())
    }
}

/// Rows of a plane that one task of `lut2` looks up.
const LUT2_ROWS: usize = 32;

// ------------------------------------------------------------------ streamselect

struct StreamSelect {
    map: Vec<usize>,
    inputs: usize,
}

pub fn make_streamselect(o: &Options) -> Result<Box<dyn Filter>> {
    let inputs = count(o, &["inputs"], 1024)?;
    let map = parse_map(get(o, &["map"]).unwrap_or(""), inputs)?;
    Ok(joined(StreamSelect { map, inputs }, inputs, Until::Longest))
}

fn parse_map(spec: &str, inputs: usize) -> Result<Vec<usize>> {
    let map = spec
        .split_whitespace()
        .map(|s| s.parse::<usize>().ok().filter(|i| *i < inputs))
        .collect::<Option<Vec<_>>>()
        .filter(|m| !m.is_empty());
    map.ok_or_else(|| Error::arg(format!("streamselect: invalid input stream index in map '{spec}'")))
}

impl Joint for StreamSelect {
    const NAME: &'static str = "streamselect";
    fn alike(&self) -> bool {
        false
    }
    fn outputs(&self) -> usize {
        self.map.len()
    }
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        None
    }
    fn configure(&mut self, inputs: &[LinkInfo], out: Vec<LinkInfo>) -> Result<Vec<LinkInfo>> {
        Ok(self
            .map
            .iter()
            .zip(out)
            .map(|(i, o)| {
                let mut l = inputs[(*i).min(self.inputs - 1)].clone();
                l.time_base = o.time_base;
                l
            })
            .collect())
    }
    fn join(&mut self, set: &[&VideoFrame], out: &mut Vec<(usize, VideoFrame)>) -> Result<()> {
        for (pad, i) in self.map.iter().enumerate() {
            let mut f = set[*i].clone();
            f.time_base = set[0].time_base;
            out.push((pad, f));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ framepack

#[derive(Clone, Copy, PartialEq)]
enum Packing {
    SideBySide,
    TopBottom,
    Lines,
    Columns,
}

struct FramePack(Packing);

pub fn make_framepack(o: &Options) -> Result<Box<dyn Filter>> {
    let p = match get(o, &["format"]).unwrap_or("sbs") {
        "sbs" | "1" => Packing::SideBySide,
        "tab" | "2" => Packing::TopBottom,
        "lines" | "6" => Packing::Lines,
        "columns" | "7" => Packing::Columns,
        "frameseq" | "3" => return Err(Error::unsupported("framepack: format=frameseq is not supported")),
        v => return Err(Error::arg(format!("framepack: invalid format '{v}'"))),
    };
    Ok(joined(FramePack(p), 2, Until::Shortest))
}

impl Joint for FramePack {
    const NAME: &'static str = "framepack";
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(bytes8())
    }
    fn configure(&mut self, _inputs: &[LinkInfo], mut out: Vec<LinkInfo>) -> Result<Vec<LinkInfo>> {
        match self.0 {
            Packing::SideBySide | Packing::Columns => out[0].width *= 2,
            _ => out[0].height *= 2,
        }
        Ok(out)
    }
    fn join(&mut self, set: &[&VideoFrame], out: &mut Vec<(usize, VideoFrame)>) -> Result<()> {
        let f = set[0];
        let wide = matches!(self.0, Packing::SideBySide | Packing::Columns);
        let mut o = VideoFrame::new(f.format, f.width * (1 + wide as usize), f.height * (2 - wide as usize));
        o.copy_props(f);
        for p in 0..f.format.desc().planes as usize {
            let (w, h) = (f.format.plane_width(p, f.width), f.format.plane_height(p, f.height));
            let d = &mut o.planes[p];
            if self.0 == Packing::Columns && w < f.width {
                // chroma that two columns share is that of both pictures
                for y in 0..h {
                    let (a, b) = (set[0].planes[p].row(y), set[1].planes[p].row(y));
                    let row = &mut d.data[y * d.stride..y * d.stride + 2 * w];
                    for (x, d) in row.chunks_exact_mut(2).enumerate() {
                        d.fill(((a[x] as u16 + b[x] as u16) / 2) as u8);
                    }
                }
                continue;
            }
            for (k, s) in set.iter().enumerate().take(2) {
                for y in 0..h {
                    let row = &s.planes[p].row(y)[..w];
                    match self.0 {
                        Packing::SideBySide => {
                            let at = y * d.stride + k * w;
                            d.data[at..at + w].copy_from_slice(row);
                        }
                        Packing::Columns => {
                            for (x, v) in row.iter().enumerate() {
                                d.data[y * d.stride + 2 * x + k] = *v;
                            }
                        }
                        Packing::TopBottom | Packing::Lines => {
                            let line = if self.0 == Packing::Lines { 2 * y + k } else { y + k * h };
                            d.data[line * d.stride..line * d.stride + w].copy_from_slice(row);
                        }
                    }
                }
            }
        }
        out.push((0, o));
        Ok(())
    }
}
