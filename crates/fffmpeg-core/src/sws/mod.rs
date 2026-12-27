//! Scaling and conversion of 8-bit pictures in one pass, sample for sample what
//! swscale produces with the same options.
//!
//! Every component of the source is filtered horizontally into rows of 15-bit samples,
//! those are filtered vertically, and the sums are rounded once into the output. RGB
//! sources are taken apart into luma and chroma first and RGB outputs are put together
//! last, also when both sides are RGB. See [`filter`] for the tables and [`kernels`]
//! for the arithmetic.
//!
//! The output is a pure function of the input and the parameters: it does not depend on
//! the number of threads or the instruction set.
use crate::cpu;
use crate::frame::VideoFrame;
use crate::pixconv::rgb8_layout;
use crate::pixfmt::{ColorInfo, ColorMatrix, ColorRange, PixelFormat, PixelKind};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub mod filter;
mod kernels;

pub use filter::Kernel;
use filter::{build, chroma_position, Axis, Geometry};
use kernels::{HFilter8, List, Ramp, Rows, Weights, MOST_AROUND, PADDING};

/// Options of a [`Scaler`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub kernel: Kernel,
    /// Kernel of the chroma planes, when it is another one (`bicublin`).
    pub chroma_kernel: Option<Kernel>,
    /// (horizontal, vertical) position of the first chroma sample in 1/256 luma samples;
    /// -513 is the centre of the luma samples it covers.
    pub src_chroma: (i64, i64),
    pub dst_chroma: (i64, i64),
    /// RGB output with a chroma value per pixel even where two pixels usually share one.
    pub full_chroma: bool,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            kernel: Kernel::DEFAULT,
            chroma_kernel: None,
            src_chroma: (-513, -513),
            dst_chroma: (-513, -513),
            full_chroma: false,
        }
    }
}

/// swscale's 16.16 limited-range chroma coefficients (V→R, U→B, U→G, V→G).
pub(crate) fn chroma_coefficients(color: &ColorInfo) -> [i64; 4] {
    match color.matrix {
        ColorMatrix::Unspecified | ColorMatrix::Bt601 | ColorMatrix::Smpte170m => [104_597, 132_201, 25_675, 53_279],
        ColorMatrix::Bt709 => [117_489, 138_438, 13_975, 34_925],
        ColorMatrix::Bt2020 => [110_013, 140_363, 12_277, 42_626],
    }
}

/// Limited-range RGB → YUV weights with 15 fraction bits: rows Y, U, V.
pub(crate) fn rgb_weights(color: &ColorInfo) -> [[i16; 3]; 3] {
    if matches!(color.matrix, ColorMatrix::Unspecified | ColorMatrix::Bt601 | ColorMatrix::Smpte170m) {
        return [[8414, 16519, 3208], [-4865, -9528, 14392], [14392, -12061, -2332]];
    }
    let (kr, kb) = color.matrix.coefficients();
    let kg = 1.0 - kr - kb;
    let (ys, cs) = (219.0 / 255.0 * 32768.0, 224.0 / 255.0 * 32768.0);
    let f = |v: f64| v.round() as i16;
    let (du, dv) = (2.0 * (1.0 - kb), 2.0 * (1.0 - kr));
    [
        [f(kr * ys), f(kg * ys), f(kb * ys)],
        [f(-kr / du * cs), f(-kg / du * cs), f(0.5 * cs)],
        [f(0.5 * cs), f(-kg / dv * cs), f(-kb / dv * cs)],
    ]
}

/// Where the samples of a component come from.
#[derive(Clone, Copy, Debug)]
enum Source {
    /// Every `step`-th byte of a plane, starting with byte `at`.
    Bytes { plane: usize, step: usize, at: usize },
    /// A weighted sum of R, G and B: 14 bits. `half`: of two neighbouring pixels.
    Rgb { r: Tap, g: Tap, b: Tap, step: usize, w: Weights, half: bool },
    /// The alpha byte of a pixel, expanded to 14 bits.
    Alpha { at: Tap, step: usize },
    /// Grey pictures have the neutral chroma everywhere.
    Neutral,
}

/// A colour channel: plane and offset of its first byte.
type Tap = (usize, usize);

#[derive(Debug)]
enum HPass {
    /// 8-bit samples that keep their size: times 128.
    Widen,
    Bytes(HFilter8),
    /// 14-bit samples.
    Words(Axis),
    /// Two taps with 7 bit weights at 16.16 positions.
    Fast {
        step: u32,
        chroma: bool,
    },
}

/// Rows without samples below zero (the difference of any two fits 16 bits), whose vertical
/// weights add up to one, can be summed up as differences: see [`Rows::around`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sign {
    /// There are none.
    Positive,
    /// There may be some: noted per row.
    Mixed,
    /// The sums are not taken that way.
    Any,
}

#[derive(Clone, Debug)]
struct Component {
    source: Source,
    /// Samples of a source row, and rows.
    sw: usize,
    sh: usize,
    dw: usize,
    h: Arc<HPass>,
    v: Arc<Axis>,
    /// Change of the sample range: (factor, offset).
    range: Option<(i32, i32)>,
    /// What is known of the rows after the horizontal pass.
    sign: Sign,
}

#[derive(Clone, Copy, Debug)]
enum Sink {
    /// One component to a plane of its own.
    Plane {
        plane: usize,
        comp: usize,
    },
    /// The chroma of packed RGB, halved in width, to two planes.
    Chroma,
    /// Two components alternating in one plane.
    Pair {
        plane: usize,
        comps: [usize; 2],
    },
    /// Y U Y V in the order given by the offsets of the first of each.
    Yuv422 {
        y: usize,
        u: usize,
        v: usize,
    },
    Packed {
        r: usize,
        g: usize,
        b: usize,
        a: Option<usize>,
        bpp: usize,
    },
    /// Planes G, B, R and possibly alpha.
    Planar {
        alpha: bool,
    },
}

/// Constants of the conversion to RGB.
#[derive(Clone, Copy, Debug)]
struct ToRgb {
    /// A chroma sample per pixel, one sum with 13 fraction bits; otherwise two pixels
    /// share the chroma and the luma goes through a ramp shifted by the chroma.
    full: bool,
    y_offset: i32,
    cy: i32,
    rv: i32,
    gu: i32,
    gv: i32,
    bu: i32,
    ramp: Ramp,
}

impl ToRgb {
    fn new(color: &ColorInfo, full: bool) -> ToRgb {
        let [mut crv, mut cbu, mut cgu, mut cgv] = chroma_coefficients(color);
        let pc = color.is_full();
        let (yoff, cy16): (i32, i64) = if pc { (0, 65536) } else { (16, 65536 * 255 / 219) };
        if pc {
            for c in [&mut crv, &mut cbu, &mut cgu, &mut cgv] {
                *c = *c * 224 / 255;
            }
        }
        let step = |c: i64| ((c * 65536 + 32768) / cy16) as i32;
        let r13 = |c: i64| ((c + 4) >> 3) as i32;
        ToRgb {
            full,
            y_offset: yoff,
            cy: r13(cy16),
            rv: r13(crv),
            gu: r13(-cgu),
            gv: r13(-cgv),
            bu: r13(cbu),
            ramp: Ramp {
                frac: (cy16 - 65536) as i16,
                add: if pc { 32768 } else { (342 - 16) * cy16 as i32 - (400 << 16) + 32768 },
                shift: [step(crv), step(-cgu), step(-cgv), step(cbu)],
            },
        }
    }
}

/// Pixels put together at a time (their 32-bit sums stay in the first level cache).
const BLOCK: usize = 256;
/// Output rows per task. Neighbouring tasks usually go to the same thread, which keeps
/// the horizontally filtered rows they share.
const BAND: usize = 16;

/// A scaler for one source and destination geometry.
#[derive(Debug)]
pub struct Scaler {
    src: (PixelFormat, usize, usize),
    dst: (PixelFormat, usize, usize),
    comps: Vec<Component>,
    sinks: Vec<Sink>,
    to_rgb: ToRgb,
}

/// Format, size and colorimetry of a source, and format and colorimetry of the output.
type ConversionKey = (PixelFormat, usize, usize, ColorInfo, PixelFormat, ColorInfo);

/// Convert a picture without scaling it, with the default kernel. The tables of the last
/// few conversions are kept, so that a stream does not build them for every picture.
pub fn convert(src: &VideoFrame, format: PixelFormat, color: ColorInfo) -> Option<VideoFrame> {
    static RECENT: Mutex<Vec<(ConversionKey, Arc<Scaler>)>> = Mutex::new(Vec::new());
    let (w, h) = (src.width, src.height);
    let key = (src.format, w, h, src.color, format, color);
    let recent = || RECENT.lock().unwrap_or_else(|e| e.into_inner());
    let known = recent().iter().find(|(k, _)| *k == key).map(|(_, s)| Arc::clone(s));
    let scaler = match known {
        Some(s) => s,
        None => {
            let from = (src.format, w, h, src.color);
            let s = Arc::new(Scaler::new(from, (format, w, h, color), &Params::default())?);
            let mut r = recent();
            r.truncate(7);
            r.insert(0, (key, Arc::clone(&s)));
            s
        }
    };
    let mut dst = VideoFrame::for_overwrite(format, w, h);
    dst.copy_props(src);
    dst.color = color;
    scaler.run(src, &mut dst).then_some(dst)
}

impl Ring {
    /// Make room for `slots` rows of picture `id`, forgetting those of another one.
    fn claim(&mut self, id: u64, width: usize, slots: usize) {
        if self.owner != id || self.width != width || self.tags.len() != slots {
            self.owner = id;
            self.width = width;
            self.tags.clear();
            self.tags.resize(slots, u32::MAX);
            self.below.clear();
            self.below.resize(slots, false);
            self.data.resize(width * slots, 0);
        }
    }
}

/// Rows of one component after the horizontal pass, addressed by row number.
#[derive(Default)]
struct Ring {
    owner: u64,
    width: usize,
    tags: Vec<u32>,
    /// Which rows have samples below zero (kept for [`Sign::Mixed`]).
    below: Vec<bool>,
    data: Vec<i16>,
}

#[derive(Default)]
struct Scratch {
    rings: [Ring; 4],
    bytes: Vec<u8>,
    words: Vec<i16>,
    pair: Vec<u8>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

static NEXT_RUN: AtomicU64 = AtomicU64::new(1);

struct Task<'a> {
    sink: Sink,
    y0: usize,
    rows: usize,
    /// Per plane written: the rows and their stride.
    out: Vec<(&'a mut [u8], usize)>,
}

fn planar8(f: PixelFormat) -> bool {
    let d = f.desc();
    d.kind == PixelKind::PlanarYuv && d.depth == 8
}

impl Scaler {
    /// Whether this module converts between the two formats.
    pub fn supports(src: PixelFormat, dst: PixelFormat) -> bool {
        use PixelFormat::*;
        let common =
            |f: PixelFormat| planar8(f) || rgb8_layout(f).is_some() || matches!(f, Nv12 | Nv21 | Gray8 | Gbrp | Gbrap);
        let any = |f: PixelFormat| common(f) || matches!(f, Yuyv422 | Uyvy422);
        any(src) && any(dst)
    }

    /// Prepare the conversion. `None`: a format this module does not handle, or a
    /// geometry its tables cannot express.
    pub fn new(
        (sf, sw, sh, sc): (PixelFormat, usize, usize, ColorInfo),
        (df, dw, dh, dc): (PixelFormat, usize, usize, ColorInfo),
        p: &Params,
    ) -> Option<Scaler> {
        if !Scaler::supports(sf, df) || sw == 0 || sh == 0 || dw == 0 || dh == 0 {
            return None;
        }
        let (sd, dd) = (sf.desc(), df.desc());
        let (s_rgb, d_rgb) = (sf.is_rgb(), df.is_rgb());
        let (s_gray, d_gray) = (sf == PixelFormat::Gray8, df == PixelFormat::Gray8);
        let s_packed = rgb8_layout(sf);
        // RGB stands for limited-range BT.601 between its two conversions; gray is full range
        let (mut sc, mut dc) = (sc, dc);
        if s_rgb {
            sc = ColorInfo::UNSPECIFIED;
        } else if s_gray {
            sc.range = ColorRange::Full;
        }
        if d_rgb {
            dc = ColorInfo::UNSPECIFIED;
        }
        // chroma grids the filters work on
        let (mut scw, sch) = (sd.log2_cw as u32, sd.log2_ch as u32);
        let (mut dcw, dch) = (dd.log2_cw as u32, dd.log2_ch as u32);
        let full = d_rgb && (p.full_chroma || dd.kind == PixelKind::PlanarRgb || dw & 1 == 1 || (scw == 0 && sch == 0));
        if d_rgb && !full {
            dcw = 1;
        }
        // reducing RGB to half the width or less (and `fast_bilinear` at any size): the
        // chroma of two pixels at a time (never with an odd width)
        if s_rgb && sw % 2 == 0 && ((dw >> dcw) <= (sw >> 1) || p.kernel == Kernel::FastBilinear) {
            scw = 1;
        }
        let up = |n: usize, s: u32| (n + (1 << s) - 1) >> s;
        let (csw, csh, cdw, cdh) = (up(sw, scw), up(sh, sch), up(dw, dcw), up(dh, dch));

        let words = s_rgb;
        let hpass = |sw: usize, dw: usize, pos: (i64, i64), k: Kernel, chroma: bool| -> Option<HPass> {
            let g = Geometry { src: sw, dst: dw, src_pos: pos.0, dst_pos: pos.1 };
            if k == Kernel::FastBilinear && !words {
                return Some(HPass::Fast { step: g.step() as u32, chroma });
            }
            let a = build(g, k, 1 << 14, 4)?;
            Some(match (words, a.identity) {
                (true, _) => HPass::Words(a),
                (false, true) => HPass::Widen,
                (false, false) => HPass::Bytes(HFilter8::new(&a)),
            })
        };
        let vpass = |sh: usize, dh: usize, pos: (i64, i64), k: Kernel| {
            build(Geometry { src: sh, dst: dh, src_pos: pos.0, dst_pos: pos.1 }, k, 1 << 12, 2)
        };
        let ck = p.chroma_kernel.unwrap_or(p.kernel);
        let lh = Arc::new(hpass(sw, dw, (128, 128), p.kernel, false)?);
        let lv = Arc::new(vpass(sh, dh, (128, 128), p.kernel)?);
        let ch = (chroma_position(p.src_chroma.0, scw), chroma_position(p.dst_chroma.0, dcw));
        let cv = (chroma_position(p.src_chroma.1, sch), chroma_position(p.dst_chroma.1, dch));
        let chh = Arc::new(hpass(csw, cdw, ch, ck, true)?);
        let chv = Arc::new(vpass(csh, cdh, cv, ck)?);

        // Sample ranges only matter between luma / chroma formats; gray is full range and
        // RGB arrives as limited range.
        let s_full = sc.is_full();
        let d_full = d_gray || dc.is_full();
        let (mut lr, mut cr) = (None, None);
        if !d_rgb && s_full != d_full {
            let solve = |s: (i64, i64), d: (i64, i64)| {
                let mul = (((d.1 - d.0) << 21) / (s.1 - s.0) + 127) >> 7;
                Some((mul as i32, ((d.1 << 21) - (s.1 << 7) * mul + (1 << 13)) as i32))
            };
            let (tv_y, tv_c, pc) = ((16, 235), (16, 240), (0, 255));
            (lr, cr) = if s_full { (solve(pc, tv_y), solve(pc, tv_c)) } else { (solve(tv_y, pc), solve(tv_c, pc)) };
        }

        let bytes = |plane, step, at| Source::Bytes { plane, step, at };
        let mut alpha = None;
        let [y, u, v] = if s_rgb {
            let (r, g, b, a, step) = match s_packed {
                Some((r, g, b, a, bpp)) => ((0, r), (0, g), (0, b), a.map(|a| (0, a)), bpp),
                None => ((2, 0), (0, 0), (1, 0), sd.alpha.then_some((3, 0)), 1),
            };
            alpha = a.map(|at| Source::Alpha { at, step });
            let w = rgb_weights(&dc);
            let half = scw == 1;
            let part = |i: usize, offset: i32, half: bool| {
                let w = Weights { w: w[i], add: offset + (1 << 8) };
                Source::Rgb { r, g, b, step, w, half }
            };
            [part(0, 32 << 14, false), part(1, 256 << 14, half), part(2, 256 << 14, half)]
        } else {
            match sf {
                PixelFormat::Nv12 => [bytes(0, 1, 0), bytes(1, 2, 0), bytes(1, 2, 1)],
                PixelFormat::Nv21 => [bytes(0, 1, 0), bytes(1, 2, 1), bytes(1, 2, 0)],
                PixelFormat::Yuyv422 => [bytes(0, 2, 0), bytes(0, 4, 1), bytes(0, 4, 3)],
                PixelFormat::Uyvy422 => [bytes(0, 2, 1), bytes(0, 4, 0), bytes(0, 4, 2)],
                PixelFormat::Gray8 => [bytes(0, 1, 0), Source::Neutral, Source::Neutral],
                _ => {
                    alpha = sd.alpha.then_some(bytes(3, 1, 0));
                    [bytes(0, 1, 0), bytes(1, 1, 0), bytes(2, 1, 0)]
                }
            }
        };
        let sign = |source: &Source, h: &HPass, v: &Axis, range: Option<(i32, i32)>| {
            let one = v.coef.chunks_exact(v.taps).all(|c| c.iter().map(|c| *c as i32).sum::<i32>() == 4096);
            let above = range.map_or(true, |(_, add)| add >= 0);
            match h {
                _ if !one || !matches!(source, Source::Bytes { .. }) => Sign::Any,
                HPass::Widen if above => Sign::Positive,
                HPass::Bytes(f) if above && f.positive() => Sign::Positive,
                HPass::Bytes(_) if (3..=MOST_AROUND).contains(&v.taps) => Sign::Mixed,
                _ => Sign::Any,
            }
        };
        let luma = |source, range| Component {
            source,
            sw,
            sh,
            dw,
            h: Arc::clone(&lh),
            v: Arc::clone(&lv),
            range,
            sign: sign(&source, &lh, &lv, range),
        };
        let chroma = |source| Component {
            sign: sign(&source, &chh, &chv, cr),
            source,
            sw: csw,
            sh: csh,
            dw: cdw,
            h: Arc::clone(&chh),
            v: Arc::clone(&chv),
            range: cr,
        };
        let mut comps = vec![luma(y, lr), chroma(u), chroma(v)];
        comps.extend(alpha.map(|a| luma(a, None)));

        let plane = |plane, comp| Sink::Plane { plane, comp };
        let sinks = match df {
            PixelFormat::Gray8 => vec![plane(0, 0)],
            PixelFormat::Nv12 => vec![plane(0, 0), Sink::Pair { plane: 1, comps: [1, 2] }],
            PixelFormat::Nv21 => vec![plane(0, 0), Sink::Pair { plane: 1, comps: [2, 1] }],
            PixelFormat::Yuyv422 => vec![Sink::Yuv422 { y: 0, u: 1, v: 3 }],
            PixelFormat::Uyvy422 => vec![Sink::Yuv422 { y: 1, u: 0, v: 2 }],
            PixelFormat::Gbrp | PixelFormat::Gbrap => vec![Sink::Planar { alpha: dd.alpha }],
            _ => match rgb8_layout(df) {
                Some((r, g, b, a, bpp)) => vec![Sink::Packed { r, g, b, a, bpp }],
                None => (0..dd.planes as usize).map(|i| plane(i, i)).collect(),
            },
        };
        let mut sinks = sinks;
        if comps[1].halves_pixels() && matches!(sinks[..], [_, Sink::Plane { .. }, Sink::Plane { .. }, ..]) {
            sinks.splice(1..3, [Sink::Chroma]);
        }
        Some(Scaler { src: (sf, sw, sh), dst: (df, dw, dh), comps, sinks, to_rgb: ToRgb::new(&sc, full) })
    }

    /// Whether `src` and `dst` have the geometry and the planes this scaler works on.
    fn fits(&self, src: &VideoFrame, dst: &VideoFrame) -> bool {
        let ok = |f: &VideoFrame, want: (PixelFormat, usize, usize)| {
            (f.format, f.width, f.height) == want
                && f.planes.len() >= want.0.desc().planes as usize
                && f.planes.iter().enumerate().take(want.0.desc().planes as usize).all(|(i, p)| {
                    let (need, rows) = (want.0.plane_row_bytes(i, want.1), want.0.plane_height(i, want.2));
                    p.stride >= need && p.data.len() >= p.stride * (rows - 1) + need
                })
        };
        ok(src, self.src) && ok(dst, self.dst)
    }

    /// Convert `src` into `dst`, whose planes are overwritten completely (padding behind
    /// the rows excepted). False, with `dst` untouched, when a frame does not have the
    /// geometry the scaler was made for.
    #[must_use]
    pub fn run(&self, src: &VideoFrame, dst: &mut VideoFrame) -> bool {
        if !self.fits(src, dst) {
            return false;
        }
        let id = NEXT_RUN.fetch_add(1, Ordering::Relaxed);
        let df = self.dst.0;
        let dh = self.dst.2;
        let mut tasks: Vec<Task<'_>> = Vec::new();
        let mut planes: Vec<Option<(&mut [u8], usize, usize)>> = dst
            .planes
            .iter_mut()
            .enumerate()
            .map(|(i, p)| Some((&mut p.data[..], p.stride, df.plane_height(i, dh))))
            .collect();
        for &sink in &self.sinks {
            let used: Vec<usize> = match sink {
                Sink::Plane { plane, .. } | Sink::Pair { plane, .. } => vec![plane],
                Sink::Packed { .. } | Sink::Yuv422 { .. } => vec![0],
                Sink::Chroma => vec![1, 2],
                Sink::Planar { alpha } => (0..3 + alpha as usize).collect(),
            };
            let first = tasks.len();
            for p in used {
                let Some((data, stride, rows)) = planes.get_mut(p).and_then(|p| p.take()) else { return false };
                for (i, chunk) in data.chunks_mut(stride * BAND).take(rows.div_ceil(BAND)).enumerate() {
                    let y0 = i * BAND;
                    if tasks.len() <= first + i {
                        tasks.push(Task { sink, y0, rows: BAND.min(rows - y0), out: Vec::with_capacity(1) });
                    }
                    tasks[first + i].out.push((chunk, stride));
                }
            }
        }
        let job = |mut t: Task<'_>| SCRATCH.with(|s| self.band(src, id, &mut t, &mut s.borrow_mut()));
        if (self.src.1 * self.src.2).max(self.dst.1 * dh) < 96 * 96 {
            tasks.into_iter().for_each(job);
        } else {
            crate::par::run_tasks(tasks, job);
        }
        true
    }

    fn band(&self, src: &VideoFrame, id: u64, t: &mut Task<'_>, s: &mut Scratch) {
        let tier = cpu::tier();
        let Scratch { rings, bytes, words, pair } = s;
        const ROUND: [u8; 8] = [64; 8];
        for r in 0..t.rows {
            let y = t.y0 + r;
            match t.sink {
                Sink::Plane { comp, .. } => {
                    let (data, stride) = &mut t.out[0];
                    let row = &mut data[r * *stride..];
                    let Some(c) = self.comps.get(comp) else {
                        // alpha of a source that has none
                        row[..self.dst.1].fill(255);
                        continue;
                    };
                    let out = &mut row[..c.dw];
                    if let Some(row) = c.copied_row(src, y) {
                        out.copy_from_slice(row);
                    } else if let Some((row, picks)) = c.picked_row(src, y) {
                        picks.run(tier, row, out);
                    } else if matches!(c.source, Source::Neutral) {
                        out.fill(128);
                    } else if !c.weighed_row(tier, src, y, out) {
                        c.prepare(tier, src, id, y, &mut rings[comp], bytes, words);
                        c.taps(tier, y, &rings[comp]).v8(tier, &ROUND, out);
                    }
                }
                Sink::Chroma => {
                    let [_, u, v, _] = &mut *rings;
                    self.prepare_chroma(tier, src, id, y, [&mut *u, &mut *v]);
                    for ((data, stride), (c, ring)) in t.out.iter_mut().zip(self.comps[1..3].iter().zip([u, v])) {
                        c.taps(tier, y, ring).v8(tier, &ROUND, &mut data[r * *stride..][..c.dw]);
                    }
                }
                Sink::Pair { comps, .. } => {
                    let dw = self.comps[1].dw;
                    pair.resize(2 * dw, 0);
                    for (half, comp) in pair.chunks_exact_mut(dw).zip(comps) {
                        let c = &self.comps[comp];
                        if matches!(c.source, Source::Neutral) {
                            half.fill(128);
                            continue;
                        }
                        c.prepare(tier, src, id, y, &mut rings[comp], bytes, words);
                        c.taps(tier, y, &rings[comp]).v8(tier, &ROUND, half);
                    }
                    let (a, b) = pair.split_at(dw);
                    let (data, stride) = &mut t.out[0];
                    for ((o, a), b) in data[r * *stride..][..2 * dw].chunks_exact_mut(2).zip(a).zip(b) {
                        o[0] = *a;
                        o[1] = *b;
                    }
                }
                Sink::Yuv422 { y: yo, u: uo, v: vo } => {
                    self.prepare_all(tier, src, id, y, rings, bytes, words);
                    let (yw, cw) = (self.comps[0].dw, self.comps[1].dw);
                    pair.resize((yw + 2 * cw).max(pair.len()), 0);
                    let (yy, rest) = pair.split_at_mut(yw);
                    let (uu, vv) = rest[..2 * cw].split_at_mut(cw);
                    // two rows are blended without rounding, as for RGB
                    let two = self.comps.iter().take(2).all(|c| c.v.taps == 2);
                    let dither = if two { [0; 8] } else { ROUND };
                    for (i, out) in [&mut *yy, &mut *uu, &mut *vv].into_iter().enumerate() {
                        self.comps[i].taps(tier, y, &rings[i]).v8(tier, &dither, out);
                    }
                    let (data, stride) = &mut t.out[0];
                    let row = data[r * *stride..][..4 * cw].chunks_exact_mut(4);
                    for (((o, y), u), v) in row.zip(yy.chunks(2)).zip(&*uu).zip(&*vv) {
                        (o[yo], o[uo], o[vo]) = (y[0], *u, *v);
                        o[yo + 2] = y[y.len() - 1];
                    }
                }
                Sink::Packed { r: ro, g: go, b: bo, a: ao, bpp } => {
                    self.prepare_all(tier, src, id, y, rings, bytes, words);
                    let (data, stride) = &mut t.out[0];
                    let row = &mut data[r * *stride..][..self.dst.1 * bpp];
                    self.rgb_row(tier, y, rings, ao.is_some(), |x, [rr, gg, bb, aa]| {
                        let out = &mut row[x * bpp..];
                        let mut parts = [rr, gg, bb, aa];
                        for (part, at) in [(rr, ro), (gg, go), (bb, bo), (aa, ao.unwrap_or(3))] {
                            parts[at & 3] = part;
                        }
                        if bpp == 4 {
                            kernels::interleave::<4>(parts, out);
                        } else {
                            kernels::interleave::<3>([parts[0], parts[1], parts[2]], out);
                        }
                    });
                }
                Sink::Planar { alpha } => {
                    self.prepare_all(tier, src, id, y, rings, bytes, words);
                    let out = &mut t.out;
                    self.rgb_row(tier, y, rings, alpha, |x, [rr, gg, bb, aa]| {
                        for ((data, stride), v) in out.iter_mut().zip([gg, bb, rr, aa]) {
                            data[r * *stride + x..][..v.len()].copy_from_slice(v);
                        }
                    });
                }
            }
        }
    }

    /// [`Component::prepare`] for both chroma components of RGB.
    fn prepare_chroma(&self, tier: cpu::Tier, src: &VideoFrame, id: u64, y: usize, rings: [&mut Ring; 2]) {
        let [u, v] = [&self.comps[1], &self.comps[2]];
        let (Source::Rgb { r, g, b, step, w, .. }, Source::Rgb { w: w2, .. }) = (u.source, v.source) else { return };
        let [ur, vr] = rings;
        let taps = u.v.taps;
        let width = u.dw.next_multiple_of(8);
        ur.claim(id, width, taps + 1);
        vr.claim(id, width, taps + 1);
        let first = u.v.pos[y] as usize;
        for row in (first..first + taps).filter(|row| u.v.coef[y * taps + row - first] != 0) {
            let slot = row % (taps + 1);
            if ur.tags[slot] == row as u32 && vr.tags[slot] == row as u32 {
                continue;
            }
            (ur.tags[slot], vr.tags[slot]) = (row as u32, row as u32);
            let p = &src.planes[0];
            let px = &p.data[row * p.stride..][..src.width * step];
            let out = [&mut ur.data[slot * width..][..u.dw], &mut vr.data[slot * width..][..u.dw]];
            let at = [r.1, g.1, b.1];
            match step {
                3 => kernels::weigh_pair::<3>(tier, px, at, [w, w2], out),
                _ => kernels::weigh_pair::<4>(tier, px, at, [w, w2], out),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_all(
        &self,
        tier: cpu::Tier,
        src: &VideoFrame,
        id: u64,
        y: usize,
        rings: &mut [Ring; 4],
        bytes: &mut Vec<u8>,
        words: &mut Vec<i16>,
    ) {
        for (c, ring) in self.comps.iter().zip(rings) {
            c.prepare(tier, src, id, y, ring, bytes, words);
        }
    }

    /// Put output row `y` together, up to [`BLOCK`] pixels at a time: `put(x, [r, g, b, a])`.
    fn rgb_row(
        &self,
        tier: cpu::Tier,
        y: usize,
        rings: &[Ring; 4],
        alpha: bool,
        mut put: impl FnMut(usize, [&[u8]; 4]),
    ) {
        let k = &self.to_rgb;
        let dw = self.dst.1;
        let taps: [Rows<'_>; 3] = std::array::from_fn(|i| self.comps[i].taps(tier, y, &rings[i]));
        let at = |t: &Rows<'_>, x: usize, n: usize, round: i32, shift: u32, out: &mut [i32]| {
            t.from(x).v32(tier, round, shift, &mut out[..n]);
        };
        // Two rows are blended without rounding for packed pixels, a single one is taken as
        // it is.
        let (lt, ct) = (self.comps[0].v.taps, self.comps[1].v.taps);
        let two = lt == 2 && ct == 2 && !matches!(self.sinks[0], Sink::Planar { .. });
        let one = lt == 1 && ct == 1;
        let (mut yy, mut uu, mut vv) = ([0i32; BLOCK], [0i32; BLOCK], [0i32; BLOCK]);
        let (mut ly, mut cu, mut cv) = ([0i16; BLOCK], [0u8; BLOCK / 2], [0u8; BLOCK / 2]);
        let (mut r, mut g, mut b, mut a) = ([0u8; BLOCK], [0u8; BLOCK], [0u8; BLOCK], [255u8; BLOCK]);
        let alpha = self.comps.get(3).filter(|_| alpha).map(|c| c.taps(tier, y, &rings[3]));
        for x in (0..dw).step_by(BLOCK) {
            let n = BLOCK.min(dw - x);
            if k.full {
                let (round, cround) = if two { (0, 0) } else { (1 << 9, 1 << 9) };
                if one {
                    at(&taps[0], x, n, 0, 12, &mut yy);
                    at(&taps[1], x, n, -(128 << 19), 12, &mut uu);
                    at(&taps[2], x, n, -(128 << 19), 12, &mut vv);
                    for v in [&mut yy, &mut uu, &mut vv] {
                        v[..n].iter_mut().for_each(|v| *v *= 4);
                    }
                } else {
                    at(&taps[0], x, n, round, 10, &mut yy);
                    at(&taps[1], x, n, cround - (128 << 19), 10, &mut uu);
                    at(&taps[2], x, n, cround - (128 << 19), 10, &mut vv);
                }
                // luma with 9 more bits than the output
                let off = k.y_offset << 9;
                let clip = |v: i32| (v.clamp(0, (1 << 30) - 1) >> 22) as u8;
                for i in 0..n {
                    let l = (yy[i] - off).wrapping_mul(k.cy).wrapping_add(1 << 21);
                    let (u, v) = (uu[i], vv[i]);
                    r[i] = clip(l.wrapping_add(v.wrapping_mul(k.rv)));
                    g[i] = clip(l.wrapping_add(v.wrapping_mul(k.gv)).wrapping_add(u.wrapping_mul(k.gu)));
                    b[i] = clip(l.wrapping_add(u.wrapping_mul(k.bu)));
                }
            } else {
                let (round, dither) = if two { (0, [0; 8]) } else { (1 << 18, [64; 8]) };
                let half = n.div_ceil(2);
                taps[0].from(x).v16(tier, round, &mut ly[..n]);
                for (t, out) in [(&taps[1], &mut cu), (&taps[2], &mut cv)] {
                    t.from(x / 2).v8(tier, &dither, &mut out[..half]);
                }
                kernels::ramp(&k.ramp, &ly[..n], &cu, &cv, [&mut r, &mut g, &mut b]);
            }
            if let Some(t) = &alpha {
                t.from(x).v8(tier, &[64; 8], &mut a[..n]);
            }
            put(x, [&r[..n], &g[..n], &b[..n], &a[..n]]);
        }
    }
}

impl Component {
    /// The source row output row `y` is a plain copy of, if it is one.
    fn copied_row<'a>(&self, src: &'a VideoFrame, y: usize) -> Option<&'a [u8]> {
        match (&*self.h, self.source, self.range) {
            (HPass::Widen, Source::Bytes { plane, step: 1, at: 0 }, None) if self.v.identity => {
                let p = &src.planes[plane];
                Some(&p.data[y * p.stride..][..self.dw])
            }
            _ => None,
        }
    }

    /// Whether the samples come out of the horizontal pass with 14 bits (those of RGB
    /// without a change of size) instead of 15.
    fn keeps_14_bits(&self) -> bool {
        matches!(&*self.h, HPass::Words(a) if a.identity)
            && matches!(self.source, Source::Rgb { .. })
            && self.range.is_none()
    }

    /// Whether this is a chroma component made of two packed RGB pixels per sample.
    fn halves_pixels(&self) -> bool {
        self.keeps_14_bits() && matches!(self.source, Source::Rgb { half: true, step, .. } if step > 1)
    }

    /// Output row `y` straight from packed RGB, when no sample is filtered.
    fn weighed_row(&self, tier: cpu::Tier, src: &VideoFrame, y: usize, out: &mut [u8]) -> bool {
        let Source::Rgb { r, g, b, step, w, half: false } = self.source else { return false };
        if step == 1 || !self.v.identity || !self.keeps_14_bits() {
            return false;
        }
        let p = &src.planes[0];
        let (px, at) = (&p.data[y * p.stride..][..src.width * step], [r.1, g.1, b.1]);
        match step {
            3 => kernels::weigh8::<3>(tier, px, at, w, out),
            _ => kernels::weigh8::<4>(tier, px, at, w, out),
        }
        true
    }

    /// The source row and the columns output row `y` picks its samples from, when every
    /// sample is a copy (`neighbor`).
    fn picked_row<'a>(&self, src: &'a VideoFrame, y: usize) -> Option<(&'a [u8], &kernels::Picks)> {
        match (&*self.h, self.source, self.range) {
            (HPass::Bytes(f), Source::Bytes { plane, step: 1, at: 0 }, None) if self.v.copies => {
                let p = &src.planes[plane];
                Some((&p.data[self.v.pos[y] as usize * p.stride..][..self.sw], f.picks()?))
            }
            _ => None,
        }
    }

    /// Bring the rows output row `y` is made of into the ring.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &self,
        tier: cpu::Tier,
        src: &VideoFrame,
        id: u64,
        y: usize,
        ring: &mut Ring,
        bytes: &mut Vec<u8>,
        words: &mut Vec<i16>,
    ) {
        if let Some(f) = self.weaves(tier) {
            return self.prepare_woven(f, tier, src, id, y, ring, bytes);
        }
        let taps = self.v.taps;
        let width = self.dw.next_multiple_of(8);
        let slots = taps + 1;
        ring.claim(id, width, slots);
        let first = self.v.pos[y];
        let coef = &self.v.coef[y * taps..][..taps];
        let mut next_slot = first as usize % slots;
        for (row, c) in (first..).zip(coef) {
            let slot = next_slot;
            next_slot = if slot + 1 == slots { 0 } else { slot + 1 };
            if ring.tags[slot] == row || *c == 0 {
                continue;
            }
            // Two rows at a time where they lie in the picture: the second is usually
            // needed next (the spare slot has room for one row too many).
            if let Some(pair) = self.row_pair(src, row as usize) {
                let next = next_slot;
                let (a, b) = (slot.min(next), slot.max(next));
                let (head, tail) = ring.data.split_at_mut(b * width);
                let (a, b) = (&mut head[a * width..][..width], &mut tail[..width]);
                let out = if next > slot { [a, b] } else { [b, a] };
                if let HPass::Bytes(f) = &*self.h {
                    f.run2(tier, pair, out);
                }
                (ring.tags[slot], ring.tags[next]) = (row, row + 1);
                if let Some((mul, add)) = self.range {
                    kernels::change_range(&mut ring.data[slot * width..][..width], mul, add);
                    kernels::change_range(&mut ring.data[next * width..][..width], mul, add);
                }
                if self.sign == Sign::Mixed {
                    for slot in [slot, next] {
                        ring.below[slot] = kernels::has_negative(&ring.data[slot * width..][..width]);
                    }
                }
                continue;
            }
            ring.tags[slot] = row;
            let out = &mut ring.data[slot * width..][..width];
            self.filter_row(tier, src, row as usize, out, bytes, words);
            if let Some((mul, add)) = self.range {
                kernels::change_range(out, mul, add);
            }
            if self.sign == Sign::Mixed {
                ring.below[slot] = kernels::has_negative(out);
            }
        }
    }

    /// Source rows `row` and `row + 1` where the filter can read them in place.
    fn row_pair<'a>(&self, src: &'a VideoFrame, row: usize) -> Option<[&'a [u8]; 2]> {
        let (HPass::Bytes(_), Source::Bytes { plane, step: 1, .. }) = (&*self.h, self.source) else { return None };
        // (single rows may be picked with gaps between them)
        if row + 1 >= self.sh || (self.v.taps == 1 && !self.v.identity) {
            return None;
        }
        let p = &src.planes[plane];
        let line = |y: usize| p.data.get(y * p.stride..)?.get(..self.sw + PADDING);
        Some([line(row)?, line(row + 1)?])
    }

    /// The horizontal filter, where it makes two rows at once whose samples alternate.
    fn weaves(&self, tier: cpu::Tier) -> Option<&HFilter8> {
        match (&*self.h, self.source) {
            (HPass::Bytes(f), Source::Bytes { .. }) if f.weaves(tier) => Some(f),
            _ => None,
        }
    }

    /// [`Component::prepare`] with pairs of source rows, an even one and the next, in the
    /// ring (the tags count pairs).
    #[allow(clippy::too_many_arguments)]
    fn prepare_woven(
        &self,
        f: &HFilter8,
        tier: cpu::Tier,
        src: &VideoFrame,
        id: u64,
        y: usize,
        ring: &mut Ring,
        bytes: &mut Vec<u8>,
    ) {
        let taps = self.v.taps;
        let width = 2 * self.dw.next_multiple_of(32);
        let slots = taps.div_ceil(2) + 1;
        ring.claim(id, width, slots);
        for (pair, _) in self.pairs(y) {
            let slot = pair % slots;
            if ring.tags[slot] == pair as u32 {
                continue;
            }
            ring.tags[slot] = pair as u32;
            let out = &mut ring.data[slot * width..][..width];
            // (the row behind the last one is not used)
            let rows = [2 * pair, (2 * pair + 1).min(self.sh - 1)];
            let len = self.sw + PADDING;
            bytes.resize((2 * len).max(bytes.len()), 0);
            let (a, b) = bytes.split_at_mut(len);
            f.run_woven(tier, [self.samples(src, rows[0], a), self.samples(src, rows[1], b)], out);
            if let Some((mul, add)) = self.range {
                kernels::change_range(out, mul, add);
            }
        }
    }

    /// The pairs of source rows output row `y` is made of, and their weights.
    fn pairs(&self, y: usize) -> impl Iterator<Item = (usize, [i16; 2])> + '_ {
        let n = self.v.taps;
        let first = self.v.pos[y] as usize;
        let coef = &self.v.coef[y * n..][..n];
        let at = move |row: usize| row.checked_sub(first).and_then(|k| coef.get(k)).copied().unwrap_or(0);
        (first / 2..(first + n).div_ceil(2)).map(move |p| (p, [at(2 * p), at(2 * p + 1)])).filter(|(_, c)| *c != [0; 2])
    }

    /// The rows of the ring that make up output row `y`, with their weights.
    #[inline]
    fn taps<'a>(&self, tier: cpu::Tier, y: usize, ring: &'a Ring) -> Rows<'a> {
        if self.weaves(tier).is_some() {
            let row = |p: usize| &ring.data[p % ring.tags.len() * ring.width..][..ring.width];
            return Rows::woven(self.pairs(y).map(|(p, c)| (row(p), c)));
        }
        let n = self.v.taps;
        let first = self.v.pos[y] as usize;
        let coef = &self.v.coef[y * n..][..n];
        let slots = ring.tags.len();
        let start = first % slots;
        // (a window of rows is never longer than the ring)
        let row = |k: usize| {
            let at = if start + k >= slots { start + k - slots } else { start + k };
            &ring.data[at * ring.width..][..ring.width]
        };
        if self.keeps_14_bits() {
            // the missing bit goes to the weights
            let used = |k: &usize| coef[*k] != 0;
            if n % 2 == 0 && (0..n / 2).all(|k| coef[k] == coef[n - 1 - k]) {
                return Rows::folded((0..n / 2).filter(used).map(|k| (row(k), row(n - 1 - k), 2 * coef[k])));
            }
            return Rows::plain((0..n).filter(used).map(|k| (row(k), 2 * coef[k])));
        }
        let mut rows = List::new((&[][..], 0));
        let mut at = start;
        let mut below = false;
        for c in coef {
            if *c != 0 {
                below |= ring.below[at];
                rows.push((&ring.data[at * ring.width..][..ring.width], *c));
            }
            at = if at + 1 == slots { 0 } else { at + 1 };
        }
        let positive = match self.sign {
            Sign::Positive => rows.len() <= MOST_AROUND,
            Sign::Mixed => !below,
            Sign::Any => false,
        };
        if positive {
            if let Some(r) = Rows::around(&rows) {
                return r;
            }
        }
        Rows::Plain(rows)
    }

    /// A source row of bytes, followed by [`PADDING`] readable ones: in place, or
    /// collected in `buf` (which holds that many).
    fn samples<'a>(&self, src: &'a VideoFrame, row: usize, buf: &'a mut [u8]) -> &'a [u8] {
        let Source::Bytes { plane, step, at } = self.source else { return buf };
        let n = self.sw;
        let p = &src.planes[plane];
        let data = &p.data[row * p.stride..];
        if step == 1 && data.len() >= n + PADDING {
            // the bytes behind the row are only read, never used
            return &data[..n + PADDING];
        }
        if step == 1 {
            buf[..n].copy_from_slice(&data[..n]);
        } else {
            for (o, s) in buf[..n].iter_mut().zip(data[at..].iter().step_by(step)) {
                *o = *s;
            }
        }
        &buf[..n + PADDING]
    }

    fn filter_row(
        &self,
        tier: cpu::Tier,
        src: &VideoFrame,
        row: usize,
        out: &mut [i16],
        bytes: &mut Vec<u8>,
        words: &mut Vec<i16>,
    ) {
        let line = |p: usize| &src.planes[p].data[row * src.planes[p].stride..];
        let n = self.sw;
        match self.source {
            Source::Neutral => out.fill(1 << 14),
            Source::Bytes { .. } => {
                bytes.resize((n + PADDING).max(bytes.len()), 0);
                let samples = self.samples(src, row, bytes);
                match &*self.h {
                    HPass::Bytes(f) => f.run(tier, samples, out),
                    HPass::Fast { step, chroma } => fast_bilinear(&samples[..n], *step, *chroma, &mut out[..self.dw]),
                    _ => {
                        for (o, s) in out.iter_mut().zip(&samples[..n]) {
                            *o = (*s as i16) << 7;
                        }
                    }
                }
            }
            Source::Alpha { at, step } => {
                words.resize(n.max(words.len()), 0);
                for (o, s) in words[..n].iter_mut().zip(line(at.0)[at.1..].iter().step_by(step)) {
                    *o = (*s as i16) << 6 | (*s as i16) >> 2;
                }
                self.filter_words(tier, &words[..n], out);
            }
            Source::Rgb { r, g, b, step, w, half } => {
                words.resize(n.max(words.len()), 0);
                let o = &mut words[..n];
                let width = src.width;
                let (rl, gl, bl) = (line(r.0), line(g.0), line(b.0));
                if step == 1 {
                    weigh_planar(&rl[..width], &gl[..width], &bl[..width], w, half, o);
                } else {
                    let px = &rl[..width * step];
                    match step {
                        3 => kernels::weigh::<3>(px, [r.1, g.1, b.1], w, half, o),
                        _ => kernels::weigh::<4>(px, [r.1, g.1, b.1], w, half, o),
                    }
                }
                self.filter_words(tier, o, out);
            }
        }
    }

    fn filter_words(&self, tier: cpu::Tier, samples: &[i16], out: &mut [i16]) {
        match &*self.h {
            HPass::Words(a) if a.identity => {
                if self.keeps_14_bits() {
                    out[..samples.len()].copy_from_slice(samples);
                    return;
                }
                for (o, s) in out.iter_mut().zip(samples) {
                    *o = ((*s as i32) << 1).min(32767) as i16;
                }
            }
            HPass::Words(a) => kernels::h16(tier, a, samples, 13, &mut out[..self.dw]),
            // (RGB sources always come with the filter for words)
            _ => out.fill(0),
        }
    }
}

/// [`kernels::weigh`] for pixels in three planes.
fn weigh_planar(r: &[u8], g: &[u8], b: &[u8], k: Weights, half: bool, out: &mut [i16]) {
    let w = k.w.map(|w| w as i32);
    if !half {
        for (((o, r), g), b) in out.iter_mut().zip(r).zip(g).zip(b) {
            let s = *r as i32 * w[0] + *g as i32 * w[1] + *b as i32 * w[2];
            *o = ((s + k.add) >> 9) as i16;
        }
        return;
    }
    for (((o, r), g), b) in out.iter_mut().zip(r.chunks(2)).zip(g.chunks(2)).zip(b.chunks(2)) {
        let sum = |c: &[u8]| c[0] as i32 + c[c.len() - 1] as i32;
        let s = sum(r) * w[0] + sum(g) * w[1] + sum(b) * w[2];
        *o = ((s + 2 * k.add) >> 10) as i16;
    }
}

/// Two taps at 16.16 positions counted from the first sample, weights of 7 bits.
fn fast_bilinear(src: &[u8], step: u32, chroma: bool, out: &mut [i16]) {
    let last = src.len() - 1;
    let mut pos = 0u64;
    for o in out {
        let x = (pos >> 16) as usize;
        let a = (pos as i32 & 0xffff) >> 9;
        *o = if x >= last {
            src[last] as i16 * 128
        } else {
            let (s, t) = (src[x] as i32, src[x + 1] as i32);
            // (the chroma weights add up to 127)
            (if chroma { s * (127 - a) + t * a } else { (s << 7) + (t - s) * a }) as i16
        };
        pos += step as u64;
    }
}
