//! Filters that rearrange fields, frames and blocks without mixing pixels: `telecine`,
//! `tinterlace`, `decimate`, `fieldorder`, `untile`, `scroll`, `pixelize`, and the ones
//! that only relabel frames: `setfield`, `setrange`, `setparams`.
use crate::common::{
    add, band_rows, by_depth, check_known, fmts, like, opt, opt_bool, opt_enum, opt_f64_range, opt_flags,
    opt_i64_range, par_bands, par_rows, planar, planar8, wrap, yuv8_gray, Sample, VideoFilter, YUV10, YUV12, YUV8,
    YUVA10, YUVA12,
};
use fffmpeg_core::{
    rational::rescale, AlphaMode, ColorMatrix, ColorRange, Error, Filter, LinkInfo, Options, PixelFormat, Rational,
    Registry, Result, VideoFrame,
};

fn planes_of(f: &VideoFrame) -> usize {
    (f.format.desc().planes as usize).min(f.planes.len())
}

fn times(r: Rational, num: i64, den: i64) -> Rational {
    Rational::new(r.num.saturating_mul(num), r.den.saturating_mul(den)).reduced()
}

fn same_shape(a: &VideoFrame, b: &VideoFrame) -> bool {
    a.format == b.format && a.width == b.width && a.height == b.height
}

/// Copy the rows `from, from + step, ...` of every plane of `src` to `to, to + dstep, ...`
/// of `dst`, as long as both have rows.
fn copy_rows(dst: &mut VideoFrame, to: usize, dstep: usize, src: &VideoFrame, from: usize, step: usize) {
    let fmt = src.format;
    for p in 0..planes_of(src).min(dst.planes.len()) {
        let rb = fmt.plane_row_bytes(p, src.width);
        let (sh, dh) = (fmt.plane_height(p, src.height), fmt.plane_height(p, dst.height));
        let (sp, dp) = (&src.planes[p], &mut dst.planes[p]);
        for (d, s) in (to..dh).step_by(dstep).zip((from..sh).step_by(step)) {
            dp.data[d * dp.stride..d * dp.stride + rb].copy_from_slice(&sp.data[s * sp.stride..s * sp.stride + rb]);
        }
    }
}

const PARITY: &[(&str, i64)] = &[("top", 0), ("t", 0), ("bottom", 1), ("b", 1)];

// ---------------------------------------------------------------------------------------
// telecine
// ---------------------------------------------------------------------------------------

/// Shows every frame for the number of fields its place in the pattern says. An odd rest
/// is one field, which the output frame shares with the next input frame.
struct Telecine {
    first: usize,
    pattern: Vec<usize>,
    at: usize,
    /// The frame whose last field waits for a partner.
    held: Option<VideoFrame>,
    tb: Rational,
    start: Option<i64>,
    count: i64,
}

fn make_telecine(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("telecine", o, &["first_field", "pattern"])?;
    let first = opt_enum(o, &["first_field"], PARITY, 0)? as usize;
    let spec = opt(o, &["pattern"]).unwrap_or("23");
    let pattern: Vec<usize> = spec
        .chars()
        .map(|c| c.to_digit(10).map(|d| d as usize))
        .collect::<Option<_>>()
        .ok_or_else(|| Error::arg("telecine: Provided pattern includes non-numeric characters."))?;
    if pattern.iter().sum::<usize>() == 0 {
        return Err(Error::arg("telecine: No pattern provided."));
    }
    let tb = Rational::new(1, 25);
    Ok(wrap(Telecine { first, pattern, at: 0, held: None, tb, start: None, count: 0 }))
}

impl Telecine {
    fn emit(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) {
        f.time_base = self.tb;
        f.pts = Some(self.start.unwrap_or(0) + self.count);
        f.duration = 1;
        self.count += 1;
        out.push(f);
    }
}

impl VideoFilter for Telecine {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        if input.frame_rate.num <= 0 || input.frame_rate.den <= 0 {
            return Err(Error::arg("telecine: The input needs a constant frame rate"));
        }
        // `pattern.len()` frames become as many as half the fields they are shown for
        let (n, fields) = (self.pattern.len() as i64, self.pattern.iter().sum::<usize>() as i64);
        let mut o = input.clone();
        o.frame_rate = times(input.frame_rate, fields, 2 * n);
        o.time_base = Rational::new(o.frame_rate.den, o.frame_rate.num);
        self.tb = o.time_base;
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.start.is_none() {
            self.start = Some(frame.pts.map_or(0, |p| rescale(p, frame.time_base, self.tb)));
        }
        let mut fields = self.pattern[self.at];
        self.at = (self.at + 1) % self.pattern.len();
        if fields == 0 {
            return Ok(());
        }
        if let Some(held) = self.held.take() {
            if same_shape(&held, &frame) {
                let mut o = frame.clone();
                copy_rows(&mut o, self.first, 2, &held, self.first, 2);
                self.emit(o, out);
                fields -= 1;
            }
        }
        for _ in 0..fields / 2 {
            self.emit(frame.clone(), out);
        }
        if fields % 2 == 1 {
            self.held = Some(frame);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// tinterlace
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Interlacing {
    Merge,
    DropEven,
    DropOdd,
    Pad,
    InterleaveTop,
    InterleaveBottom,
    InterlaceX2,
    MergeX2,
}

struct TInterlace {
    mode: Interlacing,
    /// Length of an output frame.
    len: i64,
    prev: Option<VideoFrame>,
    n: u64,
    in_tb: Rational,
    tb: Rational,
}

fn make_tinterlace(o: &Options) -> Result<Box<dyn Filter>> {
    use Interlacing::*;
    check_known("tinterlace", o, &["mode"])?;
    const MODES: &[(&str, i64)] = &[
        ("merge", 0),
        ("drop_even", 1),
        ("drop_odd", 2),
        ("pad", 3),
        ("interleave_top", 4),
        ("interleave_bottom", 5),
        ("interlacex2", 6),
        ("mergex2", 7),
    ];
    let all = [Merge, DropEven, DropOdd, Pad, InterleaveTop, InterleaveBottom, InterlaceX2, MergeX2];
    let mode = all[opt_enum(o, &["mode"], MODES, 0)? as usize];
    let tb = Rational::new(1, 25);
    Ok(wrap(TInterlace { mode, len: 1, prev: None, n: 0, in_tb: tb, tb }))
}

impl VideoFilter for TInterlace {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[&yuv8_gray(), YUV10, YUV12, YUVA10, YUVA12]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        use Interlacing::*;
        let mut o = input.clone();
        if matches!(self.mode, Merge | Pad | MergeX2) {
            o.height *= 2;
            o.sar = times(input.sar, 2, 1);
        }
        match self.mode {
            Pad | MergeX2 => {}
            InterlaceX2 => {
                o.time_base = times(input.time_base, 1, 2);
                o.frame_rate = times(input.frame_rate, 2, 1);
            }
            _ => {
                o.time_base = times(input.time_base, 2, 1);
                o.frame_rate = times(input.frame_rate, 1, 2);
            }
        }
        (self.in_tb, self.tb) = (input.time_base, o.time_base);
        self.len = if o.frame_rate.is_valid() { rescale(1, o.frame_rate.inv(), self.tb).max(1) } else { 1 };
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        use Interlacing::*;
        if self.prev.as_ref().is_some_and(|p| !same_shape(p, &frame)) {
            self.prev = None;
        }
        let (tb, len) = (self.tb, self.len);
        // a frame in the output's time, twice as high if asked for
        let blank = |src: &VideoFrame, double: bool| {
            let mut o = VideoFrame::new(src.format, src.width, src.height * if double { 2 } else { 1 });
            o.copy_props(src);
            if double {
                o.sar = times(src.sar, 2, 1);
            }
            stamp(&mut o, src, tb, len);
            o
        };
        let odd = self.n % 2 == 1;
        self.n += 1;
        match self.mode {
            // These, too, let a frame go only when the next one is there (so the last one
            // of an odd number is lost).
            Pad => {
                let Some(frame) = self.prev.replace(frame) else { return Ok(()) };
                let odd = !odd;
                let mut o = blank(&frame, true);
                // the other lines are black, and next to transparent
                let black: &[u8] = if frame.format.is_yuv() && !frame.color.is_full() {
                    &[16, 128, 128, 16]
                } else {
                    &[0, 128, 128, 16]
                };
                for p in 0..planes_of(&o) {
                    let v = if frame.format.is_yuv() || p == 0 || p == 3 { black[p] } else { 0 };
                    by_depth!(frame.format, T => {
                        T::row_mut(&mut o.planes[p].data).fill(T::put((v as i32) << (frame.format.desc().depth - 8)));
                    });
                }
                copy_rows(&mut o, odd as usize, 2, &frame, 0, 1);
                out.push(o);
            }
            DropEven | DropOdd => {
                // (counted from one: "even" frames are the second of each pair)
                let Some(first) = self.prev.take() else {
                    self.prev = Some(frame);
                    return Ok(());
                };
                let src = if self.mode == DropOdd { frame } else { first };
                let mut o = src.clone();
                stamp(&mut o, &src, tb, len);
                out.push(o);
            }
            MergeX2 | InterlaceX2 | Merge | InterleaveTop | InterleaveBottom => {
                let Some(prev) = self.prev.take() else {
                    self.prev = Some(frame);
                    return Ok(());
                };
                match self.mode {
                    Merge => {
                        let mut o = blank(&prev, true);
                        copy_rows(&mut o, 0, 2, &prev, 0, 1);
                        copy_rows(&mut o, 1, 2, &frame, 0, 1);
                        out.push(o);
                    }
                    MergeX2 => {
                        // frames 0, 2, 4 ... stay on the upper lines
                        let mut o = blank(&prev, true);
                        copy_rows(&mut o, !odd as usize, 2, &prev, 0, 1);
                        copy_rows(&mut o, odd as usize, 2, &frame, 0, 1);
                        out.push(o);
                        self.prev = Some(frame);
                    }
                    InterlaceX2 => {
                        let mut a = prev.clone();
                        stamp(&mut a, &prev, tb, len);
                        let mut b = prev.clone();
                        copy_rows(&mut b, 1, 2, &frame, 1, 2);
                        b.time_base = tb;
                        // half way between the two frames
                        b.pts = prev.pts.zip(frame.pts).map(|(p, q)| p.saturating_add(q));
                        b.duration = a.duration;
                        out.push(a);
                        out.push(b);
                        self.prev = Some(frame);
                    }
                    _ => {
                        let mut o = prev.clone();
                        stamp(&mut o, &prev, tb, len);
                        let line = (self.mode == InterleaveTop) as usize;
                        copy_rows(&mut o, line, 2, &frame, line, 2);
                        out.push(o);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Give `f` the time of `src` in time base `tb`.
fn stamp(f: &mut VideoFrame, src: &VideoFrame, tb: Rational, len: i64) {
    f.time_base = tb;
    f.pts = src.pts.map(|p| rescale(p, src.time_base, tb));
    f.duration = len;
}

// ---------------------------------------------------------------------------------------
// decimate
// ---------------------------------------------------------------------------------------

/// Drops one frame of every `cycle`: the best duplicate, else the last frame that starts a
/// scene, else the one that differs least from its predecessor.
struct Decimate {
    cycle: usize,
    dup: f64,
    scene: f64,
    block: (usize, usize),
    chroma: bool,
    queue: Vec<(VideoFrame, u64, u64)>,
    prev: Option<VideoFrame>,
    tb: Rational,
    next: Option<i64>,
}

fn make_decimate(o: &Options) -> Result<Box<dyn Filter>> {
    const NAMES: &[&str] = &["cycle", "dupthresh", "scthresh", "blockx", "blocky", "ppsrc", "chroma", "mixed"];
    check_known("decimate", o, NAMES)?;
    for name in ["ppsrc", "mixed"] {
        if opt_bool(o, &[name], false)? {
            return Err(Error::unsupported(format!("decimate: {name}=1 is not supported")));
        }
    }
    let block = |name: &str| -> Result<usize> {
        let v = opt_i64_range(o, &[name], 32, 4, 512)? as usize;
        if !v.is_power_of_two() {
            return Err(Error::arg("decimate: blockx and blocky settings must be power of two"));
        }
        Ok(v)
    };
    Ok(wrap(Decimate {
        cycle: opt_i64_range(o, &["cycle"], 5, 2, 25)? as usize,
        dup: opt_f64_range(o, &["dupthresh"], 1.1, 0.0, 100.0)?,
        scene: opt_f64_range(o, &["scthresh"], 15.0, 0.0, 100.0)?,
        block: (block("blockx")?, block("blocky")?),
        chroma: opt_bool(o, &["chroma"], true)?,
        queue: Vec::new(),
        prev: None,
        tb: Rational::new(1, 25),
        next: None,
    }))
}

impl Decimate {
    /// The largest difference of a block (blocks overlap by half) and that of the picture.
    fn metrics(&self, a: &VideoFrame, b: &VideoFrame) -> (u64, u64) {
        let (hx, hy) = (self.block.0 / 2, self.block.1 / 2);
        let (nx, ny) = (a.width.div_ceil(hx), a.height.div_ceil(hy));
        let mut cells = vec![0u64; nx * ny];
        let fmt = a.format;
        let planes = if self.chroma { planes_of(a).min(3) } else { 1 };
        for p in 0..planes {
            let (w, h) = (fmt.plane_width(p, a.width), fmt.plane_height(p, a.height));
            let chroma = p > 0 && fmt.is_yuv();
            let (cx, cy) = match chroma {
                true => (hx >> fmt.desc().log2_cw, hy >> fmt.desc().log2_ch),
                false => (hx, hy),
            };
            let (cx, cy) = (cx.max(1), cy.max(1));
            for y in 0..h {
                let (ra, rb) = (&a.planes[p], &b.planes[p]);
                let ra = &ra.data[y * ra.stride..y * ra.stride + w];
                let rb = &rb.data[y * rb.stride..y * rb.stride + w];
                let row = (y / cy).min(ny - 1) * nx;
                for (i, (x, z)) in ra.chunks(cx).zip(rb.chunks(cx)).enumerate() {
                    let sad: u32 = x.iter().zip(z).map(|(x, z)| x.abs_diff(*z) as u32).sum();
                    cells[row + i.min(nx - 1)] += sad as u64;
                }
            }
        }
        let mut most = 0;
        for y in 0..ny.saturating_sub(1).max(1) {
            for x in 0..nx.saturating_sub(1).max(1) {
                let at = |x: usize, y: usize| if x < nx && y < ny { cells[y * nx + x] } else { 0 };
                most = most.max(at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1));
            }
        }
        (most, cells.iter().sum())
    }
    fn send(&mut self, skip: Option<usize>, out: &mut Vec<VideoFrame>) {
        for (i, (mut f, ..)) in std::mem::take(&mut self.queue).into_iter().enumerate() {
            if Some(i) == skip {
                continue;
            }
            let pts = match self.next {
                Some(n) => n,
                None => f.pts.map_or(0, |p| rescale(p, f.time_base, self.tb)),
            };
            self.next = Some(pts + 1);
            f.pts = Some(pts);
            f.time_base = self.tb;
            f.duration = 1;
            out.push(f);
        }
    }
}

impl VideoFilter for Decimate {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[YUV8, &[PixelFormat::Gray8]]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        if input.frame_rate.num <= 0 || input.frame_rate.den <= 0 {
            return Err(Error::arg("decimate: The input needs a constant frame rate; current rate of 1/0 is invalid"));
        }
        let mut o = input.clone();
        o.frame_rate = times(input.frame_rate, self.cycle as i64 - 1, self.cycle as i64);
        o.time_base = Rational::new(o.frame_rate.den, o.frame_rate.num);
        self.tb = o.time_base;
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (block, total) = match &self.prev {
            Some(p) if same_shape(p, &frame) => self.metrics(p, &frame),
            _ => (u64::MAX, u64::MAX),
        };
        self.prev = Some(frame.clone());
        self.queue.push((frame, block, total));
        if self.queue.len() < self.cycle {
            return Ok(());
        }
        let limit = |per_cent: f64, w: usize, h: usize| (per_cent / 100.0 * (w * h) as f64 * 255.0) as u64;
        let f = &self.queue[0].0;
        let dup = limit(self.dup, self.block.0, self.block.1);
        let scene = limit(self.scene, f.width, f.height);
        let lowest = (0..self.queue.len()).min_by_key(|i| self.queue[*i].1).unwrap_or(0);
        let drop = if self.queue[lowest].1 < dup {
            lowest
        } else {
            (0..self.queue.len()).rev().find(|i| self.queue[*i].2 > scene).unwrap_or(lowest)
        };
        self.send(Some(drop), out);
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        self.send(None, out);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// fieldorder and the labelling filters
// ---------------------------------------------------------------------------------------

/// Changes the field order of interlaced frames by moving the picture one line.
struct FieldOrder {
    tff: bool,
}

impl VideoFilter for FieldOrder {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        // lines are moved by one: no format whose chroma lines are shared by two of them
        use PixelFormat::*;
        let mut v = vec![Yuyv422, Uyvy422];
        v.extend(planar().into_iter().filter(|f| f.desc().log2_ch == 0));
        v.extend([Rgb24, Bgr24, Rgba, Bgra, Argb, Abgr, Bgr0, Rgb0]);
        Some(v)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let want = if self.tff { FIELD_TOP } else { FIELD_BOTTOM };
        if frame.field == 0 || frame.field == want {
            out.push(frame);
            return Ok(());
        }
        let mut o = like(&frame);
        o.field = want;
        let fmt = frame.format;
        for p in 0..planes_of(&frame) {
            let (rb, h) = (fmt.plane_row_bytes(p, frame.width), fmt.plane_height(p, frame.height));
            let src = &frame.planes[p];
            let tff = self.tff;
            par_rows(&mut o.planes[p], h, |y, row| {
                // the line that has no source repeats the nearest of its own field
                let s = match tff {
                    true if y + 1 < h => y + 1,
                    true => y.saturating_sub(1),
                    false if y > 0 => y - 1,
                    false => 1.min(h - 1),
                };
                row[..rb].copy_from_slice(&src.data[s * src.stride..s * src.stride + rb]);
            });
        }
        out.push(o);
        Ok(())
    }
}

const FIELD_TOP: u8 = 1;
const FIELD_BOTTOM: u8 = 2;

/// `setfield`, `setrange`, `setparams`: `None` leaves a property as it is.
#[derive(Default)]
struct SetProps {
    field: Option<u8>,
    range: Option<ColorRange>,
    matrix: Option<ColorMatrix>,
    primaries: Option<u8>,
    transfer: Option<u8>,
    chroma_loc: Option<u8>,
    alpha: Option<AlphaMode>,
}

impl VideoFilter for SetProps {
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let mut o = input.clone();
        self.apply(&mut o.color);
        Ok(o)
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        self.apply(&mut frame.color);
        if let Some(f) = self.field {
            frame.field = f;
        }
        if let Some(c) = self.chroma_loc {
            frame.chroma_loc = c;
        }
        frame.alpha = self.alpha.unwrap_or(frame.alpha);
        out.push(frame);
        Ok(())
    }
}

impl SetProps {
    fn apply(&self, c: &mut fffmpeg_core::ColorInfo) {
        c.range = self.range.unwrap_or(c.range);
        c.matrix = self.matrix.unwrap_or(c.matrix);
        c.primaries = self.primaries.unwrap_or(c.primaries);
        c.transfer = self.transfer.unwrap_or(c.transfer);
    }
}

fn field_option(o: &Options, name: &str) -> Result<Option<u8>> {
    let v = opt_enum(o, &[name], &[("auto", -1), ("bff", 0), ("tff", 1), ("prog", 2)], -1)?;
    Ok(match v {
        0 => Some(FIELD_BOTTOM),
        1 => Some(FIELD_TOP),
        2 => Some(0),
        _ => None,
    })
}

fn range_option(o: &Options) -> Result<Option<ColorRange>> {
    const NAMES: &[(&str, i64)] = &[
        ("auto", -1),
        ("unspecified", 0),
        ("unknown", 0),
        ("limited", 1),
        ("tv", 1),
        ("mpeg", 1),
        ("full", 2),
        ("pc", 2),
        ("jpeg", 2),
    ];
    Ok(match opt_enum(o, &["range"], NAMES, -1)? {
        0 => Some(ColorRange::Unspecified),
        1 => Some(ColorRange::Limited),
        2 => Some(ColorRange::Full),
        _ => None,
    })
}

const PRIMARIES: &[(&str, i64)] = &[
    ("auto", -1),
    ("bt709", 1),
    ("unknown", 2),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("film", 8),
    ("bt2020", 9),
    ("smpte428", 10),
    ("smpte431", 11),
    ("smpte432", 12),
    ("jedec-p22", 22),
    ("ebu3213", 22),
];
const TRANSFERS: &[(&str, i64)] = &[
    ("auto", -1),
    ("bt709", 1),
    ("unknown", 2),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("linear", 8),
    ("log100", 9),
    ("log316", 10),
    ("iec61966-2-4", 11),
    ("bt1361e", 12),
    ("iec61966-2-1", 13),
    ("bt2020-10", 14),
    ("bt2020-12", 15),
    ("smpte2084", 16),
    ("smpte428", 17),
    ("arib-std-b67", 18),
];
const CHROMA_LOCATIONS: &[(&str, i64)] = &[
    ("auto", -1),
    ("unspecified", 0),
    ("unknown", 0),
    ("left", 1),
    ("center", 2),
    ("topleft", 3),
    ("top", 4),
    ("bottomleft", 5),
    ("bottom", 6),
];
const ALPHA_MODES: &[(&str, i64)] =
    &[("auto", -1), ("unspecified", 0), ("unknown", 0), ("premultiplied", 1), ("straight", 2)];
const SETPARAMS: &[&str] =
    &["field_mode", "range", "color_primaries", "color_trc", "colorspace", "chroma_location", "alpha_mode"];

fn make_setparams(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("setparams", o, SETPARAMS)?;
    let code = |name: &str, table: &[(&str, i64)]| -> Result<Option<u8>> {
        Ok(u8::try_from(opt_enum(o, &[name], table, -1)?).ok())
    };
    let matrix = match opt(o, &["colorspace"]) {
        None | Some("auto") => None,
        Some(v) => Some(
            ColorMatrix::parse(v)
                .ok_or_else(|| Error::arg(format!("setparams: invalid value '{v}' for option 'colorspace'")))?,
        ),
    };
    Ok(wrap(SetProps {
        field: field_option(o, "field_mode")?,
        range: range_option(o)?,
        matrix,
        primaries: code("color_primaries", PRIMARIES)?,
        transfer: code("color_trc", TRANSFERS)?,
        chroma_loc: code("chroma_location", CHROMA_LOCATIONS)?,
        alpha: match code("alpha_mode", ALPHA_MODES)? {
            None => None,
            Some(0) => Some(AlphaMode::Unspecified),
            Some(1) => Some(AlphaMode::Premultiplied),
            Some(_) => Some(AlphaMode::Straight),
        },
    }))
}

// ---------------------------------------------------------------------------------------
// untile, scroll, pixelize
// ---------------------------------------------------------------------------------------

/// Cuts a frame into the pictures of a grid, which follow each other in its time.
struct Untile {
    cols: usize,
    rows: usize,
    tb: Rational,
    /// From one tile to the next.
    step: i64,
}

/// The largest time that goes into both `a` and `b` a whole number of times.
fn common_tick(a: Rational, b: Rational) -> Rational {
    let (mut x, mut y) = (a.num as i128 * b.den as i128, b.num as i128 * a.den as i128);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    let (mut n, mut d) = (x.max(1), a.den as i128 * b.den as i128);
    let (mut p, mut q) = (n, d);
    while q != 0 {
        (p, q) = (q, p % q);
    }
    (n, d) = (n / p, d / p);
    if d > i32::MAX as i128 {
        return if a.as_f64() < b.as_f64() { a } else { b };
    }
    Rational::new(n as i64, d as i64)
}

impl VideoFilter for Untile {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar8())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let d = input.pix_fmt.desc();
        let (w, h) = (input.width / self.cols, input.height / self.rows);
        if input.width % self.cols != 0 || input.height % self.rows != 0 {
            return Err(Error::arg(format!(
                "untile: Input resolution {}x{} not multiple of layout {}x{}.",
                input.width, input.height, self.cols, self.rows
            )));
        }
        if w % (1usize << d.log2_cw) != 0 || h % (1usize << d.log2_ch) != 0 {
            return Err(Error::arg("untile: the tiles do not start on whole chroma samples"));
        }
        let n = (self.cols * self.rows) as i64;
        let mut o = input.clone();
        (o.width, o.height) = (w, h);
        o.frame_rate = times(input.frame_rate, n, 1);
        // a clock that has a tick for every tile
        o.time_base = if input.frame_rate.is_valid() {
            common_tick(input.time_base, o.frame_rate.inv())
        } else {
            times(input.time_base, 1, n)
        };
        self.tb = o.time_base;
        self.step = if o.frame_rate.is_valid() { rescale(1, o.frame_rate.inv(), self.tb).max(1) } else { 1 };
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let n = self.cols * self.rows;
        let (w, h) = (frame.width / self.cols, frame.height / self.rows);
        for i in 0..n {
            let mut o = VideoFrame::new(frame.format, w, h);
            o.copy_props(&frame);
            o.time_base = self.tb;
            o.pts = frame.pts.map(|p| rescale(p, frame.time_base, self.tb).saturating_add(i as i64 * self.step));
            // (as many ticks as the whole picture had, whatever they are worth now)
            o.duration = frame.duration.max(1);
            for p in 0..planes_of(&frame) {
                let (rb, rows) = (frame.format.plane_row_bytes(p, w), frame.format.plane_height(p, h));
                let (x, y) = ((i % self.cols) * rb, (i / self.cols) * rows);
                let (sp, dp) = (&frame.planes[p], &mut o.planes[p]);
                for r in 0..rows {
                    let s = (y + r) * sp.stride + x;
                    dp.data[r * dp.stride..r * dp.stride + rb].copy_from_slice(&sp.data[s..s + rb]);
                }
            }
            out.push(o);
        }
        Ok(())
    }
}

/// Speed and place in parts of the picture; the place on the way is kept in pixels.
struct Scroll {
    speed: (f32, f32),
    start: (f32, f32),
    pos: Option<(f32, f32)>,
}

impl VideoFilter for Scroll {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let mut o = like(&frame);
        // (a position left of zero is cut towards zero, too)
        let place = |pos: f32, n: usize| (pos as i64).rem_euclid(n as i64) as usize;
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let pos = self.pos.unwrap_or((self.start.0 * fw, self.start.1 * fh));
        let (dx, dy) = (place(pos.0, frame.width), place(pos.1, frame.height));
        for p in 0..planes_of(&frame) {
            let (w, h) = (fmt.plane_width(p, frame.width), fmt.plane_height(p, frame.height));
            let (cw, ch) =
                if fmt.is_yuv() && (p == 1 || p == 2) { (fmt.desc().log2_cw, fmt.desc().log2_ch) } else { (0, 0) };
            let (dx, dy) = (dx.div_ceil(1 << cw) % w, dy.div_ceil(1 << ch) % h);
            let src = &frame.planes[p];
            by_depth!(fmt, T => par_rows(&mut o.planes[p], h, |y, row| {
                let (s, row) = (T::line(src, (y + dy) % h, w), T::row_mut(row));
                row[..w - dx].copy_from_slice(&s[dx..]);
                row[w - dx..w].copy_from_slice(&s[..dx]);
            }));
        }
        // (rounded once, as ffmpeg's arm64 build does it)
        let step = |pos: f32, speed: f32, n: f32| speed.mul_add(n, pos) % n;
        self.pos = Some((step(pos.0, self.speed.0, fw), step(pos.1, self.speed.1, fh)));
        out.push(o);
        Ok(())
    }
}

fn make_scroll(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("scroll", o, &["horizontal", "h", "vertical", "v", "hpos", "vpos"])?;
    let num = |names: &[&str], lo: f64| opt_f64_range(o, names, 0.0, lo, 1.0).map(|v| v as f32);
    Ok(wrap(Scroll {
        speed: (num(&["horizontal", "h"], -1.0)?, num(&["vertical", "v"], -1.0)?),
        // the start position counts from the other side
        pos: None,
        start: ((1.0 - num(&["hpos"], 0.0)?) % 1.0, (1.0 - num(&["vpos"], 0.0)?) % 1.0),
    }))
}

struct Pixelize {
    block: (usize, usize),
    mode: i64,
    planes: i64,
}

impl VideoFilter for Pixelize {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        for p in 0..planes_of(&frame) {
            if self.planes & (1 << p) == 0 {
                continue;
            }
            let (w, h) = (fmt.plane_width(p, frame.width), fmt.plane_height(p, frame.height));
            // whole chroma samples: blocks cover the same part of the picture in every plane
            let (cw, ch) =
                if fmt.is_yuv() && (p == 1 || p == 2) { (fmt.desc().log2_cw, fmt.desc().log2_ch) } else { (0, 0) };
            let (fw, fh) = if fmt.is_yuv() { (fmt.desc().log2_cw, fmt.desc().log2_ch) } else { (0, 0) };
            let size = |n: usize, whole: u8, here: u8| (n >> whole << (whole - here)).max(1);
            let (bw, bh) = (size(self.block.0, fw as u8, cw as u8), size(self.block.1, fh as u8, ch as u8));
            let mode = self.mode;
            let plane = &mut frame.planes[p];
            let stride = plane.stride;
            by_depth!(fmt, T => par_bands(plane, h, bh * band_rows(h).div_ceil(bh), |_, band| {
                for rows in band.chunks_mut(bh * stride) {
                    let n = rows.len().div_ceil(stride);
                    let (rows, stride) = (T::row_mut(rows), stride / size_of::<T>());
                    for x in (0..w).step_by(bw) {
                        let end = (x + bw).min(w);
                        let block = (0..n).flat_map(|y| rows[y * stride + x..y * stride + end].iter().map(|v| v.get()));
                        let v = match mode {
                            1 => block.min().unwrap_or(0),
                            2 => block.max().unwrap_or(0),
                            _ => (block.map(|v| v as i64).sum::<i64>() / ((end - x) * n) as i64) as i32,
                        };
                        for y in 0..n {
                            rows[y * stride + x..y * stride + end].fill(T::put(v));
                        }
                    }
                }
            }));
        }
        out.push(frame);
        Ok(())
    }
}

fn make_pixelize(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("pixelize", o, &["width", "w", "height", "h", "mode", "m", "planes", "p"])?;
    Ok(wrap(Pixelize {
        block: (
            opt_i64_range(o, &["width", "w"], 16, 1, 1024)? as usize,
            opt_i64_range(o, &["height", "h"], 16, 1, 1024)? as usize,
        ),
        mode: opt_enum(o, &["mode", "m"], &[("avg", 0), ("min", 1), ("max", 2)], 0)?,
        planes: opt_flags(o, &["planes", "p"], &[], 15)?,
    }))
}

pub fn register(reg: &mut Registry) {
    add(reg, "telecine", "Apply a telecine pattern.", &["first_field", "pattern"], make_telecine);
    add(reg, "tinterlace", "Perform temporal field interlacing.", &["mode"], make_tinterlace);
    add(
        reg,
        "decimate",
        "Decimate frames (post field matching filter).",
        &["cycle", "dupthresh", "scthresh", "blockx", "blocky", "ppsrc", "chroma", "mixed"],
        make_decimate,
    );
    add(reg, "fieldorder", "Set the field order.", &["order"], |o| {
        check_known("fieldorder", o, &["order"])?;
        Ok(wrap(FieldOrder { tff: opt_enum(o, &["order"], &[("bff", 0), ("tff", 1)], 1)? == 1 }))
    });
    add(reg, "setfield", "Force field for the output video frame.", &["mode"], |o| {
        check_known("setfield", o, &["mode"])?;
        Ok(wrap(SetProps { field: field_option(o, "mode")?, ..SetProps::default() }))
    });
    add(reg, "setrange", "Force color range for the output video frame.", &["range"], |o| {
        check_known("setrange", o, &["range"])?;
        Ok(wrap(SetProps { range: range_option(o)?, ..SetProps::default() }))
    });
    let what = "Force field, or color property for the output video frame.";
    add(reg, "setparams", what, SETPARAMS, make_setparams);
    add(reg, "untile", "Untile a frame into a sequence of frames.", &["layout"], |o| {
        check_known("untile", o, &["layout"])?;
        let spec = opt(o, &["layout"]).unwrap_or("6x5");
        let bad = || Error::arg(format!("untile: invalid layout '{spec}'"));
        let (c, r) = spec.split_once('x').ok_or_else(bad)?;
        let num = |s: &str| s.parse::<usize>().ok().filter(|v| (1..=1024).contains(v)).ok_or_else(bad);
        Ok(wrap(Untile { cols: num(c)?, rows: num(r)?, tb: Rational::new(1, 25), step: 1 }))
    });
    add(reg, "scroll", "Scroll input video.", &["horizontal", "vertical", "hpos", "vpos"], make_scroll);
    add(reg, "pixelize", "Pixelize video.", &["width", "height", "mode", "planes"], make_pixelize);
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat::*;

    #[test]
    fn match_ffmpeg() {
        for (name, args) in [
            ("telecine", ""),
            ("telecine", "pattern=32:first_field=b"),
            ("telecine", "pattern=2332"),
            ("tinterlace", "merge"),
            ("tinterlace", "drop_even"),
            ("tinterlace", "drop_odd"),
            ("tinterlace", "pad"),
            ("tinterlace", "interleave_top"),
            ("tinterlace", "interleave_bottom"),
            ("tinterlace", "interlacex2"),
            ("tinterlace", "mergex2"),
            ("decimate", "cycle=3"),
            ("decimate", "blockx=16:blocky=8:cycle=4:scthresh=2"),
            ("scroll", "h=0.13:v=-0.21:hpos=0.4"),
            ("pixelize", ""),
            ("pixelize", "7:5:max"),
            ("pixelize", "9:6:min:planes=5"),
            ("untile", "2x2"),
            ("setfield", "tff"),
        ] {
            if (name, args) == ("tinterlace", "pad") && differs_before_8("tinterlace=pad") {
                continue;
            }
            for fmt in [Yuv420p, Yuv444p, Gray8] {
                let frames = clip(fmt, 64, 48, 9);
                let spec = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
                let ours = run_ok(name, args, frames.clone());
                let (w, h) = (ours[0].width, ours[0].height);
                let Some(theirs) = ffmpeg_vf_ex(&spec, &frames, fmt, w, h, &[]) else { return };
                assert_eq!(ours.len(), theirs.len(), "{spec} {fmt}");
                for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
                    assert!(same_pixels(a, b), "{spec} {fmt}: frame {i} differs");
                }
            }
        }
    }

    #[test]
    fn field_order_moves_by_a_line() {
        let f = clip(Gray8, 8, 6, 1);
        let col = |f: &fffmpeg_core::VideoFrame| (0..6).map(|y| f.planes[0].row(y)[0]).collect::<Vec<_>>();
        let src = col(&f[0]);
        assert_eq!(col(&run_ok("fieldorder", "bff", f.clone())[0]), src);
        let tff = run_ok("setfield", "tff", f);
        let bff = run_ok("fieldorder", "bff", tff);
        assert_eq!(col(&bff[0]), [src[1], src[0], src[1], src[2], src[3], src[4]]);
        let src = col(&bff[0]);
        let back = run_ok("fieldorder", "tff", bff);
        assert_eq!(col(&back[0]), [src[1], src[2], src[3], src[4], src[5], src[4]]);
    }
}
