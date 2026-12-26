//! The encoder.
//!
//! | option | values | default |
//! |---|---|---|
//! | `level` | 0, 1, 3 | 3 |
//! | `coder` | `rice` (0), `range_def` (-2), `range_tab` (2), `ac` (1, the same) | `rice` for 8 bits, else `range_tab` |
//! | `context` | 0 (small model), 1 (large model) | 0 |
//! | `slices` | a product `x * y` with `y <= x <= 2 y` | about one per 100,000 pixels |
//! | `slicecrc` | 0, 1 | 1 in version 3 |
//! | `g` | distance of key frames | 12 |
//! | `qtable` | `default` (-1), `8bit` (0), `greater8bit` (1) | by depth |
//! | `remap_mode`, `remap_optimizer` | accepted, only matter for floating point video | |
use crate::config::{crc, slice_raster, standard_sets, Config};
use crate::golomb::{BitWriter, VlcState, LOG2_RUN};
use crate::line::{analyse, use_custom_table, Cell, Rect, Rows, Sample, States, Stream, LEFT};
use crate::range::{Context, RangeEncoder, Transitions, FRESH};
use fffmpeg_core::rational::rescale;
use fffmpeg_core::{
    CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Options, Packet, PixelFormat, Rational, Result,
    VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;

/// Upper limit for the pictures waiting to be encoded together, in bytes.
const MAX_WAITING: usize = 256 << 20;

/// An integer or one of the names of an option.
fn choice(o: &Options, key: &str, names: &[(&str, i64)], range: std::ops::RangeInclusive<i64>) -> Result<Option<i64>> {
    let Some(text) = o.get(key) else { return Ok(None) };
    let text = text.trim();
    let named = names.iter().find(|(n, _)| *n == text).map(|&(_, v)| v);
    let v = named
        .or_else(|| text.parse().ok())
        .ok_or_else(|| Error::arg(format!("ffv1: invalid value '{text}' for {key}")))?;
    if !range.contains(&v) {
        return Err(Error::arg(format!("ffv1: {key} {v} is out of range ({}-{})", range.start(), range.end())));
    }
    Ok(Some(v))
}

pub struct Ffv1Encoder {
    params: CodecParameters,
    time_base: Rational,
    stream: Stream,
    /// Quantisation table set used for all planes.
    set: usize,
    gop: u64,
    cells: Vec<Cell>,
    /// The states of the slices after the last frame encoded.
    states: Vec<Vec<States>>,
    /// Frames encoded together.
    batch: usize,
    parallel: bool,
    pool: Option<rayon::ThreadPool>,
    waiting: Vec<VideoFrame>,
    /// Number of the first waiting frame.
    first: u64,
    queue: VecDeque<Packet>,
    flushed: bool,
}

/// Encoder factory registered for [`CodecId::Ffv1`].
pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(Ffv1Encoder::new(cfg)?))
}

impl Ffv1Encoder {
    pub fn new(cfg: &EncoderConfig) -> Result<Ffv1Encoder> {
        let p = &cfg.params;
        let o = &cfg.options;
        if p.width == 0 || p.height == 0 || p.width > 65535 || p.height > 65535 {
            return Err(Error::arg(format!("ffv1: invalid picture size {}x{}", p.width, p.height)));
        }
        let format = p.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
        let mut c = Config::for_format(format)
            .ok_or_else(|| Error::arg(format!("ffv1: pixel format {} is not supported", format.name())))?;

        let slices = choice(o, "slices", &[], 0..=crate::config::MAX_SLICES as i64)?.unwrap_or(0) as u32;
        let check = choice(o, "slicecrc", &[], -1..=2)?.unwrap_or(-1);
        let level = match o.get("level").map(str::trim) {
            None | Some("-99") => None,
            Some(l) => Some(l.parse::<i64>().map_err(|_| Error::arg(format!("ffv1: invalid level '{l}'")))?),
        };
        if check == 2 || level.is_some_and(|l| l == 2 || l == 4) {
            return Err(Error::arg("ffv1: versions 2 and 4 of the format are experimental and not supported"));
        }
        c.version = match level {
            Some(v @ (0 | 1)) if check != 1 => v as u32,
            None | Some(0 | 1 | 3) => 3,
            Some(l) => return Err(Error::arg(format!("ffv1: unknown level {l} (0, 1, 3)"))),
        };
        if c.version == 0 && c.bits > 8 {
            return Err(Error::arg("ffv1: more than 8 bits per sample need level 1 or 3"));
        }
        if c.version < 3 && slices > 1 {
            return Err(Error::arg("ffv1: slices need level 3"));
        }
        c.crc = c.version >= 3 && check != 0;
        let coders = [("rice", 0), ("range_def", -2), ("range_tab", 2), ("ac", 1)];
        match choice(o, "coder", &coders, -2..=2)?.unwrap_or(0) {
            0 if c.bits <= 8 => c.coder = 0,
            -2 => c.coder = 1,
            -1 => return Err(Error::arg("ffv1: unknown coder -1")),
            _ => use_custom_table(&mut c),
        }
        let tables = [("default", -1), ("8bit", 0), ("greater8bit", 1)];
        match choice(o, "qtable", &tables, -1..=2)?.unwrap_or(-1) {
            -1 => {}
            1 => c.sets = standard_sets(1),
            _ => c.sets = standard_sets(0),
        }
        let set = choice(o, "context", &[], 0..=1)?.unwrap_or(0) as usize;
        if c.version < 3 {
            // no choice inside the stream: the set sent is the one used
            c.sets.swap(0, set);
            c.sets.truncate(1);
        }
        let set = if c.version < 3 { 0 } else { set };
        choice(o, "remap_mode", &[("auto", -1), ("off", 0), ("dualrle", 1), ("flipdualrle", 2)], -1..=2)?;
        choice(o, "remap_optimizer", &[], 0..=5)?;
        let gop = o.get_parsed::<i64>("g")?.unwrap_or(12).max(1) as u64;
        c.intra = gop == 1 && c.version >= 3;
        if c.version >= 3 {
            (c.h_slices, c.v_slices) = slice_raster(&c, p.width, p.height, slices).ok_or_else(|| {
                Error::arg(format!(
                    "ffv1: {slices} slices are not possible for {}x{} (try 4, 6, 9, 12, 16, 20, 24, ...)",
                    p.width, p.height
                ))
            })?;
        }
        let cells: Vec<Cell> =
            (0..c.v_slices).flat_map(|y| (0..c.h_slices).map(move |x| Cell { x, y, w: 1, h: 1 })).collect();

        let mut params = CodecParameters::new(CodecId::Ffv1);
        params.width = p.width;
        params.height = p.height;
        params.pix_fmt = Some(format);
        params.frame_rate = p.frame_rate;
        params.sar = p.sar;
        params.color = p.color;
        if c.version >= 3 {
            params.extradata = c.to_extradata();
        }
        let time_base =
            if cfg.time_base.num > 0 && cfg.time_base.den > 0 { cfg.time_base } else { Rational::new(1, 25) };
        let workers = match cfg.threads {
            0 => rayon::current_num_threads(),
            n => n,
        };
        let batch = if workers > 1 {
            // enough jobs to keep all threads busy to the end of the batch
            let frames = (3 * workers).div_ceil(cells.len()).max(8) as u64;
            let frames = if gop < 8 { frames } else { frames.next_multiple_of(gop) };
            let size = format.image_size(p.width, p.height).max(1);
            frames.min((MAX_WAITING / size) as u64).clamp(1, 128) as usize
        } else {
            1
        };
        Ok(Ffv1Encoder {
            params,
            time_base,
            stream: Stream::new(c, format, p.width, p.height),
            set,
            gop,
            states: cells.iter().map(|_| Vec::new()).collect(),
            cells,
            batch,
            parallel: workers > 1,
            pool: (cfg.threads > 1)
                .then(|| rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build().ok())
                .flatten(),
            waiting: Vec::new(),
            first: 0,
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    fn encode_waiting(&mut self) {
        let frames = std::mem::take(&mut self.waiting);
        if frames.is_empty() {
            return;
        }
        let key: Vec<bool> = (0..frames.len() as u64).map(|i| (self.first + i).is_multiple_of(self.gop)).collect();
        // one job for each run of dependent frames and each slice
        let mut runs = Vec::new();
        let mut from = 0;
        for i in 1..=frames.len() {
            if i == frames.len() || key[i] {
                runs.push(from..i);
                from = i;
            }
        }
        let mut jobs = Vec::new();
        for (n, run) in runs.iter().enumerate() {
            for (i, states) in self.states.iter_mut().enumerate() {
                let states = if n == 0 { std::mem::take(states) } else { Vec::new() };
                jobs.push((run.clone(), i, states));
            }
        }
        let (stream, set, cells) = (&self.stream, self.set, &self.cells);
        let work = |(run, i, mut states): (std::ops::Range<usize>, usize, Vec<States>)| {
            let mut slice = SliceEncoder { stream, set, cell: cells[i], first: i == 0, states: &mut states };
            let data: Vec<Vec<u8>> = run.map(|f| slice.encode(&frames[f], key[f])).collect();
            (data, states)
        };
        let mut done: Vec<(Vec<Vec<u8>>, Vec<States>)> = if self.parallel && jobs.len() > 1 {
            let run = || jobs.into_par_iter().with_max_len(1).map(work).collect();
            match &self.pool {
                Some(pool) => pool.install(run),
                None => run(),
            }
        } else {
            jobs.into_iter().map(work).collect()
        };
        for (n, run) in runs.iter().enumerate() {
            for (k, f) in run.clone().enumerate() {
                let slices = &mut done[n * cells.len()..][..cells.len()];
                let data = match slices {
                    [only] => std::mem::take(&mut only.0[k]),
                    _ => {
                        let mut data = Vec::with_capacity(slices.iter().map(|s| s.0[k].len()).sum());
                        slices.iter().for_each(|s| data.extend_from_slice(&s.0[k]));
                        data
                    }
                };
                let frame = &frames[f];
                let at = |t: i64| rescale(t, frame.time_base, self.time_base);
                let pts = frame.pts.map(at);
                let end = frame.pts.map(|t| at(t + frame.duration));
                self.queue.push_back(Packet {
                    data,
                    pts,
                    dts: pts,
                    duration: pts.zip(end).map_or(0, |(a, b)| b - a),
                    time_base: self.time_base,
                    key: key[f],
                    ..Default::default()
                });
            }
        }
        let last = done.len() - cells.len();
        for (states, (_, new)) in self.states.iter_mut().zip(done.drain(last..)) {
            *states = new;
        }
        self.first += frames.len() as u64;
    }
}

impl Encoder for Ffv1Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        self.send_frame_owned(frame.clone())
    }

    fn send_frame_owned(&mut self, frame: Frame) -> Result<()> {
        let Frame::Video(f) = frame else {
            return Err(Error::arg("ffv1 encoder: expected a video frame"));
        };
        if self.flushed {
            return Err(Error::arg("ffv1 encoder: frame sent after flush"));
        }
        let s = &self.stream;
        if (f.format, f.width, f.height) != (s.format, s.width, s.height) {
            return Err(Error::arg(format!(
                "ffv1 encoder: got a {} {}x{} frame, expected {} {}x{}",
                f.format, f.width, f.height, s.format, s.width, s.height
            )));
        }
        self.waiting.push(f);
        if self.waiting.len() >= self.batch {
            self.encode_waiting();
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.encode_waiting();
        self.flushed = true;
        Ok(())
    }
}

/// Where the residuals go.
enum Sink {
    Range(RangeEncoder),
    Golomb(BitWriter),
}

struct SliceEncoder<'a> {
    stream: &'a Stream,
    set: usize,
    cell: Cell,
    /// The first slice of the frame, which also holds the frame header.
    first: bool,
    states: &'a mut Vec<States>,
}

impl SliceEncoder<'_> {
    fn encode(&mut self, frame: &VideoFrame, key: bool) -> Vec<u8> {
        let s = self.stream;
        let c = &s.config;
        let rect = self.cell.rect(c, s.width, s.height);
        let mut r = RangeEncoder::new(Vec::with_capacity(rect.w * rect.h * c.bits as usize / 8 + 256));
        if self.first {
            r.put(&s.plain, &mut 128, key);
            if key && c.version < 3 {
                c.write(&mut r, &s.plain);
            }
        }
        if c.version >= 3 {
            self.header(&mut r, frame);
        }
        if key {
            *self.states = (0..c.context_sets()).map(|_| States::fresh(c, self.set)).collect();
        }
        let sentinel = (c.version >= 3).then_some(&s.custom);
        let mut sink = match c.coder {
            0 => Sink::Golomb(BitWriter::new(r.finish(sentinel))),
            _ => Sink::Range(r),
        };
        match (c.rgb, s.narrow()) {
            (false, true) => self.planes::<i16>(&mut sink, frame, &rect),
            (false, false) => self.planes::<i32>(&mut sink, frame, &rect),
            (true, true) => self.rgb::<i16>(&mut sink, frame, &rect),
            (true, false) => self.rgb::<i32>(&mut sink, frame, &rect),
        }
        let mut data = match sink {
            Sink::Range(r) => r.finish(sentinel),
            Sink::Golomb(w) => w.finish(),
        };
        if c.version >= 3 {
            let size = (data.len() as u32).to_be_bytes();
            data.extend_from_slice(&size[1..]);
            if c.crc {
                data.push(0);
                let crc = crc(&data);
                data.extend_from_slice(&crc.to_be_bytes());
            }
        }
        data
    }

    fn header(&self, r: &mut RangeEncoder, frame: &VideoFrame) {
        let t = &self.stream.custom;
        let mut s = FRESH;
        for v in [self.cell.x, self.cell.y, self.cell.w - 1, self.cell.h - 1] {
            r.put_unsigned(t, &mut s, v);
        }
        for _ in 0..self.stream.config.context_sets() {
            r.put_unsigned(t, &mut s, self.set as u32);
        }
        let known = frame.sar.num > 0 && frame.sar.den > 0;
        let small = |v: i64| if known { v.clamp(0, 1 << 30) as u32 } else { 0 };
        for v in [3, small(frame.sar.num), small(frame.sar.den)] {
            r.put_unsigned(t, &mut s, v);
        }
    }

    fn planes<S: Sample>(&mut self, sink: &mut Sink, frame: &VideoFrame, rect: &Rect) {
        let s = self.stream;
        let bits = s.config.bits;
        for p in s.planes(rect) {
            let Rect { x, y, w, h } = p.area;
            let mut coder = LineCoder::new(s, self.set, w);
            let mut rows = Rows::<S>::new(w);
            for y in y..y + h {
                let src = frame.planes[p.plane].row(y);
                let (row, above, second) = rows.next();
                let dst = &mut row[LEFT..LEFT + w];
                match (bits, p.step) {
                    (..=8, 1) => dst.iter_mut().zip(&src[x..]).for_each(|(d, &v)| *d = S::of(v as i32)),
                    (..=8, step) => {
                        let src = src[x * step + p.offset..].iter().step_by(step);
                        dst.iter_mut().zip(src).for_each(|(d, &v)| *d = S::of(v as i32));
                    }
                    // 16-bit samples take part in the prediction as signed numbers (3.3.1)
                    _ => {
                        let src = src[2 * x..].as_chunks::<2>().0;
                        dst.iter_mut().zip(src).for_each(|(d, &v)| *d = S::of(i16::from_le_bytes(v) as i32));
                    }
                }
                row[LEFT + w] = row[LEFT + w - 1];
                coder.line(sink, &mut self.states[p.contexts], (row, above, second), bits);
            }
        }
    }

    fn rgb<S: Sample>(&mut self, sink: &mut Sink, frame: &VideoFrame, rect: &Rect) {
        let s = self.stream;
        let c = &s.config;
        let (Rect { x, y, w, h }, n) = (*rect, 3 + c.alpha as usize);
        let ([g, b, r, a], size) = s.rgb_layout();
        let offset = 1i32 << c.bits;
        let mut coder = LineCoder::new(s, self.set, w);
        let mut rows: Vec<Rows<S>> = (0..n).map(|_| Rows::new(w)).collect();
        for y in y..y + h {
            let src = &frame.planes[0].row(y)[x * size..][..w * size];
            let mut cur = rows.iter_mut().map(|r| r.next());
            let (Some(luma), Some(cb), Some(cr), mut alpha) = (cur.next(), cur.next(), cur.next(), cur.next()) else {
                return;
            };
            let mut put = |i: usize, g: i32, b: i32, r: i32, a: i32| {
                let (b, r) = (b - g, r - g);
                luma.0[LEFT + i] = S::of(g + ((b + r) >> 2));
                cb.0[LEFT + i] = S::of(b + offset);
                cr.0[LEFT + i] = S::of(r + offset);
                if let Some(alpha) = &mut alpha {
                    alpha.0[LEFT + i] = S::of(a);
                }
            };
            if c.bits <= 8 {
                for (i, p) in src.as_chunks::<4>().0.iter().enumerate() {
                    put(i, p[g] as i32, p[b] as i32, p[r] as i32, p[a] as i32);
                }
            } else {
                for (i, p) in src.chunks_exact(size).enumerate() {
                    let v = |o: usize| u16::from_le_bytes([p[o], p[o + 1]]) as i32;
                    put(i, v(g), v(b), v(r), if c.alpha { v(a) } else { 0 });
                }
            }
            for (i, (row, above, second)) in [Some(luma), Some(cb), Some(cr), alpha].into_iter().flatten().enumerate() {
                row[LEFT + w] = row[LEFT + w - 1];
                coder.line(sink, &mut self.states[i.div_ceil(2)], (row, above, second), c.bits + 1);
            }
        }
    }
}

struct LineCoder<'a, S> {
    stream: &'a Stream,
    set: usize,
    run_index: usize,
    context: Vec<i16>,
    residual: Vec<S>,
}

impl<'a, S: Sample> LineCoder<'a, S> {
    fn new(stream: &'a Stream, set: usize, width: usize) -> Self {
        LineCoder { stream, set, run_index: 0, context: vec![0; width], residual: vec![S::default(); width] }
    }

    fn line(&mut self, sink: &mut Sink, states: &mut States, rows: (&mut [S], &[S], &[S]), bits: u32) {
        let q = &self.stream.config.sets[self.set];
        analyse((&*rows.0, rows.1, rows.2), q, bits, &mut self.context, &mut self.residual);
        match (sink, states) {
            (Sink::Range(r), States::Range(states)) => {
                range_line(r, &self.stream.custom, states, &self.context, &self.residual)
            }
            (Sink::Golomb(w), States::Golomb(states)) => {
                golomb_line(w, states, &self.context, &self.residual, &mut self.run_index, bits)
            }
            _ => unreachable!("states made for the other coder"),
        }
    }
}

fn range_line<S: Sample>(
    r: &mut RangeEncoder,
    t: &Transitions,
    states: &mut [Context],
    context: &[i16],
    residual: &[S],
) {
    for (&c, v) in context.iter().zip(residual) {
        r.put_symbol(t, &mut states[c as usize], v.int(), true);
    }
}

fn golomb_line<S: Sample>(
    w: &mut BitWriter,
    states: &mut [VlcState],
    context: &[i16],
    residual: &[S],
    run_index: &mut usize,
    bits: u32,
) {
    let n = context.len();
    let mut x = 0;
    while x < n {
        if context[x] != 0 {
            w.put_vlc(&mut states[context[x] as usize], residual[x].int(), bits);
            x += 1;
            continue;
        }
        let mut run = residual[x..].iter().take_while(|v| v.int() == 0).count();
        x += run;
        while run >= 1 << LOG2_RUN[*run_index] {
            run -= 1 << LOG2_RUN[*run_index];
            *run_index += 1;
            w.put(1, 1);
        }
        if x == n {
            if run > 0 {
                w.put(1, 1);
            }
            break;
        }
        w.put(1 + LOG2_RUN[*run_index] as u32, run as u32);
        *run_index = run_index.saturating_sub(1);
        // the end of a run is never 0, which saves a code
        let v = residual[x].int();
        w.put_vlc(&mut states[context[x] as usize], v - (v > 0) as i32, bits);
        x += 1;
    }
}
