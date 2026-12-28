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
use crate::config::{crc, slice_raster, standard_sets, Config, QuantSet};
use crate::golomb::{BitWriter, VlcState, LOG2_RUN};
use crate::line::{kernels, use_custom_table, Cell, PlaneAt, Rect, Rows, Sample, States, Stream, LEFT};
use crate::range::{symbol_steps, zero_step, Context, RangeEncoder, Step, Transitions, FRESH, MAX_STEPS};
use crate::simd::{self, LANES, ROWS};
use fffmpeg_core::rational::rescale;
use fffmpeg_core::{
    CodecId, CodecParameters, ColorRange, Encoder, EncoderConfig, Error, Frame, Options, Packet, PixelFormat, Rational,
    Result, VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

/// Upper limit for the pictures encoded together, in bytes. There can be [`AT_ONCE`] times
/// as many on the way, and as many again waiting.
const MAX_WAITING: usize = 96 << 20;

/// Batches encoded at the same time if they do not depend on each other.
const AT_ONCE: usize = 2;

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
    stream: Arc<Stream>,
    /// Quantisation table set used for all planes.
    set: usize,
    gop: u64,
    cells: Vec<Cell>,
    /// The states of the slices after the last frame encoded.
    states: Vec<Vec<States>>,
    /// The bytes of these slices, a hint for the work the next ones take.
    sizes: Vec<usize>,
    /// Frames encoded together.
    batch: usize,
    parallel: bool,
    pool: Option<rayon::ThreadPool>,
    waiting: Vec<VideoFrame>,
    /// The results of the batches that are being encoded.
    running: VecDeque<Receiver<std::thread::Result<Done>>>,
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
                    "ffv1: {slices} slices are not possible, or not lossless, for {}x{} in {} \
                     (try 4, 6, 9, 12, 16, 20, 24, ...)",
                    p.width, p.height, format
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
        if p.color.range == ColorRange::Unspecified {
            // what ffmpeg settles on
            params.color.range = if format.is_yuv() { ColorRange::Limited } else { ColorRange::Full };
        }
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
            let most = (MAX_WAITING / format.image_size(p.width, p.height).max(1)).clamp(1, 128);
            // Enough jobs to keep all threads, and with the range coder all their lanes, busy
            // to the end of the batch. Each group of pictures has one for each slice.
            let jobs = workers * if c.coder == 0 { 3 } else { LANES / AT_ONCE };
            let gop = usize::try_from(gop).unwrap_or(usize::MAX);
            let groups = jobs.div_ceil(cells.len()).max(8usize.div_ceil(gop));
            if gop <= most {
                groups.min(most / gop) * gop
            } else {
                (3 * workers).div_ceil(cells.len()).max(8).min(most)
            }
        } else {
            1
        };
        Ok(Ffv1Encoder {
            params,
            time_base,
            stream: Arc::new(Stream::new(c, format, p.width, p.height)),
            set,
            gop,
            states: cells.iter().map(|_| Vec::new()).collect(),
            sizes: vec![1; cells.len()],
            cells,
            batch,
            parallel: workers > 1,
            pool: (cfg.threads > 1)
                .then(|| rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build().ok())
                .flatten(),
            waiting: Vec::new(),
            running: VecDeque::new(),
            first: 0,
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    /// Encode the waiting frames, in the background if there are several threads, so that the
    /// next ones can be collected in the meantime.
    fn encode_waiting(&mut self) {
        let frames = std::mem::take(&mut self.waiting);
        if frames.is_empty() {
            return;
        }
        // Without a key frame at the start the states of the slices before are needed.
        let independent = self.first.is_multiple_of(self.gop);
        self.finish_running(if independent { AT_ONCE - 1 } else { 0 });
        let key: Vec<bool> = (0..frames.len() as u64).map(|i| (self.first + i).is_multiple_of(self.gop)).collect();
        self.first += frames.len() as u64;
        // one job for each run of dependent frames and each slice
        let mut runs = Vec::new();
        let mut from = 0;
        for i in 1..=frames.len() {
            if key.get(i).is_none_or(|&k| k) {
                runs.push(from..i);
                from = i;
            }
        }
        let mut chains = Vec::new();
        for (n, run) in runs.iter().enumerate() {
            for (i, states) in self.states.iter_mut().enumerate() {
                let states = if n == 0 { std::mem::take(states) } else { Vec::new() };
                let weight = self.sizes[i] * run.len();
                let (cell, first) = (self.cells[i], i == 0);
                chains.push(Chain { frames: run.clone(), cell, first, states, out: Vec::new(), weight });
            }
        }
        let batch = Batch { stream: self.stream.clone(), sar: self.params.sar, set: self.set, frames, key };
        if !self.parallel || chains.len() < 2 {
            let done = batch.encode(chains);
            self.finish_running(0);
            return self.finish(Done { batch, runs, chains: done });
        }
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        let job = move || {
            // A panic must reach the caller; here it would end the process.
            let work = || {
                let done = batch.encode_parallel(chains);
                Done { batch, runs, chains: done }
            };
            let _ = send.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)));
        };
        match &self.pool {
            Some(pool) => pool.spawn(job),
            // A thread of the pool must not wait for others.
            None if rayon::current_thread_index().is_some() => job(),
            None => rayon::spawn(job),
        }
        self.running.push_back(receive);
    }

    /// Wait until at most `most` batches are being encoded.
    fn finish_running(&mut self, most: usize) {
        while self.running.len() > most {
            match self.running.pop_front().map(|r| r.recv()) {
                Some(Ok(Ok(done))) => self.finish(done),
                Some(Ok(Err(panic))) => std::panic::resume_unwind(panic),
                _ => unreachable!("the job always sends something"),
            }
        }
    }

    /// Make packets of the slices.
    fn finish(&mut self, done: Done) {
        let Done { batch: Batch { frames, key, .. }, runs, chains: mut done } = done;
        let cells = self.cells.len();
        let last = done.len() - cells;
        self.sizes = done[last..].iter().map(|c| c.out.last().map_or(0, |o| o.len())).collect();
        for (n, run) in runs.iter().enumerate() {
            for (k, f) in run.clone().enumerate() {
                let slices = &mut done[n * cells..][..cells];
                let data = match slices {
                    [only] => std::mem::take(&mut only.out[k]),
                    _ => {
                        let mut data = Vec::with_capacity(slices.iter().map(|s| s.out[k].len()).sum());
                        slices.iter().for_each(|s| data.extend_from_slice(&s.out[k]));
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
        for (states, chain) in self.states.iter_mut().zip(done.drain(last..)) {
            *states = chain.states;
        }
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
        self.finish_running(0);
        self.flushed = true;
        Ok(())
    }
}

/// A chain of slices to encode.
struct Chain {
    /// The frames, indexes into the waiting ones.
    frames: std::ops::Range<usize>,
    cell: Cell,
    /// The first slice of the frame, which also holds the frame header.
    first: bool,
    states: Vec<States>,
    out: Vec<Vec<u8>>,
    /// Bytes to expect.
    weight: usize,
}

/// What all chains share.
struct Batch {
    stream: Arc<Stream>,
    /// Pixel aspect ratio for frames without one.
    sar: Rational,
    set: usize,
    frames: Vec<VideoFrame>,
    key: Vec<bool>,
}

/// A batch with its slices encoded.
struct Done {
    batch: Batch,
    /// Frames that depend on each other. There is a chain for each of these runs and each
    /// slice of the raster.
    runs: Vec<std::ops::Range<usize>>,
    chains: Vec<Chain>,
}

/// Decisions a lane collects before it waits for the others.
const ENOUGH: usize = 2048;

impl Batch {
    /// Encode chains with all threads of the pool this is called in.
    fn encode_parallel(&self, chains: Vec<Chain>) -> Vec<Chain> {
        if self.stream.config.coder == 0 {
            return chains.into_par_iter().with_max_len(1).map(|c| self.golomb(c)).collect();
        }
        let threads = rayon::current_num_threads().min(chains.len());
        let queue = Queue::new(chains, threads);
        let work = |_| self.range_from(&queue);
        let mut done: Vec<_> = (0..threads).into_par_iter().with_max_len(1).flat_map_iter(work).collect();
        done.sort_unstable_by_key(|d| d.0);
        done.into_iter().map(|d| d.1).collect()
    }

    /// Encode chains on the calling thread.
    fn encode(&self, chains: Vec<Chain>) -> Vec<Chain> {
        if self.stream.config.coder == 0 {
            return chains.into_iter().map(|c| self.golomb(c)).collect();
        }
        let mut done = self.range_from(&Queue::new(chains, 1));
        done.sort_unstable_by_key(|d| d.0);
        done.into_iter().map(|d| d.1).collect()
    }

    /// Range code chains on the calling thread until there are none left.
    fn range_from(&self, queue: &Queue) -> Vec<(usize, Chain)> {
        if self.stream.narrow() {
            self.range::<i16>(queue)
        } else {
            self.range::<i32>(queue)
        }
    }

    /// The start of a slice up to its samples.
    fn head(&self, chain: &mut Chain, f: usize) -> RangeEncoder {
        let (s, frame, key) = (&*self.stream, &self.frames[f], self.key[f]);
        let c = &s.config;
        let rect = chain.cell.rect(c, s.width, s.height);
        let mut r = RangeEncoder::new(Vec::with_capacity(rect.w * rect.h * c.bits as usize / 8 + 256));
        if chain.first {
            r.put(&s.plain, &mut 128, key);
            if key && c.version < 3 {
                c.write(&mut r, &s.plain);
            }
        }
        if c.version >= 3 {
            let mut state = FRESH;
            let known = |r: &Rational| (1..=65535).contains(&r.num) && (1..=65535).contains(&r.den);
            let sar = [frame.sar, self.sar].into_iter().find(known).unwrap_or(Rational::new(0, 0));
            let cell = &chain.cell;
            let position = [cell.x, cell.y, cell.w - 1, cell.h - 1];
            let sets = std::iter::repeat_n(self.set as u32, c.context_sets());
            // 3: progressive
            for v in position.into_iter().chain(sets).chain([3, sar.num as u32, sar.den as u32]) {
                r.put_unsigned(&s.custom, &mut state, v);
            }
        }
        if key {
            chain.states = (0..c.context_sets()).map(|_| States::fresh(c, self.set)).collect();
        }
        r
    }

    /// The end of a slice behind its samples.
    fn foot(&self, mut data: Vec<u8>) -> Vec<u8> {
        let c = &self.stream.config;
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

    fn sentinel(&self) -> Option<&Transitions> {
        (self.stream.config.version >= 3).then_some(&self.stream.custom)
    }

    fn golomb(&self, mut chain: Chain) -> Chain {
        let rect = chain.cell.rect(&self.stream.config, self.stream.width, self.stream.height);
        let mut walk = Walk::<i16>::new(&self.stream, self.set, rect);
        for f in chain.frames.clone() {
            let head = self.head(&mut chain, f).finish(self.sentinel());
            let mut w = BitWriter::new(head);
            while let Some(i) = walk.line(&self.frames[f]) {
                if let States::Golomb(states) = &mut chain.states[i] {
                    golomb_line(&mut w, states, &walk.context, &walk.residual, &mut walk.run_index, walk.bits);
                }
            }
            chain.out.push(self.foot(w.finish()));
        }
        chain
    }

    fn range<S: Sample>(&self, queue: &Queue) -> Vec<(usize, Chain)> {
        let mut done = Vec::new();
        let mut lanes: Vec<Lane<S>> = Vec::new();
        let mut idle = Vec::new();
        loop {
            // new work for lanes without any
            while lanes.len() < queue.lanes {
                let Some((index, mut chain)) = queue.next() else { break };
                let f = chain.frames.start;
                let coder = self.head(&mut chain, f);
                let rect = chain.cell.rect(&self.stream.config, self.stream.width, self.stream.height);
                let walk = Walk::new(&self.stream, self.set, rect);
                lanes.push(Lane { index, chain, walk, coder, steps: Vec::new(), have: 0, used: 0, ended: false });
            }
            if lanes.is_empty() {
                return done;
            }
            for lane in &mut lanes {
                lane.fill(self);
            }
            let n = code(&mut lanes, &mut idle);
            for i in (0..lanes.len()).rev() {
                lanes[i].used += n;
                if lanes[i].end(self) {
                    let lane = lanes.swap_remove(i);
                    done.push((lane.index, lane.chain));
                }
            }
        }
    }
}

/// Chains for the threads to take.
struct Queue {
    chains: Mutex<std::vec::IntoIter<(usize, Chain)>>,
    /// How many a thread should work on at the same time.
    lanes: usize,
}

impl Queue {
    fn new(chains: Vec<Chain>, threads: usize) -> Queue {
        // as many in the last round as in those before
        let each = chains.len().div_ceil(threads).max(1);
        let lanes = each.div_ceil(each.div_ceil(LANES));
        let mut chains: Vec<_> = chains.into_iter().enumerate().collect();
        if threads > 1 {
            // the longest first, so that all threads finish at about the same time
            chains.sort_by_key(|(_, c)| std::cmp::Reverse(c.weight));
        }
        Queue { chains: Mutex::new(chains.into_iter()), lanes }
    }

    fn next(&self) -> Option<(usize, Chain)> {
        self.chains.lock().unwrap_or_else(|e| e.into_inner()).next()
    }
}

/// Carry out decisions of all lanes, the same number for each; returns how many. `idle`
/// is something to do for the lanes without work.
fn code<S>(lanes: &mut [Lane<S>], idle: &mut Vec<Step>) -> usize {
    let n = lanes.iter().map(|l| l.have - l.used).min().unwrap_or(0);
    if lanes.len() > 2 && simd::available() {
        if idle.len() < n {
            idle.resize(n, 0);
        }
        let mut spare: [RangeEncoder; LANES] = std::array::from_fn(|_| RangeEncoder::new(Vec::new()));
        let mut steps = [&idle[..n]; LANES];
        let mut coders = spare.each_mut();
        for ((lane, coder), steps) in lanes.iter_mut().zip(&mut coders).zip(&mut steps) {
            *coder = &mut lane.coder;
            *steps = &lane.steps[lane.used..lane.have];
        }
        return simd::run(&mut coders, steps);
    }
    for group in lanes.chunks_mut(4) {
        match group {
            [a, b, c, d] => {
                let steps = [
                    &a.steps[a.used..][..n],
                    &b.steps[b.used..][..n],
                    &c.steps[c.used..][..n],
                    &d.steps[d.used..][..n],
                ];
                RangeEncoder::run([&mut a.coder, &mut b.coder, &mut c.coder, &mut d.coder], steps);
            }
            [a, b, rest @ ..] => {
                let steps = [&a.steps[a.used..][..n], &b.steps[b.used..][..n]];
                RangeEncoder::run([&mut a.coder, &mut b.coder], steps);
                for a in rest {
                    RangeEncoder::run([&mut a.coder], [&a.steps[a.used..][..n]]);
                }
            }
            [a] => RangeEncoder::run([&mut a.coder], [&a.steps[a.used..][..n]]),
            [] => {}
        }
    }
    n
}

/// A chain on its way through a range coder.
struct Lane<S> {
    index: usize,
    chain: Chain,
    walk: Walk<S>,
    coder: RangeEncoder,
    /// Decisions: the first `have` are valid, and `used` of them have been coded.
    steps: Vec<Step>,
    have: usize,
    used: usize,
    /// No more decisions in this slice.
    ended: bool,
}

impl<S: Sample> Lane<S> {
    /// Collect the decisions of the next lines.
    fn fill(&mut self, batch: &Batch) {
        self.steps.copy_within(self.used..self.have, 0);
        self.have -= self.used;
        self.used = 0;
        while !self.ended && self.have < ENOUGH {
            let Some(i) = self.walk.line(&batch.frames[self.chain.frames.start]) else {
                self.ended = true;
                break;
            };
            if let States::Range(states) = &mut self.chain.states[i] {
                let (t, context, residual) = (&batch.stream.custom, &self.walk.context, &self.walk.residual);
                self.have = range_line(t, states, context, residual, &mut self.steps, self.have);
            }
        }
        if self.ended {
            // whole blocks, with decisions that change nothing
            let whole = self.have.next_multiple_of(ROWS);
            self.steps.resize(self.steps.len().max(whole), 0);
            self.steps[self.have..whole].fill(0);
            self.have = whole;
        }
    }

    /// Finish the slice if all is coded, and go on with the next frame. True if there is
    /// none.
    fn end(&mut self, batch: &Batch) -> bool {
        if !self.ended || self.used < self.have {
            return false;
        }
        let coder = std::mem::replace(&mut self.coder, RangeEncoder::new(Vec::new()));
        self.chain.out.push(batch.foot(coder.finish(batch.sentinel())));
        self.chain.frames.start += 1;
        if self.chain.frames.is_empty() {
            return true;
        }
        let f = self.chain.frames.start;
        self.coder = batch.head(&mut self.chain, f);
        self.ended = false;
        false
    }
}

/// Goes through the lines of a slice in coding order.
struct Walk<S> {
    planes: Vec<PlaneAt>,
    rgb: Option<([usize; 4], usize)>,
    /// For planar RGB: the planes of green, blue, red and alpha.
    order: Option<[usize; 4]>,
    /// Bits of a sample and of a residual.
    depth: u32,
    bits: u32,
    quant: QuantSet,
    /// The next line: a row of a plane.
    plane: usize,
    y: usize,
    rows: Vec<Rows<S>>,
    run_index: usize,
    /// Contexts and residuals of the last line.
    context: Vec<i16>,
    residual: Vec<S>,
    level: Vec<i8>,
}

impl<S: Sample> Walk<S> {
    fn new(s: &Stream, set: usize, rect: Rect) -> Walk<S> {
        let c = &s.config;
        let planes = if c.rgb {
            let plane = |i: usize| PlaneAt { plane: 0, offset: 0, step: 1, area: rect, contexts: i.div_ceil(2) };
            (0..3 + c.alpha as usize).map(plane).collect()
        } else {
            s.planes(&rect)
        };
        Walk {
            rows: planes.iter().map(|p: &PlaneAt| Rows::new(p.area.w)).collect(),
            planes,
            rgb: c.rgb.then(|| s.rgb_layout()),
            order: s.rgb_planes(),
            depth: c.bits,
            bits: s.coded_bits(),
            quant: c.sets[set].clone(),
            plane: 0,
            y: 0,
            run_index: 0,
            context: Vec::new(),
            residual: Vec::new(),
            level: Vec::new(),
        }
    }

    /// Analyse the next line; returns the number of its set of contexts. After `None` it
    /// starts over, for the next frame.
    fn line(&mut self, frame: &VideoFrame) -> Option<usize> {
        if self.rgb.is_some() {
            if self.plane == self.planes.len() {
                self.plane = 0;
                self.y += 1;
            }
            if self.y < self.planes[0].area.h && self.plane == 0 {
                self.load_rgb(frame);
            }
        } else {
            while self.plane < self.planes.len() && self.y == self.planes[self.plane].area.h {
                self.plane += 1;
                self.y = 0;
                self.run_index = 0;
            }
            if self.plane < self.planes.len() {
                self.load(frame);
            }
        }
        let Some(p) = self.planes.get(self.plane).filter(|p| self.y < p.area.h) else {
            for rows in &mut self.rows {
                rows.clear();
            }
            (self.plane, self.y, self.run_index) = (0, 0, 0);
            return None;
        };
        self.context.resize(p.area.w, 0);
        self.residual.resize(p.area.w, S::default());
        let rows = self.rows[self.plane].current();
        kernels::analyse(rows, &self.quant, self.bits, &mut self.context, &mut self.residual, &mut self.level);
        if self.rgb.is_some() {
            self.plane += 1;
        } else {
            self.y += 1;
        }
        Some(p.contexts)
    }

    fn load(&mut self, frame: &VideoFrame) {
        let PlaneAt { plane, offset, step, area, .. } = self.planes[self.plane];
        let src = frame.planes[plane].row(area.y + self.y);
        let (row, ..) = self.rows[self.plane].next();
        let dst = &mut row[LEFT..LEFT + area.w];
        match (self.depth, step) {
            (..=8, 1) => dst.iter_mut().zip(&src[area.x..]).for_each(|(d, &v)| *d = S::of(v as i32)),
            (..=8, _) => {
                let src = src[area.x * step + offset..].iter().step_by(step);
                dst.iter_mut().zip(src).for_each(|(d, &v)| *d = S::of(v as i32));
            }
            // 16-bit samples take part in the prediction as signed numbers (3.3.1)
            _ => {
                let src = src[2 * area.x..].as_chunks::<2>().0;
                dst.iter_mut().zip(src).for_each(|(d, &v)| *d = S::of(i16::from_le_bytes(v) as i32));
            }
        }
        row[LEFT + area.w] = row[LEFT + area.w - 1];
    }

    fn load_rgb(&mut self, frame: &VideoFrame) {
        let Some(([g, b, r, a], size)) = self.rgb else { return };
        let Rect { x, y, w, .. } = self.planes[0].area;
        let offset = 1i32 << self.depth;
        let mut rows = self.rows.iter_mut().map(|r| &mut r.next().0[LEFT..LEFT + w + 1]);
        let (Some(luma), Some(cb), Some(cr), mut alpha) = (rows.next(), rows.next(), rows.next(), rows.next()) else {
            return;
        };
        let packed = || &frame.planes[0].row(y + self.y)[x * size..][..w * size];
        let mut put = |i: usize, g: i32, b: i32, r: i32| {
            let (b, r) = (b - g, r - g);
            luma[i] = S::of(g + ((b + r) >> 2));
            cb[i] = S::of(b + offset);
            cr[i] = S::of(r + offset);
        };
        if let Some([g, b, r, a]) = self.order {
            let row = |plane: usize| &frame.planes[plane].row(y + self.y).as_chunks::<2>().0[x..][..w];
            let int = |v: [u8; 2]| u16::from_le_bytes(v) as i32;
            for (i, ((&g, &b), &r)) in row(g).iter().zip(row(b)).zip(row(r)).enumerate() {
                put(i, int(g), int(b), int(r));
            }
            if let Some(alpha) = &mut alpha {
                alpha.iter_mut().zip(row(a)).for_each(|(d, &v)| *d = S::of(int(v)));
            }
        } else if self.depth <= 8 {
            let src = packed().as_chunks::<4>().0;
            for (i, p) in src.iter().enumerate() {
                put(i, p[g] as i32, p[b] as i32, p[r] as i32);
            }
            if let Some(alpha) = &mut alpha {
                alpha.iter_mut().zip(src).for_each(|(d, p)| *d = S::of(p[a] as i32));
            }
        } else {
            let at = |p: &[u8], o: usize| u16::from_le_bytes([p[o], p[o + 1]]) as i32;
            let src = packed();
            for (i, p) in src.chunks_exact(size).enumerate() {
                put(i, at(p, g), at(p, b), at(p, r));
            }
            if let Some(alpha) = &mut alpha {
                alpha.iter_mut().zip(src.chunks_exact(size)).for_each(|(d, p)| *d = S::of(at(p, a)));
            }
        }
        for row in [Some(luma), Some(cb), Some(cr), alpha].into_iter().flatten() {
            row[w] = row[w - 1];
        }
    }
}

/// Append the decisions for a line to the first `n` in `steps`; returns how many there are.
fn range_line<S: Sample>(
    t: &Transitions,
    states: &mut [Context],
    context: &[i16],
    residual: &[S],
    steps: &mut Vec<Step>,
    n: usize,
) -> usize {
    simd::with_avx2!(range_line_body<S>(t: &Transitions, states: &mut [Context], context: &[i16], residual: &[S], steps: &mut Vec<Step>, n: usize,) -> usize)
}

#[inline(always)]
fn range_line_body<S: Sample>(
    t: &Transitions,
    states: &mut [Context],
    context: &[i16],
    residual: &[S],
    steps: &mut Vec<Step>,
    mut n: usize,
) -> usize {
    for (context, residual) in context.chunks(BLOCK).zip(residual.chunks(BLOCK)) {
        // room for the longest symbols
        if steps.len() < n + (BLOCK + 1) * MAX_STEPS {
            steps.resize(n + 65 * (BLOCK + 1) * MAX_STEPS, 0);
        }
        // In flat areas it can be foretold that a value is 0, ...
        let zeros = residual.iter().map(|v| (v.int() == 0) as usize).sum::<usize>();
        if zeros == residual.len() {
            // ... and with a settled state in a single context all decisions are the same.
            let first = context[0];
            let state = states[first as usize][0];
            if t.settled(state) && context.iter().fold(0, |d, c| d | (c ^ first)) == 0 {
                steps[n..][..residual.len()].fill((state as Step) << 8 | 1);
                n += residual.len();
                continue;
            }
            // The same for several contexts, if all are settled.
            let mut fixed = true;
            for (out, &c) in steps[n..].iter_mut().zip(context) {
                let state = states[c as usize][0];
                fixed &= t.settled(state);
                *out = (state as Step) << 8 | 1;
            }
            if fixed {
                n += residual.len();
                continue;
            }
        }
        let flat = zeros > residual.len() * 7 / 8;
        for (&c, v) in context.iter().zip(residual) {
            let v = v.int();
            if flat && v == 0 {
                if let Some(out) = steps.get_mut(n) {
                    *out = zero_step(t, &mut states[c as usize]);
                    n += 1;
                }
            } else if let Some(out) = steps[n..].first_chunk_mut() {
                n += symbol_steps(t, &mut states[c as usize], v, out);
            }
        }
    }
    n
}

/// Values looked at together.
const BLOCK: usize = 32;

fn golomb_line<S: Sample>(
    w: &mut BitWriter,
    states: &mut [VlcState],
    context: &[i16],
    residual: &[S],
    run_index: &mut usize,
    bits: u32,
) {
    simd::with_avx2!(golomb_line_body<S>(w: &mut BitWriter, states: &mut [VlcState], context: &[i16], residual: &[S], run_index: &mut usize, bits: u32,))
}

#[inline(always)]
fn golomb_line_body<S: Sample>(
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
