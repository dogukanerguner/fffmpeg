//! Codes a frame: the search over its superblocks, the loop filter, the headers, and what the next
//! frames start from.
use crate::bits::BoolEncoder;
use crate::cost::Costs;
use crate::header;
use crate::pic::Pic;
use crate::quant::{Lambda, Quantizer};
use crate::search::{Effort, Searcher, Shared};
use crate::syntax::{Contexts, Emit, Tokens};
use fffmpeg_vp9::block::Grid;
use fffmpeg_vp9::header::{tile_offset, Format, FrameHeader, LoopFilter, Quant, Segmentation};
use fffmpeg_vp9::loopfilter::{superblock, Limits, Target};
use fffmpeg_vp9::mvpred::mode_type;
use fffmpeg_vp9::parse::{filter_levels, quantizers, Above};
use fffmpeg_vp9::picture::Progress;
use fffmpeg_vp9::pixel::Pixel;
use fffmpeg_vp9::probs::{CompressedInfo, Counts, Modes, Probs, ReferenceMode};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// What a class of superblocks differs by from the next: the logarithm of a step.
const CLASS: f32 = 0.15;

/// How a frame is to be coded.
#[derive(Clone, Debug)]
pub struct Plan {
    pub key: bool,
    pub show: bool,
    /// Slots that get the picture.
    pub refresh: u8,
    /// Slots of the last, golden and alternate reference, and which of them count.
    pub refs: [u8; 3],
    pub usable: [bool; 3],
    /// The alternate reference is a later picture.
    pub future: bool,
    /// Which probabilities to start from and to go on with.
    pub context: u8,
    pub q_index: u8,
    /// Factor for the worth of a bit.
    pub lambda: f64,
    /// What an error of the chroma counts against one of the luma.
    pub chroma: f64,
    /// How much finer the quantizer of the chroma is, as a difference of the index.
    pub finer_chroma: u8,
    pub color: (u8, bool),
    /// For every 16x16 samples how much more they matter than the average, as the logarithm of a step.
    pub finer: Option<Vec<f32>>,
}

/// What stays the same from frame to frame.
pub struct Coder<P: Pixel> {
    width: usize,
    height: usize,
    bit_depth: u8,
    threads: usize,
    pub effort: Effort,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub error_resilient: bool,
    pub sharpness: u8,
    contexts: [Probs; 4],
    pub slots: [Option<Arc<Pic<P>>>; 8],
    last_grid: Option<Arc<Grid>>,
    last_shown: bool,
    last_key: bool,
    grids: Vec<Arc<Grid>>,
    pictures: Vec<Arc<Pic<P>>>,
    lanes: [Lane; 2],
    searchers: Vec<Mutex<Searcher<P>>>,
    /// The filter level the last frame got per step of the quantizer.
    filter: f64,
}

/// What a frame needs for itself while it is searched.
struct Lane {
    above: Above,
    tokens: Vec<Mutex<Tokens>>,
}

/// A frame before the search.
struct Start<P: Pixel> {
    h: FrameHeader,
    classes: Vec<u8>,
    probs: Probs,
    costs: Costs,
    modes: Modes,
    grid: Arc<Grid>,
    prev: Option<Arc<Grid>>,
    rec: Arc<Pic<P>>,
    refs: [Option<Arc<Pic<P>>>; 4],
    step: f64,
    lambda: [f64; 8],
}

/// A coded frame.
pub struct Coded<P> {
    pub data: Vec<u8>,
    pub rec: Arc<Pic<P>>,
    pub filter_level: u8,
}

impl<P: Pixel> Coder<P> {
    pub fn new(width: usize, height: usize, bit_depth: u8, threads: usize, effort: Effort) -> Coder<P> {
        Coder {
            width,
            height,
            bit_depth,
            threads: threads.max(1),
            effort,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            error_resilient: false,
            sharpness: 0,
            contexts: std::array::from_fn(|_| Probs::default()),
            slots: Default::default(),
            last_grid: None,
            last_shown: false,
            last_key: false,
            grids: Vec::new(),
            pictures: Vec::new(),
            lanes: std::array::from_fn(|_| Lane { above: Above::new(width.div_ceil(8)), tokens: Vec::new() }),
            searchers: (0..threads.max(1)).map(|_| Mutex::default()).collect(),
            filter: 0.35,
        }
    }

    fn grid(&mut self) -> Arc<Grid> {
        for g in &mut self.grids {
            if Arc::get_mut(g).is_some() {
                return g.clone();
            }
        }
        let g = Arc::new(Grid::new(self.width.div_ceil(8), self.height.div_ceil(8)));
        self.grids.push(g.clone());
        g
    }

    /// A picture that nobody uses, after `fill` had it.
    pub fn picture(&mut self, fill: impl FnOnce(&mut Pic<P>)) -> Arc<Pic<P>> {
        for p in &mut self.pictures {
            if let Some(free) = Arc::get_mut(p) {
                fill(free);
                return p.clone();
            }
        }
        let mut p = Pic::new(self.width, self.height);
        fill(&mut p);
        let p = Arc::new(p);
        self.pictures.push(p.clone());
        p
    }

    /// Puts the superblocks into eight classes by how much they matter to other pictures.
    fn classes(&self, finer: &[f32]) -> Vec<u8> {
        let (cols, rows) = (self.width.div_ceil(16), self.height.div_ceil(16));
        let mut map = Vec::new();
        for r in (0..rows).step_by(4) {
            for c in (0..cols).step_by(4) {
                let (mut sum, mut n) = (0.0, 0);
                for y in r..(r + 4).min(rows) {
                    for x in c..(c + 4).min(cols) {
                        sum += finer[y * cols + x];
                        n += 1;
                    }
                }
                map.push((sum / n as f32 / CLASS + 4.0).round().clamp(0.0, 7.0) as u8);
            }
        }
        map
    }

    fn header(&self, plan: &Plan) -> FrameHeader {
        let independent = plan.key || self.error_resilient;
        FrameHeader {
            profile: if self.bit_depth > 8 { 2 } else { 0 },
            key: plan.key,
            show: plan.show,
            error_resilient: self.error_resilient,
            intra_only: false,
            reset_context: 0,
            format: Format { bit_depth: self.bit_depth, sub_x: 1, sub_y: 1 },
            color: plan.key.then_some(plan.color),
            refresh: if plan.key { 0xff } else { plan.refresh },
            ref_idx: plan.refs,
            // (decoders do not agree with the specification on what it means in frames that resist errors)
            sign_bias: [false, false, false, plan.future && !self.error_resilient],
            width: self.width,
            height: self.height,
            render: None,
            high_precision: !plan.key && plan.q_index < 128,
            filter: 4,
            refresh_context: !self.error_resilient,
            parallel: self.error_resilient,
            context: if independent { 0 } else { plan.context },
            lf: LoopFilter {
                level: 0,
                sharpness: self.sharpness,
                delta_enabled: true,
                ref_deltas: [1, 0, -1, -1],
                mode_deltas: [0; 2],
            },
            quant: Quant {
                base: plan.q_index,
                y_dc: 0,
                // (finer than 1 would be lossless)
                uv_dc: if plan.q_index > 0 { -(plan.finer_chroma.min(15) as i8) } else { 0 },
                uv_ac: if plan.q_index > 0 { -(plan.finer_chroma.min(15) as i8) } else { 0 },
            },
            seg: Segmentation::default(),
            tile_cols_log2: self.tile_cols_log2,
            tile_rows_log2: self.tile_rows_log2,
            header_size: 0,
        }
    }

    /// Everything that the search of a frame starts from.
    fn start(&mut self, plan: &Plan, last: bool) -> Start<P> {
        let mut h = self.header(plan);
        if !last {
            // the next one goes on with the same probabilities, before this one is finished
            h.refresh_context = false;
            h.parallel = true;
        }
        let classes = plan.finer.as_ref().map_or(Vec::new(), |f| self.classes(f));
        if h.independent() {
            self.contexts = std::array::from_fn(|_| Probs::default());
        }
        let probs = self.contexts[h.context as usize].clone();
        let modes = Modes {
            tx_mode: if h.lossless() { 0 } else { 4 },
            reference: if plan.future && !plan.key && !h.error_resilient {
                ReferenceMode::Select
            } else {
                ReferenceMode::Single
            },
        };
        let grid = self.grid();
        let rec = self.picture(|_| ());
        let use_prev = self.last_shown && !h.error_resilient && !h.intra();
        let prev = self.last_grid.replace(grid.clone()).filter(|_| use_prev);
        self.last_shown = h.show;
        let costs = Costs::new(&probs, h.intra(), self.bit_depth);
        let step = quantizers(&h)[0][0][1] as f64 / 8.0;
        let lambda = std::array::from_fn(|c| {
            let finer = if classes.is_empty() { 0.0 } else { (c as f64 - 4.0) * CLASS as f64 };
            (step * step * plan.lambda * (-2.0 * finer).exp2()).max(0.001)
        });
        let refs = std::array::from_fn(|i| {
            (i > 0 && !plan.key && plan.usable[i - 1]).then(|| self.slots[plan.refs[i - 1] as usize].clone()).flatten()
        });
        Start { h, classes, probs, costs, modes, grid, prev, rec, refs, step, lambda }
    }

    /// Codes a picture, whose border is filled; or two at the same time that no others are predicted
    /// from, and that start from the same probabilities.
    pub fn encode(&mut self, plans: &[(Plan, &Pic<P>)]) -> Vec<Coded<P>> {
        let mut starts: Vec<Start<P>> =
            plans.iter().enumerate().map(|(i, p)| self.start(&p.0, i + 1 == plans.len())).collect();
        let shared: Vec<Shared<P>> = starts
            .iter()
            .zip(plans)
            .map(|(s, p)| Shared {
                h: &s.h,
                modes: s.modes,
                probs: &s.probs,
                costs: &s.costs,
                grid: &s.grid,
                prev: s.prev.as_deref(),
                src: p.1,
                rec: &s.rec,
                refs: std::array::from_fn(|i| s.refs[i].as_deref()),
                quant: quantizers(&s.h)[0].map(Quantizer::new),
                lambda: s.lambda.map(Lambda::new),
                lambda_uv: s.lambda.map(|l| Lambda::new((l / p.0.chroma).max(0.001))),
                weight: (p.0.chroma * 16.0).round() as u64,
                lambda_sad: s.lambda.map(|l| (l.sqrt() * 64.0).round().max(1.0) as u64),
                classes: &s.classes,
                effort: self.effort,
            })
            .collect();
        let counts = self.search(&shared);
        drop(shared);
        // ---- loop filter, headers, and bits
        let done: Vec<Mutex<(Vec<u8>, Probs, u8)>> = starts.iter().map(|_| Mutex::default()).collect();
        let this = &*self;
        let finish = |i: usize, s: &mut Start<P>| {
            let h = &mut s.h;
            let mut best = 0;
            if !h.lossless() {
                best = this.choose_filter(h, &s.grid, plans[i].1, &s.rec, s.step);
                h.lf.level = best;
                if best > 0 {
                    this.filter_picture(h, &s.grid, &s.rec);
                }
            }
            // SAFETY: nobody else has the picture yet.
            unsafe { s.rec.extend() };
            let info = CompressedInfo {
                lossless: h.lossless(),
                intra: h.intra(),
                switchable_filter: h.filter == 4,
                compound_allowed: h.compound_allowed(),
                high_precision: h.high_precision,
            };
            let mut probs = s.probs.clone();
            let compressed = header::compressed(&mut probs, &counts[i], &s.modes, &info);
            let mut data = header::uncompressed(h, compressed.len());
            data.extend_from_slice(&compressed);
            this.write_tiles(h, &probs, &this.lanes[i], &mut data);
            *done[i].lock().unwrap_or_else(|e| e.into_inner()) = (data, probs, best);
        };
        std::thread::scope(|scope| {
            let mut each = starts.iter_mut().enumerate();
            let first = each.next();
            for (i, s) in each {
                let finish = &finish;
                scope.spawn(move || finish(i, s));
            }
            if let Some((i, s)) = first {
                finish(i, s);
            }
        });
        // ---- what the decoder does after a frame (8.4)
        let mut out = Vec::with_capacity(plans.len());
        for ((s, counts), done) in starts.into_iter().zip(counts).zip(done) {
            let (data, mut probs, level) = done.into_inner().unwrap_or_else(|e| e.into_inner());
            let h = s.h;
            if !h.error_resilient && !h.parallel {
                let mut p = s.probs;
                p.adapt_coefs(&counts, if !h.intra() && self.last_key { 128 } else { 112 });
                if h.intra() {
                    (p.tx, p.skip) = (probs.tx, probs.skip);
                } else {
                    p.adapt_others(&counts, h.filter == 4, s.modes.tx_mode == 4, h.high_precision);
                }
                probs = p;
            }
            if h.refresh_context {
                self.contexts[h.context as usize] = probs;
            }
            self.last_key = h.key;
            if s.step > 1.0 {
                // (as `choose_filter` counts it)
                self.filter = 0.5 * self.filter + 0.5 * level as f64 / s.step * (1 << (self.bit_depth - 8)) as f64;
            }
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if h.refresh >> i & 1 == 1 {
                    *slot = Some(s.rec.clone());
                }
            }
            out.push(Coded { data, rec: s.rec, filter_level: h.lf.level });
        }
        out
    }

    /// Searches all superblocks. One can be searched as soon as those to the left and above are
    /// finished, and in a second frame the same one of the first, whose motion it looks at. Of these
    /// each thread takes the one that the longest way to the end begins with, so that fast cores do not
    /// wait for slow ones.
    fn search(&mut self, frames: &[Shared<P>]) -> Vec<Box<Counts>> {
        let grid = frames[0].grid;
        let (rows, cols) = (grid.rows.div_ceil(8), grid.cols.div_ceil(8));
        let tiles = 1usize << self.tile_cols_log2;
        for lane in &mut self.lanes[..frames.len()] {
            lane.tokens.resize_with(rows * tiles, Mutex::default);
            // the contexts above the first row
            for a in &mut lane.above.nonzero {
                a.get_mut().fill(0);
            }
            lane.above.partition.get_mut().fill(0);
        }
        let lanes = &self.lanes;
        let front = Mutex::new(Front::new(rows, cols, frames.len()));
        let changed = Condvar::new();
        let lock = || front.lock().unwrap_or_else(|e| e.into_inner());
        let total: Vec<Mutex<Box<Counts>>> = frames.iter().map(|_| Mutex::default()).collect();
        let work = |s: &Mutex<Searcher<P>>| {
            let mut s = s.lock().unwrap_or_else(|e| e.into_inner());
            let mut counts: Vec<Box<Counts>> = frames.iter().map(|_| Box::default()).collect();
            let mut mine = 0;
            let mut q = lock();
            while q.left > 0 {
                let Some(n) = q.pick(mine) else {
                    q.waiting += 1;
                    q = changed.wait(q).unwrap_or_else(|e| e.into_inner());
                    q.waiting -= 1;
                    continue;
                };
                mine = n;
                q.busy[n] = true;
                let (sb, mut ctx) = (q.next[n], q.contexts[n]);
                if q.waiting > 0 && q.pick(n).is_some() {
                    changed.notify_one();
                }
                drop(q);
                let (frame, row, col) = (n / rows, n % rows, sb * 8);
                let (f, Lane { above, tokens }) = (&frames[frame], &lanes[frame]);
                let of = |i| tile_offset(i, grid.cols, f.h.tile_cols_log2);
                let tile = (0..tiles).find(|t| col < of(t + 1)).unwrap_or(tiles - 1);
                let span = (of(tile), of(tile + 1));
                let mut out = tokens[row * tiles + tile].lock().unwrap_or_else(|e| e.into_inner());
                if col == span.0 {
                    ctx = Contexts::default();
                }
                // SAFETY: the superblock is this thread's, and those around it are finished, as is the
                // same one of the frame before.
                unsafe {
                    take_above(above, &mut ctx, col, true);
                    s.ctx = ctx;
                    s.superblock(f, span, row * 8, col);
                    let mut e = Emit {
                        h: f.h,
                        modes: f.modes,
                        probs: f.probs,
                        grid: f.grid,
                        cols: span,
                        counts: &mut counts[frame],
                        out: &mut out,
                    };
                    e.superblock(&s.leaves, &mut ctx, row * 8, col);
                    take_above(above, &mut ctx, col, false);
                }
                drop(out);
                q = lock();
                q.contexts[n] = ctx;
                q.busy[n] = false;
                q.next[n] += 1;
                q.left -= 1;
            }
            drop(q);
            changed.notify_all();
            for (t, c) in total.iter().zip(&counts) {
                t.lock().unwrap_or_else(|e| e.into_inner()).add(c);
            }
        };
        for t in lanes[..frames.len()].iter().flat_map(|l| &l.tokens) {
            t.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        let n = self.threads.min(rows * frames.len());
        std::thread::scope(|scope| {
            for s in &self.searchers[1..n] {
                scope.spawn(|| work(s));
            }
            work(&self.searchers[0]);
        });
        total.into_iter().map(|t| t.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
    }

    /// The level of the loop filter that brings the picture nearest to the source.
    fn choose_filter(&self, h: &FrameHeader, grid: &Grid, src: &Pic<P>, rec: &Pic<P>, step: f64) -> u8 {
        let depth = 1 << (self.bit_depth - 8);
        let guess = (self.filter * step / depth as f64).round().clamp(0.0, 63.0) as i32;
        // (every fourth row of superblocks of large pictures)
        let every = if grid.rows > 60 { 4 } else { 1 };
        let rows: Vec<usize> = (0..grid.rows).step_by(8 * every).collect();
        let mut known = [None; 64];
        let mut best = guess;
        for width in [4, 2, 1] {
            let list: Vec<i32> = [best, best - width, best + width]
                .into_iter()
                .filter(|l| (0..64).contains(l) && known[*l as usize].is_none())
                .collect();
            let sums: Vec<AtomicU64> = list.iter().map(|_| AtomicU64::new(0)).collect();
            let next = AtomicUsize::new(0);
            let work = || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let (Some(row), l) = (rows.get(i / list.len().max(1)), i % list.len().max(1)) else { break };
                sums[l].fetch_add(filtered_error(h, grid, src, rec, list[l] as u8, *row), Ordering::Relaxed);
            };
            if !list.is_empty() {
                std::thread::scope(|s| {
                    for _ in 1..self.threads.min(list.len() * rows.len()) {
                        s.spawn(work);
                    }
                    work();
                });
            }
            for (l, s) in list.iter().zip(sums) {
                known[*l as usize] = Some(s.into_inner());
            }
            best = (0..64).filter(|l| known[*l as usize].is_some()).min_by_key(|l| known[*l as usize]).unwrap();
        }
        best as u8
    }

    fn filter_picture(&self, h: &FrameHeader, grid: &Grid, rec: &Pic<P>) {
        let levels = filter_levels(h);
        let limits = Limits::new(h.lf.sharpness);
        let (rows, cols) = (grid.rows.div_ceil(8), grid.cols.div_ceil(8));
        let progress: Vec<Progress> = (0..rows).map(|_| Progress::default()).collect();
        let next = AtomicUsize::new(0);
        let work = || loop {
            let row = next.fetch_add(1, Ordering::Relaxed);
            if row >= rows {
                break;
            }
            let planes = targets(rec);
            for col in 0..cols {
                if row > 0 {
                    progress[row - 1].wait((col + 2).min(cols));
                }
                // SAFETY: the rows above are far enough ahead, so that nobody else is near.
                unsafe {
                    superblock(
                        h,
                        grid,
                        &limits,
                        &planes,
                        |b| levels[b.segment as usize][b.refs[0] as usize][mode_type(b.mode)],
                        row * 8,
                        col * 8,
                    )
                };
                progress[row].publish(col + 1);
            }
        };
        std::thread::scope(|s| {
            for _ in 1..self.threads.min(rows) {
                s.spawn(work);
            }
            work();
        });
    }

    fn write_tiles(&self, h: &FrameHeader, probs: &Probs, lane: &Lane, data: &mut Vec<u8>) {
        let tiles = 1usize << h.tile_cols_log2;
        let tile_rows = 1usize << h.tile_rows_log2;
        let n = tiles * tile_rows;
        let out: Vec<Mutex<Vec<u8>>> = (0..n).map(|_| Mutex::default()).collect();
        let next = AtomicUsize::new(0);
        let work = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let (r, c) = (i / tiles, i % tiles);
            let of = |r| tile_offset(r, h.mi_rows(), h.tile_rows_log2).div_ceil(8);
            let mut e = BoolEncoder::default();
            for row in of(r)..of(r + 1) {
                lane.tokens[row * tiles + c].lock().unwrap_or_else(|e| e.into_inner()).write(probs, &mut e);
            }
            *out[i].lock().unwrap_or_else(|e| e.into_inner()) = e.finish();
        };
        std::thread::scope(|s| {
            for _ in 1..self.threads.min(n) {
                s.spawn(work);
            }
            work();
        });
        for (i, t) in out.into_iter().enumerate() {
            let t = t.into_inner().unwrap_or_else(|e| e.into_inner());
            if i + 1 < n {
                data.extend_from_slice(&(t.len() as u32).to_be_bytes());
            }
            data.extend_from_slice(&t);
        }
    }
}

/// The superblocks that are still to be searched, in rows of one frame or two.
struct Front {
    rows: usize,
    cols: usize,
    /// The next of each row.
    next: Vec<usize>,
    /// Whether it is being searched.
    busy: Vec<bool>,
    contexts: Vec<Contexts>,
    left: usize,
    /// Threads without work.
    waiting: usize,
}

impl Front {
    fn new(rows: usize, cols: usize, frames: usize) -> Front {
        let n = rows * frames;
        Front {
            rows,
            cols,
            next: vec![0; n],
            busy: vec![false; n],
            contexts: vec![Contexts::default(); n],
            left: n * cols,
            waiting: 0,
        }
    }

    /// The row whose next superblock should be searched first; `mine` if it is no worse.
    fn pick(&self, mine: usize) -> Option<usize> {
        let ready = |n: &usize| {
            let (n, at) = (*n, self.next[*n]);
            !self.busy[n]
                && at < self.cols
                && (n % self.rows == 0 || self.next[n - 1] > at)
                && (n < self.rows || self.next[n - self.rows] > at)
        };
        // superblocks one after the other from there to the last
        let way = |n: usize| {
            self.cols - self.next[n] + self.rows - n % self.rows + (n + self.rows < self.next.len()) as usize
        };
        (0..self.next.len()).filter(ready).max_by_key(|n| (way(*n), *n == mine, usize::MAX - *n))
    }
}

/// Between the contexts of the frame and those of a superblock.
///
/// # Safety
/// The columns are the caller's alone.
unsafe fn take_above(a: &Above, c: &mut Contexts, col: usize, take: bool) {
    // SAFETY: the arrays cover whole superblocks, and by the caller.
    unsafe {
        let copy = |shared: *mut u8, own: &mut [u8]| {
            if take {
                std::ptr::copy_nonoverlapping(shared, own.as_mut_ptr(), own.len());
            } else {
                std::ptr::copy_nonoverlapping(own.as_ptr(), shared, own.len());
            }
        };
        copy(a.nonzero[0].ptr().add(2 * col), &mut c.above[0]);
        for p in 1..3 {
            copy(a.nonzero[p].ptr().add(col), &mut c.above[p][..8]);
        }
        copy(a.partition.ptr().add(col), &mut c.above_partition);
    }
}

fn targets<P: Pixel>(rec: &Pic<P>) -> [Target<P>; 3] {
    [0, 1, 2].map(|i| Target {
        data: rec.planes[i].ptr(),
        stride: rec.planes[i].stride,
        sub: if i > 0 { (1, 1) } else { (0, 0) },
    })
}

/// Squared error of the luma of a row of superblocks after the loop filter at a level.
fn filtered_error<P: Pixel>(h: &FrameHeader, grid: &Grid, src: &Pic<P>, rec: &Pic<P>, level: u8, row: usize) -> u64 {
    let (s, r) = (&src.planes[0], &rec.planes[0]);
    let mut h = h.clone();
    h.lf.level = level;
    let levels = filter_levels(&h);
    let limits = Limits::new(h.lf.sharpness);
    let mut sum = 0;
    let stride = r.full.0 + 16;
    // the row in a buffer, with some of the one above
    let mut buffer = vec![P::default(); stride * (64 + 8)];
    let (top, n) = (row * 8, 64.min(r.full.1 - row * 8));
    let above = if row > 0 { 8 } else { 0 };
    for y in 0..n + above {
        // SAFETY: finished pictures, inside.
        let from = unsafe { r.row(0, top + y - above, r.full.0) };
        buffer[(y + 8 - above) * stride + 8..][..r.full.0].copy_from_slice(from);
    }
    if level > 0 {
        // SAFETY: the pointer is only used for this row and the 8 samples above it.
        let data = unsafe { buffer.as_mut_ptr().add(8 * stride + 8).wrapping_sub(top * stride) };
        let t = [Target { data, stride, sub: (0, 0) }];
        for col in (0..grid.cols).step_by(8) {
            // SAFETY: the buffer is this function's.
            unsafe {
                superblock(
                    &h,
                    grid,
                    &limits,
                    &t,
                    |b| levels[b.segment as usize][b.refs[0] as usize][mode_type(b.mode)],
                    row,
                    col,
                )
            };
        }
    }
    for y in 0..n.min(r.height - top) {
        // (the last rows change with the next superblocks)
        if y + 8 >= 64 {
            break;
        }
        // SAFETY: a finished picture.
        let a = unsafe { s.row(0, top + y, s.width) };
        let b = &buffer[(y + 8) * stride + 8..][..s.width];
        for (a, b) in a.chunks(64).zip(b.chunks(64)) {
            let mut row = 0u32;
            for (a, b) in a.iter().zip(b) {
                let d = P::distance(*a, *b) as u32;
                row += d * d;
            }
            sum += row as u64;
        }
    }
    sum
}
