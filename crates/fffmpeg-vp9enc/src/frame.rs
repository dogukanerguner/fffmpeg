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
use fffmpeg_vp9::tables::AC_QLOOKUP;
use fffmpeg_vp9::probs::{CompressedInfo, Counts, Modes, Probs, ReferenceMode};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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
    pub color: (u8, bool),
    /// For every 16x16 samples how much finer they should be: the logarithm of the step.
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
    above: Above,
    searchers: Vec<Mutex<Searcher<P>>>,
    tokens: Vec<Mutex<Tokens>>,
    /// The filter level the last frame got per step of the quantizer.
    filter: f64,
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
            above: Above::new(width.div_ceil(8)),
            searchers: (0..threads.max(1)).map(|_| Mutex::default()).collect(),
            tokens: Vec::new(),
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

    /// Puts the superblocks into segments with quantizers of their own.
    fn segments(&self, h: &mut FrameHeader, finer: &[f32]) -> Vec<u8> {
        let (cols, rows) = (self.width.div_ceil(16), self.height.div_ceil(16));
        let (sb_cols, sb_rows) = (cols.div_ceil(4), rows.div_ceil(4));
        let mut wanted = Vec::with_capacity(sb_cols * sb_rows);
        for r in 0..sb_rows {
            for c in 0..sb_cols {
                let (mut sum, mut n) = (0.0, 0);
                for y in 4 * r..(4 * r + 4).min(rows) {
                    for x in 4 * c..(4 * c + 4).min(cols) {
                        sum += finer[y * cols + x];
                        n += 1;
                    }
                }
                wanted.push((sum / n as f32).clamp(-0.6, 0.6));
            }
        }
        let table = &AC_QLOOKUP[0];
        let base = h.quant.base as usize;
        // eight steps, a tenth of an octave apart or more
        let least = wanted.iter().copied().fold(f32::MAX, f32::min);
        let most = wanted.iter().copied().fold(f32::MIN, f32::max);
        if most - least < 0.1 {
            return Vec::new();
        }
        let unit = ((most - least) / 7.0).max(0.1);
        let mut deltas = [0i16; 8];
        for (i, d) in deltas.iter_mut().enumerate() {
            let step = table[base] as f32 * (-(least + unit * i as f32)).exp2();
            let q = table.iter().position(|s| *s as f32 >= step).unwrap_or(255).max(1);
            *d = q as i16 - base as i16;
        }
        let map: Vec<u8> = wanted.iter().map(|w| (((w - least) / unit).round() as u8).min(7)).collect();
        let mut count = [0u32; 8];
        map.iter().for_each(|s| count[*s as usize] += 1);
        let p = |a: u32, b: u32| if a + b == 0 { 255 } else { (256 * a / (a + b)).clamp(1, 255) as u8 };
        let two = |i: usize| count[i] + count[i + 1];
        h.seg = Segmentation {
            enabled: true,
            update_map: true,
            tree_probs: [
                p(two(0) + two(2), two(4) + two(6)),
                p(two(0), two(2)),
                p(two(4), two(6)),
                p(count[0], count[1]),
                p(count[2], count[3]),
                p(count[4], count[5]),
                p(count[6], count[7]),
            ],
            features: deltas.map(|d| [(d != 0).then_some(d), None, None, None]),
            pred_probs: [255; 3],
            ..Segmentation::default()
        };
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
            sign_bias: [false, false, false, plan.future],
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
            quant: Quant { base: plan.q_index, ..Quant::default() },
            seg: Segmentation::default(),
            tile_cols_log2: self.tile_cols_log2,
            tile_rows_log2: self.tile_rows_log2,
            header_size: 0,
        }
    }

    /// Codes a picture, whose border is filled.
    pub fn encode(&mut self, plan: &Plan, src: &Pic<P>) -> Coded<P> {
        let mut h = self.header(plan);
        let map = plan.finer.as_ref().map_or(Vec::new(), |f| self.segments(&mut h, f));
        let independent = h.independent();
        if independent {
            self.contexts = std::array::from_fn(|_| Probs::default());
        }
        let context = h.context as usize;
        let start = self.contexts[context].clone();
        let modes = Modes {
            tx_mode: if h.lossless() { 0 } else { 4 },
            reference: if plan.future && !plan.key { ReferenceMode::Select } else { ReferenceMode::Single },
        };
        let grid = self.grid();
        let rec = self.picture(|_| ());
        let use_prev = self.last_shown && !h.error_resilient && !h.intra();
        let prev = self.last_grid.take().filter(|_| use_prev);
        let costs = Costs::new(&start, h.intra(), self.bit_depth);
        let steps = quantizers(&h);
        let step = steps[0][0][1] as f64 / 8.0;
        let lambda = steps.map(|s| (s[0][1] as f64 / 8.0).powi(2) * plan.lambda).map(|l| l.max(0.001));
        let refs: [Option<Arc<Pic<P>>>; 4] = std::array::from_fn(|i| {
            (i > 0 && !plan.key && plan.usable[i - 1]).then(|| self.slots[plan.refs[i - 1] as usize].clone()).flatten()
        });
        let shared = Shared {
            h: &h,
            modes,
            probs: &start,
            costs: &costs,
            grid: &grid,
            prev: prev.as_deref(),
            src,
            rec: &rec,
            refs: std::array::from_fn(|i| refs[i].as_deref()),
            quant: steps.map(|s| s.map(Quantizer::new)),
            lambda: lambda.map(Lambda::new),
            lambda_sad: lambda.map(|l| (l.sqrt() * 64.0).round().max(1.0) as u64),
            segments: &map,
            effort: self.effort,
        };
        let counts = self.search(&shared);
        // ---- loop filter
        if !h.lossless() {
            h.lf.level = self.choose_filter(&h, &grid, src, &rec, step);
            if h.lf.level > 0 {
                self.filter_picture(&h, &grid, &rec);
            }
        }
        // SAFETY: nobody else has the picture yet.
        unsafe { rec.extend() };
        // ---- headers
        let info = CompressedInfo {
            lossless: h.lossless(),
            intra: h.intra(),
            switchable_filter: h.filter == 4,
            compound_allowed: h.compound_allowed(),
            high_precision: h.high_precision,
        };
        let mut probs = start.clone();
        let compressed = header::compressed(&mut probs, &counts, &modes, &info);
        let mut data = header::uncompressed(&h, compressed.len());
        data.extend_from_slice(&compressed);
        self.write_tiles(&h, &probs, &mut data);
        // ---- what the decoder does after a frame (8.4)
        if !h.error_resilient && !h.parallel {
            let mut p = start;
            p.adapt_coefs(&counts, if !h.intra() && self.last_key { 128 } else { 112 });
            if h.intra() {
                (p.tx, p.skip) = (probs.tx, probs.skip);
            } else {
                p.adapt_others(&counts, h.filter == 4, modes.tx_mode == 4, h.high_precision);
            }
            probs = p;
        }
        if h.refresh_context {
            self.contexts[context] = probs;
        }
        self.last_key = h.key;
        self.last_shown = h.show;
        self.last_grid = Some(grid);
        for (i, s) in self.slots.iter_mut().enumerate() {
            if h.refresh >> i & 1 == 1 {
                *s = Some(rec.clone());
            }
        }
        Coded { data, rec, filter_level: h.lf.level }
    }

    /// Searches all superblocks, a row by each thread, each some superblocks behind the one above.
    fn search(&mut self, f: &Shared<P>) -> Box<Counts> {
        let (rows, cols) = (f.grid.rows.div_ceil(8), f.grid.cols.div_ceil(8));
        let tiles = 1usize << self.tile_cols_log2;
        self.tokens.resize_with(rows * tiles, Mutex::default);
        // the contexts above the first row
        for a in &mut self.above.nonzero {
            a.get_mut().fill(0);
        }
        self.above.partition.get_mut().fill(0);
        let (above, tokens) = (&self.above, &self.tokens);
        let progress: Vec<Progress> = (0..rows).map(|_| Progress::default()).collect();
        let next = AtomicUsize::new(0);
        let total = Mutex::new(Box::<Counts>::default());
        let work = |s: &Mutex<Searcher<P>>| {
            let mut s = s.lock().unwrap_or_else(|e| e.into_inner());
            let mut counts = Box::<Counts>::default();
            loop {
                let row = next.fetch_add(1, Ordering::Relaxed);
                if row >= rows {
                    break;
                }
                for tile in 0..tiles {
                    let of = |i| tile_offset(i, f.grid.cols, f.h.tile_cols_log2);
                    let span = (of(tile), of(tile + 1));
                    let mut out = tokens[row * tiles + tile].lock().unwrap_or_else(|e| e.into_inner());
                    out.clear();
                    let mut ctx = Contexts::default();
                    for col in (span.0..span.1).step_by(8) {
                        if row > 0 {
                            progress[row - 1].wait((col / 8 + 2).min(cols));
                        }
                        // SAFETY: the superblock is this thread's, and those around it are finished:
                        // to the left by this thread, above as just waited for.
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
                                counts: &mut counts,
                                out: &mut out,
                            };
                            e.superblock(&s.leaves, &mut ctx, row * 8, col);
                            take_above(above, &mut ctx, col, false);
                        }
                        progress[row].publish(col / 8 + 1);
                    }
                }
            }
            total.lock().unwrap_or_else(|e| e.into_inner()).add(&counts);
        };
        let n = self.threads.min(rows);
        std::thread::scope(|scope| {
            for s in &self.searchers[1..n] {
                scope.spawn(|| work(s));
            }
            work(&self.searchers[0]);
        });
        total.into_inner().unwrap_or_else(|e| e.into_inner())
    }

    /// The level of the loop filter that brings the picture nearest to the source.
    fn choose_filter(&mut self, h: &FrameHeader, grid: &Grid, src: &Pic<P>, rec: &Pic<P>, step: f64) -> u8 {
        let depth = 1 << (self.bit_depth - 8);
        let guess = (self.filter * step / depth as f64).round().clamp(0.0, 63.0) as i32;
        let known: Mutex<[Option<u64>; 64]> = Mutex::new([None; 64]);
        let try_level = |level: i32| {
            let e = filtered_error(h, grid, src, rec, level as u8);
            known.lock().unwrap_or_else(|e| e.into_inner())[level as usize] = Some(e);
        };
        let mut best = guess;
        for width in [4, 2, 1] {
            let list: Vec<i32> = [best, best - width, best + width]
                .into_iter()
                .filter(|l| (0..64).contains(l) && known.lock().unwrap_or_else(|e| e.into_inner())[*l as usize].is_none())
                .collect();
            if self.threads > 1 {
                std::thread::scope(|s| {
                    for l in &list {
                        s.spawn(|| try_level(*l));
                    }
                });
            } else {
                list.iter().for_each(|l| try_level(*l));
            }
            let k = known.lock().unwrap_or_else(|e| e.into_inner());
            best = (0..64).filter(|l| k[*l as usize].is_some()).min_by_key(|l| k[*l as usize]).unwrap();
        }
        if step > 1.0 {
            self.filter = 0.5 * self.filter + 0.5 * best as f64 / step * depth as f64;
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
                    superblock(h, grid, &limits, &planes, |b| levels[b.segment as usize][b.refs[0] as usize][mode_type(b.mode)], row * 8, col * 8)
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

    fn write_tiles(&self, h: &FrameHeader, probs: &Probs, data: &mut Vec<u8>) {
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
                self.tokens[row * tiles + c].lock().unwrap_or_else(|e| e.into_inner()).write(probs, &mut e);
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

/// Squared error of the luma after the loop filter at a level.
fn filtered_error<P: Pixel>(h: &FrameHeader, grid: &Grid, src: &Pic<P>, rec: &Pic<P>, level: u8) -> u64 {
    let (s, r) = (&src.planes[0], &rec.planes[0]);
    let mut h = h.clone();
    h.lf.level = level;
    let levels = filter_levels(&h);
    let limits = Limits::new(h.lf.sharpness);
    // rows of superblocks in a buffer with one above; every fourth of large pictures
    let every = if grid.rows > 60 { 4 } else { 1 };
    let mut sum = 0;
    let stride = r.full.0 + 16;
    let mut buffer = vec![P::default(); stride * (64 + 8)];
    for row in (0..grid.rows).step_by(8 * every) {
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
                    superblock(&h, grid, &limits, &t, |b| levels[b.segment as usize][b.refs[0] as usize][mode_type(b.mode)], row, col)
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
    }
    sum
}
