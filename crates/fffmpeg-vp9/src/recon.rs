//! From the bytes of a frame to samples: what the tiles say, prediction, residual and loop filter, a row
//! of superblocks at a time.
use crate::block::*;
use crate::header::FrameHeader;
use crate::inter::{predict, predict_scaled, width_written, Source};
use crate::intra::{self, Edges};
use crate::loopfilter::{superblock, Limits, Target};
use crate::mvpred::is_sub8x8;
use crate::parse::{filter_levels, quantizers, Above, Coef, Extent, FrameContext, Segments, Tile, TileData};
use crate::picture::{Picture, Samples, DONE};
use crate::pixel::Pixel;
use crate::probs::{Counts, Modes, Probs};
use crate::shared::Shared;
use crate::txfm;
use crate::watch::{PlaneWatch, Role};
use fffmpeg_core::{Error, Result};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// A picture that is predicted from.
#[derive(Clone)]
pub struct Reference {
    pub pic: Arc<Picture>,
    /// Its size relative to this one's, in 1 / 2^14; `None`: the same.
    pub scale: Option<(i32, i32)>,
}

impl Reference {
    /// `None` if the format or the size does not allow it (8.5.2.3).
    pub fn new(pic: Arc<Picture>, h: &FrameHeader) -> Option<Reference> {
        let (rw, rh) = (pic.width, pic.height);
        if pic.format != h.format || 2 * h.width < rw || 2 * h.height < rh || h.width > 16 * rw || h.height > 16 * rh {
            return None;
        }
        let scale = ((rw << 14) / h.width, (rh << 14) / h.height);
        let same = (rw, rh) == (h.width, h.height);
        Some(Reference { pic, scale: (!same).then_some((scale.0 as i32, scale.1 as i32)) })
    }
}

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the tiles of a frame could be read, which shows only on the way.
#[derive(Default)]
pub struct Verdict {
    /// The probabilities the frame ends with, if it changes them.
    said: Mutex<Option<Result<Option<Arc<Probs>>>>>,
    changed: Condvar,
    /// A tile ended too early.
    short: AtomicBool,
}

impl Verdict {
    /// That of a frame that has nothing to read.
    pub fn fine() -> Arc<Verdict> {
        let v = Arc::<Verdict>::default();
        v.say(Ok(None));
        v
    }

    /// The first word counts.
    fn say(&self, v: Result<Option<Arc<Probs>>>) {
        lock(&self.said).get_or_insert(v);
        self.changed.notify_all();
    }

    /// Whether the frame is good; `None`: not known yet.
    pub fn good(&self) -> Option<bool> {
        lock(&self.said).as_ref().map(|v| v.is_ok())
    }

    /// The error of a frame that is good, but has a tile that ends too early: what was missing was read as
    /// zeros, so there is a picture, which later ones are predicted from. Known with the verdict.
    pub fn overrun(&self) -> Option<Error> {
        self.short.load(Ordering::SeqCst).then(|| Error::invalid("vp9: a tile ends too early"))
    }

    /// Waits for the verdict.
    pub fn settled(&self) {
        drop(self.changed.wait_while(lock(&self.said), |s| s.is_none()).unwrap_or_else(|e| e.into_inner()));
    }

    /// Waits for the verdict, and takes the error if it is that.
    pub fn known(&self) -> Result<()> {
        self.settled();
        match self.good() {
            Some(false) => self.wait().map(|_| ()),
            _ => Ok(()),
        }
    }

    /// Waits for the verdict; what is with it, or the error, which is given once.
    pub fn wait(&self) -> Result<Option<Arc<Probs>>> {
        let s = lock(&self.said);
        let mut s = self.changed.wait_while(s, |s| s.is_none()).unwrap_or_else(|e| e.into_inner());
        match s.as_mut() {
            Some(Ok(p)) => Ok(p.clone()),
            Some(Err(e)) => Err(std::mem::replace(e, Error::invalid("vp9: damaged frame"))),
            None => Ok(None),
        }
    }
}

/// How the probabilities change by what a frame has (8.4).
pub struct Adaptation {
    /// Those the frame started from, before its compressed header.
    pub from: Probs,
    pub coef_factor: u32,
}

/// How far the parts of a frame are. A part is some neighbouring columns of tiles; nothing in a tile
/// depends on those beside it but the loop filter.
pub struct Parts {
    /// Rows of superblocks by part: read, and predicted.
    read: Vec<AtomicUsize>,
    predicted: Vec<AtomicUsize>,
    /// The next row of superblocks to filter, and whether somebody is at it.
    filter: AtomicUsize,
    filtering: AtomicBool,
    /// Parts that are still worked on.
    open: AtomicUsize,
    /// The values in the parts that are read, and how many these are.
    counts: Mutex<(usize, Option<Box<Counts>>)>,
    damaged: AtomicBool,
}

impl Parts {
    pub fn new(n: usize) -> Parts {
        let zeros = || (0..n).map(|_| AtomicUsize::new(0)).collect();
        Parts {
            read: zeros(),
            predicted: zeros(),
            filter: AtomicUsize::new(0),
            filtering: AtomicBool::new(false),
            open: AtomicUsize::new(n),
            counts: Mutex::default(),
            damaged: AtomicBool::new(false),
        }
    }

    pub fn len(&self) -> usize {
        self.read.len()
    }

    pub fn is_empty(&self) -> bool {
        self.read.is_empty()
    }
}

/// The rows that all parts are through with.
fn least(parts: &[AtomicUsize]) -> usize {
    parts.iter().map(|p| p.load(Ordering::SeqCst)).min().unwrap_or(0)
}

/// What it takes to turn the bytes of a frame into a picture.
pub struct Job {
    pub header: Arc<FrameHeader>,
    pub modes: Modes,
    pub probs: Probs,
    pub data: Vec<u8>,
    /// Where in `data` the tiles are, row by row.
    pub tiles: Vec<Range<usize>>,
    pub above: Above,
    pub grid: Arc<Grid>,
    /// The frame before, if its motion counts.
    pub prev: Option<Arc<Grid>>,
    pub prev_segments: Option<Arc<Segments>>,
    pub segments: Option<Arc<Segments>>,
    pub pic: Arc<Picture>,
    pub refs: [Option<Reference>; 3],
    /// Present if later frames start from the probabilities this one ends with.
    pub adaptation: Option<Adaptation>,
    /// Read everything before the prediction, so that the next frame can start.
    pub ahead: bool,
    pub parts: Parts,
    pub verdict: Arc<Verdict>,
    /// For the check of who touches what.
    pub number: u32,
}

impl Job {
    fn context(&self) -> FrameContext<'_> {
        let h = &*self.header;
        FrameContext {
            h,
            modes: self.modes,
            probs: &self.probs,
            grid: &self.grid,
            prev: self.prev.as_deref(),
            prev_segments: self.prev_segments.as_deref(),
            segments: self.segments.as_deref(),
            above: &self.above,
            usable: [true, self.refs[0].is_some(), self.refs[1].is_some(), self.refs[2].is_some()],
            quant: quantizers(h),
            levels: filter_levels(h),
            counted: self.adaptation.is_some(),
        }
    }

    /// The tiles of a part, row by row.
    fn tiles(&self, part: usize) -> Result<Vec<Tile<'_>>> {
        let (rows, cols) = (1 << self.header.tile_rows_log2, 1 << self.header.tile_cols_log2);
        let n = self.parts.len();
        let all = (0..rows).flat_map(|r| (part * cols / n..(part + 1) * cols / n).map(move |c| (r, c)));
        all.map(|(r, c)| Tile::new(&self.header, &self.data[self.tiles[r * cols + c].clone()], r, c)).collect()
    }

    /// The blocks up to a row are known.
    fn known(&self, rows: usize) {
        self.grid.known(rows);
        if let Some(s) = &self.segments {
            s.map.watch.done(0..rows.saturating_mul(self.grid.cols));
            s.parsed.publish(rows);
        }
    }

    /// A part has read the superblocks at block row `row`.
    fn row_read(&self, part: usize, row: usize) {
        self.parts.read[part].store(row / 8 + 1, Ordering::SeqCst);
        self.known(least(&self.parts.read) * 8);
    }

    /// Some tiles are read to their ends.
    fn tiles_read(&self, tiles: &[Tile]) {
        if tiles.iter().any(|t| t.overrun()) {
            self.verdict.short.store(true, Ordering::SeqCst);
        }
    }

    /// A part is read to its end, with these values; if it is the last, the frame is good.
    fn part_read(&self, counts: &Counts) {
        let mut all = lock(&self.parts.counts);
        all.0 += 1;
        if self.adaptation.is_some() {
            all.1.get_or_insert_default().add(counts);
        }
        if all.0 < self.parts.len() {
            return;
        }
        let h = &*self.header;
        let probs = self.adaptation.as_ref().zip(all.1.take()).map(|(a, counts)| {
            let mut p = a.from.clone();
            p.adapt_coefs(&counts, a.coef_factor);
            if h.intra() {
                (p.tx, p.skip) = (self.probs.tx, self.probs.skip);
            } else {
                p.adapt_others(&counts, h.filter == 4, self.modes.tx_mode == 4, h.high_precision);
            }
            Arc::new(p)
        });
        self.verdict.say(Ok(probs));
    }

    /// Filters the rows of superblocks that all parts have predicted, unless another thread is at it, which then
    /// does these as well.
    fn filter<P: Pixel>(&self, planes: &[Target<P>; 3], limits: &Limits) {
        let h = &*self.header;
        let p = &self.parts;
        let rows = h.mi_rows().div_ceil(8);
        let ready = || p.filter.load(Ordering::SeqCst) < least(&p.predicted);
        while ready() && !p.filtering.swap(true, Ordering::SeqCst) {
            let role = Role::filter(self.number);
            while ready() {
                let i = p.filter.load(Ordering::SeqCst);
                for (w, t) in self.pic.watch.iter().zip(planes) {
                    w.take(i * 64 >> t.sub.1, 64 >> t.sub.1);
                }
                if h.lf.level > 0 {
                    for col in (0..h.mi_cols()).step_by(8) {
                        // SAFETY: the picture is this job's. All parts have predicted this row and those above, and
                        // have kept a copy of the last line for the next: `predicted` says so, which they store after
                        // that. This is the only thread that filters, by `filtering`. The 8 samples above the row,
                        // which change as well, are not announced yet. The blocks of the row are, and do not change.
                        unsafe { superblock(h, &self.grid, limits, planes, |b| b.level, i * 8, col) };
                    }
                }
                // (the filter of the next row changes up to 8 samples, 16 with half the chroma rows)
                self.pic.publish(if i + 1 < rows { (i + 1) * 64 - 16 } else { DONE });
                p.filter.store(i + 1, Ordering::SeqCst);
            }
            drop(role);
            p.filtering.store(false, Ordering::SeqCst);
        }
    }
}

/// The planes of a picture with samples of type `P`.
pub trait PlanesOf: Pixel {
    fn planes(s: &Samples) -> Option<&[Shared<Self>; 3]>;
}
impl PlanesOf for u8 {
    fn planes(s: &Samples) -> Option<&[Shared<u8>; 3]> {
        match s {
            Samples::Eight(p) => Some(p),
            _ => None,
        }
    }
}
impl PlanesOf for u16 {
    fn planes(s: &Samples) -> Option<&[Shared<u16>; 3]> {
        match s {
            Samples::High(p) => Some(p),
            _ => None,
        }
    }
}

/// What a thread reads.
#[derive(Default)]
struct Lists {
    /// Tile by tile, or a row of superblocks of one tile.
    tiles: Vec<TileData>,
    counts: Counts,
}

/// Buffers of a thread that decodes pictures.
#[derive(Default)]
pub struct Worker {
    lists: Lists,
    eight: Option<Box<Scratch<u8>>>,
    high: Option<Box<Scratch<u16>>>,
}

pub struct Scratch<P> {
    /// The last row of samples of the superblocks above, before the loop filter.
    above: [Vec<P>; 3],
    coefs: Box<[i32; 1024]>,
    edges: Edges<P>,
}

impl<P: Pixel> Default for Scratch<P> {
    fn default() -> Self {
        Scratch { above: Default::default(), coefs: Box::new([0; 1024]), edges: Edges::default() }
    }
}

/// Announces the end of a frame, after its last part, whatever happens.
struct Finish<'a>(&'a Job);
impl Drop for Finish<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.damaged(Error::invalid("vp9: damaged frame"));
        }
        if self.0.parts.open.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.0.known(DONE);
            self.0.pic.publish(DONE);
        }
    }
}

impl Job {
    fn damaged(&self, e: Error) {
        self.verdict.say(Err(e));
        self.parts.damaged.store(true, Ordering::Relaxed);
    }
}

impl Worker {
    /// Does a part of a job.
    pub fn run(&mut self, job: &Job, part: usize) {
        let _finish = Finish(job);
        let _role = Role::part(job.number, part);
        let result = match job.header.format.bit_depth {
            8 => picture::<u8>(job, part, self.eight.get_or_insert_default(), &mut self.lists),
            _ => picture::<u16>(job, part, self.high.get_or_insert_default(), &mut self.lists),
        };
        if let Err(e) = result {
            job.damaged(e);
        }
    }
}

fn picture<P: PlanesOf>(job: &Job, part: usize, scratch: &mut Scratch<P>, lists: &mut Lists) -> Result<()> {
    let h = &*job.header;
    let Some(planes) = P::planes(&job.pic.samples) else { return Ok(()) };
    let mut tiles = job.tiles(part)?;
    let across = tiles.len() >> h.tile_rows_log2;
    let f = job.context();
    let Lists { tiles: lists, counts } = lists;
    if f.counted {
        *counts = Counts::default();
    }
    lists.resize_with(lists.len().max(if job.ahead { tiles.len() } else { 1 }), TileData::default);
    if job.ahead {
        lists.iter_mut().for_each(|l| l.clear());
        for (tiles, lists) in tiles.chunks_mut(across).zip(lists.chunks_mut(across)) {
            for row in (tiles[0].rows.0..tiles[0].rows.1).step_by(8) {
                if job.parts.damaged.load(Ordering::Relaxed) {
                    return Ok(());
                }
                for (t, list) in tiles.iter_mut().zip(lists.iter_mut()) {
                    // SAFETY: what the row writes are columns of this part, which one thread does; the rows go down.
                    unsafe { t.row(&f, row, list, counts)? };
                }
                job.row_read(part, row);
            }
            job.tiles_read(tiles);
        }
        job.part_read(counts);
    }
    for (p, s) in job.pic.strides.iter().enumerate() {
        // (every row of superblocks but the first has written it before it is read)
        scratch.above[p].resize(*s, P::default());
    }
    let subs = [(0, 0), (h.format.sub_x, h.format.sub_y), (h.format.sub_x, h.format.sub_y)];
    let targets: [Target<P>; 3] =
        std::array::from_fn(|p| Target { data: planes[p].ptr(), stride: job.pic.strides[p], sub: subs[p] });
    let mut refs: [Option<(&Reference, [Source<'_, P>; 3])>; 3] = [const { None }; 3];
    for (to, r) in refs.iter_mut().zip(&job.refs) {
        let Some(r) = r else { continue };
        let Some(p) = P::planes(&r.pic.samples) else { continue };
        *to = Some((
            r,
            std::array::from_fn(|i| {
                let (w, h) = r.pic.plane_size(i);
                let last = (w as i32 - 1, h as i32 - 1);
                Source { data: p[i].ptr(), stride: r.pic.strides[i], last, watch: Some(&r.pic.watch[i]) }
            }),
        ));
    }
    let limits = Limits::new(h.lf.sharpness);
    let mut r = Recon {
        h,
        grid: &job.grid,
        planes: targets,
        refs,
        watch: &job.pic.watch,
        s: scratch,
        max: (1 << h.format.bit_depth) - 1,
    };
    let rows = h.mi_rows();
    for (tile_row, tiles) in tiles.chunks_mut(across).enumerate() {
        let cols = (tiles[0].cols.0, tiles[across - 1].cols.1);
        for (i, row) in (tiles[0].rows.0..tiles[0].rows.1).step_by(8).enumerate() {
            if job.parts.damaged.load(Ordering::Relaxed) {
                return Ok(());
            }
            for (c, t) in tiles.iter_mut().enumerate() {
                if job.ahead {
                    // SAFETY: the row was read before. The columns of the picture are this part's, and nobody else
                    // touches the row before `predicted` says that the part is through with it.
                    unsafe { r.tile_row(&lists[tile_row * across + c], i) };
                    continue;
                }
                let list = &mut lists[0];
                list.clear();
                // SAFETY: as above.
                unsafe { t.row(&f, row, list, counts)? };
                // SAFETY: as above.
                unsafe { r.tile_row(list, 0) };
            }
            if !job.ahead {
                job.row_read(part, row);
                if row + 8 >= tiles[0].rows.1 {
                    job.tiles_read(tiles);
                }
                if row + 8 >= rows {
                    job.part_read(counts);
                }
            }
            r.keep_line((row + 8).min(rows), cols);
            job.parts.predicted[part].store(row / 8 + 1, Ordering::SeqCst);
            job.filter(&r.planes, &limits);
        }
    }
    Ok(())
}

struct Recon<'a, P> {
    h: &'a FrameHeader,
    grid: &'a Grid,
    planes: [Target<P>; 3],
    refs: [Option<(&'a Reference, [Source<'a, P>; 3])>; 3],
    /// Whom the samples belong to.
    watch: &'a [PlaneWatch; 3],
    s: &'a mut Scratch<P>,
    max: i32,
}

impl<P: PlanesOf> Recon<'_, P> {
    /// Keeps the last row of samples above block row `end` as it is before the loop filter, from
    /// one column of blocks to another.
    fn keep_line(&mut self, end: usize, cols: (usize, usize)) {
        for (p, t) in self.planes.iter().enumerate() {
            let y = (end * 8 >> t.sub.1) - 1;
            let (from, to) = (cols.0 * 8 >> t.sub.0, cols.1 * 8 >> t.sub.0);
            self.watch[p].read(from, y, to - from, 1);
            // SAFETY: part of a row of the picture, whose columns are the caller's, as is the row: the filter takes
            // it only once `predicted` is stored, after this.
            let row = unsafe { std::slice::from_raw_parts(t.data.add(y * t.stride + from), to - from) };
            self.s.above[p][from..to].copy_from_slice(row);
        }
    }

    /// Predicts a row of superblocks of a tile, from its entry `i` in the lists.
    ///
    /// # Safety
    /// The tile is the caller's part's, which has read the row and predicted those above.
    unsafe fn tile_row(&mut self, t: &TileData, i: usize) {
        let Some(start) = t.starts.get(i) else { return };
        let end = t.starts.get(i + 1).map_or(t.blocks.len(), |s| s.blocks);
        let mut counts = t.counts[start.counts..].iter();
        let mut coefs = &t.coefs[start.coefs..];
        for at in &t.blocks[start.blocks..end] {
            let (row, col) = (at.0 as usize, at.1 as usize);
            // SAFETY: the blocks of this row are known: the caller's own.
            let b = unsafe { self.grid.at(row, col) };
            for plane in 0..3 {
                let e = Extent::of(self.h, b, plane, row, col);
                if b.is_inter() {
                    // SAFETY: by the caller.
                    unsafe { self.inter(b, plane, &e, row, col) };
                    if b.skip {
                        continue;
                    }
                }
                let step = 1 << e.tx;
                let t_ = self.planes[plane];
                for y in (0..e.inside.1).step_by(step) {
                    for x in (0..e.inside.0).step_by(step) {
                        if !b.is_inter() || !b.skip {
                            self.watch[plane].write((e.x4 + x) * 4, (e.y4 + y) * 4, 4 * step, 4 * step);
                        }
                        // SAFETY: inside the planes, which go on to whole superblocks.
                        let dst = unsafe { t_.data.add((e.y4 + y) * 4 * t_.stride + (e.x4 + x) * 4) };
                        if !b.is_inter() {
                            let have = (col > t.cols.0 || x > 0, row > 0 || y > 0);
                            let mode = match plane {
                                0 if is_sub8x8(b.size) => b.sub_modes[y * 2 + x],
                                0 => b.mode,
                                _ => b.uv_mode,
                            };
                            let right = x + step < e.w4;
                            // SAFETY: by the caller.
                            unsafe { self.intra(plane, mode, &e, (x, y), have, right, dst) };
                        }
                        if b.skip {
                            continue;
                        }
                        let n = *counts.next().unwrap_or(&0) as usize;
                        if n > 0 {
                            let (here, rest) = coefs.split_at(n.min(coefs.len()));
                            coefs = rest;
                            let tx_type = self.tx_type(b, plane, e.tx, x, y);
                            // SAFETY: by the caller.
                            unsafe { self.residual(here, e.tx as usize, tx_type, dst, t_.stride) };
                        }
                    }
                }
            }
        }
    }

    fn tx_type(&self, b: &Block, plane: usize, tx: u8, x: usize, y: usize) -> usize {
        let mode = if plane > 0 || tx == 3 || b.is_inter() {
            return 0;
        } else if is_sub8x8(b.size) {
            b.sub_modes[y * 2 + x]
        } else {
            b.mode
        };
        MODE_TO_TX[mode as usize] as usize
    }

    /// Adds what `coefs` say to a transform block.
    ///
    /// # Safety
    /// `dst` points to the samples of the block, which are the caller's alone.
    unsafe fn residual(&mut self, coefs: &[Coef], tx: usize, tx_type: usize, dst: *mut P, stride: usize) {
        let log2 = 2 + tx as u32;
        let mask = (1 << log2) - 1;
        let (mut rows, mut cols) = (0, 0);
        for c in coefs {
            let (r, k) = (c.pos as usize >> log2, c.pos as usize & mask);
            rows |= r;
            cols |= k;
            self.s.coefs[(k << log2 | r) & 1023] = c.value;
        }
        // (a bound: the next power of two)
        let bound = |v: usize| (v + 1).next_power_of_two();
        // SAFETY: by the caller.
        unsafe {
            if self.h.lossless() {
                txfm::inverse_wht_add(&mut self.s.coefs, dst, stride, self.max);
            } else {
                txfm::inverse_add(&mut self.s.coefs, bound(rows), bound(cols), tx, tx_type, dst, stride, self.max);
            }
        }
    }

    /// 8.5.1: collects the neighbours, then predicts.
    ///
    /// # Safety
    /// As for [`Recon::tile_row`]; `dst` is where the block is.
    unsafe fn intra(
        &mut self,
        plane: usize,
        mode: u8,
        e: &Extent,
        (x, y): (usize, usize),
        (left, above): (bool, bool),
        right: bool,
        dst: *mut P,
    ) {
        let t = self.planes[plane];
        let n = 4usize << e.tx;
        let (px, py) = ((e.x4 + x) * 4, (e.y4 + y) * 4);
        let base = 1 << (self.h.format.bit_depth - 1);
        let edges = &mut self.s.edges;
        if above {
            // the row above, unfiltered
            let width = self.h.mi_cols() * 8 >> t.sub.0;
            let wanted = if right && INTRA_RIGHT(e.tx) { 2 * n } else { n };
            let there = wanted.min(width - px);
            let before = left as usize;
            // (with the one to the left, if that counts)
            let line = if py % (64 >> t.sub.1) == 0 {
                &self.s.above[plane][px - before..px + there]
            } else {
                self.watch[plane].read(px - before, py - 1, before + there, 1);
                // SAFETY: part of a row of this picture, in columns of the caller, written before; it is in the
                // same row of superblocks, so that the filter is not there yet.
                unsafe { std::slice::from_raw_parts(t.data.add((py - 1) * t.stride + px - before), before + there) }
            };
            edges.above[1..=there].copy_from_slice(&line[before..]);
            let last = if wanted == n && there == n { edges.above[n] } else { line[before + there - 1] };
            edges.above[1 + there..=2 * n].fill(last);
            edges.above[0] = if left { line[0] } else { P::new(base + 1) };
        } else {
            edges.above[..=2 * n].fill(P::new(base - 1));
        }
        if left {
            let height = self.h.mi_rows() * 8 >> t.sub.1;
            self.watch[plane].read(px - 1, py.min(height - 1), 1, n.min(height - py.min(height - 1)));
            for (i, l) in edges.left[..n].iter_mut().enumerate() {
                // SAFETY: inside the picture, to the left of the block: in the same tile, written before.
                *l = unsafe { *t.data.add((py + i).min(height - 1) * t.stride + px - 1) };
            }
        } else {
            edges.left[..n].fill(P::new(base + 1));
        }
        // SAFETY: by the caller.
        unsafe { intra::predict(mode, e.tx as usize, edges, (left, above), dst, t.stride, self.h.format.bit_depth) };
    }

    /// 8.5.2
    ///
    /// # Safety
    /// As for [`Recon::tile_row`].
    unsafe fn inter(&mut self, b: &Block, plane: usize, e: &Extent, row: usize, col: usize) {
        let t = self.planes[plane];
        for list in 0..1 + (b.refs[1] > 0) as usize {
            let Some((r, sources)) = &self.refs[b.refs[list] as usize - 1] else { continue };
            let s = &sources[plane];
            let one = |x4: usize, y4: usize, w: usize, h: usize, mv: (i32, i32)| {
                let (px, py) = ((e.x4 + x4) * 4, (e.y4 + y4) * 4);
                let mv = clamp_mv(self.h, b, mv, t.sub, row, col);
                let scaled = r.scale.is_some();
                self.watch[plane].write(px, py, if scaled { w } else { width_written(w) }, h);
                // SAFETY: inside the planes, and by the caller. Of the other picture the rows that the filters reach
                // are waited for before they are read: nobody writes those any more.
                unsafe {
                    let dst = t.data.add(py * t.stride + px);
                    let Some((sx, sy)) = r.scale else {
                        let (x, y) = (px as i32 * 16 + mv.1, py as i32 * 16 + mv.0);
                        let last = ((y >> 4) + h as i32 + 4).clamp(0, s.last.1) as usize;
                        r.pic.progress.wait(((last + 1) << t.sub.1).min(r.pic.height));
                        predict(s, (x, y), (w, h), b.filter, dst, t.stride, list > 0, self.max);
                        return;
                    };
                    let scaled = |v: i64, s: i32| ((v * s as i64) >> 14) as i32;
                    let start = |p: usize, sub: u8, mv: i32, s: i32| {
                        let frac = scaled(16 * (p << sub) as i64, s) & 15;
                        (scaled(p as i64, s) << 4) + scaled(mv as i64, s) + frac
                    };
                    let (x, y) = (start(px, t.sub.0, mv.1, sx), start(py, t.sub.1, mv.0, sy));
                    let steps = (scaled(16, sx), scaled(16, sy));
                    r.pic.progress.wait(DONE);
                    predict_scaled(s, (x, y), steps, (w, h), b.filter, dst, t.stride, list > 0, self.max);
                }
            };
            if !is_sub8x8(b.size) {
                let mv = b.mvs[0][list];
                one(0, 0, e.inside.0 * 4, e.inside.1 * 4, (mv.row as i32, mv.col as i32));
                continue;
            }
            for y in 0..e.h4 {
                for x in 0..e.w4 {
                    let i = y * e.w4 + x;
                    let sum = |parts: &[usize]| {
                        let n = parts.len() as i32;
                        let of = |f: fn(&Mv) -> i16| {
                            let v = parts.iter().map(|p| f(&b.mvs[*p & 3][list]) as i32).sum::<i32>();
                            (if v < 0 { v - n / 2 } else { v + n / 2 }) / n
                        };
                        (of(|m| m.row), of(|m| m.col))
                    };
                    let mv = match (plane > 0, t.sub) {
                        (false, _) | (_, (0, 0)) => sum(&[i]),
                        (_, (0, _)) => sum(&[i, i + 2]),
                        (_, (_, 0)) => sum(&[i, i + 1]),
                        _ => sum(&[0, 1, 2, 3]),
                    };
                    one(x, y, 4, 4, mv);
                }
            }
        }
    }
}

/// Whether a transform block of this size takes samples from above to the right.
#[allow(non_snake_case)]
fn INTRA_RIGHT(tx: u8) -> bool {
    tx == 0
}

/// 8.5.2.2: in sixteenths of a sample of the plane.
pub fn clamp_mv(h: &FrameHeader, b: &Block, mv: (i32, i32), (sx, sy): (u8, u8), row: usize, col: usize) -> (i32, i32) {
    let one = |mv: i32, at: usize, len: u8, all: usize, sub: u8| {
        let (at, len) = (at as i32, len as i32);
        let to_start = -(at * 8 * 16) >> sub;
        let to_end = ((all as i32 - len - at) * 8 * 16) >> sub;
        let spel = (4 + (len * 8 >> sub)) << 4;
        (2 * mv >> sub).clamp(to_start - spel, (to_end + spel - 16).max(to_start - spel))
    };
    let (w, h8) = (W8[b.size as usize], H8[b.size as usize]);
    (one(mv.0, row, h8, h.mi_rows(), sy), one(mv.1, col, w, h.mi_cols(), sx))
}
