//! From the bytes of a frame to samples: what the tiles say, prediction, residual and loop filter, a row
//! of superblocks at a time.
use crate::block::*;
use crate::header::FrameHeader;
use crate::inter::{predict, predict_scaled, Source};
use crate::intra::{self, Edges};
use crate::loopfilter::{superblock, Limits, Target};
use crate::mvpred::is_sub8x8;
use crate::parse::{filter_levels, quantizers, Above, Coef, Extent, FrameContext, Segments, Tile, TileData};
use crate::picture::{Picture, Samples, DONE};
use crate::pixel::Pixel;
use crate::probs::{Counts, Modes, Probs};
use crate::shared::Shared;
use crate::txfm;
use fffmpeg_core::{Error, Result};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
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
}

impl Verdict {
    /// The first word counts.
    fn say(&self, v: Result<Option<Arc<Probs>>>) {
        lock(&self.said).get_or_insert(v);
        self.changed.notify_all();
    }

    /// Whether the frame is good; `None`: not known yet.
    pub fn good(&self) -> Option<bool> {
        lock(&self.said).as_ref().map(|v| v.is_ok())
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

/// A column of tiles read ahead of the prediction.
#[derive(Default)]
struct Column {
    tiles: Vec<TileData>,
    counts: Counts,
    error: Option<Error>,
}

/// The columns of a frame that is read whole before it is predicted, by several threads.
pub struct Columns {
    list: Vec<Mutex<Column>>,
    /// The next one to read, and how many are not done.
    next: AtomicUsize,
    open: Mutex<usize>,
    done: Condvar,
}

impl Columns {
    /// `used`: lists to fill again.
    pub fn new(n: usize, mut used: Vec<TileData>) -> Columns {
        let list = (0..n).map(|_| Mutex::new(Column { tiles: used.pop().into_iter().collect(), ..Column::default() }));
        Columns { list: list.collect(), next: AtomicUsize::new(0), open: Mutex::new(n), done: Condvar::new() }
    }
}

/// What it takes to turn the bytes of a frame into a picture.
pub struct Job {
    pub header: Arc<FrameHeader>,
    pub modes: Modes,
    pub probs: Probs,
    pub data: Vec<u8>,
    /// Where in `data` the tiles are, row by row.
    pub parts: Vec<Range<usize>>,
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
    /// Read everything first, so that the next frame can start.
    pub columns: Option<Columns>,
    pub verdict: Arc<Verdict>,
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

    fn tile(&self, row: usize, col: usize) -> Result<Tile<'_>> {
        let part = &self.parts[(row << self.header.tile_cols_log2) + col];
        Tile::new(&self.header, &self.data[part.clone()], row, col)
    }

    /// The blocks up to a row are known.
    fn parsed(&self, rows: usize) {
        self.grid.parsed.publish(rows);
        if let Some(s) = &self.segments {
            s.parsed.publish(rows);
        }
    }

    /// All tiles are read: the frame is good.
    fn read(&self, counts: &Counts) {
        self.parsed(DONE);
        let h = &*self.header;
        let probs = self.adaptation.as_ref().map(|a| {
            let mut p = a.from.clone();
            p.adapt_coefs(counts, a.coef_factor);
            if h.intra() {
                (p.tx, p.skip) = (self.probs.tx, self.probs.skip);
            } else {
                p.adapt_others(counts, h.filter == 4, self.modes.tx_mode == 4, h.high_precision);
            }
            Arc::new(p)
        });
        self.verdict.say(Ok(probs));
    }

    /// Reads columns of tiles until there are no more.
    pub fn read_columns(&self) {
        struct Done<'a>(&'a Columns);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                *lock(&self.0.open) -= 1;
                self.0.done.notify_all();
            }
        }
        let Some(all) = &self.columns else { return };
        let mut f = None;
        loop {
            let i = all.next.fetch_add(1, Ordering::Relaxed);
            let Some(column) = all.list.get(i) else { return };
            let _done = Done(all);
            let mut column = lock(column);
            // (stays if the thread panics)
            column.error = Some(Error::invalid("vp9: damaged tile"));
            let result = self.read_column(f.get_or_insert_with(|| self.context()), i, &mut column);
            column.error = result.err();
        }
    }

    fn read_column(&self, f: &FrameContext, i: usize, to: &mut Column) -> Result<()> {
        let n = 1 << self.header.tile_rows_log2;
        to.tiles.resize_with(n, TileData::default);
        for (r, out) in to.tiles.iter_mut().enumerate() {
            out.clear();
            let mut tile = self.tile(r, i)?;
            for row in (tile.rows.0..tile.rows.1).step_by(8) {
                // SAFETY: the column was given to this thread alone, and its tiles are read in order.
                unsafe { tile.row(f, row, out, &mut to.counts)? };
            }
        }
        Ok(())
    }

    /// Reads all columns, with the help of others; gives what is in them if they are good.
    fn read_all<'a>(&self, all: &'a Columns) -> Option<Vec<MutexGuard<'a, Column>>> {
        self.read_columns();
        drop(all.done.wait_while(lock(&all.open), |n| *n > 0).unwrap_or_else(|e| e.into_inner()));
        let mut list: Vec<_> = all.list.iter().map(lock).collect();
        if let Some(e) = list.iter_mut().find_map(|c| c.error.take()) {
            self.verdict.say(Err(e));
            return None;
        }
        let (first, rest) = list.split_first_mut()?;
        rest.iter().for_each(|c| first.counts.add(&c.counts));
        self.read(&first.counts);
        Some(list)
    }

    /// The lists of a job that ended.
    pub fn used(&mut self) -> Vec<TileData> {
        let Some(c) = self.columns.take() else { return Vec::new() };
        c.list.into_iter().flat_map(|c| c.into_inner().unwrap_or_else(|e| e.into_inner()).tiles).collect()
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

/// Buffers of a thread that decodes pictures.
#[derive(Default)]
pub struct Worker {
    list: TileData,
    counts: Counts,
    eight: Option<Box<Scratch<u8>>>,
    high: Option<Box<Scratch<u16>>>,
}

pub struct Scratch<P> {
    /// The last row of samples of the superblocks above, before the loop filter, and the one
    /// being collected.
    above: [Vec<P>; 3],
    next: [Vec<P>; 3],
    coefs: Box<[i32; 1024]>,
    edges: Edges<P>,
}

impl<P: Pixel> Default for Scratch<P> {
    fn default() -> Self {
        Scratch {
            above: Default::default(),
            next: Default::default(),
            coefs: Box::new([0; 1024]),
            edges: Edges::default(),
        }
    }
}

/// Announces the end of a frame whatever happens.
struct Finish<'a>(&'a Job);
impl Drop for Finish<'_> {
    fn drop(&mut self) {
        // (counts only if there was no word before)
        self.0.verdict.say(Err(Error::invalid("vp9: damaged frame")));
        self.0.parsed(DONE);
        self.0.pic.progress.publish(DONE);
    }
}

impl Worker {
    pub fn run(&mut self, job: &Job) {
        let _finish = Finish(job);
        let result = match job.header.format.bit_depth {
            8 => picture::<u8>(job, self.eight.get_or_insert_default(), &mut self.list, &mut self.counts),
            _ => picture::<u16>(job, self.high.get_or_insert_default(), &mut self.list, &mut self.counts),
        };
        if let Err(e) = result {
            job.verdict.say(Err(e));
        }
    }
}

fn picture<P: PlanesOf>(job: &Job, scratch: &mut Scratch<P>, list: &mut TileData, counts: &mut Counts) -> Result<()> {
    let h = &*job.header;
    let Some(planes) = P::planes(&job.pic.samples) else { return Ok(()) };
    let ahead = match &job.columns {
        Some(c) => match job.read_all(c) {
            Some(v) => Some(v),
            None => return Ok(()),
        },
        None => None,
    };
    for (p, s) in job.pic.strides.iter().enumerate() {
        for v in [&mut scratch.above[p], &mut scratch.next[p]] {
            v.clear();
            v.resize(*s, P::default());
        }
    }
    let subs = [(0, 0), (h.format.sub_x, h.format.sub_y), (h.format.sub_x, h.format.sub_y)];
    let targets: [Target<P>; 3] =
        std::array::from_fn(|p| Target { data: planes[p].ptr(), stride: job.pic.strides[p], sub: subs[p] });
    let mut refs: [Option<(&Reference, [Source<P>; 3])>; 3] = [const { None }; 3];
    for (to, r) in refs.iter_mut().zip(&job.refs) {
        let Some(r) = r else { continue };
        let Some(p) = P::planes(&r.pic.samples) else { continue };
        *to = Some((
            r,
            std::array::from_fn(|i| {
                let (w, h) = r.pic.plane_size(i);
                Source { data: p[i].ptr(), stride: r.pic.strides[i], last: (w as i32 - 1, h as i32 - 1) }
            }),
        ));
    }
    let limits = Limits::new(h.lf.sharpness);
    let mut r = Recon { h, grid: &job.grid, planes: targets, refs, s: scratch, max: (1 << h.format.bit_depth) - 1 };
    let rows = h.mi_rows();
    let f = job.context();
    *counts = Counts::default();
    let mut tiles = Vec::new();
    for i in 0..job.parts.len() {
        tiles.push(job.tile(i >> h.tile_cols_log2, i & ((1 << h.tile_cols_log2) - 1))?);
    }
    for (tile_row, tiles) in tiles.chunks_mut(1 << h.tile_cols_log2).enumerate() {
        for (i, row) in (tiles[0].rows.0..tiles[0].rows.1).step_by(8).enumerate() {
            for (c, t) in tiles.iter_mut().enumerate() {
                if let Some(a) = &ahead {
                    // SAFETY: the picture is this job's, and what others read is announced below.
                    unsafe { r.tile_row(&a[c].tiles[tile_row], i) };
                    continue;
                }
                list.clear();
                // SAFETY: nobody else reads the tiles of this frame, and the order is that of the rows.
                unsafe { t.row(&f, row, list, counts)? };
                // SAFETY: as above.
                unsafe { r.tile_row(list, 0) };
            }
            let end = row + 8;
            if ahead.is_none() {
                if end >= rows {
                    job.read(counts);
                } else {
                    job.parsed(end);
                }
            }
            r.keep_line(end.min(rows));
            if h.lf.level > 0 {
                for col in (0..h.mi_cols()).step_by(8) {
                    // SAFETY: as above; the rows that change are not announced yet.
                    unsafe { superblock(h, &job.grid, &limits, &r.planes, |b| b.level, row, col) };
                }
            }
            if end < rows {
                // (the filter of the next row changes up to 8 samples, 16 with half the chroma rows)
                job.pic.progress.publish(end * 8 - 16);
            }
        }
    }
    Ok(())
}

struct Recon<'a, P> {
    h: &'a FrameHeader,
    grid: &'a Grid,
    planes: [Target<P>; 3],
    refs: [Option<(&'a Reference, [Source<P>; 3])>; 3],
    s: &'a mut Scratch<P>,
    max: i32,
}

impl<P: PlanesOf> Recon<'_, P> {
    /// Keeps the last row of samples above block row `end` as it is before the loop filter.
    fn keep_line(&mut self, end: usize) {
        for (p, t) in self.planes.iter().enumerate() {
            let y = (end * 8 >> t.sub.1) - 1;
            // SAFETY: a row of the picture, which is this job's.
            let row = unsafe { std::slice::from_raw_parts(t.data.add(y * t.stride), t.stride) };
            self.s.next[p].copy_from_slice(row);
            std::mem::swap(&mut self.s.above[p], &mut self.s.next[p]);
        }
    }

    unsafe fn tile_row(&mut self, t: &TileData, i: usize) {
        let Some(start) = t.starts.get(i) else { return };
        let end = t.starts.get(i + 1).map_or(t.blocks.len(), |s| s.blocks);
        let mut counts = t.counts[start.counts..].iter();
        let mut coefs = &t.coefs[start.coefs..];
        for at in &t.blocks[start.blocks..end] {
            let (row, col) = (at.0 as usize, at.1 as usize);
            // SAFETY: the blocks of this row are known.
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
            let line: &[P] = if py % (64 >> t.sub.1) == 0 {
                &self.s.above[plane]
            } else {
                // SAFETY: a row of this picture, written before.
                unsafe { std::slice::from_raw_parts(t.data.add((py - 1) * t.stride), t.stride) }
            };
            let width = self.h.mi_cols() * 8 >> t.sub.0;
            let wanted = if right && INTRA_RIGHT(e.tx) { 2 * n } else { n };
            let there = wanted.min(width - px);
            edges.above[1..=there].copy_from_slice(&line[px..px + there]);
            let last = if wanted == n && there == n { edges.above[n] } else { line[px + there - 1] };
            edges.above[1 + there..=2 * n].fill(last);
            edges.above[0] = if left { line[px - 1] } else { P::new(base + 1) };
        } else {
            edges.above[..=2 * n].fill(P::new(base - 1));
        }
        if left {
            let height = self.h.mi_rows() * 8 >> t.sub.1;
            for (i, l) in edges.left[..n].iter_mut().enumerate() {
                // SAFETY: inside the picture, to the left of the block.
                *l = unsafe { *t.data.add((py + i).min(height - 1) * t.stride + px - 1) };
            }
        } else {
            edges.left[..n].fill(P::new(base + 1));
        }
        // SAFETY: by the caller.
        unsafe { intra::predict(mode, e.tx as usize, edges, (left, above), dst, t.stride, self.h.format.bit_depth) };
    }

    /// 8.5.2
    unsafe fn inter(&mut self, b: &Block, plane: usize, e: &Extent, row: usize, col: usize) {
        let t = self.planes[plane];
        for list in 0..1 + (b.refs[1] > 0) as usize {
            let Some((r, sources)) = &self.refs[b.refs[list] as usize - 1] else { continue };
            let s = &sources[plane];
            let one = |x4: usize, y4: usize, w: usize, h: usize, mv: (i32, i32)| {
                let (px, py) = ((e.x4 + x4) * 4, (e.y4 + y4) * 4);
                let mv = clamp_mv(self.h, b, mv, t.sub, row, col);
                // SAFETY: inside the planes, and by the caller.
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
