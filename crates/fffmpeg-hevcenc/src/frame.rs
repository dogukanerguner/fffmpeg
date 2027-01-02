//! One picture: its blocks, the filters, and the slice.
use crate::bits::nal_unit;
use crate::cabac::{init_contexts, Coder, Contexts, Counter, Writer};
use crate::code::{Code, Grid, Info, Order, Shared};
use crate::copies;
use crate::dsp::{self, Px};
use crate::filter::{chroma_qp, Edges, Filter};
use crate::hash::{self, Hash};
use crate::headers::{Slice, SliceType, Stream};
use crate::mvpred::{Lists, Past, MAX_REFS};
use crate::par::{Task, Wave};
use crate::pic::{Plane, Planes, BORDER};
use crate::plan::Plan;
use crate::rate::Watch;
use crate::search::{Above, Effort, Searcher, Shot, Source};
use crate::syntax::{settle_qp, tree_block, Sao, Tools};
use std::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// A finished picture, which others may be predicted from.
pub struct Picture<P> {
    pub planes: Planes<P>,
    /// Luma half a sample to the right, below, and both; none where nothing refers to the picture.
    pub halves: Vec<Plane<P>>,
    pub info: Info,
    /// Rows of tree blocks that others can be predicted from.
    pub finished: AtomicUsize,
    pub display: i64,
    pub poc: i32,
    pub intra: bool,
    /// POCs of its references.
    pub refs: [[i32; MAX_REFS]; 2],
    /// How much it is noise all over, from 0 to 1, as bits of a float: as the filter of anchors found, or as the
    /// picture it is predicted from.
    noisy: AtomicU32,
    /// What came in, where that was drawn and may be found again in others, and how much of it was.
    drawn: Option<(Arc<Planes<P>>, f32)>,
}

impl<P: Px> Picture<P> {
    pub fn new(s: &Stream) -> Picture<P> {
        let (w, h) = s.coded();
        Picture {
            planes: Planes::new(w, h, s.planes(), s.sub(1), BORDER),
            halves: Vec::new(),
            finished: AtomicUsize::new(0),
            info: Info::new(w, h),
            display: 0,
            poc: 0,
            intra: true,
            refs: [[0; MAX_REFS]; 2],
            noisy: AtomicU32::new(0),
            drawn: None,
        }
    }
}

/// What is needed while a picture is coded, and not after.
pub struct Workshop<P> {
    rec: Planes<P>,
    above: Above<P>,
    edges: Edges,
    offsets: Grid<[Sao; 3]>,
    codes: Shared<Code>,
    /// Differences of quantisers by unit.
    deltas: Shared<Vec<i8>>,
}

impl<P: Px> Workshop<P> {
    pub fn new(s: &Stream) -> Workshop<P> {
        let (w, h) = s.coded();
        let ctb = 1usize << s.log2_ctb;
        let (cols, rows) = (w.div_ceil(ctb), h.div_ceil(ctb));
        // (filters read past the edge)
        let rec = Planes::new(w, h, s.planes(), s.sub(1), 32);
        Workshop {
            above: Above::new(&rec, rows),
            rec,
            edges: Edges::new(w, h),
            offsets: Grid::new(cols, rows, Default::default()),
            codes: Shared::new(cols * rows, Code::default()),
            deltas: Shared::new(cols * rows, Vec::new()),
        }
    }
}

/// What the numbers of a picture are made of.
#[derive(Clone, Copy, Debug)]
pub struct Tune {
    /// lambda = `lambda[kind] * 2^((qp - 12) / 3)`, for intra pictures, anchors and the layers above.
    pub lambda: [f64; 5],
    /// How much texture counts: in the choice of units, and of levels; and of both by kind, as above.
    pub psy: [f32; 2],
    pub psy_by: [f32; 5],
    /// What is as busy everywhere as this is noise, which cannot be predicted: from here less and less, and
    /// from there on not at all counted as texture.
    pub noise: [f32; 2],
}

impl Default for Tune {
    fn default() -> Tune {
        Tune { lambda: [0.57; 5], psy: [0.0; 2], psy_by: [1.0, 1.5, 0.7, 0.4, 0.4], noise: [0.62, 0.7] }
    }
}

/// What came out.
pub struct Coded {
    /// The NAL unit of the slice.
    pub unit: Vec<u8>,
    pub sse: [u64; 3],
    pub qp: f32,
    /// The NAL unit with its hash, if one was asked for.
    pub hash: Option<Vec<u8>>,
}

/// A row waits until its references are finished so many samples below it: that is how far its blocks may
/// look, whatever the size of tree blocks is.
const LEAD: usize = 128;
/// How far vectors lead down at most. (Filters read some more, and those of the planes of halves as well.)
pub const DOWN: i32 = LEAD as i32 - 20;

/// What a row of tree blocks needs to go on where it was left.
#[derive(Clone)]
struct RowState {
    ctx: Contexts,
    last_qp: i32,
}

/// What follows the search, row by row.
struct Tail {
    /// The next row.
    next: usize,
    last_qp: i32,
    sum_qp: i64,
    watch: Option<Watch>,
    counter: Counter,
    writer: Option<Writer>,
    sse: [u64; 3],
    hash: Option<Vec<Hash>>,
}

/// A picture that is coded, by any number of threads.
pub struct Job<P: Px> {
    stream: Arc<Stream>,
    slice: Slice,
    pub plan: Plan,
    /// What is coded, as soon as it is known.
    src: OnceLock<Arc<Planes<P>>>,
    /// What came in, for the errors.
    seen: Arc<Planes<P>>,
    refs: [Vec<Arc<Picture<P>>>; 2],
    /// Where its blocks are in the references, by list, if that was looked for.
    copies: OnceLock<[Vec<Vec<[i16; 2]>>; 2]>,
    shop: Workshop<P>,
    pub out: Arc<Picture<P>>,
    effort: Effort,
    tune: Tune,
    tools: Tools,
    initial: Contexts,
    wave: Wave,
    states: Shared<RowState>,
    /// The contexts behind the second block of each row, with which the row below begins.
    seconds: Shared<Contexts>,
    /// What to add to the quantisers of the rows, and for how many rows that is known.
    steps: Vec<AtomicI32>,
    known: AtomicUsize,
    tail: Mutex<Tail>,
    result: Mutex<Option<Coded>>,
    finished: AtomicBool,
}

impl<P: Px> Job<P> {
    /// `refs`: the pictures of the lists in `slice`. The last picture of `room` is where the new one is made;
    /// what it holds does not matter.
    pub fn new(
        stream: Arc<Stream>,
        slice: Slice,
        plan: Plan,
        seen: Arc<Planes<P>>,
        refs: [Vec<Arc<Picture<P>>>; 2],
        (shop, mut out): (Workshop<P>, Picture<P>),
        effort: Effort,
        tune: Tune,
        hash: Option<hash::Kind>,
    ) -> Job<P> {
        let (w, h) = stream.coded();
        let tools = Tools {
            width: w,
            height: h,
            log2_ctb: stream.log2_ctb,
            log2_max_tb: stream.log2_ctb.min(5),
            depth_inter: stream.depth_inter,
            depth_intra: stream.depth_intra,
            amp: stream.amp,
            sign_hiding: stream.sign_hiding,
            lossless: stream.lossless,
            transform_skip: stream.transform_skip,
            strong_smoothing: stream.strong_smoothing,
            adaptive_qp: stream.adaptive_qp,
            log2_qg: stream.log2_ctb - stream.qp_depth,
            inter: slice.kind != SliceType::I,
            b: slice.kind == SliceType::B,
            refs: [slice.refs[0].len(), slice.refs[1].len()],
            max_merge: slice.max_merge,
            mvd_l1_zero: slice.mvd_l1_zero,
            format: stream.format,
            depth: stream.depth,
            sao: if stream.sao { slice.sao } else { [false; 2] },
        };
        if plan.reference && out.halves.is_empty() {
            out.halves = (0..3).map(|_| Plane::new(w, h, BORDER)).collect();
        }
        out.finished = AtomicUsize::new(0);
        out.noisy = AtomicU32::new(0);
        out.drawn = Some(copies::drawn(&seen, stream.depth)).filter(|d| *d > 0.0).map(|d| (seen.clone(), d));
        out.display = plan.display;
        out.refs = [0, 1].map(|l| std::array::from_fn(|i| slice.refs[l].get(i).copied().unwrap_or(0)));
        (out.poc, out.intra) = (slice.poc, !tools.inter);
        let initial = init_contexts(slice.init_type(), slice.qp);
        let (cols, rows) = (shop.offsets.w, shop.offsets.h);
        // where a picture must keep to a size, its rows are counted
        let mut watch = plan.rows.clone().filter(|_| tools.adaptive_qp).map(Watch::new);
        let steps: Vec<_> = (0..rows).map(|_| AtomicI32::new(0)).collect();
        let known = match (&mut watch, &plan.rows) {
            (Some(w), Some(r)) => {
                let n = r.lag.clamp(1, rows);
                steps[..n].iter().for_each(|s| s.store(w.next(), Ordering::Relaxed));
                n
            }
            _ => rows,
        };
        let state = RowState { ctx: initial, last_qp: slice.qp };
        let writer = Some(Writer::new(slice.write(&stream), initial));
        Job {
            initial,
            wave: Wave::new(cols, rows),
            states: Shared::new(rows, state),
            seconds: Shared::new(rows, initial),
            steps,
            known: AtomicUsize::new(known),
            tail: Mutex::new(Tail {
                next: 0,
                last_qp: slice.qp,
                sum_qp: 0,
                watch,
                counter: Counter::new(&initial),
                writer,
                sse: [0; 3],
                hash: hash.map(|k| vec![Hash::new(k); stream.planes()]),
            }),
            result: Mutex::new(None),
            finished: AtomicBool::new(false),
            stream,
            slice,
            plan,
            src: OnceLock::new(),
            seen,
            refs,
            copies: OnceLock::new(),
            shop,
            out: Arc::new(out),
            effort,
            tune,
            tools,
        }
    }

    /// Gives the picture to be coded: what came in, or that with less noise, and how much it is noise, if that
    /// is known. Nothing begins before.
    pub fn provide(&self, src: Arc<Planes<P>>, noisy: f32) {
        self.out.noisy.store(noisy.to_bits(), Ordering::Release);
        let _ = self.src.set(src);
    }

    fn source(&self) -> &Planes<P> {
        self.src.get().expect("a picture to code")
    }

    pub fn finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    /// What came out, and what can be used again.
    pub fn take(self) -> (Coded, Plan, Arc<Picture<P>>, Workshop<P>) {
        let coded = self.result.into_inner().unwrap_or_else(|e| e.into_inner()).expect("a finished picture");
        (coded, self.plan, self.out, self.shop)
    }

    fn rows(&self) -> usize {
        self.shop.offsets.h
    }

    fn kind(&self) -> usize {
        if self.tools.inter {
            1 + (self.plan.layer as usize).min(3)
        } else {
            0
        }
    }

    fn lambda(&self) -> f64 {
        let kind = self.kind();
        let qp = self.plan.qp as f64;
        self.tune.lambda[kind] * crate::fmath::exp2((qp - 12.0) / 3.0) * 4f64.powi(self.stream.depth as i32 - 8)
    }

    /// How much of the picture is noise. (Once a row may begin, its references know that of theirs.)
    fn noisy(&self) -> f32 {
        let of = |p: &Picture<P>| f32::from_bits(p.noisy.load(Ordering::Acquire));
        match self.refs[0].first() {
            Some(r) if self.plan.steady == 0.0 => {
                self.out.noisy.store(of(r).to_bits(), Ordering::Release);
                of(r)
            }
            _ => of(&self.out),
        }
    }

    /// Looks for blocks of a drawn picture in its references.
    fn find_copies(&self) -> [Vec<Vec<[i16; 2]>>; 2] {
        let Some((cur, _)) = &self.out.drawn else { return Default::default() };
        let mut found: [Vec<Vec<[i16; 2]>>; 2] = Default::default();
        let (intra, inter) = (&self.plan.intra_cost, &self.plan.inter_cost);
        let known = |i: usize| match (inter.get(i), intra.get(i)) {
            (Some(a), Some(b)) => *a < 32 || *a * 3 < *b,
            _ => false,
        };
        for l in 0..2 {
            for r in &self.refs[l] {
                // (the same picture in the other list)
                let twin = (0..found[0].len()).find(|i| l == 1 && self.refs[0][*i].poc == r.poc);
                let v = match (twin, &r.drawn) {
                    (Some(i), _) => found[0][i].clone(),
                    (_, Some((from, _))) => copies::find(cur, from, known, self.stream.depth),
                    _ => Vec::new(),
                };
                found[l].push(v);
            }
        }
        found
    }

    fn shot(&self) -> Shot<'_, P> {
        let (stream, slice, plan) = (&*self.stream, &self.slice, &self.plan);
        let past = (stream.temporal_mvp && slice.temporal_mvp && self.tools.inter).then(|| {
            let p = &self.refs[slice.collocated.0][slice.collocated.1];
            Past { motion: &p.info.motion, poc: p.poc, refs: p.refs }
        });
        let lists = Lists {
            poc: slice.poc,
            refs: self.out.refs,
            count: self.tools.refs,
            b: self.tools.b,
            past,
            past_list: slice.collocated.0,
            no_backward: slice.refs.iter().flatten().all(|p| *p <= slice.poc),
            max_merge: slice.max_merge,
            order: Order { w: self.tools.width as i32, h: self.tools.height as i32, log2_ctb: stream.log2_ctb },
        };
        let copies = self.copies.get_or_init(|| self.find_copies());
        let sources = [0, 1].map(|l: usize| {
            let of = |i: usize| {
                let p = &self.refs[l][i];
                let known = plan.refs.iter().flatten().find(|r| r.display == p.display);
                let weight = slice.weights[l].get(i).copied().flatten().map(|g| {
                    std::array::from_fn(|c| {
                        let up = stream.depth - 8;
                        (slice.weight_shift[(c > 0) as usize] as u32, g.scale[c] as i32, (g.offset[c] as i32) << up)
                    })
                });
                Source {
                    planes: &p.planes,
                    halves: &p.halves,
                    cells: &p.info.cells,
                    intra: p.intra,
                    weight,
                    copies: copies[l].get(i).map_or(&[][..], |c| &c[..]),
                    vectors: known.map_or(&[][..], |r| &r.vectors[..]),
                }
            };
            (0..self.refs[l].len()).map(of).collect::<Vec<_>>()
        });
        // (noise is hard to keep: bits are saved by asking for a little less of it, unless it is to stay)
        let less = if self.tune.noise == Tune::default().noise { 1.0 - 0.25 * plan.noise } else { 1.0 };
        Shot {
            t: self.tools,
            format: stream.format,
            chroma_qp: [0, 1].map(|c| stream.chroma_qp[c] as i32 + slice.chroma_qp[c] as i32),
            src: self.source(),
            rec: &self.shop.rec,
            above: &self.shop.above,
            info: &self.out.info,
            lists,
            refs: sources,
            slice_qp: slice.qp,
            qp: plan.qp,
            offsets: &plan.offsets,
            lambda: self.lambda(),
            efforts: {
                let found: u64 = plan.inter_cost.iter().map(|c| *c as u64).sum();
                let step = crate::fmath::exp2((plan.qp as f64 - 4.0) / 6.0);
                let detail = found as f64 / (256 * plan.inter_cost.len()).max(1) as f64 / step;
                let e = self.effort.of_kind(self.kind()).of_detail(if found > 0 { detail } else { f64::MAX });
                [e, e.hurried()]
            },
            noise: self.tune.noise,
            drawn: self.out.drawn.as_ref().map_or(0.0, |d| d.1),
            noisy: self.noisy(),
            means: if self.kind() < 2 && self.tune.psy[0] > 0.0 { self.effort.means } else { 0.0 },
            psy: self.tune.psy.map(|v| v * self.tune.psy_by[self.kind()] * less),
        }
    }

    /// May a row begin, as far as references and rate control are concerned?
    fn may(&self, y: usize) -> bool {
        let need = (y + 1 + (LEAD >> self.stream.log2_ctb)).min(self.rows());
        y < self.known.load(Ordering::Acquire)
            && self.src.get().is_some()
            && self.refs.iter().flatten().all(|r| r.finished.load(Ordering::Acquire) >= need)
    }

    /// Codes blocks of one row, if there are some that can be.
    fn search(&self, nudge: &dyn Fn()) -> bool {
        if !self.wave.open(|y| self.may(y)) {
            return false;
        }
        let shot = self.shot();
        let mut s = Searcher::new(&shot);
        let cols = self.wave.w;
        let ctb = 1usize << self.stream.log2_ctb;
        self.wave.work(
            |y| self.may(y),
            nudge,
            |x, y| {
                // SAFETY: the row is this thread's.
                let state = unsafe { &mut *self.states.ptr().add(y) };
                if x == 0 && y > 0 {
                    // SAFETY: the row above is behind its second block.
                    state.ctx = unsafe { *self.seconds.ptr().add(y - 1) };
                }
                s.step = self.steps[y].load(Ordering::Relaxed);
                s.last_qp = state.last_qp;
                s.tree_block(x * ctb, y * ctb, &state.ctx);
                (state.ctx, state.last_qp) = (s.ctx, s.last_qp);
                if x == 1 || cols == 1 {
                    // SAFETY: nobody reads it before this block is done.
                    unsafe { *self.seconds.ptr().add(y) = s.ctx };
                }
                // SAFETY: the block is this thread's.
                unsafe { self.shop.codes.ptr().add(y * cols + x).swap(&mut s.code) };
            },
        )
    }

    /// Filters and writes the rows that are complete, one thread at a time.
    fn follow(&self, nudge: &dyn Fn()) {
        loop {
            // (without these a thread could miss that the lock is free, and the other one that the row is complete)
            fence(Ordering::SeqCst);
            let Ok(mut tail) = self.tail.try_lock() else { return };
            let row = tail.next;
            if row == self.rows() || !self.wave.complete(row) {
                // (who completes the row after this look finds the lock free, or comes back)
                drop(tail);
                fence(Ordering::SeqCst);
                if row == self.rows() || !self.wave.complete(row) {
                    return;
                }
                continue;
            }
            self.row(&mut tail, row);
            tail.next += 1;
            drop(tail);
            nudge();
        }
    }

    fn row(&self, tail: &mut Tail, row: usize) {
        let (stream, tools, shop, out) = (&*self.stream, &self.tools, &self.shop, &self.out);
        let (cols, rows, ctb) = (self.wave.w, self.rows(), 1usize << stream.log2_ctb);
        // SAFETY: the blocks of this row are complete, and only one thread is here.
        let codes = unsafe { std::slice::from_raw_parts(shop.codes.ptr().add(row * cols), cols) };
        let deltas = unsafe { std::slice::from_raw_parts_mut(shop.deltas.ptr().add(row * cols), cols) };
        for (code, deltas) in codes.iter().zip(&mut *deltas) {
            settle_qp(tools, &out.info, code, &mut tail.last_qp, deltas);
            tail.sum_qp += code.cus.iter().map(|c| (c.qp as i64) << (2 * c.log2 as i64 - 6)).sum::<i64>();
        }
        if let Some(w) = &mut tail.watch {
            let without = Tools { sao: [false; 2], ..*tools };
            let mut bits = 0.0;
            for (i, (code, deltas)) in codes.iter().zip(&*deltas).enumerate() {
                tail.counter.bits = 0;
                tree_block(&mut tail.counter, &without, &out.info, &shop.offsets, code, deltas, i * ctb, row * ctb);
                bits += crate::search::bits_of(&tail.counter);
            }
            w.coded(bits);
            let y = self.known.load(Ordering::Relaxed);
            if y < rows {
                self.steps[y].store(w.next(), Ordering::Relaxed);
                self.known.store(y + 1, Ordering::Release);
            }
        }
        let offsets = [0, 1].map(|c| stream.chroma_qp[c] as i32 + self.slice.chroma_qp[c] as i32);
        let of_chroma = chroma_qp(stream.format, (self.slice.qp + offsets[0]).clamp(0, 57)) - self.slice.qp;
        let lambda = self.lambda();
        let filter = Filter {
            tools,
            format: stream.format,
            info: &out.info,
            edges: &shop.edges,
            rec: &shop.rec,
            out: &out.planes,
            src: self.source(),
            refs: out.refs,
            beta: 2 * stream.deblock_offsets.0 as i32,
            tc: 2 * stream.deblock_offsets.1 as i32,
            chroma_qp: stream.chroma_qp.map(|v| v as i32),
            offsets: &shop.offsets,
            lambda: [lambda, lambda * crate::fmath::exp2(of_chroma as f64 / 3.0)],
            contexts: &self.initial,
        };
        if stream.deblock {
            filter.deblock(row, &codes.iter().collect::<Vec<_>>());
        }
        if row > 0 {
            self.complete(tail, &filter, row - 1);
        }
        if row + 1 == rows {
            self.complete(tail, &filter, row);
            let unit = nal_unit(self.slice.nal, 0, &tail.writer.take().expect("a writer").finish());
            let qp = tail.sum_qp as f32 / (tools.width * tools.height / 64) as f32;
            let hash = tail.hash.take().map(hash::message);
            *self.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(Coded { unit, sse: tail.sse, qp, hash });
            self.finished.store(true, Ordering::Release);
        }
    }

    /// The last steps for a row: offsets, its bits, and what others need to predict from it.
    fn complete(&self, tail: &mut Tail, filter: &Filter<P>, row: usize) {
        let (stream, shop, out) = (&*self.stream, &self.shop, &self.out);
        let (cols, rows, ctb) = (self.wave.w, self.rows(), 1usize << stream.log2_ctb);
        filter.offset(row);
        let writer = tail.writer.as_mut().expect("a writer");
        for x in 0..cols {
            let i = row * cols + x;
            // SAFETY: the row is complete, and only one thread is here.
            let (code, deltas) = unsafe { (&*shop.codes.ptr().add(i), &*shop.deltas.ptr().add(i)) };
            tree_block(writer, &self.tools, &out.info, &shop.offsets, code, deltas, x * ctb, row * ctb);
            writer.terminate(i + 1 == cols * rows);
        }
        for (c, p) in out.planes.planes.iter().enumerate() {
            let (sx, sy) = stream.sub(c);
            let (w, h) = (stream.width.div_ceil(1 << sx), stream.height.div_ceil(1 << sy));
            let (from, to) = (row * ctb >> sy, ((row + 1) * ctb >> sy).min(p.h));
            let rows = to.min(h).saturating_sub(from);
            for x in (0..w).step_by(64) {
                let n = (w - x).min(64);
                // SAFETY: the row is finished, and nobody else has it yet.
                unsafe {
                    let (a, b) = (p.at(x, from), self.seen.planes[c].at(x, from));
                    tail.sse[c] += match (n | rows) % 2 {
                        0 => dsp::sse(a, p.stride, b, self.seen.planes[c].stride, n, rows),
                        // (kernels take even sizes)
                        _ => dsp::scalar::sse(a, p.stride, b, self.seen.planes[c].stride, n, rows),
                    };
                }
            }
            if let Some(h) = &mut tail.hash {
                // SAFETY: as above.
                (from..to).for_each(|y| h[c].row(unsafe { p.row(0, y, p.w) }, y));
            }
            // SAFETY: as above.
            unsafe { p.extend(from, to) };
        }
        if self.plan.reference {
            halves(
                &out.planes.planes[0],
                &out.halves,
                (row * ctb, ((row + 1) * ctb).min(self.tools.height)),
                stream.depth,
            );
        }
        out.finished.store(row + 1, Ordering::Release);
    }
}

impl<P: Px> Task for Job<P> {
    fn open(&self, _: bool) -> bool {
        self.wave.open(|y| self.may(y))
    }

    fn work(&self, _: bool, nudge: &dyn Fn()) {
        while self.search(nudge) {
            self.follow(nudge);
        }
    }
}

/// The samples between those of a plane with its border, for the search: what the rows `from..to` add to what
/// has been there. (Filters need some rows more.)
fn halves<P: Px>(p: &Plane<P>, out: &[Plane<P>], (from, to): (usize, usize), depth: u32) {
    const MORE: i32 = BORDER as i32 - 8;
    let y0 = if from == 0 { -MORE } else { from as i32 - 8 };
    let y1 = if to == p.h { p.h as i32 + MORE } else { to as i32 - 8 };
    let w = p.w as i32 + MORE;
    for y in (y0..y1).step_by(64) {
        for x in (-MORE..w).step_by(64) {
            let (w, h) = ((w - x).min(64) as usize, (y1 - y).min(64) as usize);
            // (the border has room for whole stripes)
            let w = w.next_multiple_of(16).min((p.w as i32 + BORDER as i32 - 8 - x) as usize);
            let to = [0, 1, 2].map(|i| out[i].beyond(x, y) as *mut P);
            // SAFETY: inside the border of both.
            unsafe { dsp::halves(p.beyond(x, y), p.stride, w, h, depth, to, p.stride) };
        }
    }
}
