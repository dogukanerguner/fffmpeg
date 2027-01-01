//! Decides how a superblock is coded: partition, modes, vectors, transforms and coefficients, by what
//! each costs in bits and in error.
use crate::cost::Costs;
use crate::kernels::{average, between, residual, sad, satd, satd_about, sse};
use crate::pic::Pic;
use crate::quant::{dequantize, exact, quantize, Lambda, Quantizer, Work, DIST};
use crate::syntax::*;
use fffmpeg_vp9::block::*;
use fffmpeg_vp9::header::FrameHeader;
use fffmpeg_vp9::inter::{convolve, predict, Source};
use fffmpeg_vp9::intra::{self, Edges};
use fffmpeg_vp9::mvpred::{is_sub8x8, At, MvSearch};
use fffmpeg_vp9::parse::Extent;
use fffmpeg_vp9::pixel::Pixel;
use fffmpeg_vp9::probs::{Modes, Probs, ReferenceMode};
use fffmpeg_vp9::recon::clamp_mv;
use fffmpeg_vp9::tables::{SS_SIZE_LOOKUP, SUBPEL_FILTERS};
use fffmpeg_vp9::txfm;

mod inter;

/// How thorough the search is.
#[derive(Clone, Copy, Debug)]
pub struct Effort {
    /// Predictions that are coded to compare them, after a coarse choice.
    pub finalists: usize,
    /// Others than the best are coded if they seem worse by so many percent at most.
    pub close: u64,
    /// Transform sizes below the largest that are tried: predicted from the same picture, from others.
    pub tx_depth: [u8; 2],
    /// Intra modes that are coded, on pictures without and with references.
    pub intra: [usize; 2],
    /// Halves of blocks: 0 never, 1 if whole and split are close, 2 always.
    pub halves: u8,
    /// Blocks below 8x8.
    pub quarters: bool,
    /// Search in eighths of a sample where vectors are small.
    pub eighths: bool,
    /// How many sizes larger than their neighbours blocks may be; 0: any.
    pub range: u8,
    /// A reference is left out in the parts of a block if it was so much worse for the whole, in
    /// percent: for a vector of its own, at all.
    pub drop: [u64; 2],
    /// When a block without residual is good enough not to be split, in quarters of a bit's worth.
    pub enough: u64,
    /// A prediction whose error is worth so many 1/256 bits is not searched further.
    pub still: u32,
    /// Two pictures are averaged if the cost of the worse is so many percent of the best at most.
    pub both: u64,
}

impl Effort {
    /// For the speeds of libvpx, 0 (slowest) to 8 and more. `ahead`: pictures are coded ahead of others;
    /// without them the choice of the reference and the exact vector matter more.
    pub fn of(speed: usize, ahead: bool) -> Effort {
        Effort {
            finalists: [4, 3, 2, 2, 1][speed.min(4)],
            close: [30, 25, 12, 8, 5][speed.min(4)],
            tx_depth: [[2, 2], [1, 1], [1, 1], [1, 0], [0, 0]][speed.min(4)],
            intra: [[5, 3], [4, 2], [3, 1], [2, 1], [1, 1]][speed.min(4)],
            halves: [2, 1, 0][speed.min(2)],
            quarters: speed < 5,
            eighths: speed < if ahead { 2 } else { 5 },
            range: [0, 1][(speed > 0) as usize],
            drop: if ahead { [[60, 120], [30, 70], [25, 60]] } else { [[60, 120], [50, 100], [50, 100]] }[speed.min(2)],
            enough: [16, 16, 32, 32, 64][speed.min(4)],
            still: 1024,
            both: 150,
        }
    }
}

/// What a frame is coded with, for all who work on it.
pub struct Shared<'a, P> {
    pub h: &'a FrameHeader,
    pub modes: Modes,
    pub probs: &'a Probs,
    pub costs: &'a Costs,
    pub grid: &'a Grid,
    pub prev: Option<&'a Grid>,
    pub src: &'a Pic<P>,
    pub rec: &'a Pic<P>,
    /// By reference from 1 on.
    pub refs: [Option<&'a Pic<P>>; 4],
    /// Luma, chroma.
    pub quant: [Quantizer; 2],
    /// The worth of a bit, by the class of the superblock.
    pub lambda: [Lambda; 8],
    /// The same for the chroma, whose errors count `weight` sixteenths.
    pub lambda_uv: [Lambda; 8],
    pub weight: u64,
    /// For absolute differences: 64 times what a bit is worth.
    pub lambda_sad: [u64; 8],
    pub effort: Effort,
    /// The class of every superblock; empty: all 0.
    pub classes: &'a [u8],
}

const Y: usize = 64;
const C: usize = 32;
/// Rows of the planes in a buffer for a superblock.
const STRIDE: [usize; 3] = [Y, C, C];

/// Samples of a block, the three planes apart.
#[derive(Clone)]
struct Samples<P>([Box<[P]>; 3]);

impl<P: Pixel> Default for Samples<P> {
    fn default() -> Self {
        Samples([Y * Y, C * C, C * C].map(|n| vec![P::default(); n].into_boxed_slice()))
    }
}

/// A block that might be chosen.
struct Trial<P> {
    cost: u64,
    leaf: Leaf,
    counts: Vec<u16>,
    levels: Vec<i32>,
    ctx: Contexts,
    /// The prediction, or for intra blocks what the decoder gets.
    samples: Samples<P>,
}

impl<P: Pixel> Default for Trial<P> {
    fn default() -> Self {
        Trial {
            cost: u64::MAX,
            leaf: Leaf {
                row: 0,
                col: 0,
                block: Block::default(),
                mode_ctx: 0,
                best: [Mv::ZERO; 2],
                part_modes: [0; 4],
            },
            counts: Vec::new(),
            levels: Vec::new(),
            ctx: Contexts::default(),
            samples: Samples::default(),
        }
    }
}

/// The best way so far to code an area.
struct Stash<P> {
    leaves: Leaves,
    ctx: Contexts,
    samples: Samples<P>,
}

/// A prediction in the coarse choice.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    mode: u8,
    refs: [i8; 2],
    mvs: [Mv; 2],
    filter: u8,
    ctx: u8,
    best: [Mv; 2],
    /// Of all but the filter and the residual.
    rate: u32,
    cost: u64,
}

/// What is known of a reference at a block.
#[derive(Clone, Copy, Default)]
struct Known {
    near: [Mv; 2],
    ctx: usize,
    new: Option<Mv>,
}

/// Memory of a thread that searches.
pub struct Searcher<P: Pixel> {
    work: Work,
    coefs: Box<[i32; 1024]>,
    back: Box<[i32; 1024]>,
    residual: Box<[i16; Y * Y]>,
    edges: Edges<P>,
    pred: Box<[P]>,
    pub leaves: Leaves,
    pub ctx: Contexts,
    stash: [Stash<P>; 4],
    best: Box<Trial<P>>,
    trial: Box<Trial<P>>,
    /// The best luma of intra modes.
    luma: Box<Trial<P>>,
    list: Vec<Candidate>,
    first_col: usize,
    /// Vectors found for the block around this one, by depth, reference.
    around: [[Mv; 4]; 6],
    /// What the references cost there, at the best.
    ref_cost: [[u64; 4]; 6],
    /// Of this superblock.
    class: usize,
    /// The largest size to try, log2 in units of 8 samples.
    most: usize,
}

impl<P: Pixel> Default for Searcher<P> {
    fn default() -> Self {
        Searcher {
            work: Work::default(),
            coefs: Box::new([0; 1024]),
            back: Box::new([0; 1024]),
            residual: Box::new([0; Y * Y]),
            edges: Edges::default(),
            pred: vec![P::default(); Y * Y].into_boxed_slice(),
            leaves: Leaves::default(),
            ctx: Contexts::default(),
            stash: std::array::from_fn(|_| Stash {
                leaves: Leaves::default(),
                ctx: Contexts::default(),
                samples: Samples::default(),
            }),
            best: Box::default(),
            trial: Box::default(),
            luma: Box::default(),
            list: Vec::new(),
            first_col: 0,
            around: [[Mv::ZERO; 4]; 6],
            ref_cost: [[0; 4]; 6],
            class: 0,
            most: 3,
        }
    }
}

/// Where a block is.
#[derive(Clone, Copy)]
struct Place {
    row: usize,
    col: usize,
    size: u8,
    /// How deep in the partition tree.
    depth: usize,
}

impl Place {
    /// In samples of luma.
    fn dims(&self) -> (usize, usize) {
        (W8[self.size as usize] as usize * 8, H8[self.size as usize] as usize * 8)
    }
}

/// # Safety
/// All `unsafe` functions here are for a superblock whose area in the grid and in the picture being
/// made is the caller's alone, and whose neighbours to the left and above are finished.
impl<P: Pixel> Searcher<P> {
    /// Searches a superblock: the result is in `leaves`, the grid and the picture; `ctx` has the
    /// contexts before it, and then those behind it. The cost.
    pub unsafe fn superblock(&mut self, f: &Shared<P>, cols: (usize, usize), row: usize, col: usize) -> u64 {
        self.leaves.truncate(Mark::default());
        self.around = [[Mv::ZERO; 4]; 6];
        self.ref_cost = [[0; 4]; 6];
        self.first_col = cols.0;
        // SAFETY: by the caller.
        self.most = unsafe { likely_size(f, cols, row, col) };
        self.class = f.classes.get(row / 8 * f.grid.cols.div_ceil(8) + col / 8).map_or(0, |c| *c as usize);
        // SAFETY: by the caller.
        unsafe { self.node(f, cols, row, col, 3, u64::MAX) }
    }

    fn save(&mut self, f: &Shared<P>, depth: usize, m: Mark, row: usize, col: usize) {
        let s = &mut self.stash[depth];
        s.leaves.truncate(Mark::default());
        s.leaves.append(&self.leaves, m);
        s.ctx = self.ctx;
        // SAFETY: the area is this thread's.
        unsafe { copy_area(f.rec, &mut s.samples, row, col, 8 >> depth, true) };
    }

    unsafe fn restore(&mut self, f: &Shared<P>, depth: usize, m: Mark, row: usize, col: usize) {
        let s = &mut self.stash[depth];
        self.leaves.truncate(m);
        self.leaves.append(&s.leaves, Mark::default());
        self.ctx = s.ctx;
        // SAFETY: by the caller.
        unsafe {
            copy_area(f.rec, &mut s.samples, row, col, 8 >> depth, false);
            for l in &s.leaves.leaves {
                f.grid.put(l.row as usize, l.col as usize, &l.block);
            }
        }
    }

    /// The best partition of a square of `1 << log2` times 8 samples. Gives up (and returns
    /// `u64::MAX`) when it cannot cost less than `limit`.
    unsafe fn node(
        &mut self,
        f: &Shared<P>,
        cols: (usize, usize),
        row: usize,
        col: usize,
        log2: usize,
        limit: u64,
    ) -> u64 {
        let g = f.grid;
        if row >= g.rows || col >= g.cols {
            return 0;
        }
        let n = 1usize << log2;
        let half = n >> 1;
        let depth = 3 - log2;
        let (has_rows, has_cols) = (row + half < g.rows, col + half < g.cols);
        let before = self.ctx;
        let mark = self.leaves.mark();
        let pctx = partition_context(&before.above_partition[col & 7..], &before.left_partition[row & 7..], log2);
        let costs = &f.costs.partition[pctx];
        let lambda = f.lambda[self.class];
        let around = self.around[depth];
        // what a partition costs: at the edge of the picture there is less to choose from
        let price = |p: usize| match (has_rows, has_cols) {
            (true, true) => costs[p] as u32,
            (false, false) => 0,
            // (nearly: the split or not of a tree without one side)
            _ => (costs[p] as u32).saturating_sub(costs[PARTITION_NONE] as u32 / 2).min(1024),
        };
        let mut best = limit;
        let mut found = false;
        // the state of the last attempt is that of the best one
        let mut current = false;
        let mut whole = u64::MAX;
        let mut quiet = false;
        let place = |row, col, size, depth| Place { row, col, size, depth };
        // SAFETY: by the caller, all of it.
        unsafe {
            let must = !(has_rows && has_cols) && log2 > 0;
            self.ref_cost[depth + 1] = self.ref_cost[depth];
            if !must && log2 <= self.most {
                let rate = lambda.rate(price(PARTITION_NONE));
                let c = self.block(f, cols, place(row, col, SUBSIZE[PARTITION_NONE][log2], depth));
                let c = c.saturating_add(rate);
                whole = c;
                self.ctx.put_partition(row, col, n, SUBSIZE[PARTITION_NONE][log2]);
                let l = &self.leaves.leaves[mark.0];
                quiet = l.block.skip && l.block.is_inter();
                if c < best {
                    best = c;
                    found = true;
                    current = true;
                }
            }
            let found_there = if whole == u64::MAX { around } else { self.around[depth] };
            let mut split = u64::MAX;
            let deeper = log2 > 0 || f.effort.quarters && f.h.intra();
            // a block without residual that is worth less than some bits is not worth splitting
            let enough = quiet && whole < lambda.rate(64 * (6 + 2 * log2 as u32)).saturating_mul(f.effort.enough);
            if deeper && !enough {
                if current {
                    self.save(f, depth, mark, row, col);
                }
                self.leaves.truncate(mark);
                self.ctx = before;
                self.around[depth + 1] = found_there;
                let mut sum = lambda.rate(price(PARTITION_SPLIT));
                if log2 > 0 {
                    for (r, c) in [(0, 0), (0, half), (half, 0), (half, half)] {
                        let v = self.node(f, cols, row + r, col + c, log2 - 1, best.saturating_sub(sum));
                        sum = sum.saturating_add(v);
                        if sum >= best {
                            sum = u64::MAX;
                            break;
                        }
                    }
                } else {
                    sum = sum.saturating_add(self.block(f, cols, place(row, col, BLOCK_4X4, depth + 1)));
                    self.ctx.put_partition(row, col, 1, BLOCK_4X4);
                }
                split = sum;
                current = false;
                if sum < best {
                    best = sum;
                    found = true;
                    current = true;
                }
            }
            // halves
            let close = |a: u64, b: u64| a != u64::MAX && (b == u64::MAX || a / 8 < b / 7);
            let wanted = log2 > 0
                && !enough
                && match f.effort.halves {
                    0 => false,
                    1 => whole != u64::MAX && close(split, whole) && close(whole, split),
                    _ => true,
                };
            for (p, ok) in [
                (PARTITION_HORZ, has_cols && (wanted || !has_rows)),
                (PARTITION_VERT, has_rows && (wanted || !has_cols)),
            ] {
                if !ok {
                    continue;
                }
                if current {
                    self.save(f, depth, mark, row, col);
                }
                self.leaves.truncate(mark);
                self.ctx = before;
                self.around[depth + 1] = found_there;
                let size = SUBSIZE[p][log2];
                let mut sum = lambda.rate(price(p));
                let second = if p == PARTITION_HORZ {
                    has_rows.then_some((row + half, col))
                } else {
                    has_cols.then_some((row, col + half))
                };
                for (r, c) in std::iter::once((row, col)).chain(second) {
                    sum = sum.saturating_add(self.block(f, cols, place(r, c, size, depth + 1)));
                    if sum >= best {
                        sum = u64::MAX;
                        break;
                    }
                }
                self.ctx.put_partition(row, col, n, size);
                current = false;
                if sum < best {
                    best = sum;
                    found = true;
                    current = true;
                }
            }
            if !found {
                self.leaves.truncate(mark);
                self.ctx = before;
                return u64::MAX;
            }
            if !current {
                self.restore(f, depth, mark, row, col);
            }
        }
        best
    }

    /// Codes a block the best way there is. It then is in the lists, the grid, the picture and the contexts.
    unsafe fn block(&mut self, f: &Shared<P>, cols: (usize, usize), p: Place) -> u64 {
        // SAFETY: by the caller, all of it.
        unsafe {
            let near = neighbours(f.grid, cols, p.row, p.col);
            self.best.cost = u64::MAX;
            if f.h.intra() {
                self.intra(f, &near, p, 0, u64::MAX);
            } else {
                let coarse = self.inter(f, cols, &near, p);
                self.intra(f, &near, p, 1, coarse);
            }
            let b = &mut self.best;
            if b.leaf.block.is_inter() {
                reconstruct(f, b, &mut self.back);
            }
            // take it over
            copy_block(f.rec, &mut b.samples, p, false);
            f.grid.put(p.row, p.col, &b.leaf.block);
            self.leaves.leaves.push(b.leaf);
            self.leaves.counts.extend_from_slice(&b.counts);
            self.leaves.levels.extend_from_slice(&b.levels);
            self.ctx = b.ctx;
            b.cost
        }
    }

    // ---- residual

    /// Transforms and quantizes what `self.residual` (rows of `w`) has for a transform block at (`x`, `y`)
    /// (in units of 4 samples), and adds it to the lists of the trial. Rate, distortion, distortion
    /// without it.
    fn code(
        &mut self,
        f: &Shared<P>,
        b: &Block,
        plane: usize,
        (x, y): (usize, usize),
        w: usize,
        ctx: usize,
    ) -> (usize, u32, u64, u64) {
        let tx = if plane > 0 { b.uv_tx } else { b.tx };
        let n = 4usize << tx;
        let lossless = f.h.lossless();
        let tx_type = tx_type(b, plane, tx, x, y, lossless);
        let from = &self.residual[y * 4 * w + x * 4..];
        let table = &f.costs.coef[tx as usize][(plane > 0) as usize][b.is_inter() as usize];
        let c = if n == w {
            transform(from, &mut self.coefs[..], tx as usize, tx_type, P::DEEP, lossless);
            &self.coefs
        } else {
            let mut packed = [0i16; 1024];
            for (to, from) in packed.chunks_exact_mut(n).take(n).zip(from.chunks(w)) {
                to.copy_from_slice(&from[..n]);
            }
            transform(&packed, &mut self.coefs[..], tx as usize, tx_type, P::DEEP, lossless);
            &self.coefs
        };
        let c = if lossless {
            exact(&mut self.work, &c[..], f.costs, table, ctx)
        } else {
            let q = &f.quant[(plane > 0) as usize];
            let l = if plane > 0 { f.lambda_uv[self.class] } else { f.lambda[self.class] };
            quantize(&mut self.work, &c[..], tx as usize, tx_type, f.costs, table, ctx, q, l, P::DEEP)
        };
        self.trial.counts.push(c.count as u16);
        self.trial.levels.extend_from_slice(&self.work.levels[..c.count]);
        if plane > 0 {
            (c.count, c.rate, c.dist / 16 * f.weight, c.zero / 16 * f.weight)
        } else {
            (c.count, c.rate, c.dist, c.zero)
        }
    }

    /// Codes a plane of the prediction in the trial. Rate, distortion, distortion without residual.
    unsafe fn plane(&mut self, f: &Shared<P>, b: &Block, plane: usize, p: Place) -> (u32, u64, u64) {
        let e = Extent::of(f.h, b, plane, p.row, p.col);
        let (w, h) = (e.w4 * 4, e.h4 * 4);
        let src = &f.src.planes[plane];
        // SAFETY: inside the picture.
        unsafe {
            residual(
                src.at(e.x4 * 4, e.y4 * 4),
                src.stride,
                self.trial.samples.0[plane].as_ptr(),
                STRIDE[plane],
                w,
                h,
                &mut self.residual[..],
            )
        };
        self.plane_again(f, b, plane, &e)
    }

    /// [`Searcher::plane`] with the residual there already.
    fn plane_again(&mut self, f: &Shared<P>, b: &Block, plane: usize, e: &Extent) -> (u32, u64, u64) {
        let step = 1usize << e.tx;
        let (x0, y0) = (e.x4 & 15 >> (plane > 0) as u8, e.y4 & 15 >> e.sub_y);
        let mut sum = (0, 0, 0);
        for y in (0..e.inside.1).step_by(step) {
            for x in (0..e.inside.0).step_by(step) {
                let ctx = nonzero_context(&self.trial.ctx, plane, x0 + x, y0 + y, step);
                let (n, r, d, z) = self.code(f, b, plane, (x, y), e.w4 * 4, ctx);
                put_nonzero(&mut self.trial.ctx, plane, (x0, y0), (x, y), step, e, n > 0);
                sum.0 += r;
                sum.1 += d;
                sum.2 += z;
            }
        }
        sum
    }

    // ---- intra

    /// Tries intra modes. `kind`: 0 on a picture without references, 1 with. `coarse`: what the best
    /// inter prediction costs by the coarse measure.
    unsafe fn intra(&mut self, f: &Shared<P>, near: &Neighbours, p: Place, kind: usize, coarse: u64) {
        let (w, h) = p.dims();
        let lambda = f.lambda[self.class];
        let lambda_sad = f.lambda_sad[self.class];
        let max = if f.modes.tx_mode == 0 { 0 } else { MAX_TX[p.size as usize].min(f.modes.tx_mode) };
        let group = SIZE_GROUP[p.size as usize] as usize;
        let small = is_sub8x8(p.size);
        let mut b = Block { size: p.size, ..Block::default() };
        let fmt = f.h.format;
        let uv_max = if small {
            0
        } else {
            MAX_TX[SS_SIZE_LOOKUP[p.size as usize][fmt.sub_x as usize][fmt.sub_y as usize] as usize]
        };
        let (sy, py) = (&f.src.planes[0], &f.rec.planes[0]);
        let (px, qy) = (p.col * 8, p.row * 8);
        let base = f.costs.skip[near.skip()][0] as u32
            + if kind == 1 { f.costs.is_inter[near.is_inter()][0] as u32 } else { 0 };
        let mode_cost = |i: usize, modes: &[u8; 4], m: u8| -> u32 {
            if kind == 0 {
                let (a, l) = key_context(near, modes, i);
                f.costs.kf_y_mode[a as usize][l as usize][m as usize] as u32
            } else {
                f.costs.y_mode[group][m as usize] as u32
            }
        };
        let best_cost = self.best.cost;
        // SAFETY: by the caller, all of it.
        unsafe {
            if small {
                self.trial.ctx = self.ctx;
                self.trial.counts.clear();
                self.trial.levels.clear();
                let mut total = lambda.rate(base);
                for i in 0..4 {
                    let (x, y) = (i & 1, i >> 1);
                    let before = (self.trial.ctx, self.trial.counts.len(), self.trial.levels.len());
                    let mut least = (u64::MAX, 0u8);
                    let mut kept = ([P::default(); 16], self.trial.ctx, Vec::new(), 0u16);
                    for m in 0..10u8 {
                        b.sub_modes[i] = m;
                        let r = mode_cost(i, &b.sub_modes, m);
                        self.trial.ctx = before.0;
                        self.trial.counts.truncate(before.1);
                        self.trial.levels.truncate(before.2);
                        let (rate, dist) = self.intra_block(f, &b, 0, p, (x, y), m);
                        let c = lambda.rate(r + rate) + dist;
                        if c < least.0 {
                            least = (c, m);
                            let mut s = [P::default(); 16];
                            for (j, s) in s.chunks_mut(4).enumerate() {
                                s.copy_from_slice(py.row(px + x * 4, qy + y * 4 + j, 4));
                            }
                            kept = (
                                s,
                                self.trial.ctx,
                                self.trial.levels[before.2..].to_vec(),
                                self.trial.counts[before.1],
                            );
                        }
                    }
                    b.sub_modes[i] = least.1;
                    for (j, s) in kept.0.chunks(4).enumerate() {
                        std::ptr::copy_nonoverlapping(s.as_ptr(), py.at(px + x * 4, qy + y * 4 + j), 4);
                    }
                    self.trial.ctx = kept.1;
                    self.trial.counts.truncate(before.1);
                    self.trial.levels.truncate(before.2);
                    self.trial.counts.push(kept.3);
                    self.trial.levels.extend_from_slice(&kept.2);
                    total += least.0;
                }
                b.mode = b.sub_modes[3];
                self.intra_chroma(f, &mut b, near, p, total);
                return;
            }
            // a coarse choice, with the largest transform and the source as neighbours inside
            let step = 1usize << max;
            let e = Extent::of(f.h, &Block { tx: max, ..b }, 0, p.row, p.col);
            copy_plane(sy, py, px, qy, w, h);
            let mut order = [(u64::MAX, 0u8); 10];
            let modes: &[u8] =
                if kind == 1 { &[DC_PRED, V_PRED, H_PRED, TM_PRED] } else { &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] };
            let mut n = 0;
            for list in [modes, &[D45_PRED, D135_PRED, D117_PRED, D153_PRED, D207_PRED, D63_PRED][..]] {
                if n == 10 {
                    break;
                }
                for m in list {
                    let mut sum = 0u64;
                    for y in (0..e.inside.1).step_by(step) {
                        for x in (0..e.inside.0).step_by(step) {
                            let have = (e.x4 + x > 0 && (near.left.is_some() || x > 0), e.y4 + y > 0);
                            self.neighbours(f, 0, &e, (x, y), have, max);
                            intra::predict(
                                *m,
                                max as usize,
                                &self.edges,
                                have,
                                self.pred.as_mut_ptr(),
                                Y,
                                fmt.bit_depth,
                            );
                            let s = sy.at(px + 4 * x, qy + 4 * y);
                            sum += satd(s, sy.stride, self.pred.as_ptr(), Y, 4 * step, 4 * step) as u64;
                        }
                    }
                    let r = mode_cost(0, &[*m; 4], *m) + base;
                    order[n] = (sum * 16384 + lambda_sad * r as u64, *m);
                    n += 1;
                }
                let least = order[..n].iter().map(|o| o.0).min().unwrap();
                // not worth more: the prediction from other pictures is far better
                if kind == 1 && least / 4 > coarse / 3 {
                    if least / 2 > coarse {
                        return;
                    }
                    break;
                }
            }
            order[..n].sort_unstable();
            // coded
            self.luma.cost = u64::MAX;
            for (_, m) in &order[..f.effort.intra[kind].min(n)] {
                b.sub_modes = [*m; 4];
                b.mode = *m;
                let r = base + mode_cost(0, &b.sub_modes, *m);
                let mut last = u64::MAX;
                for tx in (max.saturating_sub(f.effort.tx_depth[0])..=max).rev() {
                    b.tx = tx;
                    b.uv_tx = tx.min(uv_max);
                    let t = if f.modes.tx_mode == 4 && max > 0 {
                        f.costs.tx[max as usize][near.tx(max)][tx as usize]
                    } else {
                        0
                    };
                    self.trial.ctx = self.ctx;
                    self.trial.counts.clear();
                    self.trial.levels.clear();
                    let mut c = lambda.rate(r + t as u32);
                    let e = Extent::of(f.h, &b, 0, p.row, p.col);
                    let step = 1usize << tx;
                    'all: for y in (0..e.inside.1).step_by(step) {
                        for x in (0..e.inside.0).step_by(step) {
                            let (rate, dist) = self.intra_block(f, &b, 0, p, (x, y), *m);
                            c += lambda.rate(rate) + dist;
                            if c >= best_cost.min(last) {
                                c = u64::MAX;
                                break 'all;
                            }
                        }
                    }
                    if c >= last {
                        break;
                    }
                    last = c;
                    if c < self.luma.cost {
                        self.keep(f, &b, p, c);
                    }
                }
            }
            if self.luma.cost == u64::MAX {
                return;
            }
            // chroma for the best of them
            std::mem::swap(&mut self.luma, &mut self.trial);
            b = self.trial.leaf.block;
            copy_block(f.rec, &mut self.trial.samples, p, false);
            let c = self.trial.cost;
            self.intra_chroma(f, &mut b, near, p, c);
        }
    }

    /// Remembers the luma of a trial as the best so far.
    unsafe fn keep(&mut self, f: &Shared<P>, b: &Block, p: Place, c: u64) {
        self.trial.cost = c;
        self.trial.leaf = leaf(p, b);
        // SAFETY: by the caller.
        unsafe { copy_block(f.rec, &mut self.trial.samples, p, true) };
        std::mem::swap(&mut self.luma, &mut self.trial);
    }

    /// Chooses the mode of the chroma planes and finishes the trial, which has the luma.
    unsafe fn intra_chroma(&mut self, f: &Shared<P>, b: &mut Block, near: &Neighbours, p: Place, luma: u64) {
        let lambda = f.lambda[self.class];
        let lambda_sad = f.lambda_sad[self.class];
        let depth = f.h.format.bit_depth;
        let costs = &f.costs.uv_mode[b.mode as usize];
        // SAFETY: by the caller, all of it.
        unsafe {
            let e = Extent::of(f.h, b, 1, p.row, p.col);
            let step = 1usize << e.tx;
            let mut order = [(u64::MAX, 0u8); 10];
            for plane in 1..3 {
                copy_plane(&f.src.planes[plane], &f.rec.planes[plane], e.x4 * 4, e.y4 * 4, e.w4 * 4, e.h4 * 4);
            }
            for m in 0..10u8 {
                let mut sum = 0u64;
                for plane in 1..3 {
                    let s = &f.src.planes[plane];
                    for y in (0..e.inside.1).step_by(step) {
                        for x in (0..e.inside.0).step_by(step) {
                            let have = (e.x4 + x > 0 && (near.left.is_some() || x > 0), e.y4 + y > 0);
                            self.neighbours(f, plane, &e, (x, y), have, e.tx);
                            intra::predict(m, e.tx as usize, &self.edges, have, self.pred.as_mut_ptr(), Y, depth);
                            let s = (s.at((e.x4 + x) * 4, (e.y4 + y) * 4), s.stride);
                            sum += satd(s.0, s.1, self.pred.as_ptr(), Y, 4 * step, 4 * step) as u64;
                        }
                    }
                }
                order[m as usize] = (sum * 16384 + lambda_sad * costs[m as usize] as u64, m);
            }
            order.sort_unstable();
            let before = (self.trial.ctx, self.trial.counts.len(), self.trial.levels.len());
            let mut least = u64::MAX;
            let mut chosen = 0;
            let mut last = 255;
            let n = if f.h.intra() { 3 } else { 2 };
            for i in 0..=n {
                // (at last the best one again)
                let m = if i < n { order[i].1 } else { chosen };
                if i == n && last == chosen {
                    break;
                }
                last = m;
                self.trial.ctx = before.0;
                self.trial.counts.truncate(before.1);
                self.trial.levels.truncate(before.2);
                let mut c = lambda.rate(costs[m as usize] as u32);
                for plane in 1..3 {
                    for y in (0..e.inside.1).step_by(step) {
                        for x in (0..e.inside.0).step_by(step) {
                            let (rate, dist) = self.intra_block(f, b, plane, p, (x, y), m);
                            c += lambda.rate(rate) + dist;
                        }
                    }
                }
                if c < least {
                    (least, chosen) = (c, m);
                }
            }
            b.uv_mode = chosen;
            let c = luma.saturating_add(least);
            if c < self.best.cost {
                // without any coefficient: say so
                b.skip = self.trial.counts.iter().all(|c| *c == 0);
                if b.skip {
                    self.trial.counts.clear();
                }
                self.trial.cost = c;
                self.trial.leaf = leaf(p, b);
                copy_block(f.rec, &mut self.trial.samples, p, true);
                std::mem::swap(&mut self.best, &mut self.trial);
            }
        }
    }

    /// Predicts, codes and reconstructs a transform block in the picture. Rate and distortion.
    unsafe fn intra_block(
        &mut self,
        f: &Shared<P>,
        b: &Block,
        plane: usize,
        p: Place,
        (x, y): (usize, usize),
        mode: u8,
    ) -> (u32, u64) {
        let e = Extent::of(f.h, b, plane, p.row, p.col);
        let step = 1usize << e.tx;
        let n = 4 * step;
        let (src, rec) = (&f.src.planes[plane], &f.rec.planes[plane]);
        // SAFETY: by the caller, all of it.
        unsafe {
            let have = (e.x4 + x > 0 && (x > 0 || self.has_left(p)), e.y4 + y > 0);
            self.neighbours(f, plane, &e, (x, y), have, e.tx);
            let (px, py) = ((e.x4 + x) * 4, (e.y4 + y) * 4);
            let (s, d) = (src.at(px, py), rec.at(px, py));
            intra::predict(mode, e.tx as usize, &self.edges, have, d, rec.stride, f.h.format.bit_depth);
            residual(s, src.stride, d, rec.stride, n, n, &mut self.residual[..]);
            let (x0, y0) = (e.x4 & 15 >> (plane > 0) as u8, e.y4 & 15 >> e.sub_y);
            let ctx = nonzero_context(&self.trial.ctx, plane, x0 + x, y0 + y, step);
            // (the transform type is by the place in the block, the residual lies at the start)
            let at = self.trial.levels.len();
            let (count, rate, _, _) = self.code_at(f, b, plane, (x, y), n, ctx);
            put_nonzero(&mut self.trial.ctx, plane, (x0, y0), (x, y), step, &e, count > 0);
            if count > 0 {
                let t = tx_type(b, plane, e.tx, x, y, f.h.lossless());
                let q = &f.quant[(plane > 0) as usize];
                let l = &self.trial.levels[at..at + count];
                add_back(l, e.tx as usize, t, q, &mut self.back, d, rec.stride, f.h);
            }
            let dist = sse(s, src.stride, d, rec.stride, n, n) << DIST;
            (rate, if plane > 0 { dist / 16 * f.weight } else { dist })
        }
    }

    /// [`Searcher::code`] for a residual that begins at the start of the buffer.
    fn code_at(
        &mut self,
        f: &Shared<P>,
        b: &Block,
        plane: usize,
        (x, y): (usize, usize),
        w: usize,
        ctx: usize,
    ) -> (usize, u32, u64, u64) {
        // only blocks below 8x8 have several transform types
        if is_sub8x8(b.size) && plane == 0 {
            let c = Block { sub_modes: [b.sub_modes[y * 2 + x]; 4], ..*b };
            self.code(f, &c, plane, (0, 0), w, ctx)
        } else {
            self.code(f, b, plane, (0, 0), w, ctx)
        }
    }

    fn has_left(&self, p: Place) -> bool {
        p.col > self.first_col
    }

    /// The samples around a transform block (8.5.1).
    unsafe fn neighbours(
        &mut self,
        f: &Shared<P>,
        plane: usize,
        e: &Extent,
        (x, y): (usize, usize),
        (left, above): (bool, bool),
        tx: u8,
    ) {
        let t = &f.rec.planes[plane];
        let n = 4usize << tx;
        let (px, py) = ((e.x4 + x) * 4, (e.y4 + y) * 4);
        let base = 1 << (f.h.format.bit_depth - 1);
        let shift = (plane > 0) as u8;
        let edges = &mut self.edges;
        // SAFETY: by the caller, all of it.
        unsafe {
            if above {
                let width = f.h.mi_cols() * 8 >> shift;
                let right = tx == 0 && x + 1 < e.w4;
                let wanted = if right { 2 * n } else { n };
                let there = wanted.min(width - px);
                let line = t.row(px, py - 1, there);
                edges.above[1..=there].copy_from_slice(line);
                edges.above[1 + there..=2 * n].fill(line[there - 1]);
                edges.above[0] = if left { *t.ptr().add((py - 1) * t.stride + px - 1) } else { P::new(base + 1) };
            } else {
                edges.above[..=2 * n].fill(P::new(base - 1));
            }
            if left {
                let height = f.h.mi_rows() * 8 >> shift;
                for (i, l) in edges.left[..n].iter_mut().enumerate() {
                    *l = *t.ptr().add((py + i).min(height - 1) * t.stride + px - 1);
                }
            } else {
                edges.left[..n].fill(P::new(base + 1));
            }
        }
    }
}

/// The largest size blocks may have, by those around. (The smallest are not ruled out: small things
/// on an even ground, such as letters, would suffer.)
unsafe fn likely_size<P>(f: &Shared<P>, cols: (usize, usize), row: usize, col: usize) -> usize {
    let mut most = 0;
    let mut look = |r: usize, c: usize| {
        // SAFETY: by the caller: finished, and inside.
        let s = unsafe { f.grid.at(r, c) }.size as usize;
        let n = W8[s].max(H8[s]).ilog2() as usize;
        most = most.max(n);
    };
    let g = f.grid;
    if f.effort.range == 0 || (col == cols.0 && row == 0) {
        return 3;
    }
    if col > cols.0 {
        (row..(row + 8).min(g.rows)).for_each(|r| (col - 8..col).step_by(2).for_each(|c| look(r, c)));
    }
    if row > 0 {
        (col..(col + 8).min(g.cols)).for_each(|c| (row - 8..row).step_by(2).for_each(|r| look(r, c)));
    }
    (most + f.effort.range as usize).min(3)
}

#[inline]
fn leaf(p: Place, b: &Block) -> Leaf {
    Leaf { row: p.row as u16, col: p.col as u16, block: *b, mode_ctx: 0, best: [Mv::ZERO; 2], part_modes: [0; 4] }
}

#[inline]
fn transform(residual: &[i16], coefs: &mut [i32], tx: usize, tx_type: usize, deep: bool, lossless: bool) {
    if lossless {
        txfm::forward_wht(residual, coefs);
    } else {
        txfm::forward(residual, coefs, tx, tx_type, deep);
    }
}

/// Adds the residual the decoder gets to a prediction.
unsafe fn add_back<P: Pixel>(
    levels: &[i32],
    tx: usize,
    tx_type: usize,
    q: &Quantizer,
    back: &mut [i32; 1024],
    dst: *mut P,
    stride: usize,
    h: &FrameHeader,
) {
    let max = (1 << h.format.bit_depth) - 1;
    let (rows, cols) = dequantize(levels, tx, tx_type, q, back);
    // SAFETY: by the caller.
    unsafe {
        if h.lossless() {
            txfm::inverse_wht_add(back, dst, stride, max);
        } else {
            txfm::inverse_add(back, rows, cols, tx, tx_type, dst, stride, max);
        }
    }
}

/// Turns the prediction of a trial into what the decoder gets.
fn reconstruct<P: Pixel>(f: &Shared<P>, t: &mut Trial<P>, back: &mut [i32; 1024]) {
    let b = &t.leaf.block;
    if b.skip {
        return;
    }
    let (mut counts, mut levels) = (t.counts.iter(), &t.levels[..]);
    for plane in 0..3 {
        let e = Extent::of(f.h, b, plane, t.leaf.row as usize, t.leaf.col as usize);
        let q = &f.quant[(plane > 0) as usize];
        for y in (0..e.inside.1).step_by(1 << e.tx) {
            for x in (0..e.inside.0).step_by(1 << e.tx) {
                let n = *counts.next().unwrap() as usize;
                if n == 0 {
                    continue;
                }
                let (here, rest) = levels.split_at(n);
                levels = rest;
                let to = &mut t.samples.0[plane][y * 4 * STRIDE[plane] + x * 4..];
                assert!(to.len() >= ((4 << e.tx) - 1) * STRIDE[plane] + (4 << e.tx));
                // SAFETY: as just checked.
                unsafe { add_back(here, e.tx as usize, 0, q, back, to.as_mut_ptr(), STRIDE[plane], f.h) };
            }
        }
    }
}

unsafe fn copy_plane<P: Pixel>(
    from: &crate::pic::Plane<P>,
    to: &crate::pic::Plane<P>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) {
    for j in y..y + h {
        // SAFETY: by the caller.
        unsafe { std::ptr::copy_nonoverlapping(from.at(x, j), to.at(x, j), w) };
    }
}

/// Between the picture and a buffer that has the block at its start; `take`: from the picture.
unsafe fn copy_rect<P: Pixel>(pic: &Pic<P>, s: &mut Samples<P>, x: usize, y: usize, w: usize, h: usize, take: bool) {
    for plane in 0..3 {
        let c = (plane > 0) as u8;
        let t = &pic.planes[plane];
        for (j, row) in s.0[plane].chunks_exact_mut(STRIDE[plane]).take(h >> c).enumerate() {
            // SAFETY: by the caller.
            unsafe {
                let p = t.at(x >> c, (y >> c) + j);
                if take {
                    std::ptr::copy_nonoverlapping(p, row.as_mut_ptr(), w >> c);
                } else {
                    std::ptr::copy_nonoverlapping(row.as_ptr(), p, w >> c);
                }
            }
        }
    }
}

unsafe fn copy_block<P: Pixel>(pic: &Pic<P>, s: &mut Samples<P>, p: Place, take: bool) {
    let (w, h) = p.dims();
    // SAFETY: by the caller.
    unsafe { copy_rect(pic, s, p.col * 8, p.row * 8, w, h, take) }
}

/// `n`: width and height in units of 8 samples.
unsafe fn copy_area<P: Pixel>(pic: &Pic<P>, s: &mut Samples<P>, row: usize, col: usize, n: usize, take: bool) {
    // SAFETY: by the caller.
    unsafe { copy_rect(pic, s, col * 8, row * 8, n * 8, n * 8, take) }
}
