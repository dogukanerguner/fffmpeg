//! How a tree block is coded: the search for the cheapest division into units and for their contents.
//!
//! Costs are in bits: the squared error over lambda, and the bits. Blocks with other quantisers than
//! the picture have a lambda that goes with them, so that a bit is worth the same everywhere.
use crate::cabac::*;
use crate::code::{Code, Cu, Info, Motion, Mv, Node, Part, Pu, NO_MERGE};
use crate::dsp::{self, Coeffs, Px, Residual, Transform};
use crate::filter::chroma_qp;
use crate::mvpred::{Lists, Pb};
use crate::pic::{Planes, REACH};
use crate::quant::{self, Block, Prices};
use crate::syntax::{self, Tools, Walk};

/// Rows of a [`Buf`] are this far apart.
pub const STRIDE: usize = 64;

/// A block of up to 64x64 in all planes.
pub struct Buf<P>(Box<[P]>);

impl<P: Px> Buf<P> {
    pub fn new() -> Buf<P> {
        Buf(vec![P::default(); 3 * STRIDE * STRIDE + 64].into())
    }

    #[inline(always)]
    pub fn at(&mut self, c: usize, x: usize, y: usize) -> *mut P {
        debug_assert!(x < STRIDE && y < STRIDE);
        // SAFETY: inside.
        unsafe { self.0.as_mut_ptr().add(c * STRIDE * STRIDE + y * STRIDE + x) }
    }
}

impl<P: Px> Default for Buf<P> {
    fn default() -> Self {
        Self::new()
    }
}

/// How hard to look.
#[derive(Clone, Copy, Debug)]
pub struct Effort {
    /// How many merge candidates there are, and how many are tried with their residual.
    pub max_merge: usize,
    pub merges: usize,
    /// Halves, and quarters at a side, of inter units: down to this log2 (7: never).
    pub halves: u32,
    pub quarters: u32,
    /// Intra modes that are coded, by log2 of the block - 2.
    pub intra: [usize; 4],
    /// Chroma modes that are coded.
    pub chroma: usize,
    /// Intra in pictures with inter prediction: only if its rough cost is below this many times that.
    pub intra_inter: f64,
    /// Intra units of 8x8 in four.
    pub intra_quarters: bool,
    /// Rounds of improving both vectors of a block.
    pub both: usize,
    /// Integer steps at most.
    pub range: i32,
    /// Blocks of 4x4 are tried without a transform.
    pub plain: bool,
    /// No search for motion where a merged block has no residual.
    pub early_skip: bool,
    /// No split of a unit that is skipped, from this log2 down.
    pub skip_depth: u32,
}

impl Effort {
    pub const MEDIUM: Effort = Effort {
        max_merge: 5,
        merges: 2,
        halves: 3,
        quarters: 4,
        intra: [3, 3, 2, 2],
        chroma: 2,
        intra_inter: 1.2,
        intra_quarters: true,
        both: 1,
        range: 57,
        plain: false,
        early_skip: true,
        skip_depth: 6,
    };
}

/// A reference picture with its weights.
pub struct Source<'a, P> {
    pub planes: &'a Planes<P>,
    /// By plane: log2 of the denominator, scale, offset in the depth of the samples.
    pub weight: Option<[(u32, i32, i32); 3]>,
    /// Vectors to begin with, by 16x16.
    pub vectors: &'a [[i16; 2]],
}

/// The samples above every row of tree blocks as they were before they were filtered.
pub struct Above<P> {
    pub lines: Vec<crate::code::Grid<P>>,
}

impl<P: Px> Above<P> {
    pub fn new(planes: &Planes<P>, rows: usize) -> Above<P> {
        Above { lines: planes.planes.iter().map(|p| crate::code::Grid::new(p.w, rows, P::default())).collect() }
    }
}

/// All that is settled before the first block of a picture.
pub struct Shot<'a, P> {
    pub t: Tools,
    pub format: u8,
    /// Offsets of Cb and Cr of picture and slice.
    pub chroma_qp: [i32; 2],
    pub src: &'a Planes<P>,
    /// Where blocks are decoded; filtered when a row is complete.
    pub rec: &'a Planes<P>,
    pub above: &'a Above<P>,
    pub info: &'a Info,
    pub lists: Lists<'a>,
    pub refs: [Vec<Source<'a, P>>; 2],
    pub slice_qp: i32,
    /// The quantiser of the picture as rate control wants it, and what to add by 16x16.
    pub qp: f32,
    pub offsets: &'a [f32],
    /// Lambda at `qp`.
    pub lambda: f64,
    pub effort: Effort,
}

impl<P: Px> Shot<'_, P> {
    #[inline(always)]
    pub fn sub(&self, c: usize) -> (u32, u32) {
        if c == 0 {
            return (0, 0);
        }
        ((self.format != 3) as u32, (self.format < 2) as u32)
    }

    pub fn planes(&self) -> usize {
        self.src.planes.len()
    }

    /// What rate control wants for a block.
    fn wanted_qp(&self, x: usize, y: usize, n: usize) -> f32 {
        if self.offsets.is_empty() || !self.t.adaptive_qp {
            return self.qp;
        }
        let w = self.t.width.div_ceil(16);
        let h = self.offsets.len() / w;
        let (mut sum, mut count) = (0.0, 0);
        for y in y / 16..(y + n).div_ceil(16).min(h) {
            for x in x / 16..(x + n).div_ceil(16).min(w) {
                sum += self.offsets[y * w + x];
                count += 1;
            }
        }
        self.qp + sum / count.max(1) as f32
    }
}

/// Quantisers of a unit, and what errors are worth in bits.
#[derive(Clone, Copy, Debug, Default)]
pub struct Quant {
    /// On the scale of 8 bits, as it is sent.
    pub sent: i32,
    /// By plane with the offset of the depth.
    pub qp: [i32; 3],
    /// Lambda by plane, and bits for a squared error.
    pub lambda: [f32; 3],
    pub error: [f64; 3],
    /// Bits for an absolute error.
    pub absolute: f64,
}

/// A coding unit with its contents.
pub struct Cand<P> {
    pub cu: Cu,
    pub nodes: Vec<Node>,
    pub levels: Vec<i16>,
    pub rec: Buf<P>,
    /// Errors in bits, and the whole cost.
    pub error: f64,
    pub cost: f64,
    pub ctx: Contexts,
}

impl<P: Px> Cand<P> {
    fn new() -> Box<Cand<P>> {
        Box::new(Cand {
            cu: Cu::new(0, 0, 3, 0),
            nodes: Vec::with_capacity(400),
            levels: Vec::with_capacity(20000),
            rec: Buf::new(),
            error: 0.0,
            cost: f64::MAX,
            ctx: [0; CONTEXTS],
        })
    }

    fn restart(&mut self, cu: Cu) {
        (self.cu, self.cost, self.error) = (cu, f64::MAX, 0.0);
        self.nodes.clear();
        self.levels.clear();
    }
}

/// What became of a transform block.
#[derive(Clone, Copy, Debug)]
struct Coded {
    some: bool,
    plain: bool,
    error: f64,
    bits: f64,
}

pub struct Searcher<'a, P: Px> {
    pub shot: &'a Shot<'a, P>,
    /// The contexts where the search is.
    pub ctx: Contexts,
    pub code: Code,
    /// The quantiser of the unit before.
    pub last_qp: i32,
    /// The group whose quantiser has been sent.
    group: (usize, usize),
    pub(crate) q: Quant,
    /// The best unit so far by depth, and one that is tried.
    best: Vec<Option<Box<Cand<P>>>>,
    trial: Option<Box<Cand<P>>>,
    pub(crate) prices: Prices,
    /// Predictions, and samples that are kept while others are tried.
    pub(crate) pred: [Buf<P>; 4],
    kept: Vec<Buf<P>>,
    residual: Box<[i16; 1024]>,
    coeffs: Box<Coeffs>,
    pub(crate) levels: Box<[i16; 1024]>,
    other: Box<[i16; 1024]>,
    pub(crate) motion: crate::motion::Scratch<P>,
}

pub(crate) fn bits_of(k: &Counter) -> f64 {
    k.bits as f64 * (1.0 / BIT as f64)
}

impl<'a, P: Px> Searcher<'a, P> {
    pub fn new(shot: &'a Shot<'a, P>) -> Searcher<'a, P> {
        Searcher {
            shot,
            ctx: [0; CONTEXTS],
            code: Code::default(),
            last_qp: shot.slice_qp,
            group: (usize::MAX, 0),
            q: Quant::default(),
            best: (0..4).map(|_| Some(Cand::new())).collect(),
            trial: Some(Cand::new()),
            prices: Prices::new(&[0; CONTEXTS]),
            pred: std::array::from_fn(|_| Buf::new()),
            kept: (0..6).map(|_| Buf::new()).collect(),
            residual: Box::new([0; 1024]),
            coeffs: Box::new([0; 2048]),
            levels: Box::new([0; 1024]),
            other: Box::new([0; 1024]),
            motion: crate::motion::Scratch::new(),
        }
    }

    /// Decides the tree block at (`x`, `y`) from the contexts `ctx`; the result is in `code`.
    pub fn tree_block(&mut self, x: usize, y: usize, ctx: &Contexts) -> f64 {
        self.ctx = *ctx;
        self.code.clear();
        self.group = (usize::MAX, 0);
        self.motion.restart();
        let cost = self.tree(x, y, self.shot.t.log2_ctb);
        // what the next row needs of the last line
        let s = self.shot;
        for (c, (p, lines)) in s.rec.planes.iter().zip(&s.above.lines).enumerate() {
            let (sx, sy) = s.sub(c);
            let n = 1usize << s.t.log2_ctb;
            let (x, w, below) = (x >> sx, n >> sx, (y + n) >> sy);
            if below < p.h {
                for x in x..(x + w).min(p.w) {
                    // SAFETY: inside the picture, in this tree block.
                    lines.set(x, y / n, unsafe { *p.at(x, below - 1) });
                }
            }
        }
        cost
    }

    fn quant(&self, x: usize, y: usize, log2: u32) -> Quant {
        let s = self.shot;
        let wanted = s.wanted_qp(x, y, 1 << log2);
        let offset = 6 * (s.t.depth as i32 - 8);
        let sent = ((wanted + 0.5).floor() as i32).clamp(-offset, 51);
        let sent = if s.t.adaptive_qp { sent } else { s.slice_qp };
        let lambda = s.lambda * crate::fmath::exp2((wanted - s.qp) as f64 / 3.0);
        let mut q = Quant { sent, qp: [sent + offset; 3], ..Quant::default() };
        for c in 0..3 {
            let mut l = lambda;
            if c > 0 {
                let i = (sent + s.chroma_qp[c - 1]).clamp(-offset, 57);
                let of = chroma_qp(s.format, i);
                q.qp[c] = of + offset;
                // (errors of chroma count for more where its quantiser is finer)
                l *= crate::fmath::exp2((of - sent) as f64 / 3.0);
            }
            (q.lambda[c], q.error[c]) = (l as f32, 1.0 / l);
        }
        q.absolute = 1.0 / lambda.sqrt();
        q
    }

    fn tree(&mut self, x: usize, y: usize, log2: u32) -> f64 {
        let t = &self.shot.t;
        let n = 1usize << log2;
        let depth = t.log2_ctb - log2;
        let fits = x + n <= t.width && y + n <= t.height;
        let (start, mark, group, last_qp) = (self.ctx, self.code.mark(), self.group, self.last_qp);
        let whole = if fits { self.unit(x, y, log2) } else { f64::MAX };
        if log2 > 3 && (!fits || self.worth_splitting(log2)) {
            let (deeper, _) = syntax::beside(self.shot.info, x, y, depth);
            let mut k = Counter::new(&start);
            if fits {
                k.bin(SPLIT_CU + deeper, true);
            }
            (self.ctx, self.group, self.last_qp) = (k.ctx, group, last_qp);
            let mut cost = bits_of(&k);
            let h = n / 2;
            for (dx, dy) in [(0, 0), (h, 0), (0, h), (h, h)] {
                if x + dx < t.width && y + dy < t.height && cost < whole {
                    cost += self.tree(x + dx, y + dy, log2 - 1);
                }
            }
            if cost < whole {
                return cost;
            }
            self.code.back(mark);
        }
        self.commit(depth as usize);
        whole
    }

    fn worth_splitting(&self, log2: u32) -> bool {
        let best = self.best[(self.shot.t.log2_ctb - log2) as usize].as_ref().expect("a unit");
        !(best.cu.skip && log2 <= self.shot.effort.skip_depth)
    }

    /// The best unit of this depth becomes part of the code.
    fn commit(&mut self, depth: usize) {
        let s = self.shot;
        let c = self.best[depth].as_mut().expect("a unit");
        let (x, y, n) = (c.cu.x as usize, c.cu.y as usize, c.cu.size());
        self.ctx = c.ctx;
        (c.cu.nodes, c.cu.levels) = (c.nodes.len() as u16, c.levels.len() as u32);
        self.code.cus.push(c.cu);
        self.code.nodes.extend_from_slice(&c.nodes);
        self.code.levels.extend_from_slice(&c.levels);
        s.info.paint(&c.cu, s.t.log2_ctb);
        s.info.qps.paint(x / 8, y / 8, n / 8, n / 8, c.cu.qp);
        if c.cu.coded {
            self.group = (x >> s.t.log2_qg, y >> s.t.log2_qg);
        }
        self.last_qp = c.cu.qp as i32;
        for (i, p) in s.rec.planes.iter().enumerate() {
            let (sx, sy) = s.sub(i);
            // SAFETY: the unit is inside the picture, and in this tree block.
            unsafe { dsp::copy(c.rec.at(i, 0, 0), STRIDE, p.at(x >> sx, y >> sy), p.stride, n >> sx, n >> sy) };
        }
    }

    fn group_of(&self, x: usize, y: usize) -> (usize, usize) {
        (x >> self.shot.t.log2_qg, y >> self.shot.t.log2_qg)
    }

    /// The difference of quantisers that the unit would send, about.
    fn delta(&self, x: usize, y: usize) -> Option<i32> {
        let t = &self.shot.t;
        if !t.adaptive_qp || self.group_of(x, y) == self.group {
            return None;
        }
        let (ctb, size) = ((1usize << t.log2_ctb) - 1, (1usize << t.log2_qg) - 1);
        let (x, y) = (x & !size, y & !size);
        let qps = &self.shot.info.qps;
        let left = if x & ctb != 0 { qps.at(x / 8 - 1, y / 8) as i32 } else { self.last_qp };
        let up = if y & ctb != 0 { qps.at(x / 8, y / 8 - 1) as i32 } else { self.last_qp };
        Some(syntax::wrap_qp(self.q.sent - ((left + up + 1) >> 1), t.depth))
    }

    /// Counts the bits of a unit whose error is known.
    fn settle(&self, c: &mut Cand<P>) {
        let t = &self.shot.t;
        let (x, y, log2) = (c.cu.x as usize, c.cu.y as usize, c.cu.log2 as u32);
        let (deeper, skipped) = syntax::beside(self.shot.info, x, y, t.log2_ctb - log2);
        let mut k = Counter::new(&self.ctx);
        if log2 > 3 {
            k.bin(SPLIT_CU + deeper, false);
        }
        let mut walk = Walk { nodes: &c.nodes, levels: &c.levels };
        syntax::coding_unit(&mut k, t, &c.cu, &mut walk, skipped, &mut self.delta(x, y));
        (c.cost, c.ctx) = (c.error + bits_of(&k), k.ctx);
    }

    /// Keeps the unit that was tried if it is better.
    fn compare(&mut self, depth: usize, mut c: Box<Cand<P>>) -> bool {
        self.settle(&mut c);
        let best = self.best[depth].as_mut().expect("a unit");
        let better = c.cost < best.cost;
        if better {
            std::mem::swap(best, &mut c);
        }
        self.trial = Some(c);
        better
    }

    fn take_trial(&mut self, cu: Cu) -> Box<Cand<P>> {
        let mut c = self.trial.take().expect("one that is free");
        c.restart(cu);
        c
    }

    /// Finds the best way to code a unit of this size; it is in `best`. Returns what it costs.
    fn unit(&mut self, x: usize, y: usize, log2: u32) -> f64 {
        let s = self.shot;
        let depth = (s.t.log2_ctb - log2) as usize;
        self.q = self.quant(x, y, log2);
        self.prices = Prices::new(&self.ctx);
        self.best[depth].as_mut().expect("a unit").cost = f64::MAX;
        if s.t.inter {
            self.inter_unit(x, y, log2);
        }
        if !s.t.inter {
            self.intra_unit(x, y, log2, f64::MAX);
        }
        self.best[depth].as_ref().expect("a unit").cost
    }

    // ------------------------------------------------------------------ transform blocks

    #[inline(always)]
    fn source(&self, c: usize, x: usize, y: usize) -> (*const P, usize) {
        let p = &self.shot.src.planes[c];
        (p.at(x, y), p.stride)
    }

    /// Codes the difference of `src` and `pred`: levels to `self.levels`, samples to `rec`. `k` has the
    /// contexts, which it changes. `flag`: what it costs to say that there are no levels, or some.
    /// `intra`: an intra block, which may have another transform.
    unsafe fn block(
        &mut self,
        c: usize,
        log2: u32,
        scan: usize,
        intra: bool,
        src: (*const P, usize),
        pred: (*const P, usize),
        rec: (*mut P, usize),
        k: &mut Counter,
        flag: [f64; 2],
    ) -> Coded {
        let t = &self.shot.t;
        let n = 1usize << log2;
        let depth = t.depth;
        let b = Block { log2, chroma: c > 0, scan, qp: self.q.qp[c], depth, hide: t.sign_hiding };
        // SAFETY (all): blocks of this size, by the caller.
        let zero = unsafe { dsp::sse(src.0, src.1, pred.0, pred.1, n, n) } as f64 * self.q.error[c];
        let none = Coded { some: false, plain: false, error: zero, bits: flag[0] };
        unsafe { dsp::copy(pred.0, pred.1, rec.0, rec.1, n, n) };
        // (nothing can be won with less than the flag and a level)
        if zero <= 1.0 {
            return none;
        }
        unsafe { dsp::residual(src.0, src.1, pred.0, pred.1, self.residual.as_mut_ptr(), n, n, n) };
        let special = intra && log2 == 2 && c == 0;
        if special {
            dsp::dst(&self.residual[..], n, &mut self.coeffs[..], depth);
        } else {
            dsp::dct(&self.residual[..], n, &mut self.coeffs[..], log2, depth);
        }
        let kind = if special { Transform::Dst } else { Transform::Dct };
        let mut best = none;
        let after = k.ctx;
        let start = (k.ctx, k.bits);
        let mut ctx = after;
        for plain in [false, true] {
            if plain && !(t.transform_skip && log2 == 2 && self.shot.effort.plain) {
                break;
            }
            if plain {
                let up = 13 - depth;
                for i in 0..16 {
                    self.coeffs[i] = self.residual[i] << up;
                }
            }
            let to = if plain { &mut self.other } else { &mut self.levels };
            let count = quant::choose(&self.coeffs[..n * n], &mut to[..n * n], &b, &self.prices, self.q.lambda[c]);
            if count == 0 {
                continue;
            }
            (k.ctx, k.bits) = (start.0, 0);
            let transform = t.transform_skip.then_some(plain);
            syntax::residual(k, &to[..n * n], log2, c > 0, scan, transform, t.sign_hiding);
            let bits = bits_of(k) + flag[1];
            if bits >= best.error + best.bits {
                continue;
            }
            let reach = reach(&to[..n * n], n);
            dsp::dequantise(&to[..n * n], &mut self.coeffs[..n * n], b.qp, log2, depth);
            let kind = if plain { Transform::Skip } else { kind };
            let error = unsafe {
                // (what came of a transform that turned out worse is still in `rec`)
                let to = if plain { self.kept[5].at(0, 0, 0) } else { rec.0 };
                let stride = if plain { STRIDE } else { rec.1 };
                dsp::copy(pred.0, pred.1, to, stride, n, n);
                dsp::undo_add(to, stride, &mut self.coeffs, Residual { log2, kind, reach }, depth);
                dsp::sse(src.0, src.1, to, stride, n, n) as f64 * self.q.error[c]
            };
            if error + bits < best.error + best.bits {
                best = Coded { some: true, plain, error, bits };
                ctx = k.ctx;
                if plain {
                    unsafe { dsp::copy(self.kept[5].at(0, 0, 0), STRIDE, rec.0, rec.1, n, n) };
                    self.levels[..16].copy_from_slice(&self.other[..16]);
                }
            } else if !best.some {
                unsafe { dsp::copy(pred.0, pred.1, rec.0, rec.1, n, n) };
            }
        }
        (k.ctx, k.bits) = (ctx, start.1);
        best
    }

    /// A node of the transform tree of an inter unit at (`x`, `y`) in it. `pred` and `rec` have the
    /// whole unit. Appends nodes and levels to `c`; returns the cost, and where chroma has levels.
    fn inter_node(
        &mut self,
        c: &mut Cand<P>,
        pred: &mut Buf<P>,
        k: &mut Counter,
        x: usize,
        y: usize,
        log2: u32,
        depth: u32,
    ) -> (f64, u8) {
        let s = self.shot;
        let t = &s.t;
        let (cx, cy) = (c.cu.x as usize + x, c.cu.y as usize + y);
        let at = c.nodes.len();
        c.nodes.push(Node::default());
        let start = k.clone();
        let must = syntax::must_split(t, &c.cu, log2, depth);
        let may = syntax::may_split(t, &c.cu, log2, depth);
        let split_flag = |v: bool| {
            if must || !may {
                0.0
            } else {
                start.cost(SPLIT_TRANSFORM + 5 - log2 as usize, v) as f64 / BIT as f64
            }
        };
        let chroma_flag = |v: bool| start.cost(CBF_CHROMA + depth as usize, v) as f64 / BIT as f64;
        let mut node = Node::default();
        let mut luma = (0.0, false);
        let (mut chroma_cost, mut error, mut chroma_error) = (0.0, 0.0, 0.0);
        if !must {
            let flag = [false, true].map(|v| k.cost(CBF_LUMA + (depth == 0) as usize, v) as f64 / BIT as f64);
            let source = self.source(0, cx, cy);
            // SAFETY: blocks inside the picture and the buffers.
            let b = unsafe {
                let (p, r) = ((pred.at(0, x, y) as *const P, STRIDE), (c.rec.at(0, x, y), STRIDE));
                self.block(0, log2, 0, false, source, p, r, k, flag)
            };
            if b.some {
                node.cbf |= 1;
                node.plain |= b.plain as u8;
                node.at[0] = c.levels.len() as u32;
                c.levels.extend_from_slice(&self.levels[..1 << (2 * log2)]);
            }
            luma = (b.error + b.bits, b.some);
            error = b.error;
        }
        // (a block of 8x8 that is split still has its chroma whole)
        if (!must || log2 == 3) && log2 > 2 && s.planes() > 1 {
            for p in 1..3 {
                let flag = [chroma_flag(false), chroma_flag(true)];
                let source = self.source(p, cx / 2, cy / 2);
                // SAFETY: as above.
                let b = unsafe {
                    let (p_, r) = ((pred.at(p, x / 2, y / 2) as *const P, STRIDE), (c.rec.at(p, x / 2, y / 2), STRIDE));
                    self.block(p, log2 - 1, 0, false, source, p_, r, k, flag)
                };
                if b.some {
                    node.cbf |= 1 << p;
                    node.plain |= (b.plain as u8) << p;
                    node.at[p] = c.levels.len() as u32;
                    c.levels.extend_from_slice(&self.levels[..1 << (2 * log2 - 2)]);
                }
                chroma_cost += b.error + b.bits;
                chroma_error += b.error;
            }
        }
        let whole = if must { f64::MAX } else { luma.0 + chroma_cost + split_flag(false) };
        if must || may && luma.1 && log2 > 2 {
            let after = k.clone();
            let n = 1usize << log2;
            let level = depth as usize;
            if !must {
                for p in 0..s.planes() {
                    let sh = (p > 0) as usize;
                    // SAFETY: inside the buffers.
                    unsafe {
                        let to = self.kept[level].at(p, 0, 0);
                        dsp::copy(c.rec.at(p, x >> sh, y >> sh), STRIDE, to, STRIDE, n >> sh, n >> sh);
                    }
                }
            }
            *k = start.clone();
            let (error_before, h) = (c.error, n / 2);
            let mut cost = split_flag(true);
            let mut cbf = 0;
            for i in 0..4 {
                let (j, f) = self.inter_node(c, pred, k, x + (i & 1) * h, y + (i >> 1) * h, log2 - 1, depth + 1);
                cost += j;
                cbf |= f;
                if cost >= whole {
                    break;
                }
            }
            if s.planes() > 1 {
                if log2 == 3 {
                    (cost, cbf) = (cost + chroma_cost, node.cbf & 6);
                } else {
                    cost += (1..3).map(|p| chroma_flag(cbf >> p & 1 != 0)).sum::<f64>();
                }
            }
            if cost < whole {
                let parent = &mut c.nodes[at];
                // (the levels of the whole block stay behind unused)
                *parent = Node { split: true, cbf, ..Node::default() };
                if log2 == 3 {
                    (parent.plain, parent.at) = (node.plain & 6, node.at);
                    c.error += chroma_error;
                }
                return (cost, cbf);
            }
            c.error = error_before;
            c.nodes.truncate(at + 1);
            *k = after;
            for p in 0..s.planes() {
                let sh = (p > 0) as usize;
                // SAFETY: inside the buffers.
                unsafe {
                    let from = self.kept[level].at(p, 0, 0);
                    dsp::copy(from, STRIDE, c.rec.at(p, x >> sh, y >> sh), STRIDE, n >> sh, n >> sh);
                }
            }
        }
        c.nodes[at] = node;
        c.error += error + chroma_error;
        (whole, node.cbf & 6)
    }
}

/// No level lies in a row or a column from this one on.
fn reach(levels: &[i16], n: usize) -> usize {
    let mut columns = [0i16; 32];
    let mut reach = 0;
    for (y, row) in levels.chunks_exact(n).enumerate() {
        let mut any = 0;
        for (c, l) in columns.iter_mut().zip(row) {
            *c |= l;
            any |= l;
        }
        if any != 0 {
            reach = y + 1;
        }
    }
    reach.max(columns.iter().rposition(|c| *c != 0).map_or(0, |x| x + 1))
}

impl<P> Buf<P> {
    /// Nothing, which takes the place of a buffer that is lent.
    pub(crate) fn nothing() -> Buf<P> {
        Buf(Box::new([]))
    }
}

// ---------------------------------------------------------------------- inter prediction

impl<P: Px> Searcher<'_, P> {
    /// The squared error of a prediction of the whole unit, in bits.
    fn error_of(&self, pred: &mut Buf<P>, x: usize, y: usize, n: usize) -> f64 {
        let mut sum = 0.0;
        for c in 0..self.shot.planes() {
            let (sx, sy) = self.shot.sub(c);
            let (src, stride) = self.source(c, x >> sx, y >> sy);
            // SAFETY: a unit inside the picture.
            sum +=
                unsafe { dsp::sse(src, stride, pred.at(c, 0, 0), STRIDE, n >> sx, n >> sy) } as f64 * self.q.error[c];
        }
        sum
    }

    /// Codes an inter unit, whose prediction is in `self.pred[p]`, with its residual.
    fn with_residual(&mut self, cu: Cu, p: usize, depth: usize) -> bool {
        let mut c = self.take_trial(cu);
        let mut pred = std::mem::replace(&mut self.pred[p], Buf::nothing());
        let mut k = Counter::new(&self.ctx);
        let (_, chroma) = self.inter_node(&mut c, &mut pred, &mut k, 0, 0, cu.log2 as u32, 0);
        c.cu.coded = chroma != 0 || c.nodes.iter().any(|n| n.cbf & 1 != 0 && !n.split);
        if !c.cu.coded {
            c.nodes.clear();
            if cu.part == Part::Whole && cu.pu[0].merge != NO_MERGE {
                // (that is a skipped unit)
                (self.trial, self.pred[p]) = (Some(c), pred);
                return false;
            }
        }
        self.pred[p] = pred;
        self.compare(depth, c)
    }

    /// An inter unit without a residual.
    fn without_residual(&mut self, mut cu: Cu, p: usize, depth: usize) -> bool {
        cu.skip = cu.part == Part::Whole && cu.pu[0].merge != NO_MERGE;
        let mut c = self.take_trial(cu);
        let (x, y, n) = (cu.x as usize, cu.y as usize, cu.size());
        let mut pred = std::mem::replace(&mut self.pred[p], Buf::nothing());
        c.error = self.error_of(&mut pred, x, y, n);
        for i in 0..self.shot.planes() {
            let (sx, sy) = self.shot.sub(i);
            // SAFETY: inside the buffers.
            unsafe { dsp::copy(pred.at(i, 0, 0), STRIDE, c.rec.at(i, 0, 0), STRIDE, n >> sx, n >> sy) };
        }
        self.pred[p] = pred;
        self.compare(depth, c)
    }

    fn inter_unit(&mut self, x: usize, y: usize, log2: u32) {
        let s = self.shot;
        let effort = &s.effort;
        let (n, depth) = (1usize << log2, (s.t.log2_ctb - log2) as usize);
        let cu = Cu::new(x, y, log2, self.q.sent);
        let whole = Pb {
            cx: x as i32,
            cy: y as i32,
            cs: n as i32,
            x: x as i32,
            y: y as i32,
            w: n as i32,
            h: n as i32,
            second: false,
            part: Part::Whole,
        };
        // the motion of the neighbours
        let merge = s.lists.merge(&s.info.motion, &whole);
        let ranked = self.rank_merges(&merge, &whole);
        let mut nothing_left = false;
        let mut rough = f64::MAX;
        for (i, (cost, index)) in ranked.iter().enumerate().take(effort.merges) {
            if *cost == f64::MAX {
                break;
            }
            rough = rough.min(*cost);
            let mut cu = cu;
            (cu.pu[0].merge, cu.pu[0].motion) = (*index as u8, merge[*index]);
            self.predict(&merge[*index], &whole, 0, true, true);
            self.without_residual(cu, 0, depth);
            let coded = self.with_residual(cu, 0, depth);
            nothing_left |= i == 0 && !coded;
        }
        let done = nothing_left && effort.early_skip && self.best[depth].as_ref().expect("a unit").cu.skip;
        if done {
            return;
        }
        let (pu, cost) = self.find_motion(&whole, depth, &merge);
        if !ranked.iter().take(effort.merges).any(|(c, i)| *c < f64::MAX && merge[*i] == pu.motion) {
            let mut cu = cu;
            cu.pu[0] = pu;
            self.predict(&pu.motion, &whole, 0, true, true);
            self.with_residual(cu, 0, depth);
        }
        rough = rough.min(cost);
        let skipped = self.best[depth].as_ref().expect("a unit").cu.skip;
        if log2 >= effort.halves && !skipped {
            let mut best = (rough * 1.02, Part::Whole);
            for part in [Part::Rows, Part::Columns] {
                let cost = self.divided(cu, part, depth, best.0);
                if cost < best.0 {
                    best = (cost, part);
                }
            }
            if log2 >= effort.quarters && s.t.amp && log2 > 3 {
                let more: &[Part] = match best.1 {
                    Part::Rows => &[Part::RowsUp, Part::RowsDown],
                    Part::Columns => &[Part::ColumnsLeft, Part::ColumnsRight],
                    _ => &[],
                };
                for part in more {
                    let cost = self.divided(cu, *part, depth, best.0);
                    best.0 = best.0.min(cost);
                }
            }
            rough = rough.min(best.0);
        }
        if self.best[depth].as_ref().expect("a unit").cu.coded {
            self.intra_unit(x, y, log2, rough * effort.intra_inter);
        }
    }

    /// Merge candidates by their rough cost.
    fn rank_merges(&mut self, merge: &[Motion; 5], pb: &Pb) -> [(f64, usize); 5] {
        let s = self.shot;
        let mut ranked = [(f64::MAX, 0); 5];
        for i in 0..s.t.max_merge {
            if merge[..i].contains(&merge[i]) || !self.within(&merge[i], pb) {
                continue;
            }
            self.predict(&merge[i], pb, 1, true, false);
            let cost = self.rough(pb, 1) + (i + 1).min(s.t.max_merge - 1) as f64;
            ranked[i] = (cost, i);
        }
        ranked.sort_by(|a, b| a.partial_cmp(b).expect("numbers"));
        ranked
    }

    /// What a luma prediction in `self.pred[p]` costs, about.
    pub(crate) fn rough(&mut self, pb: &Pb, p: usize) -> f64 {
        let (src, stride) = self.source(0, pb.x as usize, pb.y as usize);
        let at = self.pred[p].at(0, (pb.x - pb.cx) as usize, (pb.y - pb.cy) as usize);
        // SAFETY: a block inside the picture.
        unsafe { dsp::satd(src, stride, at, STRIDE, pb.w as usize, pb.h as usize) as f64 * self.q.absolute }
    }

    /// Tries a unit in two parts, if the rough cost of their motion is below `limit`; returns it.
    fn divided(&mut self, mut cu: Cu, part: Part, depth: usize, limit: f64) -> f64 {
        let s = self.shot;
        let n = cu.size();
        cu.part = part;
        let (units, _) = part.units(n);
        let mut sum = 0.0;
        for (i, (dx, dy, w, h)) in units.into_iter().enumerate() {
            let pb = Pb {
                cx: cu.x as i32,
                cy: cu.y as i32,
                cs: n as i32,
                x: cu.x as i32 + dx as i32,
                y: cu.y as i32 + dy as i32,
                w: w as i32,
                h: h as i32,
                second: i == 1,
                part,
            };
            let merge = s.lists.merge(&s.info.motion, &pb);
            let ranked = self.rank_merges(&merge, &pb);
            let (mut pu, mut cost) = self.find_motion(&pb, depth, &merge);
            if ranked[0].0 <= cost {
                cost = ranked[0].0;
                pu = Pu { merge: ranked[0].1 as u8, motion: merge[ranked[0].1], ..Pu::NONE };
            }
            sum += cost;
            if sum >= limit {
                return sum;
            }
            cu.pu[i] = pu;
            s.info.motion.paint(pb.x as usize / 4, pb.y as usize / 4, w / 4, h / 4, pu.motion);
            self.predict(&pu.motion, &pb, 2, true, true);
        }
        self.with_residual(cu, 2, depth);
        sum
    }

    /// Do the vectors lead to samples that there are?
    #[inline(always)]
    pub(crate) fn within(&self, m: &Motion, pb: &Pb) -> bool {
        let t = &self.shot.t;
        let ok = |mv: Mv| {
            let (x, y) = (pb.x + (mv.x as i32 >> 2), pb.y + (mv.y as i32 >> 2));
            x >= -REACH && y >= -REACH && x + pb.w <= t.width as i32 + REACH && y + pb.h <= t.height as i32 + REACH
        };
        ok(m.mv[0]) && ok(m.mv[1])
    }

    /// Predicts a block into `self.pred[p]`: `luma`, `chroma`, or both.
    pub(crate) fn predict(&mut self, m: &Motion, pb: &Pb, p: usize, luma: bool, chroma: bool) {
        let s = self.shot;
        let depth = s.t.depth;
        for c in 0..s.planes() {
            if !(if c == 0 { luma } else { chroma }) {
                continue;
            }
            let (sx, sy) = s.sub(c);
            let (w, h) = (pb.w as usize >> sx, pb.h as usize >> sy);
            let to = self.pred[p].at(c, (pb.x - pb.cx) as usize >> sx, (pb.y - pb.cy) as usize >> sy);
            // whole samples and the rest: quarters of luma, eighths of chroma
            let from = |l: usize| {
                let src = &s.refs[l][m.refs[l] as usize];
                let plane = &src.planes.planes[c];
                let (vx, vy) = (m.mv[l].x as i32, m.mv[l].y as i32);
                let (x, y) = ((pb.x >> sx) + (vx >> (2 + sx)), (pb.y >> sy) + (vy >> (2 + sy)));
                let part = if c == 0 {
                    ((vx & 3) as usize, (vy & 3) as usize)
                } else {
                    let of = |v: i32, sh: u32| ((v << (1 - sh)) & 7) as usize;
                    (of(vx, sx), of(vy, sy))
                };
                (plane.beyond(x, y), plane.stride, part, src.weight.map(|g| g[c]))
            };
            let scratch = &mut self.motion.blocks;
            // SAFETY: vectors are `within` the picture and its border, which is there.
            unsafe {
                if m.both() {
                    let ((a, sa, pa, ga), (b, sb, pb, gb)) = (from(0), from(1));
                    dsp::mc_block(a, sa, pa, c > 0, w, h, depth, &mut scratch[0]);
                    if ga.is_none() && gb.is_none() {
                        dsp::mc_with(b, sb, pb, c > 0, w, h, depth, &scratch[0], to, STRIDE);
                    } else {
                        let shift = ga.or(gb).expect("a weight").0;
                        let one = (shift, 1 << shift, 0);
                        let (ga, gb) = (ga.unwrap_or(one), gb.unwrap_or(one));
                        let weights = dsp::Weighting { shift, by_list: [(ga.1, ga.2), (gb.1, gb.2)] };
                        let [first, second] = &mut **scratch;
                        dsp::mc_block(b, sb, pb, c > 0, w, h, depth, second);
                        dsp::join(first, Some(second), Some(weights), to, STRIDE, w, h, depth);
                    }
                } else {
                    let l = (m.refs[0] < 0) as usize;
                    let (a, sa, pa, ga) = from(l);
                    if let Some((shift, scale, offset)) = ga {
                        let weights = dsp::Weighting { shift, by_list: [(scale, offset); 2] };
                        dsp::mc_block(a, sa, pa, c > 0, w, h, depth, &mut scratch[0]);
                        dsp::join(&scratch[0], None, Some(weights), to, STRIDE, w, h, depth);
                    } else {
                        dsp::mc(a, sa, pa, c > 0, w, h, depth, to, STRIDE);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------- intra prediction

/// The three modes that are likely for a block (8.4.2), from those to its left and above it.
pub fn likely_modes(info: &Info, x: usize, y: usize, log2_ctb: u32) -> [u8; 3] {
    let a = if x > 0 { info.mode.at(x / 4 - 1, y / 4) } else { 1 };
    // (the one above only counts inside the tree block)
    let b = if y & ((1 << log2_ctb) - 1) != 0 { info.mode.at(x / 4, y / 4 - 1) } else { 1 };
    if a != b {
        let third = if a != 0 && b != 0 {
            0
        } else if a != 1 && b != 1 {
            1
        } else {
            26
        };
        return [a, b, third];
    }
    if a < 2 {
        [0, 1, 26]
    } else {
        [a, 2 + (a + 29) % 32, 2 + (a - 2 + 1) % 32]
    }
}

/// How a mode is sent: as one of the likely ones, or 3 and its number among the others.
pub fn sent_mode(mode: u8, likely: &[u8; 3]) -> u8 {
    match likely.iter().position(|l| *l == mode) {
        Some(i) => i as u8,
        None => 3 + mode - likely.iter().filter(|l| **l < mode).count() as u8,
    }
}

impl<P: Px> Searcher<'_, P> {
    /// The samples around a block of `1 << log2` samples of plane `c`, which is at (`x`, `y`) in luma.
    fn around(&self, c: usize, x: usize, y: usize, log2: u32) -> dsp::Edges {
        let s = self.shot;
        let (sx, sy) = s.sub(c);
        let n = 1usize << log2;
        let plane = &s.rec.planes[c];
        let (px, py) = (x >> sx, y >> sy);
        let order = &s.lists.order;
        let (xi, yi) = (x as i32, y as i32);
        let mut e = dsp::Edges { left: [0; 129], top: [0; 129] };
        // how many samples are there, in steps of 4 of luma
        let run = |sub: u32, there: &dyn Fn(i32) -> bool| {
            let mut k = n;
            while k < 2 * n && there((k << sub) as i32) {
                k += 4 >> sub;
            }
            k
        };
        let left = if x == 0 { 0 } else { run(sy, &|d| order.available(xi, yi, xi - 1, yi + d)) };
        let top = if y == 0 { 0 } else { run(sx, &|d| order.available(xi, yi, xi + d, yi - 1)) };
        for i in 0..left {
            // SAFETY (all): samples of this picture that are decoded.
            e.left[i + 1] = unsafe { (*plane.at(px - 1, py + i)).get() as u16 };
        }
        let mut corner = None;
        if top > 0 {
            if y & ((1 << s.t.log2_ctb) - 1) == 0 {
                let (lines, row) = (&s.above.lines[c], (y >> s.t.log2_ctb) - 1);
                for i in 0..top {
                    e.top[i + 1] = lines.at(px + i, row).get() as u16;
                }
                if x > 0 {
                    corner = Some(lines.at(px - 1, row).get() as u16);
                }
            } else {
                for i in 0..top {
                    e.top[i + 1] = unsafe { (*plane.at(px + i, py - 1)).get() as u16 };
                }
                if x > 0 {
                    corner = Some(unsafe { (*plane.at(px - 1, py - 1)).get() as u16 });
                }
            }
        }
        // what is missing is what comes before it on the way from the lower left to the upper right, or
        // the first sample there is
        let corner = corner.unwrap_or(match (left, top) {
            (1.., _) => e.left[1],
            (_, 1..) => e.top[1],
            _ => 1 << (s.t.depth - 1),
        });
        (e.left[0], e.top[0]) = (corner, corner);
        let (l, t) = (e.left[left], e.top[top]);
        e.left[left + 1..=2 * n].fill(l);
        e.top[top + 1..=2 * n].fill(t);
        e
    }

    /// The modes of a luma block by their rough costs: the best `count`, and the cost of the best.
    fn rank_modes(&mut self, x: usize, y: usize, log2: u32, likely: &[u8; 3], count: usize) -> ([u8; 8], f64) {
        let s = self.shot;
        let plain = self.around(0, x, y, log2);
        let mut smooth = dsp::Edges { ..plain };
        smooth.smooth(log2, 0, s.t.strong_smoothing, s.t.depth);
        let (src, stride) = self.source(0, x, y);
        let mut satd = [u32::MAX; 35];
        let k = Counter::new(&self.ctx);
        let flag = [false, true].map(|v| k.cost(PREV_INTRA_LUMA, v) as f64 / BIT as f64);
        let mut costs = [f64::MAX; 35];
        let mut look = |modes: u64, costs: &mut [f64; 35]| {
            // SAFETY: a block inside the picture.
            unsafe { dsp::intra_costs(src, stride, &plain, &smooth, log2, modes, s.t.depth, &mut satd) };
            for m in (0..35).filter(|m| modes >> m & 1 != 0) {
                let bits = match sent_mode(m as u8, likely) {
                    0 => flag[1] + 1.0,
                    1 | 2 => flag[1] + 2.0,
                    _ => flag[0] + 5.0,
                };
                costs[m] = satd[m] as f64 * self.q.absolute + bits;
            }
        };
        // planar, DC and every fourth direction, then those around the best
        let mut seen = likely.iter().fold(0b11u64, |a, m| a | 1 << m);
        for m in (2..35).step_by(4) {
            seen |= 1 << m;
        }
        look(seen, &mut costs);
        for step in [2i32, 1] {
            let mut order: [usize; 33] = std::array::from_fn(|i| i + 2);
            order.sort_by(|a, b| costs[*a].partial_cmp(&costs[*b]).expect("numbers"));
            let mut next = 0u64;
            for m in order.iter().take(2) {
                for d in [-step, step] {
                    let m = *m as i32 + d;
                    if (2..35).contains(&m) && seen >> m & 1 == 0 {
                        next |= 1 << m;
                    }
                }
            }
            look(next, &mut costs);
            seen |= next;
        }
        let mut order: [usize; 35] = std::array::from_fn(|i| i);
        order.sort_by(|a, b| costs[*a].partial_cmp(&costs[*b]).expect("numbers"));
        let best = std::array::from_fn(|i| order[i.min(count - 1)] as u8);
        (best, costs[order[0]])
    }

    /// Codes a luma block of an intra unit with its tree; samples go to the picture. Returns the cost.
    fn intra_node(
        &mut self,
        c: &mut Cand<P>,
        k: &mut Counter,
        x: usize,
        y: usize,
        log2: u32,
        depth: u32,
        mode: u8,
        divide: bool,
    ) -> f64 {
        let s = self.shot;
        let t = &s.t;
        let at = c.nodes.len();
        c.nodes.push(Node::default());
        let start = k.clone();
        let must = syntax::must_split(t, &c.cu, log2, depth);
        let may = syntax::may_split(t, &c.cu, log2, depth);
        let split_flag = |v: bool| {
            if must || !may {
                0.0
            } else {
                start.cost(SPLIT_TRANSFORM + 5 - log2 as usize, v) as f64 / BIT as f64
            }
        };
        let n = 1usize << log2;
        let plane = &s.rec.planes[0];
        let to = (plane.at(x, y), plane.stride);
        let mut node = Node::default();
        let (mut whole, mut error) = (f64::MAX, 0.0);
        if !must {
            let mut e = self.around(0, x, y, log2);
            e.smooth(log2, mode, t.strong_smoothing, t.depth);
            let flag = [false, true].map(|v| k.cost(CBF_LUMA + (depth == 0) as usize, v) as f64 / BIT as f64);
            let source = self.source(0, x, y);
            let pred = self.pred[3].at(0, 0, 0);
            // SAFETY: blocks inside the picture and the buffers.
            let b = unsafe {
                dsp::intra(pred, STRIDE, &e, log2, mode, n < 32, t.depth);
                self.block(0, log2, syntax::scan_of(mode, log2, false), true, source, (pred, STRIDE), to, k, flag)
            };
            if b.some {
                (node.cbf, node.plain, node.at[0]) = (1, b.plain as u8, c.levels.len() as u32);
                c.levels.extend_from_slice(&self.levels[..n * n]);
            }
            error = b.error;
            whole = b.error + b.bits + split_flag(false);
        }
        if must || divide && may && node.cbf != 0 {
            let after = k.clone();
            let keep = self.kept[depth as usize].at(0, 0, 0);
            if !must {
                // SAFETY: inside the picture and the buffer.
                unsafe { dsp::copy(to.0, to.1, keep, STRIDE, n, n) };
            }
            *k = start.clone();
            let (before, h) = (c.error, n / 2);
            let mut cost = split_flag(true);
            for i in 0..4 {
                let (x, y) = (x + (i & 1) * h, y + (i >> 1) * h);
                cost += self.intra_node(c, k, x, y, log2 - 1, depth + 1, mode, divide);
                if cost >= whole {
                    break;
                }
            }
            if cost < whole {
                c.nodes[at].split = true;
                return cost;
            }
            c.error = before;
            c.nodes.truncate(at + 1);
            *k = after;
            // SAFETY: as above.
            unsafe { dsp::copy(keep, STRIDE, to.0, to.1, n, n) };
        }
        c.nodes[at] = node;
        c.error += error;
        whole
    }

    /// Codes both chroma planes of an intra unit whose luma tree is there. Returns the cost.
    fn intra_chroma(
        &mut self,
        c: &mut Cand<P>,
        k: &mut Counter,
        at: &mut usize,
        x: usize,
        y: usize,
        log2: u32,
        depth: u32,
        mode: u8,
    ) -> (f64, u8) {
        let s = self.shot;
        let node = *at;
        *at += 1;
        let mut cost = 0.0;
        let mut cbf = 0;
        let flag = [false, true].map(|v| k.cost(CBF_CHROMA + depth as usize, v) as f64 / BIT as f64);
        if c.nodes[node].split && log2 > 3 {
            let h = 1usize << (log2 - 1);
            for i in 0..4 {
                let (x, y) = (x + (i & 1) * h, y + (i >> 1) * h);
                let (j, f) = self.intra_chroma(c, k, at, x, y, log2 - 1, depth + 1, mode);
                cost += j;
                cbf |= f;
            }
            cost += (1..3).map(|p| flag[(cbf >> p & 1) as usize]).sum::<f64>();
            c.nodes[node].cbf = c.nodes[node].cbf & 1 | cbf;
            return (cost, cbf);
        }
        if c.nodes[node].split {
            *at += 4;
        }
        let log2 = log2 - 1;
        for p in 1..3 {
            let e = self.around(p, x, y, log2);
            let plane = &s.rec.planes[p];
            let to = (plane.at(x / 2, y / 2), plane.stride);
            let source = self.source(p, x / 2, y / 2);
            let pred = self.pred[3].at(p, 0, 0);
            // SAFETY: blocks inside the picture and the buffers.
            let b = unsafe {
                dsp::intra(pred, STRIDE, &e, log2, mode, false, s.t.depth);
                self.block(p, log2, syntax::scan_of(mode, log2, true), true, source, (pred, STRIDE), to, k, flag)
            };
            let node = &mut c.nodes[node];
            node.cbf &= !(1 << p);
            node.plain &= !(1 << p);
            if b.some {
                cbf |= 1 << p;
                node.cbf |= 1 << p;
                node.plain |= (b.plain as u8) << p;
                node.at[p] = c.levels.len() as u32;
                c.levels.extend_from_slice(&self.levels[..1 << (2 * log2)]);
            }
            cost += b.error + b.bits;
            c.error += b.error;
        }
        (cost, cbf)
    }

    /// Tries a unit with intra prediction, if its rough cost is below `limit`.
    fn intra_unit(&mut self, x: usize, y: usize, log2: u32, limit: f64) {
        let s = self.shot;
        let depth = (s.t.log2_ctb - log2) as usize;
        let mut cu = Cu::new(x, y, log2, self.q.sent);
        cu.intra = true;
        let likely = likely_modes(s.info, x, y, s.t.log2_ctb);
        let size = log2.min(5);
        let count = s.effort.intra[size as usize - 2].min(8);
        let (modes, rough) = self.rank_modes(x, y, size, &likely, count);
        // (only a quarter of the largest units was looked at)
        if rough * if log2 > 5 { 4.0 } else { 1.0 } >= limit {
            return;
        }
        let mode_bits = |m: u8| if sent_mode(m, &likely) < 3 { 2.0 } else { 6.0 };
        let mut c = self.take_trial(cu);
        let mut best = (f64::MAX, modes[0]);
        if count > 1 {
            for m in &modes[..count] {
                c.restart(cu);
                let mut k = Counter::new(&self.ctx);
                let cost = self.intra_node(&mut c, &mut k, x, y, log2, 0, *m, false) + mode_bits(*m);
                if cost < best.0 {
                    best = (cost, *m);
                }
            }
        }
        c.restart(cu);
        c.cu.luma = [best.1; 4];
        c.cu.sent = [sent_mode(best.1, &likely); 4];
        let mut k = Counter::new(&self.ctx);
        self.intra_node(&mut c, &mut k, x, y, log2, 0, best.1, true);
        self.finish_intra(c, k, depth);
        if log2 == 3 && s.effort.intra_quarters {
            self.intra_quarters(cu, depth);
        }
    }

    /// Chroma of an intra unit, and the comparison with the best one.
    fn finish_intra(&mut self, mut c: Box<Cand<P>>, k: Counter, depth: usize) {
        let s = self.shot;
        let (x, y, n) = (c.cu.x as usize, c.cu.y as usize, c.cu.size());
        let log2 = c.cu.log2 as u32;
        if s.planes() > 1 {
            let luma = c.cu.luma[0];
            let mode_of = |i: u8| match i {
                4 => luma,
                i => match [0, 26, 10, 1][i as usize] {
                    m if m == luma => 34,
                    m => m,
                },
            };
            // the modes by their rough costs
            let size = (log2 - 1).min(5);
            let mut ranked = [(0.0, 4u8); 5];
            if s.effort.chroma < 5 {
                let e = [1, 2].map(|p| self.around(p, x, y, size));
                for i in 0..5u8 {
                    let mut sum = 0;
                    for p in 1..3 {
                        let (src, stride) = self.source(p, x / 2, y / 2);
                        let pred = self.pred[3].at(p, 0, 0);
                        // SAFETY: a block inside the picture.
                        unsafe {
                            dsp::intra(pred, STRIDE, &e[p - 1], size, mode_of(i), false, s.t.depth);
                            sum += dsp::satd(src, stride, pred, STRIDE, 1 << size, 1 << size);
                        }
                    }
                    let bits = if i == 4 { 0.5 } else { 3.0 };
                    ranked[i as usize] = (sum as f64 * self.q.absolute + bits, i);
                }
                ranked.sort_by(|a, b| a.partial_cmp(b).expect("numbers"));
            } else {
                ranked = std::array::from_fn(|i| (0.0, i as u8));
            }
            let (levels, error) = (c.levels.len(), c.error);
            let mut best = (f64::MAX, ranked[0].1);
            let count = s.effort.chroma.clamp(1, 5);
            let mut last = 255;
            for (_, i) in &ranked[..if count == 1 { 0 } else { count }] {
                c.levels.truncate(levels);
                c.error = error;
                let mut k = k.clone();
                let bits = k.cost(INTRA_CHROMA, *i != 4) as f64 / BIT as f64 + if *i != 4 { 2.0 } else { 0.0 };
                let cost = bits + self.intra_chroma(&mut c, &mut k, &mut 0, x, y, log2, 0, mode_of(*i)).0;
                last = *i;
                if cost < best.0 {
                    best = (cost, *i);
                }
            }
            if last != best.1 {
                c.levels.truncate(levels);
                c.error = error;
                self.intra_chroma(&mut c, &mut k.clone(), &mut 0, x, y, log2, 0, mode_of(best.1));
            }
            (c.cu.chroma, c.cu.chroma_sent) = (mode_of(best.1), best.1);
        }
        c.cu.coded = c.nodes.iter().any(|n| n.cbf != 0);
        for (i, p) in s.rec.planes.iter().enumerate() {
            let (sx, sy) = s.sub(i);
            // SAFETY: inside the picture.
            unsafe { dsp::copy(p.at(x >> sx, y >> sy), p.stride, c.rec.at(i, 0, 0), STRIDE, n >> sx, n >> sy) };
        }
        self.compare(depth, c);
    }

    /// An intra unit of 8x8 with a mode for each quarter.
    fn intra_quarters(&mut self, mut cu: Cu, depth: usize) {
        let s = self.shot;
        cu.part = Part::Quarters;
        let mut c = self.take_trial(cu);
        c.nodes.push(Node { split: true, ..Node::default() });
        let mut k = Counter::new(&self.ctx);
        let limit = self.best[depth].as_ref().expect("a unit").cost;
        let mut sum = 0.0;
        for i in 0..4 {
            let (x, y) = (cu.x as usize + (i & 1) * 4, cu.y as usize + (i >> 1) * 4);
            let likely = likely_modes(s.info, x, y, s.t.log2_ctb);
            let count = s.effort.intra[0].min(8);
            let (modes, _) = self.rank_modes(x, y, 2, &likely, count);
            let mut best = (f64::MAX, modes[0]);
            let mark = (c.nodes.len(), c.levels.len(), c.error, k.clone());
            let mut last = 255;
            for m in &modes[..count] {
                (c.error, k) = (mark.2, mark.3.clone());
                c.nodes.truncate(mark.0);
                c.levels.truncate(mark.1);
                let bits = if sent_mode(*m, &likely) < 3 { 2.0 } else { 6.0 };
                let cost = self.intra_node(&mut c, &mut k, x, y, 2, 1, *m, false) + bits;
                last = *m;
                if cost < best.0 {
                    best = (cost, *m);
                }
            }
            if last != best.1 {
                (c.error, k) = (mark.2, mark.3.clone());
                c.nodes.truncate(mark.0);
                c.levels.truncate(mark.1);
                self.intra_node(&mut c, &mut k, x, y, 2, 1, best.1, false);
            }
            sum += best.0;
            if sum >= limit {
                self.trial = Some(c);
                return;
            }
            c.cu.luma[i] = best.1;
            c.cu.sent[i] = sent_mode(best.1, &likely);
            s.info.mode.set(x / 4, y / 4, best.1);
        }
        self.finish_intra(c, k, depth);
    }
}
