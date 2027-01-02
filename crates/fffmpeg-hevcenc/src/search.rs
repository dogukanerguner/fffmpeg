//! How a tree block is coded: the search for the cheapest division into units and for their contents.
//!
//! Costs are in bits: the squared error over lambda, and the bits. Blocks with other quantisers than
//! the picture have a lambda that goes with them, so that a bit is worth the same everywhere.
use crate::cabac::*;
use crate::code::{Code, Cu, Info, Motion, Mv, Node, Part, Pu, NO_MERGE};
use crate::copies;
use crate::dsp::{self, Coeffs, Px, Residual, Transform};
use crate::filter::chroma_qp;
use crate::guess;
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
    pub fn from(&self, c: usize, x: usize, y: usize) -> *const P {
        debug_assert!(x < STRIDE && y < STRIDE);
        // SAFETY: inside.
        unsafe { self.0.as_ptr().add(c * STRIDE * STRIDE + y * STRIDE + x) }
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

/// The calmest quarter of a texture is at least so busy against the rest: none, and all of it.
const TEXTURE: [f32; 2] = [0.25, 0.5];
/// How much noise counts in pictures that are full of it, against other texture. With a half as much of it stays
/// as libx265 leaves at the same size (film grain and white noise, `medium`); with 3 that cost 20 % and more.
const NOISY: f32 = 0.5;
/// Variance that a smooth area may have: as one all the way, and at all.
/// What was drawn and costs more than so many bits for each sample is always tried in smaller units.
const DEAR: f32 = 0.5;
/// For sums of squares.
static NOTHING: [i16; 1024] = [0; 1024];

const SMOOTH: [f32; 2] = [1.5, 3.0];

/// How hard to look.
#[derive(Clone, Copy, Debug)]
pub struct Effort {
    /// How many merge candidates there are, and how many are tried with their residual.
    pub max_merge: usize,
    pub merges: usize,
    /// How many others are coded, and how far from the best rough cost they may be.
    pub tries: usize,
    pub near: f64,
    /// Units in parts have to be this much better than whole ones.
    pub parts: f64,
    /// Halves, and quarters at a side, of inter units: down to this log2 (7: never).
    pub halves: u32,
    pub quarters: u32,
    /// How much more the errors of means count in smooth areas of anchors and key pictures.
    pub means: f32,
    /// Intra modes that are coded, by log2 of the block - 2.
    pub intra: [usize; 4],
    /// Chroma modes that are coded.
    pub chroma: usize,
    /// Intra in pictures with inter prediction: only if its rough cost is below this many times that.
    pub intra_inter: f64,
    /// Intra units of 8x8 in four.
    pub intra_quarters: bool,
    /// But only where one mode for all of it costs less than this many times the best.
    pub quarters_near: f64,
    /// Rounds of improving both vectors of a block.
    pub both: usize,
    /// But only where they cost less than this many times one vector.
    pub both_near: f64,
    /// And both are only looked at where the worse one costs less than this many times the better one.
    pub pair_near: f64,
    /// Parts of units only search the references of the whole; and references are searched in parts of
    /// samples if their cost is below this many times the best.
    pub same_refs: bool,
    pub finer_refs: f64,
    /// Parts only search the lists of the whole.
    pub same_lists: bool,
    /// Quarters of samples are looked at where halves say that they may be better.
    pub bent: bool,
    /// Halves of samples are compared by plain differences, from this height on.
    pub plain_halves: usize,
    /// Quarters of samples with the exact filters.
    pub exact: bool,
    /// What is only tried if it is likelier than this to be better, by what it is (see [`guess`]).
    pub worth: [f32; guess::KINDS],
    /// How much better the odds have to be than `worth` says, by kind: intra pictures, anchors, layers.
    pub worth_by: [f32; 5],
    /// Units whose cost is above this many times the best one's before all is known are given up.
    pub lost: [f64; 2],
    /// Units that cost more bits a sample than this are `hurried`.
    pub heavy: f64,
    /// Where a unit without a residual costs more bits a sample than this, a residual is tried and motion is
    /// looked for whatever the odds: the nets have seen too few of these.
    pub sure: f64,
    /// Pictures with little to code are searched harder: they take little time, and gain most by it. How much
    /// the look-ahead finds in a sample, in steps of the quantiser: below the first it is little, and from
    /// the second on it is not.
    pub calm: [f64; 2],
    /// From this height on the search for motion looks at every other row.
    pub sparse: usize,
    /// Only the best form of a unit is tried with smaller transforms.
    pub divide_best: bool,
    /// Motion far from what is expected is looked for down to this depth.
    pub around: usize,
    /// Blocks of this height and above are compared in every other stripe of 8 rows.
    pub stripes: usize,
    /// Places between samples in both directions are always looked at.
    pub corners: bool,
    /// The search ends early where the first steps find nothing.
    pub brief: bool,
    /// Integer steps at most.
    pub range: i32,
    /// Blocks of 4x4 are tried without a transform.
    pub plain: bool,
}

/// The likelihood at which the odds are `by` times those at `p`. (None is below 0: all is tried.)
fn harder(p: f32, by: f32) -> f32 {
    if p <= 0.0 {
        return p;
    }
    let odds = p / (1.0 - p) * by;
    odds / (1.0 + odds)
}

impl Effort {
    pub const MEDIUM: Effort = Effort {
        max_merge: 5,
        merges: 2,
        tries: 1,
        near: 1.1,
        parts: 1.04,
        halves: 3,
        quarters: 7,
        means: 1.0,
        intra: [3, 3, 2, 2],
        chroma: 2,
        intra_inter: 1.2,
        intra_quarters: true,
        quarters_near: 1.0,
        both: 1,
        both_near: 1.1,
        pair_near: 9.0,
        same_refs: true,
        same_lists: false,
        bent: false,
        plain_halves: 128,
        finer_refs: 1.1,
        worth: [0.7, 0.85, 0.8, 0.4, 0.15, 0.03, 0.7, 0.1],
        worth_by: [1.0; 5],
        lost: [1.0, 99.0],
        heavy: 0.0,
        sure: 8.0,
        calm: [0.0; 2],
        exact: false,
        sparse: 32,
        around: 1,
        brief: true,
        stripes: 128,
        corners: true,
        divide_best: false,
        range: 57,
        plain: false,
    };

    /// For units of which much is to be coded: they take most of the time, and lose least by less of it.
    pub fn hurried(self) -> Effort {
        let by = [1.0, 3.35, 2.25, 1.5, 1.0, 1.7, 1.0, 2.25];
        Effort {
            worth: std::array::from_fn(|i| harder(self.worth[i], by[i])),
            same_lists: true,
            intra: self.intra.map(|n| n.min(2)),
            ..self
        }
    }

    /// What is right for a picture with so much to code (see `calm`).
    pub fn of_detail(mut self, detail: f64) -> Effort {
        let [low, high] = self.calm;
        let t = ((high - detail) / (high - low).max(1e-9)).clamp(0.0, 1.0);
        if t > 0.0 {
            let by = crate::fmath::exp2(-1.15 * t) as f32;
            self.worth = self.worth.map(|p| harder(p, by));
            self.heavy = self.heavy.max(t);
        }
        self
    }

    /// What is right for a kind of picture (see `worth_by`).
    pub fn of_kind(mut self, kind: usize) -> Effort {
        self.worth = self.worth.map(|p| harder(p, self.worth_by[kind]));
        self
    }
}

/// A reference picture with its weights.
pub struct Source<'a, P> {
    pub planes: &'a Planes<P>,
    /// Luma half a sample to the right, below, and both.
    pub halves: &'a [crate::pic::Plane<P>],
    /// How it was coded.
    pub cells: &'a crate::code::Grid<crate::code::Cell>,
    pub intra: bool,
    /// By plane: log2 of the denominator, scale, offset in the depth of the samples.
    pub weight: Option<[(u32, i32, i32); 3]>,
    /// Vectors to begin with, by 16x16.
    pub vectors: &'a [[i16; 2]],
    /// And where the same block is, in quarters of samples ([`crate::copies::NONE`]: nowhere).
    pub copies: &'a [[i16; 2]],
}

/// Samples of a reference at a place in quarters: where they are, or the mean of two of its planes in `to`.
///
/// # Safety
/// The place is not further than `REACH` from the picture, and `to` has rows of `STRIDE`.
#[inline(always)]
pub(crate) unsafe fn between<P: Px>(
    r: &Source<P>,
    x: i32,
    y: i32,
    w: usize,
    h: usize,
    to: *mut P,
) -> (*const P, usize) {
    // (0: the samples, 1 and 2: between them in a row and a column, 3: both), and one further
    const TWO: [[(u8, i32, i32); 2]; 16] = [
        [(0, 0, 0), (0, 0, 0)],
        [(0, 0, 0), (1, 0, 0)],
        [(1, 0, 0), (1, 0, 0)],
        [(1, 0, 0), (0, 1, 0)],
        [(0, 0, 0), (2, 0, 0)],
        [(1, 0, 0), (2, 0, 0)],
        [(1, 0, 0), (3, 0, 0)],
        [(1, 0, 0), (2, 1, 0)],
        [(2, 0, 0), (2, 0, 0)],
        [(2, 0, 0), (3, 0, 0)],
        [(3, 0, 0), (3, 0, 0)],
        [(3, 0, 0), (2, 1, 0)],
        [(2, 0, 0), (0, 0, 1)],
        [(2, 0, 0), (1, 0, 1)],
        [(3, 0, 0), (1, 0, 1)],
        [(2, 1, 0), (1, 0, 1)],
    ];
    let two = &TWO[((y & 3) * 4 + (x & 3)) as usize];
    let stride = r.planes.planes[0].stride;
    let at = |(p, dx, dy): (u8, i32, i32)| {
        let plane = if p == 0 { &r.planes.planes[0] } else { &r.halves[p as usize - 1] };
        plane.beyond((x >> 2) + dx, (y >> 2) + dy)
    };
    if two[0] == two[1] {
        return (at(two[0]), stride);
    }
    // SAFETY: by the caller.
    unsafe { dsp::mean(at(two[0]), stride, at(two[1]), stride, to, STRIDE, w, h) };
    (to, STRIDE)
}

/// As [`dsp::satd`]; of blocks that are at least `stripes` high only every other 8 rows are looked at.
///
/// # Safety
/// As there.
#[inline(always)]
pub(crate) unsafe fn rough_satd<P: Px>(
    a: *const P,
    sa: usize,
    b: *const P,
    sb: usize,
    w: usize,
    h: usize,
    stripes: usize,
) -> u32 {
    // SAFETY: by the caller.
    unsafe {
        if h < stripes || h & 15 != 0 {
            return dsp::satd(a, sa, b, sb, w, h);
        }
        2 * (0..h / 16).map(|i| dsp::satd(a.add(i * 16 * sa), sa, b.add(i * 16 * sb), sb, w, 8)).sum::<u32>()
    }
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
    /// How hard to look, usually and where much is to be coded.
    pub efforts: [Effort; 2],
    /// What lost texture costs in bits: by the unit of `absolute`, and by step of a coefficient.
    pub psy: [f32; 2],
    /// What is so even that it is noise: a little, and only that.
    pub noise: [f32; 2],
    /// How much of the picture was drawn and not filmed.
    pub drawn: f32,
    /// How much the picture is noise all over: then that is texture, too.
    pub noisy: f32,
    /// How much more the errors of means count in smooth areas.
    pub means: f32,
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
    cost: f64,
    /// Levels that are not 0.
    count: u32,
}

pub struct Searcher<'a, P: Px> {
    pub shot: &'a Shot<'a, P>,
    /// That of the unit.
    pub(crate) effort: &'a Effort,
    /// The contexts where the search is.
    pub ctx: Contexts,
    pub code: Code,
    /// The quantiser of the unit before.
    pub last_qp: i32,
    /// The group whose quantiser has been sent.
    group: (usize, usize),
    pub(crate) q: Quant,
    /// The best unit so far by depth, and one that is tried.
    pub(crate) best: Vec<Option<Box<Cand<P>>>>,
    /// Whether the units around the present one were coded whole, by depth; the best rough cost.
    pub(crate) tried: [bool; 4],
    rough: f64,
    /// What is known of the unit, and the last question.
    pub(crate) known: [f32; guess::AFTER],
    asked: guess::Asked,
    work: Box<quant::Work>,
    trial: Option<Box<Cand<P>>>,
    pub(crate) prices: Prices,
    /// Predictions, and samples that are kept while others are tried.
    pub(crate) pred: [Buf<P>; 4],
    /// How much of the tree block is texture, by 16x16, and of the unit.
    texture: [f32; 16],
    grain: f32,
    /// How smooth the source is in the same way: there errors of means and steps at edges are seen.
    flats: [f32; 16],
    /// Where there are letters, lines and surfaces of one colour, by 16x16; and in the unit.
    drawn: [f32; 16],
    hard: f32,
    flat: f32,
    /// Added to all quantisers, to keep to a size.
    pub step: i32,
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
            effort: &shot.efforts[0],
            ctx: [0; CONTEXTS],
            code: Code::default(),
            last_qp: shot.slice_qp,
            step: 0,
            texture: [0.0; 16],
            grain: 0.0,
            flats: [0.0; 16],
            drawn: [0.0; 16],
            hard: 0.0,
            flat: 0.0,
            group: (usize::MAX, 0),
            q: Quant::default(),
            tried: [false; 4],
            rough: 0.0,
            known: [0.0; guess::AFTER],
            asked: guess::Asked::default(),
            work: quant::Work::new(),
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
        self.find_texture(x, y);
        self.find_flats(x, y);
        self.find_drawn(x, y);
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

    /// Looks for texture: what is busy everywhere, and not only along an edge.
    fn find_texture(&mut self, x: usize, y: usize) {
        let s = self.shot;
        self.texture = [0.0; 16];
        if s.psy == [0.0; 2] {
            return;
        }
        for (i, out) in self.texture.iter_mut().enumerate() {
            let (x, y) = (x + i % 4 * 16, y + i / 4 * 16);
            if x + 16 > s.t.width || y + 16 > s.t.height {
                continue;
            }
            // SAFETY: inside the picture.
            let rows: [&[P]; 16] = std::array::from_fn(|i| unsafe { s.src.planes[0].row(x, y + i, 16) });
            let busy = busy(&rows.map(|r| r.first_chunk().expect("16")));
            // the calmest four of them
            let mut low = [i32::MAX; 4];
            for v in busy {
                let mut v = v;
                for l in &mut low {
                    (*l, v) = ((*l).min(v), (*l).max(v));
                }
            }
            let all = busy.iter().sum::<i32>() as f32;
            // (noise of less than a step says nothing)
            let few = 256.0 * (1 << (s.t.depth - 8)) as f32;
            let calm = low.iter().sum::<i32>() as f32 * 4.0;
            if all > few {
                let even = calm / all;
                let noise = ((even - s.noise[0]) / (s.noise[1] - s.noise[0])).clamp(0.0, 1.0);
                *out = ((even - TEXTURE[0]) / (TEXTURE[1] - TEXTURE[0])).clamp(0.0, 1.0)
                    * (1.0 + (NOISY * s.noisy - 1.0) * noise);
            }
        }
    }

    /// Looks for smooth areas, by 16x16.
    fn find_flats(&mut self, x: usize, y: usize) {
        let s = self.shot;
        self.flats = [0.0; 16];
        if s.means == 0.0 {
            return;
        }
        for (i, out) in self.flats.iter_mut().enumerate() {
            let (x, y) = (x + i % 4 * 16, y + i / 4 * 16);
            if x + 16 > s.t.width || y + 16 > s.t.height {
                continue;
            }
            let (mut sum, mut squares) = (0i32, 0i64);
            for y in y..y + 16 {
                // SAFETY: inside the picture.
                for v in unsafe { s.src.planes[0].row(x, y, 16) } {
                    sum += v.get();
                    squares += (v.get() * v.get()) as i64;
                }
            }
            let variance =
                (squares as f32 - sum as f32 * sum as f32 / 256.0) / 256.0 / (1 << (2 * (s.t.depth - 8))) as f32;
            *out = ((SMOOTH[1] - variance) / (SMOOTH[1] - SMOOTH[0])).clamp(0.0, 1.0);
        }
    }

    /// Looks for what was drawn and not filmed, by 16x16: most samples are as their neighbours, and others quite
    /// different.
    fn find_drawn(&mut self, x: usize, y: usize) {
        let s = self.shot;
        self.drawn = [0.0; 16];
        if s.drawn == 0.0 {
            return;
        }
        for (i, out) in self.drawn.iter_mut().enumerate() {
            let (x, y) = (x + i % 4 * 16, y + i / 4 * 16);
            if x + 16 > s.t.width || y + 16 > s.t.height {
                continue;
            }
            // SAFETY: inside the picture, to which nobody writes.
            *out = unsafe { copies::hard(&s.src.planes[0], x, y, s.t.depth) } as u8 as f32;
        }
    }

    /// The errors of the means over 8x8 samples in bits, as far as they count on top of their share.
    unsafe fn means(&self, c: usize, a: (*const P, usize), b: (*const P, usize), w: usize, h: usize) -> f64 {
        let k = (self.shot.means * self.flat) as f64;
        if k == 0.0 || w < 8 || h < 8 {
            return 0.0;
        }
        let mut sum = 0i64;
        for y in (0..h).step_by(8) {
            for x in (0..w).step_by(8) {
                let mut d = 0i32;
                for r in y..y + 8 {
                    for i in x..x + 8 {
                        // SAFETY: by the caller.
                        d += unsafe { (*a.0.add(r * a.1 + i)).get() - (*b.0.add(r * b.1 + i)).get() };
                    }
                }
                sum += (d as i64) * (d as i64);
            }
        }
        k * sum as f64 / 64.0 * self.q.error[c]
    }

    /// How much of a unit is texture.
    fn grain_of(&self, x: usize, y: usize, log2: u32) -> f32 {
        self.share_of(&self.texture, x, y, log2)
    }

    /// The mean over a unit of what is known by 16x16.
    fn share_of(&self, of: &[f32; 16], x: usize, y: usize, log2: u32) -> f32 {
        let ctb = (1usize << self.shot.t.log2_ctb) - 1;
        let (x, y, n) = ((x & ctb) / 16, (y & ctb) / 16, 1usize << log2.saturating_sub(4));
        (0..n * n).map(|i| of[(y + i / n) * 4 + x + i % n]).sum::<f32>() / (n * n) as f32
    }

    fn quant(&self, x: usize, y: usize, log2: u32) -> Quant {
        let s = self.shot;
        // (a group has one quantiser)
        let n = 1 << log2.max(s.t.log2_qg);
        let wanted = s.wanted_qp(x & !(n - 1), y & !(n - 1), n) + self.step as f32;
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
            // (without loss, no error is small enough)
            (q.lambda[c], q.error[c]) = (l as f32, if s.t.lossless { 1e6 } else { 1.0 / l });
        }
        q.absolute = 1.0 / lambda.sqrt();
        q
    }

    fn tree(&mut self, x: usize, y: usize, log2: u32) -> f64 {
        let t = &self.shot.t;
        let n = 1usize << log2;
        let depth = t.log2_ctb - log2;
        let fits = x + n <= t.width && y + n <= t.height;
        let mut asked = None;
        let (start, mark, group, last_qp) = (self.ctx, self.code.mark(), self.group, self.last_qp);
        let open = fits && log2 > 3;
        let mut known = [0.0; guess::AFTER];
        let mut coded = fits;
        if open {
            self.q = self.quant(x, y, log2);
            known = self.known(x, y, log2);
            if t.inter {
                // (the effort of the last unit may be that of another tree block, which depends on the threads)
                let effort = &self.shot.efforts[(self.shot.efforts[0].heavy <= 0.0) as usize];
                coded = guess::TRACE || guess::ask(guess::WHOLE, log2, &known) > effort.worth[guess::WHOLE];
            }
        }
        self.tried[depth as usize] = coded;
        let whole = if coded { self.unit(x, y, log2) } else { f64::MAX };
        let split = open && !coded
            || open && self.worth(if t.inter { guess::SPLIT } else { guess::SPLIT_INTRA }, depth as usize);
        if split {
            asked = Some(self.asked.clone());
        }
        if log2 > 3 && !fits || split {
            let (deeper, _) = syntax::beside(self.shot.info, x, y, depth);
            let mut k = Counter::new(&start);
            if fits {
                k.bin(SPLIT_CU + deeper, true);
            }
            (self.ctx, self.group, self.last_qp) = (k.ctx, group, last_qp);
            let mut cost = bits_of(&k);
            let h = n / 2;
            for (dx, dy) in [(0, 0), (h, 0), (0, h), (h, h)] {
                if x + dx < t.width && y + dy < t.height && (cost < whole || guess::TRACE) {
                    cost += self.tree(x + dx, y + dy, log2 - 1);
                }
            }
            if let Some(f) = asked {
                if t.inter {
                    let asked = guess::Asked { kind: guess::WHOLE, log2, f: known, before: 0.0 };
                    guess::note(asked, cost, whole);
                }
                guess::note(f, whole, cost);
            }
            if cost < whole {
                return cost;
            }
            self.code.back(mark);
        }
        self.commit(depth as usize);
        whole
    }

    /// Is it worth trying to improve the best unit so far of a depth in this way?
    fn worth(&mut self, kind: usize, depth: usize) -> bool {
        let best = self.best[depth].as_ref().expect("a unit");
        let log2 = best.cu.log2 as u32;
        let mut f = self.known;
        self.learn(&mut f, best, self.rough);
        if guess::TRACE {
            self.asked = guess::Asked { kind, log2, f, before: best.cost };
        }
        // (the networks have learned from what was filmed)
        if kind >= guess::SPLIT && best.cost as f32 * self.hard > DEAR * (1 << (2 * log2)) as f32 {
            return true;
        }
        guess::ask(kind, log2, &f) > self.effort.worth[kind] * (1.0 - 0.5 * self.hard)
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
        s.info.costs.paint(x / 8, y / 8, n / 8, n / 8, (c.cost / (n * n) as f64) as f32);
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
        self.grain = self.grain_of(x, y, log2);
        self.flat = self.share_of(&self.flats, x, y, log2);
        self.hard = self.share_of(&self.drawn, x, y, log2);
        self.prices = Prices::new(&self.ctx);
        self.known = self.known(x, y, log2);
        self.effort = &s.efforts[0];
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
    pub(crate) fn source(&self, c: usize, x: usize, y: usize) -> (*const P, usize) {
        let p = &self.shot.src.planes[c];
        (p.at(x, y), p.stride)
    }

    /// What a bin costs at the start of the unit.
    #[inline(always)]
    fn price(&self, ctx: usize, v: bool) -> f64 {
        (costs()[(self.ctx[ctx] as usize * 2 + v as usize) & 255] >> 8) as f64 * (1.0 / BIT as f64)
    }

    /// The price of the flag that says whether there are levels.
    #[inline(always)]
    fn flag(&self, c: usize, depth: u32) -> [f64; 2] {
        let ctx = if c == 0 { CBF_LUMA + (depth == 0) as usize } else { syntax::cbf_chroma(depth) };
        [self.price(ctx, false), self.price(ctx, true)]
    }

    /// Chooses the levels for the difference of `src` and `pred`; they are in `self.levels`. `flag`: what
    /// it costs to say that there are none, or some. `special`: a block with the transform for intra.
    unsafe fn block(
        &mut self,
        c: usize,
        log2: u32,
        scan: usize,
        special: bool,
        src: (*const P, usize),
        pred: (*const P, usize),
        flag: [f64; 2],
    ) -> Coded {
        let t = &self.shot.t;
        if t.lossless {
            // SAFETY: by the caller.
            return unsafe { self.exact(c, log2, scan, src, pred, flag) };
        }
        let n = 1usize << log2;
        let depth = t.depth;
        let keep = if c == 0 { self.shot.psy[1] * self.grain } else { 0.0 };
        let b = Block {
            log2,
            chroma: c > 0,
            scan,
            qp: self.q.qp[c],
            depth,
            hide: t.sign_hiding,
            keep,
            mean: self.shot.means * self.flat,
        };
        // SAFETY (all): blocks of this size, by the caller.
        let alone = unsafe { dsp::sse(src.0, src.1, pred.0, pred.1, n, n) } as f64 * self.q.error[c];
        // SAFETY: as above.
        let zero = alone + unsafe { self.means(c, src, pred, n, n) };
        let mut best = Coded { some: false, plain: false, cost: zero + flag[0], count: 0 };
        // (a level costs more than that)
        if zero + flag[0] - flag[1] < 4.0 {
            return best;
        }
        unsafe { dsp::residual(src.0, src.1, pred.0, pred.1, self.residual.as_mut_ptr(), n, n, n) };
        if special {
            dsp::dst(&self.residual[..], n, &mut self.coeffs[..], depth);
        } else {
            dsp::dct(&self.residual[..], n, &mut self.coeffs[..], log2, depth);
        }
        let (count, cost) = quant::choose(
            &self.coeffs[..n * n],
            &mut self.levels[..n * n],
            &b,
            &self.prices,
            self.q.lambda[c],
            &mut self.work,
        );
        // (the rows of the transforms are not quite of one length. What the levels take away is measured in
        // coefficients, so what there was has to be as well, where a part in a thousand of it is many bits)
        let there = if alone > 64.0 {
            let sum = dsp::sse_i16(&self.coeffs[..n * n], &NOTHING[..n * n]);
            zero - alone + sum as f64 * b.energy() as f64 * self.q.error[c]
        } else {
            zero
        };
        let cost = there + flag[1] + cost as f64;
        if count > 0 && cost < best.cost {
            best = Coded { some: true, plain: false, cost, count };
        }
        if t.transform_skip && log2 == 2 && (self.effort.plain || self.sparse(&b)) {
            let up = 13 - depth;
            for i in 0..16 {
                self.coeffs[i] = self.residual[i] << up;
            }
            let (count, cost) = quant::choose(
                &self.coeffs[..16],
                &mut self.other[..16],
                &b,
                &self.prices,
                self.q.lambda[c],
                &mut self.work,
            );
            let cost = zero + flag[1] + cost as f64;
            if count > 0 && cost < best.cost {
                best = Coded { some: true, plain: true, cost, count };
                self.levels[..16].copy_from_slice(&self.other[..16]);
            }
        }
        best
    }

    /// Are there fewer differences in a block of 4x4 than its transform has levels? Then it is likely to be
    /// letters or lines, which cost less without a transform.
    #[inline(always)]
    fn sparse(&self, b: &Block) -> bool {
        // (what would be a level, rounded as [`quant::choose`] does)
        let least = (b.step() * 0.5) as i32 >> (13 - b.depth);
        let here: u32 = self.residual[..16].iter().map(|r| ((*r as i32).abs() > least) as u32).sum();
        let least = (b.step() * 0.5) as i32;
        let there: u32 = self.coeffs[..16].iter().map(|r| ((*r as i32).abs() > least) as u32).sum();
        here > 0 && here <= there + 1
    }

    /// [`Searcher::block`] without loss: the levels are the differences themselves.
    unsafe fn exact(
        &mut self,
        c: usize,
        log2: u32,
        scan: usize,
        src: (*const P, usize),
        pred: (*const P, usize),
        flag: [f64; 2],
    ) -> Coded {
        let n = 1usize << log2;
        // SAFETY: blocks of this size, by the caller.
        unsafe { dsp::residual(src.0, src.1, pred.0, pred.1, self.levels.as_mut_ptr(), n, n, n) };
        let levels = &self.levels[..n * n];
        let count = levels.iter().map(|l| (*l != 0) as u32).sum();
        if count == 0 {
            return Coded { some: false, plain: false, cost: flag[0], count };
        }
        let mut k = Counter::new(&self.ctx);
        syntax::residual(&mut k, levels, log2, c > 0, scan, None, false);
        Coded { some: true, plain: false, cost: flag[1] + bits_of(&k), count }
    }

    /// Adds what levels say to a prediction that is in place.
    unsafe fn rebuild(&mut self, c: usize, log2: u32, special: bool, plain: bool, levels: &[i16], to: (*mut P, usize)) {
        let (size, depth) = (1usize << (2 * log2), self.shot.t.depth);
        if self.shot.t.lossless {
            for (y, row) in levels[..size].chunks_exact(1 << log2).enumerate() {
                // SAFETY: by the caller.
                let to = unsafe { std::slice::from_raw_parts_mut(to.0.add(y * to.1), 1 << log2) };
                to.iter_mut().zip(row).for_each(|(to, l)| *to = P::new(to.get() + *l as i32));
            }
            return;
        }
        let reach = reach(&levels[..size], 1 << log2);
        dsp::dequantise(&levels[..size], &mut self.coeffs[..size], self.q.qp[c], log2, depth);
        let kind = match (plain, special) {
            (true, _) => Transform::Skip,
            (_, true) => Transform::Dst,
            _ => Transform::Dct,
        };
        // SAFETY: by the caller.
        unsafe { dsp::undo_add(to.0, to.1, &mut self.coeffs, Residual { log2, kind, reach }, depth) };
    }

    /// Decides a node of the transform tree of an inter unit at (`x`, `y`) in it, which `pred` predicts.
    /// Appends nodes and levels to `c`; returns the cost, and where chroma has levels.
    fn inter_node(
        &mut self,
        c: &mut Cand<P>,
        pred: &mut Buf<P>,
        x: usize,
        y: usize,
        log2: u32,
        depth: u32,
        limit: f64,
        divide: bool,
    ) -> (f64, u8) {
        let s = self.shot;
        let t = &s.t;
        let (cx, cy) = (c.cu.x as usize + x, c.cu.y as usize + y);
        let at = c.nodes.len();
        c.nodes.push(Node::default());
        let must = syntax::must_split(t, &c.cu, log2, depth);
        let may = syntax::may_split(t, &c.cu, log2, depth);
        let split_flag = if must || !may {
            [0.0; 2]
        } else {
            [false, true].map(|v| self.price(SPLIT_TRANSFORM + 5 - log2 as usize, v))
        };
        let mut node = Node::default();
        let (mut luma, mut some, mut count) = (0.0, false, 0);
        if !must {
            let (source, flag) = (self.source(0, cx, cy), self.flag(0, depth));
            // SAFETY: blocks inside the picture and the buffers.
            let b = unsafe { self.block(0, log2, 0, false, source, (pred.at(0, x, y) as *const P, STRIDE), flag) };
            if b.some {
                (node.cbf, node.plain, node.at[0]) = (1, b.plain as u8, c.levels.len() as u32);
                c.levels.extend_from_slice(&self.levels[..1 << (2 * log2)]);
            }
            (luma, some, count) = (b.cost, b.some, b.count);
            if depth == 0 && luma > limit * self.effort.lost[0] && !guess::TRACE {
                return (f64::MAX, 0);
            }
        }
        let mut chroma = 0.0;
        // (a block of 8x8 that is split still has its chroma whole, but for 4:4:4)
        let whole_chroma = log2 == 3 && t.format != 3;
        let blocks = if !must || whole_chroma { syntax::chroma_blocks(t.format, log2) } else { None };
        if let Some((log2, count)) = blocks {
            let (sx, sy) = s.sub(1);
            for (p, i) in (1..3).flat_map(|p| (0..count).map(move |i| (p, i))) {
                let (down, bit) = (i << log2, p + 2 * i);
                let (source, flag) = (self.source(p, cx >> sx, (cy >> sy) + down), self.flag(p, depth));
                let from = (pred.at(p, x >> sx, (y >> sy) + down) as *const P, STRIDE);
                // SAFETY: as above.
                let b = unsafe { self.block(p, log2, 0, false, source, from, flag) };
                if b.some {
                    node.cbf |= 1 << bit;
                    node.plain |= (b.plain as u8) << bit;
                    node.at[bit] = c.levels.len() as u32;
                    c.levels.extend_from_slice(&self.levels[..1 << (2 * log2)]);
                }
                chroma += b.cost;
            }
        }
        let whole = if must { f64::MAX } else { luma + chroma + split_flag[0] };
        let again = divide;
        let mut divide = divide && may && some && log2 > 2;
        let h = 1usize << (log2 - 1);
        let mut asked = None;
        if divide && !must {
            let (src, stride) = self.source(0, cx, cy);
            let zero = [(0, 0), (h, 0), (0, h), (h, h)].map(|(dx, dy)| {
                // SAFETY: as above.
                let sse =
                    unsafe { dsp::sse(src.add(dy * stride + dx), stride, pred.at(0, x + dx, y + dy), STRIDE, h, h) };
                sse as f64 * self.q.error[0]
            });
            let f = self.of_block(c, whole, zero, count, log2);
            divide = guess::ask(guess::DIVIDE, log2, &f) > self.effort.worth[guess::DIVIDE];
            asked = Some(guess::Asked { kind: guess::DIVIDE, log2, f, before: whole });
        }
        if must || divide {
            let most = if guess::TRACE { f64::MAX } else { whole.min(limit) };
            let mut cost = split_flag[1] + if whole_chroma { chroma } else { 0.0 };
            let mut cbf = 0;
            for i in 0..4 {
                let (x, y) = (x + (i & 1) * h, y + (i >> 1) * h);
                let (j, f) = self.inter_node(c, pred, x, y, log2 - 1, depth + 1, most - cost, again);
                cost += j;
                cbf |= f;
                if cost >= most {
                    break;
                }
            }
            if whole_chroma {
                cbf = fold(node.cbf);
            } else if s.planes() > 1 {
                cost += (1..3).map(|p| self.flag(p, depth)[(cbf >> p & 1) as usize]).sum::<f64>();
            }
            if let Some(a) = asked {
                guess::note(a, 0.0, cost);
            }
            if cost < whole {
                // (the levels of the whole block stay behind unused)
                let parent = &mut c.nodes[at];
                *parent = Node { split: true, cbf, ..Node::default() };
                if whole_chroma {
                    (parent.cbf, parent.plain, parent.at) = (node.cbf & !1, node.plain & !1, node.at);
                }
                return (cost, cbf);
            }
            c.nodes.truncate(at + 1);
        }
        c.nodes[at] = node;
        (whole, fold(node.cbf))
    }

    /// Adds the residual of an inter unit to its samples in `c.rec`, from node `at` on.
    fn add_residual(&mut self, c: &mut Cand<P>, at: &mut usize, x: usize, y: usize, log2: u32) {
        let node = c.nodes[*at];
        *at += 1;
        let format = self.shot.t.format;
        for bit in 0..5 {
            if node.cbf >> bit & 1 != 0 && (!node.split || bit > 0 && log2 == 3 && format != 3) {
                let (p, lower) = if bit > 2 { (bit - 2, 1) } else { (bit, 0) };
                let (sx, sy) = self.shot.sub(p);
                let log2 = log2 - sx;
                let to = (c.rec.at(p, x >> sx, (y >> sy) + (lower << log2)), STRIDE);
                // SAFETY: inside the buffer.
                unsafe {
                    let levels = &c.levels[node.at[bit] as usize..];
                    self.rebuild(p, log2, false, node.plain >> bit & 1 != 0, levels, to)
                };
            }
        }
        if node.split {
            let h = 1usize << (log2 - 1);
            for i in 0..4 {
                self.add_residual(c, at, x + (i & 1) * h, y + (i >> 1) * h, log2 - 1);
            }
        }
    }
}

/// The differences of neighbours inside each of the blocks of 4x4 of one of 16x16.
fn busy<P: Px>(rows: &[&[P; 16]; 16]) -> [i32; 16] {
    dsp::wider!(busy_any::<P>(rows: &[&[P; 16]; 16]) -> [i32; 16])
}

#[inline(always)]
fn busy_any<P: Px>(rows: &[&[P; 16]; 16]) -> [i32; 16] {
    let mut v = [[0i16; 16]; 16];
    for (v, r) in v.iter_mut().zip(rows) {
        for (v, r) in v.iter_mut().zip(*r) {
            *v = r.get() as i16;
        }
    }
    let mut busy = [0i32; 16];
    for (i, busy) in busy.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        // (four differences of two neighbours with 12 bits fit)
        let mut sum = [0i16; 16];
        for r in 0..4 {
            let (row, down) = (&v[i * 4 + r], &v[i * 4 + if r < 3 { r + 1 } else { 2 }]);
            for k in 0..16 {
                // (the last has its neighbour on the left)
                let right = row[if k % 4 < 3 { k + 1 } else { k - 1 }];
                sum[k] += (row[k] - right).abs() + (row[k] - down[k]).abs();
            }
        }
        for (busy, s) in busy.iter_mut().zip(sum.as_chunks::<4>().0) {
            *busy = s.iter().map(|s| *s as u16 as i32).sum();
        }
    }
    busy
}

/// Which chroma planes have levels, of the flags of a node.
fn fold(cbf: u8) -> u8 {
    (cbf | cbf >> 2) & 6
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

    /// What it costs that there is less to see in a unit than there was, or more.
    fn texture_lost(&self, rec: &mut Buf<P>, x: usize, y: usize, n: usize) -> f64 {
        self.psy_lost(rec, x, y, n) + self.steps(rec, x, y, n)
    }

    /// What is seen of errors in smooth areas.
    fn steps(&self, rec: &mut Buf<P>, x: usize, y: usize, n: usize) -> f64 {
        if self.flat == 0.0 {
            return 0.0;
        }
        let mut bits = 0.0;
        for c in 0..self.shot.planes() {
            let (sx, sy) = self.shot.sub(c);
            // SAFETY: a unit inside the picture.
            bits +=
                unsafe { self.means(c, self.source(c, x >> sx, y >> sy), (rec.at(c, 0, 0), STRIDE), n >> sx, n >> sy) };
        }
        bits
    }

    fn psy_lost(&self, rec: &mut Buf<P>, x: usize, y: usize, n: usize) -> f64 {
        let psy = (self.shot.psy[0] * self.grain) as f64;
        if psy == 0.0 {
            return 0.0;
        }
        let (src, stride) = self.source(0, x, y);
        // SAFETY: a unit inside the picture.
        psy * self.q.absolute * unsafe { dsp::psy(src, stride, rec.at(0, 0, 0), STRIDE, n, n) } as f64
    }

    /// Codes an inter unit, whose prediction is in `self.pred[p]`, with its residual.
    /// `divide`: blocks are tried in quarters. Returns whether it has any.
    fn with_residual(&mut self, cu: Cu, p: usize, depth: usize, divide: bool) -> bool {
        let limit = self.best[depth].as_ref().expect("a unit").cost;
        let mut c = self.take_trial(cu);
        let mut pred = std::mem::replace(&mut self.pred[p], Buf::nothing());
        let (cost, chroma) = self.inter_node(&mut c, &mut pred, 0, 0, cu.log2 as u32, 0, limit, divide);
        let coded = chroma != 0 || c.nodes.iter().any(|n| n.cbf & 1 != 0 && !n.split);
        c.cu.coded = coded;
        let merged = cu.part == Part::Whole && cu.pu[0].merge != NO_MERGE;
        // (merged without a residual is skipped)
        if cost < limit && (coded || !merged) {
            let (x, y, n) = (cu.x as usize, cu.y as usize, cu.size());
            self.take_prediction(&mut c, &mut pred, n);
            if coded {
                self.add_residual(&mut c, &mut 0, 0, 0, cu.log2 as u32);
            } else {
                c.nodes.clear();
            }
            c.error = self.error_of(&mut c.rec, x, y, n) + self.texture_lost(&mut c.rec, x, y, n);
            self.compare(depth, c);
        } else {
            self.trial = Some(c);
        }
        self.pred[p] = pred;
        coded
    }

    fn take_prediction(&self, c: &mut Cand<P>, pred: &mut Buf<P>, n: usize) {
        for i in 0..self.shot.planes() {
            let (sx, sy) = self.shot.sub(i);
            // SAFETY: inside the buffers.
            unsafe { dsp::copy(pred.at(i, 0, 0), STRIDE, c.rec.at(i, 0, 0), STRIDE, n >> sx, n >> sy) };
        }
    }

    /// An inter unit without a residual.
    fn without_residual(&mut self, mut cu: Cu, p: usize, depth: usize) -> bool {
        cu.skip = cu.part == Part::Whole && cu.pu[0].merge != NO_MERGE;
        let mut c = self.take_trial(cu);
        let (x, y, n) = (cu.x as usize, cu.y as usize, cu.size());
        let mut pred = std::mem::replace(&mut self.pred[p], Buf::nothing());
        c.error = self.error_of(&mut pred, x, y, n) + self.texture_lost(&mut pred, x, y, n);
        self.take_prediction(&mut c, &mut pred, n);
        self.pred[p] = pred;
        self.compare(depth, c)
    }

    fn inter_unit(&mut self, x: usize, y: usize, log2: u32) {
        let s = self.shot;
        let effort = self.effort;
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
        self.rough = ranked[0].0;
        // what is still to be coded, by rough cost
        let mut list = [(f64::MAX, cu); 8];
        let mut count = 0;
        for (cost, index) in ranked.iter().take(effort.merges) {
            if *cost == f64::MAX || *cost > ranked[0].0 * effort.near {
                break;
            }
            let mut cu = cu;
            (cu.pu[0].merge, cu.pu[0].motion) = (*index as u8, merge[*index]);
            // (the first one stays there)
            let place = if count == 0 { 0 } else { 2 };
            self.predict(&merge[*index], &whole, place, true, true);
            self.without_residual(cu, place, depth);
            list[count] = (*cost, cu);
            count += 1;
        }
        let done = count.min(1);
        if count > 0 && self.cost(depth) > self.effort.heavy * (n * n) as f64 {
            self.effort = &s.efforts[1];
        }
        let effort = self.effort;
        // (here the unit is merged and has no residual)
        let sure = self.cost(depth) > effort.sure * (n * n) as f64;
        if count > 0 && !self.worth(guess::CODED, depth) && !sure {
            return;
        }
        let first = self.asked.clone();
        if count > 0 {
            self.with_residual(list[0].1, 0, depth, !effort.divide_best);
        }
        let far = self.cost(depth) > effort.sure * (n * n) as f64;
        if count == 0 || self.worth(guess::MOTION, depth) || far {
            let asked = self.asked.clone();
            let (pu, cost) = self.find_motion(&whole, depth, &merge);
            self.rough = self.rough.min(cost);
            if !ranked.iter().take(effort.merges).any(|(c, i)| *c < f64::MAX && merge[*i] == pu.motion) {
                (list[count].0, list[count].1.pu[0]) = (cost, pu);
                count += 1;
            }
            self.try_nearest(&mut list[done..count], depth);
            guess::note(asked, 0.0, self.cost(depth));
            if log2 >= effort.halves && self.worth(guess::PARTS, depth) {
                let asked = self.asked.clone();
                self.parts(cu, depth);
                guess::note(asked, 0.0, self.cost(depth));
            }
        }
        guess::note(first, 0.0, self.cost(depth));
        let best = self.best[depth].as_ref().expect("a unit").cu;
        if effort.divide_best && best.coded && log2 < 6 && s.t.depth_inter > 0 {
            self.try_inter(best, depth, true);
        }
        if self.worth(guess::INTRA, depth) {
            let asked = self.asked.clone();
            self.intra_unit(x, y, log2, self.rough * effort.intra_inter);
            guess::note(asked, 0.0, self.cost(depth));
        }
    }

    /// What the best unit so far of a depth costs.
    fn cost(&self, depth: usize) -> f64 {
        self.best[depth].as_ref().expect("a unit").cost
    }

    /// Codes the units whose rough costs are near the best.
    fn try_nearest(&mut self, list: &mut [(f64, Cu)], depth: usize) {
        let effort = self.effort;
        list.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("numbers"));
        for (cost, cu) in list.iter().take(effort.tries) {
            if *cost > self.rough * effort.near {
                break;
            }
            self.try_inter(*cu, depth, !effort.divide_best);
        }
    }

    /// Tries a unit in two parts.
    fn parts(&mut self, cu: Cu, depth: usize) {
        let effort = self.effort;
        let log2 = cu.log2 as u32;
        let mut list = [(f64::MAX, cu); 4];
        let mut count = 0;
        let mut best = (self.rough * effort.parts, Part::Whole);
        for part in [Part::Rows, Part::Columns] {
            let (cost, cu) = self.divided(cu, part, depth, best.0);
            if cost < best.0 {
                best = (cost, part);
                list[count] = (cost, cu);
                count += 1;
            }
        }
        if log2 >= effort.quarters && self.shot.t.amp && log2 > 3 {
            let more: &[Part] = match best.1 {
                Part::Rows => &[Part::RowsUp, Part::RowsDown],
                Part::Columns => &[Part::ColumnsLeft, Part::ColumnsRight],
                _ => &[],
            };
            for part in more {
                let (cost, cu) = self.divided(cu, *part, depth, best.0);
                if cost < best.0 {
                    best.0 = cost;
                    list[count] = (cost, cu);
                    count += 1;
                }
            }
        }
        self.rough = self.rough.min(best.0);
        self.try_nearest(&mut list[..count], depth);
    }

    /// Merge candidates by their rough cost.
    fn rank_merges(&mut self, merge: &[Motion; 5], pb: &Pb) -> [(f64, usize); 5] {
        let s = self.shot;
        let mut ranked = [(f64::MAX, 0); 5];
        for i in 0..s.t.max_merge {
            if merge[..i].contains(&merge[i]) || !self.within(&merge[i], pb) {
                continue;
            }
            let cost = self.rough_of(&merge[i], pb) + (i + 1).min(s.t.max_merge - 1) as f64;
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

    /// What the motion of a block costs, about: from the planes of halves, without the exact filters.
    pub(crate) fn rough_of(&mut self, m: &Motion, pb: &Pb) -> f64 {
        let s = self.shot;
        let refs = [0, 1].map(|l| (m.refs[l] >= 0).then(|| &s.refs[l][m.refs[l] as usize]));
        if refs.iter().flatten().any(|r| r.weight.is_some()) {
            self.predict(m, pb, 1, true, false);
            return self.rough(pb, 1);
        }
        let (w, h) = (pb.w as usize, pb.h as usize);
        let (src, stride) = self.source(0, pb.x as usize, pb.y as usize);
        let mut at = [(std::ptr::null(), 0); 2];
        let mut n = 0;
        // SAFETY: vectors are `within` the picture and its border; buffers for the largest block.
        unsafe {
            for l in 0..2 {
                if let Some(r) = refs[l] {
                    let to = self.pred[1].at(n, 0, 0);
                    at[n] = between(r, pb.x * 4 + m.mv[l].x as i32, pb.y * 4 + m.mv[l].y as i32, w, h, to);
                    n += 1;
                }
            }
            if n == 2 {
                let to = self.pred[1].at(2, 0, 0);
                dsp::mean(at[0].0, at[0].1, at[1].0, at[1].1, to, STRIDE, w, h);
                at[0] = (to, STRIDE);
            }
            rough_satd(src, stride, at[0].0, at[0].1, w, h, self.effort.stripes) as f64 * self.q.absolute
        }
    }

    /// The best motion for a unit in two parts, if its rough cost is below `limit`.
    fn divided(&mut self, mut cu: Cu, part: Part, depth: usize, limit: f64) -> (f64, Cu) {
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
            cu.pu[i] = pu;
            if sum >= limit {
                break;
            }
            s.info.motion.paint(pb.x as usize / 4, pb.y as usize / 4, w / 4, h / 4, pu.motion);
        }
        (sum, cu)
    }

    /// Predicts a unit into `self.pred[0]` and codes it with its residual.
    fn try_inter(&mut self, cu: Cu, depth: usize, divide: bool) -> bool {
        let n = cu.size();
        let (units, count) = cu.part.units(n);
        for (i, (dx, dy, w, h)) in units.into_iter().enumerate().take(count) {
            let pb = Pb {
                cx: cu.x as i32,
                cy: cu.y as i32,
                cs: n as i32,
                x: cu.x as i32 + dx as i32,
                y: cu.y as i32 + dy as i32,
                w: w as i32,
                h: h as i32,
                second: i == 1,
                part: cu.part,
            };
            self.predict(&cu.pu[i].motion, &pb, 0, true, true);
        }
        self.with_residual(cu, 0, depth, divide)
    }

    /// Do the vectors lead to samples that there are?
    #[inline(always)]
    pub(crate) fn within(&self, m: &Motion, pb: &Pb) -> bool {
        let t = &self.shot.t;
        let ok = |mv: Mv| {
            let (x, y) = (pb.x + (mv.x as i32 >> 2), pb.y + (mv.y as i32 >> 2));
            (mv.y as i32) <= 4 * crate::frame::DOWN
                && x >= -REACH
                && y >= -REACH
                && x + pb.w <= t.width as i32 + REACH
                && y + pb.h <= t.height as i32 + REACH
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

/// The `N` modes from `first` on that cost least, the best first.
#[inline(always)]
fn lowest<const N: usize>(costs: &[f64; 35], first: usize) -> [u8; N] {
    let mut best = [(f64::MAX, first as u8); N];
    for (m, c) in costs.iter().enumerate().skip(first) {
        if *c < best[N - 1].0 {
            let mut i = N - 1;
            while i > 0 && *c < best[i - 1].0 {
                best[i] = best[i - 1];
                i -= 1;
            }
            best[i] = (*c, m as u8);
        }
    }
    best.map(|b| b.1)
}

/// Table 8-3: modes for chroma samples that are twice as wide as high.
const MODE_422: [u8; 35] = [
    0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23, 23, 24, 24, 25, 25, 26, 27, 27, 28, 28,
    29, 29, 30, 31,
];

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
            let mut next = 0u64;
            for m in lowest::<2>(&costs, 2) {
                for d in [-step, step] {
                    let m = m as i32 + d;
                    if (2..35).contains(&m) && seen >> m & 1 == 0 {
                        next |= 1 << m;
                    }
                }
            }
            look(next, &mut costs);
            seen |= next;
        }
        let mut best = lowest::<8>(&costs, 0);
        let least = costs[best[0] as usize];
        for i in count..8 {
            best[i] = best[count - 1];
        }
        (best, least)
    }

    /// Codes a luma block of an intra unit with its tree and returns the cost. Samples go to the picture;
    /// not if only the cost is asked for (`divide` and `keep` are false).
    fn intra_node(
        &mut self,
        c: &mut Cand<P>,
        x: usize,
        y: usize,
        log2: u32,
        depth: u32,
        mode: u8,
        divide: bool,
        keep: bool,
    ) -> f64 {
        let s = self.shot;
        let t = &s.t;
        let at = c.nodes.len();
        c.nodes.push(Node::default());
        let must = syntax::must_split(t, &c.cu, log2, depth);
        let may = syntax::may_split(t, &c.cu, log2, depth);
        let split_flag = if must || !may {
            [0.0; 2]
        } else {
            [false, true].map(|v| self.price(SPLIT_TRANSFORM + 5 - log2 as usize, v))
        };
        let n = 1usize << log2;
        let plane = &s.rec.planes[0];
        let to = (plane.at(x, y), plane.stride);
        let mut node = Node::default();
        let mut whole = f64::MAX;
        if !must {
            let mut e = self.around(0, x, y, log2);
            e.smooth(log2, mode, t.strong_smoothing, t.depth);
            let (source, flag) = (self.source(0, x, y), self.flag(0, depth));
            let pred = self.pred[3].at(0, 0, 0);
            let scan = syntax::scan_of(mode, log2, false);
            // SAFETY: blocks inside the picture and the buffers.
            let b = unsafe {
                dsp::intra(pred, STRIDE, &e, log2, mode, n < 32, t.depth);
                self.block(0, log2, scan, log2 == 2, source, (pred, STRIDE), flag)
            };
            if b.some {
                (node.cbf, node.plain, node.at[0]) = (1, b.plain as u8, c.levels.len() as u32);
                c.levels.extend_from_slice(&self.levels[..n * n]);
            }
            whole = b.cost + split_flag[0];
            if keep || divide {
                // SAFETY: as above.
                unsafe { self.put(0, 0, log2, log2 == 2, &node, c, (pred, STRIDE), to) };
            }
        }
        if must || divide && may && node.cbf != 0 {
            let kept = self.kept[depth as usize].at(0, 0, 0);
            if !must {
                // SAFETY: inside the picture and the buffer.
                unsafe { dsp::copy(to.0, to.1, kept, STRIDE, n, n) };
            }
            let h = n / 2;
            let mut cost = split_flag[1];
            for i in 0..4 {
                let (x, y) = (x + (i & 1) * h, y + (i >> 1) * h);
                cost += self.intra_node(c, x, y, log2 - 1, depth + 1, mode, divide, true);
                if cost >= whole {
                    break;
                }
            }
            if cost < whole {
                c.nodes[at].split = true;
                return cost;
            }
            c.nodes.truncate(at + 1);
            // SAFETY: as above.
            unsafe { dsp::copy(kept, STRIDE, to.0, to.1, n, n) };
        }
        c.nodes[at] = node;
        whole
    }

    /// Writes a block of an intra unit into the picture: the prediction and what its levels add.
    unsafe fn put(
        &mut self,
        p: usize,
        bit: usize,
        log2: u32,
        special: bool,
        node: &Node,
        c: &Cand<P>,
        pred: (*const P, usize),
        to: (*mut P, usize),
    ) {
        // SAFETY: by the caller.
        unsafe {
            dsp::copy(pred.0, pred.1, to.0, to.1, 1 << log2, 1 << log2);
            if node.cbf >> bit & 1 != 0 {
                self.rebuild(p, log2, special, node.plain >> bit & 1 != 0, &c.levels[node.at[bit] as usize..], to);
            }
        }
    }

    /// Codes both chroma planes of an intra unit whose luma tree is there. Returns the cost, and which
    /// planes have levels. `keep`: the samples go to the picture, as they do where blocks are divided.
    fn intra_chroma(
        &mut self,
        c: &mut Cand<P>,
        at: &mut usize,
        x: usize,
        y: usize,
        log2: u32,
        depth: u32,
        modes: [u8; 4],
        keep: bool,
    ) -> (f64, u8) {
        let s = self.shot;
        let node = *at;
        *at += 1;
        let mut cost = 0.0;
        let mut cbf = 0;
        if c.nodes[node].split && (log2 > 3 || s.t.format == 3) {
            let h = 1usize << (log2 - 1);
            for i in 0..4 {
                let (x, y) = (x + (i & 1) * h, y + (i >> 1) * h);
                let modes = if depth == 0 { [modes[i]; 4] } else { modes };
                let (j, f) = self.intra_chroma(c, at, x, y, log2 - 1, depth + 1, modes, true);
                cost += j;
                cbf |= f;
            }
            cost += (1..3).map(|p| self.flag(p, depth)[(cbf >> p & 1) as usize]).sum::<f64>();
            c.nodes[node].cbf = c.nodes[node].cbf & 1 | cbf;
            return (cost, cbf);
        }
        if c.nodes[node].split {
            *at += 4;
        }
        let (log2, count) = syntax::chroma_blocks(s.t.format, log2).expect("a block with chroma");
        let (mode, (sx, sy)) = (modes[0], s.sub(1));
        let scan = syntax::scan_of_chroma(mode, log2, s.t.format);
        let n = &mut c.nodes[node];
        (n.cbf, n.plain) = (n.cbf & 1, n.plain & 1);
        for (p, i) in (1..3).flat_map(|p| (0..count).map(move |i| (p, i))) {
            let (down, bit) = (i << log2, p + 2 * i);
            let mut e = self.around(p, x, y + (down << sy), log2);
            if s.t.format == 3 {
                e.smooth(log2, mode, false, s.t.depth);
            }
            let plane = &s.rec.planes[p];
            let to = (plane.at(x >> sx, (y >> sy) + down), plane.stride);
            let (source, flag) = (self.source(p, x >> sx, (y >> sy) + down), self.flag(p, depth));
            let pred = self.pred[3].at(p, 0, 0);
            // SAFETY: blocks inside the picture and the buffers.
            let b = unsafe {
                dsp::intra(pred, STRIDE, &e, log2, mode, false, s.t.depth);
                self.block(p, log2, scan, false, source, (pred, STRIDE), flag)
            };
            let n = &mut c.nodes[node];
            if b.some {
                cbf |= 1 << p;
                n.cbf |= 1 << bit;
                n.plain |= (b.plain as u8) << bit;
                n.at[bit] = c.levels.len() as u32;
                c.levels.extend_from_slice(&self.levels[..1 << (2 * log2)]);
            }
            // (the lower block of two is predicted from the upper one)
            if keep || count > 1 {
                let n = *n;
                // SAFETY: as above.
                unsafe { self.put(p, bit, log2, false, &n, c, (pred, STRIDE), to) };
            }
            cost += b.cost;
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
        let count = self.effort.intra[size as usize - 2].min(8);
        let large = if log2 > 5 { 4.0 } else { 1.0 };
        let (modes, rough) = self.rank_modes(x, y, size, &likely, count);
        if limit == f64::MAX {
            self.rough = rough * large;
        }
        // (only a quarter of the largest units was looked at)
        if rough * large >= limit {
            return;
        }
        let mode_bits = |m: u8| if sent_mode(m, &likely) < 3 { 2.0 } else { 6.0 };
        let mut c = self.take_trial(cu);
        let mut best = (f64::MAX, modes[0]);
        let most = if guess::TRACE { f64::MAX } else { self.cost(depth) * self.effort.lost[1] };
        if count > 1 {
            for m in &modes[..count] {
                c.restart(cu);
                let cost = self.intra_node(&mut c, x, y, log2, 0, *m, false, false) + mode_bits(*m);
                if cost < best.0 {
                    best = (cost, *m);
                }
                if best.0 > most {
                    break;
                }
            }
        }
        if best.0 < f64::MAX && best.0 > most {
            self.trial = Some(c);
            return;
        }
        c.restart(cu);
        c.cu.luma = [best.1; 4];
        c.cu.sent = [sent_mode(best.1, &likely); 4];
        let cost = self.intra_node(&mut c, x, y, log2, 0, best.1, true, true);
        let near = guess::TRACE || cost < self.cost(depth) * self.effort.quarters_near;
        self.finish_intra(c, cost, depth);
        if log2 == 3 && self.effort.intra_quarters && near {
            self.intra_quarters(cu, depth);
        }
    }

    /// Chroma of an intra unit, and the comparison with the best one. `luma`: the cost so far.
    fn finish_intra(&mut self, mut c: Box<Cand<P>>, luma: f64, depth: usize) {
        let s = self.shot;
        if luma >= self.best[depth].as_ref().expect("a unit").cost {
            self.trial = Some(c);
            return;
        }
        let (x, y, n) = (c.cu.x as usize, c.cu.y as usize, c.cu.size());
        let log2 = c.cu.log2 as u32;
        if s.planes() > 1 {
            let format = s.t.format;
            // (only with 4:4:4 the quarters have chroma modes of their own)
            let luma = if format == 3 { c.cu.luma } else { [c.cu.luma[0]; 4] };
            let modes_of = |i: u8| {
                luma.map(|luma| {
                    let m = match i {
                        4 => luma,
                        i => match [0, 26, 10, 1][i as usize] {
                            m if m == luma => 34,
                            m => m,
                        },
                    };
                    if format == 2 {
                        MODE_422[m as usize]
                    } else {
                        m
                    }
                })
            };
            let (sx, sy) = s.sub(1);
            let sent = if format == 3 && c.cu.part == Part::Quarters { 4.0 } else { 1.0 };
            // the modes by their rough costs
            let size = (log2 - sx).min(5);
            let count = self.effort.chroma.clamp(1, 5);
            let mut ranked: [(f64, u8); 5] = std::array::from_fn(|i| (0.0, i as u8));
            if count < 5 {
                let e = [1, 2].map(|p| self.around(p, x, y, size));
                for i in 0..5u8 {
                    let mut sum = 0;
                    for p in 1..3 {
                        let (src, stride) = self.source(p, x >> sx, y >> sy);
                        let pred = self.pred[3].at(p, 0, 0);
                        // SAFETY: a block inside the picture.
                        unsafe {
                            dsp::intra(pred, STRIDE, &e[p - 1], size, modes_of(i)[0], false, s.t.depth);
                            sum += dsp::satd(src, stride, pred, STRIDE, 1 << size, 1 << size);
                        }
                    }
                    let bits = sent * if i == 4 { 0.5 } else { 3.0 };
                    ranked[i as usize] = (sum as f64 * self.q.absolute + bits, i);
                }
                ranked.sort_by(|a, b| a.partial_cmp(b).expect("numbers"));
            }
            let levels = c.levels.len();
            let mut best = (f64::MAX, ranked[0].1);
            for (_, i) in &ranked[..if count == 1 { 0 } else { count }] {
                c.levels.truncate(levels);
                let bits = sent * (self.price(INTRA_CHROMA, *i != 4) + if *i != 4 { 2.0 } else { 0.0 });
                let cost = bits + self.intra_chroma(&mut c, &mut 0, x, y, log2, 0, modes_of(*i), false).0;
                if cost < best.0 {
                    best = (cost, *i);
                }
            }
            c.levels.truncate(levels);
            self.intra_chroma(&mut c, &mut 0, x, y, log2, 0, modes_of(best.1), true);
            (c.cu.chroma, c.cu.chroma_sent) = (modes_of(best.1), best.1);
        }
        c.cu.coded = c.nodes.iter().any(|n| n.cbf != 0);
        for (i, p) in s.rec.planes.iter().enumerate() {
            let (sx, sy) = s.sub(i);
            // SAFETY: inside the picture.
            unsafe { dsp::copy(p.at(x >> sx, y >> sy), p.stride, c.rec.at(i, 0, 0), STRIDE, n >> sx, n >> sy) };
        }
        c.error = self.error_of(&mut c.rec, x, y, n) + self.texture_lost(&mut c.rec, x, y, n);
        self.compare(depth, c);
    }

    /// An intra unit of 8x8 with a mode for each quarter.
    fn intra_quarters(&mut self, mut cu: Cu, depth: usize) {
        let s = self.shot;
        cu.part = Part::Quarters;
        let mut c = self.take_trial(cu);
        c.nodes.push(Node { split: true, ..Node::default() });
        let limit = self.best[depth].as_ref().expect("a unit").cost;
        let mut sum = 0.0;
        for i in 0..4 {
            let (x, y) = (cu.x as usize + (i & 1) * 4, cu.y as usize + (i >> 1) * 4);
            let likely = likely_modes(s.info, x, y, s.t.log2_ctb);
            let count = self.effort.intra[0].min(8);
            let (modes, _) = self.rank_modes(x, y, 2, &likely, count);
            let mut best = (f64::MAX, modes[0]);
            let mark = (c.nodes.len(), c.levels.len());
            for m in &modes[..count] {
                let bits = if sent_mode(*m, &likely) < 3 { 2.0 } else { 6.0 };
                let cost = self.intra_node(&mut c, x, y, 2, 1, *m, false, false) + bits;
                c.nodes.truncate(mark.0);
                c.levels.truncate(mark.1);
                if cost < best.0 {
                    best = (cost, *m);
                }
            }
            sum += best.0;
            if sum >= limit {
                self.trial = Some(c);
                return;
            }
            self.intra_node(&mut c, x, y, 2, 1, best.1, false, true);
            c.cu.luma[i] = best.1;
            c.cu.sent[i] = sent_mode(best.1, &likely);
            s.info.mode.set(x / 4, y / 4, best.1);
        }
        self.finish_intra(c, sum, depth);
    }
}
