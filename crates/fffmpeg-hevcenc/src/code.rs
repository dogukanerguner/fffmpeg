//! What is decided about the blocks of a picture: the coding units, and the grids that later blocks
//! and pictures look at.
use std::cell::UnsafeCell;

/// Memory that several threads write, each its own part.
pub struct Shared<T>(Box<[UnsafeCell<T>]>);

// SAFETY: access is through raw pointers, whose users agree on who writes what when.
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T: Clone> Shared<T> {
    pub fn new(n: usize, v: T) -> Shared<T> {
        Shared((0..n).map(|_| UnsafeCell::new(v.clone())).collect())
    }
}

impl<T> Shared<T> {
    #[inline(always)]
    pub fn ptr(&self) -> *mut T {
        // (`UnsafeCell<T>` is laid out like `T`)
        self.0.as_ptr() as *mut T
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Something for every square of a picture. A thread that codes a coding tree block writes the squares
/// in it, and reads those of blocks that are finished: the one to the left, and the row above up to the
/// upper right.
pub struct Grid<T> {
    data: Shared<T>,
    pub w: usize,
    pub h: usize,
}

impl<T: Copy> Grid<T> {
    pub fn new(w: usize, h: usize, v: T) -> Grid<T> {
        Grid { data: Shared::new(w * h, v), w, h }
    }

    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> T {
        assert!(x < self.w && y < self.h);
        // SAFETY: inside; and as above, nobody writes it now.
        unsafe { *self.data.ptr().add(y * self.w + x) }
    }

    #[inline(always)]
    pub fn set(&self, x: usize, y: usize, v: T) {
        assert!(x < self.w && y < self.h);
        // SAFETY: inside; and as above, it is the caller's.
        unsafe { *self.data.ptr().add(y * self.w + x) = v }
    }

    /// A rectangle of which a part may be outside.
    #[inline(always)]
    pub fn paint(&self, x: usize, y: usize, w: usize, h: usize, v: T) {
        let w = w.min(self.w.saturating_sub(x));
        for y in y..(y + h).min(self.h) {
            // SAFETY: as in `set`.
            unsafe {
                let row = self.data.ptr().add(y * self.w + x);
                for i in 0..w {
                    *row.add(i) = v;
                }
            }
        }
    }
}

/// In quarters of a luma sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

impl Mv {
    pub fn new(x: i32, y: i32) -> Mv {
        Mv { x: x as i16, y: y as i16 }
    }
}

/// The vectors of a block by list, and the indices of the references; -1 if a list is not used, when
/// the vector is zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Motion {
    pub mv: [Mv; 2],
    pub refs: [i8; 2],
}

impl Motion {
    pub const NONE: Motion = Motion { mv: [Mv { x: 0, y: 0 }; 2], refs: [-1; 2] };

    pub fn one(list: usize, idx: usize, mv: Mv) -> Motion {
        let mut m = Motion::NONE;
        (m.mv[list], m.refs[list]) = (mv, idx as i8);
        m
    }

    #[inline(always)]
    pub fn exists(&self) -> bool {
        self.refs != [-1; 2]
    }

    #[inline(always)]
    pub fn both(&self) -> bool {
        self.refs[0] >= 0 && self.refs[1] >= 0
    }
}

/// How a coding unit is divided: whole, in halves, in four, or with a quarter at one side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Part {
    #[default]
    Whole,
    Rows,
    Columns,
    Quarters,
    RowsUp,
    RowsDown,
    ColumnsLeft,
    ColumnsRight,
}

impl Part {
    /// Where the prediction units of a unit of `n` samples are: x, y, width, height.
    pub fn units(self, n: usize) -> ([(usize, usize, usize, usize); 2], usize) {
        let (h, q) = (n / 2, n / 4);
        match self {
            Part::Whole | Part::Quarters => ([(0, 0, n, n); 2], 1),
            Part::Rows => ([(0, 0, n, h), (0, h, n, h)], 2),
            Part::Columns => ([(0, 0, h, n), (h, 0, h, n)], 2),
            Part::RowsUp => ([(0, 0, n, q), (0, q, n, n - q)], 2),
            Part::RowsDown => ([(0, 0, n, n - q), (0, n - q, n, q)], 2),
            Part::ColumnsLeft => ([(0, 0, q, n), (q, 0, n - q, n)], 2),
            Part::ColumnsRight => ([(0, 0, n - q, n), (n - q, 0, q, n)], 2),
        }
    }
}

/// No merge index: the motion is sent.
pub const NO_MERGE: u8 = 255;

/// A prediction unit.
#[derive(Clone, Copy, Debug)]
pub struct Pu {
    pub motion: Motion,
    pub merge: u8,
    /// Differences to the predictions, and which of two predictions.
    pub mvd: [Mv; 2],
    pub mvp: [u8; 2],
}

impl Pu {
    pub const NONE: Pu = Pu { motion: Motion::NONE, merge: NO_MERGE, mvd: [Mv { x: 0, y: 0 }; 2], mvp: [0; 2] };
}

/// A coding unit as it goes into the stream.
#[derive(Clone, Copy, Debug)]
pub struct Cu {
    pub x: u16,
    pub y: u16,
    pub log2: u8,
    pub skip: bool,
    pub intra: bool,
    pub part: Part,
    /// The quantiser of its levels.
    pub qp: i8,
    /// Has it any?
    pub coded: bool,
    pub pu: [Pu; 2],
    /// Intra modes of luma, and how they are sent: which of the three likely ones, or 3 and more for
    /// the others.
    pub luma: [u8; 4],
    pub sent: [u8; 4],
    /// The mode of chroma, and how it is sent: 0 to 3, or 4 for that of luma.
    pub chroma: [u8; 4],
    pub chroma_sent: u8,
    /// How many nodes of transform trees are its, and how many levels.
    pub nodes: u16,
    pub levels: u32,
}

impl Cu {
    pub fn new(x: usize, y: usize, log2: u32, qp: i32) -> Cu {
        Cu {
            x: x as u16,
            y: y as u16,
            log2: log2 as u8,
            skip: false,
            intra: false,
            part: Part::Whole,
            qp: qp as i8,
            coded: false,
            pu: [Pu::NONE; 2],
            luma: [1; 4],
            sent: [0; 4],
            chroma: [1; 4],
            chroma_sent: 4,
            nodes: 0,
            levels: 0,
        }
    }

    pub fn size(&self) -> usize {
        1 << self.log2
    }
}

/// A node of a transform tree. They come in the order of the syntax, the parent before its children.
/// Blocks of 4x4 have no chroma: that is their parent's. (Not with 4:4:4, where chroma is as luma.)
#[derive(Clone, Copy, Debug, Default)]
pub struct Node {
    pub split: bool,
    /// Which planes have levels here or, in chroma, below: a bit each. Chroma of 4:2:2 has two blocks; the
    /// lower ones have bits 3 and 4.
    pub cbf: u8,
    /// Which are without a transform.
    pub plain: u8,
    /// Where the levels are, relative to the first of the coding unit.
    pub at: [u32; 5],
}

/// What is decided for some area in coding order.
#[derive(Clone, Debug, Default)]
pub struct Code {
    pub cus: Vec<Cu>,
    pub nodes: Vec<Node>,
    pub levels: Vec<i16>,
}

impl Code {
    pub fn clear(&mut self) {
        self.cus.clear();
        self.nodes.clear();
        self.levels.clear();
    }

    /// Where everything ends now, for [`Code::back`].
    pub fn mark(&self) -> [usize; 3] {
        [self.cus.len(), self.nodes.len(), self.levels.len()]
    }

    /// Forgets what came after the mark.
    pub fn back(&mut self, m: [usize; 3]) {
        self.cus.truncate(m[0]);
        self.nodes.truncate(m[1]);
        self.levels.truncate(m[2]);
    }
}

/// What blocks of 8x8 remember of their coding unit.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cell {
    /// How often the tree block was split.
    pub depth: u8,
    pub skip: bool,
    pub intra: bool,
}

/// The grids of a picture.
pub struct Info {
    /// By 4x4 samples.
    pub motion: Grid<Motion>,
    pub mode: Grid<u8>,
    /// By 8x8.
    pub cells: Grid<Cell>,
    /// What a sample costs, in bits.
    pub costs: Grid<f32>,
    /// The quantisers as the decoder has them (after [`crate::syntax::settle_qp`]).
    pub qps: Grid<i8>,
}

impl Info {
    pub fn new(w: usize, h: usize) -> Info {
        Info {
            motion: Grid::new(w.div_ceil(4), h.div_ceil(4), Motion::NONE),
            mode: Grid::new(w.div_ceil(4), h.div_ceil(4), 1),
            cells: Grid::new(w.div_ceil(8), h.div_ceil(8), Cell::default()),
            costs: Grid::new(w.div_ceil(8), h.div_ceil(8), 0.0),
            qps: Grid::new(w.div_ceil(8), h.div_ceil(8), 0),
        }
    }

    /// Writes down a coding unit that is decided.
    pub fn paint(&self, cu: &Cu, log2_ctb: u32) {
        let (x, y, n) = (cu.x as usize, cu.y as usize, cu.size());
        let cell = Cell { depth: (log2_ctb - cu.log2 as u32) as u8, skip: cu.skip, intra: cu.intra };
        self.cells.paint(x / 8, y / 8, n / 8, n / 8, cell);
        self.paint_modes(cu);
        if cu.intra {
            self.motion.paint(x / 4, y / 4, n / 4, n / 4, Motion::NONE);
            return;
        }
        let (units, count) = cu.part.units(n);
        for ((dx, dy, w, h), pu) in units.into_iter().zip(&cu.pu).take(count) {
            self.motion.paint((x + dx) / 4, (y + dy) / 4, w / 4, h / 4, pu.motion);
        }
    }

    pub fn paint_modes(&self, cu: &Cu) {
        let (x, y, n) = (cu.x as usize / 4, cu.y as usize / 4, cu.size() / 4);
        if cu.part == Part::Quarters {
            for i in 0..4 {
                self.mode.paint(x + (i & 1) * n / 2, y + (i >> 1) * n / 2, n / 2, n / 2, cu.luma[i]);
            }
        } else {
            self.mode.paint(x, y, n, n, if cu.intra { cu.luma[0] } else { 1 });
        }
    }
}

/// Which blocks are coded before which: one slice, no tiles.
#[derive(Clone, Copy, Debug)]
pub struct Order {
    pub w: i32,
    pub h: i32,
    pub log2_ctb: u32,
}

/// The bits of a number below 16 spread out to every other place.
#[inline(always)]
fn spread(v: i32) -> i32 {
    let v = (v | v << 2) & 0x33;
    (v | v << 1) & 0x55
}

impl Order {
    /// Is the sample (`xn`, `yn`) there when the block at (`x`, `y`) is coded (6.4.1)? It is at most a
    /// tree block away.
    #[inline(always)]
    pub fn available(&self, x: i32, y: i32, xn: i32, yn: i32) -> bool {
        if xn < 0 || yn < 0 || xn >= self.w || yn >= self.h {
            return false;
        }
        let l = self.log2_ctb;
        let (bx, by, nx, ny) = (x >> l, y >> l, xn >> l, yn >> l);
        if (bx, by) != (nx, ny) {
            return ny < by || ny == by && nx < bx;
        }
        let z = |x: i32, y: i32| spread(x >> 2 & 15) | spread(y >> 2 & 15) << 1;
        z(xn, yn) < z(x, y)
    }
}
