//! Blocks: what is known about each, the grid that finds them, and the contexts their
//! neighbours give (section 9.3.2).
use crate::picture::Progress;
use crate::shared::Shared;

pub const BLOCK_4X4: u8 = 0;
pub const BLOCK_4X8: u8 = 1;
pub const BLOCK_8X4: u8 = 2;
pub const BLOCK_8X8: u8 = 3;
pub const BLOCK_16X16: u8 = 6;
pub const BLOCK_32X32: u8 = 9;
pub const BLOCK_64X64: u8 = 12;
pub const BLOCK_INVALID: u8 = 14;

/// log2 of the width in 4 samples, by block size.
pub static W4_LOG2: [u8; 13] = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
pub static H4_LOG2: [u8; 13] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4];
/// Width in 8 samples.
pub static W8: [u8; 13] = [1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8];
pub static H8: [u8; 13] = [1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8];
pub static SIZE_GROUP: [u8; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
pub static MAX_TX: [u8; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
/// The size of the parts, by partition and the log2 of the block's width in 8 samples.
pub static SUBSIZE: [[u8; 4]; 4] = [[3, 6, 9, 12], [2, 5, 8, 11], [1, 4, 7, 10], [0, 3, 6, 9]];

pub const PARTITION_NONE: usize = 0;
pub const PARTITION_HORZ: usize = 1;
pub const PARTITION_VERT: usize = 2;
pub const PARTITION_SPLIT: usize = 3;

pub const DC_PRED: u8 = 0;
pub const V_PRED: u8 = 1;
pub const H_PRED: u8 = 2;
pub const D45_PRED: u8 = 3;
pub const D135_PRED: u8 = 4;
pub const D117_PRED: u8 = 5;
pub const D153_PRED: u8 = 6;
pub const D207_PRED: u8 = 7;
pub const D63_PRED: u8 = 8;
pub const TM_PRED: u8 = 9;
pub const NEARESTMV: u8 = 10;
pub const NEARMV: u8 = 11;
pub const ZEROMV: u8 = 12;
pub const NEWMV: u8 = 13;

/// The transform for the residual of an intra mode: bit 0: the columns use the ADST, bit 1: the rows.
pub static MODE_TO_TX: [u8; 14] = [0, 1, 2, 0, 3, 1, 2, 2, 1, 3, 0, 0, 0, 0];

/// A motion vector, in eighths of a sample.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Mv {
    pub row: i16,
    pub col: i16,
}

impl Mv {
    pub const ZERO: Mv = Mv { row: 0, col: 0 };
    /// Small enough for eighths (6.5.13).
    #[inline]
    pub fn small(self) -> bool {
        self.row.unsigned_abs() >> 3 < 8 && self.col.unsigned_abs() >> 3 < 8
    }
}

impl std::ops::Neg for Mv {
    type Output = Mv;
    fn neg(self) -> Mv {
        Mv { row: self.row.wrapping_neg(), col: self.col.wrapping_neg() }
    }
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Block {
    pub size: u8,
    pub tx: u8,
    pub uv_tx: u8,
    /// No coefficients.
    pub skip: bool,
    pub segment: u8,
    /// 0 intra, 1 last, 2 golden, 3 alternate; the second is 0 without compound prediction.
    pub refs: [i8; 2],
    /// Of the last sub-block.
    pub mode: u8,
    pub uv_mode: u8,
    pub filter: u8,
    /// Strength of the loop filter.
    pub level: u8,
    /// Intra modes of the four quarters (DC_PRED in inter blocks).
    pub sub_modes: [u8; 4],
    /// By quarter, reference.
    pub mvs: [[Mv; 2]; 4],
}

impl Block {
    #[inline]
    pub fn is_inter(&self) -> bool {
        self.refs[0] > 0
    }
    #[inline]
    pub fn single(&self) -> bool {
        self.refs[1] <= 0
    }
    #[inline]
    fn has(&self, r: i8) -> bool {
        self.refs[0] == r || self.refs[1] == r
    }
}

/// The blocks of a frame, found by position in units of 8 samples.
pub struct Grid {
    pub cols: usize,
    pub rows: usize,
    /// The position whose entry in `blocks` counts.
    owner: Shared<u32>,
    blocks: Shared<Block>,
    /// The rows of blocks that are known, for those who start from the motion of this frame.
    pub parsed: Progress,
}

impl Grid {
    pub fn new(cols: usize, rows: usize) -> Grid {
        Grid {
            cols,
            rows,
            owner: Shared::watched(cols * rows, false),
            blocks: Shared::new(cols * rows),
            parsed: Progress::default(),
        }
    }

    /// Back to the start, for another frame.
    pub fn restart(&mut self) {
        self.parsed.restart();
        self.owner.watch.restart();
    }

    /// The blocks up to a row are known, and not written any more.
    pub fn known(&self, rows: usize) {
        self.owner.watch.done(0..rows.saturating_mul(self.cols));
        self.parsed.publish(rows);
    }

    /// # Safety
    /// The position is inside, was written and is not being written.
    #[inline(always)]
    pub unsafe fn at(&self, row: usize, col: usize) -> &Block {
        // SAFETY: by the caller; owners are positions inside.
        unsafe { self.blocks.at(*self.owner.at(row * self.cols + col) as usize) }
    }

    /// Puts a block at its position and all others it covers.
    ///
    /// # Safety
    /// The positions belong to the caller alone.
    #[inline]
    pub unsafe fn put(&self, row: usize, col: usize, b: &Block) {
        let at = row * self.cols + col;
        let w = (W8[b.size as usize] as usize).min(self.cols - col);
        let h = (H8[b.size as usize] as usize).min(self.rows - row);
        // SAFETY: by the caller, and clipped to the inside.
        unsafe {
            self.blocks.set(at, *b);
            for y in 0..h {
                for x in 0..w {
                    self.owner.set(at + y * self.cols + x, at as u32);
                }
            }
        }
    }

    /// Changes the block that starts at a position.
    ///
    /// # Safety
    /// As for [`Grid::put`].
    #[inline]
    pub unsafe fn update(&self, row: usize, col: usize, b: &Block) {
        // SAFETY: by the caller.
        unsafe { self.blocks.set(row * self.cols + col, *b) }
    }

    /// Changes every block.
    pub fn each(&mut self, mut f: impl FnMut(&mut Block)) {
        let blocks = self.blocks.get_mut();
        for (i, o) in self.owner.get_mut().iter().enumerate() {
            if *o as usize == i {
                f(&mut blocks[i]);
            }
        }
    }

    /// Every position belongs to an intra block.
    pub fn clear(&mut self) {
        self.owner.get_mut().iter_mut().enumerate().for_each(|(i, o)| *o = i as u32);
        self.blocks.get_mut().fill(Block::default());
    }
}

/// The blocks above and to the left, where they count.
#[derive(Clone, Copy)]
pub struct Neighbours<'a> {
    pub above: Option<&'a Block>,
    pub left: Option<&'a Block>,
}

impl Neighbours<'_> {
    #[inline]
    pub fn skip(&self) -> usize {
        self.above.is_some_and(|b| b.skip) as usize + self.left.is_some_and(|b| b.skip) as usize
    }

    #[inline]
    pub fn tx(&self, max: u8) -> usize {
        let of = |b: Option<&Block>| b.map(|b| if b.skip { max } else { b.tx });
        let (a, l) = (of(self.above), of(self.left));
        let above = a.or(l).unwrap_or(max);
        let left = l.or(a).unwrap_or(max);
        (above + left > max) as usize
    }

    #[inline]
    pub fn is_inter(&self) -> usize {
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 3,
                (true, true) => 0,
                _ => 1,
            },
            (Some(b), None) | (None, Some(b)) => 2 * !b.is_inter() as usize,
            _ => 0,
        }
    }

    #[inline]
    pub fn filter(&self) -> usize {
        let of = |b: Option<&Block>| b.filter(|b| b.is_inter()).map_or(3, |b| b.filter);
        let (l, a) = (of(self.left), of(self.above));
        (if l == a || a == 3 {
            l
        } else if l == 3 {
            a
        } else {
            3
        }) as usize
    }

    pub fn comp_mode(&self, fixed: i8) -> usize {
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.single(), l.single()) {
                (true, true) => (a.refs[0] == fixed) as usize ^ (l.refs[0] == fixed) as usize,
                (true, false) => 2 + (a.refs[0] == fixed || !a.is_inter()) as usize,
                (false, true) => 2 + (l.refs[0] == fixed || !l.is_inter()) as usize,
                _ => 4,
            },
            (Some(b), None) | (None, Some(b)) => {
                if b.single() {
                    (b.refs[0] == fixed) as usize
                } else {
                    3
                }
            }
            _ => 1,
        }
    }

    pub fn comp_ref(&self, fixed: i8, var: [i8; 2], fixed_bias: bool) -> usize {
        // where the variable reference of a compound block is
        let vi = !fixed_bias as usize;
        match (self.above, self.left) {
            (Some(a), Some(l)) => {
                if !a.is_inter() && !l.is_inter() {
                    return 2;
                }
                if !a.is_inter() || !l.is_inter() {
                    let b = if a.is_inter() { a } else { l };
                    let r = if b.single() { b.refs[0] } else { b.refs[vi] };
                    return 1 + 2 * (r != var[1]) as usize;
                }
                let vrfa = if a.single() { a.refs[0] } else { a.refs[vi] };
                let vrfl = if l.single() { l.refs[0] } else { l.refs[vi] };
                if vrfa == vrfl && var[1] == vrfa {
                    0
                } else if l.single() && a.single() {
                    if vrfa == fixed && vrfl == var[0] || vrfl == fixed && vrfa == var[0] {
                        4
                    } else if vrfa == vrfl {
                        3
                    } else {
                        1
                    }
                } else if l.single() || a.single() {
                    let vrfc = if l.single() { vrfa } else { vrfl };
                    let rfs = if a.single() { vrfa } else { vrfl };
                    if vrfc == var[1] && rfs != var[1] {
                        1
                    } else if rfs == var[1] && vrfc != var[1] {
                        2
                    } else {
                        4
                    }
                } else if vrfa == vrfl {
                    4
                } else {
                    2
                }
            }
            (Some(b), None) | (None, Some(b)) => {
                if !b.is_inter() {
                    2
                } else if b.single() {
                    3 * (b.refs[0] != var[1]) as usize
                } else {
                    4 * (b.refs[vi] != var[1]) as usize
                }
            }
            _ => 2,
        }
    }

    /// For whether the only reference is not the last picture.
    pub fn single_ref_p1(&self) -> usize {
        let one = |b: &Block| {
            if b.single() {
                4 * (b.refs[0] == 1) as usize
            } else {
                1 + b.has(1) as usize
            }
        };
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 2,
                (true, false) => one(a),
                (false, true) => one(l),
                _ => match (a.single(), l.single()) {
                    (true, true) => 2 * (a.refs[0] == 1) as usize + 2 * (l.refs[0] == 1) as usize,
                    (false, false) => 1 + (a.has(1) || l.has(1)) as usize,
                    (a_single, _) => {
                        let (s, c) = if a_single { (a, l) } else { (l, a) };
                        if s.refs[0] == 1 {
                            3 + c.has(1) as usize
                        } else {
                            c.has(1) as usize
                        }
                    }
                },
            },
            (Some(b), None) | (None, Some(b)) => {
                if b.is_inter() {
                    one(b)
                } else {
                    2
                }
            }
            _ => 2,
        }
    }

    /// For whether it is the alternate one and not the golden one.
    pub fn single_ref_p2(&self) -> usize {
        const GOLDEN: i8 = 2;
        let one = |b: &Block| {
            if !b.single() {
                1 + 2 * b.has(GOLDEN) as usize
            } else if b.refs[0] == 1 {
                3
            } else {
                4 * (b.refs[0] == GOLDEN) as usize
            }
        };
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 2,
                (true, false) => one(a),
                (false, true) => one(l),
                _ => match (a.single(), l.single()) {
                    (true, true) => match (a.refs[0] == 1, l.refs[0] == 1) {
                        (true, true) => 3,
                        (true, false) => 4 * (l.refs[0] == GOLDEN) as usize,
                        (false, true) => 4 * (a.refs[0] == GOLDEN) as usize,
                        _ => 2 * (a.refs[0] == GOLDEN) as usize + 2 * (l.refs[0] == GOLDEN) as usize,
                    },
                    (false, false) => {
                        if a.refs == l.refs {
                            3 * a.has(GOLDEN) as usize
                        } else {
                            2
                        }
                    }
                    (a_single, _) => {
                        let (s, c) = if a_single { (a, l) } else { (l, a) };
                        let g = c.has(GOLDEN) as usize;
                        match s.refs[0] {
                            GOLDEN => 3 + g,
                            3 => g,
                            _ => 1 + 2 * g,
                        }
                    }
                },
            },
            (Some(b), None) | (None, Some(b)) => {
                if !b.is_inter() || b.refs[0] == 1 && b.single() {
                    2
                } else if b.single() {
                    4 * (b.refs[0] == GOLDEN) as usize
                } else {
                    3 * b.has(GOLDEN) as usize
                }
            }
            _ => 2,
        }
    }
}

/// The context of a partition (9.3.2): `above` and `left` have the entries the block covers.
#[inline]
pub fn partition_context(above: &[u8], left: &[u8], log2_w8: usize) -> usize {
    let n = 1 << log2_w8;
    let bit = 1 << (3 - log2_w8);
    let any = |c: &[u8]| (c[..n].iter().fold(0, |a, b| a | b) & bit != 0) as usize;
    log2_w8 * 4 + any(left) * 2 + any(above)
}
