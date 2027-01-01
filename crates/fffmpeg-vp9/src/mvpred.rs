//! Prediction of motion vectors (section 6.5).
use crate::block::{Block, Grid, Mv, BLOCK_8X8, H8, NEARMV, NEWMV, W8, ZEROMV};
use crate::tables::{COUNTER_TO_CONTEXT, MODE_2_COUNTER, MV_REF_BLOCKS};

const MV_BORDER: i32 = 128;
const BORDER: i32 = (160 - 4) << 3;

/// Where the search for candidates takes place.
pub struct MvSearch<'a> {
    pub grid: &'a Grid,
    /// The frame before, if its motion counts.
    pub prev: Option<&'a Grid>,
    pub sign_bias: [bool; 4],
    pub high_precision: bool,
    /// Columns of the tile.
    pub cols: (usize, usize),
}

/// A block's position.
#[derive(Clone, Copy)]
pub struct At {
    pub row: usize,
    pub col: usize,
    pub size: u8,
}

impl At {
    fn clamp(&self, g: &Grid, mv: Mv, border: i32) -> Mv {
        let side = |v: i16, at: usize, len: u8, all: usize| {
            let low = -(at as i32 * 64) - border;
            let high = (all as i32 - len as i32 - at as i32) * 64 + border;
            // (as Clip3 of the specification: the lower bound first)
            let v = v as i32;
            (if v < low {
                low
            } else if v > high {
                high
            } else {
                v
            }) as i16
        };
        Mv {
            row: side(mv.row, self.row, H8[self.size as usize], g.rows),
            col: side(mv.col, self.col, W8[self.size as usize], g.cols),
        }
    }
}

#[derive(Default)]
struct List {
    mvs: [Mv; 2],
    n: usize,
}

impl List {
    #[inline]
    fn add(&mut self, mv: Mv) {
        if self.n == 0 || self.n == 1 && mv != self.mvs[0] {
            self.mvs[self.n] = mv;
            self.n += 1;
        }
    }
    #[inline]
    fn add_same(&mut self, b: &Block, r: i8) {
        if b.refs[0] == r {
            self.add(b.mvs[3][0]);
        } else if b.refs[1] == r {
            self.add(b.mvs[3][1]);
        }
    }
    #[inline]
    fn add_different(&mut self, b: &Block, r: i8, bias: &[bool; 4]) {
        let scaled = |i: usize| {
            let mv = b.mvs[3][i];
            if bias[b.refs[i] as usize & 3] != bias[r as usize & 3] {
                -mv
            } else {
                mv
            }
        };
        if b.refs[0] > 0 && b.refs[0] != r {
            self.add(scaled(0));
        }
        if b.refs[1] > 0 && b.refs[1] != r && b.mvs[3][0] != b.mvs[3][1] {
            self.add(scaled(1));
        }
    }
}

impl MvSearch<'_> {
    /// 6.5.1: two candidates and the context of the mode. `sub`: for this quarter of the block.
    ///
    /// # Safety
    /// The blocks of the tile before this one are in the grid, and it is not written meanwhile.
    pub unsafe fn candidates(&self, at: At, r: i8, sub: Option<usize>) -> ([Mv; 2], usize) {
        let g = self.grid;
        let mut list = List::default();
        let mut counter = 0;
        let places = &MV_REF_BLOCKS[at.size as usize];
        let block = |p: &[i8; 2]| {
            let (row, col) = (at.row as isize + p[0] as isize, at.col as isize + p[1] as isize);
            let inside = row >= 0 && row < g.rows as isize && col >= self.cols.0 as isize && col < self.cols.1 as isize;
            // SAFETY: inside the columns of the tile, above or to the left, where blocks were read before.
            inside.then(|| unsafe { g.at(row as usize, col as usize) })
        };
        for p in &places[..2] {
            let Some(b) = block(p) else { continue };
            counter += MODE_2_COUNTER[b.mode as usize] as usize;
            let j = if b.refs[0] == r {
                0
            } else if b.refs[1] == r {
                1
            } else {
                continue;
            };
            let part = match sub {
                Some(s) => [[1, 2], [1, 3], [3, 2], [3, 3]][s][(p[1] == 0) as usize],
                None => 3,
            };
            list.add(b.mvs[part][j]);
        }
        let context = COUNTER_TO_CONTEXT[counter] as usize;
        self.rest(at, r, &mut list, places, block);
        (list.mvs.map(|m| at.clamp(g, m, MV_BORDER)), context)
    }

    #[inline]
    fn rest<'b>(
        &self,
        at: At,
        r: i8,
        list: &mut List,
        places: &[[i8; 2]; 8],
        block: impl Fn(&[i8; 2]) -> Option<&'b Block>,
    ) {
        if list.n == 2 {
            return;
        }
        for p in &places[2..] {
            if let Some(b) = block(p) {
                list.add_same(b, r);
                if list.n == 2 {
                    return;
                }
            }
        }
        // SAFETY: the frame before is complete.
        let prev = self.prev.map(|g| unsafe { g.at(at.row, at.col) });
        if let Some(b) = prev {
            list.add_same(b, r);
        }
        if list.n == 2 {
            return;
        }
        for p in places {
            if let Some(b) = block(p) {
                list.add_different(b, r, &self.sign_bias);
                if list.n == 2 {
                    return;
                }
            }
        }
        if let Some(b) = prev {
            list.add_different(b, r, &self.sign_bias);
        }
    }

    /// 6.5.12: the nearest and the near vector, from the candidates.
    pub fn best(&self, at: At, mvs: [Mv; 2]) -> [Mv; 2] {
        mvs.map(|mv| at.clamp(self.grid, self.lower_precision(mv), BORDER))
    }

    #[inline]
    pub fn lower_precision(&self, mv: Mv) -> Mv {
        if self.high_precision && mv.small() {
            return mv;
        }
        // to the even value nearer to zero
        let even = |v: i16| v - (v & 1) * v.signum();
        Mv { row: even(mv.row), col: even(mv.col) }
    }

    /// 6.5.14: the nearest and the near vector of quarter `sub` of a block below 8x8, whose
    /// vectors so far are `mvs`.
    ///
    /// # Safety
    /// As for [`MvSearch::candidates`].
    pub unsafe fn sub8x8(&self, at: At, r: i8, list: usize, sub: usize, mvs: &[[Mv; 2]; 4]) -> [Mv; 2] {
        // SAFETY: by the caller.
        let (found, _) = unsafe { self.candidates(at, r, Some(sub)) };
        let of = |i: usize| mvs[i][list];
        let (first, others) = match sub {
            0 => return found,
            1 | 2 => (of(0), [found[0], found[1], Mv::ZERO, Mv::ZERO]),
            _ => (of(2), [of(1), of(0), found[0], found[1]]),
        };
        [first, others.into_iter().find(|m| *m != first).unwrap_or(Mv::ZERO)]
    }
}

/// Whether the filter level of a block counts the vector as moving (8.8.4).
pub fn mode_type(mode: u8) -> usize {
    (mode == NEWMV || mode < ZEROMV && mode >= NEARMV - 1) as usize
}

/// Blocks below 8x8 have vectors for each quarter.
pub fn is_sub8x8(size: u8) -> bool {
    size < BLOCK_8X8
}
