//! The syntax of blocks (section 6.4 of the specification), written as arithmetic code to be: every
//! boolean refers to its probability, as those are settled when the whole frame is counted.
use crate::bits::BoolEncoder;
use crate::cost::{mv_class, token, CAT, CAT6, CAT_BASE, ENERGY};
use fffmpeg_vp9::block::*;
use fffmpeg_vp9::header::{FrameHeader, SEG_SKIP};
use fffmpeg_vp9::mvpred::is_sub8x8;
use fffmpeg_vp9::parse::Extent;
use fffmpeg_vp9::probs::*;
use fffmpeg_vp9::scan::{band, SCANS};
use fffmpeg_vp9::tables::{KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS};

/// A block as it was decided: where, what, and where its coefficients begin in the lists of its
/// superblock.
#[derive(Clone, Copy, Debug)]
pub struct Leaf {
    pub row: u16,
    pub col: u16,
    pub block: Block,
    /// For blocks with inter prediction: the context of the mode, and the vectors the differences
    /// are from, by reference.
    pub mode_ctx: u8,
    pub best: [Mv; 2],
    /// Modes of the quarters of a block below 8x8.
    pub part_modes: [u8; 4],
}

/// The blocks of a superblock in the order of coding.
#[derive(Default, Clone)]
pub struct Leaves {
    pub leaves: Vec<Leaf>,
    /// Coefficients of every transform block of blocks that are not skipped, up to the last one
    /// that is not zero, in the order of coding.
    pub counts: Vec<u16>,
    pub levels: Vec<i32>,
}

/// How long the lists are.
#[derive(Clone, Copy, Default, Debug)]
pub struct Mark(pub usize, pub usize, pub usize);

impl Leaves {
    pub fn mark(&self) -> Mark {
        Mark(self.leaves.len(), self.counts.len(), self.levels.len())
    }
    pub fn truncate(&mut self, m: Mark) {
        self.leaves.truncate(m.0);
        self.counts.truncate(m.1);
        self.levels.truncate(m.2);
    }
    /// Takes over what `from` has behind a mark.
    pub fn append(&mut self, from: &Leaves, m: Mark) {
        self.leaves.extend_from_slice(&from.leaves[m.0..]);
        self.counts.extend_from_slice(&from.counts[m.1..]);
        self.levels.extend_from_slice(&from.levels[m.2..]);
    }
}

/// Contexts around and inside a superblock.
#[derive(Clone, Copy, Default)]
pub struct Contexts {
    pub above: [[u8; 16]; 3],
    pub left: [[u8; 16]; 3],
    pub above_partition: [u8; 8],
    pub left_partition: [u8; 8],
}

impl Contexts {
    /// After a block with a given partition.
    #[inline]
    pub fn put_partition(&mut self, row: usize, col: usize, n: usize, size: u8) {
        self.above_partition[col & 7..][..n].fill(15 >> W4_LOG2[size as usize]);
        self.left_partition[row & 7..][..n].fill(15 >> H4_LOG2[size as usize]);
    }
}

/// Booleans to code, each with its probability or where that is.
///
/// Bit 0 is the boolean; bits 1 and 2 say what the rest is: 0 the probability, 1 its offset in
/// [`Probs`], 2 the offset of the one that gives the tail of a coefficient model, and which of the eight.
#[derive(Default)]
pub struct Tokens(Vec<u32>);

impl Tokens {
    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Codes them.
    pub fn write(&self, probs: &Probs, e: &mut BoolEncoder) {
        // SAFETY: `Probs` has bytes only, hence no padding.
        let p = unsafe {
            std::slice::from_raw_parts(probs as *const Probs as *const u8, std::mem::size_of::<Probs>())
        };
        for t in &self.0 {
            let v = (t >> 3) as usize;
            let prob = match t >> 1 & 3 {
                0 => v as u8,
                1 => p[v],
                _ => PARETO[p[v >> 3] as usize][v & 7],
            };
            e.put(prob, t & 1 == 1);
        }
    }
}

/// What the booleans of a frame are written with.
pub struct Emit<'a> {
    pub h: &'a FrameHeader,
    pub modes: Modes,
    pub probs: &'a Probs,
    pub grid: &'a Grid,
    /// Columns of the tile.
    pub cols: (usize, usize),
    pub counts: &'a mut Counts,
    pub out: &'a mut Tokens,
}

impl Emit<'_> {
    #[inline(always)]
    fn offset(&self, p: &u8) -> u32 {
        let at = p as *const u8 as usize - self.probs as *const Probs as usize;
        debug_assert!(at < std::mem::size_of::<Probs>());
        at as u32
    }
    #[inline(always)]
    fn fixed(&mut self, p: u8, b: bool) {
        self.out.0.push((p as u32) << 3 | b as u32);
    }
    /// `p` is in the probabilities of the frame.
    #[inline(always)]
    fn put(&mut self, p: &u8, b: bool) {
        let at = self.offset(p);
        self.out.0.push(at << 3 | 2 | b as u32);
    }
    #[inline(always)]
    fn tail(&mut self, at: u32, i: u32, b: bool) {
        self.out.0.push((at << 3 | i) << 3 | 4 | b as u32);
    }

    /// A leaf of a tree; `fixed`: with probabilities that are not the frame's.
    fn tree(&mut self, tree: &[i8], probs: &[u8], value: usize, fixed: bool) {
        // the way there
        fn find(tree: &[i8], at: usize, value: i8, path: &mut [(u8, bool); 12], n: usize) -> usize {
            for b in [false, true] {
                path[n] = ((at >> 1) as u8, b);
                let next = tree[at + b as usize];
                if next <= 0 {
                    if -next == value {
                        return n + 1;
                    }
                } else {
                    let m = find(tree, next as usize, value, path, n + 1);
                    if m > 0 {
                        return m;
                    }
                }
            }
            0
        }
        let mut path = [(0, false); 12];
        let n = find(tree, 0, value as i8, &mut path, 0);
        debug_assert!(n > 0);
        for (i, b) in &path[..n] {
            let p = &probs[*i as usize];
            if fixed {
                self.fixed(*p, *b);
            } else {
                self.put(p, *b);
            }
        }
    }

    /// Writes the blocks of a superblock, which are in the grid. `c` has the contexts before it and
    /// gets those behind it.
    ///
    /// # Safety
    /// The blocks to the left and above are in the grid, and nobody writes them meanwhile.
    pub unsafe fn superblock(&mut self, l: &Leaves, c: &mut Contexts, row: usize, col: usize) {
        let mut at = Mark::default();
        // SAFETY: by the caller.
        unsafe { self.partition(l, &mut at, c, row, col, 3) };
        debug_assert!(at.0 == l.leaves.len() && at.1 == l.counts.len() && at.2 == l.levels.len());
    }

    unsafe fn partition(&mut self, l: &Leaves, at: &mut Mark, c: &mut Contexts, row: usize, col: usize, log2: usize) {
        let (rows, cols) = (self.grid.rows, self.grid.cols);
        if row >= rows || col >= cols {
            return;
        }
        let n = 1 << log2;
        let half = n >> 1;
        let (has_rows, has_cols) = (row + half < rows, col + half < cols);
        let size = l.leaves[at.0].block.size;
        let p = (0..3).find(|p| SUBSIZE[*p][log2] == size).unwrap_or(PARTITION_SPLIT);
        let ctx = partition_context(&c.above_partition[col & 7..], &c.left_partition[row & 7..], log2);
        self.counts.partition[ctx][p] += 1;
        let intra = self.h.intra();
        let probs = if intra { &KF_PARTITION_PROBS[ctx] } else { &self.probs.partition[ctx] };
        let mut one = |i: usize, b| if intra { self.fixed(probs[i], b) } else { self.put(&probs[i], b) };
        match (has_rows, has_cols) {
            (true, true) => self.tree(&PARTITION_TREE, probs, p, intra),
            (false, true) => one(1, p == PARTITION_SPLIT),
            (true, false) => one(2, p == PARTITION_SPLIT),
            _ => debug_assert!(p == PARTITION_SPLIT),
        }
        // SAFETY: by the caller.
        unsafe {
            if log2 == 0 || p == PARTITION_NONE {
                self.block(l, at, c);
            } else if p == PARTITION_SPLIT {
                for (r, k) in [(0, 0), (0, half), (half, 0), (half, half)] {
                    self.partition(l, at, c, row + r, col + k, log2 - 1);
                }
                return;
            } else {
                self.block(l, at, c);
                if if p == PARTITION_HORZ { has_rows } else { has_cols } {
                    self.block(l, at, c);
                }
            }
        }
        c.put_partition(row, col, n, size);
    }

    unsafe fn block(&mut self, l: &Leaves, at: &mut Mark, c: &mut Contexts) {
        let leaf = &l.leaves[at.0];
        at.0 += 1;
        let b = &leaf.block;
        let (row, col) = (leaf.row as usize, leaf.col as usize);
        // SAFETY: by the caller.
        let near = unsafe { neighbours(self.grid, self.cols, row, col) };
        let seg = &self.h.seg;
        if seg.enabled && seg.update_map {
            self.tree(&SEGMENT_TREE, &seg.tree_probs, b.segment as usize, true);
        }
        if seg.feature(b.segment, SEG_SKIP).is_none() {
            let ctx = near.skip();
            self.counts.skip[ctx][b.skip as usize] += 1;
            self.put(&self.probs.skip[ctx], b.skip);
        }
        let intra_frame = self.h.intra();
        let inter = b.is_inter();
        if !intra_frame {
            let ctx = near.is_inter();
            self.counts.is_inter[ctx][inter as usize] += 1;
            self.put(&self.probs.is_inter[ctx], inter);
        }
        let max = MAX_TX[b.size as usize] as usize;
        if self.modes.tx_mode == 4 && max > 0 && !(b.skip && inter) {
            let ctx = near.tx(max as u8);
            self.counts.tx[max][ctx][b.tx as usize] += 1;
            self.tree(&TX_TREES[max], &self.probs.tx[max][ctx], b.tx as usize, false);
        }
        if intra_frame {
            self.key_modes(b, &near);
        } else if inter {
            self.references(b, &near);
            self.inter_modes(leaf, &near);
        } else {
            self.intra_modes(b);
        }
        if b.skip {
            for plane in 0..3 {
                let e = Extent::of(self.h, b, plane, row, col);
                c.above[plane][e.x4 & 15 >> (plane > 0) as u8..][..e.w4].fill(0);
                c.left[plane][e.y4 & 15 >> e.sub_y..][..e.h4].fill(0);
            }
        } else {
            self.coefficients(b, l, at, c, row, col);
        }
    }

    /// The parts of a block below 8x8.
    fn parts(size: u8) -> impl Iterator<Item = usize> {
        let (w, h) = (1 << W4_LOG2[size as usize].min(1), 1 << H4_LOG2[size as usize].min(1));
        (0..2).step_by(h).flat_map(move |y| (0..2).step_by(w).map(move |x| y * 2 + x))
    }

    fn key_modes(&mut self, b: &Block, near: &Neighbours) {
        for i in Self::parts(b.size) {
            let (a, l) = key_context(near, &b.sub_modes, i);
            self.tree(&INTRA_MODE_TREE, &KF_Y_MODE_PROBS[a as usize][l as usize], b.sub_modes[i] as usize, true);
        }
        self.tree(&INTRA_MODE_TREE, &KF_UV_MODE_PROBS[b.mode as usize], b.uv_mode as usize, true);
    }

    fn intra_modes(&mut self, b: &Block) {
        let g = SIZE_GROUP[b.size as usize] as usize;
        for i in Self::parts(b.size) {
            let m = b.sub_modes[i] as usize;
            self.counts.y_mode[g][m] += 1;
            self.tree(&INTRA_MODE_TREE, &self.probs.y_mode[g], m, false);
        }
        self.counts.uv_mode[b.mode as usize][b.uv_mode as usize] += 1;
        self.tree(&INTRA_MODE_TREE, &self.probs.uv_mode[b.mode as usize], b.uv_mode as usize, false);
    }

    fn references(&mut self, b: &Block, near: &Neighbours) {
        let (fixed, var) = self.h.compound_refs();
        let compound = !b.single();
        if self.modes.reference == ReferenceMode::Select {
            let ctx = near.comp_mode(fixed);
            self.counts.comp_mode[ctx][compound as usize] += 1;
            self.put(&self.probs.comp_mode[ctx], compound);
        }
        if compound {
            let bias = self.h.sign_bias[fixed as usize];
            let ctx = near.comp_ref(fixed, var, bias);
            let v = b.refs[!bias as usize] == var[1];
            self.counts.comp_ref[ctx][v as usize] += 1;
            self.put(&self.probs.comp_ref[ctx], v);
            return;
        }
        let ctx = near.single_ref_p1();
        let v = b.refs[0] != 1;
        self.counts.single_ref[ctx][0][v as usize] += 1;
        self.put(&self.probs.single_ref[ctx][0], v);
        if v {
            let ctx = near.single_ref_p2();
            let v = b.refs[0] == 3;
            self.counts.single_ref[ctx][1][v as usize] += 1;
            self.put(&self.probs.single_ref[ctx][1], v);
        }
    }

    fn inter_mode(&mut self, ctx: usize, mode: u8) {
        let m = (mode - NEARESTMV) as usize;
        self.counts.inter_mode[ctx][m] += 1;
        self.tree(&INTER_MODE_TREE, &self.probs.inter_mode[ctx], m, false);
    }

    fn inter_modes(&mut self, leaf: &Leaf, near: &Neighbours) {
        let b = &leaf.block;
        let ctx = leaf.mode_ctx as usize;
        let small = is_sub8x8(b.size);
        if !small {
            self.inter_mode(ctx, b.mode);
        }
        if self.h.filter == 4 {
            let ctx = near.filter();
            self.counts.interp_filter[ctx][b.filter as usize] += 1;
            self.tree(&INTERP_FILTER_TREE, &self.probs.interp_filter[ctx], b.filter as usize, false);
        }
        for i in Self::parts(b.size) {
            let mode = if small { leaf.part_modes[i] } else { b.mode };
            if small {
                self.inter_mode(ctx, mode);
            }
            if mode == NEWMV {
                for j in 0..1 + !b.single() as usize {
                    self.vector(b.mvs[i][j], leaf.best[j]);
                }
            }
        }
    }

    fn vector(&mut self, mv: Mv, best: Mv) {
        let hp = self.h.high_precision && best.small();
        let d = [mv.row as i32 - best.row as i32, mv.col as i32 - best.col as i32];
        let joint = (d[0] != 0) as usize * 2 + (d[1] != 0) as usize;
        self.counts.mv_joint[joint] += 1;
        self.tree(&MV_JOINT_TREE, &self.probs.mv_joint, joint, false);
        for (i, d) in d.into_iter().enumerate() {
            if d == 0 {
                continue;
            }
            let p = &self.probs.mv[i];
            let (class, v) = mv_class(d.unsigned_abs() - 1);
            let (int, fr, h) = ((v >> 3) as usize, (v >> 1 & 3) as usize, v & 1 == 1);
            debug_assert!(hp || h);
            let c = &mut self.counts.mv[i];
            c.sign[(d < 0) as usize] += 1;
            c.class[class] += 1;
            if class == 0 {
                c.class0[int] += 1;
                c.class0_fr[int][fr] += 1;
                c.class0_hp[h as usize] += 1;
            } else {
                for i in 0..class {
                    c.bits[i][int >> i & 1] += 1;
                }
                c.fr[fr] += 1;
                c.hp[h as usize] += 1;
            }
            self.put(&p.sign, d < 0);
            self.tree(&MV_CLASS_TREE, &p.class, class, false);
            if class == 0 {
                self.put(&p.class0, int == 1);
                self.tree(&MV_FR_TREE, &p.class0_fr[int], fr, false);
            } else {
                for i in 0..class {
                    self.put(&p.bits[i], int >> i & 1 == 1);
                }
                self.tree(&MV_FR_TREE, &p.fr, fr, false);
            }
            if hp {
                self.put(if class == 0 { &p.class0_hp } else { &p.hp }, h);
            }
        }
    }

    fn coefficients(&mut self, b: &Block, l: &Leaves, at: &mut Mark, c: &mut Contexts, row: usize, col: usize) {
        for plane in 0..3 {
            let e = Extent::of(self.h, b, plane, row, col);
            let step = 1 << e.tx;
            let (x0, y0) = (e.x4 & 15 >> (plane > 0) as u8, e.y4 & 15 >> e.sub_y);
            for y in (0..e.inside.1).step_by(step) {
                for x in (0..e.inside.0).step_by(step) {
                    let ctx = nonzero_context(c, plane, x0 + x, y0 + y, step);
                    let n = l.counts[at.1] as usize;
                    at.1 += 1;
                    let tx_type = tx_type(b, plane, e.tx, x, y, self.h.lossless());
                    self.tokens(&l.levels[at.2..at.2 + n], e.tx as usize, tx_type, plane > 0, b.is_inter(), ctx);
                    at.2 += n;
                    put_nonzero(c, plane, (x0, y0), (x, y), step, &e, n > 0);
                }
            }
        }
    }

    #[inline]
    fn tokens(&mut self, levels: &[i32], tx: usize, tx_type: usize, uv: bool, inter: bool, ctx: usize) {
        let probs = &self.probs.coef[tx][uv as usize][inter as usize];
        let scan = SCANS[tx][tx_type];
        let depth = self.h.format.bit_depth as usize;
        let mut cache = [0u8; 1024];
        let mut ctx = ctx;
        let mut check = true;
        let base = self.probs as *const Probs as usize;
        for (c, v) in levels.iter().enumerate() {
            let e = &scan[c];
            if c > 0 {
                ctx = (1 + cache[e.near[0] as usize & 1023] + cache[e.near[1] as usize & 1023]) as usize >> 1;
            }
            let k = band(tx, c);
            let p = &probs[k][ctx];
            let at = (p.as_ptr() as usize - base) as u32;
            let out = &mut self.out.0;
            let token_counts = &mut self.counts.token[tx][uv as usize][inter as usize][k][ctx];
            if check {
                self.counts.more_coefs[tx][uv as usize][inter as usize][k][ctx][1] += 1;
                out.push(at << 3 | 3);
            }
            let m = v.unsigned_abs();
            let t = token(m);
            cache[e.pos as usize & 1023] = ENERGY[t];
            token_counts[t.min(2)] += 1;
            out.push((at + 1) << 3 | 2 | (t > 0) as u32);
            check = t > 0;
            if t == 0 {
                continue;
            }
            out.push((at + 2) << 3 | 2 | (t > 1) as u32);
            if t > 1 {
                let at = at + 2;
                match t {
                    2 => {
                        self.tail(at, 0, false);
                        self.tail(at, 1, false);
                    }
                    3 | 4 => {
                        self.tail(at, 0, false);
                        self.tail(at, 1, true);
                        self.tail(at, 2, t == 4);
                    }
                    5 | 6 => {
                        self.tail(at, 0, true);
                        self.tail(at, 3, false);
                        self.tail(at, 4, t == 6);
                    }
                    7 | 8 => {
                        self.tail(at, 0, true);
                        self.tail(at, 3, true);
                        self.tail(at, 5, false);
                        self.tail(at, 6, t == 8);
                    }
                    _ => {
                        self.tail(at, 0, true);
                        self.tail(at, 3, true);
                        self.tail(at, 5, true);
                        self.tail(at, 7, t == 10);
                    }
                }
                if t >= 5 {
                    let probs = if t == 10 { &CAT6[12 - depth..] } else { CAT[t - 5] };
                    let rest = m - CAT_BASE[t - 5];
                    for (i, p) in probs.iter().enumerate() {
                        self.fixed(*p, rest >> (probs.len() - 1 - i) & 1 == 1);
                    }
                }
            }
            self.fixed(128, *v < 0);
        }
        // the end, unless there is no room for more
        let c = levels.len();
        if c < scan.len() {
            let e = &scan[c];
            if c > 0 {
                ctx = (1 + cache[e.near[0] as usize & 1023] + cache[e.near[1] as usize & 1023]) as usize >> 1;
            }
            let k = band(tx, c);
            self.counts.more_coefs[tx][uv as usize][inter as usize][k][ctx][0] += 1;
            self.put(&probs[k][ctx][0], false);
        }
    }
}

/// The blocks above and to the left.
///
/// # Safety
/// They are in the grid, and nobody writes them.
#[inline]
pub unsafe fn neighbours(g: &Grid, cols: (usize, usize), row: usize, col: usize) -> Neighbours<'_> {
    // SAFETY: by the caller.
    unsafe {
        Neighbours {
            above: (row > 0).then(|| g.at(row - 1, col)),
            left: (col > cols.0).then(|| g.at(row, col - 1)),
        }
    }
}

/// The modes above and to the left of a quarter of a block, on pictures without references.
#[inline]
pub fn key_context(near: &Neighbours, modes: &[u8; 4], i: usize) -> (u8, u8) {
    let a = if i >= 2 { modes[i - 2] } else { near.above.map_or(DC_PRED, |a| a.sub_modes[2 + i]) };
    let l = if i & 1 == 1 { modes[i - 1] } else { near.left.map_or(DC_PRED, |l| l.sub_modes[1 + i]) };
    (a, l)
}

#[inline]
pub fn nonzero_context(c: &Contexts, plane: usize, x: usize, y: usize, step: usize) -> usize {
    c.above[plane][x..x + step].iter().any(|v| *v != 0) as usize
        + c.left[plane][y..y + step].iter().any(|v| *v != 0) as usize
}

/// After a transform block; what is outside the frame counts as zero.
#[inline]
pub fn put_nonzero(
    c: &mut Contexts,
    plane: usize,
    (x0, y0): (usize, usize),
    (x, y): (usize, usize),
    step: usize,
    e: &Extent,
    nonzero: bool,
) {
    for i in 0..step {
        c.above[plane][x0 + x + i] = (nonzero && x + i < e.inside.0) as u8;
        c.left[plane][y0 + y + i] = (nonzero && y + i < e.inside.1) as u8;
    }
    // (blocks that end outside leave nothing there)
    if x + step >= e.inside.0 {
        c.above[plane][x0 + e.inside.0..(x0 + e.w4).max(x0 + e.inside.0)].fill(0);
    }
    if y + step >= e.inside.1 {
        c.left[plane][y0 + e.inside.1..(y0 + e.h4).max(y0 + e.inside.1)].fill(0);
    }
}

/// 0 DCT, 1 ADST in columns, 2 in rows, 3 both.
#[inline]
pub fn tx_type(b: &Block, plane: usize, tx: u8, x: usize, y: usize, lossless: bool) -> usize {
    if plane > 0 || tx == 3 || lossless || b.is_inter() {
        0
    } else if is_sub8x8(b.size) {
        MODE_TO_TX[b.sub_modes[y * 2 + x] as usize] as usize
    } else {
        MODE_TO_TX[b.mode as usize] as usize
    }
}
