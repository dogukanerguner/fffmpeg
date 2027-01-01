//! What the tiles of a frame say about its blocks (section 6.4).
use crate::block::*;
use crate::boolcoder::BoolDecoder;
use crate::header::{tile_offset, FrameHeader, SEG_ALT_L, SEG_REF, SEG_SKIP};
use crate::mvpred::{is_sub8x8, mode_type, At, MvSearch};
use crate::picture::Progress;
use crate::probs::*;
use crate::scan::{Entry, SCANS};
use crate::shared::Shared;
use crate::tables::*;
use fffmpeg_core::{Error, Result};

/// A coefficient that is not zero, multiplied by its quantizer.
#[derive(Clone, Copy, Debug)]
pub struct Coef {
    /// Row by row.
    pub pos: u16,
    pub value: i32,
}

/// Where a row of superblocks begins in the lists of a tile.
#[derive(Clone, Copy, Default, Debug)]
pub struct Start {
    pub blocks: usize,
    pub counts: usize,
    pub coefs: usize,
}

/// The blocks of a tile in the order of coding.
#[derive(Default)]
pub struct TileData {
    pub cols: (usize, usize),
    pub rows: (usize, usize),
    /// Positions: row and column.
    pub blocks: Vec<(u16, u16)>,
    /// For every transform block inside the frame of blocks that are not skipped: its coefficients.
    pub counts: Vec<u16>,
    pub coefs: Vec<Coef>,
    pub starts: Vec<Start>,
}

impl TileData {
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.counts.clear();
        self.coefs.clear();
        self.starts.clear();
    }
}

/// Contexts from above, for the whole width.
pub struct Above {
    pub nonzero: [Shared<u8>; 3],
    pub partition: Shared<u8>,
    pub seg_pred: Shared<u8>,
}

impl Above {
    pub fn new(mi_cols: usize) -> Above {
        let n = mi_cols.next_multiple_of(8);
        let zeros = |n| Shared::watched(n, true);
        Above { nonzero: [0; 3].map(|_| zeros(2 * n)), partition: zeros(n), seg_pred: zeros(n) }
    }
}

/// The segment of every block of a frame.
pub struct Segments {
    pub map: Shared<u8>,
    /// The rows of blocks that are known.
    pub parsed: Progress,
}

impl Segments {
    pub fn new(blocks: usize) -> Segments {
        Segments { map: Shared::watched(blocks, false), parsed: Progress::default() }
    }
}

/// What all tiles of a frame share.
pub struct FrameContext<'a> {
    pub h: &'a FrameHeader,
    pub modes: Modes,
    pub probs: &'a Probs,
    pub grid: &'a Grid,
    /// The motion of the frame before, if it counts.
    pub prev: Option<&'a Grid>,
    /// The segments the frame starts from (`None`: all 0), and where those it says go.
    pub prev_segments: Option<&'a Segments>,
    pub segments: Option<&'a Segments>,
    pub above: &'a Above,
    /// Which references can be predicted from.
    pub usable: [bool; 4],
    /// Quantizers by segment, luma or chroma, DC or AC.
    pub quant: [[[i32; 2]; 2]; 8],
    /// Filter levels by segment, reference, kind of mode (8.8.1).
    pub levels: [[[u8; 2]; 4]; 8],
    /// Whether it matters how often coefficients have which value.
    pub counted: bool,
}

/// 8.6.1
pub fn quantizers(h: &FrameHeader) -> [[[i32; 2]; 2]; 8] {
    std::array::from_fn(|s| {
        let q = h.seg.q_index(s as u8, h.quant.base);
        let depth = (h.format.bit_depth as usize - 8) / 2;
        let at = |t: &[[i32; 256]; 3], d: i8| t[depth][(q + d as i32).clamp(0, 255) as usize];
        [
            [at(&DC_QLOOKUP, h.quant.y_dc), at(&AC_QLOOKUP, 0)],
            [at(&DC_QLOOKUP, h.quant.uv_dc), at(&AC_QLOOKUP, h.quant.uv_ac)],
        ]
    })
}

/// 8.8.1
pub fn filter_levels(h: &FrameHeader) -> [[[u8; 2]; 4]; 8] {
    std::array::from_fn(|s| {
        let base = h.lf.level as i32;
        let level = match h.seg.feature(s as u8, SEG_ALT_L) {
            Some(d) if h.seg.absolute => d as i32,
            Some(d) => base + d as i32,
            None => base,
        }
        .clamp(0, 63);
        if !h.lf.delta_enabled {
            return [[level as u8; 2]; 4];
        }
        let scale = 1 << (level >> 5);
        std::array::from_fn(|r| {
            std::array::from_fn(|m| {
                let mode = if r == 0 { 0 } else { h.lf.mode_deltas[m] as i32 };
                (level + (h.lf.ref_deltas[r] as i32 + mode) * scale).clamp(0, 63) as u8
            })
        })
    })
}

fn bad(what: &str) -> Error {
    Error::invalid(format!("vp9: {what}"))
}

/// Contexts from the left, for a row of superblocks.
#[derive(Default)]
struct Left {
    nonzero: [[u8; 16]; 3],
    partition: [u8; 8],
    seg_pred: [u8; 8],
}

struct TileParser<'a, 'b, 'd> {
    f: &'b FrameContext<'a>,
    d: BoolDecoder<'d>,
    search: MvSearch<'b>,
    left: Left,
    out: &'b mut TileData,
    counts: &'b mut Counts,
    cache: [u8; 1024],
}

/// A tile that is read a row of superblocks at a time.
pub struct Tile<'a> {
    d: BoolDecoder<'a>,
    pub rows: (usize, usize),
    pub cols: (usize, usize),
}

impl<'a> Tile<'a> {
    pub fn new(h: &FrameHeader, data: &'a [u8], tile_row: usize, tile_col: usize) -> Result<Tile<'a>> {
        let row = |i| tile_offset(i, h.mi_rows(), h.tile_rows_log2);
        let col = |i| tile_offset(i, h.mi_cols(), h.tile_cols_log2);
        Ok(Tile {
            d: BoolDecoder::new(data)?,
            rows: (row(tile_row), row(tile_row + 1)),
            cols: (col(tile_col), col(tile_col + 1)),
        })
    }

    /// Reads the superblocks at block row `row` and appends them to `out`. `counts` goes up by what is
    /// in them. Waits for what the row needs of earlier frames.
    ///
    /// # Safety
    /// Nobody else reads or writes the tile's columns of what the frame writes, and the rows before
    /// were read, those of the tiles above included.
    pub unsafe fn row(&mut self, f: &FrameContext, row: usize, out: &mut TileData, counts: &mut Counts) -> Result<()> {
        let h = f.h;
        let end = (row + 8).min(self.rows.1);
        if let Some(p) = f.prev {
            p.parsed.wait(end);
        }
        if let Some(s) = f.prev_segments.filter(|_| h.seg.enabled) {
            s.parsed.wait(end);
        }
        (out.rows, out.cols) = (self.rows, self.cols);
        out.starts.push(Start { blocks: out.blocks.len(), counts: out.counts.len(), coefs: out.coefs.len() });
        let cols = self.cols;
        let search =
            MvSearch { grid: f.grid, prev: f.prev, sign_bias: h.sign_bias, high_precision: h.high_precision, cols };
        let d = self.d.clone();
        let mut p = TileParser { f, d, search, left: Left::default(), out, counts, cache: [0; 1024] };
        for col in (cols.0..cols.1).step_by(8) {
            // SAFETY: by the caller.
            unsafe { p.partition(row, col, 3)? };
        }
        self.d = p.d;
        Ok(())
    }

    /// Whether more was read than the tile has, which then were zeros.
    pub fn overrun(&self) -> bool {
        self.d.missing() > 0
    }
}

/// Bits of the extra value of the largest tokens, by their probabilities.
static CAT: [&[u8]; 5] = [&[159], &[165, 145], &[173, 148, 140], &[176, 155, 140, 135], &[180, 157, 141, 134, 130]];
static CAT6: [u8; 18] = [255, 255, 255, 255, 254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129];

impl TileParser<'_, '_, '_> {
    /// 6.4.3. All `unsafe` functions here: the position is inside the tile, whose columns nobody else writes.
    unsafe fn partition(&mut self, row: usize, col: usize, log2: usize) -> Result<()> {
        let (rows, cols) = (self.f.grid.rows, self.f.grid.cols);
        if row >= rows || col >= cols {
            return Ok(());
        }
        let n = 1 << log2;
        let half = n >> 1;
        let has_rows = row + half < rows;
        let has_cols = col + half < cols;
        // SAFETY: the array covers whole superblocks.
        let above = unsafe { self.f.above.partition.slice(col, n) };
        let ctx = partition_context(above, &self.left.partition[row & 7..], log2);
        let probs = if self.f.h.intra() { &KF_PARTITION_PROBS[ctx] } else { &self.f.probs.partition[ctx] };
        let p = match (has_rows, has_cols) {
            (true, true) => self.d.tree(&PARTITION_TREE, probs),
            (false, true) => PARTITION_HORZ + 2 * self.d.read(probs[1]) as usize,
            (true, false) => PARTITION_VERT + self.d.read(probs[2]) as usize,
            _ => PARTITION_SPLIT,
        };
        self.counts.partition[ctx][p] += 1;
        let size = SUBSIZE[p][log2];
        // SAFETY: by the caller; the positions are checked.
        unsafe {
            if log2 == 0 || p == PARTITION_NONE {
                self.block(row, col, size)?;
            } else if p == PARTITION_HORZ {
                self.block(row, col, size)?;
                if has_rows {
                    self.block(row + half, col, size)?;
                }
            } else if p == PARTITION_VERT {
                self.block(row, col, size)?;
                if has_cols {
                    self.block(row, col + half, size)?;
                }
            } else {
                for (r, c) in [(0, 0), (0, half), (half, 0), (half, half)] {
                    self.partition(row + r, col + c, log2 - 1)?;
                }
            }
            if log2 == 0 || p != PARTITION_SPLIT {
                fill(self.f.above.partition.own(col, n), n, 15 >> W4_LOG2[size as usize]);
                fill_in(&mut self.left.partition[row & 7..][..n], 15 >> H4_LOG2[size as usize]);
            }
        }
        Ok(())
    }

    /// 6.4.4
    unsafe fn block(&mut self, row: usize, col: usize, size: u8) -> Result<()> {
        let f = self.f;
        let g = f.grid;
        let fmt = f.h.format;
        let uv_size = SS_SIZE_LOOKUP[size as usize][fmt.sub_x as usize][fmt.sub_y as usize];
        if !is_sub8x8(size) && uv_size == BLOCK_INVALID {
            return Err(bad("invalid partition for the chroma format"));
        }
        // SAFETY: both were decoded before.
        let near = unsafe {
            Neighbours {
                above: (row > 0).then(|| g.at(row - 1, col)),
                left: (col > self.out.cols.0).then(|| g.at(row, col - 1)),
            }
        };
        let mut b = Block { size, ..Block::default() };
        if f.h.intra() {
            // SAFETY: by the caller.
            unsafe { self.intra_frame_info(&mut b, near, row, col) };
        } else {
            // SAFETY: by the caller.
            unsafe { self.inter_frame_info(&mut b, near, row, col)? };
        }
        b.uv_tx = if is_sub8x8(size) { 0 } else { b.tx.min(MAX_TX[uv_size as usize]) };
        b.level = f.levels[b.segment as usize][b.refs[0] as usize][mode_type(b.mode)];
        // SAFETY: by the caller.
        unsafe {
            if b.skip {
                self.clear_nonzero(&b, row, col);
            } else {
                let any = match self.f.counted {
                    true => self.residual::<true>(&b, row, col),
                    false => self.residual::<false>(&b, row, col),
                };
                if b.is_inter() && !is_sub8x8(size) && !any {
                    b.skip = true;
                    // (nothing follows for it in the lists either)
                    let n = self.transforms(&b, row, col);
                    self.out.counts.truncate(self.out.counts.len() - n);
                }
            }
            g.put(row, col, &b);
        }
        self.out.blocks.push((row as u16, col as u16));
        Ok(())
    }

    fn tx_size(&mut self, b: &Block, near: Neighbours, select: bool) -> u8 {
        let max = MAX_TX[b.size as usize];
        let mode = self.f.modes.tx_mode;
        if select && mode == 4 && max > 0 {
            let ctx = near.tx(max);
            let probs = &self.f.probs.tx[max as usize][ctx];
            let t = self.d.tree(&TX_TREES[max as usize], probs);
            self.counts.tx[max as usize][ctx][t] += 1;
            t as u8
        } else {
            max.min(mode.min(3))
        }
    }

    fn skip(&mut self, b: &Block, near: Neighbours) -> bool {
        if self.f.h.seg.feature(b.segment, SEG_SKIP).is_some() {
            return true;
        }
        let ctx = near.skip();
        let s = self.d.read(self.f.probs.skip[ctx]);
        self.counts.skip[ctx][s as usize] += 1;
        s
    }

    fn segment_id(&mut self) -> u8 {
        self.d.tree(&SEGMENT_TREE, &self.f.h.seg.tree_probs) as u8
    }

    unsafe fn put_segment(&mut self, b: &Block, row: usize, col: usize) {
        let g = self.f.grid;
        let Some(to) = self.f.segments else { return };
        for y in row..(row + H8[b.size as usize] as usize).min(g.rows) {
            let n = (W8[b.size as usize] as usize).min(g.cols - col);
            // SAFETY: inside the frame, and by the caller.
            unsafe { to.map.own(y * g.cols + col, n).write_bytes(b.segment, n) };
        }
    }

    /// 6.4.6
    unsafe fn intra_frame_info(&mut self, b: &mut Block, near: Neighbours, row: usize, col: usize) {
        if self.f.h.seg.enabled && self.f.h.seg.update_map {
            b.segment = self.segment_id();
            // SAFETY: by the caller.
            unsafe { self.put_segment(b, row, col) };
        }
        b.skip = self.skip(b, near);
        b.tx = self.tx_size(b, near, true);
        let above = near.above.map_or([DC_PRED; 2], |a| [a.sub_modes[2], a.sub_modes[3]]);
        let left = near.left.map_or([DC_PRED; 2], |l| [l.sub_modes[1], l.sub_modes[3]]);
        let mut read = |a: u8, l: u8| self.d.tree(&INTRA_MODE_TREE, &KF_Y_MODE_PROBS[a as usize][l as usize]) as u8;
        if !is_sub8x8(b.size) {
            b.sub_modes = [read(above[0], left[0]); 4];
        } else {
            let (w, h) = (1 << W4_LOG2[b.size as usize], 1 << H4_LOG2[b.size as usize]);
            for y in (0..2).step_by(h) {
                for x in (0..2).step_by(w) {
                    let a = if y > 0 { b.sub_modes[x] } else { above[x] };
                    let l = if x > 0 { b.sub_modes[y * 2] } else { left[y] };
                    let m = read(a, l);
                    spread(&mut b.sub_modes, x, y, w, h, m);
                }
            }
        }
        b.mode = b.sub_modes[3];
        b.uv_mode = self.d.tree(&INTRA_MODE_TREE, &KF_UV_MODE_PROBS[b.mode as usize]) as u8;
    }

    /// 6.4.12
    unsafe fn inter_segment(&mut self, b: &mut Block, row: usize, col: usize) {
        let s = &self.f.h.seg;
        if !s.enabled {
            return;
        }
        let g = self.f.grid;
        let (w, h) = (W8[b.size as usize] as usize, H8[b.size as usize] as usize);
        let predicted = match self.f.prev_segments {
            Some(p) => (row..(row + h).min(g.rows))
                // SAFETY: inside the map, and these rows were waited for.
                .flat_map(|y| unsafe { p.map.slice(y * g.cols + col, w.min(g.cols - col)) })
                .fold(7, |a, v| a.min(*v)),
            None => 0,
        };
        if !s.update_map {
            b.segment = predicted;
            return;
        }
        if s.temporal_update {
            // SAFETY: inside, and by the caller.
            let above = unsafe { *self.f.above.seg_pred.at(col) };
            let ctx = (above + self.left.seg_pred[row & 7]) as usize;
            let known = self.d.read(s.pred_probs[ctx]);
            b.segment = if known { predicted } else { self.segment_id() };
            // SAFETY: the array covers whole superblocks, and by the caller.
            unsafe { self.f.above.seg_pred.own(col, w).write_bytes(known as u8, w) };
            self.left.seg_pred[row & 7..][..h].fill(known as u8);
        } else {
            b.segment = self.segment_id();
        }
        // SAFETY: by the caller.
        unsafe { self.put_segment(b, row, col) };
    }

    /// 6.4.11
    unsafe fn inter_frame_info(&mut self, b: &mut Block, near: Neighbours, row: usize, col: usize) -> Result<()> {
        // SAFETY: by the caller.
        unsafe { self.inter_segment(b, row, col) };
        b.skip = self.skip(b, near);
        let reference = self.f.h.seg.feature(b.segment, SEG_REF);
        let inter = match reference {
            Some(r) => r != 0,
            None => {
                let ctx = near.is_inter();
                let v = self.d.read(self.f.probs.is_inter[ctx]);
                self.counts.is_inter[ctx][v as usize] += 1;
                v
            }
        };
        b.tx = self.tx_size(b, near, !b.skip || !inter);
        if inter {
            b.refs = match reference {
                Some(r) => [r as i8, 0],
                None => self.refs(near),
            };
            // SAFETY: by the caller.
            unsafe { self.inter_block(b, near, At { row, col, size: b.size }) }
        } else {
            self.intra_block(b);
            Ok(())
        }
    }

    /// 6.4.15
    fn intra_block(&mut self, b: &mut Block) {
        let group = SIZE_GROUP[b.size as usize] as usize;
        let mut read = || {
            let m = self.d.tree(&INTRA_MODE_TREE, &self.f.probs.y_mode[group]);
            self.counts.y_mode[group][m] += 1;
            m as u8
        };
        if !is_sub8x8(b.size) {
            b.sub_modes = [read(); 4];
        } else {
            let (w, h) = (1 << W4_LOG2[b.size as usize], 1 << H4_LOG2[b.size as usize]);
            for y in (0..2).step_by(h) {
                for x in (0..2).step_by(w) {
                    let m = read();
                    spread(&mut b.sub_modes, x, y, w, h, m);
                }
            }
        }
        b.mode = b.sub_modes[3];
        let m = self.d.tree(&INTRA_MODE_TREE, &self.f.probs.uv_mode[b.mode as usize]);
        self.counts.uv_mode[b.mode as usize][m] += 1;
        b.uv_mode = m as u8;
    }

    /// 6.4.17
    fn refs(&mut self, near: Neighbours) -> [i8; 2] {
        let p = self.f.probs;
        let (fixed, var) = self.f.h.compound_refs();
        let compound = match self.f.modes.reference {
            ReferenceMode::Single => false,
            ReferenceMode::Compound => true,
            ReferenceMode::Select => {
                let ctx = near.comp_mode(fixed);
                let v = self.d.read(p.comp_mode[ctx]);
                self.counts.comp_mode[ctx][v as usize] += 1;
                v
            }
        };
        if compound {
            let bias = self.f.h.sign_bias[fixed as usize];
            let ctx = near.comp_ref(fixed, var, bias);
            let v = self.d.read(p.comp_ref[ctx]) as usize;
            self.counts.comp_ref[ctx][v] += 1;
            if bias {
                [var[v], fixed]
            } else {
                [fixed, var[v]]
            }
        } else {
            let ctx = near.single_ref_p1();
            let v = self.d.read(p.single_ref[ctx][0]);
            self.counts.single_ref[ctx][0][v as usize] += 1;
            if !v {
                return [1, 0];
            }
            let ctx = near.single_ref_p2();
            let v = self.d.read(p.single_ref[ctx][1]);
            self.counts.single_ref[ctx][1][v as usize] += 1;
            [2 + v as i8, 0]
        }
    }

    fn inter_mode(&mut self, ctx: usize) -> u8 {
        let m = self.d.tree(&INTER_MODE_TREE, &self.f.probs.inter_mode[ctx]);
        self.counts.inter_mode[ctx][m] += 1;
        NEARESTMV + m as u8
    }

    /// 6.4.16
    unsafe fn inter_block(&mut self, b: &mut Block, near: Neighbours, at: At) -> Result<()> {
        let refs = 1 + (b.refs[1] > 0) as usize;
        let mut best = [[Mv::ZERO; 2]; 2];
        let mut ctx = 0;
        for j in 0..refs {
            let r = b.refs[j];
            if !self.f.usable[r as usize] {
                return Err(bad("reference picture that cannot be used"));
            }
            // SAFETY: by the caller.
            let (found, c) = unsafe { self.search.candidates(at, r, None) };
            best[j] = self.search.best(at, found);
            if j == 0 {
                ctx = c;
            }
        }
        let small = is_sub8x8(b.size);
        if self.f.h.seg.feature(b.segment, SEG_SKIP).is_some() {
            b.mode = ZEROMV;
            if small {
                return Err(bad("small block in a segment without residual"));
            }
        } else if !small {
            b.mode = self.inter_mode(ctx);
        }
        b.filter = self.f.h.filter;
        if b.filter == 4 {
            let ctx = near.filter();
            let v = self.d.tree(&INTERP_FILTER_TREE, &self.f.probs.interp_filter[ctx]);
            self.counts.interp_filter[ctx][v] += 1;
            b.filter = v as u8;
        }
        if !small {
            let mut mv = [Mv::ZERO; 2];
            for j in 0..refs {
                mv[j] = self.vector(b.mode, best[j], best[j][0])?;
            }
            b.mvs = [mv; 4];
            return Ok(());
        }
        let (w, h) = (1 << W4_LOG2[b.size as usize], 1 << H4_LOG2[b.size as usize]);
        for y in (0..2).step_by(h) {
            for x in (0..2).step_by(w) {
                b.mode = self.inter_mode(ctx);
                let mut mv = [Mv::ZERO; 2];
                let mut near = [[Mv::ZERO; 2]; 2];
                if b.mode == NEARESTMV || b.mode == NEARMV {
                    for j in 0..refs {
                        // SAFETY: by the caller.
                        near[j] = unsafe { self.search.sub8x8(at, b.refs[j], j, y * 2 + x, &b.mvs) };
                    }
                }
                for j in 0..refs {
                    mv[j] = self.vector(b.mode, near[j], best[j][0])?;
                }
                spread(&mut b.mvs, x, y, w, h, mv);
            }
        }
        Ok(())
    }

    /// 6.4.18, 6.4.19
    fn vector(&mut self, mode: u8, near: [Mv; 2], best: Mv) -> Result<Mv> {
        match mode {
            NEARESTMV => return Ok(near[0]),
            NEARMV => return Ok(near[1]),
            ZEROMV => return Ok(Mv::ZERO),
            _ => {}
        }
        let hp = self.f.h.high_precision && best.small();
        let joint = self.d.tree(&MV_JOINT_TREE, &self.f.probs.mv_joint);
        self.counts.mv_joint[joint] += 1;
        let row = if joint >= 2 { self.component(0, hp) } else { 0 };
        let col = if joint & 1 == 1 { self.component(1, hp) } else { 0 };
        let (row, col) = (best.row as i32 + row, best.col as i32 + col);
        if row.abs().max(col.abs()) >= 1 << 14 {
            return Err(bad("motion vector out of range"));
        }
        Ok(Mv { row: row as i16, col: col as i16 })
    }

    /// 6.4.20
    fn component(&mut self, i: usize, hp: bool) -> i32 {
        let p = &self.f.probs.mv[i];
        let c = &mut self.counts.mv[i];
        let d = &mut self.d;
        let sign = d.read(p.sign);
        c.sign[sign as usize] += 1;
        let class = d.tree(&MV_CLASS_TREE, &p.class);
        c.class[class] += 1;
        let v;
        if class == 0 {
            let int = d.read(p.class0) as usize;
            c.class0[int] += 1;
            let fr = d.tree(&MV_FR_TREE, &p.class0_fr[int]);
            c.class0_fr[int][fr] += 1;
            let h = !hp || d.read(p.class0_hp);
            c.class0_hp[h as usize] += 1;
            v = int << 3 | fr << 1 | h as usize;
        } else {
            let mut int = 0;
            for i in 0..class {
                let bit = d.read(p.bits[i]) as usize;
                c.bits[i][bit] += 1;
                int |= bit << i;
            }
            let fr = d.tree(&MV_FR_TREE, &p.fr);
            c.fr[fr] += 1;
            let h = !hp || d.read(p.hp);
            c.hp[h as usize] += 1;
            v = (2 << (class + 2)) + (int << 3 | fr << 1 | h as usize);
        }
        let mag = v as i32 + 1;
        if sign {
            -mag
        } else {
            mag
        }
    }

    /// The transform blocks inside the frame a block has.
    fn transforms(&self, b: &Block, row: usize, col: usize) -> usize {
        (0..3)
            .map(|plane| {
                let e = Extent::new(self.f, b, plane, row, col);
                e.inside.0.div_ceil(1 << e.tx) * e.inside.1.div_ceil(1 << e.tx)
            })
            .sum()
    }

    unsafe fn clear_nonzero(&mut self, b: &Block, row: usize, col: usize) {
        for plane in 0..3 {
            let e = Extent::new(self.f, b, plane, row, col);
            // SAFETY: the array covers whole superblocks, and by the caller.
            unsafe { fill(self.f.above.nonzero[plane].own(e.x4, e.w4), e.w4, 0) };
            fill_in(&mut self.left.nonzero[plane][e.y4 & 15 >> e.sub_y..][..e.h4], 0);
        }
    }

    /// 6.4.21 without the prediction; whether there is any coefficient.
    unsafe fn residual<const COUNT: bool>(&mut self, b: &Block, row: usize, col: usize) -> bool {
        let mut any = false;
        let inter = b.is_inter();
        let lossless = self.f.h.lossless();
        for plane in 0..3 {
            let e = Extent::new(self.f, b, plane, row, col);
            let tx = e.tx as usize;
            let step = 1 << tx;
            // SAFETY: the array covers whole superblocks, and its columns belong to the caller.
            let above = unsafe {
                let n = e.w4.max(step);
                std::slice::from_raw_parts_mut(self.f.above.nonzero[plane].own(e.x4, n), n)
            };
            let mut left = [0u8; 16];
            let y0 = e.y4 & 15 >> e.sub_y;
            copy_few(&self.left.nonzero[plane][y0..][..e.h4], &mut left);
            let quant = self.f.quant[b.segment as usize][(plane > 0) as usize];
            for y in (0..e.inside.1).step_by(step) {
                for x in (0..e.inside.0).step_by(step) {
                    let tx_type = if plane > 0 || tx == 3 || lossless {
                        0
                    } else if tx == 0 {
                        if inter {
                            0
                        } else {
                            MODE_TO_TX[if is_sub8x8(b.size) { b.sub_modes[y * 2 + x] } else { b.mode } as usize]
                        }
                    } else {
                        MODE_TO_TX[b.mode as usize]
                    };
                    let ctx = any_set(above, x, tx) + any_set(&left, y, tx);
                    let nonzero = self.tokens::<COUNT>(tx, tx_type as usize, plane > 0, inter, ctx, quant);
                    any |= nonzero;
                    set_all(above, x, tx, nonzero);
                    set_all(&mut left, y, tx, nonzero);
                }
            }
            // (what is outside the frame counts as zero)
            for v in &mut above[e.inside.0.min(e.w4)..e.w4] {
                *v = 0;
            }
            if e.inside.1 < e.h4 {
                left[e.inside.1..e.h4].fill(0);
            }
            copy_few(&left[..e.h4], &mut self.left.nonzero[plane][y0..]);
        }
        any
    }

    /// 6.4.24
    #[inline]
    fn tokens<const COUNT: bool>(
        &mut self,
        tx: usize,
        tx_type: usize,
        uv: bool,
        inter: bool,
        ctx: usize,
        quant: [i32; 2],
    ) -> bool {
        let probs = self.f.probs.coef[tx][uv as usize][inter as usize].as_flattened();
        let token_counts = self.counts.token[tx][uv as usize][inter as usize].as_flattened_mut();
        let more_counts = self.counts.more_coefs[tx][uv as usize][inter as usize].as_flattened_mut();
        let depth = self.f.h.format.bit_depth as usize;
        // (a copy, which can stay in registers)
        let mut d = self.d.clone();
        let scan = SCANS[tx][tx_type];
        self.out.coefs.reserve(1024);
        let out: &mut [_; 1024] = self.out.coefs.spare_capacity_mut().first_chunk_mut().unwrap();
        let mut n = 0;
        let mut c = 0;
        let mut at = ctx;
        let mut q = quant[0];
        let cache = &mut self.cache;
        // where a coefficient's probabilities are
        let place = |cache: &[u8; 1024], e: &Entry| {
            let near = 1 + cache[e.near[0] as usize & 1023] + cache[e.near[1] as usize & 1023];
            e.band as usize + (near as usize >> 1)
        };
        'all: loop {
            let more = d.read(probs[at][0]);
            if COUNT {
                more_counts[at][more as usize] += 1;
            }
            if !more {
                break;
            }
            while !d.read(probs[at][1]) {
                if COUNT {
                    token_counts[at][0] += 1;
                }
                cache[scan[c].pos as usize & 1023] = 0;
                q = quant[1];
                c += 1;
                let Some(e) = scan.get(c) else { break 'all };
                at = place(cache, e);
            }
            let p = probs[at][2];
            let large = d.read(p);
            if COUNT {
                token_counts[at][1 + large as usize] += 1;
            }
            let (v, energy) = if large { large_value(&mut d, &PARETO[p as usize], depth) } else { (1, 1) };
            let pos = scan[c].pos;
            cache[pos as usize & 1023] = energy;
            let v = v.wrapping_mul(q) >> (tx == 3) as u32;
            q = quant[1];
            let v = if d.read(128) { -v } else { v };
            let value = if depth == 8 { v as i16 as i32 } else { v };
            out[n & 1023].write(Coef { pos, value });
            n += 1;
            c += 1;
            let Some(e) = scan.get(c) else { break };
            at = place(cache, e);
        }
        self.d = d;
        // SAFETY: there is room, and so many were written: one at most for each place in the scan.
        unsafe { self.out.coefs.set_len(self.out.coefs.len() + n) };
        self.out.counts.push(n as u16);
        c > 0
    }
}

/// A coefficient of two or more, and what it counts in contexts.
#[inline(always)]
fn large_value(d: &mut BoolDecoder, t: &[u8; 8], depth: usize) -> (i32, u8) {
    if !d.read(t[0]) {
        if !d.read(t[1]) {
            (2, 2)
        } else {
            (3 + d.read(t[2]) as i32, 3)
        }
    } else if !d.read(t[3]) {
        (if !d.read(t[4]) { 5 + extra(d, CAT[0]) } else { 7 + extra(d, CAT[1]) }, 4)
    } else {
        let v = if !d.read(t[5]) {
            if !d.read(t[6]) {
                11 + extra(d, CAT[2])
            } else {
                19 + extra(d, CAT[3])
            }
        } else if !d.read(t[7]) {
            35 + extra(d, CAT[4])
        } else {
            67 + extra(d, &CAT6[12 - depth..])
        };
        (v, 5)
    }
}

/// Whether any of the `1 << tx` entries from `at` on is set.
#[inline(always)]
fn any_set(v: &[u8], at: usize, tx: usize) -> usize {
    let v = &v[at..];
    (match tx {
        0 => v[0] != 0,
        1 => v[..2] != [0; 2],
        2 => v[..4] != [0; 4],
        _ => v[..8] != [0; 8],
    }) as usize
}

#[inline(always)]
fn set_all(v: &mut [u8], at: usize, tx: usize, to: bool) {
    let v = &mut v[at..];
    match tx {
        0 => v[0] = to as u8,
        1 => v[..2].copy_from_slice(&[to as u8; 2]),
        2 => v[..4].copy_from_slice(&[to as u8; 4]),
        _ => v[..8].copy_from_slice(&[to as u8; 8]),
    }
}

#[inline]
fn extra(d: &mut BoolDecoder, probs: &[u8]) -> i32 {
    probs.iter().fold(0, |v, p| v << 1 | d.read(*p) as i32)
}

/// Sets a few bytes, 1, 2, 4, 8 or 16 as a rule.
///
/// # Safety
/// They are the caller's alone.
#[inline(always)]
unsafe fn fill(at: *mut u8, n: usize, v: u8) {
    // SAFETY: by the caller.
    unsafe {
        match n {
            1 => at.write(v),
            2 => at.cast::<[u8; 2]>().write([v; 2]),
            4 => at.cast::<[u8; 4]>().write([v; 4]),
            8 => at.cast::<[u8; 8]>().write([v; 8]),
            16 => at.cast::<[u8; 16]>().write([v; 16]),
            _ => at.write_bytes(v, n),
        }
    }
}

/// Copies 1, 2, 4, 8 or 16 bytes to the start of a slice.
#[inline(always)]
fn copy_few(from: &[u8], to: &mut [u8]) {
    fn n<const N: usize>(from: &[u8], to: &mut [u8]) {
        if let (Some(f), Some(t)) = (from.first_chunk::<N>(), to.first_chunk_mut::<N>()) {
            *t = *f;
        }
    }
    match from.len() {
        1 => n::<1>(from, to),
        2 => n::<2>(from, to),
        4 => n::<4>(from, to),
        8 => n::<8>(from, to),
        _ => n::<16>(from, to),
    }
}

#[inline(always)]
fn fill_in(to: &mut [u8], v: u8) {
    // SAFETY: the slice is borrowed.
    unsafe { fill(to.as_mut_ptr(), to.len(), v) }
}

/// Sets the quarters a part of a small block covers.
#[inline]
pub fn spread<T: Copy>(to: &mut [T; 4], x: usize, y: usize, w: usize, h: usize, v: T) {
    for j in y..y + h {
        for i in x..x + w {
            to[j * 2 + i] = v;
        }
    }
}

/// What a block covers in one plane, in units of 4 samples.
pub struct Extent {
    pub sub_y: u8,
    pub x4: usize,
    pub y4: usize,
    pub w4: usize,
    pub h4: usize,
    /// Of width and height, what is inside the frame.
    pub inside: (usize, usize),
    pub tx: u8,
}

impl Extent {
    #[inline]
    pub fn of(h: &FrameHeader, b: &Block, plane: usize, row: usize, col: usize) -> Extent {
        let (sub_x, sub_y) = if plane > 0 { (h.format.sub_x, h.format.sub_y) } else { (0, 0) };
        let (x4, y4) = (2 * col >> sub_x, 2 * row >> sub_y);
        let w4 = (2 * W8[b.size as usize] as usize) >> sub_x;
        let h4 = (2 * H8[b.size as usize] as usize) >> sub_y;
        let inside = (w4.min((2 * h.mi_cols() >> sub_x) - x4), h4.min((2 * h.mi_rows() >> sub_y) - y4));
        Extent { sub_y, x4, y4, w4, h4, inside, tx: if plane > 0 { b.uv_tx } else { b.tx } }
    }
    #[inline]
    fn new(f: &FrameContext, b: &Block, plane: usize, row: usize, col: usize) -> Extent {
        Extent::of(f.h, b, plane, row, col)
    }
}
