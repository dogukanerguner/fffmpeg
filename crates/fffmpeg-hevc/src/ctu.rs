//! Slice data: the syntax of coding tree units (H.265 clause 7.3.8) with prediction and
//! reconstruction as it is read.
use crate::cabac::*;
use crate::filter::{Filter, Lines};
use crate::inter::{Area, Block, NO_BLOCK};
use crate::intra::Edges;
use crate::pic::{Motion, Picture, Pixel, Shared};
use crate::ps::{Layout, Pps, RangeTools, Sps};
use crate::slice::{SliceHeader, SliceType};
use crate::transform::{add_changed, Changes, Coeffs, Residual, Transform};
use fffmpeg_core::{Error, Result};
use fffmpeg_h264::cabac::{Cabac as Engine, State};
use std::ops::Range;
use std::sync::Arc;

pub const MODE_INTER: u8 = 0;
pub const MODE_INTRA: u8 = 1;
/// Not decoded yet.
pub const MODE_NONE: u8 = 2;

/// Sample adaptive offset of a block in one plane.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sao {
    /// 0 off, 1 band, 2 edge.
    pub kind: u8,
    /// First band, or the direction of the edge.
    pub class: u8,
    pub offset: [i16; 4],
}

/// What is known about a coding block.
// (a word: it is written at once)
#[derive(Clone, Copy, Debug)]
#[repr(C, align(4))]
pub struct Coded {
    pub mode: u8,
    pub skipped: bool,
    pub depth: u8,
    pub qp: i8,
}

impl Coded {
    const NONE: Coded = Coded { mode: MODE_NONE, skipped: false, depth: 0, qp: 0 };
}

/// What is known about the blocks of the picture being decoded.
pub struct Info {
    pub cb_w: usize,
    pub unit_w: usize,
    /// By smallest coding block.
    pub cbs: Vec<Coded>,
    /// The loop filters leave the samples alone (lossless or PCM blocks).
    pub untouched: Vec<bool>,
    pub any_untouched: bool,
    /// By 4x4 block: intra prediction mode; a transform block with coefficients; edges at the
    /// left (1 prediction, 2 transform block) and at the top.
    pub intra_mode: Vec<u8>,
    pub coded: Vec<bool>,
    pub edge_v: Vec<u8>,
    pub edge_h: Vec<u8>,
    /// By coding tree block: address of the slice, its header, sample adaptive offset.
    pub slice_addr: Vec<u32>,
    pub header: Vec<u16>,
    pub sao: Vec<[Sao; 3]>,
    pub headers: Vec<Arc<SliceHeader>>,
    /// State behind the last slice segment and behind the second block of the last row.
    pub after_segment: Option<(Contexts, i32)>,
    after_second: Option<Contexts>,
    /// Coding tree blocks decoded: all, and by row; rows that are complete and filtered.
    pub done: usize,
    row_done: Vec<usize>,
    pub rows: usize,
}

impl Info {
    pub fn new(s: &Sps) -> Info {
        let cb_w = s.width >> s.log2_min_cb;
        let cbs = cb_w * (s.height >> s.log2_min_cb);
        let unit_w = s.width / 4;
        let units = unit_w * (s.height / 4);
        let ctbs = s.ctb_w * s.ctb_h;
        Info {
            cb_w,
            unit_w,
            cbs: vec![Coded::NONE; cbs],
            untouched: vec![false; cbs],
            any_untouched: false,
            intra_mode: vec![1; units],
            coded: vec![false; units],
            edge_v: vec![0; units],
            edge_h: vec![0; units],
            slice_addr: vec![u32::MAX; ctbs],
            header: vec![0; ctbs],
            sao: vec![[Sao::default(); 3]; ctbs],
            headers: Vec::new(),
            after_segment: None,
            after_second: None,
            done: 0,
            row_done: vec![0; s.ctb_h],
            rows: 0,
        }
    }

    pub fn fits(&self, s: &Sps) -> bool {
        self.cb_w == s.width >> s.log2_min_cb
            && self.cbs.len() == self.cb_w * (s.height >> s.log2_min_cb)
            && self.unit_w == s.width / 4
            && self.sao.len() == s.ctb_w * s.ctb_h
            && self.row_done.len() == s.ctb_h
    }

    /// Say of a coding tree block that is missing what makes the filters leave it alone.
    pub fn forget(&mut self, s: &Sps, cx: usize, cy: usize) {
        fn area(log2: u32, (cx, cy): (usize, usize), size: (usize, usize), mut f: impl FnMut(Range<usize>)) {
            for y in cy << log2..((cy + 1) << log2).min(size.1) {
                f(y * size.0 + (cx << log2)..y * size.0 + ((cx + 1) << log2).min(size.0));
            }
        }
        area(s.log2_ctb - s.log2_min_cb, (cx, cy), (self.cb_w, s.height >> s.log2_min_cb), |r| {
            self.cbs[r.clone()].fill(Coded { mode: MODE_INTER, ..Coded::NONE });
            self.untouched[r].fill(false);
        });
        area(s.log2_ctb - 2, (cx, cy), (self.unit_w, s.height / 4), |r| {
            self.coded[r.clone()].fill(false);
            self.edge_v[r.clone()].fill(0);
            self.edge_h[r].fill(0);
        });
        let ctb = cy * s.ctb_w + cx;
        self.header[ctb] = 0;
        self.sao[ctb] = [Sao::default(); 3];
    }

    pub fn reset(&mut self) {
        self.cbs.fill(Coded::NONE);
        self.untouched.fill(false);
        self.any_untouched = false;
        self.coded.fill(false);
        self.edge_v.fill(0);
        self.edge_h.fill(0);
        self.slice_addr.fill(u32::MAX);
        self.sao.fill([Sao::default(); 3]);
        self.headers.clear();
        self.after_segment = None;
        self.after_second = None;
        self.done = 0;
        self.row_done.fill(0);
        self.rows = 0;
    }
}

/// A reference picture of a slice.
#[derive(Clone)]
pub struct Reference {
    pub pic: Arc<Picture>,
    pub poc: i32,
    pub long_term: bool,
}

/// Buffers of a decoding thread for one kind of samples.
pub struct Scratch<P> {
    coeffs: Box<Coeffs>,
    /// The residual of the last luma block, for the prediction of those of chroma.
    luma: Box<[i16; 1024]>,
    pub blocks: Box<[Block; 3]>,
    pub area: Box<Area<P>>,
    edges: Box<Edges>,
    pub lines: Lines<P>,
}

impl<P: Pixel> Scratch<P> {
    pub fn new() -> Scratch<P> {
        Scratch {
            coeffs: Box::new([0; 2048]),
            luma: Box::new([0; 1024]),
            blocks: Box::new([NO_BLOCK; 3]),
            area: vec![P::default(); std::mem::size_of::<Area<u8>>()].try_into().unwrap_or_else(|_| unreachable!()),
            edges: Box::new(Edges { left: [0; 129], top: [0; 129] }),
            lines: Lines::new(),
        }
    }
}

/// All a slice is decoded with but the picture.
pub struct SliceInput<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub layout: &'a Layout,
    pub header: &'a SliceHeader,
    pub refs: &'a [Vec<Reference>; 2],
    pub poc: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    Whole,
    /// 2NxN, Nx2N, NxN, 2NxnU, 2NxnD, nLx2N, nRx2N
    Rows,
    Columns,
    Quarters,
    RowsUp,
    RowsDown,
    ColumnsLeft,
    ColumnsRight,
}

/// The coding unit being decoded.
#[derive(Clone, Copy)]
pub struct Cu {
    pub x: usize,
    pub y: usize,
    pub log2: u32,
    pub part: Part,
    intra: bool,
    lossless: bool,
    luma_modes: [u8; 4],
    /// By quarter in 4:4:4, else the first; and whether that is the mode of luma.
    chroma_modes: [u8; 4],
    chroma_as_luma: [bool; 4],
    max_depth: u32,
}

pub struct SliceDecoder<'a, P: Pixel> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    layout: &'a Layout,
    pub h: &'a SliceHeader,
    pub refs: &'a [Vec<Reference>; 2],
    /// The samples of the references, which are of the same kind as `planes`.
    pub ref_planes: [Vec<&'a [Shared<P>; 3]>; 2],
    pub poc: i32,
    /// No reference picture comes after the current one.
    pub no_backward: bool,
    pub pic: &'a Picture,
    /// Those of `pic`.
    pub planes: &'a [Shared<P>; 3],
    pub info: &'a mut Info,
    pub(crate) cabac: Cabac<'a>,
    /// The current coding tree block in raster and in tile scan.
    ctb: usize,
    ctb_ts: usize,
    /// It has been started on.
    begun: bool,
    /// Whether the blocks to the left, above, to the upper right and to the upper left are
    /// decoded, in this slice and in this tile.
    around: [bool; 4],
    /// QP of the last coding unit, and of the current one.
    qp: i32,
    cu_qp: i32,
    qp_pred: i32,
    qp_delta_read: bool,
    qp_delta: i32,
    /// The next quantisation group is the first of a slice, a tile or a row with its own state.
    qp_fresh: bool,
    qp_c: [i32; 2],
    /// What `qp_c` was computed from.
    qp_c_from: Option<(i32, (i32, i32))>,
    /// Offset of the chroma quantisers a coding unit has chosen, and whether one of the
    /// current group has.
    chroma_offset: (i32, i32),
    chroma_offset_read: bool,
    /// Residuals need more than what version 1 of the standard has.
    extended: bool,
    /// How much of the luma residual the current chroma block gets, in eighths.
    luma_part: i32,
    pub scratch: &'a mut Scratch<P>,
    scans: &'static Scans,
}

/// Scan orders of 4x4 and 8x8 positions (diagonal), and of 2x2, 4x4, 8x8 by kind.
struct Scans {
    /// [diagonal, horizontal, vertical][log2]
    order: [[Vec<(u8, u8)>; 4]; 3],
    /// `sigCtx` of the coefficients of a 4x4 block, by kind of scan and position in it: for
    /// blocks inside a larger one by which neighbours have coefficients (right 1, below 2),
    /// and last for a transform block of 4x4.
    significant: [[[u8; 16]; 5]; 3],
    /// Where in `order` a position (y * 8 + x) comes.
    place: [[[u8; 64]; 4]; 3],
    /// The positions (y * 4 + x) of a 4x4 block in their order.
    inside: [[u8; 16]; 3],
}

fn scans() -> &'static Scans {
    static S: std::sync::OnceLock<Scans> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let raster = |log2: u32| -> Vec<(u8, u8)> {
            (0..1u8 << log2).flat_map(|y| (0..1u8 << log2).map(move |x| (x, y))).collect()
        };
        /// `ctxIdxMap`
        const SMALL: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];
        let order: [[Vec<(u8, u8)>; 4]; 3] = [
            std::array::from_fn(|l| crate::ps::diagonal(l as u32)),
            std::array::from_fn(|l| raster(l as u32)),
            std::array::from_fn(|l| raster(l as u32).into_iter().map(|(x, y)| (y, x)).collect()),
        ];
        let context = |near: usize, (x, y): (u8, u8)| match near {
            0 if x + y == 0 => 2,
            0 => (x + y < 3) as u8,
            1 if y == 0 => 2,
            1 => (y == 1) as u8,
            2 if x == 0 => 2,
            2 => (x == 1) as u8,
            3 => 2,
            _ => SMALL[(y * 4 + x) as usize],
        };
        let significant =
            std::array::from_fn(|s| std::array::from_fn(|n| std::array::from_fn(|k| context(n, order[s][2][k]))));
        let mut place = [[[0; 64]; 4]; 3];
        for (order, place) in order.iter().zip(&mut place) {
            for (order, place) in order.iter().zip(place) {
                for (i, (x, y)) in order.iter().enumerate() {
                    place[(y * 8 + x) as usize] = i as u8;
                }
            }
        }
        let inside = std::array::from_fn(|s| std::array::from_fn(|k| order[s][2][k].1 * 4 + order[s][2][k].0));
        Scans { order, significant, place, inside }
    })
}

fn invalid(what: &str) -> Error {
    Error::invalid(format!("hevc: {what}"))
}

/// Set a rectangle in a map with `stride` entries a row.
// (it is mostly small and a power of two wide: copies of a fixed size need no call)
#[inline(always)]
pub fn paint<T: Copy>(map: &mut [T], stride: usize, (w, h): (usize, usize), v: T) {
    #[inline(always)]
    fn rows<T: Copy, const W: usize>(map: &mut [T], stride: usize, h: usize, v: T) {
        for r in 0..h {
            *map[r * stride..].first_chunk_mut::<W>().expect("inside the map") = [v; W];
        }
    }
    match w {
        1 => rows::<T, 1>(map, stride, h, v),
        2 => rows::<T, 2>(map, stride, h, v),
        4 => rows::<T, 4>(map, stride, h, v),
        8 => rows::<T, 8>(map, stride, h, v),
        _ => (0..h).for_each(|r| map[r * stride..][..w].fill(v)),
    }
}

/// Order of 4x4 blocks inside a coding tree block.
#[inline]
fn z_order(x: usize, y: usize) -> u8 {
    /// The bits of a number, one place apart.
    const SPREAD: [u8; 16] = [0, 1, 4, 5, 16, 17, 20, 21, 64, 65, 68, 69, 80, 81, 84, 85];
    SPREAD[x >> 2 & 15] | SPREAD[y >> 2 & 15] << 1
}

impl<'a, P: Pixel> SliceDecoder<'a, P> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input: &SliceInput<'a>,
        data: &'a SliceData,
        ref_planes: [Vec<&'a [Shared<P>; 3]>; 2],
        pic: &'a Picture,
        planes: &'a [Shared<P>; 3],
        info: &'a mut Info,
        scratch: &'a mut Scratch<P>,
    ) -> SliceDecoder<'a, P> {
        let h = input.header;
        SliceDecoder {
            sps: input.sps,
            pps: input.pps,
            layout: input.layout,
            h,
            refs: input.refs,
            ref_planes,
            poc: input.poc,
            no_backward: input.refs.iter().flatten().all(|r| r.poc <= input.poc),
            pic,
            planes,
            info,
            scratch,
            cabac: Cabac::new(data, h.data_offset),
            ctb: 0,
            ctb_ts: 0,
            begun: false,
            around: [false; 4],
            qp: h.qp,
            cu_qp: h.qp,
            qp_pred: h.qp,
            qp_delta_read: false,
            qp_delta: 0,
            qp_fresh: true,
            qp_c: [0; 2],
            qp_c_from: None,
            chroma_offset: (0, 0),
            chroma_offset_read: false,
            extended: input.sps.range != RangeTools::default()
                || input.pps.log2_max_transform_skip > 2
                || input.pps.cross_component,
            luma_part: 0,
            scans: scans(),
        }
    }

    fn fresh_contexts(&self) -> Contexts {
        let init = match (self.h.kind, self.h.cabac_init_flag) {
            (SliceType::I, _) => 0,
            (SliceType::P, false) | (SliceType::B, true) => 1,
            _ => 2,
        };
        init_contexts(init, self.h.qp)
    }

    /// The contexts a row of blocks begins with in a stream for wavefronts.
    fn row_contexts(&self, x: usize, y: usize) -> Contexts {
        let size = 1i32 << self.sps.log2_ctb;
        let (px, py) = ((x as i32) * size, (y as i32) * size);
        if self.available(px, py, px + size, py - size) {
            if let Some(c) = self.info.after_second {
                return c;
            }
        }
        self.fresh_contexts()
    }

    /// Decode the slice segment.
    pub fn run(&mut self) -> Result<()> {
        let r = self.blocks();
        if let (Err(_), Some(addr)) = (&r, self.info.slice_addr.get_mut(self.ctb)) {
            // the block it ended in counts as missing, unless it is that of another slice
            if self.begun {
                *addr = u32::MAX;
            }
        }
        r
    }

    /// The samples of plane `c` from (x, y) on, to the end of the `h`-th row.
    #[inline]
    pub fn samples(&mut self, c: usize, x: usize, y: usize, h: usize) -> &mut [P] {
        let w = self.pic.size[c].0;
        // SAFETY: these rows are being decoded and so not published; the only slice of them,
        // as it borrows the decoder.
        unsafe { self.planes[c].get_mut(y * w + x..(y + h) * w) }
    }

    /// Count the current coding tree block, and filter the rows that are complete with it.
    fn block_done(&mut self) {
        let cy = self.ctb / self.sps.ctb_w;
        self.info.done += 1;
        self.info.row_done[cy] += 1;
        while self.info.row_done.get(self.info.rows) == Some(&self.sps.ctb_w) {
            let f = Filter { sps: self.sps, pps: self.pps, layout: self.layout, info: self.info, pic: self.pic };
            f.row_done(self.planes, self.info.rows, &mut self.scratch.lines);
            self.info.rows += 1;
        }
    }

    fn blocks(&mut self) -> Result<()> {
        let (s, l) = (self.sps, self.layout);
        let total = l.ts_to_rs.len();
        let header = self.info.headers.len() as u16 - 1;
        self.ctb_ts = l.rs_to_ts[self.h.segment_addr] as usize;
        let mut start = true;
        loop {
            self.ctb = l.ts_to_rs[self.ctb_ts] as usize;
            let (cx, cy) = (self.ctb % s.ctb_w, self.ctb / s.ctb_w);
            self.look_around(cx as isize, cy as isize);
            let tile = l.tile_id[self.ctb];
            let new_tile = self.ctb_ts == 0 || l.tile_id[l.ts_to_rs[self.ctb_ts - 1] as usize] != tile;
            let row_start = cx == 0 || l.tile_id[self.ctb - 1] != tile;
            let new_row = self.pps.entropy_sync && row_start;
            self.begun = false;
            if self.info.slice_addr[self.ctb] != u32::MAX {
                return Err(invalid("block coded twice"));
            }
            self.info.slice_addr[self.ctb] = self.h.slice_addr as u32;
            self.info.header[self.ctb] = header;
            self.begun = true;
            // SAFETY: the row of this block is not published yet.
            unsafe { self.pic.slice_of.get_mut(self.ctb..self.ctb + 1)[0] = header };
            if start {
                self.cabac.ctx = match self.info.after_segment {
                    _ if new_tile => self.fresh_contexts(),
                    _ if new_row => self.row_contexts(cx, cy),
                    Some((c, _)) if self.h.dependent => c,
                    _ => self.fresh_contexts(),
                };
                if let (true, Some((_, qp))) = (self.h.dependent, self.info.after_segment) {
                    self.qp = qp;
                    self.qp_fresh = false;
                }
            } else if new_tile || new_row {
                if !self.cabac.terminate() {
                    return Err(invalid("substream does not end"));
                }
                self.cabac.start(self.cabac.position());
                self.cabac.ctx = if new_tile { self.fresh_contexts() } else { self.row_contexts(cx, cy) };
            }
            self.qp_fresh |= new_tile || new_row;
            start = false;
            if self.h.sao[0] || self.h.sao[1] {
                self.sao(cx, cy);
            }
            self.quadtree(cx << s.log2_ctb, cy << s.log2_ctb, s.log2_ctb, 0)?;
            if self.cabac.overrun() {
                return Err(invalid("slice data ends early"));
            }
            self.block_done();
            self.begun = false;
            let end = self.cabac.terminate();
            if self.pps.entropy_sync {
                let second = cx > 0 && l.tile_id[self.ctb - 1] == tile && (cx == 1 || l.tile_id[self.ctb - 2] != tile);
                if second {
                    self.info.after_second = Some(self.cabac.ctx);
                }
            }
            self.ctb_ts += 1;
            if end {
                self.info.after_segment = Some((self.cabac.ctx, self.qp));
                return Ok(());
            }
            if self.ctb_ts == total {
                return Err(invalid("slice goes on behind the picture"));
            }
        }
    }

    /// Is the block at (xn, yn) decoded, and in the slice and the tile of the block at
    /// (xc, yc) (6.4.1)?
    #[inline]
    pub fn available(&self, xc: i32, yc: i32, xn: i32, yn: i32) -> bool {
        if xn < 0 || yn < 0 || xn >= self.sps.width as i32 || yn >= self.sps.height as i32 {
            return false;
        }
        let l = self.sps.log2_ctb;
        let at = ((xn >> l) - (xc >> l), (yn >> l) - (yc >> l));
        match at {
            (0, 0) => {
                let m = (1 << l) - 1;
                z_order((xn & m) as usize, (yn & m) as usize) <= z_order((xc & m) as usize, (yc & m) as usize)
            }
            (-1, 0) => self.around[0],
            (0, -1) => self.around[1],
            (1, -1) => self.around[2],
            (-1, -1) => self.around[3],
            _ => false,
        }
    }

    /// Can the samples right to the left of (x, y) be used (`beside`), and those right above? The
    /// corner of a block is enough: what lies along these edges in the same coding tree block
    /// was decoded before.
    #[inline(always)]
    pub fn beside(&self, x: usize) -> bool {
        x & ((1 << self.sps.log2_ctb) - 1) != 0 || self.around[0]
    }

    #[inline(always)]
    pub fn above(&self, y: usize) -> bool {
        y & ((1 << self.sps.log2_ctb) - 1) != 0 || self.around[1]
    }

    /// ... and the one to the upper left?
    #[inline(always)]
    pub fn corner(&self, x: usize, y: usize) -> bool {
        let m = (1 << self.sps.log2_ctb) - 1;
        match (x & m != 0, y & m != 0) {
            (true, true) => true,
            (false, true) => self.around[0],
            (true, false) => self.around[1],
            (false, false) => self.around[3],
        }
    }

    /// Find out which neighbours of the coding tree block can be used.
    fn look_around(&mut self, cx: isize, cy: isize) {
        let (w, tile) = (self.sps.ctb_w as isize, self.layout.tile_id[self.ctb]);
        self.around = [(-1, 0), (0, -1), (1, -1), (-1, -1)].map(|(dx, dy)| {
            let (x, y) = (cx + dx, cy + dy);
            if x < 0 || y < 0 || x >= w {
                return false;
            }
            let n = (y * w + x) as usize;
            self.info.slice_addr[n] == self.h.slice_addr as u32
                && self.layout.tile_id[n] == tile
                && self.layout.rs_to_ts[n] < self.ctb_ts as u32
        });
    }

    #[inline]
    fn cb_at(&self, x: usize, y: usize) -> usize {
        (y >> self.sps.log2_min_cb) * self.info.cb_w + (x >> self.sps.log2_min_cb)
    }

    pub fn mode_at(&self, x: usize, y: usize) -> u8 {
        self.info.cbs[self.cb_at(x, y)].mode
    }

    // ------------------------------------------------------------------ sample adaptive offset

    fn sao(&mut self, cx: usize, cy: usize) {
        let same = |d: &Self, n: usize| {
            d.info.slice_addr[n] == d.h.slice_addr as u32 && d.layout.tile_id[n] == d.layout.tile_id[d.ctb]
        };
        if cx > 0 && same(self, self.ctb - 1) && self.cabac.bin(SAO_MERGE) {
            self.info.sao[self.ctb] = self.info.sao[self.ctb - 1];
            return;
        }
        let up = self.ctb.wrapping_sub(self.sps.ctb_w);
        if cy > 0 && same(self, up) && self.cabac.bin(SAO_MERGE) {
            self.info.sao[self.ctb] = self.info.sao[up];
            return;
        }
        let mut out = [Sao::default(); 3];
        for c in 0..self.sps.planes() {
            if !self.h.sao[(c > 0) as usize] {
                continue;
            }
            if c < 2 {
                out[c].kind = if !self.cabac.bin(SAO_TYPE) { 0 } else { 1 + self.cabac.bypass() as u8 };
            } else {
                (out[2].kind, out[2].class) = (out[1].kind, out[1].class);
            }
            if out[c].kind == 0 {
                continue;
            }
            let depth = if c == 0 { self.sps.bit_depth_luma } else { self.sps.bit_depth_chroma } as u32;
            let max = (1 << (depth.min(10) - 5)) - 1;
            let mut offset = [0i16; 4];
            for o in &mut offset {
                while *o < max && self.cabac.bypass() {
                    *o += 1;
                }
            }
            if out[c].kind == 1 {
                for o in &mut offset {
                    if *o != 0 && self.cabac.bypass() {
                        *o = -*o;
                    }
                }
                out[c].class = self.cabac.bypass_bits(5) as u8;
            } else {
                offset[2] = -offset[2];
                offset[3] = -offset[3];
                if c < 2 {
                    out[c].class = self.cabac.bypass_bits(2) as u8;
                }
            }
            out[c].offset = offset.map(|o| o << self.pps.log2_sao_scale[(c > 0) as usize]);
        }
        self.info.sao[self.ctb] = out;
    }

    // ------------------------------------------------------------------ coding units

    fn quadtree(&mut self, x: usize, y: usize, log2: u32, depth: u32) -> Result<()> {
        let s = self.sps;
        let size = 1usize << log2;
        let split = if x + size <= s.width && y + size <= s.height && log2 > s.log2_min_cb {
            let deeper = |d: &Self, back: usize| d.info.cbs[d.cb_at(x, y) - back].depth as u32 > depth;
            let ctx =
                (self.beside(x) && deeper(self, 1)) as usize + (self.above(y) && deeper(self, self.info.cb_w)) as usize;
            self.cabac.bin(SPLIT_CU + ctx)
        } else {
            log2 > s.log2_min_cb
        };
        if log2 + self.pps.diff_cu_qp_delta_depth >= s.log2_ctb {
            self.qp_delta_read = false;
            self.qp_delta = 0;
            self.start_qp_group(x, y);
        }
        if self.h.cu_chroma_qp_offset && log2 + self.pps.diff_cu_chroma_qp_offset_depth >= s.log2_ctb {
            self.chroma_offset_read = false;
        }
        if split {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                if x + dx < s.width && y + dy < s.height {
                    self.quadtree(x + dx, y + dy, log2 - 1, depth + 1)?;
                }
            }
            return Ok(());
        }
        self.coding_unit(x, y, log2, depth)
    }

    /// Prediction of the quantiser for a quantisation group (8.6.1).
    fn start_qp_group(&mut self, x: usize, y: usize) {
        let before = if self.qp_fresh { self.h.qp } else { self.qp };
        // Groups nest: the outer one begins where its first inner one does, and `qp` is only
        // changed by coding units, so doing this twice is harmless.
        let (at, m) = (self.cb_at(x, y), (1 << self.sps.log2_ctb) - 1);
        // in the same coding tree block, where all that came before is in the same slice
        let left = if x & m != 0 { self.info.cbs[at - 1].qp as i32 } else { before };
        let up = if y & m != 0 { self.info.cbs[at - self.info.cb_w].qp as i32 } else { before };
        self.qp_pred = (left + up + 1) >> 1;
        self.set_qp();
    }

    fn set_qp(&mut self) {
        let offset = 6 * (self.sps.bit_depth_luma as i32 - 8);
        // (a remainder, but this is done often and divisions are slow)
        let mut qp = self.qp_pred + self.qp_delta + 52 + 2 * offset;
        while qp >= 52 + offset {
            qp -= 52 + offset;
        }
        let qp = qp - offset;
        self.cu_qp = qp;
        // (the quantisers of chroma follow from it)
        let from = Some((qp, self.chroma_offset));
        if self.qp_c_from == from {
            return;
        }
        self.qp_c_from = from;
        let offset = 6 * (self.sps.bit_depth_chroma as i32 - 8);
        let of = |o: i32| {
            let i = (qp + o).clamp(-offset, 57);
            offset + chroma_qp(self.sps.chroma_format_idc, i)
        };
        let (cb, cr) = self.chroma_offset;
        self.qp_c = [
            of(self.pps.cb_qp_offset + self.h.cb_qp_offset + cb),
            of(self.pps.cr_qp_offset + self.h.cr_qp_offset + cr),
        ];
    }

    fn coding_unit(&mut self, x: usize, y: usize, log2: u32, depth: u32) -> Result<()> {
        let s = self.sps;
        let size = 1usize << log2;
        let mut cu = Cu {
            x,
            y,
            log2,
            part: Part::Whole,
            intra: self.h.kind == SliceType::I,
            lossless: self.pps.transquant_bypass && self.cabac.bin(TRANSQUANT_BYPASS),
            luma_modes: [1; 4],
            chroma_modes: [1; 4],
            chroma_as_luma: [false; 4],
            max_depth: 0,
        };
        let mut skip = false;
        let (at, cb_w) = (self.cb_at(x, y), self.info.cb_w);
        if !cu.intra {
            let ctx = (self.beside(x) && self.info.cbs[at - 1].skipped) as usize
                + (self.above(y) && self.info.cbs[at - cb_w].skipped) as usize;
            skip = self.cabac.bin(CU_SKIP + ctx);
            if !skip {
                cu.intra = self.cabac.bin(PRED_MODE);
            }
        }
        // (the modes of the parts of this unit look at each other as inside one unit)
        let min = s.log2_min_cb;
        let cbs = 1usize << (log2 - min);
        let mode = if cu.intra { MODE_INTRA } else { MODE_INTER };
        let mut coded = Coded { mode, skipped: skip, depth: depth as u8, qp: self.cu_qp as i8 };
        paint(&mut self.info.cbs[at..], cb_w, (cbs, cbs), coded);
        if cu.intra {
            let (units, w) = (size / 4, self.info.unit_w);
            let unit = y / 4 * w + x / 4;
            paint(&mut self.info.intra_mode[unit..], w, (units, units), 1);
            // SAFETY: blocks of this picture that are not published yet.
            let motion = unsafe { self.pic.motion.get_mut(unit..unit + (units - 1) * w + units) };
            paint(motion, w, (units, units), Motion::NONE);
        }
        self.mark_edges(&cu, x, y, size);
        let mut pcm = false;
        if skip {
            self.prediction_unit(&cu, x, y, size, size, 0, true)?;
        } else {
            if !cu.intra || log2 == min {
                cu.part = self.part_mode(cu.intra, log2);
            }
            let mut root = true;
            if cu.intra {
                if let Some(p) = s.pcm.filter(|p| cu.part == Part::Whole && (p.log2_min..=p.log2_max).contains(&log2)) {
                    pcm = self.cabac.terminate();
                    if pcm {
                        self.pcm_samples(x, y, size, p.depth_luma as u32, p.depth_chroma as u32)?;
                    }
                }
                if !pcm {
                    self.intra_modes(&mut cu);
                }
                cu.max_depth = s.max_th_depth_intra + (cu.part == Part::Quarters) as u32;
            } else {
                let merged = self.prediction_units(&cu)?;
                if !(cu.part == Part::Whole && merged) {
                    root = self.cabac.bin(RQT_ROOT_CBF);
                }
                cu.max_depth = s.max_th_depth_inter;
            }
            if root && !pcm {
                self.transform_tree(&cu, x, y, x, y, log2, 0, 0, [(s.chroma_format_idc != 0) as u8; 2])?;
            }
        }
        if cu.lossless || pcm && s.pcm.is_some_and(|p| p.no_loop_filter) {
            self.info.any_untouched = true;
            paint(&mut self.info.untouched[at..], cb_w, (cbs, cbs), true);
        }
        if self.cu_qp as i8 != coded.qp {
            coded.qp = self.cu_qp as i8;
            paint(&mut self.info.cbs[at..], cb_w, (cbs, cbs), coded);
        }
        self.qp = self.cu_qp;
        self.qp_fresh = false;
        Ok(())
    }

    /// Note the left and the top edge of a block for the deblocking filter.
    fn mark_edges(&mut self, cu: &Cu, x: usize, y: usize, size: usize) {
        // (the strongest kind)
        let kind = 2;
        let (inside, unit) = ((x > cu.x, y > cu.y), size == 1 << cu.log2);
        if self.h.deblocking_disabled {
            return;
        }
        let w = self.info.unit_w;
        let at = y / 4 * w + x / 4;
        // Only edges of coding units can be those of slices and tiles.
        let crosses = |d: &Self, xn: i32, yn: i32| {
            if xn < 0 || yn < 0 {
                return false;
            }
            let l = d.sps.log2_ctb;
            let n = (yn as usize >> l) * d.sps.ctb_w + (xn as usize >> l);
            (d.h.loop_filter_across || d.info.slice_addr[n] == d.h.slice_addr as u32)
                && (d.pps.loop_filter_across_tiles || d.layout.tile_id[n] == d.layout.tile_id[d.ctb])
        };
        let m = (1usize << self.sps.log2_ctb) - 1;
        if x % 8 == 0 && (inside.0 || unit && (x & m != 0 || crosses(self, x as i32 - 1, y as i32))) {
            paint(&mut self.info.edge_v[at..], w, (1, size / 4), kind);
        }
        if y % 8 == 0 && (inside.1 || unit && (y & m != 0 || crosses(self, x as i32, y as i32 - 1))) {
            paint(&mut self.info.edge_h[at..], w, (size / 4, 1), kind);
        }
    }

    fn part_mode(&mut self, intra: bool, log2: u32) -> Part {
        if self.cabac.bin(PART_MODE) {
            return Part::Whole;
        }
        if intra {
            return Part::Quarters;
        }
        let rows = self.cabac.bin(PART_MODE + 1);
        if log2 == self.sps.log2_min_cb {
            return match rows {
                true => Part::Rows,
                false if log2 == 3 => Part::Columns,
                false if self.cabac.bin(PART_MODE + 2) => Part::Columns,
                false => Part::Quarters,
            };
        }
        if !self.sps.amp || self.cabac.bin(PART_MODE + 3) {
            return if rows { Part::Rows } else { Part::Columns };
        }
        match (rows, self.cabac.bypass()) {
            (true, false) => Part::RowsUp,
            (true, true) => Part::RowsDown,
            (false, false) => Part::ColumnsLeft,
            (false, true) => Part::ColumnsRight,
        }
    }

    fn pcm_samples(&mut self, x: usize, y: usize, size: usize, luma: u32, chroma: u32) -> Result<()> {
        let data = self.cabac.data();
        let at = self.cabac.position();
        let ((across, down), planes) = (self.sps.sub(1), self.sps.planes());
        let bits = size * size * luma as usize + (planes - 1) * ((size >> across) * (size >> down)) * chroma as usize;
        let end = at + bits.div_ceil(8);
        let bytes = data.get(at..end).ok_or_else(|| invalid("PCM samples end early"))?;
        let mut r = fffmpeg_core::bits::BitReader::new(bytes);
        for c in 0..planes {
            let (depth, full) = match c {
                0 => (luma, self.sps.bit_depth_luma as u32),
                _ => (chroma, self.sps.bit_depth_chroma as u32),
            };
            let (across, down) = self.sps.sub(c);
            for row in 0..size >> down {
                for p in &mut self.samples(c, x >> across, (y >> down) + row, 1)[..size >> across] {
                    *p = P::new((r.read(depth)? << (full - depth)) as i32);
                }
            }
        }
        self.cabac.start(end);
        Ok(())
    }

    // ------------------------------------------------------------------ intra prediction modes

    fn intra_modes(&mut self, cu: &mut Cu) {
        let parts = if cu.part == Part::Quarters { 4 } else { 1 };
        let size = (1usize << cu.log2) / if parts == 4 { 2 } else { 1 };
        let mut known = [false; 4];
        for k in known.iter_mut().take(parts) {
            *k = self.cabac.bin(PREV_INTRA_LUMA);
        }
        for i in 0..parts {
            let (x, y) = (cu.x + size * (i & 1), cu.y + size * (i >> 1));
            let index = if known[i] {
                if !self.cabac.bypass() {
                    0
                } else {
                    1 + self.cabac.bypass() as u32
                }
            } else {
                self.cabac.bypass_bits(5)
            };
            let near = |d: &Self, xn: usize, yn: usize| -> u8 {
                if d.mode_at(xn, yn) != MODE_INTRA {
                    return 1;
                }
                d.info.intra_mode[yn / 4 * d.info.unit_w + xn / 4]
            };
            let a = if self.beside(x) { near(self, x - 1, y) } else { 1 };
            // (the one above only counts inside the coding tree block)
            let b = if y & ((1 << self.sps.log2_ctb) - 1) != 0 { near(self, x, y - 1) } else { 1 };
            let mut likely = if a == b {
                if a < 2 {
                    [0, 1, 26]
                } else {
                    [a, 2 + (a + 29) % 32, 2 + (a - 2 + 1) % 32]
                }
            } else {
                [
                    a,
                    b,
                    if a != 0 && b != 0 {
                        0
                    } else if a != 1 && b != 1 {
                        1
                    } else {
                        26
                    },
                ]
            };
            let mode = if known[i] {
                likely[index as usize]
            } else {
                likely.sort_unstable();
                likely.iter().fold(index as u8, |m, l| m + (m >= *l) as u8)
            };
            cu.luma_modes[i] = mode;
            let units = size / 4;
            let (at, w) = (y / 4 * self.info.unit_w + x / 4, self.info.unit_w);
            paint(&mut self.info.intra_mode[at..], w, (units, units), mode);
        }
        if parts == 1 {
            cu.luma_modes = [cu.luma_modes[0]; 4];
        }
        let format = self.sps.chroma_format_idc;
        let count = match format {
            0 => 0,
            3 => parts,
            _ => 1,
        };
        for i in 0..count {
            let luma = cu.luma_modes[i];
            cu.chroma_as_luma[i] = !self.cabac.bin(INTRA_CHROMA);
            let mode = if cu.chroma_as_luma[i] {
                luma
            } else {
                match [0, 26, 10, 1][self.cabac.bypass_bits(2) as usize] {
                    m if m == luma => 34,
                    m => m,
                }
            };
            cu.chroma_modes[i] = if format == 2 { MODE_422[mode as usize] } else { mode };
        }
        if count == 1 {
            (cu.chroma_modes, cu.chroma_as_luma) = ([cu.chroma_modes[0]; 4], [cu.chroma_as_luma[0]; 4]);
        }
    }

    // ------------------------------------------------------------------ transform units

    /// `parent`: whether the block above in the tree has coefficients of Cb, Cr (in 4:2:2 one
    /// bit each for the upper and the lower of two squares).
    #[allow(clippy::too_many_arguments)]
    fn transform_tree(
        &mut self,
        cu: &Cu,
        x: usize,
        y: usize,
        base_x: usize,
        base_y: usize,
        log2: u32,
        depth: u32,
        index: usize,
        parent: [u8; 2],
    ) -> Result<()> {
        let s = self.sps;
        let quarters = cu.intra && cu.part == Part::Quarters && depth == 0;
        let split = if log2 <= s.log2_max_tb && log2 > s.log2_min_tb && depth < cu.max_depth && !quarters {
            self.cabac.bin(SPLIT_TRANSFORM + 5 - log2 as usize)
        } else {
            let inter = s.max_th_depth_inter == 0 && !cu.intra && cu.part != Part::Whole && depth == 0;
            log2 > s.log2_max_tb || quarters || inter
        };
        let format = s.chroma_format_idc;
        let mut chroma = [0u8; 2];
        for (c, p) in chroma.iter_mut().zip(parent) {
            // (4x4 luma blocks share the chroma of their parent, unless there is as much of it)
            *c = if p == 0 || log2 == 2 && format != 3 {
                p
            } else {
                let ctx = if depth < 4 { CBF_CHROMA + depth as usize } else { CBF_CHROMA_DEEP };
                let first = self.cabac.bin(ctx) as u8;
                if format == 2 && (!split || log2 == 3) {
                    first | (self.cabac.bin(ctx) as u8) << 1
                } else {
                    first
                }
            };
        }
        let any_chroma = chroma != [0; 2];
        if split {
            let half = 1usize << (log2 - 1);
            for i in 0..4 {
                let (xs, ys) = (x + half * (i & 1), y + half * (i >> 1));
                self.transform_tree(cu, xs, ys, x, y, log2 - 1, depth + 1, i, chroma)?;
            }
            return Ok(());
        }
        let luma =
            if cu.intra || depth != 0 || any_chroma { self.cabac.bin(CBF_LUMA + (depth == 0) as usize) } else { true };
        if depth > 0 {
            self.mark_edges(cu, x, y, 1 << log2);
        }
        if (luma || any_chroma) && self.pps.cu_qp_delta && !self.qp_delta_read {
            self.read_qp_delta()?;
        }
        if any_chroma && self.h.cu_chroma_qp_offset && !cu.lossless && !self.chroma_offset_read {
            self.read_chroma_offset();
        }
        let part = if cu.part == Part::Quarters {
            let half = (1usize << cu.log2) / 2;
            (x >= cu.x + half) as usize + 2 * (y >= cu.y + half) as usize
        } else {
            0
        };
        let mode = cu.luma_modes[part];
        if cu.intra {
            self.predict_intra(cu, 0, x, y, log2, mode);
        }
        if luma {
            let units = (1usize << log2) / 4;
            let (at, w) = (y / 4 * self.info.unit_w + x / 4, self.info.unit_w);
            paint(&mut self.info.coded[at..], w, (units, units), true);
            self.residual(cu, 0, x, y, log2, mode)?;
        }
        let (xc, yc, log2c) = match log2 {
            _ if format == 0 => return Ok(()),
            _ if format == 3 => (x, y, log2),
            2 if index == 3 => (base_x, base_y, 2),
            2 => return Ok(()),
            _ => (x, y, log2 - 1),
        };
        // (all quarters have the same mode where they have the chroma in common)
        let mode = cu.chroma_modes[part];
        let from_luma = self.pps.cross_component && format == 3 && luma && (!cu.intra || cu.chroma_as_luma[part]);
        if from_luma {
            let n = 1usize << (2 * log2);
            self.scratch.luma[..n].copy_from_slice(&self.scratch.coeffs[..n]);
        }
        for c in 0..2 {
            self.luma_part = if from_luma { self.read_luma_part(c) } else { 0 };
            for half in 0..1 + (format == 2) as usize {
                // (4:2:2 has all lines: those of chroma count as those of luma)
                let yc = yc + (half << log2c);
                if cu.intra {
                    self.predict_intra(cu, c + 1, xc, yc, log2c, mode);
                }
                if chroma[c] >> half & 1 != 0 {
                    self.residual(cu, c + 1, xc, yc, log2c, mode)?;
                } else if self.luma_part != 0 {
                    self.scratch.coeffs[..1 << (2 * log2c)].fill(0);
                    let r = Residual { log2: log2c, kind: Transform::None, reach: 1 };
                    self.add_changed(c + 1, xc, yc, r, Changes::default());
                }
            }
        }
        self.luma_part = 0;
        Ok(())
    }

    /// `cross_comp_pred()`: the factor for Cb or Cr.
    fn read_luma_part(&mut self, c: usize) -> i32 {
        let mut v = 0;
        while v < 4 && self.cabac.bin(RES_SCALE_ABS + 4 * c + v) {
            v += 1;
        }
        match v {
            0 => 0,
            _ if self.cabac.bin(RES_SCALE_SIGN + c) => -(1 << (v - 1)),
            _ => 1 << (v - 1),
        }
    }

    /// `chroma_qp_offset()`
    fn read_chroma_offset(&mut self) {
        let list = &self.pps.chroma_qp_offsets;
        self.chroma_offset = (0, 0);
        if self.cabac.bin(CU_CHROMA_QP_OFFSET) {
            let mut i = 0;
            while i + 1 < list.len() && self.cabac.bin(CU_CHROMA_QP_OFFSET_IDX) {
                i += 1;
            }
            self.chroma_offset = list[i];
        }
        self.chroma_offset_read = true;
        self.set_qp();
    }

    /// Add the residual in `scratch.coeffs` with what the range extensions do to it.
    fn add_changed(&mut self, c: usize, x: usize, y: usize, r: Residual, by: Changes) {
        let (across, down) = self.sps.sub(c);
        let depth = if c == 0 { self.sps.bit_depth_luma } else { self.sps.bit_depth_chroma } as u32;
        let stride = self.pic.size[c].0;
        let at = (y >> down) * stride + (x >> across);
        // SAFETY: as in `samples`.
        let dst = unsafe { self.planes[c].get_mut(at..((y >> down) + (1 << r.log2)) * stride) };
        let part = (c > 0 && self.luma_part != 0).then_some(self.luma_part);
        let luma = part.map(|p| (&self.scratch.luma[..], p, self.sps.bit_depth_luma as u32));
        add_changed(dst, stride, &mut self.scratch.coeffs, r, depth, Changes { luma, ..by });
    }

    fn read_qp_delta(&mut self) -> Result<()> {
        let mut v = 0;
        while v < 5 && self.cabac.bin(CU_QP_DELTA + (v > 0) as usize) {
            v += 1;
        }
        if v == 5 {
            v += self.cabac.exp_golomb(0).min(1 << 16) as i32;
        }
        let offset = 3 * (self.sps.bit_depth_luma as i32 - 8);
        if v > 26 + offset {
            return Err(invalid("QP delta"));
        }
        self.qp_delta = if v != 0 && self.cabac.bypass() { -v } else { v };
        self.qp_delta_read = true;
        self.set_qp();
        Ok(())
    }

    /// `x`, `y` in luma samples; the block has `1 << log2` samples of its plane a side.
    fn predict_intra(&mut self, cu: &Cu, c: usize, x: usize, y: usize, log2: u32, mode: u8) {
        let (across, down) = self.sps.sub(c);
        let n = 1usize << log2;
        let (px, py) = (x >> across, y >> down);
        let stride = self.pic.size[c].0;
        let depth = if c == 0 { self.sps.bit_depth_luma } else { self.sps.bit_depth_chroma } as u32;
        // the row above, which may be filtered by now, and those of the block
        let log2_ctb = self.sps.log2_ctb - down;
        let above: &[P] = match py {
            0 => &[],
            // SAFETY (both): rows that are not published, or were not a moment ago when the
            // lines behind them were decoded; nobody writes to them now.
            _ if py & ((1 << log2_ctb) - 1) == 0 && self.scratch.lines.rows >= py >> log2_ctb => {
                self.scratch.lines.line_above(c, py >> log2_ctb, stride)
            }
            _ => unsafe { self.planes[c].get((py - 1) * stride..py * stride) },
        };
        let rows = unsafe { self.planes[c].get(py * stride..((py + 2 * n) * stride).min(self.planes[c].len())) };
        let (xi, yi) = (x as i32, y as i32);
        // (where a slice begins in the middle of a row, the block above is that of another slice
        // and the one to its right need not be)
        let gap =
            |d: &Self| !d.available(xi, yi, xi, yi - 1) && d.available(xi, yi, xi + ((n as i32) << across), yi - 1);
        if self.pps.constrained_intra_pred || !self.around[1] && gap(self) {
            let e = self.patchy_edges(c, (x, y), n, above, rows);
            *self.scratch.edges = e;
        } else {
            // Blocks are decoded in such an order that of those along an edge the first few are
            // there and the rest are not.
            let run = |sub: u32, usable: &dyn Fn(i32) -> bool| {
                let step = 4usize >> sub;
                if !usable(0) {
                    return 0;
                }
                let mut there = n;
                while there < 2 * n && usable((there << sub) as i32) {
                    there += step;
                }
                there
            };
            let left = run(down, &|d| self.available(xi, yi, xi - 1, yi + d));
            let top = run(across, &|d| self.available(xi, yi, xi + d, yi - 1));
            let corner = self.available(xi, yi, xi - 1, yi - 1);
            let e = &mut *self.scratch.edges;
            for (i, v) in e.left[1..=left].iter_mut().enumerate() {
                *v = rows[i * stride + px - 1].get() as u16;
            }
            if top > 0 {
                for (v, p) in e.top[1..=top].iter_mut().zip(&above[px..px + top]) {
                    *v = p.get() as u16;
                }
            }
            // what is missing is what comes before it on the way from the lower left to the
            // upper right, or the first sample there is
            let at_corner = match (corner, left, top) {
                (true, ..) => above[px - 1].get() as u16,
                (_, 1.., _) => e.left[1],
                (_, _, 1..) => e.top[1],
                _ => 1 << (depth - 1),
            };
            (e.left[0], e.top[0]) = (at_corner, at_corner);
            let (l, t) = (e.left[left], e.top[top]);
            e.left[left + 1..=2 * n].fill(l);
            e.top[top + 1..=2 * n].fill(t);
        }
        let e = &mut self.scratch.edges;
        if (c == 0 || self.sps.chroma_format_idc == 3) && !self.sps.range.no_smoothing {
            e.smooth(log2, mode, c == 0 && self.sps.strong_intra_smoothing, depth);
        }
        let plain = cu.lossless && self.sps.range.implicit_rdpcm && mode != 1;
        // SAFETY: as in `samples`; the slices above are not used any more.
        let dst = unsafe { self.planes[c].get_mut(py * stride + px..(py + n) * stride) };
        P::predict_intra(dst, stride, e, log2, mode, c == 0 && n < 32 && !plain, depth);
    }

    /// The edges of a block at (x, y) in luma samples where blocks between others may be
    /// missing (8.4.4.2.2).
    fn patchy_edges(&self, c: usize, (x, y): (usize, usize), n: usize, above: &[P], rows: &[P]) -> Edges {
        let (across, down) = self.sps.sub(c);
        let (px, stride) = (x >> across, self.pic.size[c].0);
        let depth = if c == 0 { self.sps.bit_depth_luma } else { self.sps.bit_depth_chroma } as u32;
        let (xi, yi) = (x as i32, y as i32);
        let limit = self.pps.constrained_intra_pred;
        let usable = |xn: i32, yn: i32| {
            self.available(xi, yi, xn, yn) && !(limit && self.mode_at(xn as usize, yn as usize) != MODE_INTRA)
        };
        // from the lower left up to the corner and on to the upper right
        let mut line = [None; 129];
        let n = n as i32;
        for i in (0..2 * n).step_by(4 >> down) {
            if usable(xi - 1, yi + (i << down)) {
                for i in i..i + (4 >> down) {
                    line[(2 * n - 1 - i) as usize] = Some(rows[i as usize * stride + px - 1]);
                }
            }
        }
        for i in (0..2 * n).step_by(4 >> across) {
            if usable(xi + (i << across), yi - 1) {
                for i in i..i + (4 >> across) {
                    line[(2 * n + 1 + i) as usize] = Some(above[px + i as usize]);
                }
            }
        }
        if usable(xi - 1, yi - 1) {
            line[2 * n as usize] = Some(above[px - 1]);
        }
        // the first sample there is stands for all before it, then each gap repeats the last
        let mut last = line.iter().flatten().next().map_or(1 << (depth - 1), |v| v.get() as u16);
        let mut e = Edges { left: [0; 129], top: [0; 129] };
        for (i, v) in line[..=4 * n as usize].iter().enumerate() {
            last = v.map_or(last, |v| v.get() as u16);
            let i = i as i32 - 2 * n;
            if i <= 0 {
                e.left[-i as usize] = last;
            }
            if i >= 0 {
                e.top[i as usize] = last;
            }
        }
        e
    }

    // ------------------------------------------------------------------ residuals

    /// `residual_coding()`, scaling, transformation, and adding it to the prediction.
    #[inline]
    fn residual(&mut self, cu: &Cu, c: usize, x: usize, y: usize, log2: u32, mode: u8) -> Result<()> {
        match (self.cabac.bmi, self.extended) {
            (true, false) => self.residual_with::<true, false>(cu, c, x, y, log2, mode),
            (false, false) => self.residual_with::<false, false>(cu, c, x, y, log2, mode),
            (true, true) => self.residual_with::<true, true>(cu, c, x, y, log2, mode),
            (false, true) => self.residual_with::<false, true>(cu, c, x, y, log2, mode),
        }
    }

    /// `BMI`: the processor has BMI2 and LZCNT. `EXTENDED`: with the range extensions.
    fn residual_with<const BMI: bool, const EXTENDED: bool>(
        &mut self,
        cu: &Cu,
        c: usize,
        x: usize,
        y: usize,
        log2: u32,
        mode: u8,
    ) -> Result<()> {
        const LEVELS: [i32; 6] = [40, 45, 51, 57, 64, 72];
        let s = self.sps;
        let n = 1usize << log2;
        let chroma = c > 0;
        let largest = if EXTENDED { self.pps.log2_max_transform_skip } else { 2 };
        let skip = self.pps.transform_skip
            && !cu.lossless
            && log2 <= largest
            && self.cabac.bin(TRANSFORM_SKIP + chroma as usize);
        // without a transform: are the residuals differences, down or across?
        let (mut differences, plain) = (None, EXTENDED && (skip || cu.lossless));
        if plain && !cu.intra {
            if s.range.explicit_rdpcm && self.cabac.bin(EXPLICIT_RDPCM + chroma as usize) {
                differences = Some(self.cabac.bin(EXPLICIT_RDPCM_DIR + chroma as usize));
            }
        } else if plain && s.range.implicit_rdpcm && (mode == 10 || mode == 26) {
            differences = Some(mode == 26);
        }
        // the last coefficient
        let (offset, shift) =
            if chroma { (15, log2 - 2) } else { (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2) };
        let mut prefix = [0u32; 2];
        for (p, base) in prefix.iter_mut().zip([LAST_X, LAST_Y]) {
            while *p < 2 * log2 - 1 && self.cabac.bin(base + (offset + (*p >> shift)) as usize) {
                *p += 1;
            }
        }
        let mut last = [0usize; 2];
        for (l, p) in last.iter_mut().zip(prefix) {
            *l = if p > 3 {
                let bits = (p >> 1) - 1;
                ((2 + (p & 1)) << bits) as usize + self.cabac.bypass_bits(bits) as usize
            } else {
                p as usize
            };
        }
        let scan = match mode {
            _ if !cu.intra || !(log2 == 2 || log2 == 3 && (!chroma || s.chroma_format_idc == 3)) => 0,
            6..=14 => 2,
            22..=30 => 1,
            _ => 0,
        };
        if scan == 2 {
            last.swap(0, 1);
        }
        let scans = self.scans;
        let (blocks, inside) = (&scans.order[scan][log2 as usize - 2], &scans.inside[scan]);
        let place = |log2: usize, x: usize, y: usize| scans.place[scan][log2][(y * 8 + x) & 63] as usize;
        let last_block = place(log2 as usize - 2, last[0] >> 2, last[1] >> 2);
        let last_pos = place(2, last[0] & 3, last[1] & 3);

        let qp = if chroma { self.qp_c[c - 1] } else { self.cu_qp + 6 * (s.bit_depth_luma as i32 - 8) };
        let depth = if chroma { s.bit_depth_chroma } else { s.bit_depth_luma } as u32;
        let level = LEVELS[qp as usize % 6] << (qp / 6);
        let down = depth + log2 - 5;
        let list = s.scaling_list.as_deref().map(|l| self.pps.scaling_list.as_deref().unwrap_or(l));
        let matrix = c + if cu.intra { 0 } else { 3 };
        let factors: Option<&[u8]> = list.map(|l| match log2 {
            2 => &l.m4[matrix][..],
            3 => &l.m8[matrix][..],
            4 => &l.m16[matrix][..],
            _ => &l.m32[matrix][..],
        });
        let factors = factors.filter(|_| !(EXTENDED && skip && log2 > 2));
        // a level in place of the coefficient, with the factor of its frequency (16: flat)
        let (level, round) = (level as i64, 1i64 << (down - 1));
        let scale = |v: i32, m: i64| ((v as i16 as i64 * m * level + round) >> down).clamp(-32768, 32767) as i16;
        // most levels are 1 or -1
        let ones = if cu.lossless { [1, -1] } else { [scale(1, 16), scale(-1, 16)] };
        let flat = factors.is_none() || cu.lossless;
        let coeffs = &mut self.scratch.coeffs[..n * n];
        // (small ones without a call)
        match log2 {
            2 => coeffs[..16].fill(0),
            // (nothing else is looked at then)
            _ if !EXTENDED && !skip && !cu.lossless && last == [0, 0] => coeffs[..16].fill(0),
            3 => coeffs[..64].fill(0),
            _ => coeffs.fill(0),
        }
        // (copies that can stay in registers)
        let mut e = self.cabac.engine.local();
        let ctx = &mut self.cabac.ctx;
        // by rows of 4x4 blocks, one bit each
        let mut coded = [0u8; 9];
        let mut greater1_state = 1usize;
        // rows and columns with coefficients
        let mut reach = 0usize;
        // one context for the significance of all coefficients
        let alone = plain && s.range.skip_context;
        let hiding = self.pps.sign_data_hiding && !cu.lossless && differences.is_none();
        // the counter that sets the first Rice parameter
        let counter = RICE + 2 * !chroma as usize + plain as usize;
        let adaptive = EXTENDED && s.range.persistent_rice;
        for i in (0..=last_block).rev() {
            let (bx, by) = (blocks[i].0 as usize, blocks[i].1 as usize);
            let near = coded[by & 7] as usize >> (bx + 1) & 1 | (coded[(by & 7) + 1] as usize >> bx & 1) << 1;
            let mut infer = false;
            let here = if i < last_block && i > 0 {
                infer = true;
                e.decode_x::<BMI>(&mut ctx[CODED_SUB_BLOCK + (near != 0) as usize + 2 * chroma as usize]) != 0
            } else {
                true
            };
            if !here {
                continue;
            }
            coded[by & 7] |= 1 << bx;
            let mut found = [0u8; 16];
            let mut count = 0;
            let mut from = 15i32;
            if i == last_block {
                found[0] = last_pos as u8;
                count = 1;
                from = last_pos as i32 - 1;
            }
            let table = &scans.significant[scan][if log2 == 2 { 4 } else { near }];
            let base = SIG_COEFF
                + if chroma { 27 } else { 0 }
                + match log2 {
                    2 => 0,
                    3 if chroma => 9,
                    _ if chroma => 12,
                    3 => (if scan == 0 { 9 } else { 15 }) + if i > 0 { 3 } else { 0 },
                    _ => 21 + if i > 0 { 3 } else { 0 },
                };
            let (table, base) =
                if EXTENDED && alone { (&[0; 16], SIG_COEFF_SKIP + chroma as usize) } else { (table, base) };
            // (more than are used, so that no index needs a check)
            let set = <&mut [State; 16]>::try_from(&mut ctx[base..base + 16]).expect("16");
            // Flags in a row often have the same context: then its state stays in a register, as
            // each decision would have to wait for the one before to be stored and loaded again.
            let runs: &[(i32, usize)] = match near {
                _ if log2 == 2 || EXTENDED && alone => &[],
                3 => &[(1, 2)],
                0 if scan == 0 => &[(6, 0), (1, 1)],
                _ => &[],
            };
            let mut k = from;
            for &(last, context) in runs {
                let mut state = set[context];
                while k >= last {
                    let bit = e.decode_reg_x::<BMI>(&mut state) as usize;
                    found[count & 15] = k as u8;
                    count += bit;
                    k -= 1;
                }
                set[context] = state;
            }
            while k > 0 {
                let bit = e.decode_x::<BMI>(&mut set[table[k as usize & 15] as usize & 15]) as usize;
                found[count & 15] = k as u8;
                count += bit;
                k -= 1;
            }
            if from >= 0 {
                // nothing else in a block that is coded: the first is there without a flag
                let bit = if infer && count == 0 {
                    1
                } else {
                    // (the DC coefficient has a context of its own)
                    let at = match (log2, i) {
                        _ if EXTENDED && alone => base,
                        (2, _) => base + table[0] as usize,
                        (_, 0) => SIG_COEFF + if chroma { 27 } else { 0 },
                        _ => base + table[0] as usize,
                    };
                    e.decode_x::<BMI>(&mut ctx[at]) as usize
                };
                found[count & 15] = 0;
                count += bit;
            }
            if count == 0 {
                continue;
            }
            let mut set = if i == 0 || chroma { 0 } else { 2 };
            if greater1_state == 0 {
                set += 1;
            }
            // the state after a flag: none was set yet, or one was
            const AFTER: [[u8; 2]; 4] = [[0, 0], [2, 0], [3, 0], [3, 0]];
            greater1_state = 1;
            let flags = GREATER1 + set * 4 + 16 * chroma as usize;
            let flags = <&mut [State; 4]>::try_from(&mut ctx[flags..flags + 4]).expect("four");
            // one bit for every level that is greater than 1
            let mut greater = 0u32;
            for k in 0..count.min(8) {
                let bit = e.decode_x::<BMI>(&mut flags[greater1_state & 3]);
                greater |= bit << k;
                greater1_state = AFTER[greater1_state & 3][bit as usize & 1] as usize;
            }
            let first = greater.trailing_zeros();
            let greater2 =
                greater != 0 && e.decode_x::<BMI>(&mut ctx[GREATER2 + set + 4 * chroma as usize]) as u32 != 0;
            let hidden = hiding && found[0] - found[count - 1] > 3;
            let signs = count - hidden as usize;
            let mut sign_bits = e.peek_bypass(signs as u32);
            e.take_bypass(sign_bits, signs as u32);
            sign_bits <<= 16 - signs;
            let corner = (by * n + bx) * 4;
            // which of the 16 there are, by rows of four
            let mut used = 0u32;
            if greater == 0 && count <= 8 && flat {
                // nothing but ones; an odd sum makes the last one negative
                if hidden && count & 1 != 0 {
                    sign_bits |= 0x8000 >> (count - 1);
                }
                for k in 0..count {
                    let at = inside[found[k] as usize & 15] as usize;
                    used |= 1 << at;
                    coeffs[corner + (at >> 2) * n + (at & 3)] = ones[(sign_bits >> (15 - k) & 1) as usize];
                }
            } else {
                // those that have a rest: of the first eight the ones at the limit of the flags
                let limit = greater & !(if greater2 { 0 } else { 1u32.checked_shl(first).unwrap_or(0) });
                let rest = limit | 0xff00;
                let mut rice = if adaptive { ctx[counter] as u32 / 4 } else { 0 };
                let mut first_rest = adaptive;
                let mut sum = 0i32;
                for k in 0..count {
                    let mut l = 1 + (greater >> k & 1) as i32 + (greater2 && k as u32 == first) as i32;
                    if rest >> k & 1 != 0 {
                        let more = remaining(&mut e, rice);
                        l = l.saturating_add(more);
                        if first_rest {
                            first_rest = false;
                            if more >= 3 << rice {
                                ctx[counter] += 1;
                            } else if 2 * more < 1 << rice && ctx[counter] > 0 {
                                ctx[counter] -= 1;
                            }
                        }
                        if l > 3 << rice {
                            rice = if adaptive { (rice + 1).min(24) } else { (rice + 1).min(4) };
                        }
                    }
                    sum = sum.wrapping_add(l);
                    let odd = hidden && k == count - 1 && sum & 1 != 0;
                    let negative = -((sign_bits >> (15 - k) & 1) as i32 ^ odd as i32);
                    let v = (l ^ negative) - negative;
                    let at = inside[found[k] as usize & 15] as usize;
                    used |= 1 << at;
                    let at = corner + (at >> 2) * n + (at & 3);
                    coeffs[at] = match factors {
                        _ if cu.lossless => v as i16,
                        None => scale(v, 16),
                        Some(f) => scale(v, f[at] as i64),
                    };
                }
            }
            let across = (used | used >> 4 | used >> 8 | used >> 12) & 15;
            reach = reach.max(by * 4 + used.ilog2() as usize / 4).max(bx * 4 + across.ilog2() as usize);
        }
        self.cabac.engine = e;
        let kind = match () {
            _ if cu.lossless => Transform::None,
            _ if skip => Transform::Skip,
            _ if log2 == 2 && !chroma && cu.intra => Transform::Dst,
            _ => Transform::Dct,
        };
        let r = Residual { log2, kind, reach: reach + 1 };
        if EXTENDED && (plain || self.luma_part != 0) {
            let rotate = plain && s.range.skip_rotation && log2 == 2 && cu.intra;
            self.add_changed(c, x, y, r, Changes { rotate, differences, luma: None });
            return Ok(());
        }
        let (across, down) = s.sub(c);
        let stride = self.pic.size[c].0;
        let at = (y >> down) * stride + (x >> across);
        // SAFETY: as in `samples`.
        let dst = unsafe { self.planes[c].get_mut(at..((y >> down) + n) * stride) };
        P::add_residual(dst, stride, &mut self.scratch.coeffs, r, depth);
        Ok(())
    }
}

/// Table 8-3: modes for chroma samples that are twice as wide as high.
const MODE_422: [u8; 35] = [
    0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23, 23, 24, 24, 25, 25, 26, 27, 27, 28, 28,
    29, 29, 30, 31,
];

/// The chroma quantiser (for 4:2:0: table 8-10).
pub fn chroma_qp(format: u8, i: i32) -> i32 {
    if format != 1 {
        return i.min(51);
    }
    match i {
        ..=29 => i,
        30..=42 => [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37][i as usize - 30],
        _ => i - 6,
    }
}

/// `coeff_abs_level_remaining`
#[inline(always)]
fn remaining(e: &mut Engine, rice: u32) -> i32 {
    // mostly all of it is among the next 16 bins
    let next = e.peek_bypass(16);
    let prefix = (!(next << 16)).leading_zeros();
    let bits = rice + prefix.saturating_sub(3);
    let all = prefix + 1 + bits;
    if all <= 16 {
        let bins = next >> (16 - all);
        e.take_bypass(bins, all);
        let base = if prefix <= 3 { prefix } else { (1 << (prefix - 3)) + 2 };
        return ((base << rice) + (bins & ((1 << bits) - 1))) as i32;
    }
    let mut prefix = 0;
    while prefix < 32 && e.bypass() != 0 {
        prefix += 1;
    }
    if prefix <= 3 {
        (prefix << rice | e.bypass_bits(rice)) as i32
    } else {
        let bits = (prefix - 3 + rice).min(31);
        let base = (((1u64 << (prefix - 3)) + 2) << rice) as i64;
        (base + bypass_bits(e, bits) as i64).min(i32::MAX as i64 / 2) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runs of equal contexts that `residual_with` counts on.
    #[test]
    fn contexts_of_significance_in_runs() {
        let s = scans();
        for scan in 0..3 {
            assert_eq!(s.significant[scan][3], [2; 16]);
        }
        assert_eq!(s.significant[0][0][1..], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
}
