//! Deblocking filter control: boundary strengths and edge dispatch (ITU-T H.264 clause 8.7).
use crate::ctx::*;
use crate::pic::Mv;
use crate::tables::{ALPHA, BETA, CHROMA_QP, TC0};

#[inline(always)]
fn mv_far(a: Mv, b: Mv, ylim: i32) -> bool {
    (a.x as i32 - b.x as i32).abs() >= 4 || (a.y as i32 - b.y as i32).abs() >= ylim
}

/// One macroblock as the filter sees it.
#[derive(Clone, Copy)]
struct DbMb {
    /// Table index.
    xy: usize,
    /// Top-left luma sample and the row distance of the macroblock (two frame rows for
    /// a field macroblock).
    y: *mut u8,
    c: [*mut u8; 2],
    ls: isize,
    cs: isize,
    /// Table index of the macroblock across the left edge; `usize::MAX`: no edge (or
    /// filtered separately).
    left: usize,
    /// The same for the top edge.
    top: usize,
    /// Vertical vector difference (quarter samples) from which an edge is filtered:
    /// 4, or 2 for field macroblocks.
    ylim: i32,
    /// Strength of the top edge next to an intra macroblock: 4, or 3 when a field
    /// macroblock is involved.
    top_intra: u8,
    /// Top edge: 0 = between macroblocks of the same kind, 1 = field macroblock below a
    /// frame macroblock, 2 = frame macroblock below a field pair (`top` is the top
    /// field macroblock of that pair).
    top_mode: u8,
}

impl Ctx {
    /// Deblock every decoded macroblock of row `mb_y` of the current picture (a frame of
    /// frame macroblocks or a field). Rows must be processed in order.
    pub fn deblock_row(&mut self, mb_y: usize) {
        if self.structure == PICT_FRAME {
            for mb_x in 0..self.mb_w {
                self.deblock_mb(mb_x, mb_y);
            }
        } else {
            self.deblock_field_row(mb_y);
        }
    }

    #[inline(always)]
    fn deblock_mb(&mut self, mb_x: usize, mb_y: usize) {
        let xy = mb_y * self.mb_w + mb_x;
        let (ls, cs) = (self.ls, self.cs);
        // SAFETY: the macroblock lies inside the current picture.
        unsafe {
            let m = DbMb {
                xy,
                y: self.cur_planes[0].offset((mb_y * 16) as isize * ls + (mb_x * 16) as isize),
                c: [
                    self.cur_planes[1].offset((mb_y * 8) as isize * cs + (mb_x * 8) as isize),
                    self.cur_planes[2].offset((mb_y * 8) as isize * cs + (mb_x * 8) as isize),
                ],
                ls,
                cs,
                left: if mb_x > 0 { xy - 1 } else { usize::MAX },
                top: if mb_y > 0 { xy - self.mb_w } else { usize::MAX },
                ylim: 4,
                top_intra: 4,
                top_mode: 0,
            };
            self.deblock_mb_impl(&m);
        }
    }

    #[inline(never)]
    fn deblock_field_row(&mut self, mb_y: usize) {
        let (ls, cs) = (self.ls, self.cs);
        for mb_x in 0..self.mb_w {
            let xy = self.xy_of(mb_x, mb_y);
            // SAFETY: the macroblock lies inside the current field.
            unsafe {
                let m = DbMb {
                    xy,
                    y: self.cur_planes[0].offset((mb_y * 16) as isize * ls + (mb_x * 16) as isize),
                    c: [
                        self.cur_planes[1].offset((mb_y * 8) as isize * cs + (mb_x * 8) as isize),
                        self.cur_planes[2].offset((mb_y * 8) as isize * cs + (mb_x * 8) as isize),
                    ],
                    ls,
                    cs,
                    left: if mb_x > 0 { xy - 1 } else { usize::MAX },
                    top: if mb_y > 0 { xy - self.row_step } else { usize::MAX },
                    ylim: 2,
                    top_intra: 3,
                    top_mode: 0,
                };
                self.deblock_mb_impl(&m);
            }
        }
    }

    /// Deblock macroblock pair row `k` of a macroblock-adaptive frame.
    pub fn deblock_pair_row(&mut self, k: usize) {
        let w = self.mb_w;
        let (fls, fcs) = (self.frame_ls, self.frame_cs);
        for mb_x in 0..w {
            for b in 0..2usize {
                let xy = (2 * k + b) * w + mb_x;
                let sn = self.slice_table[xy];
                if sn == u32::MAX {
                    continue;
                }
                let field = self.type_of(xy) & MB_FIELD != 0;
                // SAFETY: the macroblock pair lies inside the current picture.
                unsafe {
                    let row = if field { k * 32 + b } else { k * 32 + b * 16 } as isize;
                    let crow = if field { k * 16 + b } else { k * 16 + b * 8 } as isize;
                    let mut m = DbMb {
                        xy,
                        y: self.frame_planes[0].offset(row * fls + (mb_x * 16) as isize),
                        c: [
                            self.frame_planes[1].offset(crow * fcs + (mb_x * 8) as isize),
                            self.frame_planes[2].offset(crow * fcs + (mb_x * 8) as isize),
                        ],
                        ls: if field { 2 * fls } else { fls },
                        cs: if field { 2 * fcs } else { fcs },
                        left: usize::MAX,
                        top: usize::MAX,
                        ylim: if field { 2 } else { 4 },
                        top_intra: if field { 3 } else { 4 },
                        top_mode: 0,
                    };
                    if mb_x > 0 {
                        let lt = 2 * k * w + mb_x - 1;
                        if self.slice_table[lt] != u32::MAX {
                            if (self.type_of(lt) & MB_FIELD != 0) == field {
                                m.left = lt + b * w;
                            } else {
                                self.deblock_left_mixed(&m, field, b, lt);
                            }
                        }
                    }
                    if b == 1 && !field {
                        m.top = xy - w;
                    } else if k > 0 {
                        let at = (2 * k - 2) * w + mb_x;
                        let above_field = self.type_of(at) & MB_FIELD != 0;
                        if field {
                            m.top = if b == 0 && above_field { at } else { at + w };
                            m.top_mode = !above_field as u8;
                        } else if above_field {
                            m.top = at;
                            m.top_mode = 2;
                        } else {
                            m.top = at + w;
                        }
                    }
                    self.deblock_mb_impl(&m);
                }
            }
        }
    }

    /// Motion based boundary strength (0 or 1) between 4x4 block `bp` of macroblock
    /// `xp` and block `bq` of macroblock `xq` (raster block indices).
    #[inline(always)]
    fn motion_bs(&self, xp: usize, bp: usize, xq: usize, bq: usize, ylim: i32) -> u8 {
        let n = self.mbs;
        let b8 = |b: usize| (b >> 3) * 2 + ((b & 3) >> 1);
        // SAFETY: macroblock and block indices are inside the picture tables.
        unsafe {
            let (p8, q8) = (b8(bp), b8(bq));
            let pa = *self.cur_ref_id.add(xp * 4 + p8);
            let pb = *self.cur_ref_id.add((n + xp) * 4 + p8);
            let qa = *self.cur_ref_id.add(xq * 4 + q8);
            let qb = *self.cur_ref_id.add((n + xq) * 4 + q8);
            let mpa = *self.cur_mv.add(xp * 16 + bp);
            let mpb = *self.cur_mv.add((n + xp) * 16 + bp);
            let mqa = *self.cur_mv.add(xq * 16 + bq);
            let mqb = *self.cur_mv.add((n + xq) * 16 + bq);
            if pa == qa && pb == qb {
                let straight = mv_far(mpa, mqa, ylim) || mv_far(mpb, mqb, ylim);
                if pa == pb {
                    (straight && (mv_far(mpa, mqb, ylim) || mv_far(mpb, mqa, ylim))) as u8
                } else {
                    straight as u8
                }
            } else if pa == qb && pb == qa {
                (mv_far(mpa, mqb, ylim) || mv_far(mpb, mqa, ylim)) as u8
            } else {
                1
            }
        }
    }

    /// Filter one edge of one plane. `dir` 0 = vertical edge, 1 = horizontal edge.
    #[inline(always)]
    unsafe fn filter(&self, pix: *mut u8, stride: isize, chroma: bool, dir: usize, bs: [u8; 4], th: &Thresh) {
        if th.alpha == 0 || th.beta == 0 {
            return;
        }
        let dsp = &self.dsp;
        // SAFETY: the caller passes an edge whose both sides lie inside the picture.
        unsafe {
            if bs[0] == 4 {
                let f = match (chroma, dir) {
                    (false, 0) => dsp.loop_luma_intra_h,
                    (false, _) => dsp.loop_luma_intra_v,
                    (true, 0) => dsp.loop_chroma_intra_h,
                    (true, _) => dsp.loop_chroma_intra_v,
                };
                f(pix, stride, th.alpha, th.beta);
            } else {
                let t = &th.tc;
                let tc = [t[bs[0] as usize & 3], t[bs[1] as usize & 3], t[bs[2] as usize & 3], t[bs[3] as usize & 3]];
                let f = match (chroma, dir) {
                    (false, 0) => dsp.loop_luma_h,
                    (false, _) => dsp.loop_luma_v,
                    (true, 0) => dsp.loop_chroma_h,
                    (true, _) => dsp.loop_chroma_v,
                };
                f(pix, stride, th.alpha, th.beta, tc.as_ptr());
            }
        }
    }

    /// Thresholds (luma, Cb, Cr) for the edge between the macroblock with `qp` /
    /// chroma QPs `qpc` in slice `sd` and macroblock `n`.
    #[inline(always)]
    fn edge_thresh(&self, sd: &SliceDeblock, sn: u32, qp: i32, qpc: [i32; 2], n: usize) -> [Thresh; 3] {
        let (a_off, b_off) = (sd.alpha_offset as i32, sd.beta_offset as i32);
        let nqp = self.qp_tab[n] as i32;
        let nsn = self.slice_table[n];
        let noff = if nsn == sn { sd.chroma_qp_offset } else { self.slices[nsn as usize].chroma_qp_offset };
        [
            thresh((qp + nqp + 1) >> 1, a_off, b_off),
            thresh((qpc[0] + chroma_qp(nqp, noff[0]) + 1) >> 1, a_off, b_off),
            thresh((qpc[1] + chroma_qp(nqp, noff[1]) + 1) >> 1, a_off, b_off),
        ]
    }

    /// The left edge of a macroblock whose left neighbour pair is of the other kind
    /// (frame / field): every sample row meets the row of the pair that lies next to
    /// it in the frame, so the rows of one macroblock face two macroblocks.
    #[cold]
    #[inline(never)]
    unsafe fn deblock_left_mixed(&self, m: &DbMb, field: bool, b: usize, lt: usize) {
        let xy = m.xy;
        let sn = self.slice_table[xy];
        let sd = self.slices[sn as usize];
        let nsn = self.slice_table[lt];
        let w = self.mb_w;
        // (The second macroblock of the left pair is missing in a damaged stream.)
        if sd.idc == 1 || (sd.idc == 2 && nsn != sn) || self.slice_table[lt + w] == u32::MAX {
            return;
        }
        let t = self.type_of(xy);
        let qp = self.qp_tab[xy] as i32;
        let qpc = [chroma_qp(qp, sd.chroma_qp_offset[0]), chroma_qp(qp, sd.chroma_qp_offset[1])];
        let nz = self.nz_mask[xy] as u32;
        let left = [lt, lt + w];
        // Eight strengths, each for two luma rows of the macroblock.
        let mut bs = [0u8; 8];
        for (i, v) in bs.iter_mut().enumerate() {
            // Field macroblock: its upper half faces the top frame macroblock. Frame
            // macroblock: its even rows face the top field macroblock.
            let (j, lrow) = if field { (i >> 2, i & 3) } else { (i & 1, 2 * b + (i >> 2)) };
            let ln = left[j];
            *v = if (t | self.type_of(ln)) & MB_INTRA != 0 {
                4
            } else if (nz >> (4 * (i >> 1))) & 1 != 0 || (self.nz_mask[ln] as u32 >> (4 * lrow + 3)) & 1 != 0 {
                2
            } else {
                1
            };
        }
        let th = [self.edge_thresh(&sd, sn, qp, qpc, left[0]), self.edge_thresh(&sd, sn, qp, qpc, left[1])];
        // SAFETY: the rows are those of the current macroblock; the caller vouches for
        // the pointers in `m`.
        unsafe {
            for (g, th) in th.iter().enumerate() {
                let (g_bs, y, c, ls, cs) = if field {
                    let h = g as isize;
                    (
                        [bs[4 * g], bs[4 * g + 1], bs[4 * g + 2], bs[4 * g + 3]],
                        m.y.offset(8 * h * m.ls),
                        [m.c[0].offset(4 * h * m.cs), m.c[1].offset(4 * h * m.cs)],
                        m.ls,
                        m.cs,
                    )
                } else {
                    let h = g as isize;
                    (
                        [bs[g], bs[2 + g], bs[4 + g], bs[6 + g]],
                        m.y.offset(h * m.ls),
                        [m.c[0].offset(h * m.cs), m.c[1].offset(h * m.cs)],
                        2 * m.ls,
                        2 * m.cs,
                    )
                };
                edge_rows(y, ls, 2, false, g_bs, &th[0]);
                edge_rows(c[0], cs, 1, true, g_bs, &th[1]);
                edge_rows(c[1], cs, 1, true, g_bs, &th[2]);
            }
        }
    }

    /// The top edge of a frame macroblock below a field macroblock pair: the even rows
    /// are filtered against the top field macroblock and the odd rows against the
    /// bottom field macroblock.
    #[cold]
    #[inline(never)]
    unsafe fn deblock_top_field_pair(&self, m: &DbMb, sd: &SliceDeblock, sn: u32, qp: i32, qpc: [i32; 2]) {
        let t = self.type_of(m.xy);
        let nz = self.nz_mask[m.xy] as u32;
        for j in 0..2usize {
            let n = m.top + j * self.mb_w;
            if self.slice_table[n] == u32::MAX {
                continue;
            }
            let bs = if (t | self.type_of(n)) & MB_INTRA != 0 {
                [3; 4]
            } else {
                let nnz = self.nz_mask[n] as u32;
                let mut bs = [1u8; 4];
                for (i, v) in bs.iter_mut().enumerate() {
                    if (nz >> i) & 1 != 0 || (nnz >> (12 + i)) & 1 != 0 {
                        *v = 2;
                    }
                }
                bs
            };
            let th = self.edge_thresh(sd, sn, qp, qpc, n);
            let j = j as isize;
            // SAFETY: rows of the current macroblock and of the pair above it.
            unsafe {
                self.filter(m.y.offset(j * m.ls), 2 * m.ls, false, 1, bs, &th[0]);
                self.filter(m.c[0].offset(j * m.cs), 2 * m.cs, true, 1, bs, &th[1]);
                self.filter(m.c[1].offset(j * m.cs), 2 * m.cs, true, 1, bs, &th[2]);
            }
        }
    }

    #[inline(always)]
    unsafe fn deblock_mb_impl(&self, m: &DbMb) {
        let xy = m.xy;
        let sn = self.slice_table[xy];
        if sn == u32::MAX {
            return;
        }
        let sd = self.slices[sn as usize];
        if sd.idc == 1 {
            return;
        }
        let (ls, cs) = (m.ls, m.cs);
        let ylim = m.ylim;
        let (a_off, b_off) = (sd.alpha_offset as i32, sd.beta_offset as i32);
        // SAFETY: `xy` and its checked neighbours are inside the picture.
        unsafe {
            let t = *self.cur_mb_type.add(xy);
            let intra = t & MB_INTRA != 0;
            let qp = self.qp_tab[xy] as i32;
            let nz = self.nz_mask[xy] as u32;
            let t8 = t & MB_T8X8 != 0;
            let y = m.y;
            let c = m.c;
            let qpc = [chroma_qp(qp, sd.chroma_qp_offset[0]), chroma_qp(qp, sd.chroma_qp_offset[1])];
            // Thresholds of the internal edges: luma, Cb, Cr.
            let inner = [thresh(qp, a_off, b_off), thresh(qpc[0], a_off, b_off), thresh(qpc[1], a_off, b_off)];
            // Which internal edges can have differing motion.
            let uniform = t & MB_UNIFORM != 0;
            let (mv_v, mv_h): (u8, u8) = if intra || uniform {
                (0, 0)
            } else if t & MB_16X8 != 0 {
                (0, 0b100)
            } else if t & MB_8X16 != 0 {
                (0b100, 0)
            } else if t8 || (t & MB_DIRECT != 0 && self.direct_8x8_inference) {
                (0b100, 0b100)
            } else {
                (0b1110, 0b1110)
            };

            for dir in 0..2usize {
                let nxy = if dir == 0 { m.left } else { m.top };
                // Step between blocks across the edge / along the edge, in raster block units.
                let (across, along) = if dir == 0 { (1usize, 4usize) } else { (4, 1) };
                'mb_edge: {
                    if nxy == usize::MAX {
                        break 'mb_edge;
                    }
                    let nsn = self.slice_table[nxy];
                    if nsn == u32::MAX || (sd.idc == 2 && nsn != sn) {
                        break 'mb_edge;
                    }
                    if dir == 1 && m.top_mode == 2 {
                        self.deblock_top_field_pair(m, &sd, sn, qp, qpc);
                        break 'mb_edge;
                    }
                    let nt = *self.cur_mb_type.add(nxy);
                    let bs = if intra || nt & MB_INTRA != 0 {
                        [if dir == 0 { 4 } else { m.top_intra }; 4]
                    } else {
                        let nnz = self.nz_mask[nxy] as u32;
                        let mixed = dir == 1 && m.top_mode == 1;
                        // With one motion per macroblock on both sides a single
                        // comparison covers the whole edge.
                        let whole = if mixed {
                            Some(1)
                        } else if uniform && nt & MB_UNIFORM != 0 {
                            Some(self.motion_bs(nxy, 0, xy, 0, ylim))
                        } else {
                            None
                        };
                        let mut bs = [0u8; 4];
                        for (i, b) in bs.iter_mut().enumerate() {
                            let bq = i * along;
                            let bp = bq + 3 * across;
                            *b = if (nz >> bq) & 1 != 0 || (nnz >> bp) & 1 != 0 {
                                2
                            } else if let Some(m) = whole {
                                m
                            } else {
                                self.motion_bs(nxy, bp, xy, bq, ylim)
                            };
                        }
                        if bs == [0; 4] {
                            break 'mb_edge;
                        }
                        bs
                    };
                    let nqp = self.qp_tab[nxy] as i32;
                    let noff = if nsn == sn { sd.chroma_qp_offset } else { self.slices[nsn as usize].chroma_qp_offset };
                    let th = if nqp == qp && noff == sd.chroma_qp_offset {
                        inner
                    } else {
                        [
                            thresh((qp + nqp + 1) >> 1, a_off, b_off),
                            thresh((qpc[0] + chroma_qp(nqp, noff[0]) + 1) >> 1, a_off, b_off),
                            thresh((qpc[1] + chroma_qp(nqp, noff[1]) + 1) >> 1, a_off, b_off),
                        ]
                    };
                    self.filter(y, ls, false, dir, bs, &th[0]);
                    self.filter(c[0], cs, true, dir, bs, &th[1]);
                    self.filter(c[1], cs, true, dir, bs, &th[2]);
                }
                let mv_edges = if dir == 0 { mv_v } else { mv_h };
                if !intra && nz == 0 && mv_edges == 0 {
                    continue;
                }
                for edge in 1..4usize {
                    if t8 && edge != 2 {
                        continue;
                    }
                    let bs = if intra {
                        [3; 4]
                    } else {
                        let check_mv = mv_edges & (1 << edge) != 0;
                        let mut bs = [0u8; 4];
                        for (i, b) in bs.iter_mut().enumerate() {
                            let bq = i * along + edge * across;
                            let bp = bq - across;
                            *b = if (nz >> bq) & 1 != 0 || (nz >> bp) & 1 != 0 {
                                2
                            } else if check_mv {
                                self.motion_bs(xy, bp, xy, bq, ylim)
                            } else {
                                0
                            };
                        }
                        if bs == [0; 4] {
                            continue;
                        }
                        bs
                    };
                    let step = 4 * edge as isize;
                    self.filter(
                        if dir == 0 { y.offset(step) } else { y.offset(step * ls) },
                        ls,
                        false,
                        dir,
                        bs,
                        &inner[0],
                    );
                    if edge == 2 {
                        self.filter(
                            if dir == 0 { c[0].add(4) } else { c[0].offset(4 * cs) },
                            cs,
                            true,
                            dir,
                            bs,
                            &inner[1],
                        );
                        self.filter(
                            if dir == 0 { c[1].add(4) } else { c[1].offset(4 * cs) },
                            cs,
                            true,
                            dir,
                            bs,
                            &inner[2],
                        );
                    }
                }
            }
        }
    }
}

/// Filter a vertical edge over four groups of `rows` sample rows, group `i` with
/// strength `bs[i]` (all 4, or all below 4). `pix` is the first sample right of the edge.
///
/// # Safety
/// `4 * rows` rows at `stride`, three samples (chroma: two) to either side of the edge,
/// must be writable.
unsafe fn edge_rows(pix: *mut u8, stride: isize, rows: usize, chroma: bool, bs: [u8; 4], th: &Thresh) {
    if th.alpha == 0 || th.beta == 0 {
        return;
    }
    let (alpha, beta) = (th.alpha, th.beta);
    for (g, &b) in bs.iter().enumerate() {
        let tc0 = th.tc[b as usize & 3] as i32;
        if b < 4 && tc0 < 0 {
            continue;
        }
        for r in 0..rows {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let p = pix.offset((g * rows + r) as isize * stride);
                let at = |o: isize| *p.offset(o) as i32;
                let (p0, p1, q0, q1) = (at(-1), at(-2), at(0), at(1));
                if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
                    continue;
                }
                if chroma {
                    if b == 4 {
                        *p.offset(-1) = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                        *p = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
                    } else {
                        let tc = tc0 + 1;
                        let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                        *p.offset(-1) = (p0 + d).clamp(0, 255) as u8;
                        *p = (q0 - d).clamp(0, 255) as u8;
                    }
                    continue;
                }
                let (p2, q2) = (at(-3), at(2));
                if b == 4 {
                    if (p0 - q0).abs() < (alpha >> 2) + 2 {
                        if (p2 - p0).abs() < beta {
                            let p3 = at(-4);
                            *p.offset(-1) = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
                            *p.offset(-2) = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
                            *p.offset(-3) = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
                        } else {
                            *p.offset(-1) = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                        }
                        if (q2 - q0).abs() < beta {
                            let q3 = at(3);
                            *p = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
                            *p.offset(1) = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
                            *p.offset(2) = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
                        } else {
                            *p = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
                        }
                    } else {
                        *p.offset(-1) = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                        *p = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
                    }
                } else {
                    let mut tc = tc0;
                    if (p2 - p0).abs() < beta {
                        if tc0 != 0 {
                            *p.offset(-2) = (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1).clamp(-tc0, tc0)) as u8;
                        }
                        tc += 1;
                    }
                    if (q2 - q0).abs() < beta {
                        if tc0 != 0 {
                            *p.offset(1) = (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1).clamp(-tc0, tc0)) as u8;
                        }
                        tc += 1;
                    }
                    let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                    *p.offset(-1) = (p0 + d).clamp(0, 255) as u8;
                    *p = (q0 - d).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Filter thresholds for one average QP: alpha, beta and the tC0 row (indexed by bS).
#[derive(Clone, Copy)]
struct Thresh {
    alpha: i32,
    beta: i32,
    tc: [i8; 4],
}

#[inline(always)]
fn thresh(qp: i32, a_off: i32, b_off: i32) -> Thresh {
    let ia = (qp + a_off).max(0).min(51) as usize;
    let ib = (qp + b_off).max(0).min(51) as usize;
    Thresh { alpha: ALPHA[ia] as i32, beta: BETA[ib] as i32, tc: TC0[ia] }
}

#[inline(always)]
fn chroma_qp(qp: i32, offset: i8) -> i32 {
    CHROMA_QP[(qp + offset as i32).max(0).min(51) as usize] as i32
}
