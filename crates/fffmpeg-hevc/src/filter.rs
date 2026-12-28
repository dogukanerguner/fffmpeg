//! In-loop filters: deblocking (H.265 clause 8.7.2) and sample adaptive offset (8.7.3).
//!
//! They follow the decoding row by row of coding tree blocks. When a row is complete, its
//! last lines are kept for the intra prediction of the next one, which works with samples
//! that are not filtered yet. Then its edges are deblocked, the upper one included. The last
//! three lines may still change with the edge below, and sample adaptive offset looks at one
//! more: it runs `PENDING` lines behind (half of that for chroma).
use crate::ctu::{chroma_qp, Info, Sao, MODE_INTRA};
use crate::pic::{Motion, Picture, Pixel, Shared, DONE, PENDING};
use crate::ps::{Layout, Pps, Sps};

#[rustfmt::skip]
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28,
    30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];
#[rustfmt::skip]
const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
    5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

/// What the filters keep from one row to the next.
pub struct Lines<P> {
    /// The last line of every coding tree block row before it was filtered, by plane.
    unfiltered: [Vec<P>; 3],
    /// Rows that are deblocked: above the next one only `unfiltered` has what was decoded.
    pub rows: usize,
    /// The line above the next band as it was before sample adaptive offset.
    above: [Vec<P>; 3],
    /// A band with a line above and below.
    band: Vec<P>,
}

impl<P: Pixel> Lines<P> {
    pub fn new() -> Lines<P> {
        Lines { unfiltered: Default::default(), rows: 0, above: Default::default(), band: Vec::new() }
    }

    /// Prepare for a picture.
    pub fn restart(&mut self, s: &Sps) {
        self.rows = 0;
        for (c, (u, a)) in self.unfiltered.iter_mut().zip(&mut self.above).enumerate() {
            let w = s.width >> (c > 0) as u32;
            u.resize(w * s.ctb_h, P::default());
            a.resize(w, P::default());
        }
    }

    /// The unfiltered line above coding tree block row `row` of plane `c`, `w` samples long.
    pub fn line_above(&self, c: usize, row: usize, w: usize) -> &[P] {
        &self.unfiltered[c][(row - 1) * w..row * w]
    }
}

/// What the filters know of the picture.
pub struct Filter<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub layout: &'a Layout,
    pub info: &'a Info,
    pub pic: &'a Picture,
}

impl Filter<'_> {
    /// All of coding tree block row `row` is decoded: filter what can be, and publish it.
    pub fn row_done<P: Pixel>(&self, planes: &[Shared<P>; 3], row: usize, lines: &mut Lines<P>) {
        let s = self.sps;
        let last = row + 1 == s.ctb_h;
        for c in 0..3 {
            let (w, h) = self.pic.size[c];
            let sub = (c > 0) as u32;
            if !last {
                let end = ((row + 1) << (s.log2_ctb - sub)).min(h);
                // SAFETY: rows of this picture that are not published (see `Picture`).
                let line = unsafe { planes[c].get((end - 1) * w..end * w) };
                lines.unfiltered[c][row * w..(row + 1) * w].copy_from_slice(line);
            }
        }
        lines.rows = row + 1;
        for vertical in [true, false] {
            self.deblock(planes, vertical, row);
        }
        if s.sao {
            for c in 0..3 {
                self.offset_band(&planes[c], c, row, lines);
            }
        }
        self.pic.publish(if last { DONE } else { self.pic.rows_after(row) });
    }

    /// Is motion on both sides of an edge different enough to filter it?
    fn differs(&self, p: usize, q: usize) -> bool {
        // SAFETY: decoded blocks of this picture, which nobody writes to any more.
        let (a, b) = unsafe { (self.pic.motion.at(p), self.pic.motion.at(q)) };
        let (a, b) = (&a, &b);
        let refs = |m: &Motion, unit: usize| {
            let (x, y) = (unit % self.info.unit_w * 4, unit / self.info.unit_w * 4);
            let l = self.sps.log2_ctb;
            let s = &self.pic.slices[self.info.header[(y >> l) * self.sps.ctb_w + (x >> l)] as usize].0;
            [0, 1].map(|l| (m.ref_idx[l] >= 0).then(|| s[l][m.ref_idx[l] as usize].0))
        };
        let far = |i: usize, j: usize| {
            let (u, v) = (a.mv[i], b.mv[j]);
            (u.x as i32 - v.x as i32).abs() >= 4 || (u.y as i32 - v.y as i32).abs() >= 4
        };
        let (ra, rb) = (refs(a, p), refs(b, q));
        match (ra, rb) {
            ([Some(a0), Some(a1)], [Some(b0), Some(b1)]) => {
                if !(a0 == b0 && a1 == b1 || a0 == b1 && a1 == b0) {
                    true
                } else if a0 != a1 {
                    if a0 == b0 {
                        far(0, 0) || far(1, 1)
                    } else {
                        far(0, 1) || far(1, 0)
                    }
                } else {
                    (far(0, 0) || far(1, 1)) && (far(0, 1) || far(1, 0))
                }
            }
            ([Some(_), Some(_)], _) | (_, [Some(_), Some(_)]) => true,
            _ => {
                let (i, j) = (ra[0].is_none() as usize, rb[0].is_none() as usize);
                ra[i] != rb[j] || far(i, j)
            }
        }
    }

    /// Deblock the edges of one direction in a row of coding tree blocks.
    fn deblock<P: Pixel>(&self, planes: &[Shared<P>; 3], vertical: bool, row: usize) {
        let (s, info) = (self.sps, self.info);
        let min = s.log2_min_cb;
        let edges = if vertical { &info.edge_v } else { &info.edge_h };
        let back = if vertical { 1 } else { info.unit_w };
        let units_h = s.height / 4;
        let (first, end) = (row << (s.log2_ctb - 2), ((row + 1) << (s.log2_ctb - 2)).min(units_h));
        // horizontal edges are 8 lines apart
        for uy in (first..end).step_by(if vertical { 1 } else { 2 }) {
            let line = &edges[uy * info.unit_w..][..info.unit_w];
            // vertical ones 8 columns
            for ux in (0..info.unit_w).step_by(if vertical { 2 } else { 1 }) {
                let kind = line[ux];
                if kind == 0 {
                    continue;
                }
                let q = uy * info.unit_w + ux;
                let p = q - back;
                let cb = |u: usize| {
                    let (x, y) = (u % info.unit_w * 4, u / info.unit_w * 4);
                    (y >> min) * info.cb_w + (x >> min)
                };
                let (cp, cq) = (cb(p), cb(q));
                let strength = if info.mode[cp] == MODE_INTRA || info.mode[cq] == MODE_INTRA {
                    2
                } else if kind == 2 && (info.coded[p] || info.coded[q]) || self.differs(p, q) {
                    1
                } else {
                    continue;
                };
                let (x, y) = (ux * 4, uy * 4);
                let header = &info.headers[info.header[row * s.ctb_w + (x >> s.log2_ctb)] as usize];
                let qp = (info.qp[cp] as i32 + info.qp[cq] as i32 + 1) >> 1;
                let keep = (info.untouched[cp], info.untouched[cq]);
                let tc = |qp: i32, depth: u8| {
                    let q = (qp + 2 * (strength - 1) + header.tc_offset).clamp(0, 53);
                    (TC[q as usize] as i32) << (depth - 8)
                };
                let beta = (BETA[(qp + header.beta_offset).clamp(0, 51) as usize] as i32) << (s.bit_depth_luma - 8);
                // the lines around the edge, and the first sample behind it among them
                let window = |plane: usize, x: usize, y: usize, reach: usize, n: usize| {
                    let w = self.pic.size[plane].0;
                    if vertical {
                        (y * w..(y + n) * w, x)
                    } else {
                        ((y - reach) * w..(y + reach) * w, reach * w + x)
                    }
                };
                let tc_luma = tc(qp, s.bit_depth_luma);
                if beta > 0 {
                    let (across, along) = if vertical { (1, s.width) } else { (s.width, 1) };
                    let max = (1 << s.bit_depth_luma) - 1;
                    let (range, at) = window(0, x, y, 4, 4);
                    // SAFETY: rows that are not published yet.
                    let d = unsafe { planes[0].get_mut(range) };
                    luma_edge(d, at, across, along, beta, tc_luma, keep, max);
                }
                if strength == 2 && (if vertical { x } else { y }) % 16 == 0 {
                    let w = s.width / 2;
                    let (across, along) = if vertical { (1, w) } else { (w, 1) };
                    let max = (1 << s.bit_depth_chroma) - 1;
                    for (c, offset) in [(1, self.pps.cb_qp_offset), (2, self.pps.cr_qp_offset)] {
                        let tc = tc(chroma_qp(qp + offset), s.bit_depth_chroma);
                        if tc > 0 {
                            let (range, at) = window(c, x / 2, y / 2, 2, 2);
                            // SAFETY: rows that are not published yet.
                            let d = unsafe { planes[c].get_mut(range) };
                            chroma_edge(d, at, across, along, tc, keep, max);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ sample adaptive offset

    /// Sample adaptive offset of the lines that became final with coding tree block row `row`.
    fn offset_band<P: Pixel>(&self, plane: &Shared<P>, c: usize, row: usize, lines: &mut Lines<P>) {
        let (s, info) = (self.sps, self.info);
        let sub = (c > 0) as u32;
        let (w, h) = self.pic.size[c];
        let log2 = s.log2_ctb - sub;
        let behind = PENDING >> sub;
        let start = if row == 0 { 0 } else { (row << log2) - behind };
        let end = if row + 1 == s.ctb_h { h } else { ((row + 1) << log2) - behind };
        // SAFETY (all accesses here): the rows from `start` on are not published yet.
        let rows = [row.saturating_sub(1), row];
        let used = rows.iter().any(|r| info.sao[r * s.ctb_w..(r + 1) * s.ctb_w].iter().any(|s| s[c].kind != 0));
        if !used {
            lines.above[c].copy_from_slice(unsafe { plane.get((end - 1) * w..end * w) });
            return;
        }
        // the band as it is before, with a line above and one below
        let band = &mut lines.band;
        band.clear();
        band.extend_from_slice(&lines.above[c]);
        band.extend_from_slice(unsafe { plane.get(start * w..(end + 1).min(h) * w) });
        band.resize((end - start + 2) * w, P::default());
        lines.above[c].copy_from_slice(&band[(end - start) * w..][..w]);
        let out = unsafe { plane.get_mut(start * w..end * w) };
        for r in if row == 0 { 0..1 } else { row - 1..row + 1 } {
            let (y0, y1) = ((r << log2).max(start), ((r + 1) << log2).min(end));
            for cx in 0..s.ctb_w {
                let ctb = r * s.ctb_w + cx;
                let sao = info.sao[ctb][c];
                if sao.kind == 0 || y0 >= y1 {
                    continue;
                }
                let (x0, x1) = (cx << log2, ((cx + 1) << log2).min(w));
                let at = |y: usize| (y - start + 1) * w;
                if sao.kind == 1 {
                    for y in y0..y1 {
                        let (d, v) = (&mut out[(y - start) * w..][x0..x1], &band[at(y)..][x0..x1]);
                        P::band_offset(d, v, sao.class, &sao.offset, self.depth(c));
                    }
                } else {
                    self.edge_offset(out, band, (ctb, c), sao, (x0, x1), (y0, y1), start);
                }
                if info.any_untouched {
                    let m = s.log2_min_cb - sub;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            if info.untouched[(y >> m) * info.cb_w + (x >> m)] {
                                out[(y - start) * w + x] = band[at(y) + x];
                            }
                        }
                    }
                }
            }
        }
    }

    fn depth(&self, c: usize) -> u32 {
        if c == 0 {
            self.sps.bit_depth_luma as u32
        } else {
            self.sps.bit_depth_chroma as u32
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn edge_offset<P: Pixel>(
        &self,
        out: &mut [P],
        band: &[P],
        (ctb, c): (usize, usize),
        sao: Sao,
        (x0, x1): (usize, usize),
        (y0, y1): (usize, usize),
        start: usize,
    ) {
        let (w, h) = self.pic.size[c];
        let log2 = self.sps.log2_ctb - (c > 0) as u32;
        let top = y0 >> log2 << log2;
        let bottom = (top + (1 << log2)).min(h);
        let (dx, dy) = [(1usize, 0usize), (0, 1), (1, 1), (1, 1)][sao.class as usize];
        // may the samples of the coding tree blocks around be looked at?
        let mut open = [[false; 3]; 3];
        for (j, row) in open.iter_mut().enumerate() {
            for (i, o) in row.iter_mut().enumerate() {
                *o = (i, j) == (1, 1) || self.open(ctb, i as isize - 1, j as isize - 1);
            }
        }
        for y in y0..y1 {
            // where the neighbours above and below are
            let (up, down) = (if dy == 1 && y == top { 0 } else { 1 }, if dy == 1 && y + 1 == bottom { 2 } else { 1 });
            // class 3 looks to the upper right and to the lower left
            let above = if sao.class == 3 { 2 } else { 0 };
            let allowed = |a: usize, b: usize| open[up][a] && open[down][b];
            let (mut from, mut to) = (x0, x1);
            if dx == 1 {
                let (first, last) =
                    if above == 0 { (allowed(0, 1), allowed(1, 2)) } else { (allowed(1, 0), allowed(2, 1)) };
                from += !first as usize;
                to -= !last as usize;
                // (between the two outer columns both are in this column of blocks)
                if !allowed(1, 1) {
                    if first && x1 - x0 > 1 {
                        self.edge_run(out, band, sao, (x0, x0 + 1), y, start, w, (above, dx, dy), c);
                    }
                    if last && x1 - x0 > 1 {
                        self.edge_run(out, band, sao, (x1 - 1, x1), y, start, w, (above, dx, dy), c);
                    }
                    continue;
                }
            } else if !allowed(1, 1) {
                continue;
            }
            if from < to {
                self.edge_run(out, band, sao, (from, to), y, start, w, (above, dx, dy), c);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn edge_run<P: Pixel>(
        &self,
        out: &mut [P],
        band: &[P],
        sao: Sao,
        (from, to): (usize, usize),
        y: usize,
        start: usize,
        w: usize,
        (above, dx, dy): (usize, usize, usize),
        c: usize,
    ) {
        let at = (y - start + 1) * w + from;
        let n = to - from;
        let (a, b) =
            if above == 2 { (at - dy * w + dx, at + dy * w - dx) } else { (at - dy * w - dx, at + dy * w + dx) };
        let d = &mut out[(y - start) * w + from..][..n];
        P::edge_offset(d, &band[at..][..n], &band[a..][..n], &band[b..][..n], &sao.offset, self.depth(c));
    }

    /// May the block at a distance be used for the edge offset of this one?
    fn open(&self, ctb: usize, dx: isize, dy: isize) -> bool {
        let (s, info) = (self.sps, self.info);
        let (x, y) = ((ctb % s.ctb_w) as isize + dx, (ctb / s.ctb_w) as isize + dy);
        if x < 0 || y < 0 || x >= s.ctb_w as isize || y >= s.ctb_h as isize {
            return false;
        }
        let n = y as usize * s.ctb_w + x as usize;
        if info.slice_addr[n] != info.slice_addr[ctb] {
            // the later of the two slices decides
            let later = if self.layout.rs_to_ts[n] > self.layout.rs_to_ts[ctb] { n } else { ctb };
            let header = info.headers.get(info.header[later] as usize);
            if !header.is_some_and(|h| h.loop_filter_across) {
                return false;
            }
        }
        self.pps.loop_filter_across_tiles || self.layout.tile_id[n] == self.layout.tile_id[ctb]
    }
}

/// Four samples along a luma edge; `at`: the first sample behind it.
#[allow(clippy::too_many_arguments)]
fn luma_edge<P: Pixel>(
    d: &mut [P],
    at: usize,
    across: usize,
    along: usize,
    beta: i32,
    tc: i32,
    keep: (bool, bool),
    max: i32,
) {
    let line = |d: &[P], k: usize| -> ([i32; 4], [i32; 4]) {
        let o = at + k * along;
        ([1, 2, 3, 4].map(|i| d[o - i * across].get()), [0, 1, 2, 3].map(|i| d[o + i * across].get()))
    };
    let bend = |v: &[i32; 4]| (v[2] - 2 * v[1] + v[0]).abs();
    let ((p0, q0), (p3, q3)) = (line(d, 0), line(d, 3));
    let (dp0, dq0, dp3, dq3) = (bend(&p0), bend(&q0), bend(&p3), bend(&q3));
    if dp0 + dq0 + dp3 + dq3 >= beta {
        return;
    }
    let flat = |p: &[i32; 4], q: &[i32; 4], dpq: i32| {
        2 * dpq < beta >> 2
            && (p[3] - p[0]).abs() + (q[0] - q[3]).abs() < beta >> 3
            && (p[0] - q[0]).abs() < (5 * tc + 1) >> 1
    };
    let strong = flat(&p0, &q0, dp0 + dq0) && flat(&p3, &q3, dp3 + dq3);
    let limit = (beta + (beta >> 1)) >> 3;
    let (more_p, more_q) = (dp0 + dp3 < limit, dq0 + dq3 < limit);
    for k in 0..4 {
        let (p, q) = line(d, k);
        let o = at + k * along;
        let (mut np, mut nq) = (p, q);
        if strong {
            let side = |a: &[i32; 4], b: &[i32; 4]| {
                let c = |v: i32, old: i32| v.clamp(old - 2 * tc, old + 2 * tc);
                [
                    c((a[2] + 2 * a[1] + 2 * a[0] + 2 * b[0] + b[1] + 4) >> 3, a[0]),
                    c((a[2] + a[1] + a[0] + b[0] + 2) >> 2, a[1]),
                    c((2 * a[3] + 3 * a[2] + a[1] + a[0] + b[0] + 4) >> 3, a[2]),
                    a[3],
                ]
            };
            (np, nq) = (side(&p, &q), side(&q, &p));
        } else {
            let delta = (9 * (q[0] - p[0]) - 3 * (q[1] - p[1]) + 8) >> 4;
            if delta.abs() >= tc * 10 {
                continue;
            }
            let delta = delta.clamp(-tc, tc);
            np[0] = (p[0] + delta).clamp(0, max);
            nq[0] = (q[0] - delta).clamp(0, max);
            let half = tc >> 1;
            if more_p {
                let v = ((((p[2] + p[0] + 1) >> 1) - p[1] + delta) >> 1).clamp(-half, half);
                np[1] = (p[1] + v).clamp(0, max);
            }
            if more_q {
                let v = ((((q[2] + q[0] + 1) >> 1) - q[1] - delta) >> 1).clamp(-half, half);
                nq[1] = (q[1] + v).clamp(0, max);
            }
        }
        for i in 0..3 {
            if !keep.0 {
                d[o - (i + 1) * across] = P::new(np[i]);
            }
            if !keep.1 {
                d[o + i * across] = P::new(nq[i]);
            }
        }
    }
}

/// Two samples along a chroma edge.
fn chroma_edge<P: Pixel>(d: &mut [P], at: usize, across: usize, along: usize, tc: i32, keep: (bool, bool), max: i32) {
    for k in 0..2 {
        let o = at + k * along;
        let [p1, p0, q0, q1] = [o - 2 * across, o - across, o, o + across].map(|i| d[i].get());
        let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if !keep.0 {
            d[o - across] = P::new((p0 + delta).clamp(0, max));
        }
        if !keep.1 {
            d[o] = P::new((q0 - delta).clamp(0, max));
        }
    }
}

/// Edge offset of a run of samples `v` with the neighbours `a` and `b`.
#[inline(always)]
pub fn edge_offset<P: Pixel>(d: &mut [P], v: &[P], a: &[P], b: &[P], offset: &[i16; 4], bit_depth: u32) {
    let max = ((1 << bit_depth) - 1) as i16;
    let n = d.len();
    let (v, a, b) = (&v[..n], &a[..n], &b[..n]);
    for i in 0..n {
        let (x, a, b) = (v[i].wide(), a[i].wide(), b[i].wide());
        let k = (x > a) as i16 - (x < a) as i16 + (x > b) as i16 - (x < b) as i16;
        let o = if k == -2 { offset[0] } else { 0 }
            + if k == -1 { offset[1] } else { 0 }
            + if k == 1 { offset[2] } else { 0 }
            + if k == 2 { offset[3] } else { 0 };
        d[i] = P::narrow((x + o).max(0).min(max));
    }
}

/// Band offset of a run of samples: four of the 32 bands, from `first` on, are moved.
#[inline(always)]
pub fn band_offset<P: Pixel>(d: &mut [P], v: &[P], first: u8, offset: &[i16; 4], bit_depth: u32) {
    let max = ((1 << bit_depth) - 1) as i16;
    let n = d.len();
    let v = &v[..n];
    for i in 0..n {
        let x = v[i].wide();
        let k = ((x >> (bit_depth - 5)) - first as i16) & 31;
        let o = if k == 0 { offset[0] } else { 0 }
            + if k == 1 { offset[1] } else { 0 }
            + if k == 2 { offset[2] } else { 0 }
            + if k == 3 { offset[3] } else { 0 };
        d[i] = P::narrow((x + o).max(0).min(max));
    }
}
