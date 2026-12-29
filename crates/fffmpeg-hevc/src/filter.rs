//! In-loop filters: deblocking (H.265 clause 8.7.2) and sample adaptive offset (8.7.3).
//!
//! They follow the decoding row by row of coding tree blocks. When a row is complete, its
//! last lines are kept for the intra prediction of the next one, which works with samples
//! that are not filtered yet. Then its edges are deblocked, the upper one included. The last
//! three lines may still change with the edge below, and sample adaptive offset looks at one
//! more: it runs `PENDING` lines behind (half of that for chroma with half the lines).
use crate::ctu::{chroma_qp, Info, Sao, MODE_INTRA};
use crate::pic::{Motion, Picture, Pixel, Shared, DONE, PENDING};
use crate::ps::{Layout, Pps, Sps};
use crate::v8::{turn, V8};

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
            let w = if c < s.planes() { s.width >> s.sub(c).0 } else { 0 };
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
        for c in 0..s.planes() {
            let (w, h) = self.pic.size[c];
            if !last {
                let end = ((row + 1) << (s.log2_ctb - s.sub(c).1)).min(h);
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
            for c in 0..s.planes() {
                self.offset_band(&planes[c], c, row, lines);
            }
        }
        let rows = if last { DONE } else { self.pic.rows_after(row) };
        self.pic.publish(rows);
    }

    /// Is motion on both sides of an edge different enough to filter it?
    fn differs(&self, p: usize, q: usize) -> bool {
        // SAFETY: decoded blocks of this picture, which nobody writes to any more.
        let (a, b) = unsafe { (self.pic.motion.at(p), self.pic.motion.at(q)) };
        let (a, b) = (&a, &b);
        let far = |i: usize, j: usize| {
            let (u, v) = (a.mv[i], b.mv[j]);
            ((u.x as i32 - v.x as i32).abs() >= 4) | ((u.y as i32 - v.y as i32).abs() >= 4)
        };
        if self.pic.slices.len() == 1 && a.ref_idx == b.ref_idx {
            // the usual cases: nothing changes, or a vector to the same picture does
            match a.ref_idx {
                [_, -1] => return far(0, 0),
                [-1, _] => return far(1, 1),
                _ if a == b => return false,
                _ => {}
            }
        }
        let refs = |m: &Motion, unit: usize| {
            // (most pictures are one slice, and divisions are slow)
            let slice = if self.pic.slices.len() == 1 {
                0
            } else {
                let (x, y) = (unit % self.info.unit_w * 4, unit / self.info.unit_w * 4);
                let l = self.sps.log2_ctb;
                self.info.header[(y >> l) * self.sps.ctb_w + (x >> l)] as usize
            };
            let s = &self.pic.slices[slice].0;
            [0, 1].map(|l| (m.ref_idx[l] >= 0).then(|| s[l][m.ref_idx[l] as usize].0))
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
        let edges = if vertical { &info.edge_v } else { &info.edge_h };
        let w = info.unit_w;
        // units of 4x4: to the other side of an edge, and along it
        let (back, along) = if vertical { (1, w) } else { (w, 1) };
        let (first, end) = (row << (s.log2_ctb - 2), ((row + 1) << (s.log2_ctb - 2)).min(s.height / 4));
        // Edges lie on a grid of 8x8 samples, and no coding block is smaller: the two halves
        // of 8 samples of an edge share the coding blocks at its sides.
        let to_cb = |ux: usize, uy: usize| (uy >> (s.log2_min_cb - 2)) * info.cb_w + (ux >> (s.log2_min_cb - 2));
        // chroma edges lie on such a grid of chroma samples
        let (sub_x, sub_y) = s.sub(1);
        let (chroma, sub_along) = match (s.planes(), vertical) {
            (1, _) => (0, 0),
            (_, true) => (8 << sub_x, sub_y),
            (_, false) => (8 << sub_y, sub_x),
        };
        for uy in (first..end).step_by(2) {
            let line = &edges[uy * w..][..w];
            let other = if vertical { &edges[(uy + 1) * w..][..w] } else { &line[1..] };
            // most blocks have no edge: eight units at a time, a byte of `some` for each
            let mut some = 0;
            let mut group = 0;
            loop {
                if some == 0 {
                    if group >= w {
                        break;
                    }
                    let eight = |from: &[u8]| {
                        let mut b = [0; 8];
                        match from.get(group..group + 8) {
                            Some(from) => b.copy_from_slice(from),
                            None => {
                                let from = from.get(group..).unwrap_or(&[]);
                                b[..from.len()].copy_from_slice(from);
                            }
                        }
                        u64::from_le_bytes(b)
                    };
                    // (edges lie at every second unit, and kinds are not above 2)
                    some = (eight(line) | eight(other)) & 0x0003_0003_0003_0003;
                    group += 8;
                    continue;
                }
                let place = some.trailing_zeros() / 16;
                some &= !(3 << (place * 16));
                let ux = group - 8 + 2 * place as usize;
                let kinds = [line[ux], other[ux]];
                let q = uy * w + ux;
                let cq = to_cb(ux, uy);
                let cp = if vertical { to_cb(ux - 1, uy) } else { to_cb(ux, uy - 1) };
                let (bp, bq) = (info.cbs[cp], info.cbs[cq]);
                let intra = bp.mode == MODE_INTRA || bq.mode == MODE_INTRA;
                let on = [0, 1].map(|i| {
                    let q = q + i * along;
                    let p = q - back;
                    kinds[i] != 0 && (intra || kinds[i] == 2 && (info.coded[p] || info.coded[q]) || self.differs(p, q))
                });
                if on == [false, false] {
                    continue;
                }
                let (x, y) = (ux * 4, uy * 4);
                let header = &info.headers[info.header[row * s.ctb_w + (x >> s.log2_ctb)] as usize];
                let qp = (bp.qp as i32 + bq.qp as i32 + 1) >> 1;
                let keep = (info.untouched[cp], info.untouched[cq]);
                let tc = |qp: i32, depth: u8| {
                    let q = (qp + 2 * intra as i32 + header.tc_offset).clamp(0, 53);
                    (TC[q as usize] as i32) << (depth - 8)
                };
                let beta = (BETA[(qp + header.beta_offset).clamp(0, 51) as usize] as i32) << (s.bit_depth_luma - 8);
                if beta > 0 {
                    // the lines around the edge, and the first sample behind it among them
                    let (range, at) = if vertical {
                        (y * s.width..(y + 8) * s.width, x)
                    } else {
                        ((y - 4) * s.width..(y + 4) * s.width, 4 * s.width + x)
                    };
                    // SAFETY: rows that are not published yet.
                    let d = unsafe { planes[0].get_mut(range) };
                    let limits = (beta, tc(qp, s.bit_depth_luma));
                    P::luma_edge(d, at, s.width, vertical, limits, (on[0], on[1]), keep, s.bit_depth_luma as u32);
                }
                if intra && chroma > 0 && (if vertical { x } else { y }) % chroma == 0 {
                    let (w, x, y) = (s.width >> sub_x, x >> sub_x, y >> sub_y);
                    // samples for four of luma
                    let n = 4usize >> sub_along;
                    let (across, along) = if vertical { (1, w) } else { (w, 1) };
                    let max = (1 << s.bit_depth_chroma) - 1;
                    for (c, offset) in [(1, self.pps.cb_qp_offset), (2, self.pps.cr_qp_offset)] {
                        let tc = tc(chroma_qp(s.chroma_format_idc, qp + offset), s.bit_depth_chroma);
                        if tc == 0 {
                            continue;
                        }
                        let (range, at) = match vertical {
                            true => (y * w..(y + 2 * n) * w, x),
                            false => ((y - 2) * w..(y + 2) * w, 2 * w + x),
                        };
                        // SAFETY: rows that are not published yet.
                        let d = unsafe { planes[c].get_mut(range) };
                        for (i, _) in on.iter().enumerate().filter(|(_, on)| **on) {
                            chroma_edge(d, at + n * i * along, (across, along), n, tc, keep, max);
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
        let (sub_x, sub_y) = s.sub(c);
        let (w, h) = self.pic.size[c];
        let (log2_x, log2) = (s.log2_ctb - sub_x, s.log2_ctb - sub_y);
        let behind = PENDING >> sub_y;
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
                let (x0, x1) = (cx << log2_x, ((cx + 1) << log2_x).min(w));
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
                    let (mx, my) = (s.log2_min_cb - sub_x, s.log2_min_cb - sub_y);
                    for y in y0..y1 {
                        for x in x0..x1 {
                            if info.untouched[(y >> my) * info.cb_w + (x >> mx)] {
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
        let log2 = self.sps.log2_ctb - self.sps.sub(c).1;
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

/// Eight samples along a luma edge, in two halves that are filtered (`on`) and judged on
/// their own; `at`: the first sample behind the edge.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn luma_edge<P: Pixel>(
    d: &mut [P],
    at: usize,
    stride: usize,
    vertical: bool,
    (beta, tc): (i32, i32),
    on: (bool, bool),
    keep: (bool, bool),
    bit_depth: u32,
) {
    // the samples by their distance: p3, p2.. before the edge, q0, q1.. behind it
    let from = at - if vertical { 4 } else { 4 * stride };
    // (one check for all rows)
    let d = &mut d[from..from + 7 * stride + 8];
    let mut v: [V8; 8] = std::array::from_fn(|i| P::load(d[i * stride..].first_chunk().unwrap()));
    if vertical {
        v = turn(v);
    }
    let [p3, p2, p1, p0, q0, q1, q2, q3] = v;
    let all = |v: i32| V8::all(v as i16);
    let zero = all(0);
    // how far each side is from a straight line, at the ends of the halves
    let bent_p = p2.add(p0).sub(p1.twice()).abs();
    let bent_q = q2.add(q0).sub(q1.twice()).abs();
    let bent = bent_p.add(bent_q);
    let halves = V8::from_words(&std::array::from_fn(|i| if if i < 4 { on.0 } else { on.1 } { 0xffff } else { 0 }));
    let active = bent.first().add(bent.last()).below(all(beta)).and(halves);
    if !active.any() {
        return;
    }
    let flat = bent
        .twice()
        .below(all(beta >> 2))
        .and(p3.sub(p0).abs().add(q0.sub(q3).abs()).below(all(beta >> 3)))
        .and(p0.sub(q0).abs().below(all((5 * tc + 1) >> 1)));
    let strong = flat.first().and(flat.last()).and(active);
    let weak = zero.or_else(strong, active);
    if strong.any() {
        let (two, four) = (all(2), all(4));
        let reach = all(2 * tc);
        let limit = |x: V8, old: V8| x.limit(old.sub(reach), old.add(reach)).or_else(strong, old);
        let middle = p0.add(q0);
        // p1 + p0 + q0, and the same from the other side
        let (a, b) = (p1.add(middle), q1.add(middle));
        v[3] = limit(p2.add(a.twice()).add(q1).add(four).shr::<3>(), p0);
        v[2] = limit(p2.add(a).add(two).shr::<2>(), p1);
        v[1] = limit(p3.add(p2).twice().add(p2).add(a).add(four).shr::<3>(), p2);
        v[4] = limit(q2.add(b.twice()).add(p1).add(four).shr::<3>(), q0);
        v[5] = limit(q2.add(b).add(two).shr::<2>(), q1);
        v[6] = limit(q3.add(q2).twice().add(q2).add(b).add(four).shr::<3>(), q2);
    }
    if weak.any() {
        let max = all((1 << bit_depth) - 1);
        let (one, limit, half) = (all(1), all(tc), all(tc >> 1));
        let (low, half_low) = (zero.sub(limit), zero.sub(half));
        let (a, b) = (q0.sub(p0), q1.sub(p1));
        // (9 a - 3 b + 8) >> 4, where 9 a may not fit 16 bits
        let rest = a.sub(b.twice().add(b)).add(all(8));
        let delta = a.add(rest.shr::<3>()).shr::<1>();
        let moved = delta.abs().below(all(10 * tc)).and(weak);
        let delta = delta.limit(low, limit);
        // the second sample of a side moves only where the side is smooth
        let few = all((beta + (beta >> 1)) >> 3);
        let smooth = |bent: V8| bent.first().add(bent.last()).below(few).and(moved);
        let more = |far: V8, x: V8, near: V8, delta: V8| {
            far.add(near).add(one).shr::<1>().sub(x).add(delta).shr::<1>().limit(half_low, half)
        };
        let more_p = more(p2, p1, p0, delta).and(smooth(bent_p));
        let more_q = more(q2, q1, q0, zero.sub(delta)).and(smooth(bent_q));
        let delta = delta.and(moved);
        // (what the other filter changed has no change here)
        v[3] = v[3].add(delta).limit(zero, max);
        v[4] = v[4].sub(delta).limit(zero, max);
        v[2] = v[2].add(more_p).limit(zero, max);
        v[5] = v[5].add(more_q).limit(zero, max);
    }
    if keep.0 {
        (v[1], v[2], v[3]) = (p2, p1, p0);
    }
    if keep.1 {
        (v[4], v[5], v[6]) = (q0, q1, q2);
    }
    // (the outer two are what they were)
    if vertical {
        for (i, v) in turn(v).into_iter().enumerate() {
            P::store(v, d[i * stride..].first_chunk_mut().unwrap());
        }
    } else {
        for (i, v) in v.into_iter().enumerate().take(7).skip(1) {
            P::store(v, d[i * stride..].first_chunk_mut().unwrap());
        }
    }
}

/// `n` samples along a chroma edge.
fn chroma_edge<P: Pixel>(
    d: &mut [P],
    at: usize,
    (across, along): (usize, usize),
    n: usize,
    tc: i32,
    keep: (bool, bool),
    max: i32,
) {
    for k in 0..n {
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
    #[cfg(target_arch = "aarch64")]
    if crate::arm::sao::edge(d, v, a, b, offset, bit_depth) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::x86::sao::edge(d, v, a, b, offset, bit_depth) {
        return;
    }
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
    #[cfg(target_arch = "aarch64")]
    if crate::arm::sao::band(d, v, first, offset, bit_depth) {
        return;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Four lines across an edge as the text of the standard has it (8.7.2.5.3, .6, .7).
    fn plain(d: &mut [i32], at: usize, across: usize, along: usize, beta: i32, tc: i32, keep: (bool, bool), max: i32) {
        let old = d.to_vec();
        let p = |k: usize, i: usize| old[at + k * along - (i + 1) * across];
        let q = |k: usize, i: usize| old[at + k * along + i * across];
        let dp = |k| (p(k, 2) - 2 * p(k, 1) + p(k, 0)).abs();
        let dq = |k| (q(k, 2) - 2 * q(k, 1) + q(k, 0)).abs();
        if dp(0) + dq(0) + dp(3) + dq(3) >= beta {
            return;
        }
        let flat = |k| {
            2 * (dp(k) + dq(k)) < beta >> 2
                && (p(k, 3) - p(k, 0)).abs() + (q(k, 0) - q(k, 3)).abs() < beta >> 3
                && (p(k, 0) - q(k, 0)).abs() < (5 * tc + 1) >> 1
        };
        let strong = flat(0) && flat(3);
        let few = (beta + (beta >> 1)) >> 3;
        for k in 0..4 {
            let ([p0, p1, p2, p3], [q0, q1, q2, q3]) = ([0, 1, 2, 3].map(|i| p(k, i)), [0, 1, 2, 3].map(|i| q(k, i)));
            let (mut np, mut nq) = ([p0, p1, p2], [q0, q1, q2]);
            if strong {
                let by = |x: i32, old: i32| x.clamp(old - 2 * tc, old + 2 * tc);
                np = [
                    by((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3, p0),
                    by((p2 + p1 + p0 + q0 + 2) >> 2, p1),
                    by((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2),
                ];
                nq = [
                    by((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3, q0),
                    by((p0 + q0 + q1 + q2 + 2) >> 2, q1),
                    by((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3, q2),
                ];
            } else {
                let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
                if delta.abs() < tc * 10 {
                    let delta = delta.clamp(-tc, tc);
                    (np[0], nq[0]) = ((p0 + delta).clamp(0, max), (q0 - delta).clamp(0, max));
                    let half = tc >> 1;
                    if dp(0) + dp(3) < few {
                        let more = ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-half, half);
                        np[1] = (p1 + more).clamp(0, max);
                    }
                    if dq(0) + dq(3) < few {
                        let more = ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-half, half);
                        nq[1] = (q1 + more).clamp(0, max);
                    }
                }
            }
            for i in 0..3 {
                if !keep.0 {
                    d[at + k * along - (i + 1) * across] = np[i];
                }
                if !keep.1 {
                    d[at + k * along + i * across] = nq[i];
                }
            }
        }
    }

    fn offsets<P: Pixel>(depth: u32) {
        let mut seed = 3u32;
        let mut any = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let max = (1 << depth) - 1;
        let largest = (1 << (depth.min(10) - 5)) - 1;
        for round in 0..4000 {
            let n = 1 + any(64) as usize;
            // (some rows of samples near each other, at the ends of the range too)
            let base = [0, max as u32 - 3, any(max as u32 - 3)][any(3) as usize];
            let mut row = || -> Vec<P> { (0..n).map(|_| P::new((base + any(4)) as i32)).collect() };
            let (v, a, b) = (row(), row(), row());
            let offset: [i16; 4] =
                std::array::from_fn(|_| (any(2 * largest + 1) as i16 - largest as i16) << (depth - depth.min(10)));
            let first = any(32) as u8;
            let (mut e, mut d) = (vec![P::default(); n], vec![P::default(); n]);
            P::edge_offset(&mut e, &v, &a, &b, &offset, depth);
            P::band_offset(&mut d, &v, first, &offset, depth);
            for i in 0..n {
                let (x, a, b) = (v[i].get(), a[i].get(), b[i].get());
                let by = match (x - a).signum() + (x - b).signum() {
                    -2 => offset[0],
                    -1 => offset[1],
                    1 => offset[2],
                    2 => offset[3],
                    _ => 0,
                };
                assert_eq!(e[i].get(), (x + by as i32).clamp(0, max), "round {round}: edge, {i} of {n}");
                let band = (x >> (depth - 5)) - first as i32;
                let by = offset.get((band & 31) as usize).copied().unwrap_or(0);
                assert_eq!(d[i].get(), (x + by as i32).clamp(0, max), "round {round}: band, {i} of {n}");
            }
        }
    }

    #[test]
    fn sample_adaptive_offsets_follow_the_formula() {
        offsets::<u8>(8);
        offsets::<u16>(8);
        offsets::<u16>(10);
        offsets::<u16>(12);
    }

    fn compare<P: Pixel>(depth: u32) {
        let mut seed = 7u32;
        let mut any = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (stride, max) = (24, (1 << depth) - 1);
        let mut changed = [0; 2];
        for round in 0..20_000 {
            let vertical = any(2) == 0;
            // two levels with some noise, so that all filters are met
            let (noise, step) = ([1, 2, 4, 9, 40][any(5) as usize] << (depth - 8), any(30) << (depth - 8));
            let base = any(max as u32 + 1);
            let samples: Vec<i32> = (0..stride * 8)
                .map(|i| {
                    let behind = if vertical { i % stride >= 8 } else { i / stride >= 4 };
                    ((base + any(noise) + if behind { step } else { 0 }) as i32).min(max)
                })
                .collect();
            let (at, across, along) = if vertical { (8, 1, stride) } else { (4 * stride + 8, stride, 1) };
            let scale = |v: u8| (v as i32) << (depth - 8);
            let limits = (scale(BETA[16 + any(36) as usize]), scale(TC[any(54) as usize]));
            let (on, keep) = ((any(4) > 0, any(4) > 0), (any(8) == 0, any(8) == 0));
            let mut expected = samples.clone();
            for (i, on) in [on.0, on.1].into_iter().enumerate() {
                if on {
                    plain(&mut expected, at + 4 * i * along, across, along, limits.0, limits.1, keep, max);
                }
            }
            let mut d: Vec<P> = samples.iter().map(|v| P::new(*v)).collect();
            P::luma_edge(&mut d, at, stride, vertical, limits, on, keep, depth);
            assert_eq!(d.iter().map(|v| v.get()).collect::<Vec<_>>(), expected, "round {round}");
            changed[(expected != samples) as usize] += 1;
        }
        assert!(changed[0] > 1000 && changed[1] > 1000, "{changed:?}");
    }

    #[test]
    fn luma_edges_follow_the_formula() {
        compare::<u8>(8);
        compare::<u16>(8);
        compare::<u16>(10);
        compare::<u16>(12);
    }
}
