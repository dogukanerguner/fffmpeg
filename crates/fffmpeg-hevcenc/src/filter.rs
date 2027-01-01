//! The filters behind the prediction loop: deblocking (H.265 clause 8.7.2) and sample adaptive offset
//! (8.7.3) with the choice of its parameters.
//!
//! A row of tree blocks is deblocked in place when it is complete; its last lines are kept before for
//! the intra prediction of the next one. Offsets go from there into the finished picture, when the row
//! below is deblocked, too.
use crate::cabac::{Coder, Contexts, Counter, BIT, SAO_MERGE};
use crate::code::{Code, Cu, Grid, Info, Motion, Node};
use crate::dsp::{self, Px};
use crate::pic::Planes;
use crate::syntax::{sao_most, sao_plane, Sao, Tools, Units};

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

/// The quantiser of chroma for an index (table 8-10 for 4:2:0).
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

/// The marks of the edges, and where luma has levels, by 4x4 samples.
pub struct Edges {
    /// Of vertical and horizontal edges left of or above a square: 1 between prediction units, 2
    /// between transform blocks.
    marks: [Grid<u8>; 2],
    coded: Grid<bool>,
}

impl Edges {
    pub fn new(w: usize, h: usize) -> Edges {
        let grid = || Grid::new(w / 4, h / 4, 0);
        Edges { marks: [grid(), grid()], coded: Grid::new(w / 4, h / 4, false) }
    }

    fn mark(&self, x: usize, y: usize, w: usize, h: usize, kind: u8) {
        if x > 0 && x % 8 == 0 {
            self.marks[0].paint(x / 4, y / 4, 1, h / 4, kind);
        }
        if y > 0 && y % 8 == 0 {
            self.marks[1].paint(x / 4, y / 4, w / 4, 1, kind);
        }
    }

    fn tree(&self, nodes: &mut &[Node], x: usize, y: usize, n: usize) {
        let node = nodes[0];
        *nodes = &nodes[1..];
        if node.split {
            for i in 0..4 {
                self.tree(nodes, x + (i & 1) * n / 2, y + (i >> 1) * n / 2, n / 2);
            }
            return;
        }
        self.mark(x, y, n, n, 2);
        if node.cbf & 1 != 0 {
            self.coded.paint(x / 4, y / 4, n / 4, n / 4, true);
        }
    }

    fn unit(&self, cu: &Cu, mut nodes: &[Node]) {
        let (x, y, n) = (cu.x as usize, cu.y as usize, cu.size());
        for g in &self.marks {
            g.paint(x / 4, y / 4, n / 4, n / 4, 0);
        }
        self.coded.paint(x / 4, y / 4, n / 4, n / 4, false);
        if !cu.intra {
            let (units, count) = cu.part.units(n);
            for (dx, dy, w, h) in units.into_iter().take(count) {
                self.mark(x + dx, y + dy, w, h, 1);
            }
        }
        if !nodes.is_empty() {
            self.tree(&mut nodes, x, y, n);
        }
        self.mark(x, y, n, n, 2);
    }
}

pub struct Filter<'a, P> {
    pub tools: &'a Tools,
    pub format: u8,
    pub info: &'a Info,
    pub edges: &'a Edges,
    /// What is filtered in place, and where the finished picture goes.
    pub rec: &'a Planes<P>,
    pub out: &'a Planes<P>,
    pub src: &'a Planes<P>,
    /// POCs of the references by list.
    pub refs: [[i32; 16]; 2],
    /// Offsets for the tables.
    pub beta: i32,
    pub tc: i32,
    /// Of the picture parameter set, for deblocking, and those of the slice with it.
    pub chroma_qp: [i32; 2],
    pub offsets: &'a Grid<[Sao; 3]>,
    /// Lambda of luma by the QP of the picture, and of chroma.
    pub lambda: [f64; 2],
    pub contexts: &'a Contexts,
}

impl<P: Px> Filter<'_, P> {
    fn differs(&self, a: &Motion, b: &Motion) -> bool {
        let far = |i: usize, j: usize| {
            let (u, v) = (a.mv[i], b.mv[j]);
            ((u.x as i32 - v.x as i32).abs() >= 4) | ((u.y as i32 - v.y as i32).abs() >= 4)
        };
        if a == b {
            return false;
        }
        let refs = |m: &Motion| [0, 1].map(|l| (m.refs[l] >= 0).then(|| self.refs[l][m.refs[l] as usize & 15]));
        let (ra, rb) = (refs(a), refs(b));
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

    /// Finds the edges in a row of tree blocks, whose `codes` these are, and deblocks it. The row above
    /// is done, and so are the quantisers of this one.
    pub fn deblock(&self, row: usize, codes: &[&Code]) {
        for code in codes {
            for (cu, walk) in Units::new(code) {
                self.edges.unit(cu, walk.nodes);
            }
        }
        self.direction(row, true);
        self.direction(row, false);
    }

    fn direction(&self, row: usize, vertical: bool) {
        let (t, info) = (self.tools, self.info);
        let marks = &self.edges.marks[!vertical as usize];
        let (w, rows) = (marks.w, (row << (t.log2_ctb - 2), ((row + 1) << (t.log2_ctb - 2)).min(marks.h)));
        let (bx, by) = if vertical { (1, 0) } else { (0, 1) };
        let (sx, sy) = if self.format == 0 { (0, 0) } else { ((self.format != 3) as u32, (self.format < 2) as u32) };
        let chroma = 8usize << if vertical { sx } else { sy };
        let along = if vertical { sy } else { sx };
        let plane = &self.rec.planes[0];
        for uy in (rows.0..rows.1).step_by(2) {
            for ux in (0..w).step_by(2) {
                let second = (ux + by, uy + bx);
                let kinds = [marks.at(ux, uy), marks.at(second.0, second.1)];
                if kinds == [0, 0] {
                    continue;
                }
                let (q, p) = ((ux / 2, uy / 2), ((ux - bx) / 2, (uy - by) / 2));
                let intra = info.cells.at(p.0, p.1).intra || info.cells.at(q.0, q.1).intra;
                let on = [0, 1].map(|i| {
                    let (x, y) = if i == 0 { (ux, uy) } else { second };
                    kinds[i] != 0
                        && (intra
                            || kinds[i] == 2 && (self.edges.coded.at(x, y) || self.edges.coded.at(x - bx, y - by))
                            || self.differs(&info.motion.at(x - bx, y - by), &info.motion.at(x, y)))
                });
                if on == [false, false] {
                    continue;
                }
                let qp = (info.qps.at(p.0, p.1) as i32 + info.qps.at(q.0, q.1) as i32 + 1) >> 1;
                let tc = |qp: i32| {
                    let i = (qp + 2 * intra as i32 + self.tc).clamp(0, 53);
                    (TC[i as usize] as i32) << (t.depth - 8)
                };
                let beta = (BETA[(qp + self.beta).clamp(0, 51) as usize] as i32) << (t.depth - 8);
                let (x, y) = (ux * 4, uy * 4);
                if beta > 0 {
                    // the samples the filter takes in, as far as it may look
                    let (x0, y0) = if vertical { (x - 4, y) } else { (x, y - 4) };
                    // SAFETY: inside the plane with its border; rows of this and the last block row.
                    let d = unsafe { std::slice::from_raw_parts_mut(plane.at(x0, y0), 7 * plane.stride + 8) };
                    let at = if vertical { 4 } else { 4 * plane.stride };
                    let limits = (beta, tc(qp));
                    P::luma_edge(d, at, plane.stride, vertical, limits, (on[0], on[1]), (false, false), t.depth);
                }
                if intra && self.format != 0 && (if vertical { x } else { y }) % chroma == 0 {
                    for c in 1..3 {
                        let tc = tc(chroma_qp(self.format, qp + self.chroma_qp[c - 1]));
                        if tc == 0 {
                            continue;
                        }
                        let p = &self.rec.planes[c];
                        let n = 4usize >> along;
                        let (across, next) = if vertical { (1, p.stride) } else { (p.stride, 1) };
                        for i in (0..2).filter(|i| on[*i]) {
                            // SAFETY: as above.
                            unsafe {
                                chroma_edge(p.at(x >> sx, y >> sy).add(n * i * next), across, next, n, tc, t.depth)
                            };
                        }
                    }
                }
            }
        }
    }

    /// Chooses the offsets of a row of tree blocks and writes the finished samples. The row below is
    /// deblocked.
    pub fn offset(&self, row: usize) {
        let t = self.tools;
        let log2 = t.log2_ctb;
        for cx in 0..self.offsets.w {
            let sao = if t.sao[0] || t.sao[1] { self.choose(cx, row) } else { Default::default() };
            self.offsets.set(cx, row, sao);
            for (c, (rec, out)) in self.rec.planes.iter().zip(&self.out.planes).enumerate() {
                let (sx, sy) = self.sub(c);
                let (x, y) = (cx << (log2 - sx), row << (log2 - sy));
                let (w, h) = ((rec.w - x).min(1 << (log2 - sx)), (rec.h - y).min(1 << (log2 - sy)));
                // SAFETY: inside the planes; the finished picture is written here only.
                unsafe { self.apply(&sao[c], rec, out, x, y, w, h) };
            }
        }
    }

    fn sub(&self, c: usize) -> (u32, u32) {
        if c == 0 {
            return (0, 0);
        }
        ((self.format != 3) as u32, (self.format < 2) as u32)
    }

    unsafe fn apply(
        &self,
        s: &Sao,
        rec: &crate::pic::Plane<P>,
        out: &crate::pic::Plane<P>,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
    ) {
        // SAFETY (all): by the caller.
        unsafe { dsp::copy(rec.at(x, y), rec.stride, out.at(x, y), out.stride, w, h) };
        if s.kind == 0 {
            return;
        }
        let offset = s.offset.map(|o| o as i16);
        if s.kind == 1 {
            for y in y..y + h {
                unsafe { P::band_offset(out.row_mut(x, y, w), rec.row(x, y, w), s.class, &offset, self.tools.depth) };
            }
            return;
        }
        // samples at the edge of the picture stay, where a neighbour would be outside
        let (x0, x1, y0, y1, step) = inner(s.class, rec, x, y, w, h);
        if x0 >= x1 {
            return;
        }
        let n = x1 - x0;
        for y in y0..y1 {
            unsafe {
                let v = rec.at(x0, y);
                let side = |d: isize| std::slice::from_raw_parts(v.offset(d), n);
                P::edge_offset(out.row_mut(x0, y, n), side(0), side(-step), side(step), &offset, self.tools.depth);
            }
        }
    }

    /// The offsets of a tree block that save most.
    fn choose(&self, cx: usize, row: usize) -> [Sao; 3] {
        let t = self.tools;
        let log2 = t.log2_ctb;
        let planes = self.rec.planes.len();
        // what is known about each plane, for four directions and the bands
        let mut edges = [[dsp::Edge::default(); 4]; 3];
        let mut bands = [dsp::Band { sum: [0; 32], count: [0; 32] }; 3];
        for c in (0..planes).filter(|c| t.sao[(*c > 0) as usize]) {
            let (rec, src) = (&self.rec.planes[c], &self.src.planes[c]);
            let (sx, sy) = self.sub(c);
            let (x, y) = (cx << (log2 - sx), row << (log2 - sy));
            let (w, h) = ((rec.w - x).min(1 << (log2 - sx)), (rec.h - y).min(1 << (log2 - sy)));
            for class in 0..4u8 {
                let (x0, x1, y0, y1, step) = inner(class, rec, x, y, w, h);
                if x0 < x1 && y0 < y1 {
                    // SAFETY: inside the planes with their borders.
                    edges[c][class as usize] = unsafe {
                        let (r, s) = (rec.at(x0, y0), src.at(x0, y0));
                        dsp::sao_edge(r, rec.stride, s, src.stride, x1 - x0, y1 - y0, step)
                    };
                }
            }
            // SAFETY: as above.
            bands[c] = unsafe { dsp::sao_band(rec.at(x, y), rec.stride, src.at(x, y), src.stride, w, h, t.depth) };
        }
        let gain_of = |c: usize, s: &Sao| -> f64 {
            let mut d = 0i64;
            for (i, o) in s.offset.iter().enumerate() {
                let (sum, n) = match s.kind {
                    0 => return 0.0,
                    1 => {
                        let k = (s.class as usize + i) & 31;
                        (bands[c].sum[k], bands[c].count[k])
                    }
                    _ => (edges[c][s.class as usize].sum[i], edges[c][s.class as usize].count[i]),
                };
                let o = *o as i64;
                d += n as i64 * o * o - 2 * o * sum as i64;
            }
            d as f64
        };
        let bits = |f: &dyn Fn(&mut Counter)| {
            let mut k = Counter::new(self.contexts);
            f(&mut k);
            k.bits as f64 / BIT as f64
        };
        // the best of the planes `c..c + n`, which share kind and direction
        let fresh = |c: usize, n: usize| -> ([Sao; 2], f64) {
            let lambda = self.lambda[(c > 0) as usize];
            let mut best = ([Sao::default(); 2], lambda * bits(&|k| sao_plane(k, &Sao::default(), c, t.depth)));
            let mut look = |s: [Sao; 2]| {
                let mut cost = 0.0;
                for (i, s) in s.iter().enumerate().take(n) {
                    cost += gain_of(c + i, s) + lambda * bits(&|k| sao_plane(k, s, c + i, t.depth));
                }
                if cost < best.1 {
                    best = (s, cost);
                }
            };
            let most = sao_most(t.depth);
            for class in 0..4u8 {
                let of = |c: usize| {
                    let e = &edges[c.min(2)][class as usize];
                    let offset = std::array::from_fn(|i| {
                        let o = offset_of(e.sum[i], e.count[i], most, lambda);
                        // (valleys are only filled, and peaks cut)
                        (if i < 2 { o.max(0) } else { o.min(0) }) as i8
                    });
                    Sao { kind: 2, class, offset }
                };
                look([of(c), of(c + 1)]);
            }
            let band = |c: usize| {
                let b = &bands[c.min(2)];
                let o: [i32; 32] = std::array::from_fn(|k| offset_of(b.sum[k], b.count[k], most, lambda));
                let gain = |k: usize| {
                    let o = o[k & 31] as f64;
                    b.count[k & 31] as f64 * o * o - 2.0 * o * b.sum[k & 31] as f64
                        + lambda * (o.abs() + (o != 0.0) as u8 as f64)
                };
                let sum = |k: usize| (k..k + 4).map(gain).sum::<f64>();
                let first = (0..29).fold(0, |a, b| if sum(b) < sum(a) { b } else { a });
                Sao { kind: 1, class: first as u8, offset: std::array::from_fn(|i| o[first + i] as i8) }
            };
            look([band(c), band(c + 1)]);
            best
        };
        let mut new = [Sao::default(); 3];
        let mut cost = 0.0;
        if t.sao[0] {
            let (s, j) = fresh(0, 1);
            (new[0], cost) = (s[0], j);
        }
        if planes > 1 && t.sao[1] {
            let (s, j) = fresh(1, 2);
            (new[1], new[2]) = (s[0], s[1]);
            cost += j;
        }
        // (costs of luma and chroma are added up as they are: lambdas differ little)
        let flag = |v: bool| self.lambda[0] * bits(&|k| k.bin(SAO_MERGE, v));
        let (yes, no) = (flag(true), flag(false));
        let near = [(cx > 0).then(|| self.offsets.at(cx - 1, row)), (row > 0).then(|| self.offsets.at(cx, row - 1))];
        cost += no * near.iter().flatten().count() as f64;
        let mut before = 0.0;
        for n in near.into_iter().flatten() {
            let j = before + yes + (0..planes).map(|c| gain_of(c, &n[c])).sum::<f64>();
            if j < cost {
                (new, cost) = (n, j);
            }
            before = no;
        }
        new
    }
}

/// The offset for `n` samples whose errors add up to `sum`.
fn offset_of(sum: i32, n: u32, most: i32, lambda: f64) -> i32 {
    if n == 0 {
        return 0;
    }
    let mean = sum as f64 / n as f64;
    let mut o = (mean.abs() + 0.5).floor().min(most as f64);
    // (nearer to 0 if that costs less)
    let cost = |o: f64| n as f64 * (o * o - 2.0 * o * mean.abs()) + lambda * (o + (o > 0.0) as u8 as f64);
    while o > 0.0 && cost(o - 1.0) <= cost(o) {
        o -= 1.0;
    }
    if mean < 0.0 {
        -(o as i32)
    } else {
        o as i32
    }
}

/// The part of a block whose samples all have neighbours in this direction, and the distance to them.
fn inner<P: Px>(
    class: u8,
    p: &crate::pic::Plane<P>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> (usize, usize, usize, usize, isize) {
    let (mut x0, mut x1, mut y0, mut y1) = (x, x + w, y, y + h);
    if class != 1 {
        x0 = x0.max(1);
        x1 = x1.min(p.w - 1);
    }
    if class != 0 {
        y0 = y0.max(1);
        y1 = y1.min(p.h - 1);
    }
    let s = p.stride as isize;
    (x0, x1, y0, y1, [1, s, s + 1, s - 1][class as usize])
}

/// # Safety
/// The samples across the edge are the caller's alone.
unsafe fn chroma_edge<P: Px>(at: *mut P, across: usize, along: usize, n: usize, tc: i32, depth: u32) {
    let max = (1 << depth) - 1;
    for k in 0..n {
        // SAFETY: by the caller.
        unsafe {
            let q = at.add(k * along);
            let p = q.sub(across);
            let (p1, p0, q0, q1) = ((*p.sub(across)).get(), (*p).get(), (*q).get(), (*q.add(across)).get());
            let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
            *p = P::new((p0 + delta).clamp(0, max));
            *q = P::new((q0 - delta).clamp(0, max));
        }
    }
}
