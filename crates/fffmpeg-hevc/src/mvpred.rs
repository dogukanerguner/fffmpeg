//! Prediction units: their syntax, merge candidates, motion vector prediction
//! (H.265 clauses 7.3.8.6 and 8.5.3.2) and the prediction itself.
use crate::cabac::*;
use crate::ctu::{paint, Cu, Part, SliceDecoder};
use crate::inter::{self, Plane, Spare, Target, Weighting};
use crate::pic::{Motion, Mv, Pixel, DONE};
use crate::slice::SliceType;
use fffmpeg_core::Result;

/// A prediction block, and the coding block it is in.
#[derive(Clone, Copy)]
struct Pb {
    cx: i32,
    cy: i32,
    cs: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    index: usize,
}

/// Scale a vector by the ratio of two POC distances.
fn scale(mv: Mv, td: i32, tb: i32) -> Mv {
    let (td, tb) = (td.clamp(-128, 127), tb.clamp(-128, 127));
    if td == 0 {
        return mv;
    }
    let tx = (16384 + td.abs() / 2) / td;
    let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let one = |v: i16| {
        let p = factor * v as i32;
        (p.signum() * ((p.abs() + 127) >> 8)).clamp(-32768, 32767) as i16
    };
    Mv { x: one(mv.x), y: one(mv.y) }
}

impl<P: Pixel> SliceDecoder<'_, P> {
    /// All prediction units of a coding unit; whether the first one is merged.
    pub(crate) fn prediction_units(&mut self, cu: &Cu) -> Result<bool> {
        let n = 1usize << cu.log2;
        let (h, q) = (n / 2, n / 4);
        let parts: &[(usize, usize, usize, usize)] = match cu.part {
            Part::Whole => &[(0, 0, n, n)],
            Part::Rows => &[(0, 0, n, h), (0, h, n, h)],
            Part::Columns => &[(0, 0, h, n), (h, 0, h, n)],
            Part::Quarters => &[(0, 0, h, h), (h, 0, h, h), (0, h, h, h), (h, h, h, h)],
            Part::RowsUp => &[(0, 0, n, q), (0, q, n, n - q)],
            Part::RowsDown => &[(0, 0, n, n - q), (0, n - q, n, q)],
            Part::ColumnsLeft => &[(0, 0, q, n), (q, 0, n - q, n)],
            Part::ColumnsRight => &[(0, 0, n - q, n), (n - q, 0, q, n)],
        };
        let mut merged = false;
        for (i, (dx, dy, w, h)) in parts.iter().copied().enumerate() {
            let m = self.prediction_unit(cu, cu.x + dx, cu.y + dy, w, h, i, false)?;
            merged |= i == 0 && m;
            self.mark_part(cu, dx, dy, w, h);
        }
        Ok(merged)
    }

    /// Edges between prediction units, for the deblocking filter.
    fn mark_part(&mut self, cu: &Cu, dx: usize, dy: usize, w: usize, h: usize) {
        if self.h.deblocking_disabled {
            return;
        }
        let stride = self.info.unit_w;
        let at = (cu.y + dy) / 4 * stride + (cu.x + dx) / 4;
        if dx > 0 && (cu.x + dx) % 8 == 0 {
            for r in 0..h / 4 {
                let e = &mut self.info.edge_v[at + r * stride];
                *e = (*e).max(1);
            }
        }
        if dy > 0 && (cu.y + dy) % 8 == 0 {
            for e in &mut self.info.edge_h[at..at + w / 4] {
                *e = (*e).max(1);
            }
        }
    }

    /// Read a prediction unit and predict it; whether it is merged.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prediction_unit(
        &mut self,
        cu: &Cu,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        index: usize,
        skip: bool,
    ) -> Result<bool> {
        let pb = Pb {
            cx: cu.x as i32,
            cy: cu.y as i32,
            cs: 1 << cu.log2,
            x: x as i32,
            y: y as i32,
            w: w as i32,
            h: h as i32,
            index,
        };
        let merge = skip || self.cabac.bin(MERGE_FLAG);
        let motion = if merge {
            let mut at = 0;
            if self.h.max_merge > 1 && self.cabac.bin(MERGE_IDX) {
                at = 1;
                while at < self.h.max_merge - 1 && self.cabac.bypass() {
                    at += 1;
                }
            }
            self.merge_candidate(cu.part, &pb, at)
        } else {
            self.coded_motion(cu, &pb)
        };
        let stride = self.info.unit_w;
        let at = y / 4 * stride + x / 4;
        // SAFETY: blocks of this picture that are not published yet.
        let map = unsafe { self.pic.motion.get_mut(at..at + (h / 4 - 1) * stride + w / 4) };
        paint(map, stride, (w / 4, h / 4), motion);
        self.predict_inter(x, y, w, h, &motion);
        Ok(merge)
    }

    fn coded_motion(&mut self, cu: &Cu, pb: &Pb) -> Motion {
        let mut lists = [true, false];
        if self.h.kind == SliceType::B {
            let depth = (self.sps.log2_ctb - cu.log2) as usize;
            if pb.w + pb.h != 12 && self.cabac.bin(INTER_PRED_IDC + depth) {
                lists = [true, true];
            } else if self.cabac.bin(INTER_PRED_IDC + 4) {
                lists = [false, true];
            }
        }
        let mut refs = [-1i8; 2];
        let mut coded = [(Mv::default(), false); 2];
        for l in 0..2 {
            if !lists[l] {
                continue;
            }
            refs[l] = self.ref_idx(self.h.num_refs[l]) as i8;
            if !(l == 1 && self.h.mvd_l1_zero && lists[0]) {
                coded[l].0 = self.mvd();
            }
            coded[l].1 = self.cabac.bin(MVP_FLAG);
        }
        let vector = |l: usize| {
            if !lists[l] {
                return Mv::default();
            }
            let (d, which) = coded[l];
            let p = self.predict_mv(pb, l, refs[l] as usize, which as usize);
            Mv { x: p.x.wrapping_add(d.x), y: p.y.wrapping_add(d.y) }
        };
        Motion::of(vector(0), vector(1), refs)
    }

    fn ref_idx(&mut self, count: usize) -> usize {
        let mut v = 0;
        while v + 1 < count && if v < 2 { self.cabac.bin(REF_IDX + v) } else { self.cabac.bypass() } {
            v += 1;
        }
        v
    }

    fn mvd(&mut self) -> Mv {
        let some = [self.cabac.bin(MVD_GREATER0), self.cabac.bin(MVD_GREATER0)];
        let more = some.map(|s| s && self.cabac.bin(MVD_GREATER1));
        let mut v = [0i32; 2];
        for i in 0..2 {
            if some[i] {
                let a = 1 + if more[i] { 1 + (self.cabac.exp_golomb(1) & 0xffff) as i32 } else { 0 };
                v[i] = if self.cabac.bypass() { -a } else { a };
            }
        }
        Mv { x: v[0] as i16, y: v[1] as i16 }
    }

    /// The motion at a neighbouring position (6.4.2); that of no list if it may not be used, as
    /// at an intra block.
    #[inline]
    fn neighbour(&self, pb: &Pb, x: i32, y: i32) -> Motion {
        let inside = x >= pb.cx && y >= pb.cy && x < pb.cx + pb.cs && y < pb.cy + pb.cs;
        let there = if inside {
            // the second quarter comes before the third
            !(pb.w * 2 == pb.cs && pb.h * 2 == pb.cs && pb.index == 1 && pb.cy + pb.h <= y && pb.cx + pb.w > x)
        } else {
            self.available(pb.x, pb.y, x, y)
        };
        if !there {
            return Motion::NONE;
        }
        self.motion_at(x, y)
    }

    #[inline(always)]
    fn motion_at(&self, x: i32, y: i32) -> Motion {
        // SAFETY: a block of this picture, which only this thread writes.
        unsafe { self.pic.motion.at(y as usize / 4 * self.info.unit_w + x as usize / 4) }
    }

    /// The motion at the lower end of the left edge (A1), at the right end of the upper edge
    /// (B1), and at the upper left corner (B2): as `neighbour`, but it takes less to find out
    /// whether they are there.
    #[inline]
    fn at_left(&self, pb: &Pb) -> Motion {
        if self.beside(pb.x as usize) {
            self.motion_at(pb.x - 1, pb.y + pb.h - 1)
        } else {
            Motion::NONE
        }
    }

    #[inline]
    fn at_top(&self, pb: &Pb) -> Motion {
        if self.above(pb.y as usize) {
            self.motion_at(pb.x + pb.w - 1, pb.y - 1)
        } else {
            Motion::NONE
        }
    }

    #[inline]
    fn at_corner(&self, pb: &Pb) -> Motion {
        if self.corner(pb.x as usize, pb.y as usize) {
            self.motion_at(pb.x - 1, pb.y - 1)
        } else {
            Motion::NONE
        }
    }

    // ------------------------------------------------------------------ merge mode

    fn merge_candidate(&self, part: Part, own: &Pb, wanted: usize) -> Motion {
        let m = if self.pps.log2_par_mrg_level > 2 && own.cs == 8 {
            // all parts of the unit share the candidates of the whole
            self.merge_list(part, &Pb { x: own.cx, y: own.cy, w: 8, h: 8, index: 0, ..*own }, wanted)
        } else {
            self.merge_list(part, own, wanted)
        };
        if own.w + own.h == 12 && m.ref_idx[0] >= 0 && m.ref_idx[1] >= 0 {
            return Motion::of(m.mv[0], Mv::default(), [m.ref_idx[0], -1]);
        }
        m
    }

    fn merge_list(&self, part: Part, pb: &Pb, wanted: usize) -> Motion {
        let level = self.pps.log2_par_mrg_level;
        // blocks that are merged in parallel do not see each other
        let apart = |x: i32, y: i32| pb.x >> level != x >> level || pb.y >> level != y >> level;
        macro_rules! near {
            ($x:expr, $y:expr, $motion:expr) => {
                if apart($x, $y) {
                    $motion
                } else {
                    Motion::NONE
                }
            };
        }
        let second = pb.index == 1;
        let beside = matches!(part, Part::Columns | Part::ColumnsLeft | Part::ColumnsRight);
        let stacked = matches!(part, Part::Rows | Part::RowsUp | Part::RowsDown);
        let mut list = [Motion::NONE; 6];
        let mut n = 0;
        // the next candidate if it is none of those before, and the end of the search if it is
        // the one
        macro_rules! add {
            ($m:expr $(, $but:expr)*) => {{
                let m = $m;
                if m.exists() $(&& m != $but)* {
                    if n == wanted {
                        return m;
                    }
                    list[n] = m;
                    n += 1;
                }
            }};
        }
        let a1 = if second && beside { Motion::NONE } else { near!(pb.x - 1, pb.y + pb.h - 1, self.at_left(pb)) };
        add!(a1);
        // what B0 and B2 are compared with is the motion at B1 even where B1 itself is
        // dropped for being that of A1
        let b1 = if second && stacked { Motion::NONE } else { near!(pb.x + pb.w - 1, pb.y - 1, self.at_top(pb)) };
        add!(b1, a1);
        add!(near!(pb.x + pb.w, pb.y - 1, self.neighbour(pb, pb.x + pb.w, pb.y - 1)), b1);
        add!(near!(pb.x - 1, pb.y + pb.h, self.neighbour(pb, pb.x - 1, pb.y + pb.h)), a1);
        if n < 4 {
            add!(near!(pb.x - 1, pb.y - 1, self.at_corner(pb)), a1, b1);
        }
        let b_slice = self.h.kind == SliceType::B;
        if self.h.temporal_mvp && n < self.h.max_merge {
            let one = |l: usize| self.temporal(pb, l, 0).map_or((Mv::default(), -1), |mv| (mv, 0));
            let (a, b) = (one(0), if b_slice { one(1) } else { (Mv::default(), -1) });
            let m = Motion::of(a.0, b.0, [a.1, b.1]);
            if m.exists() {
                list[n] = m;
                n += 1;
            }
        }
        if n > wanted {
            return list[wanted];
        }
        if b_slice && n > 1 && n < self.h.max_merge {
            const PAIRS: [(usize, usize); 12] =
                [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (0, 3), (3, 0), (1, 3), (3, 1), (2, 3), (3, 2)];
            let first = n;
            for (a, b) in &PAIRS[..first * (first - 1)] {
                let (a, b) = (list[*a], list[*b]);
                if a.ref_idx[0] >= 0 && b.ref_idx[1] >= 0 {
                    let same = self.refs[0][a.ref_idx[0] as usize].poc == self.refs[1][b.ref_idx[1] as usize].poc;
                    if !same || a.mv[0] != b.mv[1] {
                        list[n] = Motion::of(a.mv[0], b.mv[1], [a.ref_idx[0], b.ref_idx[1]]);
                        n += 1;
                        if n == self.h.max_merge {
                            break;
                        }
                    }
                }
            }
            if n > wanted {
                return list[wanted];
            }
        }
        let refs = if b_slice { self.h.num_refs[0].min(self.h.num_refs[1]) } else { self.h.num_refs[0] };
        let i = wanted - n;
        let i = if i < refs { i as i8 } else { 0 };
        Motion::of(Mv::default(), Mv::default(), [i, if b_slice { i } else { -1 }])
    }

    // ------------------------------------------------------------------ vector prediction

    fn predict_mv(&self, pb: &Pb, l: usize, idx: usize, wanted: usize) -> Mv {
        let target = &self.refs[l][idx];
        // a vector to the very picture
        let exact = |m: &Motion| {
            [l, 1 - l].into_iter().find_map(|k| {
                let r = m.ref_idx[k];
                (r >= 0 && self.refs[k][r as usize].poc == target.poc).then(|| m.mv[k])
            })
        };
        // a vector to another one, scaled
        let scaled = |m: &Motion| {
            [l, 1 - l].into_iter().find_map(|k| {
                let r = self.refs[k].get(usize::try_from(m.ref_idx[k]).ok()?)?;
                if r.long_term != target.long_term {
                    return None;
                }
                Some(if r.long_term { m.mv[k] } else { scale(m.mv[k], self.poc - r.poc, self.poc - target.poc) })
            })
        };
        let left = [self.neighbour(pb, pb.x - 1, pb.y + pb.h), self.at_left(pb)];
        let have_left = left[0].exists() || left[1].exists();
        let mut a = left.iter().find_map(exact);
        if a.is_none() && have_left {
            a = left.iter().find_map(scaled);
        }
        if let (Some(a), 0) = (a, wanted) {
            return a;
        }
        let above = [self.neighbour(pb, pb.x + pb.w, pb.y - 1), self.at_top(pb), self.at_corner(pb)];
        let mut b = above.iter().find_map(exact);
        if !have_left {
            if b.is_some() {
                a = b;
            }
            b = above.iter().find_map(scaled);
        }
        let mut list = [Mv::default(); 3];
        let mut n = 0;
        for m in [a, b.filter(|b| a != Some(*b))].into_iter().flatten() {
            list[n] = m;
            n += 1;
        }
        if n < 2 && n <= wanted && self.h.temporal_mvp {
            if let Some(m) = self.temporal(pb, l, idx) {
                list[n] = m;
            }
        }
        list[wanted]
    }

    /// The vector of the collocated picture (8.5.3.2.8).
    fn temporal(&self, pb: &Pb, l: usize, idx: usize) -> Option<Mv> {
        let (x, y) = (pb.x + pb.w, pb.y + pb.h);
        let ctb = self.sps.log2_ctb;
        let mut mv = None;
        if pb.y >> ctb == y >> ctb && (y as usize) < self.sps.height && (x as usize) < self.sps.width {
            mv = self.collocated(x, y, l, idx);
        }
        mv.or_else(|| self.collocated(pb.x + pb.w / 2, pb.y + pb.h / 2, l, idx))
    }

    fn collocated(&self, x: i32, y: i32, l: usize, idx: usize) -> Option<Mv> {
        let col = &self.refs[self.h.collocated_list][self.h.collocated_ref];
        let (x, y) = (x as usize >> 4 << 4, y as usize >> 4 << 4);
        let p = &*col.pic;
        p.wait(p.rows_after(y >> p.log2_ctb));
        // SAFETY (both): the row of the block is decoded.
        let m = unsafe { p.motion.at(y / 4 * p.motion_w + x / 4) };
        let k = match m.ref_idx {
            [-1, -1] => return None,
            [-1, _] => 1,
            [_, -1] => 0,
            _ if self.no_backward => l,
            _ => 1 - self.h.collocated_list,
        };
        let slice = unsafe { p.slice_of.at((y >> p.log2_ctb) * p.ctb_w + (x >> p.log2_ctb)) };
        let (poc, long_term) = *p.slices.get(slice as usize)?.0[k].get(m.ref_idx[k] as usize)?;
        let target = &self.refs[l][idx];
        if long_term != target.long_term {
            return None;
        }
        let (td, tb) = (col.poc - poc, self.poc - target.poc);
        Some(if long_term || td == tb { m.mv[k] } else { scale(m.mv[k], td, tb) })
    }

    // ------------------------------------------------------------------ prediction

    /// Prediction without weights of luma (`first` 0), or of both chroma planes (1), which have
    /// all but the samples in common. `TAPS` of the filter, and fractional bits of the vectors.
    #[inline(always)]
    fn predict_plainly<const TAPS: usize, const FRAC: u32>(
        &mut self,
        first: usize,
        (x, y): (usize, usize),
        (w, h): (usize, usize),
        m: &Motion,
        lists: &[usize],
        // (not copied: it was written in halves)
        there: &[usize; 2],
    ) {
        let (sub_x, sub_y) = self.sps.sub(first);
        let depth = if first == 0 { self.sps.bit_depth_luma } else { self.sps.bit_depth_chroma } as u32;
        let (px, py, size) = (x >> sub_x, y >> sub_y, (w >> sub_x, h >> sub_y));
        let (pw, ph) = self.pic.size[first];
        // (quarters of a sample are two eighths where chroma has all samples)
        let more = (FRAC - 2 - sub_x, FRAC - 2 - sub_y);
        let sources = [lists[0], lists[lists.len() - 1]].map(|l| {
            let vector = ((m.mv[l].x as i32) << more.0, (m.mv[l].y as i32) << more.1);
            let rows = (there[l] >> sub_y).min(ph);
            (l, vector, inter::locate::<TAPS, FRAC>((px, py), size, vector, (pw, rows)))
        });
        for c in first..=2 * first {
            // SAFETY: as in `samples`.
            let dst = unsafe { self.planes[c].get_mut(py * pw + px..(py + size.1) * pw) };
            let scratch = &mut *self.scratch;
            let [a, _, spare] = &mut *scratch.blocks;
            for (n, (l, vector, from)) in sources.iter().take(lists.len()).enumerate() {
                let samples = &self.ref_planes[*l][m.ref_idx[*l] as usize][c];
                // the last prediction goes to the picture at once, the other waits in `a`
                let target = match (n, n + 1 == lists.len()) {
                    (0, true) => Target::Picture(&mut *dst, pw, None),
                    (0, false) => Target::Block(&mut *a),
                    _ => Target::Picture(&mut *dst, pw, Some(&*a)),
                };
                let spare = Spare { area: &mut *scratch.area, block: &mut *spare };
                if let Some(r) = from {
                    // SAFETY: these rows are published.
                    let data = unsafe { samples.get(r.clone()) };
                    inter::fetch_inside::<P, TAPS, FRAC>(data, pw, size, *vector, depth, spare.block, target);
                    continue;
                }
                // the rows the filter takes in, and one more for vectors that read past the block
                let (first, end) = inter::rows(py as i32, size.1, *vector, c > 0, ph);
                let end = (end + 1).min(there[*l] >> sub_y).min(ph);
                // SAFETY: these rows are published.
                let data = unsafe { samples.get(first * pw..end * pw) };
                let plane = Plane { data, first, w: pw, h: ph };
                inter::fetch(plane, px as i32, py as i32, size, *vector, c > 0, depth, spare, target);
            }
        }
    }

    fn predict_inter(&mut self, x: usize, y: usize, w: usize, h: usize, m: &Motion) {
        let lists: &[usize] = match m.ref_idx {
            [_, -1] => &[0],
            [-1, _] => &[1],
            _ => &[0, 1],
        };
        // Wait for the rows the filters take in. For chroma that is up to one row of luma more
        // than for luma.
        let mut there = [0; 2];
        for &l in lists {
            let height = self.sps.height;
            let (_, end) = inter::rows(y as i32, h, (m.mv[l].x as i32, m.mv[l].y as i32), false, height);
            let rows = if end + 1 >= height { DONE } else { end + 1 };
            there[l] = self.refs[l][m.ref_idx[l] as usize].pic.wait(rows);
        }
        if self.h.weights.is_none() {
            self.predict_plainly::<8, 2>(0, (x, y), (w, h), m, lists, &there);
            if self.sps.planes() > 1 {
                self.predict_plainly::<4, 3>(1, (x, y), (w, h), m, lists, &there);
            }
            return;
        }
        for c in 0..self.sps.planes() {
            let (chroma, (sub_x, sub_y)) = ((c > 0) as usize, self.sps.sub(c));
            let depth = if c == 0 { self.sps.bit_depth_luma } else { self.sps.bit_depth_chroma } as u32;
            let (px, py, size) = (x >> sub_x, y >> sub_y, (w >> sub_x, h >> sub_y));
            // (quarters of a sample are two eighths where chroma has all samples)
            let more = (chroma as u32 - sub_x, chroma as u32 - sub_y);
            let vector = |l: usize| ((m.mv[l].x as i32) << more.0, (m.mv[l].y as i32) << more.1);
            let (pw, ph) = self.pic.size[c];
            // weights that change nothing are none
            let weight = |l: usize| {
                let t = self.h.weights.as_ref()?;
                t[l].get(usize::try_from(m.ref_idx[l]).ok()?).map(|r| r[c])
            };
            let plain = (1 << self.h.weight_shift[chroma], 0);
            let weighted = self.h.weights.is_some() && lists.iter().any(|l| weight(*l).is_some_and(|w| w != plain));
            let weights = weighted.then(|| Weighting {
                shift: self.h.weight_shift[chroma],
                by_list: [lists[0], lists[lists.len() - 1]].map(|l| weight(l).unwrap_or(plain)),
            });
            // SAFETY: as in `samples`.
            let dst = unsafe { self.planes[c].get_mut(py * pw + px..(py + size.1) * pw) };
            let scratch = &mut *self.scratch;
            let [a, b, spare] = &mut *scratch.blocks;
            for (n, &l) in lists.iter().enumerate() {
                let r = m.ref_idx[l] as usize;
                // the rows the filter takes in, and one more for vectors that read past the block
                let (first, end) = inter::rows(py as i32, size.1, vector(l), c > 0, ph);
                let end = (end + 1).min(there[l] >> sub_y).min(ph);
                // SAFETY: these rows are published.
                let data = unsafe { self.ref_planes[l][r][c].get(first * pw..end * pw) };
                let plane = Plane { data, first, w: pw, h: ph };
                let last = n + 1 == lists.len() && weights.is_none();
                // the last prediction goes to the picture at once, the others wait in `a` and `b`
                let target = match (n, last) {
                    (0, true) => Target::Picture(&mut *dst, pw, None),
                    (0, false) => Target::Block(&mut *a),
                    (_, true) => Target::Picture(&mut *dst, pw, Some(&*a)),
                    (_, false) => Target::Block(&mut *b),
                };
                let spare = Spare { area: &mut *scratch.area, block: &mut *spare };
                inter::fetch(plane, px as i32, py as i32, size, vector(l), c > 0, depth, spare, target);
            }
            if weights.is_some() {
                P::combine(dst, pw, size, (a, (lists.len() == 2).then_some(b)), weights, depth);
            }
        }
    }
}
