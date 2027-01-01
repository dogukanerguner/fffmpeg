//! What decoders expect the motion of a block to be (H.265 clause 8.5.3.2): merge candidates and
//! predictions of vectors.
use crate::code::{Grid, Motion, Mv, Order, Part};

/// The most references of a list.
pub const MAX_REFS: usize = 16;

/// The motion of a picture, which later ones predict theirs from.
pub struct Past<'a> {
    pub motion: &'a Grid<Motion>,
    pub poc: i32,
    /// POCs of its references.
    pub refs: [[i32; MAX_REFS]; 2],
}

/// What is the same for all blocks of a picture.
pub struct Lists<'a> {
    pub poc: i32,
    /// POCs of the references, and how many there are.
    pub refs: [[i32; MAX_REFS]; 2],
    pub count: [usize; 2],
    /// A B slice.
    pub b: bool,
    /// The collocated picture, and the list it is from.
    pub past: Option<Past<'a>>,
    pub past_list: usize,
    /// No reference comes after this picture.
    pub no_backward: bool,
    pub max_merge: usize,
    pub order: Order,
}

/// A prediction block and the coding block it is in.
#[derive(Clone, Copy, Debug)]
pub struct Pb {
    pub cx: i32,
    pub cy: i32,
    pub cs: i32,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    /// The second one of the coding block, and how that is divided.
    pub second: bool,
    pub part: Part,
}

/// A vector for a distance of `tb` pictures, made from one for `td`.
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

impl Lists<'_> {
    #[inline(always)]
    fn near(&self, g: &Grid<Motion>, pb: &Pb, x: i32, y: i32) -> Motion {
        let inside = x >= pb.cx && y >= pb.cy && x < pb.cx + pb.cs && y < pb.cy + pb.cs;
        if inside || self.order.available(pb.x, pb.y, x, y) {
            g.at(x as usize / 4, y as usize / 4)
        } else {
            Motion::NONE
        }
    }

    /// The motion at the places that candidates come from: below left, left; above right, above,
    /// above left.
    pub fn around(&self, g: &Grid<Motion>, pb: &Pb) -> [Motion; 5] {
        let (left, top) = (pb.x - 1, pb.y - 1);
        [(left, pb.y + pb.h), (left, pb.y + pb.h - 1), (pb.x + pb.w, top), (pb.x + pb.w - 1, top), (left, top)]
            .map(|(x, y)| self.near(g, pb, x, y))
    }

    /// The merge candidates of a block; all `max_merge` are there.
    pub fn merge(&self, g: &Grid<Motion>, pb: &Pb) -> [Motion; 5] {
        let mut list = [Motion::NONE; 5];
        let mut n = 0;
        let max = self.max_merge;
        let [a0, mut a1, b0, mut b1, b2] = self.around(g, pb);
        // (with the other half of the block it would be one block)
        if pb.second && matches!(pb.part, Part::Columns | Part::ColumnsLeft | Part::ColumnsRight) {
            a1 = Motion::NONE;
        }
        if pb.second && matches!(pb.part, Part::Rows | Part::RowsUp | Part::RowsDown) {
            b1 = Motion::NONE;
        }
        let mut add = |m: Motion, unlike: &[Motion]| {
            if m.exists() && !unlike.contains(&m) {
                list[n] = m;
                n += 1;
            }
            n
        };
        add(a1, &[]);
        add(b1, &[a1]);
        add(b0, &[b1]);
        if add(a0, &[a1]) < 4 {
            add(b2, &[a1, b1]);
        }
        // (five are found only by a decoder that looks for more than there may be)
        n = n.min(max);
        if n < max {
            let mut m = Motion::NONE;
            for l in 0..1 + self.b as usize {
                if let Some(mv) = self.temporal(pb, l, 0) {
                    (m.mv[l], m.refs[l]) = (mv, 0);
                }
            }
            if m.exists() {
                list[n] = m;
                n += 1;
            }
        }
        if self.b && n > 1 && n < max {
            const PAIRS: [(usize, usize); 12] =
                [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (0, 3), (3, 0), (1, 3), (3, 1), (2, 3), (3, 2)];
            let first = n;
            for (a, b) in &PAIRS[..first * (first - 1)] {
                let (a, b) = (list[*a], list[*b]);
                if a.refs[0] < 0 || b.refs[1] < 0 {
                    continue;
                }
                let same = self.refs[0][a.refs[0] as usize] == self.refs[1][b.refs[1] as usize];
                if !same || a.mv[0] != b.mv[1] {
                    list[n] = Motion { mv: [a.mv[0], b.mv[1]], refs: [a.refs[0], b.refs[1]] };
                    n += 1;
                    if n == max {
                        break;
                    }
                }
            }
        }
        let refs = if self.b { self.count[0].min(self.count[1]) } else { self.count[0] };
        for i in 0..max.saturating_sub(n) {
            let r = if i < refs { i as i8 } else { 0 };
            list[n + i] = Motion { mv: [Mv::default(); 2], refs: [r, if self.b { r } else { -1 }] };
        }
        if pb.w + pb.h == 12 {
            for m in list.iter_mut().filter(|m| m.both()) {
                (m.mv[1], m.refs[1]) = (Mv::default(), -1);
            }
        }
        list
    }

    /// The two predictions of a vector to reference `idx` of list `l`. `all`: what is [`Lists::around`] it.
    pub fn predict(&self, all: &[Motion; 5], pb: &Pb, l: usize, idx: usize) -> [Mv; 2] {
        let target = self.refs[l][idx];
        // a vector to the very picture
        let exact = |m: &Motion| {
            [l, 1 - l].into_iter().find_map(|k| {
                let r = m.refs[k];
                (r >= 0 && self.refs[k][r as usize] == target).then(|| m.mv[k])
            })
        };
        // one to another picture
        let scaled = |m: &Motion| {
            [l, 1 - l].into_iter().find_map(|k| {
                let r = usize::try_from(m.refs[k]).ok()?;
                Some(scale(m.mv[k], self.poc - self.refs[k][r], self.poc - target))
            })
        };
        let (left, above) = all.split_at(2);
        let have_left = left[0].exists() || left[1].exists();
        let mut a = left.iter().find_map(exact);
        if a.is_none() && have_left {
            a = left.iter().find_map(scaled);
        }
        let mut b = above.iter().find_map(exact);
        if !have_left {
            if b.is_some() {
                a = b;
            }
            b = above.iter().find_map(scaled);
        }
        let mut list = [Mv::default(); 2];
        let mut n = 0;
        for m in [a, b.filter(|b| a != Some(*b))].into_iter().flatten() {
            list[n] = m;
            n += 1;
        }
        if n < 2 {
            if let Some(m) = self.temporal(pb, l, idx) {
                list[n] = m;
            }
        }
        list
    }

    fn temporal(&self, pb: &Pb, l: usize, idx: usize) -> Option<Mv> {
        let past = self.past.as_ref()?;
        let (x, y) = (pb.x + pb.w, pb.y + pb.h);
        let ctb = self.order.log2_ctb;
        let mut mv = None;
        if pb.y >> ctb == y >> ctb && y < self.order.h && x < self.order.w {
            mv = self.collocated(past, x, y, l, idx);
        }
        mv.or_else(|| self.collocated(past, pb.x + pb.w / 2, pb.y + pb.h / 2, l, idx))
    }

    fn collocated(&self, past: &Past, x: i32, y: i32, l: usize, idx: usize) -> Option<Mv> {
        let m = past.motion.at(x as usize >> 4 << 2, y as usize >> 4 << 2);
        let k = match m.refs {
            [-1, -1] => return None,
            [-1, _] => 1,
            [_, -1] => 0,
            _ if self.no_backward => l,
            _ => 1 - self.past_list,
        };
        let (td, tb) = (past.poc - past.refs[k][m.refs[k] as usize & 15], self.poc - self.refs[l][idx]);
        Some(if td == tb { m.mv[k] } else { scale(m.mv[k], td, tb) })
    }
}
