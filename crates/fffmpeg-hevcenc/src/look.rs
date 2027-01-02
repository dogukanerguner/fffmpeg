//! What the look-ahead knows of pictures: each at half the size, what blocks of 16x16 cost with intra
//! prediction and from other pictures, and how flat, smooth or busy they are.
//!
//! Costs are Hadamard sums of 8x8 samples at half the size.
use crate::dsp::{self, Px};
use crate::fmath;
use crate::plan::{View, Weight};
use rayon::prelude::*;

/// Samples around a plane, and how far a block may reach outside.
const PAD: usize = 40;
const REACH: i32 = 28;

/// A luma plane at half the size, with a border.
pub struct Plane {
    data: Vec<u8>,
    pub stride: usize,
    pub w: usize,
    pub h: usize,
}

impl Plane {
    fn new(w: usize, h: usize) -> Plane {
        let stride = (w + 2 * PAD).next_multiple_of(16);
        Plane { data: vec![0; stride * (h + 2 * PAD)], stride, w, h }
    }

    /// The sample at a place inside or in the border.
    #[inline(always)]
    fn at(&self, x: i32, y: i32) -> *const u8 {
        let i = (y + PAD as i32) as usize * self.stride + (x + PAD as i32) as usize;
        debug_assert!(i < self.data.len());
        // SAFETY: in the buffer: callers stay inside the border (checked where vectors are limited).
        unsafe { self.data.as_ptr().add(i) }
    }

    /// The rows above and below the picture.
    fn extend(&mut self) {
        let (s, first, last) = (self.stride, PAD * self.stride, (PAD + self.h - 1) * self.stride);
        for y in 0..PAD {
            self.data.copy_within(first..first + s, y * s);
            self.data.copy_within(last..last + s, (PAD + self.h + y) * s);
        }
    }

    /// Of a brightness as `w` makes it.
    fn weighted(&self, w: &Weight) -> Plane {
        let (scale, offset, shift) = (w.scale[0] as i32, w.offset[0] as i32, w.shift[0] as u32);
        let round = 1 << shift >> 1;
        let table: [u8; 256] =
            std::array::from_fn(|v| (((v as i32 * scale + round) >> shift) + offset).clamp(0, 255) as u8);
        Plane { data: self.data.iter().map(|v| table[*v as usize]).collect(), ..*self }
    }
}

/// Mean and variance of the planes, on the scale of 8 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub mean: [f64; 3],
    pub var: [f64; 3],
}

impl Stats {
    /// Contrast of a plane relative to that of `r`.
    fn scale(&self, r: &Stats, c: usize) -> f64 {
        // (that of a nearly flat plane is noise)
        if self.var[c] < 0.5 || r.var[c] < 0.5 {
            return 1.0;
        }
        (self.var[c] / r.var[c]).sqrt()
    }

    /// Could weights help the prediction from `r`?
    fn differs(&self, r: &Stats) -> bool {
        (self.mean[0] - r.mean[0]).abs() >= 0.4 || (self.scale(r, 0) - 1.0).abs() >= 0.015
    }

    /// The weight that gives `r` the mean and contrast of this one.
    pub fn weight(&self, r: &Stats) -> Option<Weight> {
        self.weight_up_to(r, [7; 2])
    }

    /// The same for several references. They have their denominators in common.
    pub fn weights(&self, refs: &[Option<&Stats>]) -> Vec<Option<Weight>> {
        let all = |most| refs.iter().map(|r| r.and_then(|r| self.weight_up_to(r, most))).collect::<Vec<_>>();
        let most = all([7; 2]).iter().flatten().fold([7; 2], |m: [u8; 2], w| [0, 1].map(|i| m[i].min(w.shift[i])));
        let out = all(most);
        debug_assert!(out.iter().flatten().all(|w| w.shift == most));
        out
    }

    fn weight_up_to(&self, r: &Stats, most: [u8; 2]) -> Option<Weight> {
        // a scale is coded as its difference to 1, in 8 bits
        let fine = |s: f64| (0..=7u8).rev().find(|d| ((s - 1.0) * (1 << d) as f64).abs() <= 127.0).unwrap_or(0);
        let scale = [0, 1, 2].map(|c| self.scale(r, c));
        let shift = [fine(scale[0]).min(most[0]), fine(scale[1]).min(fine(scale[2])).min(most[1])];
        let mut w = Weight { shift, scale: [0; 3], offset: [0; 3] };
        let mut plain = true;
        for c in 0..3 {
            let one = (1 << shift[(c > 0) as usize]) as f64;
            let s = (scale[c] * one).round().clamp(one - 128.0, one + 127.0).max(0.0);
            // (offsets of chroma are coded in 10 bits, as the difference to what the scale does to the middle)
            let most = if c > 0 { 128.0 - (128.0 * s / one).floor() + 511.0 } else { 127.0 };
            let o = (self.mean[c] - r.mean[c] * s / one).round().min(most).clamp(-128.0, 127.0);
            (w.scale[c], w.offset[c]) = (s as i16, o as i16);
            plain &= s == one && o == 0.0;
        }
        (!plain).then_some(w)
    }
}

/// A picture as the look-ahead sees it. Blocks are 16x16 samples of the source, in rows of `bw`.
pub struct Small {
    pub display: i64,
    pub plane: Plane,
    pub bw: usize,
    pub bh: usize,
    /// Cost of intra prediction.
    pub intra: Vec<u16>,
    pub intra_sum: u64,
    /// `log2(variance + 1)` of all planes.
    pub energy: Vec<f32>,
    /// How much blocks are part of a gradient without dither or noise, 0 to 1.
    pub calm: Vec<f32>,
    /// How much the picture is a gradient: whether nearly all blocks with anything in them are calm.
    pub gradient: f32,
    /// What a block counts for where others are predicted from it: more if it is quantised finely.
    pub weight: Vec<f32>,
    pub stats: Stats,
    /// Only every other block is looked at, and briefly.
    pub sparse: bool,
}

/// Does a block take over what was found for the one on its left? They form a checkerboard.
#[inline(always)]
fn copies_left(sparse: bool, x: usize, y: usize) -> bool {
    sparse && x > 0 && (x + y) & 1 == 1
}

impl Small {
    pub fn new<P: Px>(v: &View<P>, display: i64, sparse: bool) -> Small {
        let (bw, bh) = (v.width.div_ceil(16), v.height.div_ceil(16));
        let mut plane = Plane::new(bw * 8, bh * 8);
        let stride = plane.stride;
        plane.data[PAD * stride..][..bh * 8 * stride].par_chunks_mut(stride * 8).enumerate().for_each(|(by, rows)| {
            for (y, row) in rows.chunks_mut(stride).enumerate() {
                half_row(v, by * 8 + y, row);
            }
        });
        plane.extend();

        #[derive(Clone, Copy, Default)]
        struct Found {
            intra: u16,
            energy: f32,
            calm: f32,
            sums: [[u64; 2]; 3],
        }
        let mut found = vec![Found::default(); bw * bh];
        let shift = 1.0 / (1u32 << (2 * (v.depth - 8))) as f32;
        found.par_chunks_mut(bw).enumerate().for_each(|(by, row)| {
            for bx in 0..bw {
                let intra = if copies_left(sparse, bx, by) {
                    row[bx - 1].intra
                } else {
                    intra_cost(&plane, bx as i32 * 8, by as i32 * 8, bx > 0, by > 0)
                };
                let mut f = Found { intra, ..Found::default() };
                let mut vars = [0.0; 3];
                for c in 0..v.count {
                    let (sum, squares, n) = block_sums(v, c, bx, by);
                    f.sums[c] = [sum as u64, squares];
                    vars[c] = (squares as f64 - (sum as f64 * sum as f64) / n as f64) as f32 / n as f32 * shift;
                }
                // (chroma counts as much as that of 4:2:0)
                let all = vars[0] + 0.25 * (vars[1] + vars[2]);
                f.energy = fmath::log2((all + 1.0) as f64) as f32;
                // (luma alone: chroma has no dither where luma has none)
                if all > 1.0 / 256.0 && all < 511.0 {
                    f.calm = calm_of(all, roughness(v, bx, by) * shift / (vars[0] + 12.0 / 256.0));
                }
                row[bx] = f;
            }
        });

        let mut stats = Stats::default();
        let one = (1u32 << (v.depth - 8)) as f64;
        for c in 0..v.count {
            let (sw, sh) = size(v, c);
            let n = (sw * sh) as f64;
            let sum = found.iter().map(|f| f.sums[c][0]).sum::<u64>() as f64;
            let squares = found.iter().map(|f| f.sums[c][1]).sum::<u64>() as f64;
            stats.mean[c] = sum / one / n;
            stats.var[c] = (squares / (one * one) / n - stats.mean[c] * stats.mean[c]).max(0.0);
        }
        let busy = found.iter().filter(|f| f.energy >= 0.006).count();
        let share = found.iter().map(|f| f.calm).sum::<f32>() / busy.max(1) as f32;
        let energy: Vec<f32> = found.iter().map(|f| f.energy).collect();
        Small {
            display,
            bw,
            bh,
            intra_sum: found.iter().map(|f| f.intra as u64).sum(),
            intra: found.iter().map(|f| f.intra).collect(),
            weight: energy.iter().map(|e| fmath::exp2(-adapted(*e) as f64 / 6.0) as f32).collect(),
            energy,
            calm: found.iter().map(|f| f.calm).collect(),
            gradient: ((share - 0.78) * 10.0).clamp(0.0, 1.0),
            plane,
            stats,
            sparse,
        }
    }
}

/// Columns and rows of a plane.
fn size<P>(v: &View<P>, c: usize) -> (usize, usize) {
    match c {
        0 => (v.width, v.height),
        _ => (v.width.div_ceil(1 << v.shift.0), v.height.div_ceil(1 << v.shift.1)),
    }
}

/// Row `y` at half the size with its border; the last column and row go on for ever.
fn half_row<P: Px>(v: &View<P>, y: usize, out: &mut [u8]) {
    let row = |y: usize| &v.planes[0][y.min(v.height - 1) * v.stride[0]..][..v.width];
    let (a, b) = (row(2 * y), row(2 * y + 1));
    let w = v.width.div_ceil(2);
    let (left, rest) = out.split_at_mut(PAD);
    if v.height > 1 && 2 * y + 1 < v.height {
        // SAFETY: two rows `stride` apart, twice as long.
        unsafe { dsp::halve(a.as_ptr(), v.stride[0], &mut rest[..v.width / 2], v.depth) };
    } else {
        for (x, o) in rest[..v.width / 2].iter_mut().enumerate() {
            *o = mean4([a[2 * x], a[2 * x + 1], b[2 * x], b[2 * x + 1]], v.depth);
        }
    }
    if v.width % 2 == 1 {
        let (p, q) = (a[v.width - 1], b[v.width - 1]);
        rest[w - 1] = mean4([p, p, q, q], v.depth);
    }
    left.fill(rest[0]);
    let last = rest[w - 1];
    rest[w..].fill(last);
}

fn mean4<P: Px>(v: [P; 4], depth: u32) -> u8 {
    let sum: i32 = v.iter().map(|v| v.get()).sum();
    ((sum + (1 << (depth - 7))) >> (depth - 6)).min(255) as u8
}

/// Sum and sum of squares of what a block has in a plane, and how many samples that is.
fn block_sums<P: Px>(v: &View<P>, c: usize, bx: usize, by: usize) -> (u32, u64, usize) {
    let (pw, ph) = size(v, c);
    let (w, h) = if c == 0 { (16, 16) } else { (16 >> v.shift.0, 16 >> v.shift.1) };
    // (a last chroma block can be empty only where there is no column of it: not with sizes rounded up)
    let (x, y) = (bx * w, by * h);
    let (w, h) = (w.min(pw - x), h.min(ph - y));
    let p = &v.planes[c][y * v.stride[c] + x..];
    if w % 2 == 0 && h % 2 == 0 {
        assert!(p.len() >= (h - 1) * v.stride[c] + w);
        // SAFETY: as just checked.
        let (s, q) = unsafe { dsp::moments(p.as_ptr(), v.stride[c], w, h) };
        return (s, q, w * h);
    }
    let all = (0..h).flat_map(|y| &p[y * v.stride[c]..][..w]).map(|v| v.get() as u32);
    let (s, q) = all.fold((0, 0), |(s, q), v| (s + v, q + (v * v) as u64));
    (s, q, w * h)
}

/// Mean squared difference between neighbouring luma samples of a block, both ways together.
fn roughness<P: Px>(v: &View<P>, bx: usize, by: usize) -> f32 {
    let (x, y, s) = (bx * 16, by * 16, v.stride[0]);
    // (one column and row less at the edge of the picture, and whole eights, which are enough)
    let (w, h) = ((v.width - x - 1).min(16) & !7, (v.height - y - 1).min(16) & !7);
    if w == 0 || h == 0 {
        return 4.0;
    }
    let p = v.planes[0][y * s + x..].as_ptr();
    // SAFETY: the block and those one column and row on are inside.
    let sum = unsafe { dsp::sse(p, s, p.add(1), s, w, h) + dsp::sse(p, s, p.add(s), s, w, h) };
    sum as f32 / (w * h) as f32
}

// ---- adaptive quantisation (values measured with libfffh264)

/// Energy of blocks that have nothing but a gradient, or the dither of one.
const FLAT: f32 = 1.9;
/// Slope and zero of [`adapted`].
const AQ: [f32; 2] = [0.8, 6.4];
/// Least QP offset, that of `FLAT`.
const LEAST: f32 = AQ[0] * (FLAT - AQ[1]);
/// How much faster than it has fallen the offset rises again below `FLAT`: a pure gradient is predicted
/// well at any QP, and its steps of one level cost more bits than they are worth.
const SMOOTH: f32 = 1.5;

/// The QP offset for an energy: coarser where the picture is busy, finer where it is flat.
pub fn adapted(energy: f32) -> f32 {
    let offset = (AQ[0] * (energy - AQ[1])).clamp(-12.0, 8.0);
    if offset < LEAST {
        LEAST + (LEAST - offset) * SMOOTH
    } else {
        offset
    }
}

/// How smooth a block is: 0 where there may be dither, 1 where there is nothing at all.
pub fn smooth(energy: f32) -> f32 {
    (FLAT - energy).max(0.0) / FLAT
}

/// How many steps finer a block of a gradient is quantised: the more the fewer levels it has.
pub fn finer(energy: f32, b: bool) -> f32 {
    ((FLAT - energy) * 0.6).clamp(0.0, 1.0) * if b { 5.5 } else { 9.5 }
}

/// How much of a block is faint texture (paper, soft light). That is lost at the QP of its variance, and
/// structural similarity with it.
pub fn faint(energy: f32) -> f32 {
    (energy - FLAT).clamp(0.0, 1.0) * (4.7 - energy).clamp(0.0, 1.0)
}

/// How much a block of this variance is part of a gradient by its `roughness`, the squared differences
/// between neighbours over the variance: dither and noise have 2 to 4, a step of one level at most 1. A
/// hard edge has 0.25 and a steep ramp less.
fn calm_of(variance: f32, roughness: f32) -> f32 {
    let calm = if variance < 15.0 { (1.75 - roughness) * 2.0 } else { (0.2 - roughness) * 10.0 };
    calm.clamp(0.0, 1.0)
}

// ---- costs

/// Cheapest of DC, vertical, horizontal and gradient prediction from the neighbours in the source.
fn intra_cost(plane: &Plane, x: i32, y: i32, left: bool, top: bool) -> u16 {
    let (p, s) = (plane.at(x, y), plane.stride);
    // SAFETY: the block is inside the picture, and its neighbours at least in the border.
    unsafe {
        let above: [u8; 8] = p.sub(s).cast::<[u8; 8]>().read_unaligned();
        let beside: [u8; 8] = std::array::from_fn(|i| *p.add(i * s).sub(1));
        let sum = |v: [u8; 8]| v.iter().map(|v| *v as u32).sum::<u32>();
        let dc = match (top, left) {
            (true, true) => (sum(above) + sum(beside) + 8) >> 4,
            (true, false) => (sum(above) + 4) >> 3,
            (false, true) => (sum(beside) + 4) >> 3,
            _ => 128,
        } as u8;
        let cost = |b: &[u8; 64]| dsp::satd(p, s, b.as_ptr(), 8, 8, 8);
        let mut best = cost(&[dc; 64]);
        if top {
            best = best.min(cost(&std::array::from_fn(|i| above[i % 8])));
        }
        if left {
            best = best.min(cost(&std::array::from_fn(|i| beside[i / 8])));
        }
        if top && left {
            let (t, l, c) = (above.map(|v| v as i32), beside.map(|v| v as i32), *p.sub(s + 1) as i32);
            let slope = |v: [i32; 8]| {
                let ends = (1..4).map(|i| i as i32 * (v[3 + i] - v[3 - i])).sum::<i32>() + 4 * (v[7] - c);
                (17 * ends + 16) >> 5
            };
            let (b, d, a) = (slope(t), slope(l), 16 * (t[7] + l[7]));
            best = best.min(cost(&std::array::from_fn(|i| {
                let (x, y) = ((i % 8) as i32, (i / 8) as i32);
                ((a + b * (x - 3) + d * (y - 3) + 16) >> 5).clamp(0, 255) as u8
            })));
        }
        (best + 6).min(u16::MAX as u32) as u16
    }
}

/// What was found for a block.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Found {
    /// The least of intra and inter prediction.
    pub cost: u16,
    /// 0 intra, 1 list 0, 2 list 1, 3 both.
    pub mode: u8,
    /// Vectors in samples of the source (halves of one here).
    pub mv: [[i16; 2]; 2],
}

/// A picture predicted from one or two others.
pub struct Est {
    pub cost: u64,
    pub blocks: Vec<Found>,
    /// How much of the picture is intra predicted, 0 to 1.
    pub intra: f32,
    /// A vector that a good part of the picture moves by and the search of blocks did not find from its
    /// usual starting points (scrolling, fast pans).
    pub global: [i16; 2],
    /// The references are weighted.
    pub weighted: bool,
    /// How much noise there is in every part of the picture, which no reference predicts: 0 to 1.
    pub noise: f32,
    /// Towards the picture before: it does not look like that one, see [`differs`].
    pub other: bool,
}

#[inline(always)]
fn vector_bits(d: i32) -> u32 {
    2 * (32 - (d.unsigned_abs() + 1).leading_zeros()) - 1
}

/// A block, or what is halfway between two.
type At = (*const u8, Option<*const u8>);

/// The block at `x`, `y` displaced by `mv`, of which one part at most is odd.
#[inline(always)]
fn displaced(r: &Plane, x: i32, y: i32, mv: [i32; 2]) -> At {
    let p = r.at(x + (mv[0] >> 1), y + (mv[1] >> 1));
    let next = if mv[1] & 1 != 0 { r.stride } else { 1 };
    (p, ((mv[0] | mv[1]) & 1 != 0).then(|| p.wrapping_add(next)))
}

struct Search<'a> {
    cur: *const u8,
    r: &'a Plane,
    x: i32,
    y: i32,
    pred: [i32; 2],
}

impl Search<'_> {
    #[inline(always)]
    fn bits(&self, mv: [i32; 2]) -> u32 {
        vector_bits(mv[0] - self.pred[0]) + vector_bits(mv[1] - self.pred[1])
    }
    /// Limits of a vector's part, in whole samples of the plane.
    #[inline(always)]
    fn range(&self, axis: usize) -> (i32, i32) {
        let (at, len) = [(self.x, self.r.w), (self.y, self.r.h)][axis];
        (-REACH - at, len as i32 + REACH - 8 - at)
    }
    /// Replaces `best` by the first of the cheapest of these whole vectors, if that is cheaper.
    #[inline(always)]
    fn try4(&self, best: &mut ([i32; 2], u32), v: [[i32; 2]; 4]) {
        let s = self.r.stride;
        // SAFETY: the vectors are within the limits, which keep blocks inside the border.
        let sad = unsafe { dsp::sad_x4(self.cur, s, v.map(|v| displaced(self.r, self.x, self.y, v).0), s, 8, 8) };
        for (v, sad) in v.into_iter().zip(sad) {
            let cost = sad + self.bits(v);
            if cost < best.1 {
                *best = (v, cost);
            }
        }
    }
    /// The best vector and its cost: Hadamard sum and bits.
    fn run(&self, from: &[[i32; 2]; 6], steps: usize, quick: bool) -> ([i16; 2], u32) {
        let (lx, ly) = (self.range(0), self.range(1));
        let limit = |v: [i32; 2]| [(v[0] >> 1).clamp(lx.0, lx.1) * 2, (v[1] >> 1).clamp(ly.0, ly.1) * 2];
        let f = from.map(limit);
        let mut best = ([0; 2], u32::MAX);
        self.try4(&mut best, [[0; 2], f[0], f[1], f[2]]);
        let first = best.0;
        if f[3..].iter().any(|v| *v != first) {
            self.try4(&mut best, [f[3], f[4], f[5], first]);
        }
        let s = self.r.stride;
        // a match this good needs no search
        if best.1 >= if quick { 192 } else { 96 } {
            let add = |c: [i32; 2], d: [i32; 2]| limit([c[0] + d[0], c[1] + d[1]]);
            for _ in 0..steps {
                let c = best.0;
                self.try4(&mut best, [[4, 0], [-4, 0], [2, 4], [2, -4]].map(|d| add(c, d)));
                self.try4(&mut best, [[-2, 4], [-2, -4], [0, 4], [0, -4]].map(|d| add(c, d)));
                if best.0 == c {
                    break;
                }
            }
            let c = best.0;
            self.try4(&mut best, [[2, 0], [-2, 0], [0, 2], [0, -2]].map(|d| add(c, d)));
            let c = best.0;
            for d in [[1, 0], [-1, 0], [0, 1], [0, -1]].into_iter().filter(|_| !quick) {
                let v = [c[0] + d[0], c[1] + d[1]];
                let inside = |v: i32, (a, b): (i32, i32)| v >= 2 * a && v < 2 * b;
                if !inside(v[0], lx) || !inside(v[1], ly) {
                    continue;
                }
                if let (p, Some(q)) = displaced(self.r, self.x, self.y, v) {
                    // SAFETY: as above.
                    let sad = unsafe { dsp::sad_mean(self.cur, s, [p, q], [s, s], 8, 8) };
                    if sad + self.bits(v) < best.1 {
                        best = (v, sad + self.bits(v));
                    }
                }
            }
        }
        let mut spare = [0; 64];
        let (p, sp) = self.block(best.0, &mut spare);
        // SAFETY: as above.
        let satd = unsafe { dsp::satd(self.cur, s, p, sp, 8, 8) };
        (best.0.map(|v| v as i16), satd + self.bits(best.0))
    }
    /// The samples at a vector, and how far their rows are apart.
    #[inline(always)]
    fn block(&self, mv: [i32; 2], spare: &mut [u8; 64]) -> (*const u8, usize) {
        let s = self.r.stride;
        match displaced(self.r, self.x, self.y, mv) {
            (p, None) => (p, s),
            (p, Some(q)) => {
                // SAFETY: inside the border.
                unsafe { dsp::mean(p, s, q, s, spare.as_mut_ptr(), 8, 8, 8) };
                (spare.as_ptr(), 8)
            }
        }
    }
}

/// Where a search begins: the vectors to list 0 of another estimate, times a factor by list.
pub type Hint<'a> = (&'a Est, [i32; 2]);

/// See [`Est::noise`]. Even where the picture is easiest to predict, much is left, and intra prediction is
/// hardly worse there. (Water leaves much as well, but texture that is found again is in all of it.)
fn noise_of(intra: &[u16], blocks: &[Found]) -> f32 {
    let tenth = |mut v: Vec<u16>| {
        let k = v.len() / 10;
        *v.select_nth_unstable(k).1 as f32
    };
    let least = tenth(blocks.iter().map(|b| b.cost).collect());
    if least <= 100.0 {
        return 0.0;
    }
    ((least - 100.0) / 120.0).min(1.0) * ((least / tenth(intra.to_vec()) - 0.6) * 4.0).clamp(0.0, 1.0)
}

/// `cur` predicted from `r0`, and `r1` if any.
fn estimate(cur: &Small, r0: &Plane, r1: Option<&Plane>, hint: Option<Hint>) -> Est {
    let (bw, n) = (cur.bw, cur.bw * cur.bh);
    let mut blocks = vec![Found::default(); n];
    let s = cur.plane.stride;
    blocks.par_chunks_mut(bw).enumerate().for_each(|(by, row)| {
        for bx in 0..bw {
            let i = by * bw + bx;
            if copies_left(cur.sparse, bx, by) {
                row[bx] = row[bx - 1];
                continue;
            }
            let (x, y) = (bx as i32 * 8, by as i32 * 8);
            let p = cur.plane.at(x, y);
            let mut f = Found { cost: cur.intra[i], ..Found::default() };
            let mut least = cur.intra[i] as u32;
            let mut spare = [[0u8; 64]; 2];
            let mut at = [(p, 0); 2];
            let mut bits = 0;
            for (l, r) in [Some(r0), r1].into_iter().enumerate() {
                let Some(r) = r else { continue };
                let left = if bx > 0 { row[bx - 1].mv[l].map(|v| v as i32) } else { [0; 2] };
                let search = Search { cur: p, r, x, y, pred: left };
                let mut from = [left; 6];
                if let Some((h, scale)) = hint {
                    let of = |v: [i16; 2]| v.map(|v| (v as i32 * scale[l]).clamp(-4000, 4000));
                    from[1] = of(h.blocks[i].mv[0]);
                    from[2] = of(h.blocks[(i + bw).min(n - 1)].mv[0]);
                    from[3] = of(h.blocks[(i + 1).min(n - 1)].mv[0]);
                    from[4] = of(h.global);
                }
                let few = cur.sparse || hint.is_some_and(|h| h.1[0] != 1);
                let (mv, cost) = search.run(&from, if few { 4 } else { 16 }, cur.sparse);
                f.mv[l] = mv;
                let mv = mv.map(|v| v as i32);
                at[l] = search.block(mv, &mut spare[l]);
                bits += search.bits(mv);
                if cost < least {
                    (least, f.mode) = (cost, 1 + l as u8);
                }
            }
            if r1.is_some() {
                let mut both = [0u8; 64];
                // SAFETY: blocks of 8x8 in the planes or beside.
                let cost = bits
                    + unsafe {
                        dsp::mean(at[0].0, at[0].1, at[1].0, at[1].1, both.as_mut_ptr(), 8, 8, 8);
                        dsp::satd(p, s, both.as_ptr(), 8, 8, 8)
                    };
                if cost < least {
                    (least, f.mode) = (cost, 3);
                }
            }
            f.cost = least.min(u16::MAX as u32) as u16;
            row[bx] = f;
        }
    });
    Est {
        noise: noise_of(&cur.intra, &blocks),
        cost: blocks.iter().map(|b| b.cost as u64).sum(),
        intra: blocks.iter().filter(|b| b.mode == 0).count() as f32 / n as f32,
        blocks,
        global: hint.map_or([0; 2], |(h, s)| h.global.map(|v| (v as i32 * s[0]).clamp(-4000, 4000) as i16)),
        weighted: false,
        other: false,
    }
}

/// `cur` from one or two references, which are weighted where that is the better way.
pub fn predict(cur: &Small, r0: &Small, r1: Option<&Small>, hint: Option<Hint>) -> Est {
    let plain = estimate(cur, &r0.plane, r1.map(|r| &r.plane), hint);
    let weights =
        [Some(r0), r1].map(|r| r.filter(|r| cur.stats.differs(&r.stats)).and_then(|r| cur.stats.weight(&r.stats)));
    if weights.iter().all(|w| w.is_none()) {
        return plain;
    }
    let plane = |r: &Small, w: &Option<Weight>| w.as_ref().map(|w| r.plane.weighted(w));
    let p0 = plane(r0, &weights[0]);
    let p1 = r1.and_then(|r| plane(r, &weights[1]));
    let again = estimate(cur, p0.as_ref().unwrap_or(&r0.plane), r1.map(|r| p1.as_ref().unwrap_or(&r.plane)), hint);
    if again.cost * 100 < plain.cost * 98 {
        Est { weighted: true, ..again }
    } else {
        plain
    }
}

/// [`predict`] from the picture before, with a search for motion out of reach of that of blocks where the
/// result is poor. `hint`: the same of the picture before.
pub fn predict_next(cur: &Small, prev: &Small, hint: Option<&Est>) -> Est {
    let mut est = predict(cur, prev, None, hint.map(|e| (e, [1, 0])));
    if let Some(global) = global_motion(cur, &prev.plane, &est).filter(|g| *g != est.global) {
        est.global = global;
        let again = estimate(cur, &prev.plane, None, Some((&est, [1, 0])));
        if again.cost < est.cost {
            est = again;
        } else {
            est.global = [0; 2];
        }
    }
    est.other = est.cost * 2 > cur.intra_sum && differs(&cur.plane, &prev.plane);
    est
}

/// Has the mean of a good part of the blocks changed? Noise that is new in every picture makes prediction
/// from another one look as bad as at a scene cut, but the means stay.
fn differs(a: &Plane, b: &Plane) -> bool {
    let sum = |p: &Plane, x: usize, y: usize| -> i32 {
        // SAFETY: the block is inside.
        unsafe { dsp::moments(p.at(x as i32 * 8, y as i32 * 8), p.stride, 8, 8).0 as i32 }
    };
    let (w, h) = (a.w / 8, a.h / 8);
    let changed = (0..w * h).filter(|i| (sum(a, i % w, i / w) - sum(b, i % w, i / w)).abs() > 96).count();
    changed as f32 > (w * h) as f32 * 0.1
}

/// How far [`global_motion`] looks along each axis, in samples of the plane.
const GLOBAL_RANGE: i32 = 96;

/// Looks for a displacement that many badly predicted blocks share: some of them search a long way along
/// both axes, and the vector most of them agree on wins.
fn global_motion(cur: &Small, r: &Plane, est: &Est) -> Option<[i16; 2]> {
    let (bw, n) = (cur.bw, cur.bw * cur.bh);
    let bad = |i: &usize| cur.intra[*i] >= 200 && est.blocks[*i].cost as u32 * 2 > cur.intra[*i] as u32;
    let count = (0..n).filter(bad).count();
    if count < (n / if cur.sparse { 8 } else { 32 }).max(8) {
        return None;
    }
    let asked: Vec<usize> = (0..n).filter(bad).step_by(count.div_ceil(32)).collect();
    let s = cur.plane.stride;
    let vote = |i: &usize| {
        let (x, y) = ((i % bw) as i32 * 8, (i / bw) as i32 * 8);
        let p = cur.plane.at(x, y);
        let sad = |mv: [i32; 2]| {
            // SAFETY: the vector keeps the block, and the sample after it, inside the picture.
            unsafe {
                match displaced(r, x, y, mv) {
                    (q, None) => dsp::sad(p, s, q, s, 8, 8),
                    (q, Some(t)) => dsp::sad_mean(p, s, [q, t], [s, s], 8, 8),
                }
            }
        };
        let zero = sad([0, 0]);
        let mut best = ([0, 0], zero);
        for axis in 0..2 {
            let (at, len) = [(x, r.w), (y, r.h)][axis];
            for d in (-GLOBAL_RANGE).max(-at) * 2..=GLOBAL_RANGE.min(len as i32 - 9 - at) * 2 {
                let mut mv = [0; 2];
                mv[axis] = d;
                let cost = sad(mv);
                if cost < best.1 {
                    best = (mv, cost);
                }
            }
        }
        (best.1 * 2 < zero).then_some(best.0)
    };
    let votes: Vec<[i32; 2]> = asked.par_iter().filter_map(vote).collect();
    let count = |v: &[i32; 2]| votes.iter().filter(|w| *w == v).count();
    let best = votes.iter().max_by_key(|v| (count(v), -v[0].abs() - v[1].abs(), v[0], v[1]))?;
    let n = count(best);
    (n * 4 >= asked.len() && n >= 3).then_some(best.map(|v| v as i16))
}

/// Adds to `out`, by list, what a picture takes from its references: of each block its own worth and what
/// others take from it (`taken`), as far as prediction explains it, and less where noise hides it. `scaled`: the estimate is that from the
/// picture before, and stands in for one from references this many times as far away.
pub fn propagate(
    cur: &Small,
    est: &Est,
    weighted: bool,
    taken: Option<&[f32]>,
    scaled: Option<[i32; 2]>,
    worth: f32,
    mut out: [Option<&mut [f32]>; 2],
) {
    let (bw, bh) = (cur.bw as i32, cur.bh as i32);
    for (i, b) in est.blocks.iter().enumerate().filter(|b| b.1.mode != 0) {
        let intra = cur.intra[i].max(1) as f32;
        let own = intra * worth * if weighted { cur.weight[i] } else { 1.0 };
        let amount = (own + taken.map_or(0.0, |t| t[i])) * (1.0 - (b.cost as f32 / intra).min(1.0))
            / (1.0 + est.noise * b.cost as f32 * (2.0 / 256.0));
        if amount <= 0.0 {
            continue;
        }
        let mode = if scaled.is_some() { 3 } else { b.mode };
        let amount = if mode == 3 { amount * 0.5 } else { amount };
        for l in 0..2 {
            let Some(o) = out[l].as_deref_mut().filter(|_| mode >> l & 1 != 0) else { continue };
            let mv = match scaled {
                Some(d) => b.mv[0].map(|v| v as i32 * d[l]),
                None => b.mv[l].map(|v| v as i32),
            };
            let (x, y) = ((i as i32 % bw) * 16 + mv[0], (i as i32 / bw) * 16 + mv[1]);
            let (fx, fy) = ((x & 15) as f32 / 16.0, (y & 15) as f32 / 16.0);
            for (dx, dy, part) in
                [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)]
            {
                let (x, y) = ((x >> 4) + dx, (y >> 4) + dy);
                if part > 0.0 && x >= 0 && y >= 0 && x < bw && y < bh {
                    o[(y * bw + x) as usize] += amount * part;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small(w: usize, h: usize, luma: &dyn Fn(i32, i32) -> i32) -> Small {
        let y: Vec<u8> = (0..w * h).map(|i| luma((i % w) as i32, (i / w) as i32).clamp(0, 255) as u8).collect();
        let c = vec![128u8; w.div_ceil(2) * h.div_ceil(2)];
        let v = View {
            planes: [&y, &c, &c],
            stride: [w, w.div_ceil(2), w.div_ceil(2)],
            width: w,
            height: h,
            shift: (1, 1),
            count: 3,
            depth: 8,
        };
        Small::new(&v, 0, false)
    }
    fn noise(x: i32, y: i32, seed: i32) -> i32 {
        let v = (x as u32).wrapping_mul(0x9e3779b1) ^ (y as u32).wrapping_mul(0x85ebca77) ^ (seed as u32 * 7919);
        (v.wrapping_mul(0xc2b2ae3d) >> 20) as i32
    }
    /// Something that can be found again.
    fn scene(x: i32, y: i32) -> i32 {
        128 + (60.0 * ((x as f32 / 9.0).sin() * (y as f32 / 7.0).cos())) as i32 + noise(x / 3, y / 3, 1) % 40
    }

    #[test]
    fn any_size() {
        for (w, h) in [(1, 1), (2, 2), (3, 17), (16, 16), (17, 15), (33, 1), (1, 40), (50, 34)] {
            let (a, b) = (small(w, h, &scene), small(w, h, &|x, y| scene(x + 2, y)));
            assert_eq!((a.bw, a.bh), (w.div_ceil(16), h.div_ceil(16)));
            let e = predict_next(&b, &a, None);
            assert_eq!(e.blocks.len(), a.bw * a.bh);
            predict(&b, &a, Some(&a), Some((&e, [2, -1])));
        }
    }

    #[test]
    fn motion_is_found() {
        let a = small(320, 192, &scene);
        let b = small(320, 192, &|x, y| scene(x + 6, y - 4));
        let e = predict_next(&b, &a, None);
        let right = e.blocks.iter().filter(|b| b.mode == 1 && b.mv[0] == [6, -4]).count();
        assert!(right * 10 > e.blocks.len() * 8, "{right} of {}", e.blocks.len());
        assert!(!e.other && e.cost * 3 < b.intra_sum);
        // a far one that all blocks share
        let c = small(320, 192, &|x, y| scene(x, y + 90));
        let e = predict_next(&c, &a, None);
        assert_eq!(e.global, [0, 90]);
    }

    #[test]
    fn fades_have_weights() {
        let a = small(320, 192, &scene);
        let b = small(320, 192, &|x, y| scene(x + 2, y) * 3 / 4 + 10);
        let e = predict_next(&b, &a, None);
        assert!(e.weighted && !e.other);
        let w = b.stats.weight(&a.stats).unwrap();
        assert!((w.scale[0] as f64 / (1 << w.shift[0]) as f64 - 0.75).abs() < 0.02, "{w:?}");
        assert!((w.offset[0] as f64 - 10.0).abs() <= 3.0, "{w:?}");
        assert!(a.stats.weight(&a.stats).is_none());
        // a much darker and a slightly darker reference
        let of = |mean: f64, var: f64| Stats { mean: [mean, 128.0, 128.0], var: [var, 20.0, 20.0] };
        let (cur, near, far) = (of(120.0, 900.0), of(110.0, 800.0), of(40.0, 100.0));
        let w = cur.weights(&[Some(&near), None, Some(&far)]);
        let (n, f) = (w[0].unwrap(), w[2].unwrap());
        assert!(n.shift == f.shift && w[1].is_none() && f.shift[0] == 5, "{w:?}");
        assert!([n, f].iter().all(|w| (-128..=127).contains(&(w.scale[0] - (1 << w.shift[0])))));
    }

    #[test]
    fn any_weight_can_be_coded() {
        for (from, to) in [(0.6, 300.0), (1.0, 25.0), (1.0, 40.0), (1.0, 2000.0), (900.0, 1.0)] {
            for (a, b) in [(1.0, 250.0), (20.0, 120.0), (128.0, 128.0), (250.0, 1.0)] {
                let of = |m: f64, v: f64| Stats { mean: [m; 3], var: [v; 3] };
                let Some(w) = of(b, to).weight(&of(a, from)) else { continue };
                for c in 1..3 {
                    // (7-58)
                    let taken = (128 * w.scale[c] as i32) >> w.shift[1];
                    let delta = (w.offset[c] as i32 - 128 + taken).clamp(-512, 511);
                    assert_eq!((128 + delta - taken).clamp(-128, 127), w.offset[c] as i32, "{from} {to} {a} {b}");
                }
            }
        }
    }

    #[test]
    fn new_noise_is_no_new_scene() {
        let of = |level: i32, seed: i32| small(320, 192, &|x, y| level + noise(x / 2, y / 2, seed) % 13);
        assert!(!predict_next(&of(60, 1), &of(60, 2), None).other);
        assert!(predict_next(&of(60, 1), &small(320, 192, &scene), None).other);
    }

    #[test]
    fn gradients_are_told_from_dither_and_edges() {
        let of = |luma: &dyn Fn(i32, i32) -> i32| small(160, 128, luma).gradient;
        assert_eq!(of(&|_, _| 90), 0.0, "flat");
        assert_eq!(of(&|x, y| 60 + (x + 2 * y) / 11), 1.0, "a gradient");
        assert_eq!(of(&|x, y| 60 + (x + 2 * y + 11 * ((x ^ y) & 1)) / 11), 0.0, "a dithered one");
        assert_eq!(of(&|x, _| if x / 20 % 2 == 0 { 30 } else { 200 }), 0.0, "bars");
    }

    #[test]
    fn flat_is_fine_and_busy_is_coarse() {
        assert!(adapted(FLAT) < adapted(0.5) && adapted(0.5) < adapted(0.0) && adapted(0.0) < adapted(5.0));
        assert!(adapted(FLAT) < adapted(3.0) && adapted(3.0) < adapted(6.0));
        assert_eq!((smooth(3.0), smooth(0.0)), (0.0, 1.0));
        assert!(faint(0.0) == 0.0 && faint(3.2) == 1.0 && faint(7.0) == 0.0);
    }

    #[test]
    fn noise_is_told_from_texture() {
        let of = |t: i32, grain: bool| {
            small(192, 128, &|x, y| scene(x + 2 * t, y) / 2 + 60 + if grain { noise(x, y, 10 + t) % 48 } else { 0 })
        };
        let est = |grain| predict(&of(1, grain), &of(0, grain), None, None);
        assert_eq!(est(false).noise, 0.0);
        assert!(est(true).noise > 0.5, "{}", est(true).noise);
    }
}
