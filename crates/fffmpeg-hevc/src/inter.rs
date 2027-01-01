//! Motion compensation (H.265 clause 8.5.3.3).
//!
//! The kernels here are plain loops over groups of 8 or 16 samples, which the compiler turns
//! into vector code. Processors with AVX2 or SSE4.1 use those of `x86::mc` instead.
use crate::pic::Pixel;

const LUMA: [[i16; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];
const CHROMA: [[i16; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// Distance of the rows of a [`Block`].
pub const ROW: usize = 64;
/// Rows of a prediction block.
pub const ROWS: usize = 64;
/// A prediction block of up to 64x64 with 14 bits of precision, and behind it room for the
/// rows between two passes: 64 and those the filter takes in around them.
pub type Block = [i16; ROW * (ROWS + 72)];
pub const NO_BLOCK: Block = [0; ROW * (ROWS + 72)];
/// Side of the scratch area for blocks that reach over the edge of the picture: 64 samples,
/// the taps, and what whole vectors read on top.
const AREA: usize = 96;

/// A plane to predict from: `data` holds its rows from `first` on, at least all of [`rows`].
#[derive(Clone, Copy)]
pub struct Plane<'a, P> {
    pub data: &'a [P],
    pub first: usize,
    pub w: usize,
    pub h: usize,
}

/// What a filter pass reads: samples, or the result of the pass before.
pub trait Sample: Copy {
    /// Sums of products with these samples fit 16 bits.
    const NARROW: bool;
    fn value(self) -> i16;
}

impl Sample for u8 {
    const NARROW: bool = true;
    #[inline(always)]
    fn value(self) -> i16 {
        self as i16
    }
}

impl Sample for u16 {
    const NARROW: bool = false;
    #[inline(always)]
    fn value(self) -> i16 {
        self as i16
    }
}

impl Sample for i16 {
    const NARROW: bool = false;
    #[inline(always)]
    fn value(self) -> i16 {
        self
    }
}

/// One pass of a filter over a block, `L` columns at a time: `step` is the distance of the
/// samples it takes in. Writes whole groups of `L` columns.
#[inline(always)]
fn pass_by<S: Sample, const N: usize, const L: usize>(
    src: &[S],
    stride: usize,
    step: usize,
    (w, h): (usize, usize),
    f: &[i16; N],
    shift: u32,
    out: &mut [i16],
) {
    for y in 0..h {
        let s = &src[y * stride..];
        let o = &mut out[y * ROW..][..ROW];
        for (x, o) in (0..w).step_by(L).zip(o.chunks_exact_mut(L)) {
            // (one check for all taps)
            let s = &s[x..x + (N - 1) * step + L];
            if S::NARROW {
                let mut sum = [0i16; L];
                for k in 0..N {
                    let t = &s[k * step..k * step + L];
                    for i in 0..L {
                        sum[i] = sum[i].wrapping_add(t[i].value().wrapping_mul(f[k]));
                    }
                }
                o.copy_from_slice(&sum);
            } else {
                let mut sum = [0i32; L];
                for k in 0..N {
                    let t = &s[k * step..k * step + L];
                    for i in 0..L {
                        sum[i] += t[i].value() as i32 * f[k] as i32;
                    }
                }
                for i in 0..L {
                    // (extreme samples can go a little beyond 16 bits; they are clipped later)
                    o[i] = (sum[i] >> shift).max(i16::MIN as i32).min(i16::MAX as i32) as i16;
                }
            }
        }
    }
}

#[inline(always)]
fn pass<S: Sample, const N: usize>(
    src: &[S],
    stride: usize,
    step: usize,
    size: (usize, usize),
    f: &[i16; N],
    shift: u32,
    out: &mut [i16],
) {
    if size.0 % 16 == 0 {
        pass_by::<S, N, 16>(src, stride, step, size, f, shift, out)
    } else {
        pass_by::<S, N, 8>(src, stride, step, size, f, shift, out)
    }
}

/// Interpolate: `src` begins `N / 2 - 1` samples left of and above the block.
#[inline(always)]
fn interpolate<P: Pixel + Sample, const N: usize>(
    src: &[P],
    stride: usize,
    size: (usize, usize),
    (fx, fy): (Option<&[i16; N]>, Option<&[i16; N]>),
    bit_depth: u32,
    out: &mut Block,
) {
    let lead = N / 2 - 1;
    let shift = bit_depth - 8;
    match (fx, fy) {
        (None, None) => {
            let up = 14 - bit_depth;
            for y in 0..size.1 {
                let s = &src[(y + lead) * stride + lead..];
                let o = &mut out[y * ROW..][..ROW];
                for (o, s) in o.chunks_exact_mut(8).zip(s.chunks_exact(8)).take(size.0.div_ceil(8)) {
                    for i in 0..8 {
                        o[i] = s[i].value() << up;
                    }
                }
            }
        }
        (Some(f), None) => pass(&src[lead * stride..], stride, 1, size, f, shift, out),
        (None, Some(f)) => pass(&src[lead..], stride, stride, size, f, shift, out),
        (Some(fx), Some(fy)) => {
            let (out, mid) = out.split_at_mut(ROW * ROWS);
            pass(src, stride, 1, (size.0, size.1 + N - 1), fx, shift, mid);
            pass(&mid[..], ROW, ROW, size, fy, 6, out);
        }
    }
}

#[inline(always)]
pub fn interpolate_any<P: Pixel + Sample>(
    src: &[P],
    stride: usize,
    size: (usize, usize),
    (fx, fy): (usize, usize),
    chroma: bool,
    bit_depth: u32,
    out: &mut Block,
) {
    if chroma {
        let f = (CHROMA.get(fx).filter(|_| fx > 0), CHROMA.get(fy).filter(|_| fy > 0));
        interpolate::<P, 4>(src, stride, size, f, bit_depth, out)
    } else {
        let f = (LUMA.get(fx).filter(|_| fx > 0), LUMA.get(fy).filter(|_| fy > 0));
        interpolate::<P, 8>(src, stride, size, f, bit_depth, out)
    }
}

/// A vector across and down, in quarters of a luma or eighths of a chroma sample.
pub type Vector = (i32, i32);

/// The rows of a plane of height `h` that `fetch` takes in: the first, and the one behind.
#[inline]
pub fn rows(y: i32, size: usize, mv: Vector, chroma: bool, h: usize) -> (usize, usize) {
    let (taps, frac) = if chroma { (4, 3) } else { (8, 2) };
    let first = y + (mv.1 >> frac) - (taps / 2 - 1);
    let last = h as i32 - 1;
    (first.clamp(0, last) as usize, (first + size as i32 + taps - 1).clamp(0, last) as usize + 1)
}

/// The size of a block, and how far apart the rows of its source are.
#[derive(Clone, Copy)]
pub struct Shape {
    pub w: usize,
    pub h: usize,
    pub stride: usize,
}

/// What to do with a prediction.
pub enum Target<'a, P> {
    /// Keep it, with 14 bits.
    Block(&'a mut Block),
    /// Into the picture (samples and distance of the rows), with another prediction if any.
    Picture(&'a mut [P], usize, Option<&'a Block>),
}

/// Buffers for [`fetch`].
pub struct Spare<'a, P> {
    /// For blocks that reach over the edge of the picture.
    pub area: &'a mut Area<P>,
    pub block: &'a mut Block,
}

pub type Area<P> = [P; AREA * 72];

/// Where in a plane of `w` samples to a row, `rows` of which are there, the filter of `TAPS`
/// begins to read for a block; nothing if it would read beside them.
#[inline(always)]
pub fn locate<const TAPS: usize, const FRAC: u32>(
    (x, y): (usize, usize),
    size: (usize, usize),
    mv: Vector,
    (w, rows): (usize, usize),
) -> Option<std::ops::Range<usize>> {
    let lead = TAPS as i32 / 2 - 1;
    // (what is before the first sample becomes a large number)
    let x0 = (x as i32 + (mv.0 >> FRAC) - lead) as u32 as usize;
    let y0 = (y as i32 + (mv.1 >> FRAC) - lead) as u32 as usize;
    if x0 + size.0 + TAPS > w || y0 + size.1 + TAPS > rows {
        return None;
    }
    let from = y0 * w + x0;
    let end = from + (size.1 + TAPS - 1) * w + size.0.next_multiple_of(16) + 8;
    (end <= rows * w).then_some(from..end)
}

/// [`fetch`] for a block that [`locate`] has found.
#[inline(always)]
pub fn fetch_inside<P: Pixel, const TAPS: usize, const FRAC: u32>(
    src: &[P],
    stride: usize,
    size: (usize, usize),
    mv: Vector,
    bit_depth: u32,
    spare: &mut Block,
    target: Target<P>,
) {
    let mask = (1 << FRAC) - 1;
    let part = ((mv.0 & mask) as usize, (mv.1 & mask) as usize);
    predict(src, Shape { w: size.0, h: size.1, stride }, part, TAPS == 4, bit_depth, spare, target)
}

/// Predict a block of samples with `mv`. The vector has 2 fractional bits for luma, 3 for chroma.
#[allow(clippy::too_many_arguments)]
pub fn fetch<P: Pixel>(
    src: Plane<P>,
    x: i32,
    y: i32,
    size: (usize, usize),
    mv: Vector,
    chroma: bool,
    bit_depth: u32,
    spare: Spare<P>,
    target: Target<P>,
) {
    let (taps, frac) = if chroma { (4usize, 3) } else { (8, 2) };
    let lead = taps as i32 / 2 - 1;
    let mask = (1 << frac) - 1;
    let part = ((mv.0 & mask) as usize, (mv.1 & mask) as usize);
    let (x0, y0) = (x + (mv.0 >> frac) - lead, y + (mv.1 >> frac) - lead);
    // samples needed, and the columns that are read
    let (ew, eh) = (size.0 + taps, size.1 + taps);
    let wide = size.0.next_multiple_of(16) + 8;
    let inside = x0 >= 0 && y0 >= 0 && x0 as usize + ew <= src.w && y0 as usize + eh <= src.h;
    let from = if inside { (y0 as usize - src.first) * src.w + x0 as usize } else { 0 };
    let shape = |stride| Shape { w: size.0, h: size.1, stride };
    if inside && from + (eh - 1) * src.w + wide <= src.data.len() {
        return predict(&src.data[from..], shape(src.w), part, chroma, bit_depth, spare.block, target);
    }
    let area = spare.area;
    let (mw, mh) = (src.w as i32 - 1, src.h as i32 - 1);
    for (j, to) in area.chunks_exact_mut(AREA).take(eh).enumerate() {
        let row = ((y0 + j as i32).clamp(0, mh) as usize - src.first) * src.w;
        let line = &src.data[row..row + src.w];
        // the first sample, the row, the last sample
        let left = (-x0).clamp(0, ew as i32) as usize;
        let right = (x0 + ew as i32 - 1 - mw).clamp(0, ew as i32) as usize;
        to[..left].fill(line[0]);
        if left + right < ew {
            let a = (x0 + left as i32) as usize;
            to[left..ew - right].copy_from_slice(&line[a..a + ew - left - right]);
        }
        to[ew - right..ew].fill(line[mw as usize]);
    }
    predict(&area[..], shape(AREA), part, chroma, bit_depth, spare.block, target)
}

/// Interpolate for the fractional position `part`; `src` begins as many samples to the left
/// and above as the filters take in.
#[inline]
pub fn predict<P: Pixel>(
    src: &[P],
    s: Shape,
    part: (usize, usize),
    chroma: bool,
    bit_depth: u32,
    spare: &mut Block,
    target: Target<P>,
) {
    let lead = if chroma { 1 } else { 3 };
    let target = match target {
        Target::Picture(dst, stride, None) if part == (0, 0) => {
            let rows = src[lead * s.stride + lead..].chunks(s.stride);
            let rows = dst.chunks_mut(stride).zip(rows).take(s.h);
            // (copies of a fixed size need no call)
            #[inline(always)]
            fn copy<'a, P: Pixel, const W: usize>(rows: impl Iterator<Item = (&'a mut [P], &'a [P])>) {
                for (d, s) in rows {
                    *d.first_chunk_mut::<W>().expect("a row") = *s.first_chunk::<W>().expect("a row");
                }
            }
            match s.w {
                4 => copy::<P, 4>(rows),
                8 => copy::<P, 8>(rows),
                16 => copy::<P, 16>(rows),
                32 => copy::<P, 32>(rows),
                w => rows.for_each(|(d, s)| d[..w].copy_from_slice(&s[..w])),
            }
            return;
        }
        t => t,
    };
    let four = (CHROMA.get(part.0).filter(|_| part.0 > 0), CHROMA.get(part.1).filter(|_| part.1 > 0));
    let eight = (LUMA.get(part.0).filter(|_| part.0 > 0), LUMA.get(part.1).filter(|_| part.1 > 0));
    #[cfg(target_arch = "aarch64")]
    {
        let _ = spare;
        if chroma {
            crate::arm::mc::predict::<P, 4>(src, s, four, bit_depth, target)
        } else {
            crate::arm::mc::predict::<P, 8>(src, s, eight, bit_depth, target)
        }
    }
    #[cfg(target_arch = "x86_64")]
    let target = {
        let left = if chroma {
            crate::x86::mc::predict::<P, 4>(src, s, four, bit_depth, target)
        } else {
            crate::x86::mc::predict::<P, 8>(src, s, eight, bit_depth, target)
        };
        match left {
            Some(t) => t,
            None => return,
        }
    };
    #[cfg(not(target_arch = "aarch64"))]
    {
        let size = (s.w, s.h);
        match target {
            Target::Block(b) => P::interpolate(src, s.stride, size, part, chroma, bit_depth, b),
            Target::Picture(dst, stride, other) => {
                P::interpolate(src, s.stride, size, part, chroma, bit_depth, spare);
                P::combine(dst, stride, size, (spare, other), None, bit_depth)
            }
        }
    }
}

/// Explicit weights of a prediction: log2 of the denominator, then (weight, offset) by list.
#[derive(Clone, Copy, Debug)]
pub struct Weighting {
    pub shift: u32,
    pub by_list: [(i32, i32); 2],
}

/// Write a row of up to `L` samples.
#[inline(always)]
fn put<P: Pixel, const L: usize>(d: &mut [P], v: &[P; L]) {
    match d.len() {
        n if n == L => d.copy_from_slice(v),
        4 => d.copy_from_slice(&v[..4]),
        2 => d.copy_from_slice(&v[..2]),
        _ => {
            for (d, v) in d.iter_mut().zip(v) {
                *d = *v;
            }
        }
    }
}

/// `combine`, `L` samples at a time.
#[inline(always)]
fn combine_by<P: Pixel, const L: usize>(
    dst: &mut [P],
    stride: usize,
    (w, h): (usize, usize),
    (a, b): (&Block, Option<&Block>),
    weights: Option<Weighting>,
    bit_depth: u32,
) {
    let max = ((1 << bit_depth) - 1) as i16;
    let shift = 14 - bit_depth;
    for y in 0..h {
        let row = &mut dst[y * stride..y * stride + w];
        let a = a[y * ROW..][..ROW].chunks_exact(L);
        let mut v = [P::default(); L];
        match (b, weights) {
            (None, None) => {
                let round = 1i16 << (shift - 1);
                for (d, a) in row.chunks_mut(L).zip(a) {
                    for i in 0..L {
                        v[i] = P::narrow((a[i].wrapping_add(round) >> shift).max(0).min(max));
                    }
                    put(d, &v);
                }
            }
            (Some(b), None) => {
                // (a sum that saturates is beyond the largest sample anyway)
                let round = 1i16 << shift;
                let b = b[y * ROW..][..ROW].chunks_exact(L);
                for ((d, a), b) in row.chunks_mut(L).zip(a).zip(b) {
                    for i in 0..L {
                        let s = a[i].saturating_add(b[i]).saturating_add(round) >> (shift + 1);
                        v[i] = P::narrow(s.max(0).min(max));
                    }
                    put(d, &v);
                }
            }
            (None, Some(g)) => {
                let log2 = g.shift + shift;
                let (w0, o0) = g.by_list[0];
                let round = 1 << (log2 - 1);
                for (d, a) in row.chunks_mut(L).zip(a) {
                    for i in 0..L {
                        let s = ((a[i] as i32 * w0 + round) >> log2) + o0;
                        v[i] = P::narrow(s.max(0).min(max as i32) as i16);
                    }
                    put(d, &v);
                }
            }
            (Some(b), Some(g)) => {
                let log2 = g.shift + shift;
                let [(w0, o0), (w1, o1)] = g.by_list;
                let round = (o0 + o1 + 1) << log2;
                let b = b[y * ROW..][..ROW].chunks_exact(L);
                for ((d, a), b) in row.chunks_mut(L).zip(a).zip(b) {
                    for i in 0..L {
                        let s = (a[i] as i32 * w0 + b[i] as i32 * w1 + round) >> (log2 + 1);
                        v[i] = P::narrow(s.max(0).min(max as i32) as i16);
                    }
                    put(d, &v);
                }
            }
        }
    }
}

/// Combine one or two fetched blocks into samples.
#[inline(always)]
pub fn combine<P: Pixel>(
    dst: &mut [P],
    stride: usize,
    size: (usize, usize),
    blocks: (&Block, Option<&Block>),
    weights: Option<Weighting>,
    bit_depth: u32,
) {
    if size.0 % 16 == 0 {
        combine_by::<P, 16>(dst, stride, size, blocks, weights, bit_depth)
    } else {
        combine_by::<P, 8>(dst, stride, size, blocks, weights, bit_depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pic::Mv;

    /// `pass`, which may use special instructions, against the formula.
    fn compare<S: Sample, const N: usize>(make: impl Fn(u32) -> S, f: &[i16; N], shift: u32) {
        let mut seed = 1u32;
        let src: Vec<S> = (0..160 * 80)
            .map(|i| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                // extremes and noise
                make(if i / 160 % 3 == 0 { (seed >> 16 & 1) * 0xffff } else { seed >> 16 })
            })
            .collect();
        for (w, h) in [(2, 8), (4, 4), (8, 8), (12, 16), (16, 5), (24, 32), (32, 24), (48, 64), (64, 71)] {
            for step in [1, 160] {
                let mut out = vec![0i16; ROW * 72];
                pass(&src, 160, step, (w, h), f, shift, &mut out);
                for y in 0..h {
                    for x in 0..w {
                        let v: i32 = (0..N).map(|k| src[y * 160 + x + k * step].value() as i32 * f[k] as i32).sum();
                        let v = (v >> shift).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                        assert_eq!(out[y * ROW + x], v, "{w}x{h} step {step} at {x},{y}");
                    }
                }
            }
        }
    }

    #[test]
    fn filter_passes_follow_the_formula() {
        for f in &LUMA[1..] {
            compare(|v| v as u8, f, 0);
            compare(|v| (v & 1023) as u16, f, 2);
            // (what the first pass can give)
            compare(|v| (v as i32 % 32768 - 10000) as i16, f, 6);
        }
        for f in &CHROMA[1..] {
            compare(|v| v as u8, f, 0);
            compare(|v| (v & 1023) as u16, f, 2);
            compare(|v| (v as i32 % 32768 - 10000) as i16, f, 6);
        }
    }

    /// `fetch` with all its ways out against the formulas of clauses 8.5.3.3.3 and 8.5.3.3.4.
    fn predictions<P: Pixel>(depth: u32) {
        let (w, h) = (160usize, 96usize);
        let mut seed = 3u32;
        let mut any = move |n: usize| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) as usize % n
        };
        let max = (1i32 << depth) - 1;
        // noise, and stripes of extremes
        let samples: Vec<i32> = (0..w * h)
            .map(|i| if i / w % 16 < 5 { any(2) as i32 * max } else { any(max as usize + 1) as i32 })
            .collect();
        let data: Vec<P> = samples.iter().map(|v| P::new(*v)).collect();
        let formula = |x: i32, y: i32, mv: Mv, chroma: bool| -> i32 {
            let sample =
                |x: i32, y: i32| samples[y.clamp(0, h as i32 - 1) as usize * w + x.clamp(0, w as i32 - 1) as usize];
            let (n, bits) = if chroma { (4, 3) } else { (8, 2) };
            let taps = |v: i16| -> Vec<i32> {
                let part = (v as i32 & ((1 << bits) - 1)) as usize;
                let f: &[i16] = if chroma { &CHROMA[part] } else { &LUMA[part] };
                if part == 0 {
                    return (0..n).map(|i| if i == n / 2 - 1 { 64 } else { 0 }).collect();
                }
                f.iter().map(|v| *v as i32).collect()
            };
            let (fx, fy) = (taps(mv.x), taps(mv.y));
            let at = |v: i16, i: i32| (v as i32 >> bits) + i + 1 - n as i32 / 2;
            let row = |j: i32| -> i32 {
                (0..n).map(|i| fx[i] * sample(x + at(mv.x, i as i32), y + at(mv.y, j))).sum::<i32>()
            };
            let (whole_x, whole_y) = (mv.x & ((1 << bits) - 1) == 0, mv.y & ((1 << bits) - 1) == 0);
            match (whole_x, whole_y) {
                (true, true) => sample(x + at(mv.x, n as i32 / 2 - 1), y + at(mv.y, n as i32 / 2 - 1)) << (14 - depth),
                (_, true) => row(n as i32 / 2 - 1) >> (depth - 8),
                (true, _) => (0..n).map(|j| fy[j] * (row(j as i32) / 64)).sum::<i32>() >> (depth - 8),
                _ => (0..n).map(|j| fy[j] * (row(j as i32) >> (depth - 8))).sum::<i32>() >> 6,
            }
        };
        let (mut a, mut b, mut block) = (NO_BLOCK, NO_BLOCK, NO_BLOCK);
        let mut area: Box<Area<P>> = vec![P::default(); AREA * 72].try_into().unwrap_or_else(|_| unreachable!());
        let plane = Plane { data: &data, first: 0, w, h };
        let sizes = [2, 4, 6, 8, 12, 16, 24, 32, 48, 64];
        for round in 0..1500 {
            let chroma = any(2) == 0;
            let size = loop {
                let size = (sizes[any(10)], sizes[any(10)]);
                if chroma || size.0 % 4 == 0 && size.1 % 4 == 0 {
                    break size;
                }
            };
            let (x, y) = (any((w - size.0) / 2 + 1) as i32 * 2, any((h - size.1) / 2 + 1) as i32 * 2);
            let mut mv = || {
                let mut one = |whole: bool| if whole { any(9) as i16 * 8 - 32 } else { any(161) as i16 - 80 };
                Mv { x: one(round % 3 == 0), y: one(round % 5 == 0) }
            };
            let (ma, mb) = (mv(), mv());
            let mut run = |mv: Mv, target: Target<P>| {
                let spare = Spare { area: &mut area, block: &mut block };
                fetch(plane, x, y, size, (mv.x as i32, mv.y as i32), chroma, depth, spare, target);
            };
            run(ma, Target::Block(&mut a));
            run(mb, Target::Block(&mut b));
            let (mut one, mut two) = (vec![P::default(); w * size.1], vec![P::default(); w * size.1]);
            run(ma, Target::Picture(&mut one, w, None));
            run(mb, Target::Picture(&mut two, w, Some(&a)));
            for j in 0..size.1 {
                for i in 0..w {
                    let (one, two) = (one[j * w + i].get(), two[j * w + i].get());
                    if i >= size.0 {
                        assert_eq!((one, two), (0, 0), "round {round}: written beside the block");
                        continue;
                    }
                    let va = formula(x + i as i32, y + j as i32, ma, chroma);
                    let vb = formula(x + i as i32, y + j as i32, mb, chroma);
                    let what = format!("round {round}: {size:?} at {i},{j}, {ma:?} {mb:?}, chroma {chroma}");
                    assert_eq!((a[j * ROW + i] as i32, b[j * ROW + i] as i32), (va, vb), "{what}");
                    let shift = 14 - depth;
                    assert_eq!(one, ((va + (1 << shift >> 1)) >> shift).clamp(0, max), "{what}");
                    assert_eq!(two, ((va + vb + (1 << shift)) >> (shift + 1)).clamp(0, max), "{what}");
                }
            }
        }
    }

    #[test]
    fn predictions_follow_the_formula() {
        predictions::<u8>(8);
        predictions::<u16>(8);
        predictions::<u16>(10);
        predictions::<u16>(12);
        #[cfg(target_arch = "aarch64")]
        {
            crate::arm::mc::NO_DOT.store(true, std::sync::atomic::Ordering::Relaxed);
            predictions::<u8>(8);
            crate::arm::mc::NO_DOT.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(target_arch = "x86_64")]
        {
            // (whichever kernels another test gets meanwhile, their results are the same)
            use crate::x86::mc::AT_MOST;
            for tier in [2, 1, 3] {
                AT_MOST.store(tier, std::sync::atomic::Ordering::Relaxed);
                predictions::<u8>(8);
                predictions::<u16>(10);
                predictions::<u16>(12);
            }
        }
    }
}
