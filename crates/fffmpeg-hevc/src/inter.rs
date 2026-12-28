//! Motion compensation (H.265 clause 8.5.3.3).
//!
//! The kernels are plain loops over groups of 8 or 16 samples, which the compiler turns into
//! vector code; on x86-64 they are compiled a second time for AVX2 and picked at run time.
use crate::pic::{Mv, Pixel};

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
const ROW: usize = 64;
/// Rows of a prediction block.
const ROWS: usize = 64;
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
                    o[i] = (sum[i] >> shift) as i16;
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

/// The rows of a plane of height `h` that `fetch` takes in: the first, and the one behind.
#[inline]
pub fn rows(y: i32, size: usize, mv: Mv, chroma: bool, h: usize) -> (usize, usize) {
    let (taps, frac) = if chroma { (4, 3) } else { (8, 2) };
    let first = y + (mv.y as i32 >> frac) - (taps / 2 - 1);
    let last = h as i32 - 1;
    (first.clamp(0, last) as usize, (first + size as i32 + taps - 1).clamp(0, last) as usize + 1)
}

/// Fetch a block of samples for `mv` into `out` (rows of 64; more columns than asked for may
/// be written). The vector has 2 fractional bits for luma, 3 for chroma.
#[allow(clippy::too_many_arguments)]
pub fn fetch<P: Pixel>(
    src: Plane<P>,
    x: i32,
    y: i32,
    size: (usize, usize),
    mv: Mv,
    chroma: bool,
    bit_depth: u32,
    out: &mut Block,
) {
    let (taps, frac) = if chroma { (4usize, 3) } else { (8, 2) };
    let lead = taps as i32 / 2 - 1;
    let mask = (1 << frac) - 1;
    let part = ((mv.x as i32 & mask) as usize, (mv.y as i32 & mask) as usize);
    let (x0, y0) = (x + (mv.x as i32 >> frac) - lead, y + (mv.y as i32 >> frac) - lead);
    // samples needed, and the columns that are read
    let (ew, eh) = (size.0 + taps, size.1 + taps);
    let wide = size.0.next_multiple_of(16) + taps;
    let inside = x0 >= 0 && y0 >= 0 && x0 as usize + ew <= src.w && y0 as usize + eh <= src.h;
    let from = if inside { (y0 as usize - src.first) * src.w + x0 as usize } else { 0 };
    if inside && from + (eh - 1) * src.w + wide <= src.data.len() {
        return P::interpolate(&src.data[from..], src.w, size, part, chroma, bit_depth, out);
    }
    let mut area = [P::default(); AREA * 72];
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
    P::interpolate(&area, AREA, size, part, chroma, bit_depth, out)
}

/// Explicit weights of a prediction: log2 of the denominator, then (weight, offset) by list.
#[derive(Clone, Copy, Debug)]
pub struct Weighting {
    pub shift: u32,
    pub by_list: [(i32, i32); 2],
}

/// Write a row of up to 8 samples.
#[inline(always)]
fn put<P: Pixel>(d: &mut [P], v: &[P; 8]) {
    match d.len() {
        8 => d.copy_from_slice(v),
        4 => d.copy_from_slice(&v[..4]),
        2 => d.copy_from_slice(&v[..2]),
        _ => {
            for (d, v) in d.iter_mut().zip(v) {
                *d = *v;
            }
        }
    }
}

/// Combine one or two fetched blocks into samples.
#[inline(always)]
pub fn combine<P: Pixel>(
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
        let a = a[y * ROW..][..ROW].chunks_exact(8);
        let mut v = [P::default(); 8];
        match (b, weights) {
            (None, None) => {
                let round = 1i16 << (shift - 1);
                for (d, a) in row.chunks_mut(8).zip(a) {
                    for i in 0..8 {
                        v[i] = P::narrow((a[i].wrapping_add(round) >> shift).max(0).min(max));
                    }
                    put(d, &v);
                }
            }
            (Some(b), None) => {
                // (a sum that saturates is beyond the largest sample anyway)
                let round = 1i16 << shift;
                let b = b[y * ROW..][..ROW].chunks_exact(8);
                for ((d, a), b) in row.chunks_mut(8).zip(a).zip(b) {
                    for i in 0..8 {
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
                for (d, a) in row.chunks_mut(8).zip(a) {
                    for i in 0..8 {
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
                let b = b[y * ROW..][..ROW].chunks_exact(8);
                for ((d, a), b) in row.chunks_mut(8).zip(a).zip(b) {
                    for i in 0..8 {
                        let s = (a[i] as i32 * w0 + b[i] as i32 * w1 + round) >> (log2 + 1);
                        v[i] = P::narrow(s.max(0).min(max as i32) as i16);
                    }
                    put(d, &v);
                }
            }
        }
    }
}
