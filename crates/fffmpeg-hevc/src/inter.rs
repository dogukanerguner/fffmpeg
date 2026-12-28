//! Motion compensation (H.265 clause 8.5.3.3).
//!
//! The kernels are plain loops over groups of 8 or 16 samples, which the compiler turns into
//! vector code; on x86-64 they are compiled a second time for AVX2 and picked at run time.
use crate::pic::{Mv, Pixel};
#[cfg(target_arch = "x86_64")]
use crate::x86::Shape;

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
    /// One pass with AVX2; false: not done.
    ///
    /// # Safety
    /// The processor has AVX2.
    #[cfg(target_arch = "x86_64")]
    unsafe fn avx2<const N: usize>(src: &[Self], s: Shape, f: &[i16; N], shift: u32, out: &mut [i16]) -> bool;
}

impl Sample for u8 {
    const NARROW: bool = true;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx2<const N: usize>(src: &[u8], s: Shape, f: &[i16; N], _shift: u32, out: &mut [i16]) -> bool {
        // SAFETY: by contract.
        unsafe { crate::x86::filter_8(src, s, f, out) }
    }
    #[inline(always)]
    fn value(self) -> i16 {
        self as i16
    }
}

impl Sample for u16 {
    const NARROW: bool = false;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx2<const N: usize>(src: &[u16], s: Shape, f: &[i16; N], shift: u32, out: &mut [i16]) -> bool {
        // SAFETY: AVX2 by contract; samples have 10 bits at most, and the types the same layout.
        unsafe {
            let src = std::slice::from_raw_parts(src.as_ptr().cast::<i16>(), src.len());
            crate::x86::filter_16(src, s, f, shift, out)
        }
    }
    #[inline(always)]
    fn value(self) -> i16 {
        self as i16
    }
}

impl Sample for i16 {
    const NARROW: bool = false;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx2<const N: usize>(src: &[i16], s: Shape, f: &[i16; N], shift: u32, out: &mut [i16]) -> bool {
        // SAFETY: by contract.
        unsafe { crate::x86::filter_16(src, s, f, shift, out) }
    }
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
    #[cfg(target_arch = "x86_64")]
    {
        let shape = Shape { w: size.0, h: size.1, stride, step };
        // SAFETY: called when the processor has AVX2.
        if std::arch::is_x86_feature_detected!("avx2") && unsafe { S::avx2(src, shape, f, shift, out) } {
            return;
        }
    }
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
}
