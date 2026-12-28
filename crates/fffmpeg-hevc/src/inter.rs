//! Motion compensation (H.265 clause 8.5.3.3).
use crate::pic::{Mv, Pixel};

const LUMA: [[i32; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];
const CHROMA: [[i32; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// A prediction block of up to 64x64 with 14 bits of precision.
pub type Block = [i16; 64 * 64];

/// A plane to predict from.
#[derive(Clone, Copy)]
pub struct Plane<'a, P> {
    pub data: &'a [P],
    pub w: usize,
    pub h: usize,
}

/// Fetch a block of samples for `mv` into `out` (rows of 64). `frac` bits of the vector are
/// the fraction: 2 for luma, 3 for chroma.
pub fn fetch<P: Pixel>(
    src: Plane<P>,
    x: i32,
    y: i32,
    (w, h): (usize, usize),
    mv: Mv,
    frac: u32,
    bit_depth: u32,
    out: &mut Block,
) {
    let taps = if frac == 2 { 8usize } else { 4 };
    let lead = taps as i32 / 2 - 1;
    let mask = (1 << frac) - 1;
    let (fx, fy) = ((mv.x as i32 & mask) as usize, (mv.y as i32 & mask) as usize);
    let (x0, y0) = (x + (mv.x as i32 >> frac) - lead, y + (mv.y as i32 >> frac) - lead);
    // the samples around the block, repeated beyond the picture
    let (ew, eh) = (w + taps, h + taps);
    let mut area = [0i16; 72 * 72];
    let (mw, mh) = (src.w as i32 - 1, src.h as i32 - 1);
    for j in 0..eh {
        let row = (y0 + j as i32).clamp(0, mh) as usize * src.w;
        let line = &src.data[row..row + src.w];
        let to = &mut area[j * 72..j * 72 + ew];
        if x0 >= 0 && x0 + ew as i32 <= src.w as i32 {
            for (t, s) in to.iter_mut().zip(&line[x0 as usize..]) {
                *t = s.get() as i16;
            }
        } else {
            for (i, t) in to.iter_mut().enumerate() {
                *t = line[(x0 + i as i32).clamp(0, mw) as usize].get() as i16;
            }
        }
    }
    let filter = |f: usize| -> &[i32] {
        if frac == 2 {
            &LUMA[f]
        } else {
            &CHROMA[f]
        }
    };
    let (shift1, shift3) = (bit_depth - 8, 14 - bit_depth);
    let lead = lead as usize;
    if fx == 0 && fy == 0 {
        for j in 0..h {
            for i in 0..w {
                out[j * 64 + i] = area[(j + lead) * 72 + i + lead] << shift3;
            }
        }
        return;
    }
    if fy == 0 {
        let f = filter(fx);
        for j in 0..h {
            for i in 0..w {
                let s = &area[(j + lead) * 72 + i..][..taps];
                out[j * 64 + i] = (s.iter().zip(f).map(|(s, f)| *s as i32 * f).sum::<i32>() >> shift1) as i16;
            }
        }
        return;
    }
    if fx == 0 {
        let f = filter(fy);
        for j in 0..h {
            for i in 0..w {
                let sum: i32 = (0..taps).map(|k| area[(j + k) * 72 + i + lead] as i32 * f[k]).sum();
                out[j * 64 + i] = (sum >> shift1) as i16;
            }
        }
        return;
    }
    let mut mid = [0i16; 72 * 72];
    let f = filter(fx);
    for j in 0..h + taps - 1 {
        for i in 0..w {
            let s = &area[j * 72 + i..][..taps];
            mid[j * 72 + i] = (s.iter().zip(f).map(|(s, f)| *s as i32 * f).sum::<i32>() >> shift1) as i16;
        }
    }
    let f = filter(fy);
    for j in 0..h {
        for i in 0..w {
            let sum: i32 = (0..taps).map(|k| mid[(j + k) * 72 + i] as i32 * f[k]).sum();
            out[j * 64 + i] = (sum >> 6) as i16;
        }
    }
}

/// Explicit weights of a prediction: log2 of the denominator, then (weight, offset) by list.
#[derive(Clone, Copy, Debug)]
pub struct Weighting {
    pub shift: u32,
    pub by_list: [(i32, i32); 2],
}

/// Combine one or two fetched blocks into samples.
pub fn store<P: Pixel>(
    dst: &mut [P],
    stride: usize,
    (w, h): (usize, usize),
    a: &Block,
    b: Option<&Block>,
    weights: Option<Weighting>,
    bit_depth: u32,
) {
    let max = (1 << bit_depth) - 1;
    let shift = 14 - bit_depth;
    for y in 0..h {
        let row = &mut dst[y * stride..y * stride + w];
        let a = &a[y * 64..y * 64 + w];
        match (b, weights) {
            (None, None) => {
                let round = if shift > 0 { 1 << (shift - 1) } else { 0 };
                for (d, a) in row.iter_mut().zip(a) {
                    *d = P::new(((*a as i32 + round) >> shift).clamp(0, max));
                }
            }
            (Some(b), None) => {
                for ((d, a), b) in row.iter_mut().zip(a).zip(&b[y * 64..]) {
                    *d = P::new(((*a as i32 + *b as i32 + (1 << shift)) >> (shift + 1)).clamp(0, max));
                }
            }
            (None, Some(g)) => {
                let log2 = g.shift + shift;
                let (w0, o0) = g.by_list[0];
                let round = if log2 >= 1 { 1 << (log2 - 1) } else { 0 };
                for (d, a) in row.iter_mut().zip(a) {
                    *d = P::new((((*a as i32 * w0 + round) >> log2) + o0).clamp(0, max));
                }
            }
            (Some(b), Some(g)) => {
                let log2 = g.shift + shift;
                let [(w0, o0), (w1, o1)] = g.by_list;
                for ((d, a), b) in row.iter_mut().zip(a).zip(&b[y * 64..]) {
                    let v = (*a as i32 * w0 + *b as i32 * w1 + ((o0 + o1 + 1) << log2)) >> (log2 + 1);
                    *d = P::new(v.clamp(0, max));
                }
            }
        }
    }
}
