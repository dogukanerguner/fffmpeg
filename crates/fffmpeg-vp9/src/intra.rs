//! Prediction from the samples above and to the left (section 8.5.1).
use crate::block::*;
use crate::pixel::Pixel;

/// The neighbours of a transform block: `above[0]` is the corner, `above[1..=2 * n]` the row above.
pub struct Edges<P> {
    pub above: [P; 65],
    pub left: [P; 32],
}

impl<P: Pixel> Default for Edges<P> {
    fn default() -> Self {
        Edges { above: [P::default(); 65], left: [P::default(); 32] }
    }
}

/// Predicts a block of `4 << tx` squared samples.
///
/// # Safety
/// `dst` points to as many rows and columns, rows being `stride` apart, that are the caller's alone.
pub unsafe fn predict<P: Pixel>(
    mode: u8,
    tx: usize,
    e: &Edges<P>,
    have: (bool, bool),
    dst: *mut P,
    stride: usize,
    depth: u8,
) {
    // SAFETY: by the caller.
    unsafe {
        match tx {
            0 => sized::<P, 4>(mode, e, have, dst, stride, depth),
            1 => sized::<P, 8>(mode, e, have, dst, stride, depth),
            2 => sized::<P, 16>(mode, e, have, dst, stride, depth),
            _ => sized::<P, 32>(mode, e, have, dst, stride, depth),
        }
    }
}

#[inline(always)]
fn avg2<P: Pixel>(a: P, b: P) -> P {
    P::new((a.int() + b.int() + 1) >> 1)
}
#[inline(always)]
fn avg3<P: Pixel>(a: P, b: P, c: P) -> P {
    P::new((a.int() + 2 * b.int() + c.int() + 2) >> 2)
}

#[inline(always)]
unsafe fn sized<P: Pixel, const N: usize>(
    mode: u8,
    e: &Edges<P>,
    (have_left, have_above): (bool, bool),
    dst: *mut P,
    stride: usize,
    depth: u8,
) {
    // SAFETY: by the caller of `predict`; the rows do not overlap.
    let row = |y: usize| unsafe { &mut *dst.add(y * stride).cast::<[P; N]>() };
    let corner = e.above[0];
    let above: &[P] = &e.above[1..];
    let left = &e.left;
    match mode {
        V_PRED => {
            for y in 0..N {
                row(y).copy_from_slice(&above[..N]);
            }
        }
        H_PRED => {
            for y in 0..N {
                row(y).fill(left[y]);
            }
        }
        TM_PRED => {
            let max = (1 << depth) - 1;
            for y in 0..N {
                let d = left[y].int() - corner.int();
                for (p, a) in row(y).iter_mut().zip(above) {
                    *p = P::clip(a.int() + d, max);
                }
            }
        }
        D207_PRED => {
            // the samples along the edge, two for each row down
            let mut v = [P::default(); 96];
            for i in 0..N {
                let (b, c) = (left[(i + 1).min(N - 1)], left[(i + 2).min(N - 1)]);
                v[2 * i] = avg2(left[i], b);
                v[2 * i + 1] = avg3(left[i], b, c);
            }
            v[2 * N - 2..3 * N].fill(left[N - 1]);
            for y in 0..N {
                row(y).copy_from_slice(&v[2 * y..][..N]);
            }
        }
        D45_PRED => {
            let mut v = [above[2 * N - 1]; 64];
            for i in 0..2 * N - 2 {
                v[i] = avg3(above[i], above[i + 1], above[i + 2]);
            }
            for y in 0..N {
                row(y).copy_from_slice(&v[y..][..N]);
            }
        }
        D63_PRED => {
            let mut v = [[P::default(); 48]; 2];
            for i in 0..N + N / 2 {
                v[0][i] = avg2(above[i], above[i + 1]);
                v[1][i] = avg3(above[i], above[i + 1], above[i + 2]);
            }
            for y in 0..N {
                row(y).copy_from_slice(&v[y & 1][y / 2..][..N]);
            }
        }
        D117_PRED | D135_PRED | D153_PRED => {
            // the edge from the bottom of the left column over the corner to the right
            let mut edge = [P::default(); 65];
            for i in 0..N {
                edge[N - 1 - i] = left[i];
            }
            edge[N..=2 * N].copy_from_slice(&e.above[..=N]);
            match mode {
                D135_PRED => {
                    let mut v = [P::default(); 64];
                    for i in 0..2 * N - 1 {
                        v[i] = avg3(edge[i], edge[i + 1], edge[i + 2]);
                    }
                    for y in 0..N {
                        row(y).copy_from_slice(&v[N - 1 - y..][..N]);
                    }
                }
                D117_PRED => {
                    // even rows, odd rows; each pair further down moves one to the right
                    let mut v = [[P::default(); 48]; 2];
                    let h = N / 2;
                    for j in 0..N {
                        v[0][h + j] = avg2(edge[N + j], edge[N + j + 1]);
                        v[1][h + j] = avg3(edge[N + j - 1], edge[N + j], edge[N + j + 1]);
                    }
                    for i in 2..N {
                        // the first column of row i
                        v[i & 1][h - i / 2] = avg3(edge[N - i], edge[N - i + 1], edge[N - i + 2]);
                    }
                    for y in 0..N {
                        row(y).copy_from_slice(&v[y & 1][h - y / 2..][..N]);
                    }
                }
                _ => {
                    // two samples for each row up
                    let mut v = [P::default(); 96];
                    let last = 2 * (N - 1);
                    for i in 0..N {
                        // row i starts at last - 2 * i
                        v[last - 2 * i] = avg2(edge[N - 1 - i], edge[N - i]);
                        v[last - 2 * i + 1] = avg3(edge[N - 1 - i], edge[N - i], edge[N - i + 1]);
                    }
                    for j in 2..N {
                        v[last + j] = avg3(edge[N + j - 2], edge[N + j - 1], edge[N + j]);
                    }
                    for y in 0..N {
                        row(y).copy_from_slice(&v[last - 2 * y..][..N]);
                    }
                }
            }
        }
        _ => {
            let sum = |s: &[P]| s[..N].iter().map(|v| v.int()).sum::<i32>();
            let n = N as i32;
            let v = match (have_left, have_above) {
                (true, true) => (sum(left) + sum(above) + n) / (2 * n),
                (true, false) => (sum(left) + n / 2) / n,
                (false, true) => (sum(above) + n / 2) / n,
                _ => 1 << (depth - 1),
            };
            for y in 0..N {
                row(y).fill(P::new(v));
            }
        }
    }
}
