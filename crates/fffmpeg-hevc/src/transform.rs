//! Scaled coefficients to residual samples (H.265 clause 8.6.4), added to the prediction.
use crate::pic::Pixel;

/// Values of the transform matrix by angle, in steps of 1/64 of a half turn.
const COS: [i32; 33] = [
    64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64, 61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18,
    13, 9, 4, 0,
];

/// `transMatrix`: 32 basis functions of 32 samples. That of size n uses every 32/n-th row.
static DCT: [[i16; 32]; 32] = {
    let mut m = [[0i16; 32]; 32];
    let mut k = 0;
    while k < 32 {
        let mut n = 0;
        while n < 32 {
            let a = k * (2 * n + 1) % 128;
            let a = if a > 64 { 128 - a } else { a };
            m[k][n] = if a > 32 { -COS[64 - a] } else { COS[a] } as i16;
            n += 1;
        }
        k += 1;
    }
    m
};

/// What to do with a block of coefficients.
#[derive(Clone, Copy, Debug)]
pub struct Residual {
    pub log2: u32,
    pub kind: Transform,
    /// No coefficient lies in a row or a column from this one on.
    pub reach: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    Dct,
    Dst,
    Skip,
    /// Lossless: the values are the residual.
    None,
}

type Lanes<const L: usize> = [i32; L];

/// `Σ x[(2j + 1) · step] · m[(2j + 1) · 32 / n][k]`: the odd half of a transform of n.
#[inline(always)]
fn odd<const L: usize>(x: &[[i16; L]; 32], n: usize, last: usize, k: usize) -> Lanes<L> {
    let mut sum = [0i32; L];
    // rows of `x` are those of the whole transform, in which this one takes every step-th
    let mut row = n;
    let step = 2 * n;
    while row < last {
        let c = DCT[row][k];
        let x = &x[row];
        for i in 0..L {
            sum[i] += x[i] as i32 * c as i32;
        }
        row += step;
    }
    sum
}

/// Inverse transform of `L` columns of `size` rows, which are rows `0, 32/size, ...` of the
/// matrix for 32: `x[r * 32 / size]` holds row r. `last` counts in rows of `x`.
#[inline(always)]
fn columns<const L: usize>(x: &[[i16; L]; 32], size: usize, last: usize, out: &mut [Lanes<L>; 32]) {
    // the transform of two: rows 0 and 16
    for i in 0..L {
        let (a, b) = (x[0][i] as i32 * 64, x[16][i] as i32 * 64);
        (out[0][i], out[1][i]) = (a + b, a - b);
    }
    // each step doubles it with the odd rows in between
    let mut n = 2;
    while n < size {
        let unit = 16 / n;
        for k in 0..n {
            let o = odd(x, unit, last, k);
            // out[k] is the even half; the mirrored one is not written yet
            for i in 0..L {
                let e = out[k][i];
                out[k][i] = e + o[i];
                out[2 * n - 1 - k][i] = e - o[i];
            }
        }
        n *= 2;
    }
}

/// One pass: transform the columns of `src` before `cols`, and write them as rows.
#[inline(always)]
fn pass<const L: usize>(src: &[i16; 1024], n: usize, cols: usize, reach: usize, shift: u32, dst: &mut [i16; 1024]) {
    let step = 32 / n;
    let round = 1 << (shift - 1);
    let last = (reach - 1) * step + 1;
    let mut c = 0;
    while c < cols {
        let mut x = [[0i16; L]; 32];
        for r in 0..reach {
            x[r * step].copy_from_slice(&src[r * n + c..][..L]);
        }
        let mut out = [[0i32; L]; 32];
        columns::<L>(&x, n, last, &mut out);
        let mut rows = [[0i16; L]; 32];
        for r in 0..n {
            for i in 0..L {
                rows[r][i] = ((out[r][i] + round) >> shift).max(-32768).min(32767) as i16;
            }
        }
        // turn it round in squares
        for r in (0..n).step_by(L) {
            for l in 0..L {
                let to = &mut dst[(c + l) * n + r..][..L];
                for i in 0..L {
                    to[i] = rows[r + i][l];
                }
            }
        }
        c += L;
    }
}

const DST: [[i32; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

#[inline(always)]
fn dst_pass(src: &[i16; 16], shift: u32) -> [i16; 16] {
    let mut out = [0i16; 16];
    for c in 0..4 {
        for n in 0..4 {
            let sum: i32 = (0..4).map(|k| DST[k][n] * src[k * 4 + c] as i32).sum();
            out[c * 4 + n] = ((sum + (1 << (shift - 1))) >> shift).clamp(-32768, 32767) as i16;
        }
    }
    out
}

/// Add rows of `n` residual samples to the prediction.
#[inline(always)]
fn add<P: Pixel, const L: usize>(dst: &mut [P], stride: usize, r: &[i16; 1024], n: usize, max: i16) {
    for y in 0..n {
        let (d, r) = (&mut dst[y * stride..][..n], &r[y * n..][..n]);
        for (d, r) in d.chunks_exact_mut(L).zip(r.chunks_exact(L)) {
            for i in 0..L {
                d[i] = P::narrow(d[i].wide().saturating_add(r[i]).max(0).min(max));
            }
        }
    }
}

/// Transform the coefficients of a block (rows of `1 << log2`) and add them.
#[inline(always)]
pub fn add_residual<P: Pixel>(dst: &mut [P], stride: usize, c: &mut [i16; 1024], r: Residual, bit_depth: u32) {
    let n = 1usize << r.log2;
    let max = ((1 << bit_depth) - 1) as i16;
    let shift = 20 - bit_depth;
    let mut tmp = [0i16; 1024];
    match r.kind {
        Transform::None => {}
        Transform::Skip => {
            for v in c[..n * n].iter_mut() {
                *v = (((*v as i32) << (5 + r.log2)) + (1 << (shift - 1)) >> shift).clamp(-32768, 32767) as i16;
            }
        }
        Transform::Dst => {
            let mut b = [0i16; 16];
            b.copy_from_slice(&c[..16]);
            c[..16].copy_from_slice(&dst_pass(&dst_pass(&b, 7), shift));
        }
        Transform::Dct if r.reach == 1 => {
            let v = (c[0] as i32 * 64 + 64) >> 7;
            c[..n * n].fill(((v * 64 + (1 << (shift - 1))) >> shift) as i16);
        }
        Transform::Dct if n == 4 => {
            pass::<4>(c, n, r.reach, r.reach, 7, &mut tmp);
            pass::<4>(&tmp, n, n, r.reach, shift, c);
        }
        Transform::Dct => {
            pass::<8>(c, n, r.reach, r.reach, 7, &mut tmp);
            pass::<8>(&tmp, n, n, r.reach, shift, c);
        }
    }
    if n == 4 {
        add::<P, 4>(dst, stride, c, n, max)
    } else {
        add::<P, 8>(dst, stride, c, n, max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix() {
        assert_eq!(DCT[0], [64; 32]);
        assert_eq!(DCT[1][..8], [90, 90, 88, 85, 82, 78, 73, 67]);
        assert_eq!(DCT[8][..8], [83, 36, -36, -83, -83, -36, 36, 83]);
        assert_eq!(DCT[16][..4], [64, -64, -64, 64]);
        assert_eq!(DCT[31][..4], [4, -13, 22, -31]);
    }

    /// The formula of the standard, without any shortcut.
    fn plain(c: &[i16], n: usize, bit_depth: u32) -> Vec<i32> {
        let m = |k: usize, i: usize| DCT[k * 32 / n][i] as i32;
        let mut t = vec![0; n * n];
        for x in 0..n {
            for y in 0..n {
                let s: i32 = (0..n).map(|k| m(k, y) * c[k * n + x] as i32).sum();
                t[y * n + x] = ((s + 64) >> 7).clamp(-32768, 32767);
            }
        }
        let shift = 20 - bit_depth;
        let mut out = vec![0; n * n];
        for y in 0..n {
            for x in 0..n {
                let s: i32 = (0..n).map(|k| m(k, x) * t[y * n + k]).sum();
                out[y * n + x] = (s + (1 << (shift - 1))) >> shift;
            }
        }
        out
    }

    #[test]
    fn transforms_are_those_of_the_standard() {
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..400 {
            let log2 = 2 + round % 4;
            let n = 1usize << log2;
            let reach = 1 + random() as usize % n;
            let mut c = [0i16; 1024];
            for y in 0..reach {
                for x in 0..reach {
                    let big = random() % 7 == 0;
                    c[y * n + x] = (random() as i16) >> if big { 0 } else { 6 };
                }
            }
            let want: Vec<i32> = plain(&c, n, 10).iter().map(|r| (512 + r).clamp(0, 1023)).collect();
            let mut d = vec![512u16; n * n];
            let r = Residual { log2, kind: Transform::Dct, reach };
            <u16 as crate::simd::Kernels>::add_residual(&mut d, n, &mut c, r, 10);
            assert_eq!(d.iter().map(|v| *v as i32).collect::<Vec<_>>(), want, "{n}x{n}, reach {reach}");
        }
    }
}
