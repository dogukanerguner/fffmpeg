//! The inverse DCT of Xvid, which ffmpeg takes for the streams that name it: the fast transform of
//! Intel's application note AP-922. Its rounding terms were measured on the pictures of ffmpeg.
//!
//! Blocks are stored transposed (`column * 8 + row`), as for the other transform.

/// `cos(k * pi / 16) * sqrt(2)` with 14 bits, for the rows 0 and 4; the pairs 1 and 7, 2 and 6, 3
/// and 5 have it times `cos(row * pi / 16) * sqrt(2)`, which the second pass then need not do.
/// By weight, then by row.
const WEIGHTS: [[i32; 8]; 7] = {
    let rows = [
        [22725, 21407, 19266, 16384, 12873, 8867, 4520],
        [31521, 29692, 26722, 22725, 17855, 12299, 6270],
        [29692, 27969, 25172, 21407, 16819, 11585, 5906],
        [26722, 25172, 22654, 19266, 15137, 10426, 5315],
    ];
    let which = [0, 1, 2, 3, 0, 3, 2, 1];
    let mut t = [[0; 8]; 7];
    let mut i = 0;
    while i < 56 {
        t[i / 8][i % 8] = rows[which[i % 8]][i / 8];
        i += 1;
    }
    t
};
/// (the one of the first row has the rounding of the second pass in it)
const BIAS: [i32; 8] = [65536, 3597, 2260, 1203, 0, 120, 512, 512];
const ROW_SHIFT: i32 = 11;
const COLUMN_SHIFT: i32 = 6;

/// Tangents of 1, 2 and 3 sixteenths of pi, and half the root of 2, in parts of 2^16 and 2^15.
const T1: i32 = 13036;
const T2: i32 = 27146;
const T3: i32 = 43790;
const HALF_ROOT: i32 = 23170;

type Lanes = [i32; 8];

/// (Damaged streams can hold any coefficient: the sums wrap.)
#[inline(always)]
fn rows(m: &[Lanes; 8]) -> [Lanes; 8] {
    let mut out = [[0; 8]; 8];
    for r in 0..8 {
        let at = |k: usize, w: usize| m[k][r].wrapping_mul(WEIGHTS[w - 1][r]);
        let (a, b) = (at(0, 4).wrapping_add(BIAS[r]), at(4, 4));
        let (c, d) = (at(2, 2).wrapping_add(at(6, 6)), at(2, 6).wrapping_sub(at(6, 2)));
        let (p, q) = (a.wrapping_add(b), a.wrapping_sub(b));
        let even = [p.wrapping_add(c), q.wrapping_add(d), q.wrapping_sub(d), p.wrapping_sub(c)];
        let odd = [
            at(1, 1).wrapping_add(at(3, 3)).wrapping_add(at(5, 5)).wrapping_add(at(7, 7)),
            at(1, 3).wrapping_sub(at(3, 7)).wrapping_sub(at(5, 1)).wrapping_sub(at(7, 5)),
            at(1, 5).wrapping_sub(at(3, 1)).wrapping_add(at(5, 7)).wrapping_add(at(7, 3)),
            at(1, 7).wrapping_sub(at(3, 5)).wrapping_add(at(5, 3)).wrapping_sub(at(7, 1)),
        ];
        for x in 0..4 {
            out[x][r] = i32::from((even[x].wrapping_add(odd[x]) >> ROW_SHIFT) as i16);
            out[7 - x][r] = i32::from((even[x].wrapping_sub(odd[x]) >> ROW_SHIFT) as i16);
        }
    }
    out
}

#[inline(always)]
fn columns(m: &[Lanes; 8]) -> [Lanes; 8] {
    let mut out = [[0; 8]; 8];
    for x in 0..8 {
        let v = |r: usize| m[r][x];
        let times = |v: i32, t: i32| (v * t) >> 16;
        let (a, b) = (times(v(7), T1) + v(1), times(v(1), T1) - v(7));
        let (c, d) = (times(v(5), T3) + v(3), times(v(3), T3) - v(5));
        let turned = |v: i32| 2 * (v.wrapping_mul(HALF_ROOT) >> 16);
        let odd = [a + c, turned(a - c + b + d), turned(a - c - b - d), b - d];
        let (p, q) = (v(0) + v(4), v(0) - v(4));
        let (e, f) = (times(v(6), T2) + v(2), times(v(2), T2) - v(6));
        let even = [p + e, q + f, q - f, p - e];
        for r in 0..4 {
            out[r][x] = (even[r] + odd[r]) >> COLUMN_SHIFT;
            out[7 - r][x] = (even[r] - odd[r]) >> COLUMN_SHIFT;
        }
    }
    out
}

/// Transform a block and store it (`ADD`: add it to what is there), limited to samples. `places`
/// are the places of all coefficients, or-ed.
#[inline(always)]
pub(super) fn reconstruct<const ADD: bool>(block: &[i16; 64], places: u32, out: &mut [u8], stride: usize) {
    if places == 0 {
        return dc_only::<ADD>(i32::from(block[0]), out, stride);
    }
    let mut m = [[0; 8]; 8];
    for (m, b) in m.iter_mut().zip(block.chunks_exact(8)) {
        for (m, b) in m.iter_mut().zip(b) {
            *m = i32::from(*b);
        }
    }
    let a = rows(&m);
    let mut t = [[0; 8]; 8];
    for r in 0..8 {
        for x in 0..8 {
            t[r][x] = a[x][r];
        }
    }
    for (line, r) in out.chunks_mut(stride).zip(&columns(&t)) {
        for (o, r) in line[..8].iter_mut().zip(r) {
            *o = (if ADD { i32::from(*o) + r } else { *r }).clamp(0, 255) as u8;
        }
    }
}

/// The rounding of the rows without coefficients shows in some lines.
const DC_LINES: [i32; 8] = [2, 0, 0, -1, -1, 0, 0, 0];

#[inline(always)]
fn dc_only<const ADD: bool>(dc: i32, out: &mut [u8], stride: usize) {
    let row = i32::from((dc.wrapping_mul(WEIGHTS[3][0]).wrapping_add(BIAS[0]) >> ROW_SHIFT) as i16);
    for (line, more) in out.chunks_mut(stride).zip(DC_LINES) {
        let v = (row + more) >> COLUMN_SHIFT;
        for o in &mut line[..8] {
            *o = (if ADD { i32::from(*o) + v } else { v }).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_alone_is_the_whole_transform() {
        for dc in -2048..2048i16 {
            let mut block = [0; 64];
            block[0] = dc;
            let (mut a, mut b) = ([100; 64], [100; 64]);
            reconstruct::<true>(&block, 0, &mut a, 8);
            reconstruct::<true>(&block, 1, &mut b, 8);
            assert_eq!(a, b, "{dc}");
        }
    }

    /// Any coefficients at all are taken without a panic, and small ones give the DCT.
    #[test]
    fn it_is_the_dct() {
        let mut s = 1u32;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut out = [0u8; 64];
        for _ in 0..2000 {
            reconstruct::<true>(&std::array::from_fn(|_| (next() >> 16) as i16), 63, &mut out, 8);
        }
        let cos = |k: usize, x: usize| {
            let c = (std::f64::consts::PI * (2 * x + 1) as f64 * k as f64 / 16.0).cos();
            if k == 0 {
                c / 2f64.sqrt()
            } else {
                c
            }
        };
        for _ in 0..200 {
            let mut block: [i16; 64] = std::array::from_fn(|_| (next() % 21) as i16 - 10);
            block[0] = 1024;
            reconstruct::<false>(&block, 63, &mut out, 8);
            for y in 0..8 {
                for x in 0..8 {
                    let sum: f64 = (0..64).map(|i| f64::from(block[i]) * cos(i / 8, x) * cos(i % 8, y)).sum();
                    assert!((sum / 4.0 - f64::from(out[y * 8 + x])).abs() < 0.7);
                }
            }
        }
    }
}
