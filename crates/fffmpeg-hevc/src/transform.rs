//! Scaled coefficients to residual samples (H.265 clause 8.6.4).

/// Values of the transform matrix by angle, in steps of 1/64 of a half turn.
const COS: [i32; 33] = [
    64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64, 61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18,
    13, 9, 4, 0,
];

/// `transMatrix`: 32 basis functions of 32 samples. That of size n uses every 32/n-th row.
pub static DCT: [[i8; 32]; 32] = {
    let mut m = [[0i8; 32]; 32];
    let mut k = 0;
    while k < 32 {
        let mut n = 0;
        while n < 32 {
            let a = k * (2 * n + 1) % 128;
            let a = if a > 64 { 128 - a } else { a };
            m[k][n] = if a > 32 { -COS[64 - a] } else { COS[a] } as i8;
            n += 1;
        }
        k += 1;
    }
    m
};

const DST: [[i32; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

fn pass(size: usize, basis: impl Fn(usize, usize) -> i32, src: &[i32], dst: &mut [i32], shift: u32, limit: usize) {
    // one output row per input column: two passes transpose twice
    let round = 1 << (shift - 1);
    for c in 0..size {
        for n in 0..size {
            let mut sum = 0;
            for k in 0..limit {
                sum += basis(k, n) * src[k * size + c];
            }
            dst[c * size + n] = (sum + round) >> shift;
        }
    }
}

/// Inverse transform of a block of `1 << log2` samples a side, in place. `last`: no
/// coefficient lies in a row or a column from this one on.
pub fn inverse(c: &mut [i32], log2: u32, dst: bool, bit_depth: u32, last: usize) {
    let n = 1usize << log2;
    let mut tmp = [0i32; 1024];
    if dst {
        pass(4, |k, i| DST[k][i], c, &mut tmp, 7, 4);
        clip(&mut tmp[..16]);
        pass(4, |k, i| DST[k][i], &tmp, c, 20 - bit_depth, 4);
        return;
    }
    let step = 32 >> log2;
    let basis = |k: usize, i: usize| DCT[k * step][i] as i32;
    pass(n, basis, c, &mut tmp, 7, last);
    clip(&mut tmp[..n * n]);
    pass(n, basis, &tmp, c, 20 - bit_depth, last);
}

fn clip(v: &mut [i32]) {
    v.iter_mut().for_each(|v| *v = (*v).clamp(-32768, 32767));
}

/// `transform_skip_flag`
pub fn skip(c: &mut [i32], log2: u32, bit_depth: u32) {
    let shift = 20 - bit_depth;
    for v in c.iter_mut() {
        *v = ((*v << (5 + log2)) + (1 << (shift - 1))) >> shift;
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
        // a flat block
        let mut c = vec![0; 64];
        c[0] = 512;
        inverse(&mut c, 3, false, 8, 1);
        assert_eq!(c, vec![4; 64]);
    }
}
