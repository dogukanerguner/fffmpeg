//! The inverse DCT: integer weights in two passes, with the rounding of the one in
//! `fffmpeg-jpeg`, so that pictures come out as ffmpeg's do.
//!
//! Blocks are stored transposed (`column * 8 + row`); a pass works on eight lanes at a time.

/// `cos(k * pi / 16) * sqrt(2)` with 14 bits; the fourth is one below 2^14.
const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;

/// Whether a row with a DC coefficient only is that times eight. The weight being one short of
/// 2^14, this differs in the last bit from the full sum. Measured on the pictures of ffmpeg: its
/// portable transform does so, the one it takes on AArch64 does not. Ours goes with the processor,
/// too, so that the pictures are the same on each.
const DC_ROWS: bool = !cfg!(target_arch = "aarch64");

type Lanes = [i32; 8];

#[inline(always)]
fn dot(x: [&Lanes; 4], w: [i32; 4]) -> Lanes {
    std::array::from_fn(|j| {
        let a = x[0][j].wrapping_mul(w[0]).wrapping_add(x[1][j].wrapping_mul(w[1]));
        a.wrapping_add(x[2][j].wrapping_mul(w[2]).wrapping_add(x[3][j].wrapping_mul(w[3])))
    })
}

/// One pass over the first index. (Damaged streams can hold any coefficient: the sums wrap.)
#[inline(always)]
fn pass(m: &[Lanes; 8], bias: i32, shift: i32) -> [Lanes; 8] {
    let even = [&m[0], &m[2], &m[4], &m[6]];
    let odd = [&m[1], &m[3], &m[5], &m[7]];
    let e = [
        dot(even, [W4, W2, W4, W6]),
        dot(even, [W4, W6, -W4, -W2]),
        dot(even, [W4, -W6, -W4, W2]),
        dot(even, [W4, -W2, W4, -W6]),
    ];
    let o = [
        dot(odd, [W1, W3, W5, W7]),
        dot(odd, [W3, -W7, -W1, -W5]),
        dot(odd, [W5, -W1, W7, W3]),
        dot(odd, [W7, -W5, W3, -W1]),
    ];
    let mut r = [[0; 8]; 8];
    for k in 0..4 {
        for j in 0..8 {
            let a = e[k][j].wrapping_add(bias);
            r[k][j] = a.wrapping_add(o[k][j]) >> shift;
            r[7 - k][j] = a.wrapping_sub(o[k][j]) >> shift;
        }
    }
    r
}

/// The residual of one block, by rows.
#[inline(always)]
pub(crate) fn idct(block: &[i16; 64]) -> [[i16; 8]; 8] {
    transform(block, DC_ROWS)
}

#[inline(always)]
fn transform(block: &[i16; 64], dc_rows: bool) -> [[i16; 8]; 8] {
    let m: [Lanes; 8] = std::array::from_fn(|u| std::array::from_fn(|v| i32::from(block[u * 8 + v])));
    let mut a = pass(&m, 1 << (ROW_SHIFT - 1), ROW_SHIFT);
    if dc_rows {
        let rest: Lanes = std::array::from_fn(|v| m[1..].iter().fold(0, |s, u| s | u[v]));
        for row in &mut a {
            for v in 0..8 {
                row[v] = if rest[v] == 0 { m[0][v] << 3 } else { row[v] };
            }
        }
    }
    let t: [Lanes; 8] = std::array::from_fn(|v| std::array::from_fn(|x| i32::from(a[x][v] as i16)));
    // the rounding term goes in with the first coefficient, in whole units of it
    let r = pass(&t, W4 * ((1 << (COL_SHIFT - 1)) / W4), COL_SHIFT);
    std::array::from_fn(|y| std::array::from_fn(|x| r[y][x] as i16))
}

/// `out = residual`, limited to samples.
#[inline(always)]
pub(crate) fn put(res: &[[i16; 8]; 8], out: &mut [u8], stride: usize) {
    for (row, r) in out.chunks_mut(stride).zip(res) {
        for (o, &r) in row[..8].iter_mut().zip(r) {
            *o = r.clamp(0, 255) as u8;
        }
    }
}

/// `out += residual`, limited to samples.
#[inline(always)]
pub(crate) fn add(res: &[[i16; 8]; 8], out: &mut [u8], stride: usize) {
    for (row, r) in out.chunks_mut(stride).zip(res) {
        for (o, &r) in row[..8].iter_mut().zip(r) {
            *o = (i16::from(*o).saturating_add(r)).clamp(0, 255) as u8;
        }
    }
}

/// `cos((2 i + 1) k pi / 16) / 2`, the first row times `sqrt(1/2)`: the even rows with
/// their first four columns and the odd ones, which the symmetry leaves.
const FORWARD: [[f32; 4]; 8] = [
    [0.353_553_4, 0.353_553_4, 0.353_553_4, 0.353_553_4],
    [0.490_392_64, 0.415_734_8, 0.277_785_12, 0.097_545_16],
    [0.461_939_77, 0.191_341_72, -0.191_341_72, -0.461_939_77],
    [0.415_734_8, -0.097_545_16, -0.490_392_64, -0.277_785_12],
    [0.353_553_4, -0.353_553_4, -0.353_553_4, 0.353_553_4],
    [0.277_785_12, -0.490_392_64, 0.097_545_16, 0.415_734_8],
    [0.191_341_72, -0.461_939_77, 0.461_939_77, -0.191_341_72],
    [0.097_545_16, -0.277_785_12, 0.415_734_8, -0.490_392_64],
];

#[inline(always)]
fn forward_pass(m: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut sum = [[0f32; 8]; 4];
    let mut dif = [[0f32; 8]; 4];
    for i in 0..4 {
        for j in 0..8 {
            sum[i][j] = m[i][j] + m[7 - i][j];
            dif[i][j] = m[i][j] - m[7 - i][j];
        }
    }
    std::array::from_fn(|k| {
        let (from, w) = (if k % 2 == 0 { &sum } else { &dif }, &FORWARD[k]);
        std::array::from_fn(|j| (from[0][j] * w[0] + from[1][j] * w[1]) + (from[2][j] * w[2] + from[3][j] * w[3]))
    })
}

/// The forward DCT of a block given by rows, stored by columns as everywhere here.
#[inline(always)]
pub(crate) fn fdct(rows: &[[i16; 8]; 8]) -> [f32; 64] {
    let m: [[f32; 8]; 8] = std::array::from_fn(|y| std::array::from_fn(|x| f32::from(rows[y][x])));
    let a = forward_pass(&m);
    let t: [[f32; 8]; 8] = std::array::from_fn(|x| std::array::from_fn(|v| a[v][x]));
    let r = forward_pass(&t);
    std::array::from_fn(|i| r[i >> 3][i & 7])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(seed: u32) -> [[i16; 8]; 8] {
        let mut s = seed;
        std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 23) as i16 - 256
            })
        })
    }

    #[test]
    fn rows_with_a_dc_coefficient_only() {
        // the rows (`v`) 0 and 3 have one coefficient, row 5 has two
        let mut block = [0; 64];
        (block[0], block[3], block[5], block[8 + 5]) = (1031, -260, 77, 40);
        let (a, b) = (transform(&block, true), transform(&block, false));
        assert!(a.iter().flatten().zip(b.iter().flatten()).all(|(a, b)| (a - b).abs() <= 1));
        // 2047 * 8 is 16376, the full sum gives 16375
        let m: [Lanes; 8] = std::array::from_fn(|u| if u == 0 { [2047; 8] } else { [0; 8] });
        assert_eq!(pass(&m, 1 << (ROW_SHIFT - 1), ROW_SHIFT)[0][0], 16375);
        // where no row is alone there is no difference
        let full: [i16; 64] = std::array::from_fn(|i| (i as i16 * 37 % 101) - 50);
        assert_eq!(transform(&full, true), transform(&full, false));
    }

    #[test]
    fn the_transforms_are_the_dct() {
        use std::f64::consts::PI;
        for seed in 0..50 {
            let x = samples(seed);
            let c = fdct(&x);
            for (u, v) in (0..8).flat_map(|u| (0..8).map(move |v| (u, v))) {
                let half = |k: usize| if k == 0 { 0.5f64.sqrt() } else { 1.0 };
                let mut sum = 0.0;
                for (j, row) in x.iter().enumerate() {
                    for (i, &s) in row.iter().enumerate() {
                        sum += f64::from(s)
                            * ((2 * i + 1) as f64 * u as f64 * PI / 16.0).cos()
                            * ((2 * j + 1) as f64 * v as f64 * PI / 16.0).cos();
                    }
                }
                let exact = sum * half(u) * half(v) / 4.0;
                assert!((f64::from(c[u * 8 + v]) - exact).abs() < 0.01, "{u},{v}: {} {exact}", c[u * 8 + v]);
            }
            let block: [i16; 64] = std::array::from_fn(|i| c[i].round() as i16);
            let back = idct(&block);
            for (a, b) in x.iter().flatten().zip(back.iter().flatten()) {
                assert!((a - b).abs() <= 2, "{a} {b}");
            }
        }
    }
}
