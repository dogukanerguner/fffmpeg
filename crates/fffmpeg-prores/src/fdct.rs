//! The transform of the encoder, for eight blocks at a time: number `i` of every vector
//! belongs to block `i`.
use crate::simd;

/// `sqrt(2) cos(k pi / 16)` in 14 bits.
const C: [i32; 8] = [23170, 22725, 21407, 19266, 16384, 12873, 8867, 4520];

type Lanes = [i16; 8];

/// Eight transforms of eight values.
#[inline(always)]
fn pass<const SHIFT: i32>(s: &[Lanes; 8]) -> [Lanes; 8] {
    let mut out = [[0; 8]; 8];
    let [x0, x1, x2, x3, x4, x5, x6, x7] = &mut out;
    let round = 1 << (SHIFT - 1);
    for i in 0..8 {
        let a = |k: usize| i32::from(s[k][i]) + i32::from(s[7 - k][i]);
        let b = |k: usize| i32::from(s[k][i]) - i32::from(s[7 - k][i]);
        let (a0, a1, a2, a3) = (a(0), a(1), a(2), a(3));
        let (b0, b1, b2, b3) = (b(0), b(1), b(2), b(3));
        let done = |v: i32| ((v + round) >> SHIFT) as i16;
        let (outer, inner) = (a0 + a3, a1 + a2);
        x0[i] = done((outer + inner) * C[4]);
        x4[i] = done((outer - inner) * C[4]);
        let (outer, inner) = (a0 - a3, a1 - a2);
        x2[i] = done(outer * C[2] + inner * C[6]);
        x6[i] = done(outer * C[6] - inner * C[2]);
        x1[i] = done(b0 * C[1] + b1 * C[3] + b2 * C[5] + b3 * C[7]);
        x3[i] = done(b0 * C[3] - b1 * C[7] - b2 * C[1] - b3 * C[5]);
        x5[i] = done(b0 * C[5] - b1 * C[1] + b2 * C[7] + b3 * C[3]);
        x7[i] = done(b0 * C[7] - b1 * C[5] + b2 * C[3] - b3 * C[1]);
    }
    out
}

/// Transform eight blocks of ten-bit samples. `rows[b * 8 + y]` is row `y` of block `b`, less
/// the middle value. The coefficients come in eighths, as the decoder calculates with them,
/// at `v * 8 + u`.
#[inline(always)]
pub fn eight_blocks(rows: &[Lanes; 64]) -> [Lanes; 64] {
    let mut mid = [[0; 8]; 64];
    for y in 0..8 {
        let mut m = std::array::from_fn(|b| rows[b * 8 + y]);
        simd::transpose(&mut m);
        let t = pass::<13>(&m);
        for u in 0..8 {
            mid[u * 8 + y] = t[u];
        }
    }
    let mut out = [[0; 8]; 64];
    for u in 0..8 {
        let t = pass::<16>(&mid.as_chunks::<8>().0[u]);
        for v in 0..8 {
            out[v * 8 + u] = t[v];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_to_the_formula() {
        let mut x = 7u32;
        let mut random = || {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (x >> 16 & 1023) as i16 - 512
        };
        for round in 0..50 {
            let rows: [Lanes; 64] = std::array::from_fn(|_| {
                std::array::from_fn(|_| match round {
                    0 => -512,
                    1 => 511,
                    _ => random(),
                })
            });
            let out = eight_blocks(&rows);
            for (b, (v, u)) in (0..8).flat_map(|b| (0..64).map(move |i| (b, (i / 8, i % 8)))) {
                let cos = |x: usize, u: usize| {
                    let c = if u == 0 { 0.5f64.sqrt() } else { 1.0 };
                    c * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()
                };
                // samples have twice the range that the coefficients refer to
                let exact: f64 =
                    (0..64).map(|i| f64::from(rows[b * 8 + i / 8][i % 8]) * cos(i / 8, v) * cos(i % 8, u)).sum::<f64>();
                let got = f64::from(out[v * 8 + u][b]);
                assert!((got - exact).abs() < 1.5, "{round} {v} {u}: {got} {exact}");
            }
        }
    }
}
