//! The inverse transform.
//!
//! RDD 36 leaves its arithmetic open (annex A only limits the error). This one gives the
//! samples ffmpeg gives. Its rounding was found by decoding made-up blocks with ffmpeg and
//! solving for the constants: both passes multiply with `sqrt(2) cos(k pi / 16)` as integers,
//! the first (over the rows) leaves one bit of fraction less than the coefficients have.
use crate::simd;

/// How samples of a depth are calculated.
pub struct Depth {
    /// `sqrt(2) cos(k pi / 16)`, scaled.
    pub c: [i32; 8],
    /// Shift of the first pass, and of the second with what is added before.
    pub first: i32,
    pub second: i32,
    pub round: i32,
    pub middle: i32,
    pub most: i32,
}

pub static BITS_10: Depth = Depth {
    c: [23170, 22725, 21407, 19265, 16384, 12873, 8867, 4520],
    first: 15,
    second: 18,
    round: 1 << 17,
    middle: 512,
    most: 1019,
};

pub static BITS_12: Depth = Depth {
    c: [46341, 45451, 42813, 38531, 32767, 25746, 17734, 9041],
    first: 16,
    second: 17,
    round: 57342,
    middle: 2048,
    most: 4091,
};

/// The smallest sample; four codes at each end belong to the synchronisation.
pub const LEAST: i32 = 4;

/// Eight numbers, one of each of eight lines.
type Lanes = [i32; 8];

#[inline(always)]
fn zip(a: Lanes, b: Lanes, f: impl Fn(i32, i32) -> i32) -> Lanes {
    let mut out = [0; 8];
    for i in 0..8 {
        out[i] = f(a[i], b[i]);
    }
    out
}

#[inline(always)]
fn sum4(a: [Lanes; 4], c: [i32; 4]) -> Lanes {
    let mut out = [0; 8];
    for i in 0..8 {
        out[i] = a[0][i]
            .wrapping_mul(c[0])
            .wrapping_add(a[1][i].wrapping_mul(c[1]))
            .wrapping_add(a[2][i].wrapping_mul(c[2]))
            .wrapping_add(a[3][i].wrapping_mul(c[3]));
    }
    out
}

/// Eight transforms side by side; `a[k]` are the coefficients of frequency `k`.
#[inline(always)]
fn pass(a: &[[i16; 8]; 8], c: &[i32; 8], round: i32) -> [Lanes; 8] {
    let w: [Lanes; 8] = std::array::from_fn(|k| a[k].map(i32::from));
    let add = |a, b| zip(a, b, i32::wrapping_add);
    let sub = |a, b| zip(a, b, i32::wrapping_sub);
    let base = w[0].map(|v| v.wrapping_mul(c[4]).wrapping_add(round));
    let mid = w[4].map(|v| v.wrapping_mul(c[4]));
    let (p, q) = (add(base, mid), sub(base, mid));
    let r = zip(w[2], w[6], |x, y| x.wrapping_mul(c[2]).wrapping_add(y.wrapping_mul(c[6])));
    let s = zip(w[2], w[6], |x, y| x.wrapping_mul(c[6]).wrapping_sub(y.wrapping_mul(c[2])));
    let even = [add(p, r), add(q, s), sub(q, s), sub(p, r)];
    let o = [w[1], w[3], w[5], w[7]];
    let odd = [
        sum4(o, [c[1], c[3], c[5], c[7]]),
        sum4(o, [c[3], -c[7], -c[1], -c[5]]),
        sum4(o, [c[5], -c[1], c[7], c[3]]),
        sum4(o, [c[7], -c[5], c[3], -c[1]]),
    ];
    [
        add(even[0], odd[0]),
        add(even[1], odd[1]),
        add(even[2], odd[2]),
        add(even[3], odd[3]),
        sub(even[3], odd[3]),
        sub(even[2], odd[2]),
        sub(even[1], odd[1]),
        sub(even[0], odd[0]),
    ]
}

/// Transform one block. The coefficients (in eighths) are transposed: `u * 8 + v`. Writes
/// eight rows of eight little-endian samples, `stride` bytes apart.
#[inline(always)]
pub fn block(coeffs: &[i16; 64], d: &Depth, out: &mut [u8], stride: usize) {
    #[cfg(target_arch = "aarch64")]
    simd::inverse(coeffs, d, out, stride);
    #[cfg(not(target_arch = "aarch64"))]
    portable(coeffs, d, out, stride);
}

/// [`block`] without instructions of a certain processor.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn portable(coeffs: &[i16; 64], d: &Depth, out: &mut [u8], stride: usize) {
    let a: [[i16; 8]; 8] = std::array::from_fn(|k| std::array::from_fn(|i| coeffs[k * 8 + i]));
    let t = pass(&a, &d.c, 1 << (d.first - 1));
    let mut t: [[i16; 8]; 8] = std::array::from_fn(|k| t[k].map(|v| (v >> d.first) as i16));
    if d.c[4] & 1 != 0 {
        // Rows with nothing but the first coefficient are rounded exactly.
        for i in 0..8 {
            if (1..8).all(|k| a[k][i] == 0) {
                let v = ((i32::from(a[0][i]) + 1) >> 1) as i16;
                t.iter_mut().for_each(|t| t[i] = v);
            }
        }
    }
    simd::transpose(&mut t);
    let rows = pass(&t, &d.c, d.round);
    for (y, row) in rows.iter().enumerate() {
        let to = &mut out[y * stride..][..16];
        for (to, v) in to.chunks_exact_mut(2).zip(row) {
            let v = ((v >> d.second) + d.middle).clamp(LEAST, d.most) as u16;
            to.copy_from_slice(&v.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocks with few and with many coefficients.
    fn blocks() -> impl Iterator<Item = [i16; 64]> {
        let mut x = 1u32;
        let mut random = move || {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (x >> 8) as i32
        };
        (0..20_000).map(move |i| {
            let (some, most) = (random() % 64 + 1, [20, 300, 3000, 32767][i % 4]);
            std::array::from_fn(|_| if random() % 64 < some { (random() % (2 * most + 1) - most) as i16 } else { 0 })
        })
    }

    #[test]
    fn all_versions_are_the_same() {
        for b in blocks() {
            for d in [&BITS_10, &BITS_12] {
                let (mut x, mut y) = ([0; 8 * 20], [0; 8 * 20]);
                block(&b, d, &mut x, 20);
                portable(&b, d, &mut y, 20);
                assert_eq!(x, y);
            }
        }
    }

    /// Against the formula of 7.4 in floating point.
    #[test]
    fn close_to_the_specification() {
        let cos = |x: usize, u: usize| {
            let c = ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
            if u == 0 {
                c / 2f64.sqrt()
            } else {
                c
            }
        };
        for (d, bits, limit) in [(&BITS_10, 10, 0.70), (&BITS_12, 12, 1.25)] {
            for b in blocks().step_by(4).take(500) {
                let mut out = [0; 128];
                block(&b, d, &mut out, 16);
                for (i, v) in out.chunks_exact(2).enumerate() {
                    let (y, x) = (i / 8, i % 8);
                    let f: f64 =
                        (0..64).map(|k| f64::from(b[k]) / 8.0 * cos(x, k / 8) * cos(y, k % 8)).sum::<f64>() / 4.0;
                    let exact = f64::from(1 << bits) * (f + 256.0) / 512.0;
                    let exact = exact.clamp(f64::from(LEAST), f64::from(d.most));
                    let got = f64::from(u16::from_le_bytes([v[0], v[1]]));
                    assert!((got - exact).abs() < limit, "{got} for {exact}");
                }
            }
        }
    }
}
