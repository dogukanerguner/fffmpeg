//! Forward transforms, quantisation and the matching inverse quantisation
//! (ITU-T H.264 clause 8.5, flat scaling matrices).
//!
//! Coefficient blocks are [`Coef`] in raster order (`block[y * N + x]`). The inverse
//! transforms themselves are the kernels of `fffmpeg-h264dsp`.
use super::px::*;
use fffmpeg_h264::tables::{norm8_class, NORM_ADJUST4, NORM_ADJUST8};
use std::sync::OnceLock;

/// Largest coefficient level the encoder emits. With 8 bits it keeps CAVLC level codes below
/// the escape limit of the Baseline and Main profiles.
pub const MAX_LEVEL: i32 = if DEPTH == 8 { 2047 } else { 32767 };

/// One dimension of the 4x4 forward core transform.
#[inline(always)]
fn fwd4(d: [i32; 4]) -> [i32; 4] {
    let a0 = d[0] + d[3];
    let a1 = d[1] + d[2];
    let a2 = d[1] - d[2];
    let a3 = d[0] - d[3];
    [a0 + a1, 2 * a3 + a2, a0 - a1, a3 - 2 * a2]
}

/// One dimension of the 8x8 forward transform.
#[inline(always)]
fn fwd8(x: [i32; 8]) -> [i32; 8] {
    let a0 = x[0] + x[7];
    let a1 = x[1] + x[6];
    let a2 = x[2] + x[5];
    let a3 = x[3] + x[4];
    let b0 = a0 + a3;
    let b1 = a1 + a2;
    let b2 = a0 - a3;
    let b3 = a1 - a2;
    let a4 = x[0] - x[7];
    let a5 = x[1] - x[6];
    let a6 = x[2] - x[5];
    let a7 = x[3] - x[4];
    let b4 = a5 + a6 + ((a4 >> 1) + a4);
    let b5 = a4 - a7 - ((a6 >> 1) + a6);
    let b6 = a4 + a7 - ((a5 >> 1) + a5);
    let b7 = a5 - a6 + ((a7 >> 1) + a7);
    [b0 + b1, b4 + (b7 >> 2), b2 + (b3 >> 1), b5 + (b6 >> 2), b0 - b1, b6 - (b5 >> 2), (b2 >> 1) - b3, (b4 >> 2) - b7]
}

/// Eight 16-bit lanes: plain arrays that the compiler turns into vector instructions.
type V8 = [Coef; 8];

#[inline(always)]
fn vadd(a: V8, b: V8) -> V8 {
    std::array::from_fn(|i| a[i].wrapping_add(b[i]))
}
#[inline(always)]
fn vsub(a: V8, b: V8) -> V8 {
    std::array::from_fn(|i| a[i].wrapping_sub(b[i]))
}
#[inline(always)]
fn vsra<const N: u32>(a: V8) -> V8 {
    std::array::from_fn(|i| a[i] >> N)
}

/// One dimension of the 8x8 forward transform, on eight columns at once. The values of
/// a residual (within +-255) stay below 2^15 in both passes: each pass gains at most 8.
#[inline(always)]
fn fwd8_v(x: [V8; 8]) -> [V8; 8] {
    let a0 = vadd(x[0], x[7]);
    let a1 = vadd(x[1], x[6]);
    let a2 = vadd(x[2], x[5]);
    let a3 = vadd(x[3], x[4]);
    let b0 = vadd(a0, a3);
    let b1 = vadd(a1, a2);
    let b2 = vsub(a0, a3);
    let b3 = vsub(a1, a2);
    let a4 = vsub(x[0], x[7]);
    let a5 = vsub(x[1], x[6]);
    let a6 = vsub(x[2], x[5]);
    let a7 = vsub(x[3], x[4]);
    let b4 = vadd(vadd(a5, a6), vadd(vsra::<1>(a4), a4));
    let b5 = vsub(vsub(a4, a7), vadd(vsra::<1>(a6), a6));
    let b6 = vsub(vadd(a4, a7), vadd(vsra::<1>(a5), a5));
    let b7 = vadd(vsub(a5, a6), vadd(vsra::<1>(a7), a7));
    [
        vadd(b0, b1),
        vadd(b4, vsra::<2>(b7)),
        vadd(b2, vsra::<1>(b3)),
        vadd(b5, vsra::<2>(b6)),
        vsub(b0, b1),
        vsub(b6, vsra::<2>(b5)),
        vsub(vsra::<1>(b2), b3),
        vsub(vsra::<2>(b4), b7),
    ]
}

/// Transpose an 8x8 matrix: three rounds of interleaving the first and second half.
#[inline(always)]
fn transpose8(mut m: [V8; 8]) -> [V8; 8] {
    for _ in 0..3 {
        let mut t = [[0 as Coef; 8]; 8];
        for i in 0..4 {
            let (a, b) = (m[i], m[i + 4]);
            t[2 * i] = [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3]];
            t[2 * i + 1] = [a[4], b[4], a[5], b[5], a[6], b[6], a[7], b[7]];
        }
        m = t;
    }
    m
}

/// 4x4 forward transform of a residual block (raster order), in place.
#[inline]
pub fn fdct4(b: &mut [Coef; 16]) {
    let mut t = [0i32; 16];
    for y in 0..4 {
        let r = fwd4([b[4 * y] as i32, b[4 * y + 1] as i32, b[4 * y + 2] as i32, b[4 * y + 3] as i32]);
        t[4 * y..4 * y + 4].copy_from_slice(&r);
    }
    for x in 0..4 {
        let r = fwd4([t[x], t[4 + x], t[8 + x], t[12 + x]]);
        for y in 0..4 {
            b[4 * y + x] = r[y] as Coef;
        }
    }
}

/// 8x8 forward transform of a residual block (raster order), in place.
#[inline(always)]
pub fn fdct8(b: &mut [Coef; 64]) {
    #[cfg(target_arch = "x86_64")]
    if super::pixel_avx2::available() {
        // SAFETY: the processor has the features.
        return unsafe { super::pixel_avx2::fdct8(b) };
    }
    fdct8_any(b)
}

/// [`fdct8`] without instructions of one processor. (Compilers make vector instructions of this for AArch64,
/// but not for x86-64.)
#[inline(always)]
pub fn fdct8_any(b: &mut [Coef; 64]) {
    let rows: [V8; 8] = std::array::from_fn(|y| std::array::from_fn(|x| b[8 * y + x]));
    let r = fwd8_v(transpose8(fwd8_v(transpose8(rows))));
    for (y, row) in r.iter().enumerate() {
        b[8 * y..8 * y + 8].copy_from_slice(row);
    }
}

/// A 4x4 block in zigzag scan order.
#[inline(always)]
pub fn zigzag4(c: &[Coef; 16]) -> [i16; 16] {
    [c[0], c[1], c[4], c[8], c[5], c[2], c[3], c[6], c[9], c[12], c[13], c[10], c[7], c[11], c[14], c[15]]
        .map(|v| v as i16)
}

/// 4x4 Hadamard transform (used for the Intra16x16 luma DC coefficients), no scaling.
#[inline]
pub fn hadamard4(b: &mut [i32; 16]) {
    let h = |d: [i32; 4]| -> [i32; 4] {
        let a0 = d[0] + d[3];
        let a1 = d[1] + d[2];
        let a2 = d[1] - d[2];
        let a3 = d[0] - d[3];
        [a0 + a1, a3 + a2, a0 - a1, a3 - a2]
    };
    for y in 0..4 {
        let r = h([b[4 * y], b[4 * y + 1], b[4 * y + 2], b[4 * y + 3]]);
        b[4 * y..4 * y + 4].copy_from_slice(&r);
    }
    for x in 0..4 {
        let r = h([b[x], b[4 + x], b[8 + x], b[12 + x]]);
        for y in 0..4 {
            b[4 * y + x] = r[y];
        }
    }
}

/// 2x2 Hadamard transform of the four chroma DC coefficients `[c00, c01, c10, c11]`.
#[inline(always)]
pub fn hadamard2(c: [i32; 4]) -> [i32; 4] {
    let (a, b, d, e) = (c[0] + c[1], c[0] - c[1], c[2] + c[3], c[2] - c[3]);
    [a + d, b + e, a - d, b - e]
}

/// Quantisation and inverse quantisation tables for every QP.
pub struct QuantTables {
    /// Forward multipliers for 4x4 blocks, by `qp % 6`, raster order.
    pub mf4: [[u16; 16]; 6],
    /// Inverse multipliers (`normAdjust4x4`) by `qp % 6`, raster order.
    pub v4: [[u8; 16]; 6],
    /// Forward multipliers for 8x8 blocks, by `qp % 6`, raster order.
    pub mf8: [[u16; 64]; 6],
    /// Inverse multipliers (`normAdjust8x8`) by `qp % 6`, raster order.
    pub v8: [[u8; 64]; 6],
    /// Per QP: the largest SAD of an inter 4x4 residual block that is certain to
    /// quantise to nothing (inter dead zone).
    pub zsad4: [u32; QPS],
    /// Per QP: the largest 4x4 transform coefficients that quantise to nothing (inter dead
    /// zone), for the positions (0, 0), (1, 0) and (1, 1) and all others like them: with two
    /// even, one odd and two odd frequencies.
    pub dead4: [[Coef; 3]; QPS],
    /// The same as `zsad4` for 8x8 blocks and the 8x8 transform.
    pub zsad8: [u32; QPS],
}

fn inv8_f64(x: [f64; 8]) -> [f64; 8] {
    let a0 = x[0] + x[4];
    let a2 = x[0] - x[4];
    let a4 = x[2] / 2.0 - x[6];
    let a6 = x[2] + x[6] / 2.0;
    let b0 = a0 + a6;
    let b2 = a2 + a4;
    let b4 = a2 - a4;
    let b6 = a0 - a6;
    let a1 = -x[3] + x[5] - x[7] - x[7] / 2.0;
    let a3 = x[1] + x[7] - x[3] - x[3] / 2.0;
    let a5 = -x[1] + x[7] + x[5] + x[5] / 2.0;
    let a7 = x[3] + x[5] + x[1] + x[1] / 2.0;
    let b1 = a1 + a7 / 4.0;
    let b7 = -a1 / 4.0 + a7;
    let b3 = a3 + a5 / 4.0;
    let b5 = a3 / 4.0 - a5;
    [b0 + b7, b2 + b5, b4 + b3, b6 + b1, b6 - b1, b4 - b3, b2 - b5, b0 - b7]
}

/// Gain of "inverse then forward" for each basis function of the 8-point transform.
fn gains8() -> [f64; 8] {
    let mut g = [0.0; 8];
    for k in 0..8 {
        let mut e = [0.0; 8];
        e[k] = 4096.0;
        let v = inv8_f64(e);
        let mut vi = [0i32; 8];
        for i in 0..8 {
            vi[i] = v[i].round() as i32;
        }
        g[k] = fwd8(vi)[k] as f64 / 4096.0;
    }
    g
}

pub fn quant_tables() -> &'static QuantTables {
    static T: OnceLock<QuantTables> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = QuantTables {
            mf4: [[0; 16]; 6],
            v4: [[0; 16]; 6],
            mf8: [[0; 64]; 6],
            v8: [[0; 64]; 6],
            zsad4: [0; QPS],
            dead4: [[0; 3]; QPS],
            zsad8: [0; QPS],
        };
        let g8 = gains8();
        for m in 0..6 {
            for i in 0..16 {
                let (x, y) = (i & 3, i >> 2);
                let (class, gain) = match (x & 1, y & 1) {
                    (0, 0) => (0, 16.0),
                    (1, 1) => (1, 25.0),
                    _ => (2, 20.0),
                };
                let v = NORM_ADJUST4[m][class];
                t.v4[m][i] = v;
                t.mf4[m][i] = ((1u32 << 21) as f64 / (gain * v as f64)).round() as u16;
            }
            for i in 0..64 {
                let (x, y) = (i & 7, i >> 3);
                let v = NORM_ADJUST8[m][norm8_class(y, x)];
                t.v8[m][i] = v;
                t.mf8[m][i] = ((1u32 << 24) as f64 / (g8[x] * g8[y] * v as f64)).round() as u16;
            }
        }
        // Zero thresholds. A coefficient is a weighted sum of the residual, so its
        // magnitude is at most the SAD times the largest weight; the weights are
        // measured with impulses. The 8x8 transform rounds internally, which the
        // slack of 4 covers.
        let mut g4 = [0f64; 16];
        for p in 0..16 {
            let mut b = [0 as Coef; 16];
            b[p] = 64;
            fdct4(&mut b);
            for i in 0..16 {
                g4[i] = g4[i].max(b[i].unsigned_abs() as f64 / 64.0);
            }
        }
        let mut g8w = [0f64; 64];
        for p in 0..64 {
            let mut b = [0 as Coef; 64];
            b[p] = 256;
            fdct8(&mut b);
            for i in 0..64 {
                g8w[i] = g8w[i].max((b[i].unsigned_abs() as f64 + 4.0) / 256.0);
            }
        }
        for qp in 0..QPS {
            let m = qp % 6;
            let shift = 15 + qp as u32 / 6;
            let bias = (1u64 << shift) / 6;
            let k4 = (0..16).map(|i| g4[i] * t.mf4[m][i] as f64).fold(0.0, f64::max);
            // With the dead zone of `mbenc::qparams` for inter residuals.
            t.dead4[qp] =
                [0, 1, 5].map(|i| ((1u64 << shift) - (1 << shift) / 4 - 1) / t.mf4[m][i] as u64).map(|v| v as Coef);
            t.zsad4[qp] = (((1u64 << shift) - bias - 1) as f64 / k4).floor() as u32;
            let k8 = (0..64).map(|i| g8w[i] * t.mf8[m][i] as f64).fold(0.0, f64::max);
            let e8 = 4.0 * t.mf8[m].iter().copied().max().unwrap() as f64;
            let lim = ((1u64 << (shift + 1)) - 2 * bias - 1) as f64 - e8;
            t.zsad8[qp] = if lim > 0.0 { (lim / k8).floor() as u32 } else { 0 };
        }
        t
    })
}

/// Quantise `n` coefficients in place: `level = (|c| * mf + bias) >> shift`.
/// Returns the number of non-zero levels.
#[inline(always)]
pub fn quant(coef: &mut [Coef], mf: &[u16], bias: u32, shift: u32) -> u32 {
    let mut nz = 0;
    for (c, &m) in coef.iter_mut().zip(mf) {
        let v = *c as i32;
        let a = ((v.unsigned_abs() * m as u32 + bias) >> shift).min(MAX_LEVEL as u32) as i32;
        *c = if v < 0 { -a } else { a } as Coef;
        nz += (a != 0) as u32;
    }
    nz
}

/// Quantise one DC coefficient with the DC rule (one more bit of shift).
#[inline(always)]
pub fn quant_dc(v: i32, mf: u32, bias: u32, shift: u32) -> i32 {
    // (The sums of the DC values of a macroblock with 10 bits are below 2^17, factors below 2^14.)
    let a = ((v.unsigned_abs() * mf + 2 * bias) >> (shift + 1)).min(MAX_LEVEL as u32) as i32;
    // (The sign without a branch, which would be guessed wrong half of the time.)
    let s = v >> 31;
    (a ^ s) - s
}

/// Inverse quantisation of a 4x4 block (flat matrix): `c * V << (qp / 6)`.
#[inline(always)]
pub fn dequant4(coef: &mut [Coef; 16], v: &[u8; 16], qp_div6: u32, skip_dc: bool) {
    // Sixteen bits are enough: the result is what remains modulo 2^16.
    let dc = coef[0];
    for i in 0..16 {
        coef[i] = coef[i].wrapping_mul(v[i] as Coef) << qp_div6;
    }
    if skip_dc {
        coef[0] = dc;
    }
}

/// Inverse quantisation of an 8x8 block (flat matrix).
#[inline(always)]
pub fn dequant8(coef: &mut [Coef; 64], v: &[u8; 64], qp_div6: u32) {
    // `(c * 16 V << (qp / 6) + 32) >> 6`; there is nothing to round from qp 12 on.
    if qp_div6 >= 2 {
        for i in 0..64 {
            coef[i] = coef[i].wrapping_mul(v[i] as Coef) << (qp_div6 - 2);
        }
    } else {
        let sh = 2 - qp_div6;
        for i in 0..64 {
            coef[i] = ((coef[i] as i32 * v[i] as i32 + (1 << (sh - 1))) >> sh) as Coef;
        }
    }
}

/// Inverse transform and scaling of the Intra16x16 luma DC levels (raster order of
/// 4x4 blocks). Returns the DC coefficient of each block, raster order.
#[inline]
pub fn idct_dequant_luma_dc(levels: &[i16; 16], v0: u8, qp_div6: u32) -> [Coef; 16] {
    let mut f = [0i32; 16];
    for i in 0..16 {
        f[i] = levels[i] as i32;
    }
    hadamard4(&mut f);
    let ls = 16 * v0 as i32;
    let mut out = [0 as Coef; 16];
    for i in 0..16 {
        out[i] = if qp_div6 >= 6 {
            (f[i] * ls) << (qp_div6 - 6)
        } else {
            (f[i] * ls + (1 << (5 - qp_div6))) >> (6 - qp_div6)
        } as Coef;
    }
    out
}

/// Inverse transform and scaling of the chroma DC levels of one plane.
#[inline(always)]
pub fn idct_dequant_chroma_dc(levels: [i16; 4], v0: u8, qp_div6: u32) -> [Coef; 4] {
    let f = hadamard2([levels[0] as i32, levels[1] as i32, levels[2] as i32, levels[3] as i32]);
    let ls = 16 * v0 as i32;
    let mut out = [0 as Coef; 4];
    for i in 0..4 {
        out[i] = (((f[i] * ls) << qp_div6) >> 5) as Coef;
    }
    out
}

/// The transform of the DC levels of 4:2:2 chroma, two columns of four in raster order (its own
/// inverse but for the scale).
pub fn hadamard2x4(c: [i32; 8]) -> [i32; 8] {
    let col = |x: usize| {
        let (a, b, d, e) = (c[x], c[2 + x], c[4 + x], c[6 + x]);
        [a + b + d + e, a + b - d - e, a - b - d + e, a - b + d - e]
    };
    let (l, r) = (col(0), col(1));
    std::array::from_fn(|i| if i & 1 == 0 { l[i / 2] + r[i / 2] } else { l[i / 2] - r[i / 2] })
}

/// As [`idct_dequant_chroma_dc`] for 4:2:2 and levels in raster order. `v0` and `qp_div6` are those
/// of a quantiser three steps coarser than that of the AC levels.
pub fn idct_dequant_chroma_dc422(levels: [i16; 8], v0: u8, qp_div6: u32) -> [Coef; 8] {
    let ls = 16 * v0 as i32;
    hadamard2x4(levels.map(|l| l as i32)).map(|f| {
        if qp_div6 >= 6 {
            ((f * ls) << (qp_div6 - 6)) as Coef
        } else {
            ((f * ls + (1 << (5 - qp_div6))) >> (6 - qp_div6)) as Coef
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    #[test]
    fn zigzag4_is_the_table() {
        let c: [Coef; 16] = std::array::from_fn(|i| i as Coef);
        assert_eq!(zigzag4(&c).map(|v| v as usize), fffmpeg_h264::tables::ZIGZAG4.map(|v| v as usize));
    }

    /// The 16-bit vector form of the 8x8 transform against the scalar definition, on
    /// random residuals and on those that maximise each coefficient.
    #[test]
    fn fdct8_matches_the_reference() {
        let check = |b: [Coef; 64]| {
            let mut want = b.map(|v| v as i32);
            for y in 0..8 {
                let r = fwd8(std::array::from_fn(|x| want[8 * y + x]));
                want[8 * y..8 * y + 8].copy_from_slice(&r);
            }
            for x in 0..8 {
                let r = fwd8(std::array::from_fn(|y| want[8 * y + x]));
                (0..8).for_each(|y| want[8 * y + x] = r[y]);
            }
            for f in [fdct8, fdct8_any] {
                let mut got = b;
                f(&mut got);
                assert_eq!(got.map(|v| v as i32), want);
            }
        };
        for (u, v) in (0..8).flat_map(|u| (0..8).map(move |v| (u, v))) {
            let basis = |k: usize, i: usize| (std::f64::consts::PI * ((2 * i + 1) * k) as f64 / 16.0).cos();
            let b = std::array::from_fn(|i| {
                if basis(v, i / 8) * basis(u, i % 8) >= 0.0 {
                    MAX as Coef
                } else {
                    -(MAX as Coef)
                }
            });
            check(b);
            check(b.map(|v: Coef| -v));
        }
        let mut seed = 5u32;
        for _ in 0..500 {
            check(std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 20) as Coef % (MAX as Coef + 1) * if seed & 0x10000 != 0 { 1 } else { -1 }
            }));
        }
    }

    #[test]
    fn mf4_matches_the_classic_table() {
        let t = quant_tables();
        assert_eq!(t.mf4[0][0], 13107);
        assert_eq!(t.mf4[0][5], 5243);
        assert_eq!(t.mf4[0][1], 8066);
        assert_eq!(t.mf4[5][0], 7282);
        assert_eq!(t.mf8[0][0], 13107);
    }

    #[test]
    fn gains8_are_diagonal() {
        // inverse followed by forward must not mix basis functions
        for k in 0..8 {
            let mut e = [0.0; 8];
            e[k] = 4096.0;
            let v = inv8_f64(e);
            let mut vi = [0i32; 8];
            for i in 0..8 {
                vi[i] = v[i].round() as i32;
            }
            let f = fwd8(vi);
            for (i, &c) in f.iter().enumerate() {
                if i != k {
                    assert!(c.abs() <= 8, "basis {k} leaks {c} into {i}");
                }
            }
        }
    }

    /// Forward transform, quantise, dequantise and inverse transform at a low QP must
    /// reproduce the residual closely.
    #[test]
    fn roundtrip_4x4_and_8x8() {
        let t = quant_tables();
        let mut seed = 7u64;
        let dsp = Dsp::best(8);
        for qp in [0u32, 6, 12, 20] {
            let tol = 1 + (1 << (qp / 6));
            for _ in 0..200 {
                let mut res = [0 as Coef; 16];
                for r in res.iter_mut() {
                    *r = (rng(&mut seed) % 256) as Coef - 128;
                }
                let mut c = res;
                fdct4(&mut c);
                quant(&mut c, &t.mf4[(qp % 6) as usize], (1 << (15 + qp / 6)) / 2, 15 + qp / 6);
                dequant4(&mut c, &t.v4[(qp % 6) as usize], qp / 6, false);
                let mut px = [MID; 16];
                // SAFETY: both buffers hold a 4x4 block.
                unsafe { dsp.idct4_add(px.as_mut_ptr(), 4, c.as_mut_ptr()) };
                for i in 0..16 {
                    assert!((px[i] as i32 - MID as i32 - res[i] as i32).abs() <= tol, "qp {qp}");
                }

                let mut res = [0 as Coef; 64];
                for r in res.iter_mut() {
                    *r = (rng(&mut seed) % 256) as Coef - 128;
                }
                let mut c = res;
                fdct8(&mut c);
                quant(&mut c, &t.mf8[(qp % 6) as usize], (1 << (16 + qp / 6)) / 2, 16 + qp / 6);
                dequant8(&mut c, &t.v8[(qp % 6) as usize], qp / 6);
                let mut px = [MID; 64];
                // SAFETY: both buffers hold an 8x8 block.
                unsafe { dsp.idct8_add(px.as_mut_ptr(), 8, c.as_mut_ptr()) };
                for i in 0..64 {
                    assert!((px[i] as i32 - MID as i32 - res[i] as i32).abs() <= tol, "qp {qp} 8x8");
                }
            }
        }
    }

    #[test]
    fn zero_thresholds_are_safe() {
        let t = quant_tables();
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for qp in 0..QPS {
            let (m, shift) = (qp % 6, 15 + qp as u32 / 6);
            let bias = (1u32 << shift) / 6;
            for round in 0..400 {
                // A residual whose SAD is exactly the threshold, spread in different ways.
                for (n, limit) in [(16usize, t.zsad4[qp]), (64, t.zsad8[qp])] {
                    let mut d = vec![0i32; n];
                    let corners = round % 4 == 0;
                    let mut left = (limit as i32).min(if corners { 2 * MAX } else { n as i32 * MAX });
                    while left > 0 {
                        let i = if corners { (rnd() as usize) % 2 * (n - 1) } else { rnd() as usize % n };
                        let step = if round % 3 == 0 { left } else { 1 + (rnd() as i32 % left.min(MAX)) };
                        let step = step.min(MAX - d[i].abs()).max(0);
                        if step == 0 {
                            continue;
                        }
                        d[i] += if rnd() & 1 == 0 { step } else { -step };
                        d[i] = d[i].clamp(-MAX, MAX);
                        left -= step;
                    }
                    if n == 16 {
                        let mut b = [0 as Coef; 16];
                        for i in 0..16 {
                            b[i] = d[i] as Coef;
                        }
                        fdct4(&mut b);
                        assert_eq!(quant(&mut b, &t.mf4[m], bias, shift), 0, "4x4 qp {qp}");
                    } else {
                        let mut b = [0 as Coef; 64];
                        for i in 0..64 {
                            b[i] = d[i] as Coef;
                        }
                        fdct8(&mut b);
                        assert_eq!(quant(&mut b, &t.mf8[m], bias << 1, shift + 1), 0, "8x8 qp {qp}");
                    }
                }
            }
        }
    }
}
