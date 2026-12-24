//! Forward and inverse 8x8 DCT.
//!
//! Both transforms are written as a 1-D pass over eight "lanes" (`[T; 8]` arrays) so the
//! compiler vectorises them; blocks are kept transposed between the entropy coder and the
//! transform so only a single transpose is needed between the two passes.

/// One Arai-Agui-Nakajima inverse pass over the first index. The loop runs over the eight
/// lanes of the second index and is written so that it auto-vectorises.
#[inline(always)]
fn idct_pass(i: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut o = [[0f32; 8]; 8];
    for j in 0..8 {
        // even part
        let t10 = i[0][j] + i[4][j];
        let t11 = i[0][j] - i[4][j];
        let t13 = i[2][j] + i[6][j];
        let t12 = (i[2][j] - i[6][j]) * std::f32::consts::SQRT_2 - t13;
        let e0 = t10 + t13;
        let e3 = t10 - t13;
        let e1 = t11 + t12;
        let e2 = t11 - t12;
        // odd part
        let z13 = i[5][j] + i[3][j];
        let z10 = i[5][j] - i[3][j];
        let z11 = i[1][j] + i[7][j];
        let z12 = i[1][j] - i[7][j];
        let o7 = z11 + z13;
        let t11 = (z11 - z13) * std::f32::consts::SQRT_2;
        let z5 = (z10 + z12) * 1.847_759;
        let t10 = z5 - z12 * 1.082_392_2;
        let t12 = z5 - z10 * 2.613_126;
        let o6 = t12 - o7;
        let o5 = t11 - o6;
        let o4 = t10 - o5;
        o[0][j] = e0 + o7;
        o[7][j] = e0 - o7;
        o[1][j] = e1 + o6;
        o[6][j] = e1 - o6;
        o[2][j] = e2 + o5;
        o[5][j] = e2 - o5;
        o[3][j] = e3 + o4;
        o[4][j] = e3 - o4;
    }
    o
}

/// Dequantisation multipliers for [`idct_block`]: the quantisation step times the AAN
/// scale factors and the final 1/8, laid out transposed (index = column * 8 + row).
/// `quant_zigzag` is the table as transmitted in a DQT segment.
pub fn idct_multipliers(quant_zigzag: &[u16; 64]) -> [f32; 64] {
    let mut m = [0f32; 64];
    for k in 0..64 {
        let n = crate::tables::ZIGZAG[k] as usize;
        let (row, col) = (n / 8, n % 8);
        m[col * 8 + row] = (quant_zigzag[k] as f64 * aan_scale(row) * aan_scale(col) / 8.0) as f32;
    }
    m
}

/// 4x4 transpose written as two interleave stages, so that every intermediate draws from
/// exactly two source vectors (compiles to plain shuffles, no lane-by-lane inserts).
#[inline(always)]
fn transpose4<T: Copy>(r0: [T; 4], r1: [T; 4], r2: [T; 4], r3: [T; 4]) -> [[T; 4]; 4] {
    let t0 = [r0[0], r1[0], r0[1], r1[1]];
    let t1 = [r0[2], r1[2], r0[3], r1[3]];
    let t2 = [r2[0], r3[0], r2[1], r3[1]];
    let t3 = [r2[2], r3[2], r2[3], r3[3]];
    [
        [t0[0], t0[1], t2[0], t2[1]],
        [t0[2], t0[3], t2[2], t2[3]],
        [t1[0], t1[1], t3[0], t3[1]],
        [t1[2], t1[3], t3[2], t3[3]],
    ]
}

#[inline(always)]
fn lo<T: Copy>(r: &[T; 8]) -> [T; 4] {
    [r[0], r[1], r[2], r[3]]
}
#[inline(always)]
fn hi<T: Copy>(r: &[T; 8]) -> [T; 4] {
    [r[4], r[5], r[6], r[7]]
}
#[inline(always)]
fn join<T: Copy>(a: [T; 4], b: [T; 4]) -> [T; 8] {
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

#[inline(always)]
fn transpose<T: Copy>(a: &[[T; 8]; 8]) -> [[T; 8]; 8] {
    let tl = transpose4(lo(&a[0]), lo(&a[1]), lo(&a[2]), lo(&a[3]));
    let tr = transpose4(hi(&a[0]), hi(&a[1]), hi(&a[2]), hi(&a[3]));
    let bl = transpose4(lo(&a[4]), lo(&a[5]), lo(&a[6]), lo(&a[7]));
    let br = transpose4(hi(&a[4]), hi(&a[5]), hi(&a[6]), hi(&a[7]));
    [
        join(tl[0], bl[0]),
        join(tl[1], bl[1]),
        join(tl[2], bl[2]),
        join(tl[3], bl[3]),
        join(tr[0], br[0]),
        join(tr[1], br[1]),
        join(tr[2], br[2]),
        join(tr[3], br[3]),
    ]
}

/// Inverse pass for inputs whose upper four frequencies are zero; `N` lanes wide.
#[inline(always)]
fn idct_pass_low<const N: usize>(i: &[[f32; N]; 4]) -> [[f32; N]; 8] {
    let mut o = [[0f32; N]; 8];
    for j in 0..N {
        let (i0, i1, i2, i3) = (i[0][j], i[1][j], i[2][j], i[3][j]);
        let t12 = i2 * (std::f32::consts::SQRT_2 - 1.0);
        let e0 = i0 + i2;
        let e3 = i0 - i2;
        let e1 = i0 + t12;
        let e2 = i0 - t12;
        let o7 = i1 + i3;
        let d = i1 - i3;
        let z5 = d * 1.847_759;
        let o6 = z5 + i3 * 2.613_126 - o7;
        let o5 = d * std::f32::consts::SQRT_2 - o6;
        let o4 = z5 - i1 * 1.082_392_2 - o5;
        o[0][j] = e0 + o7;
        o[7][j] = e0 - o7;
        o[1][j] = e1 + o6;
        o[6][j] = e1 - o6;
        o[2][j] = e2 + o5;
        o[5][j] = e2 - o5;
        o[3][j] = e3 + o4;
        o[4][j] = e3 - o4;
    }
    o
}

#[inline(always)]
fn store_block(p: &[[f32; 8]; 8], out: &mut [u8], stride: usize) {
    for y in 0..8 {
        let row: &mut [u8; 8] = (&mut out[y * stride..y * stride + 8]).try_into().unwrap();
        for x in 0..8 {
            row[x] = ((p[y][x] + 128.5) as i32).clamp(0, 255) as u8;
        }
    }
}

#[inline(always)]
fn idct_dc(coef: &[i16; 64], q: &[f32; 64], out: &mut [u8], stride: usize) {
    let v = ((coef[0] as f32 * q[0] + 128.5) as i32).clamp(0, 255) as u8;
    for y in 0..8 {
        out[y * stride..y * stride + 8].fill(v);
    }
}

#[inline(always)]
fn idct_full(coef: &[i16; 64], q: &[f32; 64], out: &mut [u8], stride: usize) {
    let mut m = [[0f32; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            m[i][j] = coef[i * 8 + j] as f32 * q[i * 8 + j];
        }
    }
    // Horizontal pass (first index = column frequency), then vertical.
    let a = idct_pass(&m);
    let b = transpose(&a);
    store_block(&idct_pass(&b), out, stride);
}

/// Coefficients confined to the lowest 4x4 frequencies.
#[inline(always)]
fn idct_low(coef: &[i16; 64], q: &[f32; 64], out: &mut [u8], stride: usize) {
    let mut m = [[0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            m[i][j] = coef[i * 8 + j] as f32 * q[i * 8 + j];
        }
    }
    let a = idct_pass_low::<4>(&m);
    let t = transpose4(a[0], a[1], a[2], a[3]);
    let u = transpose4(a[4], a[5], a[6], a[7]);
    let b = [join(t[0], u[0]), join(t[1], u[1]), join(t[2], u[2]), join(t[3], u[3])];
    store_block(&idct_pass_low::<8>(&b), out, stride);
}

/// Dequantise and inverse transform one block.
///
/// `coef` is stored transposed (index = column * 8 + row), `q` comes from
/// [`idct_multipliers`]. Writes 8 rows of 8 samples into `out` (`stride` bytes apart).
#[inline]
pub fn idct_block(coef: &[i16; 64], q: &[f32; 64], out: &mut [u8], stride: usize) {
    let mut ac = 0i16;
    for &c in &coef[1..] {
        ac |= c;
    }
    if ac == 0 {
        idct_dc(coef, q, out, stride);
    } else {
        idct_full(coef, q, out, stride);
    }
}

/// Like [`idct_block`], with the zigzag index of the last non-zero coefficient known
/// (an upper bound is fine): picks a cheaper transform for sparse blocks.
#[inline]
pub fn idct_block_hint(coef: &[i16; 64], last: u8, q: &[f32; 64], out: &mut [u8], stride: usize) {
    if last == 0 {
        idct_dc(coef, q, out, stride);
    } else if last <= LOW_LAST {
        idct_low(coef, q, out, stride);
    } else {
        idct_full(coef, q, out, stride);
    }
}

/// Zigzag positions 0..=9 all lie inside the lowest 4x4 frequencies.
const LOW_LAST: u8 = 9;

// ---------------------------------------------------------------------------------------
// Forward DCT (Arai-Agui-Nakajima, f32). The output is scaled by 8 * aan(u) * aan(v); the
// encoder folds that factor into its reciprocal quantisation table.

#[inline(always)]
fn fdct_pass(d: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut o = [[0f32; 8]; 8];
    for j in 0..8 {
        let t0 = d[0][j] + d[7][j];
        let t7 = d[0][j] - d[7][j];
        let t1 = d[1][j] + d[6][j];
        let t6 = d[1][j] - d[6][j];
        let t2 = d[2][j] + d[5][j];
        let t5 = d[2][j] - d[5][j];
        let t3 = d[3][j] + d[4][j];
        let t4 = d[3][j] - d[4][j];
        // even part
        let t10 = t0 + t3;
        let t13 = t0 - t3;
        let t11 = t1 + t2;
        let t12 = t1 - t2;
        o[0][j] = t10 + t11;
        o[4][j] = t10 - t11;
        let z1 = (t12 + t13) * 0.707_106_77;
        o[2][j] = t13 + z1;
        o[6][j] = t13 - z1;
        // odd part
        let t10 = t4 + t5;
        let t11 = t5 + t6;
        let t12 = t6 + t7;
        let z5 = (t10 - t12) * 0.382_683_43;
        let z2 = t10 * 0.541_196_1 + z5;
        let z4 = t12 * 1.306_563 + z5;
        let z3 = t11 * 0.707_106_77;
        let z11 = t7 + z3;
        let z13 = t7 - z3;
        o[5][j] = z13 + z2;
        o[3][j] = z13 - z2;
        o[1][j] = z11 + z4;
        o[7][j] = z11 - z4;
    }
    o
}

/// Forward DCT of a level shifted block given as rows (`px[y][x]`). The result is
/// *transposed*: `out[u * 8 + v]` is the coefficient with horizontal frequency `u` and
/// vertical frequency `v`, scaled by `8 * aan(u) * aan(v)`.
#[inline(always)]
pub fn fdct_block(px: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    // Pass over the first index (rows = vertical transform), lanes = columns.
    let a = fdct_pass(px);
    let b = transpose(&a);
    fdct_pass(&b)
}

/// AAN scale factor of frequency `k`.
pub fn aan_scale(k: usize) -> f64 {
    if k == 0 {
        1.0
    } else {
        (k as f64 * std::f64::consts::PI / 16.0).cos() * std::f64::consts::SQRT_2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_idct(c: &[[f64; 8]; 8]) -> [[f64; 8]; 8] {
        let mut out = [[0f64; 8]; 8];
        for y in 0..8 {
            for x in 0..8 {
                let mut s = 0.0;
                for v in 0..8 {
                    for u in 0..8 {
                        let cu = if u == 0 { 0.5f64.sqrt() } else { 1.0 };
                        let cv = if v == 0 { 0.5f64.sqrt() } else { 1.0 };
                        s += cu
                            * cv
                            * c[v][u]
                            * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()
                            * ((2 * y + 1) as f64 * v as f64 * std::f64::consts::PI / 16.0).cos();
                    }
                }
                out[y][x] = s / 4.0;
            }
        }
        out
    }

    fn rng(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 33) as u32
    }

    #[test]
    fn idct_accuracy() {
        let mut st = 1234u64;
        let q = idct_multipliers(&[1u16; 64]);
        let mut max_err = 0f64;
        let mut sum_err = 0f64;
        let mut n = 0usize;
        for iter in 0..2000 {
            let mut c = [[0f64; 8]; 8];
            let mut coef = [0i16; 64];
            let range = if iter % 3 == 0 { 600 } else { 60 };
            let count = 1 + rng(&mut st) % 64;
            for _ in 0..count {
                let v = rng(&mut st) as usize % 8;
                let u = rng(&mut st) as usize % 8;
                let val = (rng(&mut st) % (2 * range + 1)) as i32 - range as i32;
                c[v][u] = val as f64;
                coef[u * 8 + v] = val as i16;
            }
            let r = ref_idct(&c);
            let mut out = [0u8; 64];
            idct_block(&coef, &q, &mut out, 8);
            for y in 0..8 {
                for x in 0..8 {
                    let want = (r[y][x] + 128.0).round().clamp(0.0, 255.0);
                    let e = (out[y * 8 + x] as f64 - want).abs();
                    max_err = max_err.max(e);
                    sum_err += e;
                    n += 1;
                }
            }
        }
        assert!(max_err <= 1.0, "max err {max_err}");
        assert!(sum_err / (n as f64) < 0.02, "mean err {}", sum_err / n as f64);
    }

    #[test]
    fn idct_hint_paths_agree() {
        let mut st = 5u64;
        let q = idct_multipliers(&[7u16; 64]);
        for _ in 0..500 {
            let mut coef = [0i16; 64];
            let last = (rng(&mut st) % 10) as usize;
            for k in 0..=last {
                coef[crate::tables::ZIGZAG_T[k] as usize] = (rng(&mut st) % 81) as i16 - 40;
            }
            let (mut a, mut b, mut c) = ([0u8; 64], [0u8; 64], [0u8; 64]);
            idct_block(&coef, &q, &mut a, 8);
            idct_block_hint(&coef, last as u8, &q, &mut b, 8);
            idct_block_hint(&coef, 63, &q, &mut c, 8);
            for i in 0..64 {
                assert!((a[i] as i32 - b[i] as i32).abs() <= 1, "low path differs");
                assert!((a[i] as i32 - c[i] as i32).abs() <= 1, "full path differs");
            }
        }
    }

    #[test]
    fn idct_dc_only_matches_full() {
        let q = idct_multipliers(&[3u16; 64]);
        for dc in [-400i16, -37, -1, 0, 1, 5, 99, 340] {
            let mut coef = [0i16; 64];
            coef[0] = dc;
            let mut a = [0u8; 64];
            idct_block(&coef, &q, &mut a, 8);
            let want = ((dc as f64 * 3.0 / 8.0) + 128.0).round().clamp(0.0, 255.0);
            for &p in &a {
                assert!((p as f64 - want).abs() <= 1.0);
            }
        }
    }

    #[test]
    fn fdct_matches_reference() {
        let mut st = 99u64;
        for _ in 0..200 {
            let mut px = [[0f32; 8]; 8];
            for row in px.iter_mut() {
                for p in row.iter_mut() {
                    *p = (rng(&mut st) % 256) as f32 - 128.0;
                }
            }
            let f = fdct_block(&px);
            for u in 0..8 {
                for v in 0..8 {
                    let mut s = 0f64;
                    for y in 0..8 {
                        for x in 0..8 {
                            s += px[y][x] as f64
                                * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()
                                * ((2 * y + 1) as f64 * v as f64 * std::f64::consts::PI / 16.0).cos();
                        }
                    }
                    let cu = if u == 0 { 0.5f64.sqrt() } else { 1.0 };
                    let cv = if v == 0 { 0.5f64.sqrt() } else { 1.0 };
                    let want = s * cu * cv / 4.0;
                    let got = f[u][v] as f64 / (8.0 * aan_scale(u) * aan_scale(v));
                    assert!((want - got).abs() < 0.01, "u{u} v{v}: {want} vs {got}");
                }
            }
        }
    }
}
