//! Forward and inverse 8x8 DCT.
//!
//! Both transforms are written as a 1-D pass over eight "lanes" (`[T; 8]` arrays) so the
//! compiler vectorises them; blocks are kept transposed between the entropy coder and the
//! transform so only a single transpose is needed between the two passes.

/// Weights of the inverse transform: `cos(k * pi / 16) * sqrt(2)` in 14 bit fixed point
/// (the fourth one below 2^14, so that the DC path cannot overflow 16 bits).
const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;

/// Whether a row that only has a DC term is that times eight. `W4` being one short of 2^14,
/// this differs in the last bit from the full sum. Measured on the pictures of ffmpeg: its
/// portable transform does so, the one it takes on AArch64 does not. Ours goes with the
/// processor, too, so that the pictures are the same on each.
const DC_ROWS: bool = !cfg!(target_arch = "aarch64");

/// The sums shared by both passes: outputs 0..8 before the final shift. (Damaged files can
/// hold any coefficient: the sums wrap.)
#[inline(always)]
fn idct_sums(x: [i32; 8], bias: i32) -> [i32; 8] {
    let sum = |a: i32, b: i32, c: i32, d: i32| a.wrapping_add(b).wrapping_add(c.wrapping_add(d));
    let a = W4 * x[0] + bias;
    let e = [
        sum(a, W2 * x[2], W4 * x[4], W6 * x[6]),
        sum(a, W6 * x[2], -W4 * x[4], -W2 * x[6]),
        sum(a, -W6 * x[2], -W4 * x[4], W2 * x[6]),
        sum(a, -W2 * x[2], W4 * x[4], -W6 * x[6]),
    ];
    let o = [
        sum(W1 * x[1], W3 * x[3], W5 * x[5], W7 * x[7]),
        sum(W3 * x[1], -W7 * x[3], -W1 * x[5], -W5 * x[7]),
        sum(W5 * x[1], -W1 * x[3], W7 * x[5], W3 * x[7]),
        sum(W7 * x[1], -W5 * x[3], W3 * x[5], -W1 * x[7]),
    ];
    let (up, down) = (|k: usize| e[k].wrapping_add(o[k]), |k: usize| e[k].wrapping_sub(o[k]));
    [up(0), up(1), up(2), up(3), down(3), down(2), down(1), down(0)]
}

/// The horizontal pass over the first index; the eight lanes of the second index are
/// the rows. Results are kept in 16 bits like the transform this reproduces.
#[inline(always)]
fn idct_rows(m: &[[i32; 8]; 8], dc_rows: bool) -> [[i32; 8]; 8] {
    let mut o = [[0i32; 8]; 8];
    for j in 0..8 {
        let x = [m[0][j], m[1][j], m[2][j], m[3][j], m[4][j], m[5][j], m[6][j], m[7][j]];
        let s = idct_sums(x, 1 << (ROW_SHIFT - 1));
        for k in 0..8 {
            o[k][j] = (s[k] >> ROW_SHIFT) as i16 as i32;
        }
    }
    if dc_rows {
        let mut rest = [0; 8];
        for row in &m[1..] {
            for j in 0..8 {
                rest[j] |= row[j];
            }
        }
        for o in &mut o {
            for j in 0..8 {
                o[j] = if rest[j] == 0 { (m[0][j] << 3) as i16 as i32 } else { o[j] };
            }
        }
    }
    o
}

/// The vertical pass over the first index (lanes = columns), clipped to samples.
#[inline(always)]
fn idct_cols(m: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    let mut o = [[0u8; 8]; 8];
    for j in 0..8 {
        let x = [m[0][j], m[1][j], m[2][j], m[3][j], m[4][j], m[5][j], m[6][j], m[7][j]];
        // the rounding term is folded into the DC input, in whole units of it
        let s = idct_sums(x, W4 * ((1 << (COL_SHIFT - 1)) / W4));
        for k in 0..8 {
            o[k][j] = (s[k] >> COL_SHIFT).clamp(0, 255) as u8;
        }
    }
    for (y, row) in o.iter().enumerate() {
        out[y * stride..y * stride + 8].copy_from_slice(row);
    }
}

/// The level shift of 8-bit samples, as a DC term: 128 * 8.
const DC_LEVEL: i32 = 1024;

/// Dequantisation table for [`idct_block`]: the quantisation steps laid out transposed
/// (index = column * 8 + row). `quant_zigzag` is the table as transmitted in a DQT segment.
pub fn idct_multipliers(quant_zigzag: &[u16; 64]) -> [i32; 64] {
    let mut m = [0i32; 64];
    for k in 0..64 {
        m[crate::tables::ZIGZAG_T[k] as usize] = quant_zigzag[k] as i32;
    }
    m
}

#[inline(always)]
fn idct_dc(coef: &[i16; 64], q: &[i32; 64], out: &mut [u8], stride: usize) {
    let dc = (coef[0] as i32 * q[0] + DC_LEVEL) as i16 as i32;
    let row = if DC_ROWS { dc << 3 } else { (W4 * dc + (1 << (ROW_SHIFT - 1))) >> ROW_SHIFT } as i16 as i32;
    let v = ((W4 * (row + (1 << (COL_SHIFT - 1)) / W4)) >> COL_SHIFT).clamp(0, 255) as u8;
    for y in 0..8 {
        out[y * stride..y * stride + 8].fill(v);
    }
}

#[inline(always)]
fn idct_full(coef: &[i16; 64], q: &[i32; 64], out: &mut [u8], stride: usize) {
    let mut m = [[0i32; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            m[i][j] = (coef[i * 8 + j] as i32 * q[i * 8 + j]) as i16 as i32;
        }
    }
    m[0][0] = (coef[0] as i32 * q[0] + DC_LEVEL) as i16 as i32;
    // Horizontal pass (first index = column frequency), then vertical.
    let a = idct_rows(&m, DC_ROWS);
    idct_cols(&transpose(&a), out, stride);
}

/// Dequantise and inverse transform one block: the integer transform of ffmpeg's JPEG
/// decoder, bit for bit (samples decode to the same values as with ffmpeg).
///
/// `coef` is stored transposed (index = column * 8 + row), `q` comes from
/// [`idct_multipliers`]. Writes 8 rows of 8 samples into `out` (`stride` bytes apart).
#[inline]
pub fn idct_block(coef: &[i16; 64], q: &[i32; 64], out: &mut [u8], stride: usize) {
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
/// (an upper bound is fine).
#[inline]
pub fn idct_block_hint(coef: &[i16; 64], last: u8, q: &[i32; 64], out: &mut [u8], stride: usize) {
    if last == 0 {
        idct_dc(coef, q, out, stride);
    } else {
        idct_full(coef, q, out, stride);
    }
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
            assert_eq!(a, b);
            assert_eq!(a, c);
        }
    }

    /// The DC shortcut is the full transform of a DC-only block.
    #[test]
    fn idct_dc_shortcut_is_exact() {
        let q = idct_multipliers(&[5u16; 64]);
        for dc in -300i16..=300 {
            let mut coef = [0i16; 64];
            coef[0] = dc;
            let (mut a, mut b) = ([0u8; 64], [0u8; 64]);
            idct_dc(&coef, &q, &mut a, 8);
            idct_full(&coef, &q, &mut b, 8);
            assert_eq!(a, b, "dc {dc}");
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
