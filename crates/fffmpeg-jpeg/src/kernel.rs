//! The encoder's per-block kernel: sample load, level shift / range expansion, forward
//! DCT, quantisation and the zigzag-ordered non-zero bitmap.
//!
//! There are two implementations of the same arithmetic: a portable one built on
//! [`crate::dct::fdct_block`] and a NEON one for AArch64. Every operation is an IEEE
//! single precision add / subtract / multiply (never fused) or an exact integer step, in
//! the same order in both, so the two produce bit-identical output (see the tests).
//!
//! Samples enter the transform as exact small integers (`sample - 128`). A limited
//! ("TV") range source is expanded to full range without touching the samples: the DCT
//! is linear, so the gain is folded into the reciprocal quantisation table and the
//! offset into the DC term.

use crate::dct::fdct_block;
use crate::tables::ZIGZAG_T_INV;

/// Samples of one block as rows of bytes.
pub type RawBlock = [[u8; 8]; 8];

/// Quantise one block.
///
/// * `raw` - the samples. They are level shifted by 128 before the transform.
/// * `recip` - reciprocal quantisation steps in the transposed layout of
///   [`fdct_block`] with the AAN scale factors (and any sample gain) folded in.
/// * `dc_offset` - added to the scaled DC term before rounding: a constant sample offset
///   only moves the DC coefficient, so range expansion costs nothing per sample.
/// * `bias` - rounding offset for the AC coefficients (0.5 = round to nearest).
///
/// Writes the quantised coefficients to `q` (transposed layout; the DC slot is not
/// meaningful and blocks of a single value leave `q` untouched) and returns the
/// quantised DC value plus a bitmap of the non-zero AC coefficients indexed by zigzag
/// position (bit 0 is always clear).
#[inline(always)]
pub fn fdct_quant(raw: &RawBlock, recip: &[f32; 64], dc_offset: f32, bias: f32, q: &mut [i16; 64]) -> (i32, u64) {
    if let Some(dc) = flat_dc(raw, recip, dc_offset) {
        return (dc, 0);
    }
    fdct_quant_fast(raw, recip, dc_offset, bias, q)
}

#[inline(always)]
fn round_dc(dcx: f32) -> i32 {
    ((dcx + 0.5f32.copysign(dcx)) as i32).clamp(-1024, 1023)
}

/// Blocks of one single value are common in synthetic and screen content. Their
/// transform is known in closed form: the AAN passes only double the value (exact in
/// floating point) and every difference is exactly zero, so the DC term is `64 * value`
/// and all AC terms vanish - the same bits the full transform produces.
#[inline(always)]
fn flat_dc(raw: &RawBlock, recip: &[f32; 64], dc_offset: f32) -> Option<i32> {
    let first = u64::from_le_bytes(raw[0]);
    if first != (raw[0][0] as u64).wrapping_mul(0x0101_0101_0101_0101) {
        return None;
    }
    let mut diff = 0u64;
    for r in &raw[1..] {
        diff |= u64::from_le_bytes(*r) ^ first;
    }
    if diff != 0 {
        return None;
    }
    Some(round_dc(((raw[0][0] as i32 - 128) * 64) as f32 * recip[0] + dc_offset))
}

/// Portable implementation of [`fdct_quant`] without the flat block shortcut.
#[inline(always)]
pub fn fdct_quant_scalar(
    raw: &RawBlock,
    recip: &[f32; 64],
    dc_offset: f32,
    bias: f32,
    q: &mut [i16; 64],
) -> (i32, u64) {
    let mut px = [[0f32; 8]; 8];
    for y in 0..8 {
        for x in 0..8 {
            px[y][x] = (raw[y][x] as i32 - 128) as f32;
        }
    }
    let f = fdct_block(&px);
    let mut nz = [0u8; 64];
    for i in 0..8 {
        for j in 0..8 {
            let x = f[i][j] * recip[i * 8 + j];
            let r = ((x + bias.copysign(x)) as i32).clamp(-1023, 1023);
            q[i * 8 + j] = r as i16;
            nz[i * 8 + j] = (r != 0) as u8;
        }
    }
    let dc = round_dc(f[0][0] * recip[0] + dc_offset);
    // Non-zero bitmap in block layout, then permuted into zigzag order.
    let mut nat = 0u64;
    for r in 0..8 {
        let w = u64::from_le_bytes([
            nz[r * 8],
            nz[r * 8 + 1],
            nz[r * 8 + 2],
            nz[r * 8 + 3],
            nz[r * 8 + 4],
            nz[r * 8 + 5],
            nz[r * 8 + 6],
            nz[r * 8 + 7],
        ]);
        nat |= (w.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (r * 8);
    }
    nat &= !1;
    let mut zz = 0u64;
    while nat != 0 {
        zz |= 1u64 << ZIGZAG_T_INV[nat.trailing_zeros() as usize];
        nat &= nat - 1;
    }
    (dc, zz)
}

/// [`fdct_quant`] without the flat block shortcut, on the fastest path of this target.
#[doc(hidden)]
#[inline(always)]
pub fn fdct_quant_fast(raw: &RawBlock, recip: &[f32; 64], dc_offset: f32, bias: f32, q: &mut [i16; 64]) -> (i32, u64) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::fdct_quant(raw, recip, dc_offset, bias, q)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        fdct_quant_scalar(raw, recip, dc_offset, bias, q)
    }
}

/// Zigzag position -> transposed coefficient index, as the four index vectors of a
/// 64 byte table lookup.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static ZIGZAG_T_BYTES: [u8; 64] = crate::tables::ZIGZAG_T;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    //! SAFETY (whole module): every `unsafe` block below only calls NEON intrinsics,
    //! which are sound to execute because this module is compiled solely when the
    //! `neon` target feature is statically enabled; the few that take pointers are
    //! given pointers into arrays whose length is checked at the call site.
    use super::{round_dc, RawBlock, ZIGZAG_T_BYTES};
    use core::arch::aarch64::*;

    type V = float32x4_t;

    /// One AAN forward pass across the first index; the same operations in the same
    /// order as `dct::fdct_pass`, four lanes at a time.
    #[inline(always)]
    fn pass(d: &[V; 8]) -> [V; 8] {
        // SAFETY: see the module comment.
        unsafe {
            let t0 = vaddq_f32(d[0], d[7]);
            let t7 = vsubq_f32(d[0], d[7]);
            let t1 = vaddq_f32(d[1], d[6]);
            let t6 = vsubq_f32(d[1], d[6]);
            let t2 = vaddq_f32(d[2], d[5]);
            let t5 = vsubq_f32(d[2], d[5]);
            let t3 = vaddq_f32(d[3], d[4]);
            let t4 = vsubq_f32(d[3], d[4]);
            // even part
            let t10 = vaddq_f32(t0, t3);
            let t13 = vsubq_f32(t0, t3);
            let t11 = vaddq_f32(t1, t2);
            let t12 = vsubq_f32(t1, t2);
            let o0 = vaddq_f32(t10, t11);
            let o4 = vsubq_f32(t10, t11);
            let z1 = vmulq_n_f32(vaddq_f32(t12, t13), 0.707_106_77);
            let o2 = vaddq_f32(t13, z1);
            let o6 = vsubq_f32(t13, z1);
            // odd part
            let t10 = vaddq_f32(t4, t5);
            let t11 = vaddq_f32(t5, t6);
            let t12 = vaddq_f32(t6, t7);
            let z5 = vmulq_n_f32(vsubq_f32(t10, t12), 0.382_683_43);
            let z2 = vaddq_f32(vmulq_n_f32(t10, 0.541_196_1), z5);
            let z4 = vaddq_f32(vmulq_n_f32(t12, 1.306_563), z5);
            let z3 = vmulq_n_f32(t11, 0.707_106_77);
            let z11 = vaddq_f32(t7, z3);
            let z13 = vsubq_f32(t7, z3);
            [o0, vaddq_f32(z11, z4), o2, vsubq_f32(z13, z2), o4, vaddq_f32(z13, z2), o6, vsubq_f32(z11, z4)]
        }
    }

    #[inline(always)]
    fn transpose4(r0: V, r1: V, r2: V, r3: V) -> [V; 4] {
        // SAFETY: see the module comment.
        unsafe {
            let t0 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1));
            let t1 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
            let t2 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3));
            let t3 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));
            [
                vreinterpretq_f32_f64(vtrn1q_f64(t0, t2)),
                vreinterpretq_f32_f64(vtrn1q_f64(t1, t3)),
                vreinterpretq_f32_f64(vtrn2q_f64(t0, t2)),
                vreinterpretq_f32_f64(vtrn2q_f64(t1, t3)),
            ]
        }
    }

    #[inline(always)]
    pub(super) fn fdct_quant(
        raw: &RawBlock,
        recip: &[f32; 64],
        dc_offset: f32,
        bias: f32,
        q: &mut [i16; 64],
    ) -> (i32, u64) {
        // SAFETY: see the module comment; `recip`, `q` and the zigzag table hold 64
        // elements and are accessed at offsets `i * 8 .. i * 8 + 8` with `i < 8`
        // (`k * 16 .. k * 16 + 16` with `k < 4` for the byte table).
        unsafe {
            // ---- load: rows of eight level shifted samples as two f32x4 halves ----
            let zero = vdupq_n_f32(0.0);
            let mut lo = [zero; 8];
            let mut hi = [zero; 8];
            let shift = vdup_n_u8(128);
            for y in 0..8 {
                let v = vcreate_u8(u64::from_le_bytes(raw[y]));
                let s = vreinterpretq_s16_u16(vsubl_u8(v, shift));
                lo[y] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s)));
                hi[y] = vcvtq_f32_s32(vmovl_high_s16(s));
            }
            // ---- vertical pass, transpose, horizontal pass ----
            let (alo, ahi) = (pass(&lo), pass(&hi));
            let tl = transpose4(alo[0], alo[1], alo[2], alo[3]);
            let bl = transpose4(alo[4], alo[5], alo[6], alo[7]);
            let tr = transpose4(ahi[0], ahi[1], ahi[2], ahi[3]);
            let br = transpose4(ahi[4], ahi[5], ahi[6], ahi[7]);
            let flo = pass(&[tl[0], tl[1], tl[2], tl[3], tr[0], tr[1], tr[2], tr[3]]);
            let fhi = pass(&[bl[0], bl[1], bl[2], bl[3], br[0], br[1], br[2], br[3]]);
            // ---- quantise ----
            let sign = vdupq_n_u32(0x8000_0000);
            let bias_bits = vdupq_n_u32(bias.to_bits());
            let (qmax, qmin) = (vdupq_n_s16(1023), vdupq_n_s16(-1023));
            let mut masks = [vdup_n_u8(0); 8];
            let mut dcx = 0f32;
            for i in 0..8 {
                let r0 = vld1q_f32(recip.as_ptr().add(i * 8));
                let r1 = vld1q_f32(recip.as_ptr().add(i * 8 + 4));
                let x0 = vmulq_f32(flo[i], r0);
                let x1 = vmulq_f32(fhi[i], r1);
                if i == 0 {
                    dcx = vgetq_lane_f32::<0>(x0);
                }
                // bias with the sign of x (`copysign`)
                let b0 = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(x0), sign), bias_bits));
                let b1 = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(x1), sign), bias_bits));
                let i0 = vcvtq_s32_f32(vaddq_f32(x0, b0));
                let i1 = vcvtq_s32_f32(vaddq_f32(x1, b1));
                let row = vmaxq_s16(vminq_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1)), qmax), qmin);
                vst1q_s16(q.as_mut_ptr().add(i * 8), row);
                masks[i] = vmovn_u16(vtstq_s16(row, row));
            }
            // ---- non-zero bitmap in zigzag order ----
            let table = uint8x16x4_t(
                vcombine_u8(masks[0], masks[1]),
                vcombine_u8(masks[2], masks[3]),
                vcombine_u8(masks[4], masks[5]),
                vcombine_u8(masks[6], masks[7]),
            );
            let weights = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
            let mut z = [vdupq_n_u8(0); 4];
            for (k, z) in z.iter_mut().enumerate() {
                let idx = vld1q_u8(ZIGZAG_T_BYTES.as_ptr().add(k * 16));
                *z = vandq_u8(vqtbl4q_u8(table, idx), weights);
            }
            // Three rounds of pairwise adds fold every eight bytes into one bitmap byte.
            let s = vpaddq_u8(vpaddq_u8(z[0], z[1]), vpaddq_u8(z[2], z[3]));
            let zz = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(s, s)));
            (round_dc(dcx + dc_offset), zz & !1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 33) as u32
    }

    fn recip_table(st: &mut u64, max_q: u32) -> [f32; 64] {
        let mut r = [0f32; 64];
        for n in 0..64 {
            let (row, col) = (n / 8, n % 8);
            let q = 1 + rng(st) % max_q;
            r[col * 8 + row] =
                (1.0 / (q as f64 * crate::dct::aan_scale(col) * crate::dct::aan_scale(row) * 8.0)) as f32;
        }
        r
    }

    fn random_block(st: &mut u64, kind: u32) -> RawBlock {
        let mut b = [[0u8; 8]; 8];
        let base = rng(st) % 256;
        for (y, row) in b.iter_mut().enumerate() {
            for (x, p) in row.iter_mut().enumerate() {
                *p = match kind % 6 {
                    0 => (rng(st) % 256) as u8,
                    1 => (base as i32 + (rng(st) % 7) as i32 - 3).clamp(0, 255) as u8,
                    2 => (base as usize + x * 9 + y * 5).min(255) as u8,
                    3 => {
                        if (x + y) % 2 == 0 {
                            0
                        } else {
                            255
                        }
                    }
                    4 => base as u8,
                    _ => {
                        if x > 3 {
                            base as u8
                        } else {
                            (rng(st) % 256) as u8
                        }
                    }
                };
            }
        }
        b
    }

    /// The fast path of this target, the flat block shortcut and the portable code all
    /// produce the same bits.
    #[test]
    fn paths_are_bit_identical() {
        let mut st = 42u64;
        let mut flats = 0;
        for iter in 0..30_000u32 {
            let max_q = [1, 4, 30, 255][(iter % 4) as usize];
            let mut recip = recip_table(&mut st, max_q);
            let bias = [0.5f32, 0.37, 0.0, 0.25][(iter / 4 % 4) as usize];
            // sample gain and offset of the limited range luma / chroma mappings
            let (gain, dc_offset) =
                [(1.0f32, 0.0f32), (255.0 / 219.0, 154.3 * recip[0]), (255.0 / 224.0, -7.5)][(iter % 3) as usize];
            for r in recip.iter_mut() {
                *r *= gain;
            }
            let raw = random_block(&mut st, iter);
            let (mut qa, mut qb, mut qc) = ([0i16; 64], [0i16; 64], [0i16; 64]);
            let a = fdct_quant_scalar(&raw, &recip, dc_offset, bias, &mut qa);
            let b = fdct_quant_fast(&raw, &recip, dc_offset, bias, &mut qb);
            assert_eq!(a, b, "dc / bitmap differ (iteration {iter})");
            assert_eq!(qa, qb, "coefficients differ (iteration {iter})");
            let c = fdct_quant(&raw, &recip, dc_offset, bias, &mut qc);
            assert_eq!(a, c, "shortcut differs (iteration {iter})");
            if flat_dc(&raw, &recip, dc_offset).is_none() {
                assert_eq!(qa, qc);
            } else {
                flats += 1;
            }
            // the bitmap describes exactly the non-zero AC coefficients
            for k in 1..64 {
                assert_eq!(a.1 >> k & 1 == 1, qa[crate::tables::ZIGZAG_T[k] as usize] != 0);
            }
            assert_eq!(a.1 & 1, 0);
        }
        assert!(flats > 1000);
    }

    #[test]
    fn flat_blocks_take_the_shortcut() {
        let recip = recip_table(&mut 7, 8);
        for v in 0..=255u8 {
            let raw = [[v; 8]; 8];
            for dc_offset in [0.0f32, 19.3, -4.75] {
                let dc = flat_dc(&raw, &recip, dc_offset).expect("flat");
                let mut q = [0i16; 64];
                assert_eq!(fdct_quant_scalar(&raw, &recip, dc_offset, 0.5, &mut q), (dc, 0));
                assert_eq!(fdct_quant_fast(&raw, &recip, dc_offset, 0.5, &mut q), (dc, 0));
            }
        }
        let mut raw = [[9u8; 8]; 8];
        raw[7][7] = 10;
        assert!(flat_dc(&raw, &recip, 0.0).is_none());
        raw[7][7] = 9;
        raw[0][3] = 8;
        assert!(flat_dc(&raw, &recip, 0.0).is_none());
    }
}
