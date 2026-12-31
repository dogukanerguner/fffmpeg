//! What the compiler does not find by itself.
#![allow(unsafe_code)]
use crate::code::Quantiser;

/// Transpose a block.
#[inline(always)]
pub fn transpose(m: &mut [[i16; 8]; 8]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON belongs to every AArch64 processor; the loads and stores are of whole rows.
    unsafe {
        use std::arch::aarch64::*;
        let r: [int16x8_t; 8] = std::array::from_fn(|i| vld1q_s16(m[i].as_ptr()));
        let a: [int32x4_t; 8] = std::array::from_fn(|i| {
            let (x, y) = (r[i / 2 * 2], r[i / 2 * 2 + 1]);
            vreinterpretq_s32_s16(if i % 2 == 0 { vtrn1q_s16(x, y) } else { vtrn2q_s16(x, y) })
        });
        let b: [int64x2_t; 8] = std::array::from_fn(|i| {
            let (x, y) = (a[i / 4 * 4 + i % 2], a[i / 4 * 4 + i % 2 + 2]);
            vreinterpretq_s64_s32(if i % 4 < 2 { vtrn1q_s32(x, y) } else { vtrn2q_s32(x, y) })
        });
        for i in 0..8 {
            let (x, y) = (b[i % 4], b[i % 4 + 4]);
            let v = if i < 4 { vtrn1q_s64(x, y) } else { vtrn2q_s64(x, y) };
            vst1q_s16(m[i].as_mut_ptr(), vreinterpretq_s16_s64(v));
        }
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 belongs to every x86-64 processor; the loads and stores are of whole rows.
    unsafe {
        use std::arch::x86_64::*;
        let r: [__m128i; 8] = std::array::from_fn(|i| _mm_loadu_si128(m[i].as_ptr().cast()));
        let a: [__m128i; 8] = std::array::from_fn(|i| {
            let (x, y) = (r[i / 4 * 4 + i % 2], r[i / 4 * 4 + i % 2 + 2]);
            if i % 4 < 2 {
                _mm_unpacklo_epi16(x, y)
            } else {
                _mm_unpackhi_epi16(x, y)
            }
        });
        // a: rows (0,2), (1,3) low, then high, of each half
        let b: [__m128i; 8] = std::array::from_fn(|i| {
            let base = i / 4 * 4 + i % 4 / 2 * 2;
            let (x, y) = (a[base], a[base + 1]);
            if i % 2 == 0 {
                _mm_unpacklo_epi16(x, y)
            } else {
                _mm_unpackhi_epi16(x, y)
            }
        });
        for i in 0..8 {
            let (x, y) = (b[i / 2], b[i / 2 + 4]);
            let v = if i % 2 == 0 { _mm_unpacklo_epi64(x, y) } else { _mm_unpackhi_epi64(x, y) };
            _mm_storeu_si128(m[i].as_mut_ptr().cast(), v);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for i in 0..8 {
        for j in 0..i {
            (m[i][j], m[j][i]) = (m[j][i], m[i][j]);
        }
    }
}

/// [`crate::idct::block`]
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn inverse(coeffs: &[i16; 64], d: &crate::idct::Depth, out: &mut [u8], stride: usize) {
    use std::arch::aarch64::*;
    assert!(stride < 1 << 24 && out.len() >= stride * 7 + 16);

    /// The lower and the upper four of eight sums.
    type Sums = (int32x4_t, int32x4_t);

    #[inline(always)]
    unsafe fn transposed(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
        let a: [int32x4_t; 8] = std::array::from_fn(|i| {
            let (x, y) = (r[i / 2 * 2], r[i / 2 * 2 + 1]);
            vreinterpretq_s32_s16(if i % 2 == 0 { vtrn1q_s16(x, y) } else { vtrn2q_s16(x, y) })
        });
        let b: [int64x2_t; 8] = std::array::from_fn(|i| {
            let (x, y) = (a[i / 4 * 4 + i % 2], a[i / 4 * 4 + i % 2 + 2]);
            vreinterpretq_s64_s32(if i % 4 < 2 { vtrn1q_s32(x, y) } else { vtrn2q_s32(x, y) })
        });
        std::array::from_fn(|i| {
            let (x, y) = (b[i % 4], b[i % 4 + 4]);
            vreinterpretq_s16_s64(if i < 4 { vtrn1q_s64(x, y) } else { vtrn2q_s64(x, y) })
        })
    }

    #[inline(always)]
    unsafe fn add(a: Sums, b: Sums) -> Sums {
        (vaddq_s32(a.0, b.0), vaddq_s32(a.1, b.1))
    }
    #[inline(always)]
    unsafe fn sub(a: Sums, b: Sums) -> Sums {
        (vsubq_s32(a.0, b.0), vsubq_s32(a.1, b.1))
    }

    /// One pass with the constants of ten bits, which fit in 16.
    #[inline(always)]
    unsafe fn narrow(a: [int16x8_t; 8], c: int16x8_t, round: int32x4_t) -> [Sums; 8] {
        macro_rules! times {
            ($to:expr, $v:expr, $mul:ident, $mul_high:ident, $k:literal) => {
                ($mul::<$k>($to.0, vget_low_s16($v), c), $mul_high::<$k>($to.1, $v, c))
            };
        }
        macro_rules! plus {
            ($to:expr, $v:expr, $k:literal) => {
                times!($to, $v, vmlal_laneq_s16, vmlal_high_laneq_s16, $k)
            };
        }
        macro_rules! minus {
            ($to:expr, $v:expr, $k:literal) => {
                times!($to, $v, vmlsl_laneq_s16, vmlsl_high_laneq_s16, $k)
            };
        }
        let (base, zero) = ((round, round), (vdupq_n_s32(0), vdupq_n_s32(0)));
        let base = plus!(base, a[0], 4);
        let (p, q) = (plus!(base, a[4], 4), minus!(base, a[4], 4));
        let r = plus!(plus!(zero, a[2], 2), a[6], 6);
        let s = minus!(plus!(zero, a[2], 6), a[6], 2);
        let even = [add(p, r), add(q, s), sub(q, s), sub(p, r)];
        let odd = [
            plus!(plus!(plus!(plus!(zero, a[1], 1), a[3], 3), a[5], 5), a[7], 7),
            minus!(minus!(minus!(plus!(zero, a[1], 3), a[3], 7), a[5], 1), a[7], 5),
            plus!(plus!(minus!(plus!(zero, a[1], 5), a[3], 1), a[5], 7), a[7], 3),
            minus!(plus!(minus!(plus!(zero, a[1], 7), a[3], 5), a[5], 3), a[7], 1),
        ];
        std::array::from_fn(|i| if i < 4 { add(even[i], odd[i]) } else { sub(even[7 - i], odd[7 - i]) })
    }

    /// The same with those of twelve bits, which do not.
    #[inline(always)]
    unsafe fn wide(a: [int16x8_t; 8], c: [int32x4_t; 2], round: int32x4_t) -> [Sums; 8] {
        let a: [Sums; 8] = a.map(|v| (vmovl_s16(vget_low_s16(v)), vmovl_high_s16(v)));
        macro_rules! plus {
            ($to:expr, $v:expr, $h:literal, $k:literal) => {
                (vmlaq_laneq_s32::<$k>($to.0, $v.0, c[$h]), vmlaq_laneq_s32::<$k>($to.1, $v.1, c[$h]))
            };
        }
        macro_rules! minus {
            ($to:expr, $v:expr, $h:literal, $k:literal) => {
                (vmlsq_laneq_s32::<$k>($to.0, $v.0, c[$h]), vmlsq_laneq_s32::<$k>($to.1, $v.1, c[$h]))
            };
        }
        let (base, zero) = ((round, round), (vdupq_n_s32(0), vdupq_n_s32(0)));
        let base = plus!(base, a[0], 1, 0);
        let (p, q) = (plus!(base, a[4], 1, 0), minus!(base, a[4], 1, 0));
        let r = plus!(plus!(zero, a[2], 0, 2), a[6], 1, 2);
        let s = minus!(plus!(zero, a[2], 1, 2), a[6], 0, 2);
        let even = [add(p, r), add(q, s), sub(q, s), sub(p, r)];
        let odd = [
            plus!(plus!(plus!(plus!(zero, a[1], 0, 1), a[3], 0, 3), a[5], 1, 1), a[7], 1, 3),
            minus!(minus!(minus!(plus!(zero, a[1], 0, 3), a[3], 1, 3), a[5], 0, 1), a[7], 1, 1),
            plus!(plus!(minus!(plus!(zero, a[1], 1, 1), a[3], 0, 1), a[5], 1, 3), a[7], 0, 3),
            minus!(plus!(minus!(plus!(zero, a[1], 1, 3), a[3], 1, 1), a[5], 0, 3), a[7], 0, 1),
        ];
        std::array::from_fn(|i| if i < 4 { add(even[i], odd[i]) } else { sub(even[7 - i], odd[7 - i]) })
    }

    // SAFETY: NEON belongs to every AArch64 processor. The loads are of whole rows of the
    // arrays, the stores inside `out` as checked above.
    unsafe {
        let a: [int16x8_t; 8] = std::array::from_fn(|k| vld1q_s16(coeffs[k * 8..][..8].as_ptr()));
        let round = vdupq_n_s32(d.round);
        let rows: [int16x8_t; 8] = if d.first == 15 {
            let c = vld1q_s16(d.c.map(|c| c as i16).as_ptr());
            let t = narrow(a, c, vdupq_n_s32(0));
            let t = t.map(|v| vrshrn_high_n_s32::<15>(vrshrn_n_s32::<15>(v.0), v.1));
            let t = narrow(transposed(t), c, round);
            t.map(|v| {
                let v = vuzp2q_s16(vreinterpretq_s16_s32(v.0), vreinterpretq_s16_s32(v.1));
                vshrq_n_s16::<2>(v)
            })
        } else {
            let c = [vld1q_s32(d.c[..4].as_ptr()), vld1q_s32(d.c[4..].as_ptr())];
            let t = wide(a, c, vdupq_n_s32(1 << 15));
            // rows with nothing but the first coefficient are rounded exactly
            let more = (2..8).fold(a[1], |m, k| vorrq_s16(m, a[k]));
            let alone = vceqzq_s16(more);
            let first = vrshrq_n_s16::<1>(a[0]);
            let t = t.map(|v| {
                let v = vuzp2q_s16(vreinterpretq_s16_s32(v.0), vreinterpretq_s16_s32(v.1));
                vbslq_s16(alone, first, v)
            });
            let t = wide(transposed(t), c, round);
            t.map(|v| {
                let v = vuzp2q_s16(vreinterpretq_s16_s32(v.0), vreinterpretq_s16_s32(v.1));
                vshrq_n_s16::<1>(v)
            })
        };
        let middle = vdupq_n_s16(d.middle as i16);
        let (least, most) = (vdupq_n_s16(crate::idct::LEAST as i16), vdupq_n_s16(d.most as i16));
        for (y, v) in rows.into_iter().enumerate() {
            let v = vminq_s16(vmaxq_s16(vqaddq_s16(v, middle), least), most);
            vst1q_u8(out.as_mut_ptr().add(y * stride), vreinterpretq_u8_s16(v));
        }
    }
}

/// Divide coefficients by their step sizes: `(|c| + bias) / step` with the sign of `c`.
#[inline(always)]
pub fn quantise(coeffs: &[i16], q: &Quantiser, out: &mut [i16]) {
    let blocks = coeffs.len() / 64;
    if blocks == 0 {
        return;
    }
    let runs = coeffs.chunks_exact(blocks).zip(out.chunks_exact_mut(blocks));
    for (n, (from, to)) in runs.enumerate().take(64) {
        let (recip, bias) = (u32::from(q.recip[n]), q.bias[n]);
        for (c, to) in from.iter().zip(to) {
            let v = u32::from(c.unsigned_abs().wrapping_add(bias)) * recip >> 16;
            let v = (v as u16 >> q.shift) as i16;
            *to = if *c < 0 { v.wrapping_neg() } else { v };
        }
    }
}

/// How many of the levels are not zero, and how many binary digits they have together. `first`
/// blocks; the coefficients are those from the second place on.
#[inline(always)]
pub fn measure(coeffs: &[i16], q: &Quantiser, blocks: usize) -> (u32, u32) {
    let (mut count, mut digits) = (0u32, 0u32);
    if blocks == 0 {
        return (0, 0);
    }
    for (n, from) in coeffs.chunks_exact(blocks).enumerate().take(63) {
        let (recip, bias) = (u32::from(q.recip[n + 1]), q.bias[n + 1]);
        let (mut c1, mut d1) = (0u16, 0u16);
        for c in from {
            let v = u32::from(c.unsigned_abs().wrapping_add(bias)) * recip >> 16;
            let d = 16 - (v as u16 >> q.shift).leading_zeros() as u16;
            c1 += u16::from(d != 0);
            d1 += d;
        }
        count += u32::from(c1);
        digits += u32::from(d1);
    }
    (count, digits)
}

/// A bit for each level that is not zero, the first one lowest.
#[inline(always)]
pub fn not_zero(levels: &[i16; 64]) -> u64 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON belongs to every AArch64 processor; the loads are inside the array.
    unsafe {
        use std::arch::aarch64::*;
        let bits = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let two = |i: usize| {
            let (a, b) = (vld1q_s16(levels[i * 16..][..8].as_ptr()), vld1q_s16(levels[i * 16 + 8..][..8].as_ptr()));
            let (a, b) = (vtstq_s16(a, a), vtstq_s16(b, b));
            vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)), bits)
        };
        let (a, b) = (vpaddq_u8(two(0), two(1)), vpaddq_u8(two(2), two(3)));
        let v = vpaddq_u8(a, b);
        let v = vpaddq_u8(v, v);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(v))
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 belongs to every x86-64 processor; the loads are inside the array.
    unsafe {
        use std::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let two = |i: usize| {
            let load = |at: usize| _mm_cmpeq_epi16(_mm_loadu_si128(levels[at..][..8].as_ptr().cast()), zero);
            u64::from(_mm_movemask_epi8(_mm_packs_epi16(load(i * 16), load(i * 16 + 8))) as u32)
        };
        !(two(0) | two(1) << 16 | two(2) << 32 | two(3) << 48)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    levels.iter().enumerate().fold(0, |m, (i, &v)| m | u64::from(v != 0) << i)
}

#[cfg(test)]
mod tests {
    #[test]
    fn places_of_levels() {
        for i in 0..64 {
            let mut l = [0; 64];
            l[i] = -3;
            l[63 - i] = 256;
            assert_eq!(super::not_zero(&l), 1 << i | 1 << (63 - i));
        }
        assert_eq!(super::not_zero(&[0; 64]), 0);
    }

    #[test]
    fn transposed() {
        let mut m: [[i16; 8]; 8] = std::array::from_fn(|i| std::array::from_fn(|j| (i * 8 + j) as i16));
        super::transpose(&mut m);
        assert_eq!(m, std::array::from_fn(|i| std::array::from_fn(|j| (j * 8 + i) as i16)));
    }
}
