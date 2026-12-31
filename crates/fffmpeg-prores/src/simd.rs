//! What the compiler does not find by itself.
#![allow(unsafe_code)]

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
            if i % 4 < 2 { _mm_unpacklo_epi16(x, y) } else { _mm_unpackhi_epi16(x, y) }
        });
        // a: rows (0,2), (1,3) low, then high, of each half
        let b: [__m128i; 8] = std::array::from_fn(|i| {
            let base = i / 4 * 4 + i % 4 / 2 * 2;
            let (x, y) = (a[base], a[base + 1]);
            if i % 2 == 0 { _mm_unpacklo_epi16(x, y) } else { _mm_unpackhi_epi16(x, y) }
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

#[cfg(test)]
mod tests {
    #[test]
    fn transposed() {
        let mut m: [[i16; 8]; 8] = std::array::from_fn(|i| std::array::from_fn(|j| (i * 8 + j) as i16));
        super::transpose(&mut m);
        assert_eq!(m, std::array::from_fn(|i| std::array::from_fn(|j| (j * 8 + i) as i16)));
    }
}
