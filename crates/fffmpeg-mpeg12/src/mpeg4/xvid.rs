//! The inverse DCT of Xvid, which ffmpeg takes for the streams that name it: the fast transform of
//! Intel's application note AP-922. Its rounding terms were measured on the pictures of ffmpeg.
//!
//! Blocks are stored transposed (`column * 8 + row`), as for the other transform.

/// `cos(k * pi / 16) * sqrt(2)` with 14 bits, for the rows 0 and 4; the pairs 1 and 7, 2 and 6, 3
/// and 5 have it times `cos(row * pi / 16) * sqrt(2)`, which the second pass then need not do.
/// By weight, then by row.
const WEIGHTS: [[i32; 8]; 7] = {
    let rows = [
        [22725, 21407, 19266, 16384, 12873, 8867, 4520],
        [31521, 29692, 26722, 22725, 17855, 12299, 6270],
        [29692, 27969, 25172, 21407, 16819, 11585, 5906],
        [26722, 25172, 22654, 19266, 15137, 10426, 5315],
    ];
    let which = [0, 1, 2, 3, 0, 3, 2, 1];
    let mut t = [[0; 8]; 7];
    let mut i = 0;
    while i < 56 {
        t[i / 8][i % 8] = rows[which[i % 8]][i / 8];
        i += 1;
    }
    t
};
/// (the one of the first row has the rounding of the second pass in it)
const BIAS: [i32; 8] = [65536, 3597, 2260, 1203, 0, 120, 512, 512];
const ROW_SHIFT: i32 = 11;
const COLUMN_SHIFT: i32 = 6;

/// Tangents of 1, 2 and 3 sixteenths of pi, and half the root of 2, in parts of 2^16 and 2^15.
const T1: i32 = 13036;
const T2: i32 = 27146;
const T3: i32 = 43790;
const HALF_ROOT: i32 = 23170;

type Lanes = [i16; 8];

/// (Damaged streams can hold any coefficient: the sums wrap.)
#[inline(always)]
fn rows(m: &[Lanes; 8]) -> [Lanes; 8] {
    let mut out = [[0; 8]; 8];
    for r in 0..8 {
        let at = |k: usize, w: usize| i32::from(m[k][r]).wrapping_mul(WEIGHTS[w - 1][r]);
        let (a, b) = (at(0, 4).wrapping_add(BIAS[r]), at(4, 4));
        let (c, d) = (at(2, 2).wrapping_add(at(6, 6)), at(2, 6).wrapping_sub(at(6, 2)));
        let (p, q) = (a.wrapping_add(b), a.wrapping_sub(b));
        let even = [p.wrapping_add(c), q.wrapping_add(d), q.wrapping_sub(d), p.wrapping_sub(c)];
        let odd = [
            at(1, 1).wrapping_add(at(3, 3)).wrapping_add(at(5, 5)).wrapping_add(at(7, 7)),
            at(1, 3).wrapping_sub(at(3, 7)).wrapping_sub(at(5, 1)).wrapping_sub(at(7, 5)),
            at(1, 5).wrapping_sub(at(3, 1)).wrapping_add(at(5, 7)).wrapping_add(at(7, 3)),
            at(1, 7).wrapping_sub(at(3, 5)).wrapping_add(at(5, 3)).wrapping_sub(at(7, 1)),
        ];
        for x in 0..4 {
            out[x][r] = (even[x].wrapping_add(odd[x]) >> ROW_SHIFT) as i16;
            out[7 - x][r] = (even[x].wrapping_sub(odd[x]) >> ROW_SHIFT) as i16;
        }
    }
    out
}

/// (16 bits are enough for all that the format allows, and more is limited.)
#[inline(always)]
fn columns(m: &[Lanes; 8]) -> [Lanes; 8] {
    let mut out = [[0; 8]; 8];
    for x in 0..8 {
        let v = |r: usize| m[r][x];
        let (add, sub) = (i16::saturating_add, i16::saturating_sub);
        let high = |v: i16, t: i16| ((i32::from(v) * i32::from(t)) >> 16) as i16;
        let (t1, t2) = (|v: i16| high(v, T1 as i16), |v: i16| high(v, T2 as i16));
        // (3 is more than half of 2^16)
        let t3 = |v: i16| add(high(v, (T3 - 65536) as i16), v);
        let (a, b) = (add(t1(v(7)), v(1)), sub(t1(v(1)), v(7)));
        let (c, d) = (add(t3(v(5)), v(3)), sub(t3(v(3)), v(5)));
        let turned = |v: i16| {
            let h = high(v, HALF_ROOT as i16);
            add(h, h)
        };
        let (e, f) = (sub(a, c), add(b, d));
        let odd = [add(a, c), turned(add(e, f)), turned(sub(e, f)), sub(b, d)];
        let (p, q) = (add(v(0), v(4)), sub(v(0), v(4)));
        let (e, f) = (add(t2(v(6)), v(2)), sub(t2(v(2)), v(6)));
        let even = [add(p, e), add(q, f), sub(q, f), sub(p, e)];
        for r in 0..4 {
            out[r][x] = add(even[r], odd[r]) >> COLUMN_SHIFT;
            out[7 - r][x] = sub(even[r], odd[r]) >> COLUMN_SHIFT;
        }
    }
    out
}

/// Transform a block and store it (`ADD`: add it to what is there), limited to samples. `places`
/// are the places of all coefficients, or-ed.
#[inline(always)]
pub(super) fn reconstruct<const WIDE: bool, const ADD: bool>(
    block: &[i16; 64],
    places: u32,
    out: &mut [u8],
    stride: usize,
) {
    if places == 0 {
        return dc_only::<ADD>(i32::from(block[0]), out, stride);
    }
    #[cfg(target_arch = "x86_64")]
    if WIDE {
        #[allow(unsafe_code)]
        // SAFETY: `WIDE` is only asked for where there is AVX2.
        return unsafe { x86::reconstruct::<ADD>(block, out, stride) };
    }
    let mut m = [[0; 8]; 8];
    for (m, b) in m.iter_mut().zip(block.chunks_exact(8)) {
        for (m, b) in m.iter_mut().zip(b) {
            *m = *b;
        }
    }
    let a = rows(&m);
    let mut t = [[0; 8]; 8];
    for r in 0..8 {
        for x in 0..8 {
            t[r][x] = a[x][r];
        }
    }
    for (line, r) in out.chunks_mut(stride).zip(&columns(&t)) {
        for (o, r) in line[..8].iter_mut().zip(r) {
            *o = (if ADD { i16::from(*o) + r } else { *r }).clamp(0, 255) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// The weights `a` and `b` (from 1 on, negative ones to be subtracted) of all rows side by side,
    /// the rows 0 to 3 in the lower half.
    const fn side_by_side(a: i32, b: i32) -> [i16; 16] {
        const fn weight(w: i32, r: usize) -> i16 {
            if w < 0 {
                -(WEIGHTS[(-w - 1) as usize][r] as i16)
            } else {
                WEIGHTS[(w - 1) as usize][r] as i16
            }
        }
        let mut t = [0; 16];
        let mut r = 0;
        while r < 8 {
            t[2 * r] = weight(a, r);
            t[2 * r + 1] = weight(b, r);
            r += 1;
        }
        t
    }

    /// For the columns (0, 4), (2, 6): the even part; for (1, 3), (5, 7): the odd one.
    static EVEN: [[[i16; 16]; 2]; 2] =
        [[side_by_side(4, 4), side_by_side(4, -4)], [side_by_side(2, 6), side_by_side(6, -2)]];
    static ODD: [[[i16; 16]; 4]; 2] = [
        [side_by_side(1, 3), side_by_side(3, -7), side_by_side(5, -1), side_by_side(7, -5)],
        [side_by_side(5, 7), side_by_side(-1, -5), side_by_side(7, 3), side_by_side(3, -1)],
    ];

    /// The same as the other one.
    ///
    /// # Safety
    /// The processor has AVX2.
    #[inline(always)]
    pub(super) unsafe fn reconstruct<const ADD: bool>(block: &[i16; 64], out: &mut [u8], stride: usize) {
        assert!(stride >= 8 && out.len() >= 7 * stride + 8);
        // SAFETY: `block` has eight times eight values and `out` eight bytes in each of eight rows.
        unsafe {
            let m = |k: usize| _mm_loadu_si128(block.as_ptr().add(k * 8).cast());
            let pair = |a: usize, b: usize| {
                let (a, b) = (m(a), m(b));
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_unpacklo_epi16(a, b)), _mm_unpackhi_epi16(a, b))
            };
            let by = |v: __m256i, w: &[i16; 16]| _mm256_madd_epi16(v, _mm256_loadu_si256(w.as_ptr().cast()));
            let (add, sub) = (|a, b| _mm256_add_epi32(a, b), |a, b| _mm256_sub_epi32(a, b));
            let (m04, m26, m13, m57) = (pair(0, 4), pair(2, 6), pair(1, 3), pair(5, 7));
            let bias = _mm256_loadu_si256(BIAS.as_ptr().cast());
            let (p, q) = (add(by(m04, &EVEN[0][0]), bias), add(by(m04, &EVEN[0][1]), bias));
            let (c, d) = (by(m26, &EVEN[1][0]), by(m26, &EVEN[1][1]));
            let even = [add(p, c), add(q, d), sub(q, d), sub(p, c)];
            let odd = |x: usize| add(by(m13, &ODD[0][x]), by(m57, &ODD[1][x]));
            // the low halves of two columns, side by side
            let two = |a: __m256i, b: __m256i| {
                let (a, b) = (_mm256_srai_epi32::<ROW_SHIFT>(a), _mm256_srai_epi32::<ROW_SHIFT>(b));
                _mm256_blend_epi16::<0xaa>(a, _mm256_slli_epi32::<16>(b))
            };
            let odd = [odd(0), odd(1), odd(2), odd(3)];
            let (x01, x23) =
                (two(add(even[0], odd[0]), add(even[1], odd[1])), two(add(even[2], odd[2]), add(even[3], odd[3])));
            let (x45, x67) =
                (two(sub(even[3], odd[3]), sub(even[2], odd[2])), two(sub(even[1], odd[1]), sub(even[0], odd[0])));
            // rows from these: 0 and 4, 1 and 5, 2 and 6, 3 and 7
            let (a, b) = (_mm256_unpacklo_epi32(x01, x23), _mm256_unpackhi_epi32(x01, x23));
            let (c, d) = (_mm256_unpacklo_epi32(x45, x67), _mm256_unpackhi_epi32(x45, x67));
            let t = [
                _mm256_unpacklo_epi64(a, c),
                _mm256_unpackhi_epi64(a, c),
                _mm256_unpacklo_epi64(b, d),
                _mm256_unpackhi_epi64(b, d),
            ];
            let v = |r: usize| {
                if r < 4 {
                    _mm256_castsi256_si128(t[r])
                } else {
                    _mm256_extracti128_si256::<1>(t[r - 4])
                }
            };
            let (add, sub) = (|a, b| _mm_adds_epi16(a, b), |a, b| _mm_subs_epi16(a, b));
            let high = |v, t: i32| _mm_mulhi_epi16(v, _mm_set1_epi16(t as i16));
            let t3 = |v| add(high(v, T3 - 65536), v);
            let (a, b) = (add(high(v(7), T1), v(1)), sub(high(v(1), T1), v(7)));
            let (c, d) = (add(t3(v(5)), v(3)), sub(t3(v(3)), v(5)));
            let turned = |v| {
                let h = high(v, HALF_ROOT);
                add(h, h)
            };
            let (e, f) = (sub(a, c), add(b, d));
            let odd = [add(a, c), turned(add(e, f)), turned(sub(e, f)), sub(b, d)];
            let (p, q) = (add(v(0), v(4)), sub(v(0), v(4)));
            let (e, f) = (add(high(v(6), T2), v(2)), sub(high(v(2), T2), v(6)));
            let even = [add(p, e), add(q, f), sub(q, f), sub(p, e)];
            for r in 0..8 {
                let v = if r < 4 { add(even[r], odd[r]) } else { sub(even[7 - r], odd[7 - r]) };
                let v = _mm_srai_epi16::<COLUMN_SHIFT>(v);
                let to: *mut __m128i = out.as_mut_ptr().add(r * stride).cast();
                let v = if ADD { _mm_add_epi16(v, _mm_cvtepu8_epi16(_mm_loadl_epi64(to))) } else { v };
                _mm_storel_epi64(to, _mm_packus_epi16(v, v));
            }
        }
    }

    #[cfg(test)]
    #[test]
    fn it_is_the_same_transform() {
        if !crate::wide() {
            return;
        }
        #[target_feature(enable = "avx2")]
        fn wide<const ADD: bool>(block: &[i16; 64], out: &mut [u8]) {
            super::reconstruct::<true, ADD>(block, 63, out, 9)
        }
        let mut s = 5u32;
        let mut noise = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as i16
        };
        for round in 0..4000 {
            // (from small ones to anything)
            let block: [i16; 64] = std::array::from_fn(|_| if noise() & 3 > 0 { 0 } else { noise() >> (round % 12) });
            let from: [u8; 72] = std::array::from_fn(|_| noise() as u8);
            let (mut a, mut b) = (from, from);
            super::reconstruct::<false, true>(&block, 63, &mut a, 9);
            // SAFETY: the processor has AVX2.
            unsafe { wide::<true>(&block, &mut b) };
            assert_eq!(a, b);
            super::reconstruct::<false, false>(&block, 63, &mut a, 9);
            // SAFETY: the processor has AVX2.
            unsafe { wide::<false>(&block, &mut b) };
            assert_eq!(a, b);
        }
    }
}

/// The rounding of the rows without coefficients shows in some lines.
const DC_LINES: [i32; 8] = [2, 0, 0, -1, -1, 0, 0, 0];

#[inline(always)]
fn dc_only<const ADD: bool>(dc: i32, out: &mut [u8], stride: usize) {
    let row = i32::from((dc.wrapping_mul(WEIGHTS[3][0]).wrapping_add(BIAS[0]) >> ROW_SHIFT) as i16);
    for (line, more) in out.chunks_mut(stride).zip(DC_LINES) {
        let v = (row + more) >> COLUMN_SHIFT;
        for o in &mut line[..8] {
            *o = (if ADD { i32::from(*o) + v } else { v }).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_alone_is_the_whole_transform() {
        for dc in -2048..2048i16 {
            let mut block = [0; 64];
            block[0] = dc;
            let (mut a, mut b) = ([100; 64], [100; 64]);
            reconstruct::<false, true>(&block, 0, &mut a, 8);
            reconstruct::<false, true>(&block, 1, &mut b, 8);
            assert_eq!(a, b, "{dc}");
        }
    }

    /// Any coefficients at all are taken without a panic, and small ones give the DCT.
    #[test]
    fn it_is_the_dct() {
        let mut s = 1u32;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut out = [0u8; 64];
        for _ in 0..2000 {
            reconstruct::<false, true>(&std::array::from_fn(|_| (next() >> 16) as i16), 63, &mut out, 8);
        }
        let cos = |k: usize, x: usize| {
            let c = (std::f64::consts::PI * (2 * x + 1) as f64 * k as f64 / 16.0).cos();
            if k == 0 {
                c / 2f64.sqrt()
            } else {
                c
            }
        };
        for _ in 0..200 {
            let mut block: [i16; 64] = std::array::from_fn(|_| (next() % 21) as i16 - 10);
            block[0] = 1024;
            reconstruct::<false, false>(&block, 63, &mut out, 8);
            for y in 0..8 {
                for x in 0..8 {
                    let sum: f64 = (0..64).map(|i| f64::from(block[i]) * cos(i / 8, x) * cos(i % 8, y)).sum();
                    assert!((sum / 4.0 - f64::from(out[y * 8 + x])).abs() < 0.7);
                }
            }
        }
    }
}
