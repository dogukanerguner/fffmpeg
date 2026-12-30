//! The inverse DCT: integer weights in two passes, with the rounding of the one in
//! `fffmpeg-jpeg`, so that pictures come out as ffmpeg's do.
//!
//! Blocks are stored transposed (`column * 8 + row`); a pass works on eight lanes at a time.
use crate::simd::Cpu;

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
const ROW_BIAS: i32 = 1 << (ROW_SHIFT - 1);
/// The rounding term goes in with the first coefficient, in whole units of it.
const COL_BIAS: i32 = W4 * ((1 << (COL_SHIFT - 1)) / W4);

/// Whether a row with a DC coefficient only is that times eight. The weight being one short of
/// 2^14, this differs in the last bit from the full sum. Measured on the pictures of ffmpeg: its
/// portable transform does so, the one it takes on AArch64 does not. Ours goes with the processor,
/// too, so that the pictures are the same on each.
const DC_ROWS: bool = !cfg!(target_arch = "aarch64");

type Lanes = [i32; 8];

/// One pass over the first index. (Damaged streams can hold any coefficient: the sums wrap.)
#[inline(always)]
fn pass(m: &[Lanes; 8], bias: i32, shift: i32) -> [Lanes; 8] {
    let mut r = [[0; 8]; 8];
    for j in 0..8 {
        let at = |k: usize, w: i32| m[k][j].wrapping_mul(w);
        let sum = |a: i32, b: i32, c: i32, d: i32| a.wrapping_add(b).wrapping_add(c.wrapping_add(d));
        let (a, b) = (at(0, W4).wrapping_add(bias), at(4, W4));
        let (c, d) = (at(2, W2).wrapping_add(at(6, W6)), at(2, W6).wrapping_sub(at(6, W2)));
        let (p, q) = (a.wrapping_add(b), a.wrapping_sub(b));
        let e = [p.wrapping_add(c), q.wrapping_add(d), q.wrapping_sub(d), p.wrapping_sub(c)];
        let o = [
            sum(at(1, W1), at(3, W3), at(5, W5), at(7, W7)),
            sum(at(1, W3), at(3, -W7), at(5, -W1), at(7, -W5)),
            sum(at(1, W5), at(3, -W1), at(5, W7), at(7, W3)),
            sum(at(1, W7), at(3, -W5), at(5, W3), at(7, -W1)),
        ];
        for k in 0..4 {
            r[k][j] = e[k].wrapping_add(o[k]) >> shift;
            r[7 - k][j] = e[k].wrapping_sub(o[k]) >> shift;
        }
    }
    r
}

/// The residual of one block, by rows: what the kernels for the processors have to give, too.
#[inline(always)]
fn transform(block: &[i16; 64], dc_rows: bool) -> [[i16; 8]; 8] {
    let mut m = [[0i32; 8]; 8];
    for (m, b) in m.iter_mut().zip(block.chunks_exact(8)) {
        for (m, b) in m.iter_mut().zip(b) {
            *m = i32::from(*b);
        }
    }
    let mut a = pass(&m, ROW_BIAS, ROW_SHIFT);
    if dc_rows {
        for v in 0..8 {
            if m[1..].iter().all(|u| u[v] == 0) {
                a.iter_mut().for_each(|row| row[v] = m[0][v] << 3);
            }
        }
    }
    let mut t = [[0i32; 8]; 8];
    for x in 0..8 {
        for v in 0..8 {
            t[v][x] = i32::from(a[x][v] as i16);
        }
    }
    let r = pass(&t, COL_BIAS, COL_SHIFT);
    let mut out = [[0i16; 8]; 8];
    for (o, r) in out.iter_mut().zip(&r) {
        for (o, r) in o.iter_mut().zip(r) {
            *o = *r as i16;
        }
    }
    out
}

/// Transform a block and store it (`ADD`: add it to what is there), limited to samples.
/// `WIDE` promises that the processor has AVX2.
#[inline(always)]
pub(crate) fn reconstruct<const WIDE: bool, const ADD: bool>(block: &[i16; 64], out: &mut [u8], stride: usize) {
    #[cfg(target_arch = "x86_64")]
    if WIDE {
        #[allow(unsafe_code)]
        // SAFETY: the caller promises AVX2.
        return unsafe { x86::reconstruct::<ADD>(block, out, stride) };
    }
    #[cfg(target_arch = "aarch64")]
    return arm::reconstruct::<ADD>(block, out, stride);
    #[allow(unreachable_code)]
    portable::<ADD>(block, out, stride, DC_ROWS)
}

/// The coefficients that may not be zero, as the parser knows them: all `place`s, or-ed. The
/// last one (63) may be 1 besides, which is what the mismatch control makes of a zero.
#[inline(always)]
pub(crate) fn reconstruct_known<const WIDE: bool, const ADD: bool>(
    block: &[i16; 64],
    places: u32,
    out: &mut [u8],
    stride: usize,
) {
    if places & 63 == 0 && dc_only::<ADD>(block, out, stride) {
        return;
    }
    // (columns and rows below 4)
    #[cfg(target_arch = "aarch64")]
    if places & 0b100_100 == 0 {
        return arm::reconstruct_low::<ADD>(block, out, stride);
    }
    #[cfg(target_arch = "x86_64")]
    if WIDE && places & 0b100_100 == 0 {
        #[allow(unsafe_code)]
        // SAFETY: the caller promises AVX2.
        return unsafe { x86::reconstruct_low::<ADD>(block, out, stride) };
    }
    reconstruct::<WIDE, ADD>(block, out, stride)
}

/// The first pass for the last coefficient being 1 and the only one of its row.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const LAST_ROW: [i32; 8] = {
    let (w, mut r) = ([W7, -W5, W3, -W1, W1, -W3, W5, -W7], [0; 8]);
    let mut x = 0;
    while x < 8 {
        r[x] = (w[x] + ROW_BIAS) >> ROW_SHIFT;
        x += 1;
    }
    r
};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
/// What the last coefficient, if it is 1, adds to the odd sums of the second pass.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const LAST: [[[i32; 8]; 4]; 2] = {
    let (w, mut t) = ([W7, -W5, W3, -W1], [[[0; 8]; 4]; 2]);
    let mut i = 0;
    while i < 32 {
        t[1][i / 8][i % 8] = w[i / 8] * LAST_ROW[i % 8];
        i += 1;
    }
    t
};
/// The most that [`LAST_ROW`] adds to a sum of the second pass.
const LAST_MOST: i32 = W1 * 11;

/// A block with a DC coefficient, and perhaps 1 as its last one; false if that would show.
#[inline(always)]
fn dc_only<const ADD: bool>(block: &[i16; 64], out: &mut [u8], stride: usize) -> bool {
    let dc = i32::from(block[0]);
    let row = if DC_ROWS { dc << 3 } else { (W4 * dc + ROW_BIAS) >> ROW_SHIFT };
    let sum = W4 * i32::from(row as i16) + COL_BIAS;
    let rest = sum & ((1 << COL_SHIFT) - 1);
    if block[63] != 0 && (block[63] != 1 || rest < LAST_MOST || rest + LAST_MOST >= 1 << COL_SHIFT) {
        return false;
    }
    crate::simd::level::<ADD>(sum >> COL_SHIFT, out, stride);
    true
}

#[inline(always)]
fn portable<const ADD: bool>(block: &[i16; 64], out: &mut [u8], stride: usize, dc_rows: bool) {
    for (row, r) in out.chunks_mut(stride).zip(&transform(block, dc_rows)) {
        for (o, &r) in row[..8].iter_mut().zip(r) {
            *o = if ADD { i16::from(*o).saturating_add(r) } else { r }.clamp(0, 255) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// Two rows of eight, first sample by first sample, of `[a | b]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pairs(ab: __m256i) -> __m256i {
        let turn = _mm256_setr_epi8(
            0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
        );
        _mm256_shuffle_epi8(_mm256_permute4x64_epi64::<0b11_01_10_00>(ab), turn)
    }

    /// [`super::pass`] without the shift; `m[k]` holds the rows `k` and `k + 4`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sums(m: [__m256i; 4], bias: i32) -> [__m256i; 8] {
        let times = |p: __m256i, a: i32, b: i32| _mm256_madd_epi16(p, _mm256_set1_epi32(a & 0xffff | b << 16));
        let [m04, m15, m26, m37] = [pairs(m[0]), pairs(m[1]), pairs(m[2]), pairs(m[3])];
        let bias = _mm256_set1_epi32(bias);
        let p = _mm256_add_epi32(times(m04, W4, W4), bias);
        let q = _mm256_add_epi32(times(m04, W4, -W4), bias);
        let (c, d) = (times(m26, W2, W6), times(m26, W6, -W2));
        let e = [_mm256_add_epi32(p, c), _mm256_add_epi32(q, d), _mm256_sub_epi32(q, d), _mm256_sub_epi32(p, c)];
        let o = [
            _mm256_add_epi32(times(m15, W1, W5), times(m37, W3, W7)),
            _mm256_add_epi32(times(m15, W3, -W1), times(m37, -W7, -W5)),
            _mm256_add_epi32(times(m15, W5, W7), times(m37, -W1, W3)),
            _mm256_add_epi32(times(m15, W7, W3), times(m37, -W5, -W1)),
        ];
        [
            _mm256_add_epi32(e[0], o[0]),
            _mm256_add_epi32(e[1], o[1]),
            _mm256_add_epi32(e[2], o[2]),
            _mm256_add_epi32(e[3], o[3]),
            _mm256_sub_epi32(e[3], o[3]),
            _mm256_sub_epi32(e[2], o[2]),
            _mm256_sub_epi32(e[1], o[1]),
            _mm256_sub_epi32(e[0], o[0]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn reconstruct<const ADD: bool>(block: &[i16; 64], out: &mut [u8], stride: usize) {
        // SAFETY: `k` is below 8.
        let row = |k: usize| unsafe { _mm_loadu_si128(block.as_ptr().add(k * 8).cast()) };
        let both = |k: usize| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(row(k)), row(k + 4));
        let m = [both(0), both(1), both(2), both(3)];
        let r = sums(m, ROW_BIAS);
        // the low 16 bits of the shifted sums
        let low = |v: __m256i| _mm256_srai_epi32::<16>(_mm256_slli_epi32::<{ 16 - ROW_SHIFT }>(v));
        // rows that have a DC coefficient only
        let rest = _mm256_or_si256(m[1], _mm256_or_si256(m[2], m[3]));
        let rest =
            _mm_or_si128(row(4), _mm_or_si128(_mm256_castsi256_si128(rest), _mm256_extracti128_si256::<1>(rest)));
        let alone = _mm_cmpeq_epi16(rest, _mm_setzero_si128());
        let twice = |v: __m128i| _mm256_permute4x64_epi64::<0b01_01_00_00>(_mm256_castsi128_si256(v));
        let (alone, eight) = (twice(alone), twice(_mm_slli_epi16::<3>(row(0))));
        // columns x and x + 4 of the rows 0 to 3 and (upper half) 4 to 7
        let p = |x: usize| _mm256_blendv_epi8(_mm256_packs_epi32(low(r[x]), low(r[x + 4])), eight, alone);
        let p = [p(0), p(1), p(2), p(3)];
        let (a, b) = (_mm256_unpacklo_epi16(p[0], p[1]), _mm256_unpackhi_epi16(p[0], p[1]));
        let (c, d) = (_mm256_unpacklo_epi16(p[2], p[3]), _mm256_unpackhi_epi16(p[2], p[3]));
        let (a, c) = (_mm256_unpacklo_epi32(a, c), _mm256_unpackhi_epi32(a, c));
        let (b, d) = (_mm256_unpacklo_epi32(b, d), _mm256_unpackhi_epi32(b, d));
        // the rows v and v + 4
        let t = [
            _mm256_unpacklo_epi64(a, b),
            _mm256_unpackhi_epi64(a, b),
            _mm256_unpacklo_epi64(c, d),
            _mm256_unpackhi_epi64(c, d),
        ];
        let r = sums(t, COL_BIAS);
        put::<ADD>(r, out, stride);
    }

    /// Shift the sums of the second pass, and store or add them.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn put<const ADD: bool>(r: [__m256i; 8], out: &mut [u8], stride: usize) {
        assert!(stride < 1 << 32 && out.len() >= stride * 7 + 8);
        let to = out.as_mut_ptr();
        let line = |y: usize| {
            let v = _mm256_packs_epi32(_mm256_srai_epi32::<COL_SHIFT>(r[y]), _mm256_srai_epi32::<COL_SHIFT>(r[y + 4]));
            let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
            if !ADD {
                return v;
            }
            // SAFETY: eight samples each of the lines y and y + 4, which `out` has.
            let old = unsafe {
                _mm_unpacklo_epi64(
                    _mm_loadl_epi64(to.add(y * stride).cast()),
                    _mm_loadl_epi64(to.add((y + 4) * stride).cast()),
                )
            };
            _mm256_adds_epi16(_mm256_cvtepu8_epi16(old), v)
        };
        for (y, v) in [(0, _mm256_packus_epi16(line(0), line(1))), (2, _mm256_packus_epi16(line(2), line(3)))] {
            let (low, high) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            // SAFETY: eight samples each of the lines y, y + 1, y + 4 and y + 5.
            unsafe {
                _mm_storel_epi64(to.add(y * stride).cast(), low);
                _mm_storel_epi64(to.add((y + 1) * stride).cast(), _mm_unpackhi_epi64(low, low));
                _mm_storel_epi64(to.add((y + 4) * stride).cast(), high);
                _mm_storel_epi64(to.add((y + 5) * stride).cast(), _mm_unpackhi_epi64(high, high));
            }
        }
    }

    /// [`reconstruct`] for a block with coefficients in the first four columns and rows only,
    /// and perhaps 1 as the last one.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn reconstruct_low<const ADD: bool>(block: &[i16; 64], out: &mut [u8], stride: usize) {
        const { assert!(DC_ROWS && ROW_SHIFT == 11) };
        // two weights for each half
        let two = |a: i32, b: i32, c: i32, d: i32| {
            let (p, q) = (a & 0xffff | b << 16, c & 0xffff | d << 16);
            _mm256_setr_epi32(p, p, p, p, q, q, q, q)
        };
        let add = |a, b| _mm256_add_epi32(a, b);
        let sub = |a, b| _mm256_sub_epi32(a, b);
        // SAFETY: `k` is below 4, and a row has eight coefficients.
        let m = [0, 1, 2, 3].map(|k| unsafe { _mm_loadl_epi64(block.as_ptr().add(k * 8).cast()) });
        let even = _mm256_broadcastsi128_si256(_mm_unpacklo_epi16(m[0], m[2]));
        let odd = _mm256_broadcastsi128_si256(_mm_unpacklo_epi16(m[1], m[3]));
        let bias = _mm256_set1_epi32(ROW_BIAS);
        // the sums 0 | 1 and 2 | 3
        let e01 = add(_mm256_madd_epi16(even, two(W4, W2, W4, W6)), bias);
        let e23 = add(_mm256_madd_epi16(even, two(W4, -W6, W4, -W2)), bias);
        let o01 = _mm256_madd_epi16(odd, two(W1, W3, W3, -W7));
        let o23 = _mm256_madd_epi16(odd, two(W5, -W1, W7, -W5));
        // Of two sums each the 16 bits above the shift; then for each sample the coefficients
        // 0, 2, 1 and 3 of the next pass.
        let turn = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15));
        let low = |a: __m256i, b: __m256i| {
            let v = _mm256_blend_epi16::<0b1010_1010>(
                _mm256_srli_epi32::<ROW_SHIFT>(a),
                _mm256_slli_epi32::<{ 16 - ROW_SHIFT }>(b),
            );
            _mm256_shuffle_epi8(v, turn)
        };
        // rows that have a DC coefficient only
        let rest = _mm_or_si128(m[1], _mm_or_si128(m[2], m[3]));
        let same = |v: __m128i| _mm256_broadcastq_epi64(_mm_shufflelo_epi16::<0b11_01_10_00>(v));
        let alone = same(_mm_cmpeq_epi16(rest, _mm_setzero_si128()));
        let eight = same(_mm_slli_epi16::<3>(m[0]));
        // the samples 0, 2 | 1, 3 and 5, 7 | 4, 6
        let a = _mm256_blendv_epi8(low(add(e01, o01), add(e23, o23)), eight, alone);
        let b = _mm256_blendv_epi8(low(sub(e23, o23), sub(e01, o01)), eight, alone);
        let (a, b) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
        let order = _mm256_setr_epi32(0, 4, 1, 5, 6, 2, 7, 3);
        let even = _mm256_permutevar8x32_epi32(_mm256_castps_si256(_mm256_shuffle_ps::<0b10_00_10_00>(a, b)), order);
        let odd = _mm256_permutevar8x32_epi32(_mm256_castps_si256(_mm256_shuffle_ps::<0b11_01_11_01>(a, b)), order);
        let last = &LAST[usize::from(block[63] != 0)];
        let bias = _mm256_set1_epi32(COL_BIAS);
        let e = [W2, W6, -W6, -W2].map(|w| add(_mm256_madd_epi16(even, two(W4, w, W4, w)), bias));
        let o = [(W1, W3), (W3, -W7), (W5, -W1), (W7, -W5)].map(|(a, b)| _mm256_madd_epi16(odd, two(a, b, a, b)));
        let mut r = [bias; 8];
        for k in 0..4 {
            // SAFETY: eight numbers each.
            let o = add(o[k], unsafe { _mm256_loadu_si256(last[k].as_ptr().cast()) });
            (r[k], r[7 - k]) = (add(e[k], o), sub(e[k], o));
        }
        put::<ADD>(r, out, stride);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod arm {
    use super::*;
    use std::arch::aarch64::*;

    /// [`super::pass`] without the shift, for the lower or the upper four lanes.
    #[inline(always)]
    fn sums(m: [int16x4_t; 8], bias: i32) -> [int32x4_t; 8] {
        // SAFETY: NEON is there on every AArch64 processor.
        unsafe {
            let a = vmlal_n_s16(vdupq_n_s32(bias), m[0], W4 as i16);
            let (p, q) = (vmlal_n_s16(a, m[4], W4 as i16), vmlsl_n_s16(a, m[4], W4 as i16));
            let c = vmlal_n_s16(vmull_n_s16(m[2], W2 as i16), m[6], W6 as i16);
            let d = vmlsl_n_s16(vmull_n_s16(m[2], W6 as i16), m[6], W2 as i16);
            let e = [vaddq_s32(p, c), vaddq_s32(q, d), vsubq_s32(q, d), vsubq_s32(p, c)];
            let sum = |w: [i32; 4]| {
                let s = vmlal_n_s16(vmull_n_s16(m[1], w[0] as i16), m[3], w[1] as i16);
                let t = vmlal_n_s16(vmull_n_s16(m[5], w[2] as i16), m[7], w[3] as i16);
                vaddq_s32(s, t)
            };
            let o = [sum([W1, W3, W5, W7]), sum([W3, -W7, -W1, -W5]), sum([W5, -W1, W7, W3]), sum([W7, -W5, W3, -W1])];
            [
                vaddq_s32(e[0], o[0]),
                vaddq_s32(e[1], o[1]),
                vaddq_s32(e[2], o[2]),
                vaddq_s32(e[3], o[3]),
                vsubq_s32(e[3], o[3]),
                vsubq_s32(e[2], o[2]),
                vsubq_s32(e[1], o[1]),
                vsubq_s32(e[0], o[0]),
            ]
        }
    }

    #[inline(always)]
    fn halves(m: &[int16x8_t; 8], bias: i32) -> ([int32x4_t; 8], [int32x4_t; 8]) {
        // SAFETY: NEON is there on every AArch64 processor.
        unsafe {
            let [a, b, c, d, e, f, g, h] = *m;
            let low = [a, b, c, d, e, f, g, h].map(|v| vget_low_s16(v));
            let high = [a, b, c, d, e, f, g, h].map(|v| vget_high_s16(v));
            (sums(low, bias), sums(high, bias))
        }
    }

    /// [`reconstruct`] for a block with coefficients in the first four columns and rows only,
    /// and perhaps 1 as the last one.
    #[inline(always)]
    pub fn reconstruct_low<const ADD: bool>(block: &[i16; 64], out: &mut [u8], stride: usize) {
        const { assert!(!DC_ROWS) };
        assert!(stride < 1 << 32 && out.len() >= stride * 7 + 8);
        let last = &LAST[usize::from(block[63] != 0)];
        // the sums for four lanes of the coefficients 0 to 3
        #[inline(always)]
        fn sums(m: [int16x4_t; 4], bias: i32) -> ([int32x4_t; 4], [int32x4_t; 4]) {
            // SAFETY: NEON is there on every AArch64 processor.
            unsafe {
                let p = vmlal_n_s16(vdupq_n_s32(bias), m[0], W4 as i16);
                let (c, d) = (vmull_n_s16(m[2], W2 as i16), vmull_n_s16(m[2], W6 as i16));
                let odd = |a: i32, b: i32| vmlal_n_s16(vmull_n_s16(m[1], a as i16), m[3], b as i16);
                (
                    [vaddq_s32(p, c), vaddq_s32(p, d), vsubq_s32(p, d), vsubq_s32(p, c)],
                    [odd(W1, W3), odd(W3, -W7), odd(W5, -W1), odd(W7, -W5)],
                )
            }
        }
        // SAFETY: NEON is there on every AArch64 processor; the block has eight rows of eight,
        // `last` four, and `out` eight samples in each of eight lines.
        unsafe {
            let m = [0, 1, 2, 3].map(|k| vld1_s16(block.as_ptr().add(k * 8)));
            let (e, o) = sums(m, ROW_BIAS);
            let up = |k: usize| vshrn_n_s32::<ROW_SHIFT>(vaddq_s32(e[k], o[k]));
            let down = |k: usize| vshrn_n_s32::<ROW_SHIFT>(vsubq_s32(e[k], o[k]));
            // columns to rows
            let four = |a: int16x4_t, b, c, d| {
                let (p, q) = (vtrn1_s16(a, b), vtrn2_s16(a, b));
                let (r, s) = (vtrn1_s16(c, d), vtrn2_s16(c, d));
                let wide = |v| vreinterpret_s32_s16(v);
                let (p, q, r, s) = (wide(p), wide(q), wide(r), wide(s));
                [vtrn1_s32(p, r), vtrn1_s32(q, s), vtrn2_s32(p, r), vtrn2_s32(q, s)].map(|v| vreinterpret_s16_s32(v))
            };
            let (left, right) = (
                sums(four(up(0), up(1), up(2), up(3)), COL_BIAS),
                sums(four(down(3), down(2), down(1), down(0)), COL_BIAS),
            );
            let mut rows = [vdupq_n_s16(0); 8];
            for k in 0..4 {
                let (e, f) = (left.0[k], right.0[k]);
                let o = vaddq_s32(left.1[k], vld1q_s32(last[k].as_ptr()));
                let p = vaddq_s32(right.1[k], vld1q_s32(last[k].as_ptr().add(4)));
                rows[k] = vshrn_high_n_s32::<16>(vshrn_n_s32::<16>(vaddq_s32(e, o)), vaddq_s32(f, p));
                rows[7 - k] = vshrn_high_n_s32::<16>(vshrn_n_s32::<16>(vsubq_s32(e, o)), vsubq_s32(f, p));
            }
            for (y, v) in rows.into_iter().enumerate() {
                store::<ADD>(vshrq_n_s16::<{ COL_SHIFT - 16 }>(v), out.as_mut_ptr().add(y * stride));
            }
        }
    }

    /// # Safety
    /// Eight bytes at `to` can be read and written.
    #[inline(always)]
    unsafe fn store<const ADD: bool>(v: int16x8_t, to: *mut u8) {
        // SAFETY: as promised by the caller; NEON is there on every AArch64 processor.
        unsafe {
            let v = if ADD { vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(v), vld1_u8(to))) } else { v };
            vst1_u8(to, vqmovun_s16(v));
        }
    }

    #[inline(always)]
    pub fn reconstruct<const ADD: bool>(block: &[i16; 64], out: &mut [u8], stride: usize) {
        const { assert!(!DC_ROWS) };
        assert!(stride < 1 << 32 && out.len() >= stride * 7 + 8);
        // SAFETY: NEON is there on every AArch64 processor; the block has eight rows of eight,
        // and `out` eight samples in each of eight lines.
        unsafe {
            let mut m = [vdupq_n_s16(0); 8];
            for (k, m) in m.iter_mut().enumerate() {
                *m = vld1q_s16(block.as_ptr().add(k * 8));
            }
            let (low, high) = halves(&m, ROW_BIAS);
            let mut r = m;
            for x in 0..8 {
                r[x] = vshrn_high_n_s32::<ROW_SHIFT>(vshrn_n_s32::<ROW_SHIFT>(low[x]), high[x]);
            }
            // columns to rows
            let mut s = r;
            for i in 0..4 {
                (s[i * 2], s[i * 2 + 1]) = (vtrn1q_s16(r[i * 2], r[i * 2 + 1]), vtrn2q_s16(r[i * 2], r[i * 2 + 1]));
            }
            let turn = |a: int16x8_t, b: int16x8_t| {
                let (a, b) = (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b));
                (vreinterpretq_s64_s32(vtrn1q_s32(a, b)), vreinterpretq_s64_s32(vtrn2q_s32(a, b)))
            };
            let ((a0, a2), (a1, a3)) = (turn(s[0], s[2]), turn(s[1], s[3]));
            let ((b0, b2), (b1, b3)) = (turn(s[4], s[6]), turn(s[5], s[7]));
            let first = |a: int64x2_t, b: int64x2_t| vreinterpretq_s16_s64(vtrn1q_s64(a, b));
            let second = |a: int64x2_t, b: int64x2_t| vreinterpretq_s16_s64(vtrn2q_s64(a, b));
            let t = [
                first(a0, b0),
                first(a1, b1),
                first(a2, b2),
                first(a3, b3),
                second(a0, b0),
                second(a1, b1),
                second(a2, b2),
                second(a3, b3),
            ];
            let (low, high) = halves(&t, COL_BIAS);
            for y in 0..8 {
                let v = vshrn_high_n_s32::<16>(vshrn_n_s32::<16>(low[y]), high[y]);
                store::<ADD>(vshrq_n_s16::<{ COL_SHIFT - 16 }>(v), out.as_mut_ptr().add(y * stride));
            }
        }
    }
}

/// The factors by which [`fdct`] gives a coefficient too large, for the row and for the column:
/// `sqrt(8)` times `cos(k pi / 16) * sqrt(2)` (without this for k = 0).
const SCALES: [f32; 8] =
    [2.828_427_1, 3.923_141, 3.695_518, 3.325_878_4, 2.828_427_1, 2.222_280_9, 1.530_733_7, 0.780_361_3];

/// What a coefficient of [`fdct`] at `place` has to be multiplied with.
pub(crate) fn scale(place: usize) -> f32 {
    1.0 / (SCALES[place >> 3] * SCALES[place & 7])
}

/// One pass of the scaled transform of Arai, Agui and Nakajima (1988), over the first index.
#[inline(always)]
fn forward_pass<C: Cpu>(m: [C::F; 8]) -> [C::F; 8] {
    let sum = [C::add(m[0], m[7]), C::add(m[1], m[6]), C::add(m[2], m[5]), C::add(m[3], m[4])];
    let dif = [C::sub(m[0], m[7]), C::sub(m[1], m[6]), C::sub(m[2], m[5]), C::sub(m[3], m[4])];
    let times = |v, by: f32| C::mul(v, C::splat(by));
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let (a, b) = (C::add(sum[0], sum[3]), C::add(sum[1], sum[2]));
    let d = C::sub(sum[0], sum[3]);
    let c = times(C::add(C::sub(sum[1], sum[2]), d), half);
    let (e, f, g) = (C::add(dif[3], dif[2]), C::add(dif[2], dif[1]), C::add(dif[1], dif[0]));
    // cos(3 pi / 8), and it less and more than cos(pi / 8)
    let turn = times(C::sub(e, g), 0.382_683_43);
    let (e, g) = (C::add(times(e, 0.541_196_1), turn), C::add(times(g, 1.306_563), turn));
    let f = times(f, half);
    let (h, i) = (C::add(dif[0], f), C::sub(dif[0], f));
    [C::add(a, b), C::add(h, g), C::add(d, c), C::sub(i, e), C::sub(a, b), C::add(i, e), C::sub(d, c), C::sub(h, g)]
}

/// The forward DCT of a block given by rows, stored by columns as everywhere here; every
/// coefficient is `1 / scale` times too large.
#[inline(always)]
pub(crate) fn fdct<C: Cpu>(rows: [C::F; 8]) -> [C::F; 8] {
    forward_pass::<C>(C::transpose(forward_pass::<C>(rows)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{Native, Portable};

    #[inline(always)]
    fn forward<C: Cpu>(x: &[[i16; 8]; 8]) -> [f32; 64] {
        let rows = x.map(|r| C::load(&r.map(f32::from)));
        let c = fdct::<C>(rows).map(|c| C::store(c));
        std::array::from_fn(|i| c[i >> 3][i & 7] * scale(i))
    }

    #[cfg(target_arch = "x86_64")]
    fn forward_wide(x: &[[i16; 8]; 8]) -> [f32; 64] {
        #[target_feature(enable = "avx2")]
        fn f(x: &[[i16; 8]; 8]) -> [f32; 64] {
            forward::<crate::simd::Avx2>(x)
        }
        #[allow(unsafe_code)]
        // SAFETY: only called where the processor has AVX2.
        unsafe {
            f(x)
        }
    }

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
        assert_eq!(pass(&m, ROW_BIAS, ROW_SHIFT)[0][0], 16375);
        // where no row is alone there is no difference
        let full: [i16; 64] = std::array::from_fn(|i| (i as i16 * 37 % 101) - 50);
        assert_eq!(transform(&full, true), transform(&full, false));
    }

    /// The kernels give what the portable code gives, with any coefficients.
    #[test]
    fn kernels_are_exact() {
        let mut s = 1u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for round in 0..20_000u32 {
            let mut block = [0i16; 64];
            // from few to all coefficients, small, in range, and any
            for _ in 0..[1, 2, 5, 12, 64, 200][round as usize % 6] {
                let v = next() as i16 >> [10, 4, 0][round as usize / 6 % 3];
                block[next() as usize % if round % 5 == 0 { 8 } else { 64 }] = v;
            }
            let old: Vec<u8> = (0..8 * 19).map(|_| (next() >> 24) as u8).collect();
            let both = |add: bool, f: &dyn Fn(&mut [u8])| {
                let mut out = old.clone();
                f(&mut out);
                let mut right = old.clone();
                match add {
                    true => portable::<true>(&block, &mut right, 19, DC_ROWS),
                    false => portable::<false>(&block, &mut right, 19, DC_ROWS),
                }
                assert_eq!(out, right, "round {round} {add} {block:?}");
            };
            both(true, &|o| reconstruct::<false, true>(&block, o, 19));
            both(false, &|o| reconstruct::<false, false>(&block, o, 19));
            #[cfg(target_arch = "x86_64")]
            if crate::wide() {
                both(true, &|o| reconstruct::<true, true>(&block, o, 19));
                both(false, &|o| reconstruct::<true, false>(&block, o, 19));
            }
        }
    }

    /// Every way for few coefficients gives what the whole transform gives.
    #[test]
    fn short_ways_are_exact() {
        let mut s = 9u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let check = |block: &[i16; 64]| {
            let places = (0..63).filter(|&i| block[i as usize] != 0).fold(0, |a, b| a | b);
            for add in [false, true] {
                let old = [if add { 128 } else { 0 }; 64];
                let (mut a, mut b) = (old, old);
                if add {
                    portable::<true>(block, &mut a, 8, DC_ROWS);
                    reconstruct_known::<false, true>(block, places, &mut b, 8);
                } else {
                    portable::<false>(block, &mut a, 8, DC_ROWS);
                    reconstruct_known::<false, false>(block, places, &mut b, 8);
                }
                assert_eq!(a, b, "{add} {block:?}");
                #[cfg(target_arch = "x86_64")]
                if crate::wide() {
                    b = old;
                    match add {
                        true => reconstruct_known::<true, true>(block, places, &mut b, 8),
                        false => reconstruct_known::<true, false>(block, places, &mut b, 8),
                    }
                    assert_eq!(a, b, "{add} {block:?}");
                }
            }
        };
        for dc in -2048..2048 {
            for last in 0..2 {
                let mut block = [0; 64];
                (block[0], block[63]) = (dc, last);
                check(&block);
            }
        }
        for round in 0..20_000 {
            let mut block = [0; 64];
            for _ in 0..1 + round % 7 {
                let v = next();
                block[(v & 3 | (v >> 2 & 3) << 3) as usize] = (v >> 16) as i16 >> [8, 5, 0][round % 3];
            }
            block[63] = (next() & 1) as i16;
            check(&block);
        }
    }

    #[test]
    fn the_transforms_are_the_dct() {
        use std::f64::consts::PI;
        for seed in 0..50 {
            let x = samples(seed);
            let c = forward::<Portable>(&x);
            assert_eq!(c, forward::<Native>(&x));
            #[cfg(target_arch = "x86_64")]
            if crate::wide() {
                assert_eq!(c, forward_wide(&x));
            }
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
            let back = transform(&block, DC_ROWS);
            for (a, b) in x.iter().flatten().zip(back.iter().flatten()) {
                assert!((a - b).abs() <= 2, "{a} {b}");
            }
        }
    }
}
