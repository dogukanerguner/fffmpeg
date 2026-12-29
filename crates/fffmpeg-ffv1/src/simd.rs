//! Eight range coders side by side, one in each lane of a vector.
//!
//! Range and probability are 16-bit numbers, and the part of the range that belongs to a
//! 1 is the upper half of their product. The low end of the interval grows with the bits
//! not yet written and takes 64-bit lanes. It is kept as `high`, the *upper* end, which a
//! 1 leaves alone.
#![allow(unsafe_code)]
use crate::range::{RangeEncoder, Step};

/// Call an `#[inline(always)]` function, on x86-64 a copy of it compiled for AVX2 and BMI
/// if the processor has them.
macro_rules! with_avx2 {
    ($f:ident<$s:ident>($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)?) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
            fn wide<$s: Sample>($($a: $t),*) $(-> $r)? {
                $f::<$s>($($a),*)
            }
            if $crate::simd::wide() {
                // SAFETY: the processor has these extensions.
                #[allow(unsafe_code)]
                return unsafe { wide::<$s>($($a),*) };
            }
        }
        $f::<$s>($($a),*)
    }};
}
pub(crate) use with_avx2;

/// Does the processor have the extensions of [`with_avx2`]?
#[cfg(target_arch = "x86_64")]
pub fn wide() -> bool {
    use std::arch::is_x86_feature_detected as has;
    // (the tier includes BMI2)
    fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2 && has!("bmi1") && has!("lzcnt")
}

/// Coders in a group.
pub const LANES: usize = 8;

/// Decisions a lane has to deliver at once: rows of the matrix that is transposed.
pub const ROWS: usize = 8;

/// Is there vector code for this processor?
pub fn available() -> bool {
    #[cfg(target_arch = "aarch64")]
    return true;
    #[cfg(target_arch = "x86_64")]
    return fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2;
    #[allow(unreachable_code)]
    false
}

/// The registers of eight coders.
struct Lanes {
    high: [u64; LANES],
    range: [u16; LANES],
    pending: [u16; LANES],
}

impl Lanes {
    fn new(coders: &[&mut RangeEncoder; LANES]) -> Lanes {
        Lanes {
            high: std::array::from_fn(|k| coders[k].low + coders[k].range as u64),
            range: std::array::from_fn(|k| coders[k].range as u16),
            pending: std::array::from_fn(|k| coders[k].pending as u16),
        }
    }

    fn store(&self, coders: &mut [&mut RangeEncoder; LANES]) {
        for (k, coder) in coders.iter_mut().enumerate() {
            coder.low = self.high[k] - self.range[k] as u64;
            coder.range = self.range[k] as u32;
            coder.pending = self.pending[k] as u32;
        }
    }
}

/// Append the bytes of the lanes that `full` has a 1 for.
#[inline(always)]
fn emit(coders: &mut [&mut RangeEncoder; LANES], heads: &[u64; LANES], mut full: u32) {
    while full != 0 {
        let k = full.trailing_zeros() as usize % LANES;
        coders[k].emit(heads[k]);
        full &= full - 1;
    }
}

/// With more bits than this there are four bytes to write. Two decisions add up to 16
/// more, and then 64 bits are still enough.
const FULL: u16 = 31;

/// Carry out the decisions of eight streams, as many as there are for all of them but
/// only multiples of [`ROWS`]; returns how many. Call it only if [`available`].
pub fn run(coders: &mut [&mut RangeEncoder; LANES], steps: [&[Step]; LANES]) -> usize {
    let n = steps.iter().map(|s| s.len()).min().unwrap_or(0) / ROWS;
    let blocks: [&[[Step; ROWS]]; LANES] = steps.map(|s| &s.as_chunks().0[..n]);
    let mut lanes = Lanes::new(coders);
    #[cfg(target_arch = "aarch64")]
    neon(&mut lanes, coders, blocks, n);
    #[cfg(target_arch = "x86_64")]
    {
        assert!(available());
        // SAFETY: the processor has AVX2, or `available` were false.
        unsafe { avx2(&mut lanes, coders, blocks, n) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    unreachable!("no vector code");
    lanes.store(coders);
    n * ROWS
}

#[cfg(target_arch = "aarch64")]
fn neon(lanes: &mut Lanes, coders: &mut [&mut RangeEncoder; LANES], blocks: [&[[Step; ROWS]]; LANES], n: usize) {
    use std::arch::aarch64::*;
    // SAFETY: NEON belongs to every AArch64 processor, and all loads and stores are of
    // whole arrays of the size of a vector.
    unsafe {
        let load = |l: &Lanes| {
            let high: [uint64x2_t; 4] = std::array::from_fn(|i| vld1q_u64(l.high[2 * i..][..2].as_ptr()));
            (high, vld1q_u16(l.range.as_ptr()), vld1q_u16(l.pending.as_ptr()))
        };
        let (mut high, mut range, mut pending) = load(lanes);
        for b in 0..n {
            let r: [uint16x8_t; 8] = std::array::from_fn(|k| vld1q_u16(blocks[k].get_unchecked(b).as_ptr()));
            // transpose
            let a: [uint32x4_t; 8] = std::array::from_fn(|i| {
                let (x, y) = (r[i / 2 * 2], r[i / 2 * 2 + 1]);
                vreinterpretq_u32_u16(if i % 2 == 0 { vtrn1q_u16(x, y) } else { vtrn2q_u16(x, y) })
            });
            // a[2i], a[2i + 1]: even and odd rows of streams 2i and 2i + 1
            let q = |i: usize, j: usize, second: bool| {
                vreinterpretq_u64_u32(if second { vtrn2q_u32(a[i], a[j]) } else { vtrn1q_u32(a[i], a[j]) })
            };
            let (e0, e1) = ([q(0, 2, false), q(4, 6, false)], [q(0, 2, true), q(4, 6, true)]);
            let (o0, o1) = ([q(1, 3, false), q(5, 7, false)], [q(1, 3, true), q(5, 7, true)]);
            let lo = |p: [uint64x2_t; 2]| vreinterpretq_u16_u64(vtrn1q_u64(p[0], p[1]));
            let hi = |p: [uint64x2_t; 2]| vreinterpretq_u16_u64(vtrn2q_u64(p[0], p[1]));
            let rows = [lo(e0), lo(o0), lo(e1), lo(o1), hi(e0), hi(o0), hi(e1), hi(o1)];
            for pair in rows.as_chunks::<2>().0 {
                let decisions = pair.map(|w| {
                    let bit = vtstq_u16(w, vdupq_n_u16(1));
                    let p = vbicq_u16(w, vdupq_n_u16(1));
                    let one = vuzp2q_u16(
                        vreinterpretq_u16_u32(vmull_u16(vget_low_u16(range), vget_low_u16(p))),
                        vreinterpretq_u16_u32(vmull_high_u16(range, p)),
                    );
                    // `one` or `range - one`
                    let new = vabdq_u16(one, vbicq_u16(range, bit));
                    let less = vbicq_u16(one, bit);
                    let small = vcltq_u16(new, vdupq_n_u16(256));
                    let shift = vandq_u16(small, vdupq_n_u16(8));
                    range = vbslq_u16(small, vshlq_n_u16::<8>(new), new);
                    pending = vaddq_u16(pending, shift);
                    (less, shift)
                });
                // Both at once: ((high - a) << s - b) << t = (high << s + t) - ((a << s) + b << t).
                // What is subtracted is less than the range before, so 32 bits are enough.
                // Neoverse cores shift, and widen with VMOVL, in only two of their four
                // vector units: this has few shifts, and widens by interleaving with zeros.
                let [(a, s), (b, t)] = decisions;
                let wide = |v: uint16x8_t| {
                    let zero = vdupq_n_u16(0);
                    [vreinterpretq_u32_u16(vzip1q_u16(v, zero)), vreinterpretq_u32_u16(vzip2q_u16(v, zero))]
                };
                let (a, b, s, t) = (wide(a), wide(b), wide(s), wide(t));
                for i in 0..2 {
                    let less = vaddq_u32(vshlq_u32(a[i], vreinterpretq_s32_u32(s[i])), b[i]);
                    let less = vshlq_u32(less, vreinterpretq_s32_u32(t[i]));
                    let (shift, zero) = (vaddq_u32(s[i], t[i]), vdupq_n_u32(0));
                    let first = vreinterpretq_s64_u32(vzip1q_u32(shift, zero));
                    let second = vreinterpretq_s64_u32(vzip2q_u32(shift, zero));
                    high[2 * i] = vsubw_u32(vshlq_u64(high[2 * i], first), vget_low_u32(less));
                    high[2 * i + 1] = vsubw_high_u32(vshlq_u64(high[2 * i + 1], second), less);
                }
                let full = vcgtq_u16(pending, vdupq_n_u16(FULL));
                let mask = vget_lane_u64::<0>(vreinterpret_u64_u8(vmovn_u16(full)));
                if mask != 0 {
                    let mut heads = [0; LANES];
                    let wide = |v: uint16x8_t| {
                        let (a, b) = (vmovl_u16(vget_low_u16(v)), vmovl_high_u16(v));
                        [vmovl_u32(vget_low_u32(a)), vmovl_high_u32(a), vmovl_u32(vget_low_u32(b)), vmovl_high_u32(b)]
                    };
                    let (r, p) = (wide(range), wide(pending));
                    for i in 0..4 {
                        let low = vsubq_u64(high[i], r[i]);
                        // the bits that stay
                        let rest = vreinterpretq_s64_u64(vsubq_u64(p[i], vdupq_n_u64(16)));
                        vst1q_u64(heads[2 * i..][..2].as_mut_ptr(), vshlq_u64(low, vnegq_s64(rest)));
                        let low = vbicq_u64(low, vshlq_u64(vdupq_n_u64(u64::MAX), rest));
                        let full = vcgtq_u64(p[i], vdupq_n_u64(FULL as u64));
                        high[i] = vbslq_u64(full, vaddq_u64(low, r[i]), high[i]);
                    }
                    pending = vsubq_u16(pending, vandq_u16(full, vdupq_n_u16(32)));
                    // a bit from each byte
                    emit(
                        coders,
                        &heads,
                        ((mask & 0x8040_2010_0804_0201).wrapping_mul(0x0101_0101_0101_0101) >> 56) as u32,
                    );
                }
            }
        }
        for (i, h) in high.iter().enumerate() {
            vst1q_u64(lanes.high[2 * i..][..2].as_mut_ptr(), *h);
        }
        vst1q_u16(lanes.range.as_mut_ptr(), range);
        vst1q_u16(lanes.pending.as_mut_ptr(), pending);
    }
}

/// # Safety
/// The processor must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(lanes: &mut Lanes, coders: &mut [&mut RangeEncoder; LANES], blocks: [&[[Step; ROWS]]; LANES], n: usize) {
    use std::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load(l: &Lanes) -> ([__m256i; 2], __m128i, __m128i) {
        // SAFETY: the arrays have the size of the vectors.
        unsafe {
            let (a, b) = l.high.split_at(4);
            let high = [_mm256_loadu_si256(a.as_ptr().cast()), _mm256_loadu_si256(b.as_ptr().cast())];
            (high, _mm_loadu_si128(l.range.as_ptr().cast()), _mm_loadu_si128(l.pending.as_ptr().cast()))
        }
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store(l: &mut Lanes, high: [__m256i; 2], range: __m128i, pending: __m128i) {
        // SAFETY: as above
        unsafe {
            let (a, b) = l.high.split_at_mut(4);
            _mm256_storeu_si256(a.as_mut_ptr().cast(), high[0]);
            _mm256_storeu_si256(b.as_mut_ptr().cast(), high[1]);
            _mm_storeu_si128(l.range.as_mut_ptr().cast(), range);
            _mm_storeu_si128(l.pending.as_mut_ptr().cast(), pending);
        }
    }
    // SAFETY: `b < n`, the length of all blocks, each of which has the size of a vector.
    unsafe {
        let (mut high, mut range, mut pending) = load(lanes);
        for b in 0..n {
            let mut r = [_mm_setzero_si128(); 8];
            for k in 0..8 {
                r[k] = _mm_loadu_si128(blocks[k].get_unchecked(b).as_ptr().cast());
            }
            // transpose
            let a = [
                _mm_unpacklo_epi16(r[0], r[1]),
                _mm_unpacklo_epi16(r[2], r[3]),
                _mm_unpacklo_epi16(r[4], r[5]),
                _mm_unpacklo_epi16(r[6], r[7]),
                _mm_unpackhi_epi16(r[0], r[1]),
                _mm_unpackhi_epi16(r[2], r[3]),
                _mm_unpackhi_epi16(r[4], r[5]),
                _mm_unpackhi_epi16(r[6], r[7]),
            ];
            let mut rows = [_mm_setzero_si128(); 8];
            for i in 0..2 {
                let (x, y) =
                    (_mm_unpacklo_epi32(a[4 * i], a[4 * i + 1]), _mm_unpacklo_epi32(a[4 * i + 2], a[4 * i + 3]));
                rows[4 * i] = _mm_unpacklo_epi64(x, y);
                rows[4 * i + 1] = _mm_unpackhi_epi64(x, y);
                let (x, y) =
                    (_mm_unpackhi_epi32(a[4 * i], a[4 * i + 1]), _mm_unpackhi_epi32(a[4 * i + 2], a[4 * i + 3]));
                rows[4 * i + 2] = _mm_unpacklo_epi64(x, y);
                rows[4 * i + 3] = _mm_unpackhi_epi64(x, y);
            }
            for pair in rows.as_chunks::<2>().0 {
                for &w in pair {
                    let p = _mm_andnot_si128(_mm_set1_epi16(1), w);
                    // all ones for a 1
                    let bit = _mm_cmpgt_epi16(w, p);
                    let one = _mm_mulhi_epu16(range, p);
                    let new = _mm_blendv_epi8(_mm_sub_epi16(range, one), one, bit);
                    let less = _mm_andnot_si128(bit, one);
                    let small = _mm_cmpeq_epi16(_mm_srli_epi16(new, 8), _mm_setzero_si128());
                    let shift = _mm_and_si128(small, _mm_set1_epi16(8));
                    range = _mm_blendv_epi8(new, _mm_slli_epi16(new, 8), small);
                    pending = _mm_add_epi16(pending, shift);
                    let l = [_mm256_cvtepu16_epi64(less), _mm256_cvtepu16_epi64(_mm_unpackhi_epi64(less, less))];
                    let s = [_mm256_cvtepu16_epi64(shift), _mm256_cvtepu16_epi64(_mm_unpackhi_epi64(shift, shift))];
                    high[0] = _mm256_sllv_epi64(_mm256_sub_epi64(high[0], l[0]), s[0]);
                    high[1] = _mm256_sllv_epi64(_mm256_sub_epi64(high[1], l[1]), s[1]);
                }
                let full = _mm_cmpgt_epi16(pending, _mm_set1_epi16(FULL as i16));
                let mask = _mm_movemask_epi8(_mm_packs_epi16(full, _mm_setzero_si128()));
                if mask != 0 {
                    let mut heads = [0; LANES];
                    for i in 0..2 {
                        let wide =
                            |v: __m128i| _mm256_cvtepu16_epi64(if i == 0 { v } else { _mm_unpackhi_epi64(v, v) });
                        let (r, p) = (wide(range), wide(pending));
                        let low = _mm256_sub_epi64(high[i], r);
                        // the bits that stay
                        let rest = _mm256_sub_epi64(p, _mm256_set1_epi64x(16));
                        _mm256_storeu_si256(heads[4 * i..][..4].as_mut_ptr().cast(), _mm256_srlv_epi64(low, rest));
                        let low = _mm256_andnot_si256(_mm256_sllv_epi64(_mm256_set1_epi64x(-1), rest), low);
                        let full = _mm256_cmpgt_epi64(p, _mm256_set1_epi64x(FULL as i64));
                        high[i] = _mm256_blendv_epi8(high[i], _mm256_add_epi64(low, r), full);
                    }
                    pending = _mm_sub_epi16(pending, _mm_and_si128(full, _mm_set1_epi16(32)));
                    emit(coders, &heads, mask as u32);
                }
            }
        }
        store(lanes, high, range, pending);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: u32) -> impl FnMut() -> u32 {
        let mut v = seed;
        move || {
            v = v.wrapping_mul(1664525).wrapping_add(1013904223);
            v >> 8
        }
    }

    /// The same bytes as from one coder at a time, for all kinds of probabilities and with
    /// calls of any length.
    #[test]
    fn lanes_write_what_a_single_coder_writes() {
        if !available() {
            return;
        }
        let mut next = random(5);
        for round in 0..200 {
            let n = ROWS * (next() as usize % 300 + 1);
            let steps: [Vec<Step>; LANES] = std::array::from_fn(|k| {
                let skew = (round + k) as u32 % 8;
                let decision = |_| {
                    let state = if skew == 0 { 1 + next() % 255 } else { (256 >> skew).max(1) };
                    let bit = match k {
                        0 => 0, // many carries
                        1 => 1,
                        _ => (next() % 256 < state) as u32,
                    };
                    let state = if next().is_multiple_of(64) { 255 } else { state };
                    if next().is_multiple_of(50) {
                        0
                    } else {
                        (state << 8 | bit) as Step
                    }
                };
                (0..n).map(decision).collect()
            });
            let mut wide: [RangeEncoder; LANES] = std::array::from_fn(|_| RangeEncoder::new(Vec::new()));
            let mut at = 0;
            while at < n {
                let end = n.min(at + next() as usize % 700 + ROWS);
                let done = run(&mut wide.each_mut(), std::array::from_fn(|k| &steps[k][at..end]));
                assert_eq!(done, (end - at) / ROWS * ROWS);
                at += done;
            }
            for (k, (wide, steps)) in wide.into_iter().zip(&steps).enumerate() {
                let mut single = RangeEncoder::new(Vec::new());
                RangeEncoder::run([&mut single], [steps]);
                assert_eq!(wide.range, single.range);
                assert!(wide.finish(None) == single.finish(None), "round {round}, lane {k}");
            }
        }
    }
}
