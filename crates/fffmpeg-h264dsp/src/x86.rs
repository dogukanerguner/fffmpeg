//! x86-64 kernels (SSE2, SSSE3 and AVX2). Bit-exact with [`crate::scalar`] on the domains
//! documented on [`crate::Dsp`]; the test-suite checks every entry of every tier
//! against the reference.
//!
//! The kernels are written once, generic over a row of samples widened to 16-bit
//! lanes (`Px`): 2, 4 or 8 samples in an `xmm` register, or 16 samples in a `ymm`
//! register. Each tier instantiates them inside functions that enable its
//! instruction set, so the SSE tiers handle 16 sample wide blocks as two halves
//! while the AVX2 tier uses one 256-bit vector (and the VEX encoding everywhere).
//! From SSSE3 on, the horizontal filters multiply and add neighbouring bytes
//! directly (`pmaddubsw`) instead of widening every tap.
//! Every helper is `#[inline(always)]`: nothing here may end up as a separate
//! function compiled for the baseline instruction set.
//!
//! No kernel reads outside the region its entry of [`crate::Dsp`] documents.

use crate::{BiweightFn, ChromaFn, Dsp, IdctFn, LoopFn, LoopIntraFn, LoopPairFn, QpelFn, WeightFn};
use core::arch::x86_64::*;

// ---------------------------------------------------------------------------
// Unaligned partial loads and stores
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn ld2(p: *const u8) -> __m128i {
    _mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)
}

#[inline(always)]
unsafe fn ld4(p: *const u8) -> __m128i {
    _mm_cvtsi32_si128((p as *const i32).read_unaligned())
}

#[inline(always)]
unsafe fn ld8(p: *const u8) -> __m128i {
    _mm_loadl_epi64(p as *const __m128i)
}

#[inline(always)]
unsafe fn ld16(p: *const u8) -> __m128i {
    _mm_loadu_si128(p as *const __m128i)
}

#[inline(always)]
unsafe fn st2(p: *mut u8, v: __m128i) {
    (p as *mut u16).write_unaligned(_mm_cvtsi128_si32(v) as u16)
}

#[inline(always)]
unsafe fn st4(p: *mut u8, v: __m128i) {
    (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(v))
}

#[inline(always)]
unsafe fn st8(p: *mut u8, v: __m128i) {
    _mm_storel_epi64(p as *mut __m128i, v)
}

#[inline(always)]
unsafe fn st16(p: *mut u8, v: __m128i) {
    _mm_storeu_si128(p as *mut __m128i, v)
}

// ---------------------------------------------------------------------------
// Rows of samples as 16-bit lanes
// ---------------------------------------------------------------------------

/// `N` neighbouring samples, one per 16-bit lane.
trait Px: Copy {
    /// Samples per vector.
    const N: usize;
    /// `N` bytes at `p`, zero extended.
    unsafe fn load(p: *const u8) -> Self;
    /// Clips to `0..=255` and writes `N` bytes.
    unsafe fn store(self, p: *mut u8);
    /// As `store`, rounding-averaged with the bytes already at `p`.
    unsafe fn store_avg(self, p: *mut u8);
    /// Copies `N` bytes.
    unsafe fn copy(dst: *mut u8, src: *const u8);
    /// Rounding average of `N` bytes of `src` into `dst`.
    unsafe fn copy_avg(dst: *mut u8, src: *const u8);
    unsafe fn splat(v: i16) -> Self;
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    /// Saturating signed addition.
    unsafe fn adds(self, o: Self) -> Self;
    unsafe fn mullo(self, o: Self) -> Self;
    unsafe fn min(self, o: Self) -> Self;
    unsafe fn max(self, o: Self) -> Self;
    /// `(a + b + 1) >> 1` of unsigned lanes.
    unsafe fn avg(self, o: Self) -> Self;
    unsafe fn shl<const I: i32>(self) -> Self;
    /// Arithmetic shift right.
    unsafe fn sra<const I: i32>(self) -> Self;
    /// Arithmetic shift right by the low 64 bits of `count`.
    unsafe fn sra_var(self, count: __m128i) -> Self;
    /// `((d * wd + s * ws + round) >> count) + offset` computed in 32 bits and
    /// saturated to 16; `weights` holds `wd` in its low and `ws` in its high half.
    unsafe fn biweight(d: Self, s: Self, weights: i32, round: i32, count: __m128i, offset: i32) -> Self;

    #[inline(always)]
    unsafe fn clip8(self) -> Self {
        self.max(Self::splat(0)).min(Self::splat(255))
    }

    /// Unrounded 6-tap filter along the row for the `N` samples at `s`
    /// (-2550..=10710). Reads `s - 2 .. s + N + 3`.
    #[inline(always)]
    unsafe fn h6(s: *const u8) -> Self {
        tap6(
            Self::load(s.sub(2)),
            Self::load(s.sub(1)),
            Self::load(s),
            Self::load(s.add(1)),
            Self::load(s.add(2)),
            Self::load(s.add(3)),
        )
    }

    /// `(8 - mx) * s[i] + mx * s[i + 1]` for the `N` samples at `s`, `mx` in `1..=7`.
    /// Reads `s .. s + N + 1`.
    #[inline(always)]
    unsafe fn hblend(s: *const u8, mx: i32) -> Self {
        Self::load(s).mullo(Self::splat((8 - mx) as i16)).add(Self::load(s.add(1)).mullo(Self::splat(mx as i16)))
    }
}

/// Byte pairs for `pmaddubsw`: the taps (1, -5), (20, 20) and (-5, 1) of the 6-tap
/// filter, and the two weights of the chroma blend.
#[inline(always)]
unsafe fn pair(first: i32, second: i32) -> __m128i {
    _mm_set1_epi16((((second & 0xff) << 8) | (first & 0xff)) as i16)
}

/// The 6-tap filter from three shuffles of the bytes in `x`: `masks[j]` gathers,
/// for every output sample, its taps `2j` and `2j + 1`.
#[inline(always)]
unsafe fn h6_madd(x: __m128i, masks: &[[u8; 16]; 3]) -> __m128i {
    let tap = |j: usize| _mm_shuffle_epi8(x, _mm_loadu_si128(masks[j].as_ptr() as *const __m128i));
    let outer = _mm_maddubs_epi16(tap(0), pair(1, -5));
    let inner = _mm_maddubs_epi16(tap(1), pair(20, 20));
    let far = _mm_maddubs_epi16(tap(2), pair(-5, 1));
    _mm_add_epi16(_mm_add_epi16(outer, inner), far)
}

/// Shuffles for [`S8::h6`]. The vector holds `s[-2..=5]` in bytes 0..8 and
/// `s[3..=10]` in bytes 8..16, so `s[k]` is byte `k + 2` up to `k = 5` and byte
/// `k + 5` from `k = 6`.
static H6_S8: [[u8; 16]; 3] = [
    [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 11],
    [2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 11, 11, 12, 12, 13],
    [4, 5, 5, 6, 6, 7, 7, 11, 11, 12, 12, 13, 13, 14, 14, 15],
];

/// Shuffles for [`S4::h6`]. The vector holds `s[-2..=5]` in bytes 0..8 and `s[6]` in
/// byte 15; the upper four lanes are zero.
static H6_S4: [[u8; 16]; 3] = [
    [0, 1, 1, 2, 2, 3, 3, 4, 128, 128, 128, 128, 128, 128, 128, 128],
    [2, 3, 3, 4, 4, 5, 5, 6, 128, 128, 128, 128, 128, 128, 128, 128],
    [4, 5, 5, 6, 6, 7, 7, 15, 128, 128, 128, 128, 128, 128, 128, 128],
];

/// Shuffles for [`Y16::h6`]. The low half holds `s[-2..=13]` and produces samples
/// 0..8 (`s[k]` is byte `k + 2`); the high half holds `s[3..=18]` and produces
/// samples 8..16 (`s[k]` is byte `k - 3`).
static H6_Y16: [[u8; 32]; 3] = [
    [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11],
    [2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13],
    [4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15],
];

macro_rules! px_xmm {
    ($(#[$m:meta])* $name:ident, $n:literal, $ld:ident, $st:ident $(, { $($extra:tt)* })?) => {
        $(#[$m])*
        #[derive(Clone, Copy)]
        struct $name(__m128i);

        impl Px for $name {
            const N: usize = $n;
            #[inline(always)]
            unsafe fn load(p: *const u8) -> Self {
                $name(_mm_unpacklo_epi8($ld(p), _mm_setzero_si128()))
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut u8) {
                $st(p, _mm_packus_epi16(self.0, self.0))
            }
            #[inline(always)]
            unsafe fn store_avg(self, p: *mut u8) {
                $st(p, _mm_avg_epu8(_mm_packus_epi16(self.0, self.0), $ld(p)))
            }
            #[inline(always)]
            unsafe fn copy(dst: *mut u8, src: *const u8) {
                $st(dst, $ld(src))
            }
            #[inline(always)]
            unsafe fn copy_avg(dst: *mut u8, src: *const u8) {
                $st(dst, _mm_avg_epu8($ld(src), $ld(dst)))
            }
            #[inline(always)]
            unsafe fn splat(v: i16) -> Self {
                $name(_mm_set1_epi16(v))
            }
            #[inline(always)]
            unsafe fn add(self, o: Self) -> Self {
                $name(_mm_add_epi16(self.0, o.0))
            }
            #[inline(always)]
            unsafe fn sub(self, o: Self) -> Self {
                $name(_mm_sub_epi16(self.0, o.0))
            }
            #[inline(always)]
            unsafe fn adds(self, o: Self) -> Self {
                $name(_mm_adds_epi16(self.0, o.0))
            }
            #[inline(always)]
            unsafe fn mullo(self, o: Self) -> Self {
                $name(_mm_mullo_epi16(self.0, o.0))
            }
            #[inline(always)]
            unsafe fn min(self, o: Self) -> Self {
                $name(_mm_min_epi16(self.0, o.0))
            }
            #[inline(always)]
            unsafe fn max(self, o: Self) -> Self {
                $name(_mm_max_epi16(self.0, o.0))
            }
            #[inline(always)]
            unsafe fn avg(self, o: Self) -> Self {
                $name(_mm_avg_epu16(self.0, o.0))
            }
            #[inline(always)]
            unsafe fn shl<const I: i32>(self) -> Self {
                $name(_mm_slli_epi16::<I>(self.0))
            }
            #[inline(always)]
            unsafe fn sra<const I: i32>(self) -> Self {
                $name(_mm_srai_epi16::<I>(self.0))
            }
            #[inline(always)]
            unsafe fn sra_var(self, count: __m128i) -> Self {
                $name(_mm_sra_epi16(self.0, count))
            }
            #[inline(always)]
            unsafe fn biweight(d: Self, s: Self, weights: i32, round: i32, count: __m128i, offset: i32) -> Self {
                let (w, r, o) = (_mm_set1_epi32(weights), _mm_set1_epi32(round), _mm_set1_epi32(offset));
                // Lanes (d, s) next to each other, times (wd, ws), summed in pairs.
                let lo = _mm_madd_epi16(_mm_unpacklo_epi16(d.0, s.0), w);
                let hi = _mm_madd_epi16(_mm_unpackhi_epi16(d.0, s.0), w);
                let lo = _mm_add_epi32(_mm_sra_epi32(_mm_add_epi32(lo, r), count), o);
                let hi = _mm_add_epi32(_mm_sra_epi32(_mm_add_epi32(hi, r), count), o);
                $name(_mm_packs_epi32(lo, hi))
            }
            $($($extra)*)?
        }
    };
}

px_xmm!(
    /// Two samples.
    X2,
    2,
    ld2,
    st2
);
px_xmm!(
    /// Four samples.
    X4,
    4,
    ld4,
    st4
);
px_xmm!(
    /// Eight samples.
    X8,
    8,
    ld8,
    st8
);

px_xmm!(
    /// Four samples, with the SSSE3 horizontal filters. Only used inside functions
    /// that enable SSSE3.
    S4,
    4,
    ld4,
    st4,
    {
        #[inline(always)]
        unsafe fn h6(s: *const u8) -> Self {
            S4(h6_madd(_mm_unpacklo_epi64(ld8(s.sub(2)), ld8(s.sub(1))), &H6_S4))
        }
        #[inline(always)]
        unsafe fn hblend(s: *const u8, mx: i32) -> Self {
            S4(_mm_maddubs_epi16(_mm_unpacklo_epi8(ld4(s), ld4(s.add(1))), pair(8 - mx, mx)))
        }
    }
);
px_xmm!(
    /// Eight samples, with the SSSE3 horizontal filters. Only used inside functions
    /// that enable SSSE3.
    S8,
    8,
    ld8,
    st8,
    {
        #[inline(always)]
        unsafe fn h6(s: *const u8) -> Self {
            S8(h6_madd(_mm_unpacklo_epi64(ld8(s.sub(2)), ld8(s.add(3))), &H6_S8))
        }
        #[inline(always)]
        unsafe fn hblend(s: *const u8, mx: i32) -> Self {
            S8(_mm_maddubs_epi16(_mm_unpacklo_epi8(ld8(s), ld8(s.add(1))), pair(8 - mx, mx)))
        }
    }
);

/// Sixteen samples in a 256-bit vector. Only used inside functions that enable AVX2.
#[derive(Clone, Copy)]
struct Y16(__m256i);

impl Y16 {
    /// The 16 lanes clipped to bytes.
    #[inline(always)]
    unsafe fn bytes(self) -> __m128i {
        _mm_packus_epi16(_mm256_castsi256_si128(self.0), _mm256_extracti128_si256::<1>(self.0))
    }
}

impl Px for Y16 {
    const N: usize = 16;
    #[inline(always)]
    unsafe fn load(p: *const u8) -> Self {
        Y16(_mm256_cvtepu8_epi16(ld16(p)))
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut u8) {
        st16(p, self.bytes())
    }
    #[inline(always)]
    unsafe fn store_avg(self, p: *mut u8) {
        st16(p, _mm_avg_epu8(self.bytes(), ld16(p)))
    }
    #[inline(always)]
    unsafe fn copy(dst: *mut u8, src: *const u8) {
        st16(dst, ld16(src))
    }
    #[inline(always)]
    unsafe fn copy_avg(dst: *mut u8, src: *const u8) {
        st16(dst, _mm_avg_epu8(ld16(src), ld16(dst)))
    }
    #[inline(always)]
    unsafe fn splat(v: i16) -> Self {
        Y16(_mm256_set1_epi16(v))
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        Y16(_mm256_add_epi16(self.0, o.0))
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        Y16(_mm256_sub_epi16(self.0, o.0))
    }
    #[inline(always)]
    unsafe fn adds(self, o: Self) -> Self {
        Y16(_mm256_adds_epi16(self.0, o.0))
    }
    #[inline(always)]
    unsafe fn mullo(self, o: Self) -> Self {
        Y16(_mm256_mullo_epi16(self.0, o.0))
    }
    #[inline(always)]
    unsafe fn min(self, o: Self) -> Self {
        Y16(_mm256_min_epi16(self.0, o.0))
    }
    #[inline(always)]
    unsafe fn max(self, o: Self) -> Self {
        Y16(_mm256_max_epi16(self.0, o.0))
    }
    #[inline(always)]
    unsafe fn avg(self, o: Self) -> Self {
        Y16(_mm256_avg_epu16(self.0, o.0))
    }
    #[inline(always)]
    unsafe fn shl<const I: i32>(self) -> Self {
        Y16(_mm256_slli_epi16::<I>(self.0))
    }
    #[inline(always)]
    unsafe fn sra<const I: i32>(self) -> Self {
        Y16(_mm256_srai_epi16::<I>(self.0))
    }
    #[inline(always)]
    unsafe fn sra_var(self, count: __m128i) -> Self {
        Y16(_mm256_sra_epi16(self.0, count))
    }
    #[inline(always)]
    unsafe fn biweight(d: Self, s: Self, weights: i32, round: i32, count: __m128i, offset: i32) -> Self {
        let (w, r, o) = (_mm256_set1_epi32(weights), _mm256_set1_epi32(round), _mm256_set1_epi32(offset));
        // The unpacks and the pack work inside each 128-bit half, so the order of
        // the samples is kept.
        let lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(d.0, s.0), w);
        let hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(d.0, s.0), w);
        let lo = _mm256_add_epi32(_mm256_sra_epi32(_mm256_add_epi32(lo, r), count), o);
        let hi = _mm256_add_epi32(_mm256_sra_epi32(_mm256_add_epi32(hi, r), count), o);
        Y16(_mm256_packs_epi32(lo, hi))
    }
    #[inline(always)]
    unsafe fn h6(s: *const u8) -> Self {
        let x = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld16(s.sub(2))), ld16(s.add(3)));
        let tap = |j: usize| _mm256_shuffle_epi8(x, _mm256_loadu_si256(H6_Y16[j].as_ptr() as *const __m256i));
        let outer = _mm256_maddubs_epi16(tap(0), _mm256_broadcastsi128_si256(pair(1, -5)));
        let inner = _mm256_maddubs_epi16(tap(1), _mm256_broadcastsi128_si256(pair(20, 20)));
        let far = _mm256_maddubs_epi16(tap(2), _mm256_broadcastsi128_si256(pair(-5, 1)));
        Y16(_mm256_add_epi16(_mm256_add_epi16(outer, inner), far))
    }
}

// ---------------------------------------------------------------------------
// Luma quarter-sample interpolation
// ---------------------------------------------------------------------------

/// `a - 5b + 20c + 20d - 5e + f`. For samples the result is in -2550..=10710.
#[inline(always)]
unsafe fn tap6<V: Px>(a: V, b: V, c: V, d: V, e: V, f: V) -> V {
    // 20(c + d) - 5(b + e) = 5t with t = 4(c + d) - (b + e).
    let t = c.add(d).shl::<2>().sub(b.add(e));
    a.add(f).add(t.add(t.shl::<2>()))
}

/// Half sample from an unrounded one-dimensional filter value, not yet clipped
/// (storing clips; an average needs [`Px::clip8`] first).
#[inline(always)]
unsafe fn round5<V: Px>(v: V) -> V {
    v.add(V::splat(16)).sra::<5>()
}

/// Centre half sample from six rows of unrounded horizontal values, not yet clipped:
/// `(tap6(w) + 512) >> 10` up to the clip, without leaving 16 bits.
///
/// With `a`, `b`, `c` the sums of the outer, middle and inner pair,
/// `(a - 5b + 20c) >> 4` equals `((((a - b) >> 2) - b + c) >> 2) + c` (the shifts
/// floor, and a floor of a floor is the floor of the whole). Every step fits in 16
/// bits except `- b + c`, which can leave them by a few hundred; where it does, the
/// exact result is far outside `0..=255` on the same side, so saturating that one
/// addition gives the same clipped sample.
#[inline(always)]
unsafe fn hv6<V: Px>(w0: V, w1: V, w2: V, w3: V, w4: V, w5: V) -> V {
    let (a, b, c) = (w0.add(w5), w1.add(w4), w2.add(w3));
    let t = a.sub(b).sra::<2>().sub(b).adds(c).sra::<2>().add(c);
    t.add(V::splat(32)).sra::<6>()
}

#[inline(always)]
unsafe fn put<V: Px, const AVG: bool>(v: V, d: *mut u8) {
    if AVG {
        v.store_avg(d)
    } else {
        v.store(d)
    }
}

/// Quarter-sample interpolation of a block `V::N` wide and `H` high. `mx` and `my`
/// are constants at every call site, so each instance keeps one of the branches.
/// Sample names in the comments follow Figure 8-4 of the standard.
#[inline(always)]
unsafe fn qpel_block<V: Px, const H: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    st: isize,
    mx: usize,
    my: usize,
) {
    let h = H as isize;
    if mx == 0 && my == 0 {
        for y in 0..h {
            if AVG {
                V::copy_avg(dst.offset(y * st), src.offset(y * st))
            } else {
                V::copy(dst.offset(y * st), src.offset(y * st))
            }
        }
    } else if my == 0 {
        // a, b, c
        for y in 0..h {
            let s = src.offset(y * st);
            let b = round5(V::h6(s));
            let v = match mx {
                1 => b.clip8().avg(V::load(s)),
                3 => b.clip8().avg(V::load(s.add(1))),
                _ => b,
            };
            put::<V, AVG>(v, dst.offset(y * st));
        }
    } else if mx == 0 {
        // d, h, n
        let mut r = [
            V::load(src.offset(-2 * st)),
            V::load(src.offset(-st)),
            V::load(src),
            V::load(src.offset(st)),
            V::load(src.offset(2 * st)),
        ];
        for y in 0..h {
            let n = V::load(src.offset((y + 3) * st));
            let hh = round5(tap6(r[0], r[1], r[2], r[3], r[4], n));
            let v = match my {
                1 => hh.clip8().avg(r[2]),
                3 => hh.clip8().avg(r[3]),
                _ => hh,
            };
            put::<V, AVG>(v, dst.offset(y * st));
            r = [r[1], r[2], r[3], r[4], n];
        }
    } else if mx == 2 {
        // f, j, q: j, averaged with b of this row or of the next one.
        let mut w = [
            V::h6(src.offset(-2 * st)),
            V::h6(src.offset(-st)),
            V::h6(src),
            V::h6(src.offset(st)),
            V::h6(src.offset(2 * st)),
        ];
        for y in 0..h {
            let n = V::h6(src.offset((y + 3) * st));
            let j = hv6(w[0], w[1], w[2], w[3], w[4], n);
            let v = match my {
                1 => j.clip8().avg(round5(w[2]).clip8()),
                3 => j.clip8().avg(round5(w[3]).clip8()),
                _ => j,
            };
            put::<V, AVG>(v, dst.offset(y * st));
            w = [w[1], w[2], w[3], w[4], n];
        }
    } else {
        // The vertical half sample of this column (h) or of the next one (m).
        let col = src.add((mx == 3) as usize);
        let mut r = [
            V::load(col.offset(-2 * st)),
            V::load(col.offset(-st)),
            V::load(col),
            V::load(col.offset(st)),
            V::load(col.offset(2 * st)),
        ];
        if my == 2 {
            // i, k: averaged with j.
            let mut w = [
                V::h6(src.offset(-2 * st)),
                V::h6(src.offset(-st)),
                V::h6(src),
                V::h6(src.offset(st)),
                V::h6(src.offset(2 * st)),
            ];
            for y in 0..h {
                let n = V::h6(src.offset((y + 3) * st));
                let nr = V::load(col.offset((y + 3) * st));
                let j = hv6(w[0], w[1], w[2], w[3], w[4], n);
                let hh = round5(tap6(r[0], r[1], r[2], r[3], r[4], nr));
                put::<V, AVG>(j.clip8().avg(hh.clip8()), dst.offset(y * st));
                w = [w[1], w[2], w[3], w[4], n];
                r = [r[1], r[2], r[3], r[4], nr];
            }
        } else {
            // e, g, p, r: averaged with b of this row (my 1) or of the next one (my 3).
            let brow = src.offset(if my == 3 { st } else { 0 });
            for y in 0..h {
                let nr = V::load(col.offset((y + 3) * st));
                let hh = round5(tap6(r[0], r[1], r[2], r[3], r[4], nr));
                let b = round5(V::h6(brow.offset(y * st)));
                put::<V, AVG>(b.clip8().avg(hh.clip8()), dst.offset(y * st));
                r = [r[1], r[2], r[3], r[4], nr];
            }
        }
    }
}

/// A `W`x`H` block with the vector types of a tier: `V16` for 16 sample wide blocks
/// (8 samples, applied twice, or 16), `V8` and `V4` for the narrower ones.
#[inline(always)]
unsafe fn qpel_any<V16: Px, V8: Px, V4: Px, const W: usize, const H: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    st: isize,
    mx: usize,
    my: usize,
) {
    match W {
        16 => {
            let mut x = 0;
            while x < 16 {
                qpel_block::<V16, H, AVG>(dst.add(x), src.add(x), st, mx, my);
                x += V16::N;
            }
        }
        8 => qpel_block::<V8, H, AVG>(dst, src, st, mx, my),
        _ => qpel_block::<V4, H, AVG>(dst, src, st, mx, my),
    }
}

// ---------------------------------------------------------------------------
// Chroma eighth-sample interpolation
// ---------------------------------------------------------------------------

/// Bilinear interpolation, `V::N` wide. The horizontal blend `(8 - mx) * s0 + mx * s1`
/// of each source row is computed once and shared by the two output rows using it.
#[inline(always)]
unsafe fn chroma<V: Px, const AVG: bool>(dst: *mut u8, src: *const u8, st: isize, h: i32, mx: i32, my: i32) {
    let h = h as isize;
    if mx == 0 && my == 0 {
        for y in 0..h {
            if AVG {
                V::copy_avg(dst.offset(y * st), src.offset(y * st))
            } else {
                V::copy(dst.offset(y * st), src.offset(y * st))
            }
        }
        return;
    }
    let (ra, rb) = (V::splat((8 - my) as i16), V::splat(my as i16));
    if my == 0 {
        // ((8 - mx) * s0 + mx * s1) * 8, rounded and shifted by 6.
        for y in 0..h {
            let v = V::hblend(src.offset(y * st), mx);
            put::<V, AVG>(v.add(V::splat(4)).sra::<3>(), dst.offset(y * st));
        }
    } else if mx == 0 {
        let mut top = V::load(src);
        for y in 0..h {
            let bot = V::load(src.offset((y + 1) * st));
            let v = top.mullo(ra).add(bot.mullo(rb));
            put::<V, AVG>(v.add(V::splat(4)).sra::<3>(), dst.offset(y * st));
            top = bot;
        }
    } else {
        // At most 8 * 255 per row and 64 * 255 + 32 in total: fits in 16 bits.
        let mut top = V::hblend(src, mx);
        for y in 0..h {
            let bot = V::hblend(src.offset((y + 1) * st), mx);
            let v = top.mullo(ra).add(bot.mullo(rb));
            put::<V, AVG>(v.add(V::splat(32)).sra::<6>(), dst.offset(y * st));
            top = bot;
        }
    }
}

// ---------------------------------------------------------------------------
// Weighted prediction
// ---------------------------------------------------------------------------

/// Explicit weighting of `w` samples per row, `V::N` at a time.
///
/// `x * weight` is at most 255 * 128 in magnitude and the rounding term at most 64,
/// so the product stays in 16 bits. Adding the offset saturates; a saturated sum is
/// outside `0..=255` on the same side as the exact one.
#[inline(always)]
unsafe fn weight<V: Px>(block: *mut u8, st: isize, w: usize, h: i32, log2_denom: i32, weight: i32, offset: i32) {
    let wv = V::splat(weight as i16);
    let round = V::splat(if log2_denom >= 1 { 1 << (log2_denom - 1) } else { 0 });
    let ov = V::splat(offset as i16);
    let count = _mm_cvtsi32_si128(log2_denom);
    for y in 0..h as isize {
        let mut x = 0;
        while x < w {
            let p = block.offset(y * st).add(x);
            V::load(p).mullo(wv).add(round).sra_var(count).adds(ov).store(p);
            x += V::N;
        }
    }
}

/// Bi-predictive weighting of `w` samples per row, `V::N` at a time.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn biweight<V: Px>(
    dst: *mut u8,
    src: *const u8,
    st: isize,
    w: usize,
    h: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    let pair = (weights << 16) | (weightd & 0xffff);
    let count = _mm_cvtsi32_si128(log2_denom + 1);
    for y in 0..h as isize {
        let mut x = 0;
        while x < w {
            let d = dst.offset(y * st).add(x);
            let s = src.offset(y * st).add(x);
            V::biweight(V::load(d), V::load(s), pair, 1 << log2_denom, count, offset).store(d);
            x += V::N;
        }
    }
}

// ---------------------------------------------------------------------------
// Inverse transforms
// ---------------------------------------------------------------------------

/// The 4-point transform across four vectors.
#[inline(always)]
unsafe fn idct4_1d(d: [__m128i; 4]) -> [__m128i; 4] {
    let e0 = _mm_add_epi16(d[0], d[2]);
    let e1 = _mm_sub_epi16(d[0], d[2]);
    let e2 = _mm_sub_epi16(_mm_srai_epi16::<1>(d[1]), d[3]);
    let e3 = _mm_add_epi16(d[1], _mm_srai_epi16::<1>(d[3]));
    [_mm_add_epi16(e0, e3), _mm_add_epi16(e1, e2), _mm_sub_epi16(e1, e2), _mm_sub_epi16(e0, e3)]
}

/// Transposes four vectors of four lanes (the low halves).
#[inline(always)]
unsafe fn transpose4(v: [__m128i; 4]) -> [__m128i; 4] {
    let t0 = _mm_unpacklo_epi16(v[0], v[1]);
    let t1 = _mm_unpacklo_epi16(v[2], v[3]);
    let u0 = _mm_unpacklo_epi32(t0, t1);
    let u1 = _mm_unpackhi_epi32(t0, t1);
    [u0, _mm_srli_si128::<8>(u0), u1, _mm_srli_si128::<8>(u1)]
}

/// `(r + 32) >> 6`. The addition saturates: a residual that large clips the
/// sample either way.
#[inline(always)]
unsafe fn round6(r: __m128i) -> __m128i {
    _mm_srai_epi16::<6>(_mm_adds_epi16(r, _mm_set1_epi16(32)))
}

/// 4x4 inverse transform and add. `TR`: the block is stored transposed.
///
/// The first pass transforms every row, which needs the columns as vectors: a
/// transposed block provides them as stored.
#[inline(always)]
unsafe fn idct4<const TR: bool>(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = block as *mut __m128i;
    let (lo, hi) = (_mm_loadu_si128(b), _mm_loadu_si128(b.add(1)));
    let mut v = [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)];
    if !TR {
        v = transpose4(v);
    }
    let r = idct4_1d(transpose4(idct4_1d(v)));
    _mm_storeu_si128(b, _mm_setzero_si128());
    _mm_storeu_si128(b.add(1), _mm_setzero_si128());
    for (i, row) in r.iter().enumerate() {
        let d = dst.offset(i as isize * stride);
        let p = _mm_unpacklo_epi8(ld4(d), _mm_setzero_si128());
        let p = _mm_add_epi16(p, round6(*row));
        st4(d, _mm_packus_epi16(p, p));
    }
}

/// The 8-point transform across eight vectors.
#[inline(always)]
unsafe fn idct8_1d(d: [__m128i; 8]) -> [__m128i; 8] {
    macro_rules! add {
        ($a:expr, $b:expr) => {
            _mm_add_epi16($a, $b)
        };
    }
    macro_rules! sub {
        ($a:expr, $b:expr) => {
            _mm_sub_epi16($a, $b)
        };
    }
    macro_rules! sar {
        ($a:expr, $n:literal) => {
            _mm_srai_epi16::<$n>($a)
        };
    }
    let e0 = add!(d[0], d[4]);
    let e1 = sub!(sub!(sub!(d[5], d[3]), d[7]), sar!(d[7], 1));
    let e2 = sub!(d[0], d[4]);
    let e3 = sub!(sub!(add!(d[1], d[7]), d[3]), sar!(d[3], 1));
    let e4 = sub!(sar!(d[2], 1), d[6]);
    let e5 = add!(add!(sub!(d[7], d[1]), d[5]), sar!(d[5], 1));
    let e6 = add!(d[2], sar!(d[6], 1));
    let e7 = add!(add!(add!(d[3], d[5]), d[1]), sar!(d[1], 1));
    let f0 = add!(e0, e6);
    let f1 = add!(e1, sar!(e7, 2));
    let f2 = add!(e2, e4);
    let f3 = add!(e3, sar!(e5, 2));
    let f4 = sub!(e2, e4);
    let f5 = sub!(sar!(e3, 2), e5);
    let f6 = sub!(e0, e6);
    let f7 = sub!(e7, sar!(e1, 2));
    [add!(f0, f7), add!(f2, f5), add!(f4, f3), add!(f6, f1), sub!(f6, f1), sub!(f4, f3), sub!(f2, f5), sub!(f0, f7)]
}

/// Transposes eight vectors of eight 16-bit lanes.
#[inline(always)]
unsafe fn transpose8(a: [__m128i; 8]) -> [__m128i; 8] {
    let b0 = _mm_unpacklo_epi16(a[0], a[1]);
    let b1 = _mm_unpackhi_epi16(a[0], a[1]);
    let b2 = _mm_unpacklo_epi16(a[2], a[3]);
    let b3 = _mm_unpackhi_epi16(a[2], a[3]);
    let b4 = _mm_unpacklo_epi16(a[4], a[5]);
    let b5 = _mm_unpackhi_epi16(a[4], a[5]);
    let b6 = _mm_unpacklo_epi16(a[6], a[7]);
    let b7 = _mm_unpackhi_epi16(a[6], a[7]);
    let c0 = _mm_unpacklo_epi32(b0, b2);
    let c1 = _mm_unpackhi_epi32(b0, b2);
    let c2 = _mm_unpacklo_epi32(b1, b3);
    let c3 = _mm_unpackhi_epi32(b1, b3);
    let c4 = _mm_unpacklo_epi32(b4, b6);
    let c5 = _mm_unpackhi_epi32(b4, b6);
    let c6 = _mm_unpacklo_epi32(b5, b7);
    let c7 = _mm_unpackhi_epi32(b5, b7);
    [
        _mm_unpacklo_epi64(c0, c4),
        _mm_unpackhi_epi64(c0, c4),
        _mm_unpacklo_epi64(c1, c5),
        _mm_unpackhi_epi64(c1, c5),
        _mm_unpacklo_epi64(c2, c6),
        _mm_unpackhi_epi64(c2, c6),
        _mm_unpacklo_epi64(c3, c7),
        _mm_unpackhi_epi64(c3, c7),
    ]
}

/// 8x8 inverse transform and add. `TR`: the block is stored transposed.
#[inline(always)]
unsafe fn idct8<const TR: bool>(dst: *mut u8, stride: isize, block: *mut i16) {
    let b = block as *mut __m128i;
    let mut v = [_mm_setzero_si128(); 8];
    for (i, x) in v.iter_mut().enumerate() {
        *x = _mm_loadu_si128(b.add(i));
        _mm_storeu_si128(b.add(i), _mm_setzero_si128());
    }
    if !TR {
        v = transpose8(v);
    }
    let r = idct8_1d(transpose8(idct8_1d(v)));
    for (i, row) in r.iter().enumerate() {
        let d = dst.offset(i as isize * stride);
        let p = _mm_unpacklo_epi8(ld8(d), _mm_setzero_si128());
        let p = _mm_add_epi16(p, round6(*row));
        st8(d, _mm_packus_epi16(p, p));
    }
}

/// Adds the rounded DC to an `N`x`N` block (`N` = 4 or 8), exact for any value: a DC
/// beyond +-255 saturates every sample, like the clip of the reference.
#[inline(always)]
unsafe fn idct_dc<const N: usize>(dst: *mut u8, stride: isize, block: *mut i16) {
    let dc = (*block as i32 + 32) >> 6;
    *block = 0;
    let up = _mm_set1_epi8(dc.clamp(0, 255) as u8 as i8);
    let down = _mm_set1_epi8((-dc).clamp(0, 255) as u8 as i8);
    for y in 0..N as isize {
        let d = dst.offset(y * stride);
        if N == 4 {
            st4(d, _mm_subs_epu8(_mm_adds_epu8(ld4(d), up), down));
        } else {
            st8(d, _mm_subs_epu8(_mm_adds_epu8(ld8(d), up), down));
        }
    }
}

// ---------------------------------------------------------------------------
// Deblocking
// ---------------------------------------------------------------------------
//
// The conditions are evaluated on bytes (16 samples of an edge per vector, 8 for
// chroma). The filters themselves need 9 to 11 bits and run on 16-bit lanes.

/// How the 16 bytes of an edge are widened to 16-bit lanes: in two halves, or at
/// once in a 256-bit vector.
trait Wide {
    type V: Px;
    /// Number of vectors the 16 bytes are split into.
    const PARTS: usize;
    /// Zero extends the bytes of part `part`.
    unsafe fn widen(b: __m128i, part: usize) -> Self::V;
    /// Clips the parts back to bytes.
    unsafe fn narrow(v: [Self::V; 2]) -> __m128i;
}

/// Two vectors of 8 lanes.
struct Halves;

impl Wide for Halves {
    type V = X8;
    const PARTS: usize = 2;
    #[inline(always)]
    unsafe fn widen(b: __m128i, part: usize) -> X8 {
        if part == 0 {
            X8(_mm_unpacklo_epi8(b, _mm_setzero_si128()))
        } else {
            X8(_mm_unpackhi_epi8(b, _mm_setzero_si128()))
        }
    }
    #[inline(always)]
    unsafe fn narrow(v: [X8; 2]) -> __m128i {
        _mm_packus_epi16(v[0].0, v[1].0)
    }
}

/// Only the low 8 bytes (chroma edges).
struct Low;

impl Wide for Low {
    type V = X8;
    const PARTS: usize = 1;
    #[inline(always)]
    unsafe fn widen(b: __m128i, _part: usize) -> X8 {
        X8(_mm_unpacklo_epi8(b, _mm_setzero_si128()))
    }
    #[inline(always)]
    unsafe fn narrow(v: [X8; 2]) -> __m128i {
        _mm_packus_epi16(v[0].0, v[0].0)
    }
}

/// One vector of 16 lanes (AVX2).
struct Whole;

impl Wide for Whole {
    type V = Y16;
    const PARTS: usize = 1;
    #[inline(always)]
    unsafe fn widen(b: __m128i, _part: usize) -> Y16 {
        Y16(_mm256_cvtepu8_epi16(b))
    }
    #[inline(always)]
    unsafe fn narrow(v: [Y16; 2]) -> __m128i {
        v[0].bytes()
    }
}

#[inline(always)]
unsafe fn absdiff(a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
}

/// Byte mask of `x < n` (unsigned) for `n` in `1..=255`.
#[inline(always)]
unsafe fn below(x: __m128i, n: i32) -> __m128i {
    _mm_cmpeq_epi8(_mm_subs_epu8(x, _mm_set1_epi8((n - 1) as u8 as i8)), _mm_setzero_si128())
}

/// `m ? a : b` per byte.
#[inline(always)]
unsafe fn select(m: __m128i, a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b))
}

/// The samples for which the edge is filtered at all; `alpha` and `beta` in `1..=255`.
#[inline(always)]
unsafe fn edge_mask(p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, alpha: i32, beta: i32) -> __m128i {
    let a = below(absdiff(p0, q0), alpha);
    let b = _mm_and_si128(below(absdiff(p1, p0), beta), below(absdiff(q1, q0), beta));
    _mm_and_si128(a, b)
}

/// `p0 + delta`, `q0 - delta` with
/// `delta = clamp((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc)`; `tc` in bytes,
/// at most 127.
#[inline(always)]
unsafe fn delta_p0q0<W: Wide>(p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, tc: __m128i) -> (__m128i, __m128i) {
    let mut np = [W::V::splat(0); 2];
    let mut nq = np;
    for part in 0..W::PARTS {
        let (p1w, p0w, q0w, q1w) = (W::widen(p1, part), W::widen(p0, part), W::widen(q0, part), W::widen(q1, part));
        let tcw = W::widen(tc, part);
        let d = q0w.sub(p0w).shl::<2>().add(p1w.sub(q1w)).add(W::V::splat(4)).sra::<3>();
        let d = d.min(tcw).max(W::V::splat(0).sub(tcw));
        np[part] = p0w.add(d);
        nq[part] = q0w.sub(d);
    }
    (W::narrow(np), W::narrow(nq))
}

/// `p1 + clamp((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1, -lim, lim)` on bytes.
///
/// `(p2 + avg - 2 * p1) >> 1` is `((p2 + avg) >> 1) - p1`, so the result is
/// `(p2 + avg) >> 1` clamped to `p1 - lim ..= p1 + lim`; the bounds may saturate
/// because the clamped value is a byte itself.
#[inline(always)]
unsafe fn luma_p1(p2: __m128i, p1: __m128i, avg: __m128i, lim: __m128i) -> __m128i {
    // The rounding average minus the rounding bit is the floored average.
    let odd = _mm_and_si128(_mm_xor_si128(p2, avg), _mm_set1_epi8(1));
    let t = _mm_sub_epi8(_mm_avg_epu8(p2, avg), odd);
    _mm_max_epu8(_mm_min_epu8(t, _mm_adds_epu8(p1, lim)), _mm_subs_epu8(p1, lim))
}

/// Four `tc0` entries, each repeated `1 << log2` times (2 or 4).
#[inline(always)]
unsafe fn spread_tc0(tc0: *const i8, quad: bool) -> __m128i {
    let t = ld4(tc0 as *const u8);
    let t = _mm_unpacklo_epi8(t, t);
    if quad {
        _mm_unpacklo_epi16(t, t)
    } else {
        t
    }
}

/// bS < 4 luma filter of 16 samples. Returns the new `[p1, p0, q0, q1]`, or `None`
/// when no sample changes.
#[inline(always)]
unsafe fn luma_core<W: Wide>(v: [__m128i; 6], alpha: i32, beta: i32, tc0: *const i8) -> Option<[__m128i; 4]> {
    if alpha == 0 || beta == 0 {
        return None;
    }
    let [p2, p1, p0, q0, q1, q2] = v;
    let t = spread_tc0(tc0, true);
    let valid = _mm_cmpgt_epi8(t, _mm_set1_epi8(-1));
    let mask = _mm_and_si128(edge_mask(p1, p0, q0, q1, alpha, beta), valid);
    if _mm_movemask_epi8(mask) == 0 {
        return None;
    }
    let ap = _mm_and_si128(below(absdiff(p2, p0), beta), mask);
    let aq = _mm_and_si128(below(absdiff(q2, q0), beta), mask);
    let t = _mm_and_si128(t, mask);
    let avg = _mm_avg_epu8(p0, q0);
    // A zero limit leaves p1 / q1 as they are.
    let np1 = luma_p1(p2, p1, avg, _mm_and_si128(t, ap));
    let nq1 = luma_p1(q2, q1, avg, _mm_and_si128(t, aq));
    // tc = tc0 + ap + aq (the masks are -1 where set); 0 outside the mask.
    let tc = _mm_sub_epi8(_mm_sub_epi8(t, ap), aq);
    let (np0, nq0) = delta_p0q0::<W>(p1, p0, q0, q1, tc);
    Some([np1, np0, nq0, nq1])
}

/// bS == 4 luma filter of 16 samples; `v` is p3 .. q3. Returns the new
/// `[p2, p1, p0, q0, q1, q2]`, or `None` when no sample changes.
#[inline(always)]
unsafe fn luma_intra_core<W: Wide>(v: [__m128i; 8], alpha: i32, beta: i32) -> Option<[__m128i; 6]> {
    if alpha == 0 || beta == 0 {
        return None;
    }
    let [p3, p2, p1, p0, q0, q1, q2, q3] = v;
    let mask = edge_mask(p1, p0, q0, q1, alpha, beta);
    if _mm_movemask_epi8(mask) == 0 {
        return None;
    }
    let small = _mm_and_si128(below(absdiff(p0, q0), (alpha >> 2) + 2), mask);
    let strong_p = _mm_and_si128(below(absdiff(p2, p0), beta), small);
    let strong_q = _mm_and_si128(below(absdiff(q2, q0), beta), small);
    let z = [W::V::splat(0); 2];
    let (mut sp0, mut sp1, mut sp2, mut wp0) = (z, z, z, z);
    let (mut sq0, mut sq1, mut sq2, mut wq0) = (z, z, z, z);
    for part in 0..W::PARTS {
        let w = |b: __m128i| W::widen(b, part);
        let (p3, p2, p1, p0, q0, q1, q2, q3) = (w(p3), w(p2), w(p1), w(p0), w(q0), w(q1), w(q2), w(q3));
        let (two, four) = (W::V::splat(2), W::V::splat(4));
        let s = p0.add(q0);
        // (p2 + 2*p1 + 2*p0 + 2*q0 + q1 + 4) >> 3
        sp0[part] = p2.add(q1).add(p1.add(s).shl::<1>()).add(four).sra::<3>();
        // (p2 + p1 + p0 + q0 + 2) >> 2
        sp1[part] = p2.add(p1).add(s).add(two).sra::<2>();
        // (2*p3 + 3*p2 + p1 + p0 + q0 + 4) >> 3
        sp2[part] = p3.add(p2).shl::<1>().add(p2).add(p1).add(s).add(four).sra::<3>();
        // (2*p1 + p0 + q1 + 2) >> 2
        wp0[part] = p1.shl::<1>().add(p0).add(q1).add(two).sra::<2>();
        sq0[part] = q2.add(p1).add(q1.add(s).shl::<1>()).add(four).sra::<3>();
        sq1[part] = q2.add(q1).add(s).add(two).sra::<2>();
        sq2[part] = q3.add(q2).shl::<1>().add(q2).add(q1).add(s).add(four).sra::<3>();
        wq0[part] = q1.shl::<1>().add(q0).add(p1).add(two).sra::<2>();
    }
    let n = |v: [W::V; 2]| W::narrow(v);
    Some([
        select(strong_p, n(sp2), p2),
        select(strong_p, n(sp1), p1),
        select(strong_p, n(sp0), select(mask, n(wp0), p0)),
        select(strong_q, n(sq0), select(mask, n(wq0), q0)),
        select(strong_q, n(sq1), q1),
        select(strong_q, n(sq2), q2),
    ])
}

/// bS < 4 chroma filter of the low 8 samples; returns the new `(p0, q0)`.
#[inline(always)]
unsafe fn chroma_core(v: [__m128i; 4], alpha: i32, beta: i32, tc0: *const i8) -> Option<(__m128i, __m128i)> {
    if alpha == 0 || beta == 0 {
        return None;
    }
    let [p1, p0, q0, q1] = v;
    let t = spread_tc0(tc0, false);
    let valid = _mm_cmpgt_epi8(t, _mm_set1_epi8(-1));
    let mask = _mm_and_si128(edge_mask(p1, p0, q0, q1, alpha, beta), valid);
    // tc = tc0 + 1 where the sample is filtered, else 0.
    let tc = _mm_and_si128(_mm_add_epi8(t, _mm_set1_epi8(1)), mask);
    Some(delta_p0q0::<Low>(p1, p0, q0, q1, tc))
}

/// bS == 4 chroma filter of the low 8 samples; returns the new `(p0, q0)`.
#[inline(always)]
unsafe fn chroma_intra_core(v: [__m128i; 4], alpha: i32, beta: i32) -> Option<(__m128i, __m128i)> {
    if alpha == 0 || beta == 0 {
        return None;
    }
    let [p1, p0, q0, q1] = v;
    let mask = edge_mask(p1, p0, q0, q1, alpha, beta);
    let w = |b: __m128i| X8(_mm_unpacklo_epi8(b, _mm_setzero_si128()));
    let (p1w, p0w, q0w, q1w) = (w(p1), w(p0), w(q0), w(q1));
    let two = X8::splat(2);
    let np0 = p1w.shl::<1>().add(p0w).add(q1w).add(two).sra::<2>();
    let nq0 = q1w.shl::<1>().add(q0w).add(p1w).add(two).sra::<2>();
    Some((select(mask, _mm_packus_epi16(np0.0, np0.0), p0), select(mask, _mm_packus_epi16(nq0.0, nq0.0), q0)))
}

/// Transposes 8 rows of 8 bytes (low halves). Element `i` of the result holds
/// column `2 * i` in its low and column `2 * i + 1` in its high half.
#[inline(always)]
unsafe fn transpose8x8_bytes(r: [__m128i; 8]) -> [__m128i; 4] {
    let a0 = _mm_unpacklo_epi8(r[0], r[1]);
    let a1 = _mm_unpacklo_epi8(r[2], r[3]);
    let a2 = _mm_unpacklo_epi8(r[4], r[5]);
    let a3 = _mm_unpacklo_epi8(r[6], r[7]);
    let b0 = _mm_unpacklo_epi16(a0, a1);
    let b1 = _mm_unpackhi_epi16(a0, a1);
    let b2 = _mm_unpacklo_epi16(a2, a3);
    let b3 = _mm_unpackhi_epi16(a2, a3);
    [_mm_unpacklo_epi32(b0, b2), _mm_unpackhi_epi32(b0, b2), _mm_unpacklo_epi32(b1, b3), _mm_unpackhi_epi32(b1, b3)]
}

/// Columns `base .. base + 8` of 16 rows as 8 vectors of 16 bytes.
#[inline(always)]
unsafe fn load_cols_16x8(base: *const u8, stride: isize) -> [__m128i; 8] {
    let mut top = [_mm_setzero_si128(); 8];
    let mut bot = top;
    for i in 0..8 {
        top[i] = ld8(base.offset(i as isize * stride));
        bot[i] = ld8(base.offset((i as isize + 8) * stride));
    }
    let (t, b) = (transpose8x8_bytes(top), transpose8x8_bytes(bot));
    [
        _mm_unpacklo_epi64(t[0], b[0]),
        _mm_unpackhi_epi64(t[0], b[0]),
        _mm_unpacklo_epi64(t[1], b[1]),
        _mm_unpackhi_epi64(t[1], b[1]),
        _mm_unpacklo_epi64(t[2], b[2]),
        _mm_unpackhi_epi64(t[2], b[2]),
        _mm_unpacklo_epi64(t[3], b[3]),
        _mm_unpackhi_epi64(t[3], b[3]),
    ]
}

/// Writes four columns of 16 rows to `base .. base + 4`.
#[inline(always)]
unsafe fn store_cols_16x4(base: *mut u8, stride: isize, c: [__m128i; 4]) {
    let (a, ah) = (_mm_unpacklo_epi8(c[0], c[1]), _mm_unpackhi_epi8(c[0], c[1]));
    let (b, bh) = (_mm_unpacklo_epi8(c[2], c[3]), _mm_unpackhi_epi8(c[2], c[3]));
    let quads =
        [_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(ah, bh), _mm_unpackhi_epi16(ah, bh)];
    for (k, quad) in quads.iter().enumerate() {
        let mut v = *quad;
        for j in 0..4 {
            st4(base.offset((k * 4 + j) as isize * stride), v);
            v = _mm_srli_si128::<4>(v);
        }
    }
}

/// Writes eight columns of 16 rows to `base .. base + 8`.
#[inline(always)]
unsafe fn store_cols_16x8(base: *mut u8, stride: isize, c: [__m128i; 8]) {
    for half in 0..2 {
        let mut cols = c;
        if half == 1 {
            for v in cols.iter_mut() {
                *v = _mm_srli_si128::<8>(*v);
            }
        }
        let rows = transpose8x8_bytes(cols);
        for (i, v) in rows.iter().enumerate() {
            let row = base.offset((half * 8 + i * 2) as isize * stride);
            st8(row, *v);
            st8(row.offset(stride), _mm_srli_si128::<8>(*v));
        }
    }
}

#[inline(always)]
unsafe fn loop_luma_v<W: Wide>(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    let row = |k: isize| pix.offset(k * stride);
    let v = [ld16(row(-3)), ld16(row(-2)), ld16(row(-1)), ld16(row(0)), ld16(row(1)), ld16(row(2))];
    if let Some(n) = luma_core::<W>(v, alpha, beta, tc0) {
        st16(row(-2), n[0]);
        st16(row(-1), n[1]);
        st16(row(0), n[2]);
        st16(row(1), n[3]);
    }
}

#[inline(always)]
unsafe fn loop_luma_h<W: Wide>(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    let c = load_cols_16x8(pix.sub(4), stride);
    if let Some(n) = luma_core::<W>([c[1], c[2], c[3], c[4], c[5], c[6]], alpha, beta, tc0) {
        store_cols_16x4(pix.sub(2), stride, n);
    }
}

#[inline(always)]
unsafe fn loop_luma_intra_v<W: Wide>(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    let row = |k: isize| pix.offset(k * stride);
    let mut v = [_mm_setzero_si128(); 8];
    for (k, x) in v.iter_mut().enumerate() {
        *x = ld16(row(k as isize - 4));
    }
    if let Some(n) = luma_intra_core::<W>(v, alpha, beta) {
        for (k, x) in n.iter().enumerate() {
            st16(row(k as isize - 3), *x);
        }
    }
}

/// Rewrites columns `pix - 4` and `pix + 3` with their own values.
#[inline(always)]
unsafe fn loop_luma_intra_h<W: Wide>(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    let c = load_cols_16x8(pix.sub(4), stride);
    if let Some(n) = luma_intra_core::<W>(c, alpha, beta) {
        store_cols_16x8(pix.sub(4), stride, [c[0], n[0], n[1], n[2], n[3], n[4], n[5], c[7]]);
    }
}

/// Rows p1, p0, q0, q1 of a horizontal chroma edge (low halves).
#[inline(always)]
unsafe fn chroma_rows(pix: *const u8, stride: isize) -> [__m128i; 4] {
    [ld8(pix.offset(-2 * stride)), ld8(pix.offset(-stride)), ld8(pix), ld8(pix.offset(stride))]
}

/// Columns p1, p0, q0, q1 of a vertical chroma edge, 8 rows (low halves).
#[inline(always)]
unsafe fn chroma_cols(pix: *const u8, stride: isize) -> [__m128i; 4] {
    let r = |i: isize| ld4(pix.offset(i * stride).sub(2));
    let a0 = _mm_unpacklo_epi8(r(0), r(1));
    let a1 = _mm_unpacklo_epi8(r(2), r(3));
    let a2 = _mm_unpacklo_epi8(r(4), r(5));
    let a3 = _mm_unpacklo_epi8(r(6), r(7));
    let b0 = _mm_unpacklo_epi16(a0, a1);
    let b1 = _mm_unpacklo_epi16(a2, a3);
    let c0 = _mm_unpacklo_epi32(b0, b1);
    let c1 = _mm_unpackhi_epi32(b0, b1);
    [c0, _mm_srli_si128::<8>(c0), c1, _mm_srli_si128::<8>(c1)]
}

/// Writes columns p0, q0 of a vertical chroma edge, 8 rows.
#[inline(always)]
unsafe fn store_chroma_cols(pix: *mut u8, stride: isize, p0: __m128i, q0: __m128i) {
    let mut pairs = [0u16; 8];
    _mm_storeu_si128(pairs.as_mut_ptr() as *mut __m128i, _mm_unpacklo_epi8(p0, q0));
    for (i, v) in pairs.iter().enumerate() {
        (pix.offset(i as isize * stride).sub(1) as *mut u16).write_unaligned(*v);
    }
}

#[inline(always)]
unsafe fn loop_chroma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    if let Some((p0, q0)) = chroma_core(chroma_rows(pix, stride), alpha, beta, tc0) {
        st8(pix.offset(-stride), p0);
        st8(pix, q0);
    }
}

#[inline(always)]
unsafe fn loop_chroma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    if let Some((p0, q0)) = chroma_core(chroma_cols(pix, stride), alpha, beta, tc0) {
        store_chroma_cols(pix, stride, p0, q0);
    }
}

/// bS < 4 filter of the same edge of two chroma planes: Cb in the low and Cr in the
/// high halves. Returns the new `(p0, q0)`, or `None` when no sample changes.
#[inline(always)]
unsafe fn chroma_pair_core<W: Wide>(
    cb: [__m128i; 4],
    cr: [__m128i; 4],
    alpha: i32,
    beta: i32,
    tc0: *const i8,
) -> Option<(__m128i, __m128i)> {
    if alpha == 0 || beta == 0 {
        return None;
    }
    let v = |i: usize| _mm_unpacklo_epi64(cb[i], cr[i]);
    let (p1, p0, q0, q1) = (v(0), v(1), v(2), v(3));
    let t = spread_tc0(tc0, false);
    let t = _mm_unpacklo_epi64(t, t);
    let valid = _mm_cmpgt_epi8(t, _mm_set1_epi8(-1));
    let mask = _mm_and_si128(edge_mask(p1, p0, q0, q1, alpha, beta), valid);
    if _mm_movemask_epi8(mask) == 0 {
        return None;
    }
    let tc = _mm_and_si128(_mm_add_epi8(t, _mm_set1_epi8(1)), mask);
    Some(delta_p0q0::<W>(p1, p0, q0, q1, tc))
}

#[inline(always)]
unsafe fn loop_chroma_pair_v<W: Wide>(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    let (b, r) = (chroma_rows(cb, stride), chroma_rows(cr, stride));
    if let Some((p0, q0)) = chroma_pair_core::<W>(b, r, alpha, beta, tc0) {
        st8(cb.offset(-stride), p0);
        st8(cb, q0);
        st8(cr.offset(-stride), _mm_unpackhi_epi64(p0, p0));
        st8(cr, _mm_unpackhi_epi64(q0, q0));
    }
}

#[inline(always)]
unsafe fn loop_chroma_pair_h<W: Wide>(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    let (b, r) = (chroma_cols(cb, stride), chroma_cols(cr, stride));
    if let Some((p0, q0)) = chroma_pair_core::<W>(b, r, alpha, beta, tc0) {
        store_chroma_cols(cb, stride, p0, q0);
        store_chroma_cols(cr, stride, _mm_unpackhi_epi64(p0, p0), _mm_unpackhi_epi64(q0, q0));
    }
}

#[inline(always)]
unsafe fn loop_chroma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    if let Some((p0, q0)) = chroma_intra_core(chroma_rows(pix, stride), alpha, beta) {
        st8(pix.offset(-stride), p0);
        st8(pix, q0);
    }
}

#[inline(always)]
unsafe fn loop_chroma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    if let Some((p0, q0)) = chroma_intra_core(chroma_cols(pix, stride), alpha, beta) {
        store_chroma_cols(pix, stride, p0, q0);
    }
}

// ---------------------------------------------------------------------------
// Tiers
// ---------------------------------------------------------------------------

macro_rules! qpel_row {
    ($w:literal, $h:literal, $avg:literal) => {
        [
            qpel::<$w, $h, 0, $avg>,
            qpel::<$w, $h, 1, $avg>,
            qpel::<$w, $h, 2, $avg>,
            qpel::<$w, $h, 3, $avg>,
            qpel::<$w, $h, 4, $avg>,
            qpel::<$w, $h, 5, $avg>,
            qpel::<$w, $h, 6, $avg>,
            qpel::<$w, $h, 7, $avg>,
            qpel::<$w, $h, 8, $avg>,
            qpel::<$w, $h, 9, $avg>,
            qpel::<$w, $h, 10, $avg>,
            qpel::<$w, $h, 11, $avg>,
            qpel::<$w, $h, 12, $avg>,
            qpel::<$w, $h, 13, $avg>,
            qpel::<$w, $h, 14, $avg>,
            qpel::<$w, $h, 15, $avg>,
        ]
    };
}

/// One tier: the entry points, compiled with `$feature` enabled, and its table.
/// `$v16`, `$v8` and `$v4` are the [`Px`] types for blocks 16, 8 and 4 samples wide,
/// `$wide` the [`Wide`] type for luma edges.
macro_rules! tier {
    ($(#[$doc:meta])* $name:ident, $feature:literal, $v16:ty, $v8:ty, $v4:ty, $wide:ty) => {
        $(#[$doc])*
        pub mod $name {
            use super::*;

            #[target_feature(enable = $feature)]
            unsafe fn qpel<const W: usize, const H: usize, const POS: usize, const AVG: bool>(
                dst: *mut u8,
                src: *const u8,
                stride: isize,
            ) {
                qpel_any::<$v16, $v8, $v4, W, H, AVG>(dst, src, stride, POS & 3, POS >> 2)
            }

            #[target_feature(enable = $feature)]
            unsafe fn chroma_entry<const W: usize, const AVG: bool>(
                dst: *mut u8,
                src: *const u8,
                stride: isize,
                h: i32,
                mx: i32,
                my: i32,
            ) {
                match W {
                    8 => chroma::<$v8, AVG>(dst, src, stride, h, mx, my),
                    4 => chroma::<$v4, AVG>(dst, src, stride, h, mx, my),
                    _ => chroma::<X2, AVG>(dst, src, stride, h, mx, my),
                }
            }

            #[target_feature(enable = $feature)]
            unsafe fn weight_entry<const W: usize>(
                block: *mut u8,
                stride: isize,
                h: i32,
                log2_denom: i32,
                weight_: i32,
                offset: i32,
            ) {
                match W {
                    16 => weight::<$v16>(block, stride, 16, h, log2_denom, weight_, offset),
                    8 => weight::<X8>(block, stride, 8, h, log2_denom, weight_, offset),
                    4 => weight::<X4>(block, stride, 4, h, log2_denom, weight_, offset),
                    _ => weight::<X2>(block, stride, 2, h, log2_denom, weight_, offset),
                }
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $feature)]
            unsafe fn biweight_entry<const W: usize>(
                dst: *mut u8,
                src: *const u8,
                stride: isize,
                h: i32,
                log2_denom: i32,
                weightd: i32,
                weights: i32,
                offset: i32,
            ) {
                match W {
                    16 => biweight::<$v16>(dst, src, stride, 16, h, log2_denom, weightd, weights, offset),
                    8 => biweight::<X8>(dst, src, stride, 8, h, log2_denom, weightd, weights, offset),
                    4 => biweight::<X4>(dst, src, stride, 4, h, log2_denom, weightd, weights, offset),
                    _ => biweight::<X2>(dst, src, stride, 2, h, log2_denom, weightd, weights, offset),
                }
            }

            /// See [`crate::Dsp::idct4_add`].
            #[target_feature(enable = $feature)]
            pub unsafe fn idct4_add(dst: *mut u8, stride: isize, block: *mut i16) {
                idct4::<false>(dst, stride, block)
            }

            /// See [`crate::Dsp::idct4_add_tr`].
            #[target_feature(enable = $feature)]
            pub unsafe fn idct4_add_tr(dst: *mut u8, stride: isize, block: *mut i16) {
                idct4::<true>(dst, stride, block)
            }

            /// See [`crate::Dsp::idct4_dc_add`].
            #[target_feature(enable = $feature)]
            pub unsafe fn idct4_dc_add(dst: *mut u8, stride: isize, block: *mut i16) {
                idct_dc::<4>(dst, stride, block)
            }

            /// See [`crate::Dsp::idct8_add`].
            #[target_feature(enable = $feature)]
            pub unsafe fn idct8_add(dst: *mut u8, stride: isize, block: *mut i16) {
                idct8::<false>(dst, stride, block)
            }

            /// See [`crate::Dsp::idct8_add_tr`].
            #[target_feature(enable = $feature)]
            pub unsafe fn idct8_add_tr(dst: *mut u8, stride: isize, block: *mut i16) {
                idct8::<true>(dst, stride, block)
            }

            /// See [`crate::Dsp::idct8_dc_add`].
            #[target_feature(enable = $feature)]
            pub unsafe fn idct8_dc_add(dst: *mut u8, stride: isize, block: *mut i16) {
                idct_dc::<8>(dst, stride, block)
            }

            /// See [`crate::Dsp::loop_luma_v`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_luma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
                super::loop_luma_v::<$wide>(pix, stride, alpha, beta, tc0)
            }

            /// See [`crate::Dsp::loop_luma_h`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_luma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
                super::loop_luma_h::<$wide>(pix, stride, alpha, beta, tc0)
            }

            /// See [`crate::Dsp::loop_luma_intra_v`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_luma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
                super::loop_luma_intra_v::<$wide>(pix, stride, alpha, beta)
            }

            /// See [`crate::Dsp::loop_luma_intra_h`]. Rewrites columns `pix - 4` and
            /// `pix + 3` with their own values.
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_luma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
                super::loop_luma_intra_h::<$wide>(pix, stride, alpha, beta)
            }

            /// See [`crate::Dsp::loop_chroma_v`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_chroma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
                super::loop_chroma_v(pix, stride, alpha, beta, tc0)
            }

            /// See [`crate::Dsp::loop_chroma_h`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_chroma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
                super::loop_chroma_h(pix, stride, alpha, beta, tc0)
            }

            /// See [`crate::Dsp::loop_chroma_pair_v`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_chroma_pair_v(
                cb: *mut u8,
                cr: *mut u8,
                stride: isize,
                alpha: i32,
                beta: i32,
                tc0: *const i8,
            ) {
                super::loop_chroma_pair_v::<$wide>(cb, cr, stride, alpha, beta, tc0)
            }

            /// See [`crate::Dsp::loop_chroma_pair_h`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_chroma_pair_h(
                cb: *mut u8,
                cr: *mut u8,
                stride: isize,
                alpha: i32,
                beta: i32,
                tc0: *const i8,
            ) {
                super::loop_chroma_pair_h::<$wide>(cb, cr, stride, alpha, beta, tc0)
            }

            /// See [`crate::Dsp::loop_chroma_intra_v`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_chroma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
                super::loop_chroma_intra_v(pix, stride, alpha, beta)
            }

            /// See [`crate::Dsp::loop_chroma_intra_h`].
            #[target_feature(enable = $feature)]
            pub unsafe fn loop_chroma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
                super::loop_chroma_intra_h(pix, stride, alpha, beta)
            }

            /// Square put tables: 16x16, 8x8, 4x4.
            pub const PUT_QPEL: [[QpelFn; 16]; 3] =
                [qpel_row!(16, 16, false), qpel_row!(8, 8, false), qpel_row!(4, 4, false)];
            /// Square avg tables: 16x16, 8x8, 4x4.
            pub const AVG_QPEL: [[QpelFn; 16]; 3] =
                [qpel_row!(16, 16, true), qpel_row!(8, 8, true), qpel_row!(4, 4, true)];
            /// Rectangular put tables: 16x8, 8x16, 8x4, 4x8 (width x height).
            pub const PUT_QPEL_RECT: [[QpelFn; 16]; 4] =
                [qpel_row!(16, 8, false), qpel_row!(8, 16, false), qpel_row!(8, 4, false), qpel_row!(4, 8, false)];
            /// Rectangular avg tables: 16x8, 8x16, 8x4, 4x8 (width x height).
            pub const AVG_QPEL_RECT: [[QpelFn; 16]; 4] =
                [qpel_row!(16, 8, true), qpel_row!(8, 16, true), qpel_row!(8, 4, true), qpel_row!(4, 8, true)];
            /// Chroma put: widths 8, 4, 2.
            pub const PUT_CHROMA: [ChromaFn; 3] =
                [chroma_entry::<8, false>, chroma_entry::<4, false>, chroma_entry::<2, false>];
            /// Chroma avg: widths 8, 4, 2.
            pub const AVG_CHROMA: [ChromaFn; 3] =
                [chroma_entry::<8, true>, chroma_entry::<4, true>, chroma_entry::<2, true>];
            /// Explicit weighting: widths 16, 8, 4, 2.
            pub const WEIGHT: [WeightFn; 4] =
                [weight_entry::<16>, weight_entry::<8>, weight_entry::<4>, weight_entry::<2>];
            /// Bi-predictive weighting: widths 16, 8, 4, 2.
            pub const BIWEIGHT: [BiweightFn; 4] =
                [biweight_entry::<16>, biweight_entry::<8>, biweight_entry::<4>, biweight_entry::<2>];

            /// The kernel table of this tier.
            ///
            /// # Safety
            /// The entries may only be called on a CPU that supports the tier's
            /// instruction set.
            pub const unsafe fn dsp() -> Dsp {
                Dsp {
                    idct4_add: idct4_add as IdctFn,
                    idct4_dc_add: idct4_dc_add as IdctFn,
                    idct8_add: idct8_add as IdctFn,
                    idct8_dc_add: idct8_dc_add as IdctFn,
                    idct4_add_tr: idct4_add_tr as IdctFn,
                    idct8_add_tr: idct8_add_tr as IdctFn,
                    put_qpel: PUT_QPEL,
                    avg_qpel: AVG_QPEL,
                    put_qpel_rect: PUT_QPEL_RECT,
                    avg_qpel_rect: AVG_QPEL_RECT,
                    put_chroma: PUT_CHROMA,
                    avg_chroma: AVG_CHROMA,
                    weight: WEIGHT,
                    biweight: BIWEIGHT,
                    loop_luma_v: loop_luma_v as LoopFn,
                    loop_luma_h: loop_luma_h as LoopFn,
                    loop_luma_intra_v: loop_luma_intra_v as LoopIntraFn,
                    loop_luma_intra_h: loop_luma_intra_h as LoopIntraFn,
                    loop_chroma_v: loop_chroma_v as LoopFn,
                    loop_chroma_h: loop_chroma_h as LoopFn,
                    loop_chroma_pair_v: loop_chroma_pair_v as LoopPairFn,
                    loop_chroma_pair_h: loop_chroma_pair_h as LoopPairFn,
                    loop_chroma_intra_v: loop_chroma_intra_v as LoopIntraFn,
                    loop_chroma_intra_h: loop_chroma_intra_h as LoopIntraFn,
                }
            }
        }
    };
}

tier!(
    /// SSE2 (the x86-64 baseline): 16 sample wide blocks and edges in two halves.
    sse2,
    "sse2",
    X8,
    X8,
    X4,
    Halves
);
tier!(
    /// SSSE3: as SSE2, with the `pmaddubsw` horizontal filters.
    ssse3,
    "ssse3",
    S8,
    S8,
    S4,
    Halves
);
tier!(
    /// AVX2: 16 sample wide blocks and edges in one 256-bit vector.
    avx2,
    "avx2",
    Y16,
    S8,
    S4,
    Whole
);
