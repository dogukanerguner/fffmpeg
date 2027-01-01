//! The kernels of [`super`] for x86-64 with SSE4.1 and AVX2: those of [`lanes`], and the plain code
//! compiled again for what the processor has.
use super::{lanes, scalar, Band, Edge, Edges, Px};
use lanes::Lanes;
use std::arch::x86_64::*;

macro_rules! lanes {
    ($name:ident($v:ty), $width:literal, $load8:expr, $store:expr, $halves:ident:
     $words:ident $all:ident $int:ident $add:ident $sub:ident $and:ident $abs:ident $max:ident $above:ident
     $same:ident $mask:ident $low1:ident $high1:ident $low2:ident $high2:ident $low4:ident $high4:ident
     $dot:ident $add32:ident $sub32:ident $abs32:ident $down:ident $pack:ident $part:ident $each:expr) => {
        #[derive(Clone, Copy)]
        pub struct $name($v);
        // SAFETY: by the trait.
        impl Lanes for $name {
            const WIDTH: usize = $width;
            #[inline(always)]
            unsafe fn load<P: Px>(p: *const P) -> Self {
                $name(unsafe {
                    if P::EIGHT {
                        $load8(p.cast::<u8>())
                    } else {
                        $words(p.cast())
                    }
                })
            }
            #[inline(always)]
            unsafe fn words(p: *const i16) -> Self {
                $name(unsafe { $words(p.cast()) })
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut i16, gap: usize) {
                unsafe { $store(self.0, p, gap) }
            }
            #[inline(always)]
            unsafe fn all(v: i16) -> Self {
                $name(unsafe { $all(v) })
            }
            #[inline(always)]
            unsafe fn pairs(a: i16, b: i16) -> Self {
                $name(unsafe { $int(a as u16 as i32 | (b as i32) << 16) })
            }
            #[inline(always)]
            unsafe fn int(v: i32) -> Self {
                $name(unsafe { $int(v) })
            }
            #[inline(always)]
            unsafe fn add(self, b: Self) -> Self {
                $name(unsafe { $add(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn sub(self, b: Self) -> Self {
                $name(unsafe { $sub(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn and(self, b: Self) -> Self {
                $name(unsafe { $and(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn abs(self) -> Self {
                $name(unsafe { $abs(self.0) })
            }
            #[inline(always)]
            unsafe fn max(self, b: Self) -> Self {
                $name(unsafe { $max(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn above(self, b: Self) -> Self {
                $name(unsafe { $above(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn same(self, b: Self) -> Self {
                $name(unsafe { $same(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn any(self) -> bool {
                unsafe { $mask(self.0) != 0 }
            }
            #[inline(always)]
            unsafe fn zip(self, b: Self) -> (Self, Self) {
                unsafe { ($name($low1(self.0, b.0)), $name($high1(self.0, b.0))) }
            }
            #[inline(always)]
            unsafe fn zip2(self, b: Self) -> (Self, Self) {
                unsafe { ($name($low2(self.0, b.0)), $name($high2(self.0, b.0))) }
            }
            #[inline(always)]
            unsafe fn zip4(self, b: Self) -> (Self, Self) {
                unsafe { ($name($low4(self.0, b.0)), $name($high4(self.0, b.0))) }
            }
            #[inline(always)]
            unsafe fn dot(self, b: Self) -> Self {
                $name(unsafe { $dot(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn add32(self, b: Self) -> Self {
                $name(unsafe { $add32(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn apart32(self, b: Self) -> Self {
                $name(unsafe { $abs32($sub32(self.0, b.0)) })
            }
            #[inline(always)]
            unsafe fn down32(self, by: u32) -> Self {
                $name(unsafe { $down(self.0, _mm_cvtsi32_si128(by as i32)) })
            }
            #[inline(always)]
            unsafe fn pack(self, b: Self) -> Self {
                $name(unsafe { $pack(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn part(self, b: Self) -> Self {
                $name(unsafe { $part(self.0, b.0) })
            }
            #[inline(always)]
            unsafe fn each(p: &[*const i16]) -> Self {
                $name(unsafe { $each(&|l: usize| _mm_loadu_si128(p[l].cast())) })
            }
            #[inline(always)]
            unsafe fn each4(p: &[*const i16]) -> Self {
                let half = |i: usize| unsafe { _mm_loadl_epi64(p[i].cast()) };
                $name(unsafe { $each(&|l: usize| _mm_unpacklo_epi64(half(2 * l), half(2 * l + 1))) })
            }
            #[inline(always)]
            unsafe fn sum32(self) -> i32 {
                unsafe {
                    let v = $halves(self.0);
                    let v = _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
                    _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32::<1>(v)))
                }
            }
        }
    };
}

#[inline(always)]
unsafe fn same(v: __m128i) -> __m128i {
    v
}
/// The sum of both lanes.
#[inline(always)]
unsafe fn both_lanes(v: __m256i) -> __m128i {
    unsafe { _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)) }
}

lanes!(One(__m128i), 8, |p: *const u8| _mm_cvtepu8_epi16(_mm_loadl_epi64(p.cast())),
    |v, p: *mut i16, _| _mm_storeu_si128(p.cast(), v), same:
    _mm_loadu_si128 _mm_set1_epi16 _mm_set1_epi32 _mm_add_epi16 _mm_sub_epi16 _mm_and_si128 _mm_abs_epi16
    _mm_max_epi16 _mm_cmpgt_epi16 _mm_cmpeq_epi16 _mm_movemask_epi8 _mm_unpacklo_epi16 _mm_unpackhi_epi16
    _mm_unpacklo_epi32 _mm_unpackhi_epi32 _mm_unpacklo_epi64 _mm_unpackhi_epi64
    _mm_madd_epi16 _mm_add_epi32 _mm_sub_epi32 _mm_abs_epi32 _mm_sra_epi32 _mm_packs_epi32
    _mm_mulhrs_epi16 (|f: &dyn Fn(usize) -> __m128i| f(0)));
lanes!(Two(__m256i), 16, |p: *const u8| _mm256_cvtepu8_epi16(_mm_loadu_si128(p.cast())),
    |v, p: *mut i16, gap| {
        _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(v));
        _mm_storeu_si128(p.add(gap).cast(), _mm256_extracti128_si256::<1>(v));
    }, both_lanes:
    _mm256_loadu_si256 _mm256_set1_epi16 _mm256_set1_epi32 _mm256_add_epi16 _mm256_sub_epi16 _mm256_and_si256
    _mm256_abs_epi16 _mm256_max_epi16 _mm256_cmpgt_epi16 _mm256_cmpeq_epi16 _mm256_movemask_epi8
    _mm256_unpacklo_epi16 _mm256_unpackhi_epi16
    _mm256_unpacklo_epi32 _mm256_unpackhi_epi32 _mm256_unpacklo_epi64 _mm256_unpackhi_epi64
    _mm256_madd_epi16 _mm256_add_epi32 _mm256_sub_epi32 _mm256_abs_epi32 _mm256_sra_epi32 _mm256_packs_epi32
    _mm256_mulhrs_epi16 (|f: &dyn Fn(usize) -> __m128i| join(f(0), f(1))));

const DCT4: [[i16; 4]; 4] = [[64; 4], [83, 36, -36, -83], [64, -64, -64, 64], [36, -83, 83, -36]];
const DST4: [[i16; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

/// `W`: the widest lanes there are.
#[inline(always)]
unsafe fn transform<W: Lanes>(r: &[i16], stride: usize, out: &mut [i16], log2: u32, depth: u32) {
    let (p, o) = (r.as_ptr(), out.as_mut_ptr());
    // SAFETY: the caller of `dct` has checked that the blocks are there.
    let done = unsafe {
        match log2 {
            2 => {
                lanes::small::<One>(p, stride, o, &DCT4, depth);
                true
            }
            3 => lanes::dct::<One, 8>(p, stride, o, log2, depth),
            4 => lanes::dct::<W, 16>(p, stride, o, log2, depth),
            _ => lanes::dct::<W, 32>(p, stride, o, log2, depth),
        }
    };
    if !done {
        scalar::dct(r, stride, out, log2, depth);
    }
}

#[inline(always)]
unsafe fn sine(r: &[i16], stride: usize, out: &mut [i16], depth: u32) {
    // SAFETY: as above.
    unsafe { lanes::small::<One>(r.as_ptr(), stride, out.as_mut_ptr(), &DST4, depth) }
}

#[inline(always)]
unsafe fn texture_by<V: Lanes, P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> u32 {
    unsafe {
        if w % V::WIDTH == 0 {
            lanes::texture::<V, P>(a, sa, w, h)
        } else {
            lanes::texture::<One, P>(a, sa, w, h)
        }
    }
}
#[inline(always)]
unsafe fn psy_by<V: Lanes, P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    unsafe {
        if w % V::WIDTH == 0 {
            lanes::psy::<V, P>(a, sa, b, sb, w, h)
        } else {
            lanes::psy::<One, P>(a, sa, b, sb, w, h)
        }
    }
}

// ---- AVX2
//
// Blocks are taken in stripes of 32 bytes or 16 words, and what is left in stripes of half that and so on,
// of which two rows at a time fill a register. (Heights are even.)
//
// SAFETY of all: AVX2 is there, and blocks are as the caller of the function in `super` has promised.

/// The body for each stripe of a block of width `$w`: from column `$x`, `$n` (a constant) columns wide,
/// which is `$most` or a smaller power of two.
macro_rules! stripes {
    ($w:expr, $most:literal, $n:ident, $x:ident, $body:block) => {{
        for $x in (0..$w - $w % $most).step_by($most) {
            const $n: usize = $most;
            $body
        }
        stripes!(@ $w, $most, $n, $x, $body, 16 8 4 2);
    }};
    (@ $w:expr, $most:literal, $n:ident, $x:ident, $body:block, $($one:literal)*) => {
        $(if $one < $most && $w & $one != 0 {
            const $n: usize = $one;
            let $x = $w & !(2 * $one - 1);
            $body
        })*
    };
}

#[inline(always)]
unsafe fn join(a: __m128i, b: __m128i) -> __m256i {
    unsafe { _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b) }
}

/// Two rows of `N` (2, 4, 8) bytes one behind the other, and zeros.
#[inline(always)]
unsafe fn short<const N: usize>(p: *const u8, s: usize) -> __m128i {
    unsafe {
        let q = p.add(s);
        match N {
            8 => _mm_unpacklo_epi64(_mm_loadl_epi64(p.cast()), _mm_loadl_epi64(q.cast())),
            4 => {
                let row = |p: *const u8| _mm_cvtsi32_si128(p.cast::<i32>().read_unaligned());
                _mm_unpacklo_epi32(row(p), row(q))
            }
            _ => {
                let row = |p: *const u8| p.cast::<u16>().read_unaligned() as i32;
                _mm_cvtsi32_si128(row(p) | row(q) << 16)
            }
        }
    }
}

/// A row of 32 bytes, or two of `N`.
#[inline(always)]
unsafe fn bytes<const N: usize>(p: *const u8, s: usize) -> __m256i {
    unsafe {
        match N {
            32 => _mm256_loadu_si256(p.cast()),
            16 => join(_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.add(s).cast())),
            _ => _mm256_castsi128_si256(short::<N>(p, s)),
        }
    }
}

/// A row of 16 samples, or two of `N`, as words.
#[inline(always)]
unsafe fn words<P: Px, const N: usize>(p: *const P, s: usize) -> __m256i {
    unsafe {
        if P::EIGHT {
            let p = p.cast::<u8>();
            return _mm256_cvtepu8_epi16(if N == 16 { _mm_loadu_si128(p.cast()) } else { short::<N>(p, s) });
        }
        match N {
            16 => _mm256_loadu_si256(p.cast()),
            8 => join(_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.add(s).cast())),
            4 => _mm256_castsi128_si256(short::<8>(p.cast(), 2 * s)),
            _ => _mm256_castsi128_si256(short::<4>(p.cast(), 2 * s)),
        }
    }
}

/// Stores what [`bytes`] loads.
#[inline(always)]
unsafe fn put_bytes<const N: usize>(v: __m256i, p: *mut u8, s: usize) {
    unsafe {
        let (l, q) = (_mm256_castsi256_si128(v), p.add(s));
        match N {
            32 => _mm256_storeu_si256(p.cast(), v),
            16 => {
                _mm_storeu_si128(p.cast(), l);
                _mm_storeu_si128(q.cast(), _mm256_extracti128_si256::<1>(v));
            }
            8 => {
                _mm_storel_epi64(p.cast(), l);
                _mm_storel_epi64(q.cast(), _mm_unpackhi_epi64(l, l));
            }
            4 => {
                p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(l));
                q.cast::<i32>().write_unaligned(_mm_extract_epi32::<1>(l));
            }
            _ => {
                let v = _mm_cvtsi128_si32(l);
                p.cast::<u16>().write_unaligned(v as u16);
                q.cast::<u16>().write_unaligned((v >> 16) as u16);
            }
        }
    }
}

/// Stores what [`words`] loads, as words.
#[inline(always)]
unsafe fn put_words<const N: usize>(v: __m256i, p: *mut i16, s: usize) {
    unsafe {
        match N {
            16 => put_bytes::<32>(v, p.cast(), 0),
            8 => put_bytes::<16>(v, p.cast(), 2 * s),
            4 => put_bytes::<8>(v, p.cast(), 2 * s),
            _ => put_bytes::<4>(v, p.cast(), 2 * s),
        }
    }
}

/// The same as samples of at most `max`.
#[inline(always)]
unsafe fn put<P: Px, const N: usize>(v: __m256i, p: *mut P, s: usize, max: i16) {
    unsafe {
        if !P::EIGHT {
            let v = _mm256_min_epi16(_mm256_max_epi16(v, _mm256_setzero_si256()), _mm256_set1_epi16(max));
            return put_words::<N>(v, p.cast(), s);
        }
        let v = _mm256_packus_epi16(v, v);
        match N {
            16 => _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xd8>(v))),
            8 => {
                _mm_storel_epi64(p.cast(), _mm256_castsi256_si128(v));
                _mm_storel_epi64(p.add(s).cast(), _mm256_extracti128_si256::<1>(v));
            }
            _ => put_bytes::<N>(v, p.cast(), s),
        }
    }
}

/// How many rows a register holds.
const fn rows(n: usize, whole: usize) -> usize {
    if n == whole {
        1
    } else {
        2
    }
}

/// The sum of 64 bits.
#[inline(always)]
unsafe fn sum64(v: __m256i) -> u64 {
    unsafe {
        let v = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        _mm_cvtsi128_si64(_mm_add_epi64(v, _mm_unpackhi_epi64(v, v))) as u64
    }
}
/// The sum of 32 bits without sign.
#[inline(always)]
unsafe fn sum32(v: __m256i) -> u64 {
    unsafe {
        let low = _mm256_and_si256(v, _mm256_set1_epi64x(0xffff_ffff));
        sum64(_mm256_add_epi64(low, _mm256_srli_epi64::<32>(v)))
    }
}

#[inline(always)]
unsafe fn sad_by<P: Px, const K: usize>(
    a: *const P,
    sa: usize,
    b: [*const P; K],
    sb: usize,
    w: usize,
    h: usize,
) -> [u32; K] {
    unsafe {
        let mut s = [_mm256_setzero_si256(); K];
        if P::EIGHT {
            let (a, b) = (a.cast::<u8>(), b.map(|b| b.cast::<u8>()));
            stripes!(w, 32, N, x, {
                for y in (0..h).step_by(rows(N, 32)) {
                    let p = bytes::<N>(a.add(y * sa + x), sa);
                    for i in 0..K {
                        let q = bytes::<N>(b[i].add(y * sb + x), sb);
                        s[i] = _mm256_add_epi64(s[i], _mm256_sad_epu8(p, q));
                    }
                }
            });
            s.map(|s| sum64(s) as u32)
        } else {
            let one = _mm256_set1_epi16(1);
            stripes!(w, 16, N, x, {
                for y in (0..h).step_by(rows(N, 16)) {
                    let p = words::<P, N>(a.add(y * sa + x), sa);
                    for i in 0..K {
                        let d = _mm256_abs_epi16(_mm256_sub_epi16(p, words::<P, N>(b[i].add(y * sb + x), sb)));
                        s[i] = _mm256_add_epi32(s[i], _mm256_madd_epi16(d, one));
                    }
                }
            });
            s.map(|s| sum32(s) as u32)
        }
    }
}

#[inline(always)]
unsafe fn sad_one<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    unsafe { sad_by(a, sa, [b], sb, w, h)[0] }
}

#[inline(always)]
unsafe fn sad_half<P: Px>(a: *const P, sa: usize, b: [*const P; 2], sb: [usize; 2], w: usize, h: usize) -> u32 {
    unsafe {
        let mut s = _mm256_setzero_si256();
        if P::EIGHT {
            let (a, b) = (a.cast::<u8>(), b.map(|b| b.cast::<u8>()));
            stripes!(w, 32, N, x, {
                for y in (0..h).step_by(rows(N, 32)) {
                    let p = bytes::<N>(a.add(y * sa + x), sa);
                    let (q, r) =
                        (bytes::<N>(b[0].add(y * sb[0] + x), sb[0]), bytes::<N>(b[1].add(y * sb[1] + x), sb[1]));
                    s = _mm256_add_epi64(s, _mm256_sad_epu8(p, _mm256_avg_epu8(q, r)));
                }
            });
            sum64(s) as u32
        } else {
            let one = _mm256_set1_epi16(1);
            stripes!(w, 16, N, x, {
                for y in (0..h).step_by(rows(N, 16)) {
                    let p = words::<P, N>(a.add(y * sa + x), sa);
                    let q = words::<P, N>(b[0].add(y * sb[0] + x), sb[0]);
                    let r = words::<P, N>(b[1].add(y * sb[1] + x), sb[1]);
                    let d = _mm256_abs_epi16(_mm256_sub_epi16(p, _mm256_avg_epu16(q, r)));
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(d, one));
                }
            });
            sum32(s) as u32
        }
    }
}

#[inline(always)]
unsafe fn squares<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 {
    let mut sum = 0;
    unsafe {
        if P::EIGHT {
            let (a, b) = (a.cast::<u8>(), b.cast::<u8>());
            // (bytes of both in turns, and their difference)
            let minus = _mm256_set1_epi16(0xff01u16 as i16);
            let mut s = _mm256_setzero_si256();
            stripes!(w, 32, N, x, {
                for y in (0..h).step_by(rows(N, 32)) {
                    let (p, q) = (bytes::<N>(a.add(y * sa + x), sa), bytes::<N>(b.add(y * sb + x), sb));
                    let l = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(p, q), minus);
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(l, l));
                    if N > 4 {
                        let h = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(p, q), minus);
                        s = _mm256_add_epi32(s, _mm256_madd_epi16(h, h));
                    }
                }
            });
            sum += sum32(s);
        } else {
            stripes!(w, 16, N, x, {
                // (64 rows of two squares of 12 bits stay within 32)
                let mut s = _mm256_setzero_si256();
                for y in (0..h).step_by(rows(N, 16)) {
                    let d =
                        _mm256_sub_epi16(words::<P, N>(a.add(y * sa + x), sa), words::<P, N>(b.add(y * sb + x), sb));
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(d, d));
                }
                sum += sum32(s);
            });
        }
    }
    sum
}

#[inline(always)]
unsafe fn sse_words(a: &[i16], b: &[i16]) -> u64 {
    unsafe {
        let low = _mm256_set1_epi64x(0xffff_ffff);
        let mut s = _mm256_setzero_si256();
        for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
            let (a, b) = (_mm256_loadu_si256(a.as_ptr().cast()), _mm256_loadu_si256(b.as_ptr().cast()));
            // (a difference has 16 bits without its sign, and its square 32)
            let d = _mm256_sub_epi16(_mm256_max_epi16(a, b), _mm256_min_epi16(a, b));
            let (l, h) = (_mm256_mullo_epi16(d, d), _mm256_mulhi_epu16(d, d));
            for v in [_mm256_unpacklo_epi16(l, h), _mm256_unpackhi_epi16(l, h)] {
                s = _mm256_add_epi64(s, _mm256_add_epi64(_mm256_and_si256(v, low), _mm256_srli_epi64::<32>(v)));
            }
        }
        sum64(s)
    }
}

#[inline(always)]
unsafe fn moments_by<P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> (u32, u64) {
    let (mut sum, mut squares) = (0, 0);
    unsafe {
        let one = _mm256_set1_epi16(1);
        stripes!(w, 16, N, x, {
            let (mut s, mut q) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for y in (0..h).step_by(rows(N, 16)) {
                let v = words::<P, N>(a.add(y * sa + x), sa);
                s = _mm256_add_epi32(s, _mm256_madd_epi16(v, one));
                q = _mm256_add_epi32(q, _mm256_madd_epi16(v, v));
            }
            sum += sum32(s) as u32;
            squares += sum32(q);
        });
    }
    (sum, squares)
}

/// [`super::satd`]: blocks of 8x8 by pairs, beside or below each other, and those of 4x4 beside them, too.
#[inline(always)]
unsafe fn satd_by<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    let (w8, h8, w4, h4) = (w & !7, h & !7, w & !3, h & !3);
    let mut sum = 0;
    unsafe {
        if P::EIGHT && w >= 16 {
            sum += lanes::satd8_bytes::<Two, P>(a, sa, b, sb, w & !15, h8);
        }
        for y in (0..if P::EIGHT { 0 } else { h8 }).step_by(8) {
            for x in (0..w & !15).step_by(16) {
                sum += lanes::satd8::<Two, P>(a.add(y * sa + x), sa, b.add(y * sb + x), sb);
            }
        }
        if w & 8 != 0 {
            let (a, b) = (a.add(w & !15), b.add(w & !15));
            for y in (0..h & !15).step_by(16) {
                let (a, b) = (a.add(y * sa), b.add(y * sb));
                let r = std::array::from_fn(|y| {
                    let (p, q) = (words::<P, 8>(a.add(y * sa), 8 * sa), words::<P, 8>(b.add(y * sb), 8 * sb));
                    Two(_mm256_sub_epi16(p, q))
                });
                sum += match lanes::satd_of(r, P::EIGHT) {
                    Some(s) => s,
                    None => scalar::satd(a, sa, b, sb, 8, 16),
                };
            }
            if h & 8 != 0 {
                let y = h & !15;
                sum += lanes::satd8::<One, P>(a.add(y * sa), sa, b.add(y * sb), sb);
            }
        }
        // two blocks of 4x4 below each other
        if w & 4 != 0 {
            let (a, b) = (a.add(w8), b.add(w8));
            for y in (0..h8).step_by(8) {
                let (a, b) = (a.add(y * sa), b.add(y * sb));
                sum += satd4(std::array::from_fn(|y| {
                    let (p, q) = (words::<P, 4>(a.add(y * sa), 4 * sa), words::<P, 4>(b.add(y * sb), 4 * sb));
                    _mm256_castsi256_si128(_mm256_sub_epi16(p, q))
                }));
            }
        }
        // and beside each other
        if h & 4 != 0 {
            let (a, b) = (a.add(h8 * sa), b.add(h8 * sb));
            for x in (0..w8).step_by(8) {
                sum += satd4(std::array::from_fn(|y| {
                    _mm_sub_epi16(One::load(a.add(y * sa + x)).0, One::load(b.add(y * sb + x)).0)
                }));
            }
            if w & 4 != 0 {
                let (a, b) = (a.add(w8), b.add(w8));
                // (two rows are loaded, the first counts)
                let row = |p: *const P| _mm256_castsi256_si128(words::<P, 4>(p, 0));
                let one = |y: usize| _mm_move_epi64(_mm_sub_epi16(row(a.add(y * sa)), row(b.add(y * sb))));
                sum += satd4(std::array::from_fn(one));
            }
        }
        if w4 < w {
            sum += scalar::sad(a.add(w4), sa, b.add(w4), sb, 2, h);
        }
        if h4 < h && w4 > 0 {
            sum += scalar::sad(a.add(h4 * sa), sa, b.add(h4 * sb), sb, w4, 2);
        }
    }
    sum
}

/// Two blocks of differences of 4x4 in the halves of the rows, of up to 12 bits: three stages have 15, and
/// |a + b| + |a - b| is twice the larger one of |a| and |b|.
#[inline(always)]
unsafe fn satd4(r: [__m128i; 4]) -> u32 {
    unsafe {
        let ((a, c), (b, d)) = (cross(r[0], r[2]), cross(r[1], r[3]));
        let ((a, b), (c, d)) = (cross(a, b), cross(c, d));
        let s = _mm_add_epi32(across4(a, b), across4(c, d));
        let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s))) as u32
    }
}
#[inline(always)]
unsafe fn cross(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    unsafe { (_mm_add_epi16(a, b), _mm_sub_epi16(a, b)) }
}
#[inline(always)]
unsafe fn across4(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let (l, h) = (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
        let (a, b) = cross(_mm_unpacklo_epi64(l, h), _mm_unpackhi_epi64(l, h));
        let (a, b) = (_mm_abs_epi16(a), _mm_abs_epi16(b));
        // the even words of both, and the odd ones
        let even = _mm_blend_epi16::<0xaa>(a, _mm_slli_epi32::<16>(b));
        let odd = _mm_blend_epi16::<0xaa>(_mm_srli_epi32::<16>(a), b);
        _mm_madd_epi16(_mm_max_epi16(even, odd), _mm_set1_epi16(1))
    }
}

#[inline(always)]
unsafe fn minus<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, out: *mut i16, so: usize, w: usize, h: usize) {
    unsafe {
        stripes!(w, 16, N, x, {
            for y in (0..h).step_by(rows(N, 16)) {
                let (p, q) = (words::<P, N>(a.add(y * sa + x), sa), words::<P, N>(b.add(y * sb + x), sb));
                put_words::<N>(_mm256_sub_epi16(p, q), out.add(y * so + x), so);
            }
        });
    }
}

#[inline(always)]
unsafe fn plus<P: Px>(
    p: *const P,
    sp: usize,
    r: *const i16,
    sr: usize,
    d: *mut P,
    sd: usize,
    w: usize,
    h: usize,
    depth: u32,
) {
    let max = ((1 << depth) - 1) as i16;
    unsafe {
        stripes!(w, 16, N, x, {
            for y in (0..h).step_by(rows(N, 16)) {
                let v = words::<P, N>(p.add(y * sp + x), sp);
                let v = _mm256_adds_epi16(v, words::<u16, N>(r.add(y * sr + x).cast(), sr));
                put::<P, N>(v, d.add(y * sd + x), sd, max);
            }
        });
    }
}

#[inline(always)]
unsafe fn twice<P: Px>(
    a: *const P,
    sa: usize,
    b: *const P,
    sb: usize,
    d: *mut P,
    sd: usize,
    w: usize,
    h: usize,
    depth: u32,
) {
    let max = ((1 << depth) - 1) as i16;
    unsafe {
        stripes!(w, 16, N, x, {
            for y in (0..h).step_by(rows(N, 16)) {
                let (p, q) = (words::<P, N>(a.add(y * sa + x), sa), words::<P, N>(b.add(y * sb + x), sb));
                put::<P, N>(_mm256_sub_epi16(_mm256_add_epi16(p, p), q), d.add(y * sd + x), sd, max);
            }
        });
    }
}

#[inline(always)]
unsafe fn middle<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, d: *mut P, sd: usize, w: usize, h: usize) {
    unsafe {
        if P::EIGHT {
            let (a, b, d) = (a.cast::<u8>(), b.cast::<u8>(), d.cast::<u8>());
            stripes!(w, 32, N, x, {
                for y in (0..h).step_by(rows(N, 32)) {
                    let (p, q) = (bytes::<N>(a.add(y * sa + x), sa), bytes::<N>(b.add(y * sb + x), sb));
                    put_bytes::<N>(_mm256_avg_epu8(p, q), d.add(y * sd + x), sd);
                }
            });
        } else {
            stripes!(w, 16, N, x, {
                for y in (0..h).step_by(rows(N, 16)) {
                    let (p, q) = (words::<P, N>(a.add(y * sa + x), sa), words::<P, N>(b.add(y * sb + x), sb));
                    put_words::<N>(_mm256_avg_epu16(p, q), d.add(y * sd + x).cast(), sd);
                }
            });
        }
    }
}

/// What the eight rows or columns `p`, `p + step`.. give with the filter for half samples, before it is scaled:
/// bytes 0 to 7 and 16 to 23 first, then the others.
#[inline(always)]
unsafe fn between8(p: *const u8, step: usize) -> [__m256i; 2] {
    unsafe {
        let pair = |i: usize, a: i8, b: i8| {
            let f = _mm256_set1_epi16(a as u8 as i16 | (b as i16) << 8);
            let (p, q) = (_mm256_loadu_si256(p.add(i * step).cast()), _mm256_loadu_si256(p.add((i + 1) * step).cast()));
            let l = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(p, q), f);
            (l, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(p, q), f))
        };
        let (a, b, c, d) = (pair(0, -1, 4), pair(2, -11, 40), pair(4, 40, -11), pair(6, 4, -1));
        [
            _mm256_add_epi16(_mm256_add_epi16(a.0, b.0), _mm256_add_epi16(c.0, d.0)),
            _mm256_add_epi16(_mm256_add_epi16(a.1, b.1), _mm256_add_epi16(c.1, d.1)),
        ]
    }
}

/// The same for eight columns of bytes.
#[inline(always)]
unsafe fn before(p: *const u8, stride: usize) -> __m128i {
    unsafe {
        let pair = |i: usize, a: i8, b: i8| {
            let f = _mm_set1_epi16(a as u8 as i16 | (b as i16) << 8);
            let row = |i: usize| _mm_loadl_epi64(p.add(i * stride).cast());
            _mm_maddubs_epi16(_mm_unpacklo_epi8(row(i), row(i + 1)), f)
        };
        let (a, b) = (_mm_add_epi16(pair(0, -1, 4), pair(2, -11, 40)), _mm_add_epi16(pair(4, 40, -11), pair(6, 4, -1)));
        _mm_add_epi16(a, b)
    }
}

/// Sixteen samples from sums of 16 bits, the first of which are three before them.
#[inline(always)]
unsafe fn across8(p: *const i16) -> __m256i {
    unsafe {
        let pair = |i: usize, a: i16, b: i16| {
            let f = _mm256_set1_epi32(a as u16 as i32 | (b as i32) << 16);
            let (p, q) = (_mm256_loadu_si256(p.add(i).cast()), _mm256_loadu_si256(p.add(i + 1).cast()));
            let l = _mm256_madd_epi16(_mm256_unpacklo_epi16(p, q), f);
            (l, _mm256_madd_epi16(_mm256_unpackhi_epi16(p, q), f))
        };
        let (a, b, c, d) = (pair(0, -1, 4), pair(2, -11, 40), pair(4, 40, -11), pair(6, 4, -1));
        // (the two roundings of 6 bits, the first of which only cuts, are one of 12)
        let round = _mm256_set1_epi32(2048);
        let sum = |a, b, c, d| {
            let s = _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d));
            _mm256_srai_epi32::<12>(_mm256_add_epi32(s, round))
        };
        _mm256_packs_epi32(sum(a.0, b.0, c.0, d.0), sum(a.1, b.1, c.1, d.1))
    }
}

/// [`super::halves`] for bytes and widths of multiples of 16.
#[target_feature(enable = "avx2")]
pub unsafe fn halves(src: *const u8, stride: usize, w: usize, h: usize, d: [*mut u8; 3], sd: usize) {
    // the sums over rows: from three columns before the block to those behind it
    let mut sums = [0i16; 16 + 64 + 64];
    let round = _mm256_set1_epi16(32);
    // SAFETY: by the caller: 3 rows and columns before the block, 4 rows behind it, and 19 columns.
    unsafe {
        let scaled = |v: [__m256i; 2]| {
            let v = v.map(|v| _mm256_srai_epi16::<6>(_mm256_add_epi16(v, round)));
            _mm256_packus_epi16(v[0], v[1])
        };
        let put = |v: __m256i, p: *mut u8, x: usize| match w - x {
            16 => _mm_storeu_si128(p.add(x).cast(), _mm256_castsi256_si128(v)),
            _ => _mm256_storeu_si256(p.add(x).cast(), v),
        };
        for y in 0..h {
            let (p, to) = (src.add(y * stride), d.map(|d| d.add(y * sd)));
            let above = p.sub(3 * stride);
            let keep = |at: *mut i16, v: [__m256i; 2]| {
                _mm256_storeu_si256(at.cast(), _mm256_permute2x128_si256::<0x20>(v[0], v[1]));
                _mm256_storeu_si256(at.add(16).cast(), _mm256_permute2x128_si256::<0x31>(v[0], v[1]));
            };
            // (the three before the block are the last of eight)
            let sums = sums.as_mut_ptr();
            _mm_storeu_si128(sums.add(13).cast(), before(above.sub(3), stride));
            for x in (0..w).step_by(32) {
                let v = between8(above.add(x), stride);
                keep(sums.add(16 + x), v);
                put(scaled(v), to[1], x);
                put(scaled(between8(p.add(x).sub(3), 1)), to[0], x);
            }
            _mm_storeu_si128(sums.add(16 + w).cast(), before(above.add(w), stride));
            for x in (0..w).step_by(32) {
                let at = sums.add(13 + x);
                let (a, b) = (across8(at), across8(at.add(16)));
                put(_mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(a, b)), to[2], x);
            }
        }
    }
}

#[inline(always)]
unsafe fn halve_by<P: Px>(a: *const P, sa: usize, out: &mut [u8], depth: u32) {
    let wide = out.len() & !15;
    unsafe {
        let (round, shift) = (_mm256_set1_epi16(2 << (depth - 8)), _mm_cvtsi32_si128(depth as i32 - 6));
        let one = _mm256_set1_epi8(1);
        for x in (0..wide).step_by(16) {
            let p = a.add(2 * x);
            let sum = if P::EIGHT {
                let row = |p: *const P| _mm256_maddubs_epi16(_mm256_loadu_si256(p.cast()), one);
                _mm256_add_epi16(row(p), row(p.add(sa)))
            } else {
                let row = |i: usize| {
                    let p = p.add(i);
                    _mm256_add_epi16(_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(p.add(sa).cast()))
                };
                _mm256_permute4x64_epi64::<0xd8>(_mm256_hadd_epi16(row(0), row(16)))
            };
            let v = _mm256_srl_epi16(_mm256_add_epi16(sum, round), shift);
            let v = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(v, v));
            _mm_storeu_si128(out.as_mut_ptr().add(x).cast(), _mm256_castsi256_si128(v));
        }
        scalar::halve(a.add(2 * wide), sa, &mut out[wide..], depth);
    }
}

#[inline(always)]
unsafe fn levels(c: &[i16], level: &mut [i16], scale: i32, add: i32, shift: u32) -> u32 {
    let mut count = 0;
    unsafe {
        let (factor, add) = (_mm256_set1_epi16(scale as i16), _mm256_set1_epi32(add));
        let shift = _mm_cvtsi32_si128(shift as i32);
        for (c, l) in c.as_chunks::<16>().0.iter().zip(level.as_chunks_mut::<16>().0) {
            let c = _mm256_loadu_si256(c.as_ptr().cast());
            let size = _mm256_abs_epi16(c);
            let (low, high) = (_mm256_mullo_epi16(size, factor), _mm256_mulhi_epu16(size, factor));
            let scaled = |v| _mm256_srl_epi32(_mm256_add_epi32(v, add), shift);
            let (p, q) = (scaled(_mm256_unpacklo_epi16(low, high)), scaled(_mm256_unpackhi_epi16(low, high)));
            let v = _mm256_packs_epi32(p, q);
            let none = _mm256_movemask_epi8(_mm256_cmpeq_epi16(v, _mm256_setzero_si256()));
            count += 32 - none.count_ones();
            let sign = _mm256_srai_epi16::<15>(c);
            _mm256_storeu_si256(l.as_mut_ptr().cast(), _mm256_sub_epi16(_mm256_xor_si256(v, sign), sign));
        }
    }
    count / 2
}

#[inline(always)]
unsafe fn coefficients(level: &[i16], c: &mut [i16], scale: i32, shift: i32) {
    unsafe {
        // (at least 4 + 5 - 9 - 8 is the shift: the factor has 16 bits)
        let (scale, round) = if shift > 0 { (scale, 1 << (shift - 1)) } else { (scale << -shift, 0) };
        let factors = _mm256_set1_epi32(scale | round << 16);
        let (one, shift) = (_mm256_set1_epi16(1), _mm_cvtsi32_si128(shift.max(0)));
        for (l, c) in level.as_chunks::<16>().0.iter().zip(c.as_chunks_mut::<16>().0) {
            let l = _mm256_loadu_si256(l.as_ptr().cast());
            let scaled = |v| _mm256_sra_epi32(_mm256_madd_epi16(v, factors), shift);
            let v = _mm256_packs_epi32(scaled(_mm256_unpacklo_epi16(l, one)), scaled(_mm256_unpackhi_epi16(l, one)));
            _mm256_storeu_si256(c.as_mut_ptr().cast(), v);
        }
    }
}

/// Statistics of edge offset for bytes, 32 at a time.
#[inline(always)]
unsafe fn sao_by<P: Px>(rec: *const P, sr: usize, org: *const P, so: usize, w: usize, h: usize, step: isize) -> Edge {
    let wide = if P::EIGHT { w & !31 } else { 0 };
    debug_assert!(wide / 32 * h < 256);
    unsafe {
        let mut e = if wide > 0 {
            let (rec, org) = (rec.cast::<u8>(), org.cast::<u8>());
            match edges_by::<true>(rec, sr, org, so, wide, h, step) {
                Some(e) => e,
                None => edges_by::<false>(rec, sr, org, so, wide, h, step).unwrap_or_default(),
            }
        } else {
            Edge::default()
        };
        if wide < w {
            let r = lanes::sao_edge::<Two, P>(rec.add(wide), sr, org.add(wide), so, w - wide, h, step);
            for i in 0..4 {
                e.sum[i] += r.sum[i];
                e.count[i] += r.count[i];
            }
        }
        e
    }
}

/// [`sao_by`] for multiples of 32, of which there are fewer than 256. `NEAR`: for differences of both pictures
/// that fit in a byte, as they nearly always do; none if there is another.
#[inline(always)]
unsafe fn edges_by<const NEAR: bool>(
    rec: *const u8,
    sr: usize,
    org: *const u8,
    so: usize,
    w: usize,
    h: usize,
    step: isize,
) -> Option<Edge> {
    unsafe {
        let (zero, half) = (_mm256_setzero_si256(), _mm256_set1_epi8(-128));
        let (mut plus, mut less, mut count, mut far) = ([zero; 4], [zero; 4], [zero; 4], zero);
        for y in 0..h {
            for x in (0..w).step_by(32) {
                let p = rec.add(y * sr + x);
                let (v, o) = (_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(org.add(y * so + x).cast()));
                let (a, b) = (_mm256_loadu_si256(p.offset(-step).cast()), _mm256_loadu_si256(p.offset(step).cast()));
                let (v1, a, b) = (_mm256_xor_si256(v, half), _mm256_xor_si256(a, half), _mm256_xor_si256(b, half));
                // -1, 0 or 1 each: below both is -2
                let a = _mm256_sub_epi8(_mm256_cmpgt_epi8(a, v1), _mm256_cmpgt_epi8(v1, a));
                let b = _mm256_sub_epi8(_mm256_cmpgt_epi8(b, v1), _mm256_cmpgt_epi8(v1, b));
                let k = _mm256_add_epi8(a, b);
                // the difference, and 128
                let d = _mm256_xor_si256(_mm256_sub_epi8(o, v), half);
                if NEAR {
                    far = _mm256_or_si256(far, _mm256_or_si256(_mm256_subs_epu8(o, v), _mm256_subs_epu8(v, o)));
                }
                for (i, want) in [-2, -1, 1, 2].into_iter().enumerate() {
                    let m = _mm256_cmpeq_epi8(k, _mm256_set1_epi8(want));
                    let p = if NEAR { d } else { o };
                    plus[i] = _mm256_add_epi64(plus[i], _mm256_sad_epu8(_mm256_and_si256(p, m), zero));
                    if !NEAR {
                        less[i] = _mm256_add_epi64(less[i], _mm256_sad_epu8(_mm256_and_si256(v, m), zero));
                    }
                    count[i] = _mm256_sub_epi8(count[i], m);
                }
            }
        }
        if _mm256_movemask_epi8(far) != 0 {
            return None;
        }
        let mut e = Edge::default();
        for i in 0..4 {
            e.count[i] = sum64(_mm256_sad_epu8(count[i], zero)) as u32;
            let less = if NEAR { 128 * e.count[i] as i32 } else { sum64(less[i]) as i32 };
            e.sum[i] = sum64(plus[i]) as i32 - less;
        }
        Some(e)
    }
}

/// [`super::sao_band`] for bytes and widths of multiples of 32. Blocks have few bands, which are added up one
/// after the other.
#[target_feature(enable = "avx2")]
pub unsafe fn sao_band(rec: *const u8, sr: usize, org: *const u8, so: usize, w: usize, h: usize) -> Band {
    const ROWS: usize = 8;
    let mut out = Band { sum: [0; 32], count: [0; 32] };
    let none = _mm256_setzero_si256();
    // SAFETY: by the caller.
    unsafe {
        for y in (0..h).step_by(ROWS) {
            let rows = ROWS.min(h - y);
            for x in (0..w).step_by(32) {
                let mut band = [none; ROWS];
                let (mut low, mut high) = (_mm256_set1_epi8(31), none);
                for (r, band) in band.iter_mut().enumerate().take(rows) {
                    let v = _mm256_loadu_si256(rec.add((y + r) * sr + x).cast());
                    *band = _mm256_and_si256(_mm256_srli_epi16::<3>(v), _mm256_set1_epi8(31));
                    (low, high) = (_mm256_min_epu8(low, *band), _mm256_max_epu8(high, *band));
                }
                let mut ends = [[0u8; 32]; 2];
                _mm256_storeu_si256(ends[0].as_mut_ptr().cast(), low);
                _mm256_storeu_si256(ends[1].as_mut_ptr().cast(), high);
                let low = ends[0].iter().fold(31, |a, b| a.min(*b));
                let high = ends[1].iter().fold(0, |a, b| a.max(*b));
                for i in low..=high {
                    let this = _mm256_set1_epi8(i as i8);
                    let (mut count, mut more, mut less) = (none, none, none);
                    for (r, band) in band.iter().enumerate().take(rows) {
                        let m = _mm256_cmpeq_epi8(*band, this);
                        let v = _mm256_loadu_si256(rec.add((y + r) * sr + x).cast());
                        let o = _mm256_loadu_si256(org.add((y + r) * so + x).cast());
                        // (at most 8 in a byte)
                        count = _mm256_sub_epi8(count, m);
                        more = _mm256_add_epi64(more, _mm256_sad_epu8(_mm256_and_si256(o, m), none));
                        less = _mm256_add_epi64(less, _mm256_sad_epu8(_mm256_and_si256(v, m), none));
                    }
                    out.sum[i as usize] += sum64(_mm256_sub_epi64(more, less)) as i32;
                    out.count[i as usize] += sum64(_mm256_sad_epu8(count, none)) as u32;
                }
            }
        }
    }
    out
}

// (some of the functions are safe)
/// `fn name<P>(arguments) -> result = with AVX2, with SSE4.1;`, and the plain code for others.
macro_rules! tiers {
    ($(fn $name:ident$(<$p:ident>)?($($a:ident: $t:ty),*) $(-> $r:ty)? = $f:expr, $g:expr;)*) => {$(
        #[inline]
        pub unsafe fn $name$(<$p: Px>)?($($a: $t),*) $(-> $r)? {
            #[allow(unused_unsafe)]
            #[target_feature(enable = "avx2")]
            unsafe fn avx2$(<$p: Px>)?($($a: $t),*) $(-> $r)? {
                unsafe { $f($($a),*) }
            }
            #[allow(unused_unsafe)]
            #[target_feature(enable = "sse4.1")]
            unsafe fn sse41$(<$p: Px>)?($($a: $t),*) $(-> $r)? {
                unsafe { $g($($a),*) }
            }
            // SAFETY: the processor has what is asked for; the rest by the caller.
            unsafe {
                if std::arch::is_x86_feature_detected!("avx2") {
                    avx2($($a),*)
                } else if std::arch::is_x86_feature_detected!("sse4.1") {
                    sse41($($a),*)
                } else {
                    scalar::$name($($a),*)
                }
            }
        }
    )*};
}

tiers! {
    fn sad<P>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 = sad_one, scalar::sad;
    fn sad_x4<P>(a: *const P, sa: usize, b: [*const P; 4], sb: usize, w: usize, h: usize) -> [u32; 4] =
        sad_by, scalar::sad_x4;
    fn sad_mean<P>(a: *const P, sa: usize, b: [*const P; 2], sb: [usize; 2], w: usize, h: usize) -> u32 =
        sad_half, scalar::sad_mean;
    fn sse<P>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 = squares, scalar::sse;
    fn moments<P>(a: *const P, sa: usize, w: usize, h: usize) -> (u32, u64) = moments_by, scalar::moments;
    fn satd<P>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 =
        satd_by, lanes::satd::<One, One, P>;
    fn texture<P>(a: *const P, sa: usize, w: usize, h: usize) -> u32 = texture_by::<Two, P>, texture_by::<One, P>;
    fn psy<P>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 =
        psy_by::<Two, P>, psy_by::<One, P>;
    fn residual<P>(a: *const P, sa: usize, b: *const P, sb: usize, out: *mut i16, so: usize, w: usize, h: usize) =
        minus, scalar::residual;
    fn add<P>(p: *const P, sp: usize, r: *const i16, sr: usize, d: *mut P, sd: usize, w: usize, h: usize, depth: u32) =
        plus, scalar::add;
    fn twice_less<P>(a: *const P, sa: usize, b: *const P, sb: usize, d: *mut P, sd: usize, w: usize, h: usize, depth: u32) =
        twice, scalar::twice_less;
    fn mean<P>(a: *const P, sa: usize, b: *const P, sb: usize, d: *mut P, sd: usize, w: usize, h: usize) =
        middle, scalar::mean;
    fn halve<P>(a: *const P, sa: usize, out: &mut [u8], depth: u32) = halve_by, scalar::halve;
    fn sao_edge<P>(rec: *const P, sr: usize, org: *const P, so: usize, w: usize, h: usize, step: isize) -> Edge =
        sao_by, lanes::sao_edge::<One, P>;
}

/// The costs of the modes from 2 on ([`super::intra_costs`]); false if the processor has no AVX2 or samples
/// are too large.
#[inline]
pub unsafe fn angular_costs<P: Px>(
    a: *const P,
    sa: usize,
    plain: &Edges,
    smooth: &Edges,
    log2: u32,
    modes: u64,
    depth: u32,
    costs: &mut [u32; 35],
) -> bool {
    #[target_feature(enable = "avx2")]
    unsafe fn avx2<P: Px>(
        a: *const P,
        sa: usize,
        plain: &Edges,
        smooth: &Edges,
        log2: u32,
        modes: u64,
        depth: u32,
        costs: &mut [u32; 35],
    ) {
        unsafe { lanes::angular_costs::<One, Two, P>(a, sa, plain, smooth, log2, modes, depth, costs) }
    }
    let can = depth <= 10 && std::arch::is_x86_feature_detected!("avx2");
    if can {
        // SAFETY: AVX2 is there; the rest by the caller.
        unsafe { avx2(a, sa, plain, smooth, log2, modes, depth, costs) };
    }
    can
}

/// The same for functions of slices, which anybody may call.
macro_rules! safe_tiers {
    ($(fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)? = $f:expr, $g:expr;)*) => {
        mod inner {
            use super::*;
            tiers! { $(fn $name($($a: $t),*) $(-> $r)? = $f, $g;)* }
        }
        $(
            #[inline]
            pub fn $name($($a: $t),*) $(-> $r)? {
                // SAFETY: the functions in `super` have checked the lengths.
                unsafe { inner::$name($($a),*) }
            }
        )*
    };
}
safe_tiers! {
    fn sse_i16(a: &[i16], b: &[i16]) -> u64 = sse_words, scalar::sse_i16;
    fn dct(r: &[i16], stride: usize, out: &mut [i16], log2: u32, depth: u32) = transform::<Two>, transform::<One>;
    fn dst(r: &[i16], stride: usize, out: &mut [i16], depth: u32) = sine, sine;
    fn quantise(c: &[i16], level: &mut [i16], scale: i32, add: i32, shift: u32) -> u32 =
        levels, scalar::quantise;
    fn dequantise(level: &[i16], c: &mut [i16], scale: i32, shift: i32) = coefficients, scalar::dequantise;
}
