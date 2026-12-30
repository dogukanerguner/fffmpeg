//! Motion compensation for AVX-512, AVX2 and SSE4.1, written once for all widths of vectors.
//!
//! A filter hands its results, 14-bit samples, to a [`Sink`]: a block for later, or the
//! picture itself, for one prediction or as the second of two.
use crate::inter::{Shape, Target, ROW, ROWS};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// A vector of 16-bit lanes: `L` neighbours of a row, of one row or of `ROWS` below each other,
/// which are `step` elements apart in memory.
///
/// # Safety
/// All methods need a processor with the instructions, and pointers valid for `L` elements.
pub trait Lanes: Copy {
    const L: usize;
    const ROWS: usize = 1;
    unsafe fn load(p: *const i16, step: usize) -> Self;
    unsafe fn store(self, p: *mut i16, step: usize);
    unsafe fn widen(p: *const u8, step: usize) -> Self;
    /// Store lanes as bytes, saturated.
    unsafe fn narrow(self, p: *mut u8, step: usize);
    /// The first two, four or six lanes only, as bytes and as they are.
    unsafe fn narrow_some(self, p: *mut u8, step: usize, n: usize);
    unsafe fn store_some(self, p: *mut i16, step: usize, n: usize);
    unsafe fn all16(v: i16) -> Self;
    unsafe fn all32(v: i32) -> Self;
    /// The bytes of a row and of the one below in turns.
    unsafe fn pairs(p: *const u8, step: usize) -> Self;
    /// For every eight lanes the 16 bytes that begin at the first of them.
    unsafe fn around(p: *const u8, step: usize) -> Self;
    unsafe fn shuffle(self, by: __m128i) -> Self;
    unsafe fn low(self, b: Self) -> Self;
    unsafe fn high(self, b: Self) -> Self;
    unsafe fn maddubs(self, f: Self) -> Self;
    unsafe fn madd(self, f: Self) -> Self;
    unsafe fn add16(self, b: Self) -> Self;
    unsafe fn adds16(self, b: Self) -> Self;
    unsafe fn add32(self, b: Self) -> Self;
    /// `self` and the products of `v` and `f`, added in pairs.
    #[inline(always)]
    unsafe fn madd_to(self, v: Self, f: Self) -> Self {
        unsafe { self.add32(v.madd(f)) }
    }
    unsafe fn sra16(self, n: __m128i) -> Self;
    unsafe fn sll16(self, n: __m128i) -> Self;
    unsafe fn sra32(self, n: __m128i) -> Self;
    unsafe fn sll32(self, n: __m128i) -> Self;
    /// Two vectors of 32-bit lanes (from `low` and `high`) as 16 bits, saturated.
    unsafe fn packs(self, high: Self) -> Self;
    /// The even 16-bit lanes of this, the odd ones of `b`.
    unsafe fn weave(self, b: Self) -> Self;
    /// Limit lanes to 0..=max.
    unsafe fn limit(self, max: Self) -> Self;
}

macro_rules! lanes {
    ($t:ty, $n:literal, $load:ident $store:ident $set16:ident $set32:ident $shuffle:ident $low:ident
     $high:ident $maddubs:ident $madd:ident $add16:ident $adds16:ident $add32:ident $sra16:ident $sll16:ident $sra32:ident
     $sll32:ident $packs:ident $blend:expr, $min:ident $max:ident, $broadcast:expr, { $($rest:tt)* }) => {
        impl Lanes for $t {
            const L: usize = $n;
            #[inline(always)]
            unsafe fn load(p: *const i16, _: usize) -> Self { unsafe { $load(p.cast()) } }
            #[inline(always)]
            unsafe fn store(self, p: *mut i16, _: usize) { unsafe { $store(p.cast(), self) } }
            #[inline(always)]
            unsafe fn all16(v: i16) -> Self { unsafe { $set16(v) } }
            #[inline(always)]
            unsafe fn all32(v: i32) -> Self { unsafe { $set32(v) } }
            #[inline(always)]
            unsafe fn shuffle(self, by: __m128i) -> Self { unsafe { $shuffle(self, $broadcast(by)) } }
            #[inline(always)]
            unsafe fn low(self, b: Self) -> Self { unsafe { $low(self, b) } }
            #[inline(always)]
            unsafe fn high(self, b: Self) -> Self { unsafe { $high(self, b) } }
            #[inline(always)]
            unsafe fn maddubs(self, f: Self) -> Self { unsafe { $maddubs(self, f) } }
            #[inline(always)]
            unsafe fn madd(self, f: Self) -> Self { unsafe { $madd(self, f) } }
            #[inline(always)]
            unsafe fn add16(self, b: Self) -> Self { unsafe { $add16(self, b) } }
            #[inline(always)]
            unsafe fn adds16(self, b: Self) -> Self { unsafe { $adds16(self, b) } }
            #[inline(always)]
            unsafe fn add32(self, b: Self) -> Self { unsafe { $add32(self, b) } }
            #[inline(always)]
            unsafe fn sra16(self, n: __m128i) -> Self { unsafe { $sra16(self, n) } }
            #[inline(always)]
            unsafe fn sll16(self, n: __m128i) -> Self { unsafe { $sll16(self, n) } }
            #[inline(always)]
            unsafe fn sra32(self, n: __m128i) -> Self { unsafe { $sra32(self, n) } }
            #[inline(always)]
            unsafe fn sll32(self, n: __m128i) -> Self { unsafe { $sll32(self, n) } }
            #[inline(always)]
            unsafe fn packs(self, high: Self) -> Self { unsafe { $packs(self, high) } }
            #[inline(always)]
            unsafe fn weave(self, b: Self) -> Self { unsafe { $blend(self, b) } }
            #[inline(always)]
            unsafe fn limit(self, max: Self) -> Self { unsafe { $min($max(self, $set16(0)), max) } }
            $($rest)*
        }
    };
}

lanes!(__m128i, 8, _mm_loadu_si128 _mm_storeu_si128 _mm_set1_epi16 _mm_set1_epi32 _mm_shuffle_epi8
    _mm_unpacklo_epi16 _mm_unpackhi_epi16 _mm_maddubs_epi16 _mm_madd_epi16 _mm_add_epi16 _mm_adds_epi16 _mm_add_epi32
    _mm_sra_epi16 _mm_sll_epi16 _mm_sra_epi32 _mm_sll_epi32 _mm_packs_epi32 (|a, b| _mm_blend_epi16::<0xaa>(a, b)), _mm_min_epi16 _mm_max_epi16,
    (|v| v), {
    #[inline(always)]
    unsafe fn widen(p: *const u8, _: usize) -> Self {
        unsafe { _mm_cvtepu8_epi16(_mm_loadl_epi64(p.cast())) }
    }
    #[inline(always)]
    unsafe fn narrow(self, p: *mut u8, _: usize) {
        unsafe { _mm_storel_epi64(p.cast(), _mm_packus_epi16(self, self)) }
    }
    #[inline(always)]
    unsafe fn narrow_some(self, p: *mut u8, _: usize, n: usize) {
        unsafe {
            let v = _mm_packus_epi16(self, self);
            if n >= 4 {
                p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v));
            }
            if n != 4 {
                let last = if n == 2 { _mm_extract_epi16::<0>(v) } else { _mm_extract_epi16::<2>(v) };
                p.add(n - 2).cast::<i16>().write_unaligned(last as i16);
            }
        }
    }
    #[inline(always)]
    unsafe fn store_some(self, p: *mut i16, _: usize, n: usize) {
        unsafe {
            if n >= 4 {
                _mm_storel_epi64(p.cast(), self);
            }
            if n != 4 {
                let last = if n == 2 { _mm_extract_epi32::<0>(self) } else { _mm_extract_epi32::<2>(self) };
                p.add(n - 2).cast::<i32>().write_unaligned(last);
            }
        }
    }
    #[inline(always)]
    unsafe fn pairs(p: *const u8, step: usize) -> Self {
        unsafe { _mm_unpacklo_epi8(_mm_loadl_epi64(p.cast()), _mm_loadl_epi64(p.add(step).cast())) }
    }
    #[inline(always)]
    unsafe fn around(p: *const u8, _: usize) -> Self {
        unsafe { _mm_loadu_si128(p.cast()) }
    }
});

lanes!(__m256i, 16, _mm256_loadu_si256 _mm256_storeu_si256 _mm256_set1_epi16 _mm256_set1_epi32
    _mm256_shuffle_epi8 _mm256_unpacklo_epi16 _mm256_unpackhi_epi16 _mm256_maddubs_epi16 _mm256_madd_epi16 _mm256_add_epi16
    _mm256_adds_epi16 _mm256_add_epi32 _mm256_sra_epi16 _mm256_sll_epi16 _mm256_sra_epi32 _mm256_sll_epi32 _mm256_packs_epi32
    (|a, b| _mm256_blend_epi16::<0xaa>(a, b)), _mm256_min_epi16 _mm256_max_epi16,
    (|v| _mm256_broadcastsi128_si256(v)), {
    #[inline(always)]
    unsafe fn widen(p: *const u8, _: usize) -> Self {
        unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(p.cast())) }
    }
    #[inline(always)]
    unsafe fn narrow(self, p: *mut u8, _: usize) {
        unsafe {
            let v = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(self, self));
            _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(v))
        }
    }
    #[inline(always)]
    unsafe fn narrow_some(self, p: *mut u8, step: usize, n: usize) {
        unsafe { _mm256_castsi256_si128(self).narrow_some(p, step, n) }
    }
    #[inline(always)]
    unsafe fn store_some(self, p: *mut i16, step: usize, n: usize) {
        unsafe { _mm256_castsi256_si128(self).store_some(p, step, n) }
    }
    #[inline(always)]
    unsafe fn pairs(p: *const u8, step: usize) -> Self {
        unsafe {
            let (a, b) = (_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.add(step).cast()));
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_unpacklo_epi8(a, b)), _mm_unpackhi_epi8(a, b))
        }
    }
    #[inline(always)]
    unsafe fn around(p: *const u8, _: usize) -> Self {
        unsafe {
            let v = _mm256_castsi128_si256(_mm_loadu_si128(p.cast()));
            _mm256_inserti128_si256::<1>(v, _mm_loadu_si128(p.add(8).cast()))
        }
    }
});

lanes!(__m512i, 32, _mm512_loadu_si512 _mm512_storeu_si512 _mm512_set1_epi16 _mm512_set1_epi32
    _mm512_shuffle_epi8 _mm512_unpacklo_epi16 _mm512_unpackhi_epi16 _mm512_maddubs_epi16 _mm512_madd_epi16 _mm512_add_epi16
    _mm512_adds_epi16 _mm512_add_epi32 _mm512_sra_epi16 _mm512_sll_epi16 _mm512_sra_epi32 _mm512_sll_epi32 _mm512_packs_epi32
    (|a, b| _mm512_mask_blend_epi16(0xaaaa_aaaa, a, b)), _mm512_min_epi16 _mm512_max_epi16,
    (|v| _mm512_broadcast_i32x4(v)), {
    #[inline(always)]
    unsafe fn widen(p: *const u8, _: usize) -> Self {
        unsafe { _mm512_cvtepu8_epi16(_mm256_loadu_si256(p.cast())) }
    }
    #[inline(always)]
    unsafe fn narrow(self, p: *mut u8, _: usize) {
        unsafe {
            let v = _mm512_max_epi16(self, _mm512_setzero_si512());
            _mm256_storeu_si256(p.cast(), _mm512_cvtusepi16_epi8(v))
        }
    }
    #[inline(always)]
    unsafe fn narrow_some(self, p: *mut u8, step: usize, n: usize) {
        unsafe { _mm512_castsi512_si128(self).narrow_some(p, step, n) }
    }
    #[inline(always)]
    unsafe fn store_some(self, p: *mut i16, step: usize, n: usize) {
        unsafe { _mm512_castsi512_si128(self).store_some(p, step, n) }
    }
    #[inline(always)]
    unsafe fn pairs(p: *const u8, step: usize) -> Self {
        unsafe {
            let (low, high) = (__m256i::pairs(p, step), __m256i::pairs(p.add(16), step));
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high)
        }
    }
    #[inline(always)]
    unsafe fn around(p: *const u8, _: usize) -> Self {
        unsafe {
            let (low, high) = (__m256i::around(p, 0), __m256i::around(p.add(16), 0));
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high)
        }
    }
    #[inline(always)]
    unsafe fn madd_to(self, v: Self, f: Self) -> Self {
        unsafe { _mm512_dpwssd_epi32(self, v, f) }
    }
});

/// The narrower vectors on a processor that multiplies and adds in one instruction.
#[derive(Clone, Copy)]
struct Vnni<T>(T);

macro_rules! vnni {
    ($t:ty, $dot:ident) => {
        vnni! { @ $t, $dot,
            { all16(v: i16) all32(v: i32) load(p: *const i16, step: usize) widen(p: *const u8, step: usize)
              pairs(p: *const u8, step: usize) around(p: *const u8, step: usize) }
            { add16 adds16 add32 maddubs madd low high packs weave limit }
            { shuffle sra16 sll16 sra32 sll32 }
        }
    };
    (@ $t:ty, $dot:ident, { $($new:ident($($a:ident: $at:ty),*))* } { $($two:ident)* } { $($by:ident)* }) => {
        impl Lanes for Vnni<$t> {
            const L: usize = <$t as Lanes>::L;
            $(#[inline(always)]
            unsafe fn $new($($a: $at),*) -> Self { unsafe { Vnni(<$t as Lanes>::$new($($a),*)) } })*
            $(#[inline(always)]
            unsafe fn $two(self, b: Self) -> Self { unsafe { Vnni(self.0.$two(b.0)) } })*
            $(#[inline(always)]
            unsafe fn $by(self, n: __m128i) -> Self { unsafe { Vnni(self.0.$by(n)) } })*
            #[inline(always)]
            unsafe fn store(self, p: *mut i16, step: usize) { unsafe { self.0.store(p, step) } }
            #[inline(always)]
            unsafe fn narrow(self, p: *mut u8, step: usize) { unsafe { self.0.narrow(p, step) } }
            #[inline(always)]
            unsafe fn narrow_some(self, p: *mut u8, step: usize, n: usize) { unsafe { self.0.narrow_some(p, step, n) } }
            #[inline(always)]
            unsafe fn store_some(self, p: *mut i16, step: usize, n: usize) { unsafe { self.0.store_some(p, step, n) } }
            #[inline(always)]
            unsafe fn madd_to(self, v: Self, f: Self) -> Self { unsafe { Vnni($dot(self.0, v.0, f.0)) } }
        }
    };
}
vnni!(__m128i, _mm_dpwssd_epi32);
vnni!(__m256i, _mm256_dpwssd_epi32);

/// Two rows in the halves of a vector: for blocks that are not as wide as it is.
#[derive(Clone, Copy)]
struct Twin<T>(T);

/// A vector of two halves.
trait Halves: Lanes {
    type Half: Lanes;
    unsafe fn join(a: Self::Half, b: Self::Half) -> Self;
    unsafe fn split(self) -> (Self::Half, Self::Half);
    /// Each half as bytes, saturated.
    #[inline(always)]
    unsafe fn narrow_halves(self, p: *mut u8, step: usize) {
        unsafe {
            let (a, b) = self.split();
            a.narrow(p, 0);
            b.narrow(p.add(step), 0);
        }
    }
}

impl Halves for __m256i {
    type Half = __m128i;
    #[inline(always)]
    unsafe fn join(a: __m128i, b: __m128i) -> Self {
        unsafe { _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b) }
    }
    #[inline(always)]
    unsafe fn split(self) -> (__m128i, __m128i) {
        unsafe { (_mm256_castsi256_si128(self), _mm256_extracti128_si256::<1>(self)) }
    }
    #[inline(always)]
    unsafe fn narrow_halves(self, p: *mut u8, step: usize) {
        unsafe {
            let (a, b) = _mm256_packus_epi16(self, self).split();
            _mm_storel_epi64(p.cast(), a);
            _mm_storel_epi64(p.add(step).cast(), b);
        }
    }
}

impl Halves for Vnni<__m256i> {
    type Half = Vnni<__m128i>;
    #[inline(always)]
    unsafe fn join(a: Self::Half, b: Self::Half) -> Self {
        unsafe { Vnni(__m256i::join(a.0, b.0)) }
    }
    #[inline(always)]
    unsafe fn split(self) -> (Self::Half, Self::Half) {
        unsafe {
            let (a, b) = self.0.split();
            (Vnni(a), Vnni(b))
        }
    }
    #[inline(always)]
    unsafe fn narrow_halves(self, p: *mut u8, step: usize) {
        unsafe { self.0.narrow_halves(p, step) }
    }
}

impl Halves for __m512i {
    type Half = __m256i;
    #[inline(always)]
    unsafe fn join(a: __m256i, b: __m256i) -> Self {
        unsafe { _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b) }
    }
    #[inline(always)]
    unsafe fn split(self) -> (__m256i, __m256i) {
        unsafe { (_mm512_castsi512_si256(self), _mm512_extracti64x4_epi64::<1>(self)) }
    }
    #[inline(always)]
    unsafe fn narrow_halves(self, p: *mut u8, step: usize) {
        unsafe {
            let v = _mm512_cvtusepi16_epi8(_mm512_max_epi16(self, _mm512_setzero_si512()));
            _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(v));
            _mm_storeu_si128(p.add(step).cast(), _mm256_extracti128_si256::<1>(v));
        }
    }
}

macro_rules! twin {
    ({ $($two:ident)* } { $($by:ident)* }) => {
        impl<T: Halves> Lanes for Twin<T> {
            const L: usize = T::Half::L;
            const ROWS: usize = 2;
            #[inline(always)]
            unsafe fn all16(v: i16) -> Self { unsafe { Twin(T::all16(v)) } }
            #[inline(always)]
            unsafe fn all32(v: i32) -> Self { unsafe { Twin(T::all32(v)) } }
            #[inline(always)]
            unsafe fn load(p: *const i16, step: usize) -> Self {
                unsafe { Twin(T::join(T::Half::load(p, 0), T::Half::load(p.add(step), 0))) }
            }
            #[inline(always)]
            unsafe fn widen(p: *const u8, step: usize) -> Self {
                unsafe { Twin(T::join(T::Half::widen(p, 0), T::Half::widen(p.add(step), 0))) }
            }
            #[inline(always)]
            unsafe fn pairs(p: *const u8, step: usize) -> Self {
                unsafe { Twin(T::join(T::Half::pairs(p, step), T::Half::pairs(p.add(step), step))) }
            }
            #[inline(always)]
            unsafe fn around(p: *const u8, step: usize) -> Self {
                unsafe { Twin(T::join(T::Half::around(p, 0), T::Half::around(p.add(step), 0))) }
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut i16, step: usize) {
                unsafe {
                    let (a, b) = self.0.split();
                    a.store(p, 0);
                    b.store(p.add(step), 0);
                }
            }
            #[inline(always)]
            unsafe fn narrow(self, p: *mut u8, step: usize) { unsafe { self.0.narrow_halves(p, step) } }
            #[inline(always)]
            unsafe fn narrow_some(self, p: *mut u8, step: usize, n: usize) {
                unsafe {
                    let (a, b) = self.0.split();
                    a.narrow_some(p, 0, n);
                    b.narrow_some(p.add(step), 0, n);
                }
            }
            #[inline(always)]
            unsafe fn store_some(self, p: *mut i16, step: usize, n: usize) {
                unsafe {
                    let (a, b) = self.0.split();
                    a.store_some(p, 0, n);
                    b.store_some(p.add(step), 0, n);
                }
            }
            #[inline(always)]
            unsafe fn madd_to(self, v: Self, f: Self) -> Self { unsafe { Twin(self.0.madd_to(v.0, f.0)) } }
            $(#[inline(always)]
            unsafe fn $two(self, b: Self) -> Self { unsafe { Twin(self.0.$two(b.0)) } })*
            $(#[inline(always)]
            unsafe fn $by(self, n: __m128i) -> Self { unsafe { Twin(self.0.$by(n)) } })*
        }
    };
}
twin! {
    { add16 adds16 add32 maddubs madd low high packs weave limit }
    { shuffle sra16 sll16 sra32 sll32 }
}

/// Samples of a picture.
pub trait Px: Copy + Default {
    const BYTES: bool;
    /// # Safety
    /// See [`Lanes`].
    unsafe fn get<T: Lanes>(p: *const Self, step: usize) -> T;
    /// Store lanes, limited to 0..=max.
    ///
    /// # Safety
    /// See [`Lanes`].
    unsafe fn put<T: Lanes>(v: T, max: i16, p: *mut Self, step: usize);
    /// The first two, four or six of them.
    ///
    /// # Safety
    /// See [`Lanes`].
    unsafe fn put_some<T: Lanes>(v: T, max: i16, p: *mut Self, step: usize, n: usize);
}

impl Px for u8 {
    const BYTES: bool = true;
    #[inline(always)]
    unsafe fn get<T: Lanes>(p: *const u8, step: usize) -> T {
        unsafe { T::widen(p, step) }
    }
    #[inline(always)]
    unsafe fn put<T: Lanes>(v: T, _max: i16, p: *mut u8, step: usize) {
        unsafe { v.narrow(p, step) }
    }
    #[inline(always)]
    unsafe fn put_some<T: Lanes>(v: T, _max: i16, p: *mut u8, step: usize, n: usize) {
        unsafe { v.narrow_some(p, step, n) }
    }
}

impl Px for u16 {
    const BYTES: bool = false;
    #[inline(always)]
    unsafe fn get<T: Lanes>(p: *const u16, step: usize) -> T {
        unsafe { T::load(p.cast(), step) }
    }
    #[inline(always)]
    unsafe fn put<T: Lanes>(v: T, max: i16, p: *mut u16, step: usize) {
        unsafe { v.limit(T::all16(max)).store(p.cast(), step) }
    }
    #[inline(always)]
    unsafe fn put_some<T: Lanes>(v: T, max: i16, p: *mut u16, step: usize, n: usize) {
        unsafe { v.limit(T::all16(max)).store_some(p.cast(), step, n) }
    }
}

/// Where the results of a filter go.
trait Sink: Copy {
    /// Take the lanes for `n` samples of a row from (x, y) on: all of them, or the first few of 8.
    unsafe fn take<T: Lanes>(self, v: T, x: usize, y: usize, n: usize);
}

#[derive(Clone, Copy)]
struct ToBlock(*mut i16);

impl Sink for ToBlock {
    #[inline(always)]
    unsafe fn take<T: Lanes>(self, v: T, x: usize, y: usize, _n: usize) {
        // (rows have room for whole vectors)
        unsafe { v.store(self.0.add(y * ROW + x), ROW) }
    }
}

/// To the picture, alone or together with the prediction in `other`.
#[derive(Clone, Copy)]
struct ToPicture<P> {
    dst: *mut P,
    stride: usize,
    other: *const i16,
    shift: __m128i,
    round: i16,
    max: i16,
}

#[derive(Clone, Copy)]
struct Both<P>(ToPicture<P>);

#[inline(always)]
unsafe fn put<P: Px, T: Lanes>(s: ToPicture<P>, v: T, x: usize, y: usize, n: usize) {
    unsafe {
        let p = s.dst.add(y * s.stride + x);
        if n == T::L {
            P::put(v, s.max, p, s.stride);
        } else {
            P::put_some(v, s.max, p, s.stride, n);
        }
    }
}

impl<P: Px> Sink for ToPicture<P> {
    #[inline(always)]
    unsafe fn take<T: Lanes>(self, v: T, x: usize, y: usize, n: usize) {
        unsafe { put(self, v.adds16(T::all16(self.round)).sra16(self.shift), x, y, n) }
    }
}

impl<P: Px> Sink for Both<P> {
    #[inline(always)]
    unsafe fn take<T: Lanes>(self, v: T, x: usize, y: usize, n: usize) {
        let s = self.0;
        unsafe {
            // (a sum that saturates is beyond the largest sample anyway)
            let sum = v.adds16(T::load(s.other.add(y * ROW + x), ROW)).adds16(T::all16(s.round));
            put(s, sum.sra16(s.shift), x, y, n)
        }
    }
}

/// Work on a strip of a block as wide as a vector.
trait Strip {
    /// The rows of the whole block.
    fn rows(&self) -> usize;
    /// `n` columns from `x` on, of `h` rows from `y` on: whole vectors.
    unsafe fn strip<T: Lanes>(&self, x: usize, n: usize, y: usize, h: usize);
}

/// A strip in vectors of two rows, and the last row alone if their number is odd.
#[inline(always)]
unsafe fn by_two<T: Halves>(s: &impl Strip, x: usize, n: usize) {
    let h = s.rows();
    unsafe {
        s.strip::<Twin<T>>(x, n, 0, h & !1);
        if h & 1 != 0 {
            s.strip::<T::Half>(x, n, h - 1, 1);
        }
    }
}

/// What the processor has.
const SSE41: u8 = 1;
pub const AVX2: u8 = 2;
/// AVX-512 F, BW, VL and VNNI.
const AVX512: u8 = 3;

#[inline(always)]
unsafe fn strips<const TIER: u8>(w: usize, s: impl Strip) {
    let (mut x, h) = (0, s.rows());
    unsafe {
        while TIER == AVX512 && w - x >= 32 {
            s.strip::<__m512i>(x, 32, 0, h);
            x += 32;
        }
        while TIER >= AVX2 && w - x >= 16 {
            if TIER == AVX512 {
                by_two::<__m512i>(&s, x, 16);
            } else {
                s.strip::<__m256i>(x, 16, 0, h);
            }
            x += 16;
        }
        while x < w {
            let n = (w - x).min(8);
            match TIER {
                AVX512 => by_two::<Vnni<__m256i>>(&s, x, n),
                AVX2 => by_two::<__m256i>(&s, x, n),
                _ => s.strip::<__m128i>(x, n, 0, h),
            }
            x += 8;
        }
    }
}

/// Whole vectors: the samples at 14 bits.
struct Copy14<P, S> {
    src: *const P,
    stride: usize,
    h: usize,
    up: __m128i,
    sink: S,
}

impl<P: Px, S: Sink> Strip for Copy14<P, S> {
    #[inline(always)]
    fn rows(&self) -> usize {
        self.h
    }
    #[inline(always)]
    unsafe fn strip<T: Lanes>(&self, x: usize, n: usize, y: usize, h: usize) {
        for y in (y..y + h).step_by(T::ROWS) {
            let v = unsafe { P::get::<T>(self.src.add(y * self.stride + x), self.stride) };
            unsafe { self.sink.take(v.sll16(self.up), x, y, n) }
        }
    }
}

/// A filter along the rows. `src`: the sample under the first tap.
struct Rows<'a, P, S, const N: usize> {
    src: *const P,
    stride: usize,
    h: usize,
    f: &'a [i16; N],
    shift: u32,
    sink: S,
}

impl<P: Px, S: Sink, const N: usize> Strip for Rows<'_, P, S, N> {
    #[inline(always)]
    fn rows(&self) -> usize {
        self.h
    }
    #[inline(always)]
    unsafe fn strip<T: Lanes>(&self, x: usize, n: usize, y: usize, h: usize) {
        unsafe {
            if P::BYTES {
                let f: [T; 4] = std::array::from_fn(|i| T::all16(pair8(self.f, i)));
                let by: [__m128i; 4] = std::array::from_fn(|i| {
                    let first = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
                    _mm_add_epi8(first, _mm_set1_epi8(2 * i as i8))
                });
                for y in (y..y + h).step_by(T::ROWS) {
                    let v = T::around(self.src.add(y * self.stride + x).cast(), self.stride);
                    let mut sum = v.shuffle(by[0]).maddubs(f[0]);
                    for i in 1..N / 2 {
                        sum = sum.add16(v.shuffle(by[i]).maddubs(f[i]));
                    }
                    self.sink.take(sum, x, y, n);
                }
            } else {
                let f: [T; 4] = std::array::from_fn(|i| T::all32(pair16(self.f, i)));
                let (down, up) = (count(self.shift), count(16 - self.shift));
                for y in (y..y + h).step_by(T::ROWS) {
                    let p: *const i16 = self.src.add(y * self.stride + x).cast();
                    let load = |i: usize| T::load(p.add(i), self.stride);
                    // pairs from even samples on give every other result, those from odd ones the rest
                    let (mut even, mut odd) = (load(0).madd(f[0]), load(1).madd(f[0]));
                    for i in 1..N / 2 {
                        even = even.madd_to(load(2 * i), f[i]);
                        odd = odd.madd_to(load(2 * i + 1), f[i]);
                    }
                    self.sink.take(even.sra32(down).weave(odd.sll32(up)), x, y, n);
                }
            }
        }
    }
}

/// A filter along the columns. `src`: the sample under the first tap.
struct Columns<'a, P, S, const N: usize> {
    src: *const P,
    stride: usize,
    h: usize,
    f: &'a [i16; N],
    shift: u32,
    sink: S,
}

impl<P: Px, S: Sink, const N: usize> Strip for Columns<'_, P, S, N> {
    #[inline(always)]
    fn rows(&self) -> usize {
        self.h
    }
    #[inline(always)]
    unsafe fn strip<T: Lanes>(&self, x: usize, n: usize, y: usize, h: usize) {
        unsafe {
            let src = self.src.add(y * self.stride + x);
            // Every pair of rows is put together once, and used by up to N / 2 results. With
            // two rows to a vector the next pair is in it, too.
            let count_of = (h + N - 2).div_ceil(T::ROWS);
            if P::BYTES {
                let f: [T; 4] = std::array::from_fn(|i| T::all16(pair8(self.f, i)));
                let mut pairs = [MaybeUninit::<T>::uninit(); ROWS + 8];
                let mut row: *const u8 = src.cast();
                for p in pairs[..count_of].iter_mut() {
                    p.write(T::pairs(row, self.stride));
                    row = row.add(T::ROWS * self.stride);
                }
                for k in 0..h / T::ROWS {
                    let p = |i: usize| pairs.get_unchecked(k + 2 * i / T::ROWS).assume_init();
                    let mut sum = p(0).maddubs(f[0]);
                    for i in 1..N / 2 {
                        sum = sum.add16(p(i).maddubs(f[i]));
                    }
                    self.sink.take(sum, x, y + k * T::ROWS, n);
                }
            } else {
                let f: [T; 4] = std::array::from_fn(|i| T::all32(pair16(self.f, i)));
                let shift = count(self.shift);
                let mut pairs = [MaybeUninit::<(T, T)>::uninit(); ROWS + 8];
                let mut row: *const i16 = src.cast();
                let mut a = T::load(row, self.stride);
                for p in pairs[..count_of].iter_mut() {
                    let b = T::load(row.add(self.stride), self.stride);
                    p.write((a.low(b), a.high(b)));
                    row = row.add(T::ROWS * self.stride);
                    a = if T::ROWS == 1 { b } else { T::load(row, self.stride) };
                }
                for k in 0..h / T::ROWS {
                    let p = |i: usize| pairs.get_unchecked(k + 2 * i / T::ROWS).assume_init();
                    let (mut low, mut high) = (p(0).0.madd(f[0]), p(0).1.madd(f[0]));
                    for i in 1..N / 2 {
                        low = low.madd_to(p(i).0, f[i]);
                        high = high.madd_to(p(i).1, f[i]);
                    }
                    self.sink.take(low.sra32(shift).packs(high.sra32(shift)), x, y + k * T::ROWS, n);
                }
            }
        }
    }
}

/// Two neighbouring taps as bytes, and as words.
#[inline(always)]
fn pair8<const N: usize>(f: &[i16; N], i: usize) -> i16 {
    match 2 * i < N {
        true => f[2 * i] & 255 | f[2 * i + 1] << 8,
        false => 0,
    }
}

#[inline(always)]
fn pair16<const N: usize>(f: &[i16; N], i: usize) -> i32 {
    match 2 * i < N {
        true => f[2 * i] as i32 & 0xffff | (f[2 * i + 1] as i32) << 16,
        false => 0,
    }
}

#[inline(always)]
fn count(n: u32) -> __m128i {
    // SAFETY: SSE2 is part of x86-64.
    unsafe { _mm_cvtsi32_si128(n as i32) }
}

/// # Safety
/// The processor has the instructions; sizes as checked by [`predict`].
#[inline(always)]
unsafe fn filter<P: Px, S: Sink, const N: usize, const TIER: u8>(
    src: *const P,
    s: Shape,
    (fx, fy): (Option<&[i16; N]>, Option<&[i16; N]>),
    depth: u32,
    sink: S,
) {
    let (stride, h, shift) = (s.stride, s.h, depth - 8);
    let lead = N / 2 - 1;
    unsafe {
        match (fx, fy) {
            (None, None) => {
                let src = src.add(lead * stride + lead);
                strips::<TIER>(s.w, Copy14 { src, stride, h, up: count(14 - depth), sink })
            }
            (Some(f), None) => strips::<TIER>(s.w, Rows { src: src.add(lead * stride), stride, h, f, shift, sink }),
            (None, Some(f)) => strips::<TIER>(s.w, Columns { src: src.add(lead), stride, h, f, shift, sink }),
            (Some(fx), Some(fy)) => {
                let mut mid = MaybeUninit::<[i16; ROW * (ROWS + 8)]>::uninit();
                let mid: *mut i16 = mid.as_mut_ptr().cast();
                strips::<TIER>(s.w, Rows { src, stride, h: h + N - 1, f: fx, shift, sink: ToBlock(mid) });
                // (words: the samples of the first pass, whatever `P` is)
                let src: *const u16 = mid.cast();
                strips::<TIER>(s.w, Columns { src, stride: ROW, h, f: fy, shift: 6, sink })
            }
        }
    }
}

#[inline(always)]
unsafe fn to_target<P: Px, const N: usize, const TIER: u8>(
    src: &[P],
    s: Shape,
    f: (Option<&[i16; N]>, Option<&[i16; N]>),
    depth: u32,
    target: Target<P>,
) {
    unsafe {
        match target {
            Target::Block(b) => filter::<P, _, N, TIER>(src.as_ptr(), s, f, depth, ToBlock(b.as_mut_ptr())),
            Target::Picture(dst, stride, other) => {
                let shift = 14 - depth + other.is_some() as u32;
                let sink = ToPicture {
                    dst: dst.as_mut_ptr(),
                    stride,
                    other: other.map_or(std::ptr::null(), |o| o.as_ptr()),
                    shift: count(shift),
                    round: 1 << (shift - 1),
                    max: ((1 << depth) - 1) as i16,
                };
                match other {
                    Some(_) => filter::<P, _, N, TIER>(src.as_ptr(), s, f, depth, Both(sink)),
                    None => filter::<P, _, N, TIER>(src.as_ptr(), s, f, depth, sink),
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn avx512<P: Px, const N: usize>(
    src: &[P],
    s: Shape,
    f: (Option<&[i16; N]>, Option<&[i16; N]>),
    depth: u32,
    target: Target<P>,
) {
    unsafe { to_target::<P, N, AVX512>(src, s, f, depth, target) }
}

#[target_feature(enable = "avx2")]
unsafe fn avx2<P: Px, const N: usize>(
    src: &[P],
    s: Shape,
    f: (Option<&[i16; N]>, Option<&[i16; N]>),
    depth: u32,
    target: Target<P>,
) {
    unsafe { to_target::<P, N, AVX2>(src, s, f, depth, target) }
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41<P: Px, const N: usize>(
    src: &[P],
    s: Shape,
    f: (Option<&[i16; N]>, Option<&[i16; N]>),
    depth: u32,
    target: Target<P>,
) {
    unsafe { to_target::<P, N, SSE41>(src, s, f, depth, target) }
}

/// Interpolate; `src` begins `N / 2 - 1` samples left of and above the block. Gives the
/// target back if the processor has neither AVX2 nor SSE4.1.
pub fn predict<'a, P: Px, const N: usize>(
    src: &[P],
    s: Shape,
    f: (Option<&[i16; N]>, Option<&[i16; N]>),
    depth: u32,
    target: Target<'a, P>,
) -> Option<Target<'a, P>> {
    // whole groups of 16 samples and 8 more are read
    let reads = (s.h + N - 2) * s.stride + s.w.next_multiple_of(16) + 8;
    assert!((1..=ROW).contains(&s.w) && (1..=ROWS).contains(&s.h) && src.len() >= reads && (8..=12).contains(&depth));
    assert!(s.w % 2 == 0);
    if let Target::Picture(dst, stride, _) = &target {
        assert!(*stride >= s.w && dst.len() >= (s.h - 1) * stride + s.w);
    }
    // SAFETY: the instructions are there, and what is read and written was checked.
    unsafe {
        match tier() {
            AVX512 => avx512(src, s, f, depth, target),
            AVX2 => avx2(src, s, f, depth, target),
            SSE41 => sse41(src, s, f, depth, target),
            _ => return Some(target),
        }
    }
    None
}

/// Tests may ask for less than the processor has.
#[cfg(test)]
pub static AT_MOST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(AVX512);

#[inline(always)]
pub fn tier() -> u8 {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    // (one look instead of five: this is asked for every block)
    static TIER: AtomicU8 = AtomicU8::new(UNKNOWN);
    const UNKNOWN: u8 = 255;
    let tier = match TIER.load(Relaxed) {
        UNKNOWN => {
            let t = look();
            TIER.store(t, Relaxed);
            t
        }
        t => t,
    };
    #[cfg(test)]
    return tier.min(AT_MOST.load(Relaxed));
    #[cfg(not(test))]
    tier
}

#[cold]
fn look() -> u8 {
    use std::arch::is_x86_feature_detected as has;
    let all = has!("avx512vnni") && has!("avx512bw") && has!("avx512vl") && has!("avx512f") && has!("avx2");
    // Ice Lake lowers its clock for registers of 512 bits, for all that follows as well: a whole
    // decoder took 6 % longer (Xeon 8370C). With them a Xeon 6975P-C and an EPYC 9V45 gain up to
    // 2 % and a Xeon 8573C up to 7, a Xeon 6973P-C mostly loses 2 to 5. BF16, which is not used
    // here, tells these from Ice Lake.
    if all && has!("avx512bf16") {
        AVX512
    } else if has!("avx2") {
        AVX2
    } else {
        has!("sse4.1") as u8 * SSE41
    }
}
