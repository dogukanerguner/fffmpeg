//! The kernels of [`super`] for x86-64 with SSE4.1 and AVX2: those of [`lanes`], and the plain code
//! compiled again for what the processor has.
use super::{lanes, scalar, Edge, Px};
use lanes::Lanes;
use std::arch::x86_64::*;

macro_rules! lanes {
    ($name:ident($v:ty), $width:literal, $load8:expr, $store:expr, $halves:ident:
     $words:ident $all:ident $int:ident $add:ident $sub:ident $and:ident $abs:ident $max:ident $above:ident
     $same:ident $mask:ident $low1:ident $high1:ident $low2:ident $high2:ident $low4:ident $high4:ident
     $dot:ident $add32:ident $sub32:ident $abs32:ident $down:ident $pack:ident) => {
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
unsafe fn halves(v: __m256i) -> __m128i {
    unsafe { _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)) }
}

lanes!(One(__m128i), 8, |p: *const u8| _mm_cvtepu8_epi16(_mm_loadl_epi64(p.cast())),
    |v, p: *mut i16, _| _mm_storeu_si128(p.cast(), v), same:
    _mm_loadu_si128 _mm_set1_epi16 _mm_set1_epi32 _mm_add_epi16 _mm_sub_epi16 _mm_and_si128 _mm_abs_epi16
    _mm_max_epi16 _mm_cmpgt_epi16 _mm_cmpeq_epi16 _mm_movemask_epi8 _mm_unpacklo_epi16 _mm_unpackhi_epi16
    _mm_unpacklo_epi32 _mm_unpackhi_epi32 _mm_unpacklo_epi64 _mm_unpackhi_epi64
    _mm_madd_epi16 _mm_add_epi32 _mm_sub_epi32 _mm_abs_epi32 _mm_sra_epi32 _mm_packs_epi32);
lanes!(Two(__m256i), 16, |p: *const u8| _mm256_cvtepu8_epi16(_mm_loadu_si128(p.cast())),
    |v, p: *mut i16, gap| {
        _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(v));
        _mm_storeu_si128(p.add(gap).cast(), _mm256_extracti128_si256::<1>(v));
    }, halves:
    _mm256_loadu_si256 _mm256_set1_epi16 _mm256_set1_epi32 _mm256_add_epi16 _mm256_sub_epi16 _mm256_and_si256
    _mm256_abs_epi16 _mm256_max_epi16 _mm256_cmpgt_epi16 _mm256_cmpeq_epi16 _mm256_movemask_epi8
    _mm256_unpacklo_epi16 _mm256_unpackhi_epi16
    _mm256_unpacklo_epi32 _mm256_unpackhi_epi32 _mm256_unpacklo_epi64 _mm256_unpackhi_epi64
    _mm256_madd_epi16 _mm256_add_epi32 _mm256_sub_epi32 _mm256_abs_epi32 _mm256_sra_epi32 _mm256_packs_epi32);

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
    fn sad<P>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 = scalar::sad, scalar::sad;
    fn sad_x4<P>(a: *const P, sa: usize, b: [*const P; 4], sb: usize, w: usize, h: usize) -> [u32; 4] =
        scalar::sad_x4, scalar::sad_x4;
    fn sad_mean<P>(a: *const P, sa: usize, b: [*const P; 2], sb: [usize; 2], w: usize, h: usize) -> u32 =
        scalar::sad_mean, scalar::sad_mean;
    fn sse<P>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 = scalar::sse, scalar::sse;
    fn moments<P>(a: *const P, sa: usize, w: usize, h: usize) -> (u32, u64) = scalar::moments, scalar::moments;
    fn satd<P>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 =
        lanes::satd::<One, Two, P>, lanes::satd::<One, One, P>;
    fn texture<P>(a: *const P, sa: usize, w: usize, h: usize) -> u32 = texture_by::<Two, P>, texture_by::<One, P>;
    fn psy<P>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 =
        psy_by::<Two, P>, psy_by::<One, P>;
    fn residual<P>(a: *const P, sa: usize, b: *const P, sb: usize, out: *mut i16, so: usize, w: usize, h: usize) =
        scalar::residual, scalar::residual;
    fn add<P>(p: *const P, sp: usize, r: *const i16, sr: usize, d: *mut P, sd: usize, w: usize, h: usize, depth: u32) =
        scalar::add, scalar::add;
    fn twice_less<P>(a: *const P, sa: usize, b: *const P, sb: usize, d: *mut P, sd: usize, w: usize, h: usize, depth: u32) =
        scalar::twice_less, scalar::twice_less;
    fn mean<P>(a: *const P, sa: usize, b: *const P, sb: usize, d: *mut P, sd: usize, w: usize, h: usize) =
        scalar::mean, scalar::mean;
    fn halve<P>(a: *const P, sa: usize, out: &mut [u8], depth: u32) = scalar::halve, scalar::halve;
    fn sao_edge<P>(rec: *const P, sr: usize, org: *const P, so: usize, w: usize, h: usize, step: isize) -> Edge =
        lanes::sao_edge::<Two, P>, lanes::sao_edge::<One, P>;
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
    fn sse_i16(a: &[i16], b: &[i16]) -> u64 = scalar::sse_i16, scalar::sse_i16;
    fn dct(r: &[i16], stride: usize, out: &mut [i16], log2: u32, depth: u32) = transform::<Two>, transform::<One>;
    fn dst(r: &[i16], stride: usize, out: &mut [i16], depth: u32) = sine, sine;
    fn quantise(c: &[i16], level: &mut [i16], scale: i32, add: i32, shift: u32) -> u32 =
        scalar::quantise, scalar::quantise;
    fn dequantise(level: &[i16], c: &mut [i16], scale: i32, shift: i32) = scalar::dequantise, scalar::dequantise;
}
