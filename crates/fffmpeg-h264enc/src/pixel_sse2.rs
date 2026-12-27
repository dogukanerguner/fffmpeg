//! SSE2 versions of the pixel kernels (x86-64, where SSE2 is always present).
//! Bit-exact with `pixel::scalar`; block sizes without a vector version fall back
//! to the reference.
use crate::frame::Plane;
use crate::pixel::scalar;
use crate::pixel_avx2;
use core::arch::x86_64::*;

#[inline(always)]
unsafe fn load4(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 4 readable bytes.
    unsafe { _mm_cvtsi32_si128((p as *const i32).read_unaligned()) }
}

#[inline(always)]
unsafe fn load8(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 8 readable bytes.
    unsafe { _mm_loadl_epi64(p as *const __m128i) }
}

#[inline(always)]
unsafe fn load16(p: *const u8) -> __m128i {
    // SAFETY: the caller guarantees 16 readable bytes.
    unsafe { _mm_loadu_si128(p as *const __m128i) }
}

/// Sum of the four 32-bit lanes.
#[inline(always)]
unsafe fn hsum32(v: __m128i) -> u32 {
    // SAFETY: register-only arithmetic.
    unsafe {
        let s = _mm_add_epi32(v, _mm_srli_si128::<8>(v));
        let s = _mm_add_epi32(s, _mm_srli_si128::<4>(s));
        _mm_cvtsi128_si32(s) as u32
    }
}

/// # Safety
/// As `scalar::avg2`.
#[inline(always)]
pub unsafe fn avg2(dst: *mut u8, ds: usize, a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) {
    // SAFETY: every load / store covers `w` samples of a row the caller vouches for.
    unsafe {
        match w {
            16 => {
                for y in 0..h {
                    let v = _mm_avg_epu8(load16(a.add(y * sa)), load16(b.add(y * sb)));
                    _mm_storeu_si128(dst.add(y * ds) as *mut __m128i, v);
                }
            }
            8 => {
                for y in 0..h {
                    let v = _mm_avg_epu8(load8(a.add(y * sa)), load8(b.add(y * sb)));
                    _mm_storel_epi64(dst.add(y * ds) as *mut __m128i, v);
                }
            }
            _ => scalar::avg2(dst, ds, a, sa, b, sb, w, h),
        }
    }
}

/// # Safety
/// As `scalar::sad`.
#[inline(always)]
pub unsafe fn sad(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: every load covers `w` samples of a row the caller vouches for.
    unsafe {
        let mut acc = _mm_setzero_si128();
        match w {
            16 => {
                for y in 0..h {
                    acc = _mm_add_epi64(acc, _mm_sad_epu8(load16(a.add(y * sa)), load16(b.add(y * sb))));
                }
            }
            8 => {
                for y in 0..h {
                    acc = _mm_add_epi64(acc, _mm_sad_epu8(load8(a.add(y * sa)), load8(b.add(y * sb))));
                }
            }
            4 => {
                for y in 0..h {
                    acc = _mm_add_epi64(acc, _mm_sad_epu8(load4(a.add(y * sa)), load4(b.add(y * sb))));
                }
            }
            _ => return scalar::sad(a, sa, b, sb, w, h),
        }
        (_mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128::<8>(acc))) as u32
    }
}

/// `W` (8 or 16) samples.
///
/// # Safety
/// `p` must be readable for `W` bytes.
#[inline(always)]
unsafe fn load<const W: usize>(p: *const u8) -> __m128i {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if W == 16 {
            load16(p)
        } else {
            load8(p)
        }
    }
}

/// The two sums that `_mm_sad_epu8` leaves in a register, added up.
#[inline(always)]
unsafe fn sum_sad(v: __m128i) -> u32 {
    // SAFETY: register-only arithmetic.
    unsafe { (_mm_cvtsi128_si32(v) + _mm_cvtsi128_si32(_mm_unpackhi_epi64(v, v))) as u32 }
}

/// # Safety
/// As `scalar::sad_n`.
#[inline(always)]
pub unsafe fn sad_n<const W: usize, const N: usize>(
    src: *const u8,
    ss: usize,
    p: [*const u8; N],
    ps: usize,
    h: usize,
) -> [u32; N] {
    // SAFETY: every load covers `W` samples of a row the caller vouches for.
    unsafe {
        let mut acc = [_mm_setzero_si128(); N];
        for y in 0..h {
            let s = load::<W>(src.add(y * ss));
            for i in 0..N {
                acc[i] = _mm_add_epi32(acc[i], _mm_sad_epu8(s, load::<W>(p[i].add(y * ps))));
            }
        }
        acc.map(|a| sum_sad(a))
    }
}

/// # Safety
/// As `scalar::sad_avg`.
#[inline(always)]
pub unsafe fn sad_avg<const W: usize>(
    src: *const u8,
    ss: usize,
    a: *const u8,
    b: *const u8,
    ps: usize,
    h: usize,
) -> u32 {
    // SAFETY: as in `sad_n`.
    unsafe {
        let mut acc = _mm_setzero_si128();
        for y in 0..h {
            let m = _mm_avg_epu8(load::<W>(a.add(y * ps)), load::<W>(b.add(y * ps)));
            acc = _mm_add_epi32(acc, _mm_sad_epu8(load::<W>(src.add(y * ss)), m));
        }
        sum_sad(acc)
    }
}

/// # Safety
/// As `scalar::satd_avg`, with `h` at most 16.
#[inline(always)]
pub unsafe fn satd_avg<const W: usize>(
    src: *const u8,
    ss: usize,
    a: *const u8,
    b: *const u8,
    ps: usize,
    h: usize,
) -> u32 {
    debug_assert!(h <= 16);
    let mut t = [0u8; 256];
    // SAFETY: same contract; `t` holds 16 rows of 16 samples.
    unsafe {
        avg2(t.as_mut_ptr(), 16, a, ps, b, ps, W, h);
        satd_base(src, ss, t.as_ptr(), 16, W, h)
    }
}

/// # Safety
/// As `scalar::ssd`.
#[inline(always)]
pub unsafe fn ssd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: every load covers `w` samples of a row the caller vouches for.
    unsafe {
        let z = _mm_setzero_si128();
        let mut acc = z;
        match w {
            16 => {
                for y in 0..h {
                    let (x, v) = (load16(a.add(y * sa)), load16(b.add(y * sb)));
                    let lo = _mm_sub_epi16(_mm_unpacklo_epi8(x, z), _mm_unpacklo_epi8(v, z));
                    let hi = _mm_sub_epi16(_mm_unpackhi_epi8(x, z), _mm_unpackhi_epi8(v, z));
                    acc = _mm_add_epi32(acc, _mm_add_epi32(_mm_madd_epi16(lo, lo), _mm_madd_epi16(hi, hi)));
                }
            }
            8 => {
                for y in 0..h {
                    let (x, v) = (load8(a.add(y * sa)), load8(b.add(y * sb)));
                    let lo = _mm_sub_epi16(_mm_unpacklo_epi8(x, z), _mm_unpacklo_epi8(v, z));
                    acc = _mm_add_epi32(acc, _mm_madd_epi16(lo, lo));
                }
            }
            _ => return scalar::ssd(a, sa, b, sb, w, h),
        }
        hsum32(acc)
    }
}

#[inline(always)]
unsafe fn abs16(v: __m128i) -> __m128i {
    // SAFETY: register-only arithmetic.
    unsafe { _mm_max_epi16(v, _mm_sub_epi16(_mm_setzero_si128(), v)) }
}

/// Sum of the absolute Hadamard coefficients of the two 4x4 blocks whose difference
/// rows are `d` (eight lanes = two blocks side by side), as four 32-bit lanes.
#[inline(always)]
unsafe fn hadamard_8x4(d: [__m128i; 4]) -> __m128i {
    // SAFETY: register-only arithmetic.
    unsafe {
        let (s01, d01, s23, d23) = (
            _mm_add_epi16(d[0], d[1]),
            _mm_sub_epi16(d[0], d[1]),
            _mm_add_epi16(d[2], d[3]),
            _mm_sub_epi16(d[2], d[3]),
        );
        let r = [_mm_add_epi16(s01, s23), _mm_sub_epi16(s01, s23), _mm_add_epi16(d01, d23), _mm_sub_epi16(d01, d23)];
        // Transpose each 4x4 so that vector `k` holds column `k` of both blocks.
        let (t0, t1) = (_mm_unpacklo_epi16(r[0], r[1]), _mm_unpackhi_epi16(r[0], r[1]));
        let (t2, t3) = (_mm_unpacklo_epi16(r[2], r[3]), _mm_unpackhi_epi16(r[2], r[3]));
        let (u0, u1) = (_mm_unpacklo_epi32(t0, t2), _mm_unpackhi_epi32(t0, t2));
        let (u2, u3) = (_mm_unpacklo_epi32(t1, t3), _mm_unpackhi_epi32(t1, t3));
        let (c0, c1) = (_mm_unpacklo_epi64(u0, u2), _mm_unpackhi_epi64(u0, u2));
        let (c2, c3) = (_mm_unpacklo_epi64(u1, u3), _mm_unpackhi_epi64(u1, u3));
        let (s01, d01, s23, d23) =
            (_mm_add_epi16(c0, c1), _mm_sub_epi16(c0, c1), _mm_add_epi16(c2, c3), _mm_sub_epi16(c2, c3));
        let sum = _mm_add_epi16(
            _mm_add_epi16(abs16(_mm_add_epi16(s01, s23)), abs16(_mm_sub_epi16(s01, s23))),
            _mm_add_epi16(abs16(_mm_add_epi16(d01, d23)), abs16(_mm_sub_epi16(d01, d23))),
        );
        // Each lane is at most 4 * 16 * 255, a positive 16-bit value.
        _mm_madd_epi16(sum, _mm_set1_epi16(1))
    }
}

/// # Safety
/// As `scalar::satd`.
#[inline(always)]
pub unsafe fn satd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    if w >= 8 && h >= 8 && pixel_avx2::available() {
        // SAFETY: AVX2 is there; same contract. (Blocks are 4, 8 or 16 samples wide and high.)
        unsafe { pixel_avx2::satd(a, sa, b, sb, w, h) }
    } else {
        // SAFETY: same contract.
        unsafe { satd_base(a, sa, b, sb, w, h) }
    }
}

/// # Safety
/// As `scalar::satd`.
#[inline(always)]
pub unsafe fn satd_base(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: every load covers samples of rows the caller vouches for. The sum of
    // the absolute coefficients of a block is even, so halving the total equals the
    // sum of the halved blocks.
    unsafe {
        let z = _mm_setzero_si128();
        if w.is_multiple_of(8) && h.is_multiple_of(4) {
            let mut acc = z;
            for y in (0..h).step_by(4) {
                for x in (0..w).step_by(8) {
                    let (pa, pb) = (a.add(y * sa + x), b.add(y * sb + x));
                    let row = |k: usize| {
                        _mm_sub_epi16(
                            _mm_unpacklo_epi8(load8(pa.add(k * sa)), z),
                            _mm_unpacklo_epi8(load8(pb.add(k * sb)), z),
                        )
                    };
                    acc = _mm_add_epi32(acc, hadamard_8x4([row(0), row(1), row(2), row(3)]));
                }
            }
            hsum32(acc) >> 1
        } else if w == 4 && h.is_multiple_of(4) {
            let mut acc = z;
            for y in (0..h).step_by(4) {
                let (pa, pb) = (a.add(y * sa), b.add(y * sb));
                // The upper four lanes are zero and add nothing.
                let row = |k: usize| {
                    _mm_sub_epi16(
                        _mm_unpacklo_epi8(load4(pa.add(k * sa)), z),
                        _mm_unpacklo_epi8(load4(pb.add(k * sb)), z),
                    )
                };
                acc = _mm_add_epi32(acc, hadamard_8x4([row(0), row(1), row(2), row(3)]));
            }
            hsum32(acc) >> 1
        } else {
            scalar::satd(a, sa, b, sb, w, h)
        }
    }
}

#[inline(always)]
unsafe fn hadamard8(d: [__m128i; 8]) -> [__m128i; 8] {
    // SAFETY: register-only arithmetic.
    unsafe {
        let a = [
            _mm_add_epi16(d[0], d[1]),
            _mm_sub_epi16(d[0], d[1]),
            _mm_add_epi16(d[2], d[3]),
            _mm_sub_epi16(d[2], d[3]),
            _mm_add_epi16(d[4], d[5]),
            _mm_sub_epi16(d[4], d[5]),
            _mm_add_epi16(d[6], d[7]),
            _mm_sub_epi16(d[6], d[7]),
        ];
        let b = [
            _mm_add_epi16(a[0], a[2]),
            _mm_add_epi16(a[1], a[3]),
            _mm_sub_epi16(a[0], a[2]),
            _mm_sub_epi16(a[1], a[3]),
            _mm_add_epi16(a[4], a[6]),
            _mm_add_epi16(a[5], a[7]),
            _mm_sub_epi16(a[4], a[6]),
            _mm_sub_epi16(a[5], a[7]),
        ];
        [
            _mm_add_epi16(b[0], b[4]),
            _mm_add_epi16(b[1], b[5]),
            _mm_add_epi16(b[2], b[6]),
            _mm_add_epi16(b[3], b[7]),
            _mm_sub_epi16(b[0], b[4]),
            _mm_sub_epi16(b[1], b[5]),
            _mm_sub_epi16(b[2], b[6]),
            _mm_sub_epi16(b[3], b[7]),
        ]
    }
}

/// `scalar::sa8d8` of two 8x8 blocks side by side, added up.
///
/// # Safety
/// Both blocks must be valid for 8 rows of 16 samples.
#[inline(always)]
pub unsafe fn sa8d_16x8(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
    // SAFETY: same contract; AVX2 is only used when it is there.
    unsafe {
        if pixel_avx2::available() {
            pixel_avx2::sa8d_16x8(a, sa, b, sb)
        } else {
            sa8d8(a, sa, b, sb) + sa8d8(a.add(8), sa, b.add(8), sb)
        }
    }
}

/// # Safety
/// As `scalar::sa8d8`.
#[inline(always)]
pub unsafe fn sa8d8(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
    // SAFETY: eight rows of eight samples are readable per the caller. Two transform
    // passes reach at most 64 * 255, which fits 16 signed bits.
    unsafe {
        let z = _mm_setzero_si128();
        let row = |k: usize| {
            _mm_sub_epi16(_mm_unpacklo_epi8(load8(a.add(k * sa)), z), _mm_unpacklo_epi8(load8(b.add(k * sb)), z))
        };
        let r = hadamard8([row(0), row(1), row(2), row(3), row(4), row(5), row(6), row(7)]);
        // Transpose.
        let mut t = [z; 8];
        for i in 0..4 {
            t[2 * i] = _mm_unpacklo_epi16(r[2 * i], r[2 * i + 1]);
            t[2 * i + 1] = _mm_unpackhi_epi16(r[2 * i], r[2 * i + 1]);
        }
        let mut u = [z; 8];
        for i in 0..2 {
            u[4 * i] = _mm_unpacklo_epi32(t[4 * i], t[4 * i + 2]);
            u[4 * i + 1] = _mm_unpackhi_epi32(t[4 * i], t[4 * i + 2]);
            u[4 * i + 2] = _mm_unpacklo_epi32(t[4 * i + 1], t[4 * i + 3]);
            u[4 * i + 3] = _mm_unpackhi_epi32(t[4 * i + 1], t[4 * i + 3]);
        }
        let mut c = [z; 8];
        for i in 0..4 {
            c[2 * i] = _mm_unpacklo_epi64(u[i], u[i + 4]);
            c[2 * i + 1] = _mm_unpackhi_epi64(u[i], u[i + 4]);
        }
        let o = hadamard8(c);
        let one = _mm_set1_epi16(1);
        let mut acc = z;
        for v in o {
            // |v| <= 16320, so the pairwise sums stay positive.
            acc = _mm_add_epi32(acc, _mm_madd_epi16(abs16(v), one));
        }
        (hsum32(acc) + 2) >> 2
    }
}

/// # Safety
/// As `scalar::var_sums`.
#[inline(always)]
pub unsafe fn var_sums(a: *const u8, sa: usize, w: usize, h: usize) -> (u32, u32) {
    // SAFETY: every load covers `w` samples of a row the caller vouches for.
    unsafe {
        let z = _mm_setzero_si128();
        let (mut s, mut ss) = (z, z);
        match w {
            16 => {
                for y in 0..h {
                    let x = load16(a.add(y * sa));
                    s = _mm_add_epi64(s, _mm_sad_epu8(x, z));
                    let (lo, hi) = (_mm_unpacklo_epi8(x, z), _mm_unpackhi_epi8(x, z));
                    ss = _mm_add_epi32(ss, _mm_add_epi32(_mm_madd_epi16(lo, lo), _mm_madd_epi16(hi, hi)));
                }
            }
            8 => {
                for y in 0..h {
                    let x = load8(a.add(y * sa));
                    s = _mm_add_epi64(s, _mm_sad_epu8(x, z));
                    let lo = _mm_unpacklo_epi8(x, z);
                    ss = _mm_add_epi32(ss, _mm_madd_epi16(lo, lo));
                }
            }
            _ => return scalar::var_sums(a, sa, w, h),
        }
        ((_mm_cvtsi128_si32(s) + _mm_cvtsi128_si32(_mm_srli_si128::<8>(s))) as u32, hsum32(ss))
    }
}

/// See `scalar::hpel_filter`.
pub fn hpel_filter(planes: &[Plane; 4], y0: isize, y1: isize) {
    hpel_filter_with(planes, y0, y1, pixel_avx2::available())
}

/// [`hpel_filter`], with AVX2 for the bulk of a row if `avx2` (which must be available).
pub(crate) fn hpel_filter_with(planes: &[Plane; 4], y0: isize, y1: isize, avx2: bool) {
    assert!(!avx2 || pixel_avx2::available());
    let p = &planes[0];
    let stride = p.stride as isize;
    let x0 = -(p.pad as isize - 3);
    let n = p.w + 2 * p.pad - 6;
    let mut mid = vec![0i16; n + 8];
    #[inline(always)]
    fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
        a - 5 * b + 20 * c + 20 * d - 5 * e + f
    }
    for y in y0..y1 {
        // SAFETY: as in the reference: rows `y - 2 ..= y + 3` and columns
        // `x0 - 2 .. x0 + n + 3` are inside the padded planes, and the vector loops
        // only run while a whole vector fits in those ranges (`mid` has `n + 5` valid
        // entries); the destination rows are owned by the caller.
        unsafe {
            let z = _mm_setzero_si128();
            let (c5, c20) = (_mm_set1_epi16(5), _mm_set1_epi16(20));
            // a + f - 5 (b + e) + 20 (c + d) on eight 16-bit lanes (fits 16 signed bits
            // for 8-bit inputs).
            let tap = |a: __m128i, b: __m128i, c: __m128i, d: __m128i, e: __m128i, f: __m128i| {
                let af = _mm_add_epi16(a, f);
                let be = _mm_mullo_epi16(_mm_add_epi16(b, e), c5);
                let cd = _mm_mullo_epi16(_mm_add_epi16(c, d), c20);
                _mm_add_epi16(_mm_sub_epi16(af, be), cd)
            };
            let src = p.at(x0, y) as *const u8;
            let dh = planes[1].at(x0, y);
            let dv = planes[2].at(x0, y);
            let dc = planes[3].at(x0, y);
            // ---- vertical pass into `mid`, entries `0 .. n + 5` for columns `-2 .. n + 3`
            let total = n + 5;
            let mut i = if avx2 { pixel_avx2::hpel_vertical(p, y, &mut mid) } else { 0 };
            while i + 16 <= total {
                let s = src.offset(i as isize - 2);
                let r = |k: isize| load16(s.offset(k * stride));
                let (a, b, c, d, e, f) = (r(-2), r(-1), r(0), r(1), r(2), r(3));
                let lo = tap(
                    _mm_unpacklo_epi8(a, z),
                    _mm_unpacklo_epi8(b, z),
                    _mm_unpacklo_epi8(c, z),
                    _mm_unpacklo_epi8(d, z),
                    _mm_unpacklo_epi8(e, z),
                    _mm_unpacklo_epi8(f, z),
                );
                let hi = tap(
                    _mm_unpackhi_epi8(a, z),
                    _mm_unpackhi_epi8(b, z),
                    _mm_unpackhi_epi8(c, z),
                    _mm_unpackhi_epi8(d, z),
                    _mm_unpackhi_epi8(e, z),
                    _mm_unpackhi_epi8(f, z),
                );
                _mm_storeu_si128(mid.as_mut_ptr().add(i) as *mut __m128i, lo);
                _mm_storeu_si128(mid.as_mut_ptr().add(i + 8) as *mut __m128i, hi);
                i += 16;
            }
            while i < total {
                let s = src.offset(i as isize - 2);
                mid[i] = tap6(
                    *s.offset(-2 * stride) as i32,
                    *s.offset(-stride) as i32,
                    *s as i32,
                    *s.offset(stride) as i32,
                    *s.offset(2 * stride) as i32,
                    *s.offset(3 * stride) as i32,
                ) as i16;
                i += 1;
            }
            // ---- horizontal, vertical and centre outputs
            let r16 = _mm_set1_epi16(16);
            let r512 = _mm_set1_epi32(512);
            let k1m5 = _mm_set_epi16(-5, 1, -5, 1, -5, 1, -5, 1);
            let k20 = _mm_set_epi16(0, 20, 0, 20, 0, 20, 0, 20);
            let mut x = if avx2 { pixel_avx2::hpel_outputs(planes, y, &mid) } else { 0 };
            while x + 16 <= n {
                let s = src.add(x);
                let r = |k: isize| load16(s.offset(k));
                let (a, b, c, d, e, f) = (r(-2), r(-1), r(0), r(1), r(2), r(3));
                let lo = tap(
                    _mm_unpacklo_epi8(a, z),
                    _mm_unpacklo_epi8(b, z),
                    _mm_unpacklo_epi8(c, z),
                    _mm_unpacklo_epi8(d, z),
                    _mm_unpacklo_epi8(e, z),
                    _mm_unpacklo_epi8(f, z),
                );
                let hi = tap(
                    _mm_unpackhi_epi8(a, z),
                    _mm_unpackhi_epi8(b, z),
                    _mm_unpackhi_epi8(c, z),
                    _mm_unpackhi_epi8(d, z),
                    _mm_unpackhi_epi8(e, z),
                    _mm_unpackhi_epi8(f, z),
                );
                let round5 = |v: __m128i| _mm_srai_epi16::<5>(_mm_add_epi16(v, r16));
                _mm_storeu_si128(dh.add(x) as *mut __m128i, _mm_packus_epi16(round5(lo), round5(hi)));
                let m = mid.as_ptr().add(x);
                let l = |k: usize| _mm_loadu_si128(m.add(k) as *const __m128i);
                _mm_storeu_si128(dv.add(x) as *mut __m128i, _mm_packus_epi16(round5(l(2)), round5(l(10))));
                let centre = |m: *const i16| {
                    let l = |k: usize| _mm_loadu_si128(m.add(k) as *const __m128i);
                    // The pair sums fit 16 signed bits; the weighted sum needs 32.
                    let af = _mm_add_epi16(l(0), l(5));
                    let be = _mm_add_epi16(l(1), l(4));
                    let cd = _mm_add_epi16(l(2), l(3));
                    let part = |afbe: __m128i, cd0: __m128i| {
                        let v = _mm_add_epi32(_mm_madd_epi16(afbe, k1m5), _mm_madd_epi16(cd0, k20));
                        _mm_srai_epi32::<10>(_mm_add_epi32(v, r512))
                    };
                    let lo = part(_mm_unpacklo_epi16(af, be), _mm_unpacklo_epi16(cd, z));
                    let hi = part(_mm_unpackhi_epi16(af, be), _mm_unpackhi_epi16(cd, z));
                    _mm_packs_epi32(lo, hi)
                };
                _mm_storeu_si128(dc.add(x) as *mut __m128i, _mm_packus_epi16(centre(m), centre(m.add(8))));
                x += 16;
            }
            while x < n {
                let s = src.add(x);
                let h = tap6(
                    *s.offset(-2) as i32,
                    *s.offset(-1) as i32,
                    *s as i32,
                    *s.offset(1) as i32,
                    *s.offset(2) as i32,
                    *s.offset(3) as i32,
                );
                *dh.add(x) = ((h + 16) >> 5).clamp(0, 255) as u8;
                *dv.add(x) = ((mid[x + 2] as i32 + 16) >> 5).clamp(0, 255) as u8;
                let c = tap6(
                    mid[x] as i32,
                    mid[x + 1] as i32,
                    mid[x + 2] as i32,
                    mid[x + 3] as i32,
                    mid[x + 4] as i32,
                    mid[x + 5] as i32,
                );
                *dc.add(x) = ((c + 512) >> 10).clamp(0, 255) as u8;
                x += 1;
            }
        }
    }
}

/// # Safety
/// As `scalar::sub_dct4`.
#[inline(always)]
pub unsafe fn sub_dct4(src: *const u8, ss: usize, pred: *const u8, ps: usize, out: *mut i16) {
    // SAFETY: four rows of four samples are read from each block and sixteen values
    // are written, as the caller guarantees; SSE2 is part of the x86-64 baseline.
    unsafe {
        let z = _mm_setzero_si128();
        let row = |y: usize| {
            let a = _mm_cvtsi32_si128((src.add(y * ss) as *const i32).read_unaligned());
            let b = _mm_cvtsi32_si128((pred.add(y * ps) as *const i32).read_unaligned());
            _mm_sub_epi16(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z))
        };
        // Four values per vector (low half); the high half is ignored.
        let fwd = |d: [__m128i; 4]| {
            let a0 = _mm_add_epi16(d[0], d[3]);
            let a1 = _mm_add_epi16(d[1], d[2]);
            let a2 = _mm_sub_epi16(d[1], d[2]);
            let a3 = _mm_sub_epi16(d[0], d[3]);
            [
                _mm_add_epi16(a0, a1),
                _mm_add_epi16(_mm_slli_epi16::<1>(a3), a2),
                _mm_sub_epi16(a0, a1),
                _mm_sub_epi16(a3, _mm_slli_epi16::<1>(a2)),
            ]
        };
        let transpose = |r: [__m128i; 4]| {
            let t0 = _mm_unpacklo_epi16(r[0], r[1]);
            let t1 = _mm_unpacklo_epi16(r[2], r[3]);
            let u0 = _mm_unpacklo_epi32(t0, t1);
            let u1 = _mm_unpackhi_epi32(t0, t1);
            [u0, _mm_unpackhi_epi64(u0, u0), u1, _mm_unpackhi_epi64(u1, u1)]
        };
        let v = fwd(transpose(fwd(transpose([row(0), row(1), row(2), row(3)]))));
        _mm_storeu_si128(out as *mut __m128i, _mm_unpacklo_epi64(v[0], v[1]));
        _mm_storeu_si128(out.add(8) as *mut __m128i, _mm_unpacklo_epi64(v[2], v[3]));
    }
}

/// As `scalar::quant16`.
#[inline(always)]
pub fn quant16(coef: &mut [i16; 16], mf: &[u16; 16], bias: u32, shift: u32) -> u32 {
    // SAFETY: both arrays hold sixteen values; SSE2 is part of the x86-64 baseline.
    unsafe {
        let (vb, vs, z) = (_mm_set1_epi32(bias as i32), _mm_cvtsi32_si128(shift as i32), _mm_setzero_si128());
        let vmax = _mm_set1_epi16(2047);
        let mut zeros = 0u32;
        for i in 0..2 {
            let p = coef.as_mut_ptr().add(8 * i) as *mut __m128i;
            let c = _mm_loadu_si128(p);
            let m = _mm_loadu_si128(mf.as_ptr().add(8 * i) as *const __m128i);
            let sign = _mm_srai_epi16::<15>(c);
            // |c| as an unsigned 16-bit value (32768 for -32768).
            let a = _mm_sub_epi16(_mm_xor_si128(c, sign), sign);
            let (pl, ph) = (_mm_mullo_epi16(a, m), _mm_mulhi_epu16(a, m));
            let lo = _mm_srl_epi32(_mm_add_epi32(_mm_unpacklo_epi16(pl, ph), vb), vs);
            let hi = _mm_srl_epi32(_mm_add_epi32(_mm_unpackhi_epi16(pl, ph), vb), vs);
            // The sums stay below 2^31 for every level that can survive the clamp
            // (|c| * mf + bias < 2^16 * 2^14), so the signed saturating pack clamps
            // what exceeds 16 bits to 32767 and the minimum finishes the job.
            let l = _mm_min_epi16(_mm_packs_epi32(lo, hi), vmax);
            _mm_storeu_si128(p, _mm_sub_epi16(_mm_xor_si128(l, sign), sign));
            zeros += (_mm_movemask_epi8(_mm_cmpeq_epi16(l, z)) as u32).count_ones() / 2;
        }
        16 - zeros
    }
}

/// # Safety
/// As `scalar::sub_dct4x4`.
#[inline(always)]
pub unsafe fn sub_dct4x4(src: *const u8, ss: usize, pred: *const u8, ps: usize, out: *mut i16) {
    // SAFETY: eight rows of eight samples are read from each block and 64 values are
    // written, as the caller guarantees; SSE2 is part of the x86-64 baseline.
    unsafe {
        let z = _mm_setzero_si128();
        let fwd = |d: [__m128i; 4]| {
            let a0 = _mm_add_epi16(d[0], d[3]);
            let a1 = _mm_add_epi16(d[1], d[2]);
            let a2 = _mm_sub_epi16(d[1], d[2]);
            let a3 = _mm_sub_epi16(d[0], d[3]);
            [
                _mm_add_epi16(a0, a1),
                _mm_add_epi16(_mm_slli_epi16::<1>(a3), a2),
                _mm_sub_epi16(a0, a1),
                _mm_sub_epi16(a3, _mm_slli_epi16::<1>(a2)),
            ]
        };
        // Transposes the 4x4 matrices in the low and in the high halves.
        let transpose = |r: [__m128i; 4]| {
            let (l0, l1) = (_mm_unpacklo_epi16(r[0], r[1]), _mm_unpacklo_epi16(r[2], r[3]));
            let (h0, h1) = (_mm_unpackhi_epi16(r[0], r[1]), _mm_unpackhi_epi16(r[2], r[3]));
            let (l01, l23) = (_mm_unpacklo_epi32(l0, l1), _mm_unpackhi_epi32(l0, l1));
            let (h01, h23) = (_mm_unpacklo_epi32(h0, h1), _mm_unpackhi_epi32(h0, h1));
            [
                _mm_unpacklo_epi64(l01, h01),
                _mm_unpackhi_epi64(l01, h01),
                _mm_unpacklo_epi64(l23, h23),
                _mm_unpackhi_epi64(l23, h23),
            ]
        };
        for half in 0..2 {
            let row = |y: usize| {
                let y = 4 * half + y;
                let (a, b) = (load8(src.add(y * ss)), load8(pred.add(y * ps)));
                _mm_sub_epi16(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z))
            };
            let v = fwd(transpose(fwd(transpose([row(0), row(1), row(2), row(3)]))));
            let o = out.add(32 * half) as *mut __m128i;
            _mm_storeu_si128(o, _mm_unpacklo_epi64(v[0], v[1]));
            _mm_storeu_si128(o.add(1), _mm_unpacklo_epi64(v[2], v[3]));
            _mm_storeu_si128(o.add(2), _mm_unpackhi_epi64(v[0], v[1]));
            _mm_storeu_si128(o.add(3), _mm_unpackhi_epi64(v[2], v[3]));
        }
    }
}

/// `scalar::halve_rows` for `n` output samples.
///
/// # Safety
/// `n` is a multiple of 16; `dst` is writable for `n` samples, `a` and `b` readable
/// for `2 n`.
#[inline(always)]
pub unsafe fn halve_rows(dst: *mut u8, a: *const u8, b: *const u8, n: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let (low, two) = (_mm_set1_epi16(0xff), _mm_set1_epi16(2));
        for x in (0..n).step_by(16) {
            let part = |x: usize| {
                let pair = |v: __m128i| _mm_add_epi16(_mm_and_si128(v, low), _mm_srli_epi16::<8>(v));
                let s = _mm_add_epi16(pair(load16(a.add(x))), pair(load16(b.add(x))));
                _mm_srli_epi16::<2>(_mm_add_epi16(s, two))
            };
            _mm_storeu_si128(dst.add(x) as *mut __m128i, _mm_packus_epi16(part(2 * x), part(2 * x + 16)));
        }
    }
}

/// `scalar::bilinear_rows` for `n` output samples.
///
/// # Safety
/// `n` is a multiple of 16; the outputs are writable for `n` samples, `a` and `b`
/// readable for `n + 1`.
#[inline(always)]
pub unsafe fn bilinear_rows(dh: *mut u8, dv: *mut u8, dc: *mut u8, a: *const u8, b: *const u8, n: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let (z, two) = (_mm_setzero_si128(), _mm_set1_epi16(2));
        for x in (0..n).step_by(16) {
            let (p, q) = (load16(a.add(x)), load16(a.add(x + 1)));
            let (r, t) = (load16(b.add(x)), load16(b.add(x + 1)));
            _mm_storeu_si128(dh.add(x) as *mut __m128i, _mm_avg_epu8(p, q));
            _mm_storeu_si128(dv.add(x) as *mut __m128i, _mm_avg_epu8(p, r));
            let sum = |p: __m128i, q: __m128i, r: __m128i, t: __m128i| {
                let s = _mm_add_epi16(_mm_add_epi16(p, q), _mm_add_epi16(r, t));
                _mm_srli_epi16::<2>(_mm_add_epi16(s, two))
            };
            let lo = |v| _mm_unpacklo_epi8(v, z);
            let hi = |v| _mm_unpackhi_epi8(v, z);
            let (l, h) = (sum(lo(p), lo(q), lo(r), lo(t)), sum(hi(p), hi(q), hi(r), hi(t)));
            _mm_storeu_si128(dc.add(x) as *mut __m128i, _mm_packus_epi16(l, h));
        }
    }
}

/// See `pixel::nonzero16`.
#[inline(always)]
pub fn nonzero16(v: &[i16; 16]) -> u32 {
    // SAFETY: the array holds two vectors; SSE2 is part of the x86-64 baseline.
    unsafe {
        let p = v.as_ptr() as *const __m128i;
        // Saturation keeps what is not zero from becoming zero.
        let b = _mm_packs_epi16(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
        !_mm_movemask_epi8(_mm_cmpeq_epi8(b, _mm_setzero_si128())) as u32 & 0xffff
    }
}

/// # Safety
/// As `pixel::sad_quads`.
#[inline(always)]
pub unsafe fn sad_quads(a: *const u8, sa: usize, b: *const u8, sb: usize) -> [u32; 4] {
    // SAFETY: every load covers a row the caller vouches for.
    unsafe {
        let mut out = [0; 4];
        for half in 0..2 {
            let mut acc = _mm_setzero_si128();
            for y in 8 * half..8 * half + 8 {
                acc = _mm_add_epi32(acc, _mm_sad_epu8(load16(a.add(y * sa)), load16(b.add(y * sb))));
            }
            out[2 * half] = _mm_cvtsi128_si32(acc) as u32;
            out[2 * half + 1] = _mm_cvtsi128_si32(_mm_unpackhi_epi64(acc, acc)) as u32;
        }
        out
    }
}
