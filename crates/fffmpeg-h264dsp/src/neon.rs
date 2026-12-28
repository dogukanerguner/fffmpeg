//! NEON kernels (aarch64). Bit-exact with [`crate::scalar`] on the domains
//! documented on [`crate::Dsp`]; the test-suite checks every entry against
//! the reference.

use crate::{BiweightFn, ChromaFn, QpelFn, WeightFn};
use core::arch::aarch64::*;
use core::arch::asm;

// ---------------------------------------------------------------------------
// Pinned instructions
// ---------------------------------------------------------------------------
//
// LLVM treats most NEON intrinsics as generic vector IR and re-selects
// instructions afterwards. For these kernels that regularly loses: widening
// multiply-accumulate chains are reassociated into longer sequences,
// `umull2` becomes a lane move plus `umull`, and 64-bit vectors that live
// across loop iterations are parked in general-purpose registers (costing
// `fmov` transfers in both directions). The helpers below wrap single
// instructions in `asm!` so that the hot paths are emitted exactly as
// written. Everything is typed as a 128-bit vector, which also keeps values
// in the SIMD register file.

macro_rules! pin2 {
    ($(#[$m:meta])* $name:ident($ta:ty, $tb:ty) -> $to:ty, $tmpl:literal) => {
        $(#[$m])*
        #[inline(always)]
        unsafe fn $name(a: $ta, b: $tb) -> $to {
            let o: $to;
            asm!(
                $tmpl,
                a = in(vreg) a,
                b = in(vreg) b,
                o = lateout(vreg) o,
                options(pure, nomem, nostack, preserves_flags),
            );
            o
        }
    };
}

macro_rules! pin_acc {
    ($(#[$m:meta])* $name:ident($tacc:ty, $ta:ty, $tb:ty), $tmpl:literal) => {
        $(#[$m])*
        #[inline(always)]
        unsafe fn $name(acc: $tacc, a: $ta, b: $tb) -> $tacc {
            let o: $tacc;
            asm!(
                $tmpl,
                a = in(vreg) a,
                b = in(vreg) b,
                o = inout(vreg) acc => o,
                options(pure, nomem, nostack, preserves_flags),
            );
            o
        }
    };
}

pin2!(
    /// Widening add of the low halves.
    p_uaddl(uint8x16_t, uint8x16_t) -> uint16x8_t,
    "uaddl {o:v}.8h, {a:v}.8b, {b:v}.8b"
);
pin2!(
    /// Widening add of the high halves.
    p_uaddl2(uint8x16_t, uint8x16_t) -> uint16x8_t,
    "uaddl2 {o:v}.8h, {a:v}.16b, {b:v}.16b"
);
pin2!(
    /// Widening multiply of the low halves.
    p_umull(uint8x16_t, uint8x16_t) -> uint16x8_t,
    "umull {o:v}.8h, {a:v}.8b, {b:v}.8b"
);
pin2!(
    /// Widening multiply of the high halves.
    p_umull2(uint8x16_t, uint8x16_t) -> uint16x8_t,
    "umull2 {o:v}.8h, {a:v}.16b, {b:v}.16b"
);
pin_acc!(
    /// `acc + a * b` (low halves, widening).
    p_umlal(uint16x8_t, uint8x16_t, uint8x16_t),
    "umlal {o:v}.8h, {a:v}.8b, {b:v}.8b"
);
pin_acc!(
    /// `acc + a * b` (high halves, widening).
    p_umlal2(uint16x8_t, uint8x16_t, uint8x16_t),
    "umlal2 {o:v}.8h, {a:v}.16b, {b:v}.16b"
);
pin_acc!(
    /// `acc - a * b` (low halves, widening).
    p_umlsl(uint16x8_t, uint8x16_t, uint8x16_t),
    "umlsl {o:v}.8h, {a:v}.8b, {b:v}.8b"
);
pin_acc!(
    /// `acc - a * b` (high halves, widening).
    p_umlsl2(uint16x8_t, uint8x16_t, uint8x16_t),
    "umlsl2 {o:v}.8h, {a:v}.16b, {b:v}.16b"
);
pin_acc!(
    /// `acc + a * b` in 16 bits.
    p_mla(uint16x8_t, uint16x8_t, uint16x8_t),
    "mla {o:v}.8h, {a:v}.8h, {b:v}.8h"
);
pin_acc!(
    /// `acc - a * b` in 16 bits.
    p_mls(uint16x8_t, uint16x8_t, uint16x8_t),
    "mls {o:v}.8h, {a:v}.8h, {b:v}.8h"
);

/// Loads 8 bytes at `p + OFF` into the low half (upper half zero).
#[inline(always)]
unsafe fn p_ld8<const OFF: i32>(p: *const u8) -> uint8x16_t {
    let o: uint8x16_t;
    asm!(
        "ldur {o:d}, [{p}, #{off}]",
        p = in(reg) p,
        off = const OFF,
        o = lateout(vreg) o,
        options(pure, readonly, nostack, preserves_flags),
    );
    o
}

/// Loads 4 bytes into the lowest lanes (rest zero).
#[inline(always)]
unsafe fn p_ld4(p: *const u8) -> uint8x16_t {
    let o: uint8x16_t;
    asm!(
        "ldr {o:s}, [{p}]",
        p = in(reg) p,
        o = lateout(vreg) o,
        options(pure, readonly, nostack, preserves_flags),
    );
    o
}

/// Loads 2 bytes into the lowest lanes (rest zero).
#[inline(always)]
unsafe fn p_ld2(p: *const u8) -> uint8x16_t {
    let o: uint8x16_t;
    asm!(
        "ldr {o:h}, [{p}]",
        p = in(reg) p,
        o = lateout(vreg) o,
        options(pure, readonly, nostack, preserves_flags),
    );
    o
}

/// `clip_u8((a + (1 << (N - 1))) >> N)` into the low half (upper half zero).
#[inline(always)]
unsafe fn p_sqrshrun<const N: i32>(a: int16x8_t) -> uint8x16_t {
    let o: uint8x16_t;
    asm!(
        "sqrshrun {o:v}.8b, {a:v}.8h, #{n}",
        a = in(vreg) a,
        n = const N,
        o = lateout(vreg) o,
        options(pure, nomem, nostack, preserves_flags),
    );
    o
}

/// `(a + (1 << (N - 1))) >> N` truncated to 8 bits, into the low half.
#[inline(always)]
unsafe fn p_rshrn<const N: i32>(a: uint16x8_t) -> uint8x16_t {
    let o: uint8x16_t;
    asm!(
        "rshrn {o:v}.8b, {a:v}.8h, #{n}",
        a = in(vreg) a,
        n = const N,
        o = lateout(vreg) o,
        options(pure, nomem, nostack, preserves_flags),
    );
    o
}

/// Loads `W` (8, 4 or 2) bytes into the lowest lanes.
#[inline(always)]
unsafe fn ldw<const W: usize>(p: *const u8) -> uint8x16_t {
    match W {
        8 => p_ld8::<0>(p),
        4 => p_ld4(p),
        _ => p_ld2(p),
    }
}

/// Stores the lowest `W` (8, 4 or 2) bytes.
#[inline(always)]
unsafe fn stw<const W: usize>(p: *mut u8, v: uint8x16_t) {
    match W {
        8 => vst1_u8(p, vget_low_u8(v)),
        4 => vst1q_lane_u32::<0>(p as *mut u32, vreinterpretq_u32_u8(v)),
        _ => vst1q_lane_u16::<0>(p as *mut u16, vreinterpretq_u16_u8(v)),
    }
}

/// Runs `$row` `$h` times. Heights among 2, 4, 8, 16 that lie within
/// `$range` (an inclusive `(lo, hi)` pair, constant per instantiation) are
/// expanded as straight-line code: for kernels this small the loop counter,
/// branch and pointer bookkeeping are a measurable share of the work. Other
/// heights, and all heights when the range is empty, use a plain loop.
macro_rules! unrolled {
    (@4 $row:block) => {
        $row
        $row
        $row
        $row
    };
    ($h:expr, $range:expr, $row:block) => {{
        let (lo, hi): (i32, i32) = $range;
        match $h {
            2 if lo <= 2 && 2 <= hi => {
                $row
                $row
            }
            4 if lo <= 4 && 4 <= hi => {
                unrolled!(@4 $row);
            }
            8 if lo <= 8 && 8 <= hi => {
                unrolled!(@4 $row);
                unrolled!(@4 $row);
            }
            16 if lo <= 16 && 16 <= hi => {
                unrolled!(@4 $row);
                unrolled!(@4 $row);
                unrolled!(@4 $row);
                unrolled!(@4 $row);
            }
            n => {
                for _ in 0..n {
                    $row
                }
            }
        }
    }};
}

/// Block heights worth unrolling for a `W`-wide weighting kernel (luma and
/// chroma partitions of that width).
#[inline(always)]
const fn weight_heights(w: usize) -> (i32, i32) {
    match w {
        16 => (8, 16),
        8 => (4, 16),
        4 => (2, 8),
        _ => (2, 4),
    }
}

/// Block heights worth unrolling for a `W`-wide chroma MC kernel (4:2:0).
#[inline(always)]
const fn chroma_heights(w: usize) -> (i32, i32) {
    match w {
        8 => (4, 8),
        4 => (2, 8),
        _ => (2, 4),
    }
}

/// Disables unrolling (rarely used paths).
const NO_UNROLL: (i32, i32) = (1, 0);

// ---------------------------------------------------------------------------
// Inverse transforms
// ---------------------------------------------------------------------------

/// One 4-point pass on four 4-lane vectors packed in two registers:
/// `p = [d0 | d1]`, `q = [d2 | d3]`; returns `([f0 | f1], [f3 | f2])`.
#[inline(always)]
unsafe fn idct4_pass(p: int16x8_t, q: int16x8_t) -> (int16x8_t, int16x8_t) {
    let s = vaddq_s16(p, q); // low half: e0 = d0 + d2
    let d = vsubq_s16(p, q); // low half: e1 = d0 - d2
    let t = vsubq_s16(vshrq_n_s16::<1>(p), q); // high half: e2 = (d1 >> 1) - d3
    let u = vsraq_n_s16::<1>(p, q); // high half: e3 = d1 + (d3 >> 1)
    let v = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s16(s), vreinterpretq_s64_s16(d))); // [e0 | e1]
    let w = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s16(u), vreinterpretq_s64_s16(t))); // [e3 | e2]
    (vaddq_s16(v, w), vsubq_s16(v, w))
}

/// Transposes the 4x4 matrix whose rows are `a = [r0 | r1]`, `b = [r2 | r3]`
/// into `([c0 | c1], [c2 | c3])`.
#[inline(always)]
unsafe fn transpose4_s16(a: int16x8_t, b: int16x8_t) -> (int16x8_t, int16x8_t) {
    let z1 = vzip1q_s16(a, b); // r0[0] r2[0] r0[1] r2[1] ...
    let z2 = vzip2q_s16(a, b); // r1[0] r3[0] r1[1] r3[1] ...
    (vzip1q_s16(z1, z2), vzip2q_s16(z1, z2))
}

#[inline(always)]
unsafe fn idct4_add_impl<const TR: bool>(dst: *mut u8, stride: isize, block: *mut i16) {
    let a = vld1q_s16(block);
    let b = vld1q_s16(block.add(8));
    let z = vdupq_n_s16(0);
    vst1q_s16(block, z);
    vst1q_s16(block.add(8), z);
    // The row transform works on vectors holding one column each.
    let (p, q) = if TR { (a, b) } else { transpose4_s16(a, b) };
    let (f01, f32) = idct4_pass(p, q);
    let (p, q) = transpose4_s16(f01, vextq_s16::<4>(f32, f32));
    let (g01, g32) = idct4_pass(p, q);
    let d1 = dst.offset(stride);
    let d2 = d1.offset(stride);
    let d3 = d2.offset(stride);
    let p01 = vld1_lane_u32::<1>(d1 as *const u32, vld1_dup_u32(dst as *const u32));
    let p32 = vld1_lane_u32::<1>(d2 as *const u32, vld1_dup_u32(d3 as *const u32));
    let o01 = vqmovun_s16(vrsraq_n_s16::<6>(vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(p01))), g01));
    let o32 = vqmovun_s16(vrsraq_n_s16::<6>(vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(p32))), g32));
    let o01 = vreinterpret_u32_u8(o01);
    let o32 = vreinterpret_u32_u8(o32);
    vst1_lane_u32::<0>(dst as *mut u32, o01);
    vst1_lane_u32::<1>(d1 as *mut u32, o01);
    vst1_lane_u32::<0>(d3 as *mut u32, o32);
    vst1_lane_u32::<1>(d2 as *mut u32, o32);
}

/// See [`crate::Dsp::idct4_add`].
#[target_feature(enable = "neon")]
pub unsafe fn idct4_add(dst: *mut u8, stride: isize, block: *mut i16) {
    idct4_add_impl::<false>(dst, stride, block)
}

/// See [`crate::Dsp::idct4_add_tr`].
#[target_feature(enable = "neon")]
pub unsafe fn idct4_add_tr(dst: *mut u8, stride: isize, block: *mut i16) {
    idct4_add_impl::<true>(dst, stride, block)
}

/// Splits a DC value into saturating add / subtract operands.
#[inline(always)]
fn dc_split(block0: i16) -> (u8, u8) {
    let dc = (block0 as i32 + 32) >> 6;
    (dc.clamp(0, 255) as u8, (-dc).clamp(0, 255) as u8)
}

/// See [`crate::Dsp::idct4_dc_add`].
#[target_feature(enable = "neon")]
pub unsafe fn idct4_dc_add(dst: *mut u8, stride: isize, block: *mut i16) {
    let (pos, neg) = dc_split(*block);
    *block = 0;
    let d1 = dst.offset(stride);
    let d2 = d1.offset(stride);
    let d3 = d2.offset(stride);
    let mut v = vld1q_dup_u32(dst as *const u32);
    v = vld1q_lane_u32::<1>(d1 as *const u32, v);
    v = vld1q_lane_u32::<2>(d2 as *const u32, v);
    v = vld1q_lane_u32::<3>(d3 as *const u32, v);
    let o = vqsubq_u8(vqaddq_u8(vreinterpretq_u8_u32(v), vdupq_n_u8(pos)), vdupq_n_u8(neg));
    let o = vreinterpretq_u32_u8(o);
    vst1q_lane_u32::<0>(dst as *mut u32, o);
    vst1q_lane_u32::<1>(d1 as *mut u32, o);
    vst1q_lane_u32::<2>(d2 as *mut u32, o);
    vst1q_lane_u32::<3>(d3 as *mut u32, o);
}

#[inline(always)]
unsafe fn idct8_1d(d: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let e0 = vaddq_s16(d[0], d[4]);
    let e2 = vsubq_s16(d[0], d[4]);
    let e4 = vsubq_s16(vshrq_n_s16::<1>(d[2]), d[6]);
    let e6 = vaddq_s16(d[2], vshrq_n_s16::<1>(d[6]));
    // e1 = d5 - d3 - (d7 + (d7 >> 1))
    let e1 = vsubq_s16(vsubq_s16(d[5], d[3]), vsraq_n_s16::<1>(d[7], d[7]));
    // e3 = d1 + d7 - (d3 + (d3 >> 1))
    let e3 = vsubq_s16(vaddq_s16(d[1], d[7]), vsraq_n_s16::<1>(d[3], d[3]));
    // e5 = d7 - d1 + (d5 + (d5 >> 1))
    let e5 = vaddq_s16(vsubq_s16(d[7], d[1]), vsraq_n_s16::<1>(d[5], d[5]));
    // e7 = d3 + d5 + (d1 + (d1 >> 1))
    let e7 = vaddq_s16(vaddq_s16(d[3], d[5]), vsraq_n_s16::<1>(d[1], d[1]));
    let f0 = vaddq_s16(e0, e6);
    let f6 = vsubq_s16(e0, e6);
    let f2 = vaddq_s16(e2, e4);
    let f4 = vsubq_s16(e2, e4);
    let f1 = vsraq_n_s16::<2>(e1, e7);
    let f3 = vsraq_n_s16::<2>(e3, e5);
    let f5 = vsubq_s16(vshrq_n_s16::<2>(e3), e5);
    let f7 = vsubq_s16(e7, vshrq_n_s16::<2>(e1));
    [
        vaddq_s16(f0, f7),
        vaddq_s16(f2, f5),
        vaddq_s16(f4, f3),
        vaddq_s16(f6, f1),
        vsubq_s16(f6, f1),
        vsubq_s16(f4, f3),
        vsubq_s16(f2, f5),
        vsubq_s16(f0, f7),
    ]
}

#[inline(always)]
unsafe fn transpose8_s16(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let t0 = vreinterpretq_s32_s16(vtrn1q_s16(r[0], r[1]));
    let t1 = vreinterpretq_s32_s16(vtrn2q_s16(r[0], r[1]));
    let t2 = vreinterpretq_s32_s16(vtrn1q_s16(r[2], r[3]));
    let t3 = vreinterpretq_s32_s16(vtrn2q_s16(r[2], r[3]));
    let t4 = vreinterpretq_s32_s16(vtrn1q_s16(r[4], r[5]));
    let t5 = vreinterpretq_s32_s16(vtrn2q_s16(r[4], r[5]));
    let t6 = vreinterpretq_s32_s16(vtrn1q_s16(r[6], r[7]));
    let t7 = vreinterpretq_s32_s16(vtrn2q_s16(r[6], r[7]));
    let u0 = vreinterpretq_s64_s32(vtrn1q_s32(t0, t2));
    let u2 = vreinterpretq_s64_s32(vtrn2q_s32(t0, t2));
    let u1 = vreinterpretq_s64_s32(vtrn1q_s32(t1, t3));
    let u3 = vreinterpretq_s64_s32(vtrn2q_s32(t1, t3));
    let u4 = vreinterpretq_s64_s32(vtrn1q_s32(t4, t6));
    let u6 = vreinterpretq_s64_s32(vtrn2q_s32(t4, t6));
    let u5 = vreinterpretq_s64_s32(vtrn1q_s32(t5, t7));
    let u7 = vreinterpretq_s64_s32(vtrn2q_s32(t5, t7));
    [
        vreinterpretq_s16_s64(vtrn1q_s64(u0, u4)),
        vreinterpretq_s16_s64(vtrn1q_s64(u1, u5)),
        vreinterpretq_s16_s64(vtrn1q_s64(u2, u6)),
        vreinterpretq_s16_s64(vtrn1q_s64(u3, u7)),
        vreinterpretq_s16_s64(vtrn2q_s64(u0, u4)),
        vreinterpretq_s16_s64(vtrn2q_s64(u1, u5)),
        vreinterpretq_s16_s64(vtrn2q_s64(u2, u6)),
        vreinterpretq_s16_s64(vtrn2q_s64(u3, u7)),
    ]
}

#[inline(always)]
unsafe fn idct8_add_impl<const TR: bool>(dst: *mut u8, stride: isize, block: *mut i16) {
    let mut r = [vdupq_n_s16(0); 8];
    let z = vdupq_n_s16(0);
    for (i, v) in r.iter_mut().enumerate() {
        *v = vld1q_s16(block.add(i * 8));
        vst1q_s16(block.add(i * 8), z);
    }
    let cols = if TR { r } else { transpose8_s16(r) };
    let f = idct8_1d(cols);
    let g = idct8_1d(transpose8_s16(f));
    let mut d = dst;
    for v in g {
        let p = vmovl_u8(vld1_u8(d));
        let s = vrsraq_n_s16::<6>(vreinterpretq_s16_u16(p), v);
        vst1_u8(d, vqmovun_s16(s));
        d = d.offset(stride);
    }
}

/// See [`crate::Dsp::idct8_add`].
#[target_feature(enable = "neon")]
pub unsafe fn idct8_add(dst: *mut u8, stride: isize, block: *mut i16) {
    idct8_add_impl::<false>(dst, stride, block)
}

/// See [`crate::Dsp::idct8_add_tr`].
#[target_feature(enable = "neon")]
pub unsafe fn idct8_add_tr(dst: *mut u8, stride: isize, block: *mut i16) {
    idct8_add_impl::<true>(dst, stride, block)
}

/// See [`crate::Dsp::idct8_dc_add`].
#[target_feature(enable = "neon")]
pub unsafe fn idct8_dc_add(dst: *mut u8, stride: isize, block: *mut i16) {
    let (pos, neg) = dc_split(*block);
    *block = 0;
    let vp = vdupq_n_u8(pos);
    let vn = vdupq_n_u8(neg);
    let mut d = dst;
    for _ in 0..4 {
        let d1 = d.offset(stride);
        let v = vcombine_u8(vld1_u8(d), vld1_u8(d1));
        let o = vqsubq_u8(vqaddq_u8(v, vp), vn);
        vst1_u8(d, vget_low_u8(o));
        vst1_u8(d1, vget_high_u8(o));
        d = d1.offset(stride);
    }
}

// ---------------------------------------------------------------------------
// Luma quarter-sample MC
// ---------------------------------------------------------------------------

/// 6-tap filter (1, -5, 20, 20, -5, 1) on the low 8 pixels of six vectors,
/// unrounded, as wrapping 16-bit (range -2550..=10710): five instructions.
#[inline(always)]
unsafe fn tap6_lo(p: [uint8x16_t; 6]) -> int16x8_t {
    let r = p_uaddl(p[0], p[5]);
    let r = p_mla(r, p_uaddl(p[2], p[3]), vdupq_n_u16(20));
    let r = p_mls(r, p_uaddl(p[1], p[4]), vdupq_n_u16(5));
    vreinterpretq_s16_u16(r)
}

/// [`tap6_lo`] for the high 8 pixels.
#[inline(always)]
unsafe fn tap6_hi(p: [uint8x16_t; 6]) -> int16x8_t {
    let r = p_uaddl2(p[0], p[5]);
    let r = p_mla(r, p_uaddl2(p[2], p[3]), vdupq_n_u16(20));
    let r = p_mls(r, p_uaddl2(p[1], p[4]), vdupq_n_u16(5));
    vreinterpretq_s16_u16(r)
}

/// Intermediates of a 16-pixel row: low and high halves.
#[derive(Clone, Copy)]
struct Im16(int16x8_t, int16x8_t);

/// Second 6-tap pass over 16-bit intermediates `t`, returning
/// `floor((t0 - 5 t1 + 20 t2 + 20 t3 - 5 t4 + t5) / 16)`.
///
/// With a = t0 + t5, b = t1 + t4, c = t2 + t3 (each within i16 for
/// intermediates produced by [`tap6_lo`]):
/// `((a - b) >> 2 + (c - b)) >> 2 + c == floor((a - 5b + 20c) / 16)`
/// exactly, because nested floor divisions by powers of two compose. The
/// middle sum can exceed 16 bits, so it uses a halving add. The caller
/// finishes with a rounding shift by 6, giving `(sum + 512) >> 10`.
#[inline(always)]
unsafe fn tap6_s16(t: [int16x8_t; 6]) -> int16x8_t {
    let a = vaddq_s16(t[0], t[5]);
    let b = vaddq_s16(t[1], t[4]);
    let c = vaddq_s16(t[2], t[3]);
    let s1 = vshrq_n_s16::<2>(vsubq_s16(a, b));
    let s2 = vhaddq_s16(s1, vsubq_s16(c, b));
    vsraq_n_s16::<1>(c, s2)
}

/// Width-specific building blocks of the interpolation kernels. Pixel rows
/// are always carried in 128-bit vectors (low lanes valid for 8 and 4).
trait Blk {
    /// One row of unrounded 6-tap intermediates.
    type Im: Copy;
    unsafe fn load(p: *const u8) -> uint8x16_t;
    unsafe fn store(p: *mut u8, v: uint8x16_t);
    /// Horizontal 6-tap for the row starting at `s` (reads `s - 2 .. s + W + 3`).
    /// Also returns the pixel rows starting at `s` and at `s + 1`.
    unsafe fn h6(s: *const u8) -> (Self::Im, uint8x16_t, uint8x16_t);
    /// 6-tap across six rows.
    unsafe fn v6(r: [uint8x16_t; 6]) -> Self::Im;
    /// `clip((t + 16) >> 5)`.
    unsafe fn rnd5(t: Self::Im) -> uint8x16_t;
    /// Centre sample from six rows of intermediates: `clip((sum + 512) >> 10)`.
    unsafe fn c6(t: [Self::Im; 6]) -> uint8x16_t;
}

struct W16;
struct W8;
struct W4;

impl Blk for W16 {
    type Im = Im16;
    #[inline(always)]
    unsafe fn load(p: *const u8) -> uint8x16_t {
        vld1q_u8(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: uint8x16_t) {
        vst1q_u8(p, v)
    }
    #[inline(always)]
    unsafe fn h6(s: *const u8) -> (Im16, uint8x16_t, uint8x16_t) {
        let p = [
            vld1q_u8(s.sub(2)),
            vld1q_u8(s.sub(1)),
            vld1q_u8(s),
            vld1q_u8(s.add(1)),
            vld1q_u8(s.add(2)),
            vld1q_u8(s.add(3)),
        ];
        (Im16(tap6_lo(p), tap6_hi(p)), p[2], p[3])
    }
    #[inline(always)]
    unsafe fn v6(r: [uint8x16_t; 6]) -> Im16 {
        Im16(tap6_lo(r), tap6_hi(r))
    }
    #[inline(always)]
    unsafe fn rnd5(t: Im16) -> uint8x16_t {
        vqrshrun_high_n_s16::<5>(vqrshrun_n_s16::<5>(t.0), t.1)
    }
    #[inline(always)]
    unsafe fn c6(t: [Im16; 6]) -> uint8x16_t {
        let lo = tap6_s16([t[0].0, t[1].0, t[2].0, t[3].0, t[4].0, t[5].0]);
        let hi = tap6_s16([t[0].1, t[1].1, t[2].1, t[3].1, t[4].1, t[5].1]);
        vqrshrun_high_n_s16::<6>(vqrshrun_n_s16::<6>(lo), hi)
    }
}

impl Blk for W8 {
    type Im = int16x8_t;
    #[inline(always)]
    unsafe fn load(p: *const u8) -> uint8x16_t {
        p_ld8::<0>(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: uint8x16_t) {
        vst1_u8(p, vget_low_u8(v))
    }
    #[inline(always)]
    unsafe fn h6(s: *const u8) -> (int16x8_t, uint8x16_t, uint8x16_t) {
        let p = [p_ld8::<-2>(s), p_ld8::<-1>(s), p_ld8::<0>(s), p_ld8::<1>(s), p_ld8::<2>(s), p_ld8::<3>(s)];
        (tap6_lo(p), p[2], p[3])
    }
    #[inline(always)]
    unsafe fn v6(r: [uint8x16_t; 6]) -> int16x8_t {
        tap6_lo(r)
    }
    #[inline(always)]
    unsafe fn rnd5(t: int16x8_t) -> uint8x16_t {
        p_sqrshrun::<5>(t)
    }
    #[inline(always)]
    unsafe fn c6(t: [int16x8_t; 6]) -> uint8x16_t {
        p_sqrshrun::<6>(tap6_s16(t))
    }
}

impl Blk for W4 {
    type Im = int16x8_t;
    #[inline(always)]
    unsafe fn load(p: *const u8) -> uint8x16_t {
        p_ld4(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: uint8x16_t) {
        vst1q_lane_u32::<0>(p as *mut u32, vreinterpretq_u32_u8(v))
    }
    #[inline(always)]
    unsafe fn h6(s: *const u8) -> (int16x8_t, uint8x16_t, uint8x16_t) {
        // Two overlapping 8-byte loads cover exactly s-2 ..= s+6; the six
        // tap inputs are byte shifts of them (4 valid lanes each).
        let a = p_ld8::<-2>(s);
        let b = p_ld8::<-1>(s);
        let p = [a, b, vextq_u8::<2>(a, a), vextq_u8::<2>(b, b), vextq_u8::<4>(a, a), vextq_u8::<4>(b, b)];
        (tap6_lo(p), p[2], p[3])
    }
    #[inline(always)]
    unsafe fn v6(r: [uint8x16_t; 6]) -> int16x8_t {
        tap6_lo(r)
    }
    #[inline(always)]
    unsafe fn rnd5(t: int16x8_t) -> uint8x16_t {
        p_sqrshrun::<5>(t)
    }
    #[inline(always)]
    unsafe fn c6(t: [int16x8_t; 6]) -> uint8x16_t {
        p_sqrshrun::<6>(tap6_s16(t))
    }
}

#[inline(always)]
unsafe fn out<B: Blk, const AVG: bool>(dst: *mut u8, v: uint8x16_t) {
    let v = if AVG { vrhaddq_u8(v, B::load(dst)) } else { v };
    B::store(dst, v);
}

/// Runs `$body` once per row, four rows per loop iteration (every block
/// height is a multiple of 4). The kernels keep a sliding window of rows in
/// registers; unrolling lets the window rotate by renaming instead of by
/// register moves on every row.
macro_rules! rows {
    ($h:expr, $body:block) => {
        for _ in 0..($h / 4) {
            $body
            $body
            $body
            $body
        }
    };
}

/// Integer position: copy / average.
#[inline(always)]
unsafe fn mc_full<B: Blk, const H: usize, const AVG: bool>(mut dst: *mut u8, mut src: *const u8, stride: isize) {
    rows!(H, {
        out::<B, AVG>(dst, B::load(src));
        dst = dst.offset(stride);
        src = src.offset(stride);
    });
}

/// Positions a, b, c (my == 0).
#[inline(always)]
unsafe fn mc_h<B: Blk, const H: usize, const AVG: bool>(
    mut dst: *mut u8,
    mut src: *const u8,
    stride: isize,
    mx: usize,
) {
    rows!(H, {
        let (t, g0, g1) = B::h6(src);
        let b = B::rnd5(t);
        let v = match mx {
            1 => vrhaddq_u8(b, g0),
            3 => vrhaddq_u8(b, g1),
            _ => b,
        };
        out::<B, AVG>(dst, v);
        dst = dst.offset(stride);
        src = src.offset(stride);
    });
}

/// Positions d, h, n (mx == 0).
#[inline(always)]
unsafe fn mc_v<B: Blk, const H: usize, const AVG: bool>(
    mut dst: *mut u8,
    mut src: *const u8,
    stride: isize,
    my: usize,
) {
    let mut r0 = B::load(src.offset(-2 * stride));
    let mut r1 = B::load(src.offset(-stride));
    let mut r2 = B::load(src);
    let mut r3 = B::load(src.offset(stride));
    let mut r4 = B::load(src.offset(2 * stride));
    src = src.offset(3 * stride);
    rows!(H, {
        let r5 = B::load(src);
        let h = B::rnd5(B::v6([r0, r1, r2, r3, r4, r5]));
        let v = match my {
            1 => vrhaddq_u8(h, r2),
            3 => vrhaddq_u8(h, r3),
            _ => h,
        };
        out::<B, AVG>(dst, v);
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        dst = dst.offset(stride);
        src = src.offset(stride);
    });
}

/// Positions e, g, p, r: average of a horizontal and a vertical half sample.
#[inline(always)]
unsafe fn mc_diag<B: Blk, const H: usize, const AVG: bool>(
    mut dst: *mut u8,
    src: *const u8,
    stride: isize,
    mx: usize,
    my: usize,
) {
    // Horizontal half samples come from row y (my == 1) or y + 1 (my == 3),
    // vertical ones from column x (mx == 1) or x + 1 (mx == 3).
    let mut hs = if my == 3 { src.offset(stride) } else { src };
    let mut vs = if mx == 3 { src.add(1) } else { src };
    let mut r0 = B::load(vs.offset(-2 * stride));
    let mut r1 = B::load(vs.offset(-stride));
    let mut r2 = B::load(vs);
    let mut r3 = B::load(vs.offset(stride));
    let mut r4 = B::load(vs.offset(2 * stride));
    vs = vs.offset(3 * stride);
    rows!(H, {
        let r5 = B::load(vs);
        let h = B::rnd5(B::v6([r0, r1, r2, r3, r4, r5]));
        let b = B::rnd5(B::h6(hs).0);
        out::<B, AVG>(dst, vrhaddq_u8(b, h));
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        dst = dst.offset(stride);
        hs = hs.offset(stride);
        vs = vs.offset(stride);
    });
}

/// Positions involving the centre sample: j, f, q, i, k.
#[inline(always)]
unsafe fn mc_centre<B: Blk, const H: usize, const AVG: bool>(
    mut dst: *mut u8,
    mut src: *const u8,
    stride: isize,
    mx: usize,
    my: usize,
) {
    // The horizontal pass yields, per row, the unrounded intermediates `t`
    // and the pixel rows at columns x and x + 1; positions i and k reuse the
    // latter for their vertical half sample (dead code otherwise).
    let col = move |g: (B::Im, uint8x16_t, uint8x16_t)| if mx == 3 { g.2 } else { g.1 };
    let g = B::h6(src.offset(-2 * stride));
    let (mut t0, mut r0) = (g.0, col(g));
    let g = B::h6(src.offset(-stride));
    let (mut t1, mut r1) = (g.0, col(g));
    let g = B::h6(src);
    let (mut t2, mut r2) = (g.0, col(g));
    let g = B::h6(src.offset(stride));
    let (mut t3, mut r3) = (g.0, col(g));
    let g = B::h6(src.offset(2 * stride));
    let (mut t4, mut r4) = (g.0, col(g));
    src = src.offset(3 * stride);
    rows!(H, {
        let g = B::h6(src);
        let (t5, r5) = (g.0, col(g));
        let j = B::c6([t0, t1, t2, t3, t4, t5]);
        let v = match (mx, my) {
            (2, 1) => vrhaddq_u8(j, B::rnd5(t2)),
            (2, 3) => vrhaddq_u8(j, B::rnd5(t3)),
            (2, _) => j,
            _ => vrhaddq_u8(j, B::rnd5(B::v6([r0, r1, r2, r3, r4, r5]))),
        };
        out::<B, AVG>(dst, v);
        (t0, t1, t2, t3, t4) = (t1, t2, t3, t4, t5);
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        dst = dst.offset(stride);
        src = src.offset(stride);
    });
}

#[target_feature(enable = "neon")]
unsafe fn qpel<B: Blk, const H: usize, const POS: usize, const AVG: bool>(dst: *mut u8, src: *const u8, stride: isize) {
    let (mx, my) = (POS & 3, POS >> 2);
    match (mx, my) {
        (0, 0) => mc_full::<B, H, AVG>(dst, src, stride),
        (_, 0) => mc_h::<B, H, AVG>(dst, src, stride, mx),
        (0, _) => mc_v::<B, H, AVG>(dst, src, stride, my),
        (2, _) | (_, 2) => mc_centre::<B, H, AVG>(dst, src, stride, mx, my),
        _ => mc_diag::<B, H, AVG>(dst, src, stride, mx, my),
    }
}

macro_rules! qpel_row {
    ($b:ty, $h:literal, $avg:literal) => {
        [
            qpel::<$b, $h, 0, $avg>,
            qpel::<$b, $h, 1, $avg>,
            qpel::<$b, $h, 2, $avg>,
            qpel::<$b, $h, 3, $avg>,
            qpel::<$b, $h, 4, $avg>,
            qpel::<$b, $h, 5, $avg>,
            qpel::<$b, $h, 6, $avg>,
            qpel::<$b, $h, 7, $avg>,
            qpel::<$b, $h, 8, $avg>,
            qpel::<$b, $h, 9, $avg>,
            qpel::<$b, $h, 10, $avg>,
            qpel::<$b, $h, 11, $avg>,
            qpel::<$b, $h, 12, $avg>,
            qpel::<$b, $h, 13, $avg>,
            qpel::<$b, $h, 14, $avg>,
            qpel::<$b, $h, 15, $avg>,
        ]
    };
}

/// Square put tables: 16x16, 8x8, 4x4. See [`crate::Dsp::put_qpel`].
pub const PUT_QPEL: [[QpelFn; 16]; 3] = [qpel_row!(W16, 16, false), qpel_row!(W8, 8, false), qpel_row!(W4, 4, false)];
/// Square avg tables: 16x16, 8x8, 4x4.
pub const AVG_QPEL: [[QpelFn; 16]; 3] = [qpel_row!(W16, 16, true), qpel_row!(W8, 8, true), qpel_row!(W4, 4, true)];
/// Rectangular put tables: 16x8, 8x16, 8x4, 4x8 (width x height).
pub const PUT_QPEL_RECT: [[QpelFn; 16]; 4] =
    [qpel_row!(W16, 8, false), qpel_row!(W8, 16, false), qpel_row!(W8, 4, false), qpel_row!(W4, 8, false)];
/// Rectangular avg tables: 16x8, 8x16, 8x4, 4x8 (width x height).
pub const AVG_QPEL_RECT: [[QpelFn; 16]; 4] =
    [qpel_row!(W16, 8, true), qpel_row!(W8, 16, true), qpel_row!(W8, 4, true), qpel_row!(W4, 8, true)];

// ---------------------------------------------------------------------------
// Chroma MC
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn outw<const W: usize, const AVG: bool>(dst: *mut u8, v: uint8x16_t) {
    let v = if AVG { vrhaddq_u8(v, ldw::<W>(dst)) } else { v };
    stw::<W>(dst, v);
}

#[allow(unused_assignments)]
#[inline(always)]
unsafe fn chroma<const W: usize, const AVG: bool>(
    mut dst: *mut u8,
    mut src: *const u8,
    stride: isize,
    h: i32,
    mx: i32,
    my: i32,
) {
    debug_assert!((0..8).contains(&mx) && (0..8).contains(&my));
    let (mx, my) = (mx as u8, my as u8);
    if mx == 0 && my == 0 {
        unrolled!(h, chroma_heights(W), {
            outw::<W, AVG>(dst, ldw::<W>(src));
            dst = dst.offset(stride);
            src = src.offset(stride);
        });
    } else if my == 0 {
        // ((8 - mx) A + mx B + 4) >> 3
        let wa = vdupq_n_u8(8 - mx);
        let wb = vdupq_n_u8(mx);
        unrolled!(h, chroma_heights(W), {
            let t = p_umlal(p_umull(ldw::<W>(src), wa), ldw::<W>(src.add(1)), wb);
            outw::<W, AVG>(dst, p_rshrn::<3>(t));
            dst = dst.offset(stride);
            src = src.offset(stride);
        });
    } else if mx == 0 {
        // ((8 - my) A + my C + 4) >> 3
        let wa = vdupq_n_u8(8 - my);
        let wc = vdupq_n_u8(my);
        let mut a = ldw::<W>(src);
        unrolled!(h, chroma_heights(W), {
            src = src.offset(stride);
            let c = ldw::<W>(src);
            let t = p_umlal(p_umull(a, wa), c, wc);
            outw::<W, AVG>(dst, p_rshrn::<3>(t));
            a = c;
            dst = dst.offset(stride);
        });
        let _ = a;
    } else {
        // (A wa + B wb + C wc + D wd + 32) >> 6; the sum is at most 16320.
        let wa = vdupq_n_u8((8 - mx) * (8 - my));
        let wb = vdupq_n_u8(mx * (8 - my));
        let wc = vdupq_n_u8((8 - mx) * my);
        let wd = vdupq_n_u8(mx * my);
        let mut a = ldw::<W>(src);
        let mut b = ldw::<W>(src.add(1));
        unrolled!(h, chroma_heights(W), {
            src = src.offset(stride);
            let c = ldw::<W>(src);
            let d = ldw::<W>(src.add(1));
            let v = p_umlal(p_umlal(p_umlal(p_umull(a, wa), b, wb), c, wc), d, wd);
            outw::<W, AVG>(dst, p_rshrn::<6>(v));
            a = c;
            b = d;
            dst = dst.offset(stride);
        });
        let _ = (a, b);
    }
    let _ = (src, dst);
}

#[target_feature(enable = "neon")]
unsafe fn chroma_entry<const W: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: i32,
    mx: i32,
    my: i32,
) {
    chroma::<W, AVG>(dst, src, stride, h, mx, my)
}

/// Chroma put: widths 8, 4, 2. See [`crate::Dsp::put_chroma`].
pub const PUT_CHROMA: [ChromaFn; 3] = [chroma_entry::<8, false>, chroma_entry::<4, false>, chroma_entry::<2, false>];
/// Chroma avg: widths 8, 4, 2.
pub const AVG_CHROMA: [ChromaFn; 3] = [chroma_entry::<8, true>, chroma_entry::<4, true>, chroma_entry::<2, true>];

// ---------------------------------------------------------------------------
// Weighted prediction
// ---------------------------------------------------------------------------
//
// Fast paths cover everything a real stream uses: non-negative explicit
// weights, and bi-prediction where at most one weight is negative, with
// |offset| <= 255. They keep exact results without leaving 16 bits:
//
// * products `x * w` with `0 <= w <= 128` are at most 32640, and the sum of
//   two of them at most 65280, so they are held as *unsigned* 16-bit and
//   shifted with `urshl`, whose rounding is computed without overflow;
// * a positive offset is added after narrowing (`clip(r + o)` equals
//   `min(255, min(255, r) + o)` for `r >= 0`);
// * a negative offset is subtracted before the shift with unsigned
//   saturation: `|o| << shift` is a multiple of the divisor, so it commutes
//   with the rounding shift, and saturating at 0 equals clipping at 0.
//
// Everything else (negative explicit weight, two negative weights, larger
// offsets) takes the generic path.

/// `x * w` as i16 where `aw = |w| <= 128`; `NEG` selects the sign of `w`.
#[inline(always)]
unsafe fn wmul<const NEG: bool>(x: uint8x16_t, aw: uint8x16_t) -> int16x8_t {
    vreinterpretq_s16_u16(if NEG { p_umlsl(vdupq_n_u16(0), x, aw) } else { p_umull(x, aw) })
}

#[inline(always)]
unsafe fn wmul_hi<const NEG: bool>(x: uint8x16_t, aw: uint8x16_t) -> int16x8_t {
    vreinterpretq_s16_u16(if NEG { p_umlsl2(vdupq_n_u16(0), x, aw) } else { p_umull2(x, aw) })
}

/// Loads a row of `W` (16, 8, 4, 2) pixels.
#[inline(always)]
unsafe fn ld_row<const W: usize>(p: *const u8) -> uint8x16_t {
    if W == 16 {
        vld1q_u8(p)
    } else {
        ldw::<W>(p)
    }
}

/// Stores a row of `W` (16, 8, 4, 2) pixels.
#[inline(always)]
unsafe fn st_row<const W: usize>(p: *mut u8, v: uint8x16_t) {
    if W == 16 {
        vst1q_u8(p, v)
    } else {
        stw::<W>(p, v)
    }
}

/// Narrows two unsigned 16-bit halves with saturation (`hi` ignored for
/// widths below 16).
#[inline(always)]
unsafe fn narrow_u<const W: usize>(lo: uint16x8_t, hi: uint16x8_t) -> uint8x16_t {
    if W == 16 {
        vqmovn_high_u16(vqmovn_u16(lo), hi)
    } else {
        vcombine_u8(vqmovn_u16(lo), vdup_n_u8(0))
    }
}

/// Narrows two signed 16-bit halves to unsigned 8-bit with saturation.
#[inline(always)]
unsafe fn narrow_s<const W: usize>(lo: int16x8_t, hi: int16x8_t) -> uint8x16_t {
    if W == 16 {
        vqmovun_high_s16(vqmovun_s16(lo), hi)
    } else {
        vcombine_u8(vqmovun_s16(lo), vdup_n_u8(0))
    }
}

/// Explicit weighting, `weight >= 0`, `|offset| <= 255`. `O` selects the
/// offset handling: 0 none, 1 positive and added after narrowing, -1 folded
/// into a signed accumulator. Folding requires that `x * w + (o << ld)`
/// stays within 16 signed bits for every `x`; `o << ld` is a multiple of
/// `2^ld`, so the rounding shift of the sum equals
/// `((x * w + 2^(ld-1)) >> ld) + o`.
#[allow(unused_assignments)]
#[inline(always)]
unsafe fn weight_fast<const W: usize, const O: i32>(
    mut block: *mut u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    let aw = vdupq_n_u8(weight as u8);
    let sh = vdupq_n_s16(-(log2_denom as i16));
    let ao = offset.unsigned_abs();
    let init = vdupq_n_u16((offset << log2_denom) as u16);
    let post = vdupq_n_u8(ao as u8);
    unrolled!(h, weight_heights(W), {
        let x = ld_row::<W>(block);
        let r = if O < 0 {
            let lo = p_umlal(init, x, aw);
            let hi = if W == 16 { p_umlal2(init, x, aw) } else { lo };
            narrow_s::<W>(vrshlq_s16(vreinterpretq_s16_u16(lo), sh), vrshlq_s16(vreinterpretq_s16_u16(hi), sh))
        } else {
            let lo = p_umull(x, aw);
            let hi = if W == 16 { p_umull2(x, aw) } else { lo };
            let r = narrow_u::<W>(vrshlq_u16(lo, sh), vrshlq_u16(hi, sh));
            if O > 0 {
                vqaddq_u8(r, post)
            } else {
                r
            }
        };
        st_row::<W>(block, r);
        block = block.offset(stride);
    });
}

/// Explicit weighting, any weight in -128..=128 and any 16-bit offset.
#[allow(unused_assignments)]
#[inline(always)]
unsafe fn weight_generic<const W: usize, const NEG: bool>(
    mut block: *mut u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    let aw = vdupq_n_u8(weight.unsigned_abs() as u8);
    let sh = vdupq_n_s16(-(log2_denom as i16));
    let ov = vdupq_n_s16(offset as i16);
    unrolled!(h, NO_UNROLL, {
        let x = ld_row::<W>(block);
        let lo = wmul::<NEG>(x, aw);
        let hi = if W == 16 { wmul_hi::<NEG>(x, aw) } else { lo };
        let lo = vqaddq_s16(vrshlq_s16(lo, sh), ov);
        let hi = vqaddq_s16(vrshlq_s16(hi, sh), ov);
        st_row::<W>(block, narrow_s::<W>(lo, hi));
        block = block.offset(stride);
    });
}

#[target_feature(enable = "neon")]
unsafe fn weight_entry<const W: usize>(
    block: *mut u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weight: i32,
    offset: i32,
) {
    debug_assert!((0..=7).contains(&log2_denom) && (-128..=128).contains(&weight));
    if weight >= 0 && (-255..=255).contains(&offset) {
        if offset == 0 {
            weight_fast::<W, 0>(block, stride, h, log2_denom, weight, offset)
        } else if 255 * weight + (offset << log2_denom) <= 32767 {
            // Lower bound: offset << ld >= -255 << 7 = -32640.
            weight_fast::<W, -1>(block, stride, h, log2_denom, weight, offset)
        } else {
            weight_fast::<W, 1>(block, stride, h, log2_denom, weight, offset)
        }
    } else if weight < 0 {
        weight_generic::<W, true>(block, stride, h, log2_denom, weight, offset)
    } else {
        weight_generic::<W, false>(block, stride, h, log2_denom, weight, offset)
    }
}

/// Bi-prediction, both weights >= 0, `|offset| <= 255`. `O` selects the
/// offset handling: 0 none, 1 positive (added after narrowing), -2 negative
/// (unsigned saturating subtraction before the shift), -1 any sign, folded
/// into a signed accumulator, which requires that
/// `d*wd + s*ws + (o << (ld + 1))` stays within 16 signed bits.
#[allow(clippy::too_many_arguments, unused_assignments)]
#[inline(always)]
unsafe fn biweight_pp<const W: usize, const O: i32>(
    mut dst: *mut u8,
    mut src: *const u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    let awd = vdupq_n_u8(weightd as u8);
    let aws = vdupq_n_u8(weights as u8);
    let sh = vdupq_n_s16(-(log2_denom as i16 + 1));
    let ao = offset.unsigned_abs();
    let pre = vdupq_n_u16((ao << (log2_denom + 1)) as u16);
    let init = vdupq_n_u16((offset << (log2_denom + 1)) as u16);
    let post = vdupq_n_u8(ao as u8);
    unrolled!(h, if O == 0 || O == -1 { weight_heights(W) } else { NO_UNROLL }, {
        let d = ld_row::<W>(dst);
        let s = ld_row::<W>(src);
        let r = if O == -1 {
            let lo = p_umlal(p_umlal(init, d, awd), s, aws);
            let hi = if W == 16 { p_umlal2(p_umlal2(init, d, awd), s, aws) } else { lo };
            narrow_s::<W>(vrshlq_s16(vreinterpretq_s16_u16(lo), sh), vrshlq_s16(vreinterpretq_s16_u16(hi), sh))
        } else {
            let mut lo = p_umlal(p_umull(d, awd), s, aws);
            let mut hi = if W == 16 { p_umlal2(p_umull2(d, awd), s, aws) } else { lo };
            if O == -2 {
                lo = vqsubq_u16(lo, pre);
                hi = vqsubq_u16(hi, pre);
            }
            let r = narrow_u::<W>(vrshlq_u16(lo, sh), vrshlq_u16(hi, sh));
            if O > 0 {
                vqaddq_u8(r, post)
            } else {
                r
            }
        };
        st_row::<W>(dst, r);
        dst = dst.offset(stride);
        src = src.offset(stride);
    });
}

/// Bi-prediction with exactly one negative weight (`SWAP`: it is `weightd`),
/// any 16-bit offset (`OZ`: it is zero). The signed sum fits in 16 bits.
#[allow(clippy::too_many_arguments)]
#[allow(unused_assignments)]
#[inline(always)]
unsafe fn biweight_pn<const W: usize, const SWAP: bool, const OZ: bool>(
    mut dst: *mut u8,
    mut src: *const u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    let awd = vdupq_n_u8(weightd.unsigned_abs() as u8);
    let aws = vdupq_n_u8(weights.unsigned_abs() as u8);
    let sh = vdupq_n_s16(-(log2_denom as i16 + 1));
    let ov = vdupq_n_s16(offset as i16);
    unrolled!(h, if OZ { weight_heights(W) } else { NO_UNROLL }, {
        let d = ld_row::<W>(dst);
        let s = ld_row::<W>(src);
        let (px, pw, nx, nw) = if SWAP { (s, aws, d, awd) } else { (d, awd, s, aws) };
        let lo = p_umlsl(p_umull(px, pw), nx, nw);
        let hi = if W == 16 { p_umlsl2(p_umull2(px, pw), nx, nw) } else { lo };
        let mut lo = vrshlq_s16(vreinterpretq_s16_u16(lo), sh);
        let mut hi = vrshlq_s16(vreinterpretq_s16_u16(hi), sh);
        if !OZ {
            lo = vqaddq_s16(lo, ov);
            hi = vqaddq_s16(hi, ov);
        }
        st_row::<W>(dst, narrow_s::<W>(lo, hi));
        dst = dst.offset(stride);
        src = src.offset(stride);
    });
}

/// `(p + q + 2^ld) >> (ld + 1)` without leaving 16 bits: a halving add
/// followed by a rounding shift by `ld` (or a rounding halving add when
/// `ld == 0`), then the saturating offset.
#[inline(always)]
unsafe fn bi_finish<const LD0: bool>(p: int16x8_t, q: int16x8_t, sh: int16x8_t, ov: int16x8_t) -> int16x8_t {
    let t = if LD0 { vrhaddq_s16(p, q) } else { vrshlq_s16(vhaddq_s16(p, q), sh) };
    vqaddq_s16(t, ov)
}

/// Bi-prediction, any weights in -128..=128 and any 16-bit offset.
#[allow(clippy::too_many_arguments)]
#[allow(unused_assignments)]
#[inline(always)]
unsafe fn biweight_generic<const W: usize, const ND: bool, const NS: bool, const LD0: bool>(
    mut dst: *mut u8,
    mut src: *const u8,
    stride: isize,
    h: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    let awd = vdupq_n_u8(weightd.unsigned_abs() as u8);
    let aws = vdupq_n_u8(weights.unsigned_abs() as u8);
    let sh = vdupq_n_s16(-(log2_denom as i16));
    let ov = vdupq_n_s16(offset as i16);
    unrolled!(h, NO_UNROLL, {
        let d = ld_row::<W>(dst);
        let s = ld_row::<W>(src);
        let lo = bi_finish::<LD0>(wmul::<ND>(d, awd), wmul::<NS>(s, aws), sh, ov);
        let hi = if W == 16 { bi_finish::<LD0>(wmul_hi::<ND>(d, awd), wmul_hi::<NS>(s, aws), sh, ov) } else { lo };
        st_row::<W>(dst, narrow_s::<W>(lo, hi));
        dst = dst.offset(stride);
        src = src.offset(stride);
    });
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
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
    debug_assert!((0..=7).contains(&log2_denom));
    debug_assert!((-128..=128).contains(&weightd) && (-128..=128).contains(&weights));
    macro_rules! go {
        ($f:ident, $($g:tt),*) => {
            $f::<W, $($g),*>(dst, src, stride, h, log2_denom, weightd, weights, offset)
        };
    }
    let small = (-255..=255).contains(&offset);
    match (weightd < 0, weights < 0) {
        (false, false) if small => {
            let k = offset << (log2_denom + 1);
            if offset == 0 {
                go!(biweight_pp, 0)
            } else if k >= -32768 && 255 * (weightd + weights) + k <= 32767 {
                go!(biweight_pp, { -1 })
            } else if offset > 0 {
                go!(biweight_pp, 1)
            } else {
                go!(biweight_pp, { -2 })
            }
        }
        (false, true) if offset == 0 => go!(biweight_pn, false, true),
        (false, true) => go!(biweight_pn, false, false),
        (true, false) if offset == 0 => go!(biweight_pn, true, true),
        (true, false) => go!(biweight_pn, true, false),
        (nd, ns) => match (nd, ns, log2_denom == 0) {
            (false, false, false) => go!(biweight_generic, false, false, false),
            (false, false, true) => go!(biweight_generic, false, false, true),
            (true, true, false) => go!(biweight_generic, true, true, false),
            (true, true, true) => go!(biweight_generic, true, true, true),
            // Mixed signs are handled above.
            _ => go!(biweight_generic, false, true, false),
        },
    }
}

/// Explicit weighting: widths 16, 8, 4, 2. See [`crate::Dsp::weight`].
pub const WEIGHT: [WeightFn; 4] = [weight_entry::<16>, weight_entry::<8>, weight_entry::<4>, weight_entry::<2>];
/// Bi-predictive weighting: widths 16, 8, 4, 2. See [`crate::Dsp::biweight`].
pub const BIWEIGHT: [BiweightFn; 4] =
    [biweight_entry::<16>, biweight_entry::<8>, biweight_entry::<4>, biweight_entry::<2>];

// ---------------------------------------------------------------------------
// Deblocking
// ---------------------------------------------------------------------------

/// Transposes 8 vectors of 16 bytes as two independent 8x8 byte matrices
/// (one per 64-bit half).
#[inline(always)]
unsafe fn transpose8_u8(r: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
    let t0 = vreinterpretq_u16_u8(vtrn1q_u8(r[0], r[1]));
    let t1 = vreinterpretq_u16_u8(vtrn2q_u8(r[0], r[1]));
    let t2 = vreinterpretq_u16_u8(vtrn1q_u8(r[2], r[3]));
    let t3 = vreinterpretq_u16_u8(vtrn2q_u8(r[2], r[3]));
    let t4 = vreinterpretq_u16_u8(vtrn1q_u8(r[4], r[5]));
    let t5 = vreinterpretq_u16_u8(vtrn2q_u8(r[4], r[5]));
    let t6 = vreinterpretq_u16_u8(vtrn1q_u8(r[6], r[7]));
    let t7 = vreinterpretq_u16_u8(vtrn2q_u8(r[6], r[7]));
    let u0 = vreinterpretq_u32_u16(vtrn1q_u16(t0, t2));
    let u2 = vreinterpretq_u32_u16(vtrn2q_u16(t0, t2));
    let u1 = vreinterpretq_u32_u16(vtrn1q_u16(t1, t3));
    let u3 = vreinterpretq_u32_u16(vtrn2q_u16(t1, t3));
    let u4 = vreinterpretq_u32_u16(vtrn1q_u16(t4, t6));
    let u6 = vreinterpretq_u32_u16(vtrn2q_u16(t4, t6));
    let u5 = vreinterpretq_u32_u16(vtrn1q_u16(t5, t7));
    let u7 = vreinterpretq_u32_u16(vtrn2q_u16(t5, t7));
    [
        vreinterpretq_u8_u32(vtrn1q_u32(u0, u4)),
        vreinterpretq_u8_u32(vtrn1q_u32(u1, u5)),
        vreinterpretq_u8_u32(vtrn1q_u32(u2, u6)),
        vreinterpretq_u8_u32(vtrn1q_u32(u3, u7)),
        vreinterpretq_u8_u32(vtrn2q_u32(u0, u4)),
        vreinterpretq_u8_u32(vtrn2q_u32(u1, u5)),
        vreinterpretq_u8_u32(vtrn2q_u32(u2, u6)),
        vreinterpretq_u8_u32(vtrn2q_u32(u3, u7)),
    ]
}

/// Loads 16 rows of 8 bytes starting at `p` and returns the 8 columns, each
/// with rows 0..8 in the low half and rows 8..16 in the high half.
#[inline(always)]
unsafe fn load_cols_16x8(p: *const u8, stride: isize) -> [uint8x16_t; 8] {
    let mut r = [vdupq_n_u8(0); 8];
    for (i, v) in r.iter_mut().enumerate() {
        let i = i as isize;
        *v = vcombine_u8(vld1_u8(p.offset(i * stride)), vld1_u8(p.offset((i + 8) * stride)));
    }
    transpose8_u8(r)
}

/// `|p0 - q0| < alpha && |p1 - p0| < beta && |q1 - q0| < beta`.
#[inline(always)]
unsafe fn edge_mask(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    alpha: i32,
    beta: i32,
) -> uint8x16_t {
    let va = vdupq_n_u8(alpha as u8);
    let vb = vdupq_n_u8(beta as u8);
    let m0 = vcltq_u8(vabdq_u8(p0, q0), va);
    let m1 = vcltq_u8(vabdq_u8(p1, p0), vb);
    let m2 = vcltq_u8(vabdq_u8(q1, q0), vb);
    vandq_u8(vandq_u8(m0, m1), m2)
}

/// `clip3(-tc, tc, ((q0 - p0) * 4 + (p1 - q1) + 4) >> 3)` applied to p0/q0.
/// `tc` (0..=127) must already be zero in lanes that are not filtered.
/// With `WIDE == false` only the low 8 lanes are computed.
#[inline(always)]
unsafe fn delta_p0q0<const WIDE: bool>(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    tc: int8x16_t,
) -> (uint8x16_t, uint8x16_t) {
    let lo = vshlq_n_s16::<2>(vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(q0), vget_low_u8(p0))));
    let lo = vaddq_s16(lo, vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(p1), vget_low_u8(q1))));
    // The exact value lies in -159..=159; saturating to i8 before clipping
    // to +-tc (tc <= 127) gives the same result.
    let d = if WIDE {
        let hi = vshlq_n_s16::<2>(vreinterpretq_s16_u16(vsubl_high_u8(q0, p0)));
        let hi = vaddq_s16(hi, vreinterpretq_s16_u16(vsubl_high_u8(p1, q1)));
        vqrshrn_high_n_s16::<3>(vqrshrn_n_s16::<3>(lo), hi)
    } else {
        vcombine_s8(vqrshrn_n_s16::<3>(lo), vdup_n_s8(0))
    };
    let d = vminq_s8(vmaxq_s8(d, vnegq_s8(tc)), tc);
    (vsqaddq_u8(p0, d), vsqaddq_u8(q0, vnegq_s8(d)))
}

/// Expands 4 per-segment values to 16 lanes (each repeated 4 times).
#[inline(always)]
unsafe fn expand_tc0_x4(tc0: *const i8) -> int8x16_t {
    let v = vreinterpretq_u8_u32(vld1q_dup_u32(tc0 as *const u32));
    let v = vzip1q_u8(v, v);
    vreinterpretq_s8_u16(vzip1q_u16(vreinterpretq_u16_u8(v), vreinterpretq_u16_u8(v)))
}

/// bS < 4 luma filter on 16 lanes; returns (p1', p0', q0', q1').
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn luma_core(
    p2: uint8x16_t,
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    q2: uint8x16_t,
    mask: uint8x16_t,
    beta: i32,
    tc0: int8x16_t,
) -> [uint8x16_t; 4] {
    let vb = vdupq_n_u8(beta as u8);
    let ap = vcltq_u8(vabdq_u8(p2, p0), vb);
    let aq = vcltq_u8(vabdq_u8(q2, q0), vb);
    // tc0 in filtered lanes, 0 elsewhere.
    let tc0m = vandq_u8(vreinterpretq_u8_s8(tc0), mask);
    // tc = tc0 + ap + aq (the masks are -1 where true).
    let tc = vandq_u8(vsubq_u8(vsubq_u8(vreinterpretq_u8_s8(tc0), ap), aq), mask);
    let tp = vandq_u8(tc0m, ap);
    let tq = vandq_u8(tc0m, aq);
    // p1 + clip3(-tc0, tc0, (p2 + avg(p0, q0) - 2 p1) >> 1)
    //   == clamp((p2 + avg(p0, q0)) >> 1, p1 - tc0, p1 + tc0)
    let avg = vrhaddq_u8(p0, q0);
    let np1 = vminq_u8(vmaxq_u8(vhaddq_u8(p2, avg), vqsubq_u8(p1, tp)), vqaddq_u8(p1, tp));
    let nq1 = vminq_u8(vmaxq_u8(vhaddq_u8(q2, avg), vqsubq_u8(q1, tq)), vqaddq_u8(q1, tq));
    let (np0, nq0) = delta_p0q0::<true>(p1, p0, q0, q1, vreinterpretq_s8_u8(tc));
    [np1, np0, nq0, nq1]
}

#[inline(always)]
unsafe fn tc0_all_negative(tc0: *const i8) -> bool {
    (tc0 as *const u32).read_unaligned() & 0x8080_8080 == 0x8080_8080
}

/// See [`crate::Dsp::loop_luma_v`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_luma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    if tc0_all_negative(tc0) {
        return;
    }
    let p2 = vld1q_u8(pix.offset(-3 * stride));
    let p1 = vld1q_u8(pix.offset(-2 * stride));
    let p0 = vld1q_u8(pix.offset(-stride));
    let q0 = vld1q_u8(pix);
    let q1 = vld1q_u8(pix.offset(stride));
    let q2 = vld1q_u8(pix.offset(2 * stride));
    let tc0 = expand_tc0_x4(tc0);
    let mask = vandq_u8(edge_mask(p1, p0, q0, q1, alpha, beta), vcgezq_s8(tc0));
    let [np1, np0, nq0, nq1] = luma_core(p2, p1, p0, q0, q1, q2, mask, beta, tc0);
    vst1q_u8(pix.offset(-2 * stride), np1);
    vst1q_u8(pix.offset(-stride), np0);
    vst1q_u8(pix, nq0);
    vst1q_u8(pix.offset(stride), nq1);
}

/// See [`crate::Dsp::loop_luma_h`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_luma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    if tc0_all_negative(tc0) {
        return;
    }
    let c = load_cols_16x8(pix.sub(4), stride);
    let (p2, p1, p0, q0, q1, q2) = (c[1], c[2], c[3], c[4], c[5], c[6]);
    let tc0 = expand_tc0_x4(tc0);
    let mask = vandq_u8(edge_mask(p1, p0, q0, q1, alpha, beta), vcgezq_s8(tc0));
    if vmaxvq_u8(mask) == 0 {
        return;
    }
    let [np1, np0, nq0, nq1] = luma_core(p2, p1, p0, q0, q1, q2, mask, beta, tc0);
    // Interleave the four modified columns back into rows of 4 bytes.
    let a = vreinterpretq_u16_u8(vzip1q_u8(np1, np0)); // rows 0..8: p1 p0
    let b = vreinterpretq_u16_u8(vzip2q_u8(np1, np0)); // rows 8..16
    let c = vreinterpretq_u16_u8(vzip1q_u8(nq0, nq1)); // rows 0..8: q0 q1
    let d = vreinterpretq_u16_u8(vzip2q_u8(nq0, nq1));
    let w = [
        vreinterpretq_u32_u16(vzip1q_u16(a, c)),
        vreinterpretq_u32_u16(vzip2q_u16(a, c)),
        vreinterpretq_u32_u16(vzip1q_u16(b, d)),
        vreinterpretq_u32_u16(vzip2q_u16(b, d)),
    ];
    let mut o = pix.sub(2);
    for v in w {
        vst1q_lane_u32::<0>(o as *mut u32, v);
        o = o.offset(stride);
        vst1q_lane_u32::<1>(o as *mut u32, v);
        o = o.offset(stride);
        vst1q_lane_u32::<2>(o as *mut u32, v);
        o = o.offset(stride);
        vst1q_lane_u32::<3>(o as *mut u32, v);
        o = o.offset(stride);
    }
}

/// bS == 4 luma filter on 16 lanes; `c` = p3, p2, p1, p0, q0, q1, q2, q3.
/// Returns (p2', p1', p0', q0', q1', q2').
#[inline(always)]
unsafe fn luma_intra_core(c: [uint8x16_t; 8], alpha: i32, beta: i32) -> [uint8x16_t; 6] {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = c;
    let mask = edge_mask(p1, p0, q0, q1, alpha, beta);
    let vb = vdupq_n_u8(beta as u8);
    let small = vcltq_u8(vabdq_u8(p0, q0), vdupq_n_u8(((alpha >> 2) + 2) as u8));
    let strong = vandq_u8(mask, small);
    let sp = vandq_u8(strong, vcltq_u8(vabdq_u8(p2, p0), vb));
    let sq = vandq_u8(strong, vcltq_u8(vabdq_u8(q2, q0), vb));

    // Weak filter: (2 p1 + p0 + q1 + 2) >> 2 == rhadd(hadd(p0, q1), p1).
    let wp0 = vrhaddq_u8(vhaddq_u8(p0, q1), p1);
    let wq0 = vrhaddq_u8(vhaddq_u8(q0, p1), q1);

    // Strong filter in 16 bits.
    macro_rules! half {
        ($addl:ident, $get:ident) => {{
            let s = $addl($get(p0), $get(q0)); // p0 + q0
            let pq1 = $addl($get(p1), $get(q1)); // p1 + q1
            let u = vaddq_u16(s, pq1);
            let x = vaddq_u16($addl($get(p2), $get(p1)), s); // p2 + p1 + p0 + q0
            let y = vaddq_u16($addl($get(q2), $get(q1)), s); // q2 + q1 + p0 + q0
            let p32 = $addl($get(p3), $get(p2));
            let q32 = $addl($get(q3), $get(q2));
            (
                vrshrn_n_u16::<3>(vaddq_u16(x, vshlq_n_u16::<1>(p32))),
                vrshrn_n_u16::<2>(x),
                vrshrn_n_u16::<3>(vaddq_u16(x, u)),
                vrshrn_n_u16::<3>(vaddq_u16(y, u)),
                vrshrn_n_u16::<2>(y),
                vrshrn_n_u16::<3>(vaddq_u16(y, vshlq_n_u16::<1>(q32))),
            )
        }};
    }
    #[inline(always)]
    unsafe fn id(v: uint8x16_t) -> uint8x16_t {
        v
    }
    let lo = half!(vaddl_u8, vget_low_u8);
    let hi = half!(vaddl_high_u8, id);
    let sp2 = vcombine_u8(lo.0, hi.0);
    let sp1 = vcombine_u8(lo.1, hi.1);
    let sp0 = vcombine_u8(lo.2, hi.2);
    let sq0 = vcombine_u8(lo.3, hi.3);
    let sq1 = vcombine_u8(lo.4, hi.4);
    let sq2 = vcombine_u8(lo.5, hi.5);

    [
        vbslq_u8(sp, sp2, p2),
        vbslq_u8(sp, sp1, p1),
        vbslq_u8(mask, vbslq_u8(sp, sp0, wp0), p0),
        vbslq_u8(mask, vbslq_u8(sq, sq0, wq0), q0),
        vbslq_u8(sq, sq1, q1),
        vbslq_u8(sq, sq2, q2),
    ]
}

/// See [`crate::Dsp::loop_luma_intra_v`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_luma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    let c = [
        vld1q_u8(pix.offset(-4 * stride)),
        vld1q_u8(pix.offset(-3 * stride)),
        vld1q_u8(pix.offset(-2 * stride)),
        vld1q_u8(pix.offset(-stride)),
        vld1q_u8(pix),
        vld1q_u8(pix.offset(stride)),
        vld1q_u8(pix.offset(2 * stride)),
        vld1q_u8(pix.offset(3 * stride)),
    ];
    let r = luma_intra_core(c, alpha, beta);
    vst1q_u8(pix.offset(-3 * stride), r[0]);
    vst1q_u8(pix.offset(-2 * stride), r[1]);
    vst1q_u8(pix.offset(-stride), r[2]);
    vst1q_u8(pix, r[3]);
    vst1q_u8(pix.offset(stride), r[4]);
    vst1q_u8(pix.offset(2 * stride), r[5]);
}

/// See [`crate::Dsp::loop_luma_intra_h`]. Rewrites columns `pix - 4` and
/// `pix + 3` with their own values.
#[target_feature(enable = "neon")]
pub unsafe fn loop_luma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    let base = pix.sub(4);
    let c = load_cols_16x8(base, stride);
    let r = luma_intra_core(c, alpha, beta);
    let rows = transpose8_u8([c[0], r[0], r[1], r[2], r[3], r[4], r[5], c[7]]);
    for (i, v) in rows.iter().enumerate() {
        let i = i as isize;
        vst1_u8(base.offset(i * stride), vget_low_u8(*v));
        vst1_u8(base.offset((i + 8) * stride), vget_high_u8(*v));
    }
}

/// bS < 4 chroma filter on the low 8 lanes; returns (p0', q0').
#[inline(always)]
unsafe fn chroma_core(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    alpha: i32,
    beta: i32,
    tc0: *const i8,
) -> (uint8x16_t, uint8x16_t) {
    let t = vreinterpretq_u8_u32(vld1q_dup_u32(tc0 as *const u32));
    let t = vreinterpretq_s8_u8(vzip1q_u8(t, t));
    // tc = tc0 + 1 where tc0 >= 0, else 0 (segment not filtered).
    let tc = vmaxq_s8(vaddq_s8(t, vdupq_n_s8(1)), vdupq_n_s8(0));
    let tc = vandq_u8(vreinterpretq_u8_s8(tc), edge_mask(p1, p0, q0, q1, alpha, beta));
    delta_p0q0::<false>(p1, p0, q0, q1, vreinterpretq_s8_u8(tc))
}

/// bS == 4 chroma filter; returns (p0', q0').
#[inline(always)]
unsafe fn chroma_intra_core(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    alpha: i32,
    beta: i32,
) -> (uint8x16_t, uint8x16_t) {
    let mask = edge_mask(p1, p0, q0, q1, alpha, beta);
    let np0 = vrhaddq_u8(vhaddq_u8(p0, q1), p1);
    let nq0 = vrhaddq_u8(vhaddq_u8(q0, p1), q1);
    (vbslq_u8(mask, np0, p0), vbslq_u8(mask, nq0, q0))
}

/// Loads the horizontal-edge chroma neighbourhood: rows p1, p0, q0, q1
/// (low halves; the high halves are zero).
#[inline(always)]
unsafe fn chroma_load_v(pix: *const u8, stride: isize) -> [uint8x16_t; 4] {
    [
        p_ld8::<0>(pix.offset(-2 * stride)),
        p_ld8::<0>(pix.offset(-stride)),
        p_ld8::<0>(pix),
        p_ld8::<0>(pix.offset(stride)),
    ]
}

/// Loads 8 rows of 4 bytes at `pix - 2` and returns columns p1, p0, q0, q1
/// (low halves valid).
#[inline(always)]
unsafe fn chroma_load_h(pix: *const u8, stride: isize) -> [uint8x16_t; 4] {
    let p = pix.sub(2);
    let mut a = vld1q_dup_u32(p as *const u32);
    a = vld1q_lane_u32::<1>(p.offset(stride) as *const u32, a);
    a = vld1q_lane_u32::<2>(p.offset(2 * stride) as *const u32, a);
    a = vld1q_lane_u32::<3>(p.offset(3 * stride) as *const u32, a);
    let p4 = p.offset(4 * stride);
    let mut b = vld1q_dup_u32(p4 as *const u32);
    b = vld1q_lane_u32::<1>(p4.offset(stride) as *const u32, b);
    b = vld1q_lane_u32::<2>(p4.offset(2 * stride) as *const u32, b);
    b = vld1q_lane_u32::<3>(p4.offset(3 * stride) as *const u32, b);
    let a = vreinterpretq_u8_u32(a);
    let b = vreinterpretq_u8_u32(b);
    let e = vuzp1q_u8(a, b); // bytes 0 and 2 of every row
    let o = vuzp2q_u8(a, b); // bytes 1 and 3
    let c01 = vuzp1q_u8(e, o); // column 0 | column 1
    let c23 = vuzp2q_u8(e, o); // column 2 | column 3
    [c01, vextq_u8::<8>(c01, c01), c23, vextq_u8::<8>(c23, c23)]
}

/// Stores columns p0, q0 (low halves) to 8 rows of 2 bytes at `pix - 1`.
#[inline(always)]
unsafe fn chroma_store_h(pix: *mut u8, stride: isize, p0: uint8x16_t, q0: uint8x16_t) {
    let w = vreinterpretq_u16_u8(vzip1q_u8(p0, q0));
    let mut o = pix.sub(1);
    macro_rules! st {
        ($($l:literal),*) => {$(
            vst1q_lane_u16::<$l>(o as *mut u16, w);
            o = o.offset(stride);
        )*};
    }
    st!(0, 1, 2, 3, 4, 5, 6, 7);
    let _ = o;
}

/// See [`crate::Dsp::loop_chroma_v`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_chroma_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    if tc0_all_negative(tc0) {
        return;
    }
    let [p1, p0, q0, q1] = chroma_load_v(pix, stride);
    let (np0, nq0) = chroma_core(p1, p0, q0, q1, alpha, beta, tc0);
    vst1_u8(pix.offset(-stride), vget_low_u8(np0));
    vst1_u8(pix, vget_low_u8(nq0));
}

/// See [`crate::Dsp::loop_chroma_h`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_chroma_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    if tc0_all_negative(tc0) {
        return;
    }
    let [p1, p0, q0, q1] = chroma_load_h(pix, stride);
    let (np0, nq0) = chroma_core(p1, p0, q0, q1, alpha, beta, tc0);
    chroma_store_h(pix, stride, np0, nq0);
}

/// See [`crate::Dsp::loop_chroma_pair_v`].
///
/// # Safety
/// Both planes as for [`loop_chroma_v`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_chroma_pair_v(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    loop_chroma_v(cb, stride, alpha, beta, tc0);
    loop_chroma_v(cr, stride, alpha, beta, tc0);
}

/// See [`crate::Dsp::loop_chroma_pair_h`].
///
/// # Safety
/// Both planes as for [`loop_chroma_h`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_chroma_pair_h(cb: *mut u8, cr: *mut u8, stride: isize, alpha: i32, beta: i32, tc0: *const i8) {
    loop_chroma_h(cb, stride, alpha, beta, tc0);
    loop_chroma_h(cr, stride, alpha, beta, tc0);
}

/// See [`crate::Dsp::loop_chroma_intra_v`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_chroma_intra_v(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    let [p1, p0, q0, q1] = chroma_load_v(pix, stride);
    let (np0, nq0) = chroma_intra_core(p1, p0, q0, q1, alpha, beta);
    vst1_u8(pix.offset(-stride), vget_low_u8(np0));
    vst1_u8(pix, vget_low_u8(nq0));
}

/// See [`crate::Dsp::loop_chroma_intra_h`].
#[target_feature(enable = "neon")]
pub unsafe fn loop_chroma_intra_h(pix: *mut u8, stride: isize, alpha: i32, beta: i32) {
    let [p1, p0, q0, q1] = chroma_load_h(pix, stride);
    let (np0, nq0) = chroma_intra_core(p1, p0, q0, q1, alpha, beta);
    chroma_store_h(pix, stride, np0, nq0);
}
