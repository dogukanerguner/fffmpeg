//! NEON versions of the pixel kernels (AArch64, where NEON is always present).
//! Bit-exact with `pixel::scalar`; block sizes without a vector version fall back
//! to the reference.
use crate::frame::Plane;
use crate::pixel::{scalar, Edge};
use core::arch::aarch64::*;

/// Two rows of four samples in one vector.
///
/// # Safety
/// `p` and `p + stride` must be readable for 4 bytes.
#[inline(always)]
unsafe fn load4x2(p: *const u8, stride: usize) -> uint8x8_t {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let a = (p as *const u32).read_unaligned();
        let b = (p.add(stride) as *const u32).read_unaligned();
        vreinterpret_u8_u32(vset_lane_u32::<1>(b, vdup_n_u32(a)))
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
                    vst1q_u8(dst.add(y * ds), vrhaddq_u8(vld1q_u8(a.add(y * sa)), vld1q_u8(b.add(y * sb))));
                }
            }
            8 => {
                for y in 0..h {
                    vst1_u8(dst.add(y * ds), vrhadd_u8(vld1_u8(a.add(y * sa)), vld1_u8(b.add(y * sb))));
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
    // SAFETY: every load covers `w` samples of a row the caller vouches for. A 16-bit
    // lane accumulates at most 2 * 16 * 255.
    unsafe {
        match w {
            16 if h <= 16 => sad_n::<16, 1>(a, sa, [b], sb, h)[0],
            8 if h <= 16 => {
                let mut acc = vdupq_n_u16(0);
                for y in 0..h {
                    acc = vabal_u8(acc, vld1_u8(a.add(y * sa)), vld1_u8(b.add(y * sb)));
                }
                vaddlvq_u16(acc)
            }
            4 if h <= 16 && h.is_multiple_of(2) => {
                let mut acc = vdupq_n_u16(0);
                for y in (0..h).step_by(2) {
                    acc = vabal_u8(acc, load4x2(a.add(y * sa), sa), load4x2(b.add(y * sb), sb));
                }
                vaddlvq_u16(acc)
            }
            _ => scalar::sad(a, sa, b, sb, w, h),
        }
    }
}

/// # Safety
/// As `scalar::ssd`.
#[inline(always)]
pub unsafe fn ssd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: every load covers `w` samples of a row the caller vouches for.
    unsafe {
        match w {
            16 => {
                let mut acc = vdupq_n_u32(0);
                for y in 0..h {
                    let d = vabdq_u8(vld1q_u8(a.add(y * sa)), vld1q_u8(b.add(y * sb)));
                    acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(d), vget_low_u8(d)));
                    acc = vpadalq_u16(acc, vmull_high_u8(d, d));
                }
                vaddvq_u32(acc)
            }
            8 => {
                let mut acc = vdupq_n_u32(0);
                for y in 0..h {
                    let d = vabd_u8(vld1_u8(a.add(y * sa)), vld1_u8(b.add(y * sb)));
                    acc = vpadalq_u16(acc, vmull_u8(d, d));
                }
                vaddvq_u32(acc)
            }
            _ => scalar::ssd(a, sa, b, sb, w, h),
        }
    }
}

/// Vertical transform of four rows, lane by lane, lowest frequency first.
#[inline(always)]
unsafe fn vertical4(d: [int16x8_t; 4]) -> [int16x8_t; 4] {
    // SAFETY: register-only arithmetic.
    unsafe {
        let (s01, d01, s23, d23) =
            (vaddq_s16(d[0], d[1]), vsubq_s16(d[0], d[1]), vaddq_s16(d[2], d[3]), vsubq_s16(d[2], d[3]));
        [vaddq_s16(s01, s23), vsubq_s16(s01, s23), vaddq_s16(d01, d23), vsubq_s16(d01, d23)]
    }
}

/// Half the sum of the absolute Hadamard coefficients of the two 4x4 blocks whose
/// difference rows are `d` (eight lanes = two blocks side by side), per 32-bit lane pair.
#[inline(always)]
unsafe fn hadamard_8x4(d: [int16x8_t; 4]) -> uint16x8_t {
    // SAFETY: register-only arithmetic.
    unsafe { abs_rows(vertical4(d)) }
}

/// The rest of [`hadamard_8x4`] after [`vertical4`].
#[inline(always)]
unsafe fn abs_rows(r: [int16x8_t; 4]) -> uint16x8_t {
    // SAFETY: register-only arithmetic.
    unsafe {
        // Transpose each 4x4 so that vector `k` holds column `k` of both blocks.
        let (t0, t1) = (vtrn1q_s16(r[0], r[1]), vtrn2q_s16(r[0], r[1]));
        let (t2, t3) = (vtrn1q_s16(r[2], r[3]), vtrn2q_s16(r[2], r[3]));
        let w = |v| vreinterpretq_s32_s16(v);
        let c0 = vreinterpretq_s16_s32(vtrn1q_s32(w(t0), w(t2)));
        let c2 = vreinterpretq_s16_s32(vtrn2q_s32(w(t0), w(t2)));
        let c1 = vreinterpretq_s16_s32(vtrn1q_s32(w(t1), w(t3)));
        let c3 = vreinterpretq_s16_s32(vtrn2q_s32(w(t1), w(t3)));
        // The last butterfly's outputs `a + b` and `a - b` have absolute values that add
        // up to twice the larger one of `|a|` and `|b|`.
        let abs = |v| vreinterpretq_u16_s16(vabsq_s16(v));
        vaddq_u16(
            vmaxq_u16(abs(vaddq_s16(c0, c1)), abs(vaddq_s16(c2, c3))),
            vmaxq_u16(abs(vsubq_s16(c0, c1)), abs(vsubq_s16(c2, c3))),
        )
    }
}

/// SATD (halved, as `scalar::satd`) from the rows of difference that `row` returns for a
/// row and an eight sample wide column: two vectors for 16 samples, one for 8.
#[inline(always)]
unsafe fn satd_rows<const W: usize>(h: usize, row: impl Fn(usize) -> [int16x8_t; 2]) -> u32 {
    // SAFETY: register-only arithmetic.
    unsafe {
        let mut acc = vdupq_n_u32(0);
        for y in (0..h).step_by(4) {
            let r = [row(y), row(y + 1), row(y + 2), row(y + 3)];
            let mut s = hadamard_8x4([r[0][0], r[1][0], r[2][0], r[3][0]]);
            if W == 16 {
                // Each lane is at most 2 * 16 * 255.
                s = vaddq_u16(s, hadamard_8x4([r[0][1], r[1][1], r[2][1], r[3][1]]));
            }
            acc = vpadalq_u16(acc, s);
        }
        vaddvq_u32(acc)
    }
}

/// The difference of two rows of `W` samples.
#[inline(always)]
unsafe fn sub_row<const W: usize>(a: uint8x16_t, b: uint8x16_t) -> [int16x8_t; 2] {
    // SAFETY: register-only arithmetic.
    unsafe {
        let lo = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(a), vget_low_u8(b)));
        [lo, if W == 16 { vreinterpretq_s16_u16(vsubl_high_u8(a, b)) } else { lo }]
    }
}

/// `W` (8 or 16) samples in the low lanes.
///
/// # Safety
/// `p` must be readable for `W` bytes.
#[inline(always)]
unsafe fn load<const W: usize>(p: *const u8) -> uint8x16_t {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if W == 16 {
            vld1q_u8(p)
        } else {
            vcombine_u8(vld1_u8(p), vdup_n_u8(0))
        }
    }
}

/// # Safety
/// As `scalar::sad_n`, with `h` at most 16.
#[inline(always)]
pub unsafe fn sad_n<const W: usize, const N: usize>(
    src: *const u8,
    ss: usize,
    p: [*const u8; N],
    ps: usize,
    h: usize,
) -> [u32; N] {
    // SAFETY: every load covers `W` samples of a row the caller vouches for. A 16-bit
    // lane accumulates at most 2 * 16 * 255.
    unsafe {
        let mut acc = [vdupq_n_u16(0); N];
        for y in 0..h {
            if W == 16 {
                let s = vld1q_u8(src.add(y * ss));
                for i in 0..N {
                    acc[i] = vpadalq_u8(acc[i], vabdq_u8(s, vld1q_u8(p[i].add(y * ps))));
                }
            } else {
                let s = vld1_u8(src.add(y * ss));
                for i in 0..N {
                    acc[i] = vabal_u8(acc[i], s, vld1_u8(p[i].add(y * ps)));
                }
            }
        }
        acc.map(|a| vaddlvq_u16(a))
    }
}

/// # Safety
/// As `scalar::sad_avg`, with `h` at most 16.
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
        let mut acc = vdupq_n_u16(0);
        for y in 0..h {
            let m = vrhaddq_u8(load::<W>(a.add(y * ps)), load::<W>(b.add(y * ps)));
            acc = vpadalq_u8(acc, vabdq_u8(load::<W>(src.add(y * ss)), m));
        }
        vaddlvq_u16(acc)
    }
}

/// # Safety
/// As `scalar::satd_avg`.
#[inline(always)]
pub unsafe fn satd_avg<const W: usize>(
    src: *const u8,
    ss: usize,
    a: *const u8,
    b: *const u8,
    ps: usize,
    h: usize,
) -> u32 {
    // SAFETY: every load covers `W` samples of a row the caller vouches for.
    unsafe {
        satd_rows::<W>(h, |y| {
            let m = vrhaddq_u8(load::<W>(a.add(y * ps)), load::<W>(b.add(y * ps)));
            sub_row::<W>(load::<W>(src.add(y * ss)), m)
        })
    }
}

pub use satd as satd_base;

/// # Safety
/// As `scalar::satd`.
#[inline(always)]
pub unsafe fn satd(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: every load covers samples of rows the caller vouches for.
    unsafe {
        if w == 16 && h.is_multiple_of(4) {
            satd_rows::<16>(h, |y| sub_row::<16>(load::<16>(a.add(y * sa)), load::<16>(b.add(y * sb))))
        } else if w == 8 && h.is_multiple_of(4) {
            satd_rows::<8>(h, |y| sub_row::<8>(load::<8>(a.add(y * sa)), load::<8>(b.add(y * sb))))
        } else if w == 4 && h.is_multiple_of(4) {
            let mut acc = vdupq_n_u32(0);
            for y in (0..h).step_by(4) {
                let (pa, pb) = (a.add(y * sa), b.add(y * sb));
                // Both halves of the vector hold the same block: the total is doubled.
                let row = |k: usize| {
                    let x = vreinterpret_u8_u32(vdup_n_u32((pa.add(k * sa) as *const u32).read_unaligned()));
                    let z = vreinterpret_u8_u32(vdup_n_u32((pb.add(k * sb) as *const u32).read_unaligned()));
                    vreinterpretq_s16_u16(vsubl_u8(x, z))
                };
                acc = vpadalq_u16(acc, hadamard_8x4([row(0), row(1), row(2), row(3)]));
            }
            vaddvq_u32(acc) >> 1
        } else {
            scalar::satd(a, sa, b, sb, w, h)
        }
    }
}

/// # Safety
/// As `scalar::alive_quads`.
#[inline(always)]
pub unsafe fn alive_quads(src: *const u8, ss: usize, pred: *const u8, ps: usize, limit: [i16; 3]) -> u8 {
    // SAFETY: every load covers 16 samples of a row the caller vouches for.
    unsafe {
        let core = |d: [int16x8_t; 4]| {
            let (a, b) = (vaddq_s16(d[0], d[3]), vsubq_s16(d[0], d[3]));
            let (e, f) = (vaddq_s16(d[1], d[2]), vsubq_s16(d[1], d[2]));
            [vaddq_s16(a, e), vaddq_s16(vaddq_s16(b, b), f), vsubq_s16(a, e), vsubq_s16(b, vaddq_s16(f, f))]
        };
        // Limits along a column of coefficients, with an even and an odd row frequency.
        let l = |a: i16, b: i16| vreinterpretq_s16_s32(vdupq_n_s32((b as i32) << 16 | a as i32));
        let limits = [l(limit[0], limit[1]), l(limit[1], limit[2])];
        let beyond = |d: [int16x8_t; 4]| {
            let r = core(d);
            let (t0, t1) = (vtrn1q_s16(r[0], r[1]), vtrn2q_s16(r[0], r[1]));
            let (t2, t3) = (vtrn1q_s16(r[2], r[3]), vtrn2q_s16(r[2], r[3]));
            let w = |v| vreinterpretq_s32_s16(v);
            let c = core([
                vreinterpretq_s16_s32(vtrn1q_s32(w(t0), w(t2))),
                vreinterpretq_s16_s32(vtrn1q_s32(w(t1), w(t3))),
                vreinterpretq_s16_s32(vtrn2q_s32(w(t0), w(t2))),
                vreinterpretq_s16_s32(vtrn2q_s32(w(t1), w(t3))),
            ]);
            let even = vmaxq_s16(vabsq_s16(c[0]), vabsq_s16(c[2]));
            let odd = vmaxq_s16(vabsq_s16(c[1]), vabsq_s16(c[3]));
            vorrq_u16(vcgtq_s16(even, limits[0]), vcgtq_s16(odd, limits[1]))
        };
        let mut out = 0;
        for half in 0..2 {
            let mut any = [vdupq_n_u16(0); 2];
            for y in [8 * half, 8 * half + 4] {
                let d = [0, 1, 2, 3]
                    .map(|k| sub_row::<16>(vld1q_u8(src.add((y + k) * ss)), vld1q_u8(pred.add((y + k) * ps))));
                for i in 0..2 {
                    any[i] = vorrq_u16(any[i], beyond([d[0][i], d[1][i], d[2][i], d[3][i]]));
                }
            }
            for i in 0..2 {
                out |= ((vmaxvq_u16(any[i]) != 0) as u8) << (2 * half + i);
            }
        }
        out
    }
}

/// The transform of the four lanes of each half, lowest frequency first.
#[inline(always)]
unsafe fn horizontal4(v: int16x8_t) -> int16x8_t {
    // SAFETY: register-only arithmetic.
    unsafe {
        let (a, b) = (vtrn1q_s16(v, v), vtrn2q_s16(v, v));
        let u = vreinterpretq_s32_s16(vtrn1q_s16(vaddq_s16(a, b), vsubq_s16(a, b)));
        let (a, b) = (vreinterpretq_s16_s32(vtrn1q_s32(u, u)), vreinterpretq_s16_s32(vtrn2q_s32(u, u)));
        let w = |v| vreinterpretq_s32_s16(v);
        vreinterpretq_s16_s32(vtrn1q_s32(w(vaddq_s16(a, b)), w(vsubq_s16(a, b))))
    }
}

/// # Safety
/// As `scalar::satd_intra`.
#[inline(always)]
pub unsafe fn satd_intra<const N: usize>(src: *const u8, ss: usize, e: &Edge) -> [u32; 4] {
    // SAFETY: every load covers 4 or 8 samples of the block or of the edge.
    unsafe {
        let zero = vdupq_n_s16(0);
        // Four times the transform of the samples above, for two blocks each: they are the
        // coefficients of the first row. Those of the first column come from the left.
        // A 4x4 block fills both halves, so that everything counts twice.
        let load = |p: *const u8| {
            let v = if N == 4 { vreinterpret_u8_u32(vld1_dup_u32(p as *const u32)) } else { vld1_u8(p) };
            vreinterpretq_s16_u16(vmovl_u8(v))
        };
        let row = |x: usize| horizontal4(vshlq_n_s16::<2>(load(e.top.as_ptr().add(x))));
        let top = [row(0), row(N.saturating_sub(8))];
        let first = vreinterpretq_u16_u64(vdupq_n_u64(0xffff));
        let top_ac = top.map(|t| vbslq_s16(first, zero, t));
        let dc = vreinterpretq_s16_s32(vsetq_lane_s32::<0>(0x0010_0010 * e.dc as i32, vdupq_n_s32(0)));
        let mut total = vdupq_n_u32(0);
        // What the prediction changes: the sum of `|c - p| - |c|`.
        let mut change = [vdupq_n_s32(0); 4];
        let mut add = |k: usize, c: int16x8_t, abs: int16x8_t, p: int16x8_t| {
            change[k] = vpadalq_s16(change[k], vsubq_s16(vabdq_s16(c, p), abs));
        };
        for y in (0..N).step_by(4) {
            let l = |k: usize| 4 * e.left[y + k] as i16;
            let (a, b, c, d) = (l(0) + l(1), l(2) + l(3), l(0) - l(1), l(2) - l(3));
            let (a, b, c, d) = (a + b, a - b, c + d, c - d);
            let left = vld1q_s16([a, a, b, b, c, c, d, d].as_ptr());
            for x in (0..N).step_by(8) {
                let s = |k: usize| load(src.add((y + k) * ss + x));
                let r = vertical4([s(0), s(1), s(2), s(3)]);
                total = vpadalq_u16(total, abs_rows(r));
                let row = horizontal4(r[0]);
                let col = vpaddq_s16(vpaddq_s16(r[0], r[1]), vpaddq_s16(r[2], r[3]));
                let (arow, acol) = (vabsq_s16(row), vabsq_s16(col));
                let t = top[x / 8];
                add(0, col, acol, dc);
                add(1, row, arow, t);
                add(2, col, acol, left);
                add(3, row, arow, top_ac[x / 8]);
                let g = a - 16 * e.corner as i16;
                let l = vsetq_lane_s16::<0>(g + vgetq_lane_s16::<0>(t), left);
                add(3, col, acol, vsetq_lane_s16::<1>(g + vgetq_lane_s16::<4>(t), l));
            }
        }
        let total = vaddvq_u32(total) as i32;
        change.map(|c| (total + (vaddvq_s32(c) >> 1)) as u32 >> (N == 4) as u32)
    }
}

#[inline(always)]
unsafe fn hadamard8(d: [int16x8_t; 8]) -> [int16x8_t; 8] {
    // SAFETY: register-only arithmetic.
    unsafe {
        let a = [
            vaddq_s16(d[0], d[1]),
            vsubq_s16(d[0], d[1]),
            vaddq_s16(d[2], d[3]),
            vsubq_s16(d[2], d[3]),
            vaddq_s16(d[4], d[5]),
            vsubq_s16(d[4], d[5]),
            vaddq_s16(d[6], d[7]),
            vsubq_s16(d[6], d[7]),
        ];
        let b = [
            vaddq_s16(a[0], a[2]),
            vaddq_s16(a[1], a[3]),
            vsubq_s16(a[0], a[2]),
            vsubq_s16(a[1], a[3]),
            vaddq_s16(a[4], a[6]),
            vaddq_s16(a[5], a[7]),
            vsubq_s16(a[4], a[6]),
            vsubq_s16(a[5], a[7]),
        ];
        [
            vaddq_s16(b[0], b[4]),
            vaddq_s16(b[1], b[5]),
            vaddq_s16(b[2], b[6]),
            vaddq_s16(b[3], b[7]),
            vsubq_s16(b[0], b[4]),
            vsubq_s16(b[1], b[5]),
            vsubq_s16(b[2], b[6]),
            vsubq_s16(b[3], b[7]),
        ]
    }
}

/// # Safety
/// As `scalar::sa8d8`.
#[inline(always)]
pub unsafe fn sa8d8(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
    // SAFETY: eight rows of eight samples are readable per the caller. One transform
    // pass reaches at most 8 * 255, two passes 64 * 255, which fits 16 bits.
    unsafe {
        let row = |k: usize| vreinterpretq_s16_u16(vsubl_u8(vld1_u8(a.add(k * sa)), vld1_u8(b.add(k * sb))));
        let r = hadamard8([row(0), row(1), row(2), row(3), row(4), row(5), row(6), row(7)]);
        // Transpose.
        let mut t = [vdupq_n_s16(0); 8];
        for i in 0..4 {
            t[2 * i] = vtrn1q_s16(r[2 * i], r[2 * i + 1]);
            t[2 * i + 1] = vtrn2q_s16(r[2 * i], r[2 * i + 1]);
        }
        let w = |v| vreinterpretq_s32_s16(v);
        let mut u = [vdupq_n_s32(0); 8];
        for i in 0..2 {
            u[4 * i] = vtrn1q_s32(w(t[4 * i]), w(t[4 * i + 2]));
            u[4 * i + 2] = vtrn2q_s32(w(t[4 * i]), w(t[4 * i + 2]));
            u[4 * i + 1] = vtrn1q_s32(w(t[4 * i + 1]), w(t[4 * i + 3]));
            u[4 * i + 3] = vtrn2q_s32(w(t[4 * i + 1]), w(t[4 * i + 3]));
        }
        let q = |v| vreinterpretq_s64_s32(v);
        let mut c = [vdupq_n_s16(0); 8];
        for i in 0..4 {
            c[i] = vreinterpretq_s16_s64(vtrn1q_s64(q(u[i]), q(u[i + 4])));
            c[i + 4] = vreinterpretq_s16_s64(vtrn2q_s64(q(u[i]), q(u[i + 4])));
        }
        let o = hadamard8(c);
        let mut acc = vdupq_n_u32(0);
        for v in o {
            acc = vpadalq_u16(acc, vreinterpretq_u16_s16(vabsq_s16(v)));
        }
        (vaddvq_u32(acc) + 2) >> 2
    }
}

/// # Safety
/// As `scalar::var_sums`.
#[inline(always)]
pub unsafe fn var_sums(a: *const u8, sa: usize, w: usize, h: usize) -> (u32, u32) {
    // SAFETY: every load covers `w` samples of a row the caller vouches for.
    unsafe {
        match w {
            16 => {
                let (mut s, mut ss) = (vdupq_n_u32(0), vdupq_n_u32(0));
                for y in 0..h {
                    let x = vld1q_u8(a.add(y * sa));
                    s = vpadalq_u16(s, vpaddlq_u8(x));
                    ss = vpadalq_u16(ss, vmull_u8(vget_low_u8(x), vget_low_u8(x)));
                    ss = vpadalq_u16(ss, vmull_high_u8(x, x));
                }
                (vaddvq_u32(s), vaddvq_u32(ss))
            }
            8 => {
                let (mut s, mut ss) = (vdupq_n_u32(0), vdupq_n_u32(0));
                for y in 0..h {
                    let x = vld1_u8(a.add(y * sa));
                    s = vpadalq_u16(s, vmovl_u8(x));
                    ss = vpadalq_u16(ss, vmull_u8(x, x));
                }
                (vaddvq_u32(s), vaddvq_u32(ss))
            }
            _ => scalar::var_sums(a, sa, w, h),
        }
    }
}

/// See `scalar::hpel_filter`.
pub fn hpel_filter(planes: &[Plane; 4], y0: isize, y1: isize) {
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
            let src = p.at(x0, y) as *const u8;
            let dh = planes[1].at(x0, y);
            let dv = planes[2].at(x0, y);
            let dc = planes[3].at(x0, y);
            // ---- vertical pass into `mid`, entries `0 .. n + 5` for columns `-2 .. n + 3`
            let total = n + 5;
            let mut i = 0usize;
            while i + 16 <= total {
                let s = src.offset(i as isize - 2);
                let r = |k: isize| vld1q_u8(s.offset(k * stride));
                let (a, b, c, d, e, f) = (r(-2), r(-1), r(0), r(1), r(2), r(3));
                let half = |a: uint8x8_t, b: uint8x8_t, c: uint8x8_t, d: uint8x8_t, e: uint8x8_t, f: uint8x8_t| {
                    let af = vaddl_u8(a, f);
                    let be = vaddl_u8(b, e);
                    let cd = vaddl_u8(c, d);
                    // af - 5 be + 20 cd, modulo 2^16 (the true value fits 16 signed bits).
                    let v = vmlaq_n_u16(vmlsq_n_u16(af, be, 5), cd, 20);
                    vreinterpretq_s16_u16(v)
                };
                let lo = half(
                    vget_low_u8(a),
                    vget_low_u8(b),
                    vget_low_u8(c),
                    vget_low_u8(d),
                    vget_low_u8(e),
                    vget_low_u8(f),
                );
                let hi = half(
                    vget_high_u8(a),
                    vget_high_u8(b),
                    vget_high_u8(c),
                    vget_high_u8(d),
                    vget_high_u8(e),
                    vget_high_u8(f),
                );
                vst1q_s16(mid.as_mut_ptr().add(i), lo);
                vst1q_s16(mid.as_mut_ptr().add(i + 8), hi);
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
            let mut x = 0usize;
            while x + 16 <= n {
                let s = src.add(x);
                let r = |k: isize| vld1q_u8(s.offset(k));
                let (a, b, c, d, e, f) = (r(-2), r(-1), r(0), r(1), r(2), r(3));
                let half = |a: uint8x8_t, b: uint8x8_t, c: uint8x8_t, d: uint8x8_t, e: uint8x8_t, f: uint8x8_t| {
                    let v = vmlaq_n_u16(vmlsq_n_u16(vaddl_u8(a, f), vaddl_u8(b, e), 5), vaddl_u8(c, d), 20);
                    vqrshrun_n_s16::<5>(vreinterpretq_s16_u16(v))
                };
                let lo = half(
                    vget_low_u8(a),
                    vget_low_u8(b),
                    vget_low_u8(c),
                    vget_low_u8(d),
                    vget_low_u8(e),
                    vget_low_u8(f),
                );
                let hi = half(
                    vget_high_u8(a),
                    vget_high_u8(b),
                    vget_high_u8(c),
                    vget_high_u8(d),
                    vget_high_u8(e),
                    vget_high_u8(f),
                );
                vst1q_u8(dh.add(x), vcombine_u8(lo, hi));
                let m = mid.as_ptr().add(x);
                let v0 = vqrshrun_n_s16::<5>(vld1q_s16(m.add(2)));
                let v1 = vqrshrun_n_s16::<5>(vld1q_s16(m.add(10)));
                vst1q_u8(dv.add(x), vcombine_u8(v0, v1));
                let centre = |m: *const i16| {
                    let l = |k: usize| vld1q_s16(m.add(k));
                    let (a, b, c, d, e, f) = (l(0), l(1), l(2), l(3), l(4), l(5));
                    let part = |a: int16x4_t, b: int16x4_t, c: int16x4_t, d: int16x4_t, e: int16x4_t, f: int16x4_t| {
                        let af = vaddl_s16(a, f);
                        let be = vaddl_s16(b, e);
                        let cd = vaddl_s16(c, d);
                        let v = vmlaq_n_s32(vmlsq_n_s32(af, be, 5), cd, 20);
                        vqrshrun_n_s32::<10>(v)
                    };
                    let lo = part(
                        vget_low_s16(a),
                        vget_low_s16(b),
                        vget_low_s16(c),
                        vget_low_s16(d),
                        vget_low_s16(e),
                        vget_low_s16(f),
                    );
                    let hi = part(
                        vget_high_s16(a),
                        vget_high_s16(b),
                        vget_high_s16(c),
                        vget_high_s16(d),
                        vget_high_s16(e),
                        vget_high_s16(f),
                    );
                    vqmovn_u16(vcombine_u16(lo, hi))
                };
                vst1q_u8(dc.add(x), vcombine_u8(centre(m), centre(m.add(8))));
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

/// One dimension of the 4x4 forward core transform on four vectors.
#[inline(always)]
unsafe fn fwd4(d: [int16x4_t; 4]) -> [int16x4_t; 4] {
    // SAFETY: NEON is always available on AArch64.
    unsafe {
        let a0 = vadd_s16(d[0], d[3]);
        let a1 = vadd_s16(d[1], d[2]);
        let a2 = vsub_s16(d[1], d[2]);
        let a3 = vsub_s16(d[0], d[3]);
        [vadd_s16(a0, a1), vadd_s16(vshl_n_s16::<1>(a3), a2), vsub_s16(a0, a1), vsub_s16(a3, vshl_n_s16::<1>(a2))]
    }
}

#[inline(always)]
unsafe fn transpose4(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
    // SAFETY: NEON is always available on AArch64.
    unsafe {
        let t0 = vtrn_s16(r[0], r[1]);
        let t1 = vtrn_s16(r[2], r[3]);
        let u0 = vtrn_s32(vreinterpret_s32_s16(t0.0), vreinterpret_s32_s16(t1.0));
        let u1 = vtrn_s32(vreinterpret_s32_s16(t0.1), vreinterpret_s32_s16(t1.1));
        [vreinterpret_s16_s32(u0.0), vreinterpret_s16_s32(u1.0), vreinterpret_s16_s32(u0.1), vreinterpret_s16_s32(u1.1)]
    }
}

/// # Safety
/// As `scalar::sub_dct4`.
#[inline(always)]
pub unsafe fn sub_dct4(src: *const u8, ss: usize, pred: *const u8, ps: usize, out: *mut i16) {
    // SAFETY: four rows of four samples are read from each block and sixteen values
    // are written, as the caller guarantees.
    unsafe {
        let row = |y: usize| {
            let a = vreinterpret_u8_u32(vdup_n_u32((src.add(y * ss) as *const u32).read_unaligned()));
            let b = vreinterpret_u8_u32(vdup_n_u32((pred.add(y * ps) as *const u32).read_unaligned()));
            vget_low_s16(vreinterpretq_s16_u16(vsubl_u8(a, b)))
        };
        let rows = [row(0), row(1), row(2), row(3)];
        // Columns as vectors: the transform across them is the horizontal pass.
        let h = transpose4(fwd4(transpose4(rows)));
        let v = fwd4(h);
        vst1q_s16(out, vcombine_s16(v[0], v[1]));
        vst1q_s16(out.add(8), vcombine_s16(v[2], v[3]));
    }
}

/// As `scalar::quant16`.
#[inline(always)]
pub fn quant16(coef: &mut [i16; 16], mf: &[u16; 16], bias: u32, shift: u32) -> u32 {
    // SAFETY: both arrays hold sixteen values; NEON is always available on AArch64.
    unsafe {
        let (vb, vs, vmax) = (vdupq_n_u32(bias), vdupq_n_s32(-(shift as i32)), vdupq_n_u32(2047));
        let mut nz = 0u32;
        for i in 0..2 {
            let c = vld1q_s16(coef.as_ptr().add(8 * i));
            let m = vld1q_u16(mf.as_ptr().add(8 * i));
            let a = vreinterpretq_u16_s16(vabsq_s16(c));
            let lo = vminq_u32(vshlq_u32(vaddq_u32(vmull_u16(vget_low_u16(a), vget_low_u16(m)), vb), vs), vmax);
            let hi = vminq_u32(vshlq_u32(vaddq_u32(vmull_high_u16(a, m), vb), vs), vmax);
            let l = vreinterpretq_s16_u16(vcombine_u16(vmovn_u32(lo), vmovn_u32(hi)));
            let sign = vshrq_n_s16::<15>(c);
            vst1q_s16(coef.as_mut_ptr().add(8 * i), vsubq_s16(veorq_s16(l, sign), sign));
            nz += vaddvq_u16(vshrq_n_u16::<15>(vtstq_s16(l, l))) as u32;
        }
        nz
    }
}

/// # Safety
/// As `scalar::sub_dct4x4`.
#[inline(always)]
pub unsafe fn sub_dct4x4(src: *const u8, ss: usize, pred: *const u8, ps: usize, out: *mut i16) {
    // SAFETY: eight rows of eight samples are read from each block and 64 values are
    // written, as the caller guarantees.
    unsafe {
        let fwd = |d: [int16x8_t; 4]| {
            let a0 = vaddq_s16(d[0], d[3]);
            let a1 = vaddq_s16(d[1], d[2]);
            let a2 = vsubq_s16(d[1], d[2]);
            let a3 = vsubq_s16(d[0], d[3]);
            [
                vaddq_s16(a0, a1),
                vaddq_s16(vshlq_n_s16::<1>(a3), a2),
                vsubq_s16(a0, a1),
                vsubq_s16(a3, vshlq_n_s16::<1>(a2)),
            ]
        };
        // Transposes the 4x4 matrices in the low and in the high halves.
        let transpose = |r: [int16x8_t; 4]| {
            let t0 = vtrnq_s16(r[0], r[1]);
            let t1 = vtrnq_s16(r[2], r[3]);
            let u0 = vtrnq_s32(vreinterpretq_s32_s16(t0.0), vreinterpretq_s32_s16(t1.0));
            let u1 = vtrnq_s32(vreinterpretq_s32_s16(t0.1), vreinterpretq_s32_s16(t1.1));
            [
                vreinterpretq_s16_s32(u0.0),
                vreinterpretq_s16_s32(u1.0),
                vreinterpretq_s16_s32(u0.1),
                vreinterpretq_s16_s32(u1.1),
            ]
        };
        for half in 0..2 {
            let row = |y: usize| {
                let y = 4 * half + y;
                vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src.add(y * ss)), vld1_u8(pred.add(y * ps))))
            };
            let v = fwd(transpose(fwd(transpose([row(0), row(1), row(2), row(3)]))));
            let o = out.add(32 * half);
            vst1q_s16(o, vcombine_s16(vget_low_s16(v[0]), vget_low_s16(v[1])));
            vst1q_s16(o.add(8), vcombine_s16(vget_low_s16(v[2]), vget_low_s16(v[3])));
            vst1q_s16(o.add(16), vcombine_s16(vget_high_s16(v[0]), vget_high_s16(v[1])));
            vst1q_s16(o.add(24), vcombine_s16(vget_high_s16(v[2]), vget_high_s16(v[3])));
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
        for x in (0..n).step_by(16) {
            let part = |x: usize| {
                let s = vpadalq_u8(vpaddlq_u8(vld1q_u8(a.add(x))), vld1q_u8(b.add(x)));
                vrshrn_n_u16::<2>(s)
            };
            vst1q_u8(dst.add(x), vcombine_u8(part(2 * x), part(2 * x + 16)));
        }
    }
}

/// See `pixel::nonzero16`.
#[inline(always)]
pub fn nonzero16(v: &[i16; 16]) -> u32 {
    static BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: the array holds two vectors; NEON is part of the arm64 baseline.
    unsafe {
        let (a, b) = (vld1q_s16(v.as_ptr()), vld1q_s16(v.as_ptr().add(8)));
        let set = vcombine_u8(vmovn_u16(vtstq_s16(a, a)), vmovn_u16(vtstq_s16(b, b)));
        let m = vandq_u8(set, vld1q_u8(BITS.as_ptr()));
        let m = vpaddq_u8(m, m);
        let m = vpaddq_u8(m, m);
        let m = vpaddq_u8(m, m);
        vgetq_lane_u16::<0>(vreinterpretq_u16_u8(m)) as u32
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
            let mut acc = vdupq_n_u16(0);
            for y in 8 * half..8 * half + 8 {
                acc = vpadalq_u8(acc, vabdq_u8(vld1q_u8(a.add(y * sa)), vld1q_u8(b.add(y * sb))));
            }
            out[2 * half] = vaddv_u16(vget_low_u16(acc)) as u32;
            out[2 * half + 1] = vaddv_u16(vget_high_u16(acc)) as u32;
        }
        out
    }
}
