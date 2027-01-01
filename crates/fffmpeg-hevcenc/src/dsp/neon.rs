//! The kernels of [`super`] with NEON.
//!
//! Most take a block in stripes of 16, 8 and 4 columns, and leave 2 to the scalar code.
use super::{scalar, Edge, Px};
use fffmpeg_hevc::kernels::{Edges, DCT};
use std::arch::aarch64::*;

// SAFETY (all `unsafe` functions): blocks are as the caller of the function in `super` has promised;
// NEON is part of arm64, and the dot products are asked for.

/// Calls for the stripes of a block: their first column and width.
#[inline(always)]
fn stripes(w: usize, mut f: impl FnMut(usize, usize)) {
    for x in (0..w & !15).step_by(16) {
        f(x, 16);
    }
    for n in [8, 4, 2] {
        if w & n != 0 {
            f(w & !(2 * n - 1), n);
        }
    }
}

#[inline(always)]
unsafe fn four(p: *const u8) -> uint8x8_t {
    unsafe { vreinterpret_u8_u32(vdup_n_u32(p.cast::<u32>().read_unaligned())) }
}

#[inline]
pub unsafe fn sad<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    unsafe {
        if P::EIGHT {
            sad_bytes(a.cast(), sa, b.cast(), sb, w, h)
        } else {
            sad_words(a.cast(), sa, b.cast(), sb, w, h)
        }
    }
}

#[inline(always)]
unsafe fn sad_bytes(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    stripes(w, |x, n| unsafe {
        let (a, b) = (a.add(x), b.add(x));
        if n == 2 {
            sum += scalar::sad(a, sa, b, sb, 2, h);
            return;
        }
        // (64 rows of 2 * 255 are within 16 bits)
        let mut s = vdupq_n_u16(0);
        for y in 0..h {
            let (p, q) = (a.add(y * sa), b.add(y * sb));
            s = match n {
                16 => vpadalq_u8(s, vabdq_u8(vld1q_u8(p), vld1q_u8(q))),
                8 => vabal_u8(s, vld1_u8(p), vld1_u8(q)),
                // (with four zeros)
                _ => vabal_u8(s, lone(p), lone(q)),
            };
        }
        sum += vaddlvq_u16(s);
    });
    sum
}

/// Four bytes and four zeros.
#[inline(always)]
unsafe fn lone(p: *const u8) -> uint8x8_t {
    unsafe { vreinterpret_u8_u32(vset_lane_u32::<0>(p.cast::<u32>().read_unaligned(), vdup_n_u32(0))) }
}

#[inline(always)]
unsafe fn sad_words(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    stripes(w, |x, n| unsafe {
        let (a, b) = (a.add(x), b.add(x));
        if n == 2 {
            sum += scalar::sad(a, sa, b, sb, 2, h);
            return;
        }
        let mut s = vdupq_n_u32(0);
        for y in 0..h {
            let (p, q) = (a.add(y * sa), b.add(y * sb));
            s = match n {
                16 => {
                    let d = |i| vabdq_u16(vld1q_u16(p.add(i)), vld1q_u16(q.add(i)));
                    vpadalq_u16(s, vaddq_u16(d(0), d(8)))
                }
                8 => vpadalq_u16(s, vabdq_u16(vld1q_u16(p), vld1q_u16(q))),
                _ => vabal_u16(s, vld1_u16(p), vld1_u16(q)),
            };
        }
        sum += vaddvq_u32(s);
    });
    sum
}

#[inline]
pub unsafe fn sad_x4<P: Px>(a: *const P, sa: usize, b: [*const P; 4], sb: usize, w: usize, h: usize) -> [u32; 4] {
    if !P::EIGHT || w % 16 != 0 && w != 8 {
        return b.map(|b| unsafe { sad(a, sa, b, sb, w, h) });
    }
    let (a, b): (*const u8, [*const u8; 4]) = (a.cast(), b.map(|b| b.cast()));
    unsafe {
        let mut sum = vdupq_n_u32(0);
        let all = |s: [uint16x8_t; 4]| {
            let (p, q) = (vpaddq_u16(s[0], s[1]), vpaddq_u16(s[2], s[3]));
            (p, q)
        };
        if w == 8 {
            let mut s = [vdupq_n_u16(0); 4];
            for y in 0..h {
                let p = vld1_u8(a.add(y * sa));
                for i in 0..4 {
                    s[i] = vabal_u8(s[i], p, vld1_u8(b[i].add(y * sb)));
                }
            }
            let (p, q) = all(s);
            sum = vpadalq_u16(sum, vpaddq_u16(p, q));
        }
        for x in (0..w & !15).step_by(16) {
            let mut s = [vdupq_n_u16(0); 4];
            for y in 0..h {
                let p = vld1q_u8(a.add(y * sa + x));
                for i in 0..4 {
                    s[i] = vpadalq_u8(s[i], vabdq_u8(p, vld1q_u8(b[i].add(y * sb + x))));
                }
            }
            // (sums of a stripe of 64 rows need 18 bits)
            let [s0, s1, s2, s3] = s.map(|s| vpaddlq_u16(s));
            sum = vaddq_u32(sum, vpaddq_u32(vpaddq_u32(s0, s1), vpaddq_u32(s2, s3)));
        }
        let mut out = [0; 4];
        vst1q_u32(out.as_mut_ptr(), sum);
        out
    }
}

#[inline]
pub unsafe fn sad_mean<P: Px>(a: *const P, sa: usize, b: [*const P; 2], sb: [usize; 2], w: usize, h: usize) -> u32 {
    let mut sum = 0;
    stripes(w, |x, n| unsafe {
        let (a, b) = (a.add(x), b.map(|b| b.add(x)));
        if n == 2 {
            sum += scalar::sad_mean(a, sa, b, sb, 2, h);
            return;
        }
        let mut s = vdupq_n_u32(0);
        for y in 0..h {
            let (p, q, r) = (a.add(y * sa), b[0].add(y * sb[0]), b[1].add(y * sb[1]));
            if P::EIGHT {
                let (p, q, r): (*const u8, *const u8, *const u8) = (p.cast(), q.cast(), r.cast());
                s = vpadalq_u16(
                    s,
                    match n {
                        16 => vpaddlq_u8(vabdq_u8(vld1q_u8(p), vrhaddq_u8(vld1q_u8(q), vld1q_u8(r)))),
                        8 => vabdl_u8(vld1_u8(p), vrhadd_u8(vld1_u8(q), vld1_u8(r))),
                        // (the four are there twice)
                        _ => {
                            let d = vabdl_u8(four(p), vrhadd_u8(four(q), four(r)));
                            vcombine_u16(vget_low_u16(d), vdup_n_u16(0))
                        }
                    },
                );
            } else {
                let (p, q, r): (*const u16, *const u16, *const u16) = (p.cast(), q.cast(), r.cast());
                let d = |i| vabdq_u16(vld1q_u16(p.add(i)), vrhaddq_u16(vld1q_u16(q.add(i)), vld1q_u16(r.add(i))));
                s = match n {
                    16 => vpadalq_u16(s, vaddq_u16(d(0), d(8))),
                    8 => vpadalq_u16(s, d(0)),
                    _ => vabal_u16(s, vld1_u16(p), vrhadd_u16(vld1_u16(q), vld1_u16(r))),
                };
            }
        }
        sum += vaddvq_u32(s);
    });
    sum
}

#[inline]
pub unsafe fn sse<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 {
    unsafe {
        if P::EIGHT {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                sse_dot(a.cast(), sa, b.cast(), sb, w, h)
            } else {
                sse_bytes(a.cast(), sa, b.cast(), sb, w, h)
            }
        } else {
            sse_words(a.cast(), sa, b.cast(), sb, w, h)
        }
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn sse_dot(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u64 {
    let mut sum = 0;
    for (x, n) in [(0, w & !15), (w & !15, w & 15)].into_iter().filter(|s| s.1 > 0) {
        // SAFETY: by the caller.
        unsafe {
            let (a, b) = (a.add(x), b.add(x));
            if n < 16 {
                sum += sse_bytes(a, sa, b, sb, n, h);
                continue;
            }
            let mut s = vdupq_n_u32(0);
            for y in 0..h {
                for x in (0..n).step_by(16) {
                    let d = vabdq_u8(vld1q_u8(a.add(y * sa + x)), vld1q_u8(b.add(y * sb + x)));
                    s = vdotq_u32(s, d, d);
                }
            }
            sum += vaddlvq_u32(s);
        }
    }
    sum
}

#[inline(always)]
unsafe fn sse_bytes(a: *const u8, sa: usize, b: *const u8, sb: usize, w: usize, h: usize) -> u64 {
    let mut sum = 0;
    stripes(w, |x, n| unsafe {
        let (a, b) = (a.add(x), b.add(x));
        if n == 2 {
            sum += scalar::sse(a, sa, b, sb, 2, h);
            return;
        }
        let mut s = vdupq_n_u32(0);
        for y in 0..h {
            let (p, q) = (a.add(y * sa), b.add(y * sb));
            if n == 16 {
                let d = vabdq_u8(vld1q_u8(p), vld1q_u8(q));
                s = vpadalq_u16(s, vmull_u8(vget_low_u8(d), vget_low_u8(d)));
                s = vpadalq_u16(s, vmull_high_u8(d, d));
            } else if n == 8 {
                let d = vabd_u8(vld1_u8(p), vld1_u8(q));
                s = vpadalq_u16(s, vmull_u8(d, d));
            } else {
                let d = vabdl_u8(four(p), four(q));
                s = vmlal_u16(s, vget_low_u16(d), vget_low_u16(d));
            }
        }
        sum += vaddlvq_u32(s);
    });
    sum
}

#[inline(always)]
unsafe fn sse_words(a: *const u16, sa: usize, b: *const u16, sb: usize, w: usize, h: usize) -> u64 {
    // SAFETY: by the caller.
    unsafe {
        // (compilers do well with the plain loop where there is more than one register)
        if w != 4 {
            return scalar::sse(a, sa, b, sb, w, h);
        }
        let mut s = vdupq_n_u32(0);
        for y in 0..h {
            let d = vabd_u16(vld1_u16(a.add(y * sa)), vld1_u16(b.add(y * sb)));
            s = vmlal_u16(s, d, d);
        }
        vaddlvq_u32(s)
    }
}

#[inline]
pub fn sse_i16(a: &[i16], b: &[i16]) -> u64 {
    // SAFETY: sixteen elements each.
    unsafe {
        let mut s = [vdupq_n_u64(0); 4];
        for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
            for i in 0..2 {
                let (a, b) = (vld1q_s16(a.as_ptr().add(8 * i)), vld1q_s16(b.as_ptr().add(8 * i)));
                // (a difference has 16 bits without its sign)
                let d = vreinterpretq_u16_s16(vabdq_s16(a, b));
                s[2 * i] = vpadalq_u32(s[2 * i], vmull_u16(vget_low_u16(d), vget_low_u16(d)));
                s[2 * i + 1] = vpadalq_u32(s[2 * i + 1], vmull_high_u16(d, d));
            }
        }
        vaddvq_u64(vaddq_u64(vaddq_u64(s[0], s[1]), vaddq_u64(s[2], s[3])))
    }
}

#[inline]
pub unsafe fn moments<P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> (u32, u64) {
    let (mut sum, mut squares) = (0, 0);
    stripes(w, |x, n| unsafe {
        let a = a.add(x);
        if n < 8 {
            let (s, q) = scalar::moments(a, sa, n, h);
            (sum, squares) = (sum + s, squares + q);
            return;
        }
        let (mut s, mut q) = (vdupq_n_u32(0), vdupq_n_u32(0));
        for y in 0..h {
            let p = a.add(y * sa);
            for i in (0..n).step_by(8) {
                let v =
                    if P::EIGHT { vmovl_u8(vld1_u8(p.cast::<u8>().add(i))) } else { vld1q_u16(p.cast::<u16>().add(i)) };
                s = vpadalq_u16(s, v);
                q = vmlal_u16(vmlal_high_u16(q, v, v), vget_low_u16(v), vget_low_u16(v));
            }
        }
        (sum, squares) = (sum + vaddvq_u32(s), squares + vaddlvq_u32(q));
    });
    (sum, squares)
}

type V = int16x8_t;

/// Sum and difference.
#[inline(always)]
unsafe fn cross(a: V, b: V) -> (V, V) {
    unsafe { (vaddq_s16(a, b), vsubq_s16(a, b)) }
}

/// The Hadamard transform of the columns.
#[inline(always)]
unsafe fn down(r: [V; 8]) -> [V; 8] {
    unsafe {
        let ((a, e), (b, f), (c, g), (d, h)) =
            (cross(r[0], r[4]), cross(r[1], r[5]), cross(r[2], r[6]), cross(r[3], r[7]));
        let ((a, c), (b, d), (e, g), (f, h)) = (cross(a, c), cross(b, d), cross(e, g), cross(f, h));
        let ((a, b), (c, d), (e, f), (g, h)) = (cross(a, b), cross(c, d), cross(e, f), cross(g, h));
        [a, b, c, d, e, f, g, h]
    }
}

/// Half the sum of absolute values after the transform of the rows: |a + b| + |a - b| is twice the larger
/// one of |a| and |b|, which leaves the last stage out, and with it the 16th bit for samples of 10 bits.
#[inline(always)]
unsafe fn across(r: [V; 8]) -> u32 {
    unsafe {
        let mut s = vdupq_n_u32(0);
        for i in [0, 2, 4, 6] {
            let (a, b) = (r[i], r[i + 1]);
            let (a, b) = cross(vtrn1q_s16(a, b), vtrn2q_s16(a, b));
            let (a, b) = (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b));
            let (a, b) = cross(vreinterpretq_s16_s32(vtrn1q_s32(a, b)), vreinterpretq_s16_s32(vtrn2q_s32(a, b)));
            let (a, b) = (vreinterpretq_s64_s16(vabsq_s16(a)), vreinterpretq_s64_s16(vabsq_s16(b)));
            let (a, b) = (vreinterpretq_u16_s64(vtrn1q_s64(a, b)), vreinterpretq_u16_s64(vtrn2q_s64(a, b)));
            s = vpadalq_u16(s, vmaxq_u16(a, b));
        }
        vaddvq_u32(s)
    }
}

/// Are all differences within 10 bits? Then the transform fits into 16.
#[inline(always)]
unsafe fn small(r: &[V; 8]) -> bool {
    unsafe {
        let m = |a: V, b: V| vmaxq_s16(vabsq_s16(a), vabsq_s16(b));
        let a = vmaxq_s16(m(r[0], r[1]), m(r[2], r[3]));
        let b = vmaxq_s16(m(r[4], r[5]), m(r[6], r[7]));
        vmaxvq_s16(vmaxq_s16(a, b)) < 1024
    }
}

#[inline(always)]
unsafe fn minus8<P: Px>(a: *const P, b: *const P) -> V {
    unsafe {
        vreinterpretq_s16_u16(if P::EIGHT {
            vsubl_u8(vld1_u8(a.cast()), vld1_u8(b.cast()))
        } else {
            vsubq_u16(vld1q_u16(a.cast()), vld1q_u16(b.cast()))
        })
    }
}

#[inline(always)]
unsafe fn satd8<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize) -> u32 {
    unsafe {
        let r = std::array::from_fn(|y| minus8(a.add(y * sa), b.add(y * sb)));
        if !P::EIGHT && !small(&r) {
            return scalar::satd8(a, sa, b, sb);
        }
        (across(down(r)) + 1) >> 1
    }
}

/// Two blocks of 8x8 side by side.
#[inline(always)]
unsafe fn satd16(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
    unsafe {
        let (mut l, mut r) = ([vdupq_n_s16(0); 8], [vdupq_n_s16(0); 8]);
        for y in 0..8 {
            let (p, q) = (vld1q_u8(a.add(y * sa)), vld1q_u8(b.add(y * sb)));
            l[y] = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(p), vget_low_u8(q)));
            r[y] = vreinterpretq_s16_u16(vsubl_high_u8(p, q));
        }
        (across(down(l)) + 1 >> 1) + (across(down(r)) + 1 >> 1)
    }
}

/// Blocks of 4x4: `n` (4 or 8) columns, four rows.
#[inline(always)]
unsafe fn satd4<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, n: usize) -> u32 {
    unsafe {
        let row = |y: usize| {
            let (a, b) = (a.add(y * sa), b.add(y * sb));
            if n == 8 {
                minus8(a, b)
            } else if P::EIGHT {
                let d = vreinterpretq_s16_u16(vsubl_u8(four(a.cast()), four(b.cast())));
                vcombine_s16(vget_low_s16(d), vdup_n_s16(0))
            } else {
                let d = vreinterpret_s16_u16(vsub_u16(vld1_u16(a.cast()), vld1_u16(b.cast())));
                vcombine_s16(d, vdup_n_s16(0))
            }
        };
        // (12 bits and three stages are 15)
        let ((a, c), (b, d)) = (cross(row(0), row(2)), cross(row(1), row(3)));
        let ((a, b), (c, d)) = (cross(a, b), cross(c, d));
        let last = |a: V, b: V| {
            let (a, b) = cross(vtrn1q_s16(a, b), vtrn2q_s16(a, b));
            let (a, b) = (vreinterpretq_s32_s16(vabsq_s16(a)), vreinterpretq_s32_s16(vabsq_s16(b)));
            let (a, b) = (vreinterpretq_u16_s32(vtrn1q_s32(a, b)), vreinterpretq_u16_s32(vtrn2q_s32(a, b)));
            vpaddlq_u16(vmaxq_u16(a, b))
        };
        vaddvq_u32(vaddq_u32(last(a, b), last(c, d)))
    }
}

#[inline]
pub unsafe fn satd<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    let (w8, h8, w4, h4) = (w & !7, h & !7, w & !3, h & !3);
    let mut sum = 0;
    unsafe {
        for y in (0..h8).step_by(8) {
            let (a, b) = (a.add(y * sa), b.add(y * sb));
            let mut x = 0;
            while P::EIGHT && x + 16 <= w8 {
                sum += satd16(a.add(x).cast(), sa, b.add(x).cast(), sb);
                x += 16;
            }
            while x < w8 {
                sum += satd8(a.add(x), sa, b.add(x), sb);
                x += 8;
            }
        }
        for y in (0..h4).step_by(4) {
            let mut x = if y < h8 { w8 } else { 0 };
            while x < w4 {
                let n = (w4 - x).min(8);
                sum += satd4(a.add(y * sa + x), sa, b.add(y * sb + x), sb, n);
                x += n;
            }
        }
        if w4 < w {
            sum += scalar::sad(a.add(w4), sa, b.add(w4), sb, 2, h);
        }
        if h4 < h && w4 > 0 {
            sum += sad(a.add(h4 * sa), sa, b.add(h4 * sb), sb, w4, 2);
        }
    }
    sum
}

#[inline(always)]
unsafe fn texture8<P: Px>(a: *const P, sa: usize) -> u32 {
    unsafe {
        let r = std::array::from_fn(|y| {
            let p = a.add(y * sa);
            vreinterpretq_s16_u16(if P::EIGHT { vmovl_u8(vld1_u8(p.cast())) } else { vld1q_u16(p.cast()) })
        });
        if !P::EIGHT && !small(&r) {
            return scalar::texture8(a, sa);
        }
        let r = down(r);
        // (the first coefficient, the sum of all samples, is that of the sums of the columns)
        (2 * across(r) - vaddlvq_s16(r[0]) as u32 + 2) >> 2
    }
}

#[inline]
pub unsafe fn texture<P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            sum += unsafe { texture8(a.add(y * sa + x), sa) };
        }
    }
    sum
}

#[inline]
pub unsafe fn psy<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            sum += unsafe { texture8(a.add(y * sa + x), sa).abs_diff(texture8(b.add(y * sb + x), sb)) };
        }
    }
    sum
}

// ---- samples

/// Eight samples as 16 bits.
#[inline(always)]
unsafe fn wide<P: Px>(p: *const P) -> V {
    unsafe { vreinterpretq_s16_u16(if P::EIGHT { vmovl_u8(vld1_u8(p.cast())) } else { vld1q_u16(p.cast()) }) }
}
/// Four, in the lower half.
#[inline(always)]
unsafe fn wide4<P: Px>(p: *const P) -> V {
    unsafe {
        vreinterpretq_s16_u16(if P::EIGHT {
            vmovl_u8(four(p.cast()))
        } else {
            vcombine_u16(vld1_u16(p.cast()), vdup_n_u16(0))
        })
    }
}
/// Stores `n` samples, 8 or 4, limited to `max`.
#[inline(always)]
unsafe fn store<P: Px>(v: V, max: V, p: *mut P, n: usize) {
    unsafe {
        if P::EIGHT {
            let v = vqmovun_s16(v);
            if n == 8 {
                vst1_u8(p.cast(), v)
            } else {
                p.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v)))
            }
        } else {
            let v = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), max));
            if n == 8 {
                vst1q_u16(p.cast(), v)
            } else {
                vst1_u16(p.cast(), vget_low_u16(v))
            }
        }
    }
}

#[inline]
pub unsafe fn residual<P: Px>(
    a: *const P,
    sa: usize,
    b: *const P,
    sb: usize,
    out: *mut i16,
    so: usize,
    w: usize,
    h: usize,
) {
    stripes(w, |x, n| unsafe {
        let (a, b, out) = (a.add(x), b.add(x), out.add(x));
        if n == 2 {
            return scalar::residual(a, sa, b, sb, out, so, 2, h);
        }
        for y in 0..h {
            let (p, q, o) = (a.add(y * sa), b.add(y * sb), out.add(y * so));
            match n {
                16 if P::EIGHT => {
                    let (p, q) = (vld1q_u8(p.cast()), vld1q_u8(q.cast()));
                    vst1q_s16(o, vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(p), vget_low_u8(q))));
                    vst1q_s16(o.add(8), vreinterpretq_s16_u16(vsubl_high_u8(p, q)));
                }
                16 => {
                    vst1q_s16(o, minus8(p, q));
                    vst1q_s16(o.add(8), minus8(p.add(8), q.add(8)));
                }
                8 => vst1q_s16(o, minus8(p, q)),
                _ => vst1_s16(o, vget_low_s16(vsubq_s16(wide4(p), wide4(q)))),
            }
        }
    })
}

/// Output samples from eight (four) columns of two inputs.
macro_rules! two_to_one {
    ($name:ident($q:ty), $load:ident, $load4:ident, |$a:ident, $b:ident| $v:expr) => {
        #[inline]
        pub unsafe fn $name<P: Px>(
            a: *const P,
            sa: usize,
            b: *const $q,
            sb: usize,
            d: *mut P,
            sd: usize,
            w: usize,
            h: usize,
            depth: u32,
        ) {
            let max = unsafe { vdupq_n_s16(((1 << depth) - 1) as i16) };
            stripes(w, |x, n| unsafe {
                let (a, b, d) = (a.add(x), b.add(x), d.add(x));
                if n == 2 {
                    return scalar::$name(a, sa, b, sb, d, sd, 2, h, depth);
                }
                for y in 0..h {
                    let (p, q, d) = (a.add(y * sa), b.add(y * sb), d.add(y * sd));
                    if n == 4 {
                        let ($a, $b) = (wide4(p), $load4(q));
                        store($v, max, d, 4);
                        continue;
                    }
                    for i in (0..n).step_by(8) {
                        let ($a, $b) = (wide(p.add(i)), $load(q.add(i)));
                        store($v, max, d.add(i), 8);
                    }
                }
            })
        }
    };
}
#[inline(always)]
unsafe fn same4(p: *const i16) -> V {
    unsafe { vcombine_s16(vld1_s16(p), vdup_n_s16(0)) }
}
two_to_one!(add(i16), vld1q_s16, same4, |a, r| vqaddq_s16(a, r));
two_to_one!(twice_less(P), wide, wide4, |a, b| vsubq_s16(vshlq_n_s16::<1>(a), b));

#[inline]
pub unsafe fn mean<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, d: *mut P, sd: usize, w: usize, h: usize) {
    stripes(w, |x, n| unsafe {
        let (a, b, d) = (a.add(x), b.add(x), d.add(x));
        if n == 2 {
            return scalar::mean(a, sa, b, sb, d, sd, 2, h);
        }
        let none = vdupq_n_s16(i16::MAX);
        for y in 0..h {
            let (p, q, d) = (a.add(y * sa), b.add(y * sb), d.add(y * sd));
            if n == 4 {
                store(vrhaddq_s16(wide4(p), wide4(q)), none, d, 4);
            } else if n == 16 && P::EIGHT {
                vst1q_u8(d.cast(), vrhaddq_u8(vld1q_u8(p.cast()), vld1q_u8(q.cast())));
            } else {
                for i in (0..n).step_by(8) {
                    store(vrhaddq_s16(wide(p.add(i)), wide(q.add(i))), none, d.add(i), 8);
                }
            }
        }
    })
}

#[inline]
pub unsafe fn halve<P: Px>(a: *const P, sa: usize, out: &mut [u8], depth: u32) {
    let (eights, rest) = out.as_chunks_mut::<8>();
    let n = eights.len() * 8;
    unsafe {
        let down = vdupq_n_s16(6 - depth as i16);
        for (x, out) in eights.iter_mut().enumerate() {
            let (p, q) = (a.add(16 * x), a.add(16 * x + sa));
            let sum = if P::EIGHT {
                vpadalq_u8(vpaddlq_u8(vld1q_u8(p.cast())), vld1q_u8(q.cast()))
            } else {
                let (p, q): (*const u16, *const u16) = (p.cast(), q.cast());
                let pair = |i: usize| vaddq_u16(vld1q_u16(p.add(i)), vld1q_u16(q.add(i)));
                vpaddq_u16(pair(0), pair(8))
            };
            vst1_u8(out.as_mut_ptr(), vqmovn_u16(vrshlq_u16(sum, down)));
        }
        scalar::halve(a.add(2 * n), sa, rest, depth)
    }
}

// ---- intra prediction

const ANGLE: [i32; 35] = [
    0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5,
    9, 13, 17, 21, 26, 32,
];
const INVERSE_ANGLE: [i32; 15] =
    [-4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096];

/// A row between the samples at `r` and those one behind them, `f` 32ths on.
#[inline(always)]
unsafe fn between<P: Px>(r: *const P, f: u16, d: *mut P, n: usize) {
    unsafe {
        for x in (0..n).step_by(8) {
            let (r, d) = (r.add(x), d.add(x));
            if P::EIGHT {
                let (r, d): (*const u8, *mut u8) = (r.cast(), d.cast());
                let (a, b) = (vld1_u8(r), vld1_u8(r.add(1)));
                let v = vmlal_u8(vmull_u8(a, vdup_n_u8(32 - f as u8)), b, vdup_n_u8(f as u8));
                let v = vrshrn_n_u16::<5>(v);
                if n == 4 {
                    d.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v)));
                } else {
                    vst1_u8(d, v);
                }
            } else {
                let (r, d): (*const u16, *mut u16) = (r.cast(), d.cast());
                let (a, b) = (vld1q_u16(r), vld1q_u16(r.add(1)));
                // (samples of 12 bits need 17 on the way)
                let low = vmlal_n_u16(vmull_n_u16(vget_low_u16(a), 32 - f), vget_low_u16(b), f);
                let high = vmlal_n_u16(vmull_n_u16(vget_high_u16(a), 32 - f), vget_high_u16(b), f);
                let low = vrshrn_n_u32::<5>(low);
                if n == 4 {
                    vst1_u16(d, low);
                } else {
                    vst1q_u16(d, vrshrn_high_n_u32::<5>(low, high));
                }
            }
        }
    }
}

/// The block turned round its diagonal.
unsafe fn turned<P: Px>(a: *const P, sa: usize, d: &mut [P; 1024], n: usize) {
    unsafe {
        if n == 4 {
            for (y, x) in (0..16).map(|i| (i / 4, i % 4)) {
                d[x * 4 + y] = *a.add(y * sa + x);
            }
            return;
        }
        for (by, bx) in (0..n * n / 64).map(|i| (i / (n / 8) * 8, i % (n / 8) * 8)) {
            let r: [V; 8] = std::array::from_fn(|y| wide(a.add((by + y) * sa + bx)));
            for (i, v) in turn(r).into_iter().enumerate() {
                let to = d.as_mut_ptr().add((bx + i) * n + by);
                if P::EIGHT {
                    vst1_u8(to.cast(), vmovn_u16(vreinterpretq_u16_s16(v)));
                } else {
                    vst1q_s16(to.cast(), v);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn turn(v: [V; 8]) -> [V; 8] {
    unsafe {
        let [a, b, c, d] = [0, 2, 4, 6].map(|i| {
            let (x, y) = (v[i], v[i + 1]);
            [vreinterpretq_s32_s16(vtrn1q_s16(x, y)), vreinterpretq_s32_s16(vtrn2q_s16(x, y))]
        });
        let four = |a: [int32x4_t; 2], b: [int32x4_t; 2]| {
            [vtrn1q_s32(a[0], b[0]), vtrn1q_s32(a[1], b[1]), vtrn2q_s32(a[0], b[0]), vtrn2q_s32(a[1], b[1])]
                .map(|v| vreinterpretq_s64_s32(v))
        };
        let (p, q) = (four(a, b), four(c, d));
        std::array::from_fn(|i| {
            let (p, q) = (p[i % 4], q[i % 4]);
            vreinterpretq_s16_s64(if i < 4 { vtrn1q_s64(p, q) } else { vtrn2q_s64(p, q) })
        })
    }
}

/// Modes from 2 on, as vertical ones: the others are compared with the block turned round.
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
) {
    let n = 1usize << log2;
    let max = (1 << depth) - 1;
    let mut p = [P::default(); 1024];
    let mut other = [P::default(); 1024];
    if modes & 0x3fffc != 0 {
        unsafe { turned(a, sa, &mut other, n) };
    }
    // the samples along the main and the other side: room for 32 before the corner, and for what
    // is read beyond the last one
    const ZERO: usize = 40;
    let line = |e: &[u16; 129]| {
        let mut l = [P::default(); ZERO + 80];
        for (l, e) in l[ZERO..].iter_mut().zip(&e[..=2 * n]) {
            *l = P::narrow(*e as i16);
        }
        l
    };
    let mut lines = [None; 4];
    for m in (2..35usize).filter(|m| modes >> m & 1 != 0) {
        let vertical = m >= 18;
        let s = super::smoothed(log2, m as u8);
        let e = if s { smooth } else { plain };
        let (main, side) = if vertical { (&e.top, &e.left) } else { (&e.left, &e.top) };
        let l = lines[s as usize * 2 + vertical as usize].get_or_insert_with(|| line(main));
        let angle = ANGLE[m];
        if angle < 0 {
            let inverse = INVERSE_ANGLE[m - 11];
            for x in (n as i32 * angle) >> 5..0 {
                l[(ZERO as i32 + x) as usize] = P::narrow(side[((x * inverse + 128) >> 8) as usize] as i16);
            }
        }
        let (a, sa) = if vertical { (a, sa) } else { (other.as_ptr(), n) };
        // SAFETY: the rows begin within `n` before and behind the corner, and end 9 samples after that
        // at the most; `p` holds the block.
        costs[m] = unsafe {
            for j in 0..n {
                let at = (j as i32 + 1) * angle;
                let from = l.as_ptr().offset(ZERO as isize + (at >> 5) as isize + 1);
                between(from, (at & 31) as u16, p.as_mut_ptr().add(j * n), n);
            }
            if angle == 0 && n < 32 {
                for j in 0..n {
                    let v = main[1] as i32 + ((side[j + 1] as i32 - side[0] as i32) >> 1);
                    p[j * n] = P::new(v.clamp(0, max));
                }
            }
            satd(a, sa, p.as_ptr(), n, n, n)
        };
    }
}

// ---- transform and quantisation

/// The odd rows of the transforms of 4, 8, 16 and 32 samples: for output `2 i + 1` what the differences
/// of the outer pairs of samples are multiplied with.
static ODD: [[[i16; 16]; 16]; 4] = {
    let mut t = [[[0; 16]; 16]; 4];
    let mut size = 0;
    while size < 4 {
        let half = 2 << size;
        let mut i = 0;
        while i < half {
            let mut y = 0;
            while y < half {
                t[size][i][y] = DCT[(2 * i + 1) * (16 / half)][y];
                y += 1;
            }
            i += 1;
        }
        size += 1;
    }
    t
};

/// The first pass, for eight columns in 16 bits, which holds the sums for samples of up to 10 bits: the
/// columns of `src` become rows.
#[inline(always)]
unsafe fn first<const N: usize>(src: *const i16, stride: usize, shift: i32, out: *mut i16) {
    unsafe {
        let shift = vdupq_n_s32(-shift);
        for c in (0..N).step_by(8) {
            let mut v: [V; N] = std::array::from_fn(|y| vld1q_s16(src.add(y * stride + c)));
            let mut rows = [vdupq_n_s16(0); N];
            let narrow = |l, h| vmovn_high_s32(vmovn_s32(vrshlq_s32(l, shift)), vrshlq_s32(h, shift));
            let (mut n, mut unit, mut size) = (N, 1, N.trailing_zeros() as usize - 2);
            loop {
                let mut odd = [vdupq_n_s16(0); 16];
                for y in 0..n / 2 {
                    (v[y], odd[y]) = cross(v[y], v[n - 1 - y]);
                }
                for i in 0..n / 2 {
                    let f = &ODD[size][i];
                    let (f0, f1) = (vld1q_s16(f.as_ptr()), vld1q_s16(f.as_ptr().add(8)));
                    macro_rules! sum {
                        ($l:ident, $h:ident, $o:expr, $f:ident, $($k:literal)*) => {
                            $($l = vmlal_laneq_s16::<$k>($l, vget_low_s16(odd[$o + $k]), $f);
                              $h = vmlal_high_laneq_s16::<$k>($h, odd[$o + $k], $f);)*
                        };
                    }
                    let (mut l, mut h) = (vdupq_n_s32(0), vdupq_n_s32(0));
                    sum!(l, h, 0, f0, 0 1);
                    if n > 4 {
                        sum!(l, h, 0, f0, 2 3);
                    }
                    if n > 8 {
                        sum!(l, h, 0, f0, 4 5 6 7);
                    }
                    if n > 16 {
                        sum!(l, h, 8, f1, 0 1 2 3 4 5 6 7);
                    }
                    rows[(2 * i + 1) * unit] = narrow(l, h);
                }
                (n, unit) = (n / 2, unit * 2);
                if n == 2 {
                    break;
                }
                size -= 1;
            }
            let wide = |a: V| (vshll_n_s16::<6>(vget_low_s16(a)), vshll_high_n_s16::<6>(a));
            // (the sum of the last two can have 17 bits)
            let ((a, b), (c0, d)) = (wide(v[0]), wide(v[1]));
            rows[0] = narrow(vaddq_s32(a, c0), vaddq_s32(b, d));
            rows[unit] = narrow(vsubq_s32(a, c0), vsubq_s32(b, d));
            for r in (0..N).step_by(8) {
                let t = turn(std::array::from_fn(|i| rows[r + i]));
                for (i, v) in t.into_iter().enumerate() {
                    vst1q_s16(out.add((c + i) * N + r), v);
                }
            }
        }
    }
}

/// The same with sums of 32 bits.
#[inline(always)]
unsafe fn second<const N: usize>(src: *const i16, stride: usize, shift: i32, out: *mut i16) {
    unsafe {
        let shift = vdupq_n_s32(-shift);
        for c in (0..N).step_by(8) {
            type W = (int32x4_t, int32x4_t);
            let zero: W = (vdupq_n_s32(0), vdupq_n_s32(0));
            let load = |y: usize| vld1q_s16(src.add(y * stride + c));
            let mut v = [zero; N];
            let mut odd = [zero; 16];
            for y in 0..N / 2 {
                let (a, b) = (load(y), load(N - 1 - y));
                v[y] = (vaddl_s16(vget_low_s16(a), vget_low_s16(b)), vaddl_high_s16(a, b));
                odd[y] = (vsubl_s16(vget_low_s16(a), vget_low_s16(b)), vsubl_high_s16(a, b));
            }
            let mut rows = [vdupq_n_s16(0); N];
            let narrow = |l, h| vmovn_high_s32(vmovn_s32(vrshlq_s32(l, shift)), vrshlq_s32(h, shift));
            let (mut n, mut unit, mut size) = (N, 1, N.trailing_zeros() as usize - 2);
            loop {
                for i in 0..n / 2 {
                    let f = &ODD[size][i];
                    let (mut l, mut h) = zero;
                    for g in 0..(n / 8).max(1) {
                        let f = vld1_s16(f.as_ptr().add(4 * g));
                        let f = vmovl_s16(f);
                        macro_rules! sum {
                            ($($k:literal)*) => {
                                $(l = vmlaq_laneq_s32::<$k>(l, odd[4 * g + $k].0, f);
                                  h = vmlaq_laneq_s32::<$k>(h, odd[4 * g + $k].1, f);)*
                            };
                        }
                        sum!(0 1);
                        if n > 4 {
                            sum!(2 3);
                        }
                    }
                    rows[(2 * i + 1) * unit] = narrow(l, h);
                }
                (n, unit) = (n / 2, unit * 2);
                if n == 2 {
                    break;
                }
                size -= 1;
                for y in 0..n / 2 {
                    let (a, b) = (v[y], v[n - 1 - y]);
                    v[y] = (vaddq_s32(a.0, b.0), vaddq_s32(a.1, b.1));
                    odd[y] = (vsubq_s32(a.0, b.0), vsubq_s32(a.1, b.1));
                }
            }
            let up = |a: int32x4_t| vshlq_n_s32::<6>(a);
            let ((a, b), (c0, d)) = (v[0], v[1]);
            rows[0] = narrow(up(vaddq_s32(a, c0)), up(vaddq_s32(b, d)));
            rows[unit] = narrow(up(vsubq_s32(a, c0)), up(vsubq_s32(b, d)));
            for r in (0..N).step_by(8) {
                let t = turn(std::array::from_fn(|i| rows[r + i]));
                for (i, v) in t.into_iter().enumerate() {
                    vst1q_s16(out.add((c + i) * N + r), v);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn both<const N: usize>(r: *const i16, stride: usize, out: *mut i16, log2: u32, depth: u32) {
    let mut t = std::mem::MaybeUninit::<[i16; 1024]>::uninit();
    let t: *mut i16 = t.as_mut_ptr().cast();
    unsafe {
        let shift = (log2 + depth - 9) as i32;
        if depth <= 10 {
            first::<N>(r, stride, shift, t);
        } else {
            second::<N>(r, stride, shift, t);
        }
        // after four additions in 16 bits nothing may be lost
        let mut most = vdupq_n_s16(0);
        for i in (0..N * N).step_by(8) {
            most = vmaxq_s16(most, vqabsq_s16(vld1q_s16(t.add(i))));
        }
        if vmaxvq_s16(most) < 2048 {
            first::<N>(t, N, log2 as i32 + 6, out);
        } else {
            second::<N>(t, N, log2 as i32 + 6, out);
        }
    }
}

/// Four columns to rows, multiplied with the matrix `m`.
#[inline(always)]
unsafe fn pass4(x: [int16x4_t; 4], m: &[[i16; 4]; 4], shift: i32) -> [int16x4_t; 4] {
    unsafe {
        let shift = vdupq_n_s32(-shift);
        let row = |k: usize| {
            let f = vld1_s16(m[k].as_ptr());
            let s = vmlal_lane_s16::<1>(vmull_lane_s16::<0>(x[0], f), x[1], f);
            vmovn_s32(vrshlq_s32(vmlal_lane_s16::<3>(vmlal_lane_s16::<2>(s, x[2], f), x[3], f), shift))
        };
        let (a, b, c, d) = (row(0), row(1), row(2), row(3));
        let (p, q) = (vtrn_s16(a, b), vtrn_s16(c, d));
        let w = |a, b| vtrn_s32(vreinterpret_s32_s16(a), vreinterpret_s32_s16(b));
        let (e, f) = (w(p.0, q.0), w(p.1, q.1));
        [e.0, f.0, e.1, f.1].map(|v| vreinterpret_s16_s32(v))
    }
}

#[inline(always)]
fn small4(r: &[i16], stride: usize, out: &mut [i16], m: &[[i16; 4]; 4], depth: u32) {
    assert!(r.len() >= 3 * stride + 4 && out.len() >= 16);
    // SAFETY: four rows of four.
    unsafe {
        let x = std::array::from_fn(|y| vld1_s16(r.as_ptr().add(y * stride)));
        let v = pass4(pass4(x, m, depth as i32 - 7), m, 8);
        for (y, v) in v.into_iter().enumerate() {
            vst1_s16(out.as_mut_ptr().add(4 * y), v);
        }
    }
}

#[inline]
pub fn dct(r: &[i16], stride: usize, out: &mut [i16], log2: u32, depth: u32) {
    let n = 1usize << log2;
    assert!(r.len() >= (n - 1) * stride + n && out.len() >= n * n);
    let (p, o) = (r.as_ptr(), out.as_mut_ptr());
    // SAFETY: as just checked.
    unsafe {
        match log2 {
            2 => small4(r, stride, out, &[[64; 4], [83, 36, -36, -83], [64, -64, -64, 64], [36, -83, 83, -36]], depth),
            3 => both::<8>(p, stride, o, log2, depth),
            4 => both::<16>(p, stride, o, log2, depth),
            _ => both::<32>(p, stride, o, log2, depth),
        }
    }
}

#[inline]
pub fn dst(r: &[i16], stride: usize, out: &mut [i16], depth: u32) {
    small4(r, stride, out, &[[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]], depth)
}

#[inline]
pub fn quantise(c: &[i16], level: &mut [i16], scale: i32, add: i32, shift: u32) -> u32 {
    let mut count = 0;
    // SAFETY: eight elements each.
    unsafe {
        let (scale, add, down) = (scale as u16, vdupq_n_u32(add as u32), vdupq_n_s32(-(shift as i32)));
        for (c, l) in c.as_chunks::<16>().0.iter().zip(level.as_chunks_mut::<16>().0) {
            let mut some = vdupq_n_u16(0);
            for i in [0, 8] {
                let c = vld1q_s16(c.as_ptr().add(i));
                let a = vreinterpretq_u16_s16(vabsq_s16(c));
                let low = vshlq_u32(vaddq_u32(vmull_n_u16(vget_low_u16(a), scale), add), down);
                let high = vshlq_u32(vaddq_u32(vmull_high_n_u16(a, scale), add), down);
                let v = vminq_u16(vqmovn_high_u32(vqmovn_u32(low), high), vdupq_n_u16(32767));
                some = vsubq_u16(some, vtstq_u16(v, v));
                let sign = vshrq_n_s16::<15>(c);
                vst1q_s16(l.as_mut_ptr().add(i), vsubq_s16(veorq_s16(vreinterpretq_s16_u16(v), sign), sign));
            }
            count += vaddvq_u16(some) as u32;
        }
    }
    count
}

#[inline]
pub fn dequantise(level: &[i16], c: &mut [i16], scale: i32, shift: i32) {
    // SAFETY: eight elements each.
    unsafe {
        let by = vdupq_n_s32(-shift);
        for (l, c) in level.as_chunks::<8>().0.iter().zip(c.as_chunks_mut::<8>().0) {
            let l = vld1q_s16(l.as_ptr());
            let low = vrshlq_s32(vmull_n_s16(vget_low_s16(l), scale as i16), by);
            let high = vrshlq_s32(vmull_high_n_s16(l, scale as i16), by);
            vst1q_s16(c.as_mut_ptr(), vqmovn_high_s32(vqmovn_s32(low), high));
        }
    }
}

// ---- sample adaptive offset

#[inline]
pub unsafe fn sao_edge<P: Px>(
    rec: *const P,
    sr: usize,
    org: *const P,
    so: usize,
    w: usize,
    h: usize,
    step: isize,
) -> Edge {
    let (mut sums, mut counts) = ([0; 4], [0; 4]);
    unsafe {
        let w8 = w & !7;
        let mut s = [vdupq_n_s32(0); 4];
        for y in 0..h {
            let mut n = [vdupq_n_s16(0); 4];
            for x in (0..w8).step_by(8) {
                let p = rec.add(y * sr + x);
                let (v, a, b, o) = (wide(p), wide(p.offset(-step)), wide(p.offset(step)), wide(org.add(y * so + x)));
                // -1, 0 or 1 each
                let sign = |x: V| vreinterpretq_s16_u16(vsubq_u16(vcltq_s16(v, x), vcgtq_s16(v, x)));
                // below both is -2
                let (k, d) = (vaddq_s16(sign(a), sign(b)), vsubq_s16(o, v));
                for (i, want) in [-2, -1, 1, 2].into_iter().enumerate() {
                    let m = vreinterpretq_s16_u16(vceqq_s16(k, vdupq_n_s16(want)));
                    s[i] = vpadalq_s16(s[i], vandq_s16(d, m));
                    n[i] = vsubq_s16(n[i], m);
                }
            }
            for i in 0..4 {
                counts[i] += vaddvq_s16(n[i]) as u32;
            }
        }
        for i in 0..4 {
            sums[i] = vaddvq_s32(s[i]);
        }
        if w8 < w {
            let e = scalar::sao_edge(rec.add(w8), sr, org.add(w8), so, w - w8, h, step);
            for i in 0..4 {
                sums[i] += e.sum[i];
                counts[i] += e.count[i];
            }
        }
    }
    Edge { sum: sums, count: counts }
}

/// -1, 4, -11, 40, 40, -11, 4, -1 over eight rows or columns, to 16 bits: the sum is within them, and what
/// runs over on the way comes back.
#[inline(always)]
unsafe fn middle(r: [uint8x16_t; 8]) -> [int16x8_t; 2] {
    unsafe {
        let add = |a: uint8x16_t, b: uint8x16_t| {
            let (l, h) = (vaddl_u8(vget_low_u8(a), vget_low_u8(b)), vaddl_high_u8(a, b));
            [vreinterpretq_s16_u16(l), vreinterpretq_s16_u16(h)]
        };
        let (a, b, c, d) = (add(r[3], r[4]), add(r[2], r[5]), add(r[1], r[6]), add(r[0], r[7]));
        std::array::from_fn(|i| {
            let s = vmlaq_n_s16(vmulq_n_s16(a[i], 40), b[i], -11);
            vsubq_s16(vaddq_s16(s, vshlq_n_s16::<2>(c[i])), d[i])
        })
    }
}

/// See [`super::halves`]; `w` is a multiple of 16.
pub unsafe fn halves(src: *const u8, stride: usize, w: usize, h: usize, d: [*mut u8; 3], sd: usize) {
    // the sums over rows, for three columns before the block and more than four behind it
    let mut rows = [0i16; 16 + 64 + 16];
    const TAPS: [i16; 4] = [40, -11, 4, -1];
    unsafe {
        let taps = vld1_s16(TAPS.as_ptr());
        for y in 0..h {
            let p = src.add(y * stride);
            let down = |x: usize| {
                let at = p.add(x).sub(3 * stride);
                middle(std::array::from_fn(|i| vld1q_u8(at.add(i * stride))))
            };
            let to = d.map(|d| d.add(y * sd));
            // (the three in front of it lie at 13..16)
            let first = middle(std::array::from_fn(|i| {
                let v = vld1_u8(p.sub(3 * stride).add(i * stride).sub(3));
                vcombine_u8(v, v)
            }));
            vst1q_s16(rows.as_mut_ptr().add(13), first[0]);
            for x in (0..w).step_by(16) {
                let s = down(x);
                vst1q_s16(rows.as_mut_ptr().add(16 + x), s[0]);
                vst1q_s16(rows.as_mut_ptr().add(24 + x), s[1]);
                vst1q_u8(to[1].add(x), vqrshrun_high_n_s16::<6>(vqrshrun_n_s16::<6>(s[0]), s[1]));
                let right = middle(std::array::from_fn(|i| vld1q_u8(p.add(x + i).sub(3))));
                vst1q_u8(to[0].add(x), vqrshrun_high_n_s16::<6>(vqrshrun_n_s16::<6>(right[0]), right[1]));
            }
            let last = middle(std::array::from_fn(|i| {
                let v = vld1_u8(p.sub(3 * stride).add(i * stride + w));
                vcombine_u8(v, v)
            }));
            vst1q_s16(rows.as_mut_ptr().add(16 + w), last[0]);
            for x in (0..w).step_by(8) {
                let at = |i: usize| vld1q_s16(rows.as_ptr().add(13 + x + i));
                let pairs = [(at(3), at(4)), (at(2), at(5)), (at(1), at(6)), (at(0), at(7))];
                let mut l = vmull_lane_s16::<0>(vget_low_s16(pairs[0].0), taps);
                let mut r = vmull_high_lane_s16::<0>(pairs[0].0, taps);
                l = vmlal_lane_s16::<0>(l, vget_low_s16(pairs[0].1), taps);
                r = vmlal_high_lane_s16::<0>(r, pairs[0].1, taps);
                macro_rules! pair {
                    ($($i:literal)*) => {$(
                        l = vmlal_lane_s16::<$i>(l, vget_low_s16(pairs[$i].0), taps);
                        r = vmlal_high_lane_s16::<$i>(r, pairs[$i].0, taps);
                        l = vmlal_lane_s16::<$i>(l, vget_low_s16(pairs[$i].1), taps);
                        r = vmlal_high_lane_s16::<$i>(r, pairs[$i].1, taps);
                    )*};
                }
                pair!(1 2 3);
                let s = vqrshrun_high_n_s32::<12>(vqrshrun_n_s32::<12>(l), r);
                vst1_u8(to[2].add(x), vqmovn_u16(s));
            }
        }
    }
}
