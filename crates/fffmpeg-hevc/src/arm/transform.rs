//! Inverse transforms for NEON, eight columns at a time.
use crate::transform::DCT;
use std::arch::aarch64::*;

/// 32 bits for each of eight columns.
#[derive(Clone, Copy)]
struct Wide(int32x4_t, int32x4_t);

// SAFETY (all blocks in this file): NEON is part of arm64; pointers are explained where they
// are made.
impl Wide {
    #[inline(always)]
    fn add(self, b: Wide) -> Wide {
        unsafe { Wide(vaddq_s32(self.0, b.0), vaddq_s32(self.1, b.1)) }
    }
    #[inline(always)]
    fn sub(self, b: Wide) -> Wide {
        unsafe { Wide(vsubq_s32(self.0, b.0), vsubq_s32(self.1, b.1)) }
    }
    /// `x` times lane `K` of `f`.
    #[inline(always)]
    fn of<const K: i32>(x: int16x8_t, f: int16x8_t) -> Wide {
        unsafe { Wide(vmull_laneq_s16::<K>(vget_low_s16(x), f), vmull_high_laneq_s16::<K>(x, f)) }
    }
    #[inline(always)]
    fn plus<const K: i32>(self, x: int16x8_t, f: int16x8_t) -> Wide {
        unsafe { Wide(vmlal_laneq_s16::<K>(self.0, vget_low_s16(x), f), vmlal_high_laneq_s16::<K>(self.1, x, f)) }
    }
    #[inline(always)]
    fn times_64(x: int16x8_t) -> Wide {
        unsafe { Wide(vshll_n_s16::<6>(vget_low_s16(x)), vshll_high_n_s16::<6>(x)) }
    }
    /// Rounded, shifted down and limited to 16 bits.
    #[inline(always)]
    fn down<const SHIFT: i32>(self) -> int16x8_t {
        unsafe { vqrshrn_high_n_s32::<SHIFT>(vqrshrn_n_s32::<SHIFT>(self.0), self.1) }
    }
}

/// Rows of eight to columns.
#[inline(always)]
fn turn(v: [int16x8_t; 8]) -> [int16x8_t; 8] {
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

/// The basis functions of the odd rows of the transforms of 4, 8, 16 and 32 samples, by
/// output: what the inputs 1, 3, 5.. are multiplied with for output `k`.
static ODD: [[[i16; 16]; 16]; 4] = {
    let mut t = [[[0; 16]; 16]; 4];
    let mut size = 0;
    while size < 4 {
        let half = 2 << size;
        let mut k = 0;
        while k < half {
            let mut i = 0;
            while i < half {
                t[size][k][i] = DCT[(2 * i + 1) * (16 / half)][k];
                i += 1;
            }
            k += 1;
        }
        size += 1;
    }
    t
};

/// The sum over the odd inputs before `count` for one output.
#[inline(always)]
fn odd(x: &[int16x8_t; 16], count: usize, f: &[i16; 16]) -> Wide {
    let (a, b) = unsafe { (vld1q_s16(f.as_ptr()), vld1q_s16(f.as_ptr().add(8))) };
    let mut s = Wide::of::<0>(x[0], a);
    if count > 1 {
        s = s.plus::<1>(x[1], a);
    }
    if count > 2 {
        s = s.plus::<2>(x[2], a).plus::<3>(x[3], a);
    }
    if count > 4 {
        s = s.plus::<4>(x[4], a).plus::<5>(x[5], a).plus::<6>(x[6], a).plus::<7>(x[7], a);
    }
    if count > 8 {
        s = s.plus::<0>(x[8], b).plus::<1>(x[9], b).plus::<2>(x[10], b).plus::<3>(x[11], b);
        s = s.plus::<4>(x[12], b).plus::<5>(x[13], b).plus::<6>(x[14], b).plus::<7>(x[15], b);
    }
    s
}

/// One pass of the transform of `N` (8, 16, 32) for the columns of `src` before `cols`, which
/// are written as rows; no coefficient lies in rows from `reach` on.
#[inline(always)]
pub fn pass<const N: usize, const SHIFT: i32>(src: &[i16], cols: usize, reach: usize, dst: &mut [i16]) {
    assert!(N >= 8 && src.len() >= N * N && dst.len() >= N * N && cols <= N && reach <= N);
    for c in (0..cols).step_by(8) {
        let zero = unsafe { vdupq_n_s16(0) };
        let row = |r: usize| match r < reach {
            // SAFETY: inside `src`: r < N, c + 8 <= N.
            true => unsafe { vld1q_s16(src.as_ptr().add(r * N + c)) },
            false => zero,
        };
        let mut out = [Wide::times_64(row(0)); N];
        if reach > N / 2 {
            let middle = Wide::times_64(row(N / 2));
            (out[0], out[1]) = (out[0].add(middle), out[1].sub(middle));
        }
        // each step doubles the transform with the odd rows in between
        let (mut n, mut size) = (2, 0);
        while n < N {
            let unit = N / (2 * n);
            // (none of them: the outputs are those of half the size, there and back)
            let count = if reach > unit { (reach - unit).div_ceil(2 * unit) } else { 0 };
            let mut x = [zero; 16];
            for (i, x) in x.iter_mut().enumerate().take(count) {
                *x = row((2 * i + 1) * unit);
            }
            for k in 0..n {
                let even = out[k];
                let (a, b) = if count > 0 {
                    let odd = odd(&x, count, &ODD[size][k]);
                    (even.add(odd), even.sub(odd))
                } else {
                    (even, even)
                };
                (out[k], out[2 * n - 1 - k]) = (a, b);
            }
            (n, size) = (2 * n, size + 1);
        }
        for r in (0..N).step_by(8) {
            let turned = turn(std::array::from_fn(|i| out[r + i].down::<SHIFT>()));
            for (i, v) in turned.into_iter().enumerate() {
                // SAFETY: inside `dst`: rows below N, columns r to r + 7.
                unsafe { vst1q_s16(dst.as_mut_ptr().add((c + i) * N + r), v) };
            }
        }
    }
}

/// Both passes, `depth` bits.
pub fn both<const N: usize>(c: &mut [i16], tmp: &mut [i16], reach: usize, depth: u32) {
    pass::<N, 7>(c, reach, reach, tmp);
    match depth {
        8 => pass::<N, 12>(tmp, N, reach, c),
        10 => pass::<N, 10>(tmp, N, reach, c),
        9 => pass::<N, 11>(tmp, N, reach, c),
        11 => pass::<N, 9>(tmp, N, reach, c),
        12 => pass::<N, 8>(tmp, N, reach, c),
        _ => unreachable!("depth"),
    }
}

/// One pass for blocks of 4x4 with the basis functions `m`: columns to rows.
#[inline(always)]
pub fn four(src: &[i16; 16], m: &[[i16; 4]; 4], shift: u32) -> [i16; 16] {
    // SAFETY: the arrays have sixteen elements.
    unsafe {
        let x: [int16x4_t; 4] = std::array::from_fn(|k| vld1_s16(src.as_ptr().add(4 * k)));
        let m: [int16x4_t; 4] = std::array::from_fn(|k| vld1_s16(m[k].as_ptr()));
        let down = vdupq_n_s32(-(shift as i32));
        macro_rules! out {
            ($n:literal) => {{
                let s = vmlal_lane_s16::<$n>(vmull_lane_s16::<$n>(x[0], m[0]), x[1], m[1]);
                vqmovn_s32(vrshlq_s32(vmlal_lane_s16::<$n>(vmlal_lane_s16::<$n>(s, x[2], m[2]), x[3], m[3]), down))
            }};
        }
        let v = int16x4x4_t(out!(0), out!(1), out!(2), out!(3));
        let mut out = [0; 16];
        vst4_s16(out.as_mut_ptr(), v);
        out
    }
}

/// Samples that a residual is added to.
///
/// # Safety
/// `d` and `r` are valid for `W` (4 or 8) elements.
pub trait Plus: Copy {
    unsafe fn plus<const W: usize>(d: *mut Self, r: int16x8_t, max: int16x8_t);
}

impl Plus for u8 {
    #[inline(always)]
    unsafe fn plus<const W: usize>(d: *mut u8, r: int16x8_t, _max: int16x8_t) {
        unsafe {
            if W == 4 {
                let v = vreinterpret_u8_u32(vdup_n_u32(d.cast::<u32>().read_unaligned()));
                let v = vqmovun_s16(vqaddq_s16(vreinterpretq_s16_u16(vmovl_u8(v)), r));
                d.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v)));
            } else {
                // (a residual near the end of its range saturates on the right side)
                let v = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(d)));
                vst1_u8(d, vqmovun_s16(vqaddq_s16(v, r)));
            }
        }
    }
}

impl Plus for u16 {
    #[inline(always)]
    unsafe fn plus<const W: usize>(d: *mut u16, r: int16x8_t, max: int16x8_t) {
        unsafe {
            let v = if W == 4 { vcombine_u16(vld1_u16(d), vdup_n_u16(0)) } else { vld1q_u16(d) };
            let v = vqaddq_s16(vreinterpretq_s16_u16(v), r);
            let v = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), max));
            if W == 4 {
                vst1_u16(d, vget_low_u16(v))
            } else {
                vst1q_u16(d, v)
            }
        }
    }
}

/// Add rows of `n` (4, 8, 16, 32) residual samples to the prediction.
#[inline(always)]
pub fn add<P: Plus>(dst: &mut [P], stride: usize, r: &[i16], n: usize, max: i16) {
    assert!(n.is_power_of_two() && (4..=32).contains(&n) && r.len() >= n * n && stride >= n);
    assert!(dst.len() >= (n - 1) * stride + n);
    // SAFETY: just checked.
    unsafe {
        let max = vdupq_n_s16(max);
        for y in 0..n {
            let (d, r) = (dst.as_mut_ptr().add(y * stride), r.as_ptr().add(y * n));
            if n == 4 {
                let r = vld1_s16(r);
                P::plus::<4>(d, vcombine_s16(r, r), max);
                continue;
            }
            for x in (0..n).step_by(8) {
                P::plus::<8>(d.add(x), vld1q_s16(r.add(x)), max);
            }
        }
    }
}
