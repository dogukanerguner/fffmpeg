//! Motion compensation for NEON, eight columns at a time.
//!
//! A filter hands its results, 14-bit samples, to a [`Sink`]: a block for later, or the
//! picture itself, for one prediction or as the second of two.
use crate::inter::{Shape, Target, ROW, ROWS};
use std::arch::aarch64::*;
use std::mem::MaybeUninit;

/// Samples, of a picture or between two passes.
///
/// # Safety
/// Pointers are valid for the lanes read or written.
pub trait Px: Copy + Default {
    /// Can the first pass be done in 16 bits?
    const BYTES: bool;
    unsafe fn get(p: *const Self) -> int16x8_t;
    /// Two times eight in a row.
    unsafe fn two(p: *const Self) -> [int16x8_t; 2];
    /// Bring 14-bit samples (`more`: the sum of two) to the depth of the picture and store
    /// the first `n` of them.
    unsafe fn put(v: int16x8_t, more: bool, depth: u32, p: *mut Self, n: usize);
}

impl Px for u8 {
    const BYTES: bool = true;
    #[inline(always)]
    unsafe fn get(p: *const u8) -> int16x8_t {
        unsafe { vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p))) }
    }
    #[inline(always)]
    unsafe fn two(p: *const u8) -> [int16x8_t; 2] {
        unsafe {
            let v = vld1q_u8(p);
            [vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))), vreinterpretq_s16_u16(vmovl_high_u8(v))]
        }
    }
    #[inline(always)]
    unsafe fn put(v: int16x8_t, more: bool, _depth: u32, p: *mut u8, n: usize) {
        unsafe {
            let v = if more { vqrshrun_n_s16::<7>(v) } else { vqrshrun_n_s16::<6>(v) };
            if n == 8 {
                return vst1_u8(p, v);
            }
            if n >= 4 {
                p.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v)));
            }
            if n != 4 {
                let v = vreinterpret_u16_u8(v);
                let last = if n == 2 { vget_lane_u16::<0>(v) } else { vget_lane_u16::<2>(v) };
                p.add(n - 2).cast::<u16>().write_unaligned(last);
            }
        }
    }
}

impl Px for u16 {
    const BYTES: bool = false;
    #[inline(always)]
    unsafe fn get(p: *const u16) -> int16x8_t {
        unsafe { vld1q_s16(p.cast()) }
    }
    #[inline(always)]
    unsafe fn two(p: *const u16) -> [int16x8_t; 2] {
        unsafe { [vld1q_s16(p.cast()), vld1q_s16(p.add(8).cast())] }
    }
    #[inline(always)]
    unsafe fn put(v: int16x8_t, more: bool, depth: u32, p: *mut u16, n: usize) {
        unsafe {
            let v = vrshlq_s16(v, vdupq_n_s16(depth as i16 - 14 - more as i16));
            let v = vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), vdupq_n_s16(((1 << depth) - 1) as i16));
            let v = vreinterpretq_u16_s16(v);
            if n == 8 {
                return vst1q_u16(p, v);
            }
            if n >= 4 {
                vst1_u16(p, vget_low_u16(v));
            }
            if n != 4 {
                let v = vreinterpretq_u32_u16(v);
                let last = if n == 2 { vgetq_lane_u32::<0>(v) } else { vgetq_lane_u32::<2>(v) };
                p.add(n - 2).cast::<u32>().write_unaligned(last);
            }
        }
    }
}

/// Where the results of a filter go.
trait Sink: Copy {
    /// Take the samples from (x, y) on, `n` of eight.
    unsafe fn take(self, v: int16x8_t, x: usize, y: usize, n: usize);
}

#[derive(Clone, Copy)]
struct ToBlock(*mut i16);

impl Sink for ToBlock {
    #[inline(always)]
    unsafe fn take(self, v: int16x8_t, x: usize, y: usize, _n: usize) {
        // (rows have room for whole groups of eight)
        unsafe { vst1q_s16(self.0.add(y * ROW + x), v) }
    }
}

/// To the picture, alone or (`TWO`) together with the prediction in `other`.
#[derive(Clone, Copy)]
struct ToPicture<P, const TWO: bool> {
    dst: *mut P,
    stride: usize,
    other: *const i16,
    depth: u32,
}

impl<P: Px, const TWO: bool> Sink for ToPicture<P, TWO> {
    #[inline(always)]
    unsafe fn take(self, v: int16x8_t, x: usize, y: usize, n: usize) {
        unsafe {
            // (a sum that saturates is beyond the largest sample anyway)
            let v = if TWO { vqaddq_s16(v, vld1q_s16(self.other.add(y * ROW + x))) } else { v };
            P::put(v, TWO, self.depth, self.dst.add(y * self.stride + x), n)
        }
    }
}

/// A filter, and by how much its results are shifted down.
#[derive(Clone, Copy)]
struct Filter<const N: usize> {
    f: [int16x8_t; N],
    down: int32x4_t,
}

impl<const N: usize> Filter<N> {
    #[inline(always)]
    fn new(f: &[i16; N], shift: u32) -> Self {
        // SAFETY: NEON is part of arm64.
        unsafe { Filter { f: f.map(|f| vdupq_n_s16(f)), down: vdupq_n_s32(-(shift as i32)) } }
    }

    /// The sum over `N` vectors. `SMALL`: it fits into 16 bits and is not shifted.
    #[inline(always)]
    unsafe fn sum<const SMALL: bool>(self, v: impl Fn(usize) -> int16x8_t) -> int16x8_t {
        unsafe {
            if SMALL {
                let mut sum = vmulq_s16(v(0), self.f[0]);
                for k in 1..N {
                    sum = vmlaq_s16(sum, v(k), self.f[k]);
                }
                return sum;
            }
            let mut low = vmull_s16(vget_low_s16(v(0)), vget_low_s16(self.f[0]));
            let mut high = vmull_high_s16(v(0), self.f[0]);
            for k in 1..N {
                low = vmlal_s16(low, vget_low_s16(v(k)), vget_low_s16(self.f[k]));
                high = vmlal_high_s16(high, v(k), self.f[k]);
            }
            let (low, high) = (vshlq_s32(low, self.down), vshlq_s32(high, self.down));
            vqmovn_high_s32(vqmovn_s32(low), high)
        }
    }
}

/// Eight lanes from the `k`-th of two vectors on.
#[inline(always)]
unsafe fn from(v: [int16x8_t; 2], k: usize) -> int16x8_t {
    let [a, b] = v;
    unsafe {
        match k {
            0 => a,
            1 => vextq_s16::<1>(a, b),
            2 => vextq_s16::<2>(a, b),
            3 => vextq_s16::<3>(a, b),
            4 => vextq_s16::<4>(a, b),
            5 => vextq_s16::<5>(a, b),
            6 => vextq_s16::<6>(a, b),
            _ => vextq_s16::<7>(a, b),
        }
    }
}

/// Along the rows. `src`: the sample under the first tap.
#[inline(always)]
unsafe fn rows<P: Px, S: Sink, const N: usize>(src: *const P, s: Shape, f: Filter<N>, sink: S) {
    for y in 0..s.h {
        for x in (0..s.w).step_by(8) {
            unsafe {
                let v = P::two(src.add(y * s.stride + x));
                let sum = if P::BYTES { f.sum::<true>(|k| from(v, k)) } else { f.sum::<false>(|k| from(v, k)) };
                sink.take(sum, x, y, (s.w - x).min(8));
            }
        }
    }
}

/// Along the columns. `src`: the sample under the first tap.
#[inline(always)]
unsafe fn columns<P: Px, S: Sink, const N: usize>(src: *const P, s: Shape, f: Filter<N>, sink: S) {
    for x in (0..s.w).step_by(8) {
        let n = (s.w - x).min(8);
        unsafe {
            let row = |y: usize| P::get(src.add(y * s.stride + x));
            // the rows of four results at a time; `N - 1` of them are those of the last ones
            let mut v = [vdupq_n_s16(0); 12];
            for (y, v) in v.iter_mut().enumerate().take(N - 1) {
                *v = row(y);
            }
            let mut y = 0;
            while y < s.h {
                let count = (s.h - y).min(4);
                for i in 0..count {
                    v[N - 1 + i] = row(y + N - 1 + i);
                }
                for i in 0..count {
                    let at = |k: usize| v[(i + k) % 12];
                    let sum = if P::BYTES { f.sum::<true>(at) } else { f.sum::<false>(at) };
                    sink.take(sum, x, y + i, n);
                }
                for i in 0..N - 1 {
                    v[i] = v[i + 4];
                }
                y += 4;
            }
        }
    }
}

#[inline(always)]
unsafe fn filter<P: Px, S: Sink, const N: usize>(
    src: *const P,
    s: Shape,
    (fx, fy): (Option<&[i16; N]>, Option<&[i16; N]>),
    depth: u32,
    sink: S,
) {
    let lead = N / 2 - 1;
    unsafe {
        match (fx, fy) {
            (None, None) => {
                let up = vdupq_n_s16(14 - depth as i16);
                let src = src.add(lead * s.stride + lead);
                for y in 0..s.h {
                    for x in (0..s.w).step_by(8) {
                        let v = vshlq_s16(P::get(src.add(y * s.stride + x)), up);
                        sink.take(v, x, y, (s.w - x).min(8));
                    }
                }
            }
            (Some(f), None) => rows(src.add(lead * s.stride), s, Filter::new(f, depth - 8), sink),
            (None, Some(f)) => columns(src.add(lead), s, Filter::new(f, depth - 8), sink),
            (Some(fx), Some(fy)) => {
                let mut mid = MaybeUninit::<[i16; ROW * (ROWS + 8)]>::uninit();
                let mid: *mut i16 = mid.as_mut_ptr().cast();
                rows(src, Shape { h: s.h + N - 1, ..s }, Filter::new(fx, depth - 8), ToBlock(mid));
                // (words: the samples of the first pass, whatever `P` is)
                columns(mid.cast::<u16>().cast_const(), Shape { stride: ROW, ..s }, Filter::new(fy, 6), sink)
            }
        }
    }
}

/// Interpolate; `src` begins `N / 2 - 1` samples left of and above the block.
pub fn predict<P: Px, const N: usize>(
    src: &[P],
    s: Shape,
    f: (Option<&[i16; N]>, Option<&[i16; N]>),
    depth: u32,
    target: Target<P>,
) {
    // whole groups of 16 samples and 8 more are read
    let reads = (s.h + N - 2) * s.stride + s.w.next_multiple_of(16) + 8;
    assert!((1..=ROW).contains(&s.w) && (1..=ROWS).contains(&s.h) && src.len() >= reads && (8..=12).contains(&depth));
    assert!(s.w % 2 == 0 && (N == 4 || N == 8) && (!P::BYTES || depth == 8));
    let src = src.as_ptr();
    // SAFETY: NEON is part of arm64, and what is read and written was checked.
    unsafe {
        match target {
            Target::Block(b) => filter(src, s, f, depth, ToBlock(b.as_mut_ptr())),
            Target::Picture(dst, stride, other) => {
                assert!(stride >= s.w && dst.len() >= (s.h - 1) * stride + s.w);
                let (dst, none) = (dst.as_mut_ptr(), std::ptr::null());
                match other {
                    Some(o) => filter(src, s, f, depth, ToPicture::<P, true> { dst, stride, other: o.as_ptr(), depth }),
                    None => filter(src, s, f, depth, ToPicture::<P, false> { dst, stride, other: none, depth }),
                }
            }
        }
    }
}
