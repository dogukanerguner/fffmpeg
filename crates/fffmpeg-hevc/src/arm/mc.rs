//! Motion compensation for NEON, eight columns at a time. Where the processor has the dot
//! product instructions, they filter samples of 8 bits.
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
pub trait Px: Copy + Default + super::sao::Sixteen + super::transform::Plus {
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

/// Filters whose outer taps are 0, 1 or -1 need fewer multiplications: those of luma for the
/// three positions between two samples.
const ANY: u8 = 0;
const QUARTER: u8 = 1;
const HALF: u8 = 2;
const THREE_QUARTERS: u8 = 3;

/// A filter, and by how much its results are shifted down.
#[derive(Clone, Copy)]
struct Filter<const N: usize> {
    f: [int16x8_t; N],
    taps: [i16; N],
    down: int32x4_t,
}

impl<const N: usize> Filter<N> {
    #[inline(always)]
    fn new(f: &[i16; N], shift: u32) -> Self {
        // SAFETY: NEON is part of arm64.
        unsafe { Filter { f: f.map(|f| vdupq_n_s16(f)), taps: *f, down: vdupq_n_s32(-(shift as i32)) } }
    }

    fn kind(&self) -> u8 {
        if N != 8 {
            return ANY;
        }
        match self.taps[..] {
            [-1, _, _, _, _, _, 1, 0] => QUARTER,
            [-1, 4, _, _, _, _, 4, -1] => HALF,
            [0, 1, _, _, _, _, _, -1] => THREE_QUARTERS,
            _ => ANY,
        }
    }

    /// The sum over `N` vectors. `SMALL`: it fits into 16 bits and is not shifted.
    #[inline(always)]
    unsafe fn sum<const SMALL: bool, const KIND: u8>(self, v: impl Fn(usize) -> int16x8_t) -> int16x8_t {
        unsafe {
            if SMALL {
                let mut sum = vmulq_s16(v(0), self.f[0]);
                for k in 1..N {
                    sum = vmlaq_s16(sum, v(k), self.f[k]);
                }
                return sum;
            }
            let (mut low, mut high);
            if KIND == HALF {
                // both sides are the same: added first
                let pair = |a: usize| {
                    let (a, b) = (v(a), v(7 - a));
                    (vaddl_s16(vget_low_s16(a), vget_low_s16(b)), vaddl_high_s16(a, b))
                };
                let (a, b, c, d) = (pair(0), pair(1), pair(2), pair(3));
                let (e, f) = (vdupq_n_s32(self.taps[2] as i32), vdupq_n_s32(self.taps[3] as i32));
                low = vsubq_s32(vshlq_n_s32::<2>(b.0), a.0);
                high = vsubq_s32(vshlq_n_s32::<2>(b.1), a.1);
                low = vmlaq_s32(vmlaq_s32(low, c.0, e), d.0, f);
                high = vmlaq_s32(vmlaq_s32(high, c.1, e), d.1, f);
            } else {
                let from = if KIND == QUARTER || KIND == THREE_QUARTERS {
                    let (a, b) = if KIND == QUARTER { (v(6), v(0)) } else { (v(1), v(7)) };
                    low = vsubl_s16(vget_low_s16(a), vget_low_s16(b));
                    high = vsubl_high_s16(a, b);
                    if KIND == QUARTER {
                        1..6
                    } else {
                        2..7
                    }
                } else {
                    low = vmull_s16(vget_low_s16(v(0)), vget_low_s16(self.f[0]));
                    high = vmull_high_s16(v(0), self.f[0]);
                    1..N
                };
                for k in from {
                    low = vmlal_s16(low, vget_low_s16(v(k)), vget_low_s16(self.f[k]));
                    high = vmlal_high_s16(high, v(k), self.f[k]);
                }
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
unsafe fn rows_of<P: Px, S: Sink, const N: usize, const KIND: u8>(src: *const P, s: Shape, f: Filter<N>, sink: S) {
    for y in 0..s.h {
        for x in (0..s.w).step_by(8) {
            unsafe {
                let v = P::two(src.add(y * s.stride + x));
                let sum =
                    if P::BYTES { f.sum::<true, KIND>(|k| from(v, k)) } else { f.sum::<false, KIND>(|k| from(v, k)) };
                sink.take(sum, x, y, (s.w - x).min(8));
            }
        }
    }
}

/// Along the columns. `src`: the sample under the first tap.
#[inline(always)]
unsafe fn columns_of<P: Px, S: Sink, const N: usize, const KIND: u8>(src: *const P, s: Shape, f: Filter<N>, sink: S) {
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
                    let sum = if P::BYTES { f.sum::<true, KIND>(at) } else { f.sum::<false, KIND>(at) };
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

macro_rules! by_kind {
    ($($name:ident = $of:ident;)*) => {
        $(#[inline(always)]
        unsafe fn $name<P: Px, S: Sink, const N: usize>(src: *const P, s: Shape, f: Filter<N>, sink: S) {
            unsafe {
                match f.kind() {
                    _ if P::BYTES => $of::<P, S, N, ANY>(src, s, f, sink),
                    QUARTER => $of::<P, S, N, QUARTER>(src, s, f, sink),
                    HALF => $of::<P, S, N, HALF>(src, s, f, sink),
                    THREE_QUARTERS => $of::<P, S, N, THREE_QUARTERS>(src, s, f, sink),
                    _ => $of::<P, S, N, ANY>(src, s, f, sink),
                }
            }
        })*
    };
}
by_kind! {
    rows = rows_of;
    columns = columns_of;
}

/// Four taps as the lanes of a dot product, `i`-th group.
#[inline(always)]
unsafe fn group<const N: usize>(f: &[i16; N], i: usize) -> int8x16_t {
    let four: [i8; 4] = std::array::from_fn(|k| f[4 * i + k] as i8);
    unsafe { vreinterpretq_s8_s32(vdupq_n_s32(i32::from_ne_bytes(four.map(|v| v as u8)))) }
}

/// Samples have 128 taken off to be signed; the taps add up to 64.
const BIAS: i32 = 128 * 64;

/// [`rows`] for samples of 8 bits.
#[target_feature(enable = "dotprod")]
unsafe fn dot_rows<S: Sink, const N: usize>(src: *const u8, s: Shape, f: &[i16; N], sink: S) {
    unsafe {
        // four samples each for four results
        const STEPS: [u8; 16] = [0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6];
        let steps = vld1q_u8(STEPS.as_ptr());
        let by = [steps, vaddq_u8(steps, vdupq_n_u8(4)), vaddq_u8(steps, vdupq_n_u8(8))];
        let bias = vdupq_n_s32(BIAS);
        let (f0, f1) = (group(f, 0), group(f, N / 4 - 1));
        for y in 0..s.h {
            for x in (0..s.w).step_by(8) {
                let v = veorq_u8(vld1q_u8(src.add(y * s.stride + x)), vdupq_n_u8(128));
                let four = |k: usize| vqtbl1q_s8(vreinterpretq_s8_u8(v), by[k]);
                let middle = four(1);
                let (mut low, mut high) = (vdotq_s32(bias, four(0), f0), vdotq_s32(bias, middle, f0));
                if N == 8 {
                    (low, high) = (vdotq_s32(low, middle, f1), vdotq_s32(high, four(2), f1));
                }
                let sum = vuzp1q_s16(vreinterpretq_s16_s32(low), vreinterpretq_s16_s32(high));
                sink.take(sum, x, y, (s.w - x).min(8));
            }
        }
    }
}

/// [`columns`] for samples of 8 bits.
#[target_feature(enable = "dotprod")]
unsafe fn dot_columns<S: Sink, const N: usize>(src: *const u8, s: Shape, f: &[i16; N], sink: S) {
    unsafe {
        let bias = vdupq_n_s32(BIAS);
        let (f0, f1) = (group(f, 0), group(f, N / 4 - 1));
        for x in (0..s.w).step_by(8) {
            let n = (s.w - x).min(8);
            let row = |y: usize| {
                let v = veor_u8(vld1_u8(src.add(y * s.stride + x)), vdup_n_u8(128));
                vcombine_u8(v, v)
            };
            // two rows sample by sample, then four: each is used by two results
            let two = |a, b| vreinterpretq_u16_u8(vzip1q_u8(a, b));
            let four = |a, b| [vreinterpretq_s8_u16(vzip1q_u16(a, b)), vreinterpretq_s8_u16(vzip2q_u16(a, b))];
            let mut last = row(2);
            let mut pairs = [two(row(0), row(1)), two(row(1), last)];
            let mut next = |y: usize| {
                let r = row(y + 3);
                let p = two(last, r);
                last = r;
                let q = four(pairs[0], p);
                pairs = [pairs[1], p];
                q
            };
            if N == 4 {
                for y in 0..s.h {
                    let [a, b] = next(y);
                    let (low, high) = (vdotq_s32(bias, a, f0), vdotq_s32(bias, b, f0));
                    sink.take(vuzp1q_s16(vreinterpretq_s16_s32(low), vreinterpretq_s16_s32(high)), x, y, n);
                }
                continue;
            }
            let mut before: [_; 4] = std::array::from_fn(&mut next);
            for y in 0..s.h {
                let now = next(y + 4);
                let [a, b] = std::mem::replace(&mut before[y % 4], now);
                let low = vdotq_s32(vdotq_s32(bias, a, f0), now[0], f1);
                let high = vdotq_s32(vdotq_s32(bias, b, f0), now[1], f1);
                sink.take(vuzp1q_s16(vreinterpretq_s16_s32(low), vreinterpretq_s16_s32(high)), x, y, n);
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
    // (samples of 8 bits are bytes)
    let dot = P::BYTES && has_dot();
    let bytes: *const u8 = src.cast();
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
            (Some(f), None) if dot => dot_rows(bytes.add(lead * s.stride), s, f, sink),
            (None, Some(f)) if dot => dot_columns(bytes.add(lead), s, f, sink),
            (Some(f), None) => rows(src.add(lead * s.stride), s, Filter::new(f, depth - 8), sink),
            (None, Some(f)) => columns(src.add(lead), s, Filter::new(f, depth - 8), sink),
            (Some(fx), Some(fy)) => {
                let mut mid = MaybeUninit::<[i16; ROW * (ROWS + 8)]>::uninit();
                let mid: *mut i16 = mid.as_mut_ptr().cast();
                let first = Shape { h: s.h + N - 1, ..s };
                if dot {
                    dot_rows(bytes, first, fx, ToBlock(mid));
                } else {
                    rows(src, first, Filter::new(fx, depth - 8), ToBlock(mid));
                }
                // (words: the samples of the first pass, whatever `P` is)
                columns(mid.cast::<u16>().cast_const(), Shape { stride: ROW, ..s }, Filter::new(fy, 6), sink)
            }
        }
    }
}

/// Tests may turn the dot products off.
#[cfg(test)]
pub static NO_DOT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline(always)]
fn has_dot() -> bool {
    #[cfg(test)]
    if NO_DOT.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    std::arch::is_aarch64_feature_detected!("dotprod")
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
