//! The kernels: what is done to blocks of samples and coefficients, for samples of 8 bits (`u8`) and
//! of 9 to 12 (`u16`).
//!
//! Blocks are `w` by `h` samples at a pointer, with rows `s..` samples apart. Widths and heights are
//! even, and at most 64. The functions are fastest for widths of 4, 8 and multiples of 16.
//! `depth` is the number of bits of a sample: 8 for `u8`.
//!
//! All `unsafe` functions: the blocks are there, nobody writes those that are read, and those that are
//! written are the caller's alone. Output may be the same block as an input, not one that overlaps it.
//!
//! [`scalar`] says what is computed; the versions for processors do the same, bit for bit.
#[cfg(any(test, target_arch = "x86_64"))]
mod lanes;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod scalar;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use fffmpeg_hevc::kernels::{interpolate, inverse, reach, Shape, Target};
pub use fffmpeg_hevc::kernels::{Block, Coeffs, Edges, Pixel, Residual, Transform, Weighting, NO_BLOCK, ROW};
#[cfg(target_arch = "aarch64")]
use neon as best;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use scalar as best;
#[cfg(target_arch = "x86_64")]
use x86 as best;

/// Calls a function, `name(argument: type, ...) -> result` (of samples `P`, if any: `name::<P>`), that has
/// been compiled again for processors with AVX2. It has to be `#[inline(always)]`.
macro_rules! wider {
    ($f:ident $(::<$p:ident>)? ($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)?) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            fn wide$(<$p: crate::dsp::Px>)?($($a: $t),*) $(-> $r)? {
                $f$(::<$p>)?($($a),*)
            }
            if crate::dsp::wide() {
                // SAFETY: the processor has these instructions.
                return unsafe { wide($($a),*) };
            }
        }
        $f$(::<$p>)?($($a),*)
    }};
}
pub(crate) use wider;

/// Has the processor what [`wider`] asks for?
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn wide() -> bool {
    use std::arch::is_x86_feature_detected as has;
    has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt") && has!("popcnt")
}

/// A sample of 8 bits, or of up to 12 in 16.
pub trait Px: Pixel {
    /// It has 8 bits.
    const EIGHT: bool;
}
impl Px for u8 {
    const EIGHT: bool = true;
}
impl Px for u16 {
    const EIGHT: bool = false;
}

// ---- differences

/// Sum of absolute differences.
#[inline]
pub unsafe fn sad<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: by the caller.
    unsafe { best::sad(a, sa, b, sb, w, h) }
}

/// [`sad`] of `a` and each of four others.
#[inline]
pub unsafe fn sad_x4<P: Px>(a: *const P, sa: usize, b: [*const P; 4], sb: usize, w: usize, h: usize) -> [u32; 4] {
    // SAFETY: by the caller.
    unsafe { best::sad_x4(a, sa, b, sb, w, h) }
}

/// [`sad`] of `a` and the rounded mean of two others.
#[inline]
pub unsafe fn sad_mean<P: Px>(a: *const P, sa: usize, b: [*const P; 2], sb: [usize; 2], w: usize, h: usize) -> u32 {
    // SAFETY: by the caller.
    unsafe { best::sad_mean(a, sa, b, sb, w, h) }
}

/// Sum of absolute values of the Hadamard transforms of the difference, by 8x8 samples; by 4x4 where
/// 8 do not fit, and [`sad`] where 4 do not. On the scale of [`sad`]: a quarter (4x4: half) of the sum.
#[inline]
pub unsafe fn satd<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: by the caller.
    unsafe { best::satd(a, sa, b, sb, w, h) }
}

/// Sum of squared differences.
#[inline]
pub unsafe fn sse<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 {
    // SAFETY: by the caller.
    unsafe { best::sse(a, sa, b, sb, w, h) }
}

/// Sum of squared differences of coefficients or residual samples.
#[inline]
pub fn sse_i16(a: &[i16], b: &[i16]) -> u64 {
    assert!(a.len() == b.len() && a.len() % 16 == 0);
    best::sse_i16(a, b)
}

/// Sum of the samples and of their squares. The variance times the number of samples n is
/// `squares - sum * sum / n`.
#[inline]
pub unsafe fn moments<P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> (u32, u64) {
    // SAFETY: by the caller.
    unsafe { best::moments(a, sa, w, h) }
}

/// How much there is to see in a block (sides: multiples of 8): the sum of its Hadamard transforms of
/// 8x8 without their first coefficients, on the scale of [`satd`].
#[inline]
pub unsafe fn texture<P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> u32 {
    // SAFETY: by the caller.
    unsafe { best::texture(a, sa, w, h) }
}

/// The psycho-visual difference: that of the [`texture`] of both, 8x8 by 8x8. What is blurred counts,
/// and what has become noisy, but not where exactly the grain is.
#[inline]
pub unsafe fn psy<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: by the caller.
    unsafe { best::psy(a, sa, b, sb, w, h) }
}

// ---- samples

/// `a - b`.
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
    // SAFETY: by the caller.
    unsafe { best::residual(a, sa, b, sb, out, so, w, h) }
}

/// Prediction `p` and residual `r` to samples `d`, limited to the depth.
#[inline]
pub unsafe fn add<P: Px>(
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
    // SAFETY: by the caller.
    unsafe { best::add(p, sp, r, sr, d, sd, w, h, depth) }
}

/// Copies a block.
#[inline]
pub unsafe fn copy<P: Px>(a: *const P, sa: usize, d: *mut P, sd: usize, w: usize, h: usize) {
    // (the same number of samples in every row, which are too few for a call)
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(a: *const P, sa: usize, d: *mut P, sd: usize, w: usize, h: usize) {
        for y in 0..h {
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                unsafe {
                    d.add(y * sd + x)
                        .cast::<[P; N]>()
                        .write_unaligned(a.add(y * sa + x).cast::<[P; N]>().read_unaligned())
                };
            }
        }
    }
    // SAFETY: by the caller.
    unsafe {
        match w.trailing_zeros() {
            0 => go::<P, 1>(a, sa, d, sd, w, h),
            1 => go::<P, 2>(a, sa, d, sd, w, h),
            2 => go::<P, 4>(a, sa, d, sd, w, h),
            3 => go::<P, 8>(a, sa, d, sd, w, h),
            _ => go::<P, 16>(a, sa, d, sd, w, h),
        }
    }
}

/// The rounded mean of two blocks: that of predictions, close to what [`join`] makes of them.
#[inline]
pub unsafe fn mean<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, d: *mut P, sd: usize, w: usize, h: usize) {
    // SAFETY: by the caller.
    unsafe { best::mean(a, sa, b, sb, d, sd, w, h) }
}

/// `2 a - b`, limited to the depth: what the second of two predictions should be if `b` is the first.
/// Its difference to that is twice the one of the mean of both to `a`.
#[inline]
pub unsafe fn twice_less<P: Px>(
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
    // SAFETY: by the caller.
    unsafe { best::twice_less(a, sa, b, sb, d, sd, w, h, depth) }
}

/// Two rows at half the size, in 8 bits: `out.len()` samples from twice as many of each.
#[inline]
pub unsafe fn halve<P: Px>(a: *const P, sa: usize, out: &mut [u8], depth: u32) {
    // SAFETY: by the caller.
    unsafe { best::halve(a, sa, out, depth) }
}

// ---- motion compensation

/// Interpolate. `src`: the sample that the whole part of the vector leads to; `part`: quarters of a luma
/// or eighths (`chroma`) of a chroma sample. 3 samples before and 4 behind are read (1 and 2), and up
/// to 24 to the right of the last row: pictures need a border.
#[inline]
pub unsafe fn mc<P: Px>(
    src: *const P,
    stride: usize,
    part: (usize, usize),
    chroma: bool,
    w: usize,
    h: usize,
    depth: u32,
    d: *mut P,
    sd: usize,
) {
    // SAFETY: by the caller.
    unsafe {
        let d = std::slice::from_raw_parts_mut(d, (h - 1) * sd + w);
        go(src, stride, part, chroma, w, h, depth, Target::Picture(d, sd, None))
    }
}

/// Luma half a sample to the right, below, and both: what [`mc`] gives for those three, at once. `w`, `h`: at
/// most 64.
#[inline]
pub unsafe fn halves<P: Px>(src: *const P, stride: usize, w: usize, h: usize, depth: u32, d: [*mut P; 3], sd: usize) {
    debug_assert!(w <= 64 && h <= 64);
    // SAFETY: by the caller.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        if P::EIGHT && w % 16 == 0 {
            return neon::halves(src.cast(), stride, w, h, d.map(|d| d.cast()), sd);
        }
        #[cfg(target_arch = "x86_64")]
        if P::EIGHT && w % 16 == 0 && std::arch::is_x86_feature_detected!("avx2") {
            return x86::halves(src.cast(), stride, w, h, d.map(|d| d.cast()), sd);
        }
        for (part, d) in [(2, 0), (0, 2), (2, 2)].into_iter().zip(d) {
            mc(src, stride, part, false, w, h, depth, d, sd);
        }
    }
}

/// [`mc`], as the second of two predictions, whose mean is written.
#[inline]
pub unsafe fn mc_with<P: Px>(
    src: *const P,
    stride: usize,
    part: (usize, usize),
    chroma: bool,
    w: usize,
    h: usize,
    depth: u32,
    first: &Block,
    d: *mut P,
    sd: usize,
) {
    // SAFETY: by the caller.
    unsafe {
        let d = std::slice::from_raw_parts_mut(d, (h - 1) * sd + w);
        go(src, stride, part, chroma, w, h, depth, Target::Picture(d, sd, Some(first)))
    }
}

/// [`mc`] to 14 bits, in rows of [`ROW`], for [`join`] and [`mc_with`].
#[inline]
pub unsafe fn mc_block<P: Px>(
    src: *const P,
    stride: usize,
    part: (usize, usize),
    chroma: bool,
    w: usize,
    h: usize,
    depth: u32,
    out: &mut Block,
) {
    // SAFETY: by the caller.
    unsafe { go(src, stride, part, chroma, w, h, depth, Target::Block(out)) }
}

#[inline(always)]
unsafe fn go<P: Px>(
    src: *const P,
    stride: usize,
    part: (usize, usize),
    chroma: bool,
    w: usize,
    h: usize,
    depth: u32,
    to: Target<P>,
) {
    let s = Shape { w, h, stride };
    let lead = if chroma { 1 } else { 3 };
    // (what processors without kernels of their own need)
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let mut spare = NO_BLOCK;
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let mut spare = std::mem::MaybeUninit::<Block>::uninit();
    // (to clear it takes longer than most blocks)
    #[cfg(target_arch = "x86_64")]
    if !std::arch::is_x86_feature_detected!("sse4.1") {
        spare.write(NO_BLOCK);
    }
    // SAFETY: the samples by the caller; nothing is read from the spare block that was not written (with
    // kernels for the processor it is not touched), and any bits are numbers.
    unsafe {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        let spare = &mut *spare.as_mut_ptr();
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let spare = &mut spare;
        let src = std::slice::from_raw_parts(src.sub(lead * stride + lead), reach(s, chroma));
        interpolate(src, s, part, chroma, depth, spare, to)
    }
}

/// One prediction of 14 bits, or the mean of two, to samples; with explicit `weights` if any.
#[inline]
pub unsafe fn join<P: Px>(
    a: &Block,
    b: Option<&Block>,
    weights: Option<Weighting>,
    d: *mut P,
    sd: usize,
    w: usize,
    h: usize,
    depth: u32,
) {
    // SAFETY: by the caller.
    let d = unsafe { std::slice::from_raw_parts_mut(d, (h - 1) * sd + w) };
    P::combine(d, sd, (w, h), (a, b), weights, depth)
}

// ---- intra prediction

/// Predict a block of `1 << log2` samples from those around it, which [`Edges::smooth`] has treated as
/// `mode` wants it. `edge`: the smoothing at the edges of DC, horizontal and vertical prediction applies
/// (luma below 32x32).
#[inline]
pub unsafe fn intra<P: Px>(d: *mut P, sd: usize, e: &Edges, log2: u32, mode: u8, edge: bool, depth: u32) {
    let n = 1 << log2;
    // SAFETY: by the caller.
    let d = unsafe { std::slice::from_raw_parts_mut(d, (n - 1) * sd + n) };
    P::predict_intra(d, sd, e, log2, mode, edge, depth)
}

/// Is the block of this mode predicted from smoothed samples around it (luma, and chroma of 4:4:4)?
#[inline(always)]
pub const fn smoothed(log2: u32, mode: u8) -> bool {
    if log2 == 2 || mode == 1 {
        return false;
    }
    let m = mode as i32;
    let (a, b) = ((m - 26).abs(), (m - 10).abs());
    (if a < b { a } else { b }) > [7, 1, 0][log2 as usize - 3]
}

/// [`satd`] of a luma block of `1 << log2` samples (4 to 32) for the intra modes in `modes` (bit by
/// mode), into `costs`. `plain`: the samples around it; `smooth`: the same after [`Edges::smooth`] for
/// mode 0.
#[inline]
pub unsafe fn intra_costs<P: Px>(
    a: *const P,
    sa: usize,
    plain: &Edges,
    smooth: &Edges,
    log2: u32,
    modes: u64,
    depth: u32,
    costs: &mut [u32; 35],
) {
    let n = 1 << log2;
    #[cfg(target_arch = "aarch64")]
    let modes = {
        // SAFETY: by the caller.
        unsafe { neon::angular_costs(a, sa, plain, smooth, log2, modes, depth, costs) };
        modes & 3
    };
    #[cfg(target_arch = "x86_64")]
    // SAFETY: by the caller.
    let modes = match unsafe { x86::angular_costs(a, sa, plain, smooth, log2, modes, depth, costs) } {
        true => modes & 3,
        false => modes,
    };
    let mut p = [P::default(); 1024];
    for m in (0..35u8).filter(|m| modes >> m & 1 != 0) {
        // SAFETY: by the caller; the prediction is as large as the block.
        unsafe {
            intra(p.as_mut_ptr(), n, if smoothed(log2, m) { smooth } else { plain }, log2, m, n < 32, depth);
            costs[m as usize] = satd(a, sa, p.as_ptr(), n, n, n);
        }
    }
}

// ---- transform and quantisation

/// Forward transform of a residual of `1 << log2` (4 to 32) to coefficients, tightly packed.
#[inline]
pub fn dct(r: &[i16], stride: usize, out: &mut [i16], log2: u32, depth: u32) {
    let n = 1usize << log2;
    assert!((2..=5).contains(&log2) && r.len() >= (n - 1) * stride + n && out.len() >= n * n && stride >= n);
    best::dct(r, stride, out, log2, depth)
}

/// The transform of 4x4 luma intra blocks.
#[inline]
pub fn dst(r: &[i16], stride: usize, out: &mut [i16], depth: u32) {
    assert!(r.len() >= 3 * stride + 4 && out.len() >= 16 && stride >= 4);
    best::dst(r, stride, out, depth)
}

/// Coefficients to residual samples, in place and tightly packed, exactly as a decoder does.
/// (`c` has room for what happens in between.)
#[inline]
pub fn undo(c: &mut Coeffs, r: Residual, depth: u32) {
    inverse(c, r, depth)
}

/// Coefficients added to a prediction that is in place, as a decoder does. They are destroyed.
#[inline]
pub unsafe fn undo_add<P: Px>(d: *mut P, sd: usize, c: &mut Coeffs, r: Residual, depth: u32) {
    let n = 1 << r.log2;
    // SAFETY: by the caller.
    let d = unsafe { std::slice::from_raw_parts_mut(d, (n - 1) * sd + n) };
    P::add_residual(d, sd, c, r, depth)
}

/// What a level of 1 is worth at `qp % 6`, for [`dequantise`].
pub const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];
/// The inverse of it, for [`quantise`].
pub const QUANT_SCALE: [i32; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// The shift of [`quantise`] for blocks of `1 << log2` at `qp` (from 0, with the offset of the depth in
/// it). Rounding to the nearest adds half of it, `1 << (shift - 1)`.
#[inline(always)]
pub const fn quant_shift(qp: i32, log2: u32, depth: u32) -> u32 {
    (29 + qp / 6) as u32 - log2 - depth
}

/// Levels of coefficients (a multiple of 16): `(|c| * scale + add) >> shift` with their sign. Returns
/// how many are not 0.
#[inline]
pub fn quantise(c: &[i16], level: &mut [i16], scale: i32, add: i32, shift: u32) -> u32 {
    assert!(c.len() == level.len() && c.len() % 16 == 0 && (0..=32767).contains(&scale) && shift < 31);
    best::quantise(c, level, scale, add, shift)
}

/// The levels of a block of 4x4 at `at` in rows of `stride`, row by row, and a bit for each that is not 0.
#[inline(always)]
pub fn four_by_four(levels: &[i16], at: usize, stride: usize) -> ([i16; 16], u32) {
    let l = &levels[at..at + 3 * stride + 4];
    let rows: [&[i16; 4]; 4] = [0, 1, 2, 3].map(|r| l[r * stride..].first_chunk().expect("four"));
    let mut v = [0i16; 16];
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of x86-64, and the rows have four words each.
    unsafe {
        use std::arch::x86_64::*;
        let two = |a: &[i16; 4], b: &[i16; 4]| {
            _mm_unpacklo_epi64(_mm_loadl_epi64(a.as_ptr().cast()), _mm_loadl_epi64(b.as_ptr().cast()))
        };
        let (a, b) = (two(rows[0], rows[1]), two(rows[2], rows[3]));
        _mm_storeu_si128(v.as_mut_ptr().cast(), a);
        _mm_storeu_si128(v.as_mut_ptr().add(8).cast(), b);
        let none = _mm_cmpeq_epi8(_mm_packs_epi16(a, b), _mm_setzero_si128());
        (v, !_mm_movemask_epi8(none) as u32 & 0xffff)
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of arm64, and the rows have four words each.
    unsafe {
        use std::arch::aarch64::*;
        const BITS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        let two = |a: &[i16; 4], b: &[i16; 4]| vcombine_s16(vld1_s16(a.as_ptr()), vld1_s16(b.as_ptr()));
        let (a, b) = (two(rows[0], rows[1]), two(rows[2], rows[3]));
        vst1q_s16(v.as_mut_ptr(), a);
        vst1q_s16(v.as_mut_ptr().add(8), b);
        let bits = vld1q_u16(BITS.as_ptr());
        let some = |v| vaddvq_u16(vandq_u16(vtstq_s16(v, v), bits)) as u32;
        (v, some(a) | some(b) << 8)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for (v, r) in v.chunks_mut(4).zip(rows) {
            v.copy_from_slice(r);
        }
        (v, v.iter().enumerate().fold(0, |m, (i, v)| m | ((*v != 0) as u32) << i))
    }
}

/// The coefficients a decoder makes of levels (a multiple of 16), for blocks of `1 << log2` without a
/// scaling list. `qp`: as for [`quant_shift`].
#[inline]
pub fn dequantise(level: &[i16], c: &mut [i16], qp: i32, log2: u32, depth: u32) {
    assert!(c.len() == level.len() && c.len() % 16 == 0 && (0..=3 + 6 * depth as i32).contains(&qp));
    // (the factor of 16 of a flat scaling list is in the shift)
    let shift = depth as i32 + log2 as i32 - 9 - qp / 6;
    best::dequantise(level, c, LEVEL_SCALE[qp as usize % 6], shift)
}

// ---- sample adaptive offset

/// By category 1 to 4 (valley, half a valley, half a peak, peak): the sum of original minus
/// reconstructed samples, and their number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Edge {
    pub sum: [i32; 4],
    pub count: [u32; 4],
}

/// The same by band.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Band {
    pub sum: [i32; 32],
    pub count: [u32; 32],
}

/// Statistics of edge offset: samples are compared with those `step` before and behind them (1,
/// stride, stride + 1 or stride - 1 for the classes 0 to 3).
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
    // SAFETY: by the caller.
    unsafe { best::sao_edge(rec, sr, org, so, w, h, step) }
}

/// Statistics of band offset.
#[inline]
pub unsafe fn sao_band<P: Px>(
    rec: *const P,
    sr: usize,
    org: *const P,
    so: usize,
    w: usize,
    h: usize,
    depth: u32,
) -> Band {
    // SAFETY: by the caller.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if P::EIGHT && w >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let mut b = x86::sao_band(rec.cast(), sr, org.cast(), so, w & !31, h);
            if w % 32 != 0 {
                let x = w & !31;
                let more = scalar::sao_band(rec.add(x), sr, org.add(x), so, w - x, h, depth);
                for i in 0..32 {
                    b.sum[i] += more.sum[i];
                    b.count[i] += more.count[i];
                }
            }
            return b;
        }
        scalar::sao_band(rec, sr, org, so, w, h, depth)
    }
}
