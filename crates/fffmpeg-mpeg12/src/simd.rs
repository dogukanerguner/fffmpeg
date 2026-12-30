//! Rows of 8 or 16 samples in one register: NEON on AArch64, SSE2 (which every x86-64
//! processor has) on x86-64, an array elsewhere. All of them give the same samples.
//!
//! `N` is 8 or 16; of a row of 8 the upper half of the register holds zeros.
//!
//! The encoder also needs eight coefficients at a time: [`Cpu`].
#![allow(unsafe_code)]

/// What the encoder calculates with: eight values at a time. Every implementation gives the
/// same bits (there are no fused operations, and all of them keep the order).
///
/// The functions of [`Avx2`] may only be called where the processor has AVX2.
pub(crate) trait Cpu: Copy {
    /// Eight `f32`.
    type F: Copy;
    /// Eight `i16`.
    type I: Copy;

    fn splat(v: f32) -> Self::F;
    /// Eight samples less eight others.
    ///
    /// # Safety
    /// Eight bytes can be read at each pointer.
    unsafe fn difference(a: *const u8, b: *const u8) -> Self::F;
    fn load(v: &[f32; 8]) -> Self::F;
    fn store(v: Self::F) -> [f32; 8];
    fn add(a: Self::F, b: Self::F) -> Self::F;
    fn sub(a: Self::F, b: Self::F) -> Self::F;
    fn mul(a: Self::F, b: Self::F) -> Self::F;
    fn transpose(m: [Self::F; 8]) -> [Self::F; 8];
    /// `min(|c| * recip + bias, most)`, cut off, with the sign of `c`.
    fn quantise(c: Self::F, recip: Self::F, bias: Self::F, most: Self::F) -> Self::I;
    fn levels(v: Self::I) -> [i16; 8];
    /// A bit for each value that is not zero, the first one lowest.
    fn occupied(m: [Self::I; 8]) -> u64;
    /// [`crate::dct::reconstruct_known`]
    fn reconstruct<const ADD: bool>(block: &[i16; 64], places: u32, out: &mut [u8], stride: usize);
}

#[cfg(target_arch = "aarch64")]
pub(crate) type Native = Neon;
#[cfg(target_arch = "x86_64")]
pub(crate) type Native = Sse2;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) type Native = Portable;

/// Sum of absolute differences of `h` (8 or 16) rows of 16 samples from those at `b`, moved by
/// half a sample to the right (`HX`) and down (`HY`). Any number from `limit` on may be given
/// for one that is not below it.
#[inline(always)]
pub(crate) fn sad<const HX: bool, const HY: bool>(
    a: &[u8],
    pitch: usize,
    b: &[u8],
    stride: usize,
    h: usize,
    limit: u32,
) -> u32 {
    let far = pitch.max(stride) < 1 << 24 && (1..=16).contains(&h);
    let (right, below) = (usize::from(HX), usize::from(HY));
    assert!(far && a.len() >= (h - 1) * pitch + 16 && b.len() >= (h - 1 + below) * stride + 16 + right);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    // SAFETY: `y` is below h (below h + 1 with `HY`), `x` 0 or with `HX` 1, as checked above.
    let at = |x: usize, y: usize| unsafe { load::<16>(b.add(y * stride + x)) };
    // SAFETY: `y` is below h, as checked above.
    let own = |y: usize| unsafe { load::<16>(a.add(y * pitch)) };
    let mut total = nothing();
    let mut above = at(0, 0);
    let mut above2 = if HX && HY { sums(above, at(1, 0)) } else { sums(above, above) };
    for y in 0..h {
        let p = match (HX, HY) {
            (false, false) => at(0, y),
            (true, false) => mean(at(0, y), at(1, y)),
            (false, true) => {
                let next = at(0, y + 1);
                let p = mean(above, next);
                above = next;
                p
            }
            (true, true) => {
                let next = sums(at(0, y + 1), at(1, y + 1));
                let p = mean4(above2, next);
                above2 = next;
                p
            }
        };
        total = differences(total, own(y), p);
        if y == 7 && h > 8 {
            let half = total_of(total);
            if half >= limit {
                return half;
            }
        }
    }
    total_of(total)
}

#[cfg(target_arch = "aarch64")]
pub(crate) use arm::*;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) use portable::*;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::*;

/// Eight rows of eight samples: `v` everywhere, or with `ADD` more by `v`, limited to samples.
#[inline(always)]
pub(crate) fn level<const ADD: bool>(v: i32, out: &mut [u8], stride: usize) {
    assert!(stride < 1 << 24 && out.len() >= stride * 7 + 8);
    let (more, less) = (v.clamp(0, 255) as u8, (-v).clamp(0, 255) as u8);
    let (more, less) = (pair(more, 0), pair(less, 0));
    for y in 0..8 {
        // SAFETY: `y` is below 8; the length is checked above.
        unsafe {
            let to = out.as_mut_ptr().add(y * stride);
            store::<8>(to, if ADD { shifted(load::<8>(to), more, less) } else { more });
        }
    }
}

/// The squared differences of 8 rows of 8 samples.
#[inline(always)]
pub(crate) fn squares(a: &[u8], step: usize, b: &[u8], pitch: usize) -> u32 {
    assert!(step.max(pitch) < 1 << 24 && a.len() >= step * 7 + 8 && b.len() >= pitch * 7 + 8);
    let mut t = no_squares();
    for y in 0..4 {
        // SAFETY: `y * 2 + 1` is below 8; the lengths are checked above.
        let two = |p: &[u8], step: usize| unsafe {
            let p = p.as_ptr().add(y * 2 * step);
            beside(load::<8>(p), load::<8>(p.add(step)))
        };
        t = squared(t, two(a, step), two(b, pitch));
    }
    sum_of(t)
}

/// The sum of the differences of 16 rows of 16 samples (`a - b`), and that of their squares.
#[inline(always)]
pub(crate) fn sum_and_squares(a: &[u8], step: usize, b: &[u8], pitch: usize) -> (i32, i32) {
    assert!(step.max(pitch) < 1 << 24 && a.len() >= step * 15 + 16 && b.len() >= pitch * 15 + 16);
    let zero = pair(0, 0);
    let (mut own, mut other, mut t) = (nothing(), nothing(), no_squares());
    for y in 0..16 {
        // SAFETY: `y` is below 16; the lengths are checked above.
        let (p, q) = unsafe { (load::<16>(a.as_ptr().add(y * step)), load::<16>(b.as_ptr().add(y * pitch))) };
        own = differences(own, p, zero);
        other = differences(other, q, zero);
        t = squared(t, p, q);
    }
    (total_of(own) as i32 - total_of(other) as i32, sum_of(t) as i32)
}

/// The absolute differences of 8 rows of 8 samples from `left`, and of the 8 beside from `right`.
#[inline(always)]
pub(crate) fn sums_from(a: &[u8], pitch: usize, left: u8, right: u8) -> (u32, u32) {
    assert!(pitch < 1 << 24 && a.len() >= 7 * pitch + 16);
    let (from, mut t) = (pair(left, right), nothing());
    for y in 0..8 {
        // SAFETY: `y` is below 8; the length is checked above.
        t = differences(t, unsafe { load::<16>(a.as_ptr().add(y * pitch)) }, from);
    }
    halves(t)
}

/// The differences of two blocks of eight columns and `h` (up to 16) rows, `u` and `v`, from
/// what lies side by side in `patch`, 16 apart.
#[inline(always)]
pub(crate) fn sad_beside(u: &[u8], v: &[u8], pitch: usize, patch: &[u8; 256], h: usize) -> u32 {
    let far = pitch < 1 << 24 && (1..=16).contains(&h);
    assert!(far && u.len().min(v.len()) >= (h - 1) * pitch + 8);
    let mut t = nothing();
    for y in 0..h {
        // SAFETY: `y` is below h; the lengths are checked above, and `patch` has 16 rows.
        unsafe {
            let own = beside(load::<8>(u.as_ptr().add(y * pitch)), load::<8>(v.as_ptr().add(y * pitch)));
            t = differences(t, own, load::<16>(patch.as_ptr().add(y * 16)));
        }
    }
    total_of(t)
}

/// The sums of the first eight rows of these blocks.
#[inline(always)]
pub(crate) fn sums_beside(u: &[u8], v: &[u8], pitch: usize) -> (u32, u32) {
    assert!(pitch < 1 << 24 && u.len().min(v.len()) >= 7 * pitch + 8);
    let (mut t, zero) = (nothing(), pair(0, 0));
    for y in 0..8 {
        // SAFETY: `y` is below 8; the lengths are checked above.
        let own = unsafe { beside(load::<8>(u.as_ptr().add(y * pitch)), load::<8>(v.as_ptr().add(y * pitch))) };
        t = differences(t, own, zero);
    }
    halves(t)
}

/// Every sample of `a` the mean of itself and that of `b`.
#[inline(always)]
pub(crate) fn average(a: &mut [u8; 256], b: &[u8; 256]) {
    for y in 0..16 {
        // SAFETY: both have 16 rows of 16.
        unsafe {
            let p = a.as_mut_ptr().add(y * 16);
            store::<16>(p, mean(load::<16>(p), load::<16>(b.as_ptr().add(y * 16))));
        }
    }
}

/// [`sad`] of 16 rows or fewer at four places of `b` at once, without a limit.
#[inline(always)]
pub(crate) fn sad4(a: &[u8], pitch: usize, b: &[u8], at: [usize; 4], stride: usize, h: usize) -> [u32; 4] {
    let far = pitch.max(stride) < 1 << 24 && (1..=16).contains(&h);
    let last = at[0].max(at[1]).max(at[2]).max(at[3]);
    assert!(far && a.len() >= (h - 1) * pitch + 16 && last <= b.len() && b.len() - last >= (h - 1) * stride + 16);
    let mut t = [nothing(); 4];
    for y in 0..h {
        // SAFETY: `y` is below h; the lengths are checked above.
        let own = unsafe { load::<16>(a.as_ptr().add(y * pitch)) };
        for (t, at) in t.iter_mut().zip(at) {
            // SAFETY: as above.
            *t = differences(*t, own, unsafe { load::<16>(b.as_ptr().add(at + y * stride)) });
        }
    }
    [total_of(t[0]), total_of(t[1]), total_of(t[2]), total_of(t[3])]
}

/// [`sad`] half a sample to the left, to the right, above and below of `at` in `b`.
#[inline(always)]
pub(crate) fn sad_around(a: &[u8], pitch: usize, b: &[u8], at: usize, stride: usize, h: usize) -> [u32; 4] {
    let far = pitch.max(stride) < 1 << 24 && (1..=16).contains(&h);
    let inside = at > stride && at <= b.len() && b.len() - at >= h * stride + 17;
    assert!(far && a.len() >= (h - 1) * pitch + 16 && inside);
    // SAFETY: from the row above `at` to the one below the block, and one sample to both sides;
    // the lengths are checked above.
    let row = |y: usize, x: usize| unsafe { load::<16>(b.as_ptr().add(at - stride - 1 + y * stride + x)) };
    let mut t = [nothing(); 4];
    let (mut above, mut own) = (row(0, 1), row(1, 1));
    for y in 0..h {
        // SAFETY: `y` is below h; the length is checked above.
        let a = unsafe { load::<16>(a.as_ptr().add(y * pitch)) };
        let below = row(y + 2, 1);
        t[0] = differences(t[0], a, mean(row(y + 1, 0), own));
        t[1] = differences(t[1], a, mean(own, row(y + 1, 2)));
        t[2] = differences(t[2], a, mean(above, own));
        t[3] = differences(t[3], a, mean(own, below));
        (above, own) = (own, below);
    }
    [total_of(t[0]), total_of(t[1]), total_of(t[2]), total_of(t[3])]
}

#[cfg(target_arch = "aarch64")]
mod arm {
    // SAFETY (of all blocks): NEON is there on every AArch64 processor; `load` and `store` ask
    // their callers for the memory.
    use std::arch::aarch64::*;

    pub(crate) type Row = uint8x16_t;
    /// Sums of two rows.
    pub(crate) type Sums = (uint16x8_t, uint16x8_t);

    /// # Safety
    /// `N` bytes at `p` can be read.
    #[inline(always)]
    pub(crate) unsafe fn load<const N: usize>(p: *const u8) -> Row {
        unsafe {
            if N == 16 {
                vld1q_u8(p)
            } else {
                vcombine_u8(vld1_u8(p), vdup_n_u8(0))
            }
        }
    }

    /// # Safety
    /// `N` bytes at `p` can be written.
    #[inline(always)]
    pub(crate) unsafe fn store<const N: usize>(p: *mut u8, v: Row) {
        unsafe {
            if N == 16 {
                vst1q_u8(p, v)
            } else {
                vst1_u8(p, vget_low_u8(v))
            }
        }
    }

    /// 255 less it. (The mean of two such is the mean rounded down.)
    #[inline(always)]
    pub(crate) fn not(a: Row) -> Row {
        unsafe { vmvnq_u8(a) }
    }

    /// `(a + b + 1) / 2`
    #[inline(always)]
    pub(crate) fn mean(a: Row, b: Row) -> Row {
        unsafe { vrhaddq_u8(a, b) }
    }

    #[inline(always)]
    pub(crate) fn sums(a: Row, b: Row) -> Sums {
        unsafe { (vaddl_u8(vget_low_u8(a), vget_low_u8(b)), vaddl_high_u8(a, b)) }
    }

    /// `(a + b + c + d + 2) / 4`
    #[inline(always)]
    pub(crate) fn mean4(a: Sums, b: Sums) -> Row {
        unsafe { vrshrn_high_n_u16::<2>(vrshrn_n_u16::<2>(vaddq_u16(a.0, b.0)), vaddq_u16(a.1, b.1)) }
    }

    /// The samples from three before to four behind each of `N`, of the `N + 1` at `p`; beyond
    /// both ends they are mirrored.
    ///
    /// # Safety
    /// `N + 1` bytes at `p` can be read.
    #[inline(always)]
    pub(crate) unsafe fn windows<const N: usize, const WIDE: bool>(p: *const u8) -> [Row; 8] {
        unsafe {
            if N == 16 {
                let (a, b) = (vld1q_u8(p), vld1q_u8(p.add(1)));
                let turned = |v: Row| {
                    let v = vrev64q_u8(v);
                    vextq_u8::<8>(v, v)
                };
                let (l, r) = (turned(a), turned(b));
                [
                    vextq_u8::<13>(l, a),
                    vextq_u8::<14>(l, a),
                    vextq_u8::<15>(l, a),
                    a,
                    b,
                    vextq_u8::<1>(b, r),
                    vextq_u8::<2>(b, r),
                    vextq_u8::<3>(b, r),
                ]
            } else {
                let (a, b) = (vld1_u8(p), vld1_u8(p.add(1)));
                let (l, r) = (vcombine_u8(vrev64_u8(a), a), vcombine_u8(b, vrev64_u8(b)));
                [
                    vextq_u8::<5>(l, l),
                    vextq_u8::<6>(l, l),
                    vextq_u8::<7>(l, l),
                    vextq_u8::<8>(l, l),
                    r,
                    vextq_u8::<1>(r, r),
                    vextq_u8::<2>(r, r),
                    vextq_u8::<3>(r, r),
                ]
            }
        }
    }

    /// `between(windows(p))`
    ///
    /// # Safety
    /// As for these.
    #[inline(always)]
    pub(crate) unsafe fn across_wide<const N: usize, const DOWN: bool>(p: *const u8) -> Row {
        // SAFETY: as promised by the caller.
        unsafe { between::<true, DOWN>(windows::<N, true>(p)) }
    }

    /// `between` for each of the first `h` (up to 16) of `h + 1` rows and what is around it;
    /// beyond both ends the rows are mirrored.
    ///
    /// # Safety
    /// None is asked for here.
    #[inline(always)]
    pub(crate) unsafe fn upright_wide<const DOWN: bool>(rows: &[Row; 17], h: usize) -> [Row; 16] {
        let mut out = [rows[0]; 16];
        for (y, out) in out.iter_mut().enumerate().take(h) {
            let at = |i: usize| match y + i {
                i if i < 3 => 2 - i,
                i if i - 3 > h => 2 * h + 4 - i,
                i => i - 3,
            };
            // SAFETY: nothing is asked for.
            *out = unsafe { between::<true, DOWN>(std::array::from_fn(|i| rows[at(i)])) };
        }
        out
    }

    /// `(20 (d + e) - 6 (c + f) + 3 (b + g) - (a + h) + 16 - down) / 32` of eight rows.
    ///
    /// # Safety
    /// None is asked for here.
    #[inline(always)]
    pub(crate) unsafe fn between<const WIDE: bool, const DOWN: bool>([a, b, c, d, e, f, g, h]: [Row; 8]) -> Row {
        unsafe {
            let part = |s: [uint16x8_t; 4]| {
                let v = vmlaq_n_u16(vmulq_n_u16(s[0], 20), s[2], 3);
                let v = vsubq_u16(vmlsq_n_u16(v, s[1], 6), s[3]);
                let v = vreinterpretq_s16_u16(v);
                vqrshrun_n_s16::<5>(if DOWN { vsubq_s16(v, vdupq_n_s16(1)) } else { v })
            };
            let low = |a: Row, b: Row| vaddl_u8(vget_low_u8(a), vget_low_u8(b));
            vcombine_u8(
                part([low(d, e), low(c, f), low(b, g), low(a, h)]),
                part([vaddl_high_u8(d, e), vaddl_high_u8(c, f), vaddl_high_u8(b, g), vaddl_high_u8(a, h)]),
            )
        }
    }

    /// Differences that were added up, of up to 16 rows.
    pub(crate) type Total = (uint16x8_t, uint16x8_t);

    #[inline(always)]
    pub(crate) fn nothing() -> Total {
        unsafe { (vdupq_n_u16(0), vdupq_n_u16(0)) }
    }

    #[inline(always)]
    pub(crate) fn differences(t: Total, a: Row, b: Row) -> Total {
        unsafe { (vabal_u8(t.0, vget_low_u8(a), vget_low_u8(b)), vabal_high_u8(t.1, a, b)) }
    }

    /// The sums over the first and the last eight columns.
    #[inline(always)]
    pub(crate) fn halves(t: Total) -> (u32, u32) {
        unsafe { (vaddlvq_u16(t.0), vaddlvq_u16(t.1)) }
    }

    /// Eight times one value and eight times the other.
    #[inline(always)]
    pub(crate) fn pair(a: u8, b: u8) -> Row {
        unsafe { vcombine_u8(vdup_n_u8(a), vdup_n_u8(b)) }
    }

    /// `a + more - less`, limited after each step.
    #[inline(always)]
    pub(crate) fn shifted(a: Row, more: Row, less: Row) -> Row {
        unsafe { vqsubq_u8(vqaddq_u8(a, more), less) }
    }

    #[inline(always)]
    pub(crate) fn total_of(t: Total) -> u32 {
        unsafe { vaddlvq_u16(vaddq_u16(t.0, t.1)) }
    }

    /// The first halves of two rows.
    #[inline(always)]
    pub(crate) fn beside(a: Row, b: Row) -> Row {
        unsafe { vcombine_u8(vget_low_u8(a), vget_low_u8(b)) }
    }

    /// Squares that were added up.
    pub(crate) type Squares = uint32x4_t;

    #[inline(always)]
    pub(crate) fn no_squares() -> Squares {
        unsafe { vdupq_n_u32(0) }
    }

    #[inline(always)]
    pub(crate) fn squared(t: Squares, a: Row, b: Row) -> Squares {
        unsafe {
            let d = vabdq_u8(a, b);
            let low = vmull_u8(vget_low_u8(d), vget_low_u8(d));
            vpadalq_u16(vpadalq_u16(t, low), vmull_high_u8(d, d))
        }
    }

    #[inline(always)]
    pub(crate) fn sum_of(t: Squares) -> u32 {
        unsafe { vaddvq_u32(t) }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Neon;

    impl super::Cpu for Neon {
        type F = [float32x4_t; 2];
        type I = int16x8_t;

        #[inline(always)]
        fn splat(v: f32) -> Self::F {
            unsafe { [vdupq_n_f32(v); 2] }
        }
        #[inline(always)]
        unsafe fn difference(a: *const u8, b: *const u8) -> Self::F {
            unsafe {
                let d = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(a), vld1_u8(b)));
                [vcvtq_f32_s32(vmovl_s16(vget_low_s16(d))), vcvtq_f32_s32(vmovl_high_s16(d))]
            }
        }
        #[inline(always)]
        fn load(v: &[f32; 8]) -> Self::F {
            unsafe { [vld1q_f32(v.as_ptr()), vld1q_f32(v.as_ptr().add(4))] }
        }
        #[inline(always)]
        fn store(v: Self::F) -> [f32; 8] {
            let mut o = [0.0; 8];
            unsafe {
                vst1q_f32(o.as_mut_ptr(), v[0]);
                vst1q_f32(o.as_mut_ptr().add(4), v[1]);
            }
            o
        }
        #[inline(always)]
        fn add(a: Self::F, b: Self::F) -> Self::F {
            unsafe { [vaddq_f32(a[0], b[0]), vaddq_f32(a[1], b[1])] }
        }
        #[inline(always)]
        fn sub(a: Self::F, b: Self::F) -> Self::F {
            unsafe { [vsubq_f32(a[0], b[0]), vsubq_f32(a[1], b[1])] }
        }
        #[inline(always)]
        fn mul(a: Self::F, b: Self::F) -> Self::F {
            unsafe { [vmulq_f32(a[0], b[0]), vmulq_f32(a[1], b[1])] }
        }
        #[inline(always)]
        fn transpose(m: [Self::F; 8]) -> [Self::F; 8] {
            let four = |a: float32x4_t, b, c, d| unsafe {
                let (p, q) = (vtrn1q_f32(a, b), vtrn2q_f32(a, b));
                let (r, s) = (vtrn1q_f32(c, d), vtrn2q_f32(c, d));
                let wide = |v| vreinterpretq_f64_f32(v);
                let (p, q, r, s) = (wide(p), wide(q), wide(r), wide(s));
                [vtrn1q_f64(p, r), vtrn1q_f64(q, s), vtrn2q_f64(p, r), vtrn2q_f64(q, s)]
                    .map(|v| vreinterpretq_f32_f64(v))
            };
            let a = four(m[0][0], m[1][0], m[2][0], m[3][0]);
            let b = four(m[4][0], m[5][0], m[6][0], m[7][0]);
            let c = four(m[0][1], m[1][1], m[2][1], m[3][1]);
            let d = four(m[4][1], m[5][1], m[6][1], m[7][1]);
            [
                [a[0], b[0]],
                [a[1], b[1]],
                [a[2], b[2]],
                [a[3], b[3]],
                [c[0], d[0]],
                [c[1], d[1]],
                [c[2], d[2]],
                [c[3], d[3]],
            ]
        }
        #[inline(always)]
        fn quantise(c: Self::F, recip: Self::F, bias: Self::F, most: Self::F) -> int16x8_t {
            let half = |i: usize| unsafe {
                let l = vaddq_f32(vmulq_f32(vabsq_f32(c[i]), recip[i]), bias[i]);
                let l = vcvtq_s32_f32(vminq_f32(l, most[i]));
                let sign = vshrq_n_s32::<31>(vreinterpretq_s32_f32(c[i]));
                vsubq_s32(veorq_s32(l, sign), sign)
            };
            unsafe { vmovn_high_s32(vmovn_s32(half(0)), half(1)) }
        }
        #[inline(always)]
        fn levels(v: int16x8_t) -> [i16; 8] {
            let mut o = [0; 8];
            unsafe { vst1q_s16(o.as_mut_ptr(), v) };
            o
        }
        #[inline(always)]
        fn occupied(m: [int16x8_t; 8]) -> u64 {
            const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            unsafe {
                let bits = vld1q_u8(BITS.as_ptr());
                let two = |a, b| vandq_u8(vmovn_high_u16(vmovn_u16(vtstq_s16(a, a)), vtstq_s16(b, b)), bits);
                let (a, b) = (vpaddq_u8(two(m[0], m[1]), two(m[2], m[3])), vpaddq_u8(two(m[4], m[5]), two(m[6], m[7])));
                let c = vpaddq_u8(a, b);
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(c, c)))
            }
        }
        #[inline(always)]
        fn reconstruct<const ADD: bool>(block: &[i16; 64], places: u32, out: &mut [u8], stride: usize) {
            crate::dct::reconstruct_known::<false, ADD>(block, places, out, stride);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    // SAFETY (of all blocks): SSE2 is there on every x86-64 processor; `load` and `store` ask
    // their callers for the memory.
    use std::arch::x86_64::*;

    pub(crate) type Row = __m128i;
    /// The mean of two rows, and what was lost.
    pub(crate) type Sums = (__m128i, __m128i);

    /// # Safety
    /// `N` bytes at `p` can be read.
    #[inline(always)]
    pub(crate) unsafe fn load<const N: usize>(p: *const u8) -> Row {
        unsafe {
            if N == 16 {
                _mm_loadu_si128(p.cast())
            } else {
                _mm_loadl_epi64(p.cast())
            }
        }
    }

    /// # Safety
    /// `N` bytes at `p` can be written.
    #[inline(always)]
    pub(crate) unsafe fn store<const N: usize>(p: *mut u8, v: Row) {
        unsafe {
            if N == 16 {
                _mm_storeu_si128(p.cast(), v)
            } else {
                _mm_storel_epi64(p.cast(), v)
            }
        }
    }

    /// 255 less it. (The mean of two such is the mean rounded down.)
    #[inline(always)]
    pub(crate) fn not(a: Row) -> Row {
        unsafe { _mm_xor_si128(a, _mm_set1_epi8(-1)) }
    }

    /// `(a + b + 1) / 2`
    #[inline(always)]
    pub(crate) fn mean(a: Row, b: Row) -> Row {
        unsafe { _mm_avg_epu8(a, b) }
    }

    #[inline(always)]
    pub(crate) fn sums(a: Row, b: Row) -> Sums {
        unsafe { (_mm_avg_epu8(a, b), _mm_xor_si128(a, b)) }
    }

    /// `(a + b + c + d + 2) / 4`: the mean of the means is one too much where both steps were
    /// rounded up.
    #[inline(always)]
    pub(crate) fn mean4(a: Sums, b: Sums) -> Row {
        unsafe {
            let lost = _mm_and_si128(_mm_or_si128(a.1, b.1), _mm_xor_si128(a.0, b.0));
            _mm_sub_epi8(_mm_avg_epu8(a.0, b.0), _mm_and_si128(lost, _mm_set1_epi8(1)))
        }
    }

    /// The samples from three before to four behind each of `N`, of the `N + 1` at `p`; beyond
    /// both ends they are mirrored. `WIDE` where there is AVX2.
    ///
    /// # Safety
    /// `N + 1` bytes at `p` can be read, and the processor has AVX2 if `WIDE`.
    #[inline(always)]
    pub(crate) unsafe fn windows<const N: usize, const WIDE: bool>(p: *const u8) -> [Row; 8] {
        unsafe {
            if !WIDE {
                let mut line = [0u8; 32];
                std::ptr::copy_nonoverlapping(p, line.as_mut_ptr().add(3), N + 1);
                for i in 0..3 {
                    line[2 - i] = line[3 + i];
                    line[N + 4 + i] = line[N + 3 - i];
                }
                // (up to 7 + 16 of the 32)
                return std::array::from_fn(|k| load::<N>(line.as_ptr().add(k)));
            }
            let turn = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            let (a, b) = (load::<N>(p), load::<N>(p.add(1)));
            // (of eight the turned ones are in the upper half)
            let (l, r) = (_mm_shuffle_epi8(a, turn), _mm_shuffle_epi8(b, turn));
            if N == 16 {
                [
                    _mm_alignr_epi8::<13>(a, l),
                    _mm_alignr_epi8::<14>(a, l),
                    _mm_alignr_epi8::<15>(a, l),
                    a,
                    b,
                    _mm_alignr_epi8::<1>(r, b),
                    _mm_alignr_epi8::<2>(r, b),
                    _mm_alignr_epi8::<3>(r, b),
                ]
            } else {
                let r = _mm_or_si128(b, r);
                [
                    _mm_alignr_epi8::<13>(a, l),
                    _mm_alignr_epi8::<14>(a, l),
                    _mm_alignr_epi8::<15>(a, l),
                    a,
                    b,
                    _mm_srli_si128::<1>(r),
                    _mm_srli_si128::<2>(r),
                    _mm_srli_si128::<3>(r),
                ]
            }
        }
    }

    /// `(20 (d + e) - 6 (c + f) + 3 (b + g) - (a + h) + 16 - down) / 32` of eight rows.
    ///
    /// # Safety
    /// The processor has AVX2 if `WIDE`.
    #[inline(always)]
    pub(crate) unsafe fn between<const WIDE: bool, const DOWN: bool>([a, b, c, d, e, f, g, h]: [Row; 8]) -> Row {
        let half = if DOWN { 15 } else { 16 };
        unsafe {
            if WIDE {
                let sum = |a, b| _mm256_add_epi16(_mm256_cvtepu8_epi16(a), _mm256_cvtepu8_epi16(b));
                let times = |a, n| _mm256_mullo_epi16(a, _mm256_set1_epi16(n));
                let v = _mm256_add_epi16(times(sum(d, e), 20), times(sum(b, g), 3));
                let v = _mm256_sub_epi16(_mm256_sub_epi16(v, times(sum(c, f), 6)), sum(a, h));
                let v = _mm256_srai_epi16::<5>(_mm256_add_epi16(v, _mm256_set1_epi16(half)));
                return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            }
            let zero = _mm_setzero_si128();
            let part = |s: [__m128i; 4]| {
                let times = |a, n| _mm_mullo_epi16(a, _mm_set1_epi16(n));
                let v = _mm_add_epi16(times(s[0], 20), times(s[2], 3));
                let v = _mm_sub_epi16(_mm_sub_epi16(v, times(s[1], 6)), s[3]);
                _mm_srai_epi16::<5>(_mm_add_epi16(v, _mm_set1_epi16(half)))
            };
            let low = |a, b| _mm_add_epi16(_mm_unpacklo_epi8(a, zero), _mm_unpacklo_epi8(b, zero));
            let high = |a, b| _mm_add_epi16(_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(b, zero));
            _mm_packus_epi16(
                part([low(d, e), low(c, f), low(b, g), low(a, h)]),
                part([high(d, e), high(c, f), high(b, g), high(a, h)]),
            )
        }
    }

    /// `between(windows(p))` with AVX2: the neighbours lie side by side here, so that they can be
    /// multiplied and added in pairs.
    ///
    /// # Safety
    /// `N + 1` bytes at `p` can be read, and the processor has AVX2.
    #[inline(always)]
    pub(crate) unsafe fn across_wide<const N: usize, const DOWN: bool>(p: *const u8) -> Row {
        unsafe {
            let turn = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            let (a, b) = (load::<N>(p), load::<N>(p.add(1)));
            let (l, r) = (_mm_shuffle_epi8(a, turn), _mm_shuffle_epi8(b, turn));
            // for each eight results the 15 samples from three before the first one on
            let (first, second) = if N == 16 {
                (_mm_alignr_epi8::<13>(a, l), _mm_alignr_epi8::<4>(r, b))
            } else {
                let b = _mm_or_si128(b, r);
                // (up to the eighth, and from there on)
                let first = _mm_alignr_epi8::<13>(a, l);
                (_mm_unpacklo_epi64(first, _mm_srli_si128::<4>(b)), _mm_setzero_si128())
            };
            let s = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(first), second);
            let pairs = |from: i8, x: i8, y: i8| {
                let f = |i: i8| from + i;
                let at = _mm_set_epi8(
                    f(8),
                    f(7),
                    f(7),
                    f(6),
                    f(6),
                    f(5),
                    f(5),
                    f(4),
                    f(4),
                    f(3),
                    f(3),
                    f(2),
                    f(2),
                    f(1),
                    f(1),
                    f(0),
                );
                let by = _mm256_set1_epi16(i16::from_le_bytes([x as u8, y as u8]));
                _mm256_maddubs_epi16(_mm256_shuffle_epi8(s, _mm256_broadcastsi128_si256(at)), by)
            };
            let v = _mm256_add_epi16(
                _mm256_add_epi16(pairs(0, -1, 3), pairs(2, -6, 20)),
                _mm256_add_epi16(pairs(4, 20, -6), pairs(6, 3, -1)),
            );
            let v = _mm256_srai_epi16::<5>(_mm256_add_epi16(v, _mm256_set1_epi16(if DOWN { 15 } else { 16 })));
            _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
        }
    }

    /// `between` for each of the first `h` (up to 16) of `h + 1` rows and what is around it, with
    /// AVX2; beyond both ends the rows are mirrored.
    ///
    /// # Safety
    /// The processor has AVX2.
    #[inline(always)]
    pub(crate) unsafe fn upright_wide<const DOWN: bool>(rows: &[Row; 17], h: usize) -> [Row; 16] {
        unsafe {
            let h = h.clamp(3, 16);
            let mut r = [_mm256_setzero_si256(); 23];
            for (r, row) in r[3..].iter_mut().zip(&rows[..=h]) {
                *r = _mm256_cvtepu8_epi16(*row);
            }
            for i in 0..3 {
                r[2 - i] = r[3 + i];
                r[h + 4 + i] = r[h + 3 - i];
            }
            let mut out = [_mm_setzero_si128(); 16];
            let half = _mm256_set1_epi16(if DOWN { 15 } else { 16 });
            for (r, out) in r.windows(8).zip(&mut out[..h]) {
                let sum = |a: usize, b: usize| _mm256_add_epi16(r[a], r[b]);
                let times = |a, n| _mm256_mullo_epi16(a, _mm256_set1_epi16(n));
                let v = _mm256_add_epi16(times(sum(3, 4), 20), times(sum(1, 6), 3));
                let v = _mm256_sub_epi16(_mm256_sub_epi16(v, times(sum(2, 5), 6)), sum(0, 7));
                let v = _mm256_srai_epi16::<5>(_mm256_add_epi16(v, half));
                *out = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            }
            out
        }
    }

    /// Differences that were added up.
    pub(crate) type Total = __m128i;

    #[inline(always)]
    pub(crate) fn nothing() -> Total {
        unsafe { _mm_setzero_si128() }
    }

    #[inline(always)]
    pub(crate) fn differences(t: Total, a: Row, b: Row) -> Total {
        unsafe { _mm_add_epi32(t, _mm_sad_epu8(a, b)) }
    }

    /// The sums over the first and the last eight columns.
    #[inline(always)]
    pub(crate) fn halves(t: Total) -> (u32, u32) {
        unsafe { (_mm_cvtsi128_si32(t) as u32, _mm_cvtsi128_si32(_mm_unpackhi_epi64(t, t)) as u32) }
    }

    /// Eight times one value and eight times the other.
    #[inline(always)]
    pub(crate) fn pair(a: u8, b: u8) -> Row {
        unsafe { _mm_unpacklo_epi64(_mm_set1_epi8(a as i8), _mm_set1_epi8(b as i8)) }
    }

    /// `a + more - less`, limited after each step.
    #[inline(always)]
    pub(crate) fn shifted(a: Row, more: Row, less: Row) -> Row {
        unsafe { _mm_subs_epu8(_mm_adds_epu8(a, more), less) }
    }

    #[inline(always)]
    pub(crate) fn total_of(t: Total) -> u32 {
        unsafe { _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_unpackhi_epi64(t, t))) as u32 }
    }

    /// Four rows of four, turned.
    /// The first halves of two rows.
    #[inline(always)]
    pub(crate) fn beside(a: Row, b: Row) -> Row {
        unsafe { _mm_unpacklo_epi64(a, b) }
    }

    /// Squares that were added up.
    pub(crate) type Squares = __m128i;

    #[inline(always)]
    pub(crate) fn no_squares() -> Squares {
        unsafe { _mm_setzero_si128() }
    }

    #[inline(always)]
    pub(crate) fn squared(t: Squares, a: Row, b: Row) -> Squares {
        unsafe {
            let (d, zero) = (_mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a)), _mm_setzero_si128());
            let (low, high) = (_mm_unpacklo_epi8(d, zero), _mm_unpackhi_epi8(d, zero));
            _mm_add_epi32(t, _mm_add_epi32(_mm_madd_epi16(low, low), _mm_madd_epi16(high, high)))
        }
    }

    #[inline(always)]
    pub(crate) fn sum_of(t: Squares) -> u32 {
        unsafe {
            let t = _mm_add_epi32(t, _mm_shuffle_epi32::<0b01_00_11_10>(t));
            _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32::<0b10_11_00_01>(t))) as u32
        }
    }

    #[inline(always)]
    fn four(a: __m128, b: __m128, c: __m128, d: __m128) -> [__m128; 4] {
        unsafe {
            let (p, q) = (_mm_unpacklo_ps(a, b), _mm_unpackhi_ps(a, b));
            let (r, s) = (_mm_unpacklo_ps(c, d), _mm_unpackhi_ps(c, d));
            [_mm_movelh_ps(p, r), _mm_movehl_ps(r, p), _mm_movelh_ps(q, s), _mm_movehl_ps(s, q)]
        }
    }

    #[inline(always)]
    fn occupied(m: [__m128i; 8]) -> u64 {
        let mut bits = 0;
        for i in 0..4 {
            // (what is not zero is not zero after the saturation)
            let empty = unsafe {
                _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_packs_epi16(m[i * 2], m[i * 2 + 1]), _mm_setzero_si128()))
            };
            bits |= u64::from(!empty as u16) << (i * 16);
        }
        bits
    }

    #[inline(always)]
    fn eight(v: __m128i) -> [i16; 8] {
        let mut o = [0; 8];
        unsafe { _mm_storeu_si128(o.as_mut_ptr().cast(), v) };
        o
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Sse2;

    impl super::Cpu for Sse2 {
        type F = [__m128; 2];
        type I = __m128i;

        #[inline(always)]
        fn splat(v: f32) -> Self::F {
            unsafe { [_mm_set1_ps(v); 2] }
        }
        #[inline(always)]
        unsafe fn difference(a: *const u8, b: *const u8) -> Self::F {
            unsafe {
                let zero = _mm_setzero_si128();
                let row = |p: *const u8| _mm_unpacklo_epi8(_mm_loadl_epi64(p.cast()), zero);
                let d = _mm_sub_epi16(row(a), row(b));
                let half = |v| _mm_cvtepi32_ps(_mm_srai_epi32::<16>(v));
                [half(_mm_unpacklo_epi16(d, d)), half(_mm_unpackhi_epi16(d, d))]
            }
        }
        #[inline(always)]
        fn load(v: &[f32; 8]) -> Self::F {
            unsafe { [_mm_loadu_ps(v.as_ptr()), _mm_loadu_ps(v.as_ptr().add(4))] }
        }
        #[inline(always)]
        fn store(v: Self::F) -> [f32; 8] {
            let mut o = [0.0; 8];
            unsafe {
                _mm_storeu_ps(o.as_mut_ptr(), v[0]);
                _mm_storeu_ps(o.as_mut_ptr().add(4), v[1]);
            }
            o
        }
        #[inline(always)]
        fn add(a: Self::F, b: Self::F) -> Self::F {
            unsafe { [_mm_add_ps(a[0], b[0]), _mm_add_ps(a[1], b[1])] }
        }
        #[inline(always)]
        fn sub(a: Self::F, b: Self::F) -> Self::F {
            unsafe { [_mm_sub_ps(a[0], b[0]), _mm_sub_ps(a[1], b[1])] }
        }
        #[inline(always)]
        fn mul(a: Self::F, b: Self::F) -> Self::F {
            unsafe { [_mm_mul_ps(a[0], b[0]), _mm_mul_ps(a[1], b[1])] }
        }
        #[inline(always)]
        fn transpose(m: [Self::F; 8]) -> [Self::F; 8] {
            let a = four(m[0][0], m[1][0], m[2][0], m[3][0]);
            let b = four(m[4][0], m[5][0], m[6][0], m[7][0]);
            let c = four(m[0][1], m[1][1], m[2][1], m[3][1]);
            let d = four(m[4][1], m[5][1], m[6][1], m[7][1]);
            [
                [a[0], b[0]],
                [a[1], b[1]],
                [a[2], b[2]],
                [a[3], b[3]],
                [c[0], d[0]],
                [c[1], d[1]],
                [c[2], d[2]],
                [c[3], d[3]],
            ]
        }
        #[inline(always)]
        fn quantise(c: Self::F, recip: Self::F, bias: Self::F, most: Self::F) -> __m128i {
            let half = |i: usize| unsafe {
                let size = _mm_andnot_ps(_mm_set1_ps(-0.0), c[i]);
                let l = _mm_add_ps(_mm_mul_ps(size, recip[i]), bias[i]);
                let l = _mm_cvttps_epi32(_mm_min_ps(l, most[i]));
                let sign = _mm_srai_epi32::<31>(_mm_castps_si128(c[i]));
                _mm_sub_epi32(_mm_xor_si128(l, sign), sign)
            };
            unsafe { _mm_packs_epi32(half(0), half(1)) }
        }
        #[inline(always)]
        fn levels(v: __m128i) -> [i16; 8] {
            eight(v)
        }
        #[inline(always)]
        fn occupied(m: [__m128i; 8]) -> u64 {
            occupied(m)
        }
        #[inline(always)]
        fn reconstruct<const ADD: bool>(block: &[i16; 64], places: u32, out: &mut [u8], stride: usize) {
            crate::dct::reconstruct_known::<false, ADD>(block, places, out, stride);
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Avx2;

    impl super::Cpu for Avx2 {
        type F = __m256;
        type I = __m128i;

        #[inline(always)]
        fn splat(v: f32) -> __m256 {
            unsafe { _mm256_set1_ps(v) }
        }
        #[inline(always)]
        unsafe fn difference(a: *const u8, b: *const u8) -> __m256 {
            unsafe {
                let row = |p: *const u8| _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()));
                _mm256_cvtepi32_ps(_mm256_sub_epi32(row(a), row(b)))
            }
        }
        #[inline(always)]
        fn load(v: &[f32; 8]) -> __m256 {
            unsafe { _mm256_loadu_ps(v.as_ptr()) }
        }
        #[inline(always)]
        fn store(v: __m256) -> [f32; 8] {
            let mut o = [0.0; 8];
            unsafe { _mm256_storeu_ps(o.as_mut_ptr(), v) };
            o
        }
        #[inline(always)]
        fn add(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_add_ps(a, b) }
        }
        #[inline(always)]
        fn sub(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_sub_ps(a, b) }
        }
        #[inline(always)]
        fn mul(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_mul_ps(a, b) }
        }
        #[inline(always)]
        fn transpose(m: [__m256; 8]) -> [__m256; 8] {
            // as `four`, in both halves
            let four = |a: __m256, b, c, d| unsafe {
                let (p, q) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
                let (r, s) = (_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
                [
                    _mm256_shuffle_ps::<0b01_00_01_00>(p, r),
                    _mm256_shuffle_ps::<0b11_10_11_10>(p, r),
                    _mm256_shuffle_ps::<0b01_00_01_00>(q, s),
                    _mm256_shuffle_ps::<0b11_10_11_10>(q, s),
                ]
            };
            let (a, b) = (four(m[0], m[1], m[2], m[3]), four(m[4], m[5], m[6], m[7]));
            let low = |i: usize| unsafe { _mm256_permute2f128_ps::<0x20>(a[i], b[i]) };
            let high = |i: usize| unsafe { _mm256_permute2f128_ps::<0x31>(a[i], b[i]) };
            [low(0), low(1), low(2), low(3), high(0), high(1), high(2), high(3)]
        }
        #[inline(always)]
        fn quantise(c: __m256, recip: __m256, bias: __m256, most: __m256) -> __m128i {
            unsafe {
                let size = _mm256_andnot_ps(_mm256_set1_ps(-0.0), c);
                let l = _mm256_add_ps(_mm256_mul_ps(size, recip), bias);
                let l = _mm256_cvttps_epi32(_mm256_min_ps(l, most));
                let sign = _mm256_srai_epi32::<31>(_mm256_castps_si256(c));
                let l = _mm256_sub_epi32(_mm256_xor_si256(l, sign), sign);
                _mm_packs_epi32(_mm256_castsi256_si128(l), _mm256_extracti128_si256::<1>(l))
            }
        }
        #[inline(always)]
        fn levels(v: __m128i) -> [i16; 8] {
            eight(v)
        }
        #[inline(always)]
        fn occupied(m: [__m128i; 8]) -> u64 {
            occupied(m)
        }
        #[inline(always)]
        fn reconstruct<const ADD: bool>(block: &[i16; 64], places: u32, out: &mut [u8], stride: usize) {
            crate::dct::reconstruct_known::<true, ADD>(block, places, out, stride);
        }
    }
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
#[allow(dead_code)]
mod portable {
    pub(crate) type Row = [u8; 16];
    pub(crate) type Sums = [u16; 16];

    /// # Safety
    /// `N` bytes at `p` can be read.
    #[inline(always)]
    pub(crate) unsafe fn load<const N: usize>(p: *const u8) -> Row {
        let mut r = [0; 16];
        // SAFETY: as promised by the caller.
        r[..N].copy_from_slice(unsafe { std::slice::from_raw_parts(p, N) });
        r
    }

    /// # Safety
    /// `N` bytes at `p` can be written.
    #[inline(always)]
    pub(crate) unsafe fn store<const N: usize>(p: *mut u8, v: Row) {
        // SAFETY: as promised by the caller.
        unsafe { std::slice::from_raw_parts_mut(p, N) }.copy_from_slice(&v[..N]);
    }

    /// The samples from three before to four behind each of `N`, of the `N + 1` at `p`; beyond
    /// both ends they are mirrored.
    ///
    /// # Safety
    /// `N + 1` bytes at `p` can be read.
    #[inline(always)]
    pub(crate) unsafe fn windows<const N: usize, const WIDE: bool>(p: *const u8) -> [Row; 8] {
        let mut line = [0u8; 32];
        unsafe { std::ptr::copy_nonoverlapping(p, line.as_mut_ptr().add(3), N + 1) };
        for i in 0..3 {
            line[2 - i] = line[3 + i];
            line[N + 4 + i] = line[N + 3 - i];
        }
        // SAFETY: up to 7 + 16 of the 32.
        std::array::from_fn(|k| unsafe { load::<N>(line.as_ptr().add(k)) })
    }

    /// `between(windows(p))`
    ///
    /// # Safety
    /// As for these.
    #[inline(always)]
    pub(crate) unsafe fn across_wide<const N: usize, const DOWN: bool>(p: *const u8) -> Row {
        // SAFETY: as promised by the caller.
        unsafe { between::<true, DOWN>(windows::<N, true>(p)) }
    }

    /// `between` for each of the first `h` (up to 16) of `h + 1` rows and what is around it;
    /// beyond both ends the rows are mirrored.
    ///
    /// # Safety
    /// None is asked for here.
    #[inline(always)]
    pub(crate) unsafe fn upright_wide<const DOWN: bool>(rows: &[Row; 17], h: usize) -> [Row; 16] {
        let mut out = [rows[0]; 16];
        for (y, out) in out.iter_mut().enumerate().take(h) {
            let at = |i: usize| match y + i {
                i if i < 3 => 2 - i,
                i if i - 3 > h => 2 * h + 4 - i,
                i => i - 3,
            };
            // SAFETY: nothing is asked for.
            *out = unsafe { between::<true, DOWN>(std::array::from_fn(|i| rows[at(i)])) };
        }
        out
    }

    /// `(20 (d + e) - 6 (c + f) + 3 (b + g) - (a + h) + 16 - down) / 32` of eight rows.
    ///
    /// # Safety
    /// None is asked for here.
    #[inline(always)]
    pub(crate) unsafe fn between<const WIDE: bool, const DOWN: bool>(r: [Row; 8]) -> Row {
        std::array::from_fn(|i| {
            let s = |a: usize, b: usize| i16::from(r[a][i]) + i16::from(r[b][i]);
            let v = 20 * s(3, 4) - 6 * s(2, 5) + 3 * s(1, 6) - s(0, 7);
            ((v + 16 - i16::from(DOWN)) >> 5).clamp(0, 255) as u8
        })
    }

    /// 255 less it. (The mean of two such is the mean rounded down.)
    #[inline(always)]
    pub(crate) fn not(a: Row) -> Row {
        a.map(|v| !v)
    }

    /// `(a + b + 1) / 2`
    #[inline(always)]
    pub(crate) fn mean(a: Row, b: Row) -> Row {
        std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8)
    }

    #[inline(always)]
    pub(crate) fn sums(a: Row, b: Row) -> Sums {
        std::array::from_fn(|i| u16::from(a[i]) + u16::from(b[i]))
    }

    /// `(a + b + c + d + 2) / 4`
    #[inline(always)]
    pub(crate) fn mean4(a: Sums, b: Sums) -> Row {
        std::array::from_fn(|i| ((a[i] + b[i] + 2) >> 2) as u8)
    }

    pub(crate) type Total = (u32, u32);

    #[inline(always)]
    pub(crate) fn nothing() -> Total {
        (0, 0)
    }

    #[inline(always)]
    pub(crate) fn differences(t: Total, a: Row, b: Row) -> Total {
        let sum = |i: usize| (i..i + 8).map(|i| u32::from(a[i].abs_diff(b[i]))).sum::<u32>();
        (t.0 + sum(0), t.1 + sum(8))
    }

    #[inline(always)]
    pub(crate) fn total_of(t: Total) -> u32 {
        t.0 + t.1
    }

    #[inline(always)]
    pub(crate) fn halves(t: Total) -> (u32, u32) {
        t
    }

    #[inline(always)]
    pub(crate) fn beside(a: Row, b: Row) -> Row {
        std::array::from_fn(|i| if i < 8 { a[i] } else { b[i - 8] })
    }

    pub(crate) type Squares = u32;

    #[inline(always)]
    pub(crate) fn no_squares() -> Squares {
        0
    }

    #[inline(always)]
    pub(crate) fn squared(t: Squares, a: Row, b: Row) -> Squares {
        t + a.iter().zip(&b).map(|(a, b)| u32::from(a.abs_diff(*b)).pow(2)).sum::<u32>()
    }

    #[inline(always)]
    pub(crate) fn sum_of(t: Squares) -> u32 {
        t
    }

    #[inline(always)]
    pub(crate) fn pair(a: u8, b: u8) -> Row {
        std::array::from_fn(|i| if i < 8 { a } else { b })
    }

    #[inline(always)]
    pub(crate) fn shifted(a: Row, more: Row, less: Row) -> Row {
        std::array::from_fn(|i| a[i].saturating_add(more[i]).saturating_sub(less[i]))
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Portable;

    impl super::Cpu for Portable {
        type F = [f32; 8];
        type I = [i16; 8];

        #[inline(always)]
        fn splat(v: f32) -> [f32; 8] {
            [v; 8]
        }
        #[inline(always)]
        unsafe fn difference(a: *const u8, b: *const u8) -> [f32; 8] {
            // SAFETY: as promised by the caller.
            let (a, b) = unsafe { (std::slice::from_raw_parts(a, 8), std::slice::from_raw_parts(b, 8)) };
            std::array::from_fn(|i| f32::from(i16::from(a[i]) - i16::from(b[i])))
        }
        #[inline(always)]
        fn load(v: &[f32; 8]) -> [f32; 8] {
            *v
        }
        #[inline(always)]
        fn store(v: [f32; 8]) -> [f32; 8] {
            v
        }
        #[inline(always)]
        fn add(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
            std::array::from_fn(|i| a[i] + b[i])
        }
        #[inline(always)]
        fn sub(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
            std::array::from_fn(|i| a[i] - b[i])
        }
        #[inline(always)]
        fn mul(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
            std::array::from_fn(|i| a[i] * b[i])
        }
        #[inline(always)]
        fn transpose(m: [[f32; 8]; 8]) -> [[f32; 8]; 8] {
            std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
        }
        #[inline(always)]
        fn quantise(c: [f32; 8], recip: [f32; 8], bias: [f32; 8], most: [f32; 8]) -> [i16; 8] {
            std::array::from_fn(|i| {
                let l = (c[i].abs() * recip[i] + bias[i]).min(most[i]) as i16;
                if c[i] < 0.0 {
                    -l
                } else {
                    l
                }
            })
        }
        #[inline(always)]
        fn levels(v: [i16; 8]) -> [i16; 8] {
            v
        }
        #[inline(always)]
        fn occupied(m: [[i16; 8]; 8]) -> u64 {
            m.iter().flatten().enumerate().fold(0, |b, (i, v)| b | u64::from(*v != 0) << i)
        }
        #[inline(always)]
        fn reconstruct<const ADD: bool>(block: &[i16; 64], places: u32, out: &mut [u8], stride: usize) {
            crate::dct::reconstruct_known::<false, ADD>(block, places, out, stride);
        }
    }
}

#[cfg(test)]
pub(crate) use portable::Portable;

#[cfg(test)]
mod tests {
    use super::{portable as p, *};

    #[test]
    fn rows_are_exact() {
        let mut s = 7u32;
        for round in 0..5000 {
            let d: [u8; 64] = std::array::from_fn(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                // (many neighbours, so that every rounding comes up)
                if round % 2 == 0 {
                    (s >> 24) as u8
                } else {
                    100 + (s >> 30) as u8
                }
            });
            let (mut a, mut b) = ([9u8; 48], [9u8; 48]);
            // SAFETY: `d` has four rows of 16, `a` and `b` three.
            unsafe {
                let r: [Row; 4] = std::array::from_fn(|i| load::<16>(d.as_ptr().add(i * 16)));
                store::<16>(a.as_mut_ptr(), mean(r[0], r[1]));
                store::<16>(a.as_mut_ptr().add(16), mean4(sums(r[0], r[1]), sums(r[2], r[3])));
                store::<8>(a.as_mut_ptr().add(32), mean(load::<8>(d.as_ptr()), load::<8>(d.as_ptr().add(20))));
                let r: [p::Row; 4] = std::array::from_fn(|i| p::load::<16>(d.as_ptr().add(i * 16)));
                p::store::<16>(b.as_mut_ptr(), p::mean(r[0], r[1]));
                p::store::<16>(b.as_mut_ptr().add(16), p::mean4(p::sums(r[0], r[1]), p::sums(r[2], r[3])));
                let (x, y) = (p::load::<8>(d.as_ptr()), p::load::<8>(d.as_ptr().add(20)));
                p::store::<8>(b.as_mut_ptr().add(32), p::mean(x, y));
            }
            assert_eq!(a, b);
        }
    }

    /// All that a [`Cpu`] can do, on `d`.
    #[inline(always)]
    fn everything<C: Cpu>(d: &[u8; 256]) -> (Vec<f32>, Vec<i16>, u64) {
        // SAFETY: eight of 256 bytes, from `i * 8` and `i * 8 + 90` on.
        let m: [C::F; 8] =
            std::array::from_fn(|i| unsafe { C::difference(d.as_ptr().add(i * 8), d.as_ptr().add(i * 8 + 90)) });
        let recip: [f32; 8] = std::array::from_fn(|i| f32::from(d[200 + i]) / 2550.0);
        let t = C::transpose(m);
        let mut f = Vec::new();
        for i in 0..8 {
            for v in [m[i], t[i], C::add(m[i], t[i]), C::sub(m[i], t[i]), C::mul(m[i], C::load(&recip))] {
                f.extend(C::store(v));
            }
        }
        let q = m.map(|c| C::quantise(c, C::load(&recip), C::splat(0.375), C::splat(20.0)));
        (f, q.iter().flat_map(|q| C::levels(*q)).collect(), C::occupied(q))
    }

    /// What the filter of quarter samples does with 17 samples and with eight rows.
    #[inline(always)]
    fn filtered<const WIDE: bool>(d: &[u8; 160]) -> [[u8; 16]; 6] {
        let mut out = [[0; 16]; 6];
        if WIDE {
            // SAFETY: as below.
            unsafe {
                let all: [Row; 17] = std::array::from_fn(|i| load::<16>(d.as_ptr().add(i % 10 * 16)));
                for h in [8, 16] {
                    let row = |i: usize| {
                        all[if i < 3 {
                            2 - i
                        } else if i - 3 > h {
                            2 * h + 4 - i
                        } else {
                            i - 3
                        }]
                    };
                    let (up, down) = (upright_wide::<false>(&all, h), upright_wide::<true>(&all, h));
                    for y in 0..h {
                        let around = std::array::from_fn(|k| row(y + k));
                        let (mut a, mut b) = ([[0u8; 16]; 2], [[1u8; 16]; 2]);
                        store::<16>(a[0].as_mut_ptr(), up[y]);
                        store::<16>(a[1].as_mut_ptr(), down[y]);
                        store::<16>(b[0].as_mut_ptr(), between::<false, false>(around));
                        store::<16>(b[1].as_mut_ptr(), between::<false, true>(around));
                        assert_eq!(a, b);
                    }
                }
                let (mut a, mut b) = ([[0u8; 16]; 4], [[1u8; 16]; 4]);
                store::<16>(a[0].as_mut_ptr(), across_wide::<16, false>(d.as_ptr()));
                store::<16>(a[1].as_mut_ptr(), across_wide::<16, true>(d.as_ptr()));
                store::<8>(a[2].as_mut_ptr(), across_wide::<8, false>(d.as_ptr()));
                store::<8>(a[3].as_mut_ptr(), across_wide::<8, true>(d.as_ptr()));
                store::<16>(b[0].as_mut_ptr(), between::<false, false>(windows::<16, false>(d.as_ptr())));
                store::<16>(b[1].as_mut_ptr(), between::<false, true>(windows::<16, false>(d.as_ptr())));
                store::<8>(b[2].as_mut_ptr(), between::<false, false>(windows::<8, false>(d.as_ptr())));
                store::<8>(b[3].as_mut_ptr(), between::<false, true>(windows::<8, false>(d.as_ptr())));
                (a[2][8..].fill(0), a[3][8..].fill(0));
                (b[2][8..].fill(0), b[3][8..].fill(0));
                assert_eq!(a, b);
            }
        }
        // SAFETY: ten rows of 16; the caller sees to the processor.
        unsafe {
            store::<16>(out[0].as_mut_ptr(), between::<WIDE, false>(windows::<16, WIDE>(d.as_ptr())));
            store::<16>(out[1].as_mut_ptr(), between::<WIDE, true>(windows::<16, WIDE>(d.as_ptr())));
            store::<8>(out[2].as_mut_ptr(), between::<WIDE, false>(windows::<8, WIDE>(d.as_ptr())));
            store::<8>(out[3].as_mut_ptr(), between::<WIDE, true>(windows::<8, WIDE>(d.as_ptr())));
            let rows = std::array::from_fn(|i| load::<16>(d.as_ptr().add(i * 16)));
            store::<16>(out[4].as_mut_ptr(), between::<WIDE, false>(rows));
            store::<16>(out[5].as_mut_ptr(), between::<WIDE, true>(rows));
        }
        out
    }

    #[test]
    fn quarter_samples_are_exact() {
        let mut s = 11u32;
        for round in 0..3000 {
            let d: [u8; 160] = std::array::from_fn(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                // (black and white now and then, so that both ends are passed)
                if round % 3 == 0 {
                    ((s >> 31) * 255) as u8
                } else {
                    (s >> 24) as u8
                }
            });
            let value = |v: [u8; 8], down: i32| {
                let s = |a: usize, b: usize| i32::from(v[a]) + i32::from(v[b]);
                ((20 * s(3, 4) - 6 * s(2, 5) + 3 * s(1, 6) - s(0, 7) + 16 - down) >> 5).clamp(0, 255) as u8
            };
            let across = |n: usize, down: i32| {
                let at = |i: i32| match i {
                    i if i < 0 => d[(-1 - i) as usize],
                    i if i as usize > n => d[2 * n + 1 - i as usize],
                    i => d[i as usize],
                };
                let of = |i: usize| value(std::array::from_fn(|k| at(i as i32 + k as i32 - 3)), down);
                std::array::from_fn(|i| if i < n { of(i) } else { 0 })
            };
            let upright = |down: i32| std::array::from_fn(|i| value(std::array::from_fn(|k| d[k * 16 + i]), down));
            let right = [across(16, 0), across(16, 1), across(8, 0), across(8, 1), upright(0), upright(1)];
            assert_eq!(filtered::<false>(&d), right);
            #[cfg(not(target_arch = "x86_64"))]
            assert_eq!(filtered::<true>(&d), right);
            #[cfg(target_arch = "x86_64")]
            if crate::wide() {
                #[target_feature(enable = "avx2")]
                fn wide(d: &[u8; 160]) -> [[u8; 16]; 6] {
                    filtered::<true>(d)
                }
                // SAFETY: the processor has AVX2.
                assert_eq!(unsafe { wide(&d) }, right);
            }
        }
    }

    #[test]
    fn processors_are_exact() {
        let mut s = 3u32;
        for _ in 0..2000 {
            let d: [u8; 256] = std::array::from_fn(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            });
            let right = everything::<Portable>(&d);
            assert_eq!(right.1.iter().enumerate().fold(0, |b, (i, v)| b | u64::from(*v != 0) << i), right.2);
            assert!(right == everything::<Native>(&d));
            #[cfg(target_arch = "x86_64")]
            if crate::wide() {
                #[target_feature(enable = "avx2")]
                fn wide(d: &[u8; 256]) -> (Vec<f32>, Vec<i16>, u64) {
                    everything::<Avx2>(d)
                }
                // SAFETY: the processor has AVX2.
                assert!(right == unsafe { wide(&d) });
            }
        }
    }

    #[test]
    fn differences_are_exact() {
        let mut s = 5u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (s >> 24) as u8
                })
                .collect()
        };
        for h in [8, 16] {
            let (a, b) = (noise(20 * 16), noise(40 * 40));
            // (in half samples)
            let right = |x: usize, y: usize| -> u32 {
                let mut sum = 0;
                for (j, i) in (0..h).flat_map(|j| (0..16).map(move |i| (j, i))) {
                    let at = |dx: usize, dy: usize| u32::from(b[((y + dy) / 2 + j) * 40 + (x + dx) / 2 + i]);
                    let p = (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4;
                    sum += p.abs_diff(u32::from(a[j * 20 + i]));
                }
                sum
            };
            let from = &b[5 * 40 + 7..];
            assert_eq!(sad::<false, false>(&a, 20, from, 40, h, u32::MAX), right(14, 10));
            assert_eq!(sad::<true, false>(&a, 20, from, 40, h, u32::MAX), right(15, 10));
            assert_eq!(sad::<false, true>(&a, 20, from, 40, h, u32::MAX), right(14, 11));
            assert_eq!(sad::<true, true>(&a, 20, from, 40, h, u32::MAX), right(15, 11));
            assert!(sad::<false, false>(&a, 20, from, 40, h, 100) >= 100);
            let four = sad4(&a, 20, &b, [0, 41, 207, 20 * 40 + 3], 40, h);
            assert_eq!(four, [right(0, 0), right(2, 2), right(14, 10), right(6, 40)]);
            assert_eq!(sad_around(&a, 20, &b, 207, 40, h), [right(13, 10), right(15, 10), right(14, 9), right(14, 11)]);
        }
        let a = noise(8 * 20);
        let sum = |x: usize, v: u8| (0..8).flat_map(|y| &a[y * 20 + x..][..8]).map(|a| u32::from(a.abs_diff(v))).sum();
        assert_eq!(sums_from(&a, 20, 77, 200), (sum(0, 77), sum(8, 200)));
        let b = noise(8 * 9);
        let pairs = (0..64).map(|i| (a[i / 8 * 20 + i % 8], b[i / 8 * 9 + i % 8]));
        assert_eq!(squares(&a, 20, &b, 9), pairs.map(|(a, b)| u32::from(a.abs_diff(b)).pow(2)).sum());
        assert_eq!(squares(&[255; 64], 8, &[0; 8], 0), 255 * 255 * 64);
        let (a, b) = (noise(16 * 20), noise(16 * 17));
        let pairs = || (0..256).map(|i| i32::from(a[i / 16 * 20 + i % 16]) - i32::from(b[i / 16 * 17 + i % 16]));
        assert_eq!(sum_and_squares(&a, 20, &b, 17), (pairs().sum(), pairs().map(|d| d * d).sum()));
        assert_eq!(sum_and_squares(&[0; 256], 16, &[255; 16], 0), (-255 * 256, 255 * 255 * 256));
    }
}
