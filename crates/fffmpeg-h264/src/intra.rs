//! Intra sample prediction (ITU-T H.264 clause 8.3).
//!
//! The directional predictors work on an "edge" array `e` centred on the top-left
//! neighbour: `e[N]` is p[-1, -1], `e[N + 1 + i]` is the top row p[i, -1] and
//! `e[N - 1 - i]` is the left column p[-1, i].
//!
//! The predictors exist for both sample types: the functions ending in `_px` take
//! samples of type `P` with `bits` significant bits and strides in samples, the others
//! are the 8-bit versions.
use crate::deep::Px;

#[inline(always)]
fn f3<P: Px>(a: P, b: P, c: P) -> P {
    P::of((a.v() + 2 * b.v() + c.v() + 2) >> 2)
}

#[inline(always)]
fn f2<P: Px>(a: P, b: P) -> P {
    P::of((a.v() + b.v() + 1) >> 1)
}

/// Directional and DC prediction of an `N`x`N` block (N = 4 or 8) from the edge array.
/// `has_top` / `has_left` only matter for DC.
///
/// # Safety
/// `dst` must be valid for `N`x`N` samples.
#[inline(always)]
pub unsafe fn pred_nxn<const N: usize>(
    dst: *mut u8,
    stride: isize,
    mode: u8,
    e: &[u8; 32],
    has_top: bool,
    has_left: bool,
) {
    // SAFETY: forwarded.
    unsafe { pred_nxn_px::<u8, N>(dst, stride, mode, e, has_top, has_left, 8) }
}

/// [`pred_nxn`] for any sample type.
///
/// # Safety
/// As [`pred_nxn`].
#[inline(always)]
pub unsafe fn pred_nxn_px<P: Px, const N: usize>(
    dst: *mut P,
    stride: isize,
    mode: u8,
    e: &[P; 32],
    has_top: bool,
    has_left: bool,
    bits: u32,
) {
    let c = N;
    let t = |i: usize| e[c + 1 + i];
    let l = |i: usize| e[c - 1 - i];
    let mut out = [[P::default(); N]; N];
    match mode {
        0 => {
            for row in out.iter_mut() {
                for (x, v) in row.iter_mut().enumerate() {
                    *v = t(x);
                }
            }
        }
        1 => {
            for (y, row) in out.iter_mut().enumerate() {
                *row = [l(y); N];
            }
        }
        2 => {
            let st: i32 = (0..N).map(|i| t(i).v()).sum();
            let sl: i32 = (0..N).map(|i| l(i).v()).sum();
            let n = N as i32;
            let dc = match (has_top, has_left) {
                (true, true) => (st + sl + n) / (2 * n),
                (true, false) => (st + n / 2) / n,
                (false, true) => (sl + n / 2) / n,
                (false, false) => 1 << (bits - 1),
            };
            out = [[P::of(dc); N]; N];
        }
        3 => {
            for (y, row) in out.iter_mut().enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    *v = if x == N - 1 && y == N - 1 {
                        f3(t(2 * N - 2), t(2 * N - 1), t(2 * N - 1))
                    } else {
                        f3(t(x + y), t(x + y + 1), t(x + y + 2))
                    };
                }
            }
        }
        4 => {
            for (y, row) in out.iter_mut().enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    let k = c + x - y;
                    *v = f3(e[k - 1], e[k], e[k + 1]);
                }
            }
        }
        5 => {
            for (y, row) in out.iter_mut().enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    let z = 2 * x as i32 - y as i32;
                    *v = if z >= 0 {
                        // Index of p[x - (y >> 1), -1].
                        let k = c + 1 + x - (y >> 1);
                        if z & 1 == 0 {
                            f2(e[k - 1], e[k])
                        } else {
                            f3(e[k - 2], e[k - 1], e[k])
                        }
                    } else if z == -1 {
                        f3(e[c - 1], e[c], e[c + 1])
                    } else {
                        // p[-1, y - 2x - 1], p[-1, y - 2x - 2], p[-1, y - 2x - 3]
                        let k = c - 1 - (y - 2 * x - 1);
                        f3(e[k], e[k + 1], e[k + 2])
                    };
                }
            }
        }
        6 => {
            for (y, row) in out.iter_mut().enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    let z = 2 * y as i32 - x as i32;
                    *v = if z >= 0 {
                        // Index of p[-1, y - (x >> 1)].
                        let k = c - 1 - (y - (x >> 1));
                        if z & 1 == 0 {
                            f2(e[k + 1], e[k])
                        } else {
                            f3(e[k + 2], e[k + 1], e[k])
                        }
                    } else if z == -1 {
                        f3(e[c - 1], e[c], e[c + 1])
                    } else {
                        // p[x - 2y - 1, -1], p[x - 2y - 2, -1], p[x - 2y - 3, -1]
                        let k = c + 1 + (x - 2 * y - 1);
                        f3(e[k], e[k - 1], e[k - 2])
                    };
                }
            }
        }
        7 => {
            for (y, row) in out.iter_mut().enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    let k = x + (y >> 1);
                    *v = if y & 1 == 0 { f2(t(k), t(k + 1)) } else { f3(t(k), t(k + 1), t(k + 2)) };
                }
            }
        }
        _ => {
            for (y, row) in out.iter_mut().enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    let z = x + 2 * y;
                    let k = y + (x >> 1);
                    *v = if z > 2 * N - 3 {
                        l(N - 1)
                    } else if z == 2 * N - 3 {
                        f3(l(N - 2), l(N - 1), l(N - 1))
                    } else if z & 1 == 0 {
                        f2(l(k), l(k + 1))
                    } else {
                        f3(l(k), l(k + 1), l(k + 2))
                    };
                }
            }
        }
    }
    for (y, row) in out.iter().enumerate() {
        // SAFETY: guaranteed by the caller.
        unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), dst.offset(y as isize * stride), N) };
    }
}

/// Gather the edge array for a 4x4 block. Unavailable samples are left as 128 (they are
/// never used by a mode that passed the availability check, except by DC which is told).
///
/// # Safety
/// The neighbouring samples flagged as available must be readable.
#[inline(always)]
pub unsafe fn edge4<P: Px>(
    src: *const P,
    stride: isize,
    top: bool,
    left: bool,
    topleft: bool,
    topright: bool,
) -> [P; 32] {
    let mut e = [P::of(128); 32];
    // SAFETY: guaranteed by the caller.
    unsafe {
        if top {
            let t = src.offset(-stride);
            for i in 0..4 {
                e[5 + i] = *t.add(i);
            }
            if topright {
                for i in 4..8 {
                    e[5 + i] = *t.add(i);
                }
            } else {
                let v = e[8];
                e[9..13].fill(v);
            }
        }
        if left {
            for i in 0..4 {
                e[3 - i] = *src.offset(i as isize * stride - 1);
            }
        }
        if topleft {
            e[4] = *src.offset(-stride - 1);
        }
    }
    e
}

/// Gather and low-pass filter the edge array for an 8x8 block (clause 8.3.2.2.1).
///
/// # Safety
/// The neighbouring samples flagged as available must be readable.
#[inline(always)]
pub unsafe fn edge8<P: Px>(
    src: *const P,
    stride: isize,
    top: bool,
    left: bool,
    topleft: bool,
    topright: bool,
) -> [P; 32] {
    let mut r = [P::of(128); 32];
    let mut e = [P::of(128); 32];
    // SAFETY: guaranteed by the caller.
    unsafe {
        if top {
            let t = src.offset(-stride);
            for i in 0..8 {
                r[9 + i] = *t.add(i);
            }
            if topright {
                for i in 8..16 {
                    r[9 + i] = *t.add(i);
                }
            } else {
                let v = r[16];
                r[17..25].fill(v);
            }
        }
        if left {
            for i in 0..8 {
                r[7 - i] = *src.offset(i as isize * stride - 1);
            }
        }
        if topleft {
            r[8] = *src.offset(-stride - 1);
        }
    }
    if top {
        e[9] = if topleft { f3(r[8], r[9], r[10]) } else { f3(r[9], r[9], r[10]) };
        for i in 10..24 {
            e[i] = f3(r[i - 1], r[i], r[i + 1]);
        }
        e[24] = f3(r[23], r[24], r[24]);
    }
    if left {
        e[7] = if topleft { f3(r[8], r[7], r[6]) } else { f3(r[7], r[7], r[6]) };
        for i in 1..7 {
            e[i] = f3(r[i - 1], r[i], r[i + 1]);
        }
        e[0] = f3(r[1], r[0], r[0]);
    }
    if topleft {
        e[8] = match (top, left) {
            (true, true) => f3(r[9], r[8], r[7]),
            (true, false) => f3(r[8], r[8], r[9]),
            (false, true) => f3(r[8], r[8], r[7]),
            (false, false) => r[8],
        };
    }
    e
}

/// Intra 16x16 prediction. `mode`: 0 vertical, 1 horizontal, 2 DC, 3 plane.
///
/// # Safety
/// `dst` must be valid for 16x16 samples and the available neighbours readable.
pub unsafe fn pred16(dst: *mut u8, stride: isize, mode: u8, has_top: bool, has_left: bool) {
    // SAFETY: forwarded.
    unsafe { pred16_px::<u8>(dst, stride, mode, has_top, has_left, 8) }
}

/// [`pred16`] for any sample type.
///
/// # Safety
/// As [`pred16`].
#[inline(always)]
pub unsafe fn pred16_px<P: Px>(dst: *mut P, stride: isize, mode: u8, has_top: bool, has_left: bool, bits: u32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        match mode {
            0 => {
                let top = *(dst.offset(-stride) as *const [P; 16]);
                for y in 0..16 {
                    *(dst.offset(y * stride) as *mut [P; 16]) = top;
                }
            }
            1 => {
                for y in 0..16 {
                    let row = dst.offset(y * stride);
                    *(row as *mut [P; 16]) = [*row.offset(-1); 16];
                }
            }
            2 => {
                let mut st = 0i32;
                let mut sl = 0i32;
                if has_top {
                    st = (*(dst.offset(-stride) as *const [P; 16])).iter().map(|&v| v.v()).sum();
                }
                if has_left {
                    for y in 0..16 {
                        sl += (*dst.offset(y * stride - 1)).v();
                    }
                }
                let dc = match (has_top, has_left) {
                    (true, true) => (st + sl + 16) >> 5,
                    (true, false) => (st + 8) >> 4,
                    (false, true) => (sl + 8) >> 4,
                    (false, false) => 1 << (bits - 1),
                };
                for y in 0..16 {
                    *(dst.offset(y * stride) as *mut [P; 16]) = [P::of(dc); 16];
                }
            }
            _ => {
                let top = dst.offset(-stride);
                let (mut h, mut v) = (0i32, 0i32);
                for i in 0..8isize {
                    h += (i as i32 + 1) * ((*top.offset(8 + i)).v() - (*top.offset(6 - i)).v());
                    v += (i as i32 + 1)
                        * ((*dst.offset((8 + i) * stride - 1)).v() - (*dst.offset((6 - i) * stride - 1)).v());
                }
                let a = 16 * ((*dst.offset(15 * stride - 1)).v() + (*top.offset(15)).v());
                let b = (5 * h + 32) >> 6;
                let c = (5 * v + 32) >> 6;
                for y in 0..16 {
                    let row = &mut *(dst.offset(y * stride) as *mut [P; 16]);
                    let base = a + c * (y as i32 - 7) + 16;
                    for (x, p) in row.iter_mut().enumerate() {
                        *p = P::of(((base + b * (x as i32 - 7)) >> 5).max(0).min((1 << bits) - 1));
                    }
                }
            }
        }
    }
}

/// Intra chroma 8x8 prediction. `mode`: 0 DC, 1 horizontal, 2 vertical, 3 plane.
///
/// # Safety
/// `dst` must be valid for 8x8 samples and the available neighbours readable.
pub unsafe fn pred_chroma(dst: *mut u8, stride: isize, mode: u8, has_top: bool, has_left: bool) {
    // SAFETY: forwarded.
    unsafe { pred_chroma_px::<u8>(dst, stride, mode, has_top, has_left, 8) }
}

/// [`pred_chroma`] for any sample type.
///
/// # Safety
/// As [`pred_chroma`].
#[inline(always)]
pub unsafe fn pred_chroma_px<P: Px>(dst: *mut P, stride: isize, mode: u8, has_top: bool, has_left: bool, bits: u32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        match mode {
            0 => {
                let mut st = [0i32; 2];
                let mut sl = [0i32; 2];
                if has_top {
                    let top = &*(dst.offset(-stride) as *const [P; 8]);
                    st = [top[..4].iter().map(|&v| v.v()).sum(), top[4..].iter().map(|&v| v.v()).sum()];
                }
                if has_left {
                    for y in 0..8 {
                        sl[y >> 2] += (*dst.offset(y as isize * stride - 1)).v();
                    }
                }
                for by in 0..2 {
                    for bx in 0..2 {
                        let dc = if bx == by {
                            match (has_top, has_left) {
                                (true, true) => (st[bx] + sl[by] + 4) >> 3,
                                (true, false) => (st[bx] + 2) >> 2,
                                (false, true) => (sl[by] + 2) >> 2,
                                (false, false) => 1 << (bits - 1),
                            }
                        } else if bx == 1 {
                            // Top-right block: prefers the top row.
                            if has_top {
                                (st[1] + 2) >> 2
                            } else if has_left {
                                (sl[0] + 2) >> 2
                            } else {
                                1 << (bits - 1)
                            }
                        } else if has_left {
                            // Bottom-left block: prefers the left column.
                            (sl[1] + 2) >> 2
                        } else if has_top {
                            (st[0] + 2) >> 2
                        } else {
                            1 << (bits - 1)
                        };
                        for y in 0..4 {
                            *(dst.offset((by * 4 + y) as isize * stride + bx as isize * 4) as *mut [P; 4]) =
                                [P::of(dc); 4];
                        }
                    }
                }
            }
            1 => {
                for y in 0..8 {
                    let row = dst.offset(y * stride);
                    *(row as *mut [P; 8]) = [*row.offset(-1); 8];
                }
            }
            2 => {
                let top = *(dst.offset(-stride) as *const [P; 8]);
                for y in 0..8 {
                    *(dst.offset(y * stride) as *mut [P; 8]) = top;
                }
            }
            _ => {
                let top = dst.offset(-stride);
                let (mut h, mut v) = (0i32, 0i32);
                for i in 0..4isize {
                    h += (i as i32 + 1) * ((*top.offset(4 + i)).v() - (*top.offset(2 - i)).v());
                    v += (i as i32 + 1)
                        * ((*dst.offset((4 + i) * stride - 1)).v() - (*dst.offset((2 - i) * stride - 1)).v());
                }
                let a = 16 * ((*dst.offset(7 * stride - 1)).v() + (*top.offset(7)).v());
                let b = (34 * h + 32) >> 6;
                let c = (34 * v + 32) >> 6;
                for y in 0..8 {
                    let row = &mut *(dst.offset(y * stride) as *mut [P; 8]);
                    let base = a + c * (y as i32 - 3) + 16;
                    for (x, p) in row.iter_mut().enumerate() {
                        *p = P::of(((base + b * (x as i32 - 3)) >> 5).max(0).min((1 << bits) - 1));
                    }
                }
            }
        }
    }
}

/// Intra chroma DC prediction when the left samples are available next to only one
/// half of the macroblock (`left`: upper half, lower half). Each 4x4 block follows the
/// rule of the standard with the availability of its own neighbours.
///
/// # Safety
/// `dst` must be valid for 8x8 samples and the available neighbours readable.
pub unsafe fn pred_chroma_dc_split(dst: *mut u8, stride: isize, has_top: bool, left: [bool; 2]) {
    // SAFETY: forwarded.
    unsafe { pred_chroma_dc_split_px::<u8>(dst, stride, has_top, left, 8) }
}

/// [`pred_chroma_dc_split`] for any sample type.
///
/// # Safety
/// As [`pred_chroma_dc_split`].
#[inline(always)]
pub unsafe fn pred_chroma_dc_split_px<P: Px>(dst: *mut P, stride: isize, has_top: bool, left: [bool; 2], bits: u32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut st = [0i32; 2];
        let mut sl = [0i32; 2];
        if has_top {
            let top = &*(dst.offset(-stride) as *const [P; 8]);
            st = [top[..4].iter().map(|&v| v.v()).sum(), top[4..].iter().map(|&v| v.v()).sum()];
        }
        for y in 0..8 {
            if left[y >> 2] {
                sl[y >> 2] += (*dst.offset(y as isize * stride - 1)).v();
            }
        }
        for by in 0..2 {
            for bx in 0..2 {
                let has_left = left[by];
                let dc = if bx == by {
                    match (has_top, has_left) {
                        (true, true) => (st[bx] + sl[by] + 4) >> 3,
                        (true, false) => (st[bx] + 2) >> 2,
                        (false, true) => (sl[by] + 2) >> 2,
                        (false, false) => 1 << (bits - 1),
                    }
                } else if bx == 1 {
                    if has_top {
                        (st[1] + 2) >> 2
                    } else if has_left {
                        (sl[0] + 2) >> 2
                    } else {
                        1 << (bits - 1)
                    }
                } else if has_left {
                    (sl[1] + 2) >> 2
                } else if has_top {
                    (st[0] + 2) >> 2
                } else {
                    1 << (bits - 1)
                };
                for y in 0..4 {
                    *(dst.offset((by * 4 + y) as isize * stride + bx as isize * 4) as *mut [P; 4]) = [P::of(dc); 4];
                }
            }
        }
    }
}

/// Intra prediction of an 8x16 chroma block of 4:2:2 video. `mode` as for
/// [`pred_chroma`]; `left`: availability of the left samples next to the upper and the
/// lower half.
///
/// # Safety
/// `dst` must be valid for 8x16 samples and the available neighbours readable.
pub unsafe fn pred_chroma422_px<P: Px>(
    dst: *mut P,
    stride: isize,
    mode: u8,
    has_top: bool,
    left: [bool; 2],
    bits: u32,
) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let top = dst.offset(-stride);
        let left_at = |y: isize| (*dst.offset(y * stride - 1)).v();
        match mode {
            0 => {
                let mut st = [0i32; 2];
                let mut sl = [0i32; 4];
                if has_top {
                    st = [0, 4].map(|x| (0..4).map(|i| (*top.add(x + i)).v()).sum());
                }
                for (by, s) in sl.iter_mut().enumerate() {
                    if left[by >> 1] {
                        *s = (0..4).map(|i| left_at((4 * by + i) as isize)).sum();
                    }
                }
                for by in 0..4 {
                    for bx in 0..2 {
                        let has_left = left[by >> 1];
                        // The blocks at the top edge right of the corner prefer the row
                        // above, those at the left edge below it the column on the left.
                        let (t, l) = match (bx, by) {
                            (1, 0) => (has_top, has_left && !has_top),
                            (0, 1..) => (has_top && !has_left, has_left),
                            _ => (has_top, has_left),
                        };
                        let dc = match (t, l) {
                            (true, true) => (st[bx] + sl[by] + 4) >> 3,
                            (true, false) => (st[bx] + 2) >> 2,
                            (false, true) => (sl[by] + 2) >> 2,
                            (false, false) => 1 << (bits - 1),
                        };
                        for y in 0..4 {
                            *(dst.offset((by * 4 + y) as isize * stride + bx as isize * 4) as *mut [P; 4]) =
                                [P::of(dc); 4];
                        }
                    }
                }
            }
            1 => {
                for y in 0..16 {
                    let row = dst.offset(y * stride);
                    *(row as *mut [P; 8]) = [*row.offset(-1); 8];
                }
            }
            2 => {
                let top = *(top as *const [P; 8]);
                for y in 0..16 {
                    *(dst.offset(y * stride) as *mut [P; 8]) = top;
                }
            }
            _ => {
                let h: i32 =
                    (0..4).map(|i| (i as i32 + 1) * ((*top.offset(4 + i)).v() - (*top.offset(2 - i)).v())).sum();
                let v: i32 = (0..8).map(|i| (i as i32 + 1) * (left_at(8 + i) - left_at(6 - i))).sum();
                let a = 16 * (left_at(15) + (*top.offset(7)).v());
                let b = (34 * h + 32) >> 6;
                let c = (5 * v + 32) >> 6;
                for y in 0..16 {
                    let row = &mut *(dst.offset(y * stride) as *mut [P; 8]);
                    let base = a + c * (y as i32 - 7) + 16;
                    for (x, p) in row.iter_mut().enumerate() {
                        *p = P::of(((base + b * (x as i32 - 3)) >> 5).max(0).min((1 << bits) - 1));
                    }
                }
            }
        }
    }
}
