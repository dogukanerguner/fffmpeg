//! Pixel kernels for samples of more than 8 bits (stored as 16-bit little endian words)
//! and transforms with 32-bit coefficients, which every stream outside 8-bit 4:2:0
//! uses (`Format::ext`).
//!
//! They stand in the same table as the 8-bit kernels ([`Dsp`]) and keep its
//! conventions: sample pointers are `*mut u8` and strides are in bytes. Coefficient
//! blocks are passed as `*mut i16` but hold `i32` values. Thresholds and clipping values
//! of the deblocking filter are those of the 8-bit tables; the kernels scale them.
//!
//! The kernels are plain loops that the compiler vectorises. On x86-64 they are compiled
//! a second time for AVX2, and most of them have a hand-written version in `deep_avx2`.
use crate::dsp::{ChromaMcFn, Dsp, QpelFn};

/// A sample type.
pub trait Px: Copy + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static {
    fn v(self) -> i32;
    /// `v` must be in range.
    fn of(v: i32) -> Self;
}

impl Px for u8 {
    #[inline(always)]
    fn v(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn of(v: i32) -> u8 {
        v as u8
    }
}

impl Px for u16 {
    #[inline(always)]
    fn v(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn of(v: i32) -> u16 {
        v as u16
    }
}

#[inline(always)]
fn clip<P: Px, const BITS: u32>(v: i32) -> P {
    P::of(v.max(0).min((1 << BITS) - 1))
}

/// Row `y` of the block at `p`, `n` samples from column `x` on.
#[inline(always)]
unsafe fn row<'a, P: Px>(p: *const u8, stride: isize, y: isize, x: isize, n: usize) -> &'a [P] {
    // SAFETY: the caller passes a block whose rows it may read; samples of two bytes are
    // aligned (picture buffers and strides are).
    unsafe { std::slice::from_raw_parts((p.offset(y * stride) as *const P).offset(x), n) }
}

#[inline(always)]
unsafe fn row_mut<'a, P: Px>(p: *mut u8, stride: isize, y: isize, n: usize) -> &'a mut [P] {
    // SAFETY: as in `row`, for writing.
    unsafe { std::slice::from_raw_parts_mut(p.offset(y * stride) as *mut P, n) }
}

// ---------------------------------------------------------------------------------
// Inverse transforms (clauses 8.5.12.2 and 8.5.13.2); with `TR` blocks are stored transposed
// ---------------------------------------------------------------------------------

#[inline(always)]
unsafe fn k_idct4<P: Px, const TR: bool, const BITS: u32>(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let b = &mut *(block as *mut [i32; 16]);
        let mut t = [0i32; 16];
        // Rows of the block are the columns of the stored array.
        for i in 0..4 {
            let (d0, d1, d2, d3) = if TR {
                (b[i], b[4 + i], b[8 + i], b[12 + i])
            } else {
                (b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3])
            };
            let e0 = d0.wrapping_add(d2);
            let e1 = d0.wrapping_sub(d2);
            let e2 = (d1 >> 1).wrapping_sub(d3);
            let e3 = d1.wrapping_add(d3 >> 1);
            t[i] = e0.wrapping_add(e3);
            t[4 + i] = e1.wrapping_add(e2);
            t[8 + i] = e1.wrapping_sub(e2);
            t[12 + i] = e0.wrapping_sub(e3);
        }
        *b = [0; 16];
        let mut r = [0i32; 16];
        for j in 0..4 {
            let (d0, d1, d2, d3) = (t[4 * j], t[4 * j + 1], t[4 * j + 2], t[4 * j + 3]);
            let e0 = d0.wrapping_add(d2);
            let e1 = d0.wrapping_sub(d2);
            let e2 = (d1 >> 1).wrapping_sub(d3);
            let e3 = d1.wrapping_add(d3 >> 1);
            r[j] = e0.wrapping_add(e3);
            r[4 + j] = e1.wrapping_add(e2);
            r[8 + j] = e1.wrapping_sub(e2);
            r[12 + j] = e0.wrapping_sub(e3);
        }
        for y in 0..4 {
            let d = row_mut::<P>(dst, stride, y as isize, 4);
            for x in 0..4 {
                d[x] = clip::<P, BITS>(d[x].v().wrapping_add(r[4 * y + x].wrapping_add(32) >> 6));
            }
        }
    }
}

#[inline(always)]
unsafe fn k_idct_dc<P: Px, const N: usize, const BITS: u32>(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let b = block as *mut i32;
        let dc = (*b).wrapping_add(32) >> 6;
        *b = 0;
        for y in 0..N {
            for p in row_mut::<P>(dst, stride, y as isize, N) {
                *p = clip::<P, BITS>(p.v().wrapping_add(dc));
            }
        }
    }
}

/// The one-dimensional transform on eight vectors of eight.
#[inline(always)]
fn idct8_pass(d: &[[i32; 8]; 8]) -> [[i32; 8]; 8] {
    let mut o = [[0i32; 8]; 8];
    for i in 0..8 {
        let v = |k: usize| d[k][i];
        let a0 = v(0).wrapping_add(v(4));
        let a4 = v(0).wrapping_sub(v(4));
        let a2 = (v(2) >> 1).wrapping_sub(v(6));
        let a6 = v(2).wrapping_add(v(6) >> 1);
        let b0 = a0.wrapping_add(a6);
        let b2 = a4.wrapping_add(a2);
        let b4 = a4.wrapping_sub(a2);
        let b6 = a0.wrapping_sub(a6);
        let a1 = v(5).wrapping_sub(v(3)).wrapping_sub(v(7)).wrapping_sub(v(7) >> 1);
        let a3 = v(1).wrapping_add(v(7)).wrapping_sub(v(3)).wrapping_sub(v(3) >> 1);
        let a5 = v(7).wrapping_sub(v(1)).wrapping_add(v(5)).wrapping_add(v(5) >> 1);
        let a7 = v(3).wrapping_add(v(5)).wrapping_add(v(1)).wrapping_add(v(1) >> 1);
        let b1 = a1.wrapping_add(a7 >> 2);
        let b7 = a7.wrapping_sub(a1 >> 2);
        let b3 = a3.wrapping_add(a5 >> 2);
        let b5 = (a3 >> 2).wrapping_sub(a5);
        o[0][i] = b0.wrapping_add(b7);
        o[1][i] = b2.wrapping_add(b5);
        o[2][i] = b4.wrapping_add(b3);
        o[3][i] = b6.wrapping_add(b1);
        o[4][i] = b6.wrapping_sub(b1);
        o[5][i] = b4.wrapping_sub(b3);
        o[6][i] = b2.wrapping_sub(b5);
        o[7][i] = b0.wrapping_sub(b7);
    }
    o
}

#[inline(always)]
unsafe fn k_idct8<P: Px, const TR: bool, const BITS: u32>(dst: *mut u8, stride: isize, block: *mut i16) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let b = &mut *(block as *mut [[i32; 8]; 8]);
        // The first index must be the column.
        if !TR {
            *b = std::array::from_fn(|x| std::array::from_fn(|y| b[y][x]));
        }
        let t = idct8_pass(b);
        *b = [[0; 8]; 8];
        let mut u = [[0i32; 8]; 8];
        for y in 0..8 {
            for x in 0..8 {
                u[y][x] = t[x][y];
            }
        }
        let r = idct8_pass(&u);
        for y in 0..8 {
            let d = row_mut::<P>(dst, stride, y as isize, 8);
            for x in 0..8 {
                d[x] = clip::<P, BITS>(d[x].v().wrapping_add(r[y][x].wrapping_add(32) >> 6));
            }
        }
    }
}

/// Inverse Hadamard transform and dequantisation of the DC coefficients `input` (raster
/// order) of a luma-like plane, into the first coefficient of the blocks at `out`.
///
/// # Safety
/// `out` must be valid for 16 blocks of 16 coefficients.
pub unsafe fn luma_dc(out: *mut i32, input: &mut [i32; 16], qmul: i32) {
    let c = std::mem::replace(input, [0; 16]);
    let mut t = [0i32; 16];
    let had = |a: i32, b: i32, c: i32, d: i32| {
        let (s, u, v, w) = (a.wrapping_add(b), a.wrapping_sub(b), c.wrapping_add(d), c.wrapping_sub(d));
        [s.wrapping_add(v), s.wrapping_sub(v), u.wrapping_sub(w), u.wrapping_add(w)]
    };
    for i in 0..4 {
        t[4 * i..4 * i + 4].copy_from_slice(&had(c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]));
    }
    for j in 0..4 {
        for (i, v) in had(t[j], t[4 + j], t[8 + j], t[12 + j]).into_iter().enumerate() {
            let v = ((v as i64 * qmul as i64 + 128) >> 8) as i32;
            // SAFETY: the block index is below 16.
            unsafe { *out.add(16 * crate::tables::BLK_RASTER[4 * i + j] as usize) = v };
        }
    }
}

/// The 2x2 chroma DC transform and dequantisation of 4:2:0.
pub fn chroma_dc420(c: &mut [i32; 8], qmul: i32) {
    let [c0, c1, c2, c3, ..] = *c;
    let q = |v: i32| ((v as i64 * qmul as i64) >> 7) as i32;
    c[0] = q(c0.wrapping_add(c1).wrapping_add(c2).wrapping_add(c3));
    c[1] = q(c0.wrapping_sub(c1).wrapping_add(c2).wrapping_sub(c3));
    c[2] = q(c0.wrapping_add(c1).wrapping_sub(c2).wrapping_sub(c3));
    c[3] = q(c0.wrapping_sub(c1).wrapping_sub(c2).wrapping_add(c3));
}

/// The 2x4 chroma DC transform and dequantisation of 4:2:2, on blocks in raster order;
/// `qmul` is the factor of the chroma quantiser plus 3.
pub fn chroma_dc422(c: &mut [i32; 8], qmul: i32) {
    let s = *c;
    for x in 0..2 {
        let col = |x: usize| {
            let (a, b, d, e) = (s[x], s[2 + x], s[4 + x], s[6 + x]);
            [a + b + d + e, a + b - d - e, a - b - d + e, a - b + d - e]
        };
        let (l, r) = (col(0), col(1));
        for y in 0..4 {
            let v = if x == 0 { l[y] + r[y] } else { l[y] - r[y] };
            c[2 * y + x] = ((v as i64 * qmul as i64 + 128) >> 8) as i32;
        }
    }
}

// ---------------------------------------------------------------------------------
// Interpolation (clause 8.4.2.2)
// ---------------------------------------------------------------------------------

#[inline(always)]
fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

type Tmp<P> = [[P; 16]; 16];

#[inline(always)]
unsafe fn hpel_h<P: Px, const W: usize, const H: usize, const BITS: u32>(o: &mut Tmp<P>, src: *const u8, st: isize) {
    for y in 0..H {
        // SAFETY: the caller guarantees a 2 / 3 sample margin around the block.
        let s = unsafe { row::<P>(src, st, y as isize, -2, W + 5) };
        for x in 0..W {
            let v = tap6(s[x].v(), s[x + 1].v(), s[x + 2].v(), s[x + 3].v(), s[x + 4].v(), s[x + 5].v());
            o[y][x] = clip::<P, BITS>((v + 16) >> 5);
        }
    }
}

#[inline(always)]
unsafe fn hpel_v<P: Px, const W: usize, const H: usize, const BITS: u32>(o: &mut Tmp<P>, src: *const u8, st: isize) {
    for y in 0..H {
        // SAFETY: as in `hpel_h`.
        let r = |k: isize| unsafe { row::<P>(src, st, y as isize + k, 0, W) };
        let (a, b, c, d, e, f) = (r(-2), r(-1), r(0), r(1), r(2), r(3));
        for x in 0..W {
            let v = tap6(a[x].v(), b[x].v(), c[x].v(), d[x].v(), e[x].v(), f[x].v());
            o[y][x] = clip::<P, BITS>((v + 16) >> 5);
        }
    }
}

#[inline(always)]
unsafe fn hpel_hv<P: Px, const W: usize, const H: usize, const BITS: u32>(o: &mut Tmp<P>, src: *const u8, st: isize) {
    let mut t = [[0i32; 16]; 21];
    for y in 0..H + 5 {
        // SAFETY: as in `hpel_h`.
        let s = unsafe { row::<P>(src, st, y as isize - 2, -2, W + 5) };
        for x in 0..W {
            t[y][x] = tap6(s[x].v(), s[x + 1].v(), s[x + 2].v(), s[x + 3].v(), s[x + 4].v(), s[x + 5].v());
        }
    }
    for y in 0..H {
        for x in 0..W {
            let v = tap6(t[y][x], t[y + 1][x], t[y + 2][x], t[y + 3][x], t[y + 4][x], t[y + 5][x]);
            o[y][x] = clip::<P, BITS>((v + 512) >> 10);
        }
    }
}

/// Quarter sample interpolation of a `W`x`H` block at fraction (`MX`, `MY`).
#[inline(always)]
unsafe fn k_qpel<
    P: Px,
    const W: usize,
    const H: usize,
    const MX: usize,
    const MY: usize,
    const AVG: bool,
    const BITS: u32,
>(
    dst: *mut u8,
    src: *const u8,
    st: isize,
) {
    let size = std::mem::size_of::<P>() as isize;
    let mut a = [[P::default(); 16]; 16];
    let mut b = [[P::default(); 16]; 16];
    // Which half sample planes the position averages.
    let (right, below) = (if MX == 3 { size } else { 0 }, if MY == 3 { st } else { 0 });
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut two = true;
        match (MX, MY) {
            (0, 0) => {
                for y in 0..H {
                    a[y][..W].copy_from_slice(row(src, st, y as isize, 0, W));
                }
                two = false;
            }
            (_, 0) => {
                hpel_h::<P, W, H, BITS>(&mut a, src, st);
                two = MX != 2;
            }
            (0, _) => {
                hpel_v::<P, W, H, BITS>(&mut a, src, st);
                two = MY != 2;
            }
            (2, 2) => {
                hpel_hv::<P, W, H, BITS>(&mut a, src, st);
                two = false;
            }
            (2, _) => {
                hpel_h::<P, W, H, BITS>(&mut a, src.offset(below), st);
                hpel_hv::<P, W, H, BITS>(&mut b, src, st);
            }
            (_, 2) => {
                hpel_v::<P, W, H, BITS>(&mut a, src.offset(right), st);
                hpel_hv::<P, W, H, BITS>(&mut b, src, st);
            }
            _ => {
                hpel_h::<P, W, H, BITS>(&mut a, src.offset(below), st);
                hpel_v::<P, W, H, BITS>(&mut b, src.offset(right), st);
            }
        }
        if two && (MX == 0 || MY == 0) {
            for y in 0..H {
                b[y][..W].copy_from_slice(row(src.offset(right + below), st, y as isize, 0, W));
            }
        }
        for y in 0..H {
            let d = row_mut::<P>(dst, st, y as isize, W);
            let (a, b) = (&a[y][..W], &b[y][..W]);
            for x in 0..W {
                let v = if two { (a[x].v() + b[x].v() + 1) >> 1 } else { a[x].v() };
                d[x] = P::of(if AVG { (d[x].v() + v + 1) >> 1 } else { v });
            }
        }
    }
}

#[inline(always)]
unsafe fn k_chroma<P: Px, const W: usize, const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    st: isize,
    h: i32,
    mx: i32,
    my: i32,
) {
    let (a, b, c, d) = ((8 - mx) * (8 - my), mx * (8 - my), (8 - mx) * my, mx * my);
    // A column or a row that has no weight is not read.
    let (right, below) = ((mx != 0) as usize, (my != 0) as isize);
    for y in 0..h as isize {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (s0, t0) = (row::<P>(src, st, y, 0, W), row::<P>(src, st, y + below, 0, W));
            let (s1, t1) = (row::<P>(src, st, y, right as isize, W), row::<P>(src, st, y + below, right as isize, W));
            let o = row_mut::<P>(dst, st, y, W);
            for x in 0..W {
                let v = (a * s0[x].v() + b * s1[x].v() + c * t0[x].v() + d * t1[x].v() + 32) >> 6;
                o[x] = P::of(if AVG { (o[x].v() + v + 1) >> 1 } else { v });
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// Weighted prediction (clause 8.4.2.3); offsets are scaled by the caller
// ---------------------------------------------------------------------------------

#[inline(always)]
unsafe fn k_weight<P: Px, const W: usize, const BITS: u32>(
    block: *mut u8,
    st: isize,
    h: i32,
    denom: i32,
    weight: i32,
    offset: i32,
) {
    let offset = (offset << denom) + if denom > 0 { 1 << (denom - 1) } else { 0 };
    for y in 0..h as isize {
        // SAFETY: guaranteed by the caller.
        for p in unsafe { row_mut::<P>(block, st, y, W) } {
            *p = clip::<P, BITS>((p.v() * weight + offset) >> denom);
        }
    }
}

#[inline(always)]
unsafe fn k_biweight<P: Px, const W: usize, const BITS: u32>(
    dst: *mut u8,
    src: *const u8,
    st: isize,
    h: i32,
    denom: i32,
    weightd: i32,
    weights: i32,
    offset: i32,
) {
    let offset = ((2 * offset) | 1) << denom;
    for y in 0..h as isize {
        // SAFETY: guaranteed by the caller.
        let (d, s) = unsafe { (row_mut::<P>(dst, st, y, W), row::<P>(src, st, y, 0, W)) };
        for x in 0..W {
            d[x] = clip::<P, BITS>((d[x].v() * weightd + s[x].v() * weights + offset) >> (denom + 1));
        }
    }
}

// ---------------------------------------------------------------------------------
// Deblocking filter (clause 8.7.2)
// ---------------------------------------------------------------------------------

/// The samples of a line across an edge: `N` on each side, `p0` at `N - 1`.
#[inline(always)]
unsafe fn line<P: Px, const N: usize, const M: usize>(p: *const u8, across: isize) -> [i32; M] {
    // SAFETY: guaranteed by the caller.
    std::array::from_fn(|i| unsafe { (*(p.offset((i as isize - N as isize) * across) as *const P)).v() })
}

/// `across`: step in bytes from q0 to q1; `along`: step along the edge of `4 * PER` lines.
#[inline(always)]
unsafe fn k_luma<P: Px, const BITS: u32>(pix: *mut u8, across: isize, along: isize, al: i32, be: i32, tc0: *const i8) {
    let (alpha, beta) = (al << (BITS - 8), be << (BITS - 8));
    for i in 0..4 {
        // SAFETY: `tc0` has 4 entries.
        let t = unsafe { *tc0.add(i) } as i32;
        if t < 0 {
            continue;
        }
        let t = t << (BITS - 8);
        for k in 0..4 {
            // SAFETY: the caller guarantees 3 samples on each side of the 16 sample edge.
            unsafe {
                let p = pix.offset((i * 4 + k) as isize * along);
                let [p2, p1, p0, q0, q1, q2] = line::<P, 3, 6>(p, across);
                if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
                    continue;
                }
                let put = |o: isize, v: i32| *(p.offset(o * across) as *mut P) = clip::<P, BITS>(v);
                let mut tc = t;
                if (p2 - p0).abs() < beta {
                    put(-2, p1 + ((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1).max(-t).min(t));
                    tc += 1;
                }
                if (q2 - q0).abs() < beta {
                    put(1, q1 + ((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1).max(-t).min(t));
                    tc += 1;
                }
                let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).max(-tc).min(tc);
                put(-1, p0 + d);
                put(0, q0 - d);
            }
        }
    }
}

#[inline(always)]
unsafe fn k_luma_intra<P: Px, const BITS: u32>(pix: *mut u8, across: isize, along: isize, al: i32, be: i32) {
    let (alpha, beta) = (al << (BITS - 8), be << (BITS - 8));
    for k in 0..16 {
        // SAFETY: the caller guarantees 4 samples on each side of the 16 sample edge.
        unsafe {
            let p = pix.offset(k * along);
            let [p3, p2, p1, p0, q0, q1, q2, q3] = line::<P, 4, 8>(p, across);
            if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
                continue;
            }
            let put = |o: isize, v: i32| *(p.offset(o * across) as *mut P) = P::of(v);
            let small = (p0 - q0).abs() < (alpha >> 2) + 2;
            if small && (p2 - p0).abs() < beta {
                put(-1, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
                put(-2, (p2 + p1 + p0 + q0 + 2) >> 2);
                put(-3, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
            } else {
                put(-1, (2 * p1 + p0 + q1 + 2) >> 2);
            }
            if small && (q2 - q0).abs() < beta {
                put(0, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
                put(1, (p0 + q0 + q1 + q2 + 2) >> 2);
                put(2, (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
            } else {
                put(0, (2 * q1 + q0 + p1 + 2) >> 2);
            }
        }
    }
}

/// `PER`: lines per clipping value (2, or 4 for the vertical edges of 4:2:2).
#[inline(always)]
unsafe fn k_chroma_edge<P: Px, const PER: usize, const BITS: u32>(
    pix: *mut u8,
    across: isize,
    along: isize,
    al: i32,
    be: i32,
    tc0: *const i8,
) {
    let (alpha, beta) = (al << (BITS - 8), be << (BITS - 8));
    for i in 0..4 {
        // SAFETY: `tc0` has 4 entries.
        let t = unsafe { *tc0.add(i) } as i32;
        if t < 0 {
            continue;
        }
        let tc = (t << (BITS - 8)) + 1;
        for k in 0..PER {
            // SAFETY: the caller guarantees 2 samples on each side of the edge.
            unsafe {
                let p = pix.offset((i * PER + k) as isize * along);
                let [p1, p0, q0, q1] = line::<P, 2, 4>(p, across);
                if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
                    let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).max(-tc).min(tc);
                    *(p.offset(-across) as *mut P) = clip::<P, BITS>(p0 + d);
                    *(p as *mut P) = clip::<P, BITS>(q0 - d);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn k_chroma_edge_intra<P: Px, const PER: usize, const BITS: u32>(
    pix: *mut u8,
    across: isize,
    along: isize,
    al: i32,
    be: i32,
) {
    let (alpha, beta) = (al << (BITS - 8), be << (BITS - 8));
    for k in 0..4 * PER {
        // SAFETY: the caller guarantees 2 samples on each side of the edge.
        unsafe {
            let p = pix.offset(k as isize * along);
            let [p1, p0, q0, q1] = line::<P, 2, 4>(p, across);
            if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
                *(p.offset(-across) as *mut P) = P::of((2 * p1 + p0 + q1 + 2) >> 2);
                *(p as *mut P) = P::of((2 * q1 + q0 + p1 + 2) >> 2);
            }
        }
    }
}

/// One set of kernels, compiled with the given function attribute.
macro_rules! kernels {
    ($name:ident, $(#[$attr:meta])*) => {
        #[allow(clippy::missing_safety_doc)]
        mod $name {
            use super::*;

            $(#[$attr])*
            unsafe fn idct4<P: Px, const TR: bool, const B: u32>(d: *mut u8, st: isize, b: *mut i16) {
                // SAFETY: forwarded contract, as in all functions of this module.
                unsafe { k_idct4::<P, TR, B>(d, st, b) }
            }
            $(#[$attr])*
            unsafe fn idct8<P: Px, const TR: bool, const B: u32>(d: *mut u8, st: isize, b: *mut i16) {
                // SAFETY: forwarded.
                unsafe { k_idct8::<P, TR, B>(d, st, b) }
            }
            $(#[$attr])*
            unsafe fn idct_dc<P: Px, const N: usize, const B: u32>(d: *mut u8, st: isize, b: *mut i16) {
                // SAFETY: forwarded.
                unsafe { k_idct_dc::<P, N, B>(d, st, b) }
            }
            $(#[$attr])*
            unsafe fn qpel<
                P: Px, const W: usize, const H: usize, const MX: usize, const MY: usize, const AVG: bool, const B: u32,
            >(d: *mut u8, s: *const u8, st: isize) {
                // SAFETY: forwarded.
                unsafe { k_qpel::<P, W, H, MX, MY, AVG, B>(d, s, st) }
            }
            $(#[$attr])*
            unsafe fn chroma<P: Px, const W: usize, const AVG: bool>(
                d: *mut u8, s: *const u8, st: isize, h: i32, mx: i32, my: i32,
            ) {
                // SAFETY: forwarded.
                unsafe { k_chroma::<P, W, AVG>(d, s, st, h, mx, my) }
            }
            $(#[$attr])*
            unsafe fn weight<P: Px, const W: usize, const B: u32>(
                b: *mut u8, st: isize, h: i32, denom: i32, w: i32, o: i32,
            ) {
                // SAFETY: forwarded.
                unsafe { k_weight::<P, W, B>(b, st, h, denom, w, o) }
            }
            $(#[$attr])*
            #[allow(clippy::too_many_arguments)]
            unsafe fn biweight<P: Px, const W: usize, const B: u32>(
                d: *mut u8, s: *const u8, st: isize, h: i32, denom: i32, wd: i32, ws: i32, o: i32,
            ) {
                // SAFETY: forwarded.
                unsafe { k_biweight::<P, W, B>(d, s, st, h, denom, wd, ws, o) }
            }
            $(#[$attr])*
            unsafe fn luma<P: Px, const V: bool, const B: u32>(p: *mut u8, st: isize, al: i32, be: i32, tc: *const i8) {
                let size = std::mem::size_of::<P>() as isize;
                let (across, along) = if V { (st, size) } else { (size, st) };
                // SAFETY: forwarded.
                unsafe { k_luma::<P, B>(p, across, along, al, be, tc) }
            }
            $(#[$attr])*
            unsafe fn luma_intra<P: Px, const V: bool, const B: u32>(p: *mut u8, st: isize, al: i32, be: i32) {
                let size = std::mem::size_of::<P>() as isize;
                let (across, along) = if V { (st, size) } else { (size, st) };
                // SAFETY: forwarded.
                unsafe { k_luma_intra::<P, B>(p, across, along, al, be) }
            }
            $(#[$attr])*
            unsafe fn edge<P: Px, const V: bool, const PER: usize, const B: u32>(
                p: *mut u8, st: isize, al: i32, be: i32, tc: *const i8,
            ) {
                let size = std::mem::size_of::<P>() as isize;
                let (across, along) = if V { (st, size) } else { (size, st) };
                // SAFETY: forwarded.
                unsafe { k_chroma_edge::<P, PER, B>(p, across, along, al, be, tc) }
            }
            $(#[$attr])*
            unsafe fn edge_intra<P: Px, const V: bool, const PER: usize, const B: u32>(
                p: *mut u8, st: isize, al: i32, be: i32,
            ) {
                let size = std::mem::size_of::<P>() as isize;
                let (across, along) = if V { (st, size) } else { (size, st) };
                // SAFETY: forwarded.
                unsafe { k_chroma_edge_intra::<P, PER, B>(p, across, along, al, be) }
            }
            unsafe fn pair<P: Px, const V: bool, const PER: usize, const B: u32>(
                cb: *mut u8, cr: *mut u8, st: isize, al: i32, be: i32, tc: *const i8,
            ) {
                // SAFETY: forwarded.
                unsafe {
                    edge::<P, V, PER, B>(cb, st, al, be, tc);
                    edge::<P, V, PER, B>(cr, st, al, be, tc);
                }
            }

            macro_rules! positions {
                ($p:ty, $w:literal, $h:literal, $avg:literal, $b:ident) => {
                    [
                        qpel::<$p, $w, $h, 0, 0, $avg, $b> as QpelFn,
                        qpel::<$p, $w, $h, 1, 0, $avg, $b>,
                        qpel::<$p, $w, $h, 2, 0, $avg, $b>,
                        qpel::<$p, $w, $h, 3, 0, $avg, $b>,
                        qpel::<$p, $w, $h, 0, 1, $avg, $b>,
                        qpel::<$p, $w, $h, 1, 1, $avg, $b>,
                        qpel::<$p, $w, $h, 2, 1, $avg, $b>,
                        qpel::<$p, $w, $h, 3, 1, $avg, $b>,
                        qpel::<$p, $w, $h, 0, 2, $avg, $b>,
                        qpel::<$p, $w, $h, 1, 2, $avg, $b>,
                        qpel::<$p, $w, $h, 2, 2, $avg, $b>,
                        qpel::<$p, $w, $h, 3, 2, $avg, $b>,
                        qpel::<$p, $w, $h, 0, 3, $avg, $b>,
                        qpel::<$p, $w, $h, 1, 3, $avg, $b>,
                        qpel::<$p, $w, $h, 2, 3, $avg, $b>,
                        qpel::<$p, $w, $h, 3, 3, $avg, $b>,
                    ]
                };
            }

            /// The transforms with 32-bit coefficients and the chroma edges of the format.
            pub fn common<P: Px, const B: u32>(d: &mut Dsp, tall: bool) {
                d.idct4_add = idct4::<P, false, B>;
                d.idct8_add = idct8::<P, false, B>;
                d.idct4_add_tr = idct4::<P, true, B>;
                d.idct8_add_tr = idct8::<P, true, B>;
                d.idct4_dc_add = idct_dc::<P, 4, B>;
                d.idct8_dc_add = idct_dc::<P, 8, B>;
                if tall {
                    d.loop_chroma_h = edge::<P, false, 4, B>;
                    d.loop_chroma_pair_h = pair::<P, false, 4, B>;
                    d.loop_chroma_intra_h = edge_intra::<P, false, 4, B>;
                }
            }

            /// Everything for 16-bit samples of `B` significant bits.
            pub fn all<const B: u32>(d: &mut Dsp, tall: bool) {
                d.put_qpel = [
                    positions!(u16, 16, 16, false, B),
                    positions!(u16, 8, 8, false, B),
                    positions!(u16, 4, 4, false, B),
                ];
                d.avg_qpel = [
                    positions!(u16, 16, 16, true, B),
                    positions!(u16, 8, 8, true, B),
                    positions!(u16, 4, 4, true, B),
                ];
                d.put_qpel_rect = [
                    positions!(u16, 16, 8, false, B),
                    positions!(u16, 8, 16, false, B),
                    positions!(u16, 8, 4, false, B),
                    positions!(u16, 4, 8, false, B),
                ];
                d.avg_qpel_rect = [
                    positions!(u16, 16, 8, true, B),
                    positions!(u16, 8, 16, true, B),
                    positions!(u16, 8, 4, true, B),
                    positions!(u16, 4, 8, true, B),
                ];
                d.put_chroma = [chroma::<u16, 8, false> as ChromaMcFn, chroma::<u16, 4, false>, chroma::<u16, 2, false>];
                d.avg_chroma = [chroma::<u16, 8, true> as ChromaMcFn, chroma::<u16, 4, true>, chroma::<u16, 2, true>];
                d.weight = [weight::<u16, 16, B>, weight::<u16, 8, B>, weight::<u16, 4, B>, weight::<u16, 2, B>];
                d.biweight =
                    [biweight::<u16, 16, B>, biweight::<u16, 8, B>, biweight::<u16, 4, B>, biweight::<u16, 2, B>];
                d.loop_luma_v = luma::<u16, true, B>;
                d.loop_luma_h = luma::<u16, false, B>;
                d.loop_luma_intra_v = luma_intra::<u16, true, B>;
                d.loop_luma_intra_h = luma_intra::<u16, false, B>;
                d.loop_chroma_v = edge::<u16, true, 2, B>;
                d.loop_chroma_h = edge::<u16, false, 2, B>;
                d.loop_chroma_pair_v = pair::<u16, true, 2, B>;
                d.loop_chroma_pair_h = pair::<u16, false, 2, B>;
                d.loop_chroma_intra_v = edge_intra::<u16, true, 2, B>;
                d.loop_chroma_intra_h = edge_intra::<u16, false, 2, B>;
                common::<u16, B>(d, tall);
            }
        }
    };
}

kernels!(plain,);
#[cfg(target_arch = "x86_64")]
kernels!(avx2, #[target_feature(enable = "avx2")]);

/// The kernels of `base` (a table for 8-bit 4:2:0) replaced as far as a stream of
/// `depth` bits needs others; `tall`: the chroma planes have the height of luma but
/// half the width (4:2:2). `None`: no kernels for this depth.
pub fn table(base: &Dsp, depth: u8, tall: bool) -> Option<Dsp> {
    let mut d = *base;
    macro_rules! pick {
        ($set:ident) => {
            match depth {
                8 => $set::common::<u8, 8>(&mut d, tall),
                10 => $set::all::<10>(&mut d, tall),
                12 => $set::all::<12>(&mut d, tall),
                _ => return None,
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2 {
        pick!(avx2);
        crate::deep_avx2::table(&mut d, depth, tall);
        return Some(d);
    }
    pick!(plain);
    Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand-written kernels compute what the plain loops do, for all depths and formats.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn hand_written_kernels_match_the_plain_loops() {
        if fffmpeg_core::cpu::tier() < fffmpeg_core::cpu::Tier::Avx2 {
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed >> 16
        };
        const S: usize = 64;
        const AT: usize = 16 * S + 16;
        for (depth, tall) in [(8, false), (8, true), (10, false), (10, true), (12, false), (12, true)] {
            let mut r = Dsp::scalar();
            match depth {
                8 => plain::common::<u8, 8>(&mut r, tall),
                10 => plain::all::<10>(&mut r, tall),
                _ => plain::all::<12>(&mut r, tall),
            }
            let d = table(&Dsp::scalar(), depth, tall).unwrap();
            let (size, max) = (if depth == 8 { 1usize } else { 2 }, (1u64 << depth) - 1);
            for round in 0..300 {
                let base = next() % (max + 1);
                let mut gen = || -> Vec<u16> {
                    (0..S * S)
                        .map(|_| match round % 4 {
                            // Extremes, small steps around a level, anything.
                            0 => (next() & 1) * max,
                            1 | 2 => (base + next() % (12 << (depth - 8))).min(max),
                            _ => next() % (max + 1),
                        } as u16)
                        .collect()
                };
                let bytes = |v: Vec<u16>| -> Vec<u16> {
                    // (Samples of one byte lie two in a word; the buffer stays aligned.)
                    if size == 2 {
                        v
                    } else {
                        v.chunks(2).map(|c| c[0] | c[1] << 8).collect()
                    }
                };
                let (dst, src) = (bytes(gen()), bytes(gen()));
                let st = (S * size) as isize;
                let check = |what: &str, f: &dyn Fn(*mut u8, *const u8), g: &dyn Fn(*mut u8, *const u8)| {
                    let (mut a, mut b) = (dst.clone(), dst.clone());
                    let s = (src.as_ptr() as *const u8).wrapping_add(AT * size);
                    f((a.as_mut_ptr() as *mut u8).wrapping_add(AT * size), s);
                    g((b.as_mut_ptr() as *mut u8).wrapping_add(AT * size), s);
                    assert!(a == b, "{what}, {depth} bits, tall {tall}, round {round}");
                };
                // SAFETY (all calls below): the blocks and their margins of at most 8 samples lie
                // inside the buffers of 64x64 samples.
                let (mx, my) = ((next() % 8) as i32, (next() % 8) as i32);
                let mut w = || (next() % 256) as i32 - 128;
                let (w0, w1, o) = (w(), w(), w() << (depth - 8));
                let de = (next() % 8) as i32;
                let (al, be) = ((next() % 256) as i32, (next() % 19) as i32);
                let tc: [i8; 4] = std::array::from_fn(|_| (next() % 27) as i8 - 1);
                let t = tc.as_ptr();
                if size == 2 {
                    for f in 0..16 {
                        let all = |d: &Dsp| {
                            [
                                d.put_qpel[0],
                                d.put_qpel[1],
                                d.put_qpel[2],
                                d.avg_qpel[0],
                                d.avg_qpel[1],
                                d.avg_qpel[2],
                                d.put_qpel_rect[0],
                                d.put_qpel_rect[1],
                                d.put_qpel_rect[2],
                                d.put_qpel_rect[3],
                                d.avg_qpel_rect[0],
                                d.avg_qpel_rect[1],
                                d.avg_qpel_rect[2],
                                d.avg_qpel_rect[3],
                            ]
                        };
                        for (k, (x, y)) in all(&r).into_iter().zip(all(&d)).enumerate() {
                            check(&format!("qpel {k} {f}"), &|p, q| unsafe { x[f](p, q, st) }, &|p, q| unsafe {
                                y[f](p, q, st)
                            });
                        }
                    }
                    for (x, y) in [(r.put_chroma, d.put_chroma), (r.avg_chroma, d.avg_chroma)] {
                        for k in 0..3 {
                            check(
                                &format!("chroma {k} {mx} {my}"),
                                &|p, q| unsafe { x[k](p, q, st, 8, mx, my) },
                                &|p, q| unsafe { y[k](p, q, st, 8, mx, my) },
                            );
                        }
                    }
                    for k in 0..4 {
                        check(
                            &format!("weight {k}"),
                            &|p, _| unsafe { r.weight[k](p, st, 8, de, w0, o) },
                            &|p, _| unsafe { d.weight[k](p, st, 8, de, w0, o) },
                        );
                        check(
                            &format!("biweight {k}"),
                            &|p, q| unsafe { r.biweight[k](p, q, st, 8, de, w0, w1, o) },
                            &|p, q| unsafe { d.biweight[k](p, q, st, 8, de, w0, w1, o) },
                        );
                    }
                    for (n, x, y) in [
                        ("luma_v", r.loop_luma_v, d.loop_luma_v),
                        ("luma_h", r.loop_luma_h, d.loop_luma_h),
                        ("chroma_v", r.loop_chroma_v, d.loop_chroma_v),
                    ] {
                        check(n, &|p, _| unsafe { x(p, st, al, be, t) }, &|p, _| unsafe { y(p, st, al, be, t) });
                    }
                    for (n, x, y) in [
                        ("luma_intra_v", r.loop_luma_intra_v, d.loop_luma_intra_v),
                        ("luma_intra_h", r.loop_luma_intra_h, d.loop_luma_intra_h),
                        ("chroma_intra_v", r.loop_chroma_intra_v, d.loop_chroma_intra_v),
                    ] {
                        check(n, &|p, _| unsafe { x(p, st, al, be) }, &|p, _| unsafe { y(p, st, al, be) });
                    }
                    let cr = 24 * size;
                    let (x, y) = (r.loop_chroma_pair_v, d.loop_chroma_pair_v);
                    check("pair_v", &|p, _| unsafe { x(p, p.add(cr), st, al, be, t) }, &|p, _| unsafe {
                        y(p, p.add(cr), st, al, be, t)
                    });
                }
                if size == 2 || tall {
                    let (x, y) = (r.loop_chroma_h, d.loop_chroma_h);
                    check("chroma_h", &|p, _| unsafe { x(p, st, al, be, t) }, &|p, _| unsafe { y(p, st, al, be, t) });
                    let (x, y) = (r.loop_chroma_intra_h, d.loop_chroma_intra_h);
                    check("chroma_intra_h", &|p, _| unsafe { x(p, st, al, be) }, &|p, _| unsafe { y(p, st, al, be) });
                    let cr = 24 * size;
                    let (x, y) = (r.loop_chroma_pair_h, d.loop_chroma_pair_h);
                    check("pair_h", &|p, _| unsafe { x(p, p.add(cr), st, al, be, t) }, &|p, _| unsafe {
                        y(p, p.add(cr), st, al, be, t)
                    });
                }
                // Coefficients as in streams, and any number at all.
                let wild = round % 5 == 4;
                let c: Vec<i32> =
                    (0..64)
                        .map(|i| {
                            if wild {
                                next() as i32
                            } else {
                                (next() % (4 << depth)) as i32 - (2 << depth) >> (i / 12)
                            }
                        })
                        .collect();
                for (n, len, x, y) in [
                    ("idct4", 16, r.idct4_add_tr, d.idct4_add_tr),
                    ("idct8", 64, r.idct8_add_tr, d.idct8_add_tr),
                    ("raster idct4", 16, r.idct4_add, d.idct4_add),
                    ("raster idct8", 64, r.idct8_add, d.idct8_add),
                    ("dc4", 1, r.idct4_dc_add, d.idct4_dc_add),
                    ("dc8", 1, r.idct8_dc_add, d.idct8_dc_add),
                ] {
                    let run = |f: crate::dsp::IdctFn, p: *mut u8| {
                        let mut b = c[..len].to_vec();
                        // SAFETY: as above; `b` has the coefficients of the block.
                        unsafe { f(p, st, b.as_mut_ptr() as *mut i16) };
                        assert!(b.iter().all(|&v| v == 0));
                    };
                    check(n, &|p, _| run(x, p), &|p, _| run(y, p));
                }
            }
        }
    }

    /// With 8 significant bits the 16-bit kernels compute what the 8-bit ones do.
    #[test]
    fn deep_kernels_match_the_8_bit_reference() {
        let r = Dsp::scalar();
        let mut d = r;
        plain::all::<8>(&mut d, false);
        #[allow(unused_mut)]
        let mut sets = vec![d];
        #[cfg(target_arch = "x86_64")]
        if fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2 {
            avx2::all::<8>(&mut d, false);
            sets.push(d);
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed >> 16
        };
        const S: usize = 48;
        const AT: usize = 8 * S + 8;
        for d in sets {
            for round in 0..60 {
                let smooth = round % 3 == 0;
                let mut gen = || -> Vec<u8> {
                    (0..S * S).map(|_| if smooth { 100 + next() % 12 } else { next() % 256 } as u8).collect()
                };
                let (dst, src) = (gen(), gen());
                let wide = |v: &[u8]| -> Vec<u16> { v.iter().map(|&b| b as u16).collect() };
                let src16 = wide(&src);
                let check = |what: String, f8: &dyn Fn(*mut u8, *const u8), f16: &dyn Fn(*mut u8, *const u8)| {
                    let (mut a, mut b) = (dst.clone(), wide(&dst));
                    // (one pointer for the whole buffer: the kernels go before `AT`, too)
                    f8(a.as_mut_ptr().wrapping_add(AT), src.as_ptr().wrapping_add(AT));
                    f16(b.as_mut_ptr().wrapping_add(AT) as *mut u8, src16.as_ptr().wrapping_add(AT) as *const u8);
                    assert!(wide(&a) == b, "{what}");
                };
                let (s8, s16) = (S as isize, 2 * S as isize);
                // SAFETY (all blocks below): the blocks and their margins of at most 8
                // samples lie inside the 48x48 buffers.
                for f in 0..16 {
                    for (i, (x, y)) in [r.put_qpel, r.avg_qpel].iter().zip([d.put_qpel, d.avg_qpel]).enumerate() {
                        for k in 0..3 {
                            check(format!("qpel {i} {k} {f}"), &|p, q| unsafe { x[k][f](p, q, s8) }, &|p, q| unsafe {
                                y[k][f](p, q, s16)
                            });
                        }
                    }
                    let sets = [r.put_qpel_rect, r.avg_qpel_rect];
                    for (i, (x, y)) in sets.iter().zip([d.put_qpel_rect, d.avg_qpel_rect]).enumerate() {
                        for k in 0..4 {
                            check(format!("rect {i} {k} {f}"), &|p, q| unsafe { x[k][f](p, q, s8) }, &|p, q| unsafe {
                                y[k][f](p, q, s16)
                            });
                        }
                    }
                }
                let (mx, my) = ((next() % 8) as i32, (next() % 8) as i32);
                for (x, y) in [(r.put_chroma, d.put_chroma), (r.avg_chroma, d.avg_chroma)] {
                    for k in 0..3 {
                        check(
                            format!("chroma {k} {mx} {my}"),
                            &|p, q| unsafe { x[k](p, q, s8, 8, mx, my) },
                            &|p, q| unsafe { y[k](p, q, s16, 8, mx, my) },
                        );
                    }
                }
                let (w0, w1, o) =
                    ((next() % 256) as i32 - 128, (next() % 256) as i32 - 128, (next() % 256) as i32 - 128);
                let de = (next() % 8) as i32;
                for k in 0..4 {
                    check(format!("weight {k}"), &|p, _| unsafe { r.weight[k](p, s8, 8, de, w0, o) }, &|p, _| unsafe {
                        d.weight[k](p, s16, 8, de, w0, o)
                    });
                    check(
                        format!("biweight {k}"),
                        &|p, q| unsafe { r.biweight[k](p, q, s8, 8, de, w0, w1, o) },
                        &|p, q| unsafe { d.biweight[k](p, q, s16, 8, de, w0, w1, o) },
                    );
                }
                let (al, be) = ((next() % 60) as i32, (next() % 19) as i32);
                let tc: [i8; 4] = std::array::from_fn(|_| (next() % 12) as i8 - 1);
                let t = tc.as_ptr();
                for (n, x, y) in [
                    ("luma_v", r.loop_luma_v, d.loop_luma_v),
                    ("luma_h", r.loop_luma_h, d.loop_luma_h),
                    ("chroma_v", r.loop_chroma_v, d.loop_chroma_v),
                    ("chroma_h", r.loop_chroma_h, d.loop_chroma_h),
                ] {
                    check(n.into(), &|p, _| unsafe { x(p, s8, al, be, t) }, &|p, _| unsafe { y(p, s16, al, be, t) });
                }
                for (n, x, y) in [
                    ("luma_intra_v", r.loop_luma_intra_v, d.loop_luma_intra_v),
                    ("luma_intra_h", r.loop_luma_intra_h, d.loop_luma_intra_h),
                    ("chroma_intra_v", r.loop_chroma_intra_v, d.loop_chroma_intra_v),
                    ("chroma_intra_h", r.loop_chroma_intra_h, d.loop_chroma_intra_h),
                ] {
                    check(n.into(), &|p, _| unsafe { x(p, s8, al, be) }, &|p, _| unsafe { y(p, s16, al, be) });
                }
                let c: Vec<i16> = (0..64).map(|i| (next() % 1024) as i16 - 512 >> (i / 16)).collect();
                for (n, len, x, y) in [
                    ("idct4", 16, r.idct4_add_tr, d.idct4_add_tr),
                    ("idct8", 64, r.idct8_add_tr, d.idct8_add_tr),
                    ("raster idct4", 16, r.idct4_add, d.idct4_add),
                    ("raster idct8", 64, r.idct8_add, d.idct8_add),
                    ("dc4", 1, r.idct4_dc_add, d.idct4_dc_add),
                    ("dc8", 1, r.idct8_dc_add, d.idct8_dc_add),
                ] {
                    let block = || c[..len].to_vec();
                    check(n.into(), &|p, _| unsafe { x(p, s8, block().as_mut_ptr()) }, &|p, _| unsafe {
                        let mut b: Vec<i32> = block().iter().map(|&v| v as i32).collect();
                        y(p, s16, b.as_mut_ptr() as *mut i16);
                        assert!(b.iter().all(|&v| v == 0));
                    });
                }
            }
        }
    }
}
