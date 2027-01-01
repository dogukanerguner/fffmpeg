//! Two-dimensional transforms (section 8.7), several rows or columns at a time.
use crate::pixel::Pixel;
use crate::txfm_gen::*;

/// Several numbers that go through a one-dimensional transform side by side.
pub trait Lane: Copy {
    /// Products before they are rounded.
    type W: Copy;
    const N: usize;
    fn zero() -> Self;
    fn load(from: &[i32]) -> Self;
    fn store(self, to: &mut [i32]);
    /// From numbers of 16 bits.
    #[inline(always)]
    fn load_short(from: &[i16]) -> Self {
        let mut lane = [0i32; 8];
        lane[..Self::N].iter_mut().zip(&from[..Self::N]).for_each(|(l, r)| *l = *r as i32);
        Self::load(&lane)
    }
    /// Times a power of two; a negative one divides and rounds.
    fn shift(self, left: i32) -> Self;
    /// Rows to columns of `N` by `N` numbers.
    #[inline(always)]
    fn turn(v: &mut [Self]) {
        let mut lanes = [[0i32; 8]; 8];
        for (v, l) in v.iter().zip(&mut lanes) {
            v.store(l);
        }
        for (i, v) in v.iter_mut().enumerate() {
            *v = Self::load(&lanes.map(|l| l[i]));
        }
    }
    /// Adds this, divided by `1 << shift`, to `N` samples.
    ///
    /// # Safety
    /// They are there and the caller's alone.
    #[inline(always)]
    unsafe fn add_to<P: Pixel>(self, to: *mut P, shift: u32, max: i32) {
        let mut lane = [0i32; 8];
        self.shift(-(shift as i32)).store(&mut lane);
        // SAFETY: by the caller.
        let to = unsafe { std::slice::from_raw_parts_mut(to, Self::N) };
        for (d, r) in to.iter_mut().zip(&lane) {
            *d = P::clip(d.int().wrapping_add(*r), max);
        }
    }
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn mul(self, c: i32) -> Self::W;
    /// `a * c + b * s`
    fn dot(a: Self, c: i32, b: Self, s: i32) -> Self::W;
    fn wadd(a: Self::W, b: Self::W) -> Self::W;
    fn wsub(a: Self::W, b: Self::W) -> Self::W;
    fn wneg(a: Self::W) -> Self::W;
    /// Divided by 2^14.
    fn round(a: Self::W) -> Self;
}

macro_rules! lane {
    ($(#[$m:meta])* $name:ident, $w:ty) => {
        $(#[$m])*
        #[derive(Clone, Copy)]
        pub struct $name<const N: usize>([i32; N]);

        impl<const N: usize> Lane for $name<N> {
            type W = [$w; N];
            const N: usize = N;
            #[inline(always)]
            fn zero() -> Self {
                $name([0; N])
            }
            #[inline(always)]
            fn load(from: &[i32]) -> Self {
                $name(*from.first_chunk().unwrap())
            }
            #[inline(always)]
            fn store(self, to: &mut [i32]) {
                *to.first_chunk_mut().unwrap() = self.0;
            }
            #[inline(always)]
            fn shift(mut self, left: i32) -> Self {
                for v in &mut self.0 {
                    *v = if left >= 0 { *v << left } else { v.wrapping_add(1 << (-left - 1)) >> -left };
                }
                self
            }
            #[inline(always)]
            fn add(mut self, o: Self) -> Self {
                for i in 0..N {
                    self.0[i] = self.0[i].wrapping_add(o.0[i]);
                }
                self
            }
            #[inline(always)]
            fn sub(mut self, o: Self) -> Self {
                for i in 0..N {
                    self.0[i] = self.0[i].wrapping_sub(o.0[i]);
                }
                self
            }
            #[inline(always)]
            fn neg(mut self) -> Self {
                for i in 0..N {
                    self.0[i] = self.0[i].wrapping_neg();
                }
                self
            }
            #[inline(always)]
            fn mul(self, c: i32) -> Self::W {
                let mut w = [0; N];
                for i in 0..N {
                    w[i] = (self.0[i] as $w).wrapping_mul(c as $w);
                }
                w
            }
            #[inline(always)]
            fn dot(a: Self, c: i32, b: Self, s: i32) -> Self::W {
                let mut w = [0; N];
                for i in 0..N {
                    w[i] = (a.0[i] as $w).wrapping_mul(c as $w).wrapping_add((b.0[i] as $w).wrapping_mul(s as $w));
                }
                w
            }
            #[inline(always)]
            fn wadd(mut a: Self::W, b: Self::W) -> Self::W {
                for i in 0..N {
                    a[i] = a[i].wrapping_add(b[i]);
                }
                a
            }
            #[inline(always)]
            fn wsub(mut a: Self::W, b: Self::W) -> Self::W {
                for i in 0..N {
                    a[i] = a[i].wrapping_sub(b[i]);
                }
                a
            }
            #[inline(always)]
            fn wneg(mut a: Self::W) -> Self::W {
                for i in 0..N {
                    a[i] = a[i].wrapping_neg();
                }
                a
            }
            #[inline(always)]
            fn round(a: Self::W) -> Self {
                let mut r = [0; N];
                for i in 0..N {
                    r[i] = (a[i].wrapping_add(1 << 13) >> 14) as i32;
                }
                $name(r)
            }
        }
    };
}

lane!(
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    /// For samples of 8 bits: products fit in 32 bits.
    Narrow,
    i32
);
lane!(
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    /// For samples of 10 and 12 bits.
    Deep,
    i64
);

/// Eight at a time for samples of 8 bits.
#[cfg(target_arch = "aarch64")]
type Eight = crate::neon::Short;
#[cfg(target_arch = "aarch64")]
type Quad = crate::neon::Four;
#[cfg(not(target_arch = "aarch64"))]
type Eight = Narrow<8>;
#[cfg(not(target_arch = "aarch64"))]
type Quad = Narrow<4>;
/// The same for deep samples.
#[cfg(target_arch = "aarch64")]
type DeepEight = crate::neon::Longs;
#[cfg(target_arch = "aarch64")]
type DeepQuad = crate::neon::Long;
#[cfg(not(target_arch = "aarch64"))]
type DeepEight = Deep<8>;
#[cfg(not(target_arch = "aarch64"))]
type DeepQuad = Deep<4>;

const SINPI: [i32; 4] = [5283, 9929, 13377, 15212];

/// 8.7.1.6
#[inline(always)]
fn iadst4<L: Lane>(t: &mut [L; 4]) {
    let x0 = L::wadd(L::dot(t[0], SINPI[0], t[2], SINPI[3]), t[3].mul(SINPI[1]));
    let x1 = L::wsub(L::dot(t[0], SINPI[1], t[2], -SINPI[0]), t[3].mul(SINPI[3]));
    let x2 = t[0].sub(t[2]).add(t[3]).mul(SINPI[2]);
    let x3 = t[1].mul(SINPI[2]);
    *t = [L::round(L::wadd(x0, x3)), L::round(L::wadd(x1, x3)), L::round(x2), L::round(L::wsub(L::wadd(x0, x1), x3))];
}

/// The transpose of [`iadst4`].
#[inline(always)]
fn fadst4<L: Lane>(t: &mut [L; 4]) {
    let [a, b, c, d] = *t;
    let sum = a.add(b);
    // rows of the matrix of the inverse, read as columns
    *t = [
        L::round(L::wadd(L::wadd(L::dot(a, SINPI[0], b, SINPI[1]), c.mul(SINPI[2])), d.mul(SINPI[3]))),
        L::round(L::wsub(sum.mul(SINPI[2]), d.mul(SINPI[2]))),
        L::round(L::wadd(L::wsub(L::dot(a, SINPI[3], b, -SINPI[0]), c.mul(SINPI[2])), d.mul(SINPI[1]))),
        L::round(L::wadd(L::wadd(L::dot(a, SINPI[1], b, -SINPI[3]), c.mul(SINPI[2])), d.mul(-SINPI[0]))),
    ];
}

/// One pass: `in_` has `n` values for each of the lanes from `at` on, `stride` apart.
#[inline(always)]
fn pass<L: Lane, const N: usize>(
    in_: &[i32],
    at: usize,
    known: usize,
    out: &mut [L; N],
    f: impl Fn(&mut [L; N], usize),
) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = if i < known { L::load(&in_[i * N + at..]) } else { L::zero() };
    }
    f(out, known);
}

#[inline(always)]
fn inverse<L: Lane, P: Pixel, const N: usize, const M: usize>(
    coefs: &mut [i32],
    rows: usize,
    cols: usize,
    shift: u32,
    dst: *mut P,
    stride: usize,
    max: i32,
    row_f: impl Fn(&mut [L; N], usize),
    col_f: impl Fn(&mut [L; N], usize),
) {
    // rows of `N` numbers, `L::N` in one: `M` of them
    let mut tmp = [L::zero(); M];
    let wide = N / L::N;
    let mut v = [L::zero(); N];
    for at in (0..rows).step_by(L::N) {
        // `coefs` is stored column by column, so lanes are rows
        pass(coefs, at, cols, &mut v, &row_f);
        for (j, block) in v.chunks_exact_mut(L::N).enumerate() {
            L::turn(block);
            for (k, y) in block.iter().enumerate() {
                tmp[(at + k) * wide + j] = *y;
            }
        }
    }
    for c in 0..cols {
        coefs[c * N..c * N + rows].fill(0);
    }
    let rows = rows.next_multiple_of(L::N);
    for at in (0..N).step_by(L::N) {
        for (i, v) in v.iter_mut().enumerate() {
            *v = if i < rows { tmp[i * wide + at / L::N] } else { L::zero() };
        }
        col_f(&mut v, rows);
        for (i, x) in v.iter().enumerate() {
            // SAFETY: the caller's block has `N` rows of `N` samples.
            unsafe { x.add_to(dst.add(i * stride + at), shift, max) };
        }
    }
}

/// Adds the inverse transform of `coefs` to a block of samples and clears them.
///
/// `coefs` has the `4 << tx` squared coefficients column by column; those that are not zero are
/// in the first `rows` rows and `cols` columns. `tx_type`: 1: the columns use the ADST, 2: the rows, 3: both.
///
/// # Safety
/// `dst` points to that many rows and columns, rows being `stride` apart, that are the caller's alone.
pub unsafe fn inverse_add<P: Pixel>(
    coefs: &mut [i32; 1024],
    rows: usize,
    cols: usize,
    tx: usize,
    tx_type: usize,
    dst: *mut P,
    stride: usize,
    max: i32,
) {
    if rows <= 1 && cols <= 1 && tx_type == 0 {
        // a constant
        let n = 4 << tx;
        let half = |v: i32| ((v as i64 * 11585 + (1 << 13)) >> 14) as i32;
        let v = half(half(coefs[0]));
        coefs[0] = 0;
        let shift = [4, 5, 6, 6][tx];
        let v = (v + (1 << (shift - 1))) >> shift;
        for y in 0..n {
            // SAFETY: by the caller.
            let row = unsafe { std::slice::from_raw_parts_mut(dst.add(y * stride), n) };
            row.iter_mut().for_each(|d| *d = P::clip(d.int() + v, max));
        }
        return;
    }
    if P::DEEP {
        typed::<DeepQuad, DeepEight, P>(coefs, rows, cols, tx, tx_type, dst, stride, max)
    } else {
        typed::<Quad, Eight, P>(coefs, rows, cols, tx, tx_type, dst, stride, max)
    }
}

#[inline(always)]
fn typed<L4: Lane, L8: Lane, P: Pixel>(
    coefs: &mut [i32; 1024],
    rows: usize,
    cols: usize,
    tx: usize,
    tx_type: usize,
    dst: *mut P,
    stride: usize,
    max: i32,
) {
    macro_rules! go {
        ($l:ty, $n:literal, $m:literal, $shift:literal, $dct:expr, $adst:expr) => {{
            let (dct, adst) = ($dct, $adst);
            match tx_type {
                0 => inverse::<$l, P, $n, $m>(coefs, rows, cols, $shift, dst, stride, max, dct, dct),
                1 => inverse::<$l, P, $n, $m>(coefs, rows, cols, $shift, dst, stride, max, dct, adst),
                2 => inverse::<$l, P, $n, $m>(coefs, rows, cols, $shift, dst, stride, max, adst, dct),
                _ => inverse::<$l, P, $n, $m>(coefs, rows, cols, $shift, dst, stride, max, adst, adst),
            }
        }};
    }
    match tx {
        0 => go!(L4, 4, 4, 4, |x: &mut [L4; 4], _| idct4(x), |x: &mut [L4; 4], _| iadst4(x)),
        1 => go!(
            L8,
            8,
            8,
            5,
            |x: &mut [L8; 8], known: usize| if known <= 4 { idct8_4(x) } else { idct8(x) },
            |x: &mut [L8; 8], _| iadst8(x)
        ),
        2 => go!(
            L8,
            16,
            32,
            6,
            |x: &mut [L8; 16], known: usize| if known <= 4 {
                idct16_4(x)
            } else if known <= 8 {
                idct16_8(x)
            } else {
                idct16(x)
            },
            |x: &mut [L8; 16], _| iadst16(x)
        ),
        _ => {
            let dct = |x: &mut [L8; 32], known: usize| {
                if known <= 8 {
                    idct32_8(x)
                } else if known <= 16 {
                    idct32_16(x)
                } else {
                    idct32(x)
                }
            };
            inverse::<L8, P, 32, 128>(coefs, rows, cols, 6, dst, stride, max, dct, dct)
        }
    }
}

/// 8.7.1.10
#[inline]
fn iwht(t: [i32; 4], shift: u32) -> [i32; 4] {
    let [mut a, mut c, mut d, mut b] = t.map(|v| v >> shift);
    a = a.wrapping_add(c);
    d = d.wrapping_sub(b);
    let e = a.wrapping_sub(d) >> 1;
    b = e.wrapping_sub(b);
    c = e.wrapping_sub(c);
    a = a.wrapping_sub(b);
    d = d.wrapping_add(c);
    [a, b, c, d]
}

/// The lossless transform; `coefs` as for [`inverse_add`].
///
/// # Safety
/// As for [`inverse_add`], 4x4.
pub unsafe fn inverse_wht_add<P: Pixel>(coefs: &mut [i32; 1024], dst: *mut P, stride: usize, max: i32) {
    let mut t = [[0; 4]; 4];
    for (i, t) in t.iter_mut().enumerate() {
        *t = iwht([0, 1, 2, 3].map(|j| coefs[j * 4 + i]), 2);
    }
    coefs[..16].fill(0);
    for x in 0..4 {
        let c = iwht([0, 1, 2, 3].map(|i| t[i][x]), 0);
        for (y, v) in c.into_iter().enumerate() {
            // SAFETY: by the caller.
            unsafe {
                let d = dst.add(y * stride + x);
                *d = P::clip((*d).int().wrapping_add(v), max);
            }
        }
    }
}

/// The forward transform of an encoder: `coefs` (row by row) from the residual, on the scale the
/// quantizers are for (32x32: twice that, as the decoder halves).
pub fn forward(residual: &[i16], coefs: &mut [i32], tx: usize, tx_type: usize, deep: bool) {
    #[inline(always)]
    fn two_d<L: Lane, const N: usize, const M: usize>(
        residual: &[i16],
        coefs: &mut [i32],
        up: i32,
        mid: i32,
        down: i32,
        col_f: impl Fn(&mut [L; N]),
        row_f: impl Fn(&mut [L; N]),
    ) {
        let mut tmp = [L::zero(); M];
        let wide = N / L::N;
        let mut v = [L::zero(); N];
        for at in (0..N).step_by(L::N) {
            for (i, v) in v.iter_mut().enumerate() {
                *v = L::load_short(&residual[i * N + at..]).shift(up);
            }
            col_f(&mut v);
            // turned, for the rows
            for (j, block) in v.chunks_exact_mut(L::N).enumerate() {
                L::turn(block);
                for (k, y) in block.iter().enumerate() {
                    tmp[(at + k) * wide + j] = if mid < 0 { y.shift(mid) } else { *y };
                }
            }
        }
        for at in (0..N).step_by(L::N) {
            for (j, v) in v.iter_mut().enumerate() {
                *v = tmp[j * wide + at / L::N];
            }
            row_f(&mut v);
            for (j, block) in v.chunks_exact_mut(L::N).enumerate() {
                L::turn(block);
                for (k, y) in block.iter().enumerate() {
                    let y = if down < 0 { y.shift(down) } else { *y };
                    y.store(&mut coefs[(at + k) * N + j * L::N..]);
                }
            }
        }
    }
    #[inline(always)]
    fn typed<L4: Lane, L8: Lane>(residual: &[i16], coefs: &mut [i32], tx: usize, tx_type: usize) {
        macro_rules! go {
            ($l:ty, $n:literal, $m:literal, $up:expr, $mid:expr, $down:expr, $dct:expr, $adst:expr) => {
                match tx_type {
                    0 => two_d::<$l, $n, $m>(residual, coefs, $up, $mid, $down, $dct, $dct),
                    1 => two_d::<$l, $n, $m>(residual, coefs, $up, $mid, $down, $adst, $dct),
                    2 => two_d::<$l, $n, $m>(residual, coefs, $up, $mid, $down, $dct, $adst),
                    _ => two_d::<$l, $n, $m>(residual, coefs, $up, $mid, $down, $adst, $adst),
                }
            };
        }
        match tx {
            0 => go!(L4, 4, 4, 4, 0, -2, fdct4, fadst4),
            1 => go!(L8, 8, 8, 2, 0, -1, fdct8, fadst8),
            2 => go!(L8, 16, 32, 2, -2, 0, fdct16, fadst16),
            _ => two_d::<L8, 32, 128>(residual, coefs, 2, -4, 0, fdct32, fdct32),
        }
    }
    if deep {
        typed::<DeepQuad, DeepEight>(residual, coefs, tx, tx_type)
    } else {
        typed::<Quad, Eight>(residual, coefs, tx, tx_type)
    }
}

/// The transpose of the lossless transform's inverse, exactly undone by it.
pub fn forward_wht(residual: &[i16], coefs: &mut [i32]) {
    let f = |t: [i32; 4]| {
        // [`iwht`] backwards
        let [mut a, mut b, mut c, mut d] = t;
        a += b;
        d -= c;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= c;
        d += b;
        [a, c, d, b]
    };
    let mut t = [[0; 4]; 4];
    for x in 0..4 {
        let c = f([0, 1, 2, 3].map(|y| residual[y * 4 + x] as i32));
        for y in 0..4 {
            t[y][x] = c[y];
        }
    }
    for y in 0..4 {
        for (x, v) in f(t[y]).into_iter().enumerate() {
            coefs[y * 4 + x] = v * 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn residual(n: usize, seed: u32) -> Vec<i16> {
        let mut s = seed;
        (0..n * n)
            .map(|_| {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                ((s >> 16) % 201) as i16 - 100
            })
            .collect()
    }

    #[test]
    fn forward_and_back() {
        for deep in [false, true] {
            for tx in 0..4 {
                let n = 4 << tx;
                for tx_type in 0..if tx == 3 { 1 } else { 4 } {
                    let r = residual(n, 7 + tx as u32 * 10 + tx_type as u32);
                    let mut c = vec![0; n * n];
                    forward(&r, &mut c, tx, tx_type, deep);
                    let mut t = [0i32; 1024];
                    for i in 0..n * n {
                        t[(i % n) * n + i / n] = c[i];
                    }
                    let check = |got: Vec<i32>| {
                        for (a, b) in got.iter().zip(&r) {
                            assert!((a - *b as i32).abs() <= 1, "{tx} {tx_type}: {a} {b}");
                        }
                    };
                    // SAFETY: the blocks have the size of the transform.
                    unsafe {
                        if deep {
                            let mut d = vec![512u16; n * n];
                            inverse_add(&mut t, n, n, tx, tx_type, d.as_mut_ptr(), n, 1023);
                            check(d.iter().map(|v| *v as i32 - 512).collect());
                        } else {
                            let mut d = vec![128u8; n * n];
                            inverse_add(&mut t, n, n, tx, tx_type, d.as_mut_ptr(), n, 255);
                            check(d.iter().map(|v| *v as i32 - 128).collect());
                        }
                    }
                    assert!(t.iter().all(|v| *v == 0));
                }
            }
        }
    }

    #[test]
    fn lossless() {
        for seed in 0..50 {
            let r = residual(4, seed);
            let mut c = [0; 16];
            forward_wht(&r, &mut c);
            let mut t = [0i32; 1024];
            for i in 0..16 {
                t[(i % 4) * 4 + i / 4] = c[i];
            }
            let mut d = [128u8; 16];
            // SAFETY: 4x4 samples.
            unsafe { inverse_wht_add(&mut t, d.as_mut_ptr(), 4, 255) };
            assert_eq!(d.map(|v| v as i16 - 128).to_vec(), r);
        }
    }
}
