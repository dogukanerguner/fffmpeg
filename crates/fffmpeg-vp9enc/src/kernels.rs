//! Differences between blocks of samples. Written so that the compiler makes vector code of them.
//!
//! All `unsafe` functions here: the pointers lead to `w` by `h` samples, rows being a stride apart,
//! that nobody else writes.
use fffmpeg_vp9::pixel::Pixel;

/// Sum of absolute differences.
#[inline]
pub unsafe fn sad<P: Pixel>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    #[inline(always)]
    unsafe fn go<P: Pixel, const N: usize>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
        let mut sum = 0u32;
        for y in 0..h {
            let mut row = 0u32;
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                let (p, q) = unsafe {
                    (*a.add(y * sa + x).cast::<[P; N]>(), *b.add(y * sb + x).cast::<[P; N]>())
                };
                for i in 0..N {
                    row += P::distance(p[i], q[i]) as u32;
                }
            }
            sum += row;
        }
        sum
    }
    // SAFETY: by the caller.
    unsafe {
        match w {
            0..=7 => go::<P, 4>(a, sa, b, sb, w, h),
            8..=15 => go::<P, 8>(a, sa, b, sb, w, h),
            _ => go::<P, 16>(a, sa, b, sb, w, h),
        }
    }
}

/// Sum of squared differences.
#[inline]
pub unsafe fn sse<P: Pixel>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 {
    #[inline(always)]
    unsafe fn go<P: Pixel, const N: usize>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 {
        let mut sum = 0u64;
        for y in 0..h {
            let mut row = 0u32;
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                let (p, q) = unsafe {
                    (*a.add(y * sa + x).cast::<[P; N]>(), *b.add(y * sb + x).cast::<[P; N]>())
                };
                for i in 0..N {
                    let d = P::distance(p[i], q[i]) as u32;
                    row += d * d;
                }
            }
            sum += row as u64;
        }
        sum
    }
    // SAFETY: by the caller.
    unsafe {
        match w {
            0..=7 => go::<P, 4>(a, sa, b, sb, w, h),
            8..=15 => go::<P, 8>(a, sa, b, sb, w, h),
            _ => go::<P, 16>(a, sa, b, sb, w, h),
        }
    }
}

/// `a - b`, tightly packed.
#[inline]
pub unsafe fn residual<P: Pixel>(
    a: *const P,
    sa: usize,
    b: *const P,
    sb: usize,
    w: usize,
    h: usize,
    out: &mut [i16],
) {
    for (y, out) in out.chunks_exact_mut(w).take(h).enumerate() {
        // SAFETY: by the caller.
        let (a, b) = unsafe { (std::slice::from_raw_parts(a.add(y * sa), w), std::slice::from_raw_parts(b.add(y * sb), w)) };
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            *o = (a.int() - b.int()) as i16;
        }
    }
}

type V = [i16; 8];

#[inline(always)]
fn butterfly(a: V, b: V) -> (V, V) {
    let (mut s, mut d) = ([0; 8], [0; 8]);
    for i in 0..8 {
        s[i] = a[i].wrapping_add(b[i]);
        d[i] = a[i].wrapping_sub(b[i]);
    }
    (s, d)
}

#[inline(always)]
fn hadamard(r: [V; 8]) -> [V; 8] {
    let [a, b, c, d, e, f, g, h] = r;
    let ((a, b), (c, d), (e, f), (g, h)) = (butterfly(a, b), butterfly(c, d), butterfly(e, f), butterfly(g, h));
    let ((a, c), (b, d), (e, g), (f, h)) = (butterfly(a, c), butterfly(b, d), butterfly(e, g), butterfly(f, h));
    let ((a, e), (b, f), (c, g), (d, h)) = (butterfly(a, e), butterfly(b, f), butterfly(c, g), butterfly(d, h));
    [a, b, c, d, e, f, g, h]
}

#[inline(always)]
fn turned(mut r: [V; 8]) -> [V; 8] {
    for _ in 0..3 {
        let o = r;
        for i in 0..4 {
            let (a, b) = (&o[i], &o[i + 4]);
            r[2 * i] = [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3]];
            r[2 * i + 1] = [a[4], b[4], a[5], b[5], a[6], b[6], a[7], b[7]];
        }
    }
    r
}

/// Sum of absolute values of the 8x8 Hadamard transforms of the difference, on the scale of [`sad`];
/// blocks 4 wide or high: [`sad`].
#[inline]
pub unsafe fn satd<P: Pixel>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    if w < 8 || h < 8 {
        // SAFETY: by the caller.
        return unsafe { sad(a, sa, b, sb, w, h) };
    }
    let mut sum = 0;
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            // SAFETY: by the caller.
            sum += unsafe { satd8(a.add(y * sa + x), sa, b.add(y * sb + x), sb) };
        }
    }
    sum
}

#[inline(always)]
unsafe fn satd8<P: Pixel>(a: *const P, sa: usize, b: *const P, sb: usize) -> u32 {
    let mut r = [[0i16; 8]; 8];
    for (y, r) in r.iter_mut().enumerate() {
        // SAFETY: by the caller.
        let (p, q) = unsafe { (*a.add(y * sa).cast::<[P; 8]>(), *b.add(y * sb).cast::<[P; 8]>()) };
        for i in 0..8 {
            r[i] = (p[i].int() - q[i].int()) as i16;
        }
    }
    let r = hadamard(turned(hadamard(r)));
    let mut sum = 0u32;
    for r in &r {
        for v in r {
            sum += v.unsigned_abs() as u32;
        }
    }
    (sum + 2) >> 2
}

/// Sum and sum of squares, for the variance of 8x8 samples.
#[inline]
pub unsafe fn moments8<P: Pixel>(a: *const P, sa: usize) -> (u32, u32) {
    let (mut s, mut q) = (0, 0);
    for y in 0..8 {
        // SAFETY: by the caller.
        let p = unsafe { *a.add(y * sa).cast::<[P; 8]>() };
        for v in p {
            let v = v.int() as u32;
            s += v;
            q += v * v;
        }
    }
    (s, q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn against_the_plain_sums() {
        let a: Vec<u8> = (0..64 * 64u32).map(|i| (i * 7919 >> 5) as u8).collect();
        let b: Vec<u8> = (0..64 * 64u32).map(|i| (i * 104729 >> 7) as u8).collect();
        for (w, h) in [(4, 4), (8, 4), (4, 8), (8, 8), (16, 32), (64, 64)] {
            let d = |f: fn(i64) -> i64| -> i64 {
                (0..h).flat_map(|y| (0..w).map(move |x| y * 64 + x)).map(|i| f(a[i] as i64 - b[i] as i64)).sum()
            };
            // SAFETY: 64x64 samples.
            unsafe {
                assert_eq!(sad(a.as_ptr(), 64, b.as_ptr(), 64, w, h) as i64, d(i64::abs));
                assert_eq!(sse(a.as_ptr(), 64, b.as_ptr(), 64, w, h) as i64, d(|v| v * v));
            }
        }
        // a constant difference has one coefficient: 64 times it, divided by 4
        // SAFETY: 8x8 samples.
        unsafe { assert_eq!(satd([9u8; 64].as_ptr(), 8, [4u8; 64].as_ptr(), 8, 8, 8), 64 * 5 / 4) };
    }
}
