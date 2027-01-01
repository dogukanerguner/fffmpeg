//! Differences between blocks of samples. Written so that the compiler makes vector code of them.
//!
//! All `unsafe` functions here: the pointers lead to `w` by `h` samples, rows being a stride apart,
//! that nobody else writes.
#[cfg(target_arch = "aarch64")]
use crate::neon;
use fffmpeg_vp9::pixel::Pixel;
use fffmpeg_vp9::tables::SUBPEL_FILTERS;

/// Runs the version for NEON if the samples have 8 bits (and `$ok`), and returns.
macro_rules! fast {
    ($ok:expr, $f:ident($a:ident, $sa:ident, $b:ident, $sb:ident $(, $r:expr)*)) => {
        #[cfg(target_arch = "aarch64")]
        if !P::DEEP && $ok {
            // SAFETY: by the caller, and samples that are not deep are bytes.
            return unsafe { neon::$f($a.cast(), $sa, $b.cast(), $sb $(, $r)*) };
        }
    };
}

/// Sum of absolute differences.
#[inline]
pub unsafe fn sad<P: Pixel>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    fast!(true, sad(a, sa, b, sb, w, h));
    #[inline(always)]
    unsafe fn go<P: Pixel, const N: usize>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
        let mut sum = 0u32;
        for y in 0..h {
            let mut row = 0u32;
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                let (p, q) = unsafe { (*a.add(y * sa + x).cast::<[P; N]>(), *b.add(y * sb + x).cast::<[P; N]>()) };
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
    fast!(w >= 8, sse(a, sa, b, sb, w, h));
    #[inline(always)]
    unsafe fn go<P: Pixel, const N: usize>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 {
        let mut sum = 0u64;
        for y in 0..h {
            let mut row = 0u32;
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                let (p, q) = unsafe { (*a.add(y * sa + x).cast::<[P; N]>(), *b.add(y * sb + x).cast::<[P; N]>()) };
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
pub unsafe fn residual<P: Pixel>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize, out: &mut [i16]) {
    fast!(w >= 8, residual(a, sa, b, sb, w, h, out));
    for (y, out) in out.chunks_exact_mut(w).take(h).enumerate() {
        // SAFETY: by the caller.
        let (a, b) =
            unsafe { (std::slice::from_raw_parts(a.add(y * sa), w), std::slice::from_raw_parts(b.add(y * sb), w)) };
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
        s[i] = a[i].saturating_add(b[i]);
        d[i] = a[i].saturating_sub(b[i]);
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
    fast!(w >= 8 && h >= 8, satd(a, sa, b, sb, w, h));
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

/// [`satd`], for blocks of 32x32 and more from every other 8x8 block of it.
#[inline]
pub unsafe fn satd_about<P: Pixel>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    // SAFETY: by the caller.
    unsafe {
        if w < 32 || h < 32 {
            return satd(a, sa, b, sb, w, h);
        }
        let mut sum = 0;
        for y in (0..h).step_by(8) {
            for x in (y & 8..w).step_by(16) {
                sum += satd(a.add(y * sa + x), sa, b.add(y * sb + x), sb, 8, 8);
            }
        }
        2 * sum
    }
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

/// The regular filters with their outer taps folded into the next, by eighths of a sample: a quick
/// stand-in that keeps edges as sharp, which decides whether a vector between samples is any good.
static FOLDED: [[i16; 4]; 8] = {
    let mut t = [[0; 4]; 8];
    let mut i = 0;
    while i < 8 {
        let f = &SUBPEL_FILTERS[0][2 * i];
        t[i] = [f[0] + f[1] + f[2], f[3], f[4], f[5] + f[6] + f[7]];
        i += 1;
    }
    t
};

/// Between samples by eighths, about as the decoder would, into rows 64 apart. There are a row and a
/// column more before and two behind.
#[inline]
pub unsafe fn between<P: Pixel>(
    a: *const P,
    sa: usize,
    to: *mut P,
    w: usize,
    h: usize,
    fx: usize,
    fy: usize,
    max: i32,
) {
    let (fx, fy) = (&FOLDED[fx], &FOLDED[fy]);
    #[cfg(target_arch = "aarch64")]
    if !P::DEEP && w >= 8 {
        // SAFETY: by the caller, and samples that are not deep are bytes.
        return unsafe { neon::between(a.cast(), sa, to.cast(), w, h, fx, fy) };
    }
    let mut mid = [P::default(); 64 * 67];
    let mix = |s: [P; 4], f: &[i16; 4]| {
        P::clip((s.iter().zip(f).map(|(s, f)| s.int() * *f as i32).sum::<i32>() + 64) >> 7, max)
    };
    for y in 0..h + 3 {
        // (without a filter the rows around are not asked for)
        if fy[1] == 128 && !(1..=h).contains(&y) {
            continue;
        }
        for x in 0..w {
            // SAFETY: by the caller.
            let s = unsafe {
                let p = a.add(x).wrapping_add(y * sa).wrapping_sub(sa);
                if fx[1] == 128 {
                    [P::default(), *p, P::default(), P::default()]
                } else {
                    [*p.sub(1), *p, *p.add(1), *p.add(2)]
                }
            };
            mid[y * 64 + x] = mix(s, fx);
        }
    }
    for y in 0..h {
        for x in 0..w {
            let v = mix(std::array::from_fn(|t| mid[(y + t) * 64 + x]), fy);
            // SAFETY: by the caller.
            unsafe { *to.add(y * 64 + x) = v };
        }
    }
}

/// The mean of two blocks, both with rows 64 apart, into the first.
#[inline]
pub unsafe fn average<P: Pixel>(a: *mut P, b: *const P, w: usize, h: usize) {
    for y in 0..h {
        for x in (0..w).step_by(8) {
            // SAFETY: by the caller.
            unsafe {
                let (p, q) = (&mut *a.add(y * 64 + x).cast::<[P; 8]>(), &*b.add(y * 64 + x).cast::<[P; 8]>());
                for i in 0..8 {
                    p[i] = P::new((p[i].int() + q[i].int() + 1) >> 1);
                }
            }
        }
    }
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
        // the same from samples of 8 and 16 bits, that is from both versions
        let deep = |v: &[u8]| v.iter().map(|v| *v as u16).collect::<Vec<u16>>();
        let (da, db) = (deep(&a), deep(&b));
        for (w, h) in [(4, 8), (8, 4), (8, 8), (8, 16), (16, 8), (32, 32), (64, 32), (64, 64)] {
            // SAFETY: 64x64 samples.
            unsafe {
                let one = satd(a.as_ptr(), 64, b.as_ptr(), 64, w, h);
                assert_eq!(one, satd(da.as_ptr(), 64, db.as_ptr(), 64, w, h));
                let mut r = [vec![0; w * h], vec![0; w * h]];
                residual(a.as_ptr(), 64, b.as_ptr(), 64, w, h, &mut r[0]);
                residual(da.as_ptr(), 64, db.as_ptr(), 64, w, h, &mut r[1]);
                assert_eq!(r[0], r[1]);
                // (with room around)
                let (w, h) = (w.min(32), h.min(32));
                let (a, da) = (&a[64 * 8 + 8..], &da[64 * 8 + 8..]);
                for (fx, fy) in [(0, 0), (3, 0), (0, 5), (4, 4), (7, 1)] {
                    let (mut one, mut two) = ([0u8; 64 * 64], [0u16; 64 * 64]);
                    between(a.as_ptr(), 64, one.as_mut_ptr(), w, h, fx, fy, 255);
                    between(da.as_ptr(), 64, two.as_mut_ptr(), w, h, fx, fy, 255);
                    assert_eq!(deep(&one), two);
                }
            }
        }
        // a constant difference has one coefficient: 64 times it, divided by 4
        // SAFETY: 8x8 samples.
        unsafe { assert_eq!(satd([9u8; 64].as_ptr(), 8, [4u8; 64].as_ptr(), 8, 8, 8), 64 * 5 / 4) };
    }
}
