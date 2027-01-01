//! The kernels as plain loops, which say what the others have to compute, and are compiled again for
//! AVX2 and SSE4.1. What the functions do is explained in [`super`]; all `unsafe` ones want pointers
//! to blocks of the size asked for.
use super::{Band, Edge, Px};
use fffmpeg_hevc::kernels::DCT;

/// Calls `$go::<P, N>` with the largest `N` of 16, 8, 4, 2 that divides the width.
macro_rules! by_width {
    ($w:expr, $go:ident $args:tt) => {
        match $w.trailing_zeros() {
            0 | 1 => $go::<P, 2> $args,
            2 => $go::<P, 4> $args,
            3 => $go::<P, 8> $args,
            _ => $go::<P, 16> $args,
        }
    };
}

/// `N` samples.
#[inline(always)]
unsafe fn get<P: Px, const N: usize>(p: *const P) -> [P; N] {
    // SAFETY: by the caller.
    unsafe { p.cast::<[P; N]>().read_unaligned() }
}

#[inline(always)]
pub unsafe fn sad<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
        let mut sum = 0u32;
        for y in 0..h {
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                let (p, q) = unsafe { (get::<P, N>(a.add(y * sa + x)), get::<P, N>(b.add(y * sb + x))) };
                for i in 0..N {
                    sum += (p[i].wide() - q[i].wide()).unsigned_abs() as u32;
                }
            }
        }
        sum
    }
    // SAFETY: by the caller.
    unsafe { by_width!(w, go(a, sa, b, sb, w, h)) }
}

#[inline(always)]
pub unsafe fn sad_x4<P: Px>(a: *const P, sa: usize, b: [*const P; 4], sb: usize, w: usize, h: usize) -> [u32; 4] {
    // SAFETY: by the caller.
    b.map(|b| unsafe { sad(a, sa, b, sb, w, h) })
}

#[inline(always)]
pub unsafe fn sad_mean<P: Px>(a: *const P, sa: usize, b: [*const P; 2], sb: [usize; 2], w: usize, h: usize) -> u32 {
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(
        a: *const P,
        sa: usize,
        b: [*const P; 2],
        sb: [usize; 2],
        w: usize,
        h: usize,
    ) -> u32 {
        let mut sum = 0u32;
        for y in 0..h {
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                let (p, q, r) = unsafe {
                    (
                        get::<P, N>(a.add(y * sa + x)),
                        get::<P, N>(b[0].add(y * sb[0] + x)),
                        get::<P, N>(b[1].add(y * sb[1] + x)),
                    )
                };
                for i in 0..N {
                    sum += (p[i].wide() - ((q[i].wide() + r[i].wide() + 1) >> 1)).unsigned_abs() as u32;
                }
            }
        }
        sum
    }
    // SAFETY: by the caller.
    unsafe { by_width!(w, go(a, sa, b, sb, w, h)) }
}

#[inline(always)]
pub unsafe fn sse<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 {
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u64 {
        let mut sum = 0u64;
        for y in 0..h {
            // (64 squares of 12 bits stay within 32)
            let mut row = 0u32;
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                let (p, q) = unsafe { (get::<P, N>(a.add(y * sa + x)), get::<P, N>(b.add(y * sb + x))) };
                for i in 0..N {
                    let d = (p[i].wide() - q[i].wide()) as i32;
                    row += (d * d) as u32;
                }
            }
            sum += row as u64;
        }
        sum
    }
    // SAFETY: by the caller.
    unsafe { by_width!(w, go(a, sa, b, sb, w, h)) }
}

#[inline(always)]
pub fn sse_i16(a: &[i16], b: &[i16]) -> u64 {
    a.chunks(64)
        .zip(b.chunks(64))
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .map(|(a, b)| {
                    let d = (*a as i32 - *b as i32).unsigned_abs();
                    d as u64 * d as u64
                })
                .sum::<u64>()
        })
        .sum()
}

#[inline(always)]
pub unsafe fn moments<P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> (u32, u64) {
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(a: *const P, sa: usize, w: usize, h: usize) -> (u32, u64) {
        let (mut s, mut q) = (0u32, 0u64);
        for y in 0..h {
            let mut row = 0u32;
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                let p = unsafe { get::<P, N>(a.add(y * sa + x)) };
                for i in 0..N {
                    let v = p[i].wide() as u32;
                    s += v;
                    row += v * v;
                }
            }
            q += row as u64;
        }
        (s, q)
    }
    // SAFETY: by the caller.
    unsafe { by_width!(w, go(a, sa, w, h)) }
}

/// Sum of absolute values of the Hadamard transform of `N`x`N`, without that of the first.
#[inline(always)]
fn hadamard<const N: usize>(mut r: [[i32; N]; N]) -> (u32, u32) {
    for _ in 0..2 {
        // the columns, then turned
        let mut step = 1;
        while step < N {
            for i in (0..N).filter(|i| i & step == 0) {
                for x in 0..N {
                    let (a, b) = (r[i][x], r[i + step][x]);
                    (r[i][x], r[i + step][x]) = (a + b, a - b);
                }
            }
            step *= 2;
        }
        let t = r;
        for y in 0..N {
            for x in 0..N {
                r[y][x] = t[x][y];
            }
        }
    }
    let all: u32 = r.iter().flatten().map(|v| v.unsigned_abs()).sum();
    (all - r[0][0].unsigned_abs(), all)
}

#[inline(always)]
unsafe fn difference<P: Px, const N: usize>(a: *const P, sa: usize, b: *const P, sb: usize) -> [[i32; N]; N] {
    std::array::from_fn(|y| {
        // SAFETY: by the caller.
        let (p, q) = unsafe { (get::<P, N>(a.add(y * sa)), get::<P, N>(b.add(y * sb))) };
        std::array::from_fn(|x| p[x].wide() as i32 - q[x].wide() as i32)
    })
}

#[inline(always)]
pub unsafe fn satd8<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize) -> u32 {
    // SAFETY: by the caller.
    (hadamard::<8>(unsafe { difference(a, sa, b, sb) }).1 + 2) >> 2
}

#[inline(always)]
pub unsafe fn satd4<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize) -> u32 {
    // SAFETY: by the caller.
    (hadamard::<4>(unsafe { difference(a, sa, b, sb) }).1 + 1) >> 1
}

/// Sum over the blocks of 8x8, those of 4x4 beside them, and of differences beside those.
#[inline(always)]
pub unsafe fn satd<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    let (w8, h8, w4, h4) = (w & !7, h & !7, w & !3, h & !3);
    let mut sum = 0;
    // SAFETY: by the caller.
    unsafe {
        for y in (0..h8).step_by(8) {
            for x in (0..w8).step_by(8) {
                sum += satd8(a.add(y * sa + x), sa, b.add(y * sb + x), sb);
            }
        }
        for y in (0..h4).step_by(4) {
            for x in (if y < h8 { w8 } else { 0 }..w4).step_by(4) {
                sum += satd4(a.add(y * sa + x), sa, b.add(y * sb + x), sb);
            }
        }
        if w4 < w {
            sum += sad(a.add(w4), sa, b.add(w4), sb, 2, h);
        }
        if h4 < h && w4 > 0 {
            sum += sad(a.add(h4 * sa), sa, b.add(h4 * sb), sb, w4, 2);
        }
    }
    sum
}

/// Of a block of 8x8 samples.
#[inline(always)]
pub unsafe fn texture8<P: Px>(a: *const P, sa: usize) -> u32 {
    // SAFETY: by the caller.
    let r = std::array::from_fn(|y| unsafe { get::<P, 8>(a.add(y * sa)) }.map(|v| v.wide() as i32));
    (hadamard::<8>(r).0 + 2) >> 2
}

#[inline(always)]
pub unsafe fn texture<P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> u32 {
    let at = |i: usize| (i / (w / 8) * 8, i % (w / 8) * 8);
    // SAFETY: by the caller.
    (0..w / 8 * (h / 8)).map(at).map(|(y, x)| unsafe { texture8(a.add(y * sa + x), sa) }).sum()
}

#[inline(always)]
pub unsafe fn psy<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    let at = |i: usize| (i / (w / 8) * 8, i % (w / 8) * 8);
    (0..w / 8 * (h / 8))
        .map(at)
        // SAFETY: by the caller.
        .map(|(y, x)| unsafe { texture8(a.add(y * sa + x), sa).abs_diff(texture8(b.add(y * sb + x), sb)) })
        .sum()
}

#[inline(always)]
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
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(
        a: *const P,
        sa: usize,
        b: *const P,
        sb: usize,
        out: *mut i16,
        so: usize,
        w: usize,
        h: usize,
    ) {
        for y in 0..h {
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                unsafe {
                    let (p, q) = (get::<P, N>(a.add(y * sa + x)), get::<P, N>(b.add(y * sb + x)));
                    let d: [i16; N] = std::array::from_fn(|i| p[i].wide() - q[i].wide());
                    out.add(y * so + x).cast::<[i16; N]>().write_unaligned(d);
                }
            }
        }
    }
    // SAFETY: by the caller.
    unsafe { by_width!(w, go(a, sa, b, sb, out, so, w, h)) }
}

#[inline(always)]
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
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(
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
        let max = ((1 << depth) - 1) as i16;
        for y in 0..h {
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                unsafe {
                    let v = get::<P, N>(p.add(y * sp + x));
                    let r = r.add(y * sr + x).cast::<[i16; N]>().read_unaligned();
                    let v: [P; N] =
                        std::array::from_fn(|i| P::narrow(v[i].wide().saturating_add(r[i]).max(0).min(max)));
                    d.add(y * sd + x).cast::<[P; N]>().write_unaligned(v);
                }
            }
        }
    }
    // SAFETY: by the caller.
    unsafe { by_width!(w, go(p, sp, r, sr, d, sd, w, h, depth)) }
}

#[inline(always)]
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
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(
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
        let max = ((1 << depth) - 1) as i16;
        for y in 0..h {
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                unsafe {
                    let (p, q) = (get::<P, N>(a.add(y * sa + x)), get::<P, N>(b.add(y * sb + x)));
                    let v: [P; N] = std::array::from_fn(|i| P::narrow((2 * p[i].wide() - q[i].wide()).max(0).min(max)));
                    d.add(y * sd + x).cast::<[P; N]>().write_unaligned(v);
                }
            }
        }
    }
    // SAFETY: by the caller.
    unsafe { by_width!(w, go(a, sa, b, sb, d, sd, w, h, depth)) }
}

/// One pass of the forward transform of `N`: the columns of `src` become rows.
#[inline(always)]
fn forward<const N: usize>(src: &[[i16; 32]; 32], shift: u32, out: &mut [[i16; 32]; 32]) {
    let round = 1i32 << (shift - 1);
    for c in (0..N).step_by(4) {
        // the part that is the same from both ends of a column, and that which changes its sign
        let mut even = [[0i32; 4]; N];
        for y in 0..N {
            for i in 0..4 {
                even[y][i] = src[y][c + i] as i32;
            }
        }
        // the transform of `n`, from its outer pairs inwards: odd rows here, even ones from half of it
        let (mut n, mut unit) = (N, 1);
        while n > 1 {
            let mut odd = [[0i32; 4]; N];
            for y in 0..n / 2 {
                for i in 0..4 {
                    let (a, b) = (even[y][i], even[n - 1 - y][i]);
                    (even[y][i], odd[y][i]) = (a + b, a - b);
                }
            }
            for k in (1..n).step_by(2) {
                let mut sum = [round; 4];
                for y in 0..n / 2 {
                    let f = DCT[k * unit * (32 / N)][y] as i32;
                    for i in 0..4 {
                        sum[i] += odd[y][i] * f;
                    }
                }
                for i in 0..4 {
                    out[c + i][k * unit] = (sum[i] >> shift) as i16;
                }
            }
            (n, unit) = (n / 2, unit * 2);
        }
        for i in 0..4 {
            out[c + i][0] = ((even[0][i] * 64 + round) >> shift) as i16;
        }
    }
}

#[inline(always)]
fn both<const N: usize>(r: &[i16], stride: usize, out: &mut [i16], log2: u32, depth: u32) {
    let (mut a, mut b) = ([[0i16; 32]; 32], [[0i16; 32]; 32]);
    for y in 0..N {
        a[y][..N].copy_from_slice(&r[y * stride..][..N]);
    }
    forward::<N>(&a, log2 + depth - 9, &mut b);
    forward::<N>(&b, log2 + 6, &mut a);
    for y in 0..N {
        out[y * N..][..N].copy_from_slice(&a[y][..N]);
    }
}

#[inline(always)]
pub fn dct(r: &[i16], stride: usize, out: &mut [i16], log2: u32, depth: u32) {
    match log2 {
        2 => both::<4>(r, stride, out, log2, depth),
        3 => both::<8>(r, stride, out, log2, depth),
        4 => both::<16>(r, stride, out, log2, depth),
        _ => both::<32>(r, stride, out, log2, depth),
    }
}

#[inline(always)]
pub fn dst(r: &[i16], stride: usize, out: &mut [i16], depth: u32) {
    const M: [[i32; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];
    let mut t = [[0i32; 4]; 4];
    let shift = depth - 7;
    for x in 0..4 {
        for k in 0..4 {
            let s: i32 = (0..4).map(|y| M[k][y] * r[y * stride + x] as i32).sum();
            t[x][k] = (s + (1 << shift >> 1)) >> shift;
        }
    }
    for k in 0..4 {
        for j in 0..4 {
            let s: i32 = (0..4).map(|x| M[j][x] * t[x][k]).sum();
            out[k * 4 + j] = ((s + 128) >> 8) as i16;
        }
    }
}

#[inline(always)]
pub fn quantise(c: &[i16], level: &mut [i16], scale: i32, add: i32, shift: u32) -> u32 {
    let mut count = 0;
    for (c, l) in c.as_chunks::<16>().0.iter().zip(level.as_chunks_mut::<16>().0) {
        let mut some = 0i32;
        for i in 0..16 {
            let v = ((c[i] as i32).abs() * scale + add) >> shift;
            let v = v.min(32767);
            some += (v != 0) as i32;
            l[i] = if c[i] < 0 { -v } else { v } as i16;
        }
        count += some as u32;
    }
    count
}

#[inline(always)]
pub fn dequantise(level: &[i16], c: &mut [i16], scale: i32, shift: i32) {
    for (l, c) in level.as_chunks::<16>().0.iter().zip(c.as_chunks_mut::<16>().0) {
        for i in 0..16 {
            let v = l[i] as i32 * scale;
            let v = if shift > 0 { (v + (1 << (shift - 1))) >> shift } else { v << -shift };
            c[i] = v.max(-32768).min(32767) as i16;
        }
    }
}

#[inline(always)]
pub unsafe fn mean<P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, d: *mut P, sd: usize, w: usize, h: usize) {
    #[inline(always)]
    unsafe fn go<P: Px, const N: usize>(
        a: *const P,
        sa: usize,
        b: *const P,
        sb: usize,
        d: *mut P,
        sd: usize,
        w: usize,
        h: usize,
    ) {
        for y in 0..h {
            for x in (0..w).step_by(N) {
                // SAFETY: by the caller.
                unsafe {
                    let (p, q) = (get::<P, N>(a.add(y * sa + x)), get::<P, N>(b.add(y * sb + x)));
                    let v: [P; N] = std::array::from_fn(|i| P::narrow((p[i].wide() + q[i].wide() + 1) >> 1));
                    d.add(y * sd + x).cast::<[P; N]>().write_unaligned(v);
                }
            }
        }
    }
    // SAFETY: by the caller.
    unsafe { by_width!(w, go(a, sa, b, sb, d, sd, w, h)) }
}

#[inline(always)]
pub unsafe fn halve<P: Px>(a: *const P, sa: usize, out: &mut [u8], depth: u32) {
    for (x, o) in out.iter_mut().enumerate() {
        // SAFETY: by the caller.
        let (p, q) = unsafe { (get::<P, 2>(a.add(2 * x)), get::<P, 2>(a.add(2 * x + sa))) };
        *o = ((p[0].wide() + p[1].wide() + q[0].wide() + q[1].wide() + (2 << (depth - 8))) >> (depth - 6)).min(255)
            as u8;
    }
}

#[inline(always)]
pub unsafe fn sao_edge<P: Px>(
    rec: *const P,
    sr: usize,
    org: *const P,
    so: usize,
    w: usize,
    h: usize,
    step: isize,
) -> Edge {
    let mut e = [[0i32; 2]; 5];
    for y in 0..h {
        for x in 0..w {
            // SAFETY: by the caller.
            let (v, a, b, o) = unsafe {
                let p = rec.add(y * sr + x);
                ((*p).wide(), (*p.offset(-step)).wide(), (*p.offset(step)).wide(), (*org.add(y * so + x)).wide())
            };
            let k = 2 + (v > a) as i16 - (v < a) as i16 + (v > b) as i16 - (v < b) as i16;
            let e = &mut e[k as usize & 7];
            e[0] += (o - v) as i32;
            e[1] += 1;
        }
    }
    let by = |i: usize| [e[0][i], e[1][i], e[3][i], e[4][i]];
    Edge { sum: by(0), count: by(1).map(|n| n as u32) }
}

#[inline(always)]
pub unsafe fn sao_band<P: Px>(
    rec: *const P,
    sr: usize,
    org: *const P,
    so: usize,
    w: usize,
    h: usize,
    depth: u32,
) -> Band {
    // (number and sum in one: the sum is within 2^24. Four tables in turn, as neighbours are mostly of
    // the same band and each addition would wait for the one before it)
    let mut all = [[0i64; 32]; 4];
    for y in 0..h {
        for x in 0..w {
            // SAFETY: by the caller.
            let (v, o) = unsafe { ((*rec.add(y * sr + x)).wide(), (*org.add(y * so + x)).wide()) };
            all[x & 3][(v >> (depth - 5)) as usize & 31] += (1 << 32) + (o - v) as i64;
        }
    }
    let all: [i64; 32] = std::array::from_fn(|i| all.iter().map(|t| t[i]).sum());
    let count = all.map(|v| ((v + (1 << 31)) >> 32) as u32);
    Band { sum: all.map(|v| v as i32), count }
}
