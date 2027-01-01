//! Scaled coefficients to residual samples (H.265 clause 8.6.4), added to the prediction.
use crate::pic::Pixel;

/// Values of the transform matrix by angle, in steps of 1/64 of a half turn.
const COS: [i32; 33] = [
    64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64, 61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18,
    13, 9, 4, 0,
];

/// `transMatrix`: 32 basis functions of 32 samples. That of size n uses every 32/n-th row.
pub static DCT: [[i16; 32]; 32] = {
    let mut m = [[0i16; 32]; 32];
    let mut k = 0;
    while k < 32 {
        let mut n = 0;
        while n < 32 {
            let a = k * (2 * n + 1) % 128;
            let a = if a > 64 { 128 - a } else { a };
            m[k][n] = if a > 32 { -COS[64 - a] } else { COS[a] } as i16;
            n += 1;
        }
        k += 1;
    }
    m
};

/// Coefficients of a block of up to 32x32, and room for as many between the two passes.
pub type Coeffs = [i16; 2048];

/// What to do with a block of coefficients.
#[derive(Clone, Copy, Debug)]
pub struct Residual {
    pub log2: u32,
    pub kind: Transform,
    /// No coefficient lies in a row or a column from this one on.
    pub reach: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    Dct,
    Dst,
    Skip,
    /// Lossless: the values are the residual.
    None,
}

/// One pass of the transform of `N` for the columns of `src` before `cols`, `L` at a time;
/// they are written as rows. `reach`: no coefficient in rows from this one on.
#[inline(always)]
fn pass<const N: usize, const L: usize>(src: &[i16], cols: usize, reach: usize, shift: u32, dst: &mut [i16]) {
    let round = 1 << (shift - 1);
    let (src, dst) = (&src[..N * N], &mut dst[..N * N]);
    for c in (0..cols).step_by(L) {
        let mut out = [[0i32; L]; N];
        // the transform of two: the first row and the one in the middle
        let first = &src[c..][..L];
        for i in 0..L {
            let a = first[i] as i32 * 64;
            (out[0][i], out[1][i]) = (a, a);
        }
        if reach > N / 2 {
            let middle = &src[N * N / 2 + c..][..L];
            for i in 0..L {
                let b = middle[i] as i32 * 64;
                out[0][i] += b;
                out[1][i] -= b;
            }
        }
        // each step doubles it with the odd rows in between
        let mut n = 2;
        while n < N {
            let unit = N / (2 * n);
            for k in 0..n {
                let mut odd = [0i32; L];
                for r in (unit..reach).step_by(2 * unit) {
                    let f = DCT[r * (32 / N)][k] as i32;
                    let x = &src[r * N + c..][..L];
                    for i in 0..L {
                        odd[i] += x[i] as i32 * f;
                    }
                }
                // out[k] is the even half; the mirrored one is not written yet
                for i in 0..L {
                    let e = out[k][i];
                    out[k][i] = e + odd[i];
                    out[2 * n - 1 - k][i] = e - odd[i];
                }
            }
            n *= 2;
        }
        let mut rows = [[0i16; L]; N];
        for r in 0..N {
            for i in 0..L {
                rows[r][i] = ((out[r][i] + round) >> shift).max(-32768).min(32767) as i16;
            }
        }
        // turn it round in squares
        for r in (0..N).step_by(L) {
            for l in 0..L {
                let to = &mut dst[(c + l) * N + r..][..L];
                for i in 0..L {
                    to[i] = rows[r + i][l];
                }
            }
        }
    }
}

/// Both passes for a block of `N`.
#[inline(always)]
fn dct<const N: usize, const L: usize>(c: &mut [i16], tmp: &mut [i16], reach: usize, shift: u32) {
    #[cfg(target_arch = "x86_64")]
    if N >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        unsafe {
            crate::x86::dct_pass::<N>(c, reach, reach, 7, tmp);
            crate::x86::dct_pass::<N>(tmp, N, reach, shift, c);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if N >= 8 {
        return crate::arm::transform::both::<N>(c, tmp, reach, 20 - shift);
    }
    pass::<N, L>(c, reach, reach, 7, tmp);
    pass::<N, L>(tmp, N, reach, shift, c);
}

const DST: [[i16; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];
const DCT_4: [[i16; 4]; 4] = [[64, 64, 64, 64], [83, 36, -36, -83], [64, -64, -64, 64], [36, -83, 83, -36]];

/// One pass for blocks of 4x4 with the basis functions `m`.
#[inline(always)]
fn four(src: &[i16; 16], m: &[[i16; 4]; 4], shift: u32) -> [i16; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        crate::x86::four(src, m, shift)
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::arm::transform::four(src, m, shift)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let mut out = [0i16; 16];
        for n in 0..4 {
            let mut sum = [1i32 << (shift - 1); 4];
            for k in 0..4 {
                for c in 0..4 {
                    sum[c] += m[k][n] as i32 * src[k * 4 + c] as i32;
                }
            }
            for c in 0..4 {
                out[c * 4 + n] = (sum[c] >> shift).max(-32768).min(32767) as i16;
            }
        }
        out
    }
}

/// Add rows of `n` residual samples to the prediction.
#[inline(always)]
fn add<P: Pixel, const L: usize>(dst: &mut [P], stride: usize, r: &[i16], n: usize, max: i16) {
    #[cfg(target_arch = "aarch64")]
    crate::arm::transform::add(dst, stride, r, n, max);
    #[cfg(target_arch = "x86_64")]
    if crate::x86::add(dst, stride, r, n, None) {
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for y in 0..n {
        let (d, r) = (&mut dst[y * stride..][..n], &r[y * n..][..n]);
        for (d, r) in d.chunks_exact_mut(L).zip(r.chunks_exact(L)) {
            for i in 0..L {
                d[i] = P::narrow(d[i].wide().saturating_add(r[i]).max(0).min(max));
            }
        }
    }
}

/// All residual samples of a block without another coefficient than the first.
#[inline(always)]
fn only_dc(c: i16, bit_depth: u32) -> i16 {
    let (v, shift) = ((c as i32 * 64 + 64) >> 7, 20 - bit_depth);
    ((v * 64 + (1 << (shift - 1))) >> shift) as i16
}

/// Transform the coefficients of a block (rows of `1 << log2`) to residual samples.
#[inline(always)]
pub fn transform(c: &mut Coeffs, r: Residual, bit_depth: u32) {
    let n = 1usize << r.log2;
    let shift = 20 - bit_depth;
    let (c, tmp) = c.split_at_mut(1024);
    match r.kind {
        Transform::None => {}
        Transform::Skip => {
            for v in c[..n * n].iter_mut() {
                *v = (((*v as i32) << (5 + r.log2)) + (1 << (shift - 1)) >> shift).clamp(-32768, 32767) as i16;
            }
        }
        Transform::Dct if r.reach == 1 => {
            let v = only_dc(c[0], bit_depth);
            c[..n * n].fill(v);
        }
        _ if n == 4 => {
            let m = if r.kind == Transform::Dst { &DST } else { &DCT_4 };
            let c = <&mut [i16; 16]>::try_from(&mut c[..16]).expect("16");
            *c = four(&four(c, m, 7), m, shift);
        }
        _ => match n {
            8 => dct::<8, 8>(c, tmp, r.reach, shift),
            16 => dct::<16, 8>(c, tmp, r.reach, shift),
            _ => dct::<32, 8>(c, tmp, r.reach, shift),
        },
    }
}

#[inline(always)]
fn add_any<P: Pixel>(dst: &mut [P], stride: usize, r: &[i16], n: usize, bit_depth: u32) {
    let max = ((1 << bit_depth) - 1) as i16;
    if n == 4 {
        add::<P, 4>(dst, stride, r, n, max)
    } else {
        add::<P, 8>(dst, stride, r, n, max)
    }
}

/// Transform the coefficients of a block and add them. They are residual samples then.
#[inline(always)]
pub fn add_residual<P: Pixel>(dst: &mut [P], stride: usize, c: &mut Coeffs, r: Residual, bit_depth: u32) {
    #[cfg(target_arch = "x86_64")]
    if r.kind == Transform::Dct && r.reach == 1 {
        let v = only_dc(c[0], bit_depth);
        if crate::x86::add(dst, stride, &[], 1 << r.log2, Some(v)) {
            return;
        }
    }
    transform(c, r, bit_depth);
    add_any(dst, stride, c, 1 << r.log2, bit_depth);
}

/// What the range extensions do to residual samples.
#[derive(Clone, Copy, Default)]
pub struct Changes<'a> {
    /// Turned by half a turn (4x4 without a transform).
    pub rotate: bool,
    /// Every sample is the difference to the one before it, across or (`true`) down.
    pub differences: Option<bool>,
    /// A part of the residual of luma is added: its samples, eighths, and its bit depth.
    pub luma: Option<(&'a [i16], i32, u32)>,
}

/// [`add_residual`] with the tools of the range extensions.
pub fn add_changed<P: Pixel>(dst: &mut [P], stride: usize, c: &mut Coeffs, r: Residual, bit_depth: u32, by: Changes) {
    let n = 1usize << r.log2;
    if by.rotate {
        c[..n * n].reverse();
    }
    transform(c, r, bit_depth);
    let c = &mut c[..n * n];
    if let Some(down) = by.differences {
        let (from, back) = if down { (0, n) } else { (1, 1) };
        for y in down as usize..n {
            for x in from..n {
                let at = y * n + x;
                c[at] = c[at].saturating_add(c[at - back]);
            }
        }
    }
    if let Some((luma, scale, depth)) = by.luma {
        for (c, l) in c.iter_mut().zip(luma) {
            let v = *c as i32 + ((scale * (((*l as i32) << bit_depth) >> depth)) >> 3);
            *c = v.clamp(-32768, 32767) as i16;
        }
    }
    add_any(dst, stride, c, n, bit_depth);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix() {
        assert_eq!(DCT[0], [64; 32]);
        assert_eq!(DCT[1][..8], [90, 90, 88, 85, 82, 78, 73, 67]);
        assert_eq!(DCT[8][..8], [83, 36, -36, -83, -83, -36, 36, 83]);
        assert_eq!(DCT[16][..4], [64, -64, -64, 64]);
        assert_eq!(DCT[31][..4], [4, -13, 22, -31]);
    }

    /// The formula of the standard, without any shortcut.
    fn plain(c: &[i16], n: usize, bit_depth: u32) -> Vec<i32> {
        let m = |k: usize, i: usize| DCT[k * 32 / n][i] as i32;
        let mut t = vec![0; n * n];
        for x in 0..n {
            for y in 0..n {
                let s: i32 = (0..n).map(|k| m(k, y) * c[k * n + x] as i32).sum();
                t[y * n + x] = ((s + 64) >> 7).clamp(-32768, 32767);
            }
        }
        let shift = 20 - bit_depth;
        let mut out = vec![0; n * n];
        for y in 0..n {
            for x in 0..n {
                let s: i32 = (0..n).map(|k| m(k, x) * t[y * n + k]).sum();
                out[y * n + x] = (s + (1 << (shift - 1))) >> shift;
            }
        }
        out
    }

    #[test]
    fn transforms_are_those_of_the_standard() {
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..400 {
            let log2 = 2 + round % 4;
            let n = 1usize << log2;
            let reach = 1 + random() as usize % n;
            let mut c = [0i16; 2048];
            for y in 0..reach {
                for x in 0..reach {
                    let big = random() % 7 == 0;
                    c[y * n + x] = (random() as i16) >> if big { 0 } else { 6 };
                }
            }
            fn check<P: Pixel>(c: &[i16; 2048], n: usize, reach: usize, depth: u32) {
                let half = 1 << (depth - 1);
                let want: Vec<i32> = plain(c, n, depth).iter().map(|r| (half + r).clamp(0, (1 << depth) - 1)).collect();
                let mut d = vec![P::new(half); n * n];
                let r = Residual { log2: n.ilog2(), kind: Transform::Dct, reach };
                P::add_residual(&mut d, n, &mut c.clone(), r, depth);
                let got: Vec<i32> = d.iter().map(|v| v.get()).collect();
                assert_eq!(got, want, "{n}x{n}, reach {reach}, {depth} bits");
            }
            check::<u8>(&c, n, reach, 8);
            check::<u16>(&c, n, reach, 10);
            check::<u16>(&c, n, reach, 12);
        }
    }
}
