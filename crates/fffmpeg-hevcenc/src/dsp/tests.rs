//! The kernels against [`scalar`], and that against the definitions.
use super::*;

/// Widths and heights of prediction blocks, and those of chroma.
const SIZES: [(usize, usize); 30] = [
    (4, 4),
    (8, 4),
    (4, 8),
    (8, 8),
    (16, 4),
    (4, 16),
    (12, 16),
    (16, 12),
    (16, 8),
    (8, 16),
    (16, 16),
    (24, 32),
    (32, 24),
    (8, 32),
    (32, 8),
    (16, 32),
    (32, 16),
    (32, 32),
    (48, 64),
    (64, 48),
    (16, 64),
    (64, 16),
    (64, 32),
    (32, 64),
    (64, 64),
    (2, 4),
    (4, 2),
    (6, 8),
    (8, 6),
    (2, 8),
];

pub struct Random(pub u32);
impl Random {
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
    pub fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
    /// Samples: of any value, only the ends of the range, near a value, or all the same.
    fn samples<P: Px>(&mut self, n: usize, depth: u32, kind: usize) -> Vec<P> {
        let max = (1 << depth) - 1;
        let base = self.next() as i32 & max;
        (0..n)
            .map(|_| {
                let r = self.next() as i32;
                P::new(match kind {
                    0 => r & max,
                    1 => (r & 1) * max,
                    2 => (base + r % 17 - 8).clamp(0, max),
                    _ => base,
                })
            })
            .collect()
    }
    fn words(&mut self, n: usize, kind: usize) -> Vec<i16> {
        (0..n)
            .map(|_| {
                let r = self.next() as i16;
                match kind {
                    0 => r,
                    1 => [-32768, 32767][r as usize & 1],
                    2 => r >> 7,
                    _ => r >> 12,
                }
            })
            .collect()
    }
}

/// Runs `f` with many pairs of blocks, in the middle of larger ones.
fn pairs<P: Px>(depth: u32, mut f: impl FnMut(&[P], &[P], usize, usize, &mut Random)) {
    let mut r = Random(depth);
    for round in 0..8 {
        for (w, h) in SIZES {
            let (a, b) = (r.samples::<P>(S * 90, depth, round % 4), r.samples::<P>(S * 90, depth, (round / 2 + 1) % 4));
            f(&a, &b, w, h, &mut r);
        }
    }
}
const S: usize = 110;
/// The first sample of the blocks: 9 rows and samples in, and not aligned.
const AT: usize = 9 * S + 9;

#[test]
fn differences_are_as_defined() {
    fn run<P: Px>(depth: u32) {
        pairs::<P>(depth, |a, b, w, h, r| {
            let (p, q) = (a[AT..].as_ptr(), b[AT + 1..].as_ptr());
            let d = |f: &dyn Fn(i64) -> i64| -> i64 {
                let at = (0..h).flat_map(|y| (0..w).map(move |x| AT + y * S + x));
                at.map(|i| f(a[i].get() as i64 - b[i + 1].get() as i64)).sum()
            };
            // SAFETY: the blocks are inside the buffers.
            unsafe {
                assert_eq!(sad(p, S, q, S, w, h) as i64, d(&i64::abs), "sad {w}x{h}");
                assert_eq!(sse(p, S, q, S, w, h) as i64, d(&|v| v * v), "sse {w}x{h}");
                let four = [0, 1, S, 3 * S + 5].map(|o| q.add(o));
                assert_eq!(sad_x4(p, S, four, S, w, h), four.map(|q| scalar::sad(p, S, q, S, w, h)), "x4 {w}x{h}");
                let (two, s) = ([q, q.add(r.below(20))], [S, S]);
                assert_eq!(sad_mean(p, S, two, s, w, h), scalar::sad_mean(p, S, two, s, w, h), "mean {w}x{h}");
                assert_eq!(satd(p, S, q, S, w, h), scalar::satd(p, S, q, S, w, h), "satd {w}x{h}");
                assert_eq!(moments(p, S, w, h), scalar::moments(p, S, w, h), "moments {w}x{h}");
                if w % 8 == 0 && h % 8 == 0 {
                    assert_eq!(texture(p, S, w, h), scalar::texture(p, S, w, h), "texture {w}x{h}");
                    assert_eq!(psy(p, S, q, S, w, h), scalar::psy(p, S, q, S, w, h), "psy {w}x{h}");
                }
            }
        });
    }
    run::<u8>(8);
    run::<u16>(10);
    run::<u16>(12);
}

#[test]
fn samples_are_as_defined() {
    fn run<P: Px + PartialEq + std::fmt::Debug>(depth: u32) {
        pairs::<P>(depth, |a, b, w, h, r| {
            let (p, q) = (a[AT..].as_ptr(), b[AT..].as_ptr());
            let kind = r.below(4);
            let words = r.words(64 * 64, kind);
            let blank = || vec![P::default(); 70 * 64];
            // SAFETY: the blocks are inside the buffers.
            unsafe {
                let (mut x, mut y) = (vec![0i16; 70 * 64], vec![0i16; 70 * 64]);
                residual(p, S, q, S, x.as_mut_ptr(), 70, w, h);
                scalar::residual(p, S, q, S, y.as_mut_ptr(), 70, w, h);
                assert_eq!(x, y, "residual {w}x{h}");
                let (mut x, mut y) = (blank(), blank());
                add(p, S, words.as_ptr(), 64, x.as_mut_ptr(), 70, w, h, depth);
                scalar::add(p, S, words.as_ptr(), 64, y.as_mut_ptr(), 70, w, h, depth);
                assert_eq!(x, y, "add {w}x{h}");
                twice_less(p, S, q, S, x.as_mut_ptr(), 70, w, h, depth);
                scalar::twice_less(p, S, q, S, y.as_mut_ptr(), 70, w, h, depth);
                assert_eq!(x, y, "twice_less {w}x{h}");
                mean(p, S, q, S, x.as_mut_ptr(), 70, w, h);
                scalar::mean(p, S, q, S, y.as_mut_ptr(), 70, w, h);
                assert_eq!(x, y, "mean {w}x{h}");
                copy(p, S, x.as_mut_ptr(), 70, w, h);
                assert_eq!(sad(p, S, x.as_ptr(), 70, w, h), 0);
                let (mut x, mut y) = ([0u8; 50], [0u8; 50]);
                let n = w / 2 + r.below(18);
                halve(p, S, &mut x[..n], depth);
                scalar::halve(p, S, &mut y[..n], depth);
                assert_eq!(x, y, "halve {n}");
                for step in [1, S, S + 1, S - 1] {
                    let e = sao_edge(p, S, q, S, w, h, step as isize);
                    assert_eq!(e, scalar::sao_edge(p, S, q, S, w, h, step as isize), "edge {w}x{h}");
                }
                assert_eq!(sao_band(p, S, q, S, w, h, depth), scalar::sao_band(p, S, q, S, w, h, depth), "{w}x{h}");
            }
        });
    }
    run::<u8>(8);
    run::<u16>(10);
    run::<u16>(12);
}

/// The Hadamard transform by its definition: a constant difference has one coefficient, a pattern of a
/// basis function another one, and the sum of squares stays.
#[test]
fn hadamard_transforms() {
    let (flat, zero) = ([9u8; 64], [4u8; 64]);
    let checks: [u8; 64] = std::array::from_fn(|i| if (i ^ i / 8) & 1 == 0 { 9 } else { 4 });
    // SAFETY: 8x8 samples.
    unsafe {
        assert_eq!(satd(flat.as_ptr(), 8, zero.as_ptr(), 8, 8, 8), 64 * 5 / 4);
        assert_eq!(satd(flat.as_ptr(), 8, zero.as_ptr(), 8, 4, 4), 16 * 5 / 2);
        assert_eq!(texture(flat.as_ptr(), 8, 8, 8), 0);
        assert_eq!(texture(checks.as_ptr(), 8, 8, 8), 32 * 5 / 4);
        assert_eq!(psy(checks.as_ptr(), 8, flat.as_ptr(), 8, 8, 8), 32 * 5 / 4);
    }
}

#[test]
fn transforms() {
    use fffmpeg_hevc::kernels::DCT;
    let mut r = Random(5);
    for round in 0..300 {
        let (log2, depth) = (2 + round % 4, [8, 10, 12][round as usize % 3]);
        let n = 1usize << log2;
        let (max, kind) = ((1 << depth) - 1, round % 5);
        let limit = |v: i32| v.clamp(-max, max) as i16;
        let res: Vec<i16> = (0..40 * 32)
            .map(|i| match kind {
                0 => max as i16 * [-1, 1][r.below(2)],
                1 => max as i16,
                // the signs of a basis function, which makes the largest coefficients
                2 => {
                    (DCT[round as usize / 5 % 32][i % 40 % 32].signum() * max as i16)
                        * DCT[round as usize % 32][i / 40].signum()
                }
                3 => limit(r.next() as i32 % 40 - 20),
                _ => limit(r.next() as i32 % (2 * max + 1) - max),
            })
            .collect();
        let (mut a, mut b) = (vec![0; n * n], vec![0; n * n]);
        dct(&res, 40, &mut a, log2, depth);
        scalar::dct(&res, 40, &mut b, log2, depth);
        assert_eq!(a, b, "{n}, {depth} bits");
        // by the matrix: columns, then rows
        let m = |k: usize, i: usize| DCT[k * 32 / n][i] as i64;
        let (s1, s2) = (log2 + depth - 9, log2 + 6);
        let round = |v: i64, s: u32| if s == 0 { v } else { (v + (1 << (s - 1))) >> s };
        for k in 0..n {
            for j in 0..n {
                let row = |x: usize| round((0..n).map(|y| m(k, y) * res[y * 40 + x] as i64).sum(), s1);
                let v = round((0..n).map(|x| m(j, x) * row(x)).sum(), s2);
                assert_eq!(a[k * n + j] as i64, v, "{n}, row {k}, column {j}, {depth} bits");
            }
        }
        // there and back: the matrix is not quite orthogonal (the largest coefficients are limited in between)
        if kind < 3 || (kind == 4 && depth == 12) {
            continue;
        }
        let mut c: Coeffs = [0; 2048];
        c[..n * n].copy_from_slice(&a);
        undo(&mut c, Residual { log2, kind: Transform::Dct, reach: n }, depth);
        let error = |i: usize| (c[i] - res[i / n * 40 + i % n]) as f64;
        let rms = ((0..n * n).map(|i| error(i) * error(i)).sum::<f64>() / (n * n) as f64).sqrt();
        assert!(rms < 1.0 + 0.005 * max as f64, "{n}, {depth} bits: {rms}");
        if log2 == 2 {
            dst(&res, 40, &mut a, depth);
            scalar::dst(&res, 40, &mut b, depth);
            assert_eq!(a, b);
            c[..16].copy_from_slice(&a);
            undo(&mut c, Residual { log2, kind: Transform::Dst, reach: n }, depth);
            for (i, v) in c[..16].iter().enumerate() {
                assert!((v - res[i / 4 * 40 + i % 4]).abs() <= (2 + max / 100) as i16);
            }
        }
    }
}

#[test]
fn quantisation() {
    let mut r = Random(9);
    for round in 0..600 {
        let (log2, depth) = (2 + r.below(4) as u32, [8, 10, 12][r.below(3)]);
        let n = 1usize << (2 * log2);
        let qp = r.below(52 + 6 * (depth as usize - 8)) as i32;
        let c = r.words(n, round % 4);
        let (mut a, mut b) = (vec![0; n], vec![0; n]);
        let (scale, shift) = (QUANT_SCALE[qp as usize % 6], quant_shift(qp, log2, depth));
        let add = [171, 85, 256][round % 3] << (shift - 9);
        let count = quantise(&c, &mut a, scale, add, shift);
        assert_eq!(count, scalar::quantise(&c, &mut b, scale, add, shift));
        assert_eq!(a, b, "qp {qp}");
        assert_eq!(count as usize, a.iter().filter(|v| **v != 0).count());
        for (c, l) in c.iter().zip(&a) {
            let v = (((*c as i64).abs() * scale as i64 + add as i64) >> shift).min(32767);
            assert_eq!(*l as i64, if *c < 0 { -v } else { v });
        }
        for levels in [a, r.words(n, round / 4 % 4)] {
            let (mut x, mut d) = (vec![0; n], vec![0; n]);
            dequantise(&levels, &mut x, qp, log2, depth);
            let bd = depth as i64 + log2 as i64 - 5;
            let whole = |l: i16| ((l as i64 * 16 * LEVEL_SCALE[qp as usize % 6] as i64) << (qp / 6)) + (1 << (bd - 1));
            d.iter_mut().zip(&levels).for_each(|(d, l)| *d = (whole(*l) >> bd).clamp(-32768, 32767) as i16);
            assert_eq!(x, d, "qp {qp}, {log2}, {depth} bits");
            assert_eq!(sse_i16(&x, &levels), scalar::sse_i16(&x, &levels));
        }
    }
}

/// Costs of all modes at once are those of the predictions a decoder makes.
#[test]
fn intra_modes() {
    fn run<P: Px>(depth: u32) {
        let mut r = Random(depth + 1);
        for round in 0..60 {
            let log2 = 2 + round % 4;
            let n = 1usize << log2;
            let a = r.samples::<P>(S * 50, depth, (round / 4) as usize % 4);
            let e = r.samples::<P>(258, depth, (round / 3) as usize % 4);
            let mut plain = Edges { left: [0; 129], top: [0; 129] };
            for i in 0..=2 * n {
                plain.left[i] = e[i].get() as u16;
                plain.top[i] = e[if i == 0 { 0 } else { 128 + i }].get() as u16;
            }
            let copy = || Edges { left: plain.left, top: plain.top };
            let mut smooth = copy();
            smooth.smooth(log2, 0, true, depth);
            let (mut costs, modes) = ([0; 35], if round % 5 == 0 { r.next() as u64 } else { (1 << 35) - 1 });
            // SAFETY: the blocks are inside the buffers.
            unsafe { intra_costs(a[AT..].as_ptr(), S, &plain, &smooth, log2, modes, depth, &mut costs) };
            if depth <= 10 {
                use lanes::{angular_costs, plain::Plain};
                let (p, angular) = (a[AT..].as_ptr(), modes & !3);
                let mut by = [[0; 35]; 2];
                // SAFETY: as above.
                unsafe {
                    angular_costs::<Plain<1>, Plain<1>, P>(p, S, &plain, &smooth, log2, angular, depth, &mut by[0]);
                    angular_costs::<Plain<1>, Plain<2>, P>(p, S, &plain, &smooth, log2, angular, depth, &mut by[1]);
                }
                assert!(by[0][2..] == costs[2..] && by[1][2..] == costs[2..], "{n}, by lanes");
            }
            for m in 0..35u8 {
                let mut p = vec![P::default(); n * n];
                let mut e = copy();
                e.smooth(log2, m, true, depth);
                // SAFETY: as above.
                let cost = unsafe {
                    intra(p.as_mut_ptr(), n, &e, log2, m, n < 32, depth);
                    scalar::satd(a[AT..].as_ptr(), S, p.as_ptr(), n, n, n)
                };
                assert_eq!(costs[m as usize], if modes >> m & 1 != 0 { cost } else { 0 }, "{n}, mode {m}");
            }
        }
    }
    run::<u8>(8);
    run::<u16>(10);
    run::<u16>(12);
}

/// The ways to predict agree with the formulas of the standard.
#[test]
fn motion_compensation() {
    const LUMA: [[i32; 8]; 4] = [
        [0, 0, 0, 64, 0, 0, 0, 0],
        [-1, 4, -10, 58, 17, -5, 1, 0],
        [-1, 4, -11, 40, 40, -11, 4, -1],
        [0, 1, -5, 17, 58, -10, 4, -1],
    ];
    fn run<P: Px + PartialEq + std::fmt::Debug>(depth: u32) {
        pairs::<P>(depth, |a, b, w, h, r| {
            let part = (r.below(4), r.below(4));
            let at = |a: &[P], x: usize, y: usize| {
                let (fx, fy) = (LUMA[part.0], LUMA[part.1]);
                let row = |j: usize| -> i32 {
                    let s = |i: usize| a[AT + (y + j) * S + x + i - 3 * S - 3].get();
                    if part.0 == 0 {
                        s(3) << (14 - depth)
                    } else {
                        (0..8).map(|i| fx[i] * s(i)).sum::<i32>() >> (depth - 8)
                    }
                };
                if part.1 == 0 {
                    row(3)
                } else if part.0 == 0 {
                    (0..8).map(|j| fy[j] * a[AT + (y + j) * S + x - 3 * S].get()).sum::<i32>() >> (depth - 8)
                } else {
                    (0..8).map(|j| fy[j] * row(j)).sum::<i32>() >> 6
                }
            };
            let (mut one, mut two, mut both) = (vec![P::default(); 4096], vec![P::default(); 4096], NO_BLOCK);
            let mut joined = one.clone();
            // SAFETY: the blocks are inside the buffers, with what is read around them.
            unsafe {
                mc(a[AT..].as_ptr(), S, part, false, w, h, depth, one.as_mut_ptr(), 64);
                mc_block(a[AT..].as_ptr(), S, part, false, w, h, depth, &mut both);
                mc_with(b[AT..].as_ptr(), S, part, false, w, h, depth, &both, two.as_mut_ptr(), 64);
                join(&both, None, None, joined.as_mut_ptr(), 64, w, h, depth);
            }
            let max = (1 << depth) - 1;
            for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
                let (p, q, s) = (at(a, x, y), at(b, x, y), 14 - depth);
                assert_eq!(one[y * 64 + x].get(), ((p + (1 << s >> 1)) >> s).clamp(0, max), "{w}x{h} {part:?}");
                assert_eq!(two[y * 64 + x].get(), ((p + q + (1 << s)) >> (s + 1)).clamp(0, max), "{w}x{h} {part:?}");
                assert_eq!(joined[y * 64 + x], one[y * 64 + x]);
            }
        });
    }
    run::<u8>(8);
    run::<u16>(10);
}

/// The code of [`lanes`] with lanes that need no particular processor.
#[test]
fn lanes_as_scalar() {
    use lanes::plain::Plain;
    type One = Plain<1>;
    type Two = Plain<2>;
    fn run<P: Px>(depth: u32) {
        pairs::<P>(depth, |a, b, w, h, _| {
            let (p, q) = (a[AT..].as_ptr(), b[AT..].as_ptr());
            // SAFETY: the blocks are inside the buffers.
            unsafe {
                let satd = scalar::satd(p, S, q, S, w, h);
                assert_eq!(lanes::satd::<One, One, P>(p, S, q, S, w, h), satd, "{w}x{h}");
                assert_eq!(lanes::satd::<One, Two, P>(p, S, q, S, w, h), satd, "{w}x{h}");
                if P::EIGHT && w % 16 == 0 && h % 8 == 0 {
                    assert_eq!(lanes::satd8_bytes::<Two, P>(p, S, q, S, w, h), satd, "{w}x{h}");
                }
                for step in [1, S, S + 1, S - 1].map(|s| s as isize) {
                    let e = scalar::sao_edge(p, S, q, S, w, h, step);
                    assert_eq!(lanes::sao_edge::<One, P>(p, S, q, S, w, h, step), e);
                    assert_eq!(lanes::sao_edge::<Two, P>(p, S, q, S, w, h, step), e);
                }
                if w % 8 == 0 && h % 8 == 0 {
                    let (t, d) = (scalar::texture(p, S, w, h), scalar::psy(p, S, q, S, w, h));
                    assert_eq!(lanes::texture::<One, P>(p, S, w, h), t);
                    assert_eq!(lanes::psy::<One, P>(p, S, q, S, w, h), d);
                    if w % 16 == 0 {
                        assert_eq!(lanes::texture::<Two, P>(p, S, w, h), t);
                        assert_eq!(lanes::psy::<Two, P>(p, S, q, S, w, h), d);
                    }
                }
            }
        });
    }
    run::<u8>(8);
    run::<u16>(10);
    run::<u16>(12);
    let mut r = Random(3);
    let mut by_lanes = 0;
    for round in 0..400 {
        let depth = [8, 10, 12][round % 3];
        let max = (1 << depth) - 1;
        let range = [max, 30, 6][round / 3 % 3];
        let res: Vec<i16> = (0..40 * 32).map(|_| (r.next() as i32 % (2 * range + 1) - range) as i16).collect();
        let (mut a, mut b) = ([0; 1024], [0; 1024]);
        let (p, o) = (res.as_ptr(), a.as_mut_ptr());
        for log2 in 2..6u32 {
            scalar::dct(&res, 40, &mut b, log2, depth);
            // SAFETY: 32 rows of 40, and room for 1024.
            let done = unsafe {
                match log2 {
                    2 => {
                        let m = [[64; 4], [83, 36, -36, -83], [64, -64, -64, 64], [36, -83, 83, -36]];
                        lanes::small::<One>(p, 40, o, &m, depth);
                        true
                    }
                    3 => lanes::dct::<One, 8>(p, 40, o, log2, depth),
                    4 if round % 2 == 0 => lanes::dct::<One, 16>(p, 40, o, log2, depth),
                    4 => lanes::dct::<Two, 16>(p, 40, o, log2, depth),
                    _ if round % 2 == 0 => lanes::dct::<One, 32>(p, 40, o, log2, depth),
                    _ => lanes::dct::<Two, 32>(p, 40, o, log2, depth),
                }
            };
            by_lanes += done as u32;
            let n = 1usize << (2 * log2);
            assert!(!done || a[..n] == b[..n], "{log2}, {depth} bits, {range}");
        }
    }
    assert!(by_lanes > 600);
}

#[test]
fn half_samples() {
    let mut r = Random(77);
    for round in 0..60 {
        let (w, h) = ([16, 32, 64, 20, 8][round % 5], [64, 8, 33][round % 3]);
        let src: Vec<u8> = r.samples(120 * 80, 8, round % 4);
        let (mut a, mut b) = ([[0u8; 64 * 64]; 3], [[0u8; 64 * 64]; 3]);
        // SAFETY: the margins of the filters are there.
        unsafe {
            let p = src.as_ptr().add(8 * 120 + 16);
            halves(p, 120, w, h, 8, a.each_mut().map(|a| a.as_mut_ptr()), 64);
            for (part, b) in [(2, 0), (0, 2), (2, 2)].into_iter().zip(&mut b) {
                mc(p, 120, part, false, w, h, 8, b.as_mut_ptr(), 64);
            }
        }
        assert!(a == b, "{w}x{h}, round {round}");
    }
}

/// How long kernels take; `cargo test --release -- --ignored --nocapture times`.
#[test]
#[ignore]
fn times() {
    let mut r = Random(5);
    let src: Vec<u8> = r.samples(256 * 256, 8, 2);
    let other: Vec<u8> = r.samples(256 * 256, 8, 2);
    let mut out = [[0u8; 64 * 64]; 3];
    let (p, q) = (unsafe { src.as_ptr().add(16 * 256 + 16) }, unsafe { other.as_ptr().add(16 * 256 + 16) });
    let time = |what: &str, f: &mut dyn FnMut() -> u64| {
        let mut best = f64::MAX;
        let mut sum = 0u64;
        for _ in 0..30 {
            let t = std::time::Instant::now();
            for _ in 0..2000 {
                sum = sum.wrapping_add(std::hint::black_box(f()));
            }
            best = best.min(t.elapsed().as_nanos() as f64 / 2000.0);
        }
        println!("{what:28} {best:8.1} ns  ({})", sum & 1);
    };
    // SAFETY: inside, with margins.
    unsafe {
        let mut o = out.each_mut().map(|a| a.as_mut_ptr());
        time("halves 64x64, by three mc", &mut || {
            for (part, d) in [(2, 0), (0, 2), (2, 2)].into_iter().zip(o) {
                mc(p, 256, part, false, 64, 64, 8, d, 64);
            }
            0
        });
        time("halves 64x64", &mut || {
            halves(p, 256, 64, 64, 8, std::hint::black_box(o), 64);
            0
        });
        o.rotate_left(1);
        for (w, h) in [(8, 8), (16, 16), (32, 32), (64, 64)] {
            time(&format!("satd {w}x{h}"), &mut || satd(p, 256, q, 256, w, h) as u64);
            time(&format!("sad {w}x{h}"), &mut || sad(p, 256, q, 256, w, h) as u64);
            time(&format!("sad_x4 {w}x{h}"), &mut || {
                sad_x4(p, 256, [q, q.add(1), q.add(2), q.add(3)], 256, w, h).iter().sum::<u32>() as u64
            });
            time(&format!("mc 2D {w}x{h}"), &mut || {
                mc(p, 256, (1, 3), false, w, h, 8, o[0], 64);
                0
            });
        }
    }
}
