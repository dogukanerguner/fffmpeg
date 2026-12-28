//! `xbr` and `super2xsai`: enlarge pixel art along its edges.
//!
//! `xbr` follows the description of the algorithm by its author Hyllian (edge detection with
//! weighted distances, two levels of slopes); `super2xsai` was measured: for pictures of few
//! colours each output pixel was matched against mixes of the pixels around it, and the rules
//! are the equalities that decide between them. The blends of both are the reference's, and
//! so are the places where a pixel is copied instead of blended.
use crate::common::*;
use crate::hqx::{enlarged, enlarged_frame, pixels};
use fffmpeg_core::{Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};
use rayon::prelude::*;

type Px = [u8; 4];

// ---------------------------------------------------------------------------------------
// xbr
// ---------------------------------------------------------------------------------------

struct Xbr {
    n: usize,
}

fn yuv(p: Px) -> [i32; 3] {
    let [b, g, r, _] = p.map(i32::from);
    [(299 * r + 587 * g + 114 * b) / 1000, (500 * b - 169 * r - 331 * g) / 1000, (500 * r - 419 * g - 81 * b) / 1000]
}

/// `s` eighths of `b` over `a`.
fn blend(a: Px, b: Px, s: i32) -> Px {
    let one = |i: usize| match s {
        4 => (a[i] >> 1) + (b[i] >> 1),
        8 => b[i],
        _ => (a[i] as i32 + (((b[i] as i32 - a[i] as i32) * s) >> 3)) as u8,
    };
    [one(0), one(1), one(2), if s == 8 { b[3] } else { 0 }]
}

/// What happens to the output pixels at the corner between F and H: positions counted from
/// the opposite corner, with eighths of the new colour or (`Err`) the position to copy.
type Steps = &'static [((usize, usize), std::result::Result<i32, (usize, usize)>)];

/// For each size: only the corner, the diagonal, a flat slope, a steep one, and both.
const STEPS: [[Steps; 5]; 3] = [
    [
        &[((1, 1), Ok(4))],
        &[((1, 1), Ok(4))],
        &[((1, 1), Ok(6)), ((0, 1), Ok(2))],
        &[((1, 1), Ok(6)), ((1, 0), Ok(2))],
        &[((1, 1), Ok(7)), ((0, 1), Ok(2)), ((1, 0), Err((0, 1)))],
    ],
    [
        &[((2, 2), Ok(4))],
        &[((2, 2), Ok(7)), ((1, 2), Ok(1)), ((2, 1), Ok(1))],
        &[((1, 2), Ok(6)), ((2, 1), Ok(2)), ((0, 2), Ok(2)), ((2, 2), Ok(8))],
        &[((2, 1), Ok(6)), ((1, 2), Ok(2)), ((2, 0), Ok(2)), ((2, 2), Ok(8))],
        &[((1, 2), Ok(6)), ((2, 1), Err((1, 2))), ((0, 2), Ok(2)), ((2, 0), Err((0, 2))), ((2, 2), Ok(8))],
    ],
    [
        &[((3, 3), Ok(4))],
        &[((3, 3), Ok(8)), ((2, 3), Ok(4)), ((3, 2), Ok(4))],
        &[((3, 3), Ok(8)), ((2, 3), Ok(8)), ((2, 2), Ok(2)), ((0, 3), Ok(2)), ((3, 2), Ok(6)), ((1, 3), Ok(6))],
        &[((3, 3), Ok(8)), ((3, 2), Ok(8)), ((2, 2), Ok(2)), ((3, 0), Ok(2)), ((2, 3), Ok(6)), ((3, 1), Ok(6))],
        &[
            ((1, 3), Ok(6)),
            ((3, 1), Err((1, 3))),
            ((0, 3), Ok(2)),
            ((3, 0), Err((0, 3))),
            ((2, 2), Err((0, 3))),
            ((3, 3), Ok(8)),
            ((2, 3), Ok(8)),
            ((3, 2), Ok(8)),
        ],
    ],
];

/// Offsets of E F H I B D C G F4 I4 H5 I5 for the lower right corner.
const NEAR: [(i32, i32); 12] =
    [(0, 0), (1, 0), (0, 1), (1, 1), (0, -1), (-1, 0), (1, -1), (-1, 1), (2, 0), (2, 1), (0, 2), (1, 2)];

/// The case of [`STEPS`] for one corner, or `None` without an edge.
fn slope(n: usize, px: &[Px; 12], c: &[[i32; 3]; 12]) -> Option<usize> {
    const E: usize = 0;
    const F: usize = 1;
    const H: usize = 2;
    const I: usize = 3;
    const B: usize = 4;
    const D: usize = 5;
    const C: usize = 6;
    const G: usize = 7;
    const F4: usize = 8;
    const I4: usize = 9;
    const H5: usize = 10;
    const I5: usize = 11;
    let same = |a: usize, b: usize| px[a][..3] == px[b][..3];
    if same(E, F) || same(E, H) {
        return None;
    }
    let d = |a: usize, b: usize| -> i32 { (0..3).map(|i| (c[a][i] - c[b][i]).abs()).sum() };
    let along = d(E, C) + d(E, G) + d(I, F4) + d(I, H5) + 4 * d(H, F);
    let across = d(H, D) + d(H, I5) + d(F, I4) + d(F, B) + 4 * d(E, I);
    if along > across {
        return None;
    }
    let far = |a: usize, b: usize| d(a, b) >= 155;
    let clear = if n == 3 {
        far(F, B) && far(F, C)
            || far(H, D) && far(H, G)
            || !far(E, I) && (far(F, F4) && far(F, I4) || far(H, H5) && far(H, I5))
    } else {
        far(F, B) && far(H, D) || !far(E, I) && far(F, I4) && far(H, I5)
    };
    if along == across || !(clear || !far(E, G) || !far(E, C)) {
        return Some(0);
    }
    let (g, h) = (d(F, G), d(H, C));
    let flat = 2 * g <= h && !same(E, G) && !same(D, G);
    let steep = g >= 2 * h && !same(E, C) && !same(B, C);
    Some(1 + flat as usize + 2 * steep as usize)
}

impl VideoFilter for Xbr {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(vec![PixelFormat::Bgr0])
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        enlarged(input, self.n)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (n, w, h) = (self.n, frame.width, frame.height);
        let src = pixels(&frame);
        let colours: Vec<[i32; 3]> = src.par_iter().map(|p| yuv(*p)).collect();
        let mut dst = enlarged_frame(&frame, n);
        let stride = dst.planes[0].stride;
        dst.planes[0].data.par_chunks_mut(stride * n).take(h).enumerate().for_each(|(y, rows)| {
            for x in 0..w {
                let place = |(dx, dy): (i32, i32)| {
                    let c = (x as i64 + dx as i64).clamp(0, w as i64 - 1) as usize;
                    let r = (y as i64 + dy as i64).clamp(0, h as i64 - 1) as usize;
                    r * w + c
                };
                let centre = src[y * w + x];
                let mut to = [centre; 16];
                // lower right, upper right, upper left, lower left
                for turn in 0..4 {
                    let at: [usize; 12] =
                        std::array::from_fn(|i| place((0..turn).fold(NEAR[i], |(dx, dy), _| (dy, -dx))));
                    let (px, c) = (at.map(|i| src[i]), at.map(|i| colours[i]));
                    let Some(case) = slope(n, &px, &c) else { continue };
                    let d = |a: usize| -> i32 { (0..3).map(|i| (c[0][i] - c[a][i]).abs()).sum() };
                    let new = if d(1) <= d(2) { px[1] } else { px[2] };
                    let index = |p: (usize, usize)| {
                        let (x, y) = (0..turn).fold(p, |(x, y), _| (y, n - 1 - x));
                        y * n + x
                    };
                    for (p, how) in STEPS[n - 2][case] {
                        to[index(*p)] = match how {
                            Ok(s) => blend(to[index(*p)], new, *s),
                            Err(q) => to[index(*q)],
                        };
                    }
                }
                for (row, line) in rows.chunks_mut(stride).zip(to.chunks(n)) {
                    row[x * n * 4..][..n * 4].as_chunks_mut::<4>().0.copy_from_slice(line);
                }
            }
        });
        out.push(dst);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// super2xsai
// ---------------------------------------------------------------------------------------

struct Super2xSai;

/// The four pixels for `F`. The square around it, `f` being F, is
/// ```text
/// A B C D
/// E F G H
/// I J K L
/// M N O P
/// ```
fn four<T: Copy + PartialEq>(s: &[T; 16], half: impl Fn(T, T) -> T, most: impl Fn(T, T) -> T) -> [T; 4] {
    let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = *s;
    let (down, up) = (f == k, g == j);
    let right = if down && up {
        // the colour that is rarer around the crossing lies in front
        let vote = |x: T, y: T| (x == g && y == g) as i32 - (x == f && y == f) as i32;
        let v = vote(b, i) + vote(c, h) + vote(e, n) + vote(l, o);
        let v = if f == g { 0 } else { v };
        [if v > 0 {
            f
        } else if v < 0 {
            g
        } else {
            half(f, g)
        }; 2]
    } else if down {
        [f; 2]
    } else if up {
        [g; 2]
    } else {
        let edge = |f: T, g: T, j: T, k: T, a: T, b: T, c: T, d: T| {
            if g == k && b == g && c != f && a != b {
                most(g, f)
            } else if f == j && c == f && b != g && d != c {
                most(f, g)
            } else {
                half(f, g)
            }
        };
        [edge(f, g, j, k, a, b, c, d), edge(j, k, f, g, m, n, o, p)]
    };
    let left = |f: T, g: T, j: T, k: T, a: T, c: T, e: T, i: T| {
        if e == j && e == k && f != i && a != e || g == j && g == i && c != g && f != k {
            half(f, j)
        } else {
            f
        }
    };
    [left(f, g, j, k, a, c, e, i), right[0], left(j, k, f, g, m, o, i, e), right[1]]
}

impl VideoFilter for Super2xSai {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        use PixelFormat::*;
        Some(vec![Rgb24, Bgr24, Rgba, Bgra, Argb, Abgr])
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        enlarged(input, 2)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (w, h) = (frame.width, frame.height);
        let mut dst = enlarged_frame(&frame, 2);
        let (bpp, stride) = (frame.format.plane_row_bytes(0, 1), dst.planes[0].stride);
        let src = &frame.planes[0];
        let pixel = |x: i64, y: i64| -> Px {
            let (x, y) = (x.clamp(0, w as i64 - 1) as usize, y.clamp(0, h as i64 - 1) as usize);
            let s = &src.data[y * src.stride + x * bpp..][..bpp];
            [s[0], s[1], s[2], if bpp == 4 { s[3] } else { 0 }]
        };
        let half = |a: Px, b: Px| -> Px { std::array::from_fn(|i| ((a[i] as u16 + b[i] as u16) >> 1) as u8) };
        let most = |a: Px, b: Px| -> Px { std::array::from_fn(|i| ((3 * a[i] as u16 + b[i] as u16) >> 2) as u8) };
        dst.planes[0].data.par_chunks_mut(stride * 2).take(h).enumerate().for_each(|(y, rows)| {
            let (above, below) = rows.split_at_mut(stride);
            for x in 0..w {
                let s = std::array::from_fn(|i| pixel(x as i64 + i as i64 % 4 - 1, y as i64 + i as i64 / 4 - 1));
                let [a, b, c, d] = four(&s, half, most);
                for (row, [l, r]) in [(&mut *above, [a, b]), (&mut *below, [c, d])] {
                    let to = &mut row[2 * x * bpp..][..2 * bpp];
                    to[..bpp].copy_from_slice(&l[..bpp]);
                    to[bpp..].copy_from_slice(&r[..bpp]);
                }
            }
        });
        out.push(dst);
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    add(reg, "xbr", "Scale the input using xBR algorithm.", &["n"], |o: &Options| -> Result<Box<dyn Filter>> {
        check_known("xbr", o, &["n"])?;
        Ok(wrap(Xbr { n: opt_i64_range(o, &["n"], 3, 2, 4)? as usize }))
    });
    add(reg, "super2xsai", "Scale the input by 2x using the Super2xSaI pixel art algorithm.", &[], |o| {
        check_known("super2xsai", o, &[])?;
        Ok(wrap(Super2xSai))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn crossings_go_to_the_rarer_colour() {
        let pic = |s: &str| -> [char; 16] { s.chars().collect::<Vec<_>>().try_into().unwrap() };
        let four = |s: &str| four(&pic(s), |a, b| if a == b { a } else { '+' }, |a, _| a.to_ascii_uppercase());
        assert_eq!(four("bbbbbabbbbabbbbb"), ['a', 'a', 'b', 'a']);
        assert_eq!(four("aaaaaaaaaaaaaaaa"), ['a'; 4]);
        assert_eq!(four("aabbaabbaabbaabb"), ['a', '+', 'a', '+']);
    }

    #[test]
    fn flat_pictures_and_tiny_ones() {
        let (x, s) = (PixelFormat::Bgr0, PixelFormat::Bgra);
        for (name, args, n, fmt) in
            [("xbr", "2", 2, x), ("xbr", "", 3, x), ("xbr", "n=4", 4, x), ("super2xsai", "", 2, s)]
        {
            let f = solid(fmt, 3, 2, &[10, 20, 30, 40]);
            let got = run_ok(name, args, vec![f]);
            assert_eq!((got[0].width, got[0].height), (3 * n, 2 * n), "{name}");
            assert!(got[0].planes[0].data.chunks(4).all(|p| p == [10, 20, 30, 40]), "{name}");
            assert_eq!(run_ok(name, args, clip(fmt, 1, 1, 1)).len(), 1);
        }
        assert!(run("xbr", "n=5", clip(PixelFormat::Bgr0, 4, 4, 1)).is_err());
        assert!(run("super2xsai", "2", clip(PixelFormat::Bgra, 4, 4, 1)).is_err());
    }
}
