//! Less noise in the pictures that others are predicted from: each sample becomes a mean of itself and of
//! the samples that lie on its path in the pictures before and behind, as far as they are alike. What is new
//! in every picture cannot be predicted, so that it is paid for in the anchor and again in all that take it
//! from there. (The idea is that of JVET-O0549; the numbers are measured.)
use crate::dsp::{self, Px};
use crate::pic::{Plane, Planes};
use rayon::prelude::*;

/// Pictures on each side that are looked at.
pub const SIDE: i64 = 2;
/// Blocks that move together.
const N: usize = 16;
/// Samples of room that a source picture needs around it, where kernels read more than they use.
pub const ROOM: usize = 32;
/// Samples around a block that the filters between samples reach.
const MARGIN: i32 = 4;

/// A quarter of the size in each direction.
struct Tiny {
    data: Vec<u8>,
    w: usize,
    h: usize,
}

impl Tiny {
    fn new<P: Px>(p: &Plane<P>, depth: u32) -> Tiny {
        let (w, h) = (p.w / 4, p.h / 4);
        let mut data = vec![0u8; w * h];
        data.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, out)| {
            // SAFETY: inside, and nobody writes to a source picture.
            let rows: [&[P]; 4] = std::array::from_fn(|i| unsafe { p.row(0, y * 4 + i, w * 4) });
            quarter(rows, out, depth);
        });
        Tiny { data, w, h }
    }
}

fn quarter<P: Px>(rows: [&[P]; 4], out: &mut [u8], depth: u32) {
    #[inline(always)]
    fn any<P: Px>(rows: [&[P]; 4], out: &mut [u8], depth: u32) {
        let [a, b, c, d] = rows.map(|r| r.as_chunks::<4>().0);
        for ((((a, b), c), d), o) in a.iter().zip(b).zip(c).zip(d).zip(out) {
            let mut sum = 8;
            for i in 0..4 {
                sum += a[i].get() + b[i].get() + c[i].get() + d[i].get();
            }
            *o = (sum >> (4 + depth - 8)).min(255) as u8;
        }
    }
    dsp::wider!(any::<P>(rows: [&[P]; 4], out: &mut [u8], depth: u32))
}

/// A row as the mean of itself and of others with their weights, each sample by how much it differs: beyond
/// `1 / sqrt(scale)` it does not count.
#[inline(always)]
fn mix_any<P: Px>(from: &[P], others: &[[P; N * N]], r: usize, weights: &[f32], scale: f32, to: &mut [P]) {
    let w = from.len().min(N);
    // (whole rows, whatever their length, are faster; `all` is at least 1)
    let mut own = [0i32; N];
    own.iter_mut().zip(from).for_each(|(s, v)| *s = v.get());
    let (mut sum, mut all) = (own.map(|v| v as f32), [1f32; N]);
    for (b, weight) in others.iter().zip(weights).filter(|w| *w.1 > 0.0) {
        let b: &[P; N] = b[r * N..].first_chunk().expect("a row");
        for k in 0..N {
            let (v, d) = (b[k].get() as f32, (b[k].get() - own[k]) as f32);
            let q = (1.0 - d * d * scale).max(0.0);
            let m = weight * (q * q) * (q * q);
            sum[k] += m * v;
            all[k] += m;
        }
    }
    let mut out = [0i32; N];
    for k in 0..N {
        out[k] = (sum[k] / all[k] + 0.5) as i32;
    }
    to[..w].iter_mut().zip(out).for_each(|(t, v)| *t = P::new(v));
}

fn mix<P: Px>(from: &[P], others: &[[P; N * N]], r: usize, weights: &[f32], scale: f32, to: &mut [P]) {
    dsp::wider!(mix_any::<P>(
        from: &[P],
        others: &[[P; N * N]],
        r: usize,
        weights: &[f32],
        scale: f32,
        to: &mut [P],
    ))
}

type Mv = [i32; 2];

/// For each 32x32 samples where they come from, in whole samples.
fn coarse(cur: &Tiny, other: &Tiny) -> Vec<Mv> {
    const B: usize = 8;
    const REACH: i32 = 10;
    let (cols, rows) = (cur.w / B, cur.h / B);
    let row = |by: usize| -> Vec<Mv> {
        let mut out: Vec<Mv> = Vec::with_capacity(cols);
        for bx in 0..cols {
            let (x, y) = ((bx * B) as i32, (by * B) as i32);
            let at = &cur.data[y as usize * cur.w + x as usize..];
            let cost = |v: Mv| {
                let (rx, ry) = (x + v[0], y + v[1]);
                if rx < 0 || ry < 0 || rx as usize + B > cur.w || ry as usize + B > cur.h {
                    return u32::MAX;
                }
                let from = &other.data[ry as usize * cur.w + rx as usize..];
                // SAFETY: both blocks are inside.
                let sad = unsafe { dsp::sad(at.as_ptr(), cur.w, from.as_ptr(), cur.w, B, B) };
                sad + 2 * (v[0].abs() + v[1].abs()).min(8) as u32
            };
            let left = out.last().copied().unwrap_or([0; 2]);
            let mut best = (cost([0; 2]), [0; 2]);
            let c = cost(left);
            if c < best.0 {
                best = (c, left);
            }
            // (at a quarter of the size most noise is gone: what differs by less has been found)
            let reach = if best.0 < (B * B) as u32 { -1 } else { REACH };
            for dy in -reach..=reach {
                for dx in -reach..=reach {
                    let v = [left[0] + dx, left[1] + dy];
                    // (every other place further out; what is missed is found in full size)
                    if (dx | dy) & 1 != 0 && dx.abs().max(dy.abs()) > 3 {
                        continue;
                    }
                    let c = cost(v);
                    if c < best.0 {
                        best = (c, v);
                    }
                }
            }
            out.push(best.1);
        }
        out.iter().map(|v| v.map(|v| v * 4)).collect()
    };
    (0..rows).into_par_iter().flat_map_iter(row).collect()
}

/// Where the block at `x`, `y` comes from, in quarter samples, and its mean squared difference.
/// The block itself goes to `block`.
fn search<P: Px>(
    cur: &Plane<P>,
    other: &Plane<P>,
    (x, y): (usize, usize),
    starts: &[Mv],
    depth: u32,
    block: &mut [P; N * N],
) -> (Mv, f32) {
    let up = 1u32 << (depth - 8);
    let (w, h) = (N.min(cur.w - x), N.min(cur.h - y));
    let inside = |v: Mv| {
        let (rx, ry) = (x as i32 + v[0], y as i32 + v[1]);
        rx >= 0 && ry >= 0 && rx + w as i32 <= cur.w as i32 && ry + h as i32 <= cur.h as i32
    };
    let src = cur.at(x, y);
    // SAFETY (all): blocks inside the pictures.
    let whole = |v: Mv| {
        if !inside(v) {
            return u32::MAX;
        }
        unsafe { dsp::sad(src, cur.stride, other.beyond(x as i32 + v[0], y as i32 + v[1]), other.stride, w, h) }
    };
    let mut best = (u32::MAX, [0; 2]);
    for v in starts {
        let c = whole(*v);
        if c < best.0 {
            best = (c, *v);
        }
    }
    const AROUND: [Mv; 4] = [[-1, 0], [1, 0], [0, -1], [0, 1]];
    for step in [2, 1, 1, 1] {
        let from = best.1;
        for d in AROUND {
            let v = [from[0] + d[0] * step, from[1] + d[1] * step];
            let c = whole(v);
            if c < best.0 {
                best = (c, v);
            }
        }
        if best.1 == from && step == 1 {
            break;
        }
    }
    if best.0 == u32::MAX {
        return ([0; 2], f32::MAX);
    }
    let mut best = (best.0, best.1.map(|v| v * 4));
    let mut trial = [P::default(); N * N];
    fetch(other, (x, y), best.1, 2, (w, h), block, depth);
    // (differences that are next to nothing get no smaller in between)
    if w == N && h == N && best.0 > (N * N) as u32 * up / 2 {
        for step in [2, 1] {
            let from = best.1;
            for d in AROUND {
                let v = [from[0] + d[0] * step, from[1] + d[1] * step];
                if !fetch(other, (x, y), v, 2, (N, N), &mut trial, depth) {
                    continue;
                }
                let c = unsafe { dsp::sad(src, cur.stride, trial.as_ptr(), N, N, N) };
                if c < best.0 {
                    best = (c, v);
                    std::mem::swap(block, &mut trial);
                }
            }
        }
    }
    let sse = unsafe { dsp::sse(src, cur.stride, block.as_ptr(), N, w, h) };
    (best.1, sse as f32 / (w * h) as f32 / (up * up) as f32)
}

/// A block of a plane from a place in parts of samples: `bits` of the vector are behind the point. False if
/// there are not the samples for that.
fn fetch<P: Px>(
    p: &Plane<P>,
    (x, y): (usize, usize),
    v: Mv,
    bits: u32,
    (w, h): (usize, usize),
    out: &mut [P; N * N],
    depth: u32,
) -> bool {
    let part = v.map(|v| (v & ((1 << bits) - 1)) as usize);
    let (px, py) = (x as i32 + (v[0] >> bits), y as i32 + (v[1] >> bits));
    let margin = if part == [0; 2] { 0 } else { MARGIN };
    if px < margin || py < margin || px + w as i32 + margin > p.w as i32 || py + h as i32 + margin > p.h as i32 {
        return false;
    }
    let from = p.beyond(px, py);
    // SAFETY: inside the picture with all that filters need.
    unsafe {
        if part == [0; 2] {
            dsp::copy(from, p.stride, out.as_mut_ptr(), N, w, h);
        } else {
            dsp::mc(from, p.stride, (part[0], part[1]), bits == 3, w, h, depth, out.as_mut_ptr(), N);
        }
    }
    true
}

/// Gives a block that differs in brightness only the mean of the picture there, in whole steps. In a fade, or
/// where light changes, that is no noise, and areas without texture would take on the past's colour.
fn level<P: Px>(p: &Plane<P>, (x, y): (usize, usize), (w, h): (usize, usize), block: &mut [P; N * N], depth: u32) {
    let (mut sum, mut squares) = (0, 0i64);
    for (r, row) in block.chunks(N).enumerate().take(h) {
        // SAFETY: inside, and nobody writes to a source picture.
        let own = unsafe { p.row(x, y + r, w) };
        for (a, b) in own.iter().zip(row) {
            let d = a.get() - b.get();
            (sum, squares) = (sum + d, squares + (d * d) as i64);
        }
    }
    let n = (w * h) as i32;
    let shift = (sum.abs() * 2 + n - 1) / (2 * n) * sum.signum();
    // (nearly all of the difference is that of the means: what has texture or noise may be off by a little)
    let all = sum as i64 * sum as i64;
    if shift != 0 && (squares * n as i64 - all) * 4 <= all {
        block.iter_mut().for_each(|v| *v = P::new((v.get() + shift).clamp(0, (1 << depth) - 1)));
    }
}

/// How much noise there is: the mean squared difference of blocks to where they come from, as it is in the
/// calmer ones of a few of them.
fn noise<P: Px>(cur: &Planes<P>, others: &[(i64, &Planes<P>)], coarse: &[Vec<Mv>], tiny: &Tiny, depth: u32) -> f32 {
    const EVERY: usize = 5;
    let luma = &cur.planes[0];
    let Some(i) = (0..others.len()).min_by_key(|i| others[*i].0.abs()) else { return 0.0 };
    let rows: Vec<usize> = (EVERY / 2 * N..(luma.h + 1).saturating_sub(N)).step_by(EVERY * N).collect();
    let of = |y: usize| {
        let mut block = [P::default(); N * N];
        let xs = (y / N % 3 * N..(luma.w + 1).saturating_sub(N)).step_by(EVERY * N);
        xs.map(|x| {
            let c = coarse[i].get(y / 32 * (tiny.w / 8) + (x / 32).min((tiny.w / 8).max(1) - 1)).copied();
            search(luma, &others[i].1.planes[0], (x, y), &[[0; 2], c.unwrap_or_default()], depth, &mut block).1
        })
        .filter(|e| *e < f32::MAX)
        .collect::<Vec<f32>>()
    };
    let mut errors: Vec<f32> = rows.into_par_iter().flat_map_iter(of).collect();
    if errors.is_empty() {
        return 0.0;
    }
    let n = errors.len();
    let mut at = |i: usize| *errors.select_nth_unstable_by(i, |a, b| a.total_cmp(b)).1;
    let (calm, busy) = (at(n / 4), at(n * 3 / 4));
    // (what moves in ways that are not found, like water, differs here and there, noise everywhere: the more
    // there is, the less the rest of the picture adds to it)
    let least = (0.28 + 0.015 * calm).min(0.55);
    calm * ((calm / busy.max(1e-3) - least) * 12.0).clamp(0.0, 1.0)
}

/// Squared differences of noise that does not matter, and that is part of what is seen.
const NOISE: [f32; 2] = [1.5, 4.0];

/// From 0 to 1: none that matters, and so much that it is part of what is seen. It should stay then.
fn noisy(noise: f32) -> f32 {
    ((noise - NOISE[0]) / (NOISE[1] - NOISE[0])).clamp(0.0, 1.0)
}

/// The picture `cur` with less noise. `others`: pictures near it with their distance; `qp`: what it is going
/// to be coded with; `strength`: about 1.
pub fn steady<P: Px>(
    cur: &Planes<P>,
    others: &[(i64, &Planes<P>)],
    qp: f32,
    strength: f32,
    depth: u32,
) -> (Planes<P>, f32) {
    let luma = &cur.planes[0];
    let count = cur.planes.len();
    let sub = if count > 1 { ((luma.w / cur.planes[1].w).ilog2(), (luma.h / cur.planes[1].h).ilog2()) } else { (0, 0) };
    let out = Planes::new(luma.w, luma.h, count, sub, ROOM);
    let tiny = Tiny::new(luma, depth);
    let coarse: Vec<Vec<Mv>> = others.iter().map(|o| coarse(&tiny, &Tiny::new(&o.1.planes[0], depth))).collect();
    let cols = luma.w.div_ceil(N);
    let noisy = noisy(noise(cur, others, &coarse, &tiny, depth));
    let strength = strength * (1.0 - noisy);
    // differences above this are structure, not noise
    let sigma = [0.75 * (qp - 10.0).clamp(0.0, 30.0), 7.5];
    let up = (1u32 << (depth - 8)) as f32;
    (0..luma.h.div_ceil(N)).into_par_iter().for_each(|by| {
        let mut left = vec![[0i32; 2]; others.len()];
        let mut blocks = vec![[P::default(); N * N]; others.len()];
        for bx in 0..cols {
            let (x, y) = (bx * N, by * N);
            let mut found = Vec::with_capacity(others.len());
            for (i, (distance, o)) in others.iter().enumerate() {
                let c = coarse[i].get(y / 32 * (tiny.w / 8) + (x / 32).min((tiny.w / 8).max(1) - 1)).copied();
                let starts = [[0; 2], c.unwrap_or_default(), left[i].map(|v| v >> 2)];
                let (v, error) = search(luma, &o.planes[0], (x, y), &starts, depth, &mut blocks[i]);
                left[i] = v;
                found.push((*distance, v, error));
            }
            let least = found.iter().map(|f| f.2).fold(f32::MAX, f32::min);
            for (c, p) in cur.planes.iter().enumerate() {
                let (sx, sy) = if c == 0 { (0, 0) } else { sub };
                let (x, y) = (x >> sx, y >> sy);
                let (w, h) = ((N >> sx).min(p.w - x), (N >> sy).min(p.h - y));
                let s = sigma[(c > 0) as usize] * up;
                let mut weights = [0f32; 2 * SIDE as usize];
                for (i, (distance, v, error)) in found.iter().enumerate() {
                    if *error == f32::MAX {
                        continue;
                    }
                    let near = if distance.abs() == 1 { 1.0 } else { 0.8 };
                    // (a path that fits much worse than another is a wrong one)
                    let fits = ((least + 4.0) / (error + 4.0)).min(150.0 / error.max(1.0)).min(1.0);
                    let weight = strength * if c == 0 { 0.4 } else { 0.55 } * near * fits;
                    // (chroma has vectors in eighths)
                    let eighths = [v[0] << (1 - sx), v[1] << (1 - sy)];
                    let from = &others[i].1.planes[c];
                    if c == 0 || fetch(from, (x, y), eighths, 3, (w, h), &mut blocks[i], depth) {
                        weights[i] = weight;
                        level(p, (x, y), (w, h), &mut blocks[i], depth);
                    }
                }
                // ((1 - x / 4)^4 stands for e^-x)
                let scale = 1.0 / (8.0 * s * s).max(1e-3);
                for r in 0..h {
                    // SAFETY: rows of blocks are each thread's own.
                    let (from, to) = unsafe { (p.row(x, y + r, w), out.planes[c].row_mut(x, y + r, w)) };
                    mix(from, &blocks, r, &weights, scale, to);
                }
            }
        }
    });
    (out, noisy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(w: usize, h: usize, f: &dyn Fn(i32, i32) -> i32) -> Planes<u8> {
        let p = Planes::new(w, h, 3, (1, 1), ROOM);
        for (c, plane) in p.planes.iter().enumerate() {
            for y in 0..plane.h {
                let row = unsafe { plane.row_mut(0, y, plane.w) };
                for (x, v) in row.iter_mut().enumerate() {
                    *v = if c == 0 { f(x as i32, y as i32).clamp(0, 255) as u8 } else { 128 };
                }
            }
        }
        p
    }
    fn noise(x: i32, y: i32, seed: i32) -> i32 {
        let v = (x as u32).wrapping_mul(0x9e3779b1) ^ (y as u32).wrapping_mul(0x85ebca77) ^ (seed as u32 * 7919);
        ((v.wrapping_mul(0xc2b2ae3d) ^ v >> 7) >> 20) as i32 % 13 - 6
    }

    #[test]
    fn noise_goes_and_structure_stays() {
        let clean = |t: i32| {
            move |x: i32, y: i32| 128 + (50.0 * (((x + 3 * t) as f32 / 9.0).sin() * (y as f32 / 7.0).cos())) as i32
        };
        let of = |t: i32| picture(144, 80, &|x, y| clean(t)(x, y) + noise(x, y, t) / 4);
        let (p, others) = (of(5), [3, 4, 6, 7].map(|t| (t as i64 - 5, of(t))));
        let others: Vec<_> = others.iter().map(|(d, p)| (*d, p)).collect();
        let error = |p: &Planes<u8>| -> i32 {
            let of = |(x, y): (i32, i32)| (p.planes[0].row_at(x, y) - clean(5)(x, y)).pow(2);
            (16..64).flat_map(|y| (16..128).map(move |x| (x, y))).map(of).sum()
        };
        let (out, noisy) = steady(&p, &others, 32.0, 1.0, 8);
        assert_eq!(noisy, 0.0);
        assert!(error(&out) * 2 < error(&p), "{} {}", error(&out), error(&p));
        // another scene leaves the picture as it is
        let other = picture(144, 80, &|x, y| (x * 37 + y * 91) % 256);
        let out = steady(&p, &[(-1, &other)], 22.0, 1.0, 8).0;
        let change = (0..80)
            .map(|y| (0..144).map(|x| (out.planes[0].row_at(x, y) - p.planes[0].row_at(x, y)).abs()).sum::<i32>());
        assert!(change.sum::<i32>() < 144 * 80, "changed");
    }

    /// Noise that is seen is part of the picture.
    #[test]
    fn strong_noise_stays() {
        let of = |t: i32| picture(144, 80, &|x, y| 100 + x / 2 + noise(x, y, t));
        let (p, before, after) = (of(5), of(4), of(6));
        let (out, noisy) = steady(&p, &[(-1, &before), (1, &after)], 32.0, 1.0, 8);
        assert_eq!(noisy, 1.0);
        for y in 0..80 {
            assert!((0..144).all(|x| out.planes[0].row_at(x, y) == p.planes[0].row_at(x, y)));
        }
    }

    /// What is flat keeps its colour while the light changes.
    #[test]
    fn fades_leave_no_trail() {
        let of = |t: i32| {
            let p = picture(144, 80, &|x, _| x);
            for (c, v) in [(1, 120 + t), (2, 90 - t)] {
                let plane = &p.planes[c];
                // SAFETY: nobody else has this picture.
                (0..plane.h).for_each(|y| unsafe { plane.row_mut(0, y, plane.w) }.fill(v as u8));
            }
            p
        };
        let (p, others) = (of(6), [0, 3].map(|t| (t as i64 / 3 - 2, of(t))));
        let others: Vec<_> = others.iter().map(|(d, p)| (*d, p)).collect();
        let out = steady(&p, &others, 32.0, 1.0, 8).0;
        for (c, v) in [(1, 126), (2, 84)] {
            assert!((0..40).all(|y| (0..72).all(|x| out.planes[c].row_at(x, y) == v)), "plane {c}");
        }
    }

    #[test]
    fn any_size() {
        for (w, h) in [(8, 8), (16, 8), (24, 40), (72, 56)] {
            let p = picture(w, h, &|x, y| x * 5 + y * 3);
            let out = steady(&p, &[(-1, &p), (1, &p)], 30.0, 1.0, 8).0;
            for y in 0..h as i32 {
                assert!((0..w as i32).all(|x| out.planes[0].row_at(x, y) == p.planes[0].row_at(x, y)));
            }
        }
    }

    impl Plane<u8> {
        fn row_at(&self, x: i32, y: i32) -> i32 {
            unsafe { *self.at(x as usize, y as usize) as i32 }
        }
    }
}
