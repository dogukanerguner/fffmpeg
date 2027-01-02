//! Where blocks of a picture are found again, sample by sample, in another one: windows that are dragged, pages
//! that are scrolled, what comes back. Only for pictures that were drawn: no search by steps finds these.
use crate::dsp::Px;
use crate::pic::{Plane, Planes};

/// Blocks that are looked for, as vectors are kept by the look-ahead.
const N: usize = 16;
/// No vector.
pub const NONE: [i16; 2] = [i16::MIN; 2];
/// How far vectors lead at most.
const FAR: usize = 4096;

/// How much of the picture was drawn and not filmed: there most samples are as their neighbours, and others
/// quite different. 0 if it is next to nothing.
pub fn drawn<P: Px>(p: &Planes<P>, depth: u32) -> f32 {
    let p = &p.planes[0];
    let (mut count, mut all) = (0, 0);
    for by in 0..p.h / N {
        // (one in four says enough)
        for bx in (by % 2 * 2 + by / 2 % 2..p.w / N).step_by(4) {
            // SAFETY: inside the picture, to which nobody writes.
            count += unsafe { hard(p, bx * N, by * N, depth) } as usize;
            all += 1;
        }
    }
    let share = count as f32 / all.max(1) as f32;
    if share > 0.02 {
        share
    } else {
        0.0
    }
}

const ROW: u32 = 0x9e37_79b1;
const COLUMN: u32 = 0x85eb_ca6b;

const fn power(b: u32, n: usize) -> u32 {
    let (mut v, mut i) = (1u32, 0);
    while i < n {
        v = v.wrapping_mul(b);
        i += 1;
    }
    v
}

/// For each place in a row the hash of the 16 samples from there on.
fn of_row<P: Px>(row: &[P], out: &mut [u32], spare: &mut [u32]) {
    let w = row.len();
    for (o, v) in out.iter_mut().zip(row) {
        *o = v.get() as u32 + 1;
    }
    let mut n = 1;
    while n < N {
        let b = power(ROW, n);
        let left = w + 1 - 2 * n;
        for ((s, a), c) in spare[..left].iter_mut().zip(&out[..left]).zip(&out[n..]) {
            *s = a.wrapping_mul(b).wrapping_add(*c);
        }
        out[..left].copy_from_slice(&spare[..left]);
        n *= 2;
    }
}

/// Calls `see` with the hashes of the blocks that begin in the rows `from..to`, row by row.
fn roll<P: Px>(p: &Plane<P>, from: usize, to: usize, mut see: impl FnMut(usize, &[u32])) {
    let wide = p.w + 1 - N;
    let mut rows = vec![0u32; N * p.w];
    let (mut sum, mut spare) = (vec![0u32; wide], vec![0u32; p.w]);
    let gone = power(COLUMN, N);
    for y in from..to + N - 1 {
        let last = &mut rows[y % N * p.w..][..p.w];
        let full = y >= from + N;
        for (s, l) in sum.iter_mut().zip(last.iter()) {
            *s = s.wrapping_mul(COLUMN).wrapping_sub(if full { l.wrapping_mul(gone) } else { 0 });
        }
        // SAFETY: a row of the picture, which nobody writes to.
        of_row(unsafe { p.row(0, y, p.w) }, last, &mut spare);
        for (s, l) in sum.iter_mut().zip(last.iter()) {
            *s = s.wrapping_add(*l);
        }
        if y + 1 >= from + N {
            see(y + 1 - N, &sum);
        }
    }
}

/// Counts the samples of a block of 16x16 that are as the one before them, in the row and above, and those that
/// are quite different; in every other row.
///
/// # Safety
/// The block is inside, and nobody writes to it.
pub unsafe fn steps<P: Px>(p: &Plane<P>, x: usize, y: usize, depth: u32) -> (u32, u32) {
    let least = 24i16 << (depth - 8);
    let (mut same, mut steps) = ([0i16; N], [0i16; N]);
    let mut look = |a: &[P; N], b: &[P; N]| {
        for k in 0..N {
            let d = (a[k].get() as i16 - b[k].get() as i16).abs();
            same[k] += (d == 0) as i16;
            steps[k] += (d >= least) as i16;
        }
    };
    // SAFETY: by the caller.
    let row = |x: usize, y: usize| unsafe { &*(p.at(x, y) as *const P as *const [P; N]) };
    // (surfaces may end where the block begins)
    let (left, up) = ((x > 0) as usize, (y > 0) as usize);
    for r in (y..y + N).step_by(2) {
        if left > 0 || x + N < p.w {
            look(row(x, r), row(x + 1 - 2 * left, r));
        }
        if up > 0 || r + 1 < p.h {
            look(row(x, r), row(x, r + 1 - 2 * up));
        }
    }
    (same.iter().sum::<i16>() as u32, steps.iter().sum::<i16>() as u32)
}

/// Was the block drawn?
///
/// # Safety
/// As with [`steps`].
pub unsafe fn hard<P: Px>(p: &Plane<P>, x: usize, y: usize, depth: u32) -> bool {
    // SAFETY: by the caller.
    let (same, steps) = unsafe { steps(p, x, y, depth) };
    same >= 150 && steps >= 4
}

/// For each block of 16x16 of `cur` the vector, in quarters of samples, to the nearest place where it is in
/// `from`, or [`NONE`]. Only those are looked for of which `known` does not say that there is motion for them.
/// Nothing at all if there are few.
pub fn find<P: Px>(cur: &Planes<P>, from: &Planes<P>, known: impl Fn(usize) -> bool, depth: u32) -> Vec<[i16; 2]> {
    let (cur, from) = (&cur.planes[0], &from.planes[0]);
    let (w, h) = (cur.w, cur.h);
    let cols = w.div_ceil(N);
    if w < 2 * N || h < 2 * N {
        return Vec::new();
    }
    // the blocks that are not where they were, and have something in them
    let mut asked: Vec<(u32, u32)> = Vec::new();
    for by in 0..h / N {
        for bx in 0..w / N {
            if known(by * cols + bx) {
                continue;
            }
            // SAFETY: as above.
            let row =
                |p: &Plane<P>, y: usize| unsafe { std::slice::from_raw_parts(p.at(bx * N, by * N + y) as *const P, N) };
            let moved = (0..N).any(|y| row(cur, y).iter().zip(row(from, y)).any(|(a, b)| a.get() != b.get()));
            // SAFETY: as above.
            if moved && unsafe { hard(cur, bx * N, by * N, depth) } {
                let of = |h: u32, v: &P| h.wrapping_mul(ROW).wrapping_add(v.get() as u32 + 1);
                let hash =
                    (0..N).fold(0u32, |h, y| h.wrapping_mul(COLUMN).wrapping_add(row(cur, y).iter().fold(0, of)));
                asked.push((hash, (by * cols + bx) as u32));
            }
        }
    }
    if asked.len() < 8.max(cols * h / N / 64) {
        return Vec::new();
    }
    asked.sort_unstable();
    let mut there = vec![0u64; 1024];
    asked.iter().for_each(|(h, _)| there[(h >> 22) as usize] |= 1 << (h >> 16 & 63));
    let mut out = vec![NONE; cols * h.div_ceil(N)];
    let mut least = vec![FAR as u32; out.len()];
    roll(from, 0, h + 1 - N, |y, sums| {
        for (x, hash) in sums.iter().enumerate() {
            if there[(hash >> 22) as usize] >> (hash >> 16 & 63) & 1 == 0 {
                continue;
            }
            let first = asked.partition_point(|a| a.0 < *hash);
            // (what repeats itself is found in many places: the nearest counts)
            for at in asked[first..].iter().take_while(|a| a.0 == *hash).map(|a| a.1 as usize) {
                let (dx, dy) = (x as i32 - (at % cols * N) as i32, y as i32 - (at / cols * N) as i32);
                let far = dx.unsigned_abs() + dy.unsigned_abs();
                if far < least[at] {
                    (least[at], out[at]) = (far, [dx as i16 * 4, dy as i16 * 4]);
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(w: usize, h: usize, of: &dyn Fn(i32, i32) -> i32) -> Planes<u8> {
        let p = Planes::new(w, h, 1, (0, 0), 32);
        for y in 0..h {
            // SAFETY: nobody else has the picture.
            let row = unsafe { p.planes[0].row_mut(0, y, w) };
            row.iter_mut().enumerate().for_each(|(x, v)| *v = of(x as i32, y as i32) as u8);
        }
        p
    }

    /// Letters, as it were.
    fn page(x: i32, y: i32) -> i32 {
        let n = (x.div_euclid(3) as u32).wrapping_mul(0x9e37_79b1) ^ (y.div_euclid(3) as u32).wrapping_mul(0x85eb_ca77);
        if n.wrapping_mul(0xc2b2_ae3d) >> 29 == 0 {
            20
        } else {
            235
        }
    }

    #[test]
    fn what_moved_is_found() {
        let (a, b) = (picture(200, 168, &page), picture(200, 168, &|x, y| page(x + 37, y - 51)));
        assert!(drawn(&a, 8) > 0.5);
        let v = find(&b, &a, |_| false, 8);
        // (only what was in the picture before can be found)
        let inside = (4 * 16..160).step_by(16).flat_map(|y| (0..144).step_by(16).map(move |x| (x, y)));
        // SAFETY: inside the picture.
        let asked: Vec<_> = inside.filter(|(x, y)| unsafe { hard(&b.planes[0], *x, *y, 8) }).collect();
        assert!(asked.len() > 40);
        for (x, y) in asked {
            let [dx, dy] = v[y / 16 * 13 + x / 16].map(|v| v as i32 / 4);
            assert!(dx.abs() + dy.abs() <= 37 + 51, "{x} {y}: {dx} {dy}");
            for i in 0..256 {
                let at = |p: &Planes<u8>, dx: i32, dy: i32| unsafe {
                    *p.planes[0].beyond(x as i32 + i % 16 + dx, y as i32 + i / 16 + dy)
                };
                assert_eq!(at(&b, 0, 0), at(&a, dx, dy), "{x} {y}: {dx} {dy}");
            }
        }
        assert!(find(&a, &a, |_| false, 8).is_empty());
    }

    #[test]
    fn what_was_filmed_is_not_drawn() {
        let wave = |x: i32, y: i32| (128.0 + 90.0 * (x as f32 / 9.0).sin() * (y as f32 / 7.0).cos()) as i32;
        assert_eq!(drawn(&picture(320, 192, &wave), 8), 0.0);
        assert_eq!(drawn(&picture(320, 192, &|_, _| 90), 8), 0.0);
    }
}
