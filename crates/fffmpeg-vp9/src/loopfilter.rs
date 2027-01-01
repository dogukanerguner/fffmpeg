//! The loop filter (section 8.8).
use crate::block::{Block, Grid, BLOCK_16X16, H8, W8};
use crate::header::FrameHeader;
use crate::pixel::Pixel;

/// Limits of the filter for every level (8.8.4).
#[derive(Clone)]
pub struct Limits([[i16; 3]; 64]);

impl Limits {
    pub fn new(sharpness: u8) -> Limits {
        Limits(std::array::from_fn(|level| {
            let level = level as i16;
            let shift = if sharpness > 4 { 2 } else { (sharpness > 0) as i16 };
            let mut limit = level >> shift;
            if sharpness > 0 {
                limit = limit.min(9 - sharpness as i16);
            }
            let limit = limit.max(1);
            [limit, 2 * (level + 2) + limit, level >> 4]
        }))
    }
}

/// One plane of the picture to filter.
#[derive(Clone, Copy)]
pub struct Target<P> {
    pub data: *mut P,
    pub stride: usize,
    pub sub: (u8, u8),
}

/// The edges of one plane of a superblock. Cells are 8 by 8 samples of the plane.
struct Edges {
    /// Vertical ones: by size (0: 4 samples of each side count, 1: 8, 2: 16) and row of cells, a
    /// bit for every 4 samples across.
    down: [[u16; 8]; 3],
    /// Horizontal ones: by size and row of 4 samples, a bit for every cell across.
    across: [[u8; 16]; 3],
    /// Levels of the blocks to the right of or below the edges.
    levels: [[u8; 8]; 8],
}

impl Edges {
    fn new() -> Edges {
        Edges { down: [[0; 8]; 3], across: [[0; 16]; 3], levels: [[0; 8]; 8] }
    }

    /// Steps 7 to 15 of 8.8.2 for a plane that is not subsampled, a row of a block at a time.
    unsafe fn full(
        grid: &Grid,
        tx: impl Fn(&Block) -> u8,
        level: impl Fn(&Block) -> u8,
        row: usize,
        col: usize,
    ) -> Edges {
        let mut e = Edges::new();
        for r in 0..8.min(grid.rows - row) {
            let mut c = 0;
            while c < 8 && col + c < grid.cols {
                // SAFETY: inside the grid, which is complete.
                let b = unsafe { grid.at(row + r, col + c) };
                let w = W8[b.size as usize] as usize;
                let level = level(b);
                if level > 0 {
                    let tx = tx(b) as usize;
                    let size = tx.min(2);
                    let inside = w.min(grid.cols - col - c);
                    e.levels[r][c..c + inside].fill(level);
                    // edges of transform blocks
                    let every = if b.is_inter() && b.skip { 0 } else { [0xffffu32, 0x5555, 0x1111, 0x0101][tx] };
                    let span = ((1u32 << (2 * inside)) - 1) << (2 * c);
                    let mut bits = (every & span | 1 << (2 * c)) as u16;
                    if col + c == 0 {
                        bits &= !1;
                    }
                    // (small transforms: every 32 samples the filter is longer)
                    let longer = if tx == 0 { bits & 0x0101 } else { 0 };
                    e.down[1][r] |= longer;
                    e.down[size][r] |= bits & !longer;
                    let span = (((1u32 << inside) - 1) << c) as u8;
                    let starts = (row + r) & (H8[b.size as usize] as usize - 1) == 0;
                    if (starts || every >> (2 * r) & 1 != 0) && row + r > 0 {
                        e.across[if tx == 0 && r % 4 == 0 { 1 } else { size }][2 * r] |= span;
                    }
                    if every & 2 != 0 {
                        e.across[0][2 * r + 1] |= span;
                    }
                }
                c += w;
            }
        }
        e
    }

    /// The same for any subsampling.
    unsafe fn sub(
        grid: &Grid,
        level: impl Fn(&Block) -> u8,
        (sx, sy): (usize, usize),
        row: usize,
        col: usize,
    ) -> Edges {
        let mut e = Edges::new();
        for (i, r) in (row..(row + 8).min(grid.rows)).step_by(1 << sy).enumerate() {
            for (j, c) in (col..(col + 8).min(grid.cols)).step_by(1 << sx).enumerate() {
                // SAFETY: inside the grid, which is complete.
                let b = unsafe { grid.at(r, c) };
                let level = level(b);
                if level == 0 {
                    continue;
                }
                e.levels[i][j] = level;
                // the last column, half a chroma block
                let odd = sx == 1 && c + 1 == grid.cols;
                for half in 0..2 {
                    if let Some(size) = vertical(grid, b, sx, c, 2 * j + half) {
                        e.down[size][i] |= 1 << (2 * j + half);
                    }
                    if let Some(size) = horizontal(grid, b, sy, r, 2 * i + half, odd) {
                        e.across[size][2 * i + half] |= 1 << j;
                    }
                }
            }
        }
        e
    }
}

/// Filters a superblock: first the vertical edges of a plane, then the horizontal ones.
///
/// # Safety
/// The picture around the superblock (8 samples to the left and above) is the caller's alone, and
/// the grid is complete.
pub unsafe fn superblock<P: Pixel>(
    h: &FrameHeader,
    grid: &Grid,
    limits: &Limits,
    planes: &[Target<P>],
    level: impl Fn(&Block) -> u8,
    row: usize,
    col: usize,
) {
    let depth = h.format.bit_depth;
    // SAFETY (all of it): by the caller.
    unsafe {
        let mut edges = Edges::new();
        for (plane, t) in planes.iter().enumerate() {
            let (sx, sy) = (t.sub.0 as usize, t.sub.1 as usize);
            // (both chroma planes have the same)
            match (plane, sx + sy) {
                (0, _) => edges = Edges::full(grid, |b| b.tx, &level, row, col),
                (1, 0) => edges = Edges::full(grid, |b| b.uv_tx, &level, row, col),
                (1, _) => edges = Edges::sub(grid, &level, (sx, sy), row, col),
                _ => {}
            }
            let at = t.data.add((row * 8 >> sy) * t.stride + (col * 8 >> sx));
            edges_of(&edges, limits, at, t.stride, depth);
        }
    }
}

/// # Safety
/// As for [`superblock`].
unsafe fn edges_of<P: Pixel>(e: &Edges, limits: &Limits, at: *mut P, stride: usize, depth: u8) {
    // SAFETY (all of it): by the caller. (Always eight samples along an edge: the planes go on
    // behind the picture.)
    unsafe {
        for r in (0..8).step_by(2) {
            let of = |r: usize| [e.down[0][r], e.down[1][r], e.down[2][r]];
            let (a, b) = (of(r), of(r + 1));
            let mut left = a[0] | a[1] | a[2] | b[0] | b[1] | b[2];
            while left != 0 {
                let x = left.trailing_zeros() as usize;
                left &= left - 1;
                let at = at.add(r * 8 * stride + x * 4);
                let size = |m: [u16; 3]| (0..3).find(|s| m[*s] >> x & 1 != 0);
                let (la, lb) = (limits.of(e.levels[r][x / 2]), limits.of(e.levels[r + 1][x / 2]));
                match (size(a), size(b)) {
                    (Some(a), Some(b)) if a == b => P::edge::<true, true>(at, stride, a as u8, [la, lb], depth),
                    (a, b) => {
                        if let Some(a) = a {
                            P::edge::<true, false>(at, stride, a as u8, [la, la], depth);
                        }
                        if let Some(b) = b {
                            P::edge::<true, false>(at.add(8 * stride), stride, b as u8, [lb, lb], depth);
                        }
                    }
                }
            }
        }
        for y in 0..16 {
            for size in 0..3 {
                let mut left = e.across[size][y];
                while left != 0 {
                    let x = left.trailing_zeros() as usize;
                    left &= left - 1;
                    let at = at.add(y * 4 * stride + x * 8);
                    let l = limits.of(e.levels[y / 2][x]);
                    if x < 7 && left >> (x + 1) & 1 != 0 {
                        left &= left - 1;
                        let l = [l, limits.of(e.levels[y / 2][x + 1])];
                        P::edge::<false, true>(at, stride, size as u8, l, depth);
                    } else {
                        P::edge::<false, false>(at, stride, size as u8, [l, l], depth);
                    }
                }
            }
        }
    }
}

impl Limits {
    #[inline]
    fn of(&self, level: u8) -> [i16; 3] {
        self.0[level as usize & 63]
    }
}

/// Steps 7 to 15 of 8.8.2 for the vertical edge `edge` (in 4 samples from the superblock on) of the
/// block at column `c`, in chroma planes.
#[inline]
fn vertical(g: &Grid, b: &Block, sx: usize, c: usize, edge: usize) -> Option<usize> {
    let half = edge & 1;
    if c == 0 && half == 0 {
        return None;
    }
    // in units of 8 luma samples; with chroma of half the width each edge is one
    let x = if sx == 1 { c + half } else { c };
    if x >= g.cols {
        return None;
    }
    let size = if sx == 1 { b.size.max(BLOCK_16X16) } else { b.size };
    let block_edge = (sx == 1 || half == 0) && x & (W8[size as usize] as usize - 1) == 0;
    find(b, edge, block_edge, true, sx == 1 && x + 1 == g.cols)
}

#[inline]
fn horizontal(g: &Grid, b: &Block, sy: usize, r: usize, edge: usize, odd: bool) -> Option<usize> {
    let half = edge & 1;
    if r == 0 && half == 0 {
        return None;
    }
    let y = if sy == 1 { r + half } else { r };
    if y >= g.rows {
        return None;
    }
    let size = if sy == 1 { b.size.max(BLOCK_16X16) } else { b.size };
    let block_edge = (sy == 1 || half == 0) && y & (H8[size as usize] as usize - 1) == 0;
    find(b, edge, block_edge, !(odd && half == 1), sy == 1 && y + 1 == g.rows)
}

/// The size of an edge, if it is one.
#[inline]
fn find(b: &Block, edge: usize, block_edge: bool, tx_edge: bool, last: bool) -> Option<usize> {
    let tx = b.uv_tx as usize;
    let tx_edge = tx_edge && edge & ((1 << tx) - 1) == 0;
    if !block_edge && !(tx_edge && (!b.is_inter() || !b.skip)) {
        return None;
    }
    let base = if tx == 0 && edge % 8 == 0 { 1 } else { tx.min(2) };
    Some(if last && base == 2 { 1 } else { base })
}

type V = [i16; 8];

#[inline(always)]
fn diff(a: &V, b: &V) -> V {
    let mut d = [0; 8];
    for k in 0..8 {
        d[k] = (a[k] - b[k]).abs();
    }
    d
}
#[inline(always)]
fn most(a: V, b: V) -> V {
    let mut d = [0; 8];
    for k in 0..8 {
        d[k] = a[k].max(b[k]);
    }
    d
}
/// All bits where `a` is not more than `b`.
#[inline(always)]
fn up_to(a: &V, b: i16) -> V {
    let mut d = [0; 8];
    for k in 0..8 {
        d[k] = if a[k] <= b { -1 } else { 0 };
    }
    d
}
#[inline(always)]
fn both(a: V, b: V) -> V {
    let mut d = [0; 8];
    for k in 0..8 {
        d[k] = a[k] & b[k];
    }
    d
}
#[inline(always)]
fn none(a: &V) -> bool {
    a.iter().fold(0, |x, y| x | y) == 0
}

/// Rows to columns.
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

#[inline(always)]
unsafe fn load<P: Pixel>(at: *const P) -> V {
    // SAFETY: by the caller.
    let s = unsafe { *at.cast::<[P; 8]>() };
    let mut v = [0; 8];
    for k in 0..8 {
        v[k] = s[k].int() as i16;
    }
    v
}

#[inline(always)]
unsafe fn store<P: Pixel>(at: *mut P, v: &V) {
    let mut s = [P::default(); 8];
    for k in 0..8 {
        s[k] = P::new(v[k] as i32);
    }
    // SAFETY: by the caller.
    unsafe { *at.cast::<[P; 8]>() = s }
}

/// Filters 8 samples along an edge (8.8.5), a vertical one or a horizontal one.
///
/// # Safety
/// The samples up to 8 (size 2) or 4 on both sides are the caller's alone.
pub unsafe fn filter<P: Pixel, const VERTICAL: bool>(
    at: *mut P,
    stride: usize,
    size: u8,
    [limit, blimit, thresh]: [i16; 3],
    depth: u8,
) {
    // s[8 + i] is the sample i steps over the edge
    let mut s = [[0i16; 8]; 16];
    // `n` times eight samples across, from s[first] on
    let read = |s: &mut [V; 16], first: usize| {
        let eight: &mut [V; 8] = (&mut s[first..first + 8]).try_into().unwrap();
        for (i, v) in eight.iter_mut().enumerate() {
            // SAFETY: by the caller.
            *v = unsafe {
                if VERTICAL {
                    load(at.add(i * stride).offset(first as isize - 8))
                } else {
                    load(at.offset((first + i) as isize * stride as isize - 8 * stride as isize))
                }
            };
        }
        if VERTICAL {
            *eight = turned(*eight);
        }
    };
    read(&mut s, 4);
    let up = depth as u32 - 8;
    let (l, bl, th) = (limit << up, blimit << up, thresh << up);
    let (p10, q10) = (diff(&s[6], &s[7]), diff(&s[9], &s[8]));
    let near = most(
        most(most(diff(&s[4], &s[5]), diff(&s[5], &s[6])), most(p10, q10)),
        most(diff(&s[10], &s[9]), diff(&s[11], &s[10])),
    );
    let (pq0, pq1) = (diff(&s[7], &s[8]), diff(&s[6], &s[9]));
    let mut over = [0i16; 8];
    for k in 0..8 {
        over[k] = pq0[k] * 2 + (pq1[k] >> 1);
    }
    let mask = both(up_to(&near, l), up_to(&over, bl));
    if none(&mask) {
        return;
    }
    let calm = up_to(&most(p10, q10), th);
    let one = 1 << up;
    let mut flat = [0i16; 8];
    let mut flat2 = [0i16; 8];
    if size > 0 {
        let far = most(most(diff(&s[5], &s[7]), diff(&s[10], &s[8])), most(diff(&s[4], &s[7]), diff(&s[11], &s[8])));
        flat = both(up_to(&most(far, most(p10, q10)), one), mask);
        if size > 1 && !none(&flat) {
            if VERTICAL {
                let middle: [V; 8] = s[4..12].try_into().unwrap();
                read(&mut s, 0);
                read(&mut s, 8);
                s[4..12].copy_from_slice(&middle);
            } else {
                for i in [0, 1, 2, 3, 12, 13, 14, 15] {
                    // SAFETY: by the caller.
                    s[i] = unsafe { load(at.offset((i as isize - 8) * stride as isize)) };
                }
            }
            let far = most(
                most(most(diff(&s[0], &s[7]), diff(&s[15], &s[8])), most(diff(&s[1], &s[7]), diff(&s[14], &s[8]))),
                most(most(diff(&s[2], &s[7]), diff(&s[13], &s[8])), most(diff(&s[3], &s[7]), diff(&s[12], &s[8]))),
            );
            flat2 = both(up_to(&far, one), flat);
        }
    }
    let mut out = s;
    let mut touched = 2;
    // narrow (8.8.5.2)
    {
        let mid = 128i16 << up;
        let (low, high) = (-mid, mid - 1);
        for k in 0..8 {
            let (ps1, ps0, qs0, qs1) = (s[6][k] - mid, s[7][k] - mid, s[8][k] - mid, s[9][k] - mid);
            let f = (ps1 - qs1).clamp(low, high) & !calm[k];
            let f = (f + 3 * (qs0 - ps0)).clamp(low, high) & mask[k] & !flat[k];
            let f1 = (f + 4).min(high) >> 3;
            let f2 = (f + 3).min(high) >> 3;
            let f3 = ((f1 + 1) >> 1) & calm[k];
            out[8][k] = (qs0 - f1).clamp(low, high) + mid;
            out[7][k] = (ps0 + f2).clamp(low, high) + mid;
            out[9][k] = (qs1 - f3).clamp(low, high) + mid;
            out[6][k] = (ps1 + f3).clamp(low, high) + mid;
        }
    }
    let blend = |to: &mut V, from: &V, m: &V| {
        for k in 0..8 {
            to[k] = to[k] & !m[k] | from[k] & m[k];
        }
    };
    if !none(&flat) {
        touched = 4;
        wide::<3>(&s, &mut |i, v| blend(&mut out[i], v, &flat));
        if !none(&flat2) {
            touched = 8;
            wide::<7>(&s, &mut |i, v| blend(&mut out[i], v, &flat2));
        }
    }
    // SAFETY: by the caller.
    unsafe {
        if !VERTICAL {
            for i in 8 - touched..8 + touched {
                store(at.offset((i as isize - 8) * stride as isize), &out[i]);
            }
        } else if touched < 8 {
            let r = turned(out[4..12].try_into().unwrap());
            for (i, r) in r.iter().enumerate() {
                store(at.add(i * stride).sub(4), r);
            }
        } else {
            let (a, b) = (turned(out[..8].try_into().unwrap()), turned(out[8..].try_into().unwrap()));
            for i in 0..8 {
                store(at.add(i * stride).sub(8), &a[i]);
                store(at.add(i * stride), &b[i]);
            }
        }
    }
}

/// 8.8.5.3 with `T` samples of each side changed.
#[inline(always)]
fn wide<const T: usize>(s: &[[i16; 8]; 16], put: &mut impl FnMut(usize, &[i16; 8])) {
    let log2 = if T == 3 { 3 } else { 4 };
    let round = 1u16 << (log2 - 1);
    let t = T as isize;
    let at = |i: isize| &s[(8 + i.clamp(-t - 1, t)) as usize];
    // the sum for i = -t: the sample itself and those from -t to t around it
    let mut sum = [round; 8];
    for j in -t..=t {
        for k in 0..8 {
            sum[k] = sum[k].wrapping_add(at(j - t)[k] as u16);
        }
    }
    for i in -t..t {
        let mut v = [0i16; 8];
        for k in 0..8 {
            v[k] = (sum[k].wrapping_add(at(i)[k] as u16) >> log2) as i16;
        }
        put((8 + i) as usize, &v);
        for k in 0..8 {
            sum[k] = sum[k].wrapping_add(at(i + 1 + t)[k] as u16).wrapping_sub(at(i - t)[k] as u16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The filters for 16 samples of 8 bits give what the plain ones do.
    #[test]
    fn edges_as_written() {
        let mut seed = 1u32;
        let mut next = |n: u32| {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            (seed >> 16) % n
        };
        for round in 0..20000 {
            // smooth sides with a step between them, more or less rough
            let (rough, step, base) = (1 + next([2, 4, 20, 256][round % 4]), next(40), next(216));
            let vertical = next(2) == 0;
            let picture: Vec<u8> = (0..32 * 32)
                .map(|i| {
                    let over = if vertical { i % 32 >= 16 } else { i / 32 >= 16 };
                    (base + next(rough) + if over { step } else { 0 }).min(255) as u8
                })
                .collect();
            let limits = Limits::new(next(8) as u8);
            let l = [limits.of(next(64) as u8), limits.of(next(64) as u8)];
            let (size, two) = (next(3) as u8, next(2) == 0);
            let (mut a, mut b) = (picture.clone(), picture);
            let at = if vertical { 8 * 32 + 16 } else { 16 * 32 + 8 };
            // SAFETY: 16 samples along the edge and 8 on both sides are inside.
            unsafe {
                let p = a.as_mut_ptr().add(at);
                match (vertical, two) {
                    (true, true) => u8::edge::<true, true>(p, 32, size, l, 8),
                    (true, false) => u8::edge::<true, false>(p, 32, size, l, 8),
                    (false, true) => u8::edge::<false, true>(p, 32, size, l, 8),
                    (false, false) => u8::edge::<false, false>(p, 32, size, l, 8),
                }
                for (i, l) in l.iter().enumerate().take(1 + two as usize) {
                    let p = b.as_mut_ptr().add(at);
                    if vertical {
                        filter::<u8, true>(p.add(8 * 32 * i), 32, size, *l, 8);
                    } else {
                        filter::<u8, false>(p.add(8 * i), 32, size, *l, 8);
                    }
                }
            }
            assert!(a == b, "round {round}: size {size}, vertical {vertical}, two {two}");
        }
    }
}
