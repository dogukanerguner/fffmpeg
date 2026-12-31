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

/// An edge between two blocks, or within one.
#[derive(Clone, Copy)]
struct Edge {
    /// 0: 4 samples of each side count, 1: 8, 2: 16.
    size: u8,
    level: u8,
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
    planes: &[Target<P>; 3],
    row: usize,
    col: usize,
) {
    for (plane, t) in planes.iter().enumerate() {
        let (sx, sy) = (t.sub.0 as usize, t.sub.1 as usize);
        let depth = h.format.bit_depth;
        let rows = row..(row + 8).min(grid.rows);
        let cols = col..(col + 8).min(grid.cols);
        for pass in 0..2 {
            for r in rows.clone().step_by(1 << sy) {
                for c in cols.clone().step_by(1 << sx) {
                    // SAFETY: inside the grid, which is complete.
                    let b = unsafe { grid.at(r, c) };
                    if b.level == 0 {
                        continue;
                    }
                    // samples along the edge
                    let along =
                        if pass == 0 { ((grid.rows - r) * 8 >> sy).min(8) } else { ((grid.cols - c) * 8 >> sx).min(8) };
                    // SAFETY: inside the picture.
                    let at = unsafe { t.data.add((r * 8 >> sy) * t.stride + (c * 8 >> sx)) };
                    for half in 0..2 {
                        let e = if pass == 0 {
                            vertical(grid, b, plane, sx, c, (c - col) * 2 / (1 << sx) + half)
                        } else {
                            // the last column, half a chroma block
                            let odd = sx == 1 && c + 1 == grid.cols;
                            horizontal(grid, b, plane, sy, r, (r - row) * 2 / (1 << sy) + half, odd)
                        };
                        let Some(e) = e else { continue };
                        // SAFETY: by the caller.
                        unsafe {
                            if pass == 0 {
                                P::filter(at.add(half * 4), 1, t.stride, along, e.size, limits.of(e.level), depth);
                            } else {
                                P::filter(
                                    at.add(half * 4 * t.stride),
                                    t.stride,
                                    1,
                                    along,
                                    e.size,
                                    limits.of(e.level),
                                    depth,
                                );
                            }
                        }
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
/// block at column `c`.
#[inline]
fn vertical(g: &Grid, b: &Block, plane: usize, sx: usize, c: usize, edge: usize) -> Option<Edge> {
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
    let block_edge = (sx == 1 || half == 0) && x % W8[size as usize] as usize == 0;
    find(b, plane, edge, block_edge, true, sx == 1 && x + 1 == g.cols)
}

#[inline]
fn horizontal(g: &Grid, b: &Block, plane: usize, sy: usize, r: usize, edge: usize, odd: bool) -> Option<Edge> {
    let half = edge & 1;
    if r == 0 && half == 0 {
        return None;
    }
    let y = if sy == 1 { r + half } else { r };
    if y >= g.rows {
        return None;
    }
    let size = if sy == 1 { b.size.max(BLOCK_16X16) } else { b.size };
    let block_edge = (sy == 1 || half == 0) && y % H8[size as usize] as usize == 0;
    find(b, plane, edge, block_edge, !(odd && half == 1), sy == 1 && y + 1 == g.rows)
}

#[inline]
fn find(b: &Block, plane: usize, edge: usize, block_edge: bool, tx_edge: bool, last: bool) -> Option<Edge> {
    let tx = if plane > 0 { b.uv_tx } else { b.tx };
    let tx_edge = tx_edge && edge % (1 << tx) == 0;
    if !block_edge && !(tx_edge && (!b.is_inter() || !b.skip)) {
        return None;
    }
    let base = if tx == 0 && edge % 8 == 0 { 1 } else { tx.min(2) };
    Some(Edge { size: if last && base == 2 { 1 } else { base }, level: b.level })
}

/// Filters up to 8 samples along an edge (8.8.5). `across` leads from one sample to the next over the
/// edge, `along` beside it.
///
/// # Safety
/// The samples up to 8 (size 2) or 4 on both sides are the caller's alone.
#[inline(always)]
pub unsafe fn filter<P: Pixel>(
    at: *mut P,
    across: usize,
    along: usize,
    n: usize,
    size: u8,
    [limit, blimit, thresh]: [i16; 3],
    depth: u8,
) {
    type V = [i16; 8];
    let up = depth as u32 - 8;
    let reach = if size == 2 { 8 } else { 4 };
    // s[8 + i] is the sample i steps over the edge
    let mut s = [[0i16; 8]; 16];
    // SAFETY: by the caller.
    unsafe {
        let first = at.sub(reach * across);
        for (i, v) in s[8 - reach..8 + reach].iter_mut().enumerate() {
            for (k, v) in v[..n].iter_mut().enumerate() {
                *v = (*first.add(i * across + k * along)).int() as i16;
            }
        }
    }
    let diff = |a: usize, b: usize| -> V { std::array::from_fn(|k| (s[a][k] - s[b][k]).abs()) };
    let (l, bl, th) = (limit << up, blimit << up, thresh << up);
    let mut mask = [0i16; 8];
    let mut hev = [0i16; 8];
    let (p10, q10) = (diff(6, 7), diff(9, 8));
    let near = [diff(4, 5), diff(5, 6), p10, q10, diff(10, 9), diff(11, 10)];
    let (pq0, pq1) = (diff(7, 8), diff(6, 9));
    for k in 0..8 {
        let m = near.iter().fold(0, |m, d| m.max(d[k]));
        mask[k] = -((m <= l && pq0[k] * 2 + pq1[k] / 2 <= bl) as i16);
        hev[k] = -((p10[k] > th || q10[k] > th) as i16);
    }
    mask[n..].fill(0);
    if mask == [0; 8] {
        return;
    }
    let one = 1 << up;
    let flat_over = |pairs: &[(usize, usize)]| -> V {
        std::array::from_fn(|k| -((pairs.iter().fold(0, |m, (a, b)| m.max((s[*a][k] - s[*b][k]).abs())) <= one) as i16))
    };
    let mut flat = [0i16; 8];
    let mut flat2 = [0i16; 8];
    if size > 0 {
        flat = flat_over(&[(6, 7), (9, 8), (5, 7), (10, 8), (4, 7), (11, 8)]);
        for k in 0..8 {
            flat[k] &= mask[k];
        }
        if size > 1 && flat != [0; 8] {
            flat2 = flat_over(&[(0, 7), (15, 8), (1, 7), (14, 8), (2, 7), (13, 8), (3, 7), (12, 8)]);
            for k in 0..8 {
                flat2[k] &= flat[k];
            }
        }
    }
    let mut out = s;
    let mut touched = 2;
    // narrow (8.8.5.2)
    {
        let (low, high) = (-(128i16 << up), (128i16 << up) - 1);
        let mid = 128i16 << up;
        for k in 0..8 {
            let (ps1, ps0, qs0, qs1) = (s[6][k] - mid, s[7][k] - mid, s[8][k] - mid, s[9][k] - mid);
            let f = (ps1 - qs1).clamp(low, high) & hev[k];
            let f = (f + 3 * (qs0 - ps0)).clamp(low, high) & mask[k] & !flat[k];
            let f1 = (f + 4).min(high) >> 3;
            let f2 = (f + 3).min(high) >> 3;
            let f3 = ((f1 + 1) >> 1) & !hev[k];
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
    if flat != [0; 8] {
        touched = 3;
        wide::<3>(&s, &mut |i, v| blend(&mut out[i], v, &flat));
        if flat2 != [0; 8] {
            touched = 7;
            wide::<7>(&s, &mut |i, v| blend(&mut out[i], v, &flat2));
        }
    }
    // SAFETY: by the caller.
    unsafe {
        let first = at.sub(touched * across);
        for (i, v) in out[8 - touched..8 + touched].iter().enumerate() {
            for (k, v) in v[..n].iter().enumerate() {
                *first.add(i * across + k * along) = P::new(*v as i32);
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
