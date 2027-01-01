//! The loop filter (section 8.8).
use crate::block::{Block, Grid, BLOCK_16X16, BLOCK_64X64, H8, W8};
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

    /// Those of a superblock that is one block without residual and inside the picture: its left and
    /// its upper side.
    fn sides(tx: u8, level: u8, (sx, sy): (usize, usize), row: usize, col: usize) -> Edges {
        let mut e = Edges::new();
        if level > 0 {
            let (w, h) = (8 >> sx, 8 >> sy);
            let size = tx.clamp(1, 2) as usize;
            e.levels[..h].fill([level; 8]);
            if col > 0 {
                e.down[size][..h].fill(1);
            }
            if row > 0 {
                e.across[size][0] = ((1u32 << w) - 1) as u8;
            }
        }
        e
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
                // SAFETY: inside the grid, in this row of superblocks, whose blocks are known.
                let b = unsafe { grid.at(row + r, col + c) };
                let w = W8[b.size as usize] as usize;
                let level = level(b);
                if level > 0 {
                    let tx = tx(b) as usize;
                    let size = tx.min(2);
                    let inside = w.min(grid.cols - col - c);
                    // (eight levels as one number; they are 0 before)
                    let levels = (u64::MAX >> (64 - 8 * inside) & level as u64 * 0x0101010101010101) << (8 * c);
                    e.levels[r] = (u64::from_le_bytes(e.levels[r]) | levels).to_le_bytes();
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
                // SAFETY: inside the grid, in this row of superblocks, whose blocks are known.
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
/// The superblock and 8 samples to the left and above in each plane are the caller's alone, and the blocks of
/// this row of superblocks are known and do not change.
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
        let b = grid.at(row, col);
        let inside = row + 8 <= grid.rows && col + 8 <= grid.cols;
        let whole = b.size == BLOCK_64X64 && b.is_inter() && b.skip && inside;
        for (plane, t) in planes.iter().enumerate() {
            let (sx, sy) = (t.sub.0 as usize, t.sub.1 as usize);
            // (both chroma planes have the same)
            match (plane, sx + sy) {
                (0, _) if whole => edges = Edges::sides(b.tx, level(b), (sx, sy), row, col),
                (1, _) if whole => edges = Edges::sides(b.uv_tx, level(b), (sx, sy), row, col),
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

#[cfg(target_arch = "aarch64")]
use crate::neon::Across as V;

/// Eight numbers along an edge.
#[cfg(not(target_arch = "aarch64"))]
#[derive(Clone, Copy)]
struct V([i16; 8]);

#[cfg(not(target_arch = "aarch64"))]
impl V {
    #[inline(always)]
    fn by(a: V, b: V, f: impl Fn(i16, i16) -> i16) -> V {
        let mut d = [0; 8];
        for k in 0..8 {
            d[k] = f(a.0[k], b.0[k]);
        }
        V(d)
    }
    fn all(v: i16) -> V {
        V([v; 8])
    }
    fn from(v: [i16; 8]) -> V {
        V(v)
    }
    fn array(self) -> [i16; 8] {
        self.0
    }
    #[inline(always)]
    fn add(self, o: V) -> V {
        V::by(self, o, i16::wrapping_add)
    }
    #[inline(always)]
    fn sub(self, o: V) -> V {
        V::by(self, o, i16::wrapping_sub)
    }
    #[inline(always)]
    fn diff(self, o: V) -> V {
        V::by(self, o, |a, b| (a - b).abs())
    }
    #[inline(always)]
    fn max(self, o: V) -> V {
        V::by(self, o, i16::max)
    }
    #[inline(always)]
    fn min(self, o: V) -> V {
        V::by(self, o, i16::min)
    }
    /// All bits where this is not more.
    #[inline(always)]
    fn up_to(self, o: V) -> V {
        V::by(self, o, |a, b| -((a <= b) as i16))
    }
    #[inline(always)]
    fn and(self, o: V) -> V {
        V::by(self, o, |a, b| a & b)
    }
    #[inline(always)]
    fn and_not(self, o: V) -> V {
        V::by(self, o, |a, b| a & !b)
    }
    fn none(self) -> bool {
        self.0 == [0; 8]
    }
    /// Divided by a power of two, rounded down.
    #[inline(always)]
    fn down<const BITS: i32>(self) -> V {
        V::by(self, self, |a, _| a >> BITS)
    }
    /// The same for numbers without a sign.
    #[inline(always)]
    fn down_unsigned<const BITS: i32>(self) -> V {
        V::by(self, self, |a, _| (a as u16 >> BITS) as i16)
    }
    /// Rows to columns.
    #[inline(always)]
    fn turned(r: [V; 8]) -> [V; 8] {
        let mut o = [V([0; 8]); 8];
        for i in 0..8 {
            for j in 0..8 {
                o[i].0[j] = r[j].0[i];
            }
        }
        o
    }
}

#[inline(always)]
unsafe fn load<P: Pixel>(at: *const P) -> V {
    // SAFETY: by the caller.
    let s = unsafe { *at.cast::<[P; 8]>() };
    let mut v = [0; 8];
    for k in 0..8 {
        v[k] = s[k].int() as i16;
    }
    V::from(v)
}

#[inline(always)]
unsafe fn store<P: Pixel>(at: *mut P, v: V) {
    let v = v.array();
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
    // eight samples across from the `first` on, seen from the eighth before the edge
    let read = |first: usize| -> [V; 8] {
        let mut eight = [V::all(0); 8];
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
            V::turned(eight)
        } else {
            eight
        }
    };
    let near = read(4);
    let [p3, p2, p1, p0, q0, q1, q2, q3] = near;
    let up = depth as u32 - 8;
    let of = |v: i16| V::all(v << up);
    let steps = p1.diff(p0).max(q1.diff(q0));
    let most = p3.diff(p2).max(p2.diff(p1)).max(steps).max(q2.diff(q1)).max(q3.diff(q2));
    let over = p0.diff(q0);
    let over = over.add(over).add(p1.diff(q1).down::<1>());
    let mask = most.up_to(of(limit)).and(over.up_to(of(blimit)));
    if mask.none() {
        return;
    }
    let calm = steps.up_to(of(thresh));
    let one = of(1);
    let mut flat = V::all(0);
    if size > 0 {
        let most = p2.diff(p0).max(q2.diff(q0)).max(p3.diff(p0)).max(q3.diff(q0)).max(steps);
        flat = most.up_to(one).and(mask);
    }
    let blend = |old: V, new: V, m: V| old.and_not(m).add(new.and(m));
    // narrow (8.8.5.2)
    let mut out = near;
    {
        let middle = of(128);
        let (low, high) = (V::all(-(128i16 << up)), V::all((128i16 << up) - 1));
        let clamp = |v: V| v.max(low).min(high);
        let (ps1, ps0, qs0, qs1) = (p1.sub(middle), p0.sub(middle), q0.sub(middle), q1.sub(middle));
        let d = qs0.sub(ps0);
        let f = clamp(ps1.sub(qs1)).and_not(calm);
        let f = clamp(f.add(d).add(d).add(d)).and(mask).and_not(flat);
        let f1 = f.add(V::all(4)).min(high).down::<3>();
        let f2 = f.add(V::all(3)).min(high).down::<3>();
        let f3 = f1.add(V::all(1)).down::<1>().and(calm);
        out[4] = clamp(qs0.sub(f1)).add(middle);
        out[3] = clamp(ps0.add(f2)).add(middle);
        out[5] = clamp(qs1.sub(f3)).add(middle);
        out[2] = clamp(ps1.add(f3)).add(middle);
    }
    // SAFETY (all of it): by the caller.
    unsafe {
        let write = |first: usize, v: [V; 8]| {
            if VERTICAL {
                for (i, r) in V::turned(v).into_iter().enumerate() {
                    store(at.add(i * stride).offset(first as isize - 8), r);
                }
            } else {
                for (i, r) in v.into_iter().enumerate() {
                    store(at.offset((first + i) as isize * stride as isize - 8 * stride as isize), r);
                }
            }
        };
        if !flat.none() {
            let eight = wide::<8>(&near);
            for i in 1..7 {
                out[i] = blend(out[i], eight[i], flat);
            }
            if size > 1 {
                let (a, b) = (read(0), read(8));
                let most = a[0].diff(p0).max(b[7].diff(q0)).max(a[1].diff(p0)).max(b[6].diff(q0));
                let most = most.max(a[2].diff(p0)).max(b[5].diff(q0)).max(a[3].diff(p0)).max(b[4].diff(q0));
                let flat2 = most.up_to(one).and(flat);
                if !flat2.none() {
                    let mut s = [V::all(0); 16];
                    s[..8].copy_from_slice(&a);
                    s[8..].copy_from_slice(&b);
                    let sixteen = wide::<16>(&s);
                    s[4..12].copy_from_slice(&out);
                    for i in 1..15 {
                        s[i] = blend(s[i], sixteen[i], flat2);
                    }
                    write(0, *s.first_chunk().unwrap());
                    write(8, *s.last_chunk().unwrap());
                    return;
                }
            }
        }
        write(4, out);
    }
}

/// 8.8.5.3 for `N` samples across an edge, of which the first and the last stay.
#[inline(always)]
fn wide<const N: usize>(s: &[V; N]) -> [V; N] {
    let t = N / 2 - 1;
    // sample `i + 1 - N`
    let at = |i: usize| s[(i + 1).saturating_sub(N).min(N - 1)];
    // the sum for the second sample, with half of what it is divided by (without a sign)
    let mut sum = V::all(N as i16 / 2);
    for j in N - t..=N + t {
        sum = sum.add(at(j));
    }
    let mut out = *s;
    for i in 1..N - 1 {
        let v = sum.add(s[i]);
        out[i] = if N == 8 { v.down_unsigned::<3>() } else { v.down_unsigned::<4>() };
        sum = sum.add(at(N + i + t)).sub(at(N + i - 1 - t));
    }
    out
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
