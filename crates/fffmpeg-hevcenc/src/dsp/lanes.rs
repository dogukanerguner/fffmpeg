//! Kernels that compilers do not find vectors for, written once for registers made of one or two lanes
//! of eight 16-bit words. Nothing crosses from one lane to the other, as AVX2 wants it: two lanes are two
//! blocks side by side. Tests run them with lanes in plain code, on every processor.
use super::{scalar, smoothed, Edge, Px};
use fffmpeg_hevc::kernels::{Edges, DCT};

/// SAFETY of all methods: the processor has the instructions, and pointers lead to as much as is read or
/// written.
pub trait Lanes: Copy {
    /// Words in all lanes: 8 or 16.
    const WIDTH: usize;
    unsafe fn load<P: Px>(p: *const P) -> Self;
    unsafe fn words(p: *const i16) -> Self;
    /// Each lane to `p`, and `gap` behind the one before.
    unsafe fn store(self, p: *mut i16, gap: usize);
    unsafe fn all(v: i16) -> Self;
    /// Pairs of words, `a` first.
    unsafe fn pairs(a: i16, b: i16) -> Self;
    unsafe fn int(v: i32) -> Self;
    unsafe fn add(self, b: Self) -> Self;
    unsafe fn sub(self, b: Self) -> Self;
    unsafe fn and(self, b: Self) -> Self;
    unsafe fn abs(self) -> Self;
    unsafe fn max(self, b: Self) -> Self;
    /// -1 where it is greater.
    unsafe fn above(self, b: Self) -> Self;
    unsafe fn same(self, b: Self) -> Self;
    unsafe fn any(self) -> bool;
    /// Interleaves the lower and the upper halves of lanes, by words, pairs of them, and four.
    unsafe fn zip(self, b: Self) -> (Self, Self);
    unsafe fn zip2(self, b: Self) -> (Self, Self);
    unsafe fn zip4(self, b: Self) -> (Self, Self);
    /// Products of words, added in pairs to 32 bits.
    unsafe fn dot(self, b: Self) -> Self;
    unsafe fn add32(self, b: Self) -> Self;
    /// |a - b| of 32 bits.
    unsafe fn apart32(self, b: Self) -> Self;
    unsafe fn down32(self, by: u32) -> Self;
    /// 32 bits to 16, limited: those of `self`, then of `b`, by lane.
    unsafe fn pack(self, b: Self) -> Self;
    unsafe fn sum32(self) -> i32;
    /// `(a * b + 0x4000) >> 15`.
    unsafe fn part(self, b: Self) -> Self;
    /// Each lane from a pointer of its own, or each half of them.
    unsafe fn each(p: &[*const i16]) -> Self;
    unsafe fn each4(p: &[*const i16]) -> Self;
}

#[inline(always)]
unsafe fn cross<V: Lanes>(a: V, b: V) -> (V, V) {
    unsafe { (a.add(b), a.sub(b)) }
}

/// The Hadamard transform of the columns.
#[inline(always)]
unsafe fn down<V: Lanes>(r: [V; 8]) -> [V; 8] {
    unsafe {
        let ((a, e), (b, f)) = (cross(r[0], r[4]), cross(r[1], r[5]));
        let ((c, g), (d, h)) = (cross(r[2], r[6]), cross(r[3], r[7]));
        let ((a, c), (b, d), (e, g), (f, h)) = (cross(a, c), cross(b, d), cross(e, g), cross(f, h));
        let ((a, b), (c, d), (e, f), (g, h)) = (cross(a, b), cross(c, d), cross(e, f), cross(g, h));
        [a, b, c, d, e, f, g, h]
    }
}

/// Half the sum of absolute values after the transform of the rows, by pairs. Interleaving turns the number
/// of a word by one bit, so that each stage finds its partners in the same places; and as
/// |a + b| + |a - b| is twice the larger one of |a| and |b|, 16 bits are enough for samples of 10.
#[inline(always)]
unsafe fn across<V: Lanes>(r: [V; 8]) -> V {
    unsafe {
        let one = V::all(1);
        let mut s = V::all(0);
        for i in [0, 2, 4, 6] {
            let (a, b) = r[i].zip(r[i + 1]);
            let (a, b) = cross(a, b);
            let (a, b) = a.zip(b);
            let (a, b) = cross(a, b);
            let (a, b) = a.zip(b);
            s = s.add32(a.abs().max(b.abs()).dot(one));
        }
        s
    }
}

/// Is there a value beyond 10 bits?
#[inline(always)]
unsafe fn large<V: Lanes>(r: &[V; 8]) -> bool {
    unsafe {
        let mut m = r[0].abs();
        for v in &r[1..] {
            m = m.max(v.abs());
        }
        m.above(V::all(1023)).any()
    }
}

/// The sum for blocks of differences of 8x8, one by lane; none if they are too large for 16 bits, which
/// those of 8 bits cannot be. (Each is rounded by itself, which sums of both cannot be.)
#[inline(always)]
pub unsafe fn satd_of<V: Lanes>(r: [V; 8], eight: bool) -> Option<u32> {
    unsafe {
        if !eight && large(&r) {
            return None;
        }
        Some(halves(across(down(r))))
    }
}

/// Blocks of 8x8 side by side, one by lane.
#[inline(always)]
pub unsafe fn satd8<V: Lanes, P: Px>(a: *const P, sa: usize, b: *const P, sb: usize) -> u32 {
    unsafe {
        let mut r = [V::all(0); 8];
        for (y, r) in r.iter_mut().enumerate() {
            *r = V::load(a.add(y * sa)).sub(V::load(b.add(y * sb)));
        }
        match satd_of(r, P::EIGHT) {
            Some(s) => s,
            None => (0..V::WIDTH).step_by(8).map(|x| scalar::satd8(a.add(x), sa, b.add(x), sb)).sum(),
        }
    }
}

/// `(sum + 1) >> 1` of each lane, added up.
#[inline(always)]
unsafe fn halves<V: Lanes>(s: V) -> u32 {
    unsafe { (halves4(s).sum32() / 4) as u32 }
}

/// `(sum + 1) >> 1` of each lane, in all four places.
#[inline(always)]
unsafe fn halves4<V: Lanes>(s: V) -> V {
    unsafe { total(s).add32(V::int(1)).down32(1) }
}

/// What [`satd8`] gives for all blocks of `w` x `h` samples of 8 bits; there is only one sum at the end.
#[inline(always)]
pub unsafe fn satd8_bytes<V: Lanes, P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    unsafe {
        let mut sum = V::all(0);
        for y in (0..h).step_by(8) {
            for x in (0..w).step_by(V::WIDTH) {
                let (a, b) = (a.add(y * sa + x), b.add(y * sb + x));
                let mut r = [V::all(0); 8];
                for (y, r) in r.iter_mut().enumerate() {
                    *r = V::load(a.add(y * sa)).sub(V::load(b.add(y * sb)));
                }
                sum = sum.add32(halves4(across(down(r))));
            }
        }
        (sum.sum32() / 4) as u32
    }
}

/// The sum of the four numbers of each lane, in all four places.
#[inline(always)]
unsafe fn total<V: Lanes>(s: V) -> V {
    unsafe {
        let (a, b) = s.zip4(s);
        let s = a.add32(b);
        let (a, b) = s.zip2(s).0.zip4(s.zip2(s).0);
        a.add32(b)
    }
}

#[inline(always)]
pub unsafe fn satd<V: Lanes, W: Lanes, P: Px>(
    a: *const P,
    sa: usize,
    b: *const P,
    sb: usize,
    w: usize,
    h: usize,
) -> u32 {
    let (w8, h8) = (w & !7, h & !7);
    let mut sum = 0;
    unsafe {
        for y in (0..h8).step_by(8) {
            let (a, b) = (a.add(y * sa), b.add(y * sb));
            let mut x = 0;
            while x + W::WIDTH <= w8 {
                sum += satd8::<W, P>(a.add(x), sa, b.add(x), sb);
                x += W::WIDTH;
            }
            while x < w8 {
                sum += satd8::<V, P>(a.add(x), sa, b.add(x), sb);
                x += 8;
            }
        }
        // what is beside blocks of 8x8
        if w8 < w && h8 > 0 {
            sum += scalar::satd(a.add(w8), sa, b.add(w8), sb, w - w8, h8);
        }
        if h8 < h {
            sum += scalar::satd(a.add(h8 * sa), sa, b.add(h8 * sb), sb, w, h - h8);
        }
    }
    sum
}

/// The texture of blocks of 8x8 side by side: four times that of each lane in all its places.
#[inline(always)]
unsafe fn texture8<V: Lanes, P: Px>(a: *const P, sa: usize) -> Option<V> {
    unsafe {
        let mut r = [V::all(0); 8];
        for (y, r) in r.iter_mut().enumerate() {
            *r = V::load(a.add(y * sa));
        }
        if !P::EIGHT && large(&r) {
            return None;
        }
        let r = down(r);
        // (the first coefficient, the sum of all samples, is that of the sums of the columns)
        let (s, first) = (across(r), r[0].dot(V::all(-1)));
        let s = s.add32(s).add32(first);
        Some(total(s).add32(V::int(2)).down32(2))
    }
}

#[inline(always)]
pub unsafe fn texture<V: Lanes, P: Px>(a: *const P, sa: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    for (y, x) in (0..h / 8).flat_map(|y| (0..w / V::WIDTH).map(move |x| (y * 8, x * V::WIDTH))) {
        unsafe {
            let a = a.add(y * sa + x);
            sum += match texture8::<V, P>(a, sa) {
                Some(s) => (s.sum32() / 4) as u32,
                None => scalar::texture(a, sa, V::WIDTH, 8),
            };
        }
    }
    sum
}

#[inline(always)]
pub unsafe fn psy<V: Lanes, P: Px>(a: *const P, sa: usize, b: *const P, sb: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    for (y, x) in (0..h / 8).flat_map(|y| (0..w / V::WIDTH).map(move |x| (y * 8, x * V::WIDTH))) {
        unsafe {
            let (a, b) = (a.add(y * sa + x), b.add(y * sb + x));
            sum += match (texture8::<V, P>(a, sa), texture8::<V, P>(b, sb)) {
                (Some(p), Some(q)) => (p.apart32(q).sum32() / 4) as u32,
                _ => scalar::psy(a, sa, b, sb, V::WIDTH, 8),
            };
        }
    }
    sum
}

// ---- intra prediction

const ANGLE: [i32; 35] = [
    0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5,
    9, 13, 17, 21, 26, 32,
];
const INVERSE_ANGLE: [i32; 15] =
    [-4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096];
/// 32ths for [`Lanes::part`].
static PARTS: [[i16; 8]; 32] = {
    let mut t = [[0; 8]; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = [(i as i16) << 10; 8];
        i += 1;
    }
    t
};

/// Room before the corner in a line of samples.
const ZERO: usize = 40;
type Line = [i16; ZERO + 80];

/// A mode as rows: each lies between the samples that begin at a place and those one behind them.
struct Rows {
    from: [*const i16; 32],
    part: [usize; 32],
    /// The samples around the block, if this mode changes them, or whole rows.
    line: [i16; 16 * 32],
}

/// The costs of the modes from 2 on, for samples of up to 10 bits: as vertical ones, those of the others
/// with the block turned round. Small blocks for several modes at once.
#[inline(always)]
pub unsafe fn angular_costs<O: Lanes, V: Lanes, P: Px>(
    a: *const P,
    sa: usize,
    plain: &Edges,
    smooth: &Edges,
    log2: u32,
    modes: u64,
    depth: u32,
    costs: &mut [u32; 35],
) {
    let n = 1usize << log2;
    let max = (1 << depth) - 1;
    // the block and the same turned round
    let mut blocks = std::mem::MaybeUninit::<[[i16; 1024]; 2]>::uninit();
    let blocks: [*mut i16; 2] = [blocks.as_mut_ptr().cast(), unsafe { blocks.as_mut_ptr().cast::<i16>().add(1024) }];
    // SAFETY: the block by the caller; the others have room for it.
    unsafe {
        if n == 4 {
            for (y, x) in (0..16).map(|i| (i / 4, i % 4)) {
                let v = (*a.add(y * sa + x)).wide();
                *blocks[0].add(y * 4 + x) = v;
                *blocks[1].add(x * 4 + y) = v;
            }
        } else {
            for (by, bx) in (0..n * n / 64).map(|i| (i / (n / 8) * 8, i % (n / 8) * 8)) {
                let mut r = [O::all(0); 8];
                for (y, r) in r.iter_mut().enumerate() {
                    *r = O::load(a.add((by + y) * sa + bx));
                    r.store(blocks[0].add((by + y) * n + bx), 0);
                }
                for (i, v) in turn(r).into_iter().enumerate() {
                    v.store(blocks[1].add((bx + i) * n + by), 0);
                }
            }
        }
    }
    let line = |e: &[u16; 129]| {
        let mut l: Line = [0; ZERO + 80];
        for (l, e) in l[ZERO..].iter_mut().zip(&e[..=2 * n]) {
            *l = *e as i16;
        }
        l
    };
    // left and top samples, as they are and smoothed
    let lines = [line(&plain.left), line(&plain.top), line(&smooth.left), line(&smooth.top)];
    // SAFETY: any bits are numbers, and pointers are only followed after they have been set.
    let mut rows = std::mem::MaybeUninit::<[Rows; 4]>::uninit();
    let rows = unsafe { &mut *rows.as_mut_ptr() };
    let at_once = (V::WIDTH / n).max(1);
    let mut list = (2..35usize).filter(|m| modes >> m & 1 != 0);
    loop {
        let (mut which, mut count) = ([0; 4], 0);
        for m in list.by_ref().take(at_once) {
            which[count] = m;
            count += 1;
        }
        if count == 0 {
            break;
        }
        for (i, r) in rows[..at_once].iter_mut().enumerate() {
            // (places that are left over do the last mode again)
            let m = which[i.min(count - 1)];
            which[i] = m;
            let vertical = m >= 18;
            let s = smoothed(log2, m as u8);
            let l = &lines[s as usize * 2 + vertical as usize];
            let e = if s { smooth } else { plain };
            let side = if vertical { &e.left } else { &e.top };
            let angle = ANGLE[m];
            if angle == 0 && n < 32 {
                // the first sample of each row is smoothed
                for j in 0..n {
                    let to = &mut r.line[j * 32..][..17];
                    to.copy_from_slice(&l[ZERO + 1..][..17]);
                    let v = l[ZERO + 1] as i32 + ((side[j + 1] as i32 - side[0] as i32) >> 1);
                    to[0] = v.clamp(0, max) as i16;
                    (r.from[j], r.part[j]) = (to.as_ptr(), 0);
                }
                continue;
            }
            let base = if angle < 0 {
                r.line[ZERO..ZERO + 48].copy_from_slice(&l[ZERO..ZERO + 48]);
                let inverse = INVERSE_ANGLE[m - 11];
                for x in (n as i32 * angle) >> 5..0 {
                    r.line[(ZERO as i32 + x) as usize] = side[((x * inverse + 128) >> 8) as usize] as i16;
                }
                r.line.as_ptr()
            } else {
                l.as_ptr()
            };
            for j in 0..n {
                let at = (j as i32 + 1) * angle;
                // (from `n` before the corner to `n + 1` behind it, which lines have room for)
                r.from[j] = base.wrapping_offset(ZERO as isize + 1 + (at >> 5) as isize);
                r.part[j] = (at & 31) as usize;
            }
        }
        let block = |i: usize| blocks[(which[i] < 18) as usize].cast_const();
        // SAFETY: rows end at most 16 samples behind what was written, in lines and blocks.
        unsafe {
            let between = |p: V, q: V, f: V| p.add(q.sub(p).part(f));
            if n >= 16 {
                let (b, r) = (block(0), &rows[0]);
                let mut sum = 0;
                for (y, x) in (0..n / 8).flat_map(|y| (0..n / V::WIDTH).map(move |x| (y * 8, x * V::WIDTH))) {
                    let mut d = [V::all(0); 8];
                    for (i, d) in d.iter_mut().enumerate() {
                        let p = r.from[y + i].add(x);
                        let f = V::all((r.part[y + i] as i16) << 10);
                        *d = V::words(b.add((y + i) * n + x)).sub(between(V::words(p), V::words(p.add(1)), f));
                    }
                    sum += satd_of(d, true).unwrap_or(0);
                }
                costs[which[0]] = sum;
                continue;
            }
            let mut d = [V::all(0); 8];
            for (j, d) in d[..n].iter_mut().enumerate() {
                let mut ps = [[std::ptr::null(); 4]; 4];
                for i in 0..at_once {
                    let (r, p) = (&rows[i], rows[i].from[j]);
                    (ps[0][i], ps[1][i]) = (p, p.add(1));
                    (ps[2][i], ps[3][i]) = (PARTS[r.part[j]].as_ptr(), block(i).add(j * n));
                }
                let [p, q, f, b] = if n == 8 { ps.map(|p| V::each(&p)) } else { ps.map(|p| V::each4(&p)) };
                *d = b.sub(between(p, q, f));
            }
            let mut s = [0i32; 8];
            let to = s.as_mut_ptr().cast::<i16>();
            if n == 8 {
                let v = total(across(down(d))).add32(V::int(1)).down32(1);
                v.store(to, 8);
                for i in 0..at_once {
                    costs[which[i]] = s[4 * i] as u32;
                }
            } else {
                satd4([d[0], d[1], d[2], d[3]]).store(to, 8);
                for i in 0..at_once {
                    costs[which[i]] = (s[2 * i] + s[2 * i + 1]) as u32;
                }
            }
        }
    }
}

/// Blocks of differences of 4x4, two by lane: the cost of each in two parts. For up to 12 bits.
#[inline(always)]
unsafe fn satd4<V: Lanes>(r: [V; 4]) -> V {
    unsafe {
        let ((a, c), (b, d)) = (cross(r[0], r[2]), cross(r[1], r[3]));
        let ((a, b), (c, d)) = (cross(a, b), cross(c, d));
        across4(a, b).add32(across4(c, d)).down32(1)
    }
}

/// The sum of absolute values after the transform of two rows of each block.
#[inline(always)]
unsafe fn across4<V: Lanes>(a: V, b: V) -> V {
    unsafe {
        let (l, h) = a.zip2(b);
        let (a, b) = l.zip4(h);
        let (a, b) = cross(a, b);
        twice_larger(a).add32(twice_larger(b))
    }
}

/// |a + b| + |a - b| of pairs of words, which is |a| + |b| + ||a| - |b||.
#[inline(always)]
unsafe fn twice_larger<V: Lanes>(v: V) -> V {
    unsafe {
        let v = v.abs();
        v.dot(V::all(1)).add32(v.dot(V::pairs(1, -1)).apart32(V::all(0)))
    }
}

/// Turns blocks of 8x8 words round their diagonals, one by lane.
#[inline(always)]
unsafe fn turn<V: Lanes>(r: [V; 8]) -> [V; 8] {
    unsafe {
        let ((a, b), (c, d)) = (r[0].zip(r[1]), r[2].zip(r[3]));
        let ((e, f), (g, h)) = (r[4].zip(r[5]), r[6].zip(r[7]));
        let ((a, b), (c, d)) = (a.zip2(c), b.zip2(d));
        let ((e, f), (g, h)) = (e.zip2(g), f.zip2(h));
        let ((a, b), (c, d), (e, f), (g, h)) = (a.zip4(e), b.zip4(f), c.zip4(g), d.zip4(h));
        [a, b, c, d, e, f, g, h]
    }
}

/// A pass of the forward transform whose sums fit into 16 bits: the columns of `src` become rows.
#[inline(always)]
unsafe fn pass<V: Lanes, const N: usize>(src: *const i16, stride: usize, shift: u32, out: *mut i16) {
    unsafe {
        let round = V::int(1 << (shift - 1));
        let zero = V::all(0);
        for c in (0..N).step_by(V::WIDTH) {
            let mut v = [zero; N];
            for (y, v) in v.iter_mut().enumerate() {
                *v = V::words(src.add(y * stride + c));
            }
            let mut rows = [zero; N];
            let (mut n, mut unit) = (N, 1);
            while n > 2 {
                let mut odd = [(zero, zero); 8];
                for y in 0..n / 2 {
                    let (a, b) = (v[y], v[n - 1 - y]);
                    v[y] = a.add(b);
                    // (the differences, and then pairs of them)
                    v[n - 1 - y] = a.sub(b);
                }
                for y in 0..n / 4 {
                    odd[y] = v[n - 1 - 2 * y].zip(v[n - 2 - 2 * y]);
                }
                for k in (1..n).step_by(2) {
                    let f = &DCT[k * unit * (32 / N)];
                    let (mut l, mut h) = (round, round);
                    for y in 0..n / 4 {
                        let f = V::pairs(f[2 * y], f[2 * y + 1]);
                        l = l.add32(odd[y].0.dot(f));
                        h = h.add32(odd[y].1.dot(f));
                    }
                    rows[k * unit] = l.down32(shift).pack(h.down32(shift));
                }
                (n, unit) = (n / 2, unit * 2);
            }
            let (l, h) = v[0].zip(v[1]);
            for (k, f) in [(0, V::pairs(64, 64)), (unit, V::pairs(64, -64))] {
                rows[k] = l.dot(f).add32(round).down32(shift).pack(h.dot(f).add32(round).down32(shift));
            }
            for r in (0..N).step_by(8) {
                let mut t = [zero; 8];
                t.copy_from_slice(&rows[r..r + 8]);
                for (i, v) in turn(t).into_iter().enumerate() {
                    v.store(out.add((c + i) * N + r), 8 * N);
                }
            }
        }
    }
}

/// The transform of `N` (8 to 32), or none if the numbers are too large for 16 bits on the way.
#[inline(always)]
pub unsafe fn dct<V: Lanes, const N: usize>(
    r: *const i16,
    stride: usize,
    out: *mut i16,
    log2: u32,
    depth: u32,
) -> bool {
    if depth > 10 {
        return false;
    }
    let mut t = std::mem::MaybeUninit::<[i16; 1024]>::uninit();
    let t: *mut i16 = t.as_mut_ptr().cast();
    unsafe {
        pass::<V, N>(r, stride, log2 + depth - 9, t);
        let mut most = V::all(0);
        for i in (0..N * N).step_by(V::WIDTH) {
            let v = V::words(t.add(i));
            // (the least number has no opposite)
            most = most.max(v).max(V::all(-1).sub(v));
        }
        if most.above(V::all(2046)).any() {
            return false;
        }
        pass::<V, N>(t, N, log2 + 6, out);
    }
    true
}

/// A transform of 4x4 with the matrix `m`; one lane.
#[inline(always)]
pub unsafe fn small<V: Lanes>(r: *const i16, stride: usize, out: *mut i16, m: &[[i16; 4]; 4], depth: u32) {
    unsafe {
        let mut x = [0i16; 16];
        for y in 0..4 {
            std::ptr::copy_nonoverlapping(r.add(y * stride), x.as_mut_ptr().add(4 * y), 4);
        }
        let (mut a, mut b) = (V::words(x.as_ptr()), V::words(x.as_ptr().add(8)));
        for shift in [depth - 7, 8] {
            // the two halves interleaved
            let turn = |a: V| {
                let (l, h) = a.zip4(a);
                l.zip(h).0
            };
            let (p, q) = (turn(a), turn(b));
            let mut s = [p; 4];
            for (s, m) in s.iter_mut().zip(m) {
                let v = p.dot(V::pairs(m[0], m[1])).add32(q.dot(V::pairs(m[2], m[3])));
                *s = v.add32(V::int(1 << shift >> 1)).down32(shift);
            }
            // four columns of each coefficient to four coefficients of each column
            let (l, h) = (s[0].pack(s[1]), s[2].pack(s[3]));
            let (l, h) = (turn(l), turn(h));
            (a, b) = l.zip2(h);
        }
        a.store(out, 0);
        b.store(out.add(8), 0);
    }
}

#[inline(always)]
pub unsafe fn sao_edge<V: Lanes, P: Px>(
    rec: *const P,
    sr: usize,
    org: *const P,
    so: usize,
    w: usize,
    h: usize,
    step: isize,
) -> Edge {
    let mut e = Edge::default();
    let wide = w - w % V::WIDTH;
    unsafe {
        let (zero, one) = (V::all(0), V::all(1));
        let (mut s, mut n) = ([zero; 4], [zero; 4]);
        for y in 0..h {
            for x in (0..wide).step_by(V::WIDTH) {
                let p = rec.add(y * sr + x);
                let (v, a, b) = (V::load(p), V::load(p.offset(-step)), V::load(p.offset(step)));
                let d = V::load(org.add(y * so + x)).sub(v);
                // -1, 0 or 1 each: below both is -2
                let k = a.above(v).sub(v.above(a)).add(b.above(v).sub(v.above(b)));
                for (i, want) in [-2, -1, 1, 2].into_iter().enumerate() {
                    let m = k.same(V::all(want));
                    s[i] = s[i].add32(d.and(m).dot(one));
                    n[i] = n[i].sub(m);
                }
            }
        }
        for i in 0..4 {
            (e.sum[i], e.count[i]) = (s[i].sum32(), n[i].dot(one).sum32() as u32);
        }
        if wide < w {
            let r = scalar::sao_edge(rec.add(wide), sr, org.add(wide), so, w - wide, h, step);
            for i in 0..4 {
                e.sum[i] += r.sum[i];
                e.count[i] += r.count[i];
            }
        }
    }
    e
}

/// Lanes in plain code.
#[cfg(test)]
pub mod plain {
    use super::{Lanes, Px};

    #[derive(Clone, Copy)]
    pub struct Plain<const L: usize>([[i16; 8]; L]);

    impl<const L: usize> Plain<L> {
        fn each(self, b: Self, f: impl Fn([i16; 8], [i16; 8]) -> [i16; 8]) -> Self {
            Plain(std::array::from_fn(|l| f(self.0[l], b.0[l])))
        }
        fn word(self, b: Self, f: impl Fn(i16, i16) -> i16) -> Self {
            self.each(b, |a, b| std::array::from_fn(|i| f(a[i], b[i])))
        }
        fn long(self, b: Self, f: impl Fn(i32, i32) -> i32) -> Self {
            self.each(b, |a, b| {
                let (a, b) = (longs(a), longs(b));
                shorts(std::array::from_fn(|i| f(a[i], b[i])))
            })
        }
        fn zipped(self, b: Self, n: usize) -> (Self, Self) {
            let half = |from: usize| {
                self.each(b, |a, b| {
                    std::array::from_fn(|i| if i / n % 2 == 0 { a } else { b }[from + i / (2 * n) * n + i % n])
                })
            };
            (half(0), half(4))
        }
    }
    fn longs(a: [i16; 8]) -> [i32; 4] {
        std::array::from_fn(|i| a[2 * i] as u16 as i32 | (a[2 * i + 1] as i32) << 16)
    }
    fn shorts(a: [i32; 4]) -> [i16; 8] {
        std::array::from_fn(|i| (a[i / 2] >> (16 * (i % 2))) as i16)
    }

    impl<const L: usize> Lanes for Plain<L> {
        const WIDTH: usize = 8 * L;
        unsafe fn load<P: Px>(p: *const P) -> Self {
            Plain(std::array::from_fn(|l| std::array::from_fn(|i| unsafe { *p.add(8 * l + i) }.wide())))
        }
        unsafe fn words(p: *const i16) -> Self {
            Plain(std::array::from_fn(|l| std::array::from_fn(|i| unsafe { *p.add(8 * l + i) })))
        }
        unsafe fn store(self, p: *mut i16, gap: usize) {
            for (l, v) in self.0.into_iter().enumerate() {
                unsafe { p.add(l * gap).cast::<[i16; 8]>().write_unaligned(v) }
            }
        }
        unsafe fn all(v: i16) -> Self {
            Plain([[v; 8]; L])
        }
        unsafe fn pairs(a: i16, b: i16) -> Self {
            Plain([[a, b, a, b, a, b, a, b]; L])
        }
        unsafe fn int(v: i32) -> Self {
            Plain([shorts([v; 4]); L])
        }
        unsafe fn add(self, b: Self) -> Self {
            self.word(b, i16::wrapping_add)
        }
        unsafe fn sub(self, b: Self) -> Self {
            self.word(b, i16::wrapping_sub)
        }
        unsafe fn and(self, b: Self) -> Self {
            self.word(b, |a, b| a & b)
        }
        unsafe fn abs(self) -> Self {
            self.word(self, |a, _| a.wrapping_abs())
        }
        unsafe fn max(self, b: Self) -> Self {
            self.word(b, i16::max)
        }
        unsafe fn above(self, b: Self) -> Self {
            self.word(b, |a, b| -((a > b) as i16))
        }
        unsafe fn same(self, b: Self) -> Self {
            self.word(b, |a, b| -((a == b) as i16))
        }
        unsafe fn any(self) -> bool {
            self.0.iter().flatten().any(|v| *v < 0)
        }
        unsafe fn zip(self, b: Self) -> (Self, Self) {
            self.zipped(b, 1)
        }
        unsafe fn zip2(self, b: Self) -> (Self, Self) {
            self.zipped(b, 2)
        }
        unsafe fn zip4(self, b: Self) -> (Self, Self) {
            self.zipped(b, 4)
        }
        unsafe fn dot(self, b: Self) -> Self {
            let f = |a: [i16; 8], b: [i16; 8], i: usize| a[i] as i32 * b[i] as i32;
            self.each(b, |a, b| shorts(std::array::from_fn(|i| f(a, b, 2 * i).wrapping_add(f(a, b, 2 * i + 1)))))
        }
        unsafe fn add32(self, b: Self) -> Self {
            self.long(b, i32::wrapping_add)
        }
        unsafe fn apart32(self, b: Self) -> Self {
            self.long(b, |a, b| (a - b).abs())
        }
        unsafe fn down32(self, by: u32) -> Self {
            self.long(self, |a, _| a >> by)
        }
        unsafe fn pack(self, b: Self) -> Self {
            self.each(b, |a, b| {
                let all = [longs(a), longs(b)];
                std::array::from_fn(|i| all[i / 4][i % 4].clamp(-32768, 32767) as i16)
            })
        }
        unsafe fn sum32(self) -> i32 {
            self.0.iter().flat_map(|l| longs(*l)).fold(0, i32::wrapping_add)
        }
        unsafe fn part(self, b: Self) -> Self {
            self.word(b, |a, b| ((a as i32 * b as i32 + 0x4000) >> 15) as i16)
        }
        unsafe fn each(p: &[*const i16]) -> Self {
            Plain(std::array::from_fn(|l| unsafe { p[l].cast::<[i16; 8]>().read_unaligned() }))
        }
        unsafe fn each4(p: &[*const i16]) -> Self {
            Plain(std::array::from_fn(|l| std::array::from_fn(|i| unsafe { *p[2 * l + i / 4].add(i % 4) })))
        }
    }
}
