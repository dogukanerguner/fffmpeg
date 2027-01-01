//! Kernels that compilers do not find vectors for, written once for registers made of one or two lanes
//! of eight 16-bit words. Nothing crosses from one lane to the other, as AVX2 wants it: two lanes are two
//! blocks side by side. Tests run them with lanes in plain code, on every processor.
use super::{scalar, Edge, Px};
use fffmpeg_hevc::kernels::DCT;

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

/// Blocks of 8x8 side by side, one by lane. (Each is rounded by itself, which sums of both cannot be.)
#[inline(always)]
unsafe fn satd8<V: Lanes, P: Px>(a: *const P, sa: usize, b: *const P, sb: usize) -> u32 {
    unsafe {
        let mut r = [V::all(0); 8];
        for (y, r) in r.iter_mut().enumerate() {
            *r = V::load(a.add(y * sa)).sub(V::load(b.add(y * sb)));
        }
        if !P::EIGHT && large(&r) {
            return (0..V::WIDTH).step_by(8).map(|x| scalar::satd8(a.add(x), sa, b.add(x), sb)).sum();
        }
        halves(across(down(r)))
    }
}

/// `(sum + 1) >> 1` of each lane, added up.
#[inline(always)]
unsafe fn halves<V: Lanes>(s: V) -> u32 {
    unsafe { (total(s).add32(V::int(1)).down32(1).sum32() / 4) as u32 }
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
    }
}
