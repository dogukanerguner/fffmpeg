//! A deflate (RFC 1951) compressor.
//!
//! Data is compressed in one piece. Matches come from hash chains over the last 32 KiB with
//! one step of lazy evaluation, compared eight bytes at a time; every block gets its own
//! Huffman codes, or is stored or takes the fixed codes where that is smaller.

const WINDOW: usize = 32768;
const MAX_MATCH: usize = 258;
/// Literals and matches of a block.
const BLOCK_SYMBOLS: usize = 20_000;
const HASH_BITS: u32 = 15;
const HASH3_BITS: u32 = 13;
/// Matches of three bytes are only worth it when they are near.
const NEAR: u32 = 4096;
const END: usize = 256;

/// How hard to look for matches.
#[derive(Clone, Copy)]
struct Effort {
    /// Candidates looked at per position.
    depth: u32,
    /// A match this long is taken without looking further.
    nice: usize,
    /// Look whether the next position has a better match.
    lazy: bool,
}

const EFFORTS: [Effort; 9] = [
    Effort { depth: 2, nice: 16, lazy: false },
    Effort { depth: 5, nice: 24, lazy: false },
    Effort { depth: 8, nice: 32, lazy: true },
    Effort { depth: 14, nice: 64, lazy: true },
    Effort { depth: 24, nice: 96, lazy: true },
    Effort { depth: 48, nice: 130, lazy: true },
    Effort { depth: 100, nice: 200, lazy: true },
    Effort { depth: 250, nice: 258, lazy: true },
    Effort { depth: 800, nice: 258, lazy: true },
];

/// Literals, then a match (of length zero at the end of a block).
#[derive(Clone, Copy)]
struct Step {
    literals: u32,
    len: u16,
    /// Distance less one.
    back: u16,
}

pub(crate) struct Compressor {
    level: u8,
    huffman_only: bool,
    /// Where the last string with a hash was, and for every position of the window where the
    /// one before it was. Positions count on from one call to the next.
    head: Vec<u32>,
    head3: Vec<u32>,
    prev: Vec<u32>,
    base: u32,
    steps: Vec<Step>,
}

/// Symbol, extra bits and base of every match length less three.
const LENGTHS: [(u16, u8, u8); 256] = {
    let mut t = [(0, 0, 0); 256];
    let (mut code, mut len) = (0, 0usize);
    while code < 28 {
        let extra = if code < 8 { 0 } else { code / 4 - 1 };
        let mut k = 0;
        while k < 1 << extra && len < 256 {
            t[len] = (257 + code as u16, extra as u8, k as u8);
            len += 1;
            k += 1;
        }
        code += 1;
    }
    t[255] = (285, 0, 0);
    t
};

/// Symbol of a distance less one.
#[inline(always)]
fn distance_symbol(back: u32) -> (usize, u32) {
    if back < 4 {
        return (back as usize, 0);
    }
    let top = 31 - back.leading_zeros();
    ((2 * top + (back >> (top - 1) & 1)) as usize, top - 1)
}

#[inline(always)]
fn word(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
}

/// How many bytes at `a` and `b` are the same, at most `most`.
#[inline(always)]
fn common(d: &[u8], a: usize, b: usize, most: usize) -> usize {
    let mut n = 0;
    while n + 8 <= most {
        let x = u64::from_le_bytes(d[a + n..a + n + 8].try_into().unwrap())
            ^ u64::from_le_bytes(d[b + n..b + n + 8].try_into().unwrap());
        if x != 0 {
            return n + x.trailing_zeros() as usize / 8;
        }
        n += 8;
    }
    while n < most && d[a + n] == d[b + n] {
        n += 1;
    }
    n
}

impl Compressor {
    /// `level` 0 (stored) to 9; `huffman_only`: no matches.
    pub(crate) fn new(level: u8, huffman_only: bool) -> Compressor {
        let size = |bits: u32| if huffman_only || level == 0 { 0 } else { 1usize << bits };
        Compressor {
            level: level.min(9),
            huffman_only,
            head: vec![0; size(HASH_BITS)],
            head3: vec![0; size(HASH3_BITS)],
            prev: vec![0; size(15)],
            base: WINDOW as u32 + 1,
            steps: Vec::new(),
        }
    }

    /// Appends `data` as a run of blocks to `out`. Without `finish` they end on a byte (sync
    /// flush), and the output of another call can follow.
    pub(crate) fn compress(&mut self, data: &[u8], finish: bool, out: &mut Vec<u8>) {
        let mut w = Bits { bits: 0, n: 0, out };
        if self.level == 0 {
            stored(&mut w, data, finish);
        } else if self.huffman_only {
            let mut blocks = data.chunks(2 * BLOCK_SYMBOLS).peekable();
            while let Some(b) = blocks.next() {
                self.steps.clear();
                self.steps.push(Step { literals: b.len() as u32, len: 0, back: 0 });
                block(&mut w, b, &self.steps, finish && blocks.peek().is_none());
            }
        } else {
            self.matches(data, finish, &mut w);
        }
        if finish && data.is_empty() {
            // an empty block with the fixed codes
            w.put(0b011, 3);
            w.put(0, 7);
        }
        if !finish {
            w.put(0, 3);
        }
        w.align();
        if !finish {
            w.out.extend_from_slice(&[0, 0, 0xFF, 0xFF]);
        }
    }

    fn matches(&mut self, d: &[u8], finish: bool, w: &mut Bits<'_>) {
        let n = d.len();
        if n as u64 + self.base as u64 + 2 * WINDOW as u64 > u32::MAX as u64 {
            self.head.fill(0);
            self.head3.fill(0);
            self.base = WINDOW as u32 + 1;
        }
        let effort = EFFORTS[self.level as usize - 1];
        let mut chains =
            Chains { d, base: self.base, head: &mut self.head, head3: &mut self.head3, prev: &mut self.prev };
        self.steps.clear();
        // Where the block and the current run of literals began, and the symbols before it.
        let (mut start, mut run, mut symbols) = (0, 0, 0);
        let mut at = 0;
        while at < n {
            let (mut len, mut back) = chains.find(at, 2, effort);
            if len < 3 {
                at += 1;
            } else {
                let (mut begin, mut seen) = (at, at + 1);
                while effort.lazy && len < effort.nice && seen < n {
                    let (l, b) = chains.find(seen, len - 1, effort);
                    seen += 1;
                    // One more byte is worth more than a few bits of distance.
                    let gain = 4 * (l as i32 - len as i32) + (back + 1).ilog2() as i32 - (b + 1).ilog2() as i32;
                    if l < 3 || gain <= 2 {
                        break;
                    }
                    (begin, len, back) = (seen - 1, l, b);
                }
                self.steps.push(Step { literals: (begin - run) as u32, len: len as u16, back: back as u16 });
                symbols += begin - run + 1;
                at = begin + len;
                if self.level <= 6 && at - seen > 32 {
                    // What repeats inside a long match is found from its ends.
                    (seen..seen + 16).chain(at - 16..at).for_each(|p| chains.insert(p));
                } else {
                    (seen..at).for_each(|p| chains.insert(p));
                }
                run = at;
            }
            if symbols + (at - run) >= BLOCK_SYMBOLS && at < n {
                self.steps.push(Step { literals: (at - run) as u32, len: 0, back: 0 });
                block(w, &d[start..at], &self.steps, false);
                self.steps.clear();
                (start, run, symbols) = (at, at, 0);
            }
        }
        if start < n {
            self.steps.push(Step { literals: (n - run) as u32, len: 0, back: 0 });
            block(w, &d[start..], &self.steps, finish);
        }
        self.base += (n + WINDOW + 1) as u32;
    }
}

struct Chains<'a> {
    d: &'a [u8],
    base: u32,
    head: &'a mut [u32],
    head3: &'a mut [u32],
    prev: &'a mut [u32],
}

impl Chains<'_> {
    /// Puts position `at` into the chains; the newest one before it with the same four bytes
    /// and the same three.
    #[inline(always)]
    fn enter(&mut self, at: usize) -> Option<(u32, u32)> {
        if at + 4 > self.d.len() {
            return None;
        }
        let v = word(self.d, at);
        let pos = self.base + at as u32;
        let h = (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize;
        let h3 = ((v << 8).wrapping_mul(0x9E37_79B1) >> (32 - HASH3_BITS)) as usize;
        let old = std::mem::replace(&mut self.head[h], pos);
        let old3 = std::mem::replace(&mut self.head3[h3], pos);
        self.prev[pos as usize % WINDOW] = old;
        Some((old, old3))
    }

    #[inline(always)]
    fn insert(&mut self, at: usize) {
        self.enter(at);
    }

    /// The best match for `at` that is longer than `best` (which is at least 2), and its
    /// distance less one; length 0 if there is none. Also puts `at` into the chains.
    #[inline(always)]
    fn find(&mut self, at: usize, mut best: usize, effort: Effort) -> (usize, u32) {
        let Some((mut old, old3)) = self.enter(at) else { return (0, 0) };
        let d = self.d;
        let pos = self.base + at as u32;
        let most = (d.len() - at).min(MAX_MATCH);
        let v = word(d, at);
        let mut found = (0, 0);
        if best < 3 && pos - old3 <= NEAR {
            let from = (old3 - self.base) as usize;
            if (word(d, from) ^ v) << 8 == 0 {
                best = common(d, from, at, most);
                found = (best, pos - old3 - 1);
            }
        }
        let mut depth = effort.depth;
        while pos - old <= WINDOW as u32 && depth > 0 && best < effort.nice.min(most) {
            let from = (old - self.base) as usize;
            // The four bytes that end one behind the best so far, then the first four.
            let k = best.max(3) - 3;
            if word(d, from + k) == word(d, at + k) && word(d, from) == v {
                let len = common(d, from, at, most);
                if len > best {
                    best = len;
                    found = (len, pos - old - 1);
                }
            }
            old = self.prev[old as usize % WINDOW];
            depth -= 1;
        }
        found
    }
}

struct Bits<'a> {
    bits: u64,
    /// Number of bits that wait in `bits`, below 8 between the calls.
    n: u32,
    out: &'a mut Vec<u8>,
}

impl Bits<'_> {
    /// At most 56 bits.
    #[inline(always)]
    fn put(&mut self, bits: u64, n: u32) {
        self.bits |= bits << self.n;
        self.n += n;
        let bytes = self.n / 8;
        self.out.extend_from_slice(&self.bits.to_le_bytes()[..bytes as usize]);
        self.bits = if bytes == 8 { 0 } else { self.bits >> (8 * bytes) };
        self.n %= 8;
    }

    fn align(&mut self) {
        if self.n > 0 {
            self.put(0, 8 - self.n);
        }
    }
}

fn stored(w: &mut Bits<'_>, d: &[u8], finish: bool) {
    let mut parts = d.chunks(65535).peekable();
    while let Some(p) = parts.next() {
        w.put((finish && parts.peek().is_none()) as u64, 3);
        w.align();
        w.out.extend_from_slice(&(p.len() as u16).to_le_bytes());
        w.out.extend_from_slice(&(!(p.len() as u16)).to_le_bytes());
        w.out.extend_from_slice(p);
    }
}

/// How often every byte occurs.
fn count(d: &[u8], f: &mut [u32; 286]) {
    let mut t = [[0u32; 256]; 4];
    let (fours, rest) = d.as_chunks::<4>();
    for q in fours {
        for (t, b) in t.iter_mut().zip(q) {
            t[*b as usize] += 1;
        }
    }
    rest.iter().for_each(|b| t[0][*b as usize] += 1);
    f.iter_mut().zip(0..256).for_each(|(f, b)| *f += t.iter().map(|t| t[b]).sum::<u32>());
}

/// Code lengths of at most `limit` bits for symbols with these frequencies.
fn lengths<const N: usize>(freq: &[u32; N], limit: usize) -> [u8; N] {
    let mut out = [0u8; N];
    let mut order: Vec<(u32, u16)> = freq.iter().zip(0..).filter(|(f, _)| **f > 0).map(|(f, s)| (*f, s)).collect();
    if order.len() < 2 {
        // (a code needs two symbols for some decoders; one that does not occur helps out)
        let s = order.first().map_or(0, |o| o.1 as usize);
        out[s] = 1;
        out[if s == 0 { 1 } else { 0 }] = 1;
        return out;
    }
    order.sort_unstable();
    // Huffman's algorithm with two queues: the symbols, and the sums in the order they are
    // made, which is ascending too.
    let n = order.len();
    let mut sums: Vec<u32> = Vec::with_capacity(n);
    let mut parent = vec![0u16; 2 * n - 1];
    let (mut a, mut b) = (0, 0);
    for k in 0..n - 1 {
        let mut take = || {
            if a < n && (b >= sums.len() || order[a].0 <= sums[b]) {
                a += 1;
                (order[a - 1].0, a - 1)
            } else {
                b += 1;
                (sums[b - 1], n + b - 1)
            }
        };
        let ((x, i), (y, j)) = (take(), take());
        (parent[i], parent[j]) = ((n + k) as u16, (n + k) as u16);
        sums.push(x + y);
    }
    let mut depth = vec![0u8; 2 * n - 1];
    let mut per = [0usize; 64];
    for i in (0..2 * n - 2).rev() {
        depth[i] = depth[parent[i] as usize] + 1;
        if i < n {
            per[(depth[i] as usize).min(limit)] += 1;
        }
    }
    // Too long ones were cut: lengthen others until the code fits again.
    let mut room = (1..=limit).map(|l| per[l] << (limit - l)).sum::<usize>() as isize - (1 << limit);
    while room > 0 {
        let l = (1..limit).rev().find(|l| per[*l] > 0).unwrap();
        per[l] -= 1;
        per[l + 1] += 1;
        room -= 1 << (limit - l - 1);
    }
    while room < 0 {
        // (the last step went too far: shorten what fits)
        let Some(l) = (2..=limit).find(|l| per[*l] > 0 && (1 << (limit - l)) <= -room) else { break };
        per[l] -= 1;
        per[l - 1] += 1;
        room += 1 << (limit - l);
    }
    // The rarest get the longest.
    let mut rarest = order.iter();
    for l in (1..=limit).rev() {
        for (_, s) in rarest.by_ref().take(per[l]) {
            out[*s as usize] = l as u8;
        }
    }
    out
}

/// The codes for these lengths, first bit lowest.
fn codes<const N: usize>(len: &[u8; N]) -> [(u16, u8); N] {
    let mut next = [0u32; 17];
    for l in len {
        next[*l as usize + 1] += (*l > 0) as u32;
    }
    for l in 1..16 {
        next[l + 1] = (next[l] + next[l + 1]) << 1;
    }
    // (`next[l]` is now the first code of length l)
    std::array::from_fn(|s| {
        let l = len[s] as usize;
        if l == 0 {
            return (0, 0);
        }
        let c = next[l];
        next[l] += 1;
        ((c as u16).reverse_bits() >> (16 - l), l as u8)
    })
}

const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// The code lengths of a block as its header has them: symbols with their extra bits.
fn header(lit: &[u8; 286], dist: &[u8; 30]) -> (usize, usize, Vec<(u8, u8)>) {
    let nl = lit.iter().rposition(|l| *l > 0).map_or(257, |p| (p + 1).max(257));
    let nd = dist.iter().rposition(|l| *l > 0).map_or(1, |p| p + 1);
    let all: Vec<u8> = lit[..nl].iter().chain(&dist[..nd]).copied().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < all.len() {
        let v = all[i];
        let mut n = all[i..].iter().take_while(|x| **x == v).count();
        i += n;
        if v != 0 {
            out.push((v, 0));
            n -= 1;
        }
        while n >= 3 {
            let (sym, least, most) = match (v, n) {
                (0, 11..) => (18, 11, 138),
                (0, _) => (17, 3, 10),
                _ => (16, 3, 6),
            };
            let k = n.min(most);
            out.push((sym, (k - least) as u8));
            n -= k;
        }
        out.extend(std::iter::repeat_n((v, 0), n));
    }
    (nl, nd, out)
}

const fn fixed_lengths() -> [u8; 286] {
    let mut l = [8; 286];
    let mut s = 144;
    while s < 280 {
        l[s] = if s < 256 { 9 } else { 7 };
        s += 1;
    }
    l
}

/// Bits that follow the symbols of lengths and distances.
fn extras(lit: &[u32; 286], dist: &[u32; 30]) -> u64 {
    let l = (265..285).map(|s| lit[s] as u64 * ((s as u64 - 261) / 4)).sum::<u64>();
    l + (4..30).map(|s| dist[s] as u64 * (s as u64 / 2 - 1)).sum::<u64>()
}

fn cost<const N: usize>(freq: &[u32; N], len: &[u8; N]) -> u64 {
    freq.iter().zip(len).map(|(f, l)| *f as u64 * *l as u64).sum()
}

/// Bits of `d` as a block of literals with codes of its own.
pub(crate) fn literal_bits(d: &[u8]) -> u64 {
    let mut f = [0u32; 286];
    count(d, &mut f);
    f[END] = 1;
    let l = lengths(&f, 15);
    let (_, _, h) = header(&l, &[0; 30]);
    cost(&f, &l) + 60 + 4 * h.len() as u64
}

/// Writes `d`, which `steps` describe.
fn block(w: &mut Bits<'_>, d: &[u8], steps: &[Step], last: bool) {
    let (mut lf, mut df) = ([0u32; 286], [0u32; 30]);
    let mut at = 0;
    for s in steps {
        let lits = &d[at..at + s.literals as usize];
        if lits.len() >= 256 {
            count(lits, &mut lf);
        } else {
            lits.iter().for_each(|b| lf[*b as usize] += 1);
        }
        at += lits.len() + s.len as usize;
        if s.len > 0 {
            lf[LENGTHS[s.len as usize - 3].0 as usize] += 1;
            df[distance_symbol(s.back as u32).0] += 1;
        }
    }
    debug_assert_eq!(at, d.len());
    lf[END] = 1;
    let (ll, dl) = (lengths(&lf, 15), lengths(&df, 15));
    let (nl, nd, h) = header(&ll, &dl);
    let mut hf = [0u32; 19];
    h.iter().for_each(|(s, _)| hf[*s as usize] += 1);
    let hl = lengths(&hf, 7);
    let nh = ORDER.iter().rposition(|s| hl[*s] > 0).map_or(4, |p| (p + 1).max(4));

    let more = extras(&lf, &df);
    let head = 14 + 3 * nh as u64 + cost(&hf, &hl) + 2 * hf[16] as u64 + 3 * hf[17] as u64 + 7 * hf[18] as u64;
    let own = head + cost(&lf, &ll) + cost(&df, &dl);
    let fixed = cost(&lf, &fixed_lengths()) + 5 * df.iter().map(|f| *f as u64).sum::<u64>();
    let plain = (d.len() as u64 + 5 * d.len().div_ceil(65535) as u64) * 8;
    if plain <= own.min(fixed) + more {
        return stored(w, d, last);
    }
    let (lc, dc);
    if fixed <= own {
        w.put(0b010 | last as u64, 3);
        (lc, dc) = (codes(&fixed_codes()), codes(&[5; 32]));
    } else {
        w.put(0b100 | last as u64, 3);
        w.put((nl - 257) as u64 | (nd as u64 - 1) << 5 | (nh as u64 - 4) << 10, 14);
        ORDER[..nh].iter().for_each(|s| w.put(hl[*s] as u64, 3));
        let hc = codes(&hl);
        for (s, extra) in h {
            let (c, n) = hc[s as usize];
            w.put(c as u64, n as u32);
            match s {
                16 => w.put(extra as u64, 2),
                17 => w.put(extra as u64, 3),
                18 => w.put(extra as u64, 7),
                _ => {}
            }
        }
        let mut lits = [0u8; 288];
        lits[..286].copy_from_slice(&ll);
        let mut dists = [0u8; 32];
        dists[..30].copy_from_slice(&dl);
        (lc, dc) = (codes(&lits), codes(&dists));
    }
    symbols(w, d, steps, &lc, &dc);
}

/// [`fixed_lengths`] with the two symbols that never occur.
fn fixed_codes() -> [u8; 288] {
    let mut l = [8; 288];
    l[..286].copy_from_slice(&fixed_lengths());
    l
}

fn symbols(w: &mut Bits<'_>, d: &[u8], steps: &[Step], lc: &[(u16, u8); 288], dc: &[(u16, u8); 32]) {
    let lc: &[(u64, u32); 288] = &lc.map(|(c, n)| (c as u64, n as u32));
    // Room for the worst case, written eight bytes at a time.
    let from = w.out.len();
    let most = 2 * d.len() + 6 * steps.len() + 16;
    w.out.resize(from + most, 0);
    let out = &mut w.out[from..];
    let (mut bits, mut n, mut to) = (w.bits, w.n, 0);
    macro_rules! flush {
        () => {
            out[to..to + 8].copy_from_slice(&bits.to_le_bytes());
            to += n as usize / 8;
            bits >>= n & !7;
            n &= 7;
        };
    }
    macro_rules! add {
        ($c:expr) => {
            let (c, l) = $c;
            bits |= (c as u64) << n;
            n += l as u32;
        };
    }
    let mut at = 0;
    for s in steps {
        let lits = &d[at..at + s.literals as usize];
        at += lits.len() + s.len as usize;
        let (threes, rest) = lits.as_chunks::<3>();
        for t in threes {
            add!(lc[t[0] as usize]);
            add!(lc[t[1] as usize]);
            add!(lc[t[2] as usize]);
            flush!();
        }
        for b in rest {
            add!(lc[*b as usize]);
        }
        flush!();
        if s.len > 0 {
            let (sym, extra, k) = LENGTHS[s.len as usize - 3];
            add!(lc[sym as usize]);
            add!((k, extra));
            let (sym, extra) = distance_symbol(s.back as u32);
            add!(dc[sym]);
            flush!();
            add!((s.back as u64 & ((1 << extra) - 1), extra));
            flush!();
        }
    }
    add!(lc[END]);
    flush!();
    (w.bits, w.n) = (bits, n);
    w.out.truncate(from + to);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inflate(z: &[u8]) -> Vec<u8> {
        miniz_oxide::inflate::decompress_to_vec(z).expect("valid stream")
    }

    fn inputs() -> Vec<Vec<u8>> {
        let mut seed = 1u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 16
        };
        let mut all: Vec<Vec<u8>> = (0..12).map(|n| vec![7; n]).collect();
        all.push(vec![0; 300_000]);
        all.push((0..200_000).map(|_| random() as u8).collect());
        all.push((0..200_000).map(|_| (random() & random() & random()) as u8).collect());
        all.push((0..250_000u32).map(|i| ((i / 3) ^ (i >> 7)) as u8).collect());
        // pieces of what was there before, some just inside and outside the window
        let mut v: Vec<u8> = (0..1000).map(|_| random() as u8 & 15).collect();
        while v.len() < 400_000 {
            let len = 1 + random() as usize % 300;
            let back = (1 + random() as usize % 40_000).min(v.len());
            for _ in 0..len {
                v.push(v[v.len() - back]);
            }
            v.push(random() as u8);
        }
        all.push(v);
        // frequencies that ask for codes of more than 15 bits
        let mut f = (1usize, 1usize);
        let mut v = Vec::new();
        for b in 0..24u8 {
            v.extend(std::iter::repeat_n(b.wrapping_mul(37), f.0));
            f = (f.1, f.0 + f.1);
        }
        let n = v.len();
        (0..n).for_each(|i| v.swap(i, (random() as usize * 65536 + random() as usize) % n));
        all.push(v);
        all
    }

    #[test]
    fn streams_decode_to_the_input() {
        for (i, d) in inputs().iter().enumerate() {
            for level in 0..=9 {
                if level > 6 && d.len() > 250_000 {
                    continue;
                }
                for huffman in [false, true] {
                    let mut c = Compressor::new(level, huffman);
                    // (twice, as the tables carry on)
                    for _ in 0..2 {
                        let mut z = Vec::new();
                        c.compress(d, true, &mut z);
                        assert!(inflate(&z) == *d, "input {i} level {level}");
                        assert!(z.len() <= d.len() + 5 * (d.len() / 20_000 + 1) + 5);
                    }
                    let mut z = Vec::new();
                    let (a, b) = d.split_at(d.len() / 3);
                    c.compress(a, false, &mut z);
                    c.compress(b, true, &mut z);
                    assert!(inflate(&z) == *d, "input {i} level {level} in two parts");
                }
            }
        }
    }

    #[test]
    fn codes_fill_the_tree() {
        let mut freq = [0u32; 286];
        let mut f = (1u32, 1u32);
        for s in freq.iter_mut().step_by(7).take(40) {
            *s = f.0;
            f = (f.1, f.0 + f.1);
        }
        for limit in [7, 9, 15] {
            let l = lengths(&freq, limit);
            let sum: f64 = l.iter().filter(|l| **l > 0).map(|l| 0.5f64.powi(*l as i32)).sum();
            assert_eq!(sum, 1.0);
            assert!(l.iter().all(|l| *l as usize <= limit));
        }
    }

    #[test]
    fn the_estimate_is_close() {
        let d: Vec<u8> = (0..12_000u32).map(|i| (i * i % 97) as u8).collect();
        let mut z = Vec::new();
        Compressor::new(4, true).compress(&d, true, &mut z);
        let bits = literal_bits(&d) as f64;
        assert!((bits / (8 * z.len()) as f64 - 1.0).abs() < 0.03, "{bits} {}", 8 * z.len());
    }
}
