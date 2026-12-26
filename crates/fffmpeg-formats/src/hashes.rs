//! The other digests of the `hash` / `streamhash` / `framehash` muxers: SHA-1, SHA-224,
//! SHA-384 / SHA-512 (and the truncated 512/224, 512/256), RIPEMD-128/160/256/320 and
//! the 128 bit MurmurHash3. Written from the published algorithm descriptions
//! (FIPS 180-4, the RIPEMD-160 paper, the public-domain MurmurHash3 reference).
use std::sync::OnceLock;

/// Block buffering shared by the Merkle–Damgård digests.
#[derive(Clone)]
struct Blocks<const N: usize> {
    buf: [u8; N],
    len: usize,
    total: u64,
}

impl<const N: usize> Blocks<N> {
    fn new() -> Self {
        Blocks { buf: [0; N], len: 0, total: 0 }
    }
    fn update(&mut self, mut data: &[u8], mut f: impl FnMut(&[u8])) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.len > 0 {
            let take = (N - self.len).min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len < N {
                return;
            }
            f(&self.buf);
            self.len = 0;
        }
        let mut chunks = data.chunks_exact(N);
        for c in &mut chunks {
            f(c);
        }
        let rest = chunks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.len = rest.len();
    }
    /// `0x80`, zeros and the message length in bits (`len_bytes` wide).
    fn finish(&mut self, big_endian: bool, len_bytes: usize, mut f: impl FnMut(&[u8])) {
        let bits = (self.total as u128) * 8;
        let mut pad = Vec::with_capacity(2 * N);
        pad.push(0x80u8);
        while (self.len + pad.len()) % N != N - len_bytes {
            pad.push(0);
        }
        let all = if big_endian { bits.to_be_bytes() } else { bits.to_le_bytes() };
        if big_endian {
            pad.extend_from_slice(&all[16 - len_bytes..]);
        } else {
            pad.extend_from_slice(&all[..len_bytes]);
        }
        self.update(&pad, &mut f);
    }
}

// ---------------------------------------------------------------------------------
// SHA-1
// ---------------------------------------------------------------------------------

#[derive(Clone)]
pub struct Sha1 {
    state: [u32; 5],
    blocks: Blocks<64>,
}

impl Default for Sha1 {
    fn default() -> Self {
        Sha1::new()
    }
}

impl Sha1 {
    pub fn new() -> Sha1 {
        Sha1 { state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0], blocks: Blocks::new() }
    }
    fn block(state: &mut [u32; 5], chunk: &[u8]) {
        let mut w = [0u32; 80];
        for (x, c) in w.iter_mut().zip(chunk.chunks_exact(4)) {
            *x = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = *state;
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i / 20 {
                0 => ((b & c) | (!b & d), 0x5a827999),
                1 => (b ^ c ^ d, 0x6ed9eba1),
                2 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e]) {
            *s = s.wrapping_add(v);
        }
    }
    pub fn update(&mut self, data: &[u8]) {
        let st = &mut self.state;
        self.blocks.update(data, |c| Sha1::block(st, c));
    }
    pub fn finish(mut self) -> Vec<u8> {
        let st = &mut self.state;
        self.blocks.finish(true, 8, |c| Sha1::block(st, c));
        self.state.iter().flat_map(|s| s.to_be_bytes()).collect()
    }
}

// ---------------------------------------------------------------------------------
// SHA-512 family. The constants are derived exactly from the prime roots.
// ---------------------------------------------------------------------------------

/// Schoolbook product of two little-endian limb strings.
fn limbs_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let t = (x as u128) * (y as u128) + out[i + j] as u128 + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    out
}

/// `a <= b` for little-endian limb strings of any length.
fn limbs_le(a: &[u64], b: &[u64]) -> bool {
    let n = a.len().max(b.len());
    for i in (0..n).rev() {
        let (x, y) = (a.get(i).copied().unwrap_or(0), b.get(i).copied().unwrap_or(0));
        if x != y {
            return x < y;
        }
    }
    true
}

/// The first 64 fractional bits of the square (or cube) root of `p`.
fn frac_root64(p: u64, cube: bool) -> u64 {
    // target = p * 2^(64 * k); find the largest m with m^k <= target.
    let mut target = vec![0u64; if cube { 3 } else { 2 }];
    target.push(p);
    let (mut lo, mut hi) = (0u128, 1u128 << 70);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let m = [mid as u64, (mid >> 64) as u64];
        let mut v = limbs_mul(&m, &m);
        if cube {
            v = limbs_mul(&v, &m);
        }
        if limbs_le(&v, &target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo as u64
}

struct Sha512Tables {
    k: [u64; 80],
    /// Square-root fractions of the first 16 primes (SHA-512 IV, then SHA-384 IV).
    roots: [u64; 16],
}

fn sha512_tables() -> &'static Sha512Tables {
    static T: OnceLock<Sha512Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut primes = [0u64; 80];
        let mut n = 0;
        let mut cand = 2u64;
        while n < 80 {
            if (2..cand).take_while(|d| d * d <= cand).all(|d| cand % d != 0) {
                primes[n] = cand;
                n += 1;
            }
            cand += 1;
        }
        let mut k = [0u64; 80];
        for (v, p) in k.iter_mut().zip(primes) {
            *v = frac_root64(p, true);
        }
        let mut roots = [0u64; 16];
        for (v, p) in roots.iter_mut().zip(primes) {
            *v = frac_root64(p, false);
        }
        Sha512Tables { k, roots }
    })
}

/// SHA-224 initial state: the low halves of the SHA-384 one.
pub(crate) fn sha224_iv() -> [u32; 8] {
    let t = sha512_tables();
    let mut iv = [0u32; 8];
    for (v, r) in iv.iter_mut().zip(&t.roots[8..]) {
        *v = *r as u32;
    }
    iv
}

#[derive(Clone)]
pub struct Sha512 {
    state: [u64; 8],
    blocks: Blocks<128>,
    out_len: usize,
}

impl Sha512 {
    fn with_iv(state: [u64; 8], out_len: usize) -> Sha512 {
        Sha512 { state, blocks: Blocks::new(), out_len }
    }
    pub fn new() -> Sha512 {
        let t = sha512_tables();
        let mut iv = [0u64; 8];
        iv.copy_from_slice(&t.roots[..8]);
        Sha512::with_iv(iv, 64)
    }
    pub fn new_384() -> Sha512 {
        let t = sha512_tables();
        let mut iv = [0u64; 8];
        iv.copy_from_slice(&t.roots[8..]);
        Sha512::with_iv(iv, 48)
    }
    /// SHA-512/t (t = 224 or 256): the IV is itself a SHA-512 variant of the name.
    pub fn new_truncated(bits: usize) -> Sha512 {
        let mut gen = Sha512::new();
        for s in gen.state.iter_mut() {
            *s ^= 0xa5a5a5a5a5a5a5a5;
        }
        gen.update(format!("SHA-512/{bits}").as_bytes());
        let d = gen.finish();
        let mut iv = [0u64; 8];
        for (v, c) in iv.iter_mut().zip(d.chunks_exact(8)) {
            *v = u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        }
        Sha512::with_iv(iv, bits / 8)
    }
    fn block(state: &mut [u64; 8], chunk: &[u8]) {
        let k = &sha512_tables().k;
        let mut w = [0u64; 80];
        for (x, c) in w.iter_mut().zip(chunk.chunks_exact(8)) {
            *x = u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(k[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
    pub fn update(&mut self, data: &[u8]) {
        let st = &mut self.state;
        self.blocks.update(data, |c| Sha512::block(st, c));
    }
    pub fn finish(mut self) -> Vec<u8> {
        let st = &mut self.state;
        self.blocks.finish(true, 16, |c| Sha512::block(st, c));
        let mut out: Vec<u8> = self.state.iter().flat_map(|s| s.to_be_bytes()).collect();
        out.truncate(self.out_len);
        out
    }
}

impl Default for Sha512 {
    fn default() -> Self {
        Sha512::new()
    }
}

// ---------------------------------------------------------------------------------
// RIPEMD-128 / 160 / 256 / 320
// ---------------------------------------------------------------------------------

const RMD_RL: [u8; 80] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8, 3, 10,
    14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12, 1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2, 4, 0, 5, 9, 7,
    12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13,
];
const RMD_RR: [u8; 80] = [
    5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12, 6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2, 15, 5,
    1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13, 8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14, 12, 15, 10, 4,
    1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11,
];
const RMD_SL: [u8; 80] = [
    11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8, 7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12, 11,
    13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5, 11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12, 9, 15,
    5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6,
];
const RMD_SR: [u8; 80] = [
    8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6, 9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11, 9,
    7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5, 15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8, 8, 5,
    12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11,
];
const RMD_KL: [u32; 5] = [0, 0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xa953fd4e];
const RMD_KR160: [u32; 5] = [0x50a28be6, 0x5c4dd124, 0x6d703ef3, 0x7a6d76e9, 0];
const RMD_KR128: [u32; 4] = [0x50a28be6, 0x5c4dd124, 0x6d703ef3, 0];

#[inline]
fn rmd_f(round: usize, x: u32, y: u32, z: u32) -> u32 {
    match round {
        0 => x ^ y ^ z,
        1 => (x & y) | (!x & z),
        2 => (x | !y) ^ z,
        3 => (x & z) | (y & !z),
        _ => x ^ (y | !z),
    }
}

/// RIPEMD with a 128, 160, 256 or 320 bit result.
#[derive(Clone)]
pub struct Ripemd {
    bits: usize,
    state: [u32; 10],
    blocks: Blocks<64>,
}

impl Ripemd {
    pub fn new(bits: usize) -> Ripemd {
        let state = match bits {
            128 => [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0, 0, 0, 0, 0, 0],
            256 => {
                [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0x76543210, 0xfedcba98, 0x89abcdef, 0x01234567, 0, 0]
            }
            320 => [
                0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0, 0x76543210, 0xfedcba98, 0x89abcdef,
                0x01234567, 0x3c2d1e0f,
            ],
            _ => [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0, 0, 0, 0, 0, 0],
        };
        Ripemd { bits, state, blocks: Blocks::new() }
    }

    fn block(bits: usize, h: &mut [u32; 10], chunk: &[u8]) {
        let mut x = [0u32; 16];
        for (w, c) in x.iter_mut().zip(chunk.chunks_exact(4)) {
            *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        let wide = bits == 160 || bits == 320; // five word lines, five rounds
        let double = bits == 256 || bits == 320; // independent chaining for both lines
        let words = if wide { 5 } else { 4 };
        let rounds = if wide { 5 } else { 4 };
        let mut l = [0u32; 5];
        let mut r = [0u32; 5];
        l[..words].copy_from_slice(&h[..words]);
        if double {
            r[..words].copy_from_slice(&h[words..2 * words]);
        } else {
            r = l;
        }
        for round in 0..rounds {
            for j in round * 16..round * 16 + 16 {
                if wide {
                    let t = l[0]
                        .wrapping_add(rmd_f(round, l[1], l[2], l[3]))
                        .wrapping_add(x[RMD_RL[j] as usize])
                        .wrapping_add(RMD_KL[round])
                        .rotate_left(RMD_SL[j] as u32)
                        .wrapping_add(l[4]);
                    l = [l[4], t, l[1], l[2].rotate_left(10), l[3]];
                    let t = r[0]
                        .wrapping_add(rmd_f(4 - round, r[1], r[2], r[3]))
                        .wrapping_add(x[RMD_RR[j] as usize])
                        .wrapping_add(RMD_KR160[round])
                        .rotate_left(RMD_SR[j] as u32)
                        .wrapping_add(r[4]);
                    r = [r[4], t, r[1], r[2].rotate_left(10), r[3]];
                } else {
                    let t = l[0]
                        .wrapping_add(rmd_f(round, l[1], l[2], l[3]))
                        .wrapping_add(x[RMD_RL[j] as usize])
                        .wrapping_add(RMD_KL[round])
                        .rotate_left(RMD_SL[j] as u32);
                    l = [l[3], t, l[1], l[2], 0];
                    let t = r[0]
                        .wrapping_add(rmd_f(3 - round, r[1], r[2], r[3]))
                        .wrapping_add(x[RMD_RR[j] as usize])
                        .wrapping_add(RMD_KR128[round])
                        .rotate_left(RMD_SR[j] as u32);
                    r = [r[3], t, r[1], r[2], 0];
                }
            }
            if double {
                // exchange one chaining word between the lines after every round
                let idx = if wide { [1, 3, 0, 2, 4][round] } else { round };
                std::mem::swap(&mut l[idx], &mut r[idx]);
            }
        }
        if double {
            for i in 0..words {
                h[i] = h[i].wrapping_add(l[i]);
                h[words + i] = h[words + i].wrapping_add(r[i]);
            }
        } else if wide {
            let t = h[1].wrapping_add(l[2]).wrapping_add(r[3]);
            h[1] = h[2].wrapping_add(l[3]).wrapping_add(r[4]);
            h[2] = h[3].wrapping_add(l[4]).wrapping_add(r[0]);
            h[3] = h[4].wrapping_add(l[0]).wrapping_add(r[1]);
            h[4] = h[0].wrapping_add(l[1]).wrapping_add(r[2]);
            h[0] = t;
        } else {
            let t = h[1].wrapping_add(l[2]).wrapping_add(r[3]);
            h[1] = h[2].wrapping_add(l[3]).wrapping_add(r[0]);
            h[2] = h[3].wrapping_add(l[0]).wrapping_add(r[1]);
            h[3] = h[0].wrapping_add(l[1]).wrapping_add(r[2]);
            h[0] = t;
        }
    }
    pub fn update(&mut self, data: &[u8]) {
        let (bits, st) = (self.bits, &mut self.state);
        self.blocks.update(data, |c| Ripemd::block(bits, st, c));
    }
    pub fn finish(mut self) -> Vec<u8> {
        let (bits, st) = (self.bits, &mut self.state);
        self.blocks.finish(false, 8, |c| Ripemd::block(bits, st, c));
        self.state[..self.bits / 32].iter().flat_map(|s| s.to_le_bytes()).collect()
    }
}

// ---------------------------------------------------------------------------------
// MurmurHash3, 128 bit x64 variant
// ---------------------------------------------------------------------------------

const MUR_C1: u64 = 0x87c37b91114253d5;
const MUR_C2: u64 = 0x4cf5ad432745937f;

#[derive(Clone)]
pub struct Murmur3 {
    h1: u64,
    h2: u64,
    buf: [u8; 16],
    len: usize,
    total: u64,
}

impl Default for Murmur3 {
    fn default() -> Self {
        Murmur3::new()
    }
}

impl Murmur3 {
    /// The seed ffmpeg's hash muxers use.
    pub const DEFAULT_SEED: u64 = 0x725acc55daddca55;

    pub fn new() -> Murmur3 {
        Murmur3::with_seed(Murmur3::DEFAULT_SEED)
    }
    pub fn with_seed(seed: u64) -> Murmur3 {
        Murmur3 { h1: seed, h2: seed, buf: [0; 16], len: 0, total: 0 }
    }
    #[inline]
    fn k1(k: u64) -> u64 {
        k.wrapping_mul(MUR_C1).rotate_left(31).wrapping_mul(MUR_C2)
    }
    #[inline]
    fn k2(k: u64) -> u64 {
        k.wrapping_mul(MUR_C2).rotate_left(33).wrapping_mul(MUR_C1)
    }
    #[inline]
    fn block(&mut self, c: &[u8]) {
        let a = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let b = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        self.h1 ^= Murmur3::k1(a);
        self.h1 = self.h1.rotate_left(27).wrapping_add(self.h2).wrapping_mul(5).wrapping_add(0x52dce729);
        self.h2 ^= Murmur3::k2(b);
        self.h2 = self.h2.rotate_left(31).wrapping_add(self.h1).wrapping_mul(5).wrapping_add(0x38495ab5);
    }
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.len > 0 {
            let take = (16 - self.len).min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len < 16 {
                return;
            }
            let b = self.buf;
            self.block(&b);
            self.len = 0;
        }
        let mut chunks = data.chunks_exact(16);
        for c in &mut chunks {
            self.block(c);
        }
        let rest = chunks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.len = rest.len();
    }
    pub fn finish(mut self) -> Vec<u8> {
        fn fmix(mut k: u64) -> u64 {
            k ^= k >> 33;
            k = k.wrapping_mul(0xff51afd7ed558ccd);
            k ^= k >> 33;
            k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
            k ^ (k >> 33)
        }
        if self.len > 0 {
            let mut tail = [0u8; 16];
            tail[..self.len].copy_from_slice(&self.buf[..self.len]);
            let a = u64::from_le_bytes([tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7]]);
            let b = u64::from_le_bytes([tail[8], tail[9], tail[10], tail[11], tail[12], tail[13], tail[14], tail[15]]);
            if self.len > 8 {
                self.h2 ^= Murmur3::k2(b);
            }
            self.h1 ^= Murmur3::k1(a);
        }
        let (mut h1, mut h2) = (self.h1 ^ self.total, self.h2 ^ self.total);
        h1 = h1.wrapping_add(h2);
        h2 = h2.wrapping_add(h1);
        h1 = fmix(h1);
        h2 = fmix(h2);
        h1 = h1.wrapping_add(h2);
        h2 = h2.wrapping_add(h1);
        let mut out = h1.to_le_bytes().to_vec();
        out.extend_from_slice(&h2.to_le_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::hex;

    fn million_a(mut feed: impl FnMut(&[u8])) {
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            feed(&chunk);
        }
    }

    #[test]
    fn sha1_vectors() {
        let h = |d: &[u8]| {
            let mut s = Sha1::new();
            s.update(d);
            hex(&s.finish())
        };
        assert_eq!(h(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(h(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        let mut s = Sha1::new();
        million_a(|c| s.update(c));
        assert_eq!(hex(&s.finish()), "34aa973cd4c4daa4f61eeb2bdbad27316534016f");
    }

    #[test]
    fn sha512_family_vectors() {
        let run = |mut s: Sha512, d: &[u8]| {
            s.update(d);
            hex(&s.finish())
        };
        assert_eq!(
            run(Sha512::new(), b"abc"),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(
            run(Sha512::new_384(), b"abc"),
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed\
             8086072ba1e7cc2358baeca134c825a7"
        );
        assert_eq!(run(Sha512::new_truncated(224), b"abc"), "4634270f707b6a54daae7530460842e20e37ed265ceee9a43e8924aa");
        assert_eq!(
            run(Sha512::new_truncated(256), b"abc"),
            "53048e2681941ef99b2e29b76b4c7dabe4c2d0c634fc6d46e0e2f13107e7af23"
        );
        assert_eq!(
            run(Sha512::new(), b""),
            "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce\
             47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
        );
        assert_eq!(sha224_iv()[0], 0xc1059ed8);
        assert_eq!(sha224_iv()[7], 0xbefa4fa4);
    }

    #[test]
    fn ripemd_vectors() {
        let h = |bits: usize, d: &[u8]| {
            let mut s = Ripemd::new(bits);
            s.update(d);
            hex(&s.finish())
        };
        assert_eq!(h(160, b""), "9c1185a5c5e9fc54612808977ee8f548b2258d31");
        assert_eq!(h(160, b"abc"), "8eb208f7e05d987a9b044a8e98c6b087f15a0bfc");
        assert_eq!(h(160, b"abcdefghijklmnopqrstuvwxyz"), "f71c27109c692c1b56bbdceb5b9d2865b3708dbc");
        assert_eq!(h(128, b""), "cdf26213a150dc3ecb610f18f6b38b46");
        assert_eq!(h(128, b"abc"), "c14a12199c66e4ba84636b0f69144c77");
        assert_eq!(h(256, b"abc"), "afbd6e228b9d8cbbcef5ca2d03e6dba10ac0bc7dcbe4680e1e42d2e975459b65");
        assert_eq!(h(320, b"abc"), "de4c01b3054f8930a79d09ae738e92301e5a17085beffdc1b8d116713e74f82fa942d64cdbc4682d");
        let mut s = Ripemd::new(160);
        million_a(|c| s.update(c));
        assert_eq!(hex(&s.finish()), "52783243c1697bdbe16d37f97f68f08325dc1528");
    }

    #[test]
    fn murmur3_vectors() {
        // MurmurHash3_x64_128 with seed 0, compared with the reference implementation
        let h = |d: &[u8]| {
            let mut s = Murmur3::with_seed(0);
            s.update(d);
            hex(&s.finish())
        };
        assert_eq!(h(b""), "00000000000000000000000000000000");
        assert_eq!(h(b"hello"), "029bbd41b3a7d8cb191dae486a901e5b");
        assert_eq!(h(b"The quick brown fox jumps over the lazy dog"), "6c1b07bc7bbc4be347939ac4a93c437a");
        // split updates
        let data: Vec<u8> = (0..300u32).map(|i| (i * 13 + 1) as u8).collect();
        let mut a = Murmur3::new();
        a.update(&data);
        let mut b = Murmur3::new();
        for c in data.chunks(7) {
            b.update(c);
        }
        assert_eq!(a.finish(), b.finish());
    }
}
