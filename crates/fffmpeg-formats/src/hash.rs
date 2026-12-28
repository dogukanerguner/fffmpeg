//! Checksums (MD5, SHA-256, Adler-32, CRC-32) and the checksum / discard muxers:
//! `framemd5`, `framecrc`, `framehash`, `md5`, `crc`, `hash` and `null`.
//!
//! The text output is ffmpeg compatible so results can be compared with `diff`.
use crate::hashes::{Murmur3, Ripemd, Sha1, Sha512};
use fffmpeg_core::sample::channel_layout_name;
use fffmpeg_core::{
    rescale, CodecId, Error, MediaType, Metadata, Muxer, Options, Output, Packet, Rational, Result, Stream,
};

// ---------------------------------------------------------------------------------
// MD5 (RFC 1321)
// ---------------------------------------------------------------------------------

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8,
    0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340,
    0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87,
    0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039,
    0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92,
    0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
    0xeb86d391,
];
const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15,
    21,
];

/// Streaming MD5.
#[derive(Clone)]
pub struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

impl Default for Md5 {
    fn default() -> Self {
        Md5::new()
    }
}

impl Md5 {
    pub fn new() -> Md5 {
        Md5 { state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476], buf: [0; 64], buf_len: 0, total: 0 }
    }

    #[inline]
    fn block(state: &mut [u32; 4], chunk: &[u8]) {
        let mut m = [0u32; 16];
        for (w, c) in m.iter_mut().zip(chunk.chunks_exact(4)) {
            *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        let [mut a, mut b, mut c, mut d] = *state;
        macro_rules! round {
            ($range:expr, $f:expr, $g:expr) => {
                for i in $range {
                    let f: u32 = $f(b, c, d);
                    let g: usize = $g(i);
                    let t = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g & 15]);
                    a = d;
                    d = c;
                    c = b;
                    b = b.wrapping_add(t.rotate_left(MD5_S[i]));
                }
            };
        }
        round!(0..16, |b: u32, c: u32, d: u32| (b & c) | (!b & d), |i: usize| i);
        round!(16..32, |b: u32, c: u32, d: u32| (d & b) | (!d & c), |i: usize| 5 * i + 1);
        round!(32..48, |b: u32, c: u32, d: u32| b ^ c ^ d, |i: usize| 3 * i + 5);
        round!(48..64, |b: u32, c: u32, d: u32| c ^ (b | !d), |i: usize| 7 * i);
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            let block = self.buf;
            Md5::block(&mut self.state, &block);
            self.buf_len = 0;
        }
        let mut chunks = data.chunks_exact(64);
        for c in &mut chunks {
            Md5::block(&mut self.state, c);
        }
        let rest = chunks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    pub fn finish(mut self) -> [u8; 16] {
        let bits = self.total.wrapping_mul(8);
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let pad_len = if self.buf_len < 56 { 56 - self.buf_len } else { 120 - self.buf_len };
        pad[pad_len..pad_len + 8].copy_from_slice(&bits.to_le_bytes());
        let total = self.total;
        self.update(&pad[..pad_len + 8]);
        self.total = total;
        let mut out = [0u8; 16];
        for (o, s) in out.chunks_exact_mut(4).zip(self.state.iter()) {
            o.copy_from_slice(&s.to_le_bytes());
        }
        out
    }
}

/// MD5 of a buffer.
pub fn md5(data: &[u8]) -> [u8; 16] {
    let mut m = Md5::new();
    m.update(data);
    m.finish()
}

/// Lower-case hexadecimal string.
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 15) as usize] as char);
    }
    s
}

// ---------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4). The constants are derived exactly from the prime roots.
// ---------------------------------------------------------------------------------

fn sha256_tables() -> ([u32; 8], [u32; 64]) {
    let mut primes = [0u32; 64];
    let mut n = 0;
    let mut cand = 2u32;
    while n < 64 {
        if (2..cand).take_while(|d| d * d <= cand).all(|d| cand % d != 0) {
            primes[n] = cand;
            n += 1;
        }
        cand += 1;
    }
    // floor(root(p) * 2^32) by binary search on integers, keep the low 32 bits.
    let frac_root = |p: u32, cube: bool| -> u32 {
        let target: u128 = (p as u128) << if cube { 96 } else { 64 };
        let (mut lo, mut hi) = (0u128, 1u128 << 36);
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            let v = if cube { mid * mid * mid } else { mid * mid };
            if v <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo as u32
    };
    let mut h = [0u32; 8];
    for (i, v) in h.iter_mut().enumerate() {
        *v = frac_root(primes[i], false);
    }
    let mut k = [0u32; 64];
    for (i, v) in k.iter_mut().enumerate() {
        *v = frac_root(primes[i], true);
    }
    (h, k)
}

/// Streaming SHA-256.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    k: [u32; 64],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Sha256::new()
    }
}

impl Sha256 {
    pub fn new() -> Sha256 {
        let (state, k) = sha256_tables();
        Sha256 { state, k, buf: [0; 64], buf_len: 0, total: 0 }
    }
    /// SHA-224: the same compression with another initial state; the digest is the
    /// first 28 bytes of [`Sha256::finish`].
    pub fn new_224() -> Sha256 {
        let (_, k) = sha256_tables();
        Sha256 { state: crate::hashes::sha224_iv(), k, buf: [0; 64], buf_len: 0, total: 0 }
    }

    fn block(state: &mut [u32; 8], k: &[u32; 64], chunk: &[u8]) {
        let mut w = [0u32; 64];
        for (x, c) in w.iter_mut().zip(chunk.chunks_exact(4)) {
            *x = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(k[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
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

    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            let block = self.buf;
            Sha256::block(&mut self.state, &self.k, &block);
            self.buf_len = 0;
        }
        let mut chunks = data.chunks_exact(64);
        for c in &mut chunks {
            Sha256::block(&mut self.state, &self.k, c);
        }
        let rest = chunks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let pad_len = if self.buf_len < 56 { 56 - self.buf_len } else { 120 - self.buf_len };
        pad[pad_len..pad_len + 8].copy_from_slice(&bits.to_be_bytes());
        self.update(&pad[..pad_len + 8]);
        let mut out = [0u8; 32];
        for (o, s) in out.chunks_exact_mut(4).zip(self.state.iter()) {
            o.copy_from_slice(&s.to_be_bytes());
        }
        out
    }
}

// ---------------------------------------------------------------------------------
// Adler-32 and CRC-32
// ---------------------------------------------------------------------------------

/// Update an Adler-32 checksum. Start with 1 for the standard checksum (zlib); ffmpeg's
/// `framecrc` starts each packet with 0 and its `crc` muxer with 1.
pub fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a = adler & 0xffff;
    let mut b = adler >> 16;
    // 5552 is the largest block for which the u32 sums cannot overflow.
    for chunk in data.chunks(5552) {
        let mut quads = chunk.chunks_exact(4);
        for q in &mut quads {
            a += q[0] as u32;
            b += a;
            a += q[1] as u32;
            b += a;
            a += q[2] as u32;
            b += a;
            a += q[3] as u32;
            b += a;
        }
        for &x in quads.remainder() {
            a += x as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

fn crc32_table() -> &'static [[u32; 256]; 8] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Box<[[u32; 256]; 8]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([[0u32; 256]; 8]);
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb88320 ^ (c >> 1) } else { c >> 1 };
            }
            t[0][i as usize] = c;
        }
        for i in 0..256 {
            for k in 1..8 {
                let prev = t[k - 1][i];
                t[k][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            }
        }
        t
    })
}

/// Update a CRC-32 (IEEE 802.3, reflected, as used by zlib / PNG). Start with 0.
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let t = crc32_table();
    let mut c = !crc;
    let mut chunks = data.chunks_exact(8);
    for q in &mut chunks {
        let lo = u32::from_le_bytes([q[0], q[1], q[2], q[3]]) ^ c;
        let hi = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
        c = t[7][(lo & 0xff) as usize]
            ^ t[6][((lo >> 8) & 0xff) as usize]
            ^ t[5][((lo >> 16) & 0xff) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xff) as usize]
            ^ t[2][((hi >> 8) & 0xff) as usize]
            ^ t[1][((hi >> 16) & 0xff) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = t[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

// ---------------------------------------------------------------------------------
// Generic hasher used by the muxers
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Algo {
    Md5,
    Murmur3,
    Ripemd(usize),
    Sha160,
    Sha224,
    Sha256,
    Sha512_224,
    Sha512_256,
    Sha384,
    Sha512,
    Crc32,
    Adler32,
}

/// The digest names of ffmpeg's hash muxers, as they are printed.
const ALGOS: [(&str, Algo); 15] = [
    ("MD5", Algo::Md5),
    ("murmur3", Algo::Murmur3),
    ("RIPEMD128", Algo::Ripemd(128)),
    ("RIPEMD160", Algo::Ripemd(160)),
    ("RIPEMD256", Algo::Ripemd(256)),
    ("RIPEMD320", Algo::Ripemd(320)),
    ("SHA160", Algo::Sha160),
    ("SHA224", Algo::Sha224),
    ("SHA256", Algo::Sha256),
    ("SHA512/224", Algo::Sha512_224),
    ("SHA512/256", Algo::Sha512_256),
    ("SHA384", Algo::Sha384),
    ("SHA512", Algo::Sha512),
    ("CRC32", Algo::Crc32),
    ("adler32", Algo::Adler32),
];

impl Algo {
    /// Names are matched without regard to case, as ffmpeg does (`md5`, `SHA256`).
    fn parse(s: &str) -> Result<Algo> {
        ALGOS.iter().find(|(n, _)| n.eq_ignore_ascii_case(s)).map(|(_, a)| *a).ok_or_else(|| {
            let names: Vec<&str> = ALGOS.iter().map(|(n, _)| *n).collect();
            Error::arg(format!("unknown hash algorithm '{s}' (known: {})", names.join(", ")))
        })
    }
    /// Name as printed by ffmpeg.
    fn name(self) -> &'static str {
        ALGOS.iter().find(|(_, a)| *a == self).map_or("", |(n, _)| n)
    }
}

#[derive(Clone)]
enum Hasher {
    Md5(Md5),
    Murmur3(Murmur3),
    Ripemd(Box<Ripemd>),
    Sha1(Box<Sha1>),
    Sha224(Box<Sha256>),
    Sha256(Box<Sha256>),
    Sha512(Box<Sha512>),
    Crc32(u32),
    Adler32(u32),
}

impl Hasher {
    fn new(a: Algo) -> Hasher {
        match a {
            Algo::Md5 => Hasher::Md5(Md5::new()),
            Algo::Murmur3 => Hasher::Murmur3(Murmur3::new()),
            Algo::Ripemd(bits) => Hasher::Ripemd(Box::new(Ripemd::new(bits))),
            Algo::Sha160 => Hasher::Sha1(Box::new(Sha1::new())),
            Algo::Sha224 => Hasher::Sha224(Box::new(Sha256::new_224())),
            Algo::Sha256 => Hasher::Sha256(Box::new(Sha256::new())),
            Algo::Sha512_224 => Hasher::Sha512(Box::new(Sha512::new_truncated(224))),
            Algo::Sha512_256 => Hasher::Sha512(Box::new(Sha512::new_truncated(256))),
            Algo::Sha384 => Hasher::Sha512(Box::new(Sha512::new_384())),
            Algo::Sha512 => Hasher::Sha512(Box::new(Sha512::new())),
            Algo::Crc32 => Hasher::Crc32(0),
            Algo::Adler32 => Hasher::Adler32(1),
        }
    }
    fn update(&mut self, d: &[u8]) {
        match self {
            Hasher::Md5(m) => m.update(d),
            Hasher::Murmur3(m) => m.update(d),
            Hasher::Ripemd(m) => m.update(d),
            Hasher::Sha1(s) => s.update(d),
            Hasher::Sha224(s) | Hasher::Sha256(s) => s.update(d),
            Hasher::Sha512(s) => s.update(d),
            Hasher::Crc32(c) => *c = crc32_update(*c, d),
            Hasher::Adler32(c) => *c = adler32_update(*c, d),
        }
    }
    fn finish_hex(self) -> String {
        match self {
            Hasher::Md5(m) => hex(&m.finish()),
            Hasher::Murmur3(m) => hex(&m.finish()),
            Hasher::Ripemd(m) => hex(&m.finish()),
            Hasher::Sha1(s) => hex(&s.finish()),
            Hasher::Sha224(s) => hex(&s.finish()[..28]),
            Hasher::Sha256(s) => hex(&s.finish()),
            Hasher::Sha512(s) => hex(&s.finish()),
            Hasher::Crc32(c) | Hasher::Adler32(c) => format!("{c:08x}"),
        }
    }
}

fn hash_hex(a: Algo, d: &[u8]) -> String {
    let mut h = Hasher::new(a);
    h.update(d);
    h.finish_hex()
}

fn is_bitexact(opts: &Options) -> bool {
    opts.get_bool("bitexact", false)
        || opts.get("fflags").is_some_and(|f| f.split(['+', ',', '|']).any(|x| x == "bitexact"))
}

// ---------------------------------------------------------------------------------
// Muxers
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// One line per packet with an Adler-32 checksum (`framecrc`).
    FrameCrc,
    /// One line per packet with a hash (`framemd5`, `framehash`).
    FrameHash(Algo),
    /// One Adler-32 over everything (`crc`).
    Crc,
    /// One hash over everything (`md5`, `hash`).
    Whole(Algo),
    /// One hash per stream (`streamhash`).
    PerStream(Algo),
    /// Discard (`null`).
    Null,
}

struct HashMuxer {
    out: Output,
    mode: Mode,
    bitexact: bool,
    time_bases: Vec<Rational>,
    whole: Option<Hasher>,
    crc: u32,
    line: String,
    /// `streamhash`: the type letter and the running hash of every stream.
    per_stream: Vec<(char, Hasher)>,
    /// `-format_version` of the per-frame hash formats.
    version: u32,
    /// The parameter sets were written anew (`-bsf`).
    filtered: bool,
}

impl HashMuxer {
    fn boxed(out: Output, mode: Mode, opts: &Options) -> Box<dyn Muxer> {
        Box::new(HashMuxer {
            out,
            mode,
            bitexact: is_bitexact(opts),
            time_bases: Vec::new(),
            whole: match mode {
                Mode::Whole(a) => Some(Hasher::new(a)),
                _ => None,
            },
            crc: 1,
            line: String::new(),
            per_stream: Vec::new(),
            version: opts
                .get("format_version")
                .and_then(|v| v.parse().ok())
                .filter(|v| (1..=2).contains(v))
                .unwrap_or(2),
            filtered: opts.get("bsf_extradata").is_some(),
        })
    }
}

impl Muxer for HashMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        use std::fmt::Write;
        self.time_bases = streams
            .iter()
            .map(|s| if s.time_base.num > 0 && s.time_base.den > 0 { s.time_base } else { Rational::MICROS })
            .collect();
        if let Mode::PerStream(a) = self.mode {
            self.per_stream = streams
                .iter()
                .map(|s| {
                    let letter = match s.params.media_type {
                        MediaType::Video => 'v',
                        MediaType::Audio => 'a',
                        MediaType::Subtitle => 's',
                        MediaType::Data => 'd',
                        MediaType::Attachment => 't',
                    };
                    (letter, Hasher::new(a))
                })
                .collect();
            return Ok(());
        }
        let per_frame = match self.mode {
            Mode::FrameCrc => None,
            Mode::FrameHash(a) => Some(a),
            _ => return Ok(()),
        };
        let mut h = String::new();
        if let Some(a) = per_frame {
            let _ = write!(h, "#format: frame checksums\n#version: {}\n#hash: {}\n", self.version, a.name());
        }
        for (i, s) in streams.iter().enumerate() {
            let mut e = &s.params.extradata[..];
            if e.is_empty() {
                continue;
            }
            // Parameter sets that were collected from the stream: ffmpeg's copy of them
            // begins with a short start code.
            if !self.filtered
                && e.starts_with(&[0, 0, 0, 1])
                && matches!(s.params.codec_id, CodecId::H264 | CodecId::Hevc)
            {
                e = &e[1..];
            }
            match per_frame {
                Some(a) => {
                    let _ = writeln!(h, "#extradata {i}, {:31}, {}", e.len(), hash_hex(a, e));
                }
                None => {
                    let _ = writeln!(h, "#extradata {i}: {:8}, 0x{:08x}", e.len(), adler32_update(0, e));
                }
            }
        }
        if !self.bitexact {
            let _ = writeln!(h, "#software: FFFmpeg {}", env!("CARGO_PKG_VERSION"));
        }
        for (i, s) in streams.iter().enumerate() {
            let tb = self.time_bases[i];
            let _ = writeln!(h, "#tb {i}: {}/{}", tb.num, tb.den);
            let _ = writeln!(h, "#media_type {i}: {}", s.params.media_type.name());
            let _ = writeln!(h, "#codec_id {i}: {}", s.params.codec_id.name());
            match s.params.media_type {
                MediaType::Audio => {
                    let _ = writeln!(h, "#sample_rate {i}: {}", s.params.sample_rate);
                    let _ = writeln!(h, "#channel_layout_name {i}: {}", channel_layout_name(s.params.channels));
                }
                MediaType::Video => {
                    let _ = writeln!(h, "#dimensions {i}: {}x{}", s.params.width, s.params.height);
                    let sar = s.params.sar;
                    let (n, d) = if sar.num > 0 && sar.den > 0 { (sar.num, sar.den) } else { (0, 1) };
                    let _ = writeln!(h, "#sar {i}: {n}/{d}");
                }
                _ => {}
            }
        }
        if per_frame.is_some() {
            h.push_str("#stream#, dts,        pts, duration,     size, hash\n");
        }
        self.out.write(h.as_bytes())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        use std::fmt::Write;
        match self.mode {
            Mode::Null => Ok(()),
            Mode::Crc => {
                self.crc = adler32_update(self.crc, &packet.data);
                Ok(())
            }
            Mode::Whole(_) => {
                if let Some(h) = self.whole.as_mut() {
                    h.update(&packet.data);
                }
                Ok(())
            }
            Mode::PerStream(_) => {
                if let Some((_, h)) = self.per_stream.get_mut(packet.stream_index) {
                    h.update(&packet.data);
                }
                Ok(())
            }
            Mode::FrameCrc | Mode::FrameHash(_) => {
                let tb = *self
                    .time_bases
                    .get(packet.stream_index)
                    .ok_or_else(|| Error::arg("packet for an undeclared stream"))?;
                const NOPTS: i64 = i64::MIN;
                let conv = |t: Option<i64>| t.map_or(NOPTS, |t| rescale(t, packet.time_base, tb));
                let dts = conv(packet.dts);
                let pts = conv(packet.pts);
                let dur = rescale(packet.duration, packet.time_base, tb);
                self.line.clear();
                let _ = write!(
                    self.line,
                    "{}, {:10}, {:10}, {:8}, {:8}, ",
                    packet.stream_index,
                    dts,
                    pts,
                    dur,
                    packet.data.len()
                );
                // the side data record of trimmed audio: both counts, then two bytes of reasons
                let trimmed = packet.skip_samples > 0 || packet.discard_padding > 0;
                let mut trim = [0u8; 10];
                trim[..4].copy_from_slice(&packet.skip_samples.to_le_bytes());
                trim[4..8].copy_from_slice(&packet.discard_padding.to_le_bytes());
                match self.mode {
                    Mode::FrameCrc => {
                        let _ = write!(self.line, "0x{:08x}", adler32_update(0, &packet.data));
                        let flags = packet.key as u32 | (packet.discard as u32) << 2;
                        if flags != 1 {
                            let _ = write!(self.line, ", F=0x{flags:X}");
                        }
                        if trimmed {
                            let crc = adler32_update(0, &trim);
                            let _ = write!(self.line, ", S=1, Skip Samples, {:8}, 0x{crc:08x}", trim.len());
                        }
                    }
                    Mode::FrameHash(a) => {
                        self.line.push_str(&hash_hex(a, &packet.data));
                        if trimmed && self.version > 1 {
                            let _ = write!(self.line, ", S=1, {:8}, {}", trim.len(), hash_hex(a, &trim));
                        }
                    }
                    _ => {}
                }
                self.line.push('\n');
                self.out.write(self.line.as_bytes())
            }
        }
    }

    fn write_trailer(&mut self) -> Result<()> {
        match self.mode {
            Mode::Crc => {
                let s = format!("CRC=0x{:08x}\n", self.crc);
                self.out.write(s.as_bytes())?;
            }
            Mode::Whole(a) => {
                if let Some(h) = self.whole.take() {
                    let s = format!("{}={}\n", a.name(), h.finish_hex());
                    self.out.write(s.as_bytes())?;
                }
            }
            Mode::PerStream(a) => {
                let mut s = String::new();
                for (i, (letter, h)) in std::mem::take(&mut self.per_stream).into_iter().enumerate() {
                    s.push_str(&format!("{i},{letter},{}={}\n", a.name(), h.finish_hex()));
                }
                self.out.write(s.as_bytes())?;
            }
            _ => {}
        }
        self.out.flush()
    }
}

fn algo_opt(opts: &Options, default: Algo) -> Result<Algo> {
    match opts.get("hash") {
        Some(v) => Algo::parse(v),
        None => Ok(default),
    }
}

pub fn create_framemd5(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(HashMuxer::boxed(out, Mode::FrameHash(Algo::Md5), opts))
}
pub fn create_framehash(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(HashMuxer::boxed(out, Mode::FrameHash(algo_opt(opts, Algo::Sha256)?), opts))
}
pub fn create_framecrc(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(HashMuxer::boxed(out, Mode::FrameCrc, opts))
}
pub fn create_md5(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(HashMuxer::boxed(out, Mode::Whole(Algo::Md5), opts))
}
pub fn create_hash(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(HashMuxer::boxed(out, Mode::Whole(algo_opt(opts, Algo::Sha256)?), opts))
}
pub fn create_streamhash(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(HashMuxer::boxed(out, Mode::PerStream(algo_opt(opts, Algo::Sha256)?), opts))
}
pub fn create_crc(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(HashMuxer::boxed(out, Mode::Crc, opts))
}
pub fn create_null(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(HashMuxer::boxed(out, Mode::Null, opts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_vectors() {
        assert_eq!(hex(&md5(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(&md5(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            hex(&md5(b"12345678901234567890123456789012345678901234567890123456789012345678901234567890")),
            "57edf4a22be3c955ac49da2e2107b67a"
        );
        // split updates give the same result
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        let whole = md5(&data);
        for split in [1, 55, 56, 63, 64, 65, 500] {
            let mut m = Md5::new();
            m.update(&data[..split]);
            m.update(&data[split..]);
            assert_eq!(m.finish(), whole);
        }
    }

    #[test]
    fn sha256_vectors() {
        let h = |d: &[u8]| {
            let mut s = Sha256::new();
            s.update(d);
            hex(&s.finish())
        };
        assert_eq!(h(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(h(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            h(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn adler_crc() {
        assert_eq!(adler32_update(1, b"Wikipedia"), 0x11E60398);
        assert_eq!(crc32_update(0, b"123456789"), 0xCBF43926);
        let data: Vec<u8> = (0..100_000u32).map(|i| (i ^ (i >> 5)) as u8).collect();
        let a = adler32_update(1, &data);
        let b = adler32_update(adler32_update(1, &data[..33_333]), &data[33_333..]);
        assert_eq!(a, b);
        let c = crc32_update(0, &data);
        let d = crc32_update(crc32_update(0, &data[..7]), &data[7..]);
        assert_eq!(c, d);
    }

    #[test]
    fn streamhash_text_and_names() {
        use crate::util::SharedBuf;
        use fffmpeg_core::{CodecId, CodecParameters, PixelFormat, SampleFormat};
        let streams = [
            Stream::new(0, CodecParameters::video(CodecId::RawVideo, 4, 2, PixelFormat::Gray8), Rational::new(1, 25)),
            Stream::new(
                1,
                CodecParameters::audio(CodecId::PcmS16le, 8000, 1, SampleFormat::S16),
                Rational::new(1, 8000),
            ),
        ];
        let run = |algo: Option<&str>| {
            let mut o = Options::new();
            if let Some(a) = algo {
                o.set("hash", a);
            }
            let buf = SharedBuf::default();
            let mut m = create_streamhash(buf.output(), &o).unwrap();
            m.write_header(&streams, &Metadata::new()).unwrap();
            m.write_packet(&Packet::new(0, b"a".to_vec())).unwrap();
            m.write_packet(&Packet::new(1, b"abc".to_vec())).unwrap();
            m.write_packet(&Packet::new(0, b"bc".to_vec())).unwrap();
            m.write_trailer().unwrap();
            String::from_utf8(buf.take()).unwrap()
        };
        assert_eq!(
            run(Some("md5")),
            "0,v,MD5=900150983cd24fb0d6963f7d28e17f72\n1,a,MD5=900150983cd24fb0d6963f7d28e17f72\n"
        );
        assert!(run(None).starts_with("0,v,SHA256=ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n"));
        assert!(run(Some("sha160")).starts_with("0,v,SHA160=a9993e364706816aba3e25717850c26c9cd0d89d\n"));
        assert!(
            run(Some("SHA224")).starts_with("0,v,SHA224=23097d223405d8228642a477bda255b32aadbce4bda0b3f7e36c9da7\n")
        );
        assert!(run(Some("ripemd160")).starts_with("0,v,RIPEMD160=8eb208f7e05d987a9b044a8e98c6b087f15a0bfc\n"));
        assert!(run(Some("crc32")).starts_with("0,v,CRC32=352441c2\n"));
        assert!(run(Some("adler32")).starts_with("0,v,adler32=024d0127\n"));
        // every name ffmpeg knows is accepted in any case; `sha1` is not one of them
        for (name, _) in ALGOS {
            assert!(Algo::parse(&name.to_ascii_lowercase()).is_ok(), "{name}");
        }
        assert!(Algo::parse("sha1").is_err());
        let mut o = Options::new();
        o.set("hash", "nope");
        assert!(create_streamhash(SharedBuf::default().output(), &o).is_err());
    }

    #[test]
    fn framemd5_text() {
        use crate::util::SharedBuf;
        use fffmpeg_core::{CodecId, CodecParameters, PixelFormat};
        let mut o = Options::new();
        o.set("bitexact", "1");
        let buf = SharedBuf::default();
        let mut m = create_framemd5(buf.output(), &o).unwrap();
        let mut st =
            Stream::new(0, CodecParameters::video(CodecId::RawVideo, 4, 2, PixelFormat::Gray8), Rational::new(1, 25));
        st.params.extradata = vec![1, 2, 3];
        m.write_header(&[st], &Metadata::new()).unwrap();
        let mut p = Packet::new(0, b"abc".to_vec());
        p.pts = Some(40_000);
        p.dts = Some(40_000);
        p.duration = 40_000;
        p.key = true;
        m.write_packet(&p).unwrap();
        m.write_trailer().unwrap();
        let text = String::from_utf8(buf.take()).unwrap();
        let expect = "#format: frame checksums\n#version: 2\n#hash: MD5\n\
            #extradata 0,                               3, 5289df737df57326fcdd22597afb1fac\n\
            #tb 0: 1/25\n#media_type 0: video\n#codec_id 0: rawvideo\n#dimensions 0: 4x2\n#sar 0: 1/1\n\
            #stream#, dts,        pts, duration,     size, hash\n\
            0,          1,          1,        1,        3, 900150983cd24fb0d6963f7d28e17f72\n";
        assert_eq!(text, expect);
    }
}
