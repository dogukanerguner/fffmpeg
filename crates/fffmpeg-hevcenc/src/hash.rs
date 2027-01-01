//! What a decoder can compare its pictures with (H.265 clause D.3.19): MD5 (RFC 1321), a CRC, or sums.
use crate::bits::{nal, nal_unit};
use crate::dsp::Px;

/// The values of `hash_type`, and 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Md5 = 1,
    Crc = 2,
    Sum = 3,
}

/// The hash of a plane that comes row by row.
#[derive(Clone)]
pub enum Hash {
    Md5(Md5),
    Crc(u16),
    Sum(u32),
}

impl Hash {
    pub fn new(kind: Kind) -> Hash {
        match kind {
            Kind::Md5 => Hash::Md5(Md5::new()),
            Kind::Crc => Hash::Crc(0xffff),
            Kind::Sum => Hash::Sum(0),
        }
    }

    /// Row `y` of the plane.
    pub fn row<P: Px>(&mut self, row: &[P], y: usize) {
        let bytes = |v: &P| (v.get() as u16).to_le_bytes();
        let n = if P::EIGHT { 1 } else { 2 };
        match self {
            Hash::Md5(h) => {
                let mut buf = [0u8; 256];
                for part in row.chunks(128) {
                    for (v, to) in part.iter().zip(buf.chunks_mut(n)) {
                        to.copy_from_slice(&bytes(v)[..n]);
                    }
                    h.add(&buf[..part.len() * n]);
                }
            }
            Hash::Crc(c) => row.iter().for_each(|v| bytes(v)[..n].iter().for_each(|b| *c = crc(*c, *b))),
            Hash::Sum(s) => {
                for (x, v) in row.iter().enumerate() {
                    let mask = ((x ^ y ^ x >> 8 ^ y >> 8) & 255) as u8;
                    *s = bytes(v)[..n].iter().fold(*s, |s, b| s.wrapping_add((b ^ mask) as u32));
                }
            }
        }
    }

    fn end(self) -> Vec<u8> {
        match self {
            Hash::Md5(h) => h.end().to_vec(),
            Hash::Crc(c) => crc(crc(c, 0), 0).to_be_bytes().to_vec(),
            Hash::Sum(s) => s.to_be_bytes().to_vec(),
        }
    }
}

/// The message behind a picture.
pub fn message(planes: Vec<Hash>) -> Vec<u8> {
    let kind = match planes[0] {
        Hash::Md5(_) => 0,
        Hash::Crc(_) => 1,
        Hash::Sum(_) => 2,
    };
    let mut all = vec![kind];
    planes.into_iter().for_each(|h| all.extend(h.end()));
    let mut out = vec![132, all.len() as u8];
    out.extend(all);
    out.push(0x80);
    nal_unit(nal::SEI_SUFFIX, 0, &out)
}

/// Eight more bits for a CRC with the polynomial 0x1021.
fn crc(c: u16, byte: u8) -> u16 {
    const TABLE: [u16; 256] = {
        let mut t = [0; 256];
        let mut i = 0;
        while i < 256 {
            let (mut v, mut k) = ((i as u16) << 8, 0);
            while k < 8 {
                v = v << 1 ^ if v >> 15 != 0 { 0x1021 } else { 0 };
                k += 1;
            }
            t[i] = v;
            i += 1;
        }
        t
    };
    (c << 8 | byte as u16) ^ TABLE[(c >> 8) as usize]
}

#[derive(Clone)]
pub struct Md5 {
    state: [u32; 4],
    block: [u8; 64],
    length: u64,
}

impl Md5 {
    fn new() -> Md5 {
        Md5 { state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476], block: [0; 64], length: 0 }
    }

    fn add(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let at = (self.length % 64) as usize;
            let n = data.len().min(64 - at);
            self.block[at..at + n].copy_from_slice(&data[..n]);
            self.length += n as u64;
            data = &data[n..];
            if at + n == 64 {
                self.turn();
            }
        }
    }

    fn turn(&mut self) {
        const SHIFT: [[u32; 4]; 4] = [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]];
        #[rustfmt::skip]
        const ADD: [u32; 64] = [
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
            0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
            0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
            0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
            0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
            0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
            0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
        ];
        let word = |i: usize| u32::from_le_bytes(std::array::from_fn(|k| self.block[4 * i + k]));
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, k) = match i / 16 {
                0 => (b & c | !b & d, i),
                1 => (d & b | !d & c, 5 * i + 1),
                2 => (b ^ c ^ d, 3 * i + 5),
                _ => (c ^ (b | !d), 7 * i),
            };
            let sum = a.wrapping_add(f).wrapping_add(ADD[i]).wrapping_add(word(k % 16));
            (a, d, c, b) = (d, c, b, b.wrapping_add(sum.rotate_left(SHIFT[i / 16][i % 4])));
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d]) {
            *s = s.wrapping_add(v);
        }
    }

    fn end(mut self) -> [u8; 16] {
        let bits = self.length * 8;
        self.add(&[0x80]);
        while self.length % 64 != 56 {
            self.add(&[0]);
        }
        self.add(&bits.to_le_bytes());
        std::array::from_fn(|i| self.state[i / 4].to_le_bytes()[i % 4])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        let of = |kind: Kind, text: &[u8]| {
            let mut h = Hash::new(kind);
            h.row(text, 0);
            h.end().iter().map(|b| format!("{b:02x}")).collect::<String>()
        };
        // (RFC 1321, A.5)
        assert_eq!(of(Kind::Md5, b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(of(Kind::Md5, b"message digest"), "f96b697d7cb7938d525a2f31aaf161d0");
        let digits = b"1234567890".repeat(8);
        assert_eq!(of(Kind::Md5, &digits), "57edf4a22be3c955ac49da2e2107b67a");
        // (bit by bit, as the specification has it)
        let data = [&digits[..], &[0, 0]].concat();
        let c = (0..data.len() * 8).fold(0xffffu32, |c, i| {
            let bit = (data[i >> 3] >> (7 - (i & 7)) & 1) as u32;
            ((c << 1) + bit & 0xffff) ^ (c >> 15 & 1) * 0x1021
        });
        assert_eq!(of(Kind::Crc, &digits), format!("{c:04x}"));
        assert_eq!(of(Kind::Sum, &[1, 1, 1]), format!("{:08x}", 1 + 0 + 3));
    }
}
