//! MSB-first bit reader with a 64 bit window, tuned for Huffman decoding: most reads
//! are a shift of the window, which is topped up eight bytes at a time.
//!
//! Same contract as `fffmpeg_core::bits::BitReader`: `read` fails with `Eof` past the
//! end, `peek` / `skip` see zero bits there (the caller checks `position`).
use fffmpeg_core::{Error, Result};

pub struct BitReader<'a> {
    data: &'a [u8],
    /// Next byte to load into the window (may run past the end: zero padding).
    pos: usize,
    /// Unread bits, left aligned. Bits below the `n` valid ones are either zero or
    /// already the correct upcoming bits.
    acc: u64,
    /// Number of valid bits in `acc`.
    n: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0, acc: 0, n: 0 }
    }

    /// The plain reader at the same position.
    pub fn plain(&self) -> fffmpeg_core::bits::BitReader<'a> {
        let mut r = fffmpeg_core::bits::BitReader::new(self.data);
        r.skip(self.position());
        r
    }

    /// Bit position from the start.
    #[inline]
    pub fn position(&self) -> usize {
        self.pos * 8 - self.n as usize
    }

    #[inline]
    pub fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.position())
    }

    /// Top the window up to at least 56 valid bits.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(chunk) = self.data.get(self.pos..self.pos + 8) {
            let w = u64::from_be_bytes(chunk.try_into().unwrap());
            self.acc |= w >> self.n;
            self.pos += ((63 - self.n) >> 3) as usize;
            self.n |= 56;
        } else {
            self.refill_slow();
        }
    }

    #[cold]
    fn refill_slow(&mut self) {
        while self.n < 56 {
            let b = self.data.get(self.pos).copied().unwrap_or(0);
            self.acc |= (b as u64) << (56 - self.n);
            self.pos += 1;
            self.n += 8;
        }
    }

    /// Peek up to 32 bits, zero padded past the end.
    #[inline(always)]
    pub fn peek(&mut self, k: u32) -> u32 {
        debug_assert!(k <= 32);
        if self.n < k {
            self.refill();
        }
        ((self.acc >> 1) >> (63 - k)) as u32
    }

    /// Drop `k` bits that were just peeked.
    #[inline(always)]
    pub fn consume(&mut self, k: u32) {
        debug_assert!(k <= self.n);
        self.acc <<= k;
        self.n -= k;
    }

    /// Skip any number of bits.
    #[inline]
    pub fn skip(&mut self, k: usize) {
        if k <= self.n as usize {
            self.consume(k as u32);
        } else {
            self.seek(self.position() + k);
        }
    }

    pub fn seek(&mut self, bit: usize) {
        self.pos = bit >> 3;
        self.acc = 0;
        self.n = 0;
        let rest = (bit & 7) as u32;
        if rest != 0 {
            self.refill();
            self.consume(rest);
        }
    }

    /// Read `k` (0..=32) bits. Fails with `Eof` when reading past the end.
    #[inline]
    pub fn read(&mut self, k: u32) -> Result<u32> {
        if k as usize > self.bits_left() {
            return Err(Error::Eof);
        }
        let v = self.peek(k);
        self.consume(k);
        Ok(v)
    }

    /// Read `k` bits as a two's complement signed value.
    #[inline]
    pub fn read_signed(&mut self, k: u32) -> Result<i32> {
        if k == 0 {
            return Ok(0);
        }
        let v = self.read(k)?;
        Ok(((v << (32 - k)) as i32) >> (32 - k))
    }

    pub fn align(&mut self) {
        let off = self.position() & 7;
        if off != 0 {
            self.skip(8 - off);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::bits::BitReader as Reference;

    #[test]
    fn agrees_with_the_core_reader() {
        let mut seed = 0x2545_f491u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for len in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 40, 333] {
            let data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            for _ in 0..50 {
                let mut a = BitReader::new(&data);
                let mut b = Reference::new(&data);
                for _ in 0..400 {
                    let k = next() % 33;
                    match next() % 6 {
                        0 => {
                            assert_eq!(a.peek(k), b.peek(k));
                        }
                        1 => {
                            let k = (next() % 70) as usize;
                            a.skip(k);
                            b.skip(k);
                        }
                        2 => {
                            a.align();
                            b.align();
                        }
                        3 => {
                            let k = k.max(1);
                            assert_eq!(a.read_signed(k).ok(), b.read_signed(k).ok());
                        }
                        _ => {
                            assert_eq!(a.read(k).ok(), b.read(k).ok());
                        }
                    }
                    assert_eq!(a.position(), b.position());
                    assert_eq!(a.bits_left(), b.bits_left());
                }
            }
        }
    }
}
