//! Bit level readers and writers.
use crate::error::{Error, Result};

/// MSB-first bit reader (MPEG / JPEG / FLAC / H.26x style).
#[derive(Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Position in bits.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }
    /// Bit position from the start.
    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }
    #[inline]
    pub fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bits_left() == 0
    }
    pub fn seek_bits(&mut self, pos: usize) {
        self.pos = pos;
    }

    /// Peek up to 32 bits, zero padded past the end.
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        let byte = self.pos >> 3;
        let mut v: u64 = 0;
        if byte + 8 <= self.data.len() {
            v = u64::from_be_bytes(self.data[byte..byte + 8].try_into().unwrap());
        } else {
            for i in 0..8 {
                v = (v << 8) | *self.data.get(byte + i).unwrap_or(&0) as u64;
            }
        }
        let shift = 64 - n as usize - (self.pos & 7);
        ((v >> shift) & ((1u64 << n) - 1)) as u32
    }

    #[inline]
    pub fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    /// Read `n` (0..=32) bits. Fails with `Eof` when reading past the end.
    #[inline]
    pub fn read(&mut self, n: u32) -> Result<u32> {
        if n as usize > self.bits_left() {
            return Err(Error::Eof);
        }
        let v = self.peek(n);
        self.pos += n as usize;
        Ok(v)
    }
    /// Read up to 64 bits.
    pub fn read_u64(&mut self, n: u32) -> Result<u64> {
        if n <= 32 {
            return Ok(self.read(n)? as u64);
        }
        let hi = self.read(n - 32)? as u64;
        let lo = self.read(32)? as u64;
        Ok((hi << 32) | lo)
    }
    #[inline]
    pub fn read_bit(&mut self) -> Result<bool> {
        Ok(self.read(1)? != 0)
    }
    /// Read `n` bits as a two's complement signed value.
    #[inline]
    pub fn read_signed(&mut self, n: u32) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read(n)?;
        Ok(((v << (32 - n)) as i32) >> (32 - n))
    }
    /// Count leading zero bits and consume them plus the terminating 1 bit (unary code).
    #[inline]
    pub fn read_unary(&mut self) -> Result<u32> {
        let mut count = 0u32;
        loop {
            let left = self.bits_left();
            if left == 0 {
                return Err(Error::Eof);
            }
            let n = left.min(32) as u32;
            let v = self.peek(n) << (32 - n);
            if v == 0 {
                count += n;
                self.pos += n as usize;
            } else {
                let lz = v.leading_zeros();
                count += lz;
                self.pos += lz as usize + 1;
                return Ok(count);
            }
        }
    }
    /// Unsigned Exp-Golomb (H.264 `ue(v)`).
    pub fn read_ue(&mut self) -> Result<u32> {
        let zeros = self.read_unary()?;
        if zeros > 32 {
            return Err(Error::invalid("exp-golomb code too long"));
        }
        if zeros == 0 {
            return Ok(0);
        }
        if zeros == 32 {
            return Ok(u32::MAX);
        }
        Ok((1u32 << zeros) - 1 + self.read(zeros)?)
    }
    /// Signed Exp-Golomb (H.264 `se(v)`).
    pub fn read_se(&mut self) -> Result<i32> {
        let k = self.read_ue()?;
        let v = ((k as i64 + 1) / 2) as i32;
        Ok(if k & 1 == 1 { v } else { -v })
    }
    #[inline]
    pub fn is_aligned(&self) -> bool {
        self.pos & 7 == 0
    }
    #[inline]
    pub fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }
    /// Remaining bytes starting at the (aligned) current position.
    pub fn remaining_bytes(&self) -> &'a [u8] {
        let b = ((self.pos + 7) >> 3).min(self.data.len());
        &self.data[b..]
    }
}

/// LSB-first bit reader (Deflate / Vorbis / GIF style).
#[derive(Clone)]
pub struct BitReaderLe<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReaderLe<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReaderLe { data, pos: 0 }
    }
    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }
    #[inline]
    pub fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        let byte = self.pos >> 3;
        let mut v: u64 = 0;
        if byte + 8 <= self.data.len() {
            v = u64::from_le_bytes(self.data[byte..byte + 8].try_into().unwrap());
        } else {
            for i in 0..8 {
                v |= (*self.data.get(byte + i).unwrap_or(&0) as u64) << (8 * i);
            }
        }
        ((v >> (self.pos & 7)) & ((1u64 << n) - 1)) as u32
    }
    #[inline]
    pub fn skip(&mut self, n: usize) {
        self.pos += n;
    }
    #[inline]
    pub fn read(&mut self, n: u32) -> Result<u32> {
        if n as usize > self.bits_left() {
            return Err(Error::Eof);
        }
        let v = self.peek(n);
        self.pos += n as usize;
        Ok(v)
    }
    #[inline]
    pub fn read_bit(&mut self) -> Result<bool> {
        Ok(self.read(1)? != 0)
    }
    pub fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }
}

/// MSB-first bit writer.
#[derive(Default, Clone)]
pub struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    /// Number of valid bits in `acc` (< 8 after each put).
    nbits: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_capacity(bytes: usize) -> Self {
        BitWriter { out: Vec::with_capacity(bytes), acc: 0, nbits: 0 }
    }
    /// Write the low `n` (0..=32) bits of `v`.
    #[inline]
    pub fn put(&mut self, n: u32, v: u32) {
        debug_assert!(n <= 32);
        if n == 0 {
            return;
        }
        let v = (v as u64) & ((1u64 << n) - 1);
        self.acc = (self.acc << n) | v;
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.out.push((self.acc >> self.nbits) as u8);
        }
    }
    pub fn put_u64(&mut self, n: u32, v: u64) {
        if n > 32 {
            self.put(n - 32, (v >> 32) as u32);
            self.put(32, v as u32);
        } else {
            self.put(n, v as u32);
        }
    }
    #[inline]
    pub fn put_bit(&mut self, b: bool) {
        self.put(1, b as u32);
    }
    pub fn put_signed(&mut self, n: u32, v: i32) {
        self.put(n, v as u32);
    }
    /// `count` zero bits followed by a one bit.
    pub fn put_unary(&mut self, mut count: u32) {
        while count >= 32 {
            self.put(32, 0);
            count -= 32;
        }
        self.put(count + 1, 1);
    }
    pub fn put_ue(&mut self, v: u32) {
        let x = v as u64 + 1;
        let bits = 64 - x.leading_zeros();
        self.put(bits - 1, 0);
        self.put_u64(bits, x);
    }
    pub fn put_se(&mut self, v: i32) {
        let k = if v > 0 { (v as u32) * 2 - 1 } else { (-(v as i64) as u32) * 2 };
        self.put_ue(k);
    }
    /// Bits written so far.
    pub fn bit_len(&self) -> usize {
        self.out.len() * 8 + self.nbits as usize
    }
    pub fn is_aligned(&self) -> bool {
        self.nbits == 0
    }
    /// Pad with zero bits to a byte boundary.
    pub fn align(&mut self) {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.put(pad, 0);
        }
    }
    /// Pad with one bits to a byte boundary (JPEG).
    pub fn align_ones(&mut self) {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.put(pad, (1 << pad) - 1);
        }
    }
    /// Append whole bytes (writer must be byte aligned).
    pub fn put_bytes(&mut self, b: &[u8]) {
        debug_assert!(self.nbits == 0);
        self.out.extend_from_slice(b);
    }
    /// Bytes completed so far (excludes a partial trailing byte).
    pub fn bytes(&self) -> &[u8] {
        &self.out
    }
    /// Zero-pad to a byte boundary and return the buffer.
    pub fn finish(mut self) -> Vec<u8> {
        self.align();
        self.out
    }
}

/// LSB-first bit writer.
#[derive(Default, Clone)]
pub struct BitWriterLe {
    out: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriterLe {
    pub fn new() -> Self {
        Self::default()
    }
    #[inline]
    pub fn put(&mut self, n: u32, v: u32) {
        debug_assert!(n <= 32);
        if n == 0 {
            return;
        }
        let v = (v as u64) & ((1u64 << n) - 1);
        self.acc |= v << self.nbits;
        self.nbits += n;
        while self.nbits >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }
    pub fn align(&mut self) {
        if self.nbits > 0 {
            self.out.push(self.acc as u8);
            self.acc = 0;
            self.nbits = 0;
        }
    }
    pub fn put_bytes(&mut self, b: &[u8]) {
        debug_assert!(self.nbits == 0);
        self.out.extend_from_slice(b);
    }
    pub fn bit_len(&self) -> usize {
        self.out.len() * 8 + self.nbits as usize
    }
    pub fn finish(mut self) -> Vec<u8> {
        self.align();
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_msb() {
        let mut w = BitWriter::new();
        w.put(3, 5);
        w.put(13, 0x1abc);
        w.put_ue(0);
        w.put_ue(7);
        w.put_se(-3);
        w.put_se(4);
        w.put_unary(40);
        w.put(32, 0xdeadbeef);
        w.put_signed(5, -7);
        let b = w.finish();
        let mut r = BitReader::new(&b);
        assert_eq!(r.read(3).unwrap(), 5);
        assert_eq!(r.read(13).unwrap(), 0x1abc);
        assert_eq!(r.read_ue().unwrap(), 0);
        assert_eq!(r.read_ue().unwrap(), 7);
        assert_eq!(r.read_se().unwrap(), -3);
        assert_eq!(r.read_se().unwrap(), 4);
        assert_eq!(r.read_unary().unwrap(), 40);
        assert_eq!(r.read(32).unwrap(), 0xdeadbeef);
        assert_eq!(r.read_signed(5).unwrap(), -7);
    }
    #[test]
    fn roundtrip_lsb() {
        let mut w = BitWriterLe::new();
        w.put(3, 5);
        w.put(17, 0x1abcd);
        w.put(32, 0xdeadbeef);
        let b = w.finish();
        let mut r = BitReaderLe::new(&b);
        assert_eq!(r.read(3).unwrap(), 5);
        assert_eq!(r.read(17).unwrap(), 0x1abcd);
        assert_eq!(r.read(32).unwrap(), 0xdeadbeef);
    }
}
