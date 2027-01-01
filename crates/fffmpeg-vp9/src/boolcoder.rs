//! The arithmetic decoder (section 9.2 of the specification).
use fffmpeg_core::{Error, Result};

/// Reads booleans of known probability from one partition. Past its end come zeros.
#[derive(Clone)]
pub struct BoolDecoder<'a> {
    data: &'a [u8],
    /// The next bits, the highest first.
    value: u64,
    /// How many of them are there.
    bits: i32,
    /// Once the end was met: what `bits` is when all there were are used.
    empty: i32,
    range: u32,
}

impl<'a> BoolDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Result<BoolDecoder<'a>> {
        if data.is_empty() {
            return Err(Error::invalid("vp9: empty partition"));
        }
        let mut d = BoolDecoder { data, value: 0, bits: 0, empty: i32::MIN, range: 255 };
        if d.read(128) {
            return Err(Error::invalid("vp9: marker bit set"));
        }
        Ok(d)
    }

    #[inline(always)]
    fn fill(&mut self) {
        if let Some(b) = self.data.first_chunk::<8>() {
            self.value |= u64::from_be_bytes(*b) >> self.bits;
            let n = (63 - self.bits) >> 3;
            self.data = &self.data[n as usize..];
            self.bits += n * 8;
        } else {
            self.fill_end();
        }
    }

    #[cold]
    fn fill_end(&mut self) {
        while self.bits <= 56 {
            match self.data.split_first() {
                Some((b, rest)) => {
                    self.value |= (*b as u64) << (56 - self.bits);
                    self.data = rest;
                    self.bits += 8;
                }
                None => {
                    self.empty = (1 << 30) - self.bits;
                    self.bits = 1 << 30;
                }
            }
        }
    }

    /// How many bits were used that are not there.
    pub fn missing(&self) -> i32 {
        self.empty.saturating_sub(self.bits).max(0)
    }

    /// A boolean that is false with probability `p` / 256.
    #[inline(always)]
    pub fn read(&mut self, p: u8) -> bool {
        if self.bits < 16 {
            self.fill();
        }
        let split = 1 + (((self.range - 1) * p as u32) >> 8);
        let big = (split as u64) << 56;
        let bit = self.value >= big;
        let range = if bit { self.range - split } else { split };
        self.value -= if bit { big } else { 0 };
        let shift = range.leading_zeros() - 24;
        self.range = range << shift;
        self.value <<= shift;
        self.bits -= shift as i32;
        bit
    }

    #[inline(always)]
    pub fn literal(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |x, _| x << 1 | self.read(128) as u32)
    }

    /// A value coded with a tree (9.3.3): positive entries point into it, the others are leaves.
    #[inline(always)]
    pub fn tree(&mut self, tree: &[i8], probs: &[u8]) -> usize {
        let mut n = 0;
        loop {
            n = tree[n + self.read(probs[n >> 1]) as usize] as isize as usize;
            if n as isize <= 0 {
                return (n as isize).unsigned_abs();
            }
        }
    }
}
