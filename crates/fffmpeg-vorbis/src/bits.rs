//! Bit reader: Vorbis packs the first value into the lowest bits of the first byte.

/// Zero bytes a buffer needs behind its data so that refills can load whole words.
pub const PADDING: usize = 16;

#[derive(Clone, Copy)]
pub struct Bits<'a> {
    /// The data and at least [`PADDING`] more bytes.
    data: &'a [u8],
    /// Number of bits of the packet.
    len: usize,
    /// Next byte to load.
    pos: usize,
    buf: u64,
    /// Valid bits in `buf`.
    have: u32,
}

impl<'a> Bits<'a> {
    /// `data` holds the packet followed by [`PADDING`] zero bytes.
    pub fn new(data: &'a [u8]) -> Bits<'a> {
        let len = data.len().checked_sub(PADDING).expect("padded buffer");
        Bits { data, len: len * 8, pos: 0, buf: 0, have: 0 }
    }

    /// At least 56 valid bits afterwards (zeros behind the end of the packet).
    #[inline(always)]
    fn refill(&mut self) {
        let word = match self.data.get(self.pos..self.pos + 8) {
            Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
            None => 0,
        };
        self.buf |= word << self.have;
        let bytes = (63 - self.have) >> 3;
        self.pos += bytes as usize;
        self.have += bytes * 8;
    }

    /// The next 32 bits, the first one lowest.
    #[inline(always)]
    pub fn peek(&mut self) -> u32 {
        if self.have < 32 {
            self.refill();
        }
        self.buf as u32
    }

    /// Consume `n` bits (at most 32) that [`Bits::peek`] returned.
    #[inline(always)]
    pub fn skip(&mut self, n: u32) {
        self.buf >>= n;
        self.have -= n;
    }

    /// `n` (at most 32) bits as a number.
    #[inline(always)]
    pub fn get(&mut self, n: u32) -> u32 {
        let v = self.peek() as u64 & ((1u64 << n) - 1);
        self.skip(n);
        v as u32
    }

    #[inline(always)]
    pub fn flag(&mut self) -> bool {
        self.get(1) != 0
    }

    /// Bits consumed so far.
    #[inline(always)]
    pub fn used(&self) -> usize {
        self.pos * 8 - self.have as usize
    }

    /// Bits left in the packet.
    #[inline(always)]
    pub fn left(&self) -> usize {
        self.len.saturating_sub(self.used())
    }

    /// More bits were consumed than the packet has.
    #[inline(always)]
    pub fn overrun(&self) -> bool {
        self.used() > self.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_lowest_bits_first_and_notices_the_end() {
        let mut data = vec![0b1010_0110, 0xff, 1, 2, 3, 4, 5, 6, 7, 8];
        data.extend([0; PADDING]);
        let mut b = Bits::new(&data);
        assert_eq!((b.get(1), b.get(2), b.get(5)), (0, 3, 0b10100));
        assert_eq!(b.get(0), 0);
        assert_eq!(b.get(16), 0x1ff);
        assert_eq!(b.get(32), 0x05040302);
        assert_eq!((b.used(), b.left()), (56, 24));
        assert_eq!(b.get(24), 0x080706);
        assert!(!b.overrun());
        for _ in 0..40 {
            assert_eq!(b.get(31), 0);
        }
        assert!(b.overrun() && b.left() == 0);
    }
}
