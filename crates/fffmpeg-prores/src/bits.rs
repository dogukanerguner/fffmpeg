//! Bits, the highest of each byte first.

/// Reads one component of a slice.
#[derive(Clone, Copy)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Bits read.
    pos: usize,
    /// Bits up to and including the last 1. What follows is padding: every codeword has a 1.
    end: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> BitReader<'a> {
        let end = match data.iter().rposition(|&b| b != 0) {
            Some(i) => i * 8 + 8 - data[i].trailing_zeros() as usize,
            None => 0,
        };
        BitReader { data, pos: 0, end }
    }

    /// Is there another codeword?
    #[inline(always)]
    pub fn more(&self) -> bool {
        self.pos < self.end
    }

    /// Is there anything left, padding included?
    pub fn inside(&self) -> bool {
        self.pos < self.data.len() * 8
    }

    /// The next bits from the highest down, at least 57 of them; zeros behind the end.
    #[inline(always)]
    pub fn peek(&self) -> u64 {
        let at = self.pos >> 3;
        let word = match self.data.get(at..at + 8) {
            Some(b) => u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            None => self.last(at),
        };
        word << (self.pos & 7)
    }

    #[inline(never)]
    fn last(&self, at: usize) -> u64 {
        let mut b = [0; 8];
        if let Some(rest) = self.data.get(at..) {
            let n = rest.len().min(8);
            b[..n].copy_from_slice(&rest[..n]);
        }
        u64::from_be_bytes(b)
    }

    #[inline(always)]
    pub fn skip(&mut self, bits: usize) {
        self.pos += bits;
    }
}

/// Writes one slice.
#[derive(Default)]
pub struct BitWriter {
    pub data: Vec<u8>,
    word: u64,
    /// Bits in `word`, below 32.
    held: u32,
}

impl BitWriter {
    /// Write the lowest `len` bits (32 at most) of `v`, which has no others.
    #[inline(always)]
    pub fn put(&mut self, v: u32, len: u32) {
        debug_assert!(len <= 32 && (len == 32 || v >> len == 0));
        self.word = self.word << len | u64::from(v);
        self.held += len;
        if self.held >= 32 {
            self.held -= 32;
            self.data.extend_from_slice(&((self.word >> self.held) as u32).to_be_bytes());
        }
    }

    /// Fill the last byte with zeros.
    pub fn align(&mut self) {
        while self.held > 0 {
            let byte = if self.held >= 8 { self.word >> (self.held - 8) } else { self.word << (8 - self.held) };
            self.data.push(byte as u8);
            self.held = self.held.saturating_sub(8);
        }
        self.word = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_is_read() {
        let mut w = BitWriter::default();
        let items: Vec<(u32, u32)> =
            (0..500u32).map(|i| (i % 32 + 1, i.wrapping_mul(0x9e37_79b9))).map(|(n, v)| (v >> (32 - n), n)).collect();
        items.iter().for_each(|&(v, n)| w.put(v, n));
        w.put(1, 1);
        w.align();
        let mut r = BitReader::new(&w.data);
        for (v, n) in items {
            assert!(r.more());
            assert_eq!((r.peek() >> (64 - n)) as u32, v);
            r.skip(n as usize);
        }
        assert!(r.more());
        r.skip(1);
        assert!(!r.more());
        r.skip(100);
        assert_eq!(r.peek(), 0);
        assert!(!BitReader::new(&[0, 0]).more());
    }
}
