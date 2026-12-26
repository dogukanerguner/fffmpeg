//! MSB-first bit writer.

/// Something bits can be put into: a buffer or a counter.
pub trait Sink {
    /// The low `bits` (at most 16) of `value`.
    fn put(&mut self, bits: u32, value: u32);
    #[inline]
    fn flag(&mut self, value: bool) {
        self.put(1, value as u32);
    }
}

pub struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    /// Bits in `acc`, less than 32 between calls.
    held: u32,
}

impl BitWriter {
    pub fn new(mut out: Vec<u8>, capacity: usize) -> BitWriter {
        out.clear();
        out.reserve(capacity + 8);
        BitWriter { out, acc: 0, held: 0 }
    }

    /// Bits written so far.
    pub fn len(&self) -> usize {
        self.out.len() * 8 + self.held as usize
    }

    /// The bytes, the last one filled up with zeros.
    pub fn finish(mut self) -> Vec<u8> {
        let bytes = self.held.div_ceil(8) as usize;
        let last = (self.acc << (64 - self.held.max(1)) >> 32) as u32;
        if bytes > 0 {
            self.out.extend_from_slice(&last.to_be_bytes()[..bytes]);
        }
        self.out
    }
}

impl Sink for BitWriter {
    #[inline(always)]
    fn put(&mut self, bits: u32, value: u32) {
        debug_assert!(bits <= 16 && value >> bits == 0, "{value} in {bits} bits");
        self.acc = self.acc << bits | value as u64;
        self.held += bits;
        if self.held >= 32 {
            self.held -= 32;
            self.out.extend_from_slice(&((self.acc >> self.held) as u32).to_be_bytes());
        }
    }
}
