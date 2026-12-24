//! MSB-first bit reader tuned for the mantissa loops: reads never fail, bits past the
//! end of the buffer read as zero and the caller checks [`Bits::overrun`] once per block.

pub struct Bits<'a> {
    data: &'a [u8],
    /// Position in bits.
    pos: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Bits<'a> {
        Bits { data, pos: 0 }
    }

    #[inline(always)]
    fn window(&self) -> u64 {
        let i = self.pos >> 3;
        if let Some(b) = self.data.get(i..i + 8) {
            u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        } else {
            let mut v = 0u64;
            for k in 0..8 {
                v = (v << 8) | self.data.get(i + k).copied().unwrap_or(0) as u64;
            }
            v
        }
    }

    /// Read `n` bits (0..=32).
    #[inline(always)]
    pub fn read(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        let v = (self.window() << (self.pos & 7)) >> (64 - n);
        self.pos += n as usize;
        v as u32
    }

    /// Read `n` bits (1..=32) as a two's complement number.
    #[inline(always)]
    pub fn read_signed(&mut self, n: u32) -> i32 {
        debug_assert!((1..=32).contains(&n));
        let v = ((self.window() << (self.pos & 7)) as i64) >> (64 - n);
        self.pos += n as usize;
        v as i32
    }

    #[inline(always)]
    pub fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    #[inline]
    pub fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Bits left; negative values are clamped to zero.
    #[inline]
    pub fn left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    /// The reader ran past the end of the data.
    #[inline]
    pub fn overrun(&self) -> bool {
        self.pos > self.data.len() * 8
    }
}
