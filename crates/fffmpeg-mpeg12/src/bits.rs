//! Reading and writing bits, the most significant one first.

/// Reads past the end give zeros; [`Bits::overrun`] tells.
#[derive(Clone, Copy)]
pub(crate) struct Bits<'a> {
    data: &'a [u8],
    next: usize,
    /// The bits ahead, the next one on top.
    cache: u64,
    have: u32,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Bits<'a> {
        let mut b = Bits { data, next: 0, cache: 0, have: 0 };
        b.refill();
        b
    }

    #[inline(always)]
    fn refill(&mut self) {
        if let Some(Ok(eight)) = self.data.get(self.next..self.next + 8).map(<[u8; 8]>::try_from) {
            self.cache |= u64::from_be_bytes(eight) >> self.have;
            // (whole bytes up to 56 bits or more)
            self.next += ((63 - self.have) >> 3) as usize;
            self.have |= 56;
        } else {
            self.refill_at_end();
        }
    }

    #[cold]
    fn refill_at_end(&mut self) {
        while self.have <= 56 {
            let b = self.data.get(self.next).copied().unwrap_or(0);
            self.cache |= u64::from(b) << (56 - self.have);
            self.next += 1;
            self.have += 8;
        }
    }

    /// Have 56 bits at least.
    #[inline(always)]
    pub fn fill(&mut self) {
        self.refill();
    }

    /// Drop up to 32 bits without filling up.
    #[inline(always)]
    pub fn drop(&mut self, n: u32) {
        self.cache <<= n;
        self.have -= n;
    }

    /// Drop as many bits as the lowest six of `code` say, and give the last one of them as 0 or -1.
    /// (Those six are what a shift looks at anyway: the next code waits for nothing else.)
    #[inline(always)]
    pub fn drop_signed(&mut self, code: u32) -> i32 {
        let sign = (self.cache.wrapping_shl(code.wrapping_sub(1)) as i64 >> 63) as i32;
        self.cache = self.cache.wrapping_shl(code);
        self.have -= code & 63;
        sign
    }

    /// The next `n` bits (1 to 32), which stay.
    #[inline(always)]
    pub fn peek(&self, n: u32) -> u32 {
        (self.cache >> (64 - n)) as u32
    }

    /// Drop `n` bits (up to 32).
    #[inline(always)]
    pub fn skip(&mut self, n: u32) {
        self.cache <<= n;
        self.have -= n;
        if self.have < 32 {
            self.refill();
        }
    }

    #[inline(always)]
    pub fn get(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.skip(n);
        v
    }

    #[inline(always)]
    pub fn flag(&mut self) -> bool {
        self.get(1) != 0
    }

    /// How many bits were read.
    #[inline(always)]
    pub fn position(&self) -> usize {
        self.next * 8 - self.have as usize
    }

    /// More was read than there is.
    pub fn overrun(&self) -> bool {
        self.next * 8 > self.data.len() * 8 + self.have as usize
    }

    /// Nothing but zeros is left (the stuffing in front of a start code).
    pub fn at_end(&self) -> bool {
        self.peek(23) == 0
    }
}

#[derive(Default)]
pub(crate) struct Writer {
    /// What is written, and behind it room for more.
    out: Vec<u8>,
    at: usize,
    pen: Pen,
}

/// The bits that do not fill a byte yet, up to 7, the first one highest.
#[derive(Clone, Copy, Default)]
pub(crate) struct Pen {
    cache: u64,
    have: u32,
}

impl Pen {
    /// Append the low `n` bits (0 to 32) of `v`; `out` goes on at `at`. (Eight bytes are
    /// written whatever `n` is, which needs no branch; without room for them nothing is.)
    #[inline(always)]
    pub fn put(&mut self, out: &mut [u8], at: &mut usize, v: u32, n: u32) {
        debug_assert!(n == 32 || v >> n == 0, "{v:#x} in {n} bits");
        debug_assert!(self.have < 8 && n <= 32);
        self.have += n;
        self.cache |= u64::from(v) << ((64 - self.have) & 63);
        if let Some(to) = out.get_mut(*at..).and_then(|o| o.first_chunk_mut::<8>()) {
            *to = self.cache.to_be_bytes();
        }
        *at += (self.have >> 3) as usize;
        self.cache <<= self.have & 56;
        self.have &= 7;
    }
}

impl Writer {
    /// Append the low `n` bits (0 to 32) of `v`.
    #[inline(always)]
    pub fn put(&mut self, v: u32, n: u32) {
        if self.out.len() < self.at + 8 {
            self.grow(8);
        }
        self.pen.put(&mut self.out, &mut self.at, v, n);
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, more: usize) {
        let len = (self.at + more).max(self.out.len() * 2).max(1 << 12);
        self.out.resize(len, 0);
    }

    /// For many bits at once, up to `most` bytes: see [`Pen::put`]. [`Writer::back`] has to
    /// get the pen and the place.
    #[inline(always)]
    pub fn lend(&mut self, most: usize) -> (Pen, &mut [u8], usize) {
        if self.out.len() < self.at + most + 8 {
            self.grow(most + 8);
        }
        (self.pen, &mut self.out, self.at)
    }

    #[inline(always)]
    pub fn back(&mut self, pen: Pen, at: usize) {
        (self.pen, self.at) = (pen, at);
    }

    /// How many bits are written.
    pub fn len(&self) -> u64 {
        self.at as u64 * 8 + u64::from(self.pen.have)
    }

    /// Fill the last byte with zeros.
    pub fn align(&mut self) {
        self.put(0, (8 - self.pen.have) % 8);
    }

    pub fn start_code(&mut self, code: u8) {
        self.bytes(&[0, 0, 1, code]);
    }

    /// Append whole bytes, after filling the last one.
    pub fn bytes(&mut self, b: &[u8]) {
        self.align();
        self.out.truncate(self.at);
        self.out.extend_from_slice(b);
        self.at = self.out.len();
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.align();
        self.out.truncate(self.at);
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_is_read() {
        let mut w = Writer::default();
        let items: Vec<(u32, u32)> =
            (0..500u32).map(|i| (i % 32 + 1, i.wrapping_mul(2654435761) >> (31 - i % 32))).collect();
        for &(n, v) in &items {
            w.put(v, n);
        }
        let data = w.finish();
        assert_eq!(data.len(), items.iter().map(|i| i.0 as usize).sum::<usize>().div_ceil(8));
        let mut r = Bits::new(&data);
        for &(n, v) in &items {
            assert_eq!(r.get(n), v, "{n} bits");
        }
        assert!(!r.overrun() && r.at_end());
        r.get(32);
        assert!(r.overrun());
    }
}
