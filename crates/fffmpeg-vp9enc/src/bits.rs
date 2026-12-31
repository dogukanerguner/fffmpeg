//! Writing bits and arithmetic code (the reverse of sections 4.9 and 9.2 of the specification).

/// Bits of the uncompressed header.
#[derive(Default)]
pub struct BitWriter {
    pub bytes: Vec<u8>,
    free: u32,
}

impl BitWriter {
    pub fn put(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            if self.free == 0 {
                self.bytes.push(0);
                self.free = 8;
            }
            self.free -= 1;
            *self.bytes.last_mut().unwrap() |= ((v >> i & 1) as u8) << self.free;
        }
    }
    pub fn flag(&mut self, v: bool) {
        self.put(v as u32, 1);
    }
    /// A magnitude of `n` bits and a sign.
    pub fn signed(&mut self, v: i32, n: u32) {
        self.put(v.unsigned_abs(), n);
        self.flag(v < 0);
    }
}

/// The arithmetic encoder.
pub struct BoolEncoder {
    out: Vec<u8>,
    /// 8 bits the next split changes, above them `bits` that only a carry does.
    low: u64,
    range: u32,
    bits: i32,
}

impl Default for BoolEncoder {
    fn default() -> Self {
        let mut e = BoolEncoder { out: Vec::new(), low: 0, range: 255, bits: 0 };
        // the marker
        e.put(128, false);
        e
    }
}

impl BoolEncoder {
    /// A boolean that is false with probability `p` / 256.
    #[inline(always)]
    pub fn put(&mut self, p: u8, bit: bool) {
        let split = 1 + (((self.range - 1) * p as u32) >> 8);
        let range = if bit { self.range - split } else { split };
        if bit {
            self.low += split as u64;
        }
        let shift = range.leading_zeros() - 24;
        self.range = range << shift;
        self.low <<= shift;
        self.bits += shift as i32;
        if self.bits >= 40 {
            self.flush();
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        while self.bits >= 8 {
            // `bits` settled ones stand above the lowest 8
            let byte = self.low >> self.bits;
            if byte > 0xff {
                self.carry();
            }
            self.out.push(byte as u8);
            self.low &= (1 << self.bits) - 1;
            self.bits -= 8;
        }
    }

    fn carry(&mut self) {
        for b in self.out.iter_mut().rev() {
            *b = b.wrapping_add(1);
            if *b != 0 {
                break;
            }
        }
    }

    pub fn literal(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            self.put(128, v >> i & 1 == 1);
        }
    }

    /// The bytes, without anything at the end that could be taken for the index of a superframe.
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.put(128, false);
        }
        self.flush();
        if self.out.last().is_some_and(|b| b & 0xe0 == 0xc0) {
            self.out.push(0);
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_vp9::boolcoder::BoolDecoder;

    #[test]
    fn what_is_written_is_read() {
        let mut s = 1u32;
        let mut next = move || {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            s >> 16
        };
        for n in [0, 1, 7, 100, 20000] {
            let v: Vec<(u8, bool)> = (0..n)
                .map(|_| {
                    let p = (next() % 255 + 1) as u8;
                    (p, next() % 256 >= p as u32)
                })
                .collect();
            let mut e = BoolEncoder::default();
            v.iter().for_each(|(p, b)| e.put(*p, *b));
            let bytes = e.finish();
            let mut d = BoolDecoder::new(&bytes).unwrap();
            for (p, b) in &v {
                assert_eq!(d.read(*p), *b);
            }
        }
    }
}
