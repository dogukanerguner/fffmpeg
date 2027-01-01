//! Writing bits, and NAL units (H.265 clause 7.3.1, annex B).

/// Bits from the most significant on.
#[derive(Clone, Debug, Default)]
pub struct BitWriter {
    out: Vec<u8>,
    /// Bits that do not fill a byte yet, and how many.
    rest: u64,
    n: u32,
}

impl BitWriter {
    pub fn new() -> BitWriter {
        BitWriter::default()
    }

    /// The lowest `n` (up to 32) bits of `v`.
    pub fn put(&mut self, n: u32, v: u32) {
        debug_assert!(n <= 32 && (n == 32 || v >> n == 0));
        self.rest = self.rest << n | v as u64;
        self.n += n;
        while self.n >= 8 {
            self.n -= 8;
            self.out.push((self.rest >> self.n) as u8);
        }
    }

    pub fn flag(&mut self, v: bool) {
        self.put(1, v as u32);
    }

    /// Exp-Golomb code.
    pub fn ue(&mut self, v: u32) {
        let v = v as u64 + 1;
        let bits = 64 - v.leading_zeros();
        self.put(bits - 1, 0);
        if bits == 33 {
            self.flag(true);
            return self.put(32, v as u32);
        }
        self.put(bits, v as u32);
    }

    /// The same for numbers with a sign.
    pub fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v as u32 - 1 } else { 2 * v.unsigned_abs() });
    }

    /// Bits written.
    pub fn len(&self) -> usize {
        self.out.len() * 8 + self.n as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A one and zeros up to the next byte: the end of a parameter set or of a slice header.
    pub fn trail(&mut self) {
        self.flag(true);
        let n = (8 - self.n) % 8;
        self.put(n, 0);
    }

    /// Fills the last byte of a message, if something is left of it.
    pub fn align(&mut self) {
        if self.n != 0 {
            self.trail();
        }
    }

    /// The bytes; what does not fill the last one is lost.
    pub fn bytes(self) -> Vec<u8> {
        debug_assert!(self.n == 0);
        self.out
    }
}

/// Types of NAL units.
pub mod nal {
    pub const TRAIL_N: u8 = 0;
    pub const TRAIL_R: u8 = 1;
    pub const TSA_N: u8 = 2;
    pub const TSA_R: u8 = 3;
    pub const RADL_N: u8 = 6;
    pub const RADL_R: u8 = 7;
    pub const RASL_N: u8 = 8;
    pub const RASL_R: u8 = 9;
    pub const IDR_W_RADL: u8 = 19;
    pub const IDR_N_LP: u8 = 20;
    pub const CRA: u8 = 21;
    pub const VPS: u8 = 32;
    pub const SPS: u8 = 33;
    pub const PPS: u8 = 34;
    pub const AUD: u8 = 35;
    pub const FD: u8 = 38;
    pub const SEI: u8 = 39;
    pub const SEI_SUFFIX: u8 = 40;
}

/// The header of a NAL unit and its payload, in which no three bytes look like a start code.
pub fn nal_unit(kind: u8, temporal_id: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 64 + 8);
    out.extend_from_slice(&[kind << 1, temporal_id + 1]);
    let mut from = 0;
    let mut i = 0;
    while i + 2 < rbsp.len() {
        // (the third byte tells most often that there is nothing)
        if rbsp[i + 2] > 3 {
            i += 3;
        } else if rbsp[i] == 0 && rbsp[i + 1] == 0 {
            out.extend_from_slice(&rbsp[from..i + 2]);
            out.push(3);
            from = i + 2;
            i += 2;
        } else {
            i += 1;
        }
    }
    out.extend_from_slice(&rbsp[from..]);
    if rbsp.last() == Some(&0) {
        out.push(3);
    }
    out
}

/// Filler data that takes `bytes`, with what goes before it in the stream.
pub fn filler(bytes: usize) -> Vec<u8> {
    let mut out = vec![0xff; bytes.saturating_sub(4).max(3)];
    (out[0], out[1]) = (nal::FD << 1, 1);
    *out.last_mut().unwrap() = 0x80;
    out
}

/// Appends a NAL unit: behind a start code or behind its size in four bytes.
pub fn append(out: &mut Vec<u8>, unit: &[u8], annexb: bool) {
    let head = if annexb { [0, 0, 0, 1] } else { (unit.len() as u32).to_be_bytes() };
    out.extend_from_slice(&head);
    out.extend_from_slice(unit);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golomb() {
        let mut w = BitWriter::new();
        for v in [0, 1, 2, 3, 7] {
            w.ue(v);
        }
        for v in [0, 1, -1, 2] {
            w.se(v);
        }
        // 1 010 011 00100 0001000 | 1 010 011 00100
        w.put(3, 0b101);
        assert_eq!(w.len(), 34);
        w.trail();
        let all = w.bytes().iter().fold(0u64, |a, b| a << 8 | *b as u64);
        assert_eq!(all, 0b1010_0110_0100_0001_0001_0100_1100_1001_0110_0000);
        let mut w = BitWriter::new();
        w.ue(u32::MAX);
        assert_eq!(w.len(), 65);
    }

    #[test]
    fn no_start_codes_inside() {
        let plain = |v: &[u8]| nal_unit(1, 0, v)[2..].to_vec();
        assert_eq!(plain(&[0, 0, 0, 0, 0, 1]), [0, 0, 3, 0, 0, 3, 0, 1]);
        assert_eq!(plain(&[0, 0, 4, 0, 0, 3]), [0, 0, 4, 0, 0, 3, 3]);
        assert_eq!(plain(&[9, 0, 0, 2, 0]), [9, 0, 0, 3, 2, 0, 3]);
        assert_eq!(plain(&[5, 0]), [5, 0, 3]);
        // against the plain rule on random bytes that are mostly small
        let mut s = 1u32;
        for n in 0..300 {
            let v: Vec<u8> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (s >> 24) as u8 % 5
                })
                .collect();
            let (mut want, mut zeros) = (Vec::new(), 0);
            for b in &v {
                if zeros == 2 && *b <= 3 {
                    want.push(3);
                    zeros = 0;
                }
                want.push(*b);
                zeros = if *b == 0 { zeros + 1 } else { 0 };
            }
            if v.last() == Some(&0) {
                want.push(3);
            }
            assert_eq!(plain(&v), want);
        }
    }
}
