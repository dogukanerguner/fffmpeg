//! MSB-first bit writer with Exp-Golomb codes, and NAL unit packaging.

/// Bit writer for RBSP data. Bits are collected in a 64-bit accumulator and moved to
/// the byte buffer four bytes at a time.
#[derive(Default, Clone)]
pub struct BitWriter {
    pub buf: Vec<u8>,
    acc: u64,
    /// Number of valid bits in `acc` (always below 32 between calls).
    n: u32,
}

impl BitWriter {
    pub fn new() -> BitWriter {
        BitWriter::default()
    }

    pub fn with_capacity(bytes: usize) -> BitWriter {
        BitWriter { buf: Vec::with_capacity(bytes), acc: 0, n: 0 }
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.n = 0;
    }

    /// Write the low `n` bits of `v` (`n <= 32`).
    #[inline(always)]
    pub fn put(&mut self, n: u32, v: u32) {
        debug_assert!(n <= 32 && (n == 32 || v >> n == 0));
        self.acc = (self.acc << n) | v as u64;
        self.n += n;
        if self.n >= 32 {
            self.n -= 32;
            let w = (self.acc >> self.n) as u32;
            self.buf.extend_from_slice(&w.to_be_bytes());
        }
    }

    #[inline(always)]
    pub fn put1(&mut self, bit: bool) {
        self.put(1, bit as u32);
    }

    /// The writer's state in registers, for a run of [`Bits::put`].
    #[inline(always)]
    pub fn bits(&mut self) -> Bits<'_> {
        Bits { acc: self.acc, n: self.n, w: self }
    }

    /// Unsigned Exp-Golomb code.
    #[inline(always)]
    pub fn ue(&mut self, v: u32) {
        let x = v as u64 + 1;
        let len = 63 - x.leading_zeros();
        if len > 15 {
            self.put(len, 0);
            self.put(len + 1 - 16, (x >> 16) as u32);
            self.put(16, (x & 0xffff) as u32);
        } else {
            self.put(2 * len + 1, x as u32);
        }
    }

    /// Signed Exp-Golomb code.
    #[inline(always)]
    pub fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v as u32 - 1 } else { (-2 * v as i64) as u32 });
    }

    /// Truncated Exp-Golomb code with maximum value `max` (`max >= 1`).
    #[inline(always)]
    pub fn te(&mut self, max: u32, v: u32) {
        if max == 1 {
            self.put(1, (v ^ 1) & 1);
        } else {
            self.ue(v);
        }
    }

    /// Number of bits written so far.
    #[inline(always)]
    pub fn bit_len(&self) -> usize {
        self.buf.len() * 8 + self.n as usize
    }

    pub fn is_aligned(&self) -> bool {
        self.n.is_multiple_of(8)
    }

    /// Pad with `bit` up to the next byte boundary.
    pub fn align(&mut self, bit: bool) {
        while !self.n.is_multiple_of(8) {
            self.put(1, bit as u32);
        }
    }

    /// `rbsp_trailing_bits`: a one bit, then zeros to the byte boundary.
    pub fn trailing(&mut self) {
        self.put(1, 1);
        self.align(false);
    }

    /// Move whole bytes of the accumulator into the buffer (the writer must be byte aligned).
    pub fn flush(&mut self) {
        debug_assert!(self.n.is_multiple_of(8));
        while self.n >= 8 {
            self.n -= 8;
            self.buf.push((self.acc >> self.n) as u8);
        }
    }

    /// Finish and return the bytes (the writer must be byte aligned).
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.flush();
        self.buf
    }
}

/// See [`BitWriter::bits`]. What is written counts after [`Bits::done`].
pub struct Bits<'a> {
    w: &'a mut BitWriter,
    acc: u64,
    n: u32,
}

impl Bits<'_> {
    /// As [`BitWriter::put`].
    #[inline(always)]
    pub fn put(&mut self, n: u32, v: u32) {
        debug_assert!(n <= 32 && (n == 32 || v >> n == 0));
        self.acc = (self.acc << n) | v as u64;
        self.n += n;
        if self.n >= 32 {
            self.n -= 32;
            let w = (self.acc >> self.n) as u32;
            self.w.buf.extend_from_slice(&w.to_be_bytes());
        }
    }

    #[inline(always)]
    pub fn done(self) {
        (self.w.acc, self.w.n) = (self.acc, self.n);
    }
}

/// Number of bits of `ue(v)`.
#[inline(always)]
pub fn ue_len(v: u32) -> u32 {
    2 * (31 - (v + 1).leading_zeros()) + 1
}

/// Number of bits of `se(v)`.
#[inline(always)]
pub fn se_len(v: i32) -> u32 {
    let a = v.unsigned_abs();
    // codeNum = 2|v| - (v > 0); bits = 2 * floor(log2(codeNum + 1)) + 1
    2 * (31 - (2 * a + (v <= 0) as u32).max(1).leading_zeros()) + 1
}

/// Append one NAL unit to `out`: start code or length prefix, header byte, and the
/// Number of emulation prevention bytes [`write_nal`] will add to `rbsp`.
pub fn escapes(rbsp: &[u8]) -> usize {
    let (mut n, mut zeros) = (0, 0);
    let mut i = 0;
    while i < rbsp.len() {
        // Eight bytes without a zero among them are nothing to look at.
        if let Some(c) = rbsp[i..].first_chunk::<8>() {
            let v = u64::from_ne_bytes(*c);
            const ONES: u64 = u64::MAX / 255;
            if v.wrapping_sub(ONES) & !v & (ONES << 7) == 0 && (zeros < 2 || c[0] > 3) {
                zeros = 0;
                i += 8;
                continue;
            }
        }
        let b = rbsp[i];
        i += 1;
        if zeros >= 2 && b <= 3 {
            n += 1;
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    n
}

/// RBSP with emulation prevention bytes inserted.
pub fn write_nal(out: &mut Vec<u8>, annexb: bool, long_start: bool, ref_idc: u8, nal_type: u8, rbsp: &[u8]) {
    let start = out.len();
    if annexb {
        if long_start {
            out.push(0);
        }
        out.extend_from_slice(&[0, 0, 1]);
    } else {
        out.extend_from_slice(&[0, 0, 0, 0]);
    }
    let body = out.len();
    out.push((ref_idc << 5) | nal_type);
    out.reserve(rbsp.len() + rbsp.len() / 64 + 8);
    let mut zeros = 0u32;
    let mut i = 0;
    let n = rbsp.len();
    while i < n {
        // Fast path: copy runs that contain no zero byte.
        if zeros == 0 {
            let run = rbsp[i..].iter().position(|&b| b == 0).unwrap_or(n - i);
            if run > 0 {
                out.extend_from_slice(&rbsp[i..i + run]);
                i += run;
                continue;
            }
        }
        let b = rbsp[i];
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
        i += 1;
    }
    if !annexb {
        let len = (out.len() - body) as u32;
        out[start..start + 4].copy_from_slice(&len.to_be_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golomb_lengths() {
        for v in 0..5000u32 {
            let mut w = BitWriter::new();
            w.ue(v);
            assert_eq!(w.bit_len() as u32, ue_len(v));
        }
        for v in -3000..3000i32 {
            let mut w = BitWriter::new();
            w.se(v);
            assert_eq!(w.bit_len() as u32, se_len(v), "{v}");
        }
    }

    #[test]
    fn golomb_values() {
        let mut w = BitWriter::new();
        for v in [0u32, 1, 2, 3, 7, 8, 255, 65534, 65535, 1 << 20] {
            w.ue(v);
        }
        w.se(-3);
        w.se(3);
        w.trailing();
        let bytes = w.into_bytes();
        let mut r = fffmpeg_core::bits::BitReader::new(&bytes);
        for v in [0u32, 1, 2, 3, 7, 8, 255, 65534, 65535, 1 << 20] {
            assert_eq!(r.read_ue().unwrap(), v);
        }
        assert_eq!(r.read_se().unwrap(), -3);
        assert_eq!(r.read_se().unwrap(), 3);
    }

    #[test]
    fn emulation_prevention() {
        let rbsp = [0u8, 0, 0, 0, 0, 1, 0, 0, 3, 5, 0, 0, 2, 0, 0];
        let mut out = Vec::new();
        write_nal(&mut out, true, true, 3, 5, &rbsp);
        assert_eq!(&out[..5], &[0, 0, 0, 1, 0x65]);
        let back = fffmpeg_core::h26x::unescape_rbsp(&out[5..]);
        assert_eq!(back, rbsp);
        // No start code inside the payload.
        assert!(!out[5..].windows(3).any(|w| w == [0, 0, 0] || w == [0, 0, 1] || w == [0, 0, 2]));
    }
}
