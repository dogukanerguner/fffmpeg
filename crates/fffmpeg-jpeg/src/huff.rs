//! Entropy decoding primitives: a 64-bit bit reader that removes byte stuffing on the
//! fly and table driven Huffman decoding.
use fffmpeg_core::{Error, Result};

/// Width of the primary lookup table.
pub const FAST: u32 = 10;
const FAST_SIZE: usize = 1 << FAST;
/// Entry flag: the entry holds a complete (run, value) pair.
pub const COMBINED: u32 = 0x80;

/// A Huffman decoding table.
///
/// `fast` is indexed with the next [`FAST`] bits. Entry layout:
/// * `0` - the code is longer than `FAST` bits (use [`HuffTable::decode_slow`]);
/// * bit 7 clear - bits 0..6 = code length, bits 8..15 = symbol;
/// * bit 7 set - the code *and* its magnitude bits fit into the lookup: bits 0..6 =
///   code length + magnitude bits, bits 16..31 = the signed value; for AC tables
///   bits 8..14 = zero run (64 = end of block).
pub struct HuffTable {
    pub fast: Box<[u32; FAST_SIZE]>,
    /// Plain lookup (`len << 8 | symbol`, 0 = long code) for callers that need the symbol.
    plain: Box<[u16; FAST_SIZE]>,
    /// Largest code of each length (left aligned comparisons are done on `len` bits), -1 if none.
    maxcode: [i32; 17],
    /// `vals` index of the first code of each length minus that first code.
    valoff: [i32; 17],
    vals: [u8; 256],
}

impl HuffTable {
    /// Build from the DHT representation (`bits[i]` = number of codes of length `i + 1`).
    pub fn build(bits: &[u8; 16], vals: &[u8], is_ac: bool) -> Result<HuffTable> {
        let total: usize = bits.iter().map(|&b| b as usize).sum();
        if total > 256 || total > vals.len() {
            return Err(Error::invalid("jpeg: bad Huffman table"));
        }
        let mut t = HuffTable {
            fast: Box::new([0u32; FAST_SIZE]),
            plain: Box::new([0u16; FAST_SIZE]),
            maxcode: [-1; 17],
            valoff: [0; 17],
            vals: [0; 256],
        };
        t.vals[..total].copy_from_slice(&vals[..total]);
        let mut code: u32 = 0;
        let mut k: usize = 0;
        for len in 1..=16u32 {
            let n = bits[len as usize - 1] as u32;
            if n > 0 {
                if code + n > (1u32 << len) {
                    return Err(Error::invalid("jpeg: over-subscribed Huffman table"));
                }
                t.valoff[len as usize] = k as i32 - code as i32;
                for _ in 0..n {
                    let sym = t.vals[k] as u32;
                    if len <= FAST {
                        let shift = FAST - len;
                        let base = (code << shift) as usize;
                        for low in 0..(1usize << shift) {
                            t.fast[base + low] = Self::entry(sym, len, low as u32, shift, is_ac);
                            t.plain[base + low] = ((len << 8) | sym) as u16;
                        }
                    }
                    code += 1;
                    k += 1;
                }
                t.maxcode[len as usize] = code as i32 - 1;
            }
            code <<= 1;
        }
        Ok(t)
    }

    /// `low` holds the `shift` bits following the code in the lookup index.
    fn entry(sym: u32, len: u32, low: u32, shift: u32, is_ac: bool) -> u32 {
        let plain = len | (sym << 8);
        let (run, size) = if is_ac { (sym >> 4, sym & 15) } else { (0, sym) };
        if size == 0 {
            return match (is_ac, run) {
                (false, _) => COMBINED | len,
                (true, 0) => COMBINED | len | (64 << 8),
                (true, 15) => COMBINED | len | (15 << 8),
                _ => plain,
            };
        }
        if size > shift || size > 15 {
            return plain;
        }
        let raw = (low >> (shift - size)) as i32;
        let val = if raw < (1 << (size - 1)) { raw - (1 << size) + 1 } else { raw };
        COMBINED | (len + size) | (run << 8) | (((val as i16) as u16 as u32) << 16)
    }

    /// Decode a symbol whose code is longer than `FAST` bits. The reader must hold at
    /// least 16 bits.
    #[inline(never)]
    pub fn decode_slow(&self, br: &mut BitReader) -> std::result::Result<u32, Corrupt> {
        let c16 = br.peek(16) as i32;
        for len in (FAST + 1)..=16 {
            let c = c16 >> (16 - len);
            if c <= self.maxcode[len as usize] {
                br.consume(len);
                return Ok(self.vals[((self.valoff[len as usize] + c) & 255) as usize] as u32);
            }
        }
        Err(Corrupt)
    }

    /// Decode one symbol. The reader must hold at least 16 bits.
    #[inline(always)]
    pub fn decode(&self, br: &mut BitReader) -> std::result::Result<u32, Corrupt> {
        let e = self.plain[br.peek(FAST) as usize] as u32;
        if e != 0 {
            br.consume(e >> 8);
            Ok(e & 0xff)
        } else {
            self.decode_slow(br)
        }
    }
}

/// Marker type for "the entropy coded data is corrupt".
#[derive(Debug, Clone, Copy)]
pub struct Corrupt;

/// MSB-first bit reader over entropy coded JPEG data. Removes `FF 00` stuffing, stops at
/// markers (feeding zero bits from there on) and tracks how many fake bits were consumed.
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Valid bits are left aligned.
    buf: u64,
    bits: u32,
    /// Number of zero bits appended after the real data ran out.
    fake: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> BitReader<'a> {
        BitReader { data, pos: pos.min(data.len()), buf: 0, bits: 0, fake: 0 }
    }

    /// Make sure at least 32 bits are available (zero padded past the end of the data).
    #[inline(always)]
    pub fn refill(&mut self) {
        if self.bits < 32 {
            self.fill();
        }
    }

    /// Top the buffer up to at least 56 bits (zero padded past the end of the data).
    /// Cheap enough to call unconditionally.
    #[inline(always)]
    pub fn fill(&mut self) {
        if let Some(chunk) = self.data.get(self.pos..self.pos + 8) {
            let w =
                u64::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]]);
            let x = !w;
            if x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080 == 0 && self.bits < 64 {
                // No 0xFF among the next 8 bytes: branch-free refill.
                self.buf |= w >> self.bits;
                self.pos += ((63 - self.bits) >> 3) as usize;
                self.bits |= 56;
                return;
            }
        }
        self.fill_slow();
    }

    #[inline(never)]
    fn fill_slow(&mut self) {
        if self.bits > 55 {
            return;
        }
        // Drop the speculative partial byte a previous fast refill may have left behind.
        self.buf &= !(u64::MAX >> self.bits);
        while self.bits <= 55 {
            let b = match self.data.get(self.pos) {
                Some(&b) => b,
                None => break,
            };
            if b == 0xFF {
                match self.data.get(self.pos + 1) {
                    Some(0) => self.pos += 2,
                    Some(0xFF) => {
                        self.pos += 1;
                        continue;
                    }
                    _ => break, // a marker, or the end of the data
                }
            } else {
                self.pos += 1;
            }
            self.buf |= (b as u64) << (56 - self.bits);
            self.bits += 8;
        }
        if self.bits <= 55 {
            let add = (63 - self.bits) & !7;
            self.bits += add;
            self.fake += add;
        }
    }

    /// Look at the next `n` bits (1..=32). `n` must not exceed the buffered bit count.
    #[inline(always)]
    pub fn peek(&self, n: u32) -> u32 {
        (self.buf >> (64 - n)) as u32
    }

    #[inline(always)]
    pub fn consume(&mut self, n: u32) {
        self.buf <<= n;
        self.bits = self.bits.wrapping_sub(n);
    }

    /// Read `n` bits (1..=16); refills as needed.
    #[inline(always)]
    pub fn get_bits(&mut self, n: u32) -> u32 {
        self.refill();
        let v = self.peek(n);
        self.consume(n);
        v
    }

    #[inline(always)]
    pub fn get_bit(&mut self) -> bool {
        self.refill();
        let v = (self.buf >> 63) != 0;
        self.consume(1);
        v
    }

    /// Read an `s` bit magnitude (1..=15) and sign extend it (T.81 F.2.2.1 EXTEND). The
    /// reader must already hold `s` bits.
    #[inline(always)]
    pub fn receive_extend(&mut self, s: u32) -> i32 {
        let v = self.peek(s) as i32;
        self.consume(s);
        if v < (1 << (s - 1)) {
            v - (1 << s) + 1
        } else {
            v
        }
    }

    /// True once more bits were consumed than the data really contained.
    #[inline(always)]
    pub fn overrun(&self) -> bool {
        self.fake > self.bits || self.bits > 64
    }

    /// Byte position just after the last (partially) consumed byte.
    pub fn byte_pos(&self) -> usize {
        let real = self.bits.saturating_sub(self.fake).min(64);
        self.pos.saturating_sub((real >> 3) as usize)
    }

    /// Byte align and consume the expected restart marker. If it is not where it should
    /// be, search forward for the next one. Returns false when no restart marker follows.
    pub fn restart(&mut self) -> bool {
        let p = self.byte_pos();
        self.buf = 0;
        self.bits = 0;
        self.fake = 0;
        match find_marker(self.data, p) {
            Some((at, m)) if (0xD0..=0xD7).contains(&m) => {
                self.pos = at + 2;
                true
            }
            Some((at, _)) => {
                self.pos = at;
                false
            }
            None => {
                self.pos = self.data.len();
                false
            }
        }
    }
}

/// Find the next marker (`FF xx` with `xx` not 0x00 / 0xFF) at or after `from`.
/// Returns the position of the `FF` and the marker code.
pub fn find_marker(data: &[u8], from: usize) -> Option<(usize, u8)> {
    let mut p = from;
    let n = data.len();
    while p + 8 <= n {
        let w = u64::from_le_bytes([
            data[p],
            data[p + 1],
            data[p + 2],
            data[p + 3],
            data[p + 4],
            data[p + 5],
            data[p + 6],
            data[p + 7],
        ]);
        let x = !w;
        if x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080 == 0 {
            p += 8;
            continue;
        }
        // There is an 0xFF in this word: examine it byte by byte.
        let end = p + 8;
        while p < end {
            if data[p] == 0xFF {
                match data.get(p + 1) {
                    Some(&m) if m != 0 && m != 0xFF => return Some((p, m)),
                    Some(0) => p += 1,
                    Some(_) => {}
                    None => return None,
                }
            }
            p += 1;
        }
    }
    while p + 1 < n {
        if data[p] == 0xFF {
            let m = data[p + 1];
            if m != 0 && m != 0xFF {
                return Some((p, m));
            }
            if m == 0 {
                p += 1;
            }
        }
        p += 1;
    }
    None
}
