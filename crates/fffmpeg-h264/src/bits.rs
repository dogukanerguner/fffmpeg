//! MSB-first bit reader over an RBSP buffer.
//!
//! The reader never fails: reads past the end return zero bits and the position keeps
//! advancing, so callers detect overruns with [`BitReader::overrun`] at convenient
//! points (once per syntax structure / macroblock) instead of on every read.
//!
//! The buffer handed to [`BitReader::new`] must be followed by at least
//! [`PADDING`] readable bytes; the decoder's RBSP buffer guarantees that.

/// Readable bytes required after the logical end of the data.
pub const PADDING: usize = 16;

#[derive(Clone, Copy)]
pub struct BitReader {
    ptr: *const u8,
    /// Current position in bits.
    pos: usize,
    /// Logical size in bits.
    end: usize,
    /// Largest byte offset an 8-byte load may start at.
    max_byte: usize,
}

impl BitReader {
    /// # Safety
    /// `ptr` must be valid for reads of `len + PADDING` bytes for as long as the reader is used.
    pub unsafe fn new(ptr: *const u8, len: usize) -> BitReader {
        BitReader { ptr, pos: 0, end: len * 8, max_byte: len + PADDING - 8 }
    }

    pub fn empty() -> BitReader {
        static ZERO: [u8; PADDING] = [0; PADDING];
        BitReader { ptr: ZERO.as_ptr(), pos: 0, end: 0, max_byte: PADDING - 8 }
    }

    #[inline(always)]
    fn window(&self) -> u64 {
        let byte = (self.pos >> 3).min(self.max_byte);
        // SAFETY: `byte + 8 <= len + PADDING` by construction.
        let w = unsafe { u64::from_be(std::ptr::read_unaligned(self.ptr.add(byte) as *const u64)) };
        w << (self.pos & 7)
    }

    /// The next 32 bits without consuming them.
    #[inline(always)]
    pub fn peek32(&self) -> u32 {
        (self.window() >> 32) as u32
    }

    /// The next `n` bits (1..=32) without consuming them.
    #[inline(always)]
    pub fn peek(&self, n: u32) -> u32 {
        (self.window() >> (64 - n)) as u32
    }

    #[inline(always)]
    pub fn skip(&mut self, n: u32) {
        self.pos += n as usize;
    }

    /// Read `n` bits, `n` in 0..=32.
    #[inline(always)]
    pub fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.pos += n as usize;
        v
    }

    #[inline(always)]
    pub fn read1(&mut self) -> u32 {
        let v = (self.window() >> 63) as u32;
        self.pos += 1;
        v
    }

    /// Unsigned Exp-Golomb code. Values above 2^31 - 2 saturate.
    #[inline(always)]
    pub fn ue(&mut self) -> u32 {
        let w = self.window();
        let lz = w.leading_zeros();
        if lz > 31 {
            self.pos += 64;
            return u32::MAX;
        }
        let len = 2 * lz + 1;
        self.pos += len as usize;
        ((w >> (64 - len)) - 1) as u32
    }

    /// Signed Exp-Golomb code.
    #[inline(always)]
    pub fn se(&mut self) -> i32 {
        let v = self.ue();
        let half = ((v >> 1) + (v & 1)) as i32;
        if v & 1 != 0 {
            half
        } else {
            -half
        }
    }

    /// Truncated Exp-Golomb code with the given inclusive range (`range >= 1`).
    #[inline(always)]
    pub fn te(&mut self, range: u32) -> u32 {
        if range == 1 {
            self.read1() ^ 1
        } else {
            self.ue()
        }
    }

    #[inline(always)]
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    #[inline(always)]
    pub fn end(&self) -> usize {
        self.end
    }

    /// `true` once more bits were consumed than the buffer holds.
    #[inline(always)]
    pub fn overrun(&self) -> bool {
        self.pos > self.end
    }

    pub fn bits_left(&self) -> usize {
        self.end.saturating_sub(self.pos)
    }

    pub fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }

    /// Pointer to the byte at the current (byte aligned) position.
    pub fn byte_ptr(&self) -> *const u8 {
        // SAFETY: clamped into the padded buffer.
        unsafe { self.ptr.add((self.pos >> 3).min(self.max_byte)) }
    }
}
