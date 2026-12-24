//! CABAC arithmetic decoding engine (ITU-T H.264 clause 9.3.3.2).
//!
//! `value` holds the arithmetic code offset left-aligned: its top 9 bits are the
//! `codIOffset` of the specification and up to 55 already-fetched stream bits follow.
//! This way the decision decoder is one 64-bit compare and a refill is needed only
//! once every few dozen bins.
use crate::cabac_tables::{CABAC_INIT, RANGE_LPS};

/// Number of context variables used by frame-coded 4:2:0 streams (ctxIdx 0..=459).
pub const NUM_CTX: usize = 460;

const fn build_trans() -> [u8; 256] {
    const LPS_NEXT: [u8; 64] = [
        0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23,
        24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37,
        37, 37, 38, 38, 63,
    ];
    let mut t = [0u8; 256];
    let mut s = 0;
    while s < 128 {
        let p = s >> 1;
        let mps = s & 1;
        // MPS path.
        let np = if p < 62 { p + 1 } else { p };
        t[s] = ((np << 1) | mps) as u8;
        // LPS path.
        let nmps = if p == 0 { mps ^ 1 } else { mps };
        t[128 + s] = (LPS_NEXT[p] << 1) | nmps as u8;
        s += 1;
    }
    t
}

/// State transition: index `state | lps << 7`, state = `pStateIdx << 1 | valMPS`.
static TRANS: [u8; 256] = build_trans();

const fn build_lps() -> [[u8; 4]; 128] {
    let mut t = [[0u8; 4]; 128];
    let mut s = 0;
    while s < 128 {
        t[s] = RANGE_LPS[s >> 1];
        s += 1;
    }
    t
}

/// Everything one decision needs, per state byte, in a single load: the four
/// `rangeTabLPS` values in bits 0..32 (8 bits each), the next state after an MPS in
/// bits 32..40 and after an LPS in bits 40..48.
static STATE: [u64; 128] = build_state();

const fn build_state() -> [u64; 128] {
    let lps = build_lps();
    let mut t = [0u64; 128];
    let mut s = 0;
    while s < 128 {
        let r = lps[s];
        t[s] = r[0] as u64
            | (r[1] as u64) << 8
            | (r[2] as u64) << 16
            | (r[3] as u64) << 24
            | (TRANS[s] as u64) << 32
            | (TRANS[128 + s] as u64) << 40;
        s += 1;
    }
    t
}

#[derive(Clone, Copy)]
pub struct Cabac {
    value: u64,
    range: u32,
    /// Valid stream bits in `value` below the 9 offset bits.
    avail: i32,
    ptr: *const u8,
    /// Byte offset of the next refill.
    pos: usize,
    /// Largest offset a 4-byte load may start at.
    max_pos: usize,
    /// Logical end of the data.
    len: usize,
}

impl Cabac {
    pub fn empty() -> Cabac {
        Cabac { value: 0, range: 510, avail: 0, ptr: std::ptr::null(), pos: 0, max_pos: 0, len: 0 }
    }

    /// Start decoding at `ptr` (byte aligned slice data).
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len + bits::PADDING` bytes while the decoder is used.
    pub unsafe fn init(&mut self, ptr: *const u8, len: usize) {
        self.ptr = ptr;
        self.len = len;
        self.max_pos = len + crate::bits::PADDING - 8;
        // SAFETY: at least PADDING (>= 8) bytes are readable.
        self.value = unsafe { u64::from_be(std::ptr::read_unaligned(ptr as *const u64)) };
        self.pos = 8;
        self.avail = 55;
        self.range = 510;
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.avail < 24 {
            let p = self.pos.min(self.max_pos);
            // SAFETY: `p + 4 <= len + PADDING`.
            let w = unsafe { u32::from_be(std::ptr::read_unaligned(self.ptr.add(p) as *const u32)) };
            self.value |= (w as u64) << (23 - self.avail);
            self.avail += 32;
            self.pos += 4;
        }
    }

    /// Decode one context coded bin.
    #[inline(always)]
    pub fn decode(&mut self, state: &mut u8) -> u32 {
        let s = *state as usize;
        // SAFETY: states are always < 128 (see `init_states` and `TRANS`).
        let e = unsafe { *STATE.get_unchecked(s & 127) };
        let rlps = ((e >> ((self.range >> 3) & 0x18)) & 0xff) as u32;
        let rmps = self.range - rlps;
        let scaled = (rmps as u64) << 55;
        let lps = (self.value >= scaled) as u32;
        self.value -= if lps != 0 { scaled } else { 0 };
        let range = if lps != 0 { rlps } else { rmps };
        *state = (if lps != 0 { e >> 40 } else { e >> 32 }) as u8;
        let shift = range.leading_zeros() - 23;
        self.range = range << shift;
        self.value <<= shift;
        self.avail -= shift as i32;
        self.refill();
        (s as u32 & 1) ^ lps
    }

    #[inline(always)]
    pub fn bypass(&mut self) -> u32 {
        let half = (self.range as u64) << 54;
        let bit = (self.value >= half) as u32;
        self.value -= if bit != 0 { half } else { 0 };
        self.value <<= 1;
        self.avail -= 1;
        self.refill();
        bit
    }

    /// Bypass bin applied as a sign: returns `-v` when the bin is 1.
    #[inline(always)]
    pub fn bypass_sign(&mut self, v: i32) -> i32 {
        let half = (self.range as u64) << 54;
        let bit = (self.value >= half) as i32;
        self.value -= if bit != 0 { half } else { 0 };
        self.value <<= 1;
        self.avail -= 1;
        self.refill();
        (v ^ -bit) + bit
    }

    /// Decode the terminating bin (`end_of_slice_flag`, I_PCM marker).
    #[inline]
    pub fn terminate(&mut self) -> u32 {
        let range = self.range - 2;
        let scaled = (range as u64) << 55;
        if self.value >= scaled {
            1
        } else {
            let shift = range.leading_zeros() - 23;
            self.range = range << shift;
            self.value <<= shift;
            self.avail -= shift as i32;
            self.refill();
            0
        }
    }

    /// Byte offset (from the pointer given to `init`) of the first byte after the bits
    /// consumed so far. Valid right after `terminate` returned 1.
    pub fn byte_pos(&self) -> usize {
        let bits = (self.pos * 8) as isize - self.avail as isize;
        ((bits + 7) >> 3).max(0) as usize
    }

    /// `true` when the engine consumed bytes beyond the end of the data.
    #[inline]
    pub fn overrun(&self) -> bool {
        // 8 bytes of slack: the engine legitimately prefetches.
        self.pos > self.len + 10
    }
}

/// Initialise all context variables for a slice.
pub fn init_states(states: &mut [u8; NUM_CTX], variant: usize, slice_qp: i32) {
    let qp = slice_qp.clamp(0, 51);
    let tab = &CABAC_INIT[variant.min(3)];
    for (st, mn) in states.iter_mut().zip(tab.iter()) {
        let pre = (((mn[0] as i32 * qp) >> 4) + mn[1] as i32).clamp(1, 126);
        *st = if pre <= 63 { ((63 - pre) << 1) as u8 } else { (((pre - 64) << 1) | 1) as u8 };
    }
}
