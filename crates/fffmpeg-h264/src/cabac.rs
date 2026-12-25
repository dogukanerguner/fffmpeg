//! CABAC arithmetic decoding engine (ITU-T H.264 clause 9.3.3.2).
//!
//! `value` holds the arithmetic code offset left-aligned: its top 9 bits are the
//! `codIOffset` of the specification and up to 55 already-fetched stream bits follow.
//! `range` (`codIRange`) is kept at the same position, bits 55..64, so that the
//! decision is one 64-bit compare, the renormalisation shift of the MPS path is a
//! count of leading zeros, and a refill is needed only once every few dozen bins.
//! The time of a bin is the length of the dependency chain from one range to the
//! next; the code below is arranged to keep that chain short.
use crate::cabac_tables::{CABAC_INIT, RANGE_LPS};

/// Number of context variables used by frame-coded 4:2:0 streams (ctxIdx 0..=459).
pub const NUM_CTX: usize = 460;

/// The context of `last_significant_coeff_flag` for a scan position of a 4x4 block
/// lies this many contexts after that of `significant_coeff_flag` (frame and field
/// macroblocks, every block category).
pub const LAST_AFTER_SIG: usize = 61;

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

/// A context variable as it is kept in memory: not the state number, but everything
/// a decision needs from the tables, so that the state is one load away from the
/// arithmetic instead of two (which matters after every mispredicted branch on a bin,
/// when those loads are what the next decision waits for).
///
/// * bits 0..32: `rangeTabLPS` for the four range quarters, 8 bits each;
/// * bits 32..48: for each quarter, 4 bits: the number of bits the range has to be
///   shifted up after an LPS (it depends on the table value alone, so it is looked up
///   instead of counted);
/// * bits 48..55: the state number, `pStateIdx << 1 | valMPS`.
pub type State = u64;

const fn expand(s: usize) -> State {
    let r = RANGE_LPS[s >> 1];
    let mut e = (s as u64) << 48;
    let mut q = 0;
    while q < 4 {
        // rangeTabLPS is 6..=240: 1..=6 shifts bring it back to 256..=511.
        let shift = (r[q] as u32).leading_zeros() as u64 - 23;
        e |= (r[q] as u64) << (8 * q) | shift << (32 + 4 * q);
        q += 1;
    }
    e
}

/// The context variable for every state number.
static EXPANDED: [State; 128] = {
    let mut t = [0; 128];
    let mut s = 0;
    while s < 128 {
        t[s] = expand(s);
        s += 1;
    }
    t
};

/// Aligned so that bit 4 of the address of an entry of [`NEXT`] is the low bit of
/// its state number (`valMPS`).
#[repr(align(64))]
struct Aligned<T>(T);

/// Per state number: the context variable after an MPS and after an LPS.
static NEXT: Aligned<[[State; 2]; 128]> = {
    let mut t = [[0; 2]; 128];
    let mut s = 0;
    while s < 128 {
        t[s] = [expand(TRANS[s] as usize), expand(TRANS[128 + s] as usize)];
        s += 1;
    }
    Aligned(t)
};

#[derive(Clone, Copy)]
pub struct Cabac {
    value: u64,
    /// `codIRange << 55`; bit 63 is always set between bins.
    range: u64,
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
        Cabac { value: 0, range: 510 << 55, avail: 0, ptr: std::ptr::null(), pos: 0, max_pos: 0, len: 0 }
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
        self.range = 510 << 55;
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
    pub fn decode(&mut self, state: &mut State) -> u32 {
        let mut s = *state;
        let bin = self.decode_reg(&mut s);
        *state = s;
        bin
    }

    /// [`Cabac::decode`] on a state held in a local: for runs of bins with the same
    /// context, where a state in memory would be stored and loaded again for every bin.
    #[inline(always)]
    pub fn decode_reg(&mut self, state: &mut State) -> u32 {
        let e = *state;
        // The state number is 7 bits wide: the index is inside the table.
        let (lps, shift) = self.decide(state, &NEXT.0[(e >> 48) as usize & 127]);
        self.avail -= shift as i32;
        self.refill();
        ((e >> 48) as u32 & 1) ^ lps
    }

    /// The arithmetic part of a decision: updates range, value and `state` (to
    /// `next[0]` after an MPS, `next[1]` after an LPS) and returns whether the LPS
    /// was decoded (0 / 1) and the number of bits consumed.
    #[cfg(any(h264_cabac_portable, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    #[inline(always)]
    fn decide(&mut self, state: &mut State, next: &[State; 2]) -> (u32, u32) {
        let e = *state;
        let r = self.range;
        // Both successors are loaded before the decision is known. The loads are
        // volatile only to keep the compiler from merging them into one load from a
        // selected address, which would start after the decision and delay the next
        // bin of the same context.
        // SAFETY: plain reads through valid references.
        let (next_mps, next_lps) = unsafe { (std::ptr::read_volatile(&next[0]), std::ptr::read_volatile(&next[1])) };
        let rlps = ((e >> ((r >> 58) & 0x18)) & 0xff) << 55;
        let lps_shift = (e >> (32 + ((r >> 59) & 0xc))) as u32 & 7;
        // rangeTabLPS is at most 240 and the range at least 256: `rmps` is not zero.
        let rmps = r - rlps;
        // At least 256 - 128 in the quarter with the smallest ranges: one shift at most.
        let mps_shift = (!rmps >> 63) as u32;
        let lps = self.value >= rmps;
        let shift = if lps { lps_shift } else { mps_shift };
        self.range = if lps { rlps << lps_shift } else { rmps << mps_shift };
        self.value = (self.value - if lps { rmps } else { 0 }) << shift;
        *state = if lps { next_lps } else { next_mps };
        (lps as u32, shift)
    }

    /// The decision written out for x86-64, for the same reason as on AArch64 below:
    /// compiled from the portable form, the choice between MPS and LPS becomes a
    /// conditional jump, and for the significance flags that jump is close to a coin
    /// toss. Here every result is selected with `cmov`.
    #[cfg(all(target_arch = "x86_64", not(h264_cabac_portable)))]
    #[inline(always)]
    fn decide(&mut self, state: &mut State, next: &[State; 2]) -> (u32, u32) {
        let (mut r, mut v, mut e) = (self.range, self.value, *state);
        let (lps, shift): (u64, u64);
        // SAFETY: the code reads the two words `next` points to and nothing else in
        // memory; it writes only the registers named below. It is written to need few
        // of them (x86-64 has 15, and the loops around a decision have state of their
        // own): `rcx` is shift count, scratch and finally the number of bits consumed.
        unsafe {
            std::arch::asm!(
                // rangeTabLPS for the quarter of the range (its bits 6 and 7).
                "mov rcx, {r}",
                "shr rcx, 58",
                "and ecx, 0x18",
                "mov {a}, {e}",
                "shr {a}, cl",
                "movzx {a:e}, {a:l}",
                "shl {a}, 55",
                // Its renormalisation shift.
                "mov rcx, {r}",
                "shr rcx, 59",
                "and ecx, 0xc",
                "or ecx, 0x20",
                "mov {t}, {e}",
                "shr {t}, cl",
                "and {t:e}, 7",
                // MPS range; one shift when it fell below 256 (top bit clear).
                "mov {rm}, {r}",
                "sub {rm}, {a}",
                "mov ecx, {t:e}",
                "shl {a}, cl",
                "lea {r}, [{rm} + {rm}]",
                "xor {x:e}, {x:e}",
                "test {rm}, {rm}",
                "cmovs {r}, {rm}",
                "setns {x:l}",
                // LPS when the value is not below the MPS range. `x` is the MPS shift
                // until it has been copied, then the LPS flag.
                "mov {e}, qword ptr [{np}]",
                "mov rcx, {v}",
                "sub rcx, {rm}",
                "cmovae {v}, rcx",
                "cmovae {r}, {a}",
                "cmovae {e}, qword ptr [{np} + 8]",
                "mov ecx, {x:e}",
                "cmovae ecx, {t:e}",
                "setae {x:l}",
                "shl {v}, cl",
                np = in(reg) next.as_ptr(),
                r = inout(reg) r,
                v = inout(reg) v,
                e = inout(reg) e,
                x = out(reg) lps,
                a = out(reg) _,
                rm = out(reg) _,
                t = out(reg) _,
                out("rcx") shift,
                options(pure, readonly, nostack),
            );
        }
        self.range = r;
        self.value = v;
        *state = e;
        (lps as u32, shift as u32)
    }

    /// The significance map of a block whose contexts follow the scan position
    /// (everything but 8x8 blocks): `sig` points at the context of
    /// `significant_coeff_flag` for position 0, with that of
    /// `last_significant_coeff_flag` [`LAST_AFTER_SIG`] states further on, and
    /// `last_pos` is the last scan position. Writes the positions of the significant
    /// coefficients to `index` in increasing order and returns their number.
    ///
    /// One bin per iteration, with no branch on its value: after the bin at position
    /// `p` the next one is the last flag of `p` (after a 1 significance bin) or the
    /// significance bin of `p + 1`. What limits the speed is how soon the state of
    /// that next bin is known, so both candidates are loaded one bin ahead and, since
    /// the more probable symbol is known beforehand, arranged as "state after an
    /// MPS" and "state after an LPS": the comparison of the decision then selects the
    /// next state directly. Written in assembly because the loop needs every general
    /// register: compiled from Rust, range, bit count and the states went through
    /// the stack for each bin.
    ///
    /// # Safety
    /// `sig` must point into an array of states with `last_pos + 2` states readable
    /// from `sig` and from `sig + LAST_AFTER_SIG` (the two beyond the contexts of the
    /// block are loaded and not used), `index` must be valid for `last_pos + 1`
    /// bytes, and `last_pos` must be at least 1.
    #[cfg(all(target_arch = "x86_64", not(h264_cabac_portable), not(h264_sig_rust)))]
    #[inline(always)]
    pub unsafe fn significance_map(&mut self, sig: *mut State, last_pos: usize, index: *mut u8) -> usize {
        use std::mem::offset_of;
        let (mut v, mut r, mut avail) = (self.value, self.range, self.avail as u32 as u64);
        let n: usize;
        // SAFETY: memory is read and written only through the pointers of the
        // contract, `self` (position of the next refill) and the table of successor
        // states; `rbx` and `rbp`, which cannot be operands, are saved on the stack
        // and restored, as is the stack pointer. Registers:
        //   r9 value, r10 range, r12 bit count, r11 state of the bin, r13 context of
        //   the significance bin of the position, r14 1 for a last flag,
        //   r15 state of the significance bin of the next position,
        //   rsi state of the last flag of the position, rdx next state after an LPS,
        //   r8 next entry of `index`; rax, rbx, rbp, rdi, rcx scratch.
        // Stack: [rsp] successor table, [rsp + 8] context of the last position,
        // [rsp + 16] `index`, [rsp + 24] `self`, [rsp + 32] `sig`.
        unsafe {
            std::arch::asm!(
                "push rbx",
                "push rbp",
                "push r13",
                "push rdi",
                "push r8",
                "push rcx",
                "push rax",
                "mov r11, qword ptr [r13]",
                "mov r15, qword ptr [r13 + 8]",
                "mov rsi, qword ptr [r13 + {LAST}]",
                "xor r14d, r14d",
                "2:",
                // rangeTabLPS for the quarter of the range (its bits 6 and 7).
                "mov rcx, r10",
                "shr rcx, 58",
                "and ecx, 0x18",
                "mov rax, r11",
                "shr rax, cl",
                "movzx eax, al",
                "shl rax, 55",
                // Its renormalisation shift.
                "shr ecx, 1",
                "or ecx, 0x20",
                "mov rbx, r11",
                "shr rbx, cl",
                "and ebx, 7",
                // The successor states; bit 4 of their address is valMPS.
                "mov rdi, r11",
                "shr rdi, 48",
                "shl rdi, 4",
                "add rdi, qword ptr [rsp]",
                // The state of the next bin, after an MPS (r11) and after an LPS
                // (rdx): the last flag follows a 1 significance bin, which is the MPS
                // when valMPS is 1; everything else is followed by the significance
                // bin of the next position.
                "mov ebp, edi",
                "shr ebp, 4",
                "and ebp, 1",
                "lea ebp, [rbp + r14 * 2]",
                "mov r11, r15",
                "mov rdx, r15",
                "cmp ebp, 1",
                "cmove r11, rsi",
                "test ebp, ebp",
                "cmovz rdx, rsi",
                // MPS range; one shift when it fell below 256 (top bit clear).
                "mov rbp, r10",
                "sub rbp, rax",
                "mov ecx, ebx",
                "shl rax, cl",
                "lea r10, [rbp + rbp]",
                "xor ecx, ecx",
                "test rbp, rbp",
                "cmovs r10, rbp",
                "setns cl",
                // LPS when the value is not below the MPS range.
                "sub r9, rbp",
                "cmovae r10, rax",
                "cmovae r11, rdx",
                "cmovae ecx, ebx",
                "lea rax, [r9 + rbp]",
                "cmovb r9, rax",
                "setae bl",
                "shl r9, cl",
                // The new state of the context of this bin.
                "mov rax, qword ptr [rdi + rbx * 8]",
                "lea rbp, [r13 + {LAST}]",
                "test r14d, r14d",
                "cmovz rbp, r13",
                "mov qword ptr [rbp], rax",
                // The bin: valMPS, inverted after an LPS.
                "shr edi, 4",
                "and edi, 1",
                "xor ebx, edi",
                "sub r12d, ecx",
                "cmp r12d, 24",
                "jl 5f",
                "3:",
                // A 1 last flag ends the map.
                "test ebx, r14d",
                "jnz 7f",
                // Otherwise a 1 is a significance bin: record the position and stay
                // for its last flag. After a 0 go on to the next position: the states
                // loaded ahead are now those of the position after it.
                "mov rax, r13",
                "sub rax, qword ptr [rsp + 32]",
                "shr eax, 3",
                "mov byte ptr [r8], al",
                "add r8, rbx",
                "test ebx, ebx",
                "cmovz r15, qword ptr [r13 + 16]",
                "cmovz rsi, qword ptr [r13 + {LAST} + 8]",
                "mov r14d, ebx",
                "xor ebx, 1",
                "lea r13, [r13 + rbx * 8]",
                "cmp r13, qword ptr [rsp + 8]",
                "jne 2b",
                // The last position is significant without a flag.
                "mov rax, r13",
                "sub rax, qword ptr [rsp + 32]",
                "shr eax, 3",
                "mov byte ptr [r8], al",
                "inc r8",
                "7:",
                "mov rax, r8",
                "sub rax, qword ptr [rsp + 16]",
                "add rsp, 40",
                "pop rbp",
                "pop rbx",
                "jmp 9f",
                // Refill: 32 more bits below those still unread.
                "5:",
                "mov rax, qword ptr [rsp + 24]",
                "mov rdi, qword ptr [rax + {POS}]",
                "mov rbp, qword ptr [rax + {MAX_POS}]",
                "cmp rdi, rbp",
                "cmovb rbp, rdi",
                "add rdi, 4",
                "mov qword ptr [rax + {POS}], rdi",
                "mov rdi, qword ptr [rax + {PTR}]",
                "mov ebp, dword ptr [rdi + rbp]",
                "bswap ebp",
                "mov ecx, 23",
                "sub ecx, r12d",
                "shl rbp, cl",
                "or r9, rbp",
                "add r12d, 32",
                "jmp 3b",
                "9:",
                LAST = const LAST_AFTER_SIG * 8,
                POS = const offset_of!(Cabac, pos),
                MAX_POS = const offset_of!(Cabac, max_pos),
                PTR = const offset_of!(Cabac, ptr),
                inout("r9") v,
                inout("r10") r,
                inout("r12") avail,
                inout("rdi") self as *mut Cabac => _,
                inout("r13") sig => _,
                inout("rcx") sig.add(last_pos) => _,
                inout("r8") index => _,
                inout("rax") NEXT.0.as_ptr() => n,
                out("r11") _,
                out("r14") _,
                out("r15") _,
                out("rsi") _,
                out("rdx") _,
            );
        }
        self.value = v;
        self.range = r;
        self.avail = avail as i32;
        n
    }

    /// As above, written out for AArch64. The time of a bin is the chain from one
    /// range to the next, and the compiler does not find the shortest form of two
    /// steps: the MPS range needs at most one shift, which the sign of the
    /// subtraction selects directly, and the successor states are selected from two
    /// values loaded beforehand.
    #[cfg(all(target_arch = "aarch64", not(h264_cabac_portable)))]
    #[inline(always)]
    fn decide(&mut self, state: &mut State, next: &[State; 2]) -> (u32, u32) {
        let (mut r, mut v, mut e) = (self.range, self.value, *state);
        let (lps, shift): (u64, u64);
        // SAFETY: the code reads the two words `next` points to and nothing else in
        // memory; it writes only the registers named below.
        unsafe {
            std::arch::asm!(
                "ldp {n0}, {n1}, [{np}]",
                // rangeTabLPS for the quarter of the range (its bits 6 and 7).
                "lsr {t0}, {r}, #58",
                "and {t0}, {t0}, #0x18",
                "lsr {t0}, {e}, {t0}",
                "ubfiz {a}, {t0}, #55, #8",
                // Its renormalisation shift.
                "lsr {t0}, {r}, #59",
                "and {t0}, {t0}, #0xc",
                "orr {t0}, {t0}, #0x20",
                "lsr {t0}, {e}, {t0}",
                "and {t0}, {t0}, #7",
                // MPS range; one shift when it fell below 256 (top bit clear).
                "subs {rm}, {r}, {a}",
                "lsl {t1}, {rm}, #1",
                "csel {t1}, {rm}, {t1}, mi",
                "cset {sh:w}, pl",
                "lsl {a}, {a}, {t0}",
                // LPS when the value is not below the MPS range.
                "cmp {v}, {rm}",
                "sub {rm}, {v}, {rm}",
                "csel {r}, {a}, {t1}, hs",
                "csel {v}, {rm}, {v}, hs",
                "csel {sh:w}, {t0:w}, {sh:w}, hs",
                "csel {e}, {n1}, {n0}, hs",
                "lsl {v}, {v}, {sh}",
                "cset {lps:w}, hs",
                np = in(reg) next.as_ptr(),
                r = inout(reg) r,
                v = inout(reg) v,
                e = inout(reg) e,
                sh = out(reg) shift,
                lps = out(reg) lps,
                n0 = out(reg) _,
                n1 = out(reg) _,
                a = out(reg) _,
                rm = out(reg) _,
                t0 = out(reg) _,
                t1 = out(reg) _,
                options(pure, readonly, nostack),
            );
        }
        self.range = r;
        self.value = v;
        *state = e;
        (lps as u32, shift as u32)
    }

    #[inline(always)]
    pub fn bypass(&mut self) -> u32 {
        let half = self.range >> 1;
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
        let half = self.range >> 1;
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
        let range = self.range - (2 << 55);
        if self.value >= range {
            1
        } else {
            let shift = range.leading_zeros();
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
pub fn init_states(states: &mut [State; NUM_CTX], variant: usize, slice_qp: i32) {
    let qp = slice_qp.clamp(0, 51);
    let tab = &CABAC_INIT[variant.min(3)];
    for (st, mn) in states.iter_mut().zip(tab.iter()) {
        let pre = (((mn[0] as i32 * qp) >> 4) + mn[1] as i32).clamp(1, 126);
        *st = EXPANDED[if pre <= 63 { (63 - pre) << 1 } else { ((pre - 64) << 1) | 1 } as usize];
    }
}
