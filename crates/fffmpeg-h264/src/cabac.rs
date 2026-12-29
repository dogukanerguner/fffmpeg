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

/// A context variable as it is kept in memory: not the state number alone, but
/// everything a decision needs from the tables, so that the state is one load away
/// from the arithmetic instead of two (which matters after every mispredicted branch
/// on a bin, when those loads are what the next decision waits for).
///
/// * bits 0..7: the state number, `pStateIdx << 1 | valMPS`;
/// * bits 8..24: for each range quarter, 4 bits: the number of bits the range has to
///   be shifted up after an LPS (the number of leading zeros of the table value);
/// * bits 31..63: `rangeTabLPS` for the four range quarters, 8 bits each, quarter `q`
///   at bit `55 - 8 * q`: shifted left by `8 * q` and masked with [`RLPS_MASK`], the
///   value is at the scale of the range.
pub type State = u64;

/// The bits of `rangeTabLPS << 55`.
pub const RLPS_MASK: u64 = 0xff << 55;
/// [`RLPS_MASK`] in memory, for instructions that take it from there.
#[cfg(all(target_arch = "x86_64", not(h264_cabac_portable)))]
static RLPS_MASK_MEM: u64 = RLPS_MASK;

const fn expand(s: usize) -> State {
    let r = RANGE_LPS[s >> 1];
    let mut e = s as u64;
    let mut q = 0;
    while q < 4 {
        // rangeTabLPS is 6..=240: 1..=6 shifts bring it back to 256..=511.
        let shift = (r[q] as u32).leading_zeros() as u64 - 23;
        e |= (r[q] as u64) << (55 - 8 * q) | shift << (8 + 4 * q);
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

/// The context variable of a state number, `pStateIdx << 1 | valMPS` (also for the H.265
/// decoder: its arithmetic decoder is the same, the contexts are others).
pub fn context(state: u8) -> State {
    EXPANDED[state as usize & 127]
}

/// Per state number: the context variable after an MPS (`NEXT.0[0]`) and after an LPS
/// (`NEXT.0[1]`).
#[repr(C, align(64))]
struct Next([[State; 128]; 2]);
static NEXT: Next = {
    let mut t = [[0; 128]; 2];
    let mut s = 0;
    while s < 128 {
        t[0][s] = expand(TRANS[s] as usize);
        t[1][s] = expand(TRANS[128 + s] as usize);
        s += 1;
    }
    Next(t)
};

/// 2^40 / range, rounded up, for the ranges 256..=511: a dividend of 25 bits times this is
/// too large by less than 2^-15, and a quotient lies at least 1/511 below the next number.
static INVERSE: [u64; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = (1u64 << 40).div_ceil(256 + i as u64);
        i += 1;
    }
    t
};

/// Where each context variable is stored. The significance and last flags of the
/// residual blocks whose contexts go by position (context indices 105..227 for frame
/// and 277..399 for field macroblocks) are interleaved: the 61 pairs of a group lie
/// at `base + 2 * i` (significant_coeff_flag) and `base + 2 * i + 1`
/// (last_significant_coeff_flag), so that the two flags of a position, and the first
/// flag of the next one, are neighbours. Every other context is at its index.
pub const fn slot(ctx: usize) -> usize {
    let base = if ctx >= 105 && ctx < 227 {
        105
    } else if ctx >= 277 && ctx < 399 {
        277
    } else {
        return ctx;
    };
    let i = ctx - base;
    if i < 61 {
        base + 2 * i
    } else {
        base + 2 * (i - 61) + 1
    }
}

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

    /// A copy in storage of its own. An engine received as an argument lives in memory
    /// that the caller knows, which the compiler has to keep up to date around every
    /// decision; the fields of a copy made here can stay in registers.
    #[inline(always)]
    pub fn local(&self) -> Cabac {
        Cabac {
            value: self.value,
            range: self.range,
            avail: self.avail,
            ptr: self.ptr,
            pos: self.pos,
            max_pos: self.max_pos,
            len: self.len,
        }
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

    /// Decode one context coded bin. With `BMI` the code uses BMI2 and LZCNT
    /// instructions (x86-64: the caller must have checked that the CPU has them;
    /// ignored elsewhere).
    #[inline(always)]
    pub fn decode_x<const BMI: bool>(&mut self, state: &mut State) -> u32 {
        let mut s = *state;
        let bin = self.decode_reg_x::<BMI>(&mut s);
        *state = s;
        bin
    }

    /// [`Cabac::decode_x`] on a state held in a local: for runs of bins with the same
    /// context, where a state in memory would be stored and loaded again for every bin.
    #[inline(always)]
    pub fn decode_reg_x<const BMI: bool>(&mut self, state: &mut State) -> u32 {
        let bin = self.decode_ahead::<BMI>(state);
        self.refill();
        bin
    }

    /// [`Cabac::decode_reg_x`] without the refill, which the caller has to make up for:
    /// a decision takes at most 7 bits and a refill leaves at least 24, so a few bins
    /// can share one.
    #[inline(always)]
    pub fn decode_ahead<const BMI: bool>(&mut self, state: &mut State) -> u32 {
        let e = *state;
        let (lps, shift) = self.decide::<BMI>(state);
        self.avail -= shift as i32;
        (e as u32 & 1) ^ lps
    }

    /// The significance map of a residual block whose contexts go by position, stored
    /// as [`slot`] describes: `t[2 * p]` is the context of `significant_coeff_flag` at
    /// position `p` and `t[2 * p + 1]` that of `last_significant_coeff_flag`. Writes
    /// twice the position of every non-zero coefficient to `index`, in coding order,
    /// and returns how many there are. `last_pos` is the last position of the block
    /// (it has no flags of its own).
    ///
    /// This is the loop of `cabac_residual` with every variable in a register of
    /// its own choosing: the compiler, with the state of the caller to keep as well,
    /// moves several of them through the stack for every bin.
    ///
    /// # Safety
    /// The CPU must have BMI2 and LZCNT. `t` must be valid for `2 * last_pos + 2`
    /// states, `index` for `last_pos + 1` bytes, and `last_pos` must not be zero.
    #[cfg(all(target_arch = "x86_64", not(h264_cabac_portable)))]
    #[inline(always)]
    pub unsafe fn sig_map_bmi(&mut self, t: *mut State, last_pos: usize, index: *mut u8) -> usize {
        let (mut v, mut r, mut avail, mut pos) = (self.value, self.range, self.avail, self.pos);
        let end: *mut u8;
        // The bins are numbered `q = 2 * p` for the significance flag of position `p`
        // and `2 * p + 1` for its last flag, which is also where their contexts are.
        // After a significance bin of 0 the next bin is `q + 2`, after a 1 it is
        // `q + 1`, and after a last flag of 0 again `q + 1`: `q + 2 - (bin | q & 1)`.
        // The states of both are loaded while the bin is decoded.
        //
        // Registers inside the loop:
        //   r8 value, r9 range, ebp avail, r10 state of the bin being decoded,
        //   r11 / r12 the states at `q + 1` / `q + 2`, r13 `q`, r14 where the next
        //   position is written, rbx `t`, r15 the successor table;
        //   rax, rcx, rdx, rsi, rdi scratch.
        // Stack: [rsp] 2 * last_pos, +8 pos, +16 max_pos, +24 ptr, then the saved rbp
        //   and rbx.
        //
        // SAFETY: the code reads the states and stream bytes the Rust loop reads
        // (refills are the ones of `refill`, clamped to `max_pos`), writes states
        // `t[..2 * last_pos]` and at most `last_pos + 1` index bytes. It pushes 48
        // bytes and pops them again (the block is not `nostack`), restores rbx and
        // rbp, and changes no other register than the ones named.
        unsafe {
            std::arch::asm!(
                "push rbx",
                "push rbp",
                "push rax",
                "push rcx",
                "push rdx",
                "push rsi",
                "mov rbx, r12",
                "mov ebp, r10d",
                "xor r13d, r13d",
                "mov r10, qword ptr [rbx]",
                ".p2align 4",
                "2:",
                // The states of both possible next bins, before this one is known.
                "mov r11, qword ptr [rbx + r13*8 + 8]",
                "mov r12, qword ptr [rbx + r13*8 + 16]",
                // rangeTabLPS for the quarter of the range, at the scale of the range.
                "rorx rcx, r9, 58",
                "and ecx, 0x18",
                "shlx rax, r10, rcx",
                "and rax, qword ptr [rip + {mask}]",
                // The shift after an LPS.
                "lzcnt rdx, rax",
                // MPS: the new range needs one shift when it is below 256.
                "xor esi, esi",
                "mov rdi, r9",
                "sub rdi, rax",
                "lea r9, [rdi + rdi]",
                "cmovs r9, rdi",
                "setns sil",
                // LPS when the value is not below the MPS range.
                "mov rcx, r8",
                "shlx rax, rax, rdx",
                "sub rcx, rdi",
                // The state number, for its successors.
                "movzx edi, r10b",
                "cmovae r8, rcx",
                "cmovae r9, rax",
                "cmovae esi, edx",
                "mov rax, qword ptr [r15 + rdi*8]",
                "cmovae rax, qword ptr [r15 + rdi*8 + 1024]",
                // The LPS flag in a register of its own (set to zero by a `mov`, which
                // leaves the flags alone): written into the low byte of `rdx` it would
                // wait for the count of leading zeros there, and the next state waits
                // for the bin.
                "mov ecx, 0",
                "setae cl",
                "shlx r8, r8, rsi",
                // bin = valMPS ^ LPS
                "xor ecx, edi",
                "and ecx, 1",
                "mov qword ptr [rbx + r13*8], rax",
                "sub ebp, esi",
                "cmp ebp, 24",
                "jl 8f",
                "3:",
                // A last flag that is 1 ends the map.
                "mov edx, r13d",
                "and edx, 1",
                "test ecx, edx",
                "jnz 7f",
                // Otherwise a bin of 1 is a significant position.
                "mov byte ptr [r14], r13b",
                "add r14, rcx",
                "or edx, ecx",
                "mov r10, r12",
                "cmovnz r10, r11",
                "add r13, 2",
                "sub r13, rdx",
                "cmp r13, qword ptr [rsp]",
                "jne 2b",
                // The last position is significant without a flag.
                "mov byte ptr [r14], r13b",
                "inc r14",
                "jmp 7f",
                // Refill: 32 more bits below the ones still there.
                "8:",
                "mov rax, qword ptr [rsp + 8]",
                "mov rdi, qword ptr [rsp + 16]",
                "cmp rdi, rax",
                "cmova rdi, rax",
                "add rax, 4",
                "mov qword ptr [rsp + 8], rax",
                "mov rax, qword ptr [rsp + 24]",
                "mov edi, dword ptr [rax + rdi]",
                "bswap edi",
                "mov edx, 23",
                "sub edx, ebp",
                "shlx rdi, rdi, rdx",
                "or r8, rdi",
                "add ebp, 32",
                "jmp 3b",
                "7:",
                "mov r10d, ebp",
                "mov rdx, qword ptr [rsp + 8]",
                "add rsp, 32",
                "pop rbp",
                "pop rbx",
                mask = sym RLPS_MASK_MEM,
                inout("rax") self.ptr => _,
                inout("rcx") self.max_pos => _,
                inout("rdx") pos,
                inout("rsi") 2 * last_pos => _,
                out("rdi") _,
                inout("r8") v,
                inout("r9") r,
                inout("r10") avail,
                out("r11") _,
                inout("r12") t => _,
                out("r13") _,
                inout("r14") index => end,
                in("r15") NEXT.0.as_ptr(),
            );
        }
        self.value = v;
        self.range = r;
        self.avail = avail;
        self.pos = pos;
        end as usize - index as usize
    }

    /// Decisions with the contexts `set[table[k]]` for `k` from `from` down to 1. Writes
    /// every `k` whose bin is 1 to `found`, in this order, and returns how many there are.
    /// (The significance flags of a sub-block in H.265. A loop with every variable in a
    /// register, as in `sig_map_bmi`.)
    ///
    /// # Safety
    /// The CPU must have BMI2 and LZCNT. `from` is not zero, `table` is valid for `from + 1`
    /// bytes, `set` for a state at each of them, and `found` for `from` bytes.
    #[cfg(all(target_arch = "x86_64", not(h264_cabac_portable)))]
    #[inline(always)]
    pub unsafe fn sig_run_bmi(&mut self, set: *mut State, table: *const u8, from: usize, found: *mut u8) -> usize {
        debug_assert!(from > 0);
        let (mut v, mut r, mut avail, mut pos) = (self.value, self.range, self.avail, self.pos);
        let end: *mut u8;
        // Registers inside the loop:
        //   r8 value, r9 range, ebp avail, r10 state, r11 its address, r12 `k`, r13 `table`,
        //   r14 where the next position is written, rbx `set`, r15 the successor table;
        //   rax, rcx, rdx, rsi, rdi scratch.
        // Stack: [rsp] pos, +8 max_pos, +16 ptr, then the saved rbp and rbx.
        //
        // SAFETY: the code reads the stream bytes that `refill` reads, reads and writes
        // the states and writes the positions the caller vouches for. It pushes 40 bytes
        // and pops them again (the block is not `nostack`), restores rbx and rbp, and
        // changes no other register than the ones named.
        unsafe {
            std::arch::asm!(
                "push rbx",
                "push rbp",
                "push rax",
                "push rcx",
                "push rdx",
                "mov rbx, r12",
                "mov ebp, r10d",
                "mov r12, rsi",
                ".p2align 4",
                "2:",
                "movzx r11d, byte ptr [r13 + r12]",
                "lea r11, [rbx + r11*8]",
                "mov r10, qword ptr [r11]",
                // rangeTabLPS for the quarter of the range, at the scale of the range.
                "rorx rcx, r9, 58",
                "and ecx, 0x18",
                "shlx rax, r10, rcx",
                "and rax, qword ptr [rip + {mask}]",
                // The shift after an LPS.
                "lzcnt rdx, rax",
                // MPS: the new range needs one shift when it is below 256.
                "xor esi, esi",
                "mov rdi, r9",
                "sub rdi, rax",
                "lea r9, [rdi + rdi]",
                "cmovs r9, rdi",
                "setns sil",
                // LPS when the value is not below the MPS range.
                "mov rcx, r8",
                "shlx rax, rax, rdx",
                "sub rcx, rdi",
                // The state number, for its successors.
                "movzx edi, r10b",
                "cmovae r8, rcx",
                "cmovae r9, rax",
                "cmovae esi, edx",
                "mov rax, qword ptr [r15 + rdi*8]",
                "cmovae rax, qword ptr [r15 + rdi*8 + 1024]",
                "mov ecx, 0",
                "setae cl",
                "shlx r8, r8, rsi",
                // bin = valMPS ^ LPS
                "xor ecx, edi",
                "and ecx, 1",
                "mov qword ptr [r11], rax",
                "sub ebp, esi",
                "cmp ebp, 24",
                "jl 8f",
                "3:",
                "mov byte ptr [r14], r12b",
                "add r14, rcx",
                "dec r12",
                "jnz 2b",
                "jmp 7f",
                // Refill: 32 more bits below the ones still there.
                "8:",
                "mov rax, qword ptr [rsp]",
                "mov rdi, qword ptr [rsp + 8]",
                "cmp rdi, rax",
                "cmova rdi, rax",
                "add rax, 4",
                "mov qword ptr [rsp], rax",
                "mov rax, qword ptr [rsp + 16]",
                "mov edi, dword ptr [rax + rdi]",
                "bswap edi",
                "mov edx, 23",
                "sub edx, ebp",
                "shlx rdi, rdi, rdx",
                "or r8, rdi",
                "add ebp, 32",
                "jmp 3b",
                "7:",
                "mov r10d, ebp",
                "mov rdx, qword ptr [rsp]",
                "add rsp, 24",
                "pop rbp",
                "pop rbx",
                mask = sym RLPS_MASK_MEM,
                inout("rax") self.ptr => _,
                inout("rcx") self.max_pos => _,
                inout("rdx") pos,
                inout("rsi") from => _,
                out("rdi") _,
                inout("r8") v,
                inout("r9") r,
                inout("r10") avail,
                out("r11") _,
                inout("r12") set => _,
                in("r13") table,
                inout("r14") found => end,
                in("r15") NEXT.0.as_ptr(),
            );
        }
        self.value = v;
        self.range = r;
        self.avail = avail;
        self.pos = pos;
        end as usize - found as usize
    }

    /// The next `n` bypass bins (up to 16), the first one on top, without taking them: they
    /// are the digits of the quotient of value and range, which takes one multiplication.
    #[inline(always)]
    pub fn peek_bypass(&self, n: u32) -> u32 {
        debug_assert!(n <= 16);
        // (below `range` the value has nothing but the bits that follow; at least 24 are there)
        let inverse = INVERSE[(self.range >> 55) as usize & 255];
        (((self.value >> (55 - n)) * inverse) >> 40) as u32
    }

    /// Take `n` bypass bins that are `bins`.
    #[inline(always)]
    pub fn take_bypass(&mut self, bins: u32, n: u32) {
        self.value = self.value.wrapping_sub(bins as u64 * (self.range >> n)) << n;
        self.avail -= n as i32;
        self.refill();
    }

    /// The arithmetic part of a decision: updates range, value and `state` and returns
    /// whether the LPS was decoded (0 / 1) and the number of bits consumed.
    #[cfg(any(h264_cabac_portable, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    #[inline(always)]
    fn decide<const BMI: bool>(&mut self, state: &mut State) -> (u32, u32) {
        let e = *state;
        let r = self.range;
        // Both successors are loaded before the decision is known. The loads are
        // volatile only to keep the compiler from merging them into one load from a
        // selected address, which would start after the decision and delay the next
        // bin of the same context.
        let s = e as usize & 127;
        // SAFETY: plain reads through valid references.
        let (next_mps, next_lps) =
            unsafe { (std::ptr::read_volatile(&NEXT.0[0][s]), std::ptr::read_volatile(&NEXT.0[1][s])) };
        let quarter = (r >> 58) & 0x18;
        let rlps = (e << quarter) & RLPS_MASK;
        let lps_shift = (e >> (8 + (quarter >> 1))) as u32 & 7;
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
    fn decide<const BMI: bool>(&mut self, state: &mut State) -> (u32, u32) {
        let (mut r, mut v, mut e) = (self.range, self.value, *state);
        let (lps, shift): (u64, u64);
        let next = NEXT.0.as_ptr() as *const State;
        if BMI {
            // The same with BMI2 and LZCNT: a shift by a variable count that leaves
            // the flags alone is one micro-operation here and three as `shl r, cl` on
            // Intel processors, and the count need not be in `rcx`; the shift after an
            // LPS is counted instead of looked up.
            // SAFETY: as below; the caller has checked that the CPU has BMI2 and LZCNT.
            unsafe {
                std::arch::asm!(
                    // rangeTabLPS for the quarter of the range (its bits 6 and 7).
                    "rorx {c}, {r}, 58",
                    "and {c:e}, 0x18",
                    "shlx {a}, {e}, {c}",
                    "and {a}, qword ptr [rip + {mask}]",
                    // Its renormalisation shift.
                    "lzcnt {t}, {a}",
                    // MPS range; one shift when it fell below 256 (top bit clear).
                    "xor {x:e}, {x:e}",
                    "mov {rm}, {r}",
                    "sub {rm}, {a}",
                    "lea {r}, [{rm} + {rm}]",
                    "cmovs {r}, {rm}",
                    "setns {x:l}",
                    // LPS when the value is not below the MPS range.
                    "mov {c}, {v}",
                    "shlx {a}, {a}, {t}",
                    "sub {c}, {rm}",
                    // The state number, for its successors.
                    "movzx {rm:e}, {e:l}",
                    "cmovae {v}, {c}",
                    "cmovae {r}, {a}",
                    "mov {e}, qword ptr [{next} + {rm}*8]",
                    "cmovae {e}, qword ptr [{next} + {rm}*8 + 1024]",
                    "cmovae {x:e}, {t:e}",
                    // `t` was at most 6: the flag is the whole register.
                    "setae {t:l}",
                    "shlx {v}, {v}, {x}",
                    mask = sym RLPS_MASK_MEM,
                    next = in(reg) next,
                    r = inout(reg) r,
                    v = inout(reg) v,
                    e = inout(reg) e,
                    x = out(reg) shift,
                    t = out(reg) lps,
                    a = out(reg) _,
                    rm = out(reg) _,
                    c = out(reg) _,
                    options(pure, readonly, nostack),
                );
            }
            self.range = r;
            self.value = v;
            *state = e;
            return (lps as u32, shift as u32);
        }
        // SAFETY: the code reads the two successors of the state in `NEXT` (the state
        // number is below 128) and nothing else in memory; it writes only the
        // registers named below. It is written to need few of them (x86-64 has 15,
        // and the loops around a decision have state of their own): `rcx` is shift
        // count, scratch and finally the number of bits consumed.
        unsafe {
            std::arch::asm!(
                // rangeTabLPS for the quarter of the range (its bits 6 and 7).
                "mov rcx, {r}",
                "shr rcx, 58",
                "and ecx, 0x18",
                "mov {a}, {e}",
                "shl {a}, cl",
                "and {a}, qword ptr [rip + {mask}]",
                // Its renormalisation shift.
                "shr ecx, 1",
                "add ecx, 8",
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
                "movzx ecx, {e:l}",
                "mov {e}, qword ptr [{next} + rcx*8]",
                "lea {next}, [{next} + rcx*8]",
                "mov rcx, {v}",
                "sub rcx, {rm}",
                "cmovae {v}, rcx",
                "cmovae {r}, {a}",
                "cmovae {e}, qword ptr [{next} + 1024]",
                "mov ecx, {x:e}",
                "cmovae ecx, {t:e}",
                "setae {x:l}",
                "shl {v}, cl",
                mask = sym RLPS_MASK_MEM,
                next = inout(reg) next => _,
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

    /// As above, written out for AArch64. The time of a bin is the chain from one
    /// range to the next, and the compiler does not find the shortest form of two
    /// steps: the MPS range needs at most one shift, which the sign of the
    /// subtraction selects directly, and the successor states are selected from two
    /// values loaded beforehand.
    #[cfg(all(target_arch = "aarch64", not(h264_cabac_portable)))]
    #[inline(always)]
    fn decide<const BMI: bool>(&mut self, state: &mut State) -> (u32, u32) {
        let (mut r, mut v, mut e) = (self.range, self.value, *state);
        let (lps, shift): (u64, u64);
        // SAFETY: the code reads the two successors of the state in `NEXT` (the state
        // number is below 128) and nothing else in memory; it writes only the
        // registers named below.
        unsafe {
            std::arch::asm!(
                "and {t0}, {e}, #127",
                "add {np}, {np}, {t0}, lsl #3",
                "ldr {n0}, [{np}]",
                "ldr {n1}, [{np}, #1024]",
                // rangeTabLPS for the quarter of the range (its bits 6 and 7).
                "lsr {t0}, {r}, #58",
                "and {t0}, {t0}, #0x18",
                "lsl {a}, {e}, {t0}",
                "and {a}, {a}, #0x7f80000000000000",
                // Its renormalisation shift.
                "clz {t0}, {a}",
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
                np = inout(reg) NEXT.0.as_ptr() as *const State => _,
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

    /// Up to 16 bypass bins, the first one on top.
    #[inline(always)]
    pub fn bypass_bits(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 16);
        // (a refill leaves at least 24 bits)
        let half = self.range >> 1;
        let (mut v, mut bits) = (self.value, 0);
        for _ in 0..n {
            let bit = v >= half;
            v = (v - if bit { half } else { 0 }) << 1;
            bits = bits << 1 | bit as u32;
        }
        self.value = v;
        self.avail -= n as i32;
        self.refill();
        bits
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
    for (ctx, mn) in tab.iter().enumerate() {
        let pre = (((mn[0] as i32 * qp) >> 4) + mn[1] as i32).clamp(1, 126);
        states[slot(ctx)] = EXPANDED[if pre <= 63 { (63 - pre) << 1 } else { ((pre - 64) << 1) | 1 } as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes without a pattern.
    fn noise(n: usize) -> Vec<u8> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut byte = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        };
        // (the first nine bits are an offset below 510)
        let mut v: Vec<u8> = std::iter::once(0x5a).chain((1..n).map(|_| byte())).collect();
        v.resize(n + crate::bits::PADDING, 0);
        v
    }

    fn engine(data: &[u8]) -> Cabac {
        let mut e = Cabac::empty();
        // SAFETY: `noise` puts the padding behind the data.
        unsafe { e.init(data.as_ptr(), data.len() - crate::bits::PADDING) };
        e
    }

    fn same(a: &Cabac, b: &Cabac) {
        assert_eq!((a.value, a.range, a.avail, a.pos), (b.value, b.range, b.avail, b.pos));
    }

    #[test]
    fn bypass_bins_by_division() {
        let data = noise(60_000);
        let (mut a, mut b) = (engine(&data), engine(&data));
        let mut states = [context(20), context(20)];
        for i in 0..20_000u32 {
            // (a decision in between, for another range)
            assert_eq!(a.decode_x::<false>(&mut states[0]), b.decode_x::<false>(&mut states[1]));
            let n = i % 17;
            let bins = a.peek_bypass(n);
            assert_eq!(bins, b.bypass_bits(n), "{n} bins, range {}", b.range >> 55);
            a.take_bypass(bins, n);
            same(&a, &b);
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", not(h264_cabac_portable)))]
    fn runs_of_flags() {
        if !(is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("lzcnt")) {
            return;
        }
        let data = noise(20_000);
        let (mut a, mut b) = (engine(&data), engine(&data));
        let table: [u8; 16] = std::array::from_fn(|k| (k * 7 % 11) as u8);
        let mut x: [State; 16] = std::array::from_fn(|k| context(k as u8 * 5));
        let mut y = x;
        for i in 0..8_000 {
            let from = i % 15 + 1;
            let (mut found, mut expected) = ([0u8; 16], Vec::new());
            // SAFETY: the instructions are there, and the arrays have 16 entries.
            let n = unsafe { a.sig_run_bmi(x.as_mut_ptr(), table.as_ptr(), from, found.as_mut_ptr()) };
            for k in (1..=from).rev() {
                if b.decode_x::<false>(&mut y[table[k] as usize]) != 0 {
                    expected.push(k as u8);
                }
            }
            assert_eq!(found[..n], expected[..]);
            assert!(x == y);
            same(&a, &b);
        }
    }
}
