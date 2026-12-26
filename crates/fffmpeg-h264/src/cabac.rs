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

/// Per state number: the context variable after an MPS and after an LPS.
static NEXT: [[State; 2]; 128] = {
    let mut t = [[0; 2]; 128];
    let mut s = 0;
    while s < 128 {
        t[s] = [expand(TRANS[s] as usize), expand(TRANS[128 + s] as usize)];
        s += 1;
    }
    t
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

    /// Take over what decoding changes in `eng`, a copy of `self` made with [`Cabac::local`].
    #[inline(always)]
    pub fn store(&mut self, eng: &Cabac) {
        self.value = eng.value;
        self.range = eng.range;
        self.avail = eng.avail;
        self.pos = eng.pos;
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
        self.decode_x::<false>(state)
    }

    /// [`Cabac::decode`] on a state held in a local: for runs of bins with the same
    /// context, where a state in memory would be stored and loaded again for every bin.
    #[inline(always)]
    pub fn decode_reg(&mut self, state: &mut State) -> u32 {
        self.decode_reg_x::<false>(state)
    }

    /// [`Cabac::decode`]; with `BMI` the code may use BMI2 instructions (x86-64: the
    /// caller must have checked that the CPU has them; ignored elsewhere).
    #[inline(always)]
    pub fn decode_x<const BMI: bool>(&mut self, state: &mut State) -> u32 {
        // The engine is written back after the state: a store to a state whose
        // address the compiler cannot place may, for all it knows, change the engine,
        // which it would then load again for the next bin. Written last, the engine
        // is known to be what was just stored, and the chain from one range to the
        // next does not pass through memory.
        let mut eng = self.local();
        let mut s = *state;
        let bin = eng.decode_reg_x::<BMI>(&mut s);
        *state = s;
        self.store(&eng);
        bin
    }

    /// [`Cabac::decode_reg`]; `BMI` as for [`Cabac::decode_x`].
    #[inline(always)]
    pub fn decode_reg_x<const BMI: bool>(&mut self, state: &mut State) -> u32 {
        let e = *state;
        // The state number is 7 bits wide: the index is inside the table.
        let next = NEXT[(e >> 48) as usize & 127];
        let (lps, shift) = self.decide::<BMI>(state, next);
        self.avail -= shift as i32;
        self.refill();
        ((e >> 48) as u32 & 1) ^ lps
    }

    /// The significance map of a residual block whose contexts are numbered by
    /// position: `significant_coeff_flag` of position `p` uses `sig_st[p]` and
    /// `last_significant_coeff_flag` uses `last_st[p]`. Writes the positions of the
    /// non-zero coefficients to `index` in coding order and returns how many there
    /// are. `last_pos` is the last position of the block (it has no flags of its own).
    ///
    /// This is the loop of `cabac_residual` with every variable in a register of
    /// its own choosing: the compiler, with the state of the caller to keep as well,
    /// moves several of them through the stack for every bin.
    ///
    /// # Safety
    /// The CPU must have BMI2. `sig_st` and `last_st` must be valid for `last_pos + 1`
    /// and `last_pos` states, `index` for `last_pos + 1` bytes, and `last_pos` must
    /// not be zero.
    #[cfg(all(target_arch = "x86_64", not(h264_cabac_portable)))]
    #[inline(always)]
    pub unsafe fn sig_map_bmi(
        &mut self,
        sig_st: *mut State,
        last_st: *mut State,
        last_pos: usize,
        index: *mut u8,
    ) -> usize {
        let (mut v, mut r, mut avail, mut pos) = (self.value, self.range, self.avail, self.pos);
        let end: *mut u8;
        // Registers inside the loop:
        //   r8 value, r9 range, ebp avail, r10 state of the bin being decoded,
        //   r11 / r12 the states of the two bins that can follow it (significance of
        //   the next position, last flag of this one), r13 position, r14 where the
        //   next position is written, r15 0 for a significance bin or the distance
        //   from `sig_st` to `last_st` for a last flag, rbx `sig_st`;
        //   rax, rcx, rdx, rsi, rdi scratch.
        // Stack: [rsp] last_pos, +8 distance, +16 last_st, +24 pos, +32 max_pos,
        //   +40 ptr, then the saved rbp and rbx.
        //
        // SAFETY: the code reads the states and stream bytes the Rust loop reads
        // (refills are the ones of `refill`, clamped to `max_pos`), writes states
        // `sig_st[..last_pos]`, `last_st[..last_pos]` and at most `last_pos + 1` index
        // bytes. It pushes 64 bytes and pops them again (the block is not `nostack`),
        // restores rbx and rbp, and changes no other register than the ones named.
        unsafe {
            std::arch::asm!(
                "push rbx",
                "push rbp",
                "push rax",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push r11",
                "mov rbx, r12",
                "mov ebp, r10d",
                "xor r13d, r13d",
                "xor r15d, r15d",
                "mov r10, qword ptr [rbx]",
                ".p2align 4",
                "2:",
                // The states of both possible next bins, before this one is known.
                "mov rdi, qword ptr [rsp + 16]",
                "mov r11, qword ptr [rbx + r13*8 + 8]",
                "mov r12, qword ptr [rdi + r13*8]",
                // rangeTabLPS for the quarter of the range, at the scale of the range.
                "rorx rcx, r9, 58",
                "and ecx, 0x18",
                "shrx rax, r10, rcx",
                "movzx eax, al",
                "shl rax, 55",
                // The shift after an LPS: the 4-bit field of that quarter.
                "shr ecx, 1",
                "or ecx, 0x20",
                "shrx rdx, r10, rcx",
                "and edx, 7",
                "mov rcx, r8",
                "sub rcx, r9",
                // MPS: the new range needs one shift when it is below 256.
                "xor esi, esi",
                "mov rdi, r9",
                "sub rdi, rax",
                "lea r9, [rdi + rdi]",
                "cmovs r9, rdi",
                "setns sil",
                // 16 times the state number: the offset of its successors.
                "mov rdi, r10",
                "shr rdi, 44",
                "and edi, 0x7f0",
                // LPS when value - (range - rangeTabLPS) does not go below zero.
                "add rcx, rax",
                "shlx rax, rax, rdx",
                "cmovc r8, rcx",
                "cmovc r9, rax",
                "cmovc esi, edx",
                "lea rax, [rip + {next}]",
                "mov rcx, qword ptr [rax + rdi]",
                "cmovc rcx, qword ptr [rax + rdi + 8]",
                // `edx` was at most 7: the flag is the whole register.
                "setc dl",
                "shlx r8, r8, rsi",
                // bin = valMPS ^ LPS
                "shr edi, 4",
                "xor edx, edi",
                "and edx, 1",
                // Store the new state of the context just used.
                "lea rax, [rbx + r15]",
                "mov qword ptr [rax + r13*8], rcx",
                "sub ebp, esi",
                "cmp ebp, 24",
                "jl 8f",
                "3:",
                // ecx = 1 for a significance bin that is 1.
                "cmp r15, 1",
                "sbb ecx, ecx",
                "and ecx, edx",
                // A last flag that is 1 ends the map.
                "cmp edx, ecx",
                "jne 7f",
                "mov byte ptr [r14], r13b",
                "add r14, rcx",
                // After a 1 significance bin: the last flag of this position.
                // Otherwise: the significance bin of the next position.
                "test ecx, ecx",
                "mov r15d, 0",
                "cmovnz r15, qword ptr [rsp + 8]",
                "mov r10, r11",
                "cmovnz r10, r12",
                "xor ecx, 1",
                "add r13, rcx",
                "cmp r13, qword ptr [rsp]",
                "jne 2b",
                // The last position is significant without a flag.
                "mov byte ptr [r14], r13b",
                "inc r14",
                "jmp 7f",
                // Refill: 32 more bits below the ones still there.
                "8:",
                "mov rax, qword ptr [rsp + 24]",
                "mov rdi, qword ptr [rsp + 32]",
                "cmp rdi, rax",
                "cmova rdi, rax",
                "add rax, 4",
                "mov qword ptr [rsp + 24], rax",
                "mov rax, qword ptr [rsp + 40]",
                "mov edi, dword ptr [rax + rdi]",
                "bswap edi",
                "mov ecx, 23",
                "sub ecx, ebp",
                "shlx rdi, rdi, rcx",
                "or r8, rdi",
                "add ebp, 32",
                "jmp 3b",
                "7:",
                "mov r10d, ebp",
                "mov rdx, qword ptr [rsp + 24]",
                "add rsp, 48",
                "pop rbp",
                "pop rbx",
                next = sym NEXT,
                inout("rax") self.ptr => _,
                inout("rcx") self.max_pos => _,
                inout("rdx") pos,
                inout("rsi") last_st => _,
                inout("rdi") (last_st as usize).wrapping_sub(sig_st as usize) => _,
                inout("r8") v,
                inout("r9") r,
                inout("r10") avail,
                inout("r11") last_pos => _,
                inout("r12") sig_st => _,
                out("r13") _,
                inout("r14") index => end,
                out("r15") _,
            );
        }
        self.value = v;
        self.range = r;
        self.avail = avail;
        self.pos = pos;
        end as usize - index as usize
    }

    /// The arithmetic part of a decision: updates range, value and `state` (to
    /// `next[0]` after an MPS, `next[1]` after an LPS) and returns whether the LPS
    /// was decoded (0 / 1) and the number of bits consumed.
    #[cfg(any(h264_cabac_portable, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    #[inline(always)]
    fn decide<const BMI: bool>(&mut self, state: &mut State, next: [State; 2]) -> (u32, u32) {
        let e = *state;
        let r = self.range;
        let [next_mps, next_lps] = next;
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
    fn decide<const BMI: bool>(&mut self, state: &mut State, next: [State; 2]) -> (u32, u32) {
        let (mut r, mut v, mut e) = (self.range, self.value, *state);
        let (lps, shift): (u64, u64);
        // The successor states come in registers: code that reads memory would make
        // the compiler bring everything in memory up to date before it, the engine
        // included.
        if BMI {
            // The same with BMI2: a shift by a variable count that leaves the flags
            // alone is one micro-operation here and three as `shl r, cl` on Intel
            // processors, and the count need not be in `rcx`. The decision is taken
            // from the carry of `(value - range) + rangeTabLPS`, which is known one
            // step before the MPS range is.
            // SAFETY: the code touches no memory and writes only the registers named
            // below; the caller has checked that the CPU has BMI2.
            unsafe {
                std::arch::asm!(
                    // rangeTabLPS for the quarter of the range (its bits 6 and 7).
                    "mov {c}, {r}",
                    "shr {c}, 58",
                    "and {c:e}, 0x18",
                    "shrx {a}, {e}, {c}",
                    "movzx {a:e}, {a:l}",
                    "shl {a}, 55",
                    // Its renormalisation shift.
                    "shr {c:e}, 1",
                    "or {c:e}, 0x20",
                    "shrx {t}, {e}, {c}",
                    "and {t:e}, 7",
                    // value - range: negative, as the value is below the range.
                    "mov {c}, {v}",
                    "sub {c}, {r}",
                    // MPS range; one shift when it fell below 256 (top bit clear).
                    "xor {x:e}, {x:e}",
                    "mov {rm}, {r}",
                    "sub {rm}, {a}",
                    "lea {r}, [{rm} + {rm}]",
                    "cmovs {r}, {rm}",
                    "setns {x:l}",
                    // LPS when value - (range - rangeTabLPS) does not go below zero.
                    "add {c}, {a}",
                    "shlx {a}, {a}, {t}",
                    "cmovc {v}, {c}",
                    "cmovc {r}, {a}",
                    "cmovc {n0}, {n1}",
                    "cmovc {x:e}, {t:e}",
                    // `t` was at most 7: the flag is the whole register.
                    "setc {t:l}",
                    "shlx {v}, {v}, {x}",
                    r = inout(reg) r,
                    v = inout(reg) v,
                    e = in(reg) e,
                    n0 = inout(reg) next[0] => e,
                    n1 = in(reg) next[1],
                    x = out(reg) shift,
                    t = out(reg) lps,
                    a = out(reg) _,
                    rm = out(reg) _,
                    c = out(reg) _,
                    options(pure, nomem, nostack),
                );
            }
            self.range = r;
            self.value = v;
            *state = e;
            return (lps as u32, shift as u32);
        }
        // SAFETY: the code touches no memory and writes only the registers named
        // below: `rcx` is shift count, scratch and finally the number of bits consumed.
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
                "mov rcx, {v}",
                "sub rcx, {rm}",
                "cmovae {v}, rcx",
                "cmovae {r}, {a}",
                "cmovae {n0}, {n1}",
                "mov ecx, {x:e}",
                "cmovae ecx, {t:e}",
                "setae {x:l}",
                "shl {v}, cl",
                r = inout(reg) r,
                v = inout(reg) v,
                e = in(reg) e,
                n0 = inout(reg) next[0] => e,
                n1 = in(reg) next[1],
                x = out(reg) lps,
                a = out(reg) _,
                rm = out(reg) _,
                t = out(reg) _,
                out("rcx") shift,
                options(pure, nomem, nostack),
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
    fn decide<const BMI: bool>(&mut self, state: &mut State, next: [State; 2]) -> (u32, u32) {
        let (mut r, mut v, mut e) = (self.range, self.value, *state);
        let (lps, shift): (u64, u64);
        // SAFETY: the code touches no memory and writes only the registers named below.
        unsafe {
            std::arch::asm!(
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
                r = inout(reg) r,
                v = inout(reg) v,
                e = inout(reg) e,
                sh = out(reg) shift,
                lps = out(reg) lps,
                n0 = in(reg) next[0],
                n1 = in(reg) next[1],
                a = out(reg) _,
                rm = out(reg) _,
                t0 = out(reg) _,
                t1 = out(reg) _,
                options(pure, nomem, nostack),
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
