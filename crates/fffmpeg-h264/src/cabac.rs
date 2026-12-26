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
        let e = *state;
        let (lps, shift) = self.decide::<BMI>(state);
        self.avail -= shift as i32;
        self.refill();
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

    /// A run of coefficient levels that are 1, last coefficient first: for
    /// `k = count - 1, count - 2, ...` decodes the first bin of the level of
    /// coefficient `k` and, while it is 0, the sign, and stores the dequantised
    /// coefficient at `out[scan[index[k] >> 1]]`. Stops in front of the sign of the
    /// first level above 1. Returns whether there was one and the `k` reached (the
    /// coefficient above 1, or 0 when all are done).
    ///
    /// `ctx` is the context of the first bin; after every level of 1 it moves on by
    /// one, up to `ctx_max` (pass `ctx` itself for a context that stays). The states
    /// are kept in memory as the Rust loop leaves them. `qmul` holds the factors by
    /// position; `(factor + 32) >> 6` is stored (negated factor for a negative
    /// level).
    ///
    /// This is the level loop of `cabac_residual` for its common case, with the
    /// variables in registers of its own choosing, as [`Cabac::sig_map_bmi`].
    ///
    /// # Safety
    /// The CPU must have BMI2 and LZCNT. `count` must not be zero; `index` must hold
    /// `count` bytes whose halves are valid indices into `scan`, whose entries are
    /// valid indices into `out` and `qmul`; `ctx..=ctx_max` must be valid states.
    #[cfg(all(target_arch = "x86_64", not(h264_cabac_portable)))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn level_ones_bmi(
        &mut self,
        ctx: *mut State,
        ctx_max: *mut State,
        count: usize,
        index: *const u8,
        scan: *const u8,
        out: *mut i16,
        qmul: *const i32,
    ) -> (bool, usize) {
        let (mut v, mut r, mut avail, mut pos) = (self.value, self.range, self.avail, self.pos);
        let mut k = count;
        let hit: u64;
        // 32 more bits below the ones still there, then on to `$to`.
        macro_rules! refill {
            ($to:literal) => {
                concat!(
                    "mov rax, qword ptr [rsp + 16]\n",
                    "mov rdi, qword ptr [rsp + 24]\n",
                    "cmp rdi, rax\n",
                    "cmova rdi, rax\n",
                    "add rax, 4\n",
                    "mov qword ptr [rsp + 16], rax\n",
                    "mov rax, qword ptr [rsp + 32]\n",
                    "mov edi, dword ptr [rax + rdi]\n",
                    "bswap edi\n",
                    "mov ecx, 23\n",
                    "sub ecx, ebp\n",
                    "shlx rdi, rdi, rcx\n",
                    "or r8, rdi\n",
                    "add ebp, 32\n",
                    "jmp ",
                    $to
                )
            };
        }
        // Registers inside the loop:
        //   r8 value, r9 range, ebp avail, r10 state of the first-bin context,
        //   r11 that context, r12 the last context, r13 `k`, r14 `index`, rbx `scan`,
        //   r15 the successor table; rax, rcx, rdx, rsi, rdi scratch.
        // Stack: [rsp] qmul, +8 out, +16 pos, +24 max_pos, +32 ptr, then the saved
        //   rbp and rbx.
        //
        // The decision and the sign are decoded one after the other and the stream is
        // refilled once after both: the sign takes one bit, and at least 16 are valid
        // after a decision. The engine is then in the state the Rust loop reaches by
        // refilling after each of the two.
        //
        // SAFETY: the code reads and writes what the Rust loop does: the states
        // `ctx..=ctx_max`, the successor table, `index`, `scan`, `qmul`, `out` and
        // the stream (refills are the ones of `refill`, clamped to `max_pos`). It
        // pushes 56 bytes and pops them again (the block is not `nostack`), restores
        // rbx and rbp, and changes no other register than the ones named.
        unsafe {
            std::arch::asm!(
                "push rbx",
                "push rbp",
                "push rax",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "mov rbx, r15",
                "lea r15, [rip + {next}]",
                "mov ebp, r10d",
                "mov r10, qword ptr [r11]",
                ".p2align 4",
                "2:",
                "dec r13",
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
                "mov r10, qword ptr [r15 + rdi*8]",
                "cmovae r10, qword ptr [r15 + rdi*8 + 1024]",
                "mov ecx, 0",
                "setae cl",
                "shlx r8, r8, rsi",
                "sub ebp, esi",
                // bin = valMPS ^ LPS; 1: a level above 1.
                "xor ecx, edi",
                "test cl, 1",
                "jnz 6f",
                // The context of the next coefficient: one on, up to the last one.
                // Its state is loaded only when the context changes: a state that
                // stays is used from the register (a load would have to wait for the
                // store before it).
                "mov qword ptr [r11], r10",
                "lea rax, [r11 + 8]",
                "cmp rax, r12",
                "cmova rax, r12",
                "cmp rax, r11",
                "cmovne r10, qword ptr [rax]",
                "mov r11, rax",
                // The sign: a bypass bin. edx = -1 for a positive level.
                "mov rax, r9",
                "shr rax, 1",
                "mov rcx, r8",
                "sub rcx, rax",
                "cmovae r8, rcx",
                "sbb edx, edx",
                "add r8, r8",
                "dec ebp",
                // The coefficient: the factor of its position, negated for a 1 sign.
                "movzx eax, byte ptr [r14 + r13]",
                "shr eax, 1",
                "movzx eax, byte ptr [rbx + rax]",
                "mov rcx, qword ptr [rsp]",
                "mov ecx, dword ptr [rcx + rax*4]",
                "not edx",
                "xor ecx, edx",
                "sub ecx, edx",
                "add ecx, 32",
                "sar ecx, 6",
                "mov rdx, qword ptr [rsp + 8]",
                "mov word ptr [rdx + rax*2], cx",
                "cmp ebp, 24",
                "jl 8f",
                "3:",
                "test r13, r13",
                "jnz 2b",
                "xor eax, eax",
                "jmp 7f",
                "8:",
                refill!("3b"),
                "4:",
                refill!("5f"),
                // A level above 1: refill as after any decision and leave.
                "6:",
                "cmp ebp, 24",
                "jl 4b",
                "5:",
                "mov eax, 1",
                "7:",
                "mov qword ptr [r11], r10",
                "mov r10d, ebp",
                "mov rdx, qword ptr [rsp + 16]",
                "add rsp, 40",
                "pop rbp",
                "pop rbx",
                next = sym NEXT,
                mask = sym RLPS_MASK_MEM,
                inout("rax") self.ptr => hit,
                inout("rcx") self.max_pos => _,
                inout("rdx") pos,
                inout("rsi") out => _,
                inout("rdi") qmul => _,
                inout("r8") v,
                inout("r9") r,
                inout("r10") avail,
                inout("r11") ctx => _,
                in("r12") ctx_max,
                inout("r13") k,
                in("r14") index,
                inout("r15") scan => _,
            );
        }
        self.value = v;
        self.range = r;
        self.avail = avail;
        self.pos = pos;
        (hit != 0, k)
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
