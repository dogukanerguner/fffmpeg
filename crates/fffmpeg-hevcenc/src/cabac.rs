//! CABAC: contexts (H.265 clause 9.3.2), the arithmetic coder (9.3.4.x), which is that of H.264, and
//! a counter that says what bins would cost.
use fffmpeg_h264::cabac_tables::RANGE_LPS;
use std::sync::OnceLock;

// Offsets of the syntax elements in the context array.
pub const SAO_MERGE: usize = 0;
pub const SAO_TYPE: usize = 1;
pub const SPLIT_CU: usize = 2;
pub const CU_SKIP: usize = 6;
pub const PRED_MODE: usize = 9;
pub const PART_MODE: usize = 10;
pub const PREV_INTRA_LUMA: usize = 14;
pub const INTRA_CHROMA: usize = 15;
pub const RQT_ROOT_CBF: usize = 16;
pub const MERGE_FLAG: usize = 17;
pub const MERGE_IDX: usize = 18;
pub const INTER_PRED_IDC: usize = 19;
pub const REF_IDX: usize = 24;
pub const MVP_FLAG: usize = 26;
pub const SPLIT_TRANSFORM: usize = 27;
pub const CBF_LUMA: usize = 30;
pub const CBF_CHROMA: usize = 32;
/// The last of [`CBF_CHROMA`], which only 4:4:4 needs (its initial value is that of contexts not in use).
pub const CBF_CHROMA_DEEP: usize = 154;
/// (not in use without lossless blocks; its initial value is that, too)
pub const CU_BYPASS: usize = 155;
pub const MVD_GREATER0: usize = 36;
pub const MVD_GREATER1: usize = 37;
pub const CU_QP_DELTA: usize = 38;
pub const TRANSFORM_SKIP: usize = 40;
pub const LAST_X: usize = 42;
pub const LAST_Y: usize = 60;
pub const CODED_SUB_BLOCK: usize = 78;
pub const SIG_COEFF: usize = 82;
pub const GREATER1: usize = 124;
pub const GREATER2: usize = 148;

/// Those in use; [`Contexts`] has a few more, so that masks can stand for checks.
const USED: usize = 154;
pub const CONTEXTS: usize = 160;

/// Initial values by initType (tables 9-5 to 9-37); 154 where a type has no such element.
#[rustfmt::skip]
const INIT: [[u8; USED]; 3] = [
    [
        153, 200, 139, 141, 157, 154, 154, 154, 154, 154,
        184, 154, 154, 154, 184, 63, 154, 154, 154,
        154, 154, 154, 154, 154, 154, 154, 154, 153, 138, 138, 111, 141, 94, 138, 182, 154,
        154, 154, 154, 154, 139, 139,
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        91, 171, 134, 141,
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125,
        107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
        140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197,
        138, 153, 136, 167, 152, 152,
    ],
    [
        153, 185, 107, 139, 126, 154, 197, 185, 201, 149,
        154, 139, 154, 154, 154, 152, 79, 110, 122,
        95, 79, 63, 31, 31, 153, 153, 168, 124, 138, 94, 153, 111, 149, 107, 167, 154,
        140, 198, 154, 154, 139, 139,
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        121, 140, 61, 154,
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140,
        154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182,
        107, 167, 91, 122, 107, 167,
    ],
    [
        153, 160, 107, 139, 126, 154, 197, 185, 201, 134,
        154, 139, 154, 154, 183, 152, 79, 154, 137,
        95, 79, 63, 31, 31, 153, 153, 168, 224, 167, 122, 153, 111, 149, 92, 167, 154,
        169, 198, 154, 154, 139, 139,
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        121, 140, 61, 154,
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140,
        154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
        107, 167, 91, 107, 107, 167,
    ],
];

/// `pStateIdx << 1 | valMps` of every context.
pub type Contexts = [u8; CONTEXTS];

/// The contexts at the start of a slice of `init_type` with this quantiser.
pub fn init_contexts(init_type: usize, qp: i32) -> Contexts {
    let qp = qp.clamp(0, 51);
    std::array::from_fn(|i| {
        let v = *INIT[init_type].get(i).unwrap_or(&154) as i32;
        let (slope, offset) = ((v >> 4) * 5 - 45, ((v & 15) << 3) - 16);
        let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
        (if pre <= 63 { (63 - pre) << 1 } else { (pre - 64) << 1 | 1 }) as u8
    })
}

/// `transIdxLps`
const LPS_NEXT: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37,
    38, 38, 63,
];

/// The state after a bin, by `state * 2 + (is it the less probable one)`.
static NEXT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let (p, mps, lps) = (i >> 2, (i >> 1 & 1) as u8, i & 1 == 1);
        t[i] = if lps {
            LPS_NEXT[p] << 1 | if p == 0 { mps ^ 1 } else { mps }
        } else {
            (if p < 62 { p + 1 } else { p } << 1) as u8 | mps
        };
        i += 1;
    }
    t
};

/// What a bit costs in the units of [`Counter`].
pub const BIT: u32 = 4096;

/// By `state * 2 + bin`: the state after the bin in the low 8 bits, above them its cost.
pub type Costs = [u32; 256];

pub fn costs() -> &'static Costs {
    static T: OnceLock<Costs> = OnceLock::new();
    T.get_or_init(|| {
        let alpha = crate::fmath::pow(0.01875 / 0.5, 1.0 / 63.0);
        std::array::from_fn(|i| {
            let (state, bin) = (i >> 1, i & 1);
            let p = 0.5 * crate::fmath::pow(alpha, (state >> 1) as f64);
            let lps = bin != state & 1;
            let cost = -crate::fmath::log2(if lps { p } else { 1.0 - p }) * BIT as f64;
            (cost.round() as u32) << 8 | NEXT[state * 2 + lps as usize] as u32
        })
    })
}

/// Where the bins of the syntax go: to the arithmetic coder or to the counter.
pub trait Coder {
    fn bin(&mut self, ctx: usize, bin: bool);
    /// `n` (up to 32) bins without a context, the most significant first.
    fn bypass(&mut self, n: u32, v: u32);
    fn terminate(&mut self, bin: bool);

    /// Exp-Golomb code of order `k`.
    fn golomb(&mut self, mut v: u32, mut k: u32) {
        while v >= 1 << k {
            self.bypass(1, 1);
            v -= 1 << k;
            k += 1;
        }
        self.bypass(k + 1, v);
    }
}

/// The arithmetic coder.
///
/// `low` has the code value in its lowest `64 - left` bits, and a carry above them. When more than 44
/// are in use, the top 32 leave as one word. A word of ones is only counted, as a later carry would
/// turn it into zeros; another one is held back until the next shows whether a carry comes its way.
pub struct Writer {
    low: u64,
    range: u32,
    left: i32,
    held: u32,
    /// The held word and the ones behind it.
    num_held: u32,
    out: Vec<u8>,
    pub ctx: Contexts,
}

/// `left` of an empty coder: nine bits are in use.
const START: i32 = 55;

impl Writer {
    /// Appends to whole bytes.
    pub fn new(out: Vec<u8>, ctx: Contexts) -> Writer {
        Writer { low: 0, range: 510, left: START, held: 0, num_held: 0, out, ctx }
    }

    #[inline(always)]
    fn room(&mut self) {
        if self.left < 20 {
            self.leave();
        }
    }

    #[inline(never)]
    fn leave(&mut self) {
        let lead = self.low >> (32 - self.left);
        self.left += 32;
        self.low &= u64::MAX >> self.left;
        if lead == 0xffff_ffff {
            self.num_held += 1;
            return;
        }
        if self.num_held > 0 {
            self.release((lead >> 32) as u32);
        }
        (self.num_held, self.held) = (1, lead as u32);
    }

    /// What is held back goes out, now that it is known whether there is a carry.
    fn release(&mut self, carry: u32) {
        for i in 0..self.num_held {
            let word = if i == 0 { self.held } else { u32::MAX };
            self.out.extend_from_slice(&word.wrapping_add(carry).to_be_bytes());
        }
        self.num_held = 0;
    }

    /// Bytes so far, about.
    pub fn len(&self) -> usize {
        self.out.len() + 4 * self.num_held as usize + (64 - self.left) as usize / 8
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// After the bin that ends the slice: the bytes with the stop bit behind them.
    pub fn finish(mut self) -> Vec<u8> {
        let used = (64 - self.left) as u32;
        // (there is always something held for a carry)
        self.release((self.low >> used) as u32);
        let mut n = used - 8;
        let mut v = (self.low >> 8 & ((1 << n) - 1)) << 1 | 1;
        n += 1;
        while n % 8 != 0 {
            v <<= 1;
            n += 1;
        }
        while n > 0 {
            n -= 8;
            self.out.push((v >> n) as u8);
        }
        self.out
    }
}

impl Coder for Writer {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: bool) {
        // (without a branch on the bin, which nobody can predict)
        let s = self.ctx[ctx] as usize & 127;
        let lps = RANGE_LPS[s >> 1][(self.range >> 6 & 3) as usize] as u32;
        let is_lps = bin as u32 ^ (s as u32 & 1);
        let mask = 0u32.wrapping_sub(is_lps);
        let rest = self.range - lps;
        self.ctx[ctx] = NEXT[s * 2 + is_lps as usize];
        let range = lps & mask | rest & !mask;
        let n = range.leading_zeros() - 23;
        self.low = (self.low + (rest & mask) as u64) << n;
        self.range = range << n;
        self.left -= n as i32;
        self.room();
    }

    #[inline(always)]
    fn bypass(&mut self, n: u32, v: u32) {
        if n > 16 {
            self.bypass(n - 16, v >> 16);
            return self.bypass(16, v & 0xffff);
        }
        debug_assert!(v >> n == 0);
        self.low = (self.low << n) + self.range as u64 * v as u64;
        self.left -= n as i32;
        self.room();
    }

    fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low = (self.low + self.range as u64) << 7;
            self.range = 2 << 7;
            self.left -= 7;
        } else if self.range < 256 {
            self.low <<= 1;
            self.range <<= 1;
            self.left -= 1;
        }
        self.room();
    }
}

/// Adds up what bins cost, while the contexts develop as in the coder.
#[derive(Clone)]
pub struct Counter {
    pub ctx: Contexts,
    /// In units of 1 / [`BIT`].
    pub bits: u32,
    costs: &'static Costs,
}

impl Counter {
    pub fn new(ctx: &Contexts) -> Counter {
        Counter { ctx: *ctx, bits: 0, costs: costs() }
    }

    /// What a bin would cost.
    #[inline(always)]
    pub fn cost(&self, ctx: usize, bin: bool) -> u32 {
        self.costs[(self.ctx[ctx] as usize * 2 + bin as usize) & 255] >> 8
    }
}

impl Coder for Counter {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: bool) {
        let s = &mut self.ctx[ctx];
        let e = self.costs[(*s as usize * 2 + bin as usize) & 255];
        *s = e as u8;
        self.bits += e >> 8;
    }
    #[inline(always)]
    fn bypass(&mut self, n: u32, _v: u32) {
        self.bits += n * BIT;
    }
    fn terminate(&mut self, bin: bool) {
        self.bits += if bin { 7 * BIT } else { BIT / 64 };
    }
}
