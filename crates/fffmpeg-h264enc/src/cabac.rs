//! CABAC arithmetic encoder (ITU-T H.264 clause 9.3.4) and a bit-cost estimator that
//! follows the same interface.
use fffmpeg_h264::cabac_tables::{CABAC_INIT, RANGE_LPS};
use std::sync::OnceLock;

/// Room for the context variables of frame-coded streams, rounded up so that a masked index
/// needs no check: 460 of 4:2:0, then those that only 4:4:4 has, see [`FULL_CTX`].
pub const NUM_CTX: usize = 1024;
/// The context variables of streams that are not 4:4:4 are below this.
pub const FEW_CTX: usize = 512;

/// Where the residual contexts of a 4:4:4 stream's Cb and Cr planes are here, relative to
/// [`FULL_CTX`] and `PLANE_CTX` more: they are those of the four kinds of luma blocks once more
/// (Intra16x16 DC and AC, 4x4, 8x8), and start out the same. By kind the first luma context,
/// the number of contexts and the place, for `coded_block_flag`, the significance map, its last
/// position and the levels.
pub(crate) const PLANE_CTX: usize = 168;
pub(crate) const FULL_CTX: usize = 460;
pub(crate) const FULL_MAP: [[(usize, usize, usize); 4]; 4] = [
    [(85, 4, 0), (89, 4, 4), (93, 4, 8), (93, 4, 12)],
    [(105, 15, 16), (120, 14, 31), (134, 15, 45), (402, 15, 60)],
    [(166, 15, 75), (181, 14, 90), (195, 15, 104), (417, 9, 119)],
    [(227, 10, 128), (237, 10, 138), (247, 10, 148), (426, 10, 158)],
];
/// `coded_block_flag` of the 8x8 luma blocks of 4:4:4 streams.
pub(crate) const LUMA8_CBF: usize = FULL_CTX + 2 * PLANE_CTX;

/// `transIdxLps` (Table 9-45).
const LPS_NEXT: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37,
    38, 38, 63,
];

/// State transition `[is_lps][state]`, state = `pStateIdx << 1 | valMPS`.
const fn build_trans() -> [[u8; 128]; 2] {
    let mut t = [[0u8; 128]; 2];
    let mut s = 0;
    while s < 128 {
        let p = s >> 1;
        let mps = s & 1;
        let np = if p < 62 { p + 1 } else { p };
        t[0][s] = ((np << 1) | mps) as u8;
        let nmps = if p == 0 { mps ^ 1 } else { mps };
        t[1][s] = (LPS_NEXT[p] << 1) | nmps as u8;
        s += 1;
    }
    t
}

const fn build_trans2() -> [u8; 256] {
    let t = build_trans();
    let mut r = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        r[i] = t[i & 1][i >> 1];
        i += 1;
    }
    r
}

/// The same, as `[state * 2 + is_lps]`.
static TRANS2: [u8; 256] = build_trans2();

/// By `state * 2 + bin`: the state after coding the bin in the low 8 bits, and above
/// them the cost of coding it in 1/256 bit.
pub(crate) fn cost_table() -> &'static [u32; 256] {
    static T: OnceLock<[u32; 256]> = OnceLock::new();
    T.get_or_init(|| {
        let alpha = crate::fmath::pow(0.01875 / 0.5, 1.0 / 63.0);
        std::array::from_fn(|i| {
            let (state, bin) = (i >> 1, i & 1);
            let p = 0.5 * crate::fmath::pow(alpha, (state >> 1) as f64);
            let lps = bin != state & 1;
            let cost = if lps {
                (-crate::fmath::log2(p) * 256.0).round()
            } else {
                (-crate::fmath::log2(1.0 - p) * 256.0).round().max(1.0)
            };
            ((cost as u32) << 8) | TRANS2[state * 2 + lps as usize] as u32
        })
    })
}

/// Cost in 1/256 bit of coding a 0 and a 1 with every context.
pub type BinCosts = [[u32; 2]; NUM_CTX];

/// The costs of single bins in the given states.
pub fn bin_costs(states: &States) -> BinCosts {
    let t = cost_table();
    states.map(|s| [0, 1].map(|bin| t[s as usize % 128 * 2 + bin] >> 8))
}

/// The context variables of a slice: `pStateIdx << 1 | valMPS` each.
pub type States = [u8; NUM_CTX];

/// Initialise the context variables. `variant`: 0 for I slices, `1 + cabac_init_idc` otherwise.
pub fn init_states(states: &mut States, variant: usize, slice_qp: i32) {
    let qp = slice_qp.clamp(0, 51);
    for (st, mn) in states.iter_mut().zip(CABAC_INIT[variant.min(3)].iter()) {
        let pre = (((mn[0] as i32 * qp) >> 4) + mn[1] as i32).clamp(1, 126);
        *st = if pre <= 63 { (63 - pre) << 1 } else { ((pre - 64) << 1) | 1 } as u8;
    }
    for (from, n, to) in FULL_MAP.into_iter().flatten() {
        for plane in 0..2 {
            states.copy_within(from..from + n, FULL_CTX + plane * PLANE_CTX + to);
        }
    }
    states.copy_within(93..97, LUMA8_CBF);
}

/// Where bins go: the arithmetic coder or the bit counter.
pub trait BinSink {
    fn bin(&mut self, ctx: usize, bin: u32);
    fn bypass(&mut self, bin: u32);
    fn terminate(&mut self, bin: u32);
    /// `n` bypass bins, most significant first.
    #[inline(always)]
    fn bypass_bits(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            self.bypass((v >> i) & 1);
        }
    }
    /// Exp-Golomb code of order `k` in bypass bins.
    #[inline(always)]
    fn bypass_eg(&mut self, mut v: u32, mut k: u32) {
        while v >= (1 << k) {
            self.bypass(1);
            v -= 1 << k;
            k += 1;
        }
        self.bypass(0);
        self.bypass_bits(k, v);
    }
}

/// The arithmetic encoder.
///
/// `low` collects the code value in 64 bits: its lowest `64 - bits_left` bits are in
/// use (plus a carry above them), and whenever more than 44 are, the top 32 leave as
/// one word. A word of all ones is only counted (a later carry would turn it into
/// zeros); any other word is held back until the next one shows whether a carry
/// still comes its way.
pub struct CabacEncoder {
    low: u64,
    range: u32,
    bits_left: i32,
    /// The word that is held back.
    held: u32,
    /// The held word plus the all-ones words after it (0: nothing is held yet).
    num_held: u32,
    pub out: Vec<u8>,
    pub states: States,
}

/// `bits_left` of an empty coder: nine bits of `low` are in use.
const BITS_START: i32 = 55;
/// A word is written when `bits_left` falls below this: 45 bits or more are in use.
const BITS_WRITE: i32 = 20;

impl CabacEncoder {
    pub fn new() -> CabacEncoder {
        CabacEncoder {
            low: 0,
            range: 510,
            bits_left: BITS_START,
            held: 0xffff_ffff,
            num_held: 0,
            out: Vec::new(),
            states: [0; NUM_CTX],
        }
    }

    /// Start a slice: the bytes are appended to `out` (which must be byte aligned data).
    pub fn start(&mut self, out: Vec<u8>, variant: usize, slice_qp: i32) {
        self.low = 0;
        self.range = 510;
        self.bits_left = BITS_START;
        self.held = 0xffff_ffff;
        self.num_held = 0;
        self.out = out;
        init_states(&mut self.states, variant, slice_qp);
    }

    #[inline(always)]
    fn test_write(&mut self) {
        if self.bits_left < BITS_WRITE {
            self.write_out();
        }
    }

    #[inline(never)]
    fn write_out(&mut self) {
        // The top 32 bits in use, and the carry above them.
        let lead = self.low >> (32 - self.bits_left);
        self.bits_left += 32;
        self.low &= u64::MAX >> self.bits_left;
        if lead == 0xffff_ffff {
            self.num_held += 1;
        } else if self.num_held > 0 {
            let carry = (lead >> 32) as u32;
            self.out.extend_from_slice(&self.held.wrapping_add(carry).to_be_bytes());
            self.held = lead as u32;
            let fill = 0xffff_ffffu32.wrapping_add(carry).to_be_bytes();
            while self.num_held > 1 {
                self.out.extend_from_slice(&fill);
                self.num_held -= 1;
            }
        } else {
            self.num_held = 1;
            self.held = lead as u32;
        }
    }

    /// Finish the slice after the terminating bin: flush the coder and append the
    /// RBSP stop bit. Returns the byte buffer.
    pub fn finish(&mut self) -> Vec<u8> {
        let used = 64 - self.bits_left;
        if (self.low >> used) != 0 {
            // A last carry (there is always a held word for it to go to).
            self.out.extend_from_slice(&self.held.wrapping_add(1).to_be_bytes());
            while self.num_held > 1 {
                self.out.extend_from_slice(&[0; 4]);
                self.num_held -= 1;
            }
            self.low -= 1 << used;
        } else {
            if self.num_held > 0 {
                self.out.extend_from_slice(&self.held.to_be_bytes());
            }
            while self.num_held > 1 {
                self.out.extend_from_slice(&[0xff; 4]);
                self.num_held -= 1;
            }
        }
        // The remaining bits of `low` above its lowest eight, then the stop bit, then
        // zero padding.
        let n = (used - 8) as u32;
        let mut v = (self.low >> 8) & ((1u64 << n) - 1);
        v = (v << 1) | 1;
        let mut n = n + 1;
        while !n.is_multiple_of(8) {
            v <<= 1;
            n += 1;
        }
        while n > 0 {
            n -= 8;
            self.out.push((v >> n) as u8);
        }
        std::mem::take(&mut self.out)
    }

    /// Bytes produced so far (approximate: excludes what is still inside the coder).
    pub fn len(&self) -> usize {
        self.out.len() + 4 * self.num_held as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for CabacEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl BinSink for CabacEncoder {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: u32) {
        // Without a branch on the value of the bin: which way it goes is the very
        // thing the coder cannot predict, and neither can the processor.
        debug_assert!(ctx < NUM_CTX);
        let ctx = ctx % NUM_CTX;
        let s = self.states[ctx] as usize & 127;
        let lps = RANGE_LPS[s >> 1][((self.range >> 6) & 3) as usize] as u32;
        let is_lps = bin ^ (s as u32 & 1);
        let mask = 0u32.wrapping_sub(is_lps);
        let mps_range = self.range - lps;
        self.states[ctx] = TRANS2[s * 2 + is_lps as usize];
        let range = (lps & mask) | (mps_range & !mask);
        // The range has nine bits: this many leading ones are missing.
        let nb = range.leading_zeros() - 23;
        self.low = (self.low + (mps_range & mask) as u64) << nb;
        self.range = range << nb;
        self.bits_left -= nb as i32;
        self.test_write();
    }

    #[inline(always)]
    fn bypass(&mut self, bin: u32) {
        self.low = (self.low << 1) + (self.range & 0u32.wrapping_sub(bin & 1)) as u64;
        self.bits_left -= 1;
        self.test_write();
    }

    #[inline(always)]
    fn terminate(&mut self, bin: u32) {
        self.range -= 2;
        if bin != 0 {
            self.low += self.range as u64;
            self.low <<= 7;
            self.range = 2 << 7;
            self.bits_left -= 7;
        } else if self.range < 256 {
            self.low <<= 1;
            self.range <<= 1;
            self.bits_left -= 1;
        } else {
            return;
        }
        self.test_write();
    }
}

/// Counts the cost of bins in 1/256 bit while tracking the context states.
pub struct CabacCost<'a> {
    pub states: &'a mut States,
    pub bits: u32,
    table: &'static [u32; 256],
}

impl<'a> CabacCost<'a> {
    /// `states` develop from what they are.
    pub fn new(states: &'a mut States) -> CabacCost<'a> {
        CabacCost { states, bits: 0, table: cost_table() }
    }
}

/// The context states as they develop, and what the bins cost in them.
#[derive(Clone)]
pub struct Live {
    pub states: States,
    pub costs: BinCosts,
}

impl Live {
    pub fn new(states: &States) -> Live {
        Live { states: *states, costs: bin_costs(states) }
    }
}

impl BinSink for Live {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: u32) {
        let (ctx, t) = (ctx % NUM_CTX, cost_table());
        let s = t[(self.states[ctx] as usize * 2 + bin as usize) & 255] as u8;
        self.states[ctx] = s;
        self.costs[ctx] = [0, 1].map(|bin| t[(s as usize * 2 + bin) & 255] >> 8);
    }
    fn bypass(&mut self, _bin: u32) {}
    fn terminate(&mut self, _bin: u32) {}
}

/// Adds up what the bins cost in states that stay as they are.
pub struct StaticCost<'a> {
    pub costs: &'a BinCosts,
    pub bits: u32,
}

impl BinSink for StaticCost<'_> {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: u32) {
        self.bits += self.costs[ctx % NUM_CTX][bin as usize & 1];
    }
    #[inline(always)]
    fn bypass(&mut self, _bin: u32) {
        self.bits += 256;
    }
    fn terminate(&mut self, _bin: u32) {}
}

impl BinSink for CabacCost<'_> {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: u32) {
        let s = &mut self.states[ctx % NUM_CTX];
        let e = self.table[(*s as usize * 2 + bin as usize) & 255];
        *s = e as u8;
        self.bits += e >> 8;
    }
    #[inline(always)]
    fn bypass(&mut self, _bin: u32) {
        self.bits += 256;
    }
    #[inline(always)]
    fn terminate(&mut self, bin: u32) {
        self.bits += if bin != 0 { 7 * 256 } else { 4 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_h264::cabac as dec;

    fn rng(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    /// Random bins over random contexts, bypass bins and terminate bins must come back
    /// unchanged from the decoder's engine.
    #[test]
    fn roundtrip_through_the_decoder() {
        for (seed0, variant, qp) in [(1u64, 0usize, 26), (2, 1, 10), (3, 2, 40), (4, 3, 51), (5, 0, 0)] {
            let mut seed = seed0;
            let mut enc = CabacEncoder::new();
            enc.start(Vec::new(), variant, qp);
            let n = 20000;
            let mut plan = Vec::with_capacity(n);
            for i in 0..n {
                let kind = rng(&mut seed) % 16;
                let ctx = (rng(&mut seed) % 460) as usize;
                // Skewed bins so that contexts adapt to both extremes.
                let skew = ctx % 7;
                let bin = (rng(&mut seed) % 8 <= skew as u32) as u32;
                let kind = if i > 100 && i < 400 { 0 } else { kind };
                plan.push((kind, ctx, bin));
                match kind {
                    0..=10 => enc.bin(ctx, bin),
                    11..=14 => enc.bypass(bin),
                    _ => enc.terminate(0),
                }
            }
            enc.terminate(1);
            let mut bytes = enc.finish();
            // The last byte holds the stop bit.
            assert_ne!(*bytes.last().unwrap(), 0);
            bytes.extend_from_slice(&[0; 16]);
            let mut st = [0u64; dec::NUM_CTX];
            dec::init_states(&mut st, variant, qp, false);
            let mut d = dec::Cabac::empty();
            // SAFETY: `bytes` outlives `d` and has 16 bytes of padding.
            unsafe { d.init(bytes.as_ptr(), bytes.len() - 16) };
            for (i, &(kind, ctx, bin)) in plan.iter().enumerate() {
                let got = match kind {
                    0..=10 => d.decode_x::<false>(&mut st[dec::slot(ctx)]),
                    11..=14 => d.bypass(),
                    _ => {
                        assert_eq!(d.terminate(), 0, "terminate at {i}");
                        continue;
                    }
                };
                assert_eq!(got, bin, "bin {i} (kind {kind}, seed {seed0})");
            }
            assert_eq!(d.terminate(), 1);
        }
    }

    #[test]
    fn cost_estimate_tracks_the_real_size() {
        let mut seed = 99u64;
        let mut enc = CabacEncoder::new();
        enc.start(Vec::new(), 0, 30);
        let mut states = enc.states;
        let mut cost = CabacCost::new(&mut states);
        for _ in 0..50000 {
            let ctx = (rng(&mut seed) % 64) as usize;
            let bin = (rng(&mut seed) % 10 < (ctx % 10) as u32) as u32;
            enc.bin(ctx, bin);
            cost.bin(ctx, bin);
        }
        enc.terminate(1);
        let real = enc.finish().len() as f64 * 8.0;
        let est = cost.bits as f64 / 256.0;
        assert!((est / real - 1.0).abs() < 0.03, "estimated {est} bits, real {real}");
    }
}
