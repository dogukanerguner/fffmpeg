//! The adaptive binary range coder (RFC 9043, 3.8.1).

use std::sync::OnceLock;

/// Default state transitions after a 1 (Figure 24).
#[rustfmt::skip]
pub const DEFAULT_ONE: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42,
    43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 56, 57,
    58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
    74, 75, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88,
    89, 90, 91, 92, 93, 94, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103,
    104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 114, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 133,
    134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149,
    150, 151, 152, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164,
    165, 166, 167, 168, 169, 170, 171, 171, 172, 173, 174, 175, 176, 177, 178, 179,
    180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 190, 191, 192, 194, 194,
    195, 196, 197, 198, 199, 200, 201, 202, 202, 204, 205, 206, 207, 208, 209, 209,
    210, 211, 212, 213, 215, 215, 216, 217, 218, 219, 220, 220, 222, 223, 224, 225,
    226, 227, 227, 229, 229, 230, 231, 232, 234, 234, 235, 236, 237, 238, 239, 240,
    241, 242, 243, 244, 245, 246, 247, 248, 248, 0, 0, 0, 0, 0, 0, 0,
];

/// The alternative transitions (Figure 25), the ones encoders send with `coder_type` 2.
#[rustfmt::skip]
pub const CUSTOM_ONE: [u8; 256] = [
    0, 10, 10, 10, 10, 16, 16, 16, 28, 16, 16, 29, 42, 49, 20, 49,
    59, 25, 26, 26, 27, 31, 33, 33, 33, 34, 34, 37, 67, 38, 39, 39,
    40, 40, 41, 79, 43, 44, 45, 45, 48, 48, 64, 50, 51, 52, 88, 52,
    53, 74, 55, 57, 58, 58, 74, 60, 101, 61, 62, 84, 66, 66, 68, 69,
    87, 82, 71, 97, 73, 73, 82, 75, 111, 77, 94, 78, 87, 81, 83, 97,
    85, 83, 94, 86, 99, 89, 90, 99, 111, 92, 93, 134, 95, 98, 105, 98,
    105, 110, 102, 108, 102, 118, 103, 106, 106, 113, 109, 112, 114, 112, 116, 125,
    115, 116, 117, 117, 126, 119, 125, 121, 121, 123, 145, 124, 126, 131, 127, 129,
    165, 130, 132, 138, 133, 135, 145, 136, 137, 139, 146, 141, 143, 142, 144, 148,
    147, 155, 151, 149, 151, 150, 152, 157, 153, 154, 156, 168, 158, 162, 161, 160,
    172, 163, 169, 164, 166, 184, 167, 170, 177, 174, 171, 173, 182, 176, 180, 178,
    175, 189, 179, 181, 186, 183, 192, 185, 200, 187, 191, 188, 190, 197, 193, 196,
    197, 194, 195, 196, 198, 202, 199, 201, 210, 203, 207, 204, 205, 206, 208, 214,
    209, 211, 221, 212, 213, 215, 224, 216, 217, 218, 219, 220, 222, 228, 223, 225,
    226, 224, 227, 229, 240, 230, 231, 232, 233, 234, 235, 236, 238, 239, 237, 242,
    241, 243, 242, 244, 245, 246, 247, 248, 249, 250, 251, 252, 252, 253, 254, 255,
];

/// Number of adaptive states behind one context.
pub const CONTEXT_SIZE: usize = 32;
/// The states of one context.
pub type Context = [u8; CONTEXT_SIZE];
pub const FRESH: Context = [128; CONTEXT_SIZE];

/// The coming state for each (state, bit), and for the encoder the [`Step`] in the bits
/// above it.
#[derive(Clone)]
pub struct Transitions([[u32; 2]; 256]);

/// A binary decision: `state << 8 | bit`. The state is the probability of a 1 in 256ths,
/// so 0 in all is a decision that leaves the coder as it is.
pub type Step = u16;

impl Transitions {
    pub fn new(one: &[u8; 256]) -> Transitions {
        let mut t = [[0; 2]; 256];
        for i in 1..256 {
            // No valid table leads to state 0; a broken one must not stall the coder.
            let zero = one[256 - i].wrapping_neg().max(1);
            let step = (i as u32) << 16;
            t[i] = [step | zero as u32, step | 1 << 8 | one[i].max(1) as u32];
        }
        t[0] = t[1];
        Transitions(t)
    }

    /// Does a 1 leave this state as it is? Then so do all that follow. The custom table has
    /// such states at 242 and from 252 on, the default one at 248.
    #[inline(always)]
    pub fn settled(&self, state: u8) -> bool {
        self.0[state as usize][1] as u8 == state
    }

    /// Code a bit: moves the state on and returns the decision.
    #[inline(always)]
    fn step(&self, state: &mut u8, bit: bool) -> Step {
        let t = self.0[*state as usize][bit as usize];
        *state = t as u8;
        (t >> 8) as Step
    }
}

/// Put the decisions that make up an integer (3.8.1.2) into `out`; returns their number.
#[inline(always)]
pub fn symbol_steps(t: &Transitions, c: &mut Context, v: i32, out: &mut [Step; MAX_STEPS]) -> usize {
    let a = v.unsigned_abs() as usize;
    if a < 4 {
        return small_steps(t, c, a, v < 0, out);
    }
    // Straight code for each usual size: a single jump to predict.
    match 32 - a.leading_zeros() as i32 + 32 {
        3 => steps::<3>(t, c, v, out),
        4 => steps::<4>(t, c, v, out),
        5 => steps::<5>(t, c, v, out),
        6 => steps::<6>(t, c, v, out),
        7 => steps::<7>(t, c, v, out),
        _ => steps::<LARGE>(t, c, v, out),
    }
}

/// [`symbol_steps`] for 0, which is a single decision.
#[inline(always)]
pub fn zero_step(t: &Transitions, c: &mut Context) -> Step {
    t.step(&mut c[0], true)
}

/// [`symbol_steps`] for `0 <= a < 4` without any jump, because most values are like that
/// and nobody can tell which comes next: the five decisions that can occur are all
/// worked out, but those that do not leave no trace.
#[inline(always)]
fn small_steps(t: &Transitions, c: &mut Context, a: usize, negative: bool, out: &mut [Step; MAX_STEPS]) -> usize {
    let mut put = |i: usize, bit: bool, real: bool| {
        let step = t.0[c[i] as usize][bit as usize];
        c[i] = if real { step as u8 } else { c[i] };
        (step >> 8) as Step
    };
    let (any, two) = (a > 0, a > 1);
    out[0] = put(0, !any, true);
    out[1] = put(1, two, any);
    let more = put(2, false, two);
    out[3] = put(22, a & 1 != 0, two);
    let sign = put(11 + two as usize, negative, any);
    // the sign comes third or fifth
    out[2] = if two { more } else { sign };
    out[4] = sign;
    1 + 2 * (any as usize + two as usize)
}

const LARGE: usize = 99;

/// [`symbol_steps`] for a magnitude of `BITS` bits.
#[inline(always)]
fn steps<const BITS: usize>(t: &Transitions, c: &mut Context, v: i32, out: &mut [Step; MAX_STEPS]) -> usize {
    let mut n = 0;
    let mut put = |state: &mut u8, bit: bool| {
        out[n % MAX_STEPS] = t.step(state, bit);
        n += 1;
    };
    put(&mut c[0], BITS == 0);
    if BITS > 0 {
        let a = v.unsigned_abs();
        let e = if BITS == LARGE { a.ilog2() as usize } else { BITS - 1 };
        for i in 0..e {
            put(&mut c[1 + i.min(9)], true);
        }
        put(&mut c[1 + e.min(9)], false);
        for i in (0..e).rev() {
            put(&mut c[22 + i.min(9)], a >> i & 1 != 0);
        }
        put(&mut c[11 + e.min(10)], v < 0);
    }
    n
}

/// A 17-bit number takes 36 decisions.
pub const MAX_STEPS: usize = 64;

/// Writes binary decisions. The low end of the interval lives in the lower
/// `16 + pending` bits of `low`; a carry can show up in the bit above them.
pub struct RangeEncoder {
    pub(crate) low: u64,
    pub(crate) range: u32,
    pub(crate) pending: u32,
    out: Vec<u8>,
}

impl RangeEncoder {
    pub fn new(out: Vec<u8>) -> RangeEncoder {
        RangeEncoder { low: 0, range: 0xff00, pending: 0, out }
    }

    pub fn put(&mut self, t: &Transitions, state: &mut u8, bit: bool) {
        let step = t.step(state, bit);
        RangeEncoder::run([self], [&[step]]);
    }

    /// Carry out the decisions of `K` independent streams side by side, as many as there
    /// are for all of them. Each decision has to wait for the range
    /// the one before it leaves, so several streams at once keep the processor busy.
    pub fn run<const K: usize>(streams: [&mut RangeEncoder; K], steps: [&[Step]; K]) {
        let n = steps.iter().map(|s| s.len()).min().unwrap_or(0);
        let steps = steps.map(|s| &s[..n]);
        let mut low = [0; K];
        let mut range = [0; K];
        let mut pending = [0; K];
        for k in 0..K {
            (low[k], range[k], pending[k]) = (streams[k].low, streams[k].range, streams[k].pending);
        }
        #[allow(clippy::needless_range_loop)] // over the second index of `steps`
        for i in 0..n {
            for k in 0..K {
                let step = steps[k][i] as u32;
                let one = (range[k] * (step >> 8)) >> 8;
                let zero = range[k] - one;
                let (new, below) = if step & 1 != 0 { (one, zero) } else { (zero, 0) };
                let shift = ((new < 256) as u32) << 3;
                range[k] = new << shift;
                low[k] = (low[k] + below as u64) << shift;
                pending[k] += shift;
                if pending[k] >= 40 {
                    (low[k], pending[k]) = streams[k].spill(low[k], pending[k]);
                }
            }
        }
        for k in 0..K {
            (streams[k].low, streams[k].range, streams[k].pending) = (low[k], range[k], pending[k]);
        }
    }

    /// Move four bytes out; `pending` must be 32 to 47.
    fn spill(&mut self, low: u64, pending: u32) -> (u64, u32) {
        self.emit(low >> (pending - 16));
        (low & ((1 << (pending - 16)) - 1), pending - 32)
    }

    /// Append four bytes with a carry above them.
    #[inline(always)]
    pub(crate) fn emit(&mut self, head: u64) {
        if head >> 32 != 0 {
            self.carry();
        }
        self.out.extend_from_slice(&(head as u32).to_be_bytes());
    }

    #[cold]
    fn carry(&mut self) {
        for b in self.out.iter_mut().rev() {
            *b = b.wrapping_add(1);
            if *b != 0 {
                break;
            }
        }
    }

    /// Write an integer (3.8.1.2).
    pub fn put_symbol(&mut self, t: &Transitions, c: &mut Context, v: i32, signed: bool) {
        let mut steps = [0; MAX_STEPS];
        let keep = *c;
        let n = symbol_steps(t, c, v, &mut steps);
        let n = if signed || v == 0 {
            n
        } else {
            // without the sign, which comes last
            c[11..22].copy_from_slice(&keep[11..22]);
            n - 1
        };
        RangeEncoder::run([self], [&steps[..n]]);
    }

    pub fn put_unsigned(&mut self, t: &Transitions, c: &mut Context, v: u32) {
        self.put_symbol(t, c, v as i32, false);
    }

    /// Can the stream end without a sentinel?
    pub fn is_wide(&self) -> bool {
        self.range >= 511
    }

    /// End, normally with the sentinel symbol: whatever byte follows, a decoder reads everything
    /// right and has then consumed exactly one byte more than was written. Old versions do without.
    pub fn finish(mut self, sentinel: Option<&Transitions>) -> Vec<u8> {
        if let Some(t) = sentinel {
            self.put(t, &mut 129, false);
        }
        // The smallest multiple of 256 in the interval; its low byte is the one that may
        // be anything (the interval is at least 511 wide, or was before the sentinel).
        self.low += 255;
        let bits = 16 + self.pending;
        if self.low >> bits != 0 {
            self.carry();
        }
        for i in (1..bits / 8).rev() {
            self.out.push((self.low >> (8 * i)) as u8);
        }
        self.out
    }
}

/// Decisions that [`RangeDecoder::skip_ones`] takes in one go.
pub const FAST: usize = 32;

/// The range after [`FAST`] ones in the same state, for each range before them.
pub struct Ones([u16; 1 << 16]);

/// The lowest state with such a table. The range must not be scaled twice on the way, and
/// if it is scaled, the result must be greater than the start.
const SETTLED: u8 = 240;

impl Ones {
    /// The table for a settled state, if it can have one.
    pub fn of(state: u8) -> Option<&'static Ones> {
        static TABLES: [OnceLock<Box<Ones>>; 256 - SETTLED as usize] =
            [const { OnceLock::new() }; 256 - SETTLED as usize];
        let table = TABLES.get(state.checked_sub(SETTLED)? as usize)?;
        Some(table.get_or_init(|| {
            let mut ones = Box::new(Ones([0; 1 << 16]));
            for (start, end) in ones.0.iter_mut().enumerate().skip(256) {
                let mut range = start as u32;
                for _ in 0..FAST {
                    range = (range * state as u32) >> 8;
                    range <<= ((range < 256) as u32) << 3;
                }
                *end = range as u16;
            }
            ones
        }))
    }
}

/// Reads what [`RangeEncoder`] writes; bytes behind the end read as 0.
#[derive(Clone, Copy)]
pub struct RangeDecoder<'a> {
    /// The code value relative to the interval, with `ahead` bits not yet due. There are
    /// always at least 8 of them, enough for the next decision.
    low: u64,
    range: u32,
    ahead: u32,
    data: &'a [u8],
    /// Bytes loaded into `low`.
    pos: usize,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> RangeDecoder<'a> {
        let mut r = RangeDecoder { low: 0, range: 0xff00, ahead: 0, data, pos: 0 };
        r.low = (r.byte() << 8 | r.byte()).min(0xff00);
        r.refill();
        r
    }

    fn byte(&mut self) -> u64 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b as u64
    }

    #[inline(always)]
    fn refill(&mut self) {
        // `low` is below `range << ahead`, at most 24 bits here.
        let next = match self.data.get(self.pos..).and_then(|d| d.first_chunk::<4>()) {
            Some(b) => u32::from_be_bytes(*b),
            None => self.tail(),
        };
        self.low = self.low << 32 | next as u64;
        self.ahead += 32;
        self.pos += 4;
    }

    #[cold]
    fn tail(&self) -> u32 {
        (0..4).fold(0, |v, i| v << 8 | self.data.get(self.pos + i).copied().unwrap_or(0) as u32)
    }

    /// Scale a range that has become too small. That happens once in 8 bits of the stream,
    /// too seldom to make all decisions wait for it.
    #[inline(always)]
    fn scale(&mut self) {
        if self.range < 256 {
            std::hint::cold_path();
            self.range <<= 8;
            self.ahead -= 8;
            if self.ahead < 8 {
                self.refill();
            }
        }
    }

    #[inline(always)]
    pub fn get(&mut self, t: &Transitions, state: &mut u8) -> bool {
        let s = *state as usize;
        let one = (self.range * s as u32) >> 8;
        let zero = self.range - one;
        let split = (zero as u64) << self.ahead;
        let bit = self.low >= split;
        self.low = std::hint::select_unpredictable(bit, self.low.wrapping_sub(split), self.low);
        self.range = std::hint::select_unpredictable(bit, one, zero);
        *state = t.0[s][bit as usize] as u8;
        self.scale();
        bit
    }

    /// [`RangeDecoder::get`] for bits that decide what happens next: with jumps, because
    /// there will be one anyway, and if it goes the right way nothing has to wait for the
    /// comparison.
    #[inline(always)]
    fn branch(&mut self, t: &Transitions, state: &mut u8) -> bool {
        let next = t.0[*state as usize];
        let one = (self.range * *state as u32) >> 8;
        let zero = self.range - one;
        let split = (zero as u64) << self.ahead;
        let bit = self.low >= split;
        if bit {
            self.low -= split;
            self.range = one;
            *state = next[1] as u8;
        } else {
            std::hint::cold_path();
            self.range = zero;
            *state = next[0] as u8;
        }
        self.scale();
        bit
    }

    /// Read [`FAST`] decisions at once if all are 1 and the state, a settled one, is that
    /// of the table. If not, nothing happens.
    ///
    /// A 1 leaves the upper end of the interval where it is, so what matters is only whether
    /// the code value still lies in the interval after the last one.
    #[inline(always)]
    pub fn skip_ones(&mut self, ones: &Ones) -> bool {
        let range = ones.0[self.range as usize & 0xffff] as u32;
        // wider than before: then it was scaled, once
        let ahead = self.ahead - (((range > self.range) as u32) << 3);
        let below_end = ((self.range as u64) << self.ahead) - self.low;
        let width = (range as u64) << ahead;
        let fits = below_end <= width;
        if fits {
            (self.low, self.range, self.ahead) = (width - below_end, range, ahead);
            if ahead < 8 {
                self.refill();
            }
        }
        fits
    }

    #[inline(always)]
    pub fn get_symbol(&mut self, t: &Transitions, c: &mut Context, signed: bool) -> i32 {
        if self.branch(t, &mut c[0]) {
            return 0;
        }
        let mut e = 0usize;
        while self.branch(t, &mut c[1 + e.min(9)]) {
            e += 1;
            if e > 30 {
                return 0; // broken data
            }
        }
        let mut a = 1i32;
        for i in (0..e).rev() {
            a = a * 2 + self.get(t, &mut c[22 + i.min(9)]) as i32;
        }
        let minus = -((signed && self.get(t, &mut c[11 + e.min(10)])) as i32);
        (a ^ minus) - minus
    }

    pub fn get_unsigned(&mut self, t: &Transitions, c: &mut Context) -> u32 {
        self.get_symbol(t, c, false) as u32
    }

    /// Bytes consumed so far.
    pub fn consumed(&self) -> usize {
        self.pos - (self.ahead / 8) as usize
    }

    /// Skip the sentinel; returns the length of the range coded part.
    pub fn finish(mut self, sentinel: Option<&Transitions>) -> usize {
        if let Some(t) = sentinel {
            self.get(t, &mut 129);
        }
        self.consumed() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbols_survive_with_any_byte_behind_them() {
        let t = Transitions::new(&CUSTOM_ONE);
        let mut rng = 1u32;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng >> 8
        };
        for round in 0..300 {
            let values: Vec<i32> = (0..next() % 400).map(|_| (next() as i32 - (1 << 23)) >> (next() % 24)).collect();
            let mut e = RangeEncoder::new(Vec::new());
            let mut c = [FRESH; 4];
            for (i, &v) in values.iter().enumerate() {
                e.put_symbol(&t, &mut c[i % 4], v, true);
            }
            let bytes = e.finish(Some(&t));
            for tail in [0, 1, 127, 255] {
                let mut b = bytes.clone();
                b.extend([tail; 7]);
                let mut d = RangeDecoder::new(&b);
                let mut c = [FRESH; 4];
                for (i, &v) in values.iter().enumerate() {
                    assert_eq!(d.get_symbol(&t, &mut c[i % 4], true), v, "round {round}");
                }
                assert_eq!(d.finish(Some(&t)), bytes.len(), "round {round}");
            }
        }
    }

    /// Decisions taken in blocks leave the decoder where it is after taking them one by one.
    #[test]
    fn ones_in_blocks() {
        for one in [&DEFAULT_ONE, &CUSTOM_ONE] {
            let t = Transitions::new(one);
            for settled in (SETTLED..=255).filter(|&s| t.settled(s)) {
                let ones = Ones::of(settled).unwrap();
                let (mut done, mut refused) = (0, 0);
                let mut e = RangeEncoder::new(Vec::new());
                let bits: Vec<bool> = (0..20000u32).map(|i| i.wrapping_mul(0x9E37_79B9) >> 23 != 7).collect();
                bits.iter().for_each(|&b| e.put(&t, &mut { settled }, b));
                let bytes = e.finish(Some(&t));
                let mut d = RangeDecoder::new(&bytes);
                let mut i = 0;
                while i + FAST <= bits.len() {
                    let all = bits[i..][..FAST].iter().all(|&b| b);
                    let mut slow = d;
                    assert_eq!(d.skip_ones(ones), all);
                    if all {
                        (0..FAST).for_each(|_| assert!(slow.get(&t, &mut { settled })));
                        assert_eq!((d.range, d.low >> d.ahead), (slow.range, slow.low >> slow.ahead));
                        assert_eq!(d.consumed(), slow.consumed());
                        (i, done) = (i + FAST, done + 1);
                    } else {
                        assert_eq!(d.get(&t, &mut { settled }), bits[i]);
                        (i, refused) = (i + 1, refused + 1);
                    }
                }
                assert!(done > 100 && refused > 100);
            }
        }
        assert!(Ones::of(239).is_none() && Ones::of(255).is_some());
    }
}
