//! Golomb-Rice codes with adaptive parameters (RFC 9043, 3.8.2).

/// Bits of the partial run length for each run index.
#[rustfmt::skip]
pub const LOG2_RUN: [u8; 41] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
    8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
];

/// Longest prefix; one more zero announces an escape.
const LIMIT: u32 = 12;

/// Reduce to a signed number of `bits` bits.
#[inline(always)]
pub fn fold(v: i32, bits: u32) -> i32 {
    v << (32 - bits) >> (32 - bits)
}

/// Statistics of one context.
#[derive(Clone, Copy, Debug)]
pub struct VlcState {
    error_sum: i32,
    drift: i16,
    bias: i16,
    count: i16,
    /// What follows from the above for the next code. A decoder waits for these two, so they
    /// are worked out ahead of time: the smallest `k` with `count << k >= error_sum`, and
    /// all ones if the sign of the codes is flipped.
    k: u8,
    flip: i8,
}

pub const FRESH: VlcState = VlcState { error_sum: 4, drift: 0, bias: 0, count: 1, k: 2, flip: 0 };

impl VlcState {
    #[inline(always)]
    fn update(&mut self, v: i32) {
        let (mut drift, mut error_sum, mut count) =
            (self.drift as i32 + v, self.error_sum + v.abs(), self.count as i32);
        if count == 128 {
            count = 64;
            drift >>= 1;
            error_sum >>= 1;
        }
        count += 1;
        if drift <= -count {
            self.bias = (self.bias - 1).max(-128);
            drift = (drift + count).max(1 - count);
        } else if drift > 0 {
            self.bias = (self.bias + 1).min(127);
            drift = (drift - count).min(0);
        }
        (self.drift, self.error_sum, self.count) = (drift as i16, error_sum, count as i16);
        let k = count.leading_zeros().saturating_sub(error_sum.leading_zeros());
        self.k = (k + ((count << k) < error_sum) as u32) as u8;
        self.flip = ((2 * drift + count) >> 31) as i8;
    }
}

pub struct BitWriter {
    acc: u64,
    used: u32,
    out: Vec<u8>,
}

impl BitWriter {
    pub fn new(out: Vec<u8>) -> BitWriter {
        BitWriter { acc: 0, used: 0, out }
    }

    /// Append the low `n` (up to 32) bits of `v`; the others must be 0.
    #[inline(always)]
    pub fn put(&mut self, n: u32, v: u32) {
        self.acc = self.acc << n | v as u64;
        self.used += n;
        if self.used >= 32 {
            self.used -= 32;
            self.out.extend_from_slice(&((self.acc >> self.used) as u32).to_be_bytes());
        }
    }

    #[inline(always)]
    pub fn put_vlc(&mut self, s: &mut VlcState, v: i32, bits: u32) {
        let v = fold(v - s.bias as i32, bits);
        let k = s.k as u32;
        let code = v ^ s.flip as i32;
        let u = (code << 1 ^ code >> 31) as u32;
        let prefix = u >> k;
        if prefix < LIMIT {
            self.put(prefix + 1 + k, 1 << k | (u & ((1 << k) - 1)));
        } else {
            self.put(LIMIT + bits, u - (LIMIT - 1));
        }
        s.update(v);
    }

    /// Pad with zeros to a whole byte.
    pub fn finish(mut self) -> Vec<u8> {
        let pad = self.used.wrapping_neg() % 8;
        self.acc <<= pad;
        self.used += pad;
        while self.used > 0 {
            self.used -= 8;
            self.out.push((self.acc >> self.used) as u8);
        }
        self.out
    }
}

/// Reads bits; zeros follow the end of the data.
pub struct BitReader<'a> {
    /// Upcoming bits, first one on top.
    acc: u64,
    have: u32,
    data: &'a [u8],
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> BitReader<'a> {
        BitReader { acc: 0, have: 0, data }
    }

    /// Make at least 32 bits available.
    #[inline(always)]
    fn refill(&mut self) {
        if self.have < 32 {
            let next = match self.data.split_first_chunk::<4>() {
                Some((b, rest)) => {
                    self.data = rest;
                    u32::from_be_bytes(*b)
                }
                None => self.tail(),
            };
            self.acc |= (next as u64) << (32 - self.have);
            self.have += 32;
        }
    }

    #[cold]
    fn tail(&mut self) -> u32 {
        let v = (0..4).fold(0, |v, i| v << 8 | self.data.get(i).copied().unwrap_or(0) as u32);
        self.data = &[];
        v
    }

    #[inline(always)]
    fn skip(&mut self, n: u32) {
        self.acc <<= n;
        self.have -= n;
    }

    /// Read up to 32 bits.
    #[inline(always)]
    pub fn get(&mut self, n: u32) -> u32 {
        self.refill();
        let v = (self.acc >> 32) >> (32 - n);
        self.skip(n);
        v as u32
    }

    #[inline(always)]
    pub fn get_vlc(&mut self, s: &mut VlcState, bits: u32) -> i32 {
        // Codes have at most 12 + k bits, and k stays below 11 for 9-bit values.
        self.refill();
        let k = s.k as u32;
        let prefix = self.acc.leading_zeros();
        let u = if prefix < LIMIT {
            let v = (self.acc << prefix << 1 >> 32) as u32;
            self.skip(prefix + 1 + k);
            prefix << k | (v as u64 >> (32 - k)) as u32
        } else {
            self.skip(LIMIT);
            let v = (self.acc >> (64 - bits)) as u32;
            self.skip(bits);
            v + LIMIT - 1
        };
        let v = ((u >> 1) as i32 ^ -((u & 1) as i32)) ^ s.flip as i32;
        let value = fold(v + s.bias as i32, bits);
        s.update(v);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Table 3 of the RFC.
    #[test]
    fn examples() {
        for (k, bits, want) in
            [(0, "1", 0), (0, "001", 2), (2, "100", 0), (2, "110", 2), (2, "0101", 5), (0, "00000000000010000000", 139)]
        {
            let n = bits.len();
            let data = (u32::from_str_radix(bits, 2).unwrap() << (32 - n)).to_be_bytes();
            let mut s = VlcState { error_sum: 1 << k, k, ..FRESH };
            // unsigned 2n is the signed value n, 2n + 1 is -n - 1
            let signed = if want & 1 == 0 { want / 2 } else { -(want / 2) - 1 };
            assert_eq!(BitReader::new(&data).get_vlc(&mut s, 8), fold(signed, 8));
        }
    }

    #[test]
    fn worked_out_ahead() {
        let mut s = FRESH;
        for i in 0..20_000i32 {
            let k = (0..).find(|k| (s.count as i32) << k >= s.error_sum).unwrap();
            assert_eq!((s.k, s.flip < 0), (k, 2 * s.drift as i32 + (s.count as i32) < 0));
            s.update((i * 7919 % 511 - 250) >> (i / 1000 % 9));
        }
    }

    #[test]
    fn round_trip() {
        for bits in [8, 9] {
            let mut rng = 7u32;
            let values: Vec<i32> = (0..50_000)
                .map(|i| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    fold(rng as i32 >> (23 + i / 2000 % 9), bits)
                })
                .collect();
            let mut w = BitWriter::new(Vec::new());
            let mut s = FRESH;
            for &v in &values {
                w.put_vlc(&mut s, v, bits);
            }
            let bytes = w.finish();
            let mut r = BitReader::new(&bytes);
            let mut s = FRESH;
            for &v in &values {
                assert_eq!(r.get_vlc(&mut s, bits), v);
            }
        }
    }
}
