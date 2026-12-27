//! Codebooks (Vorbis I specification, section 3): canonical Huffman codes with an
//! optional vector per entry.
use crate::bits::Bits;
use fffmpeg_core::{Error, Result};

/// Codes up to this length are decoded with one table lookup.
const FAST_BITS: u32 = 10;
/// Bound for the numbers a codebook may expand to (streams use a few thousand).
const MAX_VALUES: usize = 1 << 22;

/// `floor(log2(x)) + 1`, 0 for 0.
pub fn ilog(x: u32) -> u32 {
    32 - x.leading_zeros()
}

pub struct Codebook {
    pub dims: usize,
    pub entries: usize,
    /// By the next [`Codebook::fast_bits`] bits: `entry << 8 | length`, 0 for longer codes.
    fast: Vec<u32>,
    fast_bits: u32,
    /// The longer codes in ascending order: the code with its first bit highest,
    /// left-aligned, and `entry << 8 | length`.
    long: Vec<(u32, u32)>,
    /// `dims` numbers per entry; empty for a book without vectors.
    pub values: Vec<f32>,
}

fn bad(what: &str) -> Error {
    Error::invalid(format!("vorbis: codebook: {what}"))
}

/// The packed floating point format of the setup header.
fn unpack_float(x: u32) -> f32 {
    let mantissa = (x & 0x1f_ffff) as f64;
    let exponent = ((x >> 21) & 0x3ff) as i32 - 788;
    let v = mantissa * 2f64.powi(exponent);
    (if x >> 31 != 0 { -v } else { v }) as f32
}

/// The largest `r` with `r ^ dims <= entries`.
fn lattice_side(entries: usize, dims: usize) -> usize {
    let fits = |r: usize| {
        let mut p = 1usize;
        for _ in 0..dims {
            p = match p.checked_mul(r) {
                Some(p) if p <= entries => p,
                _ => return false,
            };
        }
        true
    };
    let mut r = (entries as f64).powf(1.0 / dims as f64) as usize + 1;
    while r > 0 && !fits(r) {
        r -= 1;
    }
    r
}

/// Give every entry with a non-zero length its code: the lowest one that is free, in
/// the order of the entries. Codes are returned with the first bit highest,
/// left-aligned.
fn assign_codes(lengths: &[u8]) -> Result<Vec<u32>> {
    let mut codes = vec![0u32; lengths.len()];
    // For every length, the free subtree of that depth, if there is one (assigning the
    // lowest free code leaves at most one per depth).
    let mut free = [None::<u32>; 33];
    free[0] = Some(0);
    let mut used = 0usize;
    for (code, &len) in codes.iter_mut().zip(lengths) {
        let len = len as usize;
        if len == 0 {
            continue;
        }
        used += 1;
        let depth = (0..=len).rev().find(|&d| free[d].is_some()).ok_or_else(|| bad("too many codes"))?;
        let at = free[depth].take().unwrap();
        *code = at;
        // The rest of the subtree: one free subtree per depth on the way down.
        for d in depth + 1..=len {
            free[d] = Some(at | 1 << (32 - d));
        }
    }
    // A book with a single entry is the one case of an incomplete tree.
    if used > 1 && free.iter().any(|f| f.is_some()) {
        return Err(bad("incomplete code"));
    }
    Ok(codes)
}

impl Codebook {
    pub fn read(b: &mut Bits) -> Result<Codebook> {
        if b.get(24) != 0x564342 {
            return Err(bad("sync pattern not found"));
        }
        let dims = b.get(16) as usize;
        let entries = b.get(24) as usize;
        if dims == 0 || entries == 0 || entries > MAX_VALUES {
            return Err(bad("bad size"));
        }
        let mut lengths = vec![0u8; entries];
        if b.flag() {
            // Ordered: how many entries have each length, ascending.
            let mut len = b.get(5) + 1;
            let mut at = 0;
            while at < entries {
                let n = b.get(ilog((entries - at) as u32)) as usize;
                if len > 32 || n > entries - at || b.overrun() {
                    return Err(bad("bad lengths"));
                }
                lengths[at..at + n].fill(len as u8);
                at += n;
                len += 1;
            }
        } else {
            let sparse = b.flag();
            for l in lengths.iter_mut() {
                if !sparse || b.flag() {
                    *l = b.get(5) as u8 + 1;
                }
                if b.overrun() {
                    return Err(bad("truncated"));
                }
            }
        }

        let kind = b.get(4);
        let mut values = Vec::new();
        if kind == 1 || kind == 2 {
            let min = unpack_float(b.get(32));
            let delta = unpack_float(b.get(32));
            let bits = b.get(4) + 1;
            let sequence = b.flag();
            let total = entries.checked_mul(dims).filter(|&n| n <= MAX_VALUES).ok_or_else(|| bad("too large"))?;
            let side = if kind == 1 { lattice_side(entries, dims) } else { total };
            if b.left() < side * bits as usize {
                return Err(bad("truncated"));
            }
            let steps: Vec<f32> = (0..side).map(|_| b.get(bits) as f32).collect();
            values.reserve(total);
            for e in 0..entries {
                let mut last = 0.0;
                let mut div = 1usize;
                for d in 0..dims {
                    let step = if kind == 1 {
                        let s = steps[e / div % side];
                        div = div.saturating_mul(side);
                        s
                    } else {
                        steps[e * dims + d]
                    };
                    let v = step * delta + min + last;
                    if sequence {
                        last = v;
                    }
                    values.push(v);
                }
            }
        } else if kind != 0 {
            return Err(bad("unknown lookup type"));
        }
        if b.overrun() {
            return Err(bad("truncated"));
        }
        Self::build(dims, &lengths, values)
    }

    fn build(dims: usize, lengths: &[u8], values: Vec<f32>) -> Result<Codebook> {
        let codes = assign_codes(lengths)?;
        let longest = lengths.iter().copied().max().unwrap_or(0) as u32;
        let fast_bits = longest.clamp(1, FAST_BITS);
        let mut fast = vec![0u32; 1 << fast_bits];
        let mut long = Vec::new();
        let single = lengths.iter().filter(|&&l| l != 0).count() == 1;
        for (e, (&code, &len)) in codes.iter().zip(lengths).enumerate() {
            let len = len as u32;
            let packed = (e as u32) << 8 | len;
            if len == 0 {
                continue;
            } else if single {
                // Whatever the bits are, there is only one entry.
                fast.fill((e as u32) << 8 | len.min(fast_bits));
            } else if len <= fast_bits {
                let first = code.reverse_bits() as usize;
                for slot in fast.iter_mut().skip(first).step_by(1 << len) {
                    *slot = packed;
                }
            } else {
                long.push((code, packed));
            }
        }
        long.sort_unstable();
        Ok(Codebook { dims, entries: lengths.len(), fast, fast_bits, long, values })
    }

    /// The next entry. Behind the end of the packet the reader delivers zeros: check
    /// [`Bits::overrun`].
    #[inline(always)]
    pub fn decode(&self, b: &mut Bits) -> usize {
        let word = b.peek();
        let mut e = self.fast[(word & ((1 << self.fast_bits) - 1)) as usize & (self.fast.len() - 1)];
        if e == 0 {
            e = self.decode_long(word);
        }
        b.skip(e & 0xff);
        (e >> 8) as usize
    }

    #[inline(never)]
    fn decode_long(&self, word: u32) -> u32 {
        let code = word.reverse_bits();
        let i = self.long.partition_point(|&(c, _)| c <= code);
        // (An empty book, or a code no entry has: consume something and carry on.)
        i.checked_sub(1).map_or(32, |i| self.long[i].1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::PADDING;

    #[test]
    fn codes_of_the_specification_example() {
        // Section 3.2.1: lengths 2 4 4 4 4 2 3 3.
        let codes = assign_codes(&[2, 4, 4, 4, 4, 2, 3, 3]).unwrap();
        let want = [0b00, 0b0100, 0b0101, 0b0110, 0b0111, 0b10, 0b110, 0b111];
        for ((c, w), l) in codes.iter().zip(want).zip([2, 4, 4, 4, 4, 2, 3, 3]) {
            assert_eq!(c >> (32 - l), w);
        }
        assert!(assign_codes(&[1, 1, 1]).is_err());
        assert!(assign_codes(&[1, 2]).is_err());
        assert!(assign_codes(&[0, 5, 0]).is_ok());
    }

    #[test]
    fn long_and_short_codes_decode() {
        // Lengths 1, 2, ..., 19, 20, 20: a comb.
        let mut lengths: Vec<u8> = (1..=20).collect();
        lengths.push(20);
        let book = Codebook::build(1, &lengths, Vec::new()).unwrap();
        for (e, &len) in lengths.iter().enumerate() {
            let ones = if e == 20 { 20 } else { len as u32 - 1 };
            let mut data = ((1u64 << ones) - 1).to_le_bytes().to_vec();
            data.extend([0; PADDING]);
            let mut b = Bits::new(&data);
            assert_eq!(book.decode(&mut b), e);
            assert_eq!(b.used(), len as usize);
        }
    }

    #[test]
    fn lattice_sides() {
        assert_eq!(lattice_side(81, 4), 3);
        assert_eq!(lattice_side(80, 4), 2);
        assert_eq!(lattice_side(1, 7), 1);
        assert_eq!(lattice_side(625, 4), 5);
        assert_eq!(lattice_side(169, 2), 13);
    }
}
