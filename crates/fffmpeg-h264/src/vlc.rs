//! CAVLC variable length code tables (ITU-T H.264 clause 9.2) and their lookup tables.
use crate::bits::BitReader;
use std::sync::OnceLock;

#[rustfmt::skip]
pub static COEFF_TOKEN_LEN: [[u8; 68]; 4] = [
    [
         1, 0, 0, 0,
         6, 2, 0, 0,     8, 6, 3, 0,     9, 8, 7, 5,    10, 9, 8, 6,
        11,10, 9, 7,    13,11,10, 8,    13,13,11, 9,    13,13,13,10,
        14,14,13,11,    14,14,14,13,    15,15,14,14,    15,15,15,14,
        16,15,15,15,    16,16,16,15,    16,16,16,16,    16,16,16,16,
    ],
    [
         2, 0, 0, 0,
         6, 2, 0, 0,     6, 5, 3, 0,     7, 6, 6, 4,     8, 6, 6, 4,
         8, 7, 7, 5,     9, 8, 8, 6,    11, 9, 9, 6,    11,11,11, 7,
        12,11,11, 9,    12,12,12,11,    12,12,12,11,    13,13,13,12,
        13,13,13,13,    13,14,13,13,    14,14,14,13,    14,14,14,14,
    ],
    [
         4, 0, 0, 0,
         6, 4, 0, 0,     6, 5, 4, 0,     6, 5, 5, 4,     7, 5, 5, 4,
         7, 5, 5, 4,     7, 6, 6, 4,     7, 6, 6, 4,     8, 7, 7, 5,
         8, 8, 7, 6,     9, 8, 8, 7,     9, 9, 8, 8,     9, 9, 9, 8,
        10, 9, 9, 9,    10,10,10,10,    10,10,10,10,    10,10,10,10,
    ],
    [
         6, 0, 0, 0,
         6, 6, 0, 0,     6, 6, 6, 0,     6, 6, 6, 6,     6, 6, 6, 6,
         6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,
         6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,
         6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,
    ],
];

#[rustfmt::skip]
pub static COEFF_TOKEN_BITS: [[u8; 68]; 4] = [
    [
         1, 0, 0, 0,
         5, 1, 0, 0,     7, 4, 1, 0,     7, 6, 5, 3,     7, 6, 5, 3,
         7, 6, 5, 4,    15, 6, 5, 4,    11,14, 5, 4,     8,10,13, 4,
        15,14, 9, 4,    11,10,13,12,    15,14, 9,12,    11,10,13, 8,
        15, 1, 9,12,    11,14,13, 8,     7,10, 9,12,     4, 6, 5, 8,
    ],
    [
         3, 0, 0, 0,
        11, 2, 0, 0,     7, 7, 3, 0,     7,10, 9, 5,     7, 6, 5, 4,
         4, 6, 5, 6,     7, 6, 5, 8,    15, 6, 5, 4,    11,14,13, 4,
        15,10, 9, 4,    11,14,13,12,     8,10, 9, 8,    15,14,13,12,
        11,10, 9,12,     7,11, 6, 8,     9, 8,10, 1,     7, 6, 5, 4,
    ],
    [
        15, 0, 0, 0,
        15,14, 0, 0,    11,15,13, 0,     8,12,14,12,    15,10,11,11,
        11, 8, 9,10,     9,14,13, 9,     8,10, 9, 8,    15,14,13,13,
        11,14,10,12,    15,10,13,12,    11,14, 9,12,     8,10,13, 8,
        13, 7, 9,12,     9,12,11,10,     5, 8, 7, 6,     1, 4, 3, 2,
    ],
    [
         3, 0, 0, 0,
         0, 1, 0, 0,     4, 5, 6, 0,     8, 9,10,11,    12,13,14,15,
        16,17,18,19,    20,21,22,23,    24,25,26,27,    28,29,30,31,
        32,33,34,35,    36,37,38,39,    40,41,42,43,    44,45,46,47,
        48,49,50,51,    52,53,54,55,    56,57,58,59,    60,61,62,63,
    ],
];

#[rustfmt::skip]
pub static CHROMA_DC_TOKEN_LEN: [u8; 20] = [
    2, 0, 0, 0,
    6, 1, 0, 0,
    6, 6, 3, 0,
    6, 7, 7, 6,
    6, 8, 8, 7,
];

#[rustfmt::skip]
pub static CHROMA_DC_TOKEN_BITS: [u8; 20] = [
    1, 0, 0, 0,
    7, 1, 0, 0,
    4, 6, 1, 0,
    3, 3, 2, 5,
    2, 3, 2, 0,
];

pub static TOTAL_ZEROS_LEN: [&[u8]; 15] = [
    &[1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9],
    &[3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6],
    &[4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6],
    &[5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5],
    &[4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5],
    &[6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6],
    &[6, 5, 3, 3, 3, 2, 3, 4, 3, 6],
    &[6, 4, 5, 3, 2, 2, 3, 3, 6],
    &[6, 6, 4, 2, 2, 3, 2, 5],
    &[5, 5, 3, 2, 2, 2, 4],
    &[4, 4, 3, 3, 1, 3],
    &[4, 4, 2, 1, 3],
    &[3, 3, 1, 2],
    &[2, 2, 1],
    &[1, 1],
];

pub static TOTAL_ZEROS_BITS: [&[u8]; 15] = [
    &[1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1],
    &[7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0],
    &[5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0],
    &[3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0],
    &[5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    &[1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    &[1, 1, 5, 4, 3, 3, 2, 1, 1, 0],
    &[1, 1, 1, 3, 3, 2, 2, 1, 0],
    &[1, 0, 1, 3, 2, 1, 1, 1],
    &[1, 0, 1, 3, 2, 1, 1],
    &[0, 1, 1, 2, 1, 3],
    &[0, 1, 1, 1, 1],
    &[0, 1, 1, 1],
    &[0, 1, 1],
    &[0, 1],
];

pub static CHROMA_DC_TOTAL_ZEROS_LEN: [&[u8]; 3] = [&[1, 2, 3, 3], &[1, 2, 2], &[1, 1]];
pub static CHROMA_DC_TOTAL_ZEROS_BITS: [&[u8]; 3] = [&[1, 1, 1, 0], &[1, 1, 0], &[1, 0]];

/// The same three for the eight DC coefficients of a 4:2:2 chroma block.
#[rustfmt::skip]
pub static CHROMA422_DC_TOKEN_LEN: [u8; 36] = [
     1,  0,  0,  0,
     7,  2,  0,  0,
     7,  7,  3,  0,
     9,  7,  7,  5,
     9,  9,  7,  6,
    10, 10,  9,  7,
    11, 11, 10,  7,
    12, 12, 11, 10,
    13, 12, 12, 11,
];

#[rustfmt::skip]
pub static CHROMA422_DC_TOKEN_BITS: [u8; 36] = [
     1,  0,  0,  0,
    15,  1,  0,  0,
    14, 13,  1,  0,
     7, 12, 11,  1,
     6,  5, 10,  1,
     7,  6,  4,  9,
     7,  6,  5,  8,
     7,  6,  5,  4,
     7,  5,  4,  4,
];

pub static CHROMA422_DC_TOTAL_ZEROS_LEN: [&[u8]; 7] = [
    &[1, 3, 3, 4, 4, 4, 5, 5],
    &[3, 2, 3, 3, 3, 3, 3],
    &[3, 3, 2, 2, 3, 3],
    &[3, 2, 2, 2, 3],
    &[2, 2, 2, 2],
    &[2, 2, 1],
    &[1, 1],
];
pub static CHROMA422_DC_TOTAL_ZEROS_BITS: [&[u8]; 7] = [
    &[1, 2, 3, 2, 3, 1, 1, 0],
    &[0, 1, 1, 4, 5, 6, 7],
    &[0, 1, 1, 2, 6, 7],
    &[6, 0, 1, 2, 7],
    &[0, 1, 2, 3],
    &[0, 1, 1],
    &[0, 1],
];

pub static RUN_LEN: [&[u8]; 7] = [
    &[1, 1],
    &[1, 2, 2],
    &[2, 2, 2, 2],
    &[2, 2, 2, 3, 3],
    &[2, 2, 3, 3, 3, 3],
    &[2, 3, 3, 3, 3, 3, 3],
    &[3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11],
];

pub static RUN_BITS: [&[u8]; 7] = [
    &[1, 0],
    &[1, 1, 0],
    &[3, 2, 1, 0],
    &[3, 2, 1, 1, 0],
    &[3, 2, 3, 2, 1, 0],
    &[3, 0, 1, 3, 2, 5, 4],
    &[7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1],
];

/// One lookup entry: `len` bits to consume and the decoded symbol. `len == 0` marks an
/// invalid code, `len == ESCAPE` a second level table whose number is in `sym`.
#[derive(Clone, Copy, Default)]
pub struct Entry {
    pub sym: u8,
    pub len: u8,
}

const ESCAPE: u8 = 0x80;

/// A two level lookup table: `bits` bits select a first level entry; longer codes
/// continue in a second level table indexed by the following `sub_bits` bits.
pub struct Vlc {
    bits: u32,
    sub_bits: u32,
    table: Vec<Entry>,
}

impl Vlc {
    /// `codes`: `(symbol, length, code)`; zero length entries are skipped.
    fn build(bits: u32, codes: &[(u8, u8, u8)]) -> Vlc {
        let max_len = codes.iter().map(|c| c.1 as u32).max().unwrap_or(0);
        let bits = bits.min(max_len.max(1));
        let sub_bits = max_len.saturating_sub(bits);
        let mut table = vec![Entry::default(); 1 << bits];
        let mut subs = 0usize;
        for &(sym, len, code) in codes {
            if len == 0 {
                continue;
            }
            let (len, code) = (len as u32, code as usize);
            if len <= bits {
                let base = code << (bits - len);
                for e in &mut table[base..base + (1 << (bits - len))] {
                    assert_eq!(e.len, 0, "VLC table is not prefix free");
                    *e = Entry { sym, len: len as u8 };
                }
            } else {
                let rem = len - bits;
                let prefix = code >> rem;
                if table[prefix].len == 0 {
                    table[prefix] = Entry { sym: subs as u8, len: ESCAPE };
                    subs += 1;
                    table.resize((1 << bits) + (subs << sub_bits), Entry::default());
                }
                assert_eq!(table[prefix].len, ESCAPE, "VLC table is not prefix free");
                let sub = (1 << bits) + ((table[prefix].sym as usize) << sub_bits);
                let base = sub + ((code & ((1 << rem) - 1)) << (sub_bits - rem));
                for e in &mut table[base..base + (1 << (sub_bits - rem))] {
                    assert_eq!(e.len, 0, "VLC table is not prefix free");
                    *e = Entry { sym, len: len as u8 };
                }
            }
        }
        Vlc { bits, sub_bits, table }
    }

    /// Decode one symbol. Invalid codes consume nothing and return `None`.
    #[inline(always)]
    pub fn get(&self, br: &mut BitReader) -> Option<u8> {
        let w = br.peek32();
        // SAFETY: the index is below `1 << bits`, the size of the first level.
        let mut e = unsafe { *self.table.get_unchecked((w >> (32 - self.bits)) as usize) };
        if e.len == ESCAPE {
            let idx = (1usize << self.bits)
                + ((e.sym as usize) << self.sub_bits)
                + (((w << self.bits) >> (32 - self.sub_bits)) as usize);
            // SAFETY: escape entries always point at a fully allocated second level table.
            e = unsafe { *self.table.get_unchecked(idx) };
        }
        br.skip(e.len as u32);
        if e.len == 0 {
            None
        } else {
            Some(e.sym)
        }
    }

    #[cfg(test)]
    fn fill(&self) -> (usize, usize) {
        // Weighted count of code space in use, in units of the longest code.
        let unit = |e: &Entry| e.len != 0 && e.len != ESCAPE;
        let first = &self.table[..1 << self.bits];
        let used: usize = first.iter().filter(|e| unit(e)).count() << self.sub_bits;
        let used = used + self.table[1 << self.bits..].iter().filter(|e| unit(e)).count();
        (used, 1 << (self.bits + self.sub_bits))
    }
}

pub struct Tables {
    /// `coeff_token` by nC class; symbol = `total_coeff << 2 | trailing_ones`.
    pub coeff_token: [Vlc; 4],
    pub chroma_dc_token: Vlc,
    /// `total_zeros` by `total_coeff - 1`.
    pub total_zeros: Vec<Vlc>,
    pub chroma_dc_total_zeros: Vec<Vlc>,
    pub chroma422_dc_token: Vlc,
    pub chroma422_dc_total_zeros: Vec<Vlc>,
    /// `run_before` by `min(zeros_left, 7) - 1`.
    pub run: Vec<Vlc>,
}

fn token_codes(len: &[u8], bits: &[u8]) -> Vec<(u8, u8, u8)> {
    (0..len.len()).map(|i| (i as u8, len[i], bits[i])).collect()
}

fn list_codes(len: &[u8], bits: &[u8]) -> Vec<(u8, u8, u8)> {
    (0..len.len()).map(|i| (i as u8, len[i], bits[i])).collect()
}

pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| Tables {
        coeff_token: [
            Vlc::build(8, &token_codes(&COEFF_TOKEN_LEN[0], &COEFF_TOKEN_BITS[0])),
            Vlc::build(8, &token_codes(&COEFF_TOKEN_LEN[1], &COEFF_TOKEN_BITS[1])),
            Vlc::build(8, &token_codes(&COEFF_TOKEN_LEN[2], &COEFF_TOKEN_BITS[2])),
            Vlc::build(6, &token_codes(&COEFF_TOKEN_LEN[3], &COEFF_TOKEN_BITS[3])),
        ],
        chroma_dc_token: Vlc::build(8, &token_codes(&CHROMA_DC_TOKEN_LEN, &CHROMA_DC_TOKEN_BITS)),
        total_zeros: (0..15).map(|i| Vlc::build(6, &list_codes(TOTAL_ZEROS_LEN[i], TOTAL_ZEROS_BITS[i]))).collect(),
        chroma_dc_total_zeros: (0..3)
            .map(|i| Vlc::build(3, &list_codes(CHROMA_DC_TOTAL_ZEROS_LEN[i], CHROMA_DC_TOTAL_ZEROS_BITS[i])))
            .collect(),
        chroma422_dc_token: Vlc::build(8, &token_codes(&CHROMA422_DC_TOKEN_LEN, &CHROMA422_DC_TOKEN_BITS)),
        chroma422_dc_total_zeros: (0..7)
            .map(|i| Vlc::build(5, &list_codes(CHROMA422_DC_TOTAL_ZEROS_LEN[i], CHROMA422_DC_TOTAL_ZEROS_BITS[i])))
            .collect(),
        run: (0..7).map(|i| Vlc::build(if i == 6 { 6 } else { 3 }, &list_codes(RUN_LEN[i], RUN_BITS[i]))).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kraft(v: &Vlc) -> (usize, usize) {
        v.fill()
    }

    #[test]
    fn tables_are_prefix_free_and_nearly_complete() {
        // `build` asserts prefix freeness; all these codes use (almost) the whole code space,
        // so a mistyped entry shows up as a collision or as a hole.
        let t = tables();
        for v in t
            .total_zeros
            .iter()
            .chain(&t.chroma_dc_total_zeros)
            .chain(&t.chroma422_dc_total_zeros)
            .chain(&t.run)
            .chain(&t.coeff_token)
        {
            let (used, size) = kraft(v);
            assert!(used * 100 >= size * 96, "{used}/{size}");
        }
    }
}
