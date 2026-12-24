//! Decoder side Huffman tables: two-level lookup built from the packed
//! `(code << 5) | length` codebooks.

use crate::bits::BitReader;
use crate::tables::*;
use std::sync::OnceLock;

const FIRST_BITS: u32 = 9;
const SUB_FLAG: u32 = 0x80;

/// Two-level prefix-code decoder. Entries are `(value << 8) | length`; first-level
/// entries with `SUB_FLAG` point to a sub-table: `(offset << 8) | SUB_FLAG | sub_bits`.
pub struct Vlc {
    tab: Vec<u32>,
}

impl Vlc {
    pub(crate) fn new(book: &[u32]) -> Vlc {
        let first = 1usize << FIRST_BITS;
        let mut tab = vec![0u32; first];
        // longest code below each first-level prefix
        let mut sub_bits = vec![0u32; first];
        for &e in book {
            let (code, len) = (e >> 5, e & 31);
            if len > FIRST_BITS {
                let prefix = (code >> (len - FIRST_BITS)) as usize;
                sub_bits[prefix] = sub_bits[prefix].max(len - FIRST_BITS);
            }
        }
        for prefix in 0..first {
            if sub_bits[prefix] > 0 {
                let off = tab.len() as u32;
                tab[prefix] = off << 8 | SUB_FLAG | sub_bits[prefix];
                tab.resize(tab.len() + (1usize << sub_bits[prefix]), 0);
            }
        }
        for (sym, &e) in book.iter().enumerate() {
            let (code, len) = (e >> 5, e & 31);
            let sym = sym as u32;
            if len <= FIRST_BITS {
                let shift = FIRST_BITS - len;
                let base = (code << shift) as usize;
                for i in 0..1usize << shift {
                    tab[base + i] = sym << 8 | len;
                }
            } else {
                let rest = len - FIRST_BITS;
                let prefix = (code >> rest) as usize;
                let sb = sub_bits[prefix];
                let off = (tab[prefix] >> 8) as usize;
                let shift = sb - rest;
                let base = ((code & ((1 << rest) - 1)) << shift) as usize;
                for i in 0..1usize << shift {
                    tab[off + base + i] = sym << 8 | rest;
                }
            }
        }
        Vlc { tab }
    }

    /// Decode one symbol. Reading past the end yields zero bits; the caller checks
    /// the final position.
    #[inline(always)]
    pub fn decode(&self, r: &mut BitReader) -> u32 {
        let e = self.tab[r.peek(FIRST_BITS) as usize];
        if e & SUB_FLAG == 0 {
            r.consume(e & 0x7f);
            return e >> 8;
        }
        r.consume(FIRST_BITS);
        let sb = e & 0x7f;
        let e2 = self.tab[(e >> 8) as usize + r.peek(sb) as usize];
        r.consume(e2 & 0x7f);
        e2 >> 8
    }
}

pub struct DecodeTables {
    /// Index 0 = scalefactor book, 1..=11 spectral books.
    pub books: Vec<Vlc>,
    /// Values of a symbol of the signed quad books 1 and 2 (-1..=1).
    pub quad_signed: [[i32; 4]; 81],
    /// Magnitudes of a symbol of the unsigned quad books 3 and 4 (0..=2).
    pub quad_unsigned: [[i32; 4]; 81],
    /// Values of a symbol of the signed pair books 5 and 6 (-4..=4).
    pub pair_signed: [[i32; 2]; 81],
}

pub fn decode_tables() -> &'static DecodeTables {
    static T: OnceLock<DecodeTables> = OnceLock::new();
    T.get_or_init(|| {
        let all: [&[u32]; 12] =
            [&HCB_SF, &HCB1, &HCB2, &HCB3, &HCB4, &HCB5, &HCB6, &HCB7, &HCB8, &HCB9, &HCB10, &HCB11];
        let quad = |s: usize| [(s / 27) as i32, (s / 9 % 3) as i32, (s / 3 % 3) as i32, (s % 3) as i32];
        DecodeTables {
            books: all.iter().map(|b| Vlc::new(b)).collect(),
            quad_signed: std::array::from_fn(|s| quad(s).map(|v| v - 1)),
            quad_unsigned: std::array::from_fn(quad),
            pair_signed: std::array::from_fn(|s| [(s / 9) as i32 - 4, (s % 9) as i32 - 4]),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::bits::BitWriter;

    #[test]
    fn every_code_decodes_to_its_index() {
        let all: [&[u32]; 12] =
            [&HCB_SF, &HCB1, &HCB2, &HCB3, &HCB4, &HCB5, &HCB6, &HCB7, &HCB8, &HCB9, &HCB10, &HCB11];
        let t = decode_tables();
        for (b, book) in all.iter().enumerate() {
            let mut w = BitWriter::new();
            for &e in book.iter() {
                w.put(e & 31, e >> 5);
            }
            let bits = w.bit_len();
            let data = w.finish();
            let mut r = BitReader::new(&data);
            for sym in 0..book.len() {
                assert_eq!(t.books[b].decode(&mut r) as usize, sym, "book {b}");
            }
            assert_eq!(r.position(), bits);
        }
    }
}
