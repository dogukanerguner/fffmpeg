//! Decoding tables, made from the lists of codes.
use crate::bits::Bits;
use crate::tables::*;
use std::sync::LazyLock;

/// `(length, value)` for every pattern of `N` bits; length 0 is no code.
struct Table<const SIZE: usize>([(u8, i8); SIZE]);

impl<const SIZE: usize> Table<SIZE> {
    const BITS: u32 = SIZE.trailing_zeros();

    fn new(codes: impl Iterator<Item = (u16, u8, i8)>) -> Table<SIZE> {
        let mut t = [(0, 0); SIZE];
        for (code, len, value) in codes {
            let free = Self::BITS - u32::from(len);
            let from = usize::from(code) << free;
            t[from..from + (1 << free)].fill((len, value));
        }
        Table(t)
    }

    #[inline(always)]
    fn read(&self, b: &mut Bits) -> Option<i8> {
        let (len, value) = self.0[b.peek(Self::BITS) as usize];
        b.skip(u32::from(len));
        (len > 0).then_some(value)
    }
}

/// A coefficient by its code: `length | run << 8 | level << 16 | sign << 24`, the length with
/// the sign bit, the sign 255 for a negative one.
#[derive(Clone, Copy)]
pub(crate) struct Entry(u32);

impl Entry {
    const fn new(len: u8, run: u8, level: u8, sign: u8) -> Entry {
        Entry(u32::from_le_bytes([len, run, level, sign]))
    }

    #[inline(always)]
    pub fn len(self) -> u32 {
        self.0 & 63
    }

    #[inline(always)]
    pub fn run(self) -> usize {
        (self.0 >> 8 & 255) as usize
    }

    #[inline(always)]
    pub fn level(self) -> i32 {
        (self.0 >> 16 & 255) as i32
    }

    /// 0, or -1 for a negative level.
    #[inline(always)]
    pub fn sign(self) -> i32 {
        self.0 as i32 >> 31
    }
}

/// Runs that are none (no code: [`RUN_NONE`]).
pub(crate) const RUN_END: u8 = 64;
pub(crate) const RUN_ESCAPE: u8 = 128;
const RUN_NONE: u8 = 192;

/// Up to two coefficients, and perhaps the end of the block, by the next bits.
///
/// From the lowest bit on: the length of all (8 bits); what follows (8 bits: [`Pair::END`],
/// [`Pair::OTHER`]); the places of both, counted from the next one in the scan (8 bits each,
/// [`NOWHERE`] for one that is not there); twice the levels with their signs, and with one more
/// (away from zero) in blocks that are not intra (8 bits each, 0 for none); by how much the
/// next place moves (8 bits).
#[derive(Clone, Copy)]
pub(crate) struct Pair(u64);

/// A place behind the 64 of every block, wherever in the scan it is counted from.
pub(crate) const NOWHERE: u8 = 64;

impl Pair {
    pub const BITS: u32 = 11;
    /// The block ends here.
    const END: u8 = 1;
    /// Something that [`Coefficients::peek`] has to tell.
    const OTHER: u8 = 2;

    /// The largest level that is found here.
    pub const MOST: i32 = 15;

    /// `list`: length with the sign, run, level, sign; `more`: 1 in blocks that are not intra.
    fn new(list: &[(u8, u8, u8, bool)], more: i8, end: Option<u8>) -> Pair {
        let (mut len, mut next) = (end.unwrap_or(0), 0);
        let (mut places, mut twice) = ([NOWHERE; 2], [0; 2]);
        for (i, &(l, run, level, sign)) in list.iter().enumerate() {
            len += l;
            places[i] = next + run;
            debug_assert!(i32::from(level) <= Pair::MOST);
            let t = level as i8 * 2 + more;
            twice[i] = (if sign { -t } else { t }) as u8;
            next += run + 1;
        }
        let what = if end.is_some() { Pair::END } else { 0 };
        Pair(u64::from_le_bytes([len, what, places[0], places[1], twice[0], twice[1], next, 0]))
    }

    /// Of all together.
    #[inline(always)]
    pub fn len(self) -> u32 {
        self.0 as u32 & 63
    }

    #[inline(always)]
    pub fn is_other(self) -> bool {
        self.0 & (Pair::OTHER as u64) << 8 != 0
    }

    #[inline(always)]
    pub fn ends(self) -> bool {
        self.0 & (Pair::END as u64) << 8 != 0
    }

    #[inline(always)]
    pub fn moves(self) -> usize {
        (self.0 >> 48 & 255) as usize
    }

    /// The place and twice the level of the first (0) or second one (1).
    #[inline(always)]
    pub fn coefficient<const I: usize>(self) -> (usize, i32) {
        ((self.0 >> (16 + 8 * I) & 255) as usize, i32::from((self.0 >> (32 + 8 * I)) as i8))
    }
}

/// Codes that begin with seven zeros are looked up in `long`, one or two short ones in `pairs`.
pub(crate) struct Coefficients {
    /// For intra blocks and for others.
    pairs: [[Pair; 1 << Pair::BITS]; 2],
    short: [Entry; 2048],
    long: [Entry; 1024],
}

impl Coefficients {
    fn new(list: &[(u16, u8, u8, u8)], end: (u16, u8)) -> Coefficients {
        const NO_CODE: Entry = Entry::new(0, RUN_NONE, 0, 0);
        let other = Pair(u64::from(Pair::OTHER) << 8);
        let mut t =
            Coefficients { pairs: [[other; 1 << Pair::BITS]; 2], short: [NO_CODE; 2048], long: [NO_CODE; 1024] };
        // (`len` with the sign)
        let mut set = |code: usize, len: u8, e: Entry| {
            let begin = code << (17 - len);
            let (table, free): (&mut [Entry], _) = if begin >= 1024 { (&mut t.short, 11) } else { (&mut t.long, 17) };
            let from = begin >> (17 - free);
            table[from..from + (1 << (free - len))].fill(e);
        };
        for &(code, len, run, level) in list {
            for sign in 0..2u8 {
                set(usize::from(code) << 1 | usize::from(sign), len + 1, Entry::new(len + 1, run, level, sign * 255));
            }
        }
        set(end.0.into(), end.1, Entry::new(end.1, RUN_END, 0, 0));
        set(ESCAPE.0.into(), ESCAPE.1, Entry::new(ESCAPE.1, RUN_ESCAPE, 0, 0));
        for bits in 0..1 << Pair::BITS {
            // one code after the other, as long as all their bits are here
            let (mut list, mut end, mut used) = (vec![], None, 0);
            while list.len() < 2 || end.is_none() {
                let e = t.short[(bits << used & ((1 << Pair::BITS) - 1)) << (11 - Pair::BITS)];
                let run = e.run() as u8;
                if e.len() == 0 || used + e.len() > Pair::BITS || run > RUN_END || list.len() == 2 && run < RUN_END {
                    break;
                }
                used += e.len();
                if run == RUN_END {
                    end = Some(e.len() as u8);
                    break;
                }
                list.push((e.len() as u8, run, e.level() as u8, e.sign() < 0));
            }
            if used > 0 {
                for more in 0..2 {
                    t.pairs[more][bits] = Pair::new(&list, more as i8, end);
                }
            }
        }
        t
    }

    #[inline(always)]
    pub fn two<const OTHER: bool>(&self, b: &Bits) -> Pair {
        self.pairs[usize::from(OTHER)][b.peek(Pair::BITS) as usize & ((1 << Pair::BITS) - 1)]
    }

    #[inline(always)]
    pub fn peek(&self, b: &Bits) -> Entry {
        let next = b.peek(11) as usize;
        if next >= 16 {
            self.short[next & 2047]
        } else {
            self.rare(b.peek(17))
        }
    }

    #[cold]
    fn rare(&self, next: u32) -> Entry {
        self.long[next as usize & 1023]
    }
}

pub(crate) struct Tables {
    address: Table<2048>,
    types: [Table<64>; 3],
    pattern: Table<512>,
    motion: Table<2048>,
    dc: [Table<1024>; 2],
    pub coefficients: [Coefficients; 2],
}

const STUFFING: i8 = 40;
const SKIP_33: i8 = 41;

pub(crate) static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let plain = |list: &'static [(u16, u8)], first: i8| {
        list.iter().enumerate().map(move |(i, &(code, len))| (code, len, first + i as i8))
    };
    let types = |list: &'static [(u16, u8, u8)]| Table::new(list.iter().map(|&(c, l, f)| (c, l, f as i8)));
    Tables {
        address: Table::new(
            plain(&ADDRESS_INCREMENT, 1).chain([(0b00000001000, 11, SKIP_33), (0b00000001111, 11, STUFFING)]),
        ),
        types: [types(&TYPE_I), types(&TYPE_P), types(&TYPE_B)],
        pattern: Table::new(plain(&BLOCK_PATTERN, 0)),
        motion: Table::new(plain(&MOTION_CODE, -16)),
        dc: [Table::new(plain(&DC_SIZE_LUMA, 0)), Table::new(plain(&DC_SIZE_CHROMA, 0))],
        coefficients: [Coefficients::new(&COEFFICIENTS_ZERO, END[0]), Coefficients::new(&COEFFICIENTS_ONE, END[1])],
    }
});

impl Tables {
    /// macroblock_address_increment with its escapes and (MPEG-1) stuffing.
    #[inline(always)]
    pub fn increment(&self, b: &mut Bits, mpeg2: bool) -> Option<usize> {
        let mut sum = 0;
        loop {
            match self.address.read(b)? {
                STUFFING if !mpeg2 => {}
                STUFFING => return None,
                SKIP_33 => sum += 33,
                n => return Some(sum + n as usize),
            }
            if b.overrun() {
                return None;
            }
        }
    }

    /// The flags of a macroblock in a picture of type 1 to 3.
    #[inline(always)]
    pub fn kind(&self, b: &mut Bits, picture: u8) -> Option<u8> {
        self.types.get(usize::from(picture) - 1)?.read(b).map(|f| f as u8)
    }

    #[inline(always)]
    pub fn pattern(&self, b: &mut Bits) -> Option<u32> {
        self.pattern.read(b).map(|v| v as u32)
    }

    #[inline(always)]
    pub fn motion(&self, b: &mut Bits) -> Option<i32> {
        self.motion.read(b).map(i32::from)
    }

    /// dct_dc_size and dct_dc_differential.
    #[inline(always)]
    pub fn dc(&self, b: &mut Bits, chroma: bool) -> Option<i32> {
        let size = self.dc[usize::from(chroma)].read(b)? as u32;
        if size == 0 {
            return Some(0);
        }
        let v = b.get(size) as i32;
        Some(if v >> (size - 1) != 0 { v } else { v + 1 - (1 << size) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a look for two gives is what one after the other gives.
    #[test]
    fn two_codes_at_once() {
        for (table, other) in TABLES.coefficients.iter().flat_map(|t| [(t, false), (t, true)]) {
            let mut both = 0;
            for bits in 0..1u32 << 16 {
                let data = [(bits >> 8) as u8, bits as u8, 0x55, 0x55, 0, 0, 0, 0];
                let mut b = Bits::new(&data);
                let two = if other { table.two::<true>(&b) } else { table.two::<false>(&b) };
                let first = table.peek(&b);
                if two.is_other() {
                    // the first one alone is too long for this, or no coefficient
                    let short = first.run() <= usize::from(RUN_END) && first.len() <= Pair::BITS;
                    assert!(!short, "{bits:#x}");
                    continue;
                }
                let (mut n, mut len, mut ends) = (0, 0, false);
                for (place, twice) in [two.coefficient::<0>(), two.coefficient::<1>()] {
                    if place == usize::from(NOWHERE) {
                        assert_eq!(twice, 0);
                        continue;
                    }
                    let e = table.peek(&b);
                    let right = (e.level() * 2 + i32::from(other)) * (e.sign() * 2 + 1);
                    assert_eq!((place, twice), (n + e.run(), right), "{bits:#x}");
                    n = place + 1;
                    len += e.len();
                    both += 1;
                    b.drop(e.len());
                }
                if two.ends() {
                    let e = table.peek(&b);
                    assert_eq!(e.run(), usize::from(RUN_END), "{bits:#x}");
                    len += e.len();
                    ends = true;
                }
                assert_eq!((two.moves(), two.len(), two.ends()), (n, len, ends), "{bits:#x}");
            }
            assert!(both > 1 << 16);
        }
    }
}
