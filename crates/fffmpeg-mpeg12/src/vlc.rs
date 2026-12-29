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

/// Codes that begin with seven zeros are looked up in `long`.
pub(crate) struct Coefficients {
    short: [Entry; 2048],
    long: [Entry; 1024],
}

impl Coefficients {
    fn new(list: &[(u16, u8, u8, u8)], end: (u16, u8)) -> Coefficients {
        const NO_CODE: Entry = Entry::new(0, RUN_NONE, 0, 0);
        let mut t = Coefficients { short: [NO_CODE; 2048], long: [NO_CODE; 1024] };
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
        t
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
