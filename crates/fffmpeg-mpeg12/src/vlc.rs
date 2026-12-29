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

/// A coefficient: the length of its code with the sign, its run and its level.
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    pub len: u8,
    pub run: u8,
    pub level: u8,
}

/// Runs that are none (no code: [`RUN_NONE`]).
pub(crate) const RUN_END: u8 = 64;
pub(crate) const RUN_ESCAPE: u8 = 128;
const RUN_NONE: u8 = 192;
const NO_CODE: Entry = Entry { len: 0, run: RUN_NONE, level: 0 };

/// Codes that begin with seven zeros are looked up in `long`.
pub(crate) struct Coefficients {
    short: [Entry; 1024],
    long: [Entry; 512],
}

impl Coefficients {
    fn new(list: &[(u16, u8, u8, u8)], end: (u16, u8)) -> Coefficients {
        let mut t = Coefficients { short: [NO_CODE; 1024], long: [NO_CODE; 512] };
        let mut set = |code: u16, len: u8, e: Entry| {
            let table: &mut [Entry] = if len <= 10 { &mut t.short } else { &mut t.long };
            let free = if len <= 10 { 10 - len } else { 16 - len };
            let from = usize::from(code) << free;
            table[from..from + (1 << free)].fill(e);
        };
        for &(code, len, run, level) in list {
            set(code, len, Entry { len: len + 1, run, level });
        }
        set(end.0, end.1, Entry { len: end.1, run: RUN_END, level: 0 });
        set(ESCAPE.0, ESCAPE.1, Entry { len: ESCAPE.1, run: RUN_ESCAPE, level: 0 });
        t
    }

    #[inline(always)]
    pub fn peek(&self, b: &Bits) -> Entry {
        let next = b.peek(16) as usize;
        if next >= 512 {
            self.short[(next >> 6) & 1023]
        } else {
            self.long[next & 511]
        }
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
