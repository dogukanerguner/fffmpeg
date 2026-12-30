//! The codes as tables to look things up in.
use super::tables::*;
use crate::bits::Bits;
use std::sync::LazyLock;

/// What starts with the first `N` bits: the symbol and the length of its code; length 0 where
/// there is none.
pub(super) struct Codes<const SIZE: usize>([(u8, u8); SIZE]);

impl<const SIZE: usize> Codes<SIZE> {
    const BITS: u32 = SIZE.trailing_zeros();

    fn new<'a>(codes: impl IntoIterator<Item = &'a str>) -> Codes<SIZE> {
        let mut t = [(0, 0); SIZE];
        for (symbol, code) in codes.into_iter().enumerate() {
            fill(&mut t, code, Self::BITS, (symbol as u8, code.len() as u8));
        }
        Codes(t)
    }

    #[inline(always)]
    pub fn read(&self, b: &mut Bits) -> Option<u32> {
        let (symbol, len) = self.0[b.peek(Self::BITS) as usize & (SIZE - 1)];
        b.skip(u32::from(len));
        (len > 0).then_some(u32::from(symbol))
    }
}

/// Every entry whose index begins with `code` becomes `v`.
fn fill<T: Copy>(t: &mut [T], code: &str, bits: u32, v: T) {
    let free = bits as usize - code.len();
    let from = usize::from_str_radix(code, 2).unwrap_or(0) << free;
    t[from..from + (1 << free)].fill(v);
}

/// A coefficient: how many places to go on (the zeros and one more) in the lowest byte, then the
/// level, 1 if it is the last one, and the length of the code with its sign. 0: none such.
pub(super) type Coefficient = u32;

pub(super) struct Coefficients {
    pub codes: [Coefficient; 4096],
    /// The highest level that has a code, by whether it is the last one and the zeros.
    pub most_level: [[u8; 64]; 2],
    /// The most zeros that have a code, by whether it is the last one and the level.
    pub most_run: [[u8; 64]; 2],
}

/// The code in front of what has none of its own.
pub(super) const ESCAPE: (u32, u32) = (0b0000011, 7);

impl Coefficients {
    fn new(codes: &[(&str, bool, u8, u8)]) -> Coefficients {
        let mut t = Coefficients { codes: [0; 4096], most_level: [[0; 64]; 2], most_run: [[0; 64]; 2] };
        for &(code, last, run, level) in codes {
            let v = u32::from(run) + 1 | u32::from(level) << 8 | u32::from(last) << 16 | (code.len() as u32 + 1) << 24;
            fill(&mut t.codes, code, 12, v);
            let (l, r, v) = (usize::from(last), usize::from(run), usize::from(level));
            t.most_level[l][r] = t.most_level[l][r].max(level);
            t.most_run[l][v] = t.most_run[l][v].max(run);
        }
        t
    }
}

pub(super) struct Tables {
    /// Of intra blocks, and of others.
    pub coefficients: [Coefficients; 2],
    pub kind_i: Codes<512>,
    pub kind_p: Codes<512>,
    pub luma: Codes<64>,
    pub dc: [Codes<4096>; 2],
    pub vector: Codes<8192>,
}

/// The symbol of the code for stuffing in `kind_i` and `kind_p`.
pub(super) const STUFFING: u32 = 0xff;

pub(super) static CODES: LazyLock<Tables> = LazyLock::new(|| {
    let mut t = Tables {
        coefficients: [Coefficients::new(&INTRA), Coefficients::new(&INTER)],
        kind_i: Codes::new(KIND_I),
        kind_p: Codes::new(KIND_P),
        luma: Codes::new(LUMA),
        dc: [Codes::new(DC_LUMA), Codes::new(DC_CHROMA)],
        vector: Codes::new(VECTOR),
    };
    for t in [&mut t.kind_i, &mut t.kind_p] {
        t.0[1] = (STUFFING as u8, 9);
    }
    t
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_code_begins_with_another() {
        let sets: [Vec<&str>; 8] = [
            INTRA.iter().map(|c| c.0).chain(["0000011"]).collect(),
            INTER.iter().map(|c| c.0).chain(["0000011"]).collect(),
            KIND_I.into_iter().chain(["000000001"]).collect(),
            KIND_P.into_iter().chain(["000000001"]).collect(),
            LUMA.to_vec(),
            DC_LUMA.to_vec(),
            DC_CHROMA.to_vec(),
            VECTOR.to_vec(),
        ];
        for set in sets {
            for (i, a) in set.iter().enumerate() {
                assert!(set.iter().enumerate().all(|(j, b)| i == j || !b.starts_with(a)), "{a}");
            }
        }
        // the codes for coefficients are the same ones
        let sorted = |t: &[(&'static str, bool, u8, u8)]| {
            let mut v: Vec<_> = t.iter().map(|c| c.0).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(sorted(&INTRA), sorted(&INTER));
    }
}
