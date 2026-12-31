//! The codes of RDD 36, 7.1.1: Golomb-Rice codes for small numbers which go over into
//! exponential Golomb codes for large ones.

/// A codebook. The number of leading zeros tells the length of a codeword, and what to add
/// to its value to get the number it stands for.
pub struct Book {
    pub levels: [Level; 32],
    /// Largest number of zeros of a Rice codeword, the order of the Rice code, and that of
    /// the exponential one.
    last_rice: u32,
    rice: u32,
    exp: u32,
}

#[derive(Clone, Copy)]
pub struct Level {
    pub add: i32,
    pub len: u32,
}

const fn combo(last_rice: u32, rice: u32, exp: u32) -> Book {
    let mut levels = [Level { add: 0, len: 0 }; 32];
    let mut q = 0;
    while q < 32 {
        levels[q as usize] = if q <= last_rice {
            Level { add: ((q << rice) as i32) - (1 << rice), len: q + 1 + rice }
        } else {
            let q = q - (last_rice + 1);
            let len = last_rice + 1 + 2 * q + exp + 1;
            // (longer ones exist in damaged streams only)
            let len = if len > 32 { 32 } else { len };
            Level { add: ((last_rice + 1) << rice) as i32 - (1 << exp), len }
        };
        q += 1;
    }
    Book { levels, last_rice, rice, exp }
}

/// The exponential Golomb code of order `k`, as a combination.
const fn exp(k: u32) -> Book {
    combo(0, k, k + 1)
}

impl Book {
    /// The codeword for `n`, and its length.
    pub const fn code(&self, n: u32) -> (u32, u32) {
        let most = (self.last_rice + 1) << self.rice;
        if n < most {
            (1 << self.rice | (n & ((1 << self.rice) - 1)), (n >> self.rice) + 1 + self.rice)
        } else {
            let v = n - most + (1 << self.exp);
            let bits = 32 - v.leading_zeros();
            (v, self.last_rice + 1 + 2 * bits - 1 - self.exp)
        }
    }
}

/// Of the first DC coefficient of a slice.
pub static FIRST_DC: Book = exp(5);

/// Of a DC difference, by the one before it (3 stands for all larger ones).
pub static DC: [Book; 4] = [exp(0), exp(1), combo(1, 2, 3), exp(3)];

/// Of a run of zeros, by the run before.
const RUNS: [Book; 6] = [combo(2, 0, 1), combo(1, 0, 1), exp(0), combo(1, 1, 2), exp(1), exp(2)];
/// Which of [`RUNS`], by the run before (15 stands for all longer ones).
pub const RUN_BOOK: [u8; 16] = [0, 0, 1, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5];

/// Of a level less one, by the one before.
const LEVELS: [Book; 6] = [combo(2, 0, 2), combo(1, 0, 1), combo(2, 0, 1), exp(0), exp(1), exp(2)];
/// Which of [`LEVELS`], by the one before (8 stands for all larger ones).
pub const LEVEL_BOOK: [u8; 16] = [0, 1, 2, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];

const fn spread(books: [Book; 6], which: [u8; 16]) -> [Book; 16] {
    let mut out = [const { exp(0) }; 16];
    let mut i = 0;
    while i < 16 {
        let b = &books[which[i] as usize];
        out[i] = combo(b.last_rice, b.rice, b.exp);
        i += 1;
    }
    out
}

/// Codebook of a run by the run before, limited to 15.
pub static RUN: [Book; 16] = spread(RUNS, RUN_BOOK);
/// Codebook of a level less one by the one before, limited to 15.
pub static LEVEL: [Book; 16] = spread(LEVELS, LEVEL_BOOK);

/// `S(n)` of 7.1.1.2.
#[inline(always)]
pub fn fold(n: i32) -> u32 {
    ((n << 1) ^ (n >> 31)) as u32
}

/// The inverse of [`fold`].
#[inline(always)]
pub fn unfold(s: i32) -> i32 {
    (s >> 1) ^ -(s & 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_of_the_specification() {
        // the first numbers of the exponential code of order 0
        let e = exp(0);
        assert_eq!([0, 1, 2, 3].map(|n| e.code(n)), [(1, 1), (2, 3), (3, 3), (4, 5)]);
        // Rice while there are up to two zeros, then exponential
        let c = combo(2, 0, 1);
        assert_eq!([0, 1, 2, 3, 4, 5].map(|n| c.code(n)), [(1, 1), (1, 2), (1, 3), (2, 5), (3, 5), (4, 7)]);
    }

    #[test]
    fn every_codeword_is_understood() {
        let books = DC.iter().chain(&RUN).chain(&LEVEL).chain([&FIRST_DC]);
        for b in books {
            for n in (0..3000).chain([8191, 16384, 40000]) {
                let (code, len) = b.code(n);
                let word = u64::from(code) << (64 - len);
                let l = b.levels[word.leading_zeros() as usize];
                assert_eq!((l.len, (word >> (64 - l.len)) as i32 + l.add), (len, n as i32));
            }
        }
    }

    #[test]
    fn signs() {
        // table 8
        assert_eq!([0, -1, 1, -2, 2, -3, 3].map(fold), [0, 1, 2, 3, 4, 5, 6]);
        assert!((-5000..5000).all(|n| unfold(fold(n) as i32) == n));
    }
}
