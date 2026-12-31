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

const fn eight(books: [Book; 6]) -> [Book; 8] {
    let [a, b, c, d, e, f] = books;
    [a, b, c, d, e, f, exp(0), exp(0)]
}

/// The codebooks of runs and of levels less one, by the numbers in a pair.
pub static RUN: [Book; 8] = eight(RUNS);
pub static LEVEL: [Book; 8] = eight(LEVELS);

/// Bits looked at to find a run, a level and its sign in one step.
const LOOK: u32 = 10;
/// Pairs of codebooks: `run << 3 | level`, numbers from [`RUN_BOOK`] and [`LEVEL_BOOK`].
const PAIRS: usize = 64;

/// The pair of codebooks after a run and a level less one.
#[inline(always)]
pub fn pair_after(run: i32, level: i32) -> usize {
    usize::from(RUN_BOOK[run.clamp(0, 15) as usize]) << 3 | usize::from(LEVEL_BOOK[level.clamp(0, 15) as usize])
}

/// The pair at the start of a slice: after a run of 4 and a level of 2.
pub const FIRST_PAIR: usize = 2 << 3 | 1;

/// The short codewords of a run, a level and a sign together, for every pair of codebooks.
pub struct Together(Box<[u32; PAIRS << LOOK]>);

/// What a codeword of [`Together`] means.
#[derive(Clone, Copy)]
pub struct Step(u32);

impl Step {
    /// Bits of the three codewords, 0 if they are too long for the table.
    #[inline(always)]
    pub fn len(self) -> usize {
        (self.0 & 0xff) as usize
    }
    /// The pair of codebooks for the next step.
    #[inline(always)]
    pub fn next(self) -> usize {
        (self.0 >> 8 & 0xff) as usize
    }
    /// How far the coefficient is behind the last one.
    #[inline(always)]
    pub fn forward(self) -> usize {
        (self.0 >> 16 & 0xff) as usize
    }
    #[inline(always)]
    pub fn level(self) -> i32 {
        self.0 as i32 >> 24
    }
}

impl Together {
    pub fn get() -> &'static Together {
        static TABLE: std::sync::LazyLock<Together> = std::sync::LazyLock::new(Together::new);
        &TABLE
    }

    fn new() -> Together {
        let mut t = vec![0u32; PAIRS << LOOK];
        for (r, runs) in RUNS.iter().enumerate() {
            for (l, levels) in LEVELS.iter().enumerate() {
                for run in 0..64 {
                    let (a, a_len) = runs.code(run);
                    for level in 0..64 {
                        let (b, b_len) = levels.code(level);
                        let len = a_len + b_len + 1;
                        if len > LOOK {
                            continue;
                        }
                        for sign in 0..2 {
                            let code = (a << b_len | b) << 1 | sign;
                            let from = (r << 3 | l) << LOOK | (code << (LOOK - len)) as usize;
                            let n = level as i32 + 1;
                            let n = if sign == 1 { -n } else { n };
                            let next = pair_after(run as i32, level as i32) as u32;
                            t[from..from + (1 << (LOOK - len))]
                                .fill((n as u32) << 24 | (run + 1) << 16 | next << 8 | len);
                        }
                    }
                }
            }
        }
        Together(t.try_into().expect("size"))
    }

    /// Look at the highest bits of `word`.
    #[inline(always)]
    pub fn step(&self, pair: usize, word: u64) -> Step {
        Step(self.0[(pair << LOOK | (word >> (64 - LOOK)) as usize) & ((PAIRS << LOOK) - 1)])
    }
}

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
            for n in (0..3000).chain([8191, 16384, 20000]) {
                let (code, len) = b.code(n);
                let word = u64::from(code) << (64 - len);
                let l = b.levels[word.leading_zeros() as usize];
                assert_eq!((l.len, (word >> (64 - l.len)) as i32 + l.add), (len, n as i32));
            }
        }
    }

    #[test]
    fn three_codewords_at_once() {
        let t = Together::get();
        for pair in 0..PAIRS {
            let (r, l) = (pair >> 3, pair & 7);
            if r > 5 || l > 5 {
                continue;
            }
            for (run, level, sign) in (0..4000).map(|i| (i % 20, i / 20 % 20, i as u32 / 400 % 2)) {
                let ((a, a_len), (b, b_len)) = (RUN[r].code(run), LEVEL[l].code(level));
                let len = a_len + b_len + 1;
                let word = u64::from((a << b_len | b) << 1 | sign) << (64 - len);
                let s = t.step(pair, word | (1 << (64 - len)) - 1);
                if len > LOOK {
                    assert_eq!(s.len(), 0);
                    continue;
                }
                let n = level as i32 + 1;
                assert_eq!(
                    (s.len() as u32, s.forward() as u32, s.level()),
                    (len, run + 1, if sign == 1 { -n } else { n })
                );
                assert_eq!(s.next(), pair_after(run as i32, level as i32));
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
