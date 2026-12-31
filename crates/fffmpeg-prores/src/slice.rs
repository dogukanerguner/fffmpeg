//! Decoding of a slice (RDD 36, clause 7).
use crate::bits::BitReader;
use crate::header::{FrameHeader, Matrix, SCANS};
use crate::idct::{self, Depth};
use crate::vlc::{pair_after, unfold, Book, Together, DC, FIRST_DC, FIRST_PAIR, LEVEL, RUN};

/// Blocks of the largest slice.
const BLOCKS: usize = 32;

/// The coefficients of a component of a slice.
#[repr(align(64))]
struct Coeffs([i16; 64 * BLOCKS]);

/// What a thread needs to decode slices.
pub struct Work {
    coeffs: Box<Coeffs>,
    alpha: Vec<u16>,
}

impl Default for Work {
    fn default() -> Work {
        Work { coeffs: Box::new(Coeffs([0; 64 * BLOCKS])), alpha: Vec::new() }
    }
}

/// What the slices of a frame have in common.
pub struct Tables {
    /// Where the coefficients go, in the order they are coded; the block is transposed.
    scan: [u8; 64],
    /// The weights in that order.
    luma: [i32; 64],
    chroma: [i32; 64],
    full_chroma: bool,
    alpha_bits: u8,
    depth: &'static Depth,
    bits: u32,
    table: &'static Together,
}

impl Tables {
    pub fn new(h: &FrameHeader, bits: u32) -> Tables {
        let scan = &SCANS[usize::from(h.interlace != 0)];
        let ordered = |m: &Matrix| scan.map(|at| i32::from(m[usize::from(at)]));
        Tables {
            scan: scan.map(|at| at % 8 * 8 + at / 8),
            luma: ordered(&h.luma),
            chroma: ordered(&h.chroma),
            full_chroma: h.full_chroma,
            alpha_bits: h.alpha_bits,
            depth: if bits == 12 { &idct::BITS_12 } else { &idct::BITS_10 },
            bits,
            table: Together::get(),
        }
    }
}

/// The rows of a plane which a slice belongs to.
pub struct Target<'a> {
    pub data: &'a mut [u8],
    /// Bytes from one row of the picture to the next.
    pub stride: usize,
    /// Samples of a row, and rows.
    pub width: usize,
    pub height: usize,
}

/// Coefficients whose short codewords are read before the bits are loaded again.
const AT_A_TIME: usize = 5;

#[inline(always)]
fn symbol(word: &mut u64, book: &Book) -> (i32, usize) {
    // (more than 31 zeros are in damaged streams only)
    let level = &book.levels[(*word | 1 << 32).leading_zeros() as usize];
    let v = (*word >> (64 - level.len)) as i32;
    *word <<= level.len;
    (v.wrapping_add(level.add), level.len as usize)
}

/// Read the coefficients of `1 << log2` blocks and multiply them with their weights. The
/// buffer is zero before. False: the data is damaged.
///
/// `places` has for each coefficient, in the order they are coded, its weight and in the
/// lowest eight bits its place in the block.
#[inline(always)]
fn coefficients(data: &[u8], log2: u32, table: &Together, places: &[i32; 64], out: &mut [i16; 64 * BLOCKS]) -> bool {
    let blocks = 1usize << log2;
    let limit = blocks << 6;
    let mut r = BitReader::new(data);
    if !r.more() {
        return false;
    }
    let mut one = |book| {
        let (v, len) = symbol(&mut r.peek(), book);
        r.skip(len);
        unfold(v)
    };
    let scaled = |v: i32, w: i32| v.wrapping_mul(w) as i16;
    let weight = places[0] >> 8;
    let mut dc = one(&FIRST_DC);
    out[0] = scaled(dc, weight);
    let mut before = 3i32;
    for b in 1..blocks {
        let v = one(&DC[before.unsigned_abs().min(3) as usize]);
        before = if before < 0 { -v } else { v };
        dc = dc.wrapping_add(before);
        out[b << 6 & (64 * BLOCKS - 1)] = scaled(dc, weight);
    }
    let mut pair = FIRST_PAIR;
    let mut at = blocks - 1;
    while r.more() {
        let mut word = r.peek();
        for _ in 0..AT_A_TIME {
            let s = table.step(pair, word);
            let level;
            if s.len() != 0 {
                word <<= s.len();
                r.skip(s.len());
                at += s.forward();
                level = s.level();
                pair = s.next();
            } else {
                word = r.peek();
                let (run, a) = symbol(&mut word, &RUN[pair >> 3 & 7]);
                let (size, b) = symbol(&mut word, &LEVEL[pair & 7]);
                r.skip(a + b + 1);
                let sign = (word as i64 >> 63) as i32;
                at = at.wrapping_add(run as usize).wrapping_add(1);
                level = (size.wrapping_add(1) ^ sign) - sign;
                pair = pair_after(run, size);
                word = r.peek();
            }
            if at >= limit {
                return false;
            }
            let place = places[at >> log2 & 63];
            out[((at & (blocks - 1)) << 6 | (place & 63) as usize) & (64 * BLOCKS - 1)] = scaled(level, place >> 8);
            if !r.more() {
                break;
            }
        }
    }
    true
}

impl Tables {
    /// Decode a slice of `mbs` macroblocks, the first of them being number `at` of the row.
    /// What is damaged comes out as far as it was understood. False: something was.
    #[inline(always)]
    fn decode_inline(&self, work: &mut Work, data: &[u8], at: usize, mbs: usize, planes: &mut [Target]) -> bool {
        let header = data.first().map_or(0, |b| usize::from(b >> 3));
        let least = if self.alpha_bits != 0 { 8 } else { 6 };
        if header < least || data.len() < header {
            return false;
        }
        let quant = match i32::from(data[1]) {
            q @ 0..=128 => q.max(1),
            q => 128 + 4 * (q.min(224) - 128),
        };
        let size = |i: usize| usize::from(u16::from_be_bytes([data[i], data[i + 1]]));
        let rest = &data[header..];
        let y = size(2);
        let cb = y + size(4);
        let cr = if self.alpha_bits != 0 { cb + size(6) } else { rest.len() };
        let (Some(y), Some(cb), Some(cr), Some(alpha)) =
            (rest.get(..y), rest.get(y..cb), rest.get(cb..cr), rest.get(cr..))
        else {
            return false;
        };
        let log2 = mbs.trailing_zeros();
        let mut fine = true;
        for (i, data) in [y, cb, cr].into_iter().enumerate() {
            let halved = i > 0 && !self.full_chroma;
            let log2 = log2 + if halved { 1 } else { 2 };
            let weights = if i == 0 { &self.luma } else { &self.chroma };
            let places = std::array::from_fn(|n| (weights[n] * quant) << 8 | i32::from(self.scan[n]));
            work.coeffs.0[..64 << log2].fill(0);
            fine &= coefficients(data, log2, self.table, &places, &mut work.coeffs.0);
            let coeffs = &work.coeffs.0[..64 << log2];
            let to = &mut planes[i];
            let across = if halved { 8 } else { 16 };
            for (b, block) in coeffs.as_chunks::<64>().0.iter().enumerate() {
                // figures 6 to 8: luma goes across first, chroma down
                let (mb, x, y) = match (i, halved) {
                    (0, _) => (b / 4, b % 2, b / 2 % 2),
                    (_, true) => (b / 2, 0, b % 2),
                    (_, false) => (b / 4, b / 2 % 2, b % 2),
                };
                let (x, y) = ((at + mb) * across + x * 8, y * 8);
                if x + 8 <= to.width && y + 8 <= to.height {
                    idct::block(block, self.depth, &mut to.data[y * to.stride + x * 2..], to.stride);
                } else if x < to.width && y < to.height {
                    let mut whole = [0; 128];
                    idct::block(block, self.depth, &mut whole, 16);
                    let n = (to.width - x).min(8) * 2;
                    for (row, from) in whole.chunks_exact(16).take(to.height - y).enumerate() {
                        to.data[(y + row) * to.stride + x * 2..][..n].copy_from_slice(&from[..n]);
                    }
                }
            }
        }
        if self.alpha_bits != 0 {
            if let Some(to) = planes.get_mut(3) {
                let width = mbs * 16;
                work.alpha.clear();
                let n = width * to.height;
                fine &= alpha_values(alpha, self.alpha_bits, self.bits, n, &mut work.alpha);
                work.alpha.resize(n, ((1u32 << self.bits) - 1) as u16);
                let x = at * 16;
                for (row, from) in work.alpha.chunks_exact(width).enumerate() {
                    let n = width.min(to.width - x);
                    let to = &mut to.data[row * to.stride + x * 2..][..n * 2];
                    for (to, v) in to.chunks_exact_mut(2).zip(from) {
                        to.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        fine
    }

    pub fn decode(&self, work: &mut Work, data: &[u8], at: usize, mbs: usize, planes: &mut [Target]) -> bool {
        self.decode_inline(work, data, at, mbs, planes)
    }
}

/// Read `n` alpha values (7.1.2) and convert them to samples of `bits` bits.
fn alpha_values(data: &[u8], coded: u8, bits: u32, n: usize, out: &mut Vec<u16>) -> bool {
    let coded = u32::from(coded);
    let mask = (1i32 << coded) - 1;
    // codes for small differences have so many bits behind the first
    let small = if coded == 8 { 4 } else { 7 };
    let sample = |v: i32| -> u16 {
        if coded == 16 {
            (v >> (16 - bits)) as u16
        } else {
            (v << (bits - 8) | v >> (16 - bits)) as u16
        }
    };
    let mut r = BitReader::new(data);
    let mut value = -1i32;
    while out.len() < n {
        // The last codeword can end in zeros, or be nothing else (a difference of +1).
        if !r.inside() {
            return false;
        }
        let mut word = r.peek();
        let mut take = |len: u32| {
            let v = (word >> (64 - len)) as i32;
            word <<= len;
            r.skip(len as usize);
            v
        };
        let difference = if take(1) == 1 {
            take(coded)
        } else {
            let v = take(small);
            let d = (v >> 1) + 1;
            if v & 1 != 0 {
                -d
            } else {
                d
            }
        };
        value = value.wrapping_add(difference) & mask;
        let run = if take(1) == 1 {
            1
        } else {
            match take(4) {
                0 => take(11) + 1,
                v => v + 1,
            }
        };
        let run = (run as usize).min(n - out.len());
        out.resize(out.len() + run, sample(value));
    }
    true
}
