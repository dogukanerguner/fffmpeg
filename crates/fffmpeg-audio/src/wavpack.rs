//! WavPack (version 4 streams): lossless codec and file format, from the published description
//! of the format.
//!
//! A file is a chain of blocks of one or two channels. A block has a 32-byte header, the state
//! of the predictors and of the entropy coder at its start (so that it can be decoded alone),
//! and the coded samples: a few passes of adaptive prediction with one weight each, then an
//! adaptive Golomb code with three medians.
//!
//! The decoder takes all lossless streams: 8 to 32 bits, float, any number of channels. Hybrid
//! (lossy) and DSD streams are refused.
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecId, CodecParameters, Decoder, Demuxer, Encoder, EncoderConfig, Error, Frame,
    Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Rational, Result, SampleFormat, Stream,
};
use std::collections::VecDeque;

const HEADER: usize = 32;
const VERSION: u16 = 0x410;
/// Larger blocks than this are damage.
const MAX_SAMPLES: u32 = 1 << 20;
const MAX_CHANNELS: usize = 64;

const RATES: [u32; 15] =
    [6000, 8000, 9600, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000, 192_000];

// header flags
const BYTES: u32 = 3;
const MONO: u32 = 1 << 2;
const HYBRID: u32 = 1 << 3;
const JOINT: u32 = 1 << 4;
const CROSS: u32 = 1 << 5;
const FLOAT: u32 = 1 << 7;
const INT32: u32 = 1 << 8;
const INITIAL: u32 = 1 << 11;
const FINAL: u32 = 1 << 12;
const FALSE_STEREO: u32 = 1 << 30;
const DSD: u32 = 1 << 31;

// sub-blocks
const ID_TERMS: u8 = 0x02;
const ID_WEIGHTS: u8 = 0x03;
const ID_SAMPLES: u8 = 0x04;
const ID_ENTROPY: u8 = 0x05;
const ID_FLOAT: u8 = 0x08;
const ID_INT32: u8 = 0x09;
const ID_WORDS: u8 = 0x0a;
const ID_EXTRA: u8 = 0x0c;
const ID_CHANNELS: u8 = 0x0d;
const ID_RATE: u8 = 0x27;

// float_flags
const SHIFT_ONES: u8 = 1;
const SHIFT_SAME: u8 = 2;
const SHIFT_SENT: u8 = 4;
const ZEROS_SENT: u8 = 8;
const NEG_ZEROS: u8 = 0x10;
const EXCEPTIONS: u8 = 0x20;

fn le32(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]])
}

#[derive(Clone, Copy, Debug, Default)]
struct BlockHeader {
    /// Size of the whole block.
    size: usize,
    total: u64,
    samples: u32,
    flags: u32,
    crc: u32,
}

impl BlockHeader {
    fn parse(d: &[u8]) -> Option<BlockHeader> {
        if d.len() < HEADER || &d[..4] != b"wvpk" {
            return None;
        }
        let version = u16::from_le_bytes([d[8], d[9]]);
        let size = le32(d, 4) as usize + 8;
        if !(0x402..=0x410).contains(&version) || !(HEADER..=1 << 25).contains(&size) || !size.is_multiple_of(2) {
            return None;
        }
        let total = match le32(d, 12) {
            u32::MAX => 0,
            n => n as u64 | (d[11] as u64) << 32,
        };
        Some(BlockHeader { size, total, samples: le32(d, 20), flags: le32(d, 24), crc: le32(d, 28) })
    }

    fn channels(&self) -> usize {
        if self.flags & MONO != 0 {
            1
        } else {
            2
        }
    }

    fn sample_fmt(&self) -> SampleFormat {
        match self.flags & BYTES {
            _ if self.flags & FLOAT != 0 => SampleFormat::F32,
            0 | 1 => SampleFormat::S16,
            _ => SampleFormat::S32,
        }
    }

    fn rate(&self) -> Option<u32> {
        RATES.get((self.flags >> 23 & 15) as usize).copied()
    }
}

/// The sub-blocks behind a block's header: `(id, data)`.
fn sub_blocks(mut d: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    std::iter::from_fn(move || {
        let (&id, rest) = d.split_first()?;
        let (words, rest) = if id & 0x80 != 0 {
            let (n, rest) = rest.split_at_checked(3)?;
            (n[0] as usize | (n[1] as usize) << 8 | (n[2] as usize) << 16, rest)
        } else {
            let (n, rest) = rest.split_at_checked(1)?;
            (n[0] as usize, rest)
        };
        let (data, rest) = rest.split_at_checked(2 * words)?;
        d = rest;
        let odd = (id & 0x40 != 0 && words > 0) as usize;
        Some((id & 0x3f, &data[..data.len() - odd]))
    })
}

fn put_sub_block(out: &mut Vec<u8>, id: u8, data: &[u8]) {
    let words = data.len().div_ceil(2);
    let id = id | if !data.len().is_multiple_of(2) { 0x40 } else { 0 };
    if words > 255 {
        out.push(id | 0x80);
        out.extend_from_slice(&(words as u32).to_le_bytes()[..3]);
    } else {
        out.extend([id, words as u8]);
    }
    out.extend_from_slice(data);
    if !data.len().is_multiple_of(2) {
        out.push(0);
    }
}

// ---------------------------------------------------------------------------------------
// numbers in the block state
// ---------------------------------------------------------------------------------------

/// `256 * log2(1 + i / 256)` and `256 * 2^(i / 256) - 256`.
struct Logs {
    log: [u8; 256],
    exp: [u8; 256],
}

fn logs() -> &'static Logs {
    static T: std::sync::OnceLock<Logs> = std::sync::OnceLock::new();
    T.get_or_init(|| Logs {
        log: std::array::from_fn(|i| (256.0 * (1.0 + i as f64 / 256.0).log2()).round() as u8),
        exp: std::array::from_fn(|i| (256.0 * (i as f64 / 256.0).exp2() - 256.0).round() as u8),
    })
}

/// Logarithm with eight fractional bits, with the sign of the value.
fn log2s(v: i32) -> i16 {
    let a = v.unsigned_abs();
    let a = a.saturating_add(a >> 9);
    let bits = 32 - a.leading_zeros();
    let mantissa = if bits <= 9 { a << (9 - bits) } else { a >> (bits - 9) };
    let l = (bits << 8) as i16 + if a == 0 { 0 } else { logs().log[(mantissa & 0xff) as usize] as i16 };
    if v < 0 {
        -l
    } else {
        l
    }
}

fn exp2s(l: i16) -> i32 {
    let a = l.unsigned_abs() as u32;
    let mantissa = logs().exp[(a & 0xff) as usize] as u32 | 0x100;
    let e = a >> 8;
    let v = if e <= 9 { mantissa >> (9 - e) } else { mantissa.checked_shl(e - 9).unwrap_or(0) } as i32;
    if l < 0 {
        v.wrapping_neg()
    } else {
        v
    }
}

fn store_weight(w: i32) -> i8 {
    let mut w = w.clamp(-1024, 1024);
    if w > 0 {
        w -= (w + 64) >> 7;
    }
    ((w + 4) >> 3) as i8
}

fn restore_weight(w: i8) -> i32 {
    let w = (w as i32) << 3;
    if w > 0 {
        w + ((w + 64) >> 7)
    } else {
        w
    }
}

// ---------------------------------------------------------------------------------------
// prediction
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct Pass {
    term: i32,
    delta: i32,
    weight: [i32; 2],
    past: [[i32; 8]; 2],
}

#[inline(always)]
fn apply(w: i32, s: i32) -> i32 {
    ((w as i64 * s as i64 + 512) >> 10) as i32
}

#[inline(always)]
fn adapt(w: &mut i32, delta: i32, source: i32, result: i32) {
    if source != 0 && result != 0 {
        *w += if (source ^ result) < 0 { -delta } else { delta };
    }
}

#[inline(always)]
fn adapt_clipped(w: &mut i32, delta: i32, source: i32, result: i32) {
    adapt(w, delta, source, result);
    *w = (*w).clamp(-1024, 1024);
}

impl Pass {
    /// Predict channel `c` from its own past; `DECODE`: turn residuals into values.
    fn own<const DECODE: bool>(&mut self, c: usize, x: &mut [i32]) {
        let (delta, mut w, mut past) = (self.delta, self.weight[c], self.past[c]);
        let step = |v: &mut i32, sam: i32, w: &mut i32| -> i32 {
            let p = apply(*w, sam);
            let (value, residual) = if DECODE { (v.wrapping_add(p), *v) } else { (*v, v.wrapping_sub(p)) };
            adapt(w, delta, sam, residual);
            *v = if DECODE { value } else { residual };
            value
        };
        match self.term {
            17 | 18 => {
                let (mut a, mut b) = (past[0], past[1]);
                for v in x {
                    let sam = if self.term == 17 {
                        a.wrapping_mul(2).wrapping_sub(b)
                    } else {
                        a.wrapping_add(a.wrapping_sub(b) >> 1)
                    };
                    b = a;
                    a = step(v, sam, &mut w);
                }
                (past[0], past[1]) = (a, b);
            }
            term => {
                let term = (term as usize).clamp(1, 8);
                let n = x.len();
                for (i, v) in x.iter_mut().enumerate() {
                    let sam = past[i & 7];
                    past[(i + term) & 7] = step(v, sam, &mut w);
                }
                past.rotate_left(n & 7);
            }
        }
        (self.weight[c], self.past[c]) = (w, past);
    }

    /// Predict each channel of a pair from the other one.
    fn cross<const DECODE: bool>(&mut self, l: &mut [i32], r: &mut [i32]) {
        let delta = self.delta;
        let [wa, wb] = &mut self.weight;
        let (mut pa, mut pb) = (self.past[0][0], self.past[1][0]);
        let step = |v: &mut i32, sam: i32, w: &mut i32| -> i32 {
            let p = apply(*w, sam);
            let (value, residual) = if DECODE { (v.wrapping_add(p), *v) } else { (*v, v.wrapping_sub(p)) };
            adapt_clipped(w, delta, sam, residual);
            *v = if DECODE { value } else { residual };
            value
        };
        for (l, r) in l.iter_mut().zip(r) {
            match self.term {
                -1 => {
                    let left = step(l, pa, wa);
                    pa = step(r, left, wb);
                }
                -2 => {
                    let right = step(r, pb, wb);
                    pb = step(l, right, wa);
                }
                _ => {
                    let left = step(l, pa, wa);
                    pa = step(r, pb, wb);
                    pb = left;
                }
            }
        }
        (self.past[0][0], self.past[1][0]) = (pa, pb);
    }

    fn run<const DECODE: bool>(&mut self, x: &mut [Vec<i32>]) {
        match x {
            [l, r] if self.term < 0 => self.cross::<DECODE>(l, r),
            _ => x.iter_mut().enumerate().for_each(|(c, x)| self.own::<DECODE>(c, x)),
        }
    }

    /// How many past values of a channel are part of the state.
    fn depth(&self) -> usize {
        match self.term {
            17 | 18 => 2,
            1..=8 => self.term as usize,
            _ => 1,
        }
    }
}

// ---------------------------------------------------------------------------------------
// entropy coder
// ---------------------------------------------------------------------------------------

/// Bits from the lowest one up.
#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    #[inline]
    fn put(&mut self, v: u32, n: u32) {
        debug_assert!(n <= 32 && (n == 32 || v >> n == 0));
        self.acc |= (v as u64) << self.n;
        self.n += n;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// `n` ones and a zero.
    fn ones(&mut self, n: u32) {
        self.put((1 << n) - 1, n + 1);
    }
    /// A number, by the count of its bits.
    fn number(&mut self, mut v: u32) {
        self.ones(32 - v.leading_zeros());
        while v > 1 {
            self.put(v & 1, 1);
            v >>= 1;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            let n = 8 - self.n;
            self.put((1 << n) - 1, n);
        }
        if !self.out.len().is_multiple_of(2) {
            self.out.push(0xff);
        }
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    acc: u64,
    n: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> BitReader<'a> {
        BitReader { data, acc: 0, n: 0 }
    }
    #[inline]
    fn fill(&mut self) {
        while self.n <= 56 {
            let Some((b, rest)) = self.data.split_first() else { return };
            self.acc |= (*b as u64) << self.n;
            self.n += 8;
            self.data = rest;
        }
    }
    #[inline]
    fn get(&mut self, n: u32) -> Result<u32> {
        if self.n < n {
            self.fill();
            if self.n < n {
                return Err(Error::invalid("wavpack: block cut short"));
            }
        }
        let v = self.acc & ((1u64 << n) - 1);
        self.acc >>= n;
        self.n -= n;
        Ok(v as u32)
    }
    /// Ones in front of the next zero, at most `limit`.
    #[inline]
    fn ones(&mut self, limit: u32) -> Result<u32> {
        self.fill();
        let run = self.acc.trailing_ones();
        if run >= self.n || run > limit {
            return Err(Error::invalid("wavpack: damaged block"));
        }
        self.acc >>= run + 1;
        self.n -= run + 1;
        Ok(run)
    }
    fn number(&mut self) -> Result<u32> {
        let bits = self.ones(32)?;
        if bits < 2 {
            return Ok(bits);
        }
        let mut v = 1u32 << (bits - 1);
        for i in 0..bits - 1 {
            v |= self.get(1)? << i;
        }
        Ok(v)
    }
}

/// Three adaptive medians split the magnitudes of a channel into ranges.
#[derive(Clone, Copy, Debug, Default)]
struct Medians([u32; 3]);

impl Medians {
    #[inline(always)]
    fn get(&self, i: usize) -> u32 {
        (self.0[i] >> 4) + 1
    }
    #[inline(always)]
    fn grow(&mut self, i: usize) {
        let d = 128 >> i;
        self.0[i] = self.0[i].wrapping_add((self.0[i] / d + 1) * 5);
    }
    #[inline(always)]
    fn shrink(&mut self, i: usize) {
        let d = 128 >> i;
        self.0[i] -= (self.0[i] + d - 2) / d * 2;
    }
}

/// Magnitudes above this many ranges are written as numbers.
const LONG: u32 = 16;

struct WordWriter {
    w: BitWriter,
    /// Silent values not written yet.
    zeros: u32,
    ones: u32,
    /// The unary part of the last value ended in a zero that the next one can take over.
    zero: bool,
    pending: (u64, u32),
}

impl WordWriter {
    fn flush(&mut self) {
        if self.zeros > 0 {
            self.w.number(self.zeros);
            self.zeros = 0;
        }
        if self.ones >= LONG {
            self.w.ones(LONG);
            self.w.number(self.ones - LONG);
            self.zero = false;
        } else if self.ones > 0 {
            self.w.put((1 << self.ones) - 1, self.ones);
        }
        self.ones = 0;
        if self.zero {
            self.w.put(0, 1);
            self.zero = false;
        }
        let (v, n) = std::mem::take(&mut self.pending);
        let low = n.min(32);
        self.w.put((v & ((1u64 << low) - 1)) as u32, low);
        self.w.put((v >> low) as u32, n - low);
    }

    #[inline]
    fn put(&mut self, medians: &mut [Medians; 2], c: usize, v: i32) {
        if medians[0].0[0] < 2 && medians[1].0[0] < 2 && !self.zero {
            if self.zeros > 0 {
                if v == 0 {
                    self.zeros += 1;
                    return;
                }
                self.flush();
            } else if v != 0 {
                self.w.put(0, 1);
            } else {
                *medians = [Medians::default(); 2];
                self.zeros = 1;
                return;
            }
        }
        let m = &mut medians[c];
        let magnitude = if v < 0 { !v } else { v } as u32;
        let (ones, low, range) = m.split(magnitude);
        if self.zero {
            self.ones += (ones > 0) as u32;
            self.flush();
            self.zero = ones > 0;
            if ones > 0 {
                self.ones = 2 * (ones - 1);
            }
        } else {
            self.zero = true;
            self.ones = 2 * ones;
        }
        if range > 0 {
            let bits = 32 - range.leading_zeros();
            let short = ((1u64 << bits) - range as u64 - 1) as u32;
            let code = magnitude - low;
            if code < short {
                self.append(code as u64, bits - 1);
            } else {
                let code = code as u64 + short as u64;
                self.append(code >> 1 | (code & 1) << (bits - 1), bits);
            }
        }
        self.append((v < 0) as u64, 1);
        if !self.zero {
            self.flush();
        }
    }

    fn append(&mut self, v: u64, n: u32) {
        self.pending.0 |= v << self.pending.1;
        self.pending.1 += n;
    }
}

impl Medians {
    /// Which range a magnitude is in, where that starts and how large its offsets get.
    #[inline(always)]
    fn split(&mut self, v: u32) -> (u32, u32, u32) {
        let mut low = 0;
        for i in 0..2 {
            let m = self.get(i);
            if v - low < m {
                self.shrink(i);
                return (i as u32, low, m - 1);
            }
            low += m;
            self.grow(i);
        }
        let m = self.get(2);
        let n = (v - low) / m;
        if n == 0 {
            self.shrink(2);
        } else {
            self.grow(2);
        }
        (2 + n, low + n * m, m - 1)
    }

    /// The same from the number of the range.
    #[inline(always)]
    fn range(&mut self, ones: u32) -> (u32, u32) {
        let mut low = 0u32;
        for i in 0..2 {
            let m = self.get(i);
            if ones == i as u32 {
                self.shrink(i);
                return (low, m - 1);
            }
            low = low.wrapping_add(m);
            self.grow(i);
        }
        let m = self.get(2);
        if ones == 2 {
            self.shrink(2);
        } else {
            self.grow(2);
        }
        (low.wrapping_add((ones - 2).wrapping_mul(m)), m - 1)
    }
}

/// Code interleaved channels.
fn write_words(x: &[Vec<i32>], medians: &mut [Medians; 2]) -> Vec<u8> {
    let mut w = WordWriter { w: BitWriter::default(), zeros: 0, ones: 0, zero: false, pending: (0, 0) };
    match x {
        [l, r] => {
            for (&l, &r) in l.iter().zip(r) {
                w.put(medians, 0, l);
                w.put(medians, 1, r);
            }
        }
        _ => x[0].iter().for_each(|&v| w.put(medians, 0, v)),
    }
    w.flush();
    w.w.finish()
}

fn read_words(data: &[u8], channels: usize, samples: usize, medians: &mut [Medians; 2]) -> Result<Vec<Vec<i32>>> {
    let mut r = BitReader::new(data);
    let mut out = vec![vec![0i32; samples]; channels];
    let (mut zeros, mut held_one, mut held_zero) = (0u32, false, false);
    for i in 0..samples * channels {
        let c = i % channels;
        if medians[0].0[0] < 2 && medians[1].0[0] < 2 && !held_zero && !held_one {
            if zeros > 0 {
                zeros -= 1;
                if zeros > 0 {
                    continue;
                }
            } else {
                zeros = r.number()?;
                if zeros > 0 {
                    *medians = [Medians::default(); 2];
                    continue;
                }
            }
        }
        let ones = if held_zero {
            held_zero = false;
            0
        } else {
            let mut n = r.ones(LONG)?;
            if n == LONG {
                n = r.number()?.checked_add(LONG).ok_or_else(|| Error::invalid("wavpack: damaged block"))?;
            }
            let more = held_one as u32;
            held_one = n & 1 != 0;
            held_zero = !held_one;
            n / 2 + more
        };
        let (low, range) = medians[c].range(ones);
        let mut v = low;
        if range > 0 {
            let bits = 32 - range.leading_zeros();
            let short = ((1u64 << bits) - range as u64 - 1) as u32;
            let mut code = r.get(bits - 1)?;
            if code >= short {
                code = (code << 1).wrapping_sub(short).wrapping_add(r.get(1)?);
            }
            v = v.wrapping_add(code);
        }
        out[c][i / channels] = if r.get(1)? != 0 { !v } else { v } as i32;
    }
    Ok(out)
}

fn checksum(x: &[Vec<i32>]) -> u32 {
    let step = |c: u32, v: i32| c.wrapping_mul(3).wrapping_add(v as u32);
    match x {
        [l, r] => l.iter().zip(r).fold(!0, |c, (&l, &r)| step(step(c, l), r)),
        _ => x[0].iter().fold(!0, |c, &v| step(c, v)),
    }
}

/// The checksum of the whole integers whose low bits are sent apart.
fn wide_checksum(c: u32, v: i32) -> u32 {
    let v = v as u32;
    c.wrapping_mul(9).wrapping_add((v & 0xffff) * 3).wrapping_add(v >> 16)
}

fn float_checksum(c: u32, bits: u32) -> u32 {
    let (sign, exponent, mantissa) = (bits >> 31, bits >> 23 & 0xff, bits & 0x7f_ffff);
    c.wrapping_mul(27).wrapping_add(mantissa * 9).wrapping_add(exponent * 3).wrapping_add(sign)
}

// ---------------------------------------------------------------------------------------
// float samples as integers
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FloatInfo {
    flags: u8,
    /// Zero bits taken off all integers.
    shift: u8,
    max_exp: u8,
    norm_exp: u8,
}

impl FloatInfo {
    /// Integers of 24 bits with the exponent of the largest value.
    fn split(x: &[Vec<f32>]) -> (FloatInfo, Vec<Vec<i32>>) {
        let bits = || x.iter().flatten().map(|v| v.to_bits());
        let max_exp = bits().map(|b| b >> 23 & 0xff).filter(|&e| e != 255).max().unwrap_or(0);
        let mut info = FloatInfo { flags: 0, shift: 0, max_exp: max_exp as u8, norm_exp: 127 };
        let (mut zeros, mut ones, mut both, mut all) = (false, false, false, 0);
        for b in bits() {
            let (v, shift) = info.integer(b);
            if b >> 23 & 0xff == 255 {
                info.flags |= EXCEPTIONS;
            }
            if v == 0 {
                if b & 0x7fff_ffff != 0 {
                    info.flags |= ZEROS_SENT;
                } else if b >> 31 != 0 {
                    info.flags |= NEG_ZEROS;
                }
            } else if shift > 0 {
                let mask = (1 << shift) - 1;
                let low = info.mantissa(b) & mask;
                zeros |= low == 0;
                ones |= low == mask;
                both |= low != 0 && low != mask;
            }
            all |= v;
        }
        if both {
            info.flags |= SHIFT_SENT;
        } else if ones && !zeros {
            info.flags |= SHIFT_ONES;
        } else if ones {
            info.flags |= SHIFT_SAME;
        } else if all != 0 {
            info.shift = all.trailing_zeros() as u8;
        }
        let value = |v: &f32| {
            let i = (info.integer(v.to_bits()).0 >> info.shift) as i32;
            if v.is_sign_negative() {
                -i
            } else {
                i
            }
        };
        let ints = x.iter().map(|x| x.iter().map(value).collect()).collect();
        (info, ints)
    }

    fn mantissa(&self, bits: u32) -> u32 {
        bits & 0x7f_ffff | if bits >> 23 & 0xff != 0 { 0x80_0000 } else { 0 }
    }

    /// The magnitude and how many bits it lost.
    fn integer(&self, bits: u32) -> (u32, u32) {
        let shift = match bits >> 23 & 0xff {
            255 => return (0x100_0000, 0),
            0 => (self.max_exp as u32).saturating_sub(1),
            e => self.max_exp as u32 - e,
        };
        (self.mantissa(bits).checked_shr(shift).unwrap_or(0), shift)
    }

    /// Anything lost has to be sent.
    fn lossy(&self) -> bool {
        self.flags & (EXCEPTIONS | ZEROS_SENT | SHIFT_SENT | SHIFT_SAME | NEG_ZEROS) != 0
    }

    /// Write what the integers do not tell; returns the checksum.
    fn send(&self, x: &[Vec<f32>], w: &mut BitWriter) -> u32 {
        let mut crc = !0;
        for i in 0..x[0].len() {
            for x in x {
                let b = x[i].to_bits();
                let (v, shift) = self.integer(b);
                if b >> 23 & 0xff == 255 {
                    if b & 0x7f_ffff != 0 {
                        w.put(1, 1);
                        w.put(b & 0x7f_ffff, 23);
                    } else {
                        w.put(0, 1);
                    }
                } else if v == 0 {
                    if self.flags & ZEROS_SENT != 0 {
                        if b & 0x7fff_ffff != 0 {
                            w.put(1, 1);
                            w.put(b & 0x7f_ffff, 23);
                            if self.max_exp >= 25 {
                                w.put(b >> 23 & 0xff, 8);
                            }
                            w.put(b >> 31, 1);
                        } else {
                            w.put(0, 1);
                            if self.flags & NEG_ZEROS != 0 {
                                w.put(b >> 31, 1);
                            }
                        }
                    } else if self.flags & NEG_ZEROS != 0 {
                        w.put(b >> 31, 1);
                    }
                } else if shift > 0 {
                    let low = self.mantissa(b) & ((1 << shift) - 1);
                    if self.flags & SHIFT_SENT != 0 {
                        w.put(low, shift);
                    } else if self.flags & SHIFT_SAME != 0 {
                        w.put(low & 1, 1);
                    }
                }
                crc = float_checksum(crc, b);
            }
        }
        crc
    }

    /// The bits of the value of an integer. `r`: what was sent apart, if it is there.
    fn join(&self, v: i32, r: &mut Option<BitReader>) -> Result<u32> {
        let mut get = |n: u32| match r {
            Some(r) => r.get(n),
            None => Ok(0),
        };
        let sign = ((v < 0) as u32) << 31;
        let mut m = v.unsigned_abs().checked_shl(self.shift as u32).unwrap_or(0);
        if m == 0 {
            if self.flags & ZEROS_SENT != 0 && get(1)? != 0 {
                let mantissa = get(23)?;
                let exponent = if self.max_exp >= 25 { get(8)? } else { 0 };
                return Ok(get(1)? << 31 | exponent << 23 | mantissa);
            }
            return Ok(if self.flags & NEG_ZEROS != 0 { get(1)? << 31 } else { 0 });
        }
        if self.flags & EXCEPTIONS != 0 && m == 0x100_0000 {
            let mantissa = if get(1)? != 0 { get(23)? } else { 0 };
            return Ok(sign | 0xff << 23 | mantissa);
        }
        let mut exp = self.max_exp as u32;
        while m >= 0x100_0000 {
            m >>= 1;
            exp += 1;
        }
        let mut shift = 0;
        if exp > 0 {
            while m & 0x80_0000 == 0 {
                exp -= 1;
                if exp == 0 {
                    break;
                }
                shift += 1;
                m <<= 1;
            }
        }
        if shift > 0 {
            let mask = (1u32 << shift) - 1;
            if self.flags & SHIFT_ONES != 0 || self.flags & SHIFT_SAME != 0 && get(1)? != 0 {
                m |= mask;
            } else if self.flags & SHIFT_SENT != 0 {
                m |= get(shift)?;
            }
        }
        Ok(sign | exp.min(255) << 23 | m & 0x7f_ffff)
    }
}

// ---------------------------------------------------------------------------------------
// encoder
// ---------------------------------------------------------------------------------------

/// The predictors of the fast levels; the slower ones search for each block.
const FAST: &[i32] = &[18, 17, -1, 3, 2];

/// The state that goes from block to block of a channel pair.
#[derive(Clone)]
struct Coder {
    /// Input channels.
    from: Vec<usize>,
    passes: Vec<Pass>,
    medians: [Medians; 2],
    started: bool,
}

impl Coder {
    fn new(from: Vec<usize>, terms: &[i32]) -> Coder {
        let pair = from.len() == 2;
        let terms = terms.iter().filter(|&&t| t > 0 || pair);
        let passes = terms.map(|&term| Pass { term, delta: 2, ..Pass::default() }).collect();
        Coder { from, passes, medians: [Medians::default(); 2], started: false }
    }

    /// Write the state and go on with what a reader gets from it.
    fn put_state(&mut self, out: &mut Vec<u8>, channels: usize) {
        let mut terms = Vec::new();
        let mut weights = Vec::new();
        let mut samples = Vec::new();
        for p in &mut self.passes {
            terms.push(((p.term + 5) & 0x1f) as u8 | (p.delta as u8) << 5);
            for w in &mut p.weight[..channels] {
                let s = store_weight(*w);
                *w = restore_weight(s);
                weights.push(s as u8);
            }
            let depth = p.depth();
            let mut put = |v: &mut i32| {
                let l = log2s(*v);
                *v = exp2s(l);
                samples.extend_from_slice(&l.to_le_bytes());
            };
            if p.term > 8 {
                for past in &mut p.past[..channels] {
                    past[..depth].iter_mut().for_each(&mut put);
                }
            } else {
                for i in 0..depth {
                    for past in &mut p.past[..channels] {
                        put(&mut past[i]);
                    }
                }
            }
        }
        put_sub_block(out, ID_TERMS, &terms);
        put_sub_block(out, ID_WEIGHTS, &weights);
        put_sub_block(out, ID_SAMPLES, &samples);
        let mut entropy = Vec::new();
        for m in &mut self.medians[..channels] {
            for m in &mut m.0 {
                let l = log2s(*m as i32);
                *m = exp2s(l) as u32;
                entropy.extend_from_slice(&l.to_le_bytes());
            }
        }
        put_sub_block(out, ID_ENTROPY, &entropy);
    }

    /// Choose the predictors for a block, at most `most`: try every one on what the best
    /// few chains so far leave of its start.
    fn search(&mut self, x: &[Vec<i32>], most: usize) {
        const KEEP: usize = 3;
        type Chain = (u64, Vec<Pass>, Vec<Vec<i32>>);
        let head: Vec<Vec<i32>> = x.iter().map(|x| x[..x.len().min(6000)].to_vec()).collect();
        let mut chains: Vec<Chain> = vec![(cost(&head), Vec::new(), head.clone())];
        let mut best = (u64::MAX, Vec::new());
        let mut consider = |passes: Vec<Pass>, y: &[Vec<i32>]| {
            let size = write_words(y, &mut [Medians::default(); 2]).len() as u64;
            if size < best.0 {
                best = (size, passes);
            }
        };
        let mut fixed = Coder::new(self.from[..x.len()].to_vec(), FAST);
        fixed.warm_up(&head);
        let (passes, mut y) = (fixed.passes.clone(), head);
        fixed.passes.iter_mut().for_each(|p| p.run::<false>(&mut y));
        consider(passes, &y);
        for _ in 0..most {
            let mut next: Vec<Chain> = Vec::new();
            for (size, passes, left) in &chains {
                for term in [18, 17, 1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3] {
                    if term < 0 && x.len() == 1 {
                        continue;
                    }
                    let mut start = Pass { term, delta: 2, ..Pass::default() };
                    start.warm_up(left);
                    for delta in 0..3 {
                        start.delta = delta;
                        let mut y = left.clone();
                        start.clone().run::<false>(&mut y);
                        let c = cost(&y);
                        if c < *size && (next.len() < KEEP || c < next[KEEP - 1].0) {
                            let mut passes = passes.clone();
                            passes.push(start.clone());
                            next.insert(next.partition_point(|n| n.0 <= c), (c, passes, y));
                            next.truncate(KEEP);
                        }
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            next.iter().for_each(|(_, passes, y)| consider(passes.clone(), y));
            chains = next;
        }
        self.passes = best.1;
        self.started = true;
    }

    /// Let the weights settle on the start of the stream.
    fn warm_up(&mut self, x: &[Vec<i32>]) {
        if std::mem::replace(&mut self.started, true) {
            return;
        }
        let mut head: Vec<Vec<i32>> = x.iter().map(|x| x[..x.len().min(2048)].to_vec()).collect();
        for p in &mut self.passes {
            p.run::<false>(&mut head);
            p.past = [[0; 8]; 2];
        }
    }
}

impl Pass {
    fn warm_up(&mut self, x: &[Vec<i32>]) {
        let mut head: Vec<Vec<i32>> = x.iter().map(|x| x[..x.len().min(2048)].to_vec()).collect();
        self.run::<false>(&mut head);
        self.past = [[0; 8]; 2];
    }
}

/// About how many bits, times 256, some values take.
fn cost(x: &[Vec<i32>]) -> u64 {
    x.iter().flatten().map(|v| log2s(v.unsigned_abs().min(i32::MAX as u32) as i32) as u64).sum()
}

/// Is the sum and difference of two channels cheaper to code than the channels?
fn prefers_joint(l: &[i32], r: &[i32]) -> bool {
    let cost = |f: &dyn Fn(usize) -> i64| -> u64 {
        (2..l.len())
            .step_by(3)
            .map(|i| (f(i) - 2 * f(i - 1) + f(i - 2)).unsigned_abs() + 1)
            .map(u64::ilog2)
            .sum::<u32>() as u64
    };
    let (l64, r64) = (|i: usize| l[i] as i64, |i: usize| r[i] as i64);
    let side = |i: usize| l64(i) - r64(i);
    let mid = |i: usize| r64(i) + (side(i) >> 1);
    cost(&side) + cost(&mid) < cost(&l64) + cost(&r64)
}

pub struct WavPackEncoder {
    params: CodecParameters,
    coders: Vec<Coder>,
    joint: Option<bool>,
    optimize_mono: bool,
    /// Look for so many predictors.
    search: usize,
    time_base: Rational,
    /// Samples not coded yet.
    buf: Option<AudioData>,
    start: Option<i64>,
    done: u64,
    queue: VecDeque<Packet>,
    flushed: bool,
}

/// The speakers of a channel count without a layout.
fn default_mask(channels: u16) -> u64 {
    [0, 0x4, 0x3, 0xb, 0x107, 0x37, 0x3f, 0x70f, 0x63f].get(channels as usize).copied().unwrap_or(0)
}

/// Samples per block, by the rule of ffmpeg's encoder.
fn block_len(rate: u32, channels: usize) -> usize {
    let mut n = if rate.is_multiple_of(2) { rate as usize / 2 } else { rate as usize }.max(1);
    while n * channels > 150_000 {
        n /= 2;
    }
    while n * channels < 40_000 {
        n *= 2;
    }
    n
}

/// Encoder factory. Options: `compression_level` (up to 2: five fixed predictors; 3 - 5 and from 6
/// on: up to five and twelve, searched for every block), `joint_stereo` (default: chosen for every block), `optimize_mono`.
pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let (p, o) = (&cfg.params, &cfg.options);
    let channels = p.channels as usize;
    if channels == 0 || channels > MAX_CHANNELS || p.sample_rate == 0 || p.sample_rate >= 1 << 24 {
        return Err(Error::arg("wavpack: channel count or sample rate not supported"));
    }
    let fmt = p.sample_fmt.unwrap_or(SampleFormat::S16);
    let fmt = match fmt {
        SampleFormat::U8 | SampleFormat::S16 | SampleFormat::S32 | SampleFormat::F32 => fmt,
        _ => SampleFormat::F32,
    };
    let search = match o.get_parsed::<f64>("compression_level")?.unwrap_or(1.0) {
        l if l >= 6.0 => 12,
        l if l >= 3.0 => 5,
        _ => 0,
    };
    // Left and right speakers of one place go together.
    let mask = if p.channel_mask.count_ones() as usize == channels { p.channel_mask } else { default_mask(p.channels) };
    let mut coders = Vec::new();
    let mut c = 0;
    let speakers: Vec<u32> = (0..64).filter(|b| mask >> b & 1 != 0).collect();
    while c < channels {
        let pair = c + 1 < channels
            && match (speakers.get(c), speakers.get(c + 1)) {
                (Some(&a), Some(&b)) => matches!((a, b), (0, 1) | (4, 5) | (6, 7) | (9, 10)),
                _ => true,
            };
        let n = 1 + pair as usize;
        coders.push(Coder::new((c..c + n).collect(), FAST));
        c += n;
    }
    let mut params = CodecParameters::audio(CodecId::WavPack, p.sample_rate, p.channels, fmt);
    params.channel_mask = mask;
    params.bits_per_sample = 8 * fmt.bytes() as u32;
    params.frame_size = block_len(p.sample_rate, channels) as u32;
    Ok(Box::new(WavPackEncoder {
        params,
        coders,
        joint: match o.get("joint_stereo") {
            None | Some("auto" | "-1") => None,
            Some(_) => Some(o.get_bool("joint_stereo", true)),
        },
        search,
        optimize_mono: o.get_bool("optimize_mono", false),
        time_base: if cfg.time_base.is_valid() { cfg.time_base } else { Rational::new(1, p.sample_rate as i64) },
        buf: None,
        start: None,
        done: 0,
        queue: VecDeque::new(),
        flushed: false,
    }))
}

/// The samples of a block.
enum Samples {
    Int { bytes: u32, planes: Vec<Vec<i32>> },
    Float(Vec<Vec<f32>>),
}

impl WavPackEncoder {
    /// One block of a coder; `more`: header flags.
    fn block(&mut self, which: usize, samples: Samples, more: u32) -> Vec<u8> {
        let coder = &mut self.coders[which];
        let mut flags = more | CROSS;
        let mut side = Vec::new();
        let mut extra = Vec::new();
        let mut x = match samples {
            Samples::Float(x) => {
                let (info, ints) = FloatInfo::split(&x);
                flags |= FLOAT | 3;
                put_sub_block(&mut side, ID_FLOAT, &[info.flags, info.shift, info.max_exp, info.norm_exp]);
                if info.lossy() {
                    let mut w = BitWriter::default();
                    let crc = info.send(&x, &mut w);
                    extra.extend_from_slice(&crc.to_le_bytes());
                    extra.extend(w.finish());
                }
                ints
            }
            Samples::Int { bytes, mut planes } => {
                flags |= bytes - 1;
                if bytes == 4 {
                    let all = planes.iter().flatten().fold(0, |a, &v| a | v);
                    let zeros = if all == 0 { 0 } else { all.trailing_zeros() };
                    planes.iter_mut().flatten().for_each(|v| *v >>= zeros);
                    let magnitude = planes.iter().flatten().fold(0, |a, &v| a | if v < 0 { !v } else { v });
                    // more than the predictors take: the low bits go apart
                    let sent = (32 - magnitude.leading_zeros()).saturating_sub(23);
                    if sent > 0 {
                        let mut w = BitWriter::default();
                        let mut crc = !0;
                        for i in 0..planes[0].len() {
                            for x in &mut planes {
                                w.put(x[i] as u32 & ((1 << sent) - 1), sent);
                                crc = wide_checksum(crc, x[i]);
                                x[i] >>= sent;
                            }
                        }
                        extra.extend_from_slice(&crc.to_le_bytes());
                        extra.extend(w.finish());
                    }
                    if sent > 0 || zeros > 0 {
                        flags |= INT32;
                        put_sub_block(&mut side, ID_INT32, &[sent as u8, zeros as u8, 0, 0]);
                    }
                }
                planes
            }
        };
        let samples = x[0].len();
        let magnitude = x.iter().flatten().fold(0, |a, &v| a | if v < 0 { !v } else { v });
        flags |= (32 - magnitude.leading_zeros()) << 18;
        flags |= (RATES.iter().position(|&r| r == self.params.sample_rate).unwrap_or(15) as u32) << 23;
        let mut crc = checksum(&x);
        if x.len() == 1 {
            flags |= MONO;
        } else if self.optimize_mono && x[0] == x[1] {
            flags |= FALSE_STEREO;
            x.truncate(1);
            crc = checksum(&x);
        } else if self.joint.unwrap_or_else(|| prefers_joint(&x[0], &x[1])) {
            flags |= JOINT;
            let (l, r) = x.split_at_mut(1);
            for (l, r) in l[0].iter_mut().zip(&mut r[0]) {
                *l = l.wrapping_sub(*r);
                *r = r.wrapping_add(*l >> 1);
            }
        }
        let mut single;
        let coder = if x.len() == 1 && coder.from.len() == 2 {
            // one channel in place of two: without the passes for pairs, from a fresh start
            single = Coder::new(vec![0], &coder.passes.iter().map(|p| p.term).collect::<Vec<_>>());
            &mut single
        } else {
            coder
        };
        if self.search > 0 {
            coder.search(&x, self.search);
        }
        coder.warm_up(&x);

        let mut d = vec![0u8; HEADER];
        if more & (INITIAL | FINAL) == INITIAL {
            let mut info = vec![self.params.channels as u8];
            info.extend_from_slice(&(self.params.channel_mask as u32).to_le_bytes());
            put_sub_block(&mut d, ID_CHANNELS, &info);
        }
        coder.put_state(&mut d, x.len());
        d.extend(side);
        if flags >> 23 & 15 == 15 {
            put_sub_block(&mut d, ID_RATE, &self.params.sample_rate.to_le_bytes()[..3]);
        }
        for p in &mut coder.passes {
            p.run::<false>(&mut x);
        }
        put_sub_block(&mut d, ID_WORDS, &write_words(&x, &mut coder.medians));
        if !extra.is_empty() {
            put_sub_block(&mut d, ID_EXTRA, &extra);
        }
        let size = d.len() as u32 - 8;
        d[..4].copy_from_slice(b"wvpk");
        d[4..8].copy_from_slice(&size.to_le_bytes());
        d[8..10].copy_from_slice(&VERSION.to_le_bytes());
        d[10] = (self.done >> 32) as u8;
        d[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        d[16..20].copy_from_slice(&(self.done as u32).to_le_bytes());
        d[20..24].copy_from_slice(&(samples as u32).to_le_bytes());
        d[24..28].copy_from_slice(&flags.to_le_bytes());
        d[28..32].copy_from_slice(&crc.to_le_bytes());
        d
    }
}

impl WavPackEncoder {
    fn code(&mut self, all: bool) {
        let full = self.params.frame_size as usize;
        let have = self.buf.as_ref().map_or(0, |b| b.samples());
        let mut at = 0;
        while have - at >= full || all && have > at {
            let n = full.min(have - at);
            let mut data = Vec::new();
            for i in 0..self.coders.len() {
                let from = &self.coders[i].from;
                macro_rules! planes {
                    ($p:expr, $f:expr) => {
                        from.iter().map(|&c| $p[c][at..at + n].iter().map($f).collect()).collect()
                    };
                }
                let samples = match &self.buf {
                    Some(AudioData::U8(p)) => Samples::Int { bytes: 1, planes: planes!(p, |&v| v as i32 - 128) },
                    Some(AudioData::S16(p)) => Samples::Int { bytes: 2, planes: planes!(p, |&v| v as i32) },
                    Some(AudioData::S32(p)) => Samples::Int { bytes: 4, planes: planes!(p, |&v| v) },
                    Some(AudioData::F32(p)) => Samples::Float(planes!(p, |&v| v)),
                    _ => return,
                };
                let first = if i == 0 { INITIAL } else { 0 };
                let last = if i + 1 == self.coders.len() { FINAL } else { 0 };
                data.extend(self.block(i, samples, first | last));
            }
            at += n;
            let rate = Rational::new(1, self.params.sample_rate as i64);
            let ts = |samples: u64| self.start.unwrap_or(0) + rescale(samples as i64, rate, self.time_base);
            let pts = ts(self.done);
            self.done += n as u64;
            self.queue.push_back(Packet {
                data,
                pts: Some(pts),
                dts: Some(pts),
                duration: ts(self.done) - pts,
                time_base: self.time_base,
                key: true,
                ..Default::default()
            });
        }
        if let Some(b) = self.buf.as_mut().filter(|_| at > 0) {
            b.drain_front(at);
        }
    }
}

impl Encoder for WavPackEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(f) = frame else {
            return Err(Error::arg("wavpack encoder: expected an audio frame"));
        };
        if f.channels() != self.params.channels as usize {
            return Err(Error::arg("wavpack encoder: the number of channels changed"));
        }
        if self.start.is_none() {
            self.start = Some(f.pts.map_or(0, |p| rescale(p, f.time_base, self.time_base)));
        }
        let fmt = self.params.sample_fmt.unwrap_or(SampleFormat::S16);
        let data = if f.data.format() == fmt { f.data.clone() } else { f.data.convert(fmt) };
        match &mut self.buf {
            Some(b) => b.append(&data)?,
            b => *b = Some(data),
        }
        self.code(false);
        Ok(())
    }
    fn receive_packet(&mut self) -> Result<Packet> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        if !self.flushed {
            self.code(true);
            self.flushed = true;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// decoder
// ---------------------------------------------------------------------------------------

/// The channels of one block.
fn decode_block(h: &BlockHeader, d: &[u8]) -> Result<AudioData> {
    let bad = |what: &str| Error::invalid(format!("wavpack: {what}"));
    if h.flags & (HYBRID | DSD) != 0 {
        return Err(Error::unsupported("wavpack: hybrid (lossy) and DSD streams are not supported"));
    }
    if h.samples > MAX_SAMPLES {
        return Err(bad("block too long"));
    }
    let coded = if h.flags & (MONO | FALSE_STEREO) != 0 { 1 } else { 2 };
    let mut passes: Vec<Pass> = Vec::new();
    let mut medians = [Medians::default(); 2];
    let (mut words, mut extra, mut int32, mut float) = (None, None, [0u8; 4], None);
    for (id, d) in sub_blocks(d) {
        match id {
            ID_TERMS => {
                if d.len() > 16 {
                    return Err(bad("too many predictors"));
                }
                passes = d
                    .iter()
                    .map(|b| Pass { term: (b & 0x1f) as i32 - 5, delta: (b >> 5) as i32, ..Pass::default() })
                    .collect();
                let allowed = |t: i32| matches!(t, 1..=8 | 17 | 18) || coded == 2 && matches!(t, -3..=-1);
                if !passes.iter().all(|p| allowed(p.term)) {
                    return Err(bad("unknown predictor"));
                }
            }
            ID_WEIGHTS => {
                for (p, w) in passes.iter_mut().zip(d.chunks_exact(coded)) {
                    for (p, &w) in p.weight.iter_mut().zip(w) {
                        *p = restore_weight(w as i8);
                    }
                }
            }
            ID_SAMPLES => {
                let mut values = d.as_chunks::<2>().0.iter().map(|b| exp2s(i16::from_le_bytes(*b)));
                'all: for p in &mut passes {
                    let depth = p.depth();
                    for i in 0..depth * coded {
                        let Some(v) = values.next() else { break 'all };
                        if p.term > 8 {
                            p.past[i / depth][i % depth] = v;
                        } else {
                            p.past[i % coded][i / coded] = v;
                        }
                    }
                }
            }
            ID_ENTROPY => {
                for (i, b) in d.as_chunks::<2>().0.iter().take(3 * coded).enumerate() {
                    medians[i / 3].0[i % 3] = exp2s(i16::from_le_bytes(*b)).max(0) as u32;
                }
            }
            ID_FLOAT if d.len() >= 4 => {
                float = Some(FloatInfo { flags: d[0], shift: d[1], max_exp: d[2], norm_exp: d[3] });
            }
            ID_INT32 if d.len() >= 4 => int32.copy_from_slice(&d[..4]),
            ID_WORDS => words = Some(d),
            ID_EXTRA if d.len() > 4 => extra = Some((le32(d, 0), BitReader::new(&d[4..]))),
            _ => {}
        }
    }
    let samples = h.samples as usize;
    let words = words.ok_or_else(|| bad("block without samples"))?;
    let mut x = read_words(words, coded, samples, &mut medians)?;
    for p in passes.iter_mut().rev() {
        p.run::<true>(&mut x);
    }
    if let ([l, r], true) = (&mut x[..], h.flags & JOINT != 0) {
        for (l, r) in l.iter_mut().zip(r) {
            *r = r.wrapping_sub(*l >> 1);
            *l = l.wrapping_add(*r);
        }
    }
    if checksum(&x) != h.crc {
        return Err(bad("checksum mismatch"));
    }
    if h.flags & FALSE_STEREO != 0 && h.flags & MONO == 0 {
        x.push(x[0].clone());
    }
    let (crc, mut extra) = extra.map_or((None, None), |(c, r)| (Some(c), Some(r)));
    if h.flags & FLOAT != 0 {
        let info = float.ok_or_else(|| bad("float block without its parameters"))?;
        let mut out: Vec<Vec<f32>> = x.iter().map(|x| Vec::with_capacity(x.len())).collect();
        let mut sum = !0;
        for i in 0..samples {
            for (x, o) in x.iter().zip(&mut out) {
                let bits = info.join(x[i], &mut extra)?;
                sum = float_checksum(sum, bits);
                o.push(f32::from_bits(bits));
            }
        }
        if crc.is_some_and(|c| c != sum) {
            return Err(bad("checksum mismatch"));
        }
        return Ok(AudioData::F32(out));
    }
    let bytes = (h.flags & BYTES) + 1;
    let mut up = h.flags >> 13 & 31;
    if h.flags & INT32 != 0 {
        let [sent, zeros, ones, dups] = int32.map(|v| v as u32);
        if sent > 31 || zeros.max(ones).max(dups) > 31 {
            return Err(bad("shift out of range"));
        }
        if sent > 0 {
            if let Some(r) = &mut extra {
                let mut sum = !0;
                for i in 0..samples {
                    for x in &mut x {
                        x[i] = x[i] << sent | r.get(sent)? as i32;
                        sum = wide_checksum(sum, x[i]);
                    }
                }
                if crc.is_some_and(|c| c != sum) {
                    return Err(bad("checksum mismatch"));
                }
            } else {
                up += sent;
            }
        }
        if zeros > 0 {
            up += zeros;
        } else if ones > 0 {
            x.iter_mut().flatten().for_each(|v| *v = (v.wrapping_add(1) << ones).wrapping_sub(1));
        } else if dups > 0 {
            x.iter_mut().flatten().for_each(|v| *v = (v.wrapping_add(*v & 1) << dups).wrapping_sub(*v & 1));
        }
    }
    // samples fill their type from the top
    up += match bytes {
        1 | 3 => 8,
        _ => 0,
    };
    let planes = x.into_iter().map(|x| x.into_iter().map(|v| v.checked_shl(up).unwrap_or(0)));
    Ok(if bytes <= 2 {
        AudioData::S16(planes.map(|x| x.map(|v| v as i16).collect()).collect())
    } else {
        AudioData::S32(planes.map(|x| x.collect()).collect())
    })
}

fn into_planes(d: AudioData, all: &mut Option<AudioData>) -> Result<()> {
    match (all, d) {
        (all @ None, d) => *all = Some(d),
        (Some(AudioData::S16(a)), AudioData::S16(d)) => a.extend(d),
        (Some(AudioData::S32(a)), AudioData::S32(d)) => a.extend(d),
        (Some(AudioData::F32(a)), AudioData::F32(d)) => a.extend(d),
        _ => return Err(Error::invalid("wavpack: channels of different types")),
    }
    Ok(())
}

pub struct WavPackDecoder {
    rate: u32,
    mask: u64,
    next: i64,
    queue: VecDeque<Frame>,
    flushed: bool,
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(WavPackDecoder {
        rate: params.sample_rate,
        mask: params.channel_mask,
        next: 0,
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl Decoder for WavPackDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let mut d = &packet.data[..];
        let mut all: Option<AudioData> = None;
        let mut samples = None;
        while !d.is_empty() {
            let h = BlockHeader::parse(d).ok_or_else(|| Error::invalid("wavpack: no block header"))?;
            let block = d.get(HEADER..h.size).ok_or_else(|| Error::invalid("wavpack: block cut short"))?;
            d = &d[h.size..];
            if h.samples == 0 {
                continue;
            }
            if self.rate == 0 {
                self.rate = h.rate().unwrap_or(44100);
            }
            if *samples.get_or_insert(h.samples) != h.samples {
                return Err(Error::invalid("wavpack: channels of different lengths"));
            }
            into_planes(decode_block(&h, block)?, &mut all)?;
            if all.as_ref().is_some_and(|a| a.channels() > MAX_CHANNELS) {
                return Err(Error::invalid("wavpack: too many channels"));
            }
        }
        let Some(data) = all else { return Ok(()) };
        let rate = Rational::new(1, self.rate as i64);
        let tb = if packet.time_base.is_valid() { packet.time_base } else { rate };
        let pts = packet.pts.unwrap_or(self.next);
        self.next = pts + rescale(data.samples() as i64, rate, tb);
        let mut f = AudioFrame::new(data, self.rate);
        f.channel_mask = self.mask;
        (f.pts, f.time_base) = (Some(pts), tb);
        self.queue.push_back(Frame::Audio(f));
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<Frame> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        Ok(())
    }
    fn reset(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }
}

// ---------------------------------------------------------------------------------------
// file format
// ---------------------------------------------------------------------------------------

pub fn probe(p: &ProbeData) -> u32 {
    let start = crate::id3::id3v2_prefix_len(p.buf);
    match p.buf.get(start..).and_then(BlockHeader::parse) {
        Some(_) => 100,
        None => 0,
    }
}

pub struct WavPackDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    start: u64,
    /// Position and first sample of the packets seen so far.
    index: Vec<(u64, i64)>,
    sample: i64,
}

/// Go to the next block header; `Eof` when there is none.
fn next_header(input: &mut Input) -> Result<BlockHeader> {
    loop {
        let buf = input.peek(64 << 10)?;
        if buf.len() < HEADER {
            return Err(Error::Eof);
        }
        if let Some(h) = BlockHeader::parse(buf) {
            return Ok(h);
        }
        let at = (1..=buf.len() - HEADER).find(|&i| BlockHeader::parse(&buf[i..]).is_some());
        let skip = at.unwrap_or(buf.len() - HEADER + 1);
        input.skip(skip as u64)?;
    }
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut metadata = Metadata::new();
    crate::id3::read_id3v2(&mut input, &mut metadata)?;
    let first = loop {
        let h = next_header(&mut input).map_err(|_| Error::invalid("wavpack: no block found"))?;
        if h.samples > 0 {
            break h;
        }
        input.skip(h.size as u64)?;
    };
    if first.flags & (HYBRID | DSD) != 0 {
        return Err(Error::unsupported("wavpack: hybrid (lossy) and DSD streams are not supported"));
    }
    let start = input.tell();
    let mut channels = first.channels() as u16;
    let mut mask = default_mask(channels);
    let mut rate = first.rate();
    // (the sub-blocks of interest stand in front of the samples)
    let buf = input.peek(first.size.min(4096))?;
    let mut d = &buf[HEADER.min(buf.len())..];
    while d.len() > 2 && d[0] & 0x80 == 0 {
        let n = 2 + 2 * d[1] as usize;
        let Some(now) = d.get(..n) else { break };
        for (id, v) in sub_blocks(now) {
            match (id, v) {
                (ID_CHANNELS, [n, rest @ ..]) if first.flags & FINAL == 0 && *n > 0 => {
                    // six bytes: the low halves of the counts, then their high bits
                    let six = rest.len() == 5;
                    channels = if six { (*n as u16 | (rest[1] as u16 & 15) << 8) + 1 } else { *n as u16 };
                    let bytes = if six { &rest[2..] } else { rest };
                    mask = bytes.iter().take(4).rev().fold(0, |m, &b| m << 8 | b as u64);
                }
                (ID_RATE, [a, b, c, ..]) => rate = Some(*a as u32 | (*b as u32) << 8 | (*c as u32) << 16),
                _ => {}
            }
        }
        d = &d[n..];
    }
    let rate = rate.filter(|&r| r > 0).ok_or_else(|| Error::invalid("wavpack: unknown sample rate"))?;
    if input.is_seekable() {
        crate::ape::read(&mut input, &mut metadata);
        input.seek(start)?;
    }
    let mut p = CodecParameters::audio(CodecId::WavPack, rate, channels, first.sample_fmt());
    if mask.count_ones() == channels as u32 {
        p.channel_mask = mask;
    }
    p.bits_per_sample = 8 * ((first.flags & BYTES) + 1);
    p.frame_size = first.samples;
    let mut st = Stream::new(0, p, Rational::new(1, rate as i64));
    st.start_time = Some(0);
    st.duration = (first.total > 0).then_some(first.total as i64);
    Ok(Box::new(WavPackDemuxer { input, streams: vec![st], metadata, start, index: Vec::new(), sample: 0 }))
}

impl WavPackDemuxer {
    /// All blocks of the next packet.
    fn packet(&mut self) -> Result<(u64, Vec<u8>, i64)> {
        loop {
            let mut h = next_header(&mut self.input)?;
            let pos = self.input.tell();
            if h.samples == 0 || h.flags & INITIAL == 0 {
                self.input.skip(h.size as u64)?;
                continue;
            }
            let samples = h.samples as i64;
            let mut data = Vec::new();
            loop {
                let block = self.input.read_up_to(h.size)?;
                let cut = block.len() < h.size;
                data.extend(block);
                if h.flags & FINAL != 0 || cut {
                    return Ok((pos, data, samples));
                }
                h = match next_header(&mut self.input) {
                    Ok(h) if h.flags & INITIAL == 0 => h,
                    Ok(_) | Err(Error::Eof) => return Ok((pos, data, samples)),
                    Err(e) => return Err(e),
                };
            }
        }
    }
}

impl Demuxer for WavPackDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let (pos, data, samples) = self.packet()?;
        if self.index.last().is_none_or(|l| l.0 < pos) {
            self.index.push((pos, self.sample));
        }
        let mut p = Packet::new(0, data);
        p.pts = Some(self.sample);
        p.dts = p.pts;
        p.duration = samples;
        p.time_base = self.streams[0].time_base;
        p.key = true;
        p.pos = Some(pos);
        self.sample += samples;
        Ok(p)
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("wavpack: input is not seekable"));
        }
        let goal = rescale(ts_us.max(0), Rational::MICROS, self.streams[0].time_base);
        // the blocks say how long they are: walk on from the nearest one that is known
        let known = self.index.partition_point(|i| i.1 <= goal).checked_sub(1).map(|i| self.index[i]);
        let (pos, sample) = known.unwrap_or((self.start, 0));
        self.input.seek(pos)?;
        self.sample = sample;
        let mut last = (pos, sample);
        loop {
            let before = self.sample;
            match self.read_packet() {
                Ok(p) => {
                    last = (p.pos.unwrap_or(pos), before);
                    if self.sample > goal {
                        break;
                    }
                }
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
        self.sample = last.1;
        self.input.seek(last.0)
    }
}

pub struct WavPackMuxer {
    out: Output,
    metadata: Metadata,
    samples: u64,
    started: bool,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(WavPackMuxer { out, metadata: Metadata::new(), samples: 0, started: false }))
}

impl Muxer for WavPackMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || streams[0].params.codec_id != CodecId::WavPack {
            return Err(Error::arg("wv muxer: exactly one wavpack stream is needed"));
        }
        self.metadata = metadata.clone();
        self.started = true;
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if !self.started {
            return Err(Error::invalid("muxer: write_header was not called"));
        }
        let mut data = packet.data.clone();
        let (mut at, mut samples) = (0, 0);
        while at < data.len() {
            let h = BlockHeader::parse(&data[at..])
                .filter(|h| at + h.size <= data.len())
                .ok_or_else(|| Error::invalid("wv muxer: not a WavPack packet"))?;
            data[at + 10] = (self.samples >> 32) as u8;
            data[at + 11] = 0;
            data[at + 12..at + 16].copy_from_slice(&u32::MAX.to_le_bytes());
            data[at + 16..at + 20].copy_from_slice(&(self.samples as u32).to_le_bytes());
            samples = h.samples;
            at += h.size;
        }
        self.samples += samples as u64;
        self.out.write(&data)
    }
    fn write_trailer(&mut self) -> Result<()> {
        if !self.started {
            return Err(Error::invalid("muxer: write_header was not called"));
        }
        self.out.write(&crate::ape::render(&self.metadata))?;
        if self.out.is_seekable() && self.samples > 0 && self.samples < u32::MAX as u64 {
            self.out.seek(12)?;
            self.out.write(&(self.samples as u32).to_le_bytes())?;
            self.out.seek_end()?;
        }
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            self.0 >> 8 ^ self.0 << 13
        }
    }

    fn round_trip(data: &AudioData, rate: u32, options: &[(&str, &str)]) -> usize {
        let ch = data.channels();
        let mut c = EncoderConfig::new(
            CodecParameters::audio(CodecId::WavPack, rate, ch as u16, data.format()),
            Rational::new(1, rate as i64),
        );
        for (k, v) in options {
            c.options.set(*k, *v);
        }
        let mut e = make_encoder(&c).unwrap();
        for at in (0..data.samples()).step_by(7001) {
            let part = data.slice(at, 7001.min(data.samples() - at));
            e.send_frame(&Frame::Audio(AudioFrame::new(part, rate))).unwrap();
        }
        e.flush().unwrap();
        let mut d = make_decoder(e.params(), &Options::new()).unwrap();
        let (mut back, mut size) = (None::<AudioData>, 0);
        while let Ok(p) = e.receive_packet() {
            size += p.data.len();
            d.send_packet(&p).unwrap();
            let Ok(Frame::Audio(f)) = d.receive_frame() else { panic!("no frame") };
            match &mut back {
                Some(b) => b.append(&f.data).unwrap(),
                b => *b = Some(f.data),
            }
        }
        let back = back.unwrap();
        match (data, &back) {
            (AudioData::F32(a), AudioData::F32(b)) => {
                let bits = |x: &Vec<Vec<f32>>| x.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert!(bits(a) == bits(b), "float {ch} {options:?}");
            }
            (AudioData::S16(a), AudioData::S16(b)) => assert!(a == b, "s16 {ch} {options:?}"),
            (AudioData::S32(a), AudioData::S32(b)) => assert!(a == b, "s32 {ch} {options:?}"),
            (AudioData::U8(a), AudioData::S16(b)) => {
                assert!(a.iter().flatten().map(|&v| (v as i16 - 128) << 8).eq(b.iter().flatten().copied()));
            }
            _ => panic!("other type"),
        }
        size
    }

    const LEVELS: [&[(&str, &str)]; 5] = [
        &[],
        &[("compression_level", "4")],
        &[("compression_level", "8")],
        &[("joint_stereo", "1")],
        &[("joint_stereo", "0"), ("optimize_mono", "1")],
    ];

    #[test]
    fn integers_come_back() {
        let mut r = Rng(5);
        for ch in [1usize, 2, 3, 6] {
            for o in LEVELS {
                let n = 60_000;
                let wave = |c: usize, i: usize| ((i * (c + 3)) as f64 * 0.01).sin() * 0.7;
                let quiet = |i: usize| i % 30_000 > 20_000;
                let s16: Vec<Vec<i16>> = (0..ch)
                    .map(|c| {
                        let mut v =
                            |i| if quiet(i) { 0 } else { (wave(c, i) * 32000.0) as i16 ^ (r.next() & 63) as i16 };
                        (0..n).map(&mut v).collect()
                    })
                    .collect();
                let size = round_trip(&AudioData::S16(s16), 44100, o);
                assert!(size < n * ch * 3 / 2, "{ch} {o:?}: {size}");
                let loud = (0..ch).map(|_| (0..n).map(|_| r.next() as i16).collect()).collect();
                round_trip(&AudioData::S16(loud), 8000, o);
                let wide = (0..ch).map(|_| (0..n).map(|_| (r.next() << 8 ^ r.next()) as i32).collect()).collect();
                round_trip(&AudioData::S32(wide), 48000, o);
                let s24 = (0..ch).map(|c| (0..n).map(|i| ((wave(c, i) * 8e6) as i32) << 8).collect()).collect();
                round_trip(&AudioData::S32(s24), 12345, o);
                let bytes = (0..ch).map(|_| (0..n).map(|_| r.next() as u8).collect()).collect();
                round_trip(&AudioData::U8(bytes), 44100, o);
            }
        }
        let same = vec![vec![7i16; 50_000]; 2];
        assert!(round_trip(&AudioData::S16(same), 44100, LEVELS[4]) < 1000);
        assert!(round_trip(&AudioData::S16(vec![vec![0; 90_000]; 2]), 44100, &[]) < 1000);
    }

    #[test]
    fn floats_come_back() {
        let mut r = Rng(9);
        for o in LEVELS {
            for kind in 0..6 {
                let x: Vec<Vec<f32>> = (0..2)
                    .map(|_| {
                        (0..50_000)
                            .map(|i| {
                                let noise = r.next() as i32 as f32 / 2f32.powi(31);
                                match kind {
                                    // whole numbers of 16 bits
                                    0 => (noise * 32768.0).round() / 32768.0,
                                    1 => noise,
                                    2 => noise * (i as f32 * 0.01).sin() * 1e-3,
                                    // anything there is
                                    3 => f32::from_bits(r.next() << 8 ^ r.next()),
                                    4 => [0.0, -0.0, f32::INFINITY, 1e-42, 0.5][i % 5],
                                    _ => -0.0,
                                }
                            })
                            .collect()
                    })
                    .collect();
                round_trip(&AudioData::F32(x), 44100, o);
            }
        }
    }

    #[test]
    fn numbers_of_the_state() {
        for v in [0, 1, 2, 3, 100, 255, 256, 257, 511, 512, 4000, 32767, -32768, 1 << 22, 1 << 30, -(1 << 30)] {
            let back = exp2s(log2s(v));
            assert!((back as i64 - v as i64).abs() <= (v as i64).abs() / 256 + 1, "{v} {back}");
        }
        for w in -1024..=1024 {
            assert!((restore_weight(store_weight(w)) - w).abs() <= 8, "{w}");
        }
    }

    #[test]
    fn damage_is_an_error() {
        let mut r = Rng(3);
        let x = (0..2).map(|_| (0..3000).map(|_| (r.next() & 0xfff) as i16).collect()).collect();
        let p = CodecParameters::audio(CodecId::WavPack, 44100, 2, SampleFormat::S16);
        let mut e = make_encoder(&EncoderConfig::new(p, Rational::new(1, 44100))).unwrap();
        e.send_frame(&Frame::Audio(AudioFrame::new(AudioData::S16(x), 44100))).unwrap();
        e.flush().unwrap();
        let good = e.receive_packet().unwrap();
        let mut d = make_decoder(e.params(), &Options::new()).unwrap();
        for i in 0..3000 {
            let mut bad = good.clone();
            let at = if i < 1500 { i % 90 } else { r.next() as usize % bad.data.len() };
            bad.data[at] ^= 1 << (r.next() % 8);
            if i % 5 == 0 {
                bad.data.truncate(r.next() as usize % good.data.len());
            }
            let _ = d.send_packet(&bad);
            while d.receive_frame().is_ok() {}
            let _ =
                open(Input::from_memory(bad.data, "x"), &Options::new()).map(|mut d| while d.read_packet().is_ok() {});
        }
    }
}
