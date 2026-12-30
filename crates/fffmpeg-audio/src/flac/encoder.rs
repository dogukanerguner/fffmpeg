//! FLAC encoder (RFC 9639).
//!
//! Frames are independent, so the encoder buffers a batch of blocks and encodes them
//! in parallel with rayon. `compression_level` 0–12 trades speed for size:
//!
//! | level | prediction | notes |
//! |---|---|---|
//! | 0 | fixed | independent channels |
//! | 1–2 | fixed | estimated stereo decorrelation |
//! | 3–5 | LPC order 6–8 | order chosen from the Levinson-Durbin prediction error |
//! | 6–8 | LPC order 8–12 | best of several orders by real size, exact Rice parameters |
//! | 9–12 | LPC order 12 (32 above 48 kHz at level 12) | several analysis windows, exhaustive order / precision / stereo search |
use super::{publish_final_streaminfo, write_coded_number, StreamFingerprint, StreamInfo};
use crate::util::{crc16, crc8, Md5};
use fffmpeg_core::{
    rescale, AudioData, CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, Rational, Result,
    SampleFormat,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::VecDeque;

/// Samples per channel in every frame but the last: the longest of the sizes with a code of
/// their own that lasts at most 105 ms (27 ms at the fast levels, whose predictors are too
/// short to gain from more), as ffmpeg's encoder has it.
pub fn block_size(sample_rate: u32, level: u32) -> usize {
    const SIZES: [usize; 13] = [192, 256, 512, 576, 1024, 1152, 2048, 2304, 4096, 4608, 8192, 16384, 32768];
    let most = sample_rate as u64 * if level < 3 { 27 } else { 105 } / 1000;
    SIZES.iter().rev().copied().find(|s| *s as u64 <= most).unwrap_or(SIZES[0])
}
pub(crate) const MAX_LPC_ORDER: usize = 32;
const MAX_PART_ORDER: u32 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stereo {
    Independent,
    Estimate,
    Exhaustive,
}

/// Tuning of one compression level.
#[derive(Clone, Copy, Debug)]
struct Level {
    /// Maximum LPC order, 0 = fixed predictors only.
    lpc_order: usize,
    /// Maximum Rice partition order.
    part_order: u32,
    stereo: Stereo,
    /// How many LPC orders are really encoded (best by estimate first); 0 = all of them.
    order_tries: usize,
    /// Number of analysis windows.
    windows: usize,
    /// Also try a second coefficient precision.
    precision_search: bool,
    /// Refine Rice parameters with exact bit counts.
    exact_rice: bool,
}

fn level_config(level: u32, sample_rate: u32) -> Level {
    let l = |lpc_order, part_order, stereo, order_tries, windows, precision_search, exact_rice| Level {
        lpc_order,
        part_order,
        stereo,
        order_tries,
        windows,
        precision_search,
        exact_rice,
    };
    use Stereo::*;
    match level {
        0 => l(0, 3, Independent, 1, 1, false, false),
        1 => l(0, 3, Estimate, 1, 1, false, false),
        2 => l(0, 5, Estimate, 1, 1, false, true),
        3 => l(6, 4, Estimate, 1, 1, false, false),
        4 => l(8, 4, Estimate, 1, 1, false, false),
        5 => l(8, 5, Estimate, 1, 1, false, true),
        6 => l(8, 6, Estimate, 2, 1, false, true),
        7 => l(12, 6, Estimate, 2, 1, false, true),
        8 => l(12, 6, Exhaustive, 3, 1, false, true),
        9 => l(12, 7, Exhaustive, 3, 3, false, true),
        10 => l(12, 8, Exhaustive, 0, 3, false, true),
        11 => l(12, 8, Exhaustive, 0, 3, true, true),
        // Orders above 12 leave the streamable subset at <= 48 kHz, so only use them above.
        _ => l(if sample_rate > 48000 { 32 } else { 12 }, 8, Exhaustive, 0, 3, true, true),
    }
}

/// Everything a worker needs to encode one frame.
struct FrameConfig {
    /// Samples per channel of a full frame.
    block: usize,
    level: Level,
    channels: usize,
    bps: u32,
    sample_rate: u32,
    /// Analysis windows for [`BLOCK_SIZE`] blocks.
    windows: Vec<Vec<f64>>,
}

// ---------------------------------------------------------------------------------
// Bit writer
// ---------------------------------------------------------------------------------

/// MSB-first bit writer: every `put` stores the 64 bit accumulator and advances by
/// the completed bytes, so there is no data dependent branch in the hot path.
pub(crate) struct BitW {
    buf: Vec<u8>,
    /// Bytes completed.
    pos: usize,
    /// Pending bits, left aligned.
    acc: u64,
    /// Number of pending bits (< 8 between calls).
    n: u32,
}

impl BitW {
    /// Continue after `head` (whole bytes); `capacity` is a size hint in bytes.
    pub(crate) fn new(mut head: Vec<u8>, capacity: usize) -> BitW {
        let pos = head.len();
        head.resize(pos + capacity + 16, 0);
        BitW { buf: head, pos, acc: 0, n: 0 }
    }
    #[cold]
    fn grow(&mut self) {
        let len = self.buf.len();
        self.buf.resize(len * 2 + 64, 0);
    }
    /// Number of bits written so far.
    pub(crate) fn bit_len(&self) -> usize {
        self.pos * 8 + self.n as usize
    }
    /// The current position, for [`BitW::rewind`].
    pub(crate) fn mark(&self) -> (usize, u64, u32) {
        (self.pos, self.acc, self.n)
    }
    /// Forget everything written since `mark`.
    pub(crate) fn rewind(&mut self, mark: (usize, u64, u32)) {
        (self.pos, self.acc, self.n) = mark;
    }
    /// Append the low `bits` (1..=56) bits of `v`; `v` must not have higher bits set.
    #[inline]
    pub(crate) fn put(&mut self, bits: u32, v: u64) {
        debug_assert!((1..=56).contains(&bits));
        self.acc |= v << (64 - self.n - bits);
        self.n += bits;
        if self.pos + 8 > self.buf.len() {
            self.grow();
        }
        self.buf[self.pos..self.pos + 8].copy_from_slice(&self.acc.to_be_bytes());
        let adv = self.n >> 3;
        self.pos += adv as usize;
        self.acc <<= adv * 8;
        self.n &= 7;
    }
    #[inline]
    pub(crate) fn put_signed(&mut self, bits: u32, v: i32) {
        self.put(bits, (v as u32 as u64) & (u64::MAX >> (64 - bits)));
    }
    fn zeros(&mut self, mut count: u32) {
        while count >= 32 {
            self.put(32, 0);
            count -= 32;
        }
        if count > 0 {
            self.put(count, 0);
        }
    }
    /// Zero-pad to a byte boundary and return the bytes.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        // A partial byte is already stored (zero padded) at `pos`.
        let len = self.pos + (self.n > 0) as usize;
        self.buf.truncate(len);
        self.buf
    }
}

// ---------------------------------------------------------------------------------
// Rice coding
// ---------------------------------------------------------------------------------

#[inline]
fn fold(r: i32) -> u32 {
    ((r << 1) ^ (r >> 31)) as u32
}

pub(crate) fn folded_sum(res: &[i32]) -> u64 {
    res.iter().map(|&r| fold(r) as u64).sum()
}

/// Estimated size of `n` Rice coded values with folded sum `sum` and parameter `k`,
/// assuming uniformly distributed remainders.
#[inline]
fn rice_estimate(n: u64, sum: u64, k: u32) -> u64 {
    let rem = (n * ((1u64 << k) - 1)) >> 1;
    n * (k as u64 + 1) + (sum.saturating_sub(rem) >> k)
}

/// Best Rice parameter (and its estimated size) for `n` values with folded sum `sum`.
#[inline]
fn rice_param(n: u64, sum: u64) -> (u32, u64) {
    if n == 0 {
        return (0, 0);
    }
    let mean = sum / n;
    let k0 = if mean == 0 { 0 } else { 63 - mean.leading_zeros() };
    let mut best = (k0.min(30), rice_estimate(n, sum, k0.min(30)));
    for k in [k0.saturating_sub(1), (k0 + 1).min(30)] {
        let b = rice_estimate(n, sum, k);
        if b < best.1 {
            best = (k, b);
        }
    }
    best
}

/// Exact size of Rice coding `res` with parameter `k`.
fn rice_exact(res: &[i32], k: u32) -> u64 {
    res.len() as u64 * (k as u64 + 1) + res.iter().map(|&r| (fold(r) >> k) as u64).sum::<u64>()
}

struct RiceCoding {
    part_order: u32,
    params: Vec<u8>,
    /// Size of the whole residual section in bits (estimated unless `exact`).
    bits: u64,
}

fn partition_range(p: usize, psize: usize, order: usize) -> (usize, usize) {
    if p == 0 {
        (0, psize - order)
    } else {
        (p * psize - order, (p + 1) * psize - order)
    }
}

/// Find the partition order and Rice parameters for a residual of a block of `n`
/// samples with predictor order `order` (`res.len() == n - order`).
fn rice_search(res: &[i32], n: usize, order: usize, max_part_order: u32, exact: bool) -> RiceCoding {
    let mut top = max_part_order.min(MAX_PART_ORDER).min(n.trailing_zeros());
    while top > 0 && (n >> top) <= order {
        top -= 1;
    }
    let parts = 1usize << top;
    let psize = n >> top;
    let mut fine = [0u64; 1 << MAX_PART_ORDER];
    for (p, s) in fine[..parts].iter_mut().enumerate() {
        let (a, b) = partition_range(p, psize, order);
        *s = folded_sum(&res[a..b]);
    }
    let mut sums = fine;
    let mut best = (top, u64::MAX);
    let mut po = top;
    loop {
        let count = 1usize << po;
        let ps = (n >> po) as u64;
        let mut bits = 0u64;
        let mut max_k = 0;
        for (p, &s) in sums[..count].iter().enumerate() {
            let len = if p == 0 { ps - order as u64 } else { ps };
            let (k, b) = rice_param(len, s);
            bits += b;
            max_k = max_k.max(k);
        }
        bits += count as u64 * if max_k > 14 { 5 } else { 4 };
        if bits < best.1 {
            best = (po, bits);
        }
        if po == 0 {
            break;
        }
        for i in 0..count / 2 {
            sums[i] = sums[2 * i] + sums[2 * i + 1];
        }
        po -= 1;
    }
    // Recompute the parameters of the winner.
    let po = best.0;
    let step = 1usize << (top - po);
    let count = 1usize << po;
    let ps = n >> po;
    let mut params = Vec::with_capacity(count);
    let mut bits = 0u64;
    for p in 0..count {
        let s: u64 = fine[p * step..(p + 1) * step].iter().sum();
        let (a, b) = partition_range(p, ps, order);
        let (mut k, mut kb) = rice_param((b - a) as u64, s);
        if exact && b > a {
            let part = &res[a..b];
            kb = rice_exact(part, k);
            // Walk downhill from the estimate.
            while k < 30 {
                let nb = rice_exact(part, k + 1);
                if nb >= kb {
                    break;
                }
                k += 1;
                kb = nb;
            }
            while k > 0 {
                let nb = rice_exact(part, k - 1);
                if nb >= kb {
                    break;
                }
                k -= 1;
                kb = nb;
            }
        }
        params.push(k as u8);
        bits += kb;
    }
    let pbits = if params.iter().any(|&k| k > 14) { 5 } else { 4 };
    RiceCoding { part_order: po, bits: bits + count as u64 * pbits + 6, params }
}

fn write_residual(w: &mut BitW, res: &[i32], n: usize, order: usize, rice: &RiceCoding) {
    let wide = rice.params.iter().any(|&k| k > 14);
    w.put(2, wide as u64);
    w.put(4, rice.part_order as u64);
    let psize = n >> rice.part_order;
    for (p, &k) in rice.params.iter().enumerate() {
        let k = k as u32;
        w.put(if wide { 5 } else { 4 }, k as u64);
        let (a, b) = partition_range(p, psize, order);
        let stop = 1u64 << k;
        let mask = stop - 1;
        let code = |r: i32| {
            let u = fold(r);
            (stop | (u as u64 & mask), (u >> k) as u64 + k as u64 + 1)
        };
        let single = |w: &mut BitW, (c, len): (u64, u64)| {
            if len <= 56 {
                w.put(len as u32, c);
            } else {
                w.zeros((len - k as u64 - 1) as u32);
                w.put(k + 1, c);
            }
        };
        // Two codes per store halve the length of the writer's dependency chain.
        let mut pairs = res[a..b].chunks_exact(2);
        for pair in &mut pairs {
            let (c1, l1) = code(pair[0]);
            let (c2, l2) = code(pair[1]);
            if l1 + l2 <= 56 {
                w.put((l1 + l2) as u32, (c1 << l2) | c2);
            } else {
                single(w, (c1, l1));
                single(w, (c2, l2));
            }
        }
        for &r in pairs.remainder() {
            single(w, code(r));
        }
    }
}

// ---------------------------------------------------------------------------------
// Prediction
// ---------------------------------------------------------------------------------

/// `dst[i] = src[i] - src[i - 1]` for `i >= start`; returns the sum of `|dst[i]|`.
fn diff_pass(src: &[i32], dst: &mut [i32], start: usize) -> u64 {
    let mut sum = 0u64;
    for ((d, &a), &b) in dst[start..].iter_mut().zip(&src[start..]).zip(&src[start - 1..]) {
        let v = a.wrapping_sub(b);
        *d = v;
        sum += v.unsigned_abs() as u64;
    }
    sum
}

/// Sum of the absolute second order fixed prediction error (a cheap proxy for the
/// coded size of a channel).
pub(crate) fn order2_cost(x: &[i32]) -> u64 {
    if x.len() < 3 {
        return x.iter().map(|v| v.unsigned_abs() as u64).sum();
    }
    let mut sum = 0u64;
    for ((&a, &b), &c) in x[2..].iter().zip(&x[1..]).zip(x) {
        sum += a.wrapping_sub(b).wrapping_sub(b).wrapping_add(c).unsigned_abs() as u64;
    }
    sum
}

/// Fixed predictor residual with 64 bit intermediates (for 29–32 bit samples).
/// Returns false when a residual does not fit the allowed 32 bit range.
fn fixed_residual_wide(x: &[i32], order: usize, out: &mut Vec<i32>) -> bool {
    out.clear();
    for i in order..x.len() {
        let s = |k: usize| x[i - k] as i64;
        let r = match order {
            0 => s(0),
            1 => s(0) - s(1),
            2 => s(0) - 2 * s(1) + s(2),
            3 => s(0) - 3 * s(1) + 3 * s(2) - s(3),
            _ => s(0) - 4 * s(1) + 6 * s(2) - 4 * s(3) + s(4),
        };
        if r <= i32::MIN as i64 || r > i32::MAX as i64 {
            return false;
        }
        out.push(r as i32);
    }
    true
}

/// Autocorrelation for lags `0..L` of `x[..n]`; `x` must be zero padded by `L` samples.
pub(crate) fn autocorr<const L: usize>(x: &[f64], n: usize, out: &mut [f64]) {
    let mut acc = [0f64; L];
    for i in 0..n {
        let xi = x[i];
        let w: &[f64; L] = x[i..i + L].try_into().unwrap();
        for l in 0..L {
            acc[l] += xi * w[l];
        }
    }
    let m = out.len().min(L);
    out[..m].copy_from_slice(&acc[..m]);
}

/// Levinson-Durbin recursion. `coefs[m - 1][..m]` receives the order `m` predictor
/// (`x[t] ~ sum coefs[j] * x[t - 1 - j]`), `err[m]` its prediction error energy.
/// Returns the highest usable order.
pub(crate) fn levinson(
    r: &[f64],
    max_order: usize,
    coefs: &mut [[f64; MAX_LPC_ORDER]; MAX_LPC_ORDER],
    err: &mut [f64; MAX_LPC_ORDER + 1],
) -> usize {
    let mut a = [0f64; MAX_LPC_ORDER];
    let mut e = r[0];
    err[0] = e;
    for i in 0..max_order {
        if !(e > 0.0) || !e.is_finite() {
            return i;
        }
        let mut acc = r[i + 1];
        for j in 0..i {
            acc -= a[j] * r[i - j];
        }
        let k = acc / e;
        let mut next = a;
        next[i] = k;
        for j in 0..i {
            next[j] = a[j] - k * a[i - 1 - j];
        }
        a = next;
        e *= 1.0 - k * k;
        coefs[i] = a;
        err[i + 1] = e.max(0.0);
    }
    max_order
}

struct QuantizedLpc {
    coefs: [i32; MAX_LPC_ORDER],
    order: usize,
    precision: u32,
    shift: u32,
}

/// Quantise predictor coefficients to at most `precision` bits with error feedback.
fn quantize_lpc(a: &[f64], precision: u32) -> Option<QuantizedLpc> {
    let cmax = a.iter().fold(0f64, |m, c| m.max(c.abs()));
    if !(cmax > 0.0) || !cmax.is_finite() {
        return None;
    }
    // cmax = f * 2^e with f in [0.5, 1): scaling by 2^(precision - 1 - e) keeps |q| < 2^(precision - 1).
    let e = cmax.log2().floor() as i32 + 1;
    let shift = precision as i32 - 1 - e;
    if shift < 0 {
        return None;
    }
    let shift = shift.min(15) as u32;
    let scale = (1u64 << shift) as f64;
    let (lo, hi) = (-(1i64 << (precision - 1)), (1i64 << (precision - 1)) - 1);
    let mut q = QuantizedLpc { coefs: [0; MAX_LPC_ORDER], order: a.len(), precision, shift };
    let mut carry = 0f64;
    let mut used = 1u32;
    for (o, &c) in q.coefs.iter_mut().zip(a) {
        let v = c * scale + carry;
        let r = (v.round() as i64).clamp(lo, hi);
        carry = v - r as f64;
        *o = r as i32;
        let bits = 33 - if r < 0 { (!(r as i32)).leading_zeros() } else { (r as i32).leading_zeros() };
        used = used.max(bits);
    }
    q.precision = used.clamp(2, precision);
    Some(q)
}

/// LPC residual into `out` (`n - order` values). Returns false when a residual does
/// not fit the allowed 32 bit range (only possible for very wide samples).
fn lpc_residual(x: &[i32], q: &QuantizedLpc, bps: u32, out: &mut Vec<i32>, pred: &mut Vec<i32>) -> bool {
    let n = x.len();
    let order = q.order;
    out.clear();
    let abs_sum: u64 = q.coefs[..order].iter().map(|c| c.unsigned_abs() as u64).sum();
    if bps <= 28 && abs_sum << (bps - 1) < (1u64 << 31) {
        // 32 bit accumulators cannot overflow: accumulate tap by tap (vectorises).
        pred.clear();
        pred.resize(n - order, 0);
        for (j, &c) in q.coefs[..order].iter().enumerate() {
            let src = &x[order - 1 - j..n - 1 - j];
            for (p, &s) in pred.iter_mut().zip(src) {
                *p = p.wrapping_add(c.wrapping_mul(s));
            }
        }
        let shift = q.shift;
        out.extend(x[order..].iter().zip(pred.iter()).map(|(&s, &p)| s.wrapping_sub(p >> shift)));
        true
    } else {
        for i in order..n {
            let mut sum = 0i64;
            for (j, &c) in q.coefs[..order].iter().enumerate() {
                sum += c as i64 * x[i - 1 - j] as i64;
            }
            let r = x[i] as i64 - (sum >> q.shift);
            if r <= i32::MIN as i64 || r > i32::MAX as i64 {
                return false;
            }
            out.push(r as i32);
        }
        true
    }
}

/// Tukey window with taper fraction `alpha` over `[start, end)` of an `n` sample block.
pub(crate) fn tukey_window(n: usize, start: usize, end: usize, alpha: f64) -> Vec<f64> {
    let mut w = vec![0f64; n];
    let len = end.saturating_sub(start);
    if len == 0 {
        return w;
    }
    let taper = ((alpha * len as f64 / 2.0) as usize).max(1).min(len / 2);
    for (i, v) in w[start..end].iter_mut().enumerate() {
        let d = i.min(len - 1 - i);
        *v = if d < taper && taper > 0 {
            0.5 - 0.5 * (std::f64::consts::PI * (d as f64 + 0.5) / taper as f64).cos()
        } else {
            1.0
        };
    }
    w
}

fn make_windows(n: usize, count: usize) -> Vec<Vec<f64>> {
    let mut v = vec![tukey_window(n, 0, n, 0.5)];
    if count >= 2 && n >= 256 {
        v.push(tukey_window(n, 0, n * 2 / 3, 0.25));
    }
    if count >= 3 && n >= 256 {
        v.push(tukey_window(n, n / 3, n, 0.25));
    }
    v
}

// ---------------------------------------------------------------------------------
// Subframes
// ---------------------------------------------------------------------------------

enum Kind {
    Constant,
    Verbatim,
    Fixed,
    Lpc(Box<QuantizedLpc>),
}

/// The best coding found so far for one subframe.
struct Choice {
    kind: Kind,
    order: usize,
    residual: Vec<i32>,
    rice: Option<RiceCoding>,
    /// Estimated total size in bits.
    bits: u64,
}

struct Subframe<'a> {
    wasted: u32,
    /// Bits per sample after removing wasted bits.
    bps: u32,
    /// Samples (already shifted right by `wasted`).
    samples: Cow<'a, [i32]>,
    choice: Choice,
}

#[derive(Default)]
struct Scratch {
    diffs: [Vec<i32>; 4],
    windowed: Vec<f64>,
    trial: Vec<i32>,
    pred: Vec<i32>,
}

fn encode_subframe<'a>(x: &'a [i32], bps: u32, cfg: &FrameConfig, sc: &mut Scratch) -> Subframe<'a> {
    let first = x[0];
    let mut or_all = 0i32;
    let mut constant = true;
    for &v in x {
        or_all |= v;
        constant &= v == first;
    }
    if constant {
        let choice = Choice { kind: Kind::Constant, order: 0, residual: Vec::new(), rice: None, bits: 8 + bps as u64 };
        return Subframe { wasted: 0, bps, samples: Cow::Borrowed(x), choice };
    }
    let wasted = (or_all.trailing_zeros()).min(bps - 1);
    let samples: Cow<'a, [i32]> =
        if wasted > 0 { Cow::Owned(x.iter().map(|&v| v >> wasted).collect()) } else { Cow::Borrowed(x) };
    let bps = bps - wasted;
    let choice = choose_coding(&samples, bps, 8 + wasted as u64, cfg, sc);
    Subframe { wasted, bps, samples, choice }
}

/// Pick the smallest coding for non-constant samples of `bps` bits; `head` is the
/// size of the subframe header in bits.
fn choose_coding(x: &[i32], bps: u32, head: u64, cfg: &FrameConfig, sc: &mut Scratch) -> Choice {
    let n = x.len();
    let level = &cfg.level;
    let mut best =
        Choice { kind: Kind::Verbatim, order: 0, residual: Vec::new(), rice: None, bits: head + n as u64 * bps as u64 };
    if n < 6 {
        return best;
    }

    // ---- fixed predictors ----
    let max_fixed = 4usize;
    let mut fixed_order = 0usize;
    let mut fixed_est = u64::MAX;
    let narrow = bps <= 28;
    if narrow {
        for d in sc.diffs.iter_mut() {
            d.clear();
            d.resize(n, 0);
        }
        let mut sums = [0u64; 5];
        sums[0] = x.iter().map(|v| v.unsigned_abs() as u64).sum();
        let (d1, rest) = sc.diffs.split_at_mut(1);
        sums[1] = diff_pass(x, &mut d1[0], 1);
        let (d2, rest) = rest.split_at_mut(1);
        sums[2] = diff_pass(&d1[0], &mut d2[0], 2);
        let (d3, d4) = rest.split_at_mut(1);
        sums[3] = diff_pass(&d2[0], &mut d3[0], 3);
        sums[4] = diff_pass(&d3[0], &mut d4[0], 4);
        for (o, &s) in sums.iter().enumerate().take(max_fixed + 1) {
            let est = rice_param((n - o) as u64, 2 * s).1 + o as u64 * bps as u64;
            if est < fixed_est {
                fixed_est = est;
                fixed_order = o;
            }
        }
    }
    let try_fixed = |best: &mut Choice, order: usize, sc: &mut Scratch| {
        let mut res = std::mem::take(&mut sc.trial);
        let ok = if narrow {
            res.clear();
            res.extend_from_slice(if order == 0 { x } else { &sc.diffs[order - 1][order..] });
            true
        } else {
            fixed_residual_wide(x, order, &mut res)
        };
        if ok {
            let rice = rice_search(&res, n, order, level.part_order, level.exact_rice);
            let bits = head + order as u64 * bps as u64 + rice.bits;
            if bits < best.bits {
                best.kind = Kind::Fixed;
                best.order = order;
                best.bits = bits;
                best.rice = Some(rice);
                std::mem::swap(&mut best.residual, &mut res);
            }
        }
        sc.trial = res;
    };

    let lpc_max = level.lpc_order.min(n - 1).min(MAX_LPC_ORDER);
    if lpc_max == 0 || n < 64 {
        if narrow {
            try_fixed(&mut best, fixed_order, sc);
        } else {
            for o in 0..=max_fixed {
                try_fixed(&mut best, o, sc);
            }
        }
        return best;
    }

    // ---- LPC ----
    let own_windows;
    let windows: &[Vec<f64>] = if n == cfg.block {
        &cfg.windows
    } else {
        own_windows = make_windows(n, level.windows);
        &own_windows
    };
    let precisions: &[u32] = match (bps <= 16, level.precision_search) {
        (true, false) => &[15],
        (true, true) => &[12, 15],
        (false, false) => &[15],
        (false, true) => &[14, 15],
    };
    let lags = lpc_max + 1;
    let pad = if lags <= 12 {
        12
    } else if lags <= 16 {
        16
    } else {
        40
    };
    let mut coefs = [[0f64; MAX_LPC_ORDER]; MAX_LPC_ORDER];
    let mut err = [0f64; MAX_LPC_ORDER + 1];
    let mut r = [0f64; MAX_LPC_ORDER + 1];
    for win in windows {
        sc.windowed.clear();
        sc.windowed.extend(x.iter().zip(win).map(|(&s, &w)| s as f64 * w));
        sc.windowed.resize(n + pad, 0.0);
        match pad {
            12 => autocorr::<12>(&sc.windowed, n, &mut r[..lags]),
            16 => autocorr::<16>(&sc.windowed, n, &mut r[..lags]),
            _ => autocorr::<40>(&sc.windowed, n, &mut r[..lags]),
        }
        let usable = levinson(&r[..lags], lpc_max, &mut coefs, &mut err);
        if usable == 0 {
            continue;
        }
        // Expected size per order from the prediction error energy.
        let mut est = [(0f64, 0usize); MAX_LPC_ORDER];
        for m in 1..=usable {
            let per_sample = (0.5 * (err[m] / n as f64).max(1e-30).log2() + 2.0).max(1.0);
            est[m - 1] = (per_sample * (n - m) as f64 + (m as u32 * (bps + precisions[0])) as f64, m);
        }
        let est = &mut est[..usable];
        let tries = if level.order_tries == 0 { usable } else { level.order_tries.min(usable) };
        if tries < usable {
            est.sort_by(|a, b| a.0.total_cmp(&b.0));
            // The estimate ignores what rounding the coefficients costs, which grows with the
            // order for tonal signals: a shorter predictor is among those tried.
            let short = (usable * 2 / 3).max(1);
            if let Some(at) = est.iter().position(|e| e.1 == short).filter(|at| tries > 1 && *at >= tries) {
                est.swap(tries - 1, at);
            }
        }
        for &(_, m) in est[..tries].iter() {
            for &precision in precisions {
                let Some(q) = quantize_lpc(&coefs[m - 1][..m], precision) else { continue };
                let mut res = std::mem::take(&mut sc.trial);
                if lpc_residual(x, &q, bps, &mut res, &mut sc.pred) {
                    let rice = rice_search(&res, n, m, level.part_order, level.exact_rice);
                    let bits = head + m as u64 * (bps + q.precision) as u64 + 9 + rice.bits;
                    if bits < best.bits {
                        best.kind = Kind::Lpc(Box::new(q));
                        best.order = m;
                        best.bits = bits;
                        best.rice = Some(rice);
                        std::mem::swap(&mut best.residual, &mut res);
                    }
                }
                sc.trial = res;
            }
        }
    }
    // The fixed estimate is close to exact, so only encode it when it can win.
    if narrow {
        if fixed_est + head < best.bits + best.bits / 64 {
            try_fixed(&mut best, fixed_order, sc);
        }
    } else {
        for o in 0..=max_fixed {
            try_fixed(&mut best, o, sc);
        }
    }
    best
}

fn write_subframe(w: &mut BitW, sf: &Subframe) {
    let n = sf.samples.len();
    let c = &sf.choice;
    let code: u64 = match &c.kind {
        Kind::Constant => 0,
        Kind::Verbatim => 1,
        Kind::Fixed => 8 + c.order as u64,
        Kind::Lpc(_) => 32 + c.order as u64 - 1,
    };
    w.put(8, (code << 1) | (sf.wasted > 0) as u64);
    if sf.wasted > 0 {
        w.zeros(sf.wasted - 1);
        w.put(1, 1);
    }
    let bps = sf.bps;
    match &c.kind {
        Kind::Constant => w.put_signed(bps, sf.samples[0]),
        Kind::Verbatim => {
            for &s in sf.samples.iter() {
                w.put_signed(bps, s);
            }
        }
        Kind::Fixed | Kind::Lpc(_) => {
            for &s in &sf.samples[..c.order] {
                w.put_signed(bps, s);
            }
            if let Kind::Lpc(q) = &c.kind {
                w.put(4, q.precision as u64 - 1);
                w.put(5, q.shift as u64);
                for &v in &q.coefs[..q.order] {
                    w.put_signed(q.precision, v);
                }
            }
            if let Some(rice) = &c.rice {
                write_residual(w, &c.residual, n, c.order, rice);
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------------

fn block_size_code(n: usize) -> (u8, u8) {
    // (code, number of extra bytes)
    match n {
        192 => (1, 0),
        576 => (2, 0),
        1152 => (3, 0),
        2304 => (4, 0),
        4608 => (5, 0),
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 => (8 + (n.trailing_zeros() as u8 - 8), 0),
        1..=256 => (6, 1),
        _ => (7, 2),
    }
}

fn sample_rate_code(sr: u32) -> (u8, u8) {
    match sr {
        88200 => (1, 0),
        176400 => (2, 0),
        192000 => (3, 0),
        8000 => (4, 0),
        16000 => (5, 0),
        22050 => (6, 0),
        24000 => (7, 0),
        32000 => (8, 0),
        44100 => (9, 0),
        48000 => (10, 0),
        96000 => (11, 0),
        _ if sr % 1000 == 0 && sr / 1000 <= 255 => (12, 1),
        _ if sr <= 65535 => (13, 2),
        _ if sr % 10 == 0 && sr / 10 <= 65535 => (14, 2),
        _ => (0, 0),
    }
}

/// Encode one frame. `chans` holds right-justified samples, all of the same length
/// (1..=65535).
fn encode_frame(cfg: &FrameConfig, frame_number: u64, chans: &[&[i32]], sc: &mut Scratch) -> Vec<u8> {
    let n = chans[0].len();
    let bps = cfg.bps;
    let mut mid_side: Option<(Vec<i32>, Vec<i32>)> = None;
    let mut subframes: Vec<Subframe> = Vec::with_capacity(chans.len());
    let mut assignment = (chans.len() - 1) as u8;
    let stereo = if chans.len() == 2 && bps < 32 { cfg.level.stereo } else { Stereo::Independent };
    if stereo != Stereo::Independent {
        let (l, r) = (chans[0], chans[1]);
        mid_side = Some((
            l.iter().zip(r).map(|(&a, &b)| (a + b) >> 1).collect(),
            l.iter().zip(r).map(|(&a, &b)| a - b).collect(),
        ));
    }
    match (&mid_side, stereo) {
        (Some((m, s)), Stereo::Estimate) => {
            let (l, r) = (chans[0], chans[1]);
            let cost = |x: &[i32]| rice_param(n as u64, 2 * order2_cost(x)).1;
            let (cl, cr, cm, cs) = (cost(l), cost(r), cost(m), cost(s));
            let options = [(cl + cr, 1u8), (cl + cs, 8), (cs + cr, 9), (cm + cs, 10)];
            assignment = options.iter().min_by_key(|o| o.0).map_or(1, |o| o.1);
            let (a, b, ba, bb): (&[i32], &[i32], u32, u32) = match assignment {
                8 => (l, s, bps, bps + 1),
                9 => (s, r, bps + 1, bps),
                10 => (m, s, bps, bps + 1),
                _ => (l, r, bps, bps),
            };
            subframes.push(encode_subframe(a, ba, cfg, sc));
            subframes.push(encode_subframe(b, bb, cfg, sc));
        }
        (Some((m, s)), _) => {
            let (l, r) = (chans[0], chans[1]);
            let mut all = [
                Some(encode_subframe(l, bps, cfg, sc)),
                Some(encode_subframe(r, bps, cfg, sc)),
                Some(encode_subframe(m, bps, cfg, sc)),
                Some(encode_subframe(s, bps + 1, cfg, sc)),
            ];
            let b = |i: usize| all[i].as_ref().map_or(0, |f| f.choice.bits);
            let options =
                [(b(0) + b(1), 1u8, 0, 1), (b(0) + b(3), 8, 0, 3), (b(3) + b(1), 9, 3, 1), (b(2) + b(3), 10, 2, 3)];
            let pick = options.iter().min_by_key(|o| o.0).copied().unwrap_or(options[0]);
            assignment = pick.1;
            subframes.extend(all[pick.2].take());
            subframes.extend(all[pick.3].take());
        }
        _ => {
            for c in chans {
                subframes.push(encode_subframe(c, bps, cfg, sc));
            }
        }
    }

    let est_bits: u64 = subframes.iter().map(|s| s.choice.bits).sum();
    let mut head = Vec::with_capacity((est_bits / 8) as usize + 128);
    let (bs_code, bs_extra) = block_size_code(n);
    let (sr_code, sr_extra) = sample_rate_code(cfg.sample_rate);
    let bps_code = match bps {
        8 => 1,
        12 => 2,
        16 => 4,
        20 => 5,
        24 => 6,
        32 => 7,
        _ => 0,
    };
    head.extend_from_slice(&[0xff, 0xf8, (bs_code << 4) | sr_code, (assignment << 4) | (bps_code << 1)]);
    write_coded_number(&mut head, frame_number);
    match bs_extra {
        1 => head.push((n - 1) as u8),
        2 => head.extend_from_slice(&((n - 1) as u16).to_be_bytes()),
        _ => {}
    }
    match (sr_code, sr_extra) {
        (12, _) => head.push((cfg.sample_rate / 1000) as u8),
        (13, _) => head.extend_from_slice(&(cfg.sample_rate as u16).to_be_bytes()),
        (14, _) => head.extend_from_slice(&((cfg.sample_rate / 10) as u16).to_be_bytes()),
        _ => {}
    }
    head.push(crc8(&head));
    let mut w = BitW::new(head, (est_bits / 8) as usize + 64);
    for sf in &subframes {
        write_subframe(&mut w, sf);
    }
    let mut out = w.finish();
    let crc = crc16(&out);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

// ---------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------

/// The `flac` encoder.
pub struct FlacEncoder {
    params: CodecParameters,
    cfg: FrameConfig,
    info: StreamInfo,
    time_base: Rational,
    /// Buffered right-justified samples per channel.
    buf: Vec<Vec<i32>>,
    /// Blocks encoded together.
    batch: usize,
    parallel: bool,
    pool: Option<rayon::ThreadPool>,
    frame_number: u64,
    samples_out: u64,
    /// pts of the first sample in `time_base` units.
    start_pts: Option<i64>,
    md5: Md5,
    md5_buf: Vec<u8>,
    fingerprint: StreamFingerprint,
    queue: VecDeque<Packet>,
    flushed: bool,
}

/// Encoder factory registered for [`CodecId::Flac`].
///
/// Options: `compression_level` (0–12, default 5).
pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(FlacEncoder::new(cfg)?))
}

impl FlacEncoder {
    pub fn new(cfg: &EncoderConfig) -> Result<FlacEncoder> {
        let p = &cfg.params;
        if p.channels == 0 || p.channels > 8 {
            return Err(Error::arg(format!("flac: unsupported channel count {} (1-8)", p.channels)));
        }
        if p.sample_rate == 0 || p.sample_rate > 1_048_575 {
            return Err(Error::arg(format!("flac: unsupported sample rate {}", p.sample_rate)));
        }
        let level: i64 = cfg.options.get_parsed("compression_level")?.unwrap_or(5);
        if !(0..=12).contains(&level) {
            return Err(Error::arg(format!("flac: compression_level {level} is out of range (0-12)")));
        }
        let fmt = match p.sample_fmt {
            Some(SampleFormat::S32) | Some(SampleFormat::F32) | Some(SampleFormat::F64) => SampleFormat::S32,
            _ => SampleFormat::S16,
        };
        // (ffmpeg calls FLAC of more than 24 bits experimental)
        let is_wide = cfg.options.get("strict") == Some("experimental")
            && !matches!(cfg.options.get_parsed::<u32>("bits_per_raw_sample")?, Some(1..=24));
        let bps = match fmt {
            SampleFormat::S16 => 16,
            _ if (17..=32).contains(&p.bits_per_sample) => p.bits_per_sample,
            _ if is_wide => 32,
            _ => 24,
        };
        let block = match cfg.options.get_parsed::<usize>("frame_size")? {
            Some(n) if (16..=65535).contains(&n) => n,
            Some(n) => return Err(Error::arg(format!("flac: invalid block size: {n}"))),
            None => block_size(p.sample_rate, level as u32),
        };
        let level = level_config(level as u32, p.sample_rate);
        let info = StreamInfo {
            min_block_size: block as u16,
            max_block_size: block as u16,
            min_frame_size: 0,
            max_frame_size: 0,
            sample_rate: p.sample_rate,
            channels: p.channels as u8,
            bits_per_sample: bps as u8,
            total_samples: 0,
            md5: [0; 16],
        };
        let mut params = CodecParameters::audio(CodecId::Flac, p.sample_rate, p.channels, fmt);
        params.bits_per_sample = bps;
        params.frame_size = block as u32;
        params.extradata = info.to_bytes().to_vec();
        let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 {
            cfg.time_base
        } else {
            Rational::new(1, p.sample_rate as i64)
        };
        let parallel = cfg.threads != 1;
        let pool =
            if cfg.threads > 1 { rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build().ok() } else { None };
        let workers = match cfg.threads {
            0 => rayon::current_num_threads(),
            n => n,
        };
        Ok(FlacEncoder {
            params,
            cfg: FrameConfig {
                windows: make_windows(block, level.windows),
                block,
                level,
                channels: p.channels as usize,
                bps,
                sample_rate: p.sample_rate,
            },
            info,
            time_base,
            buf: vec![Vec::new(); p.channels as usize],
            batch: if parallel { (workers * 4).clamp(8, 256) } else { 1 },
            parallel,
            pool,
            frame_number: 0,
            samples_out: 0,
            start_pts: None,
            md5: Md5::new(),
            md5_buf: Vec::new(),
            fingerprint: StreamFingerprint::new(),
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    /// The STREAMINFO block; complete (frame sizes, sample count, MD5) after `flush`.
    pub fn stream_info(&self) -> &StreamInfo {
        &self.info
    }

    fn encode_buffered(&mut self, flush: bool) {
        let avail = self.buf[0].len();
        let block = self.cfg.block;
        let blocks = if flush { avail.div_ceil(block) } else { avail / block };
        if blocks == 0 || (!flush && blocks < self.batch) {
            return;
        }
        let total = (blocks * block).min(avail);
        let cfg = &self.cfg;
        let buf = &self.buf;
        let first = self.frame_number;
        let encode_one = |i: usize, sc: &mut Scratch| {
            let (a, b) = (i * block, ((i + 1) * block).min(total));
            let mut chans: [&[i32]; 8] = [&[]; 8];
            for (dst, src) in chans.iter_mut().zip(buf) {
                *dst = &src[a..b];
            }
            encode_frame(cfg, first + i as u64, &chans[..cfg.channels], sc)
        };
        let md5 = &mut self.md5;
        let md5_buf = &mut self.md5_buf;
        let mut hash = || {
            let bytes = (cfg.bps as usize).div_ceil(8);
            md5_buf.clear();
            md5_buf.resize(total * cfg.channels * bytes, 0);
            let stride = bytes * cfg.channels;
            for (c, ch) in buf.iter().enumerate() {
                let frames = md5_buf.chunks_exact_mut(stride).zip(&ch[..total]);
                // Fixed-size copies per depth keep this loop free of memcpy calls.
                match bytes {
                    1 => frames.for_each(|(dst, &s)| dst[c] = s as u8),
                    2 => frames.for_each(|(dst, &s)| dst[c * 2..c * 2 + 2].copy_from_slice(&(s as i16).to_le_bytes())),
                    3 => frames.for_each(|(dst, &s)| {
                        dst[c * 3..c * 3 + 3].copy_from_slice(&[s as u8, (s >> 8) as u8, (s >> 16) as u8])
                    }),
                    _ => frames.for_each(|(dst, &s)| dst[c * 4..c * 4 + 4].copy_from_slice(&s.to_le_bytes())),
                }
            }
            md5.update(md5_buf);
        };
        let frames: Vec<Vec<u8>> = if self.parallel && blocks > 1 {
            let mut run = || {
                rayon::join(
                    || {
                        (0..blocks)
                            .into_par_iter()
                            .map_init(Scratch::default, |sc, i| encode_one(i, sc))
                            .collect::<Vec<Vec<u8>>>()
                    },
                    &mut hash,
                )
                .0
            };
            match &self.pool {
                Some(pool) => pool.install(run),
                None => run(),
            }
        } else {
            hash();
            let mut sc = Scratch::default();
            (0..blocks).map(|i| encode_one(i, &mut sc)).collect()
        };
        let sr = Rational::new(1, self.cfg.sample_rate as i64);
        let start = self.start_pts.unwrap_or(0);
        for (i, data) in frames.into_iter().enumerate() {
            let n = (((i + 1) * block).min(total) - i * block) as u64;
            let size = data.len() as u32;
            self.info.min_frame_size =
                if self.info.min_frame_size == 0 { size } else { self.info.min_frame_size.min(size) };
            self.info.max_frame_size = self.info.max_frame_size.max(size);
            self.fingerprint.update(&data);
            let pts = start + rescale(self.samples_out as i64, sr, self.time_base);
            let end = start + rescale((self.samples_out + n) as i64, sr, self.time_base);
            self.samples_out += n;
            self.frame_number += 1;
            self.queue.push_back(Packet {
                stream_index: 0,
                data,
                pts: Some(pts),
                dts: Some(pts),
                duration: end - pts,
                time_base: self.time_base,
                key: true,
                pos: None,
                ..Default::default()
            });
        }
        for ch in self.buf.iter_mut() {
            ch.drain(..total);
        }
    }
}

impl Encoder for FlacEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(af) = frame else {
            return Err(Error::arg("flac encoder: expected an audio frame"));
        };
        if self.flushed {
            return Err(Error::arg("flac encoder: frame sent after flush"));
        }
        if af.channels() != self.cfg.channels {
            return Err(Error::arg(format!(
                "flac encoder: frame has {} channels, expected {}",
                af.channels(),
                self.cfg.channels
            )));
        }
        if self.start_pts.is_none() {
            self.start_pts = Some(af.pts.map_or(0, |p| rescale(p, af.time_base, self.time_base)));
        }
        let bps = self.cfg.bps;
        let append16 = |buf: &mut [Vec<i32>], planes: &[Vec<i16>]| {
            for (dst, src) in buf.iter_mut().zip(planes) {
                dst.extend(src.iter().map(|&s| s as i32));
            }
        };
        let append32 = |buf: &mut [Vec<i32>], planes: &[Vec<i32>]| {
            let sh = 32 - bps;
            for (dst, src) in buf.iter_mut().zip(planes) {
                dst.extend(src.iter().map(|&s| s >> sh));
            }
        };
        match (&af.data, bps) {
            (AudioData::S16(p), 16) => append16(&mut self.buf, p),
            (AudioData::S32(p), b) if b > 16 => append32(&mut self.buf, p),
            (other, 16) => append16(&mut self.buf, &other.to_s16()),
            (other, _) => append32(&mut self.buf, &other.to_s32()),
        }
        self.encode_buffered(false);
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
        if self.flushed {
            return Ok(());
        }
        self.encode_buffered(true);
        self.flushed = true;
        self.info.total_samples = self.samples_out & 0xf_ffff_ffff;
        self.info.md5 = std::mem::take(&mut self.md5).finish();
        self.params.extradata = self.info.to_bytes().to_vec();
        publish_final_streaminfo(self.fingerprint, &self.info);
        Ok(())
    }
}
