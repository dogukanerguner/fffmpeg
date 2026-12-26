//! ALAC's adaptive Golomb-Rice coder: the parameter follows a running mean of the coded
//! values, runs of zeros are coded as a count, and values with a quotient above 8 are
//! escaped.
use crate::flac::encoder::BitW;

/// History multiplier, initial history and largest parameter, as stated in the cookie.
pub(super) const HISTORY_MULT: u32 = 40;
pub(super) const INITIAL_HISTORY: u32 = 10;
pub(super) const RICE_LIMIT: u32 = 14;

const HISTORY_SHIFT: u32 = 9;
/// Quotients from here on are escaped.
const ESCAPE: u32 = 9;

/// `ceil(2^40 / (2^k - 1))`: exact division by `2^k - 1` for dividends below `9 * 2^14`.
const RECIPROCAL: [u64; RICE_LIMIT as usize + 1] = {
    let mut t = [0u64; RICE_LIMIT as usize + 1];
    let mut k = 1;
    while k <= RICE_LIMIT as usize {
        let m = (1u64 << k) - 1;
        t[k] = (1u64 << 40).div_ceil(m);
        k += 1;
    }
    t
};

/// Code `n` with parameter `k` (1..=14); escaped values take `wide` bits.
#[inline(always)]
fn put_value(w: &mut BitW, n: u32, k: u32, wide: u32) {
    let m = (1u32 << k) - 1;
    if n < ESCAPE * m {
        let q = ((n as u64 * RECIPROCAL[k as usize]) >> 40) as u32;
        let r = n - q * m;
        // q ones, a zero, then r + 1 in k bits; r = 0 is the all-zero code of k - 1 bits
        let short = (r == 0) as u32;
        let tail = (r + 1 - short) as u64;
        let len = q + 1 + k - short;
        w.put(len, (((1u64 << q) - 1) << (len - q)) | tail);
    } else {
        w.put(ESCAPE + wide, (0x1ffu64 << wide) | n as u64);
    }
}

/// Code the prediction residual of one channel. `bits` is the width of an escaped value.
///
/// Returns false when the data hit the one case in which decoders disagree about the
/// history update (a value of exactly 0xffff right after a run of zeros); the caller then
/// stores the samples uncompressed.
#[must_use]
pub(super) fn encode(w: &mut BitW, res: &[i32], bits: u32) -> bool {
    let mut history = INITIAL_HISTORY;
    let mut after_run = 0u32;
    let mut i = 0;
    let n = res.len();
    while i < n {
        let k = (31 - ((history >> HISTORY_SHIFT) + 3).leading_zeros()).min(RICE_LIMIT);
        let r = res[i];
        i += 1;
        let x = ((r << 1) ^ (r >> 31)) as u32;
        // a value after a run that did not reach its maximum cannot be 0
        put_value(w, x - after_run, k, bits);
        if x > 0xffff {
            history = 0xffff;
        } else {
            history = history + x * HISTORY_MULT - ((history * HISTORY_MULT) >> HISTORY_SHIFT);
        }
        if after_run == 1 && x == 0x10000 {
            return false;
        }
        after_run = 0;
        if history < 128 && i < n {
            let start = i;
            while i < n && res[i] == 0 {
                i += 1;
            }
            // (blocks are far shorter than the 65535 a run can count)
            let run = (i - start) as u32;
            let k = history.leading_zeros() - 24 + ((history + 16) >> 6);
            put_value(w, run, k, 16);
            after_run = 1;
            history = 0;
        }
    }
    true
}

/// Estimated size in bits of a coded residual: the entropy a well adapted Rice coder
/// reaches, block by block.
pub(super) fn estimate(res: &[i32]) -> u64 {
    res.chunks(128)
        .map(|c| {
            let sum = crate::flac::encoder::folded_sum(c);
            let n = c.len() as u64;
            let mean = sum / n;
            if mean == 0 {
                return sum * 6 + 1;
            }
            let k = 63 - mean.leading_zeros() as u64;
            n * (k + 1) + ((sum.saturating_sub(n * ((1 << k) - 1) / 2)) >> k)
        })
        .sum()
}
