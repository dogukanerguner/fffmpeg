//! Encoder side Huffman coding: bit-cost tables for all spectral codebooks,
//! optimal sectioning and the spectral / scalefactor writers.

use crate::tables::*;
use fffmpeg_core::bits::BitWriter;
use std::sync::OnceLock;

/// Largest absolute value representable per codebook (index 0 = zero book).
#[cfg(test)]
pub const BOOK_LAV: [i32; 12] = [0, 1, 1, 2, 2, 4, 4, 7, 7, 12, 12, 8191];
/// Cost marker for "codebook cannot represent this band".
pub const INF: u32 = 1 << 28;
/// Largest quantised magnitude that the escape codebook can carry.
pub const MAX_QUANT: i32 = 8191;

fn book(b: usize) -> &'static [u32] {
    match b {
        1 => &HCB1,
        2 => &HCB2,
        3 => &HCB3,
        4 => &HCB4,
        5 => &HCB5,
        6 => &HCB6,
        7 => &HCB7,
        8 => &HCB8,
        9 => &HCB9,
        10 => &HCB10,
        _ => &HCB11,
    }
}

#[inline]
fn len_of(e: u32) -> u32 {
    e & 31
}

/// Bit-cost lookup tables (code length plus sign bits), several codebooks packed
/// into each entry so that one pass over a band prices many books at once.
pub struct CostTables {
    /// signed quad index (values -1..=1): books 1, 2 in 16-bit fields.
    q12: [u32; 81],
    /// unsigned quad index (magnitudes 0..=2): books 3, 4.
    q34: [u32; 81],
    /// signed pair index (values -4..=4): books 5, 6.
    p56: [u32; 81],
    /// unsigned pair index `8a+b` (magnitudes 0..=7): books 7, 8, 9, 10, 11 in 12-bit fields.
    p7: [u64; 64],
    /// unsigned pair index `13a+b` (magnitudes 0..=12): books 9, 10, 11 in 16-bit fields.
    p9: [u64; 169],
    /// unsigned pair index `17a+b` (magnitudes clipped to 16): book 11.
    p11: [u8; 289],
    /// Bits for coding an all-zero band with each codebook, per coefficient pair
    /// (books 1-4 use half the quad cost, rounded up when summed).
    pub zero_quad: [u32; 12],
}

pub fn cost_tables() -> &'static CostTables {
    static T: OnceLock<CostTables> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = CostTables {
            q12: [0; 81],
            q34: [0; 81],
            p56: [0; 81],
            p7: [0; 64],
            p9: [0; 169],
            p11: [0; 289],
            zero_quad: [0; 12],
        };
        for i in 0..81 {
            t.q12[i] = len_of(HCB1[i]) | len_of(HCB2[i]) << 16;
            let nz = [i / 27, (i / 9) % 3, (i / 3) % 3, i % 3].iter().filter(|&&v| v != 0).count() as u32;
            t.q34[i] = (len_of(HCB3[i]) + nz) | (len_of(HCB4[i]) + nz) << 16;
            t.p56[i] = len_of(HCB5[i]) | len_of(HCB6[i]) << 16;
        }
        for a in 0..8usize {
            for b in 0..8usize {
                let nz = (a != 0) as u64 + (b != 0) as u64;
                let l7 = len_of(HCB7[a * 8 + b]) as u64 + nz;
                let l8 = len_of(HCB8[a * 8 + b]) as u64 + nz;
                let l9 = len_of(HCB9[a * 13 + b]) as u64 + nz;
                let l10 = len_of(HCB10[a * 13 + b]) as u64 + nz;
                let l11 = len_of(HCB11[a * 17 + b]) as u64 + nz;
                t.p7[a * 8 + b] = l7 | l8 << 12 | l9 << 24 | l10 << 36 | l11 << 48;
            }
        }
        for a in 0..13usize {
            for b in 0..13usize {
                let nz = (a != 0) as u64 + (b != 0) as u64;
                let l9 = len_of(HCB9[a * 13 + b]) as u64 + nz;
                let l10 = len_of(HCB10[a * 13 + b]) as u64 + nz;
                let l11 = len_of(HCB11[a * 17 + b]) as u64 + nz;
                t.p9[a * 13 + b] = l9 | l10 << 16 | l11 << 32;
            }
        }
        for a in 0..17usize {
            for b in 0..17usize {
                let nz = (a != 0) as u32 + (b != 0) as u32;
                t.p11[a * 17 + b] = (len_of(HCB11[a * 17 + b]) + nz) as u8;
            }
        }
        // cost of four zero coefficients
        t.zero_quad[1] = len_of(HCB1[40]);
        t.zero_quad[2] = len_of(HCB2[40]);
        t.zero_quad[3] = len_of(HCB3[0]);
        t.zero_quad[4] = len_of(HCB4[0]);
        t.zero_quad[5] = 2 * len_of(HCB5[40]);
        t.zero_quad[6] = 2 * len_of(HCB6[40]);
        t.zero_quad[7] = 2 * len_of(HCB7[0]);
        t.zero_quad[8] = 2 * len_of(HCB8[0]);
        t.zero_quad[9] = 2 * len_of(HCB9[0]);
        t.zero_quad[10] = 2 * len_of(HCB10[0]);
        t.zero_quad[11] = 2 * len_of(HCB11[0]);
        t
    })
}

/// Number of bits of an escape sequence for magnitude `v >= 16`.
#[inline]
fn esc_bits(v: u32) -> u32 {
    let n = 31 - v.leading_zeros() - 4;
    2 * n + 5
}

/// Price the band `q` (length a multiple of 4, largest magnitude `maxabs`) with every
/// codebook. `cost[0]` is only finite for an all-zero band.
pub fn band_costs(t: &CostTables, q: &[i16], maxabs: i32, cost: &mut [u32; 12]) {
    *cost = [INF; 12];
    if maxabs == 0 {
        cost[0] = 0;
        let quads = (q.len() / 4) as u32;
        for b in 1..12 {
            // +1: the scalefactor (delta 0) that a coded zero band still carries
            cost[b] = quads * t.zero_quad[b] + 1;
        }
        return;
    }
    if maxabs <= 2 {
        let mut acc34 = 0u32;
        if maxabs == 1 {
            let mut acc12 = 0u32;
            for c in q.chunks_exact(4) {
                let s = (27 * c[0] as i32 + 9 * c[1] as i32 + 3 * c[2] as i32 + c[3] as i32 + 40) as usize;
                let u = (27 * c[0].unsigned_abs()
                    + 9 * c[1].unsigned_abs()
                    + 3 * c[2].unsigned_abs()
                    + c[3].unsigned_abs()) as usize;
                acc12 += t.q12[s];
                acc34 += t.q34[u];
            }
            cost[1] = acc12 & 0xffff;
            cost[2] = acc12 >> 16;
        } else {
            for c in q.chunks_exact(4) {
                let u = (27 * c[0].unsigned_abs()
                    + 9 * c[1].unsigned_abs()
                    + 3 * c[2].unsigned_abs()
                    + c[3].unsigned_abs()) as usize;
                acc34 += t.q34[u & 127];
            }
        }
        cost[3] = acc34 & 0xffff;
        cost[4] = acc34 >> 16;
    }
    if maxabs <= 7 {
        let mut acc = 0u64;
        if maxabs <= 4 {
            let mut acc56 = 0u32;
            for c in q.chunks_exact(2) {
                let s = (9 * c[0] as i32 + c[1] as i32 + 40) as usize;
                let u = (8 * c[0].unsigned_abs() + c[1].unsigned_abs()) as usize;
                acc56 += t.p56[s % 81];
                acc += t.p7[u & 63];
            }
            cost[5] = acc56 & 0xffff;
            cost[6] = acc56 >> 16;
        } else {
            for c in q.chunks_exact(2) {
                let u = (8 * c[0].unsigned_abs() + c[1].unsigned_abs()) as usize;
                acc += t.p7[u & 63];
            }
        }
        cost[7] = (acc & 0xfff) as u32;
        cost[8] = ((acc >> 12) & 0xfff) as u32;
        cost[9] = ((acc >> 24) & 0xfff) as u32;
        cost[10] = ((acc >> 36) & 0xfff) as u32;
        cost[11] = ((acc >> 48) & 0xfff) as u32;
    } else if maxabs <= 12 {
        let mut acc = 0u64;
        for c in q.chunks_exact(2) {
            let u = (13 * c[0].unsigned_abs() + c[1].unsigned_abs()) as usize;
            acc += t.p9[u % 169];
        }
        cost[9] = (acc & 0xffff) as u32;
        cost[10] = ((acc >> 16) & 0xffff) as u32;
        cost[11] = ((acc >> 32) & 0xffff) as u32;
    } else {
        let mut acc = 0u32;
        for c in q.chunks_exact(2) {
            let a = c[0].unsigned_abs() as u32;
            let b = c[1].unsigned_abs() as u32;
            if a >= 16 {
                acc += esc_bits(a);
            }
            if b >= 16 {
                acc += esc_bits(b);
            }
            acc += t.p11[(a.min(16) * 17 + b.min(16)) as usize] as u32;
        }
        cost[11] = acc;
    }
}

/// Choose the codebook of every band by dynamic programming over sections.
///
/// `costs[b][cb]` are the band prices, `group_starts[b]` marks bands that begin a
/// window group (sections may not span groups), `len_bits` is 5 (long) or 3 (short).
/// Writes the chosen books to `books` and returns the spectral plus section bits.
pub fn choose_sections(
    costs: &[[u32; 12]],
    group_start: &[bool],
    len_bits: u32,
    books: &mut [u8],
    trace: &mut [[u8; 12]],
) -> u32 {
    let n = costs.len();
    if n == 0 {
        return 0;
    }
    let hdr = 4 + len_bits;
    let mut dp = [INF; 12];
    for cb in 0..12 {
        dp[cb] = costs[0][cb].saturating_add(hdr).min(INF);
    }
    for b in 1..n {
        let mut best = INF;
        let mut best_cb = 0u8;
        for cb in 0..12 {
            if dp[cb] < best {
                best = dp[cb];
                best_cb = cb as u8;
            }
        }
        let switch = best + hdr;
        let c = &costs[b];
        let tr = &mut trace[b];
        if group_start[b] {
            for cb in 0..12 {
                tr[cb] = best_cb;
                dp[cb] = (switch + c[cb]).min(INF);
            }
        } else {
            for cb in 0..12 {
                // staying in the same section is free; ties favour staying
                if dp[cb] <= switch {
                    tr[cb] = cb as u8;
                    dp[cb] = (dp[cb] + c[cb]).min(INF);
                } else {
                    tr[cb] = best_cb;
                    dp[cb] = (switch + c[cb]).min(INF);
                }
            }
        }
    }
    let mut best = INF;
    let mut cb = 0u8;
    for i in 0..12 {
        if dp[i] < best {
            best = dp[i];
            cb = i as u8;
        }
    }
    for b in (0..n).rev() {
        books[b] = cb;
        if b > 0 {
            cb = trace[b][cb as usize];
        }
    }
    // Account for section length escapes exactly.
    let esc = (1u32 << len_bits) - 1;
    let mut extra = 0;
    let mut run = 1u32;
    for b in 1..=n {
        if b < n && books[b] == books[b - 1] && !group_start[b] {
            run += 1;
        } else {
            extra += (run / esc) * len_bits;
            run = 1;
        }
    }
    best + extra
}

/// Code length of a scalefactor delta (`-60..=60`).
#[inline]
pub fn sf_bits(delta: i32) -> u32 {
    len_of(HCB_SF[(delta + 60) as usize])
}

#[inline]
pub fn put_sf(w: &mut BitWriter, delta: i32) {
    let e = HCB_SF[(delta + 60) as usize];
    w.put(e & 31, e >> 5);
}

/// Write the coefficients of one band with codebook `cb` (1..=11).
pub fn put_spectrum(w: &mut BitWriter, cb: u8, q: &[i16]) {
    let tab = book(cb as usize);
    match cb {
        1 | 2 => {
            for c in q.chunks_exact(4) {
                let s = (27 * c[0] as i32 + 9 * c[1] as i32 + 3 * c[2] as i32 + c[3] as i32 + 40) as usize;
                let e = tab[s];
                w.put(e & 31, e >> 5);
            }
        }
        3 | 4 => {
            for c in q.chunks_exact(4) {
                let u = (27 * c[0].unsigned_abs()
                    + 9 * c[1].unsigned_abs()
                    + 3 * c[2].unsigned_abs()
                    + c[3].unsigned_abs()) as usize;
                let e = tab[u];
                let mut code = e >> 5;
                let mut len = e & 31;
                for &v in c {
                    if v != 0 {
                        code = code << 1 | (v < 0) as u32;
                        len += 1;
                    }
                }
                w.put(len, code);
            }
        }
        5 | 6 => {
            for c in q.chunks_exact(2) {
                let s = (9 * c[0] as i32 + c[1] as i32 + 40) as usize;
                let e = tab[s];
                w.put(e & 31, e >> 5);
            }
        }
        7..=10 => {
            let m = if cb <= 8 { 8 } else { 13 };
            for c in q.chunks_exact(2) {
                let u = (m * c[0].unsigned_abs() + c[1].unsigned_abs()) as usize;
                let e = tab[u];
                let mut code = e >> 5;
                let mut len = e & 31;
                for &v in c {
                    if v != 0 {
                        code = code << 1 | (v < 0) as u32;
                        len += 1;
                    }
                }
                w.put(len, code);
            }
        }
        _ => {
            for c in q.chunks_exact(2) {
                let a = c[0].unsigned_abs() as u32;
                let b = c[1].unsigned_abs() as u32;
                let e = tab[(a.min(16) * 17 + b.min(16)) as usize];
                let mut code = e >> 5;
                let mut len = e & 31;
                for &v in c {
                    if v != 0 {
                        code = code << 1 | (v < 0) as u32;
                        len += 1;
                    }
                }
                w.put(len, code);
                for v in [a, b] {
                    if v >= 16 {
                        let n = 31 - v.leading_zeros() - 4;
                        // n ones, a zero, then n+4 bits
                        w.put(n + 1, ((1u32 << n) - 1) << 1);
                        w.put(n + 4, v - (1 << (n + 4)));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *seed >> 8
    }

    /// Kraft equality: every codebook is a complete prefix code.
    #[test]
    fn codebooks_are_complete_prefix_codes() {
        let all: [&[u32]; 12] =
            [&HCB1, &HCB2, &HCB3, &HCB4, &HCB5, &HCB6, &HCB7, &HCB8, &HCB9, &HCB10, &HCB11, &HCB_SF];
        for (i, t) in all.iter().enumerate() {
            let mut kraft = 0u64;
            for &e in t.iter() {
                kraft += 1u64 << (32 - (e & 31));
            }
            assert_eq!(kraft, 1u64 << 32, "book {}", i + 1);
            // prefix-free
            let mut v: Vec<(u32, u32)> = t.iter().map(|&e| ((e >> 5) << (32 - (e & 31)), e & 31)).collect();
            v.sort();
            for w in v.windows(2) {
                let (c0, l0) = w[0];
                let (c1, _) = w[1];
                assert!(c1 >> (32 - l0) != c0 >> (32 - l0), "book {} not prefix free", i + 1);
            }
        }
    }

    /// The priced cost equals the number of bits actually written, for all books.
    #[test]
    fn cost_matches_written_bits() {
        let t = cost_tables();
        let mut seed = 99;
        for &lav in &[1i32, 2, 4, 7, 12, 15, 16, 17, 40, 300, 8191] {
            for _ in 0..200 {
                let n = 4 * (1 + lcg(&mut seed) as usize % 12);
                let mut q = vec![0i16; n];
                for v in q.iter_mut() {
                    let m = (lcg(&mut seed) % (lav as u32 + 1)) as i16;
                    *v = if lcg(&mut seed) & 1 == 0 { m } else { -m };
                    if lcg(&mut seed) % 3 == 0 {
                        *v = 0;
                    }
                }
                let maxabs = q.iter().map(|v| v.unsigned_abs() as i32).max().unwrap();
                let mut cost = [0u32; 12];
                band_costs(t, &q, maxabs, &mut cost);
                for cb in 1..12usize {
                    if maxabs > BOOK_LAV[cb] {
                        assert_eq!(cost[cb], INF);
                        continue;
                    }
                    let mut w = BitWriter::new();
                    put_spectrum(&mut w, cb as u8, &q);
                    let expect = w.bit_len() as u32 + (maxabs == 0) as u32;
                    assert_eq!(cost[cb], expect, "cb {cb} lav {lav} q {q:?}");
                }
            }
        }
    }
}
