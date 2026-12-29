//! Sample adaptive offset for AVX2.
use super::mc::{tier, Px, AVX2};
use std::arch::x86_64::*;

/// Edge offset; false (and nothing done) for less than sixteen samples, or without AVX2.
#[inline(always)]
pub fn edge<P: Px>(d: &mut [P], v: &[P], a: &[P], b: &[P], offset: &[i16; 4], depth: u32) -> bool {
    let n = d.len();
    assert!(v.len() == n && a.len() == n && b.len() == n && depth <= 12);
    if n < 16 || tier() < AVX2 {
        return false;
    }
    let (d, v, a, b) = (d.as_mut_ptr(), v.as_ptr(), a.as_ptr(), b.as_ptr());
    // SAFETY: the processor has AVX2, `n` is the length of all four, and samples are bytes or
    // words as `BYTES` says.
    unsafe {
        if P::BYTES {
            bytes(d.cast(), v.cast(), a.cast(), b.cast(), n, offset);
        } else {
            words(d.cast(), v.cast(), a.cast(), b.cast(), n, offset, ((1 << depth) - 1) as i16);
        }
    }
    true
}

/// By how much a sample is moved: its place is 2, one less or more for every neighbour that is
/// larger or smaller.
fn table(offset: &[i16; 4]) -> [i8; 16] {
    let mut table = [0i8; 16];
    for (at, o) in [0, 1, 3, 4].into_iter().zip(offset) {
        // (the upper halves, for words)
        (table[at], table[at + 8]) = (*o as i8, (*o >> 8) as i8);
    }
    table
}

/// # Safety
/// Pointers are valid for `n` samples, 16 at least.
#[target_feature(enable = "avx2")]
unsafe fn bytes(d: *mut u8, v: *const u8, a: *const u8, b: *const u8, n: usize, offset: &[i16; 4]) {
    let table = table(offset);
    unsafe {
        let table = _mm_loadu_si128(table.as_ptr().cast());
        macro_rules! group {
            ($i:expr, $load:ident $store:ident $xor:ident $set:ident $gt:ident $add:ident $sub:ident $adds:ident
             $shuffle:ident, $table:expr) => {{
                let i = $i;
                // (there is no comparison of bytes without a sign)
                let half = $set(-128);
                let get = |p: *const u8| $xor($load(p.add(i).cast()), half);
                let (v, a, b) = (get(v), get(a), get(b));
                let below = $add($gt(a, v), $gt(b, v));
                let above = $add($gt(v, a), $gt(v, b));
                let k = $sub($add($set(2), below), above);
                $store(d.add(i).cast(), $xor($adds(v, $shuffle($table, k)), half));
            }};
        }
        // the last group may take some samples again
        if n >= 32 {
            let table = _mm256_broadcastsi128_si256(table);
            for i in (0..n).step_by(32) {
                group!(i.min(n - 32), _mm256_loadu_si256 _mm256_storeu_si256 _mm256_xor_si256 _mm256_set1_epi8
                    _mm256_cmpgt_epi8 _mm256_add_epi8 _mm256_sub_epi8 _mm256_adds_epi8 _mm256_shuffle_epi8, table);
            }
        } else {
            for i in [0, n - 16] {
                group!(i, _mm_loadu_si128 _mm_storeu_si128 _mm_xor_si128 _mm_set1_epi8
                    _mm_cmpgt_epi8 _mm_add_epi8 _mm_sub_epi8 _mm_adds_epi8 _mm_shuffle_epi8, table);
            }
        }
    }
}

/// # Safety
/// As for `bytes`.
#[target_feature(enable = "avx2")]
unsafe fn words(d: *mut u16, v: *const u16, a: *const u16, b: *const u16, n: usize, offset: &[i16; 4], max: i16) {
    let table = table(offset);
    unsafe {
        let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast()));
        for i in (0..n).step_by(16) {
            let i = i.min(n - 16);
            let get = |p: *const u16| _mm256_loadu_si256(p.add(i).cast());
            let (v, a, b) = (get(v), get(a), get(b));
            let below = _mm256_add_epi16(_mm256_cmpgt_epi16(a, v), _mm256_cmpgt_epi16(b, v));
            let above = _mm256_add_epi16(_mm256_cmpgt_epi16(v, a), _mm256_cmpgt_epi16(v, b));
            let k = _mm256_sub_epi16(_mm256_add_epi16(_mm256_set1_epi16(2), below), above);
            // the place of the lower and that of the upper half
            let k = _mm256_add_epi16(_mm256_or_si256(k, _mm256_slli_epi16::<8>(k)), _mm256_set1_epi16(0x800));
            let x = _mm256_add_epi16(v, _mm256_shuffle_epi8(table, k));
            let x = _mm256_min_epi16(_mm256_max_epi16(x, _mm256_setzero_si256()), _mm256_set1_epi16(max));
            _mm256_storeu_si256(d.add(i).cast(), x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<P: Px + Into<i32> + TryFrom<i32> + PartialEq + std::fmt::Debug>(depth: u32) {
        let max = (1i32 << depth) - 1;
        let mut seed = 7u32;
        let mut any = |n: i32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) as i32 % n
        };
        for round in 0..600 {
            let n = 16 + any(70) as usize;
            // few different values, near one end of the range
            let from = if round % 2 == 0 { 0 } else { max - 3 };
            let mut line = || (0..n).map(|_| P::try_from(from + any(4)).unwrap_or_default()).collect::<Vec<P>>();
            let (v, a, b) = (line(), line(), line());
            let limit = if depth == 8 { 8 } else { 32 };
            let offset = [0; 4].map(|_: i16| (any(2 * limit - 1) - limit + 1) as i16);
            let mut d = vec![P::default(); n];
            if !edge(&mut d, &v, &a, &b, &offset, depth) {
                return;
            }
            for i in 0..n {
                let (x, a, b): (i32, i32, i32) = (v[i].into(), a[i].into(), b[i].into());
                let k = (x - a).signum() + (x - b).signum();
                let o = [offset[0], offset[1], 0, offset[2], offset[3]][(k + 2) as usize] as i32;
                let is: i32 = d[i].into();
                assert_eq!(is, (x + o).clamp(0, max), "{n} samples, {i}: {x} between {a} and {b}, {offset:?}");
            }
        }
    }

    #[test]
    fn edge_offset_follows_the_formula() {
        check::<u8>(8);
        check::<u16>(10);
        check::<u16>(12);
    }
}
