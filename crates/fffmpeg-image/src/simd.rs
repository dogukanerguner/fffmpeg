//! The kernels of this crate that use CPU specific instructions, each with a
//! portable twin that produces the same result:
//!
//! * CRC-32 with the ARMv8 CRC instructions, or by carry-less multiplication
//!   (PCLMULQDQ, selected at run time) on x86-64;
//! * PNG Paeth reconstruction of several rows at once with NEON or SSE2;
//! * the search for the nearest palette entry with NEON or AVX2 (selected at run time).
//!
//! This is the only module of the crate that contains `unsafe` code. Every `unsafe`
//! block only executes instructions of a target feature that the `cfg` guarding it
//! proves to be statically enabled, or that was detected on the running CPU; all memory
//! access goes through bounds checked slices.
#![allow(unsafe_code)]

use crate::quant::Channels;

/// [`filter_row_portable`](crate::png::filter_row_portable) compiled for the
/// instruction set of `tier` (capped at what the running CPU supports). The filters and
/// their cost are byte loops the compiler vectorises: with AVX2 they run 32 samples per
/// step and get `pabsb` / `pblendvb`, which the x86-64 baseline (SSE2) lacks. Integer
/// code, so every tier gives the same bytes.
pub(crate) fn png_filter_row(
    tier: fffmpeg_core::cpu::Tier,
    pred: crate::png::Pred,
    cur: &[u8],
    prev: &[u8],
    bpp: usize,
    out: &mut [u8],
    scratch: &mut [Vec<u8>; 3],
) {
    use crate::png::filter_row_portable;
    #[cfg(target_arch = "x86_64")]
    {
        use crate::png::Pred;
        use fffmpeg_core::cpu::{detected, Tier};
        // The portable function is `#[inline(always)]`: its body is compiled again here.
        #[target_feature(enable = "avx2")]
        fn avx2(pred: Pred, cur: &[u8], prev: &[u8], bpp: usize, out: &mut [u8], scratch: &mut [Vec<u8>; 3]) {
            filter_row_portable(pred, cur, prev, bpp, out, scratch)
        }
        if tier.min(detected()) >= Tier::Avx2 {
            // SAFETY: the running CPU supports AVX2 (`cpu::detected` says so).
            return unsafe { avx2(pred, cur, prev, bpp, out, scratch) };
        }
    }
    let _ = tier;
    filter_row_portable(pred, cur, prev, bpp, out, scratch)
}

/// Continue a CRC-32 (IEEE) with hardware support. `None` when this build / CPU / input
/// length has none.
#[inline]
pub(crate) fn crc32_update(crc: u32, data: &[u8]) -> Option<u32> {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        use core::arch::aarch64::{__crc32b, __crc32d};
        let mut c = !crc;
        let mut chunks = data.chunks_exact(32);
        // SAFETY: the `crc` target feature is statically enabled (see the `cfg`).
        unsafe {
            for ch in &mut chunks {
                for w in ch.chunks_exact(8) {
                    c = __crc32d(c, u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]));
                }
            }
            for &b in chunks.remainder() {
                c = __crc32b(c, b);
            }
        }
        Some(!c)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if clmul::available() {
            clmul::crc32_update(crc, data)
        } else {
            None
        }
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "crc"), target_arch = "x86_64")))]
    {
        let _ = (crc, data);
        None
    }
}

/// The palette entry closest to every colour of `of`, as `quant::nearest_one` finds it, sixteen
/// or eight entries at a time. `false`: there is no fast way here.
pub(crate) fn nearest(channels: &Channels, of: &[[i32; 3]], out: &mut Vec<u16>) -> bool {
    #[cfg(target_arch = "x86_64")]
    if fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2 {
        // SAFETY: the processor has AVX2.
        unsafe { nearest_avx2(channels, of, out) };
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        nearest_neon(channels, of, out);
        return true;
    }
    #[allow(unreachable_code)]
    {
        let _ = (channels, of, out);
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn nearest_avx2(channels: &Channels, of: &[[i32; 3]], out: &mut Vec<u16>) {
    use core::arch::x86_64::*;
    // SAFETY: 32 bytes.
    let load = |a: &[i16; 16]| unsafe { _mm256_loadu_si256(a.as_ptr().cast()) };
    let [pr, pg, pb] = channels.rgb.each_ref().map(|c| c.as_chunks::<16>().0);
    let groups = channels.n.div_ceil(16);
    let (weights, zero) = (_mm256_set1_epi32(5 << 16 | 3), _mm256_setzero_si256());
    // (`unpack` leaves the lanes where they are)
    let low = _mm256_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11);
    let high = _mm256_setr_epi32(4, 5, 6, 7, 12, 13, 14, 15);
    out.extend(of.iter().map(|&[r, g, b]| {
        let [r, g, b] = [r, g, b].map(|v| _mm256_set1_epi16(v as i16));
        let mut best = _mm256_set1_epi32(i32::MAX);
        let mut first = zero;
        for ((pr, pg), pb) in pr.iter().zip(pg).zip(pb).take(groups) {
            let (dr, dg) = (_mm256_sub_epi16(r, load(pr)), _mm256_sub_epi16(g, load(pg)));
            let db = _mm256_sub_epi16(b, load(pb));
            for (rg, b0, index) in [
                (_mm256_unpacklo_epi16(dr, dg), _mm256_unpacklo_epi16(db, zero), low),
                (_mm256_unpackhi_epi16(dr, dg), _mm256_unpackhi_epi16(db, zero), high),
            ] {
                let d = _mm256_madd_epi16(rg, _mm256_mullo_epi16(rg, weights));
                let e = _mm256_madd_epi16(b0, _mm256_add_epi16(b0, b0));
                let key = _mm256_or_si256(_mm256_slli_epi32::<8>(_mm256_add_epi32(d, e)), index);
                best = _mm256_min_epi32(best, _mm256_add_epi32(key, first));
            }
            first = _mm256_add_epi32(first, _mm256_set1_epi32(16));
        }
        let best = _mm_min_epi32(_mm256_castsi256_si128(best), _mm256_extracti128_si256::<1>(best));
        let best = _mm_min_epi32(best, _mm_shuffle_epi32::<0b01_00_11_10>(best));
        let best = _mm_min_epi32(best, _mm_shuffle_epi32::<0b10_11_00_01>(best));
        (_mm_cvtsi128_si32(best) & 0xff) as u16
    }));
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn nearest_neon(channels: &Channels, of: &[[i32; 3]], out: &mut Vec<u16>) {
    use core::arch::aarch64::*;
    let [pr, pg, pb] = channels.rgb.each_ref().map(|c| c.as_chunks::<8>().0);
    let groups = channels.n.div_ceil(8);
    // SAFETY: NEON is always there, and every load has eight or four values.
    unsafe {
        let start = vld1q_u32([0, 1, 2, 3].as_ptr());
        out.extend(of.iter().map(|&[r, g, b]| {
            let [r, g, b] = [r, g, b].map(|v| vdupq_n_s16(v as i16));
            let (mut best0, mut best1) = (vdupq_n_u32(u32::MAX), vdupq_n_u32(u32::MAX));
            let (mut low, mut high) = (start, vaddq_u32(start, vdupq_n_u32(4)));
            for ((pr, pg), pb) in pr.iter().zip(pg).zip(pb).take(groups) {
                let dr = vsubq_s16(r, vld1q_s16(pr.as_ptr()));
                let dg = vsubq_s16(g, vld1q_s16(pg.as_ptr()));
                let db = vsubq_s16(b, vld1q_s16(pb.as_ptr()));
                let (r3, g5, b2) = (vmulq_n_s16(dr, 3), vmulq_n_s16(dg, 5), vaddq_s16(db, db));
                let d0 = vmull_s16(vget_low_s16(dr), vget_low_s16(r3));
                let d0 = vmlal_s16(d0, vget_low_s16(dg), vget_low_s16(g5));
                let d0 = vmlal_s16(d0, vget_low_s16(db), vget_low_s16(b2));
                let d1 = vmlal_high_s16(vmlal_high_s16(vmull_high_s16(dr, r3), dg, g5), db, b2);
                best0 = vminq_u32(best0, vsliq_n_u32::<8>(low, vreinterpretq_u32_s32(d0)));
                best1 = vminq_u32(best1, vsliq_n_u32::<8>(high, vreinterpretq_u32_s32(d1)));
                (low, high) = (vaddq_u32(low, vdupq_n_u32(8)), vaddq_u32(high, vdupq_n_u32(8)));
            }
            (vminvq_u32(vminq_u32(best0, best1)) & 0xff) as u16
        }));
    }
}

/// CRC-32 by folding with carry-less multiplications (V. Gopal et al., "Fast CRC
/// Computation for Generic Polynomials Using PCLMULQDQ Instruction", Intel 2009): four
/// 128 bit lanes are folded over the input 64 bytes at a time, then reduced to 32 bits
/// with a Barrett reduction.
#[cfg(target_arch = "x86_64")]
mod clmul {
    use core::arch::x86_64::*;

    /// Shortest input the folding handles.
    const MIN: usize = 64;

    /// Whether the running CPU has the instructions (and `FFFMPEG_SIMD` allows them).
    #[inline]
    pub(super) fn available() -> bool {
        fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Sse41 && std::arch::is_x86_feature_detected!("pclmulqdq")
    }

    /// `None` for inputs shorter than 64 bytes. The caller checked [`available`].
    #[inline]
    pub(super) fn crc32_update(crc: u32, data: &[u8]) -> Option<u32> {
        if data.len() < MIN {
            return None;
        }
        let (blocks, tail) = data.split_at(data.len() & !15);
        // SAFETY: `available` detected PCLMULQDQ and SSE4.1 on the running CPU.
        let c = unsafe { fold(!crc, blocks) };
        Some(crate::zlib::crc32_update_table(!c, tail))
    }

    #[inline(always)]
    fn load(block: &[u8]) -> __m128i {
        let b: [u8; 16] = block.try_into().unwrap_or([0; 16]);
        // SAFETY: SSE2 is part of the x86-64 baseline; the pointer covers 16 bytes.
        unsafe { _mm_loadu_si128(b.as_ptr().cast()) }
    }

    /// Fold `data` (a multiple of 16 bytes, at least 64) into the raw (not inverted)
    /// CRC state `c` and return the new raw state.
    #[target_feature(enable = "pclmulqdq,sse4.1")]
    fn fold(c: u32, data: &[u8]) -> u32 {
        // x^(n) mod P for the fold distances, bit reflected (see the paper).
        let k1k2 = _mm_set_epi64x(0x0001_c6e4_1596, 0x0001_5444_2bd4);
        let k3k4 = _mm_set_epi64x(0x0000_ccaa_009e, 0x0001_7519_97d0);
        let k5 = _mm_set_epi64x(0, 0x0001_63cd_6124);
        let poly = _mm_set_epi64x(0x0001_f701_1641, 0x0001_db71_0641);
        let fold1 = |x: __m128i, k: __m128i, next: __m128i| -> __m128i {
            let lo = _mm_clmulepi64_si128::<0x00>(x, k);
            let hi = _mm_clmulepi64_si128::<0x11>(x, k);
            _mm_xor_si128(_mm_xor_si128(hi, lo), next)
        };
        let mut quads = data.chunks_exact(64);
        let Some(first) = quads.next() else { return c };
        let mut x1 = _mm_xor_si128(load(&first[0..16]), _mm_cvtsi32_si128(c as i32));
        let mut x2 = load(&first[16..32]);
        let mut x3 = load(&first[32..48]);
        let mut x4 = load(&first[48..64]);
        for q in &mut quads {
            x1 = fold1(x1, k1k2, load(&q[0..16]));
            x2 = fold1(x2, k1k2, load(&q[16..32]));
            x3 = fold1(x3, k1k2, load(&q[32..48]));
            x4 = fold1(x4, k1k2, load(&q[48..64]));
        }
        // four lanes into one, then the remaining single blocks
        x1 = fold1(x1, k3k4, x2);
        x1 = fold1(x1, k3k4, x3);
        x1 = fold1(x1, k3k4, x4);
        for b in quads.remainder().chunks_exact(16) {
            x1 = fold1(x1, k3k4, load(b));
        }
        // 128 -> 64 bits
        let mask = _mm_setr_epi32(-1, 0, -1, 0);
        let t = _mm_clmulepi64_si128::<0x10>(x1, k3k4);
        x1 = _mm_xor_si128(_mm_srli_si128::<8>(x1), t);
        let t = _mm_srli_si128::<4>(x1);
        x1 = _mm_xor_si128(_mm_clmulepi64_si128::<0x00>(_mm_and_si128(x1, mask), k5), t);
        // Barrett reduction to 32 bits
        let t = _mm_and_si128(_mm_clmulepi64_si128::<0x10>(_mm_and_si128(x1, mask), poly), mask);
        x1 = _mm_xor_si128(x1, _mm_clmulepi64_si128::<0x00>(t, poly));
        _mm_extract_epi32::<1>(x1) as u32
    }
}

/// Number of rows [`unpaeth_rows`] reconstructs per call.
pub(crate) const PAETH_ROWS: usize = 4;

/// Reverse the PNG Paeth filter of [`PAETH_ROWS`] consecutive rows in one sweep.
///
/// The filter makes every pixel depend on its left neighbour, so one row is a single
/// long dependency chain and the CPU idles most of the time while it waits for the
/// previous pixel. Row `k + 1` only needs the pixels of row `k` up to its own column,
/// so the rows are walked as a wavefront, each one pixel behind the row above: four
/// independent chains that overlap in the pipeline, with all channels of a pixel in
/// one vector.
///
/// `src` holds the filtered rows (without their filter type byte), `above` the
/// reconstructed row over `src[0]`, `dst` receives the reconstructed rows; all slices
/// have the same length, a multiple of `bpp`. Returns `false` without touching `dst`
/// when this build / pixel size has no fast path.
#[inline]
pub(crate) fn unpaeth_rows(src: [&[u8]; PAETH_ROWS], above: &[u8], dst: [&mut [u8]; PAETH_ROWS], bpp: usize) -> bool {
    #[cfg(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64"))]
    {
        wavefront::unpaeth_rows(src, above, dst, bpp)
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        let _ = (src, above, dst, bpp);
        false
    }
}

/// The vector primitives of the wavefront: eight byte lanes in a NEON `uint8x8_t`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod lanes {
    use core::arch::aarch64::*;

    pub(super) type V = uint8x8_t;

    /// `x + paeth(a, b, c)` on eight byte lanes, without widening: with
    /// `pa = |b - c|` and `pb = |a - c|`, `pc = |(a - c) + (b - c)|` is `pa + pb` when
    /// both differences have the same sign and `|pa - pb|` otherwise. The saturating
    /// add is exact enough: a `pc` over 255 only needs to compare above `pa` and `pb`.
    #[inline(always)]
    pub(super) fn paeth_px(a: uint8x8_t, b: uint8x8_t, c: uint8x8_t, x: uint8x8_t) -> uint8x8_t {
        // SAFETY: NEON is statically enabled (see the `cfg` on this module).
        unsafe {
            let pa = vabd_u8(b, c);
            let pb = vabd_u8(a, c);
            let same = vceq_u8(vcge_u8(a, c), vcge_u8(b, c));
            let pc = vbsl_u8(same, vqadd_u8(pa, pb), vabd_u8(pa, pb));
            let take_a = vand_u8(vcle_u8(pa, pb), vcle_u8(pa, pc));
            let b_or_c = vbsl_u8(vcle_u8(pb, pc), b, c);
            vadd_u8(x, vbsl_u8(take_a, a, b_or_c))
        }
    }

    #[inline(always)]
    pub(super) fn from_u64(v: u64) -> uint8x8_t {
        // SAFETY: NEON is statically enabled (see the `cfg` on this module).
        unsafe { vcreate_u8(v) }
    }

    #[inline(always)]
    pub(super) fn to_u64(v: uint8x8_t) -> u64 {
        // SAFETY: NEON is statically enabled (see the `cfg` on this module).
        unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(v)) }
    }
}

/// The vector primitives of the wavefront: eight byte lanes in the low half of an SSE2
/// register (SSE2 is part of the x86-64 baseline, so there is nothing to detect; wider
/// vectors would not help, a pixel is at most four bytes and the rows are dependency
/// chains).
#[cfg(target_arch = "x86_64")]
mod lanes {
    use core::arch::x86_64::*;

    pub(super) type V = __m128i;

    /// `x + paeth(a, b, c)` on byte lanes, without widening; the same derivation as the
    /// NEON version, with the unsigned comparisons expressed through `min` / `max`.
    #[inline(always)]
    pub(super) fn paeth_px(a: __m128i, b: __m128i, c: __m128i, x: __m128i) -> __m128i {
        // SAFETY: SSE2 is always available on x86-64.
        unsafe {
            let abd = |p: __m128i, q: __m128i| _mm_or_si128(_mm_subs_epu8(p, q), _mm_subs_epu8(q, p));
            let ge = |p: __m128i, q: __m128i| _mm_cmpeq_epi8(_mm_max_epu8(p, q), p);
            let le = |p: __m128i, q: __m128i| _mm_cmpeq_epi8(_mm_min_epu8(p, q), p);
            let sel = |m: __m128i, t: __m128i, f: __m128i| _mm_or_si128(_mm_and_si128(m, t), _mm_andnot_si128(m, f));
            let pa = abd(b, c);
            let pb = abd(a, c);
            let same = _mm_cmpeq_epi8(ge(a, c), ge(b, c));
            let pc = sel(same, _mm_adds_epu8(pa, pb), abd(pa, pb));
            let take_a = _mm_and_si128(le(pa, pb), le(pa, pc));
            let b_or_c = sel(le(pb, pc), b, c);
            _mm_add_epi8(x, sel(take_a, a, b_or_c))
        }
    }

    #[inline(always)]
    pub(super) fn from_u64(v: u64) -> __m128i {
        // SAFETY: SSE2 is always available on x86-64.
        unsafe { _mm_cvtsi64_si128(v as i64) }
    }

    #[inline(always)]
    pub(super) fn to_u64(v: __m128i) -> u64 {
        // SAFETY: SSE2 is always available on x86-64.
        unsafe { _mm_cvtsi128_si64(v) as u64 }
    }
}

#[cfg(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64"))]
mod wavefront {
    use super::lanes::{from_u64, paeth_px, to_u64, V};
    use super::PAETH_ROWS as K;

    /// Load eight bytes; the lanes past the pixel hold the following bytes (harmless).
    #[inline(always)]
    fn load8(row: &[u8], o: usize) -> V {
        let b: [u8; 8] = row[o..o + 8].try_into().unwrap_or([0; 8]);
        from_u64(u64::from_le_bytes(b))
    }

    #[inline(always)]
    fn store4(row: &mut [u8], o: usize, v: V) {
        row[o..o + 4].copy_from_slice(&(to_u64(v) as u32).to_le_bytes());
    }

    /// Load exactly `bpp` bytes.
    #[inline(always)]
    fn load_exact(row: &[u8], o: usize, bpp: usize) -> V {
        let mut t = [0u8; 8];
        t[..bpp].copy_from_slice(&row[o..o + bpp]);
        from_u64(u64::from_le_bytes(t))
    }

    /// Sweep step `i` for the ramps: row `k` reconstructs its pixel `i - k` if it has
    /// started and is not finished, reading and writing exactly `bpp` bytes. The pixel
    /// above is the "left" pixel of row `k - 1` as it was before this step, hence the
    /// bottom-up order.
    #[allow(clippy::too_many_arguments)]
    fn step(
        i: usize,
        w: usize,
        bpp: usize,
        src: &[&[u8]; K],
        above: &[u8],
        dst: &mut [&mut [u8]; K],
        left: &mut [V; K],
        above_left: &mut [V; K],
    ) {
        for k in (0..K).rev() {
            if k > i || i - k >= w {
                continue;
            }
            let o = (i - k) * bpp;
            let b = if k == 0 { load_exact(above, o, bpp) } else { left[k - 1] };
            let new = paeth_px(left[k], b, above_left[k], load_exact(src[k], o, bpp));
            dst[k][o..o + bpp].copy_from_slice(&to_u64(new).to_le_bytes()[..bpp]);
            left[k] = new;
            above_left[k] = b;
        }
    }

    pub(super) fn unpaeth_rows(src: [&[u8]; K], above: &[u8], mut dst: [&mut [u8]; K], bpp: usize) -> bool {
        let n = above.len();
        if !(bpp == 3 || bpp == 4) || n % bpp != 0 || n / bpp < K + 2 {
            return false;
        }
        if src.iter().any(|r| r.len() != n) || dst.iter().any(|r| r.len() != n) {
            return false;
        }
        let w = n / bpp;
        let mut left = [from_u64(0); K];
        let mut above_left = [from_u64(0); K];
        // ramp up
        for i in 0..K - 1 {
            step(i, w, bpp, &src, above, &mut dst, &mut left, &mut above_left);
        }
        // Steady state: all rows are active and at least two pixels from their end, so
        // eight bytes can be read and four written per pixel (for 3 byte pixels the
        // fourth byte belongs to the next pixel of the same row and is rewritten in the
        // next step). Written out row by row with the state in locals so that it lives
        // in registers.
        {
            let [s0, s1, s2, s3] = src;
            let [d0, d1, d2, d3] = &mut dst;
            let [mut l0, mut l1, mut l2, mut l3] = left;
            let [mut c0, mut c1, mut c2, mut c3] = above_left;
            for i in K - 1..w - 2 {
                let o = i * bpp;
                let (o1, o2, o3) = (o - bpp, o - 2 * bpp, o - 3 * bpp);
                let n3 = paeth_px(l3, l2, c3, load8(s3, o3));
                let n2 = paeth_px(l2, l1, c2, load8(s2, o2));
                let n1 = paeth_px(l1, l0, c1, load8(s1, o1));
                let b0 = load8(above, o);
                let n0 = paeth_px(l0, b0, c0, load8(s0, o));
                store4(d3, o3, n3);
                store4(d2, o2, n2);
                store4(d1, o1, n1);
                store4(d0, o, n0);
                (c3, c2, c1, c0) = (l2, l1, l0, b0);
                (l3, l2, l1, l0) = (n3, n2, n1, n0);
            }
            left = [l0, l1, l2, l3];
            above_left = [c0, c1, c2, c3];
        }
        // the last two pixels of every row, and ramp down
        for i in w - 2..w + K - 1 {
            step(i, w, bpp, &src, above, &mut dst, &mut left, &mut above_left);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 33) as u32
    }

    #[test]
    fn hardware_crc_matches_the_table() {
        let mut st = 3u64;
        let data: Vec<u8> = (0..5000).map(|_| rng(&mut st) as u8).collect();
        for (start, len) in [
            (0usize, 0usize),
            (0, 1),
            (1, 7),
            (3, 8),
            (0, 31),
            (5, 32),
            (2, 33),
            (1, 63),
            (3, 64),
            (0, 65),
            (7, 80),
            (2, 127),
            (9, 128),
            (4, 144),
            (1, 255),
            (0, 5000),
            (17, 4099),
        ] {
            let d = &data[start..start + len];
            let want = crate::zlib::crc32_update_table(0x1234_5678, d);
            let got = crc32_update(0x1234_5678, d);
            if let Some(got) = got {
                assert_eq!(got, want, "start {start} len {len}");
            }
            // the carry-less multiplication path runs wherever the CPU has it
            #[cfg(target_arch = "x86_64")]
            assert_eq!(got.is_some(), clmul::available() && len >= 64, "start {start} len {len}");
            // every split of the input into two calls gives the same value
            for cut in [0usize, 1, 15, 16, 63, 64, 65, 127, 128, 1000] {
                if cut > len {
                    continue;
                }
                let first = crate::zlib::crc32_update(0x1234_5678, &d[..cut]);
                assert_eq!(crate::zlib::crc32_update(first, &d[cut..]), want, "start {start} len {len} cut {cut}");
            }
        }
    }

    fn paeth(a: u8, b: u8, c: u8) -> u8 {
        let (ia, ib, ic) = (a as i32, b as i32, c as i32);
        let (pa, pb, pc) = ((ib - ic).abs(), (ia - ic).abs(), (ia + ib - 2 * ic).abs());
        if pa <= pb && pa <= pc {
            a
        } else if pb <= pc {
            b
        } else {
            c
        }
    }

    #[test]
    fn wavefront_paeth_matches_the_definition() {
        let mut st = 11u64;
        for bpp in [3usize, 4] {
            for w in [1usize, 5, 6, 7, 8, 9, 17, 64, 301] {
                for kind in 0..4 {
                    let n = w * bpp;
                    let byte = |st: &mut u64| match kind {
                        0 => rng(st) as u8,
                        1 => (rng(st) % 3) as u8,
                        2 => [0u8, 255, 1, 254, 128][(rng(st) % 5) as usize],
                        _ => 200u8.wrapping_add((rng(st) % 9) as u8),
                    };
                    let above: Vec<u8> = (0..n).map(|_| byte(&mut st)).collect();
                    let src: Vec<Vec<u8>> = (0..PAETH_ROWS).map(|_| (0..n).map(|_| byte(&mut st)).collect()).collect();
                    // reference, row by row
                    let mut want: Vec<Vec<u8>> = Vec::new();
                    for k in 0..PAETH_ROWS {
                        let prev = if k == 0 { above.clone() } else { want[k - 1].clone() };
                        let mut row = vec![0u8; n];
                        for i in 0..n {
                            let a = if i >= bpp { row[i - bpp] } else { 0 };
                            let c = if i >= bpp { prev[i - bpp] } else { 0 };
                            row[i] = src[k][i].wrapping_add(paeth(a, prev[i], c));
                        }
                        want.push(row);
                    }
                    let mut got = vec![vec![0xA5u8; n]; PAETH_ROWS];
                    let [g0, g1, g2, g3] = &mut got[..] else { unreachable!() };
                    let done = unpaeth_rows([&src[0], &src[1], &src[2], &src[3]], &above, [g0, g1, g2, g3], bpp);
                    if done {
                        assert_eq!(got, want, "bpp {bpp} width {w} kind {kind}");
                    } else {
                        assert!(got.iter().all(|r| r.iter().all(|&v| v == 0xA5)), "dst touched without success");
                    }
                }
            }
        }
        // unsupported pixel sizes are declined
        let (s, mut d) = (vec![0u8; 64], vec![vec![0u8; 64]; 4]);
        let [d0, d1, d2, d3] = &mut d[..] else { unreachable!() };
        assert!(!unpaeth_rows([&s, &s, &s, &s], &s, [d0, d1, d2, d3], 2));
    }
}
