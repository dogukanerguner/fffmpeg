//! The two kernels of this crate that use CPU specific instructions, each with a
//! portable twin that produces the same result:
//!
//! * CRC-32 with the ARMv8 CRC instructions;
//! * PNG Paeth reconstruction of several rows at once with NEON.
//!
//! This is the only module of the crate that contains `unsafe` code. Every `unsafe`
//! block only executes instructions of a target feature that the `cfg` guarding it
//! proves to be statically enabled; all memory access goes through bounds checked slices.
#![allow(unsafe_code)]

/// Continue a CRC-32 (IEEE) with hardware support. `None` when this build has none.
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
    #[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
    {
        let _ = (crc, data);
        None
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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::unpaeth_rows(src, above, dst, bpp)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let _ = (src, above, dst, bpp);
        false
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::PAETH_ROWS as K;
    use core::arch::aarch64::*;

    /// `x + paeth(a, b, c)` on eight byte lanes, without widening: with
    /// `pa = |b - c|` and `pb = |a - c|`, `pc = |(a - c) + (b - c)|` is `pa + pb` when
    /// both differences have the same sign and `|pa - pb|` otherwise. The saturating
    /// add is exact enough: a `pc` over 255 only needs to compare above `pa` and `pb`.
    #[inline(always)]
    fn paeth_px(a: uint8x8_t, b: uint8x8_t, c: uint8x8_t, x: uint8x8_t) -> uint8x8_t {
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
    fn from_u64(v: u64) -> uint8x8_t {
        // SAFETY: NEON is statically enabled (see the `cfg` on this module).
        unsafe { vcreate_u8(v) }
    }

    #[inline(always)]
    fn to_u64(v: uint8x8_t) -> u64 {
        // SAFETY: NEON is statically enabled (see the `cfg` on this module).
        unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(v)) }
    }

    /// Load eight bytes; the lanes past the pixel hold the following bytes (harmless).
    #[inline(always)]
    fn load8(row: &[u8], o: usize) -> uint8x8_t {
        let b: [u8; 8] = row[o..o + 8].try_into().unwrap_or([0; 8]);
        from_u64(u64::from_le_bytes(b))
    }

    #[inline(always)]
    fn store4(row: &mut [u8], o: usize, v: uint8x8_t) {
        row[o..o + 4].copy_from_slice(&(to_u64(v) as u32).to_le_bytes());
    }

    /// Load exactly `bpp` bytes.
    #[inline(always)]
    fn load_exact(row: &[u8], o: usize, bpp: usize) -> uint8x8_t {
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
        left: &mut [uint8x8_t; K],
        above_left: &mut [uint8x8_t; K],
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
        for (start, len) in [(0usize, 0usize), (0, 1), (1, 7), (3, 8), (0, 31), (5, 32), (2, 33), (0, 5000), (17, 4099)]
        {
            let d = &data[start..start + len];
            let want = crate::zlib::crc32_update_table(0x1234_5678, d);
            if let Some(got) = crc32_update(0x1234_5678, d) {
                assert_eq!(got, want, "start {start} len {len}");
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
