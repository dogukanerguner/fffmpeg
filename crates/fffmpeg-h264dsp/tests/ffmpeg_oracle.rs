//! Optional cross-check of the scalar reference (and therefore of every
//! kernel tested against it) with the NEON kernels of a locally built FFmpeg.
//! Inert unless compiled with `--cfg ffneon`; see `support/ffneon.rs`.
#![cfg(all(ffneon, target_arch = "aarch64"))]
#![allow(clippy::needless_range_loop)]

#[path = "support/ffneon.rs"]
mod ffneon;

use fffmpeg_h264dsp::{scalar, Dsp};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (((self.next() >> 32) * (hi - lo + 1) as u64) >> 32) as i32
    }
    fn pixels(&mut self, buf: &mut [u8]) {
        match self.range(0, 5) {
            0 => buf.iter_mut().for_each(|v| *v = if self.next() & 1 == 0 { 0 } else { 255 }),
            1 => {
                let mut v = self.range(0, 255);
                for b in buf.iter_mut() {
                    v = (v + self.range(-3, 3)).clamp(0, 255);
                    *b = v as u8;
                }
            }
            _ => buf.iter_mut().for_each(|v| *v = self.next() as u8),
        }
    }
}

const S: usize = 64;
const OFF: usize = 16 * S + 16;

fn image(rng: &mut Rng) -> Vec<u8> {
    let mut v = vec![0u8; S * 48];
    rng.pixels(&mut v);
    v
}

#[test]
fn qpel_matches_ffmpeg() {
    let s = Dsp::scalar();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for size in 0..2 {
        for pos in 0..16 {
            for _ in 0..200 {
                let src = image(&mut rng);
                let init = image(&mut rng);
                for avg in [false, true] {
                    let (ours, theirs) = if avg {
                        (s.avg_qpel[size][pos], ffneon::AVG_QPEL[size][pos])
                    } else {
                        (s.put_qpel[size][pos], ffneon::PUT_QPEL[size][pos])
                    };
                    let mut a = init.clone();
                    let mut b = init.clone();
                    unsafe {
                        ours(a.as_mut_ptr().add(OFF), src.as_ptr().add(OFF), S as isize);
                        theirs(b.as_mut_ptr().add(OFF), src.as_ptr().add(OFF), S as isize);
                    }
                    assert_eq!(a, b, "qpel size={size} mx={} my={} avg={avg}", pos & 3, pos >> 2);
                }
            }
        }
    }
}

#[test]
fn chroma_matches_ffmpeg() {
    let s = Dsp::scalar();
    let mut rng = Rng(0x1357_9BDF_0246_8ACE);
    for (i, hs) in [&[2, 4, 8, 16][..], &[2, 4, 8], &[2, 4]].iter().enumerate() {
        for &h in hs.iter() {
            for my in 0..8 {
                for mx in 0..8 {
                    for _ in 0..8 {
                        let src = image(&mut rng);
                        let init = image(&mut rng);
                        for avg in [false, true] {
                            let (ours, theirs) = if avg {
                                (s.avg_chroma[i], ffneon::AVG_CHROMA[i])
                            } else {
                                (s.put_chroma[i], ffneon::PUT_CHROMA[i])
                            };
                            let mut a = init.clone();
                            let mut b = init.clone();
                            unsafe {
                                ours(a.as_mut_ptr().add(OFF), src.as_ptr().add(OFF), S as isize, h, mx, my);
                                theirs(b.as_mut_ptr().add(OFF), src.as_ptr().add(OFF), S as isize, h, mx, my);
                            }
                            assert_eq!(a, b, "chroma w-index={i} h={h} mx={mx} my={my} avg={avg}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn idct_matches_ffmpeg() {
    // FFmpeg keeps coefficient blocks transposed, i.e. the `_tr` layout.
    let mut rng = Rng(0x2468_ACE0_1357_9BDF);
    let mut checked = [0u32; 2];
    for _ in 0..300_000 {
        let bits = rng.range(1, 14);
        let amp = (1 << bits) - 1;
        let dense = rng.range(0, 3) == 0;
        for (k, &n) in [16usize, 64].iter().enumerate() {
            let mut blk = vec![0i16; n];
            for v in blk.iter_mut() {
                if dense || rng.range(0, 5) == 0 {
                    *v = rng.range(-amp - 1, amp) as i16;
                }
            }
            // Compare on the conformant domain only.
            let mut raster = vec![0i16; n];
            let side = if n == 16 { 4 } else { 8 };
            for y in 0..side {
                for x in 0..side {
                    raster[y * side + x] = blk[x * side + y];
                }
            }
            let fits = if n == 16 {
                scalar::idct4_fits_i16(raster[..].try_into().unwrap())
            } else {
                scalar::idct8_fits_i16(raster[..].try_into().unwrap())
            };
            if !fits {
                continue;
            }
            checked[k] += 1;
            let init = image(&mut rng);
            let mut a = init.clone();
            let mut b = init.clone();
            let mut ba = blk.clone();
            let mut bb = blk.clone();
            unsafe {
                if n == 16 {
                    scalar::idct4_add_tr(a.as_mut_ptr().add(OFF), S as isize, ba.as_mut_ptr());
                    ffneon::ff_h264_idct_add_neon(b.as_mut_ptr().add(OFF), bb.as_mut_ptr(), S as i32);
                } else {
                    scalar::idct8_add_tr(a.as_mut_ptr().add(OFF), S as isize, ba.as_mut_ptr());
                    ffneon::ff_h264_idct8_add_neon(b.as_mut_ptr().add(OFF), bb.as_mut_ptr(), S as i32);
                }
            }
            assert_eq!(a, b, "idct n={n} block={blk:?}");
            assert_eq!(ba, bb);
        }
    }
    assert!(checked[0] > 50_000 && checked[1] > 50_000, "{checked:?}");

    for dc in -8192..8192i32 {
        let init = image(&mut rng);
        for n in [4, 8] {
            let mut a = init.clone();
            let mut b = init.clone();
            let mut ba = [dc as i16];
            let mut bb = [dc as i16];
            unsafe {
                if n == 4 {
                    scalar::idct4_dc_add(a.as_mut_ptr().add(OFF), S as isize, ba.as_mut_ptr());
                    ffneon::ff_h264_idct_dc_add_neon(b.as_mut_ptr().add(OFF), bb.as_mut_ptr(), S as i32);
                } else {
                    scalar::idct8_dc_add(a.as_mut_ptr().add(OFF), S as isize, ba.as_mut_ptr());
                    ffneon::ff_h264_idct8_dc_add_neon(b.as_mut_ptr().add(OFF), bb.as_mut_ptr(), S as i32);
                }
            }
            assert_eq!(a, b, "idct{n} dc={dc}");
        }
    }
}

#[test]
fn weight_matches_ffmpeg() {
    let s = Dsp::scalar();
    let mut rng = Rng(0x0F0F_F0F0_1234_4321);
    let fw: [ffneon::Weight; 3] = [
        ffneon::ff_weight_h264_pixels_16_neon,
        ffneon::ff_weight_h264_pixels_8_neon,
        ffneon::ff_weight_h264_pixels_4_neon,
    ];
    let fb: [ffneon::Biweight; 3] = [
        ffneon::ff_biweight_h264_pixels_16_neon,
        ffneon::ff_biweight_h264_pixels_8_neon,
        ffneon::ff_biweight_h264_pixels_4_neon,
    ];
    for i in 0..3 {
        for ld in 0..=7 {
            for _ in 0..3000 {
                let h = [2, 4, 8, 16][rng.range(0, 3) as usize];
                // FFmpeg's NEON weighting kernels differ from the formula of
                // the standard when a weight is exactly -128, so the
                // comparison covers -127..=127.
                let (w, o) = (rng.range(-127, 127), rng.range(-128, 127));
                let init = image(&mut rng);
                let mut a = init.clone();
                let mut b = init.clone();
                unsafe {
                    (s.weight[i])(a.as_mut_ptr().add(OFF), S as isize, h, ld, w, o);
                    fw[i](b.as_mut_ptr().add(OFF), S as isize, h, ld, w, o);
                }
                assert_eq!(a, b, "weight i={i} ld={ld} w={w} o={o}");

                // Bi-prediction within the constraint of the standard:
                // -128 <= wd + ws <= 127 (implicit weights sum to 64).
                let wd = rng.range(-127, 127);
                let ws = rng.range((-128 - wd).max(-127), (127 - wd).min(127));
                let off = rng.range(-128, 127);
                // FFmpeg's kernel folds the offset into a 16-bit accumulator;
                // only compare where that cannot overflow.
                let folded = (2 * off + 1) << ld;
                let hi = 255 * (wd.max(0) + ws.max(0)) + folded;
                let lo = 255 * (wd.min(0) + ws.min(0)) + folded;
                if hi > 32767 || lo < -32768 {
                    continue;
                }
                let mut src = image(&mut rng);
                let mut a = init.clone();
                let mut b = init.clone();
                unsafe {
                    (s.biweight[i])(a.as_mut_ptr().add(OFF), src.as_ptr().add(OFF), S as isize, h, ld, wd, ws, off);
                    // FFmpeg takes o0 + o1 and derives the rounded mean itself.
                    fb[i](b.as_mut_ptr().add(OFF), src.as_mut_ptr().add(OFF), S as isize, h, ld, wd, ws, 2 * off);
                }
                assert_eq!(a, b, "biweight i={i} ld={ld} wd={wd} ws={ws} off={off}");
            }
        }
    }
}

#[test]
fn deblock_matches_ffmpeg() {
    let s = Dsp::scalar();
    let mut rng = Rng(0x7777_1111_3333_9999);
    let st = S as isize;
    for _ in 0..40_000 {
        let alpha = rng.range(0, 255);
        let beta = rng.range(0, 18);
        let mut tc0 = [0i8; 4];
        for v in tc0.iter_mut() {
            *v = rng.range(-1, 25) as i8;
        }
        // FFmpeg expects chroma tc already incremented (<= 0 means skip).
        let mut tc1 = tc0.map(|v| v + 1);
        let mut tc0m = tc0;
        let mut init = image(&mut rng);
        if rng.range(0, 2) == 0 {
            let (a, d) = (rng.range(0, 255), rng.range(-10, 10));
            for (i, v) in init.iter_mut().enumerate() {
                let step = if i / S >= 16 && i % S >= 16 { d } else { 0 };
                *v = (a + step + rng.range(-1, 1)).clamp(0, 255) as u8;
            }
        }
        macro_rules! cmp {
            ($name:literal, $ours:expr, $theirs:expr) => {{
                let mut a = init.clone();
                let mut b = init.clone();
                unsafe {
                    let pa = a.as_mut_ptr().add(OFF);
                    let pb = b.as_mut_ptr().add(OFF);
                    $ours(pa);
                    $theirs(pb);
                }
                assert_eq!(a, b, "{} alpha={alpha} beta={beta} tc0={tc0:?}", $name);
            }};
        }
        cmp!("luma_v", |p| (s.loop_luma_v)(p, st, alpha, beta, tc0.as_ptr()), |p| {
            ffneon::ff_h264_v_loop_filter_luma_neon(p, st, alpha, beta, tc0m.as_mut_ptr())
        });
        cmp!("luma_h", |p| (s.loop_luma_h)(p, st, alpha, beta, tc0.as_ptr()), |p| {
            ffneon::ff_h264_h_loop_filter_luma_neon(p, st, alpha, beta, tc0m.as_mut_ptr())
        });
        cmp!("luma_intra_v", |p| (s.loop_luma_intra_v)(p, st, alpha, beta), |p| {
            ffneon::ff_h264_v_loop_filter_luma_intra_neon(p, st, alpha, beta)
        });
        cmp!("luma_intra_h", |p| (s.loop_luma_intra_h)(p, st, alpha, beta), |p| {
            ffneon::ff_h264_h_loop_filter_luma_intra_neon(p, st, alpha, beta)
        });
        cmp!("chroma_v", |p| (s.loop_chroma_v)(p, st, alpha, beta, tc0.as_ptr()), |p| {
            ffneon::ff_h264_v_loop_filter_chroma_neon(p, st, alpha, beta, tc1.as_mut_ptr())
        });
        cmp!("chroma_h", |p| (s.loop_chroma_h)(p, st, alpha, beta, tc0.as_ptr()), |p| {
            ffneon::ff_h264_h_loop_filter_chroma_neon(p, st, alpha, beta, tc1.as_mut_ptr())
        });
        cmp!("chroma_intra_v", |p| (s.loop_chroma_intra_v)(p, st, alpha, beta), |p| {
            ffneon::ff_h264_v_loop_filter_chroma_intra_neon(p, st, alpha, beta)
        });
        cmp!("chroma_intra_h", |p| (s.loop_chroma_intra_h)(p, st, alpha, beta), |p| {
            ffneon::ff_h264_h_loop_filter_chroma_intra_neon(p, st, alpha, beta)
        });
    }
}
