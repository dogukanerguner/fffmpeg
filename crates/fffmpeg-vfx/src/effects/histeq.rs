//! `histeq`: global colour histogram equalisation on packed RGB (integer maths; the
//! result is bit-exact with ffmpeg's, including its 32-bit quirks at extreme strengths).
use crate::common::{self, VideoFilter};
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{Filter, Options, PixelFormat, Registry, Result, VideoFrame};
use rayon::prelude::*;

struct HistEq {
    strength: i64,
    intensity: i64,
    antibanding: i64,
}

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "histeq",
        "Apply global color histogram equalization.",
        &["strength", "intensity", "antibanding"],
        make,
    );
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("histeq", o, &["strength", "intensity", "antibanding"])?;
    let strength = common::opt_f64_range(o, &["strength"], 0.2, 0.0, 1.0)? as f32;
    let intensity = common::opt_f64_range(o, &["intensity"], 0.21, 0.0, 1.0)? as f32;
    let antibanding = common::opt_enum(o, &["antibanding"], &[("none", 0), ("weak", 1), ("strong", 2)], 0)?;
    Ok(common::wrap(HistEq {
        strength: (strength * 1000.0) as i64,
        intensity: (intensity * 1000.0) as i64,
        antibanding,
    }))
}

#[inline(always)]
fn luma_of(r: u8, g: u8, b: u8) -> usize {
    ((55 * r as u32 + 182 * g as u32 + 19 * b as u32) >> 8) as usize
}

/// `v * lut / luma` the way 32-bit C arithmetic evaluates it (a negative table entry
/// wraps around as unsigned), truncated to a byte.
#[inline(always)]
fn scale(v: u32, lut: i32, luma: u32) -> u8 {
    if lut >= 0 {
        (v * lut as u32 / luma) as u8
    } else {
        (v.wrapping_mul(lut as u32) / luma) as u8
    }
}

const LCG_A: u64 = 4096;
const LCG_C: u64 = 150889;
const LCG_M: u64 = 714025;
const LCG_SEED: u64 = 739187;

impl HistEq {
    fn lut(&self, hist: &[u64; 256], pixels: u64) -> [i32; 256] {
        let mut lut = [0i32; 256];
        let mut acc = 0u64;
        let (s, i) = (self.strength, self.intensity);
        for x in 0..256 {
            acc += hist[x];
            let norm = (acc as i64 * i / pixels.max(1) as i64).min(i32::MAX as i64);
            lut[x] = ((s * norm) / 255 + ((255 - s) * x as i64) / 255).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        lut
    }
}

impl VideoFilter for HistEq {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::RGB8.to_vec())
    }

    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (ro, go, bo, _, step) = rgb8_layout(f.format).unwrap_or((0, 1, 2, None, 3));
        let (w, h) = (f.width, f.height);
        let stride = f.planes[0].stride.max(1);
        // Luma histogram.
        let hist = f.planes[0]
            .data
            .par_chunks(stride)
            .take(h)
            .fold(
                || [0u64; 256],
                |mut hst, row| {
                    for px in row[..w * step].chunks_exact(step) {
                        hst[luma_of(px[ro], px[go], px[bo])] += 1;
                    }
                    hst
                },
            )
            .reduce(
                || [0u64; 256],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(&b) {
                        *x += *y;
                    }
                    a
                },
            );
        let lut = self.lut(&hist, (w * h) as u64);

        if self.antibanding == 0 {
            // Per (luma, value) result table: 0..=255, or 0xFFFF when the brightest
            // channel would overflow (then the pixel is scaled to peak instead).
            let mut table = vec![0u16; 256 * 256];
            table.par_chunks_mut(256).enumerate().skip(1).for_each(|(luma, t)| {
                let l = lut[luma];
                for (v, e) in t.iter_mut().enumerate() {
                    *e = if l >= 0 && (v as u32 * l as u32) / luma as u32 > 255 {
                        0xFFFF
                    } else {
                        scale(v as u32, l, luma as u32) as u16
                    };
                }
            });
            let table = &table;
            common::par_rows(&mut f.planes[0], h, |_, row| {
                for px in row[..w * step].chunks_exact_mut(step) {
                    let (r, g, b) = (px[ro], px[go], px[bo]);
                    let luma = luma_of(r, g, b);
                    if luma == 0 {
                        px[ro] = 0;
                        px[go] = 0;
                        px[bo] = 0;
                        continue;
                    }
                    let t = &table[luma * 256..luma * 256 + 256];
                    let m = r.max(g).max(b) as u32;
                    if t[m as usize] == 0xFFFF {
                        px[ro] = (r as u32 * 255 / m) as u8;
                        px[go] = (g as u32 * 255 / m) as u8;
                        px[bo] = (b as u32 * 255 / m) as u8;
                    } else {
                        px[ro] = t[r as usize] as u8;
                        px[go] = t[g as usize] as u8;
                        px[bo] = t[b as usize] as u8;
                    }
                }
            });
        } else {
            // Antibanding jitters the table entry with one sequential random stream.
            let weak = self.antibanding == 1;
            let mut jran = LCG_SEED;
            let plane = &mut f.planes[0];
            for row in plane.data.chunks_mut(stride).take(h) {
                for px in row[..w * step].chunks_exact_mut(step) {
                    let (r, g, b) = (px[ro] as u32, px[go] as u32, px[bo] as u32);
                    let luma = luma_of(px[ro], px[go], px[bo]);
                    if luma == 0 {
                        px[ro] = 0;
                        px[go] = 0;
                        px[bo] = 0;
                        continue;
                    }
                    let mut l = lut[luma] as i64;
                    let lo = if weak { (l + lut[luma - 1] as i64) / 2 } else { lut[luma - 1] as i64 };
                    let hi = if luma == 255 {
                        l
                    } else if weak {
                        (l + lut[luma + 1] as i64) / 2
                    } else {
                        lut[luma + 1] as i64
                    };
                    if lo != hi {
                        jran = (jran * LCG_A + LCG_C) % LCG_M;
                        l = lo + ((hi - lo + 1) * jran as i64) / LCG_M as i64;
                    }
                    let l = l.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                    let m = r.max(g).max(b);
                    if l >= 0 && (m as u64 * l as u64) / luma as u64 > 255 {
                        px[ro] = (r * 255 / m) as u8;
                        px[go] = (g * 255 / m) as u8;
                        px[bo] = (b * 255 / m) as u8;
                    } else {
                        px[ro] = scale(r, l, luma as u32);
                        px[go] = scale(g, l, luma as u32);
                        px[bo] = scale(b, l, luma as u32);
                    }
                }
            }
        }
        out.push(f);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn identity_at_zero_strength() {
        // strength 0 → the table is linear; only pixels whose luma is 0 are forced to black.
        let frames: Vec<_> = clip(PixelFormat::Rgb24, 64, 48, 2)
            .into_iter()
            .map(|mut f| {
                for v in f.planes[0].data.iter_mut() {
                    *v = (*v).max(8);
                }
                f
            })
            .collect();
        let out = run_ok("histeq", "strength=0", frames.clone());
        assert!(same_pixels(&out[0], &frames[0]) && same_pixels(&out[1], &frames[1]));
        assert_timestamps("histeq", "", PixelFormat::Rgb24);
    }

    #[test]
    fn stretches_contrast_and_keeps_alpha() {
        // a dull picture: values 100..=131
        let mut f = solid(PixelFormat::Rgba, 32, 32, &[0, 0, 0, 77]);
        for (i, px) in f.planes[0].data.chunks_mut(4).enumerate() {
            let v = 100 + (i % 32) as u8;
            px[..3].copy_from_slice(&[v, v, v]);
        }
        let out = run_ok("histeq", "strength=1:intensity=1", vec![f.clone()]);
        let lum: Vec<u8> = out[0].planes[0].data.chunks(4).map(|p| p[1]).collect();
        let (lo, hi) = (*lum.iter().min().unwrap(), *lum.iter().max().unwrap());
        assert!(hi as i32 - lo as i32 > 150, "range {lo}..{hi}");
        assert!(out[0].planes[0].data.chunks(4).all(|p| p[3] == 77));
        assert!(run("histeq", "strength=2", vec![f.clone()]).is_err());
        assert!(run("histeq", "antibanding=huge", vec![f]).is_err());
    }

    #[test]
    fn matches_ffmpeg() {
        for fmt in [PixelFormat::Rgb24, PixelFormat::Bgr24] {
            let frames = clip(fmt, 96, 64, 2);
            for args in [
                "",
                "strength=1:intensity=1",
                "0.5:0.7",
                "strength=1:intensity=0.21",
                "0.3:0.4:weak",
                "0.3:0.4:strong",
                "antibanding=weak",
            ] {
                let vf = if args.is_empty() { "histeq".to_string() } else { format!("histeq={args}") };
                assert_matches_ffmpeg("histeq", args, &vf, &frames, 100.0);
            }
        }
    }
}
