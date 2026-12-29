//! `noise`: add film-grain like noise.
//!
//! A table of noise samples is generated once per component (Gaussian by default,
//! uniform with the `u` flag, mixed with a regular 4-sample pattern with `p`); every
//! row reads the table at a random offset. Without the `t` flag the offsets are fixed, so
//! the grain is static; with `t` they change on every frame. With `a` the last three
//! offsets of a row are averaged and the grain is scaled by the sample brightness.
//!
//! Samples with 16 bits are treated as two bytes with noise of their own, each limited to
//! 0..=255, which is what ffmpeg does.
//!
//! The statistics follow ffmpeg's filter; the exact grain differs because the random
//! number generator is our own (the output is deterministic for a given seed).
use crate::common::{self, VideoFilter};
use fffmpeg_core::{Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "noise",
        "Add noise.",
        &[
            "all_seed",
            "all_strength",
            "all_flags",
            "c0_seed",
            "c0_strength",
            "c0_flags",
            "c1_seed",
            "c1_strength",
            "c1_flags",
            "c2_seed",
            "c2_strength",
            "c2_flags",
            "c3_seed",
            "c3_strength",
            "c3_flags",
        ],
        make,
    );
}

const FLAG_UNIFORM: i64 = 1;
const FLAG_TEMPORAL: i64 = 2;
const FLAG_AVERAGED: i64 = 8;
const FLAG_PATTERN: i64 = 16;
const FLAGS: &[(&str, i64)] = &[("a", FLAG_AVERAGED), ("p", FLAG_PATTERN), ("t", FLAG_TEMPORAL), ("u", FLAG_UNIFORM)];

/// Row offsets into the noise table are below this.
const MAX_SHIFT: usize = 1024;
const DEFAULT_SEED: u64 = 123_457;

#[derive(Clone, Copy, Default)]
struct Param {
    seed: i64,
    strength: i64,
    flags: i64,
}

/// SplitMix64: tiny, fast, good enough for grain.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u64) -> u64 {
        ((self.next() >> 32) * n) >> 32
    }
}

struct Component {
    param: Param,
    rng: Rng,
    /// `plane width + MAX_SHIFT` samples.
    table: Vec<i8>,
    /// Per row: the three most recent offsets (only the first is used unless averaging).
    shifts: Vec<[u16; 3]>,
    started: bool,
}

struct Noise {
    params: [Param; 4],
    comps: Vec<Component>,
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    let mut known: Vec<String> =
        vec!["all_seed".into(), "all_strength".into(), "alls".into(), "all_flags".into(), "allf".into()];
    for c in 0..4 {
        for n in ["_seed", "_strength", "s", "_flags", "f"] {
            known.push(format!("c{c}{n}"));
        }
    }
    let known_refs: Vec<&str> = known.iter().map(|s| s.as_str()).collect();
    common::check_known("noise", o, &known_refs)?;
    let read = |pre: &str| -> Result<Param> {
        Ok(Param {
            seed: common::opt_i64_range(o, &[&format!("{pre}_seed")], -1, -1, i32::MAX as i64)?,
            strength: common::opt_i64_range(o, &[&format!("{pre}_strength"), &format!("{pre}s")], 0, 0, 100)?,
            flags: common::opt_flags(o, &[&format!("{pre}_flags"), &format!("{pre}f")], FLAGS, 0)?,
        })
    };
    let all = read("all")?;
    let mut params = [Param::default(); 4];
    for (c, p) in params.iter_mut().enumerate() {
        *p = read(&format!("c{c}"))?;
        // The "all" settings, when given, apply to every component.
        if all.seed >= 0 {
            p.seed = all.seed;
        }
        if all.strength != 0 {
            p.strength = all.strength;
        }
        if all.flags != 0 {
            p.flags = all.flags;
        }
    }
    Ok(common::wrap(Noise { params, comps: Vec::new() }))
}

fn build_table(p: Param, rng: &mut Rng, len: usize) -> Vec<i8> {
    const PATTERN: [f64; 4] = [-1.0, 0.0, 1.0, 0.0];
    let s = p.strength as f64;
    let pattern = p.flags & FLAG_PATTERN != 0;
    let averaged = p.flags & FLAG_AVERAGED != 0;
    (0..len)
        .map(|j| {
            let mut v = if p.flags & FLAG_UNIFORM != 0 {
                let u = (rng.unit() * s).floor() - (p.strength / 2) as f64;
                if pattern {
                    u / 2.0 + PATTERN[j % 4] * s * 0.25
                } else {
                    u
                }
            } else {
                // Gaussian through the polar Box-Muller method.
                let (x, w) = loop {
                    let x1 = 2.0 * rng.unit() - 1.0;
                    let x2 = 2.0 * rng.unit() - 1.0;
                    let w = x1 * x1 + x2 * x2;
                    if w > 0.0 && w < 1.0 {
                        break (x1, w);
                    }
                };
                let mut g = x * (-2.0 * w.ln() / w).sqrt() * s / 3f64.sqrt();
                if pattern {
                    g = g / 2.0 + PATTERN[j % 4] * s * 0.35;
                }
                g.clamp(-128.0, 127.0)
            };
            if averaged {
                v /= 3.0;
            }
            v as i8
        })
        .collect()
}

impl Component {
    fn new_shift(&mut self) -> u16 {
        let mut s = self.rng.below(MAX_SHIFT as u64) as u16;
        if self.param.flags & FLAG_PATTERN != 0 {
            // Keep the regular pattern aligned between rows.
            s &= !7;
        }
        s
    }
}

impl VideoFilter for Noise {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[&common::planar8(), common::DEEPEST]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let fmt = input.pix_fmt;
        self.comps.clear();
        for p in 0..super::nplanes(fmt) {
            let param = self.params[p];
            let (w, h) = (fmt.plane_row_bytes(p, input.width), fmt.plane_height(p, input.height));
            let seed = if param.seed < 0 { DEFAULT_SEED } else { param.seed as u64 };
            let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ ((p as u64 + 1) << 56));
            let table = if param.strength > 0 { build_table(param, &mut rng, w + MAX_SHIFT) } else { Vec::new() };
            self.comps.push(Component { param, rng, table, shifts: vec![[0; 3]; h], started: false });
        }
        Ok(input.clone())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let mut mask = 0;
        for (p, c) in self.comps.iter_mut().enumerate() {
            if c.param.strength == 0 {
                continue;
            }
            mask |= 1 << p;
            let temporal = c.param.flags & FLAG_TEMPORAL != 0;
            if !c.started {
                for y in 0..c.shifts.len() {
                    c.shifts[y] = [c.new_shift(), c.new_shift(), c.new_shift()];
                }
                c.started = true;
            } else if temporal {
                for y in 0..c.shifts.len() {
                    let s = c.new_shift();
                    let old = c.shifts[y];
                    c.shifts[y] = [s, old[0], old[1]];
                }
            }
        }
        // Point operation on a frame we own: work in place.
        let fmt = frame.format;
        let (fw, fh) = (frame.width, frame.height);
        for (p, plane) in frame.planes.iter_mut().enumerate().take(self.comps.len()) {
            if mask & (1 << p) == 0 {
                continue;
            }
            let c = &self.comps[p];
            let (w, h) = (fmt.plane_row_bytes(p, fw), fmt.plane_height(p, fh));
            if c.shifts.len() < h || c.table.len() < w + MAX_SHIFT {
                continue; // frame larger than configured: leave the plane alone
            }
            let averaged = c.param.flags & FLAG_AVERAGED != 0;
            common::par_rows(plane, h, |y, row| {
                let row = &mut row[..w];
                let sh = c.shifts[y];
                let n0 = &c.table[sh[0] as usize..sh[0] as usize + w];
                if averaged {
                    let n1 = &c.table[sh[1] as usize..sh[1] as usize + w];
                    let n2 = &c.table[sh[2] as usize..sh[2] as usize + w];
                    for (((d, a), b), e) in row.iter_mut().zip(n0).zip(n1).zip(n2) {
                        let t = *a as i32 + *b as i32 + *e as i32;
                        *d = (*d as i32 + ((t * *d as i32) >> 7)).clamp(0, 255) as u8;
                    }
                } else {
                    for (d, n) in row.iter_mut().zip(n0) {
                        *d = (*d as i16 + *n as i16).clamp(0, 255) as u8;
                    }
                }
            });
        }
        out.push(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::{PixelFormat, VideoFrame};

    fn stats(o: &VideoFrame, base: i32) -> (f64, f64, i32, i32) {
        let d: Vec<i32> = o.planes[0].data.iter().map(|v| *v as i32 - base).collect();
        let n = d.len() as f64;
        let mean = d.iter().sum::<i32>() as f64 / n;
        let sd = (d.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
        (mean, sd, *d.iter().min().unwrap(), *d.iter().max().unwrap())
    }

    #[test]
    fn identity_and_timestamps() {
        assert_identity("noise", "", PixelFormat::Yuv420p);
        assert_identity("noise", "alls=0:allf=t+u", PixelFormat::Yuv444p);
        assert_timestamps("noise", "alls=20:allf=t", PixelFormat::Yuv420p);
        assert!(run("noise", "alls=101", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
        assert!(run("noise", "alls=10:allf=x", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
        let _ = run_ok("noise", "alls=50:allf=a+p+t", clip(PixelFormat::Yuv420p, 1, 1, 2));
    }

    #[test]
    fn statistics() {
        let f = solid(PixelFormat::Gray8, 256, 64, &[128]);
        // Uniform: within [-s/2, s/2), sd = s / sqrt(12).
        let o = &run_ok("noise", "alls=20:allf=u", vec![f.clone()])[0];
        let (mean, sd, min, max) = stats(o, 128);
        assert!(mean.abs() < 1.0 && (sd - 5.77).abs() < 0.5, "mean {mean} sd {sd}");
        assert!(min >= -10 && max <= 9, "{min}..{max}");
        // Gaussian: sd = s / sqrt(3).
        let o = &run_ok("noise", "alls=20", vec![f.clone()])[0];
        let (mean, sd, min, max) = stats(o, 128);
        assert!(mean.abs() < 1.0 && (sd - 11.5).abs() < 1.0, "mean {mean} sd {sd}");
        assert!(min < -20 && max > 20);
        // Averaged noise scales with brightness.
        let bright = stats(&run_ok("noise", "alls=20:allf=a", vec![f.clone()])[0], 128).1;
        let dark_in = solid(PixelFormat::Gray8, 256, 64, &[40]);
        let dark = stats(&run_ok("noise", "alls=20:allf=a", vec![dark_in])[0], 40).1;
        assert!(bright > 4.0 && bright < 8.0 && dark < bright / 2.0, "{bright} {dark}");
        // Pattern noise: every 4th sample carries the regular component.
        let o = &run_ok("noise", "alls=20:allf=p+u", vec![f.clone()])[0];
        let (_, sd, min, max) = stats(o, 128);
        assert!((sd - 4.5).abs() < 0.6 && min >= -10 && max <= 10, "{sd} {min} {max}");
        // Per-component strengths: c0 only.
        let y = solid(PixelFormat::Yuv420p, 64, 64, &[128, 128, 128]);
        let o = &run_ok("noise", "c0s=30", vec![y.clone()])[0];
        assert_ne!(o.planes[0], y.planes[0]);
        assert_eq!(o.planes[1], y.planes[1]);
        let o = &run_ok("noise", "c1_strength=30:c1_flags=u", vec![y.clone()])[0];
        assert_eq!(o.planes[0], y.planes[0]);
        assert_ne!(o.planes[1], y.planes[1]);
        assert_eq!(o.planes[2], y.planes[2]);
    }

    #[test]
    fn both_bytes_of_a_sample() {
        let mut f = VideoFrame::new(PixelFormat::Yuv444p16le, 256, 64);
        f.planes.iter_mut().for_each(|p| p.data.fill(128));
        let o = &run_ok("noise", "alls=30", vec![f])[0];
        assert_eq!(o.format, PixelFormat::Yuv444p16le);
        for first in 0..2 {
            let d: Vec<f64> = o.planes[0].data.iter().skip(first).step_by(2).map(|v| *v as f64 - 128.0).collect();
            let sd = (d.iter().map(|v| v * v).sum::<f64>() / d.len() as f64).sqrt();
            assert!((sd - 17.0).abs() < 1.0, "byte {first}: {sd}");
        }
    }

    #[test]
    fn determinism_and_temporal() {
        let f = solid(PixelFormat::Gray8, 64, 32, &[100]);
        let clip3 = vec![f.clone(), f.clone(), f.clone()];
        let a = run_ok("noise", "alls=30:all_seed=7", clip3.clone());
        let b = run_ok("noise", "alls=30:all_seed=7", clip3.clone());
        let c = run_ok("noise", "alls=30:all_seed=8", clip3.clone());
        assert!(same_pixels(&a[0], &b[0]) && same_pixels(&a[2], &b[2]));
        assert!(!same_pixels(&a[0], &c[0]));
        // Static grain without `t`, changing grain with it.
        assert!(same_pixels(&a[0], &a[1]) && same_pixels(&a[1], &a[2]));
        let t = run_ok("noise", "alls=30:allf=t", clip3);
        assert!(!same_pixels(&t[0], &t[1]) && !same_pixels(&t[1], &t[2]));
        // Saturation instead of wrap-around.
        let white = solid(PixelFormat::Gray8, 64, 32, &[255]);
        let o = &run_ok("noise", "alls=100:allf=u", vec![white])[0];
        assert!(o.planes[0].data.iter().all(|v| *v >= 205));
    }
}
