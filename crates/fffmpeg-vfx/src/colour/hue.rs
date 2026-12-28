//! `hue`: rotate the chroma plane (hue), scale it (saturation) and offset luma (brightness).
use super::lrint;
use crate::common::{self, Sample, VideoFilter, PAR_THRESHOLD};
use fffmpeg_core::cpu::{self, Tier};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};
use rayon::prelude::*;

const VARS: &[&str] = &["n", "pts", "r", "t", "tb"];

pub fn register(reg: &mut Registry) {
    common::add(reg, "hue", "Adjust the hue and saturation of the input video.", &["h", "s", "H", "b"], make);
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("hue", o, &["h", "s", "H", "b"])?;
    if o.contains("h") && o.contains("H") {
        return Err(Error::arg("hue: h and H options are incompatible and cannot be specified at the same time"));
    }
    let (hue, degrees) = match (o.get("h"), o.get("H")) {
        (Some(h), _) => (Some(Expr::parse(h, VARS)?), true),
        (None, Some(h)) => (Some(Expr::parse(h, VARS)?), false),
        _ => (None, false),
    };
    let sat = common::opt_expr(o, &["s"], "1", VARS)?;
    let bright = common::opt_expr(o, &["b"], "0", VARS)?;
    Ok(common::wrap(Hue { hue, degrees, sat, bright, n: 0, rate: f64::NAN, tb: f64::NAN }))
}

struct Hue {
    hue: Option<Expr>,
    degrees: bool,
    sat: Expr,
    bright: Expr,
    n: u64,
    rate: f64,
    tb: f64,
}

/// Rotate/scale one row pair of chroma: 16.16 fixed point around 128.
#[inline(always)]
fn rotate_row_portable(u: &mut [u8], v: &mut [u8], c: i32, s: i32) {
    const RND: i32 = (128 << 16) + (1 << 15);
    for (pu, pv) in u.iter_mut().zip(v.iter_mut()) {
        let a = *pu as i32 - 128;
        let b = *pv as i32 - 128;
        *pu = ((c * a - s * b + RND) >> 16).clamp(0, 255) as u8;
        *pv = ((s * a + c * b + RND) >> 16).clamp(0, 255) as u8;
    }
}

/// The same for samples of up to `max` in two bytes.
fn rotate_row_deep(u: &mut [[u8; 2]], v: &mut [[u8; 2]], c: i32, s: i32, max: i32) {
    let mid = (max + 1) / 2;
    let rnd = ((mid as i64) << 16) + (1 << 15);
    let (c, s) = (c as i64, s as i64);
    for (pu, pv) in u.iter_mut().zip(v.iter_mut()) {
        let (a, b) = ((pu.get() - mid) as i64, (pv.get() - mid) as i64);
        *pu = Sample::put(((c * a - s * b + rnd) >> 16).clamp(0, max as i64) as i32);
        *pv = Sample::put(((s * a + c * b + rnd) >> 16).clamp(0, max as i64) as i32);
    }
}

/// [`rotate_row_portable`] compiled for the instruction set of `tier` (capped at what
/// the CPU supports). The loop is all 32-bit multiplies and clamps, which baseline
/// x86-64 (SSE2) has no instruction for: `pmulld`, `pminsd` and `packusdw` arrive
/// with SSE4.1, eight lanes with AVX2. Integer code, so every tier gives the same bytes.
#[inline]
fn rotate_row(tier: Tier, u: &mut [u8], v: &mut [u8], c: i32, s: i32) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn avx2(u: &mut [u8], v: &mut [u8], c: i32, s: i32) {
            rotate_row_portable(u, v, c, s)
        }
        #[target_feature(enable = "sse4.1")]
        fn sse41(u: &mut [u8], v: &mut [u8], c: i32, s: i32) {
            rotate_row_portable(u, v, c, s)
        }
        let tier = tier.min(cpu::detected());
        if tier >= Tier::Avx2 {
            // SAFETY: the running CPU supports AVX2 (`cpu::detected` says so).
            return unsafe { avx2(u, v, c, s) };
        }
        if tier >= Tier::Sse41 {
            // SAFETY: the running CPU supports SSE4.1 (`cpu::detected` says so).
            return unsafe { sse41(u, v, c, s) };
        }
    }
    let _ = tier;
    // Not inlined on purpose: as a function of its own the two rows are known not to
    // overlap (`&mut` arguments), which the interleaved stores need to vectorise.
    #[inline(never)]
    fn base(u: &mut [u8], v: &mut [u8], c: i32, s: i32) {
        rotate_row_portable(u, v, c, s)
    }
    base(u, v, c, s)
}

impl VideoFilter for Hue {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[common::YUV8, common::YUVA8, common::YUV10, common::YUVA10]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.rate =
            if input.frame_rate.num > 0 && input.frame_rate.den > 0 { input.frame_rate.as_f64() } else { f64::NAN };
        self.tb = input.time_base.as_f64();
        Ok(input.clone())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let tb = if frame.time_base.den != 0 { frame.time_base.as_f64() } else { self.tb };
        let vals = [self.n as f64, frame.pts.map_or(f64::NAN, |p| p as f64), self.rate, common::frame_time(&frame), tb];
        self.n += 1;
        let mut hue = self.hue.as_ref().map_or(0.0, |e| e.eval(&vals));
        if self.degrees {
            hue = hue * std::f64::consts::PI / 180.0;
        }
        let sat = self.sat.eval(&vals);
        let bright = self.bright.eval(&vals);
        if hue.is_nan() || sat.is_nan() || bright.is_nan() {
            return Err(Error::arg("hue: an expression evaluates to NaN"));
        }
        let sat = (sat as f32).clamp(-10.0, 10.0) as f64;
        let bright = (bright as f32).clamp(-10.0, 10.0);
        let hue = hue as f32 as f64;
        let c = lrint(hue.cos() * 65536.0 * sat) as i32;
        let s = lrint(hue.sin() * 65536.0 * sat) as i32;

        let fmt = frame.format;
        let (w, h) = (frame.width, frame.height);
        let (max, deep) = (common::peak(fmt), fmt.desc().depth > 8);
        if bright != 0.0 {
            let step = max as f64 / 10.0;
            let lut: Vec<u16> =
                (0..=max).map(|i| ((i as f64 + bright as f64 * step) as i32).clamp(0, max) as u16).collect();
            common::apply_table(&mut frame.planes[0], w, h, deep, &lut);
        }
        let (cw, ch) = common::plane_dims(fmt, 1, w, h);
        if c == 0 && s == 0 {
            // Saturation 0: plain grey chroma.
            for p in 1..3 {
                common::fill_plane(&mut frame.planes[p], cw, ch, deep, (max + 1) / 2);
            }
        } else if !(c == 65536 && s == 0) {
            let (up, vp) = frame.planes[1..3].split_at_mut(1);
            let (us, vs) = (up[0].stride.max(1), vp[0].stride.max(1));
            // Bands of rows keep the task count low; each band walks its row pairs.
            let rows = common::band_rows(ch);
            let tier = cpu::tier();
            let band = |(ub, vb): (&mut [u8], &mut [u8])| {
                for (u, v) in ub.chunks_mut(us).zip(vb.chunks_mut(vs)) {
                    if deep {
                        rotate_row_deep(&mut <[u8; 2]>::row_mut(u)[..cw], &mut <[u8; 2]>::row_mut(v)[..cw], c, s, max);
                        continue;
                    }
                    let n = cw.min(u.len()).min(v.len());
                    rotate_row(tier, &mut u[..n], &mut v[..n], c, s);
                }
            };
            let (ulen, vlen) = ((us * ch).min(up[0].data.len()), (vs * ch).min(vp[0].data.len()));
            let (ud, vd) = (&mut up[0].data[..ulen], &mut vp[0].data[..vlen]);
            if cw * ch >= PAR_THRESHOLD {
                ud.par_chunks_mut(us * rows).zip(vd.par_chunks_mut(vs * rows)).for_each(band);
            } else {
                ud.chunks_mut(us * rows).zip(vd.chunks_mut(vs * rows)).for_each(band);
            }
        }
        out.push(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn every_tier_rotates_like_the_portable_code() {
        let mut seed = 0x9E37_79B9u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for n in [0, 1, 7, 16, 31, 64, 97, 333] {
            let (u, v): (Vec<u8>, Vec<u8>) = (0..n).map(|_| (rnd(), rnd())).unzip();
            for (c, s) in [(78643, 0), (0, 65536), (-46341, 46341), (655360, -655360), (1, -1), (-655360, 655360)] {
                // The definition, one sample at a time.
                let rot = |a: u8, b: u8, c: i32, s: i32| {
                    let (a, b) = (a as i64 - 128, b as i64 - 128);
                    ((c as i64 * a + s as i64 * b + (128 << 16) + (1 << 15)) >> 16).clamp(0, 255) as u8
                };
                let wu: Vec<u8> = u.iter().zip(&v).map(|(a, b)| rot(*a, *b, c, -s)).collect();
                let wv: Vec<u8> = u.iter().zip(&v).map(|(a, b)| rot(*a, *b, s, c)).collect();
                for t in fffmpeg_core::cpu::available() {
                    let (mut gu, mut gv) = (u.clone(), v.clone());
                    super::rotate_row(t, &mut gu, &mut gv, c, s);
                    assert_eq!((&gu, &gv), (&wu, &wv), "{t:?} n {n} c {c} s {s}");
                }
            }
        }
    }

    #[test]
    fn identity_and_timestamps() {
        assert_identity("hue", "", PixelFormat::Yuv420p);
        assert_identity("hue", "h=0:s=1:b=0", PixelFormat::Yuv444p);
        assert_identity("hue", "h=360", PixelFormat::Yuv422p);
        assert_timestamps("hue", "h=90:s=2", PixelFormat::Yuva420p);
        assert!(run("hue", "h=1:H=1", clip(PixelFormat::Yuv420p, 16, 16, 1)).is_err());
    }

    #[test]
    fn grayscale_and_rotation() {
        let input = pattern(PixelFormat::Yuv420p, 64, 48, 0);
        let out = run_ok("hue", "s=0", vec![input.clone()]);
        assert_eq!(out[0].planes[0].data, input.planes[0].data);
        assert!(out[0].planes[1].data.iter().chain(&out[0].planes[2].data).all(|v| *v == 128));
        // 180° negates chroma around 128; luma untouched.
        let out = run_ok("hue", "h=180", vec![solid(PixelFormat::Yuv420p, 16, 16, &[50, 100, 200])]);
        assert!(out[0].planes[0].data.iter().all(|v| *v == 50));
        assert!(out[0].planes[1].data.iter().all(|v| *v == 156));
        assert!(out[0].planes[2].data.iter().all(|v| *v == 56));
        // radians, saturation doubling, brightness (25.5 per unit, truncated).
        let out = run_ok("hue", "H=PI:s=2:b=0.5", vec![solid(PixelFormat::Yuv420p, 16, 16, &[50, 118, 130])]);
        assert!(out[0].planes[0].data.iter().all(|v| *v == 62));
        assert!(out[0].planes[1].data.iter().all(|v| *v == 148));
        assert!(out[0].planes[2].data.iter().all(|v| *v == 124));
    }

    #[test]
    fn expressions_follow_time() {
        let input = clip(PixelFormat::Yuv420p, 32, 32, 3);
        let out = run_ok("hue", "s='n'", input.clone());
        assert!(out[0].planes[1].data.iter().all(|v| *v == 128));
        assert!(same_pixels(&out[1], &input[1]));
        let out = run_ok("hue", "s='t*25'", input.clone());
        assert!(same_pixels(&out[1], &input[1]));
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 128, 96, 3);
        for a in ["h=30:s=1.2", "s=0", "H=2:s=0.5:b=1.5", "h=-75:b=-2", "h=90*n:s=1+t"] {
            assert_matches_ffmpeg("hue", a, &format!("hue={a}"), &frames, 99.0);
        }
    }
}
