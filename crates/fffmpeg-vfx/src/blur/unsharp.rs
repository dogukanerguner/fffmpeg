//! `unsharp`: unsharp mask (sharpen with a positive amount, blur with a negative one).
//!
//! The blur is a separable binomial kernel of the requested size evaluated in exact
//! integer arithmetic with replicated edges; `out = src + (src - blur) * amount` in
//! 16.16 fixed point.
use super::{clamp_idx, map_planes, Pool};
use crate::common::{self, VideoFilter};
use fffmpeg_core::cpu::{self, Tier};
use fffmpeg_core::{Error, Filter, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "unsharp",
        "Sharpen or blur the input video.",
        &[
            "luma_msize_x",
            "luma_msize_y",
            "luma_amount",
            "chroma_msize_x",
            "chroma_msize_y",
            "chroma_amount",
            "alpha_msize_x",
            "alpha_msize_y",
            "alpha_amount",
        ],
        make,
    );
}

#[derive(Clone, Copy)]
struct Param {
    sx: usize,
    sy: usize,
    /// 16.16 fixed point.
    amount: i32,
}

struct Unsharp {
    pool: Pool,
    /// luma, chroma, alpha
    params: [Param; 3],
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known(
        "unsharp",
        o,
        &[
            "luma_msize_x",
            "lx",
            "luma_msize_y",
            "ly",
            "luma_amount",
            "la",
            "chroma_msize_x",
            "cx",
            "chroma_msize_y",
            "cy",
            "chroma_amount",
            "ca",
            "alpha_msize_x",
            "ax",
            "alpha_msize_y",
            "ay",
            "alpha_amount",
            "aa",
        ],
    )?;
    let one = |kind: &str, nx: [&str; 2], ny: [&str; 2], na: [&str; 2], default_amount: f64| -> Result<Param> {
        let mx = common::opt_i64_range(o, &nx, 5, 3, 23)?;
        let my = common::opt_i64_range(o, &ny, 5, 3, 23)?;
        let amount = common::opt_f64_range(o, &na, default_amount, -2.0, 5.0)?;
        if mx % 2 == 0 || my % 2 == 0 {
            return Err(Error::arg(format!("unsharp: invalid even size for {kind} matrix size {mx}x{my}")));
        }
        Ok(Param { sx: (mx / 2) as usize, sy: (my / 2) as usize, amount: (amount * 65536.0) as i32 })
    };
    Ok(common::wrap(Unsharp {
        pool: Pool::default(),
        params: [
            one("luma", ["luma_msize_x", "lx"], ["luma_msize_y", "ly"], ["luma_amount", "la"], 1.0)?,
            one("chroma", ["chroma_msize_x", "cx"], ["chroma_msize_y", "cy"], ["chroma_amount", "ca"], 0.0)?,
            one("alpha", ["alpha_msize_x", "ax"], ["alpha_msize_y", "ay"], ["alpha_amount", "aa"], 0.0)?,
        ],
    }))
}

fn kind(p: usize) -> usize {
    match p {
        0 => 0,
        3 => 2,
        _ => 1,
    }
}

impl VideoFilter for Unsharp {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        // YUV only, like ffmpeg: RGB input is sharpened on its luma after conversion.
        Some(common::fmts(&[&common::yuv8_gray(), common::YUV10, common::YUV12, common::YUVA10, common::YUVA12]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let params = self.params;
        let mut mask = 0;
        for p in 0..super::nplanes(frame.format) {
            if params[kind(p)].amount != 0 {
                mask |= 1 << p;
            }
        }
        let max = common::peak(frame.format);
        if max > 255 {
            super::map_deep(&mut frame, mask, |p, w, h, src| unsharp_deep(src, w, h, params[kind(p)], max));
            out.push(frame);
            return Ok(());
        }
        let tier = cpu::tier();
        map_planes(&mut frame, mask, &mut self.pool, |p, w, h, src, dst| {
            unsharp_plane(tier, src, dst, w, h, params[kind(p)])
        });
        out.push(frame);
        Ok(())
    }
}

/// Binomial coefficients C(n, 0..=n).
fn binomial(n: usize) -> Vec<u32> {
    let mut v = vec![1u32];
    for _ in 0..n {
        let mut next = vec![1u32; v.len() + 1];
        for i in 1..v.len() {
            next[i] = v[i - 1] + v[i];
        }
        v = next;
    }
    v
}

struct Scratch {
    pad: Vec<u8>,
    hs: Vec<u32>,
    acc: Vec<u32>,
    acc64: Vec<u64>,
}

/// Everything a band of [`unsharp_plane`] needs.
struct Job<'a> {
    sdata: &'a [u8],
    ss: usize,
    w: usize,
    h: usize,
    sx: usize,
    sy: usize,
    amount: i32,
    kx: Vec<u32>,
    ky: Vec<u32>,
    bits: u32,
    /// Rows per band.
    band: usize,
}

impl Job<'_> {
    /// Rows `bi * band ..` of the output (`out` holds whole rows).
    #[inline(always)]
    fn band_portable(&self, sc: &mut Scratch, bi: usize, out: &mut [u8]) {
        let Job { sdata, ss, w, h, sx, sy, amount, bits, .. } = *self;
        let (kx, ky) = (&self.kx, &self.ky);
        let wide = bits + 8 > 32;
        let half32 = if wide { 0 } else { 1u32 << (bits - 1) };
        let half64 = 1u64 << (bits - 1);
        let y0 = bi * self.band;
        let rows = out.len() / w;
        let lo = y0.saturating_sub(sy);
        let hi = (y0 + rows - 1 + sy).min(h - 1);
        sc.hs.clear();
        sc.hs.resize((hi - lo + 1) * w, 0);
        // Horizontal pass of every source row this band needs.
        for (i, hrow) in sc.hs.chunks_mut(w).enumerate() {
            let srow = &sdata[(lo + i) * ss..(lo + i) * ss + w];
            sc.pad[..sx].fill(srow[0]);
            sc.pad[sx..sx + w].copy_from_slice(srow);
            sc.pad[sx + w..].fill(srow[w - 1]);
            for (k, c) in kx.iter().enumerate() {
                // (Coefficients by value: a load per sample could alias the stores.)
                let c = *c;
                for (a, s) in hrow.iter_mut().zip(&sc.pad[k..k + w]) {
                    *a += c * *s as u32;
                }
            }
        }
        let hs = &sc.hs;
        for (i, drow) in out.chunks_mut(w).enumerate() {
            let y = (y0 + i) as isize;
            let srow = &sdata[(y0 + i) * ss..(y0 + i) * ss + w];
            if !wide {
                sc.acc.fill(0);
                for (k, c) in ky.iter().enumerate() {
                    let r = clamp_idx(y + k as isize - sy as isize, h) - lo;
                    let c = *c;
                    for (a, v) in sc.acc.iter_mut().zip(&hs[r * w..r * w + w]) {
                        *a += c * *v;
                    }
                }
                for ((d, s), a) in drow.iter_mut().zip(srow).zip(sc.acc.iter()) {
                    let blur = ((*a + half32) >> bits) as i32;
                    let s = *s as i32;
                    *d = (s + (((s - blur) * amount) >> 16)).clamp(0, 255) as u8;
                }
            } else {
                sc.acc64.clear();
                sc.acc64.resize(w, 0);
                for (k, c) in ky.iter().enumerate() {
                    let r = clamp_idx(y + k as isize - sy as isize, h) - lo;
                    let c = *c as u64;
                    for (a, v) in sc.acc64.iter_mut().zip(&hs[r * w..r * w + w]) {
                        *a += c * *v as u64;
                    }
                }
                for ((d, s), a) in drow.iter_mut().zip(srow).zip(sc.acc64.iter()) {
                    let blur = ((*a + half64) >> bits) as i32;
                    let s = *s as i32;
                    *d = (s + (((s - blur) * amount) >> 16)).clamp(0, 255) as u8;
                }
            }
        }
    }

    /// [`Job::band_portable`] compiled for the instruction set of `tier` (capped at
    /// what the CPU supports). The loops are 32-bit multiply-accumulates and a clamp,
    /// for which baseline x86-64 (SSE2) has no instructions: `pmulld`, `pmovzxbd` and
    /// `pminsd` arrive with SSE4.1, eight lanes with AVX2. Integer code, so every
    /// tier gives the same bytes.
    fn run_band(&self, tier: Tier, sc: &mut Scratch, bi: usize, out: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2")]
            fn avx2(job: &Job, sc: &mut Scratch, bi: usize, out: &mut [u8]) {
                job.band_portable(sc, bi, out)
            }
            #[target_feature(enable = "sse4.1")]
            fn sse41(job: &Job, sc: &mut Scratch, bi: usize, out: &mut [u8]) {
                job.band_portable(sc, bi, out)
            }
            let tier = tier.min(cpu::detected());
            if tier >= Tier::Avx2 {
                // SAFETY: the running CPU supports AVX2 (`cpu::detected` says so).
                return unsafe { avx2(self, sc, bi, out) };
            }
            if tier >= Tier::Sse41 {
                // SAFETY: the running CPU supports SSE4.1 (`cpu::detected` says so).
                return unsafe { sse41(self, sc, bi, out) };
            }
        }
        let _ = tier;
        self.band_portable(sc, bi, out)
    }
}

/// [`unsharp_plane`] for samples of up to `max`.
fn unsharp_deep(src: &[u16], w: usize, h: usize, p: Param, max: i32) -> Vec<u16> {
    let (kx, ky) = (binomial(2 * p.sx), binomial(2 * p.sy));
    let bits = 2 * (p.sx + p.sy);
    let mut across = vec![0u64; w * h];
    across.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(sums, row)| {
        for (k, c) in kx.iter().enumerate() {
            for (x, a) in sums.iter_mut().enumerate() {
                *a += *c as u64 * row[clamp_idx((x + k) as isize - p.sx as isize, w)] as u64;
            }
        }
    });
    let mut dst = vec![0u16; w * h];
    dst.par_chunks_mut(w).enumerate().for_each_init(
        || vec![0u64; w],
        |acc, (y, row)| {
            acc.fill(1 << (bits - 1));
            for (k, c) in ky.iter().enumerate() {
                let r = clamp_idx((y + k) as isize - p.sy as isize, h);
                for (a, v) in acc.iter_mut().zip(&across[r * w..][..w]) {
                    *a += *c as u64 * v;
                }
            }
            for ((d, s), a) in row.iter_mut().zip(&src[y * w..]).zip(acc.iter()) {
                let s = *s as i64;
                let blur = (a >> bits) as i64;
                *d = (s + (((s - blur) * p.amount as i64) >> 16)).clamp(0, max as i64) as u16;
            }
        },
    );
    dst
}

fn unsharp_plane(tier: Tier, src: &Plane, dst: &mut Plane, w: usize, h: usize, p: Param) {
    let (sx, sy) = (p.sx, p.sy);
    let band = common::band_rows(h).min(32);
    let job = Job {
        sdata: &src.data,
        ss: src.stride,
        w,
        h,
        sx,
        sy,
        amount: p.amount,
        kx: binomial(2 * sx),
        ky: binomial(2 * sy),
        bits: (2 * (sx + sy)) as u32,
        band,
    };
    dst.data.par_chunks_mut(band * w).enumerate().for_each_init(
        || Scratch { pad: vec![0u8; w + 2 * sx], hs: Vec::new(), acc: vec![0u32; w], acc64: Vec::new() },
        |sc, (bi, out)| job.run_band(tier, sc, bi, out),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    /// Every tier the CPU can run gives the bytes of the portable code, for 32-bit and
    /// 64-bit accumulators, sharpening and blurring.
    #[test]
    fn every_tier_matches_portable() {
        let mut seed = 0x1357_9BDFu32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for (w, h) in [(1, 1), (5, 3), (33, 17), (64, 40), (131, 70)] {
            let ss = w + 3;
            let src = Plane { data: (0..ss * h).map(|_| rnd()).collect(), stride: ss };
            for (sx, sy, amount) in [(2, 2, 65536), (1, 4, -78643), (6, 6, 163840), (11, 11, 327680), (11, 1, -131072)]
            {
                let run = |t: Tier| {
                    let mut dst = Plane { data: vec![0x55; w * h].into(), stride: w };
                    unsharp_plane(t, &src, &mut dst, w, h, Param { sx, sy, amount });
                    dst.data
                };
                let want = run(Tier::Scalar);
                for t in cpu::available() {
                    assert_eq!(run(t), want, "{t:?} {w}x{h} {sx}/{sy} amount {amount}");
                }
            }
        }
    }

    #[test]
    fn binomials() {
        assert_eq!(binomial(4), vec![1, 4, 6, 4, 1]);
        assert_eq!(binomial(2), vec![1, 2, 1]);
        assert_eq!(binomial(22).iter().map(|v| *v as u64).sum::<u64>(), 1 << 22);
    }

    #[test]
    fn known_values() {
        // 3x3 kernel [1 2 1; 2 4 2; 1 2 1] / 16 on a single bright pixel.
        let mut f = solid(PixelFormat::Gray8, 5, 5, &[100]);
        f.planes[0].data[12] = 116;
        // amount 1: centre: blur = 100 + 16*4/16 = 104 -> 116 + 12 = 128;
        // direct neighbour: blur = 102 -> 100 - 2 = 98; diagonal: blur 101 -> 99.
        let o = &run_ok("unsharp", "3:3:1", vec![f.clone()])[0];
        assert_eq!(o.planes[0].data[12], 128);
        assert_eq!(o.planes[0].data[11], 98);
        assert_eq!(o.planes[0].data[6], 99);
        assert_eq!(o.planes[0].data[0], 100);
        // amount -1 blurs: centre 116 - 12 = 104.
        let o = &run_ok("unsharp", "3:3:-1", vec![f])[0];
        assert_eq!(o.planes[0].data[12], 104);
        assert_eq!(o.planes[0].data[11], 102);
    }

    #[test]
    fn identity_and_errors() {
        assert_identity("unsharp", "5:5:0", PixelFormat::Yuv420p);
        assert_identity("unsharp", "la=0:ca=0:aa=0", PixelFormat::Yuva444p);
        assert_timestamps("unsharp", "", PixelFormat::Yuv420p);
        // Default: chroma untouched.
        let input = clip(PixelFormat::Yuv420p, 64, 48, 1);
        let o = run_ok("unsharp", "", input.clone());
        assert_eq!(o[0].planes[1], input[0].planes[1]);
        assert_ne!(o[0].planes[0], input[0].planes[0]);
        // A flat picture is unchanged by any setting.
        let f = solid(PixelFormat::Yuv420p, 32, 32, &[77, 100, 200]);
        assert!(same_pixels(&run_ok("unsharp", "23:23:5:23:23:5", vec![f.clone()])[0], &f));
        assert!(run("unsharp", "4:4", vec![f.clone()]).is_err());
        assert!(run("unsharp", "25:5", vec![f.clone()]).is_err());
        assert!(run("unsharp", "5:5:6", vec![f]).is_err());
        let _ = run_ok("unsharp", "23:23:2:23:23:2", clip(PixelFormat::Yuv420p, 2, 2, 1));
    }

    #[test]
    fn matches_ffmpeg_exactly() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        for args in ["", "7:7:1.5", "3:9:-1.2:5:3:0.7", "13:13:2.5:11:11:-0.5", "lx=3:ly=3:la=5"] {
            if let Some(db) = assert_matches_ffmpeg("unsharp", args, &format!("unsharp={args}"), &frames, 100.0) {
                assert!(db.is_infinite());
            }
        }
    }
}
