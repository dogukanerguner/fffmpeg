//! `unsharp`: unsharp mask (sharpen with a positive amount, blur with a negative one).
//!
//! The blur is a separable binomial kernel of the requested size evaluated in exact
//! integer arithmetic with replicated edges; `out = src + (src - blur) * amount` in
//! 16.16 fixed point.
use super::{clamp_idx, map_planes, Pool};
use crate::common::{self, VideoFilter};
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
        Some(common::yuv8_gray())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let params = self.params;
        let mut mask = 0;
        for p in 0..super::nplanes(frame.format) {
            if params[kind(p)].amount != 0 {
                mask |= 1 << p;
            }
        }
        map_planes(&mut frame, mask, &mut self.pool, |p, w, h, src, dst| {
            unsharp_plane(src, dst, w, h, params[kind(p)])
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

fn unsharp_plane(src: &Plane, dst: &mut Plane, w: usize, h: usize, p: Param) {
    let (sx, sy, amount) = (p.sx, p.sy, p.amount);
    let kx = binomial(2 * sx);
    let ky = binomial(2 * sy);
    let bits = (2 * (sx + sy)) as u32;
    let wide = bits + 8 > 32;
    let half32 = if wide { 0 } else { 1u32 << (bits - 1) };
    let half64 = 1u64 << (bits - 1);
    let (ss, sdata) = (src.stride, &src.data);
    let band = common::band_rows(h).min(32);
    dst.data.par_chunks_mut(band * w).enumerate().for_each_init(
        || Scratch { pad: vec![0u8; w + 2 * sx], hs: Vec::new(), acc: vec![0u32; w], acc64: Vec::new() },
        |sc, (bi, out)| {
            let y0 = bi * band;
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
                    for (a, s) in hrow.iter_mut().zip(&sc.pad[k..k + w]) {
                        *a += *c * *s as u32;
                    }
                }
            }
            let hs = &sc.hs;
            let hrow = |i: isize| {
                let y = clamp_idx(i, h) - lo;
                &hs[y * w..y * w + w]
            };
            for (i, drow) in out.chunks_mut(w).enumerate() {
                let y = (y0 + i) as isize;
                let srow = &sdata[(y0 + i) * ss..(y0 + i) * ss + w];
                if !wide {
                    sc.acc.fill(0);
                    for (k, c) in ky.iter().enumerate() {
                        for (a, v) in sc.acc.iter_mut().zip(hrow(y + k as isize - sy as isize)) {
                            *a += *c * *v;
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
                        for (a, v) in sc.acc64.iter_mut().zip(hrow(y + k as isize - sy as isize)) {
                            *a += *c as u64 * *v as u64;
                        }
                    }
                    for ((d, s), a) in drow.iter_mut().zip(srow).zip(sc.acc64.iter()) {
                        let blur = ((*a + half64) >> bits) as i32;
                        let s = *s as i32;
                        *d = (s + (((s - blur) * amount) >> 16)).clamp(0, 255) as u8;
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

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
