//! Colour adjustment filters: `eq`, `hue`, `negate`, `lut`/`lutyuv`/`lutrgb`, `curves`,
//! `colorbalance`, `colorchannelmixer`, `colorlevels`, `colortemperature`, `limiter`,
//! `colorize`, `monochrome`.
use crate::common::PAR_THRESHOLD;
use fffmpeg_core::{pixconv, PixelFormat, Registry, VideoFrame};
use rayon::prelude::*;

mod curves;
mod eq;
mod hue;
mod lut;
mod misc;
mod negate;
mod rgbfx;

pub fn register(reg: &mut Registry) {
    eq::register(reg);
    hue::register(reg);
    negate::register(reg);
    lut::register(reg);
    curves::register(reg);
    rgbfx::register(reg);
    misc::register(reg);
}

/// RGB formats the per-pixel RGB filters work on natively (packed and planar).
pub(crate) fn rgb_formats() -> Vec<PixelFormat> {
    crate::common::fmts(&[crate::common::RGB8, crate::common::GBR8, crate::common::GBR_DEEP])
}

/// Apply `f([r, g, b, a]) -> [r, g, b, a]` to every pixel of an 8-bit RGB frame (packed
/// or GBR planar), row-parallel. Formats without alpha read `a = 255` and drop the
/// returned alpha. Frames of any other format are left untouched.
pub(crate) fn map_rgb<F>(frame: &mut VideoFrame, f: F)
where
    F: Fn([u8; 4]) -> [u8; 4] + Sync + Send,
{
    let (w, h) = (frame.width, frame.height);
    let par = w * h >= PAR_THRESHOLD;
    if let Some((ro, go, bo, ao, step)) = pixconv::rgb8_layout(frame.format) {
        let pl = &mut frame.planes[0];
        let stride = pl.stride.max(1);
        let row = |row: &mut [u8]| match ao {
            Some(ao) => {
                for px in row[..w * step].chunks_exact_mut(4) {
                    let o = f([px[ro], px[go], px[bo], px[ao]]);
                    px[ro] = o[0];
                    px[go] = o[1];
                    px[bo] = o[2];
                    px[ao] = o[3];
                }
            }
            None => {
                for px in row[..w * step].chunks_exact_mut(3) {
                    let o = f([px[ro], px[go], px[bo], 255]);
                    px[ro] = o[0];
                    px[go] = o[1];
                    px[bo] = o[2];
                }
            }
        };
        if par {
            pl.data.par_chunks_mut(stride).take(h).for_each(row);
        } else {
            pl.data.chunks_mut(stride).take(h).for_each(row);
        }
        return;
    }
    if !matches!(frame.format, PixelFormat::Gbrp | PixelFormat::Gbrap) {
        return;
    }
    let (gp, rest) = frame.planes.split_at_mut(1);
    let (bp, rest) = rest.split_at_mut(1);
    let (rp, ap) = rest.split_at_mut(1);
    let (gs, bs, rs) = (gp[0].stride.max(1), bp[0].stride.max(1), rp[0].stride.max(1));
    match ap.first_mut() {
        Some(ap) => {
            let asz = ap.stride.max(1);
            let row = |(((g, b), r), a): (((&mut [u8], &mut [u8]), &mut [u8]), &mut [u8])| {
                for (((g, b), r), a) in g[..w].iter_mut().zip(&mut b[..w]).zip(&mut r[..w]).zip(&mut a[..w]) {
                    let o = f([*r, *g, *b, *a]);
                    *r = o[0];
                    *g = o[1];
                    *b = o[2];
                    *a = o[3];
                }
            };
            if par {
                gp[0]
                    .data
                    .par_chunks_mut(gs)
                    .zip(bp[0].data.par_chunks_mut(bs))
                    .zip(rp[0].data.par_chunks_mut(rs))
                    .zip(ap.data.par_chunks_mut(asz))
                    .take(h)
                    .for_each(row);
            } else {
                gp[0]
                    .data
                    .chunks_mut(gs)
                    .zip(bp[0].data.chunks_mut(bs))
                    .zip(rp[0].data.chunks_mut(rs))
                    .zip(ap.data.chunks_mut(asz))
                    .take(h)
                    .for_each(row);
            }
        }
        None => {
            let row = |((g, b), r): ((&mut [u8], &mut [u8]), &mut [u8])| {
                for ((g, b), r) in g[..w].iter_mut().zip(&mut b[..w]).zip(&mut r[..w]) {
                    let o = f([*r, *g, *b, 255]);
                    *r = o[0];
                    *g = o[1];
                    *b = o[2];
                }
            };
            if par {
                gp[0]
                    .data
                    .par_chunks_mut(gs)
                    .zip(bp[0].data.par_chunks_mut(bs))
                    .zip(rp[0].data.par_chunks_mut(rs))
                    .take(h)
                    .for_each(row);
            } else {
                gp[0]
                    .data
                    .chunks_mut(gs)
                    .zip(bp[0].data.chunks_mut(bs))
                    .zip(rp[0].data.chunks_mut(rs))
                    .take(h)
                    .for_each(row);
            }
        }
    }
}

/// Apply independent per-channel tables (R, G, B, A order; `None` = leave the channel).
pub(crate) fn apply_rgb_luts(frame: &mut VideoFrame, luts: &[Option<[u8; 256]>; 4]) {
    if luts.iter().all(|l| l.is_none()) {
        return;
    }
    if matches!(frame.format, PixelFormat::Gbrp | PixelFormat::Gbrap) {
        // Plane order is G, B, R, A.
        let (w, h) = (frame.width, frame.height);
        for (p, c) in [(0usize, 1usize), (1, 2), (2, 0), (3, 3)] {
            if let (Some(l), Some(pl)) = (&luts[c], frame.planes.get_mut(p)) {
                apply_lut(pl, w, h, l);
            }
        }
        return;
    }
    let Some((ro, go, bo, ao, step)) = pixconv::rgb8_layout(frame.format) else {
        return;
    };
    // Tables indexed by byte position inside the pixel: the row loop has fixed offsets.
    let id = identity_lut();
    let mut l = [id; 4];
    l[ro] = luts[0].unwrap_or(id);
    l[go] = luts[1].unwrap_or(id);
    l[bo] = luts[2].unwrap_or(id);
    if let Some(ao) = ao {
        l[ao] = luts[3].unwrap_or(id);
    }
    let (w, h) = (frame.width, frame.height);
    let l = &l;
    crate::common::par_rows(&mut frame.planes[0], h, |_, row| {
        if step == 3 {
            for px in row[..w * 3].chunks_exact_mut(3) {
                if let [a, b, c] = px {
                    *a = l[0][*a as usize];
                    *b = l[1][*b as usize];
                    *c = l[2][*c as usize];
                }
            }
        } else {
            for px in row[..w * 4].chunks_exact_mut(4) {
                if let [a, b, c, d] = px {
                    *a = l[0][*a as usize];
                    *b = l[1][*b as usize];
                    *c = l[2][*c as usize];
                    *d = l[3][*d as usize];
                }
            }
        }
    });
}

/// Table lookup over one row, eight samples per step (one 64-bit load/store per step).
#[inline]
pub(crate) fn lut_row(row: &mut [u8], lut: &[u8; 256]) {
    let mut chunks = row.chunks_exact_mut(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let o = [
            lut[(v & 255) as usize],
            lut[((v >> 8) & 255) as usize],
            lut[((v >> 16) & 255) as usize],
            lut[((v >> 24) & 255) as usize],
            lut[((v >> 32) & 255) as usize],
            lut[((v >> 40) & 255) as usize],
            lut[((v >> 48) & 255) as usize],
            lut[(v >> 56) as usize],
        ];
        c.copy_from_slice(&o);
    }
    for v in chunks.into_remainder() {
        *v = lut[*v as usize];
    }
}

/// Apply a table to the visible part of a plane, in parallel bands.
pub(crate) fn apply_lut(plane: &mut fffmpeg_core::Plane, w: usize, h: usize, lut: &[u8; 256]) {
    let stride = plane.stride.max(1);
    let rows = crate::common::band_rows(h);
    crate::common::par_bands(plane, h, rows, |_, band| {
        for row in band.chunks_mut(stride) {
            let n = w.min(row.len());
            lut_row(&mut row[..n], lut);
        }
    });
}

/// Run a trivially vectorisable per-row kernel over a plane. Such kernels are limited by
/// memory bandwidth, so below a few megabytes one thread beats the dispatch overhead.
pub(crate) fn simple_rows<F>(plane: &mut fffmpeg_core::Plane, w: usize, h: usize, f: F)
where
    F: Fn(&mut [u8]) + Sync + Send,
{
    const PAR_BYTES: usize = 4 << 20;
    let stride = plane.stride.max(1);
    if stride * h >= PAR_BYTES {
        let rows = crate::common::band_rows(h);
        crate::common::par_bands(plane, h, rows, |_, band| {
            for row in band.chunks_mut(stride) {
                let n = w.min(row.len());
                f(&mut row[..n]);
            }
        });
    } else {
        for row in plane.data.chunks_mut(stride).take(h) {
            let n = w.min(row.len());
            f(&mut row[..n]);
        }
    }
}

pub(crate) fn identity_lut() -> [u8; 256] {
    let mut l = [0u8; 256];
    for (i, v) in l.iter_mut().enumerate() {
        *v = i as u8;
    }
    l
}

pub(crate) fn is_identity(l: &[u8; 256]) -> bool {
    l.iter().enumerate().all(|(i, v)| *v as usize == i)
}

/// `None` for an identity table.
pub(crate) fn non_identity(l: [u8; 256]) -> Option<[u8; 256]> {
    if is_identity(&l) {
        None
    } else {
        Some(l)
    }
}

/// Round half to even, like C's `lrint` in the default rounding mode.
#[inline]
pub(crate) fn lrint(v: f64) -> i64 {
    v.round_ties_even() as i64
}

/// [`map_rgb`] for planar RGB with more than eight bits; an alpha of `peak` where there is
/// none.
pub(crate) fn map_rgb_deep<F>(frame: &mut VideoFrame, f: F)
where
    F: Fn([i32; 4]) -> [i32; 4] + Sync + Send,
{
    let (w, h, max) = (frame.width, frame.height, crate::common::peak(frame.format));
    let (gp, rest) = frame.planes.split_at_mut(1);
    let (bp, rest) = rest.split_at_mut(1);
    let (rp, ap) = rest.split_at_mut(1);
    let (gs, bs, rs) = (gp[0].stride, bp[0].stride, rp[0].stride);
    let get = |r: &[u8], x: usize| u16::from_le_bytes([r[2 * x], r[2 * x + 1]]) as i32;
    let put = |r: &mut [u8], x: usize, v: i32| r[2 * x..2 * x + 2].copy_from_slice(&(v as u16).to_le_bytes());
    let mut none: Vec<u8> = Vec::new();
    let (alpha, astride, has) = match ap.first_mut() {
        Some(a) => (a.data.to_mut(), a.stride, true),
        None => {
            none.resize(h, 0);
            (&mut none, 1, false)
        }
    };
    gp[0]
        .data
        .par_chunks_mut(gs)
        .zip(bp[0].data.par_chunks_mut(bs))
        .zip(rp[0].data.par_chunks_mut(rs))
        .zip(alpha.par_chunks_mut(astride))
        .take(h)
        .for_each(|(((g, b), r), a)| {
            for x in 0..w {
                let o = f([get(r, x), get(g, x), get(b, x), if has { get(a, x) } else { max }]);
                put(r, x, o[0]);
                put(g, x, o[1]);
                put(b, x, o[2]);
                if has {
                    put(a, x, o[3]);
                }
            }
        });
}

/// [`apply_rgb_luts`] for planar RGB with more than eight bits: a table per channel, in the
/// order R, G, B, A.
pub(crate) fn apply_rgb_tables(frame: &mut VideoFrame, tables: &[Option<Vec<u16>>; 4]) {
    let (w, h) = (frame.width, frame.height);
    for (p, c) in [(0usize, 1usize), (1, 2), (2, 0), (3, 3)] {
        if let (Some(l), Some(pl)) = (&tables[c], frame.planes.get_mut(p)) {
            crate::common::apply_table(pl, w, h, true, l);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;
    use std::process::{Command, Stdio};
    use std::time::Instant;

    #[test]
    fn everything_is_registered() {
        let reg = registry();
        for name in [
            "eq",
            "hue",
            "negate",
            "lut",
            "lutyuv",
            "lutrgb",
            "curves",
            "colorbalance",
            "colorchannelmixer",
            "colorlevels",
            "colortemperature",
            "limiter",
            "colorize",
            "monochrome",
        ] {
            let d = reg.filter(name).unwrap_or_else(|| panic!("{name} is not registered"));
            assert_eq!(d.signature, "V->V");
            assert!(reg.make_filter(name, "").is_ok(), "{name} with default options");
            assert!(reg.make_filter(name, "no_such_option=1").is_err(), "{name} must reject unknown options");
        }
    }

    /// Single-thread table lookup throughput: plain loop vs the 8-at-a-time row kernel.
    #[test]
    #[ignore]
    fn bench_lut_kernel() {
        let mut lut = [0u8; 256];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = (i * 7 + 3) as u8;
        }
        let mut buf: Vec<u8> = (0..1920 * 1080).map(|i| (i * 31 % 251) as u8).collect();
        let (mut plain, mut fast) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..40 {
            let t = Instant::now();
            for v in buf.iter_mut() {
                *v = lut[*v as usize];
            }
            plain = plain.min(t.elapsed().as_secs_f64());
            let t = Instant::now();
            super::lut_row(&mut buf, &lut);
            fast = fast.min(t.elapsed().as_secs_f64());
        }
        std::hint::black_box(&buf);
        eprintln!("1080p luma LUT, one thread: plain {:.3} ms, lut_row {:.3} ms", plain * 1e3, fast * 1e3);
    }

    /// (best, median) per-frame filter time as fps on native `fmt` input. The best frame is
    /// the least disturbed one, which matters on a busy machine.
    fn our_fps(fmt: PixelFormat, name: &str, args: &str, w: usize, h: usize, n: usize) -> (f64, f64) {
        let proto = pattern(fmt, w, h, 0);
        let mut hn = Harness::new(name, args, &[&proto]).expect("bench filter");
        let mut times = Vec::with_capacity(n);
        for i in 0..n + 3 {
            let mut f = proto.clone();
            f.pts = Some(i as i64);
            let t = Instant::now();
            let out = hn.push(0, f).unwrap();
            let dt = t.elapsed().as_secs_f64();
            std::hint::black_box(&out);
            if i >= 3 {
                times.push(dt);
            }
        }
        times.sort_by(|a, b| a.total_cmp(b));
        (1.0 / times[0].max(1e-9), 1.0 / times[times.len() / 2].max(1e-9))
    }

    /// ffmpeg's filter-only cost on native `fmt` rawvideo with `-vf null` as the baseline:
    /// (fps from single-thread CPU time, fps from multi-thread wall time; best of 3 each).
    fn their_fps(fmt: PixelFormat, vf: &str, w: usize, h: usize, n: usize) -> Option<(f64, f64)> {
        let ff = ffmpeg_path()?;
        let dir = TempDir::new("colour-bench");
        let inp = dir.path("in.raw");
        let mut raw = Vec::new();
        for i in 0..n {
            pattern(fmt, w, h, i % 2).write_packed(&mut raw);
        }
        std::fs::write(&inp, &raw).ok()?;
        drop(raw);
        // Returns (cpu seconds, wall seconds).
        let time = |vf: &str, single: bool| -> (f64, f64) {
            let mut best = (f64::INFINITY, f64::INFINITY);
            for _ in 0..3 {
                let mut cmd = Command::new(&ff);
                cmd.args(["-v", "info", "-nostats", "-benchmark"]);
                if single {
                    cmd.args(["-filter_threads", "1"]);
                }
                cmd.args(["-f", "rawvideo", "-pix_fmt", fmt.name()])
                    .args(["-s", &format!("{w}x{h}"), "-r", "25", "-i"])
                    .arg(&inp)
                    .args(["-vf", vf, "-f", "null", "-"])
                    .stdin(Stdio::null());
                let t = Instant::now();
                let out = cmd.output().expect("run ffmpeg");
                let wall = t.elapsed().as_secs_f64();
                assert!(out.status.success(), "ffmpeg bench run failed for -vf {vf}");
                let log = String::from_utf8_lossy(&out.stderr);
                let field = |key: &str| -> f64 {
                    log.rsplit_once(key)
                        .and_then(|(_, r)| r.split('s').next())
                        .and_then(|v| v.trim().parse::<f64>().ok())
                        .unwrap_or(f64::NAN)
                };
                let cpu = field("utime=") + field("stime=");
                best = (best.0.min(cpu), best.1.min(wall));
            }
            best
        };
        let (base1, with1) = (time("null", true), time(vf, true));
        let (base_n, with_n) = (time("null", false), time(vf, false));
        Some((n as f64 / (with1.0 - base1.0).max(1e-3), n as f64 / (with_n.1 - base_n.1).max(1e-3)))
    }

    /// `cargo test --release -p fffmpeg-vfx --no-default-features --features colour -- --ignored --nocapture bench_colour`
    #[test]
    #[ignore]
    fn bench_colour() {
        let (w, h, n) = (1920, 1080, 100);
        let (yuv, rgb) = (PixelFormat::Yuv420p, PixelFormat::Rgb24);
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
        eprintln!("1080p fps; 1T = one filter thread (ours: best frame, ffmpeg: CPU time); MT = all threads (ours: best / median frame, ffmpeg: wall)");
        for (fmt, name, args) in [
            (yuv, "eq", "contrast=1.2:brightness=0.05:saturation=1.3"),
            (yuv, "eq", "gamma=1.4:saturation=1.2"),
            (yuv, "hue", "h=30:s=1.2"),
            (yuv, "hue", "s=0"),
            (yuv, "hue", "b=1"),
            (yuv, "negate", ""),
            (yuv, "lutyuv", "y=gammaval(0.8)"),
            (yuv, "limiter", "min=16:max=235"),
            (yuv, "colorize", "hue=30:mix=0.5"),
            (yuv, "monochrome", "cb=0.2:cr=-0.2"),
            (rgb, "curves", "preset=vintage"),
            (rgb, "lutrgb", "r=negval:g=val*0.8"),
            (rgb, "colorbalance", "rs=0.3:gm=-0.2:bh=0.4"),
            (rgb, "colorchannelmixer", ".393:.769:.189:0:.349:.686:.168:0:.272:.534:.131"),
            (rgb, "colorlevels", "rimin=0.1:rimax=0.9"),
            (rgb, "colortemperature", "temperature=4000"),
        ] {
            let ours1 = one.install(|| our_fps(fmt, name, args, w, h, n)).0;
            let (best, median) = our_fps(fmt, name, args, w, h, n);
            let vf = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            let short: String = vf.chars().take(44).collect();
            match their_fps(fmt, &vf, w, h, n) {
                Some((t1, tn)) => eprintln!(
                    "{:<8}{short:<45} 1T ours {ours1:>6.0} ffmpeg {t1:>6.0} | MT ours {best:>6.0}/{median:>6.0} ffmpeg {tn:>6.0}",
                    fmt.name()
                ),
                None => eprintln!("{:<8}{short:<45} 1T ours {ours1:>6.0} | MT ours {best:>6.0}/{median:>6.0}", fmt.name()),
            }
        }
    }
}
