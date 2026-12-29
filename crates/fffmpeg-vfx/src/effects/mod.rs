//! Effects: fades, vignette, keying, colour matrix conversion, despill, histogram
//! equalisation, normalisation and lens correction.
use fffmpeg_core::Registry;

mod colormatrix;
mod fade;
mod geq;
mod histeq;
mod key;
mod lenscorrection;
mod normalize;
mod vignette;

/// Move plane `p` out of a frame (leaving an empty plane) so that it can be written
/// while the other planes are read.
pub(crate) fn take_plane(f: &mut fffmpeg_core::VideoFrame, p: usize) -> fffmpeg_core::Plane {
    std::mem::replace(&mut f.planes[p], fffmpeg_core::Plane { data: Vec::new().into(), stride: 0 })
}

pub fn register(reg: &mut Registry) {
    fade::register(reg);
    geq::register(reg);
    vignette::register(reg);
    key::register(reg);
    colormatrix::register(reg);
    histeq::register(reg);
    normalize::register(reg);
    lenscorrection::register(reg);
}

#[cfg(test)]
mod bench {
    use crate::testutil::*;
    use fffmpeg_core::{pixconv, PixelFormat, VideoFrame};
    use std::process::{Command, Stdio};
    use std::time::Instant;

    /// Our throughput on frames that already are in `fmt` (no conversion in the loop).
    fn ours(name: &str, args: &str, fmt: PixelFormat, w: usize, h: usize, n: usize) -> f64 {
        let protos: Vec<VideoFrame> = (0..4)
            .map(|i| {
                let f = pattern(PixelFormat::Yuv420p, w, h, i);
                if fmt == PixelFormat::Yuv420p {
                    f
                } else {
                    pixconv::convert(&f, fmt).unwrap()
                }
            })
            .collect();
        let mut hn = Harness::new(name, args, &[&protos[0]]).expect("bench filter");
        // The machine may be busy: report the fastest of several short batches.
        let mut best = 0f64;
        let mut pts = 0;
        for _ in 0..(n / 4).max(3) {
            let inputs: Vec<VideoFrame> = (0..4)
                .map(|i| {
                    let mut f = protos[i % protos.len()].clone();
                    pts += 1;
                    f.pts = Some(pts);
                    f
                })
                .collect();
            let t = Instant::now();
            let mut outs = Vec::with_capacity(4);
            for f in inputs {
                outs.extend(hn.push(0, f).unwrap());
            }
            let dt = t.elapsed().as_secs_f64();
            best = best.max(4.0 / dt.max(1e-9));
            drop(outs);
        }
        best
    }

    /// ffmpeg's throughput for `-vf vf` on `fmt` input: time with the filter minus the
    /// time with `-vf null`, over `loops` passes through a raw file of `n` frames.
    fn theirs(vf: &str, fmt: PixelFormat, w: usize, h: usize, n: usize, loops: usize) -> Option<f64> {
        let ff = ffmpeg_path()?;
        let dir = TempDir::new("bench");
        let inp = dir.path("in.raw");
        let mut raw = Vec::new();
        for i in 0..n {
            let f = pattern(PixelFormat::Yuv420p, w, h, i % 4);
            let f = if fmt == PixelFormat::Yuv420p { f } else { pixconv::convert(&f, fmt).unwrap() };
            f.write_packed(&mut raw);
        }
        std::fs::write(&inp, &raw).ok()?;
        drop(raw);
        let time = |vf: &str| -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let t = Instant::now();
                let ok = Command::new(&ff)
                    .args(["-v", "error", "-stream_loop", &(loops - 1).to_string()])
                    .args(["-f", "rawvideo", "-pix_fmt", fmt.name()])
                    .args(["-s", &format!("{w}x{h}"), "-r", "25", "-i"])
                    .arg(&inp)
                    .args(["-vf", vf, "-f", "null", "-"])
                    .stdin(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                assert!(ok, "ffmpeg bench run failed for -vf {vf}");
                best = best.min(t.elapsed().as_secs_f64());
            }
            best
        };
        let base = time("null");
        let with = time(vf);
        Some((n * loops) as f64 / (with - base).max(1e-4))
    }

    #[test]
    #[ignore]
    fn bench_effects() {
        use PixelFormat::*;
        let (w, h) = (1920, 1080);
        let cases: &[(&str, &str, PixelFormat)] = &[
            ("fade", "in:0:100000", Yuv420p),
            ("fade", "in:0:100000:color=red", Rgb24),
            ("vignette", "", Yuv420p),
            ("vignette", "dither=0", Yuv420p),
            ("chromakey", "green:0.1:0.05", Yuva420p),
            ("colorkey", "green:0.3:0.1", Rgba),
            ("lumakey", "0.5:0.1:0.1", Yuva420p),
            ("colormatrix", "bt601:bt709", Yuv420p),
            ("despill", "", Rgba),
            ("histeq", "", Rgb24),
            ("normalize", "", Rgb24),
            ("lenscorrection", "k1=-0.2:k2=0.05", Yuv420p),
            ("lenscorrection", "k1=-0.2:k2=0.05:i=bilinear", Yuv420p),
        ];
        // FFFMPEG_BENCH_ONLY=<filter name> restricts the run; FFFMPEG_BENCH_NO_FFMPEG=1 skips ffmpeg.
        let only = std::env::var("FFFMPEG_BENCH_ONLY").ok();
        let no_ffmpeg = std::env::var("FFFMPEG_BENCH_NO_FFMPEG").is_ok();
        for (name, args, fmt) in cases {
            if only.as_deref().is_some_and(|o| o != *name) {
                continue;
            }
            let n = if fmt.desc().bpp > 12 { 16 } else { 40 };
            let o = ours(name, args, *fmt, w, h, 60);
            let vf = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            let t = if no_ffmpeg { None } else { theirs(&vf, *fmt, w, h, n, 200 / n) };
            match t {
                Some(t) => eprintln!("BENCH {name}={args} [{fmt}]: ours {o:.0} fps, ffmpeg {t:.0} fps ({:.2}x)", o / t),
                None => eprintln!("BENCH {name}={args} [{fmt}]: ours {o:.0} fps (ffmpeg not measured)"),
            }
        }
    }
}
