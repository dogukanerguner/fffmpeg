//! Blur, sharpen, edge and denoise filters. All of them work plane by plane on planar
//! formats; rows, bands or column strips are processed in parallel.
use fffmpeg_core::{PixelFormat, Plane, Registry, VideoFrame};

mod boxblur;
mod conv;
mod edgedetect;
mod gblur;
mod hqdn3d;
mod median;
mod noise;
mod smartblur;
mod unsharp;

pub fn register(reg: &mut Registry) {
    boxblur::register(reg);
    gblur::register(reg);
    unsharp::register(reg);
    conv::register(reg);
    edgedetect::register(reg);
    hqdn3d::register(reg);
    median::register(reg);
    noise::register(reg);
    smartblur::register(reg);
}

/// Number of planes of `fmt`.
pub(crate) fn nplanes(fmt: PixelFormat) -> usize {
    fmt.desc().planes as usize
}

/// Recycles plane buffers between frames. A filter that replaces a plane keeps the old
/// buffer and uses it as the destination of the next frame, so that in steady state no
/// memory is allocated (and no fresh pages are faulted in) per frame.
#[derive(Default)]
pub(crate) struct Pool(Vec<Vec<u8>>);

impl Pool {
    /// A buffer of exactly `len` bytes with unspecified contents.
    pub(crate) fn take(&mut self, len: usize) -> Vec<u8> {
        let best = self
            .0
            .iter()
            .enumerate()
            .filter(|(_, v)| v.capacity() >= len)
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i);
        match best {
            Some(i) => {
                let mut v = self.0.swap_remove(i);
                v.resize(len, 0);
                v
            }
            None => vec![0u8; len],
        }
    }
    pub(crate) fn give(&mut self, v: Vec<u8>) {
        if self.0.len() < 8 && v.capacity() > 0 {
            self.0.push(v);
        }
    }
}

/// Replace every plane selected by `mask` (bit `p` = plane `p`) with the result of
/// `f(p, w, h, src, dst)`. `dst` has a tight stride (`w` samples) and **unspecified contents**:
/// `f` must write every sample.
pub(crate) fn map_planes<F>(frame: &mut VideoFrame, mask: u32, pool: &mut Pool, mut f: F)
where
    F: FnMut(usize, usize, usize, &Plane, &mut Plane),
{
    let fmt = frame.format;
    for p in 0..nplanes(fmt).min(frame.planes.len()) {
        if mask & (1 << p) == 0 {
            continue;
        }
        let (w, h) = (fmt.plane_width(p, frame.width), fmt.plane_height(p, frame.height));
        if w == 0 || h == 0 {
            continue;
        }
        let stride = fmt.plane_row_bytes(p, frame.width);
        let mut dst = Plane { data: pool.take(stride * h).into(), stride };
        f(p, w, h, &frame.planes[p], &mut dst);
        let old = std::mem::replace(&mut frame.planes[p], dst);
        pool.give(old.data.reclaim().unwrap_or_default());
    }
}

/// The same for formats with more than eight bits: `f(p, w, h, src)` gives the new samples.
pub(crate) fn map_deep<F>(frame: &mut VideoFrame, mask: u32, mut f: F)
where
    F: FnMut(usize, usize, usize, &[u16]) -> Vec<u16>,
{
    let fmt = frame.format;
    for p in 0..nplanes(fmt).min(frame.planes.len()) {
        let (w, h) = (fmt.plane_width(p, frame.width), fmt.plane_height(p, frame.height));
        if mask & (1 << p) != 0 && w > 0 && h > 0 {
            let v = f(p, w, h, &crate::common::samples(&frame.planes[p], w, h, true));
            crate::common::store(&mut frame.planes[p], w, h, true, &v);
        }
    }
}

/// Width of the column strips used for vertical passes: narrow enough that a strip of
/// the whole picture height stays cache friendly, wide enough to vectorise.
pub(crate) fn strip_width(w: usize) -> usize {
    let t = rayon::current_num_threads().max(1);
    (w / (t * 2)).clamp(32, 128).min(w.max(1))
}

/// Split the first `h` rows of a row-major buffer into vertical strips of `sw` columns.
/// Returns `(first column, rows of the strip)` so that strips can be processed in parallel.
pub(crate) fn col_strips<T>(
    data: &mut [T],
    stride: usize,
    w: usize,
    h: usize,
    sw: usize,
) -> Vec<(usize, Vec<&mut [T]>)> {
    let sw = sw.max(1);
    let n = w.div_ceil(sw);
    let mut strips: Vec<(usize, Vec<&mut [T]>)> = (0..n).map(|i| (i * sw, Vec::with_capacity(h))).collect();
    for row in data.chunks_mut(stride.max(1)).take(h) {
        if row.len() < w {
            break;
        }
        let mut rest = &mut row[..w];
        for s in strips.iter_mut() {
            let n = sw.min(rest.len());
            let (a, b) = std::mem::take(&mut rest).split_at_mut(n);
            s.1.push(a);
            rest = b;
        }
    }
    strips
}

/// Index with replicated edges.
#[inline(always)]
pub(crate) fn clamp_idx(i: isize, len: usize) -> usize {
    i.clamp(0, len as isize - 1) as usize
}

/// Index mirrored around the edge samples (`-1 → 1`, `len → len-2`), safe for any offset.
#[inline(always)]
pub(crate) fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut m = i.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices() {
        assert_eq!(reflect_idx(-1, 5), 1);
        assert_eq!(reflect_idx(5, 5), 3);
        assert_eq!(reflect_idx(-9, 5), 1);
        assert_eq!(reflect_idx(3, 1), 0);
        assert_eq!(clamp_idx(-3, 4), 0);
        assert_eq!(clamp_idx(9, 4), 3);
    }

    #[test]
    fn strips_cover_everything() {
        let mut v: Vec<u32> = (0..7 * 5).collect();
        let strips = col_strips(&mut v, 7, 6, 5, 4);
        assert_eq!(strips.len(), 2);
        assert_eq!(strips[0].0, 0);
        assert_eq!(strips[1].0, 4);
        assert_eq!(strips[1].1[2], &[18, 19]);
        assert_eq!(strips[0].1.len(), 5);
    }

    /// Every filter of this module with arguments that actually change the picture.
    const ALL: &[(&str, &str)] = &[
        ("boxblur", "2:2"),
        ("avgblur", "3"),
        ("gblur", "sigma=2:steps=2"),
        ("unsharp", "5:5:1.2:3:3:0.5"),
        ("smartblur", "lr=2:lt=4"),
        ("convolution", "0m=1 2 1 2 4 2 1 2 1:1m=1 1 1:1mode=row:2m=1 2 3 2 1:2mode=column"),
        ("sobel", ""),
        ("prewitt", ""),
        ("roberts", ""),
        ("kirsch", ""),
        ("scharr", ""),
        ("edgedetect", "mode=canny"),
        ("hqdn3d", ""),
        ("median", "1"),
        ("median", "2:percentile=0.3"),
        ("noise", "alls=20:allf=t"),
    ];

    #[test]
    fn everything_is_registered() {
        let reg = crate::testutil::registry();
        for (name, _) in ALL {
            let d = reg.filter(name).unwrap_or_else(|| panic!("{name} is not registered"));
            assert_eq!(d.signature, "V->V");
        }
    }

    /// Planes with a stride larger than the visible width (as decoders produce) must give
    /// the same pixels as tightly packed ones.
    #[test]
    fn padded_strides_do_not_matter() {
        use crate::testutil::{clip, run_ok, same_pixels};
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Gray8] {
            let tight = clip(fmt, 45, 27, 3);
            let padded: Vec<VideoFrame> = tight
                .iter()
                .map(|f| {
                    let mut g = f.clone();
                    for (p, pl) in g.planes.iter_mut().enumerate() {
                        let (w, h) = (fmt.plane_width(p, f.width), fmt.plane_height(p, f.height));
                        let stride = w + 19;
                        let mut data = vec![0xA5u8; stride * h];
                        for y in 0..h {
                            data[y * stride..y * stride + w].copy_from_slice(&f.planes[p].data[y * w..y * w + w]);
                        }
                        *pl = Plane { data: data.into(), stride };
                    }
                    g
                })
                .collect();
            for (name, args) in ALL {
                let a = run_ok(name, args, tight.clone());
                let b = run_ok(name, args, padded.clone());
                assert_eq!(a.len(), 3, "{name}");
                for (x, y) in a.iter().zip(&b) {
                    assert!(same_pixels(x, y), "{name}={args}: stride dependent output ({fmt})");
                }
            }
        }
    }

    /// Odd sizes, every planar layout, tiny pictures: nothing may panic and the geometry,
    /// format (except for filters that convert) and timestamps must survive.
    #[test]
    fn all_formats_and_sizes() {
        use crate::testutil::{clip, run};
        let fmts = [
            PixelFormat::Yuv420p,
            PixelFormat::Yuv422p,
            PixelFormat::Yuv444p,
            PixelFormat::Yuv410p,
            PixelFormat::Yuv411p,
            PixelFormat::Yuv440p,
            PixelFormat::Yuva420p,
            PixelFormat::Gray8,
            PixelFormat::Gbrp,
            PixelFormat::Gbrap,
            PixelFormat::Rgb24,
        ];
        for (name, args) in ALL {
            for fmt in fmts {
                for (w, h) in [(33, 17), (16, 16), (7, 5), (3, 2), (1, 1)] {
                    let input = clip(fmt, w, h, 2);
                    match run(name, args, input.clone()) {
                        Ok(out) => {
                            assert_eq!(out.len(), 2, "{name} {fmt} {w}x{h}");
                            for (i, o) in out.iter().enumerate() {
                                assert_eq!((o.width, o.height), (w, h), "{name} {fmt}");
                                assert_eq!(o.pts, input[i].pts, "{name} {fmt}");
                                assert_eq!(o.to_packed_bytes().len(), o.format.image_size(w, h));
                            }
                        }
                        // Only a radius that does not fit the picture may be refused.
                        Err(e) => assert!(name == &"boxblur" && w.min(h) < 24, "{name}={args} {fmt} {w}x{h}: {e}"),
                    }
                }
            }
        }
    }

    /// Defaults and positional argument order against ffmpeg.
    #[test]
    fn defaults_and_positional_arguments_match_ffmpeg() {
        use crate::testutil::{assert_matches_ffmpeg, clip};
        let frames = clip(PixelFormat::Yuv420p, 96, 64, 2);
        for (name, args, min) in [
            ("boxblur", "", 100.0),
            ("boxblur", "4:1:2:3", 100.0),
            ("gblur", "", 100.0),
            ("gblur", "3:2:1:1.5", 60.0),
            ("avgblur", "", 100.0),
            ("avgblur", "3:1:5", 100.0),
            ("unsharp", "3:5:0.8:5:3:-0.4", 100.0),
            ("smartblur", "2:0.5:3:1:1:0", 55.0),
            ("median", "", 100.0),
            ("median", "2:1:3:0.4", 100.0),
            ("sobel", "1:0.5:2", 100.0),
            ("hqdn3d", "3:2:5:4", 100.0),
            ("convolution", "", 100.0),
            ("convolution", "1 1 1 1 1 1 1 1 1:0 0 0 0 2 0 0 0 0:1 0 1 0 1 0 1 0 1:0 0 0 0 1 0 0 0 0:0.1:0.4", 100.0),
            ("noise", "", 100.0),
        ] {
            if args.contains(":0.1:0.4") && crate::testutil::differs_before_8("convolution with positional rdiv") {
                continue;
            }
            let vf = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            assert_matches_ffmpeg(name, args, &vf, &frames, min);
        }
        let gray = clip(PixelFormat::Gray8, 96, 64, 2);
        assert_matches_ffmpeg("edgedetect", "0.4:0.1", "edgedetect=0.4:0.1", &gray, 100.0);
        assert_matches_ffmpeg("edgedetect", "0.4:0.1:colormix", "edgedetect=0.4:0.1:colormix", &gray, 100.0);
    }

    /// Odd picture sizes against ffmpeg (chroma planes of 18x11).
    #[test]
    fn odd_sizes_match_ffmpeg() {
        use crate::testutil::{assert_matches_ffmpeg, clip};
        let frames = clip(PixelFormat::Yuv420p, 35, 21, 3);
        for (name, args) in ALL {
            if matches!(*name, "noise") {
                continue; // random by design
            }
            let vf = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            // ffmpeg's column-mode convolution does not compute a convolution (rows feed
            // back into each other), so only the square/row planes are comparable.
            let (args, vf) = if *name == "convolution" {
                (
                    "0m=1 2 1 2 4 2 1 2 1:1m=1 1 1:1mode=row".to_string(),
                    "convolution=0m=1 2 1 2 4 2 1 2 1:1m=1 1 1:1mode=row".to_string(),
                )
            } else {
                (args.to_string(), vf)
            };
            let min = if *name == "smartblur" { 45.0 } else { 100.0 };
            assert_matches_ffmpeg(name, &args, &vf, &frames, min);
        }
    }

    // -----------------------------------------------------------------------------------
    // Benchmarks. Wall-clock numbers are meaningless on a busy machine, so both sides are
    // measured in a child process under `/usr/bin/time -p`: CPU time (user + sys) per frame
    // and wall time, best of several interleaved rounds, with the no-filter baseline of
    // each side subtracted.
    // -----------------------------------------------------------------------------------

    /// Frames in the raw file fed to ffmpeg; it is looped 1 (slow filters) or 4 times.
    const BENCH_FILE_FRAMES: usize = 40;

    /// Child side: run `$BENCH_FILTER=$BENCH_ARGS` (or nothing) over 1080p frames.
    #[test]
    #[ignore]
    fn bench_child() {
        use crate::testutil::{pattern, Harness};
        let Ok(name) = std::env::var("BENCH_FILTER") else { return };
        let frames: usize = std::env::var("BENCH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(BENCH_FILE_FRAMES);
        let args = std::env::var("BENCH_ARGS").unwrap_or_default();
        let base: Vec<VideoFrame> = (0..4).map(|i| pattern(PixelFormat::Yuv420p, 1920, 1080, i)).collect();
        // Every input is a fresh copy, as it would come from a decoder; the baseline run
        // ("none") performs the same copies so that they cancel out.
        let input = |i: usize| {
            let mut f = base[i % 4].clone();
            f.pts = Some(i as i64);
            f
        };
        if name == "none" {
            for i in 0..frames {
                std::hint::black_box(input(i));
            }
            return;
        }
        let mut h = Harness::new(&name, &args, &[&base[0]]).unwrap();
        let mut n = 0;
        for i in 0..frames {
            n += h.push(0, input(i)).unwrap().len();
        }
        n += h.finish().unwrap().len();
        assert_eq!(n, frames);
    }

    /// (wall seconds, cpu seconds) of a command run under `/usr/bin/time -p`.
    fn timed(cmd: &mut std::process::Command) -> (f64, f64) {
        let out = cmd.stdin(std::process::Stdio::null()).output().expect("spawn");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "bench child failed: {err}");
        let field = |k: &str| -> f64 {
            err.lines()
                .rev()
                .find_map(|l| l.trim().strip_prefix(k).and_then(|v| v.trim().parse::<f64>().ok()))
                .unwrap_or(f64::NAN)
        };
        (field("real"), field("user") + field("sys"))
    }

    fn ours_cmd(name: &str, args: &str, threads: Option<usize>, loops: usize) -> std::process::Command {
        let mut c = std::process::Command::new("/usr/bin/time");
        c.arg("-p")
            .arg(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "blur::tests::bench_child", "--test-threads", "1"])
            .env("BENCH_FILTER", name)
            .env("BENCH_ARGS", args)
            .env("BENCH_N", (BENCH_FILE_FRAMES * loops).to_string());
        if let Some(t) = threads {
            c.env("RAYON_NUM_THREADS", t.to_string());
        }
        c
    }

    fn ffmpeg_cmd(
        ff: &std::path::Path,
        input: &std::path::Path,
        vf: &str,
        threads: Option<usize>,
        loops: usize,
    ) -> std::process::Command {
        let mut c = std::process::Command::new("/usr/bin/time");
        c.arg("-p").arg(ff).args(["-v", "error"]);
        if let Some(t) = threads {
            c.args(["-threads", &t.to_string(), "-filter_threads", &t.to_string()]);
        }
        c.args(["-stream_loop", &(loops - 1).to_string()])
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", "25", "-i"])
            .arg(input)
            .args(["-vf", vf, "-f", "null", "-"]);
        c
    }

    /// Throughput at 1080p against the system ffmpeg. Run with
    /// `cargo test --release -p fffmpeg-vfx --no-default-features --features blur -- --ignored --nocapture bench_blur`
    /// (`BENCH_ONLY=gblur,unsharp` restricts the list, `BENCH_ROUNDS=n` sets the rounds,
    /// `BENCH_1T=0` skips the single-thread columns).
    #[test]
    #[ignore]
    fn bench_blur() {
        use crate::testutil::{ffmpeg_path, pattern, TempDir};
        // (filter, arguments, loops over the 40-frame file)
        let cases: &[(&str, &str, usize)] = &[
            ("boxblur", "10:2", 4),
            ("gblur", "sigma=5", 4),
            ("unsharp", "", 4),
            ("unsharp", "7:7:1.5", 4),
            ("hqdn3d", "", 4),
            ("avgblur", "5", 4),
            ("median", "1", 1),
            ("median", "3", 1),
            ("convolution", "0m=0 -1 0 -1 5 -1 0 -1 0", 4),
            ("sobel", "", 4),
            ("edgedetect", "mode=canny", 1),
            ("noise", "alls=20:allf=t+u", 4),
            ("smartblur", "", 1),
        ];
        if !std::path::Path::new("/usr/bin/time").exists() {
            eprintln!("skipping: /usr/bin/time not available");
            return;
        }
        let Some(ff) = ffmpeg_path() else {
            eprintln!("skipping: ffmpeg not found");
            return;
        };
        let only = std::env::var("BENCH_ONLY").unwrap_or_default();
        let rounds: usize = std::env::var("BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
        // The single-thread columns double the run time; `BENCH_1T=0` skips them.
        let single = std::env::var("BENCH_1T").map(|v| v != "0").unwrap_or(true);
        let dir = TempDir::new("blurbench");
        let input = dir.path("in.yuv");
        let mut raw = Vec::new();
        for i in 0..BENCH_FILE_FRAMES {
            pattern(PixelFormat::Yuv420p, 1920, 1080, i % 4).write_packed(&mut raw);
        }
        std::fs::write(&input, &raw).unwrap();
        drop(raw);
        let best = |mk: &dyn Fn() -> std::process::Command| {
            (0..rounds)
                .map(|_| timed(&mut mk()))
                .fold((f64::INFINITY, f64::INFINITY), |a, b| (a.0.min(b.0), a.1.min(b.1)))
        };
        eprintln!(
            "{:<42} {:>9} {:>9} {:>6} | {:>9} {:>9} {:>6} | {:>8} {:>8} {:>6}",
            "1920x1080 yuv420p",
            "ours fps",
            "ffmpeg",
            "ratio",
            "1T ours",
            "1T ffmpeg",
            "ratio",
            "cpu ms/f",
            "ffmpeg",
            "ratio"
        );
        // Baselines (no filter) for both loop counts: [ours, ffmpeg, ours 1T, ffmpeg 1T].
        let mut bases: std::collections::HashMap<usize, [(f64, f64); 4]> = std::collections::HashMap::new();
        for (name, args, loops) in cases {
            let loops = *loops;
            if !only.is_empty() && !only.split(',').any(|f| f == *name) {
                continue;
            }
            if crate::testutil::registry().filter(name).is_none() {
                continue;
            }
            let nan = (f64::NAN, f64::NAN);
            let [base_o, base_f, base_o1, base_f1] = *bases.entry(loops).or_insert_with(|| {
                [
                    best(&|| ours_cmd("none", "", None, loops)),
                    best(&|| ffmpeg_cmd(&ff, &input, "null", None, loops)),
                    if single { best(&|| ours_cmd("none", "", Some(1), loops)) } else { nan },
                    if single { best(&|| ffmpeg_cmd(&ff, &input, "null", Some(1), loops)) } else { nan },
                ]
            });
            let n = (BENCH_FILE_FRAMES * loops) as f64;
            let vf = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            let o = best(&|| ours_cmd(name, args, None, loops));
            let f = best(&|| ffmpeg_cmd(&ff, &input, &vf, None, loops));
            let o1 = if single { best(&|| ours_cmd(name, args, Some(1), loops)) } else { nan };
            let f1 = if single { best(&|| ffmpeg_cmd(&ff, &input, &vf, Some(1), loops)) } else { nan };
            let fps = |t: f64, b: f64| n / (t - b).max(1e-3);
            let ms = |t: f64, b: f64| (t - b).max(1e-3) * 1000.0 / n;
            let (of, ffp) = (fps(o.0, base_o.0), fps(f.0, base_f.0));
            let (oc, fc) = (ms(o.1, base_o.1), ms(f.1, base_f.1));
            let one = if single {
                let (o1f, f1f) = (fps(o1.0, base_o1.0), fps(f1.0, base_f1.0));
                format!("{:>9.1} {:>9.1} {:>5.2}x", o1f, f1f, o1f / f1f)
            } else {
                format!("{:>9} {:>9} {:>6}", "-", "-", "-")
            };
            eprintln!(
                "{:<42} {:>9.1} {:>9.1} {:>5.2}x | {} | {:>8.2} {:>8.2} {:>5.2}x",
                vf,
                of,
                ffp,
                of / ffp,
                one,
                oc,
                fc,
                fc / oc
            );
        }
    }
}
