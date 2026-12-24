use crate::testutil::*;
use fffmpeg_core::pixconv;
use fffmpeg_core::{PixelFormat, Rational, VideoFrame};
use std::collections::HashSet;
use std::process::{Command, Stdio};
use std::time::Instant;

/// An RGB24 picture with exactly `n` distinct colours.
fn few_colors(w: usize, h: usize, n: usize, t: usize) -> VideoFrame {
    let mut f = VideoFrame::new(PixelFormat::Rgb24, w, h);
    for (i, px) in f.planes[0].data.chunks_exact_mut(3).enumerate() {
        let c = (i + t * 3) % n;
        px.copy_from_slice(&[(c * 37 % 256) as u8, (c * 91 % 251) as u8, (255 - c) as u8]);
    }
    f.pts = Some(t as i64 * 3 + 5);
    f.duration = 3;
    f.time_base = Rational::new(1, 90);
    f
}

fn rgb_clip(w: usize, h: usize, n: usize) -> Vec<VideoFrame> {
    clip(PixelFormat::Rgb24, w, h, n)
}

fn palette_of(args: &str, frames: &[VideoFrame]) -> VideoFrame {
    let out = run_ok("palettegen", args, frames.to_vec());
    assert_eq!(out.len(), 1, "palettegen must emit exactly one palette");
    let p = out.into_iter().next().unwrap();
    assert_eq!((p.format, p.width, p.height), (PixelFormat::Bgra, 16, 16));
    p
}

fn apply(args: &str, frames: &[VideoFrame], pal: &VideoFrame) -> Vec<VideoFrame> {
    let out = run2("paletteuse", args, frames.to_vec(), vec![pal.clone()]).expect("paletteuse");
    assert_eq!(out.len(), frames.len());
    for o in &out {
        assert_eq!(o.format, PixelFormat::Pal8);
        assert_eq!(o.planes[1].data.len(), 1024);
    }
    out
}

fn to_rgb(f: &VideoFrame) -> VideoFrame {
    pixconv::convert(f, PixelFormat::Rgb24).expect("pal8 → rgb24")
}

fn distinct_opaque(pal: &VideoFrame) -> HashSet<[u8; 3]> {
    pal.planes[0].data.chunks_exact(4).filter(|p| p[3] == 255).map(|p| [p[2], p[1], p[0]]).collect()
}

#[test]
fn lossless_when_colours_fit() {
    for n in [1usize, 2, 17, 200, 255] {
        let frames = vec![few_colors(40, 30, n, 0), few_colors(40, 30, n, 1)];
        let pal = palette_of("", &frames);
        assert_eq!(distinct_opaque(&pal).len(), n);
        // Last entry is the reserved transparent colour (lime, alpha 0), BGRA order.
        assert_eq!(pal.planes[0].data[255 * 4..], [0, 255, 0, 0]);
        for dither in ["none", "sierra2_4a", "floyd_steinberg"] {
            let out = apply(&format!("dither={dither}"), &frames, &pal);
            for (a, b) in frames.iter().zip(&out) {
                assert!(same_pixels(a, &to_rgb(b)), "{n} colours, dither={dither}: not lossless");
            }
        }
    }
    // 256 colours fit only without the transparent slot.
    let frames = vec![few_colors(64, 32, 256, 0)];
    let pal = palette_of("reserve_transparent=0", &frames);
    assert_eq!(distinct_opaque(&pal).len(), 256);
    let out = apply("dither=none", &frames, &pal);
    assert!(same_pixels(&frames[0], &to_rgb(&out[0])));
    let pal = palette_of("", &frames);
    assert_eq!(distinct_opaque(&pal).len(), 255);
}

#[test]
fn max_colors_and_options() {
    let frames = rgb_clip(96, 64, 2);
    for (args, want) in
        [("max_colors=16", 15), ("16:0", 16), ("max_colors=2", 1), ("max_colors=100:reserve_transparent=0", 100)]
    {
        let pal = palette_of(args, &frames);
        assert_eq!(distinct_opaque(&pal).len(), want, "{args}");
    }
    let pal = palette_of("transparency_color=0x102030", &frames);
    assert_eq!(pal.planes[0].data[255 * 4..], [0x30, 0x20, 0x10, 0]);
    let reg = registry();
    assert!(reg.make_filter("palettegen", "max_colors=1").is_err());
    assert!(reg.make_filter("palettegen", "max_colors=257").is_err());
    assert!(reg.make_filter("palettegen", "stats_mode=bogus").is_err());
    assert!(reg.make_filter("palettegen", "nope=1").is_err());
    assert!(reg.make_filter("paletteuse", "dither=bogus").is_err());
    assert!(reg.make_filter("paletteuse", "bayer_scale=6").is_err());
    assert!(reg.make_filter("paletteuse", "bayer:3:rectangle:1:100").is_ok());
}

#[test]
fn more_colours_means_better_quality() {
    let frames = rgb_clip(128, 96, 1);
    let mut last = 0.0;
    for n in [4, 16, 64, 256] {
        let pal = palette_of(&format!("max_colors={n}:reserve_transparent=0"), &frames);
        let out = apply("dither=none", &frames, &pal);
        let db = psnr(&frames[0], &to_rgb(&out[0]));
        assert!(db > last, "{n} colours: {db:.2} dB is not better than {last:.2} dB");
        last = db;
    }
    assert!(last > 35.0, "256 colours only reach {last:.2} dB");
}

#[test]
fn stats_modes() {
    // Static background + a small moving square with its own colours.
    let mut frames = Vec::new();
    for t in 0..3usize {
        let mut f = few_colors(32, 32, 5, 0);
        for y in 4..8 {
            for x in 4 + t * 4..8 + t * 4 {
                f.planes[0].data[(y * 32 + x) * 3..(y * 32 + x) * 3 + 3].copy_from_slice(&[250, (x * 9) as u8, 1]);
            }
        }
        f.pts = Some(t as i64);
        frames.push(f);
    }
    let full = palette_of("stats_mode=full", &frames);
    let diff = palette_of("stats_mode=diff:max_colors=4", &frames);
    assert!(distinct_opaque(&full).len() > 5);
    // With only 3 colours, `diff` favours the moving colours (red ≈ 250) over the background.
    assert!(distinct_opaque(&diff).iter().any(|c| c[0] >= 240 && c[2] < 20), "{:?}", distinct_opaque(&diff));
    let single = run_ok("palettegen", "stats_mode=single", frames.clone());
    assert_eq!(single.len(), 3);
    for (s, f) in single.iter().zip(&frames) {
        assert_eq!(s.pts, f.pts);
        assert_eq!((s.width, s.height), (16, 16));
    }
    // `new=1`: one palette per frame.
    let out = run2("paletteuse", "new=1:dither=none", frames.clone(), single).unwrap();
    assert_eq!(out.len(), 3);
    for (a, b) in frames.iter().zip(&out) {
        assert!(same_pixels(a, &to_rgb(b)));
    }
}

#[test]
fn every_dither_mode_is_sane() {
    let frames = rgb_clip(160, 120, 2);
    let pal = palette_of("", &frames);
    for d in ["none", "bayer", "heckbert", "floyd_steinberg", "sierra2", "sierra2_4a", "sierra3", "burkes", "atkinson"]
    {
        let out = apply(&format!("dither={d}"), &frames, &pal);
        let db = out.iter().zip(&frames).map(|(o, f)| psnr(f, &to_rgb(o))).fold(f64::INFINITY, f64::min);
        eprintln!("dither={d}: {db:.2} dB vs original");
        assert!(db > 30.0, "dither={d}: {db:.2} dB");
    }
    for s in 0..=5 {
        let out = apply(&format!("dither=bayer:bayer_scale={s}"), &frames, &pal);
        assert!(psnr(&frames[0], &to_rgb(&out[0])) > 18.0, "bayer_scale={s}");
    }
    // With a tiny palette, error diffusion keeps the local average closer than no dithering.
    let pal = palette_of("max_colors=8:reserve_transparent=0", &frames);
    let blur = |f: &VideoFrame| {
        let (w, h) = (f.width / 8, f.height / 8);
        let mut v = vec![0f64; w * h * 3];
        for y in 0..h * 8 {
            for x in 0..w * 8 {
                for c in 0..3 {
                    v[((y / 8) * w + x / 8) * 3 + c] += f.planes[0].data[(y * f.width + x) * 3 + c] as f64 / 64.0;
                }
            }
        }
        v
    };
    let err = |d: &str| {
        let out = apply(&format!("dither={d}"), &frames, &pal);
        let (a, b) = (blur(&frames[0]), blur(&to_rgb(&out[0])));
        a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / a.len() as f64
    };
    let (none, fs, s24) = (err("none"), err("floyd_steinberg"), err("sierra2_4a"));
    assert!(fs < none * 0.75 && s24 < none * 0.75, "none {none:.2}, fs {fs:.2}, sierra2_4a {s24:.2}");
}

#[test]
fn timestamps_and_buffering() {
    let frames: Vec<VideoFrame> = (0..4).map(|t| few_colors(24, 16, 30, t)).collect();
    let pal = palette_of("", &frames);
    assert_eq!(pal.pts, Some(0));
    // Palette arrives after all the video (the usual split → palettegen → paletteuse graph).
    let mut h = Harness::new("paletteuse", "", &[&frames[0], &pal]).unwrap();
    assert_eq!(h.out_links[0].pix_fmt, PixelFormat::Pal8);
    assert_eq!((h.out_links[0].width, h.out_links[0].height), (24, 16));
    for f in &frames {
        assert!(h.push(0, f.clone()).unwrap().is_empty());
    }
    let mut out = h.push(1, pal.clone()).unwrap();
    out.extend(h.finish().unwrap());
    assert_eq!(out.len(), 4);
    for (a, b) in frames.iter().zip(&out) {
        assert_eq!((a.pts, a.duration), (b.pts, b.duration));
        assert_eq!((a.time_base.num, a.time_base.den), (b.time_base.num, b.time_base.den));
        assert!(same_pixels(a, &to_rgb(b)));
    }
    // Palette first, then video: frames come out immediately.
    let mut h = Harness::new("paletteuse", "", &[&frames[0], &pal]).unwrap();
    assert!(h.push(1, pal.clone()).unwrap().is_empty());
    assert_eq!(h.push(0, frames[0].clone()).unwrap().len(), 1);
    assert_eq!(h.finish().unwrap().len(), 0);
    // No palette at all: an error, not a panic or silence.
    let mut h = Harness::new("paletteuse", "", &[&frames[0], &pal]).unwrap();
    h.push(0, frames[0].clone()).unwrap();
    assert!(h.finish().is_err());
    // Wrong palette size.
    let bad = pattern(PixelFormat::Bgra, 8, 8, 0);
    assert!(Harness::new("paletteuse", "", &[&frames[0], &bad]).is_err());
}

#[test]
fn transparency() {
    let mut f = pattern(PixelFormat::Bgra, 32, 32, 0);
    for (i, px) in f.planes[0].data.chunks_exact_mut(4).enumerate() {
        px[3] = if i % 32 < 16 { 0 } else { 255 };
    }
    let pal = palette_of("", &[f.clone()]);
    let out = apply("dither=none", &[f.clone()], &pal);
    let back = pixconv::convert(&out[0], PixelFormat::Bgra).unwrap();
    for (i, (idx, px)) in out[0].planes[0].data.iter().zip(back.planes[0].data.chunks_exact(4)).enumerate() {
        if i % 32 < 16 {
            assert_eq!(*idx, 255, "transparent pixel must use the reserved entry");
            assert_eq!(px[3], 0);
        } else {
            assert_ne!(*idx, 255);
            assert_eq!(px[3], 255);
        }
    }
    // alpha_threshold=0: nothing is transparent.
    let out = apply("dither=none:alpha_threshold=0", &[f.clone()], &pal);
    assert!(out[0].planes[0].data.iter().all(|i| *i != 255));
}

#[test]
fn diff_mode_rectangle() {
    let base = pattern(PixelFormat::Rgb24, 64, 48, 0);
    let mut second = base.clone();
    second.pts = Some(1);
    for y in 10..20 {
        for x in 30..40 {
            second.planes[0].data[(y * 64 + x) * 3] ^= 0x80;
        }
    }
    let frames = vec![base.clone(), second.clone(), second.clone()];
    let pal = palette_of("", &frames);
    for d in ["none", "sierra2_4a"] {
        let out = apply(&format!("dither={d}:diff_mode=rectangle"), &frames, &pal);
        let (a, b, c) = (&out[0].planes[0].data, &out[1].planes[0].data, &out[2].planes[0].data);
        let mut changed = 0;
        for y in 0..48 {
            for x in 0..64 {
                let inside = (10..20).contains(&y) && (30..40).contains(&x);
                if a[y * 64 + x] != b[y * 64 + x] {
                    assert!(inside, "pixel outside the changed rectangle was re-quantised");
                    changed += 1;
                }
            }
        }
        assert!(changed > 50);
        assert_eq!(b, c, "identical frame must reuse the previous output");
        assert!(psnr(&second, &to_rgb(&out[1])) > 30.0);
    }
    let plain = apply("dither=none", &frames, &pal);
    let rect = apply("dither=none:diff_mode=rectangle", &frames, &pal);
    assert!(same_pixels(&plain[1], &rect[1]));
}

fn ffmpeg_pipeline(frames: &[VideoFrame], dither: &str) -> Option<Vec<VideoFrame>> {
    ffmpeg_vf(&format!("split[a][b];[a]palettegen[p];[b][p]paletteuse=dither={dither}"), frames)
}

#[test]
fn quality_vs_ffmpeg() {
    let frames = rgb_clip(192, 144, 3);
    for dither in ["none", "sierra2_4a", "bayer"] {
        let Some(theirs) = ffmpeg_pipeline(&frames, dither) else {
            eprintln!("skipping: ffmpeg not found");
            return;
        };
        let pal = palette_of("", &frames);
        let ours: Vec<VideoFrame> = apply(&format!("dither={dither}"), &frames, &pal).iter().map(to_rgb).collect();
        let (a, b) = (min_psnr(&ours, &frames), min_psnr(&theirs, &frames));
        eprintln!("dither={dither}: ours {a:.2} dB, ffmpeg {b:.2} dB (vs original)");
        assert!(a > b - 1.0, "dither={dither}: ours {a:.2} dB vs ffmpeg {b:.2} dB");
    }
}

#[test]
fn nearest_colour_matches_ffmpeg() {
    let frames = rgb_clip(192, 144, 2);
    let Some(ffpal) = ffmpeg_vf_ex("palettegen", &frames, PixelFormat::Bgra, 16, 16, &[]) else {
        eprintln!("skipping: ffmpeg not found");
        return;
    };
    assert_eq!(ffpal.len(), 1);
    let theirs = ffmpeg_pipeline(&frames, "none").unwrap();
    let ours: Vec<VideoFrame> = apply("dither=none", &frames, &ffpal[0]).iter().map(to_rgb).collect();
    let (mut same, mut total) = (0usize, 0usize);
    for (a, b) in ours.iter().zip(&theirs) {
        for (p, q) in a.planes[0].data.chunks_exact(3).zip(b.planes[0].data.chunks_exact(3)) {
            total += 1;
            same += (p == q) as usize;
        }
    }
    let frac = same as f64 / total as f64;
    let db = min_psnr(&ours, &theirs);
    eprintln!("same palette, dither=none: {:.3}% identical pixels, {db:.2} dB vs ffmpeg", frac * 100.0);
    assert!(frac > 0.97, "only {:.2}% of pixels pick the same palette entry as ffmpeg", frac * 100.0);
    // Where we differ, our pick must be at least as good on average (same error vs original).
    let (a, b) = (min_psnr(&ours, &frames), min_psnr(&theirs, &frames));
    assert!(a > b - 0.3, "ours {a:.2} dB vs ffmpeg {b:.2} dB");
}

#[test]
#[ignore]
fn bench_palette() {
    let (w, h, n) = (1920usize, 1080usize, 12usize);
    let frames: Vec<VideoFrame> = (0..n).map(|i| pattern(PixelFormat::Bgra, w, h, i % 4)).collect();
    let t = Instant::now();
    let pal = palette_of("", &frames);
    let gen = t.elapsed().as_secs_f64();
    eprintln!(
        "palettegen      : ours {:7.1} fps ({:.1} ms/frame incl. final quantisation)",
        n as f64 / gen,
        gen * 1e3 / n as f64
    );
    let mut ours = Vec::new();
    for d in ["none", "bayer", "sierra2_4a", "floyd_steinberg"] {
        let mut hn = Harness::new("paletteuse", &format!("dither={d}"), &[&frames[0], &pal]).unwrap();
        hn.push(1, pal.clone()).unwrap();
        hn.push(0, frames[0].clone()).unwrap();
        let inputs = frames.clone();
        let t = Instant::now();
        for f in inputs {
            assert_eq!(hn.push(0, f).unwrap().len(), 1);
        }
        let fps = n as f64 / t.elapsed().as_secs_f64();
        ours.push((d, fps));
    }
    let ff = ffmpeg_path();
    let dir = TempDir::new("palbench");
    let inp = dir.path("in.raw");
    if ff.is_some() {
        let mut raw = Vec::new();
        for f in &frames {
            f.write_packed(&mut raw);
        }
        std::fs::write(&inp, &raw).unwrap();
    }
    let time = |vf: &str| -> Option<f64> {
        let ff = ff.as_ref()?;
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t = Instant::now();
            let ok = Command::new(ff)
                .args([
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgra",
                    "-s",
                    &format!("{w}x{h}"),
                    "-r",
                    "25",
                    "-i",
                ])
                .arg(&inp)
                .args(["-vf", vf, "-f", "null", "-"])
                .stdin(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            assert!(ok);
            best = best.min(t.elapsed().as_secs_f64());
        }
        Some(best)
    };
    let base = time("null");
    let tgen = time("palettegen");
    if let (Some(b), Some(g)) = (base, tgen) {
        eprintln!("palettegen      : ffmpeg {:7.1} fps", n as f64 / (g - b).max(1e-4));
    }
    for (d, fps) in ours {
        let theirs = time(&format!("split[a][b];[a]palettegen[p];[b][p]paletteuse=dither={d}"))
            .zip(tgen)
            .map(|(t, g)| n as f64 / (t - g).max(1e-4));
        match theirs {
            Some(x) => eprintln!("paletteuse {d:16}: ours {fps:7.1} fps, ffmpeg {x:7.1} fps ({:.1}x)", fps / x),
            None => eprintln!("paletteuse {d:16}: ours {fps:7.1} fps (ffmpeg not found)"),
        }
    }
}
