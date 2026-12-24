//! Scaler benchmark: `cargo run --release -p fffmpeg-vfilters --example bench_scale -- <in.yuv> <w> <h> <args> [out.yuv] [pix_fmt]`
//! Reads raw frames into memory, times `scale` over all of them and optionally writes the result.
use fffmpeg_core::{Frame, LinkInfo, PixelFormat, Rational, Registry, VideoFrame};
use std::io::Write;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: bench_scale <in.raw> <w> <h> <scale args> [out.raw] [pix_fmt] [filter]");
        std::process::exit(2);
    }
    let (w, h): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let fmt = a.get(6).and_then(|s| PixelFormat::from_name(s)).unwrap_or(PixelFormat::Yuv420p);
    let filter = a.get(7).map(|s| s.as_str()).unwrap_or("scale");
    let data = std::fs::read(&a[1]).expect("read input");
    let fsize = fmt.image_size(w, h);
    let frames: Vec<VideoFrame> = data
        .chunks_exact(fsize)
        .enumerate()
        .map(|(i, c)| {
            let mut f = VideoFrame::from_packed_bytes(fmt, w, h, c).unwrap();
            f.pts = Some(i as i64);
            f
        })
        .collect();
    let mut reg = Registry::new();
    fffmpeg_vfilters::register(&mut reg);
    let mut best = f64::MAX;
    let mut result = Vec::new();
    // BENCH_FRAMES: frames pushed per round (the input is cycled); BENCH_ROUNDS: rounds.
    let env_num =
        |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).filter(|v| *v > 0).unwrap_or(d);
    let n = env_num("BENCH_FRAMES", frames.len());
    let rounds = env_num("BENCH_ROUNDS", 5);
    if frames.is_empty() {
        eprintln!("no complete frame in the input");
        std::process::exit(1);
    }
    for _round in 0..rounds {
        let mut f = reg.make_filter(filter, &a[4]).expect("make filter");
        f.configure(&[LinkInfo::video(w, h, fmt, Rational::new(25, 1), Rational::new(1, 25))]).expect("configure");
        let mut out = Vec::with_capacity(4);
        let t = Instant::now();
        let same = std::env::var("BENCH_SAME").is_ok();
        for i in 0..n {
            let fr = &frames[i % frames.len()];
            // BENCH_SAME: always feed the first frame (like ffmpeg's `color` source, whose
            // single picture stays hot in the cache).
            let fr = if same { &frames[0] } else { fr };
            f.push(0, Frame::Video(fr.clone()), &mut out).unwrap();
            for (_, o) in out.drain(..) {
                if _round == 0 && a.get(5).map_or(false, |p| p != "-") {
                    result.push(o);
                }
            }
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    // Cost of the per-frame input clone, measured separately so it can be subtracted.
    let t = Instant::now();
    for i in 0..n {
        std::hint::black_box(frames[i % frames.len()].clone());
    }
    let clone = t.elapsed().as_secs_f64();
    println!(
        "{} frames: best {:.3} ms/frame ({:.1} fps) incl. input clone {:.3} ms/frame; threads {}; net {:.3}",
        n,
        best * 1e3 / n as f64,
        n as f64 / best,
        clone * 1e3 / n as f64,
        rayon::current_num_threads(),
        (best - clone).max(0.0) * 1e3 / n as f64
    );
    if let Some(p) = a.get(5).filter(|p| *p != "-") {
        let mut o = std::io::BufWriter::new(std::fs::File::create(p).unwrap());
        for f in &result {
            if let Frame::Video(v) = f {
                o.write_all(&v.to_packed_bytes()).unwrap();
            }
        }
    }
}
