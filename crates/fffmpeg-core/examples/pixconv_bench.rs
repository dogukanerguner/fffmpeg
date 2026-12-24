//! Pixel format conversion benchmark / dump tool.
//!
//! ```text
//! cargo run --release -p fffmpeg-core --example pixconv_bench -- \
//!     rgb24 yuv420p 1920 1080 [--iters N] [--matrix bt709] [--range full] [--in raw] [--out raw]
//! ```
//!
//! Prints the best and median wall time per frame, the process CPU time per frame
//! and an FNV-1a hash of the converted picture. `RAYON_NUM_THREADS=1` gives the
//! single-thread figure.
use fffmpeg_core::{pixconv, ColorInfo, ColorMatrix, ColorRange, PixelFormat, VideoFrame};
use std::time::Instant;

fn fnv(planes: &VideoFrame) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for p in &planes.planes {
        for &b in &p.data {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pos: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    if pos.len() < 4 {
        eprintln!("usage: pixconv_bench SRC DST W H [--iters N] [--matrix M] [--range R] [--in FILE] [--out FILE]");
        std::process::exit(2);
    }
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let src_fmt = PixelFormat::from_name(pos[0]).expect("source pixel format");
    let dst_fmt = PixelFormat::from_name(pos[1]).expect("destination pixel format");
    let (w, h): (usize, usize) = (pos[2].parse().unwrap(), pos[3].parse().unwrap());
    let iters: usize = opt("--iters").map_or(50, |v| v.parse().unwrap());
    let mut color = ColorInfo::UNSPECIFIED;
    if let Some(m) = opt("--matrix") {
        color.matrix = ColorMatrix::parse(&m).expect("matrix");
    }
    if let Some(r) = opt("--range") {
        color.range = ColorRange::parse(&r).expect("range");
    }

    let size = src_fmt.image_size(w, h);
    let data = match opt("--in") {
        Some(path) => {
            let mut d = std::fs::read(path).expect("input file");
            assert!(d.len() >= size, "input file is smaller than one frame");
            d.truncate(size);
            d
        }
        None => {
            // deterministic noise over a gradient
            let mut s = 0x9e3779b97f4a7c15u64;
            (0..size)
                .map(|i| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((i / 7) as u8) ^ ((s >> 56) as u8 & 0x3f)
                })
                .collect()
        }
    };
    let mut src = VideoFrame::from_packed_bytes(src_fmt, w, h, &data).expect("frame");
    if src_fmt.is_yuv() {
        src.color = color;
    }

    let mut out = pixconv::convert_with(&src, dst_fmt, color).expect("convert");
    let mut times = Vec::with_capacity(iters);
    let t_all = Instant::now();
    for _ in 0..iters {
        let t = Instant::now();
        out = pixconv::convert_with(&src, dst_fmt, color).expect("convert");
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let total = t_all.elapsed().as_secs_f64() * 1e3;
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{}->{} {}x{}: best {:.3} ms  median {:.3} ms  mean {:.3} ms  hash {:016x}",
        src_fmt.name(),
        dst_fmt.name(),
        w,
        h,
        times[0],
        times[times.len() / 2],
        total / iters.max(1) as f64,
        fnv(&out)
    );
    if let Some(path) = opt("--out") {
        std::fs::write(path, out.to_packed_bytes()).expect("output file");
    }
}
