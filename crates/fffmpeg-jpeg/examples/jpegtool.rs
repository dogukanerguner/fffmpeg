//! Developer tool: decode / encode / benchmark.
//!   jpegtool dec in.jpg out.yuv            (prints format, writes packed planes)
//!   jpegtool enc in.yuv w h fmt out.jpg [key=value ...]
//!   jpegtool bench-dec in.jpg iters threads
//!   jpegtool bench-enc in.yuv w h fmt iters threads [key=value ...]
use fffmpeg_core::{
    CodecId, CodecParameters, EncoderConfig, Frame, Options, Packet, PixelFormat, Rational, Registry, VideoFrame,
};
use std::time::Instant;

fn opts(args: &[String]) -> Options {
    let mut o = Options::new();
    for a in args {
        if let Some((k, v)) = a.split_once('=') {
            o.set(k, v);
        }
    }
    o
}

fn load(path: &str, w: usize, h: usize, fmt: &str) -> Vec<VideoFrame> {
    let (pf, full) = PixelFormat::parse(fmt).expect("pix fmt");
    let data = std::fs::read(path).unwrap();
    let size = pf.image_size(w, h);
    data.chunks_exact(size)
        .map(|c| {
            let mut f = VideoFrame::from_packed_bytes(pf, w, h, c).unwrap();
            if full {
                f.color.range = fffmpeg_core::ColorRange::Full;
            }
            f
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut reg = Registry::new();
    fffmpeg_jpeg::register(&mut reg);
    match a[1].as_str() {
        "dec" => {
            let data = std::fs::read(&a[2]).unwrap();
            let f = fffmpeg_jpeg::decode(&data).unwrap();
            println!("{} {}x{} range={:?}", f.format, f.width, f.height, f.color.range);
            std::fs::write(&a[3], f.to_packed_bytes()).unwrap();
        }
        "enc" => {
            let frames = load(&a[2], a[3].parse().unwrap(), a[4].parse().unwrap(), &a[5]);
            let o = fffmpeg_jpeg::EncodeOptions::from_options(&opts(&a[7..])).unwrap();
            let out = fffmpeg_jpeg::encode_with(&frames[0], &o).unwrap();
            std::fs::write(&a[6], out).unwrap();
        }
        "bench-dec" => {
            // input: raw mjpeg stream (or single jpeg); decodes all pictures `iters` times
            let data = std::fs::read(&a[2]).unwrap();
            let iters: usize = a[3].parse().unwrap();
            let mut o = opts(&a[5..]);
            o.set("threads", a[4].clone());
            let fd = reg.demuxer_by_name("mjpeg").unwrap();
            let mut dm = (fd.demuxer.unwrap())(fffmpeg_core::Input::from_memory(data, "mem"), &Options::new()).unwrap();
            let mut pkts = Vec::new();
            while let Ok(p) = dm.read_packet() {
                pkts.push(p);
            }
            let params = dm.streams()[0].params.clone();
            let mut dec = (reg.decoder(CodecId::Mjpeg).unwrap().decoder.unwrap())(&params, &o).unwrap();
            let t = Instant::now();
            let mut n = 0usize;
            let mut sum = 0u64;
            for _ in 0..iters {
                for p in &pkts {
                    dec.send_packet(p).unwrap();
                    while let Ok(f) = dec.receive_frame() {
                        if let Frame::Video(v) = f {
                            sum += v.planes[0].data[0] as u64;
                        }
                        n += 1;
                    }
                }
            }
            dec.flush().unwrap();
            while let Ok(_f) = dec.receive_frame() {
                n += 1;
            }
            let dt = t.elapsed().as_secs_f64();
            println!(
                "decoded {n} frames in {dt:.3}s = {:.1} fps ({:.3} ms/frame) [{sum}]",
                n as f64 / dt,
                dt * 1e3 / n as f64
            );
        }
        "bench-enc" => {
            let (w, h) = (a[3].parse().unwrap(), a[4].parse().unwrap());
            let frames = load(&a[2], w, h, &a[5]);
            let iters: usize = a[6].parse().unwrap();
            let mut cfg = EncoderConfig::new(
                CodecParameters::video(CodecId::Mjpeg, w, h, frames[0].format),
                Rational::new(1, 25),
            );
            cfg.threads = a[7].parse().unwrap();
            cfg.options = opts(&a[8..]);
            let mut enc = (reg.encoder(CodecId::Mjpeg).unwrap().encoder.unwrap())(&cfg).unwrap();
            let frames: Vec<Frame> = frames.into_iter().map(Frame::Video).collect();
            let t = Instant::now();
            let mut n = 0usize;
            let mut bytes = 0usize;
            let mut out: Vec<Packet> = Vec::new();
            let mut best = f64::MAX;
            for it in 0..iters {
                let ti = Instant::now();
                for f in &frames {
                    enc.send_frame(f).unwrap();
                    while let Ok(p) = enc.receive_packet() {
                        n += 1;
                        bytes += p.data.len();
                        if it == 0 {
                            out.push(p);
                        }
                    }
                }
                best = best.min(ti.elapsed().as_secs_f64() / frames.len() as f64);
            }
            enc.flush().unwrap();
            while let Ok(p) = enc.receive_packet() {
                n += 1;
                bytes += p.data.len();
                if iters == 1 {
                    out.push(p);
                }
            }
            let dt = t.elapsed().as_secs_f64();
            println!(
                "encoded {n} frames in {dt:.3}s = {:.1} fps ({:.3} ms/frame, best pass {:.3} ms/frame), avg {} bytes",
                n as f64 / dt,
                dt * 1e3 / n as f64,
                best * 1e3,
                bytes / n.max(1)
            );
            if let Ok(path) = std::env::var("JPEGTOOL_OUT") {
                let mut all = Vec::new();
                for p in &out {
                    all.extend_from_slice(&p.data);
                }
                std::fs::write(path, all).unwrap();
            }
        }
        "cmp" => {
            let x = std::fs::read(&a[2]).unwrap();
            let y = std::fs::read(&a[3]).unwrap();
            if x.len() != y.len() {
                println!("SIZE MISMATCH {} vs {}", x.len(), y.len());
                return;
            }
            let (mut max, mut sum, mut sq) = (0i64, 0i64, 0f64);
            for (p, q) in x.iter().zip(y.iter()) {
                let d = (*p as i64 - *q as i64).abs();
                max = max.max(d);
                sum += d;
                sq += (d * d) as f64;
            }
            let mse = sq / x.len() as f64;
            let psnr = if mse > 0.0 { 10.0 * (255.0f64 * 255.0 / mse).log10() } else { 99.0 };
            println!("max {max} mean {:.4} psnr {psnr:.2}", sum as f64 / x.len() as f64);
        }
        _ => eprintln!("unknown command"),
    }
}
