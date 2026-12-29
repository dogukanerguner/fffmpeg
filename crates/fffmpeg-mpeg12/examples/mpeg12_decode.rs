//! Time the decoding of a raw MPEG-1 or MPEG-2 stream; with a second name, write the pictures.
//!
//! `cargo run --release -p fffmpeg-mpeg12 --example mpeg12_decode -- in.m2v [out.yuv] [--loops N] [--threads N]`
use fffmpeg_core::{CodecId, CodecParameters, Decoder, Frame, Options, Packet};
use fffmpeg_mpeg12::Mpeg12Decoder;
use std::io::Write;
use std::time::Instant;

fn main() {
    let mut names = Vec::new();
    let (mut loops, mut threads) = (1usize, "1".to_string());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--loops" => loops = args.next().and_then(|v| v.parse().ok()).expect("--loops N"),
            "--threads" => threads = args.next().expect("--threads N"),
            _ => names.push(a),
        }
    }
    let data = std::fs::read(names.first().expect("usage: mpeg12_decode in.m2v [out.yuv]")).expect("readable input");
    let mut out = names.get(1).map(|n| std::io::BufWriter::new(std::fs::File::create(n).expect("writable output")));
    let mut options = Options::new();
    options.set("threads", &threads);
    // one packet for each picture
    let mut cuts = vec![0];
    let mut seen = false;
    for i in 0..data.len().saturating_sub(3) {
        if data[i..i + 3] == [0, 0, 1] {
            match data[i + 3] {
                1..=0xaf => seen = true,
                0 | 0xb3 | 0xb8 if seen => {
                    cuts.push(i);
                    seen = false;
                }
                _ => {}
            }
        }
    }
    cuts.push(data.len());
    for _ in 0..loops {
        let mut d = Mpeg12Decoder::new(&CodecParameters::new(CodecId::Mpeg2Video), &options).expect("decoder");
        let (mut n, start) = (0, Instant::now());
        for i in 0..cuts.len() {
            match cuts.get(i + 1) {
                Some(&end) => {
                    if let Err(e) = d.send_packet(&Packet::new(0, data[cuts[i]..end].to_vec())) {
                        eprintln!("picture {i}: {e}");
                    }
                }
                None => d.flush().expect("flush"),
            }
            while let Ok(f) = d.receive_frame() {
                n += 1;
                if let (Some(out), Frame::Video(v)) = (&mut out, &f) {
                    for (p, plane) in v.planes.iter().enumerate() {
                        let w = v.format.plane_row_bytes(p, v.width);
                        for line in plane.data.chunks(plane.stride).take(v.format.plane_height(p, v.height)) {
                            out.write_all(&line[..w]).expect("written");
                        }
                    }
                }
                fffmpeg_core::planepool::give(f);
            }
        }
        let t = start.elapsed().as_secs_f64();
        println!("{n} pictures in {t:.3} s: {:.1} per second", n as f64 / t);
    }
}
