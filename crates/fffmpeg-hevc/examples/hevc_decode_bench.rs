//! Time the decoding of a raw H.265 stream, without reading the file, hashing or writing.
//!
//! `cargo run --release -p fffmpeg-hevc --example hevc_decode_bench -- in.hevc [--loops N] [--threads N]`
use fffmpeg_core::{planepool, CodecId, CodecParameters, Options, Packet, PixelFormat};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)?.parse::<usize>().ok());
    let (loops, threads) = (option("--loops").unwrap_or(1), option("--threads").unwrap_or(1));
    let data = std::fs::read(&args[0]).expect("read");
    let mut packets = vec![Vec::new()];
    let mut coded = false;
    for nal in fffmpeg_core::h26x::annexb_nals(&data) {
        let kind = nal[0] >> 1 & 63;
        if coded && (kind >= 32 && kind != 40 || kind < 32 && nal[2] & 0x80 != 0) {
            packets.push(Vec::new());
            coded = false;
        }
        coded |= kind < 32;
        let p = packets.last_mut().expect("a packet");
        p.extend_from_slice(&[0, 0, 0, 1]);
        p.extend_from_slice(nal);
    }
    let packets: Vec<Packet> = packets.into_iter().map(|data| Packet { data, ..Default::default() }).collect();
    let mut options = Options::new();
    options.set("threads", threads.to_string());
    let mut best = f64::MAX;
    let mut frames = 0;
    for _ in 0..loops {
        let params = CodecParameters::video(CodecId::Hevc, 0, 0, PixelFormat::Yuv420p);
        let mut dec = fffmpeg_hevc::make_decoder(&params, &options).expect("decoder");
        frames = 0;
        let start = Instant::now();
        for p in &packets {
            dec.send_packet(p).expect("decode");
            while let Ok(f) = dec.receive_frame() {
                // (as the command does)
                planepool::give(f);
                frames += 1;
            }
        }
        dec.flush().expect("flush");
        while let Ok(f) = dec.receive_frame() {
            planepool::give(f);
            frames += 1;
        }
        best = best.min(start.elapsed().as_secs_f64());
    }
    println!("{frames} frames, best of {loops}: {:.1} ms, {:.1} frames/s", best * 1e3, frames as f64 / best);
}
