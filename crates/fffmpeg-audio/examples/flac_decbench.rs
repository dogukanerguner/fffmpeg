//! Decode a FLAC file and report the speed of the demuxer and of the decoder.
//!
//! `cargo run --release -p fffmpeg-audio --example flac_decbench -- in.flac [out.pcm]`
use fffmpeg_audio::flac::{decoder::make_decoder, format};
use fffmpeg_core::{AudioData, Input, Options};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: flac_decbench in.flac [out.pcm]");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let mut demux = format::open(Input::open(&args[1]).expect("open input"), &Options::new()).expect("demuxer");
    let params = demux.streams()[0].params.clone();
    let mut packets = Vec::new();
    while let Ok(packet) = demux.read_packet() {
        packets.push(packet);
    }
    let demux_secs = t0.elapsed().as_secs_f64();
    let mut best = f64::INFINITY;
    let mut samples = 0u64;
    let mut pcm: Vec<u8> = Vec::new();
    for round in 0..5 {
        let t1 = Instant::now();
        let mut dec = make_decoder(&params, &Options::new()).expect("decoder");
        samples = 0;
        for packet in &packets {
            dec.send_packet(packet).expect("decode");
            let frame = dec.receive_frame().expect("frame").into_audio().expect("audio");
            samples += frame.samples() as u64;
            if round > 0 || args.len() < 3 {
                continue;
            }
            // Interleave like `ffmpeg -f s16le` / `-f s32le` would.
            match &frame.data {
                AudioData::S16(planes) => {
                    for i in 0..frame.samples() {
                        for p in planes {
                            pcm.extend_from_slice(&p[i].to_le_bytes());
                        }
                    }
                }
                AudioData::S32(planes) => {
                    for i in 0..frame.samples() {
                        for p in planes {
                            pcm.extend_from_slice(&p[i].to_le_bytes());
                        }
                    }
                }
                _ => {}
            }
        }
        if round > 0 {
            best = best.min(t1.elapsed().as_secs_f64());
        }
    }
    if let Some(out) = args.get(2) {
        std::fs::write(out, &pcm).expect("write output");
    }
    let audio = samples as f64 / params.sample_rate.max(1) as f64;
    eprintln!(
        "{} packets, {samples} samples ({audio:.1} s): demux {demux_secs:.3} s, decode {best:.3} s = {:.0}x realtime",
        packets.len(),
        audio / best.max(1e-9)
    );
}
