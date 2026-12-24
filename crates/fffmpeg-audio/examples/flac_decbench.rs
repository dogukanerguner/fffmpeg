//! Decode a FLAC file and report the speed.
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
    let mut dec = make_decoder(&params, &Options::new()).expect("decoder");
    let mut pcm: Vec<u8> = Vec::new();
    let mut samples = 0u64;
    while let Ok(packet) = demux.read_packet() {
        dec.send_packet(&packet).expect("decode");
        let frame = dec.receive_frame().expect("frame").into_audio().expect("audio");
        samples += frame.samples() as u64;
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
    if let Some(out) = args.get(2) {
        std::fs::write(out, &pcm).expect("write output");
    }
    let secs = t0.elapsed().as_secs_f64();
    let audio = samples as f64 / params.sample_rate.max(1) as f64;
    eprintln!("{samples} samples ({audio:.1} s) in {secs:.3} s = {:.0}x realtime", audio / secs.max(1e-9));
}
