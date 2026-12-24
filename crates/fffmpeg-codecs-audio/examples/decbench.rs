//! Codec-only decoding speed: demux a file into memory, then time the decoder alone.
//!
//! `cargo run --release -p fffmpeg-codecs-audio --example decbench -- in.{mp3,aac,flac} [decoder] [threads]`
//!
//! `decoder` is a registered decoder name (default: the highest priority one), `threads`
//! the decoder's `threads` option (default 0 = all cores, 1 = sequential).
use fffmpeg_core::{Error, Frame, Input, Options, Packet, Registry};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: decbench in.{{mp3,aac,flac}} [decoder] [threads]");
        std::process::exit(2);
    }
    let mut reg = Registry::new();
    fffmpeg_audio::register(&mut reg);
    fffmpeg_codecs_audio::register(&mut reg);
    let open = match args[1].rsplit('.').next() {
        Some("mp3") => fffmpeg_audio::mp3::open,
        Some("aac") => fffmpeg_audio::adts::open,
        Some("flac") => fffmpeg_audio::flac::format::open,
        _ => panic!("unknown extension"),
    };
    let t0 = Instant::now();
    let mut demux = open(Input::open(&args[1]).expect("open input"), &Options::new()).expect("demuxer");
    let params = demux.streams()[0].params.clone();
    let mut packets: Vec<Packet> = Vec::new();
    while let Ok(p) = demux.read_packet() {
        packets.push(p);
    }
    let demux_s = t0.elapsed().as_secs_f64();
    let mut opts = Options::new();
    opts.set("threads", args.get(3).map_or("0", |s| s.as_str()));
    let make = match args.get(2).filter(|n| !n.is_empty()) {
        Some(name) => reg.decoder_by_name(name).expect("decoder name").decoder.unwrap(),
        None => reg.decoder(params.codec_id).expect("decoder").decoder.unwrap(),
    };
    let mut best = f64::INFINITY;
    let (mut frames, mut samples) = (0u64, 0u64);
    for _ in 0..7 {
        let mut dec = make(&params, &opts).expect("create decoder");
        (frames, samples) = (0, 0);
        let t = Instant::now();
        let mut drain = |dec: &mut Box<dyn fffmpeg_core::Decoder>| loop {
            match dec.receive_frame() {
                Ok(Frame::Audio(a)) => {
                    frames += 1;
                    samples += a.samples() as u64;
                }
                Ok(_) => {}
                Err(Error::Again) | Err(Error::Eof) => break,
                Err(e) => panic!("{e}"),
            }
        };
        for p in &packets {
            let _ = dec.send_packet(p);
            drain(&mut dec);
        }
        dec.flush().expect("flush");
        drain(&mut dec);
        best = best.min(t.elapsed().as_secs_f64());
    }
    let audio = samples as f64 / params.sample_rate.max(1) as f64;
    println!(
        "{} packets: demux {:.1} ms; decode {:.1} ms best of 7 ({frames} frames, {audio:.1} s of audio, {:.0}x realtime)",
        packets.len(),
        demux_s * 1e3,
        best * 1e3,
        audio / best
    );
}
