//! Throughput / leak benchmark for the VideoToolbox and AudioToolbox codecs.
//!
//! ```text
//! vtbench dec <h264|hevc> <stream.h264|.hevc> [loops] [output_format]
//! vtbench enc <encoder name> <width> <height> <raw yuv420p file> <frames> [key=value ...]
//! vtbench aac <seconds of audio> [loops]
//! ```
//! Prints frames per second and the resident set size after every loop (a flat RSS over
//! many loops means nothing leaks).
#[path = "../tests/common/mod.rs"]
mod common;

use fffmpeg_core::*;
use fffmpeg_videotoolbox::bitstream::Nal;
use std::time::Instant;

fn rss_mb() -> f64 {
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output();
    out.ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().ok()).map_or(0.0, |kb| kb / 1024.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: vtbench dec|enc|aac ... (see the source header)");
        std::process::exit(2);
    }
    let mut reg = Registry::new();
    fffmpeg_videotoolbox::register(&mut reg);
    match args[1].as_str() {
        "dec" => {
            let (nal, id) = if args[2] == "hevc" { (Nal::Hevc, CodecId::Hevc) } else { (Nal::H264, CodecId::H264) };
            let es = std::fs::read(&args[3]).expect("read stream");
            let loops: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            let mut opts = Options::new();
            if let Some(f) = args.get(5) {
                opts.set("output_format", f.as_str());
            }
            let aus = common::split_access_units(&es, nal);
            let packets: Vec<Packet> = aus
                .into_iter()
                .enumerate()
                .map(|(i, d)| {
                    let mut p = Packet::new(0, d);
                    p.pts = Some(i as i64);
                    p.time_base = Rational::new(1, 25);
                    p
                })
                .collect();
            let params = CodecParameters::new(id);
            let mut total = 0usize;
            let t0 = Instant::now();
            for l in 0..loops {
                // A fresh decoder per loop also exercises session setup / teardown.
                let mut dec = reg.make_decoder(&params, &opts).expect("open decoder");
                let t1 = Instant::now();
                let mut n = 0usize;
                let mut checksum = 0u64;
                let mut take = |f: Frame| {
                    if let Frame::Video(v) = f {
                        checksum = checksum.wrapping_add(v.planes[0].data[v.planes[0].data.len() / 2] as u64);
                        n += 1;
                    }
                };
                for p in &packets {
                    dec.send_packet(p).expect("send");
                    while let Ok(f) = dec.receive_frame() {
                        take(f);
                    }
                }
                dec.flush().expect("flush");
                while let Ok(f) = dec.receive_frame() {
                    take(f);
                }
                total += n;
                println!(
                    "loop {l}: {n} frames, {:.1} fps, rss {:.1} MB (checksum {checksum})",
                    n as f64 / t1.elapsed().as_secs_f64(),
                    rss_mb()
                );
            }
            println!("decode total: {total} frames, {:.1} fps", total as f64 / t0.elapsed().as_secs_f64());
        }
        "enc" => {
            let name = &args[2];
            let (w, h): (usize, usize) = (args[3].parse().unwrap(), args[4].parse().unwrap());
            let frames: usize = args[6].parse().unwrap();
            let desc = reg.encoder_by_name(name).expect("encoder");
            let fmt = PixelFormat::Yuv420p;
            let src = common::read_raw_frames(std::path::Path::new(&args[5]), fmt, w, h, Rational::new(1, 30));
            assert!(!src.is_empty(), "no frames in the raw file");
            let mut p = CodecParameters::video(desc.id, w, h, fmt);
            p.frame_rate = Rational::new(30, 1);
            let mut cfg = EncoderConfig::new(p, Rational::new(1, 30));
            let mut loops = 1usize;
            for kv in &args[7..] {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "b" => cfg.params.bit_rate = fffmpeg_core::options::parse_size(v).unwrap(),
                        "loops" => loops = v.parse().unwrap(),
                        "global_header" => cfg.global_header = v == "1",
                        _ => cfg.options.set(k, v),
                    }
                }
            }
            let t0 = Instant::now();
            let mut total = 0usize;
            for l in 0..loops {
                let mut enc = (desc.encoder.unwrap())(&cfg).expect("open encoder");
                let t1 = Instant::now();
                let (mut n, mut bytes) = (0usize, 0usize);
                for i in 0..frames {
                    let mut f = src[i % src.len()].clone();
                    f.pts = Some(i as i64);
                    enc.send_frame(&Frame::Video(f)).expect("send");
                    while let Ok(pk) = enc.receive_packet() {
                        n += 1;
                        bytes += pk.data.len();
                    }
                }
                enc.flush().expect("flush");
                while let Ok(pk) = enc.receive_packet() {
                    n += 1;
                    bytes += pk.data.len();
                }
                total += n;
                let secs = t1.elapsed().as_secs_f64();
                println!(
                    "loop {l}: {n} packets, {:.1} fps, {:.0} kb/s, rss {:.1} MB",
                    n as f64 / secs,
                    bytes as f64 * 8.0 / (frames as f64 / 30.0) / 1000.0,
                    rss_mb()
                );
            }
            println!("encode total: {total} frames, {:.1} fps", total as f64 / t0.elapsed().as_secs_f64());
        }
        "aac" => {
            let seconds: f64 = args[2].parse().unwrap();
            let loops: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
            let signal = common::sweep_noise(48000, 2, seconds.min(30.0));
            let frames = common::audio_frames(&signal, 48000, 1024);
            let reps = (seconds / 30.0).ceil().max(1.0) as usize;
            let enc_desc = reg.encoder_by_name("aac_at").unwrap();
            let dec_desc = reg.decoder_by_name("aac_at").unwrap();
            for l in 0..loops {
                let cfg = EncoderConfig::new(
                    CodecParameters::audio(CodecId::Aac, 48000, 2, SampleFormat::F32),
                    Rational::new(1, 48000),
                );
                let mut enc = (enc_desc.encoder.unwrap())(&cfg).unwrap();
                let t1 = Instant::now();
                let mut packets = Vec::new();
                let mut pts = 0i64;
                for _ in 0..reps {
                    for f in &frames {
                        let mut f = f.clone();
                        f.set_pts(Some(pts));
                        pts += 1024;
                        enc.send_frame(&f).unwrap();
                        while let Ok(p) = enc.receive_packet() {
                            packets.push(p);
                        }
                    }
                }
                enc.flush().unwrap();
                while let Ok(p) = enc.receive_packet() {
                    packets.push(p);
                }
                let enc_secs = t1.elapsed().as_secs_f64();
                let audio_secs = pts as f64 / 48000.0;
                let mut dec = (dec_desc.decoder.unwrap())(enc.params(), &Options::new()).unwrap();
                let t2 = Instant::now();
                let mut samples = 0usize;
                for p in &packets {
                    dec.send_packet(p).unwrap();
                    while let Ok(Frame::Audio(a)) = dec.receive_frame() {
                        samples += a.samples();
                    }
                }
                dec.flush().unwrap();
                while let Ok(Frame::Audio(a)) = dec.receive_frame() {
                    samples += a.samples();
                }
                println!(
                    "loop {l}: encode {:.0}x realtime, decode {:.0}x realtime ({samples} samples), rss {:.1} MB",
                    audio_secs / enc_secs,
                    audio_secs / t2.elapsed().as_secs_f64(),
                    rss_mb()
                );
            }
        }
        other => {
            eprintln!("unknown mode '{other}'");
            std::process::exit(2);
        }
    }
}
