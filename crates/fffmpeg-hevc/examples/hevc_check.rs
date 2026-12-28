//! Decode H.265 streams and compare every picture with the hash the stream carries for it
//! (SEI message "decoded picture hash"), as the conformance streams do.
//!
//! `cargo run --release -p fffmpeg-hevc --example hevc_check -- FILE... [--out out.yuv]`
use fffmpeg_core::{CodecId, CodecParameters, Decoder, Error, Frame, Packet, PixelFormat};
use fffmpeg_hevc::HevcDecoder;
use std::io::Write;

/// Cut a stream into packets of one picture each.
fn pictures(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new()];
    let mut coded = false;
    for nal in fffmpeg_core::h26x::annexb_nals(data) {
        let kind = nal[0] >> 1 & 63;
        let begins = if kind < 32 { nal.get(2).is_some_and(|b| b & 0x80 != 0) } else { matches!(kind, 32..=35 | 39) };
        if begins && coded {
            out.push(Vec::new());
            coded = false;
        }
        coded |= kind < 32;
        if let Some(p) = out.last_mut() {
            p.extend_from_slice(&[0, 0, 0, 1]);
            p.extend_from_slice(nal);
        }
    }
    out
}

fn main() {
    let mut files: Vec<String> = std::env::args().skip(1).collect();
    let mut out = None;
    if let Some(i) = files.iter().position(|a| a == "--out") {
        files.remove(i);
        out = Some(std::io::BufWriter::new(std::fs::File::create(files.remove(i)).expect("output file")));
    }
    let mut good = 0;
    for f in &files {
        let data = std::fs::read(f).expect("read");
        let start = std::time::Instant::now();
        let mut dec =
            HevcDecoder::new(&CodecParameters::video(CodecId::Hevc, 0, 0, PixelFormat::Yuv420p)).expect("decoder");
        dec.set_threads(std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
        dec.check_hashes(fffmpeg_formats::hash::md5);
        let mut md5 = fffmpeg_formats::hash::Md5::new();
        let (mut frames, mut errors) = (0, Vec::new());
        let mut drain = |dec: &mut HevcDecoder, frames: &mut usize| loop {
            match dec.receive_frame() {
                Ok(Frame::Video(v)) => {
                    *frames += 1;
                    for p in &v.planes {
                        md5.update(&p.data);
                        if let Some(o) = &mut out {
                            o.write_all(&p.data).expect("write");
                        }
                    }
                }
                Err(Error::Again | Error::Eof) => break,
                other => panic!("{other:?}"),
            }
        };
        for data in pictures(&data) {
            if let Err(e) = dec.send_packet(&Packet { data, ..Default::default() }) {
                errors.push(e.to_string());
            }
            drain(&mut dec, &mut frames);
        }
        if let Err(e) = dec.flush() {
            errors.push(e.to_string());
        }
        drain(&mut dec, &mut frames);
        let sum: String = md5.finish().iter().map(|b| format!("{b:02x}")).collect();
        let (ok, bad) = dec.checked();
        let name = std::path::Path::new(f).file_stem().unwrap_or_default().to_string_lossy();
        let pass = bad == 0 && errors.is_empty() && frames > 0;
        good += pass as usize;
        println!(
            "{} {name} frames={frames} hash_ok={ok} hash_bad={bad} md5={sum} {:.2}s {}",
            if pass { "ok  " } else { "FAIL" },
            start.elapsed().as_secs_f64(),
            errors.iter().take(3).cloned().collect::<Vec<_>>().join("; ")
        );
    }
    println!("{good} of {} streams", files.len());
}
