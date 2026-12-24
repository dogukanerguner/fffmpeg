//! Decode a raw AC-3 / E-AC-3 elementary stream to interleaved 32-bit float PCM.
//!
//! `ac3dec <in.ac3> <out.f32> [--no-dither] [--ffmpeg-quirks] [--stats]`
use fffmpeg_ac3::decoder::Ac3Decoder;
use fffmpeg_ac3::header::{parse_header_bytes, STREAM_DEPENDENT};
use fffmpeg_core::{AudioData, Options};
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: ac3dec <in> <out.f32> [--no-dither] [--ffmpeg-quirks] [--stats]");
        std::process::exit(2);
    }
    let data = std::fs::read(&args[1]).expect("read input");
    let mut opts = Options::new();
    if args.iter().any(|a| a == "--no-dither") {
        opts.set("dither", "0");
    }
    if args.iter().any(|a| a == "--ffmpeg-quirks") {
        opts.set("ffmpeg_quirks", "1");
    }
    let mut dec = Ac3Decoder::new(&opts);
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[2]).expect("create output"));
    // split into access units: an independent frame plus its dependent frames
    let mut units: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0;
    while pos + 8 <= data.len() {
        match parse_header_bytes(&data[pos..]) {
            Ok(h) => {
                let end = (pos + h.frame_size).min(data.len());
                let extends = h.eac3 && (h.strmtyp == STREAM_DEPENDENT || h.substreamid != 0);
                match units.last_mut() {
                    Some(u) if extends => u.1 = end,
                    _ => units.push((pos, end)),
                }
                pos = end;
            }
            Err(_) => pos += 1,
        }
    }
    let (mut errors, mut samples, mut channels, mut rate) = (0, 0usize, 0, 0);
    let start = std::time::Instant::now();
    for (i, &(a, b)) in units.iter().enumerate() {
        let d = dec.decode_packet(&data[a..b], i as u64);
        if let Some(e) = d.error {
            errors += 1;
            if errors <= 5 {
                eprintln!("unit {i}: {e}");
            }
        }
        for (block, r) in d.blocks {
            let AudioData::F32(planes) = block else { unreachable!() };
            channels = planes.len();
            rate = r;
            let n = planes[0].len();
            samples += n;
            let mut bytes = Vec::with_capacity(n * channels * 4);
            for s in 0..n {
                for p in &planes {
                    bytes.extend_from_slice(&p[s].to_le_bytes());
                }
            }
            out.write_all(&bytes).expect("write");
        }
    }
    eprintln!(
        "{} units, {samples} samples, {channels} channels, {rate} Hz, {errors} errors, {:.1} ms",
        units.len(),
        start.elapsed().as_secs_f64() * 1e3
    );
    if args.iter().any(|a| a == "--stats") {
        let (a, b) = dec.stats();
        eprintln!("independent: {a:?}");
        if b.frames > 0 {
            eprintln!("dependent: {b:?}");
        }
    }
}
