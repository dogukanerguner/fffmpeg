//! Decode an H.264 file (MP4 or Annex B elementary stream) and report the speed
//! (one thread unless `--threads N` is given; 0 = one per CPU). With `--out FILE` the decoded frames are also written as raw yuv420p.
//!
//! `cargo run --release -p fffmpeg-h264 --example decode_bench -- input.mp4 [--out out.yuv|-] [--loops N] [--threads N] [--stream] [--scalar]`
//!
//! By default all packets are read before the clock starts, so that only decoding is
//! timed. With `--stream` they are read while decoding, as a player or transcoder would
//! (one loop only): the memory use then is that of the decoder, not of the whole file.
use fffmpeg_core::{CodecId, Decoder, Demuxer, Error, Frame, Input, Options, Packet};
use std::io::Write;
use std::time::Instant;

fn open(path: &str) -> Box<dyn Demuxer> {
    let input = Input::open(path).expect("open input");
    if path.ends_with(".h264") || path.ends_with(".264") {
        fffmpeg_formats::es::open_h264(input, &Options::new()).expect("open h264 stream")
    } else {
        Box::new(fffmpeg_mp4::Mp4Demuxer::new(input, &Options::new()).expect("open mp4"))
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path = None;
    let mut out_path = None;
    let mut loops = 1;
    let mut threads = 1;
    let mut stream_mode = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = args.get(i).cloned();
            }
            "--scalar" => fffmpeg_h264::dsp::install_default(fffmpeg_h264::dsp::Dsp::scalar()),
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(1);
            }
            "--stream" => stream_mode = true,
            "--loops" => {
                i += 1;
                loops = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(1);
            }
            a => path = Some(a.to_string()),
        }
        i += 1;
    }
    let path = path.expect("usage: decode_bench <input> [--out raw.yuv] [--loops N] [--threads N]");

    let mut demux = open(&path);
    let stream = demux.streams().iter().find(|s| s.params.codec_id == CodecId::H264).expect("no H.264 stream").clone();
    let index = stream.index;
    let mut next_packet = move || loop {
        match demux.read_packet() {
            Ok(p) if p.stream_index == index => return Some(p),
            Ok(_) => {}
            Err(Error::Eof) => return None,
            Err(e) => panic!("demux: {e}"),
        }
    };
    let mut packets: Vec<Packet> = Vec::new();
    if stream_mode {
        loops = 1;
    } else {
        while let Some(p) = next_packet() {
            packets.push(p);
        }
    }
    // `--out -` writes the frames to stdout (the statistics always go to stderr then).
    let to_stdout = out_path.as_deref() == Some("-");
    let mut out: Option<Box<dyn Write>> = out_path.map(|p| -> Box<dyn Write> {
        if p == "-" {
            Box::new(std::io::BufWriter::new(std::io::stdout().lock()))
        } else {
            Box::new(std::io::BufWriter::new(std::fs::File::create(p).expect("create output")))
        }
    });

    for _ in 0..loops {
        let start = Instant::now();
        let mut dec = fffmpeg_h264::H264Decoder::with_threads(&stream.params, threads).expect("create decoder");
        let mut frames = 0usize;
        let mut errors = 0usize;
        let mut drain = |dec: &mut fffmpeg_h264::H264Decoder, frames: &mut usize| loop {
            match dec.receive_frame() {
                Ok(Frame::Video(f)) => {
                    *frames += 1;
                    if let Some(o) = out.as_mut() {
                        o.write_all(&f.to_packed_bytes()).expect("write");
                    }
                }
                Ok(_) => {}
                Err(_) => break,
            }
        };
        let mut sent = 0usize;
        let mut preloaded = packets.iter();
        loop {
            let streamed;
            let p = if stream_mode {
                match next_packet() {
                    Some(p) => {
                        streamed = p;
                        &streamed
                    }
                    None => break,
                }
            } else {
                match preloaded.next() {
                    Some(p) => p,
                    None => break,
                }
            };
            sent += 1;
            if let Err(e) = dec.send_packet(p) {
                errors += 1;
                if errors <= 5 {
                    eprintln!("decode error: {e}");
                }
            }
            drain(&mut dec, &mut frames);
        }
        dec.flush().expect("flush");
        drain(&mut dec, &mut frames);
        let secs = start.elapsed().as_secs_f64();
        let line = format!(
            "{frames} frames from {sent} packets in {secs:.3} s = {:.1} fps ({errors} errors)",
            frames as f64 / secs
        );
        if to_stdout {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
    }
}
