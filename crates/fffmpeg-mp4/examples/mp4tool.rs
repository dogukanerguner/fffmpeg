//! Small debugging tool for the MP4 crate.
//!
//! ```text
//! mp4tool info  <file>                 streams, metadata, chapters
//! mp4tool dump  <file>                 one line per packet: stream|pts|dts|duration|size|pos|flags|adler32
//! mp4tool remux <in> <out> [movflags] [frag_duration_us]
//! ```
use fffmpeg_core::{Demuxer, Error, Input, Options, Output};
use fffmpeg_mp4::{remux, Mp4Demuxer};
use std::io::Write;

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in d.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(e) = run(&args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> fffmpeg_core::Result<()> {
    let usage = || Error::arg("usage: mp4tool info|dump <file> | remux <in> <out> [movflags] [frag_duration]");
    let cmd = args.get(1).ok_or_else(usage)?;
    let file = args.get(2).ok_or_else(usage)?;
    match cmd.as_str() {
        "info" | "dump" => {
            let input =
                if file == "-" { Input::from_reader(Box::new(std::io::stdin()), "pipe:0") } else { Input::open(file)? };
            let mut d = Mp4Demuxer::new(input, &Options::new())?;
            let out = std::io::stdout();
            let mut out = std::io::BufWriter::new(out.lock());
            if cmd == "info" {
                for s in d.streams() {
                    let p = &s.params;
                    let _ = writeln!(
                        out,
                        "stream {} id={} {} {} tb={} start={:?} dur={:?} frames={:?} {}x{} fps={} sar={} rate={} ch={} bits={} br={} pad={} extradata={} {:?} meta={:?} color={:?}",
                        s.index, s.id, p.media_type.name(), p.codec_id, s.time_base, s.start_time, s.duration, s.nb_frames,
                        p.width, p.height, p.frame_rate, p.sar, p.sample_rate, p.channels, p.bits_per_sample, p.bit_rate,
                        p.initial_padding, p.extradata.len(), s.disposition, s.metadata.0, p.color
                    );
                }
                let _ = writeln!(out, "duration_us={:?}", d.duration());
                let _ = writeln!(out, "metadata={:?}", d.metadata().0);
                for c in d.chapters() {
                    let _ = writeln!(out, "chapter {}..{} {:?}", c.start_us, c.end_us, c.title);
                }
                return Ok(());
            }
            loop {
                match d.read_packet() {
                    Ok(p) => {
                        let _ = writeln!(
                            out,
                            "{}|{}|{}|{}|{}|{}|{}|{:08x}",
                            p.stream_index,
                            p.pts.unwrap_or(i64::MIN),
                            p.dts.unwrap_or(i64::MIN),
                            p.duration,
                            p.data.len(),
                            p.pos.map_or(-1, |v| v as i64),
                            if p.key { "K" } else { "_" },
                            adler32(&p.data)
                        );
                    }
                    Err(Error::Eof) => break,
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }
        "remux" => {
            let dst = args.get(3).ok_or_else(usage)?;
            let mut opts = Options::new();
            if let Some(f) = args.get(4) {
                if !f.is_empty() {
                    opts.set("movflags", f.as_str());
                }
            }
            if let Some(f) = args.get(5) {
                opts.set("frag_duration", f.as_str());
            }
            let output = if dst == "-" {
                Output::from_writer(Box::new(std::io::stdout()), "pipe:1")
            } else {
                Output::create(dst)?
            };
            let stats = remux(Input::open(file)?, output, &opts)?;
            eprintln!("copied {} packets, {} bytes, streams {:?}", stats.packets, stats.bytes, stats.streams);
            Ok(())
        }
        _ => Err(usage()),
    }
}
