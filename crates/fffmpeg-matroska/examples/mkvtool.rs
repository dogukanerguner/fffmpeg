//! Small inspection / remux tool for the Matroska crate.
//!
//! ```text
//! mkvtool info    <file>                 streams, metadata, chapters
//! mkvtool packets <file>                 one line per packet: stream|pts|dts|duration|size|flags|crc32
//! mkvtool remux   <in> <out> [key=value ...]   stream copy (webm when <out> ends in .webm)
//! mkvtool seek    <file> <microseconds>  first packet of every stream after seeking
//! mkvtool bench   <file>                 demux speed
//! ```
use fffmpeg_core::{Demuxer, Input, Options, Output};
use fffmpeg_matroska::MatroskaDemuxer;

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (!(crc & 1)).wrapping_add(1));
        }
    }
    !crc
}

fn opt(v: Option<i64>) -> String {
    v.map_or_else(|| "N/A".to_string(), |x| x.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: mkvtool info|packets|remux|seek|bench <file> ...");
        std::process::exit(2);
    }
    if let Err(e) = run(&args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> fffmpeg_core::Result<()> {
    match args[1].as_str() {
        "info" => {
            let d = MatroskaDemuxer::open(Input::open(&args[2])?, &Options::new())?;
            println!("doctype={} duration_us={:?}", d.doc_type(), d.duration());
            for (k, v) in d.metadata().iter() {
                println!("tag {k}={v}");
            }
            for s in d.streams() {
                let p = &s.params;
                println!(
                    "stream {} id={} {} {} tb={} {}x{} sar={} fps={} rate={} ch={} bits={} pad={} extradata={} default={} forced={} dur={:?}",
                    s.index, s.id, p.media_type.name(), p.codec_id, s.time_base, p.width, p.height, p.sar,
                    p.frame_rate, p.sample_rate, p.channels, p.bits_per_sample, p.initial_padding,
                    p.extradata.len(), s.disposition.default, s.disposition.forced, s.duration
                );
                for (k, v) in s.metadata.iter() {
                    println!("  tag {k}={v}");
                }
            }
            for c in d.chapters() {
                println!("chapter {}..{} {}", c.start_us, c.end_us, c.title);
            }
        }
        "packets" => {
            let mut d = MatroskaDemuxer::open(Input::open(&args[2])?, &Options::new())?;
            let out = std::io::stdout();
            let mut out = std::io::BufWriter::new(out.lock());
            use std::io::Write;
            loop {
                match d.read_packet() {
                    Ok(p) => {
                        let _ = writeln!(
                            out,
                            "{}|{}|{}|{}|{}|{}|{:08x}",
                            p.stream_index,
                            opt(p.pts),
                            opt(p.dts),
                            p.duration,
                            p.data.len(),
                            if p.key { "K" } else { "_" },
                            crc32(&p.data)
                        );
                    }
                    Err(e) if e.is_eof() => break,
                    Err(e) => return Err(e),
                }
            }
        }
        "remux" => {
            let mut o = Options::new();
            for kv in &args[4.min(args.len())..] {
                if let Some((k, v)) = kv.split_once('=') {
                    o.set(k, v);
                }
            }
            let webm = args[3].ends_with(".webm");
            let st = fffmpeg_matroska::remux(Input::open(&args[2])?, Output::create(&args[3])?, webm, &o)?;
            eprintln!("{st:?}");
        }
        "seek" => {
            let mut d = MatroskaDemuxer::open(Input::open(&args[2])?, &Options::new())?;
            let ts: i64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
            d.seek(ts)?;
            let n = d.streams().len();
            let mut seen = vec![false; n];
            while seen.iter().any(|s| !s) {
                match d.read_packet() {
                    Ok(p) => {
                        if !seen[p.stream_index] {
                            seen[p.stream_index] = true;
                            println!(
                                "{}|{}|{}|{}",
                                p.stream_index,
                                opt(p.pts.or(p.dts)),
                                p.data.len(),
                                if p.key { "K" } else { "_" }
                            );
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        "bench" => {
            let t = std::time::Instant::now();
            let mut d = MatroskaDemuxer::open(Input::open(&args[2])?, &Options::new())?;
            let (mut n, mut bytes) = (0u64, 0u64);
            while let Ok(p) = d.read_packet() {
                n += 1;
                bytes += p.data.len() as u64;
            }
            let s = t.elapsed().as_secs_f64();
            println!("{n} packets, {bytes} bytes in {:.3} ms ({:.0} MB/s)", s * 1e3, bytes as f64 / 1e6 / s);
        }
        _ => eprintln!("unknown command"),
    }
    Ok(())
}
