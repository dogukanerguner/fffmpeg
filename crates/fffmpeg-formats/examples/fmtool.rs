//! Developer tool: dump packets (`probe`), stream-copy (`remux`) or test seeking (`seek`).
//!
//! ```text
//! fmtool probe <file> [-f fmt] [-o key=value]...
//! fmtool remux <in> <out> [-if fmt] [-of fmt] [-io key=value]... [-oo key=value]...
//! fmtool seek  <file> <microseconds> [-f fmt]
//! ```
use fffmpeg_core::{Error, Options, Result};
use fffmpeg_formats::{hash, util};

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = Vec::new();
    let (mut in_fmt, mut out_fmt) = (None, None);
    let (mut in_opts, mut out_opts) = (Options::new(), Options::new());
    let mut i = 0;
    while i < args.len() {
        let next = args.get(i + 1).cloned().unwrap_or_default();
        let kv = |o: &mut Options| {
            if let Some((k, v)) = next.split_once('=') {
                o.set(k, v);
            }
        };
        match args[i].as_str() {
            "-f" | "-if" => in_fmt = Some(next.clone()),
            "-of" => out_fmt = Some(next.clone()),
            "-o" | "-io" => kv(&mut in_opts),
            "-oo" => kv(&mut out_opts),
            _ => {
                pos.push(args[i].clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let reg = util::registry();
    match pos.first().map(String::as_str) {
        Some("probe") | Some("seek") if pos.len() >= 2 => {
            let mut d = util::open_demuxer(&reg, &pos[1], in_fmt.as_deref(), &in_opts)?;
            for s in d.streams() {
                let p = &s.params;
                println!(
                    "stream|{}|{}|{}x{}|{}|{}|{}|tb={}/{}|fr={}/{}|extra={}:{}|dur={:?}|frames={:?}|bps={}|ba={}",
                    s.index,
                    p.codec_id.name(),
                    p.width,
                    p.height,
                    p.pix_fmt.map_or("-", |f| f.name()),
                    p.sample_rate,
                    p.channels,
                    s.time_base.num,
                    s.time_base.den,
                    p.frame_rate.num,
                    p.frame_rate.den,
                    p.extradata.len(),
                    hash::hex(&hash::md5(&p.extradata)),
                    s.duration,
                    s.nb_frames,
                    p.bits_per_sample,
                    p.block_align,
                );
                for (k, v) in s.metadata.iter() {
                    println!("stream_tag|{}|{k}={v}", s.index);
                }
            }
            for (k, v) in d.metadata().iter() {
                println!("tag|{k}={v}");
            }
            println!("duration|{:?}", d.duration());
            let mut limit = u64::MAX;
            if pos[0] == "seek" {
                let ts: i64 =
                    pos.get(2).and_then(|s| s.parse().ok()).ok_or_else(|| Error::arg("seek: bad timestamp"))?;
                d.seek(ts)?;
                limit = 6;
            }
            let mut n = 0;
            while n < limit {
                match d.read_packet() {
                    Ok(p) => {
                        let f = |t: Option<i64>| t.map_or("N/A".to_string(), |t| t.to_string());
                        println!(
                            "packet|{}|{}|{}|{}|{}|{}|{}",
                            p.stream_index,
                            f(p.pts),
                            f(p.dts),
                            p.duration,
                            if p.key { "K" } else { "_" },
                            p.data.len(),
                            hash::hex(&hash::md5(&p.data))
                        );
                        n += 1;
                    }
                    Err(Error::Eof) => break,
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }
        Some("remux") if pos.len() >= 3 => {
            let n = util::remux(&reg, &pos[1], in_fmt.as_deref(), &pos[2], out_fmt.as_deref(), &in_opts, &out_opts)?;
            eprintln!("{n} packets");
            Ok(())
        }
        _ => Err(Error::arg("usage: fmtool probe|remux|seek ... (see the source header)")),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
