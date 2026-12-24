//! Dump packets of a file (any format registered by this crate) in a form comparable to ffprobe.
use fffmpeg_core::{Input, Options, ProbeData, Registry};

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
    let path = &args[1];
    let mode = args.get(2).map(|s| s.as_str()).unwrap_or("packets");
    let mut reg = Registry::new();
    fffmpeg_mpegts::register(&mut reg);
    let mut input = Input::open(path).unwrap();
    let head = input.peek(65536).unwrap().to_vec();
    let (desc, _) = reg.probe(&ProbeData { buf: &head, filename: path }).expect("format not recognised");
    let input = if desc.no_file { Input::null(path) } else { input };
    let t0 = std::time::Instant::now();
    let mut d = (desc.demuxer.unwrap())(input, &Options::new()).unwrap();
    if mode == "streams" || mode == "all" {
        println!("format={} duration_us={:?} metadata={:?}", desc.name, d.duration(), d.metadata());
        for s in d.streams() {
            let p = &s.params;
            println!(
                "stream|index={}|id=0x{:x}|codec={}|w={}|h={}|fps={}|sar={}|rate={}|ch={}|extradata={}|start={:?}|dur={:?}|meta={:?}",
                s.index, s.id, p.codec_id, p.width, p.height, p.frame_rate, p.sar, p.sample_rate, p.channels,
                p.extradata.len(), s.start_time, s.duration, s.metadata.0
            );
        }
    }
    if let Some(ts) = args.get(3).and_then(|s| s.parse::<i64>().ok()) {
        d.seek(ts).unwrap();
    }
    let mut n = 0u64;
    let mut bytes = 0u64;
    loop {
        match d.read_packet() {
            Ok(p) => {
                n += 1;
                bytes += p.data.len() as u64;
                if mode == "packets" || mode == "all" {
                    let f = |t: Option<i64>| t.map_or("N/A".to_string(), |v| v.to_string());
                    println!(
                        "packet|stream_index={}|pts={}|dts={}|duration={}|size={}|pos={}|flags={}|data_hash=adler32:{:08x}",
                        p.stream_index, f(p.pts), f(p.dts), p.duration, p.data.len(),
                        p.pos.map_or("N/A".to_string(), |v| v.to_string()),
                        if p.key { "K__" } else { "___" }, adler32(&p.data)
                    );
                }
            }
            Err(e) if e.is_eof() => break,
            Err(e) => panic!("{e}"),
        }
    }
    if mode == "bench" {
        let dt = t0.elapsed().as_secs_f64();
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("{n} packets, {bytes} payload bytes, {:.3} s, {:.1} MB/s", dt, size as f64 / 1e6 / dt);
    }
}
