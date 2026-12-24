//! Remux `input` to `output` through this crate's (de)muxers.
//! usage: tsremux [--mp4form] [--zero] [-f fmt] [-o key=value]... input output
use fffmpeg_core::h26x;
use fffmpeg_core::{CodecId, Input, Options, Output, ProbeData, Registry};

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut opts = Options::new();
    let mut fmt = None;
    let mut mp4form = false;
    let mut zero = false;
    let mut pos = Vec::new();
    while !args.is_empty() {
        let a = args.remove(0);
        match a.as_str() {
            "--mp4form" => mp4form = true,
            "--zero" => zero = true,
            "-f" => fmt = Some(args.remove(0)),
            "-o" => {
                let kv = args.remove(0);
                let (k, v) = kv.split_once('=').unwrap();
                opts.set(k, v);
            }
            _ => pos.push(a),
        }
    }
    let (inp, outp) = (&pos[0], &pos[1]);
    let mut reg = Registry::new();
    fffmpeg_mpegts::register(&mut reg);
    let t0 = std::time::Instant::now();
    let mut input = Input::open(inp).unwrap();
    let head = input.peek(65536).unwrap().to_vec();
    let (desc, _) = reg.probe(&ProbeData { buf: &head, filename: inp }).expect("format not recognised");
    let input = if desc.no_file { Input::null(inp) } else { input };
    let mut d = (desc.demuxer.unwrap())(input, &Options::new()).unwrap();
    let mdesc = match &fmt {
        Some(f) => reg.muxer_by_name(f).expect("no such muxer"),
        None => reg.muxer_for_filename(outp).expect("no muxer for file name"),
    };
    let out = if mdesc.no_file { Output::null(outp) } else { Output::create(outp).unwrap() };
    let mut m = (mdesc.muxer.unwrap())(out, &opts).unwrap();
    let mut streams = d.streams().to_vec();
    let mut conv = vec![false; streams.len()];
    if mp4form {
        for (i, s) in streams.iter_mut().enumerate() {
            if s.params.codec_id == CodecId::H264 {
                let cfg = h26x::AvcConfig::from_annexb(&s.params.extradata).expect("no SPS/PPS");
                s.params.extradata = cfg.to_avcc();
                conv[i] = true;
            }
        }
    }
    m.write_header(&streams, d.metadata()).unwrap();
    let mut shift: Option<i64> = None;
    let mut n = 0u64;
    loop {
        match d.read_packet() {
            Ok(mut p) => {
                if conv[p.stream_index] {
                    // Strip AUD / SPS / PPS like an MP4 muxer would and length-prefix the rest.
                    let mut out = Vec::with_capacity(p.data.len());
                    for nal in h26x::annexb_nals(&p.data) {
                        if matches!(nal[0] & 0x1F, 7 | 8 | 9) {
                            continue;
                        }
                        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                        out.extend_from_slice(nal);
                    }
                    p.data = out;
                }
                if zero {
                    let s = *shift.get_or_insert(p.dts_or_pts().unwrap_or(0));
                    p.pts = p.pts.map(|t| t - s);
                    p.dts = p.dts.map(|t| t - s);
                }
                m.write_packet(&p).unwrap();
                n += 1;
            }
            Err(e) if e.is_eof() => break,
            Err(e) => panic!("{e}"),
        }
    }
    m.write_trailer().unwrap();
    drop(m);
    let dt = t0.elapsed().as_secs_f64();
    let size = std::fs::metadata(inp).map(|m| m.len()).unwrap_or(0);
    eprintln!("{n} packets in {:.3} s ({:.1} MB/s)", dt, size as f64 / 1e6 / dt);
}
