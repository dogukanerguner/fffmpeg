//! Decode a Vorbis stream in an Ogg file on one thread and report the speed.
//!
//! `cargo run --release -p fffmpeg-vorbis --example vorbis_bench -- input.ogg [loops]`
use fffmpeg_core::{CodecId, Error, Input, Options};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("usage: vorbis_bench <input.ogg> [loops]");
    let loops: usize = std::env::args().nth(2).and_then(|v| v.parse().ok()).unwrap_or(1);
    let input = Input::open(&path).expect("open input");
    let mut demux = fffmpeg_audio::ogg::open(input, &Options::new()).expect("open ogg");
    let stream =
        demux.streams().iter().find(|s| s.params.codec_id == CodecId::Vorbis).expect("no Vorbis stream").clone();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet() {
            Ok(p) if p.stream_index == stream.index => packets.push(p.data),
            Ok(_) => {}
            Err(Error::Eof) => break,
            Err(e) => panic!("demux: {e}"),
        }
    }
    // Xiph lacing: a count, the sizes of all headers but the last, the headers.
    let x = &stream.params.extradata;
    let mut at = 1;
    let mut size = || {
        let mut n = 0;
        loop {
            let b = x[at] as usize;
            at += 1;
            n += b;
            if b < 255 {
                return n;
            }
        }
    };
    let (ident, comment) = (size(), size());
    let headers = &x[at..];
    let setup = fffmpeg_vorbis::Setup::read(&headers[..ident], &headers[ident + comment..]).expect("headers");
    let mut dec = fffmpeg_vorbis::VorbisDecoder::new(Arc::new(setup));
    let mut best = f64::MAX;
    let mut samples = 0;
    for _ in 0..loops {
        dec.reset();
        samples = 0;
        let t = Instant::now();
        for p in &packets {
            samples += dec.decode(p).map_or(0, |planes| planes[0].len());
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{samples} samples in {:.1} ms", best * 1e3);
}
