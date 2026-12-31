//! `proresbench dec frames tag [out.yuv]`: decode frames that stand one behind the other (as
//! `-c copy -f rawvideo` writes them) and print the time per frame. `RUNS` repeats it,
//! `THREADS` limits the threads (default 1).
use fffmpeg_core::{fourcc, CodecId, CodecParameters, Decoder, Frame, Options, Packet, PixelFormat};
use fffmpeg_prores::ProResDecoder;
use std::time::Instant;

fn number(k: &str) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(1)
}

/// The best time of `RUNS` in milliseconds.
fn best(mut run: impl FnMut()) -> f64 {
    let time = |_| {
        let t = Instant::now();
        run();
        t.elapsed().as_secs_f64() * 1000.0
    };
    (0..number("RUNS")).map(time).fold(f64::MAX, f64::min)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = std::fs::read(&args[1]).expect("input");
    assert_eq!(args[0], "dec");
    let mut packets = Vec::new();
    let mut at = 0;
    while at + 8 < data.len() {
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        packets.push(Packet::new(0, data[at..at + size].to_vec()));
        at += size;
    }
    let mut params = CodecParameters::video(CodecId::ProRes, 16, 16, PixelFormat::Yuv422p10le);
    params.codec_tag = fourcc(args[2].as_bytes().try_into().expect("tag"));
    let mut options = Options::new();
    options.set("threads", number("THREADS").to_string());
    let mut out = args.get(3).map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("output")));
    let ms = best(|| {
        let mut d = ProResDecoder::new(&params, &options).expect("decoder");
        for p in &packets {
            d.send_packet(p).expect("decode");
            while let Ok(Frame::Video(f)) = d.receive_frame() {
                if let Some(out) = &mut out {
                    use std::io::Write;
                    out.write_all(&f.to_packed_bytes()).expect("write");
                }
                fffmpeg_core::planepool::give(Frame::Video(f));
            }
        }
        out = None;
    });
    println!("{} frames, {} bytes, {:.3} ms per frame", packets.len(), data.len(), ms / packets.len() as f64);
}
