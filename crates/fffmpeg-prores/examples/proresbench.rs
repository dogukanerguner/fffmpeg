//! `proresbench dec frames tag [out.yuv]`: decode frames that stand one behind the other (as
//! `-c copy -f rawvideo` writes them) and print the time per frame.
//! `proresbench enc raw-video width height pix_fmt prores_ks|prores|prores_aw output|- [option=value...]`:
//! encode, into such a file.
//! `RUNS` repeats it, `THREADS` limits the threads (default 1).
use fffmpeg_core::{
    fourcc, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Frame, Options, Packet, PixelFormat, Rational,
    VideoFrame,
};
use fffmpeg_prores::{Kind, ProResDecoder, ProResEncoder};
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
    if args[0] == "enc" {
        return encode(&args[2..], &data);
    }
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

fn encode(args: &[String], data: &[u8]) {
    let (w, h) = (args[0].parse().expect("width"), args[1].parse().expect("height"));
    let format = PixelFormat::from_name(&args[2]).expect("pixel format");
    let kind = match args[3].as_str() {
        "prores_ks" => Kind::Ks,
        "prores" => Kind::Prores,
        _ => Kind::Aw,
    };
    let frames: Vec<VideoFrame> = data
        .chunks_exact(format.image_size(w, h))
        .map(|d| VideoFrame::from_packed_bytes(format, w, h, d).expect("frame"))
        .collect();
    let mut cfg = EncoderConfig::new(CodecParameters::video(CodecId::ProRes, w, h, format), Rational::new(1, 25));
    cfg.threads = number("THREADS");
    for o in &args[5..] {
        let (k, v) = o.split_once('=').expect("option=value");
        cfg.options.set(k, v);
    }
    let mut out = Vec::new();
    let ms = best(|| {
        out.clear();
        let mut e = ProResEncoder::new(kind, &cfg).expect("encoder");
        for f in &frames {
            e.send_frame(&Frame::Video(f.clone())).expect("encode");
            while let Ok(p) = e.receive_packet() {
                out.extend_from_slice(&p.data);
            }
        }
        e.flush().expect("flush");
        while let Ok(p) = e.receive_packet() {
            out.extend_from_slice(&p.data);
        }
    });
    if args[4] != "-" {
        std::fs::write(&args[4], &out).expect("output");
    }
    println!("{} frames, {} bytes, {:.3} ms per frame", frames.len(), out.len(), ms / frames.len() as f64);
}
