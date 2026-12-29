//! Time the coding of raw 4:2:0 pictures.
//!
//! `cargo run --release -p fffmpeg-mpeg12 --example mpeg12_encode -- in.yuv WxH out.m2v [option=value ...]`
//! (`codec=mpeg1video`, `rate=30000/1001`, `b=4M`, `loops=3` for the pictures again, and the options of the encoder)
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{CodecId, CodecParameters, Encoder, EncoderConfig, Frame, PixelFormat, Rational, VideoFrame};
use fffmpeg_mpeg12::Mpeg12Encoder;
use std::io::{Read, Write};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, size, output, options @ ..] = &args[..] else {
        panic!("usage: mpeg12_encode in.yuv WxH out.m2v [option=value ...]");
    };
    let (w, h) = size.split_once('x').expect("WxH");
    let (w, h): (usize, usize) = (w.parse().expect("width"), h.parse().expect("height"));
    let mut params = CodecParameters::video(CodecId::Mpeg2Video, w, h, PixelFormat::Yuv420p);
    params.frame_rate = Rational::new(25, 1);
    let mut cfg = EncoderConfig::new(params, Rational::new(1, 25));
    let mut loops = 1;
    for o in options {
        let (key, value) = o.split_once('=').expect("option=value");
        match key {
            "codec" if value == "mpeg1video" => cfg.params.codec_id = CodecId::Mpeg1Video,
            "codec" => {}
            "loops" => loops = value.parse().expect("a number"),
            "rate" => {
                let r = Rational::parse(value).expect("a rate");
                cfg.params.frame_rate = r;
                cfg.time_base = Rational::new(r.den, r.num);
            }
            "b" => cfg.params.bit_rate = parse_size(value).expect("a bit rate") as u64,
            _ => cfg.options.set(key, value),
        }
    }
    let mut e = Mpeg12Encoder::new(&cfg).expect("encoder");
    let open = || std::io::BufReader::new(std::fs::File::open(input).expect("readable input"));
    let mut file = open();
    let mut out = std::io::BufWriter::new(std::fs::File::create(output).expect("writable output"));
    let (mut frames, mut bytes, mut time) = (0i64, 0, 0.0);
    loop {
        let mut f = VideoFrame::new(PixelFormat::Yuv420p, w, h);
        let mut more = f.planes.iter_mut().all(|p| file.read_exact(&mut p.data).is_ok());
        if !more && loops > 1 {
            loops -= 1;
            file = open();
            more = f.planes.iter_mut().all(|p| file.read_exact(&mut p.data).is_ok());
        }
        f.pts = Some(frames);
        f.time_base = cfg.time_base;
        let start = Instant::now();
        if more {
            frames += 1;
            e.send_frame(&Frame::Video(f)).expect("coded");
        } else {
            e.flush().expect("flushed");
        }
        time += start.elapsed().as_secs_f64();
        while let Ok(p) = e.receive_packet() {
            bytes += p.data.len();
            out.write_all(&p.data).expect("written");
        }
        if !more {
            break;
        }
    }
    println!("{frames} pictures, {bytes} bytes, {:.1} per second", frames as f64 / time);
}
