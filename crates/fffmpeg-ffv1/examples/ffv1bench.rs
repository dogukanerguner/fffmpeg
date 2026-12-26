//! `ffv1bench raw-video width height pix_fmt [option=value...]`: encode, decode, compare,
//! and print the size and the time per frame. `RUNS` repeats it, `THREADS` limits the
//! threads (default 1), `ONLY=enc` or `ONLY=dec` repeats one half.
use fffmpeg_core::{Decoder, Encoder, EncoderConfig, Error, Frame, Options, Packet, PixelFormat, Rational, VideoFrame};
use fffmpeg_ffv1::{Ffv1Decoder, Ffv1Encoder};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let env = |k: &str| std::env::var(k).ok();
    let number = |k: &str| env(k).and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
    let (w, h) = (args[1].parse().expect("width"), args[2].parse().expect("height"));
    let format = PixelFormat::from_name(&args[3]).expect("pixel format");
    let data = std::fs::read(&args[0]).expect("input");
    let frames: Vec<VideoFrame> = data
        .chunks_exact(format.image_size(w, h))
        .map(|d| VideoFrame::from_packed_bytes(format, w, h, d).expect("frame"))
        .collect();
    let mut params = fffmpeg_core::CodecParameters::new(fffmpeg_core::CodecId::Ffv1);
    (params.width, params.height, params.pix_fmt) = (w, h, Some(format));
    let mut cfg = EncoderConfig::new(params, Rational::new(1, 25));
    cfg.threads = number("THREADS");
    for o in &args[4..] {
        let (k, v) = o.split_once('=').expect("option=value");
        cfg.options.set(k, v);
    }
    let encode = || {
        let mut e = Ffv1Encoder::new(&cfg).expect("encoder");
        for f in &frames {
            e.send_frame(&Frame::Video(f.clone())).expect("encode");
        }
        e.flush().expect("flush");
        let packets: Vec<Packet> = std::iter::from_fn(|| e.receive_packet().ok()).collect();
        (e.params().clone(), packets)
    };
    let (params, packets) = encode();
    let mut options = Options::new();
    options.set("threads", cfg.threads.to_string());
    let decode = |check: bool| {
        let mut d = Ffv1Decoder::new(&params, &options).expect("decoder");
        let mut n = 0;
        let mut take = |d: &mut Ffv1Decoder| loop {
            match d.receive_frame() {
                Ok(Frame::Video(f)) => {
                    assert!(!check || f.planes == frames[n].planes, "frame {n} differs");
                    n += 1;
                }
                Ok(_) => unreachable!(),
                Err(Error::Again | Error::Eof) => break,
                Err(e) => panic!("{e}"),
            }
        };
        for p in &packets {
            d.send_packet(p).expect("decode");
            take(&mut d);
        }
        d.flush().expect("flush");
        take(&mut d);
        assert_eq!(n, frames.len());
    };
    decode(true);
    let only = env("ONLY").unwrap_or_default();
    let best = |run: &dyn Fn()| {
        (0..number("RUNS"))
            .map(|_| {
                let t = Instant::now();
                run();
                t.elapsed().as_secs_f64() * 1000.0 / frames.len() as f64
            })
            .fold(f64::MAX, f64::min)
    };
    let enc = if only == "dec" { 0.0 } else { best(&|| drop(encode())) };
    let dec = if only == "enc" { 0.0 } else { best(&|| decode(false)) };
    let size: usize = packets.iter().map(|p| p.data.len()).sum();
    println!("{size} bytes, encode {enc:.2} ms, decode {dec:.2} ms per frame");
}
