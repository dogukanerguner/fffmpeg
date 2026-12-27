//! Development harness: encode raw I420 with the native encoder.
//!
//! `h264enc in.yuv WIDTH HEIGHT FPS out.h264 [key=value ...]`
use fffmpeg_core::{CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, PixelFormat, Rational, VideoFrame};
use std::io::{Read, Write};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: h264enc in.yuv WIDTH HEIGHT FPS out.h264 [key=value ...]");
        std::process::exit(2);
    }
    let (w, h): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let fps = Rational::parse(&a[4]).unwrap();
    let mut params = CodecParameters::video(CodecId::H264, w, h, PixelFormat::Yuv420p);
    params.frame_rate = fps;
    let mut cfg = EncoderConfig::new(params, Rational::new(fps.den, fps.num));
    let mut max_frames = usize::MAX;
    for kv in &a[6..] {
        let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
        match k {
            "frames" => max_frames = v.parse().unwrap(),
            "b" => cfg.params.bit_rate = fffmpeg_core::options::parse_size(v).unwrap(),
            _ => cfg.options.set(k, v),
        }
    }
    let mut enc = match fffmpeg_h264enc::H264Encoder::new(&cfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let mut input = std::io::BufReader::new(std::fs::File::open(&a[1]).unwrap());
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[5]).unwrap());
    let size = w * h + 2 * w.div_ceil(2) * h.div_ceil(2);
    let mut buf = vec![0u8; size];
    let mut n = 0;
    let t0 = std::time::Instant::now();
    let mut bytes = 0usize;
    let mut drain = |enc: &mut fffmpeg_h264enc::H264Encoder, out: &mut dyn Write| loop {
        match enc.receive_packet() {
            Ok(p) => {
                bytes += p.data.len();
                out.write_all(&p.data).unwrap();
            }
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    };
    let mut frame = Frame::Video(VideoFrame::from_packed_bytes(PixelFormat::Yuv420p, w, h, &buf).unwrap());
    while n < max_frames && input.read_exact(&mut buf).is_ok() {
        // The same frame again: fresh memory for each is slow.
        let Frame::Video(f) = &mut frame else { unreachable!() };
        let mut rest = &buf[..];
        for (i, p) in f.planes.iter_mut().enumerate() {
            let (pw, ph) = if i == 0 { (w, h) } else { (w.div_ceil(2), h.div_ceil(2)) };
            let (now, later) = rest.split_at(pw * ph);
            let stride = p.stride;
            for (d, s) in p.data.chunks_mut(stride).zip(now.chunks(pw)) {
                d[..pw].copy_from_slice(s);
            }
            rest = later;
        }
        f.pts = Some(n as i64);
        f.time_base = Rational::new(fps.den, fps.num);
        n += 1;
        if let Err(e) = enc.send_frame(&frame) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        drain(&mut enc, &mut out);
    }
    if let Err(e) = enc.flush() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    drain(&mut enc, &mut out);
    let dt = t0.elapsed().as_secs_f64();
    let kbps = bytes as f64 * 8.0 / 1000.0 / (n as f64 / fps.as_f64());
    println!("frames={n} bytes={bytes} kbps={kbps:.1} fps={:.2} secs={dt:.3}", n as f64 / dt);
}
