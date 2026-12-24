//! Throughput benchmark for the codec bridges.
//!
//! ```text
//! vbench enc <encoder> <in.yuv> <width> <height> <fps> <pix_fmt> <out.{h264,ivf}> [bitrate] [key=value ...]
//! vbench dec <h264|av1|vp8|vp9> <in.{h264,ivf}> [out.yuv] [key=value ...]
//! ```
//!
//! Input is read into memory first and output is written after the clock stops, so
//! the figure is codec time only.
#[path = "../tests/common/mod.rs"]
mod common;
use common::{read_ivf, split_access_units, write_ivf};
use fffmpeg_core::{
    CodecId, CodecParameters, EncoderConfig, Error, Frame, Options, Packet, PixelFormat, Rational, Registry, VideoFrame,
};
use std::time::Instant;

fn opts(args: &[String]) -> (Options, u64) {
    let mut o = Options::new();
    let mut bitrate = 0;
    for a in args {
        match a.split_once('=') {
            Some((k, v)) => o.set(k, v),
            None => bitrate = fffmpeg_core::options::parse_size(a).expect("bitrate"),
        }
    }
    (o, bitrate)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut reg = Registry::new();
    fffmpeg_codecs_video::register(&mut reg);
    match a.get(1).map(String::as_str) {
        Some("enc") => {
            let desc = reg.encoder_by_name(&a[2]).expect("encoder");
            let (w, h, fps): (usize, usize, i64) =
                (a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
            let fmt = PixelFormat::from_name(&a[7]).expect("pix_fmt");
            let raw = std::fs::read(&a[3]).unwrap();
            let size = fmt.image_size(w, h);
            let frames: Vec<VideoFrame> = raw
                .chunks_exact(size)
                .enumerate()
                .map(|(i, c)| {
                    let mut f = VideoFrame::from_packed_bytes(fmt, w, h, c).unwrap();
                    f.pts = Some(i as i64);
                    f.duration = 1;
                    f.time_base = Rational::new(1, fps);
                    f
                })
                .collect();
            let (options, bit_rate) = opts(&a[9..]);
            let mut params = CodecParameters::video(desc.id, w, h, fmt);
            params.frame_rate = Rational::new(fps, 1);
            params.bit_rate = bit_rate;
            let mut cfg = EncoderConfig::new(params, Rational::new(1, fps));
            cfg.options = options;
            let t = Instant::now();
            let mut enc = (desc.encoder.unwrap())(&cfg).unwrap();
            let mut packets: Vec<Packet> = Vec::new();
            for f in frames.iter() {
                enc.send_frame(&Frame::Video(f.clone())).unwrap();
                while let Ok(p) = enc.receive_packet() {
                    packets.push(p);
                }
            }
            enc.flush().unwrap();
            loop {
                match enc.receive_packet() {
                    Ok(p) => packets.push(p),
                    Err(Error::Eof) => break,
                    Err(e) => panic!("{e}"),
                }
            }
            let dt = t.elapsed().as_secs_f64();
            let bytes: usize = packets.iter().map(|p| p.data.len()).sum();
            println!(
                "{}: {} frames in {dt:.3} s = {:.1} fps, {} packets, {:.0} kbit/s",
                a[2],
                frames.len(),
                frames.len() as f64 / dt,
                packets.len(),
                bytes as f64 * 8.0 / 1000.0 / (frames.len() as f64 / fps as f64)
            );
            let out = if desc.id == CodecId::Av1 {
                write_ivf(b"AV01", w, h, Rational::new(1, fps), &packets)
            } else {
                packets.iter().flat_map(|p| p.data.iter().copied()).collect()
            };
            std::fs::write(&a[8], out).unwrap();
        }
        Some("dec") => {
            let id = match a[2].as_str() {
                "av1" => CodecId::Av1,
                "vp8" => CodecId::Vp8,
                "vp9" => CodecId::Vp9,
                _ => CodecId::H264,
            };
            let data = std::fs::read(&a[3]).unwrap();
            let packets: Vec<Packet> = if id != CodecId::H264 {
                let f = read_ivf(&data);
                f.frames
                    .into_iter()
                    .map(|(pts, d)| {
                        let mut p = Packet::new(0, d);
                        p.pts = Some(pts);
                        p
                    })
                    .collect()
            } else {
                split_access_units(&data)
                    .into_iter()
                    .enumerate()
                    .map(|(i, d)| {
                        let mut p = Packet::new(0, d);
                        p.dts = Some(i as i64);
                        p
                    })
                    .collect()
            };
            let out_path = a.get(4).filter(|s| !s.contains('='));
            let (options, _) = opts(&a[if out_path.is_some() { 5 } else { 4 }..]);
            let desc = reg.decoder(id).expect("decoder");
            let t = Instant::now();
            let mut dec = (desc.decoder.unwrap())(&CodecParameters::new(id), &options).unwrap();
            let mut n = 0usize;
            let mut keep: Vec<VideoFrame> = Vec::new();
            let mut take = |f: Frame, n: &mut usize| {
                *n += 1;
                if out_path.is_some() {
                    keep.push(f.into_video().unwrap());
                }
            };
            for p in &packets {
                dec.send_packet(p).unwrap();
                while let Ok(f) = dec.receive_frame() {
                    take(f, &mut n);
                }
            }
            dec.flush().unwrap();
            while let Ok(f) = dec.receive_frame() {
                take(f, &mut n);
            }
            let dt = t.elapsed().as_secs_f64();
            println!("{} ({}): {n} frames in {dt:.3} s = {:.1} fps", a[2], desc.name, n as f64 / dt);
            if let Some(path) = out_path {
                let mut raw = Vec::new();
                for f in &keep {
                    f.write_packed(&mut raw);
                }
                std::fs::write(path, raw).unwrap();
            }
        }
        _ => eprintln!("usage: vbench enc|dec ... (see the source header)"),
    }
}
