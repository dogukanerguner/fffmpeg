//! Development harness for guided transcoding: decode an H.264 elementary stream with the
//! native decoder and encode its pictures again with the native encoder, which may take the
//! decisions of the source stream as hints (`guided=N`, see `config::GUIDE_*`).
//!
//! `guided in.h264 FPS out.h264 [key=value ...]`
//!
//! The input is Annex B with an access unit delimiter in front of every picture
//! (`ffmpeg -i in.mp4 -c copy -bsf:v h264_mp4toannexb,h264_metadata=aud=insert -f h264 in.h264`).
//! `frames=N` stops after N pictures, `enc=0` only decodes (to take that time off),
//! `raw=FILE` also writes the pictures the encoder is given, `size=WxH` scales them
//! down first (area means; the hints stay those of the full size, for `guided` with the
//! flag for scaled pictures), `skip=N` leaves out the first N pictures (so that a fixed
//! run of B pictures falls differently on those of the source), `b=N` is the bitrate target
//! in bit/s; everything else goes to the
//! encoder.
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Packet, Rational, VideoFrame,
};
use std::io::Write;

/// The picture at another, smaller size: every sample the mean of the area it covers
/// (8-bit planar formats).
fn shrink(f: &VideoFrame, width: usize, height: usize) -> VideoFrame {
    // What samples of one line go into each of the smaller one, with weights that sum to `from`.
    let weights = |from: usize, to: usize| -> Vec<Vec<(usize, u64)>> {
        (0..to)
            .map(|i| {
                let (a, b) = (i * from, (i + 1) * from);
                (a / to..b.div_ceil(to)).map(|k| (k, (b.min((k + 1) * to) - a.max(k * to)) as u64)).collect()
            })
            .collect()
    };
    let mut to = VideoFrame::new(f.format, width, height);
    for (p, (a, b)) in f.planes.iter().zip(to.planes.iter_mut()).enumerate() {
        let (sw, sh) = (f.format.plane_row_bytes(p, f.width), f.format.plane_height(p, f.height));
        let (w, h) = (f.format.plane_row_bytes(p, width), f.format.plane_height(p, height));
        let (wx, wy) = (weights(sw, w), weights(sh, h));
        let (ss, ds, all) = (a.stride, b.stride, (sw * sh) as u64);
        let dst = b.data.to_mut();
        for y in 0..h {
            for x in 0..w {
                let row = |j: usize| wx[x].iter().map(|&(i, v)| a.data[j * ss + i] as u64 * v).sum::<u64>();
                let sum: u64 = wy[y].iter().map(|&(j, v)| row(j) * v).sum();
                dst[y * ds + x] = ((sum + all / 2) / all) as u8;
            }
        }
    }
    to.hints = f.hints.clone();
    to
}

/// The access units of an Annex B stream: each starts at a delimiter NAL unit (type 9).
fn access_units(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            if data[i + 3] & 31 == 9 {
                starts.push(if i > 0 && data[i - 1] == 0 { i - 1 } else { i });
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    // (Parameter sets in front of the first one belong to it.)
    if let Some(first) = starts.first_mut() {
        *first = 0;
    }
    starts.push(data.len());
    starts.windows(2).map(|w| &data[w[0]..w[1]]).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: guided in.h264 FPS out.h264 [key=value ...]");
        std::process::exit(2);
    }
    let fps = Rational::parse(&a[2]).unwrap();
    let data = std::fs::read(&a[1]).unwrap();
    let units = access_units(&data);
    let mut dec = fffmpeg_h264::H264Decoder::with_threads(&CodecParameters::new(CodecId::H264), 1).unwrap();
    let mut max_frames = usize::MAX;
    let mut encode = true;
    let mut size = None;
    let mut skip = 0usize;
    let mut bit_rate = 0;
    let mut raw = None;
    let mut options = Vec::new();
    for kv in &a[4..] {
        let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
        match k {
            "frames" => max_frames = v.parse().unwrap(),
            "enc" => encode = v != "0",
            "b" => bit_rate = v.parse().unwrap(),
            "skip" => skip = v.parse().unwrap(),
            "size" => {
                let (w, h) = v.split_once('x').unwrap();
                size = Some((w.parse::<usize>().unwrap(), h.parse::<usize>().unwrap()));
            }
            "raw" => raw = Some(std::io::BufWriter::new(std::fs::File::create(v).unwrap())),
            _ => options.push((k, v)),
        }
    }
    let guided = options.iter().any(|(k, v)| *k == "guided" && *v != "0");
    dec.set_hints(guided);
    let mut enc: Option<Box<dyn Encoder>> = None;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
    let (mut n, mut bytes, mut hinted) = (0usize, 0usize, 0usize);
    let mut drain = |enc: &mut dyn Encoder, out: &mut dyn Write| loop {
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
    let mut frames = |dec: &mut dyn Decoder, n: &mut usize| loop {
        let mut f = match dec.receive_frame() {
            Ok(Frame::Video(f)) => f,
            Ok(_) => continue,
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        };
        if *n >= max_frames {
            continue;
        }
        if skip > 0 {
            skip -= 1;
            continue;
        }
        if let Some((w, h)) = size {
            f = shrink(&f, w, h);
        }
        if let Some(raw) = &mut raw {
            raw.write_all(&f.to_packed_bytes()).unwrap();
        }
        hinted += f.hints.is_some() as usize;
        f.pts = Some(*n as i64);
        f.duration = 1;
        f.time_base = Rational::new(fps.den, fps.num);
        *n += 1;
        if !encode {
            continue;
        }
        let enc = enc.get_or_insert_with(|| {
            let mut params = CodecParameters::video(CodecId::H264, f.width, f.height, f.format);
            params.frame_rate = fps;
            params.bit_rate = bit_rate;
            let mut cfg = EncoderConfig::new(params, Rational::new(fps.den, fps.num));
            for (k, v) in &options {
                cfg.options.set(*k, *v);
            }
            fffmpeg_h264enc::make_encoder(&cfg).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            })
        });
        if let Err(e) = enc.send_frame(&Frame::Video(f)) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        drain(&mut **enc, &mut out);
    };
    for (i, au) in units.iter().enumerate() {
        if n >= max_frames {
            break;
        }
        let mut p = Packet::new(0, au.to_vec());
        p.pts = Some(i as i64);
        p.dts = Some(i as i64);
        if let Err(e) = dec.send_packet(&p) {
            eprintln!("decoder: {e}");
            std::process::exit(1);
        }
        frames(&mut dec, &mut n);
    }
    let _ = dec.flush();
    frames(&mut dec, &mut n);
    drop(frames);
    if let Some(mut enc) = enc {
        if let Err(e) = enc.flush() {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        drain(&mut *enc, &mut out);
    }
    let kbps = bytes as f64 * 8.0 / 1000.0 / (n as f64 / fps.as_f64());
    println!("frames={n} hinted={hinted} bytes={bytes} kbps={kbps:.1}");
}
