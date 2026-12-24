//! Small driver around the fffmpeg-image registry, used for interop checks and benchmarks.
//!
//! ```text
//! imgtool decode <input> <out.raw> [key=value ...]      # demux + decode every frame to packed raw video
//! imgtool encode <codec> <pix_fmt> <w> <h> <in.raw> <output> [key=value ...]
//! imgtool copy <input> <output>                          # stream copy (remux)
//! imgtool bench <image> [iterations]                     # decode / PNG encode timings
//! ```
use fffmpeg_core::registry::extension_of;
use fffmpeg_core::{
    CodecId, CodecParameters, EncoderConfig, Error, Frame, Input, Metadata, Options, Output, PixelFormat, ProbeData,
    Rational, Registry, Result, Stream, VideoFrame,
};
use std::time::Instant;

fn registry() -> Registry {
    let mut r = Registry::new();
    fffmpeg_image::register(&mut r);
    r
}

fn opts(args: &[String]) -> Options {
    let mut o = Options::new();
    for a in args {
        if let Some((k, v)) = a.split_once('=') {
            o.set(k, v);
        }
    }
    o
}

fn open(reg: &Registry, path: &str, o: &Options) -> Result<Box<dyn fffmpeg_core::Demuxer>> {
    let head = std::fs::File::open(path)
        .ok()
        .map(|f| {
            use std::io::Read;
            let mut v = Vec::new();
            let _ = f.take(65536).read_to_end(&mut v);
            v
        })
        .unwrap_or_default();
    let desc = match o.get("f") {
        Some(f) => reg.demuxer_by_name(f).ok_or_else(|| Error::not_found(format!("no demuxer '{f}'")))?,
        None => {
            reg.probe(&ProbeData { buf: &head, filename: path })
                .ok_or_else(|| Error::invalid("unknown input format"))?
                .0
        }
    };
    let input = if desc.no_file { Input::null(path) } else { Input::open(path)? };
    (desc.demuxer.unwrap())(input, o)
}

fn create(reg: &Registry, path: &str, o: &Options) -> Result<(Box<dyn fffmpeg_core::Muxer>, &'static str)> {
    let desc = match o.get("f") {
        Some(f) => reg.muxer_by_name(f),
        None => reg.muxer_for_filename(path),
    }
    .ok_or_else(|| Error::not_found("no muxer for output"))?;
    let out = if desc.no_file { Output::null(path) } else { Output::create(path)? };
    Ok(((desc.muxer.unwrap())(out, o)?, desc.name))
}

fn decode(args: &[String]) -> Result<()> {
    let reg = registry();
    let o = opts(&args[2..]);
    let mut d = open(&reg, &args[0], &o)?;
    let params = d.streams()[0].params.clone();
    let mut dec = reg.make_decoder(&params, &o)?;
    let mut raw = Vec::new();
    let mut n = 0;
    let mut info = String::new();
    let mut drain = |dec: &mut Box<dyn fffmpeg_core::Decoder>, raw: &mut Vec<u8>| {
        while let Ok(f) = dec.receive_frame() {
            let v = f.into_video().unwrap();
            if n == 0 {
                info = format!("{}x{} {}", v.width, v.height, v.format);
            }
            v.write_packed(raw);
            n += 1;
        }
    };
    loop {
        match d.read_packet() {
            Ok(p) => {
                dec.send_packet(&p)?;
                drain(&mut dec, &mut raw);
            }
            Err(e) if e.is_eof() => break,
            Err(e) => return Err(e),
        }
    }
    dec.flush()?;
    drain(&mut dec, &mut raw);
    std::fs::write(&args[1], raw)?;
    println!(
        "{} {} frames={} stream={}x{} {:?} tb={}/{}",
        params.codec_id,
        info,
        n,
        params.width,
        params.height,
        params.pix_fmt.map(|f| f.name()),
        d.streams()[0].time_base.num,
        d.streams()[0].time_base.den
    );
    Ok(())
}

fn encode(args: &[String]) -> Result<()> {
    let reg = registry();
    let o = opts(&args[6..]);
    let desc = reg.encoder_by_name(&args[0]).ok_or_else(|| Error::not_found("no such encoder"))?;
    let fmt = PixelFormat::from_name(&args[1]).ok_or_else(|| Error::arg("bad pix_fmt"))?;
    let (w, h): (usize, usize) = (args[2].parse().unwrap(), args[3].parse().unwrap());
    let raw = std::fs::read(&args[4])?;
    let fps = o.get("framerate").and_then(Rational::parse).unwrap_or(Rational::new(25, 1));
    let tb = fps.inv();
    let mut params = CodecParameters::video(desc.id, w, h, fmt);
    params.frame_rate = fps;
    let mut cfg = EncoderConfig::new(params, tb);
    cfg.options = o.clone();
    cfg.threads = o.get_or("threads", 0);
    let mut enc = (desc.encoder.unwrap())(&cfg)?;
    let (mut mux, _) = create(&reg, &args[5], &o)?;
    mux.write_header(&[Stream::new(0, enc.params().clone(), tb)], &Metadata::new())?;
    let size = fmt.image_size(w, h);
    let mut drain = |enc: &mut Box<dyn fffmpeg_core::Encoder>| -> Result<()> {
        while let Ok(p) = enc.receive_packet() {
            mux.write_packet(&p)?;
        }
        Ok(())
    };
    for (i, chunk) in raw.chunks_exact(size).enumerate() {
        let mut f = VideoFrame::from_packed_bytes(fmt, w, h, chunk)?;
        f.pts = Some(i as i64);
        f.duration = 1;
        f.time_base = tb;
        enc.send_frame(&Frame::Video(f))?;
        drain(&mut enc)?;
    }
    enc.flush()?;
    drain(&mut enc)?;
    mux.write_trailer()
}

fn copy(args: &[String]) -> Result<()> {
    let reg = registry();
    let o = opts(&args[2..]);
    let mut d = open(&reg, &args[0], &Options::new())?;
    let (mut mux, _) = create(&reg, &args[1], &o)?;
    mux.write_header(d.streams(), d.metadata())?;
    loop {
        match d.read_packet() {
            Ok(p) => mux.write_packet(&p)?,
            Err(e) if e.is_eof() => break,
            Err(e) => return Err(e),
        }
    }
    mux.write_trailer()
}

fn bench(args: &[String]) -> Result<()> {
    let reg = registry();
    let iters: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let data = std::fs::read(&args[0])?;
    let id = fffmpeg_image::decode_image(&data, None)
        .map(|_| ())
        .and(Ok(CodecId::from_alias(&extension_of(&args[0])).unwrap_or(CodecId::Png)))?;
    let frame = fffmpeg_image::decode_image(&data, Some(id))?;
    let best = |f: &mut dyn FnMut()| {
        let mut best = f64::MAX;
        for _ in 0..iters {
            let t = Instant::now();
            f();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        best
    };
    let t = best(&mut || {
        std::hint::black_box(fffmpeg_image::decode_image(&data, Some(id)).unwrap());
    });
    println!("decode {}: {}x{} {} {} bytes: {:.2} ms", id, frame.width, frame.height, frame.format, data.len(), t);
    let png = reg.encoder(CodecId::Png).unwrap();
    for threads in [0usize, 1] {
        for level in [1, 2, 3, 4, 5, 6, 9] {
            let mut cfg = EncoderConfig::new(
                CodecParameters::video(CodecId::Png, frame.width, frame.height, frame.format),
                Rational::new(1, 25),
            );
            cfg.options.set("compression_level", level.to_string());
            for a in &args[2..] {
                if let Some((k, v)) = a.split_once('=') {
                    cfg.options.set(k, v);
                }
            }
            cfg.threads = threads;
            let mut enc = (png.encoder.unwrap())(&cfg)?;
            let f = Frame::Video(frame.clone());
            let mut size = 0;
            let t = best(&mut || {
                enc.send_frame(&f).unwrap();
                size = enc.receive_packet().unwrap().data.len();
            });
            println!(
                "png encode level {level} threads {}: {:>9} bytes {:8.2} ms",
                if threads == 0 { "auto".into() } else { threads.to_string() },
                size,
                t
            );
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(|s| s.as_str()) {
        Some("decode") if args.len() >= 3 => decode(&args[1..]),
        Some("encode") if args.len() >= 7 => encode(&args[1..]),
        Some("copy") if args.len() >= 3 => copy(&args[1..]),
        Some("bench") if args.len() >= 2 => bench(&args[1..]),
        _ => {
            eprintln!("usage: imgtool decode|encode|copy|bench ... (see the source header)");
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("imgtool: {e}");
        std::process::exit(1);
    }
}
