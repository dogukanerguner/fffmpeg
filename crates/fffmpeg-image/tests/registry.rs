//! Public-API tests: everything goes through `register()` and the core traits.
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, EncoderConfig, Frame, Input, MediaType, Metadata, Options, Output, PixelFormat,
    ProbeData, Rational, Registry, Stream, VideoFrame,
};

fn registry() -> Registry {
    let mut r = Registry::new();
    fffmpeg_image::register(&mut r);
    r
}

fn picture(fmt: PixelFormat, w: usize, h: usize, t: usize) -> VideoFrame {
    let mut f = VideoFrame::new(fmt, w, h);
    let n = f.planes[0].data.len();
    for (i, v) in f.planes[0].data.iter_mut().enumerate() {
        // few distinct values so palettised codecs stay lossless
        *v = (((i * 5 / n) * 60 + ((i % 97) / 40) * 20 + t * 16) % 256) as u8;
    }
    if fmt == PixelFormat::Pal8 {
        for (i, e) in f.planes[1].data.chunks_exact_mut(4).enumerate() {
            e.copy_from_slice(&[i as u8, (i * 3) as u8, 255 - i as u8, 255]);
        }
    }
    if fmt.has_alpha() && fmt != PixelFormat::Pal8 {
        let step = fmt.desc().bpp as usize / 8;
        let wide = fmt.bytes_per_sample() == 2;
        for px in f.planes[0].data.chunks_exact_mut(step) {
            let n = px.len();
            px[n - 1] = 255;
            if wide {
                px[n - 2] = 255;
            }
        }
    }
    f.time_base = Rational::new(1, 10);
    f.pts = Some(t as i64);
    f.duration = 1;
    f
}

struct Tmp(std::path::PathBuf);
impl Tmp {
    fn new(name: &str) -> Tmp {
        let p = std::env::temp_dir().join(format!("fffmpeg-image-it-{}-{}", name, std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }
    fn file(&self, n: &str) -> String {
        self.0.join(n).to_string_lossy().into_owned()
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn everything_is_registered_under_ffmpeg_names() {
    let r = registry();
    for name in ["png", "apng", "gif", "bmp", "ppm", "pgm", "pbm", "pam", "qoi", "targa", "tiff"] {
        let e = r.encoder_by_name(name).unwrap_or_else(|| panic!("no encoder {name}"));
        assert!(!e.pix_fmts.is_empty());
        assert!(r.decoder_by_name(name).is_some(), "no decoder {name}");
        assert_eq!(e.media_type(), MediaType::Video);
    }
    assert_eq!(r.encoder_by_name("tga").unwrap().id, CodecId::Tga);
    for name in [
        "image2",
        "image2pipe",
        "gif",
        "apng",
        "png_pipe",
        "bmp_pipe",
        "ppm_pipe",
        "pgm_pipe",
        "pbm_pipe",
        "pam_pipe",
        "qoi_pipe",
        "jpeg_pipe",
    ] {
        assert!(r.demuxer_by_name(name).is_some(), "no demuxer {name}");
        assert!(r.muxer_by_name(name).is_some(), "no muxer {name}");
    }
    let img2 = r.muxer_by_name("image2").unwrap();
    assert!(img2.no_file);
    let guess = img2.guess_codec.unwrap();
    for (file, id) in [
        ("a.png", CodecId::Png),
        ("a.jpg", CodecId::Mjpeg),
        ("a.JPEG", CodecId::Mjpeg),
        ("a_%03d.bmp", CodecId::Bmp),
        ("a.ppm", CodecId::Ppm),
        ("a.pgm", CodecId::Pgm),
        ("a.pbm", CodecId::Pbm),
        ("a.pam", CodecId::Pam),
        ("a.qoi", CodecId::Qoi),
        ("a.tga", CodecId::Tga),
        ("a.tif", CodecId::Tiff),
        ("a.tiff", CodecId::Tiff),
        ("a.webp", CodecId::WebP),
    ] {
        assert_eq!(guess(file, MediaType::Video), Some(id), "{file}");
        assert_eq!(r.muxer_for_filename(file).map(|f| f.name), Some("image2"), "{file}");
    }
    assert_eq!(r.muxer_for_filename("x.gif").map(|f| f.name), Some("gif"));
    assert_eq!(r.muxer_for_filename("x.apng").map(|f| f.name), Some("apng"));
    assert!(r.muxer_for_filename("x.mp4").is_none());
}

#[test]
fn probe_picks_the_right_demuxer() {
    let r = registry();
    let png = fffmpeg_image::encode_png(&picture(PixelFormat::Rgb24, 8, 8, 0)).unwrap();
    let probe = |buf: &[u8], filename: &str| r.probe(&ProbeData { buf, filename }).map(|(f, _)| f.name);
    assert_eq!(probe(&png, "x.png"), Some("image2"));
    assert_eq!(probe(&png, "noext"), Some("image2"));
    assert_eq!(probe(&png, "pipe:0"), Some("image2pipe"));
    assert_eq!(probe(b"GIF89a\x02\0\x02\0\0\0\0", "x.gif"), Some("gif"));
    assert_eq!(probe(b"GIF89a\x02\0\x02\0\0\0\0", "x.png"), Some("gif"));
    assert_eq!(probe(b"", "seq_%05d.tga"), Some("image2"));
    assert_eq!(probe(b"\0\0\0\x18ftypmp42....", "x.mp4"), None);
    assert_eq!(probe(b"RIFF....WAVEfmt ", "x.wav"), None);
}

/// Encode with `codec`, mux to `file`, demux, decode: frames must come back identical.
fn through_files(codec: &str, fmt: PixelFormat, file: &str, n: usize, expect_fmt: PixelFormat) {
    let r = registry();
    let tmp = Tmp::new(&format!("{codec}-{}", fmt.name()));
    let path = tmp.file(file);
    let (w, h) = (37, 21);
    let tb = Rational::new(1, 10);
    let desc = r.encoder_by_name(codec).unwrap();
    let mut params = CodecParameters::video(desc.id, w, h, fmt);
    params.frame_rate = Rational::new(10, 1);
    let mut enc = (desc.encoder.unwrap())(&EncoderConfig::new(params, tb)).unwrap();
    assert_eq!(enc.params().codec_id, desc.id);
    assert_eq!(enc.params().pix_fmt, Some(fmt));
    let fdesc = r.muxer_for_filename(&path).unwrap();
    let out = if fdesc.no_file { Output::null(&path) } else { Output::create(&path).unwrap() };
    let mut mux = (fdesc.muxer.unwrap())(out, &Options::new()).unwrap();
    mux.write_header(&[Stream::new(0, enc.params().clone(), tb)], &Metadata::new()).unwrap();
    let frames: Vec<VideoFrame> = (0..n).map(|t| picture(fmt, w, h, t)).collect();
    let mut packets = 0;
    for f in &frames {
        enc.send_frame(&Frame::Video(f.clone())).unwrap();
        while let Ok(p) = enc.receive_packet() {
            assert_eq!(p.time_base, tb);
            assert_eq!(p.pts, Some(packets));
            mux.write_packet(&p).unwrap();
            packets += 1;
        }
    }
    enc.flush().unwrap();
    while let Ok(p) = enc.receive_packet() {
        assert_eq!(p.pts, Some(packets));
        mux.write_packet(&p).unwrap();
        packets += 1;
    }
    assert!(enc.receive_packet().unwrap_err().is_eof());
    assert_eq!(packets as usize, n);
    mux.write_trailer().unwrap();
    drop(mux);

    // read back
    let first = if file.contains('%') { path.replace("%03d", "001") } else { path.clone() };
    let head = std::fs::read(&first).unwrap();
    let (pdesc, _) = r.probe(&ProbeData { buf: &head[..head.len().min(65536)], filename: &path }).unwrap();
    assert_eq!(pdesc.name, fdesc.name, "{codec}: probe disagrees with the muxer choice");
    let input = if pdesc.no_file { Input::null(&path) } else { Input::open(&path).unwrap() };
    let mut opts = Options::new();
    opts.set("framerate", "10");
    let mut dmx = (pdesc.demuxer.unwrap())(input, &opts).unwrap();
    let st = dmx.streams()[0].clone();
    assert_eq!(st.params.codec_id, desc.id, "{codec}");
    assert_eq!((st.params.width, st.params.height), (w, h), "{codec}");
    assert_eq!(st.params.pix_fmt, Some(expect_fmt), "{codec} {fmt}");
    assert_eq!(st.nb_frames, Some(n as u64), "{codec}");
    let mut dec: Box<dyn Decoder> = r.make_decoder(&st.params, &Options::new()).unwrap();
    let mut got = Vec::new();
    loop {
        match dmx.read_packet() {
            Ok(p) => {
                assert_eq!(p.time_base, st.time_base);
                dec.send_packet(&p).unwrap();
                while let Ok(f) = dec.receive_frame() {
                    got.push(f.into_video().unwrap());
                }
            }
            Err(e) => {
                assert!(e.is_eof(), "{e}");
                break;
            }
        }
    }
    dec.flush().unwrap();
    assert!(dec.receive_frame().unwrap_err().is_eof());
    assert_eq!(got.len(), n, "{codec}");
    for (i, (g, f)) in got.iter().zip(&frames).enumerate() {
        assert_eq!(g.format, expect_fmt, "{codec}");
        // timestamps: frame i is shown at i/10 s
        let secs = g.pts.unwrap() as f64 * g.time_base.as_f64();
        assert!((secs - i as f64 / 10.0).abs() < 1e-3, "{codec} frame {i}: pts {secs}");
        let a = fffmpeg_core::pixconv::convert(g, PixelFormat::Rgba).unwrap().to_packed_bytes();
        let b = fffmpeg_core::pixconv::convert(f, PixelFormat::Rgba).unwrap().to_packed_bytes();
        assert!(a == b, "{codec} {fmt}: frame {i} differs");
    }
}

#[test]
fn every_codec_roundtrips_through_image2() {
    use PixelFormat::*;
    for (codec, fmt, file, expect) in [
        ("png", Rgb24, "f_%03d.png", Rgb24),
        ("png", Rgba64le, "f_%03d.png", Rgba64le),
        ("png", Pal8, "f_%03d.png", Pal8),
        ("bmp", Bgr24, "f_%03d.bmp", Bgr24),
        ("bmp", Bgra, "f_%03d.bmp", Bgra),
        ("ppm", Rgb24, "f_%03d.ppm", Rgb24),
        ("pgm", Gray16le, "f_%03d.pgm", Gray16le),
        ("pam", Rgba, "f_%03d.pam", Rgba),
        ("qoi", Rgba, "f_%03d.qoi", Rgba),
        ("targa", Bgra, "f_%03d.tga", Bgra),
        ("targa", Gray8, "f_%03d.tga", Gray8),
        ("tiff", Rgb48le, "f_%03d.tiff", Rgb48le),
        ("tiff", Rgba, "f_%03d.tif", Rgba),
    ] {
        through_files(codec, fmt, file, 3, expect);
    }
}

#[test]
fn animations_roundtrip_through_gif_and_apng() {
    through_files("gif", PixelFormat::Rgb24, "anim.gif", 5, PixelFormat::Bgra);
    through_files("gif", PixelFormat::Pal8, "anim.gif", 4, PixelFormat::Bgra);
    through_files("apng", PixelFormat::Rgba, "anim.apng", 5, PixelFormat::Rgba);
    through_files("apng", PixelFormat::Rgb24, "anim.apng", 3, PixelFormat::Rgba);
}

#[test]
fn encoders_convert_unsupported_input_formats() {
    let r = registry();
    // a yuv frame handed to the png encoder is converted instead of rejected
    let mut f = VideoFrame::black(PixelFormat::Yuv420p, 32, 16);
    f.pts = Some(0);
    let desc = r.encoder_by_name("png").unwrap();
    let cfg =
        EncoderConfig::new(CodecParameters::video(CodecId::Png, 32, 16, PixelFormat::Yuv420p), Rational::new(1, 25));
    let mut enc = (desc.encoder.unwrap())(&cfg).unwrap();
    assert_eq!(enc.params().pix_fmt, Some(PixelFormat::Rgb24));
    enc.send_frame(&Frame::Video(f)).unwrap();
    let p = enc.receive_packet().unwrap();
    let img = fffmpeg_image::decode_image(&p.data, None).unwrap();
    assert_eq!((img.format, img.width, img.height), (PixelFormat::Rgb24, 32, 16));
    assert!(img.planes[0].data.iter().all(|&v| v < 4));
    assert!(fffmpeg_image::decode_image(b"definitely not an image", None).is_err());
}
