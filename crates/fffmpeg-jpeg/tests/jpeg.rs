//! End-to-end tests of the JPEG codec and the MJPEG formats.
use fffmpeg_core::{
    CodecId, CodecParameters, ColorRange, Decoder, Demuxer, Encoder, EncoderConfig, Error, Frame, Input, Muxer,
    Options, Output, Packet, PixelFormat, ProbeData, Rational, Registry, Stream, VideoFrame,
};
use fffmpeg_jpeg::{decode, encode, encode_with, probe_info, EncodeOptions};

fn registry() -> Registry {
    let mut reg = Registry::new();
    fffmpeg_jpeg::register(&mut reg);
    reg
}

/// A deterministic test picture: smooth gradients, a few hard edges and mild texture.
fn picture(fmt: PixelFormat, w: usize, h: usize, seed: u32) -> VideoFrame {
    let mut f = VideoFrame::new(fmt, w, h);
    f.color.range = ColorRange::Full;
    let n = f.planes.len();
    for p in 0..n {
        let (pw, ph) = (fmt.plane_width(p, w), fmt.plane_height(p, h));
        let stride = f.planes[p].stride;
        for y in 0..ph {
            for x in 0..pw {
                let fx = x as f32 / pw.max(1) as f32;
                let fy = y as f32 / ph.max(1) as f32;
                let mut v = match p {
                    0 => 40.0 + 150.0 * fx + 40.0 * (fy * 6.0 + seed as f32).sin(),
                    1 => 128.0 + 60.0 * (fx * 3.0).cos() * fy,
                    _ => 128.0 - 50.0 * fy + 30.0 * fx,
                };
                if p == 0 && (x / 9 + y / 7) % 5 == 0 {
                    v += 35.0;
                }
                v += (((x * 7 + y * 13 + seed as usize) % 5) as f32) - 2.0;
                f.planes[p].data[y * stride + x] = v.clamp(0.0, 255.0) as u8;
            }
        }
    }
    f
}

fn psnr(a: &VideoFrame, b: &VideoFrame) -> f64 {
    assert_eq!((a.format, a.width, a.height), (b.format, b.width, b.height));
    let (x, y) = (a.to_packed_bytes(), b.to_packed_bytes());
    let mse: f64 = x.iter().zip(y.iter()).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum::<f64>() / x.len() as f64;
    if mse == 0.0 {
        99.0
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

fn max_diff(a: &VideoFrame, b: &VideoFrame) -> i32 {
    assert_eq!((a.format, a.width, a.height), (b.format, b.width, b.height));
    let (x, y) = (a.to_packed_bytes(), b.to_packed_bytes());
    x.iter().zip(y.iter()).map(|(p, q)| (*p as i32 - *q as i32).abs()).max().unwrap_or(0)
}

const FORMATS: [PixelFormat; 4] =
    [PixelFormat::Yuv420p, PixelFormat::Yuv422p, PixelFormat::Yuv444p, PixelFormat::Gray8];

fn opts(pairs: &[(&str, &str)]) -> Options {
    let mut o = Options::new();
    for (k, v) in pairs {
        o.set(*k, *v);
    }
    o
}

fn make_encoder(fmt: PixelFormat, w: usize, h: usize, threads: usize, o: &[(&str, &str)]) -> Box<dyn Encoder> {
    let reg = registry();
    let mut cfg = EncoderConfig::new(CodecParameters::video(CodecId::Mjpeg, w, h, fmt), Rational::new(1, 25));
    cfg.threads = threads;
    cfg.options = opts(o);
    (reg.encoder(CodecId::Mjpeg).unwrap().encoder.unwrap())(&cfg).unwrap()
}

fn make_decoder(o: &[(&str, &str)]) -> Box<dyn Decoder> {
    let reg = registry();
    reg.make_decoder(&CodecParameters::new(CodecId::Mjpeg), &opts(o)).unwrap()
}

fn encode_all(enc: &mut dyn Encoder, frames: &[VideoFrame]) -> Vec<Packet> {
    let mut out = Vec::new();
    for f in frames {
        enc.send_frame(&Frame::Video(f.clone())).unwrap();
        loop {
            match enc.receive_packet() {
                Ok(p) => out.push(p),
                Err(Error::Again) => break,
                Err(e) => panic!("{e}"),
            }
        }
    }
    enc.flush().unwrap();
    loop {
        match enc.receive_packet() {
            Ok(p) => out.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    }
    out
}

fn decode_all(dec: &mut dyn Decoder, packets: &[Packet]) -> Vec<VideoFrame> {
    let mut out = Vec::new();
    for p in packets {
        dec.send_packet(p).unwrap();
        loop {
            match dec.receive_frame() {
                Ok(f) => out.push(f.into_video().unwrap()),
                Err(Error::Again) => break,
                Err(e) => panic!("{e}"),
            }
        }
    }
    dec.flush().unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => out.push(f.into_video().unwrap()),
            Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// codec round trips

#[test]
fn roundtrip_all_formats_and_sizes() {
    for &fmt in &FORMATS {
        for &(w, h) in &[(1usize, 1usize), (7, 3), (8, 8), (16, 16), (17, 33), (64, 48), (250, 131), (640, 361)] {
            let src = picture(fmt, w, h, 1);
            let jpg = encode(&src, 95).unwrap();
            assert_eq!(&jpg[..2], &[0xFF, 0xD8]);
            assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9]);
            let info = probe_info(&jpg).unwrap();
            assert_eq!((info.width, info.height, info.pix_fmt, info.progressive), (w, h, fmt, false));
            let dec = decode(&jpg).unwrap();
            assert_eq!((dec.format, dec.width, dec.height), (fmt, w, h));
            assert_eq!(dec.color.range, ColorRange::Full);
            assert!(dec.key);
            for (i, p) in dec.planes.iter().enumerate() {
                assert!(p.stride >= fmt.plane_width(i, w));
                assert_eq!(p.data.len(), p.stride * fmt.plane_height(i, h));
            }
            let q = psnr(&src, &dec);
            assert!(q > 36.0, "{fmt} {w}x{h}: psnr {q:.2}");
        }
    }
}

#[test]
fn quality_controls_size_and_fidelity() {
    let src = picture(PixelFormat::Yuv420p, 320, 240, 3);
    let mut last_size = usize::MAX;
    let mut last_psnr = 100.0;
    for q in [1.0f32, 2.0, 3.0, 5.0, 10.0, 20.0, 31.0] {
        let jpg = encode_with(&src, &EncodeOptions::from_qscale(q)).unwrap();
        let p = psnr(&src, &decode(&jpg).unwrap());
        assert!(jpg.len() < last_size, "q={q}: {} !< {last_size}", jpg.len());
        assert!(p <= last_psnr + 0.05, "q={q}");
        last_size = jpg.len();
        last_psnr = p;
    }
    let lo = encode(&src, 20).unwrap();
    let hi = encode(&src, 90).unwrap();
    assert!(lo.len() < hi.len());
    assert!(psnr(&src, &decode(&lo).unwrap()) < psnr(&src, &decode(&hi).unwrap()));
    // quality 100 = all quantisers 1: nearly lossless
    let best = encode(&picture(PixelFormat::Yuv444p, 64, 64, 9), 100).unwrap();
    assert!(psnr(&picture(PixelFormat::Yuv444p, 64, 64, 9), &decode(&best).unwrap()) > 50.0);
}

#[test]
fn huffman_modes_and_restart_markers_decode_identically() {
    for &fmt in &FORMATS {
        let src = picture(fmt, 203, 157, 5);
        let mut o = EncodeOptions::from_qscale(4.0);
        let optimal = encode_with(&src, &o).unwrap();
        o.optimal_huffman = false;
        let default = encode_with(&src, &o).unwrap();
        assert!(optimal.len() < default.len(), "{fmt}: optimal {} default {}", optimal.len(), default.len());
        let a = decode(&optimal).unwrap();
        let b = decode(&default).unwrap();
        assert_eq!(a.to_packed_bytes(), b.to_packed_bytes());
        for rows in [1usize, 2, 5] {
            o.restart_rows = rows;
            o.optimal_huffman = rows != 2;
            let rst = encode_with(&src, &o).unwrap();
            assert!(rst.windows(2).any(|w| w == [0xFF, 0xD0]), "no restart marker written");
            assert_eq!(decode(&rst).unwrap().to_packed_bytes(), a.to_packed_bytes(), "{fmt} restart_rows={rows}");
        }
    }
}

#[test]
fn large_picture_with_restarts_uses_parallel_path() {
    // Big enough for the restart-interval parallel decoder and the row-parallel paths.
    let src = picture(PixelFormat::Yuv420p, 1280, 720, 2);
    let mut o = EncodeOptions::from_qscale(3.0);
    let plain = encode_with(&src, &o).unwrap();
    o.restart_rows = 1;
    let rst = encode_with(&src, &o).unwrap();
    let a = decode(&plain).unwrap();
    let b = decode(&rst).unwrap();
    assert_eq!(a.to_packed_bytes(), b.to_packed_bytes());
    assert!(psnr(&src, &a) > 38.0);
    // serial decode (threads=1) must give exactly the same picture
    let mut dec = make_decoder(&[("threads", "1")]);
    let frames = decode_all(dec.as_mut(), &[Packet::new(0, plain), Packet::new(0, rst)]);
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].to_packed_bytes(), a.to_packed_bytes());
    assert_eq!(frames[1].to_packed_bytes(), a.to_packed_bytes());
}

#[test]
fn output_is_independent_of_thread_count() {
    let frames: Vec<VideoFrame> = (0..7).map(|i| picture(PixelFormat::Yuv420p, 640, 368, i)).collect();
    let mut reference: Option<Vec<Vec<u8>>> = None;
    for (threads, tt) in [(1usize, "frame"), (4, "frame"), (4, "slice"), (0, "frame"), (3, "slice")] {
        let mut enc = make_encoder(PixelFormat::Yuv420p, 640, 368, threads, &[("thread_type", tt), ("q", "4")]);
        let pkts = encode_all(enc.as_mut(), &frames);
        assert_eq!(pkts.len(), frames.len());
        let data: Vec<Vec<u8>> = pkts.into_iter().map(|mut p| std::mem::take(&mut p.data)).collect();
        match &reference {
            None => reference = Some(data),
            Some(r) => assert!(r == &data, "threads={threads} thread_type={tt} changed the bitstream"),
        }
    }
}

#[test]
fn encoder_packets_are_ordered_and_stamped() {
    let frames: Vec<VideoFrame> = (0..23)
        .map(|i| {
            let mut f = picture(PixelFormat::Yuv420p, 160, 120, i);
            f.pts = Some(i as i64 * 2);
            f.duration = 2;
            f.time_base = Rational::new(1, 50);
            f
        })
        .collect();
    for threads in [0usize, 1, 5] {
        let mut enc = make_encoder(PixelFormat::Yuv420p, 160, 120, threads, &[]);
        assert_eq!(enc.params().codec_id, CodecId::Mjpeg);
        assert_eq!(enc.params().color.range, ColorRange::Full);
        let pkts = encode_all(enc.as_mut(), &frames);
        assert_eq!(pkts.len(), frames.len());
        for (i, p) in pkts.iter().enumerate() {
            assert_eq!(p.pts, Some(i as i64), "threads={threads}");
            assert_eq!(p.dts, p.pts);
            assert_eq!(p.duration, 1);
            assert_eq!(p.time_base.den, 25);
            assert!(p.key);
            // every packet is a complete picture of the right frame
            let d = decode(&p.data).unwrap();
            assert!(psnr(&frames[i], &d) > 35.0, "packet {i} does not match its frame");
        }
        // after EOF the encoder stays at EOF
        assert!(matches!(enc.receive_packet(), Err(Error::Eof)));
    }
}

#[test]
fn decoder_trait_slice_and_frame_threads() {
    let frames: Vec<VideoFrame> = (0..19).map(|i| picture(PixelFormat::Yuv422p, 176, 144, i)).collect();
    let mut enc = make_encoder(PixelFormat::Yuv422p, 176, 144, 1, &[]);
    let mut pkts = encode_all(enc.as_mut(), &frames);
    for (i, p) in pkts.iter_mut().enumerate() {
        p.pts = Some(100 + i as i64 * 3);
        p.duration = 3;
        p.time_base = Rational::new(1, 90000);
    }
    let mut expect: Option<Vec<Vec<u8>>> = None;
    for o in [
        vec![],
        vec![("threads", "1")],
        vec![("thread_type", "frame")],
        vec![("thread_type", "frame"), ("threads", "3")],
        vec![("thread_type", "slice"), ("threads", "2")],
    ] {
        let mut dec = make_decoder(&o);
        if !o.iter().any(|(_, v)| *v == "frame") {
            // no delay: one frame out per packet in
            dec.send_packet(&pkts[0]).unwrap();
            assert!(dec.receive_frame().is_ok());
            assert!(matches!(dec.receive_frame(), Err(Error::Again)));
        }
        let out = decode_all(dec.as_mut(), &pkts);
        assert_eq!(out.len(), pkts.len(), "{o:?}");
        for (i, f) in out.iter().enumerate() {
            assert_eq!(f.pts, Some(100 + i as i64 * 3));
            assert_eq!(f.duration, 3);
            assert_eq!(f.time_base.den, 90000);
            assert_eq!(f.format, PixelFormat::Yuv422p);
        }
        let bytes: Vec<Vec<u8>> = out.iter().map(|f| f.to_packed_bytes()).collect();
        match &expect {
            None => expect = Some(bytes),
            Some(e) => assert!(e == &bytes, "{o:?} decoded differently"),
        }
        assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
        dec.reset();
        dec.send_packet(&pkts[3]).unwrap();
        dec.flush().unwrap();
        assert!(dec.receive_frame().is_ok());
    }
}

#[test]
fn limited_range_input_is_expanded() {
    // Flat limited-range picture: Y=16 (black) / 235 (white), chroma 128.
    for (y, want) in [(16u8, 0i32), (235, 255), (126, 128)] {
        let mut f = VideoFrame::new(PixelFormat::Yuv420p, 32, 32);
        f.color.range = ColorRange::Limited;
        f.planes[0].data.fill(y);
        f.planes[1].data.fill(240);
        f.planes[2].data.fill(16);
        let d = decode(&encode(&f, 95).unwrap()).unwrap();
        assert!((d.planes[0].data[5] as i32 - want).abs() <= 1, "luma {} -> {}", y, d.planes[0].data[5]);
        assert!(d.planes[1].data[3] >= 254);
        assert!(d.planes[2].data[3] <= 1);
        // the same samples flagged as full range are stored untouched
        f.color.range = ColorRange::Full;
        let d = decode(&encode(&f, 95).unwrap()).unwrap();
        assert!((d.planes[0].data[5] as i32 - y as i32).abs() <= 1);
        assert!((d.planes[1].data[3] as i32 - 240).abs() <= 1);
    }
}

#[test]
fn encode_accepts_other_pixel_formats() {
    let mut rgb = VideoFrame::new(PixelFormat::Rgb24, 40, 24);
    for (i, px) in rgb.planes[0].data.chunks_exact_mut(3).enumerate() {
        px.copy_from_slice(&[(i * 5 % 256) as u8, 200, 30]);
    }
    let d = decode(&encode(&rgb, 92).unwrap()).unwrap();
    assert_eq!((d.format, d.width, d.height), (PixelFormat::Yuv444p, 40, 24));
    let nv12 = VideoFrame::black(PixelFormat::Nv12, 32, 16);
    let d = decode(&encode(&nv12, 80).unwrap()).unwrap();
    assert_eq!(d.format, PixelFormat::Yuv420p);
    // sample aspect ratio survives through JFIF
    let mut f = picture(PixelFormat::Yuv420p, 32, 32, 0);
    f.sar = Rational::new(16, 11);
    let d = decode(&encode(&f, 80).unwrap()).unwrap();
    assert_eq!((d.sar.num, d.sar.den), (16, 11));
}

#[test]
fn encoder_rejects_bad_options_and_input() {
    let reg = registry();
    let desc = reg.encoder(CodecId::Mjpeg).unwrap();
    assert_eq!(desc.pix_fmts[0], PixelFormat::Yuv420p);
    for (k, v) in [("quality", "0"), ("quality", "101"), ("huffman", "nope"), ("q", "abc"), ("thread_type", "x")] {
        let mut cfg = EncoderConfig::new(
            CodecParameters::video(CodecId::Mjpeg, 16, 16, PixelFormat::Yuv420p),
            Rational::new(1, 25),
        );
        cfg.options.set(k, v);
        assert!((desc.encoder.unwrap())(&cfg).is_err(), "{k}={v} accepted");
    }
    // a frame whose planes are too small must be refused, not crash
    let mut f = picture(PixelFormat::Yuv420p, 64, 64, 0);
    f.planes[1].data.truncate(10);
    assert!(encode(&f, 80).is_err());
    let mut f = picture(PixelFormat::Yuv420p, 64, 64, 0);
    f.width = 0;
    assert!(encode(&f, 80).is_err());
}

// ---------------------------------------------------------------------------------------
// decoder features (fixtures made with libjpeg's cjpeg / jpegtran and Pillow)

macro_rules! fixture {
    ($name:literal) => {
        include_bytes!(concat!("data/", $name)).as_slice()
    };
}

#[test]
fn lossless_transcodes_decode_bit_identically() {
    // jpegtran rewrites the same quantised coefficients: every variant must give the
    // exact same picture as the baseline file.
    let base = decode(fixture!("base420.jpg")).unwrap();
    assert_eq!((base.format, base.width, base.height), (PixelFormat::Yuv420p, 60, 44));
    for (name, data) in [
        ("progressive", fixture!("prog420.jpg")),
        ("restart 1 row", fixture!("rst420.jpg")),
        ("restart 3 blocks", fixture!("rst3b420.jpg")),
        ("progressive + restart", fixture!("progrst420.jpg")),
        ("non-interleaved", fixture!("nonint420.jpg")),
    ] {
        let d = decode(data).unwrap();
        assert_eq!(d.format, base.format, "{name}");
        assert_eq!(d.to_packed_bytes(), base.to_packed_bytes(), "{name}");
    }
    assert!(probe_info(fixture!("prog420.jpg")).unwrap().progressive);
    let g = decode(fixture!("gray.jpg")).unwrap();
    let gp = decode(fixture!("grayprog.jpg")).unwrap();
    assert_eq!(g.format, PixelFormat::Gray8);
    assert_eq!(g.to_packed_bytes(), gp.to_packed_bytes());
    let big = decode(fixture!("big.jpg")).unwrap();
    let big_rst = decode(fixture!("big_rst.jpg")).unwrap();
    assert_eq!(big.to_packed_bytes(), big_rst.to_packed_bytes());
}

#[test]
fn subsamplings_and_colour_spaces() {
    for (data, fmt) in [
        (fixture!("base444.jpg"), PixelFormat::Yuv444p),
        (fixture!("base422.jpg"), PixelFormat::Yuv422p),
        (fixture!("base440.jpg"), PixelFormat::Yuv440p),
        (fixture!("base411.jpg"), PixelFormat::Yuv411p),
        (fixture!("base420.jpg"), PixelFormat::Yuv420p),
        (fixture!("weird.jpg"), PixelFormat::Yuv444p),
        (fixture!("rgb.jpg"), PixelFormat::Gbrp),
        (fixture!("cmyk.jpg"), PixelFormat::Gbrp),
        (fixture!("gray.jpg"), PixelFormat::Gray8),
        (fixture!("exif_thumb.jpg"), PixelFormat::Yuv420p),
    ] {
        let f = decode(data).unwrap();
        assert_eq!((f.format, f.width, f.height), (fmt, 60, 44));
        assert_eq!(probe_info(data).unwrap().pix_fmt, fmt);
        assert_eq!(f.color.range, ColorRange::Full);
    }
    // All fixtures show the same picture: luma of the YUV variants must agree closely,
    // and the RGB / CMYK decodes must agree with each other.
    let y444 = decode(fixture!("base444.jpg")).unwrap();
    for data in [fixture!("base422.jpg"), fixture!("base440.jpg"), fixture!("base411.jpg"), fixture!("weird.jpg")] {
        let f = decode(data).unwrap();
        let (a, b) = (&y444.planes[0], &f.planes[0]);
        let mut worst = 0i32;
        for y in 0..44 {
            for x in 0..60 {
                worst = worst.max((a.data[y * a.stride + x] as i32 - b.data[y * b.stride + x] as i32).abs());
            }
        }
        assert!(worst <= 12, "luma differs by {worst}");
    }
    let rgb = decode(fixture!("rgb.jpg")).unwrap();
    let cmyk = decode(fixture!("cmyk.jpg")).unwrap();
    assert!(psnr(&rgb, &cmyk) > 30.0, "cmyk vs rgb psnr {:.1}", psnr(&rgb, &cmyk));
}

#[test]
fn unsupported_variants_are_reported() {
    assert!(matches!(decode(fixture!("arith420.jpg")), Err(Error::Unsupported(_))));
    assert!(matches!(decode(fixture!("p12.jpg")), Err(Error::Unsupported(_))));
    assert!(decode(b"").is_err());
    assert!(decode(b"not a jpeg at all").is_err());
    assert!(decode(&[0xFF, 0xD8, 0xFF, 0xD9]).is_err());
}

#[test]
fn avi_style_stream_without_huffman_tables() {
    // Encode with the standard tables, then strip the DHT segment like AVI MJPEG does.
    for &fmt in &FORMATS {
        let src = picture(fmt, 96, 80, 4);
        let mut o = EncodeOptions::from_qscale(3.0);
        o.optimal_huffman = false;
        let jpg = encode_with(&src, &o).unwrap();
        let at = jpg.windows(2).position(|w| w == [0xFF, 0xC4]).expect("DHT present");
        let len = u16::from_be_bytes([jpg[at + 2], jpg[at + 3]]) as usize;
        let mut stripped = jpg[..at].to_vec();
        stripped.extend_from_slice(&jpg[at + 2 + len..]);
        assert!(!stripped.windows(2).any(|w| w == [0xFF, 0xC4]));
        assert_eq!(decode(&stripped).unwrap().to_packed_bytes(), decode(&jpg).unwrap().to_packed_bytes());
    }
}

#[test]
fn tables_from_extradata() {
    // Abbreviated format: tables in the extradata, pictures without DQT / DHT.
    let src = picture(PixelFormat::Yuv420p, 64, 48, 6);
    let jpg = encode(&src, 85).unwrap();
    let mut tables = vec![0xFF, 0xD8];
    let mut picture_only = vec![0xFF, 0xD8];
    let mut pos = 2;
    while pos + 4 <= jpg.len() {
        let m = jpg[pos + 1];
        let len = u16::from_be_bytes([jpg[pos + 2], jpg[pos + 3]]) as usize;
        if m == 0xDA {
            picture_only.extend_from_slice(&jpg[pos..]);
            break;
        }
        let seg = &jpg[pos..pos + 2 + len];
        if m == 0xDB || m == 0xC4 {
            tables.extend_from_slice(seg);
        } else {
            picture_only.extend_from_slice(seg);
        }
        pos += 2 + len;
    }
    tables.extend_from_slice(&[0xFF, 0xD9]);
    assert!(decode(&picture_only).is_err(), "must fail without quantisation tables");
    let mut params = CodecParameters::new(CodecId::Mjpeg);
    params.extradata = tables;
    let mut dec = registry().make_decoder(&params, &Options::new()).unwrap();
    let out = decode_all(dec.as_mut(), &[Packet::new(0, picture_only)]);
    assert_eq!(out[0].to_packed_bytes(), decode(&jpg).unwrap().to_packed_bytes());
}

#[test]
fn leading_garbage_and_trailing_data_are_tolerated() {
    let jpg = encode(&picture(PixelFormat::Yuv420p, 48, 48, 1), 80).unwrap();
    let want = decode(&jpg).unwrap().to_packed_bytes();
    let mut noisy = b"\x00\x01garbage\xff\xfe".to_vec();
    noisy.extend_from_slice(&jpg);
    noisy.extend_from_slice(b"trailing bytes \xff\xd8 more");
    assert_eq!(decode(&noisy).unwrap().to_packed_bytes(), want);
}

fn lcg(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 33) as u32
}

#[test]
fn truncated_and_corrupt_data_never_panics() {
    let mut inputs: Vec<Vec<u8>> = vec![
        fixture!("base420.jpg").to_vec(),
        fixture!("prog420.jpg").to_vec(),
        fixture!("progrst420.jpg").to_vec(),
        fixture!("rst3b420.jpg").to_vec(),
        fixture!("nonint420.jpg").to_vec(),
        fixture!("cmyk.jpg").to_vec(),
        fixture!("weird.jpg").to_vec(),
        fixture!("big_rst.jpg").to_vec(),
        fixture!("arith420.jpg").to_vec(),
    ];
    let mut o = EncodeOptions::from_qscale(5.0);
    o.restart_rows = 1;
    inputs.push(encode_with(&picture(PixelFormat::Yuv420p, 640, 480, 8), &o).unwrap());
    let mut st = 0x1234_5678u64;
    for data in &inputs {
        // every truncation point (stride for the big one)
        let step = (data.len() / 700).max(1);
        for cut in (0..data.len()).step_by(step) {
            if let Ok(f) = decode(&data[..cut]) {
                assert!(f.width > 0 && f.height > 0);
                assert_eq!(f.planes.len(), f.format.desc().planes as usize);
            }
        }
        // random corruption: byte flips, inserted markers, zero runs
        for round in 0..400 {
            let mut bad = data.clone();
            let n = 1 + lcg(&mut st) % 6;
            for _ in 0..n {
                let at = lcg(&mut st) as usize % bad.len();
                match round % 4 {
                    0 => bad[at] ^= 1 << (lcg(&mut st) % 8),
                    1 => bad[at] = lcg(&mut st) as u8,
                    2 => bad[at] = 0xFF,
                    _ => {
                        let end = (at + 1 + lcg(&mut st) as usize % 40).min(bad.len());
                        bad[at..end].fill(0);
                    }
                }
            }
            if let Ok(f) = decode(&bad) {
                for (i, p) in f.planes.iter().enumerate() {
                    assert!(
                        p.data.len()
                            >= p.stride * (f.format.plane_height(i, f.height) - 1) + f.format.plane_width(i, f.width)
                    );
                }
            }
            let _ = probe_info(&bad);
        }
    }
    // a truncated picture still yields the part that was decodable
    let whole = fixture!("big.jpg");
    let part = decode(&whole[..whole.len() * 2 / 3]).unwrap();
    let full = decode(whole).unwrap();
    assert_eq!(part.planes[0].data[..156 * 16], full.planes[0].data[..156 * 16]);
}

#[test]
fn absurd_headers_are_rejected_cheaply() {
    // 65535 x 65535 claimed by a tiny file: must fail without allocating gigabytes.
    let mut jpg = encode(&picture(PixelFormat::Yuv420p, 16, 16, 0), 50).unwrap();
    let at = jpg.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    jpg[at + 5..at + 9].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(decode(&jpg).is_err());
}

// ---------------------------------------------------------------------------------------
// formats

fn mux(format: &str, packets: &[Packet], o: &Options) -> Vec<u8> {
    let reg = registry();
    let desc = reg.muxer_by_name(format).unwrap();
    // Unique per call: tests run in parallel and must not share (and delete) a directory.
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("fffmpeg-jpeg-test-{}-{}-{}", std::process::id(), format, seq));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("out.bin");
    {
        let out = Output::create(path.to_str().unwrap()).unwrap();
        let mut m: Box<dyn Muxer> = (desc.muxer.unwrap())(out, o).unwrap();
        let stream =
            Stream::new(0, CodecParameters::video(CodecId::Mjpeg, 64, 48, PixelFormat::Yuv420p), Rational::new(1, 25));
        m.write_header(&[stream], &Options::new()).unwrap();
        for p in packets {
            m.write_packet(p).unwrap();
        }
        m.write_trailer().unwrap();
    }
    let data = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    data
}

fn demux(data: Vec<u8>, o: &Options) -> (Box<dyn Demuxer>, Vec<Packet>) {
    let reg = registry();
    let desc = reg.demuxer_by_name("mjpeg").unwrap();
    let mut d = (desc.demuxer.unwrap())(Input::from_memory(data, "test.mjpeg"), o).unwrap();
    let mut pkts = Vec::new();
    loop {
        match d.read_packet() {
            Ok(p) => pkts.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    }
    (d, pkts)
}

fn sample_packets(n: u32) -> Vec<Packet> {
    (0..n)
        .map(|i| {
            let mut o = EncodeOptions::from_qscale(2.0 + i as f32);
            o.restart_rows = (i % 2) as usize;
            Packet::new(0, encode_with(&picture(PixelFormat::Yuv420p, 64, 48, i), &o).unwrap())
        })
        .collect()
}

#[test]
fn mjpeg_mux_demux_roundtrip() {
    let pkts = sample_packets(9);
    let stream = mux("mjpeg", &pkts, &Options::new());
    assert_eq!(stream.len(), pkts.iter().map(|p| p.data.len()).sum::<usize>());
    let (d, got) = demux(stream.clone(), &Options::new());
    let s = &d.streams()[0];
    assert_eq!(s.params.codec_id, CodecId::Mjpeg);
    assert_eq!((s.params.width, s.params.height), (64, 48));
    assert_eq!(s.params.pix_fmt, Some(PixelFormat::Yuv420p));
    assert_eq!((s.params.frame_rate.num, s.params.frame_rate.den), (25, 1));
    assert_eq!((s.time_base.num, s.time_base.den), (1, 25));
    assert_eq!(got.len(), pkts.len());
    let mut pos = 0u64;
    for (i, (a, b)) in got.iter().zip(pkts.iter()).enumerate() {
        assert_eq!(a.data, b.data, "packet {i}");
        assert_eq!(a.pts, Some(i as i64));
        assert_eq!(a.duration, 1);
        assert!(a.key);
        assert_eq!(a.pos, Some(pos));
        assert_eq!((a.time_base.num, a.time_base.den), (1, 25));
        pos += b.data.len() as u64;
    }
    // frame rate option
    let (d, got) = demux(stream.clone(), &opts(&[("framerate", "30000/1001")]));
    assert_eq!((d.streams()[0].time_base.num, d.streams()[0].time_base.den), (1001, 30000));
    assert_eq!(got.len(), 9);
    assert!(registry().demuxer_by_name("mjpeg").unwrap().demuxer.unwrap()(
        Input::from_memory(stream.clone(), "x"),
        &opts(&[("framerate", "0")])
    )
    .is_err());
    // seeking: 0.2 s at 25 fps = frame 5
    let (mut d, _) = demux(stream, &Options::new());
    d.seek(200_000).unwrap();
    let p = d.read_packet().unwrap();
    assert_eq!(p.pts, Some(5));
    assert_eq!(p.data, pkts[5].data);
    d.seek(0).unwrap();
    assert_eq!(d.read_packet().unwrap().data, pkts[0].data);
}

#[test]
fn demuxer_handles_garbage_thumbnails_and_truncation() {
    let pkts = sample_packets(4);
    // A picture with an embedded JPEG thumbnail inside APP1 must not be split.
    let thumb = &pkts[3].data;
    let mut with_thumb = vec![0xFF, 0xD8, 0xFF, 0xE1];
    with_thumb.extend_from_slice(&((thumb.len() + 8) as u16).to_be_bytes());
    with_thumb.extend_from_slice(b"Exif\0\0");
    with_thumb.extend_from_slice(thumb);
    with_thumb.extend_from_slice(&pkts[0].data[2..]);
    let mut stream = b"junk before".to_vec();
    stream.extend_from_slice(&pkts[1].data);
    stream.extend_from_slice(b"\x00\x00junk between \xff");
    stream.extend_from_slice(&with_thumb);
    stream.extend_from_slice(&pkts[2].data);
    let cut = pkts[3].data.len() / 2;
    stream.extend_from_slice(&pkts[3].data[..cut]); // truncated last picture
    let (_, got) = demux(stream, &Options::new());
    assert_eq!(got.len(), 4);
    assert_eq!(got[0].data, pkts[1].data);
    assert_eq!(got[1].data, with_thumb);
    assert_eq!(got[2].data, pkts[2].data);
    assert_eq!(got[3].data, &pkts[3].data[..cut]);
    assert_eq!(decode(&got[1].data).unwrap().to_packed_bytes(), decode(&pkts[0].data).unwrap().to_packed_bytes());
    assert!(decode(&got[3].data).is_ok(), "the truncated tail is still decodable");
    // no picture at all
    let reg = registry();
    let open = reg.demuxer_by_name("mjpeg").unwrap().demuxer.unwrap();
    assert!(open(Input::from_memory(b"no pictures here".to_vec(), "x"), &Options::new()).is_err());
    assert!(open(Input::from_memory(Vec::new(), "x"), &Options::new()).is_err());
}

#[test]
fn demuxer_splits_large_stream_across_read_chunks() {
    // Pictures larger than the read chunk, so markers straddle buffer refills.
    let big: Vec<Packet> = (0..5)
        .map(|i| {
            Packet::new(
                0,
                encode_with(&picture(PixelFormat::Yuv444p, 1024, 768, i), &EncodeOptions::from_qscale(1.0)).unwrap(),
            )
        })
        .collect();
    assert!(big[0].data.len() > 150_000);
    let stream = mux("mjpeg", &big, &Options::new());
    let (_, got) = demux(stream, &Options::new());
    assert_eq!(got.len(), big.len());
    for (a, b) in got.iter().zip(big.iter()) {
        assert!(a.data == b.data);
    }
}

#[test]
fn mpjpeg_muxer_layout() {
    let pkts = sample_packets(2);
    let out = mux("mpjpeg", &pkts, &Options::new());
    let mut want = b"--ffmpeg\r\n".to_vec();
    for p in &pkts {
        want.extend_from_slice(
            format!("Content-type: image/jpeg\r\nContent-length: {}\r\n\r\n", p.data.len()).as_bytes(),
        );
        want.extend_from_slice(&p.data);
        want.extend_from_slice(b"\r\n--ffmpeg\r\n");
    }
    assert!(out == want);
    let out = mux("mpjpeg", &pkts[..1], &opts(&[("boundary_tag", "frame")]));
    assert!(out.starts_with(b"--frame\r\nContent-type: image/jpeg\r\n"));
    assert!(out.ends_with(b"\r\n--frame\r\n"));
}

#[test]
fn registration_and_probe() {
    let reg = registry();
    assert!(reg.decoder(CodecId::Mjpeg).is_some());
    assert!(reg.encoder_by_name("mjpeg").is_some());
    assert_eq!(reg.muxer_for_filename("out.mjpeg").unwrap().name, "mjpeg");
    assert_eq!(reg.muxer_for_filename("out.mjpg").unwrap().name, "mjpeg");
    assert!(reg.muxer_by_name("mpjpeg").is_some());
    assert!(reg.demuxer_by_name("mpjpeg").is_none());
    assert!(reg.muxer_for_filename("out.jpg").is_none(), "single images belong to image2");
    let pkts = sample_packets(3);
    let stream = mux("mjpeg", &pkts, &Options::new());
    let (f, score) = reg.probe(&ProbeData { buf: &stream, filename: "clip.mjpeg" }).unwrap();
    assert_eq!(f.name, "mjpeg");
    assert!(score >= 99);
    let (_, score) = reg.probe(&ProbeData { buf: &stream, filename: "clip.bin" }).unwrap();
    assert!(score > 50, "a multi-picture stream is recognised by content");
    let (_, score) = reg.probe(&ProbeData { buf: &pkts[0].data, filename: "single.jpg" }).unwrap();
    assert!(score < 25, "a single picture is left to the image2 demuxer (score {score})");
    assert!(reg.probe(&ProbeData { buf: b"RIFF....AVI ", filename: "x.avi" }).is_none());
    // muxers refuse foreign streams
    let m = reg.muxer_by_name("mjpeg").unwrap().muxer.unwrap();
    let mut mx = m(Output::memory(), &Options::new()).unwrap();
    let h264 =
        Stream::new(0, CodecParameters::video(CodecId::H264, 16, 16, PixelFormat::Yuv420p), Rational::new(1, 25));
    assert!(mx.write_header(&[h264], &Options::new()).is_err());
}

// ---------------------------------------------------------------------------------------
// interoperability with the system ffmpeg (skipped when it is not installed)

fn have(tool: &str) -> bool {
    std::process::Command::new(tool).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

struct TempDir(std::path::PathBuf);
impl TempDir {
    fn new(tag: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("fffmpeg-jpeg-{}-{}", tag, std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ffmpeg(args: &[&str]) -> bool {
    std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-y"])
        .args(args)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn ff_name(fmt: PixelFormat) -> &'static str {
    match fmt {
        PixelFormat::Yuv420p => "yuvj420p",
        PixelFormat::Yuv422p => "yuvj422p",
        PixelFormat::Yuv444p => "yuvj444p",
        PixelFormat::Yuv440p => "yuvj440p",
        PixelFormat::Yuv411p => "yuvj411p",
        PixelFormat::Gray8 => "gray",
        PixelFormat::Gbrp => "gbrp",
        _ => "unknown",
    }
}

#[test]
fn ffmpeg_decodes_our_pictures_identically() {
    if !have("ffmpeg") {
        eprintln!("ffmpeg not found - skipping");
        return;
    }
    let tmp = TempDir::new("enc");
    for &fmt in &FORMATS {
        for (i, o) in [EncodeOptions::from_qscale(2.0), EncodeOptions::from_quality(75.0), {
            let mut o = EncodeOptions::from_qscale(6.0);
            o.optimal_huffman = false;
            o.restart_rows = 2;
            o
        }]
        .iter()
        .enumerate()
        {
            let (w, h) = (331, 217);
            let src = picture(fmt, w, h, i as u32);
            let jpg = encode_with(&src, o).unwrap();
            let (jp, raw) = (tmp.path("x.jpg"), tmp.path("x.raw"));
            std::fs::write(&jp, &jpg).unwrap();
            assert!(
                ffmpeg(&["-i", &jp, "-f", "rawvideo", "-pix_fmt", ff_name(fmt), &raw]),
                "ffmpeg rejected our {fmt} jpeg"
            );
            let theirs = VideoFrame::from_packed_bytes(fmt, w, h, &std::fs::read(&raw).unwrap()).unwrap();
            let ours = decode(&jpg).unwrap();
            assert!(
                max_diff(&theirs, &ours) <= 2,
                "{fmt} variant {i}: decoders disagree by {}",
                max_diff(&theirs, &ours)
            );
            assert!(psnr(&src, &theirs) > 33.0);
        }
    }
}

#[test]
fn we_decode_ffmpeg_and_libjpeg_pictures_like_ffmpeg() {
    if !have("ffmpeg") {
        eprintln!("ffmpeg not found - skipping");
        return;
    }
    let tmp = TempDir::new("dec");
    // pictures encoded by ffmpeg itself
    for (pix, q, size) in [
        ("yuvj420p", "2", "352x288"),
        ("yuvj422p", "5", "321x243"),
        ("yuvj444p", "9", "200x120"),
        ("gray", "3", "129x65"),
    ] {
        let jp = tmp.path("f.jpg");
        let src = format!("testsrc2=s={size}");
        assert!(ffmpeg(&["-f", "lavfi", "-i", &src, "-frames:v", "1", "-pix_fmt", pix, "-q:v", q, &jp]));
        // (ffmpeg's encoder stores gray input as 4:4:4, so take the format from the file)
        let data = std::fs::read(&jp).unwrap();
        let fmt = decode(&data).unwrap().format;
        if pix != "gray" {
            assert_eq!(ff_name(fmt), pix);
        }
        check_against_ffmpeg(&tmp, &data, ff_name(fmt));
    }
    // libjpeg / Pillow fixtures, including progressive and odd samplings
    for (data, name) in [
        (fixture!("base420.jpg"), "base420"),
        (fixture!("prog420.jpg"), "prog420"),
        (fixture!("progrst420.jpg"), "progrst420"),
        (fixture!("base411.jpg"), "base411"),
        (fixture!("base440.jpg"), "base440"),
        (fixture!("base422.jpg"), "base422"),
        (fixture!("base444.jpg"), "base444"),
        (fixture!("rgb.jpg"), "rgb"),
        (fixture!("grayprog.jpg"), "grayprog"),
        (fixture!("big_rst.jpg"), "big_rst"),
    ] {
        let f = decode(data).unwrap();
        check_against_ffmpeg(&tmp, data, ff_name(f.format));
        let _ = name;
    }
}

fn check_against_ffmpeg(tmp: &TempDir, jpg: &[u8], pix: &str) {
    let (jp, raw) = (tmp.path("c.jpg"), tmp.path("c.raw"));
    std::fs::write(&jp, jpg).unwrap();
    assert!(ffmpeg(&["-i", &jp, "-f", "rawvideo", "-pix_fmt", pix, &raw]));
    let ours = decode(jpg).unwrap();
    assert_eq!(ff_name(ours.format), pix);
    let theirs =
        VideoFrame::from_packed_bytes(ours.format, ours.width, ours.height, &std::fs::read(&raw).unwrap()).unwrap();
    let (a, b) = (theirs.to_packed_bytes(), ours.to_packed_bytes());
    let worst = a.iter().zip(b.iter()).map(|(p, q)| (*p as i32 - *q as i32).abs()).max().unwrap();
    let mean = a.iter().zip(b.iter()).map(|(p, q)| (*p as f64 - *q as f64).abs()).sum::<f64>() / a.len() as f64;
    assert!(worst <= 2, "max difference to ffmpeg {worst}");
    assert!(mean < 0.6, "mean difference to ffmpeg {mean}");
}

#[test]
fn ffmpeg_reads_our_mjpeg_stream_and_we_read_theirs() {
    if !have("ffmpeg") || !have("ffprobe") {
        eprintln!("ffmpeg / ffprobe not found - skipping");
        return;
    }
    let tmp = TempDir::new("fmt");
    // ours -> ffprobe
    let frames: Vec<VideoFrame> = (0..12).map(|i| picture(PixelFormat::Yuv420p, 320, 240, i)).collect();
    let mut enc = make_encoder(PixelFormat::Yuv420p, 320, 240, 0, &[("q", "4")]);
    let pkts = encode_all(enc.as_mut(), &frames);
    let path = tmp.path("ours.mjpeg");
    std::fs::write(&path, mux("mjpeg", &pkts, &Options::new())).unwrap();
    let out = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,nb_read_frames,pix_fmt",
            "-of",
            "csv=p=0",
            &path,
        ])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(text, "mjpeg,320,240,yuvj420p,12", "ffprobe says: {text}");
    // mpjpeg -> ffmpeg's mpjpeg demuxer
    let mp = tmp.path("ours.mpjpeg");
    std::fs::write(&mp, mux("mpjpeg", &pkts, &Options::new())).unwrap();
    let out = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-f",
            "mpjpeg",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,nb_read_frames",
            "-of",
            "csv=p=0",
            &mp,
        ])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "mjpeg,12");
    // theirs -> our demuxer + decoder, compared with ffmpeg's own decode
    let theirs = tmp.path("theirs.mjpeg");
    let raw = tmp.path("theirs.yuv");
    assert!(ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=320x240:r=10",
        "-frames:v",
        "8",
        "-pix_fmt",
        "yuvj420p",
        "-q:v",
        "3",
        "-f",
        "mjpeg",
        &theirs
    ]));
    assert!(ffmpeg(&["-i", &theirs, "-f", "rawvideo", "-pix_fmt", "yuvj420p", &raw]));
    let (d, got) = demux(std::fs::read(&theirs).unwrap(), &opts(&[("framerate", "10")]));
    assert_eq!(got.len(), 8);
    assert_eq!((d.streams()[0].params.width, d.streams()[0].params.height), (320, 240));
    let mut dec = make_decoder(&[("thread_type", "frame")]);
    let frames = decode_all(dec.as_mut(), &got);
    let reference = std::fs::read(&raw).unwrap();
    let size = PixelFormat::Yuv420p.image_size(320, 240);
    assert_eq!(reference.len(), 8 * size);
    for (i, f) in frames.iter().enumerate() {
        let want = VideoFrame::from_packed_bytes(PixelFormat::Yuv420p, 320, 240, &reference[i * size..(i + 1) * size])
            .unwrap();
        assert!(max_diff(&want, f) <= 2, "frame {i}");
    }
}

#[test]
fn same_size_and_quality_as_ffmpeg_at_equal_qscale() {
    if !have("ffmpeg") {
        eprintln!("ffmpeg not found - skipping");
        return;
    }
    let tmp = TempDir::new("rd");
    let (w, h) = (640usize, 480usize);
    let raw = tmp.path("src.yuv");
    assert!(ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=640x480",
        "-frames:v",
        "1",
        "-pix_fmt",
        "yuvj420p",
        "-f",
        "rawvideo",
        &raw
    ]));
    let mut src = VideoFrame::from_packed_bytes(PixelFormat::Yuv420p, w, h, &std::fs::read(&raw).unwrap()).unwrap();
    src.color.range = ColorRange::Full;
    for q in ["2", "5", "12"] {
        let jp = tmp.path("ff.jpg");
        assert!(ffmpeg(&[
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuvj420p",
            "-s",
            "640x480",
            "-i",
            &raw,
            "-frames:v",
            "1",
            "-c:v",
            "mjpeg",
            "-q:v",
            q,
            &jp
        ]));
        let theirs = std::fs::read(&jp).unwrap();
        let ours = encode_with(&src, &EncodeOptions::from_qscale(q.parse().unwrap())).unwrap();
        let p_theirs = psnr(&src, &decode(&theirs).unwrap());
        let p_ours = psnr(&src, &decode(&ours).unwrap());
        let ratio = ours.len() as f64 / theirs.len() as f64;
        assert!(ratio < 1.03, "q={q}: ours {} bytes vs ffmpeg {} bytes", ours.len(), theirs.len());
        assert!(p_ours > p_theirs - 0.25, "q={q}: ours {p_ours:.2} dB vs ffmpeg {p_theirs:.2} dB");
    }
}
