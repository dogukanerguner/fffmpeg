//! What the encoder writes, read by the decoder.
use fffmpeg_core::{
    fourcc, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Frame, Options, Packet, PixelFormat, Rational,
    VideoFrame,
};
use fffmpeg_prores::{Kind, ProResDecoder, ProResEncoder};

/// A picture with smooth parts, edges and noise.
fn picture(format: PixelFormat, w: usize, h: usize, seed: u32) -> VideoFrame {
    let mut f = VideoFrame::new(format, w, h);
    let mut x = seed.wrapping_mul(0x9e37_79b9) | 1;
    for (i, p) in f.planes.iter_mut().enumerate() {
        let (pw, ph, stride) = (format.plane_width(i, w), format.plane_height(i, h), p.stride);
        let data = p.data.to_mut();
        for y in 0..ph {
            for k in 0..pw {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let v = match (i, (k / 40 + y / 24) % 4) {
                    (3, 0) => 0,
                    (3, 1) => 1023,
                    (_, 0) => (k * 3 + y * 2 + 100) % 800 + 64,
                    (_, 1) => 200 + (x >> 27) as usize,
                    (_, 2) => 700 + 100 * i,
                    _ => 64 + (k + y) % 800,
                } as u16;
                data[y * stride + 2 * k..][..2].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    f
}

fn encode(kind: Kind, frames: &[VideoFrame], threads: usize, options: &[(&str, &str)]) -> Vec<Packet> {
    let f = &frames[0];
    let params = CodecParameters::video(CodecId::ProRes, f.width, f.height, f.format);
    let mut cfg = EncoderConfig::new(params, Rational::new(1, 25));
    cfg.threads = threads;
    options.iter().for_each(|(k, v)| cfg.options.set(*k, *v));
    let mut e = ProResEncoder::new(kind, &cfg).expect("encoder");
    let mut out = Vec::new();
    for f in frames {
        e.send_frame(&Frame::Video(f.clone())).expect("encode");
        while let Ok(p) = e.receive_packet() {
            out.push(p);
        }
    }
    e.flush().expect("flush");
    while let Ok(p) = e.receive_packet() {
        out.push(p);
    }
    out
}

fn decode(p: &Packet, tag: &[u8; 4]) -> VideoFrame {
    let mut params = CodecParameters::video(CodecId::ProRes, 0, 0, PixelFormat::Yuv422p10le);
    params.codec_tag = fourcc(tag);
    let mut d = ProResDecoder::new(&params, &Options::new()).expect("decoder");
    d.send_packet(p).expect("decode");
    match d.receive_frame() {
        Ok(Frame::Video(f)) => f,
        _ => panic!("no picture"),
    }
}

fn samples(f: &VideoFrame, plane: usize) -> Vec<u16> {
    let (w, h) = (f.format.plane_width(plane, f.width), f.format.plane_height(plane, f.height));
    let p = &f.planes[plane];
    (0..h)
        .flat_map(|y| p.data[y * p.stride..][..2 * w].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

fn psnr(a: &VideoFrame, b: &VideoFrame, plane: usize) -> f64 {
    let (a, b) = (samples(a, plane), samples(b, plane));
    assert_eq!(a.len(), b.len());
    let sum: f64 = a.iter().zip(&b).map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2)).sum();
    10.0 * (1023.0f64.powi(2) * a.len() as f64 / sum.max(1e-9)).log10()
}

const TAGS: [&[u8; 4]; 6] = [b"apco", b"apcs", b"apcn", b"apch", b"ap4h", b"ap4x"];

#[test]
fn all_profiles_and_sizes() {
    for (w, h) in [(176, 144), (1, 1), (33, 17), (50, 100), (250, 2)] {
        for format in [PixelFormat::Yuv422p10le, PixelFormat::Yuv444p10le] {
            let f = picture(format, w, h, 1);
            let mut last = 0.0;
            for (profile, least) in [30.0, 34.0, 37.0, 40.0, 40.0, 40.0].into_iter().enumerate() {
                for flags in ["", "+ildct"] {
                    let p = encode(Kind::Ks, &[f.clone()], 1, &[("profile", &profile.to_string()), ("flags", flags)]);
                    let d = decode(&p[0], TAGS[0]);
                    assert_eq!((d.format, d.width, d.height), (format, w, h));
                    let db = psnr(&f, &d, 0);
                    assert!((w, h) != (176, 144) || db > least, "{w}x{h} {format} {profile} {flags}: {db:.1} dB");
                    last = db;
                }
            }
            assert!(last > 30.0, "{w}x{h} {format}: {last:.1} dB");
        }
    }
}

#[test]
fn alpha_is_kept() {
    for (w, h) in [(176, 144), (35, 31)] {
        for (flags, bits) in [("", "16"), ("+ildct", "16"), ("", "8"), ("", "0")] {
            let f = picture(PixelFormat::Yuva444p10le, w, h, 2);
            let p = encode(Kind::Ks, &[f.clone()], 1, &[("alpha_bits", bits), ("flags", flags)]);
            let d = decode(&p[0], b"apch");
            match bits {
                "0" => assert_eq!(d.format, PixelFormat::Yuv444p10le),
                "16" => assert_eq!(samples(&f, 3), samples(&d, 3)),
                _ => {
                    for (a, b) in samples(&f, 3).iter().zip(samples(&d, 3)) {
                        assert_eq!(a >> 2, b >> 2);
                    }
                }
            }
        }
    }
}

#[test]
fn threads_change_nothing() {
    for kind in [Kind::Ks, Kind::Prores, Kind::Aw] {
        let frames: Vec<_> = (0..7).map(|i| picture(PixelFormat::Yuv422p10le, 320, 180, i + 3)).collect();
        let one = encode(kind, &frames, 1, &[]);
        assert_eq!(one.len(), 7);
        for threads in [0, 3] {
            let many = encode(kind, &frames, threads, &[]);
            assert!(one.iter().map(|p| &p.data).eq(many.iter().map(|p| &p.data)));
        }
    }
}

#[test]
fn size_follows_the_options() {
    let f = picture(PixelFormat::Yuv422p10le, 640, 368, 5);
    let mbs = 40 * 23;
    let size = |o: &[(&str, &str)]| encode(Kind::Ks, &[f.clone()], 1, o)[0].data.len();
    for bits in [300, 600, 900] {
        let got = size(&[("bits_per_mb", &bits.to_string())]) * 8 / mbs;
        assert!(got < bits && got * 10 > bits * 8, "{got} bits for a macroblock, {bits} asked for");
    }
    assert!(size(&[("qscale", "2")]) > size(&[("qscale", "10")]));
    let data = &encode(Kind::Ks, &[f.clone()], 1, &[("mbs_per_slice", "2")])[0].data;
    // number of slices and log2 of their size
    assert_eq!(&data[8 + 148 + 5..][..3], [(mbs / 2 >> 8) as u8, (mbs / 2) as u8, 1 << 4]);
}

#[test]
fn wrong_options_are_refused() {
    let params = |format| CodecParameters::video(CodecId::ProRes, 64, 64, format);
    let error = |kind, format, k: &str, v: &str| {
        let mut cfg = EncoderConfig::new(params(format), Rational::new(1, 25));
        cfg.options.set(k, v);
        ProResEncoder::new(kind, &cfg).err().map(|e| e.to_string()).unwrap_or_default()
    };
    let ks = |k: &str, v: &str| error(Kind::Ks, PixelFormat::Yuv422p10le, k, v);
    assert!(ks("profile", "6").contains("Value 6.000000 for parameter 'profile' out of range [-1 - 5]"));
    assert!(ks("profile", "xq").contains("Undefined constant or missing '(' in 'xq'"));
    assert!(ks("bits_per_mb", "100").contains("too few bits per MB, please set at least 128"));
    assert!(ks("mbs_per_slice", "3").contains("there should be an integer power of two MBs per slice"));
    assert!(ks("vendor", "abc").contains("vendor ID should be 4 bytes"));
    assert!(ks("qscale", "65").contains("too large quantiser, maximum is 64"));
    assert!(error(Kind::Ks, PixelFormat::Yuva444p10le, "alpha_bits", "9").contains("alpha bits should be 0, 8 or 16"));
    assert!(error(Kind::Prores, PixelFormat::Yuv422p10le, "profile", "4").contains("need YUV444P10 input"));
    assert!(error(Kind::Aw, PixelFormat::Yuv444p10le, "profile", "2").contains("need YUV422P10 input"));
}

/// Whatever happened to the data: an error or a picture, and no panic.
#[test]
fn damaged_frames() {
    let mut x = 88_172_645_463_325_252u64;
    let mut random = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 8) as usize % n
    };
    let good: Vec<Packet> = [
        (PixelFormat::Yuv422p10le, "", 70, 50),
        (PixelFormat::Yuva444p10le, "", 70, 50),
        (PixelFormat::Yuva444p10le, "+ildct", 150, 33),
        (PixelFormat::Yuv422p10le, "+ildct", 150, 90),
    ]
    .iter()
    .map(|&(f, flags, w, h)| encode(Kind::Ks, &[picture(f, w, h, 9)], 1, &[("flags", flags)]).remove(0))
    .collect();
    let rounds = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    let mut params = CodecParameters::video(CodecId::ProRes, 0, 0, PixelFormat::Yuv422p10le);
    for round in 0..rounds {
        let mut p = good[round % good.len()].clone();
        let n = p.data.len();
        for _ in 0..1 + random(6) {
            // half of the time in the headers and the slice table
            let at = if random(2) == 0 { random(n.min(250)) } else { random(n) };
            p.data[at] = if random(3) == 0 { 255 } else { random(256) as u8 };
        }
        if random(5) == 0 {
            p.data.truncate(random(n));
        }
        // (a picture of 65535x65535 is allowed, but takes long)
        if p.data.len() > 20 && (p.data[16] > 8 || p.data[18] > 8) {
            continue;
        }
        params.codec_tag = fourcc(TAGS[random(6)]);
        let mut d = ProResDecoder::new(&params, &Options::new()).expect("decoder");
        if d.send_packet(&p).is_ok() {
            assert!(d.receive_frame().is_ok());
        }
    }
}
