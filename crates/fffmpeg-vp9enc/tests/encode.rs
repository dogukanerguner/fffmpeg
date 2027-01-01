//! Streams of the encoder through our decoder, and through ffmpeg where it is installed.
use fffmpeg_core::{
    CodecId, CodecParameters, EncoderConfig, Error, Frame, Options, Packet, PixelFormat, Rational, VideoFrame,
};

/// A moving, textured picture: gradients, a drifting pattern, a box and a little noise.
fn picture(format: PixelFormat, w: usize, h: usize, n: usize) -> VideoFrame {
    let deep = format == PixelFormat::Yuv420p10le;
    let mut seed = 0x1234_5678u32.wrapping_add(n as u32 * 7919);
    let mut out = Vec::new();
    let mut put = |v: i32| {
        if deep {
            out.extend_from_slice(&((v.clamp(0, 255) as u16) * 4 + (v & 3) as u16).to_le_bytes());
        } else {
            out.push(v.clamp(0, 255) as u8);
        }
    };
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = (x + 2 * n, y + n / 2);
            let mut v = ((sx * 3 + sy * 2) % 256) as i32 / 2 + 40;
            v += if (sx / 16 + sy / 16) % 2 == 0 { 30 } else { 0 };
            let (bx, by) = ((20 + 5 * n) % w, (10 + 3 * n) % h);
            if x >= bx && x < bx + 24 && y >= by && y < by + 20 {
                v = 220 - ((x - bx) * 4) as i32;
            }
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            put(v + (seed >> 24) as i32 % 5 - 2);
        }
    }
    for k in 0..2 {
        for y in 0..h.div_ceil(2) {
            for x in 0..w.div_ceil(2) {
                put(if k == 0 { 96 + ((x + n) % 64) as i32 } else { 104 + ((y + 2 * n) % 48) as i32 });
            }
        }
    }
    if format == PixelFormat::Yuva420p {
        for y in 0..h {
            for x in 0..w {
                put(((x * 2 + y + 3 * n) % 256) as i32);
            }
        }
    }
    let mut f = VideoFrame::from_packed_bytes(format, w, h, &out).unwrap();
    f.pts = Some(n as i64);
    f.time_base = Rational::new(1, 25);
    f
}

fn config(format: PixelFormat, w: usize, h: usize, options: &[(&str, &str)]) -> EncoderConfig {
    let mut p = CodecParameters::video(CodecId::Vp9, w, h, format);
    p.frame_rate = Rational::new(25, 1);
    let mut c = EncoderConfig::new(p, Rational::new(1, 25));
    for (k, v) in options {
        c.options.set(*k, *v);
    }
    c
}

struct Clip {
    source: Vec<VideoFrame>,
    packets: Vec<Packet>,
}

fn encode(format: PixelFormat, (w, h): (usize, usize), frames: usize, options: &[(&str, &str)]) -> Clip {
    let mut e = fffmpeg_vp9enc::make_encoder(&config(format, w, h, options)).unwrap();
    let mut clip = Clip { source: Vec::new(), packets: Vec::new() };
    for n in 0..=frames {
        if n < frames {
            let f = picture(format, w, h, n);
            e.send_frame(&Frame::Video(f.clone())).unwrap();
            clip.source.push(f);
        } else {
            e.flush().unwrap();
        }
        loop {
            match e.receive_packet() {
                Ok(p) => clip.packets.push(p),
                Err(Error::Again | Error::Eof) => break,
                Err(e) => panic!("{e}"),
            }
        }
    }
    clip
}

fn decode(clip: &Clip) -> Vec<VideoFrame> {
    let mut o = Options::new();
    o.set("threads", "2");
    let p = CodecParameters::video(CodecId::Vp9, clip.source[0].width, clip.source[0].height, YUV);
    let mut d = fffmpeg_vp9::make_library_decoder(&p, &o).unwrap();
    let mut out = Vec::new();
    for p in clip.packets.iter().map(Some).chain([None]) {
        match p {
            Some(p) => d.send_packet(p).unwrap(),
            None => d.flush().unwrap(),
        }
        while let Ok(Frame::Video(f)) = d.receive_frame() {
            out.push(f);
        }
    }
    out
}

/// PSNR over all planes and pictures.
fn psnr(a: &[VideoFrame], b: &[VideoFrame]) -> f64 {
    let (mut sum, mut n) = (0f64, 0usize);
    for (a, b) in a.iter().zip(b) {
        assert_eq!((a.width, a.height, a.format), (b.width, b.height, b.format));
        let (a, b) = (a.to_packed_bytes(), b.to_packed_bytes());
        sum += a.iter().zip(&b).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>();
        n += a.len();
    }
    10.0 * (255.0f64.powi(2) * n as f64 / sum.max(1e-9)).log10()
}

const YUV: PixelFormat = PixelFormat::Yuv420p;

#[test]
fn quality_and_order() {
    let c = encode(YUV, (176, 144), 40, &[("crf", "30"), ("b", "0"), ("threads", "2")]);
    assert_eq!(c.packets.len(), 40);
    for (n, p) in c.packets.iter().enumerate() {
        assert_eq!((p.pts, p.dts, p.key), (Some(n as i64), Some(n as i64), n == 0));
    }
    let out = decode(&c);
    assert_eq!(out.len(), 40);
    assert!(out.iter().enumerate().all(|(n, f)| f.pts == Some(n as i64)));
    let q = psnr(&c.source, &out);
    let bytes: usize = c.packets.iter().map(|p| p.data.len()).sum();
    assert!(q > 34.0, "PSNR {q:.2}, {bytes} bytes");
    // every finer quantizer: more of both
    let mut last = (q, bytes);
    for crf in ["20", "10", "4"] {
        let fine = encode(YUV, (176, 144), 40, &[("crf", crf), ("b", "0"), ("threads", "2")]);
        let now = (psnr(&fine.source, &decode(&fine)), fine.packets.iter().map(|p| p.data.len()).sum::<usize>());
        println!("crf {crf}: {now:.2?} after {last:.2?}");
        assert!(now.0 > last.0 && now.1 > last.1);
        last = now;
    }
}

#[test]
fn lossless() {
    for format in [YUV, PixelFormat::Yuv420p10le, PixelFormat::Yuva420p] {
        let c = encode(format, (130, 70), 9, &[("lossless", "1")]);
        let out = decode(&c);
        assert_eq!(out.len(), 9);
        for (a, b) in c.source.iter().zip(&out) {
            assert!(a.to_packed_bytes() == b.to_packed_bytes(), "{format} {:?}", a.pts);
        }
    }
}

#[test]
fn any_size() {
    for size in [(1, 1), (2, 2), (8, 8), (9, 7), (17, 65), (64, 64), (66, 130), (300, 10)] {
        let c = encode(YUV, size, 6, &[("crf", "20"), ("b", "0")]);
        let out = decode(&c);
        assert_eq!(out.len(), 6, "{size:?}");
        assert!(psnr(&c.source, &out) > 28.0, "{size:?} {}", psnr(&c.source, &out));
    }
}

#[test]
fn threads_do_not_change_the_stream() {
    for (format, ahead) in [(YUV, "1"), (YUV, "0"), (PixelFormat::Yuva420p, "0")] {
        let of = |threads| {
            let options = [("crf", "32"), ("b", "0"), ("auto-alt-ref", ahead), ("threads", threads)];
            let c = encode(format, (320, 192), 20, &options);
            c.packets.into_iter().map(|p| (p.data, p.alpha)).collect::<Vec<_>>()
        };
        let one = of("1");
        assert!(one == of("4"));
    }
}

/// Without pictures coded ahead every packet is one frame, some of them better than the others.
#[test]
fn nothing_ahead() {
    let c = encode(YUV, (176, 144), 34, &[("crf", "30"), ("b", "0"), ("auto-alt-ref", "0")]);
    assert_eq!(c.packets.len(), 34);
    for p in &c.packets {
        // the marker of a superframe
        assert!(p.data.last().unwrap() & 0xe0 != 0xc0, "several frames");
    }
    let size = |n: usize| c.packets[n].data.len();
    assert!(size(8) > size(7) && size(8) > size(9) && size(16) > size(15) && size(16) > size(17));
    let out = decode(&c);
    assert!(psnr(&c.source, &out) > 34.0, "{}", psnr(&c.source, &out));
}

/// Transparency that takes next to nothing is not worth errors that can be seen.
#[test]
fn transparency_that_stands_still() {
    let options = [("crf", "35"), ("b", "0"), ("auto-alt-ref", "0")];
    let (w, h) = (176, 144);
    let mut e = fffmpeg_vp9enc::make_encoder(&config(PixelFormat::Yuva420p, w, h, &options)).unwrap();
    let mut clip = Clip { source: Vec::new(), packets: Vec::new() };
    for n in 0..30 {
        let mut all = picture(PixelFormat::Yuva420p, w, h, n).to_packed_bytes();
        let from = all.len() - w * h;
        all[from..].iter_mut().enumerate().for_each(|(i, a)| *a = (i % w * 255 / w) as u8);
        let mut f = VideoFrame::from_packed_bytes(PixelFormat::Yuva420p, w, h, &all).unwrap();
        (f.pts, f.time_base) = (Some(n as i64), Rational::new(1, 25));
        e.send_frame(&Frame::Video(f.clone())).unwrap();
        clip.source.push(f);
    }
    e.flush().unwrap();
    while let Ok(p) = e.receive_packet() {
        clip.packets.push(p);
    }
    let bytes = |f: fn(&Packet) -> usize| clip.packets.iter().map(f).sum::<usize>();
    let (colours, alpha) = (bytes(|p| p.data.len()), bytes(|p| p.alpha.as_ref().unwrap().len()));
    assert!(alpha * 10 < colours, "{alpha} of {colours}");
    let (mut sum, mut n) = (0.0, 0);
    for (a, b) in clip.source.iter().zip(decode(&clip)) {
        let (a, b) = (a.to_packed_bytes(), b.to_packed_bytes());
        let from = a.len() - w * h;
        sum += a[from..].iter().zip(&b[from..]).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>();
        n += w * h;
    }
    let psnr = 10.0 * (255.0f64.powi(2) * n as f64 / sum.max(1e-9)).log10();
    assert!(psnr > 45.0, "{psnr:.1} dB, {alpha} of {colours} bytes");
}

#[test]
fn transparency() {
    let c = encode(PixelFormat::Yuva420p, (96, 80), 30, &[("crf", "24"), ("b", "0"), ("g", "12")]);
    assert_eq!(c.packets.len(), 30);
    assert!(c.packets.iter().all(|p| p.alpha.is_some()));
    let out = decode(&c);
    assert_eq!(out.len(), 30);
    assert!(psnr(&c.source, &out) > 32.0, "{}", psnr(&c.source, &out));
    // both streams can be entered at the same pictures
    let keys: Vec<usize> = (0..30).filter(|i| c.packets[*i].key).collect();
    assert_eq!(keys, [0, 12, 24]);
    let entered = Clip { source: c.source[12..].to_vec(), packets: c.packets[12..].to_vec() };
    let later = decode(&entered);
    assert_eq!(later.len(), 18);
    assert!(later.iter().zip(&out[12..]).all(|(a, b)| a.to_packed_bytes() == b.to_packed_bytes()));
}

#[test]
fn ten_bits_and_other_ways() {
    let size = (200, 120);
    let c = encode(PixelFormat::Yuv420p10le, size, 20, &[("crf", "20"), ("b", "0")]);
    let (mut a, mut b) = (c.source.clone(), decode(&c));
    // (compare the samples, not the bytes)
    let high = |f: &mut VideoFrame| {
        let v = f.to_packed_bytes();
        let v: Vec<u8> = v.chunks(2).map(|v| (u16::from_le_bytes([v[0], v[1]]) >> 2) as u8).collect();
        *f = VideoFrame::from_packed_bytes(YUV, f.width, f.height, &v).unwrap();
    };
    a.iter_mut().chain(&mut b).for_each(high);
    assert!(psnr(&a, &b) > 36.0, "{}", psnr(&a, &b));
    for options in [
        &[("lag-in-frames", "0")][..],
        &[("auto-alt-ref", "0")],
        &[("error-resilient", "default")],
        &[("deadline", "realtime"), ("cpu-used", "8")],
        &[("deadline", "best")],
        &[("tile-columns", "2"), ("tile-rows", "2")],
        &[("g", "0")],
        &[("g", "7"), ("sharpness", "5")],
    ] {
        let mut o = vec![("crf", "24"), ("b", "0")];
        o.extend_from_slice(options);
        let c = encode(YUV, size, 20, &o);
        let q = psnr(&c.source, &decode(&c));
        assert!(q > 34.0, "{options:?}: {q}");
    }
}

#[test]
fn bitrate() {
    let c = encode(YUV, (320, 240), 150, &[("b", "300k"), ("cpu-used", "5")]);
    let bits = c.packets.iter().map(|p| p.data.len()).sum::<usize>() as f64 * 8.0 / 6.0;
    assert!((230e3..370e3).contains(&bits), "{bits}");
    // no better than the quality asked for
    let c = encode(YUV, (320, 240), 50, &[("b", "50M"), ("crf", "40"), ("cpu-used", "5")]);
    let bits = c.packets.iter().map(|p| p.data.len()).sum::<usize>() as f64 * 8.0 / 2.0;
    assert!(bits < 5e6, "{bits}");
}

#[test]
fn refuses_nonsense() {
    let fails = |format, w, h, o: &[(&str, &str)]| fffmpeg_vp9enc::make_encoder(&config(format, w, h, o)).is_err();
    assert!(fails(YUV, 64, 64, &[("crf", "64")]));
    assert!(fails(YUV, 64, 64, &[("crf", "good")]));
    assert!(fails(YUV, 64, 64, &[("deadline", "soon")]));
    assert!(fails(YUV, 64, 64, &[("cpu-used", "99")]));
    assert!(fails(YUV, 0, 64, &[]));
    assert!(fails(PixelFormat::Yuv444p, 64, 64, &[]));
    assert!(!fails(YUV, 64, 64, &[("crf", "-1"), ("arnr-strength", "3"), ("row-mt", "1")]));
}

/// ffmpeg gets the same pictures from the stream, and says nothing about it.
#[test]
fn ffmpeg_agrees() {
    let has = std::process::Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success());
    if !has {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    for (name, format, o) in [
        ("a", YUV, &[("crf", "30"), ("b", "0")][..]),
        ("b", YUV, &[("crf", "10"), ("b", "0"), ("tile-columns", "1"), ("tile-rows", "1"), ("deadline", "best")]),
        ("c", PixelFormat::Yuv420p10le, &[("crf", "30"), ("b", "0")]),
        ("d", YUV, &[("lossless", "1")]),
        ("e", YUV, &[("b", "200k"), ("cpu-used", "4"), ("error-resilient", "default"), ("lag-in-frames", "0")]),
        ("f", YUV, &[("crf", "30"), ("b", "0"), ("error-resilient", "1"), ("g", "12")]),
    ] {
        let (w, h) = (530, 270);
        let c = encode(format, (w, h), 20, o);
        let mut ivf = b"DKIF\0\0\x20\0VP90".to_vec();
        ivf.extend_from_slice(&(w as u16).to_le_bytes());
        ivf.extend_from_slice(&(h as u16).to_le_bytes());
        ivf.extend_from_slice(&[25, 0, 0, 0, 1, 0, 0, 0]);
        ivf.extend_from_slice(&(c.packets.len() as u64).to_le_bytes());
        for p in &c.packets {
            ivf.extend_from_slice(&(p.data.len() as u32).to_le_bytes());
            ivf.extend_from_slice(&p.pts.unwrap().to_le_bytes());
            ivf.extend_from_slice(&p.data);
        }
        let path = std::env::temp_dir().join(format!("fffmpeg-vp9enc-{}-{name}.ivf", std::process::id()));
        std::fs::write(&path, ivf).unwrap();
        let r = std::process::Command::new("ffmpeg")
            .args(["-v", "warning", "-i"])
            .arg(&path)
            .args(["-f", "rawvideo", "-pix_fmt", format.name(), "-"])
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(String::from_utf8_lossy(&r.stderr), "", "{name}");
        let ours: Vec<u8> = decode(&c).iter().flat_map(|f| f.to_packed_bytes()).collect();
        assert!(r.stdout == ours, "{name}: other pictures");
    }
}
