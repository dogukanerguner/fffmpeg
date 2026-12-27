use crate::config::FORMATS;
use crate::{Ffv1Decoder, Ffv1Encoder};
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Options, Packet, PixelFormat, Rational,
    VideoFrame,
};

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
}

/// Smooth, flat, noisy and extreme areas that move from frame to frame.
fn picture(format: PixelFormat, w: usize, h: usize, n: usize) -> VideoFrame {
    let mut f = VideoFrame::new(format, w, h);
    let mut rng = Rng(n as u32 * 77 + 5);
    let d = format.desc();
    let wide = d.depth > 8;
    let max = (1u32 << d.depth) - 1;
    for (i, p) in f.planes.iter_mut().enumerate() {
        let stride = p.stride;
        for (y, row) in p.data.chunks_exact_mut(stride).enumerate() {
            let mut put = |x: usize| {
                let v = match (x / 13 + y / 11 + i + n) % 5 {
                    0 => 77,
                    1 => ((x + n) * 3 + y * 2 + i) as u32 * (max / 255),
                    2 => rng.next(),
                    3 => rng.next() % 2 * max,
                    _ => max / 2 + rng.next() % 3,
                };
                v & max
            };
            if wide {
                for (x, c) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    *c = (put(x) as u16).to_le_bytes();
                }
            } else {
                row.iter_mut().enumerate().for_each(|(x, c)| *c = put(x) as u8);
            }
        }
    }
    if format == PixelFormat::Bgr0 {
        // not coded
        f.planes[0].data.iter_mut().skip(3).step_by(4).for_each(|v| *v = 0);
    }
    f.pts = Some(n as i64 * 2);
    f.duration = 2;
    f
}

fn config(format: PixelFormat, w: usize, h: usize, options: &[(&str, &str)], threads: usize) -> EncoderConfig {
    let mut p = CodecParameters::new(CodecId::Ffv1);
    (p.width, p.height, p.pix_fmt) = (w, h, Some(format));
    let mut cfg = EncoderConfig::new(p, Rational::new(1, 25));
    for (k, v) in options {
        cfg.options.set(*k, *v);
    }
    cfg.threads = threads;
    cfg
}

fn encode(cfg: &EncoderConfig, frames: &[VideoFrame]) -> (CodecParameters, Vec<Packet>) {
    let mut e = Ffv1Encoder::new(cfg).unwrap();
    for f in frames {
        e.send_frame(&Frame::Video(f.clone())).unwrap();
    }
    e.flush().unwrap();
    let packets = std::iter::from_fn(|| e.receive_packet().ok()).collect();
    (e.params().clone(), packets)
}

fn decode(params: &CodecParameters, packets: &[Packet], threads: usize) -> Vec<Result<VideoFrame, Error>> {
    let mut o = Options::new();
    o.set("threads", threads.to_string());
    let mut d = Ffv1Decoder::new(params, &o).unwrap();
    let mut out = Vec::new();
    let mut drain = |d: &mut Ffv1Decoder| loop {
        match d.receive_frame() {
            Ok(f) => out.push(Ok(f.into_video().unwrap())),
            Err(Error::Again | Error::Eof) => break,
            Err(e) => out.push(Err(e)),
        }
    };
    for p in packets {
        // (damaged packets may be refused right away)
        let _ = d.send_packet(p);
        drain(&mut d);
    }
    d.flush().unwrap();
    drain(&mut d);
    out
}

fn round_trip(format: PixelFormat, w: usize, h: usize, options: &[(&str, &str)]) {
    let frames: Vec<VideoFrame> = (0..5).map(|n| picture(format, w, h, n)).collect();
    let (params, packets) = encode(&config(format, w, h, options, 1), &frames);
    let (_, parallel) = encode(&config(format, w, h, options, 3), &frames);
    assert!(packets.iter().map(|p| &p.data).eq(parallel.iter().map(|p| &p.data)), "threads change the result");
    for threads in [1, 3] {
        let got = decode(&params, &packets, threads);
        assert_eq!(got.len(), frames.len());
        for (n, (got, want)) in got.iter().zip(&frames).enumerate() {
            let got = got.as_ref().unwrap();
            assert_eq!((got.format, got.pts, got.duration), (format, want.pts, 2));
            assert!(got.planes == want.planes, "{format} {w}x{h} {options:?}: frame {n} differs");
        }
    }
}

#[test]
fn every_format_is_lossless() {
    for &format in FORMATS {
        for (w, h) in [(61, 47), (1, 1), (2, 5), (120, 34)] {
            for coder in ["0", "-2", "2"] {
                round_trip(format, w, h, &[("coder", coder), ("context", if w > 100 { "1" } else { "0" })]);
            }
        }
    }
}

#[test]
fn every_option_is_lossless() {
    for options in [
        &[("level", "0")][..],
        &[("level", "0"), ("coder", "1"), ("context", "1")],
        &[("level", "1"), ("g", "2")],
        &[("level", "1"), ("coder", "range_tab")],
        &[("level", "3"), ("slices", "9"), ("slicecrc", "0")],
        &[("slices", "12"), ("g", "1"), ("coder", "ac")],
        &[("qtable", "8bit"), ("g", "3")],
        &[("qtable", "greater8bit"), ("context", "1"), ("coder", "range_def")],
    ] {
        round_trip(PixelFormat::Yuv420p, 150, 99, options);
        round_trip(PixelFormat::Bgra, 150, 99, options);
        if options[0] != ("level", "0") {
            round_trip(PixelFormat::Yuv422p10le, 152, 99, options);
        }
    }
    // pictures above the size at which slices may not be large
    round_trip(PixelFormat::Yuv411p, 510, 300, &[]);
    round_trip(PixelFormat::Yuv420p, 511, 301, &[("coder", "1")]);
}

#[test]
fn bad_options_are_errors() {
    for (format, k, v) in [
        (PixelFormat::Yuv420p, "slices", "5"),
        (PixelFormat::Yuv420p, "slices", "1025"),
        (PixelFormat::Yuv420p, "level", "2"),
        (PixelFormat::Yuv420p, "level", "4"),
        (PixelFormat::Yuv420p, "level", "x"),
        (PixelFormat::Yuv420p, "slicecrc", "2"),
        (PixelFormat::Yuv420p, "coder", "3"),
        (PixelFormat::Yuv420p, "coder", "golomb"),
        (PixelFormat::Yuv420p, "context", "2"),
        (PixelFormat::Yuv420p, "remap_mode", "3"),
        (PixelFormat::Yuv420p10le, "level", "0"),
        (PixelFormat::Rgb24, "g", "1"),
    ] {
        assert!(Ffv1Encoder::new(&config(format, 640, 480, &[(k, v)], 1)).is_err(), "{format} {k}={v}");
    }
    let both = [("level", "1"), ("slices", "4")];
    assert!(Ffv1Encoder::new(&config(PixelFormat::Yuv420p, 640, 480, &both, 1)).is_err());
}

/// A broken slice shows the picture before it, everything else stays right.
#[test]
fn damage_is_contained() {
    let (w, h) = (160, 120);
    let frames: Vec<VideoFrame> = (0..6).map(|n| picture(PixelFormat::Yuv420p, w, h, n)).collect();
    let (params, mut packets) = encode(&config(PixelFormat::Yuv420p, w, h, &[("g", "3")], 1), &frames);
    let at = packets[1].data.len() - 20;
    packets[1].data[at] ^= 1;
    for threads in [1, 2] {
        let got = decode(&params, &packets, threads);
        assert_eq!(got.len(), 6);
        for (n, got) in got.iter().enumerate() {
            let got = got.as_ref().unwrap();
            let source = |y: usize| if (1..3).contains(&n) && y >= 60 { 0 } else { n };
            for y in 0..h {
                assert_eq!(got.planes[0].row(y)[..80], frames[n].planes[0].row(y)[..80], "frame {n}");
                assert_eq!(got.planes[0].row(y)[80..], frames[source(y)].planes[0].row(y)[80..], "frame {n}");
            }
        }
    }
}

/// Garbage must neither crash nor hang.
#[test]
fn garbage_is_survived() {
    let mut rng = Rng(3);
    for (options, format) in [
        (&[("level", "1")][..], PixelFormat::Yuv420p),
        (&[("level", "1"), ("coder", "1")], PixelFormat::Yuv422p10le),
        (&[("slicecrc", "0")], PixelFormat::Bgra),
        (&[("slicecrc", "0"), ("coder", "2")], PixelFormat::Yuva420p),
    ] {
        let frames: Vec<VideoFrame> = (0..3).map(|n| picture(format, 48, 32, n)).collect();
        let (params, packets) = encode(&config(format, 48, 32, options, 1), &frames);
        for round in 0..150 {
            let mut broken = packets.clone();
            for p in &mut broken {
                for _ in 0..1 + rng.next() % 4 {
                    let len = p.data.len() as u32;
                    // (the parameters are at the start, the sizes at the end)
                    let at = if round % 2 == 0 { rng.next() % len.min(40) } else { rng.next() % len };
                    p.data[at as usize] = rng.next() as u8;
                }
                if round % 5 == 0 {
                    p.data.truncate(rng.next() as usize % p.data.len());
                }
            }
            decode(&params, &broken, 1);
        }
        for _ in 0..200 {
            let mut params = params.clone();
            params.extradata = (0..rng.next() % 60).map(|_| rng.next() as u8).collect();
            let _ = Ffv1Decoder::new(&params, &Options::new());
            // with a valid checksum
            let crc = crate::config::crc(&params.extradata);
            params.extradata.extend(crc.to_be_bytes());
            if Ffv1Decoder::new(&params, &Options::new()).is_ok() {
                decode(&params, &packets, 1);
            }
        }
    }
}

/// Several batches, encoded in the background and decoded in groups, inside and outside
/// of the threads that do the work.
#[test]
fn long_streams() {
    let format = PixelFormat::Yuv420p;
    let frames: Vec<VideoFrame> = (0..100)
        .map(|n| {
            // large flat areas, in some frames nothing else
            let mut f = picture(format, 150, 90, n);
            for p in &mut f.planes {
                let (stride, rows) = (p.stride, if n % 7 == 3 { 90 } else { 30 });
                p.data.chunks_exact_mut(stride).take(rows).for_each(|r| r.fill(100));
            }
            f
        })
        .collect();
    for options in [[("coder", "1"), ("g", "5")], [("coder", "2"), ("g", "1000")], [("coder", "0"), ("g", "7")]] {
        let cfg = |threads| config(format, 150, 90, &options, threads);
        let (params, packets) = encode(&cfg(1), &frames);
        assert_eq!(packets.len(), frames.len());
        let same = |other: Vec<Packet>| {
            let key = |p: &Packet| (p.data.clone(), p.pts, p.key);
            assert!(packets.iter().map(key).eq(other.iter().map(key)), "{options:?}");
        };
        same(encode(&cfg(3), &frames).1);
        same(encode(&cfg(0), &frames).1);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        same(pool.install(|| encode(&cfg(0), &frames).1));
        for threads in [0, 1, 3] {
            let got = decode(&params, &packets, threads);
            assert_eq!(got.len(), frames.len());
            assert!(got.iter().zip(&frames).all(|(g, f)| g.as_ref().unwrap().planes == f.planes), "{options:?}");
        }
        // an encoder that is not asked for its packets
        let mut e = Ffv1Encoder::new(&cfg(3)).unwrap();
        frames.iter().for_each(|f| e.send_frame(&Frame::Video(f.clone())).unwrap());
    }
}
