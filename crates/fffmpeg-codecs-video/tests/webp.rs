//! WebP still images through image-webp.
#![cfg(feature = "webp")]
mod common;
use common::*;
use fffmpeg_core::{CodecId, CodecParameters, Error, Frame, Options, Packet, PixelFormat, Rational, VideoFrame};

fn decoder() -> Box<dyn fffmpeg_core::Decoder> {
    let reg = registry();
    let desc = reg.decoder(CodecId::WebP).expect("webp decoder registered");
    (desc.decoder.unwrap())(&CodecParameters::new(CodecId::WebP), &Options::new()).unwrap()
}

fn encode(frame: &VideoFrame, opts: &[(&str, &str)]) -> Packet {
    let reg = registry();
    let desc = reg.encoder_by_name("webp").expect("webp encoder registered");
    let mut cfg = encoder_config(CodecId::WebP, frame.format, frame.width, frame.height, 25);
    cfg.options = options(opts);
    let mut enc = (desc.encoder.unwrap())(&cfg).unwrap();
    enc.send_frame(&Frame::Video(frame.clone())).unwrap();
    let p = enc.receive_packet().unwrap();
    assert!(matches!(enc.receive_packet(), Err(Error::Again)));
    enc.flush().unwrap();
    assert!(matches!(enc.receive_packet(), Err(Error::Eof)));
    assert!(p.key);
    assert_eq!(&p.data[..4], b"RIFF");
    assert_eq!(&p.data[8..12], b"WEBP");
    p
}

fn decode(data: &[u8]) -> Vec<VideoFrame> {
    let mut dec = decoder();
    let mut p = Packet::new(0, data.to_vec());
    p.pts = Some(7);
    p.time_base = Rational::new(1, 1000);
    decode_all(dec.as_mut(), &[p])
}

fn picture(format: PixelFormat, w: usize, h: usize) -> VideoFrame {
    let mut f = VideoFrame::new(format, w, h);
    let bpp = format.plane_row_bytes(0, w) / w;
    for y in 0..h {
        for x in 0..w {
            let o = y * f.planes[0].stride + x * bpp;
            let px = [
                (x * 255 / w) as u8,
                (y * 255 / h) as u8,
                ((x ^ y) * 3) as u8,
                if (x / 8 + y / 8) % 2 == 0 { 255 } else { (x * 2) as u8 },
            ];
            match bpp {
                1 => f.planes[0].data[o] = px[0] ^ px[1],
                2 => f.planes[0].data[o..o + 2].copy_from_slice(&[px[0] ^ px[1], px[3]]),
                n => f.planes[0].data[o..o + n].copy_from_slice(&px[..n]),
            }
        }
    }
    f.pts = Some(3);
    f.time_base = Rational::new(1, 25);
    f
}

/// A smooth photographic-like picture (lossy codecs and chroma upsamplers agree on it).
fn smooth_picture() -> VideoFrame {
    let mut src = VideoFrame::new(PixelFormat::Rgb24, 256, 192);
    for y in 0..192 {
        for x in 0..256 {
            let o = (y * 256 + x) * 3;
            let v = ((x as f32 * 0.07).sin() * 60.0 + (y as f32 * 0.05).cos() * 60.0 + 128.0) as u8;
            src.planes[0].data[o..o + 3].copy_from_slice(&[v, 255 - v, (x + y) as u8 / 2 + 60]);
        }
    }
    src
}

#[test]
fn lossless_round_trip_is_exact() {
    for (fmt, w, h) in [
        (PixelFormat::Rgba, 67, 41),
        (PixelFormat::Rgb24, 64, 48),
        (PixelFormat::Rgba, 1, 1),
        (PixelFormat::Rgb24, 300, 7),
    ] {
        let src = picture(fmt, w, h);
        let pkt = encode(&src, &[]);
        assert_eq!(pkt.pts, Some(3));
        let out = decode(&pkt.data);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].format, out[0].width, out[0].height), (fmt, w, h));
        assert_eq!(out[0].pts, Some(7));
        assert!(out[0].to_packed_bytes() == src.to_packed_bytes(), "{fmt} {w}x{h}: lossless round trip");
    }
    // Gray input is stored as a (lossless) colour image.
    let src = picture(PixelFormat::Gray8, 40, 30);
    let out = decode(&encode(&src, &[]).data);
    assert_eq!(out[0].format, PixelFormat::Rgb24);
    for (g, rgb) in src.planes[0].data.iter().zip(out[0].planes[0].data.chunks_exact(3)) {
        assert_eq!(rgb, [*g, *g, *g]);
    }
    let src = picture(PixelFormat::Ya8, 40, 30);
    let out = decode(&encode(&src, &[]).data);
    assert_eq!(out[0].format, PixelFormat::Rgba);
    for (ya, rgba) in src.planes[0].data.chunks_exact(2).zip(out[0].planes[0].data.chunks_exact(4)) {
        assert_eq!(rgba, [ya[0], ya[0], ya[0], ya[1]]);
    }
}

#[test]
fn lossy_encoding_is_smaller_and_close() {
    let src = smooth_picture();
    let lossless = encode(&src, &[]);
    let lossy = encode(&src, &[("quality", "80")]);
    let lossy_low = encode(&src, &[("lossless", "0"), ("q", "20")]);
    assert!(lossy.data.len() < lossless.data.len());
    assert!(lossy_low.data.len() < lossy.data.len());
    assert_eq!(&lossy.data[12..16], b"VP8 ");
    let out = decode(&lossy.data);
    assert_eq!((out[0].format, out[0].width, out[0].height), (PixelFormat::Rgb24, 256, 192));
    let q = psnr(&out[0].to_packed_bytes(), &src.to_packed_bytes(), 8);
    assert!(q > 30.0, "lossy q=80 PSNR {q:.1} dB");
}

#[test]
fn malformed_files_are_errors() {
    let good = encode(&picture(PixelFormat::Rgba, 32, 32), &[]).data;
    let mut dec = decoder();
    for cut in [0usize, 4, 12, 20, good.len() / 2, good.len() - 1] {
        let r = dec.send_packet(&Packet::new(0, good[..cut].to_vec()));
        if cut > 0 {
            assert!(r.is_err(), "truncated at {cut}");
        }
    }
    let mut bad = good.clone();
    for i in (20..bad.len()).step_by(3) {
        bad[i] ^= 0xa5;
    }
    let _ = dec.send_packet(&Packet::new(0, bad));
    assert!(dec.send_packet(&Packet::new(0, b"RIFF\xff\xff\xff\xffWEBPVP8L\xff\xff\xff\x7f".to_vec())).is_err());
    // Bad encoder settings.
    let reg = registry();
    let make = reg.encoder_by_name("webp").unwrap().encoder.unwrap();
    let mut cfg = encoder_config(CodecId::WebP, PixelFormat::Yuv420p, 32, 32, 25);
    assert!(make(&cfg).is_err());
    cfg.params.pix_fmt = Some(PixelFormat::Rgba);
    cfg.params.width = 20000;
    assert!(make(&cfg).is_err());
    cfg.params.width = 32;
    cfg.options = options(&[("quality", "101")]);
    assert!(make(&cfg).is_err());
}

/// ffmpeg's native WebP decoder must read our files identically, and we must read
/// lossy files the way ffmpeg does (within the usual VP8 upsampling tolerance).
#[test]
fn ffmpeg_reads_our_files() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("webp");
    for (fmt, name) in [(PixelFormat::Rgba, "rgba"), (PixelFormat::Rgb24, "rgb24")] {
        let src = picture(fmt, 96, 64);
        let pkt = encode(&src, &[]);
        let file = dir.path(&format!("{name}.webp"));
        std::fs::write(&file, &pkt.data).unwrap();
        let raw = dir.path(&format!("{name}.raw"));
        let log = ffmpeg(&["-i", s(&file), "-f", "rawvideo", "-pix_fmt", name, s(&raw)]);
        assert!(log.trim().is_empty(), "{name}: {log}");
        assert!(
            std::fs::read(&raw).unwrap() == src.to_packed_bytes(),
            "{name}: ffmpeg decodes our lossless file differently"
        );
    }
    let src = smooth_picture();
    let pkt = encode(&src, &[("quality", "90")]);
    let file = dir.path("lossy.webp");
    std::fs::write(&file, &pkt.data).unwrap();
    let raw = dir.path("lossy.raw");
    let log = ffmpeg(&["-i", s(&file), "-f", "rawvideo", "-pix_fmt", "rgb24", s(&raw)]);
    assert!(log.trim().is_empty(), "lossy: {log}");
    let theirs = std::fs::read(&raw).unwrap();
    assert_eq!(theirs.len(), src.to_packed_bytes().len());
    let ours = decode(&pkt.data)[0].to_packed_bytes();
    // Both decoders reconstruct the same VP8 picture; they only differ in chroma
    // upsampling and YUV→RGB rounding.
    let q = psnr(&ours, &theirs, 8);
    assert!(q > 35.0, "our lossy decode vs ffmpeg's: {q:.1} dB");
    let q = psnr(&theirs, &src.to_packed_bytes(), 8);
    assert!(q > 30.0, "ffmpeg's decode of our lossy file vs the source: {q:.1} dB");
}
