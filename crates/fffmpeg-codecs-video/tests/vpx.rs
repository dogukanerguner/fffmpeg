//! VP8 / VP9 decoder bridges, checked bit for bit against ffmpeg (libvpx streams,
//! ffmpeg's native decoders as the oracle).
#![cfg(all(feature = "vp8", feature = "vp9"))]
mod common;
use common::*;
use fffmpeg_core::{CodecId, CodecParameters, Decoder, Error, Options, Packet, PixelFormat, VideoFrame};

fn decoder(id: CodecId, opts: &Options) -> Box<dyn Decoder> {
    let reg = registry();
    let desc = reg.decoder(id).expect("decoder registered");
    assert_eq!(desc.name, if id == CodecId::Vp8 { "vp8" } else { "vp9" });
    (desc.decoder.unwrap())(&CodecParameters::new(id), opts).unwrap()
}

fn ivf_packets(ivf: &IvfFile) -> Vec<Packet> {
    ivf.frames
        .iter()
        .map(|(pts, data)| {
            let mut p = Packet::new(0, data.clone());
            p.pts = Some(*pts);
            p.dts = Some(*pts);
            p.duration = 1;
            p.time_base = ivf.time_base;
            p
        })
        .collect()
}

struct Reference {
    ivf: IvfFile,
    frames: Vec<Vec<u8>>,
    fmt: PixelFormat,
    size: (usize, usize),
}

/// Encode a test clip with libvpx into IVF and decode it with ffmpeg.
fn reference(
    dir: &TempDir,
    encoder: &str,
    size: (usize, usize),
    pix_fmt: &str,
    frames: usize,
    extra: &[&str],
) -> Reference {
    let (w, h) = size;
    let ivf = dir.path("ref.ivf");
    let src = format!("testsrc2=s={w}x{h}:r=25,noise=alls=4:allf=t");
    let n = frames.to_string();
    let mut args =
        vec!["-f", "lavfi", "-i", src.as_str(), "-frames:v", n.as_str(), "-c:v", encoder, "-pix_fmt", pix_fmt];
    args.extend_from_slice(extra);
    args.push(s(&ivf));
    ffmpeg(&args);
    let yuv = dir.path("ref.yuv");
    ffmpeg(&["-i", s(&ivf), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix_fmt, s(&yuv)]);
    let fmt = PixelFormat::from_name(pix_fmt).unwrap();
    let file = read_ivf(&std::fs::read(&ivf).unwrap());
    let frames = raw_frames(&std::fs::read(&yuv).unwrap(), fmt, w, h);
    assert!(!frames.is_empty());
    Reference { ivf: file, frames, fmt, size }
}

fn assert_same(out: &[VideoFrame], r: &Reference, what: &str) {
    assert_eq!(out.len(), r.frames.len(), "{what}: frame count");
    let mut last = i64::MIN;
    for (i, f) in out.iter().enumerate() {
        assert_eq!(f.format, r.fmt, "{what}");
        assert_eq!((f.width, f.height), r.size, "{what}");
        assert!(f.to_packed_bytes() == r.frames[i], "{what}: frame {i} differs from ffmpeg");
        let pts = f.pts.expect("pts");
        assert!(pts > last, "{what}: pts must increase ({last} then {pts})");
        last = pts;
    }
    assert!(out[0].key, "{what}: first frame is a key frame");
}

fn check(id: CodecId, encoder: &str, tag: &str, size: (usize, usize), pix_fmt: &str, frames: usize, extra: &[&str]) {
    if !have_ffmpeg() || !ffmpeg_has("-encoders", encoder) {
        eprintln!("skipping {tag}: ffmpeg with {encoder} not available");
        return;
    }
    let dir = TempDir::new(tag);
    let r = reference(&dir, encoder, size, pix_fmt, frames, extra);
    let packets = ivf_packets(&r.ivf);
    let out = decode_all(decoder(id, &Options::new()).as_mut(), &packets);
    assert_same(&out, &r, tag);
    // Single threaded decoding gives the same pictures.
    let out1 = decode_all(decoder(id, &options(&[("threads", "1")])).as_mut(), &packets);
    assert_same(&out1, &r, tag);
}

const VP8: &[&str] = &["-b:v", "400k", "-deadline", "good", "-cpu-used", "4"];
const VP9: &[&str] = &["-b:v", "400k", "-deadline", "good", "-cpu-used", "6"];

fn with<'a>(base: &[&'a str], extra: &[&'a str]) -> Vec<&'a str> {
    base.iter().chain(extra).copied().collect()
}

#[test]
fn vp8_matches_ffmpeg() {
    check(CodecId::Vp8, "libvpx", "vp8-plain", (352, 288), "yuv420p", 40, VP8);
}

#[test]
fn vp8_odd_size_alt_ref_and_partitions() {
    let extra = with(VP8, &["-auto-alt-ref", "1", "-lag-in-frames", "16", "-slices", "4"]);
    check(CodecId::Vp8, "libvpx", "vp8-altref", (318, 178), "yuv420p", 60, &extra);
}

#[test]
fn vp8_realtime_error_resilient() {
    let extra = ["-b:v", "300k", "-deadline", "realtime", "-error-resilient", "1"];
    check(CodecId::Vp8, "libvpx", "vp8-rt", (320, 240), "yuv420p", 30, &extra);
}

#[test]
fn vp9_matches_ffmpeg() {
    let extra = with(VP9, &["-tile-columns", "1", "-row-mt", "1"]);
    check(CodecId::Vp9, "libvpx-vp9", "vp9-plain", (640, 360), "yuv420p", 40, &extra);
}

#[test]
fn vp9_odd_size_alt_ref() {
    let extra = with(VP9, &["-auto-alt-ref", "1", "-lag-in-frames", "16"]);
    check(CodecId::Vp9, "libvpx-vp9", "vp9-altref", (318, 178), "yuv420p", 60, &extra);
}

#[test]
fn vp9_high_bit_depth_and_chroma_formats() {
    check(CodecId::Vp9, "libvpx-vp9", "vp9-10", (320, 180), "yuv420p10le", 20, VP9);
    check(CodecId::Vp9, "libvpx-vp9", "vp9-12", (176, 144), "yuv420p12le", 10, VP9);
    check(CodecId::Vp9, "libvpx-vp9", "vp9-422", (176, 144), "yuv422p", 10, VP9);
    check(CodecId::Vp9, "libvpx-vp9", "vp9-444", (176, 144), "yuv444p", 10, VP9);
    check(CodecId::Vp9, "libvpx-vp9", "vp9-444-10", (176, 144), "yuv444p10le", 10, VP9);
}

#[test]
fn vp9_lossless() {
    check(CodecId::Vp9, "libvpx-vp9", "vp9-lossless", (176, 144), "yuv420p", 8, &["-lossless", "1", "-cpu-used", "6"]);
}

/// Starting in the middle of a group of pictures (a seek) drops frames quietly until
/// the next key frame; `reset()` forgets everything.
#[test]
fn seek_and_reset() {
    for (id, encoder, base) in [(CodecId::Vp8, "libvpx", VP8), (CodecId::Vp9, "libvpx-vp9", VP9)] {
        if !have_ffmpeg() || !ffmpeg_has("-encoders", encoder) {
            eprintln!("skipping seek_and_reset: ffmpeg with {encoder} not available");
            return;
        }
        let dir = TempDir::new("vpx-seek");
        let extra = with(base, &["-g", "10", "-auto-alt-ref", "0"]);
        let r = reference(&dir, encoder, (176, 144), "yuv420p", 30, &extra);
        let packets = ivf_packets(&r.ivf);
        assert_eq!(packets.len(), 30);
        let mut dec = decoder(id, &Options::new());
        // Packets 5.. : 5..9 are undecodable, 10 is the next key frame.
        let out = decode_all(dec.as_mut(), &packets[5..]);
        assert_eq!(out.len(), 20, "{encoder}");
        for (f, want) in out.iter().zip(&r.frames[10..]) {
            assert!(f.to_packed_bytes() == *want, "{encoder}: after seek");
        }
        assert_eq!(out[0].pts, Some(10));
        dec.reset();
        let again = decode_all(dec.as_mut(), &packets);
        assert_same(&again, &r, encoder);
    }
}

/// Damaged input must never panic: every call returns, with pictures or an error.
#[test]
fn garbage_and_corruption_do_not_panic() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for id in [CodecId::Vp8, CodecId::Vp9] {
        let mut dec = decoder(id, &options(&[("threads", "2")]));
        for len in [0usize, 1, 2, 3, 9, 10, 11, 64, 4096] {
            let data: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
            let _ = dec.send_packet(&Packet::new(0, data));
            while dec.receive_frame().is_ok() {}
        }
        dec.flush().unwrap();
        loop {
            match dec.receive_frame() {
                Ok(_) => {}
                Err(Error::Eof) => break,
                Err(e) => panic!("unexpected {e}"),
            }
        }
    }
    let streams = [(CodecId::Vp8, "libvpx", VP8), (CodecId::Vp9, "libvpx-vp9", VP9)];
    for (id, encoder, base) in streams {
        if !have_ffmpeg() || !ffmpeg_has("-encoders", encoder) {
            continue;
        }
        let dir = TempDir::new("vpx-fuzz");
        let r = reference(&dir, encoder, (176, 144), "yuv420p", 12, base);
        let packets = ivf_packets(&r.ivf);
        for round in 0..150 {
            let mut damaged = packets.clone();
            for _ in 0..1 + rnd() % 3 {
                let p = &mut damaged[(rnd() as usize) % packets.len()];
                if p.data.is_empty() {
                    continue;
                }
                let at = (rnd() as usize) % p.data.len();
                match round % 3 {
                    0 => p.data[at] ^= 1 << (rnd() % 8),
                    1 => p.data.truncate(at),
                    _ => p.data[at.min(15)] = rnd() as u8,
                }
            }
            let mut dec = decoder(id, &options(&[("threads", if round % 2 == 0 { "1" } else { "3" })]));
            for p in &damaged {
                let _ = dec.send_packet(p);
                while dec.receive_frame().is_ok() {}
            }
            let _ = dec.flush();
            while dec.receive_frame().is_ok() {}
        }
    }
}

/// Oversized pictures are refused before anything is allocated.
#[test]
fn max_pixels_is_enforced() {
    for (id, encoder, base) in [(CodecId::Vp8, "libvpx", VP8), (CodecId::Vp9, "libvpx-vp9", VP9)] {
        if !have_ffmpeg() || !ffmpeg_has("-encoders", encoder) {
            eprintln!("skipping max_pixels_is_enforced: ffmpeg with {encoder} not available");
            return;
        }
        let dir = TempDir::new("vpx-max");
        let r = reference(&dir, encoder, (176, 144), "yuv420p", 2, base);
        let packets = ivf_packets(&r.ivf);
        let mut dec = decoder(id, &options(&[("max_pixels", "1000")]));
        assert!(matches!(dec.send_packet(&packets[0]), Err(Error::Unsupported(_))), "{encoder}");
    }
}
