//! The video encoders go down to the bitrate that a live output still has room for, and up
//! again (`fffmpeg_core::rate_wish`).
use fffmpeg_core::{
    rate_wish, CodecId, CodecParameters, EncoderConfig, Error, Frame, PixelFormat, Rational, VideoFrame,
};
use std::sync::atomic::Ordering;

const FRAMES: usize = 360;

/// Kilobits per second in each third of the pictures: with the full rate, a quarter, all of it.
fn thirds(encoder: &str, name: &str) -> Option<[f64; 3]> {
    let r = fffmpeg::registry();
    let make = r.encoder_by_name(encoder)?.encoder?;
    let mut p = CodecParameters::video(CodecId::H264, 640, 360, PixelFormat::Yuv420p);
    p.frame_rate = Rational::new(30, 1);
    p.bit_rate = 2_000_000;
    let mut c = EncoderConfig::new(p, Rational::new(1, 30));
    for (k, v) in [
        ("maxrate", "2M"),
        ("bufsize", "2M"),
        ("g", "60"),
        ("bf", "0"),
        ("preset", "veryfast"),
        (rate_wish::WISHES, name),
    ] {
        c.options.set(k, v);
    }
    // (a machine without a hardware encoder)
    let mut e = make(&c).ok()?;
    let shared = rate_wish::shared(name);
    assert_eq!(shared.full.load(Ordering::Relaxed), 2_000_000, "{encoder}");
    let (mut sizes, mut x) = ([0; 3], 1u32);
    let mut take = |e: &mut Box<dyn fffmpeg_core::Encoder>| loop {
        match e.receive_packet() {
            Ok(p) => sizes[(p.pts.unwrap() as usize * 3 / FRAMES).min(2)] += p.data.len(),
            Err(Error::Again | Error::Eof) => return,
            Err(e) => panic!("{e}"),
        }
    };
    for n in 0..FRAMES {
        shared.limit.store(if n * 3 / FRAMES == 1 { 500_000 } else { 0 }, Ordering::Relaxed);
        let mut f = VideoFrame::new(PixelFormat::Yuv420p, 640, 360);
        for (i, plane) in f.planes.iter_mut().enumerate() {
            for (j, b) in plane.data.iter_mut().enumerate() {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let (at, row) = (j % plane.stride, j / plane.stride);
                *b = if i == 0 { ((at + 3 * n) ^ (row + n)) as u8 / 2 + (x >> 27) as u8 } else { 128 };
            }
        }
        (f.pts, f.duration, f.time_base) = (Some(n as i64), 1, Rational::new(1, 30));
        e.send_frame(&Frame::Video(f)).unwrap();
        take(&mut e);
    }
    e.flush().unwrap();
    take(&mut e);
    Some(sizes.map(|s| s as f64 * 8.0 / (FRAMES as f64 / 3.0 / 30.0) / 1000.0))
}

#[test]
fn encoders_change_their_rate() {
    for encoder in ["libx264", "libfffh264", "h264_videotoolbox"] {
        let Some([a, b, c]) = thirds(encoder, encoder) else {
            eprintln!("{encoder}: not here");
            continue;
        };
        eprintln!("{encoder}: {a:.0} {b:.0} {c:.0} kbit/s");
        // (the pictures in the look-ahead are late by up to a second or two of four)
        assert!((1500.0..2400.0).contains(&a) && (400.0..1100.0).contains(&b) && c > 1.5 * b, "{encoder}: {a} {b} {c}");
    }
}
