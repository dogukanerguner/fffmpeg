//! H.264: OpenH264 decoder and encoder bridges, checked against ffmpeg where available.
#![cfg(feature = "openh264")]
mod common;
use common::*;
use fffmpeg_core::h26x::{annexb_nals, annexb_to_length_prefixed, is_mp4_extradata, length_prefixed_nals, AvcConfig};
use fffmpeg_core::{CodecId, CodecParameters, Error, Frame, Options, Packet, PixelFormat, Rational};

fn decoder(extradata: &[u8]) -> Box<dyn fffmpeg_core::Decoder> {
    let reg = registry();
    let desc = reg.decoder(CodecId::H264).expect("h264 decoder registered");
    assert_eq!(desc.name, "libopenh264");
    let mut p = CodecParameters::new(CodecId::H264);
    p.extradata = extradata.to_vec();
    (desc.decoder.unwrap())(&p, &Options::new()).unwrap()
}

fn encoder(cfg: &fffmpeg_core::EncoderConfig) -> Box<dyn fffmpeg_core::Encoder> {
    let reg = registry();
    let desc = reg.encoder_by_name("libopenh264").expect("libopenh264 encoder registered");
    assert_eq!(desc.id, CodecId::H264);
    (desc.encoder.unwrap())(cfg).unwrap_or_else(|e| panic!("make encoder: {e}"))
}

struct Reference {
    /// Annex B access units in decode order with their timestamps.
    packets: Vec<Packet>,
    /// ffmpeg's decoded frames in presentation order.
    frames: Vec<Vec<u8>>,
    width: usize,
    height: usize,
}

/// Encode a test clip with libx264 and collect packets + ffmpeg's own decode of it.
fn x264_reference(dir: &TempDir, size: (usize, usize), frames: usize, x264: &[&str]) -> Reference {
    let (w, h) = size;
    let mp4 = dir.path("ref.mp4");
    let src = format!("testsrc2=s={w}x{h}:r=25");
    let n = frames.to_string();
    let mut args =
        vec!["-f", "lavfi", "-i", src.as_str(), "-frames:v", n.as_str(), "-c:v", "libx264", "-pix_fmt", "yuv420p"];
    args.extend_from_slice(x264);
    args.push(s(&mp4));
    ffmpeg(&args);
    let es = dir.path("ref.h264");
    ffmpeg(&["-i", s(&mp4), "-c", "copy", "-bsf:v", "h264_mp4toannexb", "-f", "h264", s(&es)]);
    let yuv = dir.path("ref.yuv");
    ffmpeg(&["-i", s(&mp4), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", s(&yuv)]);

    let meta = probe_packets(&mp4);
    let units = split_access_units(&std::fs::read(&es).unwrap());
    assert_eq!(units.len(), meta.len(), "access unit splitter disagrees with ffprobe");
    let tb = Rational::new(1, 12800);
    let packets = units
        .into_iter()
        .zip(&meta)
        .map(|(data, &(pts, dts, duration, key))| {
            let mut p = Packet::new(0, data);
            p.pts = Some(pts);
            p.dts = Some(dts);
            p.duration = duration;
            p.key = key;
            p.time_base = tb;
            p
        })
        .collect();
    let frames = raw_frames(&std::fs::read(&yuv).unwrap(), PixelFormat::Yuv420p, w, h);
    Reference { packets, frames, width: w, height: h }
}

/// Decode `r` with our decoder and compare with ffmpeg's decode: same number of
/// frames, presentation order, the right timestamps and
///
/// * streams without B-frames: every frame bit-exact;
/// * streams with B-frames: OpenH264 2.7.0 itself deviates from the standard by a few
///   code values in a handful of pixels of some B-frames (verified to be independent
///   of this bridge and of the NEON assembly: a C-only OpenH264 build fed NAL by NAL
///   produces the same bytes). Those frames must stay visually identical
///   (PSNR ≥ 60 dB, no sample off by more than 8) and most frames must still be exact.
fn check_against_ffmpeg(r: &Reference, extradata: &[u8], packets: &[Packet], what: &str, has_b_frames: bool) {
    let mut dec = decoder(extradata);
    let out = decode_all(dec.as_mut(), packets);
    assert_eq!(out.len(), r.frames.len(), "{what}: frame count");
    let mut want_pts: Vec<i64> = r.packets.iter().map(|p| p.pts.unwrap()).collect();
    want_pts.sort_unstable();
    let mut inexact = 0;
    for (i, f) in out.iter().enumerate() {
        assert_eq!((f.width, f.height), (r.width, r.height), "{what}: frame {i} size");
        assert_eq!(f.format, PixelFormat::Yuv420p);
        assert_eq!(f.pts, Some(want_pts[i]), "{what}: frame {i} pts");
        assert_eq!(f.time_base, Rational::new(1, 12800));
        let got = f.to_packed_bytes();
        if got == r.frames[i] {
            continue;
        }
        assert!(has_b_frames, "{what}: frame {i} differs from ffmpeg's decode");
        inexact += 1;
        let q = psnr(&got, &r.frames[i], 8);
        let worst = got.iter().zip(&r.frames[i]).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(
            q >= 60.0 && worst <= 8,
            "{what}: frame {i} deviates too much from ffmpeg (PSNR {q:.1} dB, max diff {worst})"
        );
    }
    assert!(inexact * 2 <= out.len(), "{what}: {inexact} of {} frames are not bit-exact", out.len());
    if inexact > 0 {
        eprintln!(
            "{what}: {inexact} of {} frames deviate slightly from ffmpeg (OpenH264 B-frame inexactness)",
            out.len()
        );
    }
    assert!(out[0].key, "{what}: first frame must be a keyframe");
}

/// Convert Annex B packets into MP4 form (avcC + length-prefixed NALs without
/// in-band parameter sets).
fn to_mp4_form(packets: &[Packet]) -> (Vec<u8>, Vec<Packet>) {
    let avcc = AvcConfig::from_annexb(&packets[0].data).expect("SPS/PPS in the first access unit").to_avcc();
    let out = packets
        .iter()
        .map(|p| {
            let mut data = Vec::new();
            for nal in annexb_nals(&p.data) {
                if matches!(nal[0] & 0x1f, 7 | 8) {
                    continue;
                }
                data.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                data.extend_from_slice(nal);
            }
            let mut q = p.clone();
            q.data = data;
            q
        })
        .collect();
    (avcc, out)
}

fn decode_case(tag: &str, size: (usize, usize), frames: usize, x264: &[&str], expect_reorder: bool) {
    if !have_ffmpeg() || !ffmpeg_has("-encoders", "libx264") {
        return;
    }
    let dir = TempDir::new(tag);
    let r = x264_reference(&dir, size, frames, x264);
    let reordered = r.packets.windows(2).any(|w| w[1].pts < w[0].pts);
    assert_eq!(reordered, expect_reorder, "{tag}: test stream B-frame expectation");
    // Annex B packets, parameter sets in band.
    check_against_ffmpeg(&r, &[], &r.packets, &format!("{tag} (Annex B)"), reordered);
    // MP4 form: avcC extradata + length-prefixed packets.
    let (avcc, mp4_packets) = to_mp4_form(&r.packets);
    assert!(is_mp4_extradata(&avcc));
    check_against_ffmpeg(&r, &avcc, &mp4_packets, &format!("{tag} (MP4 form)"), reordered);
    // Annex B packets with Annex B extradata and no in-band parameter sets.
    let annexb_extra = AvcConfig::parse(&avcc).unwrap().to_annexb();
    let stripped: Vec<Packet> = mp4_packets
        .iter()
        .map(|p| {
            let mut q = p.clone();
            q.data = fffmpeg_core::h26x::length_prefixed_to_annexb(&p.data, 4).unwrap();
            q
        })
        .collect();
    check_against_ffmpeg(&r, &annexb_extra, &stripped, &format!("{tag} (Annex B extradata)"), reordered);
}

#[test]
fn decode_baseline() {
    decode_case("h264-baseline", (320, 240), 40, &["-profile:v", "baseline", "-g", "15"], false);
}

#[test]
fn decode_main_and_high_without_b_frames_bit_exact() {
    // CABAC, weighted P prediction, multiple references, 8x8 transform: all exact.
    decode_case("h264-main-p", (352, 288), 40, &["-profile:v", "main", "-bf", "0", "-refs", "4", "-g", "25"], false);
    decode_case(
        "h264-high-p",
        (640, 360),
        40,
        &["-profile:v", "high", "-bf", "0", "-refs", "5", "-preset", "slow"],
        false,
    );
    decode_case("h264-high-p-crop", (1282, 722), 6, &["-profile:v", "high", "-bf", "0", "-preset", "veryfast"], false);
    decode_case("h264-intra", (322, 182), 10, &["-profile:v", "high", "-g", "1"], false);
}

#[test]
fn decode_main_with_b_frames() {
    decode_case("h264-main", (352, 288), 50, &["-profile:v", "main", "-bf", "2", "-g", "20"], true);
}

#[test]
fn decode_high_with_b_pyramid_and_many_gops() {
    decode_case(
        "h264-high",
        (640, 360),
        75,
        &["-profile:v", "high", "-bf", "3", "-b-pyramid", "normal", "-g", "12", "-refs", "4"],
        true,
    );
}

#[test]
fn decode_cropped_sizes() {
    // Neither dimension is a multiple of 16: exercises SPS cropping.
    decode_case("h264-crop-a", (318, 178), 20, &["-profile:v", "high", "-bf", "2"], true);
    decode_case("h264-crop-b", (1282, 722), 6, &["-profile:v", "main", "-preset", "veryfast"], true);
}

#[test]
fn decode_open_gop_and_cavlc() {
    decode_case(
        "h264-opengop",
        (320, 180),
        60,
        &["-profile:v", "high", "-bf", "3", "-g", "10", "-x264-params", "open-gop=1"],
        true,
    );
    decode_case("h264-cavlc", (320, 180), 30, &["-profile:v", "main", "-coder", "0", "-bf", "1"], true);
}

#[test]
fn decode_720p_veryfast() {
    decode_case("h264-720p", (1280, 720), 30, &["-preset", "veryfast", "-crf", "23"], true);
}

#[test]
fn unsupported_profiles_are_reported() {
    if !have_ffmpeg() || !ffmpeg_has("-encoders", "libx264") {
        return;
    }
    let dir = TempDir::new("h264-unsupported");
    let cases: [(&str, &[&str], &str); 4] = [
        ("hi10", &["-pix_fmt", "yuv420p10le", "-profile:v", "high10"], "10-bit"),
        ("hi422", &["-pix_fmt", "yuv422p", "-profile:v", "high422"], "4:2:2"),
        ("hi444", &["-pix_fmt", "yuv444p", "-profile:v", "high444"], "4:4:4"),
        ("interlaced", &["-pix_fmt", "yuv420p", "-flags", "+ilme+ildct", "-x264-params", "interlaced=1"], "interlaced"),
    ];
    for (name, args, needle) in cases {
        let es = dir.path(&format!("{name}.h264"));
        let mut a = vec!["-f", "lavfi", "-i", "testsrc2=s=320x240:r=25", "-frames:v", "5", "-c:v", "libx264"];
        a.extend_from_slice(args);
        a.extend_from_slice(&["-f", "h264", s(&es)]);
        ffmpeg(&a);
        let units = split_access_units(&std::fs::read(&es).unwrap());
        // In-band parameter sets: the first packet is refused.
        let mut dec = decoder(&[]);
        let err = dec.send_packet(&Packet::new(0, units[0].clone())).expect_err(name);
        assert!(matches!(err, Error::Unsupported(_)), "{name}: {err}");
        assert!(err.to_string().contains(needle), "{name}: message '{err}' should mention {needle}");
        // avcC extradata: refused when the decoder is created.
        let avcc = AvcConfig::from_annexb(&units[0]).unwrap().to_avcc();
        let reg = registry();
        let mut p = CodecParameters::new(CodecId::H264);
        p.extradata = avcc;
        let err = (reg.decoder(CodecId::H264).unwrap().decoder.unwrap())(&p, &Options::new()).err().expect(name);
        assert!(matches!(err, Error::Unsupported(_)), "{name}: {err}");
    }
}

#[test]
fn garbage_input_never_panics() {
    let mut dec = decoder(&[]);
    let mut seed = 0x9e37_79b9u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for len in [0usize, 1, 3, 4, 5, 17, 100, 1000] {
        let mut data: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
        let _ = dec.send_packet(&Packet::new(0, data.clone()));
        // The same bytes dressed up as NAL units.
        let mut nal = vec![0, 0, 0, 1, 0x67];
        nal.append(&mut data);
        nal.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84]);
        let _ = dec.send_packet(&Packet::new(0, nal));
        loop {
            match dec.receive_frame() {
                Ok(_) => {}
                Err(_) => break,
            }
        }
    }
    dec.flush().unwrap();
    assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
    // Broken avcC records are rejected, not trusted.
    let reg = registry();
    let make = reg.decoder(CodecId::H264).unwrap().decoder.unwrap();
    for extra in [
        &[1u8, 100, 0, 30, 0xff, 0xe1, 0xff, 0xff][..],
        &[1, 2, 3, 4, 5, 6, 7],
        &[1, 100, 0, 30, 0xff, 0xe1, 0, 4, 0x67, 1, 2, 3, 1, 0, 9],
    ] {
        let mut p = CodecParameters::new(CodecId::H264);
        p.extradata = extra.to_vec();
        let _ = make(&p, &Options::new());
    }
    // Length-prefixed packets with lying lengths.
    let avcc = [1u8, 66, 0, 30, 0xff, 0xe0, 0];
    let mut p = CodecParameters::new(CodecId::H264);
    p.extradata = avcc.to_vec();
    if let Ok(mut d) = make(&p, &Options::new()) {
        assert!(d.send_packet(&Packet::new(0, vec![0, 0, 1, 0, 0x65, 1, 2])).is_err());
    }
}

// ------------------------------------------------------------------------------
// Encoder
// ------------------------------------------------------------------------------

#[test]
fn encode_decode_round_trip() {
    let (w, h, n) = (320, 240, 30);
    let clip = synth_clip(PixelFormat::Yuv420p, w, h, n, 30);
    let cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 30);
    let mut enc = encoder(&cfg);
    assert_eq!(enc.params().codec_id, CodecId::H264);
    assert_eq!((enc.params().width, enc.params().height), (w, h));
    assert_eq!(enc.params().profile, Some(100));
    // Annex B mode: extradata holds Annex B parameter sets.
    assert!(!is_mp4_extradata(&enc.params().extradata));
    assert!(AvcConfig::from_annexb(&enc.params().extradata).is_some());
    let packets = encode_all(enc.as_mut(), &clip);
    assert_eq!(packets.len(), n);
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.pts, Some(i as i64));
        assert_eq!(p.dts, p.pts);
        assert_eq!(p.duration, 1);
        assert_eq!(p.time_base, Rational::new(1, 30));
        assert_eq!(p.key, i == 0, "only the first frame is an IDR in a 30 frame clip");
        assert!(p.data.starts_with(&[0, 0, 0, 1]));
    }
    // Keyframes carry SPS and PPS in band.
    let types: Vec<u8> = annexb_nals(&packets[0].data).iter().map(|n| n[0] & 0x1f).collect();
    assert!(types.contains(&7) && types.contains(&8) && types.contains(&5), "{types:?}");

    let mut dec = decoder(&[]);
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out.len(), n);
    for (i, f) in out.iter().enumerate() {
        assert_eq!(f.pts, Some(i as i64));
        assert_eq!(f.duration, 1);
    }
    let q = mean_psnr(&packed(&clip), &packed(&out), 8);
    assert!(q > 30.0, "PSNR {q:.2} dB at default settings");
}

#[test]
fn global_header_produces_avcc_and_length_prefixed_packets() {
    let (w, h, n) = (176, 144, 12);
    let clip = synth_clip(PixelFormat::Yuv420p, w, h, n, 25);
    let mut cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 25);
    cfg.global_header = true;
    cfg.options = options(&[("g", "5")]);
    let mut enc = encoder(&cfg);
    let extra = enc.params().extradata.clone();
    assert!(is_mp4_extradata(&extra));
    let avc = AvcConfig::parse(&extra).unwrap();
    assert_eq!(avc.nal_length_size, 4);
    assert_eq!((avc.sps.len(), avc.pps.len()), (1, 1));
    let sps = fffmpeg_codecs_video::h264_sps::parse_sps(&avc.sps[0]).unwrap();
    assert_eq!((sps.width, sps.height), (w, h));
    let packets = encode_all(enc.as_mut(), &clip);
    assert_eq!(packets.len(), n);
    for (i, p) in packets.iter().enumerate() {
        let nals = length_prefixed_nals(&p.data, 4).unwrap();
        assert!(!nals.is_empty());
        assert!(nals.iter().all(|n| !matches!(n[0] & 0x1f, 7 | 8)), "no in-band parameter sets");
        assert_eq!(p.key, i % 5 == 0, "g=5: packet {i}");
        assert_eq!(p.key, nals.iter().any(|n| n[0] & 0x1f == 5));
    }
    let mut dec = decoder(&extra);
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out.len(), n);
    assert!(mean_psnr(&packed(&clip), &packed(&out), 8) > 30.0);
    // Seeking: reset, then start from the second keyframe.
    dec.reset();
    let out = decode_all(dec.as_mut(), &packets[5..]);
    assert_eq!(out.len(), n - 5);
    assert_eq!(out[0].pts, Some(5));
    // Seeking into the middle of a GOP: undecodable frames are dropped quietly.
    dec.reset();
    let out = decode_all(dec.as_mut(), &packets[7..]);
    assert_eq!(out.first().map(|f| f.pts), Some(Some(10)));
    assert_eq!(out.len(), 2);
}

#[test]
fn encoder_options() {
    let (w, h, n) = (320, 240, 20);
    let clip = synth_clip(PixelFormat::Yuv420p, w, h, n, 30);
    let size = |opts: &[(&str, &str)], bit_rate: u64| -> (usize, Vec<Packet>) {
        let mut cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 30);
        cfg.options = options(opts);
        cfg.params.bit_rate = bit_rate;
        let mut enc = encoder(&cfg);
        let p = encode_all(enc.as_mut(), &clip);
        assert_eq!(p.len(), n, "{opts:?}");
        (p.iter().map(|p| p.data.len()).sum(), p)
    };
    // Constant QP: lower QP → more bits, monotonically.
    let (q18, _) = size(&[("qp", "18")], 0);
    let (q28, _) = size(&[("qp", "28")], 0);
    let (q40, _) = size(&[("crf", "40")], 0);
    assert!(q18 > q28 && q28 > q40, "qp sizes {q18} {q28} {q40}");
    // Bitrate mode follows the target roughly (20 frames at 30 fps = 2/3 s).
    let (lo, _) = size(&[], 200_000);
    let (hi, _) = size(&[], 2_000_000);
    assert!(hi > lo * 2, "bitrate sizes {lo} {hi}");
    // Profiles and entropy coder end up in the SPS / PPS.
    for (profile, idc) in [("baseline", 66), ("main", 77), ("high", 100)] {
        let mut cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 30);
        cfg.options = options(&[("profile", profile)]);
        let enc = encoder(&cfg);
        assert_eq!(enc.params().profile, Some(idc), "{profile}");
    }
    // CABAC is smaller than CAVLC at the same QP.
    let (cabac, _) = size(&[("qp", "26"), ("coder", "cabac")], 0);
    let (cavlc, _) = size(&[("qp", "26"), ("coder", "cavlc")], 0);
    assert!(cabac < cavlc, "cabac {cabac} vs cavlc {cavlc}");
    // GOP length.
    let (_, p) = size(&[("g", "7"), ("scenecut", "0")], 0);
    let keys: Vec<usize> = p.iter().enumerate().filter(|(_, p)| p.key).map(|(i, _)| i).collect();
    assert_eq!(keys, vec![0, 7, 14]);
    // Slices / threads still give a decodable stream with every frame.
    let (_, p) = size(&[("threads", "4"), ("slices", "4"), ("preset", "veryfast")], 0);
    let slices = annexb_nals(&p[1].data).iter().filter(|n| n[0] & 0x1f == 1).count();
    assert_eq!(slices, 4);
    let mut dec = decoder(&[]);
    assert_eq!(decode_all(dec.as_mut(), &p).len(), n);

    // Bad settings are errors, not panics.
    let reg = registry();
    let make = reg.encoder_by_name("libopenh264").unwrap().encoder.unwrap();
    for (opts, dims) in [
        (vec![("profile", "high10")], (w, h)),
        (vec![("qp", "99")], (w, h)),
        (vec![("rc_mode", "nonsense")], (w, h)),
        (vec![("level", "9.9")], (w, h)),
        (vec![("g", "abc")], (w, h)),
        (vec![], (321, 240)),
        (vec![], (0, 0)),
        (vec![], (8192, 4320)),
    ] {
        let mut cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, dims.0, dims.1, 30);
        cfg.options = options(&opts);
        assert!(make(&cfg).is_err(), "{opts:?} {dims:?} should be rejected");
    }
    // Frames that do not match the configuration are refused.
    let cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 30);
    let mut enc = encoder(&cfg);
    let wrong = synth_frame(PixelFormat::Yuv420p, 160, 120, 0);
    assert!(enc.send_frame(&Frame::Video(wrong)).is_err());
    let wrong = synth_frame(PixelFormat::Yuv444p, w, h, 0);
    assert!(enc.send_frame(&Frame::Video(wrong)).is_err());
}

#[test]
fn colour_and_aspect_ratio_survive() {
    let (w, h) = (320, 240);
    let mut cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 25);
    cfg.params.sar = Rational::new(4, 3);
    cfg.params.color = fffmpeg_core::ColorInfo {
        range: fffmpeg_core::ColorRange::Full,
        matrix: fffmpeg_core::ColorMatrix::Bt709,
        primaries: 1,
        transfer: 1,
    };
    let mut enc = encoder(&cfg);
    let clip = synth_clip(PixelFormat::Yuv420p, w, h, 3, 25);
    let packets = encode_all(enc.as_mut(), &clip);
    let mut dec = decoder(&[]);
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].sar, Rational::new(4, 3));
    assert_eq!(out[0].color, cfg.params.color);
}

#[test]
fn frames_without_timestamps_get_consecutive_ones() {
    let (w, h) = (160, 120);
    let mut cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 25);
    cfg.time_base = Rational::new(1, 90000);
    let mut enc = encoder(&cfg);
    let mut clip = synth_clip(PixelFormat::Yuv420p, w, h, 4, 25);
    for f in &mut clip {
        f.pts = None;
        f.duration = 0;
    }
    let packets = encode_all(enc.as_mut(), &clip);
    let pts: Vec<i64> = packets.iter().map(|p| p.pts.unwrap()).collect();
    assert_eq!(pts, vec![0, 3600, 7200, 10800]);
    assert!(packets.iter().all(|p| p.duration == 3600 && p.time_base == Rational::new(1, 90000)));
}

/// Our encoder's output must be a clean stream for ffmpeg, with every frame present
/// and decent quality.
#[test]
fn ffmpeg_accepts_our_streams() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("h264-enc");
    for (tag, w, h, n, opts, bit_rate) in [
        ("default", 640usize, 360usize, 40usize, vec![], 0u64),
        ("baseline-bitrate", 320, 240, 30, vec![("profile", "baseline")], 600_000),
        ("main-slices", 1280, 720, 12, vec![("profile", "main"), ("threads", "4")], 0),
        ("qp", 352, 288, 20, vec![("qp", "24"), ("g", "8")], 0),
    ] {
        let clip = synth_clip(PixelFormat::Yuv420p, w, h, n, 30);
        let mut cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 30);
        cfg.options = options(&opts);
        cfg.params.bit_rate = bit_rate;
        let mut enc = encoder(&cfg);
        let packets = encode_all(enc.as_mut(), &clip);
        let es = dir.path(&format!("{tag}.h264"));
        std::fs::write(&es, packets.iter().flat_map(|p| p.data.clone()).collect::<Vec<u8>>()).unwrap();
        // No decoding errors or warnings at all.
        let log = ffmpeg(&["-i", s(&es), "-f", "null", "-"]);
        assert!(log.trim().is_empty(), "{tag}: ffmpeg complained:\n{log}");
        assert_eq!(probe_frame_count(&es), n, "{tag}: frame count seen by ffprobe");
        let yuv = dir.path(&format!("{tag}.yuv"));
        ffmpeg(&["-i", s(&es), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", s(&yuv)]);
        let decoded = raw_frames(&std::fs::read(&yuv).unwrap(), PixelFormat::Yuv420p, w, h);
        assert_eq!(decoded.len(), n, "{tag}");
        let q = mean_psnr(&packed(&clip), &decoded, 8);
        assert!(q > 30.0, "{tag}: PSNR {q:.2} dB");
        // And our own decoder agrees with ffmpeg bit for bit on our own stream.
        let mut dec = decoder(&[]);
        let ours = decode_all(dec.as_mut(), &packets);
        assert!(packed(&ours) == decoded, "{tag}: our decode differs from ffmpeg's");
        // Stream properties as ffprobe sees them.
        let info = ffprobe(&[
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt,profile",
            "-of",
            "csv=p=0",
            s(&es),
        ]);
        assert!(info.contains(&format!("{w},{h},yuv420p")), "{tag}: {info}");
    }

    // MP4 form: wrap avcC + length-prefixed packets back into Annex B and check again.
    let (w, h, n) = (320, 240, 15);
    let clip = synth_clip(PixelFormat::Yuv420p, w, h, n, 30);
    let mut cfg = encoder_config(CodecId::H264, PixelFormat::Yuv420p, w, h, 30);
    cfg.global_header = true;
    let mut enc = encoder(&cfg);
    let extra = enc.params().extradata.clone();
    let packets = encode_all(enc.as_mut(), &clip);
    let mut stream = AvcConfig::parse(&extra).unwrap().to_annexb();
    for p in &packets {
        stream.extend_from_slice(&fffmpeg_core::h26x::length_prefixed_to_annexb(&p.data, 4).unwrap());
    }
    let es = dir.path("global.h264");
    std::fs::write(&es, &stream).unwrap();
    let log = ffmpeg(&["-i", s(&es), "-f", "null", "-"]);
    assert!(log.trim().is_empty(), "global header stream: {log}");
    assert_eq!(probe_frame_count(&es), n);
    let _ = annexb_to_length_prefixed(&stream);
}
