//! Hardware encoders: output validated with ffmpeg and by round trip through our decoders.
#![cfg(target_os = "macos")]
mod common;
use common::*;
use fffmpeg_core::h26x::{annexb_nals, length_prefixed_nals};
use fffmpeg_core::*;
use fffmpeg_videotoolbox::bitstream::{parse_h264_sps, parse_hevc_sps, Nal, ParamSets};

fn gen_raw(t: &TempDir, name: &str, source: &str, w: usize, h: usize, n: usize, fmt: PixelFormat) -> Vec<VideoFrame> {
    let path = t.s(name);
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("{source}=size={w}x{h}:rate=25"),
        "-frames:v",
        &n.to_string(),
        "-pix_fmt",
        fmt.name(),
        "-f",
        "rawvideo",
        &path,
    ]);
    read_raw_frames(&t.path(name), fmt, w, h, Rational::new(1, 25))
}

fn config(id: CodecId, w: usize, h: usize, fmt: PixelFormat, opts: &[(&str, &str)]) -> EncoderConfig {
    let mut p = CodecParameters::video(id, w, h, fmt);
    p.frame_rate = Rational::new(25, 1);
    let mut cfg = EncoderConfig::new(p, Rational::new(1, 25));
    for (k, v) in opts {
        cfg.options.set(*k, *v);
    }
    cfg
}

fn encode(name: &str, cfg: &EncoderConfig, frames: &[VideoFrame]) -> (CodecParameters, Vec<Packet>) {
    let reg = registry();
    let desc = reg.encoder_by_name(name).unwrap();
    assert_eq!(desc.name, name);
    let mut enc = (desc.encoder.unwrap())(cfg).unwrap();
    let params = enc.params().clone();
    let packets = encode_all(enc.as_mut(), frames.iter().cloned().map(Frame::Video));
    (params, packets)
}

/// Timestamp contract: every input pts appears once, dts strictly increases, dts <= pts.
fn check_timestamps(packets: &[Packet], n: usize, reorder: bool) {
    assert_eq!(packets.len(), n, "one packet per frame");
    let mut pts: Vec<i64> = packets.iter().map(|p| p.pts.unwrap()).collect();
    pts.sort_unstable();
    assert_eq!(pts, (0..n as i64).collect::<Vec<_>>(), "pts must be exactly the input pts");
    let mut last = i64::MIN;
    for p in packets {
        let (pts, dts) = (p.pts.unwrap(), p.dts.unwrap());
        assert!(dts > last, "dts must increase strictly ({dts} after {last})");
        assert!(dts <= pts, "dts {dts} > pts {pts}");
        assert_eq!(p.duration, 1);
        assert_eq!(p.time_base, Rational::new(1, 25));
        last = dts;
    }
    assert!(packets[0].key, "first packet must be a keyframe");
    assert_eq!(packets[0].pts, Some(0));
    if reorder {
        // pts are never shifted: the reorder delay shows up as a negative first dts.
        assert!(packets[0].dts.unwrap() < 0, "first dts should be negative with B-frames");
        assert!(packets.iter().any(|p| p.dts != p.pts));
        // The delay is exactly what the stream needs: some packet has dts == pts.
        assert!(packets.iter().any(|p| p.dts == p.pts));
    } else {
        assert!(packets.iter().all(|p| p.dts == p.pts));
    }
}

/// Write packets as an elementary stream, let ffmpeg validate + decode it; returns the decode.
fn ffmpeg_decode(t: &TempDir, name: &str, packets: &[Packet], pix_fmt: &str) -> Vec<u8> {
    let path = t.s(name);
    let mut es = Vec::new();
    for p in packets {
        es.extend_from_slice(&p.data);
    }
    std::fs::write(&path, &es).unwrap();
    let err = ffmpeg(&["-i", &path, "-f", "null", "-"]);
    assert!(err.trim().is_empty(), "ffmpeg complained about {name}:\n{err}");
    let out = t.s(&format!("{name}.yuv"));
    ffmpeg(&["-i", &path, "-f", "rawvideo", "-pix_fmt", pix_fmt, &out]);
    std::fs::read(&out).unwrap()
}

fn source_bytes(frames: &[VideoFrame]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        f.write_packed(&mut out);
    }
    out
}

#[test]
fn h264_encode_quality_ladder() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("h264enc");
    let (w, h, n) = (1280, 720, 60);
    let frames = gen_raw(&t, "src.yuv", "testsrc2", w, h, n, PixelFormat::Yuv420p);
    let src = source_bytes(&frames);
    let mut results = Vec::new();
    for q in ["30", "65", "90"] {
        let cfg = config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("q", q)]);
        let (params, packets) = encode("h264_videotoolbox", &cfg, &frames);
        assert!(params.extradata.is_empty(), "no global header requested");
        check_timestamps(&packets, n, true);
        // Annex B with parameter sets in front of the keyframe.
        let nals = annexb_nals(&packets[0].data);
        assert_eq!(nals[0][0] & 0x1f, 7, "keyframe must start with the SPS");
        assert_eq!(nals[1][0] & 0x1f, 8);
        let sps = parse_h264_sps(nals[0]).unwrap();
        assert_eq!((sps.width, sps.height, sps.profile), (w, h, 100));
        let decoded = ffmpeg_decode(&t, &format!("q{q}.h264"), &packets, "yuv420p");
        assert_eq!(decoded.len(), src.len(), "ffmpeg must decode all {n} frames");
        let psnr = psnr_bytes(&decoded, &src, 8);
        let size: usize = packets.iter().map(|p| p.data.len()).sum();
        println!("h264_videotoolbox q={q}: {size} bytes, PSNR {psnr:.2} dB");
        results.push((size, psnr));
    }
    assert!(results[0].0 < results[1].0 && results[1].0 < results[2].0, "size must grow with quality: {results:?}");
    assert!(results[0].1 < results[1].1 && results[1].1 < results[2].1, "PSNR must grow with quality: {results:?}");
    assert!(results[1].1 > 36.0, "q=65 should look good: {results:?}");
}

#[test]
fn hevc_encode_main_and_main10() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("hevcenc");
    let (w, h, n) = (1280, 720, 50);
    for (fmt, depth, profile_idc) in [(PixelFormat::Yuv420p, 8, 1u8), (PixelFormat::Yuv420p10le, 10, 2)] {
        let frames = gen_raw(&t, "src.yuv", "testsrc2", w, h, n, fmt);
        let src = source_bytes(&frames);
        let mut prev: Option<(usize, f64)> = None;
        for q in ["40", "75"] {
            let cfg = config(CodecId::Hevc, w, h, fmt, &[("q", q)]);
            let (_, packets) = encode("hevc_videotoolbox", &cfg, &frames);
            check_timestamps(&packets, n, true);
            let nals = annexb_nals(&packets[0].data);
            let types: Vec<u8> = nals.iter().map(|n| Nal::Hevc.unit_type(n)).collect();
            assert_eq!(&types[..3], &[32, 33, 34], "keyframe must start with VPS, SPS, PPS");
            let sps = parse_hevc_sps(nals[1]).unwrap();
            assert_eq!((sps.width, sps.height, sps.bit_depth_luma, sps.profile_idc()), (w, h, depth, profile_idc));
            let decoded = ffmpeg_decode(&t, &format!("q{q}.hevc"), &packets, fmt.name());
            assert_eq!(decoded.len(), src.len());
            let psnr = psnr_bytes(&decoded, &src, depth);
            let size: usize = packets.iter().map(|p| p.data.len()).sum();
            println!("hevc_videotoolbox {fmt} q={q}: {size} bytes, PSNR {psnr:.2} dB");
            if let Some((s, p)) = prev {
                assert!(size > s && psnr > p);
            }
            assert!(psnr > 33.0);
            prev = Some((size, psnr));
        }
    }
}

#[test]
fn global_header_and_round_trip() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("gh");
    let (w, h, n) = (638, 358, 40);
    let frames = gen_raw(&t, "src.yuv", "mandelbrot", w, h, n, PixelFormat::Yuv420p);
    let src = source_bytes(&frames);
    let reg = registry();
    for (name, id, nal) in
        [("h264_videotoolbox", CodecId::H264, Nal::H264), ("hevc_videotoolbox", CodecId::Hevc, Nal::Hevc)]
    {
        let mut cfg = config(id, w, h, PixelFormat::Yuv420p, &[("q", "70")]);
        cfg.global_header = true;
        let (params, packets) = encode(name, &cfg, &frames);
        check_timestamps(&packets, n, true);
        assert_eq!(params.extradata[0], 1, "{name}: extradata must be an avcC / hvcC record");
        assert_eq!((params.width, params.height, params.codec_id), (w, h, id));
        let (sets, ls) = ParamSets::from_extradata(nal, &params.extradata).unwrap();
        assert_eq!(ls, Some(4));
        assert!(sets.is_complete(nal));
        // Packets are length prefixed and carry no parameter sets: the ones announced up
        // front (taken from a throw-away session) match the real session's.
        let mut annexb = Vec::new();
        for (i, p) in packets.iter().enumerate() {
            let nals = length_prefixed_nals(&p.data, 4).unwrap();
            assert!(!nals.is_empty());
            assert!(
                nals.iter().all(|x| !nal.is_parameter_set(nal.unit_type(x))),
                "{name}: in-band parameter sets in packet {i}"
            );
            assert_eq!(
                p.key,
                nals.iter().any(|x| nal.is_keyframe_type(nal.unit_type(x))),
                "{name}: key flag of packet {i}"
            );
            let mut q = p.clone();
            q.data = if p.key { sets.to_annexb() } else { Vec::new() };
            q.data.extend_from_slice(&fffmpeg_core::h26x::length_prefixed_to_annexb(&p.data, 4).unwrap());
            annexb.push(q);
        }
        // ffmpeg accepts the stream rebuilt from extradata + packets...
        let decoded =
            ffmpeg_decode(&t, &format!("gh.{}", if nal == Nal::H264 { "h264" } else { "hevc" }), &annexb, "yuv420p");
        assert_eq!(decoded.len(), src.len());
        let psnr = psnr_bytes(&decoded, &src, 8);
        assert!(psnr > 33.0, "{name}: PSNR {psnr}");
        // Exactly what a muxer stores (extradata record + length prefixed samples +
        // dts / composition offsets) is a valid file for ffmpeg, frame for frame.
        let mov = t.s("gh.mov");
        let (tag, cfg_tag): (&[u8; 4], &[u8; 4]) =
            if nal == Nal::H264 { (b"avc1", b"avcC") } else { (b"hvc1", b"hvcC") };
        write_mov(&mov, tag, w, h, 25, &packets, Some((cfg_tag, &params.extradata)));
        let err = ffmpeg(&["-i", &mov, "-f", "null", "-"]);
        assert!(err.trim().is_empty(), "{name}: ffmpeg complained about the muxed file:\n{err}");
        let muxed = t.s("gh.mov.yuv");
        ffmpeg(&["-i", &mov, "-f", "rawvideo", "-pix_fmt", "yuv420p", &muxed]);
        assert!(
            std::fs::read(&muxed).unwrap() == decoded,
            "{name}: muxed decode differs from the elementary stream decode"
        );
        // ffprobe sees our timestamps (shifted so that the first dts is 0).
        let shift = -packets[0].dts.unwrap();
        let probed = probe_packets(&mov);
        assert_eq!(probed.len(), packets.len());
        for (pp, p) in probed.iter().zip(&packets) {
            assert_eq!(
                (pp.0, pp.1, pp.2),
                (p.pts.unwrap() + shift, p.dts.unwrap() + shift, p.key),
                "{name}: container timestamps"
            );
        }
        // ...and our own decoder, fed exactly what a muxer would store, reproduces ffmpeg's
        // decode bit for bit, in presentation order.
        let mut dec = reg.make_decoder(&params, &Options::new()).unwrap();
        let out = decode_all(dec.as_mut(), &packets);
        assert_presentation_order(&out);
        assert!(frames_to_bytes(&out) == decoded, "{name}: round trip differs from ffmpeg's decode");
    }
}

#[test]
fn rate_control_and_options() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("rc");
    let (w, h, n) = (1280, 720, 150);
    let frames = gen_raw(&t, "src.yuv", "testsrc2", w, h, n, PixelFormat::Yuv420p);
    for (name, id) in [("h264_videotoolbox", CodecId::H264), ("hevc_videotoolbox", CodecId::Hevc)] {
        // Average bit rate.
        let mut cfg = config(id, w, h, PixelFormat::Yuv420p, &[]);
        cfg.params.bit_rate = 2_000_000;
        let (params, packets) = encode(name, &cfg, &frames);
        assert_eq!(params.bit_rate, 2_000_000);
        let bits: usize = packets.iter().map(|p| p.data.len() * 8).sum();
        let rate = bits as f64 / (n as f64 / 25.0);
        println!("{name}: asked 2000 kb/s, got {:.0} kb/s", rate / 1000.0);
        assert!((1_000_000.0..3_200_000.0).contains(&rate), "{name}: bit rate {rate}");

        // No B-frames: dts == pts; short GOP: keyframes every 10 frames.
        let cfg = config(id, w, h, PixelFormat::Yuv420p, &[("bf", "0"), ("g", "10"), ("q", "50")]);
        let (_, packets) = encode(name, &cfg, &frames[..40]);
        check_timestamps(&packets, 40, false);
        let keys: Vec<usize> = packets.iter().enumerate().filter(|(_, p)| p.key).map(|(i, _)| i).collect();
        assert_eq!(keys, vec![0, 10, 20, 30], "{name}: GOP size");

        // crf is accepted and behaves monotonically.
        let size_at = |crf: &str| -> usize {
            let cfg = config(id, w, h, PixelFormat::Yuv420p, &[("crf", crf)]);
            encode(name, &cfg, &frames[..30]).1.iter().map(|p| p.data.len()).sum()
        };
        let (a, b) = (size_at("18"), size_at("30"));
        assert!(a > b, "{name}: crf 18 ({a}) must be larger than crf 30 ({b})");
    }

    // H.264 profiles / entropy coder end up in the SPS / PPS.
    for (profile, idc, reorder) in [("baseline", 66u8, false), ("main", 77, true), ("high", 100, true)] {
        let cfg = config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("profile", profile), ("level", "4.1")]);
        let (_, packets) = encode("h264_videotoolbox", &cfg, &frames[..20]);
        let nals = annexb_nals(&packets[0].data);
        let sps = parse_h264_sps(nals[0]).unwrap();
        assert_eq!((sps.profile, sps.level), (idc, 41), "profile {profile}");
        check_timestamps(&packets, 20, reorder);
    }
    let reg = registry();
    let make = reg.encoder_by_name("h264_videotoolbox").unwrap().encoder.unwrap();
    assert!(matches!(
        make(&config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("profile", "nonsense")])),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        make(&config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("entropy", "nonsense")])),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        make(&config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("q", "abc")])),
        Err(Error::InvalidArgument(_))
    ));
    assert!(make(&config(CodecId::H264, 0, 0, PixelFormat::Yuv420p, &[])).is_err());
    assert!(make(&config(CodecId::H264, w, h, PixelFormat::Rgb24, &[])).is_err());
    // Wrong frame geometry / format is an error, not a crash.
    let mut enc = make(&config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[])).unwrap();
    assert!(enc.send_frame(&Frame::Video(VideoFrame::black(PixelFormat::Yuv420p, 320, 240))).is_err());
    assert!(enc.send_frame(&Frame::Video(VideoFrame::black(PixelFormat::Yuv444p, w, h))).is_err());
    // Flushing an encoder that never saw a frame yields a clean EOF.
    enc.flush().unwrap();
    assert!(matches!(enc.receive_packet(), Err(Error::Eof)));
}

#[test]
fn input_variants() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("variants");
    let (w, h, n) = (640, 360, 24);
    let planar = gen_raw(&t, "p.yuv", "testsrc2", w, h, n, PixelFormat::Yuv420p);
    let semi = gen_raw(&t, "s.yuv", "testsrc2", w, h, n, PixelFormat::Nv12);
    let src = source_bytes(&planar);
    // NV12 and YUV420P input describe the same pictures: the decodes must agree closely
    // with the source in both cases.
    for (frames, fmt) in [(&planar, PixelFormat::Yuv420p), (&semi, PixelFormat::Nv12)] {
        let cfg = config(CodecId::H264, w, h, fmt, &[("q", "80"), ("bf", "0")]);
        let (_, packets) = encode("h264_videotoolbox", &cfg, frames);
        let decoded = ffmpeg_decode(&t, &format!("{fmt}.h264"), &packets, "yuv420p");
        let psnr = psnr_bytes(&decoded, &src, 8);
        assert!(psnr > 38.0, "{fmt}: PSNR {psnr}");
    }
    // Frames with padded strides and a foreign time base.
    let mut padded: Vec<VideoFrame> = planar.clone();
    for (i, f) in padded.iter_mut().enumerate() {
        for (pi, p) in f.planes.iter_mut().enumerate() {
            let rb = PixelFormat::Yuv420p.plane_row_bytes(pi, w);
            let rows = PixelFormat::Yuv420p.plane_height(pi, h);
            let stride = rb + 13;
            let mut data = vec![0xabu8; stride * rows];
            for y in 0..rows {
                data[y * stride..y * stride + rb].copy_from_slice(&p.data[y * rb..(y + 1) * rb]);
            }
            *p = Plane { data, stride };
        }
        f.time_base = Rational::new(1, 1000);
        f.pts = Some(i as i64 * 40);
        f.duration = 40;
    }
    let cfg = config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("q", "80")]);
    let (_, packets) = encode("h264_videotoolbox", &cfg, &padded);
    check_timestamps(&packets, n, true);
    let decoded = ffmpeg_decode(&t, "padded.h264", &packets, "yuv420p");
    assert!(psnr_bytes(&decoded, &src, 8) > 38.0);

    // Full range input is signalled in the bitstream.
    let mut cfg = config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("q", "80")]);
    cfg.params.color = ColorInfo { range: ColorRange::Full, matrix: ColorMatrix::Bt709, primaries: 1, transfer: 1 };
    let (_, packets) = encode("h264_videotoolbox", &cfg, &planar);
    std::fs::write(t.path("full.h264"), packets.iter().flat_map(|p| p.data.clone()).collect::<Vec<u8>>()).unwrap();
    let info = ffprobe(&[
        "-show_entries",
        "stream=color_range,color_space,color_transfer,color_primaries",
        "-of",
        "csv=p=0",
        &t.s("full.h264"),
    ]);
    assert_eq!(info.trim(), "pc,bt709,bt709,bt709", "colour signalling");
}

#[test]
fn prores_profiles_round_trip() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("prores");
    let (w, h, n) = (1280, 720, 8);
    let reg = registry();
    let f422 = gen_raw(&t, "422.yuv", "testsrc2", w, h, n, PixelFormat::Yuv422p10le);
    let f444 = gen_raw(&t, "444.yuv", "testsrc2", w, h, n, PixelFormat::Yuv444p10le);
    let mut last_size = 0usize;
    for (profile, tag, fmt, frames) in [
        ("proxy", b"apco", PixelFormat::Yuv422p10le, &f422),
        ("lt", b"apcs", PixelFormat::Yuv422p10le, &f422),
        ("standard", b"apcn", PixelFormat::Yuv422p10le, &f422),
        ("hq", b"apch", PixelFormat::Yuv422p10le, &f422),
        ("4444", b"ap4h", PixelFormat::Yuv444p10le, &f444),
    ] {
        let cfg = config(CodecId::ProRes, w, h, fmt, &[("profile", profile)]);
        let (params, packets) = encode("prores_videotoolbox", &cfg, frames);
        assert_eq!(params.codec_tag, fourcc(tag), "{profile}: codec tag");
        check_timestamps(&packets, n, false);
        assert!(packets.iter().all(|p| p.key && &p.data[4..8] == b"icpf"), "{profile}: every packet is an intra frame");
        let size: usize = packets.iter().map(|p| p.data.len()).sum();
        assert!(size > last_size, "{profile}: data rate must grow along the ladder");
        last_size = size;
        // ffmpeg's independent ProRes decoder accepts the frames and reproduces the source.
        let mov = t.s("p.mov");
        write_mov(&mov, tag, w, h, 25, &packets, None);
        let err = ffmpeg(&["-i", &mov, "-f", "null", "-"]);
        assert!(err.trim().is_empty(), "{profile}: ffmpeg complained:\n{err}");
        let yuv = t.s("p.yuv");
        ffmpeg(&["-i", &mov, "-f", "rawvideo", "-pix_fmt", fmt.name(), &yuv]);
        let ff = std::fs::read(&yuv).unwrap();
        let src = source_bytes(frames);
        assert_eq!(ff.len(), src.len(), "{profile}: ffmpeg frame count");
        let ff_psnr = psnr_bytes(&ff, &src, 10);
        println!("prores {profile}: ffmpeg decode PSNR {ff_psnr:.2} dB");
        assert!(ff_psnr > if profile == "proxy" { 30.0 } else { 36.0 }, "{profile}: ffmpeg PSNR {ff_psnr}");
        // Decode with our ProRes decoder (once told the flavour, once left to guess).
        for known_tag in [true, false] {
            let mut dp = params.clone();
            if !known_tag {
                dp.codec_tag = 0;
            }
            let mut dec = reg.make_decoder(&dp, &Options::new()).unwrap();
            let out = decode_all(dec.as_mut(), &packets);
            assert_eq!(out.len(), n);
            let Frame::Video(first) = &out[0] else { panic!() };
            assert_eq!((first.width, first.height, first.format), (w, h, fmt));
            let psnr = psnr_bytes(&frames_to_bytes(&out), &source_bytes(frames), 10);
            println!("prores {profile}: {size} bytes, round trip PSNR {psnr:.2} dB");
            assert!(psnr > if profile == "proxy" { 30.0 } else { 36.0 }, "{profile}: PSNR {psnr}");
        }
    }
}

#[test]
fn odd_dimensions_and_crf_scale() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("odd");
    // VideoToolbox silently drops the last column / row of odd pictures for H.264 and
    // HEVC, so those are refused up front (as x264 does); ProRes carries odd sizes.
    let reg = registry();
    for name in ["h264_videotoolbox", "hevc_videotoolbox"] {
        let desc = reg.encoder_by_name(name).unwrap();
        for (w, h) in [(321, 241), (321, 240), (320, 241)] {
            let r = (desc.encoder.unwrap())(&config(desc.id, w, h, PixelFormat::Yuv420p, &[]));
            assert!(matches!(r, Err(Error::InvalidArgument(_))), "{name} {w}x{h} must be refused");
        }
    }
    let (w, h, n) = (321usize, 241usize, 6usize);
    let raw = t.s("odd.yuv");
    // (testsrc2 itself only makes even sizes, hence the crop.)
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=322x242:rate=25",
        "-vf",
        "crop=321:241:0:0:exact=1",
        "-frames:v",
        &n.to_string(),
        "-pix_fmt",
        "yuv444p10le",
        "-f",
        "rawvideo",
        &raw,
    ]);
    let frames = read_raw_frames(&t.path("odd.yuv"), PixelFormat::Yuv444p10le, w, h, Rational::new(1, 25));
    assert_eq!(frames.len(), n);
    let (params, packets) = encode(
        "prores_videotoolbox",
        &config(CodecId::ProRes, w, h, PixelFormat::Yuv444p10le, &[("profile", "4444")]),
        &frames,
    );
    let mov = t.s("odd.mov");
    write_mov(&mov, &params.codec_tag.to_le_bytes(), w, h, 25, &packets, None);
    let out = t.s("odd.out.yuv");
    ffmpeg(&["-i", &mov, "-f", "rawvideo", "-pix_fmt", "yuv444p10le", &out]);
    let decoded = std::fs::read(&out).unwrap();
    let src = source_bytes(&frames);
    assert_eq!(decoded.len(), src.len(), "prores {w}x{h} must survive the round trip");
    let psnr = psnr_bytes(&decoded, &src, 10);
    println!("prores_videotoolbox 4444 {w}x{h}: PSNR {psnr:.2} dB");
    assert!(psnr > 45.0, "prores odd size: PSNR {psnr}");

    // The crf scale behaves like x264's: lower is bigger and better, and the default
    // sits at crf 23.
    let (w, h, n) = (1280usize, 720usize, 30usize);
    let frames = gen_raw(&t, "crf.yuv", "testsrc2", w, h, n, PixelFormat::Yuv420p);
    let src = source_bytes(&frames);
    let mut last: Option<(usize, f64)> = None;
    let mut sizes = Vec::new();
    for crf in ["18", "23", "28", "36"] {
        let (_, packets) =
            encode("h264_videotoolbox", &config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("crf", crf)]), &frames);
        let size: usize = packets.iter().map(|p| p.data.len()).sum();
        let psnr = psnr_bytes(&ffmpeg_decode(&t, "crf.h264", &packets, "yuv420p"), &src, 8);
        println!("h264_videotoolbox crf {crf}: {size} bytes, PSNR {psnr:.2} dB");
        if let Some((s, p)) = last {
            assert!(size < s && psnr < p, "crf {crf} must be smaller and lower quality than the previous step");
        }
        last = Some((size, psnr));
        sizes.push(size);
    }
    let (_, packets) = encode("h264_videotoolbox", &config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[]), &frames);
    // The hardware encoder is not byte-for-byte repeatable when the machine is busy, so the
    // default is matched to crf 23 within a few percent and told apart from its neighbours.
    let default_size = packets.iter().map(|p| p.data.len()).sum::<usize>();
    let off = default_size.abs_diff(sizes[1]) as f64 / sizes[1] as f64;
    assert!(off < 0.03, "the default quality is crf 23: {default_size} bytes against {}", sizes[1]);
    assert!(default_size < sizes[0] && default_size > sizes[2], "the default sits between crf 18 and crf 28");
}

/// Frames that are not one nominal duration apart: with B-frames the first decode times start
/// as far ahead as the frames really are apart, so decode times span what the frames span.
#[test]
fn variable_frame_rate_decode_times() {
    // Pictures made here, so this also runs where ffmpeg is not installed.
    let (w, h, n) = (320, 240, 40);
    let frames: Vec<VideoFrame> = (0..n)
        .map(|i| {
            let mut f = VideoFrame::new(PixelFormat::Yuv420p, w, h);
            for (p, plane) in f.planes.iter_mut().enumerate() {
                for (k, v) in plane.data.iter_mut().enumerate() {
                    *v = if p == 0 { ((k % plane.stride) * 2 + k / plane.stride + i * 3) as u8 } else { 128 };
                }
            }
            f.time_base = Rational::new(1, 25);
            f.pts = Some(i as i64 * 5);
            f.duration = 5;
            f
        })
        .collect();
    let cfg = config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[("bf", "2")]);
    let (_, packets) = encode("h264_videotoolbox", &cfg, &frames);
    assert_eq!(packets.len(), n);
    for (i, p) in packets.windows(2).enumerate() {
        assert_eq!(p[1].dts.unwrap() - p[0].dts.unwrap(), 5, "step after packet {i}");
    }
    assert!(packets.iter().all(|p| p.dts <= p.pts && p.duration == 5));
    assert!(packets[0].dts.unwrap() < 0, "the encoder reorders");
}

/// Both codes of the BT.601 matrix reach the stream (CoreVideo has one name for them).
#[test]
fn matrix_is_signalled() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("vt-matrix");
    let (w, h) = (320, 240);
    let frames = gen_raw(&t, "in.raw", "testsrc2", w, h, 3, PixelFormat::Yuv420p);
    for (matrix, code) in [(ColorMatrix::Bt601, 6), (ColorMatrix::Smpte170m, 6), (ColorMatrix::Bt709, 1)] {
        let mut cfg = config(CodecId::H264, w, h, PixelFormat::Yuv420p, &[]);
        cfg.params.color.matrix = matrix;
        let (_, packets) = encode("h264_videotoolbox", &cfg, &frames);
        let data = packets.iter().flat_map(|p| p.data.to_vec()).collect::<Vec<u8>>();
        let path = t.s("o.h264");
        std::fs::write(&path, data).unwrap();
        let seen = ffprobe(&["-show_entries", "stream=color_space", "-of", "csv=p=0", &path]);
        let want = if code == 1 { "bt709" } else { "smpte170m" };
        assert_eq!(seen.trim(), want, "{matrix:?}");
    }
}
