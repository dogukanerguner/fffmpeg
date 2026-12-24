//! Hardware decoders against ffmpeg's software decoders (bit-exact where the codec
//! specifies bit-exact decoding).
#![cfg(target_os = "macos")]
mod common;
use common::*;
use fffmpeg_core::h26x::annexb_nals;
use fffmpeg_core::*;
use fffmpeg_videotoolbox::bitstream::{Nal, ParamSets};

struct Clip {
    packets: Vec<Packet>,
    reference: Vec<u8>,
    frame_size: usize,
    codec: CodecId,
}

/// Encode a clip with ffmpeg, and return its access units (Annex B, decode order, real
/// container timestamps) together with ffmpeg's decode of it.
fn make_clip(
    t: &TempDir,
    tag: &str,
    nal: Nal,
    size: (usize, usize),
    frames: usize,
    source: &str,
    enc: &[&str],
    ref_fmt: &str,
) -> Clip {
    let (w, h) = size;
    let mp4 = t.s(&format!("{tag}.mp4"));
    let (es_name, bsf, fmt, codec) = match nal {
        Nal::H264 => (format!("{tag}.h264"), "h264_mp4toannexb", "h264", CodecId::H264),
        Nal::Hevc => (format!("{tag}.hevc"), "hevc_mp4toannexb", "hevc", CodecId::Hevc),
    };
    let src = format!("{source}=size={w}x{h}:rate=25");
    let n = frames.to_string();
    let mut args = vec!["-f", "lavfi", "-i", &src, "-frames:v", &n];
    args.extend_from_slice(enc);
    args.push(&mp4);
    ffmpeg(&args);
    ffmpeg(&["-i", &mp4, "-c", "copy", "-bsf:v", bsf, "-f", fmt, &t.s(&es_name)]);
    let yuv = t.s(&format!("{tag}.yuv"));
    ffmpeg(&["-i", &mp4, "-f", "rawvideo", "-pix_fmt", ref_fmt, &yuv]);
    let times = probe_packets(&mp4);
    let es = std::fs::read(t.path(&es_name)).unwrap();
    let packets = es_packets(&es, nal, &times, Rational::new(1, 12800));
    let fmt = PixelFormat::from_name(ref_fmt).unwrap();
    Clip { packets, reference: std::fs::read(&yuv).unwrap(), frame_size: fmt.image_size(w, h), codec }
}

fn check_bitexact(clip: &Clip, params: &CodecParameters, packets: &[Packet], opts: &Options, what: &str) -> Vec<Frame> {
    let reg = registry();
    let mut dec = reg.make_decoder(params, opts).unwrap();
    let frames = decode_all(dec.as_mut(), packets);
    assert_presentation_order(&frames);
    let out = frames_to_bytes(&frames);
    assert_eq!(out.len() / clip.frame_size, clip.reference.len() / clip.frame_size, "{what}: frame count");
    if let Some(i) = first_mismatch(&out, &clip.reference, clip.frame_size) {
        panic!("{what}: frame {i} differs from ffmpeg's decode");
    }
    frames
}

/// The same stream in MP4 form: avcC / hvcC extradata + length prefixed packets
/// (parameter sets removed from the packets), with `length_size` byte NAL lengths.
fn to_mp4_form(clip: &Clip, nal: Nal, length_size: usize) -> (Vec<u8>, Vec<Packet>) {
    let mut sets = ParamSets::default();
    let mut out = Vec::new();
    for p in &clip.packets {
        let mut data = Vec::new();
        for n in annexb_nals(&p.data) {
            if nal.is_parameter_set(nal.unit_type(n)) {
                sets.insert(nal, n);
                continue;
            }
            data.extend_from_slice(&(n.len() as u32).to_be_bytes()[4 - length_size..]);
            data.extend_from_slice(n);
        }
        let mut q = p.clone();
        q.data = data;
        out.push(q);
    }
    let mut extradata = sets.to_config_record(nal).unwrap();
    // Patch lengthSizeMinusOne.
    match nal {
        Nal::H264 => extradata[4] = 0xfc | (length_size as u8 - 1),
        Nal::Hevc => extradata[21] = (extradata[21] & !3) | (length_size as u8 - 1),
    }
    (extradata, out)
}

#[test]
fn h264_decode_is_bit_exact() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("h264dec");
    let cases: [(&str, (usize, usize), &[&str]); 5] = [
        ("baseline", (638, 358), &["-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p"]),
        (
            "main",
            (1918, 1078),
            &["-c:v", "libx264", "-profile:v", "main", "-bf", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
        ),
        (
            "high",
            (1280, 720),
            &["-c:v", "libx264", "-profile:v", "high", "-bf", "3", "-refs", "4", "-pix_fmt", "yuv420p"],
        ),
        (
            "deep",
            (320, 240),
            &[
                "-c:v",
                "libx264",
                "-x264-params",
                "bframes=8:b-adapt=0:b-pyramid=normal:keyint=30",
                "-pix_fmt",
                "yuv420p",
            ],
        ),
        ("cavlc", (720, 576), &["-c:v", "libx264", "-coder", "0", "-bf", "2", "-weightp", "2", "-pix_fmt", "yuv420p"]),
    ];
    for (tag, size, enc) in cases {
        let clip = make_clip(&t, tag, Nal::H264, size, 75, "testsrc2", enc, "yuv420p");
        // Annex B packets, no extradata: parameter sets are picked up in-band.
        let params = video_params(clip.codec, 0, 0);
        let frames = check_bitexact(&clip, &params, &clip.packets, &Options::new(), &format!("h264 {tag} annexb"));
        let Frame::Video(first) = &frames[0] else { panic!() };
        assert_eq!((first.width, first.height, first.format), (size.0, size.1, PixelFormat::Yuv420p));
        assert_eq!(first.color.range, ColorRange::Limited);
        assert!(first.key);
        assert_eq!(first.time_base, Rational::new(1, 12800));
        // MP4 form with 4 and 2 byte NAL lengths.
        for ls in [4usize, 2] {
            if ls == 2 && clip.packets.iter().any(|p| annexb_nals(&p.data).iter().any(|n| n.len() > 65535)) {
                continue;
            }
            let (extradata, packets) = to_mp4_form(&clip, Nal::H264, ls);
            let mut params = video_params(clip.codec, size.0, size.1);
            params.extradata = extradata;
            check_bitexact(&clip, &params, &packets, &Options::new(), &format!("h264 {tag} avcC/{ls}"));
        }
        // Annex B extradata + Annex B packets.
        let mut sets = ParamSets::default();
        for n in annexb_nals(&clip.packets[0].data) {
            if Nal::H264.is_parameter_set(Nal::H264.unit_type(n)) {
                sets.insert(Nal::H264, n);
            }
        }
        let mut params = video_params(clip.codec, size.0, size.1);
        params.extradata = sets.to_annexb();
        check_bitexact(&clip, &params, &clip.packets, &Options::new(), &format!("h264 {tag} annexb extradata"));
    }
}

#[test]
fn h264_full_range_and_nv12_output() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("h264fr");
    let enc: &[&str] = &[
        "-vf",
        "scale=out_range=pc",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuvj420p",
        "-x264-params",
        "fullrange=on:colorprim=bt709:transfer=bt709:colormatrix=bt709",
    ];
    let clip = make_clip(&t, "full", Nal::H264, (640, 360), 40, "testsrc2", enc, "yuvj420p");
    let params = video_params(clip.codec, 0, 0);
    let frames = check_bitexact(&clip, &params, &clip.packets, &Options::new(), "h264 full range");
    let Frame::Video(f) = &frames[0] else { panic!() };
    assert_eq!(f.color.range, ColorRange::Full);
    assert_eq!(f.color.matrix, ColorMatrix::Bt709);
    assert_eq!((f.color.primaries, f.color.transfer), (1, 1));

    // output_format=nv12
    let nv12 = t.s("nv12.yuv");
    ffmpeg(&["-i", &t.s("full.mp4"), "-f", "rawvideo", "-pix_fmt", "nv12", &nv12]);
    let reg = registry();
    let mut opts = Options::new();
    opts.set("output_format", "nv12");
    let mut dec = reg.make_decoder(&params, &opts).unwrap();
    let frames = decode_all(dec.as_mut(), &clip.packets);
    let Frame::Video(f) = &frames[0] else { panic!() };
    assert_eq!(f.format, PixelFormat::Nv12);
    assert!(frames_to_bytes(&frames) == std::fs::read(&nv12).unwrap(), "nv12 output differs");

    opts.set("output_format", "bogus");
    assert!(matches!(reg.make_decoder(&params, &opts), Err(Error::InvalidArgument(_))));
}

#[test]
fn hevc_decode_is_bit_exact() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("hevcdec");
    let cases: [(&str, (usize, usize), &[&str], &str, PixelFormat); 3] = [
        (
            "main",
            (1280, 720),
            &[
                "-c:v",
                "libx265",
                "-preset",
                "fast",
                "-x265-params",
                "log-level=error",
                "-pix_fmt",
                "yuv420p",
                "-tag:v",
                "hvc1",
            ],
            "yuv420p",
            PixelFormat::Yuv420p,
        ),
        (
            "main_odd",
            (638, 358),
            &[
                "-c:v",
                "libx265",
                "-preset",
                "fast",
                "-x265-params",
                "log-level=error:bframes=6:b-pyramid=1",
                "-pix_fmt",
                "yuv420p",
            ],
            "yuv420p",
            PixelFormat::Yuv420p,
        ),
        (
            "main10",
            (1918, 1078),
            &["-c:v", "libx265", "-preset", "veryfast", "-x265-params", "log-level=error", "-pix_fmt", "yuv420p10le"],
            "yuv420p10le",
            PixelFormat::Yuv420p10le,
        ),
    ];
    for (tag, size, enc, ref_fmt, fmt) in cases {
        let clip = make_clip(&t, tag, Nal::Hevc, size, 60, "testsrc2", enc, ref_fmt);
        let params = video_params(clip.codec, 0, 0);
        let frames = check_bitexact(&clip, &params, &clip.packets, &Options::new(), &format!("hevc {tag} annexb"));
        let Frame::Video(first) = &frames[0] else { panic!() };
        assert_eq!((first.width, first.height, first.format), (size.0, size.1, fmt));
        let (extradata, packets) = to_mp4_form(&clip, Nal::Hevc, 4);
        let mut params = video_params(clip.codec, size.0, size.1);
        params.extradata = extradata;
        check_bitexact(&clip, &params, &packets, &Options::new(), &format!("hevc {tag} hvcC"));
    }
    // P010 output for Main10.
    let clip = make_clip(
        &t,
        "p010",
        Nal::Hevc,
        (640, 360),
        20,
        "testsrc2",
        &["-c:v", "libx265", "-x265-params", "log-level=error", "-pix_fmt", "yuv420p10le"],
        "p010le",
    );
    let mut opts = Options::new();
    opts.set("output_format", "nv12");
    check_bitexact(&clip, &video_params(CodecId::Hevc, 0, 0), &clip.packets, &opts, "hevc main10 p010");
}

#[test]
fn reset_and_mid_stream_start() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("reset");
    let clip = make_clip(
        &t,
        "gop",
        Nal::H264,
        (640, 360),
        90,
        "testsrc2",
        &["-c:v", "libx264", "-g", "30", "-bf", "2", "-pix_fmt", "yuv420p"],
        "yuv420p",
    );
    let reg = registry();
    let params = video_params(clip.codec, 0, 0);
    let mut dec = reg.make_decoder(&params, &Options::new()).unwrap();
    // Decode a part, "seek" back to the start, decode everything: output must be complete and exact.
    for p in &clip.packets[..40] {
        dec.send_packet(p).unwrap();
        while dec.receive_frame().is_ok() {}
    }
    dec.reset();
    let frames = decode_all(dec.as_mut(), &clip.packets);
    assert_presentation_order(&frames);
    assert!(frames_to_bytes(&frames) == clip.reference, "decode after reset differs");

    // Start in the middle of a GOP: nothing is output until the next keyframe (frame 30).
    dec.reset();
    let frames = decode_all(dec.as_mut(), &clip.packets[10..]);
    assert_presentation_order(&frames);
    let out = frames_to_bytes(&frames);
    assert_eq!(frames.len(), 60);
    assert!(out == clip.reference[30 * clip.frame_size..], "mid-stream start differs");

    // Flush, then keep decoding (the decoder must be reusable after a drain + reset).
    dec.reset();
    let frames = decode_all(dec.as_mut(), &clip.packets[30..60]);
    assert_eq!(frames.len(), 30);
}

#[test]
fn garbage_does_not_panic_or_hang() {
    let reg = registry();
    for id in [CodecId::H264, CodecId::Hevc, CodecId::ProRes, CodecId::Av1, CodecId::Vp9] {
        let Some(desc) = reg.decoder(id) else { continue };
        if !desc.name.ends_with("_videotoolbox") {
            continue;
        }
        let mut seed = 0x1234_5678u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        // Garbage extradata must be rejected or ignored, never crash.
        for len in [1usize, 3, 7, 23, 40, 200] {
            let mut p = video_params(id, 320, 240);
            p.extradata = (0..len).map(|_| rnd() as u8).collect();
            p.extradata[0] = 1;
            let _ = (desc.decoder.unwrap())(&p, &Options::new());
            p.extradata[0] = 0x81;
            let _ = (desc.decoder.unwrap())(&p, &Options::new());
        }
        let mut dec = (desc.decoder.unwrap())(&video_params(id, 320, 240), &Options::new()).unwrap();
        for i in 0..200 {
            let len = (rnd() % 2000) as usize;
            let mut data: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
            if i % 3 == 0 && data.len() > 8 {
                data[..4].copy_from_slice(&[0, 0, 0, 1]);
            }
            let mut p = Packet::new(0, data);
            p.pts = Some(i);
            p.key = i % 7 == 0;
            let _ = dec.send_packet(&p);
            while dec.receive_frame().is_ok() {}
        }
        let _ = dec.flush();
        loop {
            match dec.receive_frame() {
                Ok(_) => {}
                Err(_) => break,
            }
        }
    }
}

#[test]
fn corrupted_stream_is_survivable() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("corrupt");
    let clip = make_clip(
        &t,
        "c",
        Nal::H264,
        (640, 360),
        60,
        "testsrc2",
        &["-c:v", "libx264", "-g", "20", "-bf", "2", "-pix_fmt", "yuv420p"],
        "yuv420p",
    );
    let reg = registry();
    let mut dec = reg.make_decoder(&video_params(clip.codec, 0, 0), &Options::new()).unwrap();
    let mut packets = clip.packets.clone();
    // Damage slice data of several frames and truncate others.
    for (i, p) in packets.iter_mut().enumerate() {
        if i == 25 {
            let n = p.data.len();
            for b in &mut p.data[n / 2..] {
                *b = b.wrapping_mul(31).wrapping_add(7);
            }
        }
        if i == 47 {
            let n = p.data.len();
            p.data.truncate(n / 3);
        }
    }
    let mut got = 0;
    for p in &packets {
        let _ = dec.send_packet(p);
        while dec.receive_frame().is_ok() {
            got += 1;
        }
    }
    let _ = dec.flush();
    while dec.receive_frame().is_ok() {
        got += 1;
    }
    // VideoToolbox does not conceal: a damaged frame costs the rest of its GOP (20 frames
    // here), decoding resumes at the next keyframe.
    assert!((25..60).contains(&got), "decoded {got} frames from a damaged stream");
}

#[test]
fn streams_without_hardware_support_are_refused() {
    if !have_ffmpeg() {
        return;
    }
    // Apple Silicon has no hardware path for interlaced (MBAFF) H.264 and Apple's
    // software fallback is not bit-exact for it, so by default the decoder refuses.
    let t = TempDir::new("interlaced");
    let clip = make_clip(
        &t,
        "il",
        Nal::H264,
        (720, 576),
        30,
        "testsrc2",
        &["-c:v", "libx264", "-flags", "+ildct+ilme", "-bf", "2", "-pix_fmt", "yuv420p"],
        "yuv420p",
    );
    let reg = registry();
    let mut dec = reg.make_decoder(&video_params(clip.codec, 0, 0), &Options::new()).unwrap();
    let hardware_refused = matches!(dec.send_packet(&clip.packets[0]), Err(Error::Unsupported(_)));
    if hardware_refused {
        // With an explicit opt-in the software decoder is used and delivers every frame.
        let mut opts = Options::new();
        opts.set("allow_sw", "1");
        let mut dec = reg.make_decoder(&video_params(clip.codec, 0, 0), &opts).unwrap();
        let frames = decode_all(dec.as_mut(), &clip.packets);
        assert_eq!(frames.len(), 30);
        assert_presentation_order(&frames);
        assert!(psnr_bytes(&frames_to_bytes(&frames), &clip.reference, 8) > 30.0);
    } else {
        // A machine with interlaced hardware support must then be exact.
        let frames = decode_all(
            reg.make_decoder(&video_params(clip.codec, 0, 0), &Options::new()).unwrap().as_mut(),
            &clip.packets,
        );
        assert!(frames_to_bytes(&frames) == clip.reference);
    }
    // With extradata the refusal already happens at construction.
    let (extradata, _) = to_mp4_form(&clip, Nal::H264, 4);
    let mut params = video_params(clip.codec, 720, 576);
    params.extradata = extradata;
    if hardware_refused {
        assert!(matches!(reg.make_decoder(&params, &Options::new()), Err(Error::Unsupported(_))));
    }
}

fn probe_tag(path: &str) -> String {
    ffprobe(&["-select_streams", "v:0", "-show_entries", "stream=codec_tag_string", "-of", "csv=p=0", path])
        .trim()
        .to_string()
}

#[test]
fn prores_decode_matches_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("proresdec");
    let reg = registry();
    let (w, h) = (1280usize, 720usize);
    for (profile, pix, fmt, tag) in [
        ("0", "yuv422p10le", PixelFormat::Yuv422p10le, "apco"),
        ("3", "yuv422p10le", PixelFormat::Yuv422p10le, "apch"),
        ("4", "yuv444p10le", PixelFormat::Yuv444p10le, "ap4h"),
    ] {
        let mov = t.s("p.mov");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size={w}x{h}:rate=25"),
            "-frames:v",
            "10",
            "-c:v",
            "prores_ks",
            "-profile:v",
            profile,
            "-pix_fmt",
            pix,
            &mov,
        ]);
        assert_eq!(probe_tag(&mov), tag);
        let yuv = t.s("p.yuv");
        ffmpeg(&["-i", &mov, "-f", "rawvideo", "-pix_fmt", pix, &yuv]);
        let reference = std::fs::read(&yuv).unwrap();
        let packets = container_packets(&t, &mov, Rational::new(1, 12800));
        assert_eq!(packets.len(), 10);
        for with_tag in [true, false] {
            let mut params = video_params(CodecId::ProRes, w, h);
            if with_tag {
                params.codec_tag = fourcc(tag.as_bytes().try_into().unwrap());
            }
            let mut dec = reg.make_decoder(&params, &Options::new()).unwrap();
            let frames = decode_all(dec.as_mut(), &packets);
            assert_presentation_order(&frames);
            let Frame::Video(first) = &frames[0] else { panic!() };
            assert_eq!((first.width, first.height, first.format), (w, h, fmt));
            // ProRes decoding is not specified bit-exactly (IDCT precision): compare by PSNR.
            let psnr = psnr_bytes(&frames_to_bytes(&frames), &reference, 10);
            println!("prores profile {profile} (tag known: {with_tag}): PSNR vs ffmpeg decode {psnr:.1} dB");
            assert!(psnr > 60.0, "prores profile {profile}: PSNR {psnr}");
        }
    }
}

#[test]
fn av1_decode_is_bit_exact() {
    if !have_ffmpeg() {
        return;
    }
    let reg = registry();
    let Some(desc) = reg.decoder_by_name("av1_videotoolbox") else {
        eprintln!("skipping: no AV1 hardware decoder on this machine");
        return;
    };
    if desc.name != "av1_videotoolbox" {
        eprintln!("skipping: no AV1 hardware decoder on this machine");
        return;
    }
    let encoders = String::from_utf8_lossy(
        &std::process::Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().unwrap().stdout,
    )
    .into_owned();
    if !encoders.contains("libsvtav1") {
        eprintln!("skipping: ffmpeg has no libsvtav1");
        return;
    }
    let t = TempDir::new("av1dec");
    let (w, h) = (1280usize, 720usize);
    for (pix, fmt) in [("yuv420p", PixelFormat::Yuv420p), ("yuv420p10le", PixelFormat::Yuv420p10le)] {
        let mp4 = t.s("a.mp4");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size={w}x{h}:rate=25"),
            "-frames:v",
            "40",
            "-c:v",
            "libsvtav1",
            "-preset",
            "10",
            "-svtav1-params",
            "film-grain=0",
            "-pix_fmt",
            pix,
            &mp4,
        ]);
        let yuv = t.s("a.yuv");
        ffmpeg(&["-i", &mp4, "-f", "rawvideo", "-pix_fmt", pix, &yuv]);
        let reference = std::fs::read(&yuv).unwrap();
        let frame_size = fmt.image_size(w, h);
        // ISOBMFF form: av1C extradata, samples without temporal delimiters.
        let mut packets = container_packets(&t, &mp4, Rational::new(1, 12800));
        let keys = probe_packets(&mp4);
        for (p, k) in packets.iter_mut().zip(&keys) {
            p.key = k.2;
        }
        let mut params = video_params(CodecId::Av1, w, h);
        params.extradata = probe_extradata(&mp4);
        assert_eq!(params.extradata[0], 0x81);
        let mut dec = (desc.decoder.unwrap())(&params, &Options::new()).unwrap();
        let frames = decode_all(dec.as_mut(), &packets);
        assert_presentation_order(&frames);
        let out = frames_to_bytes(&frames);
        assert_eq!(out.len(), reference.len(), "av1 {pix}: frame count");
        if let Some(i) = first_mismatch(&out, &reference, frame_size) {
            panic!("av1 {pix} (av1C): frame {i} differs from ffmpeg's decode");
        }
        // Low overhead OBU stream from IVF: no extradata, temporal delimiters in-band.
        let ivf = t.s("a.ivf");
        ffmpeg(&["-i", &mp4, "-c", "copy", &ivf]);
        let packets: Vec<Packet> = parse_ivf(&std::fs::read(&ivf).unwrap())
            .into_iter()
            .map(|(pts, d)| {
                let mut p = Packet::new(0, d);
                p.pts = Some(pts);
                p.time_base = Rational::new(1, 25);
                p.key = false;
                p
            })
            .collect();
        let mut dec = (desc.decoder.unwrap())(&video_params(CodecId::Av1, 0, 0), &Options::new()).unwrap();
        let frames = decode_all(dec.as_mut(), &packets);
        let out = frames_to_bytes(&frames);
        if let Some(i) = first_mismatch(&out, &reference, frame_size) {
            panic!("av1 {pix} (in-band): frame {i} differs from ffmpeg's decode");
        }
        let Frame::Video(first) = &frames[0] else { panic!() };
        assert_eq!((first.width, first.height, first.format), (w, h, fmt));
    }
}

#[test]
fn vp9_decode_is_bit_exact() {
    if !have_ffmpeg() {
        return;
    }
    let reg = registry();
    let Some(desc) = reg.decoder_by_name("vp9_videotoolbox").filter(|d| d.name == "vp9_videotoolbox") else {
        eprintln!("skipping: no VP9 hardware decoder on this machine");
        return;
    };
    let encoders = String::from_utf8_lossy(
        &std::process::Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().unwrap().stdout,
    )
    .into_owned();
    if !encoders.contains("libvpx-vp9") {
        eprintln!("skipping: ffmpeg has no libvpx-vp9");
        return;
    }
    let t = TempDir::new("vp9dec");
    let (w, h) = (1280usize, 720usize);
    for (pix, fmt) in [("yuv420p", PixelFormat::Yuv420p), ("yuv420p10le", PixelFormat::Yuv420p10le)] {
        let ivf = t.s("v.ivf");
        // Default libvpx settings use hidden alt-ref frames packed into superframes.
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size={w}x{h}:rate=25"),
            "-frames:v",
            "50",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "1M",
            "-cpu-used",
            "6",
            "-pix_fmt",
            pix,
            &ivf,
        ]);
        let yuv = t.s("v.yuv");
        ffmpeg(&["-i", &ivf, "-f", "rawvideo", "-pix_fmt", pix, &yuv]);
        let reference = std::fs::read(&yuv).unwrap();
        let packets: Vec<Packet> = parse_ivf(&std::fs::read(&ivf).unwrap())
            .into_iter()
            .map(|(pts, d)| {
                let mut p = Packet::new(0, d);
                p.pts = Some(pts);
                p.time_base = Rational::new(1, 25);
                p
            })
            .collect();
        let mut dec = (desc.decoder.unwrap())(&video_params(CodecId::Vp9, w, h), &Options::new()).unwrap();
        let frames = decode_all(dec.as_mut(), &packets);
        assert_presentation_order(&frames);
        let out = frames_to_bytes(&frames);
        assert_eq!(out.len(), reference.len(), "vp9 {pix}: frame count");
        if let Some(i) = first_mismatch(&out, &reference, fmt.image_size(w, h)) {
            panic!("vp9 {pix}: frame {i} differs from ffmpeg's decode");
        }
    }
}
