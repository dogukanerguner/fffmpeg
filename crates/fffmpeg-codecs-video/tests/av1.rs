//! AV1: rav1d decoder and rav1e encoder bridges, checked against ffmpeg where available.
#![cfg(all(feature = "rav1e", feature = "rav1d"))]
mod common;
use common::*;
use fffmpeg_codecs_video::obu;
use fffmpeg_core::{CodecId, CodecParameters, Error, Frame, Options, Packet, PixelFormat, Rational, VideoFrame};

fn decoder_with(extradata: &[u8], opts: &Options) -> Box<dyn fffmpeg_core::Decoder> {
    let reg = registry();
    let desc = reg.decoder(CodecId::Av1).expect("av1 decoder registered");
    assert_eq!(desc.name, "av1");
    let mut p = CodecParameters::new(CodecId::Av1);
    p.extradata = extradata.to_vec();
    (desc.decoder.unwrap())(&p, opts).unwrap()
}

fn decoder(extradata: &[u8]) -> Box<dyn fffmpeg_core::Decoder> {
    decoder_with(extradata, &Options::new())
}

fn encoder(cfg: &fffmpeg_core::EncoderConfig) -> Box<dyn fffmpeg_core::Encoder> {
    let reg = registry();
    let desc = reg.encoder_by_name("librav1e").expect("librav1e encoder registered");
    assert_eq!(desc.id, CodecId::Av1);
    assert!(reg.encoder(CodecId::Av1).is_some());
    (desc.encoder.unwrap())(cfg).unwrap_or_else(|e| panic!("make encoder: {e}"))
}

fn fast(extra: &[(&str, &str)]) -> Options {
    let mut o = options(&[("speed", "10")]);
    for (k, v) in extra {
        o.set(*k, *v);
    }
    o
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

/// Encode with libsvtav1 into IVF; return the packets and libdav1d's decode.
fn svt_reference(
    dir: &TempDir,
    size: (usize, usize),
    pix_fmt: &str,
    frames: usize,
    extra: &[&str],
) -> (IvfFile, Vec<Vec<u8>>, PixelFormat) {
    let (w, h) = size;
    let ivf = dir.path("ref.ivf");
    let src = format!("testsrc2=s={w}x{h}:r=25");
    let n = frames.to_string();
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        src.as_str(),
        "-frames:v",
        n.as_str(),
        "-c:v",
        "libsvtav1",
        "-preset",
        "10",
        "-pix_fmt",
        pix_fmt,
        "-svtav1-params",
        "lp=2",
    ];
    args.extend_from_slice(extra);
    args.push(s(&ivf));
    ffmpeg(&args);
    let yuv = dir.path("ref.yuv");
    ffmpeg(&[
        "-c:v",
        "libdav1d",
        "-i",
        s(&ivf),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        s(&yuv),
    ]);
    let fmt = PixelFormat::from_name(pix_fmt).unwrap();
    let file = read_ivf(&std::fs::read(&ivf).unwrap());
    assert_eq!(&file.fourcc, b"AV01");
    let frames = raw_frames(&std::fs::read(&yuv).unwrap(), fmt, w, h);
    (file, frames, fmt)
}

fn assert_same(out: &[VideoFrame], want: &[Vec<u8>], fmt: PixelFormat, size: (usize, usize), what: &str) {
    assert_eq!(out.len(), want.len(), "{what}: frame count");
    for (i, f) in out.iter().enumerate() {
        assert_eq!(f.format, fmt, "{what}");
        assert_eq!((f.width, f.height), size, "{what}");
        assert!(f.to_packed_bytes() == want[i], "{what}: frame {i} differs from libdav1d");
    }
}

fn decode_case(tag: &str, size: (usize, usize), pix_fmt: &str, frames: usize, extra: &[&str]) {
    if !have_ffmpeg() || !ffmpeg_has("-encoders", "libsvtav1") || !ffmpeg_has("-decoders", "libdav1d") {
        return;
    }
    let dir = TempDir::new(tag);
    let (ivf, want, fmt) = svt_reference(&dir, size, pix_fmt, frames, extra);
    let packets = ivf_packets(&ivf);
    assert_eq!(packets.len(), frames);

    // 1. Temporal units as stored in IVF (with temporal delimiters), no extradata.
    let mut dec = decoder(&[]);
    let out = decode_all(dec.as_mut(), &packets);
    assert_same(&out, &want, fmt, size, &format!("{tag} (IVF)"));
    for (i, f) in out.iter().enumerate() {
        assert_eq!(f.pts, Some(ivf.frames[i].0), "{tag}: pts of frame {i}");
        assert_eq!(f.time_base, ivf.time_base);
        assert_eq!(f.duration, 1);
    }
    assert!(out[0].key);
    assert!(out.iter().skip(1).any(|f| !f.key));

    // 2. Container form: av1C extradata, no temporal delimiters, and the sequence
    //    header removed from the packets (so it *must* come from the extradata).
    let seq = obu::find_sequence_header(&packets[0].data).expect("sequence header in the first TU");
    let av1c = obu::build_av1c(&seq).unwrap();
    assert_eq!(av1c[0], 0x81);
    let hdr = obu::parse_sequence_header(seq.payload).unwrap();
    assert_eq!((hdr.max_width, hdr.max_height), size);
    assert_eq!(hdr.bit_depth as usize, fmt.desc().depth as usize);
    let stripped: Vec<Packet> = packets
        .iter()
        .map(|p| {
            let mut data = Vec::new();
            for o in obu::split_obus(&p.data).unwrap() {
                if o.obu_type != obu::OBU_TEMPORAL_DELIMITER && o.obu_type != obu::OBU_SEQUENCE_HEADER {
                    data.extend_from_slice(o.raw);
                }
            }
            let mut q = p.clone();
            q.data = data;
            q
        })
        .collect();
    let mut dec = decoder(&av1c);
    let out = decode_all(dec.as_mut(), &stripped);
    assert_same(&out, &want, fmt, size, &format!("{tag} (av1C, no TD)"));

    // 3. Single threaded, no frame delay: one frame out per packet in.
    let mut dec = decoder_with(&[], &options(&[("threads", "1"), ("low_delay", "1")]));
    let mut out = Vec::new();
    for (i, p) in packets.iter().enumerate() {
        dec.send_packet(p).unwrap();
        drain_frames(dec.as_mut(), &mut out);
        assert_eq!(out.len(), i + 1, "{tag}: low delay decoding returns each frame immediately");
    }
    dec.flush().unwrap();
    assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
    assert_same(&out, &want, fmt, size, &format!("{tag} (low delay)"));

    // 4. Seek: reset and restart from the beginning.
    dec.reset();
    let out = decode_all(dec.as_mut(), &packets);
    assert_same(&out, &want, fmt, size, &format!("{tag} (after reset)"));
}

#[test]
fn decode_420_8bit() {
    decode_case("av1-420", (320, 240), "yuv420p", 30, &["-g", "12"]);
}

#[test]
fn decode_420_10bit() {
    decode_case("av1-420-10", (320, 240), "yuv420p10le", 20, &[]);
}

#[test]
fn decode_odd_size_and_720p() {
    decode_case("av1-odd", (318, 178), "yuv420p", 12, &[]);
    decode_case("av1-720p", (1280, 720), "yuv420p", 8, &[]);
}

#[test]
fn decode_film_grain() {
    // Film grain synthesis is applied by the decoder, exactly like libdav1d does.
    if !have_ffmpeg() || !ffmpeg_has("-encoders", "libsvtav1") || !ffmpeg_has("-decoders", "libdav1d") {
        return;
    }
    let dir = TempDir::new("av1-grain");
    let size = (320, 240);
    let ivf = dir.path("g.ivf");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=320x240:r=25",
        "-frames:v",
        "10",
        "-c:v",
        "libsvtav1",
        "-preset",
        "10",
        "-pix_fmt",
        "yuv420p",
        "-svtav1-params",
        "film-grain=12:film-grain-denoise=0:lp=2",
        s(&ivf),
    ]);
    let yuv = dir.path("g.yuv");
    ffmpeg(&[
        "-c:v",
        "libdav1d",
        "-i",
        s(&ivf),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        s(&yuv),
    ]);
    let want = raw_frames(&std::fs::read(&yuv).unwrap(), PixelFormat::Yuv420p, size.0, size.1);
    let file = read_ivf(&std::fs::read(&ivf).unwrap());
    let packets = ivf_packets(&file);
    let seq = obu::parse_sequence_header(obu::find_sequence_header(&packets[0].data).unwrap().payload).unwrap();
    assert!(seq.film_grain_params_present, "test stream should carry film grain parameters");
    let mut dec = decoder(&[]);
    let out = decode_all(dec.as_mut(), &packets);
    assert_same(&out, &want, PixelFormat::Yuv420p, size, "film grain");
    // With synthesis off the pictures differ (they are the clean reconstruction).
    let mut dec = decoder_with(&[], &options(&[("film_grain", "0")]));
    let clean = decode_all(dec.as_mut(), &packets);
    assert_eq!(clean.len(), want.len());
    assert!(clean[0].to_packed_bytes() != want[0]);
}

#[test]
fn garbage_input_never_panics() {
    let mut dec = decoder(&[]);
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for len in [0usize, 1, 2, 5, 33, 200, 2000] {
        let data: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
        let _ = dec.send_packet(&Packet::new(0, data.clone()));
        // Plausible OBU framing around garbage payloads.
        let mut tu = vec![0x12, 0x00, 0x0a];
        obu::write_leb128(&mut tu, data.len() as u64);
        tu.extend_from_slice(&data);
        tu.extend_from_slice(&[0x32, 0x03, 1, 2, 3]);
        let _ = dec.send_packet(&Packet::new(0, tu));
        while dec.receive_frame().is_ok() {}
    }
    dec.flush().unwrap();
    while dec.receive_frame().is_ok() {}
    assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
    // Odd extradata is tolerated at construction.
    for extra in [&[0x81u8][..], &[0x81, 0, 0, 0, 0xff, 0xff], &[1, 2, 3], &[0x0a, 0x7f]] {
        let mut d = decoder(extra);
        let _ = d.send_packet(&Packet::new(0, vec![0x12, 0x00]));
    }
}

// ------------------------------------------------------------------------------
// Encoder
// ------------------------------------------------------------------------------

fn round_trip(
    fmt: PixelFormat,
    w: usize,
    h: usize,
    n: usize,
    opts: Options,
) -> (Vec<VideoFrame>, Vec<Packet>, Vec<VideoFrame>) {
    let clip = synth_clip(fmt, w, h, n, 25);
    let mut cfg = encoder_config(CodecId::Av1, fmt, w, h, 25);
    cfg.options = opts;
    let mut enc = encoder(&cfg);
    assert_eq!(enc.params().codec_id, CodecId::Av1);
    assert_eq!(enc.params().pix_fmt, Some(fmt));
    let packets = encode_all(enc.as_mut(), &clip);
    assert_eq!(packets.len(), n, "one packet (temporal unit) per frame");
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.pts, Some(i as i64));
        assert_eq!(p.dts, p.pts);
        assert_eq!(p.duration, 1);
        assert_eq!(p.time_base, Rational::new(1, 25));
        // Raw temporal units start with a temporal delimiter.
        assert_eq!(obu::split_obus(&p.data).unwrap()[0].obu_type, obu::OBU_TEMPORAL_DELIMITER);
    }
    assert!(packets[0].key);
    let mut dec = decoder(&[]);
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out.len(), n);
    for (i, f) in out.iter().enumerate() {
        assert_eq!(f.pts, Some(i as i64));
        assert_eq!(f.format, fmt);
        assert_eq!((f.width, f.height), (w, h));
    }
    (clip, packets, out)
}

#[test]
fn encode_decode_round_trip_default_settings() {
    // Default speed (6) and quantizer (100).
    let (clip, packets, out) = round_trip(PixelFormat::Yuv420p, 320, 240, 16, Options::new());
    let q = mean_psnr(&packed(&clip), &packed(&out), 8);
    assert!(q > 30.0, "PSNR {q:.2} dB at default settings");
    assert_eq!(packets.iter().filter(|p| p.key).count(), 1);
}

#[test]
fn encode_decode_all_pixel_formats() {
    for fmt in [
        PixelFormat::Yuv420p,
        PixelFormat::Yuv422p,
        PixelFormat::Yuv444p,
        PixelFormat::Yuv420p10le,
        PixelFormat::Yuv422p10le,
        PixelFormat::Yuv444p10le,
        PixelFormat::Yuv420p12le,
    ] {
        let (clip, _, out) = round_trip(fmt, 176, 144, 6, fast(&[]));
        let depth = fmt.desc().depth as u32;
        let q = mean_psnr(&packed(&clip), &packed(&out), depth);
        assert!(q > 30.0, "{fmt}: PSNR {q:.2} dB");
    }
}

#[test]
fn odd_sizes_and_padded_strides() {
    // Width/height that are not multiples of 8, and input planes with padding.
    let (w, h, n) = (150, 98, 5);
    let mut clip = synth_clip(PixelFormat::Yuv420p, w, h, n, 25);
    for f in &mut clip {
        for (i, p) in f.planes.iter_mut().enumerate() {
            let pw = PixelFormat::Yuv420p.plane_width(i, w);
            let ph = PixelFormat::Yuv420p.plane_height(i, h);
            let stride = pw + 13;
            let mut data = vec![0x55u8; stride * (ph - 1) + pw];
            for y in 0..ph {
                data[y * stride..y * stride + pw].copy_from_slice(&p.data[y * pw..(y + 1) * pw]);
            }
            p.data = data.into();
            p.stride = stride;
        }
    }
    let mut cfg = encoder_config(CodecId::Av1, PixelFormat::Yuv420p, w, h, 25);
    cfg.options = fast(&[]);
    let mut enc = encoder(&cfg);
    let packets = encode_all(enc.as_mut(), &clip);
    let mut dec = decoder(&[]);
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out.len(), n);
    assert_eq!((out[0].width, out[0].height), (w, h));
    let q = mean_psnr(&packed(&clip), &packed(&out), 8);
    assert!(q > 30.0, "PSNR {q:.2} dB");
}

#[test]
fn global_header_produces_av1c_and_container_packets() {
    let (w, h, n) = (176, 144, 8);
    let clip = synth_clip(PixelFormat::Yuv420p10le, w, h, n, 25);
    let mut cfg = encoder_config(CodecId::Av1, PixelFormat::Yuv420p10le, w, h, 25);
    cfg.global_header = true;
    cfg.options = fast(&[]);
    let mut enc = encoder(&cfg);
    let av1c = enc.params().extradata.clone();
    assert!(av1c.len() > 4, "av1C with configOBUs");
    assert_eq!(av1c[0], 0x81);
    assert_eq!(av1c[1] >> 5, 0, "main profile");
    assert_eq!(av1c[2] & 0x40, 0x40, "high_bitdepth");
    assert_eq!(av1c[2] & 0x0c, 0x0c, "4:2:0 subsampling");
    let cfg_obus = obu::split_obus(obu::config_obus(&av1c)).unwrap();
    assert_eq!(cfg_obus.len(), 1);
    assert_eq!(cfg_obus[0].obu_type, obu::OBU_SEQUENCE_HEADER);
    let seq = obu::parse_sequence_header(cfg_obus[0].payload).unwrap();
    assert_eq!((seq.max_width, seq.max_height, seq.bit_depth), (w, h, 10));

    let packets = encode_all(enc.as_mut(), &clip);
    assert_eq!(packets.len(), n);
    for p in &packets {
        let obus = obu::split_obus(&p.data).unwrap();
        assert!(obus.iter().all(|o| o.obu_type != obu::OBU_TEMPORAL_DELIMITER && o.has_size_field));
    }
    // The sequence header announced up front is the one the stream really uses.
    let in_band = obu::find_sequence_header(&packets[0].data).expect("keyframe carries a sequence header");
    assert_eq!(in_band.payload, cfg_obus[0].payload);

    let mut dec = decoder(&av1c);
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out.len(), n);
    assert!(mean_psnr(&packed(&clip), &packed(&out), 10) > 30.0);
}

#[test]
fn encoder_options() {
    let (w, h, n) = (192, 144, 12);
    let clip = synth_clip(PixelFormat::Yuv420p, w, h, n, 25);
    let run = |opts: &[(&str, &str)], bit_rate: u64| -> Vec<Packet> {
        let mut cfg = encoder_config(CodecId::Av1, PixelFormat::Yuv420p, w, h, 25);
        cfg.options = fast(opts);
        cfg.params.bit_rate = bit_rate;
        let mut enc = encoder(&cfg);
        let p = encode_all(enc.as_mut(), &clip);
        assert_eq!(p.len(), n, "{opts:?}");
        p
    };
    let total = |p: &[Packet]| p.iter().map(|p| p.data.len()).sum::<usize>();
    // Quantizer: lower → bigger. crf N == qp 4N.
    let q40 = total(&run(&[("qp", "40")], 0));
    let q120 = total(&run(&[("qp", "120")], 0));
    let q220 = total(&run(&[("qp", "220")], 0));
    assert!(q40 > q120 && q120 > q220, "sizes {q40} {q120} {q220}");
    assert_eq!(total(&run(&[("crf", "30")], 0)), q120);
    // Bitrate mode.
    let lo = total(&run(&[], 100_000));
    let hi = total(&run(&[], 1_500_000));
    assert!(hi > lo, "bitrate sizes {lo} {hi}");
    // Keyframe interval.
    let p = run(&[("g", "4"), ("keyint_min", "4")], 0);
    let keys: Vec<usize> = p.iter().enumerate().filter(|(_, p)| p.key).map(|(i, _)| i).collect();
    assert_eq!(keys, vec![0, 4, 8]);
    // Low latency, tiles, threads and the preset spelling all work and decode.
    for opts in [
        vec![("low_latency", "1")],
        vec![("tiles", "4"), ("threads", "2")],
        vec![("tile-columns", "2"), ("tile-rows", "1")],
        vec![("preset", "9")],
        vec![("preset", "veryfast"), ("tune", "psnr")],
    ] {
        let p = run(&opts, 0);
        let mut dec = decoder(&[]);
        let out = decode_all(dec.as_mut(), &p);
        assert_eq!(out.len(), n, "{opts:?}");
        assert!(mean_psnr(&packed(&clip), &packed(&out), 8) > 30.0, "{opts:?}");
    }
    // Bad settings are errors, not panics.
    let reg = registry();
    let make = reg.encoder_by_name("librav1e").unwrap().encoder.unwrap();
    for (opts, dims, fmt) in [
        (vec![("speed", "11")], (w, h), PixelFormat::Yuv420p),
        (vec![("qp", "300")], (w, h), PixelFormat::Yuv420p),
        (vec![("crf", "64")], (w, h), PixelFormat::Yuv420p),
        (vec![("preset", "warp")], (w, h), PixelFormat::Yuv420p),
        (vec![("tune", "butter")], (w, h), PixelFormat::Yuv420p),
        (vec![("g", "x")], (w, h), PixelFormat::Yuv420p),
        (vec![], (8, 8), PixelFormat::Yuv420p),
        (vec![], (w, h), PixelFormat::Rgb24),
    ] {
        let mut cfg = encoder_config(CodecId::Av1, fmt, dims.0, dims.1, 25);
        cfg.options = options(&opts);
        assert!(make(&cfg).is_err(), "{opts:?} {dims:?} {fmt} should be rejected");
    }
    // Wrong frames are refused; frames after flush too.
    let mut cfg = encoder_config(CodecId::Av1, PixelFormat::Yuv420p, w, h, 25);
    cfg.options = fast(&[]);
    let mut enc = encoder(&cfg);
    assert!(enc.send_frame(&Frame::Video(synth_frame(PixelFormat::Yuv420p, 64, 64, 0))).is_err());
    assert!(enc.send_frame(&Frame::Video(synth_frame(PixelFormat::Yuv444p, w, h, 0))).is_err());
    enc.flush().unwrap();
    assert!(enc.send_frame(&Frame::Video(synth_frame(PixelFormat::Yuv420p, w, h, 0))).is_err());
    assert!(matches!(enc.receive_packet(), Err(Error::Eof)));
}

/// Our encoder's output must be a clean stream for ffmpeg (libdav1d), with every
/// frame present, decent quality, and our decoder must agree with libdav1d bit for bit.
#[test]
fn ffmpeg_accepts_our_streams() {
    if !have_ffmpeg() || !ffmpeg_has("-decoders", "libdav1d") {
        return;
    }
    let dir = TempDir::new("av1-enc");
    for (tag, fmt, name, w, h, n, opts, bit_rate) in [
        ("default", PixelFormat::Yuv420p, "yuv420p", 320usize, 240usize, 20usize, vec![], 0u64),
        ("422-10", PixelFormat::Yuv422p10le, "yuv422p10le", 176, 144, 8, vec![("speed", "10")], 0),
        ("444", PixelFormat::Yuv444p, "yuv444p", 176, 144, 8, vec![("speed", "10")], 0),
        (
            "bitrate-tiles",
            PixelFormat::Yuv420p,
            "yuv420p",
            640,
            360,
            16,
            vec![("speed", "10"), ("tiles", "4"), ("g", "8")],
            500_000,
        ),
    ] {
        let clip = synth_clip(fmt, w, h, n, 25);
        let mut cfg = encoder_config(CodecId::Av1, fmt, w, h, 25);
        cfg.options = options(&opts);
        cfg.params.bit_rate = bit_rate;
        let mut enc = encoder(&cfg);
        let packets = encode_all(enc.as_mut(), &clip);
        let ivf = dir.path(&format!("{tag}.ivf"));
        std::fs::write(&ivf, write_ivf(b"AV01", w, h, Rational::new(1, 25), &packets)).unwrap();
        let log = ffmpeg(&["-c:v", "libdav1d", "-i", s(&ivf), "-f", "null", "-"]);
        assert!(log.trim().is_empty(), "{tag}: ffmpeg complained:\n{log}");
        assert_eq!(probe_frame_count(&ivf), n, "{tag}: frame count seen by ffprobe");
        let yuv = dir.path(&format!("{tag}.yuv"));
        ffmpeg(&[
            "-c:v",
            "libdav1d",
            "-i",
            s(&ivf),
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            name,
            s(&yuv),
        ]);
        let decoded = raw_frames(&std::fs::read(&yuv).unwrap(), fmt, w, h);
        assert_eq!(decoded.len(), n, "{tag}");
        let q = mean_psnr(&packed(&clip), &decoded, fmt.desc().depth as u32);
        assert!(q > 30.0, "{tag}: PSNR {q:.2} dB");
        let mut dec = decoder(&[]);
        let ours = decode_all(dec.as_mut(), &packets);
        assert!(packed(&ours) == decoded, "{tag}: our decode differs from libdav1d's");
        let info = ffprobe(&[
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt",
            "-of",
            "csv=p=0",
            s(&ivf),
        ]);
        assert!(info.contains(&format!("{w},{h},{name}")), "{tag}: {info}");
    }
}

#[test]
fn colour_description_round_trips() {
    let (w, h) = (176, 144);
    let mut cfg = encoder_config(CodecId::Av1, PixelFormat::Yuv420p, w, h, 25);
    cfg.options = fast(&[]);
    cfg.params.color = fffmpeg_core::ColorInfo {
        range: fffmpeg_core::ColorRange::Full,
        matrix: fffmpeg_core::ColorMatrix::Bt709,
        primaries: 1,
        transfer: 13,
    };
    let mut enc = encoder(&cfg);
    let packets = encode_all(enc.as_mut(), &synth_clip(PixelFormat::Yuv420p, w, h, 2, 25));
    let mut dec = decoder(&[]);
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out[0].color, cfg.params.color);
}
