//! AudioToolbox codecs against ffmpeg.
#![cfg(target_os = "macos")]
mod common;
use common::*;
use fffmpeg_core::h26x::{aac_make_asc, aac_parse_asc};
use fffmpeg_core::*;

fn aac_config(rate: u32, channels: u16, opts: &[(&str, &str)]) -> EncoderConfig {
    let p = CodecParameters::audio(CodecId::Aac, rate, channels, SampleFormat::F32);
    let mut cfg = EncoderConfig::new(p, Rational::new(1, rate as i64));
    for (k, v) in opts {
        cfg.options.set(*k, *v);
    }
    cfg
}

fn aac_encode(cfg: &EncoderConfig, frames: Vec<Frame>) -> (CodecParameters, Vec<Packet>) {
    let reg = registry();
    let desc = reg.encoder_by_name("aac_at").unwrap();
    assert_eq!(desc.name, "aac_at");
    let mut enc = (desc.encoder.unwrap())(cfg).unwrap();
    let params = enc.params().clone();
    let packets = encode_all(enc.as_mut(), frames.into_iter());
    (params, packets)
}

fn write_adts(path: &str, packets: &[Packet], rate: u32, channels: u8) {
    let mut out = Vec::new();
    for p in packets {
        out.extend_from_slice(&adts_header(rate, channels, p.data.len()));
        out.extend_from_slice(&p.data);
    }
    std::fs::write(path, out).unwrap();
}

fn aac_at_decoder(params: &CodecParameters) -> Box<dyn Decoder> {
    let reg = registry();
    let desc = reg.decoder_by_name("aac_at").unwrap();
    assert_eq!(desc.name, "aac_at");
    (desc.decoder.unwrap())(params, &Options::new()).unwrap()
}

fn audio_planes(frames: &[Frame]) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = Vec::new();
    for f in frames {
        let Frame::Audio(a) = f else { panic!("expected audio") };
        let p = a.data.to_f32();
        if out.is_empty() {
            out = vec![Vec::new(); p.len()];
        }
        for (o, c) in out.iter_mut().zip(p) {
            o.extend(c);
        }
    }
    out
}

#[test]
fn aac_encode_stereo_matches_source() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("aacenc");
    let (rate, ch) = (44100u32, 2usize);
    let signal = sweep_noise(rate, ch, 3.0);
    let n = signal[0].len();
    let cfg = aac_config(rate, ch as u16, &[]);
    // Odd frame sizes: the encoder does its own buffering.
    let (params, packets) = aac_encode(&cfg, audio_frames(&signal, rate, 1000));
    assert_eq!(aac_parse_asc(&params.extradata).unwrap(), (2, rate, ch as u8), "AudioSpecificConfig");
    assert_eq!(params.frame_size, 1024);
    assert_eq!(params.initial_padding, 2112, "AAC-LC priming");
    assert_eq!(params.bit_rate, 128_000, "default bit rate for stereo");
    // Timestamps: first packet starts `initial_padding` early, then 1024 sample steps.
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.pts, Some(i as i64 * 1024 - 2112));
        assert_eq!(p.dts, p.pts);
        assert_eq!(p.duration, 1024);
        assert_eq!(p.time_base, Rational::new(1, rate as i64));
        assert!(p.key);
    }
    // Enough packets to cover priming + signal, without excessive padding.
    let total = packets.len() * 1024;
    assert!(total >= n + 2112 && total <= n + 2112 + 2 * 1024, "{} packets for {n} samples", packets.len());
    let bits: usize = packets.iter().map(|p| p.data.len() * 8).sum();
    let kbps = bits as f64 / (n as f64 / rate as f64) / 1000.0;
    assert!((90.0..170.0).contains(&kbps), "bit rate {kbps} kb/s");

    let adts = t.s("out.aac");
    write_adts(&adts, &packets, rate, ch as u8);
    let err = ffmpeg(&["-i", &adts, "-f", "null", "-"]);
    assert!(err.trim().is_empty(), "ffmpeg complained:\n{err}");
    let pcm = t.s("out.f32");
    ffmpeg(&["-i", &adts, "-f", "f32le", "-c:a", "pcm_f32le", &pcm]);
    let decoded = read_f32le(&pcm, ch);
    assert_eq!(decoded[0].len(), total, "ffmpeg decodes every packet");
    for c in 0..ch {
        let lag = best_lag(&signal[c], &decoded[c], 4096);
        assert_eq!(lag, 2112, "channel {c}: encoder delay must equal initial_padding");
        let snr = snr_db(&signal[c], &decoded[c], lag);
        println!("aac_at 128k stereo, channel {c}: SNR {snr:.1} dB");
        assert!(snr > 20.0, "channel {c}: SNR {snr}");
    }
}

/// Bit rates of ffmpeg 8.1.2's `aac_at` with none asked for, in kbit/s: 128, or the nearest one
/// that AudioToolbox has for the rate, the channels and the profile.
#[test]
fn aac_default_bit_rates_are_ffmpegs() {
    let reg = registry();
    let make = reg.encoder_by_name("aac_at").unwrap().encoder.unwrap();
    let kbit = |rate: u32, ch: u16, opts: &[(&str, &str)]| {
        let enc = make(&aac_config(rate, ch, opts)).unwrap();
        (enc.params().bit_rate / 1000, enc.params().profile)
    };
    for (rate, profile, want) in [
        (16000, "aac_low", [(1, 48), (2, 96), (6, 128)]),
        (44100, "aac_low", [(1, 128), (2, 128), (6, 160)]),
        (48000, "aac_low", [(1, 128), (2, 128), (6, 160)]),
        (44100, "aac_he", [(1, 40), (2, 80), (6, 128)]),
        (48000, "aac_he", [(1, 40), (2, 80), (6, 128)]),
    ] {
        for (ch, want) in want {
            assert_eq!(kbit(rate, ch, &[("profile", profile)]).0, want, "{rate} Hz, {ch} channels, {profile}");
        }
    }
    for rate in [44100, 48000] {
        assert_eq!(kbit(rate, 2, &[("profile", "aac_he_v2")]), (48, Some(28)));
        // one channel has no parametric stereo
        assert_eq!(kbit(rate, 1, &[("profile", "aac_he_v2")]), (40, Some(4)));
        // in place of the native encoder: next to its 69, 128 and 341
        for (ch, want) in [(1, 72), (2, 128), (6, 320)] {
            assert_eq!(kbit(rate, ch, &[("by_default", "1")]).0, want, "{rate} Hz, {ch} channels");
        }
    }
}

#[test]
fn aac_encode_rates_channels_and_modes() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("aacmodes");
    let reg = registry();
    let desc = reg.encoder_by_name("aac_at").unwrap();
    for &rate in desc.sample_rates {
        for ch in [1usize, 2] {
            let signal = sweep_noise(rate, ch, 1.0);
            let (params, packets) = aac_encode(&aac_config(rate, ch as u16, &[]), audio_frames(&signal, rate, 4096));
            assert_eq!(aac_parse_asc(&params.extradata).unwrap(), (2, rate, ch as u8));
            let adts = t.s("r.aac");
            write_adts(&adts, &packets, rate, ch as u8);
            let pcm = t.s("r.f32");
            ffmpeg(&["-i", &adts, "-f", "f32le", &pcm]);
            let decoded = read_f32le(&pcm, ch);
            let lag = params.initial_padding as usize;
            let snr = snr_db(&signal[0], &decoded[0], lag);
            assert!(snr > 12.0, "{rate} Hz {ch}ch: SNR {snr} (bit rate {})", params.bit_rate);
        }
    }
    // S16 input.
    let signal = sweep_noise(48000, 2, 1.0);
    let s16: Vec<Frame> = audio_frames(&signal, 48000, 4800)
        .into_iter()
        .map(|f| {
            let Frame::Audio(mut a) = f else { unreachable!() };
            a.data = a.data.convert(SampleFormat::S16);
            Frame::Audio(a)
        })
        .collect();
    let mut cfg = aac_config(48000, 2, &[]);
    cfg.params.sample_fmt = Some(SampleFormat::S16);
    let (_, packets) = aac_encode(&cfg, s16);
    write_adts(&t.s("s16.aac"), &packets, 48000, 2);
    ffmpeg(&["-i", &t.s("s16.aac"), "-f", "f32le", &t.s("s16.f32")]);
    assert!(snr_db(&signal[0], &read_f32le(&t.s("s16.f32"), 2)[0], 2112) > 20.0);

    // Rate control: explicit bit rates are honoured, VBR quality is monotone.
    let signal = sweep_noise(44100, 2, 4.0);
    let size = |opts: &[(&str, &str)], bit_rate: u64| -> (f64, u64) {
        let mut cfg = aac_config(44100, 2, opts);
        cfg.params.bit_rate = bit_rate;
        let (params, packets) = aac_encode(&cfg, audio_frames(&signal, 44100, 2048));
        (packets.iter().map(|p| p.data.len() * 8).sum::<usize>() as f64 / 4.0 / 1000.0, params.bit_rate)
    };
    let (low, _) = size(&[("aac_at_mode", "cbr")], 64_000);
    let (high, reported) = size(&[("aac_at_mode", "cbr")], 256_000);
    println!("aac_at cbr: 64k -> {low:.0} kb/s, 256k -> {high:.0} kb/s");
    assert_eq!(reported, 256_000);
    assert!((55.0..75.0).contains(&low) && (230.0..280.0).contains(&high));
    // without a mode a bit rate is constant, as with ffmpeg
    assert_eq!(size(&[], 128_000), size(&[("aac_at_mode", "cbr")], 128_000));
    let (abr, _) = size(&[("aac_at_mode", "abr")], 96_000);
    assert!((75.0..120.0).contains(&abr), "abr {abr}");
    let (q_best, _) = size(&[("q", "0")], 0);
    let (q_worst, _) = size(&[("q", "14")], 0);
    println!("aac_at vbr: q=0 -> {q_best:.0} kb/s, q=14 -> {q_worst:.0} kb/s");
    assert!(q_best > q_worst * 1.5);
    let make = desc.encoder.unwrap();
    assert!(matches!(make(&aac_config(44100, 2, &[("aac_at_mode", "bogus")])), Err(Error::InvalidArgument(_))));
    assert!(matches!(make(&aac_config(44100, 2, &[("profile", "bogus")])), Err(Error::InvalidArgument(_))));
    assert!(make(&aac_config(0, 2, &[])).is_err());
    assert!(make(&aac_config(44100, 0, &[])).is_err());
    assert!(make(&aac_config(44100, 9, &[])).is_err());
    // An unsupported sample rate is refused cleanly.
    assert!(make(&aac_config(7000, 2, &[])).is_err());
    // Flush without input: clean EOF, no packets.
    let mut enc = make(&aac_config(44100, 2, &[])).unwrap();
    enc.flush().unwrap();
    assert!(matches!(enc.receive_packet(), Err(Error::Eof)));
}

#[test]
fn aac_multichannel_order() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("aacmc");
    let rate = 48000u32;
    for ch in [3usize, 4, 5, 6, 7, 8] {
        // One distinct tone per channel (the LFE gets a low one it can carry).
        let lfe = if ch >= 6 { Some(3) } else { None };
        let freqs: Vec<f64> = (0..ch).map(|c| if Some(c) == lfe { 60.0 } else { 500.0 + 350.0 * c as f64 }).collect();
        let n = rate as usize * 2;
        let signal: Vec<Vec<f32>> = freqs
            .iter()
            .map(|f| {
                (0..n).map(|i| (0.3 * (2.0 * std::f64::consts::PI * f * i as f64 / rate as f64).sin()) as f32).collect()
            })
            .collect();
        let (params, packets) = aac_encode(&aac_config(rate, ch as u16, &[]), audio_frames(&signal, rate, 1024));
        // MPEG-4 channel configuration: 1..6 = that many channels, 11 = 6.1, 12 = 7.1.
        let config = fffmpeg_videotoolbox::bitstream::parse_asc(&params.extradata).unwrap().channel_config;
        assert_eq!(config as usize, [0, 1, 2, 3, 4, 5, 6, 11, 12][ch], "{ch} channels: channel configuration");
        let decoded = if config <= 7 {
            let adts = t.s("mc.aac");
            write_adts(&adts, &packets, rate, ch as u8);
            let pcm = t.s("mc.f32");
            ffmpeg(&["-i", &adts, "-f", "f32le", &pcm]);
            read_f32le(&pcm, ch)
        } else {
            // ADTS cannot signal configurations above 7; only our own decoder checks these.
            Vec::new()
        };
        // ffmpeg's decoder outputs its native order for this layout, which is ours.
        for c in 0..decoded.len() {
            let powers: Vec<f64> = freqs.iter().map(|f| tone_power(&decoded[c][4096..], *f, rate as f64)).collect();
            let strongest = powers.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(
                strongest, c,
                "{ch} channels: output channel {c} carries tone of channel {strongest} ({powers:?})"
            );
        }
        // And our own decoder restores the same order.
        let mut dec = aac_at_decoder(&params);
        let out = audio_planes(&decode_all(dec.as_mut(), &packets));
        assert_eq!(out.len(), ch);
        for c in 0..ch {
            let powers: Vec<f64> = freqs.iter().map(|f| tone_power(&out[c][4096..], *f, rate as f64)).collect();
            let strongest = powers.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(strongest, c, "{ch} channels: aac_at decoder channel {c} carries tone {strongest}");
        }
    }
}

#[test]
fn aac_decode_matches_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("aacdec");
    for (rate, ch) in [(44100u32, 2usize), (48000, 1), (22050, 2)] {
        let adts = t.s("in.aac");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &format!("sine=f=330:r={rate}:d=2,aformat=channel_layouts={}", if ch == 1 { "mono" } else { "stereo" }),
            "-f",
            "lavfi",
            "-i",
            &format!("anoisesrc=r={rate}:d=2:a=0.05:c=pink"),
            "-filter_complex",
            "[0][1]amix=inputs=2:normalize=0",
            "-ac",
            &ch.to_string(),
            "-c:a",
            "aac",
            "-aac_pns",
            "0",
            "-b:a",
            "128k",
            "-f",
            "adts",
            &adts,
        ]);
        let pcm = t.s("ref.f32");
        ffmpeg(&["-c:a", "aac", "-i", &adts, "-f", "f32le", &pcm]);
        let reference = read_f32le(&pcm, ch);
        let frames = parse_adts(&std::fs::read(&adts).unwrap());
        let mut params = CodecParameters::audio(CodecId::Aac, rate, ch as u16, SampleFormat::F32);
        params.extradata = aac_make_asc(2, rate, ch as u8);
        let tb = Rational::new(1, rate as i64);
        let packets: Vec<Packet> = frames
            .into_iter()
            .enumerate()
            .map(|(i, d)| {
                let mut p = Packet::new(0, d);
                p.pts = Some(i as i64 * 1024);
                p.duration = 1024;
                p.time_base = tb;
                p
            })
            .collect();
        let mut dec = aac_at_decoder(&params);
        let out = decode_all(dec.as_mut(), &packets);
        // Timestamps are continuous and start at the first packet's pts.
        let mut expect = 0i64;
        for f in &out {
            let Frame::Audio(a) = f else { panic!() };
            assert_eq!(a.format(), SampleFormat::F32);
            assert_eq!((a.sample_rate, a.channels()), (rate, ch));
            assert_eq!(a.pts, Some(expect));
            assert_eq!(a.time_base, tb);
            expect += a.samples() as i64;
        }
        let planes = audio_planes(&out);
        // Same number of samples as ffmpeg's decoder and sample-aligned with it.
        assert_eq!(planes[0].len(), reference[0].len(), "{rate} Hz {ch}ch: decoded length");
        for c in 0..ch {
            let snr = snr_db(&reference[c], &planes[c], 0);
            println!("aac_at decoder vs ffmpeg, {rate} Hz ch {c}: SNR {snr:.1} dB");
            assert!(snr > 60.0, "{rate} Hz channel {c}: SNR {snr}");
        }
        // After a reset the decoder starts over and yields the same audio again.
        dec.reset();
        let again = audio_planes(&decode_all(dec.as_mut(), &packets));
        assert_eq!(again[0].len(), planes[0].len());
        assert!(snr_db(&planes[0], &again[0], 0) > 100.0);
    }
}

#[test]
fn aac_round_trip_and_he() {
    if !have_ffmpeg() {
        return;
    }
    let (rate, ch) = (48000u32, 2usize);
    let signal = sweep_noise(rate, ch, 2.0);
    // LC round trip through our encoder and decoder.
    let (params, packets) = aac_encode(&aac_config(rate, 2, &[]), audio_frames(&signal, rate, 1024));
    let mut dec = aac_at_decoder(&params);
    let out = decode_all(dec.as_mut(), &packets);
    let Frame::Audio(first) = &out[0] else { panic!() };
    assert_eq!(first.pts, Some(-2112), "decoder output starts at the first packet's pts");
    let planes = audio_planes(&out);
    let snr = snr_db(&signal[0], &planes[0], 2112);
    println!("aac_at LC round trip: SNR {snr:.1} dB");
    assert!(snr > 20.0);

    // HE-AAC and HE-AAC v2: explicit SBR signalling in the ASC, 2048 sample frames.
    let tone: Vec<Vec<f32>> = (0..2)
        .map(|c| {
            (0..rate as usize * 2)
                .map(|i| {
                    (0.3 * (2.0 * std::f64::consts::PI * (440.0 + 220.0 * c as f64) * i as f64 / rate as f64).sin())
                        as f32
                })
                .collect()
        })
        .collect();
    for profile in ["aac_he", "aac_he_v2"] {
        let (params, packets) =
            aac_encode(&aac_config(rate, 2, &[("profile", profile)]), audio_frames(&tone, rate, 1024));
        assert_eq!(params.frame_size, 2048, "{profile}");
        let info = fffmpeg_videotoolbox::bitstream::parse_asc(&params.extradata).unwrap();
        assert!(info.sbr >= 1 && info.ext_sample_rate == rate, "{profile}: ASC {:02x?} -> {info:?}", params.extradata);
        for (i, p) in packets.iter().enumerate() {
            assert_eq!(p.pts, Some(i as i64 * 2048 - params.initial_padding as i64));
            assert_eq!(p.duration, 2048);
        }
        let kbps = packets.iter().map(|p| p.data.len() * 8).sum::<usize>() as f64 / 2.0 / 1000.0;
        // ffmpeg decodes the same packets (ADTS carries the core coder's rate and layout;
        // SBR / PS are detected implicitly) to full-rate stereo.
        let t = TempDir::new("he");
        let adts = t.s("he.aac");
        write_adts(&adts, &packets, info.sample_rate, info.channel_config);
        let pcm = t.s("he.f32");
        ffmpeg(&["-i", &adts, "-ar", &rate.to_string(), "-ac", "2", "-f", "f32le", &pcm]);
        let ff = read_f32le(&pcm, 2);
        let ff_rate = ffprobe(&["-show_entries", "stream=sample_rate", "-of", "csv=p=0", &adts]);
        println!("{profile}: ffmpeg sees {} Hz, {} samples", ff_rate.trim(), ff[0].len());
        assert!(tone_power(&ff[0][8192..], 440.0, rate as f64) > 0.005, "{profile}: ffmpeg lost the tone");
        let mut dec = aac_at_decoder(&params);
        let planes = audio_planes(&decode_all(dec.as_mut(), &packets));
        assert_eq!(planes.len(), 2);
        let got = planes[0].len() as i64;
        assert!(
            (got - (rate as i64 * 2 + params.initial_padding as i64)).abs() < 3 * 2048,
            "{profile}: decoded {got} samples"
        );
        // The tone survives at full sample rate.
        let p440 = tone_power(&planes[0][8192..], 440.0, rate as f64);
        let p_other = tone_power(&planes[0][8192..], 1000.0, rate as f64);
        println!("{profile}: {kbps:.0} kb/s, tone power {p440:.4} vs {p_other:.6}");
        assert!(p440 > 100.0 * p_other && p440 > 0.005, "{profile}: tone lost");
    }
}

#[test]
fn alac_and_mp3_decoders() {
    if !have_ffmpeg() {
        return;
    }
    let t = TempDir::new("atdec");
    let reg = registry();
    // ---- ALAC: lossless, so the PCM must be identical to ffmpeg's.
    for (fmt, bits, pcm_fmt, codec) in [("s16p", 16u32, "s16le", "pcm_s16le"), ("s32p", 24, "s32le", "pcm_s32le")] {
        let m4a = t.s("a.m4a");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:r=44100:d=1.5",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=r=44100:d=1.5:a=0.2",
            "-filter_complex",
            "[0][1]amerge=inputs=2",
            "-c:a",
            "alac",
            "-sample_fmt",
            fmt,
            &m4a,
        ]);
        let pcm = t.s("a.pcm");
        ffmpeg(&["-i", &m4a, "-f", pcm_fmt, "-c:a", codec, &pcm]);
        let reference = std::fs::read(&pcm).unwrap();
        let mut params = CodecParameters::audio(CodecId::Alac, 44100, 2, SampleFormat::S16);
        params.extradata = probe_extradata(&m4a);
        params.bits_per_sample = bits;
        assert_eq!(params.extradata.len(), 36);
        let packets = container_packets(&t, &m4a, Rational::new(1, 44100));
        let desc = reg.decoder_by_name("alac_at").unwrap();
        assert_eq!(desc.name, "alac_at");
        let mut dec = (desc.decoder.unwrap())(&params, &Options::new()).unwrap();
        let out = decode_all(dec.as_mut(), &packets);
        let mut bytes = Vec::new();
        for f in &out {
            let Frame::Audio(a) = f else { panic!() };
            match &a.data {
                AudioData::S16(p) => {
                    assert_eq!(bits, 16);
                    for i in 0..p[0].len() {
                        for c in p {
                            bytes.extend_from_slice(&c[i].to_le_bytes());
                        }
                    }
                }
                AudioData::S32(p) => {
                    assert_eq!(bits, 24);
                    for i in 0..p[0].len() {
                        for c in p {
                            bytes.extend_from_slice(&c[i].to_le_bytes());
                        }
                    }
                }
                other => panic!("unexpected sample format {:?}", other.format()),
            }
        }
        assert!(
            bytes == reference,
            "alac_at {bits}-bit output differs from ffmpeg ({} vs {} bytes)",
            bytes.len(),
            reference.len()
        );
    }
    // ---- MP3
    let mp3 = t.s("a.mp3");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:r=44100:d=2",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "192k",
        "-write_xing",
        "0",
        "-id3v2_version",
        "0",
        &mp3,
    ]);
    let pcm = t.s("mp3.f32");
    ffmpeg(&["-i", &mp3, "-f", "f32le", &pcm]);
    let reference = read_f32le(&pcm, 2);
    let packets = container_packets(&t, &mp3, Rational::new(1, 14_112_000));
    let desc = reg.decoder_by_name("mp3_at").unwrap();
    assert_eq!(desc.name, "mp3_at");
    let mut dec =
        (desc.decoder.unwrap())(&CodecParameters::audio(CodecId::Mp3, 44100, 2, SampleFormat::F32), &Options::new())
            .unwrap();
    let planes = audio_planes(&decode_all(dec.as_mut(), &packets));
    assert_eq!(planes.len(), 2);
    // Same length and alignment as ffmpeg's decoder (decoder delay included).
    assert_eq!(planes[0].len(), reference[0].len(), "mp3_at: decoded length");
    let snr = snr_db(&reference[0][2000..], &planes[0][2000..], 0);
    println!("mp3_at vs ffmpeg: SNR {snr:.1} dB");
    assert!(snr > 60.0, "mp3_at vs ffmpeg: SNR {snr}");
}

#[test]
fn audio_garbage_does_not_panic() {
    let reg = registry();
    let mut seed = 77u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for name in ["aac_at", "alac_at", "mp3_at"] {
        let desc = reg.decoder_by_name(name).unwrap();
        let mut params = CodecParameters::audio(desc.id, 44100, 2, SampleFormat::F32);
        match name {
            "aac_at" => params.extradata = aac_make_asc(2, 44100, 2),
            "alac_at" => {
                let mut c = vec![0, 0, 0, 36, b'a', b'l', b'a', b'c', 0, 0, 0, 0];
                c.extend_from_slice(&[
                    0, 0, 0x10, 0, 0, 16, 40, 10, 14, 2, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xac, 0x44,
                ]);
                params.extradata = c;
            }
            _ => {}
        }
        let mut dec = (desc.decoder.unwrap())(&params, &Options::new()).unwrap();
        for i in 0..300 {
            let len = (rnd() % 600) as usize + 1;
            let mut data: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
            if name == "mp3_at" && data.len() > 4 {
                data[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x00]);
            }
            let mut p = Packet::new(0, data);
            p.pts = Some(i * 1024);
            let _ = dec.send_packet(&p);
            while dec.receive_frame().is_ok() {}
        }
        let _ = dec.flush();
        while dec.receive_frame().is_ok() {}
        // Garbage extradata must be rejected or tolerated.
        for len in [0usize, 1, 2, 5, 24, 36, 64] {
            let mut p = params.clone();
            p.extradata = (0..len).map(|_| rnd() as u8).collect();
            let _ = (desc.decoder.unwrap())(&p, &Options::new());
        }
    }
}
