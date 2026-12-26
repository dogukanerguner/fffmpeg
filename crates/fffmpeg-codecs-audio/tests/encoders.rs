//! Encoder interop tests: audio is encoded with this crate's encoders, wrapped by the
//! tiny test writers in `common` (Ogg for Opus / Vorbis, plain concatenation for MP3)
//! and decoded by the system ffmpeg, which must accept the stream without complaint
//! and return the expected duration and quality. Skipped when ffmpeg is not installed.
// Which helpers are used depends on the enabled encoder features.
#![allow(unused_imports, unused_macros, dead_code)]

mod common;

use common::*;
use fffmpeg_core::{
    CodecId, CodecParameters, Encoder, EncoderConfig, Options, Packet, Rational, Registry, SampleFormat,
};

fn registry() -> Registry {
    let mut reg = Registry::new();
    fffmpeg_codecs_audio::register(&mut reg);
    reg
}

macro_rules! need_ffmpeg {
    () => {
        if !have_ffmpeg() {
            eprintln!("skipping: ffmpeg / ffprobe not found");
            return;
        }
    };
}

#[allow(dead_code)]
fn make(
    reg: &Registry,
    name: &str,
    id: CodecId,
    rate: u32,
    ch: u16,
    bit_rate: u64,
    tb: Rational,
    opts: &[(&str, &str)],
) -> Box<dyn Encoder> {
    let desc = reg.encoder_by_name(name).unwrap_or_else(|| panic!("encoder {name}"));
    assert_eq!(desc.id, id);
    let mut params = CodecParameters::audio(id, rate, ch, SampleFormat::F32);
    params.bit_rate = bit_rate;
    let mut cfg = EncoderConfig::new(params, tb);
    for (k, v) in opts {
        cfg.options.set(*k, *v);
    }
    (desc.encoder.unwrap())(&cfg).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The lavfi test signal rendered to planar f32 by ffmpeg.
#[allow(dead_code)]
fn signal(dir: &TempDir, ch: u16, rate: u32, seconds: f64) -> Vec<Vec<f32>> {
    let path = gen(dir, &format!("in_{ch}_{rate}.wav"), ch, rate, seconds, &["-c:a", "pcm_f32le"]);
    ffmpeg_decode_f32(&path, ch as usize, &[])
}

/// Packets tile the timeline: first at `-initial_padding`, each starting where the
/// previous one ended, ending exactly at `total` (all in `1/rate` units).
#[allow(dead_code)]
fn check_timeline(what: &str, packets: &[Packet], initial_padding: i64, total: i64) {
    assert!(!packets.is_empty(), "{what}: no packets");
    let mut expect = -initial_padding;
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.pts, Some(expect), "{what}: pts of packet {i}");
        assert_eq!(p.dts, p.pts);
        assert!(p.key, "{what}: audio packets are key frames");
        assert!(p.duration > 0 || i + 1 == packets.len(), "{what}: zero duration inside the stream");
        assert!(!p.data.is_empty());
        expect += p.duration;
    }
    assert_eq!(expect, total, "{what}: durations must add up to input + delay");
}

// ----------------------------------------------------------------------- Opus

#[cfg(feature = "opus")]
mod opus {
    use super::*;

    struct Case {
        name: &'static str,
        ch: u16,
        rate: u32,
        bit_rate: u64,
        opts: &'static [(&'static str, &'static str)],
        min_snr: f64,
    }

    #[test]
    fn libopus_streams_decode_with_ffmpeg() {
        need_ffmpeg!();
        let dir = TempDir::new("enc-opus");
        let reg = registry();
        let cases = [
            Case { name: "stereo 96k", ch: 2, rate: 48000, bit_rate: 96_000, opts: &[], min_snr: 14.0 },
            Case { name: "stereo default bitrate", ch: 2, rate: 48000, bit_rate: 0, opts: &[], min_snr: 14.0 },
            Case { name: "mono default bitrate", ch: 1, rate: 48000, bit_rate: 0, opts: &[], min_snr: 14.0 },
            Case {
                name: "stereo 160k cbr",
                ch: 2,
                rate: 48000,
                bit_rate: 160_000,
                opts: &[("vbr", "off")],
                min_snr: 17.0,
            },
            Case {
                name: "stereo 60 ms",
                ch: 2,
                rate: 48000,
                bit_rate: 96_000,
                opts: &[("frame_duration", "60")],
                min_snr: 12.0,
            },
            Case {
                name: "stereo 10 ms",
                ch: 2,
                rate: 48000,
                bit_rate: 128_000,
                opts: &[("frame_duration", "10")],
                min_snr: 12.0,
            },
            Case {
                name: "stereo 2.5 ms lowdelay",
                ch: 2,
                rate: 48000,
                bit_rate: 160_000,
                opts: &[("frame_duration", "2.5"), ("application", "lowdelay")],
                min_snr: 8.0,
            },
            Case {
                name: "mono voip 24k",
                ch: 1,
                rate: 48000,
                bit_rate: 24_000,
                opts: &[("application", "voip")],
                min_snr: f64::NEG_INFINITY,
            },
            Case {
                name: "mono 16 kHz voip",
                ch: 1,
                rate: 16000,
                bit_rate: 20_000,
                opts: &[("application", "voip"), ("vbr", "constrained")],
                min_snr: f64::NEG_INFINITY,
            },
            Case {
                name: "stereo 24 kHz fast",
                ch: 2,
                rate: 24000,
                bit_rate: 48_000,
                opts: &[("compression_level", "0")],
                min_snr: f64::NEG_INFINITY,
            },
            Case { name: "mono 8 kHz", ch: 1, rate: 8000, bit_rate: 12_000, opts: &[], min_snr: f64::NEG_INFINITY },
        ];
        for case in &cases {
            let input = signal(&dir, case.ch, case.rate, 3.0);
            let total = input[0].len() as i64;
            let tb = Rational::new(1, case.rate as i64);
            let mut enc = make(&reg, "libopus", CodecId::Opus, case.rate, case.ch, case.bit_rate, tb, case.opts);
            let packets = encode_all(enc.as_mut(), &input, case.rate, 1000, false);
            let params = enc.params().clone();

            // Stream description.
            assert_eq!(params.codec_id, CodecId::Opus);
            assert_eq!(&params.extradata[..8], b"OpusHead");
            assert_eq!(params.extradata[9] as u16, case.ch);
            let pre_skip = u16::from_le_bytes([params.extradata[10], params.extradata[11]]) as i64;
            assert!(params.initial_padding > 0);
            assert_eq!(
                pre_skip,
                params.initial_padding as i64 * 48000 / case.rate as i64,
                "{}: pre-skip is the delay at 48 kHz",
                case.name
            );
            let default_rate = if case.ch == 2 { 96_000 } else { 64_000 };
            assert_eq!(params.bit_rate, if case.bit_rate == 0 { default_rate } else { case.bit_rate }, "{}", case.name);
            check_timeline(case.name, &packets, params.initial_padding as i64, total);
            let frame_ms: f64 =
                case.opts.iter().find(|(k, _)| *k == "frame_duration").map_or(20.0, |(_, v)| v.parse().unwrap());
            let frame = (case.rate as f64 * frame_ms / 1000.0) as i64;
            assert!(packets[..packets.len() - 1].iter().all(|p| p.duration == frame), "{}: frame duration", case.name);
            if case.opts.contains(&("vbr", "off")) {
                let size = packets[0].data.len();
                assert!(packets.iter().all(|p| p.data.len() == size), "{}: CBR packets have one size", case.name);
                let expect = (case.bit_rate as f64 * frame_ms / 8000.0) as usize;
                assert!(size.abs_diff(expect) <= 1, "{}: CBR packet size {size}, expected {expect}", case.name);
            }
            let bytes: usize = packets.iter().map(|p| p.data.len()).sum();
            let actual = bytes as f64 * 8.0 / (total as f64 / case.rate as f64);
            eprintln!(
                "{}: {} packets, {:.1} kb/s (target {:.1})",
                case.name,
                packets.len(),
                actual / 1000.0,
                params.bit_rate as f64 / 1000.0
            );
            assert!(actual < params.bit_rate as f64 * 1.35 + 4000.0, "{}: bit rate {actual:.0}", case.name);

            // ffmpeg (libopus) must decode it cleanly and to the exact length.
            let total48 = total * 48000 / case.rate as i64;
            let path = dir.path("out.opus");
            std::fs::write(&path, ogg_opus_file(&params, &packets, total48)).unwrap();
            let (ok, stderr) = ffmpeg_stderr(&["-c:a", "libopus", "-i", &path.to_string_lossy(), "-f", "null", "-"]);
            assert!(ok && stderr.trim().is_empty(), "{}: ffmpeg complained: {stderr}", case.name);
            let decoded = ffmpeg_decode_f32(&path, case.ch as usize, &["-c:a", "libopus"]);
            assert_eq!(decoded[0].len() as i64, total48, "{}: decoded length", case.name);

            // The bridge's own decoder gives the same audio as libopus.
            let mut dparams = CodecParameters::audio(CodecId::Opus, 48000, case.ch, SampleFormat::F32);
            dparams.extradata = params.extradata.clone();
            dparams.initial_padding = pre_skip as u32;
            let mut dec = reg.make_decoder(&dparams, &Options::new()).unwrap();
            // The decoder works on a 48 kHz timeline.
            let tb48 = Rational::new(1, 48000);
            let dpackets: Vec<Packet> = packets
                .iter()
                .map(|p| {
                    let mut q = p.clone();
                    q.pts = p.pts.map(|v| fffmpeg_core::rescale(v, p.time_base, tb48));
                    q.dts = q.pts;
                    q.duration = fffmpeg_core::rescale(p.duration, p.time_base, tb48);
                    q.time_base = tb48;
                    q
                })
                .collect();
            let ours = decode_all(dec.as_mut(), &dpackets);
            assert_eq!(ours.errors, 0);
            assert_eq!(ours.first_pts, Some(0), "{}", case.name);
            assert_eq!(ours.planes[0].len() as i64, total48, "{}: own decoder trims to the input length", case.name);
            let agreement = snr_db(&decoded, &ours.planes, 0);
            assert!(agreement > 70.0, "{}: own decoder vs libopus {agreement:.1} dB", case.name);

            // Quality against the input (48 kHz cases; the others change sample rate).
            if case.rate == 48000 {
                let snr = snr_db(&input, &decoded, 0);
                eprintln!("{}: SNR {snr:.1} dB against the input", case.name);
                assert!(snr > case.min_snr, "{}: SNR {snr:.1} dB", case.name);
            }
        }
    }

    #[test]
    fn libopus_surround_and_s16_and_time_bases() {
        need_ffmpeg!();
        let dir = TempDir::new("enc-opus-ms");
        let reg = registry();

        // 5.1: channel order survives (distinct tone per channel).
        let rate = 48000u32;
        let n = rate as usize * 2;
        let freqs = [220.0f32, 330.0, 440.0, 60.0, 660.0, 880.0];
        let input: Vec<Vec<f32>> = freqs
            .iter()
            .map(|f| (0..n).map(|i| 0.3 * (std::f32::consts::TAU * f * i as f32 / rate as f32).sin()).collect())
            .collect();
        let mut enc = make(&reg, "libopus", CodecId::Opus, rate, 6, 256_000, Rational::new(1, 48000), &[]);
        let packets = encode_all(enc.as_mut(), &input, rate, 960, false);
        let params = enc.params().clone();
        assert_eq!(params.extradata[18], 1, "mapping family 1 for surround");
        assert_eq!(params.extradata.len(), 21 + 6);
        check_timeline("5.1", &packets, params.initial_padding as i64, n as i64);
        let path = dir.path("s51.opus");
        std::fs::write(&path, ogg_opus_file(&params, &packets, n as i64)).unwrap();
        let (ok, stderr) = ffmpeg_stderr(&["-c:a", "libopus", "-i", &path.to_string_lossy(), "-f", "null", "-"]);
        assert!(ok && stderr.trim().is_empty(), "5.1: ffmpeg complained: {stderr}");
        let decoded = ffmpeg_decode_f32(&path, 6, &["-c:a", "libopus"]);
        assert_eq!(decoded[0].len(), n);
        for c in 0..6 {
            let snr = snr_db(&input[c..c + 1], &decoded[c..c + 1], 0);
            assert!(snr > 12.0, "5.1 channel {c}: SNR {snr:.1} dB (channel order?)");
        }

        // S16 input and a millisecond time base.
        let input = signal(&dir, 2, 48000, 2.0);
        let mut enc = make(&reg, "libopus", CodecId::Opus, 48000, 2, 96_000, Rational::new(1, 1000), &[]);
        let packets = encode_all(enc.as_mut(), &input, 48000, 4800, true);
        let params = enc.params().clone();
        assert!(packets.iter().all(|p| p.time_base == Rational::new(1, 1000)));
        assert!(packets[1..packets.len() - 1].iter().all(|p| p.duration == 20), "20 ms packets in a 1/1000 time base");
        assert!(packets[0].pts.unwrap() < 0, "the first packet starts before zero by the encoder delay");
        let path = dir.path("s16.opus");
        std::fs::write(&path, ogg_opus_file(&params, &packets, input[0].len() as i64)).unwrap();
        let decoded = ffmpeg_decode_f32(&path, 2, &["-c:a", "libopus"]);
        // Millisecond time stamps cannot carry the 6.5 ms delay exactly: the stream end
        // is known to within a millisecond, the audio itself is not shifted.
        assert!(decoded[0].len().abs_diff(input[0].len()) <= 48, "{} vs {}", decoded[0].len(), input[0].len());
        assert!(snr_db(&input, &decoded, 0) > 14.0);
    }

    #[test]
    fn libopus_rejects_bad_configuration() {
        let reg = registry();
        let desc = reg.encoder_by_name("libopus").unwrap();
        let try_make = |rate: u32, ch: u16, opts: &[(&str, &str)]| {
            let mut cfg = EncoderConfig::new(
                CodecParameters::audio(CodecId::Opus, rate, ch, SampleFormat::F32),
                Rational::new(1, 48000),
            );
            for (k, v) in opts {
                cfg.options.set(*k, *v);
            }
            (desc.encoder.unwrap())(&cfg).map(|_| ())
        };
        assert!(try_make(48000, 2, &[]).is_ok());
        assert!(try_make(44100, 2, &[]).is_err(), "44.1 kHz is not an Opus rate");
        assert!(try_make(48000, 0, &[]).is_err());
        assert!(try_make(48000, 9, &[]).is_err());
        assert!(try_make(48000, 2, &[("application", "music")]).is_err());
        assert!(try_make(48000, 2, &[("frame_duration", "25")]).is_err());
        assert!(try_make(48000, 2, &[("vbr", "maybe")]).is_err());
        assert!(try_make(48000, 2, &[("compression_level", "11")]).is_err());
        assert_eq!(desc.sample_rates, &[48000, 24000, 16000, 12000, 8000]);
        assert!(desc.sample_fmts.contains(&SampleFormat::F32) && desc.sample_fmts.contains(&SampleFormat::S16));
    }
}

// ------------------------------------------------------------------------ MP3

#[cfg(any(feature = "mp3-encoder", feature = "lame"))]
mod mp3 {
    use super::*;

    struct Case {
        name: &'static str,
        ch: u16,
        rate: u32,
        bit_rate: u64,
        opts: &'static [(&'static str, &'static str)],
        s16: bool,
        min_snr: f64,
    }

    const CASES: &[Case] = &[
        Case { name: "44.1k stereo 128k", ch: 2, rate: 44100, bit_rate: 128_000, opts: &[], s16: false, min_snr: 15.0 },
        Case { name: "44.1k stereo default", ch: 2, rate: 44100, bit_rate: 0, opts: &[], s16: true, min_snr: 15.0 },
        Case { name: "48k mono 96k", ch: 1, rate: 48000, bit_rate: 96_000, opts: &[], s16: false, min_snr: 15.0 },
        Case {
            name: "48k stereo 320k plain stereo",
            ch: 2,
            rate: 48000,
            bit_rate: 320_000,
            opts: &[("joint_stereo", "0")],
            s16: false,
            min_snr: 20.0,
        },
        Case { name: "32k stereo 96k", ch: 2, rate: 32000, bit_rate: 96_000, opts: &[], s16: false, min_snr: 12.0 },
        Case {
            name: "22.05k stereo 64k (MPEG-2)",
            ch: 2,
            rate: 22050,
            bit_rate: 64_000,
            opts: &[],
            s16: false,
            min_snr: 12.0,
        },
        Case {
            name: "8k mono 16k (MPEG-2.5)",
            ch: 1,
            rate: 8000,
            bit_rate: 16_000,
            opts: &[],
            s16: false,
            min_snr: 6.0,
        },
        Case {
            name: "44.1k stereo VBR q2",
            ch: 2,
            rate: 44100,
            bit_rate: 0,
            opts: &[("q", "2")],
            s16: false,
            min_snr: 15.0,
        },
        Case {
            name: "44.1k mono VBR q7",
            ch: 1,
            rate: 44100,
            bit_rate: 0,
            opts: &[("q", "7")],
            s16: false,
            min_snr: 8.0,
        },
    ];

    fn run(reg: &Registry, encoder: &str) {
        let dir = TempDir::new("enc-mp3");
        for case in CASES {
            let what = format!("{encoder} {}", case.name);
            let input = signal(&dir, case.ch, case.rate, 3.0);
            let total = input[0].len() as i64;
            let mut enc = make(
                reg,
                encoder,
                CodecId::Mp3,
                case.rate,
                case.ch,
                case.bit_rate,
                Rational::new(1, case.rate as i64),
                case.opts,
            );
            let packets = encode_all(enc.as_mut(), &input, case.rate, 1500, case.s16);
            let params = enc.params().clone();
            let delay = params.initial_padding as i64;
            assert!((1000..1200).contains(&delay), "{what}: initial_padding {delay}");
            check_timeline(&what, &packets, delay, total);

            // Every packet is exactly one Layer III frame of the right kind.
            let spf = if case.rate >= 32000 { 1152 } else { 576 };
            assert_eq!(params.frame_size, spf as u32);
            let vbr = case.opts.iter().any(|(k, _)| *k == "q");
            let mut rates = std::collections::BTreeSet::new();
            for (i, p) in packets.iter().enumerate() {
                let (len, samples, rate, ch, layer, _, kbps) =
                    mpa_header(&p.data).unwrap_or_else(|| panic!("{what}: packet {i} has no frame header"));
                assert_eq!(
                    (len, samples, rate, ch, layer),
                    (p.data.len(), spf, case.rate, case.ch, 3),
                    "{what}: packet {i}"
                );
                assert!(i + 1 == packets.len() || p.duration == spf as i64, "{what}: duration of packet {i}");
                rates.insert(kbps);
            }
            if vbr {
                assert!(rates.len() > 1, "{what}: VBR should use several frame sizes, got {rates:?}");
            } else {
                let want = if case.bit_rate == 0 { 128_000 } else { case.bit_rate as u32 };
                assert_eq!(rates.into_iter().collect::<Vec<_>>(), vec![want], "{what}: CBR frames");
                assert_eq!(params.bit_rate, want as u64);
            }

            // ffmpeg decodes the bare frame stream without complaint. Without an Info
            // tag it does not trim, so the audio comes back `delay` samples late.
            let path = dir.path("out.mp3");
            let mut file = Vec::new();
            for p in &packets {
                file.extend_from_slice(&p.data);
            }
            std::fs::write(&path, &file).unwrap();
            let (ok, stderr) = ffmpeg_stderr(&["-i", &path.to_string_lossy(), "-f", "null", "-"]);
            let stderr: String = stderr.lines().filter(|l| !l.contains("Estimating duration from bitrate")).collect();
            assert!(ok && stderr.trim().is_empty(), "{what}: ffmpeg complained: {stderr}");
            let decoded = ffmpeg_decode_f32(&path, case.ch as usize, &[]);
            assert_eq!(decoded[0].len(), packets.len() * spf, "{what}: ffmpeg decodes every frame");
            assert!(decoded[0].len() as i64 >= total + delay, "{what}: stream covers input + delay");
            let (found, snr) = best_alignment(&input, &decoded, 2400);
            eprintln!("{what}: {} frames, delay {found}, SNR {snr:.1} dB", packets.len());
            assert_eq!(found as i64, delay, "{what}: initial_padding must be the real decoded delay");
            assert!(snr > case.min_snr, "{what}: SNR {snr:.1} dB");

            // Through the bridge's own decoder, with the delay removed by initial_padding
            #[cfg(feature = "symphonia")]
            {
                let mut dparams = CodecParameters::audio(CodecId::Mp3, case.rate, case.ch, SampleFormat::F32);
                dparams.initial_padding = params.initial_padding;
                let mut dec = reg.make_decoder(&dparams, &Options::new()).unwrap();
                let ours = decode_all(dec.as_mut(), &packets);
                assert_eq!(ours.errors, 0);
                assert_eq!(ours.first_pts, Some(0), "{what}");
                // ... and the padding of the last frame by its packet's discard_padding
                // (gapless, as ffmpeg plays a file with a LAME tag): exactly the input.
                assert_eq!(ours.planes[0].len() as i64, total, "{what}");
                let own = snr_db(&input, &ours.planes, 0);
                assert!(own > case.min_snr, "{what}: own decoder SNR {own:.1} dB");
            }
        }
    }

    #[cfg(feature = "mp3-encoder")]
    #[test]
    fn rusty_mp3_streams_decode_with_ffmpeg() {
        need_ffmpeg!();
        run(&registry(), "rusty_mp3");
    }

    #[cfg(feature = "lame")]
    #[test]
    fn libmp3lame_streams_decode_with_ffmpeg() {
        need_ffmpeg!();
        let reg = registry();
        assert_eq!(reg.encoder_by_name("libmp3lame").unwrap().name, "libmp3lame");
        run(&reg, "libmp3lame");
    }

    #[test]
    fn mp3_encoder_selection_and_errors() {
        let reg = registry();
        // `-c:a libmp3lame` and `-c:a mp3` always resolve to an MP3 encoder: LAME when
        // compiled in, the pure-Rust one otherwise.
        let expected = if cfg!(feature = "lame") { "libmp3lame" } else { "rusty_mp3" };
        for alias in ["libmp3lame", "mp3"] {
            let desc = reg.encoder_by_name(alias).unwrap_or_else(|| panic!("no encoder for {alias}"));
            assert_eq!(desc.id, CodecId::Mp3);
            assert_eq!(desc.name, expected, "{alias}");
            assert_eq!(desc.max_channels, 2);
            for rate in [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000] {
                assert!(desc.sample_rates.contains(&rate), "{rate}");
            }
        }
        let desc = reg.encoder_by_name(expected).unwrap();
        let try_make = |rate: u32, ch: u16, opts: &[(&str, &str)]| {
            let mut cfg = EncoderConfig::new(
                CodecParameters::audio(CodecId::Mp3, rate, ch, SampleFormat::F32),
                Rational::new(1, rate as i64),
            );
            for (k, v) in opts {
                cfg.options.set(*k, *v);
            }
            (desc.encoder.unwrap())(&cfg).map(|_| ())
        };
        assert!(try_make(44100, 2, &[]).is_ok());
        assert!(try_make(96000, 2, &[]).is_err());
        assert!(try_make(44100, 6, &[]).is_err());
        assert!(try_make(44100, 2, &[("q", "12")]).is_err());
        assert!(try_make(44100, 2, &[("q", "fast")]).is_err());
        assert!(try_make(44100, 2, &[("compression_level", "42")]).is_err());
    }
}

// --------------------------------------------------------------------- Vorbis

#[cfg(feature = "vorbis-encoder")]
mod vorbis {
    use super::*;

    #[test]
    fn libvorbis_streams_decode_with_ffmpeg() {
        need_ffmpeg!();
        let dir = TempDir::new("enc-vorbis");
        let reg = registry();
        for (name, ch, rate, bit_rate, opts, min_snr) in [
            ("44.1k stereo q5", 2u16, 44100u32, 0u64, &[("q", "5")][..], 14.0),
            ("48k stereo default", 2, 48000, 0, &[][..], 10.0),
            ("48k mono q8", 1, 48000, 0, &[("q", "8")][..], 14.0),
            ("44.1k stereo 160k", 2, 44100, 160_000, &[][..], 12.0),
            ("22.05k mono q4", 1, 22050, 0, &[("q", "4")][..], 10.0),
            ("48k stereo managed", 2, 48000, 128_000, &[("minrate", "96k"), ("maxrate", "192k")][..], 10.0),
        ] {
            let input = signal(&dir, ch, rate, 3.0);
            let total = input[0].len() as i64;
            let mut enc =
                make(&reg, "libvorbis", CodecId::Vorbis, rate, ch, bit_rate, Rational::new(1, rate as i64), opts);
            let packets = encode_all(enc.as_mut(), &input, rate, 3000, false);
            let params = enc.params().clone();
            assert_eq!(params.initial_padding, 0, "{name}: Vorbis has no priming to remove");
            assert_eq!(params.extradata[0], 2, "{name}: Xiph-laced extradata");
            // The first packet decodes to nothing and sits before the stream start.
            let first = packets[0].duration;
            assert!(
                first > 0 && packets[0].pts == Some(-first),
                "{name}: first packet pts {:?} duration {first}",
                packets[0].pts
            );
            check_timeline(name, &packets, first, total);

            let path = dir.path("out.ogg");
            std::fs::write(&path, ogg_vorbis_file(&params, &packets)).unwrap();
            let (ok, stderr) = ffmpeg_stderr(&["-i", &path.to_string_lossy(), "-f", "null", "-"]);
            assert!(ok && stderr.trim().is_empty(), "{name}: ffmpeg complained: {stderr}");
            let decoded = ffmpeg_decode_f32(&path, ch as usize, &[]);
            assert_eq!(decoded[0].len() as i64, total, "{name}: decoded length");
            let snr = snr_db(&input, &decoded, 0);
            let bytes: usize = packets.iter().map(|p| p.data.len()).sum();
            eprintln!("{name}: SNR {snr:.1} dB, {:.1} kb/s", bytes as f64 * 8.0 / 3000.0);
            assert!(snr > min_snr, "{name}: SNR {snr:.1} dB");
        }
    }

    #[test]
    fn libvorbis_rejects_bad_configuration() {
        let reg = registry();
        let desc = reg.encoder_by_name("libvorbis").unwrap();
        assert_eq!(desc.id, CodecId::Vorbis);
        let try_make = |rate: u32, ch: u16, opts: &[(&str, &str)]| {
            let mut cfg = EncoderConfig::new(
                CodecParameters::audio(CodecId::Vorbis, rate, ch, SampleFormat::F32),
                Rational::new(1, rate.max(1) as i64),
            );
            for (k, v) in opts {
                cfg.options.set(*k, *v);
            }
            (desc.encoder.unwrap())(&cfg).map(|_| ())
        };
        assert!(try_make(44100, 2, &[]).is_ok());
        assert!(try_make(0, 2, &[]).is_err());
        assert!(try_make(44100, 0, &[]).is_err());
        assert!(try_make(44100, 9, &[]).is_err());
        assert!(try_make(44100, 2, &[("q", "11")]).is_err());
        assert!(try_make(44100, 2, &[("q", "loud")]).is_err());
    }
}
