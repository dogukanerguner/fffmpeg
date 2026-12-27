//! Decoder interop tests: inputs are generated with the system ffmpeg, split with the
//! tiny test demuxers in `common`, decoded through the bridge and compared with
//! ffmpeg's own decode. Every test skips when ffmpeg / ffprobe are not installed.
#![cfg(feature = "symphonia")]

mod common;

use common::*;
use fffmpeg_core::{
    AudioData, CodecId, CodecParameters, Decoder, Error, Frame, Options, Packet, Registry, SampleFormat,
};

fn registry() -> Registry {
    let mut reg = Registry::new();
    fffmpeg_codecs_audio::register(&mut reg);
    reg
}

fn decoder(params: &CodecParameters) -> Box<dyn Decoder> {
    registry().make_decoder(params, &Options::new()).expect("create decoder")
}

fn decoder_named(name: &str, params: &CodecParameters) -> Box<dyn Decoder> {
    let reg = registry();
    let desc = reg.decoder_by_name(name).unwrap_or_else(|| panic!("decoder {name} is registered"));
    assert_eq!(desc.name, name);
    (desc.decoder.unwrap())(params, &Options::new()).expect("create decoder")
}

macro_rules! need_ffmpeg {
    () => {
        if !have_ffmpeg() {
            eprintln!("skipping: ffmpeg / ffprobe not found");
            return;
        }
    };
}

/// Assert `ours` reproduces `reference` (ffmpeg's decode) to better than `min_db`,
/// with `ours` at least as long and at most `slack` samples longer.
fn assert_matches(what: &str, reference: &[Vec<f32>], ours: &[Vec<f32>], min_db: f64, slack: usize) {
    assert_eq!(reference.len(), ours.len(), "{what}: channel count");
    let (r, o) = (reference[0].len(), ours[0].len());
    assert!(r > 1000, "{what}: reference too short ({r})");
    assert!(o >= r && o - r <= slack, "{what}: decoded {o} samples, ffmpeg {r} (allowed slack {slack})");
    let snr = snr_db(reference, ours, 0);
    eprintln!("{what}: {o} samples (ffmpeg {r}), SNR {snr:.1} dB");
    assert!(snr > min_db, "{what}: SNR {snr:.1} dB is below {min_db} dB");
}

// ------------------------------------------------------------------------ MP3

struct MpaCase {
    name: &'static str,
    channels: u16,
    rate: u32,
    args: &'static [&'static str],
    codec: CodecId,
}

fn mpa_packets(file: &[u8], padding: i64) -> (Vec<Packet>, u32, usize, usize) {
    let frames = mp3_split(file);
    assert!(frames.len() > 20, "expected many frames, got {}", frames.len());
    let rate = frames[0].sample_rate;
    let spf = frames[0].samples;
    let info = frames.iter().filter(|f| f.is_info).count();
    let mut packets = Vec::new();
    let mut pts = -padding;
    for f in frames.into_iter().filter(|f| !f.is_info) {
        packets.push(packet(f.data, Some(pts), spf as i64, rate));
        pts += spf as i64;
    }
    (packets, rate, spf, info)
}

#[test]
fn mp3_matches_ffmpeg() {
    need_ffmpeg!();
    let dir = TempDir::new("mp3");
    let cases = [
        MpaCase {
            name: "cbr_stereo_44k.mp3",
            channels: 2,
            rate: 44100,
            args: &["-c:a", "libmp3lame", "-b:a", "128k"],
            codec: CodecId::Mp3,
        },
        MpaCase {
            name: "vbr_mono_48k.mp3",
            channels: 1,
            rate: 48000,
            args: &["-c:a", "libmp3lame", "-q:a", "4"],
            codec: CodecId::Mp3,
        },
        MpaCase {
            name: "vbr_stereo_48k.mp3",
            channels: 2,
            rate: 48000,
            args: &["-c:a", "libmp3lame", "-q:a", "2"],
            codec: CodecId::Mp3,
        },
        MpaCase {
            name: "cbr_mono_44k.mp3",
            channels: 1,
            rate: 44100,
            args: &["-c:a", "libmp3lame", "-b:a", "64k"],
            codec: CodecId::Mp3,
        },
        MpaCase {
            name: "lsf_stereo_22k.mp3",
            channels: 2,
            rate: 22050,
            args: &["-c:a", "libmp3lame", "-b:a", "64k"],
            codec: CodecId::Mp3,
        },
        MpaCase {
            name: "mpeg25_mono_8k.mp3",
            channels: 1,
            rate: 8000,
            args: &["-c:a", "libmp3lame", "-b:a", "16k"],
            codec: CodecId::Mp3,
        },
    ];
    for case in &cases {
        let path = gen(&dir, case.name, case.channels, case.rate, 4.0, case.args);
        let file = std::fs::read(&path).unwrap();
        let reference = ffmpeg_decode_f32(&path, case.channels as usize, &[]);

        // LAME writes an Info frame announcing 576 samples of encoder delay; with the
        // decoder's own 529 samples ffmpeg skips 1105. The demuxer passes that on.
        let (packets, rate, spf, info) = mpa_packets(&file, 1105);
        assert_eq!(rate, case.rate);
        assert_eq!(info, 1, "{}: one Xing/Info frame", case.name);
        let mut params = CodecParameters::audio(case.codec, case.rate, case.channels, SampleFormat::F32);
        params.initial_padding = 1105;
        let mut dec = decoder(&params);
        let out = decode_all(dec.as_mut(), &packets);
        assert_eq!(out.errors, 0);
        assert_eq!(out.format, Some(SampleFormat::F32));
        assert_eq!(out.sample_rate, case.rate);
        assert_eq!(out.first_pts, Some(0), "{}: pts after priming removal", case.name);
        assert_eq!(out.planes[0].len(), packets.len() * spf - 1105);
        // ffmpeg also trims the end padding recorded in the LAME tag; we do not.
        assert_matches(case.name, &reference, &out.planes, 80.0, 3 * 1152);

        // Without initial_padding nothing is trimmed: the same audio, 1105 samples later.
        params.initial_padding = 0;
        let mut dec = decoder(&params);
        let raw = decode_all(dec.as_mut(), &packets);
        assert_eq!(raw.planes[0].len(), packets.len() * spf);
        assert_eq!(raw.first_pts, Some(-1105));
        let snr = snr_db(&reference, &raw.planes, 1105);
        assert!(snr > 80.0, "{}: untrimmed SNR {snr:.1}", case.name);

        // pts are contiguous in samples.
        let mut expect = -1105i64;
        for (pts, n) in &raw.pts_list {
            assert_eq!(*pts, Some(expect));
            expect += *n as i64;
        }
    }
}

/// Chunk-parallel decoding (the default) must not change a single sample or timestamp
/// compared with one sequential decoder (`threads=1`), whatever the reach of the bit
/// reservoir.
#[test]
fn mpa_parallel_decode_is_bit_identical_to_sequential() {
    need_ffmpeg!();
    let dir = TempDir::new("mpa_par");
    let cases: [(&str, u16, u32, &[&str], CodecId); 7] = [
        ("par_cbr_192k.mp3", 2, 44100, &["-c:a", "libmp3lame", "-b:a", "192k"], CodecId::Mp3),
        ("par_cbr_32k_mono.mp3", 1, 48000, &["-c:a", "libmp3lame", "-b:a", "32k"], CodecId::Mp3),
        ("par_vbr_joint.mp3", 2, 44100, &["-c:a", "libmp3lame", "-q:a", "6", "-joint_stereo", "1"], CodecId::Mp3),
        ("par_lsf_16k.mp3", 1, 22050, &["-c:a", "libmp3lame", "-b:a", "16k"], CodecId::Mp3),
        ("par_lsf_8k.mp3", 1, 16000, &["-c:a", "libmp3lame", "-b:a", "8k"], CodecId::Mp3),
        ("par_mpeg25_8k.mp3", 1, 8000, &["-c:a", "libmp3lame", "-b:a", "8k"], CodecId::Mp3),
        ("par_layer2.mp2", 2, 48000, &["-c:a", "mp2", "-b:a", "128k"], CodecId::Mp2),
    ];
    for (name, channels, rate, args, codec) in cases {
        let path = gen(&dir, name, channels, rate, 20.0, args);
        let (packets, ..) = mpa_packets(&std::fs::read(&path).unwrap(), 1105);
        let mut params = CodecParameters::audio(codec, rate, channels, SampleFormat::F32);
        params.initial_padding = 1105;
        let reg = registry();
        let mut one = Options::new();
        one.set("threads", "1");
        let mut sequential = reg.make_decoder(&params, &one).unwrap();
        let expected = decode_all(sequential.as_mut(), &packets);
        assert_eq!(expected.errors, 0, "{name}");
        for threads in ["0", "2", "7"] {
            let mut opts = Options::new();
            opts.set("threads", threads);
            let mut parallel = reg.make_decoder(&params, &opts).unwrap();
            let got = decode_all(parallel.as_mut(), &packets);
            assert_eq!(got.errors, 0, "{name}");
            assert_eq!(got.pts_list, expected.pts_list, "{name}: timestamps with threads={threads}");
            assert!(got.data == expected.data, "{name}: samples differ with threads={threads}");
        }
    }
}

#[test]
fn mp2_matches_ffmpeg_and_layer_is_taken_from_the_stream() {
    need_ffmpeg!();
    let dir = TempDir::new("mp2");
    for (name, ch, rate, br) in
        [("st48.mp2", 2u16, 48000u32, "192k"), ("mono32.mp2", 1, 32000, "96k"), ("lsf24.mp2", 2, 24000, "64k")]
    {
        let path = gen(&dir, name, ch, rate, 3.0, &["-c:a", "mp2", "-b:a", br]);
        let file = std::fs::read(&path).unwrap();
        let reference = ffmpeg_decode_f32(&path, ch as usize, &[]);
        let (packets, _, spf, info) = mpa_packets(&file, 0);
        assert_eq!((spf, info), (1152, 0));
        // Registered both as mp2 and - because the layer comes from the bitstream -
        // usable through the mp3 entry (streams whose container cannot tell).
        for id in [CodecId::Mp2, CodecId::Mp3] {
            let params = CodecParameters::audio(id, rate, ch, SampleFormat::F32);
            let mut dec = decoder(&params);
            let out = decode_all(dec.as_mut(), &packets);
            assert_eq!(out.errors, 0);
            let (delay, snr) = best_alignment(&reference, &out.planes, 1200);
            eprintln!(
                "{name} as {id}: delay {delay}, SNR {snr:.1} dB, {} vs {} samples",
                out.planes[0].len(),
                reference[0].len()
            );
            assert!(snr > 80.0, "{name}: SNR {snr:.1} dB");
            assert_eq!(delay, 0, "{name}: layer II has no decoder-side trimming in ffmpeg either");
        }
    }
}

#[test]
fn mp3_packets_with_several_frames_and_junk() {
    need_ffmpeg!();
    let dir = TempDir::new("mp3multi");
    let path = gen(&dir, "a.mp3", 2, 44100, 2.0, &["-c:a", "libmp3lame", "-b:a", "96k"]);
    let file = std::fs::read(&path).unwrap();
    let (single, rate, _, _) = mpa_packets(&file, 0);
    let params = CodecParameters::audio(CodecId::Mp3, rate, 2, SampleFormat::F32);
    let mut dec = decoder(&params);
    let reference = decode_all(dec.as_mut(), &single);

    // Three frames per packet, the last packet followed by an ID3v1-like tag.
    let mut multi = Vec::new();
    for chunk in single.chunks(3) {
        let mut data = Vec::new();
        for p in chunk {
            data.extend_from_slice(&p.data);
        }
        multi.push(packet(data, chunk[0].pts, 0, rate));
    }
    multi.last_mut().unwrap().data.extend_from_slice(b"TAG and some trailing junk..........");
    // Only the first packet carries a pts.
    for p in multi.iter_mut().skip(1) {
        p.pts = None;
    }
    let mut dec = decoder(&params);
    let out = decode_all(dec.as_mut(), &multi);
    assert_eq!(out.errors, 0);
    assert_eq!(out.planes, reference.planes);
    assert_eq!(out.pts_list, reference.pts_list, "timeline continues across pts-less packets");
}

// ------------------------------------------------------------------------ AAC

#[test]
fn aac_adts_and_raw_match_ffmpeg() {
    need_ffmpeg!();
    let dir = TempDir::new("aac");
    for (name, ch, rate, br) in
        [("st44.aac", 2u16, 44100u32, "128k"), ("mono48.aac", 1, 48000, "64k"), ("st22.aac", 2, 22050, "48k")]
    {
        // PNS substitutes decoder-generated noise, which no two decoders agree on.
        let path = gen(&dir, name, ch, rate, 4.0, &["-c:a", "aac", "-aac_pns", "0", "-b:a", br, "-f", "adts"]);
        let file = std::fs::read(&path).unwrap();
        let reference = ffmpeg_decode_f32(&path, ch as usize, &[]);
        let frames = adts_split(&file);
        assert!(frames.len() > 50);
        assert_eq!(frames[0].sample_rate, rate);

        // (a) ADTS framed payload, no extradata.
        let adts: Vec<Packet> =
            frames.iter().enumerate().map(|(i, f)| packet(f.full.clone(), Some(i as i64 * 1024), 1024, rate)).collect();
        let params = CodecParameters::audio(CodecId::Aac, 0, 0, SampleFormat::F32);
        let mut dec = decoder(&params);
        let a = decode_all(dec.as_mut(), &adts);
        assert_eq!(a.errors, 0);
        assert_eq!(a.format, Some(SampleFormat::F32));
        assert_eq!(a.sample_rate, rate);
        assert_eq!(a.planes.len(), ch as usize);
        assert_eq!(a.planes[0].len(), frames.len() * 1024);
        assert_eq!(a.first_pts, Some(0));

        // (b) raw frames with an AudioSpecificConfig.
        let raw: Vec<Packet> = frames
            .iter()
            .enumerate()
            .map(|(i, f)| packet(f.full[f.header_len..].to_vec(), Some(i as i64 * 1024), 1024, rate))
            .collect();
        let mut params = CodecParameters::audio(CodecId::Aac, rate, ch, SampleFormat::F32);
        params.extradata = fffmpeg_core::h26x::aac_make_asc(frames[0].object_type, rate, frames[0].channel_config);
        let mut dec = decoder(&params);
        let b = decode_all(dec.as_mut(), &raw);
        assert_eq!(b.errors, 0);
        assert_eq!(a.planes, b.planes, "{name}: ADTS and raw paths decode identically");

        // ffmpeg's ADTS decode is untrimmed too, so the two line up sample for sample.
        let (delay, snr) = best_alignment(&reference, &a.planes, 2048);
        eprintln!("{name}: delay {delay}, SNR {snr:.1} dB, {} vs {} samples", a.planes[0].len(), reference[0].len());
        assert_eq!(delay, 0, "{name}");
        assert!(snr > 80.0, "{name}: SNR {snr:.1} dB");
        assert_eq!(a.planes[0].len(), reference[0].len(), "{name}");

        // (c) two ADTS frames in one packet (as in MPEG-TS PES packets).
        let mut joined = Vec::new();
        for pair in frames.chunks(2) {
            let mut data = pair[0].full.clone();
            if let Some(second) = pair.get(1) {
                data.extend_from_slice(&second.full);
            }
            joined.push(packet(data, None, 0, rate));
        }
        let mut dec = decoder(&CodecParameters::audio(CodecId::Aac, 0, 0, SampleFormat::F32));
        let c = decode_all(dec.as_mut(), &joined);
        assert_eq!(c.planes, a.planes);
        assert_eq!(c.first_pts, Some(0));
    }
}

#[test]
fn aac_from_mp4_with_priming() {
    need_ffmpeg!();
    let dir = TempDir::new("m4a");
    let (ch, rate) = (2u16, 44100u32);
    let path = gen(&dir, "a.m4a", ch, rate, 3.0, &["-c:a", "aac", "-aac_pns", "0", "-b:a", "96k"]);
    let reference = ffmpeg_decode_f32(&path, ch as usize, &[]);
    // ffprobe reports the first packet at pts -1024: the MP4 edit list hides the priming.
    let packets: Vec<Packet> =
        ffprobe_packets(&path).into_iter().map(|(d, pts, dur)| packet(d, Some(pts), dur, rate)).collect();
    assert_eq!(packets[0].pts, Some(-1024));
    let mut params = CodecParameters::audio(CodecId::Aac, rate, ch, SampleFormat::F32);
    params.extradata = fffmpeg_core::h26x::aac_make_asc(2, rate, ch as u8);
    params.initial_padding = 1024;
    let mut dec = decoder(&params);
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out.errors, 0);
    assert_eq!(out.first_pts, Some(0));
    assert_matches("aac in mp4", &reference, &out.planes, 80.0, 2048);
}

/// HE-AAC (SBR, implicitly signalled in ADTS): the bridge decodes the AAC-LC core at
/// half the output rate; ffmpeg's full decode, resampled to that rate, is the same
/// audio up to the SBR filterbank delay.
#[test]
fn he_aac_decodes_its_lc_core() {
    need_ffmpeg!();
    let dir = TempDir::new("heaac");
    let path = dir.path("he.aac");
    let sig = test_signal(2, 44100, 3.0);
    let (ok, _) = ffmpeg_stderr(&[
        "-f",
        "lavfi",
        "-i",
        &sig,
        "-c:a",
        "aac_at",
        "-profile:a",
        "4",
        "-b:a",
        "48k",
        "-f",
        "adts",
        &path.to_string_lossy(),
    ]);
    if !ok {
        eprintln!("skipping: this ffmpeg has no HE-AAC encoder (aac_at)");
        return;
    }
    let frames = adts_split(&std::fs::read(&path).unwrap());
    assert!(frames.len() > 30);
    assert_eq!(frames[0].sample_rate, 22050, "ADTS announces the core rate");
    let packets: Vec<Packet> = frames.iter().map(|f| packet(f.full.clone(), None, 0, 22050)).collect();
    let mut dec = decoder(&CodecParameters::audio(CodecId::Aac, 44100, 2, SampleFormat::F32));
    let out = decode_all(dec.as_mut(), &packets);
    assert_eq!(out.errors, 0);
    assert_eq!(out.sample_rate, 22050);
    assert_eq!(out.planes[0].len(), frames.len() * 1024);
    let reference = ffmpeg_decode_f32(&path, 2, &["-c:a", "aac"]);
    let ref_path = dir.path("ref.f32");
    write_f32le(&ref_path, &reference);
    let down_path = dir.path("down.f32");
    ffmpeg(&[
        "-f",
        "f32le",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-i",
        &ref_path.to_string_lossy(),
        "-ar",
        "22050",
        "-f",
        "f32le",
        &down_path.to_string_lossy(),
    ]);
    let flat: Vec<f32> = std::fs::read(&down_path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let down = fffmpeg_core::sample::deinterleave(&flat, 2);
    let (a, snr_a) = best_alignment(&down, &out.planes, 3000);
    let (b, snr_b) = best_alignment(&out.planes, &down, 3000);
    eprintln!("HE-AAC core: {snr_a:.1} dB at +{a}, {snr_b:.1} dB at -{b}");
    assert!(snr_a.max(snr_b) > 15.0, "HE-AAC core does not resemble the full decode");
}

// --------------------------------------------------------------------- Vorbis

/// A different chirp + tone in every channel, so that swapped channels cannot match.
#[allow(dead_code)]
fn distinct_channels(channels: usize, rate: u32, seconds: f32) -> Vec<Vec<f32>> {
    let n = (rate as f32 * seconds) as usize;
    (0..channels)
        .map(|c| {
            (0..n)
                .map(|i| {
                    let t = i as f32 / rate as f32;
                    let chirp = (std::f32::consts::TAU * (180.0 * (c + 1) as f32 + 35.0 * t) * t).sin();
                    let tone = (std::f32::consts::TAU * 2500.0 * (1.0 + 0.13 * c as f32) * t).sin();
                    0.3 * chirp + 0.05 * tone
                })
                .collect()
        })
        .collect()
}

fn vorbis_stream(file: &[u8]) -> (Vec<u8>, Vec<OggPacket>) {
    let mut packets = ogg_read_packets(file);
    assert!(packets.len() > 5);
    let audio = packets.split_off(3);
    let extradata = xiph_lace(&[&packets[0].data, &packets[1].data, &packets[2].data]);
    (extradata, audio)
}

/// Decode an Ogg Vorbis stream the way a demuxer would drive the decoder: pts on
/// the first packet only, and the last packet's duration cut to the final granule.
fn decode_vorbis(extradata: Vec<u8>, audio: &[OggPacket], rate: u32, ch: u16) -> (Decoded, Decoded) {
    let mut params = CodecParameters::audio(CodecId::Vorbis, rate, ch, SampleFormat::F32);
    params.extradata = extradata;
    let mut packets: Vec<Packet> = audio.iter().map(|p| packet(p.data.clone(), None, 0, rate)).collect();
    packets[0].pts = Some(0);
    let mut dec = decoder(&params);
    let untrimmed = decode_all(dec.as_mut(), &packets);
    assert_eq!(untrimmed.errors, 0);

    let final_granule = audio.last().unwrap().granule.expect("last packet ends its page") as usize;
    let total = untrimmed.planes[0].len();
    assert!(total >= final_granule);
    let last_len = untrimmed.pts_list.last().unwrap().1;
    packets.last_mut().unwrap().duration = (last_len - (total - final_granule)) as i64;
    let mut dec = decoder(&params);
    let trimmed = decode_all(dec.as_mut(), &packets);
    (untrimmed, trimmed)
}

#[test]
fn vorbis_from_ffmpeg_encoder() {
    need_ffmpeg!();
    let dir = TempDir::new("vorbis");
    for (name, rate, q) in [("a44.ogg", 44100u32, "4"), ("a48.ogg", 48000, "7"), ("a22.ogg", 22050, "2")] {
        // ffmpeg's built-in (experimental) Vorbis encoder is stereo only.
        let path = gen(&dir, name, 2, rate, 4.0, &["-c:a", "vorbis", "-strict", "-2", "-q:a", q]);
        let file = std::fs::read(&path).unwrap();
        let reference = ffmpeg_decode_f32(&path, 2, &[]);
        let (extradata, audio) = vorbis_stream(&file);
        let (untrimmed, trimmed) = decode_vorbis(extradata, &audio, rate, 2);
        assert_eq!(untrimmed.format, Some(SampleFormat::F32));
        assert_eq!(untrimmed.first_pts, Some(0));
        // With the demuxer's end trim the length is exact.
        assert_eq!(trimmed.planes[0].len(), reference[0].len(), "{name}: end trimming");
        assert!(untrimmed.planes[0].len() - reference[0].len() <= 8192);
        // Only the first channel is compared here: for the streams of this particular
        // encoder libavcodec's own decoder disagrees on the second (coupled) channel
        // with both independent Rust decoders (which agree with each other to 130 dB).
        // Streams from the reference encoder family are compared on every channel in
        // `vorbis_matches_ffmpeg_for_every_channel_count`.
        let snr = snr_db(&reference[..1], &trimmed.planes[..1], 0);
        eprintln!("{name}: channel 0 SNR {snr:.1} dB");
        assert!(snr > 80.0, "{name}: SNR {snr:.1} dB");
    }
}

/// Streams from the aoTuV-derived encoder of this crate, 1 to 8 channels with a
/// different signal in every channel: the decode must match ffmpeg's channel for
/// channel (which also pins the Vorbis -> WAVE channel reordering).
#[cfg(feature = "vorbis-encoder")]
#[test]
fn vorbis_matches_ffmpeg_for_every_channel_count() {
    need_ffmpeg!();
    let dir = TempDir::new("vorbis-ch");
    let reg = registry();
    for ch in 1..=8u16 {
        let rate = if ch == 2 { 44100 } else { 48000 };
        let input = distinct_channels(ch as usize, rate, 3.0);
        let mut cfg = fffmpeg_core::EncoderConfig::new(
            CodecParameters::audio(CodecId::Vorbis, rate, ch, SampleFormat::F32),
            fffmpeg_core::Rational::new(1, rate as i64),
        );
        cfg.options.set("q", "5");
        let mut enc = (reg.encoder_by_name("libvorbis").unwrap().encoder.unwrap())(&cfg).unwrap();
        let packets = encode_all(enc.as_mut(), &input, rate, 4096, false);
        let path = dir.path(&format!("v{ch}.ogg"));
        std::fs::write(&path, ogg_vorbis_file(enc.params(), &packets)).unwrap();
        let reference = ffmpeg_decode_f32(&path, ch as usize, &[]);

        let file = std::fs::read(&path).unwrap();
        let (extradata, audio) = vorbis_stream(&file);
        let (untrimmed, trimmed) = decode_vorbis(extradata, &audio, rate, ch);
        assert_eq!(untrimmed.planes.len(), ch as usize);
        assert_eq!(trimmed.planes[0].len(), reference[0].len(), "{ch} channels: length");
        assert_eq!(trimmed.planes[0].len(), input[0].len(), "{ch} channels: length equals the encoder input");
        let snr = snr_db(&reference, &trimmed.planes, 0);
        eprintln!("vorbis {ch} channels: SNR {snr:.1} dB against ffmpeg");
        assert!(snr > 80.0, "{ch} channels: SNR {snr:.1} dB");
        // And the decode resembles what went into the encoder, channel by channel.
        for c in 0..ch as usize {
            let q = snr_db(&input[c..c + 1], &trimmed.planes[c..c + 1], 0);
            // (The LFE channel of 5.1 and up is low-passed by the encoder.)
            let lfe = ch >= 6 && c == 3;
            assert!(q > 10.0 || lfe, "{ch} channels: channel {c} is {q:.1} dB from the input");
        }
    }
}

#[test]
fn vorbis_accepts_length_prefixed_extradata() {
    need_ffmpeg!();
    let dir = TempDir::new("vorbis-extradata");
    let path = gen(&dir, "a.ogg", 2, 44100, 1.0, &["-c:a", "vorbis", "-strict", "-2"]);
    let file = std::fs::read(&path).unwrap();
    let headers = ogg_read_packets(&file);
    let mut prefixed = Vec::new();
    for h in &headers[..3] {
        prefixed.extend_from_slice(&(h.data.len() as u16).to_be_bytes());
        prefixed.extend_from_slice(&h.data);
    }
    let mut params = CodecParameters::audio(CodecId::Vorbis, 44100, 2, SampleFormat::F32);
    params.extradata = prefixed;
    let mut dec = decoder(&params);
    let packets: Vec<Packet> = headers[3..].iter().map(|p| packet(p.data.clone(), None, 0, 44100)).collect();
    let out = decode_all(dec.as_mut(), &packets);
    assert!(out.planes[0].len() > 40_000);
}

// ----------------------------------------------------------------------- ALAC

fn alac_cookie(file: &[u8]) -> Vec<u8> {
    let at = find_bytes(file, &[0, 0, 0, 0x24, b'a', b'l', b'a', b'c']).expect("alac cookie atom");
    file[at..at + 36].to_vec()
}

#[test]
fn alac_is_bit_exact() {
    need_ffmpeg!();
    let dir = TempDir::new("alac");
    for (name, ch, rate, fmt, bits) in [
        ("a16.m4a", 2u16, 44100u32, "s16p", 16u32),
        ("a24.m4a", 2, 48000, "s32p", 24),
        ("m16.m4a", 1, 22050, "s16p", 16),
    ] {
        let path = gen(&dir, name, ch, rate, 2.0, &["-c:a", "alac", "-sample_fmt", fmt]);
        let file = std::fs::read(&path).unwrap();
        let mut params = CodecParameters::audio(CodecId::Alac, rate, ch, SampleFormat::S16);
        params.extradata = alac_cookie(&file);
        params.bits_per_sample = bits;
        let packets: Vec<Packet> =
            ffprobe_packets(&path).into_iter().map(|(d, pts, dur)| packet(d, Some(pts), dur, rate)).collect();
        let mut dec = decoder(&params);
        let out = decode_all(dec.as_mut(), &packets);
        assert_eq!(out.errors, 0);
        assert_eq!(out.first_pts, Some(0));

        // Reference as raw integers.
        let pcm_fmt = if bits == 16 { "s16le" } else { "s32le" };
        let raw_path = dir.path("ref.raw");
        ffmpeg(&[
            "-i",
            &path.to_string_lossy(),
            "-f",
            pcm_fmt,
            "-c:a",
            &format!("pcm_{pcm_fmt}"),
            &raw_path.to_string_lossy(),
        ]);
        let raw = std::fs::read(&raw_path).unwrap();
        match out.data.expect("decoded audio") {
            AudioData::S16(planes) => {
                assert_eq!(bits, 16);
                let flat: Vec<i16> = raw.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
                assert_eq!(planes, fffmpeg_core::sample::deinterleave(&flat, ch as usize), "{name}");
            }
            AudioData::S32(planes) => {
                assert_eq!(bits, 24);
                let flat: Vec<i32> =
                    raw.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                assert_eq!(planes, fffmpeg_core::sample::deinterleave(&flat, ch as usize), "{name}");
                assert!(planes[0].iter().all(|s| s & 0xff == 0), "24-bit audio is left-justified");
            }
            other => panic!("{name}: unexpected sample format {:?}", other.format()),
        }
    }
}

// ------------------------------------------------------------------ fallbacks

/// `nBlockAlign` of a canonical WAVE file (fmt chunk first).
fn wav_block_align(path: &std::path::Path) -> u32 {
    let file = std::fs::read(path).unwrap();
    assert_eq!(&file[12..16], b"fmt ");
    u16::from_le_bytes([file[32], file[33]]) as u32
}

#[test]
fn flac_fallback_is_bit_exact() {
    need_ffmpeg!();
    let dir = TempDir::new("flac");
    for (name, ch, rate, fmt, bits) in [("a16.flac", 2u16, 44100u32, "s16", 16u32), ("a24.flac", 1, 48000, "s32", 24)] {
        let path = gen(&dir, name, ch, rate, 2.0, &["-c:a", "flac", "-sample_fmt", fmt]);
        let file = std::fs::read(&path).unwrap();
        assert_eq!(&file[..4], b"fLaC");
        let mut params = CodecParameters::audio(CodecId::Flac, rate, ch, SampleFormat::S16);
        params.extradata = file[8..42].to_vec();
        let packets: Vec<Packet> =
            ffprobe_packets(&path).into_iter().map(|(d, pts, dur)| packet(d, Some(pts), dur, rate)).collect();
        let mut dec = decoder_named("flac_symphonia", &params);
        let out = decode_all(dec.as_mut(), &packets);
        assert_eq!(out.errors, 0);

        let pcm_fmt = if bits == 16 { "s16le" } else { "s32le" };
        let raw_path = dir.path("ref.raw");
        ffmpeg(&[
            "-i",
            &path.to_string_lossy(),
            "-f",
            pcm_fmt,
            "-c:a",
            &format!("pcm_{pcm_fmt}"),
            &raw_path.to_string_lossy(),
        ]);
        let raw = std::fs::read(&raw_path).unwrap();
        match out.data.expect("decoded audio") {
            AudioData::S16(planes) => {
                let flat: Vec<i16> = raw.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
                assert_eq!(planes, fffmpeg_core::sample::deinterleave(&flat, ch as usize), "{name}");
            }
            AudioData::S32(planes) => {
                let flat: Vec<i32> =
                    raw.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                assert_eq!(planes, fffmpeg_core::sample::deinterleave(&flat, ch as usize), "{name}");
            }
            other => panic!("{name}: unexpected sample format {:?}", other.format()),
        }
        // The full-header form of the extradata works too.
        params.extradata = file[..42].to_vec();
        let mut dec = decoder_named("flac_symphonia", &params);
        assert_eq!(decode_all(dec.as_mut(), &packets[..3]).errors, 0);
    }
}

#[test]
fn adpcm_fallbacks_match_ffmpeg() {
    need_ffmpeg!();
    let dir = TempDir::new("adpcm");
    for (codec, id, name) in [
        ("adpcm_ms", CodecId::AdpcmMs, "adpcm_ms_symphonia"),
        ("adpcm_ima_wav", CodecId::AdpcmImaWav, "adpcm_ima_wav_symphonia"),
    ] {
        for ch in [1u16, 2] {
            let rate = 22050;
            let path = gen(&dir, &format!("{codec}_{ch}.wav"), ch, rate, 2.0, &["-c:a", codec]);
            let chunks = ffprobe_packets(&path);
            let mut params = CodecParameters::audio(id, rate, ch, SampleFormat::S16);
            params.block_align = wav_block_align(&path);
            let packets: Vec<Packet> =
                chunks.into_iter().map(|(d, pts, dur)| packet(d, Some(pts), dur, rate)).collect();
            let mut dec = decoder_named(name, &params);
            let out = decode_all(dec.as_mut(), &packets);
            assert_eq!(out.errors, 0);
            assert_eq!(out.format, Some(SampleFormat::S16));
            let reference = ffmpeg_decode_f32(&path, ch as usize, &[]);
            // The final block may be short in the file; compare what both decoded.
            let n = reference[0].len().min(out.planes[0].len());
            assert!(n > rate as usize, "{codec} {ch}ch: only {n} samples");
            assert!(reference[0].len().abs_diff(out.planes[0].len()) <= 2048);
            let snr = snr_db(&reference, &out.planes, 0);
            eprintln!("{codec} {ch}ch: SNR {snr:.1} dB over {n} samples");
            // MS ADPCM is bit exact. Symphonia's IMA predictor accumulates the step in
            // shifted parts where libavcodec multiplies, so the two drift apart by a
            // few LSB (bounded: each block restarts from a stored sample).
            let floor = if id == CodecId::AdpcmMs { 120.0 } else { 45.0 };
            assert!(snr > floor, "{codec} {ch}ch: SNR {snr:.1} dB");
        }
    }
}

#[test]
fn pcm_fallbacks_match_ffmpeg() {
    need_ffmpeg!();
    let dir = TempDir::new("pcm");
    for (fmt, id, name) in [
        ("s16le", CodecId::PcmS16le, "pcm_s16le_symphonia"),
        ("s24be", CodecId::PcmS24be, "pcm_s24be_symphonia"),
        ("f32le", CodecId::PcmF32le, "pcm_f32le_symphonia"),
        ("u8", CodecId::PcmU8, "pcm_u8_symphonia"),
        ("mulaw", CodecId::PcmMulaw, "pcm_mulaw_symphonia"),
        ("alaw", CodecId::PcmAlaw, "pcm_alaw_symphonia"),
    ] {
        let path = gen(&dir, &format!("a.{fmt}.raw"), 2, 16000, 1.0, &["-f", fmt, "-c:a", &format!("pcm_{fmt}")]);
        let bytes = std::fs::read(&path).unwrap();
        let reference = {
            let out = dir.path("ref.f32");
            ffmpeg(&[
                "-f",
                fmt,
                "-ar",
                "16000",
                "-ac",
                "2",
                "-i",
                &path.to_string_lossy(),
                "-f",
                "f32le",
                &out.to_string_lossy(),
            ]);
            let b = std::fs::read(&out).unwrap();
            let flat: Vec<f32> = b.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            fffmpeg_core::sample::deinterleave(&flat, 2)
        };
        let params = CodecParameters::audio(id, 16000, 2, SampleFormat::S16);
        let mut dec = decoder_named(name, &params);
        let packets: Vec<Packet> = bytes.chunks(4096).map(|c| packet(c.to_vec(), None, 0, 16000)).collect();
        let out = decode_all(dec.as_mut(), &packets);
        assert_eq!(out.planes[0].len(), reference[0].len(), "{fmt}");
        let snr = snr_db(&reference, &out.planes, 0);
        assert!(snr > 90.0, "{fmt}: SNR {snr:.1} dB");
    }
}

// ----------------------------------------------------------------------- Opus

#[cfg(feature = "opus")]
mod opus {
    use super::*;

    struct OpusCase {
        name: &'static str,
        channels: u16,
        in_rate: u32,
        args: &'static [&'static str],
    }

    #[test]
    fn opus_matches_libopus() {
        need_ffmpeg!();
        let dir = TempDir::new("opus");
        let cases = [
            OpusCase {
                name: "celt_stereo.opus",
                channels: 2,
                in_rate: 48000,
                args: &["-c:a", "libopus", "-b:a", "96k"],
            },
            OpusCase {
                name: "silk_mono.opus",
                channels: 1,
                in_rate: 16000,
                args: &["-c:a", "libopus", "-b:a", "20k", "-application", "voip"],
            },
            OpusCase {
                name: "hybrid_mono.opus",
                channels: 1,
                in_rate: 48000,
                args: &["-c:a", "libopus", "-b:a", "28k", "-application", "voip"],
            },
            OpusCase {
                name: "frames_60ms.opus",
                channels: 2,
                in_rate: 48000,
                args: &["-c:a", "libopus", "-b:a", "64k", "-frame_duration", "60"],
            },
            OpusCase {
                name: "frames_2_5ms.opus",
                channels: 2,
                in_rate: 48000,
                args: &["-c:a", "libopus", "-b:a", "64k", "-frame_duration", "2.5"],
            },
            OpusCase {
                name: "silk_stereo_24k.opus",
                channels: 2,
                in_rate: 24000,
                args: &["-c:a", "libopus", "-b:a", "24k", "-application", "voip"],
            },
            OpusCase {
                name: "surround51.opus",
                channels: 6,
                in_rate: 48000,
                args: &["-c:a", "libopus", "-b:a", "256k", "-mapping_family", "1"],
            },
        ];
        for case in &cases {
            let path = if case.channels == 6 {
                // Six distinct tones so that a channel permutation cannot go unnoticed.
                let p = dir.path(case.name);
                let sig = "aevalsrc='0.3*sin(2*PI*220*t)|0.3*sin(2*PI*330*t)|0.3*sin(2*PI*440*t)|0.3*sin(2*PI*55*t)|0.3*sin(2*PI*660*t)|0.3*sin(2*PI*880*t)':s=48000:d=3:c=5.1";
                let mut args = vec!["-f", "lavfi", "-i", sig];
                args.extend_from_slice(case.args);
                let ps = p.to_string_lossy().into_owned();
                args.push(&ps);
                ffmpeg(&args);
                p
            } else {
                gen(&dir, case.name, case.channels, case.in_rate, 4.0, case.args)
            };
            let file = std::fs::read(&path).unwrap();
            let ch = case.channels as usize;
            let reference = ffmpeg_decode_f32(&path, ch, &["-c:a", "libopus"]);

            let ogg = ogg_read_packets(&file);
            let head = &ogg[0].data;
            assert_eq!(&head[..8], b"OpusHead");
            let pre_skip = u16::from_le_bytes([head[10], head[11]]) as i64;
            let audio = &ogg[2..];
            let mut params = CodecParameters::audio(CodecId::Opus, 48000, case.channels, SampleFormat::F32);
            params.extradata = head.clone();
            params.initial_padding = pre_skip as u32;

            // First pass without durations to learn the packet sizes in samples.
            let mut packets: Vec<Packet> = audio.iter().map(|p| packet(p.data.clone(), None, 0, 48000)).collect();
            packets[0].pts = Some(-pre_skip);
            let mut dec = decoder(&params);
            let untrimmed = decode_all(dec.as_mut(), &packets);
            assert_eq!(untrimmed.errors, 0, "{}", case.name);
            assert_eq!(untrimmed.format, Some(SampleFormat::F32));
            assert_eq!(untrimmed.sample_rate, 48000);
            assert_eq!(untrimmed.first_pts, Some(0), "{}: pre-skip moves the first pts to 0", case.name);
            assert_matches(case.name, &reference, &untrimmed.planes, 80.0, 5760);

            // Second pass: the demuxer shortens the last packet to the final granule.
            let final_granule = audio.last().unwrap().granule.unwrap();
            let total = untrimmed.planes[0].len() as i64 + pre_skip;
            let last_len = untrimmed.pts_list.last().unwrap().1 as i64;
            packets.last_mut().unwrap().duration = last_len - (total - final_granule);
            let mut dec = decoder(&params);
            let trimmed = decode_all(dec.as_mut(), &packets);
            assert_eq!(trimmed.planes[0].len(), reference[0].len(), "{}: exact length", case.name);
            assert_eq!(trimmed.planes[0].len() as i64, final_granule - pre_skip);
        }
    }

    /// Decoding on several cores must not change a sample or a timestamp compared with
    /// one sequential decoder, in every coding mode and frame length.
    #[test]
    fn opus_parallel_decode_is_bit_identical_to_sequential() {
        need_ffmpeg!();
        let dir = TempDir::new("opus_par");
        let cases: [(&str, u16, &[&str]); 9] = [
            ("par_celt.opus", 2, &["-b:a", "128k"]),
            ("par_celt_low.opus", 2, &["-b:a", "48k"]),
            ("par_celt_mono.opus", 1, &["-b:a", "64k"]),
            ("par_silk.opus", 1, &["-b:a", "14k", "-application", "voip"]),
            ("par_hybrid.opus", 1, &["-b:a", "28k", "-application", "voip"]),
            ("par_silk_stereo.opus", 2, &["-b:a", "24k", "-application", "voip"]),
            ("par_10ms.opus", 2, &["-b:a", "96k", "-frame_duration", "10"]),
            ("par_2_5ms.opus", 2, &["-b:a", "96k", "-frame_duration", "2.5"]),
            ("par_60ms.opus", 2, &["-b:a", "64k", "-frame_duration", "60"]),
        ];
        for (name, channels, args) in cases {
            let args = [&["-c:a", "libopus"], args].concat();
            let path = gen(&dir, name, channels, 48000, 40.0, &args);
            let ogg = ogg_read_packets(&std::fs::read(&path).unwrap());
            let mut packets: Vec<Packet> = ogg[2..].iter().map(|p| packet(p.data.clone(), None, 0, 48000)).collect();
            packets[0].pts = Some(-312);
            let mut params = CodecParameters::audio(CodecId::Opus, 48000, channels, SampleFormat::F32);
            params.extradata = ogg[0].data.clone();
            params.initial_padding = 312;
            let decode = |threads: &str, packets: &[Packet]| {
                let mut opts = Options::new();
                opts.set("threads", threads);
                decode_all(registry().make_decoder(&params, &opts).unwrap().as_mut(), packets)
            };
            // The stream as it is, and with a packet missing here and there.
            let holes: Vec<Packet> =
                packets.iter().enumerate().filter(|(i, _)| i % 211 != 210).map(|(_, p)| p.clone()).collect();
            for packets in [&packets, &holes] {
                let expected = decode("1", packets);
                assert_eq!(expected.errors, 0, "{name}");
                for threads in ["0", "2", "7"] {
                    let got = decode(threads, packets);
                    assert_eq!(got.errors, 0, "{name}");
                    assert_eq!(got.pts_list, expected.pts_list, "{name}: timestamps with threads={threads}");
                    assert!(got.data == expected.data, "{name}: samples differ with threads={threads}");
                }
            }
        }
    }

    #[test]
    fn opus_header_gain_is_applied() {
        need_ffmpeg!();
        let dir = TempDir::new("opusgain");
        let path = gen(&dir, "a.opus", 1, 48000, 1.0, &["-c:a", "libopus", "-b:a", "48k"]);
        let ogg = ogg_read_packets(&std::fs::read(&path).unwrap());
        let packets: Vec<Packet> = ogg[2..].iter().map(|p| packet(p.data.clone(), None, 0, 48000)).collect();
        let mut params = CodecParameters::audio(CodecId::Opus, 48000, 1, SampleFormat::F32);
        params.extradata = ogg[0].data.clone();
        let plain = decode_all(decoder(&params).as_mut(), &packets);
        // -6.02 dB in Q7.8.
        params.extradata[16..18].copy_from_slice(&(-1541i16).to_le_bytes());
        let quiet = decode_all(decoder(&params).as_mut(), &packets);
        let energy = |p: &[f32]| p.iter().map(|s| (*s as f64).powi(2)).sum::<f64>();
        let ratio = energy(&plain.planes[0]) / energy(&quiet.planes[0]);
        assert!((ratio - 4.0).abs() < 0.02, "energy ratio {ratio}");
        // Without a header: stereo output of the mono stream.
        let bare = CodecParameters::audio(CodecId::Opus, 48000, 0, SampleFormat::F32);
        let out = decode_all(decoder(&bare).as_mut(), &packets);
        assert_eq!(out.planes.len(), 2);
        assert_eq!(out.planes[0].len(), plain.planes[0].len());
    }
}

// ----------------------------------------------------- robustness and seeking

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// Feed damaged packets: every `send_packet` must return `Ok` or `InvalidData`, and
/// the decoder must keep working afterwards.
fn torture(what: &str, clean: &[Packet], make: &dyn Fn() -> Box<dyn Decoder>) {
    let mut dec = make();
    let mut seed = 0x9e37_79b9u32;
    let mut errors = 0;
    let rounds = 1500;
    for round in 0..rounds {
        let src = &clean[round % clean.len()];
        let mut p = src.clone();
        match round % 5 {
            0 => {
                let n = p.data.len().max(1);
                p.data.truncate(xorshift(&mut seed) as usize % n);
            }
            1 => {
                for _ in 0..1 + xorshift(&mut seed) % 4 {
                    let n = p.data.len().max(1);
                    let i = xorshift(&mut seed) as usize % n;
                    if let Some(b) = p.data.get_mut(i) {
                        *b ^= 1 << (xorshift(&mut seed) % 8);
                    }
                }
            }
            2 => {
                let n = 1 + xorshift(&mut seed) as usize % 600;
                p.data = (0..n).map(|_| xorshift(&mut seed) as u8).collect();
            }
            3 => {
                // Keep the first bytes (headers / mode bits), scramble the rest.
                let keep = 4.min(p.data.len());
                for b in p.data[keep..].iter_mut() {
                    *b = xorshift(&mut seed) as u8;
                }
            }
            _ => {} // a clean packet in between
        }
        match dec.send_packet(&p) {
            Ok(()) => {}
            Err(Error::InvalidData(_)) => errors += 1,
            Err(e) => panic!("{what}: unexpected error kind from a damaged packet: {e}"),
        }
        loop {
            match dec.receive_frame() {
                Ok(Frame::Audio(a)) => assert!(a.data.samples() <= 1 << 20, "{what}: absurd frame size"),
                Ok(_) => panic!("{what}: video frame from an audio decoder"),
                Err(Error::Again) => break,
                Err(e) => panic!("{what}: {e}"),
            }
        }
    }
    eprintln!("{what}: {errors} of {rounds} damaged packets rejected");
    // (Symphonia's Vorbis decoder conceals everything: it never rejects a packet.)
    assert!(errors > 0 || what == "vorbis", "{what}: no damaged packet was ever rejected");

    // Not poisoned: after a reset the clean stream decodes again.
    dec.reset();
    let out = decode_all(dec.as_mut(), clean);
    assert_eq!(out.errors, 0, "{what}: clean packets fail after the torture");
    assert!(!out.planes.is_empty() && !out.planes[0].is_empty(), "{what}: no audio after the torture");
}

#[test]
fn decoders_survive_damaged_packets() {
    need_ffmpeg!();
    let dir = TempDir::new("torture");
    let reg = registry();

    // MP3
    let path = gen(&dir, "a.mp3", 2, 44100, 1.5, &["-c:a", "libmp3lame", "-b:a", "128k"]);
    let (packets, _, _, _) = mpa_packets(&std::fs::read(&path).unwrap(), 0);
    let params = CodecParameters::audio(CodecId::Mp3, 44100, 2, SampleFormat::F32);
    torture("mp3", &packets, &|| reg.make_decoder(&params, &Options::new()).unwrap());

    // MP2
    let path = gen(&dir, "a.mp2", 2, 48000, 1.5, &["-c:a", "mp2", "-b:a", "192k"]);
    let (packets, _, _, _) = mpa_packets(&std::fs::read(&path).unwrap(), 0);
    let params = CodecParameters::audio(CodecId::Mp2, 48000, 2, SampleFormat::F32);
    torture("mp2", &packets, &|| reg.make_decoder(&params, &Options::new()).unwrap());

    // AAC, raw with ASC and ADTS framed
    let path = gen(&dir, "a.aac", 2, 44100, 1.5, &["-c:a", "aac", "-b:a", "128k", "-f", "adts"]);
    let frames = adts_split(&std::fs::read(&path).unwrap());
    let raw: Vec<Packet> = frames.iter().map(|f| packet(f.full[f.header_len..].to_vec(), None, 0, 44100)).collect();
    let mut params = CodecParameters::audio(CodecId::Aac, 44100, 2, SampleFormat::F32);
    params.extradata = fffmpeg_core::h26x::aac_make_asc(2, 44100, 2);
    torture("aac raw", &raw, &|| reg.make_decoder(&params, &Options::new()).unwrap());
    let adts: Vec<Packet> = frames.iter().map(|f| packet(f.full.clone(), None, 0, 44100)).collect();
    let params = CodecParameters::audio(CodecId::Aac, 0, 0, SampleFormat::F32);
    torture("aac adts", &adts, &|| reg.make_decoder(&params, &Options::new()).unwrap());

    // Vorbis
    let path = gen(&dir, "a.ogg", 2, 44100, 1.5, &["-c:a", "vorbis", "-strict", "-2"]);
    let (extradata, audio) = vorbis_stream(&std::fs::read(&path).unwrap());
    let packets: Vec<Packet> = audio.iter().map(|p| packet(p.data.clone(), None, 0, 44100)).collect();
    let mut params = CodecParameters::audio(CodecId::Vorbis, 44100, 2, SampleFormat::F32);
    params.extradata = extradata;
    torture("vorbis", &packets, &|| reg.make_decoder(&params, &Options::new()).unwrap());

    // Vorbis with six channels (the lewton backend)
    #[cfg(feature = "vorbis-encoder")]
    {
        let input = distinct_channels(6, 48000, 1.5);
        let cfg = fffmpeg_core::EncoderConfig::new(
            CodecParameters::audio(CodecId::Vorbis, 48000, 6, SampleFormat::F32),
            fffmpeg_core::Rational::new(1, 48000),
        );
        let mut enc = (reg.encoder_by_name("libvorbis").unwrap().encoder.unwrap())(&cfg).unwrap();
        let packets = encode_all(enc.as_mut(), &input, 48000, 4096, false);
        let mut params = CodecParameters::audio(CodecId::Vorbis, 48000, 6, SampleFormat::F32);
        params.extradata = enc.params().extradata.clone();
        let packets: Vec<Packet> = packets.iter().map(|p| packet(p.data.clone(), None, 0, 48000)).collect();
        torture("vorbis 5.1", &packets, &|| reg.make_decoder(&params, &Options::new()).unwrap());
    }

    // ALAC
    let path = gen(&dir, "a.m4a", 2, 44100, 1.5, &["-c:a", "alac"]);
    let file = std::fs::read(&path).unwrap();
    let packets: Vec<Packet> =
        ffprobe_packets(&path).into_iter().map(|(d, pts, dur)| packet(d, Some(pts), dur, 44100)).collect();
    let mut params = CodecParameters::audio(CodecId::Alac, 44100, 2, SampleFormat::S16);
    params.extradata = alac_cookie(&file);
    torture("alac", &packets, &|| reg.make_decoder(&params, &Options::new()).unwrap());

    // FLAC fallback
    let path = gen(&dir, "a.flac", 2, 44100, 1.5, &["-c:a", "flac"]);
    let file = std::fs::read(&path).unwrap();
    let packets: Vec<Packet> =
        ffprobe_packets(&path).into_iter().map(|(d, pts, dur)| packet(d, Some(pts), dur, 44100)).collect();
    let mut params = CodecParameters::audio(CodecId::Flac, 44100, 2, SampleFormat::S16);
    params.extradata = file[8..42].to_vec();
    let flac = reg.decoder_by_name("flac_symphonia").unwrap().decoder.unwrap();
    torture("flac", &packets, &|| flac(&params, &Options::new()).unwrap());

    // ADPCM fallbacks
    for (codec, id, name) in [
        ("adpcm_ms", CodecId::AdpcmMs, "adpcm_ms_symphonia"),
        ("adpcm_ima_wav", CodecId::AdpcmImaWav, "adpcm_ima_wav_symphonia"),
    ] {
        let path = gen(&dir, &format!("{codec}.wav"), 2, 22050, 1.5, &["-c:a", codec]);
        let chunks = ffprobe_packets(&path);
        let mut params = CodecParameters::audio(id, 22050, 2, SampleFormat::S16);
        params.block_align = wav_block_align(&path);
        // Only whole blocks count as clean input.
        let packets: Vec<Packet> = chunks
            .into_iter()
            .filter(|(d, _, _)| d.len() % params.block_align as usize == 0)
            .map(|(d, pts, dur)| packet(d, Some(pts), dur, 22050))
            .collect();
        let make = reg.decoder_by_name(name).unwrap().decoder.unwrap();
        torture(codec, &packets, &|| make(&params, &Options::new()).unwrap());
    }
}

#[test]
fn reset_and_seek() {
    need_ffmpeg!();
    let dir = TempDir::new("seek");
    let path = gen(&dir, "a.mp3", 2, 44100, 3.0, &["-c:a", "libmp3lame", "-b:a", "128k"]);
    let (packets, rate, spf, _) = mpa_packets(&std::fs::read(&path).unwrap(), 1105);
    let mut params = CodecParameters::audio(CodecId::Mp3, rate, 2, SampleFormat::F32);
    params.initial_padding = 1105;
    let mut dec = decoder(&params);
    let full = decode_all(dec.as_mut(), &packets);

    // "Seek" into the middle: no priming is dropped there and pts follow the packets.
    dec.reset();
    let from = 40;
    let mid = decode_all(dec.as_mut(), &packets[from..]);
    assert_eq!(mid.first_pts, packets[from].pts);
    assert_eq!(mid.planes[0].len(), (packets.len() - from) * spf);
    // After a few frames the bit reservoir has recovered and the audio is identical.
    let skip = 4 * spf;
    let offset_in_full = (from * spf - 1105) + skip;
    assert_eq!(&mid.planes[0][skip..skip + 20_000], &full.planes[0][offset_in_full..offset_in_full + 20_000]);

    // Seeking back to the start replays the priming removal.
    dec.reset();
    let again = decode_all(dec.as_mut(), &packets);
    assert_eq!(again.first_pts, Some(0));
    assert_eq!(again.planes[0].len(), full.planes[0].len());
    assert_eq!(again.planes, full.planes);

    // receive_frame protocol: Again while running, Eof after flush.
    let mut dec = decoder(&params);
    assert!(matches!(dec.receive_frame(), Err(Error::Again)));
    dec.flush().unwrap();
    assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
}

#[test]
fn registered_codecs() {
    let reg = registry();
    for (id, name) in [
        (CodecId::Mp3, "mp3"),
        (CodecId::Mp2, "mp2"),
        (CodecId::Mp1, "mp1"),
        (CodecId::Aac, "aac"),
        (CodecId::Vorbis, "vorbis"),
        (CodecId::Alac, "alac"),
    ] {
        let d = reg.decoder(id).unwrap_or_else(|| panic!("no decoder for {id}"));
        assert_eq!(d.name, name);
        assert_eq!(d.priority, 0);
    }
    // Fallbacks never win against a priority-0 native implementation.
    for name in [
        "flac_symphonia",
        "pcm_s16le_symphonia",
        "pcm_f32be_symphonia",
        "pcm_mulaw_symphonia",
        "adpcm_ms_symphonia",
        "adpcm_ima_wav_symphonia",
        "adpcm_ima_qt_symphonia",
    ] {
        let d = reg.decoder_by_name(name).unwrap_or_else(|| panic!("{name} not registered"));
        assert_eq!(d.priority, fffmpeg_codecs_audio::FALLBACK_PRIORITY);
        assert!(d.encoder.is_none());
    }
}
