//! Speed comparison against the system ffmpeg. Not part of the normal test run:
//!
//! ```text
//! cargo test -p fffmpeg-codecs-audio --release --test bench -- --ignored --nocapture
//! ```
//!
//! Each codec handles the same five minutes of stereo audio in this crate (codec time
//! only, packets already in memory) and in ffmpeg (`-benchmark` real time for the
//! whole single-threaded run: demux + decode, or decode PCM + encode + mux).
#![cfg(all(feature = "symphonia", feature = "opus", feature = "mp3-encoder", feature = "vorbis-encoder"))]
#![allow(dead_code)]

mod common;

use std::time::Instant;

use common::*;
use fffmpeg_core::{CodecId, CodecParameters, EncoderConfig, Options, Packet, Rational, Registry, SampleFormat};

const SECONDS: f64 = 300.0;

/// Real time in milliseconds reported by `ffmpeg -benchmark`.
fn ffmpeg_ms(args: &[&str]) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let out = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-nostdin", "-y", "-benchmark", "-threads", "1"])
            .args(args)
            .output()
            .expect("run ffmpeg");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8_lossy(&out.stderr);
        let at = text.rfind("rtime=").expect("benchmark line");
        let v: f64 = text[at + 6..].split('s').next().unwrap().trim().parse().expect("rtime value");
        best = best.min(v * 1000.0);
    }
    best
}

fn best_of<T>(mut f: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::INFINITY;
    let mut last = None;
    for _ in 0..3 {
        let t = Instant::now();
        let v = f();
        best = best.min(t.elapsed().as_secs_f64() * 1000.0);
        last = Some(v);
    }
    (best, last.unwrap())
}

fn row(what: &str, ours: f64, theirs: f64) {
    println!(
        "{what:<34} ours {ours:8.1} ms ({:6.0}x realtime)   ffmpeg {theirs:8.1} ms ({:6.0}x)   ratio {:.2}",
        SECONDS * 1000.0 / ours,
        SECONDS * 1000.0 / theirs,
        theirs / ours
    );
}

#[test]
#[ignore = "benchmark; run explicitly with --release -- --ignored --nocapture"]
fn speed_against_ffmpeg() {
    if !have_ffmpeg() {
        eprintln!("skipping: ffmpeg / ffprobe not found");
        return;
    }
    let mut reg = Registry::new();
    fffmpeg_codecs_audio::register(&mut reg);
    let dir = TempDir::new("bench");
    let (ch, rate) = (2u16, 44100u32);
    let wav = gen(&dir, "in.wav", ch, rate, SECONDS, &["-c:a", "pcm_f32le"]);
    let wav48 = gen(&dir, "in48.wav", ch, 48000, SECONDS, &["-c:a", "pcm_f32le"]);
    let w = wav.to_string_lossy().into_owned();
    let w48 = wav48.to_string_lossy().into_owned();
    let out = |name: &str| dir.path(name).to_string_lossy().into_owned();
    let null = ["-f", "null", "-"];

    println!("\n-- decoders ({SECONDS} s stereo) --");
    let decode = |params: &CodecParameters, packets: &[Packet]| {
        best_of(|| {
            let mut dec = reg.make_decoder(params, &Options::new()).unwrap();
            let d = decode_all_fast(dec.as_mut(), packets);
            assert!(d > 0);
            d
        })
        .0
    };

    // MP3
    let f = out("a.mp3");
    ffmpeg(&["-i", &w, "-c:a", "libmp3lame", "-b:a", "128k", &f]);
    let packets: Vec<Packet> = mp3_split(&std::fs::read(&f).unwrap())
        .into_iter()
        .filter(|x| !x.is_info)
        .map(|x| packet(x.data, None, 0, rate))
        .collect();
    let params = CodecParameters::audio(CodecId::Mp3, rate, ch, SampleFormat::F32);
    row("mp3 128k decode", decode(&params, &packets), ffmpeg_ms(&[&["-i", f.as_str()][..], &null].concat()));

    // AAC
    let f = out("a.aac");
    ffmpeg(&["-i", &w, "-c:a", "aac", "-b:a", "128k", "-f", "adts", &f]);
    let packets: Vec<Packet> =
        adts_split(&std::fs::read(&f).unwrap()).into_iter().map(|x| packet(x.full, None, 0, rate)).collect();
    let params = CodecParameters::audio(CodecId::Aac, 0, 0, SampleFormat::F32);
    row("aac-lc 128k decode", decode(&params, &packets), ffmpeg_ms(&[&["-i", f.as_str()][..], &null].concat()));

    // Opus
    let f = out("a.opus");
    ffmpeg(&["-i", &w48, "-c:a", "libopus", "-b:a", "96k", &f]);
    let ogg = ogg_read_packets(&std::fs::read(&f).unwrap());
    let mut params = CodecParameters::audio(CodecId::Opus, 48000, ch, SampleFormat::F32);
    params.extradata = ogg[0].data.clone();
    let packets: Vec<Packet> = ogg[2..].iter().map(|p| packet(p.data.clone(), None, 0, 48000)).collect();
    row(
        "opus 96k decode (vs libopus)",
        decode(&params, &packets),
        ffmpeg_ms(&[&["-c:a", "libopus", "-i", f.as_str()][..], &null].concat()),
    );
    row(
        "opus 96k decode (vs native opus)",
        decode(&params, &packets),
        ffmpeg_ms(&[&["-i", f.as_str()][..], &null].concat()),
    );

    // ALAC and FLAC via ffprobe slicing
    for (name, codec, id, dec_name) in
        [("a.m4a", "alac", CodecId::Alac, "alac"), ("a.flac", "flac", CodecId::Flac, "flac_symphonia")]
    {
        let f = out(name);
        ffmpeg(&["-i", &w, "-c:a", codec, "-sample_fmt", if codec == "alac" { "s16p" } else { "s16" }, &f]);
        let file = std::fs::read(&f).unwrap();
        let mut params = CodecParameters::audio(id, rate, ch, SampleFormat::S16);
        params.extradata = if codec == "alac" {
            let at = find_bytes(&file, &[0, 0, 0, 0x24, b'a', b'l', b'a', b'c']).unwrap();
            file[at..at + 36].to_vec()
        } else {
            file[8..42].to_vec()
        };
        let packets: Vec<Packet> =
            ffprobe_packets(std::path::Path::new(&f)).into_iter().map(|(d, _, _)| packet(d, None, 0, rate)).collect();
        let make = reg.decoder_by_name(dec_name).unwrap().decoder.unwrap();
        let ours = best_of(|| {
            let mut dec = make(&params, &Options::new()).unwrap();
            decode_all_fast(dec.as_mut(), &packets)
        })
        .0;
        row(&format!("{codec} 16-bit decode"), ours, ffmpeg_ms(&[&["-i", f.as_str()][..], &null].concat()));
    }

    println!("\n-- encoders ({SECONDS} s stereo) --");
    let input = ffmpeg_decode_f32(&wav, ch as usize, &[]);
    let input48 = ffmpeg_decode_f32(&wav48, ch as usize, &[]);
    let encode = |name: &str, id: CodecId, rate: u32, bit_rate: u64, opts: &[(&str, &str)], input: &[Vec<f32>]| {
        best_of(|| {
            let mut p = CodecParameters::audio(id, rate, ch, SampleFormat::F32);
            p.bit_rate = bit_rate;
            let mut cfg = EncoderConfig::new(p, Rational::new(1, rate as i64));
            for (k, v) in opts {
                cfg.options.set(*k, *v);
            }
            let mut enc = (reg.encoder_by_name(name).unwrap().encoder.unwrap())(&cfg).unwrap();
            let packets = encode_all(enc.as_mut(), input, rate, 4096, false);
            let bytes: usize = packets.iter().map(|p| p.data.len()).sum();
            (enc.params().clone(), packets, bytes)
        })
    };

    let (ms, (_, _, bytes)) = encode("libopus", CodecId::Opus, 48000, 96_000, &[], &input48);
    let theirs = ffmpeg_ms(&["-i", &w48, "-c:a", "libopus", "-b:a", "96k", &out("e.opus")]);
    row(&format!("opus 96k encode ({:.0} kb/s)", bytes as f64 * 8.0 / SECONDS / 1000.0), ms, theirs);

    let (ms, (_, _, bytes)) = encode("rusty_mp3", CodecId::Mp3, rate, 128_000, &[], &input);
    let theirs = ffmpeg_ms(&["-i", &w, "-c:a", "libmp3lame", "-b:a", "128k", &out("e.mp3")]);
    row(&format!("mp3 128k encode, rusty_mp3 ({:.0} kb/s)", bytes as f64 * 8.0 / SECONDS / 1000.0), ms, theirs);

    #[cfg(feature = "lame")]
    {
        let (ms, _) = encode("libmp3lame", CodecId::Mp3, rate, 128_000, &[], &input);
        row("mp3 128k encode, lame feature", ms, theirs);
    }

    let (ms, (vparams, vpackets, bytes)) = encode("libvorbis", CodecId::Vorbis, rate, 0, &[("q", "4")], &input);
    // This ffmpeg has no libvorbis; its built-in encoder is the only reference.
    let theirs = ffmpeg_ms(&["-i", &w, "-c:a", "vorbis", "-strict", "-2", "-q:a", "4", &out("e.ogg")]);
    row(&format!("vorbis q4 encode ({:.0} kb/s)", bytes as f64 * 8.0 / SECONDS / 1000.0), ms, theirs);

    // Vorbis decode, on the stream just produced.
    let f = out("ours.ogg");
    std::fs::write(&f, ogg_vorbis_file(&vparams, &vpackets)).unwrap();
    let mut params = CodecParameters::audio(CodecId::Vorbis, rate, ch, SampleFormat::F32);
    params.extradata = vparams.extradata.clone();
    println!();
    row("vorbis q4 decode", decode(&params, &vpackets), ffmpeg_ms(&[&["-i", f.as_str()][..], &null].concat()));
}
