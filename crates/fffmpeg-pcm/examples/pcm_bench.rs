//! Throughput benchmark: `cargo run --release -p fffmpeg-pcm --example pcm_bench [minutes]`.
//!
//! Transcodes a generated stereo 44.1 kHz file through this crate's demuxer, decoder,
//! encoder and muxer, and runs the same jobs with the system `ffmpeg` when it is installed.
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, EncoderConfig, Error, Frame, Input, Metadata, Options, Output,
    Registry, Stream,
};
use std::process::Command;
use std::time::Instant;

fn transcode(reg: &Registry, input: &str, output: &str, format: &str, codec: CodecId) -> f64 {
    let t = Instant::now();
    let mut input = Input::open(input).unwrap();
    let buf = input.peek(4096).unwrap().to_vec();
    let (desc, _) = reg.probe(&fffmpeg_core::ProbeData { buf: &buf, filename: "" }).unwrap();
    let mut demux = (desc.demuxer.unwrap())(input, &Options::new()).unwrap();
    let st = demux.streams()[0].clone();
    let mut dec = reg.make_decoder(&st.params, &Options::new()).unwrap();
    let enc_desc = reg.encoder(codec).unwrap();
    let cfg = EncoderConfig::new(
        CodecParameters::audio(codec, st.params.sample_rate, st.params.channels, enc_desc.sample_fmts[0]),
        st.time_base,
    );
    let mut enc = (enc_desc.encoder.unwrap())(&cfg).unwrap();
    let mut mux =
        (reg.muxer_by_name(format).unwrap().muxer.unwrap())(Output::create(output).unwrap(), &Options::new()).unwrap();
    mux.write_header(&[Stream::new(0, enc.params().clone(), st.time_base)], &Metadata::new()).unwrap();
    let mut eof = false;
    while !eof {
        match demux.read_packet() {
            Ok(p) => dec.send_packet(&p).unwrap(),
            Err(Error::Eof) => {
                dec.flush().unwrap();
                eof = true;
            }
            Err(e) => panic!("{e}"),
        }
        while let Ok(f) = dec.receive_frame() {
            enc.send_frame(&f).unwrap();
            while let Ok(p) = enc.receive_packet() {
                mux.write_packet(&p).unwrap();
            }
        }
    }
    enc.flush().unwrap();
    while let Ok(p) = enc.receive_packet() {
        mux.write_packet(&p).unwrap();
    }
    mux.write_trailer().unwrap();
    t.elapsed().as_secs_f64()
}

fn ffmpeg(input: &str, output: &str, codec: &str) -> Option<f64> {
    let t = Instant::now();
    let st = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", input, "-c:a", codec, output])
        .status()
        .ok()?;
    st.success().then(|| t.elapsed().as_secs_f64())
}

fn main() {
    let minutes: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(30.0);
    let mut reg = Registry::new();
    fffmpeg_pcm::register(&mut reg);
    let dir = std::env::temp_dir().join(format!("fffmpeg-pcm-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |n: &str| dir.join(n).to_string_lossy().into_owned();

    // source: stereo 44.1 kHz, music-like tones plus noise
    let rate = 44100u32;
    let n = (minutes * 60.0 * rate as f64) as usize;
    let mut x = 0x2545_F491u32;
    let planes: Vec<Vec<i16>> = (0..2)
        .map(|c| {
            (0..n)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    let t = i as f32 / rate as f32;
                    ((t * std::f32::consts::TAU * (220.0 + 110.0 * c as f32)).sin() * 9000.0 + (x as i16 as f32) * 0.05)
                        as i16
                })
                .collect()
        })
        .collect();
    {
        let st = Stream::new(
            0,
            {
                let cfg = EncoderConfig::new(
                    CodecParameters::audio(CodecId::PcmS16le, rate, 2, fffmpeg_core::SampleFormat::S16),
                    fffmpeg_core::Rational::new(1, rate as i64),
                );
                (reg.encoder(CodecId::PcmS16le).unwrap().encoder.unwrap())(&cfg).unwrap().params().clone()
            },
            fffmpeg_core::Rational::new(1, rate as i64),
        );
        let mut mux =
            (reg.muxer_by_name("wav").unwrap().muxer.unwrap())(Output::create(&p("src.wav")).unwrap(), &Options::new())
                .unwrap();
        mux.write_header(&[st], &Metadata::new()).unwrap();
        let data = fffmpeg_pcm::pcm::encode_pcm(CodecId::PcmS16le, &AudioData::S16(planes.clone())).unwrap();
        for c in data.chunks(1 << 20) {
            mux.write_packet(&fffmpeg_core::Packet::new(0, c.to_vec())).unwrap();
        }
        mux.write_trailer().unwrap();
    }
    let secs = minutes * 60.0;
    println!("source: {minutes} min stereo 44.1 kHz s16 ({} MiB)\n", n * 4 >> 20);

    // raw kernels
    let data = AudioData::S16(planes);
    let t = Instant::now();
    let bytes = fffmpeg_pcm::pcm::encode_pcm(CodecId::PcmS16le, &data).unwrap();
    let e = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let back = fffmpeg_pcm::pcm::decode_pcm(CodecId::PcmS16le, &bytes, 2).unwrap();
    let d = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let copy = bytes.clone();
    let m = t.elapsed().as_secs_f64();
    assert!(back == data && copy.len() == bytes.len());
    let gib = bytes.len() as f64 / (1u64 << 30) as f64;
    println!(
        "s16le stereo kernels: interleave {:.2} GiB/s, deinterleave {:.2} GiB/s, memcpy {:.2} GiB/s\n",
        gib / e,
        gib / d,
        gib / m
    );
    drop((bytes, back, copy));
    let _ = AudioFrame::new(AudioData::S16(vec![]), rate);
    let _ = Frame::is_audio;

    println!("{:<34} {:>10} {:>12} {:>10} {:>9}", "job", "fffmpeg", "x realtime", "ffmpeg", "speedup");
    let jobs: &[(&str, &str, &str, CodecId)] = &[
        ("wav s16 -> wav s16", "src.wav", "wav", CodecId::PcmS16le),
        ("wav s16 -> wav alaw", "src.wav", "wav", CodecId::PcmAlaw),
        ("wav s16 -> wav adpcm_ima_wav", "src.wav", "wav", CodecId::AdpcmImaWav),
        ("wav s16 -> wav adpcm_ms", "src.wav", "wav", CodecId::AdpcmMs),
        ("wav adpcm_ima_wav -> wav s16", "ours-adpcm_ima_wav.wav", "wav", CodecId::PcmS16le),
        ("wav adpcm_ms -> wav s16", "ours-adpcm_ms.wav", "wav", CodecId::PcmS16le),
        ("wav alaw -> wav s16", "ours-pcm_alaw.wav", "wav", CodecId::PcmS16le),
    ];
    for &(name, input, format, codec) in jobs {
        let out = if input == "src.wav" { p(&format!("ours-{}.wav", codec.name())) } else { p("ours-back.wav") };
        let best = |f: &dyn Fn() -> Option<f64>| {
            (0..3).filter_map(|_| f()).fold(None, |a: Option<f64>, b| Some(a.map_or(b, |a| a.min(b))))
        };
        let ours = best(&|| Some(transcode(&reg, &p(input), &out, format, codec))).unwrap();
        let theirs = best(&|| ffmpeg(&p(input), &p("theirs.wav"), codec.name()));
        match theirs {
            Some(t) => println!("{name:<34} {ours:>9.3}s {:>11.0}x {t:>9.3}s {:>8.2}x", secs / ours, t / ours),
            None => println!("{name:<34} {ours:>9.3}s {:>11.0}x {:>10} {:>9}", secs / ours, "n/a", "n/a"),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
