//! Encode raw PCM to FLAC and report the speed.
//!
//! `cargo run --release -p fffmpeg-audio --example flac_bench -- in.pcm out.flac [level] [threads] [bits] [channels] [rate]`
//!
//! The input is interleaved little-endian PCM (16 bit, or 32 bit for `bits` > 16).
use fffmpeg_audio::flac::{encoder::FlacEncoder, format};
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, Encoder, EncoderConfig, Frame, Metadata, Options, Output,
    Rational, SampleFormat, Stream,
};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: flac_bench in.pcm out.flac [level=5] [threads=0] [bits=16] [channels=2] [rate=44100]");
        std::process::exit(2);
    }
    let arg = |i: usize, d: u32| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (level, threads, bits, channels, rate) =
        (arg(3, 5), arg(4, 0) as usize, arg(5, 16), arg(6, 2) as usize, arg(7, 44100));
    let t0 = Instant::now();
    let raw = std::fs::read(&args[1]).expect("read input");
    let fmt = if bits <= 16 { SampleFormat::S16 } else { SampleFormat::S32 };
    let mut params = CodecParameters::audio(CodecId::Flac, rate, channels as u16, fmt);
    params.bits_per_sample = bits;
    let mut cfg = EncoderConfig::new(params, Rational::new(1, rate as i64));
    cfg.options.set("compression_level", level.to_string());
    cfg.threads = threads;
    let mut enc = FlacEncoder::new(&cfg).expect("encoder");
    let mut mux = format::create(Output::create(&args[2]).expect("create output"), &Options::new()).expect("muxer");
    mux.write_header(&[Stream::new(0, enc.params().clone(), Rational::new(1, rate as i64))], &Metadata::new()).unwrap();
    let width = if bits <= 16 { 2 } else { 4 };
    let frame_bytes = width * channels;
    let mut samples = 0u64;
    let mut out_bytes = 0u64;
    // Feed about 0.37 s at a time, like a demuxer / filter graph would.
    for chunk in raw.chunks(16384 * frame_bytes) {
        let data = if width == 2 {
            AudioData::S16(
                (0..channels)
                    .map(|c| {
                        chunk.chunks_exact(frame_bytes).map(|f| i16::from_le_bytes([f[c * 2], f[c * 2 + 1]])).collect()
                    })
                    .collect(),
            )
        } else {
            AudioData::S32(
                (0..channels)
                    .map(|c| {
                        chunk
                            .chunks_exact(frame_bytes)
                            .map(|f| i32::from_le_bytes([f[c * 4], f[c * 4 + 1], f[c * 4 + 2], f[c * 4 + 3]]))
                            .collect()
                    })
                    .collect(),
            )
        };
        let n = data.samples();
        let mut frame = AudioFrame::new(data, rate);
        frame.pts = Some(samples as i64);
        samples += n as u64;
        enc.send_frame(&Frame::Audio(frame)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            out_bytes += p.data.len() as u64;
            mux.write_packet(&p).unwrap();
        }
    }
    enc.flush().unwrap();
    while let Ok(p) = enc.receive_packet() {
        out_bytes += p.data.len() as u64;
        mux.write_packet(&p).unwrap();
    }
    mux.write_trailer().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let audio_secs = samples as f64 / rate as f64;
    println!(
        "level {level} threads {threads}: {:.3} s, {:.0}x realtime, {} -> {} bytes ({:.2}%)",
        secs,
        audio_secs / secs,
        raw.len(),
        out_bytes,
        100.0 * out_bytes as f64 / (samples as f64 * channels as f64 * bits as f64 / 8.0)
    );
}
