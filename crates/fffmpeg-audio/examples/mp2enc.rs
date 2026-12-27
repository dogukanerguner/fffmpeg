//! Development tool: encode raw interleaved f32 samples.
//!
//! `mp2enc <in.f32> <channels> <rate> <bit rate> <out.mp2> [option=value ...]`; prints
//! the time taken by three (or `RUNS`) runs on one thread.
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, EncoderConfig, Frame, Options, Rational, SampleFormat,
};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).expect("read input");
    let x: Vec<f32> = raw.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
    let channels: usize = a[2].parse().expect("channels");
    let mut options = Options::new();
    for o in &a[6..] {
        let (k, v) = o.split_once('=').expect("option=value");
        options.set(k, v);
    }
    let mut params =
        CodecParameters::audio(CodecId::Mp2, a[3].parse().expect("rate"), channels as u16, SampleFormat::F32);
    params.bit_rate = a[4].parse().expect("bit rate");
    let mut out = Vec::new();
    let runs = std::env::var("RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    for _ in 0..runs {
        out.clear();
        let mut cfg = EncoderConfig::new(params.clone(), Rational::new(1, params.sample_rate as i64));
        cfg.options = options.clone();
        cfg.threads = 1;
        let mut enc = fffmpeg_audio::mp2::encoder::make_encoder(&cfg).expect("open encoder");
        let t = std::time::Instant::now();
        for chunk in x.chunks(channels * 1152) {
            let planes = (0..channels).map(|c| chunk.iter().skip(c).step_by(channels).copied().collect()).collect();
            let frame = AudioFrame::new(AudioData::F32(planes), params.sample_rate);
            enc.send_frame(&Frame::Audio(frame)).expect("encode");
            while let Ok(p) = enc.receive_packet() {
                out.extend(p.data);
            }
        }
        enc.flush().expect("flush");
        while let Ok(p) = enc.receive_packet() {
            out.extend(p.data);
        }
        eprint!("{:.3} s  ", t.elapsed().as_secs_f64());
    }
    eprintln!("{} bytes", out.len());
    std::fs::write(&a[5], out).expect("write output");
}
