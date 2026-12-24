//! Development tool: encode raw interleaved f32le PCM to ADTS AAC.
//!
//! `aacenc <in.f32> <out.aac> <sample_rate> <channels> [bit_rate] [key=value ...]`
use fffmpeg_aac::adts::adts_header;
use fffmpeg_aac::encoder::AacEncoder;
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, Encoder, EncoderConfig, Frame, Rational, SampleFormat,
};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: aacenc <in.f32> <out.aac> <sample_rate> <channels> [bit_rate] [key=value ...]");
        std::process::exit(2);
    }
    let sr: u32 = a[3].parse().unwrap();
    let ch: usize = a[4].parse().unwrap();
    let raw = std::fs::read(&a[1]).unwrap();
    let samples: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let n = samples.len() / ch;
    let mut params = CodecParameters::audio(CodecId::Aac, sr, ch as u16, SampleFormat::F32);
    let mut cfg_opts = fffmpeg_core::Options::new();
    for arg in &a[5..] {
        if let Some((k, v)) = arg.split_once('=') {
            cfg_opts.set(k, v);
        } else {
            params.bit_rate = arg.parse().unwrap();
        }
    }
    let mut cfg = EncoderConfig::new(params, Rational::new(1, sr as i64));
    cfg.options = cfg_opts;
    let planes: Vec<Vec<f32>> = (0..ch).map(|c| (0..n).map(|i| samples[i * ch + c]).collect()).collect();
    let t0 = std::time::Instant::now();
    let mut enc = AacEncoder::new(&cfg).unwrap();
    let mut out = Vec::new();
    let mut bytes = 0usize;
    let mut packets = 0usize;
    let mut drain = |enc: &mut AacEncoder, out: &mut Vec<u8>| {
        while let Ok(p) = enc.receive_packet() {
            out.extend_from_slice(&adts_header(sr, ch as u8, p.data.len()).unwrap());
            out.extend_from_slice(&p.data);
            bytes += p.data.len();
            packets += 1;
        }
    };
    let chunk = 4096;
    let mut pos = 0;
    while pos < n {
        let len = chunk.min(n - pos);
        let data = AudioData::F32(planes.iter().map(|p| p[pos..pos + len].to_vec()).collect());
        let mut f = AudioFrame::new(data, sr);
        f.pts = Some(pos as i64);
        enc.send_frame(&Frame::Audio(f)).unwrap();
        drain(&mut enc, &mut out);
        pos += len;
    }
    enc.flush().unwrap();
    drain(&mut enc, &mut out);
    let dt = t0.elapsed().as_secs_f64();
    let secs = n as f64 / sr as f64;
    eprintln!(
        "{packets} packets, {:.1} kb/s, short blocks {}, {:.3}s ({:.0}x realtime)",
        bytes as f64 * 8.0 / secs / 1000.0,
        enc.short_blocks,
        dt,
        secs / dt
    );
    std::fs::File::create(&a[2]).unwrap().write_all(&out).unwrap();
}
