//! Development tool: decode ADTS AAC to raw interleaved f32le PCM.
//!
//! `aacdec <in.aac> <out.f32>`
use fffmpeg_aac::adts::parse_adts;
use fffmpeg_aac::decoder::AacDecoder;
use fffmpeg_core::{AudioData, CodecId, CodecParameters, Decoder, Frame, Options, Packet};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let mut dec = AacDecoder::new(&CodecParameters::new(CodecId::Aac), &Options::new()).unwrap();
    let mut out = Vec::new();
    let mut off = 0;
    let mut frames = 0usize;
    let t0 = std::time::Instant::now();
    let mut rate = 0;
    while off + 7 <= data.len() {
        let Some(h) = parse_adts(&data[off..]) else {
            off += 1;
            continue;
        };
        if off + h.frame_len > data.len() {
            break;
        }
        rate = h.sample_rate;
        if let Err(e) = dec.send_packet(&Packet::new(0, data[off..off + h.frame_len].to_vec())) {
            eprintln!("frame {frames}: {e}");
        }
        while let Ok(Frame::Audio(f)) = dec.receive_frame() {
            if let AudioData::F32(p) = &f.data {
                for i in 0..p[0].len() {
                    for c in p {
                        out.extend_from_slice(&c[i].to_le_bytes());
                    }
                }
            }
        }
        frames += 1;
        off += h.frame_len;
    }
    let dt = t0.elapsed().as_secs_f64();
    let secs = frames as f64 * 1024.0 / rate.max(1) as f64;
    eprintln!("{frames} frames, {:.3}s ({:.0}x realtime) {:?}", dt, secs / dt, dec.stats);
    std::fs::File::create(&a[2]).unwrap().write_all(&out).unwrap();
}
