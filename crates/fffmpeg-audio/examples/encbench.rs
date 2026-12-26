//! `encbench <codec> <in.wav> [threads] [option=value ...]`: encodes a 16/24-bit or float
//! WAV in memory; prints size and time. Development aid.
use fffmpeg_core::{AudioData, AudioFrame, EncoderConfig, Frame, Options, Rational, Registry, SampleFormat};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut reg = Registry::new();
    fffmpeg_audio::register(&mut reg);
    let d = std::fs::read(&args[1]).unwrap();
    let mut at = 12;
    let (mut ch, mut rate, mut bits, mut data) = (0usize, 0u32, 0u32, &d[..0]);
    while at + 8 <= d.len() {
        let n = u32::from_le_bytes(d[at + 4..at + 8].try_into().unwrap()) as usize;
        let b = &d[at + 8..(at + 8 + n).min(d.len())];
        match &d[at..at + 4] {
            b"fmt " => {
                ch = b[2] as usize;
                rate = u32::from_le_bytes(b[4..8].try_into().unwrap());
                bits = b[14] as u32;
            }
            b"data" => data = b,
            _ => {}
        }
        at += 8 + n + (n & 1);
    }
    let bytes = bits as usize / 8;
    let n = data.len() / (ch * bytes);
    let at = |c: usize, i: usize| &data[(i * ch + c) * bytes..][..bytes];
    let audio = match bits {
        16 => AudioData::S16(
            (0..ch).map(|c| (0..n).map(|i| i16::from_le_bytes(at(c, i).try_into().unwrap())).collect()).collect(),
        ),
        24 => AudioData::S32(
            (0..ch)
                .map(|c| {
                    (0..n)
                        .map(|i| {
                            let b = at(c, i);
                            i32::from_le_bytes([0, b[0], b[1], b[2]])
                        })
                        .collect()
                })
                .collect(),
        ),
        _ => AudioData::S32(
            AudioData::F32(
                (0..ch).map(|c| (0..n).map(|i| f32::from_le_bytes(at(c, i).try_into().unwrap())).collect()).collect(),
            )
            .to_s32(),
        ),
    };
    let desc = reg.encoder_by_name(&args[0]).unwrap();
    let audio = if desc.sample_fmts.contains(&audio.format()) {
        audio
    } else if desc.sample_fmts.contains(&SampleFormat::S16) {
        AudioData::S16(audio.to_s16())
    } else {
        AudioData::F32(audio.to_f32())
    };
    let p = fffmpeg_core::CodecParameters::audio(desc.id, rate, ch as u16, audio.format());
    let mut cfg = EncoderConfig::new(p, Rational::new(1, rate as i64));
    cfg.threads = args.get(2).and_then(|t| t.parse().ok()).unwrap_or(0);
    cfg.options = Options::new();
    for o in args.iter().skip(3) {
        let (k, v) = o.split_once('=').unwrap();
        if k == "b" {
            cfg.params.bit_rate = v.parse().unwrap()
        } else {
            cfg.options.set(k, v)
        }
    }
    let frame = Frame::Audio(AudioFrame::new(audio, rate));
    for _ in 0..3 {
        let t = std::time::Instant::now();
        let mut enc = (desc.encoder.unwrap())(&cfg).unwrap();
        enc.send_frame(&frame).unwrap();
        enc.flush().unwrap();
        let mut size = 0;
        while let Ok(p) = enc.receive_packet() {
            size += p.data.len();
        }
        println!("{size} bytes, {:.3} s", t.elapsed().as_secs_f64());
    }
}
