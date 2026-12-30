//! Crate level tests: encoder ⇄ decoder round trips, cross-checks against
//! symphonia (dev-dependency) and the system `ffmpeg` / `afconvert` binaries
//! (skipped when absent), hand-built bitstreams covering every Huffman codebook
//! entry and the rarely used syntax elements, and robustness against garbage.

use crate::adts::{adts_header, parse_adts};
use crate::decoder::AacDecoder;
use crate::encoder::AacEncoder;
use crate::huff;
use crate::tables::SWB_LONG;
use fffmpeg_core::bits::BitWriter;
use fffmpeg_core::h26x::aac_make_asc;
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Options, Packet,
    Rational, Registry, SampleFormat,
};
use std::path::PathBuf;
use std::process::Command;

mod he;

// ------------------------------------------------------------------ helpers

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
    /// Uniform in [-1, 1).
    fn f(&mut self) -> f32 {
        self.next() as f32 / 8388608.0 - 1.0
    }
}

fn tool(name: &str) -> Option<PathBuf> {
    for dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"] {
        let p = PathBuf::from(dir).join(name);
        if p.exists() {
            return Some(p);
        }
    }
    let out = Command::new("which").arg(name).output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !s.is_empty()).then(|| PathBuf::from(s))
}

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("fffmpeg-aac-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn f32le(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn deinterleave(x: &[f32], ch: usize) -> Vec<Vec<f32>> {
    (0..ch).map(|c| x.iter().skip(c).step_by(ch).copied().collect()).collect()
}

fn interleave_bytes(planes: &[Vec<f32>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(planes.len() * planes[0].len() * 4);
    for i in 0..planes[0].len() {
        for p in planes {
            out.extend_from_slice(&p[i].to_le_bytes());
        }
    }
    out
}

/// Decode an ADTS file with ffmpeg to planar f32; also returns what it printed.
fn ffmpeg_decode(ffmpeg: &PathBuf, file: &PathBuf, ch: usize) -> (Vec<Vec<f32>>, String) {
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-v", "warning", "-i"])
        .arg(file)
        .args(["-f", "f32le", "-"])
        .output()
        .unwrap();
    let log: String = String::from_utf8_lossy(&out.stderr)
        .lines()
        .filter(|l| !l.contains("Estimating duration from bitrate"))
        .collect::<Vec<_>>()
        .join("\n");
    (deinterleave(&f32le(&out.stdout), ch), log)
}

fn to_adts(sr: u32, ch: usize, frames: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        out.extend_from_slice(&adts_header(sr, ch as u8, f.len()).unwrap());
        out.extend_from_slice(f);
    }
    out
}

fn split_adts(data: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut off = 0;
    while let Some(h) = parse_adts(&data[off..]) {
        if off + h.frame_len > data.len() {
            break;
        }
        frames.push(data[off..off + h.frame_len].to_vec());
        off += h.frame_len;
    }
    frames
}

struct Encoded {
    packets: Vec<Packet>,
    params: CodecParameters,
    short_blocks: u64,
}

impl Encoded {
    fn frames(&self) -> Vec<Vec<u8>> {
        self.packets.iter().map(|p| p.data.clone()).collect()
    }
    fn bits(&self) -> usize {
        self.packets.iter().map(|p| p.data.len() * 8).sum()
    }
}

fn encode_with(
    planes: &[Vec<f32>],
    sr: u32,
    bit_rate: u64,
    opts: &[(&str, &str)],
    chunk: usize,
    tb: Rational,
) -> Encoded {
    let ch = planes.len();
    let mut params = CodecParameters::audio(CodecId::Aac, sr, ch as u16, SampleFormat::F32);
    params.bit_rate = bit_rate;
    let mut cfg = EncoderConfig::new(params, tb);
    for (k, v) in opts {
        cfg.options.set(*k, *v);
    }
    let mut enc = AacEncoder::new(&cfg).unwrap();
    let n = planes[0].len();
    let mut packets = Vec::new();
    let mut pos = 0;
    while pos < n {
        let len = chunk.min(n - pos);
        let mut f = AudioFrame::new(AudioData::F32(planes.iter().map(|p| p[pos..pos + len].to_vec()).collect()), sr);
        f.pts = Some(pos as i64);
        enc.send_frame(&Frame::Audio(f)).unwrap();
        loop {
            match enc.receive_packet() {
                Ok(p) => packets.push(p),
                Err(Error::Again) => break,
                Err(e) => panic!("{e}"),
            }
        }
        pos += len;
    }
    enc.flush().unwrap();
    loop {
        match enc.receive_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    }
    Encoded { packets, params: enc.params().clone(), short_blocks: enc.short_blocks }
}

fn encode(planes: &[Vec<f32>], sr: u32, bit_rate: u64) -> Encoded {
    encode_with(planes, sr, bit_rate, &[], 4096, Rational::new(1, sr as i64))
}

/// Decode raw frames with the native decoder (no padding removal).
fn decode_frames(asc: &[u8], frames: &[Vec<u8>]) -> (Vec<Vec<f32>>, AacDecoder) {
    let mut params = CodecParameters::new(CodecId::Aac);
    params.extradata = asc.to_vec();
    let mut dec = AacDecoder::new(&params, &Options::new()).unwrap();
    let mut out: Vec<Vec<f32>> = Vec::new();
    for f in frames {
        dec.send_packet(&Packet::new(0, f.clone())).unwrap();
        while let Ok(Frame::Audio(a)) = dec.receive_frame() {
            let AudioData::F32(p) = a.data else { panic!("not f32") };
            if out.is_empty() {
                out = vec![Vec::new(); p.len()];
            }
            for (o, c) in out.iter_mut().zip(&p) {
                o.extend_from_slice(c);
            }
        }
    }
    (out, dec)
}

fn symphonia_decode(asc: &[u8], sr: u32, ch: usize, frames: &[Vec<u8>]) -> Vec<Vec<f32>> {
    use symphonia::core::audio::{AudioBufferRef, Signal};
    use symphonia::core::codecs::{CodecParameters as SParams, Decoder as SDecoder, DecoderOptions, CODEC_TYPE_AAC};
    use symphonia::core::formats::Packet as SPacket;
    let mut p = SParams::new();
    p.for_codec(CODEC_TYPE_AAC).with_sample_rate(sr).with_extra_data(asc.to_vec().into_boxed_slice());
    let mut d = symphonia::default::codecs::AacDecoder::try_new(&p, &DecoderOptions::default()).unwrap();
    let mut out = vec![Vec::new(); ch];
    for (i, f) in frames.iter().enumerate() {
        let pkt = SPacket::new_from_slice(0, i as u64 * 1024, 1024, f);
        match d.decode(&pkt).unwrap() {
            AudioBufferRef::F32(b) => {
                for (c, o) in out.iter_mut().enumerate() {
                    o.extend_from_slice(b.chan(c));
                }
            }
            _ => panic!("unexpected symphonia sample format"),
        }
    }
    out
}

/// SNR in dB of `test` against `reference`, where `test` lags by `delay` samples.
fn snr(reference: &[f32], test: &[f32], delay: usize) -> f64 {
    let n = reference.len().min(test.len().saturating_sub(delay));
    assert!(n > 0, "nothing to compare");
    let (mut s, mut e) = (0.0f64, 0.0f64);
    for i in 0..n {
        let (a, b) = (reference[i] as f64, test[i + delay] as f64);
        s += a * a;
        e += (a - b) * (a - b);
    }
    if e == 0.0 {
        return 200.0;
    }
    10.0 * (s / e).log10()
}

/// Worst per-block (1024 samples) agreement between two decodes, in dB.
fn worst_block_snr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = f64::MAX;
    for (x, y) in a.chunks(1024).zip(b.chunks(1024)) {
        let s: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
        let e: f64 = x.iter().zip(y).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum();
        if s > 1e-12 {
            worst = worst.min(if e == 0.0 { 200.0 } else { 10.0 * (s / e).log10() });
        } else {
            assert!(e < 1e-10, "noise in a silent block");
        }
    }
    worst
}

fn tone_signal(sr: u32, secs: f32, ch: usize) -> Vec<Vec<f32>> {
    let n = (sr as f32 * secs) as usize;
    (0..ch)
        .map(|c| {
            (0..n)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    let w = 2.0 * std::f32::consts::PI * t;
                    0.25 * (w * (220.0 + 110.0 * c as f32)).sin()
                        + 0.15 * (w * 1330.0).sin() * (0.6 + 0.4 * (w * 0.7).sin())
                        + 0.05 * (w * 3520.0 + c as f32).sin()
                })
                .collect()
        })
        .collect()
}

fn noise_signal(sr: u32, secs: f32, ch: usize, seed: u32) -> Vec<Vec<f32>> {
    let n = (sr as f32 * secs) as usize;
    (0..ch)
        .map(|c| {
            let mut r = Lcg(seed + 77 * c as u32);
            // one-pole low-passed noise: a pink-ish spectrum
            let mut y = 0.0f32;
            (0..n)
                .map(|_| {
                    y = 0.9 * y + 0.1 * r.f();
                    1.5 * y
                })
                .collect()
        })
        .collect()
}

/// Sharp noise bursts over a quiet tone ("castanets").
fn click_signal(sr: u32, secs: f32, ch: usize) -> Vec<Vec<f32>> {
    let n = (sr as f32 * secs) as usize;
    let period = (sr as f32 * 0.21) as usize;
    (0..ch)
        .map(|c| {
            let mut r = Lcg(5 + c as u32);
            (0..n)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    let since = (i + 400) % period;
                    let env = if i > period { (-(since as f32) / (0.003 * sr as f32)).exp() } else { 0.0 };
                    0.02 * (2.0 * std::f32::consts::PI * 500.0 * t).sin() + 0.7 * env * r.f()
                })
                .collect()
        })
        .collect()
}

fn mix(a: &[Vec<f32>], b: &[Vec<f32>], gain_b: f32) -> Vec<Vec<f32>> {
    a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + gain_b * q).collect()).collect()
}

// ------------------------------------------------------------------ registry

#[test]
fn registers_encoder_and_decoder() {
    let mut reg = Registry::new();
    crate::register(&mut reg);
    let enc = reg.encoder(CodecId::Aac).unwrap();
    assert_eq!((enc.name, enc.priority), ("aac", 0));
    assert_eq!(enc.sample_fmts, &[SampleFormat::F32]);
    assert!(enc.sample_rates.contains(&44100) && enc.sample_rates.contains(&8000) && enc.sample_rates.contains(&96000));
    assert_eq!(enc.max_channels, 6);
    let dec = reg.decoder(CodecId::Aac).unwrap();
    assert_eq!((dec.name, dec.priority), ("aac", 6));
    // both factories work through the registry types
    let cfg =
        EncoderConfig::new(CodecParameters::audio(CodecId::Aac, 48000, 2, SampleFormat::F32), Rational::new(1, 48000));
    let e = (enc.encoder.unwrap())(&cfg).unwrap();
    assert_eq!(e.params().extradata, aac_make_asc(2, 48000, 2));
    assert_eq!(e.params().initial_padding, 1024);
    assert_eq!(e.params().frame_size, 1024);
    let mut p = CodecParameters::new(CodecId::Aac);
    p.extradata = e.params().extradata.clone();
    assert!(reg.make_decoder(&p, &Options::new()).is_ok());
}

#[test]
fn rejects_unsupported_configurations() {
    let tb = Rational::new(1, 44100);
    let bad_rate = EncoderConfig::new(CodecParameters::audio(CodecId::Aac, 44000, 2, SampleFormat::F32), tb);
    assert!(matches!(AacEncoder::new(&bad_rate), Err(Error::InvalidArgument(_))));
    let bad_ch = EncoderConfig::new(CodecParameters::audio(CodecId::Aac, 44100, 7, SampleFormat::F32), tb);
    assert!(matches!(AacEncoder::new(&bad_ch), Err(Error::InvalidArgument(_))));
    let none = EncoderConfig::new(CodecParameters::audio(CodecId::Aac, 44100, 0, SampleFormat::F32), tb);
    assert!(AacEncoder::new(&none).is_err());
}

// ------------------------------------------------------------------ encoder

#[test]
fn packet_timing_and_padding() {
    let sr = 44100;
    let x = tone_signal(sr, 0.5, 2); // 22050 samples
    let n = x[0].len();
    let e = encode(&x, sr, 128_000);
    // ceil(n / 1024) blocks plus the one that flushes the overlap
    assert_eq!(e.packets.len(), n.div_ceil(1024) + 1);
    for (k, p) in e.packets.iter().enumerate() {
        assert_eq!(p.pts, Some(k as i64 * 1024 - 1024));
        assert_eq!(p.dts, p.pts);
        // the last one says how much of it is sound, as ffmpeg's encoder does
        let last = k + 1 == e.packets.len();
        assert_eq!(p.duration, if last { n as i64 % 1024 } else { 1024 });
        assert_eq!(p.time_base, Rational::new(1, sr as i64));
        assert!(p.key);
        assert!(!p.data.is_empty() && p.data.len() * 8 <= 6144 * 2);
    }
    // a millisecond time base
    let e = encode_with(&x, sr, 128_000, &[], 1000, Rational::new(1, 1000));
    assert_eq!(e.packets[0].pts, Some(-23));
    assert_eq!(e.packets[1].pts, Some(0));
    let last = e.packets.last().unwrap();
    assert_eq!(last.pts.unwrap() + last.duration, (n as i64 * 1000 + 22050) / 44100);
    assert_eq!(last.time_base, Rational::new(1, 1000));
}

#[test]
fn output_is_independent_of_input_chunking() {
    let sr = 48000;
    let x = mix(&tone_signal(sr, 1.0, 2), &click_signal(sr, 1.0, 2), 0.5);
    let a = encode_with(&x, sr, 128_000, &[], 1024, Rational::new(1, sr as i64));
    let b = encode_with(&x, sr, 128_000, &[], 333, Rational::new(1, sr as i64));
    let c = encode_with(&x, sr, 128_000, &[], 48000, Rational::new(1, sr as i64));
    assert_eq!(a.frames(), b.frames());
    assert_eq!(a.frames(), c.frames());
}

#[test]
fn short_and_empty_inputs() {
    // nothing at all
    let cfg =
        EncoderConfig::new(CodecParameters::audio(CodecId::Aac, 44100, 1, SampleFormat::F32), Rational::new(1, 44100));
    let mut enc = AacEncoder::new(&cfg).unwrap();
    enc.flush().unwrap();
    assert!(matches!(enc.receive_packet(), Err(Error::Eof)));
    // a handful of samples still comes out completely
    let x = vec![(0..100).map(|i| 0.5 * (i as f32 * 0.3).sin()).collect::<Vec<f32>>()];
    let e = encode(&x, 44100, 64_000);
    assert_eq!(e.packets.len(), 2);
    let (y, _) = decode_frames(&e.params.extradata, &e.frames());
    assert_eq!(y[0].len(), 2048);
    assert!(snr(&x[0], &y[0], 1024) > 20.0);
    // other sample formats are converted
    let mut enc = AacEncoder::new(&cfg).unwrap();
    let f = AudioFrame::new(AudioData::S16(vec![vec![1000i16; 3000]]), 44100);
    enc.send_frame(&Frame::Audio(f)).unwrap();
    enc.flush().unwrap();
    let mut n = 0;
    while enc.receive_packet().is_ok() {
        n += 1;
    }
    assert_eq!(n, 4);
    // wrong channel count is an error, not a panic
    let mut enc = AacEncoder::new(&cfg).unwrap();
    let f = AudioFrame::new(AudioData::F32(vec![vec![0.0; 10]; 2]), 44100);
    assert!(enc.send_frame(&Frame::Audio(f)).is_err());
}

#[test]
fn round_trip_quality_stereo_128k() {
    let sr = 44100;
    let tone = tone_signal(sr, 4.0, 2);
    let noise = noise_signal(sr, 4.0, 2, 1);
    let clicks = click_signal(sr, 4.0, 2);
    let music = mix(&mix(&tone, &noise, 0.2), &clicks, 0.5);
    for (name, x, min_snr) in [("tone", &tone, 35.0), ("noise", &noise, 10.0), ("music", &music, 12.0)] {
        let e = encode(x, sr, 128_000);
        let (y, dec) = decode_frames(&e.params.extradata, &e.frames());
        assert_eq!(y.len(), 2);
        assert_eq!(dec.stats.frames as usize, e.packets.len());
        for c in 0..2 {
            let s = snr(&x[c], &y[c], 1024);
            assert!(s > min_snr, "{name} ch{c}: snr {s:.1} dB");
        }
    }
}

#[test]
fn transients_switch_to_short_blocks_and_limit_pre_echo() {
    let sr = 44100;
    let x = click_signal(sr, 4.0, 1);
    let e = encode(&x, sr, 96_000);
    assert!(e.short_blocks >= 15, "short blocks: {}", e.short_blocks);
    let (y, dec) = decode_frames(&e.params.extradata, &e.frames());
    assert_eq!(dec.stats.short_blocks, e.short_blocks);
    // Between 7 and 16 ms before each burst (outside the short window that holds the
    // onset) the error stays at the level of the quiet passage, far below the burst.
    let period = (sr as f32 * 0.21) as usize;
    let mut pre = 0.0f64;
    let mut cnt = 0;
    let mut k = 2 * period - 400;
    while k + 400 < x[0].len() {
        for i in k - 700..k - 300 {
            let d = (x[0][i] - y[0][i + 1024]) as f64;
            pre += d * d;
            cnt += 1;
        }
        k += period;
    }
    let pre_db = 10.0 * (pre / cnt as f64).log10();
    assert!(pre_db < -60.0, "pre-echo level {pre_db:.1} dBFS");
    // a stationary signal never switches
    let e = encode(&tone_signal(sr, 2.0, 1), sr, 96_000);
    assert!(e.short_blocks <= 1, "short blocks on a stationary tone: {}", e.short_blocks);
}

/// At 8 to 16 kHz a block lasts 64 to 256 ms: its noise must not fill the silence after a sound.
#[test]
fn low_rates_keep_the_silence_after_a_sound() {
    for (sr, rate, limit) in [(8000u32, 32_000u64, -70.0), (11025, 32_000, -75.0), (16000, 48_000, -85.0)] {
        // 0.3 s of three tones that end within 30 ms, then 0.3 s of nothing
        let period = (sr as f32 * 0.6) as usize;
        let x: Vec<f32> = (0..period * 10)
            .map(|i| {
                let (t, at) = (i as f32 / sr as f32, (i % period) as f32 / sr as f32);
                let level = (at / 0.01).min(1.0) * 10f32.powf(-((at - 0.27) / 0.03).max(0.0) * 3.0);
                let tone = |f: f32| (std::f32::consts::TAU * f * t).sin();
                0.2 * level * (tone(180.0) + tone(700.0) + 0.5 * tone(2100.0))
            })
            .collect();
        let e = encode(&[x.clone()], sr, rate);
        assert!(e.packets.iter().all(|p| p.data.len() * 8 <= 6144));
        let (y, dec) = decode_frames(&e.params.extradata, &e.frames());
        assert!(dec.stats.tns_filters > 0, "{sr}: no noise shaping");
        // the tenth of a second after the end
        let (mut noise, mut n) = (0.0f64, 0);
        for k in 1..9 {
            let from = k * period + (sr as f32 * 0.32) as usize;
            for i in from..from + sr as usize / 10 {
                noise += ((x[i] - y[0][i + 1024]) as f64).powi(2);
                n += 1;
            }
        }
        let level = 10.0 * (noise / n as f64).log10();
        assert!(level < limit, "{sr}: noise after the sound {level:.1} dBFS");
    }
}

/// A tone with the rounding noise of 16 bits: the bits belong to the tone, not to that noise. And
/// without a bit rate only those are spent that improve anything.
#[test]
fn low_rates_do_not_spend_bits_on_rounding_noise() {
    for sr in [8000u32, 11025, 16000] {
        let x: Vec<f32> = (0..sr * 8)
            // (in f64: the phase has to be exact)
            .map(|i| std::f64::consts::TAU * 440.0 * i as f64 / sr as f64)
            .map(|phase| ((0.125 * phase.sin() * 32768.0).round() / 32768.0) as f32)
            .collect();
        let coded = |rate: u64| {
            let e = encode(&[x.clone()], sr, rate);
            let (y, _) = decode_frames(&e.params.extradata, &e.frames());
            let from = sr as usize;
            let kbps = e.bits() as f64 * sr as f64 / (e.packets.len() * 1024) as f64 / 1000.0;
            (snr(&x[from..7 * from], &y[0][from..8 * from], 1024), kbps)
        };
        let (full, _) = coded(32_000);
        assert!(full > 60.0, "{sr}: {full:.1} dB at 32 kb/s");
        let (by_default, kbps) = coded(0);
        assert!(by_default > 35.0 && kbps < 30.0, "{sr}: {by_default:.1} dB at {kbps:.1} kb/s");
    }
}

/// Two equal channels need the bits of one where nobody asked for a bit rate.
#[test]
fn equal_channels_cost_like_one_at_low_rates() {
    for sr in [8000u32, 11025, 16000] {
        let x = mix(&tone_signal(sr, 6.0, 1), &noise_signal(sr, 6.0, 1, 5), 0.3);
        let one = encode(&x, sr, 0);
        let two = encode(&[x[0].clone(), x[0].clone()], sr, 0);
        assert!((two.bits() as f64) < 1.1 * one.bits() as f64, "{sr}: {} and {} bits", one.bits(), two.bits());
        let (y, _) = decode_frames(&one.params.extradata, &one.frames());
        let (z, _) = decode_frames(&two.params.extradata, &two.frames());
        let (mono, stereo) = (snr(&x[0], &y[0], 1024), snr(&x[0], &z[0], 1024));
        assert!(stereo > mono - 1.0, "{sr}: {stereo:.1} dB, one channel {mono:.1} dB");
    }
}

/// The bandwidth for a low bit rate does not cut off a sound that has all its energy above it.
#[test]
fn a_high_tone_is_kept_at_a_low_bit_rate() {
    let sr = 44100;
    let x: Vec<f32> =
        (0..sr * 3).map(|i| 0.3 * (std::f64::consts::TAU * 17_000.0 * i as f64 / sr as f64).sin() as f32).collect();
    let e = encode(&[x.clone(), x.clone()], sr, 64_000);
    let (y, _) = decode_frames(&e.params.extradata, &e.frames());
    let level = snr(&x, &y[0], 1024);
    assert!(level > 40.0, "{level:.1} dB");
}

/// Clicks with silence between them: their noise is shaped in time and they get the saved bits.
#[test]
fn clicks_are_coded_well_above_22_khz() {
    let sr = 44100;
    let period = sr as usize / 4;
    let burst = noise_signal(sr, 3.0, 1, 11);
    let x: Vec<f32> =
        burst[0].iter().enumerate().map(|(i, v)| v * 10f32.powf(-((i % period) as f32) / (0.02 * sr as f32))).collect();
    let e = encode(&[x.clone()], sr, 64_000);
    assert!(e.packets.iter().all(|p| p.data.len() * 8 <= 6144));
    let (y, dec) = decode_frames(&e.params.extradata, &e.frames());
    assert!(dec.stats.tns_filters > 0);
    let level = snr(&x, &y[0], 1024);
    eprintln!("clicks: {level:.1} dB");
    assert!(level > 12.0, "{level:.1} dB");
}

#[test]
fn bit_rate_is_met_and_frames_respect_the_limit() {
    let sr = 44100;
    let x = mix(&tone_signal(sr, 30.0, 2), &noise_signal(sr, 30.0, 2, 9), 0.3);
    for rate in [64_000u64, 128_000, 256_000] {
        let e = encode(&x, sr, rate);
        let secs = e.packets.len() as f64 * 1024.0 / sr as f64;
        let actual = e.bits() as f64 / secs;
        let dev = (actual - rate as f64) / rate as f64;
        assert!(dev.abs() < 0.03, "{rate}: got {actual:.0} b/s ({:+.2} %)", dev * 100.0);
        assert!(e.packets.iter().all(|p| p.data.len() * 8 <= 6144 * 2));
        assert_eq!(e.params.bit_rate, rate);
    }
    // an absurdly high request is clamped to what the frame size limit allows
    let e = encode(&x[..1], sr, 2_000_000);
    assert!(e.packets.iter().all(|p| p.data.len() * 8 <= 6144));
    assert!(e.params.bit_rate < 6144 * 44100 / 1024);
}

#[test]
fn quality_grows_with_bit_rate_and_vbr_quality() {
    let sr = 48000;
    let x = mix(&tone_signal(sr, 3.0, 2), &noise_signal(sr, 3.0, 2, 4), 0.25);
    let mut last = 0.0;
    for rate in [48_000u64, 96_000, 160_000, 256_000] {
        let e = encode(&x, sr, rate);
        let (y, _) = decode_frames(&e.params.extradata, &e.frames());
        let s = snr(&x[0], &y[0], 1024);
        assert!(s > last + 1.0, "{rate}: {s:.1} dB after {last:.1} dB");
        last = s;
    }
    let mut last_bits = 0;
    let mut last_snr = 0.0;
    for q in ["0.3", "1", "3"] {
        let e = encode_with(&x, sr, 0, &[("q", q)], 4096, Rational::new(1, sr as i64));
        let (y, _) = decode_frames(&e.params.extradata, &e.frames());
        let s = snr(&x[0], &y[0], 1024);
        assert!(e.bits() > last_bits && s > last_snr, "q={q}: {} bits, {s:.1} dB", e.bits());
        assert!(e.packets.iter().all(|p| p.data.len() * 8 <= 6144 * 2));
        last_bits = e.bits();
        last_snr = s;
    }
    assert!(AacEncoder::new(&{
        let mut c =
            EncoderConfig::new(CodecParameters::audio(CodecId::Aac, sr, 2, SampleFormat::F32), Rational::new(1, 48000));
        c.options.set("q", "-1");
        c
    })
    .is_err());
}

#[test]
fn mid_side_coding_helps_correlated_stereo() {
    let sr = 44100;
    let m = noise_signal(sr, 3.0, 1, 21);
    let side = noise_signal(sr, 3.0, 1, 22);
    // nearly mono: the side signal is 30 dB down
    let l: Vec<f32> = m[0].iter().zip(&side[0]).map(|(a, b)| a + 0.03 * b).collect();
    let r: Vec<f32> = m[0].iter().zip(&side[0]).map(|(a, b)| a - 0.03 * b).collect();
    let x = vec![l, r];
    let e = encode(&x, sr, 96_000);
    let (y, dec) = decode_frames(&e.params.extradata, &e.frames());
    assert!(dec.stats.ms_bands > 1000, "ms bands {}", dec.stats.ms_bands);
    let s = snr(&x[0], &y[0], 1024);
    // the same material as two independent channels gets far less quality per bit
    let ind = vec![m[0].clone(), side[0].clone()];
    let e2 = encode(&ind, sr, 96_000);
    let (y2, _) = decode_frames(&e2.params.extradata, &e2.frames());
    let s2 = snr(&ind[0], &y2[0], 1024);
    assert!(s > s2 + 3.0, "correlated {s:.1} dB vs independent {s2:.1} dB");
}

#[test]
fn all_sample_rates_round_trip() {
    for &sr in &crate::SAMPLE_RATES {
        for ch in [1usize, 2] {
            let x = mix(&tone_signal(sr, 1.0, ch), &noise_signal(sr, 1.0, ch, 3), 0.1);
            let e = encode(&x, sr, 0);
            assert_eq!(e.params.extradata, aac_make_asc(2, sr, ch as u8));
            let (y, _) = decode_frames(&e.params.extradata, &e.frames());
            for c in 0..ch {
                let s = snr(&x[c], &y[c], 1024);
                assert!(s > 18.0, "{sr} Hz {ch} ch: snr {s:.1} dB");
            }
        }
    }
}

#[test]
fn multichannel_layouts_keep_channel_identity() {
    let sr = 48000;
    for ch in 3..=6usize {
        // a different tone per channel; the LFE (index 3 of 5.1) gets a low one
        let n = sr as usize;
        let x: Vec<Vec<f32>> = (0..ch)
            .map(|c| {
                let f = if ch == 6 && c == 3 { 60.0 } else { 300.0 + 170.0 * c as f32 };
                (0..n).map(|i| 0.4 * (2.0 * std::f32::consts::PI * f * i as f32 / sr as f32).sin()).collect()
            })
            .collect();
        let e = encode(&x, sr, 0);
        assert_eq!(e.params.extradata, aac_make_asc(2, sr, ch as u8));
        assert!(e.packets.iter().all(|p| p.data.len() * 8 <= 6144 * ch));
        let (y, _) = decode_frames(&e.params.extradata, &e.frames());
        assert_eq!(y.len(), ch);
        for c in 0..ch {
            let s = snr(&x[c], &y[c], 1024);
            assert!(s > 30.0, "{ch} channels, channel {c}: snr {s:.1} dB");
        }
    }
}

#[test]
fn hostile_sample_values_do_not_break_the_encoder() {
    let sr = 44100;
    let mut x = tone_signal(sr, 0.5, 2);
    x[0][100] = f32::NAN;
    x[1][5000] = f32::INFINITY;
    x[0][9000] = -f32::INFINITY;
    for v in x[1][12000..12100].iter_mut() {
        *v = 1.0e30;
    }
    let e = encode(&x, sr, 128_000);
    let (y, _) = decode_frames(&e.params.extradata, &e.frames());
    assert!(y.iter().all(|c| c.iter().all(|v| v.is_finite())));
    // digital silence costs next to nothing and decodes to silence
    let z = vec![vec![0.0f32; 20000]; 2];
    let e = encode(&z, sr, 128_000);
    assert!(e.bits() < e.packets.len() * 64);
    let (y, _) = decode_frames(&e.params.extradata, &e.frames());
    assert!(y.iter().all(|c| c.iter().all(|&v| v == 0.0)));
    // full-scale square wave and clipping-level noise
    let sq: Vec<f32> = (0..30000).map(|i| if (i / 50) % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let mut r = Lcg(3);
    let loud: Vec<f32> = (0..30000).map(|_| 4.0 * r.f()).collect();
    for (sig, min_snr) in [(sq, 10.0), (loud, 0.5)] {
        let e = encode(&[sig.clone()], sr, 32_000);
        assert!(e.packets.iter().all(|p| p.data.len() * 8 <= 6144));
        let (y, _) = decode_frames(&e.params.extradata, &e.frames());
        let s = snr(&sig, &y[0], 1024);
        assert!(s > min_snr, "snr {s:.1} dB");
    }
}

// ------------------------------------------------------------------ decoder

#[test]
fn decoder_timestamps_and_padding_removal() {
    let sr = 44100;
    let x = tone_signal(sr, 0.3, 2);
    let e = encode(&x, sr, 128_000);
    let mut params = e.params.clone();
    let mut dec = AacDecoder::new(&params, &Options::new()).unwrap();
    let mut out = vec![Vec::new(); 2];
    let mut expect_pts = 0;
    for p in &e.packets {
        dec.send_packet(p).unwrap();
        loop {
            match dec.receive_frame() {
                Ok(Frame::Audio(a)) => {
                    assert_eq!(a.pts, Some(expect_pts));
                    assert_eq!(a.time_base, Rational::new(1, sr as i64));
                    assert_eq!(a.sample_rate, sr);
                    expect_pts += a.samples() as i64;
                    let AudioData::F32(pl) = a.data else { panic!() };
                    for (o, c) in out.iter_mut().zip(&pl) {
                        o.extend_from_slice(c);
                    }
                }
                Ok(_) => panic!(),
                Err(Error::Again) => break,
                Err(e) => panic!("{e}"),
            }
        }
    }
    dec.flush().unwrap();
    assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
    // the priming samples are gone: output lines up with the input
    assert_eq!(out[0].len(), e.packets.len() * 1024 - 1024);
    assert!(snr(&x[0], &out[0], 0) > 35.0);
    // after a seek back to the start the padding is dropped again
    dec.reset();
    dec.send_packet(&e.packets[0]).unwrap();
    assert!(matches!(dec.receive_frame(), Err(Error::Again)));
    dec.send_packet(&e.packets[1]).unwrap();
    let f = dec.receive_frame().unwrap().into_audio().unwrap();
    assert_eq!(f.pts, Some(0));
    // ADTS framed packets work without extradata, several frames per packet too
    params.extradata.clear();
    params.initial_padding = 0;
    let mut dec = AacDecoder::new(&params, &Options::new()).unwrap();
    let adts = to_adts(sr, 2, &e.frames());
    let mut pkt = Packet::new(0, adts);
    pkt.pts = Some(500);
    pkt.time_base = Rational::new(1, sr as i64);
    dec.send_packet(&pkt).unwrap();
    let mut n = 0;
    let mut pts = 500;
    while let Ok(Frame::Audio(a)) = dec.receive_frame() {
        assert_eq!(a.pts, Some(pts));
        pts += 1024;
        n += 1;
    }
    assert_eq!(n, e.packets.len());
}

#[test]
fn symphonia_decodes_our_streams_identically() {
    for (sr, ch, rate) in [(44100u32, 2usize, 128_000u64), (48000, 1, 64_000), (22050, 2, 48_000), (32000, 2, 160_000)]
    {
        let x =
            mix(&mix(&tone_signal(sr, 2.0, ch), &noise_signal(sr, 2.0, ch, 8), 0.2), &click_signal(sr, 2.0, ch), 0.6);
        let e = encode(&x, sr, rate);
        assert!(e.short_blocks > 0);
        let (ours, _) = decode_frames(&e.params.extradata, &e.frames());
        let theirs = symphonia_decode(&e.params.extradata, sr, ch, &e.frames());
        for c in 0..ch {
            assert_eq!(ours[c].len(), theirs[c].len());
            let s = snr(&theirs[c], &ours[c], 0);
            assert!(s > 90.0, "{sr}/{ch}: decoders agree to only {s:.1} dB");
            assert!(snr(&x[c], &theirs[c], 1024) > 12.0);
        }
    }
}

// ---- hand-built bitstreams

#[derive(Clone)]
struct Band {
    cb: u8,
    sf: i32,
    q: Vec<i16>,
}

/// A long-window SCE frame from explicit band contents. `gg` is the global gain
/// (the predictor of the first scalefactor).
fn build_long_frame(
    sr_idx: usize,
    bands: &[Band],
    gg: i32,
    pulses: Option<(usize, &[(u8, u8)])>,
    extra: &[u8],
) -> Vec<u8> {
    let swb = SWB_LONG[sr_idx];
    let mut w = BitWriter::new();
    match extra {
        [] => {}
        // a data stream element with byte alignment, then a fill element
        bytes => {
            w.put(3, 4);
            w.put(4, 3);
            w.put(1, 1);
            if bytes.len() >= 255 {
                w.put(8, 255);
                w.put(8, bytes.len() as u32 - 255);
            } else {
                w.put(8, bytes.len() as u32);
            }
            w.align();
            w.put_bytes(bytes);
            w.put(3, 6);
            w.put(4, 3);
            w.put(24, 0x00_12_34);
        }
    }
    w.put(3, 0); // SCE
    w.put(4, 0);
    w.put(8, gg as u32);
    w.put(1, 0);
    w.put(2, 0); // only long
    w.put(1, 0); // sine
    w.put(6, bands.len() as u32);
    w.put(1, 0);
    let mut b = 0;
    while b < bands.len() {
        let mut e = b + 1;
        while e < bands.len() && bands[e].cb == bands[b].cb {
            e += 1;
        }
        w.put(4, bands[b].cb as u32);
        let mut len = (e - b) as u32;
        while len >= 31 {
            w.put(5, 31);
            len -= 31;
        }
        w.put(5, len);
        b = e;
    }
    let mut last = gg;
    for band in bands {
        if band.cb != 0 {
            huff::put_sf(&mut w, band.sf - last);
            last = band.sf;
        }
    }
    match pulses {
        Some((start, list)) => {
            w.put(1, 1);
            w.put(2, list.len() as u32 - 1);
            w.put(6, start as u32);
            for &(off, amp) in list {
                w.put(5, off as u32);
                w.put(4, amp as u32);
            }
        }
        None => w.put(1, 0),
    }
    w.put(2, 0); // no TNS, no gain control
    for (i, band) in bands.iter().enumerate() {
        assert_eq!(band.q.len(), (swb[i + 1] - swb[i]) as usize);
        if band.cb != 0 {
            huff::put_spectrum(&mut w, band.cb, &band.q);
        }
    }
    w.put(3, 7);
    w.finish()
}

fn silent_frame() -> Vec<u8> {
    build_long_frame(4, &[], 100, None, &[])
}

/// Every index of every spectral codebook, as tuples of values.
fn all_entries(cb: u8) -> Vec<Vec<i16>> {
    let mut v = Vec::new();
    match cb {
        1 | 2 => {
            for i in 0..81i16 {
                v.push(vec![i / 27 - 1, (i / 9) % 3 - 1, (i / 3) % 3 - 1, i % 3 - 1]);
            }
        }
        3 | 4 => {
            // all magnitudes, and for each every sign combination
            for i in 0..81i16 {
                let m = [i / 27, (i / 9) % 3, (i / 3) % 3, i % 3];
                for signs in 0..16 {
                    let t: Vec<i16> = (0..4).map(|k| if signs >> k & 1 == 1 { -m[k] } else { m[k] }).collect();
                    if !v.contains(&t) {
                        v.push(t);
                    }
                }
            }
        }
        5 | 6 => {
            for i in 0..81i16 {
                v.push(vec![i / 9 - 4, i % 9 - 4]);
            }
        }
        _ => {
            let m = match cb {
                7 | 8 => 8i16,
                9 | 10 => 13,
                _ => 17,
            };
            for a in 0..m {
                for b in 0..m {
                    for signs in 0..4 {
                        let t = vec![if signs & 1 == 1 { -a } else { a }, if signs & 2 == 2 { -b } else { b }];
                        if !v.contains(&t) {
                            v.push(t);
                        }
                    }
                }
            }
        }
    }
    v
}

/// Frames (each followed by two silent ones) that together use every codebook
/// entry, every escape length and every scalefactor delta.
fn exhaustive_frames() -> (Vec<Vec<u8>>, Vec<(Vec<Band>, i32)>) {
    let sr_idx = 4;
    let swb = SWB_LONG[sr_idx];
    let nb = swb.len() - 1;
    let mut frames = Vec::new();
    let mut layouts = Vec::new();
    let mut push = |bands: Vec<Band>, gg: i32| {
        frames.push(build_long_frame(sr_idx, &bands, gg, None, &[]));
        frames.push(silent_frame());
        frames.push(silent_frame());
        layouts.push((bands, gg));
    };
    // 1. all entries of all books; values below 16 at a fixed scalefactor
    for cb in 1..=11u8 {
        let entries = all_entries(cb);
        let mut it = entries.iter().peekable();
        while it.peek().is_some() {
            let mut bands = Vec::new();
            for b in 0..nb {
                let width = (swb[b + 1] - swb[b]) as usize;
                let mut q = Vec::with_capacity(width);
                while q.len() < width {
                    match it.next() {
                        Some(t) => q.extend_from_slice(t),
                        None => q.resize(width, 0),
                    }
                }
                bands.push(Band { cb, sf: 110, q });
            }
            push(bands, 110);
        }
    }
    // 2. escape sequences: every prefix length with its smallest, largest and some
    //    middle values, both signs, in either position of the pair
    let mut r = Lcg(1234);
    for n in 0..=8u32 {
        let lo = 1i32 << (n + 4);
        let hi = (lo * 2 - 1).min(8191);
        let mut vals = vec![lo, hi, lo + 1, hi - 1];
        for _ in 0..40 {
            vals.push(lo + (r.next() as i32 % (hi - lo + 1)));
        }
        // keep the output level comparable across prefix lengths
        let sf = 100 - (16.0 / 3.0 * (lo as f32 / 16.0).log2()).round() as i32;
        let mut it = vals.iter().cycle();
        let mut bands = Vec::new();
        for b in 0..nb {
            let width = (swb[b + 1] - swb[b]) as usize;
            let mut q = Vec::new();
            for k in 0..width / 2 {
                let v = *it.next().unwrap() as i16;
                let small = (r.next() % 17) as i16;
                let s1 = if r.next() & 1 == 0 { 1 } else { -1 };
                let s2 = if r.next() & 1 == 0 { 1 } else { -1 };
                match k % 3 {
                    0 => q.extend_from_slice(&[s1 * v, s2 * small]),
                    1 => q.extend_from_slice(&[s1 * small, s2 * v]),
                    _ => q.extend_from_slice(&[s1 * v, s2 * *it.next().unwrap() as i16]),
                }
            }
            bands.push(Band { cb: 11, sf, q });
        }
        push(bands, sf);
    }
    // 3. every scalefactor delta from -60 to +60; the quantised value shrinks as
    //    the scalefactor grows so that all bands stay equally loud
    let mut deltas = Vec::new();
    for d in 1..=60 {
        deltas.push(d);
        deltas.push(-d);
        deltas.push(0);
    }
    let mut it = deltas.iter();
    let mut sf = 100;
    let mut more = true;
    while more {
        let gg = sf;
        let mut bands = Vec::new();
        for b in 0..nb {
            let width = (swb[b + 1] - swb[b]) as usize;
            match it.next() {
                Some(d) => sf += d,
                None => more = false,
            }
            let v = (2f32.powf(-0.1875 * (sf - 160) as f32)).round().max(1.0) as i16;
            let q = (0..width)
                .map(|k| {
                    if k % 4 == 0 {
                        v
                    } else if k % 4 == 2 {
                        -v
                    } else {
                        0
                    }
                })
                .collect();
            bands.push(Band { cb: 11, sf, q });
        }
        push(bands, gg);
    }
    (frames, layouts)
}

#[test]
fn every_codebook_entry_round_trips_through_three_decoders() {
    let sr = 44100;
    let asc = aac_make_asc(2, sr, 1);
    let (frames, layouts) = exhaustive_frames();
    let swb = SWB_LONG[4];
    // native decoder: the quantised values and scalefactors come back exactly
    let mut params = CodecParameters::new(CodecId::Aac);
    params.extradata = asc.clone();
    let mut dec = AacDecoder::new(&params, &Options::new()).unwrap();
    let mut ours = Vec::new();
    let mut seen_deltas = [false; 121];
    for (i, f) in frames.iter().enumerate() {
        dec.send_packet(&Packet::new(0, f.clone())).unwrap();
        let a = dec.receive_frame().unwrap().into_audio().unwrap();
        let AudioData::F32(p) = a.data else { panic!() };
        ours.extend_from_slice(&p[0]);
        if i % 3 == 0 {
            let (bands, gg) = &layouts[i / 3];
            let (quant, cb, sf) = dec.debug_channel(0);
            let mut last = Some(*gg);
            for (b, band) in bands.iter().enumerate() {
                assert_eq!(cb[b], band.cb);
                assert_eq!(sf[b] as i32, band.sf);
                let got: Vec<i16> = quant[swb[b] as usize..swb[b + 1] as usize].iter().map(|&v| v as i16).collect();
                assert_eq!(got, band.q, "frame {i} band {b}");
                if let Some(l) = last {
                    seen_deltas[(band.sf - l + 60) as usize] = true;
                }
                last = Some(band.sf);
            }
        }
    }
    assert!(seen_deltas.iter().all(|&s| s), "not every scalefactor delta was exercised");
    assert!(ours.iter().all(|v| v.is_finite()));
    // symphonia
    let theirs = symphonia_decode(&asc, sr, 1, &frames);
    let s = worst_block_snr(&theirs[0], &ours);
    assert!(s > 100.0, "symphonia agrees to only {s:.1} dB in the worst block");
    // ffmpeg
    if let Some(ffmpeg) = tool("ffmpeg") {
        let dir = TempDir::new("books");
        let file = dir.path("books.aac");
        std::fs::write(&file, to_adts(sr, 1, &frames)).unwrap();
        let (pcm, log) = ffmpeg_decode(&ffmpeg, &file, 1);
        assert!(log.is_empty(), "ffmpeg complained: {log}");
        assert_eq!(pcm[0].len(), ours.len());
        let s = worst_block_snr(&pcm[0], &ours);
        assert!(s > 100.0, "ffmpeg agrees to only {s:.1} dB in the worst block");
    } else {
        eprintln!("ffmpeg not found: skipping that part");
    }
}

#[test]
fn pulse_data_and_auxiliary_elements() {
    let sr = 44100;
    let asc = aac_make_asc(2, sr, 1);
    let swb = SWB_LONG[4];
    let mut r = Lcg(77);
    let mut frames = Vec::new();
    let mut expected = Vec::new();
    for variant in 0..12 {
        let nb = 30;
        let bands: Vec<Band> = (0..nb)
            .map(|b| {
                let width = (swb[b + 1] - swb[b]) as usize;
                // The last variants leave some bands uncoded so that pulses also land
                // there; decoders disagree on that (meaningless) case, so those frames
                // are only checked for robustness.
                let cb = if variant >= 10 && b % 7 == 3 { 0 } else { 7 + (b % 5) as u8 };
                let q = (0..width).map(|_| if cb == 0 { 0 } else { (r.next() % 15) as i16 - 7 }).collect();
                Band { cb, sf: 120 + (b as i32 % 9), q }
            })
            .collect();
        let pulses: Vec<(u8, u8)> =
            (0..1 + variant % 4).map(|_| ((r.next() % 32) as u8, (r.next() % 16) as u8)).collect();
        let start = (variant * 3) % 20;
        let extra: Vec<u8> = (0..variant * 30).map(|i| i as u8).collect();
        frames.push(build_long_frame(4, &bands, 118, Some((start, &pulses)), &extra));
        frames.push(silent_frame());
        // the quantised spectrum with the pulses applied as the standard describes
        let mut q: Vec<i32> = bands.iter().flat_map(|b| b.q.iter().map(|&v| v as i32)).collect();
        let mut k = swb[start] as usize;
        for &(off, amp) in &pulses {
            k += off as usize;
            if q[k] > 0 {
                q[k] += amp as i32;
            } else {
                q[k] -= amp as i32;
            }
        }
        expected.push(q);
    }
    let mut params = CodecParameters::new(CodecId::Aac);
    params.extradata = asc.clone();
    let mut dec = AacDecoder::new(&params, &Options::new()).unwrap();
    for (i, f) in frames.iter().enumerate() {
        dec.send_packet(&Packet::new(0, f.clone())).unwrap();
        let a = dec.receive_frame().unwrap().into_audio().unwrap();
        let AudioData::F32(p) = a.data else { panic!() };
        assert!(p[0].iter().all(|v| v.is_finite()));
        if i % 2 == 0 {
            let q = &expected[i / 2];
            assert_eq!(&dec.debug_channel(0).0[..q.len()], &q[..], "frame {i}");
        }
    }
    assert_eq!(dec.stats.pulse_blocks, 12);
    assert_eq!(dec.stats.data_elements, 11);
    assert_eq!(dec.stats.fill_elements, 11);
    // (symphonia 0.5.5 mis-scales pulses, so ffmpeg is the only outside reference)
    frames.truncate(20);
    let (ours, _) = decode_frames(&asc, &frames);
    if let Some(ffmpeg) = tool("ffmpeg") {
        let dir = TempDir::new("pulse");
        let file = dir.path("pulse.aac");
        std::fs::write(&file, to_adts(sr, 1, &frames)).unwrap();
        let (pcm, log) = ffmpeg_decode(&ffmpeg, &file, 1);
        assert!(log.is_empty(), "ffmpeg complained: {log}");
        let s = worst_block_snr(&pcm[0], &ours[0]);
        assert!(s > 100.0, "ffmpeg agrees to only {s:.1} dB");
    }
}

#[test]
fn coupling_and_program_config_elements_are_skipped() {
    let sr = 44100;
    let swb = SWB_LONG[4];
    let bands: Vec<Band> = (0..20)
        .map(|b| Band { cb: 5, sf: 125, q: (0..(swb[b + 1] - swb[b]) as usize).map(|k| (k % 5) as i16 - 2).collect() })
        .collect();
    let plain = build_long_frame(4, &bands, 125, None, &[]);
    // the same frame preceded by an in-band PCE and a coupling channel element
    let mut w = BitWriter::new();
    w.put(3, 5); // PCE
    w.put(4, 0);
    w.put(2, 1);
    w.put(4, 4);
    w.put(4, 1); // one front element
    w.put(4, 0);
    w.put(4, 0);
    w.put(2, 0);
    w.put(3, 0);
    w.put(4, 0);
    w.put(3, 0); // no mixdowns
    w.put(1, 0); // front element: SCE
    w.put(4, 0);
    w.align();
    w.put(8, 3);
    w.put_bytes(b"abc");
    w.put(3, 2); // CCE
    w.put(4, 0);
    w.put(1, 0); // ind_sw_cce_flag
    w.put(3, 1); // two coupled elements
    w.put(1, 0);
    w.put(4, 0);
    w.put(1, 1);
    w.put(4, 0);
    w.put(2, 3); // cc_l, cc_r -> an extra gain list
    w.put(4, 0b0101);
    // its channel stream: 3 bands with book 1
    w.put(8, 100);
    w.put(4, 0);
    w.put(6, 3);
    w.put(1, 0);
    w.put(4, 1);
    w.put(5, 3);
    for _ in 0..3 {
        huff::put_sf(&mut w, 0);
    }
    w.put(3, 0);
    for b in 0..3 {
        huff::put_spectrum(&mut w, 1, &vec![1i16; (swb[b + 1] - swb[b]) as usize]);
    }
    // gain element lists 1 and 2: one common, one per band
    w.put(1, 1);
    huff::put_sf(&mut w, 5);
    w.put(1, 0);
    for _ in 0..3 {
        huff::put_sf(&mut w, -3);
    }
    // then the bits of the plain frame
    let mut frame = w.clone();
    let bits = plain.len() * 8;
    let mut rd = fffmpeg_core::bits::BitReader::new(&plain);
    for _ in 0..bits {
        frame.put(1, rd.read(1).unwrap());
    }
    let frame = frame.finish();
    let asc = aac_make_asc(2, sr, 1);
    let (a, _) = decode_frames(&asc, &[plain.clone(), silent_frame()]);
    let (b, dec) = decode_frames(&asc, &[frame, silent_frame()]);
    assert_eq!(dec.stats.coupling_elements, 1);
    assert_eq!(a, b);
    assert!(a[0].iter().any(|&v| v != 0.0));
}

#[test]
fn program_config_in_the_audio_specific_config() {
    // AOT 2, 48 kHz, channel configuration 0, then a PCE: front SCE tag 3, front CPE
    // tag 1, back CPE tag 2, one LFE tag 0
    let mut w = BitWriter::new();
    w.put(5, 2);
    w.put(4, 3);
    w.put(4, 0);
    w.put(3, 0); // frame length, core coder, extension
    w.put(4, 0);
    w.put(2, 1);
    w.put(4, 3);
    w.put(4, 2); // front
    w.put(4, 0); // side
    w.put(4, 1); // back
    w.put(2, 1); // lfe
    w.put(3, 0);
    w.put(4, 0);
    w.put(3, 0);
    w.put(1, 0);
    w.put(4, 3);
    w.put(1, 1);
    w.put(4, 1);
    w.put(1, 1);
    w.put(4, 2);
    w.put(4, 0);
    w.align();
    w.put(8, 0);
    let asc = w.finish();
    // encode 5.1 with our encoder (tags: SCE 0, CPE 0, CPE 1, LFE 0), then decode it
    // with a PCE that names other tags for the pairs: only matching tags are routed
    let sr = 48000;
    let x: Vec<Vec<f32>> = (0..6)
        .map(|c| {
            (0..9600)
                .map(|i| 0.3 * (2.0 * std::f32::consts::PI * (200.0 + 100.0 * c as f32) * i as f32 / 48000.0).sin())
                .collect()
        })
        .collect();
    let e = encode(&x, sr, 0);
    let (y, _) = decode_frames(&asc, &e.frames());
    assert_eq!(y.len(), 6);
    // By speaker: CPE(tag 1) in front -> ch 0,1; SCE(tag 3) in the middle -> ch 2 (no such
    // element: silent); LFE(tag 0) -> ch 3; CPE(tag 2) at the back -> ch 4,5 (absent: silent)
    assert!(snr(&x[4], &y[0], 1024) > 30.0);
    assert!(snr(&x[5], &y[1], 1024) > 30.0);
    assert!(y[2].iter().all(|&v| v == 0.0));
    assert!(snr(&x[3], &y[3], 1024) > 30.0);
    assert!(y[4].iter().chain(&y[5]).all(|&v| v == 0.0));
}

#[test]
fn unsupported_profiles_are_reported() {
    let mk = |asc: &[u8]| {
        let mut p = CodecParameters::new(CodecId::Aac);
        p.extradata = asc.to_vec();
        AacDecoder::new(&p, &Options::new())
    };
    // AOT 1 (Main), AOT 4 (LTP)
    assert!(matches!(mk(&aac_make_asc(1, 44100, 2)), Err(Error::Unsupported(_))));
    assert!(matches!(mk(&aac_make_asc(4, 44100, 2)), Err(Error::Unsupported(_))));
    // 960-sample frames
    assert!(matches!(mk(&[0x12, 0x14]), Err(Error::Unsupported(_))));
    // plain LC is fine, and so are the SBR configurations:
    assert!(mk(&[0x12, 0x10]).is_ok());
    // AOT 5 (SBR), 24 kHz core, stereo, 48 kHz extension, AOT 2
    assert!(mk(&[0x2b, 0x11, 0x88]).is_ok());
    // AOT 29 (PS), 24 kHz core, mono
    assert!(mk(&[0xeb, 0x09, 0x88]).is_ok());
    // LC with backward compatible signalling (sync extension 0x2b7, AOT 5, SBR present)
    assert!(mk(&[0x13, 0x10, 0x56, 0xe5, 0x9d, 0x48, 0x80]).is_ok());
    // down-sampled SBR (the extension at the core's rate) is not implemented:
    // AOT 5, 24 kHz core, stereo, 24 kHz extension
    assert!(matches!(mk(&[0x2b, 0x13, 0x08]), Err(Error::Unsupported(_))));
    // ... unless the caller asks for the core only
    let mut p = CodecParameters::new(CodecId::Aac);
    p.extradata = vec![0x2b, 0x13, 0x08];
    let mut o = Options::new();
    o.set("ignore_sbr", "1");
    assert!(AacDecoder::new(&p, &o).is_ok());
    // an SBR payload in a fill element (implicit signalling) switches the tool on: an
    // empty frame gives a block at twice the rate
    let mut w = BitWriter::new();
    w.put(3, 6);
    w.put(4, 2);
    w.put(4, 0xd);
    w.put(12, 0);
    w.put(3, 7);
    let frame = w.finish();
    let mut dec = mk(&[0x12, 0x10]).unwrap();
    assert!(dec.send_packet(&Packet::new(0, frame)).is_ok());
}

#[test]
fn garbage_never_panics() {
    let sr = 44100;
    let x = mix(&tone_signal(sr, 0.4, 2), &click_signal(sr, 0.4, 2), 0.7);
    let e = encode(&x, sr, 96_000);
    let mut r = Lcg(4242);
    let mut errors = 0;
    for ch in [1u8, 2, 6] {
        let mut params = CodecParameters::new(CodecId::Aac);
        params.extradata = aac_make_asc(2, sr, ch);
        let mut dec = AacDecoder::new(&params, &Options::new()).unwrap();
        // random bytes
        for _ in 0..1500 {
            let len = 1 + r.next() as usize % 300;
            let data: Vec<u8> = (0..len).map(|_| r.next() as u8).collect();
            if let Err(err) = dec.send_packet(&Packet::new(0, data)) {
                assert!(!matches!(err, Error::Eof | Error::Again), "corrupt data must not look like EOF");
                errors += 1;
            }
            while dec.receive_frame().is_ok() {}
        }
        // valid frames with flipped bits and truncations
        for _ in 0..1500 {
            let mut data = e.packets[r.next() as usize % e.packets.len()].data.clone();
            for _ in 0..1 + r.next() % 4 {
                let i = r.next() as usize % data.len();
                data[i] ^= 1 << (r.next() % 8);
            }
            if r.next() % 4 == 0 {
                data.truncate(1 + r.next() as usize % data.len());
            }
            if dec.send_packet(&Packet::new(0, data)).is_err() {
                errors += 1;
            }
            while let Ok(Frame::Audio(a)) = dec.receive_frame() {
                assert_eq!(a.channels(), ch as usize);
                assert_eq!(a.samples(), 1024);
            }
        }
    }
    assert!(errors > 100);
    // broken configurations
    for asc in [&[][..], &[0x12], &[0xff, 0xff], &[0x10, 0x00], &[0x12, 0x00, 0xff, 0xff, 0xff], &[0x17, 0x80]] {
        let mut p = CodecParameters::new(CodecId::Aac);
        p.extradata = asc.to_vec();
        if let Ok(mut d) = AacDecoder::new(&p, &Options::new()) {
            let _ = d.send_packet(&Packet::new(0, vec![0x21, 0x00, 0x49, 0x90, 0x02, 0x19, 0x00, 0x23, 0x80]));
        }
    }
}

// ------------------------------------------------------------------ ffmpeg oracle

#[test]
fn ffmpeg_accepts_our_streams_without_complaint() {
    let Some(ffmpeg) = tool("ffmpeg") else {
        eprintln!("ffmpeg not found: skipping");
        return;
    };
    let dir = TempDir::new("enc");
    for (sr, ch, rate) in [
        (44100u32, 2usize, 128_000u64),
        (48000, 1, 64_000),
        (8000, 1, 0),
        (16000, 2, 24_000),
        (96000, 2, 256_000),
        (48000, 6, 0),
        (44100, 3, 0),
        (32000, 4, 96_000),
        (48000, 5, 0),
        (44100, 2, 16_000),
    ] {
        let x =
            mix(&mix(&tone_signal(sr, 2.0, ch), &noise_signal(sr, 2.0, ch, 6), 0.2), &click_signal(sr, 2.0, ch), 0.6);
        let e = encode(&x, sr, rate);
        let file = dir.path(&format!("t_{sr}_{ch}.aac"));
        std::fs::write(&file, to_adts(sr, ch, &e.frames())).unwrap();
        let (pcm, log) = ffmpeg_decode(&ffmpeg, &file, ch);
        assert!(log.is_empty(), "{sr}/{ch}: ffmpeg complained: {log}");
        assert_eq!(pcm.len(), ch);
        assert_eq!(pcm[0].len(), e.packets.len() * 1024);
        let (ours, _) = decode_frames(&e.params.extradata, &e.frames());
        for c in 0..ch {
            let agree = snr(&pcm[c], &ours[c], 0);
            assert!(agree > 90.0, "{sr}/{ch} channel {c}: ffmpeg and native decoder agree to {agree:.1} dB");
        }
        if rate == 0 || rate >= 64_000 * ch as u64 {
            for c in 0..ch {
                if ch == 6 && c == 3 {
                    continue; // the LFE channel is band limited
                }
                let s = snr(&x[c], &pcm[c], 1024);
                assert!(s > 12.0, "{sr}/{ch} channel {c}: snr {s:.1} dB");
            }
        }
    }
}

#[test]
fn matches_or_beats_ffmpeg_native_encoder() {
    let Some(ffmpeg) = tool("ffmpeg") else {
        eprintln!("ffmpeg not found: skipping");
        return;
    };
    let dir = TempDir::new("cmp");
    let sr = 44100;
    let tone = tone_signal(sr, 6.0, 2);
    let noise = noise_signal(sr, 6.0, 2, 5);
    let music = mix(&mix(&tone, &noise, 0.2), &click_signal(sr, 6.0, 2), 0.5);
    for (name, x) in [("tone", &tone), ("noise", &noise), ("music", &music)] {
        let raw = dir.path("in.f32");
        std::fs::write(&raw, interleave_bytes(x)).unwrap();
        let theirs = dir.path("ff.aac");
        let st = Command::new(&ffmpeg)
            .args(["-hide_banner", "-v", "error", "-y", "-f", "f32le", "-ar", "44100", "-ac", "2", "-i"])
            .arg(&raw)
            .args(["-c:a", "aac", "-b:a", "128k"])
            .arg(&theirs)
            .status()
            .unwrap();
        assert!(st.success());
        let (ff_pcm, _) = ffmpeg_decode(&ffmpeg, &theirs, 2);
        let ff_bits = std::fs::metadata(&theirs).unwrap().len() * 8;
        let e = encode(x, sr, 128_000);
        let ours_file = dir.path("ours.aac");
        std::fs::write(&ours_file, to_adts(sr, 2, &e.frames())).unwrap();
        let our_bits = std::fs::metadata(&ours_file).unwrap().len() * 8;
        let (our_pcm, log) = ffmpeg_decode(&ffmpeg, &ours_file, 2);
        assert!(log.is_empty());
        let s_ours = snr(&x[0], &our_pcm[0], 1024);
        let s_ff = snr(&x[0], &ff_pcm[0], 1024);
        eprintln!("{name}: ours {s_ours:.1} dB at {our_bits} bits, ffmpeg {s_ff:.1} dB at {ff_bits} bits");
        assert!(our_bits as f64 <= ff_bits as f64 * 1.05, "{name}: we spend more bits");
        assert!(s_ours > s_ff - 1.0, "{name}: ours {s_ours:.1} dB, ffmpeg {s_ff:.1} dB");
    }
}

#[test]
fn decodes_ffmpeg_and_audiotoolbox_streams_like_ffmpeg() {
    let Some(ffmpeg) = tool("ffmpeg") else {
        eprintln!("ffmpeg not found: skipping");
        return;
    };
    let dir = TempDir::new("dec");
    let sr = 44100u32;
    let run = |args: &[&str], input: &PathBuf, output: &PathBuf| {
        let st = Command::new(&ffmpeg)
            .args(["-hide_banner", "-v", "error", "-y"])
            .args(["-f", "f32le", "-ar", "44100", "-ac", "2", "-i"])
            .arg(input)
            .args(args)
            .arg(output)
            .status()
            .unwrap();
        assert!(st.success(), "ffmpeg {args:?} failed");
    };
    let x = mix(&mix(&tone_signal(sr, 5.0, 2), &noise_signal(sr, 5.0, 2, 2), 0.3), &click_signal(sr, 5.0, 2), 0.6);
    let raw = dir.path("in.f32");
    std::fs::write(&raw, interleave_bytes(&x)).unwrap();
    let check = |file: &PathBuf, ch: usize, what: &str| -> crate::decoder::ToolStats {
        let (ff_pcm, _) = ffmpeg_decode(&ffmpeg, file, ch);
        let frames = split_adts(&std::fs::read(file).unwrap());
        assert!(frames.len() > 50, "{what}: too few frames");
        let mut dec = AacDecoder::new(&CodecParameters::new(CodecId::Aac), &Options::new()).unwrap();
        let mut out = vec![Vec::new(); ch];
        for f in &frames {
            dec.send_packet(&Packet::new(0, f.clone())).unwrap();
            while let Ok(Frame::Audio(a)) = dec.receive_frame() {
                let AudioData::F32(p) = a.data else { panic!() };
                assert_eq!(p.len(), ch, "{what}");
                for (o, c) in out.iter_mut().zip(&p) {
                    o.extend_from_slice(c);
                }
            }
        }
        for c in 0..ch {
            assert_eq!(out[c].len(), ff_pcm[c].len(), "{what}");
            let s = snr(&ff_pcm[c], &out[c], 0);
            assert!(s > 90.0, "{what} channel {c}: only {s:.1} dB against ffmpeg");
        }
        dec.stats
    };
    // ffmpeg's encoder: TNS, intensity stereo, M/S, PNS, KBD windows, short blocks
    let f = dir.path("ff128.aac");
    run(&["-c:a", "aac", "-b:a", "128k"], &raw, &f);
    let st = check(&f, 2, "ffmpeg 128k");
    assert!(st.kbd_windows > 0 && st.short_blocks > 0 && st.ms_bands > 0, "{st:?}");
    let f = dir.path("ff48.aac");
    run(&["-c:a", "aac", "-b:a", "48k"], &raw, &f);
    let low = check(&f, 2, "ffmpeg 48k");
    assert!(low.noise_bands > 0, "{low:?}");
    assert!(st.tns_filters + low.tns_filters > 0, "{st:?} {low:?}");
    assert!(st.intensity_bands + low.intensity_bands > 0, "{st:?} {low:?}");
    // mono, other rates, multichannel
    let f = dir.path("ff_mono.aac");
    run(&["-ac", "1", "-ar", "22050", "-c:a", "aac", "-b:a", "40k"], &raw, &f);
    check(&f, 1, "ffmpeg mono 22.05k");
    let f = dir.path("ff_51.aac");
    run(&["-ac", "6", "-ar", "48000", "-c:a", "aac", "-b:a", "256k"], &raw, &f);
    check(&f, 6, "ffmpeg 5.1");
    let f = dir.path("ff_71.aac");
    run(&["-ac", "8", "-c:a", "aac", "-b:a", "384k"], &raw, &f);
    check(&f, 8, "ffmpeg 7.1");
    // Apple AudioToolbox, when available
    if let Some(afconvert) = tool("afconvert") {
        let wav = dir.path("in.wav");
        run(&["-c:a", "pcm_s16le"], &raw, &wav);
        let aac = dir.path("at.aac");
        let st = Command::new(&afconvert)
            .args(["-f", "adts", "-d", "aac", "-b", "128000"])
            .arg(&wav)
            .arg(&aac)
            .status()
            .unwrap();
        if st.success() {
            let st = check(&aac, 2, "AudioToolbox");
            assert!(st.short_blocks > 0 && st.tns_filters > 0, "{st:?}");
        }
        // HE-AAC from AudioToolbox: twice the core's sample rate
        let he = dir.path("he.aac");
        let st = Command::new(&afconvert).args(["-f", "adts", "-d", "aach", "-b", "48000"]).arg(&wav).arg(&he).status();
        if matches!(st, Ok(s) if s.success()) {
            let frames = split_adts(&std::fs::read(&he).unwrap());
            let mut dec = AacDecoder::new(&CodecParameters::new(CodecId::Aac), &Options::new()).unwrap();
            let core_rate = parse_adts(&frames[0]).unwrap().sample_rate;
            for f in frames.iter().take(5) {
                dec.send_packet(&Packet::new(0, f.clone())).unwrap();
                let a = dec.receive_frame().unwrap().into_audio().unwrap();
                assert_eq!((a.sample_rate, a.samples()), (2 * core_rate, 2048));
            }
            assert_eq!(dec.stats.sbr_frames, 5);
        }
    } else {
        eprintln!("afconvert not found: skipping that part");
    }
}

/// Decode ADTS or raw packets with the registered (chunk-parallel) decoder.
fn decode_registered(
    params: &CodecParameters,
    threads: &str,
    packets: &[Packet],
) -> (Vec<(Option<i64>, usize)>, Vec<Vec<f32>>) {
    let mut opts = Options::new();
    opts.set("threads", threads);
    let mut dec = crate::decoder::make_decoder(params, &opts).unwrap();
    let mut pts = Vec::new();
    let mut out: Vec<Vec<f32>> = Vec::new();
    let mut take = |f: Frame| {
        let a = f.into_audio().unwrap();
        pts.push((a.pts, a.samples()));
        let AudioData::F32(p) = a.data else { panic!("not f32") };
        if out.is_empty() {
            out = vec![Vec::new(); p.len()];
        }
        for (o, c) in out.iter_mut().zip(&p) {
            o.extend_from_slice(c);
        }
    };
    for p in packets {
        dec.send_packet(p).unwrap();
        while let Ok(f) = dec.receive_frame() {
            take(f);
        }
    }
    dec.flush().unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => take(f),
            Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    }
    (pts, out)
}

/// Decoding on several cores must give exactly the samples and timestamps of one
/// sequential decoder — including the noise substitution bands, whose generator runs
/// through the whole stream.
#[test]
fn parallel_decode_is_bit_identical_to_sequential() {
    let sr = 44100u32;
    let x = mix(&mix(&tone_signal(sr, 20.0, 2), &noise_signal(sr, 20.0, 2, 5), 0.3), &click_signal(sr, 20.0, 2), 0.6);
    let mut streams: Vec<(String, CodecParameters, Vec<Packet>)> = Vec::new();
    // our encoder, raw packets with an AudioSpecificConfig and priming to remove
    let e = encode(&x, sr, 128_000);
    streams.push(("native 128k".into(), e.params.clone(), e.packets.clone()));
    // ffmpeg's encoder at a low rate (noise substitution, intensity stereo, TNS), ADTS framed
    if let Some(ffmpeg) = tool("ffmpeg") {
        let dir = TempDir::new("par");
        let raw = dir.path("in.f32");
        std::fs::write(&raw, interleave_bytes(&x)).unwrap();
        for (name, rate) in [("ff48.aac", "48k"), ("ff128.aac", "128k")] {
            let f = dir.path(name);
            let st = Command::new(&ffmpeg)
                .args(["-hide_banner", "-v", "error", "-y", "-f", "f32le", "-ar", "44100", "-ac", "2", "-i"])
                .arg(&raw)
                .args(["-c:a", "aac", "-b:a", rate])
                .arg(&f)
                .status()
                .unwrap();
            assert!(st.success());
            let mut pts = 0i64;
            let packets = split_adts(&std::fs::read(&f).unwrap())
                .into_iter()
                .map(|d| {
                    let mut p = Packet::new(0, d);
                    p.pts = Some(pts);
                    p.time_base = Rational::new(1, sr as i64);
                    pts += 1024;
                    p
                })
                .collect();
            streams.push((format!("ffmpeg {rate}"), CodecParameters::new(CodecId::Aac), packets));
        }
    }
    for (what, params, packets) in &streams {
        assert!(packets.len() > 600, "{what}");
        let (pts_seq, seq) = decode_registered(params, "1", packets);
        assert_eq!(seq.len(), 2);
        // the plain sequential decoder agrees, and it met noise bands where expected
        let mut plain = AacDecoder::new(params, &Options::new()).unwrap();
        let mut direct = vec![Vec::new(); 2];
        for p in packets {
            plain.send_packet(p).unwrap();
            while let Ok(Frame::Audio(a)) = plain.receive_frame() {
                let AudioData::F32(pl) = a.data else { panic!() };
                for (o, c) in direct.iter_mut().zip(&pl) {
                    o.extend_from_slice(c);
                }
            }
        }
        assert!(direct == seq, "{what}: threads=1 differs from the plain decoder");
        if what == "ffmpeg 48k" {
            assert!(plain.stats.noise_bands > 1000, "{what}: {:?}", plain.stats);
        }
        for threads in ["0", "2", "5"] {
            let (pts_par, par) = decode_registered(params, threads, packets);
            assert_eq!(pts_par, pts_seq, "{what}: timestamps with threads={threads}");
            assert!(par == seq, "{what}: samples differ with threads={threads}");
        }
    }
}

#[test]
fn noise_generator_can_skip_ahead() {
    let mut s = 0x1f2e3d4cu32;
    for n in 0..2000u64 {
        assert_eq!(crate::decoder::noise_skip_for_tests(0x1f2e3d4c, n), s, "{n} steps");
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    }
}
