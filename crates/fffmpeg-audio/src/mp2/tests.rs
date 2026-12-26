use super::encoder::Mp2Encoder;
use super::filterbank::{SLOTS, SUBBANDS};
use super::frame::PARTS;
use super::tables::*;
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, Encoder, EncoderConfig, Frame, Packet, Rational, SampleFormat,
};

fn config(rate: u32, channels: u16, kbps: u64, options: &[(&str, &str)], threads: usize) -> EncoderConfig {
    let mut p = CodecParameters::audio(CodecId::Mp2, rate, channels, SampleFormat::F32);
    p.bit_rate = kbps * 1000;
    let mut cfg = EncoderConfig::new(p, Rational::new(1, rate as i64));
    for (k, v) in options {
        cfg.options.set(*k, *v);
    }
    cfg.threads = threads;
    cfg
}

/// Chords with noise and a jump of the level, different in every channel.
fn signal(rate: u32, channels: u16, samples: usize) -> Vec<Vec<f32>> {
    let mut seed = 7u32;
    (0..channels as usize)
        .map(|c| {
            (0..samples)
                .map(|i| {
                    seed = seed.wrapping_mul(69069).wrapping_add(1);
                    let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                    let t = i as f32 / rate as f32 * std::f32::consts::TAU;
                    let tones = (t * 440.0).sin() * 0.3 + (t * (1500.0 + 700.0 * c as f32)).sin() * 0.1;
                    (tones + noise * 0.01) * if i / 3000 % 2 == 0 { 0.1 } else { 1.0 }
                })
                .collect()
        })
        .collect()
}

fn encode(cfg: &EncoderConfig, x: &[Vec<f32>], chunk: usize) -> Vec<Packet> {
    let mut e = Mp2Encoder::new(cfg).unwrap();
    let mut packets = Vec::new();
    let mut at = 0;
    while at < x[0].len() {
        let end = (at + chunk).min(x[0].len());
        let mut f =
            AudioFrame::new(AudioData::F32(x.iter().map(|c| c[at..end].to_vec()).collect()), cfg.params.sample_rate);
        f.pts = Some(at as i64);
        f.time_base = cfg.time_base;
        e.send_frame(&Frame::Audio(f)).unwrap();
        packets.extend(std::iter::from_fn(|| e.receive_packet().ok()));
        at = end;
    }
    e.flush().unwrap();
    packets.extend(std::iter::from_fn(|| e.receive_packet().ok()));
    packets
}

type Bands = [[f32; SUBBANDS]; 2];

/// The sub-band samples of a frame by time slot, read as the standard says.
fn read_frame(data: &[u8], rate: u32, kbps: u32) -> (Vec<Bands>, usize) {
    let mut r = BitReader::new(data);
    let mut get = |n: u32| r.read(n).unwrap();
    assert_eq!(get(12), 0xfff);
    assert_eq!(get(1), (rate >= 32000) as u32);
    assert_eq!(get(3), 0b101);
    let (rates, bitrates) = if rate < 32000 { (SAMPLE_RATES_LSF, BITRATES_LSF) } else { (SAMPLE_RATES, BITRATES) };
    assert_eq!(bitrates[get(4) as usize - 1] as u32, kbps);
    assert_eq!(rates[get(2) as usize], rate);
    let padding = get(1);
    assert_eq!(data.len() as u32, 144 * kbps * 1000 / rate + padding);
    get(1);
    let (mode, extension) = (get(2), get(2));
    get(4);
    let channels = if mode == 3 { 1 } else { 2 };
    let table = allocation(rate, kbps / channels as u32);
    let bound = if mode == 1 { 4 * (extension as usize + 1) } else { SUBBANDS };
    let mut coded: [[Option<Quantiser>; SUBBANDS]; 2] = Default::default();
    for k in 0..table.subbands {
        let choices = table.choices(k);
        for c in 0..channels {
            coded[c][k] = if k >= bound && c == 1 {
                coded[0][k]
            } else {
                let code = get(choices.code_bits) as usize;
                (code > 0).then(|| QUANTISERS[choices.quantisers[code - 1] as usize])
            };
        }
    }
    let mut select = [[0; SUBBANDS]; 2];
    let mut factors = [[[0f32; PARTS]; SUBBANDS]; 2];
    let each = || (0..table.subbands).flat_map(|k| (0..channels).map(move |c| (c, k)));
    for (c, k) in each().filter(|&(c, k)| coded[c][k].is_some()) {
        select[c][k] = get(2);
    }
    for (c, k) in each().filter(|&(c, k)| coded[c][k].is_some()) {
        let mut factor = || {
            let i = get(6) as u8;
            assert!(i < 63);
            scale_factor(i)
        };
        factors[c][k] = match select[c][k] {
            0 => [factor(), factor(), factor()],
            1 => {
                let (a, b) = (factor(), factor());
                [a, a, b]
            }
            2 => [factor(); 3],
            _ => {
                let (a, b) = (factor(), factor());
                [a, b, b]
            }
        };
    }
    let mut out = vec![[[0f32; SUBBANDS]; 2]; PARTS * SLOTS];
    for triple in 0..PARTS * SLOTS / 3 {
        for (c, k) in each().filter(|&(c, k)| k < bound || c == 0) {
            let Some(q) = coded[c][k] else { continue };
            let levels = if q.grouped {
                let v = get(q.bits);
                [v % q.levels, v / q.levels % q.levels, v / q.levels / q.levels]
            } else {
                [get(q.bits / 3), get(q.bits / 3), get(q.bits / 3)]
            };
            for (i, v) in levels.into_iter().enumerate() {
                assert!(v < q.levels);
                let v = (2.0 * v as f32 + 1.0) / q.levels as f32 - 1.0;
                for c in if k < bound { c..c + 1 } else { 0..2 } {
                    out[3 * triple + i][c][k] = v * factors[c][k][triple / 4];
                }
            }
        }
    }
    let used = r.position();
    (out, used)
}

/// Decode by the definition of the synthesis filter.
fn decode(packets: &[Packet], rate: u32, channels: usize, kbps: u32) -> Vec<Vec<f32>> {
    let window: Vec<f64> = (0..512)
        .map(|i: usize| {
            let half = i.min(512 - i);
            let sign = |i: usize| if (i / 64).is_multiple_of(2) { 1.0 } else { -1.0 };
            WINDOW[half] as f64 * sign(half) * sign(i) / 65536.0
        })
        .collect();
    let slots: Vec<Bands> = packets.iter().flat_map(|p| read_frame(&p.data, rate, kbps).0).collect();
    (0..channels)
        .map(|c| {
            let mut y = vec![0f64; slots.len() * 32 + 512];
            for (t, s) in slots.iter().enumerate() {
                let folded: [f64; 64] = std::array::from_fn(|i| {
                    let phase = |k: usize| (2 * k + 1) as f64 * (i as f64 + 16.0) * std::f64::consts::PI / 64.0;
                    (0..SUBBANDS).map(|k| s[c][k] as f64 * phase(k).cos()).sum()
                });
                for (i, w) in window.iter().enumerate() {
                    y[t * 32 + i] += w * folded[i % 64];
                }
            }
            y.into_iter().map(|v| v as f32).collect()
        })
        .collect()
}

fn snr(x: &[f32], y: &[f32]) -> f32 {
    let (s, n) = x.iter().zip(&y[481..]).fold((0.0, 0.0), |(s, n), (a, b)| (s + a * a, n + (a - b) * (a - b)));
    10.0 * (s / n).log10()
}

#[test]
fn every_rate_decodes() {
    for (rates, bitrates) in [(SAMPLE_RATES, BITRATES), (SAMPLE_RATES_LSF, BITRATES_LSF)] {
        for rate in rates {
            for (i, kbps) in bitrates.into_iter().enumerate() {
                let channels = 1 + (i as u16 + rate as u16 / 50) % 2;
                let x = signal(rate, channels, 9000);
                let packets = encode(&config(rate, channels, kbps as u64, &[], 1), &x, 1000);
                let y = decode(&packets, rate, channels as usize, kbps as u32);
                let per_channel = kbps as f32 / channels as f32;
                // (noise 30 dB below the tones and eight sub-bands limit the low rates)
                let floor = match per_channel {
                    ..16.0 => 1.0,
                    ..24.0 => 3.0,
                    ..56.0 => 12.0,
                    _ => 18.0,
                };
                for (x, y) in x.iter().zip(&y) {
                    let snr = snr(x, y);
                    assert!(snr > floor, "{rate} Hz, {channels} channels, {kbps} kbit/s: {snr:.1} dB");
                }
            }
        }
    }
}

#[test]
fn intensity_stereo_keeps_the_levels() {
    let mut x = signal(48000, 1, 20000);
    x.push(x[0].iter().map(|v| v * 0.25).collect());
    for kbps in [64, 128, 192] {
        let packets = encode(&config(48000, 2, kbps, &[("joint_stereo", "1")], 1), &x, 5000);
        assert_eq!(packets[0].data[3] >> 6, 1);
        let y = decode(&packets, 48000, 2, kbps as u32);
        for (x, y) in x.iter().zip(&y) {
            assert!(snr(x, y) > 10.0, "{kbps}: {}", snr(x, y));
        }
    }
}

#[test]
fn times_and_threads() {
    for samples in [1, 671, 672, 5000, 30000] {
        let x = signal(44100, 2, samples);
        let packets = encode(&config(44100, 2, 192, &[], 1), &x, 777);
        let parallel = encode(&config(44100, 2, 192, &[], 3), &x, 4096);
        assert!(packets.iter().map(|p| &p.data).eq(parallel.iter().map(|p| &p.data)));
        assert_eq!(packets.len(), (samples + 481).div_ceil(1152));
        let mut at = -481;
        for p in &packets {
            assert_eq!(p.pts, Some(at));
            at += p.duration;
        }
        assert_eq!(at, samples as i64);
    }
    assert!(encode(&config(44100, 2, 0, &[], 1), &[vec![], vec![]], 1).is_empty());
}

/// Silence, full scale, clipping and values that are none.
#[test]
fn extreme_input() {
    let n = 8000;
    let square: Vec<f32> = (0..n).map(|i| if i / 37 % 2 == 0 { 4.0 } else { -4.0 }).collect();
    let odd = (0..n).map(|i| [f32::NAN, 1.0, f32::INFINITY, -1e30, 1e-30][i % 5]).collect();
    for x in [vec![0.0; n], square, odd] {
        for kbps in [32, 384] {
            let packets = encode(&config(48000, 1, kbps, &[], 1), std::slice::from_ref(&x), n);
            let y = decode(&packets, 48000, 1, kbps as u32);
            assert!(y[0].iter().all(|v| v.is_finite()));
            assert!(x.iter().any(|v| *v != 0.0) || y[0].iter().all(|v| v.abs() < 1e-5));
        }
    }
}

#[test]
fn bad_parameters_are_errors() {
    for (rate, channels, kbps, options) in [
        (11025, 2, 64, &[][..]),
        (44100, 3, 192, &[]),
        (44100, 2, 100, &[]),
        (44100, 2, 144, &[]),
        (22050, 2, 384, &[]),
        (44100, 2, 192, &[("joint_stereo", "2")]),
        (44100, 2, 192, &[("joint_stereo", "x")]),
    ] {
        assert!(Mp2Encoder::new(&config(rate, channels, kbps, options, 1)).is_err(), "{rate} {channels} {kbps}");
    }
    let bits = |rate| Mp2Encoder::new(&config(rate, 2, 0, &[], 1)).unwrap().params().bit_rate;
    assert_eq!((bits(44100), bits(16000)), (384000, 160000));
}
