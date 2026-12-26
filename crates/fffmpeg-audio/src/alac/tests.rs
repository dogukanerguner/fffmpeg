//! A plain decoder written from the format description, and round trips through it.
use super::encoder::{make_encoder, FRAME_SIZE};
use super::predict;
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, EncoderConfig, Error, Frame, Packet, Rational, SampleFormat,
};

fn value(r: &mut BitReader, k: u32, wide: u32) -> u32 {
    let mut q = 0;
    while q < 9 && r.read(1).unwrap() == 1 {
        q += 1;
    }
    if q == 9 {
        return r.read(wide).unwrap();
    }
    if k == 1 {
        return q;
    }
    let m = (1 << k) - 1;
    let x = r.read(k - 1).unwrap();
    if x == 0 {
        // the short code: a remainder of zero
        q * m
    } else {
        let x = (x << 1) | r.read(1).unwrap();
        q * m + x - 1
    }
}

fn residual(r: &mut BitReader, n: usize, bits: u32) -> Vec<i32> {
    let (mut h, mut plus, mut out) = (10u32, 0, Vec::new());
    while out.len() < n {
        let k = ((h >> 9) + 3).ilog2().min(14);
        let x = value(r, k, bits) + plus;
        plus = 0;
        out.push(((x >> 1) as i32) ^ -((x & 1) as i32));
        h = if x > 0xffff { 0xffff } else { h + x * 40 - ((h * 40) >> 9) };
        if h < 128 && out.len() < n {
            let k = 7 - h.checked_ilog2().map_or(-1, |l| l as i32) as u32 + ((h + 16) >> 6);
            let run = value(r, k, 16);
            out.resize(out.len() + run as usize, 0);
            plus = 1;
            h = 0;
        }
    }
    assert_eq!(out.len(), n);
    out
}

fn unpredict(res: &[i32], coefs: &mut [i32], bits: u32) -> Vec<i32> {
    let order = coefs.len();
    let wrap = |v: i64| ((v << (64 - bits)) >> (64 - bits)) as i32;
    let mut x: Vec<i32> = Vec::new();
    for (i, &e) in res.iter().enumerate() {
        if i == 0 {
            x.push(e);
        } else if i <= order {
            x.push(wrap(e as i64 + x[i - 1] as i64));
        } else {
            let base = x[i - order - 1];
            let sum: i64 = (0..order).map(|j| coefs[j] as i64 * (x[i - 1 - j] - base) as i64).sum();
            x.push(wrap(((sum + 256) >> 9) + base as i64 + e as i64));
            let mut left = e;
            for j in (0..order).rev() {
                if left == 0 || (left > 0) != (e > 0) {
                    break;
                }
                let d = base - x[i - 1 - j];
                let s = d.signum() * e.signum();
                coefs[j] -= s;
                left -= ((d * s) >> 9) * (order - j) as i32;
            }
        }
    }
    x
}

/// Decodes a packet into the channels in bitstream order.
fn decode(p: &[u8], bits: u32) -> Vec<Vec<i32>> {
    let mut r = BitReader::new(p);
    let mut out = Vec::new();
    loop {
        let tag = r.read(3).unwrap();
        if tag == 7 {
            assert!(r.bits_left() < 8);
            return out;
        }
        let ch = if tag == 1 { 2 } else { 1 };
        r.read(4 + 12).unwrap();
        let partial = r.read(1).unwrap() == 1;
        let low = r.read(2).unwrap() * 8;
        let stored = r.read(1).unwrap() == 1;
        let n = if partial { r.read(32).unwrap() as usize } else { FRAME_SIZE };
        let mut c = vec![Vec::new(); ch];
        if stored {
            for _ in 0..n {
                for v in c.iter_mut() {
                    v.push(r.read_signed(bits).unwrap());
                }
            }
        } else {
            let (shift, weight) = (r.read(8).unwrap(), r.read(8).unwrap() as i32);
            let width = bits - low + ch as u32 - 1;
            let mut coefs = Vec::new();
            for _ in 0..ch {
                assert_eq!((r.read(4).unwrap(), r.read(4).unwrap(), r.read(3).unwrap()), (0, 9, 4));
                let order = r.read(5).unwrap();
                coefs.push((0..order).map(|_| r.read_signed(16).unwrap()).collect::<Vec<i32>>());
            }
            let lows: Vec<i32> = (0..if low > 0 { n * ch } else { 0 }).map(|_| r.read(low).unwrap() as i32).collect();
            for (v, k) in c.iter_mut().zip(coefs.iter_mut()) {
                *v = unpredict(&residual(&mut r, n, width), k, width);
            }
            if ch == 2 && weight != 0 {
                for i in 0..n {
                    let (u, v) = (c[0][i], c[1][i]);
                    let right = u - ((v * weight) >> shift);
                    (c[0][i], c[1][i]) = (right + v, right);
                }
            }
            if low > 0 {
                for i in 0..n {
                    for (j, v) in c.iter_mut().enumerate() {
                        v[i] = (v[i] << low) | lows[i * ch + j];
                    }
                }
            }
        }
        out.extend(c);
    }
}

fn noise(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
}

/// Tones and noise, with a silent stretch and a full scale click.
fn signal(channels: usize, n: usize, bits: u32, level: f64) -> Vec<Vec<i32>> {
    let full = (1i64 << (bits - 1)) as f64;
    let mut seed = 9;
    (0..channels)
        .map(|c| {
            (0..n)
                .map(|i| {
                    let t = i as f64 * (0.03 + c as f64 * 0.007);
                    let v = level * (t.sin() * 0.6 + (t * 7.3).sin() * 0.2 + noise(&mut seed) * 0.05);
                    let v = if (3000..5000).contains(&i) { 0.0 } else { v };
                    let v = if i == 7000 {
                        1.0
                    } else if i == 7001 {
                        -1.0
                    } else {
                        v
                    };
                    (v * full).clamp(-full, full - 1.0) as i32
                })
                .collect()
        })
        .collect()
}

fn config(channels: usize, bits: u32, opts: &[(&str, &str)]) -> EncoderConfig {
    let fmt = if bits == 16 { SampleFormat::S16 } else { SampleFormat::S32 };
    let p = CodecParameters::audio(CodecId::Alac, 44100, channels as u16, fmt);
    let mut cfg = EncoderConfig::new(p, Rational::new(1, 44100));
    if bits != 16 {
        cfg.options.set("bits_per_raw_sample", bits.to_string());
    }
    for (k, v) in opts {
        cfg.options.set(*k, *v);
    }
    cfg
}

fn encode(x: &[Vec<i32>], cfg: &EncoderConfig, bits: u32) -> Vec<Packet> {
    let mut enc = make_encoder(cfg).unwrap();
    let mut out = Vec::new();
    let n = x[0].len();
    let mut at = 0;
    while at < n {
        let end = (at + 1000).min(n);
        let data = if bits == 16 {
            AudioData::S16(x.iter().map(|c| c[at..end].iter().map(|&s| s as i16).collect()).collect())
        } else {
            AudioData::S32(x.iter().map(|c| c[at..end].iter().map(|&s| s << (32 - bits)).collect()).collect())
        };
        let mut f = AudioFrame::new(data, 44100);
        f.pts = Some(at as i64 + 500);
        enc.send_frame(&Frame::Audio(f)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            out.push(p);
        }
        at = end;
    }
    enc.flush().unwrap();
    while let Ok(p) = enc.receive_packet() {
        out.push(p);
    }
    assert!(matches!(enc.receive_packet(), Err(Error::Eof)));
    out
}

/// Position of each input channel in the bitstream.
const ORDER: [&[usize]; 8] = [
    &[0],
    &[0, 1],
    &[2, 0, 1],
    &[2, 0, 1, 3],
    &[2, 0, 1, 3, 4],
    &[2, 0, 1, 4, 5, 3],
    &[2, 0, 1, 5, 6, 4, 3],
    &[2, 6, 7, 0, 1, 4, 5, 3],
];

fn round_trip(x: &[Vec<i32>], bits: u32, opts: &[(&str, &str)]) -> usize {
    let packets = encode(x, &config(x.len(), bits, opts), bits);
    let mut got = vec![Vec::new(); x.len()];
    let mut pts = 500;
    for p in &packets {
        let block = decode(&p.data, bits);
        assert_eq!((p.pts, p.duration), (Some(pts), block[0].len() as i64));
        pts += p.duration;
        for (c, v) in ORDER[x.len() - 1].iter().zip(block) {
            got[*c].extend(v);
        }
    }
    assert!(got == x, "{} channels, {bits} bits, {opts:?}", x.len());
    packets.iter().map(|p| p.data.len()).sum()
}

#[test]
fn every_channel_count_and_depth() {
    for ch in 1..=8 {
        for bits in [16, 20, 24, 32] {
            round_trip(&signal(ch, 10_000, bits, 0.9), bits, &[]);
        }
    }
}

#[test]
fn levels_and_orders() {
    let x = signal(2, 13_000, 16, 0.7);
    let raw = 13_000 * 4;
    let mut last = usize::MAX;
    for level in ["0", "1", "2", "4", "8"] {
        let size = round_trip(&x, 16, &[("compression_level", level)]);
        assert!(size < last || level == "4", "level {level}: {size} after {last}");
        last = size;
        if level == "0" {
            assert!(size > raw);
        } else {
            assert!(size < raw * 4 / 5, "{size}");
        }
    }
    for (min, max) in [("1", "1"), ("2", "3"), ("5", "9"), ("30", "30"), ("1", "30")] {
        round_trip(&x, 16, &[("min_prediction_order", min), ("max_prediction_order", max)]);
    }
}

#[test]
fn difficult_signals() {
    let n = 9000;
    let mut seed = 5;
    // silence, full scale noise (stored), square wave, one sample, quiet 24-bit noise
    round_trip(&[vec![0; n], vec![0; n]], 16, &[]);
    for bits in [16, 24, 32] {
        let full = (1i64 << (bits - 1)) as f64;
        let x: Vec<Vec<i32>> = (0..2)
            .map(|_| (0..n).map(|_| (noise(&mut seed) * full).clamp(-full, full - 1.0) as i32).collect())
            .collect();
        let size = round_trip(&x, bits, &[]);
        assert!(size < n * 2 * bits as usize / 8 + 100);
        let hi = (full - 1.0) as i32;
        let square =
            |p: usize| (0..n).map(|i| if (i / p).is_multiple_of(2) { hi } else { -hi - 1 }).collect::<Vec<_>>();
        round_trip(&[square(1), square(37)], bits, &[]);
        round_trip(&[square(1000), square(1000)], bits, &[]);
    }
    for len in [1, 2, 3, 9, 10, 4095, 4096, 4097] {
        round_trip(&signal(2, len, 16, 0.5), 16, &[]);
    }
    let quiet: Vec<i32> = (0..n).map(|_| (noise(&mut seed) * 100.0) as i32).collect();
    let size = round_trip(&[quiet], 24, &[]);
    assert!(size < n * 9 / 8, "the low byte of quiet audio is predicted too: {size}");
}

#[test]
fn simd_predictor_matches_scalar() {
    let mut seed = 77;
    for bits in [16u32, 17, 25] {
        for order in [4usize, 8, 12, 16, 20, 24] {
            for level in [3.0, 900.0, (1i64 << (bits - 1)) as f64 - 1.0] {
                let x: Vec<i32> = (0..700)
                    .map(|i| ((i as f64 * 0.05).sin() * level * 0.7 + noise(&mut seed) * level * 0.3) as i32)
                    .collect();
                let start: Vec<i32> = (0..order).map(|_| (noise(&mut seed) * 300.0) as i32).collect();
                let (mut a, mut b) = (start.clone(), start);
                let mut fast = Vec::new();
                predict::residual(&x, &mut a, bits, &mut fast);
                let mut slow = fast[..order + 1].to_vec();
                slow.resize(x.len(), 0);
                predict::scalar(&x, &mut b, bits, &mut slow);
                assert_eq!((fast, a), (slow, b), "{bits} bits, order {order}, level {level}");
            }
        }
    }
}

#[test]
fn cookie_and_errors() {
    let enc = make_encoder(&config(2, 24, &[])).unwrap();
    let x = &enc.params().extradata;
    assert_eq!(x.len(), 36);
    assert_eq!(&x[..12], b"\0\0\0\x24alac\0\0\0\0");
    assert_eq!(&x[12..24], &[0, 0, 16, 0, 0, 24, 40, 10, 14, 2, 0, 255]);
    assert_eq!(&x[32..], &44100u32.to_be_bytes());
    assert_eq!((enc.params().frame_size, enc.params().bits_per_sample), (4096, 24));
    for bad in [("compression_level", "13"), ("min_prediction_order", "0"), ("max_prediction_order", "31")] {
        assert!(make_encoder(&config(2, 16, &[bad])).is_err(), "{bad:?}");
    }
    assert!(make_encoder(&config(9, 16, &[])).is_err());
    assert!(make_encoder(&config(2, 18, &[])).is_err());
}
