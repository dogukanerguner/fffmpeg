//! Tests that need no reference decoder: three short streams made with ffmpeg's
//! encoders are embedded (`tests/data`). The differential tests against ffmpeg's
//! decoder are in `tests/differential.rs`.
use crate::decoder::{channel_plan, make_decoder, Ac3Decoder};
use crate::header::{parse_header_bytes, HeaderError};
use crate::verify::{
    clear_dither_flags, compare, decode_stream, fix_crc, make_dependent, merge_dependent, split_units,
};
use fffmpeg_core::{AudioData, CodecId, CodecParameters, Error, Frame, Options, Packet, Rational, SampleFormat};

const MONO: &[u8] = include_bytes!("../tests/data/mono_64k.ac3");
const STEREO: &[u8] = include_bytes!("../tests/data/stereo_96k.eac3");
const SURROUND: &[u8] = include_bytes!("../tests/data/surround_192k.ac3");

fn options(pairs: &[(&str, &str)]) -> Options {
    let mut o = Options::new();
    for (k, v) in pairs {
        o.set(*k, *v);
    }
    o
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

/// Amplitude of the `freq` component of `x` (sampled at 48 kHz).
fn tone(x: &[f32], freq: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * freq / 48000.0;
    let (mut re, mut im) = (0.0, 0.0);
    for (n, &v) in x.iter().enumerate() {
        re += v as f64 * (w * n as f64).cos();
        im += v as f64 * (w * n as f64).sin();
    }
    2.0 * (re * re + im * im).sqrt() / x.len() as f64
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

#[test]
fn headers() {
    let h = parse_header_bytes(MONO).unwrap();
    assert!(!h.eac3);
    assert_eq!((h.sample_rate, h.channels, h.fbw, h.lfe, h.frame_size, h.num_blocks), (48000, 1, 1, false, 256, 6));
    assert_eq!(h.bit_rate, 64000);
    let h = parse_header_bytes(STEREO).unwrap();
    assert!(h.eac3);
    assert_eq!((h.sample_rate, h.channels, h.frame_size, h.num_blocks, h.strmtyp), (48000, 2, 384, 6, 0));
    assert_eq!(h.bit_rate, 96000);
    let h = parse_header_bytes(SURROUND).unwrap();
    assert_eq!((h.acmod, h.channels, h.fbw, h.lfe, h.frame_size), (7, 6, 5, true, 768));

    // 44.1 kHz frames alternate between two sizes (frmsizecod bit 0), 32 kHz are 3/2 longer
    let mut frame = [0u8; 32];
    frame[..8].copy_from_slice(&[0x0b, 0x77, 0, 0, 0x40 | 20, 0x40, 0x40, 0]);
    assert_eq!(parse_header_bytes(&frame).unwrap().frame_size, 2 * 417);
    frame[4] = 0x40 | 21;
    assert_eq!(parse_header_bytes(&frame).unwrap().frame_size, 2 * 418);
    frame[4] = 0x80 | 20;
    let h = parse_header_bytes(&frame).unwrap();
    assert_eq!((h.frame_size, h.sample_rate, h.bit_rate), (2 * 576, 32000, 192000));
    // reduced sample rates of bsid 9 and 10
    frame[5] = 9 << 3;
    assert_eq!(parse_header_bytes(&frame).unwrap().sample_rate, 16000);
    frame[5] = 10 << 3;
    assert_eq!(parse_header_bytes(&frame).unwrap().sample_rate, 8000);

    // invalid: no sync word, reserved sample rate code, reserved frame size code, bsid > 16
    let with = |head: [u8; 6]| {
        let mut f = [0u8; 32];
        f[..6].copy_from_slice(&head);
        parse_header_bytes(&f)
    };
    assert!(with([0x0b, 0x77, 0, 0, 20, 0x40]).is_ok());
    assert!(with([0, 0, 0, 0, 20, 0x40]).is_err());
    assert!(with([0x0b, 0x77, 0, 0, 0xc0, 0x40]).is_err());
    assert!(with([0x0b, 0x77, 0, 0, 38, 0x40]).is_err());
    assert!(with([0x0b, 0x77, 0, 0x7f, 0x34, 17 << 3]).is_err());
    assert_eq!(parse_header_bytes(&[0x0b, 0x77]).err(), Some(HeaderError::Truncated));
}

#[test]
fn decodes_the_embedded_streams() {
    for (data, channels, units) in [(MONO, 1, 6), (STEREO, 2, 6), (SURROUND, 6, 6)] {
        let d = decode_stream(data, &Options::new(), false);
        assert!(d.errors.is_empty(), "{:?}", d.errors);
        assert_eq!((d.units, d.sample_rate, d.planes.len()), (units, 48000, channels));
        for p in &d.planes {
            assert_eq!(p.len(), units * 1536);
            assert!(p.iter().all(|v| v.is_finite() && v.abs() < 1.0));
        }
    }
    // the tones the streams were made from, measured after the encoder delay
    let mono = decode_stream(MONO, &Options::new(), false);
    assert!((tone(&mono.planes[0][1024..8224], 440.0) - 0.5).abs() < 0.01);
    let stereo = decode_stream(STEREO, &Options::new(), false);
    assert!((tone(&stereo.planes[0][1024..8224], 440.0) - 0.5).abs() < 0.01);
    assert!((tone(&stereo.planes[1][1024..8224], 1000.0) - 0.25).abs() < 0.01);
    assert!(tone(&stereo.planes[1][1024..8224], 440.0) < 0.01);
    // 5.1: the encoder was fed FL FR FC LFE BL BR, which is also the output order
    let s = decode_stream(SURROUND, &Options::new(), false);
    for (plane, (freq, level)) in
        s.planes.iter().zip([(440.0, 0.5), (1000.0, 0.25), (700.0, 0.3), (50.0, 0.4), (2000.0, 0.2), (3000.0, 0.1)])
    {
        let got = tone(&plane[1024..8224], freq);
        assert!((got - level).abs() < 0.02, "{freq} Hz: {got} instead of {level}");
    }
}

#[test]
fn channel_order() {
    let mut h = parse_header_bytes(SURROUND).unwrap();
    // coded L C R Ls Rs LFE -> FL FR FC LFE SL SR
    assert_eq!(channel_plan(&h, None), [(0, 0), (0, 2), (0, 1), (0, 5), (0, 3), (0, 4)]);
    h.lfe = false;
    h.acmod = 3; // L C R
    assert_eq!(channel_plan(&h, None), [(0, 0), (0, 2), (0, 1)]);
    h.acmod = 0; // dual mono keeps its order
    assert_eq!(channel_plan(&h, None), [(0, 0), (0, 1)]);
    h.acmod = 4; // L R S
    assert_eq!(channel_plan(&h, None), [(0, 0), (0, 1), (0, 2)]);

    // 5.1 + dependent Ls Rs Lrs Rrs: the surrounds are replaced, the back pair comes first
    let mut h = parse_header_bytes(SURROUND).unwrap();
    h.acmod = 7;
    let mut dep = h;
    dep.acmod = 6;
    dep.lfe = false;
    dep.channels = 4;
    dep.chanmap = Some(0x1a00);
    assert_eq!(channel_plan(&h, Some(&dep)), [(0, 0), (0, 2), (0, 1), (0, 5), (1, 2), (1, 3), (1, 0), (1, 1)]);
    // a channel map that does not match the coded channels is ignored
    dep.chanmap = Some(0x0200);
    assert_eq!(channel_plan(&h, Some(&dep)).len(), 6);
}

#[test]
fn dither_is_deterministic_and_bounded() {
    for data in [MONO, STEREO, SURROUND] {
        let a = decode_stream(data, &Options::new(), false);
        let b = decode_stream(data, &Options::new(), false);
        assert_eq!(a.planes, b.planes);
        let clean = decode_stream(data, &options(&[("dither", "0")]), false);
        assert_ne!(a.planes, clean.planes, "these streams have zero-bit mantissas");
        // the difference stays within the dither amplitude of the zero-bit mantissas
        let ch = a.planes.len();
        let interleaved: Vec<f32> = (0..a.planes[0].len() * ch).map(|i| a.planes[i % ch][i / ch]).collect();
        let rep = compare(data, &interleaved, &Options::new());
        assert_eq!(rep.exact_off, 0, "{rep}");
        assert!(rep.exact_max < 1e-6, "{rep}");
        assert_eq!(rep.noise_violations, 0, "{rep}");
        assert!(rep.noise_bins > 0 && rep.noise_power > 0.5 && rep.noise_power < 1.5, "{rep}");
    }
}

/// The mantissa reader has a fast path and a one-at-a-time path for the test hooks:
/// the same samples, bit for bit, also on damaged frames.
#[test]
fn mantissa_readers_agree() {
    let mut rng = Rng(7);
    for stream in [MONO, STEREO, SURROUND] {
        let mut damaged = stream.to_vec();
        for _ in 0..40 {
            let at = rng.next() as usize % damaged.len();
            damaged[at] ^= 1 << (rng.next() % 8);
        }
        for data in [stream, &damaged[..]] {
            let opts = options(&[("crccheck", "0")]);
            let (mut fast, mut traced) = (Ac3Decoder::new(&opts), Ac3Decoder::new(&opts));
            for s in traced.substreams() {
                s.count_baps = true;
            }
            for (i, &(a, b)) in split_units(data).iter().enumerate() {
                let (x, y) = (fast.decode_packet(&data[a..b], i as u64), traced.decode_packet(&data[a..b], i as u64));
                assert_eq!(x.blocks.len(), y.blocks.len());
                for ((p, _), (q, _)) in x.blocks.iter().zip(&y.blocks) {
                    let (AudioData::F32(p), AudioData::F32(q)) = (p, q) else { panic!("not f32") };
                    assert!(
                        p.iter().flatten().map(|v| v.to_bits()).eq(q.iter().flatten().map(|v| v.to_bits())),
                        "unit {i}"
                    );
                }
            }
            assert!(traced.stats().0.bap.iter().sum::<u64>() > 0 && fast.stats().0.bap.iter().sum::<u64>() == 0);
        }
    }
}

/// The dither source: uniform, zero mean, no correlation between neighbours.
#[test]
fn dither_noise_is_white() {
    use crate::substream::Noise;
    let mut noise = Noise::seeded(3);
    let n = 1 << 16;
    let x: Vec<f64> = (0..n).map(|_| noise.next() as f64 / (1u64 << 32) as f64 - 0.5).collect();
    let mean = x.iter().sum::<f64>() / n as f64;
    let var = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
    assert!(mean.abs() < 0.005 && (var - 1.0 / 12.0).abs() < 0.002, "mean {mean} variance {var}");
    for lag in 1..64 {
        let c = x.iter().zip(&x[lag..]).map(|(a, b)| a * b).sum::<f64>() / (n - lag) as f64 / var;
        assert!(c.abs() < 0.02, "lag {lag}: correlation {c}");
    }
    let mut hist = [0u32; 16];
    for v in &x {
        hist[((v + 0.5) * 16.0) as usize & 15] += 1;
    }
    assert!(hist.iter().all(|&h| (h as f64 - n as f64 / 16.0).abs() < 300.0), "{hist:?}");
    // consecutive packets (seeds) are unrelated
    let first: Vec<u32> = (0..4u64).map(|s| Noise::seeded(s).next()).collect();
    assert!(first.iter().all(|a| first.iter().filter(|b| *b == a).count() == 1));
}

#[test]
fn streams_without_dither_flags_decode_without_noise() {
    let mut data = MONO.to_vec();
    assert_eq!(clear_dither_flags(&mut data), 36);
    let a = decode_stream(&data, &Options::new(), false);
    let b = decode_stream(&data, &options(&[("dither", "0")]), false);
    assert!(a.errors.is_empty());
    assert_eq!(a.planes, b.planes);
}

fn packets(data: &[u8]) -> Vec<Packet> {
    split_units(data)
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| Packet {
            stream_index: 0,
            data: data[a..b].to_vec(),
            pts: Some(i as i64 * 1536),
            dts: Some(i as i64 * 1536),
            duration: 1536,
            time_base: Rational::new(1, 48000),
            key: true,
            pos: None,
            ..Default::default()
        })
        .collect()
}

/// Decode through the registered decoder; returns the planes and the frame timestamps.
fn run_decoder(data: &[u8], repeat: usize, opts: &Options) -> (Vec<Vec<f32>>, Vec<i64>) {
    let params = CodecParameters::audio(CodecId::Ac3, 48000, 2, SampleFormat::F32);
    let mut dec = make_decoder(&params, opts).unwrap();
    let mut planes: Vec<Vec<f32>> = Vec::new();
    let mut pts = Vec::new();
    let mut drain = |dec: &mut Box<dyn fffmpeg_core::Decoder>| loop {
        match dec.receive_frame() {
            Ok(Frame::Audio(f)) => {
                pts.push(f.pts.unwrap());
                let AudioData::F32(p) = f.data else { panic!("not f32 planar") };
                if planes.is_empty() {
                    planes = vec![Vec::new(); p.len()];
                }
                for (dst, src) in planes.iter_mut().zip(&p) {
                    dst.extend_from_slice(src);
                }
            }
            Ok(_) => panic!("not audio"),
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    };
    let unit = packets(data);
    for r in 0..repeat {
        for p in &unit {
            let mut p = p.clone();
            p.pts = Some(p.pts.unwrap() + (r * unit.len()) as i64 * 1536);
            dec.send_packet(&p).unwrap();
            drain(&mut dec);
        }
    }
    dec.flush().unwrap();
    drain(&mut dec);
    (planes, pts)
}

#[test]
fn parallel_decoding_equals_sequential() {
    for data in [MONO, STEREO, SURROUND] {
        // 40 times the stream: enough packets for several chunks
        let (seq, seq_pts) = run_decoder(data, 40, &options(&[("threads", "1")]));
        let (par, par_pts) = run_decoder(data, 40, &options(&[("threads", "4")]));
        assert_eq!(seq[0].len(), 40 * 6 * 1536);
        assert_eq!(seq_pts, par_pts);
        assert_eq!(seq_pts, (0..240).map(|i| i * 1536).collect::<Vec<i64>>());
        assert!(seq == par, "chunked decoding changed the output");
    }
}

#[test]
fn reset_restarts_cleanly() {
    let mut dec = Ac3Decoder::new(&Options::new());
    let units = split_units(SURROUND);
    let run = |dec: &mut Ac3Decoder| -> Vec<AudioData> {
        units
            .iter()
            .enumerate()
            .flat_map(|(i, &(a, b))| dec.decode_packet(&SURROUND[a..b], i as u64).blocks)
            .map(|b| b.0)
            .collect()
    };
    let first = run(&mut dec);
    dec.reset_state();
    let second = run(&mut dec);
    let planes = |v: &[AudioData]| -> Vec<Vec<Vec<f32>>> {
        v.iter()
            .map(|d| match d {
                AudioData::F32(p) => p.clone(),
                _ => panic!(),
            })
            .collect()
    };
    assert_eq!(planes(&first), planes(&second));
}

#[test]
fn bad_crc_is_concealed() {
    for data in [MONO, STEREO] {
        let size = parse_header_bytes(data).unwrap().frame_size;
        let mut bad = data.to_vec();
        bad[3 * size + size / 2] ^= 0x20;
        let d = decode_stream(&bad, &options(&[("dither", "0")]), false);
        assert_eq!(d.errors.len(), 1, "{:?}", d.errors);
        assert!(d.errors[0].contains("unit 3") && d.errors[0].contains("CRC"), "{:?}", d.errors);
        let good = decode_stream(data, &options(&[("dither", "0")]), false);
        for (g, b) in good.planes.iter().zip(&d.planes) {
            assert_eq!(g.len(), b.len());
            // untouched up to the bad frame
            assert_eq!(g[..3 * 1536], b[..3 * 1536]);
            // the bad frame repeats what was decoded last: no burst
            assert!(rms(&b[3 * 1536..4 * 1536]) < 2.0 * rms(&g[..3 * 1536]));
            assert!(b.iter().all(|v| v.abs() < 1.0));
            // and the stream recovers: one block of overlap after the bad frame
            assert_eq!(g[4 * 1536 + 256..], b[4 * 1536 + 256..]);
        }
        // without the check the damaged frame is decoded as far as it parses
        let d = decode_stream(&bad, &options(&[("crccheck", "0")]), false);
        assert_eq!(d.planes[0].len(), 6 * 1536);
    }
}

#[test]
fn truncated_streams() {
    for data in [MONO, STEREO, SURROUND] {
        let size = parse_header_bytes(data).unwrap().frame_size;
        // every truncation of the second frame gives a concealed frame or nothing
        for cut in (size..2 * size).step_by(7) {
            let d = decode_stream(&data[..cut], &Options::new(), false);
            let n = d.planes[0].len();
            assert!(n == 1536 || n == 2 * 1536, "cut {cut}: {n} samples");
            assert!(d.planes.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
        let mut dec = Ac3Decoder::new(&Options::new());
        for cut in 0..12 {
            let d = dec.decode_packet(&data[..cut], 0);
            assert!(d.error.is_some());
            assert!(cut >= 5 || d.blocks.is_empty());
        }
    }
}

/// Damaged input never panics and never produces non-finite samples.
#[test]
fn corrupt_streams() {
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for (index, data) in [MONO, STEREO, SURROUND].into_iter().enumerate() {
        for crccheck in ["0", "1"] {
            let mut dec = Ac3Decoder::new(&options(&[("crccheck", crccheck)]));
            let rounds = if crccheck == "0" { 1500 } else { 200 };
            for round in 0..rounds {
                let mut bad = data.to_vec();
                match round % 4 {
                    // single bit errors
                    0 => {
                        for _ in 0..1 + rng.below(4) {
                            let at = rng.below(bad.len() * 8);
                            bad[at / 8] ^= 0x80 >> (at % 8);
                        }
                    }
                    // a burst of random bytes
                    1 => {
                        let at = rng.below(bad.len());
                        let len = 1 + rng.below(64);
                        for b in bad.iter_mut().skip(at).take(len) {
                            *b = rng.next() as u8;
                        }
                    }
                    // errors in the headers, where the syntax is decided
                    2 => {
                        let size = parse_header_bytes(data).unwrap().frame_size;
                        let frame = rng.below(6) * size;
                        let at = frame * 8 + 16 + rng.below(40 * 8);
                        bad[at / 8] ^= 0x80 >> (at % 8);
                        if rng.below(2) == 0 {
                            fix_crc(&mut bad[frame..frame + size]);
                        }
                    }
                    // missing or duplicated bytes
                    _ => {
                        let at = rng.below(bad.len());
                        if rng.below(2) == 0 {
                            bad.drain(at..(at + 1 + rng.below(300)).min(bad.len()));
                        } else {
                            let piece = bad[at..(at + 1 + rng.below(300)).min(bad.len())].to_vec();
                            bad.splice(at..at, piece);
                        }
                    }
                }
                // as one packet and frame by frame
                let whole = dec.decode_packet(&bad, round as u64);
                for (block, rate) in &whole.blocks {
                    let AudioData::F32(p) = block else { panic!() };
                    assert!(*rate > 0 && !p.is_empty());
                    assert!(
                        p.iter().all(|c| c.len() == p[0].len() && c.iter().all(|v| v.is_finite())),
                        "stream {index}"
                    );
                }
                let d = decode_stream(&bad, &options(&[("crccheck", crccheck)]), round % 16 == 0);
                assert!(d.planes.iter().all(|p| p.iter().all(|v| v.is_finite())), "stream {index} round {round}");
            }
        }
    }
}

/// Random bits behind valid sync information reach every part of the parser.
#[test]
fn random_frames() {
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let mut dec = Ac3Decoder::new(&options(&[("crccheck", "0")]));
    let mut decoded = 0;
    for round in 0..6000 {
        let template = [MONO, STEREO, SURROUND][round % 3];
        let size = parse_header_bytes(template).unwrap().frame_size;
        let mut frame = template[..size].to_vec();
        // keep a varying part of the header, randomize the rest
        let keep = 5 + rng.below(12);
        for b in frame.iter_mut().skip(keep) {
            *b = rng.next() as u8;
        }
        if round % 5 == 0 {
            // any channel mode, with and without LFE
            frame[4] = if template[5] >> 3 > 10 { (frame[4] & 0xf0) | rng.below(16) as u8 } else { frame[4] };
            frame[6] = rng.next() as u8;
        }
        let d = dec.decode_packet(&frame, round as u64);
        for (block, _) in &d.blocks {
            let AudioData::F32(p) = block else { panic!() };
            assert!(p.iter().all(|c| c.iter().all(|v| v.is_finite())));
            decoded += 1;
        }
    }
    assert!(decoded > 1000);
}

#[test]
fn dependent_substream_surgery() {
    // the stereo stream as a dependent substream of itself: left and right become the
    // back pair (channel map bit 6), next to the independent front pair
    let merged = merge_dependent(STEREO, STEREO, 0x0200).unwrap();
    let size = parse_header_bytes(STEREO).unwrap().frame_size;
    let dep = parse_header_bytes(&merged[size..]).unwrap();
    assert_eq!((dep.strmtyp, dep.substreamid, dep.chanmap), (1, 0, Some(0x0200)));
    assert_eq!(split_units(&merged).len(), 6);
    let opts = options(&[("dither", "0")]);
    let plain = decode_stream(STEREO, &opts, false);
    let d = decode_stream(&merged, &opts, false);
    assert!(d.errors.is_empty(), "{:?}", d.errors);
    assert_eq!(d.stats.1.frames, 6);
    // FL FR BL BR
    assert_eq!(d.planes.len(), 4);
    assert!(d.planes[0] == plain.planes[0] && d.planes[1] == plain.planes[1]);
    assert!(d.planes[2] == plain.planes[0] && d.planes[3] == plain.planes[1]);

    // as L/R (bits 0 and 2) the dependent channels replace the independent ones
    let swapped: Vec<u8> = {
        // a second stream that differs: the same frames in another order
        let units = split_units(STEREO);
        units.iter().rev().flat_map(|&(a, b)| STEREO[a..b].to_vec()).collect()
    };
    let merged = merge_dependent(STEREO, &swapped, 0xa000).unwrap();
    let d = decode_stream(&merged, &opts, false);
    let other = decode_stream(&swapped, &opts, false);
    assert_eq!(d.planes.len(), 2);
    assert!(d.planes == other.planes);

    // only E-AC-3 frames qualify
    assert!(make_dependent(&MONO[..256], 0x0200).is_none());
    // a dependent frame without its independent frame decodes to nothing
    let mut dec = Ac3Decoder::new(&Options::new());
    let lone = make_dependent(&STEREO[..size], 0x0200).unwrap();
    let d = dec.decode_packet(&lone, 0);
    assert!(d.blocks.is_empty() && d.error.is_some());
}

#[test]
fn byte_swapped_streams() {
    // 16-bit little endian words, as found in WAV / S/PDIF captures
    let swapped: Vec<u8> = SURROUND.chunks(2).flat_map(|w| [w[1], w[0]]).collect();
    let mut dec = Ac3Decoder::new(&options(&[("dither", "0")]));
    let mut reference = Ac3Decoder::new(&options(&[("dither", "0")]));
    let a = dec.decode_packet(&swapped[..768], 0);
    let b = reference.decode_packet(&SURROUND[..768], 0);
    assert!(a.error.is_none());
    let planes = |d: &fffmpeg_audio::chunkdec::Decoded| match &d.blocks[0].0 {
        AudioData::F32(p) => p.clone(),
        _ => panic!(),
    };
    assert_eq!(planes(&a), planes(&b));
}
