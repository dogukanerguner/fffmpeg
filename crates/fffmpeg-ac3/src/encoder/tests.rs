//! The encoder against the crate's own decoder. Comparisons with ffmpeg are in
//! `crates/fffmpeg/tests/encoders.rs`.
use super::*;
use crate::header::{crc16, parse_header_bytes};
use crate::verify::decode_stream;
use fffmpeg_core::AudioFrame;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

fn config(rate: u32, mask: u64, kbps: u64, options: &[(&str, &str)]) -> EncoderConfig {
    let mut p = CodecParameters::audio(CodecId::Ac3, rate, mask.count_ones() as u16, SampleFormat::F32);
    p.channel_mask = mask;
    p.bit_rate = kbps * 1000;
    let mut c = EncoderConfig::new(p, Rational::new(1, rate as i64));
    for (k, v) in options {
        c.options.set(*k, *v);
    }
    c
}

/// Encodes with frames of an odd size.
fn encode(cfg: &EncoderConfig, x: &[Vec<f32>]) -> Vec<Packet> {
    let mut e = Ac3Encoder::new(cfg).unwrap();
    let mut out = Vec::new();
    let mut at = 0;
    while at < x[0].len() {
        let end = (at + 1000).min(x[0].len());
        let data = AudioData::F32(x.iter().map(|c| c[at..end].to_vec()).collect());
        let mut f = AudioFrame::new(data, cfg.params.sample_rate);
        f.pts = Some(at as i64);
        e.send_frame(&Frame::Audio(f)).unwrap();
        while let Ok(p) = e.receive_packet() {
            out.push(p);
        }
        at = end;
    }
    e.flush().unwrap();
    while let Ok(p) = e.receive_packet() {
        out.push(p);
    }
    assert!(matches!(e.receive_packet(), Err(Error::Eof)));
    out
}

/// Decoded channels without the encoder delay.
fn decode(packets: &[Packet], options: &[(&str, &str)]) -> Vec<Vec<f32>> {
    let data: Vec<u8> = packets.iter().flat_map(|p| p.data.iter().copied()).collect();
    let mut o = Options::new();
    for (k, v) in options {
        o.set(*k, *v);
    }
    let d = decode_stream(&data, &o, false);
    assert!(d.errors.is_empty(), "{:?}", d.errors);
    assert_eq!((d.stats.0.crc_errors, d.stats.0.concealed_blocks), (0, 0));
    d.planes.into_iter().map(|p| p[OVERLAP..].to_vec()).collect()
}

fn snr(x: &[f32], y: &[f32]) -> f64 {
    let (mut s, mut n) = (0f64, 0f64);
    for (&a, &b) in x.iter().zip(y) {
        s += (a as f64).powi(2);
        n += (a as f64 - b as f64).powi(2);
    }
    10.0 * (s / n.max(1e-20)).log10()
}

fn tone(freq: f64, rate: u32, n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.3 * (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin() as f32).collect()
}

const LAYOUTS: [(u64, u8); 13] = [
    (FC, 1),
    (FL | FR, 2),
    (FL | FR | LFE, 2),
    (FL | FR | FC, 3),
    (FL | FR | FC | LFE, 3),
    (FL | FR | BC, 4),
    (FL | FR | FC | BC, 5),
    (FL | FR | FC | LFE | BC, 5),
    (FL | FR | BL | BR, 6),
    (FL | FR | SL | SR, 6),
    (FL | FR | FC | BL | BR, 7),
    (FL | FR | FC | LFE | SL | SR, 7),
    (FL | FR | FC | LFE | BL | BR, 7),
];

#[test]
fn every_layout_and_rate() {
    for (mask, acmod) in LAYOUTS {
        for rate in SAMPLE_RATES {
            // a different tone in every channel; the LFE gets a low one
            let lfe = (mask & (LFE - 1)).count_ones() as usize;
            let x: Vec<Vec<f32>> = (0..mask.count_ones() as usize)
                .map(|c| {
                    let low = mask & LFE != 0 && c == lfe;
                    tone(if low { 60.0 } else { 400.0 + 370.0 * c as f64 }, rate, 9000)
                })
                .collect();
            let packets = encode(&config(rate, mask, 0, &[]), &x);
            let h = parse_header_bytes(&packets[0].data).unwrap();
            assert_eq!((h.acmod, h.lfe, h.sample_rate), (acmod, mask & LFE != 0, rate));
            assert_eq!(h.bit_rate as u64, default_rate(h.fbw) * 1000);
            assert_eq!(packets.len(), (9000 + OVERLAP).div_ceil(FRAME_SIZE));
            assert_eq!(packets[0].pts, Some(-(OVERLAP as i64)));
            assert_eq!(packets.iter().map(|p| p.duration).sum::<i64>(), 9000 + OVERLAP as i64);
            let y = decode(&packets, &[]);
            assert_eq!(y.len(), x.len());
            for (c, (x, y)) in x.iter().zip(&y).enumerate() {
                let floor = if mask & LFE != 0 && c == lfe { 25.0 } else { 40.0 };
                assert!(snr(x, y) > floor, "layout {mask:#x}, {rate} Hz, channel {c}: {:.1} dB", snr(x, y));
            }
        }
    }
}

#[test]
fn check_words_and_sizes() {
    let x = vec![tone(1000.0, 44100, 60000); 2];
    let packets = encode(&config(44100, FL | FR, 192, &[]), &x);
    let mut total = 0;
    for p in &packets {
        let h = parse_header_bytes(&p.data).unwrap();
        assert_eq!(h.frame_size, p.data.len());
        let words = p.data.len() / 2;
        let part = 2 * ((words >> 1) + (words >> 3));
        assert_eq!(crc16(&p.data[2..part]), 0, "crc1");
        assert_eq!(crc16(&p.data[2..]), 0, "crc2");
        total += p.data.len();
    }
    // the mean rate is exact although no frame has it
    let exact = packets.len() as f64 * 192000.0 / 8.0 * 1536.0 / 44100.0;
    assert!((total as f64 - exact).abs() <= 2.0, "{total} bytes instead of {exact}");
}

/// Anything goes in, a decodable stream comes out: every rate for every layout.
#[test]
fn hostile_input() {
    let n = 4000;
    let mut rng = Rng(77);
    type Kind = Box<dyn Fn(usize, &mut Rng) -> f32>;
    let kinds: Vec<Kind> = vec![
        Box::new(|_, _| 0.0),
        Box::new(|_, r| r.next()),
        Box::new(|_, r| r.next() * 40.0),
        Box::new(|i, _| if i / 50 % 2 == 0 { 1.0 } else { -1.0 }),
        Box::new(|i, _| [f32::NAN, f32::INFINITY, -1e30, 1e-40][i % 4]),
        Box::new(|i, r| if i < 2100 { r.next() * 1e-5 } else { r.next() }),
        Box::new(|i, _| if i == 1777 { 1.0 } else { 0.0 }),
    ];
    for (mask, _) in [LAYOUTS[0], LAYOUTS[1], LAYOUTS[8], LAYOUTS[11]] {
        for (k, kind) in kinds.iter().enumerate() {
            let x: Vec<Vec<f32>> =
                (0..mask.count_ones()).map(|_| (0..n).map(|i| kind(i, &mut rng)).collect()).collect();
            for (i, &kbps) in BITRATES.iter().enumerate() {
                let rate = SAMPLE_RATES[(i + k) % 3];
                for o in [&[][..], &[("channel_coupling", "1"), ("cutoff", "20000")], &[("cutoff", "20000")]] {
                    let packets = encode(&config(rate, mask, kbps as u64, o), &x);
                    let y = decode(&packets, &[]);
                    assert!(y.iter().flatten().all(|v| v.is_finite()));
                }
            }
        }
    }
}

/// Noise with a spectrum like music, partly common to the channels.
fn music(channels: usize, n: usize) -> Vec<Vec<f32>> {
    let mut rng = Rng(4711);
    let mut low = vec![0f32; channels + 1];
    let mut x = vec![Vec::with_capacity(n); channels];
    for _ in 0..n {
        for l in &mut low {
            *l = 0.93 * *l + 0.05 * rng.next();
        }
        for (c, x) in x.iter_mut().enumerate() {
            x.push(low[channels] + 0.4 * low[c] + 0.004 * rng.next());
        }
    }
    x
}

#[test]
fn quality_grows_with_the_rate() {
    let x = music(2, 48000);
    let mut last = 0.0;
    for (kbps, floor) in [(96, 10.0), (128, 11.5), (192, 14.0), (256, 16.0), (384, 18.0), (640, 19.0)] {
        let y = decode(&encode(&config(48000, FL | FR, kbps, &[]), &x), &[]);
        let db = snr(&x[0], &y[0]).min(snr(&x[1], &y[1]));
        println!("{kbps} kbit/s: {db:.1} dB");
        assert!(db > floor && db > last, "{kbps} kbit/s: {db:.1} dB");
        last = db;
    }
}

#[test]
fn rematrixing_and_coupling() {
    let x = music(2, 48000);
    let run = |o: &[(&str, &str)]| {
        let packets = encode(&config(48000, FL | FR, 128, o), &x);
        let data: Vec<u8> = packets.iter().flat_map(|p| p.data.iter().copied()).collect();
        let stats = decode_stream(&data, &Options::new(), false).stats.0;
        (stats, decode(&packets, &[]))
    };
    let (on, y) = run(&[]);
    let (off, z) = run(&[("stereo_rematrixing", "0")]);
    assert!(on.rematrixed_bands > 0 && off.rematrixed_bands == 0);
    assert!(snr(&x[0], &y[0]) > snr(&x[0], &z[0]));
    assert_eq!(on.coupled_blocks, 0);
    // coupled channels keep their level, also when they are out of phase
    let mut x = x;
    for v in &mut x[1] {
        *v *= -0.5;
    }
    let packets = encode(
        &config(48000, FL | FR, 128, &[("channel_coupling", "1"), ("cpl_start_band", "2"), ("cutoff", "20000")]),
        &x,
    );
    let data: Vec<u8> = packets.iter().flat_map(|p| p.data.iter().copied()).collect();
    let d = decode_stream(&data, &Options::new(), false);
    assert!(d.stats.0.coupled_blocks > 0 && d.stats.0.phase_flag_blocks > 0);
    let high = |v: &[f32]| v.windows(3).map(|w| ((w[2] - 2.0 * w[1] + w[0]) as f64).powi(2)).sum::<f64>();
    for (x, y) in x.iter().zip(decode(&packets, &[("dither", "0")])) {
        let ratio = high(&y[..x.len()]) / high(x);
        assert!((0.4..1.3).contains(&ratio), "high frequency energy times {ratio}");
        assert!(snr(x, &y) > 8.0);
    }
}

/// The very first block already has channels with different transforms: see `analyse`.
#[test]
fn ffmpeg_decodes_mixed_transforms() {
    let x = music(2, 3000);
    let packets = encode(&config(48000, FL | FR, 192, &[]), &x);
    // behind the bit stream information (8 bytes and 3 bits): one flag per channel
    assert_eq!(packets[0].data[8] >> 3 & 3, 2, "{:x?}", &packets[0].data[..9]);
}

/// The noise in front of an attack stays low.
#[test]
fn block_switching() {
    let mut rng = Rng(5);
    let x: Vec<f32> = (0..9000).map(|i| if (4000..6000).contains(&i) { 0.6 * rng.next() } else { 0.0 }).collect();
    let packets = encode(&config(48000, FC, 96, &[]), std::slice::from_ref(&x));
    let data: Vec<u8> = packets.iter().flat_map(|p| p.data.iter().copied()).collect();
    assert!(decode_stream(&data, &Options::new(), false).stats.0.short_blocks > 0);
    let y = &decode(&packets, &[])[0];
    let early = y[3000..3700].iter().map(|v| (v * v) as f64).sum::<f64>() / 700.0;
    assert!(early < 1e-6, "noise power {early:e} before the attack");
}

#[test]
fn threads_do_not_change_the_stream() {
    let x = music(2, 200_000);
    let mut one = config(48000, FL | FR, 192, &[]);
    one.threads = 1;
    let mut four = config(48000, FL | FR, 192, &[]);
    four.threads = 4;
    let (a, b) = (encode(&one, &x), encode(&four, &x));
    assert!(a.len() == b.len() && a.iter().zip(&b).all(|(a, b)| a.data == b.data && a.pts == b.pts));
}

#[test]
fn metadata_and_options() {
    let x = vec![tone(500.0, 48000, 3000); 6];
    let mask = FL | FR | FC | LFE | SL | SR;
    let header = |o: &[(&str, &str)]| parse_header_bytes(&encode(&config(48000, mask, 0, o), &x)[0].data).unwrap();
    let h = header(&[]);
    assert_eq!((h.bsid, h.dialnorm, h.center_mix, h.surround_mix), (8, 31, 1, 1));
    let h = header(&[("dialnorm", "-20"), ("center_mixlev", "0.707"), ("surround_mixlev", "0")]);
    assert_eq!((h.bsid, h.dialnorm, h.center_mix, h.surround_mix), (8, 20, 0, 2));
    let h = header(&[("dmix_mode", "ltrt"), ("ltrt_cmixlev", "1.0"), ("dsurex_mode", "on")]);
    assert_eq!((h.bsid, h.downmix), (6, [1.0, 0.5, 0.0]));
    for (k, v) in [
        ("dialnorm", "0"),
        ("dialnorm", "-32"),
        ("dialnorm", "loud"),
        ("room_type", "small"),
        ("mixing_level", "40"),
        ("center_mixlev", "1.5"),
        ("cpl_start_band", "16"),
        ("channel_coupling", "2"),
        ("dsur_mode", "3"),
    ] {
        assert!(Ac3Encoder::new(&config(48000, mask, 0, &[(k, v)])).is_err(), "{k}={v}");
    }
    for (rate, mask) in [(22050, FL | FR), (48000, FL | BR), (48000, 0x7f)] {
        assert!(Ac3Encoder::new(&config(rate, mask, 0, &[])).is_err(), "{rate} {mask:#x}");
    }
    // the nearest rate there is
    for (asked, got) in [(33, 32), (200, 192), (700, 640), (1, 32)] {
        assert_eq!(Ac3Encoder::new(&config(48000, FL | FR, asked, &[])).unwrap().params().bit_rate, got * 1000);
    }
}

fn eac3(rate: u32, mask: u64, bits: u64, options: &[(&str, &str)]) -> EncoderConfig {
    let mut c = config(rate, mask, 0, options);
    c.params.codec_id = CodecId::Eac3;
    c.params.bit_rate = bits;
    c
}

#[test]
fn eac3_layouts_and_sizes() {
    for (mask, acmod) in LAYOUTS {
        for rate in SAMPLE_RATES {
            let lfe = (mask & (LFE - 1)).count_ones() as usize;
            let low = |c: usize| mask & LFE != 0 && c == lfe;
            let x: Vec<Vec<f32>> = (0..mask.count_ones() as usize)
                .map(|c| tone(if low(c) { 60.0 } else { 400.0 + 370.0 * c as f64 }, rate, 9000))
                .collect();
            let packets = encode(&eac3(rate, mask, 0, &[]), &x);
            for p in &packets {
                let h = parse_header_bytes(&p.data).unwrap();
                assert!(h.eac3 && h.num_blocks == 6);
                assert_eq!((h.acmod, h.lfe, h.sample_rate), (acmod, mask & LFE != 0, rate));
                assert_eq!(h.frame_size, p.data.len());
                assert_eq!(crc16(&p.data[2..]), 0);
            }
            for (c, (x, y)) in x.iter().zip(&decode(&packets, &[])).enumerate() {
                let floor = if low(c) { 25.0 } else { 40.0 };
                assert!(snr(x, y) > floor, "layout {mask:#x}, {rate} Hz, channel {c}: {:.1} dB", snr(x, y));
            }
        }
    }
    // the sizes ffmpeg's encoder uses
    let x = vec![tone(1000.0, 44100, 12000); 2];
    let sizes = |bits| encode(&eac3(44100, FL | FR, bits, &[]), &x).iter().map(|p| p.data.len()).collect::<Vec<_>>();
    assert_eq!(sizes(192_000)[..5], [834, 836, 836, 836, 836]);
    assert_eq!(sizes(200_000)[..5], [870, 872, 870, 872, 870]);
    assert_eq!(sizes(123_456)[..5], [536, 538, 538, 538, 536]);
}

#[test]
fn eac3_hostile_input() {
    let mut rng = Rng(78);
    let n = 5000;
    for (mask, _) in [LAYOUTS[0], LAYOUTS[1], LAYOUTS[8], LAYOUTS[11]] {
        for kind in 0..4 {
            let x: Vec<Vec<f32>> = (0..mask.count_ones())
                .map(|_| {
                    let v = |i: usize, r: &mut Rng| match kind {
                        0 => 0.0,
                        1 => r.next() * 3.0,
                        2 if i < 2100 => r.next() * 1e-5,
                        _ => [f32::NAN, f32::INFINITY, -1e30, 0.3][i % 4] * r.next(),
                    };
                    (0..n).map(|i| v(i, &mut rng)).collect()
                })
                .collect();
            for (i, bits) in [48_000, 70_001, 97_531, 256_000, 640_000, 660_000].into_iter().enumerate() {
                for o in [&[][..], &[("channel_coupling", "1"), ("cutoff", "20000")]] {
                    let y = decode(&encode(&eac3(SAMPLE_RATES[(i + kind) % 3], mask, bits, o), &x), &[]);
                    assert!(y.iter().flatten().all(|v| v.is_finite()));
                }
            }
        }
    }
}

#[test]
fn eac3_options() {
    let mask = FL | FR | FC | LFE | SL | SR;
    for bits in [100, 1_100_000] {
        assert!(Ac3Encoder::new(&eac3(48000, mask, bits, &[])).is_err());
    }
    let x = vec![tone(500.0, 48000, 3000); 6];
    // too little for the side information: an error and not a broken frame
    let mut e = Ac3Encoder::new(&eac3(48000, mask, 8000, &[])).unwrap();
    let f = AudioFrame::new(AudioData::F32(x.clone()), 48000);
    assert!(e.send_frame(&Frame::Audio(f)).and_then(|_| e.flush()).is_err());
    // bytes of ffmpeg's encoder up to the exponent strategies
    let start = |o: &[(&str, &str)]| encode(&eac3(48000, mask, 0, o), &x)[0].data[4..9].to_vec();
    let plain = start(&[]);
    assert_eq!([plain[0], plain[1], plain[2] & 0xfc], [0b0011_1111, 0b1000_0111, 0b1100_0000]);
    assert_eq!(start(&[("dmix_mode", "ltrt")]), [0b0011_1111, 0b1000_0111, 0b1101_0110, 0b1101_1101, 0b1000_0000]);
    assert_eq!(start(&[("ltrt_surmixlev", "0.5")])[2..], [0b1101_0010, 0b1101_1101, 0b1000_0000]);
    let x = &x[..2];
    let start = |o: &[(&str, &str)]| encode(&eac3(48000, FL | FR, 0, o), x)[0].data[4..9].to_vec();
    assert_eq!(start(&[("dsur_mode", "on")])[..4], [0b0011_0100, 0b1000_0111, 0b1100_1000, 0b0110_0000]);
    assert_eq!(start(&[("mixing_level", "90")])[..4], [0b0011_0100, 0b1000_0111, 0b1100_1000, 0b0100_0010]);
}
