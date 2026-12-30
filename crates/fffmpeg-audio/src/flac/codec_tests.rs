//! Tests for the FLAC codec and container (round trips and ffmpeg interop).
use super::decoder::make_decoder;
use super::encoder::{block_size, FlacEncoder};
use super::format;
use super::*;
use crate::util::testutil::{ffmpeg, have, synth, TempDir};
use crate::util::Md5;
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, Demuxer, Encoder, EncoderConfig, Frame, Input, Metadata, Options,
    Output, Packet, Rational, SampleFormat, Stream,
};

pub(crate) struct Encoded {
    pub packets: Vec<Packet>,
    pub params: CodecParameters,
    pub initial_params: CodecParameters,
}

/// Encode right-justified planar samples of `bits` bits.
pub(crate) fn encode(pcm: &[Vec<i32>], rate: u32, bits: u32, level: u32, threads: usize, chunk: usize) -> Encoded {
    let fmt = if bits <= 16 { SampleFormat::S16 } else { SampleFormat::S32 };
    let mut p = CodecParameters::audio(CodecId::Flac, rate, pcm.len() as u16, fmt);
    p.bits_per_sample = bits;
    let mut cfg = EncoderConfig::new(p, Rational::new(1, rate as i64));
    cfg.options.set("compression_level", level.to_string());
    cfg.threads = threads;
    let mut enc = FlacEncoder::new(&cfg).unwrap();
    let initial_params = enc.params().clone();
    let total = pcm[0].len();
    let mut packets = Vec::new();
    let mut pos = 0;
    while pos < total {
        let n = chunk.min(total - pos);
        let data = if bits <= 16 {
            AudioData::S16(pcm.iter().map(|c| c[pos..pos + n].iter().map(|&v| v as i16).collect()).collect())
        } else {
            AudioData::S32(pcm.iter().map(|c| c[pos..pos + n].iter().map(|&v| v << (32 - bits)).collect()).collect())
        };
        let mut f = AudioFrame::new(data, rate);
        f.pts = Some(pos as i64);
        enc.send_frame(&Frame::Audio(f)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            packets.push(p);
        }
        pos += n;
    }
    enc.flush().unwrap();
    loop {
        match enc.receive_packet() {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert!(e.is_eof());
                break;
            }
        }
    }
    Encoded { packets, params: enc.params().clone(), initial_params }
}

/// Decode packets back to right-justified planar samples.
pub(crate) fn decode(params: &CodecParameters, packets: &[Packet]) -> Vec<Vec<i32>> {
    let mut dec = make_decoder(params, &Options::new()).unwrap();
    let mut out: Vec<Vec<i32>> = Vec::new();
    let bits = StreamInfo::from_extradata(&params.extradata).unwrap().bits_per_sample as u32;
    let mut expect_pts = packets.first().and_then(|p| p.pts).unwrap_or(0);
    for p in packets {
        dec.send_packet(p).unwrap();
        let f = dec.receive_frame().unwrap().into_audio().unwrap();
        assert_eq!(f.pts, Some(expect_pts));
        expect_pts += f.samples() as i64;
        let planes: Vec<Vec<i32>> = match &f.data {
            AudioData::S16(v) => v.iter().map(|c| c.iter().map(|&s| (s as i32) >> (16 - bits)).collect()).collect(),
            AudioData::S32(v) => v.iter().map(|c| c.iter().map(|&s| s >> (32 - bits)).collect()).collect(),
            _ => panic!("unexpected sample format"),
        };
        if out.is_empty() {
            out = planes;
        } else {
            for (o, p) in out.iter_mut().zip(planes) {
                o.extend(p);
            }
        }
        assert!(dec.receive_frame().unwrap_err().is_again());
    }
    out
}

fn pcm_md5(pcm: &[Vec<i32>], bits: u32) -> [u8; 16] {
    let bytes = bits.div_ceil(8) as usize;
    let mut raw = Vec::new();
    for i in 0..pcm[0].len() {
        for c in pcm {
            raw.extend_from_slice(&c[i].to_le_bytes()[..bytes]);
        }
    }
    Md5::digest(&raw)
}

fn noise(channels: usize, samples: usize, bits: u32, mut seed: u64) -> Vec<Vec<i32>> {
    (0..channels)
        .map(|_| {
            (0..samples)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 32) as i32) >> (32 - bits)
                })
                .collect()
        })
        .collect()
}

fn check_roundtrip(pcm: &[Vec<i32>], rate: u32, bits: u32, level: u32, threads: usize) -> usize {
    let enc = encode(pcm, rate, bits, level, threads, 3000);
    let total = pcm[0].len();
    assert_eq!(enc.packets.len(), total.div_ceil(block_size(rate, level)));
    let mut pts = 0;
    for p in &enc.packets {
        assert_eq!(p.pts, Some(pts));
        assert!(p.key);
        pts += p.duration;
    }
    assert_eq!(pts as usize, total);
    let si = StreamInfo::from_extradata(&enc.params.extradata).unwrap();
    assert_eq!(si.total_samples as usize, total);
    assert_eq!(si.md5, pcm_md5(pcm, bits), "STREAMINFO MD5");
    assert_eq!(si.max_frame_size as usize, enc.packets.iter().map(|p| p.data.len()).max().unwrap());
    assert_eq!(si.min_frame_size as usize, enc.packets.iter().map(|p| p.data.len()).min().unwrap());
    // Decoding works with the initial as well as the final extradata.
    let back = decode(&enc.initial_params, &enc.packets);
    assert_eq!(back.len(), pcm.len());
    for (c, (a, b)) in back.iter().zip(pcm).enumerate() {
        assert!(a == b, "channel {c} differs (bits {bits}, level {level})");
    }
    enc.packets.iter().map(|p| p.data.len()).sum()
}

#[test]
fn roundtrip_all_levels() {
    let pcm = synth(2, 30_000, 44100, 16);
    let mut sizes = Vec::new();
    for level in 0..=12 {
        sizes.push(check_roundtrip(&pcm, 44100, 16, level, 0));
    }
    let raw = 30_000 * 4;
    assert!(sizes[5] < raw / 2, "level 5 should compress: {sizes:?}");
    assert!(sizes[8] <= sizes[5] && sizes[5] <= sizes[0], "sizes should shrink with the level: {sizes:?}");
}

#[test]
fn roundtrip_depths_and_layouts() {
    for &(bits, ch, rate) in &[
        (16u32, 1usize, 8000u32),
        (24, 2, 96000),
        (24, 6, 48000),
        (20, 2, 44100),
        (32, 2, 48000),
        (16, 8, 44100),
        (24, 1, 12345),
    ] {
        let pcm = synth(ch, 10_000, rate, bits);
        for level in [0, 5, 8, 12] {
            check_roundtrip(&pcm, rate, bits, level, 0);
        }
    }
}

#[test]
fn roundtrip_special_signals() {
    for bits in [16u32, 24, 32] {
        // white noise (verbatim), silence, DC, wasted bits, extreme values, tiny blocks
        let full = noise(2, 9000, bits, 7);
        check_roundtrip(&full, 44100, bits, 5, 1);
        check_roundtrip(&full, 44100, bits, 12, 0);
        let silence = vec![vec![0i32; 9000]; 2];
        let size = check_roundtrip(&silence, 44100, bits, 5, 0);
        assert!(size < 100, "silence should be constant subframes, got {size} bytes");
        let dc = vec![vec![-1234i32; 5000], vec![77i32; 5000]];
        check_roundtrip(&dc, 44100, bits, 5, 0);
        let wasted: Vec<Vec<i32>> =
            synth(2, 9000, 44100, bits - 4).into_iter().map(|c| c.into_iter().map(|v| v << 4).collect()).collect();
        let w = check_roundtrip(&wasted, 44100, bits, 5, 0);
        let plain = check_roundtrip(&synth(2, 9000, 44100, bits), 44100, bits, 5, 0);
        assert!(w < plain, "wasted bits should be exploited ({w} vs {plain})");
        let (lo, hi) = (-(1i64 << (bits - 1)) as i32, ((1i64 << (bits - 1)) - 1) as i32);
        let square: Vec<i32> = (0..9000).map(|i| if (i / 37) % 2 == 0 { lo } else { hi }).collect();
        let anti: Vec<i32> = square.iter().map(|&v| if v == lo { hi } else { lo }).collect();
        for level in [0, 3, 5, 8, 12] {
            check_roundtrip(&[square.clone(), anti.clone()], 44100, bits, level, 0);
            check_roundtrip(&[square.clone(), square.clone()], 44100, bits, level, 0);
        }
        for n in [1usize, 2, 5, 6, 63, 64, 65, 4095, 4096, 4097] {
            check_roundtrip(&synth(2, n, 44100, bits), 44100, bits, 8, 0);
            check_roundtrip(&noise(1, n, bits, n as u64), 44100, bits, 5, 0);
        }
    }
}

#[test]
fn threads_do_not_change_output() {
    let pcm = synth(2, 200_000, 44100, 16);
    let a = encode(&pcm, 44100, 16, 5, 1, 1024);
    let b = encode(&pcm, 44100, 16, 5, 4, 7777);
    let c = encode(&pcm, 44100, 16, 5, 0, 100_000);
    assert_eq!(a.packets.len(), b.packets.len());
    for ((x, y), z) in a.packets.iter().zip(&b.packets).zip(&c.packets) {
        assert_eq!(x.data, y.data);
        assert_eq!(x.data, z.data);
        assert_eq!(x.pts, y.pts);
    }
    assert_eq!(a.params.extradata, b.params.extradata);
}

fn mux_to_file(enc: &Encoded, meta: &Metadata, path: &str) {
    let mut m = format::create(Output::create(path).unwrap(), &Options::new()).unwrap();
    let st = Stream::new(0, enc.initial_params.clone(), Rational::new(1, 44100));
    m.write_header(&[st], meta).unwrap();
    for p in &enc.packets {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
}

fn demux_all(path: &str) -> (Box<dyn Demuxer>, Vec<Packet>) {
    let mut d = format::open(Input::open(path).unwrap(), &Options::new()).unwrap();
    let mut packets = Vec::new();
    loop {
        match d.read_packet() {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert!(e.is_eof(), "{e}");
                break;
            }
        }
    }
    (d, packets)
}

#[test]
fn container_roundtrip_patches_streaminfo() {
    let dir = TempDir::new("flac-rt");
    let pcm = synth(2, 100_000, 44100, 16);
    let enc = encode(&pcm, 44100, 16, 5, 0, 4096);
    let mut meta = Metadata::new();
    meta.set("title", "Round trip");
    meta.set("artist", "FFFmpeg");
    meta.set("track", "4");
    let path = dir.path("rt.flac");
    mux_to_file(&enc, &meta, &path);
    let (d, packets) = demux_all(&path);
    assert_eq!(d.metadata().get("title"), Some("Round trip"));
    assert_eq!(d.metadata().get("track"), Some("4"));
    let st = &d.streams()[0];
    assert_eq!(st.duration, Some(100_000));
    assert_eq!(d.duration(), Some((100_000f64 * 1e6 / 44100.0).round() as i64));
    // The trailer replaced the initial STREAMINFO with the encoder's final one (MD5 included).
    assert_eq!(st.params.extradata, enc.params.extradata);
    let si = StreamInfo::from_extradata(&st.params.extradata).unwrap();
    assert_eq!(si.md5, pcm_md5(&pcm, 16));
    assert_eq!(packets.len(), enc.packets.len());
    for (a, b) in packets.iter().zip(&enc.packets) {
        assert_eq!(a.data, b.data);
        assert_eq!(a.pts, b.pts);
        assert_eq!(a.duration, b.duration);
    }
    assert_eq!(decode(&st.params, &packets), pcm);
}

#[test]
fn seeking_lands_on_the_right_frame() {
    let dir = TempDir::new("flac-seek");
    let pcm = synth(2, 44100 * 30, 44100, 16);
    let enc = encode(&pcm, 44100, 16, 3, 0, 65536);
    let path = dir.path("seek.flac");
    mux_to_file(&enc, &Metadata::new(), &path);
    let mut d = format::open(Input::open(&path).unwrap(), &Options::new()).unwrap();
    for target_s in [12.345f64, 0.0, 29.9, 3.0, 1000.0, 17.0] {
        d.seek((target_s * 1e6) as i64).unwrap();
        let p = d.read_packet().unwrap();
        let target = ((target_s * 44100.0) as i64).min(44100 * 30 - 1);
        let pts = p.pts.unwrap();
        assert!(pts <= target && target < pts + p.duration, "seek to {target}: got frame at {pts}");
        assert_eq!(pts % block_size(44100, 3) as i64, 0);
        // The data is really that frame.
        assert_eq!(p.data, enc.packets[(pts / block_size(44100, 3) as i64) as usize].data);
    }
}

#[test]
fn corrupt_input_never_panics() {
    let pcm = synth(2, 20_000, 44100, 16);
    let enc = encode(&pcm, 44100, 16, 8, 1, 4096);
    let mut seed = 99u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize
    };
    let mut scratch = Vec::new();
    for round in 0..3000 {
        let mut data = enc.packets[round % enc.packets.len()].data.clone();
        match round % 3 {
            0 => {
                let i = rnd() % data.len();
                data[i] ^= 1 << (rnd() % 8);
            }
            1 => data.truncate(rnd() % data.len()),
            _ => {
                for _ in 0..8 {
                    let i = rnd() % data.len();
                    data[i] = rnd() as u8;
                }
            }
        }
        // Skip the CRC-8 / CRC-16 protection by exercising the subframe decoder on damaged data:
        // any result is fine as long as nothing panics.
        let _ = super::decoder::decode_frame(&data, None, &mut scratch);
    }
    // A damaged file must still demux without panicking.
    let dir = TempDir::new("flac-fuzz");
    let path = dir.path("x.flac");
    mux_to_file(&enc, &Metadata::new(), &path);
    let good = std::fs::read(&path).unwrap();
    for round in 0..40 {
        let mut bad = good.clone();
        for _ in 0..(1 + round % 5) {
            let i = rnd() % bad.len();
            bad[i] = rnd() as u8;
        }
        if round % 4 == 0 {
            bad.truncate(rnd() % bad.len());
        }
        if let Ok(mut d) = format::open(Input::from_memory(bad, "bad.flac"), &Options::new()) {
            let mut n = 0;
            while let Ok(p) = d.read_packet() {
                let _ = super::decoder::decode_frame(&p.data, None, &mut scratch);
                n += 1;
                assert!(n < 10_000);
            }
            let _ = d.seek(100_000);
            let _ = d.read_packet();
        }
    }
}

/// Decode a file with our demuxer + decoder into interleaved little-endian PCM.
fn our_decode_file(path: &str) -> (Vec<u8>, StreamInfo, usize) {
    let (d, packets) = demux_all(path);
    let params = d.streams()[0].params.clone();
    let si = StreamInfo::from_extradata(&params.extradata).unwrap();
    let mut dec = make_decoder(&params, &Options::new()).unwrap();
    let mut raw = Vec::new();
    for p in &packets {
        dec.send_packet(p).unwrap();
        let f = dec.receive_frame().unwrap().into_audio().unwrap();
        match &f.data {
            AudioData::S16(v) => {
                for i in 0..v[0].len() {
                    for c in v {
                        raw.extend_from_slice(&c[i].to_le_bytes());
                    }
                }
            }
            AudioData::S32(v) => {
                for i in 0..v[0].len() {
                    for c in v {
                        raw.extend_from_slice(&c[i].to_le_bytes());
                    }
                }
            }
            _ => panic!(),
        }
    }
    (raw, si, packets.len())
}

#[test]
fn decodes_ffmpeg_files_bit_exactly() {
    if !have("ffmpeg") {
        eprintln!("ffmpeg not found: skipping");
        return;
    }
    let dir = TempDir::new("flac-ff");
    let src = "sine=frequency=440:sample_rate=44100:duration=3,aeval=val(0)*0.5+0.2*sin(2*PI*t*1777)+0.05*random(0)|val(0)*0.3-0.1*random(1)+0.2*sin(2*PI*t*333):c=stereo";
    let cases: &[(&str, &[&str], &str)] = &[
        ("s16-l5", &["-c:a", "flac", "-sample_fmt", "s16"], "s16le"),
        ("s16-l0", &["-c:a", "flac", "-sample_fmt", "s16", "-compression_level", "0"], "s16le"),
        (
            "s16-l12",
            &["-c:a", "flac", "-sample_fmt", "s16", "-compression_level", "12", "-lpc_type", "cholesky"],
            "s16le",
        ),
        ("s24", &["-c:a", "flac", "-sample_fmt", "s32"], "s32le"),
        ("s24-var", &["-c:a", "flac", "-sample_fmt", "s32", "-compression_level", "8", "-frame_size", "1000"], "s32le"),
        ("mono-8k", &["-c:a", "flac", "-sample_fmt", "s16", "-ac", "1", "-ar", "8000", "-ch_mode", "indep"], "s16le"),
        ("51", &["-c:a", "flac", "-sample_fmt", "s16", "-ac", "6", "-ar", "48000"], "s16le"),
        ("71-24", &["-c:a", "flac", "-ac", "8", "-ar", "96000", "-sample_fmt", "s32"], "s32le"),
        ("ms", &["-c:a", "flac", "-sample_fmt", "s16", "-ch_mode", "mid_side", "-frame_size", "4608"], "s16le"),
        ("ls", &["-c:a", "flac", "-sample_fmt", "s16", "-ch_mode", "left_side", "-frame_size", "192"], "s16le"),
        ("rs", &["-c:a", "flac", "-sample_fmt", "s16", "-ch_mode", "right_side", "-frame_size", "777"], "s16le"),
        (
            "s32",
            &["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "32", "-strict", "experimental"],
            "s32le",
        ),
    ];
    for (name, args, pcm_fmt) in cases {
        let flac = dir.path(&format!("{name}.flac"));
        let pcm = dir.path(&format!("{name}.pcm"));
        let mut a = vec!["-f", "lavfi", "-i", src];
        a.extend_from_slice(args);
        a.extend_from_slice(&["-metadata", "title=Interop", flac.as_str()]);
        ffmpeg(&a);
        ffmpeg(&["-i", &flac, "-f", pcm_fmt, &pcm]);
        let expect = std::fs::read(&pcm).unwrap();
        let (ours, si, frames) = our_decode_file(&flac);
        assert!(frames > 0);
        assert_eq!(ours.len(), expect.len(), "{name}: decoded size ({frames} frames, {si:?})");
        assert!(ours == expect, "{name}: decoded PCM differs from ffmpeg");
        // MD5 of the un-justified samples must match STREAMINFO.
        let bytes = (si.bits_per_sample as usize).div_ceil(8);
        let width = if si.bits_per_sample <= 16 { 2 } else { 4 };
        let shift = (width * 8 - si.bits_per_sample as usize) as u32;
        let mut md5 = Md5::new();
        let mut tmp = Vec::with_capacity(ours.len());
        for s in ours.chunks_exact(width) {
            let v = if width == 2 {
                i16::from_le_bytes([s[0], s[1]]) as i32
            } else {
                i32::from_le_bytes([s[0], s[1], s[2], s[3]])
            };
            tmp.extend_from_slice(&(v >> shift).to_le_bytes()[..bytes]);
        }
        md5.update(&tmp);
        assert_eq!(md5.finish(), si.md5, "{name}: MD5 vs STREAMINFO");
        let (d, _) = demux_all(&flac);
        assert_eq!(d.metadata().get_ci("title"), Some("Interop"), "{name}");
        assert_eq!(d.streams()[0].duration, Some(si.total_samples as i64));
    }
}

#[test]
fn ffmpeg_decodes_our_files() {
    if !have("ffmpeg") || !have("ffprobe") {
        eprintln!("ffmpeg not found: skipping");
        return;
    }
    let dir = TempDir::new("flac-ours");
    for &(bits, ch, rate, level) in &[
        (16u32, 2usize, 44100u32, 5u32),
        (24, 2, 48000, 8),
        (16, 1, 22050, 0),
        (24, 6, 96000, 12),
        (32, 2, 48000, 5),
        (16, 2, 44100, 12),
    ] {
        let pcm = synth(ch, 70_000, rate, bits);
        let enc = encode(&pcm, rate, bits, level, 0, 5000);
        let path = dir.path(&format!("o-{bits}-{ch}-{level}.flac"));
        let mut meta = Metadata::new();
        meta.set("title", "Ours");
        meta.set("album_artist", "Någon");
        mux_to_file(&enc, &meta, &path);
        let out = dir.path("out.pcm");
        let fmt = if bits <= 16 { "s16le" } else { "s32le" };
        ffmpeg(&["-xerror", "-err_detect", "crccheck+explode", "-i", &path, "-f", fmt, &out]);
        let got = std::fs::read(&out).unwrap();
        let mut expect = Vec::with_capacity(got.len());
        for i in 0..pcm[0].len() {
            for c in &pcm {
                if bits <= 16 {
                    expect.extend_from_slice(&(c[i] as i16).to_le_bytes());
                } else {
                    expect.extend_from_slice(&(c[i] << (32 - bits)).to_le_bytes());
                }
            }
        }
        assert!(got == expect, "ffmpeg decodes {bits}-bit {ch}ch level {level} differently");
        let probe = crate::util::testutil::ffprobe(&[
            "-show_entries",
            "format=duration:format_tags=title,album_artist:stream=codec_name,sample_rate,channels,bits_per_raw_sample",
            "-of",
            "default=nw=1",
            &path,
        ]);
        assert!(probe.contains("codec_name=flac"), "{probe}");
        assert!(probe.contains(&format!("sample_rate={rate}")), "{probe}");
        assert!(probe.contains(&format!("channels={ch}")), "{probe}");
        assert!(probe.contains(&format!("bits_per_raw_sample={bits}")), "{probe}");
        assert!(probe.to_lowercase().contains("tag:title=ours"), "{probe}");
        assert!(probe.contains("Någon"), "{probe}");
        let dur: f64 = probe.lines().find_map(|l| l.strip_prefix("duration=")).unwrap().parse().unwrap();
        assert!((dur - 70_000.0 / rate as f64).abs() < 1e-3, "{probe}");
    }
}

/// The transposed LPC restoration must equal the direct form bit for bit, for every
/// order, in 32 and 64 bit arithmetic, including wrapping sums and tiny blocks.
#[test]
fn lpc_restore_matches_the_direct_form() {
    use super::decoder::{restore_lpc_direct, restore_lpc_for_tests};
    let mut seed = 0x1234_5678u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for order in 1..=32usize {
        for round in 0..24 {
            let wide = round % 2 == 1;
            // from tame 16 bit material to values that wrap the accumulator
            let (amp, cmax) = match round / 2 % 4 {
                0 => (1 << 8, 1 << 6),
                1 => (1 << 15, 1 << 11),
                2 => (1 << 23, 1 << 14),
                _ => (i32::MAX, 1 << 14),
            };
            let len = [order, order + 1, order + 7, 64, 500][round % 5].max(order);
            let coefs: Vec<i32> = (0..order).map(|_| (next() % (2 * cmax as u32)) as i32 - cmax).collect();
            let shift = next() % 15;
            let mut a: Vec<i32> = (0..len).map(|_| (next() as i64 % (2 * amp as i64) - amp as i64) as i32).collect();
            let mut b = a.clone();
            restore_lpc_direct(&mut a, &coefs, shift, true);
            if !wide {
                // 32 bit accumulation is only used when it cannot overflow; compare it
                // with the direct 32 bit form (wrapping the same way) instead.
                a = b.clone();
                restore_lpc_direct(&mut a, &coefs, shift, false);
            }
            restore_lpc_for_tests(&mut b, &coefs, shift, wide);
            assert_eq!(a, b, "order {order} round {round}");
        }
    }
}

/// Rice codes with long unary parts, all parameters and frame ends: the fast decoding
/// loop must agree with the encoder for every block.
#[test]
fn spiky_residuals_round_trip() {
    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for (bits, fmt) in [(16u32, SampleFormat::S16), (24, SampleFormat::S32), (32, SampleFormat::S32)] {
        // mostly tiny values with rare full-scale spikes: small Rice parameters and
        // unary runs far beyond the fast path's reach
        let n = 40_000usize;
        let planes: Vec<Vec<i32>> = (0..2)
            .map(|_| {
                (0..n)
                    .map(|i| {
                        let r = next();
                        let small = (r % 5) as i32 - 2;
                        let v = if r % 97 == 0 {
                            (next() as i32) >> (32 - bits)
                        } else {
                            small * (1 + (i / 9000) as i32 * 40)
                        };
                        v << (32 - bits)
                    })
                    .collect()
            })
            .collect();
        let data = if bits == 16 {
            AudioData::S16(planes.iter().map(|p| p.iter().map(|&v| (v >> 16) as i16).collect()).collect())
        } else {
            AudioData::S32(planes.clone())
        };
        let mut params = CodecParameters::audio(CodecId::Flac, 44100, 2, fmt);
        params.bits_per_sample = bits;
        let mut enc = FlacEncoder::new(&EncoderConfig::new(params, Rational::new(1, 44100))).unwrap();
        let mut frame = AudioFrame::new(data.clone(), 44100);
        frame.pts = Some(0);
        enc.send_frame(&Frame::Audio(frame)).unwrap();
        enc.flush().unwrap();
        let mut dec = make_decoder(enc.params(), &Options::new()).unwrap();
        let mut got: Option<AudioData> = None;
        while let Ok(p) = enc.receive_packet() {
            dec.send_packet(&p).unwrap();
            let f = dec.receive_frame().unwrap().into_audio().unwrap();
            match &mut got {
                Some(g) => g.append(&f.data).unwrap(),
                None => got = Some(f.data),
            }
        }
        assert!(got.unwrap() == data, "{bits} bit");
    }
}

/// More than 24 bits only with `-strict -2`, and not for what is known to have fewer.
#[test]
fn width_of_the_samples() {
    for (strict, raw, fmt, bits) in [
        (false, None, SampleFormat::S32, 24),
        (false, Some("32"), SampleFormat::S32, 24),
        (true, None, SampleFormat::S32, 32),
        (true, None, SampleFormat::F32, 32),
        (true, Some("32"), SampleFormat::S32, 32),
        (true, Some("24"), SampleFormat::S32, 24),
        (true, Some("20"), SampleFormat::S32, 24),
        (true, Some("32"), SampleFormat::S16, 16),
    ] {
        let mut cfg = EncoderConfig::new(CodecParameters::audio(CodecId::Flac, 48000, 1, fmt), Rational::new(1, 48000));
        if strict {
            cfg.options.set("strict", "experimental");
        }
        if let Some(raw) = raw {
            cfg.options.set("bits_per_raw_sample", raw);
        }
        assert_eq!(FlacEncoder::new(&cfg).unwrap().params().bits_per_sample, bits, "{strict} {raw:?} {fmt:?}");
    }
}
