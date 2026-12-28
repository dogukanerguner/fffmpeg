//! Self-contained tests: mux -> demux round trips, seeking, probing and hostile input.
mod common;
use common::*;
use fffmpeg_core::{
    AudioData, CodecId, Demuxer, Error, Input, Metadata, Options, Output, ProbeData, Registry, SampleFormat,
};
use fffmpeg_pcm::pcm;
use CodecId::*;

const RATE: u32 = 48000;

fn source(codec: CodecId, ch: usize, n: usize) -> AudioData {
    match pcm::pcm_layout(codec) {
        Some((bytes, fmt)) => noise(fmt, ch, n, if bytes == 3 { !0xff } else { !0 }),
        None => tone(ch, n, RATE),
    }
}

/// Encode + mux into memory (through a temporary file, the muxer owns its output).
fn make(reg: &Registry, tmp: &TempDir, format: &str, codec: CodecId, src: &AudioData, meta: &Metadata) -> Vec<u8> {
    let path = tmp.path(&format!("{format}-{}.bin", codec.name()));
    write_file(reg, format, &path, codec, src, RATE, meta);
    std::fs::read(&path).unwrap()
}

fn formats(reg: &Registry) -> Vec<(&'static str, Vec<CodecId>)> {
    ["wav", "w64", "aiff", "au", "caf"]
        .into_iter()
        .map(|f| {
            let d = reg.muxer_by_name(f).unwrap();
            (d.name, d.codecs.iter().copied().filter(|&c| !matches!(c, Mp2 | Mp3 | Ac3 | Alac)).collect())
        })
        .collect()
}

#[test]
fn every_container_and_codec_round_trips() {
    let reg = registry();
    let tmp = TempDir::new("rt");
    let mut meta = Metadata::new();
    meta.set("title", "Round trip");
    for (format, codecs) in formats(&reg) {
        for codec in codecs {
            if codec == AdpcmG722 {
                // (mono, and the result comes 22 samples late: see g722.rs and the corpus)
                continue;
            }
            if matches!(codec, Aac | Ac3 | Eac3 | Flac | Mp3 | Mp2) {
                // (WAV takes copies of these; their encoders are in other crates)
                continue;
            }
            for ch in [1usize, 2, 5] {
                if codec == AdpcmMs && ch > 2 {
                    continue;
                }
                // (w64 counts the padding of its data chunk to 8 bytes as audio, like ffmpeg:
                // a length that needs none)
                let n = if format == "w64" { 9008 } else { 9001 };
                let src = source(codec, ch, n);
                let bytes = make(&reg, &tmp, format, codec, &src, &meta);
                let what = format!("{format}/{codec}/{ch}ch");

                // probing picks the right demuxer from content alone
                let (desc, score) =
                    reg.probe(&ProbeData { buf: &bytes[..bytes.len().min(4096)], filename: "" }).unwrap();
                assert_eq!(desc.name, format, "{what}");
                assert!(score >= 99, "{what}: score {score}");

                for seekable in [true, false] {
                    let input = if seekable {
                        Input::from_memory(bytes.clone(), "mem")
                    } else {
                        Input::from_reader(Box::new(std::io::Cursor::new(bytes.clone())), "pipe")
                    };
                    let d = read_input(&reg, input, Some(format), &Options::new());
                    let p = &d.stream.params;
                    assert_eq!((p.codec_id, p.sample_rate, p.channels as usize), (codec, RATE, ch), "{what}");
                    assert_eq!(d.stream.duration, Some(n as i64), "{what} seekable={seekable}");
                    assert_eq!(d.stream.time_base, fffmpeg_core::Rational::new(1, RATE as i64));
                    if format != "w64" {
                        assert_eq!(d.metadata.get_ci("title"), Some("Round trip"), "{what}");
                    }
                    match codec {
                        AdpcmImaWav | AdpcmMs => {
                            // lossy, padded to whole blocks
                            assert!(d.data.samples() >= n && d.data.samples() < n + p.frame_size as usize, "{what}");
                            let (AudioData::S16(a), AudioData::S16(b)) = (&src, &d.data) else { panic!() };
                            let err: f64 = a
                                .iter()
                                .zip(b)
                                .flat_map(|(x, y)| x.iter().zip(y))
                                .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
                                .sum::<f64>()
                                / (n * ch) as f64;
                            assert!(err.sqrt() < 200.0, "{what}: rms error {}", err.sqrt());
                        }
                        PcmAlaw | PcmMulaw => {
                            let enc = pcm::encode_pcm(codec, &src).unwrap();
                            assert!(d.data == pcm::decode_pcm(codec, &enc, ch).unwrap(), "{what}");
                        }
                        _ => assert!(d.data == src, "{what} seekable={seekable}"),
                    }
                }
            }
        }
    }
}

#[test]
fn raw_formats_round_trip() {
    let reg = registry();
    let tmp = TempDir::new("raw-rt");
    for name in [
        "u8", "s8", "s16le", "s16be", "u16le", "u16be", "s24le", "s24be", "s32le", "s32be", "f32le", "f32be", "f64le",
        "f64be", "alaw", "mulaw",
    ] {
        let desc = reg.muxer_by_name(name).unwrap();
        let codec = desc.default_audio;
        assert_eq!(desc.codecs, &[codec]);
        let src = source(codec, 3, 5000);
        let path = tmp.path(name);
        write_file(&reg, name, &path, codec, &src, RATE, &Metadata::new());
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes == pcm::encode_pcm(codec, &src).unwrap(), "{name}: raw muxer must write the bare payload");
        let mut o = Options::new();
        o.set("ar", RATE.to_string());
        o.set("ac", "3");
        let d = read_file(&reg, &path, Some(name), &o);
        assert_eq!(d.stream.duration, Some(5000));
        assert_eq!(d.packets, 2);
        assert!(d.data == pcm::decode_pcm(codec, &bytes, 3).unwrap(), "{name}");

        // a trailing partial sample frame is never emitted
        let mut cut = bytes.clone();
        cut.truncate(bytes.len() - 1);
        let d = read_input(&reg, Input::from_memory(cut, "mem"), Some(name), &o);
        assert_eq!(d.data.samples(), 4999, "{name}");
    }
    // wrong codec for the format, and bad options
    let desc = reg.muxer_by_name("s16le").unwrap();
    let (st, _) = encode(&reg, PcmS16be, &source(PcmS16be, 1, 10), RATE, 10, &Options::new());
    let mut m = (desc.muxer.unwrap())(Output::memory(), &Options::new()).unwrap();
    assert!(m.write_header(&[st], &Metadata::new()).is_err());
    let open = reg.demuxer_by_name("s16le").unwrap().demuxer.unwrap();
    for (k, v) in [("ar", "0"), ("sample_rate", "x"), ("ac", "0"), ("channels", "-1"), ("ch_layout", "nope")] {
        let mut o = Options::new();
        o.set(k, v);
        assert!(matches!(open(Input::from_memory(vec![0; 64], "m"), &o), Err(Error::InvalidArgument(_))), "{k}={v}");
    }
    let mut o = Options::new();
    o.set("ch_layout", "5.1");
    let d = open(Input::from_memory(vec![0; 1200], "m"), &o).unwrap();
    assert_eq!((d.streams()[0].params.channels, d.streams()[0].duration), (6, Some(100)));
}

fn next_pts(d: &mut dyn Demuxer) -> Option<i64> {
    d.read_packet().ok().and_then(|p| p.pts)
}

#[test]
fn seeking() {
    let reg = registry();
    let tmp = TempDir::new("seek");
    let n = 48000 * 2;
    for (format, codec) in [
        ("wav", PcmS16le),
        ("wav", PcmS24le),
        ("wav", AdpcmImaWav),
        ("wav", AdpcmMs),
        ("w64", PcmF32le),
        ("aiff", PcmS16be),
        ("au", PcmMulaw),
        ("caf", PcmF64be),
        ("s16le", PcmS16le),
    ] {
        let src = source(codec, 2, n);
        let bytes = make(&reg, &tmp, format, codec, &src, &Metadata::new());
        let mut o = Options::new();
        o.set("ar", RATE.to_string());
        o.set("ac", "2");
        let open = reg.demuxer_by_name(format).unwrap().demuxer.unwrap();
        let mut d = open(Input::from_memory(bytes.clone(), "mem"), &o).unwrap();
        let what = format!("{format}/{codec}");
        assert_eq!(d.duration(), Some(2_000_000), "{what}");
        let st = d.streams()[0].clone();
        let spb = if codec.is_pcm() { 1 } else { st.params.frame_size as i64 };
        assert_eq!(next_pts(d.as_mut()), Some(0), "{what}");

        for target_us in [1_000_000i64, 250_000, 1_999_999, 0, 333_333] {
            d.seek(target_us).unwrap();
            let target = target_us * RATE as i64 / 1_000_000;
            let pts = next_pts(d.as_mut()).unwrap();
            assert!(pts <= target + 1 && pts > target - spb - 1, "{what}: seek {target_us} landed on {pts}");
            assert_eq!(pts % spb, 0, "{what}");
        }
        // decoded audio after a seek is the same audio as in a linear read
        d.seek(500_000).unwrap();
        let (tail, _) = decode_all(&reg, d.as_mut());
        let mut lin = open(Input::from_memory(bytes.clone(), "mem"), &o).unwrap();
        let (all, _) = decode_all(&reg, lin.as_mut());
        let from = 24000 / spb * spb;
        assert!(tail == all.slice(from as usize, usize::MAX / 2), "{what}: audio after seek differs");

        d.seek(-5).unwrap();
        assert_eq!(next_pts(d.as_mut()), Some(0), "{what}");
        d.seek(3_600_000_000).unwrap();
        assert!(matches!(d.read_packet(), Err(Error::Eof)), "{what}: seek past the end");

        // pipes cannot seek backwards
        let mut p = open(Input::from_reader(Box::new(std::io::Cursor::new(bytes)), "pipe"), &o).unwrap();
        assert!(p.seek(0).is_err(), "{what}");
    }
}

fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut v = id.to_vec();
    v.extend_from_slice(&(body.len() as u32).to_le_bytes());
    v.extend_from_slice(body);
    if body.len() % 2 == 1 {
        v.push(0);
    }
    v
}

fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
    let body: Vec<u8> = chunks.iter().flatten().copied().collect();
    let mut v = b"RIFF".to_vec();
    v.extend_from_slice(&(body.len() as u32 + 4).to_le_bytes());
    v.extend_from_slice(b"WAVE");
    v.extend(body);
    v
}

fn fmt16(tag: u16, ch: u16, rate: u32, bits: u16) -> Vec<u8> {
    let ba = ch * bits.div_ceil(8);
    let mut f = Vec::new();
    f.extend_from_slice(&tag.to_le_bytes());
    f.extend_from_slice(&ch.to_le_bytes());
    f.extend_from_slice(&rate.to_le_bytes());
    f.extend_from_slice(&(rate * ba as u32).to_le_bytes());
    f.extend_from_slice(&ba.to_le_bytes());
    f.extend_from_slice(&bits.to_le_bytes());
    f
}

fn open_wav(bytes: Vec<u8>, seekable: bool) -> fffmpeg_core::Result<Decoded> {
    let reg = registry();
    let open = reg.demuxer_by_name("wav").unwrap().demuxer.unwrap();
    let input = if seekable {
        Input::from_memory(bytes, "mem")
    } else {
        Input::from_reader(Box::new(std::io::Cursor::new(bytes)), "pipe")
    };
    let mut d = open(input, &Options::new())?;
    let (data, packets) = decode_all(&reg, d.as_mut());
    Ok(Decoded { data, stream: d.streams()[0].clone(), metadata: d.metadata().clone(), packets, format: "wav".into() })
}

#[test]
fn wav_layout_variants() {
    let pcm: Vec<u8> = (0..300u32).flat_map(|i| ((i * 37) as i16).to_le_bytes()).collect();
    let expect: Vec<i16> = (0..300u32).map(|i| (i * 37) as i16).collect();
    let info = {
        let mut b = b"INFO".to_vec();
        b.extend(chunk(b"INAM", b"Late title\0"));
        b.extend(chunk(b"IART", b"odd\0"));
        b.extend(chunk(b"IXYZ", b"custom\0"));
        b
    };

    // metadata and junk chunks around the audio, odd sized chunks, trailing LIST
    let file = riff(&[
        chunk(b"JUNK", &[1, 2, 3]),
        chunk(b"fmt ", &fmt16(1, 1, 8000, 16)),
        chunk(b"bext", &[0; 7]),
        chunk(b"data", &pcm),
        chunk(b"LIST", &info),
    ]);
    let d = open_wav(file.clone(), true).unwrap();
    assert_eq!(d.data, AudioData::S16(vec![expect.clone()]));
    assert_eq!(d.metadata.get_ci("title"), Some("Late title"));
    assert_eq!(d.metadata.get_ci("artist"), Some("odd"));
    assert_eq!(d.metadata.get_ci("IXYZ"), Some("custom"));
    assert_eq!(d.stream.duration, Some(300));
    // the same bytes from a pipe: audio is intact, the trailing tags are simply not seen
    let d = open_wav(file, false).unwrap();
    assert_eq!(d.data, AudioData::S16(vec![expect.clone()]));
    assert!(d.metadata.is_empty());

    // streaming sizes: data size 0 / 0xFFFFFFFF, RIFF size garbage
    for size in [0u32, 0xFFFF_FFFF] {
        let mut file = riff(&[chunk(b"fmt ", &fmt16(1, 1, 8000, 16)), chunk(b"data", &pcm)]);
        let at = file.len() - pcm.len() - 4;
        file[at..at + 4].copy_from_slice(&size.to_le_bytes());
        file[4..8].copy_from_slice(&size.to_le_bytes());
        for seekable in [true, false] {
            let d = open_wav(file.clone(), seekable).unwrap();
            assert_eq!(d.data, AudioData::S16(vec![expect.clone()]), "size {size:#x} seekable {seekable}");
            assert_eq!(d.stream.duration, seekable.then_some(300));
        }
    }

    // data size larger than the file (truncated download)
    let mut file = riff(&[chunk(b"fmt ", &fmt16(1, 1, 8000, 16)), chunk(b"data", &pcm)]);
    let at = file.len() - pcm.len() - 4;
    file[at..at + 4].copy_from_slice(&1_000_000u32.to_le_bytes());
    file.truncate(file.len() - 101); // also cuts a sample in half
    let d = open_wav(file, true).unwrap();
    assert_eq!(d.data, AudioData::S16(vec![expect[..249].to_vec()]));
    // 249.5 samples: ffmpeg states the rounded number
    assert_eq!(d.stream.duration, Some(250));

    // RIFX: everything big-endian
    let mut rifx = b"RIFX".to_vec();
    let be_pcm: Vec<u8> = expect.iter().flat_map(|s| s.to_be_bytes()).collect();
    let mut body = b"WAVEfmt ".to_vec();
    body.extend_from_slice(&16u32.to_be_bytes());
    for v in [1u16, 2] {
        body.extend_from_slice(&v.to_be_bytes());
    }
    body.extend_from_slice(&8000u32.to_be_bytes());
    body.extend_from_slice(&32000u32.to_be_bytes());
    for v in [4u16, 16] {
        body.extend_from_slice(&v.to_be_bytes());
    }
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(be_pcm.len() as u32).to_be_bytes());
    body.extend_from_slice(&be_pcm);
    rifx.extend_from_slice(&(body.len() as u32).to_be_bytes());
    rifx.extend(body);
    let d = open_wav(rifx, true).unwrap();
    assert_eq!(d.stream.params.codec_id, PcmS16be);
    assert_eq!(d.data, fffmpeg_core::AudioData::S16(fffmpeg_core::sample::deinterleave(&expect, 2)));

    // 12-bit samples in 16-bit containers, WAVE_FORMAT_EXTENSIBLE float with a channel mask
    let d = open_wav(riff(&[chunk(b"fmt ", &fmt16(1, 1, 8000, 12)), chunk(b"data", &pcm)]), true).unwrap();
    assert_eq!((d.stream.params.codec_id, d.stream.params.bits_per_sample), (PcmS16le, 12));
    let mut ext = fmt16(0xFFFE, 2, 8000, 32);
    ext.extend_from_slice(&22u16.to_le_bytes());
    ext.extend_from_slice(&32u16.to_le_bytes());
    ext.extend_from_slice(&3u32.to_le_bytes());
    ext.extend_from_slice(&[3, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
    let floats: Vec<u8> = [0.5f32, -0.25, 1.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    let d = open_wav(riff(&[chunk(b"fmt ", &ext), chunk(b"data", &floats)]), true).unwrap();
    assert_eq!(d.stream.params.codec_id, PcmF32le);
    assert_eq!(d.data, AudioData::F32(vec![vec![0.5, 1.0], vec![-0.25, 0.0]]));

    // errors, not panics
    for bad in [
        riff(&[chunk(b"data", &pcm)]),
        riff(&[chunk(b"fmt ", &fmt16(1, 1, 8000, 16))]),
        riff(&[chunk(b"fmt ", &fmt16(1, 0, 8000, 16)), chunk(b"data", &pcm)]),
        riff(&[chunk(b"fmt ", &fmt16(1, 1, 0, 16)), chunk(b"data", &pcm)]),
        riff(&[chunk(b"fmt ", &fmt16(1, 1, 8000, 72)), chunk(b"data", &pcm)]),
        riff(&[chunk(b"fmt ", &fmt16(0x1234, 1, 8000, 16)), chunk(b"data", &pcm)]),
        riff(&[chunk(b"fmt ", &fmt16(0x11, 2, 8000, 4)[..14]), chunk(b"data", &pcm)]),
        riff(&[chunk(b"fmt ", &[1, 0, 1]), chunk(b"data", &pcm)]),
        b"RIFF\x04\0\0\0WAVX".to_vec(),
        b"RIF".to_vec(),
    ] {
        assert!(open_wav(bad, true).is_err());
    }
}

#[test]
fn probes() {
    let reg = registry();
    let probe = |buf: &[u8], name: &str| reg.probe(&ProbeData { buf, filename: name }).map(|(d, s)| (d.name, s));
    assert_eq!(probe(b"RIFF\0\0\0\0WAVEfmt ", ""), Some(("wav", 99)));
    assert_eq!(probe(b"RIFF\0\0\0\0WAVEfmt ", "a.wav"), Some(("wav", 100)));
    assert_eq!(probe(b"RF64\xff\xff\xff\xffWAVEds64", ""), Some(("wav", 100)));
    assert_eq!(probe(b"RIFF\0\0\0\0AVI LIST", ""), None);
    assert_eq!(probe(b"FORM\0\0\0\0AIFCFVER", ""), Some(("aiff", 100)));
    assert_eq!(probe(b"FORM\0\0\0\0ILBMBMHD", ""), None);
    assert_eq!(probe(b"caff\0\x01\0\0desc\0\0\0\0\0\0\0\x20", ""), Some(("caf", 100)));
    assert_eq!(probe(b".snd\0\0\0\x18\xff\xff\xff\xff\0\0\0\x03\0\0\xac\x44\0\0\0\x02", ""), Some(("au", 100)));
    assert_eq!(probe(b".snd", ""), None);
    assert_eq!(probe(b"", "x.w64").map(|p| p.0), Some("w64"));
    assert_eq!(probe(b"", "x.sw").map(|p| p.0), Some("s16le"));
    assert_eq!(probe(b"", "x.ul").map(|p| p.0), Some("mulaw"));
    assert_eq!(probe(&[0u8; 64], ""), None);
}

/// Truncations and byte corruptions of valid files must give errors or audio, never a panic
/// or a huge allocation.
#[test]
fn hostile_input() {
    let reg = registry();
    let tmp = TempDir::new("fuzz");
    let mut meta = Metadata::new();
    meta.set("title", "T");
    meta.set("artist", "A");
    let mut rng = Rng(0xC0FFEE);
    let mut opened = 0usize;
    for (format, codec) in [
        ("wav", PcmS16le),
        ("wav", PcmF32le),
        ("wav", AdpcmImaWav),
        ("wav", AdpcmMs),
        ("w64", PcmS24le),
        ("w64", AdpcmMs),
        ("aiff", PcmS16be),
        ("aiff", PcmF64be),
        ("au", PcmAlaw),
        ("caf", PcmS24le),
    ] {
        let src = source(codec, 2, 1500);
        let good = make(&reg, &tmp, format, codec, &src, &meta);
        let header = good.len().min(160);
        let open = reg.demuxer_by_name(format).unwrap().demuxer.unwrap();
        let mut run = |bytes: Vec<u8>, seekable: bool| {
            let input = if seekable {
                Input::from_memory(bytes, "mem")
            } else {
                Input::from_reader(Box::new(std::io::Cursor::new(bytes)), "pipe")
            };
            let Ok(mut d) = open(input, &Options::new()) else { return };
            opened += 1;
            let st = d.streams()[0].clone();
            assert!(st.params.channels > 0 && st.params.sample_rate > 0);
            let mut dec = reg.make_decoder(&st.params, &Options::new()).ok();
            let mut bytes_seen = 0usize;
            for _ in 0..10_000 {
                match d.read_packet() {
                    Ok(p) => {
                        bytes_seen += p.data.len();
                        assert!(bytes_seen <= 1 << 22, "{format}: more payload than the file holds");
                        if let Some(dec) = dec.as_mut() {
                            if st.params.channels <= 64 {
                                let _ = dec.send_packet(&p);
                                while dec.receive_frame().is_ok() {}
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = d.seek(10_000);
            let _ = d.read_packet();
            let _ = d.seek(i64::MAX);
            let _ = d.read_packet();
            let _ = d.seek(i64::MIN);
        };
        for len in (0..header).chain([good.len() - 1, good.len() - 7]) {
            run(good[..len].to_vec(), true);
            run(good[..len].to_vec(), false);
        }
        for at in 0..header {
            for v in [0x00u8, 0xFF, 0x7F, 0x80, good[at].wrapping_add(1), rng.next() as u8] {
                let mut b = good.clone();
                b[at] = v;
                run(b.clone(), true);
                if at % 3 == 0 {
                    run(b, false);
                }
            }
        }
        // multi-byte damage
        for _ in 0..400 {
            let mut b = good.clone();
            for _ in 0..1 + rng.next() % 6 {
                let at = rng.next() as usize % header;
                b[at] = rng.next() as u8;
            }
            run(b, rng.next() % 2 == 0);
        }
    }
    assert!(opened > 1000, "the corruption corpus should still contain many readable files ({opened})");
}

#[test]
fn muxers_reject_what_they_cannot_store() {
    let reg = registry();
    let (st_be, pk) = encode(&reg, PcmS16be, &source(PcmS16be, 2, 100), RATE, 100, &Options::new());
    let (st_le, _) = encode(&reg, PcmS24le, &source(PcmS24le, 2, 100), RATE, 100, &Options::new());
    for (format, st) in [("wav", &st_be), ("w64", &st_be), ("aiff", &st_le), ("au", &st_le)] {
        let mut m = (reg.muxer_by_name(format).unwrap().muxer.unwrap())(Output::memory(), &Options::new()).unwrap();
        assert!(m.write_packet(&pk[0]).is_err(), "{format}: packet before header");
        assert!(
            matches!(m.write_header(std::slice::from_ref(st), &Metadata::new()), Err(Error::Unsupported(_))),
            "{format}"
        );
        assert!(m.write_header(&[], &Metadata::new()).is_err(), "{format}: no streams");
        assert!(m.write_header(&[st.clone(), st.clone()], &Metadata::new()).is_err(), "{format}: two streams");
    }
    let mut o = Options::new();
    o.set("rf64", "sometimes");
    assert!((reg.muxer_by_name("wav").unwrap().muxer.unwrap())(Output::memory(), &o).is_err());
}

#[test]
fn canonical_wav_header() {
    // 16-bit stereo PCM must produce the classic 44 byte header.
    let reg = registry();
    let tmp = TempDir::new("hdr");
    let src = AudioData::S16(vec![vec![1, 2, 3], vec![-1, -2, -3]]);
    let path = tmp.path("a.wav");
    write_file(&reg, "wav", &path, PcmS16le, &src, 44100, &Metadata::new());
    let b = std::fs::read(&path).unwrap();
    let mut want = b"RIFF".to_vec();
    want.extend_from_slice(&48u32.to_le_bytes());
    want.extend_from_slice(b"WAVEfmt ");
    want.extend_from_slice(&16u32.to_le_bytes());
    want.extend(fmt16(1, 2, 44100, 16));
    want.extend_from_slice(b"data");
    want.extend_from_slice(&12u32.to_le_bytes());
    for (l, r) in [(1i16, -1i16), (2, -2), (3, -3)] {
        want.extend_from_slice(&l.to_le_bytes());
        want.extend_from_slice(&r.to_le_bytes());
    }
    assert_eq!(b, want);
    let _ = SampleFormat::S16;
}
