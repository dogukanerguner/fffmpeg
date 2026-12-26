//! Bit-exactness against the system ffmpeg / ffprobe. Every test skips when they are missing.
mod common;
use common::*;
use fffmpeg_core::{AudioData, CodecId, Input, Metadata, Options, Output, SampleFormat};
use fffmpeg_pcm::pcm;

macro_rules! need_ffmpeg {
    () => {
        if ffmpeg_path().is_none() || ffprobe_path().is_none() {
            eprintln!("skipping: ffmpeg / ffprobe not found");
            return;
        }
    };
}

const RATE: u32 = 44100;
const N: usize = 10007;

fn source(codec: CodecId, ch: usize) -> AudioData {
    source_n(codec, ch, N)
}

fn source_n(codec: CodecId, ch: usize, n: usize) -> AudioData {
    let (bytes, fmt) = pcm::pcm_layout(codec).unwrap();
    noise(fmt, ch, n, if bytes == 3 { !0xff } else { !0 })
}

fn lossless(codec: CodecId) -> bool {
    !matches!(codec, CodecId::PcmAlaw | CodecId::PcmMulaw)
}

/// What a decoder must produce for `src` encoded with `codec`.
fn expected_decode(codec: CodecId, src: &AudioData) -> AudioData {
    let bytes = pcm::encode_pcm(codec, src).unwrap();
    pcm::decode_pcm(codec, &bytes, src.channels()).unwrap()
}

/// ffmpeg's decode of `path` as native-endian samples of `fmt`.
fn ffmpeg_decode(path: &str, fmt: SampleFormat, input_args: &[&str]) -> Vec<u8> {
    let nat = native_format(fmt);
    let codec = format!("pcm_{nat}");
    let mut args: Vec<&str> = input_args.to_vec();
    args.extend(["-i", path, "-map", "0:a:0", "-c:a", &codec, "-f", nat, "-"]);
    ffmpeg(&args)
}

fn ffmpeg_writes_we_read(container: &str, ext: &str, codecs: &[CodecId], channels: &[usize], n: usize) {
    let reg = registry();
    let tmp = TempDir::new(&format!("r-{container}"));
    for &codec in codecs {
        for &ch in channels {
            let src = source_n(codec, ch, n);
            let nat = native_format(src.format());
            let raw = tmp.path("in.raw");
            std::fs::write(&raw, native_bytes(&src)).unwrap();
            let out = tmp.path(&format!("{}-{ch}.{ext}", codec.name()));
            let (rate, chs) = (RATE.to_string(), ch.to_string());
            ffmpeg(&["-f", nat, "-ar", &rate, "-ac", &chs, "-i", &raw, "-c:a", codec.name(), "-f", container, &out]);

            let d = read_file(&reg, &out, None, &Options::new());
            let what = format!("{container}/{codec}/{ch}ch");
            assert_eq!(d.format, container, "{what}");
            let p = &d.stream.params;
            assert_eq!((p.codec_id, p.sample_rate, p.channels as usize), (codec, RATE, ch), "{what}");
            assert_eq!(d.stream.duration, Some(n as i64), "{what}");
            // the packets are cut where ffmpeg's demuxers cut them: WAV, AU and W64 by
            // time (4096 samples at this rate), AIFF and CAF by 4096 bytes
            let probe = std::process::Command::new(ffprobe_path().unwrap())
                .args(["-v", "error", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0"])
                .arg(&out)
                .output()
                .unwrap();
            let theirs: usize = String::from_utf8_lossy(&probe.stdout).trim().trim_end_matches(',').parse().unwrap();
            assert_eq!(d.packets, theirs, "{what}: packet count");
            assert_eq!(d.data.samples(), n, "{what}");
            let theirs = ffmpeg_decode(&out, src.format(), &[]);
            assert!(native_bytes(&d.data) == theirs, "{what}: decoded samples differ from ffmpeg");
            if lossless(codec) {
                assert!(d.data == src, "{what}: lossless round trip failed");
            }
        }
    }
}

fn we_write_ffmpeg_reads(container: &str, ext: &str, codecs: &[CodecId], channels: &[usize], n: usize) {
    let reg = registry();
    let tmp = TempDir::new(&format!("w-{container}"));
    for &codec in codecs {
        for &ch in channels {
            let src = source_n(codec, ch, n);
            let out = tmp.path(&format!("{}-{ch}.{ext}", codec.name()));
            write_file(&reg, container, &out, codec, &src, RATE, &Metadata::new());
            let what = format!("{container}/{codec}/{ch}ch");

            let expect = expected_decode(codec, &src);
            if lossless(codec) {
                assert!(expect == src, "{what}");
            }
            let theirs = ffmpeg_decode(&out, src.format(), &[]);
            assert!(theirs == native_bytes(&expect), "{what}: ffmpeg decodes our file differently");

            let info = ffprobe(&out, "stream=codec_name,sample_rate,channels,duration_ts:format=format_name");
            assert!(info.contains(&format!("codec_name={}\n", codec.name())), "{what}: {info}");
            assert!(info.contains(&format!("sample_rate={RATE}\n")), "{what}: {info}");
            assert!(info.contains(&format!("channels={ch}\n")), "{what}: {info}");
            assert!(info.contains(&format!("duration_ts={n}\n")), "{what}: {info}");
            assert!(info.contains(&format!("format_name={container}\n")), "{what}: {info}");

            // and our own demuxer agrees
            let d = read_file(&reg, &out, None, &Options::new());
            assert_eq!(d.stream.params.codec_id, codec, "{what}");
            assert_eq!(d.stream.duration, Some(n as i64), "{what}");
            assert!(d.data == expect, "{what}: own round trip failed");
        }
    }
}

use CodecId::*;
const WAV_PCM: &[CodecId] = &[PcmU8, PcmS16le, PcmS24le, PcmS32le, PcmF32le, PcmF64le, PcmAlaw, PcmMulaw];
const AIFF_PCM: &[CodecId] = &[PcmS8, PcmS16be, PcmS24be, PcmS32be, PcmS16le, PcmF32be, PcmF64be, PcmAlaw, PcmMulaw];
const AU_PCM: &[CodecId] = &[PcmS8, PcmS16be, PcmS24be, PcmS32be, PcmF32be, PcmF64be, PcmAlaw, PcmMulaw];
const CAF_PCM: &[CodecId] = &[
    PcmS8, PcmS16be, PcmS16le, PcmS24be, PcmS24le, PcmS32be, PcmS32le, PcmF32be, PcmF32le, PcmF64be, PcmF64le, PcmAlaw,
    PcmMulaw,
];

#[test]
fn wav_read() {
    need_ffmpeg!();
    ffmpeg_writes_we_read("wav", "wav", WAV_PCM, &[1, 2, 6], N);
}
#[test]
fn wav_write() {
    need_ffmpeg!();
    we_write_ffmpeg_reads("wav", "wav", WAV_PCM, &[1, 2, 6], N);
}
#[test]
fn w64_read() {
    need_ffmpeg!();
    ffmpeg_writes_we_read("w64", "w64", WAV_PCM, &[1, 2, 6], 10008);
}
#[test]
fn w64_write() {
    need_ffmpeg!();
    we_write_ffmpeg_reads("w64", "w64", WAV_PCM, &[1, 2, 6], 10008);
}
#[test]
fn aiff_read() {
    need_ffmpeg!();
    ffmpeg_writes_we_read("aiff", "aiff", AIFF_PCM, &[1, 2], N);
}
#[test]
fn aiff_write() {
    need_ffmpeg!();
    we_write_ffmpeg_reads("aiff", "aiff", AIFF_PCM, &[1, 2], N);
    we_write_ffmpeg_reads("aiff", "aiff", &[PcmU8], &[1, 2], N);
}
#[test]
fn au_read() {
    need_ffmpeg!();
    ffmpeg_writes_we_read("au", "au", AU_PCM, &[1, 2], N);
}
#[test]
fn au_write() {
    need_ffmpeg!();
    we_write_ffmpeg_reads("au", "au", AU_PCM, &[1, 2], N);
}
#[test]
fn caf_read() {
    need_ffmpeg!();
    ffmpeg_writes_we_read("caf", "caf", CAF_PCM, &[1, 2, 6], N);
}
#[test]
fn caf_write() {
    need_ffmpeg!();
    we_write_ffmpeg_reads("caf", "caf", CAF_PCM, &[1, 2, 6], N);
}

/// ffmpeg's w64 muxer counts the 8-byte alignment padding of the data chunk as audio, and
/// so does its demuxer: the file is the same and reads the same here.
#[test]
fn w64_odd_sizes() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("w64-odd");
    for n in [10001usize, 10007] {
        let src = source_n(PcmU8, 1, n);
        let ours = tmp.path("ours.w64");
        write_file(&reg, "w64", &ours, PcmU8, &src, RATE, &Metadata::new());
        assert_eq!(std::fs::metadata(&ours).unwrap().len() % 8, 0);
        let d = read_file(&reg, &ours, None, &Options::new());
        let padded = n.div_ceil(8) * 8;
        assert_eq!(d.stream.duration, Some(padded as i64));
        assert!(d.data.slice(0, n) == src);
        let theirs = ffmpeg_decode(&ours, SampleFormat::U8, &[]);
        assert_eq!(theirs.len(), padded);
        assert!(theirs[..n] == native_bytes(&src)[..]);

        let raw = tmp.path("in.raw");
        std::fs::write(&raw, native_bytes(&src)).unwrap();
        let file = tmp.path("theirs.w64");
        ffmpeg(&["-f", "u8", "-ar", "44100", "-ac", "1", "-i", &raw, "-c:a", "pcm_u8", "-f", "w64", &file]);
        let d = read_file(&reg, &file, None, &Options::new());
        assert!(native_bytes(&d.data) == ffmpeg_decode(&file, SampleFormat::U8, &[]));
        assert!(d.data.slice(0, n) == src);
    }
}

const RAW: &[(&str, CodecId)] = &[
    ("u8", PcmU8),
    ("s8", PcmS8),
    ("s16le", PcmS16le),
    ("s16be", PcmS16be),
    ("u16le", PcmU16le),
    ("u16be", PcmU16be),
    ("s24le", PcmS24le),
    ("s24be", PcmS24be),
    ("s32le", PcmS32le),
    ("s32be", PcmS32be),
    ("f32le", PcmF32le),
    ("f32be", PcmF32be),
    ("f64le", PcmF64le),
    ("f64be", PcmF64be),
    ("alaw", PcmAlaw),
    ("mulaw", PcmMulaw),
];

#[test]
fn raw_pcm_both_ways() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("raw");
    for &(name, codec) in RAW {
        for ch in [1usize, 2, 3] {
            let src = source(codec, ch);
            let nat = native_format(src.format());
            let (rate, chs) = ("22050".to_string(), ch.to_string());
            let what = format!("{name}/{ch}ch");

            // ffmpeg writes, we read (options given as -ar/-ac style aliases or long names)
            let raw_in = tmp.path("in.raw");
            std::fs::write(&raw_in, native_bytes(&src)).unwrap();
            let theirs = tmp.path(&format!("theirs-{ch}.{name}"));
            ffmpeg(&["-f", nat, "-ar", &rate, "-ac", &chs, "-i", &raw_in, "-c:a", codec.name(), "-f", name, &theirs]);
            let mut opts = Options::new();
            if ch % 2 == 0 {
                opts.set("sample_rate", "22050");
                opts.set("channels", chs.clone());
            } else {
                opts.set("ar", "22050");
                opts.set("ac", chs.clone());
            }
            let d = read_file(&reg, &theirs, Some(name), &opts);
            let p = &d.stream.params;
            assert_eq!((p.codec_id, p.sample_rate, p.channels as usize), (codec, 22050, ch), "{what}");
            assert_eq!(d.stream.duration, Some(N as i64), "{what}");
            let expect = ffmpeg_decode(&theirs, src.format(), &["-f", name, "-ar", &rate, "-ac", &chs]);
            assert!(native_bytes(&d.data) == expect, "{what}: read differs from ffmpeg");
            if lossless(codec) {
                assert!(d.data == src, "{what}");
            }

            // we write, ffmpeg reads
            let ours = tmp.path(&format!("ours-{ch}.{name}"));
            write_file(&reg, name, &ours, codec, &src, 22050, &Metadata::new());
            let ours_bytes = std::fs::read(&ours).unwrap();
            assert!(ours_bytes == std::fs::read(&theirs).unwrap(), "{what}: raw payload differs from ffmpeg's");
            let got = ffmpeg_decode(&ours, src.format(), &["-f", name, "-ar", &rate, "-ac", &chs]);
            assert!(
                got == native_bytes(&expected_decode(codec, &src)),
                "{what}: ffmpeg reads our raw file differently"
            );
        }
    }
    // defaults: 44100 Hz mono
    let f = tmp.path("default.raw");
    std::fs::write(&f, vec![0u8; 400]).unwrap();
    let d = read_file(&reg, &f, Some("s16le"), &Options::new());
    assert_eq!((d.stream.params.sample_rate, d.stream.params.channels, d.data.samples()), (44100, 1, 200));
}

#[test]
fn g711_matches_ffmpeg_exhaustively() {
    need_ffmpeg!();
    let tmp = TempDir::new("g711");
    // every 16-bit input value
    let all: Vec<i16> = (i16::MIN..=i16::MAX).collect();
    let raw = tmp.path("all.s16");
    std::fs::write(&raw, all.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let codes: Vec<u8> = (0..=255).collect();
    let code_file = tmp.path("codes.bin");
    std::fs::write(&code_file, &codes).unwrap();
    for (name, codec) in [("alaw", PcmAlaw), ("mulaw", PcmMulaw)] {
        let theirs =
            ffmpeg(&["-f", "s16le", "-ar", "8000", "-ac", "1", "-i", &raw, "-c:a", codec.name(), "-f", name, "-"]);
        let ours = pcm::encode_pcm(codec, &AudioData::S16(vec![all.clone()])).unwrap();
        assert_eq!(ours.len(), theirs.len());
        let bad = ours.iter().zip(&theirs).position(|(a, b)| a != b);
        assert!(bad.is_none(), "{name} encode differs at input {:?}", bad.map(|i| all[i]));

        let theirs =
            ffmpeg(&["-f", name, "-ar", "8000", "-ac", "1", "-i", &code_file, "-c:a", "pcm_s16le", "-f", "s16le", "-"]);
        let ours = pcm::decode_pcm(codec, &codes, 1).unwrap();
        assert!(native_bytes(&ours) == theirs, "{name} decode table differs");
    }
}

fn snr_db(a: &AudioData, b: &AudioData) -> f64 {
    let (AudioData::S16(a), AudioData::S16(b)) = (a, b) else { panic!("s16 expected") };
    let mut sig = 0f64;
    let mut err = 0f64;
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        sig += (*x as f64).powi(2);
        err += (*x as f64 - *y as f64).powi(2);
    }
    10.0 * (sig / err.max(1.0)).log10()
}

/// Whether this ffmpeg decodes IMA ADPCM (WAV) with `ch` channels correctly. ffmpeg 8.0
/// does not always: its output is off by a few units from the second sample of every
/// block on (mono on every machine tried, stereo as well on x86-64; 8.1 and other
/// decoders agree with the samples below, which follow from the IMA tables). The probe
/// is one block per channel layout: predictor 0, step index 0, nibbles 7 7 7 7 7 7 3 1.
fn ffmpeg_decodes_ima_wav(tmp: &TempDir, ch: usize) -> bool {
    const WANT: [i16; 9] = [0, 11, 41, 104, 240, 533, 1164, 1797, 2043];
    let mut block = vec![0u8; 4 * ch]; // per channel: predictor, step index, reserved
    for _ in 0..ch {
        block.extend([0x77, 0x77, 0x77, 0x13]); // 8 samples of one channel
    }
    let mut fmt = Vec::new();
    fmt.extend(0x11u16.to_le_bytes()); // WAVE_FORMAT_DVI_ADPCM
    fmt.extend((ch as u16).to_le_bytes());
    fmt.extend(8000u32.to_le_bytes()); // sample rate
    fmt.extend((8000 * block.len() as u32 / 9).to_le_bytes()); // bytes per second
    fmt.extend((block.len() as u16).to_le_bytes()); // block align
    fmt.extend(4u16.to_le_bytes()); // bits per sample
    fmt.extend(2u16.to_le_bytes()); // extra size
    fmt.extend(9u16.to_le_bytes()); // samples per block
    let mut body = b"WAVEfmt ".to_vec();
    body.extend((fmt.len() as u32).to_le_bytes());
    body.extend(&fmt);
    body.extend(b"fact");
    body.extend(4u32.to_le_bytes());
    body.extend(9u32.to_le_bytes());
    body.extend(b"data");
    body.extend((block.len() as u32).to_le_bytes());
    body.extend(&block);
    let mut file = b"RIFF".to_vec();
    file.extend((body.len() as u32).to_le_bytes());
    file.extend(&body);
    let path = tmp.path(&format!("ima-probe-{ch}.wav"));
    std::fs::write(&path, file).unwrap();
    let got = ffmpeg_decode(&path, SampleFormat::S16, &[]);
    let want: Vec<u8> = WANT.iter().flat_map(|s| std::iter::repeat_n(s.to_ne_bytes(), ch)).flatten().collect();
    let ok = got == want;
    if !ok {
        eprintln!("note: this ffmpeg decodes {ch} channel adpcm_ima_wav incorrectly (an ffmpeg 8.0 bug);");
        eprintln!("      skipping the sample-exact comparison with it for that layout");
    }
    ok
}

#[test]
fn adpcm_decode_matches_ffmpeg() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("adpcm-r");
    let ima_ok = [ffmpeg_decodes_ima_wav(&tmp, 1), ffmpeg_decodes_ima_wav(&tmp, 2)];
    let n = 50_000;
    for codec in [AdpcmImaWav, AdpcmMs] {
        for container in ["wav", "w64"] {
            for ch in [1usize, 2] {
                for block in ["1024", "256", "2048"] {
                    // noise stresses clamping and step adaptation far more than music does
                    for (kind, src) in [("tone", tone(ch, n, RATE)), ("noise", noise(SampleFormat::S16, ch, n, !0))] {
                        let raw = tmp.path("in.raw");
                        std::fs::write(&raw, native_bytes(&src)).unwrap();
                        let out = tmp.path(&format!("{}-{ch}-{block}-{kind}.{container}", codec.name()));
                        let (rate, chs) = (RATE.to_string(), ch.to_string());
                        ffmpeg(&[
                            "-f",
                            "s16le",
                            "-ar",
                            &rate,
                            "-ac",
                            &chs,
                            "-i",
                            &raw,
                            "-c:a",
                            codec.name(),
                            "-block_size",
                            block,
                            "-f",
                            container,
                            &out,
                        ]);
                        let what = format!("{container}/{codec}/{ch}ch/block {block}/{kind}");
                        let d = read_file(&reg, &out, None, &Options::new());
                        let p = &d.stream.params;
                        assert_eq!((p.codec_id, p.sample_rate, p.channels as usize), (codec, RATE, ch), "{what}");
                        assert_eq!(p.block_align.to_string(), block, "{what}");
                        let theirs = ffmpeg_decode(&out, SampleFormat::S16, &[]);
                        let ours = native_bytes(&d.data);
                        assert_eq!(ours.len(), theirs.len(), "{what}: sample count");
                        if codec != AdpcmImaWav || ima_ok[ch - 1] {
                            let bad = ours.iter().zip(&theirs).position(|(a, b)| a != b);
                            assert!(bad.is_none(), "{what}: first difference at byte {bad:?}");
                        }
                        let info = ffprobe(&out, "stream=duration_ts");
                        assert!(
                            info.contains(&format!("duration_ts={}\n", d.stream.duration.unwrap())),
                            "{what}: duration {:?} vs {info}",
                            d.stream.duration
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn adpcm_encode_decodes_in_ffmpeg() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("adpcm-w");
    let ima_ok = [ffmpeg_decodes_ima_wav(&tmp, 1), ffmpeg_decodes_ima_wav(&tmp, 2)];
    let n = 50_000;
    for codec in [AdpcmImaWav, AdpcmMs] {
        for container in ["wav", "w64"] {
            for ch in [1usize, 2] {
                for block in [1024u32, 512] {
                    let src = tone(ch, n, RATE);
                    let mut eo = Options::new();
                    eo.set("block_size", block.to_string());
                    let (st, pkts) = encode(&reg, codec, &src, RATE, 1234, &eo);
                    assert_eq!(st.params.block_align, block);
                    let out = tmp.path(&format!("{}-{ch}-{block}.{container}", codec.name()));
                    mux(&reg, container, Output::create(&out).unwrap(), &st, &pkts, &Metadata::new(), &Options::new());
                    let what = format!("{container}/{codec}/{ch}ch/block {block}");

                    let d = read_file(&reg, &out, None, &Options::new());
                    assert_eq!(d.stream.duration, Some(n as i64), "{what}: fact chunk");
                    let theirs = ffmpeg_decode(&out, SampleFormat::S16, &[]);
                    assert_eq!(native_bytes(&d.data).len(), theirs.len(), "{what}: sample count in ffmpeg");
                    if codec != AdpcmImaWav || ima_ok[ch - 1] {
                        assert!(native_bytes(&d.data) == theirs, "{what}: ffmpeg decodes our stream differently");
                    }
                    let snr = snr_db(&src, &d.data.slice(0, n));
                    assert!(snr > 30.0, "{what}: SNR {snr:.1} dB");

                    let info = ffprobe(&out, "stream=codec_name,sample_rate,channels,duration_ts");
                    assert!(info.contains(&format!("codec_name={}\n", codec.name())), "{what}: {info}");
                    assert!(info.contains(&format!("channels={ch}\n")), "{what}: {info}");

                    // quality relative to ffmpeg's own encoder on the same material
                    let raw = tmp.path("in.raw");
                    std::fs::write(&raw, native_bytes(&src)).unwrap();
                    let theirs_file = tmp.path(&format!("ff.{container}"));
                    let (rate, chs, bs) = (RATE.to_string(), ch.to_string(), block.to_string());
                    ffmpeg(&[
                        "-f",
                        "s16le",
                        "-ar",
                        &rate,
                        "-ac",
                        &chs,
                        "-i",
                        &raw,
                        "-c:a",
                        codec.name(),
                        "-block_size",
                        &bs,
                        "-f",
                        container,
                        &theirs_file,
                    ]);
                    let t = read_file(&reg, &theirs_file, None, &Options::new());
                    let their_snr = snr_db(&src, &t.data.slice(0, n));
                    eprintln!("{what}: SNR ours {snr:.2} dB, ffmpeg {their_snr:.2} dB");
                    assert!(snr > their_snr - 1.0, "{what}: ours {snr:.1} dB vs ffmpeg {their_snr:.1} dB");
                }
            }
        }
    }
}

#[test]
fn wav_metadata_both_ways() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("meta");
    let src = noise(SampleFormat::S16, 2, 3001, !0);
    let raw = tmp.path("in.raw");
    std::fs::write(&raw, native_bytes(&src)).unwrap();
    let tags = [
        ("title", "Tïtle of the song"),
        ("artist", "An Artist"),
        ("album", "The Album"),
        ("date", "2026"),
        ("genre", "Test"),
        ("comment", "odd"),
        ("copyright", "nobody"),
        ("track", "7"),
    ];
    for (container, keys) in [
        ("wav", &tags[..]),
        ("aiff", &[tags[0], ("author", "An Author"), tags[5], tags[6]][..]),
        ("au", &[tags[0], tags[1], tags[2], tags[4], tags[7]][..]),
        ("caf", &[tags[0], tags[1], tags[2]][..]),
    ] {
        let codec = if container == "wav" { "pcm_s16le" } else { "pcm_s16be" };
        // ffmpeg -> us
        let theirs = tmp.path(&format!("theirs.{container}"));
        let mut args = vec!["-f", "s16le", "-ar", "8000", "-ac", "2", "-i", raw.as_str()];
        let pairs: Vec<String> = keys.iter().map(|(k, v)| format!("{k}={v}")).collect();
        for p in &pairs {
            args.extend(["-metadata", p.as_str()]);
        }
        args.extend(["-c:a", codec, "-fflags", "+bitexact", "-f", container, theirs.as_str()]);
        ffmpeg(&args);
        let d = read_file(&reg, &theirs, None, &Options::new());
        for (k, v) in keys {
            assert_eq!(d.metadata.get_ci(k), Some(*v), "{container}: reading tag {k}: {:?}", d.metadata);
        }
        assert!(d.data == src, "{container}");

        // us -> ffprobe
        let ours = tmp.path(&format!("ours.{container}"));
        let mut meta = Metadata::new();
        for (k, v) in keys {
            meta.set(*k, *v);
        }
        meta.set("some_unknown_private_key", "x");
        let id = CodecId::from_name(codec).unwrap();
        write_file(&reg, container, &ours, id, &src, 8000, &meta);
        let info = ffprobe(&ours, "format_tags");
        for (k, v) in keys {
            assert!(info.contains(&format!("TAG:{k}={v}\n")), "{container}: ffprobe does not see {k}: {info}");
        }
        assert!(ffmpeg_decode(&ours, SampleFormat::S16, &[]) == native_bytes(&src), "{container}");
        let d = read_file(&reg, &ours, None, &Options::new());
        for (k, v) in keys {
            assert_eq!(d.metadata.get_ci(k), Some(*v), "{container}: own tag {k}");
        }
        assert!(d.data == src, "{container}");
    }
}

#[test]
fn streaming_input_and_output() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("stream");
    let src = noise(SampleFormat::S16, 2, 20_000, !0);
    let raw = tmp.path("in.raw");
    std::fs::write(&raw, native_bytes(&src)).unwrap();
    let (st, pkts) = encode(&reg, PcmS16le, &src, RATE, 4096, &Options::new());
    let be_src = source(PcmS16be, 2);
    let (st_be, pkts_be) = encode(&reg, PcmS16be, &be_src, RATE, 4096, &Options::new());

    for container in ["wav", "w64", "au", "caf", "aiff"] {
        let le = matches!(container, "wav" | "w64");
        // ffmpeg writing to a pipe cannot patch sizes: we must cope with 0 / 0xFFFFFFFF sizes
        let codec = if le { "pcm_s16le" } else { "pcm_s16be" };
        let piped =
            ffmpeg(&["-f", "s16le", "-ar", "44100", "-ac", "2", "-i", &raw, "-c:a", codec, "-f", container, "-"]);
        if container != "aiff" {
            // (ffmpeg's aiff muxer leaves a zero-length SSND on pipes; nothing to compare there)
            let input = Input::from_reader(Box::new(std::io::Cursor::new(piped.clone())), "pipe:0");
            let d = read_input(&reg, input, Some(container), &Options::new());
            assert!(d.data == src, "{container}: non-seekable read of ffmpeg's piped output");
            let d = read_input(&reg, Input::from_memory(piped, "mem"), None, &Options::new());
            assert!(d.data == src, "{container}: seekable read of ffmpeg's piped output");
        }

        // our muxer on a non-seekable sink, read by ffmpeg from a file and by us from a pipe
        let sink = SharedSink::default();
        let out = Output::from_writer(Box::new(sink.clone()), "pipe:1");
        let (s, p, expect) = if le { (&st, &pkts, &src) } else { (&st_be, &pkts_be, &be_src) };
        mux(&reg, container, out, s, p, &Metadata::new(), &Options::new());
        let bytes = sink.0.lock().unwrap().clone();
        let file = tmp.path(&format!("piped.{container}"));
        std::fs::write(&file, &bytes).unwrap();
        if container != "w64" {
            // (ffmpeg 8.1 rejects even its own piped w64 output, whose sizes are never patched)
            let theirs = ffmpeg_decode(&file, SampleFormat::S16, &[]);
            assert!(theirs == native_bytes(expect), "{container}: ffmpeg cannot read our streamed output");
        }
        let input = Input::from_reader(Box::new(std::io::Cursor::new(bytes)), "pipe:0");
        let d = read_input(&reg, input, Some(container), &Options::new());
        assert!(d.data == *expect, "{container}: own streamed round trip");
    }
}

#[test]
fn rf64_both_ways() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("rf64");
    let src = noise(SampleFormat::S32, 2, 5000, !0xff);
    let raw = tmp.path("in.raw");
    std::fs::write(&raw, native_bytes(&src)).unwrap();
    let theirs = tmp.path("theirs.wav");
    ffmpeg(&["-f", "s32le", "-ar", "96000", "-ac", "2", "-i", &raw, "-c:a", "pcm_s24le", "-rf64", "always", &theirs]);
    assert_eq!(&std::fs::read(&theirs).unwrap()[..4], b"RF64");
    let d = read_file(&reg, &theirs, None, &Options::new());
    assert_eq!((d.stream.params.codec_id, d.stream.params.sample_rate), (PcmS24le, 96000));
    assert_eq!(d.stream.params.bits_per_sample, 24);
    assert!(d.data == src);

    for mode in ["always", "auto"] {
        let ours = tmp.path(&format!("ours-{mode}.wav"));
        let (st, pkts) = encode(&reg, PcmS24le, &src, 96000, 999, &Options::new());
        let mut o = Options::new();
        o.set("rf64", mode);
        mux(&reg, "wav", Output::create(&ours).unwrap(), &st, &pkts, &Metadata::new(), &o);
        let head = std::fs::read(&ours).unwrap();
        assert_eq!(&head[..4], if mode == "always" { b"RF64" } else { b"RIFF" });
        assert!(ffmpeg_decode(&ours, SampleFormat::S32, &[]) == native_bytes(&src), "rf64 {mode}");
        let info = ffprobe(&ours, "stream=codec_name,duration_ts,bits_per_raw_sample");
        assert!(info.contains("codec_name=pcm_s24le\n") && info.contains("duration_ts=5000\n"), "{info}");
        let d = read_file(&reg, &ours, None, &Options::new());
        assert!(d.data == src && d.stream.duration == Some(5000), "rf64 {mode}");
    }
}

#[test]
fn mp3_in_wav_stream_copy() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("mp3");
    let wav = tmp.path("mp3.wav");
    let made = try_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3:sample_rate=44100",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        "-f",
        "wav",
        &wav,
    ]);
    if let Err(e) = made {
        eprintln!("skipping: ffmpeg cannot write mp3 into wav here ({})", e.lines().next().unwrap_or(""));
        return;
    }
    let desc = reg.demuxer_by_name("wav").unwrap();
    let mut demux = (desc.demuxer.unwrap())(Input::open(&wav).unwrap(), &Options::new()).unwrap();
    let st = demux.streams()[0].clone();
    assert_eq!((st.params.codec_id, st.params.sample_rate, st.params.channels), (Mp3, 44100, 2));
    let mut pkts = Vec::new();
    let mut pts = 0;
    while let Ok(p) = demux.read_packet() {
        assert_eq!(p.data[0], 0xFF, "packet must start on a frame sync");
        assert_eq!(p.data[1] & 0xE0, 0xE0);
        assert_eq!((p.pts, p.duration), (Some(pts), 1152));
        pts += p.duration;
        pkts.push(p);
    }
    assert!(pkts.len() > 100, "{} frames", pkts.len());
    // ffmpeg's own stream copy yields the same elementary stream
    let es = ffmpeg(&["-i", &wav, "-c", "copy", "-write_xing", "0", "-id3v2_version", "0", "-f", "mp3", "-"]);
    let ours: Vec<u8> = pkts.iter().flat_map(|p| p.data.iter().copied()).collect();
    assert!(ours == es, "mp3 frames differ from ffmpeg's stream copy ({} vs {} bytes)", ours.len(), es.len());

    // seek lands on a frame boundary
    demux.seek(1_500_000).unwrap();
    let p = demux.read_packet().unwrap();
    assert_eq!(p.data[0], 0xFF);
    let t = p.pts.unwrap() as f64 / 44100.0;
    assert!((t - 1.5).abs() < 0.1, "seek landed at {t}");

    // and we can mux the frames back into a wav that ffmpeg decodes
    let out = tmp.path("copy.wav");
    mux(&reg, "wav", Output::create(&out).unwrap(), &st, &pkts, &Metadata::new(), &Options::new());
    let info = ffprobe(&out, "stream=codec_name,sample_rate,channels");
    assert!(info.contains("codec_name=mp3\n") && info.contains("channels=2\n"), "{info}");
    let a = ffmpeg(&["-i", &out, "-f", "s16le", "-"]);
    let b = ffmpeg(&["-i", &wav, "-f", "s16le", "-"]);
    assert!(!a.is_empty() && a == b, "ffmpeg decodes the remuxed mp3 differently");
}

/// `ima4` in AIFF-C is passed through as `adpcm_ima_qt` blocks for stream copy.
#[test]
fn aiff_ima4_stream_copy() {
    need_ffmpeg!();
    let reg = registry();
    let tmp = TempDir::new("ima4");
    let src = tone(2, 30_000, RATE);
    let raw = tmp.path("in.raw");
    std::fs::write(&raw, native_bytes(&src)).unwrap();
    let file = tmp.path("ima4.aifc");
    if let Err(e) = try_ffmpeg(&[
        "-f",
        "s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-i",
        &raw,
        "-c:a",
        "adpcm_ima_qt",
        "-f",
        "aiff",
        &file,
    ]) {
        eprintln!("skipping: {}", e.lines().next().unwrap_or(""));
        return;
    }
    let desc = reg.demuxer_by_name("aiff").unwrap();
    let mut d = (desc.demuxer.unwrap())(Input::open(&file).unwrap(), &Options::new()).unwrap();
    let st = d.streams()[0].clone();
    assert_eq!((st.params.codec_id, st.params.block_align, st.params.frame_size), (AdpcmImaQt, 68, 64));
    let mut ours = Vec::new();
    let mut pts = 0;
    while let Ok(p) = d.read_packet() {
        assert_eq!(p.data.len() % 68, 0);
        assert_eq!(p.pts, Some(pts));
        assert_eq!(p.duration, (p.data.len() / 68 * 64) as i64);
        pts += p.duration;
        ours.extend(p.data);
    }
    let theirs = ffmpeg(&["-i", &file, "-c", "copy", "-f", "data", "-map", "0:a", "-"]);
    assert!(!ours.is_empty() && ours == theirs, "ima4 payload: {} vs {} bytes", ours.len(), theirs.len());
    assert_eq!(st.duration, Some(pts));
    let info = ffprobe(&file, "stream=duration_ts");
    assert!(info.contains(&format!("duration_ts={pts}\n")), "{info}");
}
