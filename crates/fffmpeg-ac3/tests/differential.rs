//! Differential tests: ffmpeg's `ac3` / `eac3` encoders make the streams, ffmpeg's
//! decoder is the reference. They pass (skipped) when `ffmpeg` is not installed.
//!
//! AC-3 decoders add noise of their own to coefficients that were coded with zero bits
//! (dither), so two correct decoders differ in the time domain. The comparison is
//! therefore made on the transform coefficients (`fffmpeg_ac3::verify`): coefficients
//! without decoder noise must agree to float precision, the others may differ by at
//! most the noise amplitude. AC-3 streams are also compared sample for sample after
//! their dither flags were cleared.
//!
//! `FFFMPEG_AC3_SAMPLES=<dir>` adds every `.ac3` / `.eac3` / `.ec3` file of a directory
//! (for instance the AC-3 part of the FATE suite) to the comparison; run with
//! `--nocapture` for the table of measurements.
use fffmpeg_ac3::verify::{
    clear_dither_flags, compare, decode_stream, merge_dependent, randomize_block_switch, rewrite_eac3, Report, Surgery,
};
use fffmpeg_core::Options;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

fn have_ffmpeg() -> bool {
    let ok = Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false);
    if !ok {
        eprintln!("ffmpeg not found: differential test skipped");
    }
    ok
}

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("ac3-differential");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// One test signal per speaker: sweeps, tone bursts, gated noise, clicks.
const SIGNALS: [&str; 6] = [
    "0.4*sin(2*PI*(100+1500*t)*t)",
    "0.5*sin(2*PI*1000*t)*lt(mod(t,0.37),0.02)+0.05*sin(2*PI*330*t)",
    "0.25*(random(0)*2-1)*gt(mod(t,1),0.5)+0.2*sin(2*PI*3000*t)",
    "0.3*sin(2*PI*60*t)",
    "0.3*sin(2*PI*(8000-1500*t)*t)+0.6*lt(mod(t,0.61),0.001)",
    "0.2*(random(1)*2-1)*exp(-8*mod(t,0.5))",
];

fn source(layout: &str, rate: u32) -> String {
    let picks: &[usize] = match layout {
        "mono" => &[0],
        "stereo" => &[0, 1],
        "2.1" => &[0, 1, 3],
        "3.0" => &[0, 1, 2],
        "3.0(back)" => &[0, 1, 5],
        "3.1" => &[0, 1, 2, 3],
        "4.0" => &[0, 1, 2, 4],
        "quad" => &[0, 1, 4, 5],
        "4.1" => &[0, 1, 2, 3, 4],
        "5.0" => &[0, 1, 2, 4, 5],
        "5.1" => &[0, 1, 2, 3, 4, 5],
        other => panic!("layout {other}"),
    };
    let exprs: Vec<&str> = picks.iter().map(|&i| SIGNALS[i]).collect();
    format!("aevalsrc='{}':c={layout}:s={rate}:d=2", exprs.join("|"))
}

/// Encode a test stream with ffmpeg (cached in the target directory).
fn encode(codec: &str, layout: &str, rate: u32, bitrate: &str, extra: &[&str]) -> (String, Vec<u8>) {
    let ext = if codec == "eac3" { "eac3" } else { "ac3" };
    let tag: String = format!("{codec}_{layout}_{rate}_{bitrate}_{}", extra.join(""))
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '-' })
        .collect();
    let path = dir().join(format!("{tag}.{ext}"));
    if !path.exists() {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
        let tmp = dir().join(format!("{tag}.{}.{serial}.tmp.{ext}", std::process::id()));
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", &source(layout, rate), "-c:a", codec, "-b:a", bitrate])
            .args(extra)
            .args(["-f", ext])
            .arg(&tmp)
            .output()
            .unwrap();
        assert!(out.status.success(), "ffmpeg could not encode {tag}: {}", String::from_utf8_lossy(&out.stderr));
        std::fs::rename(&tmp, &path).unwrap();
    }
    (tag, std::fs::read(&path).unwrap())
}

/// ffmpeg's decoding of a stream: interleaved float samples.
fn reference(name: &str, data: &[u8], format: &str, args: &[&str]) -> Vec<f32> {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
    let name: String = name.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let path = dir().join(format!("{name}.{}.{serial}.in", std::process::id()));
    std::fs::write(&path, data).unwrap();
    let out = Command::new("ffmpeg")
        .args(["-v", "fatal"])
        .args(args)
        .args(["-f", format, "-i"])
        .arg(&path)
        .args(["-f", "f32le", "-"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success() && !out.stdout.is_empty(), "ffmpeg could not decode {name}");
    out.stdout.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn quirks() -> Options {
    let mut o = Options::new();
    o.set("ffmpeg_quirks", "1");
    o
}

/// The transform domain comparison with its assertions.
fn check(name: &str, data: &[u8], format: &str) -> Report {
    let pcm = reference(name, data, format, &[]);
    let rep = compare(data, &pcm, &quirks());
    println!("{name:40} {rep}");
    assert!(rep.errors.is_empty(), "{name}: {:?}", rep.errors);
    assert!(rep.samples > 0 && rep.samples == rep.reference_samples, "{name}: {rep}");
    assert_eq!(rep.exact_off, 0, "{name}: {rep}");
    assert!(rep.exact_max < 1e-6, "{name}: {rep}");
    assert_eq!(rep.noise_violations, 0, "{name}: {rep}");
    assert!(rep.noise_power < 2.0, "{name}: {rep}");
    assert!(rep.exact_bins > 1000, "{name}: {rep}");
    rep
}

fn check_set(codec: &str, set: &[(&str, u32, &str, &[&str])]) {
    if !have_ffmpeg() {
        return;
    }
    for &(layout, rate, bitrate, extra) in set {
        let (name, data) = encode(codec, layout, rate, bitrate, extra);
        let rep = check(&name, &data, if codec == "eac3" { "eac3" } else { "ac3" });
        let want = match layout {
            "mono" => 1,
            "stereo" => 2,
            "2.1" | "3.0" | "3.0(back)" => 3,
            "3.1" | "4.0" | "quad" => 4,
            "4.1" | "5.0" => 5,
            _ => 6,
        };
        assert_eq!(rep.channels, want, "{name}");
        // the encoders resample what the format cannot carry to 32 kHz
        let coded = if rate < 32000 { 32000 } else { rate };
        assert_eq!(rep.sample_rate, coded, "{name}");
    }
}

const CHANNEL_MODES: &[(&str, u32, &str, &[&str])] = &[
    ("mono", 48000, "96k", &[]),
    ("stereo", 48000, "192k", &[]),
    ("2.1", 48000, "192k", &[]),
    ("3.0", 48000, "192k", &[]),
    ("3.0(back)", 48000, "192k", &[]),
    ("3.1", 48000, "256k", &[]),
    ("4.0", 48000, "256k", &[]),
    ("quad", 48000, "256k", &[]),
    ("4.1", 48000, "320k", &[]),
    ("5.0", 48000, "320k", &[]),
    ("5.1", 48000, "384k", &[]),
];

const RATES: &[(&str, u32, &str, &[&str])] = &[
    ("mono", 48000, "64k", &[]),
    ("mono", 32000, "96k", &[]),
    ("mono", 44100, "128k", &[]),
    ("stereo", 48000, "96k", &[]),
    ("stereo", 44100, "160k", &[]),
    ("stereo", 32000, "128k", &[]),
    ("stereo", 48000, "640k", &[]),
    ("stereo", 24000, "64k", &[]),
    ("5.0", 44100, "224k", &[]),
    ("5.1", 48000, "192k", &[]),
    ("5.1", 32000, "448k", &[]),
    ("5.1", 44100, "448k", &[]),
    ("5.1", 48000, "640k", &[]),
];

const TOOLS: &[(&str, u32, &str, &[&str])] = &[
    ("stereo", 48000, "192k", &["-stereo_rematrixing", "0"]),
    ("stereo", 48000, "128k", &["-channel_coupling", "0"]),
    ("stereo", 48000, "128k", &["-channel_coupling", "1"]),
    ("stereo", 48000, "128k", &["-channel_coupling", "1", "-cpl_start_band", "1"]),
    ("stereo", 48000, "128k", &["-channel_coupling", "1", "-cpl_start_band", "15"]),
    ("5.1", 48000, "320k", &["-channel_coupling", "1", "-cpl_start_band", "8"]),
    ("5.1", 48000, "448k", &["-channel_coupling", "0"]),
    ("stereo", 48000, "192k", &["-dialnorm", "-20", "-dsur_mode", "2", "-room_type", "1", "-mixing_level", "80"]),
];

#[test]
fn ac3_channel_modes() {
    check_set("ac3", CHANNEL_MODES);
}

#[test]
fn ac3_rates_and_bitrates() {
    check_set("ac3", RATES);
}

#[test]
fn ac3_coupling_and_rematrixing() {
    check_set("ac3", TOOLS);
    check_set("ac3_fixed", &[("stereo", 48000, "192k", &[]), ("5.1", 48000, "448k", &[])]);
}

#[test]
fn eac3_channel_modes() {
    check_set("eac3", CHANNEL_MODES);
}

#[test]
fn eac3_rates_and_bitrates() {
    check_set("eac3", RATES);
    check_set(
        "eac3",
        &[
            ("mono", 48000, "32k", &[]),
            ("stereo", 48000, "48k", &[]),
            ("stereo", 48000, "64k", &[]),
            ("5.1", 48000, "128k", &[]),
            ("5.1", 48000, "1024k", &[]),
            ("mono", 16000, "48k", &[]),
        ],
    );
}

#[test]
fn eac3_coupling_and_rematrixing() {
    check_set("eac3", TOOLS);
}

/// With the dither flags cleared the output has no decoder noise at all: the samples
/// themselves must agree with ffmpeg's.
#[test]
fn ac3_without_dither_matches_sample_for_sample() {
    if !have_ffmpeg() {
        return;
    }
    for &(layout, rate, bitrate, extra) in CHANNEL_MODES.iter().chain(RATES).chain(TOOLS) {
        let (name, mut data) = encode("ac3", layout, rate, bitrate, extra);
        assert!(clear_dither_flags(&mut data) > 0);
        let pcm = reference(&name, &data, "ac3", &[]);
        let ours = decode_stream(&data, &quirks(), false);
        assert!(ours.errors.is_empty());
        let ch = ours.planes.len();
        assert_eq!(pcm.len(), ch * ours.planes[0].len(), "{name}");
        let (mut max, mut err, mut pow) = (0.0f64, 0.0f64, 0.0f64);
        for (i, &r) in pcm.iter().enumerate() {
            let d = (r - ours.planes[i % ch][i / ch]) as f64;
            max = max.max(d.abs());
            err += d * d;
            pow += r as f64 * r as f64;
        }
        let snr = 10.0 * (pow / err.max(1e-30)).log10();
        println!("{name:40} no dither: max abs diff {max:.2e}, SNR {snr:.1} dB");
        assert!(max < 2e-6 && snr > 110.0, "{name}: max {max:e} snr {snr}");
    }
}

/// Programmes with a dependent substream, built from two encoded streams.
#[test]
fn eac3_dependent_substreams() {
    if !have_ffmpeg() {
        return;
    }
    let (_, main) = encode("eac3", "5.1", 48000, "384k", &[]);
    // 7.1: the dependent substream carries Ls Rs (replacing those of the 5.1 downmix)
    // and the back pair; 6.1: Ls Rs and the back centre
    for (layout, bitrate, chanmap, channels) in [("quad", "256k", 0x1a00, 8), ("3.0", "192k", 0x1900, 7)] {
        let (_, extension) = encode("eac3", layout, 48000, bitrate, &[]);
        let merged = merge_dependent(&main, &extension, chanmap).expect("merge");
        let rep = check(&format!("eac3 5.1 + dependent {layout} ({chanmap:#06x})"), &merged, "eac3");
        assert_eq!(rep.channels, channels);
        assert!(rep.stats.1.frames > 0);
    }
}

/// ffmpeg's encoders never use block switching, phase flags or delta bit allocation,
/// and its E-AC-3 encoder always signals implicit dither. Bitstream surgery switches
/// these on in encoded streams (`fffmpeg_ac3::verify`): the result is noise to the ear
/// but a valid stream that both decoders must reconstruct alike.
#[test]
fn syntax_elements_enabled_by_surgery() {
    if !have_ffmpeg() {
        return;
    }
    // AC-3: short transforms
    for (layout, bitrate) in [("mono", "96k"), ("stereo", "192k"), ("3.0", "192k"), ("5.1", "384k")] {
        let (name, mut data) = encode("ac3", layout, 48000, bitrate, &[]);
        assert!(randomize_block_switch(&mut data, 7) > 100);
        let rep = check(&format!("{name} + block switching"), &data, "ac3");
        assert!(rep.stats.0.short_blocks > 100, "{rep}");
    }
    let all = Surgery { short_blocks: true, no_dither: true, phase_flags: true, dba: true };
    let sets: [(&str, Surgery); 5] = [
        ("block switching", Surgery { short_blocks: true, ..Surgery::default() }),
        ("explicit dither flags", Surgery { no_dither: true, ..Surgery::default() }),
        ("phase flags", Surgery { phase_flags: true, ..Surgery::default() }),
        ("delta bit allocation", Surgery { dba: true, ..Surgery::default() }),
        ("all", all),
    ];
    let streams: [(&str, &str, &[&str]); 5] = [
        ("mono", "64k", &[]),
        ("stereo", "128k", &["-channel_coupling", "1"]),
        ("stereo", "128k", &["-channel_coupling", "0"]),
        ("5.1", "384k", &[]),
        ("5.1", "448k", &["-channel_coupling", "0"]),
    ];
    let (mut short, mut phase, mut dba) = (0, 0, 0);
    for (layout, bitrate, extra) in streams {
        let (name, data) = encode("eac3", layout, 48000, bitrate, extra);
        for (label, what) in &sets {
            let (edited, frames) = rewrite_eac3(&data, what, 11);
            let coupled_stereo = layout == "stereo" && extra[1] == "1";
            if what.phase_flags && !what.dba && !coupled_stereo {
                continue; // phase flags exist in coupled 2/0 streams only
            }
            assert!(frames > 0, "{name} + {label}: no frame could be rewritten");
            let rep = check(&format!("{name} + {label} ({frames} frames)"), &edited, "eac3");
            let s = &rep.stats.0;
            short += s.short_blocks;
            phase += s.phase_flag_blocks;
            dba += s.dba_segments;
            if what.no_dither && !what.dba {
                // every frame was rewritten: no decoder noise is left, the samples agree
                assert_eq!(rep.noise_bins, 0, "{rep}");
                assert!(rep.max_abs < 2e-6 && rep.snr_db > 110.0, "{name} + {label}: {rep}");
            }
        }
    }
    assert!(short > 1000 && phase > 500 && dba > 2000, "short {short} phase {phase} dba {dba}");
}

/// Damaged frames: the same concealment as ffmpeg with `-err_detect crccheck`, and the
/// same number of samples for a stream that ends in the middle of a frame.
#[test]
fn damaged_streams() {
    if !have_ffmpeg() {
        return;
    }
    for codec in ["ac3", "eac3"] {
        let (name, data) = encode(codec, "stereo", 48000, "192k", &[]);
        let mut bad = data.clone();
        bad[768 * 10 + 700] ^= 0x10;
        bad[768 * 20 + 60] ^= 0x04;
        for b in &mut bad[768 * 30 + 100..768 * 30 + 140] {
            *b ^= 0xff;
        }
        let pcm = reference(&name, &bad, codec, &["-err_detect", "crccheck"]);
        let rep = compare(&bad, &pcm, &quirks());
        println!("{name:40} damaged: {rep}");
        assert_eq!(rep.errors.len(), 3, "{:?}", rep.errors);
        assert_eq!(rep.samples, rep.reference_samples);
        assert_eq!((rep.exact_off, rep.noise_violations), (0, 0), "{rep}");
        // concealed blocks are left out of the transform check; in the time domain the
        // two decoders still differ by dither only
        let clean = compare(&data, &reference(&name, &data, codec, &[]), &quirks());
        assert!(rep.snr_db > clean.snr_db - 6.0, "damaged {} dB, clean {} dB", rep.snr_db, clean.snr_db);

        let cut = &data[..768 * 40 + 300];
        let pcm = reference(&name, cut, codec, &[]);
        let ours = decode_stream(cut, &Options::new(), false);
        assert_eq!(pcm.len(), 2 * ours.planes[0].len());
        assert_eq!(ours.planes[0].len(), 41 * 1536);
    }
}

/// Real-world streams, if a directory of them is given.
#[test]
fn sample_directory() {
    let Ok(dir) = std::env::var("FFFMPEG_AC3_SAMPLES") else {
        eprintln!("FFFMPEG_AC3_SAMPLES not set: skipped");
        return;
    };
    if !have_ffmpeg() {
        return;
    }
    let mut total = fffmpeg_ac3::substream::Stats::default();
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    for path in files {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let format = match ext {
            "ac3" => "ac3",
            "eac3" | "ec3" => "eac3",
            _ => continue,
        };
        let data = std::fs::read(&path).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let pcm = reference(&name, &data, format, &[]);
        let rep = compare(&data, &pcm, &quirks());
        println!("{name:40} {rep}");
        // a stream may end in a partial frame: that one is concealed
        assert!(rep.errors.len() <= 1, "{name}: {:?}", rep.errors);
        assert_eq!(rep.samples, rep.reference_samples, "{name}");
        assert_eq!((rep.exact_off, rep.noise_violations), (0, 0), "{name}: {rep}");
        for s in [&rep.stats.0, &rep.stats.1] {
            total.short_blocks += s.short_blocks;
            total.coupled_blocks += s.coupled_blocks;
            total.phase_flag_blocks += s.phase_flag_blocks;
            total.rematrixed_bands += s.rematrixed_bands;
            total.dba_segments += s.dba_segments;
            total.drc_blocks += s.drc_blocks;
            total.skip_bytes += s.skip_bytes;
            total.aht_channels += s.aht_channels;
            total.aht_vq += s.aht_vq;
            total.aht_gaq_large += s.aht_gaq_large;
            total.spx_blocks += s.spx_blocks;
            total.spx_atten += s.spx_atten;
            total.transient_proc += s.transient_proc;
            total.dependent_frames += s.dependent_frames;
            total.ecpl_frames += s.ecpl_frames;
        }
    }
    println!("coverage of the directory: {total:?}");
}
