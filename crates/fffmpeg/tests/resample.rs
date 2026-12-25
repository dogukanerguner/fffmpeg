//! Sample-rate conversion through the `fffmpeg` binary against the system ffmpeg: the
//! default resampler is libswresample's, so `-ar`, `-af aresample` and the conversions
//! around `-ac` and `loudnorm` must give ffmpeg's samples.
//!
//! Where that has been verified bit for bit (ffmpeg 8 on AArch64 macOS) the outputs
//! must be identical. Elsewhere the sample count must be identical and the difference
//! is bounded: other CPUs sum the filter taps in another order (reproduced from
//! ffmpeg's kernels, but not verified against an ffmpeg running there) and other C
//! libraries round the `sin` of the filter design differently.
//!
//! Skipped (passing, with a note) without `ffmpeg`.
use std::path::PathBuf;
use std::process::Command;

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");

fn ffmpeg_version() -> Option<String> {
    let o = Command::new("ffmpeg").arg("-version").output().ok()?;
    if !o.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&o.stdout).to_string();
    Some(text.lines().next()?.strip_prefix("ffmpeg version ")?.trim_start_matches('n').to_string())
}

/// `Some(bit_exact)` when ffmpeg is there.
fn oracle() -> Option<bool> {
    let Some(v) = ffmpeg_version() else {
        eprintln!("ffmpeg not found: skipped");
        return None;
    };
    let exact = cfg!(all(target_arch = "aarch64", target_os = "macos")) && v.starts_with("8.");
    if !exact {
        eprintln!("ffmpeg {v} on this platform: compared with a bound, not bit for bit");
    }
    Some(exact)
}

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("resample-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(bin: &str, args: &[&str]) -> Vec<u8> {
    let o = Command::new(bin).args(args).output().unwrap();
    assert!(o.status.success(), "{bin} {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    o.stdout
}

// ----- test signals ------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    /// Uniform in `-1.0..1.0`.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// One channel of `kind` at `rate`, `n` samples, within `-1.0..=1.0`.
fn signal(kind: &str, rate: u32, n: usize, channel: usize) -> Vec<f64> {
    use std::f64::consts::TAU;
    let mut rng = Rng(0x9e3779b97f4a7c15 ^ (channel as u64 + 1).wrapping_mul(0xa0761d6478bd642f) ^ kind.len() as u64);
    let t = |i: usize| i as f64 / rate as f64;
    match kind {
        // partials up to near Nyquist plus a noise floor
        "music" => {
            let top = rate as f64 * 0.45;
            let parts: Vec<(f64, f64, f64)> = (0..24)
                .map(|k| (55.0 * 1.3f64.powi(k) % top + 20.0, rng.next() * TAU, 0.03 + 0.02 * rng.next().abs()))
                .collect();
            (0..n)
                .map(|i| parts.iter().map(|(f, p, a)| a * (TAU * f * t(i) + p).sin()).sum::<f64>() + 0.01 * rng.next())
                .collect()
        }
        // bursts of low-passed noise with pauses
        "speech" => {
            let mut lp = 0.0;
            (0..n)
                .map(|i| {
                    lp += 0.15 * (rng.next() - lp);
                    let env = (TAU * 3.0 * t(i) + channel as f64).sin().max(0.0).powi(2);
                    1.6 * lp * env
                })
                .collect()
        }
        // 20 Hz up to the Nyquist frequency
        "sweep" => {
            let dur = t(n);
            (0..n)
                .map(|i| 0.7 * (TAU * (20.0 * t(i) + (rate as f64 / 2.0 - 20.0) * t(i) * t(i) / (2.0 * dur))).sin())
                .collect()
        }
        "impulse" => (0..n).map(|i| if i % 997 == 500 + channel { 0.9 } else { 0.0 }).collect(),
        // square wave at full scale: the worst case for clipping and rounding
        "full" => (0..n).map(|i| if (i / 37 + channel) % 2 == 0 { 1.0 } else { -1.0 }).collect(),
        _ => unreachable!("unknown signal {kind}"),
    }
}

/// A WAV file of `channels` channels in `fmt` (`s16`, `s32`, `flt`, `dbl`).
fn write_wav(path: &str, kind: &str, rate: u32, channels: usize, fmt: &str, n: usize) {
    let planes: Vec<Vec<f64>> = (0..channels).map(|c| signal(kind, rate, n, c)).collect();
    let (tag, bytes): (u16, usize) = match fmt {
        "s16" => (1, 2),
        "s32" => (1, 4),
        "flt" => (3, 4),
        "dbl" => (3, 8),
        _ => unreachable!(),
    };
    let mut data = Vec::with_capacity(n * channels * bytes);
    for i in 0..n {
        for p in &planes {
            let v = p[i];
            match fmt {
                "s16" => data.extend(((v * 32767.0).round() as i16).to_le_bytes()),
                "s32" => data.extend(((v * 2147483647.0).round() as i32).to_le_bytes()),
                "flt" => data.extend((v as f32).to_le_bytes()),
                _ => data.extend(v.to_le_bytes()),
            }
        }
    }
    let block = (channels * bytes) as u16;
    let mut f = Vec::new();
    f.extend(b"RIFF");
    f.extend((36 + data.len() as u32).to_le_bytes());
    f.extend(b"WAVEfmt ");
    f.extend(16u32.to_le_bytes());
    f.extend(tag.to_le_bytes());
    f.extend((channels as u16).to_le_bytes());
    f.extend(rate.to_le_bytes());
    f.extend((rate * block as u32).to_le_bytes());
    f.extend(block.to_le_bytes());
    f.extend((bytes as u16 * 8).to_le_bytes());
    f.extend(b"data");
    f.extend((data.len() as u32).to_le_bytes());
    f.extend(data);
    std::fs::write(path, f).unwrap();
}

// ----- comparison --------------------------------------------------------------------------

/// Raw muxer / codec names of a sample format.
fn raw(fmt: &str) -> (&'static str, &'static str, usize) {
    match fmt {
        "s16" => ("s16le", "pcm_s16le", 2),
        "s32" => ("s32le", "pcm_s32le", 4),
        "flt" => ("f32le", "pcm_f32le", 4),
        "dbl" => ("f64le", "pcm_f64le", 8),
        _ => unreachable!(),
    }
}

fn samples(bytes: &[u8], fmt: &str) -> Vec<f64> {
    match fmt {
        "s16" => bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0).collect(),
        "s32" => {
            bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 / 2147483648.0).collect()
        }
        "flt" => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect(),
        _ => bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
    }
}

/// PSNR in dB for a full scale of 1.0.
fn psnr(a: &[u8], b: &[u8], fmt: &str) -> f64 {
    let (x, y) = (samples(a, fmt), samples(b, fmt));
    let e: f64 = x.iter().zip(&y).map(|(p, q)| (p - q).powi(2)).sum();
    if e == 0.0 {
        f64::INFINITY
    } else {
        -10.0 * (e / x.len().max(1) as f64).log10()
    }
}

/// Run the same arguments through both programs and compare the raw output in
/// `out_fmt`: identical when `exact`, else the same length and at least `bound` dB.
fn compare(what: &str, input: &str, args: &[&str], out_fmt: &str, exact: bool, bound: f64) {
    let (muxer, codec, _) = raw(out_fmt);
    let mut all = vec!["-v", "error", "-i", input];
    all.extend_from_slice(args);
    all.extend_from_slice(&["-c:a", codec, "-f", muxer, "-"]);
    let (ours, theirs) = (run(FFFMPEG, &all), run("ffmpeg", &all));
    assert!(!theirs.is_empty(), "{what}: ffmpeg wrote nothing");
    assert_eq!(ours.len(), theirs.len(), "{what}: sample count");
    if exact {
        let differing = ours.iter().zip(&theirs).filter(|(a, b)| a != b).count();
        assert!(
            ours == theirs,
            "{what}: not ffmpeg's bits ({differing} bytes, {:.1} dB)",
            psnr(&ours, &theirs, out_fmt)
        );
    } else {
        let p = psnr(&ours, &theirs, out_fmt);
        assert!(p >= bound, "{what}: PSNR {p:.1} dB against ffmpeg, expected at least {bound}");
    }
}

/// The bound where bit-exactness is not verified: 120 dB, except that 16-bit output
/// may round a few samples the other way (one step of 2^-15 in every few hundred
/// samples is 110 dB).
fn loose(out_fmt: &str) -> f64 {
    if out_fmt == "s16" {
        105.0
    } else {
        120.0
    }
}

const RATES: [(u32, u32); 13] = [
    (44100, 48000),
    (48000, 44100),
    (48000, 16000),
    (44100, 16000),
    (48000, 8000),
    (44100, 192000),
    (48000, 192000),
    (192000, 44100),
    (192000, 48000),
    (96000, 48000),
    (22050, 44100),
    (8000, 44100),
    (48000, 47999),
];

/// Every rate pair, stereo, for each sample format kept from input to output, through
/// `-ar` and through `-af aresample`.
#[test]
fn rate_pairs_match_ffmpeg() {
    let Some(exact) = oracle() else { return };
    let d = dir("rates");
    for (a, b) in RATES {
        for fmt in ["s16", "s32", "flt", "dbl"] {
            let input = d.join(format!("{a}-{fmt}.wav")).to_string_lossy().into_owned();
            write_wav(&input, "music", a, 2, fmt, a as usize / 4 + 13);
            let (rate, af) = (b.to_string(), format!("aresample={b}"));
            compare(&format!("{a} -> {b} {fmt} -ar"), &input, &["-ar", &rate], fmt, exact, loose(fmt));
            compare(&format!("{a} -> {b} {fmt} -af"), &input, &["-af", &af], fmt, exact, loose(fmt));
        }
    }
}

/// Every pair of input and output sample format: the format swresample works in, and
/// its conversions on the way in and out.
#[test]
fn sample_formats_match_ffmpeg() {
    let Some(exact) = oracle() else { return };
    let d = dir("formats");
    for (a, b) in [(44100u32, 48000u32), (48000, 16000)] {
        for from in ["s16", "s32", "flt", "dbl"] {
            let input = d.join(format!("{a}-{from}.wav")).to_string_lossy().into_owned();
            write_wav(&input, "music", a, 2, from, a as usize / 4 + 5);
            for to in ["s16", "s32", "flt", "dbl"] {
                let rate = b.to_string();
                compare(&format!("{a} -> {b} {from} -> {to}"), &input, &["-ar", &rate], to, exact, loose(to));
            }
        }
    }
}

/// Mono and 5.1, and material that stresses the edges: speech with pauses, a sweep to
/// Nyquist, impulses, and a full-scale square wave that overshoots and clips.
#[test]
fn layouts_and_signals_match_ffmpeg() {
    let Some(exact) = oracle() else { return };
    let d = dir("signals");
    for ch in [1usize, 6] {
        for (a, b) in [(48000u32, 44100u32), (44100, 48000), (48000, 16000)] {
            for fmt in ["s16", "flt"] {
                let input = d.join(format!("{ch}ch-{a}-{fmt}.wav")).to_string_lossy().into_owned();
                write_wav(&input, "music", a, ch, fmt, a as usize / 4 + 7);
                compare(&format!("{ch} ch {a} -> {b} {fmt}"), &input, &["-ar", &b.to_string()], fmt, exact, loose(fmt));
            }
        }
    }
    for kind in ["speech", "sweep", "impulse", "full"] {
        for (a, b) in [(44100u32, 48000u32), (48000, 16000), (96000, 48000)] {
            for fmt in ["s16", "flt", "dbl"] {
                let input = d.join(format!("{kind}-{a}-{fmt}.wav")).to_string_lossy().into_owned();
                write_wav(&input, kind, a, 2, fmt, a as usize / 3 + 1);
                // a clipped square wave differs by whole steps wherever it rounds differently
                let bound = if kind == "full" { loose(fmt).min(100.0) } else { loose(fmt) };
                compare(&format!("{kind} {a} -> {b} {fmt}"), &input, &["-ar", &b.to_string()], fmt, exact, bound);
            }
        }
    }
    // shorter than the filter: no output at all from either; just above: the same few samples
    for (n, expect_empty) in [(40usize, false), (300, false), (20, true)] {
        let input = d.join(format!("short-{n}.wav")).to_string_lossy().into_owned();
        write_wav(&input, "music", 44100, 2, "s16", n);
        let args = ["-v", "error", "-i", &input, "-ar", "48000", "-f", "s16le", "-"];
        let theirs = run("ffmpeg", &args);
        assert_eq!(theirs.is_empty(), expect_empty, "{n} samples");
        if !expect_empty {
            compare(&format!("{n} samples"), &input, &["-ar", "48000"], "s16", exact, 100.0);
        }
    }
}

/// The options of `aresample` that shape the filter.
#[test]
fn options_match_ffmpeg() {
    let Some(exact) = oracle() else { return };
    let d = dir("options");
    for fmt in ["s16", "flt", "dbl"] {
        let input = d.join(format!("in-{fmt}.wav")).to_string_lossy().into_owned();
        write_wav(&input, "music", 44100, 2, fmt, 12000);
        for af in [
            "aresample=48000:filter_size=16",
            "aresample=48000:filter_size=64",
            "aresample=48000:phase_shift=8",
            "aresample=48000:phase_shift=6:linear_interp=0",
            "aresample=48000:exact_rational=0",
            "aresample=48000:linear_interp=0:exact_rational=0",
            "aresample=32000:cutoff=0.8",
            "aresample=32000:cutoff=0.99:filter_size=24",
            "aresample=48000:kaiser_beta=12",
            "aresample=37123",
            "aresample=osr=22050:filter_size=20:phase_shift=9",
            "aformat=sample_rates=48000",
        ] {
            compare(&format!("{af} {fmt}"), &input, &["-af", af], fmt, exact, loose(fmt));
        }
    }
    let input = d.join("in-s16.wav").to_string_lossy().into_owned();
    // libsoxr is not there: a clear error, not another resampler in its place
    let o = Command::new(FFFMPEG)
        .args(["-v", "error", "-i", &input, "-af", "aresample=48000:resampler=soxr", "-f", "s16le", "-"])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("soxr"), "{}", String::from_utf8_lossy(&o.stderr));
    // the sharper resampler of earlier versions stays available by name
    let fff = run(FFFMPEG, &["-v", "error", "-i", &input, "-af", "aresample=48000:resampler=fff", "-f", "s16le", "-"]);
    assert_eq!(fff.len() / 4, (12000usize * 48000).div_ceil(44100));
}

/// Conversions ffmpeg inserts by itself: channels together with the rate (`-ac` with
/// `-ar` is one swresample context that picks the order), the 192 kHz of `loudnorm`
/// and the way back from it, and float to integer at the end of a filter chain.
#[test]
fn implicit_conversions_match_ffmpeg() {
    let Some(exact) = oracle() else { return };
    let d = dir("implicit");
    let p = |f: &str| d.join(f).to_string_lossy().into_owned();
    let (stereo16, stereo_f, mono16, six16, long16) =
        (p("stereo16.wav"), p("stereo-f.wav"), p("mono16.wav"), p("six16.wav"), p("long16.wav"));
    write_wav(&stereo16, "speech", 48000, 2, "s16", 14001);
    write_wav(&stereo_f, "music", 44100, 2, "flt", 14001);
    write_wav(&mono16, "music", 44100, 1, "s16", 14001);
    write_wav(&six16, "music", 48000, 6, "s16", 14001);
    write_wav(&long16, "music", 44100, 2, "s16", 44100 * 4);

    compare("stereo -ac 1 -ar 16000", &stereo16, &["-ac", "1", "-ar", "16000"], "s16", exact, 105.0);
    compare("mono -ac 2 -ar 48000", &mono16, &["-ac", "2", "-ar", "48000"], "s16", exact, 105.0);
    compare("5.1 -ac 2 -ar 16000", &six16, &["-ac", "2", "-ar", "16000"], "s16", exact, 105.0);
    // the mixer rounds its sums differently in the last bit of single precision
    compare("5.1 -ac 2 -ar 96000", &six16, &["-ac", "2", "-ar", "96000"], "s16", false, 120.0);
    compare("stereo -ac 1 -ar 16000 float", &stereo16, &["-ac", "1", "-ar", "16000"], "flt", false, 150.0);

    // float to 16 bits without a resampler in between rounds like swresample too
    compare("float to s16", &stereo_f, &[], "s16", exact, 105.0);
    compare("float to s16 after a filter", &stereo_f, &["-af", "volume=0.5"], "s16", exact, 105.0);
    compare("float to s32", &stereo_f, &[], "s32", exact, 120.0);

    // loudnorm: up to 192 kHz in front of it, and back down behind it
    for (what, args, fmt) in [
        ("loudnorm -ar 44100", &["-af", "loudnorm", "-ar", "44100"][..], "s16"),
        ("loudnorm -ar 48000", &["-af", "loudnorm", "-ar", "48000"][..], "flt"),
        ("loudnorm at 192 kHz", &["-af", "loudnorm"][..], "s16"),
        ("loudnorm at 192 kHz, double", &["-af", "loudnorm"][..], "dbl"),
        ("loudnorm,aresample", &["-af", "loudnorm=I=-14:TP=-1:LRA=11,aresample=44100"][..], "s16"),
    ] {
        // not verified off AArch64 macOS: the rounding noise of the resampler passes
        // through the gain control of the filter
        compare(what, &long16, args, fmt, exact, 80.0);
    }
}
