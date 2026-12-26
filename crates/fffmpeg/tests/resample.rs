//! Sample-rate, channel and sample-format conversion through the `fffmpeg` binary
//! against the system ffmpeg: the converter is libswresample's, so `-ar`, `-ac`,
//! `-af aresample` / `aformat` / `pan` and the conversions around `loudnorm` must give
//! ffmpeg's samples.
//!
//! Where that has been verified bit for bit (see [`oracle`]) the outputs must be
//! identical. Elsewhere the sample count must be identical and the difference is
//! bounded.
//!
//! Every comparison writes one line to stderr, past the capture of the test harness
//! (`swrcmp <case>: bit-identical` or the PSNR, the largest difference and the number
//! of differing samples), and every test a summary line, so that a CI log shows what
//! an ffmpeg on that machine agrees with.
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
    let v = text.lines().next()?.strip_prefix("ffmpeg version ")?.trim_start_matches('n');
    Some(v.split_whitespace().next()?.to_string())
}

/// The ffmpeg at hand and what is expected of a comparison with it.
#[derive(Clone, Copy)]
struct Oracle {
    /// Outputs must be bit-identical: the pairs of platform and ffmpeg for which that
    /// has been verified. libswresample's arithmetic depends on the CPU (its kernels)
    /// and on the compiler that built it (contraction of `a*b + c`), and the filter on
    /// the C library; fffmpeg follows what it found on these:
    ///
    /// * macOS on Apple silicon (Homebrew build, 8.1),
    /// * Linux on x86-64 (Ubuntu's 8.0, static builds of 8.1 and 9.1, AMD Zen 3 / 4),
    /// * Linux on AArch64 (static builds of 8.1 and 9.1, Neoverse N2),
    /// * Windows on x86-64 (a MinGW build of 8.1, AMD Zen 4),
    /// * macOS on x86-64 (a static build of 9.1 by Apple clang, Intel Coffee Lake;
    ///   no 8.x was at hand there, so only 9.1 and later are held to it).
    ///
    /// Older versions are compared with a bound: 6.1 on AArch64 resamples 16-bit
    /// integers with another rounding in some hundredth of the samples.
    exact: bool,
    /// From ffmpeg 9.1 on a matrix that only copies channels leaves 32-bit integers
    /// as they are (before, they went through single precision and lost their low
    /// bits). fffmpeg does what 9.1 does.
    copies_keep_s32: bool,
}

/// `None` (with a note) without ffmpeg.
fn oracle() -> Option<Oracle> {
    let Some(v) = ffmpeg_version() else {
        eprintln!("ffmpeg not found: skipped");
        return None;
    };
    // a snapshot of the development branch ("N-130772-g...") counts as the newest
    let mut numbers = v.split(|c: char| !c.is_ascii_digit()).map(|n| n.parse::<u32>().ok());
    let (major, minor) = match (v.starts_with('N'), numbers.next().flatten(), numbers.next().flatten()) {
        (true, _, _) => (u32::MAX, 0),
        (false, Some(major), minor) => (major, minor.unwrap_or(0)),
        _ => (0, 0),
    };
    let platform = cfg!(any(
        all(target_arch = "aarch64", target_os = "macos"),
        all(target_arch = "x86_64", target_os = "linux"),
        all(target_arch = "aarch64", target_os = "linux"),
        all(target_arch = "x86_64", target_os = "windows"),
    ));
    let intel_mac = cfg!(all(target_arch = "x86_64", target_os = "macos"));
    let exact = (platform && major >= 8) || (intel_mac && (major, minor) >= (9, 1));
    log(&format!(
        "swrcmp oracle: ffmpeg {v} on {} {}: {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        if exact { "outputs must be bit-identical" } else { "compared with a bound, not bit for bit" }
    ));
    Some(Oracle { exact, copies_keep_s32: (major, minor) >= (9, 1) })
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
        // a tone under coloured noise with a slow tremolo: every sample has all its
        // low bits in play, which is what finds a rounding that differs
        "noisy" => {
            let (mut lp, mut lp2) = (0.0, 0.0);
            (0..n)
                .map(|i| {
                    lp += 0.2 * (rng.next() - lp);
                    lp2 += 0.02 * (rng.next() - lp2);
                    let trem = 1.0 - 0.35 * (1.0 + (TAU * 0.9 * t(i) + channel as f64).sin());
                    (0.24 * (TAU * 440.0 * t(i)).sin() + 0.5 * lp + 1.5 * lp2 + 0.05 * rng.next()) * trem
                })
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
    write_wav_layout(path, kind, rate, channels, 0, fmt, n);
}

/// [`write_wav`] with a channel mask (`WAVE_FORMAT_EXTENSIBLE`) when `mask` is not 0.
fn write_wav_layout(path: &str, kind: &str, rate: u32, channels: usize, mask: u32, fmt: &str, n: usize) {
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
            let v = p[i].clamp(-1.0, 1.0);
            match fmt {
                "s16" => data.extend(((v * 32767.0).round() as i16).to_le_bytes()),
                "s32" => data.extend(((v * 2147483647.0).round() as i32).to_le_bytes()),
                "flt" => data.extend((v as f32).to_le_bytes()),
                _ => data.extend(v.to_le_bytes()),
            }
        }
    }
    let block = (channels * bytes) as u16;
    let fmt_len: u32 = if mask != 0 { 40 } else { 16 };
    let mut f = Vec::new();
    f.extend(b"RIFF");
    f.extend((20 + fmt_len + data.len() as u32).to_le_bytes());
    f.extend(b"WAVEfmt ");
    f.extend(fmt_len.to_le_bytes());
    f.extend((if mask != 0 { 0xfffe } else { tag }).to_le_bytes());
    f.extend((channels as u16).to_le_bytes());
    f.extend(rate.to_le_bytes());
    f.extend((rate * block as u32).to_le_bytes());
    f.extend(block.to_le_bytes());
    f.extend((bytes as u16 * 8).to_le_bytes());
    if mask != 0 {
        f.extend(22u16.to_le_bytes());
        f.extend((bytes as u16 * 8).to_le_bytes());
        f.extend(mask.to_le_bytes());
        // KSDATAFORMAT_SUBTYPE_PCM / IEEE_FLOAT
        f.extend(tag.to_le_bytes());
        f.extend([0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
    }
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

/// Write a line to stderr without going through the output capture of the harness.
fn log(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// The comparisons of one test: logged one by one, judged together at the end so that
/// one log shows every case.
struct Report {
    test: &'static str,
    exact: bool,
    total: usize,
    identical: usize,
    worst: f64,
    failures: Vec<String>,
}

impl Report {
    fn new(test: &'static str, exact: bool) -> Report {
        Report { test, exact, total: 0, identical: 0, worst: f64::INFINITY, failures: Vec::new() }
    }

    /// Run the same arguments through both programs and compare the raw output in
    /// `out_fmt`: identical when the platform is verified (and `exact`), else the
    /// same length and at least `bound` dB.
    fn compare(&mut self, what: &str, input: &str, args: &[&str], out_fmt: &str, exact: bool, bound: f64) {
        let (muxer, codec, bytes) = raw(out_fmt);
        let mut all = vec!["-v", "error", "-i", input];
        all.extend_from_slice(args);
        all.extend_from_slice(&["-c:a", codec, "-f", muxer, "-"]);
        let (ours, theirs) = (run(FFFMPEG, &all), run("ffmpeg", &all));
        self.total += 1;
        if theirs.is_empty() {
            self.failures.push(format!("{what}: ffmpeg wrote nothing"));
            return;
        }
        if ours.len() != theirs.len() {
            log(&format!("swrcmp {what}: LENGTH {} samples, ffmpeg {}", ours.len() / bytes, theirs.len() / bytes));
            self.failures.push(format!("{what}: {} samples, ffmpeg {}", ours.len() / bytes, theirs.len() / bytes));
            return;
        }
        if ours == theirs {
            self.identical += 1;
            log(&format!("swrcmp {what}: bit-identical"));
            return;
        }
        let (x, y) = (samples(&ours, out_fmt), samples(&theirs, out_fmt));
        let differing = x.iter().zip(&y).filter(|(a, b)| a != b).count();
        let max = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let p = psnr(&ours, &theirs, out_fmt);
        self.worst = self.worst.min(p);
        log(&format!("swrcmp {what}: PSNR {p:.1} dB, max diff {max:.3e}, {differing} of {} samples differ", x.len()));
        if self.exact && exact {
            self.failures.push(format!("{what}: not ffmpeg's bits ({differing} samples, {p:.1} dB)"));
        } else if p < bound {
            self.failures.push(format!("{what}: PSNR {p:.1} dB against ffmpeg, expected at least {bound}"));
        }
    }

    fn finish(self) {
        log(&format!(
            "swrcmp summary {}: {} of {} bit-identical{} (bit-exactness {})",
            self.test,
            self.identical,
            self.total,
            if self.worst.is_finite() { format!(", worst PSNR {:.1} dB", self.worst) } else { String::new() },
            if self.exact { "required" } else { "not required here" }
        ));
        assert!(self.failures.is_empty(), "{}:\n{}", self.test, self.failures.join("\n"));
    }
}

/// The bound where bit-exactness is not verified: 120 dB, except that 16-bit output
/// may round samples the other way. That depends on how ffmpeg cuts the stream into
/// blocks where its conversion to 16 bits does not round like its C code (AArch64):
/// with ffmpeg 6.1, which reads PCM in other packets, up to a tenth of the samples
/// of a downmix are one step of 2^-15 off (99 dB).
fn loose(out_fmt: &str) -> f64 {
    if out_fmt == "s16" {
        96.0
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
    let Some(o) = oracle() else { return };
    let mut r = Report::new("rate_pairs", o.exact);
    let d = dir("rates");
    for (a, b) in RATES {
        for fmt in ["s16", "s32", "flt", "dbl"] {
            for kind in ["music", "noisy"] {
                let input = d.join(format!("{kind}-{a}-{fmt}.wav")).to_string_lossy().into_owned();
                write_wav(&input, kind, a, 2, fmt, a as usize / 4 + 13);
                let (rate, af) = (b.to_string(), format!("aresample={b}"));
                r.compare(&format!("{kind} {a} -> {b} {fmt} -ar"), &input, &["-ar", &rate], fmt, true, loose(fmt));
                r.compare(&format!("{kind} {a} -> {b} {fmt} -af"), &input, &["-af", &af], fmt, true, loose(fmt));
            }
        }
    }
    r.finish();
}

/// Every pair of input and output sample format: the format swresample works in, and
/// its conversions on the way in and out.
#[test]
fn sample_formats_match_ffmpeg() {
    let Some(o) = oracle() else { return };
    let mut r = Report::new("sample_formats", o.exact);
    let d = dir("formats");
    for (a, b) in [(44100u32, 48000u32), (48000, 16000)] {
        for from in ["s16", "s32", "flt", "dbl"] {
            let input = d.join(format!("{a}-{from}.wav")).to_string_lossy().into_owned();
            write_wav(&input, "noisy", a, 2, from, a as usize / 4 + 5);
            for to in ["s16", "s32", "flt", "dbl"] {
                let rate = b.to_string();
                r.compare(&format!("{a} -> {b} {from} -> {to}"), &input, &["-ar", &rate], to, true, loose(to));
            }
        }
    }
    r.finish();
}

/// Mono and 5.1, and material that stresses the edges: speech with pauses, a sweep to
/// Nyquist, impulses, and a full-scale square wave that overshoots and clips.
#[test]
fn layouts_and_signals_match_ffmpeg() {
    let Some(o) = oracle() else { return };
    let mut r = Report::new("layouts_and_signals", o.exact);
    let d = dir("signals");
    for ch in [1usize, 6] {
        for (a, b) in [(48000u32, 44100u32), (44100, 48000), (48000, 16000)] {
            for fmt in ["s16", "flt"] {
                let input = d.join(format!("{ch}ch-{a}-{fmt}.wav")).to_string_lossy().into_owned();
                write_wav(&input, "noisy", a, ch, fmt, a as usize / 4 + 7);
                let rate = b.to_string();
                r.compare(&format!("{ch} ch {a} -> {b} {fmt}"), &input, &["-ar", &rate], fmt, true, loose(fmt));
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
                r.compare(&format!("{kind} {a} -> {b} {fmt}"), &input, &["-ar", &b.to_string()], fmt, true, bound);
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
            r.compare(&format!("{n} samples"), &input, &["-ar", "48000"], "s16", true, 100.0);
        }
    }
    r.finish();
}

/// The options of `aresample` that shape the filter.
#[test]
fn options_match_ffmpeg() {
    let Some(o) = oracle() else { return };
    let mut r = Report::new("options", o.exact);
    let d = dir("options");
    for fmt in ["s16", "flt", "dbl"] {
        let input = d.join(format!("in-{fmt}.wav")).to_string_lossy().into_owned();
        write_wav(&input, "noisy", 44100, 2, fmt, 12000);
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
            r.compare(&format!("{af} {fmt}"), &input, &["-af", af], fmt, true, loose(fmt));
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
    r.finish();
}

/// Channel conversion, alone and together with the rate (`-ac` with `-ar` is one
/// swresample context that picks the order of the two): every working format of the
/// mixer, its kernels for one, two and many inputs per output and for 5.1 / 7.1 to
/// stereo, and the normalisation for integer output.
#[test]
fn mixing_matches_ffmpeg() {
    let Some(o) = oracle() else { return };
    let mut r = Report::new("mixing", o.exact);
    let d = dir("mixing");
    // (name, channels, WAV channel mask, channel counts to convert to)
    let layouts: [(&str, usize, u32, &[usize]); 5] = [
        ("mono", 1, 0, &[2]),
        ("stereo", 2, 0, &[1, 6]),
        ("5.1", 6, 0x3f, &[2, 1]),
        ("5.1(side)", 6, 0x60f, &[2]),
        ("7.1", 8, 0x63f, &[2, 1, 6]),
    ];
    for (name, ch, mask, targets) in layouts {
        for from in ["s16", "s32", "flt", "dbl"] {
            let input = d.join(format!("{ch}-{mask:x}-{from}.wav")).to_string_lossy().into_owned();
            write_wav_layout(&input, "noisy", 48000, ch, mask, from, 20011);
            for ac in targets {
                for ar in ["", "16000", "44100", "96000"] {
                    let mut tos = vec![from, "s16", "flt"];
                    tos.dedup();
                    for to in tos {
                        let ac = ac.to_string();
                        let mut args = vec!["-ac", ac.as_str()];
                        if !ar.is_empty() {
                            args.extend(["-ar", ar]);
                        }
                        let what =
                            format!("{name} {from} -ac {ac}{}{ar} -> {to}", if ar.is_empty() { "" } else { " -ar " });
                        // stereo to 5.1 only copies the two channels
                        let copies = name == "stereo" && ac == "6" && ar.is_empty() && from == "s32" && to == "s32";
                        r.compare(&what, &input, &args, to, !copies || o.copies_keep_s32, loose(to));
                    }
                }
            }
        }
    }
    r.finish();
}

/// A layout change that only copies channels leaves 32-bit integers as they are
/// (ffmpeg 9.1 and later; needs no ffmpeg to check).
#[test]
fn copied_channels_keep_their_bits() {
    let d = dir("copies");
    let input = d.join("stereo-s32.wav").to_string_lossy().into_owned();
    write_wav(&input, "noisy", 48000, 2, "s32", 5003);
    let read = |args: &[&str]| -> Vec<i32> {
        let mut all = vec!["-v", "error", "-i", input.as_str()];
        all.extend_from_slice(args);
        all.extend_from_slice(&["-c:a", "pcm_s32le", "-f", "s32le", "-"]);
        run(FFFMPEG, &all).chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let (plain, wide) = (read(&[]), read(&["-ac", "6"]));
    assert_eq!(plain.len(), 5003 * 2);
    assert_eq!(wide.len(), 5003 * 6);
    assert!(plain.iter().any(|v| v & 0xff != 0), "the input uses its low bits");
    for (i, (p, w)) in plain.chunks_exact(2).zip(wide.chunks_exact(6)).enumerate() {
        assert_eq!((w[0], w[1]), (p[0], p[1]), "sample {i}");
        assert_eq!(&w[2..], &[0; 4], "sample {i}");
    }
}

/// The speech-to-text shape: stereo to mono at 16 kHz, on a longer noisy signal.
#[test]
fn downmix_to_16k_mono_matches_ffmpeg() {
    let Some(o) = oracle() else { return };
    let mut r = Report::new("downmix_to_16k_mono", o.exact);
    let d = dir("stt");
    for (rate, fmt) in [(48000u32, "s16"), (44100, "s16"), (48000, "flt"), (44100, "s32")] {
        let input = d.join(format!("{rate}-{fmt}.wav")).to_string_lossy().into_owned();
        write_wav(&input, "noisy", rate, 2, fmt, rate as usize * 4);
        for to in ["s16", "flt"] {
            let what = format!("{rate} Hz stereo {fmt} -ar 16000 -ac 1 -> {to}");
            r.compare(&what, &input, &["-ar", "16000", "-ac", "1"], to, true, loose(to));
        }
    }
    r.finish();
}

/// Filters that mix channels: `aformat` and `aresample` with a layout are the same
/// swresample context as `-ac`; `pan` runs one with its own matrix in the sample
/// format of the link (integers for 8 / 16-bit input).
#[test]
fn mixing_filters_match_ffmpeg() {
    let Some(o) = oracle() else { return };
    let mut r = Report::new("mixing_filters", o.exact);
    let d = dir("mixfilters");
    let cases: [(usize, &[&str]); 3] = [
        (
            2,
            &[
                "aformat=channel_layouts=mono",
                "aresample=ochl=5.1",
                "pan=mono|c0=0.5*c0+0.5*c1",
                "pan=mono|c0=0.3*c0+0.9*c1",
                "pan=mono|c0=1.7*c0+0.9*c1",
                "pan=stereo|c0=c1|c1=c0",
                "pan=stereo|c0=0.37*c0+0.11*c1|c1=0.83*c1",
                "pan=stereo|c0=1.3*c0|c1=2.5*c1",
            ],
        ),
        (
            6,
            &[
                "aformat=channel_layouts=stereo",
                "aresample=ochl=stereo",
                "aresample=ochl=stereo:lfe_mix_level=0.5",
                "aresample=ochl=mono:lfe_mix_level=0.4:clev=0.6:slev=0.3",
                "aresample=44100:ochl=stereo:lfe_mix_level=0.5:slev=0.4",
                "aresample=ochl=quad",
                "aresample=ochl=3.0",
                "pan=stereo|c0=c0+0.5*c2+0.3*c4|c1=c1+0.5*c2+0.3*c5",
                "pan=stereo|c0<c0+c2+c4|c1<c1+c2+c5",
                "pan=stereo|c0=0.4*c0+0.25*c2+0.2*c3+0.15*c4|c1=0.4*c1+0.25*c2+0.2*c3+0.15*c5",
                "pan=mono|c0=0.2*c0+0.13*c1+0.31*c2+0.07*c3+0.11*c4+0.09*c5",
                "pan=5.1|c0=c1|c1=c0|c2=0.5*c2|c3=c3|c4=0.3*c4+0.2*c5|c5=c5",
            ],
        ),
        (
            8,
            &[
                "aformat=channel_layouts=5.1",
                "aresample=ochl=stereo:lfe_mix_level=0.25",
                "aresample=ochl=5.1(side)",
                "aresample=ochl=mono:lfe_mix_level=0.3",
                "pan=stereo|c0=0.3*c0+0.2*c2+0.1*c3+0.15*c4+0.12*c6|c1=0.3*c1+0.2*c2+0.1*c3+0.15*c5+0.12*c7",
            ],
        ),
    ];
    for (ch, filters) in cases {
        for from in ["s16", "s32", "flt", "dbl"] {
            let input = d.join(format!("{ch}-{from}.wav")).to_string_lossy().into_owned();
            let mask = [0, 0, 0, 0, 0, 0, 0x3f, 0, 0x63f][ch];
            write_wav_layout(&input, "noisy", 48000, ch, mask, from, 20011);
            for af in filters {
                let mut tos = vec![from, "s16", "flt"];
                tos.dedup();
                for to in tos {
                    let copies = *af == "aresample=ochl=5.1" && ch == 2 && from == "s32" && to == "s32";
                    let what = format!("{ch} ch {from} {af} -> {to}");
                    r.compare(&what, &input, &["-af", af], to, !copies || o.copies_keep_s32, loose(to));
                }
            }
        }
    }
    r.finish();
}

/// Conversions ffmpeg inserts by itself: the 192 kHz of `loudnorm` and the way back
/// from it, float to integer at the end of a filter chain, 8-bit samples.
#[test]
fn implicit_conversions_match_ffmpeg() {
    let Some(o) = oracle() else { return };
    let mut r = Report::new("implicit_conversions", o.exact);
    let d = dir("implicit");
    let p = |f: &str| d.join(f).to_string_lossy().into_owned();
    let (stereo_f, stereo_d, long16) = (p("stereo-f.wav"), p("stereo-d.wav"), p("long16.wav"));
    write_wav(&stereo_f, "noisy", 44100, 2, "flt", 14001);
    write_wav(&stereo_d, "noisy", 44100, 2, "dbl", 14001);
    write_wav(&long16, "noisy", 44100, 2, "s16", 44100 * 4);

    // float to integers without a resampler in between rounds like swresample too
    r.compare("float to s16", &stereo_f, &[], "s16", true, 105.0);
    r.compare("float to s16 after a filter", &stereo_f, &["-af", "volume=0.5"], "s16", true, 105.0);
    r.compare("float to s32", &stereo_f, &[], "s32", true, 120.0);
    r.compare("double to s16", &stereo_d, &[], "s16", true, 105.0);
    r.compare("double to s32", &stereo_d, &[], "s32", true, 120.0);
    // the output window is counted in samples behind the conversion, whatever frames
    // the samples arrive in
    r.compare("trimmed and resampled", &long16, &["-t", "0.3", "-ar", "48000"], "s16", true, 105.0);
    r.compare("trimmed to a fraction", &long16, &["-t", "0.123456", "-ar", "8000"], "s16", true, 105.0);
    let window = ["-ss", "0.0333", "-t", "0.3", "-ac", "1", "-ar", "22050"];
    r.compare("seek, trim, downmix, resample", &long16, &window, "s16", true, 105.0);

    // loudnorm: up to 192 kHz in front of it, and back down behind it. Off the
    // verified platforms the rounding noise of the resampler passes through the gain
    // control of the filter.
    for (what, args, fmt) in [
        ("loudnorm -ar 44100", &["-af", "loudnorm", "-ar", "44100"][..], "s16"),
        ("loudnorm -ar 48000", &["-af", "loudnorm", "-ar", "48000"][..], "flt"),
        ("loudnorm -ac 1 -ar 16000", &["-af", "loudnorm", "-ac", "1", "-ar", "16000"][..], "s16"),
        ("loudnorm at 192 kHz", &["-af", "loudnorm"][..], "s16"),
        ("loudnorm at 192 kHz, double", &["-af", "loudnorm"][..], "dbl"),
        ("loudnorm,aresample", &["-af", "loudnorm=I=-14:TP=-1:LRA=11,aresample=44100"][..], "s16"),
    ] {
        r.compare(what, &long16, args, fmt, true, 80.0);
    }
    r.finish();
}
