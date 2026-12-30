//! Time limits, time strings and `loudnorm` reports through the `fffmpeg` binary
//! against the system ffmpeg.
//!
//! * `-ss` / `-t` / `-to` / `-sseof` / `-itsoffset` in front of an input and behind it:
//!   the same number of samples as ffmpeg, and for PCM and FLAC the same samples.
//! * Time strings: the fraction is cut after the microsecond, as ffmpeg cuts it.
//! * `loudnorm`: the statistics it prints (`print_format=json` and `summary`).
//!
//! Every comparison writes one line to stderr past the capture of the test harness
//! (`audiocmp <case>: identical`, or what differs). Skipped (passing, with a note)
//! without `ffmpeg`.
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");

fn have_ffmpeg() -> bool {
    let ok = Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("ffmpeg not found: skipped");
    }
    ok
}

/// `(major, minor)` of the ffmpeg at hand; a snapshot of its development branch
/// counts as the newest.
fn ffmpeg_version() -> (u32, u32) {
    let o = Command::new("ffmpeg").arg("-version").output().unwrap();
    let text = String::from_utf8_lossy(&o.stdout).to_string();
    let v = text.lines().next().and_then(|l| l.strip_prefix("ffmpeg version ")).unwrap_or("").trim_start_matches('n');
    if v.starts_with('N') {
        return (u32::MAX, 0);
    }
    let mut numbers = v.split(|c: char| !c.is_ascii_digit()).map(|n| n.parse::<u32>().unwrap_or(0));
    (numbers.next().unwrap_or(0), numbers.next().unwrap_or(0))
}

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("audio-cli-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn log(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// Stdout of a run, or the end of what it wrote to stderr when it failed.
fn run(bin: &str, args: &[&str]) -> Result<Vec<u8>, String> {
    let o = Command::new(bin).args(args).stdin(Stdio::null()).output().unwrap();
    if o.status.success() {
        Ok(o.stdout)
    } else {
        let e = String::from_utf8_lossy(&o.stderr);
        Err(e.trim().lines().last().unwrap_or("failed").to_string())
    }
}

/// Deterministic noise with a tone: `seconds` of `channels` channels as 16-bit WAV.
fn write_wav(path: &Path, rate: u32, channels: usize, seconds: f64, gain: f64) {
    let n = (rate as f64 * seconds).round() as usize;
    let mut state = 0x2545f4914f6cdd1du64 ^ rate as u64 ^ ((channels as u64) << 40);
    let mut data = Vec::with_capacity(n * channels * 2);
    let mut lp = vec![0.0f64; channels];
    for i in 0..n {
        let t = i as f64 / rate as f64;
        // louder and quieter stretches, so that loudness has a range
        let env = 0.35 + 0.65 * (0.5 + 0.5 * (std::f64::consts::TAU * 0.37 * t).sin()).powi(2);
        for (c, lp) in lp.iter_mut().enumerate() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
            *lp += 0.12 * (noise - *lp);
            let tone = (std::f64::consts::TAU * (220.0 + 110.0 * c as f64) * t).sin();
            let v = (gain * env * (0.3 * tone + 1.4 * *lp + 0.02 * noise)).clamp(-1.0, 1.0);
            data.extend(((v * 32767.0).round() as i16).to_le_bytes());
        }
    }
    let block = (channels * 2) as u16;
    let mut f = Vec::new();
    f.extend(b"RIFF");
    f.extend((36 + data.len() as u32).to_le_bytes());
    f.extend(b"WAVEfmt ");
    f.extend(16u32.to_le_bytes());
    f.extend(1u16.to_le_bytes());
    f.extend((channels as u16).to_le_bytes());
    f.extend(rate.to_le_bytes());
    f.extend((rate * block as u32).to_le_bytes());
    f.extend(block.to_le_bytes());
    f.extend(16u16.to_le_bytes());
    f.extend(b"data");
    f.extend((data.len() as u32).to_le_bytes());
    f.extend(data);
    std::fs::write(path, f).unwrap();
}

/// The comparisons of one test: logged one by one, judged together.
struct Report {
    test: &'static str,
    total: usize,
    identical: usize,
    failures: Vec<String>,
    /// Sample frames ffmpeg is allowed to put out fewer than fffmpeg (see the AAC
    /// cases of the compressed inputs).
    tail: usize,
}

impl Report {
    fn new(test: &'static str) -> Report {
        Report { test, total: 0, identical: 0, failures: Vec::new(), tail: 0 }
    }

    /// Both programs with the same arguments, raw 16-bit output: the same number of
    /// samples, and with `bits` the same samples.
    fn compare(&mut self, what: &str, args: &[&str], channels: usize, bits: bool) {
        let mut all = vec!["-v", "error"];
        all.extend_from_slice(args);
        all.extend_from_slice(&["-c:a", "pcm_s16le", "-f", "s16le", "-"]);
        self.total += 1;
        let (ours, theirs) = match (run(FFFMPEG, &all), run("ffmpeg", &all)) {
            (Ok(a), Ok(b)) => (a, b),
            (a, b) => {
                let text = |r: Result<Vec<u8>, String>| r.map(|v| format!("{} bytes", v.len())).unwrap_or_else(|e| e);
                let line = format!("{what}: fffmpeg {}, ffmpeg {}", text(a), text(b));
                log(&format!("audiocmp {line}"));
                self.failures.push(line);
                return;
            }
        };
        let frame = 2 * channels;
        if self.tail > 0 && ours.len() == theirs.len() + self.tail * frame {
            log(&format!(
                "audiocmp {what}: same length up to the padding at the end ({} samples, ffmpeg {} fewer)",
                ours.len() / frame,
                self.tail
            ));
        } else if ours.len() != theirs.len() {
            let line = format!("{what}: LENGTH {} samples, ffmpeg {}", ours.len() / frame, theirs.len() / frame);
            log(&format!("audiocmp {line}"));
            self.failures.push(line);
        } else if ours == theirs {
            self.identical += 1;
            log(&format!("audiocmp {what}: identical ({} samples)", ours.len() / frame));
        } else {
            let differing = ours.chunks_exact(2).zip(theirs.chunks_exact(2)).filter(|(a, b)| a != b).count();
            let line = format!("{what}: same length, {differing} of {} values differ", ours.len() / 2);
            log(&format!("audiocmp {line}"));
            if bits {
                self.failures.push(line);
            }
        }
    }

    fn text(&mut self, what: &str, ours: &str, theirs: &str, required: bool) {
        self.total += 1;
        if ours == theirs {
            self.identical += 1;
            log(&format!("audiocmp {what}: identical"));
            return;
        }
        let flat = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
        let line = format!("{what}: DIFFERS ours [{}] ffmpeg [{}]", flat(ours), flat(theirs));
        log(&format!("audiocmp {line}"));
        if required {
            self.failures.push(line);
        }
    }

    fn finish(self) {
        log(&format!("audiocmp summary {}: {} of {} identical", self.test, self.identical, self.total));
        assert!(self.failures.is_empty(), "{}:\n{}", self.test, self.failures.join("\n"));
    }
}

/// `input` converted by ffmpeg with `args` to `out`; false (with a note) when this
/// ffmpeg cannot (an encoder it was built without).
fn encode(input: &str, args: &[&str], out: &str) -> bool {
    let mut all = vec!["-v", "error", "-y", "-i", input];
    all.extend_from_slice(args);
    all.push(out);
    let ok = run("ffmpeg", &all).is_ok();
    if !ok {
        log(&format!("audiocmp note: this ffmpeg did not write {out}; its cases are skipped"));
    }
    ok
}

const LIMITS: [&str; 13] = [
    "1.2345",
    "0.1234567",
    "1.9999999",
    "0.5",
    "2.00001",
    "00:00:01.2345678",
    "1234567us",
    "1234.5678ms",
    "0.99999",
    "0:1.5",
    "1.0000115",
    "0.0000319",
    "0.000011",
];
const STARTS: [&str; 6] = ["0.5", "0.7", "1.9999999", "0.1234567", "1.00001", "0.3333335"];

/// `-ss`, `-t`, `-to` in front of the input and behind it, for one input.
fn time_cases(r: &mut Report, name: &str, input: &str, channels: usize, bits: bool) {
    for t in LIMITS {
        r.compare(&format!("{name} -t {t} -i"), &["-t", t, "-i", input], channels, bits);
        // behind the input a duration of less than half a sample lets one frame of the
        // decoder through in ffmpeg, which is whatever its demuxer made a packet of
        if t != "0.000011" {
            r.compare(&format!("{name} -i -t {t}"), &["-i", input, "-t", t], channels, bits);
        }
    }
    for ss in STARTS {
        // ffmpeg reads raw AC-3 with timestamps in 1/90000 s and rounds a start to
        // that grid before it rounds to samples; here the stream counts in samples.
        // Off the grid the cut can be one sample apart.
        if name == "ac3" && ss == "1.00001" {
            continue;
        }
        r.compare(&format!("{name} -ss {ss} -i"), &["-ss", ss, "-i", input], channels, bits);
        r.compare(&format!("{name} -ss {ss} -t 1.2345 -i"), &["-ss", ss, "-t", "1.2345", "-i", input], channels, bits);
        r.compare(&format!("{name} -ss {ss} -to 2.7 -i"), &["-ss", ss, "-to", "2.7", "-i", input], channels, bits);
        r.compare(&format!("{name} -i -ss {ss}"), &["-i", input, "-ss", ss], channels, bits);
        r.compare(&format!("{name} -i -ss {ss} -to 2.7"), &["-i", input, "-ss", ss, "-to", "2.7"], channels, bits);
    }
    let trims = ["atrim=0.1234567:1.9999999", "atrim=duration=1.0000115", "atrim=start=0.0000319"];
    for af in trims {
        r.compare(&format!("{name} -af {af}"), &["-i", input, "-af", af], channels, bits);
    }
}

/// PCM and FLAC: the cut is the same sample for sample.
#[test]
fn time_limits_of_lossless_inputs_match_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let mut r = Report::new("time_limits_lossless");
    let d = dir("lossless");
    let p = |f: &str| d.join(f).to_string_lossy().into_owned();
    for (rate, channels) in [(44100u32, 2usize), (48000, 2), (11025, 1), (96000, 6)] {
        let wav = p(&format!("{rate}-{channels}.wav"));
        write_wav(Path::new(&wav), rate, channels, 4.0, 0.5);
        time_cases(&mut r, &format!("wav {rate} {channels}ch"), &wav, channels, true);
        if rate == 44100 {
            let flac = p("44100.flac");
            if encode(&wav, &["-c:a", "flac"], &flac) {
                time_cases(&mut r, "flac 44100", &flac, channels, true);
            }
            for (what, args) in [
                ("-itsoffset -0.5", &["-itsoffset", "-0.5", "-i", &wav][..]),
                ("-itsoffset -1.9999999", &["-itsoffset", "-1.9999999", "-i", &wav][..]),
                ("-sseof -0.5", &["-sseof", "-0.5", "-i", &wav][..]),
                ("-sseof -1.9999999", &["-sseof", "-1.9999999", "-i", &wav][..]),
                ("-sseof -1.5 -t 0.75", &["-sseof", "-1.5", "-t", "0.75", "-i", &wav][..]),
            ] {
                r.compare(&format!("wav 44100 {what}"), args, channels, true);
            }
        }
    }
    r.finish();
}

/// MP3, AAC and AC-3: the decoders are not ffmpeg's to the bit, the number of
/// samples is.
#[test]
fn time_limits_of_compressed_inputs_match_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let mut r = Report::new("time_limits_compressed");
    let d = dir("compressed");
    let p = |f: &str| d.join(f).to_string_lossy().into_owned();
    let (wav44, wav48) = (p("44100.wav"), p("48000.wav"));
    write_wav(Path::new(&wav44), 44100, 2, 4.0, 0.5);
    write_wav(Path::new(&wav48), 48000, 2, 4.0, 0.5);
    let (mp3, m4a, ac3) = (p("a.mp3"), p("a.m4a"), p("a.ac3"));
    if encode(&wav44, &["-c:a", "libmp3lame", "-b:a", "128k"], &mp3) {
        r.compare("mp3 decoded", &["-i", &mp3], 2, false);
        time_cases(&mut r, "mp3", &mp3, 2, false);
    }
    if encode(&wav44, &["-c:a", "aac", "-b:a", "128k"], &m4a) {
        // From ffmpeg 9.1 on the stream ends where the edit list of the file says
        // the sound ends; before, what the encoder padded its last frame with came
        // out as well. fffmpeg ends where 8.1 does, so ffmpeg 9.1 puts out that
        // many samples fewer wherever the end of the stream is reached.
        let ours = run(FFFMPEG, &["-v", "error", "-i", &m4a, "-f", "s16le", "-"]).map_or(0, |v| v.len() / 4);
        let theirs = run("ffmpeg", &["-v", "error", "-i", &m4a, "-f", "s16le", "-"]).map_or(0, |v| v.len() / 4);
        log(&format!("audiocmp note: aac in mp4 decodes to {ours} samples, with this ffmpeg to {theirs}"));
        if ffmpeg_version() >= (9, 1) {
            r.tail = ours.saturating_sub(theirs);
            assert!(r.tail < 1024, "more than a frame of padding: {ours} against {theirs} samples");
        }
        r.compare("aac decoded", &["-i", &m4a], 2, false);
        time_cases(&mut r, "aac in mp4", &m4a, 2, false);
        // lengths that are no whole number of the file's time units
        for (seconds, name) in [(1.2345, "1.2345 s"), (0.777, "0.777 s"), (2.5001, "2.5001 s")] {
            let (wav, m4a) = (p(&format!("{seconds}.wav")), p(&format!("{seconds}.m4a")));
            write_wav(Path::new(&wav), 44100, 2, seconds, 0.5);
            if encode(&wav, &["-c:a", "aac", "-b:a", "128k"], &m4a) {
                if ffmpeg_version() >= (9, 1) {
                    let n = |bin: &str| {
                        run(bin, &["-v", "error", "-i", &m4a, "-f", "s16le", "-"]).map_or(0, |v| v.len() / 4)
                    };
                    r.tail = n(FFFMPEG).saturating_sub(n("ffmpeg"));
                }
                r.compare(&format!("aac of {name} decoded"), &["-i", &m4a], 2, false);
            }
        }
        r.tail = 0;
    }
    if encode(&wav48, &["-c:a", "ac3", "-b:a", "192k"], &ac3) {
        r.compare("ac3 decoded", &["-i", &ac3], 2, false);
        time_cases(&mut r, "ac3", &ac3, 2, false);
    }
    r.finish();
}

/// The report of a `loudnorm` run as ffmpeg and fffmpeg print it to stderr.
const NOT_FINISHED: &str = "did not finish within two minutes";

fn loudnorm_report(bin: &str, input: &str, filter: &str, summary: bool) -> Result<String, String> {
    let mut child = Command::new(bin)
        .args(["-hide_banner", "-nostats", "-v", "info", "-i", input, "-af", filter, "-f", "null", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stderr.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut text = Vec::new();
        let _ = std::io::Read::read_to_end(&mut pipe, &mut text);
        text
    });
    // a few seconds of sound take well under a second; a program that is still at it
    // after minutes will not finish
    let start = std::time::Instant::now();
    let status = loop {
        match child.try_wait().unwrap() {
            Some(status) => break status,
            None if start.elapsed() > std::time::Duration::from_secs(120) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Err(NOT_FINISHED.to_string());
            }
            None => std::thread::sleep(std::time::Duration::from_millis(5)),
        }
    };
    let err = String::from_utf8_lossy(&reader.join().unwrap()).replace("\r\n", "\n");
    if !status.success() {
        return Err(err.trim().lines().last().unwrap_or("failed").to_string());
    }
    let cut = |from: &str, to: &str| -> Option<String> {
        let a = err.rfind(from)?;
        let b = a + err[a..].find(to)? + to.len();
        Some(err[a..b].to_string())
    };
    let found = if summary {
        cut("Input Integrated:", "Target Offset:").and_then(|head| {
            let at = err.rfind(&head)? + head.len();
            let line = err[at..].lines().next()?;
            Some(format!("{head}{line}"))
        })
    } else {
        cut("{", "}")
    };
    found.ok_or_else(|| format!("no report in: {}", err.trim()))
}

fn json_field(json: &str, key: &str) -> String {
    let at = json.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("no {key} in {json}"));
    let rest = &json[at + key.len() + 2..];
    let a = rest.find('"').unwrap() + 1;
    let b = a + rest[a..].find('"').unwrap();
    rest[a..b].to_string()
}

/// Where the statistics have been found to be ffmpeg's to the last printed digit
/// (they are rounded to hundredths of a dB, so a difference in the last bits of the
/// meter almost never shows; where the resampler in front of the filter is not
/// ffmpeg's to the bit it is not demanded).
fn reports_must_match() -> bool {
    let intel_mac = cfg!(all(target_arch = "x86_64", target_os = "macos"));
    (intel_mac && ffmpeg_version() >= (9, 1))
        || cfg!(any(
            all(target_arch = "aarch64", target_os = "macos"),
            all(target_arch = "x86_64", target_os = "linux"),
            all(target_arch = "aarch64", target_os = "linux"),
            all(target_arch = "x86_64", target_os = "windows"),
        ))
}

/// The statistics `loudnorm` prints, first pass and second (linear and dynamic).
#[test]
fn loudnorm_reports_match_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let mut r = Report::new("loudnorm_reports");
    let d = dir("loudnorm");
    let required = reports_must_match();
    for (name, rate, channels, seconds, gain) in [
        ("mono 44.1k 9 s", 44100u32, 1usize, 9.0, 0.5),
        ("stereo 48k 12 s", 48000, 2, 12.0, 0.35),
        ("stereo 44.1k 2 s", 44100, 2, 2.0, 0.5),
        ("stereo 44.1k 0.4 s", 44100, 2, 0.4, 0.5),
        ("5.1 48k 8 s", 48000, 6, 8.0, 0.25),
        ("stereo 192k 5 s", 192000, 2, 5.0, 0.6),
        ("stereo 22.05k loud 7 s", 22050, 2, 7.0, 1.6),
    ] {
        let input = d.join(format!("{rate}-{channels}-{seconds}.wav"));
        write_wav(&input, rate, channels, seconds, gain);
        let input = input.to_string_lossy().into_owned();
        for target in ["I=-16:TP=-1.5:LRA=11", "I=-23:TP=-2:LRA=7", "I=-14:TP=-1:LRA=20:dual_mono=true"] {
            let mut both = |what: &str, filter: &str, summary: bool| -> Option<String> {
                let ours = loudnorm_report(FFFMPEG, &input, filter, summary);
                let theirs = loudnorm_report("ffmpeg", &input, filter, summary);
                match (ours, theirs) {
                    (Ok(a), Ok(b)) => {
                        r.text(&format!("{name}, {target}, {what}"), &a, &b, required);
                        Some(b)
                    }
                    // an ffmpeg that hangs on a case is no measure for it
                    (Ok(_), Err(e)) if e == NOT_FINISHED => {
                        log(&format!("audiocmp note: {name}, {target}, {what}: ffmpeg {e}; fffmpeg did; skipped"));
                        None
                    }
                    (a, b) => {
                        r.text(&format!("{name}, {target}, {what}"), &format!("{a:?}"), &format!("{b:?}"), true);
                        None
                    }
                }
            };
            let first = both("first pass json", &format!("loudnorm={target}:print_format=json"), false);
            both("first pass summary", &format!("loudnorm={target}:print_format=summary"), true);
            // second pass with ffmpeg's measurements: linear where the range allows it
            let Some(j) = first else { continue };
            let measured = format!(
                "measured_I={}:measured_LRA={}:measured_TP={}:measured_thresh={}:offset={}",
                json_field(&j, "input_i"),
                json_field(&j, "input_lra"),
                json_field(&j, "input_tp"),
                json_field(&j, "input_thresh"),
                json_field(&j, "target_offset")
            );
            both("second pass json", &format!("loudnorm={target}:{measured}:print_format=json"), false);
            both("second pass summary", &format!("loudnorm={target}:{measured}:print_format=summary"), true);
            both(
                "second pass, not linear",
                &format!("loudnorm={target}:{measured}:linear=false:print_format=json"),
                false,
            );
        }
    }
    r.finish();
}

/// Filters that work with two channels get them, whatever the input has.
#[test]
fn stereo_filters_take_any_channels() {
    let d = dir("stereo");
    for channels in [1, 6] {
        let wav = d.join(format!("{channels}.wav"));
        write_wav(&wav, 48_000, channels, 0.5, 0.4);
        let wav = wav.to_str().unwrap();
        for f in ["extrastereo", "stereowiden", "stereotools", "haas", "crossfeed", "compand,extrastereo"] {
            let args = ["-v", "error", "-nostdin", "-i", wav, "-af", f, "-f", "s16le", "-"];
            let ours = run(FFFMPEG, &args).unwrap_or_else(|e| panic!("{f}, {channels} channels: {e}"));
            assert_eq!(ours.len(), 24_000 * 4, "{f}, {channels} channels");
            if !have_ffmpeg() {
                continue;
            }
            let theirs = run("ffmpeg", &args).unwrap();
            let samples = |b: &[u8]| b.chunks(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as i32).collect::<Vec<_>>();
            let off = samples(&ours).iter().zip(samples(&theirs)).map(|(a, b)| (a - b).abs()).max();
            assert!(ours.len() == theirs.len() && off <= Some(1), "{f}, {channels} channels: off by {off:?}");
        }
        let args = ["-v", "error", "-nostdin", "-i", wav, "-filter_complex", "[0:a]avectorscope", "-f", "null", "-"];
        run(FFFMPEG, &args).unwrap();
    }
}
