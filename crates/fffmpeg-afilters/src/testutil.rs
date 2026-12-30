//! In-crate test harness: build filters through the registry, feed frames in arbitrary
//! chunkings, and compare against the system `ffmpeg` when it is installed.
use crate::util::{audio_frame, planes, Rng};
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Rational, Registry, VideoFrame};
use std::path::PathBuf;
use std::process::Command;

pub fn registry() -> Registry {
    let mut r = Registry::new();
    crate::register(&mut r);
    r
}

/// How the input is cut into frames.
#[derive(Clone, Copy, Debug)]
pub enum Chunk {
    Whole,
    Fixed(usize),
    /// Random frame lengths in `1..=4096` from this seed (occasionally empty frames).
    Random(u64),
}

/// Everything one output pad produced.
#[derive(Clone, Debug, Default)]
pub struct Run {
    /// Concatenated audio samples.
    pub planes: Vec<Vec<f32>>,
    pub rate: u32,
    /// `(pts, time_base, samples)` of every audio frame.
    pub frames: Vec<(Option<i64>, Rational, usize)>,
    pub video: Vec<VideoFrame>,
    /// The configured link.
    pub link: Option<LinkInfo>,
}

impl Run {
    pub fn samples(&self) -> usize {
        self.planes.first().map_or(0, |c| c.len())
    }
    /// pts of the first frame in seconds.
    pub fn start_secs(&self) -> Option<f64> {
        self.frames.first().and_then(|f| f.0.map(|p| p as f64 * f.1.as_f64()))
    }
    /// Assert that frame timestamps are gapless (each frame starts where the previous ended).
    pub fn assert_contiguous(&self) {
        let mut expect: Option<i64> = None;
        for (i, (pts, tb, n)) in self.frames.iter().enumerate() {
            let p = pts.unwrap_or_else(|| panic!("frame {i} has no pts"));
            let s = fffmpeg_core::rescale(p, *tb, Rational::new(1, self.rate as i64));
            if let Some(e) = expect {
                assert_eq!(s, e, "frame {i}: pts {s} but previous frame ended at {e}");
            }
            expect = Some(s + *n as i64);
        }
    }
    fn absorb(&mut self, f: Frame) {
        match f {
            Frame::Audio(a) => {
                self.rate = a.sample_rate;
                // filters put out planar f32; those that keep or choose a sample format
                // (converters, double precision filters) are compared in f32 all the same
                let mut a = a;
                if a.data.format() != fffmpeg_core::SampleFormat::F32 {
                    a.data = fffmpeg_core::AudioData::F32(a.data.to_f32());
                }
                let p = planes(&a);
                assert_eq!(a.data.format(), fffmpeg_core::SampleFormat::F32, "filters must output F32 or F64");
                if self.planes.is_empty() {
                    self.planes = vec![Vec::new(); p.len()];
                }
                assert_eq!(self.planes.len(), p.len(), "channel count changed mid-stream");
                let n = p.first().map_or(0, |c| c.len());
                for (d, s) in self.planes.iter_mut().zip(p) {
                    assert_eq!(s.len(), n, "ragged channels");
                    d.extend_from_slice(s);
                }
                self.frames.push((a.pts, a.time_base, n));
            }
            Frame::Video(v) => self.video.push(v),
        }
    }
}

fn split(input: &[Vec<f32>], chunk: Chunk) -> Vec<(usize, usize)> {
    let n = input.first().map_or(0, |c| c.len());
    let mut out = Vec::new();
    let mut pos = 0;
    let mut rng = Rng::new(match chunk {
        Chunk::Random(s) => s,
        _ => 1,
    });
    while pos < n {
        let len = match chunk {
            Chunk::Whole => n,
            Chunk::Fixed(k) => k.max(1),
            Chunk::Random(_) => match rng.range(0, 20) {
                0 => 0,
                1 => 1,
                2 => rng.range(1, 16),
                _ => rng.range(1, 4096),
            },
        }
        .min(n - pos);
        out.push((pos, len));
        pos += len;
    }
    out
}

/// One input stream for [`run_graph`].
pub struct In<'a> {
    pub rate: u32,
    pub planes: &'a [Vec<f32>],
    /// pts (in samples) of the first sample.
    pub start: i64,
}

/// Drive a filter with any number of inputs/outputs. Inputs are fed interleaved (one
/// chunk per input in turn), then `input_eof` per pad, then `flush`.
pub fn run_graph(name: &str, args: &str, inputs: &[In], chunk: Chunk) -> Result<Vec<Run>, Error> {
    let reg = registry();
    let mut f = reg.make_filter(name, args)?;
    run_filter_obj(&mut *f, inputs, chunk)
}

pub fn run_filter_obj(f: &mut dyn Filter, inputs: &[In], chunk: Chunk) -> Result<Vec<Run>, Error> {
    let links: Vec<LinkInfo> = inputs.iter().map(|i| LinkInfo::audio(i.rate, i.planes.len() as u16)).collect();
    assert_eq!(f.inputs().len(), inputs.len(), "input pad count");
    let outs = f.configure(&links)?;
    assert_eq!(outs.len(), f.outputs().len(), "configure() must describe every output pad");
    let mut runs: Vec<Run> =
        outs.iter().map(|l| Run { link: Some(l.clone()), rate: l.sample_rate, ..Run::default() }).collect();
    let mut out: FilterOutput = Vec::new();
    let collect = |out: &mut FilterOutput, runs: &mut Vec<Run>| {
        for (pad, fr) in out.drain(..) {
            assert!(pad < runs.len(), "frame on unknown output pad {pad}");
            match (&fr, f_media(&runs[pad])) {
                (Frame::Audio(_), MediaType::Audio) | (Frame::Video(_), MediaType::Video) => {}
                _ => panic!("frame type does not match the pad's media type"),
            }
            runs[pad].absorb(fr);
        }
    };
    if inputs.is_empty() {
        loop {
            match f.pull(&mut out) {
                Ok(()) => collect(&mut out, &mut runs),
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
            if runs.iter().map(|r| r.samples()).max().unwrap_or(0) > 50_000_000 {
                panic!("source does not terminate");
            }
        }
        collect(&mut out, &mut runs);
        f.flush(&mut out)?;
        collect(&mut out, &mut runs);
        return Ok(runs);
    }
    let plans: Vec<Vec<(usize, usize)>> = inputs
        .iter()
        .enumerate()
        .map(|(i, inp)| {
            let c = match chunk {
                Chunk::Random(s) => Chunk::Random(s.wrapping_add(i as u64 * 7919)),
                c => c,
            };
            split(inp.planes, c)
        })
        .collect();
    let mut idx = vec![0usize; inputs.len()];
    let mut eof = vec![false; inputs.len()];
    loop {
        let mut any = false;
        for (pad, inp) in inputs.iter().enumerate() {
            if eof[pad] {
                continue;
            }
            any = true;
            if idx[pad] < plans[pad].len() && !f.is_done() {
                let (pos, len) = plans[pad][idx[pad]];
                idx[pad] += 1;
                let ch: Vec<Vec<f32>> = inp.planes.iter().map(|c| c[pos..pos + len].to_vec()).collect();
                f.push(pad, audio_frame(ch, inp.rate, Some(inp.start + pos as i64)), &mut out)?;
            } else {
                eof[pad] = true;
                f.input_eof(pad, &mut out)?;
            }
            collect(&mut out, &mut runs);
        }
        if !any {
            break;
        }
    }
    f.flush(&mut out)?;
    collect(&mut out, &mut runs);
    Ok(runs)
}

fn f_media(r: &Run) -> MediaType {
    r.link.as_ref().map_or(MediaType::Audio, |l| l.media)
}

/// Run a one-input / one-output audio filter.
pub fn run(name: &str, args: &str, rate: u32, input: &[Vec<f32>], chunk: Chunk) -> Run {
    let mut r = run_graph(name, args, &[In { rate, planes: input, start: 0 }], chunk)
        .unwrap_or_else(|e| panic!("{name}={args}: {e}"));
    assert_eq!(r.len(), 1, "{name}: expected one output pad");
    r.remove(0)
}

/// Run a source filter to its end.
pub fn run_source(name: &str, args: &str) -> Run {
    let mut r = run_graph(name, args, &[], Chunk::Whole).unwrap_or_else(|e| panic!("{name}={args}: {e}"));
    r.remove(0)
}

/// Run with three different chunkings and assert the output is bit-identical; returns it.
pub fn run_chunk_invariant(name: &str, args: &str, rate: u32, input: &[Vec<f32>]) -> Run {
    let a = run(name, args, rate, input, Chunk::Whole);
    for c in [Chunk::Fixed(1024), Chunk::Random(11), Chunk::Random(12345), Chunk::Fixed(7)] {
        let b = run(name, args, rate, input, c);
        assert_eq!(a.samples(), b.samples(), "{name}={args}: length differs with {c:?}");
        for (ch, (x, y)) in a.planes.iter().zip(&b.planes).enumerate() {
            if let Some(i) = (0..x.len()).find(|&i| x[i].to_bits() != y[i].to_bits()) {
                panic!("{name}={args}: chunking {c:?} changed channel {ch} sample {i}: {} vs {}", x[i], y[i]);
            }
        }
        assert_eq!(a.start_secs(), b.start_secs(), "{name}: first pts depends on chunking");
        b.assert_contiguous();
    }
    a.assert_contiguous();
    a
}

// ---------------------------------------------------------------------------------------
// signals & metrics
// ---------------------------------------------------------------------------------------

pub fn sine(freq: f64, rate: u32, n: usize, amp: f64) -> Vec<f32> {
    (0..n).map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin()) as f32).collect()
}

/// White noise in `[-amp, amp)`.
pub fn noise(seed: u64, n: usize, amp: f64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| (r.bipolar() * amp) as f32).collect()
}

/// A deterministic "music-like" test signal: a few decaying tones plus a little noise.
pub fn program(seed: u64, rate: u32, n: usize) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let mut out = vec![0f32; n];
    let notes = [220.0, 277.18, 329.63, 440.0, 554.37, 659.25, 880.0];
    let mut pos = 0usize;
    while pos < n {
        let f = notes[r.range(0, notes.len() - 1)];
        let len = (rate as usize / 4).min(n - pos);
        let amp = 0.15 + 0.25 * r.unit();
        for i in 0..len {
            let t = i as f64 / rate as f64;
            let env = (-4.0 * t).exp() * (1.0 - (-400.0 * t).exp());
            let v = amp
                * env
                * ((2.0 * std::f64::consts::PI * f * t).sin() + 0.3 * (4.0 * std::f64::consts::PI * f * t).sin());
            out[pos + i] += v as f32;
        }
        pos += len;
    }
    for v in out.iter_mut() {
        *v += (r.bipolar() * 0.002) as f32;
    }
    out
}

/// Signal-to-noise ratio of `test` against `reference` in dB (over the common length).
pub fn snr_db(reference: &[f32], test: &[f32]) -> f64 {
    let n = reference.len().min(test.len());
    let mut s = 0.0f64;
    let mut e = 0.0f64;
    for i in 0..n {
        let r = reference[i] as f64;
        let d = r - test[i] as f64;
        s += r * r;
        e += d * d;
    }
    if e == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (s / e).log10()
}

/// Assert two multi-channel signals are bit-identical, reporting the first difference.
pub fn assert_same(ours: &[Vec<f32>], theirs: &[Vec<f32>], what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}: channel count");
    for (c, (a, b)) in ours.iter().zip(theirs).enumerate() {
        if let Some(i) = (0..a.len().min(b.len())).find(|&i| a[i] != b[i]) {
            panic!(
                "{what}: channel {c} differs at sample {i}: {} vs {} (lengths {} / {})",
                a[i],
                b[i],
                a.len(),
                b.len()
            );
        }
        assert_eq!(a.len(), b.len(), "{what}: channel {c} length");
    }
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max)
}

pub fn rms(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
}

pub fn peak(x: &[f32]) -> f64 {
    x.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64))
}

/// Amplitude of the `freq` component of `x` (least-squares single-bin DFT, Hann weighted).
pub fn tone_amplitude(x: &[f32], freq: f64, rate: f64) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let (mut re, mut im, mut wsum) = (0.0f64, 0.0f64, 0.0f64);
    let w0 = 2.0 * std::f64::consts::PI * freq / rate;
    for (i, v) in x.iter().enumerate() {
        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos();
        re += w * *v as f64 * (w0 * i as f64).cos();
        im += w * *v as f64 * (w0 * i as f64).sin();
        wsum += w;
    }
    2.0 * (re * re + im * im).sqrt() / wsum
}

// ---------------------------------------------------------------------------------------
// ffmpeg oracle
// ---------------------------------------------------------------------------------------

pub fn ffmpeg_path() -> Option<PathBuf> {
    // the one a shell would run, as the comparisons through the command line use it
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let on_path =
        std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(exe)).find(|p| p.is_file()));
    on_path.or_else(|| {
        ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]
            .iter()
            .map(|d| PathBuf::from(d).join(exe))
            .find(|p| p.is_file())
    })
}

fn temp_dir() -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let d = std::env::temp_dir().join(format!(
        "fffmpeg-afilters-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

/// Result of an ffmpeg oracle run.
pub struct Oracle {
    pub planes: Vec<Vec<f32>>,
    pub stderr: String,
}

/// Run `ffmpeg -af <af>` (or `-filter_complex` when `af` has labels and several inputs)
/// over raw f32 inputs. `out_channels` is the channel count the filter produces;
/// `extra` are additional output arguments (e.g. `["-ar", "48000"]`).
/// Returns `None` when ffmpeg is not installed.
pub fn ffmpeg_filter(af: &str, inputs: &[(u32, &[Vec<f32>])], out_channels: usize, extra: &[&str]) -> Option<Oracle> {
    let (bytes, stderr) = ffmpeg_raw(af, inputs, extra, "f32le")?;
    let flat: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Some(Oracle { planes: fffmpeg_core::sample::deinterleave(&flat, out_channels.max(1)), stderr })
}

/// [`ffmpeg_filter`] with the output taken as `f64` (for filters that work in double
/// precision): `(channels, stderr)`.
pub fn ffmpeg_filter_f64(
    af: &str,
    inputs: &[(u32, &[Vec<f32>])],
    out_channels: usize,
    extra: &[&str],
) -> Option<(Vec<Vec<f64>>, String)> {
    let (bytes, stderr) = ffmpeg_raw(af, inputs, extra, "f64le")?;
    let ch = out_channels.max(1);
    let mut planes = vec![Vec::with_capacity(bytes.len() / 8 / ch); ch];
    for (i, b) in bytes.chunks_exact(8).enumerate() {
        planes[i % ch].push(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]));
    }
    Some((planes, stderr))
}

/// `(major, minor)` of the installed ffmpeg; `None` without ffmpeg or for a build whose
/// version string is not a release number (e.g. a git snapshot).
pub fn ffmpeg_version() -> Option<(u32, u32)> {
    let out = Command::new(ffmpeg_path()?).arg("-version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let v = text.lines().next()?.strip_prefix("ffmpeg version ")?.trim_start_matches('n');
    let mut parts = v.split(|c: char| !c.is_ascii_digit());
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().and_then(|m| m.parse().ok()).unwrap_or(0);
    Some((major, minor))
}

/// True, with a note, when the installed ffmpeg is a release before 8, whose output for
/// `what` is not the one we follow.
pub fn differs_before_8(what: &str) -> bool {
    let Some((major, minor)) = ffmpeg_version().filter(|v| v.0 < 8) else { return false };
    eprintln!("skipping {what}: ffmpeg {major}.{minor} is installed, the output changed before ffmpeg 8");
    true
}

/// True where the resampler and the mixer have been verified to produce the bits of
/// the installed ffmpeg's libswresample: ffmpeg 8 and later on macOS / AArch64, Linux /
/// x86-64, Linux / AArch64 and Windows / x86-64, ffmpeg 9.1 and later on macOS / x86-64
/// (its arithmetic depends on the CPU's kernels and on the compiler that built it,
/// the filter on the C library; see `SumOrder`). Elsewhere the comparison tests fall
/// back to a bound on the difference.
pub fn swr_bit_exact() -> bool {
    let platform = cfg!(any(
        all(target_arch = "aarch64", target_os = "macos"),
        all(target_arch = "x86_64", target_os = "linux"),
        all(target_arch = "aarch64", target_os = "linux"),
        all(target_arch = "x86_64", target_os = "windows"),
    ));
    let intel_mac = cfg!(all(target_arch = "x86_64", target_os = "macos"));
    // a development snapshot has no release number: not claimed
    ffmpeg_version().is_some_and(|v| (platform && v.0 >= 8) || (intel_mac && v >= (9, 1)))
}

/// One line on stderr, past the output capture of the test harness, saying how a
/// comparison with ffmpeg came out: a CI log then shows what the ffmpeg of that
/// machine agrees with.
pub fn report(what: &str, identical: bool, psnr: f64) {
    use std::io::Write;
    let verdict = if identical { "bit-identical".to_string() } else { format!("PSNR {psnr:.1} dB") };
    let _ = writeln!(std::io::stderr().lock(), "swrcmp lib {what}: {verdict}");
}

/// Peak signal-to-noise ratio in dB of `a` against `b` for a full scale of 1.0; the
/// lengths must agree.
pub fn psnr_db(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    let e: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
    if e == 0.0 {
        return f64::INFINITY;
    }
    -10.0 * (e / a.len().max(1) as f64).log10()
}

/// The `-cpuflags` that hold ffmpeg to the kernels of our tier when `FFFMPEG_SIMD`
/// lowers it, `None` otherwise. The sums of swresample round differently with SSE, AVX
/// and FMA3, and ours follow the tier (`SumOrder::host`): a lowered tier is the ffmpeg of
/// such a processor and has to be compared with that one. SSE2 is the least that
/// x86-64 has, so the scalar tier follows it too.
///
/// Every flag has to be named: `sse2` alone takes SSE away, and with it swresample's
/// kernels for `f32`, which no processor with SSE2 is without.
fn ffmpeg_cpuflags() -> Option<&'static str> {
    use fffmpeg_core::cpu::{detected, tier, Tier};
    if !cfg!(target_arch = "x86_64") || tier() >= detected() {
        return None;
    }
    Some(match tier() {
        Tier::Scalar | Tier::Sse2 => "mmx+mmxext+sse+sse2",
        Tier::Ssse3 => "mmx+mmxext+sse+sse2+sse3+ssse3",
        Tier::Sse41 | Tier::Avx2 => "mmx+mmxext+sse+sse2+sse3+ssse3+sse4.1",
    })
}

/// The raw output bytes (sample format `fmt`, e.g. `f32le`) and stderr of an ffmpeg run.
fn ffmpeg_raw(af: &str, inputs: &[(u32, &[Vec<f32>])], extra: &[&str], fmt: &str) -> Option<(Vec<u8>, String)> {
    let ff = ffmpeg_path()?;
    let dir = temp_dir();
    let mut cmd = Command::new(ff);
    cmd.args(["-hide_banner", "-nostdin", "-y", "-v", "info", "-nostats"]);
    if let Some(flags) = ffmpeg_cpuflags() {
        cmd.args(["-cpuflags", flags]);
    }
    for (i, (rate, pl)) in inputs.iter().enumerate() {
        let path = dir.join(format!("in{i}.f32"));
        let inter = fffmpeg_core::sample::interleave(pl);
        let mut bytes = Vec::with_capacity(inter.len() * 4);
        for v in inter {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, bytes).expect("write input");
        cmd.args(["-f", "f32le", "-ar", &rate.to_string(), "-ac", &pl.len().to_string(), "-i"]);
        cmd.arg(&path);
    }
    if inputs.len() > 1 || af.contains('[') {
        cmd.args(["-filter_complex", af]);
    } else if inputs.is_empty() {
        cmd.args(["-f", "lavfi", "-i", af]);
    } else {
        cmd.args(["-af", af]);
    }
    let outp = dir.join(format!("out.{fmt}"));
    cmd.args(extra);
    cmd.args(["-c:a", &format!("pcm_{fmt}"), "-f", fmt]);
    cmd.arg(&outp);
    let res = cmd.output().expect("run ffmpeg");
    // (a C runtime in text mode ends lines with CR LF on Windows)
    let stderr = String::from_utf8_lossy(&res.stderr).replace("\r\n", "\n");
    if !res.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        panic!("ffmpeg failed for '{af}':\n{stderr}");
    }
    let bytes = std::fs::read(&outp).expect("read output");
    let _ = std::fs::remove_dir_all(&dir);
    Some((bytes, stderr))
}

/// One-input convenience: same rate and channel count out as in.
pub fn ffmpeg_af(af: &str, rate: u32, input: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
    ffmpeg_filter(af, &[(rate, input)], input.len(), &[]).map(|o| o.planes)
}

/// Compare our filter with ffmpeg's on the same input: asserts equal length (within
/// `len_slack` samples) and a maximum absolute sample error. Skips without ffmpeg.
pub fn assert_matches_ffmpeg(name: &str, args: &str, rate: u32, input: &[Vec<f32>], tol: f64, len_slack: usize) {
    let af = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
    let Some(theirs) = ffmpeg_af(&af, rate, input) else {
        eprintln!("ffmpeg not found: skipping comparison for {af}");
        return;
    };
    let ours = run(name, args, rate, input, Chunk::Random(3));
    let (a, b) = (ours.samples(), theirs[0].len());
    assert!(a.abs_diff(b) <= len_slack, "{af}: length {a} vs ffmpeg {b}");
    for (c, (x, y)) in ours.planes.iter().zip(&theirs).enumerate() {
        let n = x.len().min(y.len());
        let d = max_abs_diff(&x[..n], &y[..n]);
        assert!(d <= tol, "{af}: channel {c} differs from ffmpeg by {d} (tolerance {tol})");
    }
}
