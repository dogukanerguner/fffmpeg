//! AC-3 / E-AC-3 decoding through the `fffmpeg` / `fffprobe` binaries: raw streams and
//! the same streams in MPEG-TS, MP4 and Matroska. ffmpeg makes the inputs and is the
//! reference for stream parameters and sample counts; the sample-accurate comparison
//! with ffmpeg's decoder lives in `fffmpeg-ac3/tests/differential.rs`. Skipped (passing)
//! without `ffmpeg` or without the `ac3` feature.
#![cfg(feature = "ac3")]
use std::path::PathBuf;
use std::process::Command;

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("ac3-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(bin: &str, args: &[&str]) -> Vec<u8> {
    let o = Command::new(bin).args(args).output().unwrap();
    assert!(o.status.success(), "{bin} {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    o.stdout
}

fn probe(bin: &str, file: &str) -> Vec<String> {
    let out =
        run(bin, &["-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels", "-of", "csv=p=0", file]);
    // in MPEG-TS the stream is listed again as a stream of its program, as ffprobe does
    let text = String::from_utf8_lossy(&out).into_owned();
    text.split("\n\n").next().unwrap_or("").trim().split(',').map(str::to_string).collect()
}

fn check(codec: &str) {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not found: skipped");
        return;
    }
    let d = dir(codec);
    let p = |f: &str| d.join(f).to_string_lossy().into_owned();
    let raw = p(&format!("a.{codec}"));
    let src = "aevalsrc='0.4*sin(2*PI*(100+1500*t)*t)|0.3*sin(2*PI*1000*t)|0.2*sin(2*PI*3000*t)|0.3*sin(2*PI*60*t)|\
               0.3*sin(2*PI*700*t)|0.2*sin(2*PI*5000*t)':c=5.1:s=48000:d=2";
    run("ffmpeg", &["-v", "error", "-y", "-f", "lavfi", "-i", src, "-c:a", codec, "-b:a", "384k", &raw]);
    let ours = run(FFFMPEG, &["-v", "error", "-i", &raw, "-f", "f32le", "-"]);
    let theirs = run("ffmpeg", &["-v", "error", "-i", &raw, "-f", "f32le", "-"]);
    assert!(!ours.is_empty());
    assert_eq!(ours.len(), theirs.len(), "sample count");
    assert_eq!(probe(FFFPROBE, &raw), probe("ffprobe", &raw));
    assert_eq!(probe(FFFPROBE, &raw), [codec, "48000", "6"]);

    // close to ffmpeg's output: the two differ by their dither noise only
    let f =
        |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let (a, b) = (f(&ours), f(&theirs));
    let err: f64 = a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let pow: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    let snr = 10.0 * (pow / err.max(1e-30)).log10();
    assert!(snr > 25.0, "{codec}: SNR against ffmpeg {snr:.1} dB");

    // the same packets from every container: the same samples
    for ext in ["ts", "mp4", "mkv"] {
        let file = p(&format!("a.{ext}"));
        run("ffmpeg", &["-v", "error", "-y", "-i", &raw, "-c", "copy", &file]);
        let out = run(FFFMPEG, &["-v", "error", "-i", &file, "-f", "f32le", "-"]);
        assert!(out == ours, "{codec} in {ext} decodes differently from the raw stream");
        assert_eq!(probe(FFFPROBE, &file), [codec, "48000", "6"], "{ext}");
    }

    // downmix through the pipeline, sequential decoding, seeking
    // (ffmpeg downmixes in swresample with the mix levels of the stream, and only
    // normalises the matrix for integer output: both are matched)
    let layout = ["-v", "error", "-show_entries", "stream=channel_layout", "-of", "csv=p=0", &raw];
    assert_eq!(run(FFFPROBE, &layout), run("ffprobe", &layout));
    for (ac, channels) in [("2", 2), ("1", 1)] {
        for fmt in ["f32le", "s16le"] {
            let args = ["-v", "error", "-i", &raw, "-ac", ac, "-f", fmt, "-"];
            let (out, theirs) = (run(FFFMPEG, &args), run("ffmpeg", &args));
            assert_eq!(out.len(), theirs.len(), "-ac {ac} {fmt}");
            let (a, b): (Vec<f32>, Vec<f32>) = if fmt == "f32le" {
                assert_eq!(out.len(), ours.len() / 6 * channels);
                (f(&out), f(&theirs))
            } else {
                let g = |b: &[u8]| b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32).collect();
                (g(&out), g(&theirs))
            };
            let err: f64 = a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
            let pow: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
            let snr = 10.0 * (pow / err.max(1e-30)).log10();
            assert!(snr > 30.0, "{codec} -ac {ac} {fmt}: SNR against ffmpeg {snr:.1} dB");
        }
    }
    let seq = run(FFFMPEG, &["-v", "error", "-threads", "1", "-i", &raw, "-f", "f32le", "-"]);
    assert!(seq == ours, "sequential and chunk-parallel decoding differ");
    let cut = run(FFFMPEG, &["-v", "error", "-ss", "1", "-i", &raw, "-t", "0.5", "-f", "f32le", "-"]);
    let cut_ref = run("ffmpeg", &["-v", "error", "-ss", "1", "-i", &raw, "-t", "0.5", "-f", "f32le", "-"]);
    assert_eq!(cut.len(), cut_ref.len());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn ac3() {
    check("ac3");
}

#[test]
fn eac3() {
    check("eac3");
}

/// An AC-3 core with dependent E-AC-3 frames (7.1 the Blu-ray way), raw: the fixture
/// is 10 access units of a 5.1 AC-3 frame and a dependent frame with Ls Rs Lrs Rrs.
#[test]
fn hybrid_core_with_dependent_frames() {
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/../fffmpeg-ac3/tests/data/hybrid_71.eac3");
    let fields =
        ["-v", "error", "-show_entries", "stream=codec_name,channels,channel_layout", "-of", "csv=p=0", fixture];
    assert_eq!(String::from_utf8_lossy(&run(FFFPROBE, &fields)).trim(), "eac3,8,7.1");
    let ours = run(FFFMPEG, &["-v", "error", "-i", fixture, "-f", "f32le", "-"]);
    assert_eq!(ours.len(), 10 * 1536 * 8 * 4);
    let data = std::fs::read(fixture).unwrap();
    let d = dir("hybrid");
    // cut inside the last dependent frame, inside the last core frame, and started on
    // a dependent frame: always 8 channels, the cut frame is kept and concealed
    for (name, range, frames) in
        [("cut_dep", 0..data.len() - 100, 10), ("cut_core", 0..data.len() - 700, 10), ("dep_first", 768..data.len(), 9)]
    {
        let file = d.join(format!("{name}.eac3")).to_string_lossy().into_owned();
        std::fs::write(&file, &data[range]).unwrap();
        let out = run(FFFMPEG, &["-v", "error", "-i", &file, "-f", "f32le", "-"]);
        assert_eq!(out.len(), frames * 1536 * 8 * 4, "{name}");
        if have_ffmpeg() {
            let theirs = run("ffmpeg", &["-v", "fatal", "-i", &file, "-f", "f32le", "-"]);
            assert_eq!(out.len(), theirs.len(), "{name}: sample count against ffmpeg");
        }
    }
    if have_ffmpeg() {
        let theirs = run("ffmpeg", &["-v", "error", "-i", fixture, "-f", "f32le", "-"]);
        assert_eq!(ours.len(), theirs.len());
        assert_eq!(run(FFFPROBE, &fields), run("ffprobe", &fields));
    }
    let _ = std::fs::remove_dir_all(&d);
}
