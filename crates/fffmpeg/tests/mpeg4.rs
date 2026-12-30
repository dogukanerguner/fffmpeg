//! MPEG-4 part 2 video that ffmpeg's encoder made, in the containers it is met in: our pictures and
//! their times must be ffmpeg's. Skipped (passing) without `ffmpeg`.
//!
//! ffmpeg decodes with one thread here: with several, its pictures of interlaced streams with B
//! pictures depend on their number. On x86-64 it is ffmpeg's portable code that is compared with
//! (`-cpuflags 0`): what it takes there by default is off by one in some dark samples, also from its
//! own `-flags +bitexact`.
#![cfg(all(feature = "mpeg12", feature = "mp4", feature = "matroska"))]
use std::path::PathBuf;
use std::process::Command;

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

fn run(bin: &str, args: &[&str]) -> String {
    let o = Command::new(bin).args(args).output().unwrap();
    assert!(o.status.success(), "{bin} {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).replace("\r\n", "\n")
}

/// Encode with `opts` into a file with this ending, and compare what both tools make of it.
fn compare(name: &str, ending: &str, opts: &[&str]) {
    if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("ffmpeg not found: skipped");
        return;
    }
    let file = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("mpeg4-{name}.{ending}"));
    let file = file.to_str().unwrap();
    let source = ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=354x290:r=25:d=1.2", "-c:v", "mpeg4"];
    run("ffmpeg", &[&source, opts, &[file]].concat());
    let decode = |bin: &str, first: &[&str], threads: &str| {
        let rest = ["-v", "error", "-threads", threads, "-i", file, "-fps_mode", "passthrough", "-f", "framemd5", "-"];
        let out = run(bin, &[first, &rest].concat());
        // (the lines before the pictures name the tool)
        out.lines().filter(|l| !l.starts_with('#')).collect::<Vec<_>>().join("\n")
    };
    let portable: &[&str] = if cfg!(target_arch = "x86_64") { &["-cpuflags", "0"] } else { &[] };
    let want = decode("ffmpeg", portable, "1");
    assert!(want.lines().count() > 25, "{name}: too few pictures");
    for threads in ["1", "4"] {
        assert_eq!(decode(FFFMPEG, &[], threads), want, "{name}, {threads} threads");
    }
    let entries =
        "stream=codec_name,profile,level,width,height,has_b_frames,pix_fmt,sample_aspect_ratio,quarter_sample";
    let probe = |bin: &str| run(bin, &["-v", "error", "-show_entries", entries, "-of", "default", file]);
    assert_eq!(probe(FFFPROBE), probe("ffprobe"), "{name}");
}

#[test]
fn simple_profile() {
    compare("simple", "avi", &["-q:v", "5", "-g", "12"]);
}

#[test]
fn b_pictures_and_four_vectors() {
    compare("b", "mp4", &["-q:v", "4", "-bf", "2", "-flags", "+mv4+aic"]);
    compare("b", "mkv", &["-b:v", "300k", "-bf", "3", "-flags", "+mv4"]);
    compare("b", "avi", &["-q:v", "8", "-bf", "1"]);
}

#[test]
fn quarter_samples_and_matrices() {
    compare("quarter", "mp4", &["-q:v", "3", "-bf", "2", "-flags", "+mv4+qpel", "-mpeg_quant", "1"]);
}

#[test]
fn interlaced() {
    compare("fields", "mkv", &["-q:v", "4", "-bf", "2", "-flags", "+ilme+ildct"]);
}

#[test]
fn xvid_by_its_tag() {
    compare("xvid", "avi", &["-q:v", "4", "-bf", "2", "-vtag", "XVID", "-flags", "+bitexact"]);
}

#[test]
fn video_packets() {
    compare("packets", "avi", &["-q:v", "6", "-ps", "400", "-bf", "2"]);
}
