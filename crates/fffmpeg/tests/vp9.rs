//! VP9 through the `fffmpeg` binary, as scripts ask for it (`-c:v libvpx-vp9`): files that ffmpeg reads without
//! a word and with the same pictures. Skipped (passing) without `ffmpeg`.
#![cfg(all(feature = "vp9", feature = "vp9enc", feature = "mp4", feature = "matroska"))]
use std::path::PathBuf;
use std::process::Command;

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");

/// A fresh directory with a picture source in it, or `None` when there is no ffmpeg to compare with.
fn setup(name: &str, format: &str) -> Option<PathBuf> {
    if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("ffmpeg not found: skipped");
        return None;
    }
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("vp9-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let alpha = "geq=lum='p(X,Y)':cb='p(X,Y)':cr='p(X,Y)':a='mod(X+Y+4*N,256)'";
    let filter = if format == "yuva420p" { format!("format=yuva420p,{alpha}") } else { format!("format={format}") };
    let source = "testsrc2=s=322x180:r=25:d=1.2";
    let tone = "sine=440:d=1.2";
    let args = ["-f", "lavfi", "-i", source, "-f", "lavfi", "-i", tone, "-vf", &filter, "-c:v", "ffv1", "in.mkv"];
    run("ffmpeg", &d, &args);
    Some(d)
}

/// Runs a tool in the directory; returns what it wrote to standard output and standard error.
fn run(bin: &str, dir: &PathBuf, args: &[&str]) -> (String, String) {
    let quiet = ["-v", "warning", "-y"];
    let o = Command::new(bin).current_dir(dir).args(quiet).args(args).output().unwrap();
    let (out, err) = (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned());
    assert!(o.status.success(), "{bin} {args:?}: {err}");
    (out, err)
}

/// The sum of the pictures of a file by each decoder that is there: all must agree, and not complain.
fn sums(dir: &PathBuf, file: &str, format: &str, decoder: &[&str]) {
    let args = [decoder, &["-i", file, "-map", "0:v", "-pix_fmt", format, "-f", "md5", "-"]].concat();
    let (theirs, ours) = (run("ffmpeg", dir, &args), run(FFFMPEG, dir, &args));
    assert_eq!(theirs.1, "", "{file}: ffmpeg complains");
    assert!(theirs.0.starts_with("MD5="));
    assert_eq!(theirs.0, ours.0, "{file}");
}

fn probe(dir: &PathBuf, file: &str) -> String {
    let entries = "stream=codec_name,profile,pix_fmt,width,height,nb_read_packets:stream_tags=alpha_mode";
    let args = ["-v", "error", "-count_packets", "-show_entries", entries, "-of", "csv=p=0", file];
    let o = Command::new("ffprobe").current_dir(dir).args(args).output().unwrap();
    String::from_utf8_lossy(&o.stdout).replace("\r\n", "\n")
}

const QUALITY: [&str; 12] =
    ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "2"];

fn encode(dir: &PathBuf, options: &[&str], to: &str) -> String {
    run(FFFMPEG, dir, &[&["-i", "in.mkv"], &QUALITY[..], options, &[to]].concat()).1
}

#[test]
fn webm_as_scripts_make_it() {
    let Some(d) = setup("webm", "yuv420p") else { return };
    encode(&d, &["-pix_fmt", "yuv420p", "-an"], "a.webm");
    assert_eq!(probe(&d, "a.webm"), "vp9,Profile 0,322,180,yuv420p,30\n");
    sums(&d, "a.webm", "yuv420p", &[]);
    sums(&d, "a.webm", "yuv420p", &["-c:v", "libvpx-vp9"]);
    for copy in ["b.mp4", "b.mkv"] {
        run(FFFMPEG, &d, &["-i", "a.webm", "-c", "copy", copy]);
        sums(&d, copy, "yuv420p", &[]);
    }
}

#[test]
fn transparent_webm() {
    let Some(d) = setup("alpha", "yuva420p") else { return };
    encode(&d, &["-pix_fmt", "yuva420p", "-an"], "a.webm");
    assert_eq!(probe(&d, "a.webm"), "vp9,Profile 0,322,180,yuv420p,30,1\n");
    // the decoder of libvpx sees the transparency, ffmpeg's own does not
    sums(&d, "a.webm", "yuva420p", &["-c:v", "libvpx-vp9"]);
    sums(&d, "a.webm", "yuv420p", &["-c:v", "libvpx-vp9"]);
    // (FFV1 keeps it in its own pictures: no mark in the file)
    for (bin, to) in [("ffmpeg", "theirs.mkv"), (FFFMPEG, "ours.mkv")] {
        run(bin, &d, &["-i", "in.mkv", "-an", "-c:v", "ffv1", to]);
    }
    assert_eq!(probe(&d, "ours.mkv"), probe(&d, "theirs.mkv"));
    let gray = ["-c:v", "libvpx-vp9", "-i", "a.webm", "-vf", "alphaextract", "-f", "rawvideo", "a.gray"];
    run(FFFMPEG, &d, &gray);
    let a = std::fs::read(d.join("a.gray")).unwrap();
    assert_eq!(a.len(), 322 * 180 * 30);
    let far = |i: usize| (a[i] as i32 - ((i % 322 + i / 322 % 180 + 4 * (i / 322 / 180)) % 256) as i32).abs() > 24;
    let wrong = (0..a.len()).filter(|i| far(*i)).count();
    assert!(wrong < a.len() / 50, "{wrong} of {}", a.len());
}

#[test]
fn ten_bits_passes_and_options() {
    let Some(d) = setup("options", "yuv420p10le") else { return };
    // (that it is not libvpx, and what does nothing)
    let said = encode(&d, &["-pix_fmt", "yuv420p10le", "-an", "-arnr-strength", "3"], "a.webm");
    assert!(said.contains("libfffvp9") && said.contains("arnr-strength"), "{said}");
    assert_eq!(probe(&d, "a.webm"), "vp9,Profile 2,322,180,yuv420p10le,30\n");
    sums(&d, "a.webm", "yuv420p10le", &[]);
    for (pass, to) in [("1", ["-f", "null", "-"]), ("2", ["-f", "webm", "two.webm"])] {
        let args = ["-i", "in.mkv", "-an", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "300k", "-pass", pass];
        run(FFFMPEG, &d, &[&args[..], &to].concat());
    }
    sums(&d, "two.webm", "yuv420p", &[]);
    let size = std::fs::metadata(d.join("two.webm")).unwrap().len();
    assert!((30_000..60_000).contains(&size), "{size} bytes for 1.2 seconds of 300 kb/s");
}

/// A tile that ends too early, in the last picture: ffmpeg refuses it, we show it, and both say so and end with
/// the same status under `-xerror`, with any number of threads.
#[test]
fn a_tile_that_ends_too_early() {
    let Some(d) = setup("short", "yuv420p") else { return };
    // (without hidden pictures: one frame a packet)
    encode(&d, &["-pix_fmt", "yuv420p", "-an", "-auto-alt-ref", "0"], "a.ivf");
    let mut data = std::fs::read(d.join("a.ivf")).unwrap();
    let size = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    let mut at = 32;
    while at + 12 + size(at) < data.len() {
        at += 12 + size(at);
    }
    // (where the last row of superblocks has begun, ffmpeg says nothing)
    let left = size(at) / 8;
    data.truncate(at + 12 + left);
    data[at..at + 4].copy_from_slice(&(left as u32).to_le_bytes());
    std::fs::write(d.join("short.ivf"), data).unwrap();
    let decode = |bin: &str, threads: &str, options: &[&str]| {
        let args = ["-threads", threads, "-i", "short.ivf", "-f", "framemd5", "-"];
        let o = Command::new(bin).current_dir(&d).args(["-v", "error"]).args(options).args(args).output().unwrap();
        let text = String::from_utf8_lossy(&o.stdout);
        let pictures: Vec<String> = text.lines().filter(|l| !l.starts_with('#')).map(String::from).collect();
        (o.status.code(), pictures, String::from_utf8_lossy(&o.stderr).into_owned())
    };
    const REFUSED: &str = "Error submitting packet to decoder: Invalid data found when processing input";
    let one = decode(FFFMPEG, "1", &[]).1;
    assert_eq!(one.len(), 30, "{one:?}");
    // (what older versions say has not been measured)
    let version = run("ffmpeg", &d, &["-version"]).0;
    let mut numbers = version.split(' ').nth(2).unwrap_or("").split('.').map(str::parse::<u32>);
    if matches!((numbers.next(), numbers.next()), (Some(Ok(a)), Some(Ok(b))) if (a, b) >= (8, 1)) {
        let theirs = decode("ffmpeg", "1", &[]);
        assert!(theirs.0 == Some(0) && theirs.1.len() == 29 && theirs.2.contains(REFUSED), "{theirs:?}");
        assert_eq!(decode("ffmpeg", "1", &["-xerror"]).0, Some(183));
        assert!(one[..29] == theirs.1, "{one:?}");
    }
    for threads in ["1", "2", "4", "10"] {
        let (code, pictures, said) = decode(FFFMPEG, threads, &[]);
        assert!(code == Some(0) && pictures == one, "{threads} threads: {code:?}");
        let count = |what: &str| said.matches(what).count();
        assert_eq!((count("vp9: a tile ends too early"), count(REFUSED)), (1, 1), "{threads} threads: {said}");
        let (code, _, said) = decode(FFFMPEG, threads, &["-xerror"]);
        assert!(code == Some(183) && said.contains("a tile ends too early"), "{threads} threads: {code:?} {said}");
    }
}

#[test]
fn exit_status_of_wrong_values() {
    // ERANGE where a number is out of its range, EINVAL for what is no value at all
    for (option, value, want) in [
        ("-crf", "70", 222),
        ("-cpu-used", "40", 222),
        ("-tile-columns", "9", 222),
        ("-aq-mode", "9", 222),
        ("-lag-in-frames", "26", 234),
        ("-deadline", "foo", 234),
        ("-g", "-5", 0),
    ] {
        let status = Command::new(FFFMPEG)
            .args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=d=0.1:s=160x96", "-c:v", "libvpx-vp9", option, value])
            .args(["-f", "webm", "-y", "/dev/null"])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(want), "{option} {value}");
    }
}
