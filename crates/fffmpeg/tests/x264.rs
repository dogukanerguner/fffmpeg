//! Parity of the `libx264` bridge with the system ffmpeg's libx264.
//!
//! Both programs get the same raw pictures and the same options. Because the bridge
//! hands the library the parameters ffmpeg does, the results must match exactly:
//!
//! * the coded video (parameter sets, the SEI with x264's settings string, every slice),
//! * the decoded pictures (an md5 over all of them, computed by ffmpeg),
//! * the packets as ffprobe sees them (count, pts, dts, key flags, sizes).
//!
//! Everything skips (passes, with a note) when the build has no libx264 bridge or the
//! system has no ffmpeg / ffprobe with libx264.
//!
//! x264's output depends on its thread count. Left alone it derives the count from the
//! number of cores and the picture height, in ffmpeg and here alike, so both sides agree
//! on one machine. With VBV rate control x264 is not deterministic across runs unless
//! it is single threaded, so those cases pin `-threads 1`.
use std::path::PathBuf;
use std::process::{Command, Output};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");

fn stdout_of(bin: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(bin).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).into_owned())
}

fn lists_libx264(bin: &str) -> bool {
    stdout_of(bin, &["-hide_banner", "-encoders"])
        .is_some_and(|t| t.lines().any(|l| l.split_whitespace().nth(1) == Some("libx264")))
}

/// The build has the bridge itself: without it `-encoders` still has a `libx264` row,
/// as a second name of another H.264 encoder, whose description it then carries.
fn has_bridge() -> bool {
    stdout_of(FFFMPEG, &["-hide_banner", "-encoders"]).is_some_and(|t| {
        t.lines().any(|l| {
            let mut w = l.split_whitespace();
            w.nth(1) == Some("libx264") && w.next() == Some("libx264")
        })
    })
}

/// The bridge is compiled in and the oracle is usable (prints a note otherwise).
fn ready() -> bool {
    if !has_bridge() {
        eprintln!("this build has no libx264 encoder (library not found at build time): skipping");
        return false;
    }
    if stdout_of("ffprobe", &["-version"]).is_none() || !lists_libx264("ffmpeg") {
        eprintln!("no system ffmpeg/ffprobe with libx264: skipping the comparison");
        return false;
    }
    true
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-x264-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn path(&self, f: &str) -> String {
        self.0.join(f).to_string_lossy().into_owned()
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(bin: &str, args: &[&str]) -> Output {
    let mut a = vec!["-hide_banner", "-v", "error"];
    a.extend_from_slice(args);
    Command::new(bin).args(&a).output().unwrap_or_else(|e| panic!("failed to run {bin}: {e}"))
}

fn ok(bin: &str, args: &[&str]) -> Output {
    let o = run(bin, args);
    assert!(o.status.success(), "{bin} {args:?} failed:\n{}", String::from_utf8_lossy(&o.stderr));
    o
}

/// A raw test clip: moving, detailed pictures from ffmpeg's `testsrc2`.
struct Clip {
    path: String,
    pix_fmt: &'static str,
    size: &'static str,
    rate: &'static str,
    frames: usize,
}

impl Clip {
    fn new(dir: &Dir, pix_fmt: &'static str, size: &'static str, rate: &'static str, frames: usize) -> Clip {
        let path = dir.path(&format!("{pix_fmt}-{size}-{}.yuv", rate.replace('/', "_")));
        // testsrc2 only makes even sizes: make the next even size and crop to the one wanted.
        let (w, h) = size.split_once('x').map(|(w, h)| (w.parse::<u32>().unwrap(), h.parse::<u32>().unwrap())).unwrap();
        let src = format!("testsrc2=s={}x{}:r={rate},format={pix_fmt},crop={w}:{h}:0:0", w + w % 2, h + h % 2);
        let n = frames.to_string();
        ok("ffmpeg", &["-y", "-f", "lavfi", "-i", &src, "-frames:v", &n, "-pix_fmt", pix_fmt, "-f", "rawvideo", &path]);
        let expected = fffmpeg_core::PixelFormat::parse(pix_fmt).unwrap().0.image_size(w as usize, h as usize) * frames;
        assert_eq!(std::fs::metadata(&path).unwrap().len(), expected as u64, "raw clip {pix_fmt} {size}");
        Clip { path, pix_fmt, size, rate, frames }
    }
    fn input(&self) -> Vec<&str> {
        vec!["-f", "rawvideo", "-pix_fmt", self.pix_fmt, "-s", self.size, "-r", self.rate, "-i", &self.path]
    }
}

/// What a finished file looks like to the oracle.
struct Seen {
    /// The video elementary stream (Annex B), parameter sets included.
    stream: Vec<u8>,
    /// x264's settings string from the SEI.
    settings: String,
    /// md5 over all decoded pictures.
    decoded: String,
    /// One line per packet: pts, dts (seconds), size, flags.
    packets: Vec<String>,
}

fn look(file: &str) -> Seen {
    let stream = ok("ffmpeg", &["-i", file, "-map", "0:v", "-c", "copy", "-f", "h264", "-"]).stdout;
    let marker = b"x264 - core";
    let settings = stream
        .windows(marker.len())
        .position(|w| w == marker)
        .map(|at| {
            let end = stream[at..].iter().position(|b| *b == 0).map_or(stream.len(), |n| at + n);
            String::from_utf8_lossy(&stream[at..end]).into_owned()
        })
        .unwrap_or_default();
    let decoded = String::from_utf8_lossy(&ok("ffmpeg", &["-i", file, "-map", "0:v", "-f", "md5", "-"]).stdout)
        .trim()
        .to_string();
    let probe = ok(
        "ffprobe",
        &["-select_streams", "v", "-show_entries", "packet=pts_time,dts_time,size,flags", "-of", "csv=p=0", file],
    );
    let packets = String::from_utf8_lossy(&probe.stdout).lines().map(str::to_string).collect();
    Seen { stream, settings, decoded, packets }
}

/// Encode `input` with both programs and require identical results.
fn same_as_ffmpeg(dir: &Dir, tag: &str, input: &[&str], frames: usize, ext: &str, opts: &[&str]) {
    let what = format!("[{tag}] .{ext} {}", opts.join(" "));
    let (reference, ours) = (dir.path(&format!("{tag}-ref.{ext}")), dir.path(&format!("{tag}-our.{ext}")));
    for (bin, out) in [("ffmpeg", &reference), (FFFMPEG, &ours)] {
        let mut args = vec!["-y"];
        args.extend_from_slice(input);
        args.extend_from_slice(&["-c:v", "libx264"]);
        args.extend_from_slice(opts);
        args.push(out);
        ok(bin, &args);
    }
    let (r, o) = (look(&reference), look(&ours));
    assert!(r.settings.contains("options:"), "{what}: no x264 settings SEI in ffmpeg's output");
    assert_eq!(o.settings, r.settings, "{what}: x264 settings differ (left: ours, right: ffmpeg)");
    assert_eq!(o.decoded, r.decoded, "{what}: decoded pictures differ");
    assert!(o.stream == r.stream, "{what}: coded streams differ ({} vs {} bytes)", o.stream.len(), r.stream.len());
    assert_eq!(o.packets.len(), frames, "{what}: packet count");
    if ext == "ts" {
        // MPEG-TS stamps in 1/90000 s. Where a frame period is not a whole number of
        // ticks (24000/1001 fps) the two muxers round the start offset differently, by
        // one tick at most; sizes and flags must still match exactly.
        for (a, b) in o.packets.iter().zip(&r.packets) {
            let (a, b): (Vec<&str>, Vec<&str>) = (a.split(',').collect(), b.split(',').collect());
            assert_eq!(a[2..], b[2..], "{what}: packet sizes / flags differ");
            for i in 0..2 {
                let (x, y) = (a[i].parse::<f64>().unwrap(), b[i].parse::<f64>().unwrap());
                assert!((x - y).abs() < 1.5 / 90000.0, "{what}: packet times differ: {a:?} vs {b:?}");
            }
        }
    } else {
        assert_eq!(o.packets, r.packets, "{what}: packet timestamps / sizes / flags differ");
    }
    if ext == "mp4" {
        // The file must play back cleanly: nothing for ffprobe to complain about.
        let probe = Command::new("ffprobe")
            .args(["-hide_banner", "-v", "warning", "-show_entries", "stream=codec_name,nb_frames", "-of", "csv=p=0"])
            .arg(&ours)
            .output()
            .unwrap();
        let (text, complaints) = (String::from_utf8_lossy(&probe.stdout), String::from_utf8_lossy(&probe.stderr));
        assert!(probe.status.success() && complaints.trim().is_empty(), "{what}: ffprobe complains:\n{complaints}");
        assert_eq!(text.trim(), format!("h264,{frames}"), "{what}: ffprobe's view of the MP4");
    }
}

fn check(dir: &Dir, clip: &Clip, tag: &str, ext: &str, opts: &[&str]) {
    same_as_ffmpeg(dir, tag, &clip.input(), clip.frames, ext, opts);
}

#[test]
fn presets_and_crf_in_every_container() {
    if !ready() {
        return;
    }
    let dir = Dir::new("presets");
    let clip = Clip::new(&dir, "yuv420p", "320x240", "25", 40);
    let mut n = 0;
    for preset in ["ultrafast", "veryfast", "medium", "slow"] {
        for crf in ["19", "23", "28"] {
            for ext in ["mp4", "mkv", "ts"] {
                n += 1;
                check(&dir, &clip, &format!("p{n}"), ext, &["-preset", preset, "-crf", crf]);
            }
        }
    }
    // ffmpeg's defaults: preset medium, CRF 23.
    for ext in ["mp4", "mkv", "ts"] {
        check(&dir, &clip, &format!("default-{ext}"), ext, &[]);
    }
}

#[test]
fn tunes_and_profiles() {
    if !ready() {
        return;
    }
    let dir = Dir::new("tunes");
    let clip = Clip::new(&dir, "yuv420p", "320x240", "25", 30);
    for (i, tune) in
        ["film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode", "zerolatency", "film,fastdecode"]
            .iter()
            .enumerate()
    {
        check(&dir, &clip, &format!("t{i}"), "mp4", &["-tune", tune, "-crf", "23"]);
    }
    for (i, profile) in ["baseline", "main", "high"].iter().enumerate() {
        check(&dir, &clip, &format!("pr{i}"), "mp4", &["-profile:v", profile, "-crf", "23"]);
        check(&dir, &clip, &format!("prt{i}"), "ts", &["-profile:v", profile, "-preset", "veryfast"]);
    }
    for (i, level) in ["1.3", "3.1", "4.1", "5.1"].iter().enumerate() {
        check(&dir, &clip, &format!("l{i}"), "mp4", &["-level", level, "-crf", "23"]);
    }
}

#[test]
fn pixel_formats() {
    if !ready() {
        return;
    }
    let dir = Dir::new("pixfmt");
    for (pix_fmt, profile) in [
        ("yuv420p", "high"),
        ("yuv422p", "high422"),
        ("yuv444p", "high444"),
        ("nv12", "high"),
        ("gray", "high"),
        ("yuv420p10le", "high10"),
        ("yuv422p10le", "high422"),
        ("yuv444p10le", "high444"),
    ] {
        let clip = Clip::new(&dir, pix_fmt, "320x240", "25", 24);
        // A library without 10-bit support is not an error of the bridge.
        if pix_fmt.ends_with("10le") {
            let mut probe = vec!["-y"];
            probe.extend(clip.input());
            let out = dir.path("probe.mp4");
            probe.extend(["-c:v", "libx264", "-frames:v", "1", out.as_str()]);
            if !run("ffmpeg", &probe).status.success() {
                eprintln!("the system libx264 does not encode {pix_fmt}: skipping it");
                continue;
            }
        }
        check(&dir, &clip, &format!("{pix_fmt}-a"), "mp4", &["-preset", "veryfast", "-crf", "23"]);
        check(&dir, &clip, &format!("{pix_fmt}-b"), "mkv", &["-profile:v", profile, "-crf", "19"]);
    }
    // 8-bit pictures into a 10-bit encode.
    let clip = Clip::new(&dir, "yuv420p", "320x240", "25", 24);
    let mut probe = vec!["-y"];
    probe.extend(clip.input());
    let out = dir.path("probe10.mp4");
    probe.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p10le", "-frames:v", "1", out.as_str()]);
    if run("ffmpeg", &probe).status.success() {
        check(&dir, &clip, "to10", "mp4", &["-pix_fmt", "yuv420p10le", "-crf", "19"]);
    }
}

#[test]
fn sizes_and_frame_rates() {
    if !ready() {
        return;
    }
    let dir = Dir::new("sizes");
    // Sizes that are not multiples of 16 exercise the cropping rectangle; odd sizes need 4:4:4.
    for (i, (pix_fmt, size)) in [
        ("yuv420p", "318x238"),
        ("yuv420p", "322x242"),
        ("yuv420p", "16x16"),
        ("yuv420p", "1280x720"),
        ("yuv444p", "317x239"),
        ("yuv422p", "318x239"),
    ]
    .iter()
    .enumerate()
    {
        let clip = Clip::new(&dir, pix_fmt, size, "30", 20);
        check(&dir, &clip, &format!("s{i}"), "mp4", &["-preset", "veryfast", "-crf", "23"]);
        check(&dir, &clip, &format!("st{i}"), "ts", &["-crf", "19"]);
    }
    for (i, rate) in ["24", "25", "30000/1001", "60", "24000/1001", "50", "15"].iter().enumerate() {
        let clip = Clip::new(&dir, "yuv420p", "640x360", rate, 36);
        for ext in ["mp4", "mkv", "ts"] {
            check(&dir, &clip, &format!("r{i}"), ext, &["-crf", "19"]);
        }
    }
    // A full HD picture: more threads, more slices of work per frame.
    let clip = Clip::new(&dir, "yuv420p", "1920x1080", "30", 10);
    check(&dir, &clip, "hd", "mp4", &["-preset", "veryfast", "-crf", "19"]);
}

#[test]
fn gop_and_library_options() {
    if !ready() {
        return;
    }
    let dir = Dir::new("options");
    let clip = Clip::new(&dir, "yuv420p", "320x240", "25", 48);
    let cases: &[&[&str]] = &[
        &["-crf", "19", "-g", "30"],
        &["-crf", "19", "-g", "1"],
        &["-crf", "19", "-bf", "0"],
        &["-crf", "19", "-bf", "5", "-refs", "6"],
        &["-crf", "19", "-refs", "1", "-g", "12", "-keyint_min", "4"],
        &["-crf", "19", "-x264-params", "keyint=24:min-keyint=24:scenecut=0:bframes=2"],
        &["-crf", "19", "-x264opts", "keyint=24:no-scenecut:ref=2"],
        &["-crf", "19", "-flags", "-cgop"],
        &["-qp", "20"],
        &["-qp", "0", "-preset", "ultrafast"],
        &["-b:v", "500k"],
        &["-crf", "19", "-sc_threshold", "0", "-qmin", "10", "-qmax", "40", "-qdiff", "3", "-qcomp", "0.7"],
        &["-crf", "19", "-me_range", "24", "-subq", "9", "-trellis", "2", "-me_method", "umh"],
        &["-crf", "19", "-aq-mode", "2", "-aq-strength", "0.8", "-psy-rd", "0.5:0.2", "-rc-lookahead", "20"],
        &["-crf", "19", "-weightp", "1", "-weightb", "0", "-b-pyramid", "strict", "-mixed-refs", "0", "-8x8dct", "0"],
        &["-crf", "19", "-fast-pskip", "0", "-mbtree", "0", "-deblock", "-1:-1", "-partitions", "all"],
        &["-crf", "19", "-direct-pred", "auto", "-coder", "cavlc", "-b_strategy", "2", "-aud", "1", "-slices", "2"],
        &["-crf", "23", "-force_key_frames", "0.4,1.2,1.24"],
        &["-crf", "23", "-force_key_frames", "expr:gte(t,n_forced*0.5)"],
        &["-crf", "23", "-force_key_frames", "expr:gte(n,prev_forced_n+7)", "-forced-idr", "1"],
        // x264 picks its thread count from the machine; explicit counts must agree too.
        &["-crf", "19", "-threads", "1"],
        &["-crf", "19", "-threads", "4"],
        // VBV: deterministic only when single threaded.
        &["-threads", "1", "-b:v", "500k", "-maxrate", "600k", "-bufsize", "1000k"],
        &["-threads", "1", "-crf", "20", "-maxrate", "400k", "-bufsize", "800k"],
        &["-threads", "1", "-b:v", "500k", "-maxrate", "600k", "-bufsize", "1000k", "-rc_init_occupancy", "500k"],
    ];
    for (i, opts) in cases.iter().enumerate() {
        check(&dir, &clip, &format!("o{i}"), "mp4", opts);
    }
    check(
        &dir,
        &clip,
        "cbr",
        "ts",
        &["-threads", "1", "-b:v", "400k", "-maxrate", "400k", "-bufsize", "400k", "-nal-hrd", "cbr"],
    );
    check(&dir, &clip, "mkv-bf0", "mkv", &["-crf", "23", "-bf", "0", "-g", "25"]);
    check(&dir, &clip, "ts-bf0", "ts", &["-crf", "23", "-bf", "0", "-g", "25"]);
}

/// Transcoding an H.264 file: the decoders must agree before the encoders can.
#[test]
fn transcode_from_mp4() {
    if !ready() {
        return;
    }
    let dir = Dir::new("transcode");
    let src = dir.path("src.mp4");
    ok(
        "ffmpeg",
        &[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30",
            "-frames:v",
            "45",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            &src,
        ],
    );
    for ext in ["mp4", "mkv", "ts"] {
        same_as_ffmpeg(&dir, "tr", &["-i", &src], 45, ext, &["-crf", "19"]);
        same_as_ffmpeg(&dir, "trf", &["-i", &src], 45, ext, &["-preset", "veryfast", "-crf", "23", "-g", "15"]);
    }
}

/// `-c:v h264` and an MP4 output without `-c:v` mean libx264, as with ffmpeg.
#[test]
fn libx264_is_the_default_h264_encoder() {
    if !ready() {
        return;
    }
    let dir = Dir::new("default");
    let clip = Clip::new(&dir, "yuv420p", "320x240", "25", 12);
    let reference = dir.path("ref.mp4");
    let mut args = vec!["-y"];
    args.extend(clip.input());
    args.extend(["-c:v", "libx264", reference.as_str()]);
    ok("ffmpeg", &args);
    let want = look(&reference);
    for (name, codec) in [("h264.mp4", Some("h264")), ("plain.mp4", None)] {
        let out = dir.path(name);
        let mut args = vec!["-y"];
        args.extend(clip.input());
        if let Some(c) = codec {
            args.extend(["-c:v", c]);
        }
        args.push(out.as_str());
        ok(FFFMPEG, &args);
        let got = look(&out);
        assert_eq!(got.settings, want.settings, "{name}");
        assert!(got.stream == want.stream, "{name}: coded stream differs from ffmpeg's libx264 output");
    }
}

#[test]
fn bad_options_are_reported() {
    if !lists_libx264(FFFMPEG) {
        eprintln!("this build has no libx264 encoder: skipping");
        return;
    }
    if stdout_of("ffmpeg", &["-version"]).is_none() {
        eprintln!("no system ffmpeg to make the input: skipping");
        return;
    }
    let dir = Dir::new("bad");
    let clip = Clip::new(&dir, "yuv420p", "64x64", "25", 2);
    let out = dir.path("out.mp4");
    for (opts, needle) in [
        (&["-preset", "warp9"][..], "preset"),
        (&["-profile:v", "ultra"][..], "profile"),
        (&["-x264opts", "no-such-thing=1"][..], "no-such-thing"),
        (&["-level", "banana"][..], "level"),
        (&["-crf", "abc"][..], "crf"),
    ] {
        let mut args = vec!["-y"];
        args.extend(clip.input());
        args.extend(["-c:v", "libx264"]);
        args.extend_from_slice(opts);
        args.push(out.as_str());
        let o = run(FFFMPEG, &args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{opts:?} should have been rejected");
        assert!(err.contains(needle), "{opts:?}: the error does not name the problem:\n{err}");
    }
}

/// `-pass 1` writes the statistics file ffmpeg names (`<prefix>-0.log`), `-pass 2` reads it:
/// the second pass is the stream ffmpeg makes from the same two commands.
#[test]
fn two_pass() {
    if !ready() {
        return;
    }
    let dir = Dir::new("twopass");
    let clip = Clip::new(&dir, "yuv420p", "320x240", "25", 40);
    let mut seen = Vec::new();
    for (bin, tag) in [(FFFMPEG, "ours"), ("ffmpeg", "theirs")] {
        let log = dir.path(&format!("{tag}-log"));
        let out = dir.path(&format!("{tag}.mp4"));
        let null = dir.path(&format!("{tag}-null.mp4"));
        for (pass, target) in [("1", &null), ("2", &out)] {
            let mut args = vec!["-y"];
            args.extend(clip.input());
            args.extend(["-c:v", "libx264", "-preset", "fast", "-b:v", "300k", "-threads", "1"]);
            args.extend(["-pass", pass, "-passlogfile", &log, target.as_str()]);
            ok(bin, &args);
        }
        assert!(std::fs::metadata(format!("{log}-0.log")).is_ok_and(|m| m.len() > 0), "{tag}: no statistics file");
        seen.push(look(&out));
    }
    assert!(seen[0].settings.contains("rc=2pass"), "{}", seen[0].settings);
    assert_eq!(seen[0].settings, seen[1].settings);
    assert_eq!(seen[0].packets, seen[1].packets);
    assert!(seen[0].stream == seen[1].stream, "the second pass differs from ffmpeg's");
}
