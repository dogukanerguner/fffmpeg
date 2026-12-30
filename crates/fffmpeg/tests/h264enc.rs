//! End-to-end tests of the native H.264 encoder (`libfffh264`) through the CLI.
//!
//! The system `ffmpeg` / `ffprobe` are the oracle: every stream must decode there
//! without a single complaint, and to exactly the pictures our own decoder produces.
//! Quality is checked against PSNR floors that sit a few dB below what the encoder
//! reaches today, so that a real regression trips them while tuning does not.
//!
//! Everything skips (passes, with a note) when the build has no native encoder or the
//! system has no ffmpeg / ffprobe.
use std::path::PathBuf;
use std::process::{Command, Output};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const W: usize = 320;
const H: usize = 240;
const FRAMES: usize = 48;

fn stdout_of(bin: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(bin).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// The encoder is compiled in and the oracle is usable (prints a note otherwise).
fn ready() -> bool {
    let listed = stdout_of(FFFMPEG, &["-hide_banner", "-encoders"])
        .is_some_and(|t| t.lines().any(|l| l.split_whitespace().any(|w| w == "libfffh264")));
    if !listed {
        eprintln!("this build has no libfffh264 encoder: skipping");
        return false;
    }
    if stdout_of("ffmpeg", &["-version"]).is_none() || stdout_of("ffprobe", &["-version"]).is_none() {
        eprintln!("no system ffmpeg/ffprobe: skipping");
        return false;
    }
    true
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-h264enc-{}-{}", name, std::process::id()));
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
    Command::new(bin).args(args).output().unwrap_or_else(|e| panic!("failed to run {bin}: {e}"))
}

fn ok(bin: &str, args: &[&str]) -> Output {
    let o = run(bin, args);
    assert!(o.status.success(), "{bin} {args:?} failed:\n{}", String::from_utf8_lossy(&o.stderr));
    o
}

fn fff(args: &[&str]) -> Output {
    let mut a = vec!["-hide_banner", "-v", "error", "-y"];
    a.extend_from_slice(args);
    ok(FFFMPEG, &a)
}

fn ffmpeg(args: &[&str]) -> Output {
    let mut a = vec!["-hide_banner", "-v", "error", "-y", "-nostdin"];
    a.extend_from_slice(args);
    ok("ffmpeg", &a)
}

fn probe(file: &str, entries: &str) -> String {
    let o = ok("ffprobe", &["-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "csv=p=0", file]);
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

/// A moving test picture as Y4M plus the same pictures as raw I420.
fn source(d: &Dir, lavfi: &str) -> (String, Vec<u8>) {
    let y4m = d.path("src.y4m");
    let src = format!("{lavfi}=s={W}x{H}:r=24");
    ffmpeg(&["-f", "lavfi", "-i", &src, "-frames:v", &FRAMES.to_string(), "-pix_fmt", "yuv420p", &y4m]);
    let raw = d.path("src.yuv");
    ffmpeg(&["-i", &y4m, "-f", "rawvideo", &raw]);
    let bytes = std::fs::read(&raw).unwrap();
    assert_eq!(bytes.len(), W * H * 3 / 2 * FRAMES);
    (y4m, bytes)
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "decoded size differs from the source");
    let sse: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
    if sse == 0.0 {
        return 100.0;
    }
    10.0 * (255.0 * 255.0 * a.len() as f64 / sse).log10()
}

/// Decode `file` with ffmpeg and with our decoder: no complaints from ffmpeg, the
/// same pictures from both. Returns them.
fn decode_both(d: &Dir, file: &str) -> Vec<u8> {
    let o = run(
        "ffmpeg",
        &[
            "-hide_banner",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-i",
            file,
            // As stored: no pictures repeated to fill a guessed frame rate.
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            &d.path("ref.yuv"),
        ],
    );
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success() && err.trim().is_empty(), "ffmpeg complained about {file}:\n{err}");
    fff(&["-i", file, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", &d.path("own.yuv")]);
    let a = std::fs::read(d.path("ref.yuv")).unwrap();
    let b = std::fs::read(d.path("own.yuv")).unwrap();
    assert!(a == b, "{file}: ffmpeg and the native decoder disagree on the decoded pictures");
    a
}

/// Encode with the given options, check the stream, return (file size, PSNR).
fn encode(d: &Dir, y4m: &str, src: &[u8], out: &str, opts: &[&str]) -> (u64, f64) {
    let out = d.path(out);
    let mut a = vec!["-i", y4m, "-c:v", "libfffh264"];
    a.extend_from_slice(opts);
    a.push(&out);
    fff(&a);
    let dec = decode_both(d, &out);
    assert_eq!(dec.len(), src.len(), "{opts:?}: wrong number of decoded pictures");
    (std::fs::metadata(&out).unwrap().len(), psnr(&dec, src))
}

#[test]
fn every_preset_decodes_identically_everywhere() {
    if !ready() {
        return;
    }
    let d = Dir::new("presets");
    let (y4m, src) = source(&d, "testsrc2");
    let mut sizes = Vec::new();
    for preset in ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"] {
        let (size, db) = encode(&d, &y4m, &src, "o.mp4", &["-preset", preset, "-crf", "26"]);
        eprintln!("preset {preset}: {size} bytes, {db:.2} dB");
        assert!(db > 33.0, "preset {preset}: PSNR {db:.2} dB is below the floor");
        assert!(size < 400_000, "preset {preset}: {size} bytes is far too much for CRF 26");
        sizes.push(size);
    }
    // The slowest preset must not need more bits than the fastest one at this quality.
    assert!(sizes[8] < sizes[0], "veryslow ({}) should be smaller than ultrafast ({})", sizes[8], sizes[0]);
}

#[test]
fn profiles_and_entropy_coders() {
    if !ready() {
        return;
    }
    let d = Dir::new("profiles");
    let (y4m, src) = source(&d, "testsrc2");
    for (profile, name, b_frames) in
        [("baseline", "Constrained Baseline", false), ("main", "Main", true), ("high", "High", true)]
    {
        let (_, db) = encode(&d, &y4m, &src, "o.mp4", &["-profile:v", profile, "-preset", "medium", "-crf", "24"]);
        assert!(db > 34.0, "profile {profile}: PSNR {db:.2} dB is below the floor");
        assert_eq!(probe(&d.path("o.mp4"), "stream=profile,pix_fmt"), format!("{name},yuv420p"), "profile {profile}");
        // The reorder depth ffprobe reports for the same stream differs between its
        // versions (1 or 2): only whether there is one is checked.
        let depth = probe(&d.path("o.mp4"), "stream=has_b_frames");
        assert_eq!(depth != "0", b_frames, "profile {profile}: has_b_frames {depth}");
    }
    // CAVLC with the High profile tools, and no B pictures.
    let (_, db) = encode(&d, &y4m, &src, "o.mp4", &["-coder", "cavlc", "-bf", "0", "-crf", "24"]);
    assert!(db > 34.0);
    assert_eq!(probe(&d.path("o.mp4"), "stream=has_b_frames"), "0");
    // An explicit level ends up in the stream.
    encode(&d, &y4m, &src, "o.mp4", &["-level", "4.1", "-crf", "30"]);
    assert_eq!(probe(&d.path("o.mp4"), "stream=level"), "41");
}

#[test]
fn rate_control_modes() {
    if !ready() {
        return;
    }
    let d = Dir::new("rc");
    let (y4m, src) = source(&d, "testsrc2");
    // Constant QP: a lower QP costs more bits and gives more quality.
    let (s20, q20) = encode(&d, &y4m, &src, "o.mp4", &["-qp", "20"]);
    let (s36, q36) = encode(&d, &y4m, &src, "o.mp4", &["-qp", "36"]);
    assert!(s20 > 2 * s36 && q20 > q36 + 4.0, "qp 20: {s20} B {q20:.2} dB, qp 36: {s36} B {q36:.2} dB");
    // Constant rate factor likewise.
    let (s18, c18) = encode(&d, &y4m, &src, "o.mp4", &["-crf", "18"]);
    let (s32, c32) = encode(&d, &y4m, &src, "o.mp4", &["-crf", "32"]);
    assert!(s18 > 2 * s32 && c18 > c32 + 4.0, "crf 18: {s18} B {c18:.2} dB, crf 32: {s32} B {c32:.2} dB");
    // Average bitrate: the stream lands near the target.
    let secs = FRAMES as f64 / 24.0;
    for kbps in [200.0, 600.0] {
        let rate = format!("{kbps}k");
        let (size, db) = encode(&d, &y4m, &src, "o.h264", &["-b:v", &rate]);
        let got = size as f64 * 8.0 / 1000.0 / secs;
        eprintln!("abr {kbps} kb/s: got {got:.0} kb/s, {db:.2} dB");
        assert!(got > kbps * 0.6 && got < kbps * 1.4, "asked for {kbps} kb/s, got {got:.0} kb/s");
        assert!(db > 30.0);
    }
    // VBV: no window of one buffer may exceed what the buffer plus the rate allow.
    let (size, db) = encode(&d, &y4m, &src, "o.h264", &["-b:v", "300k", "-maxrate", "300k", "-bufsize", "150k"]);
    let got = size as f64 * 8.0 / 1000.0 / secs;
    eprintln!("vbv 300 kb/s: got {got:.0} kb/s, {db:.2} dB");
    assert!(got < 300.0 * 1.25, "VBV at 300 kb/s produced {got:.0} kb/s");
    let sizes: Vec<f64> =
        probe(&d.path("o.h264"), "packet=size").lines().map(|l| l.trim().parse::<f64>().unwrap() * 8.0).collect();
    assert_eq!(sizes.len(), FRAMES);
    let mut fill = 150_000.0 * 0.9;
    for (i, s) in sizes.iter().enumerate() {
        fill -= s;
        assert!(fill > -30_000.0, "VBV underflow of {:.0} bits at picture {i}", -fill);
        fill = (fill + 300_000.0 / 24.0).min(150_000.0);
    }
}

#[test]
fn gop_structure_and_latency() {
    if !ready() {
        return;
    }
    let d = Dir::new("gop");
    let (y4m, src) = source(&d, "testsrc2");
    // A fixed GOP: key pictures exactly every 12 pictures.
    encode(&d, &y4m, &src, "o.mp4", &["-g", "12", "-sc_threshold", "0", "-crf", "28"]);
    let types = probe(&d.path("o.mp4"), "frame=key_frame");
    let keys: Vec<usize> = types.lines().enumerate().filter(|(_, l)| l.trim() == "1").map(|(i, _)| i).collect();
    assert_eq!(keys, vec![0, 12, 24, 36], "key pictures with -g 12");
    // B pictures appear by default and timestamps stay monotonic in both orders.
    let types = probe(&d.path("o.mp4"), "frame=pict_type");
    assert!(types.contains('B'), "no B pictures in the default configuration");
    // Zero latency: no B pictures, no reordering, one packet out per picture in.
    encode(&d, &y4m, &src, "z.mp4", &["-tune", "zerolatency", "-crf", "28"]);
    assert!(!probe(&d.path("z.mp4"), "frame=pict_type").contains('B'));
    assert_eq!(probe(&d.path("z.mp4"), "stream=has_b_frames"), "0");
    for line in probe(&d.path("z.mp4"), "packet=pts,dts").lines() {
        let mut it = line.split(',');
        assert_eq!(it.next(), it.next(), "zerolatency: pts != dts in '{line}'");
    }
    // A scene cut becomes a key picture: two different sources back to back.
    let cut = d.path("cut.y4m");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=s={W}x{H}:r=24:d=1"),
        "-f",
        "lavfi",
        "-i",
        &format!("mandelbrot=s={W}x{H}:r=24"),
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1",
        "-frames:v",
        "48",
        "-pix_fmt",
        "yuv420p",
        &cut,
    ]);
    fff(&["-i", &cut, "-c:v", "libfffh264", "-crf", "28", &d.path("cut.mp4")]);
    let types = probe(&d.path("cut.mp4"), "frame=pict_type");
    let t: Vec<&str> = types.lines().map(|l| l.trim()).collect();
    assert_eq!(t.len(), 48);
    assert_eq!(t[24], "I", "the first picture of the new scene should be intra coded: {t:?}");
}

#[test]
fn threads_do_not_change_the_output() {
    if !ready() {
        return;
    }
    let d = Dir::new("threads");
    let (y4m, _) = source(&d, "testsrc2");
    let mut outputs = Vec::new();
    for threads in ["1", "2", "5"] {
        let out = d.path(&format!("t{threads}.h264"));
        fff(&["-i", &y4m, "-c:v", "libfffh264", "-preset", "fast", "-crf", "27", "-threads", threads, &out]);
        outputs.push(std::fs::read(&out).unwrap());
    }
    assert!(outputs[0] == outputs[1] && outputs[0] == outputs[2], "the stream depends on the thread count");
}

#[test]
fn stream_signalling() {
    if !ready() {
        return;
    }
    let d = Dir::new("vui");
    let y4m = d.path("src.y4m");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=352x288:r=30000/1001", "-frames:v", "20", "-pix_fmt", "yuv420p", &y4m]);
    // Annex B: the frame rate, the sample aspect ratio and the colour description
    // come from the VUI alone.
    let out = d.path("o.h264");
    fff(&[
        "-i",
        &y4m,
        "-c:v",
        "libfffh264",
        "-crf",
        "30",
        "-vf",
        "setsar=12/11",
        // (`-color_primaries` / `-color_trc` lose against what the pictures say, as in ffmpeg)
        "-x264-params",
        "colorprim=bt709:transfer=bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        &out,
    ]);
    let p =
        probe(&out, "stream=width,height,sample_aspect_ratio,color_range,color_space,color_transfer,color_primaries");
    assert_eq!(p, "352,288,12:11,tv,bt709,bt709,bt709");
    // Odd-sized pictures are cropped by the SPS, not padded visibly.
    let odd = d.path("odd.y4m");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=322x242:r=25", "-frames:v", "10", "-pix_fmt", "yuv420p", &odd]);
    fff(&["-i", &odd, "-c:v", "libfffh264", "-crf", "30", &d.path("odd.mp4")]);
    assert_eq!(probe(&d.path("odd.mp4"), "stream=width,height"), "322,242");
    let dec = decode_both(&d, &d.path("odd.mp4"));
    assert_eq!(dec.len(), 322 * 242 * 3 / 2 * 10);
    // MP4 carries the parameter sets out of band (avcC); MPEG-TS and Matroska work too.
    for ext in ["mp4", "mkv", "ts", "mov"] {
        let out = d.path(&format!("c.{ext}"));
        fff(&["-i", &y4m, "-c:v", "libfffh264", "-crf", "30", &out]);
        let dec = decode_both(&d, &out);
        assert_eq!(dec.len(), 352 * 288 * 3 / 2 * 20, "container {ext}");
    }
}

#[test]
fn natural_like_content_keeps_its_quality() {
    if !ready() {
        return;
    }
    let d = Dir::new("noise");
    // A zooming fractal: plenty of detail and motion everywhere.
    let (y4m, src) = source(&d, "mandelbrot");
    let (size, db) = encode(&d, &y4m, &src, "o.mp4", &["-preset", "veryfast", "-crf", "23"]);
    eprintln!("mandelbrot crf 23: {size} bytes, {db:.2} dB");
    assert!(db > 34.0, "PSNR {db:.2} dB is below the floor");
    let (size_slow, db_slow) = encode(&d, &y4m, &src, "o.mp4", &["-preset", "slow", "-crf", "23"]);
    eprintln!("mandelbrot crf 23 slow: {size_slow} bytes, {db_slow:.2} dB");
    assert!(db_slow > 34.0);
}

/// Every container the encoder is likely to go to: size, sample aspect ratio, colour
/// description, frame rate, number of pictures and timestamps as ffprobe sees them,
/// with and without B pictures, for very short and longer sequences.
#[test]
fn containers_carry_timing_and_signalling() {
    if !ready() {
        return;
    }
    let d = Dir::new("containers");
    let y4m = d.path("src.y4m");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=322x242:r=30000/1001", "-frames:v", "31", "-pix_fmt", "yuv420p", &y4m]);
    for ext in ["mp4", "mov", "mkv", "ts", "h264"] {
        for bf in ["0", "3"] {
            for frames in ["1", "2", "31"] {
                let what = format!("{ext}, {frames} pictures, -bf {bf}");
                let out = d.path(&format!("o.{ext}"));
                #[rustfmt::skip]
                fff(&[
                    "-i", &y4m, "-frames:v", frames, "-c:v", "libfffh264", "-bf", bf, "-crf", "30", "-vf", "setsar=4/3",
                    "-x264-params", "colorprim=bt709:transfer=bt709", "-colorspace", "bt709", "-color_range", "tv", &out,
                ]);
                let n: usize = frames.parse().unwrap();
                assert_eq!(decode_both(&d, &out).len(), 322 * 242 * 3 / 2 * n, "{what}");
                let sig =
                    "stream=width,height,sample_aspect_ratio,color_range,color_space,color_transfer,color_primaries";
                // (MPEG-TS lists the stream a second time under its program.)
                let sig = probe(&out, sig);
                let line = sig.lines().next().unwrap_or_default();
                // (Matroska has fields of its own, which say "unspecified" here, as ffmpeg's files
                // do; which of the two an ffprobe shows depends on its version.)
                let mkv = ext == "mkv" && line == "322,242,4:3,tv,bt709,unknown,unknown";
                assert!(mkv || line == "322,242,4:3,tv,bt709,bt709,bt709", "{what}: {line}");
                if ext == "h264" {
                    continue; // no timestamps
                }
                if n > 2 {
                    let rate = probe(&out, "stream=avg_frame_rate");
                    let (a, b) = rate.lines().next().unwrap().split_once('/').unwrap();
                    let fps = a.parse::<f64>().unwrap() / b.parse::<f64>().unwrap();
                    assert!((fps - 30000.0 / 1001.0).abs() < 0.05, "{what}: {rate}");
                }
                // Decode order: dts increases, never behind pts.
                let times = |entries: &str| -> Vec<Vec<f64>> {
                    let t = probe(&out, entries);
                    let row = |l: &str| l.split(',').filter_map(|v| v.trim().parse().ok()).collect::<Vec<f64>>();
                    t.lines().map(row).filter(|r| !r.is_empty()).collect()
                };
                let packets = times("packet=pts_time,dts_time");
                assert_eq!(packets.len(), n, "{what}");
                if ext != "mkv" {
                    assert!(packets.iter().all(|p| p[1] <= p[0] + 1e-6), "{what}: dts > pts: {packets:?}");
                    assert!(packets.windows(2).all(|w| w[1][1] > w[0][1]), "{what}: dts: {packets:?}");
                }
                // Presentation order: evenly spaced, starting at zero except in MPEG-TS.
                let mut pts: Vec<f64> = packets.iter().map(|p| p[0]).collect();
                pts.sort_by(f64::total_cmp);
                assert!(ext == "ts" || pts[0].abs() < 1e-6, "{what}: starts at {}", pts[0]);
                for (i, t) in pts.iter().enumerate() {
                    assert!((t - pts[0] - i as f64 * 1001.0 / 30000.0).abs() < 0.0021, "{what}: picture {i} at {t}");
                }
            }
        }
    }
}

/// Pictures further apart than the nominal frame rate says: with B pictures the decoding
/// times start as far ahead as the pictures really are apart.
#[test]
fn variable_frame_rate_times() {
    if !ready() {
        return;
    }
    let d = Dir::new("vfr");
    let out = d.path("o.mp4");
    let y4m = d.path("src.y4m");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=128x96:r=25", "-frames:v", "50", "-pix_fmt", "yuv420p", &y4m]);
    let common = ["-i", &y4m, "-vf", "setpts=2*PTS", "-fps_mode", "vfr", "-c:v", "libfffh264"];
    for bf in ["0", "3"] {
        fff(&[&common[..], &["-bf", bf, &out]].concat());
        assert_eq!(probe(&out, "stream=r_frame_rate,nb_frames"), "25/2,50", "-bf {bf}");
        assert_eq!(decode_both(&d, &out).len(), 128 * 96 * 3 / 2 * 50);
    }
}

#[test]
fn picture_sizes() {
    if !ready() {
        return;
    }
    let d = Dir::new("sizes");
    for (w, h) in [(2, 2), (2, 34), (16, 16), (66, 50), (854, 480), (1920, 1080), (1920, 1088)] {
        let y4m = d.path("src.y4m");
        // The source filter wants a minimum size: crop it.
        let src = format!("testsrc2=s={}x{}:r=25,crop={w}:{h}", w.max(64), h.max(64));
        ffmpeg(&["-f", "lavfi", "-i", &src, "-frames:v", "4", "-pix_fmt", "yuv420p", &y4m]);
        for preset in ["ultrafast", "medium"] {
            let out = d.path("o.mp4");
            fff(&["-i", &y4m, "-c:v", "libfffh264", "-preset", preset, &out]);
            assert_eq!(probe(&out, "stream=width,height"), format!("{w},{h}"));
            assert_eq!(decode_both(&d, &out).len(), w * h * 3 / 2 * 4, "{w}x{h} {preset}");
        }
    }
}

/// Options libx264 users know: they work, or they say why not.
#[test]
fn option_errors_and_forced_key_pictures() {
    if !ready() {
        return;
    }
    let d = Dir::new("options");
    let (y4m, _) = source(&d, "testsrc2");
    let out = d.path("o.mp4");
    let fails = |opts: &[&str], says: &str| {
        let mut a = vec!["-hide_banner", "-y", "-i", &y4m, "-c:v", "libfffh264"];
        a.extend_from_slice(opts);
        a.push(&out);
        let o = run(FFFMPEG, &a);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{opts:?} must fail");
        assert!(err.contains(says), "{opts:?} should mention '{says}':\n{err}");
    };
    fails(&["-preset", "warp"], "ultrafast");
    fails(&["-tune", "speed"], "zerolatency");
    fails(&["-profile:v", "cavlc444"], "baseline");
    fails(&["-level", "9.9"], "level");
    fails(&["-crf", "abc"], "crf");
    fails(&["-x264-params", "nonsense=1"], "nonsense");
    fails(&["-no_such_option", "1"], "no_such_option");
    fff(&["-i", &y4m, "-c:v", "libfffh264", "-force_key_frames", "0.5,1.25", "-x264-params", "keyint=100", &out]);
    let keys = probe(&out, "frame=key_frame");
    let keys: Vec<usize> = keys.lines().enumerate().filter(|(_, l)| l.starts_with('1')).map(|(i, _)| i).collect();
    assert_eq!(keys, [0, 12, 30]);
}

/// The packet table of a variable frame rate encode is ffmpeg's with libx264: the same
/// presentation times and durations, the same decode times, the same stream rates.
#[test]
fn variable_frame_rate_packets_match_libx264() {
    if !ready() || !stdout_of("ffmpeg", &["-hide_banner", "-encoders"]).unwrap().contains(" libx264 ") {
        eprintln!("needs an ffmpeg with libx264: skipping");
        return;
    }
    let d = Dir::new("vfr-table");
    let (y4m, theirs, ours) = (d.path("src.y4m"), d.path("theirs"), d.path("ours"));
    ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=128x96:r=25", "-frames:v", "60", "-pix_fmt", "yuv420p", &y4m]);
    // Everything that does not depend on where the two encoders place their B pictures: MP4
    // stores durations by decode position, Matroska by picture (and no decode times).
    let table = |file: &str, mp4: bool| {
        let text = probe(file, "packet=pts,dts,duration");
        let (mut pts, mut durations) = (Vec::new(), Vec::new());
        for l in text.lines() {
            let v: Vec<&str> = l.trim_end_matches(',').split(',').collect();
            let num = |i: usize| v[i].parse::<i64>().unwrap();
            pts.push(num(0));
            durations.push((if mp4 { num(1) } else { num(0) }, num(2)));
        }
        pts.sort_unstable();
        durations.sort_unstable();
        (pts, durations)
    };
    let streams = "stream=r_frame_rate,avg_frame_rate,duration,nb_frames,has_b_frames,time_base";
    for vf in [
        "setpts=2*PTS",
        "select=not(mod(n\\,5))",
        "select=not(mod(n\\,7))+not(mod(n\\,3))",
        "setpts=(N+trunc(N/4))/25/TB",
    ] {
        for bf in ["0", "3"] {
            let opts = ["-i", &y4m, "-vf", vf, "-fps_mode", "vfr", "-bf", bf];
            for ext in ["mp4", "mkv"] {
                let (a, b) = (format!("{theirs}.{ext}"), format!("{ours}.{ext}"));
                ffmpeg(&[&opts[..], &["-c:v", "libx264", &a]].concat());
                fff(&[&opts[..], &["-c:v", "libfffh264", &b]].concat());
                let mp4 = ext == "mp4";
                assert_eq!(table(&b, mp4), table(&a, mp4), "{vf} -bf {bf} {ext}");
                assert_eq!(probe(&b, streams), probe(&a, streams), "{vf} -bf {bf} {ext}");
            }
        }
    }
}

/// Hardware encoders and OpenH264 are only used when they are named: of what is left without
/// libx264 the native encoder comes first, on every platform.
#[test]
fn native_encoder_comes_before_hardware() {
    let reg = fffmpeg::registry();
    let of_h264 = |c: &&fffmpeg_core::CodecDesc| c.id == fffmpeg_core::CodecId::H264 && c.encoder.is_some();
    let first = reg.codecs.iter().filter(of_h264).filter(|c| c.name != "libx264").max_by_key(|c| c.priority);
    assert_eq!(first.map(|c| c.name), Some("libfffh264"));
}

/// Without libx264 the native encoder is what `-c:v h264`, `-c:v libx264` and an MP4 output
/// without `-c:v` mean.
#[test]
fn default_software_encoder() {
    if !ready() {
        return;
    }
    let list = stdout_of(FFFMPEG, &["-hide_banner", "-encoders"]).unwrap();
    let real = |name: &str| {
        list.lines().any(|l| l.split_whitespace().nth(1) == Some(name) && !l.contains("accepted name, served by"))
    };
    if real("libx264") {
        eprintln!("libx264 comes first in this build: skipping");
        return;
    }
    let d = Dir::new("default");
    let (y4m, _) = source(&d, "testsrc2");
    let encode = |name: &str, opts: &[&str]| {
        let out = d.path(name);
        let mut a = vec!["-i", &y4m];
        a.extend_from_slice(opts);
        a.push(&out);
        fff(&a);
        std::fs::read(out).unwrap()
    };
    let want = encode("a.h264", &["-c:v", "libfffh264"]);
    assert!(want == encode("b.h264", &["-c:v", "h264"]), "-c:v h264");
    assert!(want == encode("c.h264", &["-c:v", "libx264"]), "-c:v libx264");
    assert!(want == encode("d.h264", &[]), "no -c:v");
}

/// 4:2:2 pictures stay 4:2:2 (High 4:2:2) unless the command asks for something else.
#[test]
fn more_chroma() {
    if !ready() {
        return;
    }
    let d = Dir::new("more-chroma");
    let pattern = format!("testsrc2=s={W}x{H}:r=24");
    for (fmt, profile) in [
        ("yuv422p", "High 4:2:2"),
        ("yuv422p10le", "High 4:2:2"),
        ("yuv444p", "High 4:4:4 Predictive"),
        ("yuv444p10le", "High 4:4:4 Predictive"),
    ] {
        let src = d.path(&format!("{fmt}.mkv"));
        ffmpeg(&["-f", "lavfi", "-i", &pattern, "-frames:v", "24", "-pix_fmt", fmt, "-c:v", "ffv1", &src]);
        for (i, options) in
            [&[][..], &["-preset", "ultrafast"], &["-preset", "veryfast", "-coder", "cavlc"]].into_iter().enumerate()
        {
            let out = d.path(&format!("{fmt}{i}.mp4"));
            let mut a = vec!["-i", &src, "-c:v", "libfffh264"];
            a.extend_from_slice(options);
            a.push(&out);
            fff(&a);
            assert_eq!(probe(&out, "stream=profile,pix_fmt"), format!("{profile},{fmt}"), "{options:?}");
            let raw = |bin: &str| {
                ok(bin, &["-v", "error", "-nostdin", "-i", &out, "-map", "0:v", "-f", "rawvideo", "-pix_fmt", fmt, "-"])
                    .stdout
            };
            let (theirs, ours) = (raw("ffmpeg"), raw(FFFMPEG));
            let samples = if fmt.starts_with("yuv444") { 3 } else { 2 };
            assert_eq!(theirs.len(), W * H * samples * 24 * if fmt.ends_with('p') { 1 } else { 2 });
            assert!(theirs == ours, "{fmt} {options:?}: decoders disagree");
        }
        let out = d.path(&format!("{fmt}-420.mp4"));
        fff(&["-i", &src, "-c:v", "libfffh264", "-pix_fmt", "yuv420p", &out]);
        assert_eq!(probe(&out, "stream=profile,pix_fmt"), "High,yuv420p");
    }
}

/// `-crf 0` and `-qp 0` give back the source.
#[test]
fn lossless() {
    if !ready() {
        return;
    }
    let d = Dir::new("lossless");
    let pattern = format!("testsrc2=s={W}x{H}:r=24");
    for (fmt, rate) in [("yuv420p", "-crf"), ("yuv420p", "-qp"), ("yuv420p10le", "-qp"), ("yuv444p", "-crf")] {
        let src = d.path(&format!("{fmt}.mkv"));
        ffmpeg(&["-f", "lavfi", "-i", &pattern, "-frames:v", "24", "-pix_fmt", fmt, "-c:v", "ffv1", &src]);
        let out = d.path(&format!("{fmt}{rate}.mp4"));
        fff(&["-i", &src, "-c:v", "libfffh264", rate, "0", &out]);
        assert_eq!(probe(&out, "stream=profile,pix_fmt"), format!("High 4:4:4 Predictive,{fmt}"));
        let raw = |bin: &str, file: &str| {
            ok(bin, &["-v", "error", "-nostdin", "-i", file, "-map", "0:v", "-f", "rawvideo", "-pix_fmt", fmt, "-"])
                .stdout
        };
        let want = raw("ffmpeg", &src);
        assert!(!want.is_empty());
        assert!(raw("ffmpeg", &out) == want && raw(FFFMPEG, &out) == want, "{fmt} {rate}");
    }
}

/// 10-bit pictures stay 10-bit (High 10) unless the command asks for something else.
#[test]
fn ten_bits() {
    if !ready() {
        return;
    }
    let d = Dir::new("ten-bits");
    let src = d.path("src.mkv");
    let pattern = format!("testsrc2=s={W}x{H}:r=24");
    ffmpeg(&["-f", "lavfi", "-i", &pattern, "-frames:v", "24", "-pix_fmt", "yuv420p10le", "-c:v", "ffv1", &src]);
    let raw = |bin: &str, file: &str| {
        ok(
            bin,
            &["-v", "error", "-nostdin", "-i", file, "-map", "0:v", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"],
        )
        .stdout
    };
    for (i, (options, profile)) in [
        (&[][..], "High 10,yuv420p10le"),
        (&["-preset", "veryfast", "-coder", "cavlc"], "High 10,yuv420p10le"),
        (&["-profile:v", "high10", "-preset", "ultrafast", "-qp", "30"], "High 10,yuv420p10le"),
        (&["-pix_fmt", "yuv420p"], "High,yuv420p"),
    ]
    .into_iter()
    .enumerate()
    {
        let out = d.path(&format!("{i}.mp4"));
        let mut a = vec!["-i", &src, "-c:v", "libfffh264"];
        a.extend_from_slice(options);
        a.push(&out);
        fff(&a);
        assert_eq!(probe(&out, "stream=profile,pix_fmt"), profile, "{options:?}");
        let (theirs, ours) = (raw("ffmpeg", &out), raw(FFFMPEG, &out));
        assert_eq!(theirs.len(), W * H * 3 * 24);
        assert!(theirs == ours, "{options:?}: decoders disagree");
    }
    let high =
        run(FFFMPEG, &["-v", "error", "-y", "-i", &src, "-c:v", "libfffh264", "-profile:v", "high", &d.path("x.mp4")]);
    assert!(!high.status.success() && String::from_utf8_lossy(&high.stderr).contains("high10"));
}
