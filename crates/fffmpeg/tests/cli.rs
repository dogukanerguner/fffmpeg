//! End-to-end tests of the `fffmpeg` / `fffprobe` binaries.
//!
//! The system `ffmpeg` is used as an independent oracle: it produces the inputs and
//! verifies our outputs. Tests skip (pass) when `ffmpeg` is not installed or when the
//! build lacks the feature under test.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

fn have(tool: &str) -> bool {
    Command::new(tool).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

fn listing(flag: &str) -> String {
    String::from_utf8_lossy(&Command::new(FFFMPEG).arg(flag).output().unwrap().stdout).into_owned()
}

/// Does this build know all these formats / codecs / filters?
fn supports(formats: &[&str], codecs: &[&str], filters: &[&str]) -> bool {
    let has = |text: &str, name: &str| text.lines().any(|l| l.split_whitespace().any(|w| w == name));
    let (f, c, fl) = (listing("-formats"), listing("-codecs"), listing("-filters"));
    formats.iter().all(|n| has(&f, n)) && codecs.iter().all(|n| has(&c, n)) && filters.iter().all(|n| has(&fl, n))
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-test-{}-{}", name, std::process::id()));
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
    assert!(
        o.status.success(),
        "{} {:?} failed:\n{}",
        Path::new(bin).file_name().unwrap().to_string_lossy(),
        args,
        String::from_utf8_lossy(&o.stderr)
    );
    o
}

fn fff(args: &[&str]) -> Output {
    let mut a = vec!["-hide_banner", "-v", "error", "-y"];
    a.extend_from_slice(args);
    ok(FFFMPEG, &a)
}

fn ffmpeg(args: &[&str]) -> Output {
    let mut a = vec!["-hide_banner", "-v", "error", "-y"];
    a.extend_from_slice(args);
    ok("ffmpeg", &a)
}

/// ffmpeg must read the file without printing a single error.
fn assert_clean(file: &str) {
    let o = run("ffmpeg", &["-hide_banner", "-v", "error", "-i", file, "-f", "null", "-"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success() && err.trim().is_empty(), "ffmpeg complained about {file}:\n{err}");
}

fn probe(file: &str, entries: &str) -> String {
    let o = ok("ffprobe", &["-v", "error", "-show_entries", entries, "-of", "default=nw=1:nk=1", file]);
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

/// Decoded content hash according to ffmpeg.
fn md5(file: &str, extra: &[&str]) -> String {
    let mut a = vec!["-i", file];
    a.extend_from_slice(extra);
    a.extend_from_slice(&["-f", "md5", "-"]);
    String::from_utf8_lossy(&ffmpeg(&a).stdout).trim().to_string()
}

fn duration(file: &str) -> f64 {
    probe(file, "format=duration").parse().unwrap_or(-1.0)
}

#[test]
fn version_and_listings() {
    let o = ok(FFFMPEG, &["-version"]);
    assert!(String::from_utf8_lossy(&o.stdout).contains("fffmpeg version"));
    assert!(listing("-formats").contains("yuv4mpegpipe"));
    assert!(listing("-codecs").contains("rawvideo"));
    assert!(listing("-filters").contains("null"));
    assert!(!run(FFFMPEG, &["-i", "/definitely/not/here.wav", "x.wav"]).status.success());
}

#[test]
fn y4m_passthrough_is_lossless() {
    if !have("ffmpeg") {
        return;
    }
    let d = Dir::new("y4m");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=320x240:r=30:d=1", "-pix_fmt", "yuv420p", &d.path("a.y4m")]);
    fff(&["-i", &d.path("a.y4m"), &d.path("b.y4m")]);
    assert_eq!(md5(&d.path("a.y4m"), &[]), md5(&d.path("b.y4m"), &[]));
    // stream copy with a frame limit
    fff(&["-i", &d.path("a.y4m"), "-c", "copy", "-frames:v", "7", &d.path("c.y4m")]);
    assert_eq!(probe(&d.path("c.y4m"), "stream=nb_read_frames").len(), 3); // "N/A" without -count_frames
    let o = ok(
        "ffprobe",
        &["-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", &d.path("c.y4m")],
    );
    assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), "7");
}

#[test]
fn wav_pcm_transcode_is_bit_exact() {
    if !have("ffmpeg") || !supports(&["wav"], &["pcm_s16le", "pcm_s24le"], &[]) {
        return;
    }
    let d = Dir::new("wav");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=f=660:d=2",
        "-filter_complex",
        "amerge",
        &d.path("a.wav"),
    ]);
    fff(&["-i", &d.path("a.wav"), "-c:a", "pcm_s24le", &d.path("b.wav")]);
    assert_eq!(probe(&d.path("b.wav"), "stream=codec_name"), "pcm_s24le");
    // 16 → 24 → 16 bit must give back the original samples
    assert_eq!(md5(&d.path("a.wav"), &["-c:a", "pcm_s16le"]), md5(&d.path("b.wav"), &["-c:a", "pcm_s16le"]));
    // trimming
    fff(&["-ss", "0.5", "-i", &d.path("a.wav"), "-t", "1", &d.path("c.wav")]);
    assert!((duration(&d.path("c.wav")) - 1.0).abs() < 0.001);
    assert_clean(&d.path("c.wav"));
}

#[test]
fn flac_roundtrip_is_lossless() {
    if !have("ffmpeg") || !supports(&["wav", "flac"], &["flac"], &[]) {
        return;
    }
    let d = Dir::new("flac");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "anoisesrc=d=2:c=pink:a=0.3",
        "-f",
        "lavfi",
        "-i",
        "sine=f=220:d=2",
        "-filter_complex",
        "amerge",
        &d.path("a.wav"),
    ]);
    fff(&["-i", &d.path("a.wav"), &d.path("b.flac")]);
    assert_clean(&d.path("b.flac"));
    assert_eq!(md5(&d.path("a.wav"), &[]), md5(&d.path("b.flac"), &["-c:a", "pcm_s16le"]));
    assert!(std::fs::metadata(d.path("b.flac")).unwrap().len() < std::fs::metadata(d.path("a.wav")).unwrap().len());
    // and back through our own decoder
    fff(&["-i", &d.path("b.flac"), &d.path("c.wav")]);
    assert_eq!(md5(&d.path("a.wav"), &[]), md5(&d.path("c.wav"), &[]));
}

#[test]
fn lavfi_sources_filters_and_image_sequences() {
    if !have("ffmpeg") || !supports(&["image2"], &["png"], &["testsrc", "scale", "hflip"]) {
        return;
    }
    let d = Dir::new("png");
    fff(&["-f", "lavfi", "-i", "testsrc=d=1:s=640x360:r=10", "-vf", "scale=320:-2,hflip", &d.path("o_%03d.png")]);
    let n = std::fs::read_dir(&d.0).unwrap().count();
    assert_eq!(n, 10);
    assert_eq!(probe(&d.path("o_001.png"), "stream=width,height"), "320\n180");
    // read the sequence back
    fff(&["-framerate", "10", "-i", &d.path("o_%03d.png"), "-pix_fmt", "yuv420p", &d.path("back.y4m")]);
    assert!((duration(&d.path("back.y4m")) - 1.0).abs() < 0.01);
}

#[test]
fn mp4_and_matroska_remux_preserve_every_packet() {
    if !have("ffmpeg") || !supports(&["mp4", "matroska"], &[], &[]) {
        return;
    }
    let d = Dir::new("remux");
    let src = d.path("src.mp4");
    let made = run(
        "ffmpeg",
        &[
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x240:r=25:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=3",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-g",
            "25",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            &src,
        ],
    );
    if !made.status.success() {
        return; // this ffmpeg has no libx264
    }
    // Decoded video must be identical and the audio packets must be byte-identical. (Decoded audio is
    // not compared: we carry the AAC priming/padding into Matroska, so it decodes gapless there.)
    let frames = |f: &str| format!("{} {}", md5(f, &["-map", "0:v"]), md5(f, &["-map", "0:a", "-c", "copy"]));
    let reference = frames(&src);
    for out in ["a.mkv", "b.mp4", "c.mov"] {
        let o = d.path(out);
        fff(&["-i", &src, "-c", "copy", &o]);
        assert_clean(&o);
        assert_eq!(frames(&o), reference, "decoded content changed after remuxing to {out}");
    }
    // mkv → mp4 again
    fff(&["-i", &d.path("a.mkv"), "-c", "copy", &d.path("d.mp4")]);
    assert_clean(&d.path("d.mp4"));
    assert_eq!(frames(&d.path("d.mp4")), reference);
    // cutting with stream copy lands on a keyframe and yields a valid file
    fff(&["-ss", "1", "-i", &src, "-t", "1", "-c", "copy", &d.path("cut.mp4")]);
    assert_clean(&d.path("cut.mp4"));
    let cut = duration(&d.path("cut.mp4"));
    assert!((0.9..=1.2).contains(&cut), "cut duration {cut}");
}

#[test]
fn fffprobe_reports_like_ffprobe() {
    if !have("ffmpeg") || !supports(&["wav"], &[], &[]) {
        return;
    }
    let d = Dir::new("probe");
    ffmpeg(&["-f", "lavfi", "-i", "sine=f=440:d=1.5:r=48000", "-ac", "2", &d.path("a.wav")]);
    let args = [
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,sample_rate,channels:format=duration",
        "-of",
        "default=nw=1:nk=1",
        &d.path("a.wav"),
    ];
    let ours = String::from_utf8_lossy(&ok(FFFPROBE, &args).stdout).trim().to_string();
    let theirs = String::from_utf8_lossy(&ok("ffprobe", &args).stdout).trim().to_string();
    assert_eq!(ours, theirs);
    let json = String::from_utf8_lossy(
        &ok(FFFPROBE, &["-v", "quiet", "-show_format", "-show_streams", "-of", "json", &d.path("a.wav")]).stdout,
    )
    .into_owned();
    assert!(json.contains("\"codec_name\": \"pcm_s16le\"") && json.contains("\"format_name\": \"wav\""));
}

#[test]
fn complex_filtergraph_with_two_inputs() {
    if !have("ffmpeg") || !supports(&["wav"], &[], &["amix", "volume"]) {
        return;
    }
    let d = Dir::new("complex");
    ffmpeg(&["-f", "lavfi", "-i", "sine=f=440:d=2", &d.path("a.wav")]);
    ffmpeg(&["-f", "lavfi", "-i", "sine=f=880:d=1", &d.path("b.wav")]);
    fff(&[
        "-i",
        &d.path("a.wav"),
        "-i",
        &d.path("b.wav"),
        "-filter_complex",
        "[0:a]volume=0.5[x];[x][1:a]amix=inputs=2:duration=longest[out]",
        "-map",
        "[out]",
        &d.path("mix.wav"),
    ]);
    assert_clean(&d.path("mix.wav"));
    assert!((duration(&d.path("mix.wav")) - 2.0).abs() < 0.01);
}

#[test]
fn dry_run_plan_creates_nothing() {
    if !have("ffmpeg") {
        return;
    }
    let d = Dir::new("plan");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=64x64:r=5:d=1", "-pix_fmt", "yuv420p", &d.path("a.y4m")]);
    let o = ok(FFFMPEG, &["-hide_banner", "-v", "error", "-plan", "-i", &d.path("a.y4m"), &d.path("never.y4m")]);
    assert!(String::from_utf8_lossy(&o.stdout).contains("Stream mapping"));
    assert!(!Path::new(&d.path("never.y4m")).exists());
}

/// The first sample of what a graph of filters gives, in `format`.
fn first_sample(graph: &str, format: &str) -> u8 {
    let graph = format!("{graph},format={format}");
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_fffmpeg"))
        .args(["-v", "error", "-f", "lavfi", "-i", &graph, "-frames:v", "1", "-f", "rawvideo", "-"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{graph}: {}", String::from_utf8_lossy(&o.stderr));
    o.stdout[0]
}

/// YUV that goes through RGB or gray comes back in its own matrix and range.
#[test]
fn rgb_goes_back_to_the_matrix_and_range_it_came_from() {
    // luma of red: 16 + 219 * Kr, or 255 * Kr with full range
    for (space, range, red) in [
        ("bt709", "tv", 63u8),
        ("bt709", "pc", 54),
        ("smpte170m", "tv", 81),
        ("bt2020nc", "tv", 74),
        ("bt2020nc", "pc", 67),
        ("unknown", "unknown", 81),
        ("unknown", "pc", 76),
    ] {
        let source =
            format!("color=red:s=64x64:d=0.04,format=gbrp,setparams=colorspace={space}:range={range},format=yuv444p");
        for through in [
            "null",
            "format=rgb24",
            "format=bgra,scale=32:32",
            "colorchannelmixer=rr=1",
            "format=gbrp10le",
            "format=rgb48le",
        ] {
            let y = first_sample(&format!("{source},{through}"), "yuv420p");
            assert!(y.abs_diff(red) <= 1, "{space} {range} {through}: {y} instead of {red}");
        }
        // two pictures: the first that has a matrix decides, a PNG has none
        for first in ["[rgb][yuv]", "[yuv][rgb]"] {
            let graph = format!("{source}[yuv];color=red:s=64x64:d=0.04,format=rgb24[rgb];{first}hstack");
            let y = first_sample(&graph, "yuv420p");
            assert!(y.abs_diff(red) <= 1, "{space} {range} {first}: {y} instead of {red}");
        }
        // the options of `scale` for its input do not change what the picture is afterwards
        let y = first_sample(&format!("{source},scale=in_color_matrix={space},format=rgb24"), "yuv420p");
        assert!(space == "unknown" || y.abs_diff(red) <= 1, "{space} {range} in_color_matrix: {y} instead of {red}");
        // gray has the luma of BT.601 whatever the matrix was
        let y = first_sample(&source, "gray");
        assert!(range == "pc" || y.abs_diff(76) <= 1, "{space} {range} gray: {y}");
    }
    let y = first_sample("color=red:s=64x64:d=0.04,format=rgb24,scale=out_color_matrix=bt709,format=rgb24", "yuv420p");
    assert!(y.abs_diff(63) <= 1, "scale from RGB to RGB: {y}");
}

/// An RGB logo on a video takes the matrix of the video.
#[test]
fn a_logo_is_converted_with_the_matrix_of_the_video() {
    // luma of red: 16 + 219 * Kr
    for (space, red) in [("bt709", 63u8), ("smpte170m", 81), ("bt2020nc", 74), ("unknown", 81)] {
        let graph = format!(
            "color=gray:s=64x64:d=0.04,format=yuv420p,setparams=colorspace={space}:range=tv[m];\
             color=red:s=16x16:d=0.04,format=rgba[l];[m][l]overlay=0:0,format=yuv420p"
        );
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_fffmpeg"))
            .args(["-v", "error", "-f", "lavfi", "-i", &graph, "-frames:v", "1", "-f", "rawvideo", "-"])
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        assert!(o.stdout[5 * 64 + 5].abs_diff(red) <= 1, "{space}: {} instead of {red}", o.stdout[5 * 64 + 5]);
    }
}
