//! The contracts scripts written for ffmpeg rely on: exit statuses, the wording of the
//! messages they match, `-progress` keys, and frame timing (`-r`, stream copy with
//! `-ss` / `-t`).
//!
//! The expected values were measured with ffmpeg 8.1 (they are in the compatibility
//! corpus under `tests/compat/`, which compares both tools command by command); here they
//! are written out, so these tests need nothing but the two binaries of this crate.
use std::path::PathBuf;
use std::process::{Command, Output};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("compat-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
    /// A second of 440 Hz, 16 bit stereo.
    fn tone(&self) -> String {
        let p = self.path("tone.wav");
        let o = run(&["-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-ac", "2", &p]);
        assert!(o.status.success(), "{}", stderr(&o));
        p
    }
    /// Four seconds of 25 fps test video with a keyframe every second, no audio.
    fn video(&self) -> String {
        let p = self.path("video.mkv");
        let o = run(&[
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4:size=160x120:rate=25",
            "-c:v",
            "mjpeg",
            &p,
        ]);
        assert!(o.status.success(), "{}", stderr(&o));
        p
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(FFFMPEG).args(args).stdin(std::process::Stdio::null()).output().expect("fffmpeg runs")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn code(o: &Output) -> i32 {
    o.status.code().expect("exited")
}

/// `count_packets` of the first video stream, and its `r_frame_rate`.
fn video_packets(file: &str) -> (u64, String) {
    let o = Command::new(FFFPROBE)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets,r_frame_rate",
            "-of",
            "csv=p=0",
            file,
        ])
        .output()
        .unwrap();
    let text = stdout(&o);
    let mut it = text.trim().split(',');
    let rate = it.next().unwrap_or("").to_string();
    let n = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("no packet count in '{text}'"));
    (n, rate)
}

#[test]
fn missing_input_exits_254_with_ffmpegs_lines() {
    let d = Dir::new("missing-input");
    let o = run(&["-hide_banner", "-i", &d.path("nosuch.wav"), &d.path("o.wav")]);
    assert_eq!(code(&o), 254);
    let e = stderr(&o);
    assert!(e.contains("Error opening input: No such file or directory"), "{e}");
    assert!(e.contains(&format!("Error opening input file {}.", d.path("nosuch.wav"))), "{e}");
    assert!(e.contains("Error opening input files: No such file or directory"), "{e}");
    // the message is there at `-v error` too, and nothing at `-v quiet`
    let o = run(&["-v", "error", "-i", &d.path("nosuch.wav"), &d.path("o.wav")]);
    assert!(stderr(&o).contains("No such file or directory"));
    let o = run(&["-v", "quiet", "-i", &d.path("nosuch.wav"), &d.path("o.wav")]);
    assert_eq!((code(&o), stderr(&o).as_str()), (254, ""));
}

#[test]
fn invalid_data_exits_183() {
    let d = Dir::new("invalid-data");
    let junk = d.path("junk.mp4");
    std::fs::write(&junk, vec![0x55u8; 4096]).unwrap();
    let o = run(&["-hide_banner", "-i", &junk, &d.path("o.wav")]);
    assert_eq!(code(&o), 183, "{}", stderr(&o));
    assert!(stderr(&o).contains("Invalid data found when processing input"), "{}", stderr(&o));
}

#[test]
fn unknown_things_exit_like_ffmpeg() {
    let d = Dir::new("unknown");
    let tone = d.tone();
    let out = d.path("o.wav");
    // an option that does not exist: nothing is run
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-nosuchoption", "1", &out]);
    assert_eq!(code(&o), 8);
    assert!(stderr(&o).contains("Unrecognized option 'nosuchoption'."), "{}", stderr(&o));
    assert!(stderr(&o).contains("Error splitting the argument list: Option not found"), "{}", stderr(&o));
    // GNU style double dashes are not options either
    assert_eq!(code(&run(&["--y", "-i", &tone, &out])), 8);
    // encoder
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-c:a", "nosuch", &out]);
    assert_eq!(code(&o), 8);
    assert!(stderr(&o).contains("Unknown encoder 'nosuch'"), "{}", stderr(&o));
    assert!(stderr(&o).contains("Error opening output files: Encoder not found"), "{}", stderr(&o));
    // filter
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-af", "nosuch", &out]);
    assert_eq!(code(&o), 8);
    assert!(stderr(&o).contains("No such filter: 'nosuch'"), "{}", stderr(&o));
    assert!(stderr(&o).contains("Error opening output files: Filter not found"), "{}", stderr(&o));
    // output format, by name and by extension
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-f", "nosuch", &out]);
    assert_eq!(code(&o), 234);
    assert!(stderr(&o).contains("Requested output format 'nosuch' is not known."), "{}", stderr(&o));
    let o = run(&["-hide_banner", "-y", "-i", &tone, &d.path("o.unknownext")]);
    assert_eq!(code(&o), 234);
    assert!(stderr(&o).contains("Unable to choose an output format for"), "{}", stderr(&o));
    // input format
    let o = run(&["-hide_banner", "-y", "-f", "nosuch", "-i", &tone, &out]);
    assert_eq!(code(&o), 234);
    assert!(stderr(&o).contains("Unknown input format: 'nosuch'"), "{}", stderr(&o));
}

#[test]
fn bad_maps_and_values_exit_234() {
    let d = Dir::new("bad-values");
    let tone = d.tone();
    let out = d.path("o.wav");
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-map", "0:v", &out]);
    assert_eq!(code(&o), 234);
    let e = stderr(&o);
    assert!(e.contains("Stream map '0:v' matches no streams."), "{e}");
    assert!(e.contains("To ignore this, add a trailing '?' to the map."), "{e}");
    assert!(e.contains("Failed to set value '0:v' for option 'map': Invalid argument"), "{e}");
    assert!(e.contains(&format!("Error parsing options for output file {out}.")), "{e}");
    // the optional form goes through
    assert_eq!(code(&run(&["-v", "error", "-y", "-i", &tone, "-map", "0:v?", "-map", "0:a", &out])), 0);
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-map", "5:0", &out]);
    assert_eq!(code(&o), 234);
    assert!(stderr(&o).contains("Invalid input file index: 5."), "{}", stderr(&o));
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-ss", "abc", &out]);
    assert_eq!(code(&o), 234);
    assert!(stderr(&o).contains("Invalid duration for option ss: abc"), "{}", stderr(&o));
    // a directory that does not exist
    let o = run(&["-hide_banner", "-y", "-i", &tone, &d.path("nodir/o.wav")]);
    assert_eq!(code(&o), 254);
    assert!(stderr(&o).contains("No such file or directory"), "{}", stderr(&o));
    // nothing to write
    let o = run(&["-hide_banner", "-i", &tone]);
    assert_eq!(code(&o), 1);
    assert!(stderr(&o).contains("At least one output file must be specified"), "{}", stderr(&o));
}

#[test]
fn existing_output_is_not_an_error() {
    let d = Dir::new("existing");
    let tone = d.tone();
    let out = d.path("o.wav");
    std::fs::write(&out, b"keep").unwrap();
    // -n: ffmpeg says so and exits with status 0
    let o = run(&["-hide_banner", "-n", "-i", &tone, &out]);
    assert_eq!(code(&o), 0);
    assert!(stderr(&o).contains(&format!("File '{out}' already exists. Exiting.")), "{}", stderr(&o));
    assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    // neither -y nor -n and nobody to ask: not overwritten, status 0
    let o = run(&["-hide_banner", "-i", &tone, &out]);
    assert_eq!(code(&o), 0);
    assert!(stderr(&o).contains("already exists. Overwrite? [y/N] Not overwriting - exiting"), "{}", stderr(&o));
    assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    // -y
    assert_eq!(code(&run(&["-v", "error", "-y", "-i", &tone, &out])), 0);
    assert!(std::fs::read(&out).unwrap().len() > 1000);
    // a device is written to without asking
    if cfg!(unix) {
        let o = run(&["-v", "error", "-i", &tone, "-f", "wav", "/dev/null"]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
    }
}

#[test]
fn trailing_options_warn_and_dashes_name_files() {
    let d = Dir::new("trailing");
    let tone = d.tone();
    let out = d.path("o.wav");
    let o = run(&["-hide_banner", "-y", "-i", &tone, &out, "-ar", "8000"]);
    assert_eq!(code(&o), 0);
    assert!(stderr(&o).contains("Trailing option(s) found in the command: may be ignored."), "{}", stderr(&o));
    // `--` makes the next argument a file whatever it looks like
    let o = Command::new(FFFMPEG).current_dir(&d.0).args(["-v", "error", "-y", "-i", &tone, "--", "-o.wav"]).output();
    assert!(o.unwrap().status.success());
    assert!(d.0.join("-o.wav").exists());
}

#[test]
fn loglevel_forms() {
    let d = Dir::new("loglevel");
    let missing = d.path("nosuch.wav");
    let o = run(&["-v", "level+error", "-i", &missing, &d.path("o.wav")]);
    assert!(stderr(&o).contains("[error] Error opening input file"), "{}", stderr(&o));
    let o = run(&["-loglevel", "repeat+level+info", "-hide_banner", "-i", &missing, &d.path("o.wav")]);
    assert!(stderr(&o).contains("[error] "), "{}", stderr(&o));
    let o = run(&["-v", "16", "-i", &missing, &d.path("o.wav")]);
    assert!(stderr(&o).contains("Error opening input"), "{}", stderr(&o));
    let o = run(&["-v", "nosuch", "-i", &missing, &d.path("o.wav")]);
    assert_eq!(code(&o), 234);
    assert!(stderr(&o).contains("Invalid loglevel \"nosuch\""), "{}", stderr(&o));
}

#[test]
fn progress_has_ffmpegs_keys() {
    let d = Dir::new("progress");
    let video = d.video();
    let o = run(&["-v", "error", "-y", "-progress", "pipe:1", "-i", &video, "-c", "copy", &d.path("o.mkv")]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let text = stdout(&o);
    let keys: Vec<&str> = text.lines().filter_map(|l| l.split_once('=')).map(|(k, _)| k).collect();
    let n = keys.len();
    assert!(n >= 12, "{text}");
    assert_eq!(
        &keys[n - 12..],
        [
            "frame",
            "fps",
            "stream_0_0_q",
            "bitrate",
            "total_size",
            "out_time_us",
            "out_time_ms",
            "out_time",
            "dup_frames",
            "drop_frames",
            "speed",
            "progress"
        ],
        "{text}"
    );
    assert!(text.contains("frame=100\n"), "{text}");
    assert!(text.contains("out_time_us=4000000\nout_time_ms=4000000\nout_time=00:00:04.000000\n"), "{text}");
    assert!(text.ends_with("progress=end\n"), "{text}");
    // audio only: no frame counters
    let o = run(&["-v", "error", "-y", "-progress", "pipe:1", "-i", &d.tone(), &d.path("o.flac")]);
    assert!(stdout(&o).starts_with("bitrate="), "{}", stdout(&o));
}

#[test]
fn final_status_line_and_benchmark() {
    let d = Dir::new("stats");
    let video = d.video();
    let o = run(&["-hide_banner", "-y", "-benchmark", "-i", &video, "-c", "copy", &d.path("o.mkv")]);
    let e = stderr(&o);
    let last = e.lines().find(|l| l.contains("Lsize=")).unwrap_or_else(|| panic!("no final line in {e}"));
    assert!(last.starts_with("frame=  100 fps="), "{last}");
    assert!(last.contains(" q=-1.0 Lsize="), "{last}");
    assert!(last.contains("KiB time=00:00:04.00 bitrate="), "{last}");
    assert!(last.contains("kbits/s speed="), "{last}");
    assert!(last.contains("x elapsed=0:00:0"), "{last}");
    assert!(e.contains("] video:"), "{e}");
    assert!(e.contains("KiB audio:0KiB subtitle:0KiB other streams:0KiB global headers:0KiB muxing overhead: "), "{e}");
    assert!(e.contains("bench: utime="), "{e}");
    assert!(e.contains("bench: maxrss="), "{e}");
    // -nostats hides the periodic line but not the last one; -stats shows it even at `-v error`
    let o = run(&["-hide_banner", "-y", "-nostats", "-i", &video, "-c", "copy", &d.path("o.mkv")]);
    assert_eq!(stderr(&o).matches("frame=").count(), 1, "{}", stderr(&o));
    let o = run(&["-v", "error", "-nostats", "-y", "-i", &video, "-c", "copy", &d.path("o.mkv")]);
    assert!(!stderr(&o).contains("frame="), "{}", stderr(&o));
    // audio only: no frame count, and no "L" in front of the size
    let tone = d.tone();
    let o = run(&["-hide_banner", "-y", "-i", &tone, &d.path("o.wav")]);
    assert!(stderr(&o).lines().any(|l| l.starts_with("size=") && l.contains(" time=00:00:01.00 ")), "{}", stderr(&o));
    // nothing is stored: no size, no bit rate
    let o = run(&["-hide_banner", "-i", &video, "-f", "null", "-"]);
    assert!(stderr(&o).contains(" Lsize=N/A time=00:00:04.00 bitrate=N/A "), "{}", stderr(&o));
    assert!(stderr(&o).contains("muxing overhead: unknown"), "{}", stderr(&o));
    let o = run(&["-v", "error", "-stats", "-y", "-i", &video, "-c", "copy", &d.path("o.mkv")]);
    assert!(stderr(&o).contains("frame=  100 "), "{}", stderr(&o));
}

#[test]
fn output_frame_rate_drops_and_repeats_frames_like_ffmpeg() {
    let d = Dir::new("rate");
    let video = d.video();
    // 100 frames at 25 fps: ffmpeg writes 62 at `-r 15` and 6 pictures at `-r 1`
    let out = d.path("r15.mkv");
    assert_eq!(code(&run(&["-v", "error", "-y", "-i", &video, "-r", "15", "-c:v", "mjpeg", &out])), 0);
    assert_eq!(video_packets(&out), (62, String::from("15/1")));
    let o = run(&["-v", "error", "-y", "-i", &video, "-r", "1", &d.path("p_%02d.png")]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let pictures = std::fs::read_dir(&d.0)
        .unwrap()
        .filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with("p_"))
        .count();
    assert_eq!(pictures, 6);
    // 50 fps out of 25: every frame twice
    let out = d.path("r50.mkv");
    assert_eq!(code(&run(&["-v", "error", "-y", "-i", &video, "-r", "50", "-c:v", "mjpeg", &out])), 0);
    assert_eq!(video_packets(&out).0, 200);
    // halving the timestamps: a format with a timestamp per frame keeps the 25 fps grid,
    // so every other frame goes (ffmpeg: 52 of 100)
    let out = d.path("fast.mkv");
    assert_eq!(code(&run(&["-v", "error", "-y", "-i", &video, "-vf", "setpts=0.5*PTS", "-c:v", "mjpeg", &out])), 0);
    assert_eq!(video_packets(&out), (52, String::from("25/1")));
    // -r together with a variable frame rate mode is a contradiction
    let o = run(&["-hide_banner", "-y", "-i", &video, "-r", "15", "-fps_mode", "vfr", &d.path("x.mkv")]);
    assert_eq!(code(&o), 234);
    assert!(
        stderr(&o).contains("One of -r/-fpsmax was specified together a non-CFR -vsync/-fps_mode."),
        "{}",
        stderr(&o)
    );
    // passthrough keeps every frame and its timestamp; ffmpeg's MPEG-family encoders then
    // refuse two frames on one tick ("Invalid pts (1) <= last (1)", status 234), and the
    // frames encoded before that are in the file
    let out = d.path("pass.mkv");
    let pass = |filter: &str, out: &str| {
        run(&["-v", "error", "-y", "-i", &video, "-vf", filter, "-fps_mode", "passthrough", "-c:v", "mjpeg", out])
    };
    let o = pass("setpts=0.5*PTS", &out);
    assert_eq!(code(&o), 234, "{}", stderr(&o));
    assert!(stderr(&o).contains("] Invalid pts (1) <= last (1)"), "{}", stderr(&o));
    assert!(stderr(&o).ends_with("Conversion failed!\n"), "{}", stderr(&o));
    assert_eq!(video_packets(&out).0, 2);
    let o = pass("setpts=2*PTS", &out);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(video_packets(&out).0, 100);
}

#[test]
fn stream_copy_windows() {
    let d = Dir::new("copy-window");
    // keyframes every 25 frames
    let src = d.path("gop.mp4");
    let o = run(&[
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=4:size=160x120:rate=25",
        "-c:v",
        "libx264",
        "-g",
        "25",
        "-bf",
        "0",
        &src,
    ]);
    if !o.status.success() {
        eprintln!("skipping: no H.264 encoder in this build ({})", stderr(&o).trim());
        return;
    }
    // input side: the copy starts at the keyframe at or before the position and ends at
    // the first packet past the duration
    let out = d.path("in.mkv");
    assert_eq!(code(&run(&["-v", "error", "-y", "-ss", "1.5", "-i", &src, "-t", "1", "-c", "copy", &out])), 0);
    // keyframe at 1.0: packets 1.00 .. 2.48 (dts < 1.5 + 1)
    assert_eq!(video_packets(&out).0, 38);
    // output side: packets before the position are dropped up to the next keyframe
    let out = d.path("out.mkv");
    assert_eq!(code(&run(&["-v", "error", "-y", "-i", &src, "-ss", "1.5", "-t", "1", "-c", "copy", &out])), 0);
    // first keyframe at or after 1.5 is 2.0; the window ends at 2.5
    assert_eq!(video_packets(&out).0, 13);
}

#[test]
fn listings_have_ffmpegs_layout() {
    let list = |flag: &str| stdout(&run(&["-hide_banner", flag]));
    let encoders = list("-encoders");
    assert!(encoders.starts_with("Encoders:\n V..... = Video\n"), "{encoders}");
    assert!(encoders.lines().any(|l| l.starts_with(" A....D pcm_s16le ")), "{encoders}");
    assert!(encoders.lines().any(|l| l.starts_with(" V....D png ")), "{encoders}");
    let decoders = list("-decoders");
    assert!(decoders.lines().any(|l| l.starts_with(" A....D flac ")), "{decoders}");
    let codecs = list("-codecs");
    assert!(codecs.lines().any(|l| l.starts_with(" DEAI.S pcm_s16le ")), "{codecs}");
    assert!(codecs.lines().any(|l| l.starts_with(" DEVI.S png ")), "{codecs}");
    let formats = list("-formats");
    assert!(formats.starts_with("Formats:\n D.. = Demuxing supported\n"), "{formats}");
    assert!(formats.lines().any(|l| l.starts_with(" DE  wav ")), "{formats}");
    let filters = list("-filters");
    assert!(filters.lines().any(|l| l.starts_with(" .. scale ") && l.contains("V->V")), "{filters}");
    let pix = list("-pix_fmts");
    assert!(pix.lines().any(|l| l.starts_with("IO... yuv420p ") && l.ends_with("8-8-8")), "{pix}");
    assert_eq!(code(&run(&["-buildconf"])), 0);
    let help = stdout(&run(&["-hide_banner", "-h", "encoder=png"]));
    assert!(help.starts_with("Encoder png ["), "{help}");
}

#[test]
fn unused_options_are_reported() {
    let d = Dir::new("unused");
    let tone = d.tone();
    // an option of ffmpeg's that nothing in this conversion takes
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-x264-params", "keyint=5", &d.path("o.wav")]);
    assert_eq!(code(&o), 0);
    assert!(stderr(&o).contains("Option 'x264-params' has not been used"), "{}", stderr(&o));
    // options that are used stay quiet
    let o = run(&["-hide_banner", "-y", "-i", &tone, "-compression_level", "5", &d.path("o.flac")]);
    assert_eq!(code(&o), 0);
    assert!(!stderr(&o).contains("has not been used"), "{}", stderr(&o));
}

#[test]
fn shortest_ends_every_stream_where_the_first_one_ends() {
    let d = Dir::new("shortest");
    let video = d.video();
    let tone = d.tone();
    // one second of audio: 25 of the 100 pictures stay, copied or encoded
    for codec in ["copy", "mjpeg"] {
        let out = d.path("o.mkv");
        let o = run(&[
            "-v",
            "error",
            "-y",
            "-i",
            &video,
            "-i",
            &tone,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            codec,
            "-c:a",
            "pcm_s16le",
            "-shortest",
            &out,
        ]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        assert_eq!(video_packets(&out).0, 25, "-c:v {codec}");
    }
}

#[test]
fn inexact_seek_and_unsupported_sample_format() {
    let d = Dir::new("misc");
    let video = d.video();
    // -noaccurate_seek: decoding starts where the seek lands (this file has a seek point
    // every second, so 1.0 for 1.3), -t counts from there, and of the frames in front of
    // zero one stays: ffmpeg writes 45 frames for this file, not 50
    let out = d.path("o.mkv");
    let o =
        run(&["-v", "error", "-y", "-noaccurate_seek", "-ss", "1.3", "-i", &video, "-t", "2", "-c:v", "mjpeg", &out]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(video_packets(&out).0, 45);
    // a sample format the encoder does not take is an error, not a silent substitution
    let tone = d.tone();
    let o = run(&["-v", "error", "-y", "-i", &tone, "-sample_fmt", "s32", &d.path("o.wav")]);
    assert_eq!(code(&o), 234, "{}", stderr(&o));
    assert!(stderr(&o).contains("Specified sample format s32 is not supported by the pcm_s16le encoder"));
    // a container without a default video codec takes the audio only
    let o = run(&["-v", "error", "-y", "-i", &video, "-i", &tone, &d.path("a.wav")]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
}

#[test]
fn bitexact_flags_rotation_and_guessed_layout() {
    let d = Dir::new("misc2");
    let tone = d.tone();
    // `-fflags +bitexact` keeps the muxer from naming itself, as `-bitexact` does
    for flag in [&["-fflags", "+bitexact"][..], &["-bitexact"][..], &[][..]] {
        let out = d.path("t.mov");
        let mut args = vec!["-y", "-v", "error", "-i", &tone, "-c", "copy"];
        args.extend_from_slice(flag);
        args.push(&out);
        assert_eq!(code(&run(&args)), 0);
        let o = Command::new(FFFPROBE)
            .args(["-v", "error", "-show_entries", "format_tags=encoder", "-of", "csv=p=0", &out])
            .output()
            .unwrap();
        assert_eq!(!stdout(&o).trim().is_empty(), flag.is_empty(), "{flag:?}: {}", stdout(&o));
    }
    // a WAV without a channel mask: ffmpeg says which layout it assumes, at warning level
    let o = run(&["-v", "warning", "-i", &tone, "-f", "null", "-"]);
    let e = stderr(&o);
    assert!(e.contains("[aist#0:0/pcm_s16le @ 0x") && e.contains("] Guessed Channel Layout: stereo"), "{e}");
    assert!(stderr(&run(&["-v", "error", "-i", &tone, "-f", "null", "-"])).is_empty());
    // `-display_rotation 90` in front of an input turns the decoded picture
    let video = d.video();
    let raw = d.path("r.yuv");
    let o = run(&[
        "-y",
        "-v",
        "error",
        "-display_rotation",
        "90",
        "-i",
        &video,
        "-frames:v",
        "1",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        &raw,
    ]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let o = Command::new(FFFPROBE)
        .args(["-v", "error", "-f", "rawvideo", "-pixel_format", "gray", "-video_size", "120x160"])
        .args(["-show_entries", "format=size", "-of", "csv=p=0", &raw])
        .output()
        .unwrap();
    assert_eq!(stdout(&o).trim(), (120 * 160).to_string());
    // a container that cannot take the stream: ffmpeg's line and status
    let o = run(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=d=1:s=64x64",
        "-pix_fmt",
        "rgb24",
        "-c:v",
        "rawvideo",
        &d.path("x.mkv"),
    ]);
    assert_eq!(code(&o), 234, "{}", stderr(&o));
    assert!(stderr(&o).contains("Could not write header (incorrect codec parameters ?): Invalid argument"));
    // demuxers are listed under ffmpeg's names
    let f = stdout(&run(&["-hide_banner", "-formats"]));
    assert!(f.contains(" D   mov,mp4,m4a,3gp,3g2,mj2 ") && f.contains(" D   matroska,webm "), "{f}");
}
