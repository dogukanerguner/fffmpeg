//! fffprobe against the system ffprobe on material the compatibility corpus has no input
//! for: HEVC in four containers, animated GIF, seeks in subtitle and raw AAC files.
//!
//! The files are made with the system ffmpeg; without an 8.1+ release of the 8 series (or without
//! its libx265 for the HEVC cases) the tests pass without checking anything.
use std::path::PathBuf;
use std::process::{Command, Stdio};

const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("probe-interop-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The tool is installed and is 8.1 or a later 8.x release: fffprobe prints the fields of
/// those, other releases have more or fewer of them (8.0 has no `view_ids_available`).
fn have(tool: &str) -> bool {
    let Ok(o) = Command::new(tool).arg("-version").stdin(Stdio::null()).stderr(Stdio::null()).output() else {
        return false;
    };
    let text = String::from_utf8_lossy(&o.stdout);
    let version = text.split_whitespace().nth(2).unwrap_or("").trim_start_matches('n');
    // 8.0 lacks `view_ids_available`, which 8.1 and fffprobe print
    let mut parts = version.split(['.', '-']).map(|p| p.parse::<u32>().ok());
    let usable = o.status.success() && parts.next() == Some(Some(8)) && parts.next().flatten().is_some_and(|m| m >= 1);
    if !usable {
        eprintln!("no {tool} 8.1 or later 8.x on this system ({version:?}): skipping the comparison");
    }
    usable
}

/// Runs the system ffmpeg in `d`; false when it cannot make the file (a missing encoder).
fn ffmpeg(d: &PathBuf, args: &[&str]) -> bool {
    Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-nostdin"])
        .args(args)
        .current_dir(d)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn probe(tool: &str, d: &PathBuf, args: &[&str]) -> (String, Option<i32>) {
    let o = Command::new(tool).args(args).current_dir(d).stdin(Stdio::null()).output().expect("probe runs");
    (String::from_utf8_lossy(&o.stdout).into_owned(), o.status.code())
}

/// Both tools print the same for every option set, on every file.
fn same(d: &PathBuf, files: &[&str], option_sets: &[&[&str]]) {
    for file in files {
        for options in option_sets {
            let mut args = vec!["-v", "error"];
            args.extend_from_slice(options);
            args.push(file);
            let theirs = probe("ffprobe", d, &args);
            let ours = probe(FFFPROBE, d, &args);
            if theirs != ours {
                let line = theirs.0.lines().zip(ours.0.lines()).position(|(a, b)| a != b);
                let at = line.unwrap_or(theirs.0.lines().count().min(ours.0.lines().count()));
                panic!(
                    "{file} {options:?}: differs at line {} (status {:?} / {:?})\n ffprobe: {:?}\nfffprobe: {:?}",
                    at + 1,
                    theirs.1,
                    ours.1,
                    theirs.0.lines().nth(at),
                    ours.0.lines().nth(at)
                );
            }
        }
    }
}

const EVERYTHING: &[&[&str]] = &[
    &["-show_format", "-show_streams"],
    &["-show_format", "-show_streams", "-of", "json"],
    &["-show_packets", "-of", "csv"],
    &["-show_frames", "-of", "csv"],
    &["-show_frames", "-skip_frame", "nokey", "-of", "compact"],
    &["-count_frames", "-count_packets", "-show_entries", "stream=nb_read_frames,nb_read_packets", "-of", "csv"],
];

#[test]
fn hevc_in_mp4_matroska_transport_and_raw() {
    if !have("ffmpeg") || !have("ffprobe") {
        return;
    }
    let d = dir("hevc");
    let made = ffmpeg(
        &d,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=d=2:s=320x180:r=25",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error",
            "-pix_fmt",
            "yuv420p",
            "a.mp4",
        ],
    );
    if !made {
        return;
    }
    assert!(ffmpeg(&d, &["-i", "a.mp4", "-c", "copy", "a.mkv"]));
    assert!(ffmpeg(&d, &["-i", "a.mp4", "-c", "copy", "a.ts"]));
    assert!(ffmpeg(&d, &["-i", "a.mp4", "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "a.hevc"]));
    same(&d, &["a.mp4", "a.mkv", "a.ts", "a.hevc"], EVERYTHING);
}

#[test]
fn hevc_ten_bit_hdr_and_444_with_a_cropped_size() {
    if !have("ffmpeg") || !have("ffprobe") {
        return;
    }
    let d = dir("hevc-hdr");
    let hdr = ffmpeg(
        &d,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=d=1:s=320x180:r=30",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-tag:v",
            "hvc1",
            "hdr.mp4",
        ],
    );
    if !hdr {
        return;
    }
    // 322x182 is not a multiple of the coding block: the picture is cropped; 4:3 pixels
    assert!(ffmpeg(
        &d,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=d=1:s=322x182:r=30",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error",
            "-pix_fmt",
            "yuv444p",
            "-color_range",
            "pc",
            "-vf",
            "setsar=4/3",
            "full.mp4",
        ],
    ));
    same(&d, &["hdr.mp4", "full.mp4"], EVERYTHING);
}

#[test]
fn gif_packets_are_cut_like_ffmpegs() {
    if !have("ffmpeg") || !have("ffprobe") {
        return;
    }
    let d = dir("gif");
    assert!(ffmpeg(&d, &["-f", "lavfi", "-i", "testsrc2=d=1:s=160x90:r=10", "a.gif"]));
    same(&d, &["a.gif"], EVERYTHING);
    same(&d, &["a.gif"], &[&["-show_packets", "-show_data_hash", "md5", "-of", "csv"]]);
}

#[test]
fn seeks_in_subtitles_raw_aac_and_y4m() {
    if !have("ffmpeg") || !have("ffprobe") {
        return;
    }
    let d = dir("seek");
    std::fs::write(
        d.join("a.srt"),
        "1\n00:00:00,500 --> 00:00:01,500\none\n\n2\n00:00:02,000 --> 00:00:03,200\ntwo\n\n3\n00:00:03,300 --> 00:00:03,900\nthree\n",
    )
    .unwrap();
    assert!(ffmpeg(&d, &["-f", "lavfi", "-i", "sine=d=3", "-c:a", "aac", "a.aac"]));
    assert!(ffmpeg(&d, &["-f", "lavfi", "-i", "testsrc2=d=1:s=64x48:r=25", "-pix_fmt", "yuv420p", "a.y4m"]));
    let at = |t: &'static str| -> Vec<&'static str> {
        vec!["-read_intervals", t, "-show_entries", "packet=pts_time", "-of", "csv"]
    };
    for t in ["0.4", "1.9", "2", "3.25", "3.4", "99", "0.54%+#2", "1.01%+#2", "1.02%+#2", "2.9%+#3", "3.5%+#3"] {
        let options = at(t);
        same(&d, &["a.srt", "a.aac", "a.y4m"], &[&options]);
    }
}

/// Pictures out of order that ffmpeg copied from MP4: AVI has no time stamps, and the stream is
/// written with a clock finer than its pictures, empty chunks between them.
#[test]
fn avi_with_reordered_pictures_from_mp4() {
    if !have("ffmpeg") {
        return;
    }
    let d = dir("avi-reordered");
    for (encoder, decoder) in [("libx264", "h264"), ("libx265", "hevc")] {
        let source = ["-f", "lavfi", "-i", "testsrc2=d=2:s=320x180:r=30", "-pix_fmt", "yuv420p", "-bf", "3"];
        if !ffmpeg(&d, &[&source[..], &["-c:v", encoder, "a.mp4"]].concat()) {
            eprintln!("no {encoder}: skipped");
            continue;
        }
        assert!(ffmpeg(&d, &["-i", "a.mp4", "-c", "copy", "a.avi"]));
        let frames = |tool: &str| {
            let args = ["-v", "error", "-nostdin", "-c:v", decoder, "-i", "a.avi", "-f", "framemd5", "-"];
            let o = Command::new(tool).args(args).current_dir(&d).output().expect("runs");
            let text = String::from_utf8_lossy(&o.stdout).into_owned();
            text.lines().filter(|l| !l.starts_with('#')).map(str::to_string).collect::<Vec<_>>()
        };
        let (ours, theirs) = (frames(env!("CARGO_BIN_EXE_fffmpeg")), frames("ffmpeg"));
        assert_eq!(theirs.len(), 60, "{encoder}");
        assert_eq!(ours, theirs, "{encoder}");
    }
}

/// Rates of raw streams, and what FLV and AVI say about H.264 and H.265.
#[test]
fn rates_and_field_orders() {
    if !have("ffmpeg") || !have("ffprobe") {
        return;
    }
    let d = dir("rates");
    let fields = "stream=codec_name,field_order,r_frame_rate,avg_frame_rate,time_base,bit_rate,has_b_frames";
    for (encoder, raw) in [("libx264", "h264"), ("libx265", "hevc")] {
        let source = ["-f", "lavfi", "-i", "testsrc2=d=1:s=320x180:r=30", "-pix_fmt", "yuv420p", "-c:v", encoder];
        if !ffmpeg(&d, &[&source[..], &["a.mp4"]].concat()) {
            eprintln!("no {encoder}: skipped");
            continue;
        }
        let names = [raw, "flv", "avi", "mkv"].map(|e| format!("{encoder}.{e}"));
        for n in &names {
            assert!(ffmpeg(&d, &["-i", "a.mp4", "-c", "copy", n]), "{n}");
        }
        let files: Vec<&str> = names.iter().map(String::as_str).collect();
        same(&d, &files, &[&["-show_entries", fields]]);
    }
}
