//! `-c:v smart` through the CLI: a frame-accurate cut of an H.264 stream that copies the
//! pictures it can and codes the ones at its ends anew.
//!
//! The system `ffmpeg` / `ffprobe` make the sources and judge the results: a cut must decode
//! there with `-xerror -err_detect explode` and not a word on stderr, hold exactly the pictures
//! between the two points, and the pictures that were copied must decode to the very samples
//! they decode to in the source.
//!
//! Everything skips (passes, with a note) when the build has no H.264 encoder of its own or
//! the system has no ffmpeg / ffprobe with libx264.
use std::path::PathBuf;
use std::process::{Command, Output};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");

fn stdout_of(bin: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(bin).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).into_owned())
}

fn ready() -> bool {
    let has = |bin: &str, name: &str| {
        stdout_of(bin, &["-hide_banner", "-encoders"])
            .is_some_and(|t| t.lines().any(|l| l.split_whitespace().any(|w| w == name)))
    };
    if !has(FFFMPEG, "libfffh264") {
        eprintln!("this build has no libfffh264 encoder: skipping");
        return false;
    }
    if !has("ffmpeg", "libx264") || stdout_of("ffprobe", &["-version"]).is_none() {
        eprintln!("no system ffmpeg with libx264 / ffprobe: skipping");
        return false;
    }
    true
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-smart-{}-{}", name, std::process::id()));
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

fn ffmpeg(args: &[&str]) -> Output {
    let mut a = vec!["-hide_banner", "-v", "error", "-y", "-nostdin"];
    a.extend_from_slice(args);
    ok("ffmpeg", &a)
}

/// 120 pictures of 25 per second, 192x108, with a tone if `audio`; `video` are libx264's options.
fn source(d: &Dir, name: &str, video: &[&str], audio: bool) -> String {
    let path = d.path(name);
    let mut a = vec!["-f", "lavfi", "-i", "testsrc2=s=192x108:r=25:d=4.8"];
    if audio {
        a.extend_from_slice(&["-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000:d=4.8"]);
    }
    a.extend_from_slice(&["-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p"]);
    a.extend_from_slice(video);
    if audio {
        a.extend_from_slice(&["-c:a", "aac", "-b:a", "64k"]);
    }
    a.push(&path);
    ffmpeg(&a);
    path
}

/// Presentation time and MD5 of every picture, in presentation order, as ffmpeg decodes
/// the file; ffmpeg must have nothing to say about it.
fn pictures(file: &str) -> Vec<(f64, String)> {
    let o = run(
        "ffmpeg",
        &[
            "-v",
            "warning",
            "-nostdin",
            "-xerror",
            "-err_detect",
            "explode",
            "-copyts",
            "-i",
            file,
            "-map",
            "0:v:0",
            // (times as the file has them, not in steps of the frame rate)
            "-enc_time_base",
            "demux",
            "-f",
            "framemd5",
            "-",
        ],
    );
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success() && err.trim().is_empty(), "ffmpeg on {file}: {err}");
    let text = String::from_utf8_lossy(&o.stdout);
    let tb = text
        .lines()
        .find_map(|l| l.strip_prefix("#tb 0: "))
        .map(|t| {
            let (n, d) = t.trim().split_once('/').unwrap();
            n.parse::<f64>().unwrap() / d.parse::<f64>().unwrap()
        })
        .unwrap();
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            (f[2].parse::<f64>().unwrap() * tb, f[5].to_string())
        })
        .collect()
}

/// The same with our own decoder.
fn own_pictures(file: &str) -> Vec<String> {
    let o = ok(FFFMPEG, &["-v", "error", "-i", file, "-map", "0:v:0", "-f", "framemd5", "-"]);
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| l.rsplit(',').next().unwrap().trim().to_string())
        .collect()
}

/// Cut `[ss, to)` out of `src` and check the result. Returns how many pictures are the source's
/// own (bit for bit) and how many were coded anew.
fn cut(d: &Dir, src: &str, ss: f64, to: f64, out: &str) -> (usize, usize) {
    let out = d.path(out);
    let (ss_s, to_s) = (format!("{ss:.6}"), format!("{to:.6}"));
    let o = ok(
        FFFMPEG,
        &["-hide_banner", "-y", "-ss", &ss_s, "-to", &to_s, "-i", src, "-c:v", "smart", "-c:a", "copy", &out],
    );
    let log = String::from_utf8_lossy(&o.stderr).into_owned();
    let all = pictures(src);
    let got = pictures(&out);
    // what an accurate cut keeps: from the first picture at or behind the start, for the length
    let first = all.iter().position(|p| p.0 + 1e-7 >= ss).expect("a picture behind the start");
    let from = all[first].0;
    let want: Vec<&(f64, String)> = all[first..].iter().filter(|p| p.0 - from + 1e-7 < to - ss).collect();
    assert_eq!(got.len(), want.len(), "{src} {ss}..{to}: number of pictures\n{log}");
    let mut same = 0;
    // (copied sound begins at the keyframe in front; Matroska has nothing that hides it, as from ffmpeg)
    let late = if out.ends_with(".mkv") { got[0].0 - (want[0].0 - ss) } else { 0.0 };
    for (g, w) in got.iter().zip(&want) {
        let at = w.0 - ss + late;
        assert!((g.0 - at).abs() < 6e-4, "{src} {ss}..{to}: a picture at {} should be at {at}", g.0);
        same += (g.1 == w.1) as usize;
    }
    assert_eq!(
        own_pictures(&out),
        got.iter().map(|g| g.1.clone()).collect::<Vec<_>>(),
        "{src} {ss}..{to}: our decoder"
    );
    // what it says it did is what happened
    let line = log.lines().find(|l| l.contains("smart cut:")).unwrap_or_else(|| panic!("no summary:\n{log}"));
    let said: Vec<usize> = line
        .split("smart cut:")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .filter_map(|w| w.trim_start_matches('(').parse::<usize>().ok())
        .collect();
    assert_eq!(said[0], same, "{src} {ss}..{to}: pictures copied\n{line}");
    assert_eq!(said[0] + said[2], got.len(), "{src} {ss}..{to}: {line}");
    (same, got.len() - same)
}

#[test]
fn cut_copies_whole_groups_and_codes_the_ends() {
    if !ready() {
        return;
    }
    let d = Dir::new("groups");
    // a keyframe every 24 pictures: at 0, 0.96, 1.92, 2.88, 3.84 s
    for (name, opts) in [
        ("plain.mp4", &["-bf", "0", "-g", "24", "-sc_threshold", "0"][..]),
        ("b.mp4", &["-bf", "3", "-g", "24", "-sc_threshold", "0"][..]),
        ("cavlc.mp4", &["-profile:v", "baseline", "-g", "24", "-sc_threshold", "0"][..]),
    ] {
        let src = source(&d, name, opts, false);
        // from a keyframe to a keyframe: nothing is coded anew
        assert_eq!(cut(&d, &src, 0.96, 2.88, "out-a.mp4"), (48, 0), "{name}");
        // one picture behind a keyframe: the 23 pictures up to the next one are coded anew
        let (same, new) = cut(&d, &src, 1.0, 2.88, "out-b.mp4");
        assert_eq!((same, new), (24, 23), "{name}");
        // one picture in front of a keyframe: one picture is coded anew
        assert_eq!(cut(&d, &src, 0.92, 2.88, "out-c.mp4"), (48, 1), "{name}");
        // the end inside a group: without B pictures the packets in front of it are copied
        let (same, new) = cut(&d, &src, 0.96, 3.4, "out-d.mp4");
        assert_eq!(same + new, 61, "{name}");
        if name != "b.mp4" {
            assert_eq!(new, 0, "{name}");
        } else {
            assert!(new <= 3, "{name}: {new} pictures coded anew at the end");
        }
        // no IDR picture inside: everything is coded anew
        let (same, new) = cut(&d, &src, 1.2, 1.8, "out-e.mp4");
        assert_eq!((same, new), (0, 15), "{name}");
        // into Matroska
        let (same, new) = cut(&d, &src, 0.5, 4.0, "out-f.mkv");
        assert_eq!(same + new, 88, "{name}");
        assert!((73..=77).contains(&same), "{name}: {same} pictures copied");
    }
}

#[test]
fn open_groups_are_coded_anew() {
    if !ready() {
        return;
    }
    let d = Dir::new("open");
    let src =
        source(&d, "open.mp4", &["-bf", "3", "-g", "24", "-sc_threshold", "0", "-x264-params", "open-gop=1"], false);
    // the keyframes behind the first are no IDR pictures: no copy starts at them
    let (same, new) = cut(&d, &src, 1.0, 3.0, "a.mp4");
    assert_eq!((same, new), (0, 50));
}

#[test]
fn audio_stays_where_it_is() {
    if !ready() {
        return;
    }
    let d = Dir::new("audio");
    let src = source(&d, "av.mp4", &["-bf", "2", "-g", "24", "-sc_threshold", "0"], true);
    let out = d.path("cut.mp4");
    cut(&d, &src, 1.3, 4.1, "cut.mp4");
    // ffmpeg's accurate cut of the same part: the audio packets are the same ones at the same times
    let reference = d.path("ref.mp4");
    ffmpeg(&[
        "-ss",
        "1.3",
        "-to",
        "4.1",
        "-i",
        &src,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "copy",
        &reference,
    ]);
    let audio = |f: &str| {
        let o = ok(
            "ffprobe",
            &[
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "packet=pts,size:stream=start_time",
                "-of",
                "csv=p=0",
                f,
            ],
        );
        String::from_utf8_lossy(&o.stdout).into_owned()
    };
    assert_eq!(audio(&out), audio(&reference));
}

#[test]
fn other_streams_and_options_are_refused() {
    if !ready() {
        return;
    }
    let d = Dir::new("refuse");
    let src = d.path("m.mkv");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=1", "-c:v", "mpeg4", &src]);
    let out = d.path("o.mkv");
    let o = run(FFFMPEG, &["-hide_banner", "-y", "-ss", "0.3", "-i", &src, "-c:v", "smart", &out]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("-c:v smart"), "{}", String::from_utf8_lossy(&o.stderr));
    let o = run(FFFMPEG, &["-hide_banner", "-y", "-i", &src, "-vf", "hflip", "-c:v", "smart", &out]);
    assert!(!o.status.success());
}

/// The frames ffprobe sees say the same about their colours, whoever coded them.
#[test]
fn new_pictures_are_described_like_the_copied_ones() {
    if !ready() {
        return;
    }
    let d = Dir::new("colour");
    let opts = "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off:chromaloc=2";
    let src =
        source(&d, "c.mp4", &["-g", "24", "-sc_threshold", "0", "-vf", "setsar=4/3", "-x264-params", opts], false);
    let (same, new) = cut(&d, &src, 1.0, 2.88, "o.mp4");
    assert_eq!((same, new), (24, 23));
    let entries = "frame=color_range,color_space,color_primaries,color_transfer,chroma_location,sample_aspect_ratio";
    let o = ok("ffprobe", &["-v", "error", "-show_entries", entries, "-of", "csv=p=0", &d.path("o.mp4")]);
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    let mut kinds: Vec<&str> = text.lines().filter(|l| !l.is_empty()).map(|l| l.trim_end_matches(',')).collect();
    kinds.dedup();
    assert_eq!(kinds.len(), 1, "{kinds:?}");
    assert!(kinds[0].contains("bt709") && kinds[0].contains("4:3"), "{kinds:?}");
}

/// A decoder that looks for parameter sets in the stream finds them where the encoder changes.
#[test]
fn sets_are_in_the_stream_where_the_encoder_changes() {
    if !ready() {
        return;
    }
    let d = Dir::new("sets");
    let src = source(&d, "s.mp4", &["-bf", "0", "-g", "24", "-sc_threshold", "0"], false);
    assert_eq!(cut(&d, &src, 1.0, 3.84, "o.mp4"), (48, 23));
    let data = std::fs::read(d.path("o.mp4")).unwrap();
    let probe = ok(
        "ffprobe",
        &["-v", "error", "-select_streams", "v", "-show_entries", "packet=pos", "-of", "csv=p=0", &d.path("o.mp4")],
    );
    let first_nal: Vec<u8> = String::from_utf8_lossy(&probe.stdout)
        .lines()
        .filter_map(|l| l.trim_end_matches(',').parse::<usize>().ok())
        .map(|pos| data[pos + 4] & 0x1f)
        .collect();
    let with_sets: Vec<usize> = (0..first_nal.len()).filter(|&i| first_nal[i] == 7).collect();
    // the first new picture, and the first one of the source behind them; not the next group
    assert_eq!(with_sets, [0, 23], "{first_nal:?}");
}

#[test]
fn a_transport_stream_is_cut_as_exactly() {
    if !ready() {
        return;
    }
    let d = Dir::new("ts");
    let src = source(&d, "a.mp4", &["-bf", "2", "-g", "24", "-sc_threshold", "0"], false);
    let ts = d.path("a.ts");
    ffmpeg(&["-i", &src, "-c", "copy", &ts]);
    let all = pictures(&src);
    for (out, k) in [("o.mp4", 30), ("o.ts", 31)] {
        let out = d.path(out);
        let ss = format!("{:.3}", k as f64 * 0.04 - 0.01);
        ok(FFFMPEG, &["-v", "error", "-y", "-ss", &ss, "-t", "2", "-i", &ts, "-c:v", "smart", &out]);
        let got = pictures(&out);
        assert_eq!(got.len(), 50, "{out}");
        // copied from the IDR picture at 48 on
        let same: Vec<usize> = (0..50).filter(|&i| got[i].1 == all[k + i].1).collect();
        assert_eq!(same.first(), Some(&(48 - k)), "{out}");
        assert!(same.len() >= 24, "{out}: {} copied", same.len());
    }
}

#[test]
fn intra_refresh_is_refused_where_it_cannot_be_decoded() {
    if !ready() {
        return;
    }
    let d = Dir::new("refresh");
    let src = source(&d, "r.mp4", &["-g", "24", "-x264-params", "intra-refresh=1"], false);
    let out = d.path("o.mp4");
    let o = run(FFFMPEG, &["-hide_banner", "-y", "-ss", "2.5", "-i", &src, "-c:v", "smart", &out]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("intra refresh"), "{}", String::from_utf8_lossy(&o.stderr));
    // decoded from the beginning it is fine
    ok(FFFMPEG, &["-v", "error", "-y", "-i", &src, "-ss", "2.5", "-t", "1", "-c:v", "smart", &out]);
    assert_eq!(pictures(&out).len(), 25);
}

/// With access unit delimiters, the first group of a transport stream has its sets where a decoder finds them.
#[test]
fn delimiters_and_sets_are_in_order_in_a_transport_stream() {
    if !ready() {
        return;
    }
    let d = Dir::new("aud");
    let src = source(&d, "a.mp4", &["-g", "24", "-sc_threshold", "0", "-x264-params", "aud=1"], false);
    let out = d.path("o.ts");
    ok(FFFMPEG, &["-v", "error", "-y", "-ss", "0.96", "-t", "2", "-i", &src, "-c:v", "smart", &out]);
    let (got, all) = (pictures(&out), pictures(&src));
    assert_eq!(got.len(), 50);
    assert!((0..48).all(|i| got[i].1 == all[24 + i].1));
}

/// The end of an output cut does not depend on where its first picture lies.
#[test]
fn a_cut_behind_the_input_ends_at_its_time() {
    if !ready() {
        return;
    }
    let d = Dir::new("outcut");
    let src = source(&d, "a.mp4", &["-bf", "2", "-g", "24", "-sc_threshold", "0"], false);
    let out = d.path("o.mp4");
    // pictures every 0.04 s: 1.72 to 2.96, and for the last one the time is counted from 0.7 s
    for (before, behind, n) in [
        (&[][..], &["-ss", "1.7", "-to", "3"][..], 32),
        (&[], &["-ss", "1.72", "-t", "1.28"], 32),
        (&["-ss", "0.7"], &["-ss", "1", "-t", "1.3"], 32),
    ] {
        let mut a = vec!["-v", "error", "-y"];
        a.extend_from_slice(before);
        a.extend_from_slice(&["-i", &src]);
        a.extend_from_slice(behind);
        a.extend_from_slice(&["-c:v", "smart", &out]);
        ok(FFFMPEG, &a);
        assert_eq!(pictures(&out).len(), n, "{before:?} {behind:?}");
    }
}

/// Entries of several encoders, whose sets have the same numbers, become one stream.
#[test]
fn lists_are_joined_into_one_stream() {
    if !ready() {
        return;
    }
    let d = Dir::new("join");
    let a = source(&d, "a.mp4", &["-bf", "3", "-g", "24", "-sc_threshold", "0"], true);
    let b = source(&d, "b.mp4", &["-bf", "0", "-g", "24", "-sc_threshold", "0", "-refs", "1", "-qp", "27"], true);
    let c = source(&d, "c.mp4", &["-profile:v", "baseline", "-g", "24", "-sc_threshold", "0"], true);
    let list = d.path("l.txt");
    // keyframes every 0.96 s: parts that begin and end on them, and parts that do not
    let parts = [(&a, 0.96, 2.88), (&b, 1.0, 2.88), (&c, 0.96, 3.0), (&a, 0.52, 2.0)];
    let text: String = parts
        .iter()
        .map(|(f, from, to)| {
            let name = std::path::Path::new(f).file_name().unwrap().to_string_lossy().into_owned();
            format!("file {name}\ninpoint {from}\noutpoint {to}\n")
        })
        .collect();
    std::fs::write(&list, text).unwrap();
    for out in ["o.mp4", "o.mkv", "o.ts"] {
        let out = d.path(out);
        ok(FFFMPEG, &["-v", "error", "-y", "-f", "concat", "-i", &list, "-c:v", "smart", "-c:a", "copy", &out]);
        let got = pictures(&out);
        let mut at = 0;
        for (n, (f, from, to)) in parts.iter().enumerate() {
            let want: Vec<_> = pictures(f).into_iter().filter(|p| p.0 + 1e-7 >= *from && p.0 + 1e-7 < *to).collect();
            let same = want.iter().zip(&got[at..]).filter(|(w, g)| w.1 == g.1).count();
            // the first and the third part hold whole groups, but for their ends
            assert!(same >= [48, 24, 48, 24][n], "{out}: part {n}: {same} of {} are the source's", want.len());
            at += want.len();
        }
        assert_eq!(got.len(), at, "{out}");
        assert!(got.windows(2).all(|w| (w[1].0 - w[0].0 - 0.04).abs() < 2e-3), "{out}: steps of a picture");
        assert_eq!(own_pictures(&out), got.iter().map(|g| g.1.clone()).collect::<Vec<_>>(), "{out}: our decoder");
    }
}

#[test]
fn lists_that_cannot_be_one_stream_are_refused() {
    if !ready() {
        return;
    }
    let d = Dir::new("joinrefuse");
    source(&d, "a.mp4", &["-g", "24"], false);
    source(&d, "small.mp4", &["-g", "24", "-vf", "scale=96:54"], false);
    source(&d, "deep.mp4", &["-g", "24", "-pix_fmt", "yuv420p10le"], false);
    let (list, out) = (d.path("l.txt"), d.path("o.mp4"));
    for other in ["small.mp4", "deep.mp4"] {
        std::fs::write(&list, format!("file a.mp4\nfile {other}\n")).unwrap();
        let o = run(FFFMPEG, &["-hide_banner", "-y", "-f", "concat", "-i", &list, "-c:v", "smart", &out]);
        let err = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(!o.status.success() && err.contains(other), "{err}");
        assert!(!std::path::Path::new(&out).exists(), "nothing is written");
    }
    std::fs::write(&list, "file a.mp4\nfile a.mp4\n").unwrap();
    let o = run(FFFMPEG, &["-hide_banner", "-y", "-f", "concat", "-i", &list, "-t", "3", "-c:v", "smart", &out]);
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("concat"));
}

/// Only the groups a filter reaches into are coded anew, from its first picture on.
#[test]
fn filters_on_a_part_of_the_time_leave_the_rest() {
    if !ready() {
        return;
    }
    let d = Dir::new("range");
    let src = source(&d, "a.mp4", &["-bf", "3", "-g", "24", "-sc_threshold", "0"], false);
    let all = pictures(&src);
    let (out, reference) = (d.path("o.mp4"), d.path("r.mkv"));
    let logo = "color=red:s=16x16:d=3[l];[in][l]overlay=8:8:enable='between(t,1.2,1.5)'[out]";
    // (filter, pictures it changes, pictures up to the end of the groups it reaches into)
    for (filter, on, group) in [
        ("negate=enable='between(t,1.2,1.5)'", 30..38, 30..48),
        (logo, 30..38, 30..48),
        ("fade=out:st=4:d=0.8", 100..120, 100..120),
        ("negate=enable='gt(t,100)'", 0..0, 0..0),
    ] {
        ok(FFFMPEG, &["-v", "error", "-y", "-i", &src, "-c:v", "smart", "-vf", filter, &out]);
        ffmpeg(&[
            "-i",
            &src,
            "-vf",
            &format!("{filter},format=yuv420p").replace("[out],format=yuv420p", ""),
            "-c:v",
            "ffv1",
            &reference,
        ]);
        let got = pictures(&out);
        assert_eq!(got.len(), 120, "{filter}");
        for (i, (g, w)) in got.iter().zip(&all).enumerate() {
            assert!((g.0 - w.0).abs() < 6e-4, "{filter}: time of picture {i}");
            // (up to three B pictures in front of the first changed one may be coded anew)
            if i + 3 < group.start || i >= group.end {
                assert_eq!(g.1, w.1, "{filter}: picture {i} is the source's");
            }
        }
        let o = ok(
            "ffmpeg",
            &[
                "-v",
                "error",
                "-i",
                &out,
                "-i",
                &reference,
                "-lavfi",
                "[0:v]settb=1/25,setpts=N[a];[1:v]settb=1/25,setpts=N[b];[a][b]psnr=stats_file=-",
                "-f",
                "null",
                "-",
            ],
        );
        let text = String::from_utf8_lossy(&o.stdout).into_owned();
        let worst = text
            .lines()
            .filter_map(|l| l.split("psnr_avg:").nth(1)?.split_whitespace().next()?.parse::<f64>().ok())
            .fold(f64::INFINITY, f64::min);
        assert_eq!(text.lines().count(), 120, "{filter}");
        assert!(worst > 36.0, "{filter} (on at {on:?}): {worst} dB");
    }
    // a source without an end does not keep the pictures back
    let endless = "color=red:s=16x16[l];[in][l]overlay=8:8:enable='between(t,1.2,1.5)'[out]";
    ok(FFFMPEG, &["-v", "error", "-y", "-i", &src, "-c:v", "smart", "-vf", endless, &out]);
    assert_eq!(pictures(&out).len(), 120);
    for filter in ["hflip", "scale=96:54", "tmix=enable='lt(t,1)'", "negate=enable='lt(n,5)'"] {
        let gone = d.path("no.mp4");
        let o = run(FFFMPEG, &["-hide_banner", "-y", "-i", &src, "-c:v", "smart", "-vf", filter, &gone]);
        assert!(!o.status.success() && !std::path::Path::new(&gone).exists(), "{filter}");
    }
}

/// Take the VUI out of the SPS in the record of an MP4 file (Main profile): the stream then says nothing
/// about how many pictures wait for others, as VideoToolbox's do not.
fn without_vui(file: &str) {
    let mut d = std::fs::read(file).unwrap();
    let at = d.windows(4).position(|w| w == b"avcC").unwrap() + 4 + 6;
    let len = u16::from_be_bytes([d[at], d[at + 1]]) as usize;
    let sps = &mut d[at + 2..at + 2 + len];
    let bits: Vec<bool> = sps.iter().flat_map(|b| (0..8).map(move |i| b >> (7 - i) & 1 == 1)).collect();
    let mut p = 32; // header, profile, constraints, level
    let ue = |p: &mut usize| {
        let zeros = bits[*p..].iter().take_while(|b| !**b).count();
        let v = bits[*p + zeros..*p + 2 * zeros + 1].iter().fold(0usize, |v, b| v << 1 | *b as usize) - 1;
        *p += 2 * zeros + 1;
        v
    };
    ue(&mut p);
    ue(&mut p);
    assert_eq!(ue(&mut p), 0, "picture order count type");
    (0..2).for_each(|_| _ = ue(&mut p));
    p += 1;
    (0..2).for_each(|_| _ = ue(&mut p));
    assert!(bits[p]);
    p += 2;
    p += 1;
    if bits[p - 1] {
        (0..4).for_each(|_| _ = ue(&mut p));
    }
    assert!(bits[p], "the VUI is there");
    // no VUI, stop bit, zeros
    for i in p..len * 8 {
        let mask = 0x80u8 >> (i % 8);
        sps[i / 8] = if i == p + 1 { sps[i / 8] | mask } else { sps[i / 8] & !mask };
    }
    std::fs::write(file, d).unwrap();
}

#[test]
fn a_source_that_does_not_say_its_reorder_depth_loses_no_pictures() {
    if !ready() {
        return;
    }
    let d = Dir::new("silent");
    // order count type 0 without a B picture, and with them
    for (name, bias) in [("p.mp4", "bframes=1:b-bias=-100"), ("b.mp4", "bframes=3")] {
        let src = source(&d, name, &["-profile:v", "main", "-g", "24", "-x264-params", bias], false);
        without_vui(&src);
        let all = pictures(&src);
        assert_eq!(all.len(), 120);
        // with copies first, in the middle and last, and with new pictures first
        for (ss, t) in [("0", 120), ("0.4", 110)] {
            for on in ["lt(t,0.3)", "between(t,1.2,1.5)", "gt(t,3.9)", "between(t,1.2,1.3)+between(t,3,3.1)"] {
                let out = d.path("o.mp4");
                let filter = format!("negate=enable='{on}'");
                ok(FFFMPEG, &["-v", "error", "-y", "-ss", ss, "-i", &src, "-c:v", "smart", "-vf", &filter, &out]);
                let got = pictures(&out);
                assert_eq!(got.len(), t, "{name} from {ss}, {on}");
                assert_eq!(own_pictures(&out), got.iter().map(|g| g.1.clone()).collect::<Vec<_>>(), "{name} {on}");
            }
        }
        // copies first, new pictures at the tail
        cut(&d, &src, 0.0, 3.6, "tail.mp4");
        cut(&d, &src, 0.96, 4.44, "tail.mp4");
        // joined with itself, copies first
        let (list, out) = (d.path("l.txt"), d.path("l.mp4"));
        std::fs::write(&list, format!("file '{src}'\noutpoint 3.6\nfile '{src}'\ninpoint 0.4\n")).unwrap();
        ok(FFFMPEG, &["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", &list, "-c:v", "smart", &out]);
        let got = pictures(&out);
        assert_eq!(got.len(), 90 + 110, "{name}: joined");
        assert_eq!(own_pictures(&out), got.into_iter().map(|g| g.1).collect::<Vec<_>>(), "{name}: joined");
    }
}

#[test]
fn a_plain_list_keeps_the_parameter_sets_of_every_file() {
    if !ready() {
        return;
    }
    let d = Dir::new("plain-list");
    let a = source(&d, "a.mp4", &["-bf", "0", "-g", "24"], false);
    let b = source(&d, "b.mp4", &["-bf", "2", "-g", "24", "-refs", "4", "-x264-params", "weightp=0:cabac=0"], false);
    // (keyframes that are not IDR pictures)
    let o = source(&d, "open.mp4", &["-bf", "2", "-g", "24", "-refs", "3", "-x264-params", "open-gop=1"], false);
    let ts = d.path("b.ts");
    ffmpeg(&["-i", &b, "-c", "copy", &ts]);
    let md5 = |f: &str| pictures(f).into_iter().map(|p| p.1).collect::<Vec<_>>();
    let packets = |f: &str| {
        let a = ["-v", "error", "-show_packets", "-show_data_hash", "md5", "-show_entries", "packet=data_hash", f];
        String::from_utf8_lossy(&ok("ffprobe", &a).stdout).into_owned()
    };
    let list = d.path("list.txt");
    for files in [[&a, &b, &a], [&b, &a, &b], [&a, &a, &a], [&a, &ts, &a], [&ts, &a, &b], [&a, &o, &a]] {
        let text: String = files.iter().map(|f| format!("file '{f}'\n")).collect();
        std::fs::write(&list, text).unwrap();
        let want: Vec<String> = files.iter().flat_map(|f| md5(f)).collect();
        let decoded = d.path("d.mkv");
        let input = ["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", &list];
        ok(FFFMPEG, &[&input[..], &["-fps_mode", "passthrough", "-c:v", "ffv1", &decoded]].concat());
        assert_eq!(md5(&decoded), want, "decoded: {files:?}");
        for ext in ["mp4", "mkv", "ts"] {
            let (out, theirs) = (d.path(&format!("o.{ext}")), d.path(&format!("t.{ext}")));
            ok(FFFMPEG, &[&input[..], &["-c", "copy", &out]].concat());
            assert_eq!(md5(&out), want, "{ext}: {files:?}");
            // (in a transport stream ours repeats the sets at every keyframe, not only at IDR pictures)
            if !files.contains(&&ts) && !(ext == "ts" && files.contains(&&o)) {
                ffmpeg(&[&input[3..], &["-c", "copy", &theirs]].concat());
                assert_eq!(packets(&out), packets(&theirs), "{ext}: {files:?}: ffmpeg's packets");
            }
        }
    }
}

// ---------------------------------------------------------------------------- H.265

fn ready_hevc() -> bool {
    let has = |bin: &str, name: &str| {
        stdout_of(bin, &["-hide_banner", "-encoders"])
            .is_some_and(|t| t.lines().any(|l| l.split_whitespace().any(|w| w == name)))
    };
    let all = has(FFFMPEG, "libfffh265") && has("ffmpeg", "libx265") && stdout_of("ffprobe", &["-version"]).is_some();
    if !all {
        eprintln!("no libfffh265, or no system ffmpeg with libx265: skipping");
    }
    all
}

/// As [`source`], by libx265 with these parameters.
fn source265(d: &Dir, name: &str, format: &str, params: &str) -> String {
    let path = d.path(name);
    let params = format!("log-level=error:keyint=24:min-keyint=24:scenecut=0:{params}");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=192x108:r=25:d=4.8",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:sample_rate=48000:d=4.8",
        "-c:v",
        "libx265",
        "-preset",
        "ultrafast",
        "-crf",
        "24",
        "-pix_fmt",
        format,
        "-x265-params",
        &params,
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        &path,
    ]);
    path
}

/// NAL units of the video stream of a file.
fn units(d: &Dir, file: &str) -> Vec<Vec<u8>> {
    let raw = d.path("units.h265");
    ffmpeg(&["-i", file, "-map", "0:v:0", "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", &raw]);
    let data = std::fs::read(&raw).unwrap();
    fffmpeg::core::h26x::annexb_nals(&data).into_iter().map(<[u8]>::to_vec).collect()
}

fn unit_type(nal: &[u8]) -> u8 {
    nal[0] >> 1 & 63
}

#[test]
fn h265_groups_are_copied_open_and_closed() {
    if !ready_hevc() {
        return;
    }
    let d = Dir::new("hevc");
    for (name, format, params, leading) in [
        ("plain.mp4", "yuv420p", "bframes=0:open-gop=0", 0),
        ("closed.mp4", "yuv420p", "bframes=3:open-gop=0", 0),
        ("open.mp4", "yuv420p", "bframes=3:open-gop=1:b-adapt=0", 3),
        ("open.mkv", "yuv420p", "bframes=3:open-gop=1:b-adapt=0", 3),
        ("flat.mp4", "yuv420p", "bframes=2:open-gop=1:b-adapt=0:b-pyramid=0", 3),
        ("radl.mp4", "yuv420p", "bframes=3:open-gop=0:radl=2:b-adapt=0", 3),
        ("ten.mp4", "yuv420p10le", "bframes=3:open-gop=1:b-adapt=0", 3),
        ("layers.mp4", "yuv420p", "bframes=3:open-gop=1:b-adapt=0:temporal-layers=3", 3),
    ] {
        let src = source265(&d, name, format, params);
        let ext = name.rsplit('.').next().unwrap();
        // from a keyframe to a keyframe: at most the pictures shown just before the last one are coded anew
        let (same, new) = cut(&d, &src, 0.96, 2.88, &format!("a.{ext}"));
        assert!(same + new == 48 && new <= leading, "{name}: {same} copied, {new} coded anew");
        // one picture behind a keyframe
        let (same, new) = cut(&d, &src, 1.0, 2.88, &format!("b.{ext}"));
        assert!(same + new == 47 && new <= 23 + leading, "{name}: {same} copied, {new} coded anew");
        // the end inside a group
        let (same, new) = cut(&d, &src, 0.92, 3.4, &format!("c.{ext}"));
        assert!(same + new == 62 && new <= 8, "{name}: {same} copied, {new} coded anew");
        // inside one group, and everything
        assert_eq!(cut(&d, &src, 1.2, 1.8, &format!("d.{ext}")), (0, 15), "{name}");
        assert_eq!(cut(&d, &src, 0.0, 4.8, &format!("e.{ext}")), (120, 0), "{name}");
    }
}

/// The sets say the same but for what an encoder does, and a CRA picture behind new pictures says that
/// it does not go on from them.
#[test]
fn h265_seams_are_what_decoders_want() {
    if !ready_hevc() {
        return;
    }
    let d = Dir::new("hevc-seams");
    let src = source265(&d, "s.mp4", "yuv420p", "bframes=3:open-gop=1:b-adapt=0:min-cu-size=16");
    cut(&d, &src, 1.0, 4.0, "o.mp4");
    let units = units(&d, &d.path("o.mp4"));
    let keys: Vec<u8> = units.iter().map(|n| unit_type(n)).filter(|t| (16..24).contains(t)).collect();
    assert_eq!(keys.iter().filter(|t| **t == 18).count(), 1, "{keys:?}");
    assert!(matches!(keys[0], 19 | 20) && keys[1] == 18, "{keys:?}");
    let sets: Vec<_> =
        units.iter().filter(|n| unit_type(n) == 33).map(|n| fffmpeg::core::h26x::unescape_rbsp(&n[2..])).collect();
    assert!(sets.len() >= 2);
    let (a, b) = (&sets[0], sets.iter().find(|s| **s != sets[0]).expect("two kinds of sets"));
    // sub-layers, profile, tier and level
    assert_eq!((a[0] & 15, &a[1..13]), (b[0] & 15, &b[1..13]));
}

#[test]
fn h265_new_pictures_are_described_like_the_copied_ones() {
    if !ready_hevc() {
        return;
    }
    let d = Dir::new("hevc-hdr");
    let src = source265(
        &d,
        "h.mp4",
        "yuv420p10le",
        "hdr10=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:chromaloc=2:sar=4:max-cll=1000,400:\
         master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)",
    );
    let (same, new) = cut(&d, &src, 1.0, 3.3, "o.mp4");
    assert!(same > 20 && new > 20);
    let entries = "frame=color_range,color_space,color_primaries,color_transfer,chroma_location,sample_aspect_ratio:\
                   side_data=red_x,white_point_y,min_luminance,max_luminance,max_content,max_average";
    let o = ok(
        "ffprobe",
        &["-v", "error", "-select_streams", "v", "-show_entries", entries, "-of", "json=c=1", &d.path("o.mp4")],
    );
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    let count = |t: &str| text.matches(t).count();
    for t in ["smpte2084", "\"bt2020nc\"", "\"max_content\": 1000", "\"red_x\": \"34000/50000\"", "topleft"] {
        assert_eq!(count(t), same + new, "{t}\n{text}");
    }
}

/// Closed captions and the metadata of Dolby Vision belong to single pictures: new ones have those of
/// the pictures they are made from. A second layer cannot be made anew.
#[test]
fn h265_what_belongs_to_a_picture_stays_with_it() {
    if !ready_hevc() {
        return;
    }
    let d = Dir::new("hevc-beside");
    let plain = source265(&d, "p.mp4", "yuv420p", "bframes=0:open-gop=0");
    let with = |name: &str, layer: bool| {
        let mut raw = Vec::new();
        let mut put = |nal: &[u8]| {
            raw.extend_from_slice(&[0, 0, 0, 1]);
            raw.extend_from_slice(nal);
        };
        let mut n = 0u8;
        for nal in units(&d, &plain) {
            let slice = unit_type(&nal) < 32;
            if slice {
                n += 1;
                put(&[78, 1, 4, 4, 0xb5, 0x80 | n >> 4, 0x80 | n & 15, 9, 0x80]);
            }
            put(&nal);
            if slice {
                put(&[62 << 1, 1, 0x19, 0x80 | n >> 4, 0x80 | n & 15, 0x80]);
                if layer {
                    put(&[63 << 1, 1, 0x19, 0x80 | n >> 4, 0x80 | n & 15, 0x80]);
                }
            }
        }
        std::fs::write(d.path("with.h265"), raw).unwrap();
        let out = d.path(name);
        ffmpeg(&["-r", "25", "-i", &d.path("with.h265"), "-c", "copy", &out]);
        out
    };
    let src = with("one.mp4", false);
    let out = d.path("o.mp4");
    // (ffmpeg has something to say about such metadata, so the pictures are not looked at here)
    ok(FFFMPEG, &["-v", "error", "-y", "-ss", "1.0", "-to", "3.4", "-i", &src, "-c:v", "smart", &out]);
    let found = units(&d, &out);
    let number = |n: &[u8], at: usize| (n[at] & 15) << 4 | n[at + 1] & 15;
    let captions: Vec<u8> =
        found.iter().filter(|n| unit_type(n) == 39 && n[2..4] == [4, 4]).map(|n| number(n, 5)).collect();
    let metadata: Vec<u8> = found.iter().filter(|n| unit_type(n) == 62).map(|n| number(n, 3)).collect();
    let want: Vec<u8> = (26..=85).collect();
    assert_eq!(captions, want);
    assert_eq!(metadata, want);

    let src = with("two.mp4", true);
    let out = d.path("refused.mp4");
    let o = run(FFFMPEG, &["-y", "-ss", "1.0", "-to", "3.4", "-i", &src, "-c:v", "smart", &out]);
    let text = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success() && text.contains("second layer of Dolby Vision"), "{text}");
    assert!(!std::path::Path::new(&out).exists(), "no broken file is left");
}

#[test]
fn h265_lists_and_filters() {
    if !ready_hevc() {
        return;
    }
    let d = Dir::new("hevc-list");
    let a = source265(&d, "a.mp4", "yuv420p", "bframes=3:open-gop=1:b-adapt=0");
    // other sets with the same numbers, and another depth of reordering
    let b = source265(&d, "b.mp4", "yuv420p", "bframes=0:open-gop=0:ctu=32:aud=1:repeat-headers=1");
    let list = d.path("list.txt");
    let entry = |f: &str, from: f64, to: f64| format!("file '{f}'\ninpoint {from}\noutpoint {to}\n");
    std::fs::write(&list, [entry(&a, 1.0, 2.4), entry(&b, 0.96, 2.0), entry(&a, 2.88, 4.0)].concat()).unwrap();
    for out in ["l.mp4", "l.mkv", "l.ts"] {
        let out = d.path(out);
        ok(
            FFFMPEG,
            &["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", &list, "-c:v", "smart", "-c:a", "copy", &out],
        );
        let got = pictures(&out);
        let of = |f: &str, from: usize, to: usize| pictures(f)[from..to].to_vec();
        let want = [of(&a, 25, 60), of(&b, 24, 50), of(&a, 72, 100)].concat();
        assert_eq!(got.len(), want.len(), "{out}");
        let same: Vec<bool> = got.iter().zip(&want).map(|(g, w)| g.1 == w.1).collect();
        // (b.mp4 from its keyframe on has no B pictures: all of it is copied)
        assert!(same[35..61].iter().all(|s| *s), "{out}: {same:?}");
        assert!(same.iter().filter(|s| **s).count() > 55, "{out}: {same:?}");
        assert_eq!(own_pictures(&out), got.iter().map(|g| g.1.clone()).collect::<Vec<_>>(), "{out}");
    }
    let out = d.path("f.mp4");
    let filter = "drawbox=x=5:y=5:w=40:h=40:color=red:t=fill:enable='between(t,2.2,2.4)'";
    ok(FFFMPEG, &["-v", "error", "-y", "-i", &a, "-vf", filter, "-c:v", "smart", "-c:a", "copy", &out]);
    let (got, want) = (pictures(&out), pictures(&a));
    assert_eq!(got.len(), want.len());
    let same: Vec<bool> = got.iter().zip(&want).map(|(g, w)| g.1 == w.1).collect();
    assert!(same[..52].iter().all(|s| *s) && same[72..].iter().all(|s| *s), "{same:?}");
    assert!(!same[55..=60].iter().any(|s| *s), "{same:?}");
}
