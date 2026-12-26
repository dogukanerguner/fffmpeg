//! The ALAC, AC-3, FFV1 and MP2 encoders through the `fffmpeg` binary: every container
//! they belong in, decoded by ffmpeg (without a warning) and by ourselves, with ffmpeg's
//! own encode of the same input as the reference for durations and sample counts.
//! Skipped (passing) without `ffmpeg`.
#![cfg(all(feature = "audio", feature = "mp4", feature = "matroska"))]
use std::path::PathBuf;
use std::process::Command;

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

struct Dir(PathBuf);

impl Dir {
    /// A fresh directory, or `None` when there is no ffmpeg to compare with.
    fn new(name: &str) -> Option<Dir> {
        if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("ffmpeg not found: skipped");
            return None;
        }
        let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("encoders-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Some(Dir(d))
    }
    fn p(&self, f: &str) -> String {
        self.0.join(f).to_string_lossy().into_owned()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// Runs a tool; returns what it wrote to standard output and standard error.
fn run(bin: &str, args: &[&str]) -> (Vec<u8>, String) {
    let o = Command::new(bin).args(args).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(o.status.success(), "{bin} {args:?}: {err}");
    (o.stdout, err)
}

fn ffmpeg(args: &[&str]) {
    run("ffmpeg", &[&["-v", "error", "-y"], args].concat());
}

fn fffmpeg(args: &[&str]) {
    run(FFFMPEG, &[&["-v", "error", "-y"], args].concat());
}

/// Decodes `file` to raw data in `format`; ffmpeg must have nothing to complain about.
fn decode(bin: &str, file: &str, format: &[&str]) -> Vec<u8> {
    // (a WAV without a channel mask has ffmpeg guess the layout, with a warning)
    let level = if file.ends_with(".wav") { "error" } else { "warning" };
    let (out, err) = run(bin, &[&["-v", level, "-i", file], format, &["-"]].concat());
    if bin == "ffmpeg" {
        assert!(err.trim().is_empty(), "{file}: ffmpeg warns: {err}");
    }
    assert!(!out.is_empty(), "{file}: nothing decoded");
    out
}

fn probe(bin: &str, file: &str, entries: &str) -> String {
    let (out, _) = run(bin, &["-v", "error", "-show_entries", entries, "-of", "default", file]);
    String::from_utf8_lossy(&out).replace("\r\n", "\n")
}

const ALL: [&str; 2] = ["ffmpeg", FFFMPEG];

#[test]
fn alac_is_lossless_in_every_container() {
    let Some(d) = Dir::new("alac") else { return };
    let src = "aevalsrc='0.4*sin(2*PI*(100+1500*t)*t)+0.05*random(0)|0.3*sin(2*PI*1000*t)+0.02*random(1)|\
               0.2*sin(2*PI*3000*t)|0.3*sin(2*PI*60*t)|0.3*sin(2*PI*700*t)|0.2*sin(2*PI*5000*t)':c=5.1:s=44100:d=1.3";
    for (layout, depth) in [("mono", 16), ("stereo", 16), ("stereo", 24), ("3.0", 24), ("5.1", 16), ("5.1", 24)] {
        let wav = d.p("in.wav");
        let af = format!("aformat=channel_layouts={layout}");
        let pcm = format!("pcm_s{depth}le");
        ffmpeg(&["-f", "lavfi", "-i", src, "-af", &af, "-c:a", &pcm, &wav]);
        let raw = ["-c:a", pcm.as_str(), "-f", if depth == 16 { "s16le" } else { "s24le" }];
        let want = decode("ffmpeg", &wav, &raw);
        for ext in ["m4a", "mov", "mp4", "mkv", "caf"] {
            let (ours, theirs) = (d.p(&format!("ours.{ext}")), d.p(&format!("theirs.{ext}")));
            fffmpeg(&["-i", &wav, "-c:a", "alac", &ours]);
            ffmpeg(&["-i", &wav, "-c:a", "alac", &theirs]);
            assert!(decode(FFFMPEG, &ours, &raw) == want, "{layout} {depth} {ext}: our decoder");
            assert!(decode(FFFMPEG, &theirs, &raw) == want, "{layout} {depth} {ext}: ffmpeg's file");
            let got = decode("ffmpeg", &ours, &raw);
            // ffmpeg's CAF demuxer takes the padding of the last packet off a second time
            // (its own files lose their end too)
            let want = if ext == "caf" { &want[..got.len()] } else { &want[..] };
            assert!(got == want, "{layout} {depth} {ext}: ffmpeg's decoder");
            assert!(ext != "caf" || got.len() >= decode("ffmpeg", &theirs, &raw).len());
            // (the frame count ffprobe reports for CAF is of no use)
            let entries = "stream=codec_name,codec_tag_string,sample_fmt,sample_rate,channels,channel_layout,\
                           bits_per_raw_sample,start_pts,duration_ts,extradata_size:format=duration";
            assert_eq!(probe("ffprobe", &ours, entries), probe("ffprobe", &theirs, entries), "{layout} {depth} {ext}");
        }
    }
}

#[test]
fn alac_options() {
    let Some(d) = Dir::new("alac-options") else { return };
    let wav = d.p("in.wav");
    let src = "aevalsrc='0.5*sin(2*PI*440*t)+0.01*random(0)|0.5*sin(2*PI*445*t)+0.01*random(1)':s=48000:d=2";
    ffmpeg(&["-f", "lavfi", "-i", src, "-c:a", "pcm_s32le", &wav]);
    let raw = ["-f", "s32le", "-c:a", "pcm_s32le"];
    let want: Vec<i32> =
        decode("ffmpeg", &wav, &raw).chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    for bits in [20u32, 24, 32] {
        let out = d.p(&format!("{bits}.m4a"));
        fffmpeg(&["-i", &wav, "-c:a", "alac", "-bits_per_raw_sample", &bits.to_string(), &out]);
        for bin in ALL {
            let got = decode(bin, &out, &raw);
            let got: Vec<i32> = got.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            let shift = 32 - bits;
            assert_eq!(got.len(), want.len());
            assert!(got.iter().zip(&want).all(|(g, w)| *g == w >> shift << shift), "{bin}, {bits} bits");
        }
    }
    let mut sizes = Vec::new();
    for level in ["0", "1", "2", "6"] {
        let out = d.p(&format!("l{level}.m4a"));
        fffmpeg(&["-i", &wav, "-c:a", "alac", "-compression_level", level, &out]);
        sizes.push(std::fs::metadata(&out).unwrap().len());
    }
    assert!(sizes.windows(2).all(|w| w[1] <= w[0]), "{sizes:?}");
    let theirs = d.p("ff.m4a");
    ffmpeg(&["-i", &wav, "-c:a", "alac", &theirs]);
    let theirs = std::fs::metadata(&theirs).unwrap().len();
    assert!(sizes[2] < theirs * 102 / 100, "{} bytes, ffmpeg {theirs}", sizes[2]);
    // the same packets whatever the number of threads
    let (a, b) = (d.p("t1.caf"), d.p("t4.caf"));
    fffmpeg(&["-i", &wav, "-c:a", "alac", "-threads", "1", &a]);
    fffmpeg(&["-i", &wav, "-c:a", "alac", "-threads", "4", &b]);
    assert!(std::fs::read(a).unwrap() == std::fs::read(b).unwrap());
    for bad in [["-min_prediction_order", "31"], ["-bits_per_raw_sample", "19"], ["-no_such_option", "1"]] {
        let out = d.p("bad.m4a");
        let o = Command::new(FFFMPEG).args(["-y", "-i", &wav, "-c:a", "alac", bad[0], bad[1], &out]).output().unwrap();
        assert!(!o.status.success(), "{bad:?} is accepted");
    }
    assert!(probe(FFFPROBE, &d.p("24.m4a"), "stream=bits_per_raw_sample").contains("bits_per_raw_sample=24"));
}
