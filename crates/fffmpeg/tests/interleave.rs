//! Packets of several inputs lie in the order of their time in the file, however much faster
//! one of them is read and encoded than another.
#![cfg(all(
    feature = "x264",
    feature = "audio",
    feature = "mp4",
    feature = "matroska",
    feature = "mpegts",
    feature = "formats"
))]
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

/// How far a packet may lie behind a later one (seconds): what ffmpeg 8.1 does with the same
/// inputs (0.33 in MPEG-TS, where sound is collected; 0.044 in AVI, 0 in the others) and a bit.
const FORMATS: &[(&str, f64)] =
    &[("ts", 0.4), ("mp4", 0.05), ("mkv", 0.05), ("flv", 0.05), ("mov", 0.05), ("nut", 0.05), ("avi", 0.1)];

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("interleave-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    /// Runs `fffmpeg` in it; `args` are separated by spaces.
    fn run(&self, args: &str) {
        let o = Command::new(FFFMPEG)
            .args(["-nostdin", "-v", "error", "-y"])
            .args(args.split(' '))
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert!(o.status.success(), "{args}: {}", String::from_utf8_lossy(&o.stderr));
    }

    /// A picture that takes long to encode, sound that does not, and both in one file: 40 s.
    fn inputs(&self) {
        self.run("-f lavfi -i testsrc2=s=320x240:r=25:d=40 -c:v libx264 -g 50 -pix_fmt yuv420p v.mp4");
        self.run("-f lavfi -i sine=d=40 a.wav");
        self.run("-i a.wav -c:a aac a.m4a");
    }

    /// Per packet, in the order of the file: its stream and its decoding time.
    fn packets(&self, file: &str) -> Vec<(usize, f64)> {
        let o = Command::new(FFFPROBE)
            .args(["-v", "error", "-show_entries", "packet=stream_index,dts_time,pos", "-of", "csv=p=0", file])
            .current_dir(&self.0)
            .output()
            .unwrap();
        let mut all: Vec<(u64, usize, f64)> = String::from_utf8_lossy(&o.stdout)
            .lines()
            .filter_map(|l| {
                let mut f = l.split(',');
                let (stream, dts, pos) = (f.next()?, f.next()?, f.next()?);
                // (a packet that began together with others has no place of its own)
                Some((pos.parse().ok()?, stream.parse().ok()?, dts.parse().ok()?))
            })
            .collect();
        all.sort_by_key(|p| p.0);
        all.into_iter().map(|(_, s, t)| (s, t)).collect()
    }

    /// The most that a packet lies behind one with a later time, in seconds.
    fn worst(&self, file: &str, streams: usize) -> f64 {
        let (mut last, mut worst) = (f64::MIN, 0f64);
        let all = self.packets(file);
        for s in 0..streams {
            let end = all.iter().filter(|p| p.0 == s).map(|p| p.1).fold(0.0, f64::max);
            assert!(end > 38.0, "{file}: stream {s} ends at {end}");
        }
        for (_, t) in all {
            last = last.max(t);
            worst = worst.max(last - t);
        }
        worst
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

const ENCODE: &str = "-c:v libx264 -preset veryfast -c:a aac";

fn check(name: &str, inputs: &str, streams: usize, how: &str) {
    let d = Dir::new(name);
    d.inputs();
    let mut bad = Vec::new();
    for (format, most) in FORMATS {
        let file = format!("o.{format}");
        d.run(&format!("{inputs} {how} {file}"));
        let worst = d.worst(&file, streams);
        if worst > *most {
            bad.push(format!("{format}: {worst:.3} s"));
        }
    }
    assert!(bad.is_empty(), "{name}: packets out of order: {bad:?}");
}

#[test]
fn two_inputs_encoded() {
    check("two-encoded", "-i v.mp4 -i a.wav", 2, ENCODE);
}

#[test]
fn two_inputs_copied() {
    check("two-copied", "-i v.mp4 -i a.m4a", 2, "-c copy");
}

#[test]
fn three_inputs_encoded() {
    let maps = "-map 0 -map 1 -map 2";
    // (FLV takes one stream of a kind)
    let d = Dir::new("three-encoded");
    d.inputs();
    for (format, most) in FORMATS.iter().filter(|f| f.0 != "flv") {
        d.run(&format!("-i v.mp4 -i a.wav -i a.m4a {maps} {ENCODE} o.{format}"));
        let worst = d.worst(&format!("o.{format}"), 3);
        assert!(worst <= *most, "{format}: {worst}");
    }
}

#[test]
fn three_inputs_copied() {
    let d = Dir::new("three-copied");
    d.inputs();
    for (format, most) in FORMATS.iter().filter(|f| f.0 != "flv") {
        d.run(&format!("-i v.mp4 -i a.m4a -i v.mp4 -map 0 -map 1 -map 2 -c copy o.{format}"));
        let worst = d.worst(&format!("o.{format}"), 3);
        assert!(worst <= *most, "{format}: {worst}");
    }
}

/// Inputs that begin later, end the output, are needed in a filter graph and by themselves, or
/// have next to nothing to say; and frames that a graph makes itself.
#[test]
fn other_arrangements() {
    let d = Dir::new("others");
    d.inputs();
    let cues = "1\n00:00:02,000 --> 00:00:03,000\na\n\n2\n00:00:35,000 --> 00:00:36,000\nb\n";
    std::fs::write(d.0.join("s.srt"), cues).unwrap();
    for (args, streams) in [
        ("-i v.mp4 -itsoffset 20 -i a.wav", 2),
        ("-i v.mp4 -stream_loop -1 -i a.wav -shortest", 2),
        ("-i v.mp4 -i a.wav -af apad -shortest", 2),
        ("-i s.srt -i v.mp4 -i a.wav -map 1 -map 2 -map 0 -c:s srt", 2),
        ("-i v.mp4 -filter_complex sine=d=40[a] -map 0 -map [a]", 2),
        ("-i v.mp4 -i v.mp4 -i a.wav -filter_complex [0:v][1:v]overlay[v] -map [v] -map 2 -map 1", 3),
        ("-i v.mp4 -i a.wav -max_interleave_delta 0", 2),
    ] {
        d.run(&format!("{args} {ENCODE} o.mkv"));
        let worst = d.worst("o.mkv", streams);
        assert!(worst <= 0.05, "{args}: {worst}");
    }
}

/// One program writes two pipes in turn, sound far ahead: whoever waits with reading it for
/// the picture waits for ever.
#[cfg(unix)]
#[test]
fn two_pipes_of_one_program() {
    use std::io::Write;
    let d = Dir::new("pipes");
    let (v, a) = (d.0.join("v"), d.0.join("a"));
    assert!(Command::new("mkfifo").args([&v, &a]).status().unwrap().success());
    let mut child = Command::new(FFFMPEG)
        .args(["-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-s", "160x120", "-r", "25", "-i", "v"])
        .args(["-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "a"])
        .args(ENCODE.split(' '))
        .arg("o.mkv")
        .current_dir(&d.0)
        .spawn()
        .unwrap();
    std::thread::spawn(move || {
        let mut v = std::fs::File::create(v).unwrap();
        let mut a = std::fs::File::create(a).unwrap();
        a.write_all(&vec![0; 16_000 * 30]).unwrap();
        for i in 0..25 * 40u32 {
            v.write_all(&vec![i as u8; 160 * 120 * 3 / 2]).unwrap();
            if i % 25 == 0 && i >= 25 * 30 {
                a.write_all(&vec![0; 16_000]).unwrap();
            }
        }
    });
    let begun = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if begun.elapsed() > Duration::from_secs(120) {
            let _ = child.kill();
            panic!("locked up");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(d.worst("o.mkv", 2) <= 0.05);
}

/// `-max_muxing_queue_size`: too much waits for a stream that has not begun.
#[test]
fn queue_limit() {
    let d = Dir::new("limit");
    d.inputs();
    d.run("-i v.mp4 -i a.m4a -c copy av.mkv");
    let run = |limit: &str| {
        Command::new(FFFMPEG)
            .args(["-nostdin", "-v", "error", "-y", "-i", "av.mkv", "-c:a", "copy", "-c:v", "libx264"])
            .args(["-max_muxing_queue_size", limit, "-muxing_queue_data_threshold", "1", "o.mkv"])
            .current_dir(&d.0)
            .output()
            .unwrap()
    };
    let o = run("0");
    let text = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success() && text.contains("Too many packets buffered for output stream"), "{text}");
    assert!(run("100000").status.success());
}

/// Pieces in which what is written to a pipe arrives, while the input is read at its own pace.
fn pieces(d: &Dir, args: &str) -> usize {
    use std::io::Read;
    let mut child = Command::new(FFFMPEG)
        .args(["-nostdin", "-v", "error"])
        .args(args.split(' '))
        .current_dir(&d.0)
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut out = child.stdout.take().unwrap();
    let (mut n, mut buf) = (0, vec![0; 1 << 20]);
    while out.read(&mut buf).unwrap() > 0 {
        n += 1;
    }
    assert!(child.wait().unwrap().success(), "{args}");
    n
}

/// Whoever reads from a pipe gets every packet when it is there, not when a buffer is full.
#[test]
fn a_pipe_gets_packets_at_once() {
    let d = Dir::new("pipe");
    d.run("-f lavfi -i testsrc2=s=320x240:r=25:d=2 -c:v libx264 -bf 0 -pix_fmt yuv420p v.mp4");
    for format in ["mpegts", "matroska", "flv", "nut"] {
        let n = pieces(&d, &format!("-re -i v.mp4 -c copy -f {format} -"));
        // (50 pictures; a reader that is late gets several at once)
        assert!(n >= 10, "{format}: {n} pieces");
        // 256 KB at a time, in pieces of what a pipe holds (64 KB)
        let n = pieces(&d, &format!("-re -i v.mp4 -c copy -flush_packets 0 -f {format} -"));
        assert!(n <= 8, "{format} without flushing: {n} pieces");
    }
}

/// `-shortest`: no picture past the end of the sound, whatever the encoder still holds.
#[test]
fn the_shortest_stream_ends_the_others() {
    let d = Dir::new("shortest");
    d.run("-f lavfi -i testsrc2=s=320x240:r=25:d=20 -c:v libx264 -pix_fmt yuv420p v.mp4");
    d.run("-f lavfi -i sine=d=12 a.wav");
    d.run("-i v.mp4 -i a.wav -shortest -c:v libx264 -preset medium -c:a aac o.mp4");
    let pictures = d.packets("o.mp4").iter().filter(|p| p.0 == 0).count();
    assert_eq!(pictures, 300);
}
