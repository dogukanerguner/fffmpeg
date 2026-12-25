//! Helpers shared by the integration tests.
#![allow(dead_code)]
use fffmpeg_core::{Demuxer, Input, Options, Packet};
use fffmpeg_matroska::MatroskaDemuxer;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn have(tool: &str) -> bool {
    Command::new("which").arg(tool).output().map(|o| o.status.success()).unwrap_or(false)
}

/// True when both ffmpeg and ffprobe are installed; prints a note otherwise.
pub fn have_ffmpeg() -> bool {
    let ok = have("ffmpeg") && have("ffprobe");
    if !ok {
        eprintln!("ffmpeg/ffprobe not found: skipping interop test");
    }
    ok
}

/// A unique temporary directory, removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("fffmpeg-matroska-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    pub fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run ffmpeg with `-v error -y`; `Err(stderr)` on failure.
pub fn ffmpeg(args: &[&str]) -> Result<Vec<u8>, String> {
    let out = Command::new("ffmpeg").args(["-v", "error", "-y", "-nostdin"]).args(args).output().unwrap();
    if out.status.success() {
        Ok(out.stdout)
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

/// stderr + exit status of an ffmpeg run (for "decodes without errors" checks).
pub fn ffmpeg_errors(args: &[&str]) -> String {
    let out = Command::new("ffmpeg").args(["-v", "error", "-nostdin"]).args(args).output().unwrap();
    let mut s = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        s.push_str("[non-zero exit status]");
    }
    s
}

/// What ffmpeg complains about when it decodes `file` (addresses removed, so that two
/// files can be compared).
pub fn decode_errors(file: &str) -> String {
    strip_addresses(&ffmpeg_errors(&["-i", file, "-f", "null", "-"]))
}

/// `[opus @ 0x5604019817c0] ...` -> `[opus] ...`
pub fn strip_addresses(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some(i) = rest.find(" @ 0x") {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 5..];
        rest = &tail[tail.find(|c: char| !c.is_ascii_hexdigit()).unwrap_or(tail.len())..];
    }
    out.push_str(rest);
    out
}

/// A copy of `src` (a file ffmpeg wrote) decodes as cleanly as `src` itself. Normally
/// that means "without any complaint"; some ffmpeg builds complain about their own
/// output (8.0's Opus decoder rejects packets of its own libopus encoder), and then the
/// copy must produce exactly the same complaints and nothing else.
pub fn assert_decodes_like(dst: &str, src: &str) {
    let (want, got) = (decode_errors(src), decode_errors(dst));
    if !want.is_empty() {
        eprintln!("note: this ffmpeg reports errors on its own file {src}: {}", want.trim_end());
    }
    assert_eq!(got, want, "{src}: ffmpeg reported other errors on the copy {dst} than on the source");
}

pub fn ffprobe(args: &[&str]) -> String {
    let out = Command::new("ffprobe").args(["-v", "error"]).args(args).output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned()
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (!(crc & 1)).wrapping_add(1));
        }
    }
    !crc
}

/// One packet as reported by ffprobe.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbePacket {
    pub stream: usize,
    pub pts: Option<i64>,
    pub dts: Option<i64>,
    pub duration: i64,
    pub size: usize,
    pub key: bool,
    pub crc: u32,
}

pub fn ffprobe_packets(file: &str) -> Vec<ProbePacket> {
    let out = ffprobe(&["-show_packets", "-show_data_hash", "crc32", "-of", "compact=p=0", file]);
    let mut v = Vec::new();
    for line in out.lines() {
        let mut p = ProbePacket { stream: 0, pts: None, dts: None, duration: 0, size: 0, key: false, crc: 0 };
        let mut seen = false;
        for kv in line.split('|') {
            let Some((k, val)) = kv.split_once('=') else { continue };
            match k {
                "stream_index" => {
                    p.stream = val.parse().unwrap();
                    seen = true;
                }
                "pts" => p.pts = val.parse().ok(),
                "dts" => p.dts = val.parse().ok(),
                "duration" => p.duration = val.parse().unwrap_or(0),
                "size" => p.size = val.parse().unwrap(),
                "flags" => p.key = val.contains('K'),
                "data_hash" => p.crc = u32::from_str_radix(val.trim_start_matches("CRC32:"), 16).unwrap(),
                _ => {}
            }
        }
        if seen {
            v.push(p);
        }
    }
    v
}

pub fn open(file: &str) -> MatroskaDemuxer {
    MatroskaDemuxer::open(Input::open(file).unwrap(), &Options::new()).unwrap()
}

pub fn read_all(d: &mut dyn Demuxer) -> Vec<Packet> {
    let mut v = Vec::new();
    loop {
        match d.read_packet() {
            Ok(p) => v.push(p),
            Err(e) if e.is_eof() => break,
            Err(e) => panic!("read_packet failed: {e}"),
        }
    }
    v
}

/// Compare our packets with ffprobe's: stream, pts, dts (where we report one), size,
/// key flag and payload checksum.
pub fn assert_same_packets(file: &str) -> usize {
    let theirs = ffprobe_packets(file);
    let mut d = open(file);
    let ours = read_all(&mut d);
    assert_eq!(ours.len(), theirs.len(), "{file}: packet count");
    for (i, (o, t)) in ours.iter().zip(&theirs).enumerate() {
        let what = format!("{file}: packet {i}: ours {:?}/{:?} size {} vs {t:?}", o.pts, o.dts, o.data.len());
        assert_eq!(o.stream_index, t.stream, "{what}");
        assert_eq!(o.pts, t.pts, "{what}");
        if o.dts.is_some() {
            assert_eq!(o.dts, t.dts, "{what}");
        }
        assert_eq!(o.data.len(), t.size, "{what}");
        assert_eq!(crc32(&o.data), t.crc, "{what}");
        assert_eq!(o.key, t.key, "{what}");
        assert_eq!(o.time_base, d.streams()[o.stream_index].time_base);
    }
    ours.len()
}

/// `ffmpeg -c copy -f framemd5` without comments and without the side data columns.
pub fn copy_framemd5(file: &str) -> String {
    let out = ffmpeg(&["-i", file, "-map", "0", "-c", "copy", "-f", "framemd5", "-"]).unwrap();
    String::from_utf8_lossy(&out)
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split(',').take(6).collect::<Vec<_>>().join(","))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Decoded video frames as framemd5 lines.
pub fn decoded_video_md5(file: &str) -> String {
    let out = ffmpeg(&["-i", file, "-map", "0:v:0", "-f", "framemd5", "-"]).unwrap();
    String::from_utf8_lossy(&out).lines().filter(|l| !l.starts_with('#')).collect::<Vec<_>>().join("\n")
}

pub const STREAM_ENTRIES: &str = "stream=index,codec_name,codec_type,profile,width,height,sample_rate,channels,time_base,r_frame_rate,sample_aspect_ratio,pix_fmt,color_range,color_space,start_time:stream_disposition=default,forced:stream_tags=language,title:format_tags=title,ARTIST:chapter=start_time,end_time:chapter_tags=title";

pub fn stream_info(file: &str) -> String {
    ffprobe(&["-show_entries", STREAM_ENTRIES, "-of", "compact", file])
}

pub fn exists(p: &str) -> bool {
    Path::new(p).exists()
}
