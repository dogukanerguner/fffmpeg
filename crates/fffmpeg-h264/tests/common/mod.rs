//! Shared helpers: stream generation with the system `ffmpeg` (the test oracle) and
//! decoding with the native decoder.
#![allow(dead_code)]
use fffmpeg_core::{CodecId, CodecParameters, Decoder, Demuxer, Error, Frame, Input, Options, Packet, VideoFrame};
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

/// `true` when the system ffmpeg has the named encoder.
pub fn have_encoder(name: &str) -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-h", &format!("encoder={name}")])
        .output()
        .map(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).contains("is not recognized"))
        .unwrap_or(false)
}

/// A scratch directory removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("fffmpeg-h264-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        TempDir(dir)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run ffmpeg with `args`; `Err` carries stderr.
pub fn ffmpeg(args: &[&str]) -> Result<(), String> {
    let out = Command::new("ffmpeg").args(["-v", "error", "-y", "-nostdin"]).args(args).output().expect("run ffmpeg");
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

/// Encode `frames` frames of the lavfi source `src` with the given output options.
pub fn encode(src: &str, frames: usize, enc: &str, out: &Path) -> Result<(), String> {
    let n = frames.to_string();
    let mut args = vec!["-f", "lavfi", "-i", src, "-frames:v", &n, "-an"];
    args.extend(enc.split_whitespace());
    args.push(out.to_str().unwrap());
    ffmpeg(&args)
}

/// `true` for an MP4 file; everything else is taken as a raw Annex B stream (the
/// conformance bitstreams come with many different extensions).
fn is_mp4(file: &Path) -> bool {
    file.extension().is_some_and(|e| e == "mp4")
}

/// The oracle: ffmpeg's software decode of `file` as tightly packed frames in the format of
/// the stream (monochrome as yuv420p), and what it wrote to stderr (decode errors; empty for a clean stream).
pub fn reference_yuv_log(file: &Path, tmp: &Path) -> (Vec<u8>, String) {
    let mut args = vec!["-v", "error", "-y", "-nostdin", "-hwaccel", "none"];
    if !is_mp4(file) {
        args.extend(["-f", "h264"]);
    }
    args.extend(["-i", file.to_str().unwrap(), "-an", "-fps_mode", "passthrough"]);
    args.extend(["-f", "rawvideo", tmp.to_str().unwrap()]);
    let out = Command::new("ffmpeg").args(&args).output().expect("run ffmpeg");
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "reference decode: {log}");
    (std::fs::read(tmp).expect("read reference"), log)
}

/// The oracle output of a stream that ffmpeg may refuse: `None` when ffmpeg fails (it
/// exits with an error when too many pictures of a stream cannot be decoded).
pub fn reference_yuv_if_decodable(file: &Path, tmp: &Path) -> Option<Vec<u8>> {
    let run = std::panic::catch_unwind(|| reference_yuv(file, tmp));
    run.ok()
}

/// The oracle output alone (see [`reference_yuv_log`]).
pub fn reference_yuv(file: &Path, tmp: &Path) -> Vec<u8> {
    reference_yuv_log(file, tmp).0
}

/// The directory with the JVT conformance bitstreams (`FFFMPEG_H264_CONFORMANCE_DIR`),
/// when it is set and exists. The streams are not part of the repository; the tests
/// that use them are skipped without them.
pub fn conformance_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("FFFMPEG_H264_CONFORMANCE_DIR")?);
    dir.is_dir().then_some(dir)
}

/// The bitstream files in `dir`, sorted by name.
pub fn conformance_files(dir: &Path) -> Vec<PathBuf> {
    const EXTENSIONS: [&str; 8] = ["264", "h264", "jsv", "jvt", "26l", "avc", "bit", "bits"];
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read conformance dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| EXTENSIONS.contains(&e)))
        .collect();
    files.sort();
    files
}

/// Demux every H.264 packet of `file` (MP4, else raw Annex B).
pub fn read_packets(file: &Path) -> (CodecParameters, Vec<Packet>) {
    let path = file.to_str().unwrap();
    let input = Input::open(path).expect("open input");
    let mut demux: Box<dyn Demuxer> = if !is_mp4(file) {
        fffmpeg_formats::es::open_h264(input, &Options::new()).expect("open raw h264")
    } else {
        Box::new(fffmpeg_mp4::Mp4Demuxer::new(input, &Options::new()).expect("open mp4"))
    };
    let stream = demux.streams().iter().find(|s| s.params.codec_id == CodecId::H264).expect("H.264 stream").clone();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet() {
            Ok(p) if p.stream_index == stream.index => packets.push(p),
            Ok(_) => {}
            Err(Error::Eof) => break,
            Err(e) => panic!("demux: {e}"),
        }
    }
    (stream.params, packets)
}

fn drain(dec: &mut dyn Decoder, frames: &mut Vec<VideoFrame>, flushed: bool) -> bool {
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(f)) => frames.push(f),
            Ok(_) => {}
            Err(Error::Again) => return false,
            Err(Error::Eof) => return true,
            // (what the last decode jobs ran into)
            Err(Error::InvalidData(_) | Error::Unsupported(_)) if flushed => {}
            Err(e) => panic!("receive_frame: {e}"),
        }
    }
}

/// Decode all packets; returns the frames in output order and the send errors.
pub fn decode_all(dec: &mut dyn Decoder, packets: &[Packet]) -> (Vec<VideoFrame>, Vec<Error>) {
    let mut frames = Vec::new();
    let mut errors = Vec::new();
    for (i, p) in packets.iter().enumerate() {
        // Now and then the frames are said to be taken slowly.
        dec.supplied(i % 70 > 40);
        if let Err(e) = dec.send_packet(p) {
            errors.push(e);
        }
        drain(dec, &mut frames, false);
    }
    dec.flush().expect("flush");
    assert!(drain(dec, &mut frames, true), "decoder must report end of stream after flush");
    (frames, errors)
}

/// Compare decoded frames with the oracle output, frame by frame.
pub fn assert_frames_match(name: &str, frames: &[VideoFrame], reference: &[u8]) {
    assert!(!frames.is_empty(), "{name}: no frames decoded");
    let mut pos = 0;
    for (i, f) in frames.iter().enumerate() {
        for (pi, plane) in f.planes.iter().enumerate() {
            let (w, h) = (f.format.plane_row_bytes(pi, f.width), f.format.plane_height(pi, f.height));
            for y in 0..h {
                let row = &plane.data[y * plane.stride..y * plane.stride + w];
                let want = reference.get(pos..pos + w).unwrap_or_else(|| {
                    panic!(
                        "{name}: more frames than the reference ({} decoded, reference ends in frame {i})",
                        frames.len()
                    )
                });
                if row != want {
                    let x = row.iter().zip(want).position(|(a, b)| a != b).unwrap();
                    panic!(
                        "{name}: frame {i} ({:?}) plane {pi} differs at x={x} y={y}: got {} want {}",
                        f.pict_type, row[x], want[x]
                    );
                }
                pos += w;
            }
        }
    }
    let frame_size = pos / frames.len();
    assert_eq!(
        pos,
        reference.len(),
        "{name}: frame count differs: decoded {}, reference {}",
        frames.len(),
        reference.len() / frame_size
    );
}

/// How often each threaded configuration is run by the differential tests
/// (`FFFMPEG_H264_TEST_RUNS`, default 3).
pub fn thread_test_runs() -> usize {
    std::env::var("FFFMPEG_H264_TEST_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3)
}

/// Run `f` on another thread and fail when it does not finish within `secs` seconds:
/// a hang in the decoder becomes a test failure instead of a stuck test run.
pub fn with_watchdog<F: FnOnce() + Send + 'static>(name: &str, secs: u64, f: F) {
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    match rx.recv_timeout(std::time::Duration::from_secs(secs)) {
        Ok(()) => worker.join().expect("worker"),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("{name}: no result after {secs} s (hang?)"),
        // The closure panicked: pass the panic on.
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            if let Err(e) = worker.join() {
                std::panic::resume_unwind(e);
            }
        }
    }
}

/// All frames as one byte string (tightly packed yuv420p).
pub fn packed(frames: &[VideoFrame]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        out.extend_from_slice(&f.to_packed_bytes());
    }
    out
}
