//! Test-only helpers: tiny container readers/writers (Annex B access units, IVF),
//! synthetic video, PSNR and an ffmpeg/ffprobe oracle wrapper.
#![allow(dead_code)]
use fffmpeg_core::h26x::annexb_nals;
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Options, Packet, PixelFormat, Rational,
    Registry, VideoFrame,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

pub fn registry() -> Registry {
    let mut reg = Registry::new();
    fffmpeg_codecs_video::register(&mut reg);
    reg
}

pub fn have(tool: &str) -> bool {
    Command::new("which").arg(tool).output().map(|o| o.status.success()).unwrap_or(false)
}

/// `true` when ffmpeg and ffprobe are installed; prints a note otherwise.
pub fn have_ffmpeg() -> bool {
    let ok = have("ffmpeg") && have("ffprobe");
    if !ok {
        eprintln!("ffmpeg/ffprobe not found: skipping interop test");
    }
    ok
}

/// Does the installed ffmpeg have this encoder / decoder?
pub fn ffmpeg_has(kind: &str, name: &str) -> bool {
    let out = Command::new("ffmpeg").args(["-hide_banner", kind]).output();
    let ok = out
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().any(|l| l.split_whitespace().nth(1) == Some(name)))
        .unwrap_or(false);
    if !ok {
        eprintln!("ffmpeg lacks {name}: skipping");
    }
    ok
}

/// A unique temporary directory, removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "fffmpeg-codecs-video-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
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

/// Run ffmpeg (`-v error -y` is added). Returns stderr; panics when ffmpeg fails.
pub fn ffmpeg(args: &[&str]) -> String {
    let out = Command::new("ffmpeg").args(["-v", "error", "-nostdin", "-y"]).args(args).output().expect("run ffmpeg");
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "ffmpeg {args:?} failed:\n{err}");
    err
}

pub fn ffprobe(args: &[&str]) -> String {
    let out = Command::new("ffprobe").args(["-v", "error"]).args(args).output().expect("run ffprobe");
    assert!(out.status.success(), "ffprobe {args:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).to_string()
}

pub fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// `(pts, dts, duration, key)` of every video packet, in file (decode) order.
pub fn probe_packets(file: &Path) -> Vec<(i64, i64, i64, bool)> {
    let out = ffprobe(&[
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts,dts,duration,flags",
        "-of",
        "csv=p=0",
        s(file),
    ]);
    out.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            (
                f[0].parse().unwrap(),
                f[1].parse().unwrap_or(0),
                f[2].parse().unwrap_or(0),
                f.get(3).is_some_and(|x| x.contains('K')),
            )
        })
        .collect()
}

pub fn probe_frame_count(file: &Path) -> usize {
    ffprobe(&[
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "csv=p=0",
        s(file),
    ])
    .trim()
    .trim_end_matches(',')
    .parse()
    .unwrap()
}

// ---------------------------------------------------------------------------------
// H.264 Annex B
// ---------------------------------------------------------------------------------

/// Split an Annex B elementary stream into access units (each returned with 4-byte
/// start codes). Boundaries follow H.264 §7.4.1.2.3 closely enough for encoder
/// output: an AUD, SPS, PPS or SEI after a slice, or a slice with
/// `first_mb_in_slice == 0` after a slice, starts a new access unit.
pub fn split_access_units(stream: &[u8]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut have_slice = false;
    for nal in annexb_nals(stream) {
        if nal.is_empty() {
            continue;
        }
        let t = nal[0] & 0x1f;
        let is_slice = t == 1 || t == 5;
        let first_mb_zero = is_slice && nal.len() > 1 && nal[1] & 0x80 != 0;
        let starts_new = have_slice && (matches!(t, 6..=9) || first_mb_zero);
        if starts_new {
            units.push(std::mem::take(&mut cur));
            have_slice = false;
        }
        cur.extend_from_slice(&[0, 0, 0, 1]);
        cur.extend_from_slice(nal);
        have_slice |= is_slice;
    }
    if !cur.is_empty() {
        units.push(cur);
    }
    units
}

// ---------------------------------------------------------------------------------
// IVF
// ---------------------------------------------------------------------------------

pub struct IvfFile {
    pub fourcc: [u8; 4],
    pub width: usize,
    pub height: usize,
    pub time_base: Rational,
    /// `(pts, data)`
    pub frames: Vec<(i64, Vec<u8>)>,
}

pub fn read_ivf(data: &[u8]) -> IvfFile {
    assert!(data.len() >= 32 && &data[..4] == b"DKIF", "not an IVF file");
    let hdr = u16::from_le_bytes([data[6], data[7]]) as usize;
    let mut f = IvfFile {
        fourcc: [data[8], data[9], data[10], data[11]],
        width: u16::from_le_bytes([data[12], data[13]]) as usize,
        height: u16::from_le_bytes([data[14], data[15]]) as usize,
        // The header stores the *rate* (den) first, then the scale (num).
        time_base: Rational::new(
            u32::from_le_bytes([data[20], data[21], data[22], data[23]]) as i64,
            u32::from_le_bytes([data[16], data[17], data[18], data[19]]) as i64,
        ),
        frames: Vec::new(),
    };
    let mut pos = hdr;
    while pos + 12 <= data.len() {
        let size = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let pts = i64::from_le_bytes(data[pos + 4..pos + 12].try_into().unwrap());
        pos += 12;
        assert!(pos + size <= data.len(), "truncated IVF frame");
        f.frames.push((pts, data[pos..pos + size].to_vec()));
        pos += size;
    }
    f
}

pub fn write_ivf(fourcc: &[u8; 4], width: usize, height: usize, time_base: Rational, packets: &[Packet]) -> Vec<u8> {
    let mut o = Vec::new();
    o.extend_from_slice(b"DKIF");
    o.extend_from_slice(&0u16.to_le_bytes());
    o.extend_from_slice(&32u16.to_le_bytes());
    o.extend_from_slice(fourcc);
    o.extend_from_slice(&(width as u16).to_le_bytes());
    o.extend_from_slice(&(height as u16).to_le_bytes());
    o.extend_from_slice(&(time_base.den as u32).to_le_bytes());
    o.extend_from_slice(&(time_base.num as u32).to_le_bytes());
    o.extend_from_slice(&(packets.len() as u32).to_le_bytes());
    o.extend_from_slice(&0u32.to_le_bytes());
    for p in packets {
        o.extend_from_slice(&(p.data.len() as u32).to_le_bytes());
        o.extend_from_slice(&p.pts.unwrap().to_le_bytes());
        o.extend_from_slice(&p.data);
    }
    o
}

// ---------------------------------------------------------------------------------
// Synthetic video and measurements
// ---------------------------------------------------------------------------------

/// A deterministic moving test picture (smooth gradients, a moving box and a little
/// texture) in any planar YUV format the encoders accept.
pub fn synth_frame(format: PixelFormat, width: usize, height: usize, n: usize) -> VideoFrame {
    let mut f = VideoFrame::new(format, width, height);
    let d = format.desc();
    let depth = d.depth as u32;
    let wide = depth > 8;
    let max = (1u32 << depth) - 1;
    for (pi, plane) in f.planes.iter_mut().enumerate() {
        let pw = format.plane_width(pi, width);
        let ph = format.plane_height(pi, height);
        let (sx, sy) = if pi == 0 { (0, 0) } else { (d.log2_cw as usize, d.log2_ch as usize) };
        for y in 0..ph {
            for x in 0..pw {
                let (fx, fy) = (x << sx, y << sy);
                let v8 = match pi {
                    0 => {
                        let base = (fx * 160 / width.max(1) + fy * 60 / height.max(1) + n * 2) as u32 % 220 + 16;
                        let bx = (n * 5) % width.max(1);
                        let in_box =
                            fx >= bx && fx < bx + width / 5 && fy >= height / 3 && fy < height / 3 + height / 4;
                        let tex = ((fx / 8 + fy / 8 + n / 4) % 2) as u32 * 6;
                        if in_box {
                            235 - tex
                        } else {
                            (base + tex).min(235)
                        }
                    }
                    1 => (96 + (fx * 64 / width.max(1)) as u32 + (n as u32 % 16)).min(240),
                    _ => (160 - (fy * 64 / height.max(1)) as u32).clamp(16, 240),
                };
                let v = (v8 << (depth - 8)).min(max);
                if wide {
                    let o = y * plane.stride + x * 2;
                    plane.data[o..o + 2].copy_from_slice(&(v as u16).to_le_bytes());
                } else {
                    plane.data[y * plane.stride + x] = v as u8;
                }
            }
        }
    }
    f
}

/// PSNR (dB) between two tightly packed pictures of `depth` bits per sample.
pub fn psnr(a: &[u8], b: &[u8], depth: u32) -> f64 {
    assert_eq!(a.len(), b.len(), "pictures differ in size");
    let peak = ((1u32 << depth) - 1) as f64;
    let mut sse = 0f64;
    let mut n = 0usize;
    if depth > 8 {
        for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
            let d = u16::from_le_bytes([x[0], x[1]]) as f64 - u16::from_le_bytes([y[0], y[1]]) as f64;
            sse += d * d;
            n += 1;
        }
    } else {
        for (x, y) in a.iter().zip(b) {
            let d = *x as f64 - *y as f64;
            sse += d * d;
        }
        n = a.len();
    }
    if sse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (peak * peak / (sse / n as f64)).log10()
}

/// Average PSNR over corresponding frames.
pub fn mean_psnr(a: &[Vec<u8>], b: &[Vec<u8>], depth: u32) -> f64 {
    assert_eq!(a.len(), b.len(), "frame counts differ");
    let v: Vec<f64> = a.iter().zip(b).map(|(x, y)| psnr(x, y, depth).min(100.0)).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

/// Split a rawvideo file into frames.
pub fn raw_frames(data: &[u8], format: PixelFormat, width: usize, height: usize) -> Vec<Vec<u8>> {
    let size = format.image_size(width, height);
    assert_eq!(data.len() % size, 0, "raw video size {} is not a multiple of the frame size {size}", data.len());
    data.chunks_exact(size).map(|c| c.to_vec()).collect()
}

// ---------------------------------------------------------------------------------
// Driving codecs
// ---------------------------------------------------------------------------------

pub fn drain_frames(dec: &mut dyn Decoder, out: &mut Vec<VideoFrame>) {
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(v)) => out.push(v),
            Ok(_) => panic!("audio frame from a video decoder"),
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e}"),
        }
    }
}

/// Decode a whole packet sequence following the Decoder protocol.
pub fn decode_all(dec: &mut dyn Decoder, packets: &[Packet]) -> Vec<VideoFrame> {
    let mut out = Vec::new();
    for p in packets {
        dec.send_packet(p).unwrap_or_else(|e| panic!("send_packet: {e}"));
        drain_frames(dec, &mut out);
    }
    dec.flush().unwrap();
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(v)) => out.push(v),
            Ok(_) => panic!("audio frame from a video decoder"),
            Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame after flush: {e}"),
        }
    }
    out
}

/// Encode a whole frame sequence following the Encoder protocol.
pub fn encode_all(enc: &mut dyn Encoder, frames: &[VideoFrame]) -> Vec<Packet> {
    let mut out = Vec::new();
    for f in frames {
        enc.send_frame(&Frame::Video(f.clone())).unwrap_or_else(|e| panic!("send_frame: {e}"));
        loop {
            match enc.receive_packet() {
                Ok(p) => out.push(p),
                Err(Error::Again) => break,
                Err(e) => panic!("receive_packet: {e}"),
            }
        }
    }
    enc.flush().unwrap();
    loop {
        match enc.receive_packet() {
            Ok(p) => out.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("receive_packet after flush: {e}"),
        }
    }
    out
}

/// `n` synthetic frames with pts 0, 1, 2, … in a `1/fps` time base.
pub fn synth_clip(format: PixelFormat, width: usize, height: usize, n: usize, fps: i64) -> Vec<VideoFrame> {
    (0..n)
        .map(|i| {
            let mut f = synth_frame(format, width, height, i);
            f.pts = Some(i as i64);
            f.duration = 1;
            f.time_base = Rational::new(1, fps);
            f
        })
        .collect()
}

pub fn encoder_config(codec: CodecId, format: PixelFormat, width: usize, height: usize, fps: i64) -> EncoderConfig {
    let mut params = CodecParameters::video(codec, width, height, format);
    params.frame_rate = Rational::new(fps, 1);
    EncoderConfig::new(params, Rational::new(1, fps))
}

pub fn options(pairs: &[(&str, &str)]) -> Options {
    let mut o = Options::new();
    for (k, v) in pairs {
        o.set(*k, *v);
    }
    o
}

pub fn packed(frames: &[VideoFrame]) -> Vec<Vec<u8>> {
    frames.iter().map(|f| f.to_packed_bytes()).collect()
}
