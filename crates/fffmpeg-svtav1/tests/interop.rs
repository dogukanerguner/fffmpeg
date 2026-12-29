//! Interop tests for the `libsvtav1` bridge against the system ffmpeg (the oracle).
//! Everything skips when the bridge was built without the library or ffmpeg is absent.
use fffmpeg_core::{
    CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Metadata, Options, Output, Packet, PixelFormat,
    Rational, Registry, Stream, VideoFrame,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------

fn registry() -> Registry {
    let mut reg = Registry::new();
    fffmpeg_codecs_video::register(&mut reg);
    fffmpeg_matroska::register(&mut reg);
    fffmpeg_svtav1::register(&mut reg);
    reg
}

fn have(tool: &str) -> bool {
    Command::new("which").arg(tool).output().map(|o| o.status.success()).unwrap_or(false)
}

/// The bridge is compiled in (prints a note otherwise).
fn have_bridge() -> bool {
    if !fffmpeg_svtav1::available() {
        eprintln!("built without SvtAv1Enc: skipping");
    }
    fffmpeg_svtav1::available()
}

/// The bridge plus ffmpeg / ffprobe with an AV1 decoder.
fn have_oracle() -> bool {
    if !have_bridge() {
        return false;
    }
    if !(have("ffmpeg") && have("ffprobe")) {
        eprintln!("ffmpeg/ffprobe not found: skipping interop test");
        return false;
    }
    true
}

fn ffmpeg_has_svtav1() -> bool {
    let out = Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output();
    let ok = out
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().any(|l| l.split_whitespace().nth(1) == Some("libsvtav1")))
        .unwrap_or(false);
    if !ok {
        eprintln!("ffmpeg lacks libsvtav1: skipping the comparison");
    }
    ok
}

/// Whether ffmpeg runs the SVT-AV1 version this crate is linked with: versions differ in what
/// they make of the same settings.
fn same_library_version() -> bool {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-nostdin", "-f", "lavfi", "-i", "color=s=64x64", "-frames:v", "1"])
        .args(["-c:v", "libsvtav1", "-f", "null", "-"])
        .output();
    let log = out.map(|o| String::from_utf8_lossy(&o.stderr).to_string()).unwrap_or_default();
    let theirs = log.split("Encoder Lib v").nth(1).and_then(|t| t.split_whitespace().next()).unwrap_or("unknown");
    let ours = fffmpeg_svtav1::library_version().unwrap_or_default();
    let same = ours.trim_start_matches('v').split('-').next() == theirs.split('-').next();
    if !same {
        eprintln!("ffmpeg has SVT-AV1 {theirs}, this build {ours}: skipping the comparison");
    }
    same
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "fffmpeg-svtav1-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Run ffmpeg; panics when it fails. Returns stderr (`-v error`: decode errors only).
fn ffmpeg(args: &[&str]) -> String {
    let out = Command::new("ffmpeg").args(["-v", "error", "-nostdin", "-y"]).args(args).output().expect("run ffmpeg");
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "ffmpeg {args:?} failed:\n{err}");
    err
}

/// `(pts, dts, key)` of every video packet, in file order.
fn probe_packets(file: &Path) -> Vec<(i64, i64, bool)> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,dts,flags", "-of", "csv=p=0"])
        .arg(file)
        .output()
        .expect("run ffprobe");
    assert!(out.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            (f[0].parse().unwrap(), f[1].parse().unwrap(), f.get(2).is_some_and(|x| x.contains('K')))
        })
        .collect()
}

fn pix_name(fmt: PixelFormat) -> &'static str {
    match fmt {
        PixelFormat::Yuv420p10le => "yuv420p10le",
        _ => "yuv420p",
    }
}

/// `frames` pictures of ffmpeg's `testsrc2` as tightly packed raw video.
fn testsrc2(dir: &TempDir, fmt: PixelFormat, (w, h): (usize, usize), frames: usize) -> (PathBuf, Vec<Vec<u8>>) {
    let path = dir.path("src.yuv");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        // testsrc2 itself only does even sizes: crop for the odd ones.
        &format!("testsrc2=size={}x{}:rate=30,crop={w}:{h}:0:0:exact=1", (w + 1) & !1, (h + 1) & !1),
        "-frames:v",
        &frames.to_string(),
        "-pix_fmt",
        pix_name(fmt),
        "-f",
        "rawvideo",
        s(&path),
    ]);
    let data = std::fs::read(&path).unwrap();
    let size = fmt.image_size(w, h);
    assert_eq!(data.len(), size * frames);
    (path, data.chunks_exact(size).map(<[u8]>::to_vec).collect())
}

const TB: Rational = Rational { num: 1, den: 30 };

fn frames_from(raw: &[Vec<u8>], fmt: PixelFormat, (w, h): (usize, usize)) -> Vec<VideoFrame> {
    raw.iter()
        .enumerate()
        .map(|(i, data)| {
            let mut f = VideoFrame::from_packed_bytes(fmt, w, h, data).unwrap();
            f.pts = Some(i as i64);
            f.time_base = TB;
            f
        })
        .collect()
}

fn config(fmt: PixelFormat, (w, h): (usize, usize), opts: &[(&str, &str)]) -> EncoderConfig {
    let mut params = CodecParameters::video(CodecId::Av1, w, h, fmt);
    params.frame_rate = Rational::new(30, 1);
    let mut cfg = EncoderConfig::new(params, TB);
    for (k, v) in opts {
        cfg.options.set(*k, *v);
    }
    cfg
}

fn open(cfg: &EncoderConfig) -> fffmpeg_core::Result<Box<dyn Encoder>> {
    let reg = registry();
    let desc = reg.encoder_by_name("libsvtav1").expect("libsvtav1 is registered");
    (desc.encoder.unwrap())(cfg)
}

/// Run the encoder protocol over `frames`.
fn encode(enc: &mut dyn Encoder, frames: &[VideoFrame]) -> Vec<Packet> {
    let mut out = Vec::new();
    for f in frames {
        enc.send_frame(&Frame::Video(f.clone())).unwrap();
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
    assert!(matches!(enc.receive_packet(), Err(Error::Eof)), "Eof must be sticky");
    out
}

fn assert_packets_sane(packets: &[Packet], frames: usize) {
    assert_eq!(packets.len(), frames, "one packet per frame");
    assert!(packets[0].key, "the first packet is a keyframe");
    for p in packets {
        assert!(!p.data.is_empty());
        assert_eq!(p.dts, p.pts);
        assert!(p.duration > 0);
        assert_eq!(p.time_base, TB);
    }
    for w in packets.windows(2) {
        assert!(w[1].pts.unwrap() > w[0].pts.unwrap(), "timestamps must be strictly increasing");
    }
}

fn write_ivf(path: &Path, (w, h): (usize, usize), packets: &[Packet]) {
    let mut o = Vec::new();
    o.extend_from_slice(b"DKIF");
    o.extend_from_slice(&0u16.to_le_bytes());
    o.extend_from_slice(&32u16.to_le_bytes());
    o.extend_from_slice(b"AV01");
    o.extend_from_slice(&(w as u16).to_le_bytes());
    o.extend_from_slice(&(h as u16).to_le_bytes());
    o.extend_from_slice(&(TB.den as u32).to_le_bytes());
    o.extend_from_slice(&(TB.num as u32).to_le_bytes());
    o.extend_from_slice(&(packets.len() as u32).to_le_bytes());
    o.extend_from_slice(&0u32.to_le_bytes());
    for p in packets {
        o.extend_from_slice(&(p.data.len() as u32).to_le_bytes());
        o.extend_from_slice(&p.pts.unwrap().to_le_bytes());
        o.extend_from_slice(&p.data);
    }
    std::fs::write(path, o).unwrap();
}

/// Mux with the workspace Matroska muxer.
fn write_mkv(path: &Path, enc: &dyn Encoder, packets: &[Packet]) {
    let reg = registry();
    let desc = reg.muxer_by_name("matroska").expect("matroska muxer");
    let mut mux = (desc.muxer.unwrap())(Output::create(s(path)).unwrap(), &Options::new()).unwrap();
    mux.write_header(&[Stream::new(0, enc.params().clone(), TB)], &Metadata::new()).unwrap();
    for p in packets {
        mux.write_packet(p).unwrap();
    }
    mux.write_trailer().unwrap();
}

/// Decode `file` with ffmpeg; asserts ffmpeg reported no error at all.
fn ffmpeg_decode(dir: &TempDir, file: &Path, fmt: PixelFormat, size: (usize, usize)) -> Vec<Vec<u8>> {
    let raw = dir.path("decoded.yuv");
    let err =
        ffmpeg(&["-i", s(file), "-pix_fmt", pix_name(fmt), "-fps_mode", "passthrough", "-f", "rawvideo", s(&raw)]);
    assert!(err.trim().is_empty(), "ffmpeg reported errors decoding {}:\n{err}", file.display());
    let data = std::fs::read(&raw).unwrap();
    let frame = fmt.image_size(size.0, size.1);
    assert_eq!(data.len() % frame, 0, "decoded size is not a whole number of frames");
    data.chunks_exact(frame).map(<[u8]>::to_vec).collect()
}

/// Mean per-frame PSNR in dB over all planes.
fn psnr(a: &[Vec<u8>], b: &[Vec<u8>], fmt: PixelFormat) -> f64 {
    assert_eq!(a.len(), b.len(), "frame counts differ");
    let wide = fmt == PixelFormat::Yuv420p10le;
    let peak: f64 = if wide { 1023.0 } else { 255.0 };
    let mut total = 0.0;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len());
        let (mut sse, mut n) = (0f64, 0usize);
        if wide {
            for (p, q) in x.as_chunks::<2>().0.iter().zip(y.as_chunks::<2>().0) {
                let d = f64::from(u16::from_le_bytes([p[0], p[1]])) - f64::from(u16::from_le_bytes([q[0], q[1]]));
                sse += d * d;
                n += 1;
            }
        } else {
            for (p, q) in x.iter().zip(y) {
                let d = f64::from(*p) - f64::from(*q);
                sse += d * d;
            }
            n = x.len();
        }
        total += if sse == 0.0 { 100.0 } else { (10.0 * (peak * peak / (sse / n as f64)).log10()).min(100.0) };
    }
    total / a.len() as f64
}

/// Encode the same raw clip with ffmpeg's libsvtav1; returns `(file size, psnr)`.
fn ffmpeg_reference(
    dir: &TempDir,
    src: &Path,
    raw: &[Vec<u8>],
    fmt: PixelFormat,
    size: (usize, usize),
    extra: &[&str],
) -> (u64, f64) {
    let out = dir.path("ref.mkv");
    let mut args = vec![
        "-f".to_string(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        pix_name(fmt).into(),
        "-s".into(),
        format!("{}x{}", size.0, size.1),
        "-r".into(),
        "30".into(),
        "-i".into(),
        s(src).into(),
        "-c:v".into(),
        "libsvtav1".into(),
    ];
    args.extend(extra.iter().map(|a| a.to_string()));
    args.push(s(&out).into());
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    ffmpeg(&args);
    let decoded = ffmpeg_decode(dir, &out, fmt, size);
    (std::fs::metadata(&out).unwrap().len(), psnr(raw, &decoded, fmt))
}

// ---------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------

#[test]
fn registered_as_the_default_av1_encoder() {
    let reg = registry();
    if !have_bridge() {
        // The name then falls back to whatever encodes AV1 (the registry's alias rule).
        assert!(reg.encoder_by_name("libsvtav1").is_none_or(|d| d.name != "libsvtav1"));
        assert!(fffmpeg_svtav1::library_version().is_none());
        return;
    }
    let desc = reg.encoder_by_name("libsvtav1").expect("libsvtav1 is registered");
    assert_eq!(desc.id, CodecId::Av1);
    assert_eq!(desc.pix_fmts, &[PixelFormat::Yuv420p, PixelFormat::Yuv420p10le]);
    assert_eq!(reg.encoder(CodecId::Av1).unwrap().name, "libsvtav1", "must outrank librav1e");
    let version = fffmpeg_svtav1::library_version().unwrap();
    assert!(version.contains('.'), "odd library version '{version}'");
}

/// The headline case: same preset / crf as ffmpeg's libsvtav1, Matroska through the
/// workspace muxer, quality and size compared with ffmpeg's own encode.
fn compare_with_ffmpeg(tag: &str, fmt: PixelFormat, size: (usize, usize), frames: usize) {
    if !have_oracle() {
        return;
    }
    let dir = TempDir::new(tag);
    let (src, raw) = testsrc2(&dir, fmt, size, frames);
    let mut cfg = config(fmt, size, &[("preset", "10"), ("crf", "35")]);
    cfg.global_header = true;
    let mut enc = open(&cfg).unwrap();
    assert_eq!(enc.params().extradata.first(), Some(&0x81), "global_header must yield an av1C record");
    let packets = encode(enc.as_mut(), &frames_from(&raw, fmt, size));
    assert_packets_sane(&packets, frames);
    for p in &packets {
        assert_ne!(p.data[0] >> 3 & 0x0f, 2, "container form must not start with a temporal delimiter");
    }

    let mkv = dir.path("ours.mkv");
    write_mkv(&mkv, enc.as_ref(), &packets);
    let decoded = ffmpeg_decode(&dir, &mkv, fmt, size);
    assert_eq!(decoded.len(), frames, "ffmpeg decoded a different number of frames");
    let ours = psnr(&raw, &decoded, fmt);
    let our_size = std::fs::metadata(&mkv).unwrap().len();

    let probed = probe_packets(&mkv);
    assert_eq!(probed.len(), frames);
    assert!(probed[0].2, "first packet must be flagged as a keyframe");
    for w in probed.windows(2) {
        assert!(w[1].0 > w[0].0, "pts must be strictly increasing in the file");
        assert!(w[1].1 > w[0].1, "dts must be strictly increasing in the file");
    }

    if !ffmpeg_has_svtav1() || !same_library_version() {
        assert!(ours > 30.0, "{tag}: PSNR {ours:.2} dB is implausibly low");
        return;
    }
    let (ref_size, reference) = ffmpeg_reference(&dir, &src, &raw, fmt, size, &["-preset", "10", "-crf", "35"]);
    eprintln!("{tag}: ours {ours:.3} dB / {our_size} bytes, ffmpeg {reference:.3} dB / {ref_size} bytes");
    assert!(ours >= reference - 0.5, "{tag}: PSNR {ours:.3} dB is more than 0.5 dB below ffmpeg's {reference:.3} dB");
    assert!(
        ours <= reference + 0.5,
        "{tag}: PSNR {ours:.3} dB differs from ffmpeg's {reference:.3} dB: settings diverge"
    );
    let ratio = our_size as f64 / ref_size as f64;
    assert!((0.9..=1.1).contains(&ratio), "{tag}: size ratio {ratio:.3} vs ffmpeg");
}

#[test]
fn matches_ffmpeg_8bit() {
    compare_with_ffmpeg("cmp8", PixelFormat::Yuv420p, (640, 360), 60);
}

#[test]
fn matches_ffmpeg_10bit() {
    compare_with_ffmpeg("cmp10", PixelFormat::Yuv420p10le, (320, 240), 30);
}

#[test]
fn few_frames_flush() {
    if !have_oracle() {
        return;
    }
    for frames in [1usize, 2, 5] {
        let dir = TempDir::new("few");
        let fmt = PixelFormat::Yuv420p;
        let size = (320, 240);
        let (_, raw) = testsrc2(&dir, fmt, size, frames);
        let mut enc = open(&config(fmt, size, &[("preset", "10"), ("crf", "35")])).unwrap();
        assert!(enc.params().extradata.is_empty(), "no extradata without global_header");
        let packets = encode(enc.as_mut(), &frames_from(&raw, fmt, size));
        assert_packets_sane(&packets, frames);
        assert_eq!(packets[0].data[0] >> 3 & 0x0f, 2, "stream form starts with a temporal delimiter");
        let ivf = dir.path("out.ivf");
        write_ivf(&ivf, size, &packets);
        let decoded = ffmpeg_decode(&dir, &ivf, fmt, size);
        assert_eq!(decoded.len(), frames);
        let q = psnr(&raw, &decoded, fmt);
        assert!(q > 28.0, "{frames} frame(s): PSNR {q:.2} dB");
    }
}

#[test]
fn flush_without_frames_and_drop_mid_stream() {
    if !have_bridge() {
        return;
    }
    let fmt = PixelFormat::Yuv420p;
    let size = (320, 240);
    // Nothing sent: flush must end cleanly.
    let mut enc = open(&config(fmt, size, &[("preset", "12")])).unwrap();
    assert!(matches!(enc.receive_packet(), Err(Error::Again)));
    assert!(encode(enc.as_mut(), &[]).is_empty());
    assert!(enc.send_frame(&Frame::Video(VideoFrame::black(fmt, size.0, size.1))).is_err(), "frame after flush");
    drop(enc);
    // Dropped with pictures still inside the library and no flush.
    let mut enc = open(&config(fmt, size, &[("preset", "12")])).unwrap();
    for i in 0..3 {
        let mut f = VideoFrame::black(fmt, size.0, size.1);
        f.pts = Some(i);
        f.time_base = TB;
        enc.send_frame(&Frame::Video(f)).unwrap();
    }
    drop(enc);
    // Dropped after flush but before draining.
    let mut enc = open(&config(fmt, size, &[("preset", "12")])).unwrap();
    enc.send_frame(&Frame::Video(VideoFrame::black(fmt, size.0, size.1))).unwrap();
    enc.flush().unwrap();
    drop(enc);
}

#[test]
fn unusual_sizes() {
    if !have_oracle() {
        return;
    }
    let fmt = PixelFormat::Yuv420p;
    for size in [(322usize, 242usize), (321, 241), (130, 66), (64, 64)] {
        let dir = TempDir::new("sizes");
        let (_, raw) = testsrc2(&dir, fmt, size, 6);
        let mut enc = match open(&config(fmt, size, &[("preset", "10"), ("crf", "30")])) {
            Ok(enc) => enc,
            Err(e) => {
                // The library may refuse a size; then the error has to say so.
                let msg = e.to_string();
                assert!(msg.contains("libsvtav1"), "unclear error for {size:?}: {msg}");
                eprintln!("{size:?} rejected: {msg}");
                continue;
            }
        };
        let packets = encode(enc.as_mut(), &frames_from(&raw, fmt, size));
        assert_packets_sane(&packets, 6);
        let ivf = dir.path("out.ivf");
        write_ivf(&ivf, size, &packets);
        let decoded = ffmpeg_decode(&dir, &ivf, fmt, size);
        assert_eq!(decoded.len(), 6, "{size:?}");
        let q = psnr(&raw, &decoded, fmt);
        assert!(q > 28.0, "{size:?}: PSNR {q:.2} dB");
    }
    // Sizes no AV1 encoder takes must fail with a message, not crash.
    for size in [(0usize, 240usize), (320, 0), (70000, 240)] {
        let e = open(&config(fmt, size, &[])).err().expect("size must be rejected").to_string();
        assert!(e.contains("libsvtav1"), "{e}");
    }
}

#[test]
fn padded_and_tight_planes() {
    if !have_oracle() {
        return;
    }
    for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv420p10le] {
        let dir = TempDir::new("stride");
        let size = (322, 242);
        let (_, raw) = testsrc2(&dir, fmt, size, 4);
        let mut frames = frames_from(&raw, fmt, size);
        for (n, f) in frames.iter_mut().enumerate() {
            for (i, plane) in f.planes.iter_mut().enumerate() {
                let row = fmt.plane_row_bytes(i, size.0);
                let rows = fmt.plane_height(i, size.1);
                // Wider stride (odd byte counts included), and on some frames a last
                // row that stops at the picture edge.
                let stride = row + 7 + n;
                let mut data = vec![0xa5u8; stride * rows];
                for y in 0..rows {
                    data[y * stride..y * stride + row].copy_from_slice(&plane.data[y * plane.stride..][..row]);
                }
                if n % 2 == 1 {
                    data.truncate(stride * (rows - 1) + row);
                }
                plane.data = data.into();
                plane.stride = stride;
            }
        }
        let mut enc = open(&config(fmt, size, &[("preset", "10"), ("crf", "30")])).unwrap();
        let packets = encode(enc.as_mut(), &frames);
        let ivf = dir.path("out.ivf");
        write_ivf(&ivf, size, &packets);
        let decoded = ffmpeg_decode(&dir, &ivf, fmt, size);
        let q = psnr(&raw, &decoded, fmt);
        assert!(q > 28.0, "{fmt}: PSNR {q:.2} dB with padded strides");

        // A plane that is too small is an error, never an out-of-bounds read.
        let mut short = frames_from(&raw, fmt, size).remove(0);
        short.planes[1].data.truncate(10);
        let mut enc = open(&config(fmt, size, &[("preset", "12")])).unwrap();
        assert!(enc.send_frame(&Frame::Video(short)).is_err());
        let wrong = VideoFrame::black(fmt, 320, 240);
        assert!(enc.send_frame(&Frame::Video(wrong)).is_err());
    }
}

#[test]
fn options() {
    if !have_oracle() {
        return;
    }
    let fmt = PixelFormat::Yuv420p;
    let size = (320, 240);
    let dir = TempDir::new("opts");
    let (_, raw) = testsrc2(&dir, fmt, size, 30);
    let frames = frames_from(&raw, fmt, size);
    let run = |opts: &[(&str, &str)], bit_rate: u64| -> Vec<Packet> {
        let mut cfg = config(fmt, size, opts);
        cfg.params.bit_rate = bit_rate;
        let mut enc = open(&cfg).unwrap();
        let packets = encode(enc.as_mut(), &frames);
        assert_packets_sane(&packets, frames.len());
        packets
    };
    let total = |p: &[Packet]| p.iter().map(|p| p.data.len()).sum::<usize>();

    // g: keyframes exactly every 10 frames.
    let keys: Vec<usize> =
        run(&[("preset", "10"), ("g", "10")], 0).iter().enumerate().filter(|(_, p)| p.key).map(|(i, _)| i).collect();
    assert_eq!(keys, [0, 10, 20], "g=10");

    // crf: lower is bigger.
    let (lo, hi) =
        (total(&run(&[("preset", "10"), ("crf", "20")], 0)), total(&run(&[("preset", "10"), ("crf", "50")], 0)));
    assert!(lo > hi * 2, "crf 20 ({lo} bytes) should be far larger than crf 50 ({hi} bytes)");

    // qp, threads and library parameters are accepted and produce decodable streams.
    for opts in [
        &[("preset", "10"), ("qp", "40")][..],
        &[("preset", "10"), ("threads", "2")][..],
        &[("preset", "-2")][..],
        &[("preset", "8"), ("svtav1-params", "tune=0:enable-tf=0:keyint=15")][..],
    ] {
        let packets = run(opts, 0);
        let ivf = dir.path("opt.ivf");
        write_ivf(&ivf, size, &packets);
        assert_eq!(ffmpeg_decode(&dir, &ivf, fmt, size).len(), frames.len(), "{opts:?}");
    }
    let keys = run(&[("preset", "8"), ("g", "100"), ("svtav1-params", "keyint=15")], 0);
    assert!(keys[15].key, "svtav1-params must override g");

    // Bit rate mode: a tenfold target gives a clearly larger stream.
    let (small, large) = (total(&run(&[("preset", "10")], 150_000)), total(&run(&[("preset", "10")], 1_500_000)));
    assert!(large > small * 2, "150 kb/s gave {small} bytes, 1500 kb/s gave {large} bytes");

    // Bad values are errors that name the encoder.
    for opts in [
        &[("preset", "14")][..],
        &[("preset", "fast")][..],
        &[("crf", "999")][..],
        &[("svtav1-params", "no-such-option=1")][..],
        &[("svtav1-params", "novalue")][..],
        &[("svtav1-params", "tune=banana")][..],
    ] {
        let e = open(&config(fmt, size, opts)).err().unwrap_or_else(|| panic!("{opts:?} must be rejected")).to_string();
        assert!(e.contains("libsvtav1"), "{opts:?}: {e}");
    }
    let mut cfg = config(PixelFormat::Yuv444p, size, &[]);
    cfg.params.pix_fmt = Some(PixelFormat::Yuv444p);
    assert!(open(&cfg).is_err(), "yuv444p is not supported by the library");
}

/// Short encodes that end in every way an application can end them, several at a time. The
/// failure this looks for is a crash or a hang. `FFFMPEG_SVTAV1_STRESS` sets their number.
#[test]
fn encoders_end_safely_at_any_point() {
    if !have_bridge() {
        return;
    }
    let total: usize = std::env::var("FFFMPEG_SVTAV1_STRESS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| loop {
                let n = next.fetch_add(1, Ordering::Relaxed);
                if n >= total {
                    break;
                }
                let fmt = PixelFormat::Yuv420p;
                let size = (128, 96);
                let mut enc = open(&config(fmt, size, &[("preset", "12")])).unwrap();
                let frames = [0usize, 1, 2, 3, 7, 20][n / 5 % 6];
                for i in 0..frames {
                    let mut f = VideoFrame::black(fmt, size.0, size.1);
                    f.pts = Some(i as i64);
                    f.time_base = TB;
                    enc.send_frame(&Frame::Video(f)).unwrap();
                }
                match n % 5 {
                    // To the end, as an application should.
                    0 | 1 => {
                        enc.flush().unwrap();
                        let mut packets = 0;
                        loop {
                            match enc.receive_packet() {
                                Ok(_) => packets += 1,
                                Err(Error::Eof) => break,
                                Err(e) => panic!("{e}"),
                            }
                        }
                        assert_eq!(packets, frames);
                    }
                    // Dropped in the middle of the stream.
                    2 => {}
                    // Dropped with everything still to fetch.
                    3 => enc.flush().unwrap(),
                    // Dropped after the first packet.
                    _ => {
                        enc.flush().unwrap();
                        assert_eq!(enc.receive_packet().is_ok(), frames > 0);
                    }
                }
            });
        }
    });
}

#[test]
fn timestamps_follow_the_frames() {
    if !have_bridge() {
        return;
    }
    let fmt = PixelFormat::Yuv420p;
    let size = (320, 240);
    let tb = Rational::new(1, 90_000);
    let mut params = CodecParameters::video(CodecId::Av1, size.0, size.1, fmt);
    params.frame_rate = Rational::new(30_000, 1001);
    let mut cfg = EncoderConfig::new(params, tb);
    cfg.options.set("preset", "12");
    let mut enc = open(&cfg).unwrap();
    // Frames arrive in milliseconds, starting late, with an irregular gap.
    let ms = Rational::new(1, 1000);
    let stamps = [1000i64, 1033, 1067, 1100, 1300, 1333, 1367];
    let frames: Vec<VideoFrame> = stamps
        .iter()
        .map(|&t| {
            let mut f = VideoFrame::black(fmt, size.0, size.1);
            f.pts = Some(t);
            f.time_base = ms;
            f
        })
        .collect();
    let packets = encode(enc.as_mut(), &frames);
    let got: Vec<i64> = packets.iter().map(|p| p.pts.unwrap()).collect();
    let want: Vec<i64> = stamps.iter().map(|&t| t * 90).collect();
    assert_eq!(got, want);
    assert!(packets.iter().all(|p| p.time_base == tb && p.dts == p.pts && p.duration == 3003));
    assert_eq!(enc.params().frame_rate, Rational::new(30_000, 1001));
}

/// The `av1C` record must agree with the workspace's own OBU code, and the workspace
/// AV1 decoder must accept the packets (so remuxing / transcoding inside FFFmpeg works).
#[test]
fn av1c_and_workspace_decoder() {
    if !have_bridge() {
        return;
    }
    use fffmpeg_codecs_video::obu;
    for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv420p10le] {
        let size = (322, 242);
        let mut cfg = config(fmt, size, &[("preset", "10"), ("crf", "30")]);
        cfg.global_header = true;
        let mut enc = open(&cfg).unwrap();
        let extradata = enc.params().extradata.clone();
        assert_eq!(extradata[0], 0x81);
        let seq = obu::find_sequence_header(obu::config_obus(&extradata)).expect("av1C holds a sequence header");
        assert_eq!(obu::build_av1c(&seq).unwrap(), extradata, "av1C differs from the workspace builder");
        let parsed = obu::parse_sequence_header(seq.payload).unwrap();
        assert_eq!(usize::from(parsed.bit_depth), if fmt == PixelFormat::Yuv420p { 8 } else { 10 });

        let frames: Vec<VideoFrame> = (0..5)
            .map(|i| {
                let mut f = VideoFrame::black(fmt, size.0, size.1);
                f.pts = Some(i);
                f.time_base = TB;
                f
            })
            .collect();
        let packets = encode(enc.as_mut(), &frames);
        let reg = registry();
        let Some(desc) = reg.decoder(CodecId::Av1) else {
            eprintln!("no AV1 decoder in the workspace build: skipping the decode half");
            continue;
        };
        let mut dec = (desc.decoder.unwrap())(enc.params(), &Options::new()).unwrap();
        let mut decoded = 0;
        let mut drain = |dec: &mut dyn fffmpeg_core::Decoder| loop {
            match dec.receive_frame() {
                Ok(Frame::Video(v)) => {
                    assert_eq!((v.width, v.height, v.format), (size.0, size.1, fmt));
                    decoded += 1;
                }
                Ok(_) => panic!("audio frame from a video decoder"),
                Err(Error::Again) | Err(Error::Eof) => break,
                Err(e) => panic!("receive_frame: {e}"),
            }
        };
        for p in &packets {
            dec.send_packet(p).unwrap();
            drain(dec.as_mut());
        }
        dec.flush().unwrap();
        drain(dec.as_mut());
        assert_eq!(decoded, 5, "{fmt}");
    }
}
