//! In-crate test harness: builds filters through a [`Registry`], pushes frames the way
//! the graph does, and compares against the system `ffmpeg` when it is installed.
#![allow(dead_code)]
use fffmpeg_core::pixconv;
use fffmpeg_core::{Filter, Frame, LinkInfo, PixelFormat, Rational, Registry, Result, VideoFrame};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub fn registry() -> Registry {
    let mut r = Registry::new();
    crate::register(&mut r);
    r
}

/// Deterministic test picture: smooth gradients, a moving diagonal pattern, hard edges
/// and a little noise. `t` moves the content (use the frame index).
pub fn pattern(fmt: PixelFormat, w: usize, h: usize, t: usize) -> VideoFrame {
    let mut f = VideoFrame::new(fmt, w, h);
    let mut seed = 0x1234_5678u32 ^ (t as u32).wrapping_mul(0x9E37_79B9);
    let n = fmt.desc().planes as usize;
    for p in 0..n {
        let rb = fmt.plane_row_bytes(p, w);
        let ph = fmt.plane_height(p, h);
        let stride = f.planes[p].stride;
        let chroma = fmt.is_yuv() && (p == 1 || p == 2);
        let alpha = fmt.is_yuv() && p == 3;
        for y in 0..ph {
            let row = &mut f.planes[p].data[y * stride..y * stride + rb];
            for (x, v) in row.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = ((seed >> 24) & 7) as i32 - 3;
                let val = if alpha {
                    255 - ((x + y) % 64) as i32
                } else if chroma {
                    128 + (((x * 3 + t * 2) % 97) as i32 - 48) + (((y * 5) % 61) as i32 - 30) * (p as i32 * 2 - 3) / 2
                } else {
                    let grad = (x * 160 / rb.max(1)) as i32 + (y * 60 / ph.max(1)) as i32;
                    let wave = (((x + 2 * y + 3 * t) % 48) as i32 - 24).abs() * 2;
                    let block = if ((x / 16) + (y / 16) + t / 4) % 5 == 0 { 40 } else { 0 };
                    20 + grad + wave / 2 + block + noise
                };
                *v = val.clamp(if fmt.is_yuv() && !alpha { 16 } else { 0 }, if chroma { 240 } else { 255 }) as u8;
                if fmt.is_yuv() && p == 0 && *v > 235 {
                    *v = 235;
                }
            }
        }
    }
    if fmt == PixelFormat::Pal8 {
        for i in 0..256 {
            f.planes[1].data[i * 4..i * 4 + 4].copy_from_slice(&[i as u8, (255 - i) as u8, (i * 7) as u8, 255]);
        }
    }
    f.pts = Some(t as i64);
    f.duration = 1;
    f.time_base = Rational::new(1, 25);
    f
}

/// `n` consecutive [`pattern`] frames at 25 fps (pts = 0, 1, 2 ... in 1/25).
pub fn clip(fmt: PixelFormat, w: usize, h: usize, n: usize) -> Vec<VideoFrame> {
    (0..n).map(|i| pattern(fmt, w, h, i)).collect()
}

/// A frame where every sample of plane `p` is `vals[p]`.
pub fn solid(fmt: PixelFormat, w: usize, h: usize, vals: &[u8]) -> VideoFrame {
    let mut f = VideoFrame::new(fmt, w, h);
    for (p, pl) in f.planes.iter_mut().enumerate() {
        if fmt == PixelFormat::Pal8 && p == 1 {
            continue;
        }
        let comps = if fmt.desc().planes == 1 { vals.len() } else { 1 };
        if comps > 1 {
            for (i, v) in pl.data.iter_mut().enumerate() {
                *v = vals[i % comps];
            }
        } else {
            pl.data.fill(vals[p.min(vals.len() - 1)]);
        }
    }
    f.pts = Some(0);
    f.duration = 1;
    f.time_base = Rational::new(1, 25);
    f
}

pub fn link_for(f: &VideoFrame) -> LinkInfo {
    let mut l = LinkInfo::video(f.width, f.height, f.format, Rational::new(25, 1), f.time_base);
    l.color = f.color;
    l.sar = f.sar;
    l
}

/// An instantiated and configured filter plus the formats negotiated for it.
pub struct Harness {
    pub filter: Box<dyn Filter>,
    pub out_links: Vec<LinkInfo>,
    in_fmts: Vec<PixelFormat>,
}

impl Harness {
    /// Create `name=args` and configure it for inputs shaped like `protos` (one per pad).
    /// Like the graph, frames whose format the filter does not accept are converted to
    /// the first accepted format.
    pub fn new(name: &str, args: &str, protos: &[&VideoFrame]) -> Result<Harness> {
        let reg = registry();
        let mut filter = reg.make_filter(name, args)?;
        assert_eq!(filter.inputs().len(), protos.len(), "{name}: wrong number of inputs");
        let mut links = Vec::new();
        let mut in_fmts = Vec::new();
        for (pad, p) in protos.iter().enumerate() {
            let mut l = link_for(p);
            if let Some(acc) = filter.accepted_pix_fmts(pad) {
                assert!(!acc.is_empty(), "{name}: empty accepted_pix_fmts");
                if !acc.contains(&l.pix_fmt) {
                    l.pix_fmt = acc[0];
                }
            }
            in_fmts.push(l.pix_fmt);
            links.push(l);
        }
        let out_links = filter.configure(&links)?;
        Ok(Harness { filter, out_links, in_fmts })
    }

    fn adapt(&self, pad: usize, f: VideoFrame) -> VideoFrame {
        if f.format == self.in_fmts[pad] {
            f
        } else {
            let mut c = pixconv::convert(&f, self.in_fmts[pad]).expect("pixel format conversion");
            c.copy_props(&f);
            c
        }
    }

    /// Push a frame on `pad`, returning the frames produced on output pad 0.
    pub fn push(&mut self, pad: usize, f: VideoFrame) -> Result<Vec<VideoFrame>> {
        let f = self.adapt(pad, f);
        let mut out = Vec::new();
        self.filter.push(pad, Frame::Video(f), &mut out)?;
        Ok(videos(out))
    }

    /// Signal EOF on every input and flush.
    pub fn finish(&mut self) -> Result<Vec<VideoFrame>> {
        let mut out = Vec::new();
        for pad in 0..self.in_fmts.len() {
            self.filter.input_eof(pad, &mut out)?;
        }
        self.filter.flush(&mut out)?;
        Ok(videos(out))
    }
}

fn videos(out: Vec<(usize, Frame)>) -> Vec<VideoFrame> {
    out.into_iter().filter(|(pad, _)| *pad == 0).map(|(_, f)| f.into_video().expect("video frame")).collect()
}

/// Run a single-input filter over `frames` and collect everything it outputs.
pub fn run(name: &str, args: &str, frames: Vec<VideoFrame>) -> Result<Vec<VideoFrame>> {
    assert!(!frames.is_empty());
    let mut h = Harness::new(name, args, &[&frames[0]])?;
    let mut out = Vec::new();
    for f in frames {
        out.extend(h.push(0, f)?);
    }
    out.extend(h.finish()?);
    Ok(out)
}

/// Run a filter and unwrap (for tests where failure is a bug).
pub fn run_ok(name: &str, args: &str, frames: Vec<VideoFrame>) -> Vec<VideoFrame> {
    match run(name, args, frames) {
        Ok(v) => v,
        Err(e) => panic!("{name}={args} failed: {e}"),
    }
}

/// Run a two-input filter, feeding the inputs alternately (pad 0 first).
pub fn run2(name: &str, args: &str, a: Vec<VideoFrame>, b: Vec<VideoFrame>) -> Result<Vec<VideoFrame>> {
    let mut h = Harness::new(name, args, &[&a[0], &b[0]])?;
    let mut out = Vec::new();
    let (mut ia, mut ib) = (a.into_iter(), b.into_iter());
    loop {
        let (fa, fb) = (ia.next(), ib.next());
        if fa.is_none() && fb.is_none() {
            break;
        }
        if let Some(f) = fa {
            out.extend(h.push(0, f)?);
        }
        if let Some(f) = fb {
            out.extend(h.push(1, f)?);
        }
    }
    out.extend(h.finish()?);
    Ok(out)
}

/// Do two frames hold identical visible pixels (ignoring stride padding)?
pub fn same_pixels(a: &VideoFrame, b: &VideoFrame) -> bool {
    a.format == b.format && a.width == b.width && a.height == b.height && a.to_packed_bytes() == b.to_packed_bytes()
}

/// Assert that `name=args` passes pixels, pts, duration and time base through untouched.
pub fn assert_identity(name: &str, args: &str, fmt: PixelFormat) {
    let input = clip(fmt, 64, 48, 3);
    let out = run_ok(name, args, input.clone());
    assert_eq!(out.len(), input.len(), "{name}={args}: frame count");
    for (i, (a, b)) in input.iter().zip(&out).enumerate() {
        assert!(same_pixels(a, b), "{name}={args}: frame {i} is not bit-exact");
        assert_eq!(a.pts, b.pts, "{name}={args}: pts");
        assert_eq!(a.duration, b.duration, "{name}={args}: duration");
        assert_eq!((a.time_base.num, a.time_base.den), (b.time_base.num, b.time_base.den), "{name}={args}: time base");
    }
}

/// Assert that timestamps pass through (for filters that change pixels).
pub fn assert_timestamps(name: &str, args: &str, fmt: PixelFormat) {
    let input = clip(fmt, 64, 48, 4);
    let out = run_ok(name, args, input.clone());
    assert_eq!(out.len(), input.len(), "{name}={args}: frame count");
    for (a, b) in input.iter().zip(&out) {
        assert_eq!(a.pts, b.pts, "{name}={args}: pts");
        assert_eq!((a.time_base.num, a.time_base.den), (b.time_base.num, b.time_base.den), "{name}={args}: time base");
        assert_eq!((a.width, a.height), (b.width, b.height));
    }
}

/// PSNR in dB over all bytes of all planes (`f64::INFINITY` when identical).
pub fn psnr(a: &VideoFrame, b: &VideoFrame) -> f64 {
    assert_eq!(a.format, b.format, "psnr: formats differ");
    assert_eq!((a.width, a.height), (b.width, b.height), "psnr: sizes differ");
    let (x, y) = (a.to_packed_bytes(), b.to_packed_bytes());
    let sse: u64 = x.iter().zip(&y).map(|(p, q)| ((*p as i64 - *q as i64).pow(2)) as u64).sum();
    if sse == 0 {
        return f64::INFINITY;
    }
    10.0 * (255.0f64 * 255.0 * x.len() as f64 / sse as f64).log10()
}

/// Largest absolute sample difference.
pub fn max_diff(a: &VideoFrame, b: &VideoFrame) -> u8 {
    let (x, y) = (a.to_packed_bytes(), b.to_packed_bytes());
    x.iter().zip(&y).map(|(p, q)| p.abs_diff(*q)).max().unwrap_or(0)
}

/// Lowest per-frame PSNR of two clips.
pub fn min_psnr(a: &[VideoFrame], b: &[VideoFrame]) -> f64 {
    assert_eq!(a.len(), b.len(), "clips have different lengths");
    a.iter().zip(b).map(|(x, y)| psnr(x, y)).fold(f64::INFINITY, f64::min)
}

/// The samples of every plane of `f` except a border of `mx` samples left and right and
/// `my` rows top and bottom (of each plane, whatever its subsampling).
pub fn interior_bytes(f: &VideoFrame, mx: usize, my: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, plane) in f.planes.iter().enumerate() {
        let (w, h) = (f.format.plane_width(i, f.width), f.format.plane_height(i, f.height));
        let row = f.format.plane_row_bytes(i, f.width);
        let skip = mx * (row / w.max(1));
        if h <= 2 * my || row <= 2 * skip {
            continue;
        }
        for y in my..h - my {
            out.extend_from_slice(&plane.row(y)[skip..row - skip]);
        }
    }
    out
}

/// [`min_psnr`] over the interior of the frames (see [`interior_bytes`]).
pub fn min_interior_psnr(a: &[VideoFrame], b: &[VideoFrame], mx: usize, my: usize) -> f64 {
    assert_eq!(a.len(), b.len(), "clips have different lengths");
    let one = |x: &VideoFrame, y: &VideoFrame| {
        assert_eq!((x.format, x.width, x.height), (y.format, y.width, y.height), "psnr: frames differ in shape");
        let (p, q) = (interior_bytes(x, mx, my), interior_bytes(y, mx, my));
        assert!(!p.is_empty(), "nothing left to compare inside a {mx}x{my} border");
        let sse: u64 = p.iter().zip(&q).map(|(p, q)| ((*p as i64 - *q as i64).pow(2)) as u64).sum();
        if sse == 0 {
            f64::INFINITY
        } else {
            10.0 * (255.0f64 * 255.0 * p.len() as f64 / sse as f64).log10()
        }
    };
    a.iter().zip(b).map(|(x, y)| one(x, y)).fold(f64::INFINITY, f64::min)
}

// ---------------------------------------------------------------------------------------
// ffmpeg oracle
// ---------------------------------------------------------------------------------------

pub fn ffmpeg_path() -> Option<PathBuf> {
    for c in ["ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"] {
        let ok = Command::new(c)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            return Some(PathBuf::from(c));
        }
    }
    None
}

/// `(major, minor)` of the system ffmpeg. `None` without ffmpeg and for builds that do not
/// carry a release number (git snapshots, which are newer than any release we care about).
pub fn ffmpeg_version() -> Option<(u32, u32)> {
    ffmpeg_release().map(|v| (v.0, v.1))
}

/// The same with the third number (0 when there is none).
pub fn ffmpeg_release() -> Option<(u32, u32, u32)> {
    static VERSION: std::sync::OnceLock<Option<(u32, u32, u32)>> = std::sync::OnceLock::new();
    *VERSION.get_or_init(|| {
        let out = Command::new(ffmpeg_path()?).arg("-version").stderr(Stdio::null()).output().ok()?;
        // "ffmpeg version 8.0.1-3ubuntu2 Copyright ...", "ffmpeg version n8.1.2-..."
        let text = String::from_utf8_lossy(&out.stdout);
        let word = text.strip_prefix("ffmpeg version ")?.split_whitespace().next()?;
        let word = word.trim_start_matches('n');
        let number = &word[..word.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(word.len())];
        let mut nums = number.split('.').map(|n| n.parse().ok());
        Some((nums.next()??, nums.next()??, nums.next().flatten().unwrap_or(0)))
    })
}

/// True when the system ffmpeg is a release older than `major.minor`.
pub fn ffmpeg_older_than(major: u32, minor: u32) -> bool {
    ffmpeg_version().is_some_and(|v| v < (major, minor))
}

/// True, with a note, when the system ffmpeg is a release before 8: it gives other output
/// than the version we follow for `what`, and comparing says nothing.
pub fn differs_before_8(what: &str) -> bool {
    let old = ffmpeg_older_than(8, 0);
    if old {
        let (major, minor) = ffmpeg_version().unwrap_or_default();
        eprintln!("skipping {what}: ffmpeg {major}.{minor} is installed, the output changed before ffmpeg 8");
    }
    old
}

/// Filters ffmpeg implements in vf_convolution.c (`roberts` too, but its 2x2 kernel never
/// reaches the right or bottom edge).
const CONVOLUTION_FAMILY: [&str; 5] = ["convolution", "sobel", "prewitt", "kirsch", "scharr"];

/// A file path as the value of a filter option. `:` separates options and `\\` escapes
/// there, so a Windows path is written with forward slashes and an escaped drive colon
/// (`C\\:/Windows/Fonts/arial.ttf`), exactly as it has to be for ffmpeg.
pub fn arg_path(p: impl AsRef<std::path::Path>) -> String {
    p.as_ref().to_string_lossy().replace('\\', "/").replace(':', "\\:")
}

/// A unique scratch directory under the system temp dir, removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "fffmpeg-vfx-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).expect("create temp dir");
        TempDir(d)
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

/// Run the system ffmpeg with `-vf vf` over `frames` (fed as rawvideo at 25 fps) and read
/// back the result as `out_fmt` frames of `out_w`×`out_h`. `None` when ffmpeg is missing.
/// `extra_out` are extra output options (e.g. `["-fps_mode", "passthrough"]`).
pub fn ffmpeg_vf_ex(
    vf: &str,
    frames: &[VideoFrame],
    out_fmt: PixelFormat,
    out_w: usize,
    out_h: usize,
    extra_out: &[&str],
) -> Option<Vec<VideoFrame>> {
    let ff = ffmpeg_path()?;
    let dir = TempDir::new("oracle");
    let (inp, outp) = (dir.path("in.raw"), dir.path("out.raw"));
    let first = &frames[0];
    let mut raw = Vec::new();
    for f in frames {
        f.write_packed(&mut raw);
    }
    std::fs::write(&inp, &raw).expect("write raw input");
    let mut cmd = Command::new(ff);
    // One filter thread: with several, the output of ffmpeg 8.0.1's `colorlevels` changes
    // from run to run on a loaded machine (up to 23 of 12,000 runs on Ubuntu CI, none
    // with one thread).
    cmd.args(["-v", "error", "-y", "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", first.format.name()])
        .args(["-s", &format!("{}x{}", first.width, first.height), "-r", "25", "-i"])
        .arg(&inp)
        .args(["-vf", vf, "-fps_mode", "passthrough"])
        .args(extra_out)
        .args(["-f", "rawvideo", "-pix_fmt", out_fmt.name()])
        .arg(&outp);
    let res = cmd.stdin(Stdio::null()).output().expect("run ffmpeg");
    assert!(res.status.success(), "ffmpeg -vf '{vf}' failed: {}", String::from_utf8_lossy(&res.stderr));
    let data = std::fs::read(&outp).expect("read ffmpeg output");
    let size = out_fmt.image_size(out_w, out_h);
    assert!(size > 0 && data.len() % size == 0, "ffmpeg output size {} is not a multiple of {size}", data.len());
    let mut out = Vec::new();
    for (i, chunk) in data.chunks_exact(size).enumerate() {
        let mut f = VideoFrame::from_packed_bytes(out_fmt, out_w, out_h, chunk).expect("frame");
        f.pts = Some(i as i64);
        f.time_base = Rational::new(1, 25);
        out.push(f);
    }
    Some(out)
}

/// [`ffmpeg_vf_ex`] with the output shaped like the input.
pub fn ffmpeg_vf(vf: &str, frames: &[VideoFrame]) -> Option<Vec<VideoFrame>> {
    let f = &frames[0];
    ffmpeg_vf_ex(vf, frames, f.format, f.width, f.height, &[])
}

/// Run `name=args` here and `-vf vf` in ffmpeg on the same frames and return the lowest
/// per-frame PSNR (`None` = ffmpeg not installed → the caller should skip).
pub fn compare_with_ffmpeg(name: &str, args: &str, vf: &str, frames: &[VideoFrame]) -> Option<f64> {
    let theirs = ffmpeg_vf(vf, frames)?;
    let ours = run_ok(name, args, frames.to_vec());
    assert_eq!(ours.len(), theirs.len(), "{name}={args}: frame count differs from ffmpeg");
    let ours: Vec<VideoFrame> = ours
        .into_iter()
        .map(|f| if f.format == theirs[0].format { f } else { pixconv::convert(&f, theirs[0].format).unwrap() })
        .collect();
    // ffmpeg before 8.1 repeats the edge sample at the right and bottom edges of
    // vf_convolution filters, where 8.1 (and every version at the left and top edges)
    // mirrors. We follow 8.1; against an older ffmpeg only the samples no kernel (up to
    // 7x7) can reach from those edges are comparable.
    if CONVOLUTION_FAMILY.contains(&name) && ffmpeg_older_than(8, 1) {
        eprintln!("note: ffmpeg older than 8.1: comparing {name}={args} without a 4 sample border");
        return Some(min_interior_psnr(&ours, &theirs, 4, 4));
    }
    Some(min_psnr(&ours, &theirs))
}

/// Assert `name=args` matches ffmpeg's `-vf vf` with at least `min_db` dB on every frame.
/// Skips (with a note) when ffmpeg is not installed. Returns the measured PSNR.
pub fn assert_matches_ffmpeg(name: &str, args: &str, vf: &str, frames: &[VideoFrame], min_db: f64) -> Option<f64> {
    match compare_with_ffmpeg(name, args, vf, frames) {
        None => {
            eprintln!("skipping ffmpeg comparison for {name}: ffmpeg not found");
            None
        }
        Some(db) => {
            eprintln!("{name}={args}: PSNR vs ffmpeg = {db:.2} dB");
            assert!(db >= min_db, "{name}={args}: PSNR vs ffmpeg {db:.2} dB < {min_db} dB");
            Some(db)
        }
    }
}

// ---------------------------------------------------------------------------------------
// Throughput
// ---------------------------------------------------------------------------------------

/// Frames per second of `name=args` on `n` distinct `w`×`h` yuv420p frames (filter time only).
pub fn bench_fps(name: &str, args: &str, w: usize, h: usize, n: usize) -> f64 {
    let frames: Vec<VideoFrame> = (0..4).map(|i| pattern(PixelFormat::Yuv420p, w, h, i)).collect();
    let mut hn = Harness::new(name, args, &[&frames[0]]).expect("bench filter");
    // Warm up (thread pool, tables).
    let mut warm = frames[0].clone();
    warm.pts = Some(0);
    let _ = hn.push(0, warm).unwrap();
    let inputs: Vec<VideoFrame> = (0..n)
        .map(|i| {
            let mut f = frames[i % frames.len()].clone();
            f.pts = Some(i as i64 + 1);
            f
        })
        .collect();
    let t = Instant::now();
    let mut produced = 0;
    for f in inputs {
        produced += hn.push(0, f).unwrap().len();
    }
    produced += hn.finish().unwrap().len();
    let dt = t.elapsed().as_secs_f64();
    std::hint::black_box(produced);
    n as f64 / dt.max(1e-9)
}

/// Frames per second ffmpeg spends in `-vf vf` on `w`×`h` yuv420p (decode/IO baseline
/// measured with `-vf null` and subtracted). `None` when ffmpeg is missing.
pub fn ffmpeg_fps(vf: &str, w: usize, h: usize, n: usize) -> Option<f64> {
    let ff = ffmpeg_path()?;
    let dir = TempDir::new("bench");
    let inp = dir.path("in.yuv");
    let mut raw = Vec::new();
    for i in 0..n {
        pattern(PixelFormat::Yuv420p, w, h, i % 4).write_packed(&mut raw);
    }
    std::fs::write(&inp, &raw).ok()?;
    drop(raw);
    let time = |vf: &str| -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t = Instant::now();
            let ok = Command::new(&ff)
                .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .args(["-s", &format!("{w}x{h}"), "-r", "25", "-i"])
                .arg(&inp)
                .args(["-vf", vf, "-f", "null", "-"])
                .stdin(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            assert!(ok, "ffmpeg bench run failed for -vf {vf}");
            best = best.min(t.elapsed().as_secs_f64());
        }
        best
    };
    let base = time("null");
    let with = time(vf);
    Some(n as f64 / (with - base).max(1e-4))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_is_deterministic_and_legal() {
        let a = pattern(PixelFormat::Yuv420p, 64, 48, 2);
        let b = pattern(PixelFormat::Yuv420p, 64, 48, 2);
        assert!(same_pixels(&a, &b));
        assert!(psnr(&a, &b).is_infinite());
        assert!(!same_pixels(&a, &pattern(PixelFormat::Yuv420p, 64, 48, 3)));
        assert!(a.planes[0].data.iter().all(|v| (16..=235).contains(v)));
        assert!(a.planes[1].data.iter().all(|v| (16..=240).contains(v)));
    }

    #[test]
    fn ffmpeg_roundtrip_of_raw_frames() {
        let frames = clip(PixelFormat::Yuv420p, 32, 16, 2);
        if let Some(out) = ffmpeg_vf("null", &frames) {
            assert_eq!(out.len(), 2);
            assert!(same_pixels(&out[0], &frames[0]) && same_pixels(&out[1], &frames[1]));
        }
    }
}
