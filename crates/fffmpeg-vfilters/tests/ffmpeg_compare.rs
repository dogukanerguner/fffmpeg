//! Comparisons against the reference `ffmpeg` binary. Every test is skipped when ffmpeg
//! is not installed.
use fffmpeg_core::{Frame, LinkInfo, PixelFormat, Rational, Registry, VideoFrame};
use std::path::{Path, PathBuf};
use std::process::Command;

fn ffmpeg() -> Option<PathBuf> {
    for cand in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg", "ffmpeg"] {
        if Command::new(cand).arg("-version").output().map(|o| o.status.success()).unwrap_or(false) {
            return Some(PathBuf::from(cand));
        }
    }
    eprintln!("ffmpeg not found: skipping comparison test");
    None
}

/// A unique scratch directory, removed on drop.
struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("fffmpeg-vfilters-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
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

fn run(cmd: &mut Command) {
    let out = cmd.output().expect("run ffmpeg");
    assert!(out.status.success(), "ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
}

/// Render `frames` frames of a lavfi source to raw video.
fn make_input(ff: &Path, dir: &TempDir, name: &str, src: &str, fmt: &str, frames: usize) -> PathBuf {
    let p = dir.path(name);
    run(Command::new(ff)
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", src, "-frames:v", &frames.to_string()])
        .args(["-pix_fmt", fmt, "-f", "rawvideo"])
        .arg(&p));
    p
}

/// Run `ffmpeg -vf filter` over a raw file and return the raw output.
fn ffmpeg_filter(
    ff: &Path,
    dir: &TempDir,
    input: &Path,
    fmt: &str,
    w: usize,
    h: usize,
    filter: &str,
    out_fmt: &str,
) -> Vec<u8> {
    let out = dir.path("out.raw");
    run(Command::new(ff)
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt, "-s", &format!("{w}x{h}"), "-r", "25", "-i"])
        .arg(input)
        .args(["-vf", filter, "-pix_fmt", out_fmt, "-f", "rawvideo"])
        .arg(&out));
    std::fs::read(&out).expect("read ffmpeg output")
}

fn registry() -> Registry {
    let mut r = Registry::new();
    fffmpeg_vfilters::register(&mut r);
    r
}

fn read_frames(path: &Path, fmt: PixelFormat, w: usize, h: usize) -> Vec<VideoFrame> {
    let data = std::fs::read(path).expect("read input");
    let size = VideoFrame::new(fmt, w, h).to_packed_bytes().len();
    data.chunks_exact(size)
        .enumerate()
        .map(|(i, c)| {
            let mut f = VideoFrame::from_packed_bytes(fmt, w, h, c).expect("frame");
            f.pts = Some(i as i64);
            f.duration = 1;
            f.time_base = Rational::new(1, 25);
            f
        })
        .collect()
}

/// Run one of our filters over frames and return (link, raw bytes of all output frames).
fn ours(name: &str, args: &str, inputs: &[Vec<VideoFrame>]) -> (LinkInfo, Vec<u8>) {
    let mut f = registry().make_filter(name, args).unwrap_or_else(|e| panic!("{name}={args}: {e}"));
    let links: Vec<LinkInfo> = inputs
        .iter()
        .map(|v| LinkInfo::video(v[0].width, v[0].height, v[0].format, Rational::new(25, 1), Rational::new(1, 25)))
        .collect();
    let outs = f.configure(&links).unwrap_or_else(|e| panic!("configure {name}={args}: {e}"));
    let mut out = Vec::new();
    let longest = inputs.iter().map(|v| v.len()).max().unwrap_or(0);
    for i in 0..longest {
        for (pad, v) in inputs.iter().enumerate() {
            if let Some(fr) = v.get(i) {
                f.push(pad, Frame::Video(fr.clone()), &mut out).expect("push");
            }
        }
    }
    for pad in 0..inputs.len() {
        f.input_eof(pad, &mut out).expect("eof");
    }
    f.flush(&mut out).expect("flush");
    let mut bytes = Vec::new();
    for (_, fr) in out {
        bytes.extend(fr.into_video().expect("video").to_packed_bytes());
    }
    (outs[0].clone(), bytes)
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "output sizes differ");
    let sse: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
    if sse == 0.0 {
        return 100.0;
    }
    10.0 * (255.0f64 * 255.0 * a.len() as f64 / sse).log10()
}

fn assert_same(what: &str, mine: &[u8], theirs: &[u8]) {
    assert_eq!(mine.len(), theirs.len(), "{what}: output size differs");
    if let Some(i) = mine.iter().zip(theirs).position(|(a, b)| a != b) {
        let n = mine.iter().zip(theirs).filter(|(a, b)| a != b).count();
        panic!("{what}: {n} bytes differ, first at {i}: ours {} vs ffmpeg {}", mine[i], theirs[i]);
    }
}

const BLEND_MODES: &[&str] = &[
    "normal",
    "addition",
    "grainmerge",
    "and",
    "average",
    "burn",
    "darken",
    "difference",
    "grainextract",
    "divide",
    "dodge",
    "exclusion",
    "freeze",
    "glow",
    "hardlight",
    "hardmix",
    "heat",
    "lighten",
    "linearlight",
    "multiply",
    "multiply128",
    "negation",
    "or",
    "overlay",
    "phoenix",
    "pinlight",
    "reflect",
    "screen",
    "softlight",
    "subtract",
    "vividlight",
    "xor",
    "extremity",
    "softdifference",
    "geometric",
    "harmonic",
    "bleach",
    "stain",
    "interpolate",
    "hardoverlay",
];

const W: usize = 160;
const H: usize = 96;

#[test]
fn geometry_is_pixel_exact() {
    let Some(ff) = ffmpeg() else { return };
    let dir = TempDir::new("geom");
    for (fmt_name, fmt) in
        [("yuv420p", PixelFormat::Yuv420p), ("rgb24", PixelFormat::Rgb24), ("yuv444p", PixelFormat::Yuv444p)]
    {
        let input = make_input(&ff, &dir, "in.raw", &format!("testsrc2=s={W}x{H}:r=25"), fmt_name, 3);
        let frames = read_frames(&input, fmt, W, H);
        assert_eq!(frames.len(), 3);
        let cases: &[(&str, &str)] = &[
            ("crop", "100:60:12:6"),
            ("crop", "100:60:13:7"),
            ("crop", "w=iw/2:h=ih/2"),
            ("crop", "in_w-20:in_h-10:x=20"),
            ("pad", "200:120:20:10"),
            ("pad", "200:120:20:10:red"),
            ("pad", "iw+31:ih+17:9:5:color=0x336699"),
            ("pad", "w=2*iw:h=2*ih:x=(ow-iw)/2:y=(oh-ih)/2:color=white"),
            ("hflip", ""),
            ("vflip", ""),
            ("transpose", "0"),
            ("transpose", "1"),
            ("transpose", "2"),
            ("transpose", "3"),
            ("transpose", "dir=clock"),
        ];
        for (name, args) in cases {
            let filter = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            let theirs = ffmpeg_filter(&ff, &dir, &input, fmt_name, W, H, &filter, fmt_name);
            let (_, mine) = ours(name, args, &[frames.clone()]);
            assert_same(&format!("{filter} [{fmt_name}]"), &mine, &theirs);
        }
    }
}

#[test]
fn scale_matches_by_psnr() {
    let Some(ff) = ffmpeg() else { return };
    let dir = TempDir::new("scale");
    let (w, h) = (320usize, 192usize);
    let input = make_input(&ff, &dir, "in.raw", &format!("testsrc2=s={w}x{h}:r=25"), "yuv420p", 2);
    let frames = read_frames(&input, PixelFormat::Yuv420p, w, h);
    // (arguments, minimum PSNR in dB)
    let cases: &[(&str, f64)] = &[
        ("212:128", 45.0),
        ("212:128:flags=bicubic", 45.0),
        ("212:128:flags=lanczos", 45.0),
        ("160:96:flags=bicubic", 45.0),
        ("480:288:flags=bicubic", 45.0),
        ("480:288:flags=lanczos", 45.0),
        ("212:128:flags=bilinear", 40.0),
        ("160:96:flags=area", 40.0),
        ("iw/2:-2:flags=spline", 40.0),
        ("640:384:flags=neighbor", 40.0),
    ];
    for (args, min) in cases {
        let theirs = ffmpeg_filter(&ff, &dir, &input, "yuv420p", w, h, &format!("scale={args}"), "yuv420p");
        let (_, mine) = ours("scale", args, &[frames.clone()]);
        let db = psnr(&mine, &theirs);
        eprintln!("scale={args}: {db:.2} dB");
        assert!(db > *min, "scale={args}: PSNR {db:.2} dB is below {min}");
    }
    // Packed RGB goes through the same kernels.
    let input = make_input(&ff, &dir, "rgb.raw", &format!("testsrc2=s={w}x{h}:r=25"), "rgb24", 1);
    let frames = read_frames(&input, PixelFormat::Rgb24, w, h);
    let theirs = ffmpeg_filter(&ff, &dir, &input, "rgb24", w, h, "scale=212:128:flags=bicubic", "rgb24");
    let (_, mine) = ours("scale", "212:128:flags=bicubic", &[frames]);
    let db = psnr(&mine, &theirs);
    eprintln!("scale rgb24: {db:.2} dB");
    assert!(db > 40.0, "rgb24 scale PSNR {db:.2} dB");
}

#[test]
fn stacks_and_sources_match() {
    let Some(ff) = ffmpeg() else { return };
    let dir = TempDir::new("multi");
    let a = make_input(&ff, &dir, "a.raw", &format!("testsrc2=s={W}x{H}:r=25"), "yuv420p", 2);
    let b = make_input(&ff, &dir, "b.raw", &format!("testsrc=s={W}x{H}:r=25"), "yuv420p", 2);
    let fa = read_frames(&a, PixelFormat::Yuv420p, W, H);
    let fb = read_frames(&b, PixelFormat::Yuv420p, W, H);
    let complex = |graph: &str| -> Vec<u8> {
        let out = dir.path("out.raw");
        let size = format!("{W}x{H}");
        let mut c = Command::new(&ff);
        c.args(["-v", "error", "-y"]);
        for p in [&a, &b] {
            c.args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", &size, "-r", "25", "-i"]).arg(p);
        }
        c.args(["-filter_complex", graph, "-pix_fmt", "yuv420p", "-f", "rawvideo"]).arg(&out);
        run(&mut c);
        std::fs::read(&out).expect("read")
    };
    for (name, args, graph) in [
        ("hstack", "", "[0:v][1:v]hstack"),
        ("vstack", "", "[0:v][1:v]vstack"),
        ("xstack", "layout=0_0|w0_0", "[0:v][1:v]xstack=layout=0_0|w0_0"),
    ] {
        let theirs = complex(graph);
        let (_, mine) = ours(name, args, &[fa.clone(), fb.clone()]);
        assert_same(graph, &mine, &theirs);
    }
    // Every mode over every (top, bottom) pair.
    let mut top = VideoFrame::new(PixelFormat::Gray8, 256, 256);
    let mut bottom = VideoFrame::new(PixelFormat::Gray8, 256, 256);
    for y in 0..256 {
        for x in 0..256 {
            top.planes[0].data[y * 256 + x] = x as u8;
            bottom.planes[0].data[y * 256 + x] = y as u8;
        }
    }
    top.pts = Some(0);
    bottom.pts = Some(0);
    let (pa, pb) = (dir.path("ga.raw"), dir.path("gb.raw"));
    std::fs::write(&pa, &top.planes[0].data).unwrap();
    std::fs::write(&pb, &bottom.planes[0].data).unwrap();
    for mode in BLEND_MODES {
        let args = format!("all_mode={mode}");
        let out = dir.path("out.raw");
        let mut c = Command::new(&ff);
        c.args(["-v", "error", "-y"]);
        for p in [&pa, &pb] {
            c.args(["-f", "rawvideo", "-pix_fmt", "gray", "-s", "256x256", "-r", "25", "-i"]).arg(p);
        }
        c.args(["-filter_complex", &format!("[0:v][1:v]blend={args}"), "-pix_fmt", "gray", "-f", "rawvideo"]).arg(&out);
        run(&mut c);
        let theirs = std::fs::read(&out).unwrap();
        let (_, mine) = ours("blend", &args, &[vec![top.clone()], vec![bottom.clone()]]);
        assert_eq!(mine.len(), theirs.len());
        let worst = mine.iter().zip(&theirs).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap_or(0);
        let n = mine.iter().zip(&theirs).filter(|(x, y)| x != y).count();
        if n > 0 {
            let i = mine.iter().zip(&theirs).position(|(x, y)| x != y).unwrap();
            eprintln!(
                "blend {mode}: max diff {worst}, {n} differ; first a={} b={} ours {} ffmpeg {}",
                i % 256,
                i / 256,
                mine[i],
                theirs[i]
            );
        }
        assert!(worst <= 1, "blend={args}: max difference {worst}");
    }
    let theirs = complex("[0:v][1:v]blend=all_mode=screen:all_opacity=0.3");
    let (_, mine) = ours("blend", "all_mode=screen:all_opacity=0.3", &[fa.clone(), fb.clone()]);
    let worst = mine.iter().zip(&theirs).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap_or(0);
    assert!(worst <= 1, "blend opacity: max difference {worst}");
    // Opaque overlay of a smaller picture.
    let theirs = complex("[1:v]crop=64:48:0:0[o];[0:v][o]overlay=20:10");
    let small: Vec<VideoFrame> = {
        let (_, bytes) = ours("crop", "64:48:0:0", &[fb.clone()]);
        let size = bytes.len() / fb.len();
        bytes
            .chunks_exact(size)
            .enumerate()
            .map(|(i, c)| {
                let mut f = VideoFrame::from_packed_bytes(PixelFormat::Yuv420p, 64, 48, c).unwrap();
                f.pts = Some(i as i64);
                f.time_base = Rational::new(1, 25);
                f
            })
            .collect()
    };
    let (_, mine) = ours("overlay", "20:10", &[fa.clone(), small]);
    assert_same("overlay", &mine, &theirs);

    // The colour source produces the same fill values.
    let theirs = std::fs::read(make_input(&ff, &dir, "c.raw", "color=c=orange:s=64x48:r=25", "yuv420p", 1)).unwrap();
    let mut src = registry().make_filter("color", "c=orange:s=64x48:r=25").unwrap();
    src.configure(&[]).unwrap();
    let mut out = Vec::new();
    src.pull(&mut out).unwrap();
    let mine = out.remove(0).1.into_video().unwrap().to_packed_bytes();
    assert_same("color=orange", &mine, &theirs);
}
