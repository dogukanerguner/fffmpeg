//! Helpers shared by the unit tests: deterministic pictures, scratch directories and
//! thin wrappers around the system `ffmpeg` / `ffprobe` (tests skip when absent).
use fffmpeg_core::{PixelFormat, VideoFrame};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};

/// A deterministic picture with gradients, edges and a little noise.
pub(crate) fn test_frame(fmt: PixelFormat, w: usize, h: usize) -> VideoFrame {
    let mut f = VideoFrame::new(fmt, w, h);
    let mut seed = 0x1234_5678u32 ^ (w as u32 * 31 + h as u32);
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let stride = f.planes[0].stride;
    let d = fmt.desc();
    match fmt {
        PixelFormat::MonoBlack | PixelFormat::MonoWhite => {
            for y in 0..h {
                for x in 0..w {
                    if (x / 3 + y / 2) % 2 == 0 || rnd() % 7 == 0 {
                        f.planes[0].data[y * stride + (x >> 3)] |= 0x80 >> (x & 7);
                    }
                }
            }
        }
        PixelFormat::Pal8 => {
            for y in 0..h {
                for x in 0..w {
                    f.planes[0].data[y * stride + x] = ((x * 3 + y * 5) % 256) as u8 ^ (rnd() % 4) as u8;
                }
            }
            for (i, e) in f.planes[1].data.chunks_exact_mut(4).enumerate() {
                let i = i as u32;
                e.copy_from_slice(&[
                    (i * 7) as u8,
                    (255 - i) as u8,
                    (i * 13 + 5) as u8,
                    if i % 17 == 3 { 0 } else { 255 },
                ]);
            }
        }
        _ if d.planes > 1 => {
            for (p, plane) in f.planes.iter_mut().enumerate().take(d.planes as usize) {
                let (n, stride) = (fmt.plane_row_bytes(p, w), plane.stride);
                for (y, row) in plane.data.chunks_mut(stride).enumerate() {
                    for (x, v) in row[..n].iter_mut().enumerate() {
                        *v = (x * (p + 2) + y * 3) as u8 ^ (rnd() % 8) as u8;
                    }
                }
            }
        }
        _ => {
            let comps = d.components as usize;
            let wide = d.depth > 8;
            for y in 0..h {
                for x in 0..w {
                    for c in 0..comps {
                        let base = match c {
                            0 => x * 65535 / w.max(1),
                            1 => y * 65535 / h.max(1),
                            2 => ((x + y) * 9000) % 65536,
                            _ => {
                                if (x / 5 + y / 3) % 4 == 0 {
                                    0
                                } else {
                                    65535 - (x * 20000 / w.max(1))
                                }
                            }
                        };
                        let noise = if c < 3 { (rnd() % 600) as usize } else { 0 };
                        let v = (base + noise).min(65535) as u16;
                        let o = y * stride + (x * comps + c) * if wide { 2 } else { 1 };
                        if wide {
                            f.planes[0].data[o..o + 2].copy_from_slice(&v.to_le_bytes());
                        } else {
                            f.planes[0].data[o] = (v >> 8) as u8;
                        }
                    }
                }
            }
        }
    }
    f
}

pub(crate) fn have_ffmpeg() -> bool {
    let ok = |bin: &str| {
        Command::new(bin)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_or(false, |s| s.success())
    };
    ok("ffmpeg") && ok("ffprobe")
}

static COUNTER: AtomicU32 = AtomicU32::new(0);

/// A unique scratch directory, removed on drop.
pub(crate) struct TempDir(std::path::PathBuf);

impl TempDir {
    /// For interop tests: `None` (skip) when ffmpeg is not installed.
    pub(crate) fn new(name: &str) -> Option<TempDir> {
        if !have_ffmpeg() {
            eprintln!("ffmpeg/ffprobe not found: skipping interop test '{name}'");
            return None;
        }
        Some(Self::plain(name))
    }
    pub(crate) fn plain(name: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("fffmpeg-image-{}-{}-{}", name, std::process::id(), n));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    pub(crate) fn file(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run ffmpeg with `-v error -y` + args; true on success.
pub(crate) fn ffmpeg_run(args: &[&str]) -> bool {
    let out = Command::new("ffmpeg").args(["-v", "error", "-nostdin", "-y"]).args(args).stdout(Stdio::null()).output();
    match out {
        Ok(o) if o.status.success() => true,
        Ok(o) => {
            eprintln!("ffmpeg {:?} failed: {}", args, String::from_utf8_lossy(&o.stderr));
            false
        }
        Err(_) => false,
    }
}

/// Run ffmpeg and capture stdout.
pub(crate) fn ffmpeg_run_capture(args: &[&str]) -> Option<Vec<u8>> {
    let o = Command::new("ffmpeg").args(["-v", "error", "-nostdin"]).args(args).output().ok()?;
    if !o.status.success() {
        eprintln!("ffmpeg {:?} failed: {}", args, String::from_utf8_lossy(&o.stderr));
        return None;
    }
    Some(o.stdout)
}

/// Create a test picture with ffmpeg (`testsrc2` with an alpha ramp) using extra output args.
pub(crate) fn ffmpeg_make(args: &[&str], path: &str, w: usize, h: usize) -> bool {
    let src = format!("testsrc2=s={w}x{h}:r=5:alpha=150,format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(lt(mod(X+Y,13),4),0,255-X)'");
    let mut a = vec!["-f", "lavfi", "-i", src.as_str(), "-frames:v", "1"];
    a.extend_from_slice(args);
    a.push(path);
    ffmpeg_run(&a)
}

/// First frame of `path` as raw video in `pix_fmt`, decoded by ffmpeg.
pub(crate) fn ffmpeg_decode(path: &str, pix_fmt: &str) -> Option<Vec<u8>> {
    ffmpeg_run_capture(&["-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
}

/// Every frame of `path` as raw video in `pix_fmt`, decoded by ffmpeg (no frame dup / drop).
pub(crate) fn ffmpeg_decode_all(path: &str, pix_fmt: &str) -> Option<Vec<u8>> {
    ffmpeg_run_capture(&["-i", path, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
}

pub(crate) fn ffprobe_field(path: &str, entries: &str) -> String {
    let o = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            entries,
            "-of",
            "default=nw=1:nk=1",
            path,
        ])
        .output();
    match o {
        Ok(o) => String::from_utf8_lossy(&o.stdout).into_owned(),
        Err(_) => String::new(),
    }
}

/// Compare two byte strings, reporting only the first difference.
pub(crate) fn bytes_diff(a: &[u8], b: &[u8]) -> Option<String> {
    if a == b {
        return None;
    }
    let n = a.len().min(b.len());
    let at = (0..n).find(|&i| a[i] != b[i]);
    let total = (0..n).filter(|&i| a[i] != b[i]).count();
    Some(match at {
        Some(i) => format!(
            "len {} vs {}, {} bytes differ, first at {}: {:?} vs {:?}",
            a.len(),
            b.len(),
            total,
            i,
            &a[i..(i + 8).min(n)],
            &b[i..(i + 8).min(n)]
        ),
        None => format!("len {} vs {} (common prefix equal)", a.len(), b.len()),
    })
}

macro_rules! assert_bytes {
    ($a:expr, $b:expr) => {
        if let Some(d) = $crate::testutil::bytes_diff(&$a[..], &$b[..]) {
            panic!("bytes differ: {}", d);
        }
    };
    ($a:expr, $b:expr, $($arg:tt)+) => {
        if let Some(d) = $crate::testutil::bytes_diff(&$a[..], &$b[..]) {
            panic!("{}: bytes differ: {}", format!($($arg)+), d);
        }
    };
}
pub(crate) use assert_bytes;
