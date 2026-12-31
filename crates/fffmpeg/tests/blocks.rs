//! The jobs that use the most memory, with an allocator that looks for mistakes
//! (`FFFMPEG_BLOCKS=check`, see `blocks.rs`), and the same jobs with the system's allocator:
//! nothing may be found, and the output must be the same.
#![cfg(target_os = "macos")]
use std::path::PathBuf;
use std::process::Command;

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-blocks-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Standard output, and how many blocks were used (when checking).
fn run(dir: &Dir, mode: &str, args: &str) -> (Vec<u8>, u64) {
    let o = Command::new(env!("CARGO_BIN_EXE_fffmpeg"))
        .current_dir(&dir.0)
        .env("FFFMPEG_BLOCKS", mode)
        .args(["-v", "error", "-nostdin", "-y"])
        .args(args.split(' '))
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "{mode}: {args}: {} {said}", o.status);
    if mode != "check" {
        assert!(!said.contains("FFFMPEG_BLOCKS"), "{said}");
        return (o.stdout, 0);
    }
    let line = said.lines().find(|l| l.contains("nothing found")).unwrap_or_else(|| panic!("{args}: {said}"));
    (o.stdout, line.split(' ').nth(1).unwrap().parse().unwrap())
}

/// (a virtual machine may have the system's encoders and still not be able to use them)
fn works(dir: &Dir, args: &str) -> bool {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fffmpeg"));
    let o = c.current_dir(&dir.0).env("FFFMPEG_BLOCKS", "off").args(["-nostdin", "-y"]).args(args.split(' ')).output();
    o.unwrap().status.success()
}

/// `args` in all modes; the output (`-` or files that are read afterwards) must not change.
fn same(dir: &Dir, args: &str) {
    let (out, blocks) = run(dir, "check", args);
    assert!(blocks > 0, "{args}: no large blocks");
    assert!(!out.is_empty(), "{args}");
    for mode in ["off", "on"] {
        assert!(run(dir, mode, args).0 == out, "{args}: another output with {mode}");
    }
}

const SOURCE: &str = "-f lavfi -i testsrc2=s=1280x720:r=25:d=2";

#[test]
fn decoders_with_threads() {
    let d = Dir::new("decode");
    for (file, codec) in [
        ("h264.mp4", "libx264 -preset veryfast -bf 2"),
        ("open.mp4", "libopenh264"),
        ("av1.mkv", "libsvtav1 -preset 10"),
        ("hevc.mp4", "hevc_videotoolbox -b:v 5M"),
        ("mpeg2.ts", "mpeg2video -q:v 3"),
        ("mjpeg.avi", "mjpeg -q:v 3"),
        ("prores.mov", "prores_videotoolbox"),
        ("ks.mov", "prores_ks -pix_fmt yuva444p10le"),
        ("ffv1.mkv", "ffv1"),
    ] {
        // (not every build has all of them)
        let name = codec.split(' ').next().unwrap();
        let list = Command::new(env!("CARGO_BIN_EXE_fffmpeg")).args(["-v", "error", "-encoders"]).output().unwrap();
        if !String::from_utf8_lossy(&list.stdout).split_whitespace().any(|w| w == name) {
            eprintln!("no encoder {name}");
            continue;
        }
        let encode = format!("{SOURCE} -c:v {codec} {file}");
        if name.ends_with("videotoolbox") && !works(&d, &encode) {
            eprintln!("{name} does not work on this machine");
            continue;
        }
        let (_, blocks) = run(&d, "check", &encode);
        assert!(blocks > 0, "{codec}");
        for threads in ["1", "10"] {
            same(&d, &format!("-threads {threads} -i {file} -f framemd5 -"));
        }
        // stopped early, with pictures on their way
        same(&d, &format!("-i {file} -frames:v 3 -f framemd5 -"));
        same(&d, &format!("-ss 1.2 -i {file} -t 0.3 -f framemd5 -"));
    }
}

#[test]
fn filters_and_encoders() {
    let d = Dir::new("filter");
    run(&d, "check", &format!("{SOURCE} -c:v mjpeg -q:v 3 a.avi"));
    for graph in [
        "scale=1920:1080:flags=lanczos",
        "scale=640:360,format=rgb24,transpose=1",
        "yadif,hqdn3d,unsharp",
        "gblur=sigma=3,eq=contrast=1.2,hue=s=0.5",
        "split[a][b];[b]scale=320:180[c];[a][c]overlay=20:20",
        "split[a][b];[a][b]hstack,fps=50",
        "reverse",
    ] {
        same(&d, &format!("-i a.avi -filter_complex {graph} -f framemd5 -"));
    }
    same(&d, "-i a.avi -vf fps=5,scale=320:-2 -f gif -");
    same(&d, "-i a.avi -frames:v 5 -c:v png -f image2pipe -");
    same(&d, "-i a.avi -t 1 -f rawvideo -pix_fmt yuv444p10le -");
}

#[test]
fn heic_pictures_in_tiles() {
    let d = Dir::new("heic");
    std::fs::write(d.0.join("t.heic"), include_bytes!("data/tiles.heic")).unwrap();
    same(&d, "-i t.heic -vf scale=1600:-2 -f framemd5 -");
}

/// Files of the machine it runs on, if somebody names a directory: real clips, all codecs.
#[test]
fn clips_of_a_directory() {
    let Ok(from) = std::env::var("FFFMPEG_BLOCKS_CLIPS") else { return };
    let d = Dir::new("clips");
    let mut files: Vec<_> = std::fs::read_dir(from).unwrap().map(|f| f.unwrap().path()).collect();
    files.sort();
    for f in files.iter().filter(|f| f.is_file()) {
        std::os::unix::fs::symlink(f, d.0.join("clip")).unwrap();
        for args in ["-i clip -f framemd5 -", "-ss 1 -i clip -frames:v 30 -vf scale=1280:-2 -f framemd5 -"] {
            same(&d, args);
        }
        std::fs::remove_file(d.0.join("clip")).unwrap();
        eprintln!("{}", f.display());
    }
}
