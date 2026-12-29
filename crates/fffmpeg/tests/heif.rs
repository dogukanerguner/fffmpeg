//! Still pictures in HEIC files. The checksums are those of ffmpeg 8.1's pictures.
use std::io::Write;
use std::process::{Command, Stdio};

const TILES: &[u8] = include_bytes!("data/tiles.heic");
const CROPPED: &[u8] = include_bytes!("data/cropped.heic");

/// The pictures of `file` as `framemd5` lists them, with `args` behind the input.
fn pictures(file: &[u8], args: &[&str]) -> Vec<String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fffmpeg"))
        .args(["-v", "error", "-i", "-"])
        .args(args)
        .args(["-f", "framemd5", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(file).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{args:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    text.lines().filter(|l| !l.starts_with('#')).map(|l| l.split(',').skip(4).collect::<String>()).collect()
}

/// A grid of two by two tiles, cut at the right and at the bottom, turned to the left; next
/// to it a thumbnail. One tile stands in two places.
#[test]
fn tiles_make_one_picture() {
    let whole = pictures(TILES, &[]);
    assert_eq!(whole.len(), 1);
    assert!(whole[0].ends_with("67500 d559467d0fe1a69b41ab37815396fb8f"), "{whole:?}");
    // the tiles themselves, and filters behind the whole
    assert_eq!(pictures(TILES, &["-map", "0"]).len(), 3);
    let small = pictures(TILES, &["-vf", "scale=90:124"]);
    assert!(small.len() == 1 && small[0].contains("16740 "), "{small:?}");
}

/// The picture shown is the second one of the file; it is cropped, turned and mirrored.
#[test]
fn cropped_turned_and_mirrored() {
    let p = pictures(CROPPED, &[]);
    assert!(p.len() == 1 && p[0].ends_with("9000 4aebc5b02bc9eeda6457d9d8b2109aa9"), "{p:?}");
}

#[test]
fn damaged_files_end_with_an_error() {
    for file in [TILES, CROPPED] {
        for n in (40..file.len()).step_by(7) {
            let mut bad = file.to_vec();
            bad[n] ^= 0x55;
            bad.truncate(file.len() - n % 5);
            let path = std::env::temp_dir().join(format!("fffmpeg-heif-{}-{n}.heic", std::process::id()));
            std::fs::write(&path, &bad).unwrap();
            let out = Command::new(env!("CARGO_BIN_EXE_fffmpeg"))
                .args(["-v", "error", "-nostdin", "-i"])
                .arg(&path)
                .args(["-f", "null", "-"])
                .output()
                .unwrap();
            std::fs::remove_file(&path).unwrap();
            let said = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.code().is_some() && !said.contains("panicked"), "byte {n}: {said}");
        }
    }
}
