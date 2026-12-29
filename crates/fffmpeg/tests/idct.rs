//! MPEG-2 and JPEG decoding against ffmpeg with its several inverse transforms. The standards
//! leave the last bit of the transform open, and ffmpeg's result depends on the processor: this
//! names the ones that give our pictures, and fails if none of them does. Skipped (passing)
//! without `ffmpeg`.
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

fn output(bin: &str, args: &[&str]) -> Option<Vec<u8>> {
    let o = Command::new(bin).args(["-nostdin", "-v", "error"]).args(args).output().ok()?;
    if !o.status.success() {
        eprintln!("{bin} {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    }
    o.status.success().then_some(o.stdout)
}

/// `files`: a name with its extension, and what ffmpeg is to encode it with, from pictures in
/// `format`.
fn compare(codec: &str, files: &[(&str, &str, &[&str])]) {
    if output("ffmpeg", &["-version"]).is_none() {
        eprintln!("ffmpeg not found: skipped");
        return;
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("idct-{codec}"));
    std::fs::create_dir_all(&dir).unwrap();
    let ways: [(&str, &[&str]); 5] = [
        ("default", &[]),
        ("-cpuflags 0", &["-cpuflags", "0"]),
        ("-idct simple", &["-idct", "simple"]),
        ("-idct simple -cpuflags 0", &["-idct", "simple", "-cpuflags", "0"]),
        ("-idct int", &["-idct", "int"]),
    ];
    let mut without = Vec::new();
    for &(name, format, options) in files {
        let file = dir.join(name).to_string_lossy().into_owned();
        let source = "testsrc2=s=352x288:r=25:d=1,noise=alls=12:allf=t,setfield=tff";
        let mut args = vec!["-y", "-f", "lavfi", "-i", source, "-pix_fmt", format, "-c:v", codec];
        args.extend(options);
        args.push(&file);
        output("ffmpeg", &args).expect("ffmpeg encodes it");
        let decode = |bin: &str, first: &[&str]| {
            let mut args = first.to_vec();
            args.extend(["-i", &file, "-f", "rawvideo", "-pix_fmt", format, "-"]);
            output(bin, &args)
        };
        let ours = decode(env!("CARGO_BIN_EXE_fffmpeg"), &[]).expect("we decode it");
        let samples = if format.contains("420") { 3 } else { 6 };
        assert_eq!(ours.len(), 25 * 352 * 288 * samples / 2, "{name}");
        let mut equal = 0;
        for (way, options) in ways {
            let told = match decode("ffmpeg", options) {
                None => "not available".to_string(),
                Some(theirs) if theirs == ours => {
                    equal += 1;
                    "the same pictures".to_string()
                }
                Some(theirs) if theirs.len() != ours.len() => format!("{} bytes, not {}", theirs.len(), ours.len()),
                Some(theirs) => {
                    let off = theirs.iter().zip(&ours).map(|(a, b)| a.abs_diff(*b)).filter(|d| *d > 0);
                    let (count, most) = off.fold((0u64, 0), |(n, m), d| (n + 1, m.max(d)));
                    format!(
                        "{:.3} % of the samples differ, by {most} at most",
                        count as f64 * 100.0 / ours.len() as f64
                    )
                }
            };
            // (written past the capture of the test harness: the answer is wanted in the log of a pass, too)
            let line = format!("idct: {}, {codec}, {name}, ffmpeg {way}: {told}\n", std::env::consts::ARCH);
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
        if equal == 0 {
            without.push(name);
        }
    }
    assert!(without.is_empty(), "no transform of ffmpeg gives our pictures: {without:?}");
}

#[test]
fn mpeg2_as_one_of_ffmpegs_transforms() {
    compare(
        "mpeg2video",
        &[
            ("progressive.ts", "yuv420p", &["-q:v", "4", "-bf", "2"]),
            ("interlaced.ts", "yuv420p", &["-q:v", "3", "-bf", "2", "-flags", "+ildct+ilme"]),
        ],
    );
}

#[test]
fn jpeg_as_one_of_ffmpegs_transforms() {
    compare(
        "mjpeg",
        &[
            ("fine-420.avi", "yuvj420p", &["-q:v", "2"]),
            ("coarse-420.avi", "yuvj420p", &["-q:v", "12"]),
            ("fine-444.avi", "yuvj444p", &["-q:v", "3"]),
        ],
    );
}
