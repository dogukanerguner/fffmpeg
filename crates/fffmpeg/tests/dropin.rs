//! Command lines whose output must be ffmpeg's to the letter: `dropin.txt` holds shell
//! scripts and what they print when `ffmpeg` / `ffprobe` are FFmpeg 8.1. Here the two names
//! are links to this crate's binaries.
//!
//! `FFFMPEG_DROPIN_ORACLE=1` runs the scripts with the `ffmpeg` in `PATH` instead (it must
//! pass too), and `FFFMPEG_DROPIN=name` picks the cases whose name contains `name`.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::Command;

struct Case {
    name: String,
    /// Encoders the build must have (they come with optional libraries).
    needs: Vec<String>,
    script: String,
    expected: String,
}

fn cases() -> Vec<Case> {
    let mut list: Vec<Case> = Vec::new();
    let mut in_output = false;
    for line in include_str!("dropin.txt").lines() {
        if let Some(head) = line.strip_prefix("@") {
            let mut words = head.split_whitespace().map(str::to_string);
            let name = words.next().expect("a case has a name");
            list.push(Case { name, needs: words.collect(), script: String::new(), expected: String::new() });
            in_output = false;
        } else if line == "=>" {
            in_output = true;
        } else if let Some(c) = list.last_mut() {
            let text = if in_output { &mut c.expected } else { &mut c.script };
            text.push_str(line);
            text.push('\n');
        }
    }
    list
}

fn shell(script: &str, dir: &Path, bin: &Path, oracle: bool) -> String {
    let path = std::env::var("PATH").unwrap_or_default();
    let path = if oracle { path } else { format!("{}:{path}", bin.display()) };
    let o = Command::new("sh").arg("-c").arg(script).current_dir(dir).env("PATH", path).output().expect("sh runs");
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

#[test]
fn scripts_print_what_ffmpeg_prints() {
    let oracle = std::env::var_os("FFFMPEG_DROPIN_ORACLE").is_some();
    let only = std::env::var("FFFMPEG_DROPIN").unwrap_or_default();
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(if oracle { "dropin-oracle" } else { "dropin" });
    let _ = std::fs::remove_dir_all(&root);
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_fffmpeg"), bin.join("ffmpeg")).unwrap();
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_fffprobe"), bin.join("ffprobe")).unwrap();
    let encoders = shell("ffmpeg -hide_banner -encoders", &root, &bin, oracle);
    let have = |name: &str| encoders.lines().any(|l| l.split_whitespace().nth(1) == Some(name));

    let list = cases();
    let mut failed = Vec::new();
    let mut run = 0;
    for c in list.iter().filter(|c| c.name.contains(&only)) {
        if let Some(missing) = c.needs.iter().find(|n| !have(n)) {
            eprintln!("skipping {}: no encoder '{missing}'", c.name);
            continue;
        }
        let dir = root.join(&c.name);
        std::fs::create_dir_all(&dir).unwrap();
        let got = shell(&c.script, &dir, &bin, oracle);
        run += 1;
        if got.trim_end() != c.expected.trim_end() {
            failed.push(format!(
                "--- {}\n{}expected:\n{}\ngot:\n{}",
                c.name,
                c.script,
                c.expected.trim_end(),
                got.trim_end()
            ));
        }
    }
    assert!(failed.is_empty(), "{} of {run} scripts differ\n{}", failed.len(), failed.join("\n"));
    assert!(run > 0, "no case is called '{only}'");
}
