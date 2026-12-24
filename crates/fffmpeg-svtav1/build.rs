//! Locates the system SVT-AV1 encoder library (`SvtAv1Enc`).
//!
//! `FFFMPEG_NO_SVTAV1=1` disables the bridge outright. Search order: `SVTAV1_LIB_DIR` (+ optional `SVTAV1_VERSION`), `pkg-config`,
//! `brew --prefix svt-av1`, then the usual prefixes. When nothing usable is found the
//! build still succeeds: the `have_svtav1` cfg stays unset and the crate compiles to a
//! no-op `register()`.
use std::path::{Path, PathBuf};
use std::process::Command;

/// The hand-written FFI mirrors the 4.x ABI (`EbBufferHeaderType` layout and the
/// `lp` / log-callback API).
const SUPPORTED_MAJOR: u32 = 4;

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn has_library(dir: &Path) -> bool {
    ["libSvtAv1Enc.dylib", "libSvtAv1Enc.so", "libSvtAv1Enc.a", "SvtAv1Enc.lib", "libSvtAv1Enc.dll.a"]
        .iter()
        .any(|n| dir.join(n).exists())
}

/// `Version:` line of a `.pc` file.
fn pc_version(pc: &Path) -> Option<String> {
    let text = std::fs::read_to_string(pc).ok()?;
    text.lines().find_map(|l| l.strip_prefix("Version:")).map(|v| v.trim().to_string())
}

/// A prefix (`/opt/homebrew`, `/usr`, ...) holding the library and its `.pc` file.
fn from_prefix(prefix: &Path) -> Option<(Vec<PathBuf>, String)> {
    for lib in ["lib", "lib64"] {
        let dir = prefix.join(lib);
        if has_library(&dir) {
            if let Some(v) = pc_version(&dir.join("pkgconfig").join("SvtAv1Enc.pc")) {
                return Some((vec![dir], v));
            }
        }
    }
    None
}

fn from_pkg_config() -> Option<(Vec<PathBuf>, String)> {
    let version = run("pkg-config", &["--modversion", "SvtAv1Enc"])?;
    let libs = run("pkg-config", &["--libs", "SvtAv1Enc"])?;
    let dirs = libs.split_whitespace().filter_map(|t| t.strip_prefix("-L")).map(PathBuf::from).collect();
    Some((dirs, version))
}

fn locate() -> Option<(Vec<PathBuf>, String)> {
    if let Ok(dir) = std::env::var("SVTAV1_LIB_DIR") {
        let dir = PathBuf::from(dir);
        if has_library(&dir) {
            let version = std::env::var("SVTAV1_VERSION")
                .ok()
                .or_else(|| pc_version(&dir.join("pkgconfig").join("SvtAv1Enc.pc")))
                .unwrap_or_else(|| format!("{SUPPORTED_MAJOR}.0.0"));
            return Some((vec![dir], version));
        }
        println!("cargo:warning=fffmpeg-svtav1: SVTAV1_LIB_DIR does not contain libSvtAv1Enc");
    }
    // Everything below inspects the build machine. When cross compiling, its libraries
    // are for the wrong target (they would only fail at link time), so only an explicit
    // `SVTAV1_LIB_DIR` counts unless pkg-config was set up for the target.
    let cross = std::env::var("HOST").ok() != std::env::var("TARGET").ok();
    if cross
        && std::env::var_os("PKG_CONFIG_ALLOW_CROSS").is_none()
        && std::env::var_os("PKG_CONFIG_SYSROOT_DIR").is_none()
    {
        return None;
    }
    if let Some(found) = from_pkg_config() {
        return Some(found);
    }
    if cross {
        return None;
    }
    if let Some(prefix) = run("brew", &["--prefix", "svt-av1"]) {
        if let Some(found) = from_prefix(Path::new(&prefix)) {
            return Some(found);
        }
    }
    ["/opt/homebrew", "/usr/local", "/usr"].iter().find_map(|p| from_prefix(Path::new(p)))
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=SVTAV1_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SVTAV1_VERSION");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_ALLOW_CROSS");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_SYSROOT_DIR");
    println!("cargo:rerun-if-env-changed=FFFMPEG_NO_SVTAV1");
    println!("cargo:rustc-check-cfg=cfg(have_svtav1)");
    if std::env::var_os("FFFMPEG_NO_SVTAV1").is_some_and(|v| !v.is_empty() && v != "0") {
        return;
    }

    let Some((dirs, version)) = locate() else {
        println!("cargo:warning=fffmpeg-svtav1: SvtAv1Enc not found, the libsvtav1 encoder is disabled");
        return;
    };
    let major = version.split('.').next().and_then(|m| m.trim().parse::<u32>().ok());
    if major != Some(SUPPORTED_MAJOR) {
        println!(
            "cargo:warning=fffmpeg-svtav1: SvtAv1Enc {version} found but only {SUPPORTED_MAJOR}.x is supported, \
             the libsvtav1 encoder is disabled"
        );
        return;
    }
    for dir in &dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=SvtAv1Enc");
    println!("cargo:rustc-cfg=have_svtav1");
    println!("cargo:rustc-env=FFFMPEG_SVTAV1_VERSION={version}");
}
