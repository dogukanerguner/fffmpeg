//! Locates the system x264 library (`libx264`).
//!
//! `FFFMPEG_NO_X264=1` disables the bridge outright. Search order: `X264_LIB_DIR`
//! (+ optional `X264_BUILD`), `pkg-config`, `brew --prefix x264`, then the usual
//! prefixes. When nothing usable is found the build still succeeds: the `have_x264`
//! cfg stays unset and the crate compiles to a no-op `register()`.
use std::path::{Path, PathBuf};
use std::process::Command;

/// API builds whose `x264_param_t` / `x264_picture_t` layout the hand-written FFI
/// mirrors. 164 and 165 share one layout (165 only added CPU flag constants). The
/// build number is part of the `x264_encoder_open_<build>` symbol name, so an
/// unlisted build could not even link.
const SUPPORTED_BUILDS: [u32; 2] = [164, 165];

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn has_library(dir: &Path) -> bool {
    ["libx264.dylib", "libx264.so", "libx264.a", "x264.lib", "libx264.lib", "libx264.dll.a"]
        .iter()
        .any(|n| dir.join(n).exists())
}

/// API build from a pkg-config version (`0.165.3222`, `0.164.x`).
fn build_of_version(version: &str) -> Option<u32> {
    version.trim().split('.').nth(1)?.trim().parse().ok()
}

/// API build from the `Version:` line of a `.pc` file.
fn pc_build(pc: &Path) -> Option<u32> {
    let text = std::fs::read_to_string(pc).ok()?;
    build_of_version(text.lines().find_map(|l| l.strip_prefix("Version:"))?)
}

/// API build from `#define X264_BUILD` in `x264.h`.
fn header_build(header: &Path) -> Option<u32> {
    let text = std::fs::read_to_string(header).ok()?;
    text.lines().find_map(|l| l.trim().strip_prefix("#define X264_BUILD")).and_then(|v| v.trim().parse().ok())
}

/// A prefix (`/opt/homebrew`, `/usr`, ...) holding the library plus its `.pc` file or header.
fn from_prefix(prefix: &Path) -> Option<(Vec<PathBuf>, u32)> {
    let multiarch = std::env::var("TARGET").ok().map(|t| {
        let mut parts = t.split('-');
        let arch = parts.next().unwrap_or_default().to_string();
        let rest: Vec<&str> = parts.filter(|p| *p != "unknown" && *p != "pc").collect();
        format!("lib/{arch}-{}", rest.join("-"))
    });
    let mut libs = vec!["lib".to_string(), "lib64".to_string()];
    libs.extend(multiarch);
    for lib in libs {
        let dir = prefix.join(&lib);
        if has_library(&dir) {
            let build = pc_build(&dir.join("pkgconfig").join("x264.pc"))
                .or_else(|| header_build(&prefix.join("include").join("x264.h")));
            if let Some(build) = build {
                return Some((vec![dir], build));
            }
        }
    }
    None
}

fn from_pkg_config() -> Option<(Vec<PathBuf>, u32)> {
    let build = build_of_version(&run("pkg-config", &["--modversion", "x264"])?)?;
    let libs = run("pkg-config", &["--libs", "x264"])?;
    let dirs = libs.split_whitespace().filter_map(|t| t.strip_prefix("-L")).map(PathBuf::from).collect();
    Some((dirs, build))
}

fn locate() -> Option<(Vec<PathBuf>, u32)> {
    if let Ok(dir) = std::env::var("X264_LIB_DIR") {
        let dir = PathBuf::from(dir);
        if has_library(&dir) {
            let build = std::env::var("X264_BUILD")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .or_else(|| pc_build(&dir.join("pkgconfig").join("x264.pc")))
                .or_else(|| dir.parent().and_then(|p| header_build(&p.join("include").join("x264.h"))));
            match build {
                Some(build) => return Some((vec![dir], build)),
                None => println!(
                    "cargo:warning=fffmpeg-x264: cannot tell the API build of the library in X264_LIB_DIR, set X264_BUILD"
                ),
            }
        } else {
            println!("cargo:warning=fffmpeg-x264: X264_LIB_DIR does not contain libx264");
        }
    }
    // Everything below inspects the build machine. When cross compiling, its libraries
    // are for the wrong target (they would only fail at link time), so only an explicit
    // `X264_LIB_DIR` counts unless pkg-config was set up for the target.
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
    if let Some(prefix) = run("brew", &["--prefix", "x264"]) {
        if let Some(found) = from_prefix(Path::new(&prefix)) {
            return Some(found);
        }
    }
    ["/opt/homebrew", "/usr/local", "/usr"].iter().find_map(|p| from_prefix(Path::new(p)))
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for var in [
        "X264_LIB_DIR",
        "X264_BUILD",
        "PKG_CONFIG_PATH",
        "PKG_CONFIG_ALLOW_CROSS",
        "PKG_CONFIG_SYSROOT_DIR",
        "FFFMPEG_NO_X264",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rustc-check-cfg=cfg(have_x264)");
    println!("cargo:rustc-check-cfg=cfg(x264_build_164)");
    println!("cargo:rustc-check-cfg=cfg(x264_build_165)");
    if std::env::var_os("FFFMPEG_NO_X264").is_some_and(|v| !v.is_empty() && v != "0") {
        return;
    }

    let Some((dirs, build)) = locate() else {
        println!("cargo:warning=fffmpeg-x264: libx264 not found, the libx264 encoder is disabled");
        return;
    };
    if !SUPPORTED_BUILDS.contains(&build) {
        println!(
            "cargo:warning=fffmpeg-x264: libx264 API build {build} found but only {SUPPORTED_BUILDS:?} are supported, \
             the libx264 encoder is disabled"
        );
        return;
    }
    for dir in &dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=x264");
    println!("cargo:rustc-cfg=have_x264");
    println!("cargo:rustc-cfg=x264_build_{build}");
    println!("cargo:rustc-env=FFFMPEG_X264_BUILD={build}");
}
