# Install and build

[← README](../README.md)

## Install


**macOS and Linux**

```sh
curl -fsSL --retry 3 https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.sh | sh
```

**Windows** (PowerShell)

```powershell
irm https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.ps1 | iex
```

The installer downloads the prebuilt `fffmpeg` and `fffprobe` of the latest
[release](https://github.com/dogukanerguner/fffmpeg/releases), verifies the SHA-256 checksum and
copies the two binaries to `~/.local/bin` (Windows: `%LOCALAPPDATA%\Programs\fffmpeg\bin`). It does
not use `sudo` or administrator rights and does not edit your `PATH`; if the directory is not on it,
the installer prints the line to add. Set `FFFMPEG_VERSION=v0.1.1` to install a specific release and
`FFFMPEG_INSTALL_DIR=/some/dir` to choose the directory. You can also download the archive for your
platform from the release page and check it against `SHA256SUMS` yourself. A system without `curl`
(Alpine) can use `wget -qO- https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.sh | sh`.

**Other ways to install the same prebuilt binaries**

| | Command | Notes |
|---|---|---|
| Homebrew (macOS, Linux) | `brew install dogukanerguner/fffmpeg/fffmpeg` | Installs in seconds, nothing is compiled. `brew install dogukanerguner/fffmpeg/fffmpeg-source` builds from source instead (several minutes) and adds the SVT-AV1 encoder. |
| Scoop (Windows) | `scoop bucket add fffmpeg https://github.com/dogukanerguner/fffmpeg`<br>`scoop install fffmpeg/fffmpeg` | Or without a bucket: `scoop install https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/bucket/fffmpeg.json` |
| cargo-binstall | `cargo binstall --git https://github.com/dogukanerguner/fffmpeg fffmpeg` | Downloads the release archive of the version in `Cargo.toml` on `main`; when that version has no release yet, cargo-binstall compiles from source instead. |
| Debian / Ubuntu | `sudo apt install ./fffmpeg_<version>_amd64.deb` (or `_arm64.deb`) | 0.2.0 and later. Download the file from the release page. Installs to `/usr/bin`. Needs glibc 2.28 (Debian 10, Ubuntu 20.04, or later). There is no apt repository: updates are a new download. |
| Fedora / RHEL / openSUSE | `sudo dnf install ./fffmpeg-<version>-1.x86_64.rpm` (or `.aarch64.rpm`) | 0.2.0 and later. Same contents and limits as the `.deb`. No yum repository. |
| Container | `docker run --rm -v "$PWD":/work ghcr.io/dogukanerguner/fffmpeg -i in.mp4 out.webm` | 0.2.0 to 0.8.0; later versions are not pushed to the registry (build it from `packaging/docker`). amd64 and arm64; holds the two static binaries and nothing else (no shell). `fffprobe`: add `--entrypoint fffprobe`. |

The crates are not on crates.io (`cargo install fffmpeg` does not work; use the `--git` forms on this
page), and FFFmpeg is not in homebrew-core, the Scoop main bucket, winget's community repository or
any distribution's package repository. A winget manifest is kept in `packaging/winget` and is checked
in CI with `winget validate` and a local `winget install --manifest`, but it has not been submitted.

| Platform | Requirements | Not in the prebuilt binary (needs a source build) |
|---|---|---|
| macOS, Apple Silicon | macOS 11 or newer (run on 15 and 26 only) | SVT-AV1, libx264 |
| macOS, Intel | macOS 11 or newer (hardware encode not verified) | SVT-AV1, libx264 |
| Linux x86-64 | glibc 2.28 or newer (Debian 10, RHEL / Alma / Rocky 8, Ubuntu 20.04, and later) | SVT-AV1, libx264; no hardware codecs, so no HEVC encoder and no ProRes |
| Linux AArch64 | glibc 2.28 or newer | SVT-AV1, libx264; no hardware codecs, so no HEVC encoder and no ProRes |
| Linux x86-64 / AArch64, static | none: any Linux, including Alpine (musl) and distributions older than the ones above. 0.2.0 and later | SVT-AV1, libx264; no hardware codecs, so no HEVC encoder and no ProRes |
| Windows x86-64 | no Visual C++ runtime needed (tested on Windows Server 2022 / 2025 only) | SVT-AV1, libx264; no hardware codecs, so no HEVC encoder and no ProRes |
| Windows ARM64 | none; there is no native build: the installer and Scoop install the x86-64 build, which Windows runs under emulation (tested on the Windows 11 ARM CI machine) | as Windows x86-64 |

The binaries depend on nothing but the operating system (on Linux only glibc, on macOS only system
frameworks). On Linux the installer picks the build by itself: the glibc build where glibc is 2.28 or
newer, the static build (`*-unknown-linux-musl`, linked statically, with the mimalloc allocator;
as fast as the glibc build on AArch64, up to 19% slower on x86-64 in our checks) everywhere else; `FFFMPEG_LIBC=musl` or `=gnu` overrides the choice. glibc 2.28 is a real limit: the
glibc build does not start on glibc 2.27 (Ubuntu 18.04), which CI checks along with the installer
on Debian 10 to 13, Ubuntu 20.04 to 24.04, Alma 8, Rocky 9, Fedora, openSUSE Leap, Amazon Linux,
Arch and Alpine.

Two encoders are left out of the prebuilt binaries on every platform:

* **SVT-AV1** (`libsvtav1`): it is linked from a shared library that a clean machine does not have.
  The prebuilt binaries encode AV1 with rav1e, which is much slower. (The Homebrew formula
  `fffmpeg-source` links Homebrew's SVT-AV1.)
* **x264** (`libx264`): libx264 is GPL and the prebuilt binaries are MIT / Apache-2.0. They encode
  H.264 with the native encoder `libfffh264`. **If you need libx264 output (for example byte-identical streams to
  ffmpeg's), build from source** on a machine that has x264 installed. In a build without it,
  `-c:v libx264` is still accepted so existing command lines run: it encodes with `libfffh264`,
  whose `-preset` and `-crf` values mean what they mean with x264 on average (measurements and
  differences are in the section on `libfffh264`), prints a warning that says so, and `-encoders`
  lists the name as "accepted name, served by …". On macOS the hardware encoder
  (`-c:v h264_videotoolbox`) needs far less CPU time; releases up to 0.4.0 used it there when no encoder was named.
* **HEVC encoding is Apple's hardware encoder, or nothing.** On macOS `-c:v libx265` and `-c:v hevc` run
  `hevc_videotoolbox` with constant quality (`libx265` with a warning): 1.28 and 1.77 times the size of x265's default on
  two test clips, at 0.5 dB less and 2.6 dB more. On Linux and Windows both names are an error (`Unknown encoder`): there is no HEVC
  encoder in this project.

Other CPU architectures (32-bit x86 and ARM, RISC-V, ...) and other operating systems (the BSDs,
Android) have no prebuilt binary; build from source there.

**From source**

```sh
cargo install --git https://github.com/dogukanerguner/fffmpeg fffmpeg
```

This needs a Rust toolchain, a C/C++ compiler and, on x86-64, [`nasm`](https://nasm.us), and installs `fffmpeg` and `fffprobe` to
`~/.cargo/bin`. A source build picks up SVT-AV1 4.x and x264 when they are installed
(`brew install svt-av1 x264`, or your distribution's development packages).

## Building

```sh
cargo build --release            # everything (needs a C/C++ compiler, and nasm on x86-64)
cargo build --release --no-default-features --features native   # only the code in this repository
```

The binaries are `target/release/fffmpeg` and `target/release/fffprobe`.

Feature groups of the `fffmpeg` crate:

| Feature | Default | Contents |
|---|---|---|
| `native` | ✓ | All containers, filters and the codecs implemented in this repository |
| `bridges` | ✓ | Third-party codec libraries (Symphonia, Opus, MP3, Vorbis, OpenH264, rav1e, rav1d, SVT-AV1 and libx264 if installed, WebP) |
| `hardware` | ✓ | VideoToolbox / AudioToolbox on macOS (compiles to nothing elsewhere) |
| `asm` | ✓ | The x86-64 assembly of rav1e and rav1d; needs `nasm` there, nothing on other processors |
| `vpx-experimental` | – | A software VP8 decoder, and a VP9 one that the native decoder goes before. Off by default: the two backing crates are very new and have not been audited |

Development happens on macOS / Apple Silicon. Linux and Windows are built in CI; the
hardware codecs are macOS-only, so on other platforms H.264 is decoded by the native decoder and
encoded by the native encoder (or libx264 when it is linked), HEVC is decoded by the native decoder, and there is no HEVC encoder and no ProRes codec yet.

SIMD: on AArch64 the NEON kernels are compiled in unconditionally. On x86-64 the binary
is built for the baseline (SSE2) and carries SSSE3, SSE4.1 (+PCLMULQDQ) and AVX2 versions
of the kernels; the best tier the CPU supports is detected once at start-up, so one
binary runs on any x86-64 machine and no `-C target-cpu` flag is needed. All tiers
produce identical output. `FFFMPEG_SIMD=scalar|sse2|ssse3|sse4.1|avx2` caps the tier
(for debugging, or to reproduce what an older CPU runs). The bundled OpenH264 builds its
x86 assembly when `nasm` is on the PATH; that of rav1e and rav1d is part of the default
features, so an x86-64 build stops with a message when `nasm` is missing. To build without it
(AV1 then decodes about three times slower):
`cargo build --release --no-default-features --features native,bridges,hardware,network`.
