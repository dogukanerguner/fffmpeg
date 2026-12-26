#!/bin/sh
# Builds the static Linux release binaries (target *-unknown-linux-musl). Runs inside an
# Alpine container, started by .github/workflows/release.yml with the repository mounted
# at the working directory:
#
#   docker run --rm -v "$PWD":/src -w /src alpine:3.25 \
#     packaging/linux/build-musl-in-container.sh x86_64-unknown-linux-musl
#
# The result is one statically linked executable per program: no dynamic loader, no
# shared library, so it runs on any Linux system of that CPU architecture (Alpine,
# distributions whose glibc is older than 2.28, containers built FROM scratch).
#
# musl's allocator is slow under threads (1.4x to 2.4x the run time of the glibc build
# in our measurements), so these builds use mimalloc instead (crates/fffmpeg/Cargo.toml).
# With it they are within 3% of the glibc builds on AArch64 and 0 to 19% slower on
# x86-64 (packaging/ci/compare-libc.sh; the release workflow prints the table). The
# glibc builds stay the default of install.sh: they are faster or equal, and they are
# the ones every benchmark and test run has used.
#
# Like the glibc builds: no SVT-AV1 (a shared system library), no libx264 (GPL).
set -eu

TARGET=${1:?usage: build-musl-in-container.sh <target triple>}
FEATURES=
apk add --no-cache -q build-base curl
case "$TARGET" in
  x86_64-unknown-linux-musl)
    # nasm: OpenH264's x86 assembly, and the rav1e / rav1d assembly enabled below.
    apk add --no-cache -q nasm
    nasm --version
    FEATURES="--features fffmpeg-codecs-video/asm"
    ;;
  aarch64-unknown-linux-musl) ;; # the NEON assembly is built by the C compiler
  *) echo "unsupported target: $TARGET" >&2; exit 2 ;;
esac

if ! command -v cargo >/dev/null 2>&1; then
  # rustup's toolchain, not Alpine's rust package: its musl target links statically by
  # default and is the one the other release targets are built with.
  curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable --target "$TARGET"
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
rustc --version
gcc -dumpfullversion
cat /etc/alpine-release

export FFFMPEG_NO_SVTAV1=1
export FFFMPEG_NO_X264=1
# OpenH264 is C++. An empty CXXSTDLIB stops the `cc` crate from asking for a shared
# libstdc++; the static libstdc++.a of Alpine's compiler is linked at the end of the
# link line, followed by libc once more: a static link resolves left to right, and
# libstdc++ needs libc symbols nothing before it asked for.
export CXXSTDLIB=""
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-l:libstdc++.a -C link-arg=-lc"

# CARGO_LOCKED: "--locked" for a release; the workflow empties it for a dry run of a
# tree whose Cargo.lock is stale.
# shellcheck disable=SC2086
cargo build --release ${CARGO_LOCKED---locked} -p fffmpeg --target "$TARGET" $FEATURES
