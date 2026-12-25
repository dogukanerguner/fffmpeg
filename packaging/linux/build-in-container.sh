#!/bin/bash
# Builds the Linux release binaries. Runs inside a manylinux_2_28 container (AlmaLinux 8,
# glibc 2.28), started by .github/workflows/release.yml with the repository mounted at
# the working directory:
#
#   docker run --rm -v "$PWD":/src -w /src quay.io/pypa/manylinux_2_28_x86_64 \
#     packaging/linux/build-in-container.sh x86_64-unknown-linux-gnu
#
# Why this image: a binary linked against glibc 2.28 runs on every glibc distribution
# released since 2018 (RHEL / Alma / Rocky 8+, Debian 10+, Ubuntu 18.10+, Amazon Linux
# 2023, ...), which a build on the oldest GitHub runner (Ubuntu 22.04, glibc 2.35) would
# not. A static musl build was rejected: musl's allocator is slow under many threads,
# and this program is threaded throughout.
#
# The result needs only glibc itself (libc, libm, libpthread, libdl) and libgcc_s:
#   * libstdc++ (OpenH264 is C++) is linked statically,
#   * SVT-AV1 is left out: the bridge links the system's shared library, which a clean
#     system does not have,
#   * libx264 is left out: it is GPL.
set -euo pipefail

TARGET=${1:?usage: build-in-container.sh <target triple>}
FEATURES=()
case "$TARGET" in
  x86_64-unknown-linux-gnu)
    # nasm: OpenH264's x86 assembly, and the rav1e / rav1d assembly enabled below.
    dnf install -y -q nasm
    nasm --version
    FEATURES=(--features fffmpeg-codecs-video/asm)
    ;;
  aarch64-unknown-linux-gnu) ;; # the NEON assembly is built by the C compiler
  *) echo "unsupported target: $TARGET" >&2; exit 2 ;;
esac

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable --target "$TARGET"
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
rustc --version
gcc -dumpfullversion
getconf GNU_LIBC_VERSION

# Never link the build machine's SVT-AV1.
export FFFMPEG_NO_SVTAV1=1
# Never link libx264 (GPL) into the MIT / Apache-2.0 release binaries.
export FFFMPEG_NO_X264=1
# OpenH264 is C++. An empty CXXSTDLIB stops the `cc` crate from asking for the shared
# libstdc++.so.6; the static libstdc++.a of the container's compiler is linked instead,
# at the end of the link line. (RUSTFLAGS reaches only the target's crates because
# --target is given, not the build scripts.)
export CXXSTDLIB=""
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-l:libstdc++.a"

# CARGO_LOCKED: "--locked" for a release; the workflow empties it for a dry run of a
# tree whose Cargo.lock is stale.
# shellcheck disable=SC2086
cargo build --release ${CARGO_LOCKED---locked} -p fffmpeg --target "$TARGET" "${FEATURES[@]}"
