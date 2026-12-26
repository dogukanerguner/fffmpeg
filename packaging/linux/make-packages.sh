#!/bin/sh
# Builds the .deb and .rpm package from a Linux glibc release archive, with nfpm
# (https://nfpm.goreleaser.com). Nothing is compiled: the packages hold the two binaries
# of the archive, the licences and the documentation.
#
#   usage: make-packages.sh fffmpeg-VERSION-ARCH-unknown-linux-gnu.tar.gz OUTDIR
#
# Writes OUTDIR/fffmpeg_VERSION_{amd64,arm64}.deb and OUTDIR/fffmpeg-VERSION-1.{x86_64,aarch64}.rpm.
# Environment: NFPM (default: nfpm).
set -eu

[ $# -eq 2 ] || { echo "usage: $0 ARCHIVE OUTDIR" >&2; exit 2; }
ARCHIVE=$1
OUT=$2
NFPM=${NFPM:-nfpm}

base=$(basename "$ARCHIVE" .tar.gz)
case "$base" in
  fffmpeg-*-x86_64-unknown-linux-gnu) arch=x86_64; deb_arch=amd64 ;;
  fffmpeg-*-aarch64-unknown-linux-gnu) arch=aarch64; deb_arch=arm64 ;;
  *) echo "make-packages.sh: not a Linux glibc archive: $ARCHIVE" >&2; exit 2 ;;
esac
version=${base#fffmpeg-}
version=${version%"-$arch-unknown-linux-gnu"}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tar -xzf "$ARCHIVE" -C "$work"
dir="$work/$base"
mkdir -p "$OUT"

cat > "$work/nfpm.yaml" <<YAML
name: fffmpeg
arch: $deb_arch
platform: linux
version: "$version"
release: "1"
section: video
priority: optional
maintainer: "FFFmpeg project <dogukanerguner@users.noreply.github.com>"
vendor: FFFmpeg project
homepage: https://github.com/dogukanerguner/fffmpeg
license: MIT OR Apache-2.0
description: |
  Media toolkit written in Rust with an ffmpeg-compatible command line
  fffmpeg converts, filters and streams audio and video; fffprobe inspects
  media files. Prebuilt binaries: AV1 is encoded by rav1e and H.264 by
  OpenH264 (no SVT-AV1, no libx264).
contents:
  - { src: "$dir/fffmpeg", dst: /usr/bin/fffmpeg, file_info: { mode: 0755 } }
  - { src: "$dir/fffprobe", dst: /usr/bin/fffprobe, file_info: { mode: 0755 } }
  - { src: "$dir/README.md", dst: /usr/share/doc/fffmpeg/README.md, file_info: { mode: 0644 } }
  - { src: "$dir/CHANGELOG.md", dst: /usr/share/doc/fffmpeg/CHANGELOG.md, file_info: { mode: 0644 } }
  - { src: "$dir/LICENSE-MIT", dst: /usr/share/doc/fffmpeg/LICENSE-MIT, file_info: { mode: 0644 } }
  - { src: "$dir/LICENSE-APACHE", dst: /usr/share/doc/fffmpeg/LICENSE-APACHE, file_info: { mode: 0644 } }
  - { src: "$dir/THIRD-PARTY-LICENSES.md", dst: /usr/share/doc/fffmpeg/THIRD-PARTY-LICENSES.md, file_info: { mode: 0644 } }
overrides:
  deb:
    # Debian 10 calls the package libgcc1, later releases libgcc-s1.
    depends: ["libc6 (>= 2.28)", "libgcc-s1 | libgcc1"]
  rpm:
    # By capability, not by package name: the package of libgcc_s.so.1 is libgcc on
    # Fedora / RHEL and libgcc_s1 on openSUSE.
    depends: ["libc.so.6(GLIBC_2.28)(64bit)", "libgcc_s.so.1()(64bit)"]
deb:
  compression: xz
rpm:
  group: Applications/Multimedia
  summary: Media toolkit written in Rust with an ffmpeg-compatible command line
YAML

"$NFPM" package --config "$work/nfpm.yaml" --packager deb --target "$OUT/fffmpeg_${version}_${deb_arch}.deb"
"$NFPM" package --config "$work/nfpm.yaml" --packager rpm --target "$OUT/fffmpeg-${version}-1.${arch}.rpm"
