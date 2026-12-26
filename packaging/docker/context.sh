#!/bin/sh
# Prepares the build context of packaging/docker/Dockerfile from the static Linux
# release archives.
#
#   usage: context.sh DISTDIR VERSION OUTDIR
#
# DISTDIR holds fffmpeg-VERSION-{x86_64,aarch64}-unknown-linux-musl.tar.gz. An
# architecture whose archive is missing is left out (a dry run of some targets); the
# script prints the platforms it found, comma separated, e.g. linux/amd64,linux/arm64.
set -eu

[ $# -eq 3 ] || { echo "usage: $0 DISTDIR VERSION OUTDIR" >&2; exit 2; }
DIST=$1
VERSION=$2
OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$OUT/tmp" "$OUT/licenses"
cp "$HERE/Dockerfile" "$OUT/Dockerfile"
platforms=
for pair in x86_64:amd64 aarch64:arm64; do
  arch=${pair%%:*}
  docker_arch=${pair##*:}
  name="fffmpeg-$VERSION-$arch-unknown-linux-musl"
  [ -f "$DIST/$name.tar.gz" ] || continue
  work=$(mktemp -d)
  tar -xzf "$DIST/$name.tar.gz" -C "$work"
  mkdir -p "$OUT/$docker_arch"
  cp "$work/$name/fffmpeg" "$work/$name/fffprobe" "$OUT/$docker_arch/"
  cp "$work/$name/LICENSE-MIT" "$work/$name/LICENSE-APACHE" "$work/$name/THIRD-PARTY-LICENSES.md" "$OUT/licenses/"
  rm -rf "$work"
  platforms="${platforms:+$platforms,}linux/$docker_arch"
done
[ -n "$platforms" ] || { echo "context.sh: no static Linux archive for $VERSION in $DIST" >&2; exit 1; }
echo "$platforms"
