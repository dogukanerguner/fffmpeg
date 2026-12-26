#!/bin/sh
# Writes the two Homebrew formulas for a release: fffmpeg.rb (prebuilt binaries) and
# fffmpeg-source.rb (source build), with version, URLs and checksums filled in.
#
#   usage: fill.sh VERSION SHA256SUMS OUTDIR [SOURCE_URL]
#
# VERSION     e.g. 0.1.1 (no leading v)
# SHA256SUMS  the release's checksum file; must list the four macOS / Linux glibc archives
# OUTDIR      where the two files are written
# SOURCE_URL  source tarball for fffmpeg-source.rb (default: the tarball of tag vVERSION).
#             When it is not a tag tarball, a `version` line is added: Homebrew cannot
#             read a version out of a commit URL.
#
# Environment: REPO (default dogukanerguner/fffmpeg).
set -eu

[ $# -ge 3 ] || { echo "usage: $0 VERSION SHA256SUMS OUTDIR [SOURCE_URL]" >&2; exit 2; }
VERSION=$1
SUMS=$2
OUT=$3
REPO=${REPO:-dogukanerguner/fffmpeg}
TAG_URL="https://github.com/$REPO/archive/refs/tags/v$VERSION.tar.gz"
SOURCE_URL=${4:-$TAG_URL}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

# Binary formula: every `url` line names its archive; the `sha256` line after it gets
# that archive's checksum.
awk -v version="$VERSION" -v repo="$REPO" -v sums="$SUMS" '
  BEGIN {
    while ((getline line < sums) > 0) {
      split(line, f, " ")
      name = f[2]; sub(/^\*/, "", name)
      sha[name] = f[1]
    }
  }
  /^  version "/ { print "  version \"" version "\""; next }
  /^ *url "/ {
    target = $0
    sub(/^.*\/fffmpeg-[^\/]*-(aarch64|x86_64)-/, "", target)
    sub(/\.tar\.gz".*$/, "", target)
    arch = ($0 ~ /-aarch64-/) ? "aarch64" : "x86_64"
    asset = "fffmpeg-" version "-" arch "-" target ".tar.gz"
    if (!(asset in sha)) { print "fill.sh: " sums " has no entry for " asset > "/dev/stderr"; exit 1 }
    indent = $0; sub(/url.*$/, "", indent)
    print indent "url \"https://github.com/" repo "/releases/download/v" version "/" asset "\""
    pending = sha[asset]
    next
  }
  /^ *sha256 "/ && pending != "" {
    indent = $0; sub(/sha256.*$/, "", indent)
    print indent "sha256 \"" pending "\""
    pending = ""
    next
  }
  { print }
' "$HERE/fffmpeg.rb" > "$OUT/fffmpeg.rb"

# Source formula: the checksum of the source tarball.
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 3 -o "$tmp" "$SOURCE_URL"
if command -v sha256sum > /dev/null 2>&1; then
  source_sha=$(sha256sum "$tmp" | cut -d ' ' -f 1)
else
  source_sha=$(shasum -a 256 "$tmp" | cut -d ' ' -f 1)
fi
awk -v url="$SOURCE_URL" -v sha="$source_sha" -v version="$VERSION" -v tagged="$([ "$SOURCE_URL" = "$TAG_URL" ] && echo 1 || echo 0)" '
  /^  url "/ { print "  url \"" url "\""; next }
  /^  sha256 "/ {
    print "  sha256 \"" sha "\""
    if (tagged == 0) print "  version \"" version "\""
    next
  }
  { print }
' "$HERE/fffmpeg-source.rb" > "$OUT/fffmpeg-source.rb"

grep -q "download/v$VERSION/" "$OUT/fffmpeg.rb"
grep -q "sha256 \"$source_sha\"" "$OUT/fffmpeg-source.rb"
if command -v ruby > /dev/null 2>&1; then
  ruby -c "$OUT/fffmpeg.rb" > /dev/null
  ruby -c "$OUT/fffmpeg-source.rb" > /dev/null
fi
echo "wrote $OUT/fffmpeg.rb and $OUT/fffmpeg-source.rb for $VERSION"
