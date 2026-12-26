#!/bin/sh
# Installs the .deb and .rpm package of this machine's CPU architecture in clean
# distribution images, runs the smoke test on the installed programs and removes the
# package again. Needs docker.
#
#   usage: verify-packages.sh DISTDIR VERSION
#
# DISTDIR holds fffmpeg_VERSION_{amd64,arm64}.deb and fffmpeg-VERSION-1.{x86_64,aarch64}.rpm.
set -eu

[ $# -eq 2 ] || { echo "usage: $0 DISTDIR VERSION" >&2; exit 2; }
DIST=$(cd "$1" && pwd)
VERSION=$2
ROOT=$(cd "$(dirname "$0")/../.." && pwd)

case "$(uname -m)" in
  x86_64 | amd64) arch=x86_64; deb_arch=amd64 ;;
  aarch64 | arm64) arch=aarch64; deb_arch=arm64 ;;
  *) echo "unsupported architecture" >&2; exit 2 ;;
esac
deb="fffmpeg_${VERSION}_${deb_arch}.deb"
rpm="fffmpeg-${VERSION}-1.${arch}.rpm"
[ -f "$DIST/$deb" ] || { echo "not found: $DIST/$deb" >&2; exit 1; }
[ -f "$DIST/$rpm" ] || { echo "not found: $DIST/$rpm" >&2; exit 1; }

# shellcheck disable=SC2016  # expanded inside the container
CHECK='
set -eu
# (Fedora lists /usr/sbin, a link to /usr/bin, first on the PATH.)
command -v fffmpeg
[ -x /usr/bin/fffmpeg ] && [ -x /usr/bin/fffprobe ]
fffmpeg -version
fffprobe -version
ls -l /usr/share/doc/fffmpeg/
[ -f /usr/share/doc/fffmpeg/LICENSE-MIT ] && [ -f /usr/share/doc/fffmpeg/THIRD-PARTY-LICENSES.md ]
sh /repo/packaging/smoke-test.sh /usr/bin
'

# run IMAGE INSTALL REMOVE
run() {
  echo "::group::$1: $2"
  docker run --rm -v "$DIST":/dist:ro -v "$ROOT":/repo:ro \
    -e EXPECT_ENCODERS="libopenh264 librav1e" -e REJECT_ENCODERS="libsvtav1 libx264 h264_videotoolbox" \
    -e DEBIAN_FRONTEND=noninteractive \
    "$1" sh -c "set -eu
$2
$CHECK
$3
if [ -e /usr/bin/fffmpeg ]; then echo 'FAIL: /usr/bin/fffmpeg is left behind' >&2; exit 1; fi
echo removed"
  echo "::endgroup::"
}

# Debian 10 is the oldest supported release (glibc 2.28; its package of libgcc is libgcc1).
run debian:10-slim "dpkg -i /dist/$deb" "dpkg -r fffmpeg"
run debian:12-slim "apt-get install -y /dist/$deb" "apt-get remove -y fffmpeg"
run ubuntu:20.04 "dpkg -i /dist/$deb" "dpkg -r fffmpeg"
run ubuntu:24.04 "apt-get install -y /dist/$deb" "apt-get remove -y fffmpeg"
run debian:13-slim "apt-get install -y /dist/$deb" "apt-get remove -y fffmpeg"

run almalinux:8 "rpm -i /dist/$rpm" "rpm -e fffmpeg"
run rockylinux:9 "dnf install -y -q /dist/$rpm" "dnf remove -y -q fffmpeg"
run fedora:latest "dnf install -y -q /dist/$rpm" "dnf remove -y -q fffmpeg"
run amazonlinux:2023 "dnf install -y -q /dist/$rpm" "dnf remove -y -q fffmpeg"
run opensuse/leap:15.6 "rpm -i /dist/$rpm" "rpm -e fffmpeg"

echo "packages verified: $deb, $rpm"
