#!/bin/sh
# Times the glibc build against the static musl build of the same release on a few
# transcoding jobs and prints a Markdown table. Informational: nothing is asserted.
# Both run inside one container (debian:12-slim), so on the same kernel and CPU.
#
#   usage: compare-libc.sh GNU_DIR MUSL_DIR
#
# Each directory holds fffmpeg. Needs docker.
set -eu

[ $# -eq 2 ] || { echo "usage: $0 GNU_DIR MUSL_DIR" >&2; exit 2; }
GNU=$(cd "$1" && pwd)
MUSL=$(cd "$2" && pwd)

# shellcheck disable=SC2016  # expanded inside the container
INNER='
set -eu
cd /tmp
/gnu/fffmpeg -hide_banner -v error -y -f lavfi -i "testsrc2=d=20:s=1920x1080:r=30" -c:v libopenh264 -b:v 8M src.mp4
# best_ms CMD... -> best wall time of three runs, in ms
best_ms() {
  best=
  for _ in 1 2 3; do
    s=$(date +%s%N)
    "$@" > /dev/null 2>&1
    e=$(date +%s%N)
    d=$(( (e - s) / 1000000 ))
    if [ -z "$best" ] || [ "$d" -lt "$best" ]; then best=$d; fi
  done
  echo "$best"
}
row() { # LABEL ARGS...
  label=$1; shift
  g=$(best_ms /gnu/fffmpeg -v error -y "$@")
  m=$(best_ms /musl/fffmpeg -v error -y "$@")
  awk -v l="$label" -v g="$g" -v m="$m" "BEGIN { printf \"| %s | %d ms | %d ms | %.2f |\n\", l, g, m, m / g }"
}
echo "### glibc build against static musl build ($(uname -m), $(nproc) CPUs, best of 3)"
echo
echo "| job | glibc | musl (mimalloc) | musl / glibc |"
echo "|---|---|---|---|"
row "H.264 1080p decode (600 frames) to null" -i src.mp4 -f null -
row "decode, scale to 720p, OpenH264 encode" -i src.mp4 -vf scale=1280:720 -c:v libopenh264 out.mp4
row "lavfi 1080p (300 frames) to MJPEG" -f lavfi -i "testsrc2=d=10:s=1920x1080:r=30" -c:v mjpeg out.avi
row "10 min sine to FLAC" -f lavfi -i "sine=f=440:d=600" out.flac
row "10 min sine to MP3" -f lavfi -i "sine=f=440:d=600" out.mp3
row "rav1e 64x64, 10 frames" -f lavfi -i "testsrc=d=2:s=64x64:r=5" -c:v librav1e out.mkv
'

docker run --rm -v "$GNU":/gnu:ro -v "$MUSL":/musl:ro debian:12-slim sh -c "$INNER"
