#!/bin/sh
# Smoke test for a packaged FFFmpeg build. POSIX sh, needs nothing but the two binaries:
# the release workflow runs it inside bare distribution images to prove that the
# prebuilt binaries start and work on a clean system.
#
#   usage: packaging/smoke-test.sh DIR
#
# DIR holds fffmpeg and fffprobe (fffmpeg.exe / fffprobe.exe on Windows).
#
# Environment:
#   EXPECT_ENCODERS  space separated encoder names that must be listed by -encoders
#   REJECT_ENCODERS  space separated encoder names that must NOT be listed
set -eu

[ $# -eq 1 ] || { echo "usage: $0 DIR" >&2; exit 2; }
DIR=$(cd "$1" && pwd)
EXE=
[ -f "$DIR/fffmpeg.exe" ] && EXE=.exe
FFFMPEG="$DIR/fffmpeg$EXE"
FFFPROBE="$DIR/fffprobe$EXE"
[ -f "$FFFMPEG" ] || { echo "not found: $FFFMPEG" >&2; exit 2; }
[ -f "$FFFPROBE" ] || { echo "not found: $FFFPROBE" >&2; exit 2; }

WORK=$(mktemp -d 2>/dev/null || mktemp -d -t fffmpeg-smoke)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

step() { printf '== %s\n' "$*"; }
run() { "$FFFMPEG" -hide_banner -v error -y "$@"; }
# codecs FILE -> the codec names of all streams, joined by commas
codecs() {
  "$FFFPROBE" -v error -show_entries stream=codec_name -of csv=p=0 "$1" | tr -d '\r' | tr '\n' ',' | sed 's/,*$//'
}
expect_codecs() { # FILE EXPECTED
  got=$(codecs "$1")
  if [ "$got" != "$2" ]; then
    echo "FAIL: $1 holds '$got', expected '$2'" >&2
    exit 1
  fi
  echo "   $1: $got"
}

step "version"
"$FFFMPEG" -version
"$FFFPROBE" -version

step "encoder list"
# Rows "accepted name, served by …" are other encoders answering to a familiar name
# (libx264 without the library): they do not say that the library is linked.
"$FFFMPEG" -hide_banner -encoders | grep -v "accepted name, served by" > encoders.txt
for name in ${EXPECT_ENCODERS:-}; do
  grep -q " $name " encoders.txt || { echo "FAIL: encoder $name is missing" >&2; exit 1; }
  echo "   has $name"
done
for name in ${REJECT_ENCODERS:-}; do
  if grep -q " $name " encoders.txt; then echo "FAIL: encoder $name must not be in this build" >&2; exit 1; fi
  echo "   lacks $name (expected)"
done

step "lavfi -> WAV -> FLAC -> WAV (native audio)"
run -f lavfi -i "sine=f=440:d=1" -c:a pcm_s16le tone.wav
run -i tone.wav tone.flac
expect_codecs tone.flac flac
run -i tone.flac back.wav
expect_codecs back.wav pcm_s16le

step "MP3, Opus, Vorbis (bridged audio codecs)"
run -i tone.wav tone.mp3
expect_codecs tone.mp3 mp3
run -i tone.wav tone.opus
expect_codecs tone.opus opus
run -i tone.wav tone.ogg
expect_codecs tone.ogg vorbis
run -i tone.mp3 mp3.wav
run -i tone.opus opus.wav

step "lavfi -> MP4 (OpenH264 + AAC), scaled, then decoded to PNG"
run -f lavfi -i "testsrc=d=1:s=320x240:r=10" -f lavfi -i "sine=f=440:d=1" \
  -vf "scale=160:120" -c:v libopenh264 -c:a aac clip.mp4
expect_codecs clip.mp4 h264,aac
run -i clip.mp4 -frames:v 1 frame.png
expect_codecs frame.png png

step "AV1: rav1e encode, rav1d decode"
run -f lavfi -i "testsrc=d=1:s=64x64:r=5" -c:v librav1e av1.mkv
expect_codecs av1.mkv av1
run -i av1.mkv -frames:v 1 av1.png
expect_codecs av1.png png

step "JPEG, WebP, GIF"
run -i clip.mp4 -frames:v 1 frame.jpg
run -i clip.mp4 -frames:v 1 frame.webp
run -i clip.mp4 -vf "fps=5" clip.gif
expect_codecs clip.gif gif

echo "smoke test passed"
