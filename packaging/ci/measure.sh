#!/bin/sh
# Prints the size of the installed binaries (and of the archive, when given) and the
# start-up time of `fffmpeg -version`, next to ffmpeg's when one is on the PATH.
# Output is a Markdown table (for the workflow summary).
#
#   usage: measure.sh DIR [ARCHIVE]
set -eu
DIR=$1
ARCHIVE=${2:-}
EXE=
[ -f "$DIR/fffmpeg.exe" ] && EXE=.exe
RUNS=${RUNS:-50}

size() { wc -c < "$1" | tr -d ' '; }
mb() { awk -v b="$1" 'BEGIN { printf "%.2f MB", b / 1048576 }'; }
now_ms() {
  # date +%s%N is not POSIX (macOS before 13 lacks it): fall back to perl, then python.
  t=$(date +%s%N 2>/dev/null || true)
  case "$t" in
    *N* | "") perl -MTime::HiRes=time -e 'printf "%d\n", time * 1000' 2>/dev/null || python3 -c 'import time; print(int(time.time() * 1000))' ;;
    *) echo $((t / 1000000)) ;;
  esac
}
# startup CMD... -> mean wall time of one run, in ms
startup() {
  "$@" > /dev/null 2>&1 || true # warm the file cache
  t0=$(now_ms)
  i=0
  while [ "$i" -lt "$RUNS" ]; do
    "$@" > /dev/null 2>&1 || true
    i=$((i + 1))
  done
  t1=$(now_ms)
  awk -v d=$((t1 - t0)) -v n="$RUNS" 'BEGIN { printf "%.1f ms", d / n }'
}

echo "### Size and start-up: $(uname -s) $(uname -m)"
echo
echo "| item | value |"
echo "|---|---|"
[ -z "$ARCHIVE" ] || echo "| archive $(basename "$ARCHIVE") | $(mb "$(size "$ARCHIVE")") |"
for bin in fffmpeg fffprobe; do
  echo "| $bin$EXE | $(mb "$(size "$DIR/$bin$EXE")") |"
done
echo "| \`fffmpeg -version\`, mean of $RUNS runs | $(startup "$DIR/fffmpeg$EXE" -version) |"
echo "| \`fffmpeg -hide_banner -encoders\`, mean of $RUNS runs | $(startup "$DIR/fffmpeg$EXE" -hide_banner -encoders) |"
if command -v ffmpeg > /dev/null 2>&1; then
  v=$(ffmpeg -version 2>/dev/null | head -n 1 | cut -d ' ' -f 3)
  echo "| \`ffmpeg -version\` ($v, $(command -v ffmpeg)), mean of $RUNS runs | $(startup ffmpeg -version) |"
  echo "| \`ffmpeg -hide_banner -encoders\`, mean of $RUNS runs | $(startup ffmpeg -hide_banner -encoders) |"
else
  echo "| ffmpeg | not installed on this machine |"
fi
