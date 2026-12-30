#!/usr/bin/env bash
# Temporary: see .github/workflows/rd.yml. Reports exit codes instead of failing.
set +e
mkdir -p out
sum="${GITHUB_STEP_SUMMARY:-out/summary.md}"
step() { # name command...
  local n="$1"; shift
  "$@" > "out/$n.log" 2>&1
  local rc=$?
  echo "* $n: exit $rc" | tee -a "$sum"
  [ $rc = 0 ] || { echo '```'; tail -n 40 "out/$n.log"; echo '```'; } | tee -a "$sum"
}
grep -m1 "model name" /proc/cpuinfo
mode="$1"; fmt="$2"; presets="${3:-veryfast,faster,medium}"
case "$mode" in
profile)
  export CARGO_PROFILE_RELEASE_STRIP=none CARGO_PROFILE_RELEASE_DEBUG=1
  step build cargo build --release -p fffmpeg
  sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 >/dev/null
  python3 - "$fmt" <<'PY'
import sys
sys.path.insert(0, "scripts")
import bench
bench.FF = "ffmpeg"
print(bench.encoder_inputs(".", "clips", sys.argv[1]))
PY
  ls -la *.y4m
  for p in ${presets//,/ }; do
    for f in *.y4m; do
      n="$p-${f%.y4m}"
      for e in ours x264; do
        [ $e = ours ] && c="target/release/fffmpeg -c:v libfffh264" || c="ffmpeg -c:v libx264"
        set -- $c; exe=$1
        perf record -e cpu-clock -F 999 -o out/p.data "$exe" -hide_banner -v error -nostats -y -i "$f" -c:v "$3" -preset "$p" -crf 25 -threads 1 -f h264 /dev/null 2>&1 | tail -n 2
        perf report -i out/p.data --stdio --no-children --percent-limit 0.4 -F overhead,sample,symbol 2>/dev/null | grep -v '^$' | cut -c1-150 > "out/$n-$e.txt"
      done
      echo "== $n: samples (1 ms each) ours $(awk '!/^#/{s+=$2}END{print s}' out/$n-ours.txt) x264 $(awk '!/^#/{s+=$2}END{print s}' out/$n-x264.txt)" | tee -a "$sum"
    done
  done
  rm -f out/p.data
  ;;
ab) # fmts presets base-commit runs
  export CARGO_PROFILE_RELEASE_STRIP=none CARGO_PROFILE_RELEASE_DEBUG=1
  step utest cargo test --release -p fffmpeg-h264enc
  grep "test result" out/utest.log | tee -a "$sum"
  cp target/release/examples/h264enc new.bin
  git worktree add -q base "$4"
  (cd base && CARGO_TARGET_DIR=../target-base cargo build --release -p fffmpeg-h264enc --example h264enc) > out/base.log 2>&1
  cp target-base/release/examples/h264enc base.bin
  sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 >/dev/null
  python3 scripts/tmp-ab.py "$2" "$presets" "${5:-7}" 2>&1 | tee -a "$sum"
  ;;
bench)
  step build cargo build --release -p fffmpeg
  step bench python3 scripts/bench.py --encoder --runs "${4:-3}" --only "$presets" --pix-fmt "$fmt" --out "out/$fmt.md" --json "out/$fmt.json"
  cat "out/$fmt.md" | tee -a "$sum"
  ;;
tests)
  step build cargo build --workspace --release
  step test cargo test --workspace --release --no-fail-fast
  grep "test result" out/test.log | awk '{p+=$4;f+=$6;i+=$8}END{print "* " p " passed " f " failed " i " ignored"}' | tee -a "$sum"
  grep -E "\.\.\. FAILED|panicked at" out/test.log | sort -u | tee -a "$sum"
  ;;
esac
exit 0
