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
if [ -n "$1" ]; then
  step build cargo build --release -p fffmpeg
  step bench python3 scripts/bench.py --encoder --runs 3 --pix-fmt "$1" --out "out/$1.md" --json "out/$1.json"
  [ -f "out/$1.md" ] && cat "out/$1.md" | tee -a "$sum"
else
  step build cargo build --workspace --release
  step test cargo test --workspace --release --no-fail-fast
  grep "test result" out/test.log | awk '{p+=$4;f+=$6;i+=$8}END{print "* " p " passed " f " failed " i " ignored"}' | tee -a "$sum"
  grep -E "\.\.\. FAILED|panicked at" out/test.log | sort -u | tee -a "$sum"
  step pure cargo build -p fffmpeg --release --no-default-features --features native
  step clippy cargo clippy --workspace --all-targets
fi
exit 0
