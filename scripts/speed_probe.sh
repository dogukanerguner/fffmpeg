#!/usr/bin/env bash
# TEMPORARY. speed_probe.sh OUT RUNS [BASE_REF]; every scripts/ab/NAME.patch is one more build. Never fails.
out=${1:-probe-out}; runs=${2:-5}; mkdir -p "$out"; out=$(cd "$out" && pwd); root=$(pwd); rep=$out/report.md
export CARGO_PROFILE_RELEASE_DEBUG=1 CARGO_PROFILE_RELEASE_STRIP=false
{ echo "## Speed probe"; uname -srm; lscpu | grep 'Model name'; nproc; ffmpeg -version | head -n 1; } >"$rep"
T=()
build() { (cd "$2" && cargo build --release --target-dir "$root/target/ab" -p fffmpeg $F) >"$out/build-$1.log" 2>&1 && cp "$root/target/ab/release/fffmpeg" "target/bin-$1" \
    && T+=("$1=$root/target/bin-$1") || { echo "build of $1 failed" >>"$rep"; tail -n 20 "$out/build-$1.log" >>"$rep"; }; }
mkdir -p target; F=
case $(uname -m) in x86_64) a=x86_64; F='--features fffmpeg-codecs-video/asm' ;; *) a=aarch64 ;; esac
v3=fffmpeg-0.3.0-$a-unknown-linux-gnu.tar.gz
mkdir -p target/v3 && curl -fsSL -o target/v3.tgz "https://github.com/${GITHUB_REPOSITORY}/releases/download/v0.3.0/$v3" && tar -xzf target/v3.tgz -C target/v3 \
    && b=$(find target/v3 -name fffmpeg -type f | head -n 1) && [ -n "$b" ] && T+=("v030=$root/$b")
build new .
[ -n "${AB:-}" ] || rm -rf scripts/ab
if [ -n "${BASE:-}" ]; then git fetch -q --depth 1 origin "$BASE" && git worktree add -q -f target/base-src FETCH_HEAD && build base target/base-src; fi
for p in scripts/ab/*.patch; do
    [ -f "$p" ] || continue
    n=$(basename "$p" .patch); git worktree add -q -f "target/$n-src" HEAD && (cd "target/$n-src" && git apply "$root/$p") && build "$n" "target/$n-src"
done
if [ -n "${TESTS:-}" ]; then cargo test --release --target-dir "$root/target/ab" $TESTS --no-fail-fast >"$out/test.log" 2>&1; grep -E "^test result|FAILED|panicked" "$out/test.log" | head -n 30 >>"$rep"; fi
PERF=$(find -L /usr/lib/linux-tools* /usr/lib/linux-perf* /usr/bin/perf -maxdepth 3 -name perf -type f -size +100k 2>/dev/null | tail -n 1); export PERF
sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 >/dev/null 2>&1
python3 scripts/speed_probe.py "$out" "$runs" "${T[@]}" >>"$rep" 2>"$out/measure.log"
if [ -n "${H264:-}" ]; then bash scripts/speed_h264.sh "$out" "$runs" >/dev/null 2>&1; cat "$out/h264.md" >>"$rep"; fi
if [ -n "${AB:-}" ]; then python3 scripts/speed_opus.py 11 "${T[@]}" >>"$rep" 2>>"$out/measure.log"; fi
cat "$rep"; exit 0
