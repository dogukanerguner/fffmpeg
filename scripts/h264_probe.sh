#!/usr/bin/env bash
# Where the native H.264 decoder spends its time on this machine (Linux).
#
#   scripts/h264_probe.sh OUT_DIR [RUNS]
#
# Writes OUT_DIR/report.md: decode time of the benchmark clip against ffmpeg, against the
# decoder of the main branch and with single changes switched off; time per kernel per
# SIMD tier; and, when `perf` works, a sampling profile (OUT_DIR/profile-*.txt, with the
# binaries it refers to).
set -u
out=${1:-probe-out}
runs=${2:-5}
mkdir -p "$out"
out=$(cd "$out" && pwd)
rep=$out/report.md
clip=$out/h264.mp4
export CARGO_PROFILE_RELEASE_DEBUG=1 CARGO_PROFILE_RELEASE_STRIP=false

{
    echo "## H.264 decoder probe"
    echo
    echo '```'
    uname -srm
    lscpu | grep -E 'Model name|^CPU\(s\)' || true
    ffmpeg -hide_banner -version | head -n 1
    rustc --version
    echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null) defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null)"
    echo '```'
} >"$rep"

ffmpeg -v error -y -f lavfi -i testsrc2=s=1920x1080:r=30:d=60 -f lavfi -i sine=f=440:d=60 -c:v libx264 -preset veryfast \
    -bf 2 -g 60 -pix_fmt yuv420p -c:a aac -b:a 128k "$clip" || exit 1

build() { # build DIR RUSTFLAGS [SOURCE_DIR]
    (cd "${3:-.}" && RUSTFLAGS="$2" cargo build --release --target-dir "$root/$1" -p fffmpeg-h264 --example decode_bench \
        -p fffmpeg-h264dsp --example bench) >"$out/build.log" 2>&1 || { tail -n 40 "$out/build.log"; exit 1; }
}
root=$(pwd)
build target/probe ""
# The decoder of the main branch, for comparison in the same run.
main=""
if git fetch -q --depth 1 origin main 2>/dev/null && git worktree add -q -f target/main-src FETCH_HEAD 2>/dev/null; then
    build target/probe-main "" target/main-src
    main=target/probe-main/release/examples/decode_bench
fi
# Other commits to time in the same run: lines "LABEL COMMIT" in scripts/h264_probe_refs.txt.
variants=()
if [ -f scripts/h264_probe_refs.txt ]; then
    while read -r label sha flags; do
        [ -n "$sha" ] || continue
        if [ "$sha" = . ]; then
            build "target/probe-$label" "$flags"
            variants+=("$label")
        elif git fetch -q --depth 1 origin "$sha" 2>/dev/null && git worktree add -q -f "target/src-$label" FETCH_HEAD 2>/dev/null; then
            build "target/probe-$label" "$flags" "target/src-$label"
            variants+=("$label")
        fi
    done <scripts/h264_probe_refs.txt
fi
cargo build --release --target-dir target/probe -p fffmpeg >"$out/build-cli.log" 2>&1 ||
    { tail -n 40 "$out/build-cli.log"; exit 1; }
bin=target/probe/release/examples/decode_bench
cli=target/probe/release/fffmpeg
cp "$bin" "$out/decode_bench"
cp "$cli" "$out/fffmpeg"

# best_of LABEL CMD...: best user+system and wall time of $runs runs.
best_of() {
    local label=$1
    shift
    python3 - "$runs" "$label" "$@" <<'PY' >>"$rep"
import os, subprocess, sys, time
runs, label, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
best_cpu = best_wall = 1e9
for _ in range(runs):
    t0 = time.time(); c0 = os.times()
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c1 = os.times()
    best_wall = min(best_wall, time.time() - t0)
    best_cpu = min(best_cpu, c1.children_user + c1.children_system - c0.children_user - c0.children_system)
print(f"| {label} | {best_wall:.2f} | {best_cpu:.2f} |")
PY
}

# The frames must be those of ffmpeg, with every tier and with threads.
{
    echo
    echo "### Output check (md5 of the decoded frames)"
    echo
    echo '```'
    echo "ffmpeg        $(ffmpeg -v error -hwaccel none -i "$clip" -an -f rawvideo - | md5sum | cut -c1-32)"
    for tier in avx2 sse2; do
        for t in 1 0; do
            echo "$tier threads=$t $(FFFMPEG_SIMD=$tier "$bin" "$clip" --threads $t --out - 2>/dev/null | md5sum | cut -c1-32)"
        done
    done
    echo '```'
} >>"$rep"

{
    echo
    echo "### Decode of the 1080p clip, one thread (best of $runs)"
    echo
    echo "| configuration | wall s | CPU s |"
    echo "|---|---|---|"
} >>"$rep"
# Interleaved several times, so that a drifting machine shows.
for pass in 1 2 3; do
    best_of "ffmpeg ($pass)" ffmpeg -v error -hwaccel none -threads 1 -i "$clip" -an -f null -
    [ -n "$main" ] && best_of "native, main branch ($pass)" "$main" "$clip" --stream
    for v in "${variants[@]}"; do
        best_of "native, $v ($pass)" "target/probe-$v/release/examples/decode_bench" "$clip" --stream
    done
    best_of "native ($pass)" "$bin" "$clip" --stream
    best_of "fffmpeg command, -threads 1 ($pass)" "$cli" -v error -hwaccel none -threads 1 -i "$clip" -an -f null -
done
for tier in ssse3 sse2 scalar; do
    FFFMPEG_SIMD=$tier best_of "native, $tier" "$bin" "$clip" --stream
done
{
    echo
    echo "### All cores"
    echo
    echo "| configuration | wall s | CPU s |"
    echo "|---|---|---|"
} >>"$rep"
for pass in 1 2 3; do
    best_of "ffmpeg ($pass)" ffmpeg -v error -hwaccel none -i "$clip" -an -f null -
    [ -n "$main" ] && best_of "native, main branch ($pass)" "$main" "$clip" --stream --threads 0
    for v in "${variants[@]}"; do
        best_of "native, $v ($pass)" "target/probe-$v/release/examples/decode_bench" "$clip" --stream --threads 0
    done
    best_of "native ($pass)" "$bin" "$clip" --stream --threads 0
    best_of "fffmpeg command ($pass)" "$cli" -v error -hwaccel none -i "$clip" -an -f null -
done

for tier in avx2 ssse3 sse2; do
    FFFMPEG_SIMD=$tier target/probe/release/examples/bench >"$out/kernels-$tier.txt" 2>&1 || true
done
{
    echo
    echo "### Kernels (AVX2 tier; the other tiers are in the artifact)"
    echo
    echo '```'
    cat "$out/kernels-avx2.txt"
    echo '```'
} >>"$rep"

perf=$(ls /usr/lib/linux-tools*/perf /usr/lib/linux-tools/*/perf 2>/dev/null | tail -n 1)
[ -n "$perf" ] || perf=$(command -v perf || true)

# profile NAME TITLE BINARY ARGS...: cpu-clock samples by symbol and by source line.
profile() {
    local name=$1 title=$2 exe=$3
    shift 2
    # Without address space randomisation a position independent executable is loaded
    # at 0x555555554000: subtracting that gives addresses in the file.
    if setarch "$(uname -m)" -R "$perf" record -e cpu-clock -F 2500 -o "$out/perf.data" "$@" >/dev/null 2>"$out/perf-$name.log"; then
        "$perf" script -i "$out/perf.data" -F ip 2>/dev/null | python3 -c '
import collections, sys
base, count = 0x555555554000, collections.Counter()
for line in sys.stdin:
    a = int(line.split()[0], 16)
    count[a - base if base <= a < base + (1 << 32) else a] += 1
for a, c in count.most_common():
    print(c, format(a, "x"))' >"$out/profile-$name-ips.txt"
        "$perf" report -i "$out/perf.data" --stdio --sort dso,symbol 2>/dev/null | grep -v '^$' | cut -c1-200 | head -n 70 >"$out/profile-$name-symbols.txt"
        # Source lines (innermost inlined frame, and the function it was inlined into) of the hottest addresses.
        head -n 4000 "$out/profile-$name-ips.txt" | python3 scripts/h264_probe_lines.py "$exe" >"$out/profile-$name-lines.txt" 2>"$out/lines-$name.log" || true
        {
            echo
            echo "### Profile: $title (cpu-clock samples)"
            echo
            echo '```'
            head -n 40 "$out/profile-$name-symbols.txt"
            echo
            head -n 60 "$out/profile-$name-lines.txt"
            echo '```'
        } >>"$rep"
    else
        echo >>"$rep"
        echo "perf record failed ($title): $(tail -n 2 "$out/perf-$name.log" | tr '\n' ' ')" >>"$rep"
    fi
    rm -f "$out/perf.data"
}

if [ -n "$perf" ]; then
    sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 >/dev/null 2>&1 || true
    profile decoder "decoder, one thread" "$bin" "$clip" --stream
    profile cli "fffmpeg command, -threads 1" "$cli" -v error -hwaccel none -threads 1 -i "$clip" -an -f null -
else
    echo >>"$rep"
    echo "perf is not installed: no profile." >>"$rep"
fi
rm -f "$clip"
cat "$rep"
