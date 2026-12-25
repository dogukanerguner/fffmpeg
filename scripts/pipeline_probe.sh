#!/usr/bin/env bash
# Where the time of `fffmpeg -i clip -an -f null -` goes compared with the decoder alone
# (temporary; run by the h264-probe job with only=pipeline).
set -u
out=${1:-probe-out}
mkdir -p "$out"
rep="$out/report.md"
clip="$out/clip.mp4"
{
    echo "## Pipeline probe"
    echo
    echo '```'
    uname -srm
    lscpu | grep -E '^(Model name|CPU\(s\)|L2 cache|L3 cache)'
    echo '```'
} >"$rep"
ffmpeg -v error -y -f lavfi -i testsrc2=s=1920x1080:r=30:d=60 -f lavfi -i sine=f=440:d=60 -c:v libx264 -preset veryfast \
    -bf 2 -g 60 -pix_fmt yuv420p -c:a aac -b:a 128k "$clip" || exit 1
root=$(pwd)
cargo build --release --target-dir target/probe -p fffmpeg-h264 --example decode_bench >"$out/build.log" 2>&1 || { tail -n 40 "$out/build.log"; exit 1; }
cargo build --release --target-dir target/probe -p fffmpeg >>"$out/build.log" 2>&1 || { tail -n 40 "$out/build.log"; exit 1; }
maincli=""
if git fetch -q --depth 1 origin main 2>/dev/null && git worktree add -q -f target/main-src FETCH_HEAD 2>/dev/null; then
    (cd target/main-src && cargo build --release --target-dir "$root/target/probe-main" -p fffmpeg) >>"$out/build.log" 2>&1 &&
        maincli=target/probe-main/release/fffmpeg
fi
bin=target/probe/release/examples/decode_bench
cli=target/probe/release/fffmpeg
one() { # one LABEL CMD...: wall and CPU of a single run
    python3 - "$@" <<'PY' >>"$rep"
import os, subprocess, sys, time
label, cmd = sys.argv[1], sys.argv[2:]
t0 = time.time(); c0 = os.times()
subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
c1 = os.times()
print(f"| {label} | {time.time() - t0:.3f} | {c1.children_user - c0.children_user:.3f} | {c1.children_system - c0.children_system:.3f} |")
PY
}
for threads in 1 0; do
    {
        echo
        echo "### Single runs in rotating order, decoder threads: $threads (0 = all cores)"
        echo
        echo "| configuration | wall s | user s | system s |"
        echo "|---|---|---|---|"
    } >>"$rep"
    ft=(); [ "$threads" = 1 ] && ft=(-threads 1)
    for pass in 1 2 3 4 5 6 7 8; do
        for k in 0 1 2 3 4 5; do
            case $(((k + pass) % 6)) in
            4) [ -n "$maincli" ] && MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 one "command, main branch, thresholds from the environment ($pass)" "$maincli" -v error -hwaccel none "${ft[@]}" -i "$clip" -an -f null - ;;
            5) [ -n "$maincli" ] && MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 MALLOC_TOP_PAD_=67108864 one "command, main branch, thresholds and top pad ($pass)" "$maincli" -v error -hwaccel none "${ft[@]}" -i "$clip" -an -f null - ;;
            0) one "decoder ($pass)" "$bin" "$clip" --stream --threads "$threads" ;;
            1) one "command ($pass)" "$cli" -v error -hwaccel none "${ft[@]}" -i "$clip" -an -f null - ;;
            2) [ -n "$maincli" ] && one "command, main branch ($pass)" "$maincli" -v error -hwaccel none "${ft[@]}" -i "$clip" -an -f null - ;;
            3) one "ffmpeg ($pass)" ffmpeg -v error -hwaccel none "${ft[@]}" -i "$clip" -an -f null - ;;
            esac
        done
    done
done
perf=$(ls /usr/lib/linux-tools*/perf /usr/lib/linux-tools/*/perf 2>/dev/null | tail -n 1)
[ -n "$perf" ] || perf=$(command -v perf || true)
if [ -n "$perf" ]; then
    sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 >/dev/null 2>&1 || true
    for what in decoder command "command of the main branch" "command, all cores" "command of the main branch, all cores"; do
        case $what in
        decoder) cmd=("$bin" "$clip" --stream) ;;
        command) cmd=("$cli" -v error -hwaccel none -threads 1 -i "$clip" -an -f null -) ;;
        "command of the main branch") cmd=("$maincli" -v error -hwaccel none -threads 1 -i "$clip" -an -f null -) ;;
        "command, all cores") cmd=("$cli" -v error -hwaccel none -i "$clip" -an -f null -) ;;
        *) cmd=("$maincli" -v error -hwaccel none -i "$clip" -an -f null -) ;;
        esac
        {
            echo
            echo "### $what: counters and samples by thread"
            echo
            echo '```'
            "$perf" stat -e task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,cache-misses "${cmd[@]}" 2>&1 >/dev/null | grep -vE '^$' | head -n 20
            "$perf" record -e cpu-clock -F 2500 -o "$out/perf.data" "${cmd[@]}" >/dev/null 2>&1
            "$perf" report -i "$out/perf.data" --stdio --sort comm,dso 2>/dev/null | grep -v '^$' | grep -v '^#' | cut -c1-120 | head -n 30
            echo
            "$perf" report -i "$out/perf.data" --stdio --sort dso,symbol 2>/dev/null | grep -v '^$' | grep -v '^#' | grep -vE 'fffmpeg_h264|decode_bench ' | grep kernel | cut -c1-110 | head -n 12
            echo '```'
        } >>"$rep"
        rm -f "$out/perf.data"
    done
fi
# The streams of the robustness tests on this machine (they are made with ffmpeg here).
{
    echo
    echo "### Robustness test streams"
    echo
    echo '```'
    cargo test --release --target-dir target/probe -p fffmpeg-h264 --test robustness -- --nocapture 2>&1 | grep -E 'checksum|test result|panicked' | cut -c1-200
    echo '```'
    echo
    echo "### The same tests as they are on the main branch, twelve times"
    echo
    echo '```'
    for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
        (cd target/main-src && cargo test --release --target-dir "$root/target/probe-main" -p fffmpeg-h264 --test robustness 2>&1) | grep -E 'test result|panicked|left:|right:|frame size' | cut -c1-200
    done
    echo '```'
} >>"$rep"
rm -f "$clip"
cat "$rep"
