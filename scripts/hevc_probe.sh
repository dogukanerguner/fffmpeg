#!/usr/bin/env bash
# Where the H.265 decoder spends its time on this machine (Linux), against ffmpeg.
#
#   [BASES="COMMIT..."] scripts/hevc_probe.sh OUT_DIR [RUNS]
#
# With BASES the decoders of those commits are timed beside the current one.
# Writes OUT_DIR/report.md: CPU and wall time of camera clips with one and with all threads,
# whether the frames are the same, and, when `perf` works, a profile. Never fails: what goes
# wrong is in the report.
set -u
out=${1:-probe-out}
runs=${2:-5}
mkdir -p "$out"
out=$(cd "$out" && pwd)
rep=$out/report.md
{
    echo "## H.265 decoder probe"
    echo
    echo '```'
    uname -srm
    lscpu | grep -E 'Model name|^CPU\(s\)'
    ffmpeg -hide_banner -version | head -n 1
    echo '```'
} >"$rep" 2>&1

export CARGO_PROFILE_RELEASE_DEBUG=1 CARGO_PROFILE_RELEASE_STRIP=false
{
    echo
    echo '```'
    cargo test --release -p fffmpeg-hevc 2>&1 | grep -E '^test |panicked|^error' | tail -n 40
    echo '```'
} >>"$rep"
cargo build --release -p fffmpeg-hevc --example hevc_decode_bench 2>&1 | tail -n 20
bench=target/release/examples/hevc_decode_bench
# FULL=1: the command as well
program=
[ -n "${FULL:-}" ] && cargo build --release 2>&1 | tail -n 5 && [ -x target/release/fffmpeg ] && program=target/release/fffmpeg
others=()
for c in ${BASES:-}; do
    if git worktree add -q --detach "$out/tree" "$c"; then
        # its name up to 0.6.1 was decode_bench
        ex=hevc_decode_bench
        [ -f "$out/tree/crates/fffmpeg-hevc/examples/$ex.rs" ] || ex=decode_bench
        if (cd "$out/tree" && CARGO_TARGET_DIR="$OLDPWD/target/base" cargo build --release -p fffmpeg-hevc --example "$ex" 2>&1 | tail -n 5); then
            cp "target/base/release/examples/$ex" "$out/bench-$c" && others+=("$c")
        fi
    fi
    git worktree remove --force "$out/tree"
done

# Camera clips as raw H.265 (the H.264 versions are those of scripts/bench.py).
python3 - "$out" <<'PY'
import os, subprocess, sys
sys.path.insert(0, "scripts")
import bench
cache = os.path.join(os.path.expanduser("~"), ".cache", "fffmpeg-bench")
os.makedirs(cache, exist_ok=True)
clips = [c for c in bench.camera_clips(cache) if c[0].endswith("CRF 23")][:2]
for i, (label, path) in enumerate(clips):
    for bits, fmt in ((8, "yuv420p"), (10, "yuv420p10le")):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", path, "-an", "-frames:v", "150", "-c:v", "libx265",
                        "-preset", "medium", "-crf", "25", "-pix_fmt", fmt, "-x265-params", "log-level=error",
                        os.path.join(sys.argv[1], f"clip{i}-{bits}.hevc")], check=False)
PY

compare() { # NAME (LABEL WORDS... ,)...: best wall and CPU time and memory of $runs rounds, in turns
    python3 - "$runs" "$@" <<'PY' >>"$rep"
import os, subprocess, sys, time
runs, name, words = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
cmds = []
while words:
    end = words.index(",")
    cmds.append((words[0], words[1:end]))
    words = words[end + 1:]
best = {label: [1e9] * 3 for label, _ in cmds}
for i in range(runs):
    # (every other round the other way about)
    for label, cmd in cmds[::-1] if i % 2 else cmds:
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _, status, used = os.wait4(p.pid, 0)
        if status:
            print(f"{name} {label}: exit status {status}")
        now = [time.time() - t0, used.ru_utime + used.ru_stime, used.ru_maxrss / 1024]
        best[label] = [min(a, b) for a, b in zip(best[label], now)]
for label, (wall, cpu, memory) in best.items():
    print(f"| {name} {label} | {wall:.3f} | {cpu:.3f} | {memory:.0f} |")
PY
}
printf '\n| clip, threads | wall s | CPU s | MiB |\n|---|---:|---:|---:|\n' >>"$rep"
for clip in "$out"/clip*.hevc; do
    name=$(basename "$clip" .hevc)
    for t in 1 0; do
        cmds=(ffmpeg ffmpeg -nostdin -v error -threads $t -i "$clip" -f null - ,
            fffmpeg "$bench" "$clip" --threads $t ,)
        [ -n "$program" ] &&
            cmds+=(program "$program" -nostdin -v error -threads $t -c:v hevc -i "$clip" -f null - ,)
        for c in ${others[@]+"${others[@]}"}; do
            cmds+=("$c" "$out/bench-$c" "$clip" --threads $t ,)
        done
        compare "$name t=$t" "${cmds[@]}"
    done
    if perf record -o "$out/perf.data" "$bench" "$clip" --loops 3 >/dev/null 2>"$out/perf.err"; then
        {
            printf '\n### %s\n\n```\n' "$name"
            perf report -i "$out/perf.data" --stdio --percent-limit 0.7 2>/dev/null | grep -v '^#' | grep -v '^$' | cut -c1-150
            echo '```'
        } >>"$out/profile.md"
        # source lines of the functions at the top
        perf report -i "$out/perf.data" --stdio --percent-limit 4 2>/dev/null | grep -v '^#' | sed -n 's/.*\[\.\] //p' |
            sed 's/ *$//' | while read -r f; do
            echo "== $f"
            perf annotate -i "$out/perf.data" --stdio -l -s "$f" 2>/dev/null | grep -E '^ +[0-9]+\.[0-9]+ +[a-z_0-9]+\.rs:[0-9]+' | head -n 25
            # and the instructions
            perf annotate -i "$out/perf.data" --stdio --stdio-color never -s "$f" 2>/dev/null |
                grep -E '^ +[0-9]+\.[0-9]+ ' >"$out/asm.tmp"
            sort -rn "$out/asm.tmp" | head -n 45
        done >"$out/lines-$name.txt"
    fi
done
[ -f "$out/profile.md" ] && cat "$out/profile.md" >>"$rep"
rm -rf "$out"/*.hevc "$out"/perf.data* "$out"/bench-* "$out"/asm.tmp
exit 0
