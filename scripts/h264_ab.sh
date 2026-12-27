#!/usr/bin/env bash
# TEMPORARY: the H.264 decoder of this tree against that of another commit and ffmpeg,
# on the camera clips of scripts/bench.py.
#   scripts/h264_ab.sh OUT_DIR RUNS [BASE_REF]; every scripts/ab/NAME.patch is measured as well
# Never fails: problems are reported in OUT_DIR/report.md.
out=${1:-probe-out}; runs=${2:-5}; ref=${3:-origin/h264-natural}
mkdir -p "$out"; out=$(cd "$out" && pwd); root=$(pwd); rep=$out/report.md
export CARGO_PROFILE_RELEASE_DEBUG=1 CARGO_PROFILE_RELEASE_STRIP=false
{ echo "## H.264 A/B"; uname -srm; lscpu 2>/dev/null | grep 'Model name'; nproc 2>/dev/null; } >"$rep"
build() { (cd "$2" && cargo build --release --target-dir "$root/target/ab" -p fffmpeg-h264 --example decode_bench) >"$out/build-$1.log" 2>&1 \
    && cp "$root/target/ab/release/examples/decode_bench" "$out/dec-$1" || { echo "build of $1 failed" >>"$rep"; tail -n 20 "$out/build-$1.log" >>"$rep"; }; }
build new .
git fetch -q --depth 1 origin "${ref#origin/}" && git worktree add -q -f target/base-src FETCH_HEAD && build base target/base-src
for p in scripts/ab/*.patch; do
    [ -f "$p" ] || continue
    n=$(basename "$p" .patch)
    git worktree add -q -f "target/$n-src" HEAD && (cd "target/$n-src" && git apply "$root/$p") && build "$n" "target/$n-src"
done
if [ -n "${TEST:-}" ]; then
    cargo test --release --target-dir "$root/target/ab" -p fffmpeg-h264 --no-fail-fast >"$out/test.log" 2>&1
    { echo; echo "tests:"; grep -E "^test result|FAILED|panicked" "$out/test.log" | head -n 30; } >>"$rep"
fi
python3 - "$out" "$runs" >>"$rep" 2>"$out/measure.log" <<'PY'
import glob, hashlib, math, os, subprocess, sys, time
sys.path.insert(0, "scripts")
import bench
out, runs = sys.argv[1], int(sys.argv[2])
clips = bench.camera_clips(os.environ.get("CLIPS") or os.path.expanduser("~/.cache/fffmpeg-bench"))
names = ["ffmpeg"] + [n for n in ["base", "new"] + sorted(os.path.basename(p)[:-6] for p in glob.glob("scripts/ab/*.patch")) if os.path.exists(f"{out}/dec-{n}")]
# The allocator settings of the command line tool, which decode_bench does not make.
cli_env = dict(os.environ, MALLOC_MMAP_THRESHOLD_="33554432", MALLOC_TRIM_THRESHOLD_="268435456")
ratio = {}
def md5(p):
    h = hashlib.md5()
    with subprocess.Popen(p, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as q:
        for b in iter(lambda: q.stdout.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
for label, c in clips:
    best, rss = {}, {}
    def cmd(n, t):
        if n == "ffmpeg":
            return ["ffmpeg", "-v", "error", "-hwaccel", "none", "-threads", str(t), "-i", c, "-an", "-f", "null", "-"]
        return [f"{out}/dec-{n}", c, "--stream", "--threads", str(t)]
    for i in range(runs):
        for t in (1, 0):
            for n in names[i % len(names):] + names[:i % len(names)]:
                w = time.time()
                q = subprocess.Popen(cmd(n, t), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=None if n == "ffmpeg" else cli_env)
                _, _, ru = os.wait4(q.pid, 0)
                q.returncode = 0
                w, u = time.time() - w, ru.ru_utime + ru.ru_stime
                o = best.get((n, t), (9e9, 9e9))
                best[n, t] = (min(o[0], w), min(o[1], u))
                rss.setdefault((n, t), []).append(ru.ru_maxrss >> 10)
    print(f"\n### {label} ({os.path.getsize(c) >> 20} MiB)\n\n| | 1 thread wall | CPU | vs ffmpeg | all wall | CPU | vs ffmpeg | MB 1t | MB all |\n|---|---|---|---|---|---|---|---|---|")
    for n in names:
        row = [n]
        for t in (1, 0):
            w, u = best[n, t]
            q = best["ffmpeg", t][0] / w
            ratio.setdefault((n, t), []).append(q)
            row += [f"{w:.3f}", f"{u:.3f}", f"{q:.2f}"]
        row += [str(sorted(rss[n, t])[runs // 2]) for t in (1, 0)]
        print("| " + " | ".join(row) + " |")
    ref = md5(["ffmpeg", "-v", "error", "-hwaccel", "none", "-i", c, "-an", "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
    bad = [f"{n}/{t}" for n in names[1:] for t in ("1", "0") if md5([f"{out}/dec-{n}", c, "--stream", "--threads", t, "--out", "-"]) != ref]
    print("\nmd5:", "MISMATCH " + " ".join(bad) if bad else "all equal", ref)
    sys.stdout.flush()
print("\n### geometric mean\n\n| | 1 thread | all |\n|---|---|---|")
for n in names:
    print(f"| {n} | " + " | ".join("%.3f" % math.exp(sum(map(math.log, ratio[n, t])) / len(clips)) for t in (1, 0)) + " |")
PY
if [ -n "${SWEEP:-}" ]; then
python3 - "$out" "$runs" >>"$rep" 2>>"$out/measure.log" <<'PY'
# Wall time, processor time and peak memory against the number of pictures in flight.
import os, resource, subprocess, sys, time
sys.path.insert(0, "scripts")
import bench
out, runs = sys.argv[1], int(sys.argv[2])
n = os.cpu_count()
sweep = sorted({n, n + 1, n + 2, n + 3, n + 4, 2 * n, 2 * n + 2, 3 * n})
print("\n### sweep\n\n| clip | ffmpeg | " + " | ".join(map(str, sweep)) + " |\n|" + "---|" * (len(sweep) + 2))
for label, c in bench.camera_clips(os.environ.get("CLIPS") or os.path.expanduser("~/.cache/fffmpeg-bench")):
    cmds = [["ffmpeg", "-v", "error", "-hwaccel", "none", "-i", c, "-an", "-f", "null", "-"]]
    cmds += [[f"{out}/dec-new", c, "--stream", "--threads", str(t)] for t in sweep]
    best = [(9e9, 0, 0)] * len(cmds)
    for _ in range(runs):
        for i, cmd in enumerate(cmds):
            w = time.time()
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _, _, ru = os.wait4(p.pid, 0)
            best[i] = min(best[i], (time.time() - w, ru.ru_utime + ru.ru_stime, ru.ru_maxrss >> 10))
    print(f"| {label} | " + " | ".join("%.3f s, %.2f cpu, %d MB" % b for b in best) + " |")
PY
fi
perf=$(find -L /usr/lib/linux-tools* /usr/lib/linux-perf* /usr/bin/perf -maxdepth 3 -name 'perf' -type f -size +100k 2>/dev/null | tail -n 1)
echo "perf: ${perf:-none}" >>"$rep"
if [ -n "$perf" ]; then
    sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 >/dev/null 2>&1
    for f in "$HOME"/.cache/fffmpeg-bench/*.mp4; do
        clip=$(basename "$f" .mp4)
        for who in new ffmpeg; do
            if [ $who = new ]; then set -- "$out/dec-new" "$f" --stream; else set -- ffmpeg -v error -hwaccel none -threads 1 -i "$f" -an -f null -; fi
            MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 setarch "$(uname -m)" -R "$perf" record -e cpu-clock -F 2500 -o "$out/perf.data" "$@" >/dev/null 2>&1
            "$perf" report -i "$out/perf.data" --stdio --sort dso,symbol 2>/dev/null | grep -vE '^(#|$)' | cut -c1-120 | head -n 45 >"$out/profile-$clip-$who.txt"
            [ $who = new ] || continue
            "$perf" script -i "$out/perf.data" -F ip 2>/dev/null | python3 -c '
import collections, sys
b, c = 0x555555554000, collections.Counter()
for l in sys.stdin:
    a = int(l.split()[0], 16); c[a - b if b <= a < b + (1 << 32) else a] += 1
for a, n in c.most_common(): print(n, format(a, "x"))' >"$out/profile-$clip-ips.txt"
            head -n 4000 "$out/profile-$clip-ips.txt" | python3 scripts/h264_probe_lines.py "$out/dec-new" >"$out/lines-$clip.txt" 2>/dev/null
        done
    done
    rm -f "$out"/perf.data*
fi
cat "$rep"
exit 0
