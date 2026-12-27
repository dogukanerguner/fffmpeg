#!/usr/bin/env bash
# TEMPORARY: the H.264 decoder of this tree against that of another commit and ffmpeg.
#   scripts/h264_ab.sh OUT_DIR RUNS [BASE_REF]; every scripts/ab/NAME.patch is measured as well
# Never fails: problems are reported in OUT_DIR/report.md.
out=${1:-probe-out}; runs=${2:-5}; ref=${3:-origin/main}
mkdir -p "$out"; out=$(cd "$out" && pwd); root=$(pwd); rep=$out/report.md
export CARGO_PROFILE_RELEASE_DEBUG=1 CARGO_PROFILE_RELEASE_STRIP=false
{ echo "## H.264 A/B"; uname -srm; lscpu 2>/dev/null | grep 'Model name'; nproc 2>/dev/null; cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null; } >"$rep"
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
clips=$out/clips; mkdir -p "$clips"
ffmpeg -v error -y -f lavfi -i testsrc2=s=1920x1080:r=30:d=60 -c:v libx264 -preset veryfast -bf 2 -g 60 -pix_fmt yuv420p "$clips/bench.mp4"
ffmpeg -v error -y -f lavfi -i "testsrc2=s=2304x1296:r=30:d=15,noise=alls=6:allf=t,crop=1920:1080:x='190+150*sin(t*0.7)':y='100+80*cos(t*0.9)'" \
    -c:v libx264 -preset medium -crf 26 -pix_fmt yuv420p "$clips/moving.mp4"
python3 - "$out" "$runs" >>"$rep" <<'PY'
import glob, hashlib, os, subprocess, sys, time
out, runs = sys.argv[1], int(sys.argv[2])
for clip in ("bench", "moving"):
    c = f"{out}/clips/{clip}.mp4"
    best = {}
    names = ["ffmpeg"] + [n for n in ["base", "new"] + sorted(os.path.basename(p)[:-6] for p in glob.glob("scripts/ab/*.patch")) if os.path.exists(f"{out}/dec-{n}")]
    def cmd(n, t):
        if n == "ffmpeg":
            return ["ffmpeg", "-v", "error", "-hwaccel", "none", "-threads", str(t), "-i", c, "-an", "-f", "null", "-"]
        return [f"{out}/dec-{n}", c, "--stream", "--threads", str(t)]
    for _ in range(runs):
        for t in (1, 0):
            for n in names:
                a, w = os.times(), time.time()
                subprocess.run(cmd(n, t), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                w, b = time.time() - w, os.times()
                u = b.children_user + b.children_system - a.children_user - a.children_system
                o = best.get((n, t), (9e9, 9e9))
                best[n, t] = (min(o[0], w), min(o[1], u))
    print(f"\n### {clip} ({os.path.getsize(c) >> 20} MiB)\n\n| | 1 thread wall | CPU | vs ffmpeg | all wall | CPU | vs ffmpeg |\n|---|---|---|---|---|---|---|")
    for n in names:
        row = [n]
        for t in (1, 0):
            w, u = best[n, t]
            row += [f"{w:.3f}", f"{u:.3f}", f"{best['ffmpeg', t][0] / w:.2f}"]
        print("| " + " | ".join(row) + " |")
    def md5(p):
        h = hashlib.md5()
        with subprocess.Popen(p, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as q:
            for b in iter(lambda: q.stdout.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    print("\nmd5", "ffmpeg", md5(["ffmpeg", "-v", "error", "-hwaccel", "none", "-i", c, "-an", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]))
    for n in names[1:]:
        for t in ("1", "0"):
            print("md5", n, t, md5([f"{out}/dec-{n}", c, "--stream", "--threads", t, "--out", "-"]))
    sys.stdout.flush()
PY
perf=$(find -L /usr/lib/linux-tools* /usr/lib/linux-perf* /usr/bin/perf -maxdepth 3 -name 'perf' -type f -size +100k 2>/dev/null | tail -n 1)
echo "perf: ${perf:-none}" >>"$rep"
if [ -n "$perf" ]; then
    sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 >/dev/null 2>&1
    for clip in bench moving; do
        setarch "$(uname -m)" -R "$perf" record -e cpu-clock -F 2500 -o "$out/perf.data" "$out/dec-new" "$clips/$clip.mp4" --stream >/dev/null 2>&1
        "$perf" report -i "$out/perf.data" --stdio --sort dso,symbol 2>/dev/null | grep -v '^$' | cut -c1-150 | head -n 60 >"$out/profile-$clip.txt"
        "$perf" script -i "$out/perf.data" -F ip 2>/dev/null | python3 -c '
import collections, sys
b, c = 0x555555554000, collections.Counter()
for l in sys.stdin:
    a = int(l.split()[0], 16); c[a - b if b <= a < b + (1 << 32) else a] += 1
for a, n in c.most_common(): print(n, format(a, "x"))' >"$out/profile-$clip-ips.txt"
        head -n 4000 "$out/profile-$clip-ips.txt" | python3 scripts/h264_probe_lines.py "$out/dec-new" >"$out/lines-$clip.txt" 2>/dev/null
        { echo; echo "### profile $clip"; echo '```'; head -n 34 "$out/profile-$clip.txt"; echo '```'; } >>"$rep"
    done
    rm -f "$out/perf.data"
fi
rm -rf "$clips"
cat "$rep"
exit 0
