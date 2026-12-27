#!/usr/bin/env bash
# TEMPORARY (dec-speed branch): decode time of the benchmark clip for several builds of the
# decoder. Problems are written to the report; the script always ends with status 0.
out=${1:-probe-out}
runs=${2:-5}
mkdir -p "$out"
out=$(cd "$out" && pwd)
rep=$out/report.md
clip=${CLIP:-$out/h264.mp4}
export CARGO_PROFILE_RELEASE_STRIP=false
{
    echo "## H.264 decoder builds"
    echo '```'
    uname -srm
    lscpu 2>/dev/null | grep -E 'Model name' || true
    rustc --version
    echo '```'
} >"$rep"
[ -f "$clip" ] || ffmpeg -v error -y -f lavfi -i testsrc2=s=1920x1080:r=30:d=60 -f lavfi -i sine=f=440:d=60 -c:v libx264 \
    -preset veryfast -bf 2 -g 60 -pix_fmt yuv420p -c:a aac -b:a 128k "$clip" || echo "no clip" >>"$rep"
root=$(pwd)
build() { # build NAME RUSTFLAGS [SOURCE_DIR]
    (cd "${3:-.}" && RUSTFLAGS="$2" cargo build --release --target-dir "$root/target/ab-$1" -p fffmpeg-h264 --example decode_bench) \
        >"$out/build-$1.log" 2>&1 || echo "build $1 failed: $(grep -m1 '^error' "$out/build-$1.log")" >>"$rep"
}
exe() { echo "target/ab-$1/release/examples/decode_bench"; }

names="base"
build base ""
if [ -n "${AB_MAIN:-}" ] && git fetch -q --depth 1 origin main && git worktree add -q -f target/main-src FETCH_HEAD; then
    build main "" target/main-src
    names="$names main"
fi
if [ -n "${AB_V3:-}" ]; then
    build v3 "-C target-cpu=x86-64-v3"
    names="$names v3"
fi
if [ -n "${AB_PGO:-}" ]; then
    rustup component add llvm-tools >/dev/null 2>&1 || true
    prof=$(find "$(rustc --print sysroot)" -name 'llvm-profdata*' | head -n 1)
    rm -rf "$out/pgo"
    build gen "-Cprofile-generate=$out/pgo"
    "$(exe gen)" "$clip" --stream >/dev/null 2>&1
    if [ -n "$prof" ] && "$prof" merge -o "$out/h264.profdata" "$out/pgo"; then
        build pgo "-Cprofile-use=$out/h264.profdata"
        names="$names pgo"
    else
        echo "no profile (llvm-profdata: '$prof')" >>"$rep"
    fi
    rm -rf "$out/pgo"
fi

python3 - "$runs" "$clip" "$root" "$names" >>"$rep" 2>&1 <<'PY' || true
import hashlib, os, subprocess, sys, time
runs, clip, root, names = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4].split()
cmds = {"ffmpeg": lambda t: ["ffmpeg", "-v", "error", "-hwaccel", "none"] + (["-threads", "1"] if t == 1 else []) + ["-i", clip, "-an", "-f", "null", "-"]}
for n in names:
    e = os.path.join(root, "target/ab-%s/release/examples/decode_bench" % n)
    if os.path.exists(e):
        cmds[n] = lambda t, e=e: [e, clip, "--stream", "--threads", str(t)]
best = {}
for t in (1, 0):
    for _ in range(runs):  # interleaved, so that a drifting machine hits all alike
        for n, c in cmds.items():
            t0, c0 = time.time(), os.times()
            ok = subprocess.run(c(t), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
            c1 = os.times()
            w = time.time() - t0 if ok else float("inf")
            u = c1.children_user + c1.children_system - c0.children_user - c0.children_system
            a = best.get((n, t), (float("inf"), float("inf")))
            best[n, t] = (min(a[0], w), min(a[1], u))
print("\n| build | 1 thread wall | CPU | vs ffmpeg | all cores wall | CPU | vs ffmpeg |\n|---|---|---|---|---|---|---|")
for n in cmds:
    a, b = best[n, 1], best[n, 0]
    print("| %s | %.3f | %.3f | %.2f | %.3f | %.3f | %.2f |" % (n, *a, best["ffmpeg", 1][0] / a[0], *b, best["ffmpeg", 0][0] / b[0]))
print()
def md5(cmd):
    return hashlib.md5(subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout).hexdigest()
short = clip + ".short.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-t", "5", "-c", "copy", short])
print("md5 ffmpeg", md5(["ffmpeg", "-v", "error", "-hwaccel", "none", "-i", short, "-an", "-f", "rawvideo", "-"]))
for n in cmds:
    if n != "ffmpeg":
        print("md5", n, md5([cmds[n](0)[0], short, "--threads", "0", "--out", "-"]))
os.remove(short)
PY
[ -n "${CLIP:-}" ] || rm -f "$clip"
cat "$rep"
exit 0
