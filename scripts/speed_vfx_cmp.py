#!/usr/bin/env python3
"""TEMPORARY. Our output of the filters whose tests differ by machine, as hashes, and where ffmpeg's differs."""
import hashlib, subprocess, sys, os, random
ours, ff, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
W, H, N = 64, 48, 8
random.seed(7)
def clip(path, bpp, seed):
    r = random.Random(seed); d = bytearray()
    for n in range(N):
        for i in range(int(W * H * bpp)):
            d.append((i * 3 + i // W * 7 + n * 11 + r.randrange(32) + seed * 40) & 255)
    open(path, "wb").write(d)
clip(work + "/a.yuv", 1.5, 0); clip(work + "/a.rgb", 3, 0); clip(work + "/b.rgb", 3, 1)
n = 9
with open(work + "/t.cube", "w") as f:
    f.write("LUT_3D_SIZE %d\n" % n)
    for b in range(n):
        for g in range(n):
            for r in range(n):
                f.write("%.6f %.6f %.6f\n" % ((r / 8) ** 1.4, min(1, g / 8 * .8 + b / 40), min(1, b // 3 * 3 / 8)))
def raw(f, fmt): return ["-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{W}x{H}", "-r", "25", "-i", f"{work}/{f}"]
Y, R = ("yuv420p", 1.5), ("rgb24", 3)
jobs = [(v, raw("a.yuv", "yuv420p") + ["-vf", v], Y) for v in (
    "bwdif=mode=0:parity=tff", "bwdif=mode=1:parity=bff", "drawbox=x=1:y=1:w=50:h=40:c=orange@0.8:t=1", "drawbox=x=3:y=3:w=40:h=30:c=red@0.5:t=fill",
    "convolution=0m='1 2 1 2 4 2 1 2 1':0rdiv=1/16:0mode=row", "tinterlace=pad", "vibrance=0.6,format=yuv420p")]
jobs += [(v, raw("a.rgb", "rgb24") + ["-vf", v], R) for v in ["vibrance=intensity=0.6"] + [f"lut3d={work}/t.cube:interp={i}" for i in ("nearest", "trilinear", "tetrahedral", "pyramid", "prism")]]
jobs += [("xfade " + t, raw("a.rgb", "rgb24") + raw("b.rgb", "rgb24") + ["-filter_complex", f"[0]format=gbrp[a];[1]format=gbrp[b];[a][b]xfade={t}:duration=0.2:offset=0.04"], R) for t in ("fade", "squeezeh", "squeezev", "dissolve", "zoomin")]
print("| filter | our output | ffmpeg | frames that differ (bytes, largest, rows of plane 0) |\n|---|---|---|---|")
for name, a, (fmt, bpp) in jobs:
    o = [subprocess.run([t, "-nostdin", "-v", "error", *a, "-pix_fmt", fmt, "-f", "rawvideo", "-"], capture_output=True) for t in (ours, ff)]
    x, y = o[0].stdout, o[1].stdout
    h = [hashlib.md5(v).hexdigest()[:10] if v else "none" for v in (x, y)]
    diff = []
    # tinterlace changes the height: rows are then only a hint
    s = int(W * H * bpp); line = W * (3 if fmt == "rgb24" else 1)
    for i in range(0, max(len(x), len(y)), s):
        p, q = x[i:i + s], y[i:i + s]
        if p != q:
            d = [(k, abs(u - v)) for k, (u, v) in enumerate(zip(p, q)) if u != v]
            rows = sorted({k // line for k, _ in d if k < line * H})
            diff.append(f"{i // s}: {len(d)}, {max([v for _, v in d] or [0])}, {rows[:6]}{'…' if len(rows) > 6 else ''}")
    print(f"| {name.replace(work + '/', '')} | {h[0]} | {h[1]} | {len(x)}/{len(y)} {'; '.join(diff) or 'none'} |")
    for r in o:
        if r.returncode: print("\n", r.stderr.decode()[:200])
