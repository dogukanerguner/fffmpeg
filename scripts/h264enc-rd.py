#!/usr/bin/env python3
"""Rate-distortion and processor-time comparison of H.264 encoders.

Encodes a raw I420 clip with several encoder configurations at several quality
points, lets the system ffmpeg measure PSNR and SSIM against the source, and prints
the points, the user CPU time of every encode and the BD-rate (average bitrate
difference at equal quality) against the first configuration.

usage: h264enc-rd.py clip.yuv W H FPS FRAMES spec [spec ...]

spec:  name=kind:args:q1,q2,...     ("{q}" in args is replaced by each quality value)
  kind fff   the encoder's own harness (cargo build --release -p fffmpeg-h264enc
             --example h264enc); args are key=value options
  kind x264  the system ffmpeg with libx264; args are ffmpeg options
  kind cli   the fffmpeg binary; args are fffmpeg options (write "-c\\:v" for "-c:v")

environment:
  HARNESS  path of the harness     (default: target/release/examples/h264enc)
  FFFMPEG  path of the fffmpeg CLI (default: target/release/fffmpeg)
  JOBS     encodes that run at the same time (default 1; more than one disturbs the
           wall-clock time, not the CPU time much)

example:
  scripts/h264enc-rd.py clip.yuv 1280 720 30 100 \\
    "x264-veryfast=x264:-preset veryfast -threads 1 -crf {q}:21,25,29,33" \\
    "openh264=cli:-c\\:v libopenh264 -threads 1 -qp {q}:23,27,31,35" \\
    "fff-veryfast=fff:preset=veryfast threads=1 crf={q}:21,25,29,33"
"""
import concurrent.futures as cf
import math
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESS = os.environ.get('HARNESS', ROOT + '/target/release/examples/h264enc')
CLI = os.environ.get('FFFMPEG', ROOT + '/target/release/fffmpeg')
TMP = tempfile.mkdtemp(prefix='h264enc-rd-')


def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def measure(clip, w, h, fps, n, kind, args, q, tag):
    """One encode: (kbit/s, PSNR average, PSNR luma, SSIM in dB, user CPU seconds, wall seconds)."""
    out = f'{TMP}/{tag}.h264'
    a = args.replace('{q}', str(q))
    raw = f'-f rawvideo -pix_fmt yuv420p -s {w}x{h} -r {fps} -i {clip} -frames:v {n}'
    if kind == 'fff':
        cmd = f'{HARNESS} {clip} {w} {h} {fps} {out} frames={n} {a}'
    elif kind == 'x264':
        cmd = f'ffmpeg -nostdin -v error -y {raw} -c:v libx264 {a} -f h264 {out}'
    elif kind == 'cli':
        cmd = f'{CLI} -nostdin -v error -y {raw} {a} -f h264 {out}'
    else:
        sys.exit(f'unknown kind {kind}')
    r = run('/usr/bin/time -p ' + cmd)
    if r.returncode != 0 or not os.path.exists(out):
        sys.stderr.write(f'FAILED {kind} {a}: {r.stdout[-300:]} {r.stderr[-300:]}\n')
        return None
    tm = re.search(r'real\s+([\d.]+)\s+user\s+([\d.]+)', r.stderr)
    wall, cpu = (float(tm.group(1)), float(tm.group(2))) if tm else (float('nan'), float('nan'))
    num, _, den = fps.partition('/')
    kbps = os.path.getsize(out) * 8 / 1000 / (n / (float(num) / float(den or 1)))
    # Both inputs get the same rate: a raw stream has none of its own.
    r = run(f'ffmpeg -nostdin -nostats -r {fps} -i {out} {raw} '
            f'-lavfi "[0:v][1:v]psnr=shortest=1;[0:v][1:v]ssim=shortest=1" -f null -')
    os.remove(out)
    m = re.search(r'PSNR y:([\d.inf]+) u:[\d.inf]+ v:[\d.inf]+ average:([\d.inf]+)', r.stderr)
    s = re.search(r'SSIM .*All:[\d.]+ \(([\d.inf]+)\)', r.stderr)
    if not m or not s:
        sys.stderr.write(f'no metrics for {kind} {a}: {r.stderr[-300:]}\n')
        return None
    return (kbps, float(m.group(2)), float(m.group(1)), float(s.group(1)), cpu, wall)


def cubic(xs, ys):
    """Least-squares polynomial of degree min(3, points - 1) through (xs, ys)."""
    n = min(4, len(xs))
    a = [[sum(x ** (i + j) for x in xs) for j in range(n)] for i in range(n)]
    b = [sum(y * x ** i for x, y in zip(xs, ys)) for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i]))
        a[i], a[p], b[i], b[p] = a[p], a[i], b[p], b[i]
        for r in range(i + 1, n):
            f = a[r][i] / a[i][i]
            for c in range(i, n):
                a[r][c] -= f * a[i][c]
            b[r] -= f * b[i]
    c = [0.0] * n
    for i in reversed(range(n)):
        c[i] = (b[i] - sum(a[i][j] * c[j] for j in range(i + 1, n))) / a[i][i]
    return c


def bd_rate(ref, test, col):
    """Average bitrate difference in percent of `test` against `ref` at equal quality
    (column `col`), over the quality range both cover; NaN when they do not overlap."""
    r = sorted((p[col], math.log(p[0])) for p in ref)
    t = sorted((p[col], math.log(p[0])) for p in test)
    if len(r) < 2 or len(t) < 2:
        return float('nan')
    lo, hi = max(r[0][0], t[0][0]), min(r[-1][0], t[-1][0])
    if hi <= lo:
        return float('nan')

    def integral(pts):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        m = sum(xs) / len(xs)
        c = cubic([x - m for x in xs], ys)
        prim = lambda x: sum(ci * (x - m) ** (i + 1) / (i + 1) for i, ci in enumerate(c))
        return prim(hi) - prim(lo)

    return (math.exp((integral(t) - integral(r)) / (hi - lo)) - 1) * 100


def main():
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    clip, w, h, fps, n = sys.argv[1:6]
    n = int(n)
    specs = []
    for s in sys.argv[6:]:
        name, rest = s.split('=', 1)
        kind, rest = rest.split(':', 1)
        args, qs = rest.rsplit(':', 1)
        specs.append((name, kind, args, qs.split(',')))
    jobs = {}
    with cf.ThreadPoolExecutor(max_workers=int(os.environ.get('JOBS', '1'))) as ex:
        for si, (name, kind, args, qs) in enumerate(specs):
            for q in qs:
                jobs[(si, q)] = ex.submit(measure, clip, w, h, fps, n, kind, args, q, f'{si}_{q}')
    res = []
    for si, (name, kind, args, qs) in enumerate(specs):
        pts = [p for p in (jobs[(si, q)].result() for q in qs) if p]
        res.append(pts)
        print(f'{name:26s} ' + '  '.join(f'{p[0]:8.1f}k {p[1]:5.2f}dB y{p[2]:5.2f} s{p[3]:5.2f}' for p in pts)
              + '  | user s: ' + ' '.join(f'{p[4]:.2f}' for p in pts) + f' (sum {sum(p[4] for p in pts):.2f})'
              + f' | fps: ' + ' '.join(f'{n / p[5]:.0f}' for p in pts if p[5] > 0))
    print(f'BD-rate vs {specs[0][0]} (negative = fewer bits than the reference): psnr-avg / psnr-y / ssim')
    for (name, *_), pts in zip(specs[1:], res[1:]):
        print(f'  {name:26s} {bd_rate(res[0], pts, 1):+7.1f}%  {bd_rate(res[0], pts, 2):+7.1f}%  {bd_rate(res[0], pts, 3):+7.1f}%')
    os.rmdir(TMP)


if __name__ == '__main__':
    main()
