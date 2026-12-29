#!/usr/bin/env python3
"""rtsp-check.py SOURCE RECEIVED SECONDS [lossy]: is what was received a piece of the source?

Pictures are compared decoded, sound as packets. From the first one that is the same, all
have to be there in their order, with times without holes. Prints how far sound and picture
are apart, compared with the source; "sync=MS": how far they may be, give or take 60 ms.
"anysync": any distance will do. "hole":
one is allowed, or several among the first three steps (ffmpeg as the receiver puts packets
from before its time 0 there, whoever sends). "times": they are the receiver's own guess and are only
shown. "lossy": some may be missing."""
import subprocess, sys

src, got, secs, lossy = sys.argv[1], sys.argv[2], float(sys.argv[3]), "lossy" in sys.argv
# where the server itself moves the sound: what another client measured
should = next((float(a[5:]) for a in sys.argv if a.startswith("sync=")), 0)


def units(path, kind):
    copy = ["-c", "copy", "-copyinkf"] if kind == "a" else ["-fps_mode", "passthrough", "-enc_time_base", "1/90000"]
    cmd = ["ffmpeg", "-v", "quiet", "-i", path, "-map", f"0:{kind}:0", *copy, "-f", "framemd5", "-"]
    base, out = 1.0, []
    for l in subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines():
        if l.startswith("#tb 0: "):
            n, d = l[7:].split("/")
            base = int(n) / int(d)
        elif not l.startswith("#"):
            f = [x.strip() for x in l.split(",")]
            out.append((int(f[2]) * base, f[5]))
    return out


bad, say, delay = [], [], {}
for kind in "va":
    s, g = units(src, kind), units(got, kind)
    step = (s[-1][0] - s[0][0]) / (len(s) - 1)
    at = {}
    for i, (_, h) in enumerate(s):
        at.setdefault(h, i)
    first = next((i for i, (_, h) in enumerate(g) if h in at), None)
    if first is None:
        bad.append(f"{kind}: nothing of {len(g)} is known")
        continue
    run, start = g[first:], at[g[first][1]]
    if kind == "v":
        run = run[:-4]  # (-t cuts in decoding order: with B pictures some of the last are missing)
    same = sum(1 for i, (_, h) in enumerate(run) if start + i < len(s) and s[start + i][1] == h)
    known = sum(1 for _, h in run if h in at)
    where = [f"{i + 1}: {(b[0] - a[0]) * 1000:.0f} ms" for i, (a, b) in enumerate(zip(run, run[1:])) if not 0.4 * step < b[0] - a[0] < 1.6 * step]
    holes = len(where)
    fine = holes == 0 or "times" in sys.argv or "hole" in sys.argv and (holes == 1 or all(int(w.split(":")[0]) <= 3 for w in where))
    # (at the end: ffmpeg starts without the clock of the sender and jumps later)
    delay[kind] = next((t - s[at[h]][0] for t, h in reversed(run) if h in at), 0)
    say.append(f"{kind} {len(g)} ({known if lossy else same} right, from {start}, {holes} holes{' at ' * (holes > 0)}{', '.join(where[:5])})")
    if len(g) < (secs - 1.5) / step * (0.5 if lossy else 1):
        bad.append(f"{kind}: too few")
    if not lossy and (same != len(run) or not fine or first > (70 if kind == "v" else 2)):
        # which ones they are in the source; "x": unknown
        runs = []
        for h in (h for _, h in g):
            i = at.get(h)
            if runs and (runs[-1][1] is None) == (i is None) and (i is None or i == runs[-1][1] + 1):
                runs[-1][1:] = [i, runs[-1][2] + 1]
            else:
                runs.append([i, i, 1])
        bad.append(f"{kind}: not the same: " + " ".join(f"{n}x" if a is None else f"{a}-{b}" for a, b, n in runs[:12]))
if len(delay) == 2:
    off = (delay["a"] - delay["v"]) * 1000
    say.append(f"sound {off:+.0f} ms")
    if abs(off - should) > 60 and "anysync" not in sys.argv:
        bad.append("not in sync")
print(", ".join(say), "; ".join(bad))
sys.exit(1 if bad else 0)
