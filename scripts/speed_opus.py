"""TEMPORARY: Opus 5.1 memory by build and allocator setting. speed_opus.py RUNS NAME=PATH..."""
import os, subprocess, sys, time
runs = int(sys.argv[1]); src = os.path.abspath("probe-in/music51.opus")
tools = [("ffmpeg", "ffmpeg")] + [a.split("=", 1) for a in sys.argv[2:]]
J = [(n, b, m) for n, b in tools for m in (["", "1", "2", "4"] if n in ("new", "oldopus", "chunk200") else [""])]
R = {j: [] for j in J}
for _ in range(runs):
    for j in J:
        env = dict(os.environ)
        if j[2]: env["MALLOC_ARENA_MAX"] = j[2]
        t = time.time(); p = subprocess.Popen([j[1], "-nostdin", "-v", "error", "-i", src, "-f", "null", "-"], env=env)
        _, st, u = os.wait4(p.pid, 0); R[j].append((time.time() - t, u.ru_utime + u.ru_stime, u.ru_maxrss / 1024, st))
print("### Opus 5.1 memory\n\n| build | arenas | wall | CPU | MB median | MB range | status |\n|---|---|---|---|---|---|---|")
for j, r in R.items():
    med = lambda i: sorted(x[i] for x in r)[len(r) // 2]
    print(f"| {j[0]} | {j[2] or 'default'} | {med(0):.3f} | {med(1):.3f} | {med(2):.0f} | {min(x[2] for x in r):.0f}-{max(x[2] for x in r):.0f} | {max(x[3] for x in r)} |")
