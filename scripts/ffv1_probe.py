#!/usr/bin/env python3
"""TEMPORARY: FFV1 speed, main vs branch vs ffmpeg in one job. ffv1_probe.py OUT MAIN BRANCH"""
import os, resource, subprocess, sys, shutil
out, MAIN, BR = sys.argv[1:4]
runs = int(os.environ.get("RUNS", "5"))
os.makedirs(out, exist_ok=True)
rep = open(os.path.join(out, "report.md"), "w")
def say(s):
    print(s, flush=True); rep.write(s + "\n"); rep.flush()
def sh(c): return subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
say("```\n" + sh("uname -srm; lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|L1d|L2|L3'; ffmpeg -version | head -1") + "```")
d = os.environ.get("TMPDIR", "/tmp") + "/ffv1p"; os.makedirs(d, exist_ok=True)
p = lambda f: os.path.join(d, f)
mk = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)
mk("-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=10", "-pix_fmt", "yuv420p", p("t.y4m"))
mk("-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=4,gblur=sigma=1.5,noise=alls=7:allf=t", "-pix_fmt", "yuv420p", p("n.y4m"))
for c, n in (("t", "t"), ("n", "n")):
    for k, o in (("g", ["-coder", "0"]), ("r", ["-coder", "range_def"])):
        mk("-i", p(c + ".y4m"), "-c:v", "ffv1", *o, p(f"{n}{k}.mkv"))
def run(cmd):
    import time
    a = resource.getrusage(resource.RUSAGE_CHILDREN); t = time.perf_counter()
    subprocess.run(cmd, check=True)
    w = time.perf_counter() - t; b = resource.getrusage(resource.RUSAGE_CHILDREN)
    return w, b.ru_utime - a.ru_utime, b.ru_stime - a.ru_stime
jobs = []
for c in "tn":
    name = {"t": "testsrc2", "n": "noisy"}[c]
    for t in ("", "1"):
        th = ["-threads", t] if t else []
        for o in (["-coder", "range_def"], ["-coder", "1", "-context", "1"], ["-coder", "0"]):
            jobs.append((f"enc {name} {' '.join(o)} t={t or 'auto'}", [], ["-i", p(c + ".y4m"), "-c:v", "ffv1", *o, *th, p("o.mkv")]))
            if not t: jobs.append((f"enc-null {name} {' '.join(o)} t=auto", [], ["-i", p(c + ".y4m"), "-c:v", "ffv1", *o, "-f", "null", "-"]))
        for k in "rg":
            jobs.append((f"dec {name} {'range' if k == 'r' else 'rice'} t={t or 'auto'}", th, ["-i", p(c + k + ".mkv"), "-f", "null", "-"]))
only = os.environ.get("ONLY", "")
say("| job | ffmpeg wall/user/sys | main | branch | main× | branch× | branch CPU/ffmpeg CPU |\n|---|---|---|---|---|---|---|")
for name, pre, args in jobs:
    if only and only not in name: continue
    n = runs if "auto" in name else max(2, runs // 2)
    best = {}
    for _ in range(n):
        for tool, exe in (("f", "ffmpeg"), ("m", MAIN), ("b", BR)):
            r = run([exe, "-v", "error", "-nostats", "-y", *pre, *args])
            o = best.get(tool)
            best[tool] = r if o is None else (min(o[0], r[0]), *(r[1:] if sum(r[1:]) < sum(o[1:]) else o[1:]))
    f, m, b = best["f"], best["m"], best["b"]
    s = lambda r: "%.3f/%.2f/%.2f" % r
    say(f"| {name} | {s(f)} | {s(m)} | {s(b)} | {f[0]/m[0]:.2f} | {f[0]/b[0]:.2f} | {sum(b[1:])/sum(f[1:]):.2f} |")
md5 = lambda exe, f: sh(f"{exe} -v error -i {f} -f md5 -").strip()
for c in "tn":
    subprocess.run([BR, "-v", "error", "-y", "-i", p(c + ".y4m"), "-c:v", "ffv1", "-coder", "range_def", p("o.mkv")], check=True)
    say(f"\nmd5 {c}: {len({md5('ffmpeg', p('o.mkv')), md5('ffmpeg', p(c + '.y4m')), md5(BR, p(c + 'r.mkv')), md5(BR, p(c + 'g.mkv'))}) == 1}")
for c in "tn":
    for o in ("-coder range_def", "-coder 1 -context 1", "-coder 0", "-coder 0 -context 1", "-coder 1 -g 1 -slices 24", "-level 1 -coder 1", "-coder 1 -pix_fmt yuv422p10le", "-coder 1 -pix_fmt bgra", "-coder 1 -pix_fmt gray16le"):
        m = {sh(f"{e} -v error -i {p(c + '.y4m')} -frames:v 40 -c:v ffv1 {o} -f framemd5 - | grep -v software | md5sum") for e in (MAIN, BR, "FFFMPEG_SIMD=scalar " + BR, BR.replace("fffmpeg", "fffmpeg", 1) + " -threads 1")}
        say(f"\nsame packets as main, {c} {o}: {len(m) == 1} {len(m)}")
perf = sh("ls /usr/lib/linux-tools*/*/perf /usr/lib/linux-tools/*/perf 2>/dev/null | tail -1").strip() or shutil.which("perf")
if perf:
    sh("sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0")
    for tag, a in (("enc-t", f"-i {p('t.y4m')} -c:v ffv1 -coder range_def {p('o.mkv')}"), ("dec-n", f"-i {p('nr.mkv')} -f null -"), ("enc-n1", f"-threads 1 -i {p('n.y4m')} -c:v ffv1 -coder range_def -threads 1 {p('o.mkv')}")):
        for tool, exe in (("ffmpeg", "ffmpeg"), ("branch", BR)):
            say(f"\n#### {tag} {tool}\n```\n" + sh(f"{perf} stat -e cycles,instructions,branch-misses,page-faults,context-switches {exe} -v error -y {a} 2>&1 | grep -E 'cyc|instr|branch|fault|switch'"))
            sh(f"{perf} record -F 999 -o {p('perf.data')} {exe} -v error -y {a}")
            say(sh(f"{perf} report -i {p('perf.data')} --stdio --percent-limit 1 2>/dev/null | grep -v '^#' | grep . | cut -c1-140 | head -24") + "```")
else: say("no perf")
