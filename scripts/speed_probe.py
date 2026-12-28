"""TEMPORARY: wall, processor time and peak memory of several builds against ffmpeg.
speed_probe.py OUT RUNS NAME=PATH... ; NAMES via $JOBS (regex) limits the jobs. Never fails."""
import os, re, subprocess, sys, time
sys.path.insert(0, "scripts")
import bench
out, runs = sys.argv[1], int(sys.argv[2])
tools = dict([("ffmpeg", "ffmpeg")] + [a.split("=", 1) for a in sys.argv[3:]])
d = os.path.abspath("probe-in"); os.makedirs(d, exist_ok=True)
p = lambda f: os.path.join(d, f)
if not os.path.exists(p("music51.opus")):
    try:
        bench.build_inputs(d)
    except Exception as e:
        print("inputs:", e)

def make(f, *a):
    if not os.path.exists(p(f)):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *a, p(f)])
make("av1.mkv", "-i", p("v720long.y4m"), "-c:v", "libsvtav1", "-preset", "10", "-crf", "35")
if not os.path.exists(p("hev2.aac")):
    subprocess.run(["curl", "-fsSL", "-o", p("ps.mp4"), "https://fate-suite.ffmpeg.org/aac/al_sbr_ps_06_new.mp4"])
    make("hev2.aac", "-stream_loop", "40", "-i", p("ps.mp4"), "-c", "copy", "-f", "adts")
for f in ("av1.mkv", "hev2.aac"):
    print(f, os.path.getsize(p(f)) if os.path.exists(p(f)) else "missing", "\n")

clips = bench.camera_clips(os.path.expanduser("~/.cache/fffmpeg-bench")) if os.environ.get("CI") else []
null = ["-f", "null", "-"]
raw = lambda *vf: ["-i", p("v1080.y4m"), "-vf", ",".join(vf)] + null
J = [("av1 dec", ["-i", p("av1.mkv")] + null), ("av1 dec t1", ["-threads", "1", "-i", p("av1.mkv")] + null), ("hev2 dec", ["-i", p("hev2.aac")] + null), ("hev2 dec t1", ["-threads", "1", "-i", p("hev2.aac")] + null),
     ("vstack", ["-i", p("v720long.y4m"), "-i", p("v720long.y4m"), "-filter_complex", "vstack"] + null), ("hstack plain", ["-i", p("v720long.y4m"), "-i", p("v720long.y4m"), "-filter_complex", "hstack"] + null),
     ("opus51", ["-i", p("music51.opus")] + null), ("opus51 wav", ["-i", p("music51.opus"), p("o.wav")]), ("opus51 t1", ["-threads", "1", "-i", p("music51.opus")] + null), ("opus", ["-i", p("music.opus")] + null),
     ("sws bicubic 720", raw("scale=1280:720")), ("sws lanczos 720", raw("scale=1280:720:flags=lanczos")),
     ("sws bicubic 480", raw("scale=854:480")), ("sws bilinear 720", raw("scale=1280:720:flags=bilinear")),
     ("sws rgb24 720", raw("scale=1280:720", "format=rgb24")), ("sws bgra 720", raw("scale=1280:720", "format=bgra")),
     ("sws upscale", ["-i", p("v720long.y4m"), "-vf", "scale=1920:1080"] + null),
     ("sws upscale raw", ["-i", p("v720.y4m"), "-vf", "scale=1920:1080", p("o.y4m")]),
     ("gblur", raw("gblur=sigma=3")), ("png", ["-i", p("v1080.y4m"), "-frames:v", "30", "-c:v", "png"] + null),
     ("hstack", ["-i", p("v720long.y4m"), "-i", p("v720long.y4m"), "-filter_complex", "[0:v][1:v]hstack[s];[s]crop=1280:720:640:0,hflip"] + null),
     ("gif", ["-i", p("v720long.y4m"), "-vf", "fps=10,scale=480:-2", p("o.gif")]),
     ("opusenc", ["-i", p("music.wav"), "-c:a", "libopus", "-b:a", "96k"] + null),
     ("flac dec", ["-i", p("music.flac")] + null), ("eq comp", ["-i", p("music.wav"), "-af", "equalizer=f=1000:t=q:w=1:g=3,acompressor"] + null)]
for label, c in clips[:1]:
    J.append(("png crowd", ["-i", c, "-an", "-frames:v", "40", "-c:v", "png"] + null))
    J.append(("gif crowd", ["-i", c, "-an", "-frames:v", "100", "-vf", "scale=480:-2", p("o.gif")]))
    J.append(("h264 crowd", ["-i", c, "-an"] + null))
    J.append(("transcode crowd", ["-i", c, "-an", "-c:v", "libx264", "-preset", "ultrafast"] + null))
want = re.compile(os.environ.get("JOBS") or ".")
env = dict(os.environ)
print("| job | tool | wall s | CPU s | MB | wall vs ffmpeg | CPU vs ffmpeg |\n|---|---|---|---|---|---|---|")
for name, args in J:
    if not want.search(name):
        continue
    R = {t: [] for t in tools}
    names = list(tools)
    for i in range(runs):
        for t in names[i % len(names):] + names[:i % len(names)]:
            pre = ["-hwaccel", "none"] if "h264" in name or "crowd" in name else []
            for a in args:
                if os.path.basename(a).startswith('o.') and os.path.exists(a):
                    os.remove(a)
            w = time.time()
            q = subprocess.Popen([tools[t], "-nostdin", "-v", "error", "-y", *pre, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _, st, ru = os.wait4(q.pid, 0); q.returncode = st
            if st == 0:
                R[t].append((time.time() - w, ru.ru_utime + ru.ru_stime, ru.ru_maxrss / 1024))
    b = {t: (min(x[0] for x in r), min(x[1] for x in r), sorted(x[2] for x in r)[len(r) // 2]) for t, r in R.items() if r}
    f = b.get("ffmpeg", (0, 0, 0))
    for t in tools:
        if t in b:
            print("| %s | %s | %.3f | %.3f | %.0f | %.2f× | %.2f |" % (name, t, *b[t], f[0] / b[t][0], b[t][1] / f[1] if f[1] else 0))
        else:
            print(f"| {name} | {t} | failed |")
    sys.stdout.flush()
perf = os.environ.get("PERF")
if perf:
    for name, args in J:
        if not want.search(name):
            continue
        for t in ("new", "ffmpeg"):
            one = ["-threads", "1"] if name.startswith("opus") and t == "new" else []
            f = os.path.join(out, "perf.data")
            subprocess.run([perf, "record", "-e", "cpu-clock", "-F", "4000", "-o", f, tools[t], "-nostdin", "-v", "error", "-y", *one, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            r = subprocess.run([perf, "report", "-i", f, "--stdio", "--sort", "dso,symbol"], capture_output=True, text=True).stdout
            with open(os.path.join(out, "profile-%s-%s.txt" % (name.replace(" ", "_"), t)), "w") as o:
                o.write("\n".join([l[:170] for l in r.split("\n") if l.strip() and l[0] != "#"][:45]))
            if os.path.exists(f):
                os.remove(f)
