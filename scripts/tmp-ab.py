"""Temporary: base.bin and new.bin against libx264, alternating, one thread. tmp-ab.py FMTS PRESETS RUNS"""
import math, os, re, subprocess, sys, time
sys.path.insert(0, "scripts")
import bench
fmts, presets, runs = sys.argv[1].split(","), sys.argv[2].split(","), int(sys.argv[3])
def cpu(cmd):
    a = os.times(); r = subprocess.run(cmd, capture_output=True, text=True); b = os.times()
    if r.returncode: print("FAILED", " ".join(cmd), r.stderr[-300:])
    return b.children_user + b.children_system - a.children_user - a.children_system
for fmt in fmts:
    clips = []
    for label, y4m in bench.encoder_inputs(".", "clips", fmt):
        raw = y4m.replace(".y4m", "." + fmt)
        w, h = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", y4m], capture_output=True, text=True).stdout.strip().split(",")[:2]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", y4m, "-frames:v", "60", "-f", "rawvideo", raw], check=True)
        os.remove(y4m)
        clips.append((os.path.basename(raw).split(".")[0], raw, w, h))
    for p in presets:
        rows = []
        for name, raw, w, h in clips:
            ours = lambda b, o, *m: ["./" + b, raw, w, h, "50", o, "pix=" + fmt, "preset=" + p, "crf=25", "threads=1", *m]
            C = {"base": ours("base.bin", "b.h264"), "new": ours("new.bin", "n.h264"),
                 "x264": ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", fmt, "-s", w + "x" + h, "-r", "50", "-i", raw,
                          "-c:v", "libx264", "-preset", p, "-crf", "25", "-threads", "1", "-f", "h264", "x.h264"]}
            t = {k: [] for k in C}
            for i in range(runs):
                for k in (list(C) if i % 2 else list(C)[::-1]):
                    t[k].append(cpu(C[k]))
            same = open("b.h264", "rb").read() == open("n.h264", "rb").read()
            cpu(ours("new.bin", "v.h264", "verify=1"))
            m = {k: min(v) for k, v in t.items()}
            rows.append(m)
            print("%s %-9s %-8s base %.3f new %.3f x264 %.3f | new/base %.3f new/x264 %.3f %s" % (fmt, p, name, m["base"], m["new"], m["x264"], m["new"] / m["base"], m["new"] / m["x264"], "" if same else "OTHER STREAM"), flush=True)
            if name in ("crowd", "ducks"):
                subprocess.run(["perf", "record", "-e", "cpu-clock", "-F", "2999", "-o", "p.data", *C["new"]], capture_output=True)
                r = subprocess.run("perf report -i p.data --stdio --no-children --percent-limit 0.4 -F overhead,sample,symbol", shell=True, capture_output=True, text=True).stdout
                open("out/perf-%s-%s-%s.txt" % (fmt, p, name), "w").write(r)
                if p == "veryfast" or p == "medium":
                    top = [l.split("] ", 1)[1].strip() for l in r.splitlines() if "[.] " in l][:12]
                    for i, s in enumerate(top):
                        a = subprocess.run(["perf", "annotate", "-i", "p.data", "--stdio", "-s", s], capture_output=True, text=True).stdout
                        open("out/ann-%s-%s-%s-%02d.txt" % (fmt, p, name, i), "w").write("\n".join([s] + [l for l in a.splitlines() if re.match(r"\s+[0-9]+\.[0-9]+", l)]))
        geo = lambda a, b: math.exp(sum(math.log(r[a] / r[b]) for r in rows) / len(rows))
        print("== %s %s GEO new/base %.3f base/x264 %.3f new/x264 %.3f" % (fmt, p, geo("new", "base"), geo("base", "x264"), geo("new", "x264")), flush=True)
    for _, raw, _, _ in clips: os.remove(raw)
