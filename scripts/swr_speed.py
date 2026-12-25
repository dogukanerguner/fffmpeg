#!/usr/bin/env python3
"""Temporary: wall and CPU time of audio conversion shapes, ffmpeg against fffmpeg builds.

usage: swr_speed.py FFFMPEG [FFFMPEG...]   (ffmpeg is taken from PATH)
"""
import os, resource, subprocess, sys, tempfile, time

RUNS = int(os.environ.get("RUNS", "5"))
d = tempfile.mkdtemp()
p = lambda f: os.path.join(d, f)


def mk(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)


mk("-f", "lavfi", "-i", "sine=f=220:d=300", "-f", "lavfi", "-i", "sine=f=3520:d=300", "-f", "lavfi", "-i",
   "anoisesrc=d=300:c=pink:a=0.25:seed=7", "-filter_complex",
   "[0][2]amix=inputs=2:normalize=0[l];[1][2]amix=inputs=2:normalize=0[r];[l][r]amerge,volume=0.6", "-c:a", "pcm_s16le",
   p("music.wav"))
pan = "pan=5.1|FL=FL|FR=FR|FC=0.5*FL+0.5*FR|LFE=0.1*FL|BL=0.7*FR|BR=0.7*FL"
pan8 = "pan=7.1|FL=FL|FR=FR|FC=0.5*FL+0.5*FR|LFE=0.1*FL|BL=0.7*FR|BR=0.7*FL|SL=0.6*FL|SR=0.6*FR"
mk("-i", p("music.wav"), "-af", pan, "-c:a", "ac3", "-b:a", "448k", p("music51.ac3"))
mk("-i", p("music.wav"), "-ar", "48000", "-af", pan, "-c:a", "pcm_f32le", p("f6.wav"))
mk("-i", p("music.wav"), "-ar", "48000", "-af", pan, "-c:a", "pcm_s16le", p("s6.wav"))
mk("-i", p("music.wav"), "-ar", "48000", "-af", pan, "-c:a", "pcm_f64le", p("d6.wav"))
mk("-i", p("music.wav"), "-ar", "48000", "-af", pan8, "-c:a", "pcm_f32le", p("f8.wav"))
mk("-i", p("music.wav"), "-c:a", "pcm_f32le", p("f2.wav"))
mk("-i", p("music.wav"), "-ac", "1", "-c:a", "pcm_s16le", p("s1.wav"))
mk("-i", p("music.wav"), "-c:a", "pcm_u8", p("u2.wav"))

JOBS = [
    ("AC-3 5.1 decode", ["-i", p("music51.ac3")]),
    ("AC-3 5.1 -ac 2 -ar 16000", ["-i", p("music51.ac3"), "-ac", "2", "-ar", "16000"]),
    ("AC-3 5.1 -ac 2", ["-i", p("music51.ac3"), "-ac", "2"]),
    ("AC-3 5.1 -ar 44100", ["-i", p("music51.ac3"), "-ar", "44100"]),
    ("flt 5.1 -ar 16000", ["-i", p("f6.wav"), "-ar", "16000"]),
    ("flt 5.1 -ac 2", ["-i", p("f6.wav"), "-ac", "2"]),
    ("flt 5.1 -ac 2 -ar 16000", ["-i", p("f6.wav"), "-ac", "2", "-ar", "16000"]),
    ("flt 5.1 -ar 96000 flt out", ["-i", p("f6.wav"), "-ar", "96000", "-c:a", "pcm_f32le"]),
    ("s16 5.1 -ar 44100", ["-i", p("s6.wav"), "-ar", "44100"]),
    ("s16 5.1 -ac 2 -ar 16000", ["-i", p("s6.wav"), "-ac", "2", "-ar", "16000"]),
    ("s16 5.1 -ac 2 (integer mix)", ["-i", p("s6.wav"), "-ac", "2"]),
    ("dbl 5.1 -ar 16000 dbl out", ["-i", p("d6.wav"), "-ar", "16000", "-c:a", "pcm_f64le"]),
    ("dbl 5.1 -ac 2 -ar 44100", ["-i", p("d6.wav"), "-ac", "2", "-ar", "44100"]),
    ("flt 7.1 -ar 16000", ["-i", p("f8.wav"), "-ar", "16000"]),
    ("flt 7.1 -ac 2 -ar 44100", ["-i", p("f8.wav"), "-ac", "2", "-ar", "44100"]),
    ("s16 stereo 44.1k -ar 48000", ["-i", p("music.wav"), "-ar", "48000"]),
    ("s16 stereo 44.1k -ac 1 -ar 16000", ["-i", p("music.wav"), "-ac", "1", "-ar", "16000"]),
    ("flt stereo 44.1k -ar 96000 flt out", ["-i", p("f2.wav"), "-ar", "96000", "-c:a", "pcm_f32le"]),
    ("flt stereo 44.1k -ar 8000", ["-i", p("f2.wav"), "-ar", "8000"]),
    ("s16 stereo 44.1k -ar 44099 (blending)", ["-i", p("music.wav"), "-ar", "44099"]),
    ("s16 mono 44.1k -ar 16000", ["-i", p("s1.wav"), "-ar", "16000"]),
    ("s16 mono 44.1k -ac 2 -ar 48000", ["-i", p("s1.wav"), "-ac", "2", "-ar", "48000"]),
    ("u8 stereo -ar 22050 u8 out (integer resampler)", ["-i", p("u2.wav"), "-ar", "22050", "-c:a", "pcm_u8"]),
    ("flt stereo to s16 (conversion only)", ["-i", p("f2.wav")]),
]


def run(binary, args):
    # in memory where possible: the disk of a CI runner stalls writes at random
    out = os.path.join("/dev/shm" if os.path.isdir("/dev/shm") else d, "swr_speed_out.wav")
    best = (1e9, 1e9)
    for _ in range(RUNS):
        if os.path.exists(out):
            os.remove(out)
        u0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t = time.perf_counter()
        r = subprocess.run([binary, "-v", "error", "-y", *args, out])
        w = time.perf_counter() - t
        u1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        if r.returncode != 0:
            return None
        c = u1.ru_utime - u0.ru_utime + u1.ru_stime - u0.ru_stime
        best = min(best, (w, c))
    return best


bins = [("ffmpeg", "ffmpeg")] + [(os.path.basename(b), b) for b in sys.argv[1:]]
print("%-48s" % "job" + "".join("%22s" % n for n, _ in bins) + "   ffmpeg / last")
print("%-48s" % "" + "".join("%22s" % "wall s / cpu s" for _ in bins))
for name, args in JOBS:
    res = [run(b, args) for _, b in bins]
    cells = "".join("%22s" % ("failed" if r is None else "%.3f / %.3f" % r) for r in res)
    ratio = "%.2fx" % (res[0][0] / res[-1][0]) if res[0] and res[-1] else "-"
    print("%-48s%s   %s" % (name, cells, ratio), flush=True)
