#!/usr/bin/env python3
"""Tries to break the H.265 encoder (libfffh265) with random cases from a seed.

    scripts/hevcenc-fuzz.py BINARY [--seed 1] [--from 0] [--cases 200] [-j 3] [--clips DIR ...]
                            [--tmp DIR] [--no-shrink] [--no-quality] [--log FILE]
    scripts/hevcenc-fuzz.py BINARY --seed 1 --only 17 --keep     one case again, its files stay

Needs ffmpeg and ffprobe with libx265 in PATH, and hevc_check (`cargo build --release -p fffmpeg-hevc --example
hevc_check`, or its path with --checker); nothing else but Python. Each case is a picture content, a
format and a set of encoder options, coded with picture hashes (`hash=1`). Checked are:

* the encoder ends without a panic, a hang or a message, or refuses what libx265 refuses as well;
* the stream is the same twice with many threads and once with one;
* ffmpeg (`-err_detect crccheck`) and our decoder say nothing, give the same pictures, and as many as went in;
* the hashes in the stream are those of our decoder's pictures (by the example hevc_check);
* times of display are the source's, times of decoding rise;
* `lossless` is;
* with a buffer (`-maxrate`, `-bufsize`) it does not run dry where libx265's does not;
* quality: cases below 50 dB where PSNR is more than 2 dB below libx265's with the same options, the difference
  in size counted as 4.5 dB for twice the bits, are listed. They are no faults as such.

ffmpeg 8.1.2's software decoder is wrong for some streams with tree blocks of 16 samples and for 12 bits at a
quantiser near 51 (also for libx265's own). There the hashes decide and, where it can, VideoToolbox; the last
line tells how many cases that were.
"""
import argparse, collections, concurrent.futures, glob, hashlib, math, os, random, re, shutil, subprocess, sys, tempfile


def reading(path):
    """The input option. (A tiny transport stream is not recognised.)"""
    return ["-f", "mpegts", "-i", path] if path.endswith(".ts") else ["-i", path]


def run(cmd, timeout=150, cwd=None):
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout, r.stderr.decode(errors="replace")
    except subprocess.TimeoutExpired:
        return "hang", b"", "no end after %d s" % timeout


# ---------------------------------------------------------------------------------- what is coded

def content(g, w, h, rate, clips):
    """A filter graph that makes pictures of this size, before the conversion to the format."""
    s, r = "%dx%d" % (w, h), "r=%s" % rate
    big = "%dx%d" % (max(w, 64), max(h, 64))  # (sources that cannot be tiny are cropped)
    cut = ",format=yuv444p,crop=%d:%d:0:0:exact=1" % (w, h)
    seed = g.randrange(1, 10000)
    kinds = {
        "test": "testsrc2=s=%s:%s%s" % (big, r, cut),
        "bars": "smptehdbars=s=%s:%s%s" % (big, r, cut),
        "rgb": "rgbtestsrc=s=%s:%s%s" % (big, r, cut),
        "zones": "zoneplate=s=%s:%s:kx2=%d:ky2=%d:kt=%d%s" % (big, r, g.randrange(1, 900), g.randrange(1, 900), g.randrange(20), cut),
        "gradient": "gradients=s=%s:%s:speed=%.3f:seed=%d:type=%s:nb_colors=%d%s"
        % (big, r, g.choice([.00001, .01, .2]), seed, g.choice(["linear", "radial", "circular", "spiral"]), g.randrange(2, 6), cut),
        "fractal": "mandelbrot=s=%s:%s:start_scale=%.3f:end_pts=%d%s" % (big, r, g.choice([3, .5, .02]), g.choice([20, 400]), cut),
        "life": "life=s=%s:%s:ratio=%.2f:seed=%d:mold=%d%s" % (big, r, g.choice([.1, .4]), seed, g.choice([0, 20]), cut),
        "automaton": "cellauto=s=%s:%s:rule=%d:seed=%d:scroll=1%s" % (big, r, g.choice([18, 30, 110]), seed, cut),
        "static noise": "color=gray:s=%s:%s,noise=alls=%d:all_seed=%d" % (s, r, g.choice([10, 60, 100]), seed),
        "moving noise": "color=gray:s=%s:%s,noise=alls=%d:allf=t+u:all_seed=%d" % (s, r, g.choice([4, 20, 100]), seed),
        "flat": "color=%s:s=%s:%s" % (g.choice(["black", "white", "red", "0x0000ff", "gray", "0x10ff20"]), s, r),
        "extremes": "nullsrc=s=%s:%s,format=yuv444p,geq=lum='255*mod(floor(X/%d)+floor(Y/%d)+N*%d,2)':cb='255*mod(floor(X/%d)+N,2)':cr='255*mod(floor(Y/%d),2)'"
        % (s, r, *(g.choice([1, 2, 3, 4, 8, 16]) for _ in range(2)), g.randrange(2), *(g.choice([1, 2, 5, 8]) for _ in range(2))),
        "random samples": "nullsrc=s=%s:%s,format=yuv444p,geq=lum='random(0)*255':cb='random(1)*255':cr='random(2)*255'" % (s, r),
        "sparse": "color=gray:s=%s:%s,format=yuv444p,geq=lum='if(eq(mod(X*7+Y*13+N*3,%d),0),235,100)':cb=128:cr='128+40*eq(mod(X+Y,%d),0)'"
        % (s, r, g.choice([61, 211, 997]), g.choice([17, 50])),
    }
    names = list(kinds)
    if clips:
        names += ["clip"] * 6
    name = g.choice(names)
    if name in ("random samples", "extremes", "sparse") and w * h > 400000:
        name = "test"  # (slow to make)
    if name != "clip":
        return name, kinds[name]
    clip, cw, ch = g.choice(clips)
    start = g.choice([0, 0, .4, 1])
    if w <= cw and h <= ch and g.random() < .7:
        fit = "format=yuv444p,crop=%d:%d:%d:%d:exact=1" % (w, h, g.randrange(0, cw - w + 1), g.randrange(0, ch - h + 1))
    else:
        fit = "scale=%d:%d" % (w, h)
    return "clip " + os.path.basename(clip), "movie='%s':sp=%s,%s,setpts=N/(%s)/TB,fps=%s" % (clip, start, fit, rate, rate)


def change(g, w, h, n):
    """Something that happens in time, or nothing."""
    at = g.randrange(1, max(2, n))
    k = {
        "": "",
        "fade in": "fade=in:0:%d" % max(1, n // 2),
        "fade out": "fade=out:%d:%d" % (at, max(1, n // 3)),
        "fade to white": "fade=out:%d:%d:color=white" % (at // 2, max(1, n // 2)),
        "flash": "negate=enable='eq(mod(n,%d),%d)'" % (g.randrange(3, 13), g.randrange(3)),
        "brightness": "lutyuv=y='clip(val*(0.5+0.1*mod(%d,7)),0,maxval)'" % g.randrange(7),
        "flicker": "eq=brightness='0.25*sin(n*%.2f)':eval=frame" % g.choice([.3, 1.1, 3]),
        "colours change": "hue=h='n*%d':s='1+sin(n/3)'" % g.choice([5, 40, 90]),
        "scroll": "scroll=h=%.4f:v=%.4f" % (g.choice([0, .002, .03, .3]), g.choice([0, .004, .05, .25])),
        "pan": "scroll=h=%.4f" % g.choice([.1, .4, -.2]),
        "turn": "rotate=n*%.3f" % g.choice([.01, .2]),
        "cuts": "scroll=hpos=0.37:vpos=0.41:enable='lt(mod(n,%d),%d)',hue=h=150:enable='gte(mod(n,%d),%d)'" % ((10, 5) * 2),
        "stills": "loop=loop=%d:size=1:start=%d" % (g.randrange(2, 30), at),
        "grain": "noise=alls=%d:allf=t" % g.choice([3, 12, 40]),
    }
    name = g.choice(list(k))
    return name, k[name]


SMALL = [1, 2, 4, 6, 7, 8, 9, 14, 15, 16, 17, 18, 24, 30, 31, 32, 33, 34, 40, 48, 62, 63, 64, 65, 66, 72, 80, 96, 98, 127, 128, 130]


def size(g, sub):
    k = g.random()
    if k < .2:
        w, h = g.choice(SMALL), g.choice(SMALL)
    elif k < .3:
        w, h = g.choice([(g.choice(SMALL), g.randrange(200, 900)), (g.randrange(200, 1500), g.choice(SMALL))])
    elif k < .55:
        w, h = g.randrange(8, 60) * 8, g.randrange(8, 40) * 8
    elif k < .85:
        w, h = g.randrange(100, 500), g.randrange(60, 300)
    elif k < .95:
        w, h = g.choice([(640, 360), (768, 432), (854, 480), (480, 854)])
    else:
        w, h = g.choice([(1280, 720), (1920, 1080), (1080, 1920)])
    sw, sh = sub
    return (w + sw - 1) // sw * sw, (h + sh - 1) // sh * sh


FORMATS = {"gray": (1, 1), "yuv420p": (2, 2), "yuv422p": (2, 1), "yuv444p": (1, 1)}


def make(seed, number, clips):
    g = random.Random("%s/%d" % (seed, number))
    chroma = g.choices(list(FORMATS), [1, 6, 1.5, 2])[0]
    depth = g.choices([8, 10, 12], [6, 3, 1.5])[0]
    c = {"number": number, "format": chroma + ("" if depth == 8 else "%dle" % depth), "depth": depth, "sub": FORMATS[chroma]}
    w, h = size(g, c["sub"])
    large = w * h > 500000
    n = g.choice([1, 2, 3, 4, 5, 8, 9, 12, 17, 20, 25, 30, 33, 40, 50, 64, 90])
    if large:
        n = min(n, 30)
    preset = g.choice(["ultrafast", "superfast", "veryfast", "faster", "fast", "medium"] + ([] if large else ["slow", "slower", "veryslow", "placebo"]))
    # (a case should not take longer than a few seconds)
    samples = {"ultrafast": 30e6, "superfast": 30e6, "veryfast": 20e6, "faster": 15e6, "fast": 10e6, "medium": 10e6, "slow": 3e6}.get(preset, 1.2e6)
    n = max(1, min(n, int(samples / (w * h * 1.5))))
    rate = g.choice(["25", "30000/1001", "50", "12", "24000/1001", "60", "1"])
    what, graph = content(g, w, h, rate, clips)
    event, more = change(g, w, h, n)
    if (event in ("scroll", "pan", "cuts", "turn") and min(w, h) < 16) or (event == "stills" and n < 3):
        event, more = "", ""
    graph = ",".join(x for x in [graph, more, "scale=%d:%d" % (w, h), "setsar=1", "format=" + c["format"]] if x)
    c.update(w=w, h=h, n=n, rate=rate, what=what, event=event, graph=graph)
    o, x = collections.OrderedDict(), collections.OrderedDict()
    o["-preset"] = preset
    if g.random() < .3:
        o["-tune"] = g.choice(["psnr", "ssim", "grain", "zerolatency", "fastdecode", "animation"])
    mode = g.choices(["crf", "qp", "rate", "vbv", "crf+vbv", "cbr", "2pass", "2pass+vbv", "lossless"], [8, 3, 2, 2, 2, 1, 2, 1, 1])[0]
    num, den = (rate + "/1").split("/")[:2]
    fps = int(num) / int(den)
    # bits for a picture, from much too few to plenty
    kbit = max(8, int(w * h * fps * g.choice([.01, .03, .1, .3, 1]) / 1000))
    if mode.startswith("crf"):
        o["-crf"] = str(g.choice([0, 4, 10, 16, 18, 20, 23, 26, 28, 30, 35, 42, 51]))
    elif mode == "qp":
        o["-qp"] = str(g.choice([1, 4, 10, 17, 22, 27, 32, 37, 44, 51]))
    elif mode == "lossless":
        x["lossless"] = "1"
    else:
        o["-b:v"] = "%dk" % kbit
    if "vbv" in mode or mode == "cbr":
        o["-maxrate"] = "%dk" % (kbit if mode == "cbr" else int(kbit * g.choice([1, 1.5, 3])))
        o["-bufsize"] = "%dk" % max(8, int(kbit * g.choice([.2, .5, 1, 2, 4])))
    c["mode"] = mode
    some = lambda p: g.random() < p
    if some(.35):
        x["ctu"] = g.choice(["16", "32", "64"])
    if some(.15):
        x["min-cu-size"] = g.choice(["8", "16"] + (["32"] if x.get("ctu") in ("32", "64") else []))
    if some(.15):
        x["max-tu-size"] = g.choice(["32", "16", "8", "4"])
    if some(.3):
        x["ref"] = str(g.choice([1, 2, 3, 4, 5, 8, 16]))
    if some(.4):
        x["bframes"] = str(g.choice([0, 1, 2, 3, 4, 5, 7, 8, 11, 16]))
    if some(.4):
        x["keyint"] = str(g.choice([1, 2, 3, 5, 8, 12, 15, 24, 30, 48]))
        if some(.4):
            x["min-keyint"] = str(g.randrange(1, int(x["keyint"]) + 1))
    for key, p in [("open-gop", .3), ("rect", .25), ("amp", .2), ("weightp", .3), ("weightb", .3), ("sao", .2), ("cutree", .2), ("tskip", .2), ("signhide", .15),
                   ("temporal-mvp", .15), ("strong-intra-smoothing", .15), ("b-pyramid", .15), ("mcstf", .15), ("wpp", .1), ("aud", .1), ("repeat-headers", .1), ("limit-modes", .05)]:
        if some(p):
            x[key] = str(g.randrange(2))
    if x.get("amp") == "1":
        x["rect"] = "1"
    for key, p, of in [("aq-mode", .3, "01234"), ("rdoq-level", .1, "012"), ("tu-intra-depth", .2, "1234"), ("tu-inter-depth", .2, "1234"), ("max-merge", .2, "12345"),
                       ("slices", .1, "124"), ("rd", .1, "2356"), ("subme", .1, "01357"), ("scenecut", .15, ["0", "40", "100"]), ("merange", .1, ["16", "57", "256"]),
                       ("aq-strength", .2, ["0", "0.5", "1.5", "3"]), ("psy-rd", .2, ["0", "1", "5"]), ("psy-rdoq", .2, ["0", "1", "10", "50"]), ("qcomp", .1, ["0.5", "0.8", "1"]),
                       ("ipratio", .1, ["1", "1.1", "2"]), ("pbratio", .1, ["1", "1.5", "2"]), ("cbqpoffs", .1, ["-12", "-6", "3", "12"]), ("crqpoffs", .1, ["-12", "5", "12"]),
                       ("deblock", .2, ["0,0", "-3,-3", "6,6", "-6,6", "false"]), ("qg-size", .15, ["64", "32", "16", "8"]), ("rc-lookahead", .2, ["1", "5", "10", "17", "40", "100"])]:
        if some(p):
            x[key] = g.choice(of)
    if "qg-size" in x:
        x["qg-size"] = str(min(int(x["qg-size"]), int(x.get("ctu", 32))))
    if "rc-lookahead" in x and int(x["rc-lookahead"]) <= int(x.get("bframes", 4)):
        del x["rc-lookahead"]
    if "-maxrate" in o and some(.3):
        x["hrd"] = "1"
    if some(.05):
        x["qpmin"] = g.choice(["10", "20"])
    if some(.05):
        x["qpmax"] = g.choice(["30", "40"])
    c["options"], c["x265"] = o, x
    c["threads"] = g.choice([3, 10, 18])
    c["ext"] = g.choice(["mp4", "mp4", "mkv", "ts", "hevc"])
    if c["ext"] in ("ts", "hevc"):
        x.pop("repeat-headers", None)  # (without them nobody can read such a file)
    return c


# ---------------------------------------------------------------------------------- what is checked

def describe(c):
    o = " ".join("%s %s" % kv for kv in c["options"].items())
    return "%dx%d %s, %d pictures at %s (%s%s) | %s -x265-params %s | %d threads, .%s" % (
        c["w"], c["h"], c["format"], c["n"], c["rate"], c["what"], ", " + c["event"] if c["event"] else "", o,
        ":".join("%s=%s" % kv for kv in c["x265"].items()) or "-", c["threads"], c["ext"])


def frame_size(c):
    sw, sh = c["sub"]
    chroma = 0 if c["format"].startswith("gray") else 2 * (c["w"] // sw) * (c["h"] // sh)
    return (c["w"] * c["h"] + chroma) * (1 if c["depth"] == 8 else 2)


def times(path):
    _, out, _ = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,dts_time,size", "-of", "csv=p=0", *reading(path)])
    rows = [l.split(",") for l in out.decode().split()]
    num = lambda v: None if v == "N/A" else float(v)
    return [(num(r[0]), num(r[1]), int(r[2])) for r in rows if len(r) > 2]


def psnr(d, c, path):
    f = "[0:v]setpts=N[a];[1:v]setpts=N[b];[a][b]psnr"
    raw = ["-f", "rawvideo", "-pix_fmt", c["format"], "-s", "%dx%d" % (c["w"], c["h"])]
    _, _, err = run(["ffmpeg", "-hide_banner", *raw, "-i", path, *raw, "-i", d + "/source.raw", "-lavfi", f, "-f", "null", "-"])
    m = re.search(r"PSNR.*average:(\S+)", err)
    return None if not m else 120.0 if m[1] == "inf" else float(m[1])


def command(binary, codec, c, out, threads, extra):
    rate = ["-r", c["rate"]]
    raw = ["-f", "rawvideo", "-pix_fmt", c["format"], "-s", "%dx%d" % (c["w"], c["h"]), *rate, "-i", "source.raw"]
    x = ":".join("%s=%s" % kv for kv in list(c["x265"].items()) + extra)
    options = [v for kv in c["options"].items() for v in kv]
    return [binary, "-hide_banner", "-v", "warning", "-nostats", "-y", *raw, "-c:v", codec, *options, *(["-x265-params", x] if x else []),
            *(["-threads", str(threads)] if threads else []), out]


def encode(binary, codec, c, d, out, threads, extra):
    cmd = command(binary, codec, c, out, threads, extra)
    if c["mode"].startswith("2pass"):
        log = ["-passlogfile", out + ".log"]
        code, _, err = run(cmd[:-1] + ["-pass", "1", *log, "-f", "null", "-"], cwd=d)
        if code:
            return code, err
        cmd = cmd[:-1] + ["-pass", "2", *log, out]
    code, _, err = run(cmd, cwd=d)
    return code, err


# What the encoder says about options that change nothing, and what the command line says.
QUIET = re.compile(r"has no effect with this encoder|Invalid value for|^x265 \[|^\s*$")


def dry(c, t):
    """How many seconds a picture comes too late through a line of `maxrate`, at most."""
    num = lambda k: float(c["options"][k][:-1]) * 1000
    num_, den = (c["rate"] + "/1").split("/")[:2]
    rate, full, step = num("-maxrate"), num("-bufsize"), int(den) / int(num_)
    fill, worst = full * .9, 0
    for _, _, size in t:
        fill -= size * 8
        worst = max(worst, -fill / rate)
        fill = min(full, max(fill, 0) + rate * step)
    return worst


def check(c, a, d):
    """All that is wrong with a case: pairs of the kind of fault and what was seen."""
    bad = []
    code, out, err = run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", c["graph"], "-frames:v", str(c["n"]), "-f", "rawvideo", d + "/source.raw"])
    size, fs = os.path.getsize(d + "/source.raw") if os.path.exists(d + "/source.raw") else 0, frame_size(c)
    if code or not size or size % fs:
        return [("no source", err[-300:])], {}
    count = size // fs
    source = open(d + "/source.raw", "rb").read()
    ext = "." + c["ext"]
    hash_ = [("hash", "1")]
    made = []
    for name, threads in [("a", c["threads"]), ("b", c["threads"]), ("c", 1)]:
        code, err = encode(a.binary, "libfffh265", c, d, name + ext, threads, hash_)
        if "panicked" in err or code == "hang" or (isinstance(code, int) and code < 0):
            return [("hang" if code == "hang" else "panic", err[-700:])], {}
        if code:
            theirs, said = encode("ffmpeg", "libx265", c, d, "x" + ext, 0, [("log-level", "error")])
            return ([] if theirs else [("refused", err[-400:])]), {"refused": True}
        more = [l for l in err.splitlines() if not QUIET.search(l)]
        if more:
            bad.append(("message of the encoder", " / ".join(more)[:400]))
        made.append(hashlib.md5(open(d + "/" + name + ext, "rb").read()).hexdigest())
    if len(set(made)) > 1:
        bad.append(("threads", "%d threads: %s %s, one: %s" % (c["threads"], *(m[:8] for m in made))))
    path = d + "/a" + ext
    code, ours, err = run([a.binary, "-v", "warning", "-c:v", "hevc", *reading(path), "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
    if code or err.strip():
        bad.append(("our decoder", "%s %s" % (code, err[:400])))
    code, theirs, err = run(["ffmpeg", "-v", "error", "-err_detect", "crccheck", *reading(path), "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
    err = "\n".join(l for l in err.splitlines() if "Last message repeated" not in l)
    wrong = len(re.findall("ismatch", err)) or bool(err.strip()) or code != 0
    if len(ours) != count * fs:
        bad.append(("count", "%.2f pictures of %d" % (len(ours) / fs, count)))
    # (by itself ffmpeg takes a first NAL unit of 256 to 511 bytes in MP4 for a start code)
    run(["ffmpeg", "-v", "error", "-y", *reading(path), "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", d + "/units.hevc"])
    code, out, _ = run([a.checker, d + "/units.hevc"])
    m = re.search(rb"hash_ok=(\d+) hash_bad=(\d+) md5=(\w+)", out)
    good = bool(m) and int(m[1]) == count and int(m[2]) == 0 and m[3].decode() == hashlib.md5(ours).hexdigest()
    if not good:
        bad.append(("hash", out.decode().splitlines()[0][:200] if out else "hevc_check: %s" % code))
    theirs_wrong = wrong or ours != theirs
    if theirs_wrong:
        small = c["x265"].get("ctu") == "16"
        known = (small or c["depth"] == 12) and "essage" not in err and not ("rror" in err and "ismatch" not in err)
        if small and a.videotoolbox and c["sub"] == (2, 2) and c["depth"] < 12 and min(c["w"], c["h"]) >= 64:
            v = run(["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", *reading(path), "-fps_mode", "passthrough", "-pix_fmt", c["format"], "-f", "rawvideo", "-"])
            known = known and v[1] == ours
        if not known or not good:
            bad.append(("ffmpeg", "%s %s" % ("other pictures;" if ours != theirs else "", err[:400])))
    if c["ext"] != "hevc":
        t = times(path)
        pts = sorted(p for p, _, _ in t if p is not None)
        num, den = (c["rate"] + "/1").split("/")[:2]
        step = int(den) / int(num)
        off = [p - pts[0] - i * step for i, p in enumerate(pts)]
        if len(pts) != count or max(map(abs, off)) > .0011:
            bad.append(("times", "%d of %d, off by up to %.4f s" % (len(pts), count, max(map(abs, off), default=0))))
        if c["ext"] == "mp4" and abs(pts[0]) > .0011:
            bad.append(("times", "the first picture is at %.4f" % pts[0]))
        dts = [x for _, x, _ in t if x is not None]
        # (ffmpeg takes a transport stream with B slices for one that reorders, and makes up times)
        if c["ext"] != "ts" and any(x >= y for x, y in zip(dts, dts[1:])) or any(x is not None and p is not None and x > p + .0011 for p, x, _ in t):
            bad.append(("times", "times of decoding do not rise or are behind those of display"))
    facts = {"ffmpeg wrong": True} if theirs_wrong and good else {}
    if c["mode"] == "lossless" and ours != source:
        bad.append(("lossless", "it is not"))
    if a.quality and not bad:
        code, err = encode("ffmpeg", "libx265", c, d, "x" + ext, 0, [("log-level", "error")])
        if code:
            facts["x265 refuses"] = True
        else:
            x = run(["ffmpeg", "-v", "error", *reading(d + "/x" + ext), "-fps_mode", "passthrough", "-f", "rawvideo", d + "/x.raw"])
            open(d + "/a.raw", "wb").write(ours)
            q = [psnr(d, c, d + "/%s.raw" % k) for k in "ax"]
            b = [os.path.getsize(d + "/" + k + ext) for k in "ax"]
            # (hashes are 55 bytes for a picture, and headers count in tiny streams)
            b = [max(1, b[0] - 60 * count), b[1]]
            if None not in q:
                facts["quality"] = (q[0], q[1], b[0], b[1], q[0] - q[1] - 4.5 * math.log2(b[0] / b[1]))
            if "-maxrate" in c["options"] and c["ext"] != "ts":
                late = [dry(c, times(d + "/" + k + ext)) for k in "ax"]
                if late[0] > .02 and late[0] > 1.5 * late[1] + .02:
                    facts["buffer"] = late
    return bad, facts


def shrink(c, kind, a, root):
    """The fewest options and pictures with the same fault. (Each step is tried twice: threads are a matter of luck.)"""
    def still(t):
        for _ in range(3 if kind in ("threads", "hash", "ffmpeg", "hang") else 1):
            d = tempfile.mkdtemp(dir=root)
            try:
                if any(k == kind for k, _ in check(t, a, d)[0]):
                    return True
            except Exception:
                return False
            finally:
                shutil.rmtree(d, ignore_errors=True)
        return False
    for key in list(c["x265"]):
        t = {**c, "x265": {k: v for k, v in c["x265"].items() if k != key}}
        if key != "lossless" and still(t):
            c = t
    if "-tune" in c["options"]:
        t = {**c, "options": {k: v for k, v in c["options"].items() if k != "-tune"}}
        c = t if still(t) else c
    while c["n"] > 1:
        t = next((t for t in ({**c, "n": n} for n in (c["n"] // 2, c["n"] * 3 // 4, c["n"] - 1)) if t["n"] and still(t)), None)
        if not t:
            break
        c = t
    return c


def one(number, a, clips, root):
    c = make(a.seed, number, clips)
    d = tempfile.mkdtemp(prefix="%d-" % number, dir=root)
    try:
        bad, facts = check(c, a, d)
    except Exception as e:
        bad, facts = [("script", repr(e))], {}
    least = None
    if bad and a.shrink and bad[0][0] not in ("no source", "script"):
        least = shrink(c, bad[0][0], a, root)
    if not a.keep:
        shutil.rmtree(d, ignore_errors=True)
    return c, bad, facts, least, d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("binary")
    p.add_argument("--seed", default="1")
    p.add_argument("--from", dest="first", type=int, default=0)
    p.add_argument("--cases", type=int, default=200)
    p.add_argument("--only", type=int)
    p.add_argument("-j", type=int, default=3)
    p.add_argument("--clips", nargs="*", default=[])
    p.add_argument("--tmp")
    p.add_argument("--log")
    p.add_argument("--checker", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../target/release/examples/hevc_check"))
    p.add_argument("--keep", action="store_true")
    p.add_argument("--no-shrink", dest="shrink", action="store_false")
    p.add_argument("--no-quality", dest="quality", action="store_false")
    a = p.parse_args()
    a.binary = os.path.abspath(a.binary)
    a.videotoolbox = "videotoolbox" in run(["ffmpeg", "-v", "error", "-hwaccels"])[1].decode()
    clips = []
    for f in sorted(f for d in a.clips for f in glob.glob(os.path.join(os.path.abspath(d), "*.mkv"))):
        m = re.match(r"(\d+),(\d+)", run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", f])[1].decode())
        if m:
            clips.append((f, int(m[1]), int(m[2])))
    root = tempfile.mkdtemp(prefix="hevcenc-fuzz-", dir=a.tmp)
    log = open(a.log, "a") if a.log else None

    def say(text):
        print(text, flush=True)
        if log:
            log.write(text + "\n")
            log.flush()

    numbers = [a.only] if a.only is not None else range(a.first, a.first + a.cases)
    count, kinds, worse = collections.Counter(), collections.Counter(), []
    with concurrent.futures.ThreadPoolExecutor(a.j) as pool:
        for c, bad, facts, least, d in pool.map(lambda n: one(n, a, clips, root), numbers):
            count["cases"] += 1
            for k in ("refused", "ffmpeg wrong", "x265 refuses"):
                count[k] += k in facts
            if bad:
                count["bad"] += 1
                say("BAD %s:%d %s" % (a.seed, c["number"], describe(c)))
                for kind, seen in bad:
                    kinds[kind] += 1
                    say("    %s: %s" % (kind, seen.strip().replace("\n", "\n        ")))
                if least:
                    say("    least: %s\n    graph: %s" % (describe(least), least["graph"]))
            q = facts.get("quality")
            if q:
                count["compared"] += 1
                # (beyond 50 dB nobody sees it, and with very different sizes the slope is a guess)
                less = q[4] < -2 and q[0] < 50 and q[0] < q[1] + 1 and q[2] + q[3] > 2000
                if less or a.only is not None:
                    worse += [c] * less
                    say("%s %s:%d %.1f dB (%.2f dB in %d bytes, x265 %.2f dB in %d) %s" % ("WORSE" if less else "quality", a.seed, c["number"], q[4], q[0], q[2], q[1], q[3], describe(c)))
            if "buffer" in facts:
                count["buffer"] += 1
                say("BUFFER %s:%d %.3f s late, x265 %.3f: %s" % (a.seed, c["number"], *facts["buffer"], describe(c)))
            if a.keep:
                say("files: %s\n%s" % (d, " ".join(command(a.binary, "libfffh265", c, "a." + c["ext"], c["threads"], [("hash", "1")]))))
    say("seed %s: %s; faults: %s; worse than x265 by 2 dB: %d" % (a.seed, dict(count), dict(kinds) or "none", len(worse)))
    if not a.keep:
        shutil.rmtree(root, ignore_errors=True)
    sys.exit(1 if count["bad"] else 0)


if __name__ == "__main__":
    main()
