#!/usr/bin/env python3
"""Head-to-head benchmark: fffmpeg vs ffmpeg.

Runs the same job with both tools (best wall-clock of N runs), then checks the
result with ffmpeg as the referee (bit-exact match, or PSNR / size for lossy jobs).

    python3 scripts/bench.py [--runs 3] [--only substring] [--out docs/BENCHMARKS.md]

Inputs are synthesised with ffmpeg into a temp directory, so no media files are needed.
"""
import argparse, hashlib, json, os, platform, re, resource, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFF = os.environ.get("FFFMPEG", os.path.join(ROOT, "target", "release", "fffmpeg"))
FF = os.environ.get("FFMPEG", "ffmpeg")


def sh(cmd, check=True, quiet=True):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and r.returncode != 0:
        raise RuntimeError("command failed: %s\n%s" % (" ".join(cmd), r.stderr.decode(errors="replace")[-2000:]))
    return r


def timed(cmd, runs):
    """Best wall time and the CPU time of that run."""
    best = None
    for _ in range(runs):
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        wall = time.perf_counter() - t0
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        if r.returncode != 0:
            return None, r.stderr.decode(errors="replace")[-600:]
        cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
        if best is None or wall < best[0]:
            best = (wall, cpu)
    return best, ""


def md5_decoded(path, args=()):
    r = sh([FF, "-v", "error", "-i", path, *args, "-f", "md5", "-"])
    return r.stdout.decode().strip()


def psnr(a, b):
    """Average PSNR of b against reference a (video)."""
    r = sh([FF, "-hide_banner", "-i", b, "-i", a, "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"], check=False)
    m = re.search(r"average:([0-9.]+|inf)", r.stderr.decode(errors="replace"))
    return m.group(1) if m else "?"


def size(path):
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))
    return os.path.getsize(path) if os.path.exists(path) else 0


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return ("%.1f %s" % (n, unit)) if unit != "B" else "%d B" % n
        n /= 1024.0


class Job:
    def __init__(self, name, args, out, verify="none", ref=None, note="", fff_args=None, ff_args=None, group="", fff_pre=None,
                 ff_pre=None):
        self.name, self.args, self.out, self.verify, self.ref, self.note = name, args, out, verify, ref, note
        self.fff_args, self.ff_args, self.group = fff_args, ff_args, group
        self.fff_pre, self.ff_pre = fff_pre, ff_pre  # options placed before -i (input options)


def build_inputs(d):
    """Synthesise test media with ffmpeg."""
    mk = lambda *a: sh([FF, "-v", "error", "-y", *a])
    p = lambda f: os.path.join(d, f)
    # 5 minutes of stereo "music-like" audio: tones + pink noise
    mk("-f", "lavfi", "-i", "sine=f=220:d=300", "-f", "lavfi", "-i", "sine=f=3520:d=300", "-f", "lavfi", "-i",
       "anoisesrc=d=300:c=pink:a=0.25:seed=7", "-filter_complex",
       "[0][2]amix=inputs=2:normalize=0[l];[1][2]amix=inputs=2:normalize=0[r];[l][r]amerge,volume=0.6", "-c:a", "pcm_s16le",
       p("music.wav"))
    # 1080p, 10 s, mixed synthetic content
    mk("-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=10", "-pix_fmt", "yuv420p", p("v1080.y4m"))
    # H.264 + AAC, 60 s 1080p (hardware encode keeps generation fast; falls back to libx264)
    r = sh([FF, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=60", "-f", "lavfi", "-i",
            "sine=f=440:d=60", "-c:v", "libx264", "-preset", "veryfast", "-bf", "2", "-g", "60", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-b:a", "128k", p("h264.mp4")], check=False)
    if r.returncode != 0:
        mk("-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=60", "-f", "lavfi", "-i", "sine=f=440:d=60", "-c:v",
           "h264_videotoolbox", "-b:v", "8M", "-c:a", "aac", p("h264.mp4"))
    mk("-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=3", "-pix_fmt", "yuv420p", p("v720.y4m"))
    mk("-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=8", "-pix_fmt", "yuv420p", p("v720long.y4m"))
    mk("-i", p("music.wav"), "-c:a", "aac", "-b:a", "128k", p("music.m4a"))
    mk("-i", p("h264.mp4"), "-c", "copy", p("h264.mkv"))
    mk("-i", p("music.wav"), "-c:a", "libmp3lame", "-b:a", "192k", p("music.mp3"))
    mk("-i", p("music.wav"), "-c:a", "flac", p("music.flac"))
    mk("-i", p("v1080.y4m"), "-frames:v", "60", "-c:v", "mjpeg", "-q:v", "3", p("mjpeg.avi"))
    os.makedirs(p("png_in"), exist_ok=True)
    mk("-i", p("v1080.y4m"), "-frames:v", "30", p("png_in/f_%03d.png"))


def jobs(d):
    p = lambda f: os.path.join(d, f)
    J = []
    a = "Audio"
    J.append(Job("WAV → FLAC (5 min stereo)", ["-i", p("music.wav")], "o.flac", "lossless-audio", p("music.wav"), group=a))
    J.append(Job("FLAC → WAV decode", ["-i", p("music.flac")], "o.wav", "lossless-audio", p("music.wav"), group=a))
    J.append(Job("WAV 44.1k → 48k resample", ["-i", p("music.wav"), "-ar", "48000"], "o48.wav", "duration", group=a))
    J.append(Job("MP3 → WAV decode", ["-i", p("music.mp3")], "omp3.wav", "duration", group=a))
    J.append(Job("WAV → AAC (m4a, 128k)", ["-i", p("music.wav"), "-b:a", "128k"], "o.m4a", "duration", group=a,
                 fff_args=["-c:a", "aac"], ff_args=["-c:a", "aac"]))
    J.append(Job("WAV → AAC, Apple AudioToolbox both sides", ["-i", p("music.wav"), "-b:a", "128k"], "oat.m4a", "duration", group=a,
                 fff_args=["-c:a", "aac_at"], ff_args=["-c:a", "aac_at"]))
    J.append(Job("WAV → MP3 128k (rusty_mp3 vs libmp3lame)", ["-i", p("music.wav"), "-b:a", "128k"], "o.mp3", "duration", group=a))
    J.append(Job("WAV → Opus 96k (opus-pure vs libopus)", ["-i", p("music.wav"), "-b:a", "96k"], "o.opus", "duration", group=a,
                 fff_args=["-c:a", "libopus"], ff_args=["-c:a", "libopus"]))
    J.append(Job("AAC (m4a) → WAV decode", ["-i", p("music.m4a")], "oaac.wav", "duration", group=a))
    J.append(Job("atempo=1.25", ["-i", p("music.wav"), "-af", "atempo=1.25"], "otempo.wav", "duration", group=a))
    J.append(Job("loudnorm (EBU R128), 44.1 kHz out", ["-i", p("music.wav"), "-af", "loudnorm", "-ar", "44100"], "oln.wav", "duration", group=a))
    J.append(Job("EQ + compressor chain", ["-i", p("music.wav"), "-af", "highpass=f=80,equalizer=f=1000:t=q:w=1:g=3,acompressor"],
                 "oeq.wav", "duration", group=a))
    c = "Container"
    J.append(Job("MP4 → MKV remux (-c copy)", ["-i", p("h264.mp4"), "-c", "copy"], "o.mkv", "copy", p("h264.mp4"), group=c))
    J.append(Job("MKV → MP4 remux (-c copy)", ["-i", p("h264.mkv"), "-c", "copy"], "o.mp4", "copy", p("h264.mp4"), group=c))
    J.append(Job("MP4 → MPEG-TS remux (-c copy)", ["-i", p("h264.mp4"), "-c", "copy"], "o.ts", "copy", p("h264.mp4"), group=c))
    v = "Video"
    J.append(Job("H.264 1080p decode → null", ["-i", p("h264.mp4"), "-an", "-f", "null"], "-", "none", group=v))
    J.append(Job("1080p → 720p bicubic scale (raw)", ["-i", p("v1080.y4m"), "-vf", "scale=1280:720"], "o720.y4m", "psnr-cross", group=v))
    J.append(Job("1080p → 720p lanczos scale (raw)", ["-i", p("v1080.y4m"), "-vf", "scale=1280:720:flags=lanczos"], "o720l.y4m",
                 "psnr-cross", group=v))
    J.append(Job("1080p → MJPEG (q=3)", ["-i", p("v1080.y4m"), "-c:v", "mjpeg", "-q:v", "3"], "o.mkv", "psnr", p("v1080.y4m"), group=v,
                 ff_args=["-pix_fmt", "yuvj420p"]))
    J.append(Job("MJPEG 1080p decode → raw", ["-i", p("mjpeg.avi"), "-pix_fmt", "yuv420p"], "omj.y4m", "psnr-cross", group=v))
    J.append(Job("1080p → PNG sequence (30 frames)", ["-i", p("v1080.y4m"), "-frames:v", "30"], "png_out/f_%03d.png", "png", p("v1080.y4m"),
                 group=v))
    J.append(Job("PNG sequence decode → raw", ["-i", p("png_in/f_%03d.png"), "-pix_fmt", "yuv420p"], "opng.y4m", "psnr-cross", group=v))
    J.append(Job("eq + hue + unsharp filters (1080p)", ["-i", p("v1080.y4m"), "-vf", "eq=contrast=1.1:brightness=0.02,hue=s=1.2,unsharp"],
                 "ofx.y4m", "psnr-cross", group=v))
    J.append(Job("gblur sigma=3 (1080p)", ["-i", p("v1080.y4m"), "-vf", "gblur=sigma=3"], "oblur.y4m", "psnr-cross", group=v))
    J.append(Job("H.264 → H.264 720p + AAC (hardware)", ["-i", p("h264.mp4"), "-vf", "scale=1280:720", "-b:v", "4M", "-c:a", "aac", "-b:a", "128k"],
                 "ohw.mp4", "psnr-scaled", p("h264.mp4"), group=v, fff_args=["-c:v", "h264_videotoolbox"], ff_args=["-c:v", "h264_videotoolbox"]))
    J.append(Job("H.264 → HEVC 1080p (hardware)", ["-i", p("h264.mp4"), "-b:v", "5M", "-an"], "ohevc.mp4", "psnr", p("h264.mp4"), group=v,
                 fff_args=["-c:v", "hevc_videotoolbox"], ff_args=["-c:v", "hevc_videotoolbox"]))
    J.append(Job("H.264 software decode (OpenH264 vs ffmpeg h264)", ["-i", p("h264.mp4"), "-an", "-f", "null"], "-", "none", group=v,
                 fff_pre=["-c:v", "libopenh264"], ff_pre=["-hwaccel", "none"]))
    J.append(Job("1080p → H.264 software (OpenH264 vs libx264 veryfast)", ["-i", p("v1080.y4m"), "-b:v", "4M"], "osw.mp4", "psnr",
                 p("v1080.y4m"), group=v, fff_args=["-c:v", "libopenh264"], ff_args=["-c:v", "libx264", "-preset", "veryfast"]))
    J.append(Job("720p 8 s → AV1 (rav1e speed 10 vs SVT-AV1 preset 10)", ["-i", p("v720long.y4m"), "-crf", "35"], "oav1.mkv", "psnr", p("v720long.y4m"),
                 group=v, fff_args=["-c:v", "librav1e", "-speed", "10"], ff_args=["-c:v", "libsvtav1", "-preset", "10"]))
    J.append(Job("720p 8 s → AV1, fffmpeg with -chunks auto", ["-i", p("v720long.y4m"), "-crf", "35"], "oav1c.mkv", "psnr", p("v720long.y4m"), group=v,
                 fff_args=["-c:v", "librav1e", "-speed", "10", "-chunks", "auto"], ff_args=["-c:v", "libsvtav1", "-preset", "10"]))
    J.append(Job("720p → 1080p bicubic upscale (raw)", ["-i", p("v720.y4m"), "-vf", "scale=1920:1080"], "oup.y4m", "psnr-cross", group=v))
    J.append(Job("720p → GIF (fps=10, 480 wide, 3 s)", ["-i", p("v720.y4m"), "-vf", "fps=10,scale=480:-2"], "o.gif", "none", group=v))
    J.append(Job("hstack + crop + hflip (complex graph, 720p)",
                 ["-i", p("v720.y4m"), "-i", p("v720.y4m"), "-filter_complex", "[0:v][1:v]hstack[s];[s]crop=1280:720:640:0,hflip"], "ocx.y4m",
                 "psnr-cross", group=v))
    J.append(Job("thumbnail: seek 30 s → 1 JPEG", ["-ss", "30", "-i", p("h264.mp4"), "-frames:v", "1"], "thumb.jpg", "none", group=v,
                 ff_args=["-update", "1"]))
    return J


def run_job(job, d, runs):
    res = {"name": job.name, "group": job.group}
    outs, cmds = {}, {}
    for tool, exe, extra, pre in (("ffmpeg", FF, job.ff_args, job.ff_pre), ("fffmpeg", FFF, job.fff_args, job.fff_pre)):
        sub = os.path.join(d, "out_" + tool)
        os.makedirs(sub, exist_ok=True)
        out = job.out if job.out == "-" else os.path.join(sub, job.out)
        if job.out != "-":
            os.makedirs(os.path.dirname(out), exist_ok=True)
        cmds[tool] = [exe, "-hide_banner", "-v", "error", "-nostats", "-y", *(pre or []), *job.args, *(extra or []), out]
        outs[tool] = out
    best = {"ffmpeg": None, "fffmpeg": None}
    errs = {}
    # Alternate the two tools run by run, so background load hits both alike.
    for _ in range(runs):
        for tool in ("ffmpeg", "fffmpeg"):
            if tool in errs:
                continue
            b, err = timed(cmds[tool], 1)
            if b is None:
                errs[tool] = err
                best[tool] = None
            elif best[tool] is None or b[0] < best[tool][0]:
                best[tool] = b
    for tool in ("ffmpeg", "fffmpeg"):
        out = outs[tool]
        if best[tool] is None:
            res[tool] = None
            err = errs.get(tool, "")
            res[tool + "_err"] = err.strip().splitlines()[-1] if err.strip() else "failed"
        else:
            res[tool] = {"wall": best[tool][0], "cpu": best[tool][1],
                         "size": 0 if out == "-" else size(os.path.dirname(out) if "%" in out else out)}
    # ---- verification ----
    check = ""
    try:
        a, b = outs["ffmpeg"], outs["fffmpeg"]
        if res.get("fffmpeg") and job.verify == "lossless-audio":
            check = "bit-exact ✓" if md5_decoded(b, ["-c:a", "pcm_s16le"]) == md5_decoded(job.ref, ["-c:a", "pcm_s16le"]) else "MISMATCH ✗"
        elif res.get("fffmpeg") and job.verify == "copy":
            same = md5_decoded(b, ["-map", "0", "-c", "copy"]) == md5_decoded(a, ["-map", "0", "-c", "copy"]) if res.get("ffmpeg") else False
            dec = md5_decoded(b, ["-map", "0:v"]) == md5_decoded(job.ref, ["-map", "0:v"])
            check = "decodes identically ✓" if dec else "MISMATCH ✗"
            if same:
                check = "packets identical ✓"
        elif res.get("fffmpeg") and job.verify == "psnr":
            pa = psnr(job.ref, a) if res.get("ffmpeg") else "?"
            check = "PSNR %s dB (ffmpeg %s dB)" % (psnr(job.ref, b), pa)
        elif res.get("fffmpeg") and res.get("ffmpeg") and job.verify == "psnr-cross":
            check = "PSNR vs ffmpeg output: %s dB" % psnr(a, b)
        elif res.get("fffmpeg") and job.verify == "png":
            ok = md5_decoded(b, ["-pix_fmt", "rgb24"]) == md5_decoded(job.ref, ["-frames:v", "30", "-pix_fmt", "rgb24"])
            check = "pixel-exact ✓" if ok else "differs from ffmpeg's RGB conversion"
        elif res.get("fffmpeg") and job.verify in ("duration", "psnr-scaled"):
            def dur(f):
                r = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f], check=False)
                return r.stdout.decode().strip()
            clean = sh([FF, "-v", "error", "-i", b, "-f", "null", "-"], check=False)
            okc = clean.returncode == 0 and not clean.stderr.strip()
            check = "valid ✓ (%.2f s%s)" % (float(dur(b) or 0), "" if not res.get("ffmpeg") else ", ffmpeg %.2f s" % float(dur(a) or 0))
            if not okc:
                check = "ffmpeg reports errors ✗"
    except Exception as e:  # verification is best effort
        check = "verify failed: %s" % str(e).splitlines()[0][:80]
    res["check"] = check
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--note", default="", help="extra line for the report header (e.g. machine conditions)")
    a = ap.parse_args()
    if not os.path.exists(FFF):
        sys.exit("fffmpeg binary not found at %s (cargo build --release)" % FFF)
    d = tempfile.mkdtemp(prefix="fffbench-")
    try:
        print("generating inputs in", d, file=sys.stderr)
        build_inputs(d)
        results = []
        for job in jobs(d):
            if a.only and a.only.lower() not in job.name.lower():
                continue
            r = run_job(job, d, a.runs)
            results.append(r)
            f, g = r.get("ffmpeg"), r.get("fffmpeg")
            line = "%-40s ffmpeg %8s  fffmpeg %8s  %s  %s" % (
                r["name"], "%.3fs" % f["wall"] if f else "FAIL", "%.3fs" % g["wall"] if g else "FAIL",
                "%.2fx" % (f["wall"] / g["wall"]) if f and g else "-", r["check"])
            print(line, file=sys.stderr)
            if not g:
                print("    fffmpeg error:", r.get("fffmpeg_err"), file=sys.stderr)
        ffv = sh([FF, "-version"]).stdout.decode().splitlines()[0]
        fffv = sh([FFF, "-version"]).stdout.decode().splitlines()[0]
        cpu = platform.processor() or platform.machine()
        try:
            cpu = sh(["sysctl", "-n", "machdep.cpu.brand_string"]).stdout.decode().strip() or cpu
        except Exception:
            pass
        md = ["# Benchmarks: fffmpeg vs ffmpeg", "",
              "Generated by `scripts/bench.py` (best wall-clock time of %d runs; CPU = user+sys seconds of that run)." % a.runs, "",
              "* Machine: %s, %d logical cores, %s %s" % (cpu, os.cpu_count(), platform.system(), platform.release()),
              "* `%s`" % fffv, "* `%s`" % ffv] + (["* Note: " + a.note] if a.note else []) + ["",
              "Speed-up > 1 means fffmpeg finished sooner. The *check* column is measured with ffmpeg as the referee.", ""]
        # ---- summary ----
        import math
        both = [r for r in results if r.get("ffmpeg") and r.get("fffmpeg")]
        ratios = [(r, r["ffmpeg"]["wall"] / r["fffmpeg"]["wall"]) for r in both]
        geo = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")
        faster = [x for x in ratios if x[1] >= 1.10]
        slower = [x for x in ratios if x[1] <= 0.90]
        even = [x for x in ratios if 0.90 < x[1] < 1.10]
        md += ["## Summary", "",
               "* %d jobs ran with both tools; %d failed in fffmpeg, %d failed in ffmpeg." % (
                   len(both), sum(1 for r in results if not r.get("fffmpeg")), sum(1 for r in results if not r.get("ffmpeg"))),
               "* fffmpeg was at least 10 %% faster in **%d**, within ±10 %% in **%d**, and at least 10 %% slower in **%d**." % (
                   len(faster), len(even), len(slower)),
               "* Geometric mean of the speed-up over all jobs: **%.2f×**." % geo([x[1] for x in ratios])]
        for g in dict.fromkeys(r["group"] for r in results):
            md.append("  * %s: %.2f× over %d jobs" % (g, geo([x[1] for x in ratios if x[0]["group"] == g]),
                                                     sum(1 for x in ratios if x[0]["group"] == g)))
        if ratios:
            top = sorted(ratios, key=lambda x: -x[1])
            md += ["* Largest wins: " + "; ".join("%s (%.2f×)" % (r["name"], x) for r, x in top[:3]) + ".",
                   "* Largest losses: " + "; ".join("%s (%.2f×)" % (r["name"], x) for r, x in top[::-1][:3]) + ".",
                   "",
                   "The geometric mean mixes very different jobs and depends on which jobs are in the list;",
                   "read the per-job rows. Jobs under ~0.1 s are dominated by process start-up and are noisy.", ""]
        group = None
        for r in results:
            if r["group"] != group:
                group = r["group"]
                md += ["", "## %s" % group, "", "| Job | ffmpeg | fffmpeg | Speed-up | CPU ffmpeg / fffmpeg | Output ffmpeg / fffmpeg | Check |",
                       "|---|---:|---:|---:|---:|---:|---|"]
            f, g = r.get("ffmpeg"), r.get("fffmpeg")
            cell = lambda x: "%.3f s" % x["wall"] if x else "failed"
            sp = "**%.2f×**" % (f["wall"] / g["wall"]) if f and g else "–"
            cpu_c = "%.2f / %.2f s" % (f["cpu"], g["cpu"]) if f and g else "–"
            sz = "%s / %s" % (human(f["size"]), human(g["size"])) if f and g and (f["size"] or g["size"]) else "–"
            md.append("| %s | %s | %s | %s | %s | %s | %s |" % (r["name"], cell(f), cell(g), sp, cpu_c, sz, r["check"] or "–"))
        text = "\n".join(md) + "\n"
        if a.out:
            with open(a.out, "w") as fh:
                fh.write(text)
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(results, fh, indent=1)
        print(text)
    finally:
        if not a.keep:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
