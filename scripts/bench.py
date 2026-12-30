#!/usr/bin/env python3
"""Head-to-head benchmark: fffmpeg vs ffmpeg.

Runs the same job with both tools (best wall-clock of N runs), then checks the
result with ffmpeg as the referee (bit-exact match, or PSNR / size for lossy jobs).

    python3 scripts/bench.py [--runs 3] [--only substring] [--out docs/BENCHMARKS.md]
    python3 scripts/bench.py --audit [--only substring]
    python3 scripts/bench.py --runs 15 --out docs/BENCHMARKS.md --json bench.json    (the whole table)
    python3 scripts/bench.py --encoder [--runs 3] [--only ultrafast,medium]

With --encoder it times the native H.264 encoder preset by preset instead, against
libx264 (in ffmpeg) and OpenH264 (in fffmpeg), all through the command line.

Every job says what it reads and what it has to write (codec, rate, size, frames, channels).
Both are probed, and so is which decoder and encoder each tool picks: a job whose files or
codecs are not what its label says is reported as WRONG JOB and gets no ratio. --audit runs
every job once for these checks alone and exits with 1 when one of them fails.

Inputs are synthesised with ffmpeg into a temp directory, so no media files are needed.
The exception are the H.264 and H.265 decode jobs on camera pictures: they use the beginning
of four public test clips (media.xiph.org), encoded with ffmpeg's libx264; H.265 is made from
two of these with libx265. The encoded files
are kept in --clips DIR (default ~/.cache/fffmpeg-bench); without network access and
without these files the jobs are left out.

Runs on macOS and Linux. A job that names a codec one of the two tools does not have on
this machine (for example the Apple VideoToolbox / AudioToolbox codecs on Linux) is
listed as "skipped: not available on this platform" instead of failing.
"""
import argparse, hashlib, json, os, platform, re, resource, shutil, signal, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFF = os.environ.get("FFFMPEG", os.path.join(ROOT, "target", "release", "fffmpeg"))
FF = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")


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


def md5_decoded(path, args=(), tool=None, pre=()):
    r = sh([tool or FF, "-v", "error", *(pre or ()), "-i", path, *args, "-f", "md5", "-"])
    return r.stdout.decode().strip()


def psnr(a, b, scale="", full_range=False):
    """Average PSNR of b against reference a (video), which `scale` (W:H) brings to the size of b first.

    Picture by picture: by their times (which Matroska rounds, and which a bare H.264 stream
    does not have) one tool's pictures would be compared with their neighbours. `full_range`: b has
    the full range of values and a the limited one, so b is brought back to it.
    """
    got = "scale=in_range=pc:out_range=tv,format=yuv420p," if full_range else ""
    ref = "scale=%s:flags=bicubic,settb=1/25,setpts=N" % scale if scale else "settb=1/25,setpts=N"
    r = sh([FF, "-hide_banner", "-i", b, "-i", a, "-lavfi", "[0:v]%ssettb=1/25,setpts=N[x];[1:v]%s[y];[x][y]psnr" % (got, ref), "-f", "null", "-"],
           check=False)
    m = re.search(r"average:([0-9.]+|inf)", r.stderr.decode(errors="replace"))
    return m.group(1) if m else "?"


def audio_difference(a, b):
    """The least signal-to-difference ratio over the channels of two audio files in dB, or None."""
    r = sh([FF, "-hide_banner", "-i", a, "-i", b, "-lavfi", "[0:a]aformat=dblp[x];[1:a]aformat=dblp[y];[x][y]asdr", "-f", "null", "-"],
           check=False)
    db = re.findall(r"SDR ch\d+: (-?[0-9.]+|inf|-?nan)", r.stderr.decode(errors="replace"))
    return min(float(x) for x in db) if db else None


# ---- what a job reads and writes ----

_PROBED = {}


def streams_of(path):
    """The streams of a file as a list of dicts, with the packets counted."""
    r = sh([FFPROBE, "-v", "error", "-count_packets", "-of", "json", "-show_entries",
            "stream=codec_type,codec_name,width,height,pix_fmt,color_range,sample_rate,channels,nb_read_packets,duration"
            ":format=duration", path], check=False)
    try:
        info = json.loads(r.stdout or b"{}")
    except ValueError:
        return []
    have = []
    for s in info.get("streams", []):
        x = {"codec": s.get("codec_name", "?")}
        if s.get("codec_type") == "video":
            # (yuvj420p is yuv420p with the full range, which color_range says too)
            x.update(size="%sx%s" % (s.get("width"), s.get("height")), pix=s.get("pix_fmt", "?").replace("yuvj", "yuv"),
                     frames=int(s.get("nb_read_packets", 0)), range=s.get("color_range"))
        elif s.get("codec_type") == "audio":
            x.update(rate=int(s.get("sample_rate", 0)), channels=int(s.get("channels", 0)),
                     seconds=float(s.get("duration") or info.get("format", {}).get("duration") or 0))
        have.append(x)
    return have


def input_streams(path):
    if path not in _PROBED:
        _PROBED[path] = streams_of(path)
    return _PROBED[path]


def shown(streams):
    """Streams in the notation of `Job.takes` and `Job.gives`."""
    def one(x):
        if "size" in x:
            return "%s %s %s %df" % (x["codec"], x["size"], x["pix"], x["frames"])
        return "%s %dHz %dch %.4gs" % (x["codec"], x["rate"], x["channels"], x["seconds"]) if "rate" in x else x["codec"]
    return " + ".join(one(x) for x in streams) or "nothing"


def close(a, b):
    """Are these the same number of seconds? (Codecs pad the end, and some files only have an estimate.)"""
    return abs(a - b) <= 0.15 + 0.003 * max(a, b)


def differs_from(streams, spec):
    """What of `spec` ("h264 1920x1080 yuv420p 300f + aac 48000Hz 2ch 10s") does not hold for the streams, or None."""
    want = spec.split(" + ")
    ok = len(want) == len(streams)
    for w, x in zip(want, streams):
        w = w.split()
        if "size" in x:
            ok = ok and w == [x["codec"], x["size"], x["pix"], "%df" % x["frames"]]
        elif "rate" in x:
            ok = ok and w[:3] == [x["codec"], "%dHz" % x["rate"], "%dch" % x["channels"]]
            ok = ok and close(float(w[3].rstrip("s")), x["seconds"])
        else:
            ok = False
    return None if ok else "%s instead of %s" % (shown(streams), spec)


def value_of(args, option):
    """The value of an option in an argument list, or None."""
    return next((args[i + 1] for i in range(len(args) - 1) if args[i] == option), None)


def wrong_inputs(job):
    """Whether the job reads what it says, and whether what it asks for is work at all."""
    paths = [job.args[i + 1] for i in range(len(job.args) - 1) if job.args[i] == "-i"]
    if len(paths) != len(job.takes):
        return ["%d inputs, %d described" % (len(paths), len(job.takes))]
    wrong = ["reads " + w for w in (differs_from(input_streams(p), t) for p, t in zip(paths, job.takes)) if w]
    first = input_streams(paths[0])
    for x in first:
        if "rate" in x and value_of(job.args, "-ar") == str(x["rate"]):
            wrong.append("-ar %d, which the input already has" % x["rate"])
        if "rate" in x and value_of(job.args, "-ac") == str(x["channels"]):
            wrong.append("-ac %d, which the input already has" % x["channels"])
        m = re.match(r"scale=(\d+):(\d+)", value_of(job.args, "-vf") or "")
        if "size" in x and m and x["size"] == "%sx%s" % m.groups():
            wrong.append("scales to %s, which the input already has" % x["size"])
    if job.gives and not job.copies and not any(o in job.args for o in ("-vf", "-af", "-filter_complex")):
        # (without frame counts and lengths: only the format)
        kind = lambda text: [w.split()[:3] for w in text.split(" + ")]
        if job.out != "-" and kind(job.takes[0]) == kind(job.gives):
            wrong.append("writes the format that it reads")
    return wrong


def wrong_codecs(job, tool, cmd):
    """Whether the tool copies or uses the system's codecs where the job does not say so (it prints that itself)."""
    # (the same command on the first moment of the input)
    r = sh([cmd[0], "-hide_banner", "-nostats", "-y", *cmd[1:-1], "-t", "0.1", cmd[-1]], check=False)
    if r.returncode != 0:
        return []  # reported by the measurement
    log = r.stderr.decode(errors="replace").replace("\r", "\n")
    lines = re.findall(r"^  (?:Stream #\S+|\S+) .*-> .*$", log.split("Stream mapping:")[-1], re.M)
    if not lines:
        return ["%s does not say what it does" % tool]
    wrong = []
    for l in (x.strip() for x in lines):
        if ("(copy)" in l) != job.copies:
            wrong.append("%s: %s" % (tool, l))
        if not job.system and re.search(r"videotoolbox|_at\)", l):
            wrong.append("%s uses a codec of the system: %s" % (tool, l))
    return wrong


def wrong_outputs(job, outs, sizes):
    """Whether both tools wrote what the job says, and the same."""
    if job.out == "-":
        return []
    got = {t: streams_of(outs[t]) for t in outs}
    wrong = ["%s wrote %s" % (t, w) for t, w in ((t, differs_from(x, job.gives)) for t, x in got.items()) if w]
    a, b = got["ffmpeg"], got["fffmpeg"]
    ranges = [[x.get("range") for x in s if x.get("range") not in (None, "unknown")] for s in (a, b)]
    if ranges[0] and ranges[1] and ranges[0] != ranges[1]:
        wrong.append("range %s in ffmpeg's output, %s in fffmpeg's" % (ranges[0][0], ranges[1][0]))
    # At a given bit rate both have to spend it.
    if any(re.match(r"-b(:|$)", o) for o in job.args) and abs(sizes["fffmpeg"] / max(sizes["ffmpeg"], 1) - 1) > 0.05:
        wrong.append("a bit rate is set, but fffmpeg wrote %d bytes and ffmpeg %d" % (sizes["fffmpeg"], sizes["ffmpeg"]))
    return wrong


def more_threads(name, tool, wall, cpu):
    """A job on "one thread" that keeps more than one core busy."""
    if "one thread" in name and wall > 0.3 and cpu > 1.5 * wall:
        return ["%s uses %.1f cores with one thread" % (tool, cpu / wall)]
    return []


def size(path):
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))
    return os.path.getsize(path) if os.path.exists(path) else 0


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return ("%.1f %s" % (n, unit)) if unit != "B" else "%d B" % n
        n /= 1024.0


SKIPPED = "skipped: not available on this platform"
_CODECS = {}


def codec_names(exe, kind):
    """Names listed by `exe -encoders` / `-decoders` (kind), or None when the listing cannot be read."""
    key = (exe, kind)
    if key not in _CODECS:
        names = None
        try:
            r = subprocess.run([exe, "-hide_banner", "-" + kind], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            lines = r.stdout.decode(errors="replace").splitlines()
            # Both tools print a legend, a line of dashes, then "<flags> <name> <description>" rows.
            start = next((i for i, l in enumerate(lines) if l.strip().startswith("---")), None)
            if r.returncode == 0 and start is not None:
                names = {l.split()[1] for l in lines[start + 1:] if len(l.split()) >= 2}
        except OSError:
            pass
        _CODECS[key] = names or None
    return _CODECS[key]


def named_codecs(args):
    """Codec names selected explicitly with -c / -c:v / -c:a / -codec... in an argument list."""
    args = args or []
    return [args[i + 1] for i in range(len(args) - 1)
            if re.fullmatch(r"-(c|codec|[av]codec)(:[^ ]*)?", args[i]) and args[i + 1] != "copy"]


def missing_codec(job):
    """The first explicitly requested codec a tool lacks on this machine ("tool: codec"), or None."""
    for tool, exe, post, pre in (("ffmpeg", FF, job.ff_args, job.ff_pre), ("fffmpeg", FFF, job.fff_args, job.fff_pre)):
        # Options before -i select a decoder, options after it an encoder.
        for kind, args in (("decoders", pre), ("encoders", post)):
            have = codec_names(exe, kind)
            for name in named_codecs(args):
                if have is not None and name not in have:
                    return "%s: %s" % (tool, name)
    return None


def cpu_model():
    """Human readable CPU model: sysctl on macOS, /proc/cpuinfo or lscpu on Linux."""
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Linux":
        model = ""
        try:
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    # x86 has "model name"; some ARM kernels only "Model" / "Hardware".
                    if line.lower().startswith(("model name", "hardware", "cpu model")):
                        model = line.split(":", 1)[1].strip()
                        if line.lower().startswith("model name"):
                            break
        except OSError:
            pass
        if not model:
            try:
                out = subprocess.run(["lscpu"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.decode(errors="replace")
                m = re.search(r"^Model name:\s*(.+)$", out, re.M)
                model = m.group(1).strip() if m else ""
            except OSError:
                pass
        # The architecture matters when reading the numbers (x86-64 and AArch64 run different kernels).
        # Virtual machines may report no model at all ("-").
        return "%s (%s)" % (model, platform.machine()) if model.strip("-? ") else platform.machine()
    try:
        cpu = sh(["sysctl", "-n", "machdep.cpu.brand_string"]).stdout.decode().strip() or cpu
    except Exception:
        pass
    return cpu


def cpu_simd():
    """SIMD extensions of the CPU that fffmpeg's kernels can use (Linux only; "" when unknown)."""
    try:
        with open("/proc/cpuinfo") as fh:
            flags = next((l.split(":", 1)[1].split() for l in fh if l.lower().startswith(("flags", "features"))), [])
    except OSError:
        return ""
    want = ("sse2", "ssse3", "sse4_1", "pclmulqdq", "avx2", "fma", "bmi2", "avx512f", "asimd", "asimdrdm", "crc32")
    return " ".join(f for f in want if f in flags)


class Job:
    def __init__(self, name, args, out, verify="none", ref=None, note="", fff_args=None, ff_args=None, group="", fff_pre=None,
                 ff_pre=None, takes=(), gives="", system=False):
        self.name, self.args, self.out, self.verify, self.ref, self.note = name, args, out, verify, ref, note
        self.fff_args, self.ff_args, self.group = fff_args, ff_args, group
        self.fff_pre, self.ff_pre = fff_pre, ff_pre  # options placed before -i (input options)
        # What each input is and what both tools have to write, see `differs_from`; `system`: the
        # job is about the codecs of the operating system, otherwise neither tool may use them.
        self.takes, self.gives, self.system = [takes] if isinstance(takes, str) else list(takes), gives, system
        self.copies = value_of(args, "-c") == "copy"


# Camera clips: name, label, file at CLIPS_URL, width, height, frames to use, times they are repeated.
CLIPS_URL = "https://media.xiph.org/video/derf/y4m/"
CLIPS = [
    ("crowd", "crowd run 1080p50", "crowd_run_1080p50.y4m", 1920, 1080, 120, 5),
    ("rush", "rush hour 1080p25", "rush_hour_1080p25.y4m", 1920, 1080, 120, 8),
    ("ducks", "ducks 720p50", "ducks_take_off_420_720p50.y4m", 1280, 720, 120, 8),
    ("four", "video call 720p60", "FourPeople_1280x720_60.y4m", 1280, 720, 240, 8),
]
# Encodes of them: clip, label, libx264 options.
CLIP_ENCODES = [
    ("crowd", "CRF 23", ["-crf", "23"]),
    ("crowd", "50 Mbit/s", ["-b:v", "50M", "-maxrate", "60M", "-bufsize", "60M"]),
    ("rush", "CRF 23", ["-crf", "23"]),
    ("ducks", "CRF 23", ["-crf", "23"]),
    ("four", "CRF 23", ["-crf", "23"]),
]


def camera_labels():
    """The jobs' labels without the files, to see whether a selection includes them."""
    labels = {c[0]: c[1] for c in CLIPS}
    return [("%s, %s" % (labels[clip], enc), "") for clip, enc, _ in CLIP_ENCODES]


# Those of them that are encoded again as H.265, with 8 and with 10 bits: clip, frames, times repeated.
HEVC_CLIPS = [("crowd", 120, 5), ("rush", 120, 8)]


def camera_hevc(cache, files=True):
    """The camera clips as H.265: (label, path). Made from the H.264 ones of `camera_clips`."""
    labels = {c[0]: c[1] for c in CLIPS}
    have = []
    for name, frames, times in HEVC_CLIPS:
        for bits, fmt in ((8, "yuv420p"), (10, "yuv420p10le")):
            out, src = (os.path.join(cache or "", f) for f in ("%s-hevc%d.mp4" % (name, bits), "%s-crf23.mp4" % name))
            if files and not os.path.exists(out):
                one, tmp = out + ".one.mp4", out + ".tmp.mp4"
                try:
                    sh([FF, "-v", "error", "-y", "-i", src, "-an", "-frames:v", str(frames), "-c:v", "libx265", "-preset", "medium",
                        "-crf", "25", "-pix_fmt", fmt, "-x265-params", "log-level=error:open-gop=0", one])
                    sh([FF, "-v", "error", "-y", "-stream_loop", str(times - 1), "-i", one, "-c", "copy", tmp])
                    os.replace(tmp, out)
                except (RuntimeError, OSError) as e:
                    print("no H.265 camera clip %s: %s" % (name, str(e).splitlines()[-1]), file=sys.stderr)
                    continue
                finally:
                    if os.path.exists(one):
                        os.remove(one)
            have.append(("%s, %d-bit CRF 25" % (labels[name], bits), out))
    return have


def camera_clips(cache):
    """The encoded camera clips as (label, path); fetches and encodes those that are not in `cache`."""
    os.makedirs(cache, exist_ok=True)
    have = []
    for name, label, src, w, h, frames, times in CLIPS:
        raw = os.path.join(cache, name + ".part.y4m")
        try:
            for clip, enc, opts in CLIP_ENCODES:
                if clip != name:
                    continue
                out = os.path.join(cache, "%s-%s.mp4" % (name, re.sub(r"[^a-z0-9]+", "", enc.lower())))
                if not os.path.exists(out):
                    if not os.path.exists(raw):
                        # Only the first frames: the files are gigabytes long.
                        end = 400 + frames * (w * h * 3 // 2 + 6)
                        print("fetching the start of %s (%d MiB)" % (src, end >> 20), file=sys.stderr)
                        sh(["curl", "-sfL", "--retry", "4", "-r", "0-%d" % end, "-o", raw, CLIPS_URL + src])
                    one, tmp = out + ".one.mp4", out + ".tmp.mp4"
                    sh([FF, "-v", "error", "-y", "-i", raw, "-frames:v", str(frames), "-pix_fmt", "yuv420p", "-c:v", "libx264",
                        "-preset", "medium", *opts, one])
                    # Repeated without encoding again: long enough to time, and every pass starts with a key frame.
                    sh([FF, "-v", "error", "-y", "-stream_loop", str(times - 1), "-i", one, "-c", "copy", tmp])
                    os.remove(one)
                    os.replace(tmp, out)
                have.append(("%s, %s" % (label, enc), out))
        except (RuntimeError, OSError) as e:
            print("no camera clip %s: %s" % (name, str(e).splitlines()[-1]), file=sys.stderr)
        finally:
            if os.path.exists(raw):
                os.remove(raw)
    return have


def camera_mpeg2(d):
    """Two of the camera clips as raw video and as MPEG-2: (label, raw, MPEG-2). `make_input` makes them."""
    return [(label, *(os.path.join(d, "%s-mpeg2%s" % (name, e)) for e in (".y4m", ".ts")))
            for name, label in (("crowd", "crowd run 1080p50"), ("rush", "rush hour 1080p25"))]


# Presets that --encoder measures, and the fixed settings: equal CRF for the encoders whose
# scales agree, a fixed quantiser of about the same quality for OpenH264.
ENC_PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"]
ENC_SLOW_PRESETS = ["slower", "veryslow"]  # measured only when --only names them
ENC_CRF, ENC_OPENH264_QP = "25", "27"


def fetch_start(name, src, w, h, frames, out, opts):
    """Encode the first `frames` pictures of a public clip into `out`, unless it is there."""
    if os.path.exists(out):
        return
    raw, tmp = out + ".part.y4m", out + ".tmp.mkv"
    try:
        end = 400 + frames * (w * h * 3 // 2 + 6)
        print("fetching the start of %s (%d MiB)" % (src, end >> 20), file=sys.stderr)
        sh(["curl", "-sfL", "--retry", "4", "-r", "0-%d" % end, "-o", raw, CLIPS_URL + src])
        sh([FF, "-v", "error", "-y", "-i", raw, "-frames:v", str(frames), "-pix_fmt", "yuv420p", *opts, tmp])
        os.replace(tmp, out)
    finally:
        for f in (raw, tmp):
            if os.path.exists(f):
                os.remove(f)


def encoder_inputs(d, cache, fmt):
    """Uncompressed pictures for the encoder table as (label, path)."""
    have, as_fmt = [], ["-pix_fmt", fmt, "-strict", "-1"]
    for name, label, src, w, h, _, _ in CLIPS:
        frames = 100 if name == "four" else 60
        kept = os.path.join(cache, "%s-lossless.mkv" % name)
        out = os.path.join(d, name + ".y4m")
        try:
            os.makedirs(cache, exist_ok=True)
            fetch_start(name, src, w, h, frames, kept, ["-c:v", "libx264", "-preset", "veryfast", "-qp", "0"])
            sh([FF, "-v", "error", "-y", "-i", kept, *as_fmt, out])
            have.append((label, out))
        except (RuntimeError, OSError) as e:
            print("no camera clip %s: %s" % (name, str(e).splitlines()[-1]), file=sys.stderr)
    out = os.path.join(d, "pattern.y4m")
    sh([FF, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=5", *as_fmt, out])
    return have + [("test pattern 1080p30", out)]


def encoder_table(a, d):
    """Time every preset of libfffh264, libx264 and OpenH264; returns (markdown, results)."""
    import math
    presets = [p for p in ENC_PRESETS + ENC_SLOW_PRESETS if (p in a.only.split(",") if a.only else p in ENC_PRESETS)]
    clips = encoder_inputs(d, a.clips or os.path.join(d, "clips"), a.pix_fmt)
    base = lambda exe, clip: [exe, "-hide_banner", "-v", "error", "-nostats", "-y", "-i", clip]
    results, geo = [], lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")
    load = [os.getloadavg()[0]]
    for threads, topt in (("one thread", ["-threads", "1"]), ("all threads", [])):
        for label, clip in clips:
            cmds = {("openh264", ""): base(FFF, clip) + ["-c:v", "libopenh264", "-qp", ENC_OPENH264_QP, *topt]}
            if a.pix_fmt != "yuv420p":
                cmds = {}  # (OpenH264 has 8 bits only)
            for p in presets:
                rate = ["-preset", p, "-crf", ENC_CRF, *topt]
                cmds["x264", p] = base(FF, clip) + ["-c:v", "libx264", *rate]
                cmds["fffh264", p] = base(FFF, clip) + ["-c:v", "libfffh264", *rate]
            pictures = input_streams(clip)
            best = {}
            # Run by run through all of them, so that background load hits all alike.
            for _ in range(a.runs):
                for key, cmd in cmds.items():
                    out = os.path.join(d, "%s-%s.h264" % key)
                    b, err = timed(cmd + ["-f", "h264", out], 1)
                    if b is None:
                        print("%s %s fails on %s: %s" % (*key, label, err.strip().splitlines()[-1:]), file=sys.stderr)
                    elif key not in best or b[0] < best[key]["wall"]:
                        best[key] = {"wall": b[0], "cpu": b[1], "size": size(out)}
                load.append(os.getloadavg()[0])
            for key, r in list(best.items()):
                out = os.path.join(d, "%s-%s.h264" % key)
                wrong = differs_from(streams_of(out), shown(pictures).replace("rawvideo", "h264"))
                wrong = ([wrong] if wrong else []) + more_threads(threads, key[0], r["wall"], r["cpu"])
                if wrong:
                    # (no figure rather than a wrong one)
                    print("WRONG JOB: %s %s on %s, %s: %s" % (*key, label, threads, "; ".join(wrong)), file=sys.stderr)
                    del best[key]
                    continue
                r.update(encoder=key[0], preset=key[1], clip=label, threads=threads)
                if threads == "all threads":
                    q = psnr(clip, out)
                    r["psnr"] = float(q) if q != "?" else None
                results.append(r)
            print("%s, %s: %s" % (label, threads, "  ".join("%s %s %.2fs" % (*k, r["wall"]) for k, r in best.items())), file=sys.stderr)
    get = {(r["encoder"], r["preset"], r["clip"], r["threads"]): r for r in results}

    def ratio(a_, b_, threads, field="wall"):
        pairs = [(get.get((*a_, c, threads)), get.get((*b_, c, threads))) for c, _ in clips]
        return [x[field] / y[field] for x, y in pairs if x and y]

    head = "| Preset | %s |" % " | ".join("%s, one thread | all threads" % n for n in ("against libx264", "against OpenH264", "libx264 against OpenH264"))
    md = ["# The native H.264 encoder by preset", "",
          "Generated by `scripts/bench.py --encoder` (best wall-clock time of %d interleaved runs)." % a.runs, "",
          "* Machine: %s, %d logical cores, %s %s" % (cpu_model(), os.cpu_count(), platform.system(), platform.release()),
          # (these runs are part of it; far above the number of cores, wall-clock times say little)
          "* Load average: %.0f at the start, %.0f to %.0f after each round of runs" % (load[0], min(load[1:]), max(load[1:])),
          "* `%s`" % sh([FFF, "-version"]).stdout.decode().splitlines()[0],
          "* `%s`" % sh([FF, "-version"]).stdout.decode().splitlines()[0]] + (["* Note: " + a.note] if a.note else []) + [
          "* Clips: %s, as %s." % ("; ".join(c for c, _ in clips), a.pix_fmt), "",
          "Encoding time of `libfffh264` relative to the other encoder, geometric mean over the clips (range of the clips);",
          "below 1 is faster. CRF %s for `libfffh264` and libx264, QP %s for OpenH264, so the latter is not at equal quality." % (
              ENC_CRF, ENC_OPENH264_QP), "", head, "|---|" + "---:|" * 6]
    cell = lambda xs: "**%.2f** (%.2f–%.2f)" % (geo(xs), min(xs), max(xs)) if xs else "–"
    for p in presets:
        ours, x264, oh = ("fffh264", p), ("x264", p), ("openh264", "")
        md.append("| `%s` | %s |" % (p, " | ".join(cell(ratio(x, y, t)) for x, y in ((ours, x264), (ours, oh), (x264, oh))
                                                  for t in ("one thread", "all threads"))))
    md += ["", "Size and PSNR at the same CRF against libx264 (all threads; for bits at equal quality see `scripts/h264enc-rd.py`):", "",
           "| Preset | Size | PSNR |", "|---|---:|---:|"]
    for p in presets:
        s = ratio(("fffh264", p), ("x264", p), "all threads", "size")
        q = [(get.get(("fffh264", p, c, "all threads")) or {}, get.get(("x264", p, c, "all threads")) or {}) for c, _ in clips]
        q = [x["psnr"] - y["psnr"] for x, y in q if x.get("psnr") and y.get("psnr")]
        md.append("| `%s` | %s | %s |" % (p, "%.2f×" % geo(s) if s else "–", "%+.2f dB" % (sum(q) / len(q)) if q else "–"))
    md += ["", "How well all threads are used: CPU time against libx264, and the cores kept busy (CPU time by wall-clock time):", "",
           "| Preset | CPU time | cores, libfffh264 | cores, libx264 |", "|---|---:|---:|---:|"]
    for p in presets:
        busy = lambda enc: [r["cpu"] / r["wall"] for r in results if (r["encoder"], r["preset"], r["threads"]) == (enc, p, "all threads")]
        md.append("| `%s` | %s | %.1f | %.1f |" % (p, cell(ratio(("fffh264", p), ("x264", p), "all threads", "cpu")),
                                                  geo(busy("fffh264")), geo(busy("x264"))))
    return "\n".join(md) + "\n", results


def make_input(name, p, clips=()):
    """Synthesise one of the input files with ffmpeg: `p` gives the path of a name.

    `INPUT_FROM` says which other ones it is made from. The encoder of some is not in every ffmpeg
    build: these are left out without it, and so are their jobs.
    """
    mk = lambda *a: sh([FF, "-v", "error", "-y", *a, p(name)])
    try_mk = lambda *a: sh([FF, "-v", "error", "-y", *a, p(name)], check=False)
    lavfi = lambda src: ("-f", "lavfi", "-i", src)
    # 5.1 broadcast-style audio
    pan = "pan=5.1|FL=FL|FR=FR|FC=0.5*FL+0.5*FR|LFE=0.1*FL|BL=0.7*FR|BR=0.7*FL"
    music, video, yuv = ("-i", p("music.wav")), ("-i", p("v1080.y4m")), ("-pix_fmt", "yuv420p")
    if name == "music.wav":
        # 5 minutes of stereo "music-like" audio: tones + pink noise (48 kHz, the rate of the noise)
        mk(*lavfi("sine=f=220:d=300"), *lavfi("sine=f=3520:d=300"), *lavfi("anoisesrc=d=300:c=pink:a=0.25:seed=7"), "-filter_complex",
           "[0][2]amix=inputs=2:normalize=0[l];[1][2]amix=inputs=2:normalize=0[r];[l][r]amerge,volume=0.6", "-c:a", "pcm_s16le")
    elif name == "music44.wav":
        # (up to 0.7.0 the resampling job read the 48 kHz file and so measured a copy)
        mk(*music, "-ar", "44100", "-c:a", "pcm_s16le")
    elif name == "music.m4a":
        mk(*music, "-c:a", "aac", "-b:a", "128k")
    elif name == "music.mp3":
        mk(*music, "-c:a", "libmp3lame", "-b:a", "192k")
    elif name == "music.flac":
        mk(*music, "-c:a", "flac")
    elif name == "music51.ac3":
        mk(*music, "-af", pan, "-c:a", "ac3", "-b:a", "448k")
    elif name == "music51.eac3":
        mk(*music, "-af", pan, "-c:a", "eac3", "-b:a", "384k")
    elif name == "music.opus":
        try_mk(*music, "-c:a", "libopus", "-b:a", "128k")
    elif name == "music51.opus":
        try_mk(*music, "-af", pan, "-c:a", "libopus", "-b:a", "320k", "-mapping_family", "1")
    elif name == "music.ogg":
        try_mk(*music, "-c:a", "libvorbis", "-b:a", "160k")
    elif name == "music51.ogg":
        try_mk(*music, "-af", pan, "-c:a", "libvorbis", "-b:a", "384k")
    elif name == "music_he.m4a":
        try_mk(*music, "-c:a", "aac_at", "-profile:a", "4", "-b:a", "64k")
    elif name == "music_hev2.m4a":
        try_mk(*music, "-c:a", "aac_at", "-profile:a", "28", "-b:a", "32k")
    elif name == "v1080.y4m":
        # 1080p, 10 s, mixed synthetic content
        mk(*lavfi("testsrc2=s=1920x1080:r=30:d=10"), *yuv)
    elif name == "h264.mp4":
        # H.264 + AAC, 60 s 1080p (falls back to the hardware encoder)
        av = (*lavfi("testsrc2=s=1920x1080:r=30:d=60"), *lavfi("sine=f=440:d=60"))
        x264 = ("-c:v", "libx264", "-preset", "veryfast", "-bf", "2", "-g", "60", *yuv, "-c:a", "aac", "-b:a", "128k")
        if try_mk(*av, *x264).returncode != 0:
            mk(*av, "-c:v", "h264_videotoolbox", "-b:v", "8M", "-c:a", "aac")
    elif name == "h264.mkv":
        mk("-i", p("h264.mp4"), "-c", "copy")
    elif name == "v720.y4m":
        mk(*lavfi("testsrc2=s=1280x720:r=30:d=3"), *yuv)
    elif name == "v720b.y4m":
        # (another picture for the filters with two inputs: a cross-fade of a clip with itself shows nothing)
        mk(*lavfi("testsrc=s=1280x720:r=30:d=3"), *yuv)
    elif name == "v720long.y4m":
        mk(*lavfi("testsrc2=s=1280x720:r=30:d=8"), *yuv)
    elif name == "av1.mp4":
        try_mk(*video, "-c:v", "libsvtav1", "-preset", "10", "-crf", "30")
    elif name in ("hevc8.mp4", "hevc10.mp4"):
        try_mk(*video, "-c:v", "libx265", "-preset", "fast", "-crf", "26", "-pix_fmt", "yuv420p" if name == "hevc8.mp4" else "yuv420p10le",
               "-x265-params", "log-level=error")
    elif name == "mjpeg.avi":
        mk(*video, "-frames:v", "60", "-c:v", "mjpeg", "-q:v", "3")
    elif name == "mpeg2.ts":
        mk(*video, "-c:v", "mpeg2video", "-b:v", "8M", "-bf", "2")
    elif name == "ffv1.mkv":
        mk(*video, "-c:v", "ffv1", "-coder", "rice")
    elif name == "ffv1r.mkv":
        mk(*video, "-c:v", "ffv1", "-coder", "range_def")
    elif name == "png_in":
        os.makedirs(p(name), exist_ok=True)
        sh([FF, "-v", "error", "-y", *video, "-frames:v", "30", os.path.join(p(name), "f_%03d.png")])
    elif name.endswith("-mpeg2.y4m"):
        # a camera clip as raw video, and from that as MPEG-2 by ffmpeg
        label = {"crowd": "crowd run 1080p50", "rush": "rush hour 1080p25"}[name.split("-")[0]] + ", CRF 23"
        mk("-i", next(path for l, path in clips if l == label), "-an", "-frames:v", "120")
    elif name.endswith("-mpeg2.ts"):
        mk("-stream_loop", "4", "-i", p(INPUT_FROM[name]), "-c:v", "mpeg2video", "-q:v", "4", "-bf", "2")
    elif name.endswith(("-mpeg4.avi", "-mpeg4q.avi")):
        # (the tag of most files there are; without the name of ffmpeg in it, both decode it as Xvid does)
        more = ["-flags", "+mv4+qpel", "-mpeg_quant", "1"] if name.endswith("q.avi") else ["-flags", "+mv4+bitexact", "-vtag", "XVID"]
        mk("-stream_loop", "4", "-i", p(INPUT_FROM[name]), "-c:v", "mpeg4", "-q:v", "4", "-bf", "2", *more)
    else:
        raise ValueError(name)


# Input files made from another one.
INPUT_FROM = {"h264.mkv": "h264.mp4", "crowd-mpeg2.ts": "crowd-mpeg2.y4m", "rush-mpeg2.ts": "rush-mpeg2.y4m"}
INPUT_FROM.update({"%s-mpeg4%s.avi" % (n, q): n + "-mpeg2.y4m" for n in ("crowd", "rush") for q in ("", "q")})
INPUT_FROM.update({"music" + n: "music.wav" for n in (
    "44.wav", ".m4a", ".mp3", ".flac", "51.ac3", "51.eac3", ".opus", "51.opus", ".ogg", "51.ogg", "_he.m4a", "_hev2.m4a")})
INPUT_FROM.update({n: "v1080.y4m" for n in (
    "av1.mp4", "hevc8.mp4", "hevc10.mp4", "mjpeg.avi", "mpeg2.ts", "ffv1.mkv", "ffv1r.mkv", "png_in")})


class Inputs:
    """The input files of a list of jobs: each is made for the first job that reads it and removed
    after the last one, so that the disk holds little more than what the running job needs."""

    def __init__(self, d, todo, clips, keep):
        self.d, self.clips, self.keep, self.made, self.peak = d, clips, keep, set(), 0
        self.todo = [self.names(j) for j in todo]

    def names(self, job):
        """The files of our own directory that a job reads."""
        paths = [job.args[i + 1] for i in range(len(job.args) - 1) if job.args[i] == "-i"] + ([job.ref] if job.ref else [])
        inside = [os.path.relpath(x, self.d).split(os.sep)[0] for x in paths if x.startswith(self.d + os.sep)]
        return list(dict.fromkeys(inside))

    def make(self, name):
        if name in self.made:
            return
        if name in INPUT_FROM:
            self.make(INPUT_FROM[name])
        make_input(name, lambda f: os.path.join(self.d, f), self.clips)
        self.made.add(name)

    def ready(self, job):
        """Make what the job reads; the name of a file that this ffmpeg cannot make, or None."""
        for n in self.names(job):
            self.make(n)
        self.measure()
        return next((n for n in self.names(job) if size(os.path.join(self.d, n)) == 0), None)

    def done(self, n):
        """Job number `n` is finished: remove its outputs and what no later job needs."""
        self.measure()
        if self.keep:
            return
        for tool in ("ffmpeg", "fffmpeg"):
            shutil.rmtree(os.path.join(self.d, "out_" + tool), ignore_errors=True)
        needed = set()
        for names in self.todo[n + 1:]:
            for x in names:
                # (with what the ones that are not there yet are made from)
                while x:
                    needed.add(x)
                    x = None if x in self.made else INPUT_FROM.get(x)
        for x in sorted(self.made - needed):
            path = os.path.join(self.d, x)
            _PROBED.pop(path, None)
            shutil.rmtree(path) if os.path.isdir(path) else os.path.exists(path) and os.remove(path)
            # (it stays in `made`: nothing asks for it again)

    def measure(self):
        total = sum(os.path.getsize(os.path.join(at, f)) for at, _, files in os.walk(self.d) for f in files)
        self.peak = max(self.peak, total)


def clip_takes(codec, label):
    """What a camera clip with this label is, from the table it is made by (for `Job.takes`)."""
    _, name, _, w, h, frames, times = next(c for c in CLIPS if label.startswith(c[1] + ","))
    return "%s %dx%d %s %df" % (codec, w, h, "yuv420p10le" if "10-bit" in label else "yuv420p", frames * times)


def jobs(d, clips=(), hevc=(), mpeg2=()):
    p = lambda f: os.path.join(d, f)
    J = []
    # What the files are, in the notation of `differs_from`
    pcm, pcm51 = "pcm_s16le 48000Hz 2ch 300s", "pcm_s16le 48000Hz 6ch 300s"
    yuv = lambda size, frames, pix="yuv420p": "rawvideo %s %s %df" % (size, pix, frames)
    hd, hd720 = "1920x1080", "1280x720"
    dither = "the noise that AC-3 asks for is random"
    mp4 = "h264 1920x1080 yuv420p 1800f + aac 44100Hz 1ch 60s"
    a = "Audio"
    J.append(Job("WAV → FLAC (5 min stereo)", ["-i", p("music.wav")], "o.flac", "lossless-audio", p("music.wav"), group=a,
                 takes=pcm, gives="flac 48000Hz 2ch 300s"))
    J.append(Job("WAV → ALAC (5 min stereo)", ["-i", p("music.wav"), "-c:a", "alac"], "o_alac.m4a", "lossless-audio", p("music.wav"), group=a,
                 takes=pcm, gives="alac 48000Hz 2ch 300s"))
    J.append(Job("WAV → AC-3 192k (5 min stereo)", ["-i", p("music.wav"), "-c:a", "ac3", "-b:a", "192k"], "o_ac3.ac3", "duration", group=a,
                 takes=pcm, gives="ac3 48000Hz 2ch 300s"))
    J.append(Job("WAV → MP2 192k (5 min stereo)", ["-i", p("music.wav"), "-c:a", "mp2", "-b:a", "192k"], "o_mp2.mp2", "duration", group=a,
                 takes=pcm, gives="mp2 48000Hz 2ch 300s"))
    J.append(Job("FLAC → WAV decode", ["-i", p("music.flac")], "o.wav", "lossless-audio", p("music.wav"), group=a,
                 takes="flac 48000Hz 2ch 300s", gives=pcm))
    J.append(Job("WAV 44.1k → 48k resample", ["-i", p("music44.wav"), "-ar", "48000"], "o48.wav", "audio-cross", group=a,
                 takes="pcm_s16le 44100Hz 2ch 300s", gives=pcm))
    J.append(Job("MP3 → WAV decode", ["-i", p("music.mp3")], "omp3.wav", "audio-cross", group=a,
                 takes="mp3 48000Hz 2ch 300s", gives=pcm))
    J.append(Job("WAV → AAC (m4a, 128k)", ["-i", p("music.wav"), "-b:a", "128k"], "o.m4a", "duration", group=a,
                 fff_args=["-c:a", "aac"], ff_args=["-c:a", "aac"],
                 takes=pcm, gives="aac 48000Hz 2ch 300s"))
    J.append(Job("WAV → AAC, Apple AudioToolbox both sides", ["-i", p("music.wav"), "-b:a", "128k"], "oat.m4a", "duration", group=a,
                 fff_args=["-c:a", "aac_at"], ff_args=["-c:a", "aac_at"],
                 takes=pcm, gives="aac 48000Hz 2ch 300s", system=True))
    J.append(Job("WAV → MP3 128k (rusty_mp3 vs libmp3lame)", ["-i", p("music.wav"), "-b:a", "128k"], "o.mp3", "duration", group=a,
                 takes=pcm, gives="mp3 48000Hz 2ch 300s"))
    J.append(Job("WAV → Opus 96k (opus-pure vs libopus)", ["-i", p("music.wav"), "-b:a", "96k"], "o.opus", "duration", group=a,
                 fff_args=["-c:a", "libopus"], ff_args=["-c:a", "libopus"],
                 takes=pcm, gives="opus 48000Hz 2ch 300s"))
    J.append(Job("AAC (m4a) → WAV decode", ["-i", p("music.m4a")], "oaac.wav", "audio-cross", group=a,
                 takes="aac 48000Hz 2ch 300s", gives=pcm))
    J.append(Job("atempo=1.25", ["-i", p("music.wav"), "-af", "atempo=1.25"], "otempo.wav", "audio-cross", group=a,
                 note="another algorithm than ffmpeg's", takes=pcm, gives="pcm_s16le 48000Hz 2ch 240s"))
    J.append(Job("loudnorm (EBU R128), 44.1 kHz out", ["-i", p("music.wav"), "-af", "loudnorm", "-ar", "44100"], "oln.wav", "audio-cross", group=a,
                 takes=pcm, gives="pcm_s16le 44100Hz 2ch 300s"))
    J.append(Job("EQ + compressor chain", ["-i", p("music.wav"), "-af", "highpass=f=80,equalizer=f=1000:t=q:w=1:g=3,acompressor"],
                 "oeq.wav", "audio-cross", group=a,
                 takes=pcm, gives=pcm))
    J.append(Job("AC-3 5.1 → WAV decode", ["-i", p("music51.ac3")], "oac3.wav", "audio-cross", group=a,
                 note=dither, takes="ac3 48000Hz 6ch 300s", gives=pcm51))
    J.append(Job("E-AC-3 5.1 → WAV decode", ["-i", p("music51.eac3")], "oeac3.wav", "audio-cross", group=a,
                 note=dither, takes="eac3 48000Hz 6ch 300s", gives=pcm51))
    J.append(Job("AC-3 5.1 → stereo 16 kHz WAV (speech-to-text style)", ["-i", p("music51.ac3"), "-ac", "2", "-ar", "16000"],
                 "oac3_16k.wav", "audio-cross", group=a,
                 note=dither, takes="ac3 48000Hz 6ch 300s", gives="pcm_s16le 16000Hz 2ch 300s"))
    for name, f in (("HE-AAC v1", "music_he.m4a"), ("HE-AAC v2", "music_hev2.m4a")):
        J.append(Job("%s (m4a) → WAV decode" % name, ["-i", p(f)], "o_" + f + ".wav", "audio-cross", group=a, ff_pre=["-c:a", "aac"],
                         takes="aac 48000Hz 2ch 300s", gives=pcm))
    for name, f in (("Opus", "music.opus"), ("Opus 5.1", "music51.opus"), ("Vorbis", "music.ogg"), ("Vorbis 5.1", "music51.ogg")):
        J.append(Job("%s → WAV decode" % name, ["-i", p(f)], "o_" + f + ".wav", "audio-cross", group=a,
                         takes="%s 48000Hz %dch 300s" % (name.split()[0].lower(), 6 if "5.1" in name else 2), gives=pcm51 if "5.1" in name else pcm))
    c = "Container"
    J.append(Job("MP4 → MKV remux (-c copy)", ["-i", p("h264.mp4"), "-c", "copy"], "o.mkv", "copy", p("h264.mp4"), group=c,
                 takes=mp4, gives=mp4))
    J.append(Job("MKV → MP4 remux (-c copy)", ["-i", p("h264.mkv"), "-c", "copy"], "o.mp4", "copy", p("h264.mp4"), group=c,
                 takes=mp4, gives=mp4))
    J.append(Job("two inputs → MKV remux (-c copy)", ["-i", p("h264.mp4"), "-i", p("h264.mkv"), "-map", "0:v", "-map", "1:a", "-c", "copy"],
                 "o2.mkv", "copy", p("h264.mp4"), group=c,
                 takes=[mp4, mp4], gives=mp4))
    J.append(Job("MP4 → MPEG-TS remux (-c copy)", ["-i", p("h264.mp4"), "-c", "copy"], "o.ts", "copy", p("h264.mp4"), group=c,
                 takes=mp4, gives=mp4))
    v = "Video"
    J.append(Job("H.264 decode → null, synthetic static pattern 1080p (all cores)", ["-i", p("h264.mp4"), "-an", "-f", "null"], "-", "same-frames", group=v,
                 fff_pre=["-hwaccel", "none"], ff_pre=["-hwaccel", "none"],
                 takes=mp4))
    J.append(Job("1080p → 720p bicubic scale (raw)", ["-i", p("v1080.y4m"), "-vf", "scale=1280:720"], "o720.y4m", "psnr-cross", group=v,
                 takes=yuv(hd, 300), gives=yuv(hd720, 300)))
    J.append(Job("1080p → 720p lanczos scale (raw)", ["-i", p("v1080.y4m"), "-vf", "scale=1280:720:flags=lanczos"], "o720l.y4m",
                 "psnr-cross", group=v,
                 takes=yuv(hd, 300), gives=yuv(hd720, 300)))
    J.append(Job("1080p → MJPEG (q=3)", ["-i", p("v1080.y4m"), "-c:v", "mjpeg", "-q:v", "3"], "o.mkv", "psnr", p("v1080.y4m"), group=v,
                 ff_args=["-pix_fmt", "yuvj420p"],
                 takes=yuv(hd, 300), gives="mjpeg 1920x1080 yuv420p 300f"))
    J.append(Job("1080p → FFV1 (lossless)", ["-i", p("v1080.y4m"), "-c:v", "ffv1"], "offv1.mkv", "lossless-video", p("v1080.y4m"), group=v,
                 takes=yuv(hd, 300), gives="ffv1 1920x1080 yuv420p 300f"))
    J.append(Job("1080p → FFV1, range coder", ["-i", p("v1080.y4m"), "-c:v", "ffv1", "-coder", "range_def"], "offv1r.mkv", "lossless-video",
                 p("v1080.y4m"), group=v,
                 takes=yuv(hd, 300), gives="ffv1 1920x1080 yuv420p 300f"))
    # (the software decoder on both sides, also where the default would be the hardware)
    for name, bits in (("hevc8.mp4", 8), ("hevc10.mp4", 10)):
        J.append(Job(f"H.265 1080p {bits}-bit decode → null", ["-i", p(name), "-an", "-f", "null"], "-", "same-frames", group=v,
                         fff_pre=["-c:v", "hevc"], ff_pre=["-c:v", "hevc"],
                         takes="hevc 1920x1080 %s 300f" % ("yuv420p" if bits == 8 else "yuv420p10le")))
    # (without the option fffmpeg takes the hardware decoder of a Mac that has one)
    J.append(Job("AV1 1080p decode → null", ["-i", p("av1.mp4"), "-an", "-f", "null"], "-", "same-frames", group=v,
                     fff_pre=["-hwaccel", "none"], ff_pre=["-hwaccel", "none"],
                     takes="av1 1920x1080 yuv420p 300f"))
    J.append(Job("FFV1 1080p decode → null", ["-i", p("ffv1.mkv"), "-f", "null"], "-", "lossless-input", p("v1080.y4m"), group=v,
                 takes="ffv1 1920x1080 yuv420p 300f"))
    J.append(Job("FFV1 1080p decode → null, range coder", ["-i", p("ffv1r.mkv"), "-f", "null"], "-", "lossless-input", p("v1080.y4m"),
                 group=v,
                 takes="ffv1 1920x1080 yuv420p 300f"))
    J.append(Job("MJPEG 1080p decode → raw", ["-i", p("mjpeg.avi"), "-pix_fmt", "yuv420p"], "omj.y4m", "psnr-cross", group=v,
                 takes="mjpeg 1920x1080 yuv420p 60f", gives=yuv(hd, 60)))
    J.append(Job("1080p → PNG sequence (30 frames)", ["-i", p("v1080.y4m"), "-frames:v", "30"], "png_out/f_%03d.png", "png", p("v1080.y4m"),
                 group=v,
                 note="it depends on the CPU and the version; ours is that of ffmpeg 8.1 on arm64",
                 takes=yuv(hd, 300), gives="png 1920x1080 rgb24 30f"))
    J.append(Job("PNG sequence decode → raw", ["-i", p("png_in/f_%03d.png"), "-pix_fmt", "yuv420p"], "opng.y4m", "psnr-cross", group=v,
                 takes="png 1920x1080 rgb24 30f", gives=yuv(hd, 30)))
    J.append(Job("eq + hue + unsharp filters (1080p)", ["-i", p("v1080.y4m"), "-vf", "eq=contrast=1.1:brightness=0.02,hue=s=1.2,unsharp"],
                 "ofx.y4m", "psnr-cross", group=v,
                 takes=yuv(hd, 300), gives=yuv(hd, 300)))
    J.append(Job("gblur sigma=3 (1080p)", ["-i", p("v1080.y4m"), "-vf", "gblur=sigma=3"], "oblur.y4m", "psnr-cross", group=v,
                 note="ffmpeg's vector code for AVX2 and SSE4.1 rounds single samples in another way; ours equals its portable code",
                 takes=yuv(hd, 300), gives=yuv(hd, 300)))
    J.append(Job("H.264 → H.264 720p + AAC (hardware)", ["-i", p("h264.mp4"), "-vf", "scale=1280:720", "-b:v", "4M", "-c:a", "aac", "-b:a", "128k"],
                 "ohw.mp4", "psnr-scaled", p("h264.mp4"), group=v, fff_args=["-c:v", "h264_videotoolbox"], ff_args=["-c:v", "h264_videotoolbox"],
                 takes=mp4, gives="h264 1280x720 yuv420p 1800f + aac 44100Hz 1ch 60s", system=True))
    J.append(Job("H.264 → HEVC 1080p (hardware)", ["-i", p("h264.mp4"), "-b:v", "5M", "-an"], "ohevc.mp4", "psnr", p("h264.mp4"), group=v,
                 fff_args=["-c:v", "hevc_videotoolbox"], ff_args=["-c:v", "hevc_videotoolbox"],
                 takes=mp4, gives="hevc 1920x1080 yuv420p 1800f", system=True))
    J.append(Job("H.264 decode → null, synthetic static pattern 1080p (one thread)", ["-i", p("h264.mp4"), "-an", "-f", "null"], "-", "same-frames", group=v,
                 fff_pre=["-hwaccel", "none", "-threads", "1"], ff_pre=["-hwaccel", "none", "-threads", "1"],
                 takes=mp4))
    for label, path in clips:
        for threads, opts in (("one thread", ["-threads", "1"]), ("all cores", [])):
            pre = ["-hwaccel", "none", *opts]
            J.append(Job("H.264 decode → null, camera: %s (%s)" % (label, threads), ["-i", path, "-an", "-f", "null"], "-", "same-frames",
                         group=v, fff_pre=pre, ff_pre=pre,
                         takes=clip_takes("h264", label)))
    for label, path in hevc:
        for threads, opts in (("one thread", ["-threads", "1"]), ("all cores", [])):
            pre = ["-c:v", "hevc", *opts]
            J.append(Job("H.265 decode → null, camera: %s (%s)" % (label, threads), ["-i", path, "-an", "-f", "null"], "-", "same-frames",
                         group=v, fff_pre=pre, ff_pre=pre,
                         takes=clip_takes("hevc", label)))
    J.append(Job("MPEG-2 1080p decode → null", ["-i", p("mpeg2.ts"), "-an", "-f", "null"], "-", "same-frames", group=v,
                 takes="mpeg2video 1920x1080 yuv420p 300f"))
    J.append(Job("1080p → MPEG-2 (8 Mbit/s, 2 B pictures)", ["-i", p("v1080.y4m"), "-c:v", "mpeg2video", "-b:v", "8M", "-bf", "2"], "om2.ts",
                 "psnr", p("v1080.y4m"), group=v,
                 takes=yuv(hd, 300), gives="mpeg2video 1920x1080 yuv420p 300f"))
    for label, raw, coded in mpeg2:
        for threads, opts in (("one thread", ["-threads", "1"]), ("all cores", [])):
            J.append(Job("MPEG-2 decode → null, camera: %s (%s)" % (label, threads), ["-i", coded, "-an", "-f", "null"], "-", "same-frames",
                         group=v, fff_pre=opts, ff_pre=opts,
                         takes="mpeg2video 1920x1080 yuv420p 600f"))
            J.append(Job("→ MPEG-2 q=4, camera: %s (%s)" % (label, threads),
                         ["-i", raw, "-c:v", "mpeg2video", "-q:v", "4", "-bf", "2", *opts], "om2c.ts", "psnr", raw, group=v,
                         takes=yuv(hd, 120), gives="mpeg2video 1920x1080 yuv420p 120f"))
            for kind, ending in (("XVID", "-mpeg4.avi"), ("quarter samples", "-mpeg4q.avi")):
                J.append(Job("MPEG-4 part 2 decode → null, camera: %s, %s (%s)" % (label, kind, threads),
                             ["-i", coded.replace("-mpeg2.ts", ending), "-an", "-f", "null"], "-", "same-frames",
                             group=v, fff_pre=opts, ff_pre=opts, takes="mpeg4 1920x1080 yuv420p 600f"))
    J.append(Job("1080p → H.264 software (OpenH264 vs libx264 veryfast)", ["-i", p("v1080.y4m"), "-b:v", "4M"], "osw.mp4", "psnr",
                 p("v1080.y4m"), group=v, fff_args=["-c:v", "libopenh264"], ff_args=["-c:v", "libx264", "-preset", "veryfast"],
                 takes=yuv(hd, 300), gives="h264 1920x1080 yuv420p 300f"))
    for preset in ("veryfast", "medium"):
        J.append(Job("1080p → H.264, native encoder vs libx264 (%s, CRF 23)" % preset,
                     ["-i", p("v1080.y4m"), "-preset", preset, "-crf", "23"], "onat_%s.mp4" % preset, "psnr", p("v1080.y4m"), group=v,
                     fff_args=["-c:v", "libfffh264"], ff_args=["-c:v", "libx264"],
                     takes=yuv(hd, 300), gives="h264 1920x1080 yuv420p 300f"))
    J.append(Job("720p 8 s → AV1 (SVT-AV1 preset 10 on both sides)", ["-i", p("v720long.y4m"), "-crf", "35"], "oav1.mkv", "psnr", p("v720long.y4m"),
                 group=v, fff_args=["-c:v", "libsvtav1", "-preset", "10"], ff_args=["-c:v", "libsvtav1", "-preset", "10"],
                 takes=yuv(hd720, 240), gives="av1 1280x720 yuv420p 240f"))
    J.append(Job("720p 8 s → AV1, fffmpeg with -chunks auto", ["-i", p("v720long.y4m"), "-crf", "35"], "oav1c.mkv", "psnr", p("v720long.y4m"), group=v,
                 fff_args=["-c:v", "libsvtav1", "-preset", "10", "-chunks", "auto"], ff_args=["-c:v", "libsvtav1", "-preset", "10"],
                 takes=yuv(hd720, 240), gives="av1 1280x720 yuv420p 240f"))
    J.append(Job("720p → 1080p bicubic upscale (raw)", ["-i", p("v720.y4m"), "-vf", "scale=1920:1080"], "oup.y4m", "psnr-cross", group=v,
                 takes=yuv(hd720, 90), gives=yuv(hd, 90)))
    J.append(Job("720p → GIF (fps=10, 480 wide, 3 s)", ["-i", p("v720.y4m"), "-vf", "fps=10,scale=480:-2"], "o.gif", "psnr-cross", group=v,
                 takes=yuv(hd720, 90), gives="gif 480x270 bgra 30f"))
    J.append(Job("hstack + crop + hflip (complex graph, 720p)",
                 ["-i", p("v720.y4m"), "-i", p("v720b.y4m"), "-filter_complex", "[0:v][1:v]hstack[s];[s]crop=1280:720:640:0,hflip"], "ocx.y4m",
                 "psnr-cross", group=v,
                 takes=[yuv(hd720, 90)] * 2, gives=yuv(hd720, 90)))
    for name, graph in [("overlay of two clips (720p)", "[0:v][1:v]overlay=16:16"), ("blend of two clips (720p)", "[0:v][1:v]blend=all_mode=screen"),
                        ("xfade of two clips (720p)", "[0:v][1:v]xfade=duration=2:offset=0")]:
        J.append(Job(name, ["-i", p("v720.y4m"), "-i", p("v720b.y4m"), "-filter_complex", graph], "otwo.y4m", "psnr-cross", group=v,
                     takes=[yuv(hd720, 90)] * 2, gives=yuv(hd720, 90, "yuv444p" if "xfade" in name else "yuv420p")))
    J.append(Job("thumbnail: seek 30 s → 1 JPEG", ["-ss", "30", "-i", p("h264.mp4"), "-frames:v", "1"], "thumb.jpg", "psnr-cross", group=v,
                 ff_args=["-update", "1"],
                 takes=mp4, gives="mjpeg 1920x1080 yuv420p 1f"))
    return [x for job in J for x in with_twin(job)]


def with_twin(job):
    """A job that writes raw video, and the same work without a file.

    Raw video is hundreds of megabytes, so that much of the time is the disk's: the second row
    is the time of the codecs and filters alone.
    """
    if not job.out.endswith(".y4m"):
        return [job]
    twin = Job(job.name + ", no file (-f null)", [*job.args, "-f", "null"], "-", "pictures", job.ref, job.note, job.fff_args, job.ff_args,
               job.group, job.fff_pre, job.ff_pre, job.takes, job.gives, job.system)
    job.name += ", to a file"
    return [job, twin]


def pictures_of(job, tool, cmd):
    """The pictures that a job without a file makes: a list of (bytes, checksum)."""
    r = sh([cmd[0], "-hide_banner", "-v", "error", "-nostats", *cmd[1:-3], "-f", "framecrc", "-"])
    rows = [l.split(",") for l in r.stdout.decode().splitlines() if l and not l.startswith("#")]
    return [(int(x[4]), x[5].strip()) for x in rows]


def run_job(job, d, runs):
    res = {"name": job.name, "group": job.group, "twin": job.verify == "pictures"}
    miss = missing_codec(job)
    if miss:
        res.update({"ffmpeg": None, "fffmpeg": None, "skipped": miss, "check": SKIPPED})
        return res
    outs, cmds = {}, {}
    for tool, exe, extra, pre in (("ffmpeg", FF, job.ff_args, job.ff_pre), ("fffmpeg", FFF, job.fff_args, job.fff_pre)):
        sub = os.path.join(d, "out_" + tool)
        os.makedirs(sub, exist_ok=True)
        out = job.out if job.out == "-" else os.path.join(sub, job.out)
        if job.out != "-":
            os.makedirs(os.path.dirname(out), exist_ok=True)
        cmds[tool] = [exe, "-hide_banner", "-v", "error", "-nostats", "-y", *(pre or []), *job.args, *(extra or []), out]
        outs[tool] = out
    # Before any time is taken: is this the job that the label names?
    wrong = wrong_inputs(job)
    for tool in cmds:
        wrong += wrong_codecs(job, tool, [cmds[tool][0], *cmds[tool][6:]])
    compared = ""
    if job.verify == "pictures" and not wrong:
        try:
            a, b = (pictures_of(job, t, [cmds[t][0], *cmds[t][6:]]) for t in ("ffmpeg", "fffmpeg"))
            _, wh, pix, frames = job.gives.split()
            w, h = map(int, wh.split("x"))
            want = [w * h * {"yuv420p": 3, "yuv444p": 6}[pix] // 2] * int(frames[:-1])
            wrong += ["%s makes %d pictures of %s bytes, not %s" % (t, len(x), "/".join(sorted({str(n) for n, _ in x})), job.gives)
                      for t, x in (("ffmpeg", a), ("fffmpeg", b)) if [n for n, _ in x] != want]
            compared = "pictures identical to ffmpeg's ✓" if a == b else "pictures as in the row above"
        except RuntimeError:
            pass  # reported by the measurement
    if wrong:
        res.update({"ffmpeg": None, "fffmpeg": None, "wrong": wrong, "check": "WRONG JOB ✗: " + "; ".join(wrong)})
        return res
    best = {"ffmpeg": None, "fffmpeg": None}
    errs = {}
    # Alternate the two tools run by run, so background load hits both alike.
    for _ in range(runs):
        for tool in ("ffmpeg", "fffmpeg"):
            if tool in errs:
                continue
            # Writing over the file of the last run waits until the disk has it all: that would
            # be a measurement of the disk (0.5 s for 120 MB that take 0.07 s otherwise).
            if os.path.isfile(outs[tool]):
                os.remove(outs[tool])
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
    if res["ffmpeg"] and res["fffmpeg"]:
        wrong = wrong_outputs(job, outs, {t: res[t]["size"] for t in outs})
        for tool in outs:
            wrong += more_threads(job.name, tool, res[tool]["wall"], res[tool]["cpu"])
        if wrong:
            res.update({"ffmpeg": None, "fffmpeg": None, "wrong": wrong, "check": "WRONG JOB ✗: " + "; ".join(wrong)})
            return res
    # ---- verification ----
    check = compared
    try:
        a, b = outs["ffmpeg"], outs["fffmpeg"]
        if res.get("fffmpeg") and job.verify == "lossless-audio":
            check = "bit-exact ✓" if md5_decoded(b, ["-c:a", "pcm_s16le"]) == md5_decoded(job.ref, ["-c:a", "pcm_s16le"]) else "MISMATCH ✗"
        elif res.get("fffmpeg") and job.verify == "lossless-video":
            # (frames only: Matroska rounds the times, which would misalign a PSNR)
            check = "bit-exact ✓" if md5_decoded(b, ["-map", "0:v"]) == md5_decoded(job.ref, ["-map", "0:v"]) else "MISMATCH ✗"
        elif res.get("fffmpeg") and job.verify == "lossless-input":
            # fffmpeg decodes the input to the frames of the original
            same = md5_decoded(job.args[1], ["-map", "0:v"], FFF, job.fff_pre) == md5_decoded(job.ref, ["-map", "0:v"])
            check = "bit-exact ✓" if same else "MISMATCH ✗"
        elif res.get("fffmpeg") and job.verify == "same-frames":
            args = ["-map", "0:v", "-fps_mode", "passthrough"]
            # (with the decoders and threads that were timed)
            ref, got = md5_decoded(job.args[1], args, FF, job.ff_pre), md5_decoded(job.args[1], args, FFF, job.fff_pre)
            check = "frames identical ✓" if ref == got else "MISMATCH ✗"
        elif res.get("fffmpeg") and job.verify == "copy":
            same = md5_decoded(b, ["-map", "0", "-c", "copy"]) == md5_decoded(a, ["-map", "0", "-c", "copy"]) if res.get("ffmpeg") else False
            dec = md5_decoded(b, ["-map", "0:v"]) == md5_decoded(job.ref, ["-map", "0:v"])
            check = "decodes identically ✓" if dec else "MISMATCH ✗"
            if same:
                check = "packets identical ✓"
        elif res.get("fffmpeg") and job.verify == "psnr":
            full = lambda f: streams_of(f)[0].get("range") == "pc" and input_streams(job.ref)[0].get("range") != "pc"
            pa = psnr(job.ref, a, full_range=full(a)) if res.get("ffmpeg") else "?"
            check = "PSNR %s dB (ffmpeg %s dB)" % (psnr(job.ref, b, full_range=full(b)), pa)
        elif res.get("fffmpeg") and res.get("ffmpeg") and job.verify == "psnr-cross":
            db = psnr(a, b)
            check = "pictures identical to ffmpeg's ✓" if db == "inf" else "PSNR vs ffmpeg output: %s dB" % db
        elif res.get("fffmpeg") and res.get("ffmpeg") and job.verify == "audio-cross":
            db = audio_difference(a, b)
            if db is None:
                check = "not compared (ffmpeg without asdr)"
            elif db == float("inf"):
                check = "samples identical to ffmpeg's ✓"
            else:
                check = "%.0f dB signal to difference from ffmpeg's output" % db
        elif res.get("fffmpeg") and job.verify == "psnr-scaled":
            to = streams_of(b)[0]["size"].replace("x", ":")
            check = "PSNR %s dB (ffmpeg %s dB) against the scaled input" % (
                psnr(job.ref, b, to), psnr(job.ref, a, to) if res.get("ffmpeg") else "?")
        elif res.get("fffmpeg") and job.verify == "png":
            ok = md5_decoded(b, ["-pix_fmt", "rgb24"]) == md5_decoded(job.ref, ["-frames:v", "30", "-pix_fmt", "rgb24"])
            check = "pixel-exact ✓" if ok else "differs from ffmpeg's RGB conversion"
        elif res.get("fffmpeg") and job.verify == "duration":
            def dur(f):
                r = sh([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f], check=False)
                return r.stdout.decode().strip()
            clean = sh([FF, "-v", "error", "-i", b, "-f", "null", "-"], check=False)
            okc = clean.returncode == 0 and not clean.stderr.strip()
            check = "valid ✓, quality not compared (%.2f s%s)" % (float(dur(b) or 0), "" if not res.get("ffmpeg") else ", ffmpeg %.2f s" % float(dur(a) or 0))
            if not okc:
                check = "ffmpeg reports errors ✗"
    except Exception as e:  # verification is best effort
        check = "verify failed: %s" % str(e).splitlines()[0][:80]
    # (the note is the reason for a difference)
    res["check"] = check + (" (%s)" % job.note if job.note and check and "✓" not in check else "")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--clips", default=os.path.join(os.path.expanduser("~"), ".cache", "fffmpeg-bench"),
                    help="where the encoded camera clips are kept; empty = leave out the jobs that need them")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--note", default="", help="extra line for the report header (e.g. machine conditions)")
    ap.add_argument("--encoder", action="store_true",
                    help="time the presets of the native H.264 encoder instead; --only then takes preset names")
    ap.add_argument("--audit", action="store_true",
                    help="run every job once, only to see that it does what its label says; exit code 1 if one does not")
    ap.add_argument("--pix-fmt", default="yuv420p", help="the pictures for --encoder, e.g. yuv420p10le")
    a = ap.parse_args()
    if a.audit:
        a.runs = 1
    if not os.path.exists(FFF):
        sys.exit("fffmpeg binary not found at %s (cargo build --release)" % FFF)
    # (stopped from outside it cleans up, too)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    d = tempfile.mkdtemp(prefix="fffbench-")
    try:
        if a.encoder:
            text, results = encoder_table(a, d)
            for path, data in ((a.out, text), (a.json, json.dumps(results, indent=1))):
                if path:
                    with open(path, "w") as fh:
                        fh.write(data)
            print(text)
            return
        free = shutil.disk_usage(d).free
        if free < 4 << 30:
            sys.exit("less than 4 GiB free in %s (TMPDIR), the files of a job need up to 3" % d)
        print("working in %s, files are removed as soon as no job needs them" % d, file=sys.stderr)
        results = []
        chosen = lambda js: [j for j in js if not a.only or a.only.lower() in j.name.lower()]
        # (fetched only when a selected job uses them)
        wanted = lambda *clips: a.clips and any("camera" in j.name for j in chosen(jobs(d, *clips)))
        hevc, mpeg2 = wanted((), camera_hevc(None, files=False)), wanted((), (), camera_mpeg2(d))
        clips = camera_clips(a.clips) if hevc or mpeg2 or wanted(camera_labels()) else ()
        there = {l for l, _ in clips}
        mpeg2 = [m for m in camera_mpeg2(d) if m[0] + ", CRF 23" in there] if mpeg2 else ()
        todo = chosen(jobs(d, clips, camera_hevc(a.clips) if hevc else (), mpeg2))
        inputs = Inputs(d, todo, clips, a.keep)
        for n, job in enumerate(todo):
            missing = inputs.ready(job)
            if missing:
                print("%-40s left out: this ffmpeg cannot make %s" % (job.name, missing), file=sys.stderr)
                inputs.done(n)
                continue
            r = run_job(job, d, a.runs)
            results.append(r)
            inputs.done(n)
            if a.json:
                # (after every job: an interrupted run is not lost)
                with open(a.json, "w") as fh:
                    json.dump(results, fh, indent=1)
            f, g = r.get("ffmpeg"), r.get("fffmpeg")
            if r.get("wrong"):
                print("%-40s %s" % (r["name"], r["check"]), file=sys.stderr)
                continue
            if r.get("skipped"):
                print("%-40s %s (%s)" % (r["name"], SKIPPED, r["skipped"]), file=sys.stderr)
                continue
            line = "%-40s ffmpeg %8s  fffmpeg %8s  %s  %s" % (
                r["name"], "%.3fs" % f["wall"] if f else "FAIL", "%.3fs" % g["wall"] if g else "FAIL",
                "%.2fx" % (f["wall"] / g["wall"]) if f and g else "-", r["check"])
            print(line, file=sys.stderr)
            if not g:
                print("    fffmpeg error:", r.get("fffmpeg_err"), file=sys.stderr)
        print("at most %.2f GB on the disk at a time" % (inputs.peak / 1e9), file=sys.stderr)
        ffv = sh([FF, "-version"]).stdout.decode().splitlines()[0]
        fffv = sh([FFF, "-version"]).stdout.decode().splitlines()[0]
        cpu = cpu_model()
        simd = cpu_simd()
        md = ["# Benchmarks: fffmpeg vs ffmpeg", "",
              "Generated by `scripts/bench.py` (best wall-clock time of %d runs; CPU = user+sys seconds of that run)." % a.runs, "",
              "* Machine: %s, %d logical cores, %s %s" % (cpu, os.cpu_count(), platform.system(), platform.release()),
              ] + (["* CPU SIMD extensions: %s" % simd] if simd else []) + [
              "* `%s`" % fffv, "* `%s`" % ffv] + (["* Note: " + a.note] if a.note else []) + ["",
              "Speed-up > 1 means fffmpeg finished sooner. The *check* column is measured with ffmpeg as the referee.", ""]
        # ---- summary ----
        import math
        skipped = [r for r in results if r.get("skipped")]
        wrong = [r for r in results if r.get("wrong")]
        ran = [r for r in results if not r.get("skipped") and not r.get("wrong") and not r["twin"]]
        # (the second row of a job that writes raw video would count its work twice)
        ratio = lambda rows: [(r, r["ffmpeg"]["wall"] / r["fffmpeg"]["wall"]) for r in rows]
        measured = [r for r in results if r.get("ffmpeg") and r.get("fffmpeg")]
        both, twins = [r for r in measured if not r["twin"]], ratio(r for r in measured if r["twin"])
        ratios = ratio(both)
        geo = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")
        faster = [x for x in ratios if x[1] >= 1.10]
        slower = [x for x in ratios if x[1] <= 0.90]
        even = [x for x in ratios if 0.90 < x[1] < 1.10]
        md += ["## Summary", "",
               "* %d jobs ran with both tools; %d failed in fffmpeg, %d failed in ffmpeg." % (
                   len(both), sum(1 for r in ran if not r.get("fffmpeg")), sum(1 for r in ran if not r.get("ffmpeg"))),
               "* fffmpeg was at least 10 %% faster in **%d**, within ±10 %% in **%d**, and at least 10 %% slower in **%d**." % (
                   len(faster), len(even), len(slower)),
               "* Geometric mean of the speed-up over all jobs: **%.2f×**." % geo([x[1] for x in ratios])]
        if twins:
            files = [x[1] for x in ratios if x[0]["name"].endswith(", to a file")]
            md.append("* %d more rows repeat a job that writes raw video without its file (`-f null`): %.2f×, with the file %.2f×. "
                      "The other figures of this summary leave them out." % (len(twins), geo([x[1] for x in twins]), geo(files)))
        if wrong:
            md.append("* **%d jobs do not do what their label says** and are left out of all figures: %s." % (
                len(wrong), "; ".join(r["name"] for r in wrong)))
        if skipped:
            md.append("* %d jobs were skipped because a codec they name is not available on this platform: %s." % (
                len(skipped), "; ".join("%s (%s)" % (r["name"], r["skipped"]) for r in skipped)))
        for g in dict.fromkeys(r["group"] for r in ran):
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
            if r.get("skipped") or r.get("wrong"):
                md.append("| %s | – | – | – | – | – | %s |" % (r["name"], r["check"].replace("|", "/")))
                continue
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
        if a.audit and any(r.get("wrong") or not r.get("skipped") and not (r.get("ffmpeg") and r.get("fffmpeg")) for r in results):
            sys.exit(1)
    finally:
        if not a.keep:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
