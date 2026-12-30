#!/usr/bin/env python3
"""Drop-in compatibility check: runs a corpus of real-world ffmpeg / ffprobe command
lines with both the system ffmpeg (the oracle) and fffmpeg, and compares the results.

    python3 scripts/compat.py                      # whole corpus
    python3 scripts/compat.py -k thumb -k gif      # cases whose id contains a word
    python3 scripts/compat.py --category probe -v  # one category, print the differences
    python3 scripts/compat.py --check              # exit 1 on failures not listed in
                                                   # tests/compat/known_failures.txt
    python3 scripts/compat.py --check --no-x264    # the same for a build without libx264

Every case is a small shell script (tests/compat/corpus*.txt). It is run twice, in two
empty directories, with a PATH on which `ffmpeg` / `ffprobe` are once the real tools and
once symlinks to fffmpeg / fffprobe: exactly what a project does that swaps the binaries.
Input media are generated once with the real ffmpeg (tests/compat/make_inputs.sh) and are
visible as $IN.

Checks (the words after the case id in the corpus):

    (always)        both runs succeed or both fail; the exit status is compared too
    exact:FILE      same stream layout per ffprobe, and the real ffmpeg decodes both files
                    to identical video frames and audio samples
    near:FILE[:dB]  same layout; video PSNR against the oracle's file >= dB (default 45);
                    audio: the same number of samples, each within 4 steps of 16 bit
                    (two decoders or two scalers that round differently)
    lossy:FILE[:dB] same layout; video PSNR against the oracle's file >= dB (default 30);
                    audio mean level within 1.5 dB and length within 2400 samples
    probe:FILE      same stream layout only (codec, size, rates, duration, frame count,
                    dispositions, tags)
    bytes:FILE      identical bytes            text:FILE   identical text
    pcm:FILE:FMT[:TOL]  raw samples (s16le, f32le, s32le): same count, at most TOL (1) steps of
                    16 bit apart (output of a lossy decoder)
    wav:FILE[:TOL]  same fmt chunk, samples (16 bit, at most TOL steps apart; default: identical)
                    and size fields; the tool's name in LIST is free
    stdout          identical standard output  stdout:json same JSON document
    stdout:num      same tokens, numbers within 1 %
    stderr:REGEX    the matches of REGEX on standard error are the same (numbers within 1 %)
    files           the same set of files is produced
    smoke           the oracle build cannot run this (missing filter); fffmpeg must succeed
    +ts +bitrate +nopkts +nodur +tags ...   modifiers, see CHECK_FLAGS below
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "tests", "compat")
KNOWN = os.path.join(ROOT, "tests", "compat", "known_failures.txt")
KNOWN_NO_X264 = os.path.join(ROOT, "tests", "compat", "known_failures_no_x264.txt")
MAKE_INPUTS = os.path.join(ROOT, "tests", "compat", "make_inputs.sh")

# Modifiers that may follow the checks of a case.
CHECK_FLAGS = {
    "+nodur": "do not compare durations",
    "+nopkts": "do not compare packet counts",
    "+notags": "do not compare tags",
    "+nodisp": "do not compare dispositions",
    "+bitrate": "also require the overall bit rate within 35 %",
    "+anyrc": "only success/failure is compared, not the exit status",
    "+nolevel": "do not compare audio loudness (lossy)",
    "+noprobe": "skip the layout comparison of exact:/lossy:",
    "+dur1": "allow one second of duration difference",
    "+majority": "ffmpeg's result varies from run to run (threads): on a difference take the one that more than half of 7 runs give",
    "+srcdiff": "the source pattern is not ffmpeg's (testsrc...): layout only",
}

LOSSY_AUDIO = {"aac", "mp3", "opus", "vorbis", "ac3", "eac3", "mp2", "wmav2"}


class Case:
    def __init__(self, cid, cat, checks, line):
        self.id, self.cat, self.checks, self.script, self.line = cid, cat, checks, "", line


def load_corpus(directory):
    """All tests/compat/corpus*.txt files, in name order."""
    cases = []
    for name in sorted(os.listdir(directory)):
        if name.startswith("corpus") and name.endswith(".txt"):
            cases += load_corpus_file(os.path.join(directory, name))
    ids = [c.id for c in cases]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        sys.exit(f"duplicate case ids: {sorted(dup)}")
    return cases


def load_corpus_file(path):
    cases, cur = [], None
    for n, raw in enumerate(open(path, encoding="utf-8"), 1):
        line = raw.rstrip("\n")
        if line.startswith("@"):
            head, sep, rx = line[1:].partition(" stderr:")
            parts = head.split()
            cid, cat = parts[0], parts[1].strip("[]")
            # a stderr: regular expression runs to the end of the line (it may hold spaces)
            cur = Case(cid, cat, parts[2:] + (["stderr:" + rx] if sep else []), n)
            cases.append(cur)
        elif line.startswith("#") and (cur is None or not cur.script):
            continue
        elif not line.strip():
            cur = None
        elif cur is not None:
            cur.script += line + "\n"
    return cases


def sh(cmd, cwd=None, env=None, timeout=120, stdin=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout, stdin=stdin or subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return -999, e.stdout or b"", (e.stderr or b"") + b"\n[compat] TIMEOUT"


class Tools:
    def __init__(self, args):
        self.ffmpeg = shutil.which("ffmpeg")
        self.ffprobe = shutil.which("ffprobe")
        self.fffmpeg = os.path.abspath(args.fffmpeg)
        self.fffprobe = os.path.join(os.path.dirname(self.fffmpeg), "fffprobe")


# For cases with a client and a server: waits, without connecting, until somebody listens.
WAIT_LISTEN = r"""#!/bin/bash
# wait_listen PORT [udp]
port=$1; proto=${2:-tcp}
for _ in $(seq 600); do
  if [ -r /proc/net/$proto ]; then
    [ $proto = tcp ] && state=0A || state=07
    awk -v p="$(printf ':%04X' "$port")" -v s=$state 'substr($2, 9) == p && $4 == s {f=1} END {exit !f}' \
      /proc/net/$proto && exit 0
  else
    # (macOS; netstat -p prints nothing there when Python has started it)
    [ $proto = tcp ] && only=(-iTCP:$port -sTCP:LISTEN) || only=(-iUDP:$port)
    lsof -nP "${only[@]}" > /dev/null 2>&1 && exit 0
  fi
  sleep 0.1
done
echo "[compat] nobody listens on port $port" >&2
exit 1
"""


def run_case(case, tool, work, indir, shim, timeout):
    d = os.path.join(work, tool, case.id)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    env = dict(os.environ)
    env["PATH"] = shim + os.pathsep + env["PATH"]
    env["IN"] = os.path.relpath(indir, d)
    env["AV_LOG_FORCE_NOCOLOR"] = "1"
    env["LC_ALL"] = "C"
    env.pop("FFREPORT", None)
    t = time.time()
    rc, out, err = sh(["bash", "-c", case.script], cwd=d, env=env, timeout=timeout)
    return {"dir": d, "rc": rc, "out": out, "err": err, "secs": time.time() - t}


def fingerprint(run):
    """What a run gave: exit status, standard output and every file."""
    h = hashlib.md5(f"{run['rc']}".encode() + run["out"])
    for top, dirs, names in os.walk(run["dir"]):
        dirs.sort()
        for n in sorted(names):
            h.update(n.encode())
            with open(os.path.join(top, n), "rb") as f:
                h.update(hashlib.md5(f.read()).digest())
    return h.hexdigest()


def majority_run(first, again, runs=5):
    """The result that more than half of `runs` runs of ffmpeg agree on (`first` is one of them), and how
    many did; None without such a majority. `again` makes a run in the same directory as `first`."""
    place = first["dir"]
    kept, votes = {}, {}
    run = first
    try:
        for n in range(runs):
            run = run or again()
            fp = fingerprint(run)
            votes[fp] = votes.get(fp, 0) + 1
            if fp not in kept:
                aside = f"{place}~{n}"
                shutil.rmtree(aside, ignore_errors=True)
                os.rename(place, aside)
                kept[fp] = (run, aside)
            run = None
        fp = max(votes, key=votes.get)
        best, aside = kept[fp]
        shutil.rmtree(place, ignore_errors=True)
        os.rename(aside, place)
        return (best, votes[fp]) if votes[fp] * 2 > runs else (None, votes[fp])
    finally:
        for _, aside in kept.values():
            shutil.rmtree(aside, ignore_errors=True)


NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def majority(first, run):
    """The result that more than half of seven runs give (`first` is one of them), or None."""
    def digest(r):
        h = hashlib.md5(repr((r["rc"], r["out"])).encode())
        for root, dirs, files in os.walk(r["dir"]):
            dirs.sort()
            for f in sorted(files):
                p = os.path.join(root, f)
                h.update(os.path.relpath(p, r["dir"]).encode() + b"\0" + hashlib.md5(open(p, "rb").read()).digest())
        return h.hexdigest()

    place, kept, votes = first["dir"], {}, {}
    r = first
    for k in range(7):
        if k:
            r = run()
        d = digest(r)
        votes[d] = votes.get(d, 0) + 1
        if d not in kept:
            # (the next run empties the directory)
            os.rename(place, f"{place}.vote{k}")
            kept[d] = {**r, "dir": f"{place}.vote{k}"}
    best = max(votes, key=votes.get)
    chosen = kept.pop(best)
    for other in kept.values():
        shutil.rmtree(other["dir"], ignore_errors=True)
    shutil.rmtree(place, ignore_errors=True)
    os.rename(chosen["dir"], place)
    return {**chosen, "dir": place} if votes[best] > 3 else None


def tokens_close(a, b, tol=0.01, abs_tol=0.0):
    """Same text with numbers allowed to differ by `tol` (relative) or `abs_tol`."""
    if a == b:
        return True
    sa, sb = NUM.split(a), NUM.split(b)
    na, nb = NUM.findall(a), NUM.findall(b)
    if sa != sb or len(na) != len(nb):
        return False
    for x, y in zip(na, nb):
        fx, fy = float(x), float(y)
        if abs(fx - fy) > max(abs_tol, tol * max(abs(fx), abs(fy))) + 1e-9:
            return False
    return True


def ffprobe_json(tools, path, cwd):
    rc, out, err = sh([tools.ffprobe, "-v", "error", "-count_packets", "-show_format", "-show_streams",
                       "-show_chapters", "-of", "json", path], cwd=cwd)
    if rc != 0:
        return None, err.decode("utf-8", "replace").strip()[:300]
    try:
        return json.loads(out), ""
    except ValueError as e:
        return None, f"ffprobe json: {e}"


IGNORED_TAGS = {"encoder", "creation_time", "handler_name", "vendor_id", "minor_version", "compatible_brands",
                "duration", "encoded_by", "major_brand_", "bps", "number_of_frames", "number_of_bytes",
                "_statistics_writing_app", "_statistics_writing_date_utc", "_statistics_tags"}


def norm_tags(t):
    return {k.lower(): v for k, v in (t or {}).items() if k.lower() not in IGNORED_TAGS}


def fnum(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def compare_probe(tools, case, fname, ra, rb, flags):
    """Layout comparison of one output file. Returns a list of differences."""
    pa, pb = os.path.join(ra["dir"], fname), os.path.join(rb["dir"], fname)
    if not os.path.exists(pa):
        return [f"{fname}: the oracle did not write it (corpus error?)"]
    if not os.path.exists(pb):
        return [f"{fname}: not written"]
    ja, ea = ffprobe_json(tools, fname, ra["dir"])
    jb, eb = ffprobe_json(tools, fname, rb["dir"])
    if ja is None:
        return [f"{fname}: ffprobe cannot read the oracle's file: {ea}"]
    if jb is None:
        return [f"{fname}: ffprobe cannot read our file: {eb}"]
    diffs = []
    fa, fb = ja["format"], jb["format"]
    if fa.get("format_name") != fb.get("format_name"):
        diffs.append(f"{fname}: format_name {fb.get('format_name')} != {fa.get('format_name')}")
    sa, sb = ja.get("streams", []), jb.get("streams", [])
    if len(sa) != len(sb):
        diffs.append(f"{fname}: {len(sb)} streams != {len(sa)} "
                     f"({[s.get('codec_name') for s in sb]} vs {[s.get('codec_name') for s in sa]})")
        return diffs
    dur_tol = 1.0 if "+dur1" in flags else 0.06
    for i, (x, y) in enumerate(zip(sa, sb)):
        pre = f"{fname}: stream {i}"
        keys = ["codec_type", "codec_name", "width", "height", "pix_fmt", "sample_rate", "channels",
                "channel_layout", "r_frame_rate", "avg_frame_rate", "sample_aspect_ratio", "display_aspect_ratio",
                "sample_fmt", "bits_per_raw_sample", "field_order", "color_range", "profile", "time_base",
                "codec_tag_string"]
        for k in keys:
            if x.get(k) != y.get(k):
                if k == "avg_frame_rate" and tokens_close(str(eval_rate(x.get(k))), str(eval_rate(y.get(k))), 0.02):
                    continue
                if k == "profile" and (x.get(k) is None or y.get(k) is None):
                    continue
                diffs.append(f"{pre} {k}: {y.get(k)} != {x.get(k)}")
        lossy_a = x.get("codec_name") in LOSSY_AUDIO
        if "+nodur" not in flags:
            for k in ("start_time", "duration"):
                vx, vy = fnum(x.get(k)), fnum(y.get(k))
                if vx is None and vy is None:
                    continue
                if vx is None or vy is None or abs(vx - vy) > (max(dur_tol, 0.06) if lossy_a else dur_tol):
                    diffs.append(f"{pre} {k}: {y.get(k)} != {x.get(k)}")
        if "+nopkts" not in flags:
            nx, ny = fnum(x.get("nb_read_packets"), 0), fnum(y.get("nb_read_packets"), 0)
            if x.get("codec_type") == "audio":
                # packetisation of PCM / FLAC is the muxer's and encoder's choice
                ok = lossy_a and abs(nx - ny) <= 3 or not lossy_a
            else:
                ok = nx == ny
            if not ok:
                diffs.append(f"{pre} packets: {int(ny)} != {int(nx)}")
        if "+nodisp" not in flags and x.get("disposition") != y.get("disposition"):
            dx, dy = x.get("disposition", {}), y.get("disposition", {})
            d = {k: (dy.get(k), dx.get(k)) for k in dx if dx.get(k) != dy.get(k)}
            diffs.append(f"{pre} disposition: {d}")
        if "+notags" not in flags and norm_tags(x.get("tags")) != norm_tags(y.get("tags")):
            diffs.append(f"{pre} tags: {norm_tags(y.get('tags'))} != {norm_tags(x.get('tags'))}")
    if "+nodur" not in flags:
        for k in ("start_time", "duration"):
            vx, vy = fnum(fa.get(k)), fnum(fb.get(k))
            if vx is None and vy is None:
                continue
            if vx is None or vy is None or abs(vx - vy) > max(dur_tol, 0.06):
                diffs.append(f"{fname}: format {k}: {fb.get(k)} != {fa.get(k)}")
    if "+notags" not in flags and norm_tags(fa.get("tags")) != norm_tags(fb.get("tags")):
        diffs.append(f"{fname}: format tags: {norm_tags(fb.get('tags'))} != {norm_tags(fa.get('tags'))}")
    if "+bitrate" in flags:
        bx, by = fnum(fa.get("bit_rate"), 0), fnum(fb.get("bit_rate"), 0)
        if bx and abs(bx - by) > 0.35 * bx:
            diffs.append(f"{fname}: bit_rate {int(by)} != {int(bx)} (more than 35 % apart)")
    ca, cb = ja.get("chapters", []), jb.get("chapters", [])
    if len(ca) != len(cb):
        diffs.append(f"{fname}: {len(cb)} chapters != {len(ca)}")
    else:
        for i, (x, y) in enumerate(zip(ca, cb)):
            if abs(fnum(x["start_time"]) - fnum(y["start_time"])) > 0.002 or \
               abs(fnum(x["end_time"]) - fnum(y["end_time"])) > 0.002 or \
               norm_tags(x.get("tags")) != norm_tags(y.get("tags")):
                diffs.append(f"{fname}: chapter {i} differs")
    return diffs


def eval_rate(r):
    try:
        n, d = str(r).split("/")
        return round(float(n) / float(d), 4) if float(d) else 0
    except (ValueError, AttributeError):
        return r


def decoded_md5(tools, cwd, fname, sel, kind):
    if kind == "video":
        cmd = [tools.ffmpeg, "-v", "error", "-i", fname, "-map", sel, "-f", "rawvideo", "-fps_mode", "passthrough", "-"]
    else:
        cmd = [tools.ffmpeg, "-v", "error", "-i", fname, "-map", sel, "-c:a", "pcm_f64le", "-f", "f64le", "-"]
    rc, out, err = sh(cmd, cwd=cwd, timeout=180)
    return hashlib.md5(out).hexdigest(), len(out), out if kind != "video" else None


def first_sample_diff(a, b, tools):
    import array
    x, y = array.array("d"), array.array("d")
    n = min(len(a), len(b)) // 8 * 8
    x.frombytes(a[:n])
    y.frombytes(b[:n])
    worst, first, cnt = 0.0, None, 0
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            cnt += 1
            if first is None:
                first = i
            worst = max(worst, abs(p - q))
    return f"{cnt} of {len(x)} samples differ, first at {first}, max |d|={worst:.3g}" + (
        f", lengths {len(b) // 8} != {len(a) // 8}" if len(a) != len(b) else "")


def pcm_diff(a, b, name, fmt, tol):
    """Raw samples of the same count, at most `tol` 16 bit steps apart: decoders of lossy
    codecs are not bit exact, not even between two builds of ffmpeg."""
    import array
    code, scale = {"s16le": ("h", 1.0), "f32le": ("f", 32768.0), "s32le": ("i", 1 / 65536.0)}[fmt]
    if len(a) != len(b):
        return [f"{name}: {len(b)} bytes != {len(a)}"]
    x, y = array.array(code), array.array(code)
    n = len(a) - len(a) % x.itemsize
    x.frombytes(a[:n])
    y.frombytes(b[:n])
    worst = max((abs(p - q) for p, q in zip(x, y)), default=0) * scale
    if worst > tol:
        first = next(i for i, (p, q) in enumerate(zip(x, y)) if abs(p - q) * scale > tol)
        return [f"{name}: samples differ by up to {worst:.3g} steps (> {tol:g}), first at {first}"]
    return []


def wav_chunks(data):
    """(riff size field, [(id, size field, payload)])"""
    if data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        return None
    out, pos = [], 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        end = len(data) if cid == b"data" and (size == 0xFFFFFFFF or pos + 8 + size > len(data)) else pos + 8 + size
        out.append((cid, size, data[pos + 8:end]))
        pos = end + (end & 1)
    return int.from_bytes(data[4:8], "little"), out


def wav_diff(a, b, name, tol=0.0):
    """Same chunks, fmt, samples and way of writing the size fields; the LIST chunk (it
    names the tool that wrote the file) is free."""
    wa, wb = wav_chunks(a), wav_chunks(b)
    if wa is None or wb is None:
        return [f"{name}: not a RIFF/WAVE file ({'ours' if wb is None else 'the oracle'})"]
    diffs = []
    ia, ib = [c[0] for c in wa[1]], [c[0] for c in wb[1]]
    if ia != ib:
        return [f"{name}: chunks {[c.decode('latin1') for c in ib]} != {[c.decode('latin1') for c in ia]}"]
    slack = 0
    for (cid, sa_, pa_), (_, sb_, pb_) in zip(wa[1], wb[1]):
        if cid == b"LIST":
            slack = len(pb_) + (len(pb_) & 1) - len(pa_) - (len(pa_) & 1)
            continue
        if sa_ != sb_:
            diffs.append(f"{name}: {cid.decode('latin1')} size field {sb_} != {sa_}")
        if cid == b"data" and tol > 0:
            diffs += pcm_diff(pa_, pb_, name, "s16le", tol)
        elif pa_ != pb_:
            n = next((i for i, (x, y) in enumerate(zip(pa_, pb_)) if x != y), min(len(pa_), len(pb_)))
            diffs.append(f"{name}: {cid.decode('latin1')} chunk differs at byte {n} ({len(pb_)} vs {len(pa_)} bytes)")
    special = (0xFFFFFFFF, 0)
    if (wa[0] in special or wb[0] in special) and wa[0] != wb[0] or (wa[0] not in special and wb[0] - wa[0] != slack):
        diffs.append(f"{name}: RIFF size field {wb[0]} != {wa[0]}")
    return diffs


def stream_list(tools, cwd, fname):
    j, _ = ffprobe_json(tools, fname, cwd)
    return (j or {}).get("streams", [])


def compare_content(tools, fname, ra, rb, mode, floor, flags):
    diffs = []
    sa, sb = stream_list(tools, ra["dir"], fname), stream_list(tools, rb["dir"], fname)
    if len(sa) != len(sb):
        return diffs  # already reported by the layout check
    vi = ai = 0
    for x in sa:
        t = x.get("codec_type")
        if t == "video":
            sel = f"0:v:{vi}"
            vi += 1
            if mode == "exact":
                ma, mb = decoded_md5(tools, ra["dir"], fname, sel, "video"), decoded_md5(tools, rb["dir"], fname, sel, "video")
                if ma[:2] != mb[:2]:
                    extra = psnr(tools, fname, ra, rb, sel)
                    diffs.append(f"{fname}: decoded video {sel} differs ({mb[1]} vs {ma[1]} bytes, PSNR {extra})")
            else:
                p = psnr(tools, fname, ra, rb, sel)
                if p is None or p < floor:
                    diffs.append(f"{fname}: video {sel} PSNR against the oracle's output {p} dB < {floor}")
        elif t == "audio":
            sel = f"0:a:{ai}"
            ai += 1
            if mode in ("exact", "near"):
                ma, mb = decoded_md5(tools, ra["dir"], fname, sel, "audio"), decoded_md5(tools, rb["dir"], fname, sel, "audio")
                if ma[:2] != mb[:2]:
                    d = first_sample_diff(ma[2], mb[2], tools)
                    if mode == "exact" or "lengths" in d or float(d.rsplit("=", 1)[1]) > 4.01 / 32768:
                        diffs.append(f"{fname}: decoded audio {sel} differs: {d}")
            elif "+nolevel" not in flags:
                la, lb = levels(tools, ra["dir"], fname, sel), levels(tools, rb["dir"], fname, sel)
                if la is None or lb is None:
                    diffs.append(f"{fname}: audio {sel} cannot be decoded ({lb} vs {la})")
                elif abs(la[0] - lb[0]) > 1.5 or abs(la[1] - lb[1]) > 6.0:
                    diffs.append(f"{fname}: audio {sel} level mean/max {lb} dB != {la} dB")
                elif abs(la[2] - lb[2]) > 2400:
                    diffs.append(f"{fname}: audio {sel} decodes to {lb[2]} samples != {la[2]}")
    return diffs


def psnr(tools, fname, ra, rb, sel):
    a, b = os.path.join(ra["dir"], fname), os.path.join(rb["dir"], fname)
    rc, out, err = sh([tools.ffmpeg, "-v", "info", "-nostats", "-i", b, "-i", a, "-lavfi",
                       f"[0:{sel[2:]}]settb=AVTB,setpts=N[x];[1:{sel[2:]}]settb=AVTB,setpts=N[y];[x][y]psnr", "-f", "null", "-"],
                      timeout=180)
    m = re.search(rb"average:(\S+)", err)
    if not m:
        return None
    v = m.group(1).decode()
    return 99.0 if v == "inf" else round(float(v), 2)


def levels(tools, cwd, fname, sel):
    rc, out, err = sh([tools.ffmpeg, "-v", "info", "-nostats", "-i", fname, "-map", sel, "-af", "volumedetect",
                       "-f", "null", "-"], cwd=cwd, timeout=180)
    m1, m2, m3 = (re.search(p, err) for p in (rb"mean_volume: (\S+) dB", rb"max_volume: (\S+) dB", rb"n_samples: (\d+)"))
    if not (m1 and m2 and m3):
        return None
    return float(m1.group(1)), float(m2.group(1)), int(m3.group(1))


def json_diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k not in b:
                out.append(f"{path}/{k}: missing (ffprobe: {json.dumps(a[k])[:60]})")
            else:
                out += json_diff(a[k], b[k], f"{path}/{k}")
        for k in b:
            if k not in a:
                out.append(f"{path}/{k}: extra ({json.dumps(b[k])[:60]})")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(b)} entries != {len(a)}")
        for i, (x, y) in enumerate(zip(a, b)):
            out += json_diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: {json.dumps(b)[:80]} != {json.dumps(a)[:80]}")
    return out


def text_diff(a, b, what, limit=6):
    la, lb = a.splitlines(), b.splitlines()
    out = []
    if len(la) != len(lb):
        out.append(f"{what}: {len(lb)} lines != {len(la)}")
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            out.append(f"{what} line {i + 1}: {y[:110]!r} != {x[:110]!r}")
            if len(out) >= limit:
                out.append(f"{what}: ...")
                break
    if not out and a != b:
        out.append(f"{what}: differs in line endings or trailing bytes")
    return out


def evaluate(tools, case, ra, rb):
    """ra: oracle run, rb: fffmpeg run. Returns (status, class, [messages])."""
    flags = {c for c in case.checks if c.startswith("+")}
    checks = [c for c in case.checks if not c.startswith("+")]
    for f in flags:
        if f not in CHECK_FLAGS:
            return "ERROR", "-", [f"unknown modifier {f}"]
    smoke = "smoke" in checks
    oa, ob = ra["rc"] == 0, rb["rc"] == 0
    tail = lambda r: " | ".join(r["err"].decode("utf-8", "replace").strip().splitlines()[-2:])[:400]
    if smoke:
        if ob:
            return "PASS", "", ["(smoke only: the oracle build cannot run this command)"] if not oa else []
        return "FAIL", "a", [f"exit {rb['rc']}: {tail(rb)}"]
    if oa != ob:
        if not oa:
            return "FAIL", "a", [f"ffmpeg fails (exit {ra['rc']}: {tail(ra)}) but fffmpeg succeeds"]
        return "FAIL", "a", [f"exit {rb['rc']} (ffmpeg: 0): {tail(rb)}"]
    msgs = {"b": [], "c": []}
    if not oa:
        # both fail: what a failed run leaves in its files is not part of the contract
        checks = [c for c in checks if c.partition(":")[0] not in ("exact", "near", "lossy", "probe", "bytes", "text", "files", "pcm", "wav")]
    if ra["rc"] != rb["rc"] and "+anyrc" not in flags:
        msgs["c"].append(f"exit status {rb['rc']} != {ra['rc']}")
    for c in checks:
        kind, _, arg = c.partition(":")
        if kind in ("exact", "near", "lossy", "probe"):
            parts = arg.split(":")
            fname = parts[0]
            floor = float(parts[1]) if len(parts) > 1 else (45.0 if kind == "near" else 30.0)
            d = [] if "+noprobe" in flags else compare_probe(tools, case, fname, ra, rb, flags)
            if kind != "probe" and "+srcdiff" not in flags and not any("not written" in x or "cannot read" in x for x in d):
                d += compare_content(tools, fname, ra, rb, kind, floor, flags)
            msgs["b"] += d
        elif kind in ("bytes", "text"):
            pa, pb = os.path.join(ra["dir"], arg), os.path.join(rb["dir"], arg)
            if not os.path.exists(pa):
                msgs["b"].append(f"{arg}: the oracle did not write it (corpus error?)")
            elif not os.path.exists(pb):
                msgs["b"].append(f"{arg}: not written")
            else:
                a, b = open(pa, "rb").read(), open(pb, "rb").read()
                if a != b:
                    if kind == "text":
                        msgs["b"] += text_diff(a.decode("utf-8", "replace"), b.decode("utf-8", "replace"), arg)
                    else:
                        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                        msgs["b"].append(f"{arg}: bytes differ at offset {n} (sizes {len(b)} vs {len(a)})")
        elif kind in ("pcm", "wav"):
            parts = arg.split(":")
            pa, pb = os.path.join(ra["dir"], parts[0]), os.path.join(rb["dir"], parts[0])
            if not os.path.exists(pa):
                msgs["b"].append(f"{parts[0]}: the oracle did not write it (corpus error?)")
            elif not os.path.exists(pb):
                msgs["b"].append(f"{parts[0]}: not written")
            elif kind == "pcm":
                msgs["b"] += pcm_diff(open(pa, "rb").read(), open(pb, "rb").read(), parts[0],
                                      parts[1] if len(parts) > 1 else "s16le", float(parts[2]) if len(parts) > 2 else 1.0)
            else:
                msgs["b"] += wav_diff(open(pa, "rb").read(), open(pb, "rb").read(), parts[0],
                                      float(parts[1]) if len(parts) > 1 else 0.0)
        elif kind == "stdout":
            a, b = ra["out"], rb["out"]
            if arg == "json":
                try:
                    d = json_diff(json.loads(a), json.loads(b))
                except ValueError as e:
                    d = [f"stdout is not JSON: {e}"]
                msgs["c"] += [f"json {x}" for x in d[:12]] + ([f"json ... {len(d) - 12} more"] if len(d) > 12 else [])
            elif arg == "num":
                ta, tb = a.decode("utf-8", "replace"), b.decode("utf-8", "replace")
                if not tokens_close(ta, tb):
                    msgs["c"] += text_diff(ta, tb, "stdout")
            elif a != b:
                msgs["c"] += text_diff(a.decode("utf-8", "replace"), b.decode("utf-8", "replace"), "stdout")
        elif kind == "stderr":
            rx = re.compile(arg.encode())
            a, b = [m.group(0).decode("utf-8", "replace") for m in rx.finditer(ra["err"])], \
                   [m.group(0).decode("utf-8", "replace") for m in rx.finditer(rb["err"])]
            if not a:
                msgs["c"].append(f"stderr /{arg}/: no match in the oracle's output (corpus error?)")
            elif len(a) != len(b):
                msgs["c"].append(f"stderr /{arg}/: {len(b)} matches != {len(a)}; ffmpeg: {a[:2]}, fffmpeg: {b[:2]}")
            else:
                for x, y in zip(a, b):
                    if not tokens_close(x, y, 0.01, 0.0015):
                        msgs["c"].append(f"stderr /{arg}/: {y!r} != {x!r}")
                        break
        elif kind == "files":
            a, b = sorted(os.listdir(ra["dir"])), sorted(os.listdir(rb["dir"]))
            if a != b:
                msgs["b"].append(f"files: only ffmpeg {sorted(set(a) - set(b))[:6]}, only fffmpeg {sorted(set(b) - set(a))[:6]}")
        else:
            return "ERROR", "-", [f"unknown check {c}"]
    if msgs["b"]:
        return "FAIL", "b", msgs["b"] + msgs["c"]
    if msgs["c"]:
        return "FAIL", "c", msgs["c"]
    return "PASS", "", []


def read_known(path):
    """The ids in a list of known failures with the reason behind each `#`."""
    known = {}
    if os.path.exists(path):
        for line in open(path):
            id_, _, why = line.partition("#")
            if id_.strip():
                known[id_.strip()] = why.strip()
    return known


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fffmpeg", default=os.path.join(ROOT, "target", "release", "fffmpeg"))
    ap.add_argument("--work", default=os.environ.get("COMPAT_WORK", os.path.join(ROOT, "target", "compat")))
    ap.add_argument("-k", action="append", default=[], help="only cases whose id contains this text")
    ap.add_argument("--category", action="append", default=[])
    ap.add_argument("-j", type=int, default=max(2, (os.cpu_count() or 4) // 2))
    ap.add_argument("-v", action="store_true", help="print the differences of failing cases")
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--check", action="store_true", help="exit 1 on failures that are not in known_failures.txt")
    ap.add_argument("--no-x264", action="store_true",
                    help="fffmpeg was built without libx264 (like the prebuilt binaries): --check also accepts "
                         "known_failures_no_x264.txt, --write-known writes what that build adds to it")
    ap.add_argument("--also-known", metavar="FILE", help="a further list of known failures for --check, e.g. of one machine")
    ap.add_argument("--write-known", action="store_true", help="rewrite known_failures.txt from this run")
    ap.add_argument("--json", help="write all results to this file")
    ap.add_argument("--reuse-oracle", action="store_true", help="keep the oracle's results of the previous run")
    args = ap.parse_args()
    tools = Tools(args)
    if not tools.ffmpeg or not tools.ffprobe:
        print("compat: ffmpeg / ffprobe not found on PATH, skipping")
        return 0
    if not os.path.exists(tools.fffmpeg) or not os.path.exists(tools.fffprobe):
        sys.exit(f"fffmpeg / fffprobe not found next to {tools.fffmpeg} (cargo build --release)")
    work = os.path.abspath(args.work)
    indir = os.path.join(work, "in")
    stamp = os.path.join(indir, ".stamp")
    want = hashlib.md5(open(MAKE_INPUTS, "rb").read()).hexdigest()
    if not os.path.exists(stamp) or open(stamp).read() != want:
        shutil.rmtree(indir, ignore_errors=True)
        os.makedirs(indir)
        rc, out, err = sh(["bash", MAKE_INPUTS], cwd=indir, timeout=600)
        if rc != 0:
            sys.exit("make_inputs.sh failed:\n" + err.decode("utf-8", "replace")[-3000:])
        open(stamp, "w").write(want)
        shutil.rmtree(os.path.join(work, "ffmpeg"), ignore_errors=True)
    shims = {}
    for name, (a, b) in {"ffmpeg": (tools.ffmpeg, tools.ffprobe), "fffmpeg": (tools.fffmpeg, tools.fffprobe)}.items():
        d = os.path.join(work, "shim-" + name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        os.symlink(a, os.path.join(d, "ffmpeg"))
        os.symlink(b, os.path.join(d, "ffprobe"))
        with open(os.path.join(d, "wait_listen"), "w") as f:
            f.write(WAIT_LISTEN)
        os.chmod(os.path.join(d, "wait_listen"), 0o755)
        shims[name] = d
    cases = load_corpus(CORPUS_DIR)
    total = len(cases)
    if args.k:
        cases = [c for c in cases if any(k in c.id for k in args.k)]
    if args.category:
        cases = [c for c in cases if c.cat in args.category]
    cache_path = os.path.join(work, "oracle.json")
    cache = {}
    if args.reuse_oracle and os.path.exists(cache_path):
        cache = json.load(open(cache_path))

    def one(case):
        key = hashlib.md5((case.script + " ".join(case.checks)).encode()).hexdigest()
        ent = cache.get(case.id)
        if ent and ent["key"] == key and os.path.isdir(os.path.join(work, "ffmpeg", case.id)):
            ra = {"dir": os.path.join(work, "ffmpeg", case.id), "rc": ent["rc"],
                  "out": bytes.fromhex(ent["out"]), "err": bytes.fromhex(ent["err"]), "secs": ent["secs"]}
        else:
            ra = run_case(case, "ffmpeg", work, indir, shims["ffmpeg"], args.timeout)
        rb = run_case(case, "fffmpeg", work, indir, shims["fffmpeg"], args.timeout)
        def judge():
            try:
                return evaluate(tools, case, ra, rb)
            except Exception as e:  # a broken check must not hide the other cases
                return "ERROR", "-", [f"{type(e).__name__}: {e}"]
        status, cls, msgs = judge()
        if status != "PASS" and "+majority" in case.checks:
            print(f"     {case.id}: ffmpeg six times more, because of {msgs[0] if msgs else status}")
            often = majority(ra, lambda: run_case(case, "ffmpeg", work, indir, shims["ffmpeg"], args.timeout))
            if often:
                ra = often
                status, cls, msgs = judge()
            else:
                msgs = ["ffmpeg gives no result in more than half of its runs"] + msgs
        # ffmpeg's result over a live connection depends on timing (see corpus-live.txt)
        for again in range(2 if case.cat == "live" else 0):
            if status == "PASS":
                break
            print(f"     [live] {case.id}: ffmpeg once more, because of {msgs[0] if msgs else status}")
            ra = run_case(case, "ffmpeg", work, indir, shims["ffmpeg"], args.timeout)
            status, cls, msgs = judge()
        if "+majority" in case.checks and status != "PASS":
            best, n = majority_run(ra, lambda: run_case(case, "ffmpeg", work, indir, shims["ffmpeg"], args.timeout))
            print(f"     [majority] {case.id}: {n} of 5 runs of ffmpeg agree; asked because of {msgs[0] if msgs else status}")
            if best:
                ra = best
                status, cls, msgs = judge()
            else:
                msgs = ["no two results of ffmpeg agree often enough"] + msgs
        return case, status, cls, msgs, ra, rb, key

    results = []
    with concurrent.futures.ThreadPoolExecutor(args.j) as ex:
        for case, status, cls, msgs, ra, rb, key in ex.map(one, cases):
            results.append((case, status, cls, msgs, ra, rb))
            if len(ra["out"]) + len(ra["err"]) < 4_000_000:
                cache[case.id] = {"key": key, "rc": ra["rc"], "out": ra["out"].hex(), "err": ra["err"].hex(), "secs": ra["secs"]}
            mark = {"PASS": "ok  ", "FAIL": "FAIL", "ERROR": "ERR "}[status]
            if status != "PASS" or args.v:
                print(f"{mark} {cls or ' '} [{case.cat}] {case.id}" + (f"  ({msgs[0]})" if msgs and not args.v else ""))
                if args.v:
                    for m in msgs:
                        print(f"        {m}")
            sys.stdout.flush()
    json.dump(cache, open(cache_path, "w"))

    cats = {}
    for case, status, cls, msgs, ra, rb in results:
        c = cats.setdefault(case.cat, {"n": 0, "pass": 0, "a": 0, "b": 0, "c": 0, "-": 0})
        c["n"] += 1
        if status == "PASS":
            c["pass"] += 1
        else:
            c[cls] += 1
    print(f"\n{'category':<12} {'cases':>5} {'pass':>5} {'%':>6}   a:fails  b:output  c:contract")
    tot = {"n": 0, "pass": 0, "a": 0, "b": 0, "c": 0, "-": 0}
    for name in sorted(cats):
        c = cats[name]
        for k in tot:
            tot[k] += c[k]
        print(f"{name:<12} {c['n']:>5} {c['pass']:>5} {100 * c['pass'] / c['n']:>5.1f}%   {c['a']:>7}  {c['b']:>8}  {c['c']:>10}")
    if tot["n"]:
        print(f"{'total':<12} {tot['n']:>5} {tot['pass']:>5} {100 * tot['pass'] / tot['n']:>5.1f}%   {tot['a']:>7}  {tot['b']:>8}  {tot['c']:>10}")
    print(f"({len(results)} of {total} corpus cases run; fffmpeg {sum(r[5]['secs'] for r in results):.0f} s, "
          f"ffmpeg {sum(r[4]['secs'] for r in results):.0f} s of tool time)")
    if args.json:
        json.dump([{"id": c.id, "category": c.cat, "status": s, "class": k, "messages": m,
                    "script": c.script, "rc": [ra["rc"], rb["rc"]]} for c, s, k, m, ra, rb in results],
                  open(args.json, "w"), indent=1)
    failed = sorted(c.id for c, s, *_ in results if s != "PASS")
    known = read_known(KNOWN)
    if args.no_x264:
        extra = read_known(KNOWN_NO_X264)
        if args.write_known:
            with open(KNOWN_NO_X264, "w") as f:
                f.write("# Corpus cases that differ from ffmpeg only in a build without libx264 (FFFMPEG_NO_X264=1, as\n"
                        "# the prebuilt binaries are), on top of known_failures.txt, and why.\n"
                        "# `python3 scripts/compat.py --no-x264 --write-known` rewrites the list and keeps the reasons.\n")
                f.write("".join(f"{i}  # {extra.get(i) or 'reason not known yet'}\n" for i in failed if i not in known))
        known = {**known, **extra}
    elif args.write_known:
        with open(KNOWN, "w") as f:
            f.write("# Corpus cases that are known to differ from ffmpeg, and why (scripts/compat.py --check ignores them).\n"
                    "# `python3 scripts/compat.py --write-known` rewrites the list and keeps the reasons.\n")
            f.write("".join(f"{i}  # {known.get(i) or 'reason not known yet'}\n" for i in failed))
    if args.also_known:
        known = {**known, **read_known(args.also_known)}
    if args.check:
        new = [i for i in failed if i not in known]
        fixed = [c.id for c, s, *_ in results if s == "PASS" and c.id in known]
        if fixed:
            print(f"now passing, remove from the known failures: {' '.join(fixed)}")
        if new:
            print(f"NEW FAILURES: {' '.join(new)}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
