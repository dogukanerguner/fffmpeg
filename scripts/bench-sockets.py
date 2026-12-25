#!/usr/bin/env python3
"""Throughput of raw 1080p RGBA frames into fffmpeg / ffmpeg over tcp, unix socket and stdin.

    cargo build --release -p fffmpeg -p fffmpeg-net --bins --examples
    scripts/bench-sockets.py target/release/fffmpeg target/release/examples/rawsend [frames] [rounds] [filter]

One run of every variant per round (so that a noisy machine hurts all of them alike); the
table gives the median and the best round. `filter` is a comma separated list of words that
must all appear in the variant's label, e.g. "null,tcp". Transports: tcp (receiver listens),
tcp-connect (sender listens), unix (sender with the default send buffer), unix-4M (sender
sets SO_SNDBUF to 4 MiB), stdin. The system `ffmpeg` is the comparison."""
import os, subprocess, sys, time, statistics, socket

FFF, SEND = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 300
ROUNDS = int(sys.argv[4]) if len(sys.argv) > 4 else 5
FILTER = sys.argv[5] if len(sys.argv) > 5 else ""
RAW = ["-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1920x1080", "-r", "60"]
SINKS = {
    "null": ["-f", "null", "-"],
    "rawenc": ["-c:v", "rawvideo", "-f", "rawvideo", "-y", "/dev/null"],
    "mjpeg": ["-c:v", "mjpeg", "-q:v", "10", "-f", "null", "-"],
}

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def wait(p):
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status)
    return ru.ru_utime + ru.ru_stime

def run(binary, transport, sink):
    pre = [binary, "-hide_banner", "-loglevel", "error", "-nostdin"] if binary != FFF else [binary, "-hide_banner", "-loglevel", "error"]
    t0 = time.perf_counter()
    if transport == "stdin":
        snd = subprocess.Popen([SEND, "-", str(N)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        rcv = subprocess.Popen(pre + RAW + ["-i", "-"] + SINKS[sink], stdin=snd.stdout, stderr=subprocess.PIPE)
        snd.stdout.close()
    elif transport == "tcp":
        port = free_port()
        rcv = subprocess.Popen(pre + RAW + ["-i", f"tcp://127.0.0.1:{port}?listen"] + SINKS[sink], stderr=subprocess.PIPE)
        snd = subprocess.Popen([SEND, f"tcp://127.0.0.1:{port}", str(N)], stderr=subprocess.DEVNULL)
    elif transport == "tcp-connect":
        port = free_port()
        snd = subprocess.Popen([SEND, f"tcp://127.0.0.1:{port}?listen", str(N)], stderr=subprocess.DEVNULL)
        time.sleep(0.05)
        t0 = time.perf_counter()
        rcv = subprocess.Popen(pre + RAW + ["-i", f"tcp://127.0.0.1:{port}"] + SINKS[sink], stderr=subprocess.PIPE)
    elif transport.startswith("unix"):
        SNDBUF = "4194304" if transport == "unix-4M" else "0"
        path = f"/tmp/fffbench-{os.getpid()}.sock"
        try: os.unlink(path)
        except FileNotFoundError: pass
        rcv = subprocess.Popen(pre + RAW + ["-listen", "1", "-i", f"unix:{path}"] + SINKS[sink], stderr=subprocess.PIPE)
        snd = subprocess.Popen([SEND, f"unix:{path}", str(N), "8294400", SNDBUF], stderr=subprocess.DEVNULL)
    err = rcv.stderr.read().decode(errors="replace")
    cpu = wait(rcv)
    wall = time.perf_counter() - t0
    wait(snd)
    if rcv.returncode != 0 or snd.returncode != 0:
        print(f"  !! {binary} {transport} {sink}: rc={rcv.returncode}/{snd.returncode} {err.strip()[:300]}")
        return None
    return wall, cpu

variants = []
for sink in ["null", "rawenc", "mjpeg"]:
    for tr in ["tcp", "tcp-connect", "unix", "unix-4M", "stdin"]:
        for name, b in [("fffmpeg", FFF), ("ffmpeg", "ffmpeg")]:
            label = f"{sink:7} {tr:11} {name}"
            if FILTER and not all(f in label for f in FILTER.split(",")):
                continue
            variants.append((label, b, tr, sink))
res = {v[0]: [] for v in variants}
for r in range(ROUNDS):
    for label, b, tr, sink in variants:          # alternate: one run of each per round
        x = run(b, tr, sink)
        if x: res[label].append(x)
print(f"{N} frames of 1920x1080 rgba, {ROUNDS} rounds, median (best)")
print(f"{'sink':7} {'transport':11} {'program':8} {'fps':>8} {'best fps':>9} {'MB/s':>7} {'cpu s':>7} {'cpu/frame ms':>13}")
for label, runs in res.items():
    if not runs: continue
    wall = statistics.median(w for w, _ in runs); best = min(w for w, _ in runs)
    cpu = statistics.median(c for _, c in runs)
    print(f"{label:28} {N/wall:8.0f} {N/best:9.0f} {N*8.2944/wall:7.0f} {cpu:7.2f} {cpu/N*1000:13.2f}")
