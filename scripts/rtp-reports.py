#!/usr/bin/env python3
"""rtp-reports.py SENDER FILE [shown]: are sound and picture in step on the wire?

Sends FILE (H.264 or H.265, and sound) by RTP and reads the packets and the sender's reports (RTCP)
off the sockets, without any receiver: each report says at which time of the clock a sample is due,
and for both streams that has to agree with the times in the file, to 5 ms. "shown": no verdict."""
import socket, struct, subprocess, sys, time

tx, f = sys.argv[1:3]
S = {}
base = 9400
for i, k in enumerate("va"):
    for c in (0, 1):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", base + 4*i + c)); s.setblocking(False); S[(k, c)] = s
p = subprocess.Popen([tx, "-v", "error", "-nostdin", "-re", "-i", f, "-map", "0:v", "-c", "copy", "-f", "rtp", f"rtp://127.0.0.1:{base}", "-map", "0:a", "-c", "copy", "-f", "rtp", f"rtp://127.0.0.1:{base+4}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
first, srs, end = {}, {"v": [], "a": []}, time.time() + 5
while time.time() < end:
    for (k, c), s in S.items():
        try: d = s.recv(3000)
        except BlockingIOError: continue
        if c == 0: first.setdefault(k, struct.unpack(">I", d[4:8])[0])
        elif d[1] == 200:
            hi, lo, r = struct.unpack(">III", d[8:20]); srs[k].append((hi + lo / 2**32, r))
    time.sleep(0.001)
p.terminate(); p.wait()
def probe(sel, e):
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", sel, "-show_entries", e, "-of", "csv=p=0", f], capture_output=True, text=True).stdout.split()
at = {}
for k in "va":
    pts0 = float(probe(k, "packet=pts_time")[0].strip(","))
    rate = 90000 if k == "v" else int(probe(k, "stream=sample_rate")[0].strip(","))
    at[k] = [n - ((r - first[k] + 2**31) % 2**32 - 2**31) / rate - pts0 for n, r in srs[k]]
z = at["v"][0] if at["v"] else 0
off = [(x - z) * 1000 for v in at.values() for x in v]
good = len(at["v"]) > 0 < len(at["a"]) and all(abs(x) <= 5 for x in off)
print("ok  " if good else "    " if "shown" in sys.argv else "FAIL:", "sender's reports,", tx.split("/")[-1], f, {k: [round((x - z) * 1000, 1) for x in v] for k, v in at.items()}, "ms")
sys.exit(0 if good or "shown" in sys.argv else 1)
