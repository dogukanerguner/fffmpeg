#!/usr/bin/env python3
"""Attribute sampled addresses to source lines.

    h264_probe_lines.py BINARY < "count address" lines

Prints the share of samples per file, per function (outermost frame: the function the
code was inlined into) and per source line (innermost frame). Needs binutils' addr2line.
"""
import collections
import subprocess
import sys

binary = sys.argv[1]
samples = []
for line in sys.stdin:
    parts = line.split()
    if len(parts) == 2:
        samples.append((int(parts[0]), parts[1]))
total = sum(c for c, _ in samples)
proc = subprocess.run(["addr2line", "-f", "-i", "-C", "-a", "-e", binary] + ["0x" + a for _, a in samples],
                      capture_output=True, text=True)
frames = {}
cur = None
lines = proc.stdout.split("\n")
i = 0
while i < len(lines):
    line = lines[i]
    if line.startswith("0x"):
        cur = line[2:].lstrip("0")
        frames[cur] = []
        i += 1
    elif cur is not None and i + 1 < len(lines):
        frames[cur].append((line, lines[i + 1].split(" ")[0]))
        i += 2
    else:
        i += 1


def short(path):
    parts = path.split("/")
    return "/".join(parts[-2:]) if len(parts) > 1 else path


by_file, by_outer, by_line = collections.Counter(), collections.Counter(), collections.Counter()
for count, addr in samples:
    fr = frames.get(addr.lstrip("0")) or [("?", "?:0")]
    inner_fn, inner_loc = fr[0]
    outer_fn, _ = fr[-1]
    by_file[short(inner_loc.rsplit(":", 1)[0])] += count
    by_outer[outer_fn[:90]] += count
    by_line[(short(inner_loc), inner_fn[:60])] += count
print(f"{total} samples attributed")
print("files: " + "  ".join(f"{f}={100 * c / total:.1f}%" for f, c in by_file.most_common(14)))
for fn, c in by_outer.most_common(25):
    print(f"  F {100 * c / total:5.2f}% {fn}")
for (loc, fn), c in by_line.most_common(120):
    print(f"{100 * c / total:5.2f}% {loc:34s} {fn}")
