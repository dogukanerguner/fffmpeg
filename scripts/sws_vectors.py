#!/usr/bin/env python3
"""Regenerate crates/fffmpeg-core/tests/data/sws_vectors.txt from the installed ffmpeg.

With --x86, on an x86-64 machine: sws_vectors_x86.txt, the conversions to 8-bit planes whose
result there is another one than with -cpuflags 0. (Left out: `fast_bilinear`, whose x86
kernels also filter horizontally in a way of their own.)

Every line is a conversion of a noise picture and the FNV-1a hash of what ffmpeg made of
it:  <src format> <w> <h> <dst format> <w> <h> <flags> <hash>
The picture comes from a small generator that tests/sws_vectors.rs repeats, so that the
test needs neither ffmpeg nor any picture data. ffmpeg runs with one filter thread: its
slice threads change some pictures (NV12 to RGB, for one).
"""
import pathlib
import subprocess
import sys

SIZES = [((64, 48), (150, 110)), ((64, 48), (33, 21)), ((100, 38), (64, 64)), ((64, 48), (32, 48)),
         ((66, 50), (66, 20)), ((320, 180), (100, 56))]
KERNELS = ["bicubic", "bilinear", "area", "neighbor", "lanczos", "fast_bilinear", "spline", "gauss", "sinc",
           "experimental", "bicublin"]
PAIRS = [("yuv420p", "yuv420p"), ("yuv420p", "rgb24"), ("rgb24", "yuv420p"), ("gray", "gray"), ("yuv422p", "bgra"),
         ("yuv444p", "yuv420p"), ("yuv444p", "rgb24"), ("rgba", "rgba"), ("nv12", "nv12"), ("yuva420p", "rgba"),
         ("yuv420p", "gbrp"), ("gbrp", "yuv444p"), ("gray", "yuv420p"), ("bgr24", "gray"), ("yuyv422", "yuv422p"),
         ("yuv410p", "yuv420p"), ("uyvy422", "rgb24"), ("yuv420p", "yuyv422")]
FORMATS = ["yuv420p", "yuv422p", "yuv444p", "gray", "nv12", "yuyv422", "rgb24", "bgr24", "rgba", "gbrp"]
# every kernel, and every pair of formats, at these sizes
MATRIX_SIZES = [((64, 48), (150, 110)), ((64, 48), (33, 21)), ((100, 38), (64, 64)), ((64, 48), (32, 48)),
                ((64, 48), (64, 24))]
MATRIX_KERNEL_PAIRS = [("yuv420p", "yuv420p"), ("yuv420p", "rgb24"), ("rgb24", "yuv420p"), ("gray", "gray")]
MATRIX_FORMATS = ["yuv420p", "yuv422p", "yuv444p", "yuva420p", "gray", "nv12", "yuyv422", "rgb24", "rgba", "bgra",
                  "gbrp"]
# the common ratios, wide enough for every vector loop
RATIOS = [((480, 270), (320, 180)), ((320, 180), (480, 270)), ((480, 270), (240, 136)), ((480, 270), (160, 90)),
          ((480, 270), (214, 120)), ((240, 136), (480, 270)), ((480, 270), (360, 202)), ((480, 270), (100, 56)),
          ((480, 270), (480, 180))]
RATIO_PAIRS = [("yuv420p", "yuv420p"), ("yuv420p", "rgb24"), ("rgb24", "yuv420p"), ("nv12", "nv12"),
               ("yuv420p", "bgra"), ("yuv422p", "gbrp")]
RATIO_KERNELS = ["bicubic", "bilinear", "area", "neighbor", "lanczos"]
# more than 8 bits: every pair without scaling, and scaled by some of the ratios
DEEP = ["yuv420p10le", "yuv422p10le", "yuv444p10le", "yuv420p12le", "yuv444p12le", "yuv420p16le", "yuv444p16le",
        "p010le", "rgb48le", "rgba64le"]
DEEP_WITH = ["yuv420p", "yuv444p", "nv12", "yuyv422", "gray", "rgb24", "bgra", "gbrp"]
DEEP_SIZES = [((64, 48), (64, 48)), ((480, 270), (320, 180)), ((320, 180), (480, 272)), ((64, 48), (32, 80))]
WIDTH = {"yuv420p": 1.5, "yuv422p": 2, "yuv444p": 3, "p0": 1.5, "rgb48le": 3, "rgba64le": 4}
BITS = {"yuv420p": 12, "yuv422p": 16, "yuv444p": 24, "gray": 8, "nv12": 12, "yuyv422": 16, "uyvy422": 16, "rgb24": 24,
        "bgr24": 24, "rgba": 32, "bgra": 32, "gbrp": 24, "yuva420p": 20, "yuv410p": 9, "yuv411p": 12, "yuv440p": 16}
# one byte per pixel: dithered in order from halved chroma, by error diffusion from the others
SMALL_FROM = ["yuv420p", "yuva420p", "yuv422p", "yuv440p", "yuv411p", "nv12", "yuv444p", "rgb24", "bgra", "gray"]


X86 = "--x86" in sys.argv
PLANES = ["yuv420p", "yuv422p", "yuv444p", "yuva420p", "gray"]


def depth(fmt):
    return next((b for b in (16, 12, 10) if fmt.endswith(f"p{b}le") or fmt == f"p0{b}le"), 16 if "64" in fmt or "48" in fmt else 8)


def size(fmt, w, h):
    if fmt in DEEP:
        return int(w * h * 2 * next(v for k, v in WIDTH.items() if fmt.startswith(k)))
    if fmt == "yuv410p":
        return w * h + 2 * ((w + 3) // 4) * ((h + 3) // 4)
    assert w % 2 == 0 and h % 2 == 0
    return w * h * BITS[fmt] // 8


def noise(n):
    out, x = bytearray(n), 12345
    for i in range(n):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = x >> 24
    return bytes(out)


def fnv(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def run(sf, sw, sh, df, dw, dh, flags):
    vf = f"scale={dw}:{dh}:flags={flags}" if flags != "-" else "null"
    cmd = ["ffmpeg", "-v", "error", "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", sf, "-s", f"{sw}x{sh}",
           "-i", "-", "-vf", vf, "-pix_fmt", df, "-f", "rawvideo", "-"]
    data = noise(size(sf, sw, sh))
    if sf in DEEP:
        # only bits that count
        mask = 0xFFC0 if sf == "p010le" else (1 << depth(sf)) - 1
        data = b"".join(((a | b << 8) & mask).to_bytes(2, "little") for a, b in zip(data[::2], data[1::2]))
    out = subprocess.run(cmd, input=data, capture_output=True, check=True).stdout
    if X86:
        if flags == "fast_bilinear" or df not in PLANES:
            return None
        cmd[1:1] = ["-cpuflags", "0"]
        if subprocess.run(cmd, input=data, capture_output=True, check=True).stdout == out:
            return None
    elif sf in DEEP or df in DEEP:
        # what ffmpeg's vector code does in another way than its portable code is no reference
        cmd[1:1] = ["-cpuflags", "0"]
        if subprocess.run(cmd, input=data, capture_output=True, check=True).stdout != out:
            return None
    return f"{sf} {sw} {sh} {df} {dw} {dh} {flags} {fnv(out):016x}"


def main():
    lines = []
    for k in KERNELS:
        for i, (sf, df) in enumerate(PAIRS):
            # every pair with the default kernel at every size, the others with some
            for j, ((sw, sh), (dw, dh)) in enumerate(SIZES):
                if k == "bicubic" or (i + j) % 3 == 0 and i < 6:
                    lines.append(run(sf, sw, sh, df, dw, dh, k))
    for sf in FORMATS:
        for df in FORMATS:
            if sf != df:
                lines += [run(sf, w, h, df, w, h, "-") for w, h in [(64, 48), (100, 38)]]
    for k in KERNELS:
        for sf, df in MATRIX_KERNEL_PAIRS:
            lines += [run(sf, *s, df, *d, k) for s, d in MATRIX_SIZES]
    for sf in MATRIX_FORMATS:
        for df in MATRIX_FORMATS:
            if df != "yuyv422":
                lines += [run(sf, *s, df, *d, "bicubic") for s, d in MATRIX_SIZES]
    for k in RATIO_KERNELS:
        for i, (sf, df) in enumerate(RATIO_PAIRS):
            lines += [run(sf, *s, df, *d, k) for j, (s, d) in enumerate(RATIOS) if i == 0 or (i + j) % 2 == 0]
    for sf in DEEP + DEEP_WITH:
        for df in DEEP + DEEP_WITH:
            if sf == df or sf not in DEEP and df not in DEEP:
                continue
            for i, (s, d) in enumerate(DEEP_SIZES):
                lines.append(run(sf, *s, df, *d, "bicubic" if s != d else "-"))
                if i and (sf in DEEP[:4] or df in DEEP[:4]):
                    lines.append(run(sf, *s, df, *d, ["bilinear", "area", "lanczos"][i - 1]))
    for i, sf in enumerate(SMALL_FROM):
        for df in ("bgr8", "rgb8"):
            lines.append(run(sf, 64, 48, df, 64, 48, "-"))
            if df == "bgr8":
                lines += [run(sf, *s, df, *d, "bicubic") for s, d in MATRIX_SIZES[i % 2::2]]
    for sf in ("rgb24", "bgra", "gbrp", "rgb48le", "rgba64le"):
        lines += [run(sf, 64, 48, df, 64, 48, "-") for df in ("gray16le", "yuv444p16le")]
    for sf in ("yuv420p", "yuv420p10le", "yuv444p16le", "gray", "rgb24"):
        for df in ("gray16le", "yuv422p16le"):
            lines += [run(sf, 64, 48, df, 64, 48, "-"), run(sf, 320, 180, df, 480, 272, "bicubic")]
    if X86:
        # widths beside the vector loops, and every number of rows a filter can have
        for k in KERNELS:
            lines += [run("yuv420p", 64, 48, "yuv420p", 64, h, k) for h in (6, 8, 10, 14, 18, 24, 32, 40, 46, 56, 64, 96)]
        for w in (2, 6, 14, 16, 18, 30, 34, 50, 62, 66, 98, 130):
            lines += [run("yuv420p", w, 40, "yuv420p", w, 30, "bicubic"), run("yuv420p", w, 40, "yuv420p", w, 60, "lanczos")]
        for w in (2, 14, 18, 34, 50, 102, 322):
            lines += [run(f, w, 20, "yuv420p", w, 20, "-") for f in ("yuyv422", "uyvy422")]
            lines += [run("yuv420p10le", w, 20, "yuv420p", w, 14, "bicubic"), run("gray", w, 20, "yuv420p", w, 14, "bicubic")]
    skipped = sum(line is None for line in lines)
    lines = list(dict.fromkeys(line for line in lines if line))
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / ("crates/fffmpeg-core/tests/data/sws_vectors%s.txt" % ("_x86" if X86 else ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split()[2]
    out.write_text(f"# ffmpeg {version}, scripts/sws_vectors.py{' --x86' if X86 else ''}\n" + "\n".join(lines) + "\n")
    print(f"{len(lines)} vectors, {skipped} skipped")


if __name__ == "__main__":
    main()
