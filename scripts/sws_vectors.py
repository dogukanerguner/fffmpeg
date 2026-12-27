#!/usr/bin/env python3
"""Regenerate crates/fffmpeg-core/tests/data/sws_vectors.txt from the installed ffmpeg.

Every line is a conversion of a noise picture and the FNV-1a hash of what ffmpeg made of
it:  <src format> <w> <h> <dst format> <w> <h> <flags> <hash>
The picture comes from a small generator that tests/sws_vectors.rs repeats, so that the
test needs neither ffmpeg nor any picture data. ffmpeg runs with one filter thread: its
slice threads change some pictures (NV12 to RGB, for one).
"""
import pathlib
import subprocess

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
BITS = {"yuv420p": 12, "yuv422p": 16, "yuv444p": 24, "gray": 8, "nv12": 12, "yuyv422": 16, "uyvy422": 16, "rgb24": 24,
        "bgr24": 24, "rgba": 32, "bgra": 32, "gbrp": 24, "yuva420p": 20, "yuv410p": 9}


def size(fmt, w, h):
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
    out = subprocess.run(cmd, input=noise(size(sf, sw, sh)), capture_output=True, check=True).stdout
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
    lines = list(dict.fromkeys(lines))
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "crates/fffmpeg-core/tests/data/sws_vectors.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split()[2]
    out.write_text(f"# ffmpeg {version}, scripts/sws_vectors.py\n" + "\n".join(lines) + "\n")
    print(f"{len(lines)} vectors")


if __name__ == "__main__":
    main()
