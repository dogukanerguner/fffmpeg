#!/usr/bin/env python3
"""Fetch the JCT-VC conformance streams of H.265 version 1 (147 streams, about 130 MB), or
those of the range extensions (49 streams).

    scripts/hevc-conformance.py DIR [RExt]

Writes NAME.bit and NAME.md5 (all checksums the archive has) into DIR for
`FFFMPEG_HEVC_CONFORMANCE_DIR=DIR cargo test --release -p fffmpeg-hevc --test conformance`.
What is there already is not fetched again.
"""
import io
import os
import re
import sys
import urllib.request
import zipfile

BASE = "https://www.itu.int/wftp3/av-arch/jctvc-site/bitstream_exchange/draft_conformance/"


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    source = f"{BASE}{sys.argv[2] if len(sys.argv) > 2 else 'HEVC_v1'}/"
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    page = get(source).decode("utf-8", "replace")
    names = sorted({os.path.basename(h) for h in re.findall(r'href="([^"]*\.zip)"', page, re.I)})
    names = [n[:-4] for n in names if re.fullmatch(r"[\w.\-]+\.zip", n)]
    for name in names:
        bit, md5 = os.path.join(out, name + ".bit"), os.path.join(out, name + ".md5")
        if os.path.exists(bit) and os.path.exists(md5):
            continue
        sums, stream = [], None
        with zipfile.ZipFile(io.BytesIO(get(source + name + ".zip"))) as z:
            for i in z.infolist():
                base = os.path.basename(i.filename).lower()
                if i.is_dir() or base.startswith("._"):
                    continue
                if base.endswith((".bit", ".bin")):
                    stream = z.read(i)
                elif "md5" in base:
                    sums += re.findall(r"\b[0-9a-fA-F]{32}\b", z.read(i).decode("latin-1"))
        if stream is None:
            print(f"{name}: no stream in the archive")
            continue
        with open(md5, "w") as f:
            f.write("\n".join(sums) + "\n")
        with open(bit, "wb") as f:
            f.write(stream)
    print(f"{len(names)} streams in {out}")


if __name__ == "__main__":
    main()
