# Testing

[← README](../README.md)

```sh
cargo test --workspace     # unit + interop tests (interop tests need ffmpeg and ffprobe on PATH; they skip otherwise)
scripts/smoke.sh           # 36 end-to-end conversions, every output is validated by ffmpeg and ffprobe
python3 scripts/compat.py  # runs the command-line corpus in tests/compat/ through ffmpeg and fffmpeg and compares
python3 scripts/bench.py --runs 15 --out docs/BENCHMARKS.md   # head-to-head benchmark against ffmpeg; needs up to 3 GB of disk
```

The test strategy is differential: ffmpeg produces inputs and judges outputs. Typical
assertions are "every packet has the same timestamps, flags and payload hash as ffprobe
reports", "ffmpeg decodes our file to bit-identical samples" and "ffmpeg reads our file
without printing a single warning".

On macOS, `tests/blocks.rs` runs the jobs that need the most memory with an allocator that looks for memory errors, and
`scripts/check-blocks.sh` (nightly toolchain) runs that allocator's own tests with the address and the thread sanitizer and in Miri.
`FFFMPEG_BLOCKS_CLIPS=<directory>` makes the former read real clips as well.

## Command-line compatibility corpus

`tests/compat/corpus*.txt` holds command lines as they are found in the wild (shell recipes, and what
yt-dlp, pydub, moviepy, imageio, whisper, fluent-ffmpeg and ffmpeg-python run). `scripts/compat.py` runs each
one with ffmpeg and with fffmpeg (through `ffmpeg` / `ffprobe` shims on `PATH`, so pipelines and scripts run
unchanged) and compares exit status, the files written (stream layout, packet counts, decoded samples or
PSNR), and what was printed on stdout / stderr where scripts depend on it. A row fails as (a) fffmpeg fails
where ffmpeg works, (b) the output differs materially, or (c) the stdout / stderr / exit-status contract
differs. `tests/compat/known_failures.txt` lists the rows that fail today; `--check` makes the run fail on
any row that is not in that list.
`tests/compat/known_failures_no_x264.txt` has the rows that fail on top of these in a build without libx264, as the
prebuilt binaries are (`--no-x264`).

| Corpus | Rows | Same as ffmpeg 8.1.2 (macOS arm64) |
|---|---|---|
| `corpus.txt` and the files it is split into | 2,417 | 2,399 |
| `corpus-r2.txt`: subtitles, DASH / HLS options, FLV, image sequences, covers and tags, graphs with several outputs, chapters, sync and seek options, errors, broken files | 570 | 558 |
| `corpus-r3.txt`: about 200 filters with their options, sources, GIF, hashes, concat lists, more output formats | 703 | 677 |
| `corpus-r4.txt`: `overlay` formats, alpha channels, scaler flags without a change of size, `alimiter`, empty outputs, frame rate guesses; display matrices, streams that change on the way, `-isync`, `-frame_drop_threshold`, streams of unknown type | 277 | 277 |
| `corpus-r5.txt`: `-seek2any`, files that were cut off, measurements, VOC and TTA | 75 | 71 |
| `corpus-r6.txt`: E-AC-3, WavPack, G.722, SBC, the filters new in this version, filters and `overlay` with 10 and 12 bits, `-enc_time_base` | 204 | 199 |
| `corpus-r7.txt`: GIF, APNG and TIFF as they come out by default, RGB to 16-bit gray and YUV, `pal8`, `framerate`, FFV1 with 10 and 12 bits, keys with 16 bits; AAC with a program config element, bitstream filters | 107 | 106 |
| `corpus-r8.txt`: the quality of JPEG and MJPEG when none is given | 7 | 7 |
| `corpus-r9.txt`: MXF, palettes, GIF options, 16-bit `noise` / `gblur` / `cas`, chroma of 16-bit YUV, test sources | 29 | 29 |
| `corpus-r10.txt`: MPEG-1 and MPEG-2 video, program streams, `-target`, MPEG-2 in MXF | 42 | 39 |
| `corpus-r12.txt`: ASF, two passes for MPEG-1/2, codec tags in AVI, `creation_time` | 17 | 17 |
| `corpus-r13.txt`: reading ASF, sources of colours, 24-bit PCM in program streams, MPEG-2 in Matroska | 20 | 20 |
| `corpus-r14.txt`: MPEG-4 part 2 video in AVI, MP4 and Matroska | 9 | 9 |
| `corpus-order.txt`: the order of packets in the file with several inputs | 18 | 18 |
| `corpus-sync.txt`: `-fps_mode` and encoder time stamps of sources with jumps and gaps | 60 | 60 |
| `corpus-encoders.txt`: ALAC, AC-3, FFV1, MP2 | 45 | 45 |

For 17 of the passing rows the reference build of ffmpeg lacks an encoder (libvorbis, libwebp); there
the corpus only checks that FFFmpeg runs the command.

`crates/fffmpeg/tests/dropin.txt` holds a smaller set with ffmpeg's output written down, which runs with
`cargo test` and needs no ffmpeg.
