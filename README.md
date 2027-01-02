# FFFmpeg

**F**ast · **F**orward · **F**earless — a media toolkit written in Rust that speaks the
`ffmpeg` command line.

```sh
fffmpeg -i input.mov output.mp4
fffmpeg -i in.mkv -c copy -ss 10 -t 30 clip.mp4
fffmpeg -ss 1:23.4 -to 4:56.7 -i in.mp4 -c:v smart -c:a copy cut.mp4   # exact cut, nearly as fast as a copy
fffmpeg -i in.mp4 -vf "scale=1280:-2,eq=contrast=1.1" -c:v h264 -b:v 2M -c:a aac out.mp4
fffmpeg -f lavfi -i testsrc=d=5:s=1280x720:r=30 -f lavfi -i sine=f=440:d=5 out.mkv
fffprobe -v error -show_format -show_streams -of json input.mp4
```

> FFFmpeg is an independent project. It is **not** affiliated with, endorsed by, or derived
> from the FFmpeg project, and contains no FFmpeg source code. "FFmpeg" is a trademark of
> Fabrice Bellard. FFFmpeg re-implements the *command line interface* and the file formats
> from their public specifications; the system `ffmpeg` binary is used only as a test oracle.

## Status — read this first

FFFmpeg is **version 1.6**: a working transcoder with a broad feature set, not a
drop-in replacement for every ffmpeg use case. FFmpeg is twenty-five years of work by
hundreds of people; this project covers the common paths and says where it does not.
Every figure below is measured with ffmpeg as the referee; the sections further down have the tables.

**Ahead of ffmpeg**

* Speed, in the [benchmark tables](docs/PERFORMANCE.md) of three machines: at least 10 % faster in 85 of 88 jobs on Linux x86-64 and in
  88 of 88 on Linux AArch64 (ffmpeg 8.0.1), in 85 of 93 on an Apple M5 (ffmpeg 8.1.2). Audio jobs are 2.4–3.0× as fast, remuxing 2.5–3.9×.
* Exact cuts of H.264 and H.265 without encoding everything: [`-c:v smart`](docs/COMMAND-LINE.md#exact-cuts-without-encoding-everything--cv-smart) copies what it can and codes only
  the pictures at the ends anew (these are not lossless). One minute out of a ten-minute 1080p file took 0.30 s (H.264); ffmpeg took 25.2 s with libx264 `medium`,
  3.4 s with `ultrafast` and 6.0 s with Apple's hardware encoder (Apple M5). The same option joins parts of files and applies filters to a few seconds, a logo or
  a fade, without encoding the rest: 11 and 15 times as fast as ffmpeg with `medium` in the [one example measured of each](docs/COMMAND-LINE.md#exact-cuts-without-encoding-everything--cv-smart), 1.3 times with `ultrafast`, whose files are 2.5 times as large.
* Decoders written here give ffmpeg's pictures bit for bit: H.264, H.265 (all 147 conformance streams), MPEG-2, MPEG-4 part 2,
  and are faster on every machine of the tables except where listed under "level" and "behind".
* Apple ProRes on every platform, written here: on three 1080p clips `prores_ks` gave files 0–8 % smaller than ffmpeg's with 0.9–6.3 dB more PSNR at the same profile, for 0.3 to 0.6 times the
  processor time (Apple M5). On nearly lossless 4444 material it is up to 0.6 dB behind.
* VP9 on every platform, written here, for WebM with and without transparency: on six clips `libfffvp9` needed 13–37 % fewer bits than libvpx-vp9 at equal PSNR (luma and chroma) and 20–43 % fewer at equal SSIM,
  for 0.63–0.86 times the processor cycles (`-deadline good -cpu-used 2`, one pass, Apple M5). Elapsed time is level, and so are transparent files.
* H.265 on every platform, written here: on seven clips it was not tuned on, `libfffh265` needed 10–47 % fewer bits than libx265 at `-preset medium`, by PSNR, SSIM and VMAF (means 25, 26 and 28 %), in 0.82–0.88 times the elapsed time
  on four clips (Apple M5, all cores). The gain shrinks at slower presets; flat shapes with hard edges are better with libx265 ([tables](docs/COMMAND-LINE.md#h265-encoding-libfffh265)).
* `libfffh264 -guided auto` uses what an H.264 source already knows when it is transcoded again: up to a third fewer bits on low bit rate sources, little or nothing on good ones ([details](docs/COMMAND-LINE.md)).
* The native H.264 encoder `libfffh264` needs 3–32 % fewer bits than libx264 at equal quality and the same preset, both at their defaults
  (with the same `-tune` on both sides it is level at `medium` and `slow`), and from `veryfast` on takes 0.55–0.86 times libx264's time ([tables](docs/COMMAND-LINE.md)).
  Single clips can differ: on one of motion graphics, with `-preset faster`, it needs 16 % fewer bits at equal PSNR but 4 % more at equal SSIM, and circular gradients that turn need more bits (one clip: 28 % more bytes and 1.1 dB less at the same CRF).
* Things ffmpeg does not have: see [the list](#things-ffmpeg-does-not-have).

**Level with ffmpeg** (within ±10 %, or depending on the processor)

* VP9 decoding with one thread: 0.97–1.08 times ffmpeg's processor time. With all cores it takes 0.6–1.05 times the elapsed time, for up to 1.4 times the processor time (three 1080p clips, one at two bit rates, Apple M5).
* H.265 decoding on some x86-64 processors: with one thread on Ice Lake Xeons, and 8-bit streams on an EPYC 7763.
* MPEG-4 part 2 decoding of Xvid-style streams on x86-64 (1.03–1.15×; one EPYC 9V45 run gave 0.96× on all cores).
* `libfffh264 -preset superfast` against libx264 on x86-64 (0.95–1.05 times its time).
* `libfffh265 -preset superfast` against libx265: 0.85–1.05 times its elapsed time (Apple M5).
* Jobs where both tools drive the same encoder (SVT-AV1, Apple's hardware encoders and AudioToolbox): 1.01–1.05×.

**Behind**

* `libfffh265` at `slow` and slower: little or no gain over libx265 on single camera clips by VMAF.
* `libfffh264 -preset ultrafast` on x86-64 takes 1.4–1.6 times as long as libx264 (for about a third fewer bits), and 1.0–1.1 times on AArch64.
* With `-b:v` or `-maxrate` the native H.264 encoder codes one picture after the other; coding several at a time cost 0.1–0.4 dB there and was taken out.
* The AAC encoder: transients (castanets, drums) are worse than ffmpeg's at equal bit rate, by a wide margin at low sample rates; below 22 kHz
  its default bit rate is lower than ffmpeg's, with lower quality.
* Peak memory: H.264 decoding with many threads about 1.2× ffmpeg's; AV1 decoding alone 146 MB against 108 MB.
* MPEG-4 part 2: error concealment is weaker than ffmpeg's, and streams of old Xvid and DivX versions whose rounding cannot be told are refused.

**Missing**

* No MPEG-4 part 2 encoder, no WMV or WMA decoder, and the rest of
  [Known limitations](docs/LIMITATIONS.md). Roughly 1.5 % of the [command-line corpus](docs/TESTING.md#command-line-compatibility-corpus) differs from ffmpeg (4547 of 4612 rows pass).
* Never tried: Low-Latency HLS in Safari and Apple's players, live ingest of YouTube, Twitch and Facebook (no account was used), real cameras,
  HTTP/2, multicast across routers or on Windows. SRTP exists for `srtp://`, not inside `rtsp://`.
* After 0.8.0 no container image is pushed to a registry; `packaging/docker` builds it.

Speed claims come only from tables generated by `scripts/bench.py`, which you can run yourself.

## Install

```sh
curl -fsSL --retry 3 https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.sh | sh   # macOS, Linux
brew install dogukanerguner/fffmpeg/fffmpeg                                                           # Homebrew
```

```powershell
irm https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.ps1 | iex                  # Windows
```

The installer verifies the SHA-256 checksum, copies `fffmpeg` and `fffprobe` to `~/.local/bin` and needs no `sudo`.
Scoop, `.deb`, `.rpm`, cargo-binstall, platform requirements and what the prebuilt binaries leave out
(SVT-AV1, libx264): [docs/INSTALL.md](docs/INSTALL.md).

From source: `cargo build --release` (needs a C/C++ compiler, and nasm on x86-64), or
`cargo build --release --no-default-features --features native` for only the code in this repository.

## What is in the box

* **Containers:** MP4 / MOV, Matroska / WebM, MPEG-TS, HLS (with Low-Latency HLS), DASH, MXF, AVI, FLV, ASF, Ogg, WAV, FLAC, MP3,
  image sequences, GIF, subtitles, and more.
* **Codecs written here in Rust:** H.264 (decoder and the encoder `libfffh264`), H.265 (decoder and the encoder `libfffh265`), VP9 (decoder and the encoder `libfffvp9`),
  Apple ProRes, MPEG-2, MPEG-4 part 2 decoder, AAC, AC-3 / E-AC-3, FLAC, ALAC, WavPack, FFV1, JPEG, PNG and other pictures, PCM.
* **Bridged:** AV1 (rav1d, rav1e, SVT-AV1), Opus, Vorbis, MP3, WebP, OpenH264, libx264 when installed, Apple's hardware codecs on macOS.
* **More than 200 filters** in ffmpeg's syntax, with complex graphs and its expression language.
* **Streaming:** RTMP, SRT, RTSP, RTP / SRTP, WHIP, HLS and DASH outputs.
* `fffprobe` with ffprobe's options and output formats.

`fffmpeg -formats`, `-codecs` and `-filters` print the authoritative lists for your build.

### Things ffmpeg does not have

* **`-c:v smart`** — exact cuts, joins and filters on a few seconds of H.264 and H.265 that copy every picture
  they can and encode only those that change ([how it works](docs/COMMAND-LINE.md#exact-cuts-without-encoding-everything--cv-smart)).
* **`-plan`** — a dry run: prints the stream mapping and what each stream would be
  transcoded to, without creating any file.
* **`-chunks N|auto`** — chunk-parallel encoding. The video is cut into chunks that are
  encoded by independent encoder instances on all cores and stitched back in order. This
  helps encoders that do not scale across cores on their own (software AV1 in particular).
  Each chunk starts with a keyframe, so the output is a normal stream.
* **Order-preserving parallel decoding** for codecs with independent packets (PNG, JPEG,
  FLAC, BMP, TIFF, QOI, …), on by default.
* **Chunk-parallel audio decoding**: MP3 and AAC files are parsed serially and rendered
  on all cores.
* **Parallel PNG**: PNG files are compressed in bands on all cores, by a deflate encoder of our own. Files written this way
  carry a small ancillary chunk (`ffBD`) that lets FFFmpeg decode them in parallel too;
  every other PNG reader ignores it.

## Benchmarks

Generated by `scripts/bench.py`, which you can run yourself; every job is checked against ffmpeg's output.

| Machine | ffmpeg | Jobs | ≥10 % faster | within ±10 % | ≥10 % slower | Geometric mean |
|---|---|---|---|---|---|---|
| Apple M5, macOS ([table](docs/BENCHMARKS.md)) | 8.1.2 | 93 | 85 | 7 | 1 | 2.06× |
| Intel Xeon 6975P-C, 4 vCPU, Linux x86-64 ([table](docs/BENCHMARKS-linux-x86_64.md)) | 8.0.1 | 88 | 85 | 3 | 0 | 1.74× |
| Neoverse-N2, 4 vCPU, Linux AArch64 ([table](docs/BENCHMARKS-linux-aarch64.md)) | 8.0.1 | 88 | 88 | 0 | 0 | 2.10× |

The Linux machines ran nothing else; the M5 was busy, and its one slower job was 1.05× when measured again alone.
What the numbers mean, the closest jobs, and H.264 / H.265 by processor: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Documentation

| | |
|---|---|
| [Website](https://dogukanerguner.github.io/fffmpeg/) | overview and quick start |
| [docs/INSTALL.md](docs/INSTALL.md) | every way to install, platform requirements, building |
| [docs/FORMATS.md](docs/FORMATS.md) | containers, codecs (which are native, which are bridged) and filters |
| [docs/COMMAND-LINE.md](docs/COMMAND-LINE.md) | options, the native H.264 encoder and its measurements, streaming |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | benchmark notes; full tables for [M5](docs/BENCHMARKS.md), [Linux x86-64](docs/BENCHMARKS-linux-x86_64.md), [Linux AArch64](docs/BENCHMARKS-linux-aarch64.md) |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | everything known not to work or to differ from ffmpeg |
| [docs/TESTING.md](docs/TESTING.md) | the test suite and the command-line compatibility corpus |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the contracts between the crates |
| [CHANGELOG.md](CHANGELOG.md) | what changed in each version |

## Layout

```
crates/
  fffmpeg-core/           data model, traits, registry, I/O, bit readers, pixel conversion, expressions
  fffmpeg/                the engine: CLI parsing, filter graph, threaded pipeline, fffmpeg + fffprobe binaries
  fffmpeg-mp4, -matroska, -mpegts, -formats, -audio, -pcm, -image, -jpeg, -raw     containers + native codecs
  fffmpeg-aac             native AAC-LC encoder, AAC-LC / HE-AAC / HE-AAC v2 decoder
  fffmpeg-vorbis          native Vorbis decoder
  fffmpeg-vfilters, -vfx, -afilters                                              filters
  fffmpeg-codecs-audio, -codecs-video, -videotoolbox                             bridges
docs/ARCHITECTURE.md      the contracts between the crates
```

Every crate exposes `pub fn register(reg: &mut Registry)`; the engine only knows the traits
in `fffmpeg-core` (`Demuxer`, `Muxer`, `Decoder`, `Encoder`, `Filter`). The pipeline runs one
thread per stage — demux, decode, filter graph, encode, mux — connected by bounded channels.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

The SBR tables of the HE-AAC decoder (QMF window, noise table, Huffman tables) are the values of
ISO/IEC 14496-3 and were transcribed from the Apache-2.0 licensed libxaac table sources.

Third-party libraries keep their own licenses (MPL-2.0 for Symphonia, BSD for OpenH264,
rav1e, rav1d, opus-pure and vorbis-enc; GPL-2.0-or-later for libx264, which is linked only
when it is found at build time and makes the resulting binary GPL). OpenH264 is compiled from source; if you
redistribute binaries that contain an H.264 encoder, patent licensing (MPEG LA / Via LA)
is your responsibility — Cisco's patent grant covers only the binaries Cisco distributes.
