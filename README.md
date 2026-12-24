# FFFmpeg

**F**ast · **F**orward · **F**earless — a media toolkit written in Rust that speaks the
`ffmpeg` command line.

```sh
fffmpeg -i input.mov output.mp4
fffmpeg -i in.mkv -c copy -ss 10 -t 30 clip.mp4
fffmpeg -i in.mp4 -vf "scale=1280:-2,eq=contrast=1.1" -c:v h264 -b:v 2M -c:a aac out.mp4
fffmpeg -f lavfi -i testsrc=d=5:s=1280x720:r=30 -f lavfi -i sine=f=440:d=5 out.mkv
fffprobe -v error -show_format -show_streams -of json input.mp4
```

> FFFmpeg is an independent project. It is **not** affiliated with, endorsed by, or derived
> from the FFmpeg project, and contains no FFmpeg source code. "FFmpeg" is a trademark of
> Fabrice Bellard. FFFmpeg re-implements the *command line interface* and the file formats
> from their public specifications; the system `ffmpeg` binary is used only as a test oracle.

## Status — read this first

FFFmpeg is **version 0.1**: a working transcoder with a broad feature set, not a
drop-in replacement for every ffmpeg use case. FFmpeg is twenty-five years of work by
hundreds of people; this project covers the common paths and is honest about the rest.

* What works is listed below and is checked against ffmpeg in the test suite.
* What does not work is listed under [Known limitations](#known-limitations).
* Speed claims come only from [docs/BENCHMARKS.md](docs/BENCHMARKS.md), which is generated
  by a script you can run yourself. FFFmpeg is faster than ffmpeg on some jobs and
  slower on others; both are in the table.

## What is in the box

`fffmpeg -formats`, `-codecs` and `-filters` print the authoritative lists for your build.

### Containers

| | Read | Write |
|---|---|---|
| MP4 / MOV / M4A / 3GP (progressive, faststart, fragmented) | ✓ | ✓ |
| Matroska / WebM | ✓ | ✓ |
| MPEG-TS, M2TS | ✓ | ✓ |
| HLS (MPEG-TS segments, local playlists) | ✓ | ✓ |
| AVI (incl. OpenDML), FLV (incl. enhanced RTMP codecs), IVF | ✓ | ✓ |
| Ogg (Vorbis, Opus, FLAC, Theora, Speex) | ✓ | ✓ |
| WAV / RF64 / W64, AIFF, AU, CAF, raw PCM | ✓ | ✓ |
| FLAC, MP3, ADTS AAC, AC-3 / E-AC-3 elementary streams | ✓ | ✓ |
| Raw H.264 / HEVC / AV1 OBU / MPEG video | ✓ | ✓ |
| Image sequences and single images (`image2`), GIF, APNG | ✓ | ✓ |
| YUV4MPEG, raw video | ✓ | ✓ |
| SRT, WebVTT, ASS/SSA subtitles | ✓ | ✓ |
| `concat` lists, `lavfi` virtual inputs | ✓ | – |
| `segment`, `framemd5`, `framecrc`, `md5`, `hash`, `null` | – | ✓ |

### Codecs

**Implemented in this repository (pure Rust, no dependencies beyond the standard ecosystem):**

| Codec | Decode | Encode |
|---|---|---|
| FLAC | ✓ | ✓ |
| AAC-LC | ✓ | ✓ |
| PCM (all integer / float variants), A-law, µ-law | ✓ | ✓ |
| ADPCM IMA WAV, ADPCM MS | ✓ | ✓ |
| JPEG / MJPEG (baseline + progressive decode, baseline encode) | ✓ | ✓ |
| PNG, APNG, GIF, BMP, PNM family, QOI, TGA, TIFF | ✓ | ✓ |
| Raw video | ✓ | ✓ |

**Bridged from third-party libraries** (FFFmpeg provides the glue, not the codec):

| Codec | Decode | Encode | Library | Language |
|---|---|---|---|---|
| MP3 / MP2 / MP1 | ✓ | MP3 | Symphonia, rusty_mp3 | Rust |
| Vorbis | ✓ | ✓ | Symphonia, lewton, vorbis-enc | Rust |
| Opus | ✓ | ✓ | opus-pure | Rust |
| ALAC | ✓ | – | Symphonia | Rust |
| AV1 | ✓ | ✓ | rav1d, rav1e | Rust + assembly |
| AV1 (encode, when the library is installed) | – | ✓ | SVT-AV1 4.x, found at build time | **C** |
| WebP | ✓ | ✓ | image-webp | Rust |
| H.264 (software) | ✓ | ✓ | Cisco OpenH264 | **C++** |
| H.264, HEVC, ProRes, AAC (hardware / OS) | ✓ | ✓ | Apple VideoToolbox / AudioToolbox | **OS framework, macOS only** |

So: FFFmpeg is *written* in Rust, but a default build on macOS links OpenH264 (C++), calls
Apple's system codecs, and uses the SVT-AV1 shared library for AV1 encoding if the build
finds one (`brew install svt-av1`; without it AV1 is encoded by rav1e, which is much
slower; `FFFMPEG_NO_SVTAV1=1` turns the lookup off). `cargo build --no-default-features --features native`
gives a build with only the code from this repository.

The encoder names `libopus`, `libvorbis` and `libmp3lame` exist for command line
compatibility; in a default build they are served by the Rust libraries above, not by the
C libraries of the same name. Real LAME (LGPL, C) is available behind `--features lame`.

### Filters

About 175 filters. A selection:

* **Video:** `scale`, `crop`, `pad`, `hflip`, `vflip`, `transpose`, `rotate`, `format`, `fps`,
  `setpts`, `trim`, `select`, `overlay`, `hstack`, `vstack`, `xstack`, `blend`, `concat`,
  `split`, `tile`, `eq`, `hue`, `lut`, `curves`, `colorbalance`, `gblur`, `boxblur`,
  `unsharp`, `hqdn3d`, `yadif`, `drawbox`, `drawtext`, `chromakey`, `colorkey`, `psnr`,
  `ssim`, `palettegen`, `paletteuse`, …
* **Audio:** `aresample`, `aformat`, `pan`, `volume`, `atrim`, `amix`, `amerge`, `afade`,
  `acrossfade`, `atempo`, `equalizer` and the other biquads, `firequalizer`, `acompressor`,
  `agate`, `alimiter`, `compand`, `dynaudnorm`, `loudnorm`, `ebur128`, `silencedetect`,
  `silenceremove`, `aecho`, `chorus`, `flanger`, `afftdn`, `showwaves`, `showspectrum`, …
* **Sources:** `testsrc`, `testsrc2`, `color`, `smptebars`, `mandelbrot`, `sine`,
  `anoisesrc`, `aevalsrc`, …

Filter graphs use ffmpeg's syntax, including labelled complex graphs
(`-filter_complex "[0:v][1:v]overlay[out]" -map "[out]"`) and ffmpeg's expression language.

### Command line

The usual options work as in ffmpeg: `-i`, `-f`, `-c[:spec]`, `-map`, `-ss`, `-t`, `-to`,
`-vf`, `-af`, `-filter_complex`, `-b`, `-q`, `-r`, `-s`, `-pix_fmt`, `-ar`, `-ac`,
`-frames`, `-vn/-an/-sn`, `-metadata`, `-map_metadata`, `-map_chapters`, `-disposition`,
`-shortest`, `-stream_loop`, `-re`, `-itsoffset`, `-fs`, `-y/-n`, `-loglevel`, `-progress`,
`-stats`, `-benchmark`, and pass-through of codec / muxer private options (`-crf`,
`-preset`, `-movflags`, `-hls_time`, …).

`fffprobe` supports `-show_format`, `-show_streams`, `-show_packets`, `-show_chapters`,
`-show_entries`, `-select_streams`, `-count_packets` and the `default`, `json`, `csv`,
`flat` and `compact` writers.

### Things ffmpeg does not have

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
* **GOP-parallel software H.264 decoding**: the stream is split at IDR frames and the
  groups are decoded on all cores (see the limitations for what this costs in memory).
* **Parallel PNG**: PNG files are compressed in bands on all cores. Files written this way
  carry a small ancillary chunk (`ffBD`) that lets FFFmpeg decode them in parallel too;
  every other PNG reader ignores it.

## Building

```sh
cargo build --release            # everything (needs a C/C++ compiler for OpenH264 and the AV1 assembly)
cargo build --release --no-default-features --features native   # only the code in this repository
```

The binaries are `target/release/fffmpeg` and `target/release/fffprobe`.

Feature groups of the `fffmpeg` crate:

| Feature | Default | Contents |
|---|---|---|
| `native` | ✓ | All containers, filters and the codecs implemented in this repository |
| `bridges` | ✓ | Third-party codec libraries (Symphonia, Opus, MP3, Vorbis, OpenH264, rav1e, rav1d, SVT-AV1 if installed, WebP) |
| `hardware` | ✓ | VideoToolbox / AudioToolbox on macOS (compiles to nothing elsewhere) |
| `vpx-experimental` | – | Software VP8 / VP9 decoders. Off by default: the two backing crates are very new and have not been audited |

Development happens on macOS / Apple Silicon. Linux and Windows are built in CI; the
hardware codecs are macOS-only, so on other platforms H.264 uses OpenH264 and there is no
HEVC or ProRes codec yet.

## Testing

```sh
cargo test --workspace     # unit + interop tests (interop tests need ffmpeg and ffprobe on PATH; they skip otherwise)
scripts/smoke.sh           # 36 end-to-end conversions, every output is validated by ffmpeg and ffprobe
python3 scripts/bench.py   # head-to-head benchmark against ffmpeg, writes the table in docs/BENCHMARKS.md
```

The test strategy is differential: ffmpeg produces inputs and judges outputs. Typical
assertions are "every packet has the same timestamps, flags and payload hash as ffprobe
reports", "ffmpeg decodes our file to bit-identical samples" and "ffmpeg reads our file
without printing a single warning".

## Benchmarks

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the full, generated table (machine,
versions, wall-clock, CPU time, output size and a correctness check per job).

Measured on an Apple M5 (10 cores) against ffmpeg 8.1.2, best of 15 alternating runs.
The machine was not idle, and rows moved by up to about ±15 % between two full runs
(short jobs by more), so treat differences smaller than that as a tie.

**34 jobs: fffmpeg at least 10 % faster in 27, within ±10 % in 6, at least 10 % slower in 1.**
Geometric mean speed-up: audio 2.66×, container 1.51×, video 1.41×, overall 1.77×.

| Where FFFmpeg is ahead | ffmpeg | fffmpeg | |
|---|---:|---:|---:|
| `loudnorm`, 5 min stereo ¹ | 7.05 s | 0.73 s | 9.6× |
| WAV → AAC 128k (native encoder vs ffmpeg's native `aac`) | 2.05 s | 0.24 s | 8.6× |
| 1080p → MJPEG | 0.33 s | 0.09 s | 3.6× |
| MP3 decode | 0.21 s | 0.06 s | 3.6× |
| WAV → FLAC (bit-exact output) | 0.38 s | 0.11 s | 3.3× |
| AAC decode | 0.18 s | 0.06 s | 3.1× |
| `gblur`, 1080p | 1.22 s | 0.39 s | 3.1× |
| `eq` + `hue` + `unsharp`, 1080p | 0.70 s | 0.24 s | 3.0× |
| 44.1 → 48 kHz resample | 0.07 s | 0.03 s | 2.7× |
| WAV → MP3 128k (rusty_mp3 vs libmp3lame) ² | 1.76 s | 0.75 s | 2.3× |
| `atempo=1.25` | 0.25 s | 0.11 s | 2.2× |
| PNG decode, MJPEG decode | | | 2.1× |
| 1080p → 720p scale (bicubic, lanczos) | | | 1.6–1.8× |
| WAV → Opus (opus-pure vs libopus) ² | 1.40 s | 0.85 s | 1.6× |
| 720p → GIF ³ | 0.05 s | 0.03 s | 1.6× |
| Remuxing (MP4 ↔ MKV, MP4 → TS), jobs of about 50 ms | | | 1.4–1.7× |
| FLAC decode, PNG encode | | | 1.4–1.5× |
| 1080p → H.264 software (OpenH264 vs libx264 veryfast) ² | 0.63 s | 0.50 s | 1.3× |

| Where ffmpeg is ahead | ffmpeg | fffmpeg | |
|---|---:|---:|---:|
| H.264 software decode (OpenH264 vs ffmpeg's decoder) ² | 0.71 s | 1.76 s | 0.40× |

| A tie | |
|---|---|
| Hardware H.264 / HEVC transcoding | 0.99–1.00× — both tools drive the same Apple encoder |
| AV1 encoding | 1.00× — both tools drive the same SVT-AV1 library and write the same bytes |
| H.264 hardware decode, EQ + compressor chain, upscale, `hstack` graph | 0.95–1.13× |

¹ Not the same algorithm: ffmpeg's `loudnorm` resamples to 192 kHz internally, FFFmpeg's works at the input rate.
The outputs are both valid R128-normalised audio but are not sample-identical.
² Different encoders / decoders on the two sides, as labelled. These rows compare what each tool gives you
by default, not two implementations of the same algorithm; quality and file size differ too (see the full table:
the OpenH264 encode is 1.3 dB below x264 at the same size).
³ FFFmpeg computes a palette per frame; ffmpeg's default GIF path uses a fixed palette. FFFmpeg's file is larger.

## Known limitations

This list is long on purpose.

**Missing entirely**

* Network protocols: no `http://`, `rtmp://`, `rtsp://`, `srt://`, `udp://` input or output. Files and pipes only.
* Devices: no camera, microphone or screen capture.
* Codecs: no HEVC, ProRes or VP8/VP9 *software* codecs; no MPEG-2 / MPEG-4 Part 2 video decoders or
  encoders, no AC-3 / E-AC-3 / DTS / TrueHD audio codecs (those streams can be copied, not transcoded);
  no VP8/VP9 encoder; no 10-bit H.264; no HE-AAC (SBR/PS) — the AAC-LC core is decoded at half rate;
  no interlaced H.264 in the software decoder.
* Bitmap subtitles (DVD, PGS, DVB) can be copied but not rendered or converted; there is no `subtitles`/`ass` burn-in filter.
* No `-hwaccel` selection logic: on macOS the hardware codecs are simply preferred; elsewhere there is no hardware path.
* Filter timeline editing (`enable=`), `sendcmd`, `zmq`, and several hundred of ffmpeg's less common filters.
* Two-pass rate control (`-pass`), `-copyts`, `-vsync`/`-fps_mode` modes other than the default, `-attach`, `-dump_attachment`.

**Works, with caveats**

* **Software H.264 decoding is slow**: OpenH264 is single-threaded. FFFmpeg decodes groups of pictures in parallel, which
  brings it from about 10× to about 2.5× slower than ffmpeg's decoder at 1080p, uses roughly twice the CPU time and can
  hold up to about 1.5 GiB of decoded frames. Streams with very long GOPs fall back to one thread. On macOS the hardware
  decoder is used by default, so this only matters with `-c:v libopenh264` before `-i` or on other platforms.
  It is also not bit-exact with ffmpeg on B-frames (differences of at most 3 code values, PSNR ≥ 60 dB).
* **AV1 encoding depends on what is installed**: with the SVT-AV1 library the speed matches ffmpeg's `libsvtav1` (same
  library, same output). Without it rav1e is used, which measured about 20× slower. SVT-AV1 4.1 itself can deadlock when
  many encoders run at once on an overloaded machine; the same hang was reproduced with ffmpeg.
* **MP3 timestamps** start at 0, where ffmpeg reports a start time of 0.025 s (the decoder delay), so `-ss` on MP3
  input lands 1105 samples away from ffmpeg's cut.
* **Colour, blur, deinterlace, keying and drawing filters are 8-bit only.** There are no 10/12/16-bit paths yet;
  higher bit depth input is converted down before these filters.
* **`bwdif`** is several times slower than ffmpeg's; `yadif` is the faster deinterlacer here.
* **Interlacing flags are not carried on frames**, so `yadif` / `bwdif` with `parity=auto` assume top field first
  and `deint=interlaced` behaves like `deint=all`.
* **`drawtext`** uses a built-in stroke font unless `fontfile=` is given; there is no text shaping, no lookup by
  font name, and its output has not been compared with ffmpeg's (the reference build has no `drawtext`).
* **Per-frame metadata** (`lavfi.psnr.*`, `lavfi.cropdetect.*`, …) is not exported; the analysis filters only log.
* `palettegen` / `paletteuse` produce their own palette order and dither patterns, not ffmpeg's.
* **Not sample-identical to ffmpeg by design**: `loudnorm`, `afftdn`, `alimiter`, `dynaudnorm` (compress mode),
  the audio visualisers, `anoisesrc`, and the test pattern sources (`testsrc`, `testsrc2`, `smptebars`, …) are
  independent implementations with the same options, not clones.
* **Gapless audio**: packets carry no side data, so encoder delay / padding travels as `initial_padding` plus
  shortened packet durations. This is exact for sample-accurate time bases and accurate to ≤ 0.5 ms otherwise.
* **MP4**: files larger than 4 GiB use the 64-bit box paths, which have unit tests but have never been exercised
  on a real file of that size. Encrypted files and multi-edit edit lists are not supported.
* **Channel layouts** are inferred from the channel count; custom layouts are not preserved.
* **Endless filter outputs** (`apad` without a length, `aloop=-1`, `loop=-1`) are not supported.
* AAC quality has been measured with objective metrics on synthetic signals only; no listening tests were done.

## Layout

```
crates/
  fffmpeg-core/           data model, traits, registry, I/O, bit readers, pixel conversion, expressions
  fffmpeg/                the engine: CLI parsing, filter graph, threaded pipeline, fffmpeg + fffprobe binaries
  fffmpeg-mp4, -matroska, -mpegts, -formats, -audio, -pcm, -image, -jpeg, -raw     containers + native codecs
  fffmpeg-aac             native AAC-LC encoder / decoder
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

Third-party libraries keep their own licenses (MPL-2.0 for Symphonia, BSD for OpenH264,
rav1e, rav1d, opus-pure and vorbis-enc). OpenH264 is compiled from source; if you
redistribute binaries that contain an H.264 encoder, patent licensing (MPEG LA / Via LA)
is your responsibility — Cisco's patent grant covers only the binaries Cisco distributes.
