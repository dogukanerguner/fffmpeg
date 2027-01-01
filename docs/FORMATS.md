# Containers, codecs and filters

[← README](../README.md)

`fffmpeg -formats`, `-codecs` and `-filters` print the authoritative lists for your build.

## Containers

| | Read | Write |
|---|---|---|
| MP4 / MOV / M4A / 3GP (progressive, faststart, fragmented) | ✓ | ✓ |
| HEIC / HEIF and AVIF still pictures, also cut into tiles (iPhone photos), turned, mirrored or cropped | ✓ | – |
| Matroska / WebM | ✓ | ✓ |
| MPEG-TS, M2TS | ✓ | ✓ |
| HLS (read: local and `http(s)://` playlists, VOD and live, MPEG-TS / fMP4 / packed audio segments, AES-128, byte ranges; write: MPEG-TS and fMP4 segments, AES-128, master playlists, WebVTT, Low-Latency HLS) | ✓ | ✓ |
| MPEG program streams (`.mpg`, `.vob`; formats `mpeg`, `vob`, `dvd`, `svcd`, `vcd`; `-target`) | ✓ | ✓ |
| MXF (OP1a; write: MPEG-2 video and H.264 with PCM; read also other codecs by their labels) | ✓ | ✓ |
| AVI (incl. OpenDML), FLV (incl. enhanced RTMP codecs), IVF | ✓ | ✓ |
| ASF / WMV / WMA (the codecs above; Windows Media Video and Audio are copied, not decoded) | ✓ | ✓ |
| Ogg (Vorbis, Opus, FLAC, Theora, Speex) | ✓ | ✓ |
| WAV / RF64 / W64, AIFF, AU, CAF, raw PCM | ✓ | ✓ |
| FLAC, MP3, ADTS AAC, AC-3 / E-AC-3, WavPack, TTA, SBC, G.722 files | ✓ | ✓ |
| Raw H.264 / HEVC / AV1 OBU / MPEG video | ✓ | ✓ |
| Image sequences and single images (`image2`), GIF, APNG | ✓ | ✓ |
| YUV4MPEG, raw video | ✓ | ✓ |
| SRT, WebVTT, ASS/SSA subtitles | ✓ | ✓ |
| `concat` lists, `lavfi` virtual inputs | ✓ | – |
| `segment`, `framemd5`, `framecrc`, `md5`, `hash`, `null` | – | ✓ |

There are no encoders for Theora, VP8 and WMV, so `.ogv` cannot be written, and `.wmv` only with `-c copy` or another codec. They are not planned.

## Codecs

**Implemented in this repository (pure Rust, no dependencies beyond the standard ecosystem):**

| Codec | Decode | Encode |
|---|---|---|
| FLAC | ✓ | ✓ |
| ALAC encoder (16 / 20 / 24 / 32 bit, up to 8 channels) | – | ✓ |
| WavPack (lossless: 8 to 32 bit and float, any number of channels; no hybrid or DSD streams) | ✓ | ✓ |
| G.722, SBC (and mSBC) | ✓ | ✓ |
| TTA (True Audio; 8 / 16 / 24 bit; in `.tta` files only, not in Matroska) | ✓ | ✓ |
| AAC-LC | ✓ | ✓ |
| HE-AAC, HE-AAC v2 (SBR and parametric stereo; mono to 5.1; raw / MP4, ADTS, LATM) | ✓ | — |
| H.264 / AVC decoder: Baseline, Main, High, High 10, High 4:2:2 and High 4:4:4 Predictive; 4:2:0, 4:2:2, 4:4:4, RGB and gray with 8 and 10 bits; lossless; CAVLC + CABAC; frame-threaded; bit-exact with ffmpeg | ✓ | — |
| AC-3, E-AC-3 (up to 7.1 with a dependent substream; Atmos streams decode to their bed) | ✓ | ✓ (up to 5.1) |
| PCM (all integer / float variants), A-law, µ-law | ✓ | ✓ |
| ADPCM IMA WAV, ADPCM MS | ✓ | ✓ |
| MPEG-2 video (4:2:0, 4:2:2 and, decoding only, 4:4:4; frames and fields) and MPEG-1 video; threaded by slice | ✓ | ✓ |
| MPEG-4 part 2 video (Xvid, DivX 4 to 6, `mpeg4`): Simple and Advanced Simple profile with B pictures, quarter samples, global motion and interlacing; threaded by picture and row | ✓ | – |
| JPEG / MJPEG (baseline + progressive decode, baseline encode) | ✓ | ✓ |
| PNG, APNG, GIF, BMP, PNM family, QOI, TGA, TIFF | ✓ | ✓ |
| MP2 encoder (MPEG-1 / MPEG-2 layer II, 16 to 48 kHz, mono and stereo) | – | ✓ |
| FFV1 versions 0, 1 and 3 (Golomb and range coder, 8 to 16 bit, YUV / gray / RGB with alpha; threaded by slice) | ✓ | ✓ |
| Apple ProRes: Proxy, LT, 422, HQ, 4444 and 4444 XQ, alpha channel, frames and fields (`prores_ks`, `prores`, `prores_aw`); threaded by picture and slice | ✓ | ✓ |
| Raw video | ✓ | ✓ |

**Bridged from third-party libraries** (FFFmpeg provides the glue, not the codec):

| Codec | Decode | Encode | Library | Language |
|---|---|---|---|---|
| MP3 / MP2 / MP1 (the MP2 encoder is ours) | ✓ | MP3 | Symphonia, rusty_mp3 | Rust |
| Vorbis (the decoder is ours; Symphonia and lewton for floor type 0) | ✓ | ✓ | vorbis-enc | Rust |
| Opus | ✓ | ✓ | opus-pure (a copy with faster kernels, `crates/opus-pure`) | Rust |
| ALAC (decoder; the encoder is ours) | ✓ | – | Symphonia | Rust |
| AV1 | ✓ | ✓ | rav1d, rav1e | Rust + assembly |
| AV1 (encode, when the library is installed) | – | ✓ | SVT-AV1 4.x, found at build time | **C** |
| WebP | ✓ | ✓ | image-webp | Rust |
| H.264 (software encoder, when the library is installed) | – | ✓ | libx264, found at build time (**GPL**) | **C** |
| H.264 (software encoder without libx264: `libfffh264`, the default) | – | ✓ | this repository (`fffmpeg-h264enc`) | Rust |
| H.264 (`-c:v libopenh264`; fallback decoder) | ✓ | ✓ | Cisco OpenH264 | **C++** |
| H.265 / HEVC (4:0:0 to 4:4:4, 8, 10 and 12 bits; HEIC pictures) | ✓ | – | this repository (`fffmpeg-hevc`) | Rust |
| H.265 / HEVC (software encoder `libfffh265`, 4:2:0, 4:2:2, 4:4:4 and gray with 8, 10 and 12 bits; only in builds with the feature `hevcenc`) | – | ✓ | this repository (`fffmpeg-hevcenc`) | Rust |
| VP9 (decoder: profiles 0 to 3, 8, 10 and 12 bits, transparency in WebM; encoder `libfffvp9`: 4:2:0 with 8 and 10 bits, transparency) | ✓ | ✓ | this repository (`fffmpeg-vp9`, `fffmpeg-vp9enc`) | Rust |
| H.264, HEVC, ProRes (`prores_videotoolbox`), AAC (hardware / OS) | ✓ | ✓ | Apple VideoToolbox / AudioToolbox | **OS framework, macOS only** |

So: FFFmpeg is *written* in Rust, but a default build on macOS links OpenH264 (C++), calls
Apple's system codecs, and uses the SVT-AV1 shared library for AV1 encoding if the build
finds one (`brew install svt-av1`; without it AV1 is encoded by rav1e, which is much
slower; `FFFMPEG_NO_SVTAV1=1` turns the lookup off). `cargo build --no-default-features --features native`
gives a build with only the code from this repository.

The encoder and decoder name `libvpx-vp9` is served by the VP9 codec of this repository, and the log says so.
The encoder names `libopus`, `libvorbis` and `libmp3lame` exist for command line
compatibility; in a default build they are served by the Rust libraries above, not by the
C libraries of the same name. Real LAME (LGPL, C) is available behind `--features lame`.

## Filters

More than 200 filters. A selection:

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
