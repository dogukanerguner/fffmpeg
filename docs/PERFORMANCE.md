# Benchmarks

[← README](../README.md)

See [docs/BENCHMARKS.md](BENCHMARKS.md) for the full, generated table (machine,
versions, wall-clock, CPU time, output size and a correctness check per job).

The Apple M5 table (10 cores, ffmpeg 8.1.2, best of 9 alternating runs) is from a machine that was doing other work.
Between two full runs rows with all cores moved by far more than 10 %, and the one job counted as slower was 1.05× when measured
again alone (the table says which). The same benchmark runs on GitHub's Linux runners through the `Bench`
workflow (`.github/workflows/bench.yml`), by hand; the full tables are checked in:

| Machine | ffmpeg | Jobs | ≥10 % faster | within ±10 % | ≥10 % slower | Geometric mean |
|---|---|---|---|---|---|---|
| Apple M5, macOS ([table](BENCHMARKS.md)) | 8.1.2 | 93 | 85 | 7 | 1 | 2.06× |
| Intel Xeon 6975P-C, 4 vCPU, Linux x86-64 ([table](BENCHMARKS-linux-x86_64.md)) | 8.0.1 | 88 | 85 | 3 | 0 | 1.74× |
| Neoverse-N2, 4 vCPU, Linux AArch64 ([table](BENCHMARKS-linux-aarch64.md)) | 8.0.1 | 88 | 88 | 0 | 0 | 2.10× |

(GitHub assigns the CPU model per run, so compare ratios, not seconds, between runs. Best of 5 runs. The two Linux tables
are of the code of 1.0.0 before its version number was set, so they say 0.8.0 in their headers. The rows "to a file"
and "no file" of a job are twins; only the first counts in the sums. Five jobs need macOS and are left out on Linux.)
**The three ties on x86-64 are MPEG-4 part 2 decoding jobs** of Xvid-style streams (1.03–1.07×). H.265 decoding on x86-64 depends on
the processor: this run (Xeon 6975P-C) gave 1.16–1.24×, the run for 0.8.0 (Xeon 8573C) 1.07–1.13×, the one for 0.7.1 (Xeon 8370C)
was level with ffmpeg in seven such jobs (0.97–1.07×), AMD EPYC runners gave 1.12–1.17×.
MPEG-2 is 1.1–1.7× on x86-64 in this run and 1.2–2.0× on AArch64; MPEG-4 part 2 1.0–1.8× and 1.3–1.9×.
**Corrections in 0.7.1:** the row "WAV 44.1k → 48k resample" of earlier tables did not resample (its input was 48 kHz
already). The PSNR figures of the MJPEG and SVT-AV1 rows were computed against the wrong pictures. Every job is now
checked for doing what its label says, and one that does not gets no ratio.

**The closest jobs on x86-64:**

| Job | ffmpeg 8.0.1 | FFFmpeg | Speed-up |
|---|---|---|---|
| MPEG-4 part 2 decode → null, camera: rush hour 1080p25, XVID (one thread) | 1.058 s | 1.026 s | 1.03× |
| MPEG-4 part 2 decode → null, camera: crowd run 1080p50, XVID (all cores) | 0.959 s | 0.921 s | 1.04× |
| MPEG-4 part 2 decode → null, camera: rush hour 1080p25, XVID (all cores) | 0.547 s | 0.513 s | 1.07× |
| → MPEG-2 q=4, camera: crowd run 1080p50 (one thread) | 1.648 s | 1.445 s | 1.14× |
| MPEG-4 part 2 decode → null, camera: crowd run 1080p50, XVID (one thread) | 2.278 s | 1.985 s | 1.15× |
| H.265 decode → null, camera: crowd run 1080p50, 10-bit CRF 25 (all cores) | 3.449 s | 2.969 s | 1.16× |
| H.265 decode → null, camera: crowd run 1080p50, 8-bit CRF 25 (all cores) | 3.063 s | 2.648 s | 1.16× |
| H.264 decode → null, camera: rush hour 1080p25, CRF 23 (all cores) | 2.193 s | 1.880 s | 1.17× |

**H.264 decoding depends on the pictures.** The clip of the M5 table is a test pattern in which 83 % of the
macroblocks are skipped. On five clips of camera pictures (crowd run at CRF 23 and at 50 Mbit/s, rush hour, ducks,
a video call; encoded by libx264 `medium`), every decoded frame identical to ffmpeg's:

| Machine | ffmpeg | Test pattern, one thread / all cores | Camera pictures, one thread / all cores (geometric mean) |
|---|---|---|---|
| AMD EPYC 7763, 4 vCPU | 8.0.1 | 1.46× / 1.59× | 1.24× (1.16–1.48) / 1.20× (1.11–1.53) |
| Intel Xeon 6975P-C, 4 vCPU (0.5) | 8.0.1 | 1.32× / 1.41× | 1.17× (1.07–1.23) / 1.16× (1.04–1.32) |
| Neoverse-V3, 4 vCPU | 8.0.1 | 1.76× / 1.92× | 1.56× (1.40–1.69) / 1.65× (1.51–1.82) |

H.265, two clips of camera pictures encoded by libx265 `medium`, every frame identical to ffmpeg's:

| Machine | ffmpeg | 8 bits, one thread / all cores | 10 bits, one thread / all cores |
|---|---|---|---|
| Intel Xeon 6973P-C, 4 vCPU (the decoder alone) | 8.0.1 | 1.05–1.11× / 1.09–1.13× | 1.03–1.05× / 1.10–1.11× |
| AMD EPYC 7763, 4 vCPU | 8.0.1 | 1.03–1.05× / 1.04–1.06× (a tie) | 1.07–1.09× / 1.09–1.16× |
| Neoverse-V3, 4 vCPU | 8.0.1 | 1.22–1.32× / 1.41–1.46× | 1.77–1.93× / 1.82–1.96× |

In H.264 on x86-64, CABAC residual parsing takes between 9 % (rush hour) and 41 % (50 Mbit/s) of the time; it is already
in assembly and bound by a bit-serial dependency chain. Peak memory with many threads is about 1.2× ffmpeg's
(131 MB against 112 MB at 1080p on the ten cores of the M5).

**Resampling 44.1 → 48 kHz**, 16-bit stereo, output bit-identical to that of ffmpeg 8.0.1: 1.9–2.0× on x86-64 (EPYC 7763, EPYC 9V74,
Xeon 6973P-C, Xeon 8573C), 2.3× on a Neoverse-V3, 2.7× on a Neoverse-N2. (The tables up to 0.7.0 had a row with this name whose
input already was 48 kHz: it measured a copy.) **AC-3 5.1 → stereo 16 kHz**: 1.9–2.4× on the same machines.

**Multichannel resampling on x86-64** (EPYC 7763 / EPYC 9V45 runners, ffmpeg 8.0.1, not in the job
list): float 5.1 → 96 kHz 1.6×, double 5.1 → stereo 44.1 kHz 1.4–1.6×, float 7.1 → stereo 44.1 kHz
1.5–1.7×, float stereo 44.1 → 96 kHz 1.8–1.9×, with less processor time than ffmpeg (these were
0.7–1.0× before the kernels processed channels together). Little ahead:
PCM-to-PCM copies of multichannel float audio (1.1–1.2×, bound by writing the output).
The other x86 kernels (JPEG DCT + quantiser, PNG
Paeth filter, CRC-32 via PCLMULQDQ, the polyphase scaler, `hflip`, the pixel format converter
and the audio resampler; SSE2 / SSSE3 / AVX2 picked at run time, see [Building](INSTALL.md#building))
are in place and those jobs win. There is no hardware codec path on Linux (no VAAPI /
NVENC / QSV), so the hardware rows do not apply there and H.264 runs in software.

**37 jobs on the M5: fffmpeg at least 10 % faster in 32, within ±10 % in 5, at least 10 % slower in none.**
Geometric mean speed-up: audio 2.48×, container 1.49×, video 1.58×, overall 1.89×. (Measured with fffmpeg 0.1.0. Two
rows of that table are left out here because the two tools did not do the job on the label: a "resampling" of 48 kHz to
48 kHz, and an AudioToolbox encode at a constant bit rate on one side and a variable one on the other. `scripts/bench.py`
now probes what every job reads and writes and which codecs both tools use, and refuses to print a ratio when it is not
what the label says; `--audit` runs only these checks.)

| Where FFFmpeg is ahead | ffmpeg | fffmpeg | |
|---|---|---|---|
| WAV → AAC 128k (native encoder vs ffmpeg's native `aac`) | 2.31 s | 0.29 s | 8.1× |
| `loudnorm`, 5 min stereo (bit-identical output) ¹ | 7.65 s | 1.36 s | 5.6× |
| 1080p → MJPEG | 0.35 s | 0.10 s | 3.4× |
| AC-3 5.1 decode | 0.53 s | 0.16 s | 3.3× |
| `gblur`, 1080p | 1.27 s | 0.39 s | 3.3× |
| WAV → FLAC (bit-exact output) | 0.42 s | 0.13 s | 3.2× |
| MP3 decode | 0.37 s | 0.11 s | 3.2× |
| HE-AAC v1 decode | 0.29 s | 0.10 s | 3.0× |
| AAC-LC decode | 0.18 s | 0.07 s | 2.7× |
| WAV → MP3 128k (rusty_mp3 vs libmp3lame) ² | 2.09 s | 0.82 s | 2.6× |
| `eq` + `hue` + `unsharp`, 1080p | 0.98 s | 0.40 s | 2.5× |
| E-AC-3 5.1 decode | 0.38 s | 0.16 s | 2.3× |
| `atempo=1.25` | 0.24 s | 0.11 s | 2.2× |
| MJPEG decode, PNG decode, 1080p → 720p lanczos, thumbnail from a seek | | | 2.0–2.1× |
| 720p → GIF ³ | 0.06 s | 0.03 s | 1.9× |
| 1080p → 720p bicubic, WAV → Opus (opus-pure vs libopus) ² | | | 1.7–1.8× |
| **H.264 decode of a static test pattern, one thread** (bit-exact output) | 3.65 s | 2.47 s | 1.47× |
| AC-3 5.1 → stereo 16 kHz WAV | 0.33 s | 0.22 s | 1.46× |
| Remuxing (MP4 ↔ MKV, MP4 → TS), jobs of about 40 ms | | | 1.4–1.7× |
| FLAC decode, EQ + compressor chain | | | 1.4× |
| 1080p → H.264 software (OpenH264 vs libx264 veryfast) ², PNG encode | | | 1.25× |
| **H.264 decode of a static test pattern, all cores** (bit-exact output) | 0.90 s | 0.74 s | 1.22× |
| Upscale, `hstack` graph | | | 1.12–1.16× |

| A tie | |
|---|---|
| Hardware H.264 / HEVC transcoding | 1.00–1.01× — both tools drive the same Apple encoder |
| AV1 encoding | 1.01–1.02× — both tools drive the same SVT-AV1 library |
| HE-AAC v2 decode | 1.08× |
| H.264 encoding with libx264 (not in the table) | a tie — the same library, byte-identical output |

¹ Same algorithm as ffmpeg's `loudnorm` (192 kHz internally) since the filter was rewritten for parity; before that it measured 9.4× with a different algorithm. Output is bit-identical to ffmpeg's in this job (ffmpeg 8.1.2, macOS arm64).
² Different encoders / decoders on the two sides, as labelled. These rows compare what each tool gives you
by default, not two implementations of the same algorithm; quality and file size differ too (see the full table:
the OpenH264 encode is 1.3 dB below x264 at the same size).
³ Same decoded pictures and the same size within 0.1 %.
