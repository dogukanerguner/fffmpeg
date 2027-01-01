# Known limitations

[← README](../README.md)

This list is long on purpose.

**Missing entirely**

* Network protocols: `rtmp(s)://`, `rtsp(s)://`, `rtp://`, `srtp://`, `srt://`, `http(s)://`, `udp://`, `tcp://` and `unix:` work for
  input and output, `icecast://` and `-f whip` (WebRTC) for output, `-f whep` for input (see the sections above). Everything else is missing: no
  SRTP with `rtsp://`, no `rist://`, no MPEG-DASH (`.mpd`) input, no SAMPLE-AES / DRM, no HTTP/2.
* Devices: no camera, microphone or screen capture.
* Codecs: no HEVC encoder in software in the default build (the feature `hevcenc` adds
  [`libfffh265`](COMMAND-LINE.md#h265-encoding-libfffh265-not-in-the-default-build)), and of H.265 no 14 and 16 bits, no screen content and
  scalable extensions; no VP8 decoder; no MPEG-4 part 2 video
  encoder, no DTS / TrueHD audio codecs (those streams can be copied, not transcoded);
  E-AC-3 enhanced coupling is not supported (as in ffmpeg), and the E-AC-3 encoder always writes six blocks per
  frame, so it refuses the bit rates above 2048 words per frame that ffmpeg reaches with shorter frames;
  no VP8 encoder; the VP9 encoder codes 4:2:0 with 8 and 10 bits only; no HE-AAC encoder, and no down-sampled SBR in the HE-AAC decoder;
  FFV1 has no version 4 (experimental in ffmpeg), no two-pass
  statistics and no 32-bit or float formats; its frames are all reported as key pictures.
* Bitmap subtitles (DVD, PGS, DVB) can be copied but not rendered or converted; there is no `subtitles`/`ass` burn-in filter.
* `-hwaccel` only knows `none` and `videotoolbox` / `auto` (macOS). H.264 is decoded in software by default, as in ffmpeg;
  HEVC (unless `-c:v hevc` is given before `-i`), AV1 where the Mac has a decoder for it (unless `-c:v libdav1d` or `av1`)
  use VideoToolbox; the "Stream mapping" lines name the decoder. ProRes is decoded in software; `-hwaccel videotoolbox` or `-c:v prores_videotoolbox`
  takes the hardware, which needs next to no CPU time, but leaves out the alpha channel and is up to one step off. There is no hardware path on Linux or Windows.
* Filter timeline editing (`enable=`), `sendcmd`, `zmq`, and several hundred of ffmpeg's less common filters.
* `-c:v smart` (exact cuts that copy what they can) knows H.264 only, and copies from IDR pictures only. Encoded as a whole, with a message, are
  interlaced and monochrome streams, and MP4 files whose NAL unit lengths do not have 4 bytes. Streams with open
  groups of pictures are encoded up to the next IDR picture, which may be the whole cut. Refused are streams with intra refresh when `-ss` is in front of `-i`,
  bit depths other than 8 and 10, `-r`, `-frames`, `-filter_complex`, filters that are on all the time or look at several pictures, and lists of `-f concat` whose files
  differ in picture size, sample format or depth.
* Two-pass rate control for encoders other than libx264, our own H.264 encoder, `mpeg1video` and `mpeg2video`.

**Known differences from the ffmpeg command line**

Measured by the compatibility corpus (`scripts/compat.py`, see *Testing*). Nothing in this list is silent:
an option that is accepted without doing what ffmpeg does prints a warning.

* **Accepted with a warning, not implemented**: `-benchmark_all`, `-print_graphs`, `-dump`, `-hex`, `-recast_media`;
  `-fflags` values other than `bitexact`, `genpts`, `flush_packets`, `nobuffer`, `autobsf`.
* **Pictures that change their size on the way** (and sound that changes its rate or channels): the filters start anew and
  the output keeps its first size, as in ffmpeg. `-noautoscale` lets the size of raw video change; with any other encoder the
  pictures are scaled all the same, with a warning (ffmpeg writes files whose header does not fit them). `-reinit_filter 0`
  counts for raw video without filters.
* `-debug_ts` prints ffmpeg's lines for the demuxer, decoder, filter output, encoder and muxer, without the latencies, the
  `pkt_dts` of a decoder and the second `filter ->` line; sound is decoded in larger pieces, so there are fewer lines for it.
* **`-shortest`** ends the others where the shortest stream ends. ffmpeg lets through what an encoder with a long lookahead
  still holds at that moment: 10 to 74 pictures too many with libx264, another number in every run, and none with
  `-tune zerolatency` or `-shortest_buf_duration 30`, where both write the same.
* **Several inputs** are read in step: what is ahead of the slowest stream of an output waits, so that packets lie in the
  order of their time in the file and little of them in memory. `-max_interleave_delta` (10 s) ends the wait for a stream only
  where it may really have nothing to say: its input delivers other streams that are so far ahead, or it is live.
  `-max_muxing_queue_size` and `-muxing_queue_data_threshold` count when the first is given; without it there is no limit.
* **Accepted as no-ops because nothing here needs them**: `-thread_queue_size`,
  `-filter_threads`, `-filter_complex_threads`, `-hwaccel_output_format`, `-hwaccel_device`,
  `-find_stream_info`, `-cpuflags`, `-cpucount`, `-max_alloc`, `-strict`,
  `-shortest_buf_duration`, `-stdin`; the bitstream filters ffmpeg
  inserts by itself (`-bsf aac_adtstoasc`, `h264_mp4toannexb`, `hevc_mp4toannexb`, `vp9_superframe`,
  `av1_frame_merge`, `extract_extradata`, `null`: the muxers do that work).
* **Bitstream filters**: `noise`, `setts`, `dump_extra`, `remove_extra` (H.264, HEVC, MPEG-1/2/4), `filter_units` (H.264,
  HEVC, MPEG-2) and `chomp` are applied to the packets of an output. The others ffmpeg has are refused, as is `-bsf` for an
  input; `showinfo` and `trace_headers` let the packets pass and print a warning.
* **Options nothing reads**: a codec, format or filter option that no component of the conversion takes is
  reported ("Option 'x' has not been used for any stream or file … It is ignored.") and the conversion goes
  on. ffmpeg does the same for options of the wrong kind, but rejects names it does not know at all; here an
  option ffmpeg knows and FFFmpeg does not implement gets this warning.
* **Version line**: started under the name `ffmpeg` / `ffprobe` (a symlink or a copy), the first line of
  `-version` and of the banner is `ffmpeg version 8.1-fffmpeg-<version> …`, because scripts parse it
  (yt-dlp, fluent-ffmpeg, imageio). Under its own name it says `fffmpeg version <version>`. The library
  version lines (`libavutil …`) are not printed.
* **Default encoders**: where ffmpeg picks its native `aac`, macOS builds pick AudioToolbox (`aac_at`); the
  priming is 2112 samples instead of 1024 and files are a packet longer. `-c:a aac` gives the native
  encoder. The default bit rate is next to that of `aac` (72 kb/s mono, 128 stereo, 320 for 5.1), and with
  `-c:a aac_at` ffmpeg's for that encoder (128 kb/s, or the nearest AudioToolbox has). Matroska defaults to Vorbis audio, as ffmpeg built with libvorbis does (a build without it picks
  AC-3; say `-c:a ac3` for that). FLAC files come out a few percent larger than ffmpeg's.
* **Missing encoders that scripts ask for by name**: `libvpx` (VP8),
  `mpeg4`, `dnxhd`. The exit status and message are ffmpeg's for a missing
  encoder (status 8, "Encoder not found").
* **`premultiply`, `unpremultiply`**: only `inplace=1`, not the form with two inputs. Where a YUV file with alpha goes to RGB in front of `unpremultiply`, ffmpeg multiplies by alpha before that
  conversion and FFFmpeg after it: small differences.
* **VP9 encoder** (`libfffvp9`, also as `libvpx-vp9`): no buffer model (`-maxrate`, `-minrate` and `-bufsize` only warn), no 4:2:2 or 4:4:4 (they are converted, with a warning), no 12 bits,
  no pictures of changing size, no noise filter for the hidden pictures, and nothing of its own for screen content. Of motion graphics at high CRF it keeps less structure in dark, flat areas than libvpx. On
  x86-64 neither it nor the decoder has vector code beyond what the compiler makes, and their speed there has not been measured.
* **VP9 decoder**: 0.97 to 1.08 times ffmpeg's processor time with one thread on an Apple M5 (three 1080p clips of libvpx-vp9, one at two bit rates). With all cores it takes 0.61 to 0.95 times ffmpeg's
  elapsed time and up to 1.3 times its processor time; where the bit rate is low and only 2 to 8 threads are allowed it can take about a tenth longer than ffmpeg. A picture that cannot be read is an error, and nothing is
  concealed. Where a tile ends too early, what is missing is read as zeros: the picture is shown, later ones are predicted from it, and it counts as a decoding error (`-xerror` stops there). ffmpeg drops most such
  pictures with an error, so that its output has fewer; those whose data last into the last row of superblocks it mostly shows without a word. Other damage that can still be read gives wrong pictures without an error,
  and not always those of ffmpeg.
* **MP4 to a pipe** without `-movflags frag_keyframe+empty_moov` works here (the file is assembled before it
  is written); ffmpeg fails with "muxer does not support non seekable output".
* **Log lines**: error messages, exit statuses, the `-progress` block and the final status line follow
  ffmpeg's wording because scripts match them; pointer values in `[ctx @ 0x…]` are made up, and `-v debug`
  / `-v trace` print far less than ffmpeg.
* **Seeks**: decoding an MPEG-TS file from `-ss` starts at the exact frame, where ffmpeg starts at the next
  keyframe it finds; `-seek2any` counts for MP4, MOV and Matroska; `-noaccurate_seek` that lands at the very start keeps the
  priming samples of an AAC track.
* **Audio with async**: `aresample=async=1000` stretches or squeezes without losing samples (ffmpeg drops
  some when the input and output rates are equal). A gap of more than an hour is taken as a new start.
* **Covers**: `cover.mp3 → x.m4a` copies the picture. ffmpeg encodes it as H.264 and fails.
* **`-enc_time_base`** with a number counts for video; for audio it prints a warning. **Joined MP3 files** of different sample
  rates play at the rate of the first one (ffmpeg takes the last one it sees while it probes).
* **`-seek2any`** copies begin with the packet ffmpeg begins with; the decode times of the first pictures differ in Matroska.
* **WavPack** files are lossless, but not of ffmpeg's size: 0.99 to 1.06 times as large in twelve test encodes. **SBC** and **E-AC-3** files show another duration in
  `ffprobe` where ffmpeg guesses it from the bit rate.
* **TTA in Matroska** is read whatever its length; ffmpeg fails on files that do not last whole milliseconds.
  The container only knows the length to the millisecond, so up to seven samples can be missing or too many at the very end.
* **MP3**: the encoder delay is written as 1057 samples (ffmpeg: 1105), so start times differ by a
  millisecond. A damaged file is concealed and ends with status 0 where ffmpeg may end with 69.
* **Subtitles**: with `-ss` behind the input, converted text subtitles move with the picture and the sound;
  ffmpeg leaves their old times. `-t` in front of a subtitle input is obeyed; ffmpeg reads all cues. WebVTT output escapes `&`, `<` and `>`. Colours in
  `mov_text` are not read, bold inside italic is written nested. `-fix_sub_duration` keeps the last cue.
* **Chapters** have a title and no other metadata. In Ogg files ffmpeg writes some start times a second late;
  here they are right.
* **MP4**: raw H.264 copied into MP4 gets correct times (ffmpeg writes a time base of 1/1200000 and loses
  the last frames). A copied chapter track (`-map 0`) is not duplicated. `-fs` stops earlier than ffmpeg's.
* **FLV**: `-flvflags add_keyframe_index` writes the real sizes; ffmpeg's `datasize` and
  `lastkeyframelocation` are too small by the size of the index.
* **AAC in WAV or AVI**: ADTS headers are removed and the copy works; ffmpeg refuses. FLAC in WAV can be
  written but not read back.
* **Stream copy from MP4 to AVI** keeps the frame rate of the video (25/1). ffmpeg writes a rate of 600/1 with empty
  chunks between the pictures.
* **`silenceremove=start_silence`** keeps the last samples of the silence in their order; ffmpeg 8.1.2 repeats some and
  mixes up others.
* **Filters that are close, not equal** (8-bit input, measured against ffmpeg 8.1.2): `cas` and `vibrance` differ by 1 in
  some samples, `colorhold` with `blend` by up to 2. `deflicker=mode=median` takes the median; ffmpeg takes one fixed frame of
  its window. `vignette` with dithering, `noise` and `random` use other random numbers. Not supported and refused: `colorspace` to
  `smpte240m`, `fcc`, `ycgco` or `gbr`, `replaygain` at other rates than 44.1 and 48 kHz,
  `perspective=interpolation=cubic`, `framepack=frameseq`, `vibrance=alternate=1`, `tinterlace=flags`,
  `lut2=d` other than 8, the sigma options of `atadenoise`.
* **`overlay`**: between two pictures with subsampled chroma and an
  alpha channel ffmpeg's result depends on its number of threads; ours is that of one thread.
* **`-fps_mode drop`** (deprecated) numbers the frames one after the other in every format. ffmpeg does so only where the
  file has no times; its Matroska and NUT files get one tick per frame, and MP4 and MPEG-TS fail.
* **Frame rate guesses**: where no usual rate fits the times, `r_frame_rate` is the clock of the file, as in ffmpeg, but a
  constant-rate output takes the average rate; ffmpeg then writes up to 90000 frames a second.
* **Cropping of HEIC and AVIF pictures in tiles**: when the file says that the whole picture is to be cropped (`clap`), it is, as
  the standard (ISO/IEC 23008-12) has it. ffmpeg leaves such a picture uncropped, so ours is the smaller one.
* **`tile=nb_frames`** fills the unused cells with the background colour; ffmpeg leaves them as they are in memory.
* **Joined lists** (`-f concat`): FLAC output has the length of all files; ffmpeg writes that of the first one.
  Files with fewer streams than the first one are refused; ffmpeg takes them.
* **Full range and the `yuvj` formats**: for ffmpeg `yuvj420p` is a pixel format of its own, here it is `yuv420p` marked as full
  range. So `setparams=range=tv` on a JPEG or a full-range H.264 file changes the mark alone; ffmpeg converts the samples.
  `format=yuvj420p` stays full range in front of `-pix_fmt yuv420p`, where ffmpeg goes back to limited range. `xfade` from a
  limited-range video to a JPEG with 4:4:4 chroma keeps the matrix of the video; ffmpeg takes that of the JPEG.
* **`paletteuse`** followed by YUV is up to 6 levels off ffmpeg in single samples (3 at the 99.9th percentile).
* **HEVC with `-colorspace`**: when the source has other primaries and transfer than BT.709, `-colorspace bt709` marks the
  transfer as BT.709 as well.
* **Per-packet checksums** (`framecrc`, `framemd5`) of a stream copy show AAC from ADTS or MPEG-TS without its headers and raw
  H.264 with a time base of 1/25.
* **`atempo`** and `setpts` chains around it use another algorithm than ffmpeg's: same length to a few
  milliseconds, different samples.
* **Scaler**: scaling and pixel format conversion give byte for byte what swscale's portable code gives, up to
  16 bits per sample in and out, `rgb48` and `rgba64` included (`crates/fffmpeg-core/tests/data/sws_vectors.txt`:
  2,393 conversions recorded from ffmpeg 8.1.2). Which ffmpeg that is:
  * On arm64, ffmpeg as it comes (compare with `-filter_threads 1`; its slice threads change some pictures).
  * On x86-64, ffmpeg as it comes as well, for scaled YUV and gray with 8 bits: its assembly rounds the vertical pass in a
    shorter way, and so do we there (`sws_vectors_x86.txt` in the same place: 750 conversions recorded from ffmpeg 8.0.1; 8.1.4, 9.1
    and a development version of 2026-12-29 give the same, but for packed 4:2:2 whose width is not a multiple of 16 from 9.1 on). The pictures of the two architectures therefore
    differ in single samples by 1 (56 to 74 dB PSNR). `accurate_rnd` or `bitexact` in the `flags` of `scale` gives the
    portable result, as in ffmpeg. Not equal on x86-64: `flags=fast_bilinear`, and NV12 and packed or RGB outputs made from more than 8 bits.
  * Two conversions without scaling have one arithmetic in each of ffmpeg's versions; we use the one of
    arm64: `yuv420p` / `yuv422p` to 8-bit RGB (up to 3 from x86-64 or C) and `bgr24` to `yuv420p` (up to 1).

  Different on purpose, where ffmpeg leaves samples out: the last column of YUV of odd width converted to RGB or
  packed YUV without scaling (ffmpeg: black), the last chroma row of odd height from packed YUV (ffmpeg: 0) and
  `bgr24` (ffmpeg mixes in a row below the picture), and the last columns from `p010` when the width is not a
  multiple of 16. `scale` with the size of its input ignores `flags=`. Another colour matrix, `yuv4xxp16`
  outputs and `p010` with full range are close, not equal.
  In CPU time this costs, against FFFmpeg 0.3.0 whose results were only close: bicubic and Lanczos scaling up to
  1.4 times as much on AArch64 servers and 1.0 to 1.2 times on x86-64 (downscaling), RGB output scaled 1.35 to 1.55 times.
* **HLS**: tags inside fMP4 segments are kept when a playlist is copied to another file; ffmpeg drops them.

**Works, with caveats**

* **ALAC with more than six channels**: the format has one layout per channel count (6.1(back), 7.1(wide)). The
  usual 7.1 is stored as it is, all eight channels lossless, with its side pair in the front-centre pair's place;
  ffmpeg mixes such input down to 6.1 instead. ffmpeg's CAF demuxer drops the end of the last packet of ALAC files,
  its own included.
* **Native H.264 decoder**: frame-threaded, bit-exact with ffmpeg on the test corpus at every thread count, and
  faster than ffmpeg's decoder in the benchmark above. It holds about 1.2× the memory of ffmpeg's on ten cores
  (131 MB against 112 MB at 1080p). Interlaced streams (field pictures, MBAFF and
  mixes of both) are decoded too: 88 JVT conformance streams and the x264 test set are bit-exact with ffmpeg, and a
  1080i MBAFF clip decoded 1.1–1.2× faster. When fields are lost, concealment differs from ffmpeg's. Streams it
  does not take (separately coded colour planes, 9 or 14 bits, FMO / ASO) go to VideoToolbox or OpenH264. OpenH264 (`-c:v libopenh264` before `-i`) is about 2× slower per core and is
  not bit-exact with ffmpeg on B-frames. Streams with 10 bits decode faster than with ffmpeg on arm64 and, with AVX2, on
  x86-64: 0.84 times ffmpeg's time in 4:2:0 and 0.85 in 4:2:2 (one thread, Xeon 6973P-C; 1.55 and 1.66 before). Without AVX2 they take longer.
* **macOS: blocks of 256 KB and more** (pictures, mostly) come from an allocator of our own, which makes decoding on all cores take
  less memory. `FFFMPEG_BLOCKS=off` in the environment turns it off, to rule it out when something looks wrong;
  `FFFMPEG_BLOCKS=check` looks for memory errors in such blocks and ends the program with a message when there is one (slower,
  and with more memory).
* **AV1 encoding depends on what is installed**: with the SVT-AV1 library the speed matches ffmpeg's `libsvtav1` (same
  library, same output). Without it rav1e is used, which measured about 20× slower. SVT-AV1 4.1 itself can deadlock when
  many encoders run at once on an overloaded machine; the same hang was reproduced with ffmpeg.
  On macOS the memory of a finished SVT-AV1 encoder is given back when the process ends, not before (0.6 GB for 1080p; this
  matters to programs that use the library for many files): SVT-AV1 can end the process when it is freed, and does so in ffmpeg.
* **MP3 timestamps** start at 0, where ffmpeg reports a start time of 0.025 s (the decoder delay), so `-ss` on MP3
  input lands 1105 samples away from ffmpeg's cut.
* **More than eight bits**: most filters work on planar YUV, gray and planar RGB with 10 and 12 bits, as in ffmpeg. In 8 bits,
  here as there, work `drawbox`, `drawgrid`, `eq`, `colormatrix`, `histeq`, `delogo`, `edgedetect`, `zoompan`, `vignette`,
  `minterpolate`, `perspective`, `smartblur`, `mpdecimate`, `blackframe` and `hqx`.
  `noise`, `gblur` and `cas` also take planar YUV and gray with 16 bits. `colorkey` and `colorhold` take 16 bits (`rgba64le`; samples can be 1 or 2 of
  65535 off). No other filter takes 9, 14 or 16 bits unless it only moves pixels.
* **FFV1** has gray, RGB and alpha with 10 bits, gray and RGB with 12 bits. Files with 9 or 14 bits, or with YUV and an alpha channel
  in 12 or 16 bits, are refused, and 16-bit RGB comes out as `rgb48le` instead of `gbrp16le`: the same samples, packed.
* **Where ffmpeg goes wrong with more than eight bits**, ours does the same as with eight: `unsharp` (ffmpeg applies 1/256 of the
  amount), `colorlevels` with an input or output black point (it is subtracted 64 times too large), `chromashift` (the alpha
  channel is lost), `crop=exact=1` at odd positions of subsampled chroma (samples are cut in half), and planar RGB that gains or
  loses an alpha channel (parts of the lines are black).
* **`bwdif`** is several times slower than ffmpeg's; `yadif` is the faster deinterlacer here.
* **Interlacing flags**: `yadif` / `bwdif` with `parity=auto` follow the field order that the MPEG-2 decoder or `setfield` gave
  to the picture; the other decoders give none, and then they assume top field first; `deint=interlaced` behaves like `deint=all`.
* **`drawtext`** uses a built-in stroke font unless `fontfile=` is given; there is no text shaping, no lookup by
  font name, and its output has not been compared with ffmpeg's (the reference build has no `drawtext`).
* **`siti`** and **`bitplanenoise`**: the summary of `siti` is printed once (ffmpeg
  prints one of no frames first). ffmpeg's `bitplanenoise` looks at memory outside the picture for the first column, so the
  third decimal can differ.
* **MXF output** takes what ffmpeg's takes of H.264 and `pcm_s16le` / `pcm_s24le` with 48 kHz. Differences: the index says in which
  order pictures are shown (ffmpeg writes zeros for B pictures and then reads its own files with wrong times), a video longer
  than its sound is kept whole, with silence, (ffmpeg ends it early; so do we when only the one or two pictures are too many that a
  copy with `-t` takes for B pictures), and there is no ProRes (it is read from MXF, not written), DNxHD, DV, JPEG 2000 or FFV1 in MXF yet.
  With MPEG-2 the longest group of pictures in the descriptor is the real one (ffmpeg writes one more with `-g 1`). No `mxf_d10`.
* **MPEG-2 decoder**: coefficients are limited to 12 bits before mismatch control, as the standard says (H.262, 7.4.3).
  ffmpeg leaves this out, so streams that exceed the range (one of the 44 conformance streams tried) decode to other values.
  ffmpeg's inverse transform differs in the last bit between AArch64 and other processors; ours goes with the processor in the same way, so that
  the pictures are those of ffmpeg on x86-64 and on AArch64 (`tests/idct.rs`; the same goes for JPEG), but not the same on both.
* **MPEG-4 part 2 decoder**: the pictures are those of `ffmpeg -threads 1`, on x86-64 those of its portable code (`-cpuflags 0`): what ffmpeg takes
  there by default is off by one in some dark samples, and more often with global motion. In interlaced streams with B pictures ffmpeg's own output
  changes with the number of its threads; ours does not. As in ffmpeg, a stream that names Xvid is decoded with Xvid's transform, and
  some faults of old Xvid and DivX encoders are made up for. Refused, as our pictures would not be ffmpeg's: streams of Xvid before 1.0 (or with
  only the tag `XVID` and no version) and DivX 4 with an odd width or height, or interlaced with a height that is not a multiple of 4; interlaced
  files with the tag `XVIX`; global motion of DivX 5.0.0 before build 481. Not the same as ffmpeg's: coefficients far beyond what the transform is
  made for, and the times in packed files with misplaced pictures. Also refused: data partitioning, complexity estimation, shapes, scalability, other than 8 bits and 4:2:0.
  Damaged pictures are reported and not concealed the way ffmpeg does it.
* **MPEG-4 part 2 speed**: two camera clips in 1080p that ffmpeg coded with `-q:v 4 -bf 2 -flags +mv4`, `scripts/bench.py` on GitHub's runners with four
  CPUs, times as fast as ffmpeg 8.0.1. With the tag `XVID`: Neoverse-N2 1.28 and 1.31 with one thread, 1.32 and 1.45 on all cores; EPYC 9V45 1.04 and 1.15,
  on all cores 0.96, so slightly slower than ffmpeg. As ffmpeg's own files: Neoverse-V3 1.18–1.47, Xeon 6975P-C 1.07–1.26. With quarter samples
  (`+qpel`, `-mpeg_quant 1`) 1.65–1.90 on AArch64 and 1.23–1.75 on x86-64.
* **MPEG-1 / MPEG-2 speed**: MPEG-2 jobs of `scripts/bench.py` in 1080p on GitHub's runners with four CPUs, times as fast as ffmpeg 8.0.1.
  Decoding on all cores: AArch64 (Neoverse-N2, V3) 1.71–2.34, x86-64 (EPYC 7763 and 9V45, Xeon 6975P-C and Platinum 8573C) 1.34–1.81;
  with one thread 1.27–1.55 and 1.24–1.49. Encoding with `-q:v 4` on all cores: AArch64 1.63–1.93, EPYC 7763 1.54–1.79, Xeon 8573C
  1.33–1.34; with one thread 1.14–1.38, 1.19–1.38 and 1.08–1.14; at 8 Mbit/s 1.42–1.45, 1.48 and 1.14. With `-q:v 4 -bf 2` our files of
  two camera clips are 4 and 6 % smaller with 0.10 and 0.06 dB less PSNR; that of a test pattern (`testsrc2`) is 5 % smaller
  with the same PSNR.
* **MPEG-1 / MPEG-2 encoder**: `-g`, `-bf`, `-q:v`, `-b:v`, `-minrate`, `-maxrate`, `-bufsize`, `-qmin`, `-qmax`, `-qdiff`, `-flags
  cgop` / `ildct` / `ilme`, `-sc_threshold`, `-dc`, `-intra_vlc`, `-non_linear_quant`, `-alternate_scan`, `-intra_matrix`, `-inter_matrix`,
  `-seq_disp_ext`, `-video_format`, `-gop_timecode`, `-drop_frame_timecode`, `-scan_offset`, `-force_key_frames` and two passes (`-pass`, `-passlogfile`, `-qcomp`) work. The log of the
  first pass is a text of our own; one that ffmpeg wrote is refused. No `-mpv_flags`, no motion estimation or macroblock decision options, no closed captions. A picture of another scene
  becomes a key picture, as in ffmpeg, but by a measure of our own (more than half of its macroblocks are better coded without
  the picture before), so the two do not always agree.
* **ASF** (`.asf`, `.wmv`, `.wma`, `-f asf`, `-f asf_stream`): there are no encoders for the codecs that ffmpeg
  takes there by itself (MS-MPEG-4, Windows Media Audio), so name others or copy. AAC from a transport stream is
  written with the header that ASF wants (ffmpeg refuses it). When read, pictures that wait for B pictures get the presentation time
  that the file does not have (ffmpeg gives none, and cannot copy such a file to Matroska, MPEG-TS or NUT). Windows Media Video and Audio
  can be copied, not decoded, and `-f asf_stream` files not be read.
* **Program streams**: PCM is named `pcm_s16be` or `pcm_s24be` when read (ffmpeg: `pcm_dvd`, whose packets have a header) and written with 16 bits only. H.264 and HEVC get
  a program stream map, so that they are recognized again (ffmpeg writes none and takes its own files for MP3). All pictures have
  a presentation time when read; ffmpeg gives none to the second one that starts in a packet. The navigation sectors of the `dvd`
  format are placeholders, as in ffmpeg. A seek in a program stream starts at the picture asked for (ffmpeg started
  9 pictures later on a test file), and the duration counts the last pictures (ffmpeg's is up to 0.12 s shorter). `-target dv` and `dv50` are refused.
* **`fffprobe`** gives the first packet of MPEG-1 and MPEG-2 video in Matroska no decoding time; ffprobe works one out.
* **Gray JPEG** is written with one component, as gray; ffmpeg writes three with flat chroma (a third larger). ffmpeg and macOS
  read both alike.
* **GIF output**: the pixel formats `rgb4_byte` and `bgr4_byte` are not known. With `-gifimage 1` ffmpeg
  writes a file header before every picture, whose delays are then wrong; ours is one animation with the same pictures.
* **`palettegen`** divides the colours as ffmpeg does. Of palettes with 256 entries 9 to 106 differed on six test clips (115 with
  noise and `stats_mode=diff`), most by one or two steps of 255; of 64 entries, 2 to 14. The result is as close to the source. With the same palette, `paletteuse`
  gives ffmpeg's pixels without dither and with `bayer` but for ties between two near colours (up to 0.6 % of the
  pixels); with error diffusion one such tie changes the pixels after it (0.05 to 28 %).
* **`loudnorm`** follows ffmpeg's algorithm exactly (ffmpeg 6.1–8.1). With 192 kHz input, and in two-pass linear
  mode at any rate, float output is bit-identical to ffmpeg's and the printed statistics are the same text
  (text verified against ffmpeg 8.1.2 on macOS arm64 only). At other input rates the input is brought to 192 kHz by the
  swresample-compatible resampler, so the output stays bit-identical to ffmpeg's, also after `-ar` / `aresample`
  (samples verified on macOS arm64, Linux x86-64 and Linux AArch64). As with ffmpeg, dynamic
  mode outputs 192 kHz unless `-ar` or `aresample` follows. One deliberate difference: all-zero input shorter than
  3 s yields silence where ffmpeg yields NaN samples.
* **Resampling and channel mixing** (`-ar`, `-ac`, `aresample`, `aformat`, `pan`) reproduce libswresample: the
  default resampler (32 taps, Kaiser β = 9, cutoff 0.97, exact-rational phases; options `filter_size`,
  `phase_shift`, `linear_interp`, `exact_rational`, `cutoff`, `filter_type`, `kaiser_beta`) and its rematrix stage
  (`ac`, `clev`, `slev`, `lfe_mix_level`). A 1019-case command-line matrix (rates, mono … 7.1, s16 / s32 / float /
  double, downmix and upmix, `-ss` / `-t`) is compared with ffmpeg sample by sample in CI: all 1019 are
  bit-identical to ffmpeg 9.1, and 1017 to ffmpeg 8.0 / 8.1, on Linux x86-64, Linux AArch64 and macOS arm64.
  The two that differ from 8.x are deliberate: a matrix that only copies channels keeps 32-bit integers exact, as
  ffmpeg 9.1 does. Against ffmpeg 6.1 on AArch64, 130 cases with 16-bit output differ by one LSB. Windows and Intel
  macOS are not verified against ffmpeg (the tests there require equal sample counts and ≥ 96–120 dB). An
  *input-side* `-t` and `-ss` values with more than six decimals may still be one sample off ffmpeg's.
  `resampler=soxr` is an error; `resampler=fff` selects the previous 80-tap resampler (sharper, not ffmpeg's
  samples).
* **Not sample-identical to ffmpeg by design**: `afftdn`, `dynaudnorm` (compress mode),
  the audio visualisers, `noise` and `anoisesrc` (statistically alike; the generator starts elsewhere) are
  independent implementations with the same options, not clones.
* **Sources**: `color`, `testsrc`, `testsrc2`, `rgbtestsrc`, `yuvtestsrc`, `smptebars`, `smptehdbars`, `pal75bars`, `pal100bars`,
  `nullsrc`, `allrgb`, `allyuv`, `haldclutsrc`, `colorchart`, `colorspectrum`, `zoneplate`, `sine`, `aevalsrc` and `anullsrc` give ffmpeg's samples
  (`colorspectrum` as RGB with 8 bits; it has 16 bits here and floating point there, so up to a quarter of the samples of a YUV picture are off by one). `gradients` does when colours and points are given (a few
  samples in 100,000 off by one); chosen by `seed` they are others. `mandelbrot`: the first picture is ffmpeg's but for 0.3 % of
  the pixels; every later one is computed exactly here and approximated by ffmpeg (21 to 22 dB apart), and `convergence` and the
  `morph` options are refused. Not there: `cellauto`, `life`, `mptestsrc`, `perlin`, `sierpinski`, `hilbert`, `sinc`, `afirsrc`, `afireqsrc`, `afdelaysrc`.
* **`alimiter` with mono input**: when nearly every sample of the attack time needs a gain of its own (a loud low tone),
  ffmpeg 8.1 loses track and the gain falls to nothing for a while. Ours limits as it does with two channels.
* **Gapless audio**: packets carry no side data, so encoder delay / padding travels as `initial_padding` plus
  shortened packet durations. This is exact for sample-accurate time bases and accurate to ≤ 0.5 ms otherwise.
* **MP4**: files larger than 4 GiB use the 64-bit box paths, which have unit tests but have never been exercised
  on a real file of that size. Encrypted files and multi-edit edit lists are not supported.
* **Channel layouts** are inferred from the channel count; custom layouts are not preserved.
* **Endless filter outputs** (`apad` without a length, `aloop=-1`, `loop=-1`) are not supported.
* AAC quality has been measured with objective metrics only; no listening tests were done. Against ffmpeg's `aac` at the same bits, the noise-to-mask
  ratio is lower on average, but higher for sharp clicks with silence between them (castanets): by up to 21 dB at 8 and 11 kHz and by 15 dB on average
  from 22 kHz up. There, drums and some music are behind too, mostly at the higher bit rates.
